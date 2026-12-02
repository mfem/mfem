// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#ifndef MFEM_CRYSTAL
#define MFEM_CRYSTAL

#include "../config/config.hpp"

#ifdef MFEM_USE_MPI
#include <mpi.h>
#include <algorithm>
#include <climits>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>
#include "device.hpp"
#include "forall.hpp"
#include "../linalg/ordering.hpp"
#include "../linalg/vector.hpp"
#include "array.hpp"

namespace mfem
{
namespace CR
{
namespace internal
{

/** @brief Abstract class to organize data routed by CrystalRouter

    Fields are groups of particle attributes (coords, id, tag, etc.),
    for all particles. Each entry of a field holds the attribute values
    of one particle. Wraps over an MFEM container to be used for routing.
    Subclasses implement specific functionalities for routing based on type.

    - OwnsData(): true if the container owns its data, or has no data.
    - GetNumParticles(): number of particles in the container.
    - GetParticleBytes(): bytes per particle, vdim * sizeof(T).
    - GetAlign(): alignment in bytes of one component.
    - OnDevice(): true if the container uses the device.
    - Pack(): copy leaving particles into the buffer.
    - Unpack(): rebuild the container from the arrival buffer.
*/
class Field
{
public:
   virtual ~Field() = default;
   virtual bool OwnsData() const = 0;
   virtual int GetNumParticles() const = 0;
   virtual std::size_t GetParticleBytes() const = 0;
   virtual std::size_t GetAlign() const = 0;
   virtual bool OnDevice() const = 0;

   /** @brief Copy the particles @a leaving_idx into the buffer

       @param[in]  leaving_idx  Indices of the particles to copy
       @param[out] buf          Buffer
       @param[in]  stride       Size in bytes of one packed particle
       @param[in]  off          Offset in bytes of this field in a packed
                                particle */
   virtual void Pack(const mfem::Array<int> &leaving_idx, char *buf,
                     std::size_t stride, std::size_t off) const = 0;

   /** @brief Rebuilds a field with @a n_new particles from buffer

       @param[in] dst         Particles to write
       @param[in] tail        Old particles to move,
                              dst.Size() = n_arrivals + tail.Size()
       @param[in] buf         Buffer, same side as OnDevice(), read only
                              for k < n_arrivals
       @param[in] n_arrivals  Number of packed particles in @a buf to read
       @param[in] n_new       New number of particles
       @param[in] stride      Size in bytes of one packed particle
       @param[in] off         Offset in bytes of this field in a packed
                              particle */
   virtual void Unpack(const mfem::Array<int> &dst,
                       const mfem::Array<int> &tail,
                       const char *buf, int n_arrivals, int n_new,
                       std::size_t stride, std::size_t off) = 0;
};

/** @brief Return the position of one component of a particle in a flat array,
    used internally for indexing

    @param[in] particle     Particle index
    @param[in] comp         Component index, in [0, @a vdim)
    @param[in] n_particles  Total number of particles stored
    @param[in] vdim         Number of components per particle
    @param[in] ordering     Ordering::byNODES or Ordering::byVDIM */
MFEM_HOST_DEVICE inline int ElemIndex(int particle, int comp, int n_particles,
                                      int vdim, Ordering::Type ordering)
{
   if (ordering == Ordering::byNODES) { return (comp*n_particles) + particle; }
   else { return particle*vdim + comp; }
}

//----------------------------------------------------------------------------

/** @brief Fields for one MFEM Container (mfem::Array, mfem::Vector)

    Implements the Field interface for a container and allows for MFEM containers
    to be routed by the Crystal Router. Arrays, Vectors (ParticleVectors) can be passed,
    stored via pointer at C* container and the container's type T.

    @tparam C  Container type: mfem::Array<T> or mfem::Vector */
template <typename C>
class ContainerField : public Field
{
   C *container;
   using T = std::remove_reference_t<decltype(*container->GetData())>;

   int vdim;
   Ordering::Type ordering;

public:
   /** @brief

       @param[in,out] c          Container to wrap
       @param[in]     vdim_      Number of values per particle
       @param[in]     ordering_  Layout of the values in @a c */
   ContainerField(C &c, int vdim_ = 1,
                  Ordering::Type ordering_ = Ordering::byNODES)
      : container(&c), vdim(vdim_), ordering(ordering_)
   {
      MFEM_VERIFY(vdim > 0,
                  "CrystalRouter: vdim must be positive, vdim = " << vdim);
      MFEM_VERIFY(container->Size() % vdim == 0,
                  "CrystalRouter: container size " << container->Size()
                  << " is not a multiple of vdim " << vdim);
   }

   /// @copydoc Field::OwnsData
   bool OwnsData() const override
   {
      return container->GetMemory().OwnsHostPtr() ||
             container->GetMemory().Empty();
   }
   /// @copydoc Field::GetNumParticles
   int GetNumParticles() const override  { return container->Size() / vdim; }
   /// @copydoc Field::GetParticleBytes
   std::size_t GetParticleBytes() const override { return (std::size_t)vdim * sizeof(T); }
   /// @copydoc Field::GetAlign
   std::size_t GetAlign() const override { return alignof(T); }
   /// @copydoc Field::OnDevice
   bool OnDevice() const override { return Device::IsEnabled() && container->UseDevice(); }

   /// @copydoc Field::Pack
   void Pack(const mfem::Array<int> &leaving_idx, char *buf, std::size_t stride,
             std::size_t off) const override
   {
      const int n_leaving = leaving_idx.Size();
      if (n_leaving == 0) { return; }

      const bool use_dev = OnDevice();
      const int n_particles = GetNumParticles();
      const int vd = vdim;
      const Ordering::Type col_ordering = ordering;
      const T *old_data = container->Read(use_dev);
      const int *leaving_idx_data = leaving_idx.Read(use_dev);
      mfem::forall_switch(use_dev, n_leaving, [=] MFEM_HOST_DEVICE (int k)
      {
         T *packed = reinterpret_cast<T*>(buf + (std::size_t)k*stride + off);
         const int particle = leaving_idx_data[k];
         for (int comp = 0; comp < vd; comp++)
         {
            packed[comp] = old_data[ElemIndex(particle, comp, n_particles, vd,
                                              col_ordering)];
         }
      });
   }

   /// @copydoc Field::Unpack
   void Unpack(const mfem::Array<int> &dst, const mfem::Array<int> &tail,
               const char *buf, int n_arrivals, int n_new,
               std::size_t stride, std::size_t off) override
   {
      const bool use_dev = OnDevice();
      const int n = GetNumParticles();
      const int vd = vdim;
      const Ordering::Type col_ordering = ordering;
      const std::size_t need = (std::size_t)n_new*vd;
      MFEM_VERIFY(need <= (std::size_t)INT_MAX,
                  "CrystalRouter: container too large");
      const std::size_t old_cap = (std::size_t)container->Capacity();
      // Buffer movement cannot be in-place for new particles byNODES because indexing is done
      // based on old particle count. Also needs a larger container if more particles arrive
      const bool needs_new_container = (ordering == Ordering::byNODES && vd > 1 &&
                                        n_new != n)
                                       || need > old_cap;

      T *out = nullptr;
      const T *src = nullptr;

      C new_container;
      if (!needs_new_container)
      {
         const int max_n = std::max(n, n_new);
         container->SetSize(max_n*vd);
         if (max_n*vd > 0) { out = container->ReadWrite(use_dev); src = out; }
      }
      else
      {
         std::size_t cap = old_cap;
         if (need > old_cap)
         {
            cap = std::min(std::max(need, 2*old_cap), (std::size_t)INT_MAX);
         }
         new_container.SetSize((int)cap,
                               container->GetMemory().GetMemoryType());
         new_container.SetSize(n_new*vd);
         new_container.GetMemory().UseDevice(container->UseDevice());
         if (n > 0) { src = container->Read(use_dev); }
         if (n_new > 0) { out = new_container.Write(use_dev); }
         const int n_keep = std::min(n, n_new);
         if (n_keep > 0)
         {
            mfem::forall_switch(use_dev, n_keep, [=] MFEM_HOST_DEVICE (int i)
            {
               for (int comp = 0; comp < vd; comp++)
               {
                  out[ElemIndex(i, comp, n_new, vd, col_ordering)] =
                     src[ElemIndex(i, comp, n, vd, col_ordering)];
               }
            });
         }
      }

      const int n_fill = dst.Size();
      if (n_fill > 0)
      {
         const int *dst_data = dst.Read(use_dev);
         const int *tail_data = tail.Size() > 0 ? tail.Read(use_dev) : nullptr;
         mfem::forall_switch(use_dev, n_fill, [=] MFEM_HOST_DEVICE (int m)
         {
            for (int comp = 0; comp < vd; comp++)
            {
               T v;
               if (m < n_arrivals)
               {
                  const char *packed = buf + (std::size_t)m*stride + off;
                  v = reinterpret_cast<const T*>(packed)[comp];
               }
               else
               {
                  const int t = tail_data[m - n_arrivals];
                  v = src[ElemIndex(t, comp, n, vd, col_ordering)];
               }
               out[ElemIndex(dst_data[m], comp, n_new, vd, col_ordering)] = v;
            }
         });
      }

      if (needs_new_container) { container->Swap(new_container); }
      else { container->SetSize((int)need); }
   }
};





//----------------------------------------------------------------------------

/** @brief Fields grouped together as a single argument to CrystalRouter::Route()
*/
struct FieldGroup
{
   std::vector<std::shared_ptr<Field>> fields;
};

} // namespace internal



/** @name Public wrappers for mfem type -> Field for CrystalRouter::Route()

    External wrappers mfem::Type -> CR::TypeField -> CR::FieldGroup
    Route() uses one type, FieldGroup */
///@{
template <typename T>
internal::FieldGroup Array(mfem::Array<T> &a, int vdim = 1,
                           Ordering::Type ordering = Ordering::byNODES)
{
   using F = internal::ContainerField<mfem::Array<T>>;
   return {{std::make_shared<F>(a, vdim, ordering)}};
}

inline internal::FieldGroup Vector(mfem::Vector &v, int vdim = 1,
                                   Ordering::Type ordering = Ordering::byNODES)
{
   using F = internal::ContainerField<mfem::Vector>;
   return {{std::make_shared<F>(v, vdim, ordering)}};
}

/** @brief Wrap a list of int arrays as one FieldGroup for ParticleSet

    ParticleSet Tags are `std::vector<std::unique_ptr<Array<int>>>`,
    overloader function to convert it into FieldGroup

    @param[in] arrs  Arrays to wrap, one value per particle each
    @return The FieldGroup holding one field per array */
inline internal::FieldGroup Array(
   const std::vector<std::unique_ptr<mfem::Array<int>>> &arrs)
{
   internal::FieldGroup g;
   for (const auto &a : arrs)
   {
      g.fields.push_back(std::make_shared<
                         internal::ContainerField<mfem::Array<int>>>(*a));
   }
   return g;
}
///@}

} // namespace CR



/** @brief Route particle data to destination MPI ranks with the crystal router algorithm

    Each particle carries a destination rank. Route() sends every particle, with
    its data from all given fields, to that rank in O(log P) communication
    rounds, where P is the number of ranks. After the call, each rank holds
    exactly the particles addressed to it.

    Staying particles if under the new particle count stay at the same index.
    Arriving particles fill indices of leaving particles.
    Other staying particles fill in remaining indices.

    @note Route() is collective: every rank in the communicator must call it */
class CrystalRouter
{
public:
   CrystalRouter(MPI_Comm comm);
   ~CrystalRouter();

   /// Copying is not allowed, the router owns an MPI communicator
   CrystalRouter(const CrystalRouter&) = delete;
   CrystalRouter& operator=(const CrystalRouter&) = delete;

   /** @brief Send each particle to its destination rank

       @param[in]     rank_list     Destination rank of each particle. Each
                                    value must be less than the number of
                                    ranks.
       @param[in,out] field_groups  Data to route, as a brace-enclosed list of
                                    CR::Array() and CR::Vector() wrappers.
                                    CR::ParticleVector() is in
                                    fem/particleset.hpp. Each field must have
                                    rank_list.Size() particles. A routed
                                    container must own its data. An alias or a
                                    MakeRef() view is rejected, because
                                    Unpack() can replace the memory.

       @note Collective on the communicator of the router */
   void Route(const Array<unsigned int> &rank_list,
              std::initializer_list<CR::internal::FieldGroup> field_groups);

private:
   MPI_Comm comm;
   int rank;
   int nprocs;

   /** Packed particles, one for each particle: the packed fields, then the
       destination rank (unsigned int). Its size is in 8-byte words.
       Route() keeps the host capacity on purpose, to avoid a new allocation
       on each call. Route() releases the device copy after each call. */
   Array<std::uint64_t> buf;

   /** @brief Make #buf empty and valid on the host only, and release its
       device copy. The host capacity stays. */
   void ResetBuffer();

   /** @brief Run the crystal router rounds on the packed particles in #buf

       @param[in] nparticles  Number of packed particles in #buf
       @param[in] stride      Size of one packed particle in bytes, a multiple
                              of 8
       @param[in] hdr         Byte offset of the destination rank in a packed
                              particle
       @param[in] particle_t  MPI type of one packed particle (@a stride bytes)
       @return Number of packed particles in #buf after routing. All of them
               are for this rank. */
   int RouteInternal(int nparticles, std::size_t stride, std::size_t hdr,
                     MPI_Datatype particle_t);

   /** @brief Partition the packed particles of #buf in place. The particles
       that cross the cutoff go to the end.

       @param[in] nparticles  Number of packed particles in #buf
       @param[in] stride      Size of one packed particle in bytes
       @param[in] hdr         Byte offset of the destination rank in a packed
                              particle
       @param[in] cutoff      First rank of the upper half of the current group
                              of ranks
       @param[in] send_hi     If true, send particles with rank >= @a cutoff,
                              otherwise send those with rank < @a cutoff
       @return Number of particles that stay (they are the first particles of
               #buf) */
   int Move(int nparticles, std::size_t stride, std::size_t hdr,
            unsigned int cutoff, bool send_hi);

   /** @brief Send the last @a nsend packed particles of #buf to a partner rank
       and receive packed particles from it

       The received particles replace the sent particles. If more particles
       arrive than were sent, #buf grows.

       @param[in] nkeep       Number of kept particles at the front of #buf
       @param[in] nsend       Number of particles to send, they follow the kept
                              particles
       @param[in] stride      Size of one packed particle in bytes
       @param[in] particle_t  MPI type of one packed particle
       @param[in] target      Rank to send to, and to receive from
       @param[in] recvn       Number of messages to receive: 0, 1, or 2 (the
                              second one comes from rank - 1)
       @param[in] msg_tag     Tag of the count message. The data message uses
                              @a msg_tag + 1.
       @return Number of particles in #buf: the kept particles, then the
               received particles */
   int Exchange(int nkeep, int nsend, std::size_t stride,
                MPI_Datatype particle_t, int target, int recvn, int msg_tag);
};

}

#endif // MFEM_USE_MPI
#endif // MFEM_CRYSTAL
