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
#pragma once

#include "../fe/fe_base.hpp"
#include "../../fem/fespace.hpp"

namespace mfem::future
{

/// Base class for parametric spaces
class ParameterSpace
{
public:
   ParameterSpace(int vdim = 1) : vdim(vdim)
   {
      dtq.FE = nullptr; dtq.IntRule = nullptr;
      dtq.mode = DofToQuad::FULL; dtq.nqpt = dtq.ndof = 0;
   }

   /// @brief Get vector dimension at each point
   ///
   /// This is the number of components at each point in the parametric space.
   int GetVDim() const { return vdim; }

   /// Get DofToQuad information
   const DofToQuad& GetDofToQuad() const { return dtq; }

   /// Get total size of the space (T-vector size)
   ///
   /// returns the true size vsize of the space
   virtual int GetTrueVSize() const = 0;

   /// Get local vector size (L-vector size)
   ///
   /// returns the local size of the space
   virtual int GetVSize() const = 0;

   /// Get spatial dimension
   ///
   /// returns always 1.
   constexpr int Dimension() const
   {
      return 1;
   }

   /// @brief Get T-vector to L-vector transformation
   ///
   /// returns identity by default that is lazy evaluated.
   virtual const Operator* GetProlongationMatrix() const
   {
      if (!prolongation)
      {
         prolongation.reset(new IdentityOperator(GetTrueVSize()));
      }
      return prolongation.get();
   }

   /// @brief Get L-vector to E-vector transformation
   /// @note This is a mock call to replicate interface of FiniteElementSpace.
   /// It should not be used by a user.
   ///
   /// returns identity by default that is lazy evaluated.
   virtual const Operator* GetElementRestriction(ElementDofOrdering) const
   {
      if (!elem_restr)
      {
         elem_restr.reset(new IdentityOperator(GetVSize()));
      }
      return elem_restr.get();
   }

   virtual const Operator* GetB() const = 0;

   virtual const Operator* GetBt() const = 0;

protected:
   int vdim;
   DofToQuad dtq;
   mutable std::unique_ptr<Operator> prolongation, elem_restr, B, Bt;
};

/// @brief Uniform parameter space
class UniformParameterSpace : public ParameterSpace
{
public:
   /// @brief Constructor for a uniform parameter space
   ///
   /// @param ir The integration rule of the integrator that reads the space.
   /// @param entity_dim The reference dimension of its entities, e.g.
   /// EntityTraits<entity_t>::Dimension(mesh).
   /// @param nentities The number of its entities, e.g.
   /// EntityTraits<entity_t>::Count(mesh).
   /// @param vdim The vector dimension at each point.
   /// @param used_in_tensor_product If true, the DofToQuad holds the points per
   /// axis, as the LocalQF backend needs, else all points of an entity.
   UniformParameterSpace(const IntegrationRule &ir, int entity_dim,
                         int nentities, int vdim,
                         bool used_in_tensor_product = true) :
      ParameterSpace(vdim)
   {
      const int nq = ir.GetNPoints();
      dtq.IntRule = &ir;
      dtq.mode = used_in_tensor_product ? DofToQuad::TENSOR : DofToQuad::FULL;
      dtq.nqpt = used_in_tensor_product ?
                 (int)floor(std::pow(nq, 1.0 / entity_dim) + 0.5) : nq;
      dtq.ndof = dtq.nqpt;

      tsize = vdim * nq * nentities;
      lsize = tsize;
   }

   /// @brief Constructor for a uniform parameter space on the elements of
   /// @a mesh, see above.
   UniformParameterSpace(Mesh &mesh, const IntegrationRule &ir, int vdim,
                         bool used_in_tensor_product = true) :
      UniformParameterSpace(ir, mesh.Dimension(), mesh.GetNE(), vdim,
                            used_in_tensor_product) {}

   int GetTrueVSize() const override
   {
      return tsize;
   }

   int GetVSize() const override
   {
      return lsize;
   }

   /// The data is at the points: E to Q is the identity.
   const Operator* GetB() const override
   {
      if (!B) { B.reset(new IdentityOperator(GetVSize())); }
      return B.get();
   }

   const Operator* GetBt() const override
   {
      if (!Bt) { Bt.reset(new IdentityOperator(GetVSize())); }
      return Bt.get();
   }

private:
   /// T-vector size
   int tsize;

   /// L-vector size
   int lsize;
};

/// @brief Parameter space with a varying number of entries per quadrature
/// point, read with Identity into a sparse_tensor parameter.
///
/// Point p = q + nq * e owns entries offsets[p] to offsets[p + 1] - 1, each
/// of vdim components and with an optional id, e.g. its material.
class SparseParameterSpace : public ParameterSpace
{
public:
   /// @param offsets The nq * ne + 1 offsets of the points.
   /// @param ids The id of each entry, or empty.
   /// @param vdim The components of one entry.
   SparseParameterSpace(const Array<int> &offsets, const Array<int> &ids,
                        int vdim = 1) :
      ParameterSpace(vdim), offsets(offsets), ids(ids)
   {
      MFEM_VERIFY(offsets.Size() > 0 && offsets[0] == 0,
                  "SparseParameterSpace: offsets must start at 0");
      nentries = offsets.Last();
      MFEM_VERIFY(ids.Size() == 0 || ids.Size() == nentries,
                  "SparseParameterSpace: one id per entry expected");
   }

   int GetTrueVSize() const override { return vdim * nentries; }

   int GetVSize() const override { return vdim * nentries; }

   /// Entries are read at the points, E to Q is the identity.
   const Operator* GetB() const override
   {
      if (!B) { B.reset(new IdentityOperator(GetVSize())); }
      return B.get();
   }

   const Operator* GetBt() const override
   {
      if (!Bt) { Bt.reset(new IdentityOperator(GetVSize())); }
      return Bt.get();
   }

   const Array<int> &GetOffsets() const { return offsets; }

   const Array<int> &GetIds() const { return ids; }

   int GetNumEntries() const { return nentries; }

private:
   Array<int> offsets, ids;
   int nentries;
};

class ParameterFunction : public Vector
{
public:
   ParameterFunction(ParameterSpace &space) :
      Vector(space.GetTrueVSize()),
      space(space)
   {}

   /// @brief Get the ParameterSpace
   const ParameterSpace& GetParameterSpace() const
   {
      return space;
   }

   using Vector::operator=;

private:
   /// the parametric space
   ParameterSpace &space;
};

} // namespace mfem::future
