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

#include "../../quadinterpolator.hpp"
#include "../../quadinterpolator_face.hpp"
#include "../../../general/enzyme.hpp"
#include "../../../linalg/dual.hpp"

#include "scratch_bank.hpp"

#include "../fielddescriptor.hpp"
#include "../util.hpp"
#include "../entity_utils.hpp"
#include "../integrator_ctx.hpp"

#include "../tuple.hpp"
using mfem::future::tuple;
using mfem::future::tuple_size;
using mfem::future::tuple_element;
using mfem::future::tuple_element_t;

namespace mfem::future
{

template <size_t N, size_t... Is>
constexpr std::array<bool, N> all_true_impl(std::index_sequence<Is...>)
{
   return {{((void)Is, true)...}};
}

template <size_t N>
constexpr std::array<bool, N> all_true()
{
   return all_true_impl<N>(std::make_index_sequence<N> {});
}

inline void InitBlockVector(BlockVector &v, const Array<int> &offsets)
{
   v.Update(offsets, Device::GetMemoryType());
   v.UseDevice(true);
   v = 0.0;
   v.SyncToBlocks();
}

/// Size each device Vector of @a v like the matching block of @a blocks.
template <size_t n>
inline void InitFromBlocks(std::array<Vector, n> &v, const BlockVector &blocks)
{
   for (size_t i = 0; i < n; i++)
   {
      v[i].UseDevice(true);
      v[i].SetSize(blocks.GetBlock(i).Size());
   }
}

/// Entries of a field on a SparseParameterSpace
struct SparseEntries
{
   const int *offsets = nullptr;
   const int *ids = nullptr;
   int nentries = 0;
};

/// The entries of a SparseParameterSpace field at the points of a Q-vector
struct SparseQEntries
{
   Array<int> offsets; ///< offsets of the Q-vector points
   Array<int> ids;     ///< empty if the space has no ids
   Array<int> marked;  ///< entries of the marked entities, empty if all
   int nentries = 0;

   SparseEntries Read() const
   {
      return { offsets.Read(), ids.Size() ? ids.Read() : nullptr, nentries };
   }
};

struct FieldBasis
{
   // E-vector -> Q-vector
   std::function<void(const Vector &, Vector &)> forward;

   // Q-vector -> E-vector
   std::function<void(const Vector &, Vector &)> transpose;

   /// Entries on a SparseParameterSpace, else null
   std::shared_ptr<const SparseQEntries> sparse;
};

/// Copy the blocks of the @a marked entities between a full vector (all
/// entities) and a compact one (marked entities only). Used by the Identity<>
/// and ParameterSpace bases, which have no interpolator to select entities.
///
///   to_compact = true:   y[k] = x[marked[k]]   full x    -> compact y
///   to_compact = false:  y[marked[k]] = x[k]   compact x -> full y
///                        (blocks of unmarked entities left unchanged)
inline void CopyMarkedEntities(const Vector &x, const Array<int> &marked,
                               Vector &y, const bool to_compact)
{
   // Nothing to do if there are no marked entities
   const int n = marked.Size();
   if (n == 0) { return; }
   const int compact_size = to_compact ? y.Size() : x.Size();
   const int per_entity = compact_size / n;
   MFEM_ASSERT(per_entity * n == compact_size,
               "the compact vector does not hold whole entity blocks");

   // Prepare vector pointers and entity indices
   const real_t *X = x.Read();
   real_t *Y = to_compact ? y.Write() : y.ReadWrite();
   const int *E = marked.Read();

   // Copy marked entities block between full and compact vectors: one block
   // of threads per marked entity k, whose values are contiguous in both
   // vectors. The block size is capped, the threads stride over the rest.
   const int threads = std::min(per_entity, MFEM_CUDA_BLOCKS);
   mfem::forall_2D(n, threads, 1, [=] MFEM_HOST_DEVICE(int k)
   {
      const int compact = per_entity * k, full = per_entity * E[k];
      MFEM_FOREACH_THREAD(c, x, per_entity)
      {
         if (to_compact) { Y[compact + c] = X[full + c]; } // compact <- full
         else { Y[full + c] = X[compact + c]; }            // full <- compact
      }
   });
}

/// Copy the entries @a marked, of @a vdim components each, between a vector of
/// all entries and a compact one, see CopyMarkedEntities().
///
///   to_compact = true:   y[j] = x[marked[j]]   all x     -> compact y
///   to_compact = false:  y[marked[j]] = x[j]   compact x -> all y
inline void CopySparseEntries(const Vector &x, const Array<int> &marked,
                              const int vdim, Vector &y, const bool to_compact)
{
   const int *M = marked.Read();
   const real_t *X = x.Read();
   real_t *Y = to_compact ? y.Write() : y.ReadWrite();
   mfem::forall(vdim * marked.Size(), [=] MFEM_HOST_DEVICE(int i)
   {
      const int c = i % vdim, all = c + vdim * M[i / vdim];
      if (to_compact) { Y[i] = X[all]; }
      else { Y[all] = X[i]; }
   });
}

/// The Q-vectors of the bases below hold the entities @a entities only, or
/// all of them if it is nullptr, as for the interpolators.
inline FieldBasis FromQI(const QuadratureInterpolator *qi,
                         QuadratureInterpolator::EvalFlags mode,
                         const Array<int> *entities)
{
   return
   {
      [qi, mode, entities](const Vector &xe, Vector &xq)
      {
         qi->SetOutputLayout(QVectorLayout::byVDIM);
         if (mode == QuadratureInterpolator::VALUES)
         {
            qi->Values(xe, xq, entities);
         }
         else
         {
            qi->Derivatives(xe, xq, entities);
         }
      },
      [qi, mode, entities](const Vector &yq, Vector &ye)
      {
         Vector empty;
         qi->SetOutputLayout(QVectorLayout::byVDIM);
         if (mode == QuadratureInterpolator::VALUES)
         {
            qi->AddMultTranspose(QuadratureInterpolator::VALUES, yq, empty, ye,
                                 entities);
         }
         else
         {
            qi->AddMultTranspose(QuadratureInterpolator::DERIVATIVES, empty, yq,
                                 ye, entities);
         }
      }
   };
}

// The face counterpart of FromQI(), for face E-vectors. The derivatives are
// the tangential ones, with respect to the reference coordinates of the face.
inline FieldBasis FromFaceQI(const FaceQuadratureInterpolator *qi,
                             QuadratureInterpolator::EvalFlags mode,
                             const Array<int> *entities)
{
   const bool values = (mode == QuadratureInterpolator::VALUES);
   const auto flag = values ? FaceQuadratureInterpolator::VALUES :
                     FaceQuadratureInterpolator::DERIVATIVES;
   return
   {
      [qi, values, flag, entities](const Vector &xe, Vector &xq)
      {
         Vector empty;
         qi->SetOutputLayout(QVectorLayout::byVDIM);
         qi->Mult(xe, flag, values ? xq : empty, values ? empty : xq, empty,
                  empty, entities);
      },
      [qi, values, flag, entities](const Vector &yq, Vector &ye)
      {
         Vector empty;
         qi->SetOutputLayout(QVectorLayout::byVDIM);
         qi->AddMultTranspose(flag, values ? yq : empty, values ? empty : yq,
                              ye, entities);
      }
   };
}

// VectorQuadratureSpace identity copy.
// The field is already quadrature point, so with no entity restriction is
// just aliased. If a list is provided, only the listed entities are copied
// to the compact Q-vector.
inline FieldBasis FromQS(const Array<int> *entities)
{
   if (!entities)
   {
      return
      {
         [](const Vector &xe, Vector &xq)
         {
            xq.NewMemoryAndSize(xe.GetMemory(), xe.Size(), false);
         },
         [](const Vector &yq, Vector &ye) { ye = yq; }
      };
   }
   return
   {
      [entities](const Vector &xe, Vector &xq)
      {
         CopyMarkedEntities(xe, *entities, xq, true); // gather to compact
      },
      [entities](const Vector &yq, Vector &ye)
      {
         CopyMarkedEntities(yq, *entities, ye, false); // scatter from compact
      }
   };
}

// User-defined parameter space B, mapping the E-vector to the Q-vector of
// all entities.
// B has no entity list, so with a list it is applied to all entities
// into a temporary, and then copied to the compact Q-vector.
inline FieldBasis FromPS(const Operator *B, const Operator *Bt,
                         const Array<int> *entities)
{
   if (!entities)
   {
      return
      {
         [B](const Vector &xe, Vector &xq) { B->Mult(xe, xq); },
         [Bt](const Vector &yq, Vector &ye) { Bt->Mult(yq, ye); }
      };
   }
   auto xq_all = std::make_shared<Vector>();
   xq_all->UseDevice(true);
   return
   {
      [B, entities, xq_all](const Vector &xe, Vector &xq)
      {
         xq_all->SetSize(B->Height());
         B->Mult(xe, *xq_all);
         CopyMarkedEntities(*xq_all, *entities, xq, true); // gather to compact
      },
      [Bt, entities, xq_all](const Vector &yq, Vector &ye)
      {
         xq_all->SetSize(Bt->Width());
         *xq_all = 0.0;
         CopyMarkedEntities(yq, *entities, *xq_all, false); // scatter from compact
         Bt->Mult(*xq_all, ye);
      }
   };
}

// SparseParameterSpace identity copy, nq points per entity.
// The entries are already per quadrature point, so with no entity
// restriction they are just aliased. If a list is provided, only the entries
// of the listed entities are copied to the compact Q-vector.
inline FieldBasis FromSparse(const SparseParameterSpace &s, const int nq,
                             const Array<int> *entities)
{
   MFEM_VERIFY(dynamic_cast<const IdentityOperator *>(s.GetB()),
               "SparseParameterSpace B must be the identity");
   auto d = std::make_shared<SparseQEntries>();
   if (!entities)
   {
      // Copies, a shared Memory would keep separate host/device flags
      d->offsets = s.GetOffsets();
      d->ids = s.GetIds();
      d->nentries = s.GetNumEntries();
      return
      {
         [](const Vector &xe, Vector &xq)
         {
            xq.NewMemoryAndSize(xe.GetMemory(), xe.Size(), false);
         },
         [](const Vector &yq, Vector &ye) { ye = yq; },
         d
      };
   }
   const int *offsets = s.GetOffsets().HostRead();
   const int *ids = s.GetIds().HostRead();
   d->offsets.Append(0);
   // Loop over the selected entities and mark their corresponding entries in the Q-vector.
   for (const int e : *entities)
   {
      for (int p = nq * e; p < nq * (e + 1); p++)
      {
         for (int j = offsets[p]; j < offsets[p + 1]; j++)
         {
            d->marked.Append(j);
            if (ids) { d->ids.Append(ids[j]); }
         }
         d->offsets.Append(d->marked.Size());
      }
   }
   d->nentries = d->marked.Size();
   const int vdim = s.GetVDim();
   return
   {
      [d, vdim](const Vector &xe, Vector &xq)
      {
         CopySparseEntries(xe, d->marked, vdim, xq, true);
      },
      [d, vdim](const Vector &yq, Vector &ye)
      {
         CopySparseEntries(yq, d->marked, vdim, ye, false);
      },
      d
   };
}

inline FieldBasis FieldBasisFromWeight(const IntegrationRule &ir)
{
   return
   {
      [&ir](const Vector &, Vector &xq)
      {
         const int nqp = ir.GetNPoints();
         MFEM_ASSERT(xq.Size() % nqp == 0, "weight block has unexpected size");
         const int ne = xq.Size() / nqp;
         const auto wref = ir.GetWeights().Read();
         auto xq_w = Reshape(xq.Write(), nqp, ne);
         mfem::forall(ne * nqp, [=] MFEM_HOST_DEVICE(int eq)
         {
            const int q = eq % nqp, e = eq / nqp;
            xq_w(q,e) = wref[q];
         });
      },
      [](const Vector &, Vector &) {}
   };
}

/// Broadcasts the orientation sign of each entity to its quadrature points,
/// to be consistent with tensor_arrays. The Q-vector holds the entities
/// @a entities only, or all of them if it is nullptr.
inline FieldBasis FieldBasisFromOrientation(const IntegrationRule &ir,
                                            const Vector &orientation,
                                            const Array<int> *entities)
{
   return
   {
      [&ir, &orientation, entities](const Vector &, Vector &xq)
      {
         const int nqp = ir.GetNPoints();
         const int ne = entities ? entities->Size() : orientation.Size();
         MFEM_ASSERT(xq.Size() == nqp * ne,
                     "orientation block has unexpected size");
         const auto s = orientation.Read();
         const int *E = entities ? entities->Read() : nullptr;
         auto xq_s = Reshape(xq.Write(), nqp, ne);
         mfem::forall(ne * nqp, [=] MFEM_HOST_DEVICE(int eq)
         {
            const int q = eq % nqp, e = eq / nqp;
            xq_s(q, e) = s[E ? E[e] : e];
         });
      },
      [](const Vector &, Vector &) {}
   };
}

/// The basis of the field @a f on the entities of type @a entity_t (see
/// Entity), at the points of @a ir. Its Q-vectors hold the entities
/// @a entities of the type, or all of them if it is nullptr.
template <typename entity_t>
inline const FieldBasis GetFieldBasis(const FieldDescriptor &f,
                                      const IntegrationRule &ir,
                                      QuadratureInterpolator::EvalFlags mode,
                                      const Array<int> *entities)
{
   return std::visit([&ir, &mode, entities](auto && arg) -> FieldBasis
   {
      using T = std::decay_t<decltype(arg)>;

      if constexpr (std::is_same_v<T, const FiniteElementSpace *> ||
                    std::is_same_v<T, const ParFiniteElementSpace *>)
      {
         constexpr RestrictionDescriptor r = EntityTraits<entity_t>::restriction;
         if constexpr (r.is_face_restriction)
         {
            return FromFaceQI(
               arg->GetFaceQuadratureInterpolator(ir, r.face_type), mode,
               entities);
         }
         else
         {
            return FromQI(arg->GetQuadratureInterpolator(ir), mode, entities);
         }
      }
      else if constexpr (std::is_same_v<T, const VectorQuadratureSpace *>)
      {
         return FromQS(entities);
      }
      else if constexpr (std::is_same_v<T, const ParameterSpace *>)
      {
         if (const auto *s = dynamic_cast<const SparseParameterSpace *>(arg))
         {
            return FromSparse(*s, ir.GetNPoints(), entities);
         }
         return FromPS(arg->GetB(), arg->GetBt(), entities);
      }
      else if constexpr (std::is_same_v<T, const IntegrationRule *>)
      {
         return FieldBasis{};
      }
      else
      {
         static_assert(dfem::always_false<T>, "internal error");
      }
   }, f.data);
}

/// The bases of the field operators @a fops on the entities of @a ctx (see
/// IntegratorContext::entities), see GetFieldBasis().
template <typename entity_t, typename fops_t, size_t nfops>
inline void create_fieldbases(
   fops_t &fops,
   const std::array<size_t, nfops> &fop_to_fd,
   const std::vector<FieldDescriptor> &fds,
   const IntegratorContext<entity_t> &ctx,
   std::array<FieldBasis, nfops> &bases)
{
   const IntegrationRule &ir = ctx.ir;
   // The bases follow the convention of the interpolators: nullptr stands
   // for all entities (a full list is 0, ..., nentities - 1), which keeps
   // their direct, non-indexed path.
   const bool all = ctx.marked_entities.Size() == ctx.nentities;
   const Array<int> *entities = all ? nullptr : &ctx.marked_entities;
   constexpr_for<0, nfops>([&](auto i)
   {
      const auto fop = get<i>(fops);
      using fop_t = std::decay_t<decltype(fop)>;

      const auto fd = fds[fop_to_fd[i]];

      constexpr QuadratureInterpolator::EvalFlags dummy_mode =
         QuadratureInterpolator::VALUES;
      if constexpr (is_identity_fop<fop_t>::value)
      {
         const SparseParameterSpace *s = GetSparseSpace(fd);
         MFEM_VERIFY(!s || s->GetOffsets().Size() ==
                     ctx.nentities * ir.GetNPoints() + 1,
                     "SparseParameterSpace offsets do not match the points");
         bases[i] = GetFieldBasis<entity_t>(fd, ir, dummy_mode, entities);
      }
      else if constexpr (is_weight_fop<fop_t>::value)
      {
         bases[i] = FieldBasisFromWeight(ir);
      }
      else if constexpr (is_orientation_fop<fop_t>::value)
      {
         MFEM_ASSERT(ctx.orientation, "orientation signs are missing");
         bases[i] = FieldBasisFromOrientation(ir, *ctx.orientation, entities);
      }
      else if constexpr (is_value_fop<fop_t>::value)
      {
         bases[i] = GetFieldBasis<entity_t>(fd, ir,
                                            QuadratureInterpolator::VALUES,
                                            entities);
      }
      else if constexpr (is_gradient_fop<fop_t>::value)
      {
         bases[i] = GetFieldBasis<entity_t>(
                       fd, ir, QuadratureInterpolator::DERIVATIVES, entities);
      }
   });
}

template <typename fops_t, size_t nfops>
inline void check_consistency(
   fops_t &fops,
   const std::array<size_t, nfops> &fop_to_fd,
   const std::vector<FieldDescriptor> &fields)
{
   constexpr_for<0, nfops>([&](auto i)
   {
      const auto input = get<i>(fops);
      using input_t = std::decay_t<decltype(input)>;

      const auto fd = fields[fop_to_fd[i]];

      if constexpr (is_identity_fop<input_t>::value)
      {
         MFEM_ASSERT(std::holds_alternative<const VectorQuadratureSpace *>(fd.data) ||
                     std::holds_alternative<const ParameterSpace *>(fd.data),
                     "Identity FieldOperator requested on non "
                     "VectorQuadratureSpace or ParameterSpace");
      }
      else if constexpr (is_weight_fop<input_t>::value ||
                         is_orientation_fop<input_t>::value)
      {
         MFEM_CONTRACT_VAR(fd);
      }
      else if constexpr (is_value_fop<input_t>::value)
      {
         MFEM_ASSERT(std::holds_alternative<const FiniteElementSpace *>(fd.data) ||
                     std::holds_alternative<const ParFiniteElementSpace *>(fd.data) ||
                     std::holds_alternative<const ParameterSpace *>(fd.data),
                     "Value FieldOperator requested on non "
                     "VectorQuadratureSpace");
      }
      else if constexpr (is_gradient_fop<input_t>::value)
      {
         MFEM_ASSERT(std::holds_alternative<const FiniteElementSpace *>(fd.data) ||
                     std::holds_alternative<const ParFiniteElementSpace *>(fd.data),
                     "Value FieldOperator requested on non "
                     "VectorQuadratureSpace");
      }
   });
}

template <size_t ninputs>
inline void interpolate(
   const std::array<size_t, ninputs> &input_to_infd,
   const std::array<FieldBasis, ninputs> &input_bases,
   const std::vector<Vector *> &xe,
   BlockVector &xq,
   const std::array<bool, ninputs> &conditional = all_true<ninputs>())
{
   constexpr_for<0, ninputs>([&](auto i)
   {
      if (!conditional.empty() && !conditional[i]) { return; }

      input_bases[i].forward(*xe[input_to_infd[i]], xq.GetBlock(i));
   });
}

/// Whether the input @a fop_t has the same quadrature point data on every
/// call, so that its block is filled once, see fill_constant_inputs().
template <typename fop_t>
constexpr bool is_constant_input_v =
   is_weight_fop<fop_t>::value || is_orientation_fop<fop_t>::value;

/// The inputs that interpolate() has to evaluate on every call.
/// Constant ones are skipped during interpolation.
template <typename inputs_t, size_t ninputs = tuple_size<inputs_t>::value>
constexpr std::array<bool, ninputs> varying_inputs()
{
   std::array<bool, ninputs> result {};
   constexpr_for<0, ninputs>([&](auto i)
   {
      using input_t = std::decay_t<decltype(get<i>(inputs_t {}))>;
      result[i] = !is_constant_input_v<input_t>;
   });
   return result;
}

/// Fill the blocks of @a xq of the constant inputs, see varying_inputs().
template <typename inputs_t, size_t ninputs>
inline void fill_constant_inputs(const std::array<FieldBasis, ninputs> &bases,
                                 BlockVector &xq)
{
   constexpr_for<0, ninputs>([&](auto i)
   {
      using input_t = std::decay_t<decltype(get<i>(inputs_t {}))>;
      if constexpr (is_constant_input_v<input_t>)
      {
         Vector empty;
         bases[i].forward(empty, xq.GetBlock(i));
      }
   });
}

/// The entries of the sparse fields of @a bases, empty for the others.
template <size_t n>
std::array<SparseEntries, n>
get_sparse_entries(const std::array<FieldBasis, n> &bases)
{
   std::array<SparseEntries, n> s {};
   for (size_t i = 0; i < n; i++)
   {
      if (bases[i].sparse) { s[i] = bases[i].sparse->Read(); }
   }
   return s;
}

template <size_t noutputs>
inline void integrate(
   const std::array<size_t, noutputs> &output_to_outfd,
   const std::array<FieldBasis, noutputs> &output_bases,
   const BlockVector &yq,
   std::vector<Vector *> &ye)
{
   constexpr_for<0, noutputs>([&](auto i)
   {
      output_bases[i].transpose(yq.GetBlock(i), *ye[output_to_outfd[i]]);
   });
}


template <typename T>
struct is_sparse_tensor : std::false_type {};

template <typename T, int... n>
struct is_sparse_tensor<sparse_tensor<T, n...>> : std::true_type {};

template <typename T>
constexpr bool is_sparse_tensor_v = is_sparse_tensor<T>::value;

template <typename T>
struct is_sparse_tensor_array : std::false_type {};

template <typename T, int... n>
struct is_sparse_tensor_array<sparse_tensor_array<T, n...>> : std::true_type {};

template <typename T>
constexpr bool is_sparse_tensor_array_v = is_sparse_tensor_array<T>::value;

/// Checks the sparse parameters of @a qfunc_t against the inputs @a inputs
/// and outputs @a outputs, with entries @a in and @a out. Only the action,
/// @a sparse_outputs, writes sparse outputs
template <typename qfunc_t, bool sparse_outputs = false, typename inputs_t,
          typename outputs_t, size_t N,
          size_t M = tuple_size<outputs_t>::value>
void VerifySparseEntries(const inputs_t &inputs,
                         const std::array<SparseEntries, N> &in,
                         const outputs_t &outputs,
                         const std::array<SparseEntries, M> &out = {})
{
   using params_t =
      typename get_function_signature<qfunc_t>::type::parameter_ts;
   // Parameter s against its field operator fop with entries e
   auto check = [](auto sc, const auto &fop, const SparseEntries &e)
   {
      constexpr size_t s = decltype(sc)::value;
      using param_t = std::remove_cv_t<std::remove_reference_t<
                      typename tuple_element<s, params_t>::type>>;
      if constexpr (is_sparse_tensor_v<param_t> ||
                    is_sparse_tensor_array_v<param_t>)
      {
         static_assert(is_identity_fop_v<std::decay_t<decltype(fop)>>,
                       "a sparse parameter needs an Identity field operator");
         static_assert(s < N || sparse_outputs,
                       "a sparse output is only supported in the action");
         MFEM_VERIFY(e.offsets, "sparse parameter " << s
                     << " needs a SparseParameterSpace");
         MFEM_VERIFY(param_t::total_tensor_size() == fop.vdim,
                     "sparse entry size does not match the "
                     "SparseParameterSpace vdim for parameter " << s);
      }
      else
      {
         MFEM_VERIFY(!e.offsets, "parameter " << s << " on a "
                     "SparseParameterSpace needs a sparse parameter");
      }
   };
   for_constexpr_host<N>([&](auto ic)
   {
      check(ic, get<ic.value>(inputs), in[ic.value]);
   });
   for_constexpr_host<M>([&](auto oc)
   {
      constexpr size_t o = oc.value;
      check(std::integral_constant<size_t, N + o> {}, get<o>(outputs), out[o]);
   });
}

namespace detail
{

template <typename T>
struct is_tensor_array : std::false_type {};

template <typename scalar_t, int ndims, int... Dims>
struct is_tensor_array<tensor_ndarray<scalar_t, ndims, Dims...>> :
                                                                 std::true_type {};

template <typename T>
struct is_tensor_array_mut : std::false_type {};

template <typename scalar_t, int ndims, int... Dims>
struct is_tensor_array_mut<tensor_ndarray<scalar_t, ndims, Dims...>> :
                                                                     std::bool_constant<!std::is_const_v<scalar_t>> {};


template <typename ndarray_t>
inline void set_layout_default(ndarray_t &a)
{
   if constexpr (ndarray_t::tensor_rank() == 0) { return; }

   constexpr std::size_t nd = ndarray_t::rank();
   constexpr std::size_t td = ndarray_t::tensor_rank();
   std::array<std::size_t, nd + td> perm{};

   if constexpr (td > 0)
   {
      for (std::size_t i = 0; i < td; i++) { perm[i] = nd + i; }
   }

   if constexpr (nd > 0)
   {
      for (std::size_t i = 0; i < nd; i++) { perm[td + i] = i; }
   }

   a.set_layout(perm);
}

template <typename ndarray_t>
inline void set_layout(ndarray_t& a, const std::vector<int>& layout)
{
   if constexpr (ndarray_t::tensor_rank() == 0) { return; }

   constexpr std::size_t nd = ndarray_t::rank();
   constexpr std::size_t td = ndarray_t::tensor_rank();
   constexpr std::size_t N  = nd + td;

   // missing means default
   if (layout.empty()) { set_layout_default(a); return; }

   MFEM_VERIFY(layout.size() == N,
               "layout size mismatch: expected " << N << " got " << layout.size());

   // TODO: make a version of set_layout that takes `std::vector<int>`
   std::array<std::size_t, N> perm{};
   for (std::size_t i = 0; i < N; i++)
   {
      MFEM_VERIFY(layout[i] >= 0, "layout index must be >=0");
      perm[i] = static_cast<std::size_t>(layout[i]);
   }

   a.set_layout(perm);
}

/// Primary template: intentionally undefined — gives a clear error for unsupported types.
template <typename T>
struct tensor_array_traits;

/// Matches tensor<scalar_t, sizes...>
template <typename scalar_t, int... sizes>
struct tensor_array_traits<tensor<scalar_t, sizes...>>
{
   using scalar_type = scalar_t;
   template <std::size_t ndims>
   using array_type = tensor_ndarray<scalar_t, ndims, sizes...>;
};

/// Matches tensor_ndarray<scalar_t, ndims, tensor_sizes...>
template <typename scalar_t, int ndims, int... tensor_sizes>
struct tensor_array_traits<tensor_ndarray<scalar_t, ndims, tensor_sizes...>>
{
   using scalar_type = scalar_t;
   template <std::size_t N>
   using array_type = tensor_ndarray<scalar_t, N, tensor_sizes...>;
};

/// Entry point: explicit tensor type T as template argument.
template <typename T, typename ptr_scalar_t, typename... dyn_sizes_t>
decltype(auto) make_tensor_array(ptr_scalar_t *ptr,
                                 const std::vector<int>* layout,
                                 dyn_sizes_t... dynamic_sizes)
{
   using traits = tensor_array_traits<T>;
   using array_t = typename traits::template array_type<sizeof...(dynamic_sizes)>;
   auto a = array_t(ptr, {std::size_t(dynamic_sizes)...});
   if (layout) { set_layout(a, *layout); }
   else        { set_layout_default(a); }
   return a;
}

/// Number of dynamic (array) dimensions of a quadrature function argument
/// type: tensor_array has one, tensor_ndarray<scalar_t, 2, ...> has two.
template <typename T>
struct qf_array_rank;

template <typename scalar_t, int... sizes>
struct qf_array_rank<tensor<scalar_t, sizes...>>
{
   static constexpr std::size_t value = 1;
};

template <typename scalar_t, int ndims, int... sizes>
struct qf_array_rank<tensor_ndarray<scalar_t, ndims, sizes...>>
{
   static constexpr std::size_t value = ndims;
};

template <typename T, int... n>
struct qf_array_rank<sparse_tensor_array<T, n...>>
{
   static constexpr std::size_t value = 1;
};

/// @brief Create the quadrature function view of a Q-vector block.
///
/// @a nscalars is the number of entries in the block, @a gnqp the number of
/// quadrature points it spans.
///
/// - A tensor_array (one dynamic dimension) gets the dynamic size {gnqp}; its
///   per point size is fixed by its tensor sizes.
/// - A tensor_ndarray with two dynamic dimensions gets the dynamic sizes
///   {n, gnqp}, with n = nscalars / (gnqp * tensor size). This allows a per
///   point extent that is only known at runtime, e.g. the vdim of a field. In
///   the default layout the tensor components are fastest, then n, then the
///   quadrature point, matching the byVDIM Q-vector layout.
/// - A sparse_tensor_array reads the entries @a sparse of the points.
template <typename T, typename ptr_scalar_t>
decltype(auto) make_qf_tensor_array(ptr_scalar_t *ptr,
                                    const std::vector<int>* layout,
                                    const int gnqp,
                                    const int nscalars,
                                    const SparseEntries &sparse = {})
{
   constexpr std::size_t rank = qf_array_rank<T>::value;
   static_assert(rank == 1 || rank == 2,
                 "quadrature function arguments support one or two dynamic "
                 "dimensions");
   if constexpr (is_sparse_tensor_array_v<T>)
   {
      MFEM_CONTRACT_VAR(layout);
      MFEM_CONTRACT_VAR(nscalars);
      return T{ptr, nullptr, sparse.offsets, sparse.ids, gnqp};
   }
   else if constexpr (rank == 1)
   {
      MFEM_CONTRACT_VAR(nscalars);
      return make_tensor_array<T>(ptr, layout, gnqp);
   }
   else
   {
      using array_t = typename tensor_array_traits<T>::template array_type<1>;
      constexpr int tsize = []
      {
         int p = 1;
         for (auto sz : array_t::tensor_sizes_array()) { p *= static_cast<int>(sz); }
         return p;
      }();
      const int extent = (gnqp > 0) ? nscalars / (gnqp * tsize) : 0;
      MFEM_ASSERT(extent * gnqp * tsize == nscalars,
                  "Q-vector block of size " << nscalars << " is not a multiple"
                  " of " << gnqp << " points times tensor size " << tsize);
      return make_tensor_array<T>(ptr, layout, extent, gnqp);
   }
}

template <typename qfunc_t, typename inputs_t, typename outputs_t>
struct supports_tensor_array_qfunc
{
   using qf_signature = typename get_function_signature<qfunc_t>::type;
   using qf_param_ts = typename qf_signature::parameter_ts;

   static constexpr int ninputs = tuple_size<inputs_t>::value;
   static constexpr int noutputs = tuple_size<outputs_t>::value;
   static constexpr int nparams = tuple_size<qf_param_ts>::value;

   template <std::size_t... Is>
   static constexpr bool InputsOk(std::index_sequence<Is...>)
   {
      return ((is_tensor_array<std::remove_cv_t<std::remove_reference_t<
               typename tuple_element<Is, qf_param_ts>::type>>>::value ||
               is_sparse_tensor_array_v<std::remove_cv_t<
               std::remove_reference_t<typename tuple_element<
               Is, qf_param_ts>::type>>>) && ...);
   }

   template <std::size_t... Is>
   static constexpr bool OutputsOk(std::index_sequence<Is...>)
   {
      return ((is_tensor_array_mut<std::remove_cv_t<std::remove_reference_t<
               typename tuple_element<ninputs + Is,
               qf_param_ts>::type>>>::value ||
               is_sparse_tensor_array_v<std::remove_cv_t<
               std::remove_reference_t<typename tuple_element<
               ninputs + Is, qf_param_ts>::type>>>) && ...);
   }

   static constexpr bool value =
      (nparams == ninputs + noutputs) &&
      InputsOk(std::make_index_sequence<ninputs> {}) &&
      OutputsOk(std::make_index_sequence<noutputs> {});
};

template <typename func_t, typename... arg_ts>
MFEM_HOST_DEVICE inline
auto qfunction_wrapper(func_t &f, arg_ts...args)
{
#ifdef MFEM_USE_ENZYME
   // Explicitly mark the strides and dynamic sizes of tensor arrays as integers for Enzyme.
   // In some cases, the type analysis may not correctly infer it.
   ([&](auto &a)
   {
      using array_t = std::decay_t<decltype(a)>;
      if constexpr (is_tensor_array<array_t>::value)
      {
         if constexpr (array_t::rank() > 0) { MFEM_ENZYME_INTEGER(a.dyn_sizes); }
         if constexpr (array_t::total_dims > 0) { MFEM_ENZYME_INTEGER(a.strides); }
      }
   }(args), ...);
#endif
   return f(args...);
}

template <std::size_t derivative_id, std::size_t I, typename Tuple, std::size_t... Is>
constexpr std::array<bool, sizeof...(Is)>
make_activity_array(std::index_sequence<Is...>)
{
   return { (static_cast<int>(derivative_id) ==
             std::decay_t<typename tuple_element<Is, Tuple>::type>::GetFieldId())... };
}

template <std::size_t derivative_id, typename inputs_t, std::size_t... Is>
constexpr auto make_activity_map_impl(std::index_sequence<Is...>)
{
   constexpr std::size_t N = sizeof...(Is);

   if constexpr (N == 0)
      return std::array<bool, 0> {};

   return make_activity_array<derivative_id, 0, inputs_t>
          (std::make_index_sequence<N> {});
}

template <std::size_t derivative_id, typename inputs_t>
constexpr auto make_activity_map(inputs_t)
{
   return make_activity_map_impl<derivative_id, inputs_t>(
             std::make_index_sequence<tuple_size<inputs_t>::value> {});
}

template <typename T>
struct qp_type_uses_dual : std::false_type {};

template <typename V, typename G>
struct qp_type_uses_dual<dual<V, G>> : std::true_type {};

template <typename S, int... Is>
struct qp_type_uses_dual<tensor<S, Is...>> : qp_type_uses_dual<S> {};

template <typename S, int ndims, int... Is>
struct qp_type_uses_dual<tensor_ndarray<S, ndims, Is...>>
                                                          : qp_type_uses_dual<std::remove_cv_t<S>> {};

template <typename S, int... n>
struct qp_type_uses_dual<sparse_tensor_array<S, n...>>
   : qp_type_uses_dual<std::remove_cv_t<S>> {};

template <typename T>
inline constexpr bool qp_type_uses_dual_v =
   qp_type_uses_dual<std::remove_cv_t<std::remove_reference_t<T>>>::value;

using native_dual_t = dual<real_t, real_t>;
static_assert(sizeof(native_dual_t) == 2 * sizeof(real_t),
              "native dual storage requires contiguous value/gradient layout");

inline int native_dual_vector_size(const int dual_count)
{
   return dual_count * static_cast<int>(sizeof(native_dual_t) / sizeof(real_t));
}

inline void ensure_native_dual_vector(Vector &v, const int dual_count)
{
   const int size = native_dual_vector_size(dual_count);
   if (v.Size() != size)
   {
      v.SetSize(size);
      v.UseDevice(true);
   }
}

inline native_dual_t *native_dual_vector_rw(Vector &v)
{
   return reinterpret_cast<native_dual_t *>(v.ReadWrite());
}

inline const native_dual_t *native_dual_vector_r(const Vector &v)
{
   return reinterpret_cast<const native_dual_t *>(v.Read());
}

inline native_dual_t *native_dual_vector_w(Vector &v)
{
   return reinterpret_cast<native_dual_t *>(v.Write());
}

static inline void pack_dual_from_primal_shadow(
   const real_t *primal,
   const real_t *shadow,
   dual<real_t, real_t> *out,
   const int n,
   const bool active)
{
   mfem::forall(n, [=] MFEM_HOST_DEVICE (int i)
   {
      out[i].value = primal[i];
      out[i].gradient = active ? shadow[i] : real_t(0);
   });
}

template <bool unpack_primal_values>
static void unpack_dual_to_real(
   const dual<real_t, real_t> *dual_out,
   real_t *yq,
   const int n)
{
   mfem::forall(n, [=] MFEM_HOST_DEVICE (int i)
   {
      yq[i] = unpack_primal_values ? dual_out[i].value : dual_out[i].gradient;
   });
}

template <typename decay_t, std::size_t I>
decltype(auto) make_native_dual_input(
   const BlockVector &xq,
   const BlockVector &shadow_xq,
   Vector &dual_storage,
   const std::vector<int> &layout,
   const SparseEntries &sparse,
   const int gnqp,
   const bool active)
{
   if constexpr (is_sparse_tensor_array_v<decay_t>)
   {
      // The gradients are read from the shadow, nothing to pack
      decay_t a = make_qf_tensor_array<decay_t>(
                     xq.GetBlock(I).Read(), &layout, gnqp, 0, sparse);
      if constexpr (qp_type_uses_dual_v<decay_t>)
      {
         a.ddata = active ? shadow_xq.GetBlock(I).Read() : nullptr;
      }
      return a;
   }
   else if constexpr (qp_type_uses_dual_v<decay_t>)
   {
      const int sz = xq.GetBlock(I).Size();
      ensure_native_dual_vector(dual_storage, sz);
      pack_dual_from_primal_shadow(
         xq.GetBlock(I).Read(), shadow_xq.GetBlock(I).Read(),
         native_dual_vector_w(dual_storage), sz, active);
      return make_qf_tensor_array<decay_t>(
                native_dual_vector_rw(dual_storage), &layout, gnqp, sz);
   }
   else
   {
      return make_qf_tensor_array<decay_t>(xq.GetBlock(I).Read(), &layout,
                                           gnqp, xq.GetBlock(I).Size());
   }
}

template <typename decay_t, std::size_t O>
decltype(auto) make_native_dual_output(
   BlockVector &yq,
   Vector &dual_storage,
   const std::vector<int> &layout,
   const SparseEntries &sparse,
   const int gnqp)
{
   if constexpr (qp_type_uses_dual_v<decay_t> &&
                 !is_sparse_tensor_array_v<decay_t>)
   {
      const int sz = yq.GetBlock(O).Size();
      ensure_native_dual_vector(dual_storage, sz);
      return make_qf_tensor_array<decay_t>(
                native_dual_vector_w(dual_storage), &layout, gnqp, sz);
   }
   else
   {
      return make_qf_tensor_array<decay_t>(yq.GetBlock(O).ReadWrite(), &layout,
                                           gnqp, yq.GetBlock(O).Size(), sparse);
   }
}

template <bool unpack_primal_values, typename decay_t, std::size_t O>
void finish_native_dual_output(
   BlockVector &yq,
   Vector &dual_storage)
{
   // A sparse output is written in place
   if constexpr (qp_type_uses_dual_v<decay_t> &&
                 !is_sparse_tensor_array_v<decay_t>)
   {
      unpack_dual_to_real<unpack_primal_values>(
         native_dual_vector_r(dual_storage),
         yq.GetBlock(O).Write(), yq.GetBlock(O).Size());
   }
   else if constexpr (!unpack_primal_values)
   {
      // A real-valued output has no tangent; it holds the primal value here.
      yq.GetBlock(O) = 0.0;
   }
}

template <typename T>
using qf_param_decay_t = std::remove_cv_t<std::remove_reference_t<T>>;

template <typename qf_param_ts, std::size_t... Is>
constexpr bool qf_signature_uses_dual_impl(std::index_sequence<Is...>)
{
   return (qp_type_uses_dual_v<qf_param_decay_t<
           typename tuple_element<Is, qf_param_ts>::type>> || ...);
}

template <typename qf_param_ts>
inline constexpr bool qf_signature_uses_dual_v =
   qf_signature_uses_dual_impl<qf_param_ts>(
      std::make_index_sequence<tuple_size<qf_param_ts>::value> {});

template <
   bool unpack_primal_values,
   typename qfunc_t,
   std::size_t... Is,
   std::size_t... Os>
inline void native_dual_evaluate_qfunc(
   const qfunc_t &qfunc,
   const BlockVector &xq,
   const BlockVector &shadow_xq,
   BlockVector &yq,
   int gnqp,
   const std::array<std::vector<int>, sizeof...(Is)> &in_layouts,
   const std::array<std::vector<int>, sizeof...(Os)> &out_layouts,
   const std::array<SparseEntries, sizeof...(Is)> &in_sparse,
   const std::array<SparseEntries, sizeof...(Os)> &out_sparse,
   const std::array<bool, sizeof...(Is)> *input_active,
   std::array<Vector, sizeof...(Is)> &dual_inputs,
   std::array<Vector, sizeof...(Os)> &dual_outputs,
   std::index_sequence<Is...>,
   std::index_sequence<Os...>)
{
   constexpr std::size_t ninputs = sizeof...(Is);
   constexpr std::size_t noutputs = sizeof...(Os);

   using qf_signature = typename get_function_signature<qfunc_t>::type;
   using qf_param_ts = typename qf_signature::parameter_ts;

   using input_decay_ts = std::tuple<qf_param_decay_t<
                          typename tuple_element<Is, qf_param_ts>::type>...>;
   using output_decay_ts = std::tuple<qf_param_decay_t<
                           typename tuple_element<ninputs + Os, qf_param_ts>::type>...>;

   auto inputs =
      std::make_tuple(
         make_native_dual_input<
         std::tuple_element_t<Is, input_decay_ts>, Is>(
            xq, shadow_xq, dual_inputs[Is], in_layouts[Is], in_sparse[Is], gnqp,
            input_active ? (*input_active)[Is] : false)...);

   auto outputs =
      std::make_tuple(
         make_native_dual_output<
         std::tuple_element_t<Os, output_decay_ts>, Os>(
            yq, dual_outputs[Os], out_layouts[Os], out_sparse[Os], gnqp)...);

   std::apply([&](auto &&...args) { qfunc(args...); },
   std::tuple_cat(inputs, outputs));

   constexpr_for<0, noutputs>([&](auto o)
   {
      finish_native_dual_output<
      unpack_primal_values,
      std::tuple_element_t<o, output_decay_ts>, o>(yq, dual_outputs[o]);
   });
}

template <typename qfunc_t, std::size_t... Is, std::size_t... Os>
inline void call_qfunc(
   const qfunc_t &qfunc,
   const BlockVector &xq,
   BlockVector &yq,
   int gnqp,
   const std::array<std::vector<int>, sizeof...(Is)> &in_layouts,
   const std::array<std::vector<int>, sizeof...(Os)> &out_layouts,
   const std::array<SparseEntries, sizeof...(Is)> &in_sparse,
   const std::array<SparseEntries, sizeof...(Os)> &out_sparse,
   std::array<Vector, sizeof...(Is)> &dual_input_storage,
   std::array<Vector, sizeof...(Os)> &dual_output_storage,
   std::index_sequence<Is...> is,
   std::index_sequence<Os...> os)
{
   using qf_signature = typename get_function_signature<qfunc_t>::type;
   using qf_param_ts = typename qf_signature::parameter_ts;

   if constexpr (qf_signature_uses_dual_v<qf_param_ts>)
   {
      native_dual_evaluate_qfunc<true, qfunc_t>(
         qfunc, xq, xq, yq, gnqp, in_layouts, out_layouts, in_sparse,
         out_sparse, nullptr,
         dual_input_storage, dual_output_storage, is, os);
   }
   else
   {
      MFEM_CONTRACT_VAR(dual_input_storage);
      MFEM_CONTRACT_VAR(dual_output_storage);
      constexpr std::size_t ninputs = sizeof...(Is);

      auto inputs =
         std::make_tuple(
            make_qf_tensor_array<qf_param_decay_t<
            typename tuple_element<Is, qf_param_ts>::type>>(
               xq.GetBlock(Is).Read(), &in_layouts[Is], gnqp,
               xq.GetBlock(Is).Size(), in_sparse[Is])...);

      auto outputs =
         std::make_tuple(
            make_qf_tensor_array<qf_param_decay_t<
            typename tuple_element<ninputs + Os, qf_param_ts>::type>>(
               yq.GetBlock(Os).ReadWrite(), &out_layouts[Os], gnqp,
               yq.GetBlock(Os).Size(), out_sparse[Os])...);

      std::apply([&](auto &&...args) { qfunc(args...); },
      std::tuple_cat(inputs, outputs));
   }
}

template <
   size_t derivative_id,
   typename qfunc_t,
   typename inputs_t,
   typename outputs_t,
   std::size_t... Is,
   std::size_t... Os>
inline void native_dual_fwddiff(
   const qfunc_t &qfunc,
   const BlockVector &xq,
   const BlockVector &shadow_xq,
   BlockVector &yq,
   const int &gnqp,
   const std::array<std::vector<int>, sizeof...(Is)> &in_layouts,
   const std::array<std::vector<int>, sizeof...(Os)> &out_layouts,
   const std::array<SparseEntries, sizeof...(Is)> &in_sparse,
   std::array<Vector, sizeof...(Is)> &dual_input_storage,
   std::array<Vector, sizeof...(Os)> &dual_output_storage,
   std::index_sequence<Is...> is,
   std::index_sequence<Os...> os)
{
   constexpr auto activity_map = make_activity_map<derivative_id>(inputs_t {});
   native_dual_evaluate_qfunc<false, qfunc_t>(
      qfunc, xq, shadow_xq, yq, gnqp, in_layouts, out_layouts, in_sparse, {},
      &activity_map,
      dual_input_storage, dual_output_storage, is, os);
}

#ifdef MFEM_USE_ENZYME
namespace enzyme_detail
{

template <auto wrapper_fn, typename qf_return_t, typename... AccArgs>
MFEM_FORCE_INLINE inline void
do_enzyme_call(AccArgs... acc)
{
   __enzyme_fwddiff<qf_return_t>(wrapper_fn, acc..., enzyme_runtime_activity);
}

template <auto wrapper_fn, typename qf_return_t,
          size_t CurO, size_t NO,
          typename primals_t, typename derivs_t,
          typename... AccArgs>
MFEM_FORCE_INLINE inline void
process_outputs(primals_t &primals, derivs_t &derivs, AccArgs... acc)
{
   if constexpr (CurO == NO)
   {
      do_enzyme_call<wrapper_fn, qf_return_t>(acc...);
   }
   else
   {
      process_outputs<wrapper_fn, qf_return_t, CurO + 1, NO>(
         primals, derivs,
         acc...,
         enzyme_dupnoneed,
         &std::get<CurO>(primals),
         &std::get<CurO>(derivs));
   }
}

template <auto wrapper_fn, typename qf_return_t,
          size_t CurI, size_t NI, bool... ActivityMap,
          typename inputs_t, typename shadows_t,
          typename primals_t, typename derivs_t,
          typename... AccArgs>
MFEM_FORCE_INLINE inline void
process_inputs(inputs_t &inputs, shadows_t &shadows,
               primals_t &primals, derivs_t &derivs,
               AccArgs... acc)
{
   if constexpr (CurI == NI)
   {
      constexpr size_t NO = std::tuple_size_v<primals_t>;
      process_outputs<wrapper_fn, qf_return_t, 0, NO>(
         primals, derivs, acc...);
   }
   else
   {
      constexpr bool active =
         std::array<bool, sizeof...(ActivityMap)> {ActivityMap...} [CurI];

      if constexpr (active)
      {
         process_inputs<wrapper_fn, qf_return_t, CurI + 1, NI, ActivityMap...>(
            inputs, shadows, primals, derivs,
            acc...,
            enzyme_dup,
            &std::get<CurI>(inputs),
            &std::get<CurI>(shadows));
      }
      else
      {
         // Inactive inputs are passed as enzyme_dup with their (zeroed) shadow,
         // NOT as enzyme_const. Enzyme_const is unsafe here: when an inactive
         // tensor_array is read through its copying accessor (e.g. J(q) ->
         // get_tensor copies into a local tensor, then det(J)), Enzyme fails to
         // zero the shadow of that local copy and propagates a primal-valued
         // tangent (effectively dJ = J), injecting a spurious derivative term.
         // Needed for the 'mass_diffusion_global_qf' tests in
         // tests/unit/dfem/test_multiple_outputs.cpp.
#if 1
         process_inputs<wrapper_fn, qf_return_t, CurI + 1, NI, ActivityMap...>(
            inputs, shadows, primals, derivs,
            acc...,
            enzyme_dup,
            &std::get<CurI>(inputs),
            &std::get<CurI>(shadows));
#else

         process_inputs<wrapper_fn, qf_return_t, CurI + 1, NI, ActivityMap...>(
            inputs, shadows, primals, derivs,
            acc...,
            enzyme_const,
            &std::get<CurI>(inputs));
#endif
      }
   }
}

} // namespace enzyme_detail

template <size_t derivative_id, typename qfunc_t, typename qfunc_shadow_t,
          typename inputs_t, typename outputs_t,
          std::size_t... Is, std::size_t... Os>
inline void enzyme_fwddiff(
   qfunc_t &qfunc,
   qfunc_shadow_t &qfunc_shadow,
   const BlockVector &xq,
   const BlockVector &shadow_xq,
   BlockVector &yq,
   const int &gnqp,
   const std::array<std::vector<int>, sizeof...(Is)>& in_layouts,
   const std::array<std::vector<int>, sizeof...(Os)>& out_layouts,
   const std::array<SparseEntries, sizeof...(Is)> &in_sparse,
   std::array<Vector, sizeof...(Os)> &primal_storage,
   std::index_sequence<Is...>,
   std::index_sequence<Os...>)
{
   constexpr std::size_t ninputs  = sizeof...(Is);

   using qf_signature = typename get_function_signature<qfunc_t>::type;
   using qf_param_ts  = typename qf_signature::parameter_ts;
   using qf_return_t  = typename qf_signature::return_t;

   constexpr auto activity_map = make_activity_map<derivative_id>(inputs_t {});
   static_assert(activity_map.size() == ninputs, "activity map size mismatch");

   auto inputs = std::make_tuple(
                    make_qf_tensor_array<std::remove_cv_t<std::remove_reference_t<
                    typename tuple_element<Is, qf_param_ts>::type>>>(
                       xq.GetBlock(Is).Read(), &in_layouts[Is], gnqp,
                       xq.GetBlock(Is).Size(), in_sparse[Is])...);

   auto shadows = std::make_tuple(
                     make_qf_tensor_array<std::remove_cv_t<std::remove_reference_t<
                     typename tuple_element<Is, qf_param_ts>::type>>>(
                        shadow_xq.GetBlock(Is).Read(), &in_layouts[Is], gnqp,
                        shadow_xq.GetBlock(Is).Size(), in_sparse[Is])...);

   ((primal_storage[Os].UseDevice(true)), ...);
   ((primal_storage[Os].SetSize(yq.GetBlock(Os).Size())), ...);

   auto primals_out = std::make_tuple(
                         make_qf_tensor_array<std::remove_cv_t<std::remove_reference_t<
                         typename tuple_element<ninputs + Os, qf_param_ts>::type>>>(
                            primal_storage[Os].Write(), &out_layouts[Os], gnqp,
                            primal_storage[Os].Size())...);

   auto derivs_out = std::make_tuple(
                        make_qf_tensor_array<std::remove_cv_t<std::remove_reference_t<
                        typename tuple_element<ninputs + Os, qf_param_ts>::type>>>(
                           yq.GetBlock(Os).Write(), &out_layouts[Os], gnqp,
                           yq.GetBlock(Os).Size())...);

   using wrapper_fn_t = qf_return_t (*)(
                           qfunc_t &,
                           std::remove_reference_t<decltype(std::get<Is>(inputs))>...,
                           std::remove_reference_t<decltype(std::get<Os>(primals_out))>...);

   constexpr wrapper_fn_t wrapper_fn =
      qfunction_wrapper<qfunc_t,
      std::remove_reference_t<decltype(std::get<Is>(inputs))>...,
      std::remove_reference_t<decltype(std::get<Os>(primals_out))>...>;

   // wrapper_fn travels as a non-type template parameter throughout without
   // being stored.
   if constexpr (qfunc_uses_scratch_v<qfunc_t>)
   {
      enzyme_detail::process_inputs<
      wrapper_fn,
      qf_return_t,
      0,
      ninputs,
      activity_map[Is]...
      >(inputs, shadows,
        primals_out, derivs_out,
        enzyme_dup, &qfunc, &qfunc_shadow
       );
   }
   else
   {
      MFEM_CONTRACT_VAR(qfunc_shadow);
      enzyme_detail::process_inputs<
      wrapper_fn,
      qf_return_t,
      0,
      ninputs,
      activity_map[Is]...
      >(inputs, shadows,
        primals_out, derivs_out,
        enzyme_const, &qfunc
       );
   }
}

// Specialization for qfuncs that do not use scratch, so we don't need to pass a shadow.
// Internally, this specialization creates a dummy shadow and calls the general enzyme_fwddiff.
template <size_t derivative_id, typename qfunc_t, typename inputs_t, typename outputs_t,
          std::size_t... Is, std::size_t... Os>
inline void enzyme_fwddiff(
   qfunc_t &qfunc,
   const BlockVector &xq,
   const BlockVector &shadow_xq,
   BlockVector &yq,
   const int &gnqp,
   const std::array<std::vector<int>, sizeof...(Is)>& in_layouts,
   const std::array<std::vector<int>, sizeof...(Os)>& out_layouts,
   const std::array<SparseEntries, sizeof...(Is)> &in_sparse,
   std::array<Vector, sizeof...(Os)> &primal_storage,
   std::index_sequence<Is...> is,
   std::index_sequence<Os...> os)
{
   static_assert(!qfunc_uses_scratch_v<qfunc_t>,
                 "Should not be reaching this specialization for qfuncs that use scratch!");
   unused_qfunc_shadow qfunc_shadow;
   enzyme_fwddiff<derivative_id, qfunc_t, unused_qfunc_shadow, inputs_t,
                  outputs_t>(qfunc, qfunc_shadow, xq, shadow_xq, yq, gnqp,
                             in_layouts, out_layouts, in_sparse,
                             primal_storage, is, os);
}

#endif // MFEM_USE_ENZYME

template <
   size_t derivative_id,
   typename qfunc_t,
   typename qfunc_shadow_t,
   typename inputs_t,
   typename outputs_t,
   std::size_t... Is,
   std::size_t... Os>
inline void fwddiff(
   qfunc_t &qfunc,
   qfunc_shadow_t &qfunc_shadow,
   const BlockVector &xq,
   const BlockVector &shadow_xq,
   BlockVector &yq,
   const int &gnqp,
   const std::array<std::vector<int>, sizeof...(Is)> &in_layouts,
   const std::array<std::vector<int>, sizeof...(Os)> &out_layouts,
   const std::array<SparseEntries, sizeof...(Is)> &in_sparse,
   std::array<Vector, sizeof...(Os)> &primal_storage,
   std::array<Vector, sizeof...(Is)> &dual_input_storage,
   std::array<Vector, sizeof...(Os)> &dual_output_storage,
   std::index_sequence<Is...> is,
   std::index_sequence<Os...> os)
{
#ifdef MFEM_USE_ENZYME
   MFEM_CONTRACT_VAR(dual_input_storage);
   MFEM_CONTRACT_VAR(dual_output_storage);
   enzyme_fwddiff<derivative_id, qfunc_t, qfunc_shadow_t, inputs_t, outputs_t>(
      qfunc, qfunc_shadow, xq, shadow_xq, yq, gnqp, in_layouts, out_layouts,
      in_sparse,
      primal_storage, is, os);
#else
   MFEM_CONTRACT_VAR(qfunc_shadow);
   MFEM_CONTRACT_VAR(primal_storage);
   native_dual_fwddiff<derivative_id, qfunc_t, inputs_t, outputs_t>(
      qfunc, xq, shadow_xq, yq, gnqp, in_layouts, out_layouts, in_sparse,
      dual_input_storage, dual_output_storage, is, os);
#endif
}

template <
   size_t derivative_id,
   typename qfunc_t,
   typename inputs_t,
   typename outputs_t,
   std::size_t... Is,
   std::size_t... Os>
inline void fwddiff(
   qfunc_t &qfunc,
   const BlockVector &xq,
   const BlockVector &shadow_xq,
   BlockVector &yq,
   const int &gnqp,
   const std::array<std::vector<int>, sizeof...(Is)> &in_layouts,
   const std::array<std::vector<int>, sizeof...(Os)> &out_layouts,
   const std::array<SparseEntries, sizeof...(Is)> &in_sparse,
   std::array<Vector, sizeof...(Os)> &primal_storage,
   std::array<Vector, sizeof...(Is)> &dual_input_storage,
   std::array<Vector, sizeof...(Os)> &dual_output_storage,
   std::index_sequence<Is...> is,
   std::index_sequence<Os...> os)
{
#ifdef MFEM_USE_ENZYME
   static_assert(!qfunc_uses_scratch_v<qfunc_t>,
                 "Should not be reaching this specialization for qfuncs that use scratch!");
   unused_qfunc_shadow qfunc_shadow;
   fwddiff<derivative_id, qfunc_t, unused_qfunc_shadow, inputs_t, outputs_t>(
      qfunc, qfunc_shadow, xq, shadow_xq, yq, gnqp, in_layouts, out_layouts,
      in_sparse,
      primal_storage, dual_input_storage, dual_output_storage, is, os);
#else
   MFEM_CONTRACT_VAR(primal_storage);
   native_dual_fwddiff<derivative_id, qfunc_t, inputs_t, outputs_t>(
      qfunc, xq, shadow_xq, yq, gnqp, in_layouts, out_layouts, in_sparse,
      dual_input_storage, dual_output_storage, is, os);
#endif
}

} // namespace detail

// Create quadrature function fop to fields map
template <typename fops_t, size_t N = tuple_size<fops_t>::value, size_t M>
void create_fop_to_fd(const fops_t &fops,
                      const std::vector<FieldDescriptor> &fields,
                      std::array<size_t, M> &fop_to_fd)
{
   static_assert(N == M, "sizes must match");
   constexpr_for<0, N>([&](auto i)
   {
      const auto fop = get<i>(fops);
      fop_to_fd[i] = std::numeric_limits<size_t>::max();
      for (size_t j = 0; j < fields.size(); j++)
      {
         // TODO: output.GetFieldId() should probably store/return size_t
         if (static_cast<int>(fields[j].id) == fop.GetFieldId())
         {
            fop_to_fd[i] = j;
         }
      }
      // Handle Weight type. There is no FieldDescriptor for the weight.
      // TODO: Create weight descriptor for the weight for internal use?
      // TODO: this is a hack...
      if (is_weight_fop<std::remove_cv_t<decltype(fop)>>::value ||
          is_orientation_fop<std::remove_cv_t<decltype(fop)>>::value)
      {
         fop_to_fd[i] = 0;
      }
      else if (fop_to_fd[i] == std::numeric_limits<size_t>::max())
      {
         MFEM_ABORT("not found");
      }
   });
}

template <typename fops_t, size_t nfops>
void create_qlayouts(const fops_t &fops,
                     const std::unordered_map<std::type_index, std::vector<int>> &a,
                     std::array<std::vector<int>, nfops> &b)
{
   const auto &fops_ref = fops;
   constexpr_for<0, nfops>([&](auto i)
   {
      const auto fop = get<i>(fops_ref);
      using fop_t = std::decay_t<decltype(fop)>;
      auto it = a.find(std::type_index(typeid(fop_t)));
      if (it != a.end()) { b[i] = it->second; }
      else               { b[i].clear(); }
   });
}

///////////////////////////////////////////////////////////////////////////////
// Zero-copy view of a contiguous block as a tensor<T>
template<typename T> inline
MFEM_HOST_DEVICE const tensor<T>& as_tensor(const T* ptr)
{
   return *std::launder(reinterpret_cast<const tensor<T>*>(ptr));
}

template<typename T> inline
MFEM_HOST_DEVICE tensor<T>& as_tensor(T* ptr)
{
   return *std::launder(reinterpret_cast<tensor<T>*>(ptr));
}

// Zero-copy view of a contiguous block as a tensor<T, n1>
template<typename T, int n1> inline
MFEM_HOST_DEVICE const tensor<T, n1>& as_tensor(const T* ptr)
{
   return *std::launder(reinterpret_cast<const tensor<T, n1>*>(ptr));
}

template<typename T, int n1> inline
MFEM_HOST_DEVICE tensor<T, n1>& as_tensor(T* ptr)
{
   return *std::launder(reinterpret_cast<tensor<T, n1>*>(ptr));
}

// Zero-copy view of a contiguous block as a tensor<T, n1, n2>
template<typename T, int n1, int n2> inline
MFEM_HOST_DEVICE const tensor<T, n1, n2>& as_tensor(const T* ptr)
{
   return *std::launder(reinterpret_cast<const tensor<T, n1, n2>*>(ptr));
}

template<typename T, int n1, int n2> inline
MFEM_HOST_DEVICE tensor<T, n1, n2>& as_tensor(T* ptr)
{
   return *std::launder(reinterpret_cast<tensor<T, n1, n2>*>(ptr));
}

// Zero-copy view of a contiguous block as a tensor<T, n1, n2, n3>
template<typename T, int n1, int n2, int n3> inline
MFEM_HOST_DEVICE const tensor<T, n1, n2, n3>& as_tensor(const T* ptr)
{
   return *std::launder(reinterpret_cast<const tensor<T, n1, n2, n3>*>(ptr));
}

template<typename T, int n1, int n2, int n3> inline
MFEM_HOST_DEVICE tensor<T, n1, n2, n3>& as_tensor(T* ptr)
{
   return *std::launder(reinterpret_cast<tensor<T, n1, n2, n3>*>(ptr));
}

// Zero-copy view of a contiguous block as a tensor<T, n1, n2, n3, n4>
template<typename T, int n1, int n2, int n3, int n4> inline
MFEM_HOST_DEVICE const tensor<T, n1, n2, n3, n4>& as_tensor(const T* ptr)
{
   return *std::launder(reinterpret_cast<const tensor<T, n1, n2, n3, n4>*>(ptr));
}

template<typename T, int n1, int n2, int n3, int n4> inline
MFEM_HOST_DEVICE tensor<T, n1, n2, n3, n4>& as_tensor(T* ptr)
{
   return *std::launder(reinterpret_cast<tensor<T, n1, n2, n3, n4>*>(ptr));
}

// Generic zero-copy view using an explicit tensor type (e.g. tensor<real_t, DIM, DIM>)
template <typename Tensor> inline
MFEM_HOST_DEVICE Tensor& as_tensor(real_t* ptr)
{
   return *std::launder(reinterpret_cast<Tensor*>(ptr));
}

template <typename Tensor> inline
MFEM_HOST_DEVICE const Tensor& as_tensor(const real_t* ptr)
{
   return *std::launder(reinterpret_cast<const Tensor*>(ptr));
}

///////////////////////////////////////////////////////////////////////////////
template<typename T>
struct is_std_tuple : std::false_type {};

template<typename... Ts>
struct is_std_tuple<std::tuple<Ts...>> : std::true_type {};

template<typename T>
inline constexpr bool is_std_tuple_v = is_std_tuple<T>::value;

///////////////////////////////////////////////////////////////////////////////
struct Unused
{
   MFEM_HOST_DEVICE int operator[](int) { return int{}; }
};
template<size_t N, size_t M, typename T>
using reg_array_t = std::conditional_t<N == 0, Unused, std::array<T, N + M>>;

///////////////////////////////////////////////////////////////////////////////
template <typename...> struct static_type;


///////////////////////////////////////////////////////////////////////////////
template <typename func_t, typename args_t, int... Is>
MFEM_HOST_DEVICE static void call_qfunc_no_move_impl(
   const func_t &func, args_t &args, std::integer_sequence<int, Is...>)
{
   (void)func(get<Is>(args)...);
}

template <typename func_t, typename args_t>
MFEM_HOST_DEVICE static void call_qfunc_no_move(const func_t &func,
                                                args_t &args)
{
   constexpr int nargs = static_cast<int>(tuple_size<args_t>::value);
   call_qfunc_no_move_impl(func, args, std::make_integer_sequence<int, nargs> {});
}

template <typename qfunc_t, typename... Args>
inline MFEM_FORCE_INLINE
MFEM_HOST_DEVICE static void enzyme_fwddiff_wrapper(qfunc_t *qf, Args &...args)
{
   (*qf)(args...);
}

#ifdef MFEM_USE_ENZYME
/// Machinery for a pointwise forward-mode call whose per-argument activity is
/// known at compile time: inactive arguments are marked `enzyme_const` instead
/// of being `enzyme_dup`'d with a zero tangent, so Enzyme does not emit (nor
/// the qfunction pay for) the tangent of everything they feed. For a matrix-free
/// Jacobian action this is the difference between differentiating only the
/// trial field and differentiating the whole geometry chain as well.
namespace pointwise_enzyme_detail
{

/// The activity markers have to appear literally in the __enzyme_fwddiff
/// argument list - Enzyme cannot trace a marker that arrived through a function
/// parameter of a call it did not inline. The list is therefore accumulated by
/// always_inline recursion (the always-inliner runs even at -O0) and is only
/// spelled out in the leaf below.
///
/// Phase 2: after `enzyme_interleave`, the shadow of every dup'd argument, in
/// argument order.
template <auto fn, std::size_t Cur, std::size_t N, bool... Dup,
          typename shadow_t, typename... Acc>
MFEM_FORCE_INLINE
MFEM_HOST_DEVICE static void append_shadows(shadow_t &shadow_args, Acc... acc)
{
   if constexpr (Cur == N)
   {
      // No enzyme_runtime_activity: every argument's activity is already fixed
      // at compile time by the mask, so the runtime shadow-aliasing checks it
      // would emit are dead weight - and on device they cost registers and
      // branches inside the innermost quadrature-point loop.
      __enzyme_fwddiff<void>(fn, acc...);
   }
   else if constexpr (std::array<bool, sizeof...(Dup)> {Dup...} [Cur])
   {
      append_shadows<fn, Cur + 1, N, Dup...>(
         shadow_args, acc..., &get<int(Cur)>(shadow_args));
   }
   else
   {
      append_shadows<fn, Cur + 1, N, Dup...>(shadow_args, acc...);
   }
}

/// Phase 1: one activity marker per primal argument. Markers are emitted per
/// argument rather than as sticky groups so that the mask can alternate freely
/// without reordering the qfunction's parameters.
template <auto fn, bool Scratch, std::size_t Cur, std::size_t N, bool... Dup,
          typename qfunc_shadow_t, typename primal_t, typename shadow_t,
          typename... Acc>
MFEM_FORCE_INLINE
MFEM_HOST_DEVICE static void append_primals(qfunc_shadow_t *qfunc_shadow,
                                            primal_t &primal_args,
                                            shadow_t &shadow_args,
                                            Acc... acc)
{
   if constexpr (Cur == N)
   {
      // The qfunction's own shadow, when it has one, leads the shadow list
      // because its primal leads the primal list.
      if constexpr (Scratch)
      {
         append_shadows<fn, 0, N, Dup...>(
            shadow_args, acc..., enzyme_interleave, qfunc_shadow);
      }
      else
      {
         append_shadows<fn, 0, N, Dup...>(
            shadow_args, acc..., enzyme_interleave);
      }
   }
   else if constexpr (std::array<bool, sizeof...(Dup)> {Dup...} [Cur])
   {
      append_primals<fn, Scratch, Cur + 1, N, Dup...>(
         qfunc_shadow, primal_args, shadow_args,
         acc..., enzyme_dup, &get<int(Cur)>(primal_args));
   }
   else
   {
      append_primals<fn, Scratch, Cur + 1, N, Dup...>(
         qfunc_shadow, primal_args, shadow_args,
         acc..., enzyme_const, &get<int(Cur)>(primal_args));
   }
}

} // namespace pointwise_enzyme_detail

template <bool... Dup, typename qfunc_t, typename qfunc_shadow_t,
          typename primal_t, typename shadow_t, int... Is>
MFEM_FORCE_INLINE
MFEM_HOST_DEVICE static void call_enzyme_fwddiff_active_impl(
   qfunc_t &qfunc,
   qfunc_shadow_t &qfunc_shadow,
   primal_t &primal_args,
   shadow_t &shadow_args,
   std::integer_sequence<int, Is...>)
{
   constexpr std::size_t nargs = sizeof...(Is);
   static_assert(sizeof...(Dup) == nargs,
                 "activity mask must cover every q-function parameter");

   constexpr auto fn = &enzyme_fwddiff_wrapper<
                       qfunc_t, std::remove_reference_t<decltype(get<Is>(primal_args))>...>;

   constexpr bool scratch = detail::qfunc_uses_scratch_v<qfunc_t>;
   if constexpr (scratch)
   {
      pointwise_enzyme_detail::append_primals<fn, true, 0, nargs, Dup...>(
         &qfunc_shadow, primal_args, shadow_args, enzyme_dup, &qfunc);
   }
   else
   {
      pointwise_enzyme_detail::append_primals<fn, false, 0, nargs, Dup...>(
         &qfunc_shadow, primal_args, shadow_args, enzyme_const, &qfunc);
   }
}

/// Forward-mode q-function call with a compile-time activity mask covering all
/// `nargs` q-function parameters (inputs and outputs). Only the arguments whose
/// mask entry is true are differentiated; the shadow slots of the others are
/// never read, so callers need not zero them.
template <bool... Dup, typename qfunc_t, typename qfunc_shadow_t,
          typename primal_t, typename shadow_t>
MFEM_HOST_DEVICE static void call_enzyme_fwddiff_active(
   qfunc_t &qfunc,
   qfunc_shadow_t &qfunc_shadow,
   primal_t &primal_args,
   shadow_t &shadow_args)
{
   constexpr int nargs = static_cast<int>(tuple_size<primal_t>::value);
   call_enzyme_fwddiff_active_impl<Dup...>(
      qfunc, qfunc_shadow, primal_args, shadow_args,
      std::make_integer_sequence<int, nargs> {});
}

template <bool... Dup, typename qfunc_t, typename primal_t, typename shadow_t>
MFEM_HOST_DEVICE static void call_enzyme_fwddiff_active(
   qfunc_t &qfunc,
   primal_t &primal_args,
   shadow_t &shadow_args)
{
   static_assert(!detail::qfunc_uses_scratch_v<qfunc_t>,
                 "Should not be reaching this specialization for qfuncs that use scratch!");
   detail::unused_qfunc_shadow qfunc_shadow;
   call_enzyme_fwddiff_active<Dup...>(qfunc, qfunc_shadow, primal_args,
                                      shadow_args);
}
#endif // MFEM_USE_ENZYME

template <typename qfunc_t, typename qfunc_shadow_t, typename args_t, int... Is>
inline MFEM_FORCE_INLINE
MFEM_HOST_DEVICE static void call_enzyme_fwddiff_impl(
   qfunc_t &qfunc,
   qfunc_shadow_t &qfunc_shadow,
   args_t &primal_args,
   args_t &shadow_args,
   std::integer_sequence<int, Is...>)
{
#ifdef MFEM_USE_ENZYME
   if constexpr (detail::qfunc_uses_scratch_v<qfunc_t>)
   {
      __enzyme_fwddiff<void>(
         (void (*)(qfunc_t*, decltype(get<Is>(primal_args))&...))
         enzyme_fwddiff_wrapper<qfunc_t,
         std::remove_reference_t<decltype(get<Is>(primal_args))>...>,
         enzyme_dup, &qfunc, &get<Is>(primal_args)..., enzyme_interleave,
         &qfunc_shadow, &get<Is>(shadow_args)..., enzyme_runtime_activity);
   }
   else
   {
      MFEM_CONTRACT_VAR(qfunc_shadow);
      __enzyme_fwddiff<void>(
         (void (*)(qfunc_t*, decltype(get<Is>(primal_args))&...))
         enzyme_fwddiff_wrapper<qfunc_t,
         std::remove_reference_t<decltype(get<Is>(primal_args))>...>,
         enzyme_const, &qfunc, enzyme_dup, &get<Is>(primal_args)...,
         enzyme_interleave, &get<Is>(shadow_args)...,
         enzyme_runtime_activity);
   }
#else
   MFEM_CONTRACT_VAR(qfunc);
   MFEM_CONTRACT_VAR(qfunc_shadow);
   MFEM_CONTRACT_VAR(primal_args);
   MFEM_CONTRACT_VAR(shadow_args);
   MFEM_ABORT("Enzyme not available");
#endif
}

template <typename qfunc_t, typename qfunc_shadow_t, typename args_t>
MFEM_HOST_DEVICE static void call_enzyme_fwddiff(
   qfunc_t &qfunc,
   qfunc_shadow_t &qfunc_shadow,
   args_t &primal_args,
   args_t &shadow_args)
{
   constexpr int nargs = static_cast<int>(tuple_size<args_t>::value);
   call_enzyme_fwddiff_impl(qfunc, qfunc_shadow, primal_args, shadow_args,
                            std::make_integer_sequence<int, nargs> {});
}

template <typename qfunc_t, typename args_t>
MFEM_HOST_DEVICE static void call_enzyme_fwddiff(
   qfunc_t &qfunc,
   args_t &primal_args,
   args_t &shadow_args)
{
#ifdef MFEM_USE_ENZYME
   static_assert(!detail::qfunc_uses_scratch_v<qfunc_t>,
                 "Should not be reaching this specialization for qfuncs that use scratch!");
   detail::unused_qfunc_shadow qfunc_shadow;
   call_enzyme_fwddiff(qfunc, qfunc_shadow, primal_args, shadow_args);
#else
   MFEM_CONTRACT_VAR(qfunc);
   MFEM_CONTRACT_VAR(primal_args);
   MFEM_CONTRACT_VAR(shadow_args);
   MFEM_ABORT("Enzyme not available");
#endif
}

/// Forward-mode call with the activity of every q-function parameter fixed
/// at compile time. Outputs are always active; inputs follow
/// @a input_activity, a static constexpr std::array<bool, n_inputs>, so an
/// inactive input (the mesh nodes and the quadrature weight, for a derivative
/// w.r.t. the trial field) is marked `enzyme_const` rather than dup'd with a
/// zero tangent. Without this Enzyme differentiates everything those inputs
/// feed - for a diffusion q-function the whole inv(J) / det(J) chain - to
/// produce a tangent that is structurally zero. @a Is runs over all
/// q-function parameters.
template <const auto &input_activity, typename qfunc_t, typename primal_t,
          typename shadow_t, std::size_t... Is>
MFEM_FORCE_INLINE
MFEM_HOST_DEVICE static void call_fwddiff(qfunc_t &qfunc,
                                          primal_t &primal_args,
                                          shadow_t &shadow_args,
                                          std::index_sequence<Is...>)
{
#ifdef MFEM_USE_ENZYME
   constexpr std::size_t n_inputs = input_activity.size();
   call_enzyme_fwddiff_active<(Is < n_inputs ? input_activity[Is] : true)...>(
      qfunc, primal_args, shadow_args);
#else
   MFEM_CONTRACT_VAR(qfunc);
   MFEM_CONTRACT_VAR(primal_args);
   MFEM_CONTRACT_VAR(shadow_args);
   MFEM_ABORT("Enzyme not available");
#endif
}

} // namespace mfem::future
