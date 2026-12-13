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

// Compile-time quadrature argument metadata for local q-functions

#include "../../../../linalg/tensor.hpp"
#include "../../../../linalg/tensor_arrays.hpp"

#include "../../integrator_ctx.hpp"
#include "../../util.hpp"
#include "../../entity_utils.hpp"
#include "../util.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace mfem::future
{

///////////////////////////////////////////////////////////////////////////////
template <typename T>
MFEM_HOST_DEVICE auto qf_store_value(const T &v)
{
   if constexpr (is_nested_dual_number<T>::value) { return v.value.value; }
   else if constexpr (is_dual_number<T>::value) { return v.value; }
   else { return v; }
}

template <typename T>
MFEM_HOST_DEVICE auto qf_store_gradient(const T &v)
{
   if constexpr (is_nested_dual_number<T>::value) { return v.gradient.value; }
   else if constexpr (is_dual_number<T>::value) { return v.gradient; }
   else { return v; }
}

///////////////////////////////////////////////////////////////////////////////
/// True when quadrature-point values of `T` carry dual-number derivatives
template <typename T>
struct qf_param_uses_dual : std::false_type {};

template <typename S, int... Is>
struct qf_param_uses_dual<tensor<S, Is...>> : is_dual_number<S> {};

template <typename V, typename G>
struct qf_param_uses_dual<dual<V, G>> : std::true_type {};

template <typename T>
constexpr bool qf_param_uses_dual_v = qf_param_uses_dual<T>::value;

///////////////////////////////////////////////////////////////////////////////
/// True when quadrature-point values of `T` carry *nested* dual numbers, i.e.
/// `dual<dual<V,G>, dual<V,G>>`. Second derivatives taken with the native dual
/// backend lift the q-function scalar to a nested dual so the inner pair can be
/// seeded without clobbering the outer (incoming) direction.
template <typename T>
struct qf_param_uses_nested_dual : std::false_type {};

template <typename S, int... Is>
struct qf_param_uses_nested_dual<tensor<S, Is...>> :
                                                   is_nested_dual_number<S> {};

template <typename V, typename G>
struct qf_param_uses_nested_dual<dual<V, G>> :
                                             is_nested_dual_number<dual<V, G>> {};

template <typename T>
constexpr bool qf_param_uses_nested_dual_v =
   qf_param_uses_nested_dual<T>::value;

///////////////////////////////////////////////////////////////////////////////
/// True when the q-function parameter at slot `I` of `param_tuple_t` is tagged
/// Active in `activity_tuple_t` and carries dual-number derivatives. Used to
/// decide whether a derivative can be taken with the native dual backend.
template <typename param_tuple_t, typename activity_tuple_t, size_t... Is>
constexpr bool active_qparams_use_dual_impl(std::index_sequence<Is...>)
{
   return ((qf_param_is_active_v<activity_tuple_t, Is> &&
            qf_param_uses_dual_v<
            std::remove_cv_t<
            std::remove_reference_t<tuple_element_t<Is, param_tuple_t>>>>) || ...);
}

template <typename param_tuple_t, typename activity_tuple_t>
constexpr bool active_qparams_use_dual()
{
   static_assert(tuple_size<param_tuple_t>::value ==
                 tuple_size<activity_tuple_t>::value,
                 "q-function parameter/activity tuple size mismatch");
   return active_qparams_use_dual_impl<param_tuple_t, activity_tuple_t>(
             std::make_index_sequence<tuple_size<param_tuple_t>::value> {});
}

///////////////////////////////////////////////////////////////////////////////
/// Static shape for one decayed q-function parameter type. Types that are not
/// tensors (real_t, dual numbers) are scalars, of rank 0.
template <typename T>
struct qf_param_shape
{
   static constexpr int rank = 0;
   static constexpr std::array<int, 0> extents {};
   static constexpr int ni = 1, nk = 1; // extent along i and k
};

template <typename scalar_t, int... Is>
struct qf_param_shape<tensor<scalar_t, Is...>>
{
   static constexpr int rank = sizeof...(Is);
   static constexpr std::array<int, sizeof...(Is)> extents {{Is...}};
   static constexpr int ni = rank > 0 ? extents[0] : 1; ///< extent along i
   static constexpr int nk = rank > 1 ? extents[1] : 1; ///< extent along k
};

template <typename scalar_t>
struct qf_param_shape<tensor<scalar_t>>
{
   static constexpr int rank = 0;
   static constexpr std::array<int, 0> extents {};
   static constexpr int ni = 1, nk = 1;
};

/// A sparse_tensor has no static size, its entry count varies per point.
/// ni and nk are the extents of one entry.
template <typename T, int... n>
struct qf_param_shape<sparse_tensor<T, n...>>
{
   static constexpr int rank = 0;
   static constexpr std::array<int, 0> extents {};
   static constexpr int ni = qf_param_shape<tensor<T, n...>>::ni;
   static constexpr int nk = qf_param_shape<tensor<T, n...>>::nk;
};

///////////////////////////////////////////////////////////////////////////////
/// Type used in quadrature registers for parameter
template <typename T>
struct qf_reg_t { using type = T; };

template <>
struct qf_reg_t<real_t> { using type = tensor<real_t>; };

///////////////////////////////////////////////////////////////////////////////
/// Per-parameter tensor info for slot `I` in the decayed q-function parameter tuple
template <typename qfunc_t, std::size_t I>
struct qf_param_slot
{
   using qf_signature = typename get_function_signature<qfunc_t>::type;
   using qf_param_ts = typename qf_signature::parameter_ts;
   using qf_raw_param_t = typename tuple_element<I, qf_param_ts>::type;
   using qf_decay_param_t =
      std::remove_cv_t<std::remove_reference_t<qf_raw_param_t>>;
   using qf_reg_param_t = typename qf_reg_t<qf_decay_param_t>::type;

   static constexpr auto extents = qf_param_shape<qf_decay_param_t>::extents;
};

///////////////////////////////////////////////////////////////////////////////
/// @brief Read a plain Identity argument with its first tensor index contiguous.
/// @tparam ARG Plain scalar or tensor type of the q-function argument.
/// @param XE Quadrature data indexed by (component, qx, qy, qz, element).
/// @param qx First quadrature-point coordinate.
/// @param qy Second quadrature-point coordinate.
/// @param qz Third quadrature-point coordinate (zero in 2D).
/// @param e Element index.
/// @return A rank-two tensor copy, or a scalar/vector reference into @a XE.
template <typename ARG, typename XE_T>
MFEM_HOST_DEVICE inline decltype(auto) qf_identity_pull_value(
   const XE_T &XE, int qx, int qy, int qz, int e)
{
   static_assert(qf_param_shape<ARG>::rank <= 2);
   if constexpr (qf_param_shape<ARG>::rank == 2)
   {
      constexpr int e0 = qf_param_shape<ARG>::extents[0];
      constexpr int e1 = qf_param_shape<ARG>::extents[1];
      ARG arg;
      MFEM_UNROLL(e0)
      for (int i = 0; i < e0; ++i)
      {
         MFEM_UNROLL(e1)
         for (int j = 0; j < e1; ++j)
         {
            arg(i, j) = XE(i + e0 * j, qx, qy, qz, e);
         }
      }
      return arg;
   }
   else { return as_tensor<ARG>(&XE(0, qx, qy, qz, e)); }
}

/// @brief Write a plain Identity result with its first tensor index contiguous.
/// @tparam ARG Plain scalar or tensor type of the q-function result.
/// @param YE Quadrature data indexed by (component, qx, qy, qz, element).
/// @param qx First quadrature-point coordinate.
/// @param qy Second quadrature-point coordinate.
/// @param qz Third quadrature-point coordinate (zero in 2D).
/// @param e Element index.
/// @param arg Result to store; rank-two tensors use component i + extent[0]*j.
template <typename ARG, typename YE_T>
MFEM_HOST_DEVICE inline void qf_identity_write_value(
   const YE_T &YE, int qx, int qy, int qz, int e, const ARG &arg)
{
   static_assert(qf_param_shape<ARG>::rank <= 2);
   if constexpr (qf_param_shape<ARG>::rank == 2)
   {
      constexpr int e0 = qf_param_shape<ARG>::extents[0];
      constexpr int e1 = qf_param_shape<ARG>::extents[1];
      MFEM_UNROLL(e0)
      for (int i = 0; i < e0; ++i)
      {
         MFEM_UNROLL(e1)
         for (int j = 0; j < e1; ++j)
         {
            YE(i + e0 * j, qx, qy, qz, e) = arg(i, j);
         }
      }
   }
   else { as_tensor<ARG>(&YE(0, qx, qy, qz, e)) = arg; }
}

/// Extents along y and z of @a n points per axis on an entity of dimension
/// @a DIM: @a n inside the entity dimension, 1 beyond it.
template <int DIM> MFEM_HOST_DEVICE constexpr int ny(const int n)
{ return DIM > 1 ? n : 1; }

template <int DIM> MFEM_HOST_DEVICE constexpr int nz(const int n)
{ return DIM > 2 ? n : 1; }

/// Entries of a field on a SparseParameterSpace
struct SparseEntries
{
   const int *offsets = nullptr;
   const int *ids = nullptr;
   int nentries = 0;
};

/// Pulls the sparse_tensor of point (qx, qy, qz) of entity @a e from @a XE.
template <int DIM, typename ARG, typename XE_T>
MFEM_HOST_DEVICE inline ARG qf_sparse_pull(
   const SparseEntries &s, const XE_T &XE, const real_t *dXE,
   const int q1d, const int qx, const int qy, const int qz, const int e)
{
   const int p = qx + q1d * (qy + ny<DIM>(q1d) * (qz + nz<DIM>(q1d) * e));
   const int o0 = s.offsets[p], o1 = s.offsets[p + 1];
   constexpr int v = ARG::entry_size;
   const real_t *x = XE;
   ARG arg;
   arg.data = x + v * o0;
   arg.ddata = dXE ? dXE + v * o0 : nullptr;
   arg.ids = s.ids ? s.ids + o0 : nullptr;
   arg.count = o1 - o0;
   return arg;
}

///////////////////////////////////////////////////////////////////////////////
/// Spatial dimension carried by fop slot `I`, or 0 when that slot is not a
/// Gradient. Slot `I` indexes the fop tuple and the q-function parameter list
/// alike, so the tuple must be the inputs and outputs concatenated in signature
/// order.
template <typename qfunc_t, typename fops_t, std::size_t I>
constexpr int qf_slot_dim()
{
   using fop_t = tuple_element_t<I, fops_t>;
   constexpr auto ext = qf_param_slot<qfunc_t, I>::extents;
   if constexpr (is_gradient_fop<fop_t>::value && ext.size() > 0)
   {
      return ext[ext.size() - 1];
   }
   else { return 0; }
}

template <typename qfunc_t, typename fops_t, std::size_t... Is>
constexpr int deduce_qf_dim_impl(std::index_sequence<Is...>)
{
   int dim = 0;
   ((dim = dim ? dim : qf_slot_dim<qfunc_t, fops_t, Is>()), ...);
   return dim;
}

/// Spatial dimension implied by the q-function signature, or 0 when it
/// cannot be deduced.
/// Deduced from the last extent of the first Gradient parameter across both
/// inputs and outputs (that's why they're concatenated).
template <typename qfunc_t, typename inputs_t, typename outputs_t = tuple<>>
constexpr int deduce_qf_dim()
{
   using fops_t = tuple_cat_type_t<inputs_t, outputs_t>;
   return deduce_qf_dim_impl<qfunc_t, fops_t>(
             std::make_index_sequence<tuple_size<fops_t>::value> {});
}

/////////////////////////////////////////////////////////////////////////
/// Tile size a kernel must be built at, given the runtime shapes.
///
/// The shared basis arrays are square, B[MQ1][MQ1] and G[MQ1][MQ1],
/// but they hold a q1d x d1d matrix.
/// This is used to size it appropriately also for cases in which
/// d1d > q1d.

// For inputs
template <std::size_t N>
inline int kernel_tile_size(int q1d, const std::array<int, N> &d1d)
{
   if constexpr (N == 0) { return q1d; }
   else { return std::max(q1d, *std::max_element(d1d.begin(), d1d.end())); }
}

// For inputs and outputs
template <std::size_t NI, std::size_t NO>
inline int kernel_tile_size(int q1d, const std::array<int, NI> &in_d1d,
                            const std::array<int, NO> &out_d1d)
{
   return std::max(kernel_tile_size(q1d, in_d1d), kernel_tile_size(q1d, out_d1d));
}

/// For backends using DofToQuadMaps (d1d is the DOF extent of the B/G arrays)
template <std::size_t N>
inline int kernel_tile_size(int q1d, const std::array<DofToQuadMap, N> &maps)
{
   int s = q1d;
   for (const auto &m : maps)
   {
      s = std::max(s, m.B.GetShape()[DofToQuadMap::DOF]);
   }
   return s;
}

template <std::size_t NI, std::size_t NO>
inline int kernel_tile_size(int q1d,
                            const std::array<DofToQuadMap, NI> &in_maps,
                            const std::array<DofToQuadMap, NO> &out_maps)
{
   return std::max(kernel_tile_size(q1d, in_maps), kernel_tile_size(q1d,
                                                                    out_maps));
}

///////////////////////////////////////////////////////////////////////////////
/// Builds a register-bank tuple covering the q-function parameter slots
/// `[K0, N)`. `K` is the recursion cursor and starts at `K0`; the resulting
/// tuple is indexed from 0, so a bank starting at `K0 > 0` has its slot indices
/// rebased by `-K0` relative to the q-function parameter list.
template <
   typename backend_t,
   typename qfunc_t, typename inputs_t, typename outputs_t, int MQ1,
   std::size_t K0, std::size_t K, std::size_t N, typename... Acc>
struct build_args_reg_tuple_impl;

template <
   typename backend_t,
   typename qfunc_t, typename inputs_t, typename outputs_t, int MQ1,
   std::size_t K0, std::size_t N, typename... Acc>
struct build_args_reg_tuple_impl<backend_t, qfunc_t, inputs_t, outputs_t, MQ1, K0, N, N, Acc...>
{
   using type = tuple<Acc...>;
   static_assert(sizeof...(Acc) == N - K0);
   static_assert(sizeof...(Acc) <= 9);
};

template <
   typename backend_t,
   typename qfunc_t, typename inputs_t, typename outputs_t, int MQ1,
   std::size_t K0, std::size_t K, std::size_t N, typename... Acc>
struct build_args_reg_tuple_impl
{
   using qf_reg_param_t = typename qf_param_slot<qfunc_t, K>::qf_reg_param_t;
   using R = typename backend_t::template QReg<qf_reg_param_t>;
   using type = typename build_args_reg_tuple_impl<backend_t, qfunc_t, inputs_t,
         outputs_t, MQ1, K0, K + 1, N, Acc..., R>::type;
};

template <
   typename backend_t,
   typename qfunc_t, typename inputs_t, typename outputs_t, int MQ1>
using args_reg_t = typename build_args_reg_tuple_impl<backend_t, qfunc_t,
      inputs_t, outputs_t, MQ1, 0, 0,
      tuple_size<inputs_t>::value + tuple_size<outputs_t>::value>::type;

/// Empty stand-in for a tuple slot that is never loaded, read or addressed.
struct UnusedSlot {};
using UnusedQReg = UnusedSlot;

/// Register bank for primal action. Outputs that are written directly at
/// quadrature points, e.g. Identity/FunctionalValue outputs, do not need a
/// per-qpoint register bank, because they are stored to the output tensor in the
/// qfunction loop and skipped in the integration pass.
template <
   typename backend_t,
   typename qfunc_t, typename inputs_t, typename outputs_t, int MQ1,
   std::size_t K, std::size_t N, typename... Acc>
struct build_action_args_reg_tuple_impl;

template <typename outputs_t, std::size_t output_idx, bool is_output>
struct action_output_fop
{
   using type = UnusedSlot;
};

template <typename outputs_t, std::size_t output_idx>
struct action_output_fop<outputs_t, output_idx, true>
{
   using type = tuple_element_t<output_idx, outputs_t>;
};

template <
   typename backend_t,
   typename qfunc_t, typename inputs_t, typename outputs_t, int MQ1,
   std::size_t N, typename... Acc>
struct build_action_args_reg_tuple_impl<backend_t, qfunc_t, inputs_t,
          outputs_t, MQ1, N, N, Acc...>
{
   using type = tuple<Acc...>;
};

template <
   typename backend_t,
   typename qfunc_t, typename inputs_t, typename outputs_t, int MQ1,
   std::size_t K, std::size_t N, typename... Acc>
struct build_action_args_reg_tuple_impl
{
   static constexpr std::size_t n_inputs = tuple_size<inputs_t>::value;
   static constexpr bool is_output = (K >= n_inputs);
   using qf_reg_param_t = typename qf_param_slot<qfunc_t, K>::qf_reg_param_t;
   using output_fop_t = typename action_output_fop<outputs_t,
         is_output ? (K - n_inputs) : 0, is_output>::type;
   static constexpr bool direct_output =
      is_output &&
      (is_identity_fop_v<output_fop_t> || is_functionalvalue_fop_v<output_fop_t>);
   using R = std::conditional_t<direct_output,
         UnusedQReg,
         typename backend_t::template QReg<qf_reg_param_t>>;
   using type = typename build_action_args_reg_tuple_impl<backend_t, qfunc_t,
         inputs_t, outputs_t, MQ1, K + 1, N, Acc..., R>::type;
};

template <
   typename backend_t,
   typename qfunc_t, typename inputs_t, typename outputs_t, int MQ1>
using action_args_reg_t = typename build_action_args_reg_tuple_impl<backend_t,
      qfunc_t, inputs_t, outputs_t, MQ1, 0,
      tuple_size<inputs_t>::value + tuple_size<outputs_t>::value>::type;

/// Register bank covering q-function inputs only (same types as first
/// `n_inputs` slots of args_reg_t). Used where shadow / tangent paths never
/// touch output parameter registers.
template <
   typename backend_t,
   typename qfunc_t, typename inputs_t, typename outputs_t, int MQ1>
using input_args_reg_t = typename build_args_reg_tuple_impl<backend_t, qfunc_t,
      inputs_t, outputs_t, MQ1, 0, 0,
      tuple_size<inputs_t>::value>::type;

/// Copy of a q-function argument tuple with every slot whose mask entry is
/// false collapsed to an empty type. Used for the shadow argument tuple of a
/// directional derivative: once the inactive parameters are marked
/// `enzyme_const` their shadow slots are never addressed, and on device every
/// live scalar in the innermost quadrature-point loop competes for the same
/// per-thread register budget.
template <typename args_tuple_t, bool... Keep>
struct build_masked_args_tuple
{
   template <std::size_t... Is>
   static auto make(std::index_sequence<Is...>)
   -> tuple<std::conditional_t<
   std::array<bool, sizeof...(Keep)> {Keep...} [Is],
       tuple_element_t<Is, args_tuple_t>,
       UnusedSlot>...>;

   using type = decltype(make(std::make_index_sequence<sizeof...(Keep)> {}));
};

template <typename args_tuple_t, bool... Keep>
using masked_args_tuple_t =
   typename build_masked_args_tuple<args_tuple_t, Keep...>::type;

/// Register bank covering q-function inputs, with every slot whose activity
/// flag is false collapsed to an empty type. Used for the shadow / tangent bank
/// of a directional derivative, where only the inputs attached to the
/// derivative direction ever hold data: a full bank would reserve MQ1^DIM
/// registers per component of every inactive input (nine per mesh Jacobian in
/// 3D), which costs occupancy on device.
template <
   typename backend_t, typename qfunc_t, int MQ1, bool... Active>
struct build_masked_input_args_reg
{
   static constexpr std::array<bool, sizeof...(Active)> active_flags {Active...};

   template <std::size_t... Is>
   static auto make(std::index_sequence<Is...>)
   -> tuple<std::conditional_t<
   active_flags[Is],
                typename backend_t::template QReg<
                   typename qf_param_slot<qfunc_t, Is>::qf_reg_param_t>,
                            UnusedQReg>...>;

   using type = decltype(make(std::make_index_sequence<sizeof...(Active)> {}));
};

template <
   typename backend_t, typename qfunc_t, int MQ1, bool... Active>
using masked_input_args_reg_t =
   typename build_masked_input_args_reg<backend_t, qfunc_t, MQ1,
   Active...>::type;

/// Register bank covering q-function outputs only (same types as the slots
/// from `n_inputs` onward in args_reg_t). Used where the primal / trial inputs
/// live in a separate bank and only the test registers are integrated.
/// Slot `o` of this bank is q-function parameter `n_inputs + o`.
template <
   typename backend_t,
   typename qfunc_t, typename inputs_t, typename outputs_t, int MQ1>
using output_args_reg_t = typename build_args_reg_tuple_impl<backend_t, qfunc_t,
      inputs_t, outputs_t, MQ1,
      tuple_size<inputs_t>::value,
      tuple_size<inputs_t>::value,
      tuple_size<inputs_t>::value + tuple_size<outputs_t>::value>::type;

///////////////////////////////////////////////////////////////////////////////
/// Flat component access for a q-function argument (scalar / dual / tensor).
///
/// Components are addressed column-major as `c = i_vdim + extents[0]*i_opdim`,
/// matching the byVDIM layout used by `process_qf_arg` / `process_qf_result`.
/// Prefer the two-index `qf_*_at` forms below wherever both indices are
/// already available; the flat forms are for callers that only carry a single
/// running component index, such as the per-component seeding loop of the
/// native-dual RevDiff.
///
/// Nested duals `dual<dual<V,G>, dual<V,G>>` are used for second derivatives
/// with the native dual-number backend. Lifting a dual to a nested dual uses
/// the mapping
///
///   dual(a, b) -> ((a, c), (b, d))
///
/// where `a`/`b` are the original primal/gradient carrying the incoming
/// direction, `c` seeds the second derivative and `d` retrieves it. The four
/// accessors map onto the nested members as:
///
///   qf_[set_]flat_value             -> value.value
///   qf_[set_]flat_gradient          -> gradient.value
///   qf_[set_]flat_value_gradient    -> value.gradient
///   qf_flat_gradient_gradient       -> gradient.gradient
///
/// Note the `is_nested_dual_number` / `qf_param_uses_nested_dual_v` branches
/// must be tested before the plain dual ones: a nested dual also satisfies
/// `is_dual_number`.
template <typename ARG>
MFEM_HOST_DEVICE inline real_t qf_flat_value(const ARG &a, int c)
{
   if constexpr (std::is_same_v<ARG, real_t> || is_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(c);
      return qf_store_value(a);
   }
   else
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0) { return qf_store_value(a(0)); }
      else if constexpr (RNK == 1) { return qf_store_value(a(c)); }
      else
      {
         constexpr int e0 = qf_param_shape<ARG>::extents[0];
         return qf_store_value(a(c % e0, c / e0));
      }
   }
}

template <typename ARG>
MFEM_HOST_DEVICE inline real_t qf_flat_gradient(const ARG &a, int c)
{
   if constexpr (is_nested_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(c);
      return a.gradient.value;
   }
   else if constexpr (qf_param_uses_nested_dual_v<ARG>)
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0) { return a(0).gradient.value; }
      else if constexpr (RNK == 1) { return a(c).gradient.value; }
      else
      {
         constexpr int e0 = qf_param_shape<ARG>::extents[0];
         return a(c % e0, c / e0).gradient.value;
      }
   }
   else if constexpr (is_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(c);
      return a.gradient;
   }
   else if constexpr (qf_param_uses_dual_v<ARG>)
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0) { return a(0).gradient; }
      else if constexpr (RNK == 1) { return a(c).gradient; }
      else
      {
         constexpr int e0 = qf_param_shape<ARG>::extents[0];
         return a(c % e0, c / e0).gradient;
      }
   }
   else
   {
      // Non-dual argument carries no tangent: its derivative contribution is 0.
      MFEM_CONTRACT_VAR(a);
      MFEM_CONTRACT_VAR(c);
      return real_t(0);
   }
}

template <typename ARG>
MFEM_HOST_DEVICE inline void qf_set_flat_value(ARG &a, int c, real_t v)
{
   if constexpr (std::is_same_v<ARG, real_t>) { MFEM_CONTRACT_VAR(c); a = v; }
   else if constexpr (is_nested_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(c);
      a.value.value = v;
   }
   else if constexpr (qf_param_uses_nested_dual_v<ARG>)
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0) { a(0).value.value = v; }
      else if constexpr (RNK == 1) { a(c).value.value = v; }
      else
      {
         constexpr int e0 = qf_param_shape<ARG>::extents[0];
         a(c % e0, c / e0).value.value = v;
      }
   }
   else if constexpr (is_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(c);
      a.value = v;
   }
   else
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      constexpr bool D = qf_param_uses_dual_v<ARG>;
      if constexpr (RNK == 0)
      {
         if constexpr (D) { a(0).value = v; }
         else { a(0) = v; }
      }
      else if constexpr (RNK == 1)
      {
         if constexpr (D) { a(c).value = v; }
         else { a(c) = v; }
      }
      else
      {
         constexpr int e0 = qf_param_shape<ARG>::extents[0];
         if constexpr (D) { a(c % e0, c / e0).value = v; }
         else { a(c % e0, c / e0) = v; }
      }
   }
}

template <typename ARG>
MFEM_HOST_DEVICE inline void qf_set_flat_gradient(ARG &a, int c, real_t v)
{
   if constexpr (is_nested_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(c);
      a.gradient.value = v;
   }
   else if constexpr (qf_param_uses_nested_dual_v<ARG>)
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0) { a(0).gradient.value = v; }
      else if constexpr (RNK == 1) { a(c).gradient.value = v; }
      else
      {
         constexpr int e0 = qf_param_shape<ARG>::extents[0];
         a(c % e0, c / e0).gradient.value = v;
      }
   }
   else if constexpr (is_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(c);
      a.gradient = v;
   }
   else if constexpr (qf_param_uses_dual_v<ARG>)
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0) { a(0).gradient = v; }
      else if constexpr (RNK == 1) { a(c).gradient = v; }
      else
      {
         constexpr int e0 = qf_param_shape<ARG>::extents[0];
         a(c % e0, c / e0).gradient = v;
      }
   }
   else
   {
      // Non-dual argument (e.g. Weight): never an active trial direction.
      MFEM_CONTRACT_VAR(a);
      MFEM_CONTRACT_VAR(c);
      MFEM_CONTRACT_VAR(v);
   }
}

///////////////////////////////////////////////////////////////////////////////
/// Inner (second-derivative) half of a nested dual. On arguments that are not
/// nested duals these are no-ops / zero: a plain dual carries no second-order
/// slot, so seeding it would have nowhere to go and reading it is 0.
template <typename ARG>
MFEM_HOST_DEVICE inline void qf_set_flat_value_gradient(ARG &a, int c, real_t v)
{
   if constexpr (is_nested_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(c);
      a.value.gradient = v;
   }
   else if constexpr (qf_param_uses_nested_dual_v<ARG>)
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0) { a(0).value.gradient = v; }
      else if constexpr (RNK == 1) { a(c).value.gradient = v; }
      else
      {
         constexpr int e0 = qf_param_shape<ARG>::extents[0];
         a(c % e0, c / e0).value.gradient = v;
      }
   }
   else
   {
      MFEM_CONTRACT_VAR(a);
      MFEM_CONTRACT_VAR(c);
      MFEM_CONTRACT_VAR(v);
   }
}

template <typename ARG>
MFEM_HOST_DEVICE inline real_t qf_flat_value_gradient(const ARG &a, int c)
{
   if constexpr (is_nested_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(c);
      return a.value.gradient;
   }
   else if constexpr (qf_param_uses_nested_dual_v<ARG>)
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0) { return a(0).value.gradient; }
      else if constexpr (RNK == 1) { return a(c).value.gradient; }
      else
      {
         constexpr int e0 = qf_param_shape<ARG>::extents[0];
         return a(c % e0, c / e0).value.gradient;
      }
   }
   else
   {
      MFEM_CONTRACT_VAR(a);
      MFEM_CONTRACT_VAR(c);
      return real_t(0);
   }
}

template <typename ARG>
MFEM_HOST_DEVICE inline real_t qf_flat_gradient_gradient(const ARG &a, int c)
{
   if constexpr (is_nested_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(c);
      return a.gradient.gradient;
   }
   else if constexpr (qf_param_uses_nested_dual_v<ARG>)
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0) { return a(0).gradient.gradient; }
      else if constexpr (RNK == 1) { return a(c).gradient.gradient; }
      else
      {
         constexpr int e0 = qf_param_shape<ARG>::extents[0];
         return a(c % e0, c / e0).gradient.gradient;
      }
   }
   else
   {
      MFEM_CONTRACT_VAR(a);
      MFEM_CONTRACT_VAR(c);
      return real_t(0);
   }
}

///////////////////////////////////////////////////////////////////////////////
/// Two-index component access for a q-function argument.
///
/// `i` indexes vdim, `k` indexes the operator dimension, matching the
/// column-major packing `c = i + extents[0]*k` of the flat accessors above.
/// Prefer these wherever the caller already has both indices: the flat form
/// would have to undo the packing with an integer division, which is expensive
/// on device and pointless when `(i, k)` are right there.
///
/// The runtime extents of the callers agree with the static extents of `ARG`:
/// for rank 2, `vdim == extents[0]` and `op_dim == extents[1]`; for rank 1 one
/// of the two is 1 and the corresponding index is always 0, so `a(i + k)`
/// selects the right component; for rank 0 both are 1.
template <typename ARG>
MFEM_HOST_DEVICE inline real_t qf_value_at(const ARG &a, int i, int k)
{
   if constexpr (std::is_same_v<ARG, real_t> || is_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(i);
      MFEM_CONTRACT_VAR(k);
      return qf_store_value(a);
   }
   else
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0)
      {
         MFEM_CONTRACT_VAR(i);
         MFEM_CONTRACT_VAR(k);
         return qf_store_value(a(0));
      }
      else if constexpr (RNK == 1) { return qf_store_value(a(i + k)); }
      else { return qf_store_value(a(i, k)); }
   }
}

template <typename ARG>
MFEM_HOST_DEVICE inline real_t qf_gradient_at(const ARG &a, int i, int k)
{
   if constexpr (is_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(i);
      MFEM_CONTRACT_VAR(k);
      return a.gradient;
   }
   else if constexpr (qf_param_uses_dual_v<ARG>)
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0)
      {
         MFEM_CONTRACT_VAR(i);
         MFEM_CONTRACT_VAR(k);
         return a(0).gradient;
      }
      else if constexpr (RNK == 1) { return a(i + k).gradient; }
      else { return a(i, k).gradient; }
   }
   else
   {
      // Non-dual argument carries no tangent: its derivative contribution is 0.
      MFEM_CONTRACT_VAR(a);
      MFEM_CONTRACT_VAR(i);
      MFEM_CONTRACT_VAR(k);
      return real_t(0);
   }
}

template <typename ARG>
MFEM_HOST_DEVICE inline void qf_set_value_at(ARG &a, int i, int k, real_t v)
{
   if constexpr (std::is_same_v<ARG, real_t>)
   {
      MFEM_CONTRACT_VAR(i);
      MFEM_CONTRACT_VAR(k);
      a = v;
   }
   else if constexpr (is_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(i);
      MFEM_CONTRACT_VAR(k);
      a.value = v;
   }
   else
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      constexpr bool D = qf_param_uses_dual_v<ARG>;
      if constexpr (RNK == 0)
      {
         MFEM_CONTRACT_VAR(i);
         MFEM_CONTRACT_VAR(k);
         if constexpr (D) { a(0).value = v; }
         else { a(0) = v; }
      }
      else if constexpr (RNK == 1)
      {
         if constexpr (D) { a(i + k).value = v; }
         else { a(i + k) = v; }
      }
      else
      {
         if constexpr (D) { a(i, k).value = v; }
         else { a(i, k) = v; }
      }
   }
}

template <typename ARG>
MFEM_HOST_DEVICE inline void qf_set_gradient_at(ARG &a, int i, int k, real_t v)
{
   if constexpr (is_dual_number<ARG>::value)
   {
      MFEM_CONTRACT_VAR(i);
      MFEM_CONTRACT_VAR(k);
      a.gradient = v;
   }
   else if constexpr (qf_param_uses_dual_v<ARG>)
   {
      constexpr int RNK = qf_param_shape<ARG>::rank;
      if constexpr (RNK == 0)
      {
         MFEM_CONTRACT_VAR(i);
         MFEM_CONTRACT_VAR(k);
         a(0).gradient = v;
      }
      else if constexpr (RNK == 1) { a(i + k).gradient = v; }
      else { a(i, k).gradient = v; }
   }
   else
   {
      // Non-dual argument (e.g. Weight): never an active trial direction.
      MFEM_CONTRACT_VAR(a);
      MFEM_CONTRACT_VAR(i);
      MFEM_CONTRACT_VAR(k);
      MFEM_CONTRACT_VAR(v);
   }
}

///////////////////////////////////////////////////////////////////////////////
/// Maps each FOP slot to unionfds indices — used with dtqs / create_dtq_maps
template<typename entity_t, typename T>
const auto create_union_field_map_for_dtq(const IntegratorContext<entity_t>
                                          &ctx,
                                          T& io)
{
   return create_descriptors_to_fields_map<entity_t>(ctx.unionfds, io);
}

/// **`xe[i]`** slot per input FOP — indices into **`ctx.infds`** (`SIZE_MAX` for Weight).
template<typename entity_t, typename T>
const auto create_input_vector_map(const IntegratorContext<entity_t> &ctx,
                                   T& io)
{
   return create_descriptors_to_fields_map<entity_t>(ctx.infds, io);
}

/// **`ye[i]`** slot per output FOP — indices into **`ctx.outfds`**.
template<typename entity_t, typename T>
const auto create_output_vector_map(const IntegratorContext<entity_t> &ctx,
                                    T& io)
{
   return create_descriptors_to_fields_map<entity_t>(ctx.outfds, io);
}

template<typename entity_t>
const auto make_dtqs(const IntegratorContext<entity_t> &ctx)
{
   std::vector<const DofToQuad*> dtq_vec;
   dtq_vec.reserve(ctx.unionfds.size());
   constexpr auto dtq_mode = DofToQuad::Mode::TENSOR;
   for (const auto &field: ctx.unionfds)
   {
      auto dtq = GetDofToQuad<entity_t>(field, ctx.ir, dtq_mode);
      dtq_vec.emplace_back(dtq);
   }
   return dtq_vec;
}

///////////////////////////////////////////////////////////////////////////////
template<typename Tuple>
constexpr auto get_vdim(const Tuple& fields)
{
   return future::apply([](const auto&... f)
   {
      return std::array<int, sizeof...(f)> {f.vdim...};
   }, fields);
}

template<typename Tuple>
constexpr auto get_B(const Tuple& fields)
{
   return future::apply([](const auto&... f)
   {
      return std::array<const real_t*, sizeof...(f)> {f.B...};
   }, fields);
}

template<typename Tuple>
constexpr auto get_G(const Tuple& fields)
{
   return future::apply([](const auto&... f)
   {
      return std::array<const real_t*, sizeof...(f)> {f.G...};
   }, fields);
}

template<typename Tuple>
constexpr auto get_D1D(const Tuple& fields)
{
   return future::apply([](const auto&... f)
   {
      return std::array<int, sizeof...(f)> {f.B.GetShape()[2]...};
   }, fields);
}

template<typename Tuple>
constexpr auto get_Q1D(const Tuple& fields)
{
   return future::apply([](const auto&... f)
   {
      return std::array<int, sizeof...(f)> {f.B.GetShape()[0]...};
   }, fields);
}

/// Per-field metadata of the inputs or of the outputs of an integrator,
/// simplifies the access to the field metadata for the kernels callbacks.
/// The extents come from the shape (q1d, dim, d1d) of the bases in @a dtq.
template <size_t N>
struct FieldMetadata
{
   /// Stored DofToQuad maps, E-vector indices, and vector dimensions for each
   /// field.
   std::array<DofToQuadMap, N> dtq; ///< 1D basis and gradient
   std::array<size_t, N> idx;       ///< E-vector slot, SIZE_MAX for Weight
   std::array<int, N> vdim;
   std::array<SparseEntries, N> sparse; ///< empty off a SparseParameterSpace

   // d1d and q1d sizes accessor methods
   MFEM_HOST_DEVICE int d1d(const size_t i) const
   { return dtq[i].B.GetShape()[DofToQuadMap::Index::DOF]; }

   MFEM_HOST_DEVICE int q1d(const size_t i) const
   { return dtq[i].B.GetShape()[DofToQuadMap::Index::QP]; }

   /// Whether field i is on a SparseParameterSpace
   MFEM_HOST_DEVICE bool is_sparse(const size_t i) const
   { return sparse[i].offsets != nullptr; }

   // d1d/q1d arrays accessor methods for all fields
   std::array<int, N> d1ds() const { return get_D1D(dtq); }
   std::array<int, N> q1ds() const { return get_Q1D(dtq); }
};

/// SparseEntries of each Identity in @a fops_t on a SparseParameterSpace
template <typename fops_t, typename entity_t, size_t N>
std::array<SparseEntries, N>
get_sparse_entries(const IntegratorContext<entity_t> &ctx,
                   const std::vector<FieldDescriptor> &fds,
                   const std::array<size_t, N> &idx)
{
   std::array<SparseEntries, N> sparse {};
   for_constexpr_host<N>([&](auto ic)
   {
      constexpr size_t i = ic.value;
      // Only Identity reads a SparseParameterSpace
      if constexpr (is_identity_fop_v<tuple_element_t<i, fops_t>>)
      {
         const SparseParameterSpace *ss = GetSparseSpace(fds[idx[i]]);
         if (!ss) { return; } // not sparse, entries stay empty
         MFEM_VERIFY(dynamic_cast<const IdentityOperator *>(ss->GetB()),
                     "SparseParameterSpace B must be the identity");
         const Array<int> &off = ss->GetOffsets();
         MFEM_VERIFY(off.Size() == ctx.nentities * ctx.ir.GetNPoints() + 1,
                     "SparseParameterSpace offsets do not match the points");
         sparse[i].offsets = off.Read();
         sparse[i].ids = ss->GetIds().Size() ? ss->GetIds().Read() : nullptr;
         sparse[i].nentries = ss->GetNumEntries();
      }
   });
   return sparse;
}

/// FieldMetadata of the field operators @a fops, whose E-vectors are indexed
/// like @a fds (ctx.infds or ctx.outfds). Sets the dimensions of @a fops.
template <typename entity_t, typename fops_t>
FieldMetadata<tuple_size<fops_t>::value>
MakeFieldMetadata(const IntegratorContext<entity_t> &ctx, fops_t &fops,
                  const std::vector<FieldDescriptor> &fds)
{
   const auto dtqs = make_dtqs(ctx);
   const auto dtq = create_dtq_maps<entity_t>(
                       fops, dtqs, create_union_field_map_for_dtq(ctx, fops),
                       ctx.unionfds, ctx.ir);
   const auto idx = create_descriptors_to_fields_map<entity_t>(fds, fops);
   const auto sparse = get_sparse_entries<fops_t>(ctx, fds, idx);
   return { dtq, idx, get_vdim(fops), sparse };
}


template<typename inputs_t>
constexpr int compute_trial_vdim(const inputs_t &ins, int deriv_id)
{
   constexpr std::size_t n_inputs = tuple_size<inputs_t>::value;
   int v = 1;
   for_constexpr<n_inputs>([&](auto i)
   {
      if (get<i>(ins).GetFieldId() == deriv_id) { v = get<i>(ins).vdim; }
   });
   return v;
}

template<typename entity_t>
inline size_t find_union_field_index(const IntegratorContext<entity_t> &ctx,
                                     int field_id)
{
   for (size_t uf = 0; uf < ctx.unionfds.size(); uf++)
   {
      if (static_cast<int>(ctx.unionfds[uf].id) == field_id) { return uf; }
   }
   return SIZE_MAX;
}

/// @brief Metadata for grouping an integrator's output operators by field.
/// @tparam outputs_t The type of the tuple containing the output operators.
///
/// This is just a util used to compute the output-to-field mapping in case
/// of multiple outputs and multiple fields case, and use it in Assemble routines.
///
/// For example, given:
///
///     ctx.outfds = {X, Y}
///     outputs    = {Value<Y>, Gradient<X>, Value<X>}
///
/// We can get:
///
///     output_to_group = {1, 0, 0}
///     field_ids       = {X, Y}
///     fes             = {fes_X, fes_Y}
///     test_vdim       = {vdim_X, vdim_Y}
///     num_test_dof    = {dof_X, dof_Y}
///
template<typename outputs_t>
struct OutputFieldGroups
{
   static constexpr std::size_t n_outputs = tuple_size<outputs_t>::value;

   /// Output index -> group index.
   std::array<int, n_outputs> output_to_group {};
   /// Group index -> FieldDescriptor::id, in ctx.outfds order.
   std::vector<int> field_ids;
   /// Group index -> finite element space, or null for a non-FE field.
   std::vector<const ParFiniteElementSpace *> fes;
   /// Group index -> vector dimension of the output field.
   std::vector<int> test_vdim;
   /// Group index -> number of dofs of one entity (an element, or a boundary
   /// face for boundary integrators), or zero for a non-FE field.
   std::vector<int> num_test_dof;

   template<typename entity_t>
   OutputFieldGroups(const IntegratorContext<entity_t> &ctx, outputs_t &outputs)
   {
      // Reuse the existing output-index -> ctx.outfds-index mapping.
      const auto output_to_descriptor = create_output_vector_map(ctx, outputs);
      const auto &descriptors = ctx.outfds;

      // Groups follow the operator-wide output field order.
      field_ids.reserve(descriptors.size());
      for (const auto &descriptor : descriptors)
      {
         field_ids.push_back(static_cast<int>(descriptor.id));
      }

      // Use the operator-wide output-field index as the group index.
      for_constexpr_host<n_outputs>([&](auto o)
      {
         output_to_group[o] = static_cast<int>(output_to_descriptor[o]);
      });

      // Allocate one metadata slot per operator-wide output field. Fields not
      // referenced by this integrator retain their null/zero defaults.
      fes.assign(field_ids.size(), nullptr);
      test_vdim.assign(field_ids.size(), 0);
      num_test_dof.assign(field_ids.size(), 0);

      // Resolve metadata only for fields used by this integrator. Outputs with
      // the same field write the same slot and necessarily share its vdim.
      for_constexpr_host<n_outputs>([&](auto o)
      {
         const int group = output_to_group[o];
         test_vdim[group] = get<o>(outputs).vdim;
         const auto *group_fes = std::get_if<const ParFiniteElementSpace *>(
                                    &descriptors[group].data);
         fes[group] = group_fes ? *group_fes : nullptr;
         if (fes[group] != nullptr)
         {
            num_test_dof[group] =
               EntityTraits<entity_t>::TypicalFE(*fes[group])->GetDof();
         }
      });
   }

   /// Return the group for @a field_id, or -1 if no output uses that field.
   int FindGroup(const int field_id) const
   {
      const auto field = std::find(field_ids.begin(), field_ids.end(), field_id);
      if (field == field_ids.end()) { return -1; }

      const int group = static_cast<int>(field - field_ids.begin());
      return std::find(output_to_group.begin(), output_to_group.end(), group) ==
             output_to_group.end() ? -1 : group;
   }
};

template<typename entity_t>
inline int compute_element_dof_sz(
   const FieldDescriptor &fd,
   int num_entities,
   ElementDofOrdering ordering)
{
   auto R = get_restriction(fd, ordering, EntityTraits<entity_t>::restriction);
   MFEM_ASSERT(R != nullptr, "LocalQF: missing element restriction");
   return num_entities ? (R->Height() / num_entities) : 0;
}

// ────────────────────────────────────────────────────────────────────────────
// Number of threads per 1D direction to launch the kernel with
template <typename inputs_t, typename outputs_t,
          std::size_t N_in, std::size_t N_out>
inline int compute_kernel_thread_1d(
   const int q1d,
   const std::array<int, N_in> &in_d1d,
   const std::array<int, N_out> &out_d1d)
{
   int t1d = q1d;
   for_constexpr_host<N_in>([&](auto ic)
   {
      using FOP = tuple_element_t<ic.value, inputs_t>;
      if constexpr (is_value_fop_v<FOP> || is_gradient_fop_v<FOP>)
      {
         t1d = std::max(t1d, in_d1d[ic.value]);
      }
   });
   for_constexpr_host<N_out>([&](auto ic)
   {
      using FOP = tuple_element_t<ic.value, outputs_t>;
      if constexpr (is_value_fop_v<FOP> || is_gradient_fop_v<FOP>)
      {
         t1d = std::max(t1d, out_d1d[ic.value]);
      }
   });
   return t1d;
}

// Inputs-only variant: used by kernels whose outputs are written at qp
template <typename inputs_t, std::size_t N_in>
inline int compute_kernel_thread_1d(
   const int q1d,
   const std::array<int, N_in> &in_d1d)
{
   int t1d = q1d;
   for_constexpr_host<N_in>([&](auto ic)
   {
      using FOP = tuple_element_t<ic.value, inputs_t>;
      if constexpr (is_value_fop_v<FOP> || is_gradient_fop_v<FOP>)
      {
         t1d = std::max(t1d, in_d1d[ic.value]);
      }
   });
   return t1d;
}

/// Layout of the derivative qp cache at one point: row out_offset[o] + r holds
/// the component r = i + out_vdim[o] * k of output o, column in_offset[s] + c
/// the component c = i + in_vdim[s] * k of dependent input s, at
/// row * cols + col. For a sparse derivative field the cache holds this block
/// once per entry instead.
template <std::size_t n_inputs, std::size_t n_outputs>
struct QpCacheLayout
{
   /// First dependent input on a SparseParameterSpace, -1 if none
   int sparse_input_idx = -1;
   int rows = 0; ///< components of the outputs
   int cols = 0; ///< components of the dependent inputs, the row width
   std::array<int, n_inputs> in_offset {}; ///< first column of each input
   std::array<int, n_inputs> in_size {};   ///< its components, 0 if inactive
   std::array<int, n_inputs> in_vdim {};   ///< their extent along i
   std::array<int, n_inputs> in_op_dim {}; ///< their extent along k
   int total_in_op_dim = 0; ///< in_op_dim summed over the inputs
   std::array<int, n_outputs> out_offset {}; ///< first row of each output
   std::array<int, n_outputs> out_size {};   ///< its components
   std::array<int, n_outputs> out_vdim {};   ///< their extent along i
   std::array<int, n_outputs> out_op_dim {}; ///< their extent along k

   constexpr void AddInput(const std::size_t s, const int vdim,
                           const int op_dim)
   {
      in_offset[s] = cols; in_vdim[s] = vdim; in_op_dim[s] = op_dim;
      in_size[s] = vdim * op_dim; cols += in_size[s];
      total_in_op_dim += op_dim;
   }

   constexpr void AddOutput(const std::size_t o, const int vdim,
                            const int op_dim)
   {
      out_offset[o] = rows; out_vdim[o] = vdim; out_op_dim[o] = op_dim;
      out_size[o] = vdim * op_dim; rows += out_size[o];
   }

   /// Size of the cache of one point.
   MFEM_HOST_DEVICE constexpr int SizeOnQP() const { return rows * cols; }
};

/// Whether the derivative field of @a layout is on a SparseParameterSpace
template <const auto &layout>
inline constexpr bool has_sparse_input_v = layout.sparse_input_idx >= 0;

/// Extents (vdim, op_dim) in the qp cache of the q-function parameter
/// @a param_t of the field operator @a fop_t; a rank 1 Gradient is (1, n).
template <typename fop_t, typename param_t>
constexpr std::array<int, 2> QpCacheExtents()
   {
   using shape = qf_param_shape<param_t>;
   if constexpr (is_gradient_fop_v<fop_t> && shape::rank == 1)
   { return {1, shape::ni}; }
   else { return {shape::ni, shape::nk}; }
   }

/// QpCacheLayout of the derivative @a derivative_id, known at compile time from
/// the parameter types of qfunc_t.
template <int derivative_id, typename qfunc_t, typename inputs_t,
          typename outputs_t>
constexpr auto MakeStaticQpCacheLayout()
   {
   constexpr std::size_t n_inputs = tuple_size<inputs_t>::value;
   constexpr std::size_t n_outputs = tuple_size<outputs_t>::value;
   QpCacheLayout<n_inputs, n_outputs> layout;
   for_constexpr_host<n_inputs>([&](auto sc)
      {
      constexpr std::size_t s = sc.value;
      using fop_t = tuple_element_t<s, inputs_t>;
      if constexpr (fop_t::GetFieldId() == derivative_id)
         {
         using param_t = typename qf_param_slot<qfunc_t, s>::qf_decay_param_t;
         if constexpr (is_sparse_tensor_v<param_t>)
         {
            // The columns are per field entry, so other reads share them
            if (layout.sparse_input_idx >= 0) { return; }
            layout.sparse_input_idx = s;
         }
         constexpr auto ext = QpCacheExtents<fop_t, param_t>();
         layout.AddInput(s, ext[0], ext[1]);
         }
      });
   for_constexpr_host<n_outputs>([&](auto oc)
   {
      constexpr std::size_t o = oc.value;
      using fop_t = tuple_element_t<o, outputs_t>;
      using param_t =
         typename qf_param_slot<qfunc_t, n_inputs + o>::qf_decay_param_t;
      constexpr auto ext = QpCacheExtents<fop_t, param_t>();
      layout.AddOutput(o, ext[0], ext[1]);
   });
   return layout;
   }

/// Checks the sizes of the field operators @a inputs and @a outputs, set at
/// registration, against @a layout, from the q-function types.
template <std::size_t n_inputs, std::size_t n_outputs, typename inputs_t,
          typename outputs_t>
void VerifyQpCacheLayout(const QpCacheLayout<n_inputs, n_outputs> &layout,
                         const inputs_t &inputs, const outputs_t &outputs)
   {
   for_constexpr_host<n_inputs>([&](auto sc)
   {
      constexpr std::size_t s = sc.value;
      MFEM_VERIFY(layout.in_size[s] == 0 ||
                  layout.in_size[s] == get<s>(inputs).size_on_qp,
                  "q-function parameter size does not match the field for "
                  "input " << s);
   });
   for_constexpr_host<n_outputs>([&](auto oc)
      {
      constexpr std::size_t o = oc.value;
      MFEM_VERIFY(layout.out_size[o] == get<o>(outputs).size_on_qp,
                  "q-function parameter size does not match the field for "
                  "output " << o);
      });
   }

/// The type of @a Ts for entity dimension @a DIM, counted from 1:
/// pick_byDIM<DIM, T1D, T2D, T3D>.
template <int DIM, typename... Ts>
using pick_byDIM = tuple_element_t<DIM - 1, tuple<Ts...>>;

/// Size of the E-vector of field @a i of @a m, with field operator @a FOP, on
/// @a ne entities of dimension @a DIM.
template <int DIM, typename FOP, size_t N>
int ESize(const FieldMetadata<N> &m, const size_t i, const int ne)
{
   if (m.is_sparse(i)) { return m.vdim[i] * m.sparse[i].nentries; }
   const bool dofs = is_value_fop_v<FOP> || is_gradient_fop_v<FOP>;
   const int n = dofs ? m.d1d(i) : m.q1d(i);
   return n * ny<DIM>(n) * nz<DIM>(n) * m.vdim[i] * ne;
}

/// Tensor view of the E-vector @a x of field @a i of @a m, with field operator
/// @a FOP, on @a ne entities of dimension @a DIM: dofs (d, d, d, v, ne) for
/// Value and Gradient, entries (v, 1, 1, 1, n) on a SparseParameterSpace,
/// quadrature data (v, q, q, q, ne) otherwise. Axes beyond DIM have extent 1.
template <int DIM, typename FOP, typename T, size_t N>
auto ReshapeE(T *x, const FieldMetadata<N> &m, const size_t i, const int ne)
{
   const int v = m.vdim[i];
   if constexpr (is_value_fop_v<FOP> || is_gradient_fop_v<FOP>)
   {
      const int d = m.d1d(i);
      return Reshape(x, d, ny<DIM>(d), nz<DIM>(d), v, ne);
   }
   else
   {
      static_assert(is_identity_fop_v<FOP> || is_functionalvalue_fop_v<FOP>,
                    "Unsupported FieldOperator");
      if (m.is_sparse(i))
      { return Reshape(x, v, 1, 1, 1, m.sparse[i].nentries); }
      const int q = m.q1d(i);
      return Reshape(x, v, q, ny<DIM>(q), nz<DIM>(q), ne);
   }
}

/// Checks the sparse_tensor parameters of @a qfunc_t against their inputs,
/// and that no output is on a SparseParameterSpace
template <typename qfunc_t, typename inputs_t, size_t N, size_t M = 0>
void VerifySparseEntries(const FieldMetadata<N> &in,
                         const FieldMetadata<M> &out = {})
{
   // Outputs check
   for (size_t o = 0; o < M; o++)
   {
      MFEM_VERIFY(!out.is_sparse(o), "output " << o << " on a "
                  "SparseParameterSpace is not supported");
   }

   // Inputs check
   for_constexpr_host<N>([&](auto ic)
   {
      constexpr size_t i = ic.value;
      using param_t = typename qf_param_slot<qfunc_t, i>::qf_decay_param_t;
      if constexpr (is_sparse_tensor_v<param_t>)
      {
         static_assert(is_identity_fop_v<tuple_element_t<i, inputs_t>>,
                       "a sparse_tensor parameter needs an Identity input");
         MFEM_VERIFY(in.is_sparse(i), "sparse_tensor input " << i
                     << " needs a SparseParameterSpace");
         MFEM_VERIFY(param_t::entry_size == in.vdim[i],
                     "sparse_tensor entry size does not match the "
                     "SparseParameterSpace vdim for input " << i);
      }
      else
      {
         MFEM_VERIFY(!in.is_sparse(i), "input " << i << " on a "
                     "SparseParameterSpace needs a sparse_tensor parameter");
      }
   });
}

/// Views of the inputs @a inputs_t of an integrator: the E-vectors @a xe of
/// its fields, the weights of the integration rule and the entity orientations.
template <int DIM, typename inputs_t, typename entity_t, size_t N>
std::array<DeviceTensor<5, const real_t>, N>
InputViews(const IntegratorContext<entity_t> &ctx,
           const std::vector<Vector *> &xe, const FieldMetadata<N> &in)
{
   const int ne = ctx.nentities;

   // Allocate views for the E-vectors of the inputs.
   // Dimension 5 because:
   // - 3 (dof/quadrature axes x, y, z; extent 1 beyond DIM)
   // - 1 (VDIM, the field components)
   // - 1 (number of entities)
   std::array<DeviceTensor<3 + 1 + 1, const real_t>, N> XE;
   for_constexpr_host<N>([&](auto ic)
   {
      constexpr size_t i = ic.value;
      using FOP = tuple_element_t<i, inputs_t>;
      if constexpr (is_weight_fop_v<FOP>)
      {
         const int ir_q1d = tensor_1d_size(ctx.ir.GetNPoints(), DIM);
         const int qy = ny<DIM>(ir_q1d), qz = nz<DIM>(ir_q1d);
         MFEM_VERIFY(ctx.ir.GetNPoints() == ir_q1d * qy * qz,
                     "tensor-product IR expected");
         XE[i] = Reshape(ctx.ir.GetWeights().Read(), ir_q1d, qy, qz, 1, 1);
      }
      else if constexpr (is_orientation_fop_v<FOP>)
      {
         MFEM_VERIFY(ctx.orientation && ctx.orientation->Size() == ne,
                     "Size mismatch");
         XE[i] = Reshape(ctx.orientation->Read(), 1, 1, 1, 1, ne);
      }
      else
      {
         const int size = ESize<DIM, FOP>(in, i, ne);
         const Vector &x = *xe[in.idx[i]];
         MFEM_VERIFY(x.Size() == size, "Size mismatch");
         XE[i] = ReshapeE<DIM, FOP>(x.Read(), in, i, ne);
      }
   });
   return XE;
}


/// Views of the output E-vectors @a ye of the outputs @a outputs_t of an
/// integrator.
template <int DIM, typename outputs_t, typename entity_t, size_t N>
std::array<DeviceTensor<5, real_t>, N>
OutputViews(const IntegratorContext<entity_t> &ctx,
            std::vector<Vector *> &ye, const FieldMetadata<N> &out)
{
   const int ne = ctx.nentities;
   std::array<DeviceTensor<5, real_t>, N> YE;
   for_constexpr_host<N>([&](auto ic)
   {
      constexpr size_t i = ic.value;
      using FOP = tuple_element_t<i, outputs_t>;
      const int size = ESize<DIM, FOP>(out, i, ne);
      Vector &y = *ye[out.idx[i]];
      MFEM_VERIFY(y.Size() == size, "Size mismatch");
      YE[i] = ReshapeE<DIM, FOP>(y.ReadWrite(), out, i, ne);
   });
   return YE;
}


/// Views of the tangent @a dir, the E-vector of the field being
/// differentiated, for the inputs @a inputs_t that depend on it (@a dep); the
/// other inputs keep their view in @a XE. Weight and Orientation inputs never
/// have a tangent.
template <int DIM, typename inputs_t, typename entity_t, size_t N>
std::array<DeviceTensor<5, const real_t>, N>
TangentViews(const IntegratorContext<entity_t> &ctx, const Vector &dir,
             const FieldMetadata<N> &in, const std::array<bool, N> &dep,
             std::array<DeviceTensor<5, const real_t>, N> XE = {})
{
   const int ne = ctx.nentities;
   const real_t *d_dir = dir.Read();
   for_constexpr_host<N>([&](auto ic)
   {
      constexpr size_t i = ic.value;
      using FOP = tuple_element_t<i, inputs_t>;
      if constexpr (!(is_weight_fop_v<FOP> || is_orientation_fop_v<FOP>))
      {
         if (!dep[i]) { return; }
         const int size = ESize<DIM, FOP>(in, i, ne);
         MFEM_VERIFY(dir.Size() == size,
                     "tangent E-vector size mismatch for input " << i);
         XE[i] = ReshapeE<DIM, FOP>(d_dir, in, i, ne);
      }
   });
   return XE;
}

/// Views of the cotangents @a dir of the outputs @a outputs_t, stored one
/// output after the other.
template <int DIM, typename outputs_t, typename entity_t, size_t N>
std::array<DeviceTensor<5, const real_t>, N>
CotangentViews(const IntegratorContext<entity_t> &ctx, const Vector &dir,
               const FieldMetadata<N> &out)
{
   const int ne = ctx.nentities;
   std::array<DeviceTensor<5, const real_t>, N> XE;
   const real_t *d_dir = dir.Read();
   int offset = 0;
   for_constexpr_host<N>([&](auto ic)
   {
      constexpr size_t o = ic.value;
      using FOP = tuple_element_t<o, outputs_t>;
      const int size = ESize<DIM, FOP>(out, o, ne);
      MFEM_VERIFY(offset + size <= dir.Size(),
                  "cotangent E-vector too small for output " << o);
      XE[o] = ReshapeE<DIM, FOP>(d_dir + offset, out, o, ne);
      offset += size;
   });
   MFEM_VERIFY(offset == dir.Size(), "cotangent E-vector size mismatch");
   return XE;
}

/// Interpolates the field of the field operator @a FOP, q-function parameter
/// @a SLOT, from its E-vector view @a XE with the bases @a dtq into the
/// registers @a rarg of entity @a e.
/// Weight, Identity and Orientation are read at the quadrature points.
template <typename backend_t, typename qfunc_t, size_t SLOT, typename FOP,
          typename XE_t, typename rarg_t>
MFEM_HOST_DEVICE inline MFEM_FORCE_INLINE
void LoadField(typename backend_t::Shared &smem, const int e, const int q1d,
               const DofToQuadMap &dtq, XE_t &XE, rarg_t &rarg)
{
   const int d = dtq.B.GetShape()[DofToQuadMap::DOF];
   const int q = dtq.B.GetShape()[DofToQuadMap::QP];
   using param_t = typename qf_param_slot<qfunc_t, SLOT>::qf_decay_param_t;
   if constexpr (is_value_fop_v<FOP>)
   {
      backend_t::template LoadValue<rarg_t, XE_t, param_t>(
         smem, e, d, q, q1d, dtq.B, XE, rarg);
   }
   else if constexpr (is_gradient_fop_v<FOP>)
   {
      constexpr auto RNK = qf_param_slot<qfunc_t, SLOT>::extents.size();
      backend_t::template LoadGradient<RNK, rarg_t, XE_t, param_t>(
         smem, e, d, q, q1d, dtq.B, dtq.G, XE, rarg);
   }
   else
   {
      static_assert(is_weight_fop_v<FOP> || is_identity_fop_v<FOP> ||
                    is_orientation_fop_v<FOP>, "Unsupported FieldOperator");
   }
}

/// Integrates the registers @a rarg of entity @a e, q-function parameter
/// @a SLOT, against the test functions @a dtq of the field operator @a FOP
/// into its E-vector view @a YE. Identity and FunctionalValue are written at the
/// quadrature points.
template <typename backend_t, typename qfunc_t, size_t SLOT, typename FOP,
          typename YE_t, typename rarg_t>
MFEM_HOST_DEVICE inline MFEM_FORCE_INLINE
void WriteField(typename backend_t::Shared &smem, const int e, const int q1d,
                const DofToQuadMap &dtq, YE_t &YE, rarg_t &rarg)
{
   const int d = dtq.B.GetShape()[DofToQuadMap::DOF];
   const int q = dtq.B.GetShape()[DofToQuadMap::QP];
   using param_t = typename qf_param_slot<qfunc_t, SLOT>::qf_decay_param_t;
   if constexpr (is_value_fop_v<FOP>)
   {
      backend_t::template WriteValue<rarg_t, YE_t, param_t>(
         smem, e, d, q, q1d, dtq.B, YE, rarg);
   }
   else if constexpr (is_gradient_fop_v<FOP>)
   {
      constexpr auto RNK = qf_param_slot<qfunc_t, SLOT>::extents.size();
      backend_t::template WriteGradient<RNK, rarg_t, YE_t, param_t>(
         smem, e, d, q, q1d, dtq.B, dtq.G, YE, rarg);
   }
   else
   {
      static_assert(is_identity_fop_v<FOP> || is_functionalvalue_fop_v<FOP>,
                    "Unsupported FieldOperator");
   }
}

} // namespace mfem::future
