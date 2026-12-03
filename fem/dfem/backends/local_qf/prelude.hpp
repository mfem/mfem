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

#include "../../integrator_ctx.hpp"
#include "action.hpp"
#include "derivative_action.hpp"
#include "derivative_setup.hpp"
#include "derivative_apply.hpp"
#include "derivative_assemble.hpp"
#include "derivative_assemble_diagonal.hpp"
#include "derivative_apply_transpose.hpp"

namespace mfem::future
{

struct LocalQFBackend
{
   /**
    * @brief Make an action for a local Q-function backend.
    *
    * @param ctx The integrator context.
    * @param args The arguments to the action.
    * @return The action.
    */
   template<typename entity_t,
            typename qfunc_t, typename inputs_t, typename outputs_t>
   static auto MakeAction(
      const IntegratorContext<entity_t> &ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs)
   {
      return LocalQFImpl::Action<qfunc_t, inputs_t, outputs_t, entity_t>(
                ctx, qfunc, inputs, outputs);
   }

   /**
    * @brief Make a derivative action for a local Q-function backend.
    *
    * @tparam derivative_id The id of the derivative.
    * @param ctx The integrator context.
    * @param args The arguments to the derivative action.
    * @return The derivative action.
    */
   template<int id, typename entity_t,
            typename qfunc_t, typename inputs_t, typename outputs_t>
   static auto MakeDerivativeAction(
      const IntegratorContext<entity_t> &ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs)
   {
      return LocalQFImpl::DerivativeAction<id, qfunc_t, inputs_t, outputs_t,
             entity_t>(
                ctx, qfunc, inputs, outputs);
   }

   template<
      int derivative_id,
      typename entity_t,
      typename qfunc_t,
      typename inputs_t,
      typename outputs_t>
   static auto MakeDerivativeSetup(
      const IntegratorContext<entity_t> &ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs,
      size_t qp_cache_slot)
   {
      return MakeDerivativeSetup<Derivatives<derivative_id>>(
                ctx, qfunc, inputs, outputs, {qp_cache_slot});
   }

   static constexpr bool fused_derivative_setup = true;

   /// The setup of the derivatives @a derivative_ids_t, a Derivatives<> list,
   /// into the qp caches @a qp_cache_slots.
   template<
      typename derivative_ids_t,
      typename entity_t,
      typename qfunc_t,
      typename inputs_t,
      typename outputs_t>
   static auto MakeDerivativeSetup(
      const IntegratorContext<entity_t> &ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs,
      const std::vector<size_t> &qp_cache_slots)
   {
      return LocalQFImpl::DerivativeSetup<
             derivative_ids_t, qfunc_t, inputs_t, outputs_t, entity_t>(
                ctx, qfunc, inputs, outputs, qp_cache_slots);
   }

   template<
      int derivative_id,
      typename entity_t,
      typename qfunc_t,
      typename inputs_t,
      typename outputs_t>
   static auto MakeDerivativeApply(
      const IntegratorContext<entity_t> &ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs,
      size_t qp_cache_slot)
   {
      return LocalQFImpl::DerivativeApply<
             derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>(ctx, qfunc, inputs,
                                                                    outputs, qp_cache_slot);
   }

   template<
      int derivative_id,
      typename entity_t,
      typename qfunc_t,
      typename inputs_t,
      typename outputs_t>
   static auto MakeDerivativeApplyTranspose(
      const IntegratorContext<entity_t> &ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs,
      size_t qp_cache_slot)
   {
      return MakeDerivativeApplyTranspose<Derivatives<derivative_id>>(
                ctx, qfunc, inputs, outputs, {qp_cache_slot});
   }

   /// The transpose of the derivatives @a derivative_ids_t, a Derivatives<>
   /// list, with the qp caches @a qp_cache_slots.
   template<
      typename derivative_ids_t,
      typename entity_t,
      typename qfunc_t,
      typename inputs_t,
      typename outputs_t>
   static auto MakeDerivativeApplyTranspose(
      const IntegratorContext<entity_t> &ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs,
      const std::vector<size_t> &qp_cache_slots)
   {
      return LocalQFImpl::DerivativeApplyTranspose<
             derivative_ids_t, qfunc_t, inputs_t, outputs_t, entity_t>(
                ctx, qfunc, inputs, outputs, qp_cache_slots);
   }

   template<
      int derivative_id,
      typename entity_t,
      typename qfunc_t,
      typename inputs_t,
      typename outputs_t>
   static auto MakeDerivativeAssemble(
      const IntegratorContext<entity_t> &ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs,
      size_t qp_cache_slot,
      std::shared_ptr<const OutputFieldGroups<outputs_t>> output_groups)
   {
      return LocalQFImpl::DerivativeAssemble<
             derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>(ctx, qfunc, inputs,
                                                                    outputs, qp_cache_slot,
                                                                    output_groups);
   }

   template<
      int derivative_id,
      typename entity_t,
      typename qfunc_t,
      typename inputs_t,
      typename outputs_t>
   static auto MakeDerivativeAssembleDiagonal(
      const IntegratorContext<entity_t> &ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs,
      size_t qp_cache_slot,
      std::shared_ptr<const OutputFieldGroups<outputs_t>> output_groups)
   {
      return LocalQFImpl::DerivativeAssembleDiagonal<
             derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>(ctx, qfunc, inputs,
                                                                    outputs, qp_cache_slot,
                                                                    output_groups);
   }
};

// ────────────────────────────────────────────────────────────────────────────
template<int DIM, int Q1D, typename QT, typename IT, typename OT,
         typename ET>
inline void AddAction()
{
   using ker = LocalQFImpl::Action<QT, IT, OT, ET>;
   if constexpr (Q1D <= 8)
   {
      ker::ActionLO::template Specialization<DIM, Q1D>::Add();
   }
   else
   {
      ker::ActionHO::template Specialization<DIM, Q1D>::Add();
   }
}

// ────────────────────────────────────────────────────────────────────────────
template<int DIM, int Q1D, int DID, typename QT, typename IT, typename OT,
         typename ET>
inline void AddDerivativeAction()
{
   using ker = LocalQFImpl::DerivativeAction<DID, QT, IT, OT, ET>;
   if constexpr (Q1D <= 8)
   {
      ker::DerivativeActionLO::template Specialization<DIM, Q1D>::Add();
   }
   else
   {
      ker::DerivativeActionHO::template Specialization<DIM, Q1D>::Add();
   }
}

// ────────────────────────────────────────────────────────────────────────────
/// The setup of the derivatives @a DIDS, a Derivatives<> list.
template<int DIM, int Q1D, typename DIDS, typename QT, typename IT,
         typename OT, typename ET>
inline void AddDerivativeSetup()
{
   using ker = LocalQFImpl::DerivativeSetup<DIDS, QT, IT, OT, ET>;
   if constexpr (Q1D <= 8)
   {
      ker::DerivativeSetupLO::template Specialization<DIM, Q1D>::Add();
   }
   else
   {
      ker::DerivativeSetupHO::template Specialization<DIM, Q1D>::Add();
   }
}

template<int DIM, int Q1D, int DID, typename QT, typename IT, typename OT,
         typename ET>
inline void AddDerivativeSetup()
{
   AddDerivativeSetup<DIM, Q1D, Derivatives<DID>, QT, IT, OT, ET>();
}

// ────────────────────────────────────────────────────────────────────────────
template<int DIM, int Q1D, int DID, typename QT, typename IT, typename OT,
         typename ET>
inline void AddDerivativeApply()
{
   using ker = LocalQFImpl::DerivativeApply<DID, QT, IT, OT, ET>;
   if constexpr (Q1D <= 8)
   {
      ker::DerivativeApplyLO::template Specialization<DIM, Q1D>::Add();
   }
   else
   {
      ker::DerivativeApplyHO::template Specialization<DIM, Q1D>::Add();
   }
}

// ────────────────────────────────────────────────────────────────────────────
/// The transpose of the derivatives @a DIDS, a Derivatives<> list.
template<int DIM, int Q1D, typename DIDS, typename QT, typename IT,
         typename OT, typename ET>
inline void AddDerivativeApplyTranspose()
{
   using ker = LocalQFImpl::DerivativeApplyTranspose<DIDS, QT, IT, OT, ET>;
   if constexpr (Q1D <= 8)
   {
      ker::DerivativeApplyTransposeLO::template Specialization<DIM, Q1D>::Add();
   }
   else
   {
      ker::DerivativeApplyTransposeHO::template Specialization<DIM, Q1D>::Add();
   }
}

template<int DIM, int Q1D, int DID, typename QT, typename IT, typename OT,
         typename ET>
inline void AddDerivativeApplyTranspose()
{
   AddDerivativeApplyTranspose<DIM, Q1D, Derivatives<DID>, QT, IT, OT, ET>();
}

// ────────────────────────────────────────────────────────────────────────────
// Apply the same DericativeKernel selection to the specializations
template<int DIM, int Q1D, typename QT, typename IT, typename OT,
         typename ET,
         typename derivative_ids_t = std::index_sequence<>,
         DerivativeKernels kernels = DerivativeKernels::All>
inline void AddLocalSpecializations()
{
   AddAction<DIM, Q1D, QT, IT, OT, ET>();

   for_constexpr_host([&](auto i)
   {
      using derivative_id = decltype(i);
      if constexpr (HasAllKernels(kernels, DerivativeKernels::Action))
      {
         AddDerivativeAction<DIM, Q1D, derivative_id::value, QT, IT, OT, ET>();
      }
      if constexpr (NeedsQpCache(kernels))
      {
         AddDerivativeSetup<DIM, Q1D, derivative_id::value, QT, IT, OT, ET>();
      }
      if constexpr (HasAllKernels(kernels, DerivativeKernels::Apply))
      {
         AddDerivativeApply<DIM, Q1D, derivative_id::value, QT, IT, OT, ET>();
      }
      if constexpr (HasAllKernels(kernels, DerivativeKernels::ApplyTranspose))
      {
         AddDerivativeApplyTranspose<DIM, Q1D, derivative_id::value, QT, IT, OT, ET>();
      }
   }, derivative_ids_t{});

   // Add fused callbacks across multiple derivatives
   if constexpr (NeedsQpCache(kernels) && derivative_ids_t::size() > 1)
   {
      AddDerivativeSetup<DIM, Q1D, derivative_ids_t, QT, IT, OT, ET>();
   }
   if constexpr (HasAllKernels(kernels, DerivativeKernels::ApplyTranspose) &&
                 derivative_ids_t::size() > 1)
   {
      AddDerivativeApplyTranspose<DIM, Q1D, derivative_ids_t, QT, IT, OT, ET>();
   }
}

}
