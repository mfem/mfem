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

#include "doperator.hpp"

#include <algorithm>

#ifdef MFEM_USE_MPI

using namespace mfem;
using namespace mfem::future;

namespace
{
int GetTotalVSize(const std::vector<FieldDescriptor> &fds, bool lvector_mode)
{
   int size = 0;
   for (const auto &fd : fds)
   {
      size += lvector_mode ? mfem::future::GetVSize(fd)
              : mfem::future::GetTrueVSize(fd);
   }
   return size;
}

template <typename map_t>
const typename map_t::mapped_type &FindOrDefault(
   const map_t &map, const typename map_t::key_type &id,
   const typename map_t::mapped_type &fallback)
{
   const auto it = map.find(id);
   return it == map.end() ? fallback : it->second;
}

/// The integrators of every entity type and the output fields of the
/// derivatives keyed by @a key_t, see detail::OperatorCallbacks.
template <typename key_t>
struct DerivativeCallbackSet
{
   const detail::OperatorIntegrators &domain_integrators;
   const detail::OperatorIntegrators &boundary_integrators;
   const std::shared_ptr<detail::QpCachePool> &qp_cache_pool;
   const DerivativeMap<key_t, FieldDescriptor> &outfds;
};

/// The id of the field a derivative is applied to.
size_t DirectionId(size_t derivative_id) { return derivative_id; }

size_t DirectionId(const second_derivative_key_t &key) { return key.second; }

/// Build the DerivativeOperator of the derivative @a key in the direction
/// of the field DirectionId(@a key), at the state @a x, or without a state
/// if @a x is null.
template <typename key_t, typename vector_t>
std::shared_ptr<DerivativeOperator> MakeDerivativeOperator(
   const key_t &key,
   const vector_t *x,
   const std::vector<FieldDescriptor> &infds,
   const std::vector<FieldDescriptor> &default_outfds,
   const DerivativeCallbackSet<key_t> &callbacks,
   bool use_cached_setup,
   bool lvector_mode,
   bool functional_gradient = false)
{
   const size_t dfidx = FindIdx(DirectionId(key), infds);
   MFEM_VERIFY(dfidx != SIZE_MAX,
               "can't differentiate in the direction of field id "
               << DirectionId(key) << ", it is not an input field");
   const auto &doutfds = FindOrDefault(callbacks.outfds, key, default_outfds);
   const int height = GetTotalVSize(doutfds, lvector_mode);
   const int width = GetTotalVSize({infds[dfidx]}, lvector_mode);
   if (x == nullptr)
   {
      return std::make_shared<DerivativeOperator>(
                height, width,
                callbacks.domain_integrators, callbacks.boundary_integrators,
                callbacks.qp_cache_pool, key, doutfds == default_outfds,
                infds[dfidx], infds, doutfds, lvector_mode,
                functional_gradient, use_cached_setup);
   }
   return std::make_shared<DerivativeOperator>(
             height, width,
             callbacks.domain_integrators, callbacks.boundary_integrators,
             callbacks.qp_cache_pool, key, doutfds == default_outfds,
             infds[dfidx], *x, infds, doutfds, lvector_mode,
             functional_gradient, use_cached_setup);
}
}

DifferentiableOperator::DifferentiableOperator(
   const std::vector<FieldDescriptor> &infds,
   const std::vector<FieldDescriptor> &outfds,
   const ParMesh &mesh) :
   Operator(),
   mesh(mesh),
   infds(infds),
   outfds(outfds),
   domain_integrators(
      detail::MakeEntityIntegrators<Entity::Element, detail::OperatorCallbacks>(
         infds.size(), outfds.size())),
   boundary_integrators(
      detail::MakeEntityIntegrators<Entity::BoundaryElement,
      detail::OperatorCallbacks>(infds.size(), outfds.size()))
{
   unionfds.clear();
   unionfds.insert(unionfds.end(), infds.begin(), infds.end());
   unionfds.insert(unionfds.end(), outfds.begin(), outfds.end());
   std::sort(unionfds.begin(), unionfds.end());
   auto last = std::unique(unionfds.begin(), unionfds.end());
   unionfds.erase(last, unionfds.end());

   infields_l.resize(infds.size());
   for (size_t i = 0; i < infds.size(); i++)
   {
      infields_l[i] = new Vector(GetVSize(infds[i]));
      infields_l[i]->UseDevice(true);
   }
}

void DifferentiableOperator::SetMultLevel(MultLevel level)
{
   mult_level = level;
}

void DifferentiableOperator::Mult(const Vector &x, Vector &y) const
{
   MFEM_ASSERT(HasCallbacks(&detail::OperatorCallbacks::actions),
               "no integrators have been set");

   MFEM_ASSERT(dynamic_cast<const BlockVector*>(&x),
               "x needs to be a BlockVector");

   MFEM_ASSERT(dynamic_cast<const BlockVector*>(&y),
               "y needs to be a BlockVector");

   const auto &bx = static_cast<const BlockVector &>(x);
   auto &by = static_cast<BlockVector &>(y);

   Mult(bx, by);
}

void DifferentiableOperator::DisableTensorProductStructure(bool disable)
{
   use_tensor_product_structure = !disable;
}

std::shared_ptr<DerivativeOperator> DifferentiableOperator::GetDerivative(
   size_t derivative_id, const Vector &x)
{
   return MakeDerivativeOperator(
             derivative_id, &x, infds, outfds,
             DerivativeCallbackSet<size_t>
   {
      domain_integrators, boundary_integrators, qp_cache_pool,
      derivative_outfds
   },
   false,
   mult_level == MultLevel::LVECTOR,
   IsFunctionalDerivative(derivative_id));
}

std::shared_ptr<DerivativeOperator> DifferentiableOperator::GetDerivative(
   size_t derivative_id, const MultiVector &x, const bool use_cached_setup)
{
   return MakeDerivativeOperator(
             derivative_id, &x, infds, outfds,
             DerivativeCallbackSet<size_t>
   {
      domain_integrators, boundary_integrators, qp_cache_pool,
      derivative_outfds
   },
   use_cached_setup,
   mult_level == MultLevel::LVECTOR,
   IsFunctionalDerivative(derivative_id));
}

std::shared_ptr<DerivativeOperator> DifferentiableOperator::GetDerivative(
   size_t derivative_id)
{
   MFEM_ASSERT(HasFunctionalIntegrator(),
               "stateless GetDerivative is available only for functionals");

   const size_t dfidx = FindIdx(derivative_id, infds);
   MFEM_VERIFY(dfidx != SIZE_MAX,
               "can't differentiate with respect to field id "
               << derivative_id << ", it is not an input field");
   const auto &doutfds =
      FindOrDefault(derivative_outfds, derivative_id, outfds);

   return std::make_shared<DerivativeOperator>(
             GetTotalVSize(doutfds, mult_level == MultLevel::LVECTOR),
             GetTotalVSize({infds[dfidx]}, mult_level == MultLevel::LVECTOR),
             domain_integrators,
             boundary_integrators,
             qp_cache_pool,
             derivative_id,
             doutfds == outfds,
             infds,
             doutfds,
             mult_level == MultLevel::LVECTOR);
}

std::shared_ptr<DerivativeOperator> DifferentiableOperator::GetSecondDerivative(
   size_t derivative_id, const Vector &x)
{
   return GetSecondDerivative(derivative_id, derivative_id, x);
}

std::shared_ptr<DerivativeOperator> DifferentiableOperator::GetSecondDerivative(
   size_t gradient_id, size_t direction_id, const Vector &x)
{
   MFEM_ASSERT(HasFunctionalIntegrator(),
               "second derivatives are available only for functionals");

   return MakeDerivativeOperator(
             second_derivative_key_t{gradient_id, direction_id}, &x,
             infds, outfds,
             DerivativeCallbackSet<second_derivative_key_t>
   {
      domain_integrators, boundary_integrators, qp_cache_pool,
      second_derivative_outfds
   },
   false,
   mult_level == MultLevel::LVECTOR);
}

std::shared_ptr<DerivativeOperator> DifferentiableOperator::GetSecondDerivative(
   size_t derivative_id, const MultiVector &x, const bool use_cached_setup)
{
   return GetSecondDerivative(derivative_id, derivative_id, x, use_cached_setup);
}

std::shared_ptr<DerivativeOperator> DifferentiableOperator::GetSecondDerivative(
   size_t gradient_id, size_t direction_id, const MultiVector &x,
   const bool use_cached_setup)
{
   MFEM_ASSERT(HasFunctionalIntegrator(),
               "second derivatives are available only for functionals");

   return MakeDerivativeOperator(
             second_derivative_key_t{gradient_id, direction_id}, &x,
             infds, outfds,
             DerivativeCallbackSet<second_derivative_key_t>
   {
      domain_integrators, boundary_integrators, qp_cache_pool,
      second_derivative_outfds
   },
   use_cached_setup,
   mult_level == MultLevel::LVECTOR);
}

void DifferentiableOperator::GetDerivatives(
   const size_t *derivative_ids, const size_t n, const MultiVector &x,
   const bool use_cached_setup,
   std::shared_ptr<DerivativeOperator> *derivatives)
{
   // Matrix-free: the same as GetDerivative() for each ID, as the direct
   // actions need the state of each derivative.
   if (!use_cached_setup)
   {
      for (size_t i = 0; i < n; i++)
      {
         derivatives[i] = GetDerivative(derivative_ids[i], x, false);
      }
      return;
   }

   // Cached: the derivatives get no state, their caches are filled together.
   const MultiVector *no_state = nullptr;
   const DerivativeCallbackSet<size_t> callbacks
   {
      domain_integrators, boundary_integrators, qp_cache_pool,
      derivative_outfds
   };

   // Build the derivatives, without setting them up yet.
   for (size_t i = 0; i < n; i++)
   {
      derivatives[i] = MakeDerivativeOperator(
                          derivative_ids[i], no_state, infds, outfds,
                          callbacks, true,
                          mult_level == MultLevel::LVECTOR,
                          IsFunctionalDerivative(derivative_ids[i]));
   }

   // Fill the caches of all of them at once.
   FillFusedQpCaches(derivatives, n, x);
}

void DifferentiableOperator::GetSecondDerivatives(
   const second_derivative_key_t *keys, const size_t n, const MultiVector &x,
   const bool use_cached_setup,
   std::shared_ptr<DerivativeOperator> *derivatives)
{
   // Matrix-free: the same as GetSecondDerivative() for each block, as the
   // direct actions need the state of each derivative.
   if (!use_cached_setup)
   {
      for (size_t i = 0; i < n; i++)
      {
         derivatives[i] =
            GetSecondDerivative(keys[i].first, keys[i].second, x, false);
      }
      return;
   }

   MFEM_ASSERT(HasFunctionalIntegrator(),
               "second derivatives are available only for functionals");

   // Cached: the derivatives get no state, their caches are filled together.
   const MultiVector *no_state = nullptr;
   const DerivativeCallbackSet<second_derivative_key_t> callbacks
   {
      domain_integrators, boundary_integrators, qp_cache_pool,
      second_derivative_outfds
   };

   // Build the derivatives, without setting them up yet.
   for (size_t i = 0; i < n; i++)
   {
      derivatives[i] = MakeDerivativeOperator(
                          keys[i], no_state, infds, outfds, callbacks, true,
                          mult_level == MultLevel::LVECTOR);
   }

   // Fill the caches of all of them at once.
   FillFusedQpCaches(derivatives, n, x);
}

std::vector<DerivativeOperator *> DifferentiableOperator::MapSlotOwners(
   const std::shared_ptr<DerivativeOperator> *derivatives,
   const size_t n) const
{
   std::vector<DerivativeOperator *> slot_owner(qp_cache_pool->NumSlots(),
                                                nullptr);
   for (size_t i = 0; i < n; i++)
   {
      for (auto *k : derivatives[i]->AllIntegrators())
      {
         for (size_t slot : k->callbacks.cache_slots)
         {
            slot_owner[slot] = derivatives[i].get();
         }
      }
   }
   return slot_owner;
}

namespace
{
/// Flag in @a requested each of the @a slots of a fused callback that has an
/// owner in @a slot_owner, i.e. whose derivative was requested, and return
/// how many are flagged.
int FlagRequested(const std::vector<size_t> &slots,
                  const std::vector<DerivativeOperator *> &slot_owner,
                  std::vector<bool> &requested)
{
   requested.resize(slots.size());
   int num_requested = 0;
   for (size_t d = 0; d < slots.size(); d++)
   {
      requested[d] = slot_owner[slots[d]] != nullptr;
      num_requested += requested[d];
   }
   return num_requested;
}
}

void DifferentiableOperator::FillFusedQpCaches(
   const std::shared_ptr<DerivativeOperator> *derivatives, const size_t n,
   const MultiVector &x)
{
   const bool lvector_mode = mult_level == MultLevel::LVECTOR;

   // 1. Prolong the state once.
   prolongation(infds, x, infields_l, lvector_mode);

   // 2. Map each cache slot of the requested derivatives to the derivative
   // operator that owns it.
   std::vector<DerivativeOperator *> slot_owner = MapSlotOwners(derivatives, n);

   // Every cache is taken from the pool and ends up in its owner's
   // qp_caches. A per-derivative setup fills it there in place. A fused setup
   // fills the caches of several owners in one call, so it fills them here,
   // indexed by slot, and then hands each one to its owner.
   std::vector<Vector> caches(slot_owner.size());

   // 3. Fill the caches one entity type at a time, in the order of
   // entity type (domain, boundary).
   for (size_t t = 0; t < detail::num_entity_types; t++)
   {
      // Integrators of the current entity type.
      auto entity_integrators = AllIntegrators()[t];

      // Skip the entity type if no requested derivative has a setup on it.
      bool has_setups = false;
      for (size_t i = 0; i < n; i++)
      {
         const auto &callbacks = derivatives[i]->AllIntegrators()[t]->callbacks;
         has_setups = has_setups || !callbacks.setup.empty();
      }
      if (!has_setups) { continue; }

      // 3a. Restrict the state once, for all the setups of the entity type.
      auto &ev = entity_integrators->ev;
      ev.RestrictInputs(infds, infields_l);

      // 3b. Fused setups: an integrator with two or more requested
      // derivatives fills all their caches in one kernel, staged in caches.
      const auto &cbs = entity_integrators->callbacks;
      for (size_t integ = 0; integ < cbs.fused_derivative_setup.size(); integ++)
      {
         // Flag the requested derivatives. With fewer than two, skip the
         // fused setup and their slots keep their owners and 3c fills them.
         const auto &slots = cbs.fused_cache_slots[integ];
         std::vector<bool> requested;
         if (FlagRequested(slots, slot_owner, requested) < 2) { continue; }

         // Take their caches from the pool so the fused setup can fill them.
         for (size_t d = 0; d < slots.size(); d++)
         {
            if (!requested[d]) { continue; }
            qp_cache_pool->Take(slots[d], caches[slots[d]]);
         }

         // Call the fused derivative setup with the restricted inputs, the caches, and the requested flags.
         cbs.fused_derivative_setup[integ](ev.in_e, caches, requested);

         // Hand each cache to its owner.
         for (size_t d = 0; d < slots.size(); d++)
         {
            if (!requested[d]) { continue; }
            const size_t slot = slots[d];
            slot_owner[slot]->qp_caches[slot].Swap(caches[slot]);
            slot_owner[slot] = nullptr;
         }
      }

      // 3c. Per-derivative setups of the caches no fused setup filled:
      // setup[j] fills cache_slots[j] of its derivative.
      for (size_t i = 0; i < n; i++)
      {
         auto &d = *derivatives[i];
         const auto &callbacks = d.AllIntegrators()[t]->callbacks;
         for (size_t j = 0; j < callbacks.setup.size(); j++)
         {
            const size_t slot = callbacks.cache_slots[j];
            if (slot_owner[slot] == nullptr) { continue; }
            qp_cache_pool->Take(slot, d.qp_caches[slot]);
            callbacks.setup[j](ev.in_e, d.qp_caches);
         }
      }
   }

   // 4. Mark the caches of all the derivatives as filled.
   for (size_t i = 0; i < n; i++) { derivatives[i]->qp_cache_filled = true; }

   // 5. Under LVECTOR, sync the user's state the L-vectors alias.
   if (lvector_mode) { detail::SyncLVectorAliasMemory(x, infields_l); }
}

void DifferentiableOperator::MultTranspose(
   const std::shared_ptr<DerivativeOperator> *derivatives, const size_t n,
   const MultiVector &x, MultiVector *const *y) const
{
   if (n == 0) { return; }

   // 1. Check the transposes and fill the caches not filled yet.
   for (size_t i = 0; i < n; i++)
   {
      derivatives[i]->VerifyKernel(DerivativeKernels::ApplyTranspose);
      derivatives[i]->EnsureQpCache();
      MFEM_VERIFY(derivatives[i]->outfds == derivatives[0]->outfds,
                  "the derivatives need the same output fields");
   }

   // 2. Prolong the direction once, into the workspace of the first
   // derivative, and use it for the transposes of all of them.
   const DerivativeOperator &first = *derivatives[0];
   const bool lvector_mode = first.lvector_mode;
   prolongation(first.outfds, x, first.transpose_direction_l, lvector_mode);
   const std::vector<Vector *> &direction_l = first.transpose_direction_l;

   // 3. Map each cache slot of the derivatives to the derivative operator
   // that owns it.
   std::vector<DerivativeOperator *> slot_owner = MapSlotOwners(derivatives, n);

   // A fused transpose reads the caches of several owners, indexed by slot,
   // and writes into the input result E-vectors of each owner, indexed by
   // input field: every derivative writes the field it is taken w.r.t.
   std::vector<Vector *> caches(slot_owner.size(), nullptr);
   std::vector<Vector *> ye(infds.size(), nullptr);

   // 4. Apply the transposes one entity type at a time.
   for (size_t t = 0; t < detail::num_entity_types; t++)
   {
      // 4a. Zero the input results of the derivatives with transposes on the
      // entity type, skip it if there are none.
      bool has_transposes = false;
      for (size_t i = 0; i < n; i++)
      {
         auto *k = derivatives[i]->AllIntegrators()[t];
         if (k->callbacks.transpose.empty()) { continue; }
         has_transposes = true;
         k->ev.ZeroInputResults(infds);
      }
      if (!has_transposes) { continue; }

      // 4b. Fused transposes: an integrator with two or more requested
      // derivatives applies all their transposes in one kernel.
      const auto &cbs = AllIntegrators()[t]->callbacks;
      for (size_t integ = 0; integ < cbs.fused_derivative_transpose.size();
           integ++)
      {
         if (!cbs.fused_derivative_transpose[integ]) { continue; }

         // Flag the requested derivatives. With fewer than two, skip the
         // fused transpose and their slots keep their owners and 4c applies
         // them.
         const auto &slots = cbs.fused_cache_slots[integ];
         std::vector<bool> requested;
         if (FlagRequested(slots, slot_owner, requested) < 2) { continue; }

         // Point to the cache and the input result E-vector of each owner,
         // whose transposes the fused transpose applies.
         for (size_t d = 0; d < slots.size(); d++)
         {
            if (!requested[d]) { continue; }
            DerivativeOperator *owner = slot_owner[slots[d]];
            caches[slots[d]] = &owner->qp_caches[slots[d]];
            const size_t field = FindIdx(owner->direction.id, infds);
            ye[field] = owner->AllIntegrators()[t]->ev.in_result_e[field];
            slot_owner[slots[d]] = nullptr;
         }

         cbs.fused_derivative_transpose[integ](direction_l, caches, ye,
                                               requested);
      }

      // 4c. Per-derivative transposes of the caches no fused transpose read:
      // transpose[j] reads cache_slots[j] of its derivative.
      for (size_t i = 0; i < n; i++)
      {
         auto &d = *derivatives[i];
         auto *k = d.AllIntegrators()[t];
         const auto &callbacks = k->callbacks;
         MFEM_ASSERT(callbacks.transpose.empty() ||
                     callbacks.transpose.size() == callbacks.cache_slots.size(),
                     "internal error");
         for (size_t j = 0; j < callbacks.transpose.size(); j++)
         {
            if (slot_owner[callbacks.cache_slots[j]] == nullptr) { continue; }
            callbacks.transpose[j](k->ev.in_e, direction_l, k->ev.in_result_e,
                                   d.qp_caches);
         }
      }
   }

   // 5. Sum the input results of each derivative into its result.
   for (size_t i = 0; i < n; i++)
   {
      const DerivativeOperator &d = *derivatives[i];
      Vector &result = (*y[i])[0];
      const size_t deriv_idx = FindIdx(d.direction.id, infds);
      if (lvector_mode)
      {
         // Apply transposed restriction straight into the result.
         MultiVector result_l(static_cast<int>(infds.size()));
         result_l.MakeRef(static_cast<int>(deriv_idx), result);
         detail::TransposeInputResults(d.AllIntegrators(),
                                       &detail::DerivativeCallbacks::transpose,
                                       infds, result_l);
      }
      else
      {
         detail::TransposeInputResults(d.AllIntegrators(),
                                       &detail::DerivativeCallbacks::transpose,
                                       infds, d.transpose_result_l);
         prolongation_transpose(d.direction, *d.transpose_result_l[deriv_idx],
                                result);
      }
   }

   // 6. Under LVECTOR, sync the user's direction the L-vectors alias.
   if (lvector_mode) { detail::SyncLVectorAliasMemory(x, direction_l); }
}

void DifferentiableOperator::Assemble(
   const std::shared_ptr<DerivativeOperator> *derivatives, const size_t n,
   Vector *const *g) const
{
   // Check that all derivatives are functional gradients.
   for (size_t i = 0; i < n; i++)
   {
      MFEM_VERIFY(derivatives[i]->functional_gradient,
                  derivatives[i]->name << " is not the gradient of a "
                  "functional at a state");
   }

   // 1. Map each gradient slot to its owner. Gradients have no qp cache,
   // slots only identify the per-gradient actions a fused action replaces.
   std::vector<DerivativeOperator *> slot_owner = MapSlotOwners(derivatives, n);

   // Fused action outputs, indexed by input field.
   std::vector<Vector *> ye(infds.size(), nullptr);

   // 2. Apply the actions one entity type at a time (Domain, Boundary)
   for (size_t t = 0; t < detail::num_entity_types; t++)
   {
      // 2a. Zero the outputs of the gradients with actions on the entity
      // type, skip it if there are none.
      bool has_actions = false;
      for (size_t i = 0; i < n; i++)
      {
         auto *k = derivatives[i]->AllIntegrators()[t];
         if (k->callbacks.actions.empty()) { continue; }
         has_actions = true;
         k->ev.ZeroOutputs(derivatives[i]->outfds);
      }
      if (!has_actions) { continue; }

      // 2b. Fused actions (only integrator with derivatives ALL requested)
      const auto &cbs = AllIntegrators()[t]->callbacks;
      for (size_t integ = 0; integ < cbs.fused_gradient_action.size(); integ++)
      {
         // The fused action writes all of its gradients, so unless all are
         // requested, skip it: their slots keep their owners and 2c applies
         // them one at a time.
         const auto &slots = cbs.fused_cache_slots[integ];
         const auto &fields = cbs.fused_gradient_fields[integ];
         size_t num_requested = 0;
         for (size_t slot : slots)
         {
            num_requested += slot_owner[slot] != nullptr;
         }
         if (num_requested < slots.size())
         {
            if (num_requested > 0)
            {
               // We don't support subsets of Derivatives requested for gradient
               // so we fall back to assembling them one at a time.
               MFEM_WARNING("only " << num_requested << " of the "
                            << slots.size() << " gradients of an integrator "
                            "are requested: they are assembled one at a time "
                            "instead of by its fused action. Request all of "
                            "them to fuse them.");
            }
            continue;
         }

         // The state is restricted by every gradient, read it from the first.
         const std::vector<Vector *> &xe =
            slot_owner[slots[0]]->AllIntegrators()[t]->ev.in_e;

         // Point to the output E-vector of each gradient.
         for (size_t d = 0; d < slots.size(); d++)
         {
            DerivativeOperator *owner = slot_owner[slots[d]];
            ye[fields[d]] = owner->AllIntegrators()[t]->ev.out_e[0];
            slot_owner[slots[d]] = nullptr;
         }

         cbs.fused_gradient_action[integ](xe, ye);
      }

      // 2c. Per-derivative actions of the slots no fused action applied
      for (size_t i = 0; i < n; i++)
      {
         auto &d = *derivatives[i];
         auto *k = d.AllIntegrators()[t];
         const auto &callbacks = k->callbacks;
         MFEM_ASSERT(callbacks.actions.size() == callbacks.cache_slots.size(),
                     "internal error");
         for (size_t j = 0; j < callbacks.actions.size(); j++)
         {
            if (slot_owner[callbacks.cache_slots[j]] == nullptr) { continue; }
            callbacks.actions[j](k->ev.in_e, nullptr, k->ev.out_e,
                                 d.qp_caches);
         }
      }
   }

   // 3. Sum the outputs of each gradient into its vector, as in
   // DerivativeOperator::Assemble(Vector &).
   for (size_t i = 0; i < n; i++)
   {
      const DerivativeOperator &d = *derivatives[i];
      detail::TransposeOutputs(d.AllIntegrators(),
                               &detail::DerivativeCallbacks::actions,
                               d.outfds, d.daction_l);
      prolongation_transpose(d.outfds[0], *d.daction_l[0], *g[i],
                             d.lvector_mode);
   }
}

bool DifferentiableOperator::HasSecondDerivative(size_t gradient_id,
                                                 size_t direction_id) const
{
   const second_derivative_key_t derivative_key{gradient_id, direction_id};
   for (const auto *k : AllIntegrators())
   {
      if (detail::FindNonEmpty(k->callbacks.second_derivative_kernels,
                               derivative_key))
      {
         return true;
      }
   }
   return false;
}


void FDJacobian::Mult(const Vector &v, Vector &y) const
{
   // See [1] for choice of eps.
   //
   // [1] Woodward, C.S., Gardner, D.J. and Evans, K.J., 2015. On the use of
   // finite difference matrix-vector products in Newton-Krylov solvers for
   // implicit climate dynamics with spectral elements. Procedia Computer
   // Science, 51, pp.2036-2045.
   real_t eps;
   if (fixed_eps > 0.0)
   {
      eps = fixed_eps;
   }
   else
   {
      const real_t vnorm_local = v.Norml2();
      real_t vnorm;
      MPI_Allreduce(&vnorm_local, &vnorm, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                    MPI_COMM_WORLD);
      eps = lambda * (lambda + xnorm / vnorm);
   }

   // x + eps * v
   {
      const auto d_v = v.Read();
      const auto d_x = x.Read();
      auto d_xpev = xpev.Write();
      mfem::forall(x.Size(), [=] MFEM_HOST_DEVICE (int i)
      {
         d_xpev[i] = d_x[i] + eps * d_v[i];
      });
   }

   // y = f(x + eps * v)
   op.Mult(xpev, y);

   // y = (f(x + eps * v) - f(x)) / eps
   {
      const auto d_f = f.Read();
      auto d_y = y.ReadWrite();
      mfem::forall(f.Size(), [=] MFEM_HOST_DEVICE (int i)
      {
         d_y[i] = (d_y[i] - d_f[i]) / eps;
      });
   }
}

#endif // MFEM_USE_MPI
