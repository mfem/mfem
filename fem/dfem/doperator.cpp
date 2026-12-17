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
   const future::detail::OperatorIntegrators &domain_integrators;
   const future::detail::OperatorIntegrators &boundary_integrators;
   const std::shared_ptr<future::detail::QpCachePool> &qp_cache_pool;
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
   // The derivatives get no state, it is prolonged and restricted once.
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
                          callbacks, use_cached_setup,
                          mult_level == MultLevel::LVECTOR,
                          IsFunctionalDerivative(derivative_ids[i]));
   }

   // Provide the state and do the shared setup.
   if (use_cached_setup) { SetupStatePA(derivatives, n, x); }
   else { SetupStateMF(derivatives, n, x); }
}

void DifferentiableOperator::GetSecondDerivatives(
   const second_derivative_key_t *keys, const size_t n, const MultiVector &x,
   const bool use_cached_setup,
   std::shared_ptr<DerivativeOperator> *derivatives)
{
   MFEM_ASSERT(HasFunctionalIntegrator(),
               "second derivatives are available only for functionals");

   // The derivatives get no state, it is prolonged and restricted once.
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
                          keys[i], no_state, infds, outfds, callbacks,
                          use_cached_setup, mult_level == MultLevel::LVECTOR);
   }

   // Provide the state and do the shared setup for second derivatives.
   if (use_cached_setup) { SetupStatePA(derivatives, n, x); }
   else { SetupStateMF(derivatives, n, x); }
}

void DifferentiableOperator::GetSecondDerivatives(
   const size_t *ids, const size_t n, const bool diagonal, const MultiVector &x,
   const bool use_cached_setup,
   std::shared_ptr<DerivativeOperator> *derivatives)
{
   // Position b of the row-major n x n layout holds the block
   // (ids[b / n], ids[b % n]). Keep the key and position of each selected
   // block that an integrator registered; the other positions stay null.
   std::vector<second_derivative_key_t> keys;
   std::vector<size_t> index;
   for (size_t b = 0; b < n * n; b++)
   {
      const second_derivative_key_t key {ids[b / n], ids[b % n]};
      if ((diagonal && key.first != key.second) ||
          !HasSecondDerivative(key.first, key.second)) { continue; }
      keys.push_back(key);
      index.push_back(b);
   }

   // Build them in one call, the others stay null.
   std::vector<std::shared_ptr<DerivativeOperator>> blocks(keys.size());
   GetSecondDerivatives(keys.data(), keys.size(), x, use_cached_setup,
                        blocks.data());
   for (size_t k = 0; k < keys.size(); k++) { derivatives[index[k]] = blocks[k]; }
}

void DifferentiableOperator::SetupStatePA(
   const std::shared_ptr<DerivativeOperator> *derivatives, const size_t n,
   const MultiVector &x)
{
   const bool lvector_mode = mult_level == MultLevel::LVECTOR;

   // Prolong the state once.
   prolongation(infds, x, infields_l, lvector_mode);

   // Restrict it once per entity type, on first use.
   std::array<bool, detail::num_entity_types> restricted {};

   // Take the caches of each derivative and run its setups.
   for (size_t i = 0; i < n; i++)
   {
      const auto &d = derivatives[i];
      for (size_t t = 0; t < detail::num_entity_types; t++)
      {
         auto *k = d->AllIntegrators()[t];
         if (k->callbacks.setup.empty()) { continue; }
         auto &ev = AllIntegrators()[t]->ev;
         if (!restricted[t])
         {
            ev.RestrictInputs(infds, infields_l);
            restricted[t] = true;
         }
         for (size_t slot : k->callbacks.cache_slots)
         {
            qp_cache_pool->Take(slot, d->qp_caches[slot]);
         }
         for (const auto &setup_callback : k->callbacks.setup)
         {
            setup_callback(ev.in_e, d->qp_caches);
         }
      }
      d->qp_cache_filled = true;
   }

   // Under LVECTOR, sync the user's state the L-vectors alias.
   if (lvector_mode) { detail::SyncLVectorAliasMemory(x, infields_l); }
}

void DifferentiableOperator::SetupStateMF(
   const std::shared_ptr<DerivativeOperator> *derivatives, const size_t n,
   const MultiVector &x)
{
   const bool lvector_mode = mult_level == MultLevel::LVECTOR;

   // Prolong the state once.
   prolongation(infds, x, infields_l, lvector_mode);

   // The E-vectors the derivatives share, freed with the last of them.
   const auto state_e = std::make_shared<detail::state_e_t>();

   // Restrict it once per entity type, on first use, and alias it in the
   // E-vectors of each derivative.
   for (size_t i = 0; i < n; i++)
   {
      // Extract the current derivative operator.
      const auto &d = derivatives[i];

      // Iterate over entity types for this derivative (Domain, Boundary)
      for (size_t t = 0; t < detail::num_entity_types; t++)
      {
         // This derivative's integrators and the parent's E-vectors of type t.
         auto *k = d->AllIntegrators()[t];
         auto &ev = AllIntegrators()[t]->ev;

         // Skip entity types without kernels.
         if (k->callbacks.actions.empty() && k->callbacks.setup.empty())
         {
            continue;
         }

         // Get the E-vector for this entity type from the shared state.
         // If empty, restrict on first use.
         std::vector<Vector> &x_e = (*state_e)[t];
         if (x_e.empty())
         {
            // Restrict into x_e, through pointers to its used E-vectors.
            x_e.resize(infds.size());
            std::vector<Vector *> x_e_ptrs(infds.size(), nullptr);
            for (size_t j = 0; j < x_e.size(); j++)
            {
               if (!ev.used_inputs[j]) { continue; }
               x_e[j].UseDevice(true);
               x_e_ptrs[j] = &x_e[j];
            }
            ev.RestrictInputs(infds, infields_l, x_e_ptrs);
            // Copy the E-vectors that alias infields_l, which the next Mult
            // overwrites. Under LVECTOR they alias x, as in GetDerivative().
            for (size_t j = 0; j < x_e.size(); j++)
            {
               if (lvector_mode || !ev.AliasesInput(infds, j)) { continue; }
               Vector state(x_e[j]);
               x_e[j].Swap(state);
            }
         }

         // Set up the E-vector pointers for the integrator.
         for (size_t j = 0; j < x_e.size(); j++)
         {
            if (!ev.used_inputs[j]) { continue; }
            k->ev.in_e[j] = new Vector;
            k->ev.in_e[j]->MakeRef(x_e[j], 0, x_e[j].Size());
            k->ev.in_e[j]->UseDevice(x_e[j].UseDevice());
         }
      }

      // Store the shared E-vector state in the derivative operator.
      d->shared_in_e = state_e;
   }

   // Under LVECTOR, sync the user's state the L-vectors alias.
   if (lvector_mode) { detail::SyncLVectorAliasMemory(x, infields_l); }
}

template <typename key_t>
std::map<key_t, size_t> DifferentiableOperator::CreateOwnersMap(
   const std::shared_ptr<DerivativeOperator> *derivatives,
   const size_t n) const
{
   std::map<key_t, size_t> owners;
   for (size_t i = 0; i < n; i++)
   {
      const DerivativeOperator &d = *derivatives[i];
      key_t key {};
      // Branch for second and first derivatives keys
      if constexpr (std::is_same_v<key_t, second_derivative_key_t>)
      {
         key = {d.outfds[0].id, d.direction.id};
      }
      else { key = d.direction.id; }
      MFEM_VERIFY(owners.emplace(key, i).second,
                  d.name << " is requested twice");
   }
   return owners;
}

bool DifferentiableOperator::ZeroActionOutputs(
   const std::shared_ptr<DerivativeOperator> *derivatives, const size_t n,
   const size_t t, std::vector<std::vector<bool>> &run)
{
   bool has_actions = false;
   for (size_t i = 0; i < n; i++)
   {
      auto *k = derivatives[i]->AllIntegrators()[t];
      run[i].assign(k->callbacks.actions.size(), true);
      if (k->callbacks.actions.empty()) { continue; }
      has_actions = true;
      k->ev.ZeroOutputs(derivatives[i]->outfds);
   }
   return has_actions;
}

void DifferentiableOperator::RunActions(
   const std::shared_ptr<DerivativeOperator> *derivatives, const size_t n,
   const size_t t, const std::vector<std::vector<bool>> &run,
   const Vector *const *dir, std::vector<Vector *> *const *outs)
{
   for (size_t i = 0; i < n; i++)
   {
      auto &d = *derivatives[i];
      auto *k = d.AllIntegrators()[t];
      const auto &callbacks = k->callbacks;
      for (size_t j = 0; j < callbacks.actions.size(); j++)
      {
         if (!run[i][j]) { continue; }
         callbacks.actions[j](k->ev.in_e, dir ? dir[i] : nullptr,
                              outs ? *outs[i] : k->ev.out_e, d.qp_caches);
      }
   }
}

void DifferentiableOperator::Assemble(
   const std::shared_ptr<DerivativeOperator> *derivatives, const size_t n,
   Vector *const *g) const
{
   // Check that all derivatives are functional gradients sharing the state
   // of one GetDerivatives() call, as the fused actions read it from one.
   for (size_t i = 0; i < n; i++)
   {
      MFEM_VERIFY(derivatives[i]->functional_gradient,
                  derivatives[i]->name << " is not the gradient of a "
                  "functional at a state");
      MFEM_VERIFY(derivatives[i]->shared_in_e &&
                  derivatives[i]->shared_in_e == derivatives[0]->shared_in_e,
                  derivatives[i]->name << " does not share the state of "
                  << derivatives[0]->name << ": the derivatives must come "
                  "from one GetDerivatives() call");
   }

   // 1. Map each derivative id to the index of its owner in derivatives.
   const std::map<size_t, size_t> owners =
      CreateOwnersMap<size_t>(derivatives, n);

   // Fused action outputs, indexed by input field.
   std::vector<Vector *> ye(infds.size(), nullptr);

   // 2. Apply the actions one entity type at a time (Domain, Boundary)
   for (size_t t = 0; t < detail::num_entity_types; t++)
   {
      // 2a. Zero the outputs of the gradients with actions on the entity
      // type, skip it if there are none. All their actions run unless a fused
      // action applies them.
      std::vector<std::vector<bool>> run(n);
      if (!ZeroActionOutputs(derivatives, n, t, run)) { continue; }

      // 2b. Fused actions, of the integrators whose derivative ids are a
      // subset of the requested ones.
      const auto &cbs = AllIntegrators()[t]->callbacks;
      for (size_t integ = 0; integ < cbs.fused_gradient_action.size(); integ++)
      {
         if (!cbs.fused_gradient_action[integ]) { continue; }
         const std::vector<size_t> &ids = cbs.integrator_derivative_ids[integ];
         size_t num_requested = 0;
         for (size_t id : ids) { num_requested += owners.count(id); }
         // Not all of its ids requested: their own actions run in 2c.
         if (num_requested < ids.size()) { continue; }

         // The gradients share the state, read it from the first.
         const DerivativeOperator &first = *derivatives[owners.at(ids[0])];
         const std::vector<Vector *> &xe = first.AllIntegrators()[t]->ev.in_e;

         // Point to the output E-vector of each gradient, whose own action of
         // this integrator then does not run.
         for (size_t id : ids)
         {
            const size_t i = owners.at(id);
            ye[FindIdx(id, infds)] =
               derivatives[i]->AllIntegrators()[t]->ev.out_e[0];
            run[i][cbs.DerivativeCallbackIndex(integ, id)] = false;
         }

         cbs.fused_gradient_action[integ](xe, ye);
      }

      // 2c. Remaining actions not covered by fused actions.
      // These use the registered individual actions of each integrator.
      RunActions(derivatives, n, t, run, nullptr);
   }

   // 3. Sum the outputs of each gradient into its vector, as in
   // DerivativeOperator::Assemble(Vector &).
   for (size_t i = 0; i < n; i++)
   {
      const DerivativeOperator &d = *derivatives[i];
      if (d.lvector_mode)
      {
         MultiVector g_l(*g[i]);
         detail::TransposeOutputs(d.AllIntegrators(),
                                  &detail::DerivativeCallbacks::actions,
                                  d.outfds, g_l);
         continue;
      }
      detail::TransposeOutputs(d.AllIntegrators(),
                               &detail::DerivativeCallbacks::actions,
                               d.outfds, d.daction_l);
      prolongation_transpose(d.outfds[0], *d.daction_l[0], *g[i]);
   }
}

void DifferentiableOperator::MultSecondDerivatives(
   const std::shared_ptr<DerivativeOperator> *derivatives, const size_t n,
   const Vector *const *x, Vector *const *y) const
{
   // Check that all derivatives have direct actions sharing the state of one
   // GetSecondDerivatives() call, as the fused actions read it from one.
   for (size_t i = 0; i < n; i++)
   {
      const DerivativeOperator &d = *derivatives[i];
      MFEM_VERIFY(d.shared_in_e && d.shared_in_e == derivatives[0]->shared_in_e,
                  d.name << " does not share the state of "
                  << derivatives[0]->name << ": the derivatives must come "
                  "from one GetSecondDerivatives() call without "
                  "use_cached_setup");
      d.VerifyKernel(DerivativeKernels::Action);
   }

   // 1. Map each (gradient, direction) block to the index of its owner in
   // derivatives.
   const std::map<second_derivative_key_t, size_t> owners =
      CreateOwnersMap<second_derivative_key_t>(derivatives, n);

   // 2. Prolong the direction of each block, as in DerivativeOperator::Mult(),
   // once per vector and field. Prolongation is done for the first block given it,
   // the others reuse its L-vector.
   std::map<std::pair<const Vector *, size_t>, const Vector *> prolonged;
   std::vector<const Vector *> dir_l(n);
   for (size_t i = 0; i < n; i++)
   {
      const DerivativeOperator &d = *derivatives[i];
      const auto [it, is_new] = prolonged.emplace(
                                   std::make_pair(x[i], d.direction.id), &d.direction_l);
      if (is_new)
      {
         prolongation(d.direction, *x[i], d.direction_l, d.lvector_mode);
      }
      dir_l[i] = it->second;
   }

   // 3. Pick the L-vector each vector sums its blocks into.
   // The first block given each vector.
   std::map<Vector *, const DerivativeOperator *> first_of;
   // The fields of each vector already written: the first write overwrites,
   // the others add.
   std::map<Vector *, std::vector<bool>> written;
   for (size_t i = 0; i < n; i++)
   {
      const DerivativeOperator &d = *derivatives[i];
      // Later blocks given the same vector sum into the first one's.
      if (!first_of.emplace(y[i], &d).second) { continue; }
      written[y[i]].assign(d.outfds.size(), false);
      // In L-vector mode, the vector itself.
      if (d.lvector_mode) { continue; }
      // Otherwise the first block's L-vector, never an alias of an E-vector
      // left by an earlier Mult().
      detail::ForgetEVectorAliases(d.AllIntegrators(), d.daction_l);
      if (d.daction_l[0] == nullptr)
      {
         d.daction_l[0] = new Vector(GetVSize(d.outfds[0]));
         d.daction_l[0]->UseDevice(true);
      }
   }

   // Fused action outputs, indexed by input field.
   std::vector<Vector *> ye(infds.size(), nullptr);

   // 4. Apply the actions one entity type at a time (Domain, Boundary)
   for (size_t t = 0; t < detail::num_entity_types; t++)
   {
      // 4a. Pick the row E-vector of each block and mark all its actions to
      // run individually; 4b unmarks those a fused action covers.
      std::vector<std::vector<bool>> run(n);
      std::vector<std::vector<Vector *> *> row_e(n, nullptr);
      // The block whose out_e is the row E-vector of each vector.
      std::map<Vector *, size_t> owner_of;
      // The blocks whose out_e is used: zeroed here, transposed in 4d.
      std::vector<size_t> row_owners;
      for (size_t i = 0; i < n; i++)
      {
         const DerivativeOperator &d = *derivatives[i];
         auto *k = d.AllIntegrators()[t];
         run[i].assign(k->callbacks.actions.size(), true);
         if (k->callbacks.actions.empty()) { continue; }

         // Blocks given the same vector share the out_e of the first one,
         // except Identity outputs, which overwrite instead of adding.
         const auto &space = d.outfds[0].data;
         const bool overwrites =
            std::holds_alternative<const VectorQuadratureSpace *>(space);
         const size_t owner =
            overwrites ? i : owner_of.emplace(y[i], i).first->second;
         if (owner == i)
         {
            k->ev.ZeroOutputs(d.outfds);
            row_owners.push_back(i);
         }
         row_e[i] = &derivatives[owner]->AllIntegrators()[t]->ev.out_e;
      }
      if (row_owners.empty()) { continue; }

      // 4b. Fused actions, one per direction of an integrator whose blocks
      // in that direction are all requested.
      const auto &cbs = AllIntegrators()[t]->callbacks;
      const size_t num_integrators = cbs.fused_second_derivative_action.size();
      for (size_t integ = 0; integ < num_integrators; integ++)
      {
         const std::vector<size_t> &ids = cbs.integrator_derivative_ids[integ];
         for (const auto &[direction_id, fused_action] :
              cbs.fused_second_derivative_action[integ])
         {
            // The owners of the column's blocks, if this call requested all of
            // them with one direction vector; otherwise they run individually
            // in 4c.
            std::vector<size_t> column;
            for (size_t id : ids)
            {
               const auto it = owners.find({id, direction_id});
               if (it == owners.end() ||
                   (!column.empty() && x[it->second] != x[column[0]]))
               {
                  break;
               }
               column.push_back(it->second);
            }
            if (column.size() < ids.size()) { continue; }

            // The blocks share the state and the direction, read them from
            // the first.
            const DerivativeOperator &first = *derivatives[column[0]];
            const std::vector<Vector *> &xe = first.AllIntegrators()[t]->ev.in_e;

            // The fused action adds each row into the row E-vector of its
            // owner, column[c].
            for (size_t c = 0; c < ids.size(); c++)
            {
               const size_t i = column[c];
               const size_t gradient_id = ids[c];
               const size_t row_idx = FindIdx(gradient_id, infds);
               const second_derivative_key_t key {gradient_id, direction_id};
               ye[row_idx] = (*row_e[i])[0];
               run[i][cbs.DerivativeCallbackIndex(integ, key)] = false;
            }

            fused_action(xe, dir_l[column[0]], ye, first.qp_caches);
         }
      }

      // 4c. Remaining actions not covered by fused actions.
      RunActions(derivatives, n, t, run, dir_l.data(), row_e.data());

      // 4d. Transpose each row E-vector into the L-vector of its vector, as
      // in DerivativeOperator::Mult().
      for (size_t i : row_owners)
      {
         const DerivativeOperator &d = *derivatives[i];
         const DerivativeOperator &f = *first_of.at(y[i]);
         MultiVector y_l(d.lvector_mode ? *y[i] : *f.daction_l[0]);
         d.AllIntegrators()[t]->ev.TransposeOutputs(d.outfds, y_l,
                                                    written.at(y[i]));
      }
   }

   // 5. Zero the fields of each vector no entity type wrote, and transpose
   // the L-vector into it once if it is a T-vector.
   for (const auto &[y_i, d] : first_of)
   {
      MultiVector y_l(d->lvector_mode ? *y_i : *d->daction_l[0]);
      detail::ZeroUnwritten(d->outfds, written.at(y_i), y_l);
      if (!d->lvector_mode)
      {
         prolongation_transpose(d->outfds[0], *d->daction_l[0], *y_i);
      }
   }

   // Under LVECTOR, sync the directions the L-vectors alias.
   if (mult_level != MultLevel::LVECTOR) { return; }
   for (const auto &[key, d_l] : prolonged)
   {
      if (d_l->Size() == key.first->Size()) { key.first->SyncMemory(*d_l); }
   }
}

void DifferentiableOperator::MultSecondDerivatives(
   const std::shared_ptr<DerivativeOperator> *H, const size_t m,
   const MultiVector &v, MultiVector &y) const
{
   const int n = v.NumBlocks();
   MFEM_VERIFY(static_cast<size_t>(n * n) == m && y.NumBlocks() == n,
               "the Hessian-vector product of " << m << " blocks needs "
               "one block of v and y per id");

   // Each non-null block (r, c) maps v[c] into y[r].
   // If a row is all empty we set teh output vector to zero.
   std::vector<std::shared_ptr<DerivativeOperator>> blocks;
   std::vector<const Vector *> x;
   std::vector<Vector *> ys;
   for (int r = 0; r < n; r++)
   {
      bool empty_row = true;
      for (int c = 0; c < n; c++)
      {
         if (!H[r * n + c]) { continue; }
         blocks.push_back(H[r * n + c]);
         x.push_back(&v[c]);
         ys.push_back(&y[r]);
         empty_row = false;
      }
      if (empty_row) { y[r] = 0.0; }
   }
   MultSecondDerivatives(blocks.data(), blocks.size(), x.data(), ys.data());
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
