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
#include "../util.hpp"
#include "../local_qf/derivative_setup.hpp"
#include <utility>

namespace mfem::future::GlobalQFImpl
{

// nvcc does not allow extended host/device lambdas inside generic lambdas.
static inline void seed_shadow_column(const int gnqp_local,
                                      real_t *shadow_ptr,
                                      const int c_shadow,
                                      const int input_size_s)
{
   mfem::forall(gnqp_local, [=] MFEM_HOST_DEVICE(int gq)
   {
      shadow_ptr[c_shadow + input_size_s * gq] = 1.0;
   });
}

// nvcc does not allow extended host/device lambdas inside generic lambdas.
template<bool reset_shadow>
static void store_cache_columns(const int gnqp_local,
                                const int num_qp_local,
                                const int trial_vdim_local,
                                const int total_trial_op_dim_local,
                                const int residual_size_local,
                                const int test_vdim_o,
                                const int test_op_dim_o,
                                const int yq_out_size,
                                const int out_offset_o,
                                const int col,
                                const int *d_entities,
                                const real_t *yq_d,
                                real_t *cache_d,
                                real_t *shadow_ptr,
                                const int c_shadow,
                                const int input_size_s)
{
   // The cache is (q, cache_idx, e) with the quadrature index
   // fastest, so gq is the fastest-varying thread index to keep
   // the stores coalesced.
   mfem::forall(gnqp_local * yq_out_size, [=] MFEM_HOST_DEVICE(int idx)
   {
      const int gq       = idx % gnqp_local;
      const int c_out    = idx / gnqp_local;
      const int q        = gq % num_qp_local;
      const int entity   = d_entities[gq / num_qp_local];
      const int out_comp = out_offset_o +
                           (c_out % test_vdim_o) * test_op_dim_o +
                           c_out / test_vdim_o;
      const int cache_idx =
         out_comp * trial_vdim_local * total_trial_op_dim_local + col;
      cache_d[q + num_qp_local *
                (cache_idx + residual_size_local * entity)] =
                 yq_d[c_out + yq_out_size * gq];
      if (reset_shadow && c_out == 0)
      {
         shadow_ptr[c_shadow + input_size_s * gq] = 0.0;
      }
   });
}

/// Whether the global q-function runs a pointwise one at every point, see
/// detail::GlobalFromLocalQF.
template <typename qfunc_t, typename = void>
inline constexpr bool runs_local_qfunc_v = false;

template <typename qfunc_t>
inline constexpr bool runs_local_qfunc_v<
qfunc_t, std::void_t<typename qfunc_t::local_qfunc_t>> = true;

/// Fills @a cache for the pointwise @a qfunc, one thread per global point,
/// see LocalQFImpl::forward_seeds_at().
template <typename layout_t, typename qfunc_t, typename arrays_t>
static void forward_seeds(const qfunc_t qfunc, const arrays_t a,
                          const int gnqp, const int num_qp,
                          const int *d_entities,
                          const DeviceTensor<3, real_t> cache)
{
   mfem::forall(gnqp, [=] MFEM_HOST_DEVICE (int gq)
   {
      using params_t =
         typename get_function_signature<qfunc_t>::type::parameter_ts;
      decay_tuple<params_t> args {};
      for_constexpr<layout_t::n_inputs>([&](auto ic)
      {
         get<ic.value>(args) = get<ic.value>(a)(gq);
      });
      qfunc_t qf = qfunc;
      LocalQFImpl::forward_seeds_at<layout_t>(qf, args, cache, gq % num_qp,
                                              d_entities[gq / num_qp]);
   });
}

template<
   int derivative_id,
   typename qfunc_t,
   typename inputs_t,
   typename outputs_t,
   typename entity_t,
   size_t ninputs = tuple_size<inputs_t>::value,
   size_t noutputs = tuple_size<outputs_t>::value>
struct DerivativeSetup
{
   /// Whether the q-function is pointwise, so that one kernel runs all seeds,
   /// see forward_seeds().
   static constexpr bool pointwise = UseEnzyme && runs_local_qfunc_v<qfunc_t>;

   using qfunc_shadow_t = detail::qfunc_shadow_t<qfunc_t>;

   DerivativeSetup(
      IntegratorContext<entity_t> ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs,
      size_t qp_cache_slot) :
      ctx(ctx),
      qfunc(qfunc),
      qfunc_shadow(detail::MakeQFunctionShadowStorage(this->qfunc)),
      inputs(inputs),
      outputs(outputs),
      qp_cache_slot(qp_cache_slot)
   {
      create_fop_to_fd(inputs, ctx.infds, input_to_infd);
      create_fop_to_fd(outputs, ctx.outfds, output_to_outfd);

      check_consistency(inputs, input_to_infd, ctx.infds);
      check_consistency(outputs, output_to_outfd, ctx.outfds);

      create_fieldbases<entity_t>(inputs, input_to_infd, ctx.infds, ctx,
                                  input_bases);
      create_fieldbases<entity_t>(outputs, output_to_outfd, ctx.outfds, ctx,
                                  output_bases);

      create_qlayouts(inputs, ctx.in_qlayouts, input_qlayouts);
      create_qlayouts(outputs, ctx.out_qlayouts, output_qlayouts);

      const int nqp = ctx.ir.GetNPoints();
      num_qp = nqp;
      nentities = ctx.marked_entities.Size();
      gnqp = nqp * nentities;

      xq_offsets.SetSize(ninputs + 1);
      xq_offsets[0] = 0;
      constexpr_for<0, ninputs>([&](auto i)
      {
         xq_offsets[i + 1] = nqp * get<i>(inputs).size_on_qp * nentities;
      });
      xq_offsets.PartialSum();

      shadow_xq_offsets.SetSize(xq_offsets.Size());
      shadow_xq_offsets = xq_offsets;

      yq_offsets.SetSize(noutputs + 1);
      yq_offsets[0] = 0;
      constexpr_for<0, noutputs>([&](auto o)
      {
         yq_offsets[o + 1] = nqp * get<o>(outputs).size_on_qp * nentities;
      });
      yq_offsets.PartialSum();

      total_out_size_on_qp = 0;
      constexpr_for<0, noutputs>([&](auto o)
      {
         total_out_size_on_qp += get<o>(outputs).size_on_qp;
         out_vdim[o] = get<o>(outputs).vdim;
         out_op_dim[o] = get<o>(outputs).size_on_qp / get<o>(outputs).vdim;
      });

      activity_map = detail::make_activity_map<derivative_id>(inputs_t {});

      trial_vdim = 0;
      total_trial_op_dim = 0;
      constexpr_for<0, ninputs>([&](auto i)
      {
         if (!activity_map[i]) { return; }
         const auto inp = get<i>(inputs);
         trial_vdim = inp.vdim;
         total_trial_op_dim += inp.size_on_qp / inp.vdim;
      });

      constexpr_for<0, ninputs>([&](auto i)
      {
         input_size_on_qp_arr[i] = get<i>(inputs).size_on_qp;
      });

      residual_size_on_qp = total_out_size_on_qp * trial_vdim * total_trial_op_dim;
   }

   /// Allocates the quadrature point buffers on the first call, so that the
   /// copies made while registering this object do not duplicate them.
   void InitBuffers()
   {
      if (buffers_ready) { return; }
      InitBlockVector(xq, xq_offsets);
      fill_constant_inputs<inputs_t>(input_bases, xq);

      // The pointwise path seeds and stores the tangents in registers.
      if constexpr (!pointwise)
      {
         InitBlockVector(shadow_xq, shadow_xq_offsets);
         InitBlockVector(yq, yq_offsets);
         InitFromBlocks(primal_output_storage, yq);
      }

      buffers_ready = true;
   }

   void operator()(const std::vector<Vector *> &xe,
                   std::vector<Vector> &qp_caches)
   {
      Vector &qp_cache = qp_caches[qp_cache_slot];
      // The cache is indexed by entity, as the LocalQF kernels that read it
      // expect; only the entities of ctx.marked_entities are set.
      qp_cache.SetSize(residual_size_on_qp * num_qp * ctx.nentities);
      qp_cache.UseDevice(true);
      if (ctx.marked_entities.Size() == 0) { return; }
      InitBuffers();

      interpolate(input_to_infd, input_bases, xe, xq, interpolated_inputs);

      if constexpr (pointwise)
      {
         using layout_t = QpCacheLayout<derivative_id,
               typename qfunc_t::local_qfunc_t, inputs_t, outputs_t>;
         forward_seeds<layout_t>(
            qfunc.qfunc, input_arrays(std::make_index_sequence<ninputs> {}),
            gnqp, num_qp, ctx.marked_entities.Read(),
            DeviceTensor<3, real_t>(qp_cache.Write(), num_qp,
                                    residual_size_on_qp, ctx.nentities));
         return;
      }

      shadow_xq = 0.0;
      shadow_xq.SyncToBlocks();

      const int gnqp_local = gnqp;
      const int num_qp_local = num_qp;
      const int trial_vdim_local = trial_vdim;
      const int total_trial_op_dim_local = total_trial_op_dim;
      const int residual_size_local = residual_size_on_qp;
      const int *d_entities = ctx.marked_entities.Read();

      for (int j = 0; j < trial_vdim; j++)
      {
         int c_offset = 0;
         constexpr_for<0, ninputs>([&](auto s)
         {
            if (!activity_map[s]) { return; }

            const int input_vdim_s  = get<s>(inputs).vdim;
            const int input_size_s  = input_size_on_qp_arr[s];
            const int trial_op_dim_s = input_size_s / input_vdim_s;

            for (int m = 0; m < trial_op_dim_s; m++)
            {
               // Set component (j + input_vdim_s * m) to 1 at all QPs
               const int c_shadow = j + input_vdim_s * m;
               real_t *shadow_ptr = shadow_xq.GetBlock(s.value).ReadWrite();
               seed_shadow_column(gnqp_local, shadow_ptr, c_shadow,
                                  input_size_s);

               if constexpr (detail::qfunc_uses_scratch_v<qfunc_t>)
               {
                  detail::fwddiff<derivative_id, qfunc_t, qfunc_shadow_t,
                         inputs_t, outputs_t>(
                            qfunc, qfunc_shadow, xq, shadow_xq, yq, gnqp,
                            input_qlayouts, output_qlayouts,
                            primal_output_storage,
                            dual_input_storage, dual_output_storage,
                            std::make_index_sequence<ninputs> {},
                            std::make_index_sequence<noutputs> {});
               }
               else
               {
                  detail::fwddiff<derivative_id, qfunc_t, inputs_t, outputs_t>(
                     qfunc, xq, shadow_xq, yq, gnqp,
                     input_qlayouts, output_qlayouts,
                     primal_output_storage,
                     dual_input_storage, dual_output_storage,
                     std::make_index_sequence<ninputs> {},
                     std::make_index_sequence<noutputs> {});
               }

               shadow_ptr = shadow_xq.GetBlock(s.value).ReadWrite();
               real_t *cache_d = qp_cache.Write();

               // Write yq into the cache column
               const int col = c_offset + c_shadow;
               int out_offset = 0;
               constexpr_for<0, noutputs>([&](auto o)
               {
                  const int test_vdim_o   = out_vdim[o];
                  const int test_op_dim_o = out_op_dim[o];
                  const int yq_out_size   = test_vdim_o * test_op_dim_o;
                  const int out_offset_o  = out_offset;
                  const real_t *yq_d      = yq.GetBlock(o.value).Read();

                  store_cache_columns<o.value == 0>(
                     gnqp_local, num_qp_local, trial_vdim_local,
                     total_trial_op_dim_local, residual_size_local,
                     test_vdim_o, test_op_dim_o, yq_out_size, out_offset_o,
                     col, d_entities, yq_d, cache_d, shadow_ptr, c_shadow, input_size_s);
                  out_offset += yq_out_size;
               });
            }
            c_offset += input_size_s;
         });
      }
   }

   /// The point arrays of the inputs of the global q-function, from xq.
   template <std::size_t... Is>
   auto input_arrays(std::index_sequence<Is...>)
   {
      using params_t =
         typename get_function_signature<qfunc_t>::type::parameter_ts;
      return tuple<
             detail::qf_param_decay_t<typename tuple_element<Is, params_t>::type>...>
      {
         detail::make_qf_tensor_array<
         detail::qf_param_decay_t<typename tuple_element<Is, params_t>::type>>(
            xq.GetBlock(Is).Read(), &input_qlayouts[Is], gnqp,
            xq.GetBlock(Is).Size())...
      };
   }

   IntegratorContext<entity_t> ctx;
   qfunc_t qfunc;
   qfunc_shadow_t qfunc_shadow;
   inputs_t inputs;
   /// The inputs interpolated on every call, the others are constant.
   static constexpr auto interpolated_inputs = varying_inputs<inputs_t>();
   outputs_t outputs;
   size_t qp_cache_slot;

   std::array<size_t, ninputs> input_to_infd;
   std::array<size_t, noutputs> output_to_outfd;

   std::array<FieldBasis, ninputs> input_bases;
   std::array<FieldBasis, noutputs> output_bases;

   std::array<std::vector<int>, ninputs>  input_qlayouts;
   std::array<std::vector<int>, noutputs> output_qlayouts;

   int gnqp = 0;
   int num_qp = 0;
   int nentities = 0;

   Array<int> xq_offsets, shadow_xq_offsets, yq_offsets;
   mutable BlockVector xq, shadow_xq, yq;
   mutable std::array<Vector, noutputs> primal_output_storage;
   mutable std::array<Vector, ninputs> dual_input_storage;
   mutable std::array<Vector, noutputs> dual_output_storage;
   bool buffers_ready = false;

   int total_out_size_on_qp = 0;
   int trial_vdim = 0;
   int total_trial_op_dim = 0;
   int residual_size_on_qp = 0;

   std::array<int, noutputs> out_vdim {};
   std::array<int, noutputs> out_op_dim {};
   std::array<int, ninputs>  input_size_on_qp_arr {};
   std::array<bool, ninputs> activity_map {};
};

} // namespace mfem::future::GlobalQFImpl
