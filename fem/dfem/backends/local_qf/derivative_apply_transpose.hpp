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

#include "kernels.hpp"
#include "util.hpp"

#include <array>

namespace mfem::future::LocalQFImpl
{

/// Contracts cache column @a col of (@a q, @a e) of @a layout with the
/// cotangent of every output component, @a w(o, i, k).
template <const auto &layout, typename cotangent_t>
MFEM_HOST_DEVICE inline MFEM_FORCE_INLINE real_t
contract_cache_column(const DeviceTensor<3, const real_t> &cache, const int q,
                      const int e, const int col, cotangent_t &&w)
{
   real_t sum = 0.0;
   for_constexpr<layout.out_size.size()>([&](auto oc)
   {
      constexpr size_t o = oc.value;
      constexpr int tv = layout.out_vdim[o];
      constexpr int to = layout.out_op_dim[o];
      constexpr int offset_o = layout.out_offset[o];
      constexpr int cols = layout.cols;
      MFEM_UNROLL(tv)
      for (int i = 0; i < tv; i++)
      {
         MFEM_UNROLL(to)
         for (int k = 0; k < to; k++)
         {
            const int row = offset_o + i + tv * k;
            sum += cache(q, row * cols + col, e) * w(oc, i, k);
         }
      }
   });
   return sum;
}

// Cached transposed Jacobian apply: Jᵀ·w from the qp_cache
template<int derivative_id,
         typename qfunc_t,
         typename inputs_t,
         typename outputs_t,
         typename entity_t>
class DerivativeApplyTranspose
{
   static constexpr auto inout_tuple =
   merge_mfem_tuples_as_empty_std_tuple(inputs_t {}, outputs_t{});
   static constexpr auto filtered_inout_tuple = filter_fields(inout_tuple);
   static constexpr size_t nfields =
      count_unique_field_ids(filtered_inout_tuple);

   using qf_signature = typename get_function_signature<qfunc_t>::type;
   using qf_param_ts = typename qf_signature::parameter_ts;
   using args_tuple_t = decay_tuple<qf_param_ts>;

   static constexpr std::size_t n_inputs = tuple_size<inputs_t>::value;
   static constexpr std::size_t n_outputs = tuple_size<outputs_t>::value;
   static_assert(n_inputs + n_outputs == tuple_size<qf_param_ts>::value,
                 "LocalQF: q-function arity must match inputs + outputs");

   // Input tuple slot referencing the derivative field (compile-time)
   static constexpr size_t deriv_input_idx_ct = []() constexpr
   {
      size_t idx = SIZE_MAX;
      for_constexpr<n_inputs>([&](auto ic)
      {
         constexpr size_t i = ic.value;
         using FOP = tuple_element_t<i, inputs_t>;
         if (FOP::GetFieldId() == derivative_id) { idx = i; }
      });
      return idx;
   }();
   static_assert(deriv_input_idx_ct < n_inputs,
                 "DerivativeApplyTranspose: derivative input slot not found");

   static constexpr auto qp_cache_layout =
      MakeStaticQpCacheLayout<derivative_id, qfunc_t, inputs_t, outputs_t>();

   /// Trial register bank: only the dependent input slots are materialized.
   template <typename backend_t, int MQ1, std::size_t... Is>
   static auto trial_bank_type(std::index_sequence<Is...>)
   -> masked_input_args_reg_t<backend_t, qfunc_t, MQ1,
   (qp_cache_layout.in_size[Is] > 0)...>;

   const inputs_t inputs;
   const outputs_t outputs;
   const IntegratorContext<entity_t> ctx;
   const size_t qp_cache_slot; // Jacobian cache from DerivativeSetup
   // inputs/outputs: dtq, idx, B, G, d1d, q1d, vdim
   const FieldMetadata<n_inputs> in_data; // trial / derivative fields
   const FieldMetadata<n_outputs> out_data; // test / cotangent fields
   // other constants
   const int dim, ne, nq, q1d;
   // output cotangent restriction workspace (blocked by element)
   std::array<int, n_outputs> out_elem_dof_size;
   mutable Vector dir_out_e;
   /// One restriction cache per output field, resolved on first use.
   mutable std::array<RestrictionCache, n_outputs> out_rcaches =
      MakeRestrictionCaches<n_outputs>(EntityTraits<entity_t>::restriction);

public:
   //////////////////////////////////////////////////////////////////
   DerivativeApplyTranspose() = delete;

   DerivativeApplyTranspose(IntegratorContext<entity_t> ctx,
                            qfunc_t /*qfunc*/,
                            inputs_t inputs,
                            outputs_t outputs,
                            size_t qp_cache_slot):
      inputs(inputs), outputs(outputs), ctx(ctx), qp_cache_slot(qp_cache_slot),
      in_data(MakeFieldMetadata(ctx, inputs, ctx.infds)),
      out_data(MakeFieldMetadata(ctx, outputs, ctx.outfds)),
      dim(GetEntityDimension<entity_t>(ctx.mesh)), ne(ctx.nentities),
      nq(ctx.ir.GetNPoints()),
      q1d(tensor_1d_size(nq, dim)), out_elem_dof_size{}
   {
      MFEM_ASSERT(nfields <= ctx.unionfds.size(),
                  "LocalQFBackend: the q-function uses more fields than the "
                  "operator has");
      VerifyQpCacheLayout(qp_cache_layout, inputs, outputs);
      VerifySparseEntries<qfunc_t>(inputs, in_data.sparse, outputs,
                                   out_data.sparse);

      // Size the workspace that holds the output cotangent(s) in element
      // layout.
      int total_dir_e_size = 0;
      for_constexpr_host<n_outputs>([&](auto o)
      {
         const int elem_sz = compute_element_dof_sz<entity_t>(
                                ctx.outfds[out_data.idx[o]], ne,
                                ElementDofOrdering::LEXICOGRAPHIC);
         out_elem_dof_size[o] = elem_sz;
         total_dir_e_size += elem_sz;
      });
      dir_out_e.SetSize(total_dir_e_size * ne);
      dir_out_e.UseDevice(true);
      dir_out_e.Read();
   }

   /// Tile size the kernel must be built at: the shared B/G arrays are square
   /// [MQ1][MQ1] but hold a q1d x d1d matrix, so MQ1 must cover both extents.
   int tile_size() const
   { return kernel_tile_size(q1d, in_data.d1ds(), out_data.d1ds()); }

   template<typename Backend>
   void run_kernels(std::vector<Vector *> &ye, const Vector &qp_cache) const
   {
      Backend::Run(dim,
                   tile_size(),
                   ctx,
                   qp_cache,
                   dir_out_e,
                   // inputs (integration target metadata)
                   in_data,
                   // outputs (direction interpolation metadata)
                   out_data,
                   ye,
                   // fallback arguments
                   q1d);
   }

   //////////////////////////////////////////////////////////////////
   void operator()(const std::vector<Vector *> & /*xe*/,
                   const std::vector<Vector *> &direction_l,
                   std::vector<Vector *> &ye,
                   const std::vector<Vector> &qp_caches) const
   {
      const Vector &qp_cache = qp_caches[qp_cache_slot];
      if (ctx.marked_entities.Size() == 0) { return; }

      // Restrict output cotangent from L-vectors into element layout
      // (dir_out_e).
      int e_offset = 0;
      for_constexpr_host<n_outputs>([&](auto o)
      {
         const size_t outfd = out_data.idx[o];
         const auto &fd = ctx.outfds[outfd];
         // Several outputs may share a field (e.g. Value<U> and Gradient<U>).
         const Vector &dir_o_l = *direction_l[outfd];
         const int elem_sz = out_elem_dof_size[o];
         Vector dir_o_e(dir_out_e, e_offset, elem_sz * ne);
         dir_o_e.UseDevice(true);
         restriction(fd, out_rcaches[o], dir_o_l, dir_o_e,
                     ElementDofOrdering::LEXICOGRAPHIC);
         e_offset += elem_sz * ne;
      });

      if (tile_size() <= LocalQFLOBackendMQ1())
      {
         run_kernels<DerivativeApplyTransposeLO>(ye, qp_cache);
      }
      else if (tile_size() <= LocalQFHOBackendMQ1())
      {
         run_kernels<DerivativeApplyTransposeHO>(ye, qp_cache);
      }
      else
      {
         MFEM_ABORT("Unsupported quadrature order for LocalQF backend");
      }
   }

   //////////////////////////////////////////////////////////////////
   template<typename backend_t = LocalQFLOBackend<3>, int T_Q1D = 0>
   static void derivative_apply_transpose_callback(
      const IntegratorContext<entity_t> &ctx,
      const Vector &qp_cache,
      const Vector &dir_e, // restricted, concatenated output cotangents
      // inputs (integration target metadata)
      const FieldMetadata<n_inputs> &in,
      // outputs (direction interpolation metadata)
      const FieldMetadata<n_outputs> &out,
      std::vector<Vector *> &ye,
      // fallback arguments
      const int q1d)
   {
      MFEM_VERIFY(backend_t::DIM == GetEntityDimension<entity_t>(ctx.mesh),
                  "Dimension mismatch");
      if (ctx.marked_entities.Size() == 0) { return; }

      static constexpr int DIM = backend_t::DIM;
      static constexpr auto MQ1 = T_Q1D ? T_Q1D : backend_t::MQ1;
      static constexpr auto MTPB = backend_t::MAX_THREADS_PER_BLOCK();

      const int ne = ctx.nentities;
      const int nq = ctx.ir.GetNPoints();

      // --------------------------------------------------
      // DIRECTION (test cotangent): out_XE_dir, concatenated per output
      // DERIVATIVE TRIAL FIELD: ye_XE (accumulates Jᵀ w)
      // --------------------------------------------------
      const auto out_XE_dir = CotangentViews<DIM, outputs_t>(ctx, dir_e, out);
      constexpr size_t t = deriv_input_idx_ct;
      using trial_fop_t = tuple_element_t<t, inputs_t>;
      const int ye_size = ESize<DIM, trial_fop_t>(in, t, ne);
      Vector &trial_e = *ye[in.idx[t]];
      MFEM_VERIFY(trial_e.Size() == ye_size, "Size mismatch");
      auto ye_XE = ReshapeE<DIM, trial_fop_t>(trial_e.ReadWrite(), in, t, ne);

      constexpr int size_on_qp = qp_cache_layout.SizeOnQP();
      constexpr int si = qp_cache_layout.sparse_input_idx;
      constexpr bool sparse = has_sparse_input_v<qp_cache_layout>;
      // One block per point, or per entry of a sparse derivative field
      int cq = nq, cb = ne;
      if constexpr (sparse) { cq = 1; cb = in.sparse[si].nentries; }
      auto cache_tensor = DeviceTensor<3, const real_t>(
                             qp_cache.Read(), cq, size_on_qp, cb);

      const int *d_entities = ctx.marked_entities.Read();

      dfem::forall<MTPB>(
         [=] MFEM_HOST_DEVICE(const int ek, void *) MFEM_FORCE_INLINE
      {
         const int e = d_entities[ek];

         MFEM_CONTRACT_VAR(cache_tensor);
         MFEM_CONTRACT_VAR(in);
         MFEM_CONTRACT_VAR(ye_XE);
         MFEM_CONTRACT_VAR(nq);
         MFEM_CONTRACT_VAR(sparse);

         // -----------------------------------------------
         // Output cotangent (direction) registers live in oargs; the trial
         // integration data is pushed into iargs, which only holds the dependent
         // input slots.
         // -----------------------------------------------
         output_args_reg_t<backend_t, qfunc_t, inputs_t, outputs_t, MQ1> oargs;
         decltype(trial_bank_type<backend_t, MQ1>(
         std::make_index_sequence<n_inputs> {})) iargs;
         MFEM_SHARED typename backend_t::Shared smem;

         // -----------------------------------------------
         // Interpolate the test cotangent to quadrature points (output slots)
         // -----------------------------------------------
         for_constexpr<n_outputs>([&](auto oc)
         {
            constexpr size_t o = oc.value;
            using FOP = tuple_element_t<o, outputs_t>;
            LoadField<backend_t, qfunc_t, n_inputs + o, FOP>(
               smem, e, q1d, out.dtq[o], out_XE_dir[o], get<o>(oargs));
         });
         MFEM_SYNC_THREAD;

         // -----------------------------------------------
         // Contract the transposed cached Jacobian with the test cotangent at
         // each quadrature point and push the trial result into the dependent
         // input registers.
         // -----------------------------------------------
         MFEM_FOREACH_THREAD_BATCHED(qz, z, nz<DIM>(q1d), backend_t::BATCH)
         {
            MFEM_FOREACH_THREAD_DIRECT(qy, y, ny<DIM>(q1d))
            {
               MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
               {
                  const int q = qx + q1d * (qy + q1d * qz);

                  // The test cotangent at this quadrature point is the same
                  // for every trial column (j, m), so pull each interpolated
                  // output slot out of the register bank once, here, instead
                  // of once per column inside the contraction below. Identity
                  // outputs have no register bank and are read from
                  // out_XE_dir at the point of use.
                  args_tuple_t wvecs {};
                  for_constexpr<n_outputs>([&](auto oc)
                  {
                     constexpr size_t o = oc.value, ao = n_inputs + o;
                     using OFOP = tuple_element_t<o, outputs_t>;
                     if constexpr (is_value_fop_v<OFOP> ||
                                   is_gradient_fop_v<OFOP>)
                     {
                        using OARG =
                           typename qf_param_slot<qfunc_t, ao>::qf_reg_param_t;
                        get<ao>(wvecs) = backend_t::template qp_pull<OARG>(
                           get<o>(oargs), qx, qy, qz);
                     }
                  });
                  // Cotangent of component (i, k) of output o
                  auto w = [&](auto oc, int i, int k) -> real_t
                  {
                     constexpr size_t o = oc.value, ao = n_inputs + o;
                     constexpr int tv = qp_cache_layout.out_vdim[o];
                     if constexpr (is_identity_fop_v<
                                   tuple_element_t<o, outputs_t>>)
                     {
                        return out_XE_dir[o](i + tv * k, qx, qy, qz, e);
                     }
                     else { return qf_value_at(get<ao>(wvecs), i, k); }
                  };

                  for_constexpr<n_inputs>([&](auto sc)
                  {
                     constexpr size_t s = sc.value;
                     if constexpr (qp_cache_layout.in_size[s] > 0 && !sparse)
                     {
                        using SARG =
                           typename qf_param_slot<qfunc_t, s>::qf_reg_param_t;
                        constexpr int ncomp_s = qp_cache_layout.in_size[s];
                        constexpr int c_offset_s = qp_cache_layout.in_offset[s];

                        SARG fhat{};
                        MFEM_UNROLL(ncomp_s)
                        for (int c = 0; c < ncomp_s; c++)
                        {
                           const real_t sum =
                              contract_cache_column<qp_cache_layout>(
                                 cache_tensor, q, e, c_offset_s + c, w);
                           qf_set_flat_value(fhat, c, sum);
                        }
                        if constexpr (is_identity_fop_v<
                                      tuple_element_t<s, inputs_t>>)
                        {
                           // Identity component c is flat component c
                           MFEM_UNROLL(ncomp_s)
                           for (int c = 0; c < ncomp_s; c++)
                           {
                              ye_XE(c, qx, qy, qz, e) += qf_flat_value(fhat, c);
                           }
                        }
                        else
                        {
                           backend_t::template qp_push<SARG>(
                              get<s>(iargs), qx, qy, qz, fhat);
                        }
                     }
                     else if constexpr (qp_cache_layout.in_size[s] > 0 &&
                                        sparse)
                     {
                        constexpr int ncomp_s = qp_cache_layout.in_size[s];
                        // The blocks of the entries of the point
                        const int *offsets = in.sparse[s].offsets;
                        const int p = q + nq * e;
                        for (int j = offsets[p]; j < offsets[p + 1]; j++)
                        {
                           MFEM_UNROLL(ncomp_s)
                           for (int c = 0; c < ncomp_s; c++)
                           {
                              ye_XE(c, 0, 0, 0, j) +=
                                 contract_cache_column<qp_cache_layout>(
                                    cache_tensor, 0, j, c, w);
                           }
                        }
                     }
                  });
               }
            }
         }
         MFEM_SYNC_THREAD;

         // -----------------------------------------------
         // Integrate the trial result into the derivative field dofs. Multiple
         // dependent input slots (e.g. value and gradient of the same field)
         // accumulate into ye_XE via the writers' '+=' semantics.
         // -----------------------------------------------
         for_constexpr<n_inputs>([&](auto sc)
         {
            constexpr size_t s = sc.value;
            using FOP = tuple_element_t<s, inputs_t>;
            // Only trial slots have a register bank to integrate
            if constexpr (qp_cache_layout.in_size[s] > 0)
            {
               WriteField<backend_t, qfunc_t, s, FOP>(
                  smem, e, q1d, in.dtq[s], ye_XE, get<s>(iargs));
            }
         });
      },
      ctx.marked_entities.Size(),
      backend_t::thread_blocks(compute_kernel_thread_1d<inputs_t, outputs_t>(
                                  q1d, in.d1ds(), out.d1ds()),
                               backend_t::BATCH),
      0,
      nullptr);
   }

   using TransposeKernelType =
      decltype(&DerivativeApplyTranspose::
               derivative_apply_transpose_callback<>);
   MFEM_REGISTER_KERNELS_HEADER_ONLY(DerivativeApplyTransposeLO,
                                     TransposeKernelType,
                                     (int, int) );
   MFEM_REGISTER_KERNELS_HEADER_ONLY(DerivativeApplyTransposeHO,
                                     TransposeKernelType,
                                     (int, int) );
};

template<int derivative_id,
         typename qfunc_t,
         typename inputs_t,
         typename outputs_t,
         typename entity_t>
template<int DIM, int Q1D>
inline typename DerivativeApplyTranspose<derivative_id,
       qfunc_t,
       inputs_t,
       outputs_t, entity_t>::TransposeKernelType
       DerivativeApplyTranspose<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>::
       DerivativeApplyTransposeLO::Kernel()
{
   static_assert(DIM >= 1 && DIM <= 3 && Q1D <= 8);
   using transpose_t =
      DerivativeApplyTranspose<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>;
   return transpose_t::template derivative_apply_transpose_callback<
             LocalQFLOBackend<DIM, Q1D>>;
}

template<int derivative_id,
         typename qfunc_t,
         typename inputs_t,
         typename outputs_t,
         typename entity_t>
inline typename DerivativeApplyTranspose<derivative_id,
       qfunc_t,
       inputs_t,
       outputs_t, entity_t>::TransposeKernelType
       DerivativeApplyTranspose<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>::
       DerivativeApplyTransposeLO::Fallback(int dim, int q1d)
{
   using transpose_t =
      DerivativeApplyTranspose<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>;
   using DerivativeApplyTransposeLO =
      typename transpose_t::DerivativeApplyTransposeLO;
   constexpr int QFDIM = deduce_qf_dim<qfunc_t, inputs_t, outputs_t>();
   return DispatchLOKernelByDim<DerivativeApplyTransposeLO, QFDIM>(dim, q1d);
}

template<int derivative_id,
         typename qfunc_t,
         typename inputs_t,
         typename outputs_t,
         typename entity_t>
template<int DIM, int Q1D>
inline typename DerivativeApplyTranspose<derivative_id,
       qfunc_t,
       inputs_t,
       outputs_t, entity_t>::TransposeKernelType
       DerivativeApplyTranspose<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>::
       DerivativeApplyTransposeHO::Kernel()
{
   using transpose_t =
      DerivativeApplyTranspose<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>;
   return transpose_t::
          template derivative_apply_transpose_callback<
             LocalQFHOBackend<DIM, Q1D>, Q1D>;
}

template<int derivative_id,
         typename qfunc_t,
         typename inputs_t,
         typename outputs_t,
         typename entity_t>
inline typename DerivativeApplyTranspose<derivative_id,
       qfunc_t,
       inputs_t,
       outputs_t, entity_t>::TransposeKernelType
       DerivativeApplyTranspose<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>::
       DerivativeApplyTransposeHO::Fallback(int dim, int q1d)
{
   using transpose_t =
      DerivativeApplyTranspose<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>;
   using DerivativeApplyTransposeHO =
      typename transpose_t::DerivativeApplyTransposeHO;
   constexpr int QFDIM = deduce_qf_dim<qfunc_t, inputs_t, outputs_t>();
   return DispatchHOKernelByDim<DerivativeApplyTransposeHO, QFDIM>(dim, q1d);
}

} // namespace mfem::future::LocalQFImpl
