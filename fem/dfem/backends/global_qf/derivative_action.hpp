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
#include <utility>

namespace mfem::future::GlobalQFImpl
{

template<
   int derivative_id,
   typename qfunc_t,
   typename inputs_t,
   typename outputs_t,
   typename entity_t,
   size_t ninputs = tuple_size<inputs_t>::value,
   size_t noutputs = tuple_size<outputs_t>::value>
struct DerivativeAction
{

   using qfunc_shadow_t = detail::qfunc_shadow_t<qfunc_t>;

   DerivativeAction(
      IntegratorContext<entity_t> ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs):
      ctx(ctx), qfunc(qfunc),
      qfunc_shadow(detail::MakeQFunctionShadowStorage(this->qfunc)),
      inputs(inputs), outputs(outputs)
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
      input_sparse = get_sparse_entries(input_bases);
      VerifySparseEntries<qfunc_t>(inputs, input_sparse, outputs,
                                   get_sparse_entries(output_bases));
      create_qlayouts(outputs, ctx.out_qlayouts, output_qlayouts);

      const int nqp = ctx.ir.GetNPoints();
      gnqp = nqp * ctx.marked_entities.Size();

      xq_offsets.SetSize(ninputs + 1);
      xq_offsets[0] = 0;
      constexpr_for<0, ninputs>([&](auto i)
      {
         const auto input = get<i>(inputs);
         const auto &s = input_bases[i].sparse;
         const int nentries =
            s ? s->nentries : nqp * ctx.marked_entities.Size();
         xq_offsets[i + 1] = input.size_on_qp * nentries;
      });
      xq_offsets.PartialSum();

      yq_offsets.SetSize(noutputs + 1);
      yq_offsets[0] = 0;
      constexpr_for<0, noutputs>([&](auto i)
      {
         const auto output = get<i>(outputs);
         yq_offsets[i + 1] =
            nqp * output.size_on_qp * ctx.marked_entities.Size();
      });
      yq_offsets.PartialSum();

      // Shadow blocks use the same offsets as xq so tensor_array views
      shadow_xq_offsets.SetSize(xq_offsets.Size());
      shadow_xq_offsets = xq_offsets;

      dof_ordering = ElementDofOrdering::LEXICOGRAPHIC;

      const size_t direction_fd_idx = FindIdx(derivative_id, ctx.infds);
      MFEM_ASSERT(direction_fd_idx != SIZE_MAX,
                  "derivative direction field not found in infds");
      direction_fd = ctx.infds[direction_fd_idx];
   }

   /// Allocates the quadrature point buffers on the first call, so that the
   /// copies made while registering this object do not duplicate them.
   void InitBuffers()
   {
      if (buffers_ready) { return; }
      InitBlockVector(xq, xq_offsets);
      InitBlockVector(yq, yq_offsets);
      InitBlockVector(shadow_xq, shadow_xq_offsets);
      fill_constant_inputs<inputs_t>(input_bases, xq);
      InitFromBlocks(primal_output_storage, yq);
      buffers_ready = true;
   }

   void operator()(
      const std::vector<Vector *> &xe,
      const Vector *de,
      std::vector<Vector *> &ye,
      const std::vector<Vector> & /*qp_caches*/)
   {
      if (ctx.marked_entities.Size() == 0) { return; }
      InitBuffers();

      // E -> Q
      interpolate(input_to_infd, input_bases, xe, xq, interpolated_inputs);

      constexpr auto input_active =
         detail::make_activity_map<derivative_id>(inputs_t{});

      MFEM_ASSERT(de != nullptr, "derivative direction vector is null");
      restriction(direction_fd, direction_rcache, *de, direction_e,
                  dof_ordering);

      constexpr_for<0, ninputs>([&](auto i)
      {
         if (!input_active[i]) { return; }
         input_bases[i].forward(direction_e, shadow_xq.GetBlock(i));
      });

      static_assert(detail::supports_tensor_array_qfunc<qfunc_t,
                    inputs_t,
                    outputs_t>::value,
                    "qfunc signature not supported by default backend Action");

      // Q -> Q
      if constexpr (detail::qfunc_uses_scratch_v<qfunc_t>)
      {
         detail::fwddiff<derivative_id, qfunc_t, qfunc_shadow_t, inputs_t,
                outputs_t>(
                   qfunc,
                   qfunc_shadow,
                   xq,
                   shadow_xq,
                   yq,
                   gnqp,
                   input_qlayouts,
                   output_qlayouts,
                   input_sparse,
                   primal_output_storage,
                   dual_input_storage, dual_output_storage,
                   std::make_index_sequence<ninputs> {},
                   std::make_index_sequence<noutputs> {});
      }
      else
      {
         detail::fwddiff<derivative_id, qfunc_t, inputs_t, outputs_t>(
            qfunc,
            xq,
            shadow_xq,
            yq,
            gnqp,
            input_qlayouts,
            output_qlayouts,
            input_sparse,
            primal_output_storage,
            dual_input_storage, dual_output_storage,
            std::make_index_sequence<ninputs> {},
            std::make_index_sequence<noutputs> {});
      }

      // Q -> E
      integrate(output_to_outfd, output_bases, yq, ye);
   }

   IntegratorContext<entity_t> ctx;
   qfunc_t qfunc;
   qfunc_shadow_t qfunc_shadow;
   inputs_t inputs;
   /// The inputs interpolated on every call, the others are constant.
   static constexpr auto interpolated_inputs = varying_inputs<inputs_t>();
   outputs_t outputs;

   std::array<size_t, ninputs> input_to_infd;
   std::array<size_t, noutputs> output_to_outfd;

   std::array<FieldBasis, ninputs> input_bases;
   std::array<SparseEntries, ninputs> input_sparse;
   std::array<FieldBasis, noutputs> output_bases;

   std::array<std::vector<int>, ninputs> input_qlayouts;
   std::array<std::vector<int>, noutputs> output_qlayouts;

   int gnqp = 0;
   Array<int> xq_offsets, shadow_xq_offsets, yq_offsets;
   mutable BlockVector xq, shadow_xq, yq;
   mutable std::array<Vector, noutputs> primal_output_storage;
   mutable std::array<Vector, ninputs> dual_input_storage;
   mutable std::array<Vector, noutputs> dual_output_storage;
   bool buffers_ready = false;

   FieldDescriptor direction_fd;
   ElementDofOrdering dof_ordering = ElementDofOrdering::LEXICOGRAPHIC;
   mutable Vector direction_e;
   mutable RestrictionCache direction_rcache
   {
      EntityTraits<entity_t>::restriction
   };
};

} // namespace mfem::future::GlobalQFImpl
