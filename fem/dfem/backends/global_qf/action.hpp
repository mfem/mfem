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

#include "../util.hpp"
#include "../../integrator_ctx.hpp"

#include <utility>

namespace mfem::future
{

namespace GlobalQFImpl
{

template<
   typename qfunc_t,
   typename inputs_t,
   typename outputs_t,
   typename entity_t,
   size_t ninputs = tuple_size<inputs_t>::value,
   size_t noutputs = tuple_size<outputs_t>::value>
struct Action
{

   Action(
      IntegratorContext<entity_t> ctx,
      const qfunc_t &qfunc,
      inputs_t inputs,
      outputs_t outputs) :
      ctx(ctx),
      qfunc(qfunc),
      inputs(inputs),
      outputs(outputs)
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
      output_sparse = get_sparse_entries(output_bases);
      VerifySparseEntries<qfunc_t, true>(inputs, input_sparse, outputs,
                                         output_sparse);
      create_qlayouts(outputs, ctx.out_qlayouts, output_qlayouts);

      const int nqp = ctx.ir.GetNPoints();
      gnqp = nqp * ctx.marked_entities.Size();

      // prepare xq and yq BlockVectors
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
         const auto &s = output_bases[i].sparse;
         const int nentries =
            s ? s->nentries : nqp * ctx.marked_entities.Size();
         yq_offsets[i + 1] = output.size_on_qp * nentries;
      });
      yq_offsets.PartialSum();
   }

   /// Allocates the quadrature point buffers on the first call, so that the
   /// copies made while registering this object do not duplicate them.
   void InitBuffers() const
   {
      if (buffers_ready) { return; }
      InitBlockVector(xq, xq_offsets);
      InitBlockVector(yq, yq_offsets);
      fill_constant_inputs<inputs_t>(input_bases, xq);
      buffers_ready = true;
   }

   void operator()(
      const std::vector<Vector *> &xe,
      std::vector<Vector *> &ye) const
   {
      if (ctx.marked_entities.Size() == 0) { return; }
      InitBuffers();

      // E -> Q
      interpolate(input_to_infd, input_bases, xe, xq, interpolated_inputs);

      // Q -> Q
      static_assert(
         detail::supports_tensor_array_qfunc<qfunc_t, inputs_t, outputs_t>::value,
         "qfunc signature not supported by default backend Action");

      detail::call_qfunc(
         qfunc, xq, yq, gnqp, input_qlayouts, output_qlayouts,
         input_sparse, output_sparse, dual_input_storage, dual_output_storage,
         std::make_index_sequence<ninputs> {},
         std::make_index_sequence<noutputs> {});

      // Q -> E
      integrate(output_to_outfd, output_bases, yq, ye);
   }

   IntegratorContext<entity_t> ctx;
   qfunc_t qfunc;
   inputs_t inputs;
   /// The inputs interpolated on every call, the others are constant.
   static constexpr auto interpolated_inputs = varying_inputs<inputs_t>();
   outputs_t outputs;

   std::array<size_t, ninputs> input_to_infd;
   std::array<size_t, noutputs> output_to_outfd;

   std::array<FieldBasis, ninputs> input_bases;
   std::array<SparseEntries, ninputs> input_sparse;
   std::array<FieldBasis, noutputs> output_bases;
   std::array<SparseEntries, noutputs> output_sparse;

   std::array<std::vector<int>, ninputs>  input_qlayouts;
   std::array<std::vector<int>, noutputs> output_qlayouts;

   int gnqp = 0;
   Array<int> xq_offsets, yq_offsets;
   mutable BlockVector xq, yq;
   mutable std::array<Vector, ninputs> dual_input_storage;
   mutable std::array<Vector, noutputs> dual_output_storage;
   mutable bool buffers_ready = false;
};

}
}
