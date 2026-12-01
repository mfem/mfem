// Copyright (c) 2010-2025, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#include "mfem.hpp"
#include "unit_tests.hpp"
#include "fem/mixed_system_plain_npc.hpp"

using namespace mfem;

/** The NO-DEVICE half of the pair. Its twin, over the same helper, is
    "The plain NPC path solves an exact polynomial under a device" in
    tests/unit/miniapps/test_debug_device.cpp, whose binary configures
    Device("debug"). The two differ in the Device and in nothing else, which
    is what makes a disagreement between them attributable.

    See fem/mixed_system_plain_npc.hpp for why the answer is exact and why the
    configuration is meq's. */
TEST_CASE("The plain NPC path solves an exact polynomial",
          "[MixedSystemHybridization][NPC][GPU]")
{
   const int order = GENERATE(1, 2);
   const int n = GENERATE(2, 4);
   // Triangles because that is what meq runs; quadrilaterals because that is
   // what every other Darcy device case in this tree runs.
   const Element::Type geom =
      GENERATE(Element::QUADRILATERAL, Element::TRIANGLE);
   // With mass = 0 the domain term on the potential-mass form is
   // arithmetically inert, and an inert term cannot distinguish a device that
   // evaluates it from one that drops it -- which is the fault this case
   // exists to catch. mass = 3 puts a non-zero source on the same integrator
   // with a load to match, so BOTH halves move err_p off round-off if either
   // is lost. See the header.
   const real_t mass = GENERATE(0.0, 3.0);
   CAPTURE(order, n, geom == Element::TRIANGLE, mass);

   const mixed_system_plain_npc::Result r = mixed_system_plain_npc::Solve(order, n,
                                                                          geom, mass);
   CAPTURE(r.err_u, r.err_p, r.r0_fields, r.r0_trace, r.step, r.datum,
           r.nonfinite, r.trace_size, r.load, r.batched_residual);


   // The route, pinned. This case earns its keep by running what meq runs,
   // and PotNL is what makes that true; see the header. A silent move onto
   // the batched linear residual would leave every assertion below passing
   // while the case stopped testing meq's configuration.
   REQUIRE_FALSE(r.batched_residual);
   // FIRST, because every norm below is meaningless otherwise: Norml2()
   // cannot see a NaN, and an all-NaN vector reports a norm of zero.
   REQUIRE(r.nonfinite == 0);

   // The problem is driven by the datum alone, so a zero datum would make
   // u = p = 0 the answer and every error below would pass on nothing.
   REQUIRE(r.datum > 0.1);

   // There was something to solve. This is the assertion that meq's symptom
   // trips: a Newton that takes zero steps has been told its residual is
   // already converged.
   REQUIRE(r.r0_fields > 1e-3);
   REQUIRE(r.r0_trace > 1e-3);
   REQUIRE(r.step > 1e-3);

   // And the answer, which is arithmetic rather than a second run.

   // The non-zero arm's source is live. Without this the arm could silently
   // degrade to the inert one and every assertion below would still pass.
   // 1e-3 and not something larger: the load is an ELEMENT integral, so it
   // scales with the element measure -- 5.6e-02 at order 2 on 4x4 triangles,
   // and smaller again on any finer mesh. The question it settles is
   // live-or-zero, not how big.
   if (mass != 0.0) { REQUIRE(r.load > 1e-3); }
   else { REQUIRE(r.load == 0.0); }
   REQUIRE(r.err_u < 1e-10);
   REQUIRE(r.err_p < 1e-10);
}

/** @brief The same problem driven through MixedSystemNPCOperator and
    MixedSystemNPCSolver under a NewtonSolver -- the layer meq runs.

    **This exists because the case above could not see a defect that was
    there.** It calls NPCResidual() directly, and meq's M-80 names
    MixedSystemNPCOperator::Mult as the `residual` leg their Newton evaluates. That
    routine writes its answer into three BLOCK ALIASES of y and told neither
    the BlockVector nor y, so under a Device the caller read a stale y. A
    NewtonSolver handed a zero residual reports convergence at iteration zero
    and leaves the fields at the initial iterate -- whose potential block is
    zero under NPC.

    So the two assertions that matter are r0_operator, taken through the
    operator before any solve, and its >= 1. Both are meq's M-79 symptom
    written down as a requirement. */
TEST_CASE("The NPC operator drives a Newton to the exact polynomial",
          "[MixedSystemHybridization][NPC][GPU]")
{
   const int order = GENERATE(1, 2);
   const int n = GENERATE(2, 4);
   const Element::Type geom =
      GENERATE(Element::QUADRILATERAL, Element::TRIANGLE);
   const real_t mass = GENERATE(0.0, 3.0);
   CAPTURE(order, n, geom == Element::TRIANGLE, mass);

   const mixed_system_plain_npc::Result r =
      mixed_system_plain_npc::Solve(order, n, geom, mass, true);
   CAPTURE(r.err_u, r.err_p, r.r0_operator, r.its, r.converged, r.datum,
           r.nonfinite, r.r_dev_valid);

   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.datum > 0.1);

   // meq's symptom, both halves. A residual that reads zero through the
   // operator is what makes the Newton below take no steps at all.
   REQUIRE(r.r0_operator > 1e-3);
   // **`its` is the assertion that catches it, and r0_operator is NOT** --
   // which is worth knowing because the reverse is what you would guess.
   // Measured with the sync gated off: r0_operator stays > 1e-3 and `its`
   // comes back 0. The reason is that the measurement above ends in
   // R.HostRead(), and host-reading the residual IS the missing sync, so a
   // probe that reads it correctly cannot see the fault. Newton's own r is a
   // UseDevice(true) work vector that nothing host-reads, so Newton sees the
   // stale zero and reports convergence at iteration 0. A correct measurement
   // of a quantity can hide the defect in how everyone else obtains it.
   REQUIRE(r.its >= 1);
   REQUIRE(r.converged);

   REQUIRE(r.err_u < 1e-10);
   REQUIRE(r.err_p < 1e-10);
   // **Where the data IS, not what it says.** A check that ends in a host
   // read cannot distinguish flags that were repaired from data that was
   // migrated to the host, because SyncAlias() will bring device-valid blocks
   // down and unprotect them. This samples residency directly instead.
   //
   // What it pins is that the residual leaves the operator device-resident,
   // with no d2h round trip per Newton evaluation -- a property the device
   // offload plan needs and nothing else asserts. Measured: it does NOT
   // separate the one-hop sync from the two-hop one, which stay
   // device-resident alike.
   if (Device::Allows(Backend::DEVICE_MASK)) { REQUIRE(r.r_dev_valid); }
}

/** The nonlinear two-arm agreement of fem/mixed_system_plain_npc.hpp, with no
    Device: the operator and the legs are the same arithmetic here, so this
    is the control that the comparison can pass. Its [DebugDevice] twin is
    the one that can fail. */
TEST_CASE("The NPC operator and the NPC legs take the same Newton steps",
          "[MixedSystemForm][NonlinearMixedSystem][NPC]")
{
   const int order = GENERATE(1, 2);
   const Element::Type geom =
      GENERATE(Element::QUADRILATERAL, Element::TRIANGLE);
   CAPTURE(order, geom == Element::TRIANGLE);

   const mixed_system_plain_npc::NewtonAgreement r =
      mixed_system_plain_npc::NonlinearNewton(order, 4, geom);
   CAPTURE(r.its_operator, r.its_legs, r.first_step_operator,
           r.first_step_legs, r.diff, r.scale);

   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.converged_legs);
   REQUIRE(r.converged_operator);
   // Nonlinear for real: more than the one step an affine problem takes.
   REQUIRE(r.its_legs >= 3);
   REQUIRE(r.its_operator == r.its_legs);
   REQUIRE(r.first_step_operator ==
           MFEM_Approx(r.first_step_legs, 1e-10, 1e-10));
   REQUIRE(r.diff <= 1e-10 * r.scale);
}


/** The caller-integrand gradient re-entered Newton-style, with no Device:
    the control for its [DebugDevice] twin, which is the case that faulted
    before ResidualRowsBatched() carried its view flags back. */
TEST_CASE("The caller-integrand NPC gradient re-entered after a residual",
          "[MixedSystemHybridization][NPC][Batched][GPU]")
{
   const int order = GENERATE(1, 2);
   const bool batched_factor = GENERATE(false, true);
   const int calls = GENERATE(1, 3);
   CAPTURE(order, batched_factor, calls);
   const mixed_system_plain_npc::CallerGradientOutcome r =
      mixed_system_plain_npc::CallerGradient(order, batched_factor, calls);
   CAPTURE(r.worst, r.scale);
   REQUIRE(r.took_route);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.scale > 0.0);
   REQUIRE(r.worst < 1e-10 * r.scale);
}

/** meq's whole route, several Newton-shaped steps: with no Device, the control
    for its [DebugDevice] twin -- on a host build the copies are one and this
    can only fail on arithmetic, which makes it the arbiter when the twin fails
    -- and, tagged [GPU], the same check on real device memory in
    gpu_unit_tests, which is where the defect class it guards lives. */
TEST_CASE("The caller-integrand NPC route solves what the element loop solves",
          "[MixedSystemHybridization][NPC][Batched][GPU]")
{
   const int order = GENERATE(1, 2);
   CAPTURE(order);
   const mixed_system_plain_npc::CallerRouteOutcome r =
      mixed_system_plain_npc::CallerRoute(order, 3, 4);
   CAPTURE(r.worst_r, r.scale_r, r.worst_y, r.scale_y);
   REQUIRE(r.took_residual);
   REQUIRE(r.took_gradient);
   REQUIRE(r.took_traversal);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.scale_r > 0.0);
   REQUIRE(r.scale_y > 0.0);
   REQUIRE(r.worst_r < 1e-10 * r.scale_r);
   REQUIRE(r.worst_y < 1e-10 * r.scale_y);
}

/** meq's cut elements: the caller's integrand returns zero on a mixed list of
    elements, and their contributions -- integrated by the caller on rules of
    its own -- come in as NPCResidual()'s @a rows and NPCGradient()'s
    @a blocks. Against the element loop over the whole law: the batched
    route (arm 0), the element loop with the integrator leaving the listed
    elements out (arm 1), and the batched route through the overloads that
    also take a stabilization callable (arm 2). The list holds neighbours,
    so a term misplaced by one element cannot hide. Without the term the
    answers must move, or the comparison would pass on a term never added. */
TEST_CASE("The caller's element-local term reproduces the element loop",
          "[MixedSystemHybridization][NPC][Batched][GPU]")
{
   const int order = GENERATE(1, 2);
   const int arm = GENERATE(0, 1, 2);
   CAPTURE(order, arm);
   const mixed_system_plain_npc::CallerTermOutcome t =
      mixed_system_plain_npc::CallerElementTerm(order, arm);
   CAPTURE(t.worst_r, t.scale_r, t.worst_g, t.scale_g, t.without_r,
           t.without_g);
   REQUIRE(t.batched == (arm != 1));
   REQUIRE(t.nonfinite == 0);
   REQUIRE(t.scale_r > 0.0);
   REQUIRE(t.scale_g > 0.0);
   CHECK(t.worst_r < 1e-10 * t.scale_r);
   CHECK(t.worst_g < 1e-10 * t.scale_g);
   CHECK(t.without_r > 1e-4 * t.scale_r);
   CHECK(t.without_g > 1e-4 * t.scale_g);
}

/** AddNextGradientCorrection(), asked for by meq for the border fold of their
    bordered Newton. Their fold was a row added inside their integrator's
    AssembleElementGrad(), so the arbiter is exactly that integrator. The
    queued correction must solve what it solves on the element loop and on
    the caller-integrand batched route, through the whole of
    MixedSystemNPCSolver::ArrayMult(). Then the step with nothing queued must
    solve what a hybridization that never queued anything solves: to the
    bit on the element loop, because nothing in that step differs. */
TEST_CASE("A queued gradient correction solves what the integrator's own fold "
          "solves", "[MixedSystemHybridization][NPC][Batched][GPU]")
{
   const int order = GENERATE(1, 2);
   const bool batched_factor = GENERATE(false, true);
   CAPTURE(order, batched_factor);
   const mixed_system_plain_npc::CorrectedGradientOutcome r =
      mixed_system_plain_npc::CorrectedGradient(order, batched_factor, 3, 3);
   CAPTURE(r.worst_loop, r.worst_bat, r.scale, r.moved, r.last_loop,
           r.last_bat, r.last_scale);
   REQUIRE(r.took_gradient);
   if (batched_factor) { REQUIRE(r.took_traversal); }
   REQUIRE(r.left_queued == 0);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.scale > 0.0);
   REQUIRE(r.worst_loop < 1e-10 * r.scale);
   REQUIRE(r.worst_bat < 1e-10 * r.scale);
   // The discriminator: without the correction the answer is far away, so
   // a correction that never reached the factors cannot pass the two above.
   REQUIRE(r.moved > 1e-4 * r.scale);
   REQUIRE(r.last_scale > 0.0);
   REQUIRE(r.last_loop == 0.0);
   REQUIRE(r.last_bat < 1e-10 * r.last_scale);
}

/** @brief meq's request (2)+(3): a STATE-DEPENDENT HDG stabilization on the
    caller-integrand NPC route, supplied by the caller as a device callable
    through the face seam (HDGFaceStabilizationEval()), against the element
    loop evaluating the same stabilization's Eval() and EvalGrad() on the
    host. See mixed_system_plain_npc::TauSeam() for what is compared; both meq's
    max() and a smooth law whose trace derivative is not zero, and the seam
    arm on the batched factorisation as well, which is meq's route. The
    debug-device twin is in test_debug_device.cpp. */
TEST_CASE("The caller's face stabilization reproduces the element loop",
          "[MixedSystemHybridization][NPC][Batched][GPU]")
{
   const int order = GENERATE(1, 2);
   const Element::Type etype = GENERATE(Element::QUADRILATERAL,
                                        Element::TRIANGLE);
   const int kind = GENERATE(0, 1);
   const bool batched_factor = GENERATE(false, true);
   CAPTURE(order, etype, kind, batched_factor);
   const mixed_system_plain_npc::TauSeamOutcome r =
      mixed_system_plain_npc::TauSeam(order, etype, kind, batched_factor);
   CAPTURE(r.took_res, r.took_grad, r.took_face, r.np, r.n_active, r.nq,
           r.evals, r.binds, r.worst_r, r.scale_r, r.worst_S, r.scale_S,
           r.worst_blk, r.scale_blk, r.worst_red, r.scale_red, r.its_ref,
           r.its_seam, r.worst_step, r.worst_X, r.scale_X);
   // The seam was the route, every point of every pair is on it (the
   // boundary integrator carries no marker), and nothing came back NaN.
   REQUIRE(r.took_face);
   REQUIRE(r.took_res);
   REQUIRE(r.took_grad);
   REQUIRE(r.np > 0);
   REQUIRE(r.n_active == r.np);
   REQUIRE(r.nq > 0);
   REQUIRE(r.nonfinite == 0);
   if (kind == 0)
   {
      // meq's max() binds on some points and not all, so the comparison is
      // not of a constant tau in disguise.
      REQUIRE(r.binds > 0);
      REQUIRE(r.binds < r.evals);
   }
   REQUIRE(r.scale_r > 1e-3);
   REQUIRE(r.scale_blk > 1e-3);
   REQUIRE(r.worst_r <= 1e-11 * r.scale_r);
   REQUIRE(r.worst_blk <= 1e-12 * r.scale_blk);
   REQUIRE(r.worst_S <= 1e-10 * std::max(r.scale_S, real_t(1.0)));
   REQUIRE(r.worst_red <= 1e-10 * std::max(r.scale_red, real_t(1.0)));
   // meq's acceptance: equal Newton counts and equal printed digits.
   REQUIRE(r.conv_ref);
   REQUIRE(r.conv_seam);
   REQUIRE(r.its_seam == r.its_ref);
   REQUIRE(r.worst_step <= 1e-9);
   REQUIRE(r.worst_X <= 1e-11 * std::max(r.scale_X, real_t(1.0)));
}

/** @brief The face stabilization seam's point tables taken on the device
    (HDGFaceStabTablesDevice()) against the host loop of
    BuildFaceStabTables(), through the same coefficient values in a form each
    route takes: see mixed_system_plain_npc::TauTables(). With a constant the two
    are the same arithmetic in the same order, so on the host they agree to
    the bit; the coordinate field differs from `x(0)` at the ulp by
    construction. */
TEST_CASE("The face stabilization seam tabulates its points on the device",
          "[MixedSystemHybridization][NPC][Batched]")
{
   const int order = GENERATE(1, 2);
   const Element::Type etype = GENERATE(Element::QUADRILATERAL,
                                        Element::TRIANGLE);
   const int kind = GENERATE(0, 1);
   const bool batched_factor = GENERATE(false, true);
   CAPTURE(order, etype, kind, batched_factor);
   const mixed_system_plain_npc::TauTablesOutcome r =
      mixed_system_plain_npc::TauTables(order, etype, kind, batched_factor);
   CAPTURE(r.np, r.worst_P, r.scale_P, r.worst_r, r.scale_r, r.worst_S,
           r.scale_S);
   // Each arm took the route it was built for.
   REQUIRE(r.dev_a);
   REQUIRE_FALSE(r.dev_b);
   REQUIRE(r.took_a);
   REQUIRE(r.took_b);
   REQUIRE(r.np > 0);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.scale_P > 0.5);
   REQUIRE(r.scale_r > 1e-3);
   REQUIRE(r.scale_S > 1e-3);
   if (kind == 0)
   {
      REQUIRE(r.worst_P == 0.0);
      REQUIRE(r.worst_r == 0.0);
      REQUIRE(r.worst_S == 0.0);
   }
   else
   {
      REQUIRE(r.worst_P <= 1e-14 * r.scale_P);
      REQUIRE(r.worst_r <= 1e-12 * r.scale_r);
      REQUIRE(r.worst_S <= 1e-12 * r.scale_S);
   }
}

/** @brief A stabilization that does not say EvaluatedByCaller() keeps the
    element loop even when a callable is passed: the seam is the caller's
    promise and the library takes it only when the stabilization makes it.
    The answer is the same either way, which is the point of the fallback. */
TEST_CASE("The face stabilization seam is refused without the promise",
          "[MixedSystemHybridization][NPC][Batched]")
{
   const mixed_system_plain_npc::TauSeamOutcome r =
      mixed_system_plain_npc::TauSeam(1, Element::QUADRILATERAL, 0, false, false);
   CAPTURE(r.worst_r, r.scale_r, r.its_ref, r.its_seam);
   REQUIRE_FALSE(r.took_face);
   REQUIRE_FALSE(r.took_res);
   REQUIRE_FALSE(r.took_grad);
   REQUIRE(r.np == 0);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.conv_seam);
   REQUIRE(r.its_seam == r.its_ref);
   REQUIRE(r.worst_r == 0.0);
   REQUIRE(r.worst_X == 0.0);
}

/** @brief meq's request (5): the face stabilization's column with the
    caller's weights in the stabilization's place, against the residual it
    differentiates -- exactly, since the stabilization here is linear in the
    parameter. See mixed_system_plain_npc::TauColumn(). */
TEST_CASE("The face stabilization column is the residual's derivative",
          "[MixedSystemHybridization][NPC][Batched][GPU]")
{
   const int order = GENERATE(1, 2);
   const Element::Type etype = GENERATE(Element::QUADRILATERAL,
                                        Element::TRIANGLE);
   CAPTURE(order, etype);
   const mixed_system_plain_npc::TauColumnOutcome r =
      mixed_system_plain_npc::TauColumn(order, etype);
   CAPTURE(r.worst, r.scale);
   REQUIRE(r.took);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.scale > 1e-3);
   REQUIRE(r.worst <= 1e-11 * r.scale);
}

/** @brief A stabilization with one scalar per element that depends on the
    element's whole potential (meq's per-element tau): its value through the
    plain callable, against the element loop, and its rank-one share of the
    Jacobian through NPCGradient(..., tau, dtau, tau_grad), checked by the
    Newton step it gives -- the residual's central difference along that step
    is -r -- with the step from the overload without the share as the control.
    See mixed_system_plain_npc::ElemTau(). */
TEST_CASE("A per-element stabilization's gradient gives the Newton step",
          "[MixedSystemHybridization][NPC][Batched][GPU]")
{
   const int order = GENERATE(1, 2);
   const Element::Type etype = GENERATE(Element::QUADRILATERAL,
                                        Element::TRIANGLE);
   const bool batched_factor = GENERATE(false, true);
   CAPTURE(order, etype, batched_factor);
   const mixed_system_plain_npc::ElemTauOutcome r =
      mixed_system_plain_npc::ElemTau(order, etype, batched_factor);
   CAPTURE(r.took_res, r.took_grad, r.took_face, r.worst_r, r.scale_r,
           r.solve_res, r.err_with, r.err_without, r.worst_list, r.scale_g);
   REQUIRE(r.took_face);
   REQUIRE(r.took_res);
   REQUIRE(r.took_grad);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.scale_g > 0.1);
   REQUIRE(r.scale_r > 1e-3);
   REQUIRE(r.worst_r <= 1e-11 * r.scale_r);
   // The direct solve was a solve (UMFPack reports nothing on a singular S).
   REQUIRE(r.solve_res <= 1e-10);
   REQUIRE(r.err_with <= 1e-7);
   REQUIRE(r.err_without >= 0.1);
   REQUIRE(r.worst_list == 0.0);
}

/** @brief MixedSystemForm::ReconstructTangent() with a state-dependent
    stabilization, against meq's own instrument: the central difference of
    Reconstruct(), tau frozen at each perturbed state, along two directions
    taken in one call (one through (u, p, trace) and a parameter, one through
    the parameter alone), on all four outputs. The frozen-tau map -- the
    same call with dtau zero -- must miss. On the batched route tau depends
    on the trace as well; the per-element route takes dtau as a host
    stabilization and cannot read the trace, so there it does not. With dtau
    zero the per-element tangent is Reconstruct() of the direction to the
    bit; on the batched route its total flux is the device pass and
    Reconstruct()'s the host loop, so to round-off. See
    mixed_system_plain_npc::Tangent(). */
TEST_CASE("The reconstruction's tangent meets its central difference",
          "[MixedSystemForm][MixedSystemHybridization][Batched][GPU]")
{
   const int order = GENERATE(1, 2);
   const Element::Type etype = GENERATE(Element::QUADRILATERAL,
                                        Element::TRIANGLE);
   const bool batched = GENERATE(false, true);
   const bool refine = GENERATE(false, true);
   // Trace dependence on the batched route only; see above.
   const real_t c2 = GENERATE(0.0, 0.3);
   if (!batched && c2 != 0.0) { return; }
   CAPTURE(order, etype, batched, refine, c2);
   const mixed_system_plain_npc::TangentOutcome r =
      mixed_system_plain_npc::Tangent(order, etype, batched, c2, refine);
   CAPTURE(r.took, r.err_state, r.scale_state, r.zero_worst, r.zero_scale);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.took == batched);
   REQUIRE(r.err_fd.size() == 2);
   for (size_t i = 0; i < r.err_fd.size(); i++)
   {
      CAPTURE(i, r.err_fd[i], r.spread[i], r.err_ctrl[i]);
      // To the ladder's spread, and the frozen-tau map misses by O(1).
      REQUIRE(r.err_fd[i] <= 1e-8);
      REQUIRE(r.err_fd[i] <= r.spread[i]);
      REQUIRE(r.err_ctrl[i] >= 0.1);
   }
   REQUIRE(r.scale_state > 1e-3);
   REQUIRE(r.err_state <= 1e-11 * r.scale_state);
   if (c2 == 0.0)
   {
      REQUIRE(r.zero_scale > 1e-3);
      if (batched) { REQUIRE(r.zero_worst <= 1e-11 * r.zero_scale); }
      else { REQUIRE(r.zero_worst == 0.0); }
   }
}

/** @brief meq's request (4): the batched reconstruction with the
    state-dependent stabilization frozen AS DATA by
    MixedSystemHybridization::FreezeFaceStabilization(), against the per-element
    reconstruction with the stabilization frozen the way meq does it today --
    on the host, through IsConstant() and a GridFunction. See
    mixed_system_plain_npc::TauRecon(). */
TEST_CASE("The batched reconstruction takes a stabilization frozen as data",
          "[MixedSystemForm][MixedSystemHybridization][Batched][GPU]")
{
   const int order = GENERATE(1, 2);
   const Element::Type etype = GENERATE(Element::QUADRILATERAL,
                                        Element::TRIANGLE);
   CAPTURE(order, etype);
   const mixed_system_plain_npc::TauReconOutcome r =
      mixed_system_plain_npc::TauRecon(order, etype);
   CAPTURE(r.froze, r.took, r.ref_took, r.binds, r.evals, r.worst, r.scale);
   REQUIRE(r.froze);
   REQUIRE(r.took);
   REQUIRE_FALSE(r.ref_took);
   REQUIRE(r.nonfinite == 0);
   // The frozen tau binds on some points and not all, so the table is not
   // a constant in disguise.
   REQUIRE(r.binds > 0);
   REQUIRE(r.binds < r.evals);
   REQUIRE(r.scale > 1e-3);
   REQUIRE(r.worst <= 1e-10 * r.scale);
}

/** meq's request (2): LocalOpType::FullNL with the flux law supplied by the
    caller as a device callable, NPCFluxLawResidual() and NPCFluxLawGradient(),
    against the element loop asking the same law of the integrator. The law
    is anisotropic, not symmetric, and depends on x, p and |u|; the residual
    and what MixedSystemNPCSolver solves with the gradient are compared at three
    Newton-shaped states on the same hybridizations. With and without a
    linear flux mass beside the law; on both local factorisations. */
TEST_CASE("The caller's flux law solves what the element loop solves",
          "[MixedSystemHybridization][NPC][Batched][GPU]")
{
   const int order = GENERATE(1, 2);
   const bool tri = GENERATE(false, true);
   const bool lin_mass = GENERATE(false, true);
   const bool factor_batched = GENERATE(false, true);
   CAPTURE(order, tri, lin_mass, factor_batched);
   const mixed_system_plain_npc::CallerRouteOutcome r =
      mixed_system_plain_npc::FluxLawRoute(order, 3, 4, tri, lin_mass,
                                           factor_batched);
   CAPTURE(r.worst_r, r.scale_r, r.worst_y, r.scale_y);
   REQUIRE(r.took_residual);
   REQUIRE(r.took_gradient);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.scale_r > 0.0);
   REQUIRE(r.scale_y > 0.0);
   REQUIRE(r.worst_r < 1e-10 * r.scale_r);
   REQUIRE(r.worst_y < 1e-10 * r.scale_y);
}

/** The controls for the case above: a callable that differs from the host
    law must move the answer, the residual through F and the solve through
    dF/du -- or the comparison would pass on a route that fell back to the
    element loop, which asks the same law of the integrator. */
TEST_CASE("The caller's flux law reaches the residual and the Jacobian",
          "[MixedSystemHybridization][NPC][Batched][GPU]")
{
   const bool tri = GENERATE(false, true);
   CAPTURE(tri);
   const mixed_system_plain_npc::CallerRouteOutcome a =
      mixed_system_plain_npc::FluxLawRoute(1, 2, 2, tri, false, true, 1);
   const mixed_system_plain_npc::CallerRouteOutcome b =
      mixed_system_plain_npc::FluxLawRoute(1, 2, 2, tri, false, true, 2);
   CAPTURE(a.worst_r, a.scale_r, b.worst_r, b.worst_y, b.scale_y);
   REQUIRE(a.took_residual);
   REQUIRE(b.took_gradient);
   REQUIRE(a.worst_r > 1e-3 * a.scale_r);
   // dF/du alone: the residual is the law's, the solve is not.
   REQUIRE(b.worst_r < 1e-10 * b.scale_r);
   REQUIRE(b.worst_y > 1e-3 * b.scale_y);
}

TEST_CASE("NPCRequested() and NPCEnabled() tell the request from the form",
          "[MixedSystemHybridization][NPC]")
{
   // NPCEnabled() is the request OR the form's nonlinearity. A caller asking
   // "did my EnableNPC() take" needs the request alone.
   Mesh mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL);
   const int dim = mesh.Dimension();
   const int order = 1;

   L2_FECollection q_coll(order, dim);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_q(&mesh, &q_coll, dim);
   FiniteElementSpace fes_p(&mesh, &p_coll);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   ConstantCoefficient one(1.0);
   Array<int> ess;

   const bool nonlinear = GENERATE(false, true);
   const bool request = GENERATE(false, true);

   MixedSystemForm mixed_system(&fes_q, &fes_p);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   if (nonlinear)
   {
      mixed_system.GetPotentialMassNonlinearForm()->AddInteriorFaceIntegrator(
         new HDGDiffusionIntegrator(one, 0.5));
   }
   else
   {
      mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
         new HDGDiffusionIntegrator(one, 0.5));
   }
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   if (request) { dh->EnableNPC(); }

   const MixedSystemHybridization &cdh = *dh; // the predicates are const
   REQUIRE(cdh.IsNonlinear() == nonlinear);
   REQUIRE(cdh.NPCRequested() == request);
   REQUIRE(cdh.NPCEnabled() == (request || nonlinear));
}
