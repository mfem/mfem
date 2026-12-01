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
//
//               ------------------------------------------------
//               HDG device harness: what runs where, stage by stage
//               ------------------------------------------------
//
// Compile: only in an MFEM_USE_CUDA build. See miniapps/hdg/makefile -- the
// target drops out of SEQ_MINIAPPS otherwise, rather than building a binary
// that would report the same numbers as convdiff.
//
// Sample runs:
//    hdgdevice -d cuda -n 64 -o 2
//    hdgdevice -d cuda -n 96 -o 2 -cudss
//    hdgdevice -d cpu  -n 64 -o 2            (the control)
//
// WHAT THIS IS FOR, and it is not a speed claim.
//
// doc/HDG-DEVICE-OFFLOAD.md's target is a full-device path with no transfer
// back to the host until the outer driver writes output, and its gate is that
// no step of it can be landed alone and show a gain -- a device kernel whose
// neighbours are on the host pays more in transfer than it saves. Every
// device-shaped setting in MixedSystemHybridization is therefore off by default,
// and the honest question a caller can ask today is not "how much faster" but
// "which stages have somewhere to run, and where does the data still have to
// come back". That question was previously answerable only by a scratch probe
// and a reading of the source, which is how AssemblyMode::Batched managed to
// be unreachable for every caller in the tree for three commits without
// anyone noticing.
//
// So this prints a LEDGER: per stage, whether the device path was actually
// taken -- asked of the library, never inferred from a timing -- and what the
// stage cost. It also solves the problem twice, once with every device
// setting on and once with none, and compares the answers, because a stage
// that silently fell back and a stage that ran are indistinguishable from the
// wall clock alone.
//
// The problem is a hybridized convection-diffusion system with NPC enabled: a
// diffusion and an upwinded convection term on the potential mass constraint,
// which is a SumIntegrator of two and is what the batched face kernel covers.
// NPC is not incidental -- the kernel writes H into H_data, which only the NPC
// route reads.

#include "mfem.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>

#ifndef MFEM_USE_CUDA
#error This miniapp exists to exercise the device path and needs MFEM_USE_CUDA.
#endif

using namespace std;
using namespace mfem;

namespace
{

/// One stage of the hybridized solve, and what is known about it.
struct Stage
{
   const char *name;
   const char *device;   ///< "device", "host", or why not
   real_t secs;
};

void PrintLedger(const Array<Stage*> &stages, real_t total)
{
   cout << "\n"
        << "  stage                           where                        "
        "time (s)\n"
        << "  ---------------------------------------------------------"
        "-------------------\n";
   for (Stage *s : stages)
   {
      cout << "  " << left << setw(32) << s->name
           << setw(29) << s->device
           << right << fixed << setprecision(4) << s->secs << "\n";
   }
   cout << "  ---------------------------------------------------------"
        "-------------------\n"
        << "  " << left << setw(61) << "total" << right << fixed
        << setprecision(4) << total << "\n\n";
}

} // namespace

int main(int argc, char *argv[])
{
   const char *device_config = "cuda";
   int order = 2, n = 64;
   bool use_cudss = false;
   bool baseline = true;
   bool convection = true;
   OptionsParser args(argc, argv);
   args.AddOption(&device_config, "-d", "--device",
                  "Device configuration string, see Device::Configure(). "
                  "Pass 'cpu' for the control: every setting below is then a "
                  "different route to the same host loops.");
   args.AddOption(&order, "-o", "--order", "Finite element order.");
   args.AddOption(&n, "-n", "--ncells", "Cells per side of the unit square.");
   args.AddOption(&use_cudss, "-cudss", "--cudss", "-no-cudss", "--no-cudss",
                  "Solve the trace system with cuDSS, which is a DIRECT solve "
                  "that stays on the device -- the one thing that keeps the "
                  "end of the chain off the host. Needs MFEM_USE_CUDSS; "
                  "without it the trace solve falls back to UMFPACK and the "
                  "ledger says so.");
   args.AddOption(&convection, "-conv", "--convection", "-noconv",
                  "--no-convection",
                  "Put the upwinded convection term on the potential "
                  "constraint (the default), or leave the pure diffusion one "
                  "meq's problem has. The reconstruction's one-sided face "
                  "kernel takes diffusion only, so with convection the two "
                  "reconstruction lines report the host.");
   args.AddOption(&baseline, "-cmp", "--compare", "-no-cmp", "--no-compare",
                  "Also solve with every device setting off and compare, "
                  "which is what separates a stage that ran from a stage that "
                  "silently fell back.");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(cout); return 1; }
   args.PrintOptions(cout);

   Device device(device_config);
   device.Print();

   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL);
   const int dim = mesh.Dimension();

   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);

   Vector sol_ref, post_ref;
   real_t tr_norm_ref = 0.;

   // Two passes: the device settings, then the control. The second is skipped
   // with -no-cmp.
   for (int pass = 0; pass < (baseline ? 2 : 1); pass++)
   {
      const bool on = (pass == 0);
      FiniteElementSpace Vh(&mesh, &u_coll, dim);
      FiniteElementSpace Wh(&mesh, &p_coll);
      FiniteElementSpace Mh(&mesh, &t_coll);

      MixedSystemForm mixed_system(&Vh, &Wh);
      ConstantCoefficient one(1.0);
      VectorFunctionCoefficient vel(dim, [](const Vector &X, Vector &v)
      {
         v(0) = 1.0 + 0.5 * std::sin(M_PI * X(1));
         v(1) = -0.7 + 0.3 * std::cos(M_PI * X(0));
      });
      FunctionCoefficient src([](const Vector &X)
      {
         return std::sin(M_PI * X(0)) * std::sin(M_PI * X(1));
      });

      mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                             src));
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));
      mixed_system.GetFluxDivForm()->AddDomainIntegrator(
         new VectorDivergenceIntegrator());
      mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
         new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

      BilinearForm *M_p = mixed_system.GetPotentialMassForm();
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
      if (convection)
      {
         M_p->AddInteriorFaceIntegrator(
            new HDGConvectionUpwindedIntegrator(vel, 1.0, 0.5));
      }
      M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

      Array<int> ess_flux;
      // The flux constraint C is assembled inside EnableHybridization(), by
      // Init(), before this code holds the hybridization -- so the only way
      // to have it batched is the process-wide default, set first.
      MixedSystemHybridization::SetDefaultAssemblyMode(
         on ? MixedSystemHybridization::AssemblyMode::Batched
         : MixedSystemHybridization::AssemblyMode::Serial);
      StopWatch sw_c;
      sw_c.Start();
      mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                       ess_flux);
      sw_c.Stop();

      MixedSystemHybridization *dh = mixed_system.GetHybridization();
      Stage s_c{"flux constraint C (in Enable)",
                dh->CanBatchConstraintAssembly() ? "device kernel"
                : "host per-face", sw_c.RealTime()};
      if (on)
      {
         dh->SetAssemblyMode(MixedSystemHybridization::AssemblyMode::Batched);
         dh->SetLocalFactorMode(
            MixedSystemHybridization::LocalFactorMode::Batched);
         dh->SetTraceAssemblyMode(
            MixedSystemHybridization::TraceAssemblyMode::Batched);
      }
      dh->EnableNPC();
      Array<int> ess_bdr(mesh.bdr_attributes.Max());
      ess_bdr = 1;
      dh->SetEssentialBC(ess_bdr);

      StopWatch sw, total;
      total.Start();

      sw.Start();
      mixed_system.Assemble();
      mixed_system.Finalize();
      sw.Stop();
      // EVERY line is queried. This one used to read a literal "host" and went
      // on reading it after the element kernels landed -- the exact staleness
      // this harness exists to prevent, in the harness itself.
      const MixedSystemForm *cmixed_system = &mixed_system;
      auto *fm = const_cast<BilinearForm*>(cmixed_system->GetFluxMassForm());
      auto *pm = const_cast<BilinearForm*>(cmixed_system->GetPotentialMassForm());
      auto *bb = const_cast<MixedBilinearForm*>(cmixed_system->GetFluxDivForm());
      const bool el_dev = dh->CanBatchFluxMass(fm) && dh->CanBatchDiv(bb);
      Stage s_asm{"assembly, total", "mixed", sw.RealTime()};
      Stage s_mass{"  flux mass + divergence",
                   el_dev ? "device kernel" : "host per-element", 0.};
      Stage s_pmass{"  potential mass",
                    dh->CanBatchPotMass(pm) ? "device kernel"
                    : "host (or no domain term)", 0.};
      Stage s_face{"  face constraint, interior",
                   dh->CanBatchPotFaceAssembly() ? "device kernel"
                   : "host per-face", 0.};
      Stage s_bface{"  face constraint, boundary",
                    dh->CanBatchPotBdrFaceAssembly() ? "device kernel"
                    : "host per-face", 0.};
      // Three states here, not two, and the middle one is why this line was
      // wrong twice over: it read a LITERAL "host per-face" after
      // AssembleFluxMassBdrMatricesBatched() landed, and this problem has no
      // flux mass boundary face integrator at all, so "host per-face" named a
      // loop that never runs. What that pass batches is the SCATTER only --
      // no BilinearFormIntegrator in the library returns the one-sided block
      // of a vector L2 or an H(div) flux space, so there is nothing for a
      // quadrature kernel to dispatch on. See CanBatchFluxMassBdrFaces().
      Array<BilinearFormIntegrator*> *fm_bfbfi = fm->GetBFBFI();
      const bool fbdr_any = fm_bfbfi && fm_bfbfi->Size() > 0;
      Stage s_fbdr{"  flux mass boundary faces",
                   !fbdr_any ? "no such term"
                   : (dh->CanBatchFluxMassBdrFaces(fm) ? "device scatter"
                      : "host per-face"), 0.};

      BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets());
      b = 0.0;
      x = 0.0;
      mixed_system.GetPotentialRHS()->Assemble();
      b.GetBlock(1) += *mixed_system.GetPotentialRHS();
      // The caller contract: a BlockVector's blocks are aliases into its own
      // storage, so a device write made THROUGH a block lands in that alias's
      // buffer and a second view over the same range comes back marked
      // host-valid whatever the underlying state. Sync or read stale zeros.
      // MixedSystemHybridization::ComputeSolution() ends with the same call and
      // says why at length.
      b.GetBlock(1).SyncAliasMemory(b);

      Vector x_tr(Mh.GetVSize());
      x_tr = 0.0;
      BlockVector r(mixed_system.GetOffsets());
      Vector r_tr, b_tr, dtr;

      sw.Clear();
      sw.Start();
      dh->NPCResidual(b, x, x_tr, r, r_tr);
      sw.Stop();
      // A query, for the same reason the assembly lines are: the batched
      // local residual refuses an integrator it cannot weigh, silently, and
      // its consumer is still the host element loop. Three states again --
      // CanBatchLocalResidual() refuses on `!m_nlfi` as well as on an
      // integrator it cannot weigh, and this problem has NO nonlinear
      // residual integrator, so "host integrators" would name calls that
      // never happen. The const accessor is the one to ask: the non-const
      // overload CREATES the form.
      const bool res_any = cmixed_system->GetBlockNonlinearForm() != NULL;
      // **FOUR states, and the first one is new.** This line read
      // "host, linear" for this problem, correctly, until
      // LinearResidualBatched() replaced the WHOLE element loop rather than
      // the integrator inside it -- at which point "host, linear" named a
      // loop that no longer runs. Asked in MultNL()'s own order of
      // precedence: the whole-loop route first, because it returns before
      // the loop is entered at all, then the element integrator's kernel,
      // then the host. Fourth time this harness's own ledger has gone stale
      // under a kernel that landed after it.
      Stage s_res{"NPC residual",
                  dh->CanBatchLinearResidual() ? "device kernel, whole loop"
                  : dh->CanBatchLocalResidual() ? "device kernel, integrator"
                  : (res_any ? "host integrators" : "host, linear"),
                  sw.RealTime()};
      // The nonlinear face constraint's RESIDUAL, which is a different
      // question from s_gface below: that one is the Jacobian, taken once
      // per Newton step, and this one is taken on every residual evaluation.
      // This problem's constraint is linear, so the honest answer here is
      // that there is no such term.
      Stage s_fres{"  of which NL face constraint",
                   dh->CanBatchNLFaceResidual() ? "device kernel"
                   : "host or linear", 0.};

      sw.Clear();
      sw.Start();
      Operator &S = dh->NPCGradient(x, x_tr);
      sw.Stop();
      Stage s_grad{"NPC gradient (factor+Schur)",
                   dh->CanBatchLocalSolve() ? "device batched" : "host loop",
                   sw.RealTime()};
      // The STATE-CARRYING face constraint, re-evaluated once per element
      // per Newton step, which is a different question from the
      // assembly-time s_face above. This problem's constraint is linear, so
      // the honest answer is that there is no such term here.
      Stage s_gface{"  of which NL constraint",
                    dh->CanBatchNLFaceGrad() ? "device kernel"
                    : "host or linear", 0.};
      // The sparse third of ComputeH(), which the plan had listed as the one
      // stage no device path could take. Two states and not three: the
      // alternative really does run here, because this harness leaves
      // GradientMode at Assembled -- under MatrixFree there would be no
      // trace matrix at all and this line would name nothing.
      Stage s_gasm{"  of which trace matrix",
                   dh->CanBatchTraceAssembly() ? "device kernel"
                   : "host scatter + Finalize", 0.};

      sw.Clear();
      sw.Start();
      dh->NPCReduce(r, r_tr, b_tr);
      sw.Stop();
      Stage s_red{"NPC reduce (local solves)",
                  dh->CanBatchLocalSolve() ? "device batched" : "host loop",
                  sw.RealTime()};

      SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&S);
      MFEM_VERIFY(Sm, "the assembled trace operator is wanted here");

      dtr.SetSize(b_tr.Size());
      dtr = 0.0;

      const char *tr_where = "host (UMFPack)";
      sw.Clear();
      sw.Start();
      if (on && use_cudss)
      {
#ifdef MFEM_USE_CUDSS
         CuDSSSolver cudss;
         cudss.SetOperator(*Sm);
         cudss.Mult(b_tr, dtr);
         tr_where = "device (cuDSS)";
#else
         MFEM_ABORT("-cudss needs MFEM_USE_CUDSS; configure with "
                    "MFEM_USE_CUDSS=YES CUDSS_INCLUDE_DIR=... "
                    "CUDSS_LIBRARY_DIR=... (they are multiarch, so both are "
                    "needed -- CUDSS_DIR=/usr yields /usr/lib, which has no "
                    "libcudss.so).");
#endif
      }
      else
      {
#ifdef MFEM_USE_SUITESPARSE
         UMFPackSolver umf(*Sm);
         umf.Mult(b_tr, dtr);
#else
         GSSmoother gs(*Sm);
         GMRESSolver lin;
         lin.SetOperator(*Sm);
         lin.SetPreconditioner(gs);
         lin.SetKDim(200);
         lin.SetMaxIter(2000);
         lin.SetRelTol(1e-12);
         lin.SetPrintLevel(-1);
         lin.Mult(b_tr, dtr);
         tr_where = "host (GMRES+GS)";
#endif
      }
      sw.Stop();
      Stage s_tr{"trace solve", tr_where, sw.RealTime()};

      BlockVector dx(mixed_system.GetOffsets());
      dx = 0.0;
      sw.Clear();
      sw.Start();
      dh->NPCRecover(r, dtr, dx);
      sw.Stop();
      Stage s_rec{"NPC recover (local solves)",
                  dh->CanBatchLocalSolve() ? "device batched, no readback"
                  : "host loop", sw.RealTime()};

      // The rich reconstruction, timed apart in its two halves and each asked
      // which route it took. From a FIXED synthetic state, the same in both
      // passes, and not from the solve above: that makes the p* comparison
      // printed below a comparison of the two reconstruction routes and of
      // nothing else -- and the solve's own comparison is void on this
      // problem; see the note where it is printed. Only the RESULTS are read
      // back, below, after the total.
      BlockVector sol(mixed_system.GetOffsets());
      sol.Randomize(7);
      Vector sol_tr(Mh.GetVSize());
      sol_tr.Randomize(8);
      GridFunction rut, ru, rp, rtr;
      sw.Clear();
      sw.Start();
      mixed_system.ReconstructTotalFlux(sol, sol_tr, rut);
      MFEM_DEVICE_SYNC;
      sw.Stop();
      Stage s_rtf{"reconstruct: total flux",
                  dh->CanBatchReconstructTotalFlux(*rut.FESpace())
                  ? "device kernels" : "host loops", sw.RealTime()};
      sw.Clear();
      sw.Start();
      mixed_system.ReconstructFluxAndPot(sol, rut, ru, rp, rtr);
      MFEM_DEVICE_SYNC;
      sw.Stop();
      Stage s_rfp{"reconstruct: flux + potential",
                  mixed_system.CanBatchReconstruction(rut, ru, rp, rtr)
                  ? "device kernels" : "host loop", sw.RealTime()};

      total.Stop();

      cout << "\n=== " << (on ? "device settings ON" : "control: all OFF")
           << " ===\n"
           << "  elements " << mesh.GetNE()
           << ", trace dofs " << Mh.GetVSize()
           << ", face constraint integrators "
           << dh->NumPotFaceConstraintIntegrators() << "\n";

      Array<Stage*> stages;
      stages.Append(&s_c);
      stages.Append(&s_asm);
      stages.Append(&s_mass);
      stages.Append(&s_pmass);
      stages.Append(&s_face);
      stages.Append(&s_bface);
      stages.Append(&s_fbdr);
      stages.Append(&s_res);
      stages.Append(&s_fres);
      stages.Append(&s_grad);
      stages.Append(&s_gface);
      stages.Append(&s_gasm);
      stages.Append(&s_red);
      stages.Append(&s_tr);
      stages.Append(&s_rec);
      stages.Append(&s_rtf);
      stages.Append(&s_rfp);
      PrintLedger(stages, total.RealTime());

      // The answer, read on the host -- which is itself the transfer the
      // target forbids, and is deliberately the LAST thing that happens.
      Vector sol_p(dx.GetBlock(1));
      sol_p.HostRead();
      Vector post(rp);
      post.HostRead();
      if (on)
      {
         sol_ref = sol_p;
         post_ref = post;
         tr_norm_ref = dtr.Norml2();
      }
      else
      {
         Vector d(sol_ref);
         d -= sol_p;
         Vector dp(post_ref);
         dp -= post;
         cout << "  potential:  |device - control| / |control| = "
              << scientific << setprecision(3)
              << ((sol_p.Norml2() > 0.) ? (d.Norml2() / sol_p.Norml2()) : 0.)
              << "\n"
              << "  p*:         |device - control| / |control| = "
              << ((post.Norml2() > 0.) ? (dp.Norml2() / post.Norml2()) : 0.)
              << "\n"
              << "  trace norm: " << tr_norm_ref << " against "
              << dtr.Norml2() << "\n";
         // NOT a solution, and the harness said nothing for as long as it has
         // existed. The NPC trace matrix this problem assembles is singular --
         // UMFPack's rcond is about 1e-240, with the essential trace rows
         // eliminated or not -- and UMFPack then returns zeros (or 1e100-size
         // garbage) without failing. Measured 2026-10-27, the September binary
         // included. Not diagnosed here; the p* line above does not depend on
         // it, being taken from a fixed state.
         if (dtr.Norml2() == 0.0 || tr_norm_ref == 0.0)
         {
            cout << "  (the potential and trace lines compare no solution: the "
                 "trace system is singular here and the solve returned zero)\n";
         }
         cout << "\n";
      }
   }

   // Four of this list's five bullets have been struck since it was written,
   // each by a kernel that landed after it -- the NPC residual, the
   // state-carrying face constraint, the flux mass boundary faces' scatter
   // and ComputeElementH()'s face-PAIR loop. That is the same staleness the
   // ledger above was carrying, so what is left is written as what the
   // library REFUSES rather than as what nobody has built.
   cout << "What is NOT on the device:\n"
        << "  * the flux mass boundary faces' INTEGRATOR. The scatter is a\n"
        << "    kernel, but no BilinearFormIntegrator in the library returns\n"
        << "    the one-sided block of a vector L2 or an H(div) flux space,\n"
        << "    so there is nothing for a quadrature kernel to dispatch on;\n"
        << "  * any residual or face-constraint integrator the kernels\n"
        << "    refuse -- a conductivity that is a host std::function of the\n"
        << "    current potential above all. The ledger's own lines say\n"
        << "    which of them THIS problem hits, and a linear constraint\n"
        << "    reads as no such term rather than as a refusal;\n"
        // This bullet used to read "the scatter into the trace SparseMatrix"
        // FLAT, and the line two rows above it in the ledger now queries the
        // same thing and answers "device kernel" -- so the list contradicted
        // the table it was printed under. That is the staleness this file was
        // rewritten to prevent, in this file, for the third time. Written as
        // the REFUSAL, which has a reason that does not expire: the trace
        // matrix's PATTERN is host-built and its values are read back,
        // because SparseMatrix's own host methods are not device-aware.
        << "  * the trace matrix's pattern, and the readback of its values.\n"
        << "    The fill is a kernel (see the ledger line), but\n"
        << "    SetDiagIdentity() and EliminateRowCol() index I, J and A\n"
        << "    through Memory::operator[] -- a raw host access -- so the\n"
        << "    CSR cannot stay device-resident through ComputeH();\n"
        << "  * the trace assembly on a problem that is NOT under NPC. The\n"
        << "    face constraint fills the sparse H during Assemble(), so\n"
        << "    ComputeH() inherits a linked-list matrix and cannot be\n"
        << "    handed a CSR -- CanBatchTraceAssembly() says which;\n"
        // The count that used to be here said "nine call sites". **It is
        // still nine, and the replacement claim of "15" was mine and was
        // wrong** -- that grep counted comment mentions as calls, and 15 is
        // by coincidence the number of DATA ARRAYS the routine takes
        // ownership of. So the original count was right, my correction was
        // the error, and an audit caught it. A count is a literal whatever
        // prose surrounds it and "COUNTED, not inferred" does not save one;
        // the bullet therefore says WHY the readbacks exist, which is a fact
        // about the library and cannot drift.
        << "  * the readbacks. SyncLocalBlocksToHost() takes host OWNERSHIP\n"
        << "    of the element blocks, and it must: every element loop that\n"
        << "    consumes them reaches them through raw pointers, which\n"
        << "    neither sync nor invalidate. So the chain returns to the\n"
        << "    host wherever a host loop is still the consumer, and it is\n"
        << "    the loops that have to go, not the syncs.\n";

   MixedSystemHybridization::SetDefaultAssemblyMode(
      MixedSystemHybridization::AssemblyMode::Serial);
   return 0;
}
