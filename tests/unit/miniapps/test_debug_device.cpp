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

#define CATCH_CONFIG_RUNNER
#include "mfem.hpp"
#include "fem/mixed_system_plain_npc.hpp"
using namespace mfem;

#define CATCH_CONFIG_RUNNER
#include "run_unit_tests.hpp"

using namespace mfem;

#ifndef _WIN32 // Debug device specific tests, not supported on Windows
#include <unistd.h>

struct NullBuf: public std::streambuf { int overflow(int c) override { return c; }};

#include <iosfwd>
#include <csetjmp>
#include <csignal>
#include <memory>
#include <vector>
#include <cstdlib>

static void TestMemoryTypes(MemoryType mt, bool use_dev, int N = 1024)
{
   Memory<real_t> mem(N, mt);
   REQUIRE(mem.Capacity() == N);
   Vector y;
   y.NewMemoryAndSize(mem, N, true);
   y.UseDevice(use_dev);
   y = 0.0;
   y.HostWrite();
   y[0] = -1.0;
   y.Write();
   y = 1.0;
   y.HostReadWrite();
   y[0] = 0.0;
   REQUIRE(y*y == MFEM_Approx(N-1));
   y.Destroy();
}

static void ScanMemoryTypes()
{
   const auto h_mt = mm.GetHostMemoryType(), d_mt = mm.GetDeviceMemoryType();
   TestMemoryTypes(h_mt, true), TestMemoryTypes(d_mt, true);
   TestMemoryTypes(h_mt, false), TestMemoryTypes(d_mt, false);
}

static void MmuCatch(const int N = 1024)
{
   Vector Y(N);
   Y.UseDevice(true);
   static real_t *h_Y = Y.GetData(); // store host address
   Y = 0.0; // use Y on the device
   // using h_Y raises an MFEM abort that needs to be caught with a new handler
   static jmp_buf env;
   struct sigaction sa;
   sa.sa_flags = SA_SIGINFO;
   sigemptyset(&sa.sa_mask);
   static volatile bool caught_illegal_memory_access = false;
   sa.sa_sigaction = [](int, siginfo_t *si, void*)
   {
      REQUIRE(si->si_addr == h_Y);
      caught_illegal_memory_access = true;
      mfem::out << "Illegal memory access caught at " << si->si_addr << std::endl;
      std::longjmp(env, EXIT_FAILURE); // noreturn, setjmp returns EXIT_FAILURE
   };
   // set the new handlers
   REQUIRE(sigaction(SIGBUS, &sa, nullptr) != -1); // macOS
   REQUIRE(sigaction(SIGSEGV, &sa, nullptr) != -1); // Linux

   if (setjmp(env) == EXIT_SUCCESS) // save the execution context to env
   {
      h_Y[0] = 0.0; // raises a SIGBUS, handler, longjmp
      REQUIRE(false); // should not be here
   }
   REQUIRE(caught_illegal_memory_access); // rewinding to env through setjmp
}

static void Aliases(const int N = 0x1234)
{
   Vector S(2*3*N + N);
   S.UseDevice(true);
   S = -1.0;
   GridFunction X,V,E;
   const int Xsz = 3*N, Vsz = 3*N, Esz = N;
   X.NewMemoryAndSize(Memory<real_t>(S.GetMemory(), 0, Xsz), Xsz, true);
   V.NewMemoryAndSize(Memory<real_t>(S.GetMemory(), Xsz, Vsz), Vsz, true);
   E.NewMemoryAndSize(Memory<real_t>(S.GetMemory(), Xsz + Vsz, Esz), Esz, true);
   X = 1.0;
   X.SyncAliasMemory(S);
   S.HostWrite();
   S = -1.0;
   X.Write();
   X = 1.0;
   S.HostRead();
   REQUIRE(S*S == MFEM_Approx(7.0*N));
   V = 2.0;
   V.SyncAliasMemory(S);
   REQUIRE(S*S == MFEM_Approx(16.0*N));
   E = 3.0;
   E.SyncAliasMemory(S);
   REQUIRE(S*S == MFEM_Approx(24.0*N));
}

TEST_CASE("Array::MakeRef", "[DebugDevice]")
{
   Array<int> x(1), y;
   y.MakeRef(x);
   x.Read();
   REQUIRE_NOTHROW(y.Read());
}

TEST_CASE("The system total-flux reconstruction survives a debug device",
          "[DebugDevice]")
{
   // ReconstructTotalFlux()'s element-interior block builds one view per
   // field as `Vector b_ze(b_z.GetData() + e * nd_ut, nd_ut)` and then takes
   // `b_zi.MakeRef(b_ze, nbdofs, nidofs)` out of it. For e == 0 the view
   // wraps b_z's own base pointer, and Memory<T>::MakeAlias() REGISTERS an
   // unregistered base whenever the device memory type is a device type --
   // which sets Registered|OWNS_INTERNAL on the view, so the view's
   // destructor erases the manager entry belonging to b_z. The next
   // element's `b_z = 0.` then aborts in MemoryManager::Write_ with
   // "host pointer is not registered".
   //
   // Reported by meq against their own build. Only the two branches carrying
   // the neq > 1 reconstruction have those views: the trunk's scalar version
   // aliases b_z itself, which is registered, and is unaffected.
   const int order = 1, nx = 3;

   Mesh mesh = Mesh::MakeCartesian2D(nx, nx, Element::QUADRILATERAL, false,
                                     1.0, 1.0);
   const int dim = mesh.Dimension();

   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim), fes_p(&mesh, &p_coll);

   ConstantCoefficient one(1.0);

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(one, 0.5));

   Array<int> ess;
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x.Randomize(1);
   OperatorPtr A;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);

   // The total flux carries the element interior at RT order >= 1, which is
   // where the views are; nothing here needs the solve, the fault being in
   // the memory manager rather than in the arithmetic.
   RT_FECollection ut_coll(order, dim);
   FiniteElementSpace fes_ut(&mesh, &ut_coll);
   GridFunction ut(&fes_ut);
   ut = 0.0;

   MixedSystemHybridization *h = mixed_system.GetHybridization();
   REQUIRE_NOTHROW(h->ReconstructTotalFlux(
                      x, X, [](ElementTransformation &, const Vector &u,
   const Vector &, Vector &t) { t = u; }, ut));
   REQUIRE(ut.CheckFinite() == 0);
}

TEST_CASE("Alias a per-field view out of its owner, never out of a raw wrap",
          "[DebugDevice]")
{
   // **This case previously asserted the opposite and the assertion was
   // wrong.** It was committed as "A non-owning wrap must not de-register its
   // base", on the reading -- meq's and then mine -- that Wrap() takes
   // GetHostMemoryType() regardless of ownership, so Memory<T>::Delete()
   // computes std_delete == false and forwards to MemoryManager::Delete_.
   // It does forward, and Delete_ opens
   //
   //    if (!mm.exists || !registered) { return; }
   //
   // so h_mt decides nothing and an unregistered wrap is inert. That much was
   // right. The conclusion drawn from it -- that the reported eviction cannot
   // happen here -- was not, and the case as written could not tell, because
   // it constructed a view and destroyed it untouched. That is the one shape
   // that is safe.
   //
   // What registers the view is Memory<T>::MakeAlias(), which registers an
   // unregistered BASE whenever the device memory type is a device type, and
   // Memory<T>::{Read,Write,ReadWrite}, which do the same at any non-HOST
   // MemoryClass. Register_ sets Registered|OWNS_INTERNAL on the view;
   // MemoryManager::Insert() emplaces, so an address already registered keeps
   // its existing entry silently; and the view's destructor then takes
   // Delete_'s Known branch and erases the pointer. A view that starts at the
   // owner's base pointer therefore erases the OWNER's entry, and the owner's
   // next device-registered write aborts in Write_ with "host pointer is not
   // registered".
   //
   // Five arms, measured, each in its own process, Device("debug") against
   // Device("cpu"):
   //
   //    wrap, host-only touch                       survives   survives
   //    wrap, device-class touch                    ABORTS     survives
   //    wrap, MakeRef taken out of it               ABORTS     survives
   //    wrap at an interior offset, + MakeRef       survives   survives
   //    wrap claiming MemoryType::HOST, + MakeRef   ABORTS     survives
   //
   // The interior-offset arm is why the reported failure was a single abort
   // rather than chaos, and the last arm is why "make Wrap() claim HOST" is
   // not the fix.
   //
   // The routine this came from is MixedSystemHybridization::ReconstructTotalFlux()
   // in its neq > 1 form, which is not on this branch; the pin that fails
   // without the fix lives beside it. What is pinned here is the idiom.
   const int n = 32, nsub = 8;

   Vector base(n);
   base = 1.0;
   const real_t *b_ptr = base.GetData();
   REQUIRE(mm.IsKnown(b_ptr));

   // The idiom to use: alias out of the OWNER, at whatever offset. A registered
   // alias is also what syncs, where a raw GetData() is a host read of a
   // buffer whose live copy may be on the device.
   {
      Vector view;
      view.MakeRef(base, 0, nsub);
      REQUIRE(view.Size() == nsub);
      view = 4.0;
   }
   REQUIRE(mm.IsKnown(b_ptr));

   {
      Vector view;
      view.MakeRef(base, nsub, nsub);
      REQUIRE(view.Size() == nsub);
      view = 5.0;
   }
   REQUIRE(mm.IsKnown(b_ptr));

   // Reached only if the entry survived both: base is registered, so this is
   // the call that aborts once an entry has been erased.
   base = 2.0;
   REQUIRE(base(0) == MFEM_Approx(2.0));
   REQUIRE(base(n-1) == MFEM_Approx(2.0));

   // A raw wrap touched on the host alone stays unregistered and so stays
   // inert. Kept because it is the arm that made the withdrawn claim look
   // verified, and because it is what licenses the two DenseMatrix reshapes
   // that remain in that routine.
   {
      Vector wrap(base.GetData(), nsub);
      wrap = 3.0;
   }
   REQUIRE(mm.IsKnown(b_ptr));
   base = 6.0;
   REQUIRE(base(0) == MFEM_Approx(6.0));
}

TEST_CASE("DenseMatrixStack data access preserves dimensions", "[DebugDevice]")
{
   Array<int> ni{2, 1};
   Array<int> nj{1, 3};
   DenseMatrixStack matrices(ni, nj, 2);

   // Write() only exposes matrix entries; no device code writes metadata.
   REQUIRE(matrices.Write() != nullptr);
   const real_t *data = matrices.HostRead();

   REQUIRE(matrices.SizeK() == 2);
   REQUIRE(matrices.SizeI(0) == 2);
   REQUIRE(matrices.SizeJ(0) == 1);
   REQUIRE(matrices.SizeI(1) == 1);
   REQUIRE(matrices.SizeJ(1) == 3);
   REQUIRE(matrices.TotalSize() == 5);
   const DenseMatrixStack &const_matrices = matrices;
   REQUIRE(const_matrices.GetData(1) == data + 2);
}

TEST_CASE("MemoryManager/DebugDevice", "[DebugDevice]")
{
   // If MFEM_MEMORY is set, we can start with some non-empty maps,
   // we need to use the number of pointers and aliases there already are
   // present in the maps
   struct NullBuffer: public std::streambuf
   {
      int overflow(int c) override { return c; }
   } null_buffer;
   std::ostream dev_null(&null_buffer);
   const auto n_ptr = mm.PrintPtrs(dev_null);
   const auto n_alias = mm.PrintAliases(dev_null);
   const auto pagesize = sysconf(_SC_PAGE_SIZE);
   REQUIRE(pagesize > 0);

   for (int n = 1; n < 2*pagesize; n+=7)
   {
      Aliases(n);
      REQUIRE(mm.PrintPtrs(dev_null) == n_ptr);
      REQUIRE(mm.PrintAliases(dev_null) == n_alias);
   }
   MmuCatch();
   ScanMemoryTypes();

   REQUIRE(mm.PrintPtrs(dev_null) == n_ptr);
   REQUIRE(mm.PrintAliases(dev_null) == n_alias);
}

namespace mixed_system_alias
{

class FixedTau : public HDGStabilization
{
public:
   explicit FixedTau(real_t t) : tau(t) { }
   bool IsConstant() const override { return true; }
   real_t Eval(real_t, real_t, real_t, real_t,
               ElementTransformation &) const override { return tau; }
private:
   real_t tau;
};

/// A linear hybridized Darcy solve. @a sync selects how the caller gets the
/// potential load into its own BlockVector: through the block with a
/// SyncAliasMemory afterwards, or host-explicitly. The two must agree.
///
/// @a mode selects how the element-local blocks are factored and solved.
/// LocalFactorMode::Batched is the device-shaped route -- the gather, the
/// factorisation, the Schur complement, the local solves and the scatter are
/// all BatchedLinAlg calls or mfem::forall kernels -- and with a Device
/// configured it leaves the recovered fields DEVICE-valid, which is the
/// second thing this file is for.
///
/// @a serial_after switches a Batched solve to LocalFactorMode::Serial part
/// way through, with no new factorisation: 1 after Finalize(), so ReduceRHS()
/// is per-element, and 2 after FormLinearSystem(), so ComputeSolution() is.
/// Either then reads factors the batched route left where it left them.
void Solve(bool sync, Vector &trace, Vector &pot,
           MixedSystemHybridization::LocalFactorMode mode =
              MixedSystemHybridization::LocalFactorMode::Serial,
           Vector *flux = NULL, int serial_after = 0)
{
   const int n = 4, order = 1, dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, false,
                                     0.8, 1.2);
   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim, BasisType::GaussLobatto);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   ConstantCoefficient one(1.0), src(1.0);
   FixedTau tau(1.0);
   MixedSystemForm mixed_system(&Vh, &Wh);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));

   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;
   BilinearForm *M_p = mixed_system.GetPotentialMassForm();
   auto *fi = new HDGDiffusionIntegrator(one, 1.0);
   auto *fb = new HDGDiffusionIntegrator(one, 1.0);
   fi->SetStabilization(tau);
   fb->SetStabilization(tau);
   M_p->AddInteriorFaceIntegrator(fi);
   M_p->AddBdrFaceIntegrator(fb, all);

   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), all);

   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                          src));

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   mixed_system.GetHybridization()->SetEssentialBC(all);
   mixed_system.GetHybridization()->SetLocalFactorMode(mode);
   mixed_system.Assemble();

   Array<int> offs(4);
   offs[0] = 0;
   offs[1] = Vh.GetVSize();
   offs[2] = Wh.GetVSize();
   offs[3] = Mh.GetVSize();
   offs.PartialSum();
   BlockVector sol(offs), rhs(offs);
   sol = 0.0;
   rhs = 0.0;
   mixed_system.GetPotentialRHS()->Assemble();

   if (sync)
   {
      // The documented contract: `+=` through the block is a DEVICE operation
      // on an alias, so its result has to be propagated to the parent.
      rhs.GetBlock(1) += *mixed_system.GetPotentialRHS();
      rhs.GetBlock(1).SyncAliasMemory(rhs);
   }
   else
   {
      Vector &rb = rhs.GetBlock(1);
      const Vector &lb = *mixed_system.GetPotentialRHS();
      real_t *h = rb.HostReadWrite();
      const real_t *l = lb.HostRead();
      for (int i = 0; i < rb.Size(); i++) { h[i] += l[i]; }
      rb.SyncAliasMemory(rhs);
   }

   Vector X, RHS;
   X.MakeRef(sol, offs[2], Mh.GetVSize());
   RHS.MakeRef(rhs, offs[2], Mh.GetVSize());
   BlockVector dsol(sol, mixed_system.GetOffsets()), drhs(rhs,
                                                          mixed_system.GetOffsets());
   OperatorPtr R;
   const auto to_serial = [&]()
   {
      mixed_system.GetHybridization()->SetLocalFactorMode(
         MixedSystemHybridization::LocalFactorMode::Serial);
      REQUIRE_FALSE(mixed_system.GetHybridization()->CanBatchLocalSolve());
   };
   if (serial_after == 1)
   {
      mixed_system.Finalize();
      to_serial();
   }
   mixed_system.FormLinearSystem(ess_flux, dsol, drhs, R, X, RHS, true);
   if (serial_after == 2) { to_serial(); }

   SparseMatrix *H = dynamic_cast<SparseMatrix *>(R.Ptr());
   REQUIRE(H != nullptr);
   RHS.HostReadWrite();
   X.HostReadWrite();
   UMFPackSolver lin(*H);
   lin.Mult(RHS, X);
   BlockVector csol(sol, mixed_system.GetOffsets());
   mixed_system.RecoverFEMSolution(X, csol);

   trace.SetSize(X.Size());
   trace = X;

   // Read the recovered fields back through a SECOND view over the range
   // RecoverFEMSolution wrote, not through the block objects it wrote
   // THROUGH. That is this file's other case seen from the far side, and it
   // is the only way the library's own alias discipline is observable: a
   // fresh alias comes back marked host-valid whatever the underlying state,
   // so if ComputeSolution() leaves its answer in a block's device buffer
   // without propagating it, this reads stale host memory and says nothing.
   Vector qv, pv;
   qv.MakeRef(csol, 0, csol.GetBlock(0).Size());
   pv.MakeRef(csol, csol.GetBlock(0).Size(), csol.GetBlock(1).Size());
   pot.SetSize(pv.Size());
   pot = pv;
   if (flux)
   {
      flux->SetSize(qv.Size());
      *flux = qv;
      flux->HostRead();
   }
   trace.HostRead();
   pot.HostRead();
}

/// (c p^2, w) on the potential mass form, which is what puts
/// MixedSystemHybridization into a nonlinear local operator and so onto the NPC
/// route -- NPCReduce() and NPCRecover(), which a linear problem never
/// reaches.
class SquareSource : public NonlinearFormIntegrator
{
public:
   explicit SquareSource(real_t c_) : c(c_) { }

   void AssembleElementVector(const FiniteElement &el,
                              ElementTransformation &Tr,
                              const Vector &elfun, Vector &elvect) override
   {
      const int dof = el.GetDof();
      shape.SetSize(dof);
      elvect.SetSize(dof);
      elvect = 0.0;
      const IntegrationRule &ir = IntRules.Get(el.GetGeomType(),
                                               2*el.GetOrder() + 2);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcPhysShape(Tr, shape);
         const real_t u = shape * elfun;
         elvect.Add(ip.weight * Tr.Weight() * c * u * u, shape);
      }
   }

   void AssembleElementGrad(const FiniteElement &el, ElementTransformation &Tr,
                            const Vector &elfun, DenseMatrix &elmat) override
   {
      const int dof = el.GetDof();
      shape.SetSize(dof);
      elmat.SetSize(dof);
      elmat = 0.0;
      const IntegrationRule &ir = IntRules.Get(el.GetGeomType(),
                                               2*el.GetOrder() + 2);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcPhysShape(Tr, shape);
         const real_t u = shape * elfun;
         AddMult_a_VVt(ip.weight * Tr.Weight() * 2.0 * c * u, shape, elmat);
      }
   }

private:
   real_t c;
   Vector shape;
};

/// One NPC Newton step on the semilinear problem, in the given local factor
/// and gradient modes. Reaches NPCReduce()/NPCRecover() -- whose gather and
/// scatter are the kernels LocalFactorMode::Batched installs -- and, under
/// GradientMode::MatrixFree, ComputeHMode::GradientFactorOnly, whose whole
/// body is the batched factorisation.
void NPCStep(MixedSystemHybridization::LocalFactorMode mode,
             MixedSystemHybridization::GradientMode gmode,
             Vector &dq, Vector &dp, Vector &dtr_out)
{
   const int n = 4, order = 1, dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, false,
                                     0.8, 1.2);
   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   MixedSystemForm mixed_system(&Vh, &Wh);
   ConstantCoefficient one(1.0), src(1.0);
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                          src));
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   mixed_system.GetFluxDivForm()->AddDomainIntegrator(
      new VectorDivergenceIntegrator());
   mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

   NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
   Mnl_p->AddDomainIntegrator(new SquareSource(5.0));
   Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
   Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->SetLocalFactorMode(mode);
   dh->SetGradientMode(gmode);
   dh->EnableNPC();
   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;
   dh->SetEssentialBC(all);

   mixed_system.Assemble();
   mixed_system.Finalize();

   BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets());
   b = 0.0;
   x = 0.0;
   mixed_system.GetPotentialRHS()->Assemble();
   b.GetBlock(1) += *mixed_system.GetPotentialRHS();
   b.GetBlock(1).SyncAliasMemory(b);

   Vector x_tr(Mh.GetVSize());
   x_tr = 0.0;

   BlockVector r(mixed_system.GetOffsets());
   Vector r_tr, b_tr, dtr;
   dh->NPCResidual(b, x, x_tr, r, r_tr);

   Operator &S = dh->NPCGradient(x, x_tr);
   dh->NPCReduce(r, r_tr, b_tr);

   dtr.SetSize(b_tr.Size());
   dtr = 0.0;
   {
      SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&S);
      std::unique_ptr<GSSmoother> prec;
      if (Sm) { prec.reset(new GSSmoother(*Sm)); }
      GMRESSolver gmres;
      gmres.SetOperator(S);
      if (prec) { gmres.SetPreconditioner(*prec); }
      gmres.SetKDim(200);
      gmres.SetMaxIter(2000);
      gmres.SetRelTol(1e-14);
      gmres.SetAbsTol(0.0);
      gmres.SetPrintLevel(-1);
      gmres.Mult(b_tr, dtr);
   }

   BlockVector dx(mixed_system.GetOffsets());
   dx = 0.0;
   dh->NPCRecover(r, dtr, dx);

   // Through a SECOND view over the range NPCRecover wrote, for the reason
   // Solve() gives.
   Vector qv, pv;
   qv.MakeRef(dx, 0, dx.GetBlock(0).Size());
   pv.MakeRef(dx, dx.GetBlock(0).Size(), dx.GetBlock(1).Size());
   dq.SetSize(qv.Size());
   dq = qv;
   dp.SetSize(pv.Size());
   dp = pv;
   dtr_out.SetSize(dtr.Size());
   dtr_out = dtr;
   dq.HostRead();
   dp.HostRead();
   dtr_out.HostRead();
}

/// One NPC Newton step on a LINEAR problem whose potential-mass face
/// constraint is a SumIntegrator of a diffusion and an upwinded convection
/// term -- which is what AssemblyMode::Batched's face kernel covers, and what
/// the nonlinear NPCStep() above does not reach: a nonlinear potential mass
/// takes the constraint to c_nlfi_p, where there is no batched kernel at all.
void FaceKernelStep(MixedSystemHybridization::AssemblyMode am,
                    Vector &dq, Vector &dp, Vector &dtr_out, bool &taken,
                    int neq = 1)
{
   const int n = 4, order = 1, dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, false,
                                     0.8, 1.2);
   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, neq * dim, Ordering::byNODES),
                      Wh(&mesh, &p_coll, neq, Ordering::byNODES),
                      Mh(&mesh, &t_coll, neq, Ordering::byNODES);

   MixedSystemForm mixed_system(&Vh, &Wh);
   ConstantCoefficient one(1.0), src(1.0);
   Vector src_v(neq);
   for (int e = 0; e < neq; e++) { src_v(e) = 1.0 + 0.5 * e; }
   VectorConstantCoefficient src_vc(src_v);
   VectorFunctionCoefficient vel(dim, [](const Vector &X, Vector &v)
   {
      v(0) = 1.0 + 0.5 * std::sin(M_PI * X(1));
      v(1) = -0.7 + 0.3 * std::cos(M_PI * X(0));
   });

   // PER-EQUATION coefficients: with one shared, an equation permutation in
   // the scatter would be invisible. See
   // tests/unit/fem/test_mixed_system_batched_face.cpp.
   std::vector<std::unique_ptr<Coefficient>> kap_e(neq);
   std::vector<std::unique_ptr<VectorCoefficient>> vel_e(neq);
   for (int e = 0; e < neq; e++)
   {
      const real_t s = 1.0 + 0.75 * e;
      kap_e[e].reset(new FunctionCoefficient([s](const Vector &X)
      {
         return s * (1.0 + 0.5 * X(0) * X(1));
      }));
      vel_e[e].reset(new VectorFunctionCoefficient(
                        dim, [s](const Vector &X, Vector &v)
      {
         v(0) = s * (1.0 + 0.5 * std::sin(M_PI * X(1)));
         v(1) = -0.7 * s + 0.3 * std::cos(M_PI * X(0));
      }));
   }
   auto wrap = [&](BilinearFormIntegrator *bfi) -> BilinearFormIntegrator *
   {
      return (neq == 1) ? bfi : new VectorBlockDiagonalIntegrator(neq, bfi);
   };
   /// The diffusion or the upwinded term, per equation, wrapped.
   auto face_integ = [&](bool diffusion) -> BilinearFormIntegrator *
   {
      if (neq == 1)
      {
         return diffusion
         ? (BilinearFormIntegrator*) new HDGDiffusionIntegrator(one, 1.0)
         : (BilinearFormIntegrator*) new HDGConvectionUpwindedIntegrator(
            vel, 1.0, 0.5);
      }
      std::vector<BilinearFormIntegrator*> blks(neq);
      for (int e = 0; e < neq; e++)
      {
         blks[e] = diffusion
         ? (BilinearFormIntegrator*) new HDGDiffusionIntegrator(
            *kap_e[e], 1.0)
         : (BilinearFormIntegrator*) new HDGConvectionUpwindedIntegrator(
            *vel_e[e], 1.0, 0.5);
      }
      return new VectorBlockDiagonalIntegrator(blks);
   };

   if (neq == 1)
   {
      mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                             src));
   }
   else
   {
      mixed_system.GetPotentialRHS()->AddDomainIntegrator(
         new VectorDomainLFIntegrator(src_vc));
   }
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(
      wrap(new VectorMassIntegrator(one)));
   mixed_system.GetFluxDivForm()->AddDomainIntegrator(
      wrap(new VectorDivergenceIntegrator()));
   mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
      wrap(new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0))));

   BilinearForm *M_p = mixed_system.GetPotentialMassForm();
   M_p->AddInteriorFaceIntegrator(face_integ(true));
   M_p->AddInteriorFaceIntegrator(face_integ(false));
   // A boundary term the kernel does NOT cover, so the host loop that reads
   // D immediately after it is in play -- which is the whole point here.
   M_p->AddBdrFaceIntegrator(face_integ(true));

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, wrap(new NormalTraceJumpIntegrator()),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->SetAssemblyMode(am);
   dh->EnableNPC();
   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;
   dh->SetEssentialBC(all);

   mixed_system.Assemble();
   mixed_system.Finalize();
   taken = dh->CanBatchPotFaceAssembly();

   BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets());
   b = 0.0;
   x = 0.0;
   mixed_system.GetPotentialRHS()->Assemble();
   b.GetBlock(1) += *mixed_system.GetPotentialRHS();
   b.GetBlock(1).SyncAliasMemory(b);

   Vector x_tr(Mh.GetVSize());
   x_tr = 0.0;
   BlockVector r(mixed_system.GetOffsets());
   Vector r_tr, b_tr, dtr;
   dh->NPCResidual(b, x, x_tr, r, r_tr);

   Operator &S = dh->NPCGradient(x, x_tr);
   dh->NPCReduce(r, r_tr, b_tr);

   dtr.SetSize(b_tr.Size());
   dtr = 0.0;
   {
      SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&S);
      REQUIRE(Sm != nullptr);
      b_tr.HostReadWrite();
      dtr.HostReadWrite();
      UMFPackSolver umf(*Sm);
      umf.Mult(b_tr, dtr);
   }

   BlockVector dx(mixed_system.GetOffsets());
   dx = 0.0;
   dh->NPCRecover(r, dtr, dx);

   Vector qv, pv;
   qv.MakeRef(dx, 0, dx.GetBlock(0).Size());
   pv.MakeRef(dx, dx.GetBlock(0).Size(), dx.GetBlock(1).Size());
   dq.SetSize(qv.Size());
   dq = qv;
   dp.SetSize(pv.Size());
   dp = pv;
   dtr_out.SetSize(dtr.Size());
   dtr_out = dtr;
   dq.HostRead();
   dp.HostRead();
   dtr_out.HostRead();
}

/** @brief One NPC residual on the `-nld` shape, in the given assembly mode.

    The flux law is a MixedConductionNLFIntegrator over a LinearDiffusionFlux
    on the BlockNonlinearForm and the HDG stabilization is a plain
    HDGDiffusionIntegrator on the LINEAR potential mass form, which is what
    puts the law on m_nlfi and takes the constraint to c_bfi_p. That is the
    only shape MixedSystemHybridization::CanBatchLocalResidual() admits, and 15 of
    the 88 hybridized regression references have it.

    Under a device the residual kernel writes ru_batched device-side and the
    element loop that follows reads it on the HOST -- so a missing HostRead()
    faults here under `debug` and, per this file's face-kernel case, would
    silently return a stale buffer under CUDA. That is the whole reason this
    case exists rather than only the globbed one.

    Everything read back at the end goes through HostRead(), as the other
    fixtures here do. */
void LocalResidualStep(MixedSystemHybridization::AssemblyMode am, int order,
                       Vector &rq, Vector &rp, Vector &rtr, bool &taken)
{
   const int n = 4, dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, false,
                                     0.8, 1.2);
   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   MixedSystemForm mixed_system(&Vh, &Wh);
   ConstantCoefficient one(1.0), src(1.0);
   FunctionCoefficient ikappa([](const Vector &X)
   {
      return 1.3 + 0.4 * std::sin(M_PI * X(0)) * X(1);
   });
   LinearDiffusionFlux law(dim, ikappa);

   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                          src));
   mixed_system.GetFluxDivForm()->AddDomainIntegrator(
      new VectorDivergenceIntegrator());
   mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   mixed_system.GetBlockNonlinearForm()->AddDomainIntegrator(
      new MixedConductionNLFIntegrator(law));

   BilinearForm *M_p = mixed_system.GetPotentialMassForm();
   M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
   M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->SetAssemblyMode(am);
   dh->EnableNPC();
   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;
   dh->SetEssentialBC(all);

   mixed_system.Assemble();
   mixed_system.Finalize();
   taken = dh->CanBatchLocalResidual();

   BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets());
   b = 0.0;
   mixed_system.GetPotentialRHS()->Assemble();
   b.GetBlock(1) += *mixed_system.GetPotentialRHS();
   b.GetBlock(1).SyncAliasMemory(b);

   // A state with structure: for a law linear in the flux, x = 0 makes the
   // flux row identically zero and the comparison vacuous.
   x.HostWrite();
   for (int i = 0; i < x.Size(); i++)
   {
      x(i) = std::sin(0.71 * i + 0.5) + 0.5 * std::cos(0.113 * i);
   }
   Vector x_tr(Mh.GetVSize());
   x_tr.HostWrite();
   for (int i = 0; i < x_tr.Size(); i++)
   {
      x_tr(i) = std::sin(0.71 * i + 2.1) + 0.5 * std::cos(0.113 * i);
   }

   BlockVector r(mixed_system.GetOffsets());
   Vector r_tr;
   dh->NPCResidual(b, x, x_tr, r, r_tr);

   Vector qv, pv;
   qv.MakeRef(r, 0, r.GetBlock(0).Size());
   pv.MakeRef(r, r.GetBlock(0).Size(), r.GetBlock(1).Size());
   rq.SetSize(qv.Size());
   rq = qv;
   rp.SetSize(pv.Size());
   rp = pv;
   rtr.SetSize(r_tr.Size());
   rtr = r_tr;
   rq.HostRead();
   rp.HostRead();
   rtr.HostRead();
}

/** A flux-mass boundary face integrator: s <C q, v>_F with C a non-symmetric
    constant coupling of the vdim components. It has to be written here because
    the library has no BilinearFormIntegrator returning the one-sided element
    block of a vector flux space on a boundary face -- which is also why the
    batched boundary flux pass batches the SCATTER and not the quadrature. The
    fuller note is on tests/unit/fem/test_mixed_system_batched_bdrflux.cpp. */
class BdrFluxMass : public BilinearFormIntegrator
{
   const real_t s;
   const int vd;

public:
   BdrFluxMass(real_t s_, int vd_) : s(s_), vd(vd_) { }

   void AssembleFaceMatrix(const FiniteElement &el1, const FiniteElement &,
                           FaceElementTransformations &Trans,
                           DenseMatrix &elmat) override
   {
      const int dof = el1.GetDof();
      elmat.SetSize(dof * vd);
      elmat = 0.0;
      Vector shape(dof);
      const IntegrationRule &ir =
         IntRules.Get(Trans.GetGeometryType(), 2 * el1.GetOrder() + 2);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Trans.SetAllIntPoints(&ip);
         el1.CalcShape(Trans.GetElement1IntPoint(), shape);
         const real_t w = s * ip.weight * Trans.Weight();
         for (int d = 0; d < vd; d++)
            for (int e = 0; e < vd; e++)
            {
               const real_t wc = w * (1.0 + 0.5*d - 0.25*e + ((d > e) ? 0.75 : 0.));
               for (int i = 0; i < dof; i++)
                  for (int j = 0; j < dof; j++)
                  {
                     elmat(d*dof + i, e*dof + j) += wc * shape(i) * shape(j);
                  }
            }
      }
   }
};

/// One NPC Newton step on a LINEAR problem whose FLUX mass carries two
/// BOUNDARY face integrators -- which is what
/// AssembleFluxMassBdrMatricesBatched() covers, and what no miniapp and no
/// regression reference in the tree installs.
void BdrFluxStep(MixedSystemHybridization::AssemblyMode am,
                 Vector &dq, Vector &dp, Vector &dtr_out, bool &taken)
{
   const int n = 4, order = 1, dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, false,
                                     0.8, 1.2);
   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   MixedSystemForm mixed_system(&Vh, &Wh);
   ConstantCoefficient one(1.0), src(1.0);

   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                          src));
   BilinearForm *M_u = mixed_system.GetFluxMassForm();
   M_u->AddDomainIntegrator(new VectorMassIntegrator(one));
   M_u->AddBdrFaceIntegrator(new BdrFluxMass(0.7, dim));
   M_u->AddBdrFaceIntegrator(new BdrFluxMass(0.5, dim));

   mixed_system.GetFluxDivForm()->AddDomainIntegrator(
      new VectorDivergenceIntegrator());
   mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

   BilinearForm *M_p = mixed_system.GetPotentialMassForm();
   M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
   M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->SetAssemblyMode(am);
   dh->EnableNPC();
   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;
   dh->SetEssentialBC(all);

   mixed_system.Assemble();
   mixed_system.Finalize();
   taken = dh->CanBatchFluxMassBdrFaces(M_u);

   BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets());
   b = 0.0;
   x = 0.0;
   mixed_system.GetPotentialRHS()->Assemble();
   b.GetBlock(1) += *mixed_system.GetPotentialRHS();
   b.GetBlock(1).SyncAliasMemory(b);

   Vector x_tr(Mh.GetVSize());
   x_tr = 0.0;
   BlockVector r(mixed_system.GetOffsets());
   Vector r_tr, b_tr, dtr;
   dh->NPCResidual(b, x, x_tr, r, r_tr);

   Operator &S = dh->NPCGradient(x, x_tr);
   dh->NPCReduce(r, r_tr, b_tr);

   dtr.SetSize(b_tr.Size());
   dtr = 0.0;
   {
      SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&S);
      REQUIRE(Sm != nullptr);
      b_tr.HostReadWrite();
      dtr.HostReadWrite();
      UMFPackSolver umf(*Sm);
      umf.Mult(b_tr, dtr);
   }

   BlockVector dx(mixed_system.GetOffsets());
   dx = 0.0;
   dh->NPCRecover(r, dtr, dx);

   Vector qv, pv;
   qv.MakeRef(dx, 0, dx.GetBlock(0).Size());
   pv.MakeRef(dx, dx.GetBlock(0).Size(), dx.GetBlock(1).Size());
   dq.SetSize(qv.Size());
   dq = qv;
   dp.SetSize(pv.Size());
   dp = pv;
   dtr_out.SetSize(dtr.Size());
   dtr_out = dtr;
   dq.HostRead();
   dp.HostRead();
   dtr_out.HostRead();
}

/// MixedSystemHybridization::SetDefaultAssemblyMode() for one scope, restored on the
/// way out. Set BEFORE EnableHybridization(), it is what Init() sees, and so
/// what decides where Init() zeroes the local blocks (ZeroBlocksOnDevice());
/// SetAssemblyMode() afterwards, as the fixtures above do, comes too late for
/// that.
struct DefaultAssemblyScope
{
   MixedSystemHybridization::AssemblyMode saved;
   explicit DefaultAssemblyScope(MixedSystemHybridization::AssemblyMode m)
      : saved(MixedSystemHybridization::GetDefaultAssemblyMode())
   { MixedSystemHybridization::SetDefaultAssemblyMode(m); }
   ~DefaultAssemblyScope()
   { MixedSystemHybridization::SetDefaultAssemblyMode(saved); }
};

/// The Solve() problem under a default assembly mode, with a potential
/// diffusion added to the potential mass: the batched element mass takes mass
/// integrators only, so that pass is the host loop writing D whatever the
/// mode. With @a flux_host the flux mass and the divergence are handed in a
/// SumIntegrator, which the batched passes do not take, so those passes are
/// host loops too -- and then no batched pass ends with a sync before the
/// potential mass loop, which finds D valid on the device alone. With
/// @a reassemble the form is assembled, Update()d -- which Reset()s the
/// hybridization, zeroing the blocks again -- and assembled once more.
void DefaultModeSolve(MixedSystemHybridization::AssemblyMode am, bool flux_host,
                      bool reassemble, Vector &trace, Vector &pot, Vector &flux)
{
   DefaultAssemblyScope scope(am);
   const int n = 4, order = 1, dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, false,
                                     0.8, 1.2);
   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim, BasisType::GaussLobatto);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   ConstantCoefficient one(1.0), src(1.0), small(0.1);
   MixedSystemForm mixed_system(&Vh, &Wh);
   if (flux_host)
   {
      auto *sum = new SumIntegrator;
      sum->AddIntegrator(new VectorMassIntegrator(one));
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(sum);
   }
   else
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));
   }

   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;
   BilinearForm *M_p = mixed_system.GetPotentialMassForm();
   M_p->AddDomainIntegrator(new DiffusionIntegrator(small));
   auto *fi = new HDGDiffusionIntegrator(one, 1.0);
   auto *fb = new HDGDiffusionIntegrator(one, 1.0);
   M_p->AddInteriorFaceIntegrator(fi);
   M_p->AddBdrFaceIntegrator(fb, all);

   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   if (flux_host)
   {
      auto *sum = new SumIntegrator;
      sum->AddIntegrator(new VectorDivergenceIntegrator());
      B->AddDomainIntegrator(sum);
   }
   else { B->AddDomainIntegrator(new VectorDivergenceIntegrator()); }
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), all);

   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(
                                                          src));

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   REQUIRE(dh->GetAssemblyMode() == am);
   // The passes this case is about really are the host loops, and the rest
   // really are kernels.
   REQUIRE_FALSE(dh->CanBatchPotMass(M_p));
   const bool batched = (am == MixedSystemHybridization::AssemblyMode::Batched);
   REQUIRE(dh->CanBatchFluxMass(mixed_system.GetFluxMassForm()) ==
           (batched && !flux_host));
   REQUIRE(dh->CanBatchDiv(B) == (batched && !flux_host));
   dh->SetEssentialBC(all);
   mixed_system.Assemble();
   if (reassemble)
   {
      mixed_system.Update();
      mixed_system.Assemble();
   }

   Array<int> offs(4);
   offs[0] = 0;
   offs[1] = Vh.GetVSize();
   offs[2] = Wh.GetVSize();
   offs[3] = Mh.GetVSize();
   offs.PartialSum();
   BlockVector sol(offs), rhs(offs);
   sol = 0.0;
   rhs = 0.0;
   mixed_system.GetPotentialRHS()->Assemble();
   rhs.GetBlock(1) += *mixed_system.GetPotentialRHS();
   rhs.GetBlock(1).SyncAliasMemory(rhs);

   Vector X, RHS;
   X.MakeRef(sol, offs[2], Mh.GetVSize());
   RHS.MakeRef(rhs, offs[2], Mh.GetVSize());
   BlockVector dsol(sol, mixed_system.GetOffsets()), drhs(rhs,
                                                          mixed_system.GetOffsets());
   OperatorPtr R;
   mixed_system.FormLinearSystem(ess_flux, dsol, drhs, R, X, RHS, true);

   SparseMatrix *H = dynamic_cast<SparseMatrix *>(R.Ptr());
   REQUIRE(H != nullptr);
   RHS.HostReadWrite();
   X.HostReadWrite();
   UMFPackSolver lin(*H);
   lin.Mult(RHS, X);
   BlockVector csol(sol, mixed_system.GetOffsets());
   mixed_system.RecoverFEMSolution(X, csol);

   trace.SetSize(X.Size());
   trace = X;
   Vector qv, pv;
   qv.MakeRef(csol, 0, csol.GetBlock(0).Size());
   pv.MakeRef(csol, csol.GetBlock(0).Size(), csol.GetBlock(1).Size());
   pot.SetSize(pv.Size());
   pot = pv;
   flux.SetSize(qv.Size());
   flux = qv;
   trace.HostRead();
   pot.HostRead();
   flux.HostRead();
}

/// max |a - b| / max |b|, on the host.
real_t RelMaxDiff(const Vector &a, const Vector &b)
{
   REQUIRE(a.Size() == b.Size());
   const real_t *ha = a.HostRead(), *hb = b.HostRead();
   real_t d = 0., m = 0.;
   for (int i = 0; i < a.Size(); i++)
   {
      d = std::max(d, std::abs(ha[i] - hb[i]));
      m = std::max(m, std::abs(hb[i]));
   }
   REQUIRE(m > 1e-6);
   return d / m;
}

} // namespace mixed_system_alias

/**
 * @brief A caller accumulating into a block of its own BlockVector owes
 * SyncAliasMemory, and under a device it is not optional.
 *
 * `rhs.GetBlock(1) += *mixed_system.GetPotentialRHS()` is a DEVICE operation on an
 * ALIAS of rhs. It leaves the result in that alias's device buffer, and the
 * second view the caller builds to hand FormLinearSystem() gets a FRESH alias
 * marked host-valid whatever the real state -- so MixedSystemHybridization's host
 * loops read stale zeros. Measured before the contract was documented: the
 * reduced trace right-hand side came back EXACTLY zero, the trace solve
 * returned zero, the recovered fields were quietly wrong, and nothing errored
 * anywhere. The validity flags say hostvalid=1 devvalid=0 on the very block
 * whose host buffer is zeros, so no HostRead() and no guard can catch it --
 * which is why this is pinned by a test rather than by an assertion in the
 * library.
 *
 * MixedSystemForm::Assemble() already does exactly this for its own b_u and b_p;
 * the contract is on GetPotentialRHS().
 *
 * This case lives here, and not in the globbed set, because it needs a Device
 * and the Device here is the binary's: constructing one inside a TEST_CASE
 * linked into unit_tests would run mm.Destroy() at the end of the case and
 * leave the remaining cases against a destroyed MemoryManager, and would trip
 * "the mfem::Device is already configured!" in punit_tests.
 */
TEST_CASE("MixedSystemForm/BlockVector alias sync", "[DebugDevice]")
{
   using namespace mixed_system_alias;

   Vector tr_sync, pot_sync, tr_host, pot_host;
   Solve(true, tr_sync, pot_sync);
   Solve(false, tr_host, pot_host);

   // There is something to get wrong: without the sync the trace came back
   // identically zero.
   REQUIRE(tr_sync.Norml2() > 1e-6);
   REQUIRE(pot_sync.Norml2() > 1e-6);

   REQUIRE(tr_sync.Size() == tr_host.Size());
   Vector d(tr_sync);
   d -= tr_host;
   REQUIRE(d.Norml2() <= 1e-12 * tr_host.Norml2());

   Vector dp(pot_sync);
   dp -= pot_host;
   REQUIRE(dp.Norml2() <= 1e-12 * pot_host.Norml2());
}

/**
 * @brief LocalFactorMode::Batched under a Device gives the element loop's
 * answer, and the fields survive coming back through the caller's blocks.
 *
 * The globbed [MixedSystemHybridization][BatchedLinAlg] cases run this comparison
 * with no Device, where every kernel degrades to a host loop and the memory
 * validity machinery is inert -- so they cannot see any of what is under test
 * here. With one configured:
 *
 *  - ReduceRHS() gathers the element-blocked right-hand side with one
 *    mfem::forall over el_u_dofs instead of a per-element host loop, and the
 *    result never touches the host;
 *  - ComputeH() factors every element and forms every Schur complement in one
 *    batch of BatchedLinAlg calls;
 *  - ComputeSolution() scatters the recovered fields back with one kernel and
 *    deliberately does NOT read them back, so they reach the caller
 *    device-valid through two levels of BlockVector alias.
 *
 * That last one is what needs pinning, and it is exactly the failure this
 * file's other case documents seen from inside the library. Dropping
 * ComputeSolution()'s SyncFromBlocks() makes this case fail, and fail with
 * the same signature: the potential comes back EXACTLY zero against a
 * reference of -6.4e-03, because the caller's second view over that range
 * reports host-valid while the answer sits in a block's device buffer.
 *
 * It only fails because Solve() reads the fields back through that second
 * view. A first version read them through the very block objects the library
 * had written, and passed with the sync removed -- the block knows where its
 * own data is. Checking that the guard fires is what found that, and it is
 * the difference between pinning the contract and pinning nothing.
 *
 * Bitwise, and that is a fact about this build rather than about batching:
 * BatchedLinAlg's native backend runs the same kernels::LUFactor/LUSolve that
 * LUFactors does without LAPACK, and kernels::AddMult runs mfem::AddMult's own
 * j-k-i loop. The debug Device has no GPU_BLAS behind it, so the native
 * backend is what runs.
 */
/**
 * @brief The local blocks zeroed on the device, and a host pass writing them.
 *
 * Under AssemblyMode::Batched with a device, Init() and Reset() zero the
 * local blocks where the kernels will write them, and the syncs at the end of
 * each assembly group only make them readable. A pass that falls back to the
 * host loop therefore writes into blocks valid only on the device, and has to
 * take them first (SyncLocalBlocksToHost() with the sets it writes). The
 * default mode is set before EnableHybridization(), as meq sets it, because
 * that is what Init() sees.
 *
 * Falsified section by section under Device("debug"): without the potential
 * mass loop's sync the three solve sections abort, and without the flux mass
 * loop's the second and third do (the first has no host flux pass). The NPC
 * section takes Finalize()'s device copies of the linear blocks and InvertA()
 * on both factor modes.
 */
TEST_CASE("The local blocks zeroed on the device take a host assembly pass",
          "[DebugDevice]")
{
   using namespace mixed_system_alias;
   using AM = MixedSystemHybridization::AssemblyMode;
   using LFM = MixedSystemHybridization::LocalFactorMode;
   using GM = MixedSystemHybridization::GradientMode;
   const real_t tol = 1e-10;

   SECTION("the potential mass on the host, the rest kernels")
   {
      Vector tr_ref, p_ref, q_ref, tr, p, q;
      DefaultModeSolve(AM::Serial, false, false, tr_ref, p_ref, q_ref);
      DefaultModeSolve(AM::Batched, false, false, tr, p, q);
      REQUIRE(RelMaxDiff(tr, tr_ref) < tol);
      REQUIRE(RelMaxDiff(p, p_ref) < tol);
      REQUIRE(RelMaxDiff(q, q_ref) < tol);
   }
   SECTION("the flux mass and the divergence on the host as well")
   {
      Vector tr_ref, p_ref, q_ref, tr, p, q;
      DefaultModeSolve(AM::Serial, true, false, tr_ref, p_ref, q_ref);
      DefaultModeSolve(AM::Batched, true, false, tr, p, q);
      REQUIRE(RelMaxDiff(tr, tr_ref) < tol);
      REQUIRE(RelMaxDiff(p, p_ref) < tol);
      REQUIRE(RelMaxDiff(q, q_ref) < tol);
   }
   SECTION("assembled, reset and assembled again")
   {
      Vector tr_ref, p_ref, q_ref, tr, p, q;
      DefaultModeSolve(AM::Serial, true, false, tr_ref, p_ref, q_ref);
      DefaultModeSolve(AM::Batched, true, true, tr, p, q);
      REQUIRE(RelMaxDiff(tr, tr_ref) < tol);
      REQUIRE(RelMaxDiff(p, p_ref) < tol);
      REQUIRE(RelMaxDiff(q, q_ref) < tol);
   }
   SECTION("an NPC step, factors on the host and batched")
   {
      Vector dq_ref, dp_ref, dtr_ref;
      {
         DefaultAssemblyScope scope(AM::Serial);
         NPCStep(LFM::Serial, GM::Assembled, dq_ref, dp_ref, dtr_ref);
      }
      for (LFM lfm : {LFM::Serial, LFM::Batched})
      {
         Vector dq, dp, dtr;
         {
            DefaultAssemblyScope scope(AM::Batched);
            NPCStep(lfm, GM::Assembled, dq, dp, dtr);
         }
         CAPTURE((int)lfm);
         REQUIRE(RelMaxDiff(dtr, dtr_ref) < tol);
         REQUIRE(RelMaxDiff(dp, dp_ref) < tol);
         REQUIRE(RelMaxDiff(dq, dq_ref) < tol);
      }
   }
}

TEST_CASE("Darcy batched local algebra under a device", "[DebugDevice]")
{
   using namespace mixed_system_alias;
   using LFM = MixedSystemHybridization::LocalFactorMode;

   Vector tr_ref, pot_ref, q_ref, tr_bat, pot_bat, q_bat;
   Solve(true, tr_ref, pot_ref, LFM::Serial, &q_ref);
   Solve(true, tr_bat, pot_bat, LFM::Batched, &q_bat);

   // There is something to get wrong.
   REQUIRE(tr_ref.Norml2() > 1e-6);
   REQUIRE(pot_ref.Norml2() > 1e-6);
   REQUIRE(q_ref.Norml2() > 1e-6);

   REQUIRE(tr_bat.Size() == tr_ref.Size());
   REQUIRE(pot_bat.Size() == pot_ref.Size());
   REQUIRE(q_bat.Size() == q_ref.Size());

   // Vector::Norml2() reads through Read(), whose default is on_dev = true,
   // so the three checks above left these DEVICE-valid; operator() below is a
   // host access and the debug backend mprotects the host pointer. Reading a
   // device-resident field on the host is exactly what this mode makes the
   // caller say out loud.
   tr_ref.HostRead(); tr_bat.HostRead();
   pot_ref.HostRead(); pot_bat.HostRead();
   q_ref.HostRead(); q_bat.HostRead();

   for (int i = 0; i < tr_ref.Size(); i++)
   {
      REQUIRE(tr_bat(i) == tr_ref(i));
   }
   for (int i = 0; i < pot_ref.Size(); i++)
   {
      REQUIRE(pot_bat(i) == pot_ref(i));
   }
   for (int i = 0; i < q_ref.Size(); i++)
   {
      REQUIRE(q_bat(i) == q_ref(i));
   }
}

/**
 * @brief The linear route's per-element solves after a batched factorisation.
 *
 * ComputeH()'s fully batched branch leaves A's and D's factors where the
 * batched factorisation put them, so the per-element MultInv() in
 * ReduceRHS() and ComputeSolution() has to sync them itself. Within one
 * factor mode neither is reached after a batched factorisation; switching the
 * mode part way through is how a caller gets there. Falsified per section:
 * with that routine's own sync removed, each faults under Device("debug").
 * The NPC legs' twin is in "The NPC legs leave their outputs on the device".
 */
TEST_CASE("The linear route's per-element solves after a batched "
          "factorisation under a device", "[DebugDevice]")
{
   using namespace mixed_system_alias;
   using LFM = MixedSystemHybridization::LocalFactorMode;

   int serial_after = 0;
   SECTION("ReduceRHS()") { serial_after = 1; }
   SECTION("ComputeSolution()") { serial_after = 2; }
   CAPTURE(serial_after);

   Vector tr_ref, pot_ref, q_ref, tr, pot, q;
   Solve(true, tr_ref, pot_ref, LFM::Serial, &q_ref);
   Solve(true, tr, pot, LFM::Batched, &q, serial_after);

   const auto check = [](Vector &a, const Vector &ref)
   {
      REQUIRE(a.Size() == ref.Size());
      REQUIRE(a.CheckFinite() == 0);
      REQUIRE(ref.Normlinf() > 1e-6);
      a -= ref;
      REQUIRE(a.Normlinf() < 1e-12 * ref.Normlinf());
   };
   check(tr, tr_ref);
   check(pot, pot_ref);
   check(q, q_ref);
}

/**
 * @brief The same, on the NPC route, in both gradient modes.
 *
 * The linear case above reaches ReduceRHS() and ComputeSolution(). A
 * NONLINEAR problem never reaches either -- NPCEnabled() short-circuits
 * ReduceRHS() -- so NPCReduce()'s gather and NPCRecover()'s scatter, which
 * are the other two kernels LocalFactorMode::Batched installs, have no
 * coverage under a Device without this.
 *
 * GradientMode::MatrixFree is the half that matters most, and it is here
 * because a claim about it turned out to be wrong. ComputeHMode::
 * GradientFactorOnly has no face loop, so it looked like the one end of this
 * chain with nothing to read back -- and ComputeH() was written to skip the
 * host sync there on that reasoning. But the apply that follows,
 * MultNL(GradMult), calls the PER-ELEMENT MultInv(), which reads Af_data,
 * Bf_data and the pivots through raw pointers. Reading the code said so;
 * running this said so louder, since the debug backend mprotects a host
 * pointer whose device copy is the valid one and the case segfaults outright.
 * There is no device-resident end here yet, and this is what keeps that
 * honest.
 */
TEST_CASE("Darcy batched local algebra under a device on the NPC route",
          "[DebugDevice]")
{
   using namespace mixed_system_alias;
   using LFM = MixedSystemHybridization::LocalFactorMode;
   using GM = MixedSystemHybridization::GradientMode;

   const GM gmode = GENERATE(GM::Assembled, GM::MatrixFree);

   Vector q_ref, p_ref, tr_ref, q_bat, p_bat, tr_bat;
   NPCStep(LFM::Serial, gmode, q_ref, p_ref, tr_ref);
   NPCStep(LFM::Batched, gmode, q_bat, p_bat, tr_bat);

   REQUIRE(tr_ref.Norml2() > 1e-6);
   REQUIRE(p_ref.Norml2() > 1e-6);
   REQUIRE(q_ref.Norml2() > 1e-6);

   tr_ref.HostRead(); tr_bat.HostRead();
   p_ref.HostRead(); p_bat.HostRead();
   q_ref.HostRead(); q_bat.HostRead();

   REQUIRE(tr_bat.Size() == tr_ref.Size());
   for (int i = 0; i < tr_ref.Size(); i++) { REQUIRE(tr_bat(i) == tr_ref(i)); }
   for (int i = 0; i < p_ref.Size(); i++) { REQUIRE(p_bat(i) == p_ref(i)); }
   for (int i = 0; i < q_ref.Size(); i++) { REQUIRE(q_bat(i) == q_ref(i)); }
}

/**
 * @brief Under a Device the NPC legs leave their outputs on the device, in
 * both overloads.
 *
 * The case above compares answers, and an answer cannot show WHERE it was
 * computed: before CanBatchNPCTraversal() the batched NPCReduce() read its
 * element solves back with HostRead() and ran the face loop on the host, so
 * its output was host-valid and just as right. What changed is residency,
 * so residency is what is asserted -- the Memory flags of the outputs, which
 * the host route sets and the kernel route does not. Falsified: with the
 * kernel route declined inside the four entry points (and the predicate left
 * saying yes), both sections fail at their first HostIsValid(), on b_tr.
 *
 * Under Device("debug") a raw host access to device-valid memory faults, so
 * the same run also says no kernel-route step reads a device array through
 * GetData().
 */
TEST_CASE("The NPC legs leave their outputs on the device", "[DebugDevice]")
{
   using namespace mixed_system_alias;
   using LFM = MixedSystemHybridization::LocalFactorMode;

   const int n = 4, order = 1, dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, false,
                                     0.8, 1.2);
   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   MixedSystemForm mixed_system(&Vh, &Wh);
   ConstantCoefficient one(1.0);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   mixed_system.GetFluxDivForm()->AddDomainIntegrator(
      new VectorDivergenceIntegrator());
   mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
   Mnl_p->AddDomainIntegrator(new SquareSource(5.0));
   Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
   Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->SetLocalFactorMode(LFM::Batched);
   dh->EnableNPC();
   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;
   dh->SetEssentialBC(all);
   mixed_system.Assemble();
   mixed_system.Finalize();

   const Array<int> &offs = mixed_system.GetOffsets();
   BlockVector b(offs), x(offs), r(offs);
   b = 0.0;
   x = 0.5;
   Vector x_tr(Mh.GetVSize()), r_tr;
   x_tr = 0.25;
   dh->NPCResidual(b, x, x_tr, r, r_tr);
   dh->NPCGradient(x, x_tr);
   REQUIRE(dh->CanBatchNPCTraversal());

   // Patterned legs' inputs, not the residual: at this state the residual's
   // reduction is round-off, which would make "something was left on the
   // device" vacuous. Written on the host, so the legs must take them up.
   for (int i = 0; i < r.Size(); i++) { r(i) = std::sin(0.37*i) + 0.2; }
   for (int i = 0; i < r_tr.Size(); i++) { r_tr(i) = std::cos(0.23*i); }
   Vector dtr(x_tr.Size());
   for (int i = 0; i < dtr.Size(); i++) { dtr(i) = std::sin(0.53*i) + 0.1; }

   SECTION("One column")
   {
      Vector b_tr;
      BlockVector dx(offs);
      dh->NPCReduce(r, r_tr, b_tr);
      dh->NPCRecover(r, dtr, dx);
      REQUIRE_FALSE(b_tr.GetMemory().HostIsValid());
      REQUIRE_FALSE(dx.GetMemory().HostIsValid());
      // And there was something there to leave on the device.
      REQUIRE(b_tr.Normlinf() > 1e-6);
      REQUIRE(dx.Normlinf() > 1e-6);
   }

   SECTION("Several columns")
   {
      const int ncols = 3;
      std::vector<Vector> b_tr(ncols);
      std::vector<BlockVector> dx(ncols);
      Array<const BlockVector *> r_ptr(ncols);
      Array<const Vector *> rt_ptr(ncols), dtr_ptr(ncols);
      Array<Vector *> b_ptr(ncols);
      Array<BlockVector *> dx_ptr(ncols);
      for (int j = 0; j < ncols; j++)
      {
         dx[j].Update(offs);
         r_ptr[j] = &r;
         rt_ptr[j] = &r_tr;
         dtr_ptr[j] = &dtr;
         b_ptr[j] = &b_tr[j];
         dx_ptr[j] = &dx[j];
      }
      dh->NPCReduce(r_ptr, rt_ptr, b_ptr);
      dh->NPCRecover(r_ptr, dtr_ptr, dx_ptr);
      for (int j = 0; j < ncols; j++)
      {
         CAPTURE(j);
         REQUIRE_FALSE(b_tr[j].GetMemory().HostIsValid());
         REQUIRE_FALSE(dx[j].GetMemory().HostIsValid());
         REQUIRE(b_tr[j].Normlinf() > 1e-6);
      }
   }

   SECTION("A host reader after the legs")
   {
      // The face kernels read Ct, E and G on the device, and the debug
      // backend protects the host page of anything a kernel has read.
      // ReconstructTotalFlux() reads Ct raw on the host, through
      // GetCtFaceMatrix(), after the solve. Reported by meq as a SIGABRT in
      // DenseMatrix::MultTranspose() under LocalFactorMode::Batched; under
      // CUDA the host copy is still current, so this fault is the only
      // symptom, and it is what this section is for.
      RT_FECollection ut_coll(order, dim);
      FiniteElementSpace fes_ut(&mesh, &ut_coll);
      MixedSystemHybridization::total_flux_sys_fun fx =
         [](ElementTransformation &, const Vector &u, const Vector &,
      Vector &t) { t = u; };
      GridFunction ut_ref(&fes_ut), ut(&fes_ut);
      dh->ReconstructTotalFlux(x, x_tr, fx, ut_ref);

      Vector b_tr;
      BlockVector dx(offs);
      dh->NPCReduce(r, r_tr, b_tr);
      dh->NPCRecover(r, dtr, dx);

      dh->ReconstructTotalFlux(x, x_tr, fx, ut);
      REQUIRE(ut.CheckFinite() == 0);
      REQUIRE(ut_ref.Normlinf() > 1e-6);
      ut -= ut_ref;
      REQUIRE(ut.Normlinf() == 0.0);
   }

   SECTION("The per-element legs after a batched gradient")
   {
      // ComputeH() after the batched gradient leaves A's and D's factors on
      // the device (meq: 24 MB of a run's 38 MB down was that readback), so
      // the per-element MultInv() and MultInvBlocked() have to sync them for
      // themselves. Within one factor mode they are never reached after a
      // batched gradient; switching the mode without a new gradient is how
      // a caller gets there. One leg per section, each on its own gradient:
      // the first per-element leg's sync leaves the factors host-readable,
      // so a second leg in the same run would pass without its own.
      // Falsified per section: with that leg's sync removed, each faults in
      // LUFactors under Device("debug").
      const int ncols = 2;
      // 0 and 1 are the one-column NPCReduce() and NPCRecover(), 2 and 3 the
      // blocked ones; @a out gets one Vector per column.
      auto run_leg = [&](int which, std::vector<Vector> &out)
      {
         const int nc = (which < 2) ? 1 : ncols;
         std::vector<Vector> b_tr(nc);
         std::vector<BlockVector> dx(nc);
         Array<const BlockVector *> r_ptr(nc);
         Array<const Vector *> rt_ptr(nc), dtr_ptr(nc);
         Array<Vector *> b_ptr(nc);
         Array<BlockVector *> dx_ptr(nc);
         for (int j = 0; j < nc; j++)
         {
            dx[j].Update(offs);
            r_ptr[j] = &r;
            rt_ptr[j] = &r_tr;
            dtr_ptr[j] = &dtr;
            b_ptr[j] = &b_tr[j];
            dx_ptr[j] = &dx[j];
         }
         switch (which)
         {
            case 0: dh->NPCReduce(r, r_tr, b_tr[0]); break;
            case 1: dh->NPCRecover(r, dtr, dx[0]); break;
            case 2: dh->NPCReduce(r_ptr, rt_ptr, b_ptr); break;
            case 3: dh->NPCRecover(r_ptr, dtr_ptr, dx_ptr); break;
         }
         out.clear();
         for (int j = 0; j < nc; j++)
         {
            if (which % 2 == 0) { out.push_back(b_tr[j]); }
            else { out.push_back(dx[j]); }
         }
      };

      int which = -1;
      SECTION("NPCReduce() one column") { which = 0; }
      SECTION("NPCRecover() one column") { which = 1; }
      SECTION("NPCReduce() several columns") { which = 2; }
      SECTION("NPCRecover() several columns") { which = 3; }
      CAPTURE(which);

      std::vector<Vector> bat, ser;
      run_leg(which, bat);
      dh->SetLocalFactorMode(LFM::Serial);
      REQUIRE_FALSE(dh->CanBatchLocalSolve());
      REQUIRE_FALSE(dh->CanBatchNPCTraversal());
      run_leg(which, ser);

      REQUIRE(ser.size() == bat.size());
      for (size_t j = 0; j < ser.size(); j++)
      {
         CAPTURE(j);
         REQUIRE(ser[j].CheckFinite() == 0);
         REQUIRE(bat[j].Normlinf() > 1e-6);
         ser[j] -= bat[j];
         REQUIRE(ser[j].Normlinf() < 1e-12 * bat[j].Normlinf());
      }
   }
}

/**
 * @brief AssemblyMode::Batched's face kernel under a Device gives the
 * per-face loop's answer, and its results reach the host code that follows.
 *
 * The kernel writes E, G, H and D on the device, and the very next loop --
 * the BOUNDARY face pass, which is not batched -- accumulates into D on the
 * host through DenseMatrix::operator+=. Nothing in the globbed test set can
 * see that: with no Device configured every one of those writes is a host
 * write and the ordering is invisible.
 *
 * It was not hypothetical. This mode had been unreachable for every caller in
 * the tree, so the first time it ran on a device was the first time anyone
 * looked: under Device("debug") it faulted inside AssemblePotMassMatrix(),
 * naming neither the array nor the routine that had left it there, and under
 * CUDA it did not fault at all -- it read a stale host buffer and returned an
 * answer 60% wrong. MixedSystemHybridization::AssemblePotFaceMatricesBatched()
 * ends with SyncLocalBlocksToHost() for that reason; remove it and this case
 * faults rather than fails, which is the debug backend doing its job.
 */
TEST_CASE("The batched HDG face kernel under a device", "[DebugDevice]")
{
   using namespace mixed_system_alias;
   using AM = MixedSystemHybridization::AssemblyMode;

   Vector q_ref, p_ref, tr_ref, q_bat, p_bat, tr_bat;
   bool taken_ref = true, taken_bat = false;
   FaceKernelStep(AM::Serial, q_ref, p_ref, tr_ref, taken_ref);
   FaceKernelStep(AM::Batched, q_bat, p_bat, tr_bat, taken_bat);

   // The kernel was actually taken. Two fallbacks would agree perfectly and
   // test nothing.
   REQUIRE_FALSE(taken_ref);
   REQUIRE(taken_bat);

   REQUIRE(tr_ref.Norml2() > 1e-6);
   REQUIRE(p_ref.Norml2() > 1e-6);
   REQUIRE(q_ref.Norml2() > 1e-6);

   tr_ref.HostRead(); tr_bat.HostRead();
   p_ref.HostRead(); p_bat.HostRead();
   q_ref.HostRead(); q_bat.HostRead();

   // Round-off and not bitwise: the kernel accumulates point by point where
   // the per-face route adds one element matrix. See
   // tests/unit/fem/test_mixed_system_batched_face.cpp, which measures the level.
   auto close = [](const Vector &a, const Vector &b)
   {
      REQUIRE(a.Size() == b.Size());
      Vector d(a);
      d -= b;
      REQUIRE(d.Normlinf() <= 1e-12 * std::max(a.Normlinf(), 1e-30));
   };
   close(tr_ref, tr_bat);
   close(p_ref, p_bat);
   close(q_ref, q_bat);
}

/**
 * @brief The same, on a SYSTEM -- a face constraint of vector dimension > 1.
 *
 * The vdim > 1 scatter writes one equation's diagonal sub-block per pass, at
 * row/column offset e*ND inside a block of leading dimension ND*neq, and it
 * reads the SAME per-face offset arrays as the scalar one. That is exactly
 * where the documented device hazard lives: Array<int>::Read() and
 * Vector::Read() default to on_dev = true, so E_offsets, H_offsets and
 * Df_offsets come back device-valid and the host loops that follow --
 * ComputeElementH() and the boundary pass, both through raw pointers -- index
 * them raw. Multiplying the block strides by neq does not change that, but it
 * does mean more of the block is written by a kernel and less of it by the
 * host, so a missing sync shows up in more entries rather than fewer.
 *
 * The correctness bar here is the same one the scalar case sets: the answer
 * the per-face host loop gives, with the kernel actually taken.
 */
TEST_CASE("The batched HDG face kernel under a device, vdim > 1",
          "[DebugDevice]")
{
   using namespace mixed_system_alias;
   using AM = MixedSystemHybridization::AssemblyMode;

   const int neq = 2;
   Vector q_ref, p_ref, tr_ref, q_bat, p_bat, tr_bat;
   bool taken_ref = true, taken_bat = false;
   FaceKernelStep(AM::Serial, q_ref, p_ref, tr_ref, taken_ref, neq);
   FaceKernelStep(AM::Batched, q_bat, p_bat, tr_bat, taken_bat, neq);

   REQUIRE_FALSE(taken_ref);
   REQUIRE(taken_bat);

   REQUIRE(tr_ref.Norml2() > 1e-6);
   REQUIRE(p_ref.Norml2() > 1e-6);
   REQUIRE(q_ref.Norml2() > 1e-6);

   tr_ref.HostRead(); tr_bat.HostRead();
   p_ref.HostRead(); p_bat.HostRead();
   q_ref.HostRead(); q_bat.HostRead();

   auto close = [](const Vector &a, const Vector &b)
   {
      REQUIRE(a.Size() == b.Size());
      Vector d(a);
      d -= b;
      REQUIRE(d.Normlinf() <= 1e-12 * std::max(a.Normlinf(), 1e-30));
   };
   close(tr_ref, tr_bat);
   close(p_ref, p_bat);
   close(q_ref, q_bat);
}

/**
 * @brief AssemblyMode::Batched's local-residual kernel under a Device gives
 * the per-element integrator's answer, and its result reaches the host loop
 * that consumes it.
 *
 * The kernel computes every element's flux row on the device; the element
 * loop in MultNL() then reads element el's slice on the HOST. Nothing in the
 * globbed test set can see the difference -- with no Device configured the
 * kernel's Write() and the loop's read are the same buffer. Under `debug`
 * they are not, which is exactly the hazard this file's face-kernel case
 * records: remove the HostRead() and this faults rather than fails.
 */
TEST_CASE("The batched HDG local residual under a device", "[DebugDevice]")
{
   using namespace mixed_system_alias;
   using AM = MixedSystemHybridization::AssemblyMode;

   const int order = GENERATE(1, 2);

   Vector q_ref, p_ref, tr_ref, q_bat, p_bat, tr_bat;
   bool taken_ref = true, taken_bat = false;
   LocalResidualStep(AM::Serial, order, q_ref, p_ref, tr_ref, taken_ref);
   LocalResidualStep(AM::Batched, order, q_bat, p_bat, tr_bat, taken_bat);

   // Two fallbacks agree perfectly and test nothing.
   REQUIRE_FALSE(taken_ref);
   REQUIRE(taken_bat);

   REQUIRE(tr_ref.Normlinf() > 1e-3);
   REQUIRE(p_ref.Normlinf() > 1e-3);
   REQUIRE(q_ref.Normlinf() > 1e-3);

   // Round-off and not bitwise, and the kernel is not why: AssemblyMode::
   // Batched switches the face, mass and divergence kernels on as well, and
   // those accumulate point by point. The bitwise pin on the residual kernel
   // alone is in tests/unit/fem/test_mixed_system_batched_residual.cpp.
   auto close = [](const Vector &a, const Vector &b)
   {
      REQUIRE(a.Size() == b.Size());
      Vector d(a);
      d -= b;
      REQUIRE(d.Normlinf() <= 1e-11 * std::max(a.Normlinf(), 1e-30));
   };
   close(tr_ref, tr_bat);
   close(p_ref, p_bat);
   close(q_ref, q_bat);
}

/**
 * @brief The batched BOUNDARY flux-mass pass under a Device gives the per-face
 * loop's answer, and it is the pass that found the hazard.
 *
 * MixedSystemForm::AssembleFluxMassBdrFaces() was the last assembly loop on the
 * hybridized path with no kernel. Batching it made this the SECOND kernel in
 * the flux mass group, and that is what nothing had been before: the element
 * pass hands hat_offsets, Af_f_offsets and hat_dofs_marker to a kernel, and
 * Array<int>::Read() defaults to on_dev = true, so they come back
 * DEVICE-valid while this pass's host half indexes them raw as
 * hat_offsets[e+1]. The first run of it under Device("debug") was a SIGSEGV
 * inside AssembleFluxMassBdrMatricesBatched() with an address and nothing
 * else; under CUDA it would have sized the blocks from stale memory. The three
 * HostRead() calls at the top of that routine are the fix, and removing them
 * makes this case fault rather than fail -- which is the debug backend doing
 * its job.
 *
 * Nothing in the globbed test set can see it: with no Device configured every
 * one of those reads is a host read and the ordering is invisible.
 *
 * **The general shape is worth more than the fix.** The offset arrays are
 * SHARED between the passes, so the second kernel of a chain has to host-read
 * whatever the first one made device-valid. Every kernel added after this one
 * inherits the same obligation.
 */
TEST_CASE("The batched boundary flux mass under a device", "[DebugDevice]")
{
   using namespace mixed_system_alias;
   using AM = MixedSystemHybridization::AssemblyMode;

   Vector q_ref, p_ref, tr_ref, q_bat, p_bat, tr_bat;
   bool taken_ref = true, taken_bat = false;
   BdrFluxStep(AM::Serial, q_ref, p_ref, tr_ref, taken_ref);
   BdrFluxStep(AM::Batched, q_bat, p_bat, tr_bat, taken_bat);

   // The kernel was actually taken. Two fallbacks would agree perfectly.
   REQUIRE_FALSE(taken_ref);
   REQUIRE(taken_bat);

   REQUIRE(tr_ref.Norml2() > 1e-6);
   REQUIRE(p_ref.Norml2() > 1e-6);
   REQUIRE(q_ref.Norml2() > 1e-6);

   tr_ref.HostRead(); tr_bat.HostRead();
   p_ref.HostRead(); p_bat.HostRead();
   q_ref.HostRead(); q_bat.HostRead();

   // Round-off and not bitwise, because switching AssemblyMode switches the
   // element mass, the divergence and the face kernels as well. The boundary
   // pass ON ITS OWN is bit-for-bit the loop -- one thread per element summing
   // that element's faces in the loop's order -- and that is measured in
   // tests/unit/fem/test_mixed_system_batched_bdrflux.cpp.
   auto close = [](const Vector &a, const Vector &b)
   {
      REQUIRE(a.Size() == b.Size());
      Vector d(a);
      d -= b;
      REQUIRE(d.Normlinf() <= 1e-12 * std::max(a.Normlinf(), 1e-30));
   };
   close(tr_ref, tr_bat);
   close(p_ref, p_bat);
   close(q_ref, q_bat);
}

/**
 * @brief Two gradients in a row are the same operator, under a Device.
 *
 * Not idempotence for its own sake. This is the one shape of defect a HOST
 * build structurally cannot see, and it hid two live instances at once. The
 * element loops write the local blocks D, E, G and H through RAW POINTERS,
 * which does not invalidate a device copy -- so once a kernel has left one
 * valid, a later kernel's ReadWrite() skips its upload and accumulates onto
 * the PREVIOUS pass's data. The FIRST pass is always right, which is exactly
 * why every other case in the tree passes: each takes one pass on a fresh
 * object, where no device copy exists yet.
 *
 * Two kernels reach those blocks by different routes and both were wrong.
 * Measured under Device("cuda") before the fix, |first - second| against
 * tolerances of 7.5e-12: AssemblyMode::Batched, through
 * AssembleNLFaceGradBatched(), 0.17 to 0.76; LocalFactorMode::Batched,
 * through ComputeElementsHBatched(), up to 3.8. The second needs neither
 * AssemblyMode nor that kernel, so a fix aimed at the first left it standing
 * -- the reason this case has two sections and each asserts that its own
 * lever is live rather than trusting the mode it set.
 *
 * What the two share is MixedSystemHybridization::SyncLocalBlocksToHost(), which
 * takes OWNERSHIP for the host rather than merely making the blocks
 * readable. Put its HostReadWrite() calls back to HostRead() and BOTH
 * sections fail at every order -- measured, 0.087 and 1.67 against a scale
 * of 3.25 at order 0, so 2.7% and 51% of the operator's own norm.
 */
static void TwoGradients(MixedSystemHybridization::AssemblyMode am,
                         MixedSystemHybridization::LocalFactorMode lfm,
                         MixedSystemHybridization::TraceAssemblyMode tam,
                         int order, Vector &first, Vector &second,
                         bool linear_face = false, Vector *applied = nullptr)
{
   const int n = 3, dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL);
   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   MixedSystemForm mixed_system(&Vh, &Wh);
   ConstantCoefficient one(1.0);
   BurgersFlux flux(dim);
   HDGFlux num_flux(flux, HDGFlux::HDGScheme::HDG_1);
   Array<int> ess_flux;

   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   mixed_system.GetFluxDivForm()->AddDomainIntegrator(
      new VectorDivergenceIntegrator());
   mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

   // A NONLINEAR interior-face constraint, which is what puts the face
   // gradient on the batchable route at all; a domain nonlinearity alone
   // leaves CanBatchNLFaceGrad() false.
   //
   // **@a linear_face is the opposite choice, and it is the only way to reach
   // the condensation cache from here.** CanCacheCondensation() refuses a
   // non-linear face constraint outright -- it rewrites E, G and H at every
   // gradient, and three of the products the cache holds are built from them
   // -- so the sections above run with the cache OFF however the modes are
   // set. With the face terms on the linear potential mass and the domain
   // non-linearity kept, the problem is LocalOpType::PotNL with a linear
   // constraint, which is the shape the cache exists for.
   NonlinearForm *Mnl_p = mixed_system.GetPotentialMassNonlinearForm();
   Mnl_p->AddDomainIntegrator(new HyperbolicFormIntegrator(num_flux, 0, -1.0));
   if (linear_face)
   {
      // Asked for ONLY here: GetPotentialMassForm() CONSTRUCTS the form, and
      // constructing it silences a face constraint placed on the non-linear
      // one.
      BilinearForm *M_p = mixed_system.GetPotentialMassForm();
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 0.5));
      M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 0.5));
   }
   else
   {
      Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 0.5));
      Mnl_p->AddInteriorFaceIntegrator(
         new HyperbolicFormIntegrator(num_flux, 0, -1.0));
      Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 0.5));
      Mnl_p->AddBdrFaceIntegrator(
         new HyperbolicFormIntegrator(num_flux, 0, -1.0));
   }

   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);

   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->SetAssemblyMode(am);
   dh->SetLocalFactorMode(lfm);
   dh->SetTraceAssemblyMode(tam);
   dh->EnableNPC();
   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;
   dh->SetEssentialBC(ess_bdr);
   mixed_system.Assemble();
   mixed_system.Finalize();

   // Each section proves its own lever, rather than trusting the mode it set.
   // Worth more than it looks: CanBatchTraceAssembly() once answered a
   // DIFFERENT question from the one ComputeH() asks, and two tests carrying
   // exactly this kind of guard passed against a kernel with a whole pass
   // deleted. The guard is only as good as the predicate.
   if (tam == MixedSystemHybridization::TraceAssemblyMode::Batched)
   {
      REQUIRE(dh->CanBatchTraceAssembly());
   }
   else if (am == MixedSystemHybridization::AssemblyMode::Batched)
   {
      REQUIRE_FALSE(dh->CanBatchTraceAssembly());
      REQUIRE(dh->CanBatchNLFaceGrad());
   }
   else
   {
      REQUIRE_FALSE(dh->CanBatchTraceAssembly());
      REQUIRE_FALSE(dh->CanBatchNLFaceGrad());
      REQUIRE(dh->CanBatchLocalFactor());
   }

   // The cache is the lever of the linear-face section and is off in every
   // other one, so both halves are asserted rather than assumed -- the guard
   // this file already carries for the three modes, applied to a fourth.
   REQUIRE(dh->CanCacheCondensation() == linear_face);

   BlockVector x(mixed_system.GetOffsets());
   Vector x_tr(Mh.GetVSize());
   for (int i = 0; i < x.Size(); i++)
   {
      x(i) = 0.4 + 0.6*std::sin(0.7*(i + 1) + 1.3)
             + 0.2*std::cos(0.31*i*i + 1);
   }
   for (int i = 0; i < x_tr.Size(); i++)
   {
      x_tr(i) = 0.4 + 0.6*std::sin(0.7*(i + 1) + 2.6)
                + 0.2*std::cos(0.31*i*i + 2);
   }

   for (int pass = 0; pass < 2; pass++)
   {
      Operator &S = dh->NPCGradient(x, x_tr);
      SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&S);
      REQUIRE(Sm != nullptr);

      // The batched CSR's PATTERN is copied on the device from the map's
      // device copy, so it never has a host copy to upload; see
      // BuildTraceHPattern(). A host pattern was uploaded on every
      // linearisation by the first kernel to read it -- HDGTraceDiagIdentity()
      // takes I and HDGTraceEliminateRows() J -- and that upload leaves BOTH
      // copies valid. So it is the HOST flag that tells the two apart: the
      // device one is set either way by the time the gradient returns.
      if (tam == MixedSystemHybridization::TraceAssemblyMode::Batched)
      {
         REQUIRE(Sm->GetMemoryI().DeviceIsValid());
         REQUIRE(Sm->GetMemoryJ().DeviceIsValid());
         REQUIRE_FALSE(Sm->GetMemoryI().HostIsValid());
         REQUIRE_FALSE(Sm->GetMemoryJ().HostIsValid());
      }
      if (applied && pass == 0)
      {
         Vector v(Sm->Width());
         for (int i = 0; i < v.Size(); i++) { v(i) = std::sin(0.37*i + 0.2); }
         applied->SetSize(Sm->Height());
         Sm->Mult(v, *applied);
         applied->HostRead();
      }

      Vector &out = pass ? second : first;
      out.SetSize(Sm->NumNonZeroElems());
      const real_t *d = Sm->HostReadData();
      for (int i = 0; i < out.Size(); i++) { out(i) = d[i]; }
   }
}

TEST_CASE("Two gradients in a row are the same operator under a device",
          "[DebugDevice]")
{
   using AM = MixedSystemHybridization::AssemblyMode;
   using LFM = MixedSystemHybridization::LocalFactorMode;
   using TAM = MixedSystemHybridization::TraceAssemblyMode;

   const int order = GENERATE(0, 1, 2);
   CAPTURE(order);

   Vector first, second;

   SECTION("AssemblyMode::Batched -- the face gradient kernel")
   {
      TwoGradients(AM::Batched, LFM::Serial, TAM::Serial, order, first,
                   second);
   }

   SECTION("LocalFactorMode::Batched -- the trace assembly kernels")
   {
      TwoGradients(AM::Serial, LFM::Batched, TAM::Serial, order, first,
                   second);
   }

   // The third lever, reaching the blocks by a third route: the CSR data
   // array, written by a kernel and read back at the end of ComputeH().
   //
   // **What this section does NOT do, checked rather than claimed.** It does
   // not discriminate HostReadWriteData() from HostReadData() there --
   // substituting the read passes at every order. It cannot: GetGradient()
   // does `Grad.reset()` and the pattern builder allocates a fresh matrix
   // every linearisation, so no device copy of that array survives to be
   // consumed stale, which is the second half the other two sections have and
   // this one has not. What it does assert is the same question those ask of
   // their own kernels -- two assemblies in a row are one operator -- for a
   // kernel whose staleness a host build could not see either way.
   //
   // **And the pattern, which is device-resident**, copied from the map on
   // the device rather than uploaded from a host copy every linearisation
   // (meq's measurement: 12 x 1.3 MB of J under ReducedGradient()). The
   // location is asserted in TwoGradients(); that the copy is the RIGHT
   // pattern is asserted here, by applying the gradient to one vector and
   // comparing with the Serial mode's matrix. The two list a row's columns
   // in different orders, so Mult() reassociates and the comparison carries
   // a floor.
   SECTION("TraceAssemblyMode::Batched -- the CSR fill")
   {
      Vector applied, ref, ref_first, ref_second;
      TwoGradients(AM::Serial, LFM::Serial, TAM::Batched, order, first,
                   second, false, &applied);
      TwoGradients(AM::Serial, LFM::Serial, TAM::Serial, order, ref_first,
                   ref_second, false, &ref);
      REQUIRE(applied.Size() == ref.Size());
      REQUIRE(ref.CheckFinite() == 0);
      REQUIRE(applied.CheckFinite() == 0);
      // Through HostRead() and on the host throughout: under
      // Device("debug") a device read re-protects the host pages of a vector
      // that has been on the device, so `ref(i)` after a device-side
      // Normlinf() faults however valid the host copy is.
      const real_t *a = applied.HostRead(), *r = ref.HostRead();
      real_t ref_scale = 0.0;
      for (int i = 0; i < ref.Size(); i++)
      {
         ref_scale = std::max(ref_scale, std::abs(r[i]));
      }
      REQUIRE(ref_scale > 1e-3);
      for (int i = 0; i < ref.Size(); i++)
      {
         REQUIRE(std::abs(a[i] - r[i]) <= 1e-12 * ref_scale);
      }
   }

   // **The condensation cache, which only this section can reach**, and the
   // property is the same one: the second gradient replays A^-1(-/+B^T), the
   // bracket, C A^-1 B^T + G and -C A^-1 C^T out of buffers a kernel wrote,
   // so it must produce the operator the first one computed. Under
   // Device("debug") it also answers the question a host build cannot: every
   // one of those buffers is written and read through whole-Vector
   // assignment and alias Memory views, so a raw host pointer into any of
   // them would fault here rather than quietly returning a stale page.
   SECTION("LocalFactorMode::Batched with the condensation cache live")
   {
      TwoGradients(AM::Serial, LFM::Batched, TAM::Serial, order, first,
                   second, true);
   }

   REQUIRE(first.Size() == second.Size());
   REQUIRE(first.Normlinf() > 1e-3);

   // An absolute floor against the operator's own scale, not a bare relative
   // bound -- this file's standing note that an equality test between two
   // routes must not compare round-off relatively. The two passes are the
   // same host arithmetic on the same data, so the margin is enormous: the
   // defect was 2% to 51% of the scale against the 1e-12 asked for here.
   const real_t scale = first.Normlinf();
   for (int i = 0; i < first.Size(); i++)
   {
      REQUIRE(std::abs(first(i) - second(i)) <= 1e-12 * scale);
   }
}

/** @brief Two NPC residuals through the WHOLE-LOOP batched route, then a
    gradient, in the two shapes LinearResidualBatched() admits.

    @a mass_on_nlform puts the flux and potential mass on the NONLINEAR forms
    instead of the bilinear ones. Every integrator in them is still a
    BilinearFormIntegrator, which is what HDGIntegratorIsLinear() admits and
    what makes ResidualCache::Au_all / Dp_all stand in for A and D; the
    HDGDiffusionIntegrator face terms stay on the potential mass BILINEAR form
    either way, because c_bfi_p is a hard requirement of the predicate.

    Two residuals and not one: the first builds the ResidualCache -- the face
    gathers, and the once-assembled Au/Dp -- and the second takes the cached
    path. They are the same host arithmetic on the same data, so they are
    compared BITWISE.

    The gradient afterwards is the point of the case rather than an extra
    check. MultNL() opens with SyncLocalBlocksToHost(), which does NOT name
    Af_lin_data, and the gradient pass then reaches the local blocks through
    raw host pointers; so this is a host raw reader arriving at the arrays a
    kernel has just touched. */
static void WholeLoopResidualStep(bool mass_on_nlform, int order,
                                  Vector &first, Vector &second,
                                  Vector &grad_action, bool &can_batch)
{
   const int n = 4, dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, false,
                                     0.8, 1.2);
   L2_FECollection u_coll(order, dim, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);

   MixedSystemForm mixed_system(&Vh, &Wh);
   ConstantCoefficient one(1.0);

   if (mass_on_nlform)
   {
      mixed_system.GetFluxMassNonlinearForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));
      mixed_system.GetPotentialMassNonlinearForm()->AddDomainIntegrator(
         new MassIntegrator(one));
   }
   else
   {
      mixed_system.GetFluxMassForm()->AddDomainIntegrator(
         new VectorMassIntegrator(one));
   }

   mixed_system.GetFluxDivForm()->AddDomainIntegrator(
      new VectorDivergenceIntegrator());
   mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));

   BilinearForm *M_p = mixed_system.GetPotentialMassForm();
   M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));
   M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(one, 1.0));

   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->EnableNPC();
   Array<int> all(mesh.bdr_attributes.Max());
   all = 1;
   dh->SetEssentialBC(all);

   mixed_system.Assemble();
   mixed_system.Finalize();

   // A route nothing takes tests nothing, and this predicate IS the routine's
   // own first line -- LinearResidualBatched() returns false on it.
   can_batch = dh->CanBatchLinearResidual();

   BlockVector b(mixed_system.GetOffsets()), x(mixed_system.GetOffsets());
   b.HostWrite();
   for (int i = 0; i < b.Size(); i++)
   {
      b(i) = 0.3 * std::cos(0.37 * i + 0.9);
   }
   x.HostWrite();
   for (int i = 0; i < x.Size(); i++)
   {
      x(i) = std::sin(0.71 * i + 0.5) + 0.5 * std::cos(0.113 * i);
   }
   Vector x_tr(Mh.GetVSize());
   x_tr.HostWrite();
   for (int i = 0; i < x_tr.Size(); i++)
   {
      x_tr(i) = std::sin(0.71 * i + 2.1) + 0.5 * std::cos(0.113 * i);
   }

   BlockVector r(mixed_system.GetOffsets());
   Vector r_tr;
   for (int pass = 0; pass < 2; pass++)
   {
      dh->NPCResidual(b, x, x_tr, r, r_tr);
      Vector &out = pass ? second : first;
      out.SetSize(r.Size() + r_tr.Size());
      out.HostWrite();
      const real_t *rd = r.HostRead(), *td = r_tr.HostRead();
      for (int i = 0; i < r.Size(); i++) { out(i) = rd[i]; }
      for (int i = 0; i < r_tr.Size(); i++) { out(r.Size() + i) = td[i]; }
   }

   // The gradient immediately after, with no rebuild in between: this is the
   // raw host reader arriving at blocks the kernels above have read through
   // BatchedLinAlg.
   Operator &S = dh->NPCGradient(x, x_tr);
   SparseMatrix *Sm = dynamic_cast<SparseMatrix*>(&S);
   REQUIRE(Sm != nullptr);
   REQUIRE(Sm->NumNonZeroElems() > 0);

   Vector v(Sm->Width());
   v.HostWrite();
   for (int i = 0; i < v.Size(); i++)
   {
      v(i) = 0.4 + 0.6 * std::sin(0.29 * i + 1.7);
   }
   grad_action.SetSize(Sm->Height());
   grad_action = 0.0;
   v.HostRead();
   grad_action.HostReadWrite();
   Sm->Mult(v, grad_action);
   grad_action.HostRead();
}

/**
 * @brief The WHOLE-LOOP batched NPC residual under a Device, and a gradient
 * straight after it.
 *
 * LinearResidualBatched() replaces MultNL(AtFields)'s element loop outright,
 * and it is the FIRST route to hand Af_lin_data, Bf_data and Df_lin_data to
 * BatchedLinAlg at all -- so it is the first that COULD leave them
 * device-valid, which is the premise the last paragraph withdraws. Every other
 * consumer of those three reaches them through RAW HOST POINTERS which
 * neither sync nor invalidate: LocalNLOperator::AddMultA() / AddGradA() and
 * ConstructGrad()'s DenseMatrix view over &Af_lin_data[Af_offsets[el]]. And
 * Af_lin_data is the one of the three that SyncLocalBlocksToHost() does NOT
 * name, while Df_lin_data and Bf_data are both in its list.
 *
 * So the case exists to make the debug backend answer that omission, rather
 * than the argument that Memory::Read() leaves the host copy valid. It takes
 * two residuals -- the ResidualCache's build path and then its cached path --
 * and a gradient straight afterwards, which is what puts a host raw reader at
 * the same arrays right after a kernel has touched them.
 *
 * The two sections are the two shapes the predicate admits and they differ in
 * WHICH array is at risk:
 *
 *  - mass on the BILINEAR forms: A_empty is false, Finalize() swaps the
 *    assembled flux mass into Af_lin_data, and it is Af_lin_data that
 *    BatchedLinAlg::Mult() reads. This is the section the question is about.
 *  - mass on the NONLINEAR forms: every integrator in them is still bilinear,
 *    so HDGIntegratorIsLinear() admits them and ResidualCache::Au_all /
 *    Dp_all are assembled once and stand in for A and D. A_empty is true
 *    there, so Af_lin_data is EMPTY and this section says nothing about it --
 *    it covers the other two block stores instead.
 *
 * **What this case does NOT discriminate, measured rather than claimed.** It
 * passes, and adding Af_lin_data to SyncLocalBlocksToHost() cannot be shown
 * from here to change anything -- for a reason that is NOT the one usually
 * given, which is that Memory::Read() leaves the host copy valid. Under
 * Device("debug") a device Read() does not leave the host READABLE: it goes
 * through MemoryManager::GetDevicePtr(), which protects the host page
 * unconditionally, and a raw read after it aborts in MmuError. Measured on an
 * Array<real_t> in twenty lines: Array::Read() gives host_valid=1
 * device_valid=1 and the next `A[0]` aborts.
 *
 * What saves this route is that it never touches those arrays directly. Every
 * block goes in as a DenseTensor built with `own_mem = false`, which is
 * Memory::MakeAlias(), and the alias device path --
 * MemoryManager::GetAliasDevicePtr() -- calls AliasUnprotect() on the host and
 * updates only the ALIAS's flags. Same probe, same array, through the tensor:
 * the base Memory stays host_valid=1 device_valid=0 and the raw read returns
 * the right value. Nothing here Sync()s the alias flags back, and nothing
 * writes Af_lin_data after Finalize(), so there is no stale device copy to
 * find. That argument covers Bf_data and Df_lin_data equally; they are in the
 * sync list because OTHER routines reach them through kernels that do Sync().
 *
 * The raw host readers of Af_lin_data are additionally unreachable on this
 * route, counted under gdb rather than reasoned about: LocalNLOperator::
 * AddMultA()/AddGradA() are called 0 times (they live in LocalResidual(),
 * inside the very element loop this route replaces), and ConstructGrad()'s
 * `&Af_lin_data[Af_offsets[el]]` view needs `!ad_done`, while
 * CopyLinearGradBlocks() returns 1 on the bilinear section (so ad_done, and
 * its own read of Af_lin_data is a syncing HostRead()) and 0 on the nonlinear
 * one, where m_nlfi_u supplies the block instead.
 *
 * Nothing in the globbed test set can see any of this: with no Device
 * configured every one of those reads is a host read and the ordering is
 * invisible.
 */
TEST_CASE("The whole-loop batched NPC residual under a device",
          "[DebugDevice]")
{
   const int order = GENERATE(1, 2);
   CAPTURE(order);

   Vector first, second, grad_action;
   bool can_batch = false;

   SECTION("mass on the bilinear forms -- Af_lin_data carries A")
   {
      WholeLoopResidualStep(false, order, first, second, grad_action,
                            can_batch);
   }

   SECTION("mass on the nonlinear forms -- ResidualCache::Au_all / Dp_all")
   {
      WholeLoopResidualStep(true, order, first, second, grad_action,
                            can_batch);
   }

   // The route was actually taken. Without this the case is a comparison of
   // the element loop with itself, which is this file's standing lesson.
   REQUIRE(can_batch);

   // A residual of zero would agree with itself bitwise and prove nothing.
   REQUIRE(first.Normlinf() > 1e-3);
   REQUIRE(grad_action.Normlinf() > 1e-3);

   // Bitwise, because the two passes are the same host arithmetic on the same
   // data and the only difference between them is whether the face blocks
   // were gathered on this call or the previous one. Anything a stale device
   // copy did to those blocks would show up here.
   REQUIRE(first.Size() == second.Size());
   for (int i = 0; i < first.Size(); i++)
   {
      REQUIRE(first(i) == second(i));
   }
}

/** The DEVICE half of the pair, over the same helper as
    "The plain NPC path solves an exact polynomial" in
    tests/unit/fem/test_mixed_system_plain_npc.cpp. This binary configures
    Device("debug"), that one configures nothing, and the helper is shared, so
    the two runs differ in the Device and in nothing else.

    **What it is for.** meq's M-79 reports a whole NPC solve failing under an
    mfem::Device with every batched mode OFF -- zero Newton steps where four
    are needed, and a flux wrong by 4.006e-02 identically on three trace
    solvers, two of which never touch the device. Every other case in this
    file switches a batched mode on and compares two device-configured arms
    against each other, which cannot see a fault common to both. This one
    turns nothing on and checks an answer that is known in advance.

    Distinct name from its twin, deliberately: Catch2 refuses duplicates, and
    this tree has already paid once for two same-named cases over one helper. */
TEST_CASE("The plain NPC path solves an exact polynomial under a device",
          "[DebugDevice]")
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
   // FIRST: Norml2() cannot see a NaN, so every norm below is worthless
   // until this passes. An all-NaN vector reports a norm of zero.
   REQUIRE(r.nonfinite == 0);

   REQUIRE(r.datum > 0.1);

   // meq's symptom, stated as an assertion: a Newton told its residual is
   // already zero takes no steps.
   REQUIRE(r.r0_fields > 1e-3);
   REQUIRE(r.r0_trace > 1e-3);
   REQUIRE(r.step > 1e-3);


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
TEST_CASE("The NPC operator drives a Newton to the exact polynomial under a device",
          "[DebugDevice]")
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

/** @brief HDGPostprocessBlocks::Apply() with element state ON THE DEVICE.

    Apply()'s contract is that the CALLER supplies the element flux and
    potential and receives `gamma`, and its doxygen invites a threaded element
    loop to drive it. It used to reach all three through Vector::GetData(), a
    raw host pointer that neither syncs a device-resident buffer down nor
    invalidates the device copy of one it writes.

    **The shipped caller could not see it.** HDGPotentialPostprocessor::
    Compute() fills its element vectors with Vector::GetSubVector(), whose
    `use_dev` is taken from the DESTINATION and the dof array, so a host-flagged
    destination forces Read(false) -- a HostRead() of the grid function -- and
    everything downstream is host-valid by luck rather than by discipline.
    Measured: Compute() returns 2.0e-15 under Device("debug") with the defect
    fully present. So the case has to drive Apply() directly, which is also the
    only way a threaded or offloaded caller would reach it.

    All three directions are exercised: `u_l` and `p_l` are left device-valid
    by a Read(), and `gamma` by a Write(), before Apply() is called. Under this
    backend a raw touch of any of them is an MmuError with a backtrace; under
    CUDA it is a stale number. The answer is arithmetic rather than a second
    run of the same code -- `q = -grad p` with `p` linear and `iK` the
    identity, so the local Neumann problem has `u* = p` exactly, in the
    enriched space and on any mesh. */
TEST_CASE("HDG postprocessing blocks take element state from the device",
          "[DebugDevice]")
{
   const int dim = 2;
   const int order = GENERATE(1, 2);
   const Element::Type geom =
      GENERATE(Element::QUADRILATERAL, Element::TRIANGLE);
   CAPTURE(order, geom == Element::TRIANGLE);

   Mesh mesh = Mesh::MakeCartesian2D(2, 2, geom);

   auto pfun = [](const Vector &x) { return x(0) + 2.0 * x(1); };
   // q = -grad p, so iK = I leaves the local problem reading (grad u*, grad v)
   // = (grad p, grad v). Both are in their spaces exactly at every order here.
   auto qfun = [](const Vector &, Vector &v) { v(0) = -1.0; v(1) = -2.0; };

   L2_FECollection p_coll(order, dim), q_coll(order, dim),
                   s_coll(order + 1, dim);
   FiniteElementSpace fes_p(&mesh, &p_coll, 1);
   FiniteElementSpace fes_q(&mesh, &q_coll, dim);   // scalar range: vdim = dim
   FiniteElementSpace fes_s(&mesh, &s_coll, 1);

   GridFunction p(&fes_p), q(&fes_q);
   FunctionCoefficient pex(pfun);
   VectorFunctionCoefficient qex(dim, qfun);
   p.ProjectCoefficient(pex);
   q.ProjectCoefficient(qex);

   HDGPostprocessBlocks blocks(fes_q, fes_p, fes_s);
   blocks.Assemble();

   // Two arms differing ONLY in where the element state lives. The host arm is
   // the control: it says the exact-solution assertion below can be met at all,
   // so a device arm that misses it is the device and not the problem.
   GridFunction ps_host(&fes_s), ps_dev(&fes_s);
   for (int on_device = 0; on_device < 2; on_device++)
   {
      GridFunction &ps = on_device ? ps_dev : ps_host;
      ps = 0.0;
      for (int z = 0; z < mesh.GetNE(); z++)
      {
         // Fresh per element, and that is not tidiness. A device-flagged
         // gather or scatter leaves the DOF ARRAY device-valid too --
         // GetSubVector()/SetSubVector() take `use_dev` from the pair and
         // then Read() the dofs -- and FiniteElementSpace::GetElementDofs()
         // refills an Array<int> through a host copy with no HostWrite(). So
         // reusing one across elements aborts in the space, which is nothing
         // to do with what this case is about.
         Array<int> vd_q, vd_p, vd_s;
         fes_q.GetElementVDofs(z, vd_q);
         fes_p.GetElementVDofs(z, vd_p);
         fes_s.GetElementVDofs(z, vd_s);

         Vector u_l, p_l, gamma;
         q.GetSubVector(vd_q, u_l);
         p.GetSubVector(vd_p, p_l);
         gamma.SetSize(vd_s.Size());

         if (on_device)
         {
            u_l.UseDevice(true);
            p_l.UseDevice(true);
            gamma.UseDevice(true);
            // Device-valid, host page protected: exactly what an element loop
            // that had just run a kernel would hand in. All three directions
            // at once -- two reads and the write.
            u_l.Read();
            p_l.Read();
            gamma.Write();
         }

         blocks.Apply(z, u_l, p_l, gamma);
         ps.SetSubVector(vd_s, gamma);
      }
      // The scatter above ran on the device in the second arm, so ps is
      // device-valid; ComputeL2Error() reads element values on the host.
      ps.HostRead();
   }

   // u* = p exactly, so this is a statement about arithmetic and not about
   // another implementation.
   const int qo = 2 * (order + 1) + 4;
   const IntegrationRule *irs[Geometry::NumGeom];
   for (int i = 0; i < Geometry::NumGeom; i++) { irs[i] = &IntRules.Get(i, qo); }
   const real_t err_host = ps_host.ComputeL2Error(pex, irs);
   const real_t err_dev = ps_dev.ComputeL2Error(pex, irs);
   CAPTURE(err_host, err_dev);
   REQUIRE(err_host < 1e-12);
   REQUIRE(err_dev < 1e-12);

   // And the two arms are the same numbers, not merely both small.
   Vector diff(ps_dev);
   diff -= ps_host;
   REQUIRE(diff.Normlinf() == MFEM_Approx(0.0));
}


#endif // _WIN32

/** The operator and the legs under Device("debug"). See
    mixed_system_plain_npc::NonlinearNewton() for what this catches and why the
    affine case above cannot: meq's MixedSystemNPCOperator report, a Jacobian
    assembled at a state the operator's own copy did not hold. */
TEST_CASE("The NPC operator and the NPC legs take the same Newton steps under a device",
          "[DebugDevice]")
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
   REQUIRE(r.its_legs >= 3);
   REQUIRE(r.converged_operator);
   REQUIRE(r.its_operator == r.its_legs);
   REQUIRE(r.first_step_operator ==
           MFEM_Approx(r.first_step_legs, 1e-10, 1e-10));
   REQUIRE(r.diff <= 1e-10 * r.scale);
}

/** meq's report: the caller-integrand NPC gradient faults under
    Device("debug") at NonlinearGradientFinish()'s `Df_data += Df_lin_data`.
    See mixed_system_plain_npc::CallerGradient(). */
TEST_CASE("The caller-integrand NPC gradient under a device", "[DebugDevice]")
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

/** meq's fully batched route -- caller integrand for the residual and the
    gradient, LocalFactorMode::Batched, the blocked MixedSystemNPCSolver -- over
    several steps on one hybridization, against the element loop.

    **What it guards.** SyncLocalBlocksToHost() now takes over only what the
    host code after it writes, MultNL() skips a GradAtFields pass that would
    write nothing, and the residual's and the recover's destinations are
    zeroed through their blocks on the device. Each of those leaves a device
    copy VALID that used to be invalidated, so each would hand a later kernel
    a stale block if the reasoning behind it were wrong -- and only from the
    second step on, which no single-pass case sees. CallerGradient() compares
    the gradient; this compares what is solved with it. */
TEST_CASE("The caller-integrand NPC route solves what the element loop solves "
          "under a device", "[DebugDevice]")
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

/** AddNextGradientCorrection() under a device. After the batched gradient D
    is valid on the device only, so the correction is a kernel there. A host
    write would read a stale page; a whole-array move would be a transfer per
    step. The host twin is in test_mixed_system_plain_npc.cpp. */
TEST_CASE("A queued gradient correction solves what the integrator's own fold "
          "solves under a device", "[DebugDevice]")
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
   REQUIRE(r.moved > 1e-4 * r.scale);
   REQUIRE(r.last_scale > 0.0);
   REQUIRE(r.last_loop == 0.0);
   REQUIRE(r.last_bat < 1e-10 * r.last_scale);
}

/** @brief The caller's face stabilization seam under Device("debug"): its
    tables, its state gather and its three contractions run as kernels on the
    debug device, so a host read of a device-written block faults here. The
    host twin, and what is compared, are in test_mixed_system_plain_npc.cpp. */
TEST_CASE("The caller's face stabilization reproduces the element loop under "
          "a device", "[DebugDevice]")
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

/** @brief The face blocks the seam writes on the device every gradient are
    fetched by the host readers that need them, not sent back after every
    gradient: MixedSystemHybridization::FaceBlocksToHost(). The seam's gradient in
    GradientMode::MatrixFree marks the empty trace rows from Ct, G and H on
    the host right after FaceStabGradFinish() wrote G and H on the device;
    with no sync that read faults here. Compared against the same problem's
    assembled gradient, applied to a vector, at two states on one
    hybridization each. */
TEST_CASE("The seam's matrix-free gradient reads its face blocks back under "
          "a device", "[DebugDevice]")
{
   using namespace mixed_system_plain_npc;
   const int order = GENERATE(1, 2);
   CAPTURE(order);
   const real_t c = 0.35, theta = 3.0;
   FollowingStab fa(theta, true), fm(theta, true);
   TauHDG A(4, order, Element::TRIANGLE, fa, c), M(4, order, Element::TRIANGLE,
                                                   fm, c);
   Vector x_tr0, x_tr0m;
   BlockVector b, bm;
   TauSetup(A, x_tr0, b, true);
   TauSetup(M, x_tr0m, bm, true);
   MixedSystemHybridization *da = A.mixed_system.GetHybridization();
   MixedSystemHybridization *dm = M.mixed_system.GetHybridization();
   dm->SetGradientMode(MixedSystemHybridization::GradientMode::MatrixFree);
   const TauCallable tau{0, theta, 1.0};
   auto g = [c] MFEM_HOST_DEVICE (int, int, real_t, real_t, real_t u)
   { return CallerDLaw(u, c); };

   real_t worst = 0.0, scale = 0.0;
   for (int k = 0; k < 2; k++)
   {
      BlockVector x(A.mixed_system.GetOffsets());
      for (int i = 0; i < x.Size(); i++)
      { x(i) = 1.0 + 0.5 * std::sin(0.71 * i + 0.5 + k) + 0.3 * std::cos(0.113 * i); }
      Vector x_tr(x_tr0);
      for (int i = 0; i < x_tr.Size(); i++)
      { x_tr(i) += 1.0 + 0.4 * std::sin(0.37 * i + 2.1 + k); }
      Operator &Sa = da->NPCGradient(x, x_tr, g, tau);
      Operator &Sm = dm->NPCGradient(x, x_tr, g, tau);
      REQUIRE(dm->CanBatchNonlinearGradient(true));
      Vector v(Sa.Width()), ya(Sa.Height()), ym(Sm.Height());
      for (int i = 0; i < v.Size(); i++) { v(i) = std::cos(0.53 * i + 0.2 + k); }
      Sa.Mult(v, ya);
      Sm.Mult(v, ym);
      ya.HostRead();
      ym.HostRead();
      REQUIRE(ym.CheckFinite() == 0);
      for (int i = 0; i < ya.Size(); i++)
      {
         worst = std::max(worst, std::abs(ym(i) - ya(i)));
         scale = std::max(scale, std::abs(ya(i)));
      }
   }
   CAPTURE(worst, scale);
   REQUIRE(scale > 1e-3);
   REQUIRE(worst <= 1e-10 * scale);
}

/// The column of meq's request (5) under Device("debug").
TEST_CASE("The face stabilization column is the residual's derivative under "
          "a device", "[DebugDevice]")
{
   const int order = GENERATE(1, 2);
   const mixed_system_plain_npc::TauColumnOutcome r =
      mixed_system_plain_npc::TauColumn(order, Element::TRIANGLE);
   CAPTURE(r.worst, r.scale);
   REQUIRE(r.took);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.scale > 1e-3);
   REQUIRE(r.worst <= 1e-11 * r.scale);
}

/// The per-element stabilization's gradient under Device("debug"); see
/// test_mixed_system_plain_npc.cpp.
TEST_CASE("A per-element stabilization's gradient gives the Newton step "
          "under a device", "[DebugDevice]")
{
   const int order = GENERATE(1, 2);
   const bool batched_factor = GENERATE(false, true);
   CAPTURE(order, batched_factor);
   const mixed_system_plain_npc::ElemTauOutcome r =
      mixed_system_plain_npc::ElemTau(order, Element::TRIANGLE, batched_factor);
   CAPTURE(r.took_res, r.took_grad, r.took_face, r.worst_r, r.scale_r,
           r.solve_res, r.err_with, r.err_without, r.worst_list, r.scale_g);
   REQUIRE(r.took_face);
   REQUIRE(r.took_res);
   REQUIRE(r.took_grad);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.scale_g > 0.1);
   REQUIRE(r.scale_r > 1e-3);
   REQUIRE(r.worst_r <= 1e-11 * r.scale_r);
   REQUIRE(r.solve_res <= 1e-10);
   REQUIRE(r.err_with <= 1e-7);
   REQUIRE(r.err_without >= 0.1);
   REQUIRE(r.worst_list == 0.0);
}

/// The reconstruction's tangent on the batched route under Device("debug");
/// see test_mixed_system_plain_npc.cpp.
TEST_CASE("The reconstruction's tangent meets its central difference under "
          "a device", "[DebugDevice]")
{
   const int order = GENERATE(1, 2);
   const bool refine = GENERATE(false, true);
   const real_t c2 = GENERATE(0.0, 0.3);
   CAPTURE(order, refine, c2);
   const mixed_system_plain_npc::TangentOutcome r =
      mixed_system_plain_npc::Tangent(order, Element::TRIANGLE, true, c2, refine);
   CAPTURE(r.took, r.err_state, r.scale_state, r.zero_worst, r.zero_scale);
   REQUIRE(r.nonfinite == 0);
   REQUIRE(r.took);
   REQUIRE(r.err_fd.size() == 2);
   for (size_t i = 0; i < r.err_fd.size(); i++)
   {
      CAPTURE(i, r.err_fd[i], r.spread[i], r.err_ctrl[i]);
      REQUIRE(r.err_fd[i] <= 1e-8);
      REQUIRE(r.err_fd[i] <= r.spread[i]);
      REQUIRE(r.err_ctrl[i] >= 0.1);
   }
   REQUIRE(r.scale_state > 1e-3);
   REQUIRE(r.err_state <= 1e-11 * r.scale_state);
   if (c2 == 0.0)
   {
      REQUIRE(r.zero_scale > 1e-3);
      REQUIRE(r.zero_worst <= 1e-11 * r.zero_scale);
   }
}

/// meq's request (4) under Device("debug"); see test_mixed_system_plain_npc.cpp.
TEST_CASE("The batched reconstruction takes a stabilization frozen as data "
          "under a device", "[DebugDevice]")
{
   const int order = GENERATE(1, 2);
   const mixed_system_plain_npc::TauReconOutcome r =
      mixed_system_plain_npc::TauRecon(order, Element::TRIANGLE);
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

/** @brief The LINEAR route's reduced matrix, assembled by @a tam, applied to
    one vector: non-NPC, no potential face term (which is what leaves H empty
    for TraceAssemblyMode::Batched to build), essential trace dofs on every
    boundary. The potential mass is what makes the local blocks invertible:
    without it H v is non-finite on both routes, with no device at all. @a took says whether the batched CSR was the route, asked
    before Finalize() since afterwards H exists and the predicate refuses. */
static void LinearTraceMatrixApplied(MixedSystemHybridization::TraceAssemblyMode
                                     tam,
                                     int order, Vector &Hv, bool &took)
{
   const int n = 3, dim = 2;
   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL);
   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   DG_Interface_FECollection t_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim), Wh(&mesh, &p_coll),
                      Mh(&mesh, &t_coll);
   MixedSystemForm mixed_system(&Vh, &Wh);
   ConstantCoefficient one(1.0);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   mixed_system.GetFluxDivForm()->AddDomainIntegrator(
      new VectorDivergenceIntegrator());
   mixed_system.GetFluxDivForm()->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   mixed_system.GetPotentialMassForm()->AddDomainIntegrator(new MassIntegrator(
                                                               one));
   Array<int> ess_flux;
   mixed_system.EnableHybridization(&Mh, new NormalTraceJumpIntegrator(),
                                    ess_flux);
   MixedSystemHybridization *dh = mixed_system.GetHybridization();
   dh->SetTraceAssemblyMode(tam);
   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;
   dh->SetEssentialBC(ess_bdr);
   mixed_system.Assemble();
   took = dh->CanBatchTraceAssembly();
   mixed_system.Finalize();

   SparseMatrix &H = dh->GetMatrix();
   Vector v(H.Width());
   for (int i = 0; i < v.Size(); i++) { v(i) = std::sin(0.37*i + 0.2); }
   Hv.SetSize(H.Height());
   H.Mult(v, Hv);
   Hv.HostRead();
}

/** TraceAssemblyMode::Batched leaves the linear matrix's values on the device,
    and EliminateTraceTrueDofs() then ran SparseMatrix::EliminateRowCol(),
    which indexes I, J and A raw on the host. Under Device("debug") that
    faulted in MmuError(); under CUDA it read a host page nothing had written,
    so the essential rows were never eliminated and the writes it made were
    lost behind a device copy still marked valid. Found while moving the
    gradient's pattern to the device for meq, whose route never reaches it:
    NPC returns from EliminateTraceTrueDofs() before the loop. */
TEST_CASE("The linear route's batched trace matrix keeps its essential rows "
          "under a device", "[DebugDevice]")
{
   using TAM = MixedSystemHybridization::TraceAssemblyMode;
   const int order = GENERATE(0, 1, 2);
   CAPTURE(order);
   Vector batched, serial;
   bool took_batched = false, took_serial = true;
   LinearTraceMatrixApplied(TAM::Batched, order, batched, took_batched);
   LinearTraceMatrixApplied(TAM::Serial, order, serial, took_serial);
   REQUIRE(took_batched);
   REQUIRE_FALSE(took_serial);
   REQUIRE(batched.Size() == serial.Size());
   REQUIRE(serial.CheckFinite() == 0);
   REQUIRE(batched.CheckFinite() == 0);
   // On the host through HostRead(); see the CSR-fill section of "Two
   // gradients in a row are the same operator under a device" for why.
   const real_t *b = batched.HostRead(), *s = serial.HostRead();
   real_t scale = 0.0;
   for (int i = 0; i < serial.Size(); i++)
   {
      scale = std::max(scale, std::abs(s[i]));
   }
   REQUIRE(scale > 1e-3);
   // The two list a row's columns in different orders, so Mult()
   // reassociates: a floor, not bitwise.
   for (int i = 0; i < serial.Size(); i++)
   {
      REQUIRE(std::abs(b[i] - s[i]) <= 1e-12 * scale);
   }
}

/**
 * @brief The batched reconstruction and the batched flux constraint under a
 * device, against the per-element routes, with every output read back only
 * through HostRead().
 *
 * Under Device("debug") a raw host access to device-valid memory faults, so
 * this is what checks the flags the new routes leave: C built by a kernel in
 * ConstructC() (MixedSystemHybridization::SetDefaultAssemblyMode(Batched) makes
 * Init() take it) and then read raw by the host loops that follow, and the
 * total flux and the three enriched fields the reconstruction kernels write.
 * The per-element reconstruction runs AFTER the batched one from the same
 * object, so it also reads a C that a kernel wrote.
 */
TEST_CASE("The batched reconstruction under a device", "[DebugDevice]")
{
   using AM = MixedSystemHybridization::AssemblyMode;
   const int order = GENERATE(1, 2);
   // meq's configuration as well: R the first component of the mesh's own
   // nodes, read by a GridFunctionCoefficient ON THE DEVICE, and a tau rule,
   // so that the one-sided face matrices, the element mass and the
   // constraint's normals all take their device weights and geometry -- and
   // the host code after them still finds what it reads.
   const bool meq = GENERATE(false, true);
   CAPTURE(order, meq);

   const AM saved = MixedSystemHybridization::GetDefaultAssemblyMode();
   MixedSystemHybridization::SetDefaultAssemblyMode(AM::Batched);

   Mesh mesh = Mesh::MakeCartesian2D(4, 3, Element::TRIANGLE, true, 1.0, 1.0);
   if (meq) { mesh.EnsureNodes(); }
   mesh.Transform([](const Vector &x, Vector &y)
   {
      y = x;
      y(0) += 0.1 * x(1) * x(1);
   });
   if (meq)
   {
      // R = 1 + x as a coordinate, so that both arms carry the same R.
      mesh.Transform([](const Vector &x, Vector &y) { y = x; y(0) += 1.0; });
   }
   const int dim = mesh.Dimension();
   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim), fes_p(&mesh, &p_coll);
   FunctionCoefficient R_fn([](const Vector &x) { return 1.0 + x(0); });
   GridFunctionCoefficient R_gf(mesh.GetNodes(), 1);
   Coefficient &R = meq ? (Coefficient&)R_gf : (Coefficient&)R_fn;
   HDGStabilizationRule rule;
   rule.c0 = 2.0;
   rule.coord = 0;
   rule.floor = 1.3;
   HDGRuleStabilization tau(rule);

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   auto *mass = new VectorMassIntegrator(R);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(mass);
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   Array<int> bdr(mesh.bdr_attributes.Max());
   bdr = 1;
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), bdr);
   auto *face_i = new HDGDiffusionIntegrator(R, 2.0);
   auto *face_b = new HDGDiffusionIntegrator(R, 2.0);
   if (meq)
   {
      face_i->SetStabilization(tau);
      face_b->SetStabilization(tau);
   }
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(face_i);
   mixed_system.GetPotentialMassForm()->AddBdrFaceIntegrator(face_b, bdr);
   REQUIRE(HDGFaceWeightsOnDevice(*face_i, fes_p) == meq);
   REQUIRE(HDGElementMassOnDevice(*mass, fes_u) == meq);

   Array<int> ess;
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   MixedSystemHybridization *h = mixed_system.GetHybridization();
   REQUIRE(h->CanBatchConstraintAssembly());
   h->SetEssentialBC(bdr);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x.Randomize(1);
   Vector X(fes_t.GetVSize());
   X.Randomize(2);

   GridFunction ut[2], u[2], p[2], tr[2];
   for (int arm = 0; arm < 2; arm++)
   {
      h->SetAssemblyMode(arm ? AM::Serial : AM::Batched);
      REQUIRE_NOTHROW(mixed_system.Reconstruct(x, X, ut[arm], u[arm], p[arm],
                                               tr[arm]));
      if (arm == 0)
      {
         REQUIRE(h->CanBatchReconstructTotalFlux(*ut[0].FESpace()));
         REQUIRE(mixed_system.CanBatchReconstruction(ut[0], u[0], p[0], tr[0]));
      }
   }
   MixedSystemHybridization::SetDefaultAssemblyMode(saved);

   auto same = [](const GridFunction &a, const GridFunction &b)
   {
      REQUIRE(a.Size() == b.Size());
      const real_t *pa = a.HostRead(), *pb = b.HostRead();
      real_t scale = 0.0, diff = 0.0;
      for (int i = 0; i < a.Size(); i++)
      {
         REQUIRE(std::isfinite(pa[i]));
         scale = std::max(scale, std::abs(pb[i]));
         diff = std::max(diff, std::abs(pa[i] - pb[i]));
      }
      CAPTURE(diff, scale);
      REQUIRE(scale > 0.0);
      REQUIRE(diff <= 1e-11 * scale);
   };
   same(ut[0], ut[1]);
   same(u[0], u[1]);
   same(p[0], p[1]);
   same(tr[0], tr[1]);
}

/**
 * @brief SetLocalRefinement() on the batched reconstruction under a device.
 *
 * The refined batched route forms its load again in double on the device
 * (two real_t parts), copies the local matrices out of the batched
 * factorisation's Memory through a view, and refines once with a residual
 * kernel. Under Device("debug") a stale page on any of them faults; the
 * answer must be the refined per-element route's.
 */
TEST_CASE("The refined batched reconstruction under a device", "[DebugDevice]")
{
   using AM = MixedSystemHybridization::AssemblyMode;
   const int order = GENERATE(1, 2);
   CAPTURE(order);

   const AM saved = MixedSystemHybridization::GetDefaultAssemblyMode();
   MixedSystemHybridization::SetDefaultAssemblyMode(AM::Batched);

   Mesh mesh = Mesh::MakeCartesian2D(4, 3, Element::TRIANGLE, true, 1.0, 1.0);
   mesh.Transform([](const Vector &x, Vector &y)
   {
      y = x;
      y(0) += 0.1 * x(1) * x(1);
   });
   const int dim = mesh.Dimension();
   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim), fes_p(&mesh, &p_coll);
   FunctionCoefficient R([](const Vector &x) { return 1.0 + x(0); });

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          R));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   Array<int> bdr(mesh.bdr_attributes.Max());
   bdr = 1;
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), bdr);
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(R, 2.0));
   mixed_system.GetPotentialMassForm()->AddBdrFaceIntegrator(
      new HDGDiffusionIntegrator(R, 2.0), bdr);

   Array<int> ess;
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   MixedSystemHybridization *h = mixed_system.GetHybridization();
   h->SetEssentialBC(bdr);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x.Randomize(1);
   Vector X(fes_t.GetVSize());
   X.Randomize(2);

   GridFunction ut[3], u[3], p[3], tr[3];
   // 0: batched, refined; 1: per element, refined; 2: batched, not.
   for (int arm = 0; arm < 3; arm++)
   {
      h->SetAssemblyMode(arm == 1 ? AM::Serial : AM::Batched);
      h->SetLocalRefinement(arm != 2);
      REQUIRE_NOTHROW(mixed_system.Reconstruct(x, X, ut[arm], u[arm], p[arm],
                                               tr[arm]));
      if (arm == 0)
      {
         REQUIRE(mixed_system.CanBatchReconstruction(ut[0], u[0], p[0], tr[0]));
      }
   }
   MixedSystemHybridization::SetDefaultAssemblyMode(saved);

   auto diff = [](const GridFunction &a, const GridFunction &b, real_t &scale)
   {
      REQUIRE(a.Size() == b.Size());
      const real_t *pa = a.HostRead(), *pb = b.HostRead();
      real_t d = 0.0;
      scale = 0.0;
      for (int i = 0; i < a.Size(); i++)
      {
         REQUIRE(std::isfinite(pa[i]));
         scale = std::max(scale, std::abs(pb[i]));
         d = std::max(d, std::abs(pa[i] - pb[i]));
      }
      REQUIRE(scale > 0.0);
      return d;
   };
   // The difference first and the scale after: the two operands of one
   // comparison are evaluated in no fixed order.
   real_t s = 0.0, d = 0.0;
   d = diff(u[0], u[1], s);
   CHECK(d <= 1e-11 * s);
   d = diff(p[0], p[1], s);
   CHECK(d <= 1e-11 * s);
   d = diff(tr[0], tr[1], s);
   CHECK(d <= 1e-11 * s);
   d = diff(p[0], p[2], s);
   CHECK(d <= 1e-11 * s);
   CHECK(d > 0.0);
}

/**
 * @brief MixedSystemReconstructionOperator's two kernels under a device.
 *
 * Mult() gathers the state through three pointers and writes only the listed
 * elements' entries; MultTranspose() zeroes its outputs on the device and
 * scatters a colour at a time. Under Device("debug") a stale page on any of
 * them faults. Mult() must reproduce ReconstructElements() on the list, and
 * MultTranspose() must be its adjoint.
 */
TEST_CASE("The reconstruction operator under a device", "[DebugDevice]")
{
   const int order = GENERATE(1, 2);
   CAPTURE(order);
   Mesh mesh = Mesh::MakeCartesian2D(4, 3, Element::TRIANGLE, true, 1.0, 1.0);
   mesh.Transform([](const Vector &x, Vector &y)
   {
      y = x;
      y(0) += 0.1 * x(1) * x(1);
   });
   const int dim = mesh.Dimension();
   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim), fes_p(&mesh, &p_coll);
   FunctionCoefficient R([](const Vector &x) { return 1.0 + x(0); });

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          R));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   Array<int> bdr(mesh.bdr_attributes.Max());
   bdr = 1;
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), bdr);
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(R, 2.0));
   mixed_system.GetPotentialMassForm()->AddBdrFaceIntegrator(
      new HDGDiffusionIntegrator(R, 2.0), bdr);

   Array<int> ess;
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   mixed_system.GetHybridization()->SetEssentialBC(bdr);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x.Randomize(1);
   Vector X(fes_t.GetVSize());
   X.Randomize(2);

   Array<int> list;
   for (int z : {0, 1, 7, mesh.GetNE() - 1}) { list.Append(z); }

   GridFunction ut, us, ps, trs, ut2, us2, ps2, trs2;
   mixed_system.ReconstructElements(x, X, list, ut, us, ps, trs);
   MixedSystemReconstructionOperator op;
   mixed_system.BuildReconstructionOperator(x, X, list, ut2, us2, ps2, trs2, op);

   Vector y_u(us.Size()), y_p(ps.Size());
   y_u = 0.0;
   y_p = 0.0;
   op.Mult(x, X, y_u, y_p);

   const real_t *a_u = y_u.HostRead(), *a_p = y_p.HostRead();
   const real_t *b_u = us.HostRead(), *b_p = ps.HostRead();
   real_t d = 0.0, scale = 0.0;
   Array<int> vd;
   for (int z : list)
   {
      us.FESpace()->GetElementVDofs(z, vd);
      for (int v : vd)
      {
         d = std::max(d, std::abs(a_u[v] - b_u[v]));
         scale = std::max(scale, std::abs(b_u[v]));
      }
      ps.FESpace()->GetElementVDofs(z, vd);
      for (int v : vd)
      {
         d = std::max(d, std::abs(a_p[v] - b_p[v]));
         scale = std::max(scale, std::abs(b_p[v]));
      }
   }
   REQUIRE(scale > 0.0);
   CHECK(d <= 1e-11 * scale);

   // The adjoint, through both kernels: <w, R a> = <R^T w, a>, R a taken as
   // Mult(a) - Mult(0).
   BlockVector a(mixed_system.GetOffsets()), zero(mixed_system.GetOffsets());
   Vector ar(X.Size()), zr(X.Size());
   a.Randomize(3);
   ar.Randomize(4);
   zero = 0.0;
   zr = 0.0;
   Vector ra_u(us.Size()), ra_p(ps.Size()), c_u(us.Size()), c_p(ps.Size());
   ra_u = 0.0;
   ra_p = 0.0;
   c_u = 0.0;
   c_p = 0.0;
   op.Mult(a, ar, ra_u, ra_p);
   op.Mult(zero, zr, c_u, c_p);
   Vector w_u(us.Size()), w_p(ps.Size());
   w_u.Randomize(5);
   w_p.Randomize(6);
   const real_t *pw_u = w_u.HostRead(), *pw_p = w_p.HostRead();
   const real_t *pr_u = ra_u.HostRead(), *pr_p = ra_p.HostRead();
   const real_t *pc_u = c_u.HostRead(), *pc_p = c_p.HostRead();
   real_t lhs = 0.0, lscale = 0.0;
   for (int z : list)
   {
      us.FESpace()->GetElementVDofs(z, vd);
      for (int v : vd)
      {
         lhs += pw_u[v] * (pr_u[v] - pc_u[v]);
         lscale += std::abs(pw_u[v] * (pr_u[v] - pc_u[v]));
      }
      ps.FESpace()->GetElementVDofs(z, vd);
      for (int v : vd)
      {
         lhs += pw_p[v] * (pr_p[v] - pc_p[v]);
         lscale += std::abs(pw_p[v] * (pr_p[v] - pc_p[v]));
      }
   }
   BlockVector g(mixed_system.GetOffsets());
   Vector gr(X.Size());
   op.MultTranspose(w_u, w_p, g, gr);
   const real_t *pg = g.HostRead(), *pa = a.HostRead();
   const real_t *pgr = gr.HostRead(), *par = ar.HostRead();
   real_t rhs = 0.0;
   for (int i = 0; i < g.Size(); i++) { rhs += pg[i] * pa[i]; }
   for (int i = 0; i < gr.Size(); i++) { rhs += pgr[i] * par[i]; }
   REQUIRE(lscale > 0.0);
   CHECK(std::abs(lhs - rhs) <= 1e-12 * lscale);
}

namespace mixed_system_refine_device
{

real_t PExact(const Vector &x) { return 1.0 + 0.5 * x(0) - 0.25 * x(1); }

/// The potential recovered from the exact trace of a linear potential at
/// tau h ~ 1e-4, read back to the host; see "A refined local solve recovers
/// the potential to round-off at a small tau" in test_mixed_system_hybridization.cpp.
void Recover(int order, bool refine,
             MixedSystemHybridization::LocalFactorMode lfm,
             Vector &p_h, Vector &p_ex)
{
   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::TRIANGLE, true);
   L2_FECollection u_coll(order, 2, BasisType::GaussLobatto);
   L2_FECollection p_coll(order, 2, BasisType::GaussLobatto);
   DG_Interface_FECollection t_coll(order, 2);
   FiniteElementSpace fes_u(&mesh, &u_coll, 2), fes_p(&mesh, &p_coll),
                      fes_t(&mesh, &t_coll);

   ConstantCoefficient one(1.0);
   MixedSystemForm mixed_system(&fes_u, &fes_p, true);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddInteriorFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)));
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(one, 1e-4));
   mixed_system.GetPotentialMassForm()->AddBdrFaceIntegrator(
      new HDGDiffusionIntegrator(one, 1e-4));

   Array<int> ess;
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   mixed_system.GetHybridization()->SetLocalRefinement(refine);
   mixed_system.GetHybridization()->SetLocalFactorMode(lfm);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;
   OperatorPtr A;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);
   REQUIRE(mixed_system.GetHybridization()->CanBatchLocalSolve()
           == (lfm == MixedSystemHybridization::LocalFactorMode::Batched));

   BlockVector ex(mixed_system.GetOffsets());
   ex = 0.0;
   ex.HostReadWrite();
   FunctionCoefficient pcoeff(PExact);
   GridFunction pg(&fes_p, ex.GetBlock(1), 0);
   pg.ProjectCoefficient(pcoeff);
   X.HostReadWrite();
   mixed_system.GetHybridization()->ProjectSolution(ex, X);

   BlockVector b(mixed_system.GetOffsets()), sol(mixed_system.GetOffsets());
   b = 0.0;
   sol = 0.0;
   mixed_system.RecoverFEMSolution(X, b, sol);
   p_h = sol.GetBlock(1);
   p_h.HostRead();
   p_ex = ex.GetBlock(1);
   p_ex.HostRead();
}

real_t RelDiff(const Vector &a, const Vector &b)
{
   REQUIRE(a.Size() == b.Size());
   const real_t *ad = a.HostRead(), *bd = b.HostRead();
   real_t d = 0.0, s = 0.0;
   for (int i = 0; i < a.Size(); i++)
   {
      d = std::max(d, std::abs(ad[i] - bd[i]));
      s = std::max(s, std::abs(bd[i]));
   }
   return d / s;
}

} // namespace mixed_system_refine_device

/**
 * @brief SetLocalRefinement() on the batched route under a device.
 *
 * The copies of A and D are taken from the batched factorisation's own
 * Memory, through views, and the residual is a kernel reading them beside B
 * and the fields MultInvBatched() left on the device. Under Device("debug") a
 * stale host page on any of them faults; the answer must still be the
 * element loop's, with the refinement's gain.
 */
TEST_CASE("The batched local refinement under a device", "[DebugDevice]")
{
   using namespace mixed_system_refine_device;
   using LFM = MixedSystemHybridization::LocalFactorMode;
   const int order = GENERATE(1, 2, 3);
   CAPTURE(order);

   Vector plain, refined, serial_refined, p_ex;
   Recover(order, false, LFM::Batched, plain, p_ex);
   Recover(order, true, LFM::Batched, refined, p_ex);
   Recover(order, true, LFM::Serial, serial_refined, p_ex);

   const real_t e_plain = RelDiff(plain, p_ex);
   const real_t e_refined = RelDiff(refined, p_ex);
   CHECK(e_plain > 5e-12);
   CHECK(e_refined < e_plain / 50);
   CHECK(RelDiff(refined, serial_refined) < 1e-13);
}

/** The caller's element-local term (meq's cut elements) under
    Device("debug"): the two device adds -- into the batched residual's rows
    and into D -- and their reads of the caller's arrays. See the unit case
    "The caller's element-local term reproduces the element loop". */
TEST_CASE("The caller's element-local term under a device", "[DebugDevice]")
{
   const int order = GENERATE(1, 2);
   const int arm = GENERATE(0, 2);
   CAPTURE(order, arm);
   const mixed_system_plain_npc::CallerTermOutcome t =
      mixed_system_plain_npc::CallerElementTerm(order, arm);
   CAPTURE(t.worst_r, t.scale_r, t.worst_g, t.scale_g);
   REQUIRE(t.batched);
   REQUIRE(t.nonfinite == 0);
   CHECK(t.worst_r < 1e-10 * t.scale_r);
   CHECK(t.worst_g < 1e-10 * t.scale_g);
   CHECK(t.without_r > 1e-4 * t.scale_r);
   CHECK(t.without_g > 1e-4 * t.scale_g);
}

namespace compensated_debug
{

/// The fixture of mixed_system_plain_npc::CallerRoute(), on the caller-integrand
/// route, with SetCompensatedResidual() as asked.
struct Fx
{
   std::unique_ptr<Mesh> mesh;
   std::unique_ptr<L2_FECollection> u_coll, p_coll;
   std::unique_ptr<DG_Interface_FECollection> t_coll;
   std::unique_ptr<FiniteElementSpace> Vh, Wh, Mh;
   std::unique_ptr<MixedSystemForm> mixed_system;
   ConstantCoefficient one{1.0};
   MixedSystemHybridization *dh{nullptr};
   std::unique_ptr<BlockVector> x;
   Vector x_tr;
};

void Build(Fx &F, int order, real_t c, bool comp, bool live = false)
{
   const int dim = 2, n = 4;
   F.mesh.reset(new Mesh(Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL,
                                               false, 0.8, 1.2)));
   F.u_coll.reset(new L2_FECollection(order, dim, BasisType::GaussLobatto));
   F.p_coll.reset(new L2_FECollection(order, dim));
   F.t_coll.reset(new DG_Interface_FECollection(order, dim));
   F.Vh.reset(new FiniteElementSpace(F.mesh.get(), F.u_coll.get(), dim));
   F.Wh.reset(new FiniteElementSpace(F.mesh.get(), F.p_coll.get()));
   F.Mh.reset(new FiniteElementSpace(F.mesh.get(), F.t_coll.get()));
   F.mixed_system.reset(new MixedSystemForm(F.Vh.get(), F.Wh.get()));
   F.mixed_system->GetFluxDivForm()->AddDomainIntegrator(
      new VectorDivergenceIntegrator());
   F.mixed_system->GetFluxDivForm()->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   F.mixed_system->GetFluxMassForm()->AddDomainIntegrator(
      new VectorMassIntegrator(F.one));
   const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, 2 * order + 3);
   F.mixed_system->GetPotentialMassNonlinearForm()->AddDomainIntegrator(
      new mixed_system_plain_npc::CallerCubicNLF(c, &ir));
   if (live)
   {
      NonlinearForm *Mnl_p = F.mixed_system->GetPotentialMassNonlinearForm();
      Mnl_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      Mnl_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      F.mixed_system->SetFaceConstraintMode(
         MixedSystemForm::FaceConstraintMode::Live);
   }
   else
   {
      BilinearForm *M_p = F.mixed_system->GetPotentialMassForm();
      M_p->AddInteriorFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
      M_p->AddBdrFaceIntegrator(new HDGDiffusionIntegrator(F.one, 1.0));
   }
   Array<int> ess_flux;
   F.mixed_system->EnableHybridization(F.Mh.get(), new NormalTraceJumpIntegrator(),
                                       ess_flux);
   F.dh = F.mixed_system->GetHybridization();
   F.dh->EnableNPC();
   F.dh->SetLocalFactorMode(MixedSystemHybridization::LocalFactorMode::Batched);
   F.dh->SetCompensatedResidual(comp);
   Array<int> all(F.mesh->bdr_attributes.Max());
   all = 1;
   F.dh->SetEssentialBC(all);
   F.mixed_system->Assemble();
   F.mixed_system->Finalize();
   F.x.reset(new BlockVector(F.mixed_system->GetOffsets()));
   for (int i = 0; i < F.x->Size(); i++)
   { (*F.x)(i) = std::sin(0.71 * i + 0.5) + 0.5 * std::cos(0.113 * i); }
   F.x_tr.SetSize(F.Mh->GetVSize());
   for (int i = 0; i < F.x_tr.Size(); i++)
   { F.x_tr(i) = std::sin(0.71 * i + 2.1) + 0.5 * std::cos(0.113 * i); }
}

} // namespace compensated_debug

/** SetCompensatedResidual() under Device("debug"): the compensated rows, the
    pairs, the inverse trace map and the folded skeleton load are all read
    and written on the device, over several states on one hybridization
    (the inverse map is built once and reused), against the plain route on
    an identical second one. The host twin, which checks the accuracy, is
    "A compensated NPC residual is as accurate as the residual". */
TEST_CASE("The compensated NPC residual under a device", "[DebugDevice]")
{
   using namespace compensated_debug;
   const int order = GENERATE(1, 2);
   CAPTURE(order);
   const real_t c = 0.35;
   Fx pl, cp;
   Build(pl, order, c, false);
   Build(cp, order, c, true);
   // A skeleton load, so that the compensated trace sum folds it in.
   Vector load(pl.x_tr.Size());
   for (int i = 0; i < load.Size(); i++) { load(i) = 0.3 * std::cos(0.5 * i); }
   pl.dh->SetTraceRHS(&load);
   cp.dh->SetTraceRHS(&load);

   BlockVector b(pl.mixed_system->GetOffsets()), r_pl(b), r_cp(b), r_again(b);
   b = 0.0;
   Vector rt_pl, rt_cp, rt_again;
   auto law = [c] MFEM_HOST_DEVICE (int, int, real_t, real_t, real_t u)
   { return mixed_system_plain_npc::CallerLaw(u, c); };
   real_t worst = 0.0, scale = 0.0;
   for (int k = 0; k < 3; k++)
   {
      pl.dh->NPCResidual(b, *pl.x, pl.x_tr, r_pl, rt_pl, law);
      cp.dh->NPCResidual(b, *cp.x, cp.x_tr, r_cp, rt_cp, law);
      REQUIRE(cp.dh->CanBatchNonlinearResidual());
      cp.dh->NPCResidual(b, *cp.x, cp.x_tr, r_again, rt_again, law);
      r_pl.HostRead(); r_cp.HostRead(); rt_pl.HostRead(); rt_cp.HostRead();
      r_again.HostRead(); rt_again.HostRead();
      REQUIRE(r_cp.CheckFinite() == 0);
      REQUIRE(rt_cp.CheckFinite() == 0);
      for (int i = 0; i < r_cp.Size(); i++)
      {
         REQUIRE(r_again(i) == r_cp(i));
         worst = std::max(worst, std::abs(r_cp(i) - r_pl(i)));
         scale = std::max(scale, std::abs(r_pl(i)));
      }
      for (int i = 0; i < rt_cp.Size(); i++)
      {
         REQUIRE(rt_again(i) == rt_cp(i));
         worst = std::max(worst, std::abs(rt_cp(i) - rt_pl(i)));
         scale = std::max(scale, std::abs(rt_pl(i)));
      }
      *pl.x *= 1.1;
      *cp.x *= 1.1;
      pl.x_tr *= 0.9;
      cp.x_tr *= 0.9;
   }
   CAPTURE(worst, scale);
   REQUIRE(scale > 1e-3);
   REQUIRE(worst < 1e-12 * scale);
   // And they differ at all: a compensated route that fell back to the
   // plain one would agree to the bit.
   REQUIRE(worst > 0.0);
}

/** SetCompensatedResidual() on MultNL()'s element loop under
    Device("debug"): the compensated rows on the device, the integrators read
    and written through the host, the fold and scatter on the device again,
    over several states on one hybridization, against the plain element loop
    on a second. The host twin is "The compensated NPC residual reaches the
    element loop". */
TEST_CASE("The compensated element loop under a device", "[DebugDevice]")
{
   using namespace compensated_debug;
   const int order = GENERATE(1, 2);
   const bool live = GENERATE(false, true);
   CAPTURE(order, live);
   const real_t c = 0.35;
   Fx pl, cp;
   Build(pl, order, c, false, live);
   Build(cp, order, c, true, live);
   Vector load(pl.x_tr.Size());
   for (int i = 0; i < load.Size(); i++) { load(i) = 0.3 * std::cos(0.5 * i); }
   pl.dh->SetTraceRHS(&load);
   cp.dh->SetTraceRHS(&load);

   BlockVector b(pl.mixed_system->GetOffsets()), r_pl(b), r_cp(b), r_again(b);
   b = 0.0;
   Vector rt_pl, rt_cp, rt_again;
   real_t worst = 0.0, scale = 0.0;
   for (int k = 0; k < 3; k++)
   {
      pl.dh->NPCResidual(b, *pl.x, pl.x_tr, r_pl, rt_pl);
      cp.dh->NPCResidual(b, *cp.x, cp.x_tr, r_cp, rt_cp);
      REQUIRE(cp.dh->CanCompensateElementLoop());
      REQUIRE_FALSE(cp.dh->CanBatchLinearResidual());
      cp.dh->NPCResidual(b, *cp.x, cp.x_tr, r_again, rt_again);
      r_pl.HostRead(); r_cp.HostRead(); rt_pl.HostRead(); rt_cp.HostRead();
      r_again.HostRead(); rt_again.HostRead();
      REQUIRE(r_cp.CheckFinite() == 0);
      REQUIRE(rt_cp.CheckFinite() == 0);
      for (int i = 0; i < r_cp.Size(); i++)
      {
         REQUIRE(r_again(i) == r_cp(i));
         worst = std::max(worst, std::abs(r_cp(i) - r_pl(i)));
         scale = std::max(scale, std::abs(r_pl(i)));
      }
      for (int i = 0; i < rt_cp.Size(); i++)
      {
         REQUIRE(rt_again(i) == rt_cp(i));
         worst = std::max(worst, std::abs(rt_cp(i) - rt_pl(i)));
         scale = std::max(scale, std::abs(rt_pl(i)));
      }
      *pl.x *= 1.1;
      *cp.x *= 1.1;
      pl.x_tr *= 0.9;
      cp.x_tr *= 0.9;
   }
   CAPTURE(worst, scale);
   REQUIRE(scale > 1e-3);
   REQUIRE(worst < 1e-12 * scale);
   REQUIRE(worst > 0.0);
}

namespace compensated_assembly_debug
{

/// The hybridized system of a perturbed-mesh Darcy problem, in Batched
/// assembly, with SetCompensatedAssembly(@a comp): A v and the reduced
/// right-hand side, read back on the host.
void TraceSystem(Element::Type et, int order, bool comp, Vector &Av,
                 Vector &rhs)
{
   const auto saved = MixedSystemHybridization::GetDefaultAssemblyMode();
   MixedSystemHybridization::SetDefaultAssemblyMode(
      MixedSystemHybridization::AssemblyMode::Batched);
   Mesh mesh = Mesh::MakeCartesian2D(5, 5, et, true, 1.0, 0.8);
   for (int v = 0; v < mesh.GetNV(); v++)
   {
      real_t *x = mesh.GetVertex(v);
      const real_t X = x[0], Y = x[1];
      const bool bdr = X < 1e-12 || X > 1 - 1e-12 || Y < 1e-12 || Y > 0.8 - 1e-12;
      x[1] += 0.6;
      if (!bdr)
      {
         x[0] += 0.031 * std::sin(17.3 * X + 5.1 * Y);
         x[1] += 0.027 * std::cos(11.7 * X - 13.9 * Y);
      }
   }
   L2_FECollection u_coll(order, 2, BasisType::GaussLobatto), p_coll(order, 2);
   DG_Interface_FECollection t_coll(order, 2);
   FiniteElementSpace fes_u(&mesh, &u_coll, 2), fes_p(&mesh, &p_coll),
                      fes_t(&mesh, &t_coll);
   ConstantCoefficient one(1.0);
   FunctionCoefficient f([](const Vector &x)
   { return std::sin(3.0 * x(0)) * std::cos(2.0 * x(1)) + 1.0; });
   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetFluxMassForm()->AddDomainIntegrator(new VectorMassIntegrator(
                                                          one));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-1.0)));
   mixed_system.GetPotentialMassForm()->AddDomainIntegrator(new MassIntegrator(
                                                               one));
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(one, 1.0));
   mixed_system.GetPotentialMassForm()->AddBdrFaceIntegrator(
      new HDGDiffusionIntegrator(one, 1.0));
   mixed_system.GetPotentialRHS()->AddDomainIntegrator(new DomainLFIntegrator(f));
   Array<int> ess;
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   mixed_system.GetHybridization()->SetCompensatedAssembly(comp);
   mixed_system.Assemble();
   BlockVector x(mixed_system.GetOffsets());
   x = 0.0;
   OperatorPtr A;
   Vector X, RHS;
   mixed_system.FormLinearSystem(ess, x, A, X, RHS, true);
   Vector v(A->Width());
   for (int i = 0; i < v.Size(); i++) { v(i) = std::sin(0.37 * i + 0.2); }
   Av.SetSize(A->Height());
   A->Mult(v, Av);
   rhs = RHS;
   Av.HostRead();
   rhs.HostRead();
   MixedSystemHybridization::SetDefaultAssemblyMode(saved);
}

} // namespace compensated_assembly_debug

/** SetCompensatedAssembly() under Device("debug"): the reference stage, the
    B and C kernels, the constraint's compaction and the batched B scatter on
    the device, the hybridized system formed after them, against the plain
    assembly. The host twins are "The compensated B and C are the
    integrators' exact values" and "The compensated assembly solves what the
    plain assembly solves". */
TEST_CASE("The compensated assembly under a device", "[DebugDevice]")
{
   using namespace compensated_assembly_debug;
   const auto et = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL);
   const int order = GENERATE(1, 2);
   CAPTURE(et, order);
   Vector Av0, r0, Av1, r1;
   TraceSystem(et, order, false, Av0, r0);
   TraceSystem(et, order, true, Av1, r1);
   REQUIRE(Av1.CheckFinite() == 0);
   REQUIRE(r1.CheckFinite() == 0);
   real_t d = 0.0, s = 0.0;
   for (int i = 0; i < Av0.Size(); i++)
   {
      d = std::max(d, std::abs(Av1(i) - Av0(i)));
      s = std::max(s, std::abs(Av0(i)));
   }
   for (int i = 0; i < r0.Size(); i++)
   {
      d = std::max(d, std::abs(r1(i) - r0(i)));
      s = std::max(s, std::abs(r0(i)));
   }
   CAPTURE(d, s);
   REQUIRE(s > 1e-3);
   CHECK(d < 1e-12 * s);
   CHECK(d > 0.0);
}

/** The batched element mass reading a QuadratureFunctionCoefficient under
    Device("debug"): the function's values go to the device for the kernel,
    as meq's would already be there. The host twin is "The batched HDG
    element mass reads a quadrature function on the device". */
TEST_CASE("The batched element mass reads a quadrature function under a device",
          "[DebugDevice]")
{
   const int order = GENERATE(0, 2);
   CAPTURE(order);
   Mesh mesh = Mesh::MakeCartesian2D(4, 3, Element::TRIANGLE, true, 1.0, 1.0);
   const int dim = mesh.Dimension();
   L2_FECollection u_coll(order, dim);
   FiniteElementSpace Vh(&mesh, &u_coll, dim);
   const IntegrationRule &ir = IntRules.Get(Geometry::TRIANGLE, 2 * order + 3);
   QuadratureSpace qs(mesh, ir);
   QuadratureFunction w(qs);
   {
      Vector x, wv;
      for (int e = 0; e < mesh.GetNE(); e++)
      {
         ElementTransformation *T = mesh.GetElementTransformation(e);
         w.GetValues(e, wv);
         for (int q = 0; q < ir.GetNPoints(); q++)
         {
            T->Transform(ir.IntPoint(q), x);
            wv(q) = 1.0 / (1.0 - 0.4 * std::sin(3.0 * x(0) + 2.0 * x(1)));
         }
      }
   }
   QuadratureFunctionCoefficient wq(w);
   ConstantCoefficient two(2.0);
   ProductCoefficient Q(two, wq);
   VectorMassIntegrator m(Q);
   m.SetIntRule(&ir);
   Array<BilinearFormIntegrator*> list({&m});
   REQUIRE(HDGElementMassOnDevice(m, Vh));
   Vector md;
   HDGElementMassBatched(Vh, list, md);
   md.HostRead();
   REQUIRE(md.CheckFinite() == 0);
   const int N = Vh.GetFE(0)->GetDof() * dim;
   DenseMatrix elmat;
   real_t worst = 0.0, scale = 0.0;
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      m.AssembleElementMatrix(*Vh.GetFE(e), *mesh.GetElementTransformation(e),
                              elmat);
      for (int j = 0; j < N * N; j++)
      {
         worst = std::max(worst, std::abs(md(j + N * N * e) - elmat.GetData()[j]));
         scale = std::max(scale, std::abs(elmat.GetData()[j]));
      }
   }
   CAPTURE(worst, scale);
   REQUIRE(scale > 1e-6);
   REQUIRE(worst <= 1e-14 * scale);
}

namespace flux_law_debug
{

/// A non-symmetric anisotropy a(p) M(x) and a value at zero flux g(x, p),
/// one set of expressions for the host law and the device callable.
MFEM_HOST_DEVICE inline void LawK(const real_t *x, real_t p, real_t *K)
{
   const real_t a = 1.0 + 0.5 * p * p;
   K[0] = a * 2.0;
   K[1] = a * (-0.1);
   K[2] = a * (0.3 + 0.2 * x[0]);
   K[3] = a * (1.0 + 0.5 * x[1]);
}

MFEM_HOST_DEVICE inline void LawG(const real_t *x, real_t p, real_t *g)
{
   g[0] = 0.3 * p + x[1];
   g[1] = -0.2 + 0.4 * x[0] * p;
}

/// The law a(p) M(x) u + g(x, p) on the host, at zero flux all the
/// reconstruction asks of it.
class Law : public MixedFluxFunction
{
public:
   Law() : MixedFluxFunction(1, 2) { }

   real_t ComputeDualFlux(const Vector &state, const DenseMatrix &flux,
                          ElementTransformation &Tr,
                          DenseMatrix &dual) const override
   {
      Vector x;
      Tr.Transform(Tr.GetIntPoint(), x);
      real_t K[4], g[2];
      LawK(x.GetData(), state(0), K);
      LawG(x.GetData(), state(0), g);
      dual.SetSize(1, 2);
      for (int i = 0; i < 2; i++)
      {
         dual(0, i) = K[i] * flux(0, 0) + K[i + 2] * flux(0, 1) + g[i];
      }
      return K[0];
   }

   real_t ComputeFlux(const Vector &, ElementTransformation &,
                      DenseMatrix &flux) const override
   {
      flux = 0.0;
      return 0.0;
   }

   void ComputeDualFluxJacobian(const Vector &state, const DenseMatrix &,
                                ElementTransformation &Tr, DenseMatrix &J_u,
                                DenseMatrix &J_F) const override
   {
      Vector x;
      Tr.Transform(Tr.GetIntPoint(), x);
      real_t K[4];
      LawK(x.GetData(), state(0), K);
      J_F.SetSize(2);
      for (int k = 0; k < 2; k++)
         for (int l = 0; l < 2; l++) { J_F(k, l) = K[k + 2 * l]; }
      J_u.SetSize(2, 1);
      J_u = 0.0;
   }
};

} // namespace flux_law_debug

/**
 * @brief The batched reconstruction of a frozen flux law from the caller's
 * device callable, under a device.
 *
 * The law's points, the frozen potential at them, the caller's K and g, the
 * mass weights and the load are all formed on the device; under
 * Device("debug") a host read of any of them, or of an input read on the
 * device first, faults. The answer must be the per-element route's through
 * the host law.
 */
TEST_CASE("The batched reconstruction takes a device flux law under a device",
          "[DebugDevice]")
{
   using namespace flux_law_debug;
   using AM = MixedSystemHybridization::AssemblyMode;
   const int order = GENERATE(1, 2);
   const bool nodes = GENERATE(false, true);
   CAPTURE(order, nodes);

   const AM saved = MixedSystemHybridization::GetDefaultAssemblyMode();
   MixedSystemHybridization::SetDefaultAssemblyMode(AM::Batched);

   Mesh mesh = Mesh::MakeCartesian2D(4, 3, Element::TRIANGLE, true, 1.0, 1.0);
   if (nodes) { mesh.SetCurvature(2); }
   mesh.Transform([](const Vector &x, Vector &y)
   {
      y = x;
      y(0) += 0.1 * x(1) * x(1);
   });
   const int dim = mesh.Dimension();
   L2_FECollection u_coll(order, dim), p_coll(order, dim);
   FiniteElementSpace fes_u(&mesh, &u_coll, dim), fes_p(&mesh, &p_coll);
   ConstantCoefficient one(1.0);
   Law law;

   MixedSystemForm mixed_system(&fes_u, &fes_p);
   mixed_system.GetBlockNonlinearForm()->AddDomainIntegrator(
      new MixedConductionNLFIntegrator(law));
   MixedBilinearForm *B = mixed_system.GetFluxDivForm();
   B->AddDomainIntegrator(new VectorDivergenceIntegrator());
   Array<int> bdr(mesh.bdr_attributes.Max());
   bdr = 1;
   B->AddBdrFaceIntegrator(
      new TransposeIntegrator(new DGNormalTraceIntegrator(-2.0)), bdr);
   mixed_system.GetPotentialMassForm()->AddInteriorFaceIntegrator(
      new HDGDiffusionIntegrator(one, 2.0));
   mixed_system.GetPotentialMassForm()->AddBdrFaceIntegrator(
      new HDGDiffusionIntegrator(one, 2.0), bdr);

   Array<int> ess;
   DG_Interface_FECollection trace_coll(order, dim);
   FiniteElementSpace fes_t(&mesh, &trace_coll);
   mixed_system.EnableHybridization(&fes_t, new NormalTraceJumpIntegrator(), ess);
   MixedSystemHybridization *h = mixed_system.GetHybridization();
   h->SetEssentialBC(bdr);
   mixed_system.Assemble();

   BlockVector x(mixed_system.GetOffsets());
   x.Randomize(1);
   Vector X(fes_t.GetVSize());
   X.Randomize(2);

   auto device_law = [] MFEM_HOST_DEVICE (int, int, const real_t *xq,
                                          real_t p, real_t *K, real_t *g)
   {
      LawK(xq, p, K);
      LawG(xq, p, g);
   };

   GridFunction ut[2], u[2], p[2], tr[2];
   h->SetAssemblyMode(AM::Batched);
   bool used = false;
   REQUIRE_NOTHROW(used = mixed_system.Reconstruct(x, X, ut[0], u[0], p[0], tr[0],
                                                   device_law));
   REQUIRE(used);
   REQUIRE(mixed_system.CanBatchReconstruction(ut[0], u[0], p[0], tr[0]));
   h->SetAssemblyMode(AM::Serial);
   REQUIRE_NOTHROW(mixed_system.Reconstruct(x, X, ut[1], u[1], p[1], tr[1]));
   MixedSystemHybridization::SetDefaultAssemblyMode(saved);

   auto same = [](const GridFunction &a, const GridFunction &b)
   {
      REQUIRE(a.Size() == b.Size());
      const real_t *pa = a.HostRead(), *pb = b.HostRead();
      real_t scale = 0.0, diff = 0.0;
      for (int i = 0; i < a.Size(); i++)
      {
         REQUIRE(std::isfinite(pa[i]));
         scale = std::max(scale, std::abs(pb[i]));
         diff = std::max(diff, std::abs(pa[i] - pb[i]));
      }
      CAPTURE(diff, scale);
      REQUIRE(scale > 0.0);
      REQUIRE(diff <= 1e-11 * scale);
   };
   same(ut[0], ut[1]);
   same(u[0], u[1]);
   same(p[0], p[1]);
   same(tr[0], tr[1]);
}

/**
 * @brief The caller's flux law (LocalOpType::FullNL) under a device.
 *
 * NPCFluxLawResidual() and NPCFluxLawGradient() write the flux row, A and
 * the (0,1) block on the device; the host factorisation reads them through
 * SyncLocalBlocksToHost(), the batched one where they are. A stale page on
 * either faults here. The host twin is in test_mixed_system_plain_npc.cpp.
 */
TEST_CASE("The caller's flux law solves what the element loop solves under a "
          "device", "[DebugDevice]")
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

#if defined(MFEM_USE_MPI) && !defined(HYPRE_USING_GPU) && !defined(_WIN32)
TEST_CASE("HypreParVector/DebugDevice", "[DebugDevice]")
{
   // The debug device must not protect the host memory of a HypreParVector,
   // which MFEM did not allocate: mprotect would also protect the rest of its
   // page.
   const auto pagesize = sysconf(_SC_PAGE_SIZE);
   REQUIRE(pagesize > 0);
   void *mem = nullptr;
   REQUIRE(posix_memalign(&mem, pagesize, pagesize) == 0);
   real_t *page = static_cast<real_t*>(mem);
   const int n = 8, m = pagesize/sizeof(real_t);
   page[m-1] = 1.0; // other data on the page of the vector
   HYPRE_BigInt col[2] = {0, n};
   {
      HypreParVector x(MPI_COMM_SELF, n, page, col);
      x.UseDevice(true);
      x = 0.0; // write to the device copy
      REQUIRE(page[m-1] == 1.0); // read the host page
   }
   free(page);

   // hypre allocates the data of this vector
   HypreParVector y(MPI_COMM_SELF, n, col);
   REQUIRE(y.GetMemory().GetHostMemoryType() == MemoryType::HOST);
}
#endif // MFEM_USE_MPI && !HYPRE_USING_GPU


int main(int argc, char *argv[])
{
#if defined(MFEM_USE_MPI) && !defined(HYPRE_USING_GPU) && !defined(_WIN32)
   Mpi::Init();
   Hypre::Init();
#endif
   Device device("debug");
   return RunCatchSession(argc, argv, {"[DebugDevice]"});
}
