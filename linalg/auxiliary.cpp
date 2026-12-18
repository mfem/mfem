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

#include "../config/config.hpp"

#ifdef MFEM_USE_MPI

#include "linalg.hpp"
#include "../general/forall.hpp"
#include "../fem/pfespace.hpp"
#include "../fem/pbilinearform.hpp"
#include "../fem/lor/lor.hpp"
#include "../fem/lor/lor_batched.hpp"

namespace mfem
{

GeneralAMS::GeneralAMS(const Operator& curlcurl_op_,
                       const Operator& pi_,
                       const Operator& gradient_,
                       const Operator& pispacesolver_,
                       const Operator& gspacesolver_,
                       const Operator& smoother_,
                       const Array<int>& ess_tdof_list_, bool singular_)
   :
   Solver(curlcurl_op_.Height()),
   curlcurl_op(curlcurl_op_),
   pi(pi_),
   gradient(gradient_),
   pispacesolver(pispacesolver_),
   gspacesolver(gspacesolver_),
   smoother(smoother_),
   ess_tdof_list(ess_tdof_list_), singular(singular_),
   residual_(height), temp(height),
   gspacetemp(singular ? 0 : gradient.Width()),
   gspacecorrection(singular ? 0 : gradient.Width()),
   pispacetemp(pi.Width()), pispacecorrection(pi.Width())
{
   residual_.UseDevice(true);
   temp.UseDevice(true);
   gspacetemp.UseDevice(true);
   gspacecorrection.UseDevice(true);
   pispacetemp.UseDevice(true);
   pispacecorrection.UseDevice(true);
}

GeneralAMS::~GeneralAMS()
{
}

void GeneralAMS::FormResidual(const Vector& rhs, const Vector& x,
                              Vector& residual) const
{
   MFEM_PERF_SCOPE("AMS::FormResidual");
   curlcurl_op.Mult(x, residual);
   subtract(rhs, residual, residual);
}

/*
  This implementation follows that in hypre, see hypre_ParCSRSubspacePrec()
  in hypre/src/parcsr_ls/ams.c and also hypre_AMSSolve() in the same file.

  hypre's default cycle (cycle 1) is "01210", ie, smooth, correct in space
  1, correct in space 2, correct in space 1, smooth. Their space 1 is G and
  space 2 is Pi by default.

  The MFEM interface in mfem::HypreAMS though picks cycle 13, or 034515430,
  which separates the Pi-space solve into three separate (scalar) AMG solves
  instead of a single vector solve.

  We choose below the hypre default, but we have experimented with some other
  cycles; the short version is that they often work but the differences are
  generally not large.
*/
void GeneralAMS::Mult(const Vector& x, Vector& y) const
{
   MFEM_ASSERT(x.Size() == y.Size(), "Sizes don't match!");
   MFEM_ASSERT(curlcurl_op.Height() == x.Size(), "Sizes don't match!");

   MFEM_PERF_SCOPE("AMS::Mult");
   y.UseDevice(true);
   y = 0.0;
   {
      MFEM_PERF_SCOPE("AMS::PreSmooth");
      smoother.Mult(x, y);
   }

   auto CorrectGradient = [&]()
   {
      FormResidual(x, y, residual_);
      residual_.SetSubVector(ess_tdof_list, 0.0);
      gradient.MultTranspose(residual_, gspacetemp);
      gspacecorrection = 0.0;
      gspacesolver.Mult(gspacetemp, gspacecorrection);
      gradient.Mult(gspacecorrection, residual_);
      residual_.SetSubVector(ess_tdof_list, 0.0);
      y += residual_;
   };
   if (!singular) { CorrectGradient(); }

   FormResidual(x, y, residual_);
   residual_.SetSubVector(ess_tdof_list, 0.0);
   {
      MFEM_PERF_SCOPE("AMS::PiTranspose");
      pi.MultTranspose(residual_, pispacetemp);
   }
   pispacecorrection = 0.0;
   {
      MFEM_PERF_SCOPE("AMS::PiSolve");
      pispacesolver.Mult(pispacetemp, pispacecorrection);
   }
   {
      MFEM_PERF_SCOPE("AMS::PiForward");
      pi.Mult(pispacecorrection, residual_);
   }
   residual_.SetSubVector(ess_tdof_list, 0.0);
   y += residual_;

   if (!singular) { CorrectGradient(); }

   FormResidual(x, y, residual_);
   {
      MFEM_PERF_SCOPE("AMS::PostSmooth");
      smoother.Mult(residual_, temp);
   }
   y += temp;
   // Essential equations of the constrained operator are identity rows.
   const auto indices = ess_tdof_list.Read();
   const auto input = x.Read();
   auto output = y.ReadWrite();
   mfem::forall(ess_tdof_list.Size(), [=] MFEM_HOST_DEVICE (int i)
   {
      output[indices[i]] = input[indices[i]];
   });
}

// Pi-space constructor
MatrixFreeAuxiliarySpace::MatrixFreeAuxiliarySpace(
   ParMesh& mesh_lor, Coefficient* alpha_coeff,
   Coefficient* beta_coeff, MatrixCoefficient* beta_mcoeff, Array<int>& ess_bdr,
   Operator& curlcurl_oper, Operator& pi,
#ifdef MFEM_USE_AMGX
   bool useAmgX_,
#endif
   int cg_iterations) :
   Solver(pi.Width()),
   comm(mesh_lor.GetComm()),
   matfree(NULL),
   cg(NULL),
#ifdef MFEM_USE_AMGX
   useAmgX(useAmgX_),
#endif
   inner_aux_iterations(0)
{
   H1_FECollection * fec_lor = new H1_FECollection(1, mesh_lor.Dimension());
   ParFiniteElementSpace fespace_lor_d(&mesh_lor, fec_lor, mesh_lor.Dimension(),
                                       Ordering::byVDIM);

   // build LOR AMG v-cycle
   if (ess_bdr.Size())
   {
      fespace_lor_d.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
   }
   ParBilinearForm a_lor(&fespace_lor_d);

   // this choice of policy is important for the G-space solver, but
   // also can make some difference here
   const Matrix::DiagonalPolicy policy = Matrix::DIAG_KEEP;
   a_lor.SetDiagonalPolicy(policy);
   if (alpha_coeff == NULL)
   {
      a_lor.AddDomainIntegrator(new VectorDiffusionIntegrator);
   }
   else
   {
      a_lor.AddDomainIntegrator(new VectorDiffusionIntegrator(*alpha_coeff));
   }

   if (beta_mcoeff != NULL)
   {
      MFEM_VERIFY(beta_coeff == NULL, "Only one beta coefficient should be defined.");
      a_lor.AddDomainIntegrator(new VectorMassIntegrator(*beta_mcoeff));
   }
   else if (beta_coeff != NULL)
   {
      a_lor.AddDomainIntegrator(new VectorMassIntegrator(*beta_coeff));
   }
   else
   {
      a_lor.AddDomainIntegrator(new VectorMassIntegrator);
   }
   a_lor.UsePrecomputedSparsity();
   a_lor.Assemble();
   a_lor.EliminateEssentialBC(ess_bdr, policy);
   a_lor.Finalize();
   lor_matrix = a_lor.ParallelAssemble();
   lor_matrix->CopyRowStarts();
   lor_matrix->CopyColStarts();

   SetupAMG(fespace_lor_d.GetMesh()->Dimension());

   if (cg_iterations > 0)
   {
      SetupCG(curlcurl_oper, pi, cg_iterations);
   }
   else
   {
      SetupVCycle();
   }
   delete fec_lor;
}

/* G-space constructor

   The auxiliary space solves in general, and this one in particular,
   seem to be quite sensitive to handling of boundary conditions. Note
   some careful choices for Matrix::DiagonalPolicy and the ZeroWrapAMG
   object, as well as the use of a single CG iteration (instead of just
   an AMG V-cycle). Just a V-cycle may be more efficient in some cases,
   but we recommend the CG wrapper for robustness here. */
MatrixFreeAuxiliarySpace::MatrixFreeAuxiliarySpace(
   ParMesh& mesh_lor, Coefficient* beta_coeff,
   MatrixCoefficient* beta_mcoeff, Array<int>& ess_bdr, Operator& curlcurl_oper,
   Operator& g,
#ifdef MFEM_USE_AMGX
   bool useAmgX_,
#endif
   int cg_iterations)
   :
   Solver(curlcurl_oper.Height()),
   comm(mesh_lor.GetComm()),
   matfree(NULL),
   cg(NULL),
#ifdef MFEM_USE_AMGX
   useAmgX(useAmgX_),
#endif
   inner_aux_iterations(0)
{
   H1_FECollection * fec_lor = new H1_FECollection(1, mesh_lor.Dimension());
   ParFiniteElementSpace fespace_lor(&mesh_lor, fec_lor);

   // build LOR AMG v-cycle
   ParBilinearForm a_lor(&fespace_lor);

   // we need something like DIAG_ZERO in the solver, but explicitly doing
   // that makes BoomerAMG setup complain, so instead we constrain the boundary
   // in the CG solver
   const Matrix::DiagonalPolicy policy = Matrix::DIAG_ONE;

   a_lor.SetDiagonalPolicy(policy);

   if (beta_mcoeff != NULL)
   {
      MFEM_VERIFY(beta_coeff == NULL, "Only one beta coefficient should be defined.");
      a_lor.AddDomainIntegrator(new DiffusionIntegrator(*beta_mcoeff));
   }
   else if (beta_coeff != NULL)
   {
      a_lor.AddDomainIntegrator(new DiffusionIntegrator(*beta_coeff));
   }
   else
   {
      a_lor.AddDomainIntegrator(new DiffusionIntegrator);
   }
   a_lor.UsePrecomputedSparsity();
   a_lor.Assemble();
   if (ess_bdr.Size())
   {
      fespace_lor.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
   }

   // you have to use (serial) BilinearForm eliminate routines to get
   // diag policy DIAG_ZERO all the ParallelEliminateTDofs etc. routines
   // implicitly have a Matrix::DIAG_KEEP policy
   a_lor.EliminateEssentialBC(ess_bdr, policy);
   a_lor.Finalize();
   lor_matrix = a_lor.ParallelAssemble();

   lor_matrix->CopyRowStarts();
   lor_matrix->CopyColStarts();

   SetupAMG(0);

   if (cg_iterations > 0)
   {
      SetupCG(curlcurl_oper, g, cg_iterations);
   }
   else
   {
      SetupVCycle();
   }

   delete fec_lor;
}

void MatrixFreeAuxiliarySpace::SetupCG(
   Operator& curlcurl_oper, Operator& conn,
   int inner_cg_iterations)
{
   MFEM_ASSERT(conn.Height() == curlcurl_oper.Width(),
               "Operators don't match!");
   matfree = new RAPOperator(conn, curlcurl_oper, conn);
   MFEM_ASSERT(matfree->Height() == lor_pc->Height(),
               "Operators don't match!");

   cg = new CGSolver(comm);
   cg->SetOperator(*matfree);
   cg->SetPreconditioner(*lor_pc);
   if (inner_cg_iterations > 99)
   {
      cg->SetRelTol(1.e-14);
      cg->SetMaxIter(100);
   }
   else
   {
      cg->SetRelTol(0.0);
      cg->SetMaxIter(inner_cg_iterations);
   }
   cg->SetPrintLevel(-1);

   aspacewrapper = cg;
}

void MatrixFreeAuxiliarySpace::SetupVCycle()
{
   aspacewrapper = lor_pc;
}

class ZeroWrapAMG : public Solver
{
public:
#ifdef MFEM_USE_AMGX
   ZeroWrapAMG(HypreParMatrix& mat, Array<int>& ess_tdof_list_,
               const bool useAmgX) :
#else
   ZeroWrapAMG(HypreParMatrix& mat, Array<int>& ess_tdof_list_) :
#endif
      Solver(mat.Height()), ess_tdof_list(ess_tdof_list_)
   {
#ifdef MFEM_USE_AMGX
      if (useAmgX)
      {
         const bool amgx_verbose = false;
         AmgXSolver *amgx = new AmgXSolver(mat.GetComm(),
                                           AmgXSolver::PRECONDITIONER,
                                           amgx_verbose);
         amgx->SetOperator(mat);
         amg_ = amgx;
      }
      else
#endif
      {
         HypreBoomerAMG *amg = new HypreBoomerAMG(mat);
         amg->SetPrintLevel(0);
         amg_ = amg;
      }
   }

   void Mult(const Vector& x, Vector& y) const override
   {
      amg_->Mult(x, y);

      y.UseDevice(true);
      y.SetSubVector(ess_tdof_list, 0.0);
   }

   void SetOperator(const Operator&) override { }

   ~ZeroWrapAMG() override
   {
      delete amg_;
   }

private:
   Solver *amg_ = NULL;
   Array<int>& ess_tdof_list;
};

void MatrixFreeAuxiliarySpace::SetupAMG(int system_dimension)
{
   if (system_dimension == 0)
   {
      // boundary condition tweak for G-space solver
#ifdef MFEM_USE_AMGX
      lor_pc = new ZeroWrapAMG(*lor_matrix, ess_tdof_list, useAmgX);
#else
      lor_pc = new ZeroWrapAMG(*lor_matrix, ess_tdof_list);
#endif
   }
   else
   {
      // systems options for Pi-space solver
#ifdef MFEM_USE_AMGX
      if (useAmgX)
      {
         const bool amgx_verbose = false;
         AmgXSolver *amgx = new AmgXSolver(lor_matrix->GetComm(),
                                           AmgXSolver::PRECONDITIONER,
                                           amgx_verbose);
         amgx->SetOperator(*lor_matrix);
         lor_pc = amgx;
      }
      else
#endif
      {
         HypreBoomerAMG* hpc = new HypreBoomerAMG(*lor_matrix);
         hpc->SetSystemsOptions(system_dimension);
         hpc->SetPrintLevel(0);
         lor_pc = hpc;
      }
   }
}

void MatrixFreeAuxiliarySpace::Mult(const Vector& x, Vector& y) const
{
   int rank;
   MPI_Comm_rank(comm, &rank);

   y = 0.0;
   aspacewrapper->Mult(x, y);
   if (cg && rank == 0)
   {
      int q = cg->GetNumIterations();
      inner_aux_iterations += q;
   }
}

MatrixFreeAuxiliarySpace::~MatrixFreeAuxiliarySpace()
{
   delete lor_matrix;
   delete lor_pc;
   delete matfree;
   if (lor_pc != aspacewrapper) { delete aspacewrapper; }
   if (cg != aspacewrapper) { delete cg; }
}

/* As an implementation note, a lot depends on the quality of the auxiliary
   space solves. For high-contrast coefficients, and other difficult problems,
   inner iteration counts may need to be increased. Boundary conditions can
   matter as well (see DIAG_ZERO policy). */
MatrixFreeAMS::MatrixFreeAMS(
   ParBilinearForm& aform, Operator& oper, ParFiniteElementSpace& nd_fespace,
   Coefficient* alpha_coeff, Coefficient* beta_coeff,
   MatrixCoefficient* beta_mcoeff, Array<int>& ess_bdr,
#ifdef MFEM_USE_AMGX
   bool useAmgX,
#endif
   int inner_pi_iterations, int inner_g_iterations, Solver * nd_smoother) :
   Solver(oper.Height())
{
   int order = nd_fespace.GetTypicalFE()->GetOrder();
   ParMesh *mesh = nd_fespace.GetParMesh();
   int dim = mesh->Dimension();

   // smoother
   Array<int> ess_tdof_list;
   nd_fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
   if (nd_smoother)
   {
      smoother = nd_smoother;
   }
   else
   {
      const double scale = 0.25;
      smoother = new OperatorJacobiSmoother(aform, ess_tdof_list, scale);
   }

   // get H1 space
   h1_fec = new H1_FECollection(order, dim);
   h1_fespace = new ParFiniteElementSpace(mesh, h1_fec);
   h1_fespace_d = new ParFiniteElementSpace(mesh, h1_fec, dim, Ordering::byVDIM);

   // build G operator
   pa_grad = new ParDiscreteLinearOperator(h1_fespace, &nd_fespace);
   pa_grad->SetAssemblyLevel(AssemblyLevel::PARTIAL);
   pa_grad->AddDomainInterpolator(new GradientInterpolator);
   pa_grad->Assemble();
   pa_grad->FormRectangularSystemMatrix(Gradient);

   // build Pi operator
   pa_interp = new ParDiscreteLinearOperator(h1_fespace_d, &nd_fespace);
   pa_interp->SetAssemblyLevel(AssemblyLevel::PARTIAL);
   pa_interp->AddDomainInterpolator(new IdentityInterpolator);
   pa_interp->Assemble();
   pa_interp->FormRectangularSystemMatrix(Pi);

   // build LOR space
   ParMesh mesh_lor = ParMesh::MakeRefined(*mesh, order, BasisType::GaussLobatto);

   // build G space solver
   Gspacesolver = new MatrixFreeAuxiliarySpace(mesh_lor, beta_coeff,
                                               beta_mcoeff, ess_bdr, oper,
                                               *Gradient,
#ifdef MFEM_USE_AMGX
                                               useAmgX,
#endif
                                               inner_g_iterations);

   // build Pi space solver
   Pispacesolver = new MatrixFreeAuxiliarySpace(mesh_lor, alpha_coeff,
                                                beta_coeff, beta_mcoeff,
                                                ess_bdr, oper, *Pi,
#ifdef MFEM_USE_AMGX
                                                useAmgX,
#endif
                                                inner_pi_iterations);

   general_ams = new GeneralAMS(oper, *Pi, *Gradient, *Pispacesolver,
                                *Gspacesolver, *smoother, ess_tdof_list);

}

namespace
{
// Identical scalar auxiliary operators share both their matrix and AMG setup.
// The vector H1 space is byNODES, so each local component is a contiguous block.
class ComponentLORAMG : public Solver
{
   std::unique_ptr<HypreParMatrix> matrix;
   std::unique_ptr<HypreBoomerAMG> amg;
   Array<int> offsets, essential;
   std::unique_ptr<BlockDiagonalPreconditioner> blocks;
#if MFEM_HYPRE_VERSION >= 22600
   mutable bool native_setup_ = false;
   hypre_ParVector *native_rhs_ = nullptr;
   hypre_ParVector *native_solution_ = nullptr;
#endif
public:
   ComponentLORAMG(ParFiniteElementSpace &fes, Coefficient &diffusion,
                   Coefficient *mass, const Array<int> &ess_tdofs,
                   int components, bool batch_components = false)
      : Solver(components * fes.GetTrueVSize()), offsets(components + 1)
   {
      ParBilinearForm a(&fes);
      a.AddDomainIntegrator(new DiffusionIntegrator(diffusion));
      if (mass) { a.AddDomainIntegrator(new MassIntegrator(*mass)); }
      MFEM_VERIFY(BatchedLORAssembly::FormIsSupported(a),
                  "MatrixFreeAMS batched auxiliary assembly requires tensor elements, order <= 5");
      OperatorHandle A;
      {
         MFEM_PERF_SCOPE("AMS::AssembleAuxiliaryLOR");
         BatchedLORAssembly lor(fes);
         lor.Assemble(a, ess_tdofs, A);
      }
      matrix.reset(A.As<HypreParMatrix>());
      A.SetOperatorOwner(false);
      amg.reset(new HypreBoomerAMG(*matrix));
      amg->SetPrintLevel(0);
      if (components > 1)
      {
         // The Gaussian coarse solve only handles one RHS. l1-Jacobi supports
         // multivectors on CPU and GPU; use it in the scalar reference as well.
         amg->SetRelaxType(18);
         MFEM_VERIFY(!HYPRE_BoomerAMGSetCycleRelaxType(*amg, 18, 3),
                     "Setting auxiliary AMG coarse l1-Jacobi failed");
         // BoomerAMG gained multivector support with l1-Jacobi in hypre 2.26.
         // Earlier versions allocate scalar AMG work vectors even when
         // given multivector RHSs, so use separate scalar cycles there.
#if MFEM_HYPRE_VERSION >= 22600
         if (batch_components)
         {
            native_rhs_ = hypre_ParMultiVectorCreate(matrix->GetComm(),
                                                     matrix->GetGlobalNumRows(), matrix->GetRowStarts(),
                                                     components);
            native_solution_ = hypre_ParMultiVectorCreate(matrix->GetComm(),
                                                          matrix->GetGlobalNumRows(), matrix->GetRowStarts(),
                                                          components);
         }
#endif
      }
      const int n = fes.GetTrueVSize();
      for (int c = 0; c <= components; ++c) { offsets[c] = c * n; }
      blocks.reset(new BlockDiagonalPreconditioner(offsets));
      for (int c = 0; c < components; ++c)
      {
         blocks->SetDiagonalBlock(c, amg.get());
         for (int i = 0; i < ess_tdofs.Size(); ++i)
         {
            essential.Append(ess_tdofs[i] + c * n);
         }
      }
   }

   ~ComponentLORAMG() override
   {
#if MFEM_HYPRE_VERSION >= 22600
      if (native_rhs_) { hypre_ParVectorDestroy(native_rhs_); }
      if (native_solution_) { hypre_ParVectorDestroy(native_solution_); }
#endif
   }

   void SetOperator(const Operator &) override
   {
      MFEM_ABORT("Reconstruct ComponentLORAMG to update coefficients or geometry");
   }

   void Mult(const Vector &x, Vector &y) const override
   {
      y.UseDevice(true);
#if MFEM_HYPRE_VERSION >= 22600
      if (native_rhs_)
      {
         MFEM_VERIFY(x.Size() == Width() && y.Size() == Height(),
                     "Incorrect component auxiliary vector size");
         auto *rhs = hypre_ParVectorLocalVector(native_rhs_);
         auto *solution = hypre_ParVectorLocalVector(native_solution_);
         const auto memory_class = GetHypreMemoryClass();
         const auto location = GetHypreMemoryLocation();
         // Rebind borrowed buffers on every call; the hierarchy, multivector
         // strides and communication workspaces retain the component count.
         hypre_VectorData(rhs) = const_cast<real_t *>(
                                    x.GetMemory().Read(memory_class, x.Size()));
         hypre_VectorData(solution) = y.GetMemory().Write(memory_class, y.Size());
         hypre_VectorMemoryLocation(rhs) = location;
         hypre_VectorMemoryLocation(solution) = location;
         hypre_SeqVectorSetDataOwner(rhs, 0);
         hypre_SeqVectorSetDataOwner(solution, 0);
         if (!native_setup_)
         {
            MFEM_VERIFY(!hypre_ParVectorInitialize_v2(native_rhs_, location) &&
                        !hypre_ParVectorInitialize_v2(native_solution_, location),
                        "Initializing auxiliary AMG multivectors failed");
            MFEM_VERIFY(!HYPRE_BoomerAMGSetup(*amg, *matrix, native_rhs_,
                                              native_solution_),
                        "Setting up auxiliary multivector AMG failed");
            native_setup_ = true;
         }
         MFEM_VERIFY(!HYPRE_ParVectorSetConstantValues(native_solution_, 0.0),
                     "Zeroing auxiliary AMG initial guess failed");
         MFEM_VERIFY(!HYPRE_BoomerAMGSolve(*amg, *matrix, native_rhs_,
                                           native_solution_),
                     "Applying auxiliary multivector AMG failed");
      }
      else
#endif
      {
         blocks->Mult(x, y);
      }
      y.SetSubVector(essential, 0.0);
   }
};
}

MatrixFreeAMS::MatrixFreeAMS(
   ParBilinearForm &aform, Operator &oper, ParFiniteElementSpace &nd_fespace,
   ParFiniteElementSpace &h1_fespace_, Coefficient &alpha, Coefficient &beta,
   const Array<int> &nd_ess_tdofs, const Array<int> &h1_ess_tdofs,
   bool singular, real_t damping, bool batch_auxiliary)
   : Solver(oper.Height()), h1_fespace(&h1_fespace_), own_h1_fespace(false)
{
   auto *mesh = nd_fespace.GetParMesh();
   const int dim = mesh->Dimension();
   const auto *nd_fec = dynamic_cast<const ND_FECollection *>(nd_fespace.FEColl());
   const auto *h1_fec_ = dynamic_cast<const H1_FECollection *>
                         (h1_fespace->FEColl());
   MFEM_VERIFY(nd_fec && h1_fec_ && h1_fespace->GetParMesh() == mesh &&
               h1_fespace->GetVDim() == 1 &&
               h1_fespace->GetMaxElementOrder() == nd_fespace.GetMaxElementOrder(),
               "MatrixFreeAMS requires matching scalar H1 and ND spaces");
   MFEM_VERIFY(nd_fec->GetClosedBasisType() == BasisType::GaussLobatto &&
               nd_fec->GetOpenBasisType() == BasisType::GaussLegendre &&
               h1_fec_->GetBasisType() == BasisType::GaussLobatto,
               "MatrixFreeAMS PA transfers require Lobatto H1 and Lobatto/Legendre ND bases");
   MFEM_VERIFY(damping > 0.0 && damping <= 1.0, "Invalid Jacobi damping");

   MFEM_PERF_SCOPE("AMS::Setup");
   {
      MFEM_PERF_SCOPE("AMS::AssembleDiagonal");
      smoother = new OperatorJacobiSmoother(aform, nd_ess_tdofs, damping);
   }
   {
      MFEM_PERF_SCOPE("AMS::BuildVectorSpace");
      h1_fespace_d = new ParFiniteElementSpace(mesh, h1_fespace->FEColl(),
                                               dim, Ordering::byNODES);
   }
   pa_grad = nullptr;
   if (!singular)
   {
      pa_grad = new ParDiscreteLinearOperator(h1_fespace, &nd_fespace);
      pa_grad->SetAssemblyLevel(AssemblyLevel::PARTIAL);
      pa_grad->AddDomainInterpolator(new GradientInterpolator);
      pa_grad->Assemble();
      pa_grad->FormRectangularSystemMatrix(Gradient);
   }
   {
      MFEM_PERF_SCOPE("AMS::BuildPi");
      pa_interp = new ParDiscreteLinearOperator(h1_fespace_d, &nd_fespace);
      pa_interp->SetAssemblyLevel(AssemblyLevel::PARTIAL);
      pa_interp->AddDomainInterpolator(new IdentityInterpolator);
      pa_interp->Assemble();
      pa_interp->FormRectangularSystemMatrix(Pi);
   }

   Gspacesolver = singular ? nullptr : new ComponentLORAMG(
                     *h1_fespace, beta, nullptr, h1_ess_tdofs, 1);
   Pispacesolver = new ComponentLORAMG(*h1_fespace, alpha, &beta, h1_ess_tdofs,
                                       dim, batch_auxiliary);
   general_ams = new GeneralAMS(oper, *Pi, singular ? *Pi : *Gradient,
                                *Pispacesolver,
                                singular ? *Pispacesolver : *Gspacesolver,
                                *smoother, nd_ess_tdofs, singular);
}

MatrixFreeAMS::~MatrixFreeAMS()
{
   delete smoother;
   delete pa_grad;
   delete pa_interp;
   delete Gspacesolver;
   delete Pispacesolver;
   delete general_ams;
   if (own_h1_fespace) { delete h1_fespace; }
   delete h1_fespace_d;
   delete h1_fec;
}

} // namespace mfem

#endif
