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

#include "mfem.hpp"
#include "unit_tests.hpp"

using namespace mfem;

namespace hybridization_blocks
{

void f_fun(const Vector &x, Vector &v)
{
   v = 0.0;
   for (int i = 0; i < x.Size(); i++) { v(i) = sin(M_PI*x(i)) + 0.3*x(0)*x(i); }
}

/// Hides the SparseMatrix type, so that only Mult() is available.
class WrappedOperator : public Operator
{
   std::unique_ptr<SparseMatrix> A;
public:
   explicit WrappedOperator(SparseMatrix *A_)
      : Operator(A_->Height()), A(A_) { }
   void Mult(const Vector &x, Vector &y) const override { A->Mult(x, y); }
};

enum class Blocks { Elements, Identity, Groups, Single };
enum class BlockSolver { Dense, CG };
enum class BlockMatrices
{
   FromElements, AssembleBlockMatrix, SetBlockOperator
};

/// The dense matrix of an Operator, column by column.
void ToDense(const Operator &A, DenseMatrix &Ad)
{
   const int n = A.Height();
   Ad.SetSize(n);
   Vector e(n), col(n);
   e = 0.0;
   for (int j = 0; j < n; j++)
   {
      e(j) = 1.0;
      A.Mult(e, col);
      Ad.SetCol(j, col);
      e(j) = 0.0;
   }
}

/// Solve with a dense direct solver.
void DenseSolve(const Operator &A, const Vector &B, Vector &X)
{
   DenseMatrix Ad;
   ToDense(A, Ad);
   DenseMatrixInverse inv(Ad);
   X.SetSize(B.Size());
   inv.Mult(B, X);
}

/// The sum of the element matrices of the elements in @a els, in the
/// numbering @a vdofs (signed global vdofs).
SparseMatrix *BlockMatrix(FiniteElementSpace &fes, const Array<int> &els,
                          const Array<int> &vdofs,
                          BilinearFormIntegrator &integ1,
                          BilinearFormIntegrator &integ2)
{
   // vdof_to_loc[v] = +/-(k+1) if vdof v is entry k of vdofs (with sign)
   Array<int> vdof_to_loc(fes.GetVSize());
   vdof_to_loc = 0;
   for (int k = 0; k < vdofs.Size(); k++)
   {
      const int v = vdofs[k];
      vdof_to_loc[(v >= 0) ? v : -1-v] = (v >= 0) ? k+1 : -(k+1);
   }
   SparseMatrix *A = new SparseMatrix(vdofs.Size());
   DenseMatrix elmat, elmat2;
   Array<int> el_vdofs, loc;
   for (int el : els)
   {
      const FiniteElement &fe = *fes.GetFE(el);
      ElementTransformation &T = *fes.GetElementTransformation(el);
      integ1.AssembleElementMatrix(fe, T, elmat);
      integ2.AssembleElementMatrix(fe, T, elmat2);
      elmat += elmat2;
      fes.GetElementVDofs(el, el_vdofs);
      loc.SetSize(el_vdofs.Size());
      for (int j = 0; j < el_vdofs.Size(); j++)
      {
         const int v = el_vdofs[j];
         const int l = vdof_to_loc[(v >= 0) ? v : -1-v];
         REQUIRE(l != 0);
         // element basis = sign(v) * global basis
         //               = sign(v) sign(l) * block basis
         const int k = (l > 0) ? l-1 : -l-1;
         loc[j] = ((v >= 0) == (l > 0)) ? k : -1-k;
      }
      A->AddSubMatrix(loc, loc, elmat, 0);
   }
   A->Finalize();
   return A;
}

/// Relative difference between the hybridized and the standard solution.
real_t Compare(Mesh &mesh, int order, Blocks blocks, BlockSolver block_solver,
               BlockMatrices block_matrices, bool matrix_free = false)
{
   const int dim = mesh.Dimension();
   RT_FECollection fec(order-1, dim);
   FiniteElementSpace fes(&mesh, &fec);
   Array<int> ess_tdof_list, ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;
   fes.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

   VectorFunctionCoefficient f(dim, f_fun);
   ConstantCoefficient one(1.0);
   LinearForm b(&fes);
   b.AddDomainIntegrator(new VectorFEDomainLFIntegrator(f));
   b.Assemble();

   // Standard solve
   GridFunction x_std(&fes);
   {
      x_std = 0.0;
      LinearForm b2(&fes);
      b2.AddDomainIntegrator(new VectorFEDomainLFIntegrator(f));
      b2.Assemble();
      BilinearForm a(&fes);
      a.AddDomainIntegrator(new DivDivIntegrator(one));
      a.AddDomainIntegrator(new VectorFEMassIntegrator(one));
      a.Assemble();
      OperatorPtr A;
      Vector B, X;
      a.FormLinearSystem(ess_tdof_list, x_std, b2, A, X, B);
      DenseSolve(*A, B, X);
      a.RecoverFEMSolution(X, b2, x_std);
   }

   // Hybridized solve. With block matrices given directly, the BilinearForm
   // has no integrators.
   GridFunction x(&fes);
   x = 0.0;
   BilinearForm a(&fes);
   if (block_matrices == BlockMatrices::FromElements)
   {
      a.AddDomainIntegrator(new DivDivIntegrator(one));
      a.AddDomainIntegrator(new VectorFEMassIntegrator(one));
   }
   DG_Interface_FECollection hfec(order-1, dim);
   FiniteElementSpace hfes(&mesh, &hfec);
   a.EnableHybridization(&hfes, new NormalTraceJumpIntegrator(),
                         ess_tdof_list);
   Hybridization &hb = *a.GetHybridization();

   const int NE = mesh.GetNE();
   Array<int> el_to_block(NE);
   Vector c(dim);
   for (int e = 0; e < NE; e++)
   {
      switch (blocks)
      {
         case Blocks::Elements: break;
         case Blocks::Identity: el_to_block[e] = e; break;
         case Blocks::Single: el_to_block[e] = 0; break;
         case Blocks::Groups:
            // 2 x 2 (x 2) groups of elements of the unit square (cube)
            mesh.GetElementCenter(e, c);
            el_to_block[e] = 0;
            for (int d = dim-1; d >= 0; d--)
            {
               el_to_block[e] = 2*el_to_block[e] + (c(d) > 0.5 ? 1 : 0);
            }
            break;
      }
   }
   if (blocks != Blocks::Elements) { hb.SetBlocks(el_to_block); }
   if (matrix_free) { hb.SetMatrixFreeH(); }
   if (block_solver == BlockSolver::CG)
   {
      hb.SetBlockSolverFactory([](int)
      {
         CGSolver *cg = new CGSolver;
         cg->SetRelTol(1e-15);
         cg->SetAbsTol(0.0);
         cg->SetMaxIter(5000);
         return new SolverBlockSolver(cg);
      });
   }

   a.Assemble();

   if (block_matrices != BlockMatrices::FromElements)
   {
      DivDivIntegrator divdiv(one);
      VectorFEMassIntegrator mass(one);
      Table block_to_el;
      Transpose(el_to_block, block_to_el, hb.GetNumBlocks());
      Array<int> vdofs, els;
      for (int blk = 0; blk < hb.GetNumBlocks(); blk++)
      {
         hb.GetBlockVDofs(blk, vdofs);
         block_to_el.GetRow(blk, els);
         // Reverse the numbering, to test that any numbering works
         Array<int> rvdofs(vdofs.Size());
         for (int k = 0; k < vdofs.Size(); k++)
         {
            rvdofs[k] = vdofs[vdofs.Size()-1-k];
         }
         SparseMatrix *A_b = BlockMatrix(fes, els, rvdofs, divdiv, mass);
         if (block_matrices == BlockMatrices::AssembleBlockMatrix)
         {
            hb.AssembleBlockMatrix(blk, rvdofs, *A_b);
            delete A_b;
         }
         else
         {
            hb.SetBlockOperator(blk, rvdofs, new WrappedOperator(A_b), true);
         }
      }
   }

   OperatorPtr A;
   Vector B, X;
   a.FormLinearSystem(ess_tdof_list, x, b, A, X, B);
   REQUIRE((dynamic_cast<SparseMatrix*>(A.Ptr()) == nullptr) == matrix_free);
   DenseSolve(*A, B, X);
   a.RecoverFEMSolution(X, b, x);

   x -= x_std;
   return x.Normlinf()/x_std.Normlinf();
}

TEST_CASE("Hybridization blocks", "[Hybridization]")
{
   auto dim = GENERATE(2, 3);
   const int order = (dim == 2) ? 2 : 1;
   const int n = (dim == 2) ? 4 : 2;
   Mesh mesh = (dim == 2) ?
               Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL) :
               Mesh::MakeCartesian3D(n, n, n, Element::HEXAHEDRON);
   auto mf = GENERATE(false, true);
   CAPTURE(dim, mf);

   SECTION("One block per element (default)")
   {
      REQUIRE(Compare(mesh, order, Blocks::Elements, BlockSolver::Dense,
                      BlockMatrices::FromElements, mf) < 1e-10);
   }
   SECTION("General blocks, dense block solver")
   {
      auto blocks = GENERATE(Blocks::Identity, Blocks::Groups, Blocks::Single);
      CAPTURE(int(blocks));
      REQUIRE(Compare(mesh, order, blocks, BlockSolver::Dense,
                      BlockMatrices::FromElements, mf) < 1e-10);
   }
   SECTION("General blocks, CG block solver")
   {
      REQUIRE(Compare(mesh, order, Blocks::Groups, BlockSolver::CG,
                      BlockMatrices::FromElements, mf) < 1e-8);
   }
   SECTION("Block matrices given directly")
   {
      auto block_matrices = GENERATE(BlockMatrices::AssembleBlockMatrix,
                                     BlockMatrices::SetBlockOperator);
      auto block_solver = GENERATE(BlockSolver::Dense, BlockSolver::CG);
      CAPTURE(int(block_matrices), int(block_solver));
      const real_t tol = (block_solver == BlockSolver::Dense) ? 1e-10 : 1e-8;
      REQUIRE(Compare(mesh, order, Blocks::Groups, block_solver,
                      block_matrices, mf) < tol);
   }
}

TEST_CASE("Hybridization matrix-free H", "[Hybridization]")
{
   auto blocks = GENERATE(Blocks::Elements, Blocks::Groups);
   CAPTURE(int(blocks));
   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   const int dim = 2, order = 2;
   RT_FECollection fec(order-1, dim);
   FiniteElementSpace fes(&mesh, &fec);
   Array<int> ess_tdof_list, ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;
   fes.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
   DG_Interface_FECollection hfec(order-1, dim);
   FiniteElementSpace hfes(&mesh, &hfec);
   ConstantCoefficient one(1.0);

   Array<int> el_to_block(mesh.GetNE());
   Vector c(dim);
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      mesh.GetElementCenter(e, c);
      el_to_block[e] = 2*(c(1) > 0.5) + (c(0) > 0.5);
   }

   std::unique_ptr<BilinearForm> a[2];
   for (int k = 0; k < 2; k++)
   {
      a[k].reset(new BilinearForm(&fes));
      a[k]->AddDomainIntegrator(new DivDivIntegrator(one));
      a[k]->AddDomainIntegrator(new VectorFEMassIntegrator(one));
      a[k]->EnableHybridization(&hfes, new NormalTraceJumpIntegrator(),
                                ess_tdof_list);
      if (blocks == Blocks::Groups)
      {
         a[k]->GetHybridization()->SetBlocks(el_to_block);
      }
      if (k == 1) { a[k]->GetHybridization()->SetMatrixFreeH(); }
      a[k]->Assemble();
      a[k]->Finalize();
   }
   const Operator &H = a[0]->GetHybridization()->GetOperator();
   const Operator &H_mf = a[1]->GetHybridization()->GetOperator();
   REQUIRE(dynamic_cast<const SparseMatrix*>(&H) != nullptr);
   REQUIRE(H.Height() == H_mf.Height());

   Vector x(H.Width()), y(H.Height()), y_mf(H.Height());
   x.Randomize(1);
   H.Mult(x, y);
   H_mf.Mult(x, y_mf);
   y_mf -= y;
   REQUIRE(y_mf.Normlinf() < 1e-12*y.Normlinf());
}

using PrecType = Hybridization::PreconditionerType;

TEST_CASE("Hybridization preconditioners", "[Hybridization]")
{
   auto blocks = GENERATE(Blocks::Elements, Blocks::Groups);
   auto prec_type = GENERATE(PrecType::LUMPED, PrecType::DIRICHLET);
   CAPTURE(int(blocks), int(prec_type));
   Mesh mesh = Mesh::MakeCartesian2D(8, 8, Element::QUADRILATERAL);
   const int dim = 2, order = 2;
   RT_FECollection fec(order-1, dim);
   FiniteElementSpace fes(&mesh, &fec);
   Array<int> ess_tdof_list, ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 0;
   ess_bdr[0] = 1; // also test essential dofs and natural boundaries
   fes.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
   DG_Interface_FECollection hfec(order-1, dim);
   FiniteElementSpace hfes(&mesh, &hfec);
   ConstantCoefficient one(1.0);

   // 2 x 2 blocks of 4 x 4 elements
   Array<int> el_to_block(mesh.GetNE());
   Vector c(dim);
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      mesh.GetElementCenter(e, c);
      el_to_block[e] = 2*(c(1) > 0.5) + (c(0) > 0.5);
   }

   // k = 0: assembled H, k = 1: matrix-free H
   std::unique_ptr<BilinearForm> a[2];
   for (int k = 0; k < 2; k++)
   {
      a[k].reset(new BilinearForm(&fes));
      a[k]->AddDomainIntegrator(new DivDivIntegrator(one));
      a[k]->AddDomainIntegrator(new VectorFEMassIntegrator(one));
      a[k]->EnableHybridization(&hfes, new NormalTraceJumpIntegrator(),
                                ess_tdof_list);
      Hybridization &hb = *a[k]->GetHybridization();
      if (blocks == Blocks::Groups) { hb.SetBlocks(el_to_block); }
      if (k == 1) { hb.SetMatrixFreeH(); }
      hb.SetPreconditionerType(prec_type);
      a[k]->Assemble();
      a[k]->Finalize();
   }
   const Operator &H = a[0]->GetHybridization()->GetOperator();
   Solver &P = a[0]->GetHybridization()->GetPreconditioner();
   Solver &P_mf = a[1]->GetHybridization()->GetPreconditioner();
   const int n = H.Height();
   REQUIRE(P.Height() == n);

   // The same preconditioner with the assembled and the matrix-free H
   Vector x(n), y(n), Px(n), Py(n), P_mf_x(n);
   x.Randomize(1);
   y.Randomize(2);
   P.Mult(x, Px);
   P.Mult(y, Py);
   P_mf.Mult(x, P_mf_x);
   P_mf_x -= Px;
   REQUIRE(P_mf_x.Normlinf() < 1e-12*Px.Normlinf());

   // Symmetric positive definite
   REQUIRE(std::abs((Px*y) - (Py*x)) < 1e-12*std::abs(Px*y));
   REQUIRE(Px*x > 0.0);

   // PCG converges to the solution of H X = B; with the Dirichlet
   // preconditioner in fewer iterations than CG. (For this H(div) problem
   // the lumped preconditioner does not reduce the iteration count.)
   Vector B(n), X_direct, X(n);
   B.Randomize(3);
   DenseSolve(H, B, X_direct);
   int iters[2];
   for (int k = 0; k < 2; k++)
   {
      CGSolver cg;
      cg.SetOperator(H);
      if (k == 1) { cg.SetPreconditioner(P); }
      cg.SetRelTol(1e-12);
      cg.SetMaxIter(2000);
      X = 0.0;
      cg.Mult(B, X);
      REQUIRE(cg.GetConverged());
      iters[k] = cg.GetNumIterations();
      X -= X_direct;
      REQUIRE(X.Normlinf() < 1e-8*X_direct.Normlinf());
   }
   CAPTURE(iters[0], iters[1]);
   if (prec_type == PrecType::DIRICHLET) { REQUIRE(iters[1] < iters[0]); }
}

TEST_CASE("Hybridization Dirichlet preconditioner, exact case",
          "[Hybridization]")
{
   // Two mirror-symmetric blocks, essential boundary conditions everywhere:
   // C acts only on the interface, C = M [I, -I] with S_1 = S_2, and the
   // Dirichlet preconditioner is the exact inverse of H.
   Mesh mesh = Mesh::MakeCartesian2D(8, 8, Element::QUADRILATERAL);
   const int dim = 2, order = 2;
   RT_FECollection fec(order-1, dim);
   FiniteElementSpace fes(&mesh, &fec);
   Array<int> ess_tdof_list, ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;
   fes.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
   DG_Interface_FECollection hfec(order-1, dim);
   FiniteElementSpace hfes(&mesh, &hfec);
   ConstantCoefficient one(1.0);

   Array<int> el_to_block(mesh.GetNE());
   Vector c(dim);
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      mesh.GetElementCenter(e, c);
      el_to_block[e] = (c(0) > 0.5);
   }
   BilinearForm a(&fes);
   a.AddDomainIntegrator(new DivDivIntegrator(one));
   a.AddDomainIntegrator(new VectorFEMassIntegrator(one));
   a.EnableHybridization(&hfes, new NormalTraceJumpIntegrator(),
                         ess_tdof_list);
   Hybridization &hb = *a.GetHybridization();
   hb.SetBlocks(el_to_block);
   hb.SetMatrixFreeH();
   hb.SetPreconditionerType(PrecType::DIRICHLET);
   a.Assemble();
   a.Finalize();

   const Operator &H = hb.GetOperator();
   Solver &P = hb.GetPreconditioner();
   Vector x(H.Height()), Hx(H.Height()), PHx(H.Height());
   x.Randomize(1);
   H.Mult(x, Hx);
   P.Mult(Hx, PHx);
   PHx -= x;
   REQUIRE(PHx.Normlinf() < 1e-10*x.Normlinf());
}

#ifdef MFEM_USE_MPI

TEST_CASE("Hybridization matrix-free H in parallel",
          "[Parallel][Hybridization]")
{
   // Conforming ParMesh (with one processor, the prolongation of the
   // multiplier space is then an IdentityOperator)
   auto blocks = GENERATE(Blocks::Elements, Blocks::Groups);
   CAPTURE(int(blocks));
   const int dim = 2, order = 2;
   Mesh smesh = Mesh::MakeCartesian2D(8, 8, Element::QUADRILATERAL);
   ParMesh mesh(MPI_COMM_WORLD, smesh);
   smesh.Clear();
   RT_FECollection fec(order-1, dim);
   ParFiniteElementSpace fes(&mesh, &fec);
   Array<int> ess_tdof_list, ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 0;
   ess_bdr[0] = 1;
   fes.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
   DG_Interface_FECollection hfec(order-1, dim);
   ParFiniteElementSpace hfes(&mesh, &hfec);
   ConstantCoefficient one(1.0);

   // 2 x 2 groups, intersected with the processor's elements
   Array<int> el_to_block(mesh.GetNE());
   Array<int> renum(4);
   renum = -1;
   int num_blocks = 0;
   Vector c(dim);
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      mesh.GetElementCenter(e, c);
      const int g = 2*(c(1) > 0.5) + (c(0) > 0.5);
      if (renum[g] < 0) { renum[g] = num_blocks++; }
      el_to_block[e] = renum[g];
   }

   // k = 0: assembled H, k = 1: matrix-free H
   std::unique_ptr<ParBilinearForm> a[2];
   OperatorHandle H[2];
   for (int k = 0; k < 2; k++)
   {
      a[k].reset(new ParBilinearForm(&fes));
      a[k]->AddDomainIntegrator(new DivDivIntegrator(one));
      a[k]->AddDomainIntegrator(new VectorFEMassIntegrator(one));
      a[k]->EnableHybridization(&hfes, new NormalTraceJumpIntegrator(),
                                ess_tdof_list);
      Hybridization &hb = *a[k]->GetHybridization();
      if (blocks == Blocks::Groups) { hb.SetBlocks(el_to_block); }
      if (k == 1) { hb.SetMatrixFreeH(); }
      hb.SetPreconditionerType(PrecType::DIRICHLET);
      a[k]->Assemble();
      a[k]->Finalize();
      hb.GetParallelMatrix(H[k]);
   }
   REQUIRE(H[0].As<HypreParMatrix>() != nullptr);
   const int n = H[0]->Height();
   REQUIRE(H[1]->Height() == n);

   Vector x(n), y(n), y_mf(n);
   x.Randomize(1 + Mpi::WorldRank());
   H[0]->Mult(x, y);
   H[1]->Mult(x, y_mf);
   y_mf -= y;
   const real_t y_norm =
      GlobalLpNorm(infinity(), y.Normlinf(), MPI_COMM_WORLD);
   REQUIRE(GlobalLpNorm(infinity(), y_mf.Normlinf(), MPI_COMM_WORLD) <
           1e-12*y_norm);

   // Deflated CG on the matrix-free H with the Dirichlet preconditioner:
   // the same solutions as CG, over a sequence of solves
   Solver &P = a[1]->GetHybridization()->GetPreconditioner();
   CGSolver cg(MPI_COMM_WORLD);
   DeflatedCGSolver dcg(MPI_COMM_WORLD);
   for (IterativeSolver *s : { (IterativeSolver*)&cg, (IterativeSolver*)&dcg })
   {
      s->SetOperator(*H[1]);
      s->SetPreconditioner(P);
      s->SetRelTol(1e-12);
      s->SetMaxIter(2000);
   }
   dcg.SetDeflationSize(8);
   dcg.SetRecycleSize(16);
   dcg.SetDeflationTarget(DeflatedCGSolver::DeflationTarget::LARGEST);
   Vector b(n), x_cg(n), x_dcg(n);
   for (int s = 0; s < 3; s++)
   {
      b.Randomize(10 + s + 100*Mpi::WorldRank());
      x_cg = 0.0;
      x_dcg = 0.0;
      cg.Mult(b, x_cg);
      dcg.Mult(b, x_dcg);
      REQUIRE(dcg.GetConverged());
      x_dcg -= x_cg;
      const real_t x_norm =
         GlobalLpNorm(infinity(), x_cg.Normlinf(), MPI_COMM_WORLD);
      REQUIRE(GlobalLpNorm(infinity(), x_dcg.Normlinf(), MPI_COMM_WORLD) <
              1e-8*x_norm);
   }
}

#endif // MFEM_USE_MPI

} // namespace hybridization_blocks
