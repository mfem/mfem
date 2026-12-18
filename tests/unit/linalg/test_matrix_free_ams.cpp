// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC.
// SPDX-License-Identifier: BSD-3-Clause
#include "mfem.hpp"
#include <cmath>
#include <iostream>
#ifdef HYPRE_USING_GPU
#include "_hypre_utilities.hpp"
#endif
#ifndef MFEM_MATRIX_FREE_AMS_STANDALONE
#include "unit_tests.hpp"
#endif

#ifdef MFEM_USE_MPI
namespace
{
double Norm(const mfem::Vector &v)
{
   return std::sqrt(mfem::InnerProduct(MPI_COMM_WORLD, v, v));
}

void CheckIdentityTransfers()
{
   using namespace mfem;
   for (int dim : {2, 3})
   {
      for (int order : {1, 2, 3, 4})
      {
         Mesh serial = dim == 2
                       ? Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL)
                       : Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON);
         ParMesh mesh(MPI_COMM_WORLD, serial);
         mesh.SetCurvature(2);
         mesh.Transform([](const Vector &x, Vector &y)
         {
            y = x;
            y[1] += 0.03 * x[0] * x[0];
         });
         H1_FECollection h1_fec(order, dim);
         ND_FECollection nd_fec(order, dim);
         for (int ordering : {Ordering::byNODES, Ordering::byVDIM})
         {
            ParFiniteElementSpace h1(&mesh, &h1_fec, dim, ordering);
            ParFiniteElementSpace nd(&mesh, &nd_fec);
            ParDiscreteLinearOperator assembled(&h1, &nd), pa(&h1, &nd);
            assembled.AddDomainInterpolator(new IdentityInterpolator);
            assembled.Assemble();
            assembled.Finalize();
            pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);
            pa.AddDomainInterpolator(new IdentityInterpolator);
            pa.Assemble();
            OperatorPtr full, partial;
            full.Reset(assembled.ParallelAssemble());
            pa.FormRectangularSystemMatrix(partial);
            for (bool transpose : {false, true})
            {
               Vector x(transpose ? full->Height() : full->Width());
               Vector expected(transpose ? full->Width() : full->Height());
               Vector actual(expected.Size());
               x.Randomize(19);
               if (transpose)
               {
                  full->MultTranspose(x, expected);
                  partial->MultTranspose(x, actual);
               }
               else
               {
                  full->Mult(x, expected);
                  partial->Mult(x, actual);
               }
               actual -= expected;
               MFEM_VERIFY(Norm(actual) < 1e-12 * Norm(expected),
                           "PA identity differs from assembled transfer: dim=" << dim
                           << " order=" << order << " transpose=" << transpose);
            }
         }
      }
   }
}

void CheckMatrixFreeAMS(bool singular, bool legacy, int dim = 3)
{
   using namespace mfem;
#ifdef HYPRE_USING_GPU
   // Separate GPU AMG setups consume different random coarsening priorities.
   // Use hypre's reproducible host-generated priorities for this equality
   // check; assembly, coarsening, relaxation and solves still run on the GPU.
   struct ReproducibleCoarsening
   {
      HYPRE_Int previous = hypre_HandleUseGpuRand(hypre_handle());
      ReproducibleCoarsening() { HYPRE_SetUseGpuRand(0); }
      ~ReproducibleCoarsening() { HYPRE_SetUseGpuRand(previous); }
   } reproducible_coarsening;
#endif
   Mesh serial = dim == 2
                 ? Mesh::MakeCartesian2D(3, 2, Element::QUADRILATERAL)
                 : Mesh::MakeCartesian3D(3, 2, 2, Element::HEXAHEDRON);
   ParMesh mesh(MPI_COMM_WORLD, serial);
   // Exercise nonconstant geometry and rebuild with changed material values.
   mesh.SetCurvature(2);
   mesh.Transform([](const Vector &x, Vector &y)
   {
      y = x;
      y[1] += 0.03 * x[0] * x[0];
   });
   ND_FECollection nd_fec(2, dim);
   H1_FECollection h1_fec(2, dim);
   ParFiniteElementSpace nd(&mesh, &nd_fec), h1(&mesh, &h1_fec);
   Array<int> attributes(mesh.bdr_attributes.Max());
   attributes = 0;
   attributes[0] = 1; // Mixed essential/natural boundaries.
   Array<int> nd_ess, h1_ess;
   nd.GetEssentialTrueDofs(attributes, nd_ess);
   h1.GetEssentialTrueDofs(attributes, h1_ess);

   for (double value : {1.0, 3.0})
   {
      ConstantCoefficient alpha(value), beta(singular ? 0.0 : 2.0 * value);
      ParBilinearForm form(&nd);
      form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      form.AddDomainIntegrator(new CurlCurlIntegrator(alpha));
      form.AddDomainIntegrator(new VectorFEMassIntegrator(beta));
      form.Assemble();
      OperatorPtr A;
      form.FormSystemMatrix(nd_ess, A);
      std::unique_ptr<MatrixFreeAMS> preconditioner;
      if (legacy)
      {
         preconditioner.reset(new MatrixFreeAMS(form, *A, nd, &alpha, &beta,
                                                nullptr, attributes));
      }
      else
      {
         preconditioner.reset(new MatrixFreeAMS(form, *A, nd, h1, alpha, beta,
                                                nd_ess, h1_ess, singular));
      }
      const int n = A->Height();
      Vector exact(n), rhs(n), solution(n), residual(n), first(n), second(n);
      exact.UseDevice(true);
      solution.UseDevice(true);
      first.UseDevice(true);
      second.UseDevice(true);
      auto data = exact.HostWrite();
      for (int i = 0; i < n; ++i) { data[i] = std::sin(0.17 * (i + 1)); }
      A->Mult(exact, rhs);
      preconditioner->Mult(rhs, first);
      preconditioner->Mult(rhs, second);
      second -= first;
      MFEM_VERIFY(Norm(second) <= 1e-12 * std::max(1.0, Norm(first)),
                  "Repeated MatrixFreeAMS applications changed their result");
      if (!legacy)
      {
         MatrixFreeAMS scalar(form, *A, nd, h1, alpha, beta, nd_ess, h1_ess,
                              singular, 0.25, false);
         scalar.Mult(rhs, second);
         second -= first;
         MFEM_VERIFY(Norm(second) <= 1e-11 * std::max(1.0, Norm(first)),
                     "Batched auxiliary AMG differs from scalar l1-Jacobi cycles");
         // Rebind both RHS and output storage after host inspection, and use
         // different data to detect stale pointers or an uncleared initial guess.
         Vector changed_rhs(rhs), reference(n);
         reference.UseDevice(true);
         changed_rhs.Add(0.25, exact);
         preconditioner->Mult(changed_rhs, second);
         scalar.Mult(changed_rhs, reference);
         second -= reference;
         MFEM_VERIFY(Norm(second) <= 1e-11 * std::max(1.0, Norm(reference)),
                     "Batched auxiliary AMG failed after rebinding its buffers");
      }
      // Essential equations are identity rows of the constrained operator.
      const auto values = first.HostRead();
      const auto expected = rhs.HostRead();
      for (int i : nd_ess)
      {
         MFEM_VERIFY(std::abs(values[i] - expected[i]) < 1e-11,
                     "MatrixFreeAMS changed an essential equation");
      }
      GMRESSolver gmres(MPI_COMM_WORLD);
      FGMRESSolver flexible(MPI_COMM_WORLD);
      gmres.SetKDim(250);
      flexible.SetKDim(250);
      // The legacy constructor uses an inner CG step: its action is nonlinear.
      // The new fixed V-cycle path is exercised with ordinary GMRES.
      IterativeSolver &solver = legacy ? static_cast<IterativeSolver &>(flexible)
                                : static_cast<IterativeSolver &>(gmres);
      solver.SetMaxIter(600);
      solver.SetRelTol(1e-11);
      solver.SetAbsTol(1e-13);
      solver.SetPrintLevel(-1);
      solver.SetOperator(*A);
      solver.SetPreconditioner(*preconditioner);
      solution = 0.0;
      solver.Mult(rhs, solution);
      A->Mult(solution, residual);
      residual -= rhs;
      const double relative_residual = Norm(residual) / Norm(rhs);
      int rank = 0;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      if (rank == 0)
      {
         std::cout << "dimension=" << dim << " singular=" << singular << " legacy=" <<
                   legacy
                   << " coefficient=" << value << " iterations=" << solver.GetNumIterations()
                   << " converged=" << solver.GetConverged()
                   << " true relative residual=" << relative_residual << std::endl;
      }
      MFEM_VERIFY(solver.GetConverged() && relative_residual < 1e-8,
                  "MatrixFreeAMS failed the manufactured-system true residual check");
   }
}
}

#ifdef MFEM_MATRIX_FREE_AMS_STANDALONE
int main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   {
      mfem::Device device(argc > 1 ? argv[1] : "cpu");
      mfem::Hypre::Init();
      mfem::Device::SetGPUAwareMPI(false);
      HYPRE_SetGpuAwareMPI(0);
      CheckIdentityTransfers();
      CheckMatrixFreeAMS(true, false);
      CheckMatrixFreeAMS(false, false);
      CheckMatrixFreeAMS(false, true);
      CheckMatrixFreeAMS(false, false, 2);
      int rank = 0;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      if (rank == 0) { std::cout << "MatrixFreeAMS residual, boundary, and lifetime checks passed.\n"; }
   }
   MPI_Finalize();
}
#else
TEST_CASE("MatrixFreeAMS identity transfers", "[Parallel][AMS][GPU]")
{
   CheckIdentityTransfers();
}

TEST_CASE("MatrixFreeAMS scalar auxiliary solves", "[Parallel][AMS][GPU]")
{
   CheckMatrixFreeAMS(true, false);
   CheckMatrixFreeAMS(false, false);
   CheckMatrixFreeAMS(false, true);
   CheckMatrixFreeAMS(false, false, 2);
}
#endif
#endif
