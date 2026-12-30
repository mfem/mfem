// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
#include "mfem.hpp"
#include "fem/lor/lor_batched.hpp"
#include <cmath>
#include <iostream>
#ifndef MFEM_LOR_AMS_STANDALONE
#include "unit_tests.hpp"
#endif

#ifdef MFEM_USE_MPI
namespace
{
// Represent an equivalent user integrator that cannot use batched dispatch.
class LegacyVectorMass : public mfem::BilinearFormIntegrator
{
   mfem::VectorFEMassIntegrator mass;
public:
   explicit LegacyVectorMass(mfem::Coefficient &coefficient) : mass(coefficient) {}
   void SetIntRule(const mfem::IntegrationRule *rule) override
   {
      mfem::BilinearFormIntegrator::SetIntRule(rule);
      mass.SetIntRule(rule);
   }
   void AssembleElementMatrix(const mfem::FiniteElement &element,
                              mfem::ElementTransformation &transformation,
                              mfem::DenseMatrix &matrix) override
   {
      mass.AssembleElementMatrix(element, transformation, matrix);
   }
};

void CheckLegacyAMS(int dim)
{
   mfem::Mesh mesh = dim == 2
                     ? mfem::Mesh::MakeCartesian2D(2, 2, mfem::Element::QUADRILATERAL)
                     : mfem::Mesh::MakeCartesian3D(2, 2, 2, mfem::Element::HEXAHEDRON);
   mfem::ParMesh parallel_mesh(MPI_COMM_WORLD, mesh);
   mfem::ND_FECollection collection(2, dim, mfem::BasisType::GaussLobatto,
                                    mfem::BasisType::IntegratedGLL);
   mfem::ParFiniteElementSpace space(&parallel_mesh, &collection);
   mfem::ConstantCoefficient mass_coefficient(1.0), curl_coefficient(0.1);
   mfem::ParBilinearForm form(&space);
   form.AddDomainIntegrator(new LegacyVectorMass(mass_coefficient));
   form.AddDomainIntegrator(new mfem::CurlCurlIntegrator(curl_coefficient));
   MFEM_VERIFY(!mfem::BatchedLORAssembly::FormIsSupported(form),
               "the regression must exercise legacy LOR");
   mfem::Array<int> essential;
   // Keep the independent reference's form alive throughout its solver use.
   mfem::ParLORDiscretization reference(form, essential);
   mfem::LORSolver<mfem::HypreAMS> solver(form, essential);
   solver.GetSolver().SetPrintLevel(0);
   mfem::CGSolver cg(MPI_COMM_WORLD);
   cg.iterative_mode = false;
   cg.SetOperator(reference.GetAssembledMatrix());
   cg.SetPreconditioner(solver);
   cg.SetRelTol(1e-12);
   cg.SetAbsTol(0.0);
   cg.SetMaxIter(100);
   cg.SetPrintLevel(0);
   mfem::Vector input(space.GetTrueVSize()), expected(input.Size()),
        actual(input.Size());
   for (int pass = 0; pass < 2; ++pass)
   {
      for (int i = 0; i < input.Size(); ++i)
      {
         input[i] = std::sin(0.31 * (i + 1 + pass));
      }
      reference.GetAssembledMatrix().Mult(input, expected);
      // The temporary LOR form in the constructor has already been destroyed.
      cg.Mult(expected, actual);
      MFEM_VERIFY(cg.GetConverged(), "legacy LOR AMS preconditioned solve failed");
      MFEM_VERIFY(actual.CheckFinite() == 0,
                  "legacy LOR AMS produced nonfinite values");
      actual -= input;
      const double local_error = actual.Normlinf() / (1.0 + input.Normlinf());
      double error = 0.0;
      MPI_Allreduce(&local_error, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      MFEM_VERIFY(error < 2e-10, "legacy LOR AMS reference error: " << error);
   }
}
}

#ifdef MFEM_LOR_AMS_STANDALONE
int main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   {
      mfem::Device device(argc > 1 ? argv[1] : "cpu");
      mfem::Hypre::Init();
      CheckLegacyAMS(2);
      CheckLegacyAMS(3);
      int rank = 0;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      if (rank == 0) { std::cout << "Passed 2D/3D legacy LOR AMS lifetime checks.\n"; }
   }
   MPI_Finalize();
}
#else
TEST_CASE("Legacy LOR AMS matrix lifetime", "[Parallel][LOR][AMS]")
{
   CheckLegacyAMS(2);
   CheckLegacyAMS(3);
}
#endif
#endif
