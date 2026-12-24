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

namespace mixed_pa_basis
{

real_t scalarInput(const Vector &x)
{
   return x(0);
}

real_t constantInput(const Vector &)
{
   return 1.0;
}

void vectorInput(const Vector &x, Vector &v)
{
   v = 0.0;
   v(0) = x(0) * x(1);
}

void constantVectorInput(const Vector &, Vector &v)
{
   v = 0.0;
   v(0) = 1.0;
}

real_t nonConstantScalarCoefficient(const Vector &x)
{
   real_t value = 1.0 + 0.25 * x(0) - 0.5 * x(1);
   if (x.Size() > 2)
   {
      value += 0.3 * x(2);
   }
   return value;
}

void nonConstantVectorCoefficient(const Vector &x, Vector &v)
{
   const int dim = x.Size();
   v.SetSize(dim);
   for (int d = 0; d < dim; d++)
   {
      v(d) = 1.0 + 0.5 * (d + 1) * x(d) + 0.25 * x((d + 1) % dim);
   }
}

void perturbMesh(Mesh &mesh)
{
   Vector orig_vert, new_vert, vert_displ;
   mesh.GetVertices(orig_vert);
   new_vert.SetSize(orig_vert.Size());
   vert_displ.SetSize(orig_vert.Size());
   vert_displ.Randomize(9753);
   vert_displ -= 0.5;
   add(orig_vert, 0.02, vert_displ, new_vert);
   mesh.SetVertices(new_vert);
   mesh.NodesUpdated();
}

real_t maxAbsDifference(const Vector &x, const Vector &y)
{
   Vector diff(x);
   diff -= y;
   return diff.Normlinf();
}

struct ActionErrors
{
   real_t forward_error;
   real_t transpose_error;
};

ActionErrors compareMixedVectorGradient(int dim, bool test_hdiv,
                                        int trial_basis, int test_basis,
                                        bool constant)
{
   Mesh mesh = (dim == 2) ?
               Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL,
                                     true, 1.0, 1.0) :
               Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON,
                                     1.0, 1.0, 1.0);
   H1_FECollection h1_fec(3, dim, trial_basis);
   std::unique_ptr<FiniteElementCollection> test_fec;
   if (test_hdiv)
   {
      test_fec.reset(new RT_FECollection(2, dim, test_basis,
                                         BasisType::GaussLegendre));
   }
   else
   {
      test_fec.reset(new ND_FECollection(3, dim, test_basis,
                                         BasisType::GaussLegendre));
   }
   FiniteElementSpace trial_fes(&mesh, &h1_fec);
   FiniteElementSpace test_fes(&mesh, test_fec.get());

   ConstantCoefficient coeff(1.0);
   const Geometry::Type geom = (dim == 2) ? Geometry::SQUARE : Geometry::CUBE;
   const IntegrationRule &ir = IntRules.Get(geom, 10);

   MixedBilinearForm fa(&trial_fes, &test_fes);
   MixedBilinearForm pa(&trial_fes, &test_fes);
   pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);

   auto *fa_integ = new MixedVectorGradientIntegrator(coeff);
   auto *pa_integ = new MixedVectorGradientIntegrator(coeff);
   fa_integ->SetIntRule(&ir);
   pa_integ->SetIntRule(&ir);
   fa.AddDomainIntegrator(fa_integ);
   pa.AddDomainIntegrator(pa_integ);
   fa.Assemble();
   pa.Assemble();

   FunctionCoefficient input(constant ? constantInput : scalarInput);
   GridFunction x(&trial_fes);
   x.ProjectCoefficient(input);

   Vector y_fa(test_fes.GetVSize());
   Vector y_pa(test_fes.GetVSize());
   fa.Mult(x, y_fa);
   pa.Mult(x, y_pa);
   const real_t forward_error = maxAbsDifference(y_fa, y_pa);

   GridFunction z(&test_fes);
   z.Randomize(1234);
   Vector xt_fa(trial_fes.GetVSize());
   Vector xt_pa(trial_fes.GetVSize());
   fa.MultTranspose(z, xt_fa);
   pa.MultTranspose(z, xt_pa);
   const real_t transpose_error = maxAbsDifference(xt_fa, xt_pa);

   return {forward_error, transpose_error};
}

ActionErrors compareMixedVectorGradientPerturbed(int dim, bool test_hdiv)
{
   Mesh mesh = (dim == 2) ?
               Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL,
                                     true, 1.0, 1.0) :
               Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON,
                                     1.0, 1.0, 1.0);
   perturbMesh(mesh);
   H1_FECollection h1_fec(3, dim, BasisType::ClosedUniform);
   std::unique_ptr<FiniteElementCollection> test_fec;
   if (test_hdiv)
   {
      test_fec.reset(new RT_FECollection(2, dim, BasisType::GaussLobatto,
                                         BasisType::OpenUniform));
   }
   else
   {
      test_fec.reset(new ND_FECollection(3, dim, BasisType::GaussLobatto,
                                         BasisType::OpenUniform));
   }
   FiniteElementSpace trial_fes(&mesh, &h1_fec);
   FiniteElementSpace test_fes(&mesh, test_fec.get());

   FunctionCoefficient coeff(nonConstantScalarCoefficient);
   const Geometry::Type geom = (dim == 2) ? Geometry::SQUARE : Geometry::CUBE;
   const IntegrationRule &ir = IntRules.Get(geom, 10);

   MixedBilinearForm fa(&trial_fes, &test_fes);
   MixedBilinearForm pa(&trial_fes, &test_fes);
   pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);

   auto *fa_integ = new MixedVectorGradientIntegrator(coeff);
   auto *pa_integ = new MixedVectorGradientIntegrator(coeff);
   fa_integ->SetIntRule(&ir);
   pa_integ->SetIntRule(&ir);
   fa.AddDomainIntegrator(fa_integ);
   pa.AddDomainIntegrator(pa_integ);
   fa.Assemble();
   pa.Assemble();

   GridFunction x(&trial_fes);
   x.Randomize(1234);
   Vector y_fa(test_fes.GetVSize());
   Vector y_pa(test_fes.GetVSize());
   fa.Mult(x, y_fa);
   pa.Mult(x, y_pa);

   GridFunction z(&test_fes);
   z.Randomize(5678);
   Vector xt_fa(trial_fes.GetVSize());
   Vector xt_pa(trial_fes.GetVSize());
   fa.MultTranspose(z, xt_fa);
   pa.MultTranspose(z, xt_pa);

   return {maxAbsDifference(y_fa, y_pa), maxAbsDifference(xt_fa, xt_pa)};
}

real_t compareMixedVectorWeakCurl(int trial_basis, int test_basis,
                                  int trial_open, int test_open,
                                  bool constant)
{
   Mesh mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON,
                                     1.0, 1.0, 1.0);
   ND_FECollection trial_fec(3, 3, trial_basis, trial_open);
   ND_FECollection test_fec(3, 3, test_basis, test_open);
   FiniteElementSpace trial_fes(&mesh, &trial_fec);
   FiniteElementSpace test_fes(&mesh, &test_fec);

   ConstantCoefficient coeff(1.0);
   const IntegrationRule &ir = IntRules.Get(Geometry::CUBE, 8);

   MixedBilinearForm fa(&trial_fes, &test_fes);
   MixedBilinearForm pa(&trial_fes, &test_fes);
   pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);

   auto *fa_integ = new MixedVectorWeakCurlIntegrator(coeff);
   auto *pa_integ = new MixedVectorWeakCurlIntegrator(coeff);
   fa_integ->SetIntRule(&ir);
   pa_integ->SetIntRule(&ir);
   fa.AddDomainIntegrator(fa_integ);
   pa.AddDomainIntegrator(pa_integ);
   fa.Assemble();
   pa.Assemble();

   VectorFunctionCoefficient input(
      3, constant ? constantVectorInput : vectorInput);
   GridFunction x(&trial_fes);
   x.ProjectCoefficient(input);

   Vector y_fa(test_fes.GetVSize());
   Vector y_pa(test_fes.GetVSize());
   fa.Mult(x, y_fa);
   pa.Mult(x, y_pa);
   return maxAbsDifference(y_fa, y_pa);
}

ActionErrors compareMixedVectorWeakCurlHDiv(int order, int trial_basis,
                                            int test_basis,
                                            int trial_open, int test_open)
{
   Mesh mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON,
                                     1.0, 1.0, 1.0);
   RT_FECollection trial_fec(order - 1, 3, trial_basis, trial_open);
   ND_FECollection test_fec(order, 3, test_basis, test_open);
   FiniteElementSpace trial_fes(&mesh, &trial_fec);
   FiniteElementSpace test_fes(&mesh, &test_fec);

   ConstantCoefficient coeff(1.0);
   const IntegrationRule &ir = IntRules.Get(Geometry::CUBE, 2 * order + 4);
   MixedBilinearForm fa(&trial_fes, &test_fes);
   MixedBilinearForm pa(&trial_fes, &test_fes);
   pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);

   auto *fa_integ = new MixedVectorWeakCurlIntegrator(coeff);
   auto *pa_integ = new MixedVectorWeakCurlIntegrator(coeff);
   fa_integ->SetIntRule(&ir);
   pa_integ->SetIntRule(&ir);
   fa.AddDomainIntegrator(fa_integ);
   pa.AddDomainIntegrator(pa_integ);
   fa.Assemble();
   pa.Assemble();

   GridFunction x(&trial_fes);
   x.Randomize(1234);
   Vector y_fa(test_fes.GetVSize());
   Vector y_pa(test_fes.GetVSize());
   fa.Mult(x, y_fa);
   pa.Mult(x, y_pa);

   GridFunction z(&test_fes);
   z.Randomize(5678);
   Vector xt_fa(trial_fes.GetVSize());
   Vector xt_pa(trial_fes.GetVSize());
   fa.MultTranspose(z, xt_fa);
   pa.MultTranspose(z, xt_pa);

   return {maxAbsDifference(y_fa, y_pa), maxAbsDifference(xt_fa, xt_pa)};
}

real_t compareMixedVectorWeakCurlPerturbed(bool diagonal)
{
   Mesh mesh = Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON,
                                     1.0, 1.0, 1.0);
   perturbMesh(mesh);
   ND_FECollection trial_fec(3, 3, BasisType::GaussLobatto,
                             BasisType::GaussLegendre);
   ND_FECollection test_fec(3, 3, BasisType::ClosedUniform,
                            BasisType::OpenUniform);
   FiniteElementSpace trial_fes(&mesh, &trial_fec);
   FiniteElementSpace test_fes(&mesh, &test_fec);

   FunctionCoefficient scalar_coeff(nonConstantScalarCoefficient);
   VectorFunctionCoefficient diagonal_coeff(3, nonConstantVectorCoefficient);
   const IntegrationRule &ir = IntRules.Get(Geometry::CUBE, 8);

   MixedBilinearForm fa(&trial_fes, &test_fes);
   MixedBilinearForm pa(&trial_fes, &test_fes);
   pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);

   auto *fa_integ = diagonal ?
                    new MixedVectorWeakCurlIntegrator(diagonal_coeff) :
                    new MixedVectorWeakCurlIntegrator(scalar_coeff);
   auto *pa_integ = diagonal ?
                    new MixedVectorWeakCurlIntegrator(diagonal_coeff) :
                    new MixedVectorWeakCurlIntegrator(scalar_coeff);
   fa_integ->SetIntRule(&ir);
   pa_integ->SetIntRule(&ir);
   fa.AddDomainIntegrator(fa_integ);
   pa.AddDomainIntegrator(pa_integ);
   fa.Assemble();
   pa.Assemble();

   GridFunction x(&trial_fes);
   x.Randomize(1234);
   Vector y_fa(test_fes.GetVSize());
   Vector y_pa(test_fes.GetVSize());
   fa.Mult(x, y_fa);
   pa.Mult(x, y_pa);
   return maxAbsDifference(y_fa, y_pa);
}

ActionErrors compareVectorFEMass(int dim, bool trial_hdiv, bool test_hdiv,
                                 int trial_basis, int test_basis,
                                 int trial_open, int test_open,
                                 bool perturbed = false, bool diagonal = false)
{
   Mesh mesh = (dim == 2) ?
               Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL,
                                     true, 1.0, 1.0) :
               Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON,
                                     1.0, 1.0, 1.0);
   if (perturbed)
   {
      perturbMesh(mesh);
   }
   std::unique_ptr<FiniteElementCollection> trial_fec, test_fec;
   if (trial_hdiv)
   {
      trial_fec.reset(new RT_FECollection(2, dim, trial_basis, trial_open));
   }
   else
   {
      trial_fec.reset(new ND_FECollection(3, dim, trial_basis, trial_open));
   }
   if (test_hdiv)
   {
      test_fec.reset(new RT_FECollection(2, dim, test_basis, test_open));
   }
   else
   {
      test_fec.reset(new ND_FECollection(3, dim, test_basis, test_open));
   }
   FiniteElementSpace trial_fes(&mesh, trial_fec.get());
   FiniteElementSpace test_fes(&mesh, test_fec.get());

   ConstantCoefficient scalar_coeff(1.0);
   VectorFunctionCoefficient vector_coeff(dim, nonConstantVectorCoefficient);
   const Geometry::Type geom = (dim == 2) ? Geometry::SQUARE : Geometry::CUBE;
   const IntegrationRule &ir = IntRules.Get(geom, 8);

   MixedBilinearForm fa(&trial_fes, &test_fes);
   MixedBilinearForm pa(&trial_fes, &test_fes);
   pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);

   auto *fa_integ = diagonal ? new VectorFEMassIntegrator(vector_coeff) :
                    new VectorFEMassIntegrator(scalar_coeff);
   auto *pa_integ = diagonal ? new VectorFEMassIntegrator(vector_coeff) :
                    new VectorFEMassIntegrator(scalar_coeff);
   fa_integ->SetIntRule(&ir);
   pa_integ->SetIntRule(&ir);
   fa.AddDomainIntegrator(fa_integ);
   pa.AddDomainIntegrator(pa_integ);
   fa.Assemble();
   pa.Assemble();

   Vector x(trial_fes.GetVSize());
   x.Randomize(1234);
   Vector y_fa(test_fes.GetVSize()), y_pa(test_fes.GetVSize());
   fa.Mult(x, y_fa);
   pa.Mult(x, y_pa);

   Vector z(test_fes.GetVSize());
   z.Randomize(5678);
   Vector xt_fa(trial_fes.GetVSize()), xt_pa(trial_fes.GetVSize());
   fa.MultTranspose(z, xt_fa);
   pa.MultTranspose(z, xt_pa);

   return {maxAbsDifference(y_fa, y_pa), maxAbsDifference(xt_fa, xt_pa)};
}

TEST_CASE("MixedVectorGradient PA preserves trial closed basis",
          "[MixedVectorGradientIntegrator][PartialAssembly]")
{
   const int dim = GENERATE(2, 3);
   const bool test_hdiv = GENERATE(false, true);
   const int trial_basis = GENERATE(BasisType::GaussLobatto,
                                    BasisType::ClosedUniform);
   const int test_basis = GENERATE(BasisType::GaussLobatto,
                                   BasisType::ClosedUniform);
   const bool constant = GENERATE(false, true);
   CAPTURE(dim, test_hdiv, trial_basis, test_basis, constant);

   const ActionErrors error =
      compareMixedVectorGradient(dim, test_hdiv, trial_basis, test_basis,
                                 constant);
   CHECK(error.forward_error <= 1e-11);
   CHECK(error.transpose_error <= 1e-11);
}

TEST_CASE("MixedVectorGradient PA on perturbed mesh with varying coefficient",
          "[MixedVectorGradientIntegrator][PartialAssembly]")
{
   const int dim = GENERATE(2, 3);
   const bool test_hdiv = GENERATE(false, true);
   CAPTURE(dim, test_hdiv);

   const ActionErrors error =
      compareMixedVectorGradientPerturbed(dim, test_hdiv);
   CHECK(error.forward_error <= 1e-11);
   CHECK(error.transpose_error <= 1e-11);
}

TEST_CASE("MixedVectorWeakCurl PA preserves trial closed basis",
          "[MixedVectorWeakCurlIntegrator][PartialAssembly][GPU]")
{
   const int trial_basis = GENERATE(BasisType::GaussLobatto,
                                    BasisType::ClosedUniform);
   const int test_basis = GENERATE(BasisType::GaussLobatto,
                                   BasisType::ClosedUniform);
   const int trial_open = GENERATE(BasisType::GaussLegendre,
                                   BasisType::OpenUniform);
   const int test_open = GENERATE(BasisType::GaussLegendre,
                                  BasisType::OpenUniform);
   const bool constant = GENERATE(false, true);
   CAPTURE(trial_basis, test_basis, trial_open, test_open, constant);

   CHECK(compareMixedVectorWeakCurl(trial_basis, test_basis, trial_open,
                                    test_open, constant) <= 1e-11);
}

TEST_CASE("MixedVectorWeakCurl PA preserves Hdiv trial basis",
          "[MixedVectorWeakCurlIntegrator][PartialAssembly]")
{
   const int order = GENERATE(2, 3);
   const int trial_basis = GENERATE(BasisType::GaussLobatto,
                                    BasisType::ClosedUniform);
   const int test_basis = GENERATE(BasisType::GaussLobatto,
                                   BasisType::ClosedUniform);
   const int trial_open = GENERATE(BasisType::GaussLegendre,
                                   BasisType::OpenUniform);
   const int test_open = GENERATE(BasisType::GaussLegendre,
                                  BasisType::OpenUniform);
   CAPTURE(order, trial_basis, test_basis, trial_open, test_open);

   const ActionErrors error =
      compareMixedVectorWeakCurlHDiv(order, trial_basis, test_basis,
                                     trial_open, test_open);
   CHECK(error.forward_error <= 1e-11);
   CHECK(error.transpose_error <= 1e-11);
}

TEST_CASE("MixedVectorWeakCurl PA on perturbed mesh with varying coefficients",
          "[MixedVectorWeakCurlIntegrator][PartialAssembly]")
{
   const bool diagonal = GENERATE(false, true);
   CAPTURE(diagonal);

   CHECK(compareMixedVectorWeakCurlPerturbed(diagonal) <= 1e-11);
}

TEST_CASE("MixedVectorCurl PA preserves the test basis",
          "[MixedVectorCurlIntegrator][PartialAssembly][GPU]")
{
   const int closed = GENERATE(BasisType::GaussLobatto, BasisType::ClosedUniform);
   const int open = GENERATE(BasisType::GaussLegendre, BasisType::OpenUniform);
   // Exercise both the generic and specialized (D1D = 4, Q1D = 5) GPU paths.
   const int ir_order = GENERATE(6, 8);
   CAPTURE(closed, open, ir_order);

   Mesh mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
   ND_FECollection trial_fec(3, 3);
   FiniteElementSpace trial_fes(&mesh, &trial_fec);
   const IntegrationRule &ir = IntRules.Get(Geometry::CUBE, ir_order);
   ConstantCoefficient coeff(1.0);

   auto compare = [&](const FiniteElementCollection &test_fec, bool transpose)
   {
      FiniteElementSpace test_fes(&mesh, &test_fec);
      MixedBilinearForm fa(&trial_fes, &test_fes), pa(&trial_fes, &test_fes);
      pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      for (auto *form : {&fa, &pa})
      {
         auto *integ = new MixedVectorCurlIntegrator(coeff);
         integ->SetIntRule(&ir);
         form->AddDomainIntegrator(integ);
         form->Assemble();
      }
      Vector x(trial_fes.GetVSize());
      x.Randomize(1234);
      Vector y_fa(test_fes.GetVSize()), y_pa(test_fes.GetVSize());
      fa.Mult(x, y_fa);
      pa.Mult(x, y_pa);
      CHECK(y_pa.CheckFinite() == 0);
      CHECK(maxAbsDifference(y_fa, y_pa) <= 1e-11);
      if (transpose)
      {
         Vector z(test_fes.GetVSize());
         z.Randomize(5678);
         Vector xt_fa(trial_fes.GetVSize()), xt_pa(trial_fes.GetVSize());
         fa.MultTranspose(z, xt_fa);
         pa.MultTranspose(z, xt_pa);
         CHECK(xt_pa.CheckFinite() == 0);
         CHECK(maxAbsDifference(xt_fa, xt_pa) <= 1e-11);
      }
   };

   SECTION("ND to ND") { compare(ND_FECollection(3, 3, closed, open), false); }
   SECTION("ND to RT") { compare(RT_FECollection(2, 3, closed, open), true); }
}

TEST_CASE("VectorFEMass PA preserves mismatched bases",
          "[VectorFEMassIntegrator][PartialAssembly]")
{
   const int dim = GENERATE(2, 3);
   const bool trial_hdiv = GENERATE(false, true);
   const bool test_hdiv = GENERATE(false, true);
   const int trial_basis = GENERATE(BasisType::GaussLobatto,
                                    BasisType::ClosedUniform);
   const int test_basis = GENERATE(BasisType::GaussLobatto,
                                   BasisType::ClosedUniform);
   const int trial_open = GENERATE(BasisType::GaussLegendre,
                                   BasisType::OpenUniform);
   const int test_open = GENERATE(BasisType::GaussLegendre,
                                  BasisType::OpenUniform);
   CAPTURE(dim, trial_hdiv, test_hdiv, trial_basis, test_basis, trial_open,
           test_open);

   const ActionErrors error =
      compareVectorFEMass(dim, trial_hdiv, test_hdiv, trial_basis, test_basis,
                          trial_open, test_open);
   CHECK(error.forward_error <= 1e-11);
   CHECK(error.transpose_error <= 1e-11);
}

TEST_CASE("VectorFEMass PA transpose on perturbed mesh with mixed bases",
          "[VectorFEMassIntegrator][PartialAssembly]")
{
   const int dim = GENERATE(2, 3);
   const bool trial_hdiv = GENERATE(false, true);
   const int trial_basis = GENERATE(BasisType::GaussLobatto,
                                    BasisType::ClosedUniform);
   const int test_basis = GENERATE(BasisType::GaussLobatto,
                                   BasisType::ClosedUniform);
   const int trial_open = GENERATE(BasisType::GaussLegendre,
                                   BasisType::OpenUniform);
   const int test_open = GENERATE(BasisType::GaussLegendre,
                                  BasisType::OpenUniform);
   CAPTURE(dim, trial_hdiv, trial_basis, test_basis, trial_open, test_open);

   const ActionErrors error =
      compareVectorFEMass(dim, trial_hdiv, !trial_hdiv, trial_basis,
                          test_basis, trial_open, test_open, true, true);
   CHECK(error.forward_error <= 1e-11);
   CHECK(error.transpose_error <= 1e-11);
}

} // namespace mixed_pa_basis
