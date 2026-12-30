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
#include "fem/integ/bilininteg_elasticity_kernels.hpp"
#include "unit_tests.hpp"
#include <limits>
#include <string>

using namespace mfem;

namespace elasticity_pa
{

constexpr real_t q_lambda = 2.3;
constexpr real_t q_mu = 0.7;

real_t MaterialFunction(const Vector &x)
{
   real_t value =
      1.45 + 0.19 * sin(2.0 * M_PI * x[0])
      + 0.13 * cos(3.0 * M_PI * x[1]);
   if (x.Size() == 3)
   {
      value += 0.08 * x[2] + 0.05 * sin(M_PI * x[2]);
   }
   return value;
}

MFEM_HOST_DEVICE inline int ComponentVDof(const int dof,
                                          const int component,
                                          const int ndofs,
                                          const int vdim,
                                          const int bynodes)
{
   return vdim == 1 ? dof
          : (bynodes ? dof + ndofs * component : component + vdim * dof);
}

void FillVector(Vector &v, const int seed)
{
   const int n = v.Size();
   const real_t s = seed + 1;
   auto *data = v.Write();
   mfem::forall(n, [=] MFEM_HOST_DEVICE (int i)
   {
      const real_t k = i + 1;
      data[i] = sin((0.31 + 0.017 * s) * k)
                + 0.23 * cos((0.13 + 0.011 * s) * k) + 0.001 * s;
   });
}

void ScatterScalarComponent(const Vector &scalar,
                            Vector &vector,
                            const FiniteElementSpace &vector_fes,
                            const int component)
{
   const int n = scalar.Size();
   const int ndofs = vector_fes.GetNDofs();
   const int vdim = vector_fes.GetVDim();
   const int bynodes = vector_fes.GetOrdering() == Ordering::byNODES;
   vector = 0.0;
   const auto *src = scalar.Read();
   auto *dest = vector.ReadWrite();
   mfem::forall(n, [=] MFEM_HOST_DEVICE(int k)
   {
      dest[ComponentVDof(k, component, ndofs, vdim, bynodes)] = src[k];
   });
}

void GatherScalarComponent(const Vector &vector,
                           Vector &scalar,
                           const FiniteElementSpace &vector_fes,
                           const int component)
{
   const int n = scalar.Size();
   const int ndofs = vector_fes.GetNDofs();
   const int vdim = vector_fes.GetVDim();
   const int bynodes = vector_fes.GetOrdering() == Ordering::byNODES;
   const auto *src = vector.Read();
   auto *dest = scalar.Write();
   mfem::forall(n, [=] MFEM_HOST_DEVICE(int k)
   {
      dest[k] = src[ComponentVDof(k, component, ndofs, vdim, bynodes)];
   });
}

void RequireClose(const Vector &actual, const Vector &expected)
{
   Vector difference(actual);
   difference -= expected;
   REQUIRE(difference.Norml2() == MFEM_Approx(0.0));
}

Mesh MakeMesh(const int dim)
{
   constexpr int n = 2;
   if (dim == 2)
   {
      return Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, 1, 1.2, 0.9);
   }
   return Mesh::MakeCartesian3D(n, n, n, Element::HEXAHEDRON, 1.2, 0.9, 1.1);
}

Mesh MakeCurvedMesh(const int dim)
{
   Mesh mesh = MakeMesh(dim);
   mesh.SetCurvature(1);
   return mesh;
}

// Scale and shift the nodal x coordinate, then drop cached geometric factors
void MoveNodes(Mesh &mesh, const real_t x_scale, const real_t x_shift)
{
   GridFunction &nodes = *mesh.GetNodes();
   const FiniteElementSpace &fes = *mesh.GetNodalFESpace();
   const int dim = mesh.SpaceDimension();
   const int n = fes.GetNDofs();
   const bool bynodes = fes.GetOrdering() == Ordering::byNODES;
   real_t *coords = nodes.HostReadWrite();
   for (int i = 0; i < n; ++i)
   {
      const int ix = bynodes ? i : dim * i;
      coords[ix] = x_scale * coords[ix] + x_shift;
   }
   mesh.NodesUpdated();
}

void RequireBlockAction(const Operator &block, const Operator &full,
                        const Vector &x_scalar, FiniteElementSpace &vector_fes,
                        const int i, const int j)
{
   Vector x_vector(vector_fes.GetVSize());
   Vector y_vector(vector_fes.GetVSize());
   Vector y_block(x_scalar.Size());
   Vector y_reference(x_scalar.Size());

   ScatterScalarComponent(x_scalar, x_vector, vector_fes, j);
   y_vector = 0.0;
   full.Mult(x_vector, y_vector);

   y_block = 0.0;
   block.Mult(x_scalar, y_block);
   GatherScalarComponent(y_vector, y_reference, vector_fes, i);
   RequireClose(y_block, y_reference);
}

void AddElasticityAndMass(BilinearForm &form,
                          Coefficient &material,
                          Coefficient &mass,
                          const bool elasticity_first)
{
   if (elasticity_first)
   {
      form.AddDomainIntegrator(
         new ElasticityIntegrator(material, q_lambda, q_mu));
      form.AddDomainIntegrator(new VectorMassIntegrator(mass));
   }
   else
   {
      form.AddDomainIntegrator(new VectorMassIntegrator(mass));
      form.AddDomainIntegrator(
         new ElasticityIntegrator(material, q_lambda, q_mu));
   }
}

TEST_CASE("Elasticity tensor PA kernel specializations",
          "[ElasticityPA][Specializations]")
{
   ElasticityIntegrator::AddSpecialization<2, 2, 5>();
   ElasticityIntegrator::AddSpecialization<3, 2, 5>();

   const auto &table = ElasticityIntegrator::ApplyPAKernels::GetDispatchTable();
   REQUIRE(table.at({2, 2, 5}) ==
           (internal::ElasticityAddMultPATensor2D_<2, 5>));
   REQUIRE(table.at({3, 2, 5}) ==
           (internal::ElasticityAddMultPATensor3D_<2, 5>));
}

TEST_CASE("Elasticity PA action and diagonal",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const int dim = GENERATE(2, 3);
   const int order = GENERATE(1, 2);
   CAPTURE(dim, order);

   Mesh mesh = MakeMesh(dim);
   H1_FECollection fec(order, dim);
   FiniteElementSpace vector_fes(&mesh, &fec, dim, Ordering::byNODES);
   FunctionCoefficient material(MaterialFunction);

   BilinearForm pa_form(&vector_fes);
   pa_form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   pa_form.AddDomainIntegrator(
      new ElasticityIntegrator(material, q_lambda, q_mu));
   pa_form.Assemble();

   BilinearForm full_form(&vector_fes);
   full_form.AddDomainIntegrator(
      new ElasticityIntegrator(material, q_lambda, q_mu));
   full_form.Assemble();
   full_form.Finalize();

   Vector x(vector_fes.GetVSize());
   Vector y_pa(vector_fes.GetVSize());
   Vector y_full(vector_fes.GetVSize());
   FillVector(x, 1);
   y_pa = 0.0;
   y_full = 0.0;
   pa_form.Mult(x, y_pa);
   full_form.Mult(x, y_full);
   RequireClose(y_pa, y_full);

   Vector diagonal_pa(vector_fes.GetVSize());
   Vector diagonal_full(vector_fes.GetVSize());
   pa_form.AssembleDiagonal(diagonal_pa);
   full_form.SpMat().GetDiag(diagonal_full);
   RequireClose(diagonal_pa, diagonal_full);
}

TEST_CASE("Elasticity PA diagonal accumulation",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const int dim = GENERATE(2, 3);
   const int order = GENERATE(1, 2);
   CAPTURE(dim, order);

   Mesh mesh = MakeMesh(dim);
   H1_FECollection fec(order, dim);
   FiniteElementSpace vector_fes(&mesh, &fec, dim, Ordering::byNODES);
   FunctionCoefficient material(MaterialFunction);

   ElasticityIntegrator integrator(material, q_lambda, q_mu);
   integrator.AssemblePA(vector_fes);

   const int scalar_dofs = vector_fes.GetTypicalFE()->GetDof();
   const int e_size = scalar_dofs * dim * vector_fes.GetNE();

   Vector contribution(e_size);
   contribution = 0.0;
   integrator.AssembleDiagonalPA(contribution);

   Vector accumulated(e_size);
   FillVector(accumulated, 3);
   Vector expected(accumulated);
   expected += contribution;
   integrator.AssembleDiagonalPA(accumulated);

   RequireClose(accumulated, expected);
}

TEST_CASE("Element assembly invalidates a shared elasticity PA integrator",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const bool tensor = GENERATE(true, false);
   CAPTURE(tensor);
   Mesh mesh = tensor ? MakeMesh(2) :
               Mesh::MakeCartesian2D(2, 2, Element::TRIANGLE);
   H1_FECollection collection(2, 2);
   FiniteElementSpace space(&mesh, &collection, 2);
   FunctionCoefficient material(MaterialFunction);
   ElasticityIntegrator shared(material, q_lambda, q_mu);
   BilinearForm partial(&space), element(&space);
   partial.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   element.SetAssemblyLevel(AssemblyLevel::ELEMENT);
   partial.UseExternalIntegrators();
   element.UseExternalIntegrators();
   partial.AddDomainIntegrator(&shared);
   element.AddDomainIntegrator(&shared);
   partial.Assemble();
   shared.SetIntRule(&IntRules.Get(mesh.GetTypicalElementGeometry(), 7));
   element.Assemble();

   Vector input(space.GetVSize()), actual(input.Size()), expected(input.Size());
   FillVector(input, 5);
#ifdef MFEM_USE_EXCEPTIONS
   const auto stale =
      Catch::Matchers::Contains("Reassemble the elasticity parent");
   REQUIRE_THROWS_WITH(partial.Mult(input, actual), stale);
   REQUIRE_THROWS_WITH(partial.MultTranspose(input, actual), stale);
   REQUIRE_THROWS_WITH(partial.AssembleDiagonal(actual), stale);
#endif
   partial.Assemble();
   element.Mult(input, expected);
   partial.Mult(input, actual);
   RequireClose(actual, expected);
   partial.MultTranspose(input, actual);
   RequireClose(actual, expected);
   element.AssembleDiagonal(expected);
   partial.AssembleDiagonal(actual);
   RequireClose(actual, expected);
}

TEST_CASE("Element assembly invalidates a shared elasticity component basis",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   Mesh mesh = MakeMesh(2);
   H1_FECollection lobatto(3, 2), uniform(3, 2, BasisType::ClosedUniform);
   FiniteElementSpace scalar(&mesh, &lobatto), other(&mesh, &uniform);
   FiniteElementSpace vector_space(&mesh, &lobatto, 2);
   FunctionCoefficient material(MaterialFunction);
   ElasticityIntegrator parent(material, q_lambda, q_mu);
   ElasticityComponentIntegrator component(parent, 0, 1);
   BilinearForm partial(&scalar), element(&other);
   partial.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   element.SetAssemblyLevel(AssemblyLevel::ELEMENT);
   partial.UseExternalIntegrators();
   element.UseExternalIntegrators();
   partial.AddDomainIntegrator(&component);
   element.AddDomainIntegrator(&component);
   partial.Assemble();
   element.Assemble();

   Vector input(scalar.GetVSize());
   FillVector(input, 5);
#ifdef MFEM_USE_EXCEPTIONS
   Vector output(input.Size());
   const auto stale =
      Catch::Matchers::Contains("Reassemble the elasticity component");
   REQUIRE_THROWS_WITH(partial.Mult(input, output), stale);
   REQUIRE_THROWS_WITH(partial.MultTranspose(input, output), stale);
#endif
   partial.Assemble();
   BilinearForm full(&vector_space);
   full.AddDomainIntegrator(new ElasticityIntegrator(material, q_lambda, q_mu));
   full.Assemble();
   full.Finalize();
   RequireBlockAction(partial, full, input, vector_space, 0, 1);
   RequireBlockAction(TransposeOperator(partial), full, input, vector_space, 1, 0);
}

TEST_CASE("Elasticity PA multi-integrator diagonal",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const int dim = GENERATE(2, 3);
   const int order = GENERATE(1, 2);
   CAPTURE(dim, order);

   Mesh mesh = MakeMesh(dim);
   H1_FECollection fec(order, dim);
   FiniteElementSpace vector_fes(&mesh, &fec, dim, Ordering::byNODES);
   FunctionCoefficient material(MaterialFunction);
   ConstantCoefficient mass_coefficient(0.37);

   BilinearForm full_form(&vector_fes);
   AddElasticityAndMass(full_form, material, mass_coefficient, true);
   full_form.Assemble();
   full_form.Finalize();
   Vector diagonal_full(vector_fes.GetVSize());
   full_form.SpMat().GetDiag(diagonal_full);

   BilinearForm pa_elasticity_first(&vector_fes);
   pa_elasticity_first.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   AddElasticityAndMass(pa_elasticity_first, material, mass_coefficient, true);
   pa_elasticity_first.Assemble();
   Vector diagonal_elasticity_first(vector_fes.GetVSize());
   pa_elasticity_first.AssembleDiagonal(diagonal_elasticity_first);

   BilinearForm pa_mass_first(&vector_fes);
   pa_mass_first.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   AddElasticityAndMass(pa_mass_first, material, mass_coefficient, false);
   pa_mass_first.Assemble();
   Vector diagonal_mass_first(vector_fes.GetVSize());
   pa_mass_first.AssembleDiagonal(diagonal_mass_first);

   RequireClose(diagonal_elasticity_first, diagonal_full);
   RequireClose(diagonal_mass_first, diagonal_full);
   RequireClose(diagonal_mass_first, diagonal_elasticity_first);
}

TEST_CASE("Elasticity component PA", "[PartialAssembly][ElasticityPA][GPU]")
{
   const int dim = GENERATE(2, 3);
   const int order = GENERATE(1, 2);
   CAPTURE(dim, order);

   Mesh mesh = MakeMesh(dim);
   H1_FECollection fec(order, dim);
   FiniteElementSpace scalar_fes(&mesh, &fec, 1, Ordering::byNODES);
   FiniteElementSpace vector_fes(&mesh, &fec, dim, Ordering::byNODES);
   FunctionCoefficient material(MaterialFunction);

   BilinearForm full_form(&vector_fes);
   full_form.AddDomainIntegrator(
      new ElasticityIntegrator(material, q_lambda, q_mu));
   full_form.Assemble();
   full_form.Finalize();

   // Deliberately do not call parent.AssemblePA(vector_fes). The first
   // component assembly must initialize the shared parent state correctly.
   ElasticityIntegrator parent(material, q_lambda, q_mu);

   Vector x_scalar(scalar_fes.GetVSize());
   Vector x_vector(vector_fes.GetVSize());
   Vector y_vector(vector_fes.GetVSize());
   Vector y_block(scalar_fes.GetVSize());
   Vector y_reference(scalar_fes.GetVSize());

   for (int j = 0; j < dim; ++j)
   {
      FillVector(x_scalar, 10 + j);
      ScatterScalarComponent(x_scalar, x_vector, vector_fes, j);

      y_vector = 0.0;
      full_form.Mult(x_vector, y_vector);

      for (int i = 0; i < dim; ++i)
      {
         CAPTURE(i, j);
         BilinearForm component_form(&scalar_fes);
         component_form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
         component_form.AddDomainIntegrator(
            new ElasticityComponentIntegrator(parent, i, j));
         component_form.Assemble();

         y_block = 0.0;
         component_form.Mult(x_scalar, y_block);
         GatherScalarComponent(y_vector, y_reference, vector_fes, i);
         RequireClose(y_block, y_reference);
      }
   }
}

TEST_CASE("Copies of an elasticity component preserve its PA state",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const auto type = GENERATE(Element::TRIANGLE, Element::TETRAHEDRON);
   Mesh mesh = type == Element::TRIANGLE ? Mesh::MakeCartesian2D(2, 1, type) :
               Mesh::MakeCartesian3D(1, 1, 1, type);
   const int dim = mesh.Dimension();
   H1_FECollection collection(2, dim);
   FiniteElementSpace space(&mesh, &collection);
   ConstantCoefficient material(1.0);
   ElasticityIntegrator parent(material, q_lambda, q_mu);
   ElasticityComponentIntegrator original(parent, 0, 1);
   const auto &rule = IntRules.Get(mesh.GetTypicalElementGeometry(), 4);
   original.SetIntRule(&rule);
   ElasticityComponentIntegrator unassembled(original);
   REQUIRE(unassembled.GetIntRule() == &rule);
   unassembled.AssemblePA(space);
   original.AssemblePA(space);

   ElasticityComponentIntegrator assembled(original);
   Vector input(space.GetNE()*space.GetTypicalFE()->GetDof());
   Vector expected(input.Size()), actual(input.Size());
   FillVector(input, 2);
   for (const auto *copy : {&assembled, &unassembled})
   {
      expected = 0.0;
      actual = 0.0;
      original.AddMultPA(input, expected);
      copy->AddMultPA(input, actual);
      RequireClose(actual, expected);
      expected = 0.0;
      actual = 0.0;
      original.AddMultTransposePA(input, expected);
      copy->AddMultTransposePA(input, actual);
      RequireClose(actual, expected);
   }

   original.SetIntRule(&IntRules.Get(mesh.GetTypicalElementGeometry(), 6));
   original.AssemblePA(space);
   ElasticityComponentIntegrator stale(assembled);
#ifdef MFEM_USE_EXCEPTIONS
   REQUIRE_THROWS_AS(stale.AddMultPA(input, actual), ErrorException);
#endif
   stale.SetIntRule(original.GetIntRule());
   stale.AssemblePA(space);
   expected = 0.0;
   actual = 0.0;
   original.AddMultPA(input, expected);
   stale.AddMultPA(input, actual);
   RequireClose(actual, expected);
}

TEST_CASE("Elasticity component inherits updated parent quadrature",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const auto level = GENERATE(AssemblyLevel::PARTIAL, AssemblyLevel::ELEMENT);
   Mesh mesh = MakeMesh(2);
   H1_FECollection collection(2, 2);
   FiniteElementSpace scalar_space(&mesh, &collection);
   FiniteElementSpace vector_space(&mesh, &collection, 2, Ordering::byVDIM);
   FunctionCoefficient material(MaterialFunction);
   ElasticityIntegrator parent(material, q_lambda, q_mu);
   BilinearForm block(&scalar_space);
   block.SetAssemblyLevel(level);
   block.AddDomainIntegrator(new ElasticityComponentIntegrator(parent, 0, 1));
   Vector input(scalar_space.GetVSize());
   FillVector(input, 5);

   for (const int order : {3, 7})
   {
      CAPTURE(level, order);
      const auto &rule = IntRules.Get(Geometry::SQUARE, order);
      parent.SetIntRule(&rule);
      parent.AssemblePA(vector_space);
#ifdef MFEM_USE_EXCEPTIONS
      if (order == 7 && level == AssemblyLevel::PARTIAL)
      {
         Vector result(input.Size());
         const auto stale = Catch::Matchers::Contains(
                               "Reassemble the elasticity component");
         REQUIRE_THROWS_WITH(block.Mult(input, result), stale);
         REQUIRE_THROWS_WITH(block.MultTranspose(input, result), stale);

         ElasticityComponentIntegrator explicit_block(parent, 0, 1);
         explicit_block.SetIntRule(&IntRules.Get(Geometry::SQUARE, 3));
         REQUIRE_THROWS_WITH(explicit_block.AssemblePA(scalar_space),
                             Catch::Matchers::Contains(
                                "integration rules differ"));
      }
#endif
      block.Assemble();
      parent.AssemblePA(vector_space);

      BilinearForm full(&vector_space);
      auto *reference = new ElasticityIntegrator(material, q_lambda, q_mu);
      reference->SetIntRule(&rule);
      full.AddDomainIntegrator(reference);
      full.Assemble();
      full.Finalize();

      scalar_space.GetQuadratureInterpolator(rule)->DisableTensorProducts();
      RequireBlockAction(block, full, input, vector_space, 0, 1);
      RequireBlockAction(TransposeOperator(block), full, input, vector_space,
                         1, 0);
   }
#ifdef MFEM_USE_EXCEPTIONS
   parent.SetIntRule(&IntRules.Get(Geometry::SQUARE, 3));
   block.Assemble();
   Vector element_input(vector_space.GetElementRestriction(
                           GetEVectorOrdering(vector_space))->Height());
   Vector element_output(element_input.Size());
   element_input = 0.0;
   element_output = 0.0;
   const auto stale_parent =
      Catch::Matchers::Contains("Reassemble the elasticity parent");
   REQUIRE_THROWS_WITH(parent.AddMultPA(element_input, element_output),
                       stale_parent);
   REQUIRE_THROWS_WITH(parent.AssembleDiagonalPA(element_output), stale_parent);
   parent.AssemblePA(vector_space);
   parent.AddMultPA(element_input, element_output);
#endif
}

TEST_CASE("Elasticity component keeps its basis when the parent changes order",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const bool explicit_rule = GENERATE(false, true);
   CAPTURE(explicit_rule);
   Mesh mesh = MakeMesh(2);
   H1_FECollection quadratic(2, 2), linear(1, 2);
   FiniteElementSpace scalar(&mesh, &quadratic);
   FiniteElementSpace vector_space(&mesh, &quadratic, 2);
   FiniteElementSpace lower_order(&mesh, &linear, 2);
   const auto &trans = *mesh.GetTypicalElementTransformation();
   const int order = 2 * trans.OrderGrad(lower_order.GetTypicalFE());
   const auto &rule = IntRules.Get(Geometry::SQUARE, explicit_rule ? 5 : order);
   ConstantCoefficient lambda(2.0);
   FunctionCoefficient mu(MaterialFunction);
   ElasticityIntegrator parent(lambda, mu);
   if (explicit_rule) { parent.SetIntRule(&rule); }
   parent.AssemblePA(vector_space);

   BilinearForm block(&scalar);
   block.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   block.AddDomainIntegrator(new ElasticityComponentIntegrator(parent, 0, 1));
   block.Assemble();
   parent.AssemblePA(lower_order);
   if (!explicit_rule) { block.Assemble(); }

   BilinearForm full(&vector_space);
   auto *reference = new ElasticityIntegrator(lambda, mu);
   reference->SetIntRule(&rule);
   full.AddDomainIntegrator(reference);
   full.Assemble();
   full.Finalize();
   Vector input(scalar.GetVSize());
   FillVector(input, 5);
   RequireBlockAction(block, full, input, vector_space, 0, 1);
   RequireBlockAction(TransposeOperator(block), full, input,
                      vector_space, 1, 0);
}

TEST_CASE("Standalone elasticity component can change polynomial order",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const auto level = GENERATE(AssemblyLevel::PARTIAL, AssemblyLevel::ELEMENT);
   const bool explicit_rule = GENERATE(false, true);
   CAPTURE(level, explicit_rule);
   Mesh mesh = MakeMesh(2);
   H1_FECollection linear(1, 2), quadratic(2, 2);
   FiniteElementSpace lower(&mesh, &linear), higher(&mesh, &quadratic);
   FiniteElementSpace vector_space(&mesh, &quadratic, 2);
   const auto &rule = IntRules.Get(Geometry::SQUARE, 3);
   ConstantCoefficient lambda(2.0), mu(3.0);
   ElasticityIntegrator parent(lambda, mu);

   BilinearForm block(&lower);
   block.SetAssemblyLevel(level);
   auto *component = new ElasticityComponentIntegrator(parent, 0, 0);
   if (explicit_rule) { component->SetIntRule(&rule); }
   block.AddDomainIntegrator(component);
   block.Assemble();
   block.Update(&higher);
   block.Assemble();

   BilinearForm full(&vector_space);
   auto *reference = new ElasticityIntegrator(lambda, mu);
   if (explicit_rule) { reference->SetIntRule(&rule); }
   full.AddDomainIntegrator(reference);
   full.Assemble();
   full.Finalize();
   Vector input(higher.GetVSize());
   FillVector(input, 5);
   RequireBlockAction(block, full, input, vector_space, 0, 0);
   RequireBlockAction(TransposeOperator(block), full, input,
                      vector_space, 0, 0);
}

TEST_CASE("Standalone elasticity component can clear and replace its quadrature",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const auto level = GENERATE(AssemblyLevel::PARTIAL, AssemblyLevel::ELEMENT);
   Mesh mesh = MakeMesh(2);
   H1_FECollection collection(2, 2);
   FiniteElementSpace scalar(&mesh, &collection);
   FiniteElementSpace vector_space(&mesh, &collection, 2);
   FunctionCoefficient material(MaterialFunction);
   ElasticityIntegrator parent(material, q_lambda, q_mu);
   BilinearForm block(&scalar);
   block.SetAssemblyLevel(level);
   auto *component = new ElasticityComponentIntegrator(parent, 0, 0);
   block.AddDomainIntegrator(component);

   Vector input(scalar.GetVSize());
   FillVector(input, 5);
   const IntegrationRule *rules[] =
   {
      &IntRules.Get(Geometry::SQUARE, 3), nullptr, &IntRules.Get(Geometry::SQUARE, 7)
   };
   for (const auto *rule : rules)
   {
      CAPTURE(level, rule ? rule->GetOrder() : -1);
      component->SetIntRule(rule);
      block.Assemble();
      CHECK(parent.GetIntRule() == nullptr);

      BilinearForm full(&vector_space);
      auto *reference = new ElasticityIntegrator(material, q_lambda, q_mu);
      reference->SetIntRule(rule);
      full.AddDomainIntegrator(reference);
      full.Assemble();
      full.Finalize();
      RequireBlockAction(block, full, input, vector_space, 0, 0);
   }
}

TEST_CASE("Elasticity component assembly preserves parent PA",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const int dim = GENERATE(2, 3);
   const int order = GENERATE(1, 2);
   const auto assembly_level = GENERATE(AssemblyLevel::PARTIAL,
                                       AssemblyLevel::ELEMENT);
   CAPTURE(dim, order, assembly_level);

   Mesh mesh = dim == 2 ?
               Mesh::MakeCartesian2D(2, 2, Element::TRIANGLE) :
               Mesh::MakeCartesian3D(1, 1, 1, Element::TETRAHEDRON);
   REQUIRE(mesh.GetNodes() == nullptr);
   H1_FECollection fec(order, dim);
   FiniteElementSpace scalar_fes(&mesh, &fec);
   FiniteElementSpace vector_fes(&mesh, &fec, dim, Ordering::byNODES);
   ConstantCoefficient lambda(2.0);
   ConstantCoefficient mu(3.0);

   BilinearForm parent_form(&vector_fes);
   parent_form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   auto *parent = new ElasticityIntegrator(lambda, mu);
   parent_form.AddDomainIntegrator(parent);
   parent_form.Assemble();

   BilinearForm component_form(&scalar_fes);
   component_form.SetAssemblyLevel(assembly_level);
   component_form.AddDomainIntegrator(
      new ElasticityComponentIntegrator(*parent, 0, 0));

   Vector input(vector_fes.GetVSize());
   Vector scalar_input(scalar_fes.GetVSize());
   FillVector(input, 3);
   FillVector(scalar_input, 5);
   const auto require_actions = [&]()
   {
      BilinearForm full_form(&vector_fes);
      full_form.AddDomainIntegrator(new ElasticityIntegrator(lambda, mu));
      full_form.Assemble();
      full_form.Finalize();

      Vector actual(input.Size());
      Vector expected(input.Size());
      full_form.Mult(input, expected);
      parent_form.Mult(input, actual);
      RequireClose(actual, expected);
      parent_form.MultTranspose(input, actual);
      RequireClose(actual, expected);
      RequireBlockAction(component_form, full_form, scalar_input,
                         vector_fes, 0, 0);
   };

   component_form.Assemble();
   require_actions();

   MoveNodes(mesh, 1.4, 0.1);
   component_form.Assemble();
   require_actions();
}

TEST_CASE("Elasticity PA refinement with shared components",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const auto type = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL,
                              Element::TETRAHEDRON, Element::HEXAHEDRON);
   const int dim = type == Element::TRIANGLE || type == Element::QUADRILATERAL ?
                   2 : 3;
   const int order = GENERATE(1, 2);
   const auto assembly_level = GENERATE(AssemblyLevel::PARTIAL,
                                       AssemblyLevel::ELEMENT);
   const bool parent_first = GENERATE(true, false);
   CAPTURE(type, order, assembly_level, parent_first);

   Mesh mesh = dim == 2 ? Mesh::MakeCartesian2D(1, 1, type) :
               Mesh::MakeCartesian3D(1, 1, 1, type);
   H1_FECollection fec(order, dim);
   FiniteElementSpace scalar_fes(&mesh, &fec);
   FiniteElementSpace vector_fes(&mesh, &fec, dim, Ordering::byNODES);
   ConstantCoefficient lambda(2.0);
   FunctionCoefficient mu(MaterialFunction);

   BilinearForm parent_form(&vector_fes);
   parent_form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   auto *parent = new ElasticityIntegrator(lambda, mu);
   parent_form.AddDomainIntegrator(parent);
   parent_form.Assemble();

   BilinearForm diagonal_component(&scalar_fes);
   diagonal_component.SetAssemblyLevel(assembly_level);
   diagonal_component.AddDomainIntegrator(
      new ElasticityComponentIntegrator(*parent, 0, 0));
   diagonal_component.Assemble();

   BilinearForm off_diagonal_component(&scalar_fes);
   off_diagonal_component.SetAssemblyLevel(assembly_level);
   off_diagonal_component.AddDomainIntegrator(
      new ElasticityComponentIntegrator(*parent, 0, 1));
   off_diagonal_component.Assemble();

   for (int refinement = 0; refinement < 2; ++refinement)
   {
      CAPTURE(refinement);
      mesh.UniformRefinement();
      scalar_fes.Update();
      vector_fes.Update();
      parent_form.Update();
      diagonal_component.Update();
      off_diagonal_component.Update();

      if (parent_first) { parent_form.Assemble(); }
      diagonal_component.Assemble();
      off_diagonal_component.Assemble();
      if (!parent_first) { parent_form.Assemble(); }

      BilinearForm full_form(&vector_fes);
      full_form.AddDomainIntegrator(new ElasticityIntegrator(lambda, mu));
      full_form.Assemble();
      full_form.Finalize();

      Vector actual(vector_fes.GetVSize());
      Vector expected(vector_fes.GetVSize());
      parent_form.AssembleDiagonal(actual);
      full_form.SpMat().GetDiag(expected);
      RequireClose(actual, expected);

      Vector input(vector_fes.GetVSize());
      FillVector(input, 3);
      full_form.Mult(input, expected);
      parent_form.Mult(input, actual);
      RequireClose(actual, expected);
      parent_form.MultTranspose(input, actual);
      RequireClose(actual, expected);

      Vector scalar_input(scalar_fes.GetVSize());
      FillVector(scalar_input, 5);
      RequireBlockAction(diagonal_component, full_form, scalar_input,
                         vector_fes, 0, 0);
      RequireBlockAction(off_diagonal_component, full_form, scalar_input,
                         vector_fes, 0, 1);
   }
}

TEST_CASE("Elasticity reassembly after mesh replacement",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   Mesh mesh = Mesh::MakeCartesian2D(2, 1, Element::QUADRILATERAL);
   Mesh replacement = Mesh::MakeCartesian2D(2, 1, Element::QUADRILATERAL,
                                            true, 4.0, 1.0);
   mesh.EnsureNodes();
   replacement.EnsureNodes();
   REQUIRE(mesh.GetNodesSequence() == replacement.GetNodesSequence());
   const auto &rule = IntRules.Get(Geometry::SQUARE, 3);
   const int flags = GeometricFactors::JACOBIANS | GeometricFactors::DETERMINANTS;
   replacement.GetGeometricFactors(rule, flags);
   H1_FECollection collection(1, 2);
   ConstantCoefficient material(1.0);
   ElasticityIntegrator reused(material, material), fresh(material, material);
   reused.SetIntRule(&rule);
   fresh.SetIntRule(&rule);
   {
      FiniteElementSpace original(&mesh, &collection, 2);
      reused.AssemblePA(original);
   }
   mesh = std::move(replacement);
   REQUIRE(mesh.GetGeometricFactors(rule, flags)->mesh == &mesh);
   REQUIRE(replacement.GetGeometricFactors(rule, flags)->mesh == &replacement);
   FiniteElementSpace current(&mesh, &collection, 2);
   const int element_dofs = 2*current.GetTypicalFE()->GetDof();
   Vector actual(element_dofs*mesh.GetNE()), expected(actual.Size());
   actual = 0.0;
   expected = 0.0;
   reused.AssemblePA(current);
   fresh.AssemblePA(current);
   reused.AssembleDiagonalPA(actual);
   fresh.AssembleDiagonalPA(expected);
   RequireClose(actual, expected);
   actual.SetSize(element_dofs*element_dofs*mesh.GetNE());
   expected.SetSize(actual.Size());
   reused.AssembleEA(current, actual, false);
   fresh.AssembleEA(current, expected, false);
   RequireClose(actual, expected);
}

#ifdef MFEM_USE_EXCEPTIONS
TEST_CASE("Elasticity rejects samples at incompatible quadrature points",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   Mesh mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   H1_FECollection collection(1, 2);
   FiniteElementSpace space(&mesh, &collection, 2);
   IntegrationRules lobatto(0, Quadrature1D::GaussLobatto);
   const auto &source = IntRules.Get(Geometry::SQUARE, 1);
   const auto &target = lobatto.Get(Geometry::SQUARE, 1);
   REQUIRE(source.GetOrder() == target.GetOrder());
   REQUIRE(source.GetNPoints() == 1);
   REQUIRE(target.GetNPoints() == 4);
   QuadratureSpace sampling(mesh, source);
   QuadratureFunction values(sampling);
   values = 1.5;
   QuadratureFunctionCoefficient sampled(values);
   ConstantCoefficient constant(1.5);
   ElasticityIntegrator varying(sampled, sampled), uniform(constant, constant);
   varying.SetIntRule(&target);
   REQUIRE_THROWS_WITH(varying.AssemblePA(space),
                       Catch::Matchers::Contains("incompatible quadrature space"));
   varying.SetIntRule(&source);
   varying.AssemblePA(space);
   for (const auto *rule : {&source, &target})
   {
      uniform.SetIntRule(rule);
      uniform.AssemblePA(space);
   }
}
#endif

TEST_CASE("Elasticity PA material refresh", "[PartialAssembly][ElasticityPA][GPU]")
{
   const bool scaled = GENERATE(false, true);
   CAPTURE(scaled);
   Mesh mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   H1_FECollection fec(1, 2);
   FiniteElementSpace scalar_fes(&mesh, &fec), vector_fes(&mesh, &fec, 2);
   const IntegrationRule &rule = IntRules.Get(Geometry::SQUARE, 3);
   int lambda_samples = 0, mu_samples = 0;
   real_t value = 1.0;
   FunctionCoefficient lambda([&](const Vector &)
   { ++lambda_samples; return 2.0; });
   FunctionCoefficient mu([&](const Vector &) { ++mu_samples; return value; });
   ElasticityIntegrator independent(lambda, mu), shared(mu, q_lambda, q_mu);
   ElasticityIntegrator &parent = scaled ? shared : independent;
   parent.SetIntRule(&rule);
   parent.AssemblePA(vector_fes);
   ElasticityComponentIntegrator block(parent, 0, 0);
   Vector diagonal(vector_fes.GetVSize());

   for (real_t next : {real_t(1), real_t(2),
                       std::numeric_limits<real_t>::quiet_NaN(), real_t(3)})
   {
      value = next;
      lambda_samples = mu_samples = 0;
      block.AssemblePA(scalar_fes);
      CHECK(lambda_samples == (scaled ? 0 : rule.GetNPoints()));
      CHECK(mu_samples == rule.GetNPoints());
      diagonal = 0.0;
      parent.AssembleDiagonalPA(diagonal);
      CHECK(diagonal.CheckFinite() == (std::isnan(value) ? diagonal.Size() : 0));
   }
}

TEST_CASE("Replacing a sampled elasticity material preserves shared samples",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   class MutableElasticityIntegrator : public ElasticityIntegrator
   {
   public:
      using ElasticityIntegrator::ElasticityIntegrator;
      void SetMu(Coefficient &material) { mu = &material; }
   };

   Mesh mesh = MakeMesh(2);
   H1_FECollection collection(2, 2);
   FiniteElementSpace space(&mesh, &collection, 2);
   const auto &rule = IntRules.Get(Geometry::SQUARE, 5);
   QuadratureSpace qs(mesh, rule);
   QuadratureFunction samples(qs);
   FunctionCoefficient lambda(MaterialFunction);
   lambda.Project(samples);
   Vector original(samples);
   QuadratureFunctionCoefficient sampled(samples);
   ConstantCoefficient replacement(3.0);

   BilinearForm pa(&space);
   pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   auto *integrator = new MutableElasticityIntegrator(sampled, sampled);
   integrator->SetIntRule(&rule);
   pa.AddDomainIntegrator(integrator);
   pa.Assemble();
   integrator->SetMu(replacement);
   pa.Assemble();
   RequireClose(samples, original);

   BilinearForm full(&space);
   auto *reference = new ElasticityIntegrator(lambda, replacement);
   reference->SetIntRule(&rule);
   full.AddDomainIntegrator(reference);
   full.Assemble();
   full.Finalize();
   Vector input(space.GetVSize()), actual(input.Size()), expected(input.Size());
   FillVector(input, 5);
   pa.Mult(input, actual);
   full.Mult(input, expected);
   RequireClose(actual, expected);
}

TEST_CASE("Elasticity PA in-place quadrature material updates",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const auto type = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL,
                              Element::TETRAHEDRON, Element::HEXAHEDRON);
   const int dim = type == Element::TRIANGLE || type == Element::QUADRILATERAL ?
                   2 : 3;
   const int order = GENERATE(1, 2);
   const auto assembly_level = GENERATE(AssemblyLevel::PARTIAL,
                                       AssemblyLevel::ELEMENT);
   const bool parent_first = GENERATE(true, false);
   CAPTURE(type, order, assembly_level, parent_first);

   Mesh mesh = dim == 2 ? Mesh::MakeCartesian2D(1, 1, type) :
               Mesh::MakeCartesian3D(1, 1, 1, type);
   H1_FECollection fec(order, dim);
   FiniteElementSpace scalar_fes(&mesh, &fec);
   FiniteElementSpace vector_fes(&mesh, &fec, dim, Ordering::byNODES);
   const IntegrationRule &rule = IntRules.Get(mesh.GetTypicalElementGeometry(),
                                             2*order + 1);
   QuadratureSpace quadrature_space(mesh, rule);
   QuadratureFunction lambda_values(quadrature_space);
   QuadratureFunction mu_values(quadrature_space);
   lambda_values = 2.0;
   FunctionCoefficient material(MaterialFunction);
   material.Project(mu_values);
   QuadratureFunctionCoefficient lambda(lambda_values), mu(mu_values);

   BilinearForm parent_form(&vector_fes);
   parent_form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   auto *parent = new ElasticityIntegrator(lambda, mu);
   parent->SetIntRule(&rule);
   parent_form.AddDomainIntegrator(parent);
   parent_form.Assemble();

   BilinearForm diagonal_component(&scalar_fes);
   diagonal_component.SetAssemblyLevel(assembly_level);
   diagonal_component.AddDomainIntegrator(
      new ElasticityComponentIntegrator(*parent, 0, 0));
   diagonal_component.Assemble();

   BilinearForm off_diagonal_component(&scalar_fes);
   off_diagonal_component.SetAssemblyLevel(assembly_level);
   off_diagonal_component.AddDomainIntegrator(
      new ElasticityComponentIntegrator(*parent, 0, 1));
   off_diagonal_component.Assemble();

   Vector input(vector_fes.GetVSize());
   Vector scalar_input(scalar_fes.GetVSize());
   FillVector(input, 3);
   FillVector(scalar_input, 5);

   for (int update = 0; update < 5; ++update)
   {
      CAPTURE(update);
      if (update == 1 || update == 3) { lambda_values += 0.41; }
      if (update == 2 || update == 3) { mu_values *= 1.3; }

      if (parent_first) { parent_form.Assemble(); }
      diagonal_component.Assemble();
      off_diagonal_component.Assemble();
      if (!parent_first) { parent_form.Assemble(); }

      BilinearForm full_form(&vector_fes);
      auto *reference = new ElasticityIntegrator(lambda, mu);
      reference->SetIntRule(&rule);
      full_form.AddDomainIntegrator(reference);
      full_form.Assemble();
      full_form.Finalize();

      Vector actual(vector_fes.GetVSize());
      Vector expected(vector_fes.GetVSize());
      parent_form.AssembleDiagonal(actual);
      full_form.SpMat().GetDiag(expected);
      RequireClose(actual, expected);

      full_form.Mult(input, expected);
      parent_form.Mult(input, actual);
      RequireClose(actual, expected);
      parent_form.MultTranspose(input, actual);
      RequireClose(actual, expected);

      RequireBlockAction(diagonal_component, full_form, scalar_input,
                         vector_fes, 0, 0);
      RequireBlockAction(off_diagonal_component, full_form, scalar_input,
                         vector_fes, 0, 1);
   }
}

TEST_CASE("Elasticity component EA", "[PartialAssembly][ElasticityPA][GPU]")
{
   const int dim = GENERATE(2, 3);
   const int order = GENERATE(1, 2);
   CAPTURE(dim, order);

   Mesh mesh = MakeMesh(dim);
   H1_FECollection fec(order, dim);
   FiniteElementSpace scalar_fes(&mesh, &fec, 1, Ordering::byNODES);
   FiniteElementSpace vector_fes(&mesh, &fec, dim, Ordering::byNODES);
   FunctionCoefficient material(MaterialFunction);

   BilinearForm full_elasticity(&vector_fes);
   full_elasticity.AddDomainIntegrator(
      new ElasticityIntegrator(material, q_lambda, q_mu));
   full_elasticity.Assemble();
   full_elasticity.Finalize();

   ConstantCoefficient mass_coefficient(0.41);
   BilinearForm full_mass(&scalar_fes);
   full_mass.AddDomainIntegrator(new MassIntegrator(mass_coefficient));
   full_mass.Assemble();
   full_mass.Finalize();

   // Deliberately share one parent across all blocks. The first EA call must
   // initialize it, and later calls must reuse compatible PA data.
   ElasticityIntegrator parent(material, q_lambda, q_mu);

   Vector x_scalar(scalar_fes.GetVSize());
   Vector x_vector(vector_fes.GetVSize());
   Vector y_vector(vector_fes.GetVSize());
   Vector y_block(scalar_fes.GetVSize());
   Vector y_mass(scalar_fes.GetVSize());
   Vector expected_with_mass(scalar_fes.GetVSize());
   Vector y_component_only(scalar_fes.GetVSize());
   Vector y_component_first(scalar_fes.GetVSize());
   Vector y_component_second(scalar_fes.GetVSize());

   for (int j = 0; j < dim; ++j)
   {
      FillVector(x_scalar, 30 + j);
      ScatterScalarComponent(x_scalar, x_vector, vector_fes, j);

      y_vector = 0.0;
      full_elasticity.Mult(x_vector, y_vector);
      full_mass.Mult(x_scalar, y_mass);

      for (int i = 0; i < dim; ++i)
      {
         CAPTURE(i, j);
         GatherScalarComponent(y_vector, y_block, vector_fes, i);
         expected_with_mass = y_block;
         expected_with_mass += y_mass;

         BilinearForm component_only(&scalar_fes);
         component_only.SetAssemblyLevel(AssemblyLevel::ELEMENT);
         component_only.AddDomainIntegrator(
            new ElasticityComponentIntegrator(parent, i, j));
         component_only.Assemble();
         component_only.Mult(x_scalar, y_component_only);
         RequireClose(y_component_only, y_block);

         BilinearForm component_first(&scalar_fes);
         component_first.SetAssemblyLevel(AssemblyLevel::ELEMENT);
         component_first.AddDomainIntegrator(
            new ElasticityComponentIntegrator(parent, i, j));
         component_first.AddDomainIntegrator(
            new MassIntegrator(mass_coefficient));
         component_first.Assemble();
         component_first.Mult(x_scalar, y_component_first);
         RequireClose(y_component_first, expected_with_mass);

         BilinearForm component_second(&scalar_fes);
         component_second.SetAssemblyLevel(AssemblyLevel::ELEMENT);
         component_second.AddDomainIntegrator(
            new MassIntegrator(mass_coefficient));
         component_second.AddDomainIntegrator(
            new ElasticityComponentIntegrator(parent, i, j));
         component_second.Assemble();
         component_second.Mult(x_scalar, y_component_second);
         RequireClose(y_component_second, expected_with_mass);
      }
   }
}

TEST_CASE("Elasticity EA gradient batch capacity", "[ElasticityPA]")
{
   constexpr int numEls = 512000, gradEntries = 27*3*64;
   constexpr int budget = internal::ELASTICITY_EA_SCRATCH_ENTRIES;
   const int capacity = internal::ElasticityEABatchSize(numEls, gradEntries,
                                                        budget);
   REQUIRE(capacity > 0);
   REQUIRE(1LL*capacity*gradEntries <= budget);
   REQUIRE((capacity + 1LL)*gradEntries > budget);
   REQUIRE(internal::ElasticityEABatchSize(numEls, gradEntries,
                                           gradEntries-1) == 1);
}

TEST_CASE("Elasticity EA across gradient batches", "[ElasticityPA][GPU]")
{
   constexpr int dim = 2;
   const bool full = GENERATE(false, true);
   CAPTURE(full);
   Mesh mesh = Mesh::MakeCartesian2D(5, 1, Element::QUADRILATERAL);
   mesh.Transform([](const Vector &x, Vector &y)
   {
      y = x;
      y[1] += 0.2*x[0]*x[0];
   });
   H1_FECollection fec(2, dim);
   FiniteElementSpace fes(&mesh, &fec);
   const FiniteElement &fe = *fes.GetTypicalFE();
   const IntegrationRule &ir = IntRules.Get(fe.GetGeomType(), 5);
   const DofToQuad &maps = fe.GetDofToQuad(ir, DofToQuad::FULL);
   FunctionCoefficient lambda(MaterialFunction);
   ConstantCoefficient mu(0.7);

   const int nDofs = fe.GetDof(), matrixDofs = full ? dim*nDofs : nDofs;
   Vector expected(matrixDofs*matrixDofs*mesh.GetNE());
   auto reference = Reshape(expected.HostWrite(), matrixDofs, matrixDofs,
                            mesh.GetNE());
   ElasticityIntegrator legacy(lambda, mu);
   legacy.SetIntRule(&ir);
   DenseMatrix element;
   for (int e = 0; e < mesh.GetNE(); ++e)
   {
      legacy.AssembleElementMatrix(fe, *mesh.GetElementTransformation(e),
                                   element);
      for (int test = 0; test < matrixDofs; ++test)
      {
         for (int trial = 0; trial < matrixDofs; ++trial)
         {
            reference(trial, test, e) =
               element(test, full ? trial : nDofs + trial);
         }
      }
   }

   QuadratureSpace qs(mesh, ir);
   CoefficientVector lam(lambda, qs, CoefficientStorage::FULL);
   CoefficientVector muv(mu, qs, CoefficientStorage::FULL);
   const int flags = GeometricFactors::JACOBIANS | GeometricFactors::DETERMINANTS;
   const auto *geom = mesh.GetGeometricFactors(ir, flags);
   Vector pa_data, matrices(expected.Size());
   internal::ElasticitySetupPAGeometry(dim, *geom, pa_data);
   internal::ElasticityUpdatePAMaterial(dim, ir.GetNPoints(), qs.GetWeights(),
                                        lam, muv, 1.0, 1.0, pa_data);
   const int scratchEntries = 2*maps.G.Size();
   matrices = -1.0;
   for (bool add : {false, true})
   {
      CAPTURE(add);
      if (full)
      {
         internal::ElasticityAssembleEAVector(dim, nDofs, ir, maps, pa_data,
                                              matrices, add, scratchEntries);
      }
      else
      {
         internal::ElasticityAssembleEA(dim, 0, 1, nDofs, ir, maps, pa_data,
                                        matrices, add, scratchEntries);
      }
      if (add) { expected *= 2.0; }
      Vector error(matrices);
      error -= expected;
      REQUIRE(error.Normlinf()/expected.Normlinf() ==
              MFEM_Approx(0.0, MFEM_PRECISION_SWITCH(1e-12, 1e-5)));
   }
}

void CheckElasticityLargeExtents(Element::Type type, int quadrature_order)
{
   const bool hex = type == Element::HEXAHEDRON;
   Mesh mesh = Mesh::MakeCartesian3D(1, 1, 1, type, 1.2, 0.9, 1.1);
   H1_FECollection fec(hex ? 2 : 4, 3);
   FiniteElementSpace scalar_fes(&mesh, &fec, 1, Ordering::byNODES);
   FiniteElementSpace vector_fes(&mesh, &fec, 3, Ordering::byNODES);
   const IntegrationRule &ir =
      IntRules.Get(mesh.GetTypicalElementGeometry(), quadrature_order);
   FunctionCoefficient material(MaterialFunction);
   ElasticityIntegrator parent(material, q_lambda, q_mu);
   parent.SetIntRule(&ir);

   BilinearForm pa_form(&vector_fes), full_form(&vector_fes);
   pa_form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   for (BilinearForm *form : {&pa_form, &full_form})
   {
      auto *integ = new ElasticityIntegrator(material, q_lambda, q_mu);
      integ->SetIntRule(&ir);
      form->AddDomainIntegrator(integ);
      form->Assemble();
   }
   full_form.Finalize();

   Vector x(vector_fes.GetVSize()), y_pa(x.Size()), y_full(x.Size());
   FillVector(x, 5);
   pa_form.Mult(x, y_pa);
   full_form.Mult(x, y_full);
   RequireClose(y_pa, y_full);
   pa_form.AssembleDiagonal(y_pa);
   full_form.SpMat().GetDiag(y_full);
   RequireClose(y_pa, y_full);

   BilinearForm block(&scalar_fes);
   block.SetAssemblyLevel(AssemblyLevel::ELEMENT);
   block.AddDomainIntegrator(new ElasticityComponentIntegrator(parent, 0, 1));
   block.Assemble();
   Vector x_scalar(scalar_fes.GetVSize());
   FillVector(x_scalar, 7);
   RequireBlockAction(block, full_form, x_scalar, vector_fes, 0, 1);
}

TEST_CASE("Elasticity PA large extents", "[PartialAssembly][ElasticityPA][GPU]")
{
   SECTION("Hexahedron with 8 cubed quadrature points")
   {
      CheckElasticityLargeExtents(Element::HEXAHEDRON, 14);
   }
   SECTION("Tetrahedron with more than 1024 element matrix entries per block")
   {
      CheckElasticityLargeExtents(Element::TETRAHEDRON, 12);
   }
}

TEST_CASE("Elasticity PA oversized hexahedral quadrature on CPU",
          "[PartialAssembly][ElasticityPA]")
{
   if (Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK)) { return; }
   CheckElasticityLargeExtents(Element::HEXAHEDRON, 20);
}

#ifdef MFEM_USE_EXCEPTIONS
TEST_CASE("Elasticity CPU quadrilateral geometry respects the scratch limit",
          "[PartialAssembly][ElasticityPA]")
{
   if (Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK)) { return; }
   const bool oversized = GENERATE(false, true);
   const int width = DeviceDofQuadLimits::Get().MAX_Q1D + int(oversized);
   const auto &rule = IntRules.Get(Geometry::SQUARE, 2*width - 1);
   REQUIRE(rule.GetNPoints() == width*width);
   Mesh mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   H1_FECollection collection(1, 2);
   FiniteElementSpace space(&mesh, &collection, 2);
   ConstantCoefficient material(1.0);
   ElasticityIntegrator parent(material, material);
   parent.SetIntRule(&rule);
   if (oversized)
   {
      REQUIRE_THROWS_WITH(parent.AssemblePA(space),
                          Catch::Matchers::Contains("tensor geometry supports at most"));
      REQUIRE(mesh.GetNodes() == nullptr);
   }
   else
   {
      REQUIRE_NOTHROW(parent.AssemblePA(space));
   }
}

TEST_CASE("Elasticity rejects incompatible tensor quadrature before geometry setup",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const int dim = GENERATE(2, 3);
   CAPTURE(dim);
   Mesh mesh = MakeMesh(dim);
   H1_FECollection collection(1, dim);
   FiniteElementSpace space(&mesh, &collection, dim), scalar(&mesh, &collection);
   IntegrationRule rule(1 << dim);
   for (int index = 0; index < rule.Size(); ++index)
   {
      rule.IntPoint(index).Set3w(index & 1 ? 0.8 : 0.2, index & 2 ? 0.8 : 0.2,
                                 index & 4 ? 0.8 : 0.2, 1.0/rule.Size());
   }
   SECTION("Different nodes on the last axis")
   {
      for (int index = 0; index < rule.Size(); ++index)
      {
         auto &point = rule.IntPoint(index);
         (dim == 2 ? point.y : point.z) = index < rule.Size()/2 ? 0.1 : 0.9;
      }
   }
   SECTION("Non-tensor point count") { rule.SetSize(rule.Size() - 1); }
   SECTION("Permuted tensor points") { std::swap(rule.IntPoint(2), rule.IntPoint(3)); }

   ConstantCoefficient material(1.0);
   ElasticityIntegrator parent(material, q_lambda, q_mu);
   parent.SetIntRule(&rule);
   ElasticityComponentIntegrator block(parent, 0, 1);
   const auto error = Catch::Matchers::Contains("isotropic tensor-product quadrature");
   Vector matrix;
   REQUIRE_THROWS_WITH(parent.AssemblePA(space), error);
   REQUIRE_THROWS_WITH(parent.AssembleEA(space, matrix, false), error);
   REQUIRE_THROWS_WITH(block.AssemblePA(scalar), error);
   REQUIRE(mesh.GetNodes() == nullptr);
}

TEST_CASE("Elasticity rejects oversized tensor quadrature on GPU",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   if (!Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK)) { return; }
   const int dim = GENERATE(2, 3);
   Mesh mesh = MakeMesh(dim);
   H1_FECollection fec(2, dim);
   FiniteElementSpace vector_fes(&mesh, &fec, dim), scalar_fes(&mesh, &fec);
   const int order = dim == 2 ? 2*DeviceDofQuadLimits::Get().MAX_Q1D :
                     GENERATE(16, 20);
   const auto &rule = IntRules.Get(mesh.GetTypicalElementGeometry(), order);
   CAPTURE(dim, order, rule.GetNPoints());
   ConstantCoefficient material(1.0);
   ElasticityIntegrator parent(material, q_lambda, q_mu);
   parent.SetIntRule(&rule);
   const auto limit = Catch::Matchers::Contains(
                         "tensor geometry supports at most");
   REQUIRE_THROWS_WITH(parent.AssemblePA(vector_fes), limit);
   ElasticityComponentIntegrator component(parent, 0, 1);
   REQUIRE_THROWS_WITH(component.AssemblePA(scalar_fes), limit);
   REQUIRE(mesh.GetNodes() == nullptr);
}

TEST_CASE("Elasticity rejects oversized tensor gradient bases",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const int dim = GENERATE(2, 3);
   if (dim == 3 && !Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK))
   {
      return;
   }
   const bool curved = GENERATE(false, true);
   const auto &limits = DeviceDofQuadLimits::Get();
   const int order = dim == 3 ? limits.MAX_INTERP_1D : limits.MAX_D1D;
   const int q1d = dim == 3 ? 8 : 2;
   Mesh mesh = dim == 3 ? Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON) :
               Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   if (curved) { mesh.SetCurvature(order); }
   H1_FECollection fec(curved ? 1 : order, dim);
   FiniteElementSpace vector_fes(&mesh, &fec, dim), scalar_fes(&mesh, &fec);
   const auto &rule = IntRules.Get(mesh.GetTypicalElementGeometry(), 2*q1d - 1);
   ConstantCoefficient material(1.0);
   ElasticityIntegrator parent(material, material);
   parent.SetIntRule(&rule);
   ElasticityComponentIntegrator component(parent, 0, 1);
   CAPTURE(dim, curved, order, q1d);
   const std::string extents = "got D1D=" + std::to_string(order + 1) +
                               ", Q1D=" + std::to_string(q1d);
   const auto limit = Catch::Matchers::Contains(extents);
   REQUIRE_THROWS_WITH(parent.AssemblePA(vector_fes), limit);
   REQUIRE_THROWS_WITH(component.AssemblePA(scalar_fes), limit);
}
#endif

TEST_CASE("Elasticity PA empty mesh",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   // Mimic an empty MPI partition: no local elements, but typical quad
   // geometry is still known (ParMesh copies meshgen from the global mesh).
   class EmptyQuadMesh : public Mesh
   {
   public:
      EmptyQuadMesh() : Mesh(2, 0, 0)
      {
         FinalizeTopology();
         meshgen = 2;
         mesh_geoms = (1 << Geometry::SQUARE) | (1 << Geometry::SEGMENT)
                      | (1 << Geometry::POINT);
      }
   };

   EmptyQuadMesh mesh;
   REQUIRE(mesh.GetNE() == 0);

   H1_FECollection fec(1, 2);
   FiniteElementSpace vector_fes(&mesh, &fec, 2, Ordering::byNODES);
   ConstantCoefficient material(1.0);

   BilinearForm pa_form(&vector_fes);
   pa_form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   pa_form.AddDomainIntegrator(
      new ElasticityIntegrator(material, q_lambda, q_mu));
   pa_form.Assemble();

   Vector x(vector_fes.GetVSize());
   Vector y(vector_fes.GetVSize());
   x = 0.0;
   y = 0.0;
   pa_form.Mult(x, y);
   REQUIRE(y.Norml2() == MFEM_Approx(0.0));
}

#ifdef MFEM_USE_MPI
TEST_CASE("Elasticity PA and EA with empty partitions",
          "[PartialAssembly][ElasticityPA][Parallel][GPU]")
{
   if (Mpi::WorldSize() < 2) { return; }

   const bool component = GENERATE(false, true);
   const auto level = component
                      ? GENERATE(AssemblyLevel::PARTIAL, AssemblyLevel::ELEMENT)
                      : AssemblyLevel::PARTIAL;
   CAPTURE(component, level);
   Mesh mesh = Mesh::MakeCartesian2D(1, 1, Element::TRIANGLE);
   const int owner = Mpi::WorldSize() - 1;
   Array<int> partition(mesh.GetNE());
   partition = owner;
   ParMesh pmesh(MPI_COMM_WORLD, mesh, partition.GetData());
   REQUIRE(pmesh.GetNE() == (Mpi::WorldRank() == owner ? mesh.GetNE() : 0));

   H1_FECollection fec(1, 2);
   ParFiniteElementSpace vector_fes(&pmesh, &fec, 2, Ordering::byNODES);
   ConstantCoefficient material(1.0);
   ParBilinearForm full(&vector_fes);
   full.AddDomainIntegrator(new ElasticityIntegrator(material, q_lambda, q_mu));
   full.Assemble();
   full.Finalize();

   if (!component)
   {
      ParBilinearForm form(&vector_fes);
      form.SetAssemblyLevel(level);
      form.AddDomainIntegrator(new ElasticityIntegrator(material, q_lambda, q_mu));
      form.Assemble();

      Vector input(form.Width()), result(form.Height()), expected(form.Height());
      FillVector(input, 1);
      full.Mult(input, expected);
      form.Mult(input, result);
      RequireClose(result, expected);
      result = 0.0;
      form.MultTranspose(input, result);
      RequireClose(result, expected);
   }
   else
   {
      ParFiniteElementSpace scalar_fes(&pmesh, &fec);
      ElasticityIntegrator parent(material, q_lambda, q_mu);
      ParBilinearForm block(&scalar_fes);
      block.SetAssemblyLevel(level);
      block.AddDomainIntegrator(new ElasticityComponentIntegrator(parent, 0, 1));
      block.Assemble();

      Vector input(block.Width());
      FillVector(input, 2);
      RequireBlockAction(block, full, input, vector_fes, 0, 1);
      RequireBlockAction(TransposeOperator(block), full, input, vector_fes, 1, 0);
   }
}
#endif

// Reassembly must observe node motion and in-place material edits
TEST_CASE("Elasticity component PA reassembly",
          "[PartialAssembly][ElasticityPA][GPU]")
{
   const int dim = GENERATE(2, 3);
   const int order = GENERATE(1, 2);
   CAPTURE(dim, order);

   const auto compare_block = [](BilinearForm &block, BilinearForm &full,
                                 FiniteElementSpace &scalar_fes,
                                 FiniteElementSpace &vector_fes,
                                 const int i, const int j)
   {
      Vector x_scalar(scalar_fes.GetVSize());
      FillVector(x_scalar, 7);
      RequireBlockAction(block, full, x_scalar, vector_fes, i, j);
   };

   // Stretch. Constants, so only the Jacobians change
   {
      Mesh mesh = MakeCurvedMesh(dim);
      H1_FECollection fec(order, dim);
      FiniteElementSpace scalar_fes(&mesh, &fec);
      FiniteElementSpace vector_fes(&mesh, &fec, dim, Ordering::byNODES);
      ConstantCoefficient lambda(1.0);
      ConstantCoefficient mu(1.0);
      ElasticityIntegrator parent(lambda, mu);

      BilinearForm block_00(&scalar_fes);
      block_00.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      block_00.AddDomainIntegrator(
         new ElasticityComponentIntegrator(parent, 0, 0));
      block_00.Assemble();

      MoveNodes(mesh, 2.0, 0.0);
      block_00.Assemble();

      BilinearForm block_10(&scalar_fes);
      block_10.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      block_10.AddDomainIntegrator(
         new ElasticityComponentIntegrator(parent, 1, 0));
      block_10.Assemble();

      BilinearForm full(&vector_fes);
      full.AddDomainIntegrator(new ElasticityIntegrator(lambda, mu));
      full.Assemble();
      full.Finalize();
      compare_block(block_00, full, scalar_fes, vector_fes, 0, 0);
      compare_block(block_10, full, scalar_fes, vector_fes, 1, 0);

      ElasticityIntegrator ea_parent(lambda, mu);
      BilinearForm ea_form(&scalar_fes);
      ea_form.SetAssemblyLevel(AssemblyLevel::ELEMENT);
      ea_form.AddDomainIntegrator(
         new ElasticityComponentIntegrator(ea_parent, 0, 0));
      ea_form.Assemble();
      MoveNodes(mesh, 2.0, 0.0);
      ea_form.Assemble();

      BilinearForm ea_full(&vector_fes);
      ea_full.AddDomainIntegrator(new ElasticityIntegrator(lambda, mu));
      ea_full.Assemble();
      ea_full.Finalize();
      compare_block(ea_form, ea_full, scalar_fes, vector_fes, 0, 0);
   }

   // Translation leaves the Jacobians unchanged and moves the sample points
   {
      Mesh mesh = MakeCurvedMesh(dim);
      H1_FECollection fec(order, dim);
      FiniteElementSpace scalar_fes(&mesh, &fec);
      FiniteElementSpace vector_fes(&mesh, &fec, dim, Ordering::byNODES);
      FunctionCoefficient material(MaterialFunction);
      ElasticityIntegrator parent(material, q_lambda, q_mu);

      BilinearForm block(&scalar_fes);
      block.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      block.AddDomainIntegrator(
         new ElasticityComponentIntegrator(parent, 0, 0));
      block.Assemble();

      MoveNodes(mesh, 1.0, 0.4);
      block.Assemble();

      BilinearForm full(&vector_fes);
      full.AddDomainIntegrator(
         new ElasticityIntegrator(material, q_lambda, q_mu));
      full.Assemble();
      full.Finalize();
      compare_block(block, full, scalar_fes, vector_fes, 0, 0);
   }

   // Material edit with the mesh fixed, node sequence does not change
   {
      Mesh mesh = MakeCurvedMesh(dim);
      H1_FECollection fec(order, dim);
      FiniteElementSpace scalar_fes(&mesh, &fec);
      FiniteElementSpace vector_fes(&mesh, &fec, dim, Ordering::byNODES);
      real_t factor = 1.0;
      FunctionCoefficient material(
      [&factor](const Vector &x) { return factor * MaterialFunction(x); });
      ElasticityIntegrator parent(material, q_lambda, q_mu);

      BilinearForm block(&scalar_fes);
      block.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      block.AddDomainIntegrator(
         new ElasticityComponentIntegrator(parent, 0, 0));
      block.Assemble();

      factor = 2.5;
      block.Assemble();

      BilinearForm full(&vector_fes);
      full.AddDomainIntegrator(
         new ElasticityIntegrator(material, q_lambda, q_mu));
      full.Assemble();
      full.Finalize();
      compare_block(block, full, scalar_fes, vector_fes, 0, 0);
   }
}

} // namespace elasticity_pa
