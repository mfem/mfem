#include "mfem.hpp"
#include "miniapps/mtop/linear_elasticity_solver.hpp"
#include "unit_tests.hpp"
#include <stdexcept>

using namespace mfem;

namespace
{
ParMesh MakeSolverMesh()
{
   Mesh mesh = Mesh::MakeCartesian2D(Mpi::WorldSize(), 1, Element::QUADRILATERAL);
   Array<int> partition(mesh.GetNE());
   for (int element = 0; element < mesh.GetNE(); ++element)
   {
      partition[element] = element;
   }
   return ParMesh(MPI_COMM_WORLD, mesh, partition.GetData());
}

void CheckLoadsAgainstReference(LinearElasticitySolver &solver,
                                ParLinearForm &reference)
{
   auto &space = solver.GetFESpace();
   Vector rhs(space.GetTrueVSize()), expected, actual;
   reference.Assemble();
   reference.ParallelAssemble(rhs);
   solver.Mult(rhs, expected);
   ParGridFunction solution(&space);
   solver.Solve(solution);
   solution.GetTrueDofs(actual);
   actual -= expected;
   const real_t norm2 = InnerProduct(space.GetComm(), expected, expected);
   CHECK(norm2 > 0.0);
   CHECK(InnerProduct(space.GetComm(), actual, actual) < 1e-16 * norm2);
}
}

TEST_CASE("Elasticity solver reports nonconvergence and can retry",
          "[Parallel][ElasticitySolver]")
{
   const bool adjoint = GENERATE(false, true);
   CAPTURE(adjoint);
   ParMesh mesh = MakeSolverMesh();
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&mesh, &collection, 2);
   LinearElasticitySolver solver(space);
   solver.AddBoundaryID(1);
   Vector exact(space.GetTrueVSize()), rhs(exact.Size()), solution;
   exact.Randomize(107 + Mpi::WorldRank());
   exact.SetSubVector(solver.GetEssentialTrueDofs(), 0.0);
   solver.GetOperator()->Mult(exact, rhs);
   solution = exact;
   const auto solve = [&]()
   {
      if (adjoint) { solver.MultTranspose(rhs, solution); }
      else { solver.Mult(rhs, solution); }
   };

   solver.SetMaxIter(1);
   REQUIRE_THROWS_WITH(solve(), Catch::Matchers::Contains("CG did not converge"));
   REQUIRE(solver.GetNumIterations() == 1);
   solver.SetMaxIter(500);
   solve();
   solution -= exact;
   REQUIRE(InnerProduct(space.GetComm(), solution, solution) <
           1e-16*InnerProduct(space.GetComm(), exact, exact));
}

TEST_CASE("Elasticity solver checks boundary keys collectively",
          "[Parallel][ElasticitySolver]")
{
   if (Mpi::WorldSize() < 2) { return; }
   ParMesh mesh = MakeSolverMesh();
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&mesh, &collection, 2);
   LinearElasticitySolver solver(space);
   solver.AddBoundaryID(1);
   solver.Assemble();
   SECTION("Only the root adds a displacement")
   {
      if (Mpi::Root()) { solver.AddDisplacementBC(2, 0, 1.0); }
   }
   SECTION("Different components with the same number of keys")
   {
      solver.AddDisplacementBC(2, Mpi::Root() ? 0 : 1, 1.0);
   }
   REQUIRE_THROWS_WITH(solver.Assemble(),
                       Catch::Matchers::Contains("boundary keys must match on all ranks"));
   solver.ClearBoundaryConditions();
   solver.AddDisplacementBC(1, 0, real_t(Mpi::WorldRank()));
   solver.Assemble();
}

TEST_CASE("Elasticity AMG preconditioners preserve mixed boundary constraints",
          "[Parallel][ElasticitySolver]")
{
   ParMesh mesh = MakeSolverMesh();
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&mesh, &collection, 2, Ordering::byNODES);
   VectorConstantCoefficient zero(Vector({0.0, 0.0}));
   LinearElasticitySolver solver(space);
   using Prec = LinearElasticitySolver::PreconditionerType;
   const auto preconditioner = GENERATE(Prec::AMG, Prec::LORMonolithicAMG);
   const auto ordering = GENERATE(Ordering::byNODES, Ordering::byVDIM);
   CAPTURE(preconditioner, ordering);
   solver.SetPreconditionerType(preconditioner);
   solver.SetMonolithicLOROrdering(ordering);
   solver.AddBoundaryID(1);
   solver.AddDisplacementBC(2, zero);
   solver.AddDisplacementBC(3, 1, 0.0);

   Array<int> marker(mesh.bdr_attributes.Max()), expected, component_dofs;
   marker = 0;
   marker[0] = marker[1] = 1;
   for (int component = 0; component < 2; ++component)
   {
      marker[2] = (component == 1);
      space.GetEssentialTrueDofs(marker, component_dofs, component);
      expected.Append(component_dofs);
   }
   expected.Sort();
   CHECK(solver.GetEssentialTrueDofs() == expected);

   Vector exact(space.GetTrueVSize()), rhs(exact.Size()), solution;
   exact.Randomize(147 + Mpi::WorldRank());
   exact.SetSubVector(expected, 0.0);
   solver.GetOperator()->Mult(exact, rhs);
   solver.MultTransposeAssembled(rhs, solution);
   solution -= exact;
   CHECK(InnerProduct(space.GetComm(), solution, solution) <
         1e-16 * InnerProduct(space.GetComm(), exact, exact));
}

TEST_CASE("Elasticity solver propagates local load errors and can retry",
          "[Parallel][ElasticitySolver]")
{
   ParMesh mesh = MakeSolverMesh();
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&mesh, &collection, 2);
   bool fail = Mpi::Root();
   VectorFunctionCoefficient load(2, [&fail](const Vector &, Vector &value)
   {
      if (fail) { throw std::runtime_error("load evaluation failed"); }
      value = 0.0;
   });
   VectorDeltaCoefficient point(Vector({1.0, 0.0}), 0.75, 0.4, 0.0);
   LinearElasticitySolver solver(space);
   solver.AddBoundaryID(1);
   SECTION("Volume load") { solver.AddVolumeLoad(1, load); }
   SECTION("Boundary load") { solver.AddBoundaryLoad(1, load); }
   SECTION("Volume and point loads")
   {
      solver.AddVolumeLoad(1, load);
      solver.AddVolumeLoad(1, point);
   }

   ParGridFunction solution(&space);
   solution = 1.0;
   const auto failure = Catch::Matchers::Contains("rank 0: load evaluation failed");
   CHECK_THROWS_WITH(solver.Solve(solution), failure);
   CHECK(solution.Min() == 1.0);
   CHECK(solution.Max() == 1.0);
   fail = false;
   solver.Solve(solution);
   CHECK(solution.Normlinf() == 0.0);
}

TEST_CASE("Elasticity solver propagates prescribed displacement errors before sharing dofs",
          "[Parallel][ElasticitySolver]")
{
   ParMesh mesh = MakeSolverMesh();
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&mesh, &collection, 2);
   bool fail = Mpi::Root();
   FunctionCoefficient displacement([&](const Vector &)
   {
      if (fail) { throw std::runtime_error("invalid displacement sample"); }
      return 1.0;
   });
   VectorFunctionCoefficient translation(2, [&](const Vector &, Vector &value)
   {
      if (fail) { throw std::runtime_error("invalid displacement sample"); }
      value[0] = 1.0;
      value[1] = 0.0;
   });
   LinearElasticitySolver solver(space);
   solver.AddBoundaryID(1);
   SECTION("Scalar component") { solver.AddDisplacementBC(1, 0, displacement); }
   SECTION("Vector displacement") { solver.AddDisplacementBC(1, translation); }

   ParGridFunction solution(&space);
   solution = 2.0;
   const auto error = Catch::Matchers::Contains("rank 0: invalid displacement sample");
   CHECK_THROWS_WITH(solver.Solve(solution), error);
   CHECK(solution.Min() == 2.0);
   CHECK(solution.Max() == 2.0);
   fail = false;
   solver.Solve(solution);
   CHECK(solution.ComputeL2Error(translation) < 1e-10);
}

TEST_CASE("Elasticity loads accumulate on the same attribute",
          "[Parallel][ElasticitySolver]")
{
   ParMesh mesh = MakeSolverMesh();
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&mesh, &collection, 2);
   Vector first_value({1.0, 0.0}), second_value({0.0, 1.0}), sum({1.0, 1.0});
   VectorConstantCoefficient first(first_value), second(second_value), both(sum);
   LinearElasticitySolver solver(space);
   solver.AddBoundaryID(1);
   Array<int> marker(mesh.bdr_attributes.Max());
   ParLinearForm reference(&space);
   SECTION("Body forces")
   {
      solver.AddVolumeLoad(1, first);
      solver.AddVolumeLoad(1, second);
      reference.AddDomainIntegrator(new VectorDomainLFIntegrator(both));
   }
   SECTION("Tractions")
   {
      solver.AddBoundaryLoad(3, first);
      solver.AddBoundaryLoad(3, second);
      marker = 0;
      marker[2] = 1;
      reference.AddBoundaryIntegrator(new VectorBoundaryLFIntegrator(both), marker);
   }
   CheckLoadsAgainstReference(solver, reference);
}

TEST_CASE("Elasticity point loads use their owning element and attribute",
          "[Parallel][ElasticitySolver]")
{
   ParMesh mesh = MakeSolverMesh();
   mesh.GetElement(0)->SetAttribute(1 + Mpi::WorldRank());
   mesh.SetAttributes();
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&mesh, &collection, 2);
   const bool shared_face = GENERATE(false, true);
   const int ranks = Mpi::WorldSize();
   if (shared_face && ranks == 1) { return; }
   const int attribute = shared_face ? 1 : ranks;
   const real_t center = shared_face ? 1.0 / ranks : 1.0 - 0.5 / ranks;
   CAPTURE(shared_face, attribute, center);
   Vector direction({1.0, 0.0});
   VectorDeltaCoefficient force(direction, center, 0.4, 1.0);
   VectorConstantCoefficient body(direction);
   LinearElasticitySolver solver(space);
   solver.AddBoundaryID(1);
   solver.AddVolumeLoad(attribute, force);
   solver.AddVolumeLoad(1, body);
   solver.AddVolumeLoad(attribute == 1 ? 2 : 1, force);
   solver.AddVolumeLoad(attribute, force);

   Array<int> marker(mesh.attributes.Max());
   marker = 0;
   marker[0] = 1;
   ParLinearForm reference(&space);
   reference.AddDomainIntegrator(new VectorDomainLFIntegrator(body), marker);
   reference.AddDomainIntegrator(new VectorDomainLFIntegrator(force));
   reference.AddDomainIntegrator(new VectorDomainLFIntegrator(force));
   CheckLoadsAgainstReference(solver, reference);

   solver.ClearLoads();
   ParGridFunction zero(&space);
   solver.Solve(zero);
   CHECK(zero.Normlinf() < 1e-10);
}

TEST_CASE("Elasticity point load registration is checked collectively",
          "[Parallel][ElasticitySolver]")
{
   if (Mpi::WorldSize() < 2) { return; }
   ParMesh mesh = MakeSolverMesh();
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&mesh, &collection, 2);
   Vector direction({1.0, 0.0});
   VectorDeltaCoefficient force(direction, 0.25, 0.4, 1.0);
   LinearElasticitySolver solver(space);
   solver.AddBoundaryID(1);
   SECTION("Only one rank registers a force")
   {
      if (Mpi::Root()) { solver.AddVolumeLoad(1, force); }
   }
   SECTION("Different centers")
   {
      if (Mpi::Root()) { force.SetDeltaCenter(Vector({0.75, 0.4})); }
      solver.AddVolumeLoad(1, force);
   }
   SECTION("Different attributes") { solver.AddVolumeLoad(Mpi::Root() ? 1 : 2, force); }
   ParGridFunction solution(&space);
   CHECK_THROWS_WITH(solver.Solve(solution), Catch::Matchers::Contains(
                        "Point load attributes and centers must match on all ranks"));
   solver.ClearLoads();
   solver.Solve(solution);
   CHECK(solution.Normlinf() == 0.0);
}

TEST_CASE("Elasticity solver reports local PA assembly errors on every rank",
          "[Parallel][ElasticitySolver]")
{
   ParMesh mesh = MakeSolverMesh();
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&mesh, &collection, 2);
   const int order = 2 * mesh.GetTypicalElementTransformation()->OrderGrad(
                        space.GetTypicalFE());
   QuadratureSpace quadrature(mesh, IntRules.Get(Geometry::SQUARE, order + 4));
   QuadratureFunction samples(quadrature);
   samples = 1.0;
   QuadratureFunctionCoefficient material(samples);
   LinearElasticitySolver solver(space);
   solver.AddBoundaryID(1);
   solver.Assemble();

   if (Mpi::Root()) { solver.SetMu(material); }
   CHECK_THROWS_WITH(solver.Assemble(),
                     Catch::Matchers::Contains("Orders differ"));
   CHECK(solver.NeedsAssembly());
   if (Mpi::Root()) { solver.SetMu(1.0); }
   solver.Assemble();
   CHECK_FALSE(solver.NeedsAssembly());
   REQUIRE(solver.GetOperator()->Height() == space.GetTrueVSize());
}

TEST_CASE("Adjoint elasticity warm starts enforce homogeneous constraints",
          "[Parallel][ElasticitySolver]")
{
   ParMesh mesh = MakeSolverMesh();
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&mesh, &collection, 2);
   LinearElasticitySolver solver(space);
   solver.SetLambda(1e-28);
   solver.SetMu(1e-28);
   solver.AddBoundaryID(1);
   solver.iterative_mode = true;

   Vector exact(space.GetTrueVSize()), rhs(exact.Size()), solution(exact.Size());
   const auto &essential = solver.GetEssentialTrueDofs();
   exact.Randomize(101 + Mpi::WorldRank());
   exact.SetSubVector(essential, 0.0);
   solver.GetOperator()->Mult(exact, rhs);

   const bool exact_interior = GENERATE(false, true);
   if (exact_interior) { solution = exact; }
   else { solution = 0.0; }
   solution.SetSubVector(essential, 1.0);
   solver.MultTranspose(rhs, solution);
   if (exact_interior) { CHECK(solver.GetNumIterations() == 0); }
   solution -= exact;
   REQUIRE(InnerProduct(space.GetComm(), solution, solution) <
           1e-16 * InnerProduct(space.GetComm(), exact, exact));
}

TEST_CASE("Cold elasticity solve preserves a prescribed rigid translation",
          "[Parallel][ElasticitySolver]")
{
   const real_t modulus = GENERATE(1.0, 1e-28);
   CAPTURE(modulus);
   ParMesh mesh = MakeSolverMesh();
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&mesh, &collection, 2);
   Vector shift({1.0, 0.0});
   VectorConstantCoefficient translation(shift);
   LinearElasticitySolver solver(space);
   solver.SetLambda(modulus);
   solver.SetMu(modulus);
   VectorConstantCoefficient zero(Vector({0.0, 0.0}));
   FunctionCoefficient height([](const Vector &point) { return point(1); });
   SECTION("Vector displacement")
   {
      solver.AddDisplacementBC(1, translation);
   }
   SECTION("Scalar components override vector data only on their attribute")
   {
      solver.AddDisplacementBC(1, zero);
      solver.AddDisplacementBC(1, 0, shift(0));
      solver.AddDisplacementBC(1, 1, height);
      solver.AddDisplacementBC(2, translation);
      solver.AddDisplacementBC(2, 0, shift(0));
   }

   Vector rhs(space.GetTrueVSize()), solution;
   rhs = 0.0;
   solver.Mult(rhs, solution);
   ParGridFunction exact(&space);
   exact.ProjectCoefficient(translation);
   Vector expected;
   exact.GetTrueDofs(expected);
   solution -= expected;
   REQUIRE(InnerProduct(space.GetComm(), solution, solution) <
           1e-16 * InnerProduct(space.GetComm(), expected, expected));
}
