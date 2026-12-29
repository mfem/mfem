#include "mfem.hpp"
#include "miniapps/mtop/linear_elasticity_solver.hpp"
#include "unit_tests.hpp"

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
