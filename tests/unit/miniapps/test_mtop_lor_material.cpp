#include "mfem.hpp"
#include "miniapps/mtop/linear_elasticity_solver.hpp"
#include "unit_tests.hpp"

using namespace mfem;

TEST_CASE("Elasticity LOR rejects high-order quadrature materials",
          "[Parallel][ElasticityLOR]")
{
   using Preconditioner = LinearElasticitySolver::PreconditionerType;
   const auto type = GENERATE(Preconditioner::LORDiagonalAMG,
                              Preconditioner::LORMonolithicAMG);
   const bool use_lambda = GENERATE(false, true);
   const bool wrapped = GENERATE(false, true);
   CAPTURE(type, use_lambda, wrapped);

   Mesh mesh = Mesh::MakeCartesian2D(Mpi::WorldSize(), 1,
                                     Element::QUADRILATERAL);
   Array<int> partition(mesh.GetNE());
   for (int el = 0; el < mesh.GetNE(); ++el) { partition[el] = el; }
   ParMesh pmesh(MPI_COMM_WORLD, mesh, partition.GetData());
   H1_FECollection collection(2, 2);
   ParFiniteElementSpace space(&pmesh, &collection, 2, Ordering::byNODES);
   const int order = 2*pmesh.GetTypicalElementTransformation()->OrderGrad(
                        space.GetTypicalFE());
   QuadratureSpace qs(pmesh, IntRules.Get(Geometry::SQUARE, order));
   QuadratureFunction samples(qs);
   samples = 2.0;
   QuadratureFunctionCoefficient sampled(samples);
   ProductCoefficient scaled(1.5, sampled);

   LinearElasticitySolver solver(space);
   const int material_rank = wrapped ? Mpi::WorldSize() - 1 : 0;
   if (Mpi::WorldRank() == material_rank)
   {
      Coefficient *material = &sampled;
      if (wrapped) { material = &scaled; }
      if (use_lambda) { solver.SetLambda(*material); }
      else { solver.SetMu(*material); }
   }
   solver.AddBoundaryID(1);
   solver.Assemble();
   solver.SetPreconditionerType(type);
   const char *message = wrapped ? "different mesh" :
                         "LOR/AMG cannot use QuadratureFunctionCoefficient";
   REQUIRE_THROWS_WITH(solver.Assemble(), Catch::Matchers::Contains(message));

   solver.SetLambda(2.0);
   solver.SetMu(3.0);
   solver.Assemble();
   REQUIRE(solver.GetPreconditioner()->Height() == space.GetTrueVSize());
}
