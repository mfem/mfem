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

#include <sstream>

namespace mfem
{
#ifdef MFEM_USE_MPI

TEST_CASE("ParMeshGlobalIndices",  "[Parallel], [ParMesh]")
{
   const int ne = 5;

   for (int dimension = 1; dimension < 4; ++dimension)
   {
      for (int amr=0; amr < 1 + (dimension > 1); ++amr)
      {
         Mesh mesh;
         if (dimension == 1)
         {
            mesh = Mesh::MakeCartesian1D(ne, 1.0);
         }
         else if (dimension == 2)
         {
            if (amr)
            {
               const char *mesh_file = "../../data/amr-quad.mesh";
               mesh = Mesh::LoadFromFile(mesh_file, 1, 1);
            }
            else
            {
               mesh = Mesh::MakeCartesian2D(ne, ne, Element::QUADRILATERAL, 1, 1.0, 1.0);
            }
         }
         else
         {
            if (amr)
            {
               const char *mesh_file = "../../data/amr-hex.mesh";
               mesh = Mesh::LoadFromFile(mesh_file, 1, 1);
            }
            else
            {
               mesh = Mesh::MakeCartesian3D(ne, ne, ne, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
            }
         }


         ParMesh pmesh(MPI_COMM_WORLD, mesh);

         int globalN = 0;

         enum EntityType { VERTEX, EDGE, FACE, ELEMENT };
         // Loop over all types of mesh entities
         for (int e=EntityType::VERTEX; e<=EntityType::ELEMENT; ++e)
         {
            if (amr && dimension > 1 && e != EntityType::ELEMENT)
            {
               continue;
            }

            Array<HYPRE_BigInt> gi;

            switch (e)
            {
               case EntityType::VERTEX:
                  globalN = mesh.GetNV();
                  pmesh.GetGlobalVertexIndices(gi);
                  break;
               case EntityType::EDGE:
                  globalN = dimension == 1 ? mesh.GetNV() : mesh.GetNEdges();
                  pmesh.GetGlobalEdgeIndices(gi);
                  break;
               case EntityType::FACE:
                  globalN = mesh.GetNumFaces();
                  pmesh.GetGlobalFaceIndices(gi);
                  break;
               case EntityType::ELEMENT:
                  globalN = mesh.GetNE();
                  pmesh.GetGlobalElementIndices(gi);
                  break;
            }

            // Verify that the local entities do not share a global index.
            {
               std::set<HYPRE_BigInt> localGI;
               for (int i=0; i<gi.Size(); ++i)
               {
                  localGI.insert(gi[i]);
               }

               REQUIRE(localGI.size() == (std::size_t) gi.Size());
            }

            // Verify that the global indices range from 0 to globalN-1.
            {
               HYPRE_BigInt localMin = gi.Size() > 0 ? gi.Min() :
                                       std::numeric_limits<HYPRE_BigInt>::max();
               HYPRE_BigInt localMax = gi.Size() > 0 ? gi.Max() :
                                       std::numeric_limits<HYPRE_BigInt>::min();

               HYPRE_BigInt globalMin, globalMax;
               MPI_Allreduce(&localMin, &globalMin, 1, HYPRE_MPI_BIG_INT, MPI_MIN,
                             MPI_COMM_WORLD);
               MPI_Allreduce(&localMax, &globalMax, 1, HYPRE_MPI_BIG_INT, MPI_MAX,
                             MPI_COMM_WORLD);

               REQUIRE((globalMin == 0 && globalMax == globalN-1));
            }
         }
      }
   }
}

TEST_CASE("Shared segment endpoints on a parallel NC mesh",
          "[Parallel][ParMesh][GPU]")
{
   const int ranks = Mpi::WorldSize();
   if (ranks < 2) { return; }
   const int rank = Mpi::WorldRank();
   const int cells = 2*ranks;
   for (int degree : {1, 2})
   {
      CAPTURE(degree);
      Mesh mesh = Mesh::MakeCartesian1D(cells);
      mesh.EnsureNCMesh(true);
      Array<int> partition(cells);
      for (int cell = 0; cell < cells; ++cell)
      {
         partition[cell] = std::max(0, cell - 1)/2;
      }
      ParMesh parallel(MPI_COMM_WORLD, mesh, partition);
      L2_FECollection basis(degree, 1);
      ParFiniteElementSpace space(&parallel, &basis);
      auto check_trace = [&](int interface_shift)
      {
         ParGridFunction field(&space);
         FunctionCoefficient profile([rank](const Vector &point)
         { return 4*rank + 3*point(0); });
         field.ProjectCoefficient(profile);
         field.ExchangeFaceNbrData();
         const int neighbors = (rank > 0) + (rank < ranks-1);
         REQUIRE(parallel.GetNSharedFaces() == neighbors);
         REQUIRE(parallel.GetNFaceNeighborElements() == neighbors);
         int left_faces = 0;
         for (int shared = 0; shared < neighbors; ++shared)
         {
            auto *face = parallel.GetSharedFaceTransformations(shared);
            face->SetAllIntPoints(&Geometries.GetCenter(Geometry::POINT));
            const bool left = face->GetElement1IntPoint().x == 0;
            left_faces += left;
            const int peer = left ? rank-1 : rank+1;
            const int vertex = 2*std::max(rank, peer) + interface_shift;
            const real_t position = real_t(vertex)/cells;
            const auto &point = face->GetElement2IntPoint();
            Vector physical(1);
            face->Elem2->Transform(point, physical);
            CHECK(physical(0) == MFEM_Approx(position));
            CHECK(field.GetValue(face->Elem2No, point) ==
                  MFEM_Approx(4*peer + 3*position));
         }
         CHECK(left_faces == (rank > 0));
      };
      check_trace(1);
      Array<int> marked;
      for (int cell = 0; cell < parallel.GetNE(); ++cell)
      {
         Vector center;
         parallel.GetElementCenter(cell, center);
         const real_t location = center(0)*cells;
         if (location > 2 && location < 3) { marked.Append(cell); }
      }
      parallel.GeneralRefinement(marked);
      space.Update(false);
      REQUIRE(parallel.GetGlobalNE() == cells+1);
      check_trace(1);
      Vector errors(parallel.GetNE());
      errors = 0.0;
      REQUIRE(parallel.DerefineByError(errors, 0.025));
      space.Update(false);
      check_trace(1);
      parallel.Rebalance();
      space.Update(false);
      check_trace(0);
   }
}

TEST_CASE("ParMeshSharedFaces", "[Parallel], [ParMesh]")
{
   const char *mesh_file = "../../data/fichera-amr.mesh";

   Mesh mesh(mesh_file);
   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   pmesh.ExchangeFaceNbrData();

   const int nshared = pmesh.GetNSharedFaces();
   int local_ghosts_nonmatching = 0;
   for (int sf = 0; sf < nshared; sf++)
   {
      const int f = pmesh.GetSharedFace(sf);
      FaceElementTransformations *ftr =
         pmesh.GetSharedFaceTransformationsByLocalIndex(f, false);
      if (f != ftr->ElementNo) { local_ghosts_nonmatching++; }
   }

   int global_ghosts_nonmatching = 0;
   MPI_Allreduce(&local_ghosts_nonmatching, &global_ghosts_nonmatching, 1, MPI_INT,
                 MPI_SUM, pmesh.GetComm());

   REQUIRE(global_ghosts_nonmatching == 0);
}

namespace simplicial
{

double exact(const Vector &xvec)
{
   // The exact solution is linear and is harmonic
   return xvec[0] + xvec[1] + xvec[2];
}

void SolveDiffusionProblem(ParMesh &mesh, Vector &x_out)
{
   H1_FECollection fec(1, mesh.Dimension());
   ParFiniteElementSpace fes(&mesh, &fec);

   // Right-hand side is zero since exact solution is harmonic
   ParLinearForm b(&fes);
   b.Assemble();

   ParBilinearForm a(&fes);
   a.AddDomainIntegrator(new DiffusionIntegrator);
   a.Assemble();

   Array<int> ess_tdof_list, ess_bdr;
   if (mesh.bdr_attributes.Size())
   {
      ess_bdr.SetSize(mesh.bdr_attributes.Max());
      ess_bdr = 1;
      fes.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
   }

   // Use the exact solution as boundary conditions
   ParGridFunction x(&fes);
   FunctionCoefficient exact_coeff(exact);
   x.ProjectBdrCoefficient(exact_coeff, ess_bdr);

   OperatorPtr A;
   Vector B, X;
   a.FormLinearSystem(ess_tdof_list, x, b, A, X, B);

   CGSolver cg(MPI_COMM_WORLD);
   cg.SetRelTol(1e-12);
   cg.SetMaxIter(2000);
   cg.SetPrintLevel(1);
   cg.SetOperator(*A);
   // X = 0.0;
   cg.Mult(B, X);
   x_out = X;
}

}

TEST_CASE("ParMeshMakeSimplicial", "[Parallel], [ParMesh]")
{
   // Test that the parallel mesh obtained by ParMesh::MakeSimplicial is valid.
   // This test solves a Poisson problem on a 3x3x3 hex mesh, and on the tet
   // mesh obtained by splitting the hexes into tets. The finite element space
   // is linear in both cases, and the exact solution is also linear, so it will
   // be recovered exactly in both cases. The vertices of both meshes are the
   // same, so we check that the resulting discrete solutions are identical up
   // to solver tolerance.

   Mesh mesh = Mesh::MakeCartesian3D(3, 3, 3, Element::HEXAHEDRON);
   if (GENERATE(false,true))
   {
      mesh.SetCurvature(2);
   }
   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   ParMesh pmesh_tet = ParMesh::MakeSimplicial(pmesh);

   Vector x, x_tet;
   simplicial::SolveDiffusionProblem(pmesh, x);
   simplicial::SolveDiffusionProblem(pmesh_tet, x_tet);

   x -= x_tet;
   REQUIRE(x.Normlinf() == MFEM_Approx(0.0));

   // Quartic H1 has multiple DOFs per edge and per triangular face.
   // Distributing true DOFs must preserve an affine field across ranks.
   H1_FECollection fec(4, 3);
   ParFiniteElementSpace fes(&pmesh_tet, &fec);
   ParGridFunction u(&fes);
   FunctionCoefficient coeff([](const Vector &x)
   { return x[0] + 2*x[1] + 4*x[2]; });
   u.ProjectCoefficient(coeff);
   Vector true_dofs;
   u.GetTrueDofs(true_dofs);
   u.SetFromTrueDofs(true_dofs);
   REQUIRE(u.ComputeL2Error(coeff) == MFEM_Approx(0.0));
}

TEST_CASE("ParMeshPrintLoadEmptyCurvedPartitions", "[Parallel], [ParMesh]")
{
   const int dim = GENERATE(2, 3);
   Mesh mesh = (dim == 2) ?
               Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL) :
               Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
   mesh.SetCurvature(2);
   ParMesh pmesh(MPI_COMM_WORLD, mesh);

   const int local_empty = pmesh.GetNE() == 0;
   const auto empty_partitions = pmesh.ReduceInt(local_empty);
   REQUIRE(empty_partitions == Mpi::WorldSize() - 1);

   std::ostringstream output;
   pmesh.ParPrint(output);
   std::istringstream input(output.str());
   ParMesh recovered(MPI_COMM_WORLD, input);

   REQUIRE(recovered.GetNE() == pmesh.GetNE());
   REQUIRE(recovered.GetGlobalNE() == 1);
   REQUIRE(recovered.GetNodes() != nullptr);
   REQUIRE(recovered.SpaceDimension() == dim);
   REQUIRE(recovered.GetTypicalElementGeometry() ==
           (dim == 2 ? Geometry::SQUARE : Geometry::CUBE));
   REQUIRE(recovered.GetNodes()->Size() == pmesh.GetNodes()->Size());

   if (recovered.GetNodes()->Size() > 0)
   {
      Vector node_difference(recovered.GetNodes()->Size());
      node_difference = *recovered.GetNodes();
      node_difference -= *pmesh.GetNodes();
      REQUIRE(node_difference.Normlinf() == MFEM_Approx(0.0));
   }
}

TEST_CASE("ParMeshMakeSimplicial interior boundary", "[Parallel], [ParMesh]")
{
   if (Mpi::WorldSize() < 2) { return; }

   const int order = GENERATE(1, 2);
   const int rank = Mpi::WorldRank();

   Mesh mesh = Mesh::MakeCartesian2D(2, 1, Element::QUADRILATERAL,
                                     true, 2.0, 1.0, false);
   // Add an interior boundary that points downwards, opposite to the
   // orientation of the left quad's edge. This is valid for an interior
   // boundary, even when its adjacent elements belong to different ranks.
   mesh.AddBdrSegment(4, 1, 5);
   mesh.FinalizeTopology();

   if (order > 1) { mesh.SetCurvature(order); }

   // Extra ranks have empty partitions.
   int partitioning[] = {0, 1};
   ParMesh pmesh(MPI_COMM_WORLD, mesh, partitioning);
   REQUIRE(pmesh.GetNSharedFaces() == (rank < 2 ? 1 : 0));

   ParMesh simplex_mesh = ParMesh::MakeSimplicial(pmesh);
   REQUIRE(simplex_mesh.GetNE() == (rank < 2 ? 2 : 0));
   REQUIRE(simplex_mesh.GetNBE() == pmesh.GetNBE());
   REQUIRE(simplex_mesh.GetNSharedFaces() == (rank < 2 ? 1 : 0));
   REQUIRE(simplex_mesh.CheckElementOrientation(false) == 0);
   for (int i = 0; i < simplex_mesh.GetNE(); i++)
   {
      REQUIRE(simplex_mesh.GetElementGeometry(i) == Geometry::TRIANGLE);
   }
   for (int i = 0; i < simplex_mesh.GetNBE(); i++)
   {
      REQUIRE(simplex_mesh.GetBdrAttribute(i) == pmesh.GetBdrAttribute(i));
   }
}

TEST_CASE("ParMesh MakeRefined tetrahedra shared faces", "[Parallel][ParMesh]")
{
   // ParMesh::MakeRefined places the vertices of refined shared faces from
   // the H1 face DOFs of the original mesh. At refinement factor 4 and above,
   // those vertices must come from GetFaceDofs of the local face;
   // GetSharedTriangleDofs can map them off the refined volume face table,
   // and FinalizeParTopo then aborts in STable3D::operator().
   Mesh serial = Mesh::MakeCartesian3D(2, 2, 2, Element::TETRAHEDRON);
   ParMesh pmesh(MPI_COMM_WORLD, serial);

   const int ref_factor = GENERATE(3, 4);
   ParMesh refined =
      ParMesh::MakeRefined(pmesh, ref_factor, BasisType::GaussLobatto);

   REQUIRE(refined.GetNE() ==
           pmesh.GetNE() * ref_factor * ref_factor * ref_factor);
   REQUIRE(refined.CheckElementOrientation(false) == 0);
}

#endif // MFEM_USE_MPI

} // namespace mfem
