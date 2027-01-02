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
#include "aniso_test_utils.hpp"
#include <algorithm>
#include <limits>

#ifdef MFEM_USE_MPI
namespace mfem
{
using anisotropic_test::ElementCenter;
using anisotropic_test::CheckQuadraticH1Reproduction;

namespace
{

/** Check that the slave areas sum to one for each locally owned master face.
    These hexahedral tests produce rectangular slave faces in the master's
    unit-square reference coordinates. OrientedPointMatrix maps each slave's
    corners into that square, so its bounding-box area gives its contribution
    to the master face. An incomplete slave list leaves missing area and fails
    the check. Only the rank owning the master element checks its coverage.

    This checks total area; it does not independently rule out overlapping
    slaves whose excess area compensates for a gap. */
void CheckOwnedMasterFaceCoverage(ParMesh &mesh)
{
   const NCMesh::NCList &list = mesh.ncmesh->GetFaceList();
   for (const auto &master : list.masters)
   {
      if (mesh.ncmesh->GetElement(master.element).rank != Mpi::WorldRank())
      { continue; }
      real_t covered = 0;
      for (int s = master.slaves_begin; s < master.slaves_end; s++)
      {
         DenseMatrix points;
         list.OrientedPointMatrix(list.slaves[s], points);
         REQUIRE(points.Height() == 2);
         real_t lo[2] = {1, 1}, hi[2] = {0, 0};
         for (int v = 0; v < points.Width(); v++)
         {
            for (int d = 0; d < 2; d++)
            {
               lo[d] = std::min(lo[d], points(d, v));
               hi[d] = std::max(hi[d], points(d, v));
            }
         }
         covered += (hi[0] - lo[0]) * (hi[1] - lo[1]);
      }
      CHECK(covered == MFEM_Approx(1.0));
   }
}
}

TEST_CASE("Mixed anisotropic refinements preserve nested master faces",
          "[Parallel][NCMesh][AnisotropicFaceHierarchy]")
{
   const bool rotated = GENERATE(false, true);
   const bool split_owners = GENERATE(false, true);
   Mesh coarse = Mesh::MakeCartesian3D(1, 2, 1, Element::HEXAHEDRON);
   if (rotated)
   {
      // Local X/Y/Z map to global Y/Z/X, respectively.
      const int permutation[8] = {0, 3, 7, 4, 1, 2, 6, 5};
      for (int e = 0; e < coarse.GetNE(); e++)
      {
         int *vertices = coarse.GetElement(e)->GetVertices();
         Array<int> old(8);
         std::copy(vertices, vertices + 8, old.begin());
         for (int i = 0; i < 8; i++) { vertices[i] = old[permutation[i]]; }
      }
      coarse.FinalizeTopology();
   }
   coarse.EnsureNCMesh();
   const int partition[2] = {0, split_owners && Mpi::WorldSize() > 1 ? 1 : 0};
   ParMesh mesh(MPI_COMM_WORLD, coarse, partition);
   const int x = rotated ? Refinement::Z : Refinement::X;
   const int z = rotated ? Refinement::Y : Refinement::Z;
   Array<Refinement> refs;
   std::set<int> conflicts;

   // Give the upper hex two Z strips against the lower hex's unsplit face.
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      if (ElementCenter(mesh, e, 1) > 0.5)
      { refs.Append(Refinement(e, z)); }
   }
   REQUIRE_FALSE(mesh.AnisotropicConflict(refs, conflicts));
   mesh.GeneralRefinement(refs, 1, 0);
   CHECK(mesh.GetGlobalNE() == 3);

   // The lower hex splits X; the uppermost strip splits XZ. Their final faces
   // are nested, but the new XZ face center must use the lower hex's existing
   // Z-edge ancestry so traversal can find both upper quarter-strip slaves.
   refs.SetSize(0);
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      const bool uppermost = ElementCenter(mesh, e, 1) > 0.5 &&
                             ElementCenter(mesh, e, 2) > 0.5;
      refs.Append(Refinement(e, uppermost ? x | z : x));
   }
   REQUIRE_FALSE(mesh.AnisotropicConflict(refs, conflicts));
   mesh.GeneralRefinement(refs, 1, 0);
   CHECK(mesh.GetGlobalNE() == 8);
   CheckOwnedMasterFaceCoverage(mesh);
   CheckQuadraticH1Reproduction(mesh);

   // Subdivide the left lower strip once more so it already matches the next
   // X request. The next conflict must come from the upper quarter strips,
   // which an incomplete master-face list would omit.
   refs.SetSize(0);
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      if (ElementCenter(mesh, e, 1) > 0.5 &&
          ElementCenter(mesh, e, 0) < 0.5 &&
          ElementCenter(mesh, e, 2) < 0.5)
      { refs.Append(Refinement(e, x)); }
   }
   REQUIRE_FALSE(mesh.AnisotropicConflict(refs, conflicts));
   mesh.GeneralRefinement(refs, 1, 0);
   CHECK(mesh.GetGlobalNE() == 9);
   CheckOwnedMasterFaceCoverage(mesh);

   refs.SetSize(0);
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      if (ElementCenter(mesh, e, 1) < 0.5 &&
          ElementCenter(mesh, e, 0) < 0.5)
      { refs.Append(Refinement(e, x)); }
   }
   REQUIRE(mesh.AnisotropicConflict(refs, conflicts));
   CheckQuadraticH1Reproduction(mesh);
}

TEST_CASE("Deep anisotropic face coverage preserves coordinate range",
          "[Parallel][NCMesh][AnisotropicFaceHierarchy]")
{
   Mesh coarse = Mesh::MakeCartesian3D(1, 2, 1, Element::HEXAHEDRON);
   coarse.EnsureNCMesh();
   const int partition[2] = {0, Mpi::WorldSize() > 1 ? 1 : 0};
   ParMesh mesh(MPI_COMM_WORLD, coarse, partition);
   // A corner of the upper hex is refined in both tangential directions.
   // Each coordinate stays on the supported dyadic grid, while the smallest
   // face area has a denominator beyond FaceCoordinate's storage bound.
   const int rounds = 31;
   for (int round = 0; round < rounds; round++)
   {
      int corner = -1;
      real_t best = std::numeric_limits<real_t>::max();
      for (int e = 0; e < mesh.GetNE(); e++)
      {
         if (ElementCenter(mesh, e, 1) <= 0.5) { continue; }
         const real_t score = ElementCenter(mesh, e, 0) +
                              ElementCenter(mesh, e, 2);
         if (score < best) { best = score; corner = e; }
      }
      Array<Refinement> refs;
      if (corner >= 0) { refs.Append(Refinement(corner, Refinement::XZ)); }
      std::set<int> conflicts;
      REQUIRE_FALSE(mesh.AnisotropicConflict(refs, conflicts));
      mesh.GeneralRefinement(refs, 1, 0);
      CheckOwnedMasterFaceCoverage(mesh);
   }
   CHECK(mesh.GetGlobalNE() == 2 + 3*rounds);
   CheckQuadraticH1Reproduction(mesh);
}

TEST_CASE("Parallel anisotropic batches preserve nested ghost interfaces",
          "[Parallel][NCMesh][AnisotropicFaceHierarchy]")
{
   if (Mpi::WorldSize() != 4) { return; }
   const real_t scale = GENERATE(real_t(0.5), real_t(1)/3);

   Mesh coarse = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON);
   coarse.EnsureNCMesh();
   auto cell_id = [](const Mesh &mesh, int e)
   {
      return int(4*ElementCenter(mesh, e, 0)) +
             4*int(4*ElementCenter(mesh, e, 1)) +
             16*int(4*ElementCenter(mesh, e, 2));
   };
   // Split Cartesian cell 53 in Y. Its two leaves meet unsplit cell 54 on
   // their X faces, giving a nested interface with a different owner.
   // MakeCartesian3D uses space-filling-curve ordering by default, so identify
   // the cell geometrically rather than treating its Cartesian ID as an index.
   Array<Refinement> initial;
   for (int e = 0; e < coarse.GetNE(); e++)
   {
      if (cell_id(coarse, e) == 53)
      { initial.Append(Refinement(e, Refinement::Y)); }
   }
   REQUIRE(initial.Size() == 1);
   coarse.GeneralRefinement(initial);
   Array<int> partition(coarse.GetNE());
   for (int e = 0; e < coarse.GetNE(); e++)
   {
      const int cell = cell_id(coarse, e);
      partition[e] = cell == 54 ? 0 : cell/16;
   }
   ParMesh mesh(MPI_COMM_WORLD, coarse, partition.GetData());

   // Explicitly split both sides in Z at the same scale. The finer Y strips
   // remain contained in the opposite Z strips, so every batch is compatible.
   // Ranks 1 and 2 have empty requests but participate in all exchanges.
   // Exercise midpoint and directed-third batches without the promotion API.
   for (int round = 0; round < 7; round++)
   {
      Array<Refinement> refs;
      for (int e = 0; e < mesh.GetNE(); e++)
      {
         const int cell = cell_id(mesh, e);
         if (cell == 53 || cell == 54)
         { refs.Append(Refinement(e, Refinement::Z, scale)); }
      }
      std::set<int> conflicts;
      REQUIRE_FALSE(mesh.AnisotropicConflict(refs, conflicts));
      mesh.GeneralRefinement(refs, 1, 0);
      CHECK(mesh.GetGlobalNE() == 62 + 3*(1 << (round + 1)));
      CheckOwnedMasterFaceCoverage(mesh);
   }
   CheckQuadraticH1Reproduction(mesh);
}

}
#endif
