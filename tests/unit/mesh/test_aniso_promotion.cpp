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
#include <random>

#ifdef MFEM_USE_MPI
namespace mfem
{
using anisotropic_test::ElementCenter;
using anisotropic_test::CheckQuadraticH1Reproduction;

namespace
{
void CheckPromotionSpace(ParMesh &mesh)
{
   CheckQuadraticH1Reproduction(mesh);
   real_t local_volume = 0, volume;
   for (int e = 0; e < mesh.GetNE(); e++)
   { local_volume += mesh.GetElementVolume(e); }
   MPI_Allreduce(&local_volume, &volume, 1, MFEM_MPI_REAL_T, MPI_SUM,
                 mesh.GetComm());
   CHECK(volume == MFEM_Approx(1.0));
}
}

TEST_CASE("Parallel anisotropic promotion crossing directions",
          "[Parallel][NCMesh][AnisoPromotion]")
{
   const bool rotated = GENERATE(false, true);
   Mesh coarse = Mesh::MakeCartesian3D(2, 1, 1, Element::HEXAHEDRON);
   if (rotated)
   {
      // A cyclic permutation of the second hex's reference axes preserves
      // orientation: its X/Y/Z map to global Y/Z/X, respectively.
      int *v = coarse.GetElement(1)->GetVertices();
      const int old[8] = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
      const int permutation[8] = {0, 3, 7, 4, 1, 2, 6, 5};
      for (int i = 0; i < 8; i++) { v[i] = old[permutation[i]]; }
      coarse.FinalizeTopology();
   }
   coarse.EnsureNCMesh();
   const int partition[2] = {0, Mpi::WorldSize() > 1 ? 1 : 0};
   ParMesh mesh(MPI_COMM_WORLD, coarse, partition);
   Array<Refinement> refs;
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      const bool left = ElementCenter(mesh, e, 0) < 0.5;
      const int type = left || rotated ? Refinement::Y : Refinement::Z;
      refs.Append(Refinement(e, type));
   }
   const Array<Refinement> original(refs);
   std::set<int> conflicts;
   REQUIRE(mesh.AnisotropicConflict(refs, conflicts));
   REQUIRE(mesh.PromoteAnisotropicRefinements(refs));
   REQUIRE(refs.Size() == original.Size());
   int bits = 0;
   for (int i = 0; i < refs.Size(); i++)
   {
      CHECK(refs[i].index == original[i].index);
      CHECK((refs[i].GetType() & original[i].GetType()) ==
            original[i].GetType());
      const bool left = ElementCenter(mesh, refs[i].index, 0) < 0.5;
      const int normal = !left && rotated ? Refinement::Z : Refinement::X;
      CHECK((refs[i].GetType() & normal) == 0);
      for (int mask = refs[i].GetType(); mask; mask >>= 1) { bits += mask & 1; }
   }
   int global_bits;
   MPI_Allreduce(&bits, &global_bits, 1, MPI_INT, MPI_SUM, mesh.GetComm());
   CHECK(global_bits == 3); // Exactly one bit repairs two perpendicular strips.
   CHECK(mesh.GetGlobalNE() == 2);
   const Array<Refinement> accepted(refs);
   REQUIRE(mesh.PromoteAnisotropicRefinements(refs));
   for (int i = 0; i < refs.Size(); i++)
   { CHECK(refs[i].GetType() == accepted[i].GetType()); }
   conflicts.clear();
   REQUIRE_FALSE(mesh.AnisotropicConflict(refs, conflicts));
   mesh.GeneralRefinement(refs, 1, 0);
   CHECK(mesh.GetGlobalNE() == 6);
   CheckPromotionSpace(mesh);
}

TEST_CASE("Parallel anisotropic promotion marks additional deep slaves",
          "[Parallel][NCMesh][AnisoPromotion]")
{
   Mesh coarse = Mesh::MakeCartesian3D(2, 1, 1, Element::HEXAHEDRON);
   coarse.EnsureNCMesh();
   for (int round = 0; round < 3; round++)
   {
      Array<Refinement> strips;
      for (int e = 0; e < coarse.GetNE(); e++)
      {
         if (ElementCenter(coarse, e, 0) > 0.5)
         { strips.Append(Refinement(e, Refinement::Y)); }
      }
      coarse.GeneralRefinement(strips);
   }
   Array<int> partition(coarse.GetNE());
   for (int e = 0; e < coarse.GetNE(); e++)
   {
      partition[e] = ElementCenter(coarse, e, 0) < 0.5 ? 0 :
                     (1 + e % std::max(1, Mpi::WorldSize()-1)) %
                     Mpi::WorldSize();
   }
   ParMesh mesh(MPI_COMM_WORLD, coarse, partition.GetData());
   Array<Refinement> refs;
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      if (ElementCenter(mesh, e, 0) < 0.5)
      { refs.Append(Refinement(e, Refinement::Z)); }
   }
   REQUIRE(mesh.PromoteAnisotropicRefinements(refs));
   CHECK(refs.Size() == mesh.GetNE());
   for (const Refinement &ref : refs) { CHECK(ref.GetType() == Refinement::Z); }
   CHECK(mesh.GetGlobalNE() == 9);
   mesh.GeneralRefinement(refs, 1, 0);
   CHECK(mesh.GetGlobalNE() == 18);
   CheckPromotionSpace(mesh);
}

TEST_CASE("Parallel anisotropic promotion random closure",
          "[Parallel][NCMesh][AnisoPromotion]")
{
   Mesh coarse = Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON);
   coarse.EnsureNCMesh();
   ParMesh mesh(MPI_COMM_WORLD, coarse);
   std::mt19937 generator(137 + Mpi::WorldRank());
   std::uniform_int_distribution<int> types(1, 7);
   for (int round = 0; round < 30; round++)
   {
      Array<Refinement> refs;
      if (mesh.GetNE())
      {
         std::uniform_int_distribution<int> elements(0, mesh.GetNE()-1);
         const int elem = elements(generator);
         refs.Append(Refinement(elem, types(generator)));
         // Exercise normalization independently of the face repair choices.
         if (round % 5 == 0) { refs.Append(Refinement(elem, Refinement::X)); }
      }
      REQUIRE(mesh.PromoteAnisotropicRefinements(refs));
      std::set<int> conflicts;
      REQUIRE_FALSE(mesh.AnisotropicConflict(refs, conflicts));
      mesh.GeneralRefinement(refs, 1, 0);
   }
   CheckPromotionSpace(mesh);
}

TEST_CASE("Parallel anisotropic promotion across retained ghost faces",
          "[Parallel][NCMesh][AnisoPromotion]")
{
   if (Mpi::WorldSize() != 4) { return; }

   Mesh coarse = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON);
   coarse.EnsureNCMesh();
   ParMesh mesh(MPI_COMM_WORLD, coarse);
   std::mt19937 generator(5 + Mpi::WorldRank());
   std::uniform_int_distribution<int> types(Refinement::X, Refinement::XYZ);
   // Reproduce the seed-5 batch in which a retained ghost outside the
   // immediate ghost layer shares an edge affected by another ghost split.
   for (int round = 0; round < 7; round++)
   {
      Array<Refinement> refs;
      if (mesh.GetNE())
      {
         std::uniform_int_distribution<int> elements(0, mesh.GetNE()-1);
         const int elem = elements(generator);
         refs.Append(Refinement(elem, types(generator)));
      }
      REQUIRE(mesh.PromoteAnisotropicRefinements(refs));
      mesh.GeneralRefinement(refs, 1, 0);
   }
   CheckPromotionSpace(mesh);
}

TEST_CASE("Parallel anisotropic promotion unsupported scales is transactional",
          "[Parallel][NCMesh][AnisoPromotion]")
{
   Mesh coarse = Mesh::MakeCartesian3D(2, 1, 1, Element::HEXAHEDRON);
   coarse.EnsureNCMesh();
   ParMesh mesh(MPI_COMM_WORLD, coarse);
   Array<Refinement> refs;
   if (Mpi::WorldRank() == 0 && mesh.GetNE())
   { refs.Append(Refinement(0, Refinement::Y, real_t(1)/3)); }
   const Array<Refinement> original(refs);
   CHECK_FALSE(mesh.PromoteAnisotropicRefinements(refs));
   CHECK(mesh.GetGlobalNE() == 2);
   REQUIRE(refs.Size() == original.Size());
   for (int i = 0; i < refs.Size(); i++)
   {
      CHECK(refs[i].index == original[i].index);
      CHECK(refs[i].GetType() == original[i].GetType());
      CHECK(refs[i].s[1] == original[i].s[1]);
   }
}
}
#endif
