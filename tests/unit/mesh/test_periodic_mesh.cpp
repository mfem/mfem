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
#include <algorithm>

using namespace mfem;

template<typename T>
bool InArray(const T* begin, size_t sz, T i)
{
   const T *end = begin + sz;
   return std::find(begin, end, i) != end;
}

bool IndicesAreConnected(const Table &t, int i, int j)
{
   return InArray(t.GetRow(i), t.RowSize(i), j)
          && InArray(t.GetRow(j), t.RowSize(j), i);
}

TEST_CASE("Periodic mesh", "[Mesh]")
{
   int n = 3;
   SECTION("1D periodic mesh")
   {
      Mesh orig_mesh = Mesh::MakeCartesian1D(n);
      std::vector<Vector> translations = {Vector({(real_t) 1.0})};
      Mesh mesh = Mesh::MakePeriodic(
                     orig_mesh,
                     orig_mesh.CreatePeriodicVertexMapping(translations));
      REQUIRE(mesh.GetNV() == n);
      const Table &e2e = mesh.ElementToElementTable();
      REQUIRE(IndicesAreConnected(e2e, 0, 2));
      REQUIRE(IndicesAreConnected(e2e, 0, 1));
      REQUIRE(IndicesAreConnected(e2e, 1, 2));
   }
   SECTION("2D periodic mesh")
   {
      auto el = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL);
      bool sfc = false; // <-- Lexicographic instead of SFC ordering
      Mesh orig_mesh = Mesh::MakeCartesian2D(n, n, el, false, 1.0, 1.0, sfc);
      std::vector<Vector> translations = {Vector({1.0,0.0}), Vector({0.0,1.0})};
      Mesh mesh = Mesh::MakePeriodic(
                     orig_mesh,
                     orig_mesh.CreatePeriodicVertexMapping(translations));
      REQUIRE(mesh.GetNV() == pow(n-1,2) + 2*(n-1) + 1);
      if (el == Element::QUADRILATERAL)
      {
         const Table &e2e = mesh.ElementToElementTable();
         for (int i=0; i<n; ++i)
         {
            // Bottom row connected to top row
            REQUIRE(IndicesAreConnected(e2e, i, i + n*(n-1)));
            // Left column connected to right column
            REQUIRE(IndicesAreConnected(e2e, i*n, n-1 + i*n));
         }
      }
   }
   SECTION("3D periodic mesh")
   {
      auto el = GENERATE(Element::TETRAHEDRON, Element::HEXAHEDRON, Element::WEDGE);
      bool sfc = false; // <-- Lexicographic instead of SFC ordering
      Mesh orig_mesh = Mesh::MakeCartesian3D(n, n, n, el, 1.0, 1.0, 1.0, sfc);
      std::vector<Vector> translations =
      {
         Vector({1.0, 0.0, 0.0}),
         Vector({0.0, 1.0, 0.0}),
         Vector({0.0, 0.0, 1.0})
      };
      Mesh mesh = Mesh::MakePeriodic(
                     orig_mesh,
                     orig_mesh.CreatePeriodicVertexMapping(translations));
      REQUIRE(mesh.GetNV() == pow(n-1,3) + 3*pow(n-1,2) + 3*(n-1) + 1);
      if (el == Element::HEXAHEDRON)
      {
         const Table &e2e = mesh.ElementToElementTable();
         int n2 = n*n;
         for (int j=0; j<n; ++j)
         {
            for (int i=0; i<n; ++i)
            {
               // z=0 face connected to z=1 face
               REQUIRE(IndicesAreConnected(e2e, i + j*n, i + j*n + n2*(n-1)));
               // y=0 face connected to y=1 face
               REQUIRE(IndicesAreConnected(e2e, i + j*n2, i + j*n2 + n*(n-1)));
               // x=0 face connected to x=1 face
               REQUIRE(IndicesAreConnected(e2e, i*n + j*n2, i*n + j*n2 + n-1));
            }
         }
      }
   }
}

#ifdef MFEM_USE_EXCEPTIONS

namespace
{

// A Gmsh mesh of a row of n x 1 pairs of triangles over the unit square,
// periodic in x.
std::string GmshPeriodicStrip(int n)
{
   std::ostringstream os;
   os << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n" << 2*(n+1) << '\n';
   auto node = [n](int i, int j) { return 1 + i + j*(n+1); };
   for (int j = 0; j < 2; j++)
   {
      for (int i = 0; i <= n; i++)
      {
         os << node(i, j) << ' ' << i / (real_t) n << ' ' << j << " 0\n";
      }
   }
   // Lines on the bottom (1), right (2), top (3) and left (4) sides, and
   // triangles (5).
   os << "$EndNodes\n$Elements\n" << 4*n + 2 << '\n';
   int e = 1;
   for (int i = 0; i < n; i++)
   {
      os << e++ << " 1 2 1 1 " << node(i, 0) << ' ' << node(i+1, 0) << '\n';
      os << e++ << " 1 2 3 3 " << node(i+1, 1) << ' ' << node(i, 1) << '\n';
   }
   os << e++ << " 1 2 2 2 " << node(n, 0) << ' ' << node(n, 1) << '\n';
   os << e++ << " 1 2 4 4 " << node(0, 1) << ' ' << node(0, 0) << '\n';
   for (int i = 0; i < n; i++)
   {
      os << e++ << " 2 2 5 5 " << node(i, 0) << ' ' << node(i+1, 0) << ' '
         << node(i+1, 1) << '\n';
      os << e++ << " 2 2 5 5 " << node(i, 0) << ' ' << node(i+1, 1) << ' '
         << node(i, 1) << '\n';
   }
   // The right side is periodic with the left side.
   os << "$EndElements\n$Periodic\n1\n1 2 4\n2\n"
      << node(n, 0) << ' ' << node(0, 0) << '\n'
      << node(n, 1) << ' ' << node(0, 1) << "\n$EndPeriodic\n";
   return os.str();
}

} // namespace

TEST_CASE("Periodic mesh with merged edges", "[Mesh]")
{
   // MFEM identifies each edge by its two vertices. With two elements across a
   // period, the identification of the periodic boundaries joins the vertices
   // in the middle to two copies of vertices on the periodic boundaries, by
   // edges which would become one edge. With one element across, it
   // identifies vertices of an element.
   using Catch::Matchers::Contains;
   auto MakePeriodic = [](const Mesh &mesh, const Vector &translation)
   {
      return Mesh::MakePeriodic(
                mesh, mesh.CreatePeriodicVertexMapping({translation}));
   };
   SECTION("2D")
   {
      // With one row of elements, only edges on the boundary merge.
      auto el = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL);
      const Vector tx({1.0, 0.0});
      REQUIRE_THROWS_WITH(MakePeriodic(Mesh::MakeCartesian2D(2, 1, el), tx),
                          Contains("merges different edges"));
      REQUIRE_THROWS_WITH(MakePeriodic(Mesh::MakeCartesian2D(1, 2, el), tx),
                          Contains("identifies the vertices"));
      REQUIRE_NOTHROW(MakePeriodic(Mesh::MakeCartesian2D(3, 1, el), tx));
   }
   SECTION("3D")
   {
      auto el = GENERATE(Element::TETRAHEDRON, Element::HEXAHEDRON,
                         Element::WEDGE);
      const Vector tx({1.0, 0.0, 0.0});
      REQUIRE_THROWS_WITH(MakePeriodic(Mesh::MakeCartesian3D(2, 3, 3, el), tx),
                          Contains("merges different edges"));
      REQUIRE_NOTHROW(MakePeriodic(Mesh::MakeCartesian3D(3, 2, 2, el), tx));
   }
   SECTION("Edges between periodic vertices")
   {
      // Two tetrahedra, whose vertices 0, 1, 2 are identified with 4, 5, 6:
      // their faces 0-1-2 and 4-5-6 are joined, as the elements on the two
      // sides of a periodic boundary. With only 0 and 1 identified with 4 and
      // 5, the edges 0-1 and 4-5 would merge without such a face, although
      // all their vertices are on periodic boundaries.
      Mesh mesh(3, 8, 2);
      const real_t x[8][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
         {0, 0, 2}, {1, 0, 2}, {0, 1, 2}, {0, 0, 1.5}
      };
      for (int v = 0; v < 8; v++) { mesh.AddVertex(x[v]); }
      mesh.AddTet(0, 1, 2, 3);
      mesh.AddTet(4, 6, 5, 7);
      mesh.FinalizeTopology();
      REQUIRE_NOTHROW(Mesh::MakePeriodic(mesh, {0, 1, 2, 3, 0, 1, 2, 7}));
      REQUIRE_THROWS_WITH(Mesh::MakePeriodic(mesh, {0, 1, 2, 3, 0, 1, 6, 7}),
                          Contains("merges different edges"));
   }
   SECTION("Gmsh")
   {
      std::istringstream merged(GmshPeriodicStrip(2));
      REQUIRE_THROWS_WITH(Mesh(merged), Contains("merges different edges"));
      std::istringstream valid(GmshPeriodicStrip(3));
      REQUIRE_NOTHROW(Mesh(valid));
      for (const char *file :
           {"../../data/periodic-square.msh",
            "../../data/periodic-cube.msh",
            "../../data/periodic-annulus-sector.msh",
            "../../data/periodic-torus-sector.msh"
           })
      {
         CAPTURE(file);
         REQUIRE_NOTHROW(Mesh::LoadFromFile(file));
      }
   }
}

#endif // MFEM_USE_EXCEPTIONS
