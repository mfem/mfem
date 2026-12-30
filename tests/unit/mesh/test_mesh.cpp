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

TEST_CASE("AttrToMarker", "[Mesh][AttributeSets]")
{
   SECTION("Empty attribute array")
   {
      Array<int> attrs;
      Array<int> marker = AttributeSets::AttrToMarker(5, attrs);
      REQUIRE(marker == Array<int>({0, 0, 0, 0, 0}));
   }

   SECTION("Non-empty attribute array")
   {
      Array<int> attrs({1, 3, 3, 5});
      Array<int> marker = AttributeSets::AttrToMarker(5, attrs);
      REQUIRE(marker == Array<int>({1, 0, 1, 0, 1}));
   }
}

TEST_CASE("Element-wise construction", "[Mesh]")
{
   SECTION("Quadrilateral")
   {
      const int numVertices = 9;
      const int numElements = 4;

      Mesh mesh(2, numVertices, numElements);

      // Add each vertex by coordinates
      for (int j=0; j<3; ++j)
      {
         for (int i=0; i<3; ++i)
         {
            mesh.AddVertex(i, j);
         }
      }

      // Add each element by vertices
      const int geom = Geometry::SQUARE;

      Array<int> elvert(4);

      Element *el = mesh.NewElement(geom);
      elvert[0] = 0; elvert[1] = 1; elvert[2] = 4; elvert[3] = 3;
      el->SetVertices(elvert);
      REQUIRE(el->GetAttribute() == 1);
      mesh.AddElement(el);

      el = mesh.NewElement(geom);
      elvert[0] = 1; elvert[1] = 2; elvert[2] = 5; elvert[3] = 4;
      el->SetVertices(elvert);
      REQUIRE(el->GetAttribute() == 1);
      mesh.AddElement(el);

      el = mesh.NewElement(geom);
      elvert[0] = 3; elvert[1] = 4; elvert[2] = 7; elvert[3] = 6;
      el->SetVertices(elvert);
      REQUIRE(el->GetAttribute() == 1);
      mesh.AddElement(el);

      el = mesh.NewElement(geom);
      elvert[0] = 4; elvert[1] = 5; elvert[2] = 8; elvert[3] = 7;
      el->SetVertices(elvert);
      REQUIRE(el->GetAttribute() == 1);
      mesh.AddElement(el);

      mesh.FinalizeTopology();

      REQUIRE(numVertices == mesh.GetNV());
      REQUIRE(numElements == mesh.GetNE());
   }
}

TEST_CASE("Gecko integration in MFEM", "[Mesh]")
{
   Array<int> perm;

   SECTION("Permutation from Gecko is valid")
   {
      Array<bool> elem_covered;

      SECTION("Hex meshes")
      {
         Mesh mesh = Mesh::MakeCartesian3D(3, 4, 5, Element::HEXAHEDRON);
         mesh.GetGeckoElementOrdering(perm);
         REQUIRE(perm.Size() == mesh.GetNE());
         REQUIRE(perm.Min() == 0);
         REQUIRE(perm.Max() == mesh.GetNE() - 1);

         elem_covered.SetSize(perm.Size(), false);
         for (int i = 0; i < perm.Size(); ++i)
         {
            elem_covered[perm[i]] = true;
         }

         bool all_elems_covered = true;
         for (int i = 0; i < perm.Size(); ++i)
         {
            all_elems_covered &= elem_covered[i];
         }
         REQUIRE(all_elems_covered);
      }

      SECTION("Tet meshes")
      {
         Mesh mesh = Mesh::MakeCartesian3D(5, 4, 3, Element::TETRAHEDRON);
         mesh.GetGeckoElementOrdering(perm);
         REQUIRE(perm.Size() == mesh.GetNE());
         REQUIRE(perm.Min() == 0);
         REQUIRE(perm.Max() == mesh.GetNE() - 1);

         elem_covered.SetSize(perm.Size(), false);
         for (int i = 0; i < perm.Size(); ++i)
         {
            elem_covered[perm[i]] = true;
         }

         bool all_elems_covered = true;
         for (int i = 0; i < perm.Size(); ++i)
         {
            all_elems_covered &= elem_covered[i];
         }
         REQUIRE(all_elems_covered);
      }
   }

   SECTION("Reorder preserves physical vertex locations")
   {
      Mesh mesh = Mesh::MakeCartesian3D(3, 4, 5, Element::HEXAHEDRON);
      Mesh mesh_reordered = Mesh::MakeCartesian3D(3, 4, 5, Element::HEXAHEDRON);
      mesh_reordered.GetGeckoElementOrdering(perm);
      mesh_reordered.ReorderElements(perm);

      for (int old_elid = 0; old_elid < perm.Size(); ++old_elid)
      {
         int new_elid = perm[old_elid];
         Array<int> old_dofs, new_dofs;
         mesh.GetElementVertices(old_elid, old_dofs);
         mesh_reordered.GetElementVertices(new_elid, new_dofs);
         for (int dofi = 0; dofi < old_dofs.Size(); ++dofi)
         {
            for (int d = 0; d < 3; ++d)
            {
               REQUIRE(mesh.GetVertex(old_dofs[dofi])[d] == mesh_reordered.GetVertex(
                          new_dofs[dofi])[d]);
            }
         }
      }
   }
}

TEST_CASE("Hilbert reordering boundary element consistency", "[Mesh]")
{
   // After ReorderElements the boundary[] array must be sorted by the index of
   // the adjacent interior element (faces_info[be_to_face[i]].Elem1No).
   // This ensures spatial locality between volume and boundary elements.

   auto test = [](Mesh & mesh)
   {
      // Record the number of boundary elements before reordering
      const int nbe = mesh.GetNBE();
      REQUIRE(nbe > 0);

      Array<int> perm;
      mesh.GetHilbertElementOrdering(perm);
      mesh.ReorderElements(perm);

      REQUIRE(mesh.GetNBE() == nbe); // count must not change

      // Adjacent element indices must be non-decreasing across the boundary
      // element list.
      for (int i = 0; i < mesh.GetNBE() - 1; ++i)
      {
         int fi, fj, o;
         mesh.GetBdrElementFace(i,     &fi, &o);
         mesh.GetBdrElementFace(i + 1, &fj, &o);
         int eli, elj, dummy;
         mesh.GetFaceElements(fi, &eli, &dummy);
         mesh.GetFaceElements(fj, &elj, &dummy);
         REQUIRE(eli <= elj);
      }
   };

   SECTION("3D hex mesh boundary elements sorted after Hilbert reordering")
   {
      Mesh mesh = Mesh::MakeCartesian3D(3, 4, 5, Element::HEXAHEDRON);
      test(mesh);
   }

   SECTION("2D quad mesh boundary elements sorted after Hilbert reordering")
   {
      Mesh mesh = Mesh::MakeCartesian2D(4, 5, Element::QUADRILATERAL);
      test(mesh);
   }

   SECTION("3D tet mesh boundary elements sorted after Hilbert reordering")
   {
      Mesh mesh = Mesh::MakeCartesian3D(3, 4, 5, Element::TETRAHEDRON);
      test(mesh);
   }
}

TEST_CASE("MakeSimplicial", "[Mesh]")
{
   auto mesh_fname = GENERATE("../../data/star.mesh",
                              "../../data/star-surf.mesh",
                              "../../data/periodic-square.mesh",
                              "../../data/inline-tri.mesh",
                              "../../data/inline-quad.mesh",
                              "../../data/inline-hex.mesh",
                              "../../data/inline-tet.mesh",
                              "../../data/inline-wedge.mesh",
                              "../../data/periodic-cube.mesh",
                              "../../data/beam-wedge.mesh");
   CAPTURE(mesh_fname);

   Mesh orig_mesh(mesh_fname);
   Mesh simplex_mesh = Mesh::MakeSimplicial(orig_mesh);

   Geometry::Type orig_geom = orig_mesh.GetTypicalElementGeometry();
   const auto factor = [orig_geom]()
   {
      switch (orig_geom)
      {
         default: return 1; // No-op
         case Geometry::SQUARE: return 2;
         case Geometry::PRISM: return 3;
         case Geometry::CUBE: return 6;
      }
   }();

   int dim = orig_mesh.Dimension();
   Geometry::Type simplex_geom
      = (dim == 2) ? Geometry::TRIANGLE : Geometry::TETRAHEDRON;

   Array<Geometry::Type> geoms;
   simplex_mesh.GetGeometries(simplex_mesh.Dimension(), geoms);

   REQUIRE(geoms.Size() == 1);
   REQUIRE(geoms[0] == simplex_geom);
   // Note: assuming no hex is subdivided into 5 tets. This can happen depending
   // on the original mesh, but it doesn't happen for these test cases.
   REQUIRE(simplex_mesh.GetNE() == orig_mesh.GetNE()*factor);

   auto *nodal_fes = orig_mesh.GetNodalFESpace();
   bool dg = nodal_fes != nullptr && nodal_fes->IsDGSpace();
   auto curvature = GENERATE(1,2,3);
   CAPTURE(curvature);
   orig_mesh.SetCurvature(curvature, dg, -1, GENERATE(0,1));
   auto ho_simplex_mesh = Mesh::MakeSimplicial(orig_mesh);

   CHECK(orig_mesh.GetNV() == simplex_mesh.GetNV());
   CHECK(orig_mesh.GetNV() == ho_simplex_mesh.GetNV());

   // Vertex locations should be unchanged after higher order transformation.
   Vector vert;
   for (int i = 0; i < ho_simplex_mesh.SpaceDimension(); i++)
   {
      ho_simplex_mesh.GetNodes()->GetNodalValues(vert, i+1);
      for (int j = 0; j < ho_simplex_mesh.GetNV(); j++)
      {
         REQUIRE(simplex_mesh.GetVertex(j)[i] - vert(j) == MFEM_Approx(0.0));
      }
   }
}

TEST_CASE("MakeMixedSimplicial", "[Mesh]")
{
   auto mesh_fname = "../../data/fichera-mixed-p2.mesh";

   Mesh orig_mesh(mesh_fname, 1, 1);
   Mesh simplex_mesh = Mesh::MakeSimplicial(orig_mesh);

   int ntet = 0, ncube = 0, nprism = 0;
   for (int i = 0; i < orig_mesh.GetNE(); i++)
   {
      auto geom_type = orig_mesh.GetElementGeometry(i);
      switch (geom_type)
      {
         case Geometry::Type::TETRAHEDRON : ntet++; break;
         case Geometry::Type::CUBE : ncube++; break;
         case Geometry::Type::PRISM : nprism++; break;
         default: break; // to calm compilers
      }
   }

   int dim = orig_mesh.Dimension();
   Geometry::Type simplex_geom
      = (dim == 2) ? Geometry::TRIANGLE : Geometry::TETRAHEDRON;

   Array<Geometry::Type> geoms;
   simplex_mesh.GetGeometries(simplex_mesh.Dimension(), geoms);

   REQUIRE(geoms.Size() == 1);
   REQUIRE(geoms[0] == simplex_geom);
   // Note: assuming no hex is subdivided into 5 tets. This can happen depending
   // on the original mesh, but it doesn't happen for these test cases.
   REQUIRE(simplex_mesh.GetNE() == ntet + nprism * 3 + ncube * 6);

   CHECK(orig_mesh.GetNV() == simplex_mesh.GetNV());

   // Vertex locations should be unchanged after higher order transformation.
   Vector vert;
   constexpr real_t tol = 10*std::numeric_limits<real_t>::epsilon();
   for (int i = 0; i < simplex_mesh.SpaceDimension(); i++)
   {
      simplex_mesh.GetNodes()->GetNodalValues(vert, i+1);
      for (int j = 0; j < simplex_mesh.GetNV(); j++)
      {
         CHECK(std::abs(orig_mesh.GetVertex(j)[i] - vert(j)) < tol);
      }
   }
}

TEST_CASE("MakeSimplicial Surface Mesh", "[Mesh]")
{
   Mesh orig_mesh("../../data/star-surf.mesh");
   Mesh simplex_mesh = Mesh::MakeSimplicial(orig_mesh);
   for (int i = 0; i < orig_mesh.GetNV(); ++i)
   {
      for (int j = 0; j < 3; ++j)
      {
         REQUIRE(simplex_mesh.GetVertex(i)[j] == orig_mesh.GetVertex(i)[j]);
      }
   }
}

TEST_CASE("MakeNurbs", "[Mesh]")
{
   Array<real_t> intervals_array({1, 1, 1});
   Vector intervals(intervals_array.GetData(), intervals_array.Size());
   Array<int> continuity({-1, 1, 1, -1});
   {
      const KnotVector kv(2, intervals, continuity);
      REQUIRE(kv.GetNE() == 3);
      REQUIRE(kv.GetNCP() == 5);
      REQUIRE(kv.GetOrder() == 2);
      REQUIRE(kv.Size() == 8);
   }
   {
      const KnotVector kv(3, intervals, continuity);
      REQUIRE(kv.GetNE() == 3);
      REQUIRE(kv.GetNCP() == 8);
      REQUIRE(kv.GetOrder() == 3);
      REQUIRE(kv.Size() == 12);
   }
   const KnotVector kv(2, intervals, continuity);
   Array<real_t> grev_pts({0.0, 1.0/6.0, 0.5, 5.0/6.0, 1.0});

   Array<NURBSPatch *> patches;

   // Will build and test on multiple NURBS meshes. Cleans up and
   // resets the patches array, which is assumed to be initially
   // populated for the particular test case.
   const auto test_nurbs_extension = [&](Mesh& patch_topology)
   {
      NURBSExtension ne(&patch_topology, patches);
      Mesh mesh(ne);
      GridFunction *nodes = mesh.GetNodes();
      REQUIRE(nodes != NULL);
      FiniteElementSpace *fe = nodes->FESpace();
      REQUIRE(fe != NULL);
      SparseMatrix p(fe->GetNDofs(), fe->GetNDofs());
      SparseMatrix r(fe->GetNDofs(), fe->GetNDofs());
      for (int i = 0; i < fe->GetNDofs(); ++i)
      {
         p.Add(i, i, 1);
         r.Add(i, i, 1);
      }
      p.Finalize();
      r.Finalize();
      fe->SetProlongation(p);
      fe->SetRestriction(r);
      for (int i=0; i<patches.Size(); i++) { delete patches[i]; }
      patches.SetSize(0);
   };

   // Bi-variate 2D test:
   Array<real_t> pts_2d(3 * kv.GetNCP() * kv.GetNCP());
   int count = 0;
   for (int j = 0; j < kv.GetNCP(); ++j)
      for (int i = 0; i < kv.GetNCP(); ++i)
      {
         pts_2d[count + 0] = grev_pts[i];
         pts_2d[count + 1] = grev_pts[j];
         pts_2d[count + 2] = 1;
         count += 3;
      }
   patches.Append(new NURBSPatch(&kv, &kv, 3, pts_2d.GetData()));
   Mesh patch_topology_2d =
      Mesh::MakeCartesian2D(1, 1, Element::Type::QUADRILATERAL);
   test_nurbs_extension(patch_topology_2d);

   // Tri-variate 3D test:
   Array<real_t> pts_3d(4 * kv.GetNCP() * kv.GetNCP() * kv.GetNCP());
   count = 0;
   for (int k = 0; k < kv.GetNCP(); ++k)
      for (int j = 0; j < kv.GetNCP(); ++j)
         for (int i = 0; i < kv.GetNCP(); ++i)
         {
            pts_3d[count + 0] = grev_pts[i];
            pts_3d[count + 1] = grev_pts[j];
            pts_3d[count + 2] = grev_pts[k];
            pts_3d[count + 3] = 1;
            count += 4;
         }
   patches.Append(new NURBSPatch(&kv, &kv, &kv, 4, pts_3d.GetData()));
   Mesh patch_topology_3d =
      Mesh::MakeCartesian3D(1, 1, 1, Element::Type::HEXAHEDRON);
   test_nurbs_extension(patch_topology_3d);
}

TEST_CASE("NURBS 1D curve in 2D from patches", "[Mesh]")
{
   // Build a 1D patch topology embedded in 2D physical space with
   // three segments of varying orders (linear, quadratic and cubic)
   constexpr int dim       = 1;
   constexpr int space_dim = 2;
   Mesh patch_topology(dim, 0, 0, 0, space_dim);

   constexpr int nv_input = 6;
   for (int i = 0; i < nv_input; i++)
   {
      patch_topology.AddVertex((real_t)i, 0.0, 0.0);
   }

   patch_topology.AddSegment(0, 1, 1);
   patch_topology.AddSegment(2, 3, 2);
   patch_topology.AddSegment(4, 5, 3);

   // Three 1D NURBS patches with variable order, each with control points
   // given in (x, y, w) format so that the physical dimension is 2 while the
   // topological dimension is 1.

   auto set_knots = [](KnotVector &kv, std::initializer_list<real_t> knots)
   {
      MFEM_VERIFY(kv.Size() == static_cast<int>(knots.size()),
                  "KnotVector and knot list must have the same size.");
      int i = 0;
      for (const auto &k : knots)
      {
         kv[i++] = k;
      }
   };

   auto set_cp = [](std::initializer_list<std::array<real_t, 3>> pts)
   {
      Array<real_t> cp(3 * static_cast<int>(pts.size()));
      int i = 0;
      for (const auto &[x, y, w] : pts)
      {
         cp[i++] = x;
         cp[i++] = y;
         cp[i++] = w;
      }
      return cp;
   };

   // Patch 0: order 1, 4 control points
   KnotVector kv1(1, 4);
   set_knots(kv1, {0.0, 0.0, 0.4, 0.6, 1.0, 1.0});
   kv1.GetElements();
   Array<real_t> cp1 = set_cp(
   {
      {0.0, 0.0, 1.0},
      {0.4, 0.6, 1.0},
      {0.6, 0.4, 1.0},
      {1.0, 1.0, 1.0}});
   Array<const KnotVector *> kvs1({&kv1});

   // Patch 1: order 2, 3 control points
   KnotVector kv2(2, 3);
   set_knots(kv2, {0.0, 0.0, 0.0, 1.0, 1.0, 1.0});
   kv2.GetElements();
   Array<real_t> cp2 = set_cp(
   {
      {1.0, 0.0, 1.0},
      {1.0, 1.0, 1.2},
      {2.0, 1.0, 1.0}});
   Array<const KnotVector *> kvs2({&kv2});

   // Patch 2: order 3, 4 control points
   KnotVector kv3(3, 4);
   set_knots(kv3, {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0});
   kv3.GetElements();
   Array<real_t> cp3 = set_cp(
   {
      {2.0, 0.0, 1.0},
      {2.0, 0.9, 1.31},
      {2.1, 1.0, 1.32},
      {3.0, 1.0, 1.0}});
   Array<const KnotVector *> kvs3({&kv3});

   auto p1 = std::make_unique<NURBSPatch>(kvs1, 3, cp1.GetData());
   auto p2 = std::make_unique<NURBSPatch>(kvs2, 3, cp2.GetData());
   auto p3 = std::make_unique<NURBSPatch>(kvs3, 3, cp3.GetData());

   Array<const NURBSPatch *> patches(3);
   patches[0] = p1.get();
   patches[1] = p2.get();
   patches[2] = p3.get();

   NURBSExtension ne(&patch_topology, patches);
   Mesh mesh(ne);

   // Check that we created a 1D NURBS mesh embedded in 2D physical space and
   // that the associated finite element space uses the correct vector dimension.
   REQUIRE(mesh.Dimension() == dim);
   REQUIRE(mesh.SpaceDimension() == space_dim);
   REQUIRE(mesh.GetNE() == 5);
   REQUIRE(mesh.GetNV() == 8);

   GridFunction *nodes = mesh.GetNodes();
   REQUIRE(nodes != NULL);
   REQUIRE(nodes->FESpace() != NULL);
   REQUIRE(nodes->FESpace()->GetVDim() == space_dim);

   REQUIRE(mesh.NURBSext != NULL);
   REQUIRE(mesh.NURBSext->GetNP() == 3);

   // Additionally, exercise degree elevation and ensure basic invariants hold
   {
      const Array<int> &orders = mesh.NURBSext->GetOrders();
      const int max_order = orders.Max();
      mesh.DegreeElevate(max_order, max_order);

      REQUIRE(mesh.NURBSext != nullptr);
      REQUIRE(mesh.Dimension() == dim);
      REQUIRE(mesh.SpaceDimension() == space_dim);
      REQUIRE(mesh.NURBSext->Dimension() == dim);

      const Array<int> &new_orders = mesh.NURBSext->GetOrders();
      REQUIRE(new_orders.Size() == orders.Size());
      for (int i = 0; i < new_orders.Size(); ++i)
      {
         REQUIRE(new_orders[i] == max_order);
      }
   }
}

TEST_CASE("Mesh::Swap preserves named attribute sets", "[Mesh]")
{
   // Regression test for a bug where Mesh::Swap swapped attributes and
   // bdr_attributes but omitted the attr_sets maps, silently losing all named
   // element/boundary sets on any move or swap of an mfem::Mesh.

   Mesh a = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL);
   Mesh b = Mesh::MakeCartesian2D(3, 3, Element::QUADRILATERAL);

   Array<int> a_elem_attrs({1});
   Array<int> b_elem_attrs({1});
   Array<int> a_bdr_attrs({1, 2});
   Array<int> b_bdr_attrs({3, 4});

   a.attribute_sets.SetAttributeSet("elem_set_a", a_elem_attrs);
   a.bdr_attribute_sets.SetAttributeSet("bdr_set_a", a_bdr_attrs);
   b.attribute_sets.SetAttributeSet("elem_set_b", b_elem_attrs);
   b.bdr_attribute_sets.SetAttributeSet("bdr_set_b", b_bdr_attrs);

   a.Swap(b, true);

   // After swap, a should hold b's sets and b should hold a's sets.
   REQUIRE(a.attribute_sets.AttributeSetExists("elem_set_b"));
   REQUIRE(!a.attribute_sets.AttributeSetExists("elem_set_a"));
   REQUIRE(a.bdr_attribute_sets.AttributeSetExists("bdr_set_b"));
   REQUIRE(!a.bdr_attribute_sets.AttributeSetExists("bdr_set_a"));

   REQUIRE(b.attribute_sets.AttributeSetExists("elem_set_a"));
   REQUIRE(!b.attribute_sets.AttributeSetExists("elem_set_b"));
   REQUIRE(b.bdr_attribute_sets.AttributeSetExists("bdr_set_a"));
   REQUIRE(!b.bdr_attribute_sets.AttributeSetExists("bdr_set_b"));

   // Verify set contents survived the swap.
   Array<int> a_bdr_result = a.bdr_attribute_sets.GetAttributeSet("bdr_set_b");
   Array<int> b_bdr_result = b.bdr_attribute_sets.GetAttributeSet("bdr_set_a");
   REQUIRE(a_bdr_result == b_bdr_attrs);
   REQUIRE(b_bdr_result == a_bdr_attrs);
}

// A mesh that keeps the boundary elements that are not faces until they are
// removed.
struct UnfinalizedMesh : public Mesh
{
   UnfinalizedMesh(std::istream &input) { Loader(input); }

   void RemoveBdrElementsNotFaces()
   {
      int num_valid = 0;
      for (int i = 0; i < NumOfBdrElements; i++)
      {
         if (be_to_face[i] < 0) { FreeElement(boundary[i]); }
         else { boundary[num_valid++] = boundary[i]; }
      }
      NumOfBdrElements = num_valid;
      boundary.SetSize(num_valid);
      FinalizeTopology();
   }
};

TEST_CASE("Boundary elements that are not faces", "[Mesh]")
{
   const auto type = GENERATE(Element::TRIANGLE, Element::TETRAHEDRON,
                              Element::HEXAHEDRON);
   const int order = GENERATE(1, 2);
   CAPTURE(type, order);

   // The vertices of the 3D mesh are x+3*y+9*z.
   Mesh mesh = (type == Element::TRIANGLE) ? Mesh::MakeCartesian2D(2, 2, type)
               : Mesh::MakeCartesian3D(2, 2, 2, type);
   const int num_valid = mesh.GetNBE();
   const real_t x[3] = {3.0, 0.0, 0.0};
   const int unused = mesh.AddVertex(x); // removed by RemoveUnusedVertices
   mesh.SetCurvature(order);
   mesh.SetNode(unused, x); // SetCurvature sets only the nodes of the elements
   std::string error("(attribute 7, vertices ");
   if (type == Element::TRIANGLE)
   {
      mesh.AddBdrSegment(0, 8, 7);
      error += "0 8";
   }
   if (type == Element::TETRAHEDRON)
   {
      // Only (0,13) is an edge of the mesh. Finalize(true) must not rotate it.
      mesh.AddBdrTriangle(0, 8, 13, 7);
      error += "0 8 13";
   }
   if (type == Element::HEXAHEDRON)
   {
      // The three smallest vertices are those of the face (0,1,10,9).
      mesh.AddBdrQuad(0, 1, 26, 9, 7);
      mesh.AddBdrTriangle(0, 1, 9);
      error += "0 1 26 9";
   }
   error += ") is not a face of any element";
   std::stringstream stream;
   mesh.Print(stream);

   UnfinalizedMesh loaded(stream);
   REQUIRE(loaded.GetNBE() > num_valid);
   for (int i = 0; i < loaded.GetNBE(); i++)
   {
      const int face = (i < num_valid) ? mesh.GetBdrElementFaceIndex(i) : -1;
      REQUIRE(loaded.GetBdrElementFaceIndex(i) == face);
   }

#ifdef MFEM_USE_EXCEPTIONS
   const auto message = Catch::Matchers::Contains(error);
   REQUIRE_THROWS_WITH(loaded.Finalize(GENERATE(false, true)), message);
   if (mesh.Dimension() == 3)
   {
      REQUIRE_THROWS_WITH(loaded.FinalizeTopology(), message);
      REQUIRE_THROWS_WITH(mesh.RemoveUnusedVertices(), message);
   }
#endif
   if (mesh.Dimension() == 2) { loaded.FinalizeTopology(); }

   loaded.RemoveBdrElementsNotFaces();
   loaded.Finalize();
   REQUIRE(loaded.GetNBE() == num_valid);
   REQUIRE(loaded.CheckBdrElementOrientation(false) == 0);
}

TEST_CASE("Boundary triangle added after FinalizeTopology", "[Mesh]")
{
   Mesh mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::TETRAHEDRON);
   int face = 0;
   while (!mesh.FaceIsInterior(face)) { face++; }
   Array<int> v;
   mesh.GetFaceVertices(face, v);
   const int be = mesh.AddBdrTriangle(v);
   mesh.Finalize(true);
   REQUIRE(mesh.FaceIsInterior(mesh.GetBdrElementFaceIndex(be)));
}

TEST_CASE("Gmsh boundary elements that are not faces", "[Mesh]")
{
   // The triangle (1,2,5) comes before the only boundary element that is a
   // face.
   std::stringstream stream("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"
                            "$Nodes\n5\n"
                            "1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n5 1 1 1\n"
                            "$EndNodes\n"
                            "$Elements\n3\n"
                            "1 2 2 7 7 1 2 5\n"
                            "2 2 2 8 8 1 3 2\n"
                            "3 4 2 1 1 1 2 3 4\n"
                            "$EndElements\n");
   UnfinalizedMesh mesh(stream);
   REQUIRE(mesh.GetNBE() == 2);
   REQUIRE(mesh.GetBdrElementFaceIndex(0) == -1);
   REQUIRE(mesh.GetBdrElementFaceIndex(1) >= 0);

   mesh.RemoveBdrElementsNotFaces();
   mesh.Finalize();
   REQUIRE(mesh.GetNBE() == 1);
   REQUIRE(mesh.GetBdrAttribute(0) == 8);
}

#ifdef MFEM_USE_EXCEPTIONS

TEST_CASE("Nonconforming boundary elements that are not faces", "[NCMesh]")
{
   const int dim = GENERATE(2, 3);
   const bool nurbs = GENERATE(false, true);
   CAPTURE(dim, nurbs);
   std::stringstream valid;
   if (nurbs)
   {
      valid << std::ifstream(dim == 2 ? "../../data/nc3-nurbs.mesh"
                             : "../../data/nc-nurbs3d.mesh").rdbuf();
   }
   else
   {
      Mesh mesh = (dim == 2)
                  ? Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL)
                  : Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON);
      mesh.EnsureNCMesh();
      mesh.Print(valid);
   }

   // Replace the last vertex of the first boundary element.
   std::string file = valid.str();
   const size_t begin = file.find('\n', file.find("boundary\n") + 9) + 1;
   const size_t end = file.find('\n', begin);
   const std::string attribute =
      file.substr(begin, file.find(' ', begin) - begin);
   const size_t vertex = file.rfind(' ', end) + 1;
   file.replace(vertex, end - vertex, "999");
   std::stringstream stream(file);
   REQUIRE_THROWS_WITH(Mesh(stream),
                       Catch::Matchers::Contains("(attribute " + attribute) &&
                       Catch::Matchers::Contains(dim == 2 ? "vertices 0 999)"
                                                 : " 999)"));
}

#endif // MFEM_USE_EXCEPTIONS

// A mesh of 2x2x2 hexahedra with a crack at z = 0.5, where only the vertex at
// the center is duplicated. The faces on the two sides of the crack share three
// vertices. The vertices of the mesh without the crack are x+3*y+9*z.
static Mesh MakeCrackedMesh()
{
   Mesh orig = Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON);
   const int center = 13, duplicate = orig.GetNV();
   Mesh mesh(3, orig.GetNV() + 1, orig.GetNE(), orig.GetNBE() + 8);
   for (int i = 0; i < orig.GetNV(); i++) { mesh.AddVertex(orig.GetVertex(i)); }
   mesh.AddVertex(orig.GetVertex(center));
   Array<int> v;
   for (int i = 0; i < orig.GetNE(); i++)
   {
      Vector x(3);
      orig.GetElementCenter(i, x);
      orig.GetElementVertices(i, v);
      if (x(2) > 0.5) { v[v.Find(center)] = duplicate; }
      mesh.AddHex(v);
   }
   for (int i = 0; i < orig.GetNBE(); i++)
   {
      orig.GetBdrElementVertices(i, v);
      mesh.AddBdrQuad(v);
   }
   for (int c : {center, duplicate})
   {
      mesh.AddBdrQuad(9, 10, c, 12);
      mesh.AddBdrQuad(10, 11, 14, c);
      mesh.AddBdrQuad(c, 14, 17, 16);
      mesh.AddBdrQuad(12, c, 16, 15);
   }
   mesh.FinalizeHexMesh(1, 0, true);
   return mesh;
}

TEST_CASE("Quadrilateral faces that share three vertices", "[Mesh][NCMesh]")
{
   Mesh mesh = MakeCrackedMesh();

   auto check_boundary = [&mesh]()
   {
      Array<int> bdr_faces, bdr_element_faces;
      for (int i = 0; i < mesh.GetNumFaces(); i++)
      {
         if (mesh.GetFaceInformation(i).IsBoundary()) { bdr_faces.Append(i); }
      }
      for (int i = 0; i < mesh.GetNBE(); i++)
      {
         bdr_element_faces.Append(mesh.GetBdrElementFaceIndex(i));
      }
      bdr_element_faces.Sort();
      REQUIRE(bdr_element_faces == bdr_faces);
   };

   for (int n = 2; n <= 4; n *= 2)
   {
      CAPTURE(n);
      REQUIRE(mesh.GetNumFaces() == 3*n*n*(n + 1) + n*n);
      check_boundary();
      mesh.UniformRefinement();
   }

   // Refine an element away from the crack.
   mesh.GeneralRefinement(Array<int>({0}), 1);
   REQUIRE(mesh.Nonconforming());
   check_boundary();

   const int num_bdr_elements = mesh.GetNBE();
   std::stringstream stream;
   mesh.Print(stream);
   mesh = Mesh(stream);
   REQUIRE(mesh.GetNBE() == num_bdr_elements);
   check_boundary();
}

TEST_CASE("Interior faces that share three vertices", "[NCMesh]")
{
   // Two pairs of hexahedra on top of each other. The face (0,1,2,3) is in the
   // first pair and the face (0,1,2,7) in the second pair. The vertex 7 is also
   // in the first hexahedron.
   Mesh mesh(3, 20, 4);
   const real_t x[4] = {0.0, 1.0, 1.0, 0.0}, y[4] = {0.0, 0.0, 1.0, 1.0};
   for (const real_t z : {0.0, -1.0, 1.0, -2.0, 1.0})
   {
      for (int i = 0; i < 4; i++) { mesh.AddVertex(x[i], y[i], z); }
   }
   mesh.AddHex(4, 5, 6, 7, 0, 1, 2, 3);
   mesh.AddHex(0, 1, 2, 3, 8, 9, 10, 11);
   mesh.AddHex(12, 13, 14, 15, 0, 1, 2, 7);
   mesh.AddHex(0, 1, 2, 7, 16, 17, 18, 19);
   mesh.FinalizeHexMesh(1);
   REQUIRE(mesh.GetNumFaces() == 22);
   mesh.EnsureNCMesh();
   REQUIRE(mesh.GetNumFaces() == 22);

   // Change a copy, whose faces must not depend on the elements of the
   // original.
   Mesh copy(mesh);
   auto derefine = [&copy]()
   {
      Vector error(copy.GetNE());
      error = 0.0;
      REQUIRE(copy.DerefineByError(error, 1.0));
      REQUIRE(copy.GetNumFaces() == 22);
   };

   // Leave the face (0,1,2,7) with only its second element.
   copy.GeneralRefinement(Array<int>({2}), 1);
   REQUIRE(copy.GetNumFaces() == 53);
   REQUIRE(copy.ncmesh->GetFaceList().conforming.Size() == 13);
   REQUIRE(copy.ncmesh->GetFaceList().masters.Size() == 1);
   derefine();

   copy.UniformRefinement();
   REQUIRE(copy.GetNumFaces() == 136);
   derefine();
}

#ifdef MFEM_USE_MPI

TEST_CASE("Shared faces that share three vertices", "[Parallel][NCMesh]")
{
   Mesh mesh = MakeCrackedMesh();
   mesh.UniformRefinement();

   const bool nonconforming = GENERATE(false, true);
   CAPTURE(nonconforming);
   if (nonconforming) { mesh.EnsureNCMesh(); }

   // Elements on opposite sides of the crack are on different ranks.
   Array<int> partitioning(mesh.GetNE());
   for (int i = 0; i < mesh.GetNE(); i++)
   {
      Vector x(3);
      mesh.GetElementCenter(i, x);
      partitioning[i] = ((x(0) > 0.5) + 2*(x(1) > 0.5) + (x(2) > 0.5))
                        % Mpi::WorldSize();
   }
   ParMesh pmesh(MPI_COMM_WORLD, mesh, partitioning);

   // The DOFs are on a grid of 9x9x9 points, twice for those inside the crack.
   H1_FECollection fec(2, 3);
   ParFiniteElementSpace fespace(&pmesh, &fec);
   REQUIRE(fespace.GlobalTrueVSize() == 9*9*9 + 7*7);
}

TEST_CASE("Interior boundary element between two ranks", "[Parallel][NCMesh]")
{
   // The face between the only two elements that are not at the boundary.
   Mesh mesh = Mesh::MakeCartesian3D(4, 3, 3, Element::HEXAHEDRON);
   const int num_bdr_elements = mesh.GetNBE();
   Array<int> elem;
   for (int i = 0; i < mesh.GetNumFaces(); i++)
   {
      Vector x(3);
      mesh.GetFaceTransformation(i)->Transform(
         Geometries.GetCenter(Geometry::SQUARE), x);
      x -= 0.5;
      if (x.Norml2() > 1e-6) { continue; }
      mesh.AddBdrElement(mesh.GetFace(i)->Duplicate(&mesh));
      elem.SetSize(2);
      mesh.GetFaceElements(i, &elem[0], &elem[1]);
   }
   REQUIRE(elem.Size() == 2);
   mesh.FinalizeTopology();
   mesh.EnsureNCMesh();

   // The rank that owns the face has the first or the second of its elements.
   const int first = GENERATE(0, 1);
   CAPTURE(first);
   Array<int> partitioning(mesh.GetNE());
   partitioning = 0;
   partitioning[elem[first]] = Mpi::WorldSize() - 1;
   ParMesh pmesh(MPI_COMM_WORLD, mesh, partitioning);
   REQUIRE(pmesh.ReduceInt(pmesh.GetNBE()) == num_bdr_elements + 1);
}

#endif // MFEM_USE_MPI
