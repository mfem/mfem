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

#ifdef MFEM_USE_METIS
TEST_CASE("Single mesh partition", "[Mesh]")
{
   Mesh mesh = Mesh::MakeCartesian2D(3, 2, Element::TRIANGLE);
   std::unique_ptr<int[]> partitioning(mesh.GeneratePartitioning(1));
   for (int i = 0; i < mesh.GetNE(); i++)
   {
      REQUIRE(partitioning[i] == 0);
   }
}
#endif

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

TEST_CASE("Volume of a square frustum", "[Mesh]")
{
   Mesh mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
   mesh.Transform([](const Vector &p, Vector &x)
   {
      x[0] = (1 + p[2])*p[0];
      x[1] = (1 + p[2])*p[1];
      x[2] = p[2];
   });

   // The cross-sectional area at height z is (1+z)^2.
   const auto expected = Approx(7.0/3.0);
   CHECK(mesh.GetElementVolume(0) == expected);

   mesh.UniformRefinement();
   real_t volume = 0.0;
   for (int i = 0; i < mesh.GetNE(); i++)
   {
      volume += mesh.GetElementVolume(i);
   }
   CHECK(volume == expected);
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

// Compares the vertices of a curved mesh read from a stream, and its elements
// with a negative Jacobian, with their evaluation element by element.
static void CheckVerticesAndOrientation(Mesh &orig_mesh)
{
   std::stringstream stream;
   orig_mesh.Print(stream);
   Mesh mesh(stream);
   GridFunction &nodes = *mesh.GetNodes();
   const int dim = mesh.Dimension();
   Array<int> vertices, vdofs, overlap(mesh.GetNV());

   for (int vd = 1; vd <= dim; vd++)
   {
      Vector nval, ref(mesh.GetNV());
      ref = 0.0;
      overlap = 0;
      for (int i = 0; i < mesh.GetNE(); i++)
      {
         const IntegrationRule &ir =
            *Geometries.GetVertices(mesh.GetElementBaseGeometry(i));
         mesh.GetElementVertices(i, vertices);
         for (int k = 0; k < vertices.Size(); k++)
         {
            ref(vertices[k]) += nodes.GetValue(i, ir.IntPoint(k), vd);
            overlap[vertices[k]]++;
         }
      }
      nodes.GetNodalValues(nval, vd);
      for (int v = 0; v < mesh.GetNV(); v++)
      {
         ref(v) /= overlap[v];
         REQUIRE(nval(v) == MFEM_Approx(ref(v)));
         REQUIRE(mesh.GetVertex(v)[vd-1] == MFEM_Approx(ref(v)));
      }
   }

   // Mirror the nodes of one element out of three
   for (int i = 0; i < mesh.GetNE(); i += 3)
   {
      nodes.FESpace()->GetElementVDofs(i, vdofs);
      for (int j = 0; j < vdofs.Size()/dim; j++) { nodes(vdofs[j]) *= -1; }
   }
   int inverted = 0;
   for (int i = 0; i < mesh.GetNE(); i++)
   {
      ElementTransformation &T = *mesh.GetElementTransformation(i);
      T.SetIntPoint(&Geometries.GetCenter(mesh.GetElementBaseGeometry(i)));
      if (T.Weight() < 0.0) { inverted++; }
   }
   REQUIRE(inverted > 0);
   REQUIRE(inverted < mesh.GetNE());
   REQUIRE(mesh.CheckElementOrientation(false) == inverted);
}

TEST_CASE("Vertices and orientation of curved meshes", "[Mesh]")
{
   SECTION("Discontinuous nodes")
   {
      auto type = GENERATE(Element::TRIANGLE, Element::QUADRILATERAL,
                           Element::TETRAHEDRON, Element::HEXAHEDRON,
                           Element::WEDGE, Element::PYRAMID);
      CAPTURE(type);
      Mesh mesh = (type == Element::TRIANGLE ||
                   type == Element::QUADRILATERAL) ?
                  Mesh::MakeCartesian2D(3, 3, type) :
                  Mesh::MakeCartesian3D(2, 2, 2, type);
      mesh.SetCurvature(2, true);
      GridFunction &nodes = *mesh.GetNodes();
      for (int i = 0; i < nodes.Size(); i++) { nodes(i) += 0.01*std::sin(i); }
      CheckVerticesAndOrientation(mesh);
   }
   SECTION("NURBS")
   {
      // The shape functions of a NURBS element depend on the element
      auto mesh_fname = GENERATE("../../data/square-disc-nurbs.mesh",
                                 "../../data/pipe-nurbs.mesh");
      CAPTURE(mesh_fname);
      Mesh mesh(mesh_fname, 1, 1);
      mesh.UniformRefinement();
      CheckVerticesAndOrientation(mesh);
   }
}
