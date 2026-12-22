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
using namespace mfem;

#include "unit_tests.hpp"
#include <array>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <sstream>

TEST_CASE("NURBS knot insertion and removal", "[NURBS]")
{
   auto mesh_fname = "../../data/pipe-nurbs.mesh";
   Mesh mesh1(mesh_fname, 1, 1);
   Mesh mesh2(mesh_fname, 1, 1);

   Vector k0(1);
   Vector k1(1);
   Vector k2(1);

   k0[0] = 0.5;
   k1[0] = 0.5;
   k2[0] = 0.5;

   Array<Vector*> knots(3);
   knots[0] = &k0;
   knots[1] = &k1;
   knots[2] = &k2;

   mesh1.KnotInsert(knots);

   REQUIRE(mesh1.GetNodes()->Size() > mesh2.GetNodes()->Size());

   mesh1.KnotRemove(knots);

   // At this point, mesh1 and mesh2 should coincide. Verify this by comparing
   // their Nodes GridFunctions.
   REQUIRE(mesh1.GetNodes()->Size() == mesh2.GetNodes()->Size());

   Vector d(*mesh1.GetNodes());
   d -= *mesh2.GetNodes();
   const real_t error = d.Norml2();
   REQUIRE(error == MFEM_Approx(0.0));
}

TEST_CASE("NURBS refinement and coarsening by spacing formulas", "[NURBS]")
{
   auto mesh_fname = GENERATE("../../data/beam-quad-nurbs-sf.mesh",
                              "../../data/square-nurbs-pw.mesh");

   Mesh mesh1(mesh_fname, 1, 1);
   Mesh mesh2(mesh_fname, 1, 1);

   const bool beam = mesh1.GetNE() > 1;

   Array<int> rf(2);
   // [24, 12] works for beam mesh
   rf[0] = 24;
   rf[1] = beam ? 12 : 24;

   mesh1.NURBSUniformRefinement(rf);

   rf[0] = 12;
   rf[1] = beam ? 6 : 12;

   mesh2.NURBSUniformRefinement(rf);

   REQUIRE(mesh1.GetNodes()->Size() > mesh2.GetNodes()->Size());

   mesh1.NURBSCoarsening(2);

   // At this point, mesh1 and mesh2 should coincide. Verify this by comparing
   // their Nodes GridFunctions.
   REQUIRE(mesh1.GetNodes()->Size() == mesh2.GetNodes()->Size());

   Vector d(*mesh1.GetNodes());
   d -= *mesh2.GetNodes();
   const real_t error = d.Norml2();
   REQUIRE(error == MFEM_Approx(0.0));
}

TEST_CASE("NURBS mesh reconstruction", "[NURBS]")
{
   auto mesh_fname =
      GENERATE("../../data/segment-nurbs.mesh",
               "../../data/square-nurbs.mesh",
               "../../data/beam-quad-nurbs.mesh",
               "../../data/pipe-nurbs.mesh",
               "../../miniapps/nurbs/meshes/two-squares-nurbs.mesh",
               "../../miniapps/nurbs/meshes/two-squares-nurbs-rot.mesh",
               "../../miniapps/nurbs/meshes/two-squares-nurbs-autoedge.mesh",
               "../../miniapps/nurbs/meshes/plus-nurbs.mesh",
               "../../miniapps/nurbs/meshes/plus-nurbs-permuted.mesh",
               "../../miniapps/nurbs/meshes/ijk-hex-nurbs.mesh");

   Mesh mesh1(mesh_fname, 1, 1);

   // Reconstruct mesh using patches + topology
   Array<NURBSPatch*> patches;
   mesh1.GetNURBSPatches(patches);
   const Mesh patchtopo = mesh1.NURBSext->GetPatchTopology();

   NURBSExtension ne(&patchtopo, patches);
   Mesh mesh2(ne);

   // Meshes should be identical
   REQUIRE(mesh1.GetNodes()->Size() > 0);
   REQUIRE(mesh1.GetNodes()->Size() == mesh2.GetNodes()->Size());

   Vector diff(*mesh1.GetNodes());
   diff -= *mesh2.GetNodes();
   const real_t error = diff.Norml2();
   REQUIRE(error == MFEM_Approx(0.0));

   // Compare weights (these are stored separately from nodes)
   REQUIRE(mesh1.NURBSext->GetWeights().Size() > 0);
   REQUIRE(mesh1.NURBSext->GetWeights().Size() ==
           mesh2.NURBSext->GetWeights().Size());

   Vector wdiff = mesh1.NURBSext->GetWeights();
   wdiff -= mesh2.NURBSext->GetWeights();
   const real_t werror = wdiff.Norml2();
   REQUIRE(werror == MFEM_Approx(0.0));

   // Cleanup
   for (auto *p : patches) { delete p; }
}

#ifdef MFEM_USE_HDF5
TEST_CASE("Native NURBS HDF5 round trip", "[NURBS][HDF5]")
{
   struct TestCase
   {
      const char *input;
      const char *output;
      const char *format;
      bool nc_patch;
   };

   const TestCase test = GENERATE(
                            (TestCase{"../../data/pipe-nurbs.mesh", "nurbs-v10-test.h5",
                                      "MFEM NURBS mesh v1.0", false}),
                            (TestCase{"../../miniapps/nurbs/meshes/two-squares-nurbs.mesh",
                                      "nurbs-patches-v10-test.h5", "MFEM NURBS mesh v1.0", false}),
                            (TestCase{"../../data/beam-quad-nurbs-sf.mesh", "nurbs-v11-test.h5",
                                      "MFEM NURBS mesh v1.1", false}),
                            (TestCase{"../../data/nc-nurbs3d.mesh", "nurbs-nc-v10-test.h5",
                                      "MFEM NURBS NC-patch mesh v1.0", true}));

   Mesh original(test.input, 1, 1);
   REQUIRE(original.NURBSext != nullptr);
   REQUIRE(original.NURBSext->NonconformingPatches() == test.nc_patch);

   original.SaveNURBSHDF5(test.output);
   Mesh restored(test.output, 1, 1);
   Mesh restored2 = Mesh::LoadFromFile(test.output, 1, 1);

   REQUIRE(restored.NURBSext != nullptr);
   REQUIRE(restored2.NURBSext != nullptr);
   REQUIRE(restored.NURBSext->NonconformingPatches() == test.nc_patch);
   REQUIRE(restored.Dimension() == original.Dimension());
   REQUIRE(restored.SpaceDimension() == original.SpaceDimension());
   REQUIRE(restored.GetNE() == original.GetNE());
   REQUIRE(restored.GetNBE() == original.GetNBE());
   REQUIRE(restored.NURBSext->GetNP() == original.NURBSext->GetNP());
   REQUIRE(restored.NURBSext->GetNKV() == original.NURBSext->GetNKV());
   REQUIRE(restored2.GetNE() == original.GetNE());

   Vector weight_difference = restored.NURBSext->GetWeights();
   weight_difference -= original.NURBSext->GetWeights();
   REQUIRE(weight_difference.Normlinf() == MFEM_Approx(0.0));

   Vector node_difference = *restored.GetNodes();
   node_difference -= *original.GetNodes();
   REQUIRE(node_difference.Normlinf() == MFEM_Approx(0.0));

   std::ostringstream original_text, restored_text;
   const int precision = std::numeric_limits<real_t>::max_digits10;
   original_text << std::setprecision(precision);
   restored_text << std::setprecision(precision);
   original.Print(original_text);
   restored.Print(restored_text);
   REQUIRE(original_text.str().find(std::string(test.format) + "\n") == 0);
   REQUIRE(restored_text.str() == original_text.str());

   REQUIRE(std::remove(test.output) == 0);
}
#endif

TEST_CASE("NURBSPatch skips comments while loading", "[NURBS]")
{
   SECTION("Homogeneous control points")
   {
      std::stringstream input(R"(
# before knotvectors
knotvectors
1
# before first knotvector
1 2 0 0 1 1

# before dimension
dimension
2

# before controlpoints
controlpoints
# before first control point
0.0 0.0 1.0
# before second control point
1.0 0.0 1.0
)");

      NURBSPatch patch(input);
      REQUIRE(patch.GetNKV() == 1);
      REQUIRE(patch.GetNC() == 3);
      REQUIRE(patch.GetKV(0)->GetOrder() == 1);
      REQUIRE(patch.GetKV(0)->GetNCP() == 2);
      REQUIRE(patch(0, 0) == MFEM_Approx(0.0));
      REQUIRE(patch(0, 1) == MFEM_Approx(0.0));
      REQUIRE(patch(0, 2) == MFEM_Approx(1.0));
      REQUIRE(patch(1, 0) == MFEM_Approx(1.0));
      REQUIRE(patch(1, 1) == MFEM_Approx(0.0));
      REQUIRE(patch(1, 2) == MFEM_Approx(1.0));
   }

   SECTION("Cartesian control points")
   {
      std::stringstream input(R"(
# before knotvectors
knotvectors
1
# before first knotvector
1 2 0 0 1 1

# before dimension
dimension
2

# before controlpoints
controlpoints_cartesian
# before first control point
0.0 0.0 1.0
# before second control point
2.0 4.0 0.5
)");

      NURBSPatch patch(input);
      REQUIRE(patch.GetNKV() == 1);
      REQUIRE(patch.GetNC() == 3);
      REQUIRE(patch.GetKV(0)->GetOrder() == 1);
      REQUIRE(patch.GetKV(0)->GetNCP() == 2);
      REQUIRE(patch(0, 0) == MFEM_Approx(0.0));
      REQUIRE(patch(0, 1) == MFEM_Approx(0.0));
      REQUIRE(patch(0, 2) == MFEM_Approx(1.0));
      REQUIRE(patch(1, 0) == MFEM_Approx(1.0));
      REQUIRE(patch(1, 1) == MFEM_Approx(2.0));
      REQUIRE(patch(1, 2) == MFEM_Approx(0.5));
   }
}

TEST_CASE("Location conversion check", "[NURBS]")
{

   KnotVector kv(3, Vector({0.0,
                            0.2,0.2,0.2,
                            0.5,0.5,0.5,
                            0.8,0.8,0.8,
                            1.0}));

   mfem::out<<"knotvector : ";
   kv.Print(mfem::out);

   constexpr int samples = 31;
   for (int i = 0; i < samples; i++)
   {
      const real_t u = i/real_t(samples-1);
      const int ks = kv.GetSpan (u);
      REQUIRE( ((kv[ks] <= u) && (u <= kv[ks+1])) );
      const real_t xi = kv.GetRefPoint(u, ks);
      REQUIRE( ((0.0 <= xi) && (xi <= 1.0)) );
      const real_t un = kv.GetKnotLocation(xi,ks);
      REQUIRE((un - u) == MFEM_Approx(0.0));

      mfem::out<<i<<" : "<<ks<<" ";
      mfem::out<<kv[ks] <<" "<<u<<" "<<kv[ks+1]<<" : ";
      mfem::out<<u<<" "<<un<<" = "<<un -u<<std::endl;
   }

   for (int i = 0; i < kv.Size(); i++)
   {
      const real_t u = kv[i];
      const int ks = kv.GetSpan (u);
      REQUIRE( ((kv[ks] <= u) && (u <= kv[ks+1])) );
      const real_t xi = kv.GetRefPoint(u, ks);
      REQUIRE( ((0.0 <= xi) && (xi <= 1.0)) );
      const real_t un = kv.GetKnotLocation(xi,ks);
      REQUIRE((un - u) == MFEM_Approx(0.0));

      mfem::out<<i<<" : "<<ks<<" ";
      mfem::out<<kv[ks] <<" "<<u<<" "<<kv[ks+1]<<" : ";
      mfem::out<<u<<" "<<un<<" = "<<un -u<<std::endl;
   }

   KnotVector kv2(1, Vector({0.0, 1.0/3.0, 2.0/3.0, 1.0}));
   mfem::out<<"knotvector2 : ";
   kv2.Print(mfem::out);

   for (int i = 0; i < samples; i++)
   {
      const real_t u = i/real_t(samples-1);
      const int ks = kv2.GetSpan (u);
      REQUIRE( ((kv2[ks] <= u) && (u <= kv2[ks+1])) );
      const real_t xi = kv2.GetRefPoint(u, ks);
      REQUIRE( ((0.0 <= xi) && (xi <= 1.0)) );
      const real_t un = kv2.GetKnotLocation(xi,ks);
      REQUIRE((un - u) == MFEM_Approx(0.0));

      mfem::out<<i<<" : "<<ks<<" ";
      mfem::out<<kv2[ks] <<" "<<u<<" "<<kv2[ks+1]<<" : ";
      mfem::out<<u<<" "<<un<<" = "<<un -u<<std::endl;
   }

   for (int i = 0; i < kv2.Size(); i++)
   {
      const real_t u = kv2[i];
      const int ks = kv2.GetSpan (u);
      REQUIRE( ((kv2[ks] <= u) && (u <= kv2[ks+1])) );
      const real_t xi = kv2.GetRefPoint(u, ks);
      REQUIRE( ((0.0 <= xi) && (xi <= 1.0)) );
      const real_t un = kv2.GetKnotLocation(xi,ks);
      REQUIRE((un - u) == MFEM_Approx(0.0));

      mfem::out<<i<<" : "<<ks<<" ";
      mfem::out<<kv2[ks] <<" "<<u<<" "<<kv2[ks+1]<<" : ";
      mfem::out<<u<<" "<<un<<" = "<<un -u<<std::endl;
   }

}

TEST_CASE("Greville, Botella and Demko points", "[NURBS]")
{

   Vector xi;
   for ( int p = 1; p <= 9; p++)
   {
      mfem::out<<"Order : "<<p<<std::endl;
      KnotVector kvp(p, Vector({0., 1.}));
      mfem::out<<"Knotvector : "; kvp.Print(mfem::out);

      kvp.GetGreville(xi);
      mfem::out<<"Greville points : "; xi.Print(mfem::out,999);

      kvp.GetBotella(xi);
      mfem::out<<"Botella  points : "; xi.Print(mfem::out,999);

      kvp.GetDemko(xi);
      mfem::out<<"Demko    points : "; xi.Print(mfem::out,999);
   }

   KnotVector kv(3, Vector({0.0, 0.3, 0.3, 0.3, 0.6, 1.0}));

   mfem::out<<"Knotvector : "; kv.Print(mfem::out);

   // Greville
   Vector greville(kv.GetNCP());
   for (int i = 0; i < kv.GetNCP(); i++)
   {
      greville[i] = kv.GetGreville(i);
   }
   mfem::out<<"Greville points : "; greville.Print(mfem::out, 32);

   Vector gref({0.0,0.1,0.2,0.3,0.4,19./30,26./30, 1.0});
   for (int i = 0; i < kv.GetNCP(); i++)
   {
      REQUIRE((greville[i] - gref[i]) == MFEM_Approx(0.0));
   }

   // Botella
   Vector botella(kv.GetNCP());
   for (int i = 0; i < kv.GetNCP(); i++)
   {
      botella[i] = kv.GetBotella(i);
   }
   mfem::out<<"Botella  points : "; botella.Print(mfem::out, 32);

   Vector bref({0.0,0.1,0.2,0.3,
                0.444007481526490333,
                0.626666666666666594,
                0.828131261741523739, 1.0});
   for (int i = 0; i < kv.GetNCP(); i++)
   {
      REQUIRE((botella[i] - bref[i]) == MFEM_Approx(0.0));
   }

   // Demko
   Vector demko(kv.GetNCP());
   for (int i = 0; i < kv.GetNCP(); i++)
   {
      demko[i] = kv.GetDemko(i);
   }
   mfem::out<<"Demko    points : "; demko.Print(mfem::out, 32);

   Vector dref({0.0,0.075,0.225,0.3,
                0.406122105546614987,
                0.621569465634039919,
                0.87385648854468001,1.0});
   for (int i = 0; i < kv.GetNCP(); i++)
   {
      REQUIRE((demko[i] - dref[i]) == MFEM_Approx(0.0,1e-9,1e-9));
   }

   // Chebyshev spline
   Vector a(kv.GetNCP());
   Vector x(kv.GetNCP());
   for ( int i = 0; i <x.Size(); i++)
   {
      x[i] = std::pow(-1.0, i);
   }
   kv.GetInterpolant(x, demko, a);
   mfem::out<<"Chebyshev spline coeff : "; a.Print(mfem::out, 32);

   Vector aref({1.0, -5.0, 5.0, -1.0,
                3.24079982256718635,
                -5.51623733136825933,
                3.75648721902370486, -1.0});
   for (int i = 0; i < kv.GetNCP(); i++)
   {
      REQUIRE((a[i] - aref[i]) == MFEM_Approx(0.0));
   }

   mfem::out<<"Chebyshev spline \n";
   kv.PrintFunction(mfem::out, a, 21);
}

TEST_CASE("NURBS knotvector orientation", "[NURBS]")
{
   // This will fail to load without CorrectPatchTopoOrientations
   auto mesh_fname = "../../miniapps/nurbs/meshes/3patch-nurbs-flipedge.mesh";
   Mesh mesh(mesh_fname, 1, 1);
   REQUIRE(mesh.NURBSext->CheckPatches());
}

TEST_CASE("NURBS NC-patch mesh loading", "[NURBS]")
{
   auto mesh_fname = GENERATE("../../data/nc3-nurbs.mesh",
                              "../../data/nc-nurbs3d.mesh");

   Mesh mesh(mesh_fname, 1, 1);
   const int dim = mesh.Dimension();
   const int ne = dim == 2 ? 6 : 24;
   REQUIRE(mesh.GetNE() == ne);

   mesh.NURBSUniformRefinement();
   REQUIRE(mesh.GetNE() == ne * std::pow(2, dim));
}

TEST_CASE("NURBS 1D variable-order mesh load", "[NURBS]")
{
   auto mesh_fname = GENERATE("../../data/nurbs-segments2d.mesh",
                              "../../data/nurbs-segments3d.mesh",
                              "../../data/nurbs-segments2d-patches.mesh",
                              "../../data/nurbs-segments3d-patches.mesh",
                              "../../data/nurbs-segments2d-patches-multispan.mesh");

   // Set up hard-coded expected values based on the input meshes.
   // This should be easy to update as needed.
   struct ExpectedSizes
   {
      int phys_dim, ne, nv, nkv;
      Array<int> orders, ncp;
   };

   const auto expected = [&]() -> ExpectedSizes
   {
      ExpectedSizes e;

      const bool is_2d = (std::string(mesh_fname).find("2d") != std::string::npos);
      e.phys_dim       = is_2d ? 2 : 3;

      if (std::string(mesh_fname).find("multispan") != std::string::npos)
      {
         // multispan: 4 input segments w/ 9 elements, 13 vertices
         e.ne     = 9;
         e.nv     = 13;
         e.nkv    = 4;
         e.orders = Array<int>({1, 2, 3, 4});
         e.ncp    = Array<int>({4, 4, 6, 5});
      }
      else
      {
         // standard: 3 elements, 6 vertices
         e.ne     = 3;
         e.nv     = 6;
         e.nkv    = 3;
         e.orders = Array<int>({1, 2, 3});
         e.ncp    = Array<int>({2, 3, 4});
      }

      return e;
   }();

   Mesh mesh(mesh_fname, 1, 0);

   // Basic mesh properties
   REQUIRE(mesh.Dimension() == 1);
   REQUIRE(mesh.SpaceDimension() == expected.phys_dim);

   REQUIRE(mesh.GetNE() == expected.ne);
   REQUIRE(mesh.GetNV() == expected.nv);

   // NURBS extension must be present and 1D
   REQUIRE(mesh.NURBSext != nullptr);
   REQUIRE(mesh.NURBSext->Dimension() == 1);

   // Check that we have the expected number of knotvectors
   const int n_kv = mesh.NURBSext->GetNKV();
   REQUIRE(n_kv == expected.nkv);

   const Array<int> &orders = mesh.NURBSext->GetOrders();
   REQUIRE(orders.Size() == n_kv);

   // Validate each KnotVector's order and number of control points.
   for (int i = 0; i < n_kv; i++)
   {
      const KnotVector *kv = mesh.NURBSext->GetKnotVector(i);
      REQUIRE(kv != nullptr);

      const int o   = kv->GetOrder();
      const int ncp = kv->GetNCP();

      bool matched = false;
      for (int j = 0; j < expected.orders.Size(); ++j)
      {
         if (o == expected.orders[j] && ncp == expected.ncp[j])
         {
            matched = true;
            break;
         }
      }
      REQUIRE(matched);
   }

   // Additionally, exercise degree elevation and ensure basic invariants hold
   {
      const int max_order = orders.Max();
      mesh.DegreeElevate(max_order, max_order);

      REQUIRE(mesh.NURBSext != nullptr);
      REQUIRE(mesh.Dimension() == 1);
      REQUIRE(mesh.SpaceDimension() == expected.phys_dim);
      REQUIRE(mesh.NURBSext->Dimension() == 1);

      const Array<int> &new_orders = mesh.NURBSext->GetOrders();
      REQUIRE(new_orders.Size() == orders.Size());
      for (int i = 0; i < new_orders.Size(); ++i)
      {
         REQUIRE(new_orders[i] == max_order);
      }
   }
}

TEST_CASE("NURBS 1D shared KnotVector in patches", "[NURBS]")
{
   auto RequireSameKnotVector = [](const KnotVector &a, const KnotVector &b)
   {
      REQUIRE(a.GetOrder() == b.GetOrder());
      REQUIRE(a.GetNCP() == b.GetNCP());
      REQUIRE(a.Size() == b.Size());
      for (int i = 0; i < a.Size(); i++)
      {
         REQUIRE( (a[i]-b[i]) == MFEM_Approx(0.));
      }
   };

   SECTION("Same orientation")
   {
      const auto mesh_fname = "./data/nurbs-segments-same-orientation.mesh";
      Mesh mesh(mesh_fname, 1, 0);

      REQUIRE(mesh.NURBSext != nullptr);
      REQUIRE(mesh.Dimension() == 1);
      REQUIRE(mesh.SpaceDimension() == 2);
      REQUIRE(mesh.NURBSext->GetNP() == 2);
      REQUIRE(mesh.NURBSext->GetNKV() == 1);

      const KnotVector *unique_kv = mesh.NURBSext->GetKnotVector(0);
      REQUIRE(unique_kv != nullptr);

      Array<const KnotVector *> pkv0, pkv1;
      mesh.NURBSext->GetPatchKnotVectors(0, pkv0);
      mesh.NURBSext->GetPatchKnotVectors(1, pkv1);
      REQUIRE(pkv0.Size() == 1);
      REQUIRE(pkv1.Size() == 1);

      RequireSameKnotVector(*unique_kv, *pkv0[0]);
      RequireSameKnotVector(*unique_kv, *pkv1[0]);
      RequireSameKnotVector(*pkv0[0], *pkv1[0]);
   }

   SECTION("Opposite orientation")
   {
      const auto mesh_fname = "./data/nurbs-segments-opposite-orientation.mesh";
      Mesh mesh(mesh_fname, 1, 0);

      REQUIRE(mesh.NURBSext != nullptr);
      REQUIRE(mesh.Dimension() == 1);
      REQUIRE(mesh.SpaceDimension() == 2);
      REQUIRE(mesh.NURBSext->GetNP() == 2);
      REQUIRE(mesh.NURBSext->GetNKV() == 1);

      const KnotVector *unique_kv = mesh.NURBSext->GetKnotVector(0);
      REQUIRE(unique_kv != nullptr);

      Array<const KnotVector *> pkv0, pkv1;
      mesh.NURBSext->GetPatchKnotVectors(0, pkv0);
      mesh.NURBSext->GetPatchKnotVectors(1, pkv1);
      REQUIRE(pkv0.Size() == 1);
      REQUIRE(pkv1.Size() == 1);

      RequireSameKnotVector(*unique_kv, *pkv0[0]);

      KnotVector flipped(*unique_kv);
      flipped.Flip();
      RequireSameKnotVector(flipped, *pkv1[0]);
   }
}

TEST_CASE("NURBS NC-patch large meshes", "[MFEMData][NURBS]")
{
   auto mesh_fname = GENERATE("bricks2D.mesh",
                              "schwarz2D.mesh",
                              "schwarz3D.mesh");

   const std::string & fpath = (mfem_data_dir + "/nurbs/nc_patch/");

   Mesh mesh(fpath + mesh_fname, 1, 1);
   const int dim = mesh.Dimension();
   const int ne = mesh.GetNE();

   mesh.NURBSUniformRefinement();
   REQUIRE(mesh.GetNE() == ne * std::pow(2, dim));
}

TEST_CASE("NURBS finite element SetOrder", "[NURBS]")
{
   // Knot vectors with a single element on [0,1] and different degrees.
   const KnotVector kv1(1), kv2(2), kv3(3);
   const int ijk[3] = {0, 0, 0};
   IntegrationPoint ip;
   ip.Set3(0.3, 0.6, 0.8);

   SECTION("Anisotropic 3D element")
   {
      NURBS3DFiniteElement fe(1, 2, 3);
      REQUIRE(fe.KnotVectors().Size() == 3);

      fe.KnotVectors()[0] = &kv1;
      fe.KnotVectors()[1] = &kv2;
      fe.KnotVectors()[2] = &kv3;
      fe.SetOrder();
      REQUIRE(fe.GetDof() == 2*3*4);
      REQUIRE(fe.GetOrder() == 3);

      fe.SetIJK(ijk);
      fe.Weights() = 1.0;
      Vector shape(fe.GetDof());
      fe.CalcShape(ip, shape);
      REQUIRE(shape.Sum() == MFEM_Approx(1.0));
   }

   SECTION("2D H(div) and H(curl) elements with unequal degrees")
   {
      NURBS_HDiv2DFiniteElement hdiv(1);
      NURBS_HCurl2DFiniteElement hcurl(1);
      const std::array<std::pair<const FiniteElement*, NURBSFiniteElement*>, 2>
      elements = {{ {&hdiv, &hdiv}, {&hcurl, &hcurl} }};

      for (const auto &el : elements)
      {
         const FiniteElement &fe = *el.first;
         const NURBSFiniteElement &nurbs_fe = *el.second;

         nurbs_fe.KnotVectors()[0] = &kv3;
         nurbs_fe.KnotVectors()[1] = &kv1;
         nurbs_fe.SetOrder();
         // Shape functions of degrees (3+1,1) and (3,1+1) for the components.
         REQUIRE(fe.GetDof() == 5*2 + 4*3);

         // Each component of the shape functions is a partition of unity.
         nurbs_fe.SetIJK(ijk);
         DenseMatrix vshape(fe.GetDof(), 2);
         fe.CalcVShape(ip, vshape);
         for (int d = 0; d < 2; d++)
         {
            Vector column;
            vshape.GetColumnReference(d, column);
            REQUIRE(column.Sum() == MFEM_Approx(1.0));
         }
      }
   }

   SECTION("Scratch shape after raising the order")
   {
      // CalcPhysDShape uses the scratch vshape of the element, which must grow
      // with the number of dofs.
      NURBS2DFiniteElement fe(1);
      fe.KnotVectors()[0] = &kv3;
      fe.KnotVectors()[1] = &kv3;
      fe.SetOrder();
      REQUIRE(fe.GetDof() == 4*4);

      fe.SetIJK(ijk);
      fe.Weights() = 1.0;

      // A square of size 2, so that the physical gradient is half the
      // reference gradient.
      Mesh mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL, false,
                                        2.0, 2.0);
      ElementTransformation &T = *mesh.GetElementTransformation(0);
      T.SetIntPoint(&ip);

      DenseMatrix dshape(fe.GetDof(), 2), phys_dshape(fe.GetDof(), 2);
      fe.CalcDShape(ip, dshape);
      fe.CalcPhysDShape(T, phys_dshape);
      phys_dshape *= 2.0;
      phys_dshape -= dshape;
      REQUIRE(phys_dshape.MaxMaxNorm() == MFEM_Approx(0.0));
   }
}
