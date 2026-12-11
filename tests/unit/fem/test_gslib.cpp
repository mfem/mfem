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

#include "unit_tests.hpp"
#include "mfem.hpp"

#include <random>

using namespace mfem;
#ifdef MFEM_USE_GSLIB
// The version macro lives in the GSLIB header. 1.0.7 has no device kernels;
// the documented minimum is 1.0.9.
#ifdef MFEM_HAVE_GCC_PRAGMA_DIAGNOSTIC
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "gslib.h"
#ifndef GSLIB_RELEASE_VERSION //gslib v1.0.7
#define GSLIB_RELEASE_VERSION 10007
#endif
#ifdef MFEM_HAVE_GCC_PRAGMA_DIAGNOSTIC
#pragma GCC diagnostic pop
#endif
namespace gslib_test
{

// In MPI builds, FindPointsGSLIB initializes MPI, so the GSLIB tests are
// tagged [Parallel].
#ifdef MFEM_USE_MPI
#define GSLIB_TEST_TAG "[Parallel]"
#else
#define GSLIB_TEST_TAG ""
#endif

int WorldSize()
{
#ifdef MFEM_USE_MPI
   if (Mpi::IsInitialized()) { return Mpi::WorldSize(); }
#endif
   return 1;
}

int func_order;

// Scalar function to project
double scalar_func(const Vector &x)
{
   const int dim = x.Size();
   double res = 0.0;
   for (int d = 0; d < dim; d++) { res += std::pow(x(d), func_order); }
   return res;
}

void F_exact(const Vector &p, Vector &F)
{
   F(0) = scalar_func(p);
   for (int i = 1; i < F.Size(); i++) { F(i) = (i+1)*F(0); }
}

enum class Space { H1, L2 };

enum class SurfaceMeshType { Segment2D, Segment3D, Quad3D, Tri3D };

const char *SurfaceMeshName(const SurfaceMeshType type)
{
   switch (type)
   {
      case SurfaceMeshType::Segment2D: return "segment-2d";
      case SurfaceMeshType::Segment3D: return "segment-3d";
      case SurfaceMeshType::Quad3D:    return "quad-3d";
      case SurfaceMeshType::Tri3D:     return "tri-3d";
   }
   return "unknown";
}

int SurfaceSpaceDim(const SurfaceMeshType type)
{
   switch (type)
   {
      case SurfaceMeshType::Segment2D: return 2;
      case SurfaceMeshType::Segment3D: return 3;
      case SurfaceMeshType::Quad3D:    return 3;
      case SurfaceMeshType::Tri3D:     return 3;
   }
   return -1;
}

Mesh MakeSurfaceMesh(const SurfaceMeshType type, const int ne)
{
   switch (type)
   {
      case SurfaceMeshType::Segment2D:
         return Mesh::MakeCartesian1D(ne);
      case SurfaceMeshType::Segment3D:
         return Mesh::MakeCartesian1D(ne);
      case SurfaceMeshType::Quad3D:
         return Mesh::MakeCartesian2D(ne, ne, Element::QUADRILATERAL);
      case SurfaceMeshType::Tri3D:
         return Mesh::MakeCartesian2D(ne, ne, Element::TRIANGLE);
   }
   MFEM_ABORT("Unknown surface mesh type.");
   return Mesh();
}

void GetSurfaceInteriorPoints(Mesh &mesh, const int npt_per_el,
                              const int ordering, Vector &xyz,
                              const int p0 = 0)
{
   MFEM_VERIFY(mesh.GetNodes() != nullptr, "Mesh nodes are required.");

   const int sdim = mesh.SpaceDimension();
   const int npt = xyz.Size()/sdim;
   MFEM_VERIFY((p0 + mesh.GetNE()*npt_per_el)*sdim <= xyz.Size(),
               "Output vector is too small.");
   Vector point(sdim);
   std::mt19937 gen(123);
   std::uniform_real_distribution<double> uni(0.01, 0.99);
   int p = p0;

   for (int e = 0; e < mesh.GetNE(); e++)
   {
      ElementTransformation *T = mesh.GetElementTransformation(e);
      const Geometry::Type geom = mesh.GetElementBaseGeometry(e);
      for (int j = 0; j < npt_per_el; j++)
      {
         IntegrationPoint ip;
         real_t xv = uni(gen);
         if (geom == Geometry::SEGMENT)
         {
            ip.x = xv;
         }
         else if (geom == Geometry::SQUARE)
         {
            ip.Set2(xv, uni(gen));
         }
         else
         {
            MFEM_VERIFY(geom == Geometry::TRIANGLE,
                        "Unsupported surface element geometry.");
            ip.Set2(xv, uni(gen)*(1.0 - xv));
         }
         T->Transform(ip, point);
         for (int d = 0; d < sdim; d++)
         {
            const int idx = (ordering == Ordering::byNODES) ?
                            d*npt + p :
                            p*sdim + d;
            xyz(idx) = point(d);
         }
         p++;
      }
   }
}

void GetSurfaceBoundaryPoints(Mesh &mesh, const int npt_per_el,
                              const int ordering, Vector &xyz,
                              const int p0 = 0)
{
   MFEM_VERIFY(mesh.GetNodes() != nullptr, "Mesh nodes are required.");

   const int sdim = mesh.SpaceDimension();
   const int npt = xyz.Size()/sdim;
   MFEM_VERIFY((p0 + mesh.GetNE()*npt_per_el)*sdim <= xyz.Size(),
               "Output vector is too small.");
   Vector point(sdim);
   std::mt19937 gen(246);
   std::uniform_real_distribution<double> uni(0.01, 0.99);
   int p = p0;

   for (int e = 0; e < mesh.GetNE(); e++)
   {
      ElementTransformation *T = mesh.GetElementTransformation(e);
      const Geometry::Type geom = mesh.GetElementBaseGeometry(e);
      for (int j = 0; j < npt_per_el; j++)
      {
         IntegrationPoint ip;
         if (geom == Geometry::SEGMENT)
         {
            MFEM_VERIFY(npt_per_el == 2,
                        "Segment boundary sampling requires npt_per_el = 2.");
            ip.x = (j == 0) ? 0.0 : 1.0;
         }
         else
         {
            const double t = uni(gen);
            if (geom == Geometry::SQUARE)
            {
               switch (j % 4)
               {
                  case 0: ip.Set2(t, 0.0);     break;
                  case 1: ip.Set2(1.0, t);     break;
                  case 2: ip.Set2(t, 1.0);     break;
                  case 3: ip.Set2(0.0, t);     break;
               }
            }
            else
            {
               MFEM_VERIFY(geom == Geometry::TRIANGLE,
                           "Unsupported surface element geometry.");
               switch (j % 3)
               {
                  case 0: ip.Set2(t, 0.0);     break;
                  case 1: ip.Set2(t, 1.0 - t); break;
                  case 2: ip.Set2(0.0, t);     break;
               }
            }
         }
         T->Transform(ip, point);
         for (int d = 0; d < sdim; d++)
         {
            const int idx = (ordering == Ordering::byNODES) ?
                            d*npt + p :
                            p*sdim + d;
            xyz(idx) = point(d);
         }
         p++;
      }
   }
}

TEST_CASE("GSLIBInterpolate", "[GSLIBInterpolate][GSLIB]" GSLIB_TEST_TAG)
{
   if (WorldSize() != 1) { return; }

   auto space               = GENERATE(Space::H1, Space::L2);
   auto simplex             = GENERATE(true, false);
   int dim                  = GENERATE(2, 3);
   func_order               = GENERATE(1, 2);
   int mesh_order           = GENERATE(1, 2);
   int mesh_node_ordering   = GENERATE(0, 1);
   int point_ordering       = GENERATE(0, 1);
   int ncomp                = GENERATE(1, 2);
   int gf_ordering          = GENERATE(0, 1);
   int func_out_ordering    = GENERATE(0, 1);
   bool href                = GENERATE(true, false);
   bool pref                = GENERATE(true, false);

   int ne = 4;

   CAPTURE(space, simplex, dim, func_order, mesh_order, mesh_node_ordering,
           point_ordering, ncomp, gf_ordering, func_out_ordering, href, pref);

   if (ncomp == 1 && gf_ordering == 1)
   {
      return;
   }

   Mesh mesh;
   if (dim == 2)
   {
      Element::Type type = simplex ? Element::TRIANGLE : Element::QUADRILATERAL;
      mesh = Mesh::MakeCartesian2D(ne, ne, type, 1, 1.0, 1.0);
   }
   else
   {
      Element::Type type = simplex ? Element::TETRAHEDRON : Element::HEXAHEDRON;
      mesh = Mesh::MakeCartesian3D(ne, ne, ne, type, 1.0, 1.0, 1.0);
   }

   if (href || pref) { mesh.EnsureNCMesh(); }
   if (href) { mesh.RandomRefinement(0.5); }

   // Set Mesh NodalFESpace
   H1_FECollection fecm(mesh_order, dim);
   FiniteElementSpace fespacem(&mesh, &fecm, dim, mesh_node_ordering);
   mesh.SetNodalFESpace(&fespacem);

   // Set GridFunction to be interpolated
   FiniteElementCollection *c_fec = nullptr;

   switch (space)
   {
      case Space::H1:
         c_fec = new H1_FECollection(func_order, dim);
         break;
      case Space::L2:
         c_fec = new L2_FECollection(func_order, dim);
         break;
   }

   FiniteElementSpace c_fespace =
      FiniteElementSpace(&mesh, c_fec, ncomp, gf_ordering);
   GridFunction field_vals(&c_fespace);

   VectorFunctionCoefficient F(ncomp, F_exact);
   field_vals.ProjectCoefficient(F);

   // Generate points in the domain
   Vector pos_min, pos_max;
   mesh.GetBoundingBox(pos_min, pos_max, mesh_order);
   const int pts_cnt_1D = 5;
   int pts_cnt = pow(pts_cnt_1D, dim);
   Vector vxyz(pts_cnt * dim);
   NodalTensorFiniteElement *el = NULL;
   if (dim == 2)
   {
      el = new L2_QuadrilateralElement(pts_cnt_1D-1,BasisType::ClosedUniform);
   }
   else
   {
      el = new L2_HexahedronElement(pts_cnt_1D - 1, BasisType::ClosedUniform);
   }
   const IntegrationRule &ir = el->GetNodes();
   for (int i = 0; i < ir.GetNPoints(); i++)
   {
      const IntegrationPoint &ip = ir.IntPoint(i);
      if (point_ordering == Ordering::byNODES)
      {
         vxyz(i)           = pos_min(0) + ip.x * (pos_max(0)-pos_min(0));
         vxyz(pts_cnt + i) = pos_min(1) + ip.y * (pos_max(1)-pos_min(1));
         if (dim == 3)
         {
            vxyz(2*pts_cnt + i) = pos_min(2) + ip.z * (pos_max(2)-pos_min(2));
         }
      }
      else
      {
         vxyz(i*dim + 0) = pos_min(0) + ip.x * (pos_max(0)-pos_min(0));
         vxyz(i*dim + 1) = pos_min(1) + ip.y * (pos_max(1)-pos_min(1));
         if (dim == 3)
         {
            vxyz(i*dim + 2) = pos_min(2) + ip.z * (pos_max(2)-pos_min(2));
         }
      }
   }
   delete el;

   // Find and interpolate FE Function values
   Vector interp_vals(pts_cnt*ncomp);
   FindPointsGSLIB finder;
   finder.Setup(mesh);
   finder.SetL2AvgType(FindPointsGSLIB::NONE);
   finder.Interpolate(vxyz, field_vals, interp_vals, point_ordering,
                      func_out_ordering);
   Array<unsigned int> code_out    = finder.GetCode();
   Vector dist_p_out = finder.GetDist();

   int not_found = 0;
   double err = 0.0, max_err = 0.0, max_dist = 0.0;
   Vector pos(dim);

   for (int i = 0; i < pts_cnt; i++)
   {
      max_dist = std::max(max_dist, dist_p_out(i));
      for (int d = 0; d < dim; d++)
      {
         pos(d) = point_ordering == Ordering::byNODES ?
                  vxyz(d*pts_cnt + i) :
                  vxyz(i*dim + d);
      }
      Vector exact_val(ncomp);
      F_exact(pos, exact_val);
      for (int j = 0; j < ncomp; j++)
      {
         if (code_out[i] < 2)
         {
            err = func_out_ordering == Ordering::byNODES ?
                  fabs(exact_val(j) - interp_vals[i + j*pts_cnt]) :
                  fabs(exact_val(j) - interp_vals[i*ncomp + j]);
            max_err  = std::max(max_err, err);
         }
         else
         {
            if (j == 0) { not_found++; }
         }
      }
   }

   REQUIRE(max_err < 1e-12);
   REQUIRE(max_dist < 1e-10);
   REQUIRE(not_found == 0);

   finder.FreeData();
   delete c_fec;
}

TEST_CASE("GSLIBSurfInterpolate",
          "[GSLIBSurfInterpolate][GSLIB]" GSLIB_TEST_TAG)
{
   if (WorldSize() != 1) { return; }

   auto surface_mesh_type   = GENERATE(SurfaceMeshType::Segment2D,
                                       SurfaceMeshType::Segment3D,
                                       SurfaceMeshType::Quad3D,
                                       SurfaceMeshType::Tri3D);
   func_order               = GENERATE(1, 2);
   int mesh_order           = GENERATE(1, 2);
   int mesh_node_ordering   = GENERATE(0, 1);
   int point_ordering       = GENERATE(0, 1);
   int ncomp                = GENERATE(1, 2);
   int gf_ordering          = GENERATE(0, 1);
   int func_out_ordering    = GENERATE(0, 1);

   const char *mesh_name = SurfaceMeshName(surface_mesh_type);
   CAPTURE(mesh_name, func_order, mesh_order, mesh_node_ordering,
           point_ordering, ncomp, gf_ordering, func_out_ordering);

   if (ncomp == 1 && gf_ordering == 1)
   {
      return;
   }

   Mesh mesh = MakeSurfaceMesh(surface_mesh_type, 4);
   const int sdim = SurfaceSpaceDim(surface_mesh_type);
   mesh.SetCurvature(mesh_order, false, sdim, mesh_node_ordering);

   H1_FECollection c_fec(func_order, mesh.Dimension());
   FiniteElementSpace c_fespace(&mesh, &c_fec, ncomp, gf_ordering);
   GridFunction field_vals(&c_fespace);

   VectorFunctionCoefficient F(ncomp, F_exact);
   field_vals.ProjectCoefficient(F);

   const int npt_per_el = 8;
   const int pts_cnt = mesh.GetNE()*npt_per_el;
   Vector vxyz(pts_cnt*sdim);
   GetSurfaceInteriorPoints(mesh, npt_per_el, point_ordering, vxyz);

   Vector interp_vals(pts_cnt*ncomp);
   FindPointsGSLIB finder;
   finder.SetupSurf(mesh);
   finder.SetL2AvgType(FindPointsGSLIB::NONE);
   finder.Interpolate(vxyz, field_vals, interp_vals, point_ordering,
                      func_out_ordering);

   Array<unsigned int> code_out = finder.GetCode();
   Vector dist_p_out = finder.GetDist();

   int not_found = 0;
   double err = 0.0, max_err = 0.0, max_dist = 0.0;
   Vector pos(sdim);
   Vector exact_val(ncomp);

   for (int i = 0; i < pts_cnt; i++)
   {
      max_dist = std::max(max_dist, dist_p_out(i));
      for (int d = 0; d < sdim; d++)
      {
         const int idx = (point_ordering == Ordering::byNODES) ?
                         d*pts_cnt + i :
                         i*sdim + d;
         pos(d) = vxyz(idx);
      }
      F_exact(pos, exact_val);
      for (int j = 0; j < ncomp; j++)
      {
         if (code_out[i] < 2)
         {
            err = func_out_ordering == Ordering::byNODES ?
                  fabs(exact_val(j) - interp_vals[i + j*pts_cnt]) :
                  fabs(exact_val(j) - interp_vals[i*ncomp + j]);
            max_err = std::max(max_err, err);
         }
         else if (j == 0)
         {
            not_found++;
         }
      }
   }

   REQUIRE(max_err < 1e-12);
   REQUIRE(max_dist < 1e-10);
   REQUIRE(not_found == 0);
}

// Generates meshes with different element types, followed by points at
// element faces and interior, and finally checks to see if these points are
// correctly detected at element boundary or not.
TEST_CASE("GSLIBFindAtElementBoundary",
          "[GSLIBFindAtElementBoundary][GSLIB]" GSLIB_TEST_TAG)
{
   if (WorldSize() != 1) { return; }

   int dim  = GENERATE(2, 3);
   CAPTURE(dim);
   int nex = 4;
   int mesh_order = 4;
   int l2_order = 4;

   int netype = dim == 2 ? 2 : 4; // 2 element types in 2D, 4 in 3D.
   int estart = dim == 2 ? 2 : 4; // starts at index 2 in 2D, 4 in 3D

   for (int et = estart; et < estart+netype; et++)
   {
      // H1 - order 1, L2 - order 0 for pyramids
      if (et == 7)
      {
         mesh_order = 1;
         l2_order = 0;
      }
      Mesh mesh;
      if (dim == 2)
      {
         mesh = Mesh::MakeCartesian2D(nex, nex, (Element::Type)et);
      }
      else
      {
         mesh = Mesh::MakeCartesian3D(nex, nex, nex, (Element::Type)et);
      }

      mesh.SetCurvature(mesh_order);
      const FiniteElementSpace *n_fespace = mesh.GetNodalFESpace();
      const GridFunction *nodes = mesh.GetNodes();

      Array<double> xyz;

      // Generate points on each element's face/edge
      for (int e = 0; e < mesh.GetNE(); e++)
      {
         Array<int> faces,ori;
         if (dim == 2)
         {
            mesh.GetElementEdges(e, faces, ori);
         }
         else
         {
            mesh.GetElementFaces(e, faces, ori);
         }

         for (int f = 0; f < faces.Size(); f++)
         {
            const FiniteElement *fe = n_fespace->GetFaceElement(faces[f]);
            const IntegrationRule ir = fe->GetNodes();

            DenseMatrix vals;
            DenseMatrix tr;
            nodes->GetFaceVectorValues(faces[f], 0, ir, vals, tr);
            xyz.Append(vals.GetData(), vals.Height()*vals.Width());
         }
      }

      int nptface = xyz.Size()/dim;

      // Generate points inside each element
      L2_FECollection l2_fec(l2_order, dim);
      FiniteElementSpace l2_fespace(&mesh, &l2_fec, 1);
      DenseMatrix vals;
      DenseMatrix tr;
      for (int e = 0; e < mesh.GetNE(); e++)
      {
         const FiniteElement *fe = l2_fespace.GetFE(e);
         const IntegrationRule ir = fe->GetNodes();

         nodes->GetVectorValues(e, ir, vals, tr);
         xyz.Append(vals.GetData(), vals.Height()*vals.Width());
      }

      Vector xyzv(xyz.GetData(), xyz.Size());
      int npt = xyzv.Size()/dim;

      FindPointsGSLIB finder;
      finder.Setup(mesh);
      finder.FindPoints(xyzv, Ordering::byVDIM);
      Array<unsigned int> code_out    = finder.GetCode();
      unsigned int cmin = 5,
                   cmax = 0;
      for (int i = 0; i < nptface; i++)
      {
         cmin = std::min(code_out[i], cmin);
         cmax = std::max(code_out[i], cmax);
      }
      REQUIRE((cmin == 1 && cmax == 1)); // should be found on element boundary

      cmin = 5;
      cmax = 0;
      for (int i = nptface; i < npt; i++)
      {
         cmin = std::min(code_out[i], cmin);
         cmax = std::max(code_out[i], cmax);
      }
      REQUIRE((cmin == 0 && cmax == 0)); // should be found inside element
   }
}

TEST_CASE("GSLIBSurfFindAtElementBoundary",
          "[GSLIBSurfFindAtElementBoundary][GSLIB]" GSLIB_TEST_TAG)
{
   if (WorldSize() != 1) { return; }

   auto surface_mesh_type = GENERATE(SurfaceMeshType::Segment2D,
                                     SurfaceMeshType::Segment3D,
                                     SurfaceMeshType::Quad3D,
                                     SurfaceMeshType::Tri3D);
   const char *mesh_name = SurfaceMeshName(surface_mesh_type);
   CAPTURE(mesh_name);

   Mesh mesh = MakeSurfaceMesh(surface_mesh_type, 4);
   const int sdim = SurfaceSpaceDim(surface_mesh_type);
   mesh.SetCurvature(2, false, sdim);

   const int nptface_per_el = (mesh.Dimension() == 1) ? 2 : 8;
   const int nptint_per_el = 8;
   const int nptface = mesh.GetNE()*nptface_per_el;
   const int nptint = mesh.GetNE()*nptint_per_el;
   Vector xyz((nptface + nptint)*sdim);
   GetSurfaceBoundaryPoints(mesh, nptface_per_el, Ordering::byVDIM, xyz, 0);
   GetSurfaceInteriorPoints(mesh, nptint_per_el, Ordering::byVDIM, xyz,
                            nptface);

   FindPointsGSLIB finder;
   finder.SetupSurf(mesh);
   finder.FindPoints(xyz, Ordering::byVDIM);
   Array<unsigned int> code_out = finder.GetCode();

   for (int i = 0; i < nptface; i++)
   {
      REQUIRE(code_out[i] == 1);
   }
   for (int i = nptface; i < nptface + nptint; i++)
   {
      REQUIRE(code_out[i] == 0);
   }
}

TEST_CASE("GSLIBSurfAABBExpansion",
          "[GSLIBSurfAABBExpansion][GSLIB]" GSLIB_TEST_TAG)
{
   if (WorldSize() != 1) { return; }

   auto surface_mesh_type = GENERATE(SurfaceMeshType::Segment2D,
                                     SurfaceMeshType::Segment3D,
                                     SurfaceMeshType::Quad3D,
                                     SurfaceMeshType::Tri3D);
   const char *mesh_name = SurfaceMeshName(surface_mesh_type);
   CAPTURE(mesh_name);

   constexpr double offset = 1.0e-3;
   const int npt_per_el = 8;

   Mesh mesh = MakeSurfaceMesh(surface_mesh_type, 4);
   const int sdim = SurfaceSpaceDim(surface_mesh_type);
   mesh.SetCurvature(2, false, sdim);

   const int npt = mesh.GetNE()*npt_per_el;
   Vector xyz(npt*sdim);
   GetSurfaceInteriorPoints(mesh, npt_per_el, Ordering::byVDIM, xyz);
   // offset them to move away from the surface
   const int off_d = (surface_mesh_type == SurfaceMeshType::Segment2D) ? 1 : 2;
   for (int i = 0; i < npt; i++)
   {
      xyz(i*sdim + off_d) += offset;
   }

   FindPointsGSLIB finder;
   finder.SetupSurf(mesh, 0.0);
   finder.FindPoints(xyz, Ordering::byVDIM);
   Array<unsigned int> code_no_pad = finder.GetCode();

   for (int i = 0; i < code_no_pad.Size(); i++)
   {
      REQUIRE(code_no_pad[i] == 2);
   }

   // make aabb at least big enough to include the offset points
   Vector aabb_sz_inc({2.1*offset});
   finder.SetupSurfWithAABBExpansion(mesh, aabb_sz_inc);
   finder.FindPoints(xyz, Ordering::byVDIM);
   Array<unsigned int> code_with_pad = finder.GetCode();

   for (int i = 0; i < npt; i++)
   {
      REQUIRE(code_with_pad[i] == 1);
   }
}

// Points that are very close to a face shared with an element that is searched
// first, and are located (up to a tiny tangential offset) along the normal of
// a face node. The Newton seed in the neighbor is then a node on the shared
// face, the first Newton step is rejected, and the seed was previously restored
// without its face constraint flags, so the neighbor was reported as containing
// the point. This tests the device kernels, which run on the host with the
// debug device.
TEST_CASE("GSLIBFindPointsNearElementBoundary",
          "[GSLIBFindPointsNearElementBoundary][GSLIB][GPU]")
{
#if GSLIB_RELEASE_VERSION >= 10009
   if (!Device::IsEnabled()) { return; } // the host version is in gslib

   const int dim = GENERATE(2, 3);
   CAPTURE(dim);
   const int nex = 2;
   const int order = 3;
   // Elements are numbered lexicographically, so that the element on the lower
   // side of a face is searched first.
   Mesh mesh = (dim == 2) ?
               Mesh::MakeCartesian2D(nex, nex, Element::QUADRILATERAL, false,
                                     1.0, 1.0, false) :
               Mesh::MakeCartesian3D(nex, nex, nex, Element::HEXAHEDRON,
                                     1.0, 1.0, 1.0, false);
   mesh.SetCurvature(order);

   const double *gll = poly1d.GetPoints(order, BasisType::GaussLobatto);
   const double dists[] = {1e-4, 1e-5};
   const double offsets[] = {-1e-11, 0.0, 1e-11};

   // Reference positions (in [0,1]^dim) of points close to each face of each
   // element and inside that element.
   std::vector<double> ref_pts;
   std::vector<int> ref_els;
   const int ntan = order - 1; // interior face nodes per tangential direction
   const int nt2 = (dim == 3) ? ntan : 1;
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      for (int f = 0; f < 2*dim; f++)
      {
         const int dn = f/2; // direction normal to the face
         for (double dist : dists)
            for (double offset : offsets)
               for (int i = 0; i < ntan; i++)
                  for (int j = 0; j < nt2; j++)
                  {
                     double r[3];
                     const int d1 = (dn + 1) % dim, d2 = (dn + 2) % dim;
                     r[dn] = (f % 2 == 0) ? dist : 1.0 - dist;
                     r[d1] = gll[1 + i] + offset;
                     if (dim == 3) { r[d2] = gll[1 + j] + offset; }
                     ref_pts.insert(ref_pts.end(), r, r + dim);
                     ref_els.push_back(e);
                  }
      }
   }

   const int npt = ref_els.size();
   Vector xyz(npt*dim);
   {
      auto h_xyz = xyz.HostWrite();
      Vector x(dim);
      for (int i = 0; i < npt; i++)
      {
         IntegrationPoint ip;
         ip.Set(&ref_pts[i*dim], dim);
         mesh.GetElementTransformation(ref_els[i])->Transform(ip, x);
         for (int d = 0; d < dim; d++) { h_xyz[i*dim + d] = x(d); }
      }
   }
   xyz.UseDevice(true);

   FindPointsGSLIB finder;
   finder.Setup(mesh);
   finder.FindPoints(xyz, Ordering::byVDIM);
   const Array<unsigned int> &code = finder.GetCode();
   const Array<unsigned int> &elem = finder.GetElem();
   const Vector &ref = finder.GetReferencePosition();
   code.HostRead();
   elem.HostRead();
   ref.HostRead();

   int wrong_elem = 0, wrong_code = 0;
   double max_ref_err = 0.0;
   for (int i = 0; i < npt; i++)
   {
      wrong_code += (code[i] != 0); // points are inside the elements
      wrong_elem += ((int)elem[i] != ref_els[i]);
      for (int d = 0; d < dim; d++)
      {
         max_ref_err = std::max(max_ref_err,
                                std::abs(ref(i*dim + d) - ref_pts[i*dim + d]));
      }
   }
   CAPTURE(npt, wrong_code, wrong_elem, max_ref_err);
   REQUIRE(wrong_code == 0);
   REQUIRE(wrong_elem == 0);
   REQUIRE(max_ref_err < 1e-8);

   finder.FreeData();
#endif
}

// X(t) = (t - 8 t^2, 2 t^2) with t = r + 1. The query X(1/4) seeds at
// t = 0 and rejects the trial at t = 1. A live retry has to keep the saved
// flags: marking the restored endpoint constrained stops on the seed, and the
// boundary filter then reports the on-curve point not found.
TEST_CASE("GSLIBCurvedSegmentRejectedStep",
          "[GSLIBCurvedSegmentRejectedStep][GSLIB]" GSLIB_TEST_TAG)
{
   // Every rank holds this mesh so the surface collectives match.
   Mesh mesh = Mesh::MakeCartesian1D(1);
   mesh.SetCurvature(2, false, 2);

   GridFunction *nodes = mesh.GetNodes();
   const FiniteElementSpace *fes = nodes->FESpace();
   const IntegrationRule &ir = fes->GetFE(0)->GetNodes();
   Array<int> vdofs;
   fes->GetElementVDofs(0, vdofs);
   const int n = ir.GetNPoints();
   for (int i = 0; i < n; i++)
   {
      const double t = 2.0*ir.IntPoint(i).x;
      const double xs[2] = {t - 8.0*t*t, 2.0*t*t};
      for (int d = 0; d < 2; d++)
      {
         const int k = vdofs[i + n*d];
         MFEM_VERIFY(k >= 0, "Unexpected segment node orientation.");
         (*nodes)(k) = xs[d];
      }
   }

   const double t = 0.25;
   const double s = 0.5*t;
   Vector xyz({t - 8.0*t*t, 2.0*t*t});

   FindPointsGSLIB finder;
   // The curve bows outside the oriented box of its nodes. An axis-aligned
   // box contains the query, so the element is searched.
   Vector pad(1);
   pad = 0.0;
   finder.SetupSurfWithAABBExpansion(mesh, pad);
   finder.FindPoints(xyz, Ordering::byVDIM);
   const Array<unsigned int> &code = finder.GetCode();
   const Vector &ref = finder.GetReferencePosition();
   const Vector &dist = finder.GetDist();
   code.HostRead();
   ref.HostRead();
   dist.HostRead();
   CAPTURE(code[0], ref(0), dist(0));
   REQUIRE(code[0] == 0);
   REQUIRE(std::abs(ref(0) - s) < 1e-8);

   finder.FreeData();
}

// The same rejected step on a segment embedded in 3D, and on the extrusion
// X(t,s) = (t - 8 t^2, 2 t^2, s). Both miss if a live retry is constrained.
TEST_CASE("GSLIBCurvedSurfaceRejectedStep",
          "[GSLIBCurvedSurfaceRejectedStep][GSLIB]" GSLIB_TEST_TAG)
{
   // Every rank holds this mesh so the surface collectives match.
   const double tq = 0.25;
   Vector xyz({tq - 8.0*tq*tq, 2.0*tq*tq, 0.0});

   Mesh seg = Mesh::MakeCartesian1D(1);
   seg.SetCurvature(2, false, 3);
   {
      GridFunction *nodes = seg.GetNodes();
      const FiniteElementSpace *fes = nodes->FESpace();
      const IntegrationRule &ir = fes->GetFE(0)->GetNodes();
      Array<int> vdofs;
      fes->GetElementVDofs(0, vdofs);
      const int n = ir.GetNPoints();
      for (int i = 0; i < n; i++)
      {
         const double t = 2.0*ir.IntPoint(i).x;
         const double xs[3] = {t - 8.0*t*t, 2.0*t*t, 0.0};
         for (int d = 0; d < 3; d++)
         {
            const int k = vdofs[i + n*d];
            MFEM_VERIFY(k >= 0, "Unexpected segment node orientation.");
            (*nodes)(k) = xs[d];
         }
      }
   }

   FindPointsGSLIB seg_finder;
   Vector pad(1);
   pad = 0.0;
   seg_finder.SetupSurfWithAABBExpansion(seg, pad);
   seg_finder.FindPoints(xyz, Ordering::byVDIM);
   const Array<unsigned int> &seg_code = seg_finder.GetCode();
   const Vector &seg_ref = seg_finder.GetReferencePosition();
   seg_code.HostRead();
   seg_ref.HostRead();
   REQUIRE(seg_code[0] == 0);
   REQUIRE(std::abs(seg_ref(0) - 0.5*tq) < 1e-8);
   seg_finder.FreeData();

   Mesh quad = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   quad.SetCurvature(2, false, 3);
   {
      GridFunction *nodes = quad.GetNodes();
      const FiniteElementSpace *fes = nodes->FESpace();
      const IntegrationRule &ir = fes->GetFE(0)->GetNodes();
      Array<int> vdofs;
      fes->GetElementVDofs(0, vdofs);
      const int n = ir.GetNPoints();
      for (int i = 0; i < n; i++)
      {
         const double t = 2.0*ir.IntPoint(i).x;
         const double sv = 2.0*ir.IntPoint(i).y - 1.0;
         const double xs[3] = {t - 8.0*t*t, 2.0*t*t, sv};
         for (int d = 0; d < 3; d++)
         {
            const int k = vdofs[i + n*d];
            MFEM_VERIFY(k >= 0, "Unexpected quad node orientation.");
            (*nodes)(k) = xs[d];
         }
      }
   }

   FindPointsGSLIB quad_finder;
   quad_finder.SetupSurfWithAABBExpansion(quad, pad);
   quad_finder.FindPoints(xyz, Ordering::byVDIM);
   const Array<unsigned int> &quad_code = quad_finder.GetCode();
   const Vector &quad_ref = quad_finder.GetReferencePosition();
   quad_code.HostRead();
   quad_ref.HostRead();
   REQUIRE(quad_code[0] == 0);
   REQUIRE(std::abs(quad_ref(0) - 0.5*tq) < 1e-8);
   REQUIRE(std::abs(quad_ref(1) - 0.5) < 1e-8);
   quad_finder.FreeData();
}

// Generate a 4x4 Quad/Hex Mesh and interpolate point in the center of domain
// at element boundary. This tests L2 projection with and without averaging.
TEST_CASE("GSLIBInterpolateL2ElementBoundary",
          "[GSLIBInterpolateL2ElementBoundary][GSLIB]" GSLIB_TEST_TAG)
{
   if (WorldSize() != 1) { return; }

   int dim  = GENERATE(2, 3);
   CAPTURE(dim);

   int nex = 4;
   int mesh_order = 2;
   Mesh mesh;
   if (dim == 2)
   {
      mesh = Mesh::MakeCartesian2D(nex, nex, Element::QUADRILATERAL);
   }
   else
   {
      mesh = Mesh::MakeCartesian3D(nex, nex, nex, Element::HEXAHEDRON);
   }

   mesh.SetCurvature(mesh_order);

   // Set GridFunction to be interpolated
   L2_FECollection c_fec(3, dim);
   FiniteElementSpace c_fespace(&mesh, &c_fec, 1);
   GridFunction field_vals(&c_fespace);
   Array<int> dofs;
   double leftval = 1.0;
   double rightval = 3.0;
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      Vector center(dim);
      mesh.GetElementCenter(e, center);
      double val_to_set = center(0) < 0.5 ? leftval : rightval;
      c_fespace.GetElementDofs(e, dofs);
      Vector vals(dofs.Size());
      vals = val_to_set;
      field_vals.SetSubVector(dofs, vals);
   }

   int npt = 1;
   Vector xyz(npt*dim);
   xyz = 0.0;
   xyz(0) = 0.5;

   // Find and interpolate FE Function values
   Vector interp_vals(npt);
   FindPointsGSLIB finder;
   finder.Setup(mesh);
   finder.SetL2AvgType(FindPointsGSLIB::NONE);
   finder.Interpolate(xyz, field_vals, interp_vals, 1);
   Array<unsigned int> code_out    = finder.GetCode();

   // This point should have been found on element border. But the interpolated
   // value will come from either of the elements that share this edge/face.
   REQUIRE(code_out[0] == 1);
   REQUIRE((interp_vals(0) == MFEM_Approx(leftval) ||
            interp_vals(0) == MFEM_Approx(rightval)));

   // Interpolated value should now be average of solution coming from
   // adjacent elements.
   finder.SetL2AvgType(FindPointsGSLIB::ARITHMETIC);
   finder.Interpolate(xyz, field_vals, interp_vals, 1);
   REQUIRE(interp_vals(0) == MFEM_Approx(0.5*(leftval+rightval)));

   finder.FreeData();
}

#ifdef MFEM_USE_MPI
// Custom interpolation procedure with gslib
TEST_CASE("GSLIBCustomInterpolation",
          "[GSLIBCustomInterpolation][Parallel][GSLIB]")
{
   int myid;
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);

   int dim      = GENERATE(2, 3);
   bool simplex = GENERATE(true, false);

   CAPTURE(dim, simplex);

   int nex = 4;
   int mesh_order = 2;
   Mesh mesh;
   if (dim == 2)
   {
      Element::Type type = simplex ? Element::TRIANGLE : Element::QUADRILATERAL;
      mesh = Mesh::MakeCartesian2D(nex, nex, type);
   }
   else
   {
      Element::Type type = simplex ? Element::TETRAHEDRON : Element::HEXAHEDRON;
      mesh = Mesh::MakeCartesian3D(nex, nex, nex, type);
   }

   mesh.SetCurvature(mesh_order);
   ParMesh pmesh(MPI_COMM_WORLD, mesh);

   // f(x,y,z) = x^2 + y^2 + z^2
   auto func = [](const Vector &x)
   {
      const int dim = x.Size();
      double res = 0.0;
      for (int d = 0; d < dim; d++) { res += std::pow(x(d), 2); }
      return res;
   };

   // \nabla f(x,y,z) = [2*x,2*y,2*z]
   auto func_grad = [](const Vector &x, Vector &p)
   {
      const int dim = x.Size();
      p.SetSize(dim);
      for (int d = 0; d < dim; d++) { p(d) = 2.0*x(d); }
   };

   // Set GridFunction to be interpolated
   H1_FECollection c_fec(3, dim);
   FiniteElementSpace c_fespace(&pmesh, &c_fec, 1);
   GridFunction field_vals(&c_fespace);

   FunctionCoefficient f(func);
   field_vals.ProjectCoefficient(f);

   // Generate randomized points in [0, 1]^D. Assume ordering by VDIM.
   int npt = 101;
   Vector xyz(npt*dim);
   xyz.Randomize(myid + 1);
   if (myid == 1) // zero out # of points on rank 1
   {
      xyz.SetSize(0);
   }

   // Find points on the ParMesh
   Vector interp_vals(npt);
   FindPointsGSLIB finder;
   finder.Setup(pmesh);
   finder.FindPoints(xyz, Ordering::byVDIM);

   /** Interpolate gradient using custom interpolation procedure. */
   // We first send information to MPI ranks that own the element corresponding
   // to each point.
   Array<unsigned int> recv_elem, recv_code;
   Vector recv_rst;
   finder.DistributePointInfoToOwningMPIRanks(recv_elem, recv_rst, recv_code);
   int npt_recv = recv_elem.Size();
   // Compute gradient locally
   Vector grad(npt_recv*dim);
   for (int i = 0; i < npt_recv; i++)
   {
      const int e = recv_elem[i];

      IntegrationPoint ip;
      if (dim == 2)
      {
         ip.Set2(recv_rst(dim*i + 0),recv_rst(dim*i + 1));
      }
      else
      {
         ip.Set3(recv_rst(dim*i + 0),recv_rst(dim*i + 1),
                 recv_rst(dim*i + 2));
      }
      ElementTransformation *Tr = c_fespace.GetElementTransformation(e);
      Tr->SetIntPoint(&ip);

      Vector gradloc(grad.GetData()+i*dim,dim);
      field_vals.GetGradient(*Tr, gradloc);
   }

   // Send the computed gradient back to the ranks that requested it.
   Vector recv_grad;
   finder.DistributeInterpolatedValues(grad, dim, Ordering::byVDIM, recv_grad);

   // Check if the received gradient matched analytic gradient.
   for (int i = 0; i < npt && myid == 0; i++)
   {
      Vector x(xyz.GetData()+i*dim,dim);
      Vector grad_exact(dim);
      func_grad(x, grad_exact);

      Vector recv_grad_i(recv_grad.GetData()+i*dim,dim);

      for (int d = 0; d < dim; d++)
      {
         REQUIRE(grad_exact(d) == Approx(recv_grad(i*dim + d)));
      }
   }

   finder.FreeData();
}

TEST_CASE("GSLIBGSOP", "[GSLIBGSOP][Parallel][GSLIB]")
{
   int myid;
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);

   int nlen = 5 + rand() % 1000;
   MPI_Allreduce(MPI_IN_PLACE, &nlen, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

   Array<long long> ids(nlen);
   Vector vals(nlen);
   vals.Randomize(myid+1);

   // Force minimum values based on the identifier for deterministic behavior
   // on rank 0 and randomize the identifier on other ranks.
   if (myid == 0)
   {
      for (int i = 0; i < nlen; i++)
      {
         ids[i] = i+1;
         vals(i) = -ids[i];
      }
   }
   else
   {
      for (int i = 0; i < nlen; i++)
      {
         int num = rand() % nlen + 1;
         ids[i] = num;
      }
   }

   // Test GSOp::MIN
   GSOPGSLIB gs = GSOPGSLIB(MPI_COMM_WORLD, ids);
   gs.GS(vals, GSOPGSLIB::GSOp::MIN);

   // Check for minimum value
   for (int i = 0; i < nlen; i++)
   {
      int id = ids[i];
      REQUIRE(vals(i) == -1.0*id);
   }

   // Test GSOp::ADD
   // Set all values to 0 except on rank 0, and then add them.
   if (myid != 0) { vals = 0.0; }
   gs.GS(vals, GSOPGSLIB::GSOp::ADD);

   // Check for added value to match what was originally set on rank 0.
   for (int i = 0; i < nlen; i++)
   {
      int id = ids[i];
      REQUIRE(vals(i) == -1.0*id);
   }

   // Test GSOp::MUL
   // Randomize values on all ranks except rank 0 such that they are positive.
   if (myid != 0) { vals.Randomize(); }
   gs.GS(vals, GSOPGSLIB::GSOp::MUL);

   // Check for multiplied values to be negative
   for (int i = 0; i < nlen; i++)
   {
      REQUIRE(vals(i) < 0);
   }
}
#endif // MFEM_USE_MPI

} //namespace_gslib
#endif
