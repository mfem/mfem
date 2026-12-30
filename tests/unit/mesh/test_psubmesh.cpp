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
#include "mesh_test_utils.hpp"

#include <map>

using namespace mfem;

#ifdef MFEM_USE_MPI

namespace ParSubMeshTests
{

void CHECK_GLOBAL_NORM(Vector &v, bool small = true)
{
   real_t norm_local = v.Norml2(), norm_global = 0.0;
   MPI_Allreduce(&norm_local, &norm_global, 1, MPITypeMap<real_t>::mpi_type,
                 MPI_SUM, MPI_COMM_WORLD);
#ifdef MFEM_USE_SINGLE
   constexpr real_t tol = 1e-4;
#else
   constexpr real_t tol = 1e-8;
#endif
   if (small)
   {
      REQUIRE(norm_global < tol);
   }
   else
   {
      REQUIRE(norm_global > tol);
   }
}

real_t TransferTestCoefficient(const Vector &coords)
{
   const real_t x = coords(0);
   const real_t y = coords(1);
   const real_t z = coords.Size() == 3 ? coords(2) : 0.0;
   return 0.02 * sin(y * 5.0 * M_PI)
          + 0.03 * sin(x * 5.0 * M_PI)
          + 0.05 * sin(z * 5.0 * M_PI);
}

void TransferTestVectorCoefficient(const Vector &coords, Vector &v)
{
   const int dim = coords.Size();
   const real_t x = coords(0);
   const real_t y = coords(1);
   const real_t z = dim == 3 ? coords(2) : 0.0;
   v.SetSize(dim);
   v(0) = 0.02 * sin(y * 3.0 * M_PI)
          + 0.03 * sin(x * 2.0 * M_PI)
          + 0.05 * sin(z * 4.0 * M_PI);
   v(1) = 0.02 * sin(z * 3.0 * M_PI)
          + 0.03 * sin(y * 2.0 * M_PI)
          + 0.05 * sin(x * 4.0 * M_PI);
   if (dim == 3)
   {
      v(2) = 0.02 * sin(x * 3.0 * M_PI)
             + 0.03 * sin(y * 2.0 * M_PI)
             + 0.05 * sin(z * 4.0 * M_PI);
   }
}

FiniteElementCollection *create_surf_fec(FECType fectype, int p, int dim)
{
   switch (fectype)
   {
      case FECType::H1:
         return new H1_FECollection(p, dim);
      case FECType::ND:
         return new ND_FECollection(p, dim);
      case FECType::RT:
         return new L2_FECollection(p - 1, dim, BasisType::GaussLegendre,
                                    FiniteElement::INTEGRAL);
      case FECType::L2:
         return new L2_FECollection(p, dim, BasisType::GaussLobatto);
   }

   return nullptr;
}
class SurfaceNormalCoef : public VectorCoefficient
{
public:
   SurfaceNormalCoef(int dim) : VectorCoefficient(dim) {}

   using VectorCoefficient::Eval;

   void Eval(Vector &V, ElementTransformation &T,
             const IntegrationPoint &ip) override
   {
      V.SetSize(vdim);
      CalcOrtho(T.Jacobian(), V);
      V /= V.Norml2();
   }

};

void multidomain_test_2d(FECType fec_type)
{
   constexpr int dim = 2;
   const int p = 2;
   real_t Hy = 1.0;
   Mesh serial_parent_mesh = Mesh::MakeCartesian2D(5, 5,
                                                   Element::QUADRILATERAL,
                                                   true, 1.0, Hy,
                                                   false);

   for (int i = 0; i < serial_parent_mesh.GetNBE(); i++)
   {
      Element *el = serial_parent_mesh.GetBdrElement(i);
      el->SetAttribute(1);

      Array<int> vertices;
      el->GetVertices(vertices);

      bool all_vtx_inside = true;
      for (int j = 0; j < vertices.Size(); j++)
      {
         if (serial_parent_mesh.GetVertex(vertices[j])[1] < 1.0)
         {
            all_vtx_inside = false;
         }
      }
      if (all_vtx_inside)
      {
         el->SetAttribute(2);
      }
   }
   for (int i = 0; i < serial_parent_mesh.GetNE(); i++)
   {
      Element *el = serial_parent_mesh.GetElement(i);
      el->SetAttribute(1);

      Array<int> vertices;
      el->GetVertices(vertices);

      for (int j = 0; j < vertices.Size(); j++)
      {
         real_t *coords = serial_parent_mesh.GetVertex(vertices[j]);

         if (coords[0] >= 0.25 &&
             coords[0] <= 0.75 &&
             coords[1] >= 0.25 &&
             coords[1] <= 0.75)
         {
            el->SetAttribute(2);
         }
      }
   }
   serial_parent_mesh.SetAttributes();
   serial_parent_mesh.EnsureNodes();
   serial_parent_mesh.SetCurvature(p);

   auto node_movement_coeff = VectorFunctionCoefficient(
                                 serial_parent_mesh.Dimension(),
                                 [](const Vector &coords, Vector &u)
   {
      real_t x = coords(0);
      real_t y = coords(1);

      u(0) = x;
      u(1) = y + 0.05 * sin(x * 2.0 * M_PI);
   });

   serial_parent_mesh.Transform(node_movement_coeff);

   ParMesh parent_mesh(MPI_COMM_WORLD, serial_parent_mesh);

   Array<int> domain1(1);
   domain1[0] = 1;

   Array<int> boundary1(1);
   boundary1[0] = 2;

   auto domain_submesh = ParSubMesh::CreateFromDomain(parent_mesh,
                                                      domain1);

   auto boundary_submesh = ParSubMesh::CreateFromBoundary(parent_mesh,
                                                          boundary1);

   FiniteElementCollection *fec = create_fec(fec_type, p,
                                             parent_mesh.Dimension());

   ParFiniteElementSpace parent_fes(&parent_mesh, fec);
   ParGridFunction parent_gf(&parent_fes);
   ParGridFunction parent_gf_ex(&parent_fes);

   ParFiniteElementSpace domain1_fes(&domain_submesh, fec);
   ParGridFunction domain1_gf(&domain1_fes);
   ParGridFunction domain1_gf_ex(&domain1_fes);

   FiniteElementCollection *surface_fec =
      create_surf_fec(fec_type, p, boundary_submesh.Dimension());
   ParFiniteElementSpace boundary1_fes(&boundary_submesh, surface_fec);
   ParGridFunction boundary1_gf(&boundary1_fes);
   ParGridFunction boundary1_gf_ex(&boundary1_fes);

   auto coeff = FunctionCoefficient([](const Vector &coords)
   {
      real_t x = coords(0);
      real_t y = coords(1);
      return y + 0.05 * sin(x * 2.0 * M_PI);
   });

   auto vcoeff = VectorFunctionCoefficient(dim, [](const Vector &coords,
                                                   Vector &V)
   {
      V.SetSize(2);
      real_t x = coords(0);
      real_t y = coords(1);

      V(0) = y + 0.05 * sin(x * 2.0 * M_PI);
      V(1) = x + 0.05 * sin(y * 2.0 * M_PI);
   });

   SurfaceNormalCoef normalcoeff(dim);
   InnerProductCoefficient nvcoeff(normalcoeff, vcoeff);

   if (fec_type == FECType::H1 || fec_type == FECType::L2)
   {
      parent_gf.ProjectCoefficient(coeff);
      parent_gf_ex.ProjectCoefficient(coeff);
      domain1_gf_ex.ProjectCoefficient(coeff);
      boundary1_gf_ex.ProjectCoefficient(coeff);
   }
   else if (fec_type == FECType::ND)
   {
      parent_gf.ProjectCoefficient(vcoeff);
      parent_gf_ex.ProjectCoefficient(vcoeff);
      domain1_gf_ex.ProjectCoefficient(vcoeff);
      boundary1_gf_ex.ProjectCoefficient(vcoeff);
   }
   else
   {
      parent_gf.ProjectCoefficient(vcoeff);
      parent_gf_ex.ProjectCoefficient(vcoeff);
      domain1_gf_ex.ProjectCoefficient(vcoeff);
      boundary1_gf_ex.ProjectCoefficient(nvcoeff);
   }

   Vector tmp;


   SECTION("ParentToSubMesh")
   {
      SECTION("Volume to matching volume")
      {
         ParSubMesh::Transfer(parent_gf, domain1_gf);
         tmp = domain1_gf_ex;
         tmp -= domain1_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
      SECTION("Volume to matching surface")
      {
         ParSubMesh::Transfer(parent_gf, boundary1_gf);
         tmp = boundary1_gf_ex;
         tmp -= boundary1_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
   }
   SECTION("SubMeshToParent")
   {
      SECTION("Volume to matching volume")
      {
         if (fec_type == FECType::H1 || fec_type == FECType::L2)
         {
            parent_gf.ProjectCoefficient(coeff);
            domain1_gf.ProjectCoefficient(coeff);
         }
         else
         {
            parent_gf.ProjectCoefficient(vcoeff);
            domain1_gf.ProjectCoefficient(vcoeff);
         }
         ParSubMesh::Transfer(domain1_gf, parent_gf);
         tmp = parent_gf_ex;
         tmp -= parent_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
      SECTION("Surface to matching surface in volume")
      {
         if (fec_type == FECType::H1 || fec_type == FECType::L2)
         {
            boundary1_gf.ProjectCoefficient(coeff);
         }
         else if (fec_type == FECType::ND)
         {
            boundary1_gf.ProjectCoefficient(vcoeff);
         }
         else
         {
            boundary1_gf.ProjectCoefficient(nvcoeff);
         }
         ParSubMesh::Transfer(boundary1_gf, parent_gf);
         tmp = parent_gf_ex;
         tmp -= parent_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
   }
   delete surface_fec;
   delete fec;
}

void multidomain_test_3d(FECType fec_type)
{
   constexpr int dim = 3;
   const int p = 2;
   // Circle: sideset 1
   // Domain boundary: sideset 2
   Mesh *serial_parent_mesh = new
   Mesh("../../miniapps/multidomain/multidomain-hex.mesh");
   ParMesh parent_mesh(MPI_COMM_WORLD, *serial_parent_mesh);
   delete serial_parent_mesh;

   Array<int> cylinder_domain_attributes(1);
   cylinder_domain_attributes[0] = 1;

   Array<int> outer_domain_attributes(1);
   outer_domain_attributes[0] = 2;

   Array<int> cylinder_surface_attributes(1);
   cylinder_surface_attributes[0] = 9;

   auto cylinder_submesh =
      ParSubMesh::CreateFromDomain(parent_mesh, cylinder_domain_attributes);

   auto outer_submesh =
      ParSubMesh::CreateFromDomain(parent_mesh, outer_domain_attributes);

   auto cylinder_surface_submesh =
      ParSubMesh::CreateFromBoundary(parent_mesh, cylinder_surface_attributes);

   Array<int> cylinder_cyl_surf_marker(cylinder_submesh.bdr_attributes.Max());
   cylinder_cyl_surf_marker = 0;
   cylinder_cyl_surf_marker[8] = 1;

   Array<int> outer_cyl_surf_marker(outer_submesh.bdr_attributes.Max());
   outer_cyl_surf_marker = 0;
   outer_cyl_surf_marker[8] = 1;

   int num_local_be = cylinder_surface_submesh.GetNBE();
   int num_global_be = 0;
   MPI_Allreduce(&num_local_be, &num_global_be, 1, MPI_INT, MPI_SUM,
                 MPI_COMM_WORLD);
   REQUIRE(num_global_be == 16);
   REQUIRE(cylinder_surface_submesh.bdr_attributes[0] ==
           parent_mesh.bdr_attributes.Max() + 1);

   FiniteElementCollection *fec = create_fec(fec_type, p,
                                             parent_mesh.Dimension());

   ParFiniteElementSpace parent_fes(&parent_mesh, fec);
   ParGridFunction parent_gf(&parent_fes);
   ParGridFunction parent_gf_ex(&parent_fes);

   ParFiniteElementSpace cylinder_fes(&cylinder_submesh, fec);
   ParGridFunction cylinder_gf(&cylinder_fes);
   ParGridFunction cylinder_gf_ex(&cylinder_fes);

   ParFiniteElementSpace outer_fes(&outer_submesh, fec);
   ParGridFunction outer_gf(&outer_fes);
   ParGridFunction outer_gf_ex(&outer_fes);

   FiniteElementCollection *surface_fec =
      create_surf_fec(fec_type, p, cylinder_surface_submesh.Dimension());
   ParFiniteElementSpace cylinder_surface_fes(&cylinder_surface_submesh,
                                              surface_fec);
   ParGridFunction cylinder_surface_gf(&cylinder_surface_fes);
   ParGridFunction cylinder_surface_gf_ex(&cylinder_surface_fes);

   auto coeff = FunctionCoefficient([](const Vector &coords)
   {
      real_t x = coords(0);
      real_t y = coords(1);
      real_t z = coords(2);
      return y + 0.05 * sin(x * 2.0 * M_PI) + z;
   });

   auto vcoeff = VectorFunctionCoefficient(dim, [](const Vector &coords,
                                                   Vector &V)
   {
      V.SetSize(3);
      real_t x = coords(0);
      real_t y = coords(1);
      real_t z = coords(2);

      V(0) = y + 0.05 * sin(x * 2.0 * M_PI) + z;
      V(1) = z + 0.05 * sin(y * 2.0 * M_PI) + x;
      V(2) = x + 0.05 * sin(z * 2.0 * M_PI) + y;
   });

   auto vzerocoeff = VectorFunctionCoefficient(dim, [](const Vector &,
                                                       Vector &V)
   {
      V.SetSize(3);
      V = 0.0;
   });

   SurfaceNormalCoef normalcoeff(dim);
   InnerProductCoefficient nvcoeff(normalcoeff, vcoeff);

   if (fec_type == FECType::H1 || fec_type == FECType::L2)
   {
      parent_gf.ProjectCoefficient(coeff);
      parent_gf_ex.ProjectCoefficient(coeff);
      cylinder_gf_ex.ProjectCoefficient(coeff);
      cylinder_surface_gf_ex.ProjectCoefficient(coeff);
      outer_gf_ex.ProjectCoefficient(coeff);
   }
   else if (fec_type == FECType::ND)
   {
      parent_gf.ProjectCoefficient(vcoeff);
      parent_gf_ex.ProjectCoefficient(vcoeff);
      cylinder_gf_ex.ProjectCoefficient(vcoeff);
      cylinder_surface_gf_ex.ProjectCoefficient(vcoeff);
      outer_gf_ex.ProjectCoefficient(vcoeff);
   }
   else
   {
      parent_gf.ProjectCoefficient(vcoeff);
      parent_gf_ex.ProjectCoefficient(vcoeff);
      cylinder_gf_ex.ProjectCoefficient(vcoeff);
      cylinder_surface_gf_ex.ProjectCoefficient(nvcoeff);
      outer_gf_ex.ProjectCoefficient(vcoeff);
   }

   Vector tmp;

   SECTION("ParentToSubMesh")
   {
      SECTION("Volume to matching volume")
      {
         ParSubMesh::Transfer(parent_gf, cylinder_gf);
         tmp = cylinder_gf_ex;
         tmp -= cylinder_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
      SECTION("Volume to matching surface")
      {
         ParSubMesh::Transfer(parent_gf, cylinder_surface_gf);
         tmp = cylinder_surface_gf_ex;
         tmp -= cylinder_surface_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
   }
   SECTION("SubMeshToParent")
   {
      SECTION("Volume to matching volume")
      {
         if (fec_type == FECType::H1 || fec_type == FECType::L2)
         {
            parent_gf.ProjectCoefficient(coeff);
            cylinder_gf.ProjectCoefficient(coeff);
         }
         else
         {
            parent_gf.ProjectCoefficient(vcoeff);
            cylinder_gf.ProjectCoefficient(vcoeff);
         }
         ParSubMesh::Transfer(cylinder_gf, parent_gf);
         tmp = parent_gf_ex;
         tmp -= parent_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
      SECTION("Volume to matching volume")
      {
         if (fec_type == FECType::H1 || fec_type == FECType::L2)
         {
            outer_gf.ProjectCoefficient(coeff);
         }
         else
         {
            outer_gf.ProjectCoefficient(vcoeff);
         }
         ParSubMesh::Transfer(outer_gf, parent_gf);
         tmp = parent_gf_ex;
         tmp -= parent_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
      SECTION("Surface to matching surface in volume")
      {
         if (fec_type == FECType::H1 || fec_type == FECType::L2)
         {
            cylinder_surface_gf.ProjectCoefficient(coeff);
         }
         else if (fec_type == FECType::ND)
         {
            cylinder_surface_gf.ProjectCoefficient(vcoeff);
         }
         else
         {
            cylinder_surface_gf.ProjectCoefficient(nvcoeff);
         }
         ParSubMesh::Transfer(cylinder_surface_gf, parent_gf);
         tmp = parent_gf_ex;
         tmp -= parent_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
   }
   SECTION("SubMeshToSubMesh")
   {
      SECTION("Volume to matching volume")
      {
         if (fec_type == FECType::H1 || fec_type == FECType::L2)
         {
            cylinder_gf.ProjectCoefficient(coeff);
            outer_gf.ProjectCoefficient(coeff);
            outer_gf_ex.ProjectCoefficient(coeff);
         }
         else
         {
            cylinder_gf.ProjectCoefficient(vcoeff);
            outer_gf.ProjectCoefficient(vcoeff);
            if (fec_type == FECType::RT)
            {
               outer_gf.ProjectBdrCoefficientNormal(vzerocoeff, outer_cyl_surf_marker);
            }
            else
            {
               outer_gf.ProjectBdrCoefficientTangent(vzerocoeff, outer_cyl_surf_marker);
            }
            outer_gf_ex.ProjectCoefficient(vcoeff);
         }
         ParSubMesh::Transfer(cylinder_gf, outer_gf);
         tmp = outer_gf_ex;
         tmp -= outer_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
      SECTION("Volume to matching volume (reversed)")
      {
         if (fec_type == FECType::H1 || fec_type == FECType::L2)
         {
            cylinder_gf.ProjectCoefficient(coeff);
            outer_gf.ProjectCoefficient(coeff);
            outer_gf_ex.ProjectCoefficient(coeff);
         }
         else
         {
            outer_gf.ProjectCoefficient(vcoeff);
            cylinder_gf.ProjectCoefficient(vcoeff);
            if (fec_type == FECType::RT)
            {
               cylinder_gf.ProjectBdrCoefficientNormal(vzerocoeff, cylinder_cyl_surf_marker);
            }
            else
            {
               cylinder_gf.ProjectBdrCoefficientTangent(vzerocoeff, cylinder_cyl_surf_marker);
            }
            cylinder_gf_ex.ProjectCoefficient(vcoeff);
         }
         ParSubMesh::Transfer(outer_gf, cylinder_gf);
         tmp = cylinder_gf_ex;
         tmp -= cylinder_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
      SECTION("Volume to matching surface on volume")
      {
         if (fec_type == FECType::H1 || fec_type == FECType::L2)
         {
            cylinder_gf.ProjectCoefficient(coeff);
            outer_gf.ProjectCoefficient(coeff);
            cylinder_gf_ex.ProjectCoefficient(coeff);
         }
         else
         {
            cylinder_gf.ProjectCoefficient(vcoeff);
            outer_gf.ProjectCoefficient(vcoeff);
            cylinder_gf_ex.ProjectCoefficient(vcoeff);
         }
         ParSubMesh::Transfer(outer_gf, cylinder_gf);
         tmp = cylinder_gf_ex;
         tmp -= cylinder_gf;
         CHECK_GLOBAL_NORM(tmp);
      }

      SECTION("Volume to matching surface")
      {
         if (fec_type == FECType::H1 || fec_type == FECType::L2)
         {
            cylinder_gf.ProjectCoefficient(coeff);
            cylinder_surface_gf_ex.ProjectCoefficient(coeff);
         }
         else if (fec_type == FECType::ND)
         {
            cylinder_gf.ProjectCoefficient(vcoeff);
            cylinder_surface_gf_ex.ProjectCoefficient(vcoeff);
         }
         else
         {
            cylinder_gf.ProjectCoefficient(vcoeff);
            cylinder_surface_gf_ex.ProjectCoefficient(nvcoeff);
         }
         ParSubMesh::Transfer(cylinder_gf, cylinder_surface_gf);
         tmp = cylinder_surface_gf_ex;
         tmp -= cylinder_surface_gf;
         CHECK_GLOBAL_NORM(tmp);
      }
   }
   delete surface_fec;
   delete fec;
}

TEST_CASE("ParSubMesh", "[Parallel],[SubMesh]")
{
   auto fec_type = GENERATE(FECType::H1, FECType::ND, FECType::RT, FECType::L2);
   multidomain_test_2d(fec_type);
   multidomain_test_3d(fec_type);
}

Array<int> count_be(ParMesh &mesh)
{
   const int bdr_max = mesh.bdr_attributes.Size() > 0 ?
                       mesh.bdr_attributes.Max() : 6;

   Array<int> counts(bdr_max + 1);
   counts = 0;

   for (int i=0; i<mesh.GetNBE(); i++)
   {
      counts[mesh.GetBdrAttribute(i)]++;
   }

   Array<int> glb_counts(bdr_max + 1);
   glb_counts = 0;
   MPI_Reduce(counts, glb_counts, bdr_max + 1,
              MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

   return glb_counts;
}

TEST_CASE("ParSubMesh Interior Boundaries", "[Parallel],[SubMesh]")
{
   // whether to NC refine the attribute 1 elements
   auto make_nc = GENERATE(false, true);
   int num_procs = Mpi::WorldSize();
   Mesh serial_mesh = Mesh::MakeCartesian3D(num_procs, num_procs, 1,
                                            Element::HEXAHEDRON,
                                            1.0, 1.0, 0.1, false);

   // Assign alternating element attributes to each element to create a
   // checkerboard pattern
   for (int i=0; i < serial_mesh.GetNE(); i++)
   {
      int attr = (i + (1 + num_procs % 2) * (i / num_procs)) % 2 + 1;
      serial_mesh.SetAttribute(i, attr);
   }
   int bdr_max = serial_mesh.bdr_attributes.Max();

   // Label all interior faces as boundary elements
   Array<int> v(4);
   for (int i=0; i < serial_mesh.GetNumFaces(); i++)
   {
      if (serial_mesh.FaceIsInterior(i))
      {
         serial_mesh.GetFaceVertices(i, v);
         serial_mesh.AddBdrQuad(v, bdr_max + i + 1);
      }
   }
   serial_mesh.FinalizeMesh();
   serial_mesh.SetAttributes();

   // Create an intentionally bad partitioning
   Array<int> partitioning(num_procs * num_procs);
   for (int i = 0; i < num_procs * num_procs; i++)
   {
      // The following creates a shifting pattern where neighboring elements are
      // never owned by the same processor
      partitioning[i] = (2 * num_procs - 1 - (i % num_procs) -
                         i / num_procs) % num_procs;
   }
   if (make_nc)
   {
      serial_mesh.EnsureNCMesh(true);
   }
   ParMesh parent_mesh(MPI_COMM_WORLD, serial_mesh, partitioning);

   if (make_nc)
   {
      // Refine after partitioning so that the checkerboard pattern persists.
      Array<int> el_to_refine;
      for (int i = 0; i < parent_mesh.GetNE(); i++)
      {
         if (parent_mesh.GetAttribute(i) == 1)
         {
            el_to_refine.Append(i);
         }
      }
      parent_mesh.GeneralRefinement(el_to_refine);
   }

   // Create a pair of domain-based sub meshes
   Array<int> domain1(1);
   domain1[0] = 1;
   Array<int> domain2(1);
   domain2[0] = 2;

   auto domain1_submesh = ParSubMesh::CreateFromDomain(parent_mesh,
                                                       domain1);
   auto domain2_submesh = ParSubMesh::CreateFromDomain(parent_mesh,
                                                       domain2);

   // Create histograms of boundary attributes in each sub-domain
   auto be1 = count_be(domain1_submesh);
   auto be2 = count_be(domain2_submesh);
   REQUIRE(((be1.Size() >= 7) && (be2.Size() >= 7)));

   // Only the root process has valid histograms
   if (Mpi::Root())
   {
      // Verify that all exterior boundary elements were accounted for. If an NC
      // refine has occurred, there will be extra faces on half the checkerboard
      const int num_top_refined = make_nc ? (num_procs/2)*(num_procs/2)
                                  + ((num_procs+1)/2)*((num_procs+1)/2) : 0;
      const int num_side_refined = make_nc ? (num_procs+1)/2 : 0;
      CHECK(be1[1] + be2[1] == num_procs * num_procs + 3 * num_top_refined);
      CHECK(be1[2] + be2[2] == num_procs + 3 * num_side_refined);
      CHECK(be1[3] + be2[3] == num_procs + 3 * num_side_refined);
      CHECK(be1[4] + be2[4] == num_procs + 3 * num_side_refined);
      CHECK(be1[5] + be2[5] == num_procs + 3 * num_side_refined);
      CHECK(be1[6] + be2[6] == num_procs * num_procs + 3 * num_top_refined);

      // Verify that all interior boundary elements of serial mesh appear
      // correct number of times in each submesh
      for (int i=0; i < serial_mesh.GetNumFaces(); i++)
      {
         if (serial_mesh.FaceIsInterior(i))
         {
            const int attr = bdr_max + i + 1;
            REQUIRE(attr < be1.Size());
            REQUIRE(attr < be2.Size());
            CAPTURE(make_nc, i, attr, bdr_max, be1[attr], be2[attr]);
            CHECK(be1[attr] == (make_nc ? 4 : 1));
            CHECK(be2[attr] == 1);
         }
      }
   }
}

TEST_CASE("Non-Contiguous ParSubMesh Transfers", "[Parallel],[SubMesh]")
{
   constexpr int order = 3; // Produce multiple DoFs per edge and face.
   const int dim = GENERATE(2, 3);
   const auto fec_type = GENERATE(FECType::H1, FECType::ND,
                                  FECType::RT, FECType::L2);
   const int refinement_mode = GENERATE(0, 1, 2, 3);
   const bool nc_submesh = refinement_mode == 3;
   const int refinement_attribute =
      refinement_mode == 0 ? 0 : (refinement_mode == 2 ? 2 : 1);

   // Construct and distribute the checkerboard parent mesh. Use the smallest
   // side length of at least three that is divisible by the rank count. This
   // prevents round-robin element ownership from aliasing with checkerboard
   // parity in the usual complementary submesh split (in particular, with
   // two ranks).
   const int num_ranks = Mpi::WorldSize();
   const int side_length = num_ranks * ((3 + num_ranks - 1) / num_ranks);
   Mesh serial_mesh = CheckerboardMesh(dim, side_length);
   if (refinement_attribute != 0)
   {
      serial_mesh.EnsureNCMesh(true);
   }
   Array<int> partitioning(serial_mesh.GetNE());
   for (int el = 0; el < partitioning.Size(); el++)
   {
      partitioning[el] = el % Mpi::WorldSize();
   }
   ParMesh mesh(MPI_COMM_WORLD, serial_mesh, partitioning);
   if (refinement_attribute != 0)
   {
      // Refine one checkerboard region after partitioning. Modes 1 and 2
      // introduce hanging interfaces only at the boundary between the two test
      // submeshes. Mode 3 selects attributes 1 and 2 in the first submesh, so
      // these interfaces are internal to that submesh as well as NC in the
      // parent.
      Array<int> elements_to_refine;
      for (int el = 0; el < mesh.GetNE(); el++)
      {
         if (mesh.GetAttribute(el) == refinement_attribute)
         {
            elements_to_refine.Append(el);
         }
      }
      mesh.GeneralRefinement(elements_to_refine);
   }

   CAPTURE(dim);
   CAPTURE(fec_type);
   CAPTURE(refinement_mode);
   CAPTURE(refinement_attribute);

   // The usual pair separates checkerboard corners from their neighbors. For
   // mode 3, include attributes 1 and 2 in the first submesh so that refining
   // attribute 1 creates hanging interfaces within a non-contiguous submesh.
   Array<int> attr13(nc_submesh && dim == 3 ? 3 : 2);
   attr13[0] = 1;
   attr13[1] = nc_submesh ? 2 : 3;
   if (nc_submesh && dim == 3) { attr13[2] = 4; }
   ParSubMesh submesh13 = ParSubMesh::CreateFromDomain(mesh, attr13);

   // The second submesh contains the complementary checkerboard attributes.
   Array<int> attr24(nc_submesh ? 1 : dim - 1);
   attr24[0] = nc_submesh ? 3 : 2;
   if (!nc_submesh && dim == 3) { attr24[1] = 4; }
   ParSubMesh submesh24 = ParSubMesh::CreateFromDomain(mesh, attr24);
   if (!nc_submesh)
   {
      // Verify that every rank owns elements in both portions of the usual
      // checkerboard split. This avoids a rank-local transfer test that never
      // has to communicate data from one of its submeshes.
      REQUIRE(submesh13.GetNE() > 0);
      REQUIRE(submesh24.GetNE() > 0);
   }
   if (nc_submesh)
   {
      REQUIRE(mesh.Nonconforming());
      REQUIRE(submesh13.Nonconforming());
   }

   // Project a field onto the full domain
   FiniteElementCollection *fec = create_fec(fec_type, order, dim);
   ParFiniteElementSpace fes(&mesh, fec);
   ParGridFunction gf0(&fes);
   FunctionCoefficient coeff(TransferTestCoefficient);
   VectorFunctionCoefficient vcoeff(dim, TransferTestVectorCoefficient);
   if (fec_type == FECType::H1 || fec_type == FECType::L2)
   {
      gf0.ProjectCoefficient(coeff);
   }
   else
   {
      gf0.ProjectCoefficient(vcoeff);
   }
   const real_t nrm = GlobalLpNorm(2.0, gf0.Norml2(), mesh.GetComm());
   REQUIRE(nrm != 0.0);

   // Transfer portion of the parent field to its submesh
   ParFiniteElementSpace fes13(&submesh13, fec);
   if (nc_submesh)
   {
      // This field space is constructed on the NC submesh, not just an NC
      // parent whose hanging interfaces lie outside the selected attributes.
      REQUIRE(fes13.Nonconforming());
   }
   ParGridFunction gf13(&fes13), gf13_ex(&fes13);
   if (fec_type == FECType::H1 || fec_type == FECType::L2)
   {
      gf13_ex.ProjectCoefficient(coeff);
   }
   else
   {
      gf13_ex.ProjectCoefficient(vcoeff);
   }
   ParSubMesh::Transfer(gf0, gf13);
   Vector tmp = gf13;
   tmp -= gf13_ex;
   REQUIRE(GlobalLpNorm(2.0, tmp.Norml2(), mesh.GetComm()) < 1e-10 * nrm);

   // Transfer complimentary portion of the parent field to its submesh
   ParFiniteElementSpace fes24(&submesh24, fec);
   ParGridFunction gf24(&fes24), gf24_ex(&fes24);
   if (fec_type == FECType::H1 || fec_type == FECType::L2)
   {
      gf24_ex.ProjectCoefficient(coeff);
   }
   else
   {
      gf24_ex.ProjectCoefficient(vcoeff);
   }
   ParSubMesh::Transfer(gf0, gf24);
   tmp = gf24;
   tmp -= gf24_ex;
   REQUIRE(GlobalLpNorm(2.0, tmp.Norml2(), mesh.GetComm()) < 1e-10 * nrm);

   // Verify each reverse transfer against a parent already holding the exact
   // field. This detects a bad write at a submesh interface directly, rather
   // than allowing the subsequent transfer of the complementary submesh to
   // overwrite it.
   ParGridFunction gf1(&fes);
   gf1 = gf0;
   ParSubMesh::Transfer(gf13, gf1);
   tmp = gf1;
   tmp -= gf0;
   CHECK(GlobalLpNorm(2.0, tmp.Norml2(), mesh.GetComm()) < 1e-10 * nrm);

   gf1 = gf0;
   ParSubMesh::Transfer(gf24, gf1);
   tmp = gf1;
   tmp -= gf0;
   CHECK(GlobalLpNorm(2.0, tmp.Norml2(), mesh.GetComm()) < 1e-10 * nrm);

   // Verify that each submesh survives an individual reverse round trip.
   gf1 = 0.0;
   ParSubMesh::Transfer(gf13, gf1);
   ParGridFunction gf13_roundtrip(&fes13);
   ParSubMesh::Transfer(gf1, gf13_roundtrip);
   tmp = gf13_roundtrip;
   tmp -= gf13_ex;
   REQUIRE(GlobalLpNorm(2.0, tmp.Norml2(), mesh.GetComm()) < 1e-10 * nrm);

   gf1 = 0.0;
   ParSubMesh::Transfer(gf24, gf1);
   ParGridFunction gf24_roundtrip(&fes24);
   ParSubMesh::Transfer(gf1, gf24_roundtrip);
   tmp = gf24_roundtrip;
   tmp -= gf24_ex;
   REQUIRE(GlobalLpNorm(2.0, tmp.Norml2(), mesh.GetComm()) < 1e-10 * nrm);

   // Create a target field on the full domain
   gf1 = 0.0;

   // Transfer both portions and compare to original field
   ParSubMesh::Transfer(gf13, gf1);
   ParSubMesh::Transfer(gf24, gf1);
   gf1 -= gf0;
   REQUIRE(GlobalLpNorm(2.0, gf1.Norml2(), mesh.GetComm()) < 1e-10 * nrm);

   // Transfer both portions in the opposite order and compare to original field
   gf1 = 0.0;
   ParSubMesh::Transfer(gf24, gf1);
   ParSubMesh::Transfer(gf13, gf1);
   gf1 -= gf0;
   REQUIRE(GlobalLpNorm(2.0, gf1.Norml2(), mesh.GetComm()) < 1e-10 * nrm);

   delete fec;
}

TEST_CASE("RT LOR ParSubMesh transfer", "[Parallel],[SubMesh],[LOR]")
{
   constexpr int dim = 3;
   Mesh serial_mesh = Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON,
                                            1.0, 1.0, 1.0, false);
   for (int e = 0; e < serial_mesh.GetNE(); e++)
   {
      Vector center;
      serial_mesh.GetElementCenter(e, center);
      serial_mesh.SetAttribute(e, center(0) < 0.5 ? 1 : 2);
   }
   serial_mesh.SetAttributes();

   ParMesh high_order_mesh(MPI_COMM_WORLD, serial_mesh);
   RT_FECollection high_order_fec(1, dim, BasisType::GaussLobatto,
                                  BasisType::IntegratedGLL);
   ParFiniteElementSpace high_order_fes(&high_order_mesh, &high_order_fec);
   ParLORDiscretization lor(high_order_fes);
   ParFiniteElementSpace &parent_fes = lor.GetParFESpace();
   ParMesh &parent_mesh = *parent_fes.GetParMesh();

   // LOR uses a copied prolongation even when its mesh has no NC interfaces.
   REQUIRE(parent_fes.Nonconforming());
   REQUIRE_FALSE(parent_mesh.Nonconforming());

   Array<int> subdomain_attributes(1);
   subdomain_attributes[0] = 1;
   ParSubMesh submesh =
      ParSubMesh::CreateFromDomain(parent_mesh, subdomain_attributes);
   ParFiniteElementSpace sub_fes(&submesh, parent_fes.FEColl());

   VectorFunctionCoefficient vcoeff(dim, TransferTestVectorCoefficient);
   ParGridFunction parent_exact(&parent_fes), parent_transferred(&parent_fes);
   ParGridFunction sub_exact(&sub_fes);
   parent_exact.ProjectCoefficient(vcoeff);
   sub_exact.ProjectCoefficient(vcoeff);

   parent_transferred = parent_exact;
   ParSubMesh::Transfer(sub_exact, parent_transferred);
   Vector difference = parent_transferred;
   difference -= parent_exact;
   CHECK_GLOBAL_NORM(difference);
}

/**
 * @brief Helper class for testing a ParNCMesh
 *
 */
struct ParNCMeshExposed : public ParNCMesh
{
   ParNCMeshExposed(const ParNCMesh &ncmesh) : ParNCMesh(ncmesh) {}
   using ParNCMesh::elements;
   using ParNCMesh::leaf_elements;
   int CountUniqueLeafElements() const
   {
      int local = 0;
      for (auto i : leaf_elements)
      {
         if (elements[i].rank == MyRank)
         {
            local++;
         }
      }
      int global = 0;
      MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_SUM, GetGlobalMPI_Comm());
      return global;
   }
};

void CheckProjectMatch(ParMesh &mesh, ParSubMesh &submesh, FECType fec_type,
                       bool check_pr = true)
{
   int p = 3;
   CAPTURE(fec_type);
   auto fec = std::unique_ptr<FiniteElementCollection>(create_fec(fec_type, p,
                                                                  mesh.Dimension()));
   auto sub_fec = std::unique_ptr<FiniteElementCollection>(create_fec(fec_type, p,
                                                                      submesh.Dimension()));

   ParFiniteElementSpace fes(&mesh, fec.get());
   ParFiniteElementSpace sub_fes(&submesh, sub_fec.get());
   ParGridFunction gf(&fes), gf_ext(&fes);
   ParGridFunction sub_gf(&sub_fes), sub_gf_ext(&sub_fes);
   FunctionCoefficient coeff(TransferTestCoefficient);
   VectorFunctionCoefficient vcoeff(mesh.SpaceDimension(),
                                    TransferTestVectorCoefficient);

   if (fec_type == FECType::H1 || fec_type == FECType::L2)
   {
      gf.ProjectCoefficient(coeff);
      sub_gf.ProjectCoefficient(coeff);
   }
   else
   {
      gf.ProjectCoefficient(vcoeff);
      sub_gf.ProjectCoefficient(vcoeff);
   }
   gf_ext = gf;
   sub_gf_ext = sub_gf;

   SECTION("ParentToSubMesh")
   {
      // Direct transfer should be identical
      ParSubMesh::Transfer(gf, sub_gf);
      auto tmp = sub_gf_ext;
      tmp -= sub_gf;
      CHECK_GLOBAL_NORM(tmp);
   }
   SECTION("SubMeshToParent")
   {
      // The parent is initialized with the exact field so that the transfer
      // only needs to overwrite the portion represented by the submesh.
      ParSubMesh::Transfer(sub_gf, gf);
      Vector tmp = gf_ext;
      tmp -= gf;
      CHECK_GLOBAL_NORM(tmp);

      // Also start from zero and transfer back to a new submesh grid function.
      // This verifies that every submesh DoF survives the reverse transfer,
      // rather than only checking that existing parent values are preserved.
      gf = 0.0;
      ParSubMesh::Transfer(sub_gf, gf);
      ParGridFunction sub_gf_roundtrip(&sub_fes);
      ParSubMesh::Transfer(gf, sub_gf_roundtrip);
      tmp = sub_gf_ext;
      tmp -= sub_gf_roundtrip;
      CHECK_GLOBAL_NORM(tmp);
   }
   SECTION("PRConstraint")
   {
      // Application of PR should be identical in mesh and submesh for an
      // external boundary.
      if (mesh.Nonconforming())
      {
         Vector tmp;
         if (const auto *P = fes.GetProlongationMatrix())
         {
            const auto *R = fes.GetRestrictionMatrix();
            tmp.SetSize(R->Height());
            R->Mult(gf, tmp);
            P->Mult(tmp, gf);
         }
         if (const auto *P = sub_fes.GetProlongationMatrix())
         {
            const auto *R = sub_fes.GetRestrictionMatrix();
            tmp.SetSize(R->Height());
            R->Mult(sub_gf_ext, tmp);
            P->Mult(tmp, sub_gf_ext);
         }
         ParSubMesh::Transfer(gf, sub_gf);
         tmp = sub_gf_ext;
         tmp -= sub_gf;
         CHECK_GLOBAL_NORM(tmp, check_pr);
      }
   }
}

TEST_CASE("VolumeParNCSubMesh", "[Parallel],[SubMesh]")
{
   bool use_tet = GENERATE(false,true);

   auto mesh = use_tet ? OrientedTriFaceMesh(1, true) : DividingPlaneMesh(false,
                                                                          true);
   mesh.EnsureNCMesh(true);
   SECTION("UniformRefinement2")
   {
      mesh.UniformRefinement();
      mesh.UniformRefinement();
      ParMesh pmesh(MPI_COMM_WORLD, mesh);
      SECTION("SingleAttribute")
      {
         Array<int> subdomain_attributes(1);
         subdomain_attributes[0] = GENERATE(range(1,2));
         auto submesh = ParSubMesh::CreateFromDomain(pmesh, subdomain_attributes);

         // Cast to an exposed variant to explore the internals.
         auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
         CHECK(pncmesh_exposed.GetNumRootElements() == 1);
         CHECK(pncmesh_exposed.CountUniqueLeafElements() == 8*8);
         for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
         {
            CheckProjectMatch(pmesh, submesh, fec_type);
         }
      }

      SECTION("UniformRefineTwoAttribute")
      {
         Array<int> subdomain_attributes(2);
         subdomain_attributes[0] = 1;
         subdomain_attributes[1] = 2;
         auto submesh = ParSubMesh::CreateFromDomain(pmesh, subdomain_attributes);

         // Cast to an exposed variant to explore the internals.
         auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
         CHECK(pncmesh_exposed.GetNumRootElements() ==
               pmesh.ncmesh->GetNumRootElements());
         CHECK(pncmesh_exposed.CountUniqueLeafElements() == 2*8*8);
         for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
         {
            CheckProjectMatch(pmesh, submesh, fec_type);
         }
      }
   }

   SECTION("Nonconformal")
   {
      mesh.UniformRefinement();
      Array<int> subdomain_attributes{GENERATE(1,2)};
      auto backwards = GENERATE(false, true);
      SECTION("ConsistentWithParent")
      {
         RefineSingleUnattachedElement(mesh, subdomain_attributes[0],
                                       mesh.bdr_attributes.Max(), backwards);
         {
            ParMesh pmesh(MPI_COMM_WORLD, mesh);
            auto submesh = ParSubMesh::CreateFromDomain(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 1);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 8 - 1 + 8);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type, true);
            }
         }
         RefineSingleUnattachedElement(mesh, subdomain_attributes[0],
                                       mesh.bdr_attributes.Max(), backwards);
         {
            ParMesh pmesh(MPI_COMM_WORLD, mesh);
            auto submesh = ParSubMesh::CreateFromDomain(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 1);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 8 - 1 + 8 - 1 + 8);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type, true);
            }
         }
      }

      SECTION("InconsistentWithParent")
      {
         RefineSingleAttachedElement(mesh, subdomain_attributes[0],
                                     mesh.bdr_attributes.Max(), backwards);
         {
            ParMesh pmesh(MPI_COMM_WORLD, mesh);
            auto submesh = ParSubMesh::CreateFromDomain(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 1);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 8 - 1 + 8);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type, false);
            }
         }
         RefineSingleAttachedElement(mesh, subdomain_attributes[0],
                                     mesh.bdr_attributes.Max(), backwards);
         {
            ParMesh pmesh(MPI_COMM_WORLD, mesh);
            auto submesh = ParSubMesh::CreateFromDomain(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 1);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 8 - 1 + 8 - 1 + 8);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type, false);
            }
         }
      }
   }
}

TEST_CASE("Boundary SubMesh of 2D ParNCMesh", "[Parallel],[SubMesh]")
{
   const auto element_type = GENERATE(Element::QUADRILATERAL,
                                      Element::TRIANGLE);
   const int n = std::max(2, Mpi::WorldSize());
   Mesh serial_parent = Mesh::MakeCartesian2D(n, n, element_type);
   serial_parent.EnsureNCMesh(true);
   serial_parent.GeneralRefinement(Array<int> {0});
   ParMesh parent(MPI_COMM_WORLD, serial_parent);

   Array<int> boundary_attributes {1};
   ParSubMesh submesh = ParSubMesh::CreateFromBoundary(parent,
                                                       boundary_attributes);

   REQUIRE(parent.Nonconforming());
   CHECK(submesh.Dimension() == 1);
   CHECK_FALSE(submesh.Nonconforming());
   int global_ne = 0;
   int local_ne = submesh.GetNE();
   MPI_Allreduce(&local_ne, &global_ne, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
   REQUIRE(global_ne > 0);

   constexpr int order = 2;
   H1_FECollection parent_fec(order, parent.Dimension());
   H1_FECollection submesh_fec(order, submesh.Dimension());
   ParFiniteElementSpace parent_fes(&parent, &parent_fec);
   ParFiniteElementSpace submesh_fes(&submesh, &submesh_fec);
   ParGridFunction parent_gf(&parent_fes), submesh_gf(&submesh_fes),
                   expected_submesh_gf(&submesh_fes);
   FunctionCoefficient coeff([](const Vector &x) { return x(0) + 2.0*x(1); });
   parent_gf.ProjectCoefficient(coeff);
   expected_submesh_gf.ProjectCoefficient(coeff);

   ParSubMesh::Transfer(parent_gf, submesh_gf);
   Vector error = submesh_gf;
   error -= expected_submesh_gf;
   CHECK_GLOBAL_NORM(error);
}

TEST_CASE("ExteriorSurfaceParNCSubMesh", "[Parallel],[SubMesh]")
{
   SECTION("Hex")
   {
      auto mesh = Mesh("../../data/ref-cube.mesh", 1, 1);
      mesh.EnsureNCMesh(true);
      SECTION("UniformRefinement2")
      {
         mesh.UniformRefinement();
         mesh.UniformRefinement();
         ParMesh pmesh(MPI_COMM_WORLD, mesh);
         SECTION("SingleAttribute")
         {
            Array<int> subdomain_attributes(1);
            subdomain_attributes[0] = GENERATE(range(1,6));
            auto submesh = ParSubMesh::CreateFromBoundary(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 1);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 4*4);
            CHECK(submesh.bdr_attributes.Size() == 1);
            CHECK(submesh.bdr_attributes[0] == mesh.bdr_attributes.Max() + 1);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type);
            }
         }

         SECTION("UniformRefineTwoAttribute")
         {
            Array<int> subdomain_attributes(2);
            subdomain_attributes[0] = GENERATE(range(1,6));
            subdomain_attributes[1] = 1 + (subdomain_attributes[0] % 6);
            auto submesh = ParSubMesh::CreateFromBoundary(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 2);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 2*4*4);
            CHECK(submesh.bdr_attributes.Size() == 1);
            CHECK(submesh.bdr_attributes[0] == mesh.bdr_attributes.Max() + 1);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type);
            }
         }
      }

      SECTION("NonconformalRefine")
      {
         Array<int> subdomain_attributes(1);
         subdomain_attributes[0] = GENERATE(range(1,6));
         mesh.UniformRefinement();
         RefineSingleAttachedElement(mesh, 1, subdomain_attributes[0], true);
         SECTION("Single")
         {
            ParMesh pmesh(MPI_COMM_WORLD, mesh);
            auto submesh = ParSubMesh::CreateFromBoundary(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 1);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 4 - 1 + 4);
            CHECK(submesh.bdr_attributes.Size() == 1);
            CHECK(submesh.bdr_attributes[0] == mesh.bdr_attributes.Max() + 1);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type);
            }

         }
         SECTION("Double")
         {
            RefineSingleAttachedElement(mesh, 1, subdomain_attributes[0], false);
            ParMesh pmesh(MPI_COMM_WORLD, mesh);
            auto submesh = ParSubMesh::CreateFromBoundary(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 1);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 4 - 1 + 4 - 1 + 4);
            CHECK(submesh.bdr_attributes.Size() == 1);
            CHECK(submesh.bdr_attributes[0] == mesh.bdr_attributes.Max() + 1);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type);
            }
         }
      }
   }

   SECTION("Tet")
   {
      auto mesh = Mesh("../../data/ref-tetrahedron.mesh");
      mesh.EnsureNCMesh(true);
      SECTION("UniformRefinement2")
      {
         mesh.UniformRefinement();
         mesh.UniformRefinement();
         ParMesh pmesh(MPI_COMM_WORLD, mesh);
         SECTION("SingleAttribute")
         {
            Array<int> subdomain_attributes(1);
            subdomain_attributes[0] = GENERATE(range(1,4));
            auto submesh = ParSubMesh::CreateFromBoundary(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 1);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 4*4);
            CHECK(submesh.bdr_attributes.Size() == 1);
            CHECK(submesh.bdr_attributes[0] == mesh.bdr_attributes.Max() + 1);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type);
            }
         }

         SECTION("UniformRefineTwoAttribute")
         {
            Array<int> subdomain_attributes(2);
            subdomain_attributes[0] = GENERATE(range(1,4));
            subdomain_attributes[1] = 1 + (subdomain_attributes[0] % 4);
            auto submesh = ParSubMesh::CreateFromBoundary(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 2);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 2*4*4);
            CHECK(submesh.bdr_attributes.Size() == 1);
            CHECK(submesh.bdr_attributes[0] == mesh.bdr_attributes.Max() + 1);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type);
            }
         }
      }

      SECTION("NonconformalRefine")
      {
         Array<int> subdomain_attributes(1);
         subdomain_attributes[0] = GENERATE(range(1,4));
         mesh.UniformRefinement();
         RefineSingleAttachedElement(mesh, 1, subdomain_attributes[0], true);
         SECTION("Single")
         {
            ParMesh pmesh(MPI_COMM_WORLD, mesh);
            auto submesh = ParSubMesh::CreateFromBoundary(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 1);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 4 - 1 + 4);
            CHECK(submesh.bdr_attributes.Size() == 1);
            CHECK(submesh.bdr_attributes[0] == mesh.bdr_attributes.Max() + 1);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type);
            }
         }
         SECTION("Double")
         {
            RefineSingleAttachedElement(mesh, 1, subdomain_attributes[0], false);
            ParMesh pmesh(MPI_COMM_WORLD, mesh);
            auto submesh = ParSubMesh::CreateFromBoundary(pmesh, subdomain_attributes);

            // Cast to an exposed variant to explore the internals.
            auto pncmesh_exposed = ParNCMeshExposed(*submesh.pncmesh);
            CHECK(pncmesh_exposed.GetNumRootElements() == 1);
            CHECK(pncmesh_exposed.CountUniqueLeafElements() == 4 - 1 + 4 - 1 + 4);
            CHECK(submesh.bdr_attributes.Size() == 1);
            CHECK(submesh.bdr_attributes[0] == mesh.bdr_attributes.Max() + 1);
            for (auto fec_type : {FECType::H1, FECType::L2, FECType::ND, FECType::RT})
            {
               CheckProjectMatch(pmesh, submesh, fec_type);
            }
         }
      }
   }


}

TEST_CASE("ParSubMesh Rotated Shared Face Orientation", "[Parallel],[SubMesh]")
{
   if (Mpi::WorldSize() < 2)
   {
      SUCCEED("Shared-face orientation requires at least two MPI ranks.");
      return;
   }

   Mesh serial_mesh = Mesh::MakeCartesian3D(4, 4, 4,
                                            Element::TETRAHEDRON);
   for (int e = 0; e < serial_mesh.GetNE(); e++)
   {
      Vector center;
      serial_mesh.GetElementCenter(e, center);
      serial_mesh.SetAttribute(e, center[0] < 0.5 ? 2 : 1);
   }
   serial_mesh.SetAttributes();

   ParMesh parent_mesh(MPI_COMM_WORLD, serial_mesh);
   Array<int> domain_attributes(1);
   domain_attributes[0] = 2;
   ParSubMesh submesh = ParSubMesh::CreateFromDomain(parent_mesh,
                                                     domain_attributes);

   // The submesh retains the same local vertex ordering as its parent faces,
   // so both meshes must report the same orientation for each shared face.
   std::map<int, int> parent_orientations;
   for (int group = 1; group < parent_mesh.GetNGroups(); group++)
   {
      for (int i = 0; i < parent_mesh.GroupNTriangles(group); i++)
      {
         int face, orientation;
         parent_mesh.GroupTriangle(group, i, face, orientation);
         parent_orientations[face] = orientation;
      }
   }

   int local_missing_or_wrong = 0;
   int local_rotated = 0;
   for (int group = 1; group < submesh.GetNGroups(); group++)
   {
      for (int i = 0; i < submesh.GroupNTriangles(group); i++)
      {
         int face, orientation;
         submesh.GroupTriangle(group, i, face, orientation);
         const int parent_face = submesh.GetParentFaceIDMap()[face];
         const auto parent_orientation = parent_orientations.find(parent_face);
         if (parent_orientation == parent_orientations.end())
         {
            local_missing_or_wrong++;
         }
         else
         {
            local_missing_or_wrong += orientation != parent_orientation->second;
            local_rotated += parent_orientation->second == 2 ||
                             parent_orientation->second == 4;
         }
      }
   }

   int global_missing_or_wrong = 0;
   int global_rotated = 0;
   MPI_Allreduce(&local_missing_or_wrong, &global_missing_or_wrong, 1, MPI_INT,
                 MPI_SUM, MPI_COMM_WORLD);
   MPI_Allreduce(&local_rotated, &global_rotated, 1, MPI_INT, MPI_SUM,
                 MPI_COMM_WORLD);
   CHECK(global_missing_or_wrong == 0);
   // This lower bound is specific to the Cartesian tetrahedral split used by
   // this test. Another mesh generator may produce no rotated shared faces,
   // so this is not a general invariant of ParSubMesh.
   CHECK(global_rotated > 0);
}


} // namespace ParSubMeshTests

#endif // MFEM_USE_MPI
