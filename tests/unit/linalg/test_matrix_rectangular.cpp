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

namespace mfem
{

real_t f1(const Vector &x)
{
   real_t r = pow(x(0),2);
   if (x.Size() >= 2) { r += pow(x(1), 3); }
   if (x.Size() >= 3) { r += pow(x(2), 4); }
   return r;
}

void gradf1(const Vector &x, Vector &u)
{
   u(0) = 2*x(0);
   if (x.Size() >= 2) { u(1) = 3*pow(x(1), 2); }
   if (x.Size() >= 3) { u(2) = 4*pow(x(2), 3); }
}

Mesh create2x2MeshWithBoundaryAttributes()
{
   Mesh mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL, 0, 1.0, 1.0);
   for (int i = 0; i < mesh.GetNE(); i++)
   {
      Element *el = mesh.GetElement(i);
      Array<int> vertices;
      el->GetVertices(vertices);

      real_t xavg = 0.0;
      for (int j = 0; j < vertices.Size(); j++)
      {
         xavg += mesh.GetVertex(vertices[j])[0];
      }
      xavg /= vertices.Size();
      el->SetAttribute((xavg < 0.5) ? 1 : 2);
   }

   mesh.bdr_attributes.SetSize(mesh.GetNBE());
   for (int i = 0; i < mesh.GetNBE(); i++)
   {
      mesh.GetBdrElement(i)->SetAttribute(i + 1);
      mesh.bdr_attributes[i] = i + 1;
   }
   mesh.SetAttributes(true, true);
   return mesh;
}

TEST_CASE("MixedBilinearFormSubMeshTrial", "[FormRectangularSystemMatrix]")
{
   Mesh mesh = create2x2MeshWithBoundaryAttributes();

   Array<int> subdomain_attributes(1);
   subdomain_attributes[0] = 2;
   auto submesh = SubMesh::CreateFromDomain(mesh, subdomain_attributes);

   const int dim = mesh.Dimension();
   const int order = 2;

   H1_FECollection fec(order, dim);
   FiniteElementSpace submesh_fes(&submesh, &fec);
   FiniteElementSpace trial_fes(&mesh, &fec);
   FiniteElementSpace test_fes(&mesh, &fec);

   FunctionCoefficient xcoeff([](const Vector &x)
   {
      return 1.0 + 2.0 * x(0) - x(1);
   });

   GridFunction submesh_trial_gf(&submesh_fes);
   submesh_trial_gf.ProjectCoefficient(xcoeff);

   GridFunction parent_trial_gf(&trial_fes);
   parent_trial_gf = 0.0;
   SubMesh::Transfer(submesh_trial_gf, parent_trial_gf);

   ConstantCoefficient one(1.0);

   MixedBilinearForm submesh_trial_form(&submesh_fes, &test_fes);
   submesh_trial_form.AddDomainIntegrator(new MassIntegrator(one));
   submesh_trial_form.Assemble();
   submesh_trial_form.Finalize();

   MixedBilinearForm submesh_test_form(&trial_fes, &submesh_fes);
   submesh_test_form.AddDomainIntegrator(new MassIntegrator(one));
   submesh_test_form.Assemble();
   submesh_test_form.Finalize();

   Array<int> attr_marker(mesh.attributes.Max());
   attr_marker = 0;
   attr_marker[1] = 1;

   MixedBilinearForm reference_form(&trial_fes, &test_fes);
   reference_form.AddDomainIntegrator(new MassIntegrator(one), attr_marker);
   reference_form.Assemble();
   reference_form.Finalize();

   Vector submesh_trial_result(test_fes.GetVSize());
   Vector submesh_test_result(test_fes.GetVSize());
   Vector reference_result(test_fes.GetVSize());

   submesh_trial_form.Mult(submesh_trial_gf, submesh_trial_result);
   submesh_test_form.MultTranspose(submesh_trial_gf, submesh_test_result);
   reference_form.Mult(parent_trial_gf, reference_result);

   REQUIRE(submesh_trial_result.Norml2() > 1e-3);
   REQUIRE(submesh_test_result.Norml2() > 1e-3);
   submesh_trial_result -= reference_result;
   submesh_test_result -= reference_result;
   REQUIRE(submesh_trial_result.Norml2() == MFEM_Approx(0.0));
   REQUIRE(submesh_test_result.Norml2() == MFEM_Approx(0.0));
}

TEST_CASE("MixedBilinearFormSubMeshTrialBoundary",
          "[FormRectangularSystemMatrix]")
{
   Mesh mesh = create2x2MeshWithBoundaryAttributes();

   Array<int> subdomain_attributes(1);
   subdomain_attributes[0] = 2;
   auto submesh = SubMesh::CreateFromDomain(mesh, subdomain_attributes);

   const int dim = mesh.Dimension();
   const int order = 2;

   H1_FECollection fec(order, dim);
   FiniteElementSpace submesh_fes(&submesh, &fec);
   FiniteElementSpace trial_fes(&mesh, &fec);
   FiniteElementSpace test_fes(&mesh, &fec);

   FunctionCoefficient xcoeff([](const Vector &x)
   {
      return 1.0 + 2.0 * x(0) - x(1);
   });

   GridFunction submesh_trial_gf(&submesh_fes);
   submesh_trial_gf.ProjectCoefficient(xcoeff);

   GridFunction parent_trial_gf(&trial_fes);
   parent_trial_gf = 0.0;
   SubMesh::Transfer(submesh_trial_gf, parent_trial_gf);

   ConstantCoefficient one(1.0);

   Array<int> ref_bdr_marker(mesh.bdr_attributes.Max());
   ref_bdr_marker = 0;
   ref_bdr_marker[1] = 1;

   MixedBilinearForm submesh_trial_form(&submesh_fes, &test_fes);
   submesh_trial_form.AddBoundaryIntegrator(new BoundaryMassIntegrator(one),
                                            ref_bdr_marker);
   submesh_trial_form.Assemble();
   submesh_trial_form.Finalize();

   MixedBilinearForm submesh_test_form(&trial_fes, &submesh_fes);
   submesh_test_form.AddBoundaryIntegrator(new BoundaryMassIntegrator(one),
                                           ref_bdr_marker);
   submesh_test_form.Assemble();
   submesh_test_form.Finalize();

   MixedBilinearForm reference_form(&trial_fes, &test_fes);
   reference_form.AddBoundaryIntegrator(new BoundaryMassIntegrator(one),
                                        ref_bdr_marker);
   reference_form.Assemble();
   reference_form.Finalize();

   Vector submesh_trial_result(test_fes.GetVSize());
   Vector submesh_test_result(test_fes.GetVSize());
   Vector reference_result(test_fes.GetVSize());

   submesh_trial_form.Mult(submesh_trial_gf, submesh_trial_result);
   submesh_test_form.MultTranspose(submesh_trial_gf, submesh_test_result);
   reference_form.Mult(parent_trial_gf, reference_result);

   REQUIRE(submesh_trial_result.Norml2() > 1e-3);
   REQUIRE(submesh_test_result.Norml2() > 1e-3);
   submesh_trial_result -= reference_result;
   submesh_test_result -= reference_result;
   REQUIRE(submesh_trial_result.Norml2() == MFEM_Approx(0.0));
   REQUIRE(submesh_test_result.Norml2() == MFEM_Approx(0.0));
}

// Two-material mesh of [0,1]^dim: elements have attribute 1 for x < 0.5 and 2
// for x > 0.5. The boundary attributes are 1 on x=1, 64 on x=0, and 2 elsewhere.
//
// The SubMesh on domain attribute 2 can then have either a smaller or a larger
// maximum boundary attribute than its parent:
//  - with interface_bdr == true, the x=0.5 interface has parent boundary elements
//    with attribute 3, so the maximum is 3 on the SubMesh and 64 on the parent;
//  - with interface_bdr == false, the SubMesh generates a new attribute for the
//    interface, so the maximum is 65 on the SubMesh and 64 on the parent.
//
// The interface boundary elements have the orientation of the corresponding mesh
// faces, or the opposite one if flip_interface == true.
Mesh CreateTwoMaterialMesh(Element::Type type, bool interface_bdr,
                           bool flip_interface = false)
{
   const bool is_2d = (type == Element::TRIANGLE ||
                       type == Element::QUADRILATERAL);
   Mesh mesh = is_2d ? Mesh::MakeCartesian2D(2, 2, type) :
               Mesh::MakeCartesian3D(2, 2, 2, type);
   Vector center;
   for (int i = 0; i < mesh.GetNE(); i++)
   {
      mesh.GetElementCenter(i, center);
      mesh.SetAttribute(i, center(0) < 0.5 ? 1 : 2);
   }
   for (int i = 0; i < mesh.GetNBE(); i++)
   {
      ElementTransformation *T = mesh.GetBdrElementTransformation(i);
      T->Transform(Geometries.GetCenter(T->GetGeometryType()), center);
      mesh.SetBdrAttribute(i, center(0) < 1e-6 ? 64 :
                           (center(0) > 1.0 - 1e-6 ? 1 : 2));
   }
   if (interface_bdr)
   {
      const int nfaces = mesh.GetNumFaces();
      for (int i = 0; i < nfaces; i++)
      {
         int el1, el2;
         mesh.GetFaceElements(i, &el1, &el2);
         if (el2 < 0 || mesh.GetAttribute(el1) == mesh.GetAttribute(el2))
         {
            continue;
         }
         Element *be = mesh.GetFace(i)->Duplicate(&mesh);
         be->SetAttribute(3);
         if (flip_interface)
         {
            int *v = be->GetVertices();
            if (be->GetNVertices() == 4) { std::swap(v[1], v[3]); }
            else { std::swap(v[0], v[1]); }
         }
         mesh.AddBdrElement(be);
      }
      mesh.FinalizeTopology(false);
   }
   mesh.SetAttributes();
   return mesh;
}

real_t TraceScalar(const Vector &x)
{
   real_t r = 1.0 + 2.0*x(0) - x(1) + x(0)*x(1);
   if (x.Size() > 2) { r += 3.0*x(2) - x(1)*x(2); }
   return r;
}

void TraceVector(const Vector &x, Vector &v)
{
   v(0) = TraceScalar(x);
   v(1) = 2.0 - x(0) + 3.0*x(1);
   if (x.Size() > 2) { v(2) = x(0) - 2.0*x(2); }
}

// Set the dofs of a nodal trace space from a known function, independently of
// the numbering and orientation of the mesh faces: the trace of TraceScalar, or
// the normal trace of TraceVector if the basis has an INTEGRAL map type.
void ProjectTrace(const FiniteElementSpace &fes, Vector &x)
{
   Mesh &mesh = *fes.GetMesh();
   Array<int> vdofs;
   Vector vals, pt, normal(mesh.SpaceDimension()), v(mesh.SpaceDimension());
   x.SetSize(fes.GetVSize());
   x = 0.0;
   for (int i = 0; i < mesh.GetNumFaces(); i++)
   {
      const FiniteElement &fe = *fes.GetFaceElement(i);
      const IntegrationRule &nodes = fe.GetNodes();
      ElementTransformation *T = mesh.GetFaceTransformation(i);
      vals.SetSize(nodes.GetNPoints());
      for (int j = 0; j < nodes.GetNPoints(); j++)
      {
         T->SetIntPoint(&nodes.IntPoint(j));
         T->Transform(nodes.IntPoint(j), pt);
         if (fe.GetMapType() == FiniteElement::INTEGRAL)
         {
            CalcOrtho(T->Jacobian(), normal);
            TraceVector(pt, v);
            vals(j) = v * normal;
         }
         else
         {
            vals(j) = TraceScalar(pt);
         }
      }
      fes.GetFaceVDofs(i, vdofs);
      x.SetSubVector(vdofs, vals);
   }
}

// Check that the (local) vector y, on the parent of sub_fes.GetMesh(), is the
// extension by zero of y_sub.
void CheckExtension(const FiniteElementSpace &fes, const Vector &y,
                    const FiniteElementSpace &sub_fes, const Vector &y_sub,
                    const Array<int> &parent_element_ids)
{
   Array<int> vdofs;
   DofTransformation doftrans;
   Vector vals, sub_vals, rest(y);
   for (int i = 0; i < sub_fes.GetNE(); i++)
   {
      sub_fes.GetElementVDofs(i, vdofs, doftrans);
      y_sub.GetSubVector(vdofs, sub_vals);
      if (!doftrans.IsIdentity()) { doftrans.InvTransformDual(sub_vals); }
      fes.GetElementVDofs(parent_element_ids[i], vdofs, doftrans);
      y.GetSubVector(vdofs, vals);
      if (!doftrans.IsIdentity()) { doftrans.InvTransformDual(vals); }
      rest.SetSubVector(vdofs, 0.0);
      vals -= sub_vals;
      REQUIRE(vals.Norml2() == MFEM_Approx(0.0));
   }
   REQUIRE(rest.Norml2() == MFEM_Approx(0.0));
}

// Assemble with the test space on the SubMesh, and with the trial space on the
// SubMesh, and compare both with a reference where both are on the SubMesh. The
// argument add_integrators(form, is_reference) sets up each of the forms.
template <typename FORM, typename FES, typename ADD>
void CheckSubMeshForms(FES &trial_fes, FES &test_fes,
                       FES &sub_trial_fes, FES &sub_test_fes,
                       const Vector &x, const Vector &x_sub,
                       const Array<int> &parent_element_ids,
                       ADD add_integrators)
{
   FORM reference_form(&sub_trial_fes, &sub_test_fes);
   add_integrators(reference_form, true);
   reference_form.Assemble();
   reference_form.Finalize();
   Vector reference(sub_test_fes.GetVSize());
   reference_form.SpMat().Mult(x_sub, reference);

   FORM submesh_test_form(&trial_fes, &sub_test_fes);
   add_integrators(submesh_test_form, false);
   submesh_test_form.Assemble();
   submesh_test_form.Finalize();
   Vector submesh_test_result(sub_test_fes.GetVSize());
   submesh_test_form.SpMat().Mult(x, submesh_test_result);
   submesh_test_result -= reference;
   REQUIRE(submesh_test_result.Norml2() == MFEM_Approx(0.0));

   FORM submesh_trial_form(&sub_trial_fes, &test_fes);
   add_integrators(submesh_trial_form, false);
   submesh_trial_form.Assemble();
   submesh_trial_form.Finalize();
   Vector submesh_trial_result(test_fes.GetVSize());
   submesh_trial_form.SpMat().Mult(x_sub, submesh_trial_result);
   CheckExtension(test_fes, submesh_trial_result, sub_test_fes, reference,
                  parent_element_ids);
}

TEST_CASE("MixedBilinearFormSubMeshMarkerSizes",
          "[FormRectangularSystemMatrix]")
{
   const bool interface_bdr = GENERATE(true, false);
   CAPTURE(interface_bdr);

   Mesh mesh = CreateTwoMaterialMesh(Element::QUADRILATERAL, interface_bdr);
   Array<int> subdomain_attributes({2});
   auto submesh = SubMesh::CreateFromDomain(mesh, subdomain_attributes);
   const Array<int> &parent_element_ids = submesh.GetParentElementIDMap();

   const int dim = mesh.Dimension();
   const int parent_max = mesh.bdr_attributes.Max();
   const int sub_max = submesh.bdr_attributes.Max();
   REQUIRE(parent_max == 64);
   REQUIRE(sub_max == (interface_bdr ? 3 : 65));

   // One marker of each size. The last entry of each is set: attribute 64 does
   // not exist on the SubMesh, and sub_max is the attribute of the interface.
   Array<int> parent_marker(parent_max), sub_marker(sub_max);
   parent_marker = 0;
   parent_marker[0] = parent_marker[parent_max-1] = 1;
   sub_marker = 0;
   sub_marker[1] = sub_marker[sub_max-1] = 1;

   // The SubMesh-sized equivalent of parent_marker.
   Array<int> ref_marker(sub_max);
   ref_marker = 0;
   ref_marker[0] = 1;

   ConstantCoefficient one(1.0), two(2.0);

   SECTION("Boundary integrator")
   {
      H1_FECollection fec(2, dim);
      FiniteElementSpace fes(&mesh, &fec), sub_fes(&submesh, &fec);
      FunctionCoefficient coeff(TraceScalar);
      GridFunction x(&fes), x_sub(&sub_fes);
      x.ProjectCoefficient(coeff);
      x_sub.ProjectCoefficient(coeff);

      // SubMesh boundary elements without a corresponding boundary element on the
      // parent mesh, i.e. the interface when interface_bdr == false, are skipped.
      Array<int> ref_sub_marker(sub_marker);
      if (!interface_bdr) { ref_sub_marker[sub_max-1] = 0; }

      CheckSubMeshForms<MixedBilinearForm>(
         fes, fes, sub_fes, sub_fes, x, x_sub, parent_element_ids,
         [&](MixedBilinearForm &form, bool reference)
      {
         form.AddBoundaryIntegrator(new BoundaryMassIntegrator(one),
                                    reference ? ref_marker : parent_marker);
         form.AddBoundaryIntegrator(new BoundaryMassIntegrator(two),
                                    reference ? ref_sub_marker : sub_marker);
      });
   }

   SECTION("Boundary face integrator")
   {
      L2_FECollection fec(2, dim);
      FiniteElementSpace fes(&mesh, &fec), sub_fes(&submesh, &fec);
      FunctionCoefficient coeff(TraceScalar);
      GridFunction x(&fes), x_sub(&sub_fes);
      x.ProjectCoefficient(coeff);
      x_sub.ProjectCoefficient(coeff);

      Vector velocity({1.0, 2.0});
      VectorConstantCoefficient u(velocity);
      CheckSubMeshForms<MixedBilinearForm>(
         fes, fes, sub_fes, sub_fes, x, x_sub, parent_element_ids,
         [&](MixedBilinearForm &form, bool reference)
      {
         form.AddBdrFaceIntegrator(new DGTraceIntegrator(u, 1.0, 0.5),
                                   reference ? ref_marker : parent_marker);
         form.AddBdrFaceIntegrator(new DGTraceIntegrator(u, 2.0, 1.0),
                                   sub_marker);
      });
   }

   SECTION("Boundary trace face integrator")
   {
      DG_Interface_FECollection trace_fec(1, dim);
      L2_FECollection fec(2, dim);
      FiniteElementSpace trace_fes(&mesh, &trace_fec);
      FiniteElementSpace sub_trace_fes(&submesh, &trace_fec);
      FiniteElementSpace fes(&mesh, &fec), sub_fes(&submesh, &fec);
      Vector x, x_sub;
      ProjectTrace(trace_fes, x);
      ProjectTrace(sub_trace_fes, x_sub);

      CheckSubMeshForms<MixedBilinearForm>(
         trace_fes, fes, sub_trace_fes, sub_fes, x, x_sub, parent_element_ids,
         [&](MixedBilinearForm &form, bool reference)
      {
         form.AddBdrTraceFaceIntegrator(new TraceJumpIntegrator,
                                        reference ? ref_marker : parent_marker);
         form.AddBdrTraceFaceIntegrator(new TraceJumpIntegrator, sub_marker);
      });
   }
}

enum class BdrSpace { H1, VECTOR_H1, ND, RT };

// Check the boundary integrators on a SubMesh, where the boundary elements can
// have different vertex orderings than the corresponding ones on the parent mesh.
template <typename FORM, typename SUBMESH, typename MESH, typename FES,
          typename GF>
void CheckSubMeshBoundaryIntegrators(MESH &mesh, BdrSpace space,
                                     const Array<int> &subdomain_attributes,
                                     const Array<int> &bdr_attributes)
{
   auto submesh = SUBMESH::CreateFromDomain(mesh, subdomain_attributes);
   const int dim = mesh.Dimension();

   std::unique_ptr<FiniteElementCollection> fec;
   switch (space)
   {
      case BdrSpace::H1:
      case BdrSpace::VECTOR_H1: fec.reset(new H1_FECollection(3, dim)); break;
      case BdrSpace::ND: fec.reset(new ND_FECollection(2, dim)); break;
      case BdrSpace::RT: fec.reset(new RT_FECollection(1, dim)); break;
   }
   const int vdim = (space == BdrSpace::VECTOR_H1) ? dim : 1;
   FES fes(&mesh, fec.get(), vdim, Ordering::byVDIM);
   FES sub_fes(&submesh, fec.get(), vdim, Ordering::byVDIM);

   FunctionCoefficient coeff(TraceScalar);
   VectorFunctionCoefficient vec_coeff(dim, TraceVector);
   GF x(&fes), x_sub(&sub_fes);
   if (space == BdrSpace::H1)
   {
      x.ProjectCoefficient(coeff);
      x_sub.ProjectCoefficient(coeff);
   }
   else
   {
      x.ProjectCoefficient(vec_coeff);
      x_sub.ProjectCoefficient(vec_coeff);
   }

   Array<int> marker(mesh.bdr_attributes.Max());
   Array<int> sub_marker(submesh.bdr_attributes.Max());
   marker = 0;
   sub_marker = 0;
   for (int attr : bdr_attributes)
   {
      marker[attr-1] = 1;
      if (attr <= sub_marker.Size()) { sub_marker[attr-1] = 1; }
   }

   CheckSubMeshForms<FORM>(
      fes, fes, sub_fes, sub_fes, x, x_sub, submesh.GetParentElementIDMap(),
      [&](FORM &form, bool reference)
   {
      BilinearFormIntegrator *integ = nullptr;
      switch (space)
      {
         case BdrSpace::VECTOR_H1: integ = new VectorMassIntegrator; break;
         case BdrSpace::ND: integ = new VectorFEMassIntegrator; break;
         default: integ = new MassIntegrator; break;
      }
      form.AddBoundaryIntegrator(integ, reference ? sub_marker : marker);
   });
}

TEST_CASE("MixedBilinearFormSubMeshBoundaryOrientation",
          "[FormRectangularSystemMatrix]")
{
   const auto type = GENERATE(Element::QUADRILATERAL, Element::TRIANGLE,
                              Element::HEXAHEDRON, Element::TETRAHEDRON);
   const auto space = GENERATE(BdrSpace::H1, BdrSpace::VECTOR_H1, BdrSpace::ND,
                               BdrSpace::RT);
   const int num_attributes = GENERATE(1, 2);
   const int last_attribute = GENERATE(1, 2);
   const bool flip_interface = GENERATE(false, true);
   const bool nonconforming = GENERATE(false, true);

   if (last_attribute < num_attributes) { return; }

   CAPTURE(type, space, num_attributes, last_attribute, flip_interface,
           nonconforming);

   // Material 1, material 2, or both. With both, the material interface is in the
   // interior of the SubMesh.
   Array<int> subdomain_attributes({last_attribute});
   if (num_attributes == 2) { subdomain_attributes.Append(1); }

   Mesh mesh = CreateTwoMaterialMesh(type, true, flip_interface);
   // The interior boundary elements of a nonconforming SubMesh can have different
   // vertex orderings than both the SubMesh faces and the parent boundary elements.
   if (nonconforming) { mesh.EnsureNCMesh(true); }
   CheckSubMeshBoundaryIntegrators<MixedBilinearForm, SubMesh, Mesh,
                                   FiniteElementSpace, GridFunction>(
                                      mesh, space, subdomain_attributes,
                                      Array<int>({1, 2, 3, 64}));
}

// On the coarse side of a nonconforming material interface, the boundary elements
// of the SubMesh have the attribute of the parent boundary elements, which exist
// only on the refined faces of the other side.
TEST_CASE("MixedBilinearFormSubMeshNonconformingInterface",
          "[FormRectangularSystemMatrix]")
{
   const auto space = GENERATE(BdrSpace::H1, BdrSpace::VECTOR_H1, BdrSpace::ND,
                               BdrSpace::RT);
   const int attribute = GENERATE(1, 2);
   const int refined_attribute = GENERATE(1, 2);
   CAPTURE(space, attribute, refined_attribute);

   Mesh mesh = CreateTwoMaterialMesh(Element::HEXAHEDRON, true);
   Array<int> refinements;
   for (int i = 0; i < mesh.GetNE(); i++)
   {
      if (mesh.GetAttribute(i) == refined_attribute) { refinements.Append(i); }
   }
   mesh.GeneralRefinement(refinements, 1);
   REQUIRE(mesh.Nonconforming());

   CheckSubMeshBoundaryIntegrators<MixedBilinearForm, SubMesh, Mesh,
                                   FiniteElementSpace, GridFunction>(
                                      mesh, space, Array<int>({attribute}),
                                      Array<int>({3}));
}

#ifdef MFEM_USE_EXCEPTIONS
TEST_CASE("MixedBilinearFormSubMeshPartialAssembly",
          "[FormRectangularSystemMatrix]")
{
   const bool trial_on_submesh = GENERATE(true, false);
   CAPTURE(trial_on_submesh);

   Mesh mesh = CreateTwoMaterialMesh(Element::QUADRILATERAL, true);
   auto submesh = SubMesh::CreateFromDomain(mesh, Array<int>({2}));
   H1_FECollection fec(2, mesh.Dimension());
   FiniteElementSpace fes(&mesh, &fec), sub_fes(&submesh, &fec);

   MixedBilinearForm form(trial_on_submesh ? &sub_fes : &fes,
                          trial_on_submesh ? &fes : &sub_fes);
   form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   form.AddDomainIntegrator(new MassIntegrator);
   REQUIRE_THROWS(form.Assemble());
}
#endif // MFEM_USE_EXCEPTIONS

enum class TraceSpace { DG_INTERFACE, H1_TRACE, RT_TRACE };

std::unique_ptr<FiniteElementCollection> MakeTraceFEC(TraceSpace space, int dim)
{
   FiniteElementCollection *fec = nullptr;
   switch (space)
   {
      case TraceSpace::DG_INTERFACE:
         fec = new DG_Interface_FECollection(2, dim);
         break;
      case TraceSpace::H1_TRACE:
         fec = new H1_Trace_FECollection(3, dim);
         break;
      case TraceSpace::RT_TRACE:
         fec = new RT_Trace_FECollection(2, dim);
         break;
   }
   return std::unique_ptr<FiniteElementCollection>(fec);
}

// The faces on the material interface have opposite orientations on the parent
// mesh and on the SubMesh for domain attribute 2, but not for attribute 1.
TEST_CASE("MixedBilinearFormSubMeshTraceFace",
          "[FormRectangularSystemMatrix]")
{
   const auto type = GENERATE(Element::QUADRILATERAL, Element::TRIANGLE,
                              Element::HEXAHEDRON, Element::TETRAHEDRON);
   const auto space = GENERATE(TraceSpace::DG_INTERFACE, TraceSpace::H1_TRACE,
                               TraceSpace::RT_TRACE);
   const bool normal_trace = GENERATE(false, true);
   const int attribute = GENERATE(1, 2);
   const bool boundary = GENERATE(false, true);

   // NormalTraceJumpIntegrator requires the VALUE map type
   if (normal_trace && space == TraceSpace::RT_TRACE) { return; }

   CAPTURE(type, space, normal_trace, attribute, boundary);

   Mesh mesh = CreateTwoMaterialMesh(type, true);
   Array<int> subdomain_attributes({attribute});
   auto submesh = SubMesh::CreateFromDomain(mesh, subdomain_attributes);
   const int dim = mesh.Dimension();

   auto trace_fec = MakeTraceFEC(space, dim);
   std::unique_ptr<FiniteElementCollection> fec;
   if (normal_trace) { fec.reset(new RT_FECollection(1, dim)); }
   else { fec.reset(new L2_FECollection(2, dim)); }

   FiniteElementSpace trace_fes(&mesh, trace_fec.get());
   FiniteElementSpace sub_trace_fes(&submesh, trace_fec.get());
   FiniteElementSpace fes(&mesh, fec.get()), sub_fes(&submesh, fec.get());
   Vector x, x_sub;
   ProjectTrace(trace_fes, x);
   ProjectTrace(sub_trace_fes, x_sub);

   CheckSubMeshForms<MixedBilinearForm>(
      trace_fes, fes, sub_trace_fes, sub_fes, x, x_sub,
      submesh.GetParentElementIDMap(),
      [&](MixedBilinearForm &form, bool)
   {
      BilinearFormIntegrator *integ = nullptr;
      if (normal_trace) { integ = new NormalTraceJumpIntegrator; }
      else { integ = new TraceJumpIntegrator; }
      if (boundary) { form.AddBdrTraceFaceIntegrator(integ); }
      else { form.AddTraceFaceIntegrator(integ); }
   });
}

TEST_CASE("FormRectangular", "[FormRectangularSystemMatrix]")
{
   enum FECType { H1, L2_VALUE, L2_INTEGRAL };
   auto fec_type = GENERATE(FECType::H1, FECType::L2_VALUE,
                            FECType::L2_INTEGRAL);

   SECTION("MixedBilinearForm::FormRectangularSystemMatrix")
   {
      Mesh mesh = Mesh::MakeCartesian2D(
                     10, 10, Element::QUADRILATERAL, 0, 1.0, 1.0);
      int dim = mesh.Dimension();
      int order = 4;

      int nattr = mesh.bdr_attributes.Max();
      Array<int> ess_trial_tdof_list, ess_test_tdof_list;

      Array<int> ess_bdr(nattr);
      ess_bdr = 0;
      ess_bdr[0] = 1;

      // Scalar
      H1_FECollection fec1(order, dim);
      FiniteElementSpace fes1(&mesh, &fec1);
      fes1.GetEssentialTrueDofs(ess_bdr, ess_trial_tdof_list);
      GridFunction field(&fes1);

      // Vector valued
      std::unique_ptr<FiniteElementCollection> fec2;
      switch (fec_type)
      {
         case FECType::H1:
            fec2.reset(new H1_FECollection(order, dim));
            break;
         case FECType::L2_VALUE:
            fec2.reset(new L2_FECollection(order, dim, BasisType::GaussLegendre,
                                           FiniteElement::VALUE));
            break;
         case FECType::L2_INTEGRAL:
            fec2.reset(new L2_FECollection(order, dim, BasisType::GaussLegendre,
                                           FiniteElement::INTEGRAL));
            break;
      }
      FiniteElementSpace fes2(&mesh, fec2.get(), dim);
      fes2.GetEssentialTrueDofs(ess_bdr, ess_test_tdof_list);
      GridFunction field2(&fes2);

      MixedBilinearForm gform(&fes1, &fes2);
      gform.AddDomainIntegrator(new GradientIntegrator);
      gform.Assemble();

      // Project u = f1
      FunctionCoefficient fcoeff1(f1);
      field.ProjectCoefficient(fcoeff1);

      VectorFunctionCoefficient fcoeff2(dim, gradf1);
      LinearForm lf(&fes2);
      lf.AddDomainIntegrator(new VectorDomainLFIntegrator(fcoeff2));
      lf.Assemble();

      OperatorHandle G;
      Vector X, B;
      gform.FormRectangularLinearSystem(ess_trial_tdof_list,
                                        ess_test_tdof_list,
                                        field,
                                        lf,
                                        G,
                                        X,
                                        B);

      G->Mult(field, field2);

      subtract(B, field2, field2);
      REQUIRE(field2.Norml2() == MFEM_Approx(0.0));
   }
}

#ifdef MFEM_USE_MPI

TEST_CASE("ParMixedBilinearFormSubMeshTrial",
          "[Parallel], [FormRectangularSystemMatrix]")
{
   Mesh mesh = create2x2MeshWithBoundaryAttributes();
   ParMesh pmesh(MPI_COMM_WORLD, mesh);

   Array<int> subdomain_attributes(1);
   subdomain_attributes[0] = 2;
   auto submesh = ParSubMesh::CreateFromDomain(pmesh,
                                               subdomain_attributes);

   const int dim = pmesh.Dimension();
   const int order = 2;

   H1_FECollection fec(order, dim);
   ParFiniteElementSpace submesh_fes(&submesh, &fec);
   ParFiniteElementSpace trial_fes(&pmesh, &fec);
   ParFiniteElementSpace test_fes(&pmesh, &fec);

   FunctionCoefficient xcoeff([](const Vector &x)
   {
      return 1.0 + 2.0 * x(0) - x(1);
   });

   ParGridFunction submesh_trial_gf(&submesh_fes);
   submesh_trial_gf.ProjectCoefficient(xcoeff);

   ParGridFunction parent_trial_gf(&trial_fes);
   parent_trial_gf = 0.0;
   ParSubMesh::Transfer(submesh_trial_gf, parent_trial_gf);

   ConstantCoefficient one(1.0);

   ParMixedBilinearForm submesh_trial_form(&submesh_fes, &test_fes);
   submesh_trial_form.AddDomainIntegrator(new MassIntegrator(one));
   submesh_trial_form.Assemble();
   submesh_trial_form.Finalize();
   std::unique_ptr<HypreParMatrix> submesh_trial_mat(
      submesh_trial_form.ParallelAssemble());

   ParMixedBilinearForm submesh_test_form(&trial_fes, &submesh_fes);
   submesh_test_form.AddDomainIntegrator(new MassIntegrator(one));
   submesh_test_form.Assemble();
   submesh_test_form.Finalize();
   std::unique_ptr<HypreParMatrix> submesh_test_mat(
      submesh_test_form.ParallelAssemble());

   Array<int> attr_marker(mesh.attributes.Max());
   attr_marker = 0;
   attr_marker[1] = 1;

   ParMixedBilinearForm reference_form(&trial_fes, &test_fes);
   reference_form.AddDomainIntegrator(new MassIntegrator(one), attr_marker);
   reference_form.Assemble();
   reference_form.Finalize();
   std::unique_ptr<HypreParMatrix> reference_mat(
      reference_form.ParallelAssemble());

   std::unique_ptr<HypreParVector> trial_true(submesh_trial_gf.ParallelProject());
   std::unique_ptr<HypreParVector> parent_trial_true(
      parent_trial_gf.ParallelProject());
   std::unique_ptr<HypreParVector> submesh_trial_result(
      test_fes.NewTrueDofVector());
   std::unique_ptr<HypreParVector> submesh_test_result(
      test_fes.NewTrueDofVector());
   std::unique_ptr<HypreParVector> reference_result(test_fes.NewTrueDofVector());

   submesh_trial_mat->Mult(*trial_true, *submesh_trial_result);
   submesh_test_mat->MultTranspose(*trial_true, *submesh_test_result);
   reference_mat->Mult(*parent_trial_true, *reference_result);

   *submesh_trial_result -= *reference_result;
   *submesh_test_result -= *reference_result;
   REQUIRE(submesh_trial_result->Norml2() == MFEM_Approx(0.0));
   REQUIRE(submesh_test_result->Norml2() == MFEM_Approx(0.0));
}

TEST_CASE("ParMixedBilinearFormSubMeshTrialBoundary",
          "[Parallel], [FormRectangularSystemMatrix]")
{
   Mesh mesh = create2x2MeshWithBoundaryAttributes();
   ParMesh pmesh(MPI_COMM_WORLD, mesh);

   Array<int> subdomain_attributes(1);
   subdomain_attributes[0] = 2;
   auto submesh = ParSubMesh::CreateFromDomain(pmesh,
                                               subdomain_attributes);

   const int dim = pmesh.Dimension();
   const int order = 2;

   H1_FECollection fec(order, dim);
   ParFiniteElementSpace submesh_fes(&submesh, &fec);
   ParFiniteElementSpace trial_fes(&pmesh, &fec);
   ParFiniteElementSpace test_fes(&pmesh, &fec);

   FunctionCoefficient xcoeff([](const Vector &x)
   {
      return 1.0 + 2.0 * x(0) - x(1);
   });

   ParGridFunction submesh_trial_gf(&submesh_fes);
   submesh_trial_gf.ProjectCoefficient(xcoeff);

   ParGridFunction parent_trial_gf(&trial_fes);
   parent_trial_gf = 0.0;
   ParSubMesh::Transfer(submesh_trial_gf, parent_trial_gf);

   ConstantCoefficient one(1.0);

   Array<int> ref_bdr_marker(mesh.bdr_attributes.Max());
   ref_bdr_marker = 0;
   ref_bdr_marker[1] = 1;

   ParMixedBilinearForm submesh_trial_form(&submesh_fes, &test_fes);
   submesh_trial_form.AddBoundaryIntegrator(new BoundaryMassIntegrator(one),
                                            ref_bdr_marker);
   submesh_trial_form.Assemble();
   submesh_trial_form.Finalize();
   std::unique_ptr<HypreParMatrix> submesh_trial_mat(
      submesh_trial_form.ParallelAssemble());

   ParMixedBilinearForm submesh_test_form(&trial_fes, &submesh_fes);
   submesh_test_form.AddBoundaryIntegrator(new BoundaryMassIntegrator(one),
                                           ref_bdr_marker);
   submesh_test_form.Assemble();
   submesh_test_form.Finalize();
   std::unique_ptr<HypreParMatrix> submesh_test_mat(
      submesh_test_form.ParallelAssemble());

   ParMixedBilinearForm reference_form(&trial_fes, &test_fes);
   reference_form.AddBoundaryIntegrator(new BoundaryMassIntegrator(one),
                                        ref_bdr_marker);
   reference_form.Assemble();
   reference_form.Finalize();
   std::unique_ptr<HypreParMatrix> reference_mat(
      reference_form.ParallelAssemble());

   std::unique_ptr<HypreParVector> trial_true(submesh_trial_gf.ParallelProject());
   std::unique_ptr<HypreParVector> parent_trial_true(
      parent_trial_gf.ParallelProject());
   std::unique_ptr<HypreParVector> submesh_trial_result(
      test_fes.NewTrueDofVector());
   std::unique_ptr<HypreParVector> submesh_test_result(
      test_fes.NewTrueDofVector());
   std::unique_ptr<HypreParVector> reference_result(test_fes.NewTrueDofVector());

   submesh_trial_mat->Mult(*trial_true, *submesh_trial_result);
   submesh_test_mat->MultTranspose(*trial_true, *submesh_test_result);
   reference_mat->Mult(*parent_trial_true, *reference_result);

   *submesh_trial_result -= *reference_result;
   *submesh_test_result -= *reference_result;
   REQUIRE(submesh_trial_result->Norml2() == MFEM_Approx(0.0));
   REQUIRE(submesh_test_result->Norml2() == MFEM_Approx(0.0));
}

TEST_CASE("ParMixedBilinearFormSubMeshTraceFace",
          "[Parallel], [FormRectangularSystemMatrix]")
{
   const auto type = GENERATE(Element::QUADRILATERAL, Element::TETRAHEDRON);
   const auto space = GENERATE(TraceSpace::DG_INTERFACE, TraceSpace::H1_TRACE,
                               TraceSpace::RT_TRACE);
   const int attribute = GENERATE(1, 2);
   CAPTURE(type, space, attribute);

   Mesh mesh = CreateTwoMaterialMesh(type, true);
   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   Array<int> subdomain_attributes({attribute});
   auto submesh = ParSubMesh::CreateFromDomain(pmesh, subdomain_attributes);
   const int dim = pmesh.Dimension();

   auto trace_fec = MakeTraceFEC(space, dim);
   L2_FECollection fec(2, dim);
   ParFiniteElementSpace trace_fes(&pmesh, trace_fec.get());
   ParFiniteElementSpace sub_trace_fes(&submesh, trace_fec.get());
   ParFiniteElementSpace fes(&pmesh, &fec), sub_fes(&submesh, &fec);
   Vector x, x_sub;
   ProjectTrace(trace_fes, x);
   ProjectTrace(sub_trace_fes, x_sub);

   // Boundary attributes 1 and 3 (interface), with a parent-sized marker on
   // the forms that use the parent mesh.
   Array<int> marker(pmesh.bdr_attributes.Max());
   Array<int> sub_marker(submesh.bdr_attributes.Max());
   marker = 0;
   sub_marker = 0;
   marker[0] = marker[2] = 1;
   sub_marker[0] = sub_marker[2] = 1;

   CheckSubMeshForms<ParMixedBilinearForm>(
      trace_fes, fes, sub_trace_fes, sub_fes, x, x_sub,
      submesh.GetParentElementIDMap(),
      [&](ParMixedBilinearForm &form, bool reference)
   {
      form.AddTraceFaceIntegrator(new TraceJumpIntegrator);
      form.AddBdrTraceFaceIntegrator(new TraceJumpIntegrator,
                                     reference ? sub_marker : marker);
   });
}

TEST_CASE("ParMixedBilinearFormSubMeshBoundaryOrientation",
          "[Parallel], [FormRectangularSystemMatrix]")
{
   const auto type = GENERATE(Element::QUADRILATERAL, Element::HEXAHEDRON,
                              Element::TETRAHEDRON);
   const auto space = GENERATE(BdrSpace::H1, BdrSpace::ND, BdrSpace::RT);
   const int attribute = GENERATE(1, 2);
   CAPTURE(type, space, attribute);

   Mesh mesh = CreateTwoMaterialMesh(type, true);
   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   CheckSubMeshBoundaryIntegrators<ParMixedBilinearForm, ParSubMesh, ParMesh,
                                   ParFiniteElementSpace, ParGridFunction>(
                                      pmesh, space, Array<int>({attribute}),
                                      Array<int>({1, 2, 3, 64}));
}

// The material interface is on the boundary between MPI ranks, so each of its
// parent boundary elements is on only one of the two ranks next to it. The other
// rank has to assemble the interface terms too, if it has the SubMesh elements.
TEST_CASE("ParMixedBilinearFormSubMeshSharedInterface",
          "[Parallel], [FormRectangularSystemMatrix]")
{
   const auto type = GENERATE(Element::QUADRILATERAL, Element::TRIANGLE,
                              Element::HEXAHEDRON, Element::TETRAHEDRON);
   const auto space = GENERATE(BdrSpace::H1, BdrSpace::VECTOR_H1, BdrSpace::ND,
                               BdrSpace::RT);
   const int attribute = GENERATE(1, 2);
   // In 3D, this changes the rank that has the interface boundary elements
   const bool flip_interface = GENERATE(false, true);
   CAPTURE(type, space, attribute, flip_interface);

   Mesh mesh = CreateTwoMaterialMesh(type, true, flip_interface);
   // Elements next to each other across the interface are on different ranks, if
   // there is more than one rank.
   Array<int> partitioning(mesh.GetNE());
   Vector center;
   for (int i = 0; i < mesh.GetNE(); i++)
   {
      mesh.GetElementCenter(i, center);
      const int part = (center(0) < 0.5 ? 0 : 1) + (center(1) < 0.5 ? 0 : 2);
      partitioning[i] = part % Mpi::WorldSize();
   }
   ParMesh pmesh(MPI_COMM_WORLD, mesh, partitioning.GetData());

   CheckSubMeshBoundaryIntegrators<ParMixedBilinearForm, ParSubMesh, ParMesh,
                                   ParFiniteElementSpace, ParGridFunction>(
                                      pmesh, space, Array<int>({attribute}),
                                      Array<int>({3}));
}

TEST_CASE("ParallelFormRectangular",
          "[Parallel], [FormRectangularSystemMatrix]")
{
   SECTION("ParMixedBilinearForm::FormRectangularSystemMatrix")
   {
      Mesh mesh = Mesh::MakeCartesian2D(
                     10, 10, Element::QUADRILATERAL, 0, 1.0, 1.0);
      int dim = mesh.Dimension();
      int order = 4;

      int nattr = mesh.bdr_attributes.Max();
      Array<int> ess_trial_tdof_list, ess_test_tdof_list;

      Array<int> ess_bdr(nattr);
      ess_bdr = 0;
      ess_bdr[0] = 1;

      ParMesh pmesh(MPI_COMM_WORLD, mesh);

      // Scalar
      H1_FECollection fec1(order, dim);
      ParFiniteElementSpace fes1(&pmesh, &fec1);

      // Vector valued
      H1_FECollection fec2(order, dim);
      ParFiniteElementSpace fes2(&pmesh, &fec2, dim);

      fes1.GetEssentialTrueDofs(ess_bdr, ess_trial_tdof_list);
      fes2.GetEssentialTrueDofs(ess_bdr, ess_test_tdof_list);

      ParGridFunction field(&fes1), field2(&fes2);

      ParMixedBilinearForm gform(&fes1, &fes2);
      gform.AddDomainIntegrator(new GradientIntegrator);
      gform.Assemble();

      // Project u = f1
      FunctionCoefficient fcoeff1(f1);
      field.ProjectCoefficient(fcoeff1);

      VectorFunctionCoefficient fcoeff2(dim, gradf1);
      ParLinearForm lf(&fes2);
      lf.AddDomainIntegrator(new VectorDomainLFIntegrator(fcoeff2));
      lf.Assemble();

      OperatorHandle G;
      Vector X, B;
      gform.FormRectangularLinearSystem(ess_trial_tdof_list,
                                        ess_test_tdof_list,
                                        field,
                                        lf,
                                        G,
                                        X,
                                        B);

      Vector *field_tdof = field.ParallelProject();
      Vector *field2_tdof = field2.ParallelProject();

      G->Mult(*field_tdof, *field2_tdof);

      subtract(B, *field2_tdof, *field2_tdof);
      REQUIRE(field2_tdof->Norml2() == MFEM_Approx(0.0));

      delete field2_tdof;
      delete field_tdof;
   }
}

TEST_CASE("HypreParMatrixBlocksRectangular",
          "[Parallel], [BlockMatrix]")
{
   SECTION("HypreParMatrixFromBlocks")
   {
      int rank;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);

      Mesh mesh = Mesh::MakeCartesian2D(
                     10, 10, Element::QUADRILATERAL, 0, 1.0, 1.0);
      int dim = mesh.Dimension();
      int order = 2;

      int nattr = mesh.bdr_attributes.Max();
      Array<int> ess_trial_tdof_list, ess_test_tdof_list;

      Array<int> ess_bdr(nattr);
      ess_bdr = 0;
      ess_bdr[0] = 1;

      ParMesh pmesh(MPI_COMM_WORLD, mesh);

      FiniteElementCollection *hdiv_coll(new RT_FECollection(order, dim));
      FiniteElementCollection *l2_coll(new L2_FECollection(order, dim));

      ParFiniteElementSpace R_space(&pmesh, hdiv_coll);
      ParFiniteElementSpace W_space(&pmesh, l2_coll);

      ParBilinearForm RmVarf(&R_space);
      ParBilinearForm WmVarf(&W_space);
      ParMixedBilinearForm bVarf(&R_space, &W_space);

      HypreParMatrix *MR, *MW, *B;

      RmVarf.AddDomainIntegrator(new VectorFEMassIntegrator());
      RmVarf.Assemble();
      RmVarf.Finalize();
      MR = RmVarf.ParallelAssemble();

      WmVarf.AddDomainIntegrator(new MassIntegrator());
      WmVarf.Assemble();
      WmVarf.Finalize();
      MW = WmVarf.ParallelAssemble();

      bVarf.AddDomainIntegrator(new VectorFEDivergenceIntegrator);
      bVarf.Assemble();
      bVarf.Finalize();
      B = bVarf.ParallelAssemble();
      (*B) *= -1;

      HypreParMatrix *BT = B->Transpose();

      Array<int> blockRow_trueOffsets(3); // number of variables + 1
      blockRow_trueOffsets[0] = 0;
      blockRow_trueOffsets[1] = R_space.TrueVSize();
      blockRow_trueOffsets[2] = W_space.TrueVSize();
      blockRow_trueOffsets.PartialSum();

      Array<int> blockCol_trueOffsets(4); // number of variables + 1
      blockCol_trueOffsets[0] = 0;
      blockCol_trueOffsets[1] = R_space.TrueVSize();
      blockCol_trueOffsets[2] = W_space.TrueVSize();
      blockCol_trueOffsets[3] = W_space.TrueVSize();
      blockCol_trueOffsets.PartialSum();

      BlockOperator blockOper(blockRow_trueOffsets, blockCol_trueOffsets);
      blockOper.SetBlock(0, 0, MR);
      blockOper.SetBlock(0, 1, BT);
      blockOper.SetBlock(1, 0, B);
      blockOper.SetBlock(0, 2, BT, 3.14);
      blockOper.SetBlock(1, 2, MW);

      Array2D<const HypreParMatrix*> hBlocks(2,3);
      hBlocks = NULL;
      hBlocks(0, 0) = MR;
      hBlocks(0, 1) = BT;
      hBlocks(1, 0) = B;
      hBlocks(0, 2) = BT;
      hBlocks(1, 2) = MW;

      Array2D<real_t> blockCoeff(2,3);
      blockCoeff = 1.0;
      blockCoeff(0, 2) = 3.14;
      HypreParMatrix *H = HypreParMatrixFromBlocks(hBlocks, &blockCoeff);

      Vector x(blockCol_trueOffsets[3]);
      Vector yB(blockRow_trueOffsets[2]);
      Vector yH(blockRow_trueOffsets[2]);

      x.Randomize();
      yB = 0.0;
      yH = 0.0;

      blockOper.Mult(x, yB);
      H->Mult(x, yH);

      yH -= yB;
      real_t error = yH.Norml2();
      mfem::out << "  order: " << order
                << ", block matrix error norm on rank " << rank << ": " << error << std::endl;
      REQUIRE(error < 1.e-12);

      delete H;
      delete BT;
      delete B;
      delete MW;
      delete MR;
      delete l2_coll;
      delete hdiv_coll;
   }
}

#endif

} // namespace mfem
