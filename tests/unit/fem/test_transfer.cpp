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

#include <memory>

using namespace mfem;

int RandomPRefinement(FiniteElementSpace & fes)
{
   Mesh *mesh = fes.GetMesh();
   int maxorder = 0;
   for (int i = 0; i < mesh->GetNE(); i++)
   {
      const int order = fes.GetElementOrder(i);
      maxorder = std::max(maxorder,order);
      if ((double) rand() / RAND_MAX < 0.5)
      {
         fes.SetElementOrder(i,order+1);
         maxorder = std::max(maxorder,order+1);
      }
   }
   fes.Update(false);
   return maxorder;
}


int dimension;
int coeff_order;
double coeff(const Vector& X)
{
   double x = X[0];
   double y = X[1];
   double z = 0.;
   if (dimension == 2)
   {
      if (coeff_order == 1)
      {
         return 1.1 * x + 2.0 * y;
      }
      else
      {
         return (1.-x)*x*(1.-y)*y;
      }
   }
   else
   {
      z = X[2];
      if (coeff_order == 1)
      {
         return 1.1 * x + 2.0 * y + 3.0 * z;
      }
      else
      {
         return (1.-x)*x*(1.-y)*y*(1.-z)*z;
      }
   }
}

void vectorcoeff(const Vector& x, Vector& y)
{
   y(0) = coeff(x);
   y(1) = -coeff(x);
   if (dimension == 3)
   {
      y(2) = 2.0 * coeff(x);
   }
}

enum class VecSpace { H1, VectorH1nodes, VectorH1vdim, ND, RT };

std::string VecSpaceName(VecSpace vectorspace)
{
   switch (vectorspace)
   {
      case VecSpace::H1: return "H1";
      case VecSpace::VectorH1nodes: return "Vector H1 by nodes";
      case VecSpace::VectorH1vdim: return "Vector H1 by vdim";
      case VecSpace::ND: return "Nedelec";
      case VecSpace::RT: return "Raviart-Thomas";
   }
   return "";
}

TEST_CASE("Transfer", "[Transfer]")
{
   auto vectorspace = GENERATE(VecSpace::H1, VecSpace::VectorH1nodes,
                               VecSpace::VectorH1vdim, VecSpace::ND, VecSpace::RT);
   auto geometric = GENERATE(true, false);
   auto simplex = GENERATE(true, false);
   dimension = GENERATE(2, 3);

   int order = 2;
   int ne = 2;

   int fineOrder = geometric ? order : 2*order;

   // Log test case information
   int total_ne = static_cast<int>(std::pow(ne, dimension));
   CAPTURE(VecSpaceName(vectorspace), dimension, simplex, total_ne, order,
           fineOrder, geometric);

   Mesh mesh;
   if (dimension == 2)
   {
      Element::Type type = simplex ? Element::TRIANGLE : Element::QUADRILATERAL;
      mesh = Mesh::MakeCartesian2D(ne, ne, type, 1, 1.0, 1.0);
   }
   else
   {
      Element::Type type = simplex ? Element::TETRAHEDRON : Element::HEXAHEDRON;
      mesh = Mesh::MakeCartesian3D(ne, ne, ne, type, 1.0, 1.0, 1.0);
   }
   FiniteElementCollection *c_fec = nullptr;
   FiniteElementCollection *f_fec = nullptr;

   switch (vectorspace)
   {
      case VecSpace::H1:
      case VecSpace::VectorH1nodes:
      case VecSpace::VectorH1vdim:
         c_fec = new H1_FECollection(order, dimension);
         f_fec = geometric ? c_fec : new H1_FECollection(fineOrder, dimension);
         break;
      case VecSpace::ND:
         c_fec = new ND_FECollection(order+1, dimension);
         f_fec = geometric ? c_fec : new ND_FECollection(fineOrder, dimension);
         break;
      case VecSpace::RT:
         c_fec = new RT_FECollection(order, dimension);
         f_fec = geometric ? c_fec : new RT_FECollection(fineOrder, dimension);
         break;
   }

   Mesh fineMesh(mesh);
   if (geometric)
   {
      fineMesh.UniformRefinement();
   }

   const int vdim = (vectorspace == VecSpace::VectorH1nodes
                     || vectorspace == VecSpace::VectorH1vdim) ? dimension : 1;
   Ordering::Type ordering = (vectorspace == VecSpace::VectorH1vdim)
                             ? Ordering::byVDIM : Ordering::byNODES;
   FiniteElementSpace *c_fespace =
      new FiniteElementSpace(&mesh, c_fec, vdim, ordering);
   FiniteElementSpace *f_fespace =
      new FiniteElementSpace(&fineMesh, f_fec, vdim, ordering);

   Operator* referenceOperator = nullptr;

   if (!geometric)
   {
      referenceOperator = new PRefinementTransferOperator(*c_fespace,
                                                          *f_fespace);
   }
   else
   {
      OperatorPtr P(Operator::ANY_TYPE);
      f_fespace->GetTransferOperator(*c_fespace, P);
      P.SetOperatorOwner(false);
      referenceOperator = P.Ptr();
   }

   TransferOperator testTransferOperator(*c_fespace, *f_fespace);
   GridFunction X(c_fespace);
   GridFunction X_cmp(c_fespace);
   GridFunction Y_exact(f_fespace);
   GridFunction Y_std(f_fespace);
   GridFunction Y_test(f_fespace);
   coeff_order = 1;
   if (vectorspace == VecSpace::H1)
   {
      FunctionCoefficient funcCoeff(&coeff);
      X.ProjectCoefficient(funcCoeff);
      Y_exact.ProjectCoefficient(funcCoeff);
   }
   else
   {
      VectorFunctionCoefficient funcCoeff(dimension, &vectorcoeff);
      X.ProjectCoefficient(funcCoeff);
      Y_exact.ProjectCoefficient(funcCoeff);
   }

   Y_std = 0.0;
   Y_test = 0.0;

   referenceOperator->Mult(X, Y_std);

   Y_std -= Y_exact;
   REQUIRE(Y_std.Norml2() < 1e-12 * Y_exact.Norml2());

   testTransferOperator.Mult(X, Y_test);

   Y_test -= Y_exact;
   REQUIRE(Y_test.Norml2() < 1e-12 * Y_exact.Norml2());

   referenceOperator->MultTranspose(Y_exact, X);
   testTransferOperator.MultTranspose(Y_exact, X_cmp);

   X -= X_cmp;
   REQUIRE(X.Norml2() < 1e-12 * X_cmp.Norml2());

   delete referenceOperator;
   delete f_fespace;
   delete c_fespace;
   if (geometric == 0)
   {
      delete f_fec;
   }
   delete c_fec;
}

enum class PTransferCase { H1_1D, L2, H1Positive, H1HighOrder, H1Mixed };

std::string PTransferCaseName(PTransferCase c)
{
   switch (c)
   {
      case PTransferCase::H1_1D: return "1D H1";
      case PTransferCase::L2: return "L2";
      case PTransferCase::H1Positive: return "H1 Positive";
      case PTransferCase::H1HighOrder: return "H1 high order";
      case PTransferCase::H1Mixed: return "H1 mixed mesh";
   }
   return "";
}

// Spaces for which TransferOperator falls back to PRefinementTransferOperator
// because the tensor-product kernels do not support them.
TEST_CASE("Transfer Fallback", "[Transfer]")
{
   auto tcase = GENERATE(PTransferCase::H1_1D, PTransferCase::L2,
                         PTransferCase::H1Positive, PTransferCase::H1HighOrder,
                         PTransferCase::H1Mixed);
   auto vdim = GENERATE(1, 2);
   auto ordering = GENERATE(Ordering::byNODES, Ordering::byVDIM);

   const int dim = (tcase == PTransferCase::H1_1D) ? 1 : 2;
   const int c_order = 2;
   const int f_order = (tcase == PTransferCase::H1HighOrder)
                       ? DeviceDofQuadLimits::Get().MAX_Q1D : 2*c_order;
   CAPTURE(PTransferCaseName(tcase), vdim, ordering, c_order, f_order);

   Mesh mesh;
   if (tcase == PTransferCase::H1Mixed)
   {
      mesh = Mesh::LoadFromFile("../../data/square-mixed.mesh");
   }
   else if (dim == 1)
   {
      mesh = Mesh::MakeCartesian1D(3);
   }
   else
   {
      mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL);
   }

   std::unique_ptr<FiniteElementCollection> c_fec, f_fec;
   switch (tcase)
   {
      case PTransferCase::H1_1D:
      case PTransferCase::H1HighOrder:
      case PTransferCase::H1Mixed:
         c_fec.reset(new H1_FECollection(c_order, dim));
         f_fec.reset(new H1_FECollection(f_order, dim));
         break;
      case PTransferCase::L2:
         c_fec.reset(new L2_FECollection(c_order, dim));
         f_fec.reset(new L2_FECollection(f_order, dim));
         break;
      case PTransferCase::H1Positive:
         c_fec.reset(new H1Pos_FECollection(c_order, dim));
         f_fec.reset(new H1Pos_FECollection(f_order, dim));
         break;
   }

   FiniteElementSpace c_fes(&mesh, c_fec.get(), vdim, ordering);
   FiniteElementSpace f_fes(&mesh, f_fec.get(), vdim, ordering);

   PRefinementTransferOperator ref(c_fes, f_fes);
   TransferOperator test(c_fes, f_fes);

   Vector x(c_fes.GetVSize()), y(f_fes.GetVSize());
   x.Randomize(1);
   y.Randomize(2);

   Vector y_ref(f_fes.GetVSize()), y_test(f_fes.GetVSize());
   ref.Mult(x, y_ref);
   test.Mult(x, y_test);
   y_test -= y_ref;
   REQUIRE(y_test.Normlinf() <= 1e-12 * y_ref.Normlinf());

   Vector x_ref(c_fes.GetVSize()), x_test(c_fes.GetVSize());
   ref.MultTranspose(y, x_ref);
   test.MultTranspose(y, x_test);
   x_test -= x_ref;
   REQUIRE(x_test.Normlinf() <= 1e-12 * x_ref.Normlinf());
}

// Successive tensor-product transfers share one coarse space but use
// different fine node sets. Each must match the general operator.
TEST_CASE("Tensor Product Transfer Shared Coarse Space", "[Transfer]")
{
   auto vdim = GENERATE(1, 2);
   auto ordering = GENERATE(Ordering::byNODES, Ordering::byVDIM);
   const int dim = 2, c_order = 2, f_order = 4;
   CAPTURE(vdim, ordering);

   Mesh mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL);
   H1_FECollection c_fec(c_order, dim);
   FiniteElementSpace c_fes(&mesh, &c_fec, vdim, ordering);

   for (int btype : {BasisType::GaussLobatto, BasisType::ClosedUniform})
   {
      CAPTURE(btype);
      H1_FECollection f_fec(f_order, dim, btype);
      FiniteElementSpace f_fes(&mesh, &f_fec, vdim, ordering);

      PRefinementTransferOperator ref(c_fes, f_fes);
      TensorProductPRefinementTransferOperator test(c_fes, f_fes);

      Vector x(c_fes.GetVSize()), y(f_fes.GetVSize());
      x.Randomize(1);
      y.Randomize(2);

      Vector y_ref(f_fes.GetVSize()), y_test(f_fes.GetVSize());
      ref.Mult(x, y_ref);
      test.Mult(x, y_test);
      y_test -= y_ref;
      REQUIRE(y_test.Normlinf() <= 1e-12 * y_ref.Normlinf());

      Vector x_ref(c_fes.GetVSize()), x_test(c_fes.GetVSize());
      ref.MultTranspose(y, x_ref);
      test.MultTranspose(y, x_test);
      x_test -= x_ref;
      REQUIRE(x_test.Normlinf() <= 1e-12 * x_ref.Normlinf());
   }
}

TEST_CASE("InterpolationGridTransfer Round Trip", "[Transfer]")
{
   auto vectorspace = GENERATE(VecSpace::H1, VecSpace::VectorH1nodes,
                               VecSpace::VectorH1vdim, VecSpace::ND, VecSpace::RT);
   auto simplex = GENERATE(true, false);
   dimension = GENERATE(2, 3);
   const int order = 2;
   const int ne = 2;
   CAPTURE(VecSpaceName(vectorspace), dimension, simplex, order);

   Mesh mesh;
   if (dimension == 2)
   {
      Element::Type type = simplex ? Element::TRIANGLE : Element::QUADRILATERAL;
      mesh = Mesh::MakeCartesian2D(ne, ne, type, 1, 1.0, 1.0);
   }
   else
   {
      Element::Type type = simplex ? Element::TETRAHEDRON : Element::HEXAHEDRON;
      mesh = Mesh::MakeCartesian3D(ne, ne, ne, type, 1.0, 1.0, 1.0);
   }
   Mesh fineMesh(mesh);
   fineMesh.UniformRefinement();

   std::unique_ptr<FiniteElementCollection> fec;
   switch (vectorspace)
   {
      case VecSpace::H1:
      case VecSpace::VectorH1nodes:
      case VecSpace::VectorH1vdim:
         fec.reset(new H1_FECollection(order, dimension));
         break;
      case VecSpace::ND:
         fec.reset(new ND_FECollection(order, dimension));
         break;
      case VecSpace::RT:
         fec.reset(new RT_FECollection(order - 1, dimension));
         break;
   }

   const int vdim = (vectorspace == VecSpace::VectorH1nodes
                     || vectorspace == VecSpace::VectorH1vdim) ? dimension : 1;
   Ordering::Type ordering = (vectorspace == VecSpace::VectorH1vdim)
                             ? Ordering::byVDIM : Ordering::byNODES;
   FiniteElementSpace c_fespace(&mesh, fec.get(), vdim, ordering);
   FiniteElementSpace f_fespace(&fineMesh, fec.get(), vdim, ordering);

   GridFunction X(&c_fespace), Y(&f_fespace), X_rt(&c_fespace);
   coeff_order = 1;
   if (vectorspace == VecSpace::H1)
   {
      FunctionCoefficient funcCoeff(&coeff);
      X.ProjectCoefficient(funcCoeff);
   }
   else
   {
      VectorFunctionCoefficient funcCoeff(dimension, &vectorcoeff);
      X.ProjectCoefficient(funcCoeff);
   }

   // The backward operator is a left inverse of the forward operator, so a
   // forward/backward round trip must reproduce any coarse field.
   InterpolationGridTransfer transfer(c_fespace, f_fespace);
   transfer.ForwardOperator().Mult(X, Y);
   transfer.BackwardOperator().Mult(Y, X_rt);

   X_rt -= X;
   REQUIRE(X_rt.Norml2() < 1e-12 * X.Norml2());
}

TEST_CASE("Variable Order Transfer", "[Transfer][VariableOrder]")
{
   auto vectorspace = GENERATE(VecSpace::H1, VecSpace::VectorH1nodes,
                               VecSpace::VectorH1vdim, VecSpace::ND,
                               VecSpace::RT);
   dimension = GENERATE(2, 3);

   int ne = 2;
   int order = 2;

   // Log test case information
   int total_ne = static_cast<int>(pow(ne, dimension));
   CAPTURE(VecSpaceName(vectorspace), dimension, total_ne, order);

   Mesh mesh;
   if (dimension == 2)
   {
      Element::Type type = Element::QUADRILATERAL;
      mesh = Mesh::MakeCartesian2D(ne, ne, type, 1, 1.0, 1.0);
   }
   else
   {
      Element::Type type = Element::HEXAHEDRON;
      mesh = Mesh::MakeCartesian3D(ne, ne, ne, type, 1.0, 1.0, 1.0);
   }
   FiniteElementCollection* c_fec = nullptr;
   FiniteElementCollection* f_fec = nullptr;
   switch (vectorspace)
   {
      case VecSpace::H1:
      case VecSpace::VectorH1nodes:
      case VecSpace::VectorH1vdim:
         c_fec = new H1_FECollection(order, dimension);
         f_fec = new H1_FECollection(order, dimension);
         break;
      case VecSpace::ND:
         c_fec = new ND_FECollection(order+1, dimension);
         f_fec = new ND_FECollection(order+1, dimension);
         break;
      case VecSpace::RT:
         c_fec = new RT_FECollection(order, dimension);
         f_fec = new RT_FECollection(order, dimension);
         break;
   }

   mesh.EnsureNCMesh();
   mesh.RandomRefinement(0.5);

   const int vdim = (vectorspace == VecSpace::VectorH1nodes
                     || vectorspace == VecSpace::VectorH1vdim) ? dimension : 1;
   Ordering::Type ordering = (vectorspace == VecSpace::VectorH1vdim)
                             ? Ordering::byVDIM : Ordering::byNODES;

   FiniteElementSpace *c_fespace =
      new FiniteElementSpace(&mesh, c_fec, vdim, ordering);
   FiniteElementSpace *f_fespace =
      new FiniteElementSpace(&mesh, f_fec, vdim, ordering);

   RandomPRefinement(*f_fespace);

   Operator* referenceOperator = nullptr;

   referenceOperator = new PRefinementTransferOperator(*c_fespace,
                                                       *f_fespace);

   TransferOperator testTransferOperator(*c_fespace, *f_fespace);
   GridFunction X(c_fespace); X = 0.;
   GridFunction X_cmp(c_fespace); X_cmp = 0.;
   GridFunction Y_exact(f_fespace); Y_exact = 0.;
   GridFunction Y_std(f_fespace); Y_std = 0.;
   GridFunction Y_test(f_fespace); Y_test = 0.;
   coeff_order = std::min(2,order);
   if (vectorspace == VecSpace::H1)
   {
      FunctionCoefficient funcCoeff(&coeff);
      X.ProjectCoefficient(funcCoeff);
      Y_exact.ProjectCoefficient(funcCoeff);
   }
   else
   {
      VectorFunctionCoefficient funcCoeff(dimension, &vectorcoeff);
      X.ProjectCoefficient(funcCoeff);
      Y_exact.ProjectCoefficient(funcCoeff);
   }

   Y_std = 0.0;
   Y_test = 0.0;

   referenceOperator->Mult(X, Y_std);
   Y_std -= Y_exact;
   REQUIRE(Y_std.Norml2() < 1e-12 * Y_exact.Norml2());

   testTransferOperator.Mult(X, Y_test);

   Y_test -= Y_exact;
   REQUIRE(Y_test.Norml2() < 1e-12 * Y_exact.Norml2());

   referenceOperator->MultTranspose(Y_exact, X);
   testTransferOperator.MultTranspose(Y_exact, X_cmp);

   X -= X_cmp;
   REQUIRE(X.Norml2() < 1e-12 * X_cmp.Norml2());

   delete referenceOperator;
   delete f_fespace;
   delete c_fespace;
   delete f_fec;
   delete c_fec;
}

TEST_CASE("Variable Order True Transfer", "[Transfer][VariableOrder]")
{
   auto vectorspace = GENERATE(VecSpace::H1, VecSpace::VectorH1nodes,
                               VecSpace::VectorH1vdim);
   dimension = GENERATE(2, 3);

   int ne = 2;
   int order = 2;

   // Log test case information
   CAPTURE(VecSpaceName(vectorspace), dimension, order);

   Mesh mesh;
   if (dimension == 2)
   {
      Element::Type type = Element::QUADRILATERAL;
      mesh = Mesh::MakeCartesian2D(ne, ne, type, 1, 1.0, 1.0);
   }
   else
   {
      Element::Type type = Element::HEXAHEDRON;
      mesh = Mesh::MakeCartesian3D(ne, ne, ne, type, 1.0, 1.0, 1.0);
   }
   FiniteElementCollection *c_fec = nullptr;
   FiniteElementCollection *f_fec = nullptr;
   c_fec = new H1_FECollection(order, dimension);
   f_fec = new H1_FECollection(order, dimension);
   mesh.EnsureNCMesh();
   mesh.RandomRefinement(0.5);
   const int vdim = (vectorspace == VecSpace::VectorH1nodes
                     || vectorspace == VecSpace::VectorH1vdim) ? dimension : 1;
   Ordering::Type ordering = (vectorspace == VecSpace::VectorH1vdim)
                             ? Ordering::byVDIM : Ordering::byNODES;

   FiniteElementSpace *c_fespace =
      new FiniteElementSpace(&mesh, c_fec, vdim, ordering);
   FiniteElementSpace *f_fespace =
      new FiniteElementSpace(&mesh, f_fec, vdim, ordering);

   RandomPRefinement(*f_fespace);

   const SparseMatrix *Rc = c_fespace->GetRestrictionMatrix();
   TrueTransferOperator T(*c_fespace, *f_fespace);
   GridFunction xc(c_fespace);
   Vector Xc(c_fespace->GetTrueVSize());
   Vector Diff(c_fespace->GetTrueVSize());
   Vector Yc(c_fespace->GetTrueVSize());
   Vector Xf(f_fespace->GetTrueVSize());
   Vector Yf(f_fespace->GetTrueVSize());

   coeff_order = 2;

   BilinearFormIntegrator *massc = nullptr;
   BilinearFormIntegrator *massf = nullptr;

   if (vectorspace == VecSpace::H1)
   {
      FunctionCoefficient funcCoeff(&coeff);
      xc.ProjectCoefficient(funcCoeff);
      massc = new MassIntegrator;
      massf = new MassIntegrator;
   }
   else
   {
      VectorFunctionCoefficient funcCoeff(dimension, &vectorcoeff);
      xc.ProjectCoefficient(funcCoeff);
      massc = new VectorMassIntegrator;
      massf = new VectorMassIntegrator;
   }
   if (Rc)
   {
      Rc->Mult(xc,Xc);
   }
   else
   {
      Xc.MakeRef(xc,0);
   }
   T.Mult(Xc, Xf);

   BilinearForm mc(c_fespace);
   mc.AddDomainIntegrator(massc);
   mc.Assemble();
   SparseMatrix Mc;
   Array<int> empty;
   mc.FormSystemMatrix(empty, Mc);

   BilinearForm mf(f_fespace);
   mf.AddDomainIntegrator(massf);
   mf.Assemble();
   SparseMatrix Mf;
   mf.FormSystemMatrix(empty, Mf);

   Mf.Mult(Xf,Yf);

   T.MultTranspose(Yf,Yc);

   GSSmoother M(Mc);
   Diff = 0.0;
   PCG(Mc, M, Yc, Diff, 0, 500, 1e-24, 0.0);

   Diff -= Xc;
   REQUIRE(Diff.Norml2() < 1e-10);

   delete f_fespace;
   delete c_fespace;
   delete f_fec;
   delete c_fec;
}

TEST_CASE("Restriction Transpose Operator")
{
   int order = GENERATE(1, 2);
   auto mesh_fname = GENERATE("../../data/amr-quad.mesh",
                              "../../data/fichera-amr.mesh");

   Mesh mesh = Mesh::LoadFromFile(mesh_fname);
   H1_FECollection fec(order, mesh.Dimension());
   FiniteElementSpace fes(&mesh, &fec);

   BilinearForm a(&fes);

   const Operator *R = fes.GetRestrictionOperator();
   const Operator *Rt = fes.GetRestrictionTransposeOperator();
   const Operator *Rt_2 = a.GetOutputRestrictionTranspose();

   REQUIRE(R);
   REQUIRE(Rt);
   REQUIRE(Rt_2);

   Vector x(R->Height()), y1(R->Width()), y2(Rt->Height()), y3(Rt_2->Height());

   x.Randomize(1);

   R->MultTranspose(x, y1);
   Rt->Mult(x, y2);
   Rt_2->Mult(x, y3);

   y2 -= y1;
   REQUIRE(y2.Normlinf() == MFEM_Approx(0.0));

   y3 -= y1;
   REQUIRE(y3.Normlinf() == MFEM_Approx(0.0));
}


real_t sin_func(const Vector &x)
{
   return sin(M_PI * x.Sum());
}

void sin_vfunc(const Vector &x, Vector &y)
{
   y.SetSize(x.Size());
   for (int i = 0; i < y.Size(); i++)
   {
      y(i) = sin(M_PI * x[i]);
   }
}

namespace
{

struct TraceCollections
{
   std::unique_ptr<FiniteElementCollection> c_fec;
   std::unique_ptr<FiniteElementCollection> f_fec;
   std::unique_ptr<FiniteElementCollection> c_trace_fec;
   std::unique_ptr<FiniteElementCollection> f_trace_fec;
};

TraceCollections MakeTraceCollections(const VecSpace vectorspace,
                                      const int order, const int dim)
{
   TraceCollections fec;
   switch (vectorspace)
   {
      case VecSpace::H1:
      case VecSpace::VectorH1nodes:
      case VecSpace::VectorH1vdim:
         fec.c_fec = std::make_unique<H1_FECollection>(order, dim);
         fec.f_fec = std::make_unique<H1_FECollection>(order+1, dim);
         fec.c_trace_fec = std::make_unique<H1_Trace_FECollection>(order, dim);
         fec.f_trace_fec = std::make_unique<H1_Trace_FECollection>(order+1, dim);
         break;
      case VecSpace::ND:
         fec.c_fec = std::make_unique<ND_FECollection>(order, dim);
         fec.f_fec = std::make_unique<ND_FECollection>(order+1, dim);
         fec.c_trace_fec = std::make_unique<ND_Trace_FECollection>(order, dim);
         fec.f_trace_fec = std::make_unique<ND_Trace_FECollection>(order+1, dim);
         break;
      case VecSpace::RT:
         fec.c_fec = std::make_unique<RT_FECollection>(order-1, dim);
         fec.f_fec = std::make_unique<RT_FECollection>(order, dim);
         fec.c_trace_fec = std::make_unique<RT_Trace_FECollection>(order-1, dim);
         fec.f_trace_fec = std::make_unique<RT_Trace_FECollection>(order, dim);
         break;
   }
   return fec;
}

template <typename MeshT, typename FESpaceT, typename GridFunctionT>
void CheckTracePRefinementTrueTransfer(MeshT &mesh,
                                       FESpaceT &c_fes, FESpaceT &f_fes,
                                       FESpaceT &c_trace_fes, FESpaceT &f_trace_fes,
                                       const VecSpace vectorspace,
                                       const int dim,
                                       const bool assembleP)
{
   GridFunctionT x_c(&c_fes); x_c = 0.0;
   GridFunctionT x_f(&f_fes); x_f = 0.0;
   GridFunctionT x_trace_c(&c_trace_fes); x_trace_c = 0.0;
   GridFunctionT x_trace_f(&f_trace_fes); x_trace_f = 0.0;

   if (vectorspace == VecSpace::H1)
   {
      FunctionCoefficient cf(sin_func);
      x_c.ProjectCoefficient(cf);
      x_trace_c.ProjectTraceCoefficient(cf);
   }
   else
   {
      VectorFunctionCoefficient vec_cf(dim, &sin_vfunc);
      x_c.ProjectCoefficient(vec_cf);
      switch (vectorspace)
      {
         case VecSpace::VectorH1nodes:
         case VecSpace::VectorH1vdim:
            x_trace_c.ProjectTraceCoefficient(vec_cf);
            break;
         case VecSpace::ND:
            x_trace_c.ProjectTraceCoefficientTangent(vec_cf);
            break;
         case VecSpace::RT:
            x_trace_c.ProjectTraceCoefficientNormal(vec_cf);
            break;
         default:
            break;
      }
   }

   // Generate transfer operators for field and trace spaces
   PRefinementTransferOperator P(c_fes, f_fes, assembleP);
   PRefinementTransferOperator P_trace(c_trace_fes, f_trace_fes, assembleP);

   Vector x_c_true(c_fes.GetTrueVSize());
   Vector x_f_true(f_fes.GetTrueVSize());
   Vector x_trace_c_true(c_trace_fes.GetTrueVSize());
   Vector x_trace_f_true(f_trace_fes.GetTrueVSize());
   x_c.GetTrueDofs(x_c_true);
   x_trace_c.GetTrueDofs(x_trace_c_true);
   P.GetTrueTransferOperator()->Mult(x_c_true, x_f_true);
   P_trace.GetTrueTransferOperator()->Mult(x_trace_c_true, x_trace_f_true);

   x_f.SetFromTrueDofs(x_f_true);
   x_trace_f.SetFromTrueDofs(x_trace_f_true);

   // zero out interior dofs before and after p-ref to compare with trace
   Array<int> vdofs;
   for (int i = 0; i < mesh.GetNE(); i++)
   {
      c_fes.GetElementInteriorVDofs(i, vdofs);
      x_c.SetSubVector(vdofs, 0.0);
      f_fes.GetElementInteriorVDofs(i, vdofs);
      x_f.SetSubVector(vdofs, 0.0);
   }

   // Embed the trace dofs to a field GridFunction for comparison
   Array<int> face_vdofs, trace_vdofs;
   Vector values;
   GridFunctionT x_embedded_trace_c(&c_fes); x_embedded_trace_c = 0.0;
   GridFunctionT x_embedded_trace_f(&f_fes); x_embedded_trace_f = 0.0;
   for (int i = 0; i < mesh.GetNumFaces(); i++)
   {
      c_trace_fes.GetFaceVDofs(i, trace_vdofs);
      x_trace_c.GetSubVector(trace_vdofs, values);
      c_fes.GetFaceVDofs(i, face_vdofs);
      x_embedded_trace_c.SetSubVector(face_vdofs, values);

      f_trace_fes.GetFaceVDofs(i, trace_vdofs);
      x_trace_f.GetSubVector(trace_vdofs, values);
      f_fes.GetFaceVDofs(i, face_vdofs);
      x_embedded_trace_f.SetSubVector(face_vdofs, values);
   }

   x_embedded_trace_c -= x_c;
   REQUIRE(x_embedded_trace_c.Norml2() == MFEM_Approx(0.0));
   x_embedded_trace_f -= x_f;
   REQUIRE(x_embedded_trace_f.Norml2() == MFEM_Approx(0.0));
}

} // namespace


TEST_CASE("Trace PRefinement Serial TrueTransfer", "[Transfer]")
{
   auto simplex = GENERATE(true, false);
   dimension = GENERATE(2, 3);
   constexpr int ne = 4;
   auto order = GENERATE(1,2,3);
   auto vectorspace = GENERATE(VecSpace::H1, VecSpace::VectorH1nodes,
                               VecSpace::VectorH1vdim,
                               VecSpace::ND,VecSpace::RT);
   auto assembleP = GENERATE(false, true);
   auto amr = GENERATE(false, true);

   // Log test case information
   const int total_ne = static_cast<int>(std::pow(ne, dimension));
   CAPTURE(VecSpaceName(vectorspace),dimension, simplex, total_ne, order,
           assembleP);

   Mesh mesh;
   if (dimension == 2)
   {
      Element::Type type = simplex ? Element::TRIANGLE : Element::QUADRILATERAL;
      mesh = Mesh::MakeCartesian2D(ne, ne, type, 1, 1.0, 1.0);
   }
   else
   {
      Element::Type type = simplex ? Element::TETRAHEDRON : Element::HEXAHEDRON;
      mesh = Mesh::MakeCartesian3D(ne, ne, ne, type, 1.0, 1.0, 1.0);
   }

   if (amr) { mesh.RandomRefinement(0.5); }

   auto fec = MakeTraceCollections(vectorspace, order, dimension);

   const int vdim = (vectorspace == VecSpace::VectorH1nodes
                     || vectorspace == VecSpace::VectorH1vdim) ? dimension : 1;
   Ordering::Type ordering = (vectorspace == VecSpace::VectorH1vdim)
                             ? Ordering::byVDIM : Ordering::byNODES;

   FiniteElementSpace c_fes(&mesh, fec.c_fec.get(), vdim, ordering);
   FiniteElementSpace f_fes(&mesh, fec.f_fec.get(), vdim, ordering);
   FiniteElementSpace c_trace_fes(&mesh, fec.c_trace_fec.get(), vdim, ordering);
   FiniteElementSpace f_trace_fes(&mesh, fec.f_trace_fec.get(), vdim, ordering);

   CheckTracePRefinementTrueTransfer<Mesh, FiniteElementSpace, GridFunction>(
      mesh, c_fes, f_fes, c_trace_fes, f_trace_fes, vectorspace, dimension,
      assembleP);
}

void TestGenericTransfer(Mesh *mesh, int order, int lor)
{
   // Define NURBS gridfunction
   NURBSFECollection nurbs_coll(order);
   FiniteElementSpace nurbs_fes(mesh, new NURBSExtension(mesh->NURBSext, order),
                                &nurbs_coll);
   GridFunction nurbs_gf(&nurbs_fes);

   // Define H1 gridfunctions on the same and on the refined mesh
   Mesh lor_mesh = Mesh::MakeRefined(*mesh, lor, BasisType::GaussLobatto);
   H1_FECollection h1_coll(order, mesh->Dimension());
   FiniteElementSpace h1_fes(mesh, &h1_coll);
   FiniteElementSpace lor_fes(&lor_mesh, &h1_coll);
   GridFunction h1_gf(&h1_fes);
   GridFunction lor_gf(&lor_fes);

   // Project coefficient of NURBS gridfunction
   CartesianXCoefficient xcf;
   CartesianYCoefficient ycf;
   ProductCoefficient  cf(xcf, ycf);
   nurbs_gf.ProjectCoefficient(cf);

   // Transfer NURBS gridfunction to H1 gridfunction on the same mesh
   OperatorHandle nurbs_to_h1;
   h1_fes.GetTransferOperator(nurbs_fes, nurbs_to_h1);

   nurbs_to_h1.Ptr()->Mult(nurbs_gf, h1_gf);
   REQUIRE(h1_gf.ComputeL2Error(cf) == MFEM_Approx(0.0));

   // Transfer NURBS gridfunction to H1 gridfunction on the refined mesh
   OperatorHandle nurbs_to_lor;
   lor_fes.GetTransferOperator(nurbs_fes, nurbs_to_lor);

   nurbs_to_lor.Ptr()->Mult(nurbs_gf, lor_gf);
   REQUIRE(lor_gf.ComputeL2Error(cf) == MFEM_Approx(0.0));

   // The true-dof transfer operator falls back to a matrix-free operator
   OperatorHandle t_nurbs_to_lor;
   lor_fes.GetTrueTransferOperator(nurbs_fes, t_nurbs_to_lor);
   REQUIRE(t_nurbs_to_lor.Ptr()->Height() == lor_fes.GetTrueVSize());
   REQUIRE(t_nurbs_to_lor.Ptr()->Width() == nurbs_fes.GetTrueVSize());

   // Same transfer using GenericGridTransfer
   GenericGridTransfer transfer(nurbs_fes, lor_fes);
   const Operator &forward = transfer.ForwardOperator();
   REQUIRE(forward.Height() == lor_fes.GetVSize());
   REQUIRE(forward.Width() == nurbs_fes.GetVSize());

   GridFunction lor_gf2(&lor_fes);
   forward.Mult(nurbs_gf, lor_gf2);
   lor_gf2 -= lor_gf;
   REQUIRE(lor_gf2.Normlinf() == MFEM_Approx(0.0));

   // The backward operator is only supported on the same mesh
   REQUIRE_FALSE(transfer.SupportsBackwardsOperator());
   GenericGridTransfer same_mesh_transfer(nurbs_fes, h1_fes);
   REQUIRE(same_mesh_transfer.SupportsBackwardsOperator());
   GridFunction nurbs_gf2(&nurbs_fes);
   same_mesh_transfer.BackwardOperator().Mult(h1_gf, nurbs_gf2);
   REQUIRE(nurbs_gf2.ComputeL2Error(cf) == MFEM_Approx(0.0, 1e-10, 1e-10));

   // Transfer H1 gridfunction to NURBS gridfunction on the same mesh
   OperatorHandle h1_to_nurbs;
   nurbs_fes.GetTransferOperator(h1_fes, h1_to_nurbs);

   h1_to_nurbs.Ptr()->Mult(h1_gf, nurbs_gf);
   REQUIRE(nurbs_gf.ComputeL2Error(cf) == MFEM_Approx(0.0, 1e-10, 1e-10));
}

TEST_CASE("Generic Transfer Operator", "[Transfer]")
{
   Mesh mesh2d("../../data/square-nurbs.mesh", 1, 1);
   mesh2d.UniformRefinement();

   Mesh mesh3d("../../data/cube-nurbs.mesh", 1, 1);
   mesh3d.UniformRefinement();

   dimension = GENERATE(2, 3);
   int order = GENERATE(2, 3, 4);
   int lor = GENERATE(2, 3);

   if (dimension == 2)
   {
      TestGenericTransfer(&mesh2d, order, lor);
   }
   else
   {
      TestGenericTransfer(&mesh3d, order, lor);
   }
}

TEST_CASE("Generic Transfer Operator -- Vector", "[Transfer]")
{
   dimension = GENERATE(2, 3);
   int order = GENERATE(2, 3, 4);
   int lor = GENERATE(2, 3);
   auto vectorspace = GENERATE(VecSpace::VectorH1vdim, VecSpace::VectorH1nodes,
                               VecSpace::ND, VecSpace::RT);

   INFO("dimension = " << dimension);
   INFO("order = " << order);
   INFO("lor = " << lor);
   INFO("vectorspace = " << static_cast<int>(vectorspace));

   // In 3D, the projection onto the NURBS H(curl) and H(div) spaces of order 4
   // is only accurate to about 1e-8, so these cases are skipped.
   const bool nurbs_hcurl_hdiv =
      (vectorspace == VecSpace::ND || vectorspace == VecSpace::RT);
   if (nurbs_hcurl_hdiv && dimension == 3 && order == 4) { return; }

   Mesh mesh;
   if (dimension == 2)
   {
      mesh = Mesh::LoadFromFile("../../data/square-nurbs.mesh");
   }
   else
   {
      mesh = Mesh::LoadFromFile("../../data/cube-nurbs.mesh");
   }
   mesh.UniformRefinement();

   std::unique_ptr<FiniteElementCollection> nurbs_fec;
   int vdim = 1;
   Ordering::Type ordering = Ordering::byVDIM;
   switch (vectorspace)
   {
      case VecSpace::VectorH1vdim:
         nurbs_fec.reset(new NURBSFECollection(order));
         vdim = dimension;
         ordering = Ordering::byVDIM;
         break;
      case VecSpace::VectorH1nodes:
         nurbs_fec.reset(new NURBSFECollection(order));
         vdim = dimension;
         ordering = Ordering::byNODES;
         break;
      case VecSpace::ND:
         nurbs_fec.reset(new NURBS_HCurlFECollection(order, dimension));
         break;
      case VecSpace::RT:
         nurbs_fec.reset(new NURBS_HDivFECollection(order, dimension));
         break;
      case VecSpace::H1:
         mfem_error("Only for the vector case");
   }

   // Define NURBS gridfunction
   FiniteElementSpace nurbs_fes(&mesh, new NURBSExtension(mesh.NURBSext, order),
                                nurbs_fec.get(), vdim, ordering);
   GridFunction nurbs_gf(&nurbs_fes);

   // Define H1 gridfunction on refined mesh
   Mesh h1_mesh = Mesh::MakeRefined(mesh, lor, BasisType::GaussLobatto);
   H1_FECollection h1_coll(order, mesh.Dimension());
   FiniteElementSpace h1_fes(&h1_mesh, &h1_coll, dimension);
   GridFunction h1_gf(&h1_fes);

   // Project coefficient of NURBS gridfunction
   CartesianXCoefficient xcf;
   CartesianYCoefficient ycf;
   ProductCoefficient  pcf(xcf, ycf);
   VectorArrayCoefficient cf(dimension);
   cf.Set(0, &pcf, false);
   cf.Set(1, &pcf, false);
   if ( dimension == 3 ) { cf.Set(2, &pcf, false); }
   nurbs_gf.ProjectCoefficient(cf);

   // Transfer NURBS gridfunction to H1 gridfunction
   OperatorHandle nurbs_to_h1;
   h1_fes.GetTransferOperator(nurbs_fes, nurbs_to_h1);
   nurbs_to_h1.Ptr()->Mult(nurbs_gf, h1_gf);

   // Check
   REQUIRE(h1_gf.ComputeL2Error(cf) == MFEM_Approx(0.0, 1e-10));
}


TEST_CASE("Generic Transfer Operator -- True dofs", "[Transfer]")
{
   // Coarse mesh with hanging nodes, so that both spaces have a conforming
   // prolongation/restriction, and a refined mesh.
   Mesh mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL);
   mesh.EnsureNCMesh();
   const Array<int> refs({0});
   mesh.GeneralRefinement(refs);
   Mesh fine_mesh(mesh);
   fine_mesh.UniformRefinement();

   // Different FE collections, which both contain the function x*y
   H1_FECollection coarse_fec(2, 2), fine_fec(3, 2);
   FiniteElementSpace coarse_fes(&mesh, &coarse_fec);
   FiniteElementSpace fine_fes(&fine_mesh, &fine_fec);
   REQUIRE(coarse_fes.GetConformingProlongation() != nullptr);
   REQUIRE(fine_fes.GetConformingRestriction() != nullptr);

   CartesianXCoefficient xcf;
   CartesianYCoefficient ycf;
   ProductCoefficient cf(xcf, ycf);
   GridFunction coarse_gf(&coarse_fes);
   coarse_gf.ProjectCoefficient(cf);
   Vector coarse_tdofs;
   coarse_gf.GetTrueDofs(coarse_tdofs);

   const auto type = GENERATE(Operator::MFEM_SPARSEMAT, Operator::ANY_TYPE);
   OperatorHandle T(type);
   fine_fes.GetTrueTransferOperator(coarse_fes, T);
   REQUIRE(T.Ptr()->Height() == fine_fes.GetTrueVSize());
   REQUIRE(T.Ptr()->Width() == coarse_fes.GetTrueVSize());

   Vector fine_tdofs(fine_fes.GetTrueVSize());
   T.Ptr()->Mult(coarse_tdofs, fine_tdofs);
   GridFunction fine_gf(&fine_fes);
   fine_gf.SetFromTrueDofs(fine_tdofs);
   REQUIRE(fine_gf.ComputeL2Error(cf) == MFEM_Approx(0.0));
}


TEST_CASE("Uniform pyramid refinement transfer", "[Transfer][Pyramid]")
{
   dimension = 3;
   const int pyr_type = GENERATE(0, 1);
   CAPTURE(pyr_type);

   Mesh coarse_mesh("../../data/ref-pyramid.mesh");
   Mesh fine_mesh(coarse_mesh);
   H1_FECollection fec(2, dimension, BasisType::GaussLobatto, pyr_type);
   FiniteElementSpace fes(&fine_mesh, &fec);
   GridFunction x(&fes);
   FunctionCoefficient func_coeff([](const Vector &X)
   {
      return X[0]*X[0] + X[1]*X[1] + X[2]*X[2] +
             X[0]*X[1] + X[1]*X[2];
   });
   x.ProjectCoefficient(func_coeff);
   // Both order-two pyramid bases represent this quadratic field exactly.
   REQUIRE(x.ComputeL2Error(func_coeff) < 1e-12);

   fine_mesh.UniformRefinement();

   // One pyramid refines into ten children in total.
   REQUIRE(fine_mesh.GetNE() == 10);
   int num_pyramids = 0;
   int num_tets = 0;
   for (int i = 0; i < fine_mesh.GetNE(); i++)
   {
      num_pyramids += fine_mesh.GetElementType(i) == Element::PYRAMID;
      num_tets += fine_mesh.GetElementType(i) == Element::TETRAHEDRON;
   }
   // Six children retain the parent's pyramid geometry.
   REQUIRE(num_pyramids == 6);
   // The other four children are tetrahedra.
   REQUIRE(num_tets == 4);

   const CoarseFineTransformations &trans = fine_mesh.GetRefinementTransforms();
   // Each child has a refinement embedding.
   REQUIRE(trans.embeddings.Size() == 10);
   const DenseMatrixStack &pmats =
      trans.point_matrices[Geometry::PYRAMID];
   // The pyramid parent has a point matrix for each child.
   REQUIRE(pmats.SizeK() == 10);
   for (int i = 0; i < trans.embeddings.Size(); i++)
   {
      // Every child belongs to the sole coarse element.
      REQUIRE(trans.embeddings[i].parent == 0);
      // The embedding records the parent's geometry, even for tetrahedra.
      REQUIRE(trans.embeddings[i].geom == Geometry::PYRAMID);
      // Child order matches the point-matrix stack index.
      REQUIRE(trans.embeddings[i].matrix == i);
      // Embeddings use three reference-space coordinates.
      REQUIRE(pmats.SizeI(i) == 3);
      // Pyramid children have five vertices; tetrahedra have four.
      REQUIRE(pmats.SizeJ(i) == (i < 6 ? 5 : 4));
   }

   fes.Update();
   x.Update();

   GridFunction exact(&fes);
   exact.ProjectCoefficient(func_coeff);
   x -= exact;
   // Updating the FE space and grid function preserves the quadratic field.
   REQUIRE(x.Normlinf() == Approx(0.0).margin(1e-12));

   FiniteElementSpace coarse_fes(&coarse_mesh, &fec);
   FiniteElementSpace fine_fes(&fine_mesh, &fec);
   GridFunction fine_x(&fine_fes);
   GridFunction coarse_x(&coarse_fes);
   GridFunction coarse_exact(&coarse_fes);
   fine_x.ProjectCoefficient(func_coeff);
   coarse_exact.ProjectCoefficient(func_coeff);

   InterpolationGridTransfer transfer(coarse_fes, fine_fes);
   transfer.BackwardOperator().Mult(fine_x, coarse_x);
   coarse_x -= coarse_exact;
   // Backward interpolation recovers the field on the coarse pyramid.
   REQUIRE(coarse_x.Normlinf() == Approx(0.0).margin(1e-12));

   OperatorHandle matrix_free(Operator::ANY_TYPE);
   OperatorHandle sparse(Operator::MFEM_SPARSEMAT);
   fine_fes.GetTransferOperator(coarse_fes, matrix_free);
   fine_fes.GetTransferOperator(coarse_fes, sparse);

   Vector coarse_values(coarse_fes.GetVSize());
   for (int i = 0; i < coarse_values.Size(); i++)
   {
      coarse_values(i) = (i%7 - 3)/7.0;
   }
   Vector matrix_free_values(fine_fes.GetVSize());
   Vector sparse_values(fine_fes.GetVSize());
   matrix_free->Mult(coarse_values, matrix_free_values);
   sparse->Mult(coarse_values, sparse_values);
   sparse_values -= matrix_free_values;
   // Sparse and matrix-free transfers agree for arbitrary coarse DOF values.
   REQUIRE(sparse_values.Normlinf() == Approx(0.0).margin(1e-12));
}

TEST_CASE("Uniform refinement transfer with mixed pyramid parents",
          "[Transfer][Pyramid]")
{
   const int pyr_type = GENERATE(0, 1);
   CAPTURE(pyr_type);

   Mesh coarse_mesh("../../data/l-mixed.mesh");
   Mesh fine_mesh(coarse_mesh);
   // Coarse elements have valid orientations.
   REQUIRE(coarse_mesh.CheckElementOrientation(false) == 0);
   // The coarse boundary faces are oriented consistently.
   REQUIRE(coarse_mesh.CheckBdrElementOrientation(false) == 0);
   H1_FECollection fec(2, 3, BasisType::GaussLobatto, pyr_type);
   FiniteElementSpace coarse_fes(&coarse_mesh, &fec);

   fine_mesh.UniformRefinement();
   // Refinement preserves positive element orientations.
   REQUIRE(fine_mesh.CheckElementOrientation(false) == 0);
   // Refinement preserves boundary-face orientations.
   REQUIRE(fine_mesh.CheckBdrElementOrientation(false) == 0);
   // Four pyramids, four wedges, and a final pyramid have different child
   // counts, so the final parent's children begin at offset 72.
   // The mixed coarse mesh has nine parents.
   REQUIRE(coarse_mesh.GetNE() == 9);
   // Five pyramids and four wedges produce 82 children.
   REQUIRE(fine_mesh.GetNE() == 82);
   const CoarseFineTransformations &trans = fine_mesh.GetRefinementTransforms();
   // Every fine element has an embedding.
   REQUIRE(trans.embeddings.Size() == fine_mesh.GetNE());

   int child_offset = 0;
   for (int parent = 0; parent < coarse_mesh.GetNE(); parent++)
   {
      const Geometry::Type geom = coarse_mesh.GetElementBaseGeometry(parent);
      const bool pyramid = parent < 4 || parent == 8;
      // The interleaved final pyramid must retain its own parent geometry.
      REQUIRE(geom == (pyramid ? Geometry::PYRAMID : Geometry::PRISM));
      const int num_children = pyramid ? 10 : 8;
      const DenseMatrixStack &pmats = trans.point_matrices[geom];
      for (int local = 0; local < num_children; local++)
      {
         const int child = child_offset + local;
         const Embedding &embedding = trans.embeddings[child];
         const Geometry::Type child_geom = pyramid ?
                                           (local < 6 ? Geometry::PYRAMID : Geometry::TETRAHEDRON) :
                                           Geometry::PRISM;
         CAPTURE(parent, child, local);
         // Children retain the correct parent across changing offsets.
         REQUIRE(embedding.parent == parent);
         // Embeddings record the parent geometry, including tetrahedral children.
         REQUIRE(embedding.geom == geom);
         // Each parent's child order selects the matching reference embedding.
         REQUIRE(embedding.matrix == local);
         // Child geometries follow the pyramid or wedge refinement pattern.
         REQUIRE(fine_mesh.GetElementBaseGeometry(child) == child_geom);
         // Reference point matrices have three coordinates per vertex.
         REQUIRE(pmats.SizeI(local) == 3);
         // Matrix widths match each child's number of vertices.
         REQUIRE(pmats.SizeJ(local) ==
                 (child_geom == Geometry::PYRAMID ? 5 :
                  child_geom == Geometry::TETRAHEDRON ? 4 : 6));
      }
      child_offset += num_children;
   }
   // All children are accounted for, including the last pyramid's ten.
   REQUIRE(child_offset == fine_mesh.GetNE());

   FiniteElementSpace fine_fes(&fine_mesh, &fec);
   OperatorHandle matrix_free(Operator::ANY_TYPE);
   OperatorHandle sparse(Operator::MFEM_SPARSEMAT);
   fine_fes.GetTransferOperator(coarse_fes, matrix_free);
   fine_fes.GetTransferOperator(coarse_fes, sparse);

   Vector coarse_values(coarse_fes.GetVSize());
   for (int i = 0; i < coarse_values.Size(); i++)
   {
      coarse_values(i) = (i%11 - 5)/11.0;
   }
   Vector fine_values(fine_fes.GetVSize());
   Vector sparse_values(fine_fes.GetVSize());
   matrix_free->Mult(coarse_values, fine_values);
   sparse->Mult(coarse_values, sparse_values);
   sparse_values -= fine_values;
   // Explicit and matrix-free transfers agree for arbitrary coarse values.
   REQUIRE(sparse_values.Normlinf() == Approx(0.0).margin(1e-11));

   Mesh update_mesh(coarse_mesh);
   FiniteElementSpace update_fes(&update_mesh, &fec);
   GridFunction update_values(&update_fes);
   update_values = coarse_values;
   update_mesh.UniformRefinement();
   update_fes.Update();
   update_values.Update();
   update_values -= fine_values;
   // Updating a mixed-parent FE space applies the same refinement transfer.
   REQUIRE(update_values.Normlinf() == Approx(0.0).margin(1e-11));

   InterpolationGridTransfer transfer(coarse_fes, fine_fes);
   Vector coarse_recovered(coarse_fes.GetVSize());
   transfer.BackwardOperator().Mult(fine_values, coarse_recovered);
   coarse_recovered -= coarse_values;
   // Derefinement is a left inverse across both parent reference types.
   REQUIRE(coarse_recovered.Normlinf() == Approx(0.0).margin(1e-11));

   L2_FECollection dg_fec(2, 3, BasisType::GaussLegendre,
                          FiniteElement::VALUE, pyr_type);
   FiniteElementSpace dg_fes(&coarse_mesh, &dg_fec);
   GridFunction parent_values(&dg_fes);
   Array<int> parent_dofs;
   for (int parent = 0; parent < coarse_mesh.GetNE(); parent++)
   {
      dg_fes.GetElementDofs(parent, parent_dofs);
      for (int i = 0; i < parent_dofs.Size(); i++)
      {
         parent_values(parent_dofs[i]) = parent + 1.0;
      }
   }
   GridFunctionCoefficient parent_coefficient(&parent_values);
   for (int child = 0; child < fine_mesh.GetNE(); child++)
   {
      ElementTransformation &T = *fine_mesh.GetElementTransformation(child);
      const IntegrationRule &ir =
         IntRules.Get(fine_mesh.GetElementBaseGeometry(child), 3);
      const int parent = trans.embeddings[child].parent;
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         T.SetIntPoint(&ip);
         // A coarse-grid coefficient selects the right parent for every child.
         REQUIRE(parent_coefficient.Eval(T, ip) ==
                 Approx(parent + 1.0).margin(1e-12));
      }
   }

}

TEST_CASE("L2 projection on mixed pyramid parents", "[Transfer][Pyramid]")
{
   const int pyr_type = GENERATE(0, 1);
   const bool continuous = GENERATE(false, true);
   CAPTURE(pyr_type, continuous);

   Mesh coarse_mesh("../../data/l-mixed.mesh");
   Mesh fine_mesh(coarse_mesh);
   fine_mesh.UniformRefinement();

   // The order-two H1 lumped mass has zero rows on this wedge-containing mesh;
   // order one gives a well-defined continuous projection. The L2 case retains
   // order two to exercise the different pyramid and tetrahedron DOF counts.
   std::unique_ptr<FiniteElementCollection> fec;
   if (continuous)
   {
      fec.reset(new H1_FECollection(1, 3, BasisType::GaussLobatto, pyr_type));
   }
   else
   {
      fec.reset(new L2_FECollection(2, 3, BasisType::GaussLegendre,
                                    FiniteElement::VALUE, pyr_type));
   }
   FiniteElementSpace coarse_fes(&coarse_mesh, fec.get());
   FiniteElementSpace fine_fes(&fine_mesh, fec.get());
   ConstantCoefficient one(1.0);
   GridFunction coarse_constant(&coarse_fes);
   GridFunction fine_constant(&fine_fes);
   GridFunction projected(&fine_fes);
   coarse_constant.ProjectCoefficient(one);
   fine_constant.ProjectCoefficient(one);

   L2ProjectionGridTransfer standard(coarse_fes, fine_fes);
   standard.ForwardOperator().Mult(coarse_constant, projected);
   projected -= fine_constant;
   // Standard projection preserves constants across both parent geometries.
   REQUIRE(projected.Normlinf() == Approx(0.0).margin(1e-11));

   FunctionCoefficient probe([](const Vector &X)
   {
      return X[0] + 2.0*X[1] - X[2] + X[0]*X[1];
   });
   GridFunction coarse_probe(&coarse_fes);
   GridFunction fine_standard(&fine_fes);
   GridFunction fine_ea(&fine_fes);
   coarse_probe.ProjectCoefficient(probe);
   L2ProjectionGridTransfer ea_requested(coarse_fes, fine_fes);
   ea_requested.UseEA(true);
   standard.ForwardOperator().Mult(coarse_probe, fine_standard);
   ea_requested.ForwardOperator().Mult(coarse_probe, fine_ea);
   fine_ea -= fine_standard;
   // EA requests fall back to standard assembly on the mixed mesh.
   REQUIRE(fine_ea.Normlinf() == Approx(0.0).margin(1e-11));
}

TEST_CASE("Uniform refinement with legacy RT0 collection", "[Transfer]")
{
   const bool simplex = GENERATE(false, true);
   CAPTURE(simplex);

   const Element::Type element_type = simplex ? Element::TRIANGLE :
                                      Element::QUADRILATERAL;
   Mesh mesh = Mesh::MakeCartesian2D(
                  2, 2, element_type, true, 1.0, 1.0);
   RT0_2DFECollection fec;
   FiniteElementSpace fes(&mesh, &fec);

   Vector constant(2);
   constant[0] = 1.0;
   constant[1] = -2.0;
   VectorConstantCoefficient coefficient(constant);
   GridFunction x(&fes);
   x.ProjectCoefficient(coefficient);

   mesh.UniformRefinement();
   fes.Update();
   x.Update();

   GridFunction exact(&fes);
   exact.ProjectCoefficient(coefficient);
   x -= exact;
   // Same-geometry refinement transfers legacy RT0 values correctly.
   REQUIRE(x.Normlinf() == Approx(0.0).margin(1e-12));
}

TEST_CASE("L2 projection transfer with mixed pyramid children",
          "[Transfer][Pyramid]")
{
   dimension = 3;
   coeff_order = 1;
   const int pyr_type = GENERATE(0, 1);
   const bool continuous = GENERATE(false, true);
   const bool use_ea = GENERATE(false, true);
   CAPTURE(pyr_type, continuous, use_ea);

   std::unique_ptr<FiniteElementCollection> fec;
   if (continuous)
   {
      fec.reset(new H1_FECollection(2, dimension, BasisType::GaussLobatto,
                                    pyr_type));
   }
   else
   {
      fec.reset(new L2_FECollection(2, dimension, BasisType::GaussLegendre,
                                    FiniteElement::VALUE, pyr_type));
   }

   Mesh coarse_mesh("../../data/ref-pyramid.mesh");
   Mesh fine_mesh(coarse_mesh);
   fine_mesh.UniformRefinement();
   FiniteElementSpace coarse_fes(&coarse_mesh, fec.get());
   FiniteElementSpace fine_fes(&fine_mesh, fec.get());
   FunctionCoefficient func_coeff(&coeff);
   // The H1 transfer uses a lumped fine-mesh mass matrix. It preserves
   // constants exactly, but does not generally reproduce nonconstant fields.
   ConstantCoefficient constant_coeff(1.0);
   Coefficient *test_coeff = continuous ?
                             static_cast<Coefficient*>(&constant_coeff) :
                             static_cast<Coefficient*>(&func_coeff);
   FunctionCoefficient coarse_probe_coeff([](const Vector &X)
   {
      return X[0] + 2.0*X[1] - X[2] + X[0]*X[1];
   });
   FunctionCoefficient fine_probe_coeff([](const Vector &X)
   {
      return X[0]*X[0] - X[1]*X[2] + 0.5*X[2];
   });

   GridFunction coarse_x(&coarse_fes);
   GridFunction fine_x(&fine_fes);
   GridFunction fine_exact(&fine_fes);
   GridFunction coarse_recovered(&coarse_fes);
   GridFunction coarse_exact(&coarse_fes);
   GridFunction coarse_probe(&coarse_fes);
   GridFunction fine_probe(&fine_fes);
   GridFunction coarse_transpose(&coarse_fes);
   GridFunction fine_transpose(&fine_fes);
   coarse_x.ProjectCoefficient(*test_coeff);
   fine_exact.ProjectCoefficient(*test_coeff);
   coarse_exact.ProjectCoefficient(*test_coeff);
   coarse_probe.ProjectCoefficient(coarse_probe_coeff);
   fine_probe.ProjectCoefficient(fine_probe_coeff);

   L2ProjectionGridTransfer transfer(coarse_fes, fine_fes);
   transfer.UseEA(use_ea);
   const Operator &forward = transfer.ForwardOperator();
   forward.Mult(coarse_x, fine_x);
   fine_x -= fine_exact;
   // The chosen H1 constant or L2 linear field transfers exactly.
   REQUIRE(fine_x.Normlinf() == Approx(0.0).margin(1e-11));
   forward.Mult(coarse_probe, fine_x);
   forward.MultTranspose(fine_probe, coarse_transpose);
   // Forward multiplication and its transpose are adjoints on nonconstant data.
   REQUIRE(InnerProduct(fine_x, fine_probe) ==
           Approx(InnerProduct(coarse_probe, coarse_transpose)).epsilon(1e-11));

   if (use_ea)
   {
      L2ProjectionGridTransfer standard_transfer(coarse_fes, fine_fes);
      GridFunction fine_standard(&fine_fes);
      standard_transfer.ForwardOperator().Mult(coarse_probe, fine_standard);
      fine_standard -= fine_x;
      // Unsupported EA agrees with standard assembly on nonconstant data.
      REQUIRE(fine_standard.Normlinf() == Approx(0.0).margin(1e-11));
   }

   const Operator &backward = transfer.BackwardOperator();
   backward.Mult(fine_exact, coarse_recovered);
   coarse_recovered -= coarse_exact;
   // Backward transfer recovers the chosen field on the coarse mesh.
   REQUIRE(coarse_recovered.Normlinf() == Approx(0.0).margin(1e-11));
   backward.Mult(fine_probe, coarse_recovered);
   backward.MultTranspose(coarse_probe, fine_transpose);
   // Backward multiplication and its transpose are also adjoints.
   REQUIRE(InnerProduct(coarse_recovered, coarse_probe) ==
           Approx(InnerProduct(fine_probe, fine_transpose)).epsilon(1e-11));
}

TEST_CASE("L2 projection EA falls back for triangle bases", "[Transfer]")
{
   dimension = 2;
   coeff_order = 1;
   const bool continuous = GENERATE(false, true);
   CAPTURE(continuous);

   std::unique_ptr<FiniteElementCollection> fec;
   if (continuous)
   {
      fec.reset(new H1_FECollection(2, dimension));
   }
   else
   {
      fec.reset(new L2_FECollection(2, dimension));
   }

   Mesh coarse_mesh = Mesh::MakeCartesian2D(
                         1, 1, Element::TRIANGLE, true, 1.0, 1.0);
   Mesh fine_mesh(coarse_mesh);
   fine_mesh.UniformRefinement();
   FiniteElementSpace coarse_fes(&coarse_mesh, fec.get());
   FiniteElementSpace fine_fes(&fine_mesh, fec.get());
   // The coarse triangle space cannot use the tensor-basis EA kernels.
   REQUIRE_FALSE(UsesTensorBasis(coarse_fes));
   // Refinement does not change that basis restriction.
   REQUIRE_FALSE(UsesTensorBasis(fine_fes));

   FunctionCoefficient func_coeff(&coeff);
   GridFunction coarse_x(&coarse_fes);
   GridFunction fine_ref(&fine_fes);
   GridFunction fine_ea(&fine_fes);
   GridFunction coarse_ref(&coarse_fes);
   GridFunction coarse_ea(&coarse_fes);
   coarse_x.ProjectCoefficient(func_coeff);

   L2ProjectionGridTransfer standard_transfer(coarse_fes, fine_fes);
   L2ProjectionGridTransfer ea_transfer(coarse_fes, fine_fes);
   ea_transfer.UseEA(true);
   standard_transfer.ForwardOperator().Mult(coarse_x, fine_ref);
   ea_transfer.ForwardOperator().Mult(coarse_x, fine_ea);
   standard_transfer.BackwardOperator().Mult(fine_ref, coarse_ref);
   ea_transfer.BackwardOperator().Mult(fine_ref, coarse_ea);

   fine_ea -= fine_ref;
   coarse_ea -= coarse_ref;
   // Requesting EA gives the standard forward transfer result.
   REQUIRE(fine_ea.Normlinf() == Approx(0.0).margin(1e-12));
   // The backward operator uses the same standard-assembly fallback.
   REQUIRE(coarse_ea.Normlinf() == Approx(0.0).margin(1e-12));
}

TEST_CASE("Uniform refinement uses active parent geometries", "[Transfer]")
{
   QuadraticFECollection fec;
   Mesh mesh = Mesh::MakeCartesian3D(
                  1, 1, 1, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
   FiniteElementSpace fes(&mesh, &fec);
   GridFunction x(&fes);
   x = 1.0;

   mesh.UniformRefinement();
   const CoarseFineTransformations &trans = mesh.GetRefinementTransforms();
   Array<Geometry::Type> parent_geometries;
   trans.GetParentGeometries(parent_geometries);
   // The hex-only mesh has one active parent geometry.
   REQUIRE(parent_geometries.Size() == 1);
   // That active geometry is a cube.
   REQUIRE(parent_geometries[0] == Geometry::CUBE);
   // An unused pyramid point-matrix stack is nevertheless populated.
   REQUIRE(trans.point_matrices[Geometry::PYRAMID].SizeK() > 0);

   fes.Update();
   x.Update();

   Mesh coarse_mesh = Mesh::MakeCartesian3D(
                         1, 1, 1, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
   Mesh fine_mesh(coarse_mesh);
   fine_mesh.UniformRefinement();
   FiniteElementSpace coarse_fes(&coarse_mesh, &fec);
   FiniteElementSpace fine_fes(&fine_mesh, &fec);
   InterpolationGridTransfer transfer(coarse_fes, fine_fes);
   const Operator &forward = transfer.ForwardOperator();
   const Operator &backward = transfer.BackwardOperator();
   // The forward operator maps into the refined FE space.
   REQUIRE(forward.Height() == fine_fes.GetVSize());
   // Its input comes from the coarse FE space.
   REQUIRE(forward.Width() == coarse_fes.GetVSize());
   // The backward operator maps into the coarse FE space.
   REQUIRE(backward.Height() == coarse_fes.GetVSize());
   // Its input comes from the refined FE space.
   REQUIRE(backward.Width() == fine_fes.GetVSize());

   InterpolationGridTransfer assembled_transfer(coarse_fes, fine_fes);
   assembled_transfer.SetOperatorType(Operator::MFEM_SPARSEMAT);
   const Operator &assembled_forward = assembled_transfer.ForwardOperator();
   // Sparse assembly also creates all refined output rows.
   REQUIRE(assembled_forward.Height() == fine_fes.GetVSize());
   // Sparse assembly retains the correct coarse input size.
   REQUIRE(assembled_forward.Width() == coarse_fes.GetVSize());
}

Mesh MakeH1TransferMesh()
{
   Mesh mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL,
                                     true, 1.0, 1.0);
   mesh.EnsureNCMesh();
   Array<int> refine;
   refine.Append(0);
   mesh.GeneralRefinement(refine);
   return mesh;
}

void CheckH1L2Projection(FiniteElementSpace &coarse_fes,
                         FiniteElementSpace &fine_fes)
{
   const bool use_ea = GENERATE(false, true);
   const bool weighted = GENERATE(false, true);
   CAPTURE(use_ea, weighted);
   FunctionCoefficient rho([](const Vector &p) { return 1 + p(0) + 2*p(1); });
   CoefficientWithOrder weight = weighted ? CoefficientWithOrder(rho) : nullptr;
   L2ProjectionGridTransfer transfer(coarse_fes, fine_fes, weight, weight);
   L2ProjectionGridTransfer assembled(coarse_fes, fine_fes, weight, weight);
   transfer.UseEA(use_ea);
   const Operator &forward = transfer.TrueForwardOperator();
   Vector x(coarse_fes.GetTrueVSize()), y(fine_fes.GetTrueVSize());
   Vector expected(y.Size()), round_trip(x.Size());

   x = 1.0;
   forward.Mult(x, y);
   y -= 1.0;
   CHECK(y.Normlinf() < 1e-12);

   x.Randomize(1);
   forward.Mult(x, y);
   assembled.TrueForwardOperator().Mult(x, expected);
   y -= expected;
   CHECK(y.Normlinf() < 1e-12);

   transfer.TrueBackwardOperator().Mult(expected, round_trip);
   round_trip -= x;
   CHECK(round_trip.Normlinf() < 1e-10);
}

TEST_CASE("H1 L2 projection on a nonconforming mesh", "[Transfer]")
{
   Mesh coarse_mesh = MakeH1TransferMesh();
   Mesh fine_mesh(coarse_mesh);
   fine_mesh.UniformRefinement();
   H1_FECollection coarse_fec(2, 2), fine_fec(1, 2);
   FiniteElementSpace coarse_fes(&coarse_mesh, &coarse_fec);
   FiniteElementSpace fine_fes(&fine_mesh, &fine_fec);
   CheckH1L2Projection(coarse_fes, fine_fes);
}

#ifdef MFEM_USE_MPI

TEST_CASE("Parallel L2 projection EA with an empty rank",
          "[Transfer][Parallel]")
{
   if (Mpi::WorldSize() != 2)
   {
      SUCCEED("Run with two MPI ranks");
      return;
   }

   Mesh mesh = Mesh::MakeCartesian3D(
                  1, 1, 1, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
   ParMesh coarse_mesh(MPI_COMM_WORLD, mesh);
   ParMesh fine_mesh(coarse_mesh);
   fine_mesh.UniformRefinement();

   int local_ne = coarse_mesh.GetNE();
   int min_ne, max_ne;
   MPI_Allreduce(&local_ne, &min_ne, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   MPI_Allreduce(&local_ne, &max_ne, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
   // One rank has no parent elements.
   REQUIRE(min_ne == 0);
   // The other rank owns the sole hexahedron.
   REQUIRE(max_ne == 1);

   H1_FECollection fec(1, 3);
   ParFiniteElementSpace coarse_fes(&coarse_mesh, &fec);
   ParFiniteElementSpace fine_fes(&fine_mesh, &fec);
   L2ProjectionGridTransfer transfer(coarse_fes, fine_fes);
   transfer.UseEA(true);
   Vector coarse(coarse_fes.GetTrueVSize());
   Vector fine(fine_fes.GetTrueVSize());
   coarse = 1.0;
   transfer.TrueForwardOperator().Mult(coarse, fine);
   fine -= 1.0;
   real_t local_error = fine.Normlinf();
   real_t global_error;
   MPI_Allreduce(&local_error, &global_error, 1, MFEM_MPI_REAL_T,
                 MPI_MAX, MPI_COMM_WORLD);
   // EA preserves a constant even when a rank has no local elements.
   REQUIRE(global_error == Approx(0.0).margin(1e-12));
}

TEST_CASE("Parallel H1 L2 projection on a nonconforming mesh",
          "[Transfer][Parallel]")
{
   if (Mpi::WorldSize() > 4)
   {
      SUCCEED("Run with at most four MPI ranks for this small mesh");
      return;
   }
   Mesh mesh = MakeH1TransferMesh();
   ParMesh coarse_mesh(MPI_COMM_WORLD, mesh);
   ParMesh fine_mesh(coarse_mesh);
   fine_mesh.UniformRefinement();
   H1_FECollection coarse_fec(2, 2), fine_fec(1, 2);
   ParFiniteElementSpace coarse_fes(&coarse_mesh, &coarse_fec);
   ParFiniteElementSpace fine_fes(&fine_mesh, &fine_fec);
   CheckH1L2Projection(coarse_fes, fine_fes);
}

TEST_CASE("Parallel Transfer", "[Transfer][Parallel]")
{
   auto simplex = GENERATE(true, false);
   auto geometric = GENERATE(true, false);
   dimension = GENERATE(2, 3);
   int ne = 4;
   int order = 2;

   int fineOrder = geometric ? order : 2 * order;
   int num_procs, myid;
   MPI_Comm_size(MPI_COMM_WORLD, &num_procs);
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);

   // Log test case information
   int total_ne = static_cast<int>(std::pow(ne, dimension));
   CAPTURE(dimension, simplex, total_ne, order, fineOrder, geometric);

   coeff_order = 1;

   Mesh mesh;
   if (dimension == 2)
   {
      Element::Type type = simplex ? Element::TRIANGLE : Element::QUADRILATERAL;
      mesh = Mesh::MakeCartesian2D(ne, ne, type, 1, 1.0, 1.0);
   }
   else
   {
      Element::Type type = simplex ? Element::TETRAHEDRON : Element::HEXAHEDRON;
      mesh = Mesh::MakeCartesian3D(ne, ne, ne, type, 1.0, 1.0, 1.0);
   }

   Mesh fineMesh(mesh);
   if (geometric)
   {
      fineMesh.UniformRefinement();
   }

   ParMesh *pmesh = new ParMesh(MPI_COMM_WORLD, mesh);
   ParMesh pfineMesh(MPI_COMM_WORLD, mesh);
   if (geometric)
   {
      pfineMesh.UniformRefinement();
   }

   FiniteElementCollection *c_h1_fec =
      new H1_FECollection(order, dimension);
   FiniteElementCollection *f_h1_fec = geometric ? c_h1_fec : new
                                       H1_FECollection(fineOrder, dimension);

   constexpr int vdim = 1;

   double referenceRestrictionValue = 0.0;

   // Compute reference values in serial
   {
      FiniteElementSpace* c_h1_fespace = new FiniteElementSpace(&mesh, c_h1_fec,
                                                                vdim);
      FiniteElementSpace* f_h1_fespace = new FiniteElementSpace(&fineMesh,
                                                                f_h1_fec, vdim);

      Operator* transferOperator = new TransferOperator(*c_h1_fespace,
                                                        *f_h1_fespace);
      GridFunction X(c_h1_fespace);
      GridFunction Y(f_h1_fespace);

      FunctionCoefficient funcCoeff(&coeff);
      Y.ProjectCoefficient(funcCoeff);
      X = 0.0;

      transferOperator->MultTranspose(Y, X);

      referenceRestrictionValue = std::sqrt(InnerProduct(X, X));

      delete transferOperator;
      delete f_h1_fespace;
      delete c_h1_fespace;
   }

   ParFiniteElementSpace* c_h1_fespace = new ParFiniteElementSpace(pmesh,
                                                                   c_h1_fec,
                                                                   vdim);
   ParFiniteElementSpace* f_h1_fespace = new ParFiniteElementSpace(&pfineMesh,
                                                                   f_h1_fec,
                                                                   vdim);

   Operator* transferOperator = new TrueTransferOperator(*c_h1_fespace,
                                                         *f_h1_fespace);
   ParGridFunction X(c_h1_fespace);
   ParGridFunction Y_exact(f_h1_fespace);
   ParGridFunction Y(f_h1_fespace);
   FunctionCoefficient funcCoeff(&coeff);
   X.ProjectCoefficient(funcCoeff);
   Y_exact.ProjectCoefficient(funcCoeff);

   Y = 0.0;

   Vector X_true(c_h1_fespace->GetTrueVSize());
   Vector Y_true(f_h1_fespace->GetTrueVSize());

   c_h1_fespace->GetRestrictionMatrix()->Mult(X, X_true);
   transferOperator->Mult(X_true, Y_true);
   f_h1_fespace->GetProlongationMatrix()->Mult(Y_true, Y);

   Y -= Y_exact;
   REQUIRE(Y.Norml2() < 1e-12 * Y_exact.Norml2());

   f_h1_fespace->GetRestrictionMatrix()->Mult(Y_exact, Y_true);
   transferOperator->MultTranspose(Y_true, X_true);

   double restrictionValue = std::sqrt(InnerProduct(MPI_COMM_WORLD, X_true,
                                                    X_true));
   REQUIRE(std::abs(restrictionValue - referenceRestrictionValue) < 1e-12 *
           std::abs(referenceRestrictionValue));

   delete transferOperator;
   delete f_h1_fespace;
   delete c_h1_fespace;
   if (!geometric) { delete f_h1_fec; }
   delete c_h1_fec;
   delete pmesh;
}

TEST_CASE("Parallel InterpolationGridTransfer Round Trip",
          "[Transfer][Parallel]")
{
   auto simplex = GENERATE(true, false);
   dimension = 3;
   const int order = 2;
   const int ne = 2;
   CAPTURE(simplex, order);

   Element::Type type = simplex ? Element::TETRAHEDRON : Element::HEXAHEDRON;
   Mesh mesh = Mesh::MakeCartesian3D(ne, ne, ne, type, 1.0, 1.0, 1.0);
   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   ParMesh pfineMesh(pmesh);
   pfineMesh.UniformRefinement();

   ND_FECollection fec(order, dimension);
   ParFiniteElementSpace c_fespace(&pmesh, &fec);
   ParFiniteElementSpace f_fespace(&pfineMesh, &fec);

   ParGridFunction X(&c_fespace), Y(&f_fespace), X_rt(&c_fespace);
   coeff_order = 1;
   VectorFunctionCoefficient funcCoeff(dimension, &vectorcoeff);
   X.ProjectCoefficient(funcCoeff);

   InterpolationGridTransfer transfer(c_fespace, f_fespace);
   transfer.ForwardOperator().Mult(X, Y);
   transfer.BackwardOperator().Mult(Y, X_rt);

   X_rt -= X;
   const real_t err_norm = std::sqrt(InnerProduct(MPI_COMM_WORLD, X_rt, X_rt));
   const real_t X_norm = std::sqrt(InnerProduct(MPI_COMM_WORLD, X, X));
   REQUIRE(err_norm < 1e-12 * X_norm);
}

TEST_CASE("Trace PRefinement Parallel TrueTransfer", "[Transfer][Parallel]")
{
   auto simplex = GENERATE(true, false);
   dimension = GENERATE(2, 3);
   constexpr int ne = 4;
   auto order = GENERATE(1,2,3);
   auto vectorspace = GENERATE(VecSpace::H1, VecSpace::VectorH1nodes,
                               VecSpace::VectorH1vdim,
                               VecSpace::ND,VecSpace::RT);
   auto assembleP = GENERATE(true, false);

   auto amr = GENERATE(true, false);

   // Log test case information
   const int total_ne = static_cast<int>(std::pow(ne, dimension));
   CAPTURE(VecSpaceName(vectorspace),dimension, simplex, total_ne, order,
           assembleP);

   Mesh mesh;
   if (dimension == 2)
   {
      Element::Type type = simplex ? Element::TRIANGLE : Element::QUADRILATERAL;
      mesh = Mesh::MakeCartesian2D(ne, ne, type, 1, 1.0, 1.0);
   }
   else
   {
      Element::Type type = simplex ? Element::TETRAHEDRON : Element::HEXAHEDRON;
      mesh = Mesh::MakeCartesian3D(ne, ne, ne, type, 1.0, 1.0, 1.0);
   }

   if (amr) { mesh.EnsureNCMesh(true); }

   ParMesh pmesh(MPI_COMM_WORLD, mesh);

   if (amr) { pmesh.RandomRefinement(0.5); }

   auto fec = MakeTraceCollections(vectorspace, order, dimension);

   const int vdim = (vectorspace == VecSpace::VectorH1nodes
                     || vectorspace == VecSpace::VectorH1vdim) ? dimension : 1;
   Ordering::Type ordering = (vectorspace == VecSpace::VectorH1vdim)
                             ? Ordering::byVDIM : Ordering::byNODES;

   ParFiniteElementSpace c_fes(&pmesh, fec.c_fec.get(), vdim, ordering);
   ParFiniteElementSpace f_fes(&pmesh, fec.f_fec.get(), vdim, ordering);
   ParFiniteElementSpace c_trace_fes(&pmesh, fec.c_trace_fec.get(), vdim,
                                     ordering);
   ParFiniteElementSpace f_trace_fes(&pmesh, fec.f_trace_fec.get(), vdim,
                                     ordering);

   CheckTracePRefinementTrueTransfer<ParMesh, ParFiniteElementSpace, ParGridFunction>
   (
      pmesh, c_fes, f_fes, c_trace_fes, f_trace_fes, vectorspace, dimension,
      assembleP);
}



TEST_CASE("Generic Transfer Operator -- Parallel", "[Transfer][Parallel]")
{
   Mesh serial_mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   ParMesh mesh(MPI_COMM_WORLD, serial_mesh);
   ParMesh fine_mesh = ParMesh::MakeRefined(mesh, 2, BasisType::GaussLobatto);

   // Different FE collections, which both contain the function x*y
   H1_FECollection coarse_fec(2, 2), fine_fec(3, 2);
   ParFiniteElementSpace coarse_fes(&mesh, &coarse_fec);
   ParFiniteElementSpace fine_fes(&fine_mesh, &fine_fec);

   CartesianXCoefficient xcf;
   CartesianYCoefficient ycf;
   ProductCoefficient cf(xcf, ycf);
   ParGridFunction coarse_gf(&coarse_fes);
   coarse_gf.ProjectCoefficient(cf);
   Vector coarse_tdofs;
   coarse_gf.GetTrueDofs(coarse_tdofs);

   // A HypreParMatrix can not be built, so a matrix-free operator is returned
   const auto type = GENERATE(Operator::Hypre_ParCSR, Operator::ANY_TYPE);
   OperatorHandle T(type);
   fine_fes.GetTrueTransferOperator(coarse_fes, T);
   REQUIRE(T.Ptr()->Height() == fine_fes.GetTrueVSize());
   REQUIRE(T.Ptr()->Width() == coarse_fes.GetTrueVSize());

   Vector fine_tdofs(fine_fes.GetTrueVSize());
   T.Ptr()->Mult(coarse_tdofs, fine_tdofs);
   ParGridFunction fine_gf(&fine_fes);
   fine_gf.SetFromTrueDofs(fine_tdofs);
   REQUIRE(fine_gf.ComputeL2Error(cf) == MFEM_Approx(0.0));
}

#endif
