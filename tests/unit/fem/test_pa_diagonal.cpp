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

namespace assemblediagonalpa
{

double coeffFunction(const Vector& x)
{
   if (x.Size() == 2)
   {
      return sin(8.0 * M_PI * x[0]) * cos(6.0 * M_PI * x[1]) + 2.0;
   }
   else
   {
      return sin(8.0 * M_PI * x[0]) * cos(6.0 * M_PI * x[1]) *
             sin(4.0 * M_PI * x[2]) +
             2.0;
   }
}

void vectorCoeffFunction(const Vector & x, Vector & f)
{
   f = 0.0;
   if (x.Size() > 1)
   {
      f[0] = sin(M_PI * x[1]);
      f[1] = sin(2.5 * M_PI * x[0]);
   }
   if (x.Size() == 3)
   {
      f[2] = sin(6.1 * M_PI * x[2]);
   }
}

void asymmetricMatrixCoeffFunction(const Vector & x, DenseMatrix & f)
{
   f = 0.0;
   if (x.Size() == 2)
   {
      f(0,0) = 1.1 + sin(M_PI * x[1]);  // 1,1
      f(1,0) = cos(1.3 * M_PI * x[1]);  // 2,1
      f(0,1) = cos(2.5 * M_PI * x[0]);  // 1,2
      f(1,1) = 1.1 + sin(4.9 * M_PI * x[0]);  // 2,2
   }
   else if (x.Size() == 3)
   {
      f(0,0) = 1.1 + sin(M_PI * x[1]);  // 1,1
      f(0,1) = cos(2.5 * M_PI * x[0]);  // 1,2
      f(0,2) = sin(4.9 * M_PI * x[2]);  // 1,3
      f(1,0) = cos(M_PI * x[0]);  // 2,1
      f(1,1) = 1.1 + sin(6.1 * M_PI * x[1]);  // 2,2
      f(1,2) = cos(6.1 * M_PI * x[2]);  // 2,3
      f(2,0) = sin(1.5 * M_PI * x[1]);  // 3,1
      f(2,1) = cos(2.9 * M_PI * x[0]);  // 3,2
      f(2,2) = 1.1 + sin(6.1 * M_PI * x[2]);  // 3,3
   }
}

void symmetricMatrixCoeffFunction(const Vector & x, DenseSymmetricMatrix & f)
{
   f = 0.0;
   if (x.Size() == 2)
   {
      f(0,0) = 1.1 + sin(M_PI * x[1]);  // 1,1
      f(0,1) = cos(2.5 * M_PI * x[0]);  // 1,2
      f(1,1) = 1.1 + sin(4.9 * M_PI * x[0]);  // 2,2
   }
   else if (x.Size() == 3)
   {
      f(0,0) = sin(M_PI * x[1]);  // 1,1
      f(0,1) = cos(2.5 * M_PI * x[0]);  // 1,2
      f(0,2) = sin(4.9 * M_PI * x[2]);  // 1,3
      f(1,1) = sin(6.1 * M_PI * x[1]);  // 2,2
      f(1,2) = cos(6.1 * M_PI * x[2]);  // 2,3
      f(2,2) = sin(6.1 * M_PI * x[2]);  // 3,3
   }
}

TEST_CASE("Mass Diagonal PA", "[PartialAssembly][AssembleDiagonal]")
{
   const int dimension = GENERATE(2, 3);
   const int order = GENERATE(1, 2, 3, 4);
   const int ne = 3;

   CAPTURE(dimension, order);

   Mesh mesh;
   if (dimension == 2)
   {
      mesh = Mesh::MakeCartesian2D(
                ne, ne, Element::QUADRILATERAL, 1, 1.0, 1.0);
   }
   else
   {
      mesh = Mesh::MakeCartesian3D(
                ne, ne, ne, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
   }

   for (int i = 0; i < mesh.GetNE(); ++i)
   {
      mesh.SetAttribute(i, i%2 + 1);
   }
   mesh.SetAttributes();

   Array<int> bdr(mesh.attributes.Size());
   bdr[0] = 0;
   bdr[1] = 1;

   H1_FECollection h1_fec(order, dimension);
   FiniteElementSpace h1_fespace(&mesh, &h1_fec);
   BilinearForm paform(&h1_fespace);
   ConstantCoefficient one(1.0);
   paform.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   paform.AddDomainIntegrator(new MassIntegrator(one), bdr);
   paform.Assemble();
   Vector pa_diag(h1_fespace.GetVSize());
   paform.AssembleDiagonal(pa_diag);

   BilinearForm faform(&h1_fespace);
   faform.AddDomainIntegrator(new MassIntegrator(one), bdr);
   faform.Assemble();
   faform.Finalize();
   Vector assembly_diag(h1_fespace.GetVSize());
   faform.SpMat().GetDiag(assembly_diag);

   assembly_diag -= pa_diag;
   REQUIRE(assembly_diag.Normlinf() == MFEM_Approx(0.0));
}

TEST_CASE("Mass Boundary Diagonal PA", "[PartialAssembly][AssembleDiagonal]")
{
   const bool all_tests = launch_all_non_regression_tests;

   auto fname = GENERATE("../../data/star.mesh", "../../data/star-q3.mesh",
                         "../../data/fichera.mesh", "../../data/fichera-q3.mesh");
   auto order = !all_tests ? 2 : GENERATE(1, 2, 3);

   CAPTURE(fname, order);

   Mesh mesh(fname);
   int dim = mesh.Dimension();
   RT_FECollection fec(order, dim);
   FiniteElementSpace fes(&mesh, &fec);

   FunctionCoefficient coeff(coeffFunction);

   Array<int> bdr(mesh.bdr_attributes.Size());
   for (int i = 0; i < bdr.Size(); ++i) { bdr[i] = i%2; }

   Vector diag_fa(fes.GetTrueVSize()), diag_pa(fes.GetTrueVSize());

   BilinearForm blf_fa(&fes);
   blf_fa.AddBoundaryIntegrator(new MassIntegrator(coeff), bdr);
   blf_fa.Assemble();
   blf_fa.Finalize();
   blf_fa.SpMat().GetDiag(diag_fa);

   BilinearForm blf_pa(&fes);
   blf_pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   blf_pa.AddBoundaryIntegrator(new MassIntegrator(coeff), bdr);
   blf_pa.Assemble();
   blf_pa.AssembleDiagonal(diag_pa);

   diag_pa -= diag_fa;

   REQUIRE(diag_pa.Normlinf() == MFEM_Approx(0.0));
}

TEST_CASE("Diffusion Diagonal PA", "[PartialAssembly][AssembleDiagonal]")
{
   for (int dimension = 2; dimension < 4; ++dimension)
   {
      for (int ne = 1; ne < 3; ++ne)
      {
         const int n_elements = static_cast<int>(pow(ne, dimension));
         CAPTURE(dimension, n_elements);

         for (int order = 1; order < 5; ++order)
         {
            Mesh mesh;
            if (dimension == 2)
            {
               mesh = Mesh::MakeCartesian2D(
                         ne, ne, Element::QUADRILATERAL, 1, 1.0, 1.0);
            }
            else
            {
               mesh = Mesh::MakeCartesian3D(
                         ne, ne, ne, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
            }
            FiniteElementCollection *h1_fec = new H1_FECollection(order, dimension);
            FiniteElementSpace h1_fespace(&mesh, h1_fec);

            for (int coeffType = 0; coeffType < 5; ++coeffType)
            {
               Coefficient* coeff = nullptr;
               VectorCoefficient* vcoeff = nullptr;
               MatrixCoefficient* mcoeff = nullptr;
               if (coeffType == 0)
               {
                  coeff = new ConstantCoefficient(12.34);
               }
               else if (coeffType == 1)
               {
                  coeff = new FunctionCoefficient(&coeffFunction);
               }
               else if (coeffType == 2)
               {
                  vcoeff = new VectorFunctionCoefficient(dimension, &vectorCoeffFunction);
               }
               else if (coeffType == 3)
               {
                  mcoeff = new SymmetricMatrixFunctionCoefficient(dimension,
                                                                  &symmetricMatrixCoeffFunction);
               }
               else if (coeffType == 4)
               {
                  mcoeff = new MatrixFunctionCoefficient(dimension,
                                                         &asymmetricMatrixCoeffFunction);
               }

               BilinearForm paform(&h1_fespace);
               paform.SetAssemblyLevel(AssemblyLevel::PARTIAL);
               BilinearForm faform(&h1_fespace);

               if (coeffType >= 3)
               {
                  paform.AddDomainIntegrator(new DiffusionIntegrator(*mcoeff));
                  faform.AddDomainIntegrator(new DiffusionIntegrator(*mcoeff));
               }
               else if (coeffType == 2)
               {
                  paform.AddDomainIntegrator(new DiffusionIntegrator(*vcoeff));
                  faform.AddDomainIntegrator(new DiffusionIntegrator(*vcoeff));
               }
               else
               {
                  paform.AddDomainIntegrator(new DiffusionIntegrator(*coeff));
                  faform.AddDomainIntegrator(new DiffusionIntegrator(*coeff));
               }

               paform.Assemble();
               Vector pa_diag(h1_fespace.GetVSize());
               paform.AssembleDiagonal(pa_diag);

               faform.Assemble();
               faform.Finalize();
               Vector assembly_diag(h1_fespace.GetVSize());
               faform.SpMat().GetDiag(assembly_diag);

               assembly_diag -= pa_diag;
               double error = assembly_diag.Norml2();
               CAPTURE(order, coeffType, error);
               REQUIRE(assembly_diag.Norml2() < 1.e-12);

               delete coeff;
               delete vcoeff;
               delete mcoeff;
            }

            delete h1_fec;
         }
      }
   }
}

template <typename INTEGRATOR>
double test_vdiag_pa(int dim, int order)
{
   Mesh mesh;
   if (dim == 2)
   {
      mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL, 0, 1.0, 1.0);
   }
   else if (dim == 3)
   {
      mesh = Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
   }

   H1_FECollection fec(order, dim);
   FiniteElementSpace fes(&mesh, &fec, dim);

   BilinearForm form(&fes);
   form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   form.AddDomainIntegrator(new INTEGRATOR);
   form.Assemble();

   BilinearForm form_full(&fes);
   form_full.AddDomainIntegrator(new INTEGRATOR);
   form_full.Assemble();
   form_full.Finalize();

   GridFunction x(&fes), y_fa(&fes), y_pa(&fes);
   x.Randomize(1);

   form_full.Mult(x, y_fa);
   form.Mult(x, y_pa);
   y_fa -= y_pa;
   REQUIRE(y_fa.Norml2() == MFEM_Approx(0.0));

   Vector diag(fes.GetVSize()), diag_full(fes.GetVSize());
   form.AssembleDiagonal(diag);
   form_full.SpMat().GetDiag(diag_full);

   diag_full -= diag;
   return diag_full.Norml2();
}

TEST_CASE("Vector Mass Diagonal PA",
          "[AssembleDiagonal][PartialAssembly]"
          "[VectorPA][VectorDiagonalPA][VectorMassPA][GPU]")
{
   const auto DIM = GENERATE(2, 3);
   const auto P = GENERATE(1, 2, 3);
   CAPTURE(DIM, P);
   REQUIRE(test_vdiag_pa<VectorMassIntegrator>(DIM,P) == MFEM_Approx(0.0));
}

TEST_CASE("Vector Mass Diagonal PA accumulate",
          "[AssembleDiagonal][PartialAssembly]"
          "[VectorPA][VectorDiagonalPA][VectorMassPA][GPU]")
{
   const auto dim = GENERATE(2, 3);
   const auto order = GENERATE(1, 2, 3);
   CAPTURE(dim, order);

   Mesh mesh;
   if (dim == 2)
   {
      mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   }
   else
   {
      mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
   }

   H1_FECollection fec(order, dim);
   FiniteElementSpace fes(&mesh, &fec, dim);

   VectorMassIntegrator integ;
   integ.AssemblePA(fes);

   const int n = fes.GetVSize();
   Vector base(n), from_zero(n), from_nonzero(n);
   base.Randomize(1);

   from_zero = 0.0;
   integ.AssembleDiagonalPA(from_zero);

   from_nonzero = base;
   integ.AssembleDiagonalPA(from_nonzero);

   from_nonzero -= base;
   from_nonzero -= from_zero;
   REQUIRE(from_nonzero.Normlinf() == MFEM_Approx(0.0));
}

TEST_CASE("Vector Diffusion Diagonal PA",
          "[AssembleDiagonal][PartialAssembly]"
          "[VectorPA][VectorDiagonalPA][VectorDiffusionPA][GPU]")
{
   const auto DIM = GENERATE(2, 3);
   const auto P = GENERATE(1, 2, 3);
   CAPTURE(DIM, P);
   REQUIRE(test_vdiag_pa<VectorDiffusionIntegrator>(DIM,P) == MFEM_Approx(0.0));
}

TEST_CASE("Elasticity Diagonal PA",
          "[AssembleDiagonal][PartialAssembly][ElasticityPA][GPU]")
{
   const auto dim = GENERATE(2, 3);
   const auto order = GENERATE(1, 2);
   CAPTURE(dim, order);

   Mesh mesh;
   if (dim == 2)
   {
      mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL, 0, 1.0, 1.0);
   }
   else
   {
      mesh = Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
   }

   H1_FECollection fec(order, dim);
   FiniteElementSpace fes(&mesh, &fec, dim, Ordering::byNODES);

   ConstantCoefficient lambda(1.0), mu(1.0);

   BilinearForm form_pa(&fes);
   form_pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   form_pa.AddDomainIntegrator(new ElasticityIntegrator(lambda, mu));
   form_pa.Assemble();

   BilinearForm form_fa(&fes);
   form_fa.AddDomainIntegrator(new ElasticityIntegrator(lambda, mu));
   form_fa.Assemble();
   form_fa.Finalize();

   Vector diag_pa(fes.GetVSize()), diag_fa(fes.GetVSize());
   form_pa.AssembleDiagonal(diag_pa);
   form_fa.SpMat().GetDiag(diag_fa);

   diag_fa -= diag_pa;
   REQUIRE(diag_fa.Normlinf() == MFEM_Approx(0.0));
}

TEST_CASE("Elasticity Diagonal accumulate",
          "[AssembleDiagonal][PartialAssembly][ElasticityPA][GPU]")
{
   // The diagonal of the elasticity integrator must be added to the diagonal of
   // the integrators preceding it. Element and full assembly inherit the
   // diagonal assembly from partial assembly.
   const auto assembly = GENERATE(AssemblyLevel::PARTIAL,
                                  AssemblyLevel::ELEMENT,
                                  AssemblyLevel::FULL);
   const auto dim = GENERATE(2, 3);
   const auto order = GENERATE(1, 2);
   const auto ordering = GENERATE(Ordering::byNODES, Ordering::byVDIM);
   const bool mass_first = GENERATE(true, false);
   CAPTURE(assembly, dim, order, ordering, mass_first);

   Mesh mesh = dim == 2
               ? Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL)
               : Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON);

   H1_FECollection fec(order, dim);
   FiniteElementSpace fes(&mesh, &fec, dim, ordering);

   // Scale the mass term to be comparable to the elasticity term.
   ConstantCoefficient rho(100.0), lambda(1.0), mu(1.0);

   BilinearForm form(&fes), form_ref(&fes);
   form.SetAssemblyLevel(assembly);
   for (BilinearForm *a : {&form_ref, &form})
   {
      if (mass_first) { a->AddDomainIntegrator(new VectorMassIntegrator(rho)); }
      a->AddDomainIntegrator(new ElasticityIntegrator(lambda, mu));
      if (!mass_first) { a->AddDomainIntegrator(new VectorMassIntegrator(rho)); }
      a->Assemble();
   }
   form_ref.Finalize();

   Vector diag(fes.GetVSize()), diag_ref(fes.GetVSize());
   form.AssembleDiagonal(diag);
   form_ref.SpMat().GetDiag(diag_ref);

   const real_t ref_norm = diag_ref.Normlinf();
   diag -= diag_ref;
   REQUIRE(diag.Normlinf() / ref_norm == MFEM_Approx(0.0));
}

TEST_CASE("Hcurl/Hdiv diagonal PA",
          "[GPU][PartialAssembly][AssembleDiagonal]")
{
   for (int dimension = 2; dimension < 4; ++dimension)
   {
      for (int coeffType = 0; coeffType < 5; ++coeffType)
      {
         Coefficient* coeff = nullptr;
         DiagonalMatrixCoefficient* dcoeff = nullptr;
         MatrixCoefficient* mcoeff = nullptr;
         if (coeffType == 0)
         {
            coeff = new ConstantCoefficient(12.34);
         }
         else if (coeffType == 1)
         {
            coeff = new FunctionCoefficient(&coeffFunction);
         }
         else if (coeffType == 2)
         {
            dcoeff = new VectorFunctionCoefficient(dimension, &vectorCoeffFunction);
         }
         else if (coeffType == 3)
         {
            mcoeff = new SymmetricMatrixFunctionCoefficient(dimension,
                                                            &symmetricMatrixCoeffFunction);
         }
         else if (coeffType == 4)
         {
            mcoeff = new MatrixFunctionCoefficient(dimension,
                                                   &asymmetricMatrixCoeffFunction);
         }

         enum Spaces {Hcurl, Hdiv};

         for (int spaceType : {Hcurl, Hdiv})
         {
            // For div-div or 2D curl-curl, coefficient must be scalar.
            const bool testCurlCurl = dimension == 3 || coeffType < 2;
            const int numIntegrators = (spaceType == Hcurl && testCurlCurl) ||
                                       (spaceType == Hdiv && coeffType < 2) ? 2 : 1;

            for (int integrator = 0; integrator < numIntegrators; ++integrator)
            {
               for (int ne = 1; ne < 3; ++ne)
               {
                  const int n_elements = static_cast<int>(std::pow(ne, dimension));
                  CAPTURE(dimension, spaceType, integrator, coeffType, n_elements);

                  int max_order = (dimension == 3) ? 2 : 3;

                  for (int order = 1; order <= max_order; ++order)
                  {
                     Mesh mesh;
                     if (dimension == 2)
                     {
                        mesh = Mesh::MakeCartesian2D(
                                  ne, ne, Element::QUADRILATERAL, 1, 1.0, 1.0);
                     }
                     else
                     {
                        mesh = Mesh::MakeCartesian3D(
                                  ne, ne, ne, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
                     }

                     FiniteElementCollection* fec = (spaceType == Hcurl) ?
                                                    (FiniteElementCollection*) new ND_FECollection(order, dimension) :
                                                    (FiniteElementCollection*) new RT_FECollection(order, dimension);

                     FiniteElementSpace fespace(&mesh, fec);
                     BilinearForm paform(&fespace);
                     BilinearForm faform(&fespace);
                     paform.SetAssemblyLevel(AssemblyLevel::PARTIAL);
                     if (integrator == 0)
                     {
                        if (coeffType >= 3)
                        {
                           paform.AddDomainIntegrator(new VectorFEMassIntegrator(*mcoeff));
                           faform.AddDomainIntegrator(new VectorFEMassIntegrator(*mcoeff));
                        }
                        else if (coeffType == 2)
                        {
                           paform.AddDomainIntegrator(new VectorFEMassIntegrator(*dcoeff));
                           faform.AddDomainIntegrator(new VectorFEMassIntegrator(*dcoeff));
                        }
                        else
                        {
                           paform.AddDomainIntegrator(new VectorFEMassIntegrator(*coeff));
                           faform.AddDomainIntegrator(new VectorFEMassIntegrator(*coeff));
                        }
                     }
                     else
                     {
                        const FiniteElement *fel = fespace.GetTypicalFE();
                        const IntegrationRule *intRule = &MassIntegrator::GetRule(*fel, *fel,
                                                                                  *mesh.GetTypicalElementTransformation());

                        if (spaceType == Hcurl)
                        {
                           if (coeffType >= 3)
                           {
                              paform.AddDomainIntegrator(new CurlCurlIntegrator(*mcoeff, intRule));
                              faform.AddDomainIntegrator(new CurlCurlIntegrator(*mcoeff, intRule));
                           }
                           else if (coeffType == 2)
                           {
                              paform.AddDomainIntegrator(new CurlCurlIntegrator(*dcoeff, intRule));
                              faform.AddDomainIntegrator(new CurlCurlIntegrator(*dcoeff, intRule));
                           }
                           else
                           {
                              paform.AddDomainIntegrator(new CurlCurlIntegrator(*coeff, intRule));
                              faform.AddDomainIntegrator(new CurlCurlIntegrator(*coeff, intRule));
                           }
                        }
                        else
                        {
                           paform.AddDomainIntegrator(new DivDivIntegrator(*coeff, intRule));
                           faform.AddDomainIntegrator(new DivDivIntegrator(*coeff, intRule));
                        }
                     }
                     paform.Assemble();
                     Vector pa_diag(fespace.GetVSize());
                     paform.AssembleDiagonal(pa_diag);

                     faform.Assemble();
                     faform.Finalize();
                     Vector assembly_diag(fespace.GetVSize());
                     faform.SpMat().GetDiag(assembly_diag);

                     assembly_diag -= pa_diag;
                     double error = assembly_diag.Norml2();
                     CAPTURE(order, error);
                     REQUIRE(assembly_diag.Norml2() < 1.e-11);

                     delete fec;
                  }
               }  // ne
            }  // integrator
         }  // spaceType

         delete coeff;
         delete dcoeff;
         delete mcoeff;
      }  // coeffType
   }  // dimension
}

TEST_CASE("Hcurl nonlinear diagonal PA",
          "[GPU][PartialAssembly][AssembleDiagonal][NonlinearPA]")
{
   class IdentityNLFIntegrator : public NonlinearFormIntegrator
   {
   public:
      using NonlinearFormIntegrator::AssemblePA;
      void AssemblePA(const FiniteElementSpace &) override { }
      void AssembleGradPA(const Vector &, const FiniteElementSpace &) override { }
      void AssembleGradDiagonalPA(Vector &diag) const override { diag += 1.; }
   };

   Mesh mesh = Mesh::MakeCartesian2D(2, 1, Element::QUADRILATERAL);

   Array<int> vertices;
   mesh.GetElement(1)->GetVertices(vertices);
   std::rotate(vertices.begin(), vertices.begin() + 1, vertices.end());
   mesh.GetElement(1)->SetVertices(vertices);
   mesh.FinalizeMesh();

   ND_FECollection fec(1, 2);
   FiniteElementSpace fes(&mesh, &fec);

   const auto *r = fes.GetElementRestriction(ElementDofOrdering::LEXICOGRAPHIC);
   const auto &m = static_cast<const ElementRestriction *>(r)->GatherMap();
   REQUIRE(std::any_of(m.begin(), m.end(), [](int dof) { return dof < 0; }));

   NonlinearForm nlf_pa(&fes);
   nlf_pa.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   nlf_pa.AddDomainIntegrator(new IdentityNLFIntegrator);
   nlf_pa.Setup();

   Vector diag_pa(fes.GetVSize());
   Vector state(fes.GetVSize());
   state = 0.0;
   nlf_pa.GetGradient(state).AssembleDiagonal(diag_pa);
   REQUIRE(diag_pa.Sum() == MFEM_Approx(8.));
}

TEST_CASE("Element and Full Assembly Diagonal", "[AssembleDiagonal][GPU]")
{
   const int dim = GENERATE(2, 3);
   // 0: vector mass and elasticity, also compared with partial assembly
   // 1: vector mass with a vector coefficient (no partial assembly diagonal)
   // 2: DG mass and trace terms (partial assembly omits the face terms)
   const int problem = GENERATE(0, 1, 2);
   CAPTURE(dim, problem);

   Mesh mesh = (dim == 2) ?
               Mesh::MakeCartesian2D(3, 3, Element::QUADRILATERAL) :
               Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON);
   const int order = 2;
   std::unique_ptr<FiniteElementCollection> fec;
   if (problem == 2)
   {
      fec.reset(new L2_FECollection(order, dim, BasisType::GaussLobatto));
   }
   else { fec.reset(new H1_FECollection(order, dim)); }
   FiniteElementSpace fes(&mesh, fec.get(), (problem == 2) ? 1 : dim);

   Vector c(dim);
   for (int i = 0; i < dim; i++) { c(i) = 1.0 + i; }
   VectorConstantCoefficient vq(c);
   ConstantCoefficient one(1.0), two(2.0);
   auto add_integrators = [&](BilinearForm &a)
   {
      if (problem == 0)
      {
         a.AddDomainIntegrator(new VectorMassIntegrator(one));
         a.AddDomainIntegrator(new ElasticityIntegrator(two, one));
      }
      else if (problem == 1)
      {
         a.AddDomainIntegrator(new VectorMassIntegrator(vq));
      }
      else
      {
         a.AddDomainIntegrator(new MassIntegrator);
         a.AddInteriorFaceIntegrator(new DGTraceIntegrator(vq, 1.0, -0.5));
         a.AddBdrFaceIntegrator(new DGTraceIntegrator(vq, 1.0, -0.5));
      }
   };

   BilinearForm a_legacy(&fes);
   add_integrators(a_legacy);
   a_legacy.Assemble();
   a_legacy.Finalize();
   Vector diag_legacy(fes.GetTrueVSize());
   a_legacy.AssembleDiagonal(diag_legacy);

   std::vector<AssemblyLevel> levels = {AssemblyLevel::ELEMENT,
                                        AssemblyLevel::FULL
                                       };
   if (problem == 0) { levels.push_back(AssemblyLevel::PARTIAL); }
   for (const AssemblyLevel level : levels)
   {
      CAPTURE(int(level));
      BilinearForm a(&fes);
      a.SetAssemblyLevel(level);
      add_integrators(a);
      a.Assemble();
      Vector diag(fes.GetTrueVSize());
      a.AssembleDiagonal(diag);
      diag -= diag_legacy;
      REQUIRE(diag.Norml2() / diag_legacy.Norml2() == MFEM_Approx(0.0));
   }
}

} // namespace assemblediagonalpa
