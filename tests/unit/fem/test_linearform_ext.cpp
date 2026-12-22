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
#include <functional>
#include <ctime>

using namespace mfem;

static double f(const Vector &xvec)
{
   const int dim = xvec.Size();
   double val = 2*xvec[0];
   if (dim >= 2)
   {
      val += 3*xvec[1]*xvec[0];
   }
   if (dim >= 3)
   {
      val += 0.25*xvec[2]*xvec[1];
   }
   return val;
}

static void fvec_dim(const Vector &xvec, Vector &v)
{
   v.SetSize(xvec.Size());
   for (int d = 0; d < xvec.Size(); ++d)
   {
      v[d] = f(xvec) / double(d + 1);
   }
}

enum QuadratureType { Lobatto, Legendre, LegendreUnderIntegration };

struct LinearFormExtTest
{
   enum { DLFEval, QLFEval, DLFGrad, // scalar domain
          VDLFEval, VQLFEval, VDLFGrad, // vector domain
          BLFEval, BNLFEval, // boundary
          VBFLFEval // vector boundary
        };
   const double abs_tol = 1e-14, rel_tol = 1e-14;
   const char *mesh_filename;
   Mesh mesh;
   const int dim, vdim, ordering, problem, p, q, SEED = 0x100001b3;
   H1_FECollection fec;
   FiniteElementSpace vfes;
   const Geometry::Type geom_type;
   IntegrationRules IntRulesGLL;
   const IntegrationRule *irGLL, *ir;
   Array<int> elem_marker;
   Vector vdim_vec, vdim_dim_vec;
   FunctionCoefficient fn_coeff;
   VectorFunctionCoefficient dim_fn_coeff;
   VectorConstantCoefficient vdim_cst_coeff, vdim_dim_cst_coeff;
   QuadratureSpace qspace;
   QuadratureFunction q_function, q_vdim_function;
   QuadratureFunctionCoefficient qfc;
   VectorQuadratureFunctionCoefficient qfvc;
   LinearForm lf_dev, lf_std;
   LinearFormIntegrator *lfi_dev, *lfi_std;

   static int GetQOrder(QuadratureType qtype, int p)
   {
      switch (qtype)
      {
         case Lobatto: return 2*p - 1;
         case Legendre: return 2*p + 3;
         case LegendreUnderIntegration: return 2*p - 1;
      }
      MFEM_ABORT("Unknown QuadratureType.");
      return 0;
   }

   LinearFormExtTest(const char *mesh_filename,
                     int vdim, int ordering, QuadratureType qtype, int problem,
                     int p):
      mesh_filename(mesh_filename),
      mesh(Mesh::LoadFromFile(mesh_filename)),
      dim(mesh.Dimension()), vdim(vdim), ordering(ordering),
      problem(problem), p(p), q(GetQOrder(qtype, p)), fec(p, dim),
      vfes(&mesh, &fec, vdim, ordering),
      geom_type(mesh.GetTypicalElementGeometry()),
      IntRulesGLL(0, Quadrature1D::GaussLobatto),
      irGLL(&IntRulesGLL.Get(geom_type, q)), ir(&IntRules.Get(geom_type, q)),
      elem_marker(), vdim_vec(vdim), vdim_dim_vec(vdim*dim),
      fn_coeff(f), dim_fn_coeff(dim, fvec_dim),
      vdim_cst_coeff((vdim_vec.Randomize(SEED), vdim_vec)),
      vdim_dim_cst_coeff((vdim_dim_vec.Randomize(SEED), vdim_dim_vec)),
      qspace(&mesh, q),
      q_function(&qspace, 1),
      q_vdim_function(&qspace, vdim),
      qfc((q_function.Randomize(SEED), q_function)),
      qfvc((q_vdim_function.Randomize(SEED), q_vdim_function)),
      lf_dev(&vfes), lf_std(&vfes), lfi_dev(nullptr), lfi_std(nullptr)
   {
      for (int e = 0; e < mesh.GetNE(); e++) { mesh.SetAttribute(e, e%2?1:2); }
      mesh.SetAttributes();
      MFEM_VERIFY(mesh.attributes.Size() == 2, "mesh attributes size error!");
      elem_marker.SetSize(2);
      elem_marker[0] = 0;
      elem_marker[1] = 1;

      if (problem == DLFEval)
      {
         lfi_dev = new DomainLFIntegrator(fn_coeff);
         lfi_std = new DomainLFIntegrator(fn_coeff);
      }
      else if (problem == QLFEval)
      {
         lfi_dev = new QuadratureLFIntegrator(qfc,NULL);
         lfi_std = new QuadratureLFIntegrator(qfc,NULL);
      }
      else if (problem == DLFGrad)
      {
         lfi_dev = new DomainLFGradIntegrator(dim_fn_coeff);
         lfi_std = new DomainLFGradIntegrator(dim_fn_coeff);
      }
      else if (problem == VDLFEval)
      {
         lfi_dev = new VectorDomainLFIntegrator(vdim_cst_coeff);
         lfi_std = new VectorDomainLFIntegrator(vdim_cst_coeff);
      }
      else if (problem == VQLFEval)
      {
         lfi_dev = new VectorQuadratureLFIntegrator(qfvc,NULL);
         lfi_std = new VectorQuadratureLFIntegrator(qfvc,NULL);
      }
      else if (problem == VDLFGrad)
      {
         lfi_dev = new VectorDomainLFGradIntegrator(vdim_dim_cst_coeff);
         lfi_std = new VectorDomainLFGradIntegrator(vdim_dim_cst_coeff);
      }
      else if (problem == BLFEval)
      {
         lfi_dev = new BoundaryLFIntegrator(fn_coeff);
         lfi_std = new BoundaryLFIntegrator(fn_coeff);
      }
      else if (problem == BNLFEval)
      {
         lfi_dev = new BoundaryNormalLFIntegrator(dim_fn_coeff);
         lfi_std = new BoundaryNormalLFIntegrator(dim_fn_coeff);
      }
      else if (problem == VBFLFEval)
      {
         lfi_dev = new VectorBoundaryFluxLFIntegrator(fn_coeff, -0.5);
         lfi_std = new VectorBoundaryFluxLFIntegrator(fn_coeff, -0.5);
         // Use the same boundary integration rule in both assemblies.
         const IntegrationRule &ir_bdr =
            IntRules.Get(vfes.GetTypicalBE()->GetGeomType(), q);
         lfi_dev->SetIntRule(&ir_bdr);
         lfi_std->SetIntRule(&ir_bdr);
      }
      else { REQUIRE(false); }

      const bool boundary = problem == BLFEval || problem == BNLFEval ||
                            problem == VBFLFEval;

      if (problem != QLFEval && problem != VQLFEval && !boundary)
      {
         lfi_dev->SetIntRule((qtype == Lobatto) ? irGLL : ir);
         lfi_std->SetIntRule((qtype == Lobatto) ? irGLL : ir);
      }

      if (!boundary)
      {
         lf_dev.AddDomainIntegrator(lfi_dev, elem_marker);
         lf_std.AddDomainIntegrator(lfi_std, elem_marker);
      }
      else
      {
         lf_dev.AddBoundaryIntegrator(lfi_dev);
         lf_std.AddBoundaryIntegrator(lfi_std);
      }

      // Test accumulation of integrators
      if (vdim == 1)
      {
         lf_dev.AddDomainIntegrator(new DomainLFIntegrator(fn_coeff));
         lf_std.AddDomainIntegrator(new DomainLFIntegrator(fn_coeff));
      }
   }

   void Run()
   {
      const bool scalar = problem == LinearFormExtTest::DLFEval ||
                          problem == LinearFormExtTest::QLFEval ||
                          problem == LinearFormExtTest::DLFGrad;
      REQUIRE((!scalar || vdim == 1));

      const bool grad = problem == LinearFormExtTest::DLFGrad ||
                        problem == LinearFormExtTest::VDLFGrad;

      CAPTURE(mesh_filename, dim, p, q, ordering, vdim, scalar, grad);

      lf_dev.UseFastAssembly(true);
      lf_dev.Assemble();

      lf_std.UseFastAssembly(false);
      lf_std.Assemble();

      lf_std -= lf_dev;
      REQUIRE(0.0 == MFEM_Approx(lf_std*lf_std, abs_tol, rel_tol));
   }
};

TEST_CASE("Linear Form Extension", "[LinearFormExtension], [GPU]")
{
   const bool all = launch_all_non_regression_tests;

   const auto mesh_file =
      all ? GENERATE("../../data/star.mesh", "../../data/star-q3.mesh",
                     "../../data/fichera.mesh", "../../data/fichera-q3.mesh") :
      GENERATE("../../data/star-q3.mesh", "../../data/fichera-q3.mesh");
   const auto p = all ? GENERATE(1,2,3,4,5,6) : GENERATE(1,3);

   SECTION("Scalar")
   {
      const auto qtype = GENERATE(Lobatto, Legendre, LegendreUnderIntegration);
      const auto problem = GENERATE(LinearFormExtTest::DLFEval,
                                    LinearFormExtTest::QLFEval,
                                    LinearFormExtTest::DLFGrad,
                                    LinearFormExtTest::BLFEval,
                                    LinearFormExtTest::BNLFEval);
      LinearFormExtTest(mesh_file, 1, Ordering::byNODES, qtype, problem, p).Run();
   }

   SECTION("Vector")
   {
      const auto qtype = GENERATE(Lobatto, Legendre, LegendreUnderIntegration);
      const auto vdim = all ? GENERATE(1,5,7) : GENERATE(1,5);
      const auto ordering = GENERATE(Ordering::byVDIM, Ordering::byNODES);
      const auto problem = GENERATE(LinearFormExtTest::VDLFEval,
                                    LinearFormExtTest::VQLFEval,
                                    LinearFormExtTest::VDLFGrad);
      LinearFormExtTest(mesh_file, vdim, ordering, qtype, problem, p).Run();
   }

   SECTION("Vector boundary flux")
   {
      // The vector dimension must equal the mesh dimension. The quadrature
      // type is not used by the boundary integrators.
      const int dim = Mesh::LoadFromFile(mesh_file).Dimension();
      const auto ordering = GENERATE(Ordering::byVDIM, Ordering::byNODES);
      LinearFormExtTest(mesh_file, dim, ordering, Legendre,
                        LinearFormExtTest::VBFLFEval, p).Run();
   }

   SECTION("SetIntPoint")
   {
      Mesh mesh(mesh_file);
      const int dim = mesh.Dimension();
      CAPTURE(mesh_file, dim, p);

      H1_FECollection H1(p, dim);
      FiniteElementSpace H1fes(&mesh, &H1);

      FunctionCoefficient f([](const Vector& x)
      { return std::sin(M_PI*x(0)) * std::sin(M_PI*x(1)); });

      GridFunction x(&H1fes);
      x.ProjectCoefficient(f);
      GradientGridFunctionCoefficient grad_x(&x);
      InnerProductCoefficient norm2_grad_x(grad_x,grad_x);

      L2_FECollection L2(p-1, dim);
      FiniteElementSpace L2fes(&mesh, &L2);

      LinearForm d1(&L2fes);
      d1.AddDomainIntegrator(new DomainLFIntegrator(norm2_grad_x));
      d1.UseFastAssembly(true);
      d1.Assemble();

      LinearForm d2(&L2fes);
      d2.AddDomainIntegrator(new DomainLFIntegrator(norm2_grad_x));
      d2.UseFastAssembly(false);
      d2.Assemble();

      d1 -= d2;

      REQUIRE(d1.Norml2() == MFEM_Approx(0.0));
   }

   SECTION("L2 MapType")
   {
      auto map_type = GENERATE(FiniteElement::VALUE, FiniteElement::INTEGRAL);
      Mesh mesh(mesh_file);
      const int dim = mesh.Dimension();

      CAPTURE(mesh_file, dim, p, map_type);

      L2_FECollection fec(p, dim, BasisType::GaussLegendre, map_type);
      FiniteElementSpace fes(&mesh, &fec);

      ConstantCoefficient coeff(1.0);

      LinearForm d1(&fes);
      d1.AddDomainIntegrator(new DomainLFIntegrator(coeff));
      d1.UseFastAssembly(true);
      d1.Assemble();

      LinearForm d2(&fes);
      d2.AddDomainIntegrator(new DomainLFIntegrator(coeff));
      d2.UseFastAssembly(false);
      d2.Assemble();

      CAPTURE(d1.Norml2(), d2.Norml2());

      d1 -= d2;

      REQUIRE(d1.Norml2() == MFEM_Approx(0.0));
   }

   SECTION("VectorFE")
   {
      Mesh mesh(mesh_file);
      const int dim = mesh.Dimension();

      CAPTURE(mesh_file, dim, p);

      RT_FECollection fec(p-1, dim);
      FiniteElementSpace fes(&mesh, &fec);

      FunctionCoefficient coeff(f);

      LinearForm d1(&fes);
      d1.AddBoundaryIntegrator(new VectorFEBoundaryFluxLFIntegrator(coeff));
      d1.UseFastAssembly(true);
      d1.Assemble();

      LinearForm d2(&fes);
      d2.AddBoundaryIntegrator(new VectorFEBoundaryFluxLFIntegrator(coeff));
      d2.UseFastAssembly(false);
      d2.Assemble();

      CAPTURE(d1.Norml2(), d2.Norml2());

      d1 -= d2;

      REQUIRE(d1.Norml2() == MFEM_Approx(0.0));
   }
}

TEST_CASE("Vector FE Linear Form Extension", "[LinearFormExtension], [GPU]")
{
   const bool all = launch_all_non_regression_tests;

   const auto mesh_file =
      all ? GENERATE("../../data/star.mesh", "../../data/star-q3.mesh",
                     "../../data/fichera.mesh", "../../data/fichera-q3.mesh") :
      GENERATE("../../data/star-q3.mesh", "../../data/fichera-q3.mesh");
   const auto p = all ? GENERATE(1,2,3,4,5,6) : GENERATE(1,3);

   Mesh mesh(mesh_file);
   const int dim = mesh.Dimension();

   {
      const auto space_type =
         dim == 3 ? GENERATE(FiniteElement::DIV, FiniteElement::CURL)
         : FiniteElement::DIV;

      CAPTURE(mesh_file, dim, p, space_type);

      std::unique_ptr<FiniteElementCollection> fec;

      switch (space_type)
      {
         case FiniteElement::DIV:
            fec.reset(new RT_FECollection(p, dim));
            break;
         case FiniteElement::CURL:
            fec.reset(new ND_FECollection(p, dim));
            break;
         default:
            MFEM_ABORT("unsupported space type");
      }
      FiniteElementSpace fes(&mesh, fec.get());

      VectorFunctionCoefficient coeff(dim, fvec_dim);

      LinearForm d1(&fes);
      d1.AddDomainIntegrator(new VectorFEDomainLFIntegrator(coeff));
      d1.UseFastAssembly(true);
      d1.Assemble();

      LinearForm d2(&fes);
      d2.AddDomainIntegrator(new VectorFEDomainLFIntegrator(coeff));
      d2.UseFastAssembly(false);
      d2.Assemble();

      CAPTURE(d1.Norml2(), d2.Norml2());
      d1 -= d2;
      REQUIRE(d1.Norml2() == MFEM_Approx(0.0));
   }
}

#ifdef MFEM_USE_MPI

TEST_CASE("Parallel Fast LinearForm Assembly",
          "[AssemblyLevel], [Parallel], [GPU]")
{
   auto order = GENERATE(1, 2);
   auto mesh_fname = GENERATE(
                        "../../data/amr-quad.mesh",
                        "../../data/fichera-amr.mesh"
                     );

   Mesh serial_mesh(mesh_fname);
   ParMesh mesh(MPI_COMM_WORLD, serial_mesh);
   serial_mesh.Clear();

   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 0;
   mesh.MarkExternalBoundaries(ess_bdr);

   H1_FECollection fec(order, mesh.Dimension());
   ParFiniteElementSpace fespace(&mesh, &fec);

   Array<int> ess_tdof_list;
   fespace.GetBoundaryTrueDofs(ess_tdof_list);

   ParLinearForm b(&fespace);
   ConstantCoefficient one(1.0);
   b.AddDomainIntegrator(new DomainLFIntegrator(one));
   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(one), ess_bdr);
   b.UseFastAssembly(true);
   b.Assemble();
}

TEST_CASE("Fast Boundary LinearForm Empty Rank", "[Parallel][GPU]")
{
   // All elements are on rank 0, other ranks are empty.
   Mesh serial_mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   Array<int> partitioning(serial_mesh.GetNE());
   partitioning = 0;
   ParMesh mesh(MPI_COMM_WORLD, serial_mesh, partitioning.GetData());

   H1_FECollection fec(1, mesh.Dimension());
   ParFiniteElementSpace fes(&mesh, &fec);

   ConstantCoefficient one(1.0);
   ParLinearForm b(&fes);
   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(one));
   b.UseFastAssembly(true);
   b.Assemble();

   ParGridFunction x(&fes);
   x = 1.0;
   REQUIRE(b(x) == MFEM_Approx(4.0));
}

TEST_CASE("Fast Vector Boundary Flux LinearForm Empty Rank", "[Parallel][GPU]")
{
   // Geometry setup must also run on ranks without boundary elements.
   Mesh serial_mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   Array<int> partitioning(serial_mesh.GetNE());
   partitioning = 0;
   ParMesh mesh(MPI_COMM_WORLD, serial_mesh, partitioning.GetData());

   const auto ordering = GENERATE(Ordering::byNODES, Ordering::byVDIM);
   H1_FECollection fec(1, mesh.Dimension());
   ParFiniteElementSpace fes(&mesh, &fec, mesh.Dimension(), ordering);

   ConstantCoefficient one(1.0);
   ParLinearForm b(&fes);
   // Set the boundary integration rule explicitly.
   const IntegrationRule &ir_bdr = IntRules.Get(Geometry::SEGMENT, 2);
   b.AddBoundaryIntegrator(
      new VectorBoundaryFluxLFIntegrator(one, -0.5, &ir_bdr));
   b.UseFastAssembly(true);
   b.Assemble();

   // The flux of u = (x, y) through the unit square is 2.
   VectorFunctionCoefficient u_coeff(2, [](const Vector &p, Vector &u) { u = p; });
   ParGridFunction x(&fes);
   x.ProjectCoefficient(u_coeff);
   REQUIRE(b(x) == MFEM_Approx(-1.0));
}

TEST_CASE("Fast Boundary LinearForm GridFunction Coefficient Empty Rank",
          "[Parallel][GPU]")
{
   // Some ranks own no boundary faces: either no elements at all
   // (all_on_root), or only interior elements (the last rank owns the four
   // interior elements of a 4x4 mesh, ranks in between are empty).
   const bool all_on_root = GENERATE(true, false);
   CAPTURE(all_on_root);

   int nranks;
   MPI_Comm_size(MPI_COMM_WORLD, &nranks);
   Mesh serial_mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   Array<int> partitioning(serial_mesh.GetNE());
   for (int e = 0; e < serial_mesh.GetNE(); e++)
   {
      Vector c;
      serial_mesh.GetElementCenter(e, c);
      const bool interior = c(0) > 0.25 && c(0) < 0.75 &&
                            c(1) > 0.25 && c(1) < 0.75;
      partitioning[e] = (interior && !all_on_root) ? nranks - 1 : 0;
   }
   ParMesh mesh(MPI_COMM_WORLD, serial_mesh, partitioning.GetData());
   const int dim = mesh.Dimension();

   // Scalar and vector grid functions used as coefficients
   H1_FECollection fec(1, dim);
   ParFiniteElementSpace sfes(&mesh, &fec);
   ParFiniteElementSpace vfes(&mesh, &fec, dim);
   FunctionCoefficient f_coeff(f);
   VectorFunctionCoefficient fvec_coeff(dim, fvec_dim);
   ParGridFunction f_gf(&sfes), fvec_gf(&vfes);
   f_gf.ProjectCoefficient(f_coeff);
   fvec_gf.ProjectCoefficient(fvec_coeff);
   GridFunctionCoefficient gf_coeff(&f_gf);
   VectorGridFunctionCoefficient vgf_coeff(&fvec_gf);

   auto check = [](ParFiniteElementSpace &fes,
                   std::function<LinearFormIntegrator*()> new_lfi)
   {
      ParLinearForm b_fast(&fes), b_std(&fes);
      b_fast.AddBoundaryIntegrator(new_lfi());
      b_std.AddBoundaryIntegrator(new_lfi());
      b_fast.UseFastAssembly(true);
      b_fast.Assemble();
      b_std.Assemble();
      std::unique_ptr<HypreParVector> B_fast(b_fast.ParallelAssemble());
      std::unique_ptr<HypreParVector> B_std(b_std.ParallelAssemble());
      const real_t B_std_norm = sqrt(InnerProduct(*B_std, *B_std));
      *B_fast -= *B_std;
      const real_t diff_norm = sqrt(InnerProduct(*B_fast, *B_fast));
      REQUIRE(B_std_norm > 0.0);
      REQUIRE(diff_norm == MFEM_Approx(0.0, 1e-12 * B_std_norm));
   };

   SECTION("BoundaryLFIntegrator")
   {
      check(sfes, [&]() { return new BoundaryLFIntegrator(gf_coeff); });
   }
   SECTION("BoundaryNormalLFIntegrator")
   {
      check(sfes, [&]() { return new BoundaryNormalLFIntegrator(vgf_coeff); });
   }
   SECTION("VectorBoundaryFluxLFIntegrator")
   {
      // Use the same boundary integration rule in both assemblies.
      const IntegrationRule &ir_bdr = IntRules.Get(Geometry::SEGMENT, 2);
      check(vfes, [&]()
      {
         return new VectorBoundaryFluxLFIntegrator(gf_coeff, -0.5, &ir_bdr);
      });
   }
}

TEST_CASE("Fast VectorFE Boundary LinearForm Empty Rank", "[Parallel][GPU]")
{
   // All elements are on rank 0, other ranks are empty.
   Mesh serial_mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
   Array<int> partitioning(serial_mesh.GetNE());
   partitioning = 0;
   ParMesh mesh(MPI_COMM_WORLD, serial_mesh, partitioning.GetData());

   RT_FECollection fec(0, mesh.Dimension());
   ParFiniteElementSpace fes(&mesh, &fec);

   ConstantCoefficient one(1.0);
   ParLinearForm b(&fes);
   b.AddBoundaryIntegrator(new VectorFEBoundaryFluxLFIntegrator(one));
   b.UseFastAssembly(true);
   b.Assemble();

   // Flux of u = (x, y, z) through the boundary of the unit cube is 3
   VectorFunctionCoefficient u_coeff(3, [](const Vector &p, Vector &u) { u = p; });
   ParGridFunction x(&fes);
   x.ProjectCoefficient(u_coeff);
   REQUIRE(b(x) == MFEM_Approx(3.0));
}

#endif
