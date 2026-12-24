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

TEST_CASE("OperatorJacobiSmoother vector storage", "[OperatorJacobiSmoother]")
{
   Vector diag({2.0, -4.0, 8.0});
   const Array<int> essential({2});
   OperatorJacobiSmoother smoother(diag, essential, 0.5);
   Vector x({4.0, 8.0, 6.0});
   Vector y(3);
   y = 100.0;
   smoother.Mult(x, y);
   REQUIRE(!x.UseDevice());
   const real_t *expected = y.HostRead();
   REQUIRE(expected[0] == 1.0);
   REQUIRE(expected[1] == -1.0);
   REQUIRE(expected[2] == 3.0);

   smoother.Mult(x, x);
   const real_t *in_place = x.HostRead();
   REQUIRE(in_place[0] == expected[0]);
   REQUIRE(in_place[1] == expected[1]);
   REQUIRE(in_place[2] == expected[2]);

   Vector buffer({4.0, 8.0, 6.0, 0.0});
   Vector input(buffer, 0, 3);
   Vector output(buffer, 1, 3);
   smoother.Mult(input, output);
   const real_t *aliased = output.HostRead();
   REQUIRE(aliased[0] == expected[0]);
   REQUIRE(aliased[1] == expected[1]);
   REQUIRE(aliased[2] == expected[2]);

   Vector overlap_buffer({4.0, 8.0, 6.0, 0.0});
   Vector overlap_input(0), overlap_output(0);
   overlap_input.NewDataAndSize(overlap_buffer.GetData(), 3);
   overlap_input.MakeDataOwner();
   overlap_output.NewDataAndSize(overlap_buffer.GetData() + 1, 3);
   overlap_output.MakeDataOwner();
   struct DetachOwners
   {
      Vector &a, &b;
      ~DetachOwners()
      {
         a.GetMemory().SetHostPtrOwner(false);
         b.GetMemory().SetHostPtrOwner(false);
      }
   } detach{overlap_input, overlap_output};
   smoother.Mult(overlap_input, overlap_output);
   const real_t *overlapping = overlap_output.HostRead();
   REQUIRE(overlapping[0] == expected[0]);
   REQUIRE(overlapping[1] == expected[1]);
   REQUIRE(overlapping[2] == expected[2]);

   diag.HostRead();
   SparseMatrix A(diag);
   smoother.SetOperator(A);
   smoother.iterative_mode = true;
   y = 1.0;
   Vector rhs({4.0, 8.0, 10.0});
   smoother.Mult(rhs, y);
   const real_t *updated = y.HostRead();
   REQUIRE(updated[0] == 1.5);
   REQUIRE(updated[1] == -0.5);
   REQUIRE(updated[2] == 2.0);
}

TEST_CASE("OperatorJacobiSmoother", "[OperatorJacobiSmoother]")
{
   for (int dimension = 2; dimension < 4; ++dimension)
   {
      for (int ne = 1; ne < 3; ++ne)
      {
         const int n_elements = static_cast<int>(std::pow(ne, dimension));
         for (int order = 1; order < 5; ++order)
         {
            CAPTURE(dimension, n_elements, order);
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
            Array<int> ess_tdof_list;
            Array<int> ess_bdr(mesh.bdr_attributes.Max());
            ess_bdr = 1;
            h1_fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

            BilinearForm paform(&h1_fespace);
            ConstantCoefficient one(1.0);
            paform.SetAssemblyLevel(AssemblyLevel::PARTIAL);
            paform.AddDomainIntegrator(new DiffusionIntegrator(one));
            paform.Assemble();
            Vector pa_diag(h1_fespace.GetVSize());
            paform.AssembleDiagonal(pa_diag);
            OperatorJacobiSmoother pa_smoother(pa_diag, ess_tdof_list);

            GridFunction x(&h1_fespace);
            x = 0.0;
            GridFunction b(&h1_fespace);
            b = 1.0;
            BilinearForm faform(&h1_fespace);
            faform.AddDomainIntegrator(new DiffusionIntegrator(one));
            faform.SetDiagonalPolicy(Matrix::DIAG_ONE);
            faform.Assemble();
            faform.Finalize();
            OperatorPtr A_fa;
            Vector B, X;
            faform.FormLinearSystem(ess_tdof_list, x, b, A_fa, X, B);
            DSmoother fa_smoother((SparseMatrix&)(*A_fa));

            Vector xin(h1_fespace.GetTrueVSize());
            xin.Randomize();
            Vector y_fa(xin);
            y_fa = 0.0;
            Vector y_pa(xin);
            y_pa = 0.0;
            fa_smoother.Mult(xin, y_fa);
            pa_smoother.Mult(xin, y_pa);

            y_fa -= y_pa;
            REQUIRE(y_fa.Norml2() < 1.e-12);

            delete h1_fec;
         }
      }
   }
}

TEST_CASE("OperatorJacobiSmoother Fichera", "[OperatorJacobiSmoother]")
{
   const int dimension = 3;
   for (int refine = 1; refine < 4; ++refine)
   {
      for (int order = 1; order < 5; ++order)
      {
         CAPTURE(refine, order);
         Mesh mesh("../../data/fichera.mesh", 1, refine, true);
         FiniteElementCollection *h1_fec = new H1_FECollection(order, dimension);
         FiniteElementSpace h1_fespace(&mesh, h1_fec);
         Array<int> ess_tdof_list;
         Array<int> ess_bdr(mesh.bdr_attributes.Max());
         ess_bdr = 1;
         h1_fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

         BilinearForm paform(&h1_fespace);
         ConstantCoefficient one(1.0);
         paform.SetAssemblyLevel(AssemblyLevel::PARTIAL);
         paform.AddDomainIntegrator(new DiffusionIntegrator(one));
         paform.Assemble();
         Vector pa_diag(h1_fespace.GetVSize());
         paform.AssembleDiagonal(pa_diag);
         OperatorJacobiSmoother pa_smoother(pa_diag, ess_tdof_list);

         GridFunction x(&h1_fespace);
         x = 0.0;
         GridFunction b(&h1_fespace);
         b = 1.0;
         BilinearForm faform(&h1_fespace);
         faform.AddDomainIntegrator(new DiffusionIntegrator(one));
         faform.SetDiagonalPolicy(Matrix::DIAG_ONE);
         faform.Assemble();
         faform.Finalize();
         OperatorPtr A_fa;
         Vector B, X;
         faform.FormLinearSystem(ess_tdof_list, x, b, A_fa, X, B);
         DSmoother fa_smoother((SparseMatrix&)(*A_fa));

         Vector xin(h1_fespace.GetTrueVSize());
         xin.Randomize();
         Vector y_fa(xin);
         y_fa = 0.0;
         Vector y_pa(xin);
         y_pa = 0.0;
         fa_smoother.Mult(xin, y_fa);
         pa_smoother.Mult(xin, y_pa);

         y_fa -= y_pa;
         REQUIRE(y_fa.Norml2() < 1.e-12);

         delete h1_fec;
      }
   }
}
