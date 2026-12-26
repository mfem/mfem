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

#include <algorithm>
#include <limits>
#include <memory>

using namespace mfem;

namespace bounds_test
{

// Linear interpolation of the values v at the (sorted) points cp, at x.
static real_t PLInterp(const Vector &cp, const Vector &v, real_t x)
{
   const int n = cp.Size();
   const real_t *b = cp.GetData();
   int k = int(std::upper_bound(b, b + n, x) - b) - 1;
   k = std::max(0, std::min(k, n - 2));
   const real_t t = (x - cp(k)) / (cp(k+1) - cp(k));
   return (1.0 - t) * v(k) + t * v(k+1);
}

// q(x) = sum_i c_i B_i(x) + s with the quadratic Bernstein polynomials B_i.
// Its minimum on [0,1] is negative for s < 0.026835, and it is attained in the
// interior of the element (see https://github.com/mfem/mfem/issues/5834).
static const real_t c_q[3] = {0.1403, -0.4149, 0.8742};

static real_t QMin(real_t s)
{
   const real_t a = c_q[0] - 2.0*c_q[1] + c_q[2];
   return s + c_q[0] - (c_q[0] - c_q[1])*(c_q[0] - c_q[1]) / a;
}

} // namespace bounds_test

using namespace bounds_test;

// The piecewise linear bounds of each 1D basis function, constructed with the
// minimum number of control points returned by GetMinimumPointsForGivenBases,
// must enclose the basis function everywhere in [0,1].
TEST_CASE("PLBound bounds of 1D bases", "[PLBound]")
{
   const int b_type = GENERATE(int(BasisType::GaussLegendre),
                               int(BasisType::GaussLobatto),
                               int(BasisType::Positive));
   const int cp_type = GENERATE(0, 1);
   const int nsamples = 4000;
   const real_t eps = 1e3 * std::numeric_limits<real_t>::epsilon();

   for (int nb = 2; nb <= 12; nb++)
   {
      CAPTURE(b_type, cp_type, nb);
      const PLBound plb2(nb, 2*nb, b_type, cp_type, 0.0);
      const int ncp = plb2.GetMinimumPointsForGivenBases(nb, b_type, cp_type);
      const PLBound plb(nb, ncp, b_type, cp_type, 0.0);

      const Vector &cp = plb.GetControlPoints();
      const DenseMatrix lower = plb.GetLowerBoundMatrix(1); // ncp x nb
      const DenseMatrix upper = plb.GetUpperBoundMatrix(1);
      Poly_1D::Basis &basis = poly1d.GetBasis(nb - 1, b_type);

      Vector shape(nb), lcol(ncp), ucol(ncp);
      real_t max_lower_violation = 0.0, max_upper_violation = 0.0;
      for (int k = 0; k <= nsamples; k++)
      {
         const real_t x = real_t(k) / nsamples;
         basis.Eval(x, shape);
         for (int i = 0; i < nb; i++)
         {
            lower.GetColumn(i, lcol);
            upper.GetColumn(i, ucol);
            const real_t lv = PLInterp(cp, lcol, x) - shape(i);
            const real_t uv = shape(i) - PLInterp(cp, ucol, x);
            max_lower_violation = std::max(max_lower_violation, lv);
            max_upper_violation = std::max(max_upper_violation, uv);
         }
      }
      CAPTURE(ncp, max_lower_violation, max_upper_violation);
      REQUIRE(max_lower_violation <= eps);
      REQUIRE(max_upper_violation <= eps);
   }
}

// Regression test for https://github.com/mfem/mfem/issues/5834: the lower bound
// returned by GridFunction::GetBounds for a Bernstein (positive) basis must not
// exceed the true minimum of the function.
TEST_CASE("GridFunction::GetBounds with positive bases",
          "[PLBound][GridFunction]")
{
   const int dim = GENERATE(1, 2, 3);
   const bool h1 = GENERATE(false, true);
   const real_t s = GENERATE(0.0, 0.025);
   CAPTURE(dim, h1, s);

   const int order = 2;
   Mesh mesh;
   if (dim == 1)
   {
      mesh = Mesh::MakeCartesian1D(1);
   }
   else if (dim == 2)
   {
      mesh = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
   }
   else
   {
      mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
   }
   std::unique_ptr<FiniteElementCollection> fec;
   if (h1) { fec.reset(new H1Pos_FECollection(order, dim)); }
   else { fec.reset(new L2_FECollection(order, dim, BasisType::Positive)); }
   FiniteElementSpace fes(&mesh, fec.get());

   // Set q(x) = sum_i (c_i + s) B_i(x), extended as a constant in y and z.
   // Since the Bernstein bases sum to one, the lexicographic coefficient with
   // 1D index i in x is c_i + s.
   GridFunction gf(&fes);
   Array<int> dofs;
   fes.GetElementDofs(0, dofs);
   const FiniteElement *fe = fes.GetFE(0);
   const auto *tfe = dynamic_cast<const TensorBasisElement *>(fe);
   REQUIRE(tfe != nullptr);
   const Array<int> &dof_map = tfe->GetDofMap(); // empty if lexicographic
   const int nb = order + 1;
   for (int l = 0; l < fe->GetDof(); l++)
   {
      const int native = dof_map.Size() > 0 ? dof_map[l] : l;
      gf(dofs[native]) = c_q[l % nb] + s;
   }

   // Check that gf represents q by computing its exact
   // minimum along x from three point evaluations.
   IntegrationPoint ip;
   ip.Set3(0.0, 0.5, 0.5);
   const real_t q0 = gf.GetValue(0, ip);
   ip.x = 0.5;
   const real_t qh = gf.GetValue(0, ip);
   ip.x = 1.0;
   const real_t q1 = gf.GetValue(0, ip);
   // Reconstruct q(x) = a*x*x + b*x + c.
   const real_t a = 2.0 * (q0 + q1 - 2.0 * qh);
   const real_t b = q1 - q0 - a;
   real_t gf_min = std::min(q0, q1);
   if (a > 0.0)
   {
      const real_t xmin = -b / (2.0 * a);
      if (xmin > 0.0 && xmin < 1.0)
      {
         gf_min = std::min(gf_min, (a * xmin + b) * xmin + q0);
      }
   }
   const real_t qmin = QMin(s);
   REQUIRE(gf_min == MFEM_Approx(qmin, 1e-6));
   
   Vector lower, upper;
   gf.GetBounds(lower, upper);
   CAPTURE(qmin, lower(0));
   REQUIRE(lower(0) <= qmin);
}
