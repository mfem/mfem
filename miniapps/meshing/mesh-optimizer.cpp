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
//
//            --------------------------------------------------
//            Mesh Optimizer Miniapp: Optimize high-order meshes
//            --------------------------------------------------
//
// This miniapp performs mesh optimization using the Target-Matrix Optimization
// Paradigm (TMOP) by P.Knupp et al., and a global variational minimization
// approach. It minimizes the quantity sum_T int_T mu(J(x)), where T are the
// target (ideal) elements, J is the Jacobian of the transformation from the
// target to the physical element, and mu is the mesh quality metric. This
// metric can measure shape, size or alignment of the region around each
// quadrature point. The combination of targets & quality metrics is used to
// optimize the physical node positions, i.e., they must be as close as possible
// to the shape / size / alignment of their targets. This code also demonstrates
// a possible use of nonlinear operators (the class TMOP_QualityMetric, defining
// mu(J), and the class TMOP_Integrator, defining int mu(J)), as well as their
// coupling to Newton methods for solving minimization problems. Note that the
// utilized Newton methods are oriented towards avoiding invalid meshes with
// negative Jacobian determinants. Each Newton step requires the inversion of a
// Jacobian matrix, which is done through an inner linear solver.
//
// Compile with: make mesh-optimizer
//
// Sample runs:
//   Adapted analytic shape:
//     mesh-optimizer -m square01.mesh -o 2 -rs 2 -mid 2 -tid 4 -ni 200 -bnd -qt 1 -qo 8
//   Adapted analytic size+orientation:
//     mesh-optimizer -m square01.mesh -o 2 -rs 2 -mid 14 -tid 4 -ni 100 -bnd -qt 1 -qo 8
//   Adapted analytic shape+orientation (AD):
//     mesh-optimizer -m square01.mesh -o 3 -rs 2 -mid 85 -tid 4 -ni 100 -bnd -qt 1 -qo 8 -rtol 1e-6
//
//   Adapted analytic shape and/or size with hr-adaptivity:
//     mesh-optimizer -m square01.mesh -o 2 -tid 9  -ni 50 -li 20 -hmid 55 -mid 7 -hr
//     mesh-optimizer -m square01.mesh -o 2 -tid 10 -ni 50 -li 20 -hmid 55 -mid 7 -hr
//     mesh-optimizer -m square01.mesh -o 2 -tid 11 -ni 50 -li 20 -hmid 58 -mid 7 -hr
//
//   Adapted discrete size:
//     mesh-optimizer -m square01.mesh -o 2 -rs 2 -mid 94 -tid 5 -ni 50 -qo 4 -nor
//     (requires GSLIB):
//   * mesh-optimizer -m square01.mesh -o 2 -rs 2 -mid 80 -tid 5 -ni 50 -qo 4 -nor -mno 1 -ae 1
//   Adapted discrete size NC mesh;
//     mesh-optimizer -m amr-quad-q2.mesh -o 2 -rs 2 -mid 94 -tid 5 -ni 50 -qo 4 -nor
//   Adapted discrete size 3D with PA:
//     mesh-optimizer -m cube.mesh -o 2 -rs 2 -mid 321 -tid 5 -ls 3 -nor -pa -rtol 1e-8
//   Adapted discrete size 3D with PA on device (requires CUDA):
//   * mesh-optimizer -m cube.mesh -o 3 -rs 3 -mid 321 -tid 5 -ls 3 -nor -lc 0.1 -pa -d cuda
//   Adapted discrete size; explicit combo of metrics; mixed tri/quad mesh:
//     mesh-optimizer -m ../../data/square-mixed.mesh -o 2 -rs 2 -mid 2 -tid 5 -ni 200 -bnd -qo 6 -cmb 2 -nor
//   Adapted discrete size+aspect_ratio:
//     mesh-optimizer -m square01.mesh -o 2 -rs 2 -mid 7 -tid 6 -ni 100
//   Adapted discrete size+orientation (AD):
//      mesh-optimizer -m square01.mesh -o 2 -rs 2 -mid 36 -tid 8 -qo 4 -nor -rtol 1e-6
//   Adapted discrete aspect ratio (3D):
//     mesh-optimizer -m cube.mesh -o 2 -rs 2 -mid 302 -tid 7 -ni 20 -bnd -qt 1 -qo 8
//
//   Periodic 2D + adapted discrete size:
//     mesh-optimizer -m ../../data/periodic-square.mesh -o 2 -rs 4 -mid 94 -tid 5 -qo 4 -nor
//     mesh-optimizer -m periodic-tri.mesh -o 2 -rs 4 -mid 94 -tid 5 -qo 4 -nor
//   Periodic 3D + adapted discrete size + PA:
//     mesh-optimizer -m periodic-cube.mesh -o 2 -rs 2 -mid 338 -tid 5 -nor -rtol 1e-6 -qo 4 -pa
//   Periodic 2D NC mesh + adapted discrete size + PA:
//     (the mesh is in the mfem/data GitHub repository)
//   * mesh-optimizer -m ../../../data/periodic/per-amr-square.mesh -o 2 -mid 94 -tid 5 -ni 50 -qo 4 -nor -pa
//
//   Adaptive limiting:
//     mesh-optimizer -m stretched2D.mesh -rs 1 -o 2 -mid 2 -tid 1 -ni 50 -qo 5 -nor -vl 1 -alc 1.0
//     mesh-optimizer -m stretched3D.mesh -rs 2 -o 2 -mid 302 -tid 1 -rtol 1e-7 -qo 5 -nor -vl 1 -alc 2.0 -pa
//   Adaptive limiting through the L-BFGS solver:
//     mesh-optimizer -m stretched2D.mesh -o 2 -mid 2 -tid 1 -ni 400 -qo 5 -nor -vl 1 -alc 0.5 -st 1 -rtol 1e-8
//
//   Blade shape:
//     mesh-optimizer -m blade.mesh -o 4 -mid 2 -tid 1 -ni 30 -ls 3 -art 1 -bnd -qt 1 -qo 8
//   Blade shape + bounded Jacobian determinant:
//     * mesh-optimizer -m blade.mesh -o 4 -mid 2 -tid 1 -ni 30 -ls 3 -art 1 -bnd -qt 1 -qo 8 -db
//   Blade shape (AD):
//     mesh-optimizer -m blade.mesh -o 4 -mid 11 -tid 1 -ni 30 -ls 3 -art 1 -bnd -qt 1 -qo 8
//     (requires CUDA):
//   * mesh-optimizer -m blade.mesh -o 4 -mid 2 -tid 1 -ni 30 -ls 3 -art 1 -bnd -qt 1 -qo 8 -d cuda
//   Blade limited shape:
//     mesh-optimizer -m blade.mesh -o 4 -mid 2 -tid 1 -bnd -qt 1 -qo 8 -lc 5000
//   ICF shape and equal size:
//     mesh-optimizer -o 3 -mid 80 -bec -tid 2 -ni 25 -ls 3 -art 2 -qo 5
//   ICF shape and initial size:
//     mesh-optimizer -o 3 -mid 9 -tid 3 -ni 30 -ls 3 -bnd -qt 1 -qo 8
//   ICF shape:
//     mesh-optimizer -o 3 -mid 1 -tid 1 -ni 100 -bnd -qt 1 -qo 8
//   ICF limited shape:
//     mesh-optimizer -o 3 -mid 1 -tid 1 -ni 100 -bnd -qt 1 -qo 8 -lc 10
//   ICF combo shape + size (rings, slow convergence):
//     mesh-optimizer -o 3 -mid 1 -tid 1 -ni 1000 -bnd -qt 1 -qo 8 -cmb 1
//   Mixed tet / cube / hex mesh with limiting:
//     mesh-optimizer -m ../../data/fichera-mixed-p2.mesh -o 4 -rs 1 -mid 301 -tid 1 -fix-bnd -qo 6 -nor -lc 0.25
//   3D pinched sphere shape (the mesh is in the mfem/data GitHub repository):
//   * mesh-optimizer -m ../../../mfem_data/ball-pert.mesh -o 4 -mid 303 -tid 1 -ni 20 -li 500 -fix-bnd
//   2D non-conforming shape and equal size:
//     mesh-optimizer -m ./amr-quad-q2.mesh -o 2 -rs 1 -mid 9 -tid 2 -ni 200 -bnd -qt 1 -qo 8
//
//   2D untangling:
//     mesh-optimizer -m jagged.mesh -o 2 -mid 22 -tid 1 -ni 50 -li 50 -qo 4 -fd -vl 1
//   2D untangling with shifted barrier metric:
//     mesh-optimizer -m jagged.mesh -o 2 -mid 4 -tid 1 -ni 50 -qo 4 -vl 1 -btype 1
//   3D untangling (the mesh is in the mfem/data GitHub repository):
//   * mesh-optimizer -m ../../../mfem_data/cube-holes-inv.mesh -o 3 -mid 313 -tid 1 -rtol 1e-5 -li 50 -qo 4 -fd -vl 1

#include "mfem.hpp"
#include "../common/mfem-common.hpp"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <vector>
#include "mesh-optimizer.hpp"

using namespace mfem;
using namespace std;

// TMOPNewtonSolver with public access to the protected members used by the
// Newton iteration inlined in main().
class TMOPNewtonSolverInl : public TMOPNewtonSolver
{
public:
   using TMOPNewtonSolver::TMOPNewtonSolver;
   using TMOPNewtonSolver::x_0;
   using TMOPNewtonSolver::r;
   using TMOPNewtonSolver::c;
   using TMOPNewtonSolver::lin_rtol_type;
   using TMOPNewtonSolver::AdaptiveLinRtolPreSolve;
   using TMOPNewtonSolver::AdaptiveLinRtolPostSolve;
   using TMOPNewtonSolver::oper;
   using TMOPNewtonSolver::prec;
   using TMOPNewtonSolver::print_options;
   using TMOPNewtonSolver::max_iter;
   using TMOPNewtonSolver::rel_tol;
   using TMOPNewtonSolver::abs_tol;
   using TMOPNewtonSolver::Norm;
};

// Effect of the float vs double Mult TMOP kernel on the Newton residual norm.
// The residual is r = R^T y_E (essential dofs zeroed), so a float kernel
// changes it by dr = R^T (y_d - y_f)_E (essential dofs zeroed). Per element,
// to first order: delta |r|^2_e = 2 (R r)_e . (y_d - y_f)_e.
// Also reported: the exact relative change of |r| and the floor |dr|/|r_0|,
// i.e., the lowest relative tolerance reachable with a float Mult kernel.
class NormProfiler
{
public:
   /// Selection of the float elements in Switch().
   enum Selection
   {
      UNIFORM = 0, ///< uniform threshold budget / ne (one pass), conservative
      GREEDY = 1, ///< smallest estimates first (sorting), the largest set
   };

private:
   const Operator *R;           // element restriction (lexicographic)
   const Array<int> &ess_tdofs; // essential dofs, zeroed in the residual
   Vector sens; // per-element first-order change of |r|^2, relative, max
   Vector re;   // E-vector R r of the residual
   Vector dr;   // change of the residual R^T dy (essential dofs zeroed)
   Vector rf;   // residual with the float kernel, r - dr
   Vector est;  // per-element bound of the change of |r|^2 (switching)
   Vector dyF;  // E-vector of dy on the float elements only (switching)
   Vector flt;  // indicator of the float elements (1) of the last Switch()
   real_t max_rel = 0.;   // max relative change of |r| with a float kernel
   real_t max_floor = 0.; // max |dr|/|r_0|, the reachable rel. tolerance
   real_t dof_mult;           // maximum dof multiplicity
   real_t sw_frac = 0.;   // max fraction of float elements in Switch()
   real_t sw_change = 0.; // max relative change of |r| in Switch()
   // Totals over the whole run (not reset):
   long long tot_float = 0; // float / all element evaluations
   int tot_sw = 0;          // number of Switch() calls

public:
   NormProfiler(const FiniteElementSpace &fes, const Array<int> &ess)
      : R(fes.GetElementRestriction(ElementDofOrdering::LEXICOGRAPHIC)),
        ess_tdofs(ess), sens(fes.GetNE()), re(R->Height()), flt(fes.GetNE())
   {
      sens = 0.; flt = 0.;
      // Calculate maximum dof multiplicity
      Vector ones(R->Height()), cnt(R->Width());
      ones = 1.;
      R->MultTranspose(ones, cnt);
      dof_mult = cnt.Max();
   }

   /** @brief Precision switching of the Mult kernel, based on the double
       residual r (input/output) and the float-double differences of the last
       profiled Mult. The contributions of the elements in a set F are replaced
       by the float ones, r <- r - dr_F, such that | |r - dr_F| - |r| | <= tol.
       The set F is selected by the method @a sel, see Selection:
         UNIFORM: est_e <= budget / ne (one pass, conservative).
         GREEDY:  smallest estimates first (sorting, the largest F),
       This uses the
       rigorous per-element bound of the change of |r|^2:
         | |r - dr_F|^2 - |r|^2 | <= sum_{e in F} est_e,
         est_e = 2 |(R r)_e| |dy_e| + m |dy_e|^2,
       with m the maximum dof multiplicity, and the budget
         min((|r| + tol)^2 - |r|^2, |r|^2 - (|r| - tol)^2) = 2 |r| tol - tol^2
       (zero if tol > 2 |r|), which bounds the change in both directions.
       Returns the fraction of float elements. */
   real_t Switch(const TMOP_Integrator &ti, Vector &r, real_t tol,
                 int sel = Selection::UNIFORM)
   {
      const Vector &diff = ti.GetPrecisionDiff_Mult();
      if (diff.Size() != re.Size()) { return 0.; }
      const int ne = sens.Size(), esz = re.Size() / ne;
      const real_t nr = r.Norml2();
      const real_t budget = std::max(real_t(0.), 2. * nr * tol - tol * tol);

      // Per-element estimates.
      R->Mult(r, re);
      est.SetSize(ne);
      const real_t *red = re.HostRead(), *df = diff.HostRead();
      for (int e = 0; e < ne; e++)
      {
         real_t rr_e = 0., dd_e = 0.;
         for (int i = e*esz; i < (e+1)*esz; i++)
         {
            rr_e += red[i] * red[i];
            dd_e += df[i] * df[i];
         }
         est(e) = 2. * sqrt(rr_e * dd_e) + dof_mult * dd_e;
      }

      // Selection of the float elements.
      dyF.SetSize(re.Size());
      dyF = 0.;
      flt = 0.;
      int nf = 0;
      auto AddFloat = [&](int e)
      {
         flt(e) = 1.;
         nf++;
         for (int i = e*esz; i < (e+1)*esz; i++) { dyF(i) = df[i]; }
      };
      if (sel == UNIFORM)
      {
         // Uniform threshold: at most ne elements, each within budget / ne.
         const real_t t = budget / ne;
         for (int e = 0; e < ne; e++)
         {
            if (est(e) <= t) { AddFloat(e); }
         }
      }
      else if (sel == GREEDY)
      {
         // Greedy: smallest estimates first, while the budget allows.
         std::vector<int> order(ne);
         std::iota(order.begin(), order.end(), 0);
         std::sort(order.begin(), order.end(),
         [&](int i, int j) { return est(i) < est(j); });
         real_t sum = 0.;
         for (int e : order)
         {
            if (sum + est(e) > budget) { break; }
            sum += est(e);
            AddFloat(e);
         }
      }
      else { MFEM_ABORT("Unknown precision switching selection " << int(sel)); }

      // Mixed precision residual: r <- r - R^T dy_F (essential dofs zeroed).
      dr.SetSize(r.Size());
      R->MultTranspose(dyF, dr);
      dr.SetSubVector(ess_tdofs, 0.0);
      r -= dr;

      const real_t frac = real_t(nf) / ne;
      sw_frac = std::max(sw_frac, frac);
      if (nr > 0.) { sw_change = std::max(sw_change, abs(r.Norml2() - nr) / nr); }
      tot_float += nf; tot_sw++;
      return frac;
   }

   // Prints the float vs. double element evaluations averaged over all
   // Switch() calls of the run.
   void ReportTotals() const
   {
      const int NE = sens.Size();
      const long long tot_elem = (long long)NE * tot_sw;
      if (tot_sw == 0) { return; }
      cout << "Precision switching totals: "
           << "float els " << real_t(tot_float) / tot_sw
           << " (" << 100. * tot_float / tot_elem << " %), "
           << "double els " << real_t(tot_elem - tot_float) / tot_sw
           << " (" << 100. * (tot_elem - tot_float) / tot_elem << " %)" << endl;
   }

   // Indicator of the float elements of the last Switch() call.
   const Vector &GetFloatElements() const { return flt; }

   // To be called right after the Mult that computed the residual r.
   void Profile(const TMOP_Integrator &ti, const Vector &r, real_t norm0)
   {
      const Vector &diff = ti.GetPrecisionDiff_Mult();
      if (diff.Size() != re.Size()) { return; }
      const real_t rr = r * r;
      if (rr == 0.) { return; }

      // Per-element first-order change of |r|^2.
      const int ne = sens.Size(), esz = re.Size() / ne;
      R->Mult(r, re);
      const real_t *red = re.HostRead(), *df = diff.HostRead();
      for (int e = 0; e < ne; e++)
      {
         real_t d = 0.;
         for (int i = e*esz; i < (e+1)*esz; i++) { d += 2. * red[i] * df[i]; }
         sens[e] = std::max(sens[e], ne * abs(d / rr));
      }

      // Exact change of the residual: r_f = r - dr.
      dr.SetSize(r.Size());
      R->MultTranspose(diff, dr);
      dr.SetSubVector(ess_tdofs, 0.0);
      rf.SetSize(r.Size());
      subtract(r, dr, rf);
      const real_t nr = sqrt(rr);
      max_rel = std::max(max_rel, abs(rf.Norml2() - nr) / nr);
      max_floor = std::max(max_floor, dr.Norml2() / norm0);
   }

   const Vector &GetSensitivity() const { return sens; }

   void Reset()
   {
      sens = 0.;
      max_rel = max_floor = sw_frac = sw_change = 0.;
   }

   void Report() const
   {
      int e_max = 0, e_min = 0;
      for (int e = 0; e < sens.Size(); e++)
      {
         if (sens(e) > sens(e_max)) { e_max = e; }
         if (sens(e) < sens(e_min)) { e_min = e; }
      }
      cout << "Newton norm sensitivity: "
           << "max " << sens(e_max) << " (element " << e_max << "), "
           << "min " << sens(e_min) << " (element " << e_min << "), "
           << "max rel. change " << max_rel << ", "
           << "max |dr|/|r_0| " << max_floor
           << endl;
      if (tot_sw > 0)
      {
         cout << "Newton norm switching: float elements " << 100. * sw_frac
              << " %, rel. change of |r| " << sw_change << endl;
      }
   }
};

// Jacobi smoother that records the vectors of its last application, so that
// DotProfiler can identify the preconditioned dot products of MINRES.
class ProfiledJacobi : public OperatorJacobiSmoother
{
public:
   mutable const Vector *last_in = nullptr, *last_out = nullptr;

   void Mult(const Vector &x, Vector &y) const override
   {
      OperatorJacobiSmoother::Mult(x, y);
      last_in = &x; last_out = &y;
   }
};

// Inner product for MINRES that profiles the dot products:
// - nominal: per-element share of the dot product,
// - alpha: per-element effect of the float vs double GradMult TMOP kernel on
//   the Lanczos coefficient alpha = z.(A z). Since A z = R^T (A z)_E, we have
//   z.(A z) = (R z).(A z)_E and the change due to the kernel precision is
//   delta alpha_e = (R z)_e . (y_d - y_f)_e, where R z is the kernel input.
// - beta: per-element effect of the float vs double GradAssemble TMOP kernel
//   (through the diagonal D) on the preconditioned dots beta^2 = v.(P v) and
//   eta^2 = (P v).v of MINRES with the Jacobi preconditioner P = |D|^{-1}.
//   To first order, with y = P v and D = R^T d_E (taking sign(D) = 1):
//   delta beta^2 = -sum_i y_i^2 delta D_i = -sum_e (R (y o y))_e . (d_d - d_f)_e.
// The returned dot product is always the unmodified (double) one.
class DotProfiler : public InnerProductOperator
{
   const FiniteElementSpace &fes;
   const TMOP_Integrator *integ; // not owned, may be null
   const ProfiledJacobi *prec;   // not owned, may be null
   const Operator *R;            // element restriction (lexicographic)
   Vector sens, sens_alpha, sens_beta, xe, w;
   real_t max_rel_alpha = 0., max_rel_beta = 0.;
   int n_alpha = 0, n_beta = 0;

   void BetaSensitivity(const Vector &y, real_t dot)
   {
      const Vector &diff = integ->GetPrecisionDiff_GradDiag();
      if (diff.Size() != xe.Size()) { return; }
      const int ne = sens.Size(), n = y.Size();

      // w = y o y, xe = R w
      w.SetSize(n);
      const real_t *yd = y.HostRead();
      for (int i = 0; i < n; i++) { w(i) = yd[i] * yd[i]; }
      R->Mult(w, xe);

      const int esz = xe.Size() / ne;
      const real_t *we = xe.HostRead(), *df = diff.HostRead();
      real_t total = 0.;
      for (int e = 0; e < ne; e++)
      {
         real_t db = 0.;
         for (int i = e*esz; i < (e+1)*esz; i++) { db -= we[i] * df[i]; }
         total += db;
         sens_beta[e] = std::max(sens_beta[e], ne * abs(db / dot));
      }
      max_rel_beta = std::max(max_rel_beta, abs(total / dot));
      n_beta++;
   }

public:
   DotProfiler(const FiniteElementSpace &fes,
               const TMOP_Integrator *integ = nullptr,
               const ProfiledJacobi *prec = nullptr)
      : fes(fes), integ(integ), prec(prec),
        R(fes.GetElementRestriction(ElementDofOrdering::LEXICOGRAPHIC)),
        sens(fes.GetNE()), sens_alpha(fes.GetNE()), sens_beta(fes.GetNE()),
        xe(R->Height())
   { sens = 0.; sens_alpha = 0.; sens_beta = 0.; }

   real_t Eval(const Vector &x, const Vector &y) override
   {
      const real_t dot = x * y;
      const int ne = sens.Size();

      // Nominal sensitivity.
      {
         const real_t *xd = x.HostRead();
         const real_t *yd = y.HostRead();
         Array<int> vdofs;
         for (int e = 0; e < ne; e++)
         {
            real_t sum = 0.;
            fes.GetElementVDofs(e, vdofs);
            for (int vdof : vdofs)
            {
               sum += xd[vdof] * yd[vdof];
            }
            sum *= ne / dot;
            sens[e] = std::max(sens[e], sqrt(abs(sum)));
         }
      }

      // Beta/eta sensitivity: only for the dot that pairs the input and the
      // output of the last Jacobi application (each application used once).
      if (integ && prec && dot != 0. && prec->last_in)
      {
         const Vector *in = prec->last_in, *out = prec->last_out;
         if ((&x == in && &y == out) || (&x == out && &y == in))
         {
            BetaSensitivity(*out, dot);
            prec->last_in = prec->last_out = nullptr;
            return dot;
         }
      }

      // Alpha sensitivity: only for the dot that pairs with the last profiled
      // GradMult, i.e. when R x equals the input of that kernel call.
      if (integ && dot != 0.)
      {
         const Vector &in = integ->GetPrecisionInput_GradMult();
         const Vector &diff = integ->GetPrecisionDiff_GradMult();
         if (in.Size() == xe.Size() && diff.Size() == xe.Size())
         {
            R->Mult(x, xe);
            const real_t *xed = xe.HostRead(), *ind = in.HostRead();
            real_t dn = 0., nn = 0.;
            for (int i = 0; i < xe.Size(); i++)
            {
               dn = std::max(dn, abs(xed[i] - ind[i]));
               nn = std::max(nn, abs(ind[i]));
            }
            if (dn <= 1e-12 * nn)
            {
               const int esz = xe.Size() / ne;
               const real_t *df = diff.HostRead();
               real_t total = 0.;
               for (int e = 0; e < ne; e++)
               {
                  real_t da = 0.;
                  for (int i = e*esz; i < (e+1)*esz; i++)
                  {
                     da += xed[i] * df[i];
                  }
                  total += da;
                  sens_alpha[e] = std::max(sens_alpha[e], ne * abs(da / dot));
               }
               max_rel_alpha = std::max(max_rel_alpha, abs(total / dot));
               n_alpha++;
            }
         }
      }

      return dot;
   }

   const Vector& GetSensitivity() const { return sens; }
   const Vector& GetSensitivityAlpha() const { return sens_alpha; }
   const Vector& GetSensitivityBeta() const { return sens_beta; }

   // Resets the collected sensitivities and statistics.
   void Reset()
   {
      sens = 0.; sens_alpha = 0.; sens_beta = 0.;
      max_rel_alpha = max_rel_beta = 0.;
      n_alpha = n_beta = 0;
   }

   void Report() const
   {
      int e_max = 0, e_min = 0;
      for (int e = 0; e < sens_alpha.Size(); e++)
      {
         if (sens_alpha(e) > sens_alpha(e_max)) { e_max = e; }
         if (sens_alpha(e) < sens_alpha(e_min)) { e_min = e; }
      }
      cout << "Dot alpha sensitivity: "
           << "max " << sens_alpha(e_max) << " (element " << e_max << "), "
           << "min " << sens_alpha(e_min) << " (element " << e_min << "), "
           << "max total rel. change " << max_rel_alpha
           << " (" << n_alpha << " alpha dots)" << endl;
      e_max = 0; e_min = 0;
      for (int e = 0; e < sens_beta.Size(); e++)
      {
         if (sens_beta(e) > sens_beta(e_max)) { e_max = e; }
         if (sens_beta(e) < sens_beta(e_min)) { e_min = e; }
      }
      cout << "Dot beta sensitivity: "
           << "max " << sens_beta(e_max) << " (element " << e_max << "), "
           << "min " << sens_beta(e_min) << " (element " << e_min << "), "
           << "max total rel. change " << max_rel_beta
           << " (" << n_beta << " beta/eta dots)" << endl;
   }
};

int main(int argc, char *argv[])
{
   // Set the method's default parameters.
   const char *mesh_file = "icf.mesh";
   int mesh_poly_deg     = 1;
   int rs_levels         = 0;
   real_t jitter         = 0.0;
   int metric_id         = 1;
   int target_id         = 1;
   real_t lim_const      = 0.0;
   real_t adapt_lim_const   = 0.0;
   int quad_type         = 1;
   int quad_order        = 8;
   int solver_type       = 0;
   int solver_iter       = 20;
#ifdef MFEM_USE_SINGLE
   real_t solver_rtol    = 1e-4;
#else
   real_t solver_rtol    = 1e-10;
#endif
   int solver_art_type   = 0;
   int lin_solver        = 2;
   int max_lin_iter      = 100;
   bool move_bnd         = true;
   int combomet          = 0;
   bool bal_expl_combo   = false;
   bool hradaptivity     = false;
   int h_metric_id       = -1;
   bool normalization    = false;
   bool visualization    = true;
   int verbosity_level   = 0;
   bool fdscheme         = false;
   int adapt_eval        = 0;
   bool exactaction      = false;
   bool integ_over_targ  = true;
   const char *devopt    = "cpu";
   bool pa               = false;
   int n_hr_iter         = 5;
   int n_h_iter          = 1;
   int mesh_node_order   = 0;
   int barrier_type      = 0;
   int worst_case_type   = 0;
   bool detj_bound       = false;
   bool prec_prof        = false;
   real_t prec_switch    = 0.0;
   int prec_switch_sel   = NormProfiler::Selection::UNIFORM;

   // Parse command-line options.
   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh",
                  "Mesh file to use.");
   args.AddOption(&mesh_poly_deg, "-o", "--order",
                  "Polynomial degree of mesh finite element space.");
   args.AddOption(&rs_levels, "-rs", "--refine-serial",
                  "Number of times to refine the mesh uniformly in serial.");
   args.AddOption(&jitter, "-ji", "--jitter",
                  "Random perturbation scaling factor.");
   args.AddOption(&metric_id, "-mid", "--metric-id",
                  "Mesh optimization metric:\n\t"
                  "T-metrics\n\t"
                  "1  : |T|^2                          -- 2D no type\n\t"
                  "2  : 0.5|T|^2/tau-1                 -- 2D shape (condition number)\n\t"
                  "7  : |T-T^-t|^2                     -- 2D shape+size\n\t"
                  "9  : tau*|T-T^-t|^2                 -- 2D shape+size\n\t"
                  "14 : |T-I|^2                        -- 2D shape+size+orientation\n\t"
                  "22 : 0.5(|T|^2-2*tau)/(tau-tau_0)   -- 2D untangling\n\t"
                  "50 : 0.5|T^tT|^2/tau^2-1            -- 2D shape\n\t"
                  "55 : (tau-1)^2                      -- 2D size\n\t"
                  "56 : 0.5(sqrt(tau)-1/sqrt(tau))^2   -- 2D size\n\t"
                  "58 : |T^tT|^2/(tau^2)-2*|T|^2/tau+2 -- 2D shape\n\t"
                  "77 : 0.5(tau-1/tau)^2               -- 2D size\n\t"
                  "80 : (1-gamma)mu_2 + gamma mu_77    -- 2D shape+size\n\t"
                  "85 : |T-|T|/sqrt(2)I|^2             -- 2D shape+orientation\n\t"
                  "90 : balanced combo mu_50 & mu_77   -- 2D shape+size\n\t"
                  "94 : balanced combo mu_2 & mu_56    -- 2D shape+size\n\t"
                  "98 : (1/tau)|T-I|^2                 -- 2D shape+size+orientation\n\t"
                  // "211: (tau-1)^2-tau+sqrt(tau^2+eps)  -- 2D untangling\n\t"
                  // "252: 0.5(tau-1)^2/(tau-tau_0)       -- 2D untangling\n\t"
                  "301: (|T||T^-1|)/3-1              -- 3D shape\n\t"
                  "302: (|T|^2|T^-1|^2)/9-1          -- 3D shape\n\t"
                  "303: (|T|^2)/3/tau^(2/3)-1        -- 3D shape\n\t"
                  "304: (|T|^3)/3^{3/2}/tau-1        -- 3D shape\n\t"
                  //"311: (tau-1)^2-tau+sqrt(tau^2+eps)-- 3D untangling\n\t"
                  "313: (|T|^2)(tau-tau0)^(-2/3)/3   -- 3D untangling\n\t"
                  "315: (tau-1)^2                    -- 3D no type\n\t"
                  "316: 0.5(sqrt(tau)-1/sqrt(tau))^2 -- 3D no type\n\t"
                  "321: |T-T^-t|^2                   -- 3D shape+size\n\t"
                  "322: |T-adjT^-t|^2                -- 3D shape+size\n\t"
                  "323: |J|^3-3sqrt(3)ln(det(J))-3sqrt(3)  -- 3D shape+size\n\t"
                  "328: balanced combo mu_301 & mu_316   -- 3D shape+size\n\t"
                  "332: (1-gamma) mu_302 + gamma mu_315  -- 3D shape+size\n\t"
                  "333: (1-gamma) mu_302 + gamma mu_316  -- 3D shape+size\n\t"
                  "334: (1-gamma) mu_303 + gamma mu_316  -- 3D shape+size\n\t"
                  "328: balanced combo mu_302 & mu_318   -- 3D shape+size\n\t"
                  "347: (1-gamma) mu_304 + gamma mu_316  -- 3D shape+size\n\t"
                  // "352: 0.5(tau-1)^2/(tau-tau_0)      -- 3D untangling\n\t"
                  "360: (|T|^3)/3^{3/2}-tau              -- 3D shape\n\t"
                  "A-metrics\n\t"
                  "11 : (1/4*alpha)|A-(adjA)^T(W^TW)/omega|^2 -- 2D shape\n\t"
                  "36 : (1/alpha)|A-W|^2                      -- 2D shape+size+orientation\n\t"
                  "49 : (1-gamma) mu_2 + gamma nu_50          -- 2D shape+skew\n\t"
                  "51 : see fem/tmop.hpp                      -- 2D size+skew\n\t"
                  "107: (1/2*alpha)|A-|A|/|W|W|^2             -- 2D shape+orientation\n\t"
                  "126: (1-gamma)nu_11 + gamma*nu_14a         -- 2D shape+size\n\t"
                 );
   args.AddOption(&target_id, "-tid", "--target-id",
                  "Target (ideal element) type:\n\t"
                  "1: Ideal shape, unit size\n\t"
                  "2: Ideal shape, equal size\n\t"
                  "3: Ideal shape, initial size\n\t"
                  "4: Given full analytic Jacobian (in physical space)\n\t"
                  "5: Ideal shape, given size (in physical space)");
   args.AddOption(&lim_const, "-lc", "--limit-const", "Limiting constant.");
   args.AddOption(&adapt_lim_const, "-alc", "--adapt-limit-const",
                  "Adaptive limiting coefficient constant.");
   args.AddOption(&quad_type, "-qt", "--quad-type",
                  "Quadrature rule type:\n\t"
                  "1: Gauss-Lobatto\n\t"
                  "2: Gauss-Legendre\n\t"
                  "3: Closed uniform points");
   args.AddOption(&quad_order, "-qo", "--quad_order",
                  "Order of the quadrature rule.");
   args.AddOption(&solver_type, "-st", "--solver-type",
                  " Type of solver: (default) 0: Newton, 1: LBFGS");
   args.AddOption(&solver_iter, "-ni", "--newton-iters",
                  "Maximum number of Newton iterations.");
   args.AddOption(&solver_rtol, "-rtol", "--newton-rel-tolerance",
                  "Relative tolerance for the Newton solver.");
   args.AddOption(&solver_art_type, "-art", "--adaptive-rel-tol",
                  "Type of adaptive relative linear solver tolerance:\n\t"
                  "0: None (default)\n\t"
                  "1: Eisenstat-Walker type 1\n\t"
                  "2: Eisenstat-Walker type 2");
   args.AddOption(&lin_solver, "-ls", "--lin-solver",
                  "Linear solver:\n\t"
                  "0: l1-Jacobi\n\t"
                  "1: CG\n\t"
                  "2: MINRES\n\t"
                  "3: MINRES + Jacobi preconditioner\n\t"
                  "4: MINRES + l1-Jacobi preconditioner");
   args.AddOption(&max_lin_iter, "-li", "--lin-iter",
                  "Maximum number of iterations in the linear solve.");
   args.AddOption(&move_bnd, "-bnd", "--move-boundary", "-fix-bnd",
                  "--fix-boundary",
                  "Enable motion along horizontal and vertical boundaries.");
   args.AddOption(&combomet, "-cmb", "--combo-type",
                  "Combination of metrics options:\n\t"
                  "0: Use single metric\n\t"
                  "1: Shape + space-dependent size given analytically\n\t"
                  "2: Shape + adapted size given discretely; shared target");
   args.AddOption(&bal_expl_combo, "-bec", "--balance-explicit-combo",
                  "-no-bec", "--balance-explicit-combo",
                  "Automatic balancing of explicit combo metrics.");
   args.AddOption(&hradaptivity, "-hr", "--hr-adaptivity", "-no-hr",
                  "--no-hr-adaptivity",
                  "Enable hr-adaptivity.");
   args.AddOption(&h_metric_id, "-hmid", "--h-metric",
                  "Same options as metric_id. Used to determine refinement"
                  " type for each element if h-adaptivity is enabled.");
   args.AddOption(&normalization, "-nor", "--normalization", "-no-nor",
                  "--no-normalization",
                  "Make all terms in the optimization functional unitless.");
   args.AddOption(&fdscheme, "-fd", "--fd_approximation",
                  "-no-fd", "--no-fd-approx",
                  "Enable finite difference based derivative computations.");
   args.AddOption(&exactaction, "-ex", "--exact_action",
                  "-no-ex", "--no-exact-action",
                  "Enable exact action of TMOP_Integrator.");
   args.AddOption(&integ_over_targ, "-it", "--integrate-target",
                  "-ir", "--integrate-reference",
                  "Integrate over target (-it) or reference (-ir) element.");
   args.AddOption(&visualization, "-vis", "--visualization", "-no-vis",
                  "--no-visualization",
                  "Enable or disable GLVis visualization.");
   args.AddOption(&verbosity_level, "-vl", "--verbosity-level",
                  "Verbosity level for the involved iterative solvers:\n\t"
                  "0: no output\n\t"
                  "1: Newton iterations\n\t"
                  "2: Newton iterations + linear solver summaries\n\t"
                  "3: newton iterations + linear solver iterations");
   args.AddOption(&adapt_eval, "-ae", "--adaptivity-evaluator",
                  "0 - Advection based (DEFAULT), 1 - GSLIB.");
   args.AddOption(&devopt, "-d", "--device",
                  "Device configuration string, see Device::Configure().");
   args.AddOption(&pa, "-pa", "--partial-assembly", "-no-pa",
                  "--no-partial-assembly", "Enable Partial Assembly.");
   args.AddOption(&n_hr_iter, "-nhr", "--n_hr_iter",
                  "Number of hr-adaptivity iterations.");
   args.AddOption(&n_h_iter, "-nh", "--n_h_iter",
                  "Number of h-adaptivity iterations per r-adaptivity"
                  "iteration.");
   args.AddOption(&mesh_node_order, "-mno", "--mesh_node_ordering",
                  "Ordering of mesh nodes."
                  "0 (default): byNodes, 1: byVDIM");
   args.AddOption(&barrier_type, "-btype", "--barrier-type",
                  "0 - None,"
                  "1 - Shifted Barrier,"
                  "2 - Pseudo Barrier.");
   args.AddOption(&worst_case_type, "-wctype", "--worst-case-type",
                  "0 - None,"
                  "1 - Beta,"
                  "2 - PMean.");
   args.AddOption(&detj_bound, "-db", "--detj-bound",
                  "-no-db", "--no-detj-bound",
                  "Enable or disable strict enforcement of positive Jacobian "
                  "determinants to guarantee mesh validity for tensor-product " "elements.");
   args.AddOption(&prec_prof, "-pp", "--prec-profile", "-no-pp",
                  "--no-prec-profile",
                  "Enable precision profiling (compares double and float "
                  "precision results of the PA kernels).");
   args.AddOption(&prec_switch_sel, "-pss", "--prec-switch-select",
                  "Selection of the float elements in precision switching:\n\t"
                  "0 - uniform threshold budget/ne, 1 - greedy (sorting).");
   args.AddOption(&prec_switch, "-psw", "--prec-switch",
                  "Precision switching of the Mult kernel in the Newton\n\t"
                  "residual (0 = off, implies -pp): the float element results\n\t"
                  "are used where |r| changes by at most\n\t"
                  "theta * max(|r|, Newton goal), theta = this value.");
   args.Parse();
   if (prec_switch > 0.) { prec_prof = true; }
   if (!args.Good())
   {
      args.PrintUsage(cout);
      return 1;
   }
   args.PrintOptions(cout);

   if (h_metric_id < 0) { h_metric_id = metric_id; }

   if (hradaptivity)
   {
      MFEM_VERIFY(strcmp(devopt,"cpu")==0, "HR-adaptivity is currently only"
                  " supported on cpus.");
   }
   Device device(devopt);
   device.Print();

   // Initialize and refine the starting mesh.
   Mesh *mesh = new Mesh(mesh_file, 1, 1, false);
   for (int lev = 0; lev < rs_levels; lev++) { mesh->UniformRefinement(); }
   const int dim = mesh->Dimension();

   if (hradaptivity) { mesh->EnsureNCMesh(); }

   auto s = mesh->GetNodalFESpace();
   const bool periodic = (s && s->IsDGSpace()) ? true : false;

   // Define a FE space on the mesh, based on the input order. This space will
   // also be used to represent the nodal positions of the mesh. We use a vector
   // FE space which is a tensor product of a scalar FE space. The number of
   // components in the vector finite element space matches the dimension.
   FiniteElementCollection *fec;
   if (mesh_poly_deg <= 0) { mesh_poly_deg = 2; }
   if (periodic)
   {
      fec = new L2_FECollection(mesh_poly_deg, dim, BasisType::GaussLobatto);
   }
   else { fec = new H1_FECollection(mesh_poly_deg, dim); }
   auto fespace = new FiniteElementSpace(mesh, fec, dim, mesh_node_order);

   // Make the starting mesh curved. This means we define the mesh elements
   // through a FE-based transformation of the reference element.
   mesh->SetNodalFESpace(fespace);

   // Get the mesh nodes (vertices and other DOFs in the FE space) as a FE grid
   // function in pfespace. Note that changing x automatically changes the
   // shapes of the mesh elements.
   GridFunction x(fespace);
   mesh->SetNodalGridFunction(&x);

   // We create an H1 space for the mesh displacement. The displacement is
   // always in a continuous space, even if the mesh is periodic.
   // The nonlinear problem will be solved for the continuous displacement.
   H1_FECollection fec_h1(mesh_poly_deg, dim);
   FiniteElementSpace fes_h1(mesh, &fec_h1, dim,  mesh_node_order);
   GridFunction dx(&fes_h1); dx = 0.0;

   // Define a vector representing the minimal local mesh size in the mesh
   // nodes. We index the nodes by the scalar version of the DOFs in pfespace.
   // In addition, compute average mesh size and total volume.
   Vector h0(fes_h1.GetNDofs());
   h0 = infinity();
   real_t mesh_volume = 0.0;
   Array<int> dofs;
   for (int i = 0; i < mesh->GetNE(); i++)
   {
      // Get the local scalar element degrees of freedom in dofs.
      fes_h1.GetElementDofs(i, dofs);
      // Adjust the value of h0 in dofs based on the local mesh size.
      const real_t hi = mesh->GetElementSize(i);
      for (int j = 0; j < dofs.Size(); j++)
      {
         h0(dofs[j]) = min(h0(dofs[j]), hi);
      }
      mesh_volume += mesh->GetElementVolume(i);
   }
   const real_t small_phys_size = pow(mesh_volume, 1.0 / dim) / 100.0;

   // Add a random perturbation to the nodes in the interior of the domain.
   // We define a random grid function of pfespace and make sure that it is
   // zero on the boundary and its values are locally of the order of h0.
   // The latter is based on the DofToVDof() method which maps the scalar to
   // the vector degrees of freedom in pfespace.
   if (jitter > 0)
   {
      GridFunction rdm(&fes_h1);
      rdm.Randomize();
      rdm -= 0.25; // Shift to random values in [-0.5,0.5].
      rdm *= jitter;
      rdm.HostReadWrite();
      // Scale the random values to be of order of the local mesh size.
      for (int i = 0; i < fes_h1.GetNDofs(); i++)
      {
         for (int d = 0; d < dim; d++)
         {
            rdm(fes_h1.DofToVDof(i,d)) *= h0(i);
         }
      }
      // Set the boundary values to zero. Note that periodic periodic boundaries
      // will be free to move.
      Array<int> vdofs;
      for (int i = 0; i < fes_h1.GetNBE(); i++)
      {
         fespace->GetBdrElementVDofs(i, vdofs);
         for (int j = 0; j < vdofs.Size(); j++) { rdm(vdofs[j]) = 0.0; }
      }

      if (periodic)
      {
         // For H1 the perturbation is controlled by the true nodes.
         rdm.SetFromTrueVector();
         GridFunction rdm_l2(fespace);
         rdm_l2.ProjectGridFunction(rdm);
         x -= rdm_l2;
      }
      else
      {
         x -= rdm;
         // For H1 the perturbation is controlled by the true nodes.
         x.SetFromTrueVector();
      }

      if (visualization)
      {
         socketstream vis1;
         common::VisualizeMesh(vis1, "localhost", 19916, *mesh, "Perturbed",
                               300, 600, 300, 300);
      }
   }

   // Save the starting (prior to the optimization) mesh to a file. This
   // output can be viewed later using GLVis: "glvis -m perturbed.mesh".
   {
      ofstream mesh_ofs("perturbed.mesh");
      mesh->Print(mesh_ofs);
   }

   // Store the starting (prior to the optimization) positions.
   GridFunction x0(x);

   // Form the integrator that uses the chosen metric and target.
   real_t min_detJ = -0.1;
   TMOP_QualityMetric *metric = NULL;
   switch (metric_id)
   {
      // T-metrics
      case 1: metric = new TMOP_Metric_001; break;
      case 2: metric = new TMOP_Metric_002; break;
      case 4: metric = new TMOP_Metric_004; break;
      case 7: metric = new TMOP_Metric_007; break;
      case 9: metric = new TMOP_Metric_009; break;
      case 14: metric = new TMOP_Metric_014; break;
      case 22: metric = new TMOP_Metric_022(min_detJ); break;
      case 50: metric = new TMOP_Metric_050; break;
      case 55: metric = new TMOP_Metric_055; break;
      case 56: metric = new TMOP_Metric_056; break;
      case 58: metric = new TMOP_Metric_058; break;
      case 66: metric = new TMOP_Metric_066(0.5); break;
      case 77: metric = new TMOP_Metric_077; break;
      case 80: metric = new TMOP_Metric_080(0.5); break;
      case 85: metric = new TMOP_Metric_085; break;
      case 90: metric = new TMOP_Metric_090; break;
      case 94: metric = new TMOP_Metric_094; break;
      case 98: metric = new TMOP_Metric_098; break;
      // case 211: metric = new TMOP_Metric_211; break;
      // case 252: metric = new TMOP_Metric_252(min_detJ); break;
      case 301: metric = new TMOP_Metric_301; break;
      case 302: metric = new TMOP_Metric_302; break;
      case 303: metric = new TMOP_Metric_303; break;
      case 304: metric = new TMOP_Metric_304; break;
      // case 311: metric = new TMOP_Metric_311; break;
      case 313: metric = new TMOP_Metric_313(min_detJ); break;
      case 315: metric = new TMOP_Metric_315; break;
      case 316: metric = new TMOP_Metric_316; break;
      case 321: metric = new TMOP_Metric_321; break;
      case 322: metric = new TMOP_Metric_322; break;
      case 323: metric = new TMOP_Metric_323; break;
      case 328: metric = new TMOP_Metric_328; break;
      case 332: metric = new TMOP_Metric_332(0.5); break;
      case 333: metric = new TMOP_Metric_333(0.5); break;
      case 334: metric = new TMOP_Metric_334(0.5); break;
      case 338: metric = new TMOP_Metric_338; break;
      case 347: metric = new TMOP_Metric_347(0.5); break;
      // case 352: metric = new TMOP_Metric_352(min_detJ); break;
      case 360: metric = new TMOP_Metric_360; break;
      // A-metrics
      case 11: metric = new TMOP_AMetric_011; break;
      case 36: metric = new TMOP_AMetric_036; break;
      case 49: metric = new TMOP_AMetric_049(0.9); break;
      case 51: metric = new TMOP_AMetric_051; break;
      case 107: metric = new TMOP_AMetric_107; break;
      case 126: metric = new TMOP_AMetric_126(0.9); break;
      default:
         cout << "Unknown metric_id: " << metric_id << endl;
         return 3;
   }
   TMOP_QualityMetric *h_metric = NULL;
   if (hradaptivity)
   {
      switch (h_metric_id)
      {
         case 1: h_metric = new TMOP_Metric_001; break;
         case 2: h_metric = new TMOP_Metric_002; break;
         case 7: h_metric = new TMOP_Metric_007; break;
         case 9: h_metric = new TMOP_Metric_009; break;
         case 55: h_metric = new TMOP_Metric_055; break;
         case 56: h_metric = new TMOP_Metric_056; break;
         case 58: h_metric = new TMOP_Metric_058; break;
         case 77: h_metric = new TMOP_Metric_077; break;
         case 315: h_metric = new TMOP_Metric_315; break;
         case 316: h_metric = new TMOP_Metric_316; break;
         case 321: h_metric = new TMOP_Metric_321; break;
         default: cout << "Metric_id not supported for h-adaptivity: " << h_metric_id <<
                          endl;
            return 3;
      }
   }

   TMOP_WorstCaseUntangleOptimizer_Metric::BarrierType btype;
   switch (barrier_type)
   {
      case 0: btype = TMOP_WorstCaseUntangleOptimizer_Metric::BarrierType::None;
         break;
      case 1: btype = TMOP_WorstCaseUntangleOptimizer_Metric::BarrierType::Shifted;
         break;
      case 2: btype = TMOP_WorstCaseUntangleOptimizer_Metric::BarrierType::Pseudo;
         break;
      default: cout << "barrier_type not supported: " << barrier_type << endl;
         return 3;
   }

   TMOP_WorstCaseUntangleOptimizer_Metric::WorstCaseType wctype;
   switch (worst_case_type)
   {
      case 0: wctype = TMOP_WorstCaseUntangleOptimizer_Metric::WorstCaseType::None;
         break;
      case 1: wctype = TMOP_WorstCaseUntangleOptimizer_Metric::WorstCaseType::Beta;
         break;
      case 2: wctype = TMOP_WorstCaseUntangleOptimizer_Metric::WorstCaseType::PMean;
         break;
      default: cout << "worst_case_type not supported: " << worst_case_type << endl;
         return 3;
   }

   TMOP_QualityMetric *untangler_metric = NULL;
   if (barrier_type > 0 || worst_case_type > 0)
   {
      if (barrier_type > 0)
      {
         MFEM_VERIFY(metric_id == 4 || metric_id == 14 || metric_id == 66,
                     "Metric not supported for shifted/pseudo barriers.");
      }
      untangler_metric = new TMOP_WorstCaseUntangleOptimizer_Metric(*metric,
                                                                    2,
                                                                    1.5,
                                                                    0.001, //0.01 for pseudo barrier
                                                                    0.001,
                                                                    btype,
                                                                    wctype);
   }

   if (metric_id < 300 || h_metric_id < 300)
   {
      MFEM_VERIFY(dim == 2, "Incompatible metric for 3D meshes");
   }
   if (metric_id >= 300 || h_metric_id >= 300)
   {
      MFEM_VERIFY(dim == 3, "Incompatible metric for 2D meshes");
   }

   TargetConstructor::TargetType target_t;
   TargetConstructor *target_c = NULL;
   HessianCoefficient *adapt_coeff = NULL;
   HRHessianCoefficient *hr_adapt_coeff = NULL;
   int ind_fec_order = (target_id >= 5 && target_id <= 8 && !fdscheme) ?
                       1 : mesh_poly_deg;
   H1_FECollection ind_fec(ind_fec_order, dim);
   FiniteElementSpace ind_fes(mesh, &ind_fec);
   FiniteElementSpace ind_fesv(mesh, &ind_fec, dim);
   GridFunction size(&ind_fes), aspr(&ind_fes), ori(&ind_fes);
   GridFunction aspr3d(&ind_fesv);

   const AssemblyLevel al =
      pa ? AssemblyLevel::PARTIAL : AssemblyLevel::LEGACY;

   switch (target_id)
   {
      case 1: target_t = TargetConstructor::IDEAL_SHAPE_UNIT_SIZE; break;
      case 2: target_t = TargetConstructor::IDEAL_SHAPE_EQUAL_SIZE; break;
      case 3: target_t = TargetConstructor::IDEAL_SHAPE_GIVEN_SIZE; break;
      case 4: // Analytic
      {
         target_t = TargetConstructor::GIVEN_FULL;
         AnalyticAdaptTC *tc = new AnalyticAdaptTC(target_t);
         adapt_coeff = new HessianCoefficient(dim, metric_id);
         tc->SetAnalyticTargetSpec(NULL, NULL, adapt_coeff);
         target_c = tc;
         break;
      }
      case 5: // Discrete size 2D or 3D
      {
         target_t = TargetConstructor::IDEAL_SHAPE_GIVEN_SIZE;
         DiscreteAdaptTC *tc = new DiscreteAdaptTC(target_t);
         if (adapt_eval == 0)
         {
            tc->SetAdaptivityEvaluator(new AdvectorCG(al));
         }
         else
         {
#ifdef MFEM_USE_GSLIB
            tc->SetAdaptivityEvaluator(new InterpolatorFP);
#else
            MFEM_ABORT("MFEM is not built with GSLIB.");
#endif
         }
         ConstructSizeGF(size);
         tc->SetSerialDiscreteTargetSize(size);
         tc->SetMinSizeForTargets(size.Min());
         target_c = tc;
         break;
      }
      case 6: // Discrete size + aspect ratio - 2D
      {
         GridFunction d_x(&ind_fes), d_y(&ind_fes), disc(&ind_fes);

         target_t = TargetConstructor::GIVEN_SHAPE_AND_SIZE;
         DiscreteAdaptTC *tc = new DiscreteAdaptTC(target_t);
         FunctionCoefficient mat_coeff(material_indicator_2d);
         disc.ProjectCoefficient(mat_coeff);
         if (adapt_eval == 0)
         {
            tc->SetAdaptivityEvaluator(new AdvectorCG(al));
         }
         else
         {
#ifdef MFEM_USE_GSLIB
            tc->SetAdaptivityEvaluator(new InterpolatorFP);
#else
            MFEM_ABORT("MFEM is not built with GSLIB.");
#endif
         }

         // Diffuse the interface
         DiffuseField(disc,2);

         // Get  partials with respect to x and y of the grid function
         disc.GetDerivative(1,0,d_x);
         disc.GetDerivative(1,1,d_y);

         // Compute the squared magnitude of the gradient
         for (int i = 0; i < size.Size(); i++)
         {
            size(i) = std::pow(d_x(i),2)+std::pow(d_y(i),2);
         }
         const real_t max = size.Max();

         for (int i = 0; i < d_x.Size(); i++)
         {
            d_x(i) = std::abs(d_x(i));
            d_y(i) = std::abs(d_y(i));
         }
         const real_t eps = 0.01;
         const real_t aspr_ratio = 20.0;
         const real_t size_ratio = 40.0;

         for (int i = 0; i < size.Size(); i++)
         {
            size(i) = (size(i)/max);
            aspr(i) = (d_x(i)+eps)/(d_y(i)+eps);
            aspr(i) = 0.1 + 0.9*(1-size(i))*(1-size(i));
            if (aspr(i) > aspr_ratio) {aspr(i) = aspr_ratio;}
            if (aspr(i) < 1.0/aspr_ratio) {aspr(i) = 1.0/aspr_ratio;}
         }
         Vector vals;
         const int NE = mesh->GetNE();
         real_t volume = 0.0, volume_ind = 0.0;

         for (int i = 0; i < NE; i++)
         {
            ElementTransformation *Tr = mesh->GetElementTransformation(i);
            const IntegrationRule &ir =
               IntRules.Get(mesh->GetElementBaseGeometry(i), Tr->OrderJ());
            size.GetValues(i, ir, vals);
            for (int j = 0; j < ir.GetNPoints(); j++)
            {
               const IntegrationPoint &ip = ir.IntPoint(j);
               Tr->SetIntPoint(&ip);
               volume     += ip.weight * Tr->Weight();
               volume_ind += vals(j) * ip.weight * Tr->Weight();
            }
         }

         const real_t avg_zone_size = volume / NE;

         const real_t small_avg_ratio = (volume_ind + (volume - volume_ind) /
                                         size_ratio) /
                                        volume;

         const real_t small_zone_size = small_avg_ratio * avg_zone_size;
         const real_t big_zone_size   = size_ratio * small_zone_size;

         for (int i = 0; i < size.Size(); i++)
         {
            const real_t val = size(i);
            const real_t a = (big_zone_size - small_zone_size) / small_zone_size;
            size(i) = big_zone_size / (1.0+a*val);
         }

         DiffuseField(size, 2);
         DiffuseField(aspr, 2);

         tc->SetSerialDiscreteTargetSize(size);
         tc->SetMinSizeForTargets(size.Min());
         tc->SetSerialDiscreteTargetAspectRatio(aspr);
         target_c = tc;
         break;
      }
      case 7: // Discrete aspect ratio 3D
      {
         target_t = TargetConstructor::GIVEN_SHAPE_AND_SIZE;
         DiscreteAdaptTC *tc = new DiscreteAdaptTC(target_t);
         if (adapt_eval == 0)
         {
            tc->SetAdaptivityEvaluator(new AdvectorCG(al));
         }
         else
         {
#ifdef MFEM_USE_GSLIB
            tc->SetAdaptivityEvaluator(new InterpolatorFP);
#else
            MFEM_ABORT("MFEM is not built with GSLIB.");
#endif
         }
         VectorFunctionCoefficient fd_aspr3d(dim, discrete_aspr_3d);
         aspr3d.ProjectCoefficient(fd_aspr3d);

         tc->SetSerialDiscreteTargetAspectRatio(aspr3d);
         target_c = tc;
         break;
      }
      case 8: // shape/size + orientation 2D
      {
         target_t = TargetConstructor::GIVEN_SHAPE_AND_SIZE;
         DiscreteAdaptTC *tc = new DiscreteAdaptTC(target_t);
         if (adapt_eval == 0)
         {
            tc->SetAdaptivityEvaluator(new AdvectorCG(al));
         }
         else
         {
#ifdef MFEM_USE_GSLIB
            tc->SetAdaptivityEvaluator(new InterpolatorFP);
#else
            MFEM_ABORT("MFEM is not built with GSLIB.");
#endif
         }

         ConstantCoefficient size_coeff(0.1*0.1);
         size.ProjectCoefficient(size_coeff);
         tc->SetSerialDiscreteTargetSize(size);
         tc->SetMinSizeForTargets(size.Min());

         FunctionCoefficient ori_coeff(discrete_ori_2d);
         ori.ProjectCoefficient(ori_coeff);
         tc->SetSerialDiscreteTargetOrientation(ori);
         target_c = tc;
         break;
      }
      // Targets used for hr-adaptivity tests.
      case 9:  // size target in an annular region.
      case 10: // size+aspect-ratio in an annular region.
      case 11: // size+aspect-ratio target for a rotate sine wave
      {
         target_t = TargetConstructor::GIVEN_FULL;
         AnalyticAdaptTC *tc = new AnalyticAdaptTC(target_t);
         hr_adapt_coeff = new HRHessianCoefficient(dim, target_id - 9);
         tc->SetAnalyticTargetSpec(NULL, NULL, hr_adapt_coeff);
         target_c = tc;
         break;
      }
      default: cout << "Unknown target_id: " << target_id << endl; return 3;
   }
   if (target_c == NULL)
   {
      target_c = new TargetConstructor(target_t);
   }
   target_c->SetNodes(x0);

   TMOP_QualityMetric *metric_to_use = barrier_type > 0 || worst_case_type > 0
                                       ? untangler_metric
                                       : metric;
   auto tmop_integ = new TMOP_Integrator(metric_to_use, target_c, h_metric);
   // Profile the precision only in the steps that are visualized.
   tmop_integ->EnablePrecisionProfiling(prec_prof);
   tmop_integ->IntegrateOverTarget(integ_over_targ);
   if (barrier_type > 0 || worst_case_type > 0)
   {
      tmop_integ->ComputeUntangleMetricQuantiles(x, *fespace);
   }

   // Finite differences for computations of derivatives.
   if (fdscheme)
   {
      MFEM_VERIFY(pa == false, "PA for finite differences is not implemented.");
      tmop_integ->EnableFiniteDifferences(x);
   }
   tmop_integ->SetExactActionFlag(exactaction);

   // Setup the quadrature rules for the TMOP integrator.
   IntegrationRules *irules = NULL;
   switch (quad_type)
   {
      case 1: irules = &IntRulesLo; break;
      case 2: irules = &IntRules; break;
      case 3: irules = &IntRulesCU; break;
      default: cout << "Unknown quad_type: " << quad_type << endl; return 3;
   }
   tmop_integ->SetIntegrationRules(*irules, quad_order);
   if (dim == 2)
   {
      cout << "Triangle quadrature points: "
           << irules->Get(Geometry::TRIANGLE, quad_order).GetNPoints()
           << "\nQuadrilateral quadrature points: "
           << irules->Get(Geometry::SQUARE, quad_order).GetNPoints() << endl;
   }
   if (dim == 3)
   {
      cout << "Tetrahedron quadrature points: "
           << irules->Get(Geometry::TETRAHEDRON, quad_order).GetNPoints()
           << "\nHexahedron quadrature points: "
           << irules->Get(Geometry::CUBE, quad_order).GetNPoints()
           << "\nPrism quadrature points: "
           << irules->Get(Geometry::PRISM, quad_order).GetNPoints() << endl;
   }

   // Automatically balanced gamma in composite metrics.
   auto metric_combo = dynamic_cast<TMOP_Combo_QualityMetric *>(metric);
   if (metric_combo && bal_expl_combo)
   {
      Vector bal_weights;
      auto ir = irules->Get(mesh->GetTypicalElementGeometry(), quad_order);
      metric_combo->ComputeBalancedWeights(x, *target_c, bal_weights, pa, &ir);
      metric_combo->SetWeights(bal_weights);
   }

   // Limit the node movement.
   // The limiting distances can be given by a general function of space.
   FiniteElementSpace dist_fespace(mesh, &fec_h1); // scalar space
   GridFunction dist(&dist_fespace);
   dist = 1.0;
   // The small_phys_size is relevant only with proper normalization.
   if (normalization) { dist = small_phys_size; }
   ConstantCoefficient lim_coeff(lim_const);
   if (lim_const != 0.0) { tmop_integ->EnableLimiting(x0, dist, lim_coeff); }

   // Adaptive limiting.
   GridFunction adapt_lim_gf0_1(&ind_fes);
   GridFunction adapt_lim_gf0_2(&ind_fes);
   ConstantCoefficient adapt_lim_coeff_1(adapt_lim_const);
   const real_t adapt_lim_const_2 = 0.5 * adapt_lim_const;
   ConstantCoefficient adapt_lim_coeff_2(adapt_lim_const_2);
   AdaptivityEvaluator *adapt_lim_eval = NULL;
   if (adapt_lim_const > 0.0)
   {
      FunctionCoefficient adapt_lim_gf0_coeff_1(adapt_lim_fun);
      FunctionCoefficient adapt_lim_gf0_coeff_2(adapt_lim_fun2);
      adapt_lim_gf0_1.ProjectCoefficient(adapt_lim_gf0_coeff_1);
      adapt_lim_gf0_2.ProjectCoefficient(adapt_lim_gf0_coeff_2);

      if (adapt_eval == 0) { adapt_lim_eval = new AdvectorCG(al); }
      else if (adapt_eval == 1)
      {
#ifdef MFEM_USE_GSLIB
         adapt_lim_eval = new InterpolatorFP;
#else
         MFEM_ABORT("MFEM is not built with GSLIB support!");
#endif
      }
      else { MFEM_ABORT("Bad interpolation option."); }

      Array<const GridFunction *> z0(2);
      Array<Coefficient *> coeff(2);
      Array<real_t> delta_max(2);
      z0[0] = &adapt_lim_gf0_1;
      z0[1] = &adapt_lim_gf0_2;
      coeff[0] = &adapt_lim_coeff_1;
      coeff[1] = &adapt_lim_coeff_2;
      delta_max[0] = 1.0;
      delta_max[1] = 0.5;
      tmop_integ->EnableAdaptiveLimiting(z0, coeff, *adapt_lim_eval, delta_max);
      if (visualization)
      {
         socketstream vis1, vis2;
         common::VisualizeField(vis1, "localhost", 19916, adapt_lim_gf0_1,
                                "Zeta0(1) - initial mesh", 300, 600, 300, 300);
         common::VisualizeField(vis2, "localhost", 19916, adapt_lim_gf0_2,
                                "Zeta0(2) - initial mesh", 300, 900, 300, 300);
      }
   }

   //
   // Setup the NonlinearForm which defines the integral of interest, its
   // first and second derivatives.
   //
   // Note that the TMOP optimization always operates on H1 spaces. For periodic
   // meshes, TMOP solves for a continuous periodic displacement.
   NonlinearForm a(&fes_h1);
   if (pa) { a.SetAssemblyLevel(AssemblyLevel::PARTIAL); }
   // We can use a combination of metrics, i.e., optimize the sum of two
   // integrals, where both are scaled by used-defined space-dependent weights.
   // Note that there are no command-line options for the weights and the type
   // of the second metric; one should update those in the code.
   ConstantCoefficient *metric_coeff1 = NULL;
   TMOP_QualityMetric *metric2 = NULL;
   TargetConstructor *target_c2 = NULL;
   FunctionCoefficient metric_coeff2(weight_fun);
   TMOPComboIntegrator *combo = nullptr;
   if (combomet > 0)
   {
      // First metric.
      metric_coeff1 = new ConstantCoefficient(1.0);
      tmop_integ->SetCoefficient(*metric_coeff1);

      // Second metric.
      if (dim == 2) { metric2 = new TMOP_Metric_077; }
      else          { metric2 = new TMOP_Metric_315; }
      TMOP_Integrator *tmop_integ2 = NULL;
      if (combomet == 1)
      {
         target_c2 = new TargetConstructor(
            TargetConstructor::IDEAL_SHAPE_EQUAL_SIZE);
         target_c2->SetVolumeScale(0.01);
         target_c2->SetNodes(x0);
         tmop_integ2 = new TMOP_Integrator(metric2, target_c2, h_metric);
         tmop_integ2->SetCoefficient(metric_coeff2);
      }
      else { tmop_integ2 = new TMOP_Integrator(metric2, target_c, h_metric); }
      tmop_integ2->IntegrateOverTarget(integ_over_targ);
      tmop_integ2->SetIntegrationRules(*irules, quad_order);
      if (fdscheme) { tmop_integ2->EnableFiniteDifferences(x); }
      tmop_integ2->SetExactActionFlag(exactaction);

      combo = new TMOPComboIntegrator;
      combo->AddTMOPIntegrator(tmop_integ);
      combo->AddTMOPIntegrator(tmop_integ2);
      if (lim_const != 0.0) { combo->EnableLimiting(x0, dist, lim_coeff); }

      a.AddDomainIntegrator(combo);
   }
   else { a.AddDomainIntegrator(tmop_integ); }
   // The PA setup must be performed after all integrators have been added.
   if (pa) { a.Setup(); }

   // Has to be after the enabling of the limiting / alignment, as it computes
   // normalization factors for these terms as well.
   if (normalization)
   {
      tmop_integ->EnableNormalization(x0);
      if (combomet) { combo->EnableNormalization(x0); }
   }

   // Compute the minimum det(J) of the starting mesh.
   min_detJ = infinity();
   const int NE = mesh->GetNE();
   for (int i = 0; i < NE; i++)
   {
      const IntegrationRule &ir =
         irules->Get(fespace->GetFE(i)->GetGeomType(), quad_order);
      ElementTransformation *transf = mesh->GetElementTransformation(i);
      for (int j = 0; j < ir.GetNPoints(); j++)
      {
         transf->SetIntPoint(&ir.IntPoint(j));
         min_detJ = min(min_detJ, transf->Jacobian().Det());
      }
   }
   cout << "Minimum det(J) of the original mesh is " << min_detJ << endl;

   if (min_detJ < 0.0 && barrier_type == 0
       && metric_id != 22 && metric_id != 211 && metric_id != 252
       && metric_id != 311 && metric_id != 313 && metric_id != 352)
   {
      MFEM_ABORT("The input mesh is inverted! Try an untangling metric.");
   }
   if (min_detJ < 0.0)
   {
      MFEM_VERIFY(target_t == TargetConstructor::IDEAL_SHAPE_UNIT_SIZE,
                  "Untangling is supported only for ideal targets.");

      const DenseMatrix &Wideal =
         Geometries.GetGeomToPerfGeomJac(mesh->GetTypicalElementGeometry());
      min_detJ /= Wideal.Det();

      // Slightly below minJ0 to avoid div by 0.
      min_detJ -= 0.01 * h0.Min();
   }

   // For HR tests, the energy is normalized by the number of elements.
   if (periodic) { tmop_integ->SetInitialMeshPos(&x0); }
   const real_t init_energy = a.GetGridFunctionEnergy(periodic ? dx : x) /
                              (hradaptivity ? mesh->GetNE() : 1);
   real_t init_metric_energy = init_energy;
   if (lim_const > 0.0 || adapt_lim_const > 0.0)
   {
      lim_coeff.constant = 0.0;
      adapt_lim_coeff_1.constant = 0.0;
      adapt_lim_coeff_2.constant = 0.0;
      init_metric_energy = a.GetGridFunctionEnergy(periodic ? dx : x) /
                           (hradaptivity ? mesh->GetNE() : 1);
      lim_coeff.constant = lim_const;
      adapt_lim_coeff_1.constant = adapt_lim_const;
      adapt_lim_coeff_2.constant = adapt_lim_const_2;
   }

   // Visualize the starting mesh and metric values.
   // Note that for combinations of metrics, this only shows the first metric.
   if (visualization)
   {
      char title[] = "Initial metric values";
      vis_tmop_metric_s(mesh_poly_deg, *metric, *target_c, *mesh, title, 0);
   }

   // Fix all boundary nodes, or fix only a given component depending on the
   // boundary attributes of the given mesh.
   // Attributes 1/2/3 correspond to fixed x/y/z components of the node.
   // Attribute 4 corresponds to an entirely fixed node.
   // All other attributes represent unconstrained boundary nodes.
   if (move_bnd == false)
   {
      Array<int> ess_bdr(mesh->bdr_attributes.Max());
      ess_bdr = 1;
      a.SetEssentialBC(ess_bdr);
   }
   else
   {
      int n = 0;
      for (int i = 0; i < mesh->GetNBE(); i++)
      {
         const int nd = fes_h1.GetBE(i)->GetDof();
         const int attr = mesh->GetBdrElement(i)->GetAttribute();
         MFEM_VERIFY(!(dim == 2 && attr == 3),
                     "Boundary attribute 3 must be used only for 3D meshes. "
                     "Adjust the attributes (1/2/3/4 for fixed x/y/z/all "
                     "components, rest for free nodes), or use -fix-bnd.");
         if (attr == 1 || attr == 2 || attr == 3) { n += nd; }
         if (attr == 4) { n += nd * dim; }
      }
      Array<int> vdofs, ess_vdofs(n);
      n = 0;
      for (int i = 0; i < mesh->GetNBE(); i++)
      {
         const int nd = fes_h1.GetBE(i)->GetDof();
         const int attr = mesh->GetBdrElement(i)->GetAttribute();
         fes_h1.GetBdrElementVDofs(i, vdofs);
         if (attr == 1) // Fix x components.
         {
            for (int j = 0; j < nd; j++)
            { ess_vdofs[n++] = vdofs[j]; }
         }
         else if (attr == 2) // Fix y components.
         {
            for (int j = 0; j < nd; j++)
            { ess_vdofs[n++] = vdofs[j+nd]; }
         }
         else if (attr == 3) // Fix z components.
         {
            for (int j = 0; j < nd; j++)
            { ess_vdofs[n++] = vdofs[j+2*nd]; }
         }
         else if (attr == 4) // Fix all components.
         {
            for (int j = 0; j < vdofs.Size(); j++)
            { ess_vdofs[n++] = vdofs[j]; }
         }
      }
      a.SetEssentialVDofs(ess_vdofs);
   }

   // As we use the inexact Newton method to solve the resulting nonlinear
   // system, here we setup the linear solver for the system's Jacobian.
   Solver *S = NULL, *S_prec = NULL;
   DotProfiler *S_dot = NULL;
#ifdef MFEM_USE_SINGLE
   const real_t linsol_rtol = 1e-5;
#else
   const real_t linsol_rtol = 1e-12;
#endif
   // Level of output.
   IterativeSolver::PrintLevel linsolver_print;
   if (verbosity_level == 2)
   { linsolver_print.Errors().Warnings().FirstAndLast(); }
   if (verbosity_level > 2)
   { linsolver_print.Errors().Warnings().Iterations(); }
   if (lin_solver == 0)
   {
      S = new DSmoother(1, 1.0, max_lin_iter);
   }
   else if (lin_solver == 1)
   {
      CGSolver *cg = new CGSolver;
      cg->SetMaxIter(max_lin_iter);
      cg->SetRelTol(linsol_rtol);
      cg->SetAbsTol(0.0);
      cg->SetPrintLevel(linsolver_print);
      S = cg;
   }
   else
   {
      MINRESSolver *minres = new MINRESSolver;
      minres->SetMaxIter(max_lin_iter);
      minres->SetRelTol(linsol_rtol);
      minres->SetAbsTol(0.0);
      minres->SetPrintLevel(linsolver_print);
      if (lin_solver == 3 || lin_solver == 4)
      {
         if (pa)
         {
            MFEM_VERIFY(lin_solver != 4, "PA l1-Jacobi is not implemented");
            auto js = new ProfiledJacobi;
            js->SetPositiveDiagonal(true);
            S_prec = js;
         }
         else
         {
            auto ds = new DSmoother((lin_solver == 3) ? 0 : 1, 1.0, 1);
            ds->SetPositiveDiagonal(true);
            S_prec = ds;
         }
         minres->SetPreconditioner(*S_prec);
      }
      /*S_dot = new DotProfiler(*x.FESpace(), pa ? tmop_integ : nullptr,
                              dynamic_cast<ProfiledJacobi *>(S_prec));
      minres->SetInnerProduct(S_dot);*/
      S = minres;
   }

   //
   // Perform the nonlinear optimization.
   //
   const IntegrationRule &ir =
      irules->Get(mesh->GetTypicalElementGeometry(), quad_order);
   TMOPNewtonSolverInl solver(ir, solver_type);
   // Provide all integration rules in case of a mixed mesh.
   solver.SetIntegrationRules(*irules, quad_order);
   // Specify linear solver when we use a Newton-based solver.
   if (solver_type == 0) { solver.SetPreconditioner(*S); }
   // For untangling, the solver will update the min det(T) values.
   solver.SetMinDetPtr(&min_detJ);
   solver.SetMaxIter(solver_iter);
   solver.SetRelTol(solver_rtol);
   solver.SetAbsTol(0.0);
   if (solver_art_type > 0)
   {
      solver.SetAdaptiveLinRtol(solver_art_type, 0.5, 0.9);
   }
   if (detj_bound)
   {
      const int bound_refs = 4; // number of refinements to compute bounds
      const int bound_recs = 4; // number of recursions for the bound search
      solver.EnsurePositiveDeterminantBound(*mesh, bound_refs, bound_recs);
   }
   // Level of output.
   IterativeSolver::PrintLevel newton_print;
   if (verbosity_level > 0) { newton_print.Errors().Warnings().Iterations(); }
   else                     { newton_print.Errors().Warnings(); }
   solver.SetPrintLevel(newton_print);
   // Reporting and visualization of the precision sensitivities collected in
   // one Newton iteration. The GLVis windows are updated in each iteration.
   L2_FECollection L0FEC(0, dim);
   FiniteElementSpace L0FESpace(mesh, &L0FEC);
   socketstream vis_sens[8];
   NormProfiler solver_norm(*fespace, a.GetEssentialTrueDofs());
   auto ReportSensitivities = [&](int it)
   {
      cout << "Precision sensitivities in Newton iteration " << it << ":\n";
      tmop_integ->ReportPrecisionProfiling();
      if (S_dot) { S_dot->Report(); }
      solver_norm.Report();
      if (!visualization) { return; }

      //MFEM_VERIFY(S_dot, "Dot profiling requires MINRES (-ls 2/3).");
      const Vector *sens[] =
      {
         &tmop_integ->GetPrecisionSensitivity_Mult(),
         //&tmop_integ->GetPrecisionSensitivity_GradMult(),
         //&tmop_integ->GetPrecisionSensitivity_GradAssemble(),
         //&S_dot->GetSensitivity(),
         //&S_dot->GetSensitivityAlpha(),
         //&S_dot->GetSensitivityBeta(),
         &solver_norm.GetSensitivity(),
         &solver_norm.GetFloatElements(),
         nullptr
      };
      const char *titles[] =
      {
         "Mult Precision Sensitivity",
         //"GradMult Precision Sensitivity",
         //"GradAssemble Precision Sensitivity",
         //"Dot Nominal Sensitivity",
         //"Dot alpha Precision Sensitivity",
         //"Dot beta Precision Sensitivity",
         "Newton norm Precision Sensitivity",
         "Newton float elements"
      };
      const int Ww = 300, Wh = 300; // window size
      int Wx = 0, Wy = 2*Wh; // window position
      for (int i = 0; sens[i] != nullptr; i++)
      {
         // Piecewise-constant field of the element precision sensitivities.
         GridFunction gf(&L0FESpace, const_cast<real_t*>(sens[i]->HostRead()));
         common::VisualizeField(vis_sens[i], "localhost", 19916, gf, titles[i],
                                Wx, Wy, Ww, Wh, "jRmclLA");
         Wx += Ww;
         // Wrap after 6 windows per row
         if ((i+1) % 6 == 0) { Wx = 0; Wy += Wh; }
      }
   };

   // Newton solve for the displacement dx, x = x_0 + dx (inlined bodies of
   // TMOPHRSolver::Mult(), TMOPNewtonSolver::Mult() and NewtonSolver::Mult()
   // for the supported setup below).
   MFEM_VERIFY(!hradaptivity, "hr-adaptivity is not supported.");
   MFEM_VERIFY(solver_type == 0, "Only the Newton solver is supported.");
   MFEM_VERIFY(combomet == 0, "Combo integrators are not supported.");
   MFEM_VERIFY(!periodic, "Periodic meshes are not supported.");
   MFEM_VERIFY(!fespace->GetProlongationMatrix(),
               "Non-conforming meshes are not supported.");
   {
      solver.SetOperator(a);
      const Vector b; // zero right-hand side

      // Initial mesh positions.
      solver.x_0.SetSpace(fespace);
      solver.x_0 = x;
      tmop_integ->SetInitialMeshPos(&solver.x_0);

      // Newton iteration for the displacement, starting from zero:
      // dx_{i+1} = dx_i - s_i [DF(dx_i)]^{-1} F(dx_i).
      Vector dx(solver.Height()); dx = 0.0;
      Vector &r = solver.r, &c = solver.c;
      const bool print_it = solver.print_options.iterations;

      solver.ProcessNewState(dx);
      solver.oper->Mult(dx, r);
      real_t norm = solver.Norm(r);
      const real_t norm0 = norm;
      if (prec_prof)
      {
         solver_norm.Profile(*tmop_integ, r, norm0);
         cout << "Precision sensitivities of the initial residual:\n";
         solver_norm.Report();
      }
      const real_t norm_goal = std::max(solver.rel_tol*norm, solver.abs_tol);
      auto SwitchPrecision = [&]()
      {
         if (prec_switch <= 0.) { return; }
         const real_t tol = prec_switch * std::max(norm, norm_goal);
         const real_t frac = solver_norm.Switch(*tmop_integ, r, tol, prec_switch_sel);
         const real_t norm_d = norm;
         norm = solver.Norm(r);
         cout << "Precision switching: float elements " << 100. * frac
              << " %, |r| " << norm_d << " (double) --> " << norm
              << " (mixed)\n";
      };
      SwitchPrecision();
      solver.prec->iterative_mode = false;

      bool converged = false;
      int it;
      for (it = 0; true; it++)
      {
         MFEM_VERIFY(IsFinite(norm), "norm = " << norm);
         if (print_it)
         {
            mfem::out << "Newton iteration " << setw(2) << it
                      << " : ||r|| = " << norm;
            if (it > 0) { mfem::out << ", ||r||/||r_0|| = " << norm/norm0; }
            mfem::out << '\n';
         }

         if (norm <= norm_goal) { converged = true; break; }
         if (it >= solver.max_iter) { break; }

         // Collect the sensitivities over this iteration only.
         if (prec_prof)
         {
            tmop_integ->EnablePrecisionProfiling(true);
            if (S_dot) { S_dot->Reset(); }
            solver_norm.Reset();
         }

         solver.prec->SetOperator(solver.oper->GetGradient(dx));
         if (solver.lin_rtol_type)
         {
            solver.AdaptiveLinRtolPreSolve(dx, it, norm);
         }
         solver.prec->Mult(r, c); // c = [DF(dx_i)]^{-1} F(dx_i)
         if (solver.lin_rtol_type)
         {
            solver.AdaptiveLinRtolPostSolve(c, r, it, norm);
         }

         // Line search.
         const real_t c_scale = solver.ComputeScalingFactor(dx, b);
         if (c_scale == 0.0) { break; }
         add(dx, -c_scale, c, dx);

         solver.ProcessNewState(dx);
         solver.oper->Mult(dx, r);
         norm = solver.Norm(r);

         if (prec_prof) { solver_norm.Profile(*tmop_integ, r, norm0); }
         SwitchPrecision();
         if (prec_prof) { ReportSensitivities(it); }
      }

      if (!converged && solver.print_options.warnings)
      {
         mfem::out << "Newton: Number of iterations: " << it << '\n'
                   << "   ||r|| = " << norm
                   << ",  ||r||/||r_0|| = " << norm/norm0 << '\n'
                   << "Newton: No convergence!\n";
      }

      solver_norm.ReportTotals();

      // Final mesh positions.
      x += dx;
      tmop_integ->SetInitialMeshPos(nullptr);
   }

   // Save the optimized mesh to a file. This output can be viewed later
   // using GLVis: "glvis -m optimized.mesh".
   {
      ofstream mesh_ofs("optimized.mesh");
      mesh_ofs.precision(14);
      mesh->Print(mesh_ofs);
   }

   // Report the final energy of the functional.
   if (periodic)
   {
      GridFunction dx_L2(x); dx_L2 -= x0;
      // Assumes Gauss-Lobatto and continuity in x and x_0 across faces.
      dx.ProjectGridFunction(dx_L2);
   }
   if (periodic) { tmop_integ->SetInitialMeshPos(&x0); }
   const real_t fin_energy = a.GetGridFunctionEnergy(periodic ? dx : x) /
                             (hradaptivity ? mesh->GetNE() : 1);
   real_t fin_metric_energy = fin_energy;
   if (lim_const > 0.0 || adapt_lim_const > 0.0)
   {
      lim_coeff.constant = 0.0;
      adapt_lim_coeff_1.constant = 0.0;
      adapt_lim_coeff_2.constant = 0.0;
      fin_metric_energy = a.GetGridFunctionEnergy(periodic ? dx : x) /
                          (hradaptivity ? mesh->GetNE() : 1);
      lim_coeff.constant = lim_const;
      adapt_lim_coeff_1.constant = adapt_lim_const;
      adapt_lim_coeff_2.constant = adapt_lim_const_2;
   }
   std::cout << std::scientific << std::setprecision(4);
   cout << "Initial strain energy: " << init_energy
        << " = metrics: " << init_metric_energy
        << " + extra terms: " << init_energy - init_metric_energy << endl;
   cout << "  Final strain energy: " << fin_energy
        << " = metrics: " << fin_metric_energy
        << " + extra terms: " << fin_energy - fin_metric_energy << endl;
   cout << "The strain energy decreased by: "
        << (init_energy - fin_energy) * 100.0 / init_energy << " %." << endl;

   // Visualize the final mesh and metric values.
   if (visualization)
   {
      char title[] = "Final metric values";
      vis_tmop_metric_s(mesh_poly_deg, *metric, *target_c, *mesh, title, 600);
   }

   if (adapt_lim_const > 0.0 && visualization)
   {
      socketstream vis1, vis2;
      common::VisualizeField(vis1, "localhost", 19916, adapt_lim_gf0_1,
                             "Zeta0(1) - final mesh", 600, 600, 300, 300);
      common::VisualizeField(vis2, "localhost", 19916, adapt_lim_gf0_2,
                             "Zeta0(2) - final mesh", 600, 900, 300, 300);
   }

   // Visualize the mesh displacement.
   if (visualization)
   {
      osockstream sock(19916, "localhost");
      sock << "solution\n";
      mesh->Print(sock);
      x0 -= x;
      x0.Save(sock);
      sock.send();
      sock << "window_title 'Displacements'\n"
           << "window_geometry "
           << 1200 << " " << 0 << " " << 600 << " " << 600 << "\n"
           << "keys jRmclA" << endl;
   }

   delete S;
   delete S_prec;
   delete S_dot;
   delete target_c2;
   delete metric2;
   delete metric_coeff1;
   delete adapt_lim_eval;
   delete target_c;
   delete hr_adapt_coeff;
   delete adapt_coeff;
   delete h_metric;
   delete metric;
   delete untangler_metric;
   delete fespace;
   delete fec;
   delete mesh;

   return 0;
}
