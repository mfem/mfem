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

#include "multigrid.hpp"

#include <algorithm>
#include <functional>

namespace mfem
{

namespace
{

/// Y = S X, or Y = S^T X, from a zero initial guess. Y is zeroed first,
/// since a smoother may read it even with iterative_mode off, e.g. a
/// wrapper of an iterative solver.
void Smooth(const Solver &S, const Array<Vector *> &X, Array<Vector *> &Y,
            bool transpose)
{
   for (Vector *y : Y) { *y = 0.0; }
   if (transpose) { S.ArrayMultTranspose(X, Y); }
   else { S.ArrayMult(X, Y); }
}

/// Whether the cycle at @a level starts with a smoothing step from a zero
/// initial guess, which zeroes Y itself.
bool CycleWritesY(int level, MultigridBase::CycleType type, int preSteps)
{
   return level == 0 ||
          (type == MultigridBase::CycleType::VCYCLE && preSteps > 0);
}

/// Residual R = X - A Y, computed as R = A Y, then R = X - R: unlike
/// ArrayAddMult, this needs neither a copy of X nor a temporary vector.
void Residual(const Operator &A, const Array<Vector *> &X,
              const Array<Vector *> &Y, Array<Vector *> &R)
{
   A.ArrayMult(Y, R);
   for (int j = 0; j < R.Size(); ++j) { subtract(*X[j], *R[j], *R[j]); }
}

/// Whether the data of @a a and @a b may overlap. Their ranges are compared
/// in a memory space where both are valid, without transfers or changes of
/// the validity flags; without such a space, they may overlap.
bool MayOverlap(const Vector &a, const Vector &b)
{
   const int na = a.Size(), nb = b.Size();
   if (na == 0 || nb == 0) { return false; }
   const Memory<real_t> &ma = a.GetMemory(), &mb = b.GetMemory();
   const real_t *pa, *pb;
   if (ma.HostIsValid() && mb.HostIsValid())
   {
      pa = static_cast<const real_t *>(ma);
      pb = static_cast<const real_t *>(mb);
   }
   else if (ma.DeviceIsValid() && mb.DeviceIsValid())
   {
      const MemoryClass mc = Device::GetDeviceMemoryClass();
      pa = ma.Read(mc, na);
      pb = mb.Read(mc, nb);
   }
   else { return true; }
   const std::less<const real_t *> before;
   return before(pa, pb + nb) && before(pb, pa + na);
}

/// Whether an output in @a Y may overlap an input in @a X or another output.
bool MayOverlap(const Array<const Vector *> &X, const Array<Vector *> &Y)
{
   for (int j = 0; j < Y.Size(); ++j)
   {
      for (const Vector *x : X)
      {
         if (MayOverlap(*x, *Y[j])) { return true; }
      }
      for (int k = 0; k < j; ++k)
      {
         if (MayOverlap(*Y[k], *Y[j])) { return true; }
      }
   }
   return false;
}

/// Saves the pointers of row @a i of @a V and restores them on destruction.
class RowGuard
{
   Array2D<Vector *> &V;
   const int i;
   Array<Vector *> saved;

public:
   RowGuard(Array2D<Vector *> &V_, int i_, int n) : V(V_), i(i_), saved(n)
   {
      std::copy_n(V[i], n, saved.begin());
   }
   ~RowGuard() { std::copy(saved.begin(), saved.end(), V[i]); }
};

} // namespace

MultigridBase::MultigridBase()
   : cycleType(CycleType::VCYCLE), preSmoothingSteps(1), postSmoothingSteps(1),
     nrhs(0)
{}

MultigridBase::MultigridBase(const Array<Operator*>& operators_,
                             const Array<Solver*>& smoothers_,
                             const Array<bool>& ownedOperators_,
                             const Array<bool>& ownedSmoothers_)
   : Solver(operators_.Last()->Height(), operators_.Last()->Width()),
     cycleType(CycleType::VCYCLE), preSmoothingSteps(1), postSmoothingSteps(1),
     nrhs(0)
{
   operators_.Copy(operators);
   smoothers_.Copy(smoothers);
   ownedOperators_.Copy(ownedOperators);
   ownedSmoothers_.Copy(ownedSmoothers);
}

MultigridBase::~MultigridBase()
{
   for (int i = 0; i < operators.Size(); ++i)
   {
      if (ownedOperators[i])
      {
         delete operators[i];
      }
      if (ownedSmoothers[i])
      {
         delete smoothers[i];
      }
   }
   EraseVectors();
}

void MultigridBase::InitVectors() const
{
   if (X.NumRows() > 0 && X.NumCols() > 0) { EraseVectors(); }
   const int M = NumLevels();
   X.SetSize(M, nrhs);
   Y.SetSize(M, nrhs);
   R.SetSize(M, nrhs);
   Z.SetSize(M, nrhs);
   int nmax = 0;
   for (int i = 0; i < M; ++i)
   {
      nmax = std::max(nmax, operators[i]->Height());
   }
   R_data.SetSize(nrhs);
   Z_data.SetSize(nrhs);
   for (int j = 0; j < nrhs; ++j)
   {
      R_data[j] = new Vector(nmax);
      Z_data[j] = new Vector(nmax);
   }
   for (int i = 0; i < X.NumRows(); ++i)
   {
      const int n = operators[i]->Height();
      for (int j = 0; j < X.NumCols(); ++j)
      {
         X(i, j) = new Vector(n);
         Y(i, j) = new Vector(n);
         // R and Z of a level are only used while that level is smoothed
         // or transferred, never across the recursion, so all the levels
         // can share the storage of R_data and Z_data.
         R(i, j) = new Vector(*R_data[j], 0, n);
         Z(i, j) = new Vector(*Z_data[j], 0, n);
      }
   }
}

void MultigridBase::EraseVectors() const
{
   for (int i = 0; i < X.NumRows(); ++i)
   {
      for (int j = 0; j < X.NumCols(); ++j)
      {
         delete X(i, j);
         delete Y(i, j);
         delete R(i, j);
         delete Z(i, j);
      }
   }
   for (Vector *v : R_data) { delete v; }
   for (Vector *v : Z_data) { delete v; }
   R_data.SetSize(0);
   Z_data.SetSize(0);
}

void MultigridBase::AddLevel(Operator* op, Solver* smoother,
                             bool ownOperator, bool ownSmoother)
{
   height = op->Height();
   width = op->Width();
   operators.Append(op);
   smoothers.Append(smoother);
   ownedOperators.Append(ownOperator);
   ownedSmoothers.Append(ownSmoother);
}

void MultigridBase::SetCycleType(CycleType cycleType_, int preSmoothingSteps_,
                                 int postSmoothingSteps_)
{
   cycleType = cycleType_;
   preSmoothingSteps = preSmoothingSteps_;
   postSmoothingSteps = postSmoothingSteps_;
}

void MultigridBase::Mult(const Vector& x, Vector& y) const
{
   Array<const Vector*> X_(1);
   Array<Vector*> Y_(1);
   X_[0] = &x;
   Y_[0] = &y;
   ArrayMult(X_, Y_);
}

void MultigridBase::ArrayMult(const Array<const Vector*>& X_,
                              Array<Vector*>& Y_) const
{
   MFEM_ASSERT(operators.Size() > 0,
               "Multigrid solver does not have operators set!");
   MFEM_ASSERT(X_.Size() == Y_.Size(),
               "Number of columns mismatch in MultigridBase::Mult!");
   if (iterative_mode)
   {
      MFEM_WARNING("Multigrid solver does not use iterative_mode and ignores "
                   "the initial guess!");
   }

   // Add capacity as necessary
   nrhs = X_.Size();
   if (X.NumCols() < nrhs || X.NumRows() != NumLevels()) { InitVectors(); }

   // Perform a single cycle. Unless an output may overlap an input or another
   // output, the finest level works on the caller's vectors directly, without
   // copies: X_ is only read. The guards restore the finest level vectors on
   // return or throw.
   for (int j = 0; j < nrhs; ++j)
   {
      MFEM_ASSERT(X_[j] && Y_[j], "Missing Vector in MultigridBase::Mult!");
      Y_[j]->SetSize(Height());
   }
   const int M = NumLevels();
   const RowGuard x_guard(X, M - 1, nrhs), y_guard(Y, M - 1, nrhs);
   const bool borrow = !MayOverlap(X_, Y_);
   const bool writes_y = CycleWritesY(M - 1, cycleType, preSmoothingSteps);
   for (int j = 0; j < nrhs; ++j)
   {
      if (borrow)
      {
         X(M - 1, j) = const_cast<Vector *>(X_[j]);
         Y(M - 1, j) = Y_[j];
      }
      else { *X(M - 1, j) = *X_[j]; }
      if (!writes_y) { *Y(M - 1, j) = 0.0; }
   }
   Cycle(M - 1);
   if (borrow) { return; }
   for (int j = 0; j < nrhs; ++j) { *Y_[j] = *Y(M - 1, j); }
}

void MultigridBase::SmoothingStep(int level, bool zero, bool transpose) const
{
   // y = S x, or y = y + S (x - A y) or y = y + S^T (x - A y)
   const Solver &S = *GetSmootherAtLevel(level);
   Array<Vector *> X_(X[level], nrhs), Y_(Y[level], nrhs);
   if (zero) { Smooth(S, X_, Y_, transpose); return; }

   Array<Vector *> R_(R[level], nrhs), Z_(Z[level], nrhs);
   Residual(*GetOperatorAtLevel(level), X_, Y_, R_);
   Smooth(S, R_, Z_, transpose);
   for (int j = 0; j < nrhs; ++j) { *Y_[j] += *Z_[j]; }
}

void MultigridBase::Cycle(int level) const
{
   // Coarse solve
   if (level == 0)
   {
      SmoothingStep(0, true, false);
      return;
   }

   // Pre-smooth
   for (int i = 0; i < preSmoothingSteps; ++i)
   {
      SmoothingStep(level, (cycleType == CycleType::VCYCLE && i == 0), false);
   }

   // Compute residual and restrict
   {
      Array<Vector *> X_(X[level], nrhs), Y_(Y[level], nrhs),
            R_(R[level], nrhs), Xc(X[level - 1], nrhs);
      Residual(*GetOperatorAtLevel(level), X_, Y_, R_);
      GetProlongationAtLevel(level - 1)->ArrayMultTranspose(R_, Xc);
      if (!CycleWritesY(level - 1, cycleType, preSmoothingSteps))
      {
         for (int j = 0; j < nrhs; ++j) { *Y(level - 1, j) = 0.0; }
      }
   }

   // Corrections
   Cycle(level - 1);
   if (cycleType == CycleType::WCYCLE)
   {
      Cycle(level - 1);
   }

   // Prolongate and add
   {
      Array<Vector *> Y_(Y[level - 1], nrhs), Z_(Z[level], nrhs);
      GetProlongationAtLevel(level - 1)->ArrayMult(Y_, Z_);
      for (int j = 0; j < nrhs; ++j)
      {
         *Y(level, j) += *Z_[j];
      }
   }

   // Post-smooth
   for (int i = 0; i < postSmoothingSteps; ++i)
   {
      SmoothingStep(level, false, true);
   }
}

Multigrid::Multigrid(const Array<Operator*>& operators_,
                     const Array<Solver*>& smoothers_,
                     const Array<Operator*>& prolongations_,
                     const Array<bool>& ownedOperators_,
                     const Array<bool>& ownedSmoothers_,
                     const Array<bool>& ownedProlongations_)
   : MultigridBase(operators_, smoothers_, ownedOperators_, ownedSmoothers_)
{
   prolongations_.Copy(prolongations);
   ownedProlongations_.Copy(ownedProlongations);
}

Multigrid::~Multigrid()
{
   for (int i = 0; i < prolongations.Size(); ++i)
   {
      if (ownedProlongations[i])
      {
         delete prolongations[i];
      }
   }
}

GeometricMultigrid::GeometricMultigrid(
   const FiniteElementSpaceHierarchy& fespaces_)
   : fespaces(fespaces_)
{
   const int nlevels = fespaces.GetNumLevels();
   ownedProlongations.SetSize(nlevels - 1);
   ownedProlongations = false;

   prolongations.SetSize(nlevels - 1);
   for (int level = 0; level < nlevels - 1; ++level)
   {
      prolongations[level] = fespaces.GetProlongationAtLevel(level);
   }
}

GeometricMultigrid::GeometricMultigrid(
   const FiniteElementSpaceHierarchy& fespaces_,
   const Array<int> &ess_bdr)
   : fespaces(fespaces_)
{
   bool have_ess_bdr = false;
   for (int i = 0; i < ess_bdr.Size(); i++)
   {
      if (ess_bdr[i]) { have_ess_bdr = true; break; }
   }

   const int nlevels = fespaces.GetNumLevels();
   ownedProlongations.SetSize(nlevels - 1);
   ownedProlongations = have_ess_bdr;

   essentialTrueDofs.SetSize(nlevels);
   for (int level = 0; level < nlevels; ++level)
   {
      essentialTrueDofs[level] = new Array<int>;
      if (have_ess_bdr)
      {
         fespaces.GetFESpaceAtLevel(level).GetEssentialTrueDofs(
            ess_bdr, *essentialTrueDofs[level]);
      }
   }

   prolongations.SetSize(nlevels - 1);
   for (int level = 0; level < nlevels - 1; ++level)
   {
      if (have_ess_bdr)
      {
         prolongations[level] = new RectangularConstrainedOperator(
            fespaces.GetProlongationAtLevel(level),
            *essentialTrueDofs[level],
            *essentialTrueDofs[level + 1]
         );
      }
      else
      {
         prolongations[level] = fespaces.GetProlongationAtLevel(level);
      }
   }
}

GeometricMultigrid::~GeometricMultigrid()
{
   for (int i = 0; i < bfs.Size(); ++i)
   {
      delete bfs[i];
   }
   for (int i = 0; i < essentialTrueDofs.Size(); ++i)
   {
      delete essentialTrueDofs[i];
   }
}

void GeometricMultigrid::FormFineLinearSystem(Vector& x, Vector& b,
                                              OperatorHandle& A,
                                              Vector& X, Vector& B)
{
   bfs.Last()->FormLinearSystem(*essentialTrueDofs.Last(), x, b, A, X, B);
}

void GeometricMultigrid::RecoverFineFEMSolution(const Vector& X,
                                                const Vector& b, Vector& x)
{
   bfs.Last()->RecoverFEMSolution(X, b, x);
}

} // namespace mfem
