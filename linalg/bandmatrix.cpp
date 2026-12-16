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


// Implementation of data type BandMatrix
#include "densemat.hpp"
#include "bandmatrix.hpp"
#include "kernels.hpp"
#include "lapack.hpp"
namespace mfem
{

BandMatrix::BandMatrix() : Matrix(0) { bandwidth = stride = 0;}

BandMatrix::BandMatrix(int s, int bw) : Matrix(s)
{
   MFEM_ASSERT(s >= 0, "invalid BandMatrix size: " << s);
   MFEM_ASSERT(s > bw, "invalid bandwidth size: " << bw);
   MFEM_ASSERT(bw >= 0, "invalid bandwidth size: " << bw);
   bandwidth = bw; stride = 2*bw + 1;
   if (s > 0)
   {
      data.SetSize(s*stride);
      data = 0.0; // init with zeroes
   }
}

BandMatrix::BandMatrix(int h, int w, int bw) : Matrix(h,w)
{
   MFEM_ASSERT(h >= 0, "invalid BandMatrix size: " << h);
   MFEM_ASSERT(w >= 0, "invalid BandMatrix size: " << w);
   MFEM_ASSERT(w > bw, "invalid bandwidth size: " << bw);
   MFEM_ASSERT(bw >= 0, "invalid bandwidth size: " << bw);
   bandwidth = bw; stride = 2*bw + 1;
   if (h > 0)
   {
      data.SetSize(h*stride);
      data = 0.0; // init with zeroes
   }
}

BandMatrix::BandMatrix(const DenseMatrix &dm, int bw)
   : Matrix(dm.Height(), dm.Width())
{
   if (bw >= 0)
   {
      Reset(dm, bw);
   }
   else
   {
      Reset(dm, real_t(0.0));
   }
}

BandMatrix::BandMatrix(const BandMatrix &bm, int bw)
   : Matrix(bm.Height(), bm.Width())
{
   MFEM_ASSERT(bw >= 0, "Negative Bandwidth is not allowed");
   bandwidth = bw;
   stride = 2*bandwidth + 1;
   if (Height() > 0)
   {
      data.SetSize(Height()*stride);
      data = 0.0; // init with zeroes
   }

   for (int i = 0; i < bm.Height(); i++)
   {
      for (int j  = std::max(i - bandwidth, 0);
           j <= std::min(i + bandwidth, width-1) ; j++)
      {
         Elem(i,j) = bm(i,j);
      }
   }
}

void BandMatrix::Reset(const DenseMatrix &dm, real_t tol)
{
   real_t tol2 = tol*tol;

   int bw = 0;
   for (int i = 0; i < dm.Height(); i++)
   {
      for (int j = 0; j < dm.Width(); j++)
      {
         if (dm(i,j)*dm(i,j) > tol2)
         {
            bw = std::max(i - j, bw);
            bw = std::max(j - i, bw);
         }
      }
   }
   Reset(dm, bw);
}


void BandMatrix::Reset(const DenseMatrix &dm, int bw)
{
   MFEM_ASSERT(bw >= 0, "Negative Bandwidth is not allowed");
   height = dm.Height();
   width = dm.Width();

   bandwidth = bw;

   stride = 2*bandwidth + 1;
   if (Height() > 0)
   {
      data.SetSize(Height()*stride);
      data = 0.0; // init with zeroes
   }

   for (int i = 0; i < dm.Height(); i++)
   {
      for (int j  = std::max(i - bandwidth, 0);
           j <= std::min(i + bandwidth, width-1) ; j++)
      {
         Elem(i,j) = dm(i,j);
      }
   }
}

void BandMatrix::SetSize(int s, int bw)
{
   SetSize(s, s, bw);
}

void BandMatrix::SetSize(int h, int w, int bw)
{
   MFEM_ASSERT(h >= 0, "invalid BandMatrix size: " << h);
   MFEM_ASSERT(w >= 0, "invalid BandMatrix size: " << w);
   MFEM_ASSERT(w > bw, "invalid bandwidth size: " << bw);
   MFEM_ASSERT(bw >= 0, "invalid bandwidth size: " << bw);
   if (Height() == h && Width() == w && bandwidth == bw)
   {
      return;
   }
   height = h; width = w; bandwidth = bw; stride = 2*bw + 1;
   data.SetSize(height*stride);
   *this = 0.0; // init with zeroes
}

BandMatrix &BandMatrix::operator=(real_t c)
{
   const int s = GetStoredSize();
   for (int i = 0; i < s; i++)
   {
      data[i] = c;
   }
   return *this;
}

real_t &BandMatrix::Elem(int i, int j)
{
   return (*this)(i,j);
}

const real_t &BandMatrix::Elem(int i, int j) const
{
   return (*this)(i,j);
}

BandMatrix &BandMatrix::operator*=(real_t c)
{
   int s = GetStoredSize();
   for (int i = 0; i < s; i++)
   {
      data[i] *= c;
   }
   return *this;
}

void BandMatrix::Mult(const real_t *x, real_t *y) const
{
   kernels::BandMult(height, width, bandwidth, data.HostRead(), x, y);
}

void BandMatrix::Mult(const real_t *x, Vector &y) const
{
   MFEM_ASSERT(height == y.Size(), "incompatible dimensions");

   Mult(x, y.HostWrite());
}

void BandMatrix::Mult(const Vector &x, real_t *y) const
{
   MFEM_ASSERT(width == x.Size(), "incompatible dimensions");

   Mult(x.HostRead(), y);
}

void BandMatrix::Mult(const Vector &x, Vector &y) const
{
   MFEM_ASSERT(height == y.Size() && width == x.Size(),
               "incompatible dimensions");

   Mult(x.HostRead(), y.HostWrite());
}

void BandMatrix::Solve(const Vector &x, Vector &y, bool verbose) const
{
   solve_cnt++;
   if (solve_cnt > 1 && verbose)
   {
      MFEM_WARNING("BandMatrix::Solve() does not reuse the factorization\n"
                   "Consider using BandMatrix::Inverse() or BandMatrix::Invert()\n");
   }
   MFEM_ASSERT(height == y.Size() && width == x.Size(),
               "incompatible dimensions");

   MatrixInverse *inv = Inverse();
   inv->Mult(x, y);
   delete inv;

}

void BandMatrix::Inverse(DenseMatrix &dm)
{
#ifdef MFEM_DEBUG
   if (Height() <= 0 || Height() != Width())
   {
      mfem_error("DenseMatrix::Invert(): dimension mismatch");
   }
#endif

#ifdef MFEM_USE_LAPACK
   BandMatrixInverse bmi(*this);
   bmi.Mult(DenseMatrix::Identity(height), dm);
#else
   MFEM_WARNING("LAPACK not linked. Converting BandMatrix to DenseMatrix.");
   dm = ToDenseMatrix();
   dm.Invert();
#endif
}

MatrixInverse *BandMatrix::Inverse() const
{
#ifdef MFEM_USE_LAPACK
   return new BandMatrixInverse(*this);
#else
   MFEM_WARNING("LAPACK not linked. Converting BandMatrix to DenseMatrix.");
   return new DenseMatrixInverse(ToDenseMatrix());
#endif
}

MatrixInverse *BandMatrix::Inverse(real_t tol, int& bw) const
{
   if (tol <= 0.0)
   {
      return Inverse();
   }
   else
   {
      DenseMatrix I = DenseMatrix::Identity(height);
      DenseMatrix dm = ToDenseMatrix();
      DenseMatrix ans(height);
      MatrixInverse *inv = nullptr;

      for (bw = 0; bw < height - 1; bw++)
      {
         BandMatrix a_red(*this, bw);
         inv = a_red.Inverse();
         if (TestInverse(inv) < tol) { break; }
         delete inv;
      }
      return inv;
   }
   return nullptr;
}

void BandMatrix::Invert(real_t tol, int bw)
{
#ifdef MFEM_DEBUG
   if (Height() <= 0 || Height() != Width())
   {
      mfem_error("DenseMatrix::Invert(): dimension mismatch");
   }
#endif

   DenseMatrix inv(height);
   Inverse(inv);
   if (tol <= 0.0)
   {
      Reset(inv, real_t(0.0));
   }
   else
   {
      DenseMatrix ans(height);
      DenseMatrix I = DenseMatrix::Identity(height);
      if (bw < 0) // Find bandwidth
      {
         int i;
         for (i = 0; i < height - 1; i++)
         {
            BandMatrix binv(inv, i);
            mfem::Mult(binv, *this, ans);
            ans -= I;
            if (ans.FNorm()  < tol) { break; }
         }
         bw = i;
      }
      else  // Use given bandwidth
      {
         BandMatrix binv(inv, bw);
         mfem::Mult(binv, *this, ans);
         ans -= I;
         MFEM_VERIFY(ans.FNorm() < tol,
                     "Specified bandwidth does not achieve accuracy");
      }
      Reset(inv, bw);
   }
}

DenseMatrix BandMatrix::ToDenseMatrix() const
{
   DenseMatrix dm(height, width);
   for (int j = 0; j < width; j++)
   {
      for (int i = 0; i < height; i++)
      {
         dm(i,j) = Elem(i,j);
      }
   }
   return dm;
}

real_t BandMatrix::TestInverse(const MatrixInverse *inv) const
{
   const BandMatrixInverse *binv = dynamic_cast<const BandMatrixInverse *>(inv);

   if (binv)
   {
      // Singular matrix: no inverse available, so the error is infinite
      if (!binv->IsFactored()) { return infinity(); }

      DenseMatrix ans(width);
      binv->Mult(*this, ans);
      ans -= DenseMatrix::Identity(width);
      return ans.FNorm();
   }

   const DenseMatrixInverse *dinv = dynamic_cast<const DenseMatrixInverse *>(inv);

   if (dinv)
   {
      // Singular matrix: no inverse available, so the error is infinite
      if (dinv->Det() == 0.0) { return infinity(); }

      DenseMatrix ans(width);
      dinv->Mult(ToDenseMatrix(), ans);
      ans -= DenseMatrix::Identity(width);
      return ans.FNorm();
   }

   mfem_error("BandMatrix::TestInverse could not cast inverse");
   return -1.0;
}

void BandMatrix::Print(std::ostream &os, int width_) const
{
   // save current output flags
   std::ios::fmtflags old_flags = os.flags();
   // output flags = scientific + show sign
   os << std::setiosflags(std::ios::scientific | std::ios::showpos);
   for (int i = 0; i < height; i++)
   {
      // os << "[row " << i << "]\n";
      for (int j = 0; j < width; j++)
      {
         os << (*this)(i,j);
         if (j+1 == width || (j+1) % width_ == 0)
         {
            os << '\n';
         }
         else
         {
            os << ' ';
         }
      }
   }
   // reset output flags to original values
   os.flags(old_flags);
}

void Mult(const BandMatrix &b,  const DenseMatrix &c, DenseMatrix &a)
{
   Mult(b.ToDenseMatrix(),c,a);
}

void Mult(const DenseMatrix &b, const BandMatrix &c,  DenseMatrix &a)
{
   Mult(b,c.ToDenseMatrix(),a);
}

void Mult(const BandMatrix &b,  const BandMatrix &c,  DenseMatrix &a)
{
   Mult(b.ToDenseMatrix(),c.ToDenseMatrix(),a);
}


/// C = A + beta*B
void Add(const DenseMatrix &A, const BandMatrix &B,
         real_t alpha, DenseMatrix &C)
{
   Add(1.0, A, alpha, B, C);
}

/// C = A + beta*B
void Add(const BandMatrix &A, const DenseMatrix &B,
         real_t alpha, DenseMatrix &C)
{
   Add(1.0, A, alpha, B, C);
}

/// C = A + alpha*A + beta*B
void Add(real_t alpha, const DenseMatrix &A,
         real_t beta,  const BandMatrix &B, DenseMatrix &C)
{
   MFEM_ASSERT(A.Height() == B.Height() && B.Height() == C.Height() &&
               A.Width() == B.Width() && B.Width() == C.Width(),
               "incompatible dimensions");
   for (int i = 0; i < C.Height(); i++)
   {
      for (int j = 0; j < C.Width(); j++)
      {
         C(i,j) = alpha*A(i,j) + beta*B(i,j);
      }
   }
}

/// C = alpha*A + beta*B
void Add(real_t alpha, const BandMatrix &A,
         real_t beta,  const DenseMatrix &B, DenseMatrix &C)
{
   MFEM_ASSERT(A.Height() == B.Height() && B.Height() == C.Height() &&
               A.Width() == B.Width() && B.Width() == C.Width(),
               "incompatible dimensions");
   for (int i = 0; i < C.Height(); i++)
   {
      for (int j = 0; j < C.Width(); j++)
      {
         C(i,j) = alpha*A(i,j) + beta*B(i,j);
      }
   }
}

bool BandLUFactors::Factor(int m, real_t tol)
{
   int info = -1;
#ifdef MFEM_USE_LAPACK
   int ldab = 3*bw + 1;
   MFEM_LAPACK_PREFIX(gbtrf_)(&m, &m, &bw, &bw, data, &ldab,
                              ipiv, &info);
#else
   mfem_error("BandLUFactors::Factor requires lapack");
#endif
   return (info == 0);
}

real_t BandLUFactors::Det(int m) const
{
   int ldab = 3*bw + 1;
   real_t det = 1.0;
   for (int i = 0; i < m; i++)
   {
      if (ipiv[i] != i + 1)
      {
         det *= -data[2*bw + i * ldab];
      }
      else
      {
         det *= data[2*bw + i * ldab];
      }
   }
   return det;
}

void BandLUFactors::Solve(int m, int n, real_t *X) const
{
#ifdef MFEM_USE_LAPACK
   int bw_ = bw; // avoid const error
   int ldab = 3*bw + 1;
   bool transpose = false;
   char trans = transpose ? 'T' : 'N';
   int info;
   MFEM_LAPACK_PREFIX(gbtrs_)(&trans, &m, &bw_, &bw_, &n, data, &ldab,
                              ipiv, X, &m, &info);
   MFEM_ASSERT(info == 0, "BandedFactorizedSolve failed in LAPACK");
#else
   mfem_error("BandLUFactors::Solve requires lapack");
#endif
}

void BandLUFactors::GetInverseMatrix(int m, real_t *X) const
{
   for (int i = 0; i < m*m; i++) { X[i] = 0.0; }
   for (int i = 0; i < m; i++) { X[i + i*m] = 1.0; }
   Solve(m, m, X);
}

void BandMatrixInverse::Init(int m, int bw)
{
   factors = new BandLUFactors();
   factors->bw = bw;

   if (m>0)
   {
      factors->data = new real_t[m*(3*bw + 1)];
      factors->ipiv = new int[m];
      own_data = true;
   }
}

BandMatrixInverse::BandMatrixInverse(const BandMatrix &mat)
   : MatrixInverse(mat)
{
   MFEM_ASSERT(height == width, "not a square matrix");
   a = &mat;
   bandwidth = a->bandwidth;
   Init(width, bandwidth);
   Factor();
}

BandMatrixInverse::BandMatrixInverse(const BandMatrix *mat)
   : MatrixInverse(*mat)
{
   MFEM_ASSERT(height == width, "not a square matrix");
   a = mat;
   bandwidth = a->bandwidth;
   Init(width, bandwidth);
}

void BandMatrixInverse::Factor()
{
   MFEM_ASSERT(a, "DenseMatrix is not given");
   bandwidth = a->bandwidth;
   int bw = bandwidth;
   factors->bw = bw;
   int ldab = 3*bw + 1;
#ifdef MFEM_DEBUG
   for (int i = 0; i < height*ldab; ++i) { factors->data[i] = -0.0; }
#endif
   for (int j = 0; j < height; ++j)
   {
      int i_min = std::max(0, j - bw);
      int i_max = std::min(height - 1, j + bw);

      for (int i = i_min; i <= i_max; ++i)
      {
         int band_row = 2*bw + i - j;
         factors->data[band_row + j * ldab] = a->Elem(i, j);
      }
   }
   factored = factors->Factor(width);
}

void BandMatrixInverse::Factor(const BandMatrix &mat)
{
   MFEM_VERIFY(mat.height == mat.width, "DenseMatrix is not square!");
   if (width != mat.width ||
       factors->bw != mat.bandwidth )
   {
      height = width = mat.width;
      if (own_data)
      {
         delete [] factors->data;
         delete [] factors->ipiv;
      }
      factors->data = new real_t[width*(3*mat.bandwidth + 1)];
      factors->ipiv = new int[width];
      own_data = true;
   }
   a = &mat;
   bandwidth = a->bandwidth;
   Factor();
}

void BandMatrixInverse::GetInverseMatrix(DenseMatrix &Ainv) const
{
   MFEM_VERIFY(factored, "Matrix is not factored, or it is singular.");
   Ainv.SetSize(width);
   factors->GetInverseMatrix(width,Ainv.Data());
}

void BandMatrixInverse::SetOperator(const Operator &op)
{
   const BandMatrix *p = dynamic_cast<const BandMatrix*>(&op);
   MFEM_VERIFY(p != NULL, "Operator is not a BandMatrix!");
   Factor(*p);
}

void BandMatrixInverse::Mult(const real_t *x, real_t *y) const
{
   MFEM_VERIFY(factored, "Matrix is not factored, or it is singular.");
   for (int row = 0; row < height; row++)
   {
      y[row] = x[row];
   }
   factors->Solve(width, 1, y);
}

void BandMatrixInverse::Mult(const Vector &x, Vector &y) const
{
   MFEM_VERIFY(factored, "Matrix is not factored, or it is singular.");
   y = x;
   factors->Solve(width, 1, y.GetData());
}

void BandMatrixInverse::Mult(const DenseMatrix &B, DenseMatrix &X) const
{
   X = B;
   Mult(X);
}

void BandMatrixInverse::Mult(const BandMatrix &B, DenseMatrix &X) const
{
   X = B.ToDenseMatrix();
   Mult(X);
}

void BandMatrixInverse::Mult(DenseMatrix &X) const
{
   MFEM_VERIFY(factored, "Matrix is not factored, or it is singular.");
   factors->Solve(width, X.Width(), X.Data());
}

void BandMatrixInverse::TestInversion()
{
   DenseMatrix C(width);
   Mult(a->ToDenseMatrix(), C);
   for (int i = 0; i < width; i++)
   {
      C(i,i) -= 1.0;
   }
   mfem::out << "size = " << width << ", i_max = " << C.MaxMaxNorm() << std::endl;
}

BandMatrixInverse::~BandMatrixInverse()
{
   if (own_data)
   {
      delete [] factors->data;
      delete [] factors->ipiv;
   }
   delete factors;
}

#ifdef MFEM_USE_LAPACK
void BandedSolve(int KL, int KU, DenseMatrix &AB, DenseMatrix &B,
                 Array<int> &ipiv)
{
   int LDAB = (2*KL) + KU + 1;
   int N = AB.NumCols();
   int NRHS = B.NumCols();
   int info;
   ipiv.SetSize(N);
   MFEM_LAPACK_PREFIX(gbsv_)(&N, &KL, &KU, &NRHS, AB.GetData(), &LDAB,
                             ipiv.GetData(), B.GetData(), &N, &info);
   MFEM_ASSERT(info == 0, "BandedSolve failed in LAPACK");
}

void BandedFactorizedSolve(int KL, int KU, DenseMatrix &AB, DenseMatrix &B,
                           bool transpose, Array<int> &ipiv)
{
   int LDAB = (2*KL) + KU + 1;
   int N = AB.NumCols();
   int NRHS = B.NumCols();
   char trans = transpose ? 'T' : 'N';
   int info;
   MFEM_LAPACK_PREFIX(gbtrs_)(&trans, &N, &KL, &KU, &NRHS, AB.GetData(), &LDAB,
                              ipiv.GetData(), B.GetData(), &N, &info);
   MFEM_ASSERT(info == 0, "BandedFactorizedSolve failed in LAPACK");
}
#endif

}
