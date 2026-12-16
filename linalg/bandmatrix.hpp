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

#ifndef MFEM_BANDMATRIX
#define MFEM_BANDMATRIX

#include "../config/config.hpp"
#include "../general/globals.hpp"
#include "matrix.hpp"
#include "densemat.hpp"

namespace mfem
{

/// Band matrix storing (2 x bandwidth + 1) numbers per row.
class BandMatrix : public Matrix
{
   friend class BandMatrixInverse;

private:
   Array<real_t> data;
   int bandwidth, stride;
   real_t zero = -0.0;
   mutable int solve_cnt = 0;

   /// Compute the inverse and places it in DenseMatrix @ dm
   void Inverse(DenseMatrix &dm);

public:

   /** Default constructor for BandMatrix.
       Sets data = NULL and height = width = 0. */
   BandMatrix();

   /// Creates square BandMartix of size s and bandwidth bw.
   explicit BandMatrix(int s, int bw);

   /// Creates a BandMartix of the given height, width and bandwidth bw.
   explicit BandMatrix(int h, int w, int bw);

   /// Creates a BandMartix from a given DenseMartix.
   /** If @a bw is not specified (or negative) then the bandwidth is determined.
       If @a bw is specified this bandwidth is used.*/
   explicit BandMatrix(const DenseMatrix &dm, int bw = -1);

   /// Creates a BandMartix with bandwidth @a bw from a given BandMartix.
   explicit BandMatrix(const BandMatrix &bm, int bw);

   /// Copy constructor: default
   BandMatrix(const BandMatrix &) = default;

   /// Move constructor: default
   BandMatrix(BandMatrix &&) = default;

   /// Copy assignment (deep copy).
   BandMatrix &operator=(const BandMatrix &) = default;

   /// Move assignment
   BandMatrix &operator=(BandMatrix &&) = default;

   /// Construct a BandMatrix using an existing data array.
   /** The BandMatrix does not assume ownership of the data array,
       i.e. it will not delete the array. */
   BandMatrix(real_t *d, int s, int bw)
      : Matrix(s, s) { UseExternalData(d, s, s, bw); }

   BandMatrix(real_t *d, int h, int w, int bw)
      : Matrix(h, w) { UseExternalData(d, h, w, bw); }

   /// Change the data array and the size of the BandMatrix.
   /** TheBandMatrix does not assume ownership of the data array,
       i.e. it will not delete the data array @a d. This method should not be
       used withBandMatrix that owns its current data array. */
   void UseExternalData(real_t *d, int h, int w, int bw)
   {
      height = h; width = w; bandwidth = bw; stride = 2*bw + 1;
      data.MakeRef(d, h*stride);
   }

   /// Creates a band matrix from a given DenseMartix.
   /** The band width is determined using @a tol as tolerance.*/
   void Reset(const DenseMatrix &dm, real_t tol = 0.0);

   /// Creates a band matrix from a given DenseMartix.
   /** @a bw is the specified bandwidth.*/
   void Reset(const DenseMatrix &dm, int bw);

   /// Change the data array and the size of the BandMatrix.
   /** The BandMatrix does not assume ownership of the data array,
       i.e. it will not delete the new array @a d. This method will delete the
       current data array, if owned. */
   void Reset(real_t *d, int s, int bw)
   { UseExternalData(d, s, s, bw); }

   void Reset(real_t *d, int h, int w, int bw)
   { UseExternalData(d, h, w, bw); }

   /** Clear the data array and the dimensions of the BandMatrix. This
       method should not be used withBandMatrix that owns its current
       data array. */
   void ClearExternalData()
   {
      data.LoseData();
      height = width = bandwidth = stride = 0;
   }

   /// Delete the matrix data array (if owned) and reset the matrix state.
   void Clear()
   {
      data.DeleteAll();
      height = width = bandwidth = stride = 0;
   }

   /// Change the size of the BandMatrix to s x s.
   int GetBandWidth() const { return bandwidth; };

   /// Change the size of the BandMatrix to s x s, with bandwidth bw
   void SetSize(int s, int bw);

   /// Change the size of the BandMatrix to h x w, with bandwidth bw
   void SetSize(int h, int w, int bw);

   /// Return the number of stored nonzeros in the matrix.
   int GetStoredSize() const { return Height()*stride; }

   /// Returns the matrix data array.
   inline real_t *Data() const
   { return const_cast<real_t*>((const real_t*)data);}

   /// Returns the matrix data array.
   inline real_t *GetData() const { return Data(); }

   Memory<real_t> &GetMemory() { return data.GetMemory(); }
   const Memory<real_t> &GetMemory() const { return data.GetMemory(); }

   /// Return theBandMatrix data (host pointer) ownership flag.
   inline bool OwnsData() const { return data.OwnsData(); }

   /// Returns reference to a_{ij}.
   inline real_t &operator()(int i, int j);

   /// Returns constant reference to a_{ij}.
   inline const real_t &operator()(int i, int j) const;

   /// Returns reference to a_{ij}.
   real_t &Elem(int i, int j) override;

   /// Returns constant reference to a_{ij}.
   const real_t &Elem(int i, int j) const override;

   /// Sets the matrix elements equal to constant c
   BandMatrix &operator=(real_t c);

   BandMatrix &operator*=(real_t c);

   std::size_t MemoryUsage() const { return data.Capacity() * sizeof(real_t); }

   /// Shortcut for mfem::Read(GetMemory(), GetStoredSize(), on_dev).
   const real_t *Read(bool on_dev = true) const { return data.Read(on_dev); }

   /// Shortcut for mfem::Read(GetMemory(), GetStoredSize(), false).
   const real_t *HostRead() const { return data.Read(false); }

   /// Shortcut for mfem::Write(GetMemory(), GetStoredSize(), on_dev).
   real_t *Write(bool on_dev = true) { return data.Write(on_dev); }

   /// Shortcut for mfem::Write(GetMemory(), GetStoredSize(), false).
   real_t *HostWrite() { return data.Write(false); }

   /// Shortcut for mfem::ReadWrite(GetMemory(), GetStoredSize(), on_dev).
   real_t *ReadWrite(bool on_dev = true) { return data.ReadWrite(on_dev); }

   /// Shortcut for mfem::ReadWrite(GetMemory(), GetStoredSize(), false).
   real_t *HostReadWrite() { return data.ReadWrite(false); }

   /// Matrix vector multiplication.
   void Mult(const real_t *x, real_t *y) const;

   /// Matrix vector multiplication.
   void Mult(const real_t *x, Vector &y) const;

   /// Matrix vector multiplication.
   void Mult(const Vector &x, real_t *y) const;

   /// Matrix vector multiplication.
   void Mult(const Vector &x, Vector &y) const override;

   /// Matrix vector multiplication with the inverse.
   /** Calls Inverse() to get a MatrixInverse and deletes it afterwards.
       This routine is unnecesarily inefficient when called multiple times.
       A WARNING message is given if multiple calls are done. This message
       can be suppressed using the @a verbose flag.
       When solving multiple times, please consider using Inverse(),
       or Invert().*/
   void Solve(const Vector &x, Vector &y, bool verbose = true) const;

   /// Returns a pointer to the matrix inverse.
   /** If LAPACK routines are available a BandMatrixInverse is returned,
       otherwise a DenseInverseMatrix is returned.
       In the latter case is inefficient and a WARNING is issued.
       Caller gets ownership.*/
   MatrixInverse *Inverse() const override;


   /** @anchor mfem_BandMatrix_Inverse
       @name Methods for interpolating NURBS curves.

       If @a tol is zero or negative the inverse of the full matrix is computed.
       Otherwise the factorisation is computed of a matrix with a reduced
       bandwidth. This bandwidth is the minimum bandwidth required to achieve
       the specified tolerance in the Frobenius norm of
       inv(approx(A))*A - I.

       If no reduced bandwidth achieves the tolerance, the inverse of the full
       matrix is returned. This is the most accurate inverse available, but it is
       not checked whether it achieves the tolerance. Use TestInverse() to verify
       this if needed.

       This routine uses Inverse(). See description of Inverse() for
       relevant performance implications.*/
   ///@{
   /// Returns a pointer to (an approximation of) the matrix inverse. Caller
   /// gets ownership of MatrixInverse object.
   /// Minimim bandwidth required to achieve tolarnace is returned in @a bw.
   MatrixInverse *Inverse(real_t tol, int &bw) const;

   /// Returns a pointer to (an approximation of) the matrix inverse. Caller
   /// gets ownership of MatrixInverse object.
   MatrixInverse *Inverse(real_t tol) const
   {
      int bw = -1;
      return Inverse(tol, bw);
   }
   ///@}

   /// Replaces the current matrix with its inverse
   /** If @a tol is negative the exact inverse is computed, otherwise the
       resulting matrix has the minimum bandwidth to achieve the specified
       tolerance in the Frobenius norm of approx(inv(A))*A - I.
       If @a bw is specified this is the bandwidth used, the result is compared
       with the tolerance. Note that in general the inverse is a matrix with
       full bandwidth.

       This routine uses Inverse(real_t tol, int &bw). See description of
       Inverse(real_t tol, int &bw) for relevant performance implications.*/
   void Invert(real_t tol = -1.0, int bw = -1);

   /// Returns a reference to BandMatrix as DenseMatrix.
   DenseMatrix ToDenseMatrix() const;

   /// Returns the Frobenius norm of inv*A - I.
   /** Returns infinity if @a inv is the inverse of a singular matrix.*/
   real_t TestInverse(const MatrixInverse *inv) const;

   /// Prints matrix to stream os.
   void Print(std::ostream & os = mfem::out, int width_ = 4) const override;

};

/// Matrix matrix multiplication.  A = B * C.
void Mult(const BandMatrix &b,  const DenseMatrix &c, DenseMatrix &a);
void Mult(const DenseMatrix &b, const BandMatrix &c,  DenseMatrix &a);
void Mult(const BandMatrix &b,  const BandMatrix &c,  DenseMatrix &a);

/// C = A + beta*B
void Add(const DenseMatrix &A, const BandMatrix &B,
         real_t alpha, DenseMatrix &C);
void Add(const BandMatrix &A, const DenseMatrix &B,
         real_t alpha, DenseMatrix &C);

/// C = A + alpha*A + beta*B
void Add(real_t alpha, const DenseMatrix &A,
         real_t beta,  const BandMatrix &B, DenseMatrix &C);
void Add(real_t alpha, const BandMatrix &A,
         real_t beta,  const DenseMatrix &B, DenseMatrix &C);

/** Class that can compute LU factorization of external data and perform various
    operations with the factored data. */
class BandLUFactors : public Factors
{
public:
   int *ipiv;
   static constexpr int ipiv_base = 1;
   int bw;

   /** With this constructor, the (public) data and ipiv members should be set
       explicitly before calling class methods. */
   BandLUFactors(): Factors() { }

   BandLUFactors(real_t *data_, int *ipiv_) : Factors(data_), ipiv(ipiv_) { }

   /**
    * @brief Compute the LU factorization of the current matrix
    *
    * Factorize the current matrix of size (m x m) using LAPACK
    *
    * @param [in] m size of the square matrix
    * @param [in] TOL is unused -- present to match baseclass function signature
    *
    * @return status set to true if successful, otherwise, false.
    */
   bool Factor(int m, real_t TOL = 0.0) override;

   /// Compute the matrix determinant from the factors.
   real_t Det(int m) const override;

   /** Assuming factored data of size (m x m), compute X <- A^{-1} X,
       for a matrix X of size (m x n). */
   void Solve(int m, int n, real_t *X) const override;

   /// Assuming factored data of size (m x m), compute X <- A^{-1}.
   void GetInverseMatrix(int m, real_t *X) const override;
};


/** Data type for inverse of square band matrix.
    Stores LU matrix factors */
class BandMatrixInverse : public MatrixInverse
{
private:
   const BandMatrix *a;
   int bandwidth = -1;
   BandLUFactors * factors = nullptr;

   void Init(int m, int bw);
   bool own_data = false;
   bool factored = false;
public:
   /// Default constructor.
   BandMatrixInverse(bool spd_=false) : a(NULL) { Init(0, 0); }

   // Computes factorization of mat and stores its factors.
   BandMatrixInverse(const BandMatrix &mat);

   /// Allocates factorization memory, but does not compute factorization
   BandMatrixInverse(const BandMatrix *mat);

   /// Remove the copy constructor and assignement to prevent double frees.
   BandMatrixInverse(const BandMatrixInverse&) = delete;
   BandMatrixInverse& operator=(const BandMatrixInverse&) = delete;

   /// Get the bandwidth of the input matrix
   int GetBandWidth() const { return bandwidth; }

   /// Get the size of the inverse matrix
   int Size() const { return Width(); }

   /// Factor the current BandMatrix, *a
   void Factor();

   /// Factor a new BandMatrix of the same size
   void Factor(const BandMatrix &mat);

   /** @brief Return true if the factorization is available and can be used.

       Returns false if no matrix is provided, if Factor() is not called yet, or
       if the factorization failed because the matrix is singular. */
   bool IsFactored() const { return factored; }

   /// Set the BandMatrix to be factorized.
   /// Specified @a op operator needs to be a BandMatrix
   void SetOperator(const Operator &op) override;

   /// Matrix vector multiplication with the inverse of dense matrix.
   void Mult(const real_t *x, real_t *y) const;

   /// Matrix vector multiplication with the inverse of dense matrix.
   void Mult(const Vector &x, Vector &y) const override;

   /// Multiply the inverse matrix by another matrix: X = A^{-1} B.
   void Mult(const DenseMatrix &B, DenseMatrix &X) const;

   /// Multiply the inverse matrix by another matrix: X = A^{-1} B.
   void Mult(const BandMatrix &B, DenseMatrix &X) const;

   /// Multiply the inverse matrix by another matrix: X <- A^{-1} X.
   void Mult(DenseMatrix &X) const;

   using Operator::Mult;

   /// Compute and return the inverse matrix in Ainv.
   void GetInverseMatrix(DenseMatrix &Ainv) const;

   /// Compute the determinant of the original DenseMatrix using the LU factors.
   real_t Det() const override { return factors->Det(width); }

   /// Print the numerical conditioning of the inversion: ||A^{-1} A - I||.
   void TestInversion();

   /// Destroys dense inverse matrix.
   virtual ~BandMatrixInverse();
};



#ifdef MFEM_USE_LAPACK
MFEM_DEPRECATED void BandedSolve(int KL, int KU,
                                 DenseMatrix &AB, DenseMatrix &B,
                                 Array<int> &ipiv);
MFEM_DEPRECATED void BandedFactorizedSolve(int KL, int KU,
                                           DenseMatrix &AB,DenseMatrix &B,
                                           bool transpose, Array<int> &ipiv);
#endif

// Inline methods
inline real_t &BandMatrix ::operator()(int i, int j)
{
   MFEM_ASSERT(data && i >= 0 && i < height
               && j >= 0 && j < width
               && j >= i - bandwidth && j <= i + bandwidth, "");
   return data[j - i + bandwidth + i*stride];
}

inline const real_t &BandMatrix ::operator()(int i, int j) const
{
   MFEM_ASSERT(data && i >= 0 && i < height && j >= 0 && j < width, "");
   if (j >= i - bandwidth && j <= i + bandwidth)
   {
      return data[j - i + bandwidth + i*stride];
   }
   else
   {
      return zero;
   }
}

} // namespace mfem

#endif
