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

/** @brief Band matrix storing (2 x bandwidth + 1) numbers per row.

    The entries are stored row by row: entry (i,j), with |i - j| <= bandwidth,
    is stored at data[i*stride + j - i + bandwidth], with
    stride = 2*bandwidth + 1. Entries outside the band are zero. */
class BandMatrix : public Matrix
{
   friend class BandMatrixInverse;

private:
   /// Band storage of the entries, see the class description.
   Array<real_t> data;
   /// Number of sub- and super-diagonals.
   int bandwidth;
   /// Number of stored entries per row: 2*bandwidth + 1.
   int stride;
   /// Returned by the const operator() for entries outside the band.
   real_t zero = -0.0;
   /// Number of calls to Solve(), used to warn about repeated factorizations.
   mutable int solve_cnt = 0;

   /// Compute the inverse and place it in DenseMatrix @a dm.
   void Inverse(DenseMatrix &dm) const;

public:

   /** Default constructor for BandMatrix.
       Sets data = NULL and height = width = 0. */
   BandMatrix();

   /// Creates square BandMatrix of size s and bandwidth bw.
   explicit BandMatrix(int s, int bw);

   /// Creates a BandMatrix of the given height, width and bandwidth bw.
   explicit BandMatrix(int h, int w, int bw);

   /// Creates a BandMatrix from a given DenseMatrix.
   /** If @a bw is not specified (or negative) then the bandwidth is determined.
       If @a bw is specified this bandwidth is used, see Reset(). */
   explicit BandMatrix(const DenseMatrix &dm, int bw = -1);

   /// Creates a BandMatrix with bandwidth @a bw from a given BandMatrix.
   /** Entries outside the band are dropped. A bandwidth larger than
       max(height, width) - 1 is reduced to this value, as in Reset(). */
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

   /// Same as above, for a rectangular h x w BandMatrix.
   BandMatrix(real_t *d, int h, int w, int bw)
      : Matrix(h, w) { UseExternalData(d, h, w, bw); }

   /// Change the data array and the size of the BandMatrix.
   /** The BandMatrix does not assume ownership of the data array,
       i.e. it will not delete the data array @a d. This method should not be
       used with a BandMatrix that owns its current data array. */
   void UseExternalData(real_t *d, int h, int w, int bw)
   {
      height = h; width = w; bandwidth = bw; stride = 2*bw + 1;
      data.MakeRef(d, h*stride);
   }

   /// Creates a band matrix from a given DenseMatrix.
   /** The bandwidth is the smallest one that contains all entries with
       |a_ij| > @a tol. */
   void ResetWithTolerance(const DenseMatrix &dm, real_t tol = 0.0);

   /// Creates a band matrix from a given DenseMatrix.
   /** @a bw is the specified bandwidth, entries outside the band are
       dropped. If @a bw is negative the bandwidth is determined as in
       ResetWithTolerance() with tolerance 0. A bandwidth larger than
       max(height, width) - 1 holds no additional entries, and is reduced to
       this value, so GetBandWidth() may return less than @a bw. */
   void Reset(const DenseMatrix &dm, int bw = -1);

   /// Change the data array and the size of the BandMatrix.
   /** The BandMatrix does not assume ownership of the data array,
       i.e. it will not delete the new array @a d. This method will delete the
       current data array, if owned. */
   void Reset(real_t *d, int s, int bw)
   { UseExternalData(d, s, s, bw); }

   /// Same as above, for a rectangular h x w BandMatrix.
   void Reset(real_t *d, int h, int w, int bw)
   { UseExternalData(d, h, w, bw); }

   /** Clear the data array and the dimensions of the BandMatrix. This
       method should not be used with a BandMatrix that owns its current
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

   /// Return the bandwidth, i.e. the number of sub- and super-diagonals.
   int GetBandWidth() const { return bandwidth; }

   /// Change the size of the BandMatrix to s x s, with bandwidth bw
   void SetSize(int s, int bw);

   /// Change the size of the BandMatrix to h x w, with bandwidth bw
   void SetSize(int h, int w, int bw);

   /// Return the number of stored entries, Height()*(2*bandwidth + 1).
   int GetStoredSize() const { return Height()*stride; }

   /// Returns the matrix data array.
   inline real_t *Data() const
   { return const_cast<real_t*>((const real_t*)data);}

   /// Returns the matrix data array.
   inline real_t *GetData() const { return Data(); }

   Memory<real_t> &GetMemory() { return data.GetMemory(); }
   const Memory<real_t> &GetMemory() const { return data.GetMemory(); }

   /// Return the BandMatrix data (host pointer) ownership flag.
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

   /// Multiplies the matrix elements by the constant c
   BandMatrix &operator*=(real_t c);

   /// Return the memory used by the data array, in bytes.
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
       This routine is unnecessarily inefficient when called multiple times.
       A WARNING message is given if multiple calls are done. This message
       can be suppressed using the @a verbose flag.
       When solving multiple times, please consider using Inverse(),
       or Invert().*/
   void Solve(const Vector &x, Vector &y, bool verbose = true) const;

   /// Returns a pointer to the matrix inverse.
   /** If LAPACK routines are available a BandMatrixInverse is returned,
       otherwise a DenseMatrixInverse is returned.
       The latter case is inefficient and a WARNING is issued.
       Caller gets ownership.*/
   MatrixInverse *Inverse() const override;


   /** @anchor mfem_BandMatrix_Inverse
       @name Approximate inverse using a reduced bandwidth.

       If @a tol is zero or negative the inverse of the full matrix is computed.
       Otherwise, approx(A) is this matrix with its bandwidth reduced, and the
       factorization of approx(A) is returned. The reduced bandwidth is the
       minimum one for which the Frobenius norm of inv(approx(A))*A - I is
       below @a tol.

       If no reduced bandwidth achieves the tolerance, the inverse of the full
       matrix is returned. This is the most accurate inverse available, but it is
       not checked whether it achieves the tolerance. Use TestInverse() to verify
       this if needed.

       This routine uses Inverse(). See description of Inverse() for
       relevant performance implications.*/
   ///@{
   /// Returns a pointer to (an approximation of) the matrix inverse. Caller
   /// gets ownership of MatrixInverse object.
   /// Minimum bandwidth required to achieve tolerance is returned in @a bw.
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
   /** The exact inverse inv(A) is always computed first, as a DenseMatrix;
       note that in general it has full bandwidth. It is then stored as a
       BandMatrix, approx(inv(A)), with entries outside the band dropped:

       | @a tol | @a bw | Stored bandwidth                                  |
       |--------|-------|---------------------------------------------------|
       | <= 0   | < 0   | Bandwidth of inv(A): the exact inverse            |
       | <= 0   | >= 0  | @a bw, the accuracy is not checked                |
       | > 0    | < 0   | Minimum bandwidth with error below @a tol         |
       | > 0    | >= 0  | @a bw, an error is raised if error >= @a tol      |

       The error is the Frobenius norm of approx(inv(A))*A - I. A non-negative
       @a bw larger than Height() - 1 is reduced to Height() - 1, see Reset().

       Note that this truncates the inverse of A, while Inverse(tol, bw)
       computes the inverse of A with a reduced bandwidth. */
   void Invert(real_t tol = -1.0, int bw = -1);

   /// Returns a copy of the BandMatrix as a DenseMatrix.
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

/// C = A + alpha*B
void Add(const DenseMatrix &A, const BandMatrix &B,
         real_t alpha, DenseMatrix &C);
void Add(const BandMatrix &A, const DenseMatrix &B,
         real_t alpha, DenseMatrix &C);

/// C = alpha*A + beta*B
void Add(real_t alpha, const DenseMatrix &A,
         real_t beta,  const BandMatrix &B, DenseMatrix &C);
void Add(real_t alpha, const BandMatrix &A,
         real_t beta,  const DenseMatrix &B, DenseMatrix &C);

/** Class that can compute LU factorization of external data and perform various
    operations with the factored data. */
class BandLUFactors : public Factors
{
public:
   /// Row pivot indices, as returned by LAPACK (1-based).
   int *ipiv = nullptr;
   /// Base of the pivot indices in #ipiv.
   static constexpr int ipiv_base = 1;
   /// Bandwidth of the factored matrix; #data has 3*bw + 1 rows (LAPACK).
   int bw = 0;

   /** With this constructor, the (public) data and ipiv members should be set
       explicitly before calling class methods. */
   BandLUFactors(): Factors(nullptr) { }

   /// Use external (non-owned) factor data @a data_ and pivots @a ipiv_.
   BandLUFactors(real_t *data_, int *ipiv_) : Factors(data_), ipiv(ipiv_) { }

   /**
    * @brief Compute the LU factorization of the current matrix
    *
    * Factorize the current matrix of size (m x m) using LAPACK gbtrf
    *
    * @param [in] m size of the square matrix
    * @param [in] tol is unused -- present to match baseclass function signature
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
   /// Bandwidth of the factored matrix.
   int bandwidth = -1;
   /// The LU factors, owned.
   BandLUFactors * factors = nullptr;
   /// Whether factors->data and factors->ipiv are owned.
   bool own_data = false;
   /// Whether the factorization succeeded, see IsFactored().
   bool factored = false;

   /// Allocate #factors for an m x m matrix with bandwidth @a bw.
   void Init(int m, int bw);
public:
   /// Default constructor.
   BandMatrixInverse() { Init(0, 0); }

   /// Computes factorization of mat and stores its factors.
   /** Only the factors are stored, @a mat is not needed afterwards.*/
   BandMatrixInverse(const BandMatrix &mat);

   /// Same as above.
   BandMatrixInverse(const BandMatrix *mat) : BandMatrixInverse(*mat) { }

   /// Remove the copy constructor and assignment to prevent double frees.
   BandMatrixInverse(const BandMatrixInverse&) = delete;
   BandMatrixInverse& operator=(const BandMatrixInverse&) = delete;

   /// Get the bandwidth of the input matrix
   int GetBandWidth() const { return bandwidth; }

   /// Get the size of the inverse matrix
   int Size() const { return Width(); }

   /// Factor a new BandMatrix
   void Factor(const BandMatrix &mat);

   /** @brief Return true if the factorization is available and can be used.

       Returns false if no matrix is provided, or if the factorization failed
       because the matrix is singular. */
   bool IsFactored() const { return factored; }

   /// Set the BandMatrix to be factorized.
   /// Specified @a op operator needs to be a BandMatrix
   void SetOperator(const Operator &op) override;

   /// Matrix vector multiplication with the inverse of the band matrix.
   void Mult(const real_t *x, real_t *y) const;

   /// Matrix vector multiplication with the inverse of the band matrix.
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

   /// Compute the determinant of the original BandMatrix using the LU factors.
   real_t Det() const override { return factors->Det(width); }

   /// Destroys band inverse matrix.
   virtual ~BandMatrixInverse();
};



// Inline methods
inline real_t &BandMatrix::operator()(int i, int j)
{
   MFEM_ASSERT(data && i >= 0 && i < height
               && j >= 0 && j < width
               && j >= i - bandwidth && j <= i + bandwidth, "");
   return data[j - i + bandwidth + i*stride];
}

inline const real_t &BandMatrix::operator()(int i, int j) const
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
