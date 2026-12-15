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
#pragma once

#include "../config/config.hpp"
#include "../general/forall.hpp" // for UNROLL
#include "../linalg/dtensor.hpp"
#include "../linalg/tensor.hpp"

// Experimental helper functions for mfem::forall FEM kernels
// For the 2D functions, NBZ should be tied to '1' for now
namespace mfem::kernels::internal
{

/** @brief Registers of type @a T distributed over the threads of a kernel.

    @a TDims are the extents of the thread dimensions, in indexing order:
    typically two, (y, x), for kernels using a 2D tile of threads, or three,
    (z, y, x), for kernels using a 3D block of threads.
     - On GPU, each thread owns exactly one @a T: the thread dimensions
       collapse to a single value and their indices are ignored (the thread
       ids are the indices).
     - On CPU, all thread dimensions are stored in full, as a nested array.

    Entries are accessed with chained operator[], or with operator() taking the
    thread indices followed by the indices of @a T, if any. All extents must be
    positive.

    @warning The size and layout of these types differ between the host and
    the device compilation passes of the same translation unit. Objects of
    these types must only be used as local variables inside a kernel body (or
    in host-only code): they must not be kernel arguments, captured by a
    forall lambda, or stored in memory that is visible to both host and
    device. */
template <typename T, int... TDims> struct thread_regs;

/// One thread dimension
template <typename T, int N0>
struct thread_regs<T, N0>
{
   static_assert(N0 > 0, "thread_regs: dimensions must be positive");

#ifdef MFEM_DEVICE_COMPILE
   T value;

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   T &at(int) { return value; }

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   const T &at(int) const { return value; }
#else
   T values[N0];

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   T &at(int i) { return values[i]; }

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   const T &at(int i) const { return values[i]; }
#endif

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   T &operator[](int i) { return at(i); }

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   const T &operator[](int i) const { return at(i); }

   template <typename... index_types>
   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   decltype(auto) operator()(int i, index_types... is)
   {
      if constexpr (sizeof...(is) == 0) { return (at(i)); }
      else { return at(i)(is...); }
   }

   template <typename... index_types>
   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   decltype(auto) operator()(int i, index_types... is) const
   {
      if constexpr (sizeof...(is) == 0) { return (at(i)); }
      else { return at(i)(is...); }
   }
};

/// Two or more thread dimensions
template <typename T, int N0, int N1, int... Ns>
struct thread_regs<T, N0, N1, Ns...>
{
   static_assert(N0 > 0, "thread_regs: dimensions must be positive");
   using sub_type = thread_regs<T, N1, Ns...>;

#ifdef MFEM_DEVICE_COMPILE
   sub_type value;

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   sub_type &at(int) { return value; }

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   const sub_type &at(int) const { return value; }
#else
   sub_type values[N0];

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   sub_type &at(int i) { return values[i]; }

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   const sub_type &at(int i) const { return values[i]; }
#endif

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   sub_type &operator[](int i) { return at(i); }

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   const sub_type &operator[](int i) const { return at(i); }

   template <typename... index_types>
   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   decltype(auto) operator()(int i, int i1, index_types... is)
   { return at(i)(i1, is...); }

   template <typename... index_types>
   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   decltype(auto) operator()(int i, int i1, index_types... is) const
   { return at(i)(i1, is...); }
};

/** @brief Tensor of registers with trailing thread dimensions.

    The last two dimensions are the (y, x) thread dimensions, see thread_regs;
    the leading ones, if any, are component dimensions stored in full. Entries
    are accessed with chained operator[] or with a full list of indices in
    operator(). All dimensions must be positive and the rank must be at least
    2. The @warning of thread_regs about host/device layout applies. */
template <int... Dims>
struct regs
{
   static_assert(sizeof...(Dims) >= 2, "regs: the rank must be at least 2");
};

/// 2D tile of registers mapped onto the (y, x) threads of a kernel
template <int N0, int N1>
struct regs<N0, N1> : thread_regs<real_t, N0, N1> { };

/// Tensor of registers of rank > 2: array of tensors of registers of rank - 1
template <int N0, int N1, int N2, int... Ns>
struct regs<N0, N1, N2, Ns...>
{
   static_assert(N0 > 0, "regs: dimensions must be positive");

   using sub_type = regs<N1, N2, Ns...>;

   sub_type values[N0];

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   sub_type &operator[](int i) { return values[i]; }

   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   const sub_type &operator[](int i) const { return values[i]; }

   template <typename... index_types>
   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   real_t &operator()(int i0, index_types... is)
   {
      static_assert(sizeof...(is) == 2 + sizeof...(Ns),
                    "regs: invalid number of indices!");
      return values[i0](is...);
   }

   template <typename... index_types>
   MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   const real_t &operator()(int i0, index_types... is) const
   {
      static_assert(sizeof...(is) == 2 + sizeof...(Ns),
                    "regs: invalid number of indices!");
      return values[i0](is...);
   }
};

// Types for tensors mapped to registers
//  - N is the number of threads in each of the x and y dimensions
//  - N should not be greater than 32, to have a maximum of 1024 threads
//  - the prefix gives the value at each point of the grid: s = scalar,
//    v = vector of size VDIM, m = VDIM x DIM matrix,
//    t = VDIM x DIM x DIM tensor
// The last two dimensions are the thread dimensions, see regs above.
template <int N>
using s_regs2d_t = regs<N, N>;

template <int VDIM, int N>
using v_regs2d_t = regs<VDIM, N, N>;

template <int VDIM, int DIM, int N>
using m_regs2d_t = regs<VDIM, DIM, N, N>;

template <int VDIM, int DIM, int N>
using t_regs2d_t = regs<VDIM, DIM, DIM, N, N>;

template <int N>
using s_regs3d_t = regs<N, N, N>;

template <int VDIM, int N>
using v_regs3d_t = regs<VDIM, N, N, N>;

template <int VDIM, int DIM, int N>
using m_regs3d_t = regs<VDIM, DIM, N, N, N>;

template <int VDIM, int DIM, int N>
using t_regs3d_t = regs<VDIM, DIM, DIM, N, N, N>;

/// @deprecated Use m_regs2d_t instead.
template <int VDIM, int DIM, int N>
using vd_regs2d_t [[deprecated("use m_regs2d_t")]] = m_regs2d_t<VDIM, DIM, N>;

/// @deprecated Use m_regs3d_t instead.
template <int VDIM, int DIM, int N>
using vd_regs3d_t [[deprecated("use m_regs3d_t")]] = m_regs3d_t<VDIM, DIM, N>;

// Types for tensors mapped to registers with leading thread dimensions, used
// by the dFEM kernels: the x, (y, x) or (z, y, x) thread indices come first
// and are followed by the component indices of the tensor held by each
// thread, e.g. reg[qz][qy][qx][c] or reg(qz, qy, qx, c). In 3D, all three
// thread dimensions are collapsed on GPU, matching kernels using a 3D block
// of threads. The suffix gives the value at each point of the grid: v =
// vector of size DIM, m = VDIM x DIM matrix, t = VDIM x DIM x DIM tensor.
template <int DIM, int N>
using regs1d_v_t = thread_regs<mfem::future::tensor<real_t, DIM>, N>;

template <int VDIM, int DIM, int N>
using regs1d_m_t = thread_regs<mfem::future::tensor<real_t, VDIM, DIM>, N>;

template <int DIM, int N>
using regs2d_v_t = thread_regs<mfem::future::tensor<real_t, DIM>, N, N>;

template <int VDIM, int DIM, int N>
using regs2d_m_t = thread_regs<mfem::future::tensor<real_t, VDIM, DIM>, N, N>;

template <int VDIM, int DIM, int N>
using regs2d_t_t =
   thread_regs<mfem::future::tensor<real_t, VDIM, DIM, DIM>, N, N>;

template <int DIM, int N>
using regs3d_v_t = thread_regs<mfem::future::tensor<real_t, DIM>, N, N, N>;

template <int VDIM, int DIM, int N>
using regs3d_m_t =
   thread_regs<mfem::future::tensor<real_t, VDIM, DIM>, N, N, N>;

template <int VDIM, int DIM, int N>
using regs3d_t_t =
   thread_regs<mfem::future::tensor<real_t, VDIM, DIM, DIM>, N, N, N>;

#ifdef MFEM_DEVICE_COMPILE
// on GPU, SetMaxOf is a no-op, for minimal register usage
constexpr int SetMaxOf(int n) { return n; }
#else
// on CPU, get next multiple of 4, allowing better alignments
template <int N>
constexpr int NextMultipleOf(int n)
{
   static_assert(N > 0 && (N & (N - 1)) == 0, "N must be a power of 2");
   return (n + (N - 1)) & ~(N - 1);
}
constexpr int SetMaxOf(int n) { return NextMultipleOf<4>(n); }
#endif // MFEM_DEVICE_COMPILE

/// Load 2D matrix into shared memory
template <int MQ1, bool TRANSPOSE = false>
inline MFEM_HOST_DEVICE void LoadMatrix(const int d1d, const int q1d,
                                        const real_t *M, real_t (*sm)[MQ1])
{
   if (MFEM_THREAD_ID(z) == 0)
   {
      // not DIRECT on y: 1D kernels run with a single y-thread
      MFEM_FOREACH_THREAD(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            if constexpr (TRANSPOSE)
            {
               sm[dy][qx] = M[qx * d1d + dy];
            }
            else
            {
               sm[dy][qx] = M[dy * q1d + qx];
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load 2D input VDIM*DIM vector into given register tensor, specific component
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs2d(const int e, const int d1d, const int c,
                                        const DeviceTensor<4, const real_t> &X,
                                        m_regs2d_t<VDIM, DIM, MQ1> &Y)
{
   for (int d = 0; d < DIM; d++)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            Y[c][d][dy][dx] = X(dx, dy, c, e);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load 2D input VDIM*DIM vector into given register tensor
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs2d(const int e, const int d1d,
                                        const DeviceTensor<4, const real_t> &X,
                                        m_regs2d_t<VDIM, DIM, MQ1> &Y)
{
   for (int c = 0; c < VDIM; ++c) { LoadDofs2d(e, d1d, c, X, Y); }
}

/// Load 2D input VDIM vector into given register tensor
template <int VDIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs2d(const int e, const int d1d,
                                        const DeviceTensor<4, const real_t> &X,
                                        v_regs2d_t<VDIM, MQ1> &Y)
{
   for (int c = 0; c < VDIM; ++c)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            Y[c][dy][dx] = X(dx, dy, c, e);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load 2D input VDIM vector into given register tensor
/// Version with 3(max DIM) + 1(VDIM) + 1(number of elements)
template <int VDIM, int MQ1 = 0>
inline MFEM_HOST_DEVICE void LoadDofs2d(const int e, const int d1d,
                                        const DeviceTensor<5, const real_t> &X,
                                        v_regs2d_t<VDIM, MQ1> &Y)
{
   for (int c = 0; c < VDIM; ++c)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            Y[c][dy][dx] = X(dx, dy, 0, c, e);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load 2D input VDIM vector into given register tensor
/// Version with 3(max DIM) + 1(VDIM) + 1(number of elements)
template <int VDIM, int SDIM, int MQ1 = 0>
inline MFEM_HOST_DEVICE void LoadDofs2d(const int e, const int d1d,
                                        const DeviceTensor<5, const real_t> &X,
                                        m_regs2d_t<VDIM, SDIM, MQ1> &Y)
{
   for (int c = 0; c < VDIM; ++c)
   {
      for (int dd = 0; dd < SDIM; ++dd)
      {
         MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
         {
            MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
            {
               Y[c][dd][dy][dx] = X(dx, dy, 0, c, e);
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load component @a c of a 2D input VDIM vector into a scalar register tensor
/// Version with 3(max DIM) + 1(VDIM) + 1(number of elements)
template <int MQ1 = 0>
inline MFEM_HOST_DEVICE void LoadDofs2d(const int e, const int d1d, const int c,
                                        const DeviceTensor<5, const real_t> &X,
                                        s_regs2d_t<MQ1> &Y)
{
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
      {
         Y[dy][dx] = X(dx, dy, 0, c, e);
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load 2D input scalar into given register tensor
template <int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs2d(const int e, const int d1d,
                                        const DeviceTensor<3, const real_t> &X,
                                        s_regs2d_t<MQ1> &Y)
{
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
      {
         Y[dy][dx] = X(dx, dy, e);
      }
   }
   MFEM_SYNC_THREAD;
}

/// Write 2D vector into given device tensor, with read (i) write (j) indices
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteDofs2d(const int e, const int d1d,
                                         const int i, const int j,
                                         m_regs2d_t<VDIM, DIM, MQ1> &X,
                                         const DeviceTensor<4, real_t> &Y)
{
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
      {
         real_t y = 0.0;
         for (int d = 0; d < DIM; d++) { y += X(i, d, dy, dx); }
         Y(dx, dy, j, e) += y;
      }
   }
   MFEM_SYNC_THREAD;
}

/// Write 2D VDIM*DIM vector into given device tensor
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteDofs2d(const int e, const int d1d,
                                         m_regs2d_t<VDIM, DIM, MQ1> &X,
                                         const DeviceTensor<4, real_t> &Y)
{
   for (int c = 0; c < VDIM; ++c) { WriteDofs2d(e, d1d, c, c, X, Y); }
}

/// Write 2D VDIM vector into given device tensor
template <int VDIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteDofs2d(const int e, const int d1d,
                                         v_regs2d_t<VDIM, MQ1> &X,
                                         const DeviceTensor<4, real_t> &Y)
{
   for (int c = 0; c < VDIM; ++c)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            Y(dx, dy, c, e) += X(c, dy, dx);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Write 2D scalar into given device tensor
/// Version with 3(max DIM) + 1(VDIM) + 1(number of elements)
template <int VDIM, int MQ1 = 0>
inline MFEM_HOST_DEVICE void WriteDofs2d(const int e, const int d1d,
                                         v_regs2d_t<VDIM, MQ1> &X,
                                         const DeviceTensor<5, real_t> &Y)
{
   for (int c = 0; c < VDIM; ++c)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            Y(dx, dy, 0, c, e) += X[c][dy][dx];
         }
      }
   }
   MFEM_SYNC_THREAD;
}


/// Write one 2D vector component into given device tensor,
/// into the five-dimensional element layout.
template <int VDIM, int DIM, int MQ1 = 0>
inline MFEM_HOST_DEVICE void WriteDofs2d(const int e, const int d1d,
                                         const int i, const int j,
                                         m_regs2d_t<VDIM, DIM, MQ1> &X,
                                         const DeviceTensor<5, real_t> &Y)
{
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
      {
         real_t value = 0.0;
         for (int d = 0; d < DIM; ++d) { value += X(i, d, dy, dx); }
         Y(dx, dy, 0, j, e) += value;
      }
   }
   MFEM_SYNC_THREAD;
}

/// Write 2D VDIM vector into given device tensor
/// Version with 3(max DIM) + 1(VDIM) + 1(number of elements)
template <int VDIM, int DIM, int MQ1 = 0>
inline MFEM_HOST_DEVICE void WriteDofs2d(const int e, const int d1d,
                                         m_regs2d_t<VDIM, DIM, MQ1> &X,
                                         const DeviceTensor<5, real_t> &Y)
{
   for (int c = 0; c < VDIM; ++c)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            real_t y = 0.0;
            for (int dd = 0; dd < DIM; ++dd) { y += X[c][dd][dy][dx]; }
            Y(dx, dy, 0, c, e) += y;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load 3D input VDIM*DIM vector into given register tensor, specific component
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs3d(const int e, const int d1d, const int c,
                                        const DeviceTensor<5, const real_t> &X,
                                        m_regs3d_t<VDIM, DIM, MQ1> &Y)
{
   for (int d = 0; d < DIM; d++)
   {
      for (int dz = 0; dz < d1d; ++dz)
      {
         MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
         {
            MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
            {
               Y[c][d][dz][dy][dx] = X(dx, dy, dz, c, e);
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load 3D input VDIM*DIM vector into given register tensor
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs3d(const int e, const int d1d,
                                        const DeviceTensor<5, const real_t> &X,
                                        m_regs3d_t<VDIM, DIM, MQ1> &Y)
{
   for (int c = 0; c < VDIM; ++c) { LoadDofs3d(e, d1d, c, X, Y); }
}

/// Load 3D input VDIM vector into given register tensor
template <int VDIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs3d(const int e, const int d1d,
                                        const DeviceTensor<5, const real_t> &X,
                                        v_regs3d_t<VDIM, MQ1> &Y)
{
   for (int c = 0; c < VDIM; ++c)
   {
      for (int dz = 0; dz < d1d; ++dz)
      {
         MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
         {
            MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
            {
               Y[c][dz][dy][dx] = X(dx,dy,dz,c,e);
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load component @a c of a 3D input VDIM vector into a scalar register tensor
/// Version with 3(max DIM) + 1(VDIM) + 1(number of elements)
template <int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs3d(const int e, const int d1d, const int c,
                                        const DeviceTensor<5, const real_t> &X,
                                        s_regs3d_t<MQ1> &Y)
{
   for (int dz = 0; dz < d1d; ++dz)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            Y[dz][dy][dx] = X(dx, dy, dz, c, e);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load 3D input scalar into given register tensor
template <int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs3d(const int e, const int d1d,
                                        const DeviceTensor<4, const real_t> &X,
                                        s_regs3d_t<MQ1> &Y)
{
   for (int dz = 0; dz < d1d; ++dz)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            Y[dz][dy][dx] = X(dx,dy,dz,e);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Write 3D scalar into given device tensor, with read (i) write (j) indices
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteDofs3d(const int e, const int d1d,
                                         const int i, const int j,
                                         m_regs3d_t<VDIM, DIM, MQ1> &X,
                                         const DeviceTensor<5, real_t> &Y)
{
   for (int dz = 0; dz < d1d; ++dz)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            real_t value = 0.0;
            for (int d = 0; d < DIM; d++) { value += X(i, d, dz, dy, dx); }
            Y(dx, dy, dz, j, e) += value;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Write 3D VDIM*DIM vector into given device tensor
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteDofs3d(const int e, const int d1d,
                                         m_regs3d_t<VDIM, DIM, MQ1> &X,
                                         const DeviceTensor<5, real_t> &Y)
{
   for (int c = 0; c < VDIM; ++c) { WriteDofs3d(e, d1d, c, c, X, Y); }
}

/// Write 3D VDIM vector into given device tensor
template <int VDIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteDofs3d(const int e, const int d1d,
                                         v_regs3d_t<VDIM, MQ1> &X,
                                         const DeviceTensor<5, real_t> &Y)
{
   for (int c = 0; c < VDIM; ++c)
   {
      for (int dz = 0; dz < d1d; ++dz)
      {
         MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
         {
            MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
            {
               Y(dx, dy, dz, c, e) += X(c, dz, dy, dx);
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D scalar contraction, X direction
template <bool Transpose, int MQ1>
inline MFEM_HOST_DEVICE void ContractX2d(const int d1d, const int q1d,
                                         real_t (&smem)[MQ1][MQ1],
                                         const real_t (*B)[MQ1],
                                         const s_regs2d_t<MQ1> &X,
                                         s_regs2d_t<MQ1> &Y)
{
   MFEM_FOREACH_THREAD_DIRECT(y, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(x, x, (Transpose ? q1d : d1d))
      {
         smem[y][x] = X[y][x];
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD_DIRECT(y, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(x, x, (Transpose ? d1d : q1d))
      {
         real_t u = 0.0;
         for (int k = 0; k < (Transpose ? q1d : d1d); ++k)
         {
            u += (Transpose ? B[x][k] : B[k][x]) * smem[y][k];
         }
         Y[y][x] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D scalar contraction, Y direction
template <bool Transpose, int MQ1>
inline MFEM_HOST_DEVICE void ContractY2d(const int d1d, const int q1d,
                                         real_t (&smem)[MQ1][MQ1],
                                         const real_t (*B)[MQ1],
                                         const s_regs2d_t<MQ1> &X,
                                         s_regs2d_t<MQ1> &Y)
{
   MFEM_FOREACH_THREAD_DIRECT(y, y, (Transpose ? q1d : d1d))
   {
      MFEM_FOREACH_THREAD_DIRECT(x, x, q1d) { smem[y][x] = X[y][x]; }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD_DIRECT(y, y, (Transpose ? d1d : q1d))
   {
      MFEM_FOREACH_THREAD_DIRECT(x, x, q1d)
      {
         real_t u = 0.0;
         for (int k = 0; k < (Transpose ? q1d : d1d); ++k)
         {
            u += (Transpose ? B[y][k] : B[k][y]) * smem[k][x];
         }
         Y[y][x] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D scalar copy
template <int MQ1>
inline MFEM_HOST_DEVICE void Copy2d(const int q1d,
                                    s_regs2d_t<MQ1> &X,
                                    s_regs2d_t<MQ1> &Y)
{
   MFEM_FOREACH_THREAD_DIRECT(y, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(x, x, q1d) { Y[y][x] = X[y][x]; }
   }
   MFEM_SYNC_THREAD;
}

/// 3D scalar copy
template <int MQ1 = 0>
inline MFEM_HOST_DEVICE void Copy3d(const int n1d,
                                    s_regs3d_t<MQ1> &X,
                                    s_regs3d_t<MQ1> &Y)
{
   for (int z = 0; z < n1d; ++z)
   {
      MFEM_FOREACH_THREAD_DIRECT(y, y, n1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(x, x, n1d) { Y[z][y][x] = X[z][y][x]; }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D scalar contraction: X & Y directions, with additional copy
template <bool Transpose, int MQ1>
inline MFEM_HOST_DEVICE void Contract2d(const int d1d, const int q1d,
                                        real_t (&smem)[MQ1][MQ1],
                                        const real_t (*Bx)[MQ1],
                                        const real_t (*By)[MQ1],
                                        s_regs2d_t<MQ1> &X,
                                        s_regs2d_t<MQ1> &Y)
{
   if (!Transpose)
   {
      ContractX2d<false>(d1d, q1d, smem, Bx, X, Y);
      ContractY2d<false>(d1d, q1d, smem, By, Y, X);
      Copy2d(q1d, X, Y);
   }
   else
   {
      Copy2d(q1d, X, Y);
      ContractY2d<true>(d1d, q1d, smem, By, Y, X);
      ContractX2d<true>(d1d, q1d, smem, Bx, X, Y);
   }
}

/// 2D scalar evaluation
template <int MQ1, bool Transpose = false>
inline MFEM_HOST_DEVICE void Eval2d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    s_regs2d_t<MQ1> &X,
                                    s_regs2d_t<MQ1> &Y)
{
   Contract2d<Transpose, MQ1>(d1d, q1d, smem, B, B, X, Y);
}

/// 2D vector evaluation
template <int VDIM, int MQ1, bool Transpose = false>
inline MFEM_HOST_DEVICE void Eval2d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    v_regs2d_t<VDIM, MQ1> &X,
                                    v_regs2d_t<VDIM, MQ1> &Y)
{
   for (int c = 0; c < VDIM; c++)
   {
      Eval2d<MQ1, Transpose>(d1d, q1d, smem, B, X[c], Y[c]);
   }
}

/// 2D vector transposed evaluation
template <int VDIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose2d(const int d1d, const int q1d,
                                             real_t (&smem)[MQ1][MQ1],
                                             const real_t (*B)[MQ1],
                                             v_regs2d_t<VDIM, MQ1> &X,
                                             v_regs2d_t<VDIM, MQ1> &Y)
{
   Eval2d<VDIM, MQ1, true>(d1d, q1d, smem, B, X, Y);
}

/// 2D vector gradient, with component
template <int VDIM, int DIM, int MQ1, bool Transpose = false>
inline MFEM_HOST_DEVICE void Grad2d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    const real_t (*G)[MQ1],
                                    m_regs2d_t<VDIM, DIM, MQ1> &X,
                                    m_regs2d_t<VDIM, DIM, MQ1> &Y,
                                    const int c)
{

   for (int d = 0; d < DIM; d++)
   {
      const real_t (*Bx)[MQ1] = (d == 0) ? G : B;
      const real_t (*By)[MQ1] = (d == 1) ? G : B;
      Contract2d<Transpose>(d1d, q1d, smem, Bx, By, X[c][d], Y[c][d]);
   }

}

/// 2D vector gradient
template <int VDIM, int DIM, int MQ1, bool Transpose = false>
inline MFEM_HOST_DEVICE void Grad2d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    const real_t (*G)[MQ1],
                                    m_regs2d_t<VDIM, DIM, MQ1> &X,
                                    m_regs2d_t<VDIM, DIM, MQ1> &Y)
{
   for (int c = 0; c < VDIM; ++c)
   {
      Grad2d<VDIM, DIM, MQ1, Transpose>(d1d, q1d, smem, B, G, X, Y, c);
   }
}

/// 2D scalar-field gradient stored as a value register with SDIM components
template <int SDIM, int MQ1>
inline MFEM_HOST_DEVICE void Grad2d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    const real_t (*G)[MQ1],
                                    m_regs2d_t<1, SDIM, MQ1> &X,
                                    v_regs2d_t<SDIM, MQ1> &Y)
{
   m_regs2d_t<1, SDIM, MQ1> Z;
   Grad2d(d1d, q1d, smem, B, G, X, Z);
   MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         MFEM_UNROLL(SDIM)
         for (int d = 0; d < SDIM; ++d) { Y[d][qy][qx] = Z[0][d][qy][qx]; }
      }
   }
   MFEM_SYNC_THREAD;
}

/// @brief 1D matrix to contract with in direction @a d for the second
/// derivative with respect to reference directions @a i and @a j.
///
/// @n accumulates directions contributing to the Hessian, so that the correct matrix
/// is returned for the contraction:
///
/// dir = { B  n=0, G  n=1, H  n=2 }
template <int MQ1>
inline MFEM_HOST_DEVICE auto HessDir(const int i, const int j, const int d,
                                     const real_t (*B)[MQ1],
                                     const real_t (*G)[MQ1],
                                     const real_t (*H)[MQ1])
-> const real_t (*)[MQ1]
{
   const int n = (i == d) + (j == d);
   return (n == 2) ? H : ((n == 1) ? G : B);
}

/// @brief 2D scalar-field Hessian, stored as a DIM x DIM register block.
///
/// We assume:
/// - Hessian is symmetric, contract only upper-triangle and mirror rest
/// - As for gradient, Contract2d consumes its input so we need fresh copy in scratch
///   (just 2 scalar registers instead of DIM x DIM bank prefilled with copies of dofs)
///
/// @TODO:: this is a WIP. When moving to vector hessian we might need to use a packed storage
///         and discard the symmetric entries to save registers.
///         For now we just use a DIM x DIM register to keep the tensor structure
template <int DIM, int MQ1, bool Transpose = false>
inline MFEM_HOST_DEVICE void Hess2d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    const real_t (*G)[MQ1],
                                    const real_t (*H)[MQ1],
                                    s_regs2d_t<MQ1> &dofs,
                                    s_regs2d_t<MQ1> &scratch,
                                    m_regs2d_t<DIM, DIM, MQ1> &Y)
{
   // Contract upper triangle entries of the Hessian
   for (int i = 0; i < DIM; i++)
   {
      for (int j = i; j < DIM; j++)
      {
         Copy2d(d1d, dofs, scratch);
         Contract2d<Transpose>(d1d, q1d, smem,
                               HessDir(i, j, 0, B, G, H),
                               HessDir(i, j, 1, B, G, H),
                               scratch, Y[i][j]);
      }
   }

   // Copy symmetric entries to the lower triangle
   MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         for (int i = 1; i < DIM; i++)
         {
            for (int j = 0; j < i; j++) { Y[i][j][qy][qx] = Y[j][i][qy][qx]; }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D transposed Hessian used by HO
template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTranspose2d(
   const int d1d, const int q1d,
   real_t (&smem)[MQ1][MQ1],
   const real_t (*B)[MQ1],
   const real_t (*G)[MQ1],
   const real_t (*H)[MQ1],
   m_regs2d_t<DIM, DIM, MQ1> &X,
   m_regs2d_t<DIM, DIM, MQ1> &Y)
{
   constexpr bool Transpose = true;
   for (int i = 0; i < DIM; ++i)
   {
      for (int j = 0; j < DIM; ++j)
      {
         Contract2d<Transpose>(d1d, q1d, smem,
                               HessDir(i, j, 0, B, G, H),
                               HessDir(i, j, 1, B, G, H),
                               X[i][j], Y[i][j]);
      }
   }
}

/// 2D vector transposed gradient
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose2d(const int d1d, const int q1d,
                                             real_t (&smem)[MQ1][MQ1],
                                             const real_t (*B)[MQ1],
                                             const real_t (*G)[MQ1],
                                             m_regs2d_t<VDIM, DIM, MQ1> &X,
                                             m_regs2d_t<VDIM, DIM, MQ1> &Y)
{
   constexpr bool Transpose = true;
   Grad2d<VDIM, DIM, MQ1, Transpose>(d1d, q1d, smem, B, G, X, Y);
}

/// 2D scalar contraction, with component
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose2d(const int d1d, const int q1d,
                                             real_t (&smem)[MQ1][MQ1],
                                             const real_t (*B)[MQ1],
                                             const real_t (*G)[MQ1],
                                             m_regs2d_t<VDIM, DIM, MQ1> &X,
                                             m_regs2d_t<VDIM, DIM, MQ1> &Y,
                                             const int c)
{
   constexpr bool Transpose = true;
   Grad2d<VDIM, DIM, MQ1, Transpose>(d1d, q1d, smem, B, G, X, Y, c);
}

/// 2D scalar-field transposed gradient from a value register with SDIM components
template <int SDIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose2d(const int d1d, const int q1d,
                                             real_t (&smem)[MQ1][MQ1],
                                             const real_t (*B)[MQ1],
                                             const real_t (*G)[MQ1],
                                             v_regs2d_t<SDIM, MQ1> &X,
                                             m_regs2d_t<1, SDIM, MQ1> &Y)
{
   m_regs2d_t<1, SDIM, MQ1> Z;
   MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         MFEM_UNROLL(SDIM)
         for (int d = 0; d < SDIM; ++d) { Z[0][d][qy][qx] = X[d][qy][qx]; }
      }
   }
   MFEM_SYNC_THREAD;
   GradTranspose2d(d1d, q1d, smem, B, G, Z, Y);
}

/// 3D scalar contraction, X direction
template <bool Transpose, int MQ1>
inline MFEM_HOST_DEVICE void ContractX3d(const int d1d, const int q1d,
                                         real_t (&smem)[MQ1][MQ1],
                                         const real_t (*B)[MQ1],
                                         const s_regs3d_t<MQ1> &X,
                                         s_regs3d_t<MQ1> &Y)
{
   for (int z = 0; z < d1d; ++z)
   {
      MFEM_FOREACH_THREAD_DIRECT(y, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(x, x, (Transpose ? q1d : d1d))
         {
            smem[y][x] = X[z][y][x];
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD_DIRECT(y, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(x, x, (Transpose ? d1d : q1d))
         {
            real_t u = 0.0;
            for (int k = 0; k < (Transpose ? q1d : d1d); ++k)
            {
               u += (Transpose ? B[x][k] : B[k][x]) * smem[y][k];
            }
            Y[z][y][x] = u;
         }
      }
      MFEM_SYNC_THREAD;
   }
}

/// 3D scalar contraction, Y direction
template <bool Transpose, int MQ1>
inline MFEM_HOST_DEVICE void ContractY3d(const int d1d, const int q1d,
                                         real_t (&smem)[MQ1][MQ1],
                                         const real_t (*B)[MQ1],
                                         const s_regs3d_t<MQ1> &X,
                                         s_regs3d_t<MQ1> &Y)
{
   for (int z = 0; z < d1d; ++z)
   {
      MFEM_FOREACH_THREAD_DIRECT(y, y, (Transpose ? q1d : d1d))
      {
         MFEM_FOREACH_THREAD_DIRECT(x, x, q1d) { smem[y][x] = X[z][y][x]; }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD_DIRECT(y, y, (Transpose ? d1d : q1d))
      {
         MFEM_FOREACH_THREAD_DIRECT(x, x, q1d)
         {
            real_t u = 0.0;
            for (int k = 0; k < (Transpose ? q1d : d1d); ++k)
            {
               u += (Transpose ? B[y][k] : B[k][y]) * smem[k][x];
            }
            Y[z][y][x] = u;
         }
      }
      MFEM_SYNC_THREAD;
   }
}

/// 3D scalar contraction, Z direction
template <bool Transpose, int MQ1>
inline MFEM_HOST_DEVICE void ContractZ3d(const int d1d, const int q1d,
                                         const real_t (*B)[MQ1],
                                         const s_regs3d_t<MQ1> &X,
                                         s_regs3d_t<MQ1> &Y)
{
   for (int z = 0; z < (Transpose ? d1d : q1d); ++z)
   {
      MFEM_FOREACH_THREAD_DIRECT(y, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(x, x, q1d)
         {
            real_t u = 0.0;
            for (int k = 0; k < (Transpose ? q1d : d1d); ++k)
            {
               u += (Transpose ? B[z][k] : B[k][z]) * X[k][y][x];
            }
            Y[z][y][x] = u;
         }
      }
   }
}

/// 3D scalar contraction: X, Y & Z directions
template <bool Transpose, int MQ1>
inline MFEM_HOST_DEVICE void Contract3d(const int d1d, const int q1d,
                                        real_t (&smem)[MQ1][MQ1],
                                        const real_t (*Bx)[MQ1],
                                        const real_t (*By)[MQ1],
                                        const real_t (*Bz)[MQ1],
                                        s_regs3d_t<MQ1> &X,
                                        s_regs3d_t<MQ1> &Y)
{
   if (!Transpose)
   {
      ContractX3d<false>(d1d, q1d, smem, Bx, X, Y);
      ContractY3d<false>(d1d, q1d, smem, By, Y, X);
      ContractZ3d<false>(d1d, q1d,       Bz, X, Y);
   }
   else
   {
      ContractZ3d<true>(d1d, q1d,       Bz, X, Y);
      ContractY3d<true>(d1d, q1d, smem, By, Y, X);
      ContractX3d<true>(d1d, q1d, smem, Bx, X, Y);
   }
}

/// 3D scalar evaluation
template <int MQ1, bool Transpose = false>
inline MFEM_HOST_DEVICE void Eval3d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    s_regs3d_t<MQ1> &X,
                                    s_regs3d_t<MQ1> &Y)
{
   Contract3d<Transpose>(d1d, q1d, smem, B, B, B, X, Y);
}

/// 3D vector evaluation
template <int VDIM, int MQ1, bool Transpose = false>
inline MFEM_HOST_DEVICE void Eval3d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    v_regs3d_t<VDIM, MQ1> &X,
                                    v_regs3d_t<VDIM, MQ1> &Y)
{
   for (int c = 0; c < VDIM; c++)
   {
      Eval3d<MQ1, Transpose>(d1d, q1d, smem, B, X[c], Y[c]);
   }
}

/// 3D vector transposed evaluation
template <int VDIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose3d(const int d1d, const int q1d,
                                             real_t (&smem)[MQ1][MQ1],
                                             const real_t (*B)[MQ1],
                                             v_regs3d_t<VDIM, MQ1> &X,
                                             v_regs3d_t<VDIM, MQ1> &Y)
{
   Eval3d<VDIM, MQ1, true>(d1d, q1d, smem, B, X, Y);
}

/// 3D vector gradient, with component
template <int VDIM, int DIM, int MQ1, bool Transpose = false>
inline MFEM_HOST_DEVICE void Grad3d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    const real_t (*G)[MQ1],
                                    m_regs3d_t<VDIM, DIM, MQ1> &X,
                                    m_regs3d_t<VDIM, DIM, MQ1> &Y,
                                    const int c)
{
   for (int d = 0; d < DIM; d++)
   {
      const real_t (*Bx)[MQ1] = (d == 0) ? G : B;
      const real_t (*By)[MQ1] = (d == 1) ? G : B;
      const real_t (*Bz)[MQ1] = (d == 2) ? G : B;
      Contract3d<Transpose>(d1d, q1d, smem, Bx, By, Bz, X[c][d], Y[c][d]);
   }
}

/// 3D vector gradient
template <int VDIM, int DIM, int MQ1, bool Transpose = false>
inline MFEM_HOST_DEVICE void Grad3d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    const real_t (*G)[MQ1],
                                    m_regs3d_t<VDIM, DIM, MQ1> &X,
                                    m_regs3d_t<VDIM, DIM, MQ1> &Y)
{
   for (int c = 0; c < VDIM; c++)
   {
      Grad3d<VDIM, DIM, MQ1, Transpose>(d1d, q1d, smem, B, G, X, Y, c);
   }
}

/// @brief 3D scalar-field Hessian, stored as a DIM x DIM register block.
///
/// Same assumptions as Hess2d apply, see above...
template <int DIM, int MQ1, bool Transpose = false>
inline MFEM_HOST_DEVICE void Hess3d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    const real_t (*G)[MQ1],
                                    const real_t (*H)[MQ1],
                                    s_regs3d_t<MQ1> &dofs,
                                    s_regs3d_t<MQ1> &scratch,
                                    m_regs3d_t<DIM, DIM, MQ1> &Y)
{
   /// Contract upper triangle entries of the Hessian
   for (int i = 0; i < DIM; i++)
   {
      for (int j = i; j < DIM; j++)
      {
         Copy3d(d1d, dofs, scratch);
         Contract3d<Transpose>(d1d, q1d, smem,
                               HessDir(i, j, 0, B, G, H),
                               HessDir(i, j, 1, B, G, H),
                               HessDir(i, j, 2, B, G, H),
                               scratch, Y[i][j]);
      }
   }

   /// Copy symmetric entries to the lower triangle
   MFEM_FOREACH_THREAD(qz, z, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            for (int i = 1; i < DIM; i++)
            {
               for (int j = 0; j < i; j++)
               {
                  Y[i][j][qz][qy][qx] = Y[j][i][qz][qy][qx];
               }
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D transposed Hessian, used by HO
template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTranspose3d(
   const int d1d, const int q1d,
   real_t (&smem)[MQ1][MQ1],
   const real_t (*B)[MQ1],
   const real_t (*G)[MQ1],
   const real_t (*H)[MQ1],
   m_regs3d_t<DIM, DIM, MQ1> &X,
   m_regs3d_t<DIM, DIM, MQ1> &Y)
{
   constexpr bool Transpose = true;
   for (int i = 0; i < DIM; ++i)
   {
      for (int j = 0; j < DIM; ++j)
      {
         Contract3d<Transpose>(d1d, q1d, smem,
                               HessDir(i, j, 0, B, G, H),
                               HessDir(i, j, 1, B, G, H),
                               HessDir(i, j, 2, B, G, H),
                               X[i][j], Y[i][j]);
      }
   }
}

/// 3D scalar-field gradient stored as a value register with SDIM components
template <int SDIM, int MQ1>
inline MFEM_HOST_DEVICE void Grad3d(const int d1d, const int q1d,
                                    real_t (&smem)[MQ1][MQ1],
                                    const real_t (*B)[MQ1],
                                    const real_t (*G)[MQ1],
                                    m_regs3d_t<1, SDIM, MQ1> &X,
                                    v_regs3d_t<SDIM, MQ1> &Y)
{
   m_regs3d_t<1, SDIM, MQ1> Z;
   Grad3d(d1d, q1d, smem, B, G, X, Z);
   MFEM_FOREACH_THREAD(qz, z, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            MFEM_UNROLL(SDIM)
            for (int d = 0; d < SDIM; ++d)
            {
               Y[d][qz][qy][qx] = Z[0][d][qz][qy][qx];
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D vector transposed gradient
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose3d(const int d1d, const int q1d,
                                             real_t (&smem)[MQ1][MQ1],
                                             const real_t (*B)[MQ1],
                                             const real_t (*G)[MQ1],
                                             m_regs3d_t<VDIM, DIM, MQ1> &X,
                                             m_regs3d_t<VDIM, DIM, MQ1> &Y)
{
   Grad3d<VDIM, DIM, MQ1, true>(d1d, q1d, smem, B, G, X, Y);
}

/// 3D vector transposed gradient, with component
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose3d(const int d1d, const int q1d,
                                             real_t (&smem)[MQ1][MQ1],
                                             const real_t (*B)[MQ1],
                                             const real_t (*G)[MQ1],
                                             m_regs3d_t<VDIM, DIM, MQ1> &X,
                                             m_regs3d_t<VDIM, DIM, MQ1> &Y,
                                             const int c)
{
   Grad3d<VDIM, DIM, MQ1, true>(d1d, q1d, smem, B, G, X, Y, c);
}

/// 3D scalar-field transposed gradient from a value register with SDIM components
template <int SDIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose3d(const int d1d, const int q1d,
                                             real_t (&smem)[MQ1][MQ1],
                                             const real_t (*B)[MQ1],
                                             const real_t (*G)[MQ1],
                                             v_regs3d_t<SDIM, MQ1> &X,
                                             m_regs3d_t<1, SDIM, MQ1> &Y)
{
   m_regs3d_t<1, SDIM, MQ1> Z;
   MFEM_FOREACH_THREAD(qz, z, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            MFEM_UNROLL(SDIM)
            for (int d = 0; d < SDIM; ++d)
            {
               Z[0][d][qz][qy][qx] = X[d][qz][qy][qx];
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
   GradTranspose3d(d1d, q1d, smem, B, G, Z, Y);
}


///////////////////////////////////////////////////////////////////////////////
/// 1D kernels
/// One x-thread per dof or quadrature point of a single element. Callers may
/// batch several elements per block along z, each with its own shared slot
/// (see lo_ker_backend::BATCH in fem/dfem/backends/local_qf/kernels_lo.hpp).
/// Eval1d and EvalTranspose1d also apply G for the gradient of a scalar field.

template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs1d(const int e, const int d1d, const int c,
                                        const DeviceTensor<5, const real_t> &XE,
                                        real_t (&sm)[MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d) { sm[dx][0] = XE(dx, 0, 0, c, e); }
   MFEM_SYNC_THREAD;
}

template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void Eval1d(const int d1d, const int q1d,
                                    const real_t (*B)[MQ1],
                                    const real_t (&sm)[MQ1][DIM],
                                    regs1d_v_t<1,MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
   {
      real_t u = 0.0;
      MFEM_UNROLL(MQ1)
      for (int dx = 0; dx < d1d; ++dx) { u = std::fma(B[dx][qx], sm[dx][0], u); }
      reg[qx][0] = u;
   }
   MFEM_SYNC_THREAD;
}

template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGrad1d(const int d1d, const int q1d,
                                          const int c,
                                          const real_t (*G)[MQ1],
                                          const real_t (&sm)[MQ1][DIM],
                                          regs1d_m_t<VDIM, DIM, MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
   {
      real_t u = 0.0;
      MFEM_UNROLL(MQ1)
      for (int dx = 0; dx < d1d; ++dx) { u = std::fma(G[dx][qx], sm[dx][0], u); }
      reg[qx][c][0] = u;
   }
   MFEM_SYNC_THREAD;
}

template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose1d(const int d1d, const int q1d,
                                             const real_t (*B)[MQ1],
                                             regs1d_v_t<1,MQ1> &reg,
                                             real_t (&sm)[MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d) { sm[qx][0] = reg[qx][0]; }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
   {
      real_t u = 0.0;
      MFEM_UNROLL(MQ1)
      for (int qx = 0; qx < q1d; ++qx) { u = std::fma(B[dx][qx], sm[qx][0], u); }
      reg[dx][0] = u;
   }
   MFEM_SYNC_THREAD;
}

template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGradTranspose1d(
   const int d1d, const int q1d, const int c,
   const real_t (*G)[MQ1],
   regs1d_m_t<VDIM, DIM, MQ1> &reg,
   real_t (&sm)[MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d) { sm[qx][0] = reg[qx][c][0]; }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
   {
      real_t u = 0.0;
      MFEM_UNROLL(MQ1)
      for (int qx = 0; qx < q1d; ++qx) { u = std::fma(G[dx][qx], sm[qx][0], u); }
      reg[dx][c][0] = u;
   }
   MFEM_SYNC_THREAD;
}

template<int MQ1>
inline MFEM_HOST_DEVICE void WriteEvalDofs1d(const int d1d,
                                             const int c, const int e,
                                             regs1d_v_t<1,MQ1> &reg,
                                             const DeviceTensor<5, real_t> &YE)
{
   MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d) { YE(dx, 0, 0, c, e) += reg[dx][0]; }
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteGradDofs1d(const int d1d,
                                             const int c, const int e,
                                             regs1d_m_t<VDIM, DIM, MQ1> &reg,
                                             const DeviceTensor<5, real_t> &YE)
{
   MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d) { YE(dx, 0, 0, c, e) += reg[dx][c][0]; }
}

///////////////////////////////////////////////////////////////////////////////
/// Low-order 2D kernels
template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs2d(const int e, const int d1d,
                                        const DeviceTensor<5, const real_t> &XE,
                                        real_t (&sm)[MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         MFEM_UNROLL(DIM)
         for (int c = 0; c < DIM; ++c)
         {
            sm[dy][dx][c] = XE(dx, dy, 0, c, e);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs2d(const int e, const int d1d, const int c,
                                        const DeviceTensor<5, const real_t> &XE,
                                        real_t (&sm)[MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         sm[dy][dx][0] = XE(dx, dy, 0, c, e);
      }
   }
   MFEM_SYNC_THREAD;
}

template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs2d(const int e, const int d1d,
                                        const DeviceTensor<5, const real_t> &XE,
                                        real_t (&sm)[MQ1][MQ1][DIM])
{
   if constexpr (VDIM == 1)
   {
      LoadDofs2d(e, d1d, 0, XE, sm);
   }
   else
   {
      LoadDofs2d(e, d1d, XE, sm);
   }
}

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalX2d(const int d1d, const int q1d,
                                     const real_t (*B)[MQ1],
                                     const real_t (&sm0)[MQ1][MQ1][DIM],
                                     real_t (&sm1)[MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int dx = 0; dx < d1d; ++dx)
         {
            u = std::fma(B[dx][qx], sm0[dy][dx][0], u);
         }
         sm1[dy][qx][0] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalY2d(const int d1d, const int q1d,
                                     const real_t (*B)[MQ1],
                                     const real_t (&sm1)[MQ1][MQ1][DIM],
                                     regs2d_v_t<1,MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int dy = 0; dy < d1d; ++dy)
         {
            u = std::fma(B[dy][qy], sm1[dy][qx][0], u);
         }
         reg[qy][qx][0] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void Eval2d(const int d1d, const int q1d,
                                    const real_t (*B)[MQ1],
                                    real_t (&sm0)[MQ1][MQ1][DIM],
                                    real_t (&sm1)[MQ1][MQ1][DIM],
                                    regs2d_v_t<1,MQ1> &reg)
{
   EvalX2d<DIM, MQ1>(d1d, q1d, B, sm0, sm1);
   EvalY2d<DIM, MQ1>(d1d, q1d, B, sm1, reg);
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalX2d(const int d1d, const int q1d,
                                     const real_t (*B)[MQ1],
                                     const real_t (&sm0)[MQ1][MQ1][DIM],
                                     real_t (&sm1)[MQ1][MQ1][DIM],
                                     regs2d_v_t<VDIM,MQ1> &)
{
   constexpr int NCOMP = (VDIM < DIM) ? VDIM : DIM;
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         MFEM_UNROLL(NCOMP)
         for (int c = 0; c < NCOMP; ++c)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dx = 0; dx < d1d; ++dx)
            {
               u = std::fma(B[dx][qx], sm0[dy][dx][c], u);
            }
            sm1[dy][qx][c] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalY2d(const int d1d, const int q1d,
                                     const real_t (*B)[MQ1],
                                     const real_t (&sm1)[MQ1][MQ1][DIM],
                                     regs2d_v_t<VDIM,MQ1> &reg)
{
   constexpr int NCOMP = (VDIM < DIM) ? VDIM : DIM;
   MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         MFEM_UNROLL(NCOMP)
         for (int c = 0; c < NCOMP; ++c)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dy = 0; dy < d1d; ++dy)
            {
               u = std::fma(B[dy][qy], sm1[dy][qx][c], u);
            }
            reg[qy][qx][c] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void Eval2d(const int d1d, const int q1d,
                                    const real_t (*B)[MQ1],
                                    real_t (&sm0)[MQ1][MQ1][DIM],
                                    real_t (&sm1)[MQ1][MQ1][DIM],
                                    regs2d_v_t<VDIM,MQ1> &reg)
{
   EvalX2d<VDIM, DIM, MQ1>(d1d, q1d, B, sm0, sm1, reg);
   EvalY2d<VDIM, DIM, MQ1>(d1d, q1d, B, sm1, reg);
}

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradX2d(const int d1d, const int q1d,
                                     const real_t (*B)[MQ1],
                                     const real_t (*G)[MQ1],
                                     const real_t (&sm0)[MQ1][MQ1][DIM],
                                     real_t (&sm1)[MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         real_t u = 0.0, v = 0.0;
         MFEM_UNROLL(MQ1)
         for (int dx = 0; dx < d1d; ++dx)
         {
            const auto x = sm0[dy][dx][0];
            u = std::fma(B[dx][qx], x, u);
            v = std::fma(G[dx][qx], x, v);
         }
         sm1[dy][qx][0] = u;
         sm1[dy][qx][1] = v;
      }
   }
   MFEM_SYNC_THREAD;
}

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradY2d(const int d1d, const int q1d,
                                     const real_t (*B)[MQ1],
                                     const real_t (*G)[MQ1],
                                     const real_t (&sm1)[MQ1][MQ1][DIM],
                                     regs2d_v_t<DIM,MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         real_t u = 0.0, v = 0.0;
         MFEM_UNROLL(MQ1)
         for (int dy = 0; dy < d1d; ++dy)
         {
            u = std::fma(sm1[dy][qx][1], B[dy][qy], u);
            v = std::fma(sm1[dy][qx][0], G[dy][qy], v);
         }
         reg[qy][qx][0] = u;
         reg[qy][qx][1] = v;
      }
   }
   MFEM_SYNC_THREAD;
}

template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void Grad2d(const int d1d, const int q1d,
                                    const real_t (*B)[MQ1],
                                    const real_t (*G)[MQ1],
                                    real_t (&sm0)[MQ1][MQ1][DIM],
                                    real_t (&sm1)[MQ1][MQ1][DIM],
                                    regs2d_v_t<DIM,MQ1> &reg)
{
   GradX2d<DIM, MQ1>(d1d, q1d, B, G, sm0, sm1);
   GradY2d<DIM, MQ1>(d1d, q1d, B, G, sm1, reg);
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGradY2d(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1],
   const real_t (*G)[MQ1],
   const real_t (&sm1)[MQ1][MQ1][DIM],
   regs2d_m_t<VDIM, DIM, MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         real_t u[2] = {0.0, 0.0};
         MFEM_UNROLL(MQ1)
         for (int dy = 0; dy < d1d; ++dy)
         {
            u[0] = std::fma(sm1[dy][qx][1], B[dy][qy], u[0]);
            u[1] = std::fma(sm1[dy][qx][0], G[dy][qy], u[1]);
         }
         reg[qy][qx][c][0] = u[0];
         reg[qy][qx][c][1] = u[1];
      }
   }
   MFEM_SYNC_THREAD;
}

template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGrad2d(const int d1d, const int q1d,
                                          const int c,
                                          const real_t (*B)[MQ1],
                                          const real_t (*G)[MQ1],
                                          real_t (&sm0)[MQ1][MQ1][DIM],
                                          real_t (&sm1)[MQ1][MQ1][DIM],
                                          regs2d_m_t<VDIM, DIM, MQ1> &reg)
{
   GradX2d<DIM, MQ1>(d1d, q1d, B, G, sm0, sm1);
   VectorGradY2d<VDIM, DIM, MQ1>(d1d, q1d, c, B, G, sm1, reg);
}

// ────────────────────────────────────────────────────────────────────────────
// 2D Hessian.
//
// Similar to the gradient kernel, for LO we split into tensor-product contraction
// in one direction at the time (X,Y,Z).
//
// In 2D we also need to split each step in two, because the LO workspace
// uses only DIM=2 component slots, and the intermediate stages require
// 3 for the hessian contraction.
//
// X_A: sm0 = u --> sm1 = {H_x u, G_x u}
// Y_A:     sm1 --> reg = {B_y H_x u, G_y G_x u} = {u_xx, u_xy}
// X_B: sm0 = u --> sm1 = {B_x u}
// Y_B:     sm1 --> reg = {H_y B_x u} = {u_yy}
//

/// 2D Hessian, batch A X contraction.
/// - sm0[...,0] = u at dofs
/// - sm1 = {H_x u, G_x u} at qp
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessX2dA(
   const int d1d, const int q1d,
   const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   const real_t (&sm0)[MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][DIM])
{
   static_assert(DIM == 2, "HessX2dA requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         real_t u = 0.0, v = 0.0;
         MFEM_UNROLL(MQ1)
         for (int dx = 0; dx < d1d; ++dx)
         {
            const real_t x = sm0[dy][dx][0];
            u = std::fma(H[dx][qx], x, u); // H_x u
            v = std::fma(G[dx][qx], x, v); // G_x u
         }
         sm1[dy][qx][0] = u;
         sm1[dy][qx][1] = v;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian, batch A Y contraction.
/// - sm1 = {H_x u, G_x u} from HessX2dA.
/// - reg = {B_y H_x u, G_y G_x u} = {u_xx, u_xy}.
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessY2dA(
   const int d1d, const int q1d,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1],
   const real_t (&sm1)[MQ1][MQ1][DIM], regs2d_m_t<DIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 2, "HessY2dA requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         real_t u = 0.0, v = 0.0;
         MFEM_UNROLL(MQ1)
         for (int dy = 0; dy < d1d; ++dy)
         {
            u = std::fma(B[dy][qy], sm1[dy][qx][0], u); // B_y H_x u = u_xx
            v = std::fma(G[dy][qy], sm1[dy][qx][1], v); // G_y G_x u = u_xy
         }
         reg[qy][qx][0][0] = u;
         reg[qy][qx][0][1] = v;
         reg[qy][qx][1][0] = v;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian, batch B X contraction.
/// - sm0[...,0] = u at dofs
/// - sm1[...,0] = B_x u;
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessX2dB(
   const int d1d, const int q1d, const real_t (*B)[MQ1],
   const real_t (&sm0)[MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][DIM])
{
   static_assert(DIM == 2, "HessX2dB requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int dx = 0; dx < d1d; ++dx)
         {
            u = std::fma(B[dx][qx], sm0[dy][dx][0], u); // B_x u
         }
         sm1[dy][qx][0] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian, batch B Y contraction.
/// - sm1[...,0] = {B_x u} from HessX2dB.
/// - reg[1][1] = H_y B_x u = u_yy.
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessY2dB(
   const int d1d, const int q1d, const real_t (*H)[MQ1],
   const real_t (&sm1)[MQ1][MQ1][DIM], regs2d_m_t<DIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 2, "HessY2dB requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int dy = 0; dy < d1d; ++dy)
         {
            u = std::fma(H[dy][qy], sm1[dy][qx][0], u); // H_y B_x u = u_yy
         }
         reg[qy][qx][1][1] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D scalar Hessian
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void Hess2d(
   const int d1d, const int q1d,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   const real_t (&sm0)[MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][DIM],
   regs2d_m_t<DIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 2, "Hess2d requires DIM == 2");
   // sm0 = u at dofs
   // --> sm1 = {H_x u, G_x u} at qp
   // --> reg = {B_y H_x u, G_y G_x u} = {u_xx, u_xy}
   HessX2dA<DIM, MQ1>(d1d, q1d, G, H, sm0, sm1);
   HessY2dA<DIM, MQ1>(d1d, q1d, B, G, sm1, reg);

   // sm0 = u at dofs
   // --> sm1 = {B_x u} at qp
   // --> reg[1][1] = H_y B_x u = u_yy
   HessX2dB<DIM, MQ1>(d1d, q1d, B, sm0, sm1);
   HessY2dB<DIM, MQ1>(d1d, q1d, H, sm1, reg);
}

/// 2D Hessian of component @a c of a vector field, batch A Y contraction.
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHessY2dA(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1],
   const real_t (&sm1)[MQ1][MQ1][DIM], regs2d_t_t<VDIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 2, "VectorHessY2dA requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         real_t u = 0.0, v = 0.0;
         MFEM_UNROLL(MQ1)
         for (int dy = 0; dy < d1d; ++dy)
         {
            u = std::fma(B[dy][qy], sm1[dy][qx][0], u); // B_y H_x u = u_xx
            v = std::fma(G[dy][qy], sm1[dy][qx][1], v); // G_y G_x u = u_xy
         }
         reg[qy][qx][c][0][0] = u;
         reg[qy][qx][c][0][1] = v;
         reg[qy][qx][c][1][0] = v;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian of component @a c of a vector field, batch B Y contraction.
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHessY2dB(
   const int d1d, const int q1d, const int c, const real_t (*H)[MQ1],
   const real_t (&sm1)[MQ1][MQ1][DIM], regs2d_t_t<VDIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 2, "VectorHessY2dB requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int dy = 0; dy < d1d; ++dy)
         {
            u = std::fma(H[dy][qy], sm1[dy][qx][0], u); // H_y B_x u = u_yy
         }
         reg[qy][qx][c][1][1] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian of component @a c of a vector field
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHess2d(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   const real_t (&sm0)[MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][DIM],
   regs2d_t_t<VDIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 2, "VectorHess2d requires DIM == 2");
   HessX2dA<DIM, MQ1>(d1d, q1d, G, H, sm0, sm1);
   VectorHessY2dA<VDIM, DIM, MQ1>(d1d, q1d, c, B, G, sm1, reg);
   HessX2dB<DIM, MQ1>(d1d, q1d, B, sm0, sm1);
   VectorHessY2dB<VDIM, DIM, MQ1>(d1d, q1d, c, H, sm1, reg);
}

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose2dX(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              regs2d_v_t<1,MQ1> &reg,
                                              real_t (&sm1)[MQ1][MQ1][DIM],
                                              real_t (&sm0)[MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         sm1[qy][qx][0] = reg[qy][qx][0];
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qx = 0; qx < q1d; ++qx)
         {
            u = std::fma(sm1[qy][qx][0], B[dx][qx], u);
         }
         sm0[qy][dx][0] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose2dY(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              real_t (&sm0)[MQ1][MQ1][DIM],
                                              regs2d_v_t<1,MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qy = 0; qy < q1d; ++qy)
         {
            u = std::fma(sm0[qy][dx][0], B[dy][qy], u);
         }
         reg[dy][dx][0] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

template <int SDIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose2d(const int d1d, const int q1d,
                                             const real_t (*B)[MQ1],
                                             regs2d_v_t<1,MQ1> &reg,
                                             real_t (&sm1)[MQ1][MQ1][SDIM],
                                             real_t (&sm0)[MQ1][MQ1][SDIM])
{
   EvalTranspose2dX<SDIM, MQ1>(d1d, q1d, B, reg, sm1, sm0);
   EvalTranspose2dY<SDIM, MQ1>(d1d, q1d, B, sm0, reg);
}

template<int VDIM, int SDIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose2dX(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              regs2d_v_t<VDIM,MQ1> &reg,
                                              real_t (&sm1)[MQ1][MQ1][SDIM],
                                              real_t (&sm0)[MQ1][MQ1][SDIM])
{
   constexpr int NCOMP = (VDIM < SDIM) ? VDIM : SDIM;
   MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         MFEM_UNROLL(NCOMP)
         for (int c = 0; c < NCOMP; ++c) { sm1[qy][qx][c] = reg[qy][qx][c]; }
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         MFEM_UNROLL(NCOMP)
         for (int c = 0; c < NCOMP; ++c)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qx = 0; qx < q1d; ++qx)
            {
               u = std::fma(sm1[qy][qx][c], B[dx][qx], u);
            }
            sm0[qy][dx][c] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template<int VDIM, int SDIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose2dY(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              real_t (&sm0)[MQ1][MQ1][SDIM],
                                              regs2d_v_t<VDIM,MQ1> &reg)
{
   constexpr int NCOMP = (VDIM < SDIM) ? VDIM : SDIM;
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         MFEM_UNROLL(NCOMP)
         for (int c = 0; c < NCOMP; ++c)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qy = 0; qy < q1d; ++qy)
            {
               u = std::fma(sm0[qy][dx][c], B[dy][qy], u);
            }
            reg[dy][dx][c] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template <int VDIM, int SDIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose2d(const int d1d, const int q1d,
                                             const real_t (*B)[MQ1],
                                             regs2d_v_t<VDIM,MQ1> &reg,
                                             real_t (&sm1)[MQ1][MQ1][SDIM],
                                             real_t (&sm0)[MQ1][MQ1][SDIM])
{
   EvalTranspose2dX<VDIM, SDIM, MQ1>(d1d, q1d, B, reg, sm1, sm0);
   EvalTranspose2dY<VDIM, SDIM, MQ1>(d1d, q1d, B, sm0, reg);
}

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose2dY(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              const real_t (*G)[MQ1],
                                              regs2d_v_t<DIM,MQ1> &reg,
                                              real_t (&sm0)[MQ1][MQ1][DIM],
                                              real_t (&sm1)[MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         sm0[qy][qx][0] = reg[qy][qx][0];
         sm0[qy][qx][1] = reg[qy][qx][1];
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         real_t u = 0.0, v = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qy = 0; qy < q1d; ++qy)
         {
            u = std::fma(sm0[qy][qx][0], B[dy][qy], u);
            v = std::fma(sm0[qy][qx][1], G[dy][qy], v);
         }
         sm1[dy][qx][1] = u;
         sm1[dy][qx][0] = v;
      }
   }
   MFEM_SYNC_THREAD;
}

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose2dX(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              const real_t (*G)[MQ1],
                                              real_t (&sm1)[MQ1][MQ1][DIM],
                                              regs2d_v_t<DIM,MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         real_t u = 0.0, v = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qx = 0; qx < q1d; ++qx)
         {
            u = std::fma(sm1[dy][qx][0], B[dx][qx], u);
            v = std::fma(sm1[dy][qx][1], G[dx][qx], v);
         }
         reg[dy][dx][0] = u;
         reg[dy][dx][1] = v;
      }
   }
   MFEM_SYNC_THREAD;
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGradTranspose2dY(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1],
   const real_t (*G)[MQ1],
   regs2d_m_t<VDIM, DIM, MQ1> &reg,
   real_t (&sm0)[MQ1][MQ1][DIM],
   real_t (&sm1)[MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         sm0[qy][qx][0] = reg[qy][qx][c][0];
         sm0[qy][qx][1] = reg[qy][qx][c][1];
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
      {
         real_t u = 0.0, v = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qy = 0; qy < q1d; ++qy)
         {
            u = std::fma(sm0[qy][qx][0], B[dy][qy], u);
            v = std::fma(sm0[qy][qx][1], G[dy][qy], v);
         }
         sm1[dy][qx][1] = u;
         sm1[dy][qx][0] = v;
      }
   }
   MFEM_SYNC_THREAD;
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGradTranspose2dX(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1],
   const real_t (*G)[MQ1],
   real_t (&sm1)[MQ1][MQ1][DIM],
   regs2d_m_t<VDIM, DIM, MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         real_t u = 0.0, v = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qx = 0; qx < q1d; ++qx)
         {
            u = std::fma(sm1[dy][qx][0], B[dx][qx], u);
            v = std::fma(sm1[dy][qx][1], G[dx][qx], v);
         }
         reg[dy][dx][c][0] = u;
         reg[dy][dx][c][1] = v;
      }
   }
   MFEM_SYNC_THREAD;
}

template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose2d(const int d1d, const int q1d,
                                             const real_t (*B)[MQ1],
                                             const real_t (*G)[MQ1],
                                             regs2d_v_t<DIM,MQ1> &reg,
                                             real_t (&sm1)[MQ1][MQ1][DIM],
                                             real_t (&sm0)[MQ1][MQ1][DIM])
{
   GradTranspose2dY<DIM, MQ1>(d1d, q1d, B, G, reg, sm0, sm1);
   GradTranspose2dX<DIM, MQ1>(d1d, q1d, B, G, sm1, reg);
}

template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGradTranspose2d(const int d1d, const int q1d,
                                                   const int c,
                                                   const real_t (*B)[MQ1],
                                                   const real_t (*G)[MQ1],
                                                   real_t (&sm0)[MQ1][MQ1][DIM],
                                                   real_t (&sm1)[MQ1][MQ1][DIM],
                                                   regs2d_m_t<VDIM, DIM, MQ1> &reg)
{
   VectorGradTranspose2dY<VDIM, DIM, MQ1>(d1d, q1d, c, B, G, reg, sm0, sm1);
   VectorGradTranspose2dX<VDIM, DIM, MQ1>(d1d, q1d, c, B, G, sm1, reg);
}

template<int MQ1>
inline MFEM_HOST_DEVICE void WriteEvalDofs2d(const int d1d,
                                             const int c, const int e,
                                             regs2d_v_t<1,MQ1> &reg,
                                             const DeviceTensor<5, real_t> &YE)
{
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         YE(dx, dy, 0, c, e) += reg[dy][dx][0];
      }
   }
}

template<int VDIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteEvalDofs2d(const int d1d,
                                             const int c, const int e,
                                             regs2d_v_t<VDIM,MQ1> &reg,
                                             const DeviceTensor<5, real_t> &YE)
{
   MFEM_CONTRACT_VAR(c);
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         MFEM_UNROLL(VDIM)
         for (int vc = 0; vc < VDIM; ++vc)
         {
            YE(dx, dy, 0, vc, e) += reg[dy][dx][vc];
         }
      }
   }
}

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteGradDofs2d(const int d1d,
                                             const int c, const int e,
                                             regs2d_v_t<DIM,MQ1> &reg,
                                             const DeviceTensor<5, real_t> &YE)
{
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         const real_t u = reg[dy][dx][0];
         const real_t v = reg[dy][dx][1];
         YE(dx, dy, 0, c, e) += (u + v);
      }
   }
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteGradDofs2d(const int d1d,
                                             const int c, const int e,
                                             regs2d_m_t<VDIM, DIM, MQ1> &reg,
                                             const DeviceTensor<5, real_t> &YE)
{
   MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
      {
         const real_t u = reg[dy][dx][c][0];
         const real_t v = reg[dy][dx][c][1];
         YE(dx, dy, 0, c, e) += (u + v);
      }
   }
}

// 2D Hessian transpose used for LO
//
// The adjoint of Hess2d, batched the same way and in the reverse stage order:
// Hess2d runs X then Y per batch, so this runs Y^T then X^T.
//
//   forward   batch A   HessX2dA (G,H)          HessY2dA (B,G) -> reg{00,01,10}
//             batch B   HessX2dB (B)            HessY2dB (H)   -> reg{11}
//   transpose batch A   HessTransposeY2dA (B,G) HessTransposeX2dA (G,H) -> reg{00}
//             batch B   HessTransposeY2dB (H)   HessTransposeX2dB (B)   -> reg{11}

/// 2D Hessian transpose, batch A Y contraction.
/// Stages {X_00, X_01 + X_10} and contracts qy -> dy with (B_y, G_y), leaving
/// sm1 = {B_y X_00, G_y (X_01 + X_10)} for the X contraction to finish.
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTransposeY2dA(
   const int d1d, const int q1d,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1],
   regs2d_m_t<DIM, DIM, MQ1> &reg,
   real_t (&sm0)[MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][DIM])
{
   static_assert(DIM == 2, "HessTransposeY2dA requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         sm0[qy][qx][0] = reg[qy][qx][0][0];
         sm0[qy][qx][1] = reg[qy][qx][0][1] + reg[qy][qx][1][0];
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         real_t u = 0.0, v = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qy = 0; qy < q1d; ++qy)
         {
            u = std::fma(B[dy][qy], sm0[qy][qx][0], u);
            v = std::fma(G[dy][qy], sm0[qy][qx][1], v);
         }
         sm1[dy][qx][0] = u;
         sm1[dy][qx][1] = v;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian transpose, batch A X contraction.
/// Finishes both batch A chains with (H_x, G_x) into reg[0][0].
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTransposeX2dA(
   const int d1d, const int q1d,
   const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   const real_t (&sm1)[MQ1][MQ1][DIM], regs2d_m_t<DIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 2, "HessTransposeX2dA requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qx = 0; qx < q1d; ++qx)
         {
            u = std::fma(H[dx][qx], sm1[dy][qx][0], u);
            u = std::fma(G[dx][qx], sm1[dy][qx][1], u);
         }
         reg[dy][dx][0][0] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian transpose, batch B Y contraction.
/// Stages X_11 and contracts qy -> dy with H_y.
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTransposeY2dB(
   const int d1d, const int q1d, const real_t (*H)[MQ1],
   regs2d_m_t<DIM, DIM, MQ1> &reg,
   real_t (&sm0)[MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][DIM])
{
   static_assert(DIM == 2, "HessTransposeY2dB requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         sm0[qy][qx][0] = reg[qy][qx][1][1];
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qy = 0; qy < q1d; ++qy)
         {
            u = std::fma(H[dy][qy], sm0[qy][qx][0], u);
         }
         sm1[dy][qx][0] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian transpose, batch B X contraction, into reg[1][1].
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTransposeX2dB(
   const int d1d, const int q1d, const real_t (*B)[MQ1],
   const real_t (&sm1)[MQ1][MQ1][DIM], regs2d_m_t<DIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 2, "HessTransposeX2dB requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qx = 0; qx < q1d; ++qx)
         {
            u = std::fma(B[dx][qx], sm1[dy][qx][0], u);
         }
         reg[dy][dx][1][1] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian transpose, batch A Y contraction, component @a c
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHessTransposeY2dA(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1],
   regs2d_t_t<VDIM, DIM, MQ1> &reg,
   real_t (&sm0)[MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][DIM])
{
   static_assert(DIM == 2, "VectorHessTransposeY2dA requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         sm0[qy][qx][0] = reg[qy][qx][c][0][0];
         sm0[qy][qx][1] = reg[qy][qx][c][0][1] + reg[qy][qx][c][1][0];
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         real_t u = 0.0, v = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qy = 0; qy < q1d; ++qy)
         {
            u = std::fma(B[dy][qy], sm0[qy][qx][0], u);
            v = std::fma(G[dy][qy], sm0[qy][qx][1], v);
         }
         sm1[dy][qx][0] = u;
         sm1[dy][qx][1] = v;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian transpose, batch A X contraction, component @a c
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHessTransposeX2dA(
   const int d1d, const int q1d, const int c,
   const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   const real_t (&sm1)[MQ1][MQ1][DIM], regs2d_t_t<VDIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 2, "VectorHessTransposeX2dA requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qx = 0; qx < q1d; ++qx)
         {
            u = std::fma(H[dx][qx], sm1[dy][qx][0], u);
            u = std::fma(G[dx][qx], sm1[dy][qx][1], u);
         }
         reg[dy][dx][c][0][0] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian transpose, batch B Y contraction, component @a c
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHessTransposeY2dB(
   const int d1d, const int q1d, const int c, const real_t (*H)[MQ1],
   regs2d_t_t<VDIM, DIM, MQ1> &reg,
   real_t (&sm0)[MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][DIM])
{
   static_assert(DIM == 2, "VectorHessTransposeY2dB requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         sm0[qy][qx][0] = reg[qy][qx][c][1][1];
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qy = 0; qy < q1d; ++qy)
         {
            u = std::fma(H[dy][qy], sm0[qy][qx][0], u);
         }
         sm1[dy][qx][0] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Hessian transpose, batch B X contraction, component @a c
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHessTransposeX2dB(
   const int d1d, const int q1d, const int c, const real_t (*B)[MQ1],
   const real_t (&sm1)[MQ1][MQ1][DIM], regs2d_t_t<VDIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 2, "VectorHessTransposeX2dB requires DIM == 2");
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
      {
         real_t u = 0.0;
         MFEM_UNROLL(MQ1)
         for (int qx = 0; qx < q1d; ++qx)
         {
            u = std::fma(B[dx][qx], sm1[dy][qx][0], u);
         }
         reg[dy][dx][c][1][1] = u;
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D scalar-field Hessian transpose
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTranspose2d(
   const int d1d, const int q1d,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   regs2d_m_t<DIM, DIM, MQ1> &reg,
   real_t (&sm0)[MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][DIM])
{
   static_assert(DIM == 2, "HessTranspose2d requires DIM == 2");
   // Batch A: {u_xx, u_xy} --> reg[0][0].
   HessTransposeY2dA<DIM, MQ1>(d1d, q1d, B, G, reg, sm0, sm1);
   HessTransposeX2dA<DIM, MQ1>(d1d, q1d, G, H, sm1, reg);
   // Batch B: {u_yy} --> reg[1][1].
   HessTransposeY2dB<DIM, MQ1>(d1d, q1d, H, reg, sm0, sm1);
   HessTransposeX2dB<DIM, MQ1>(d1d, q1d, B, sm1, reg);
}

/// 2D Hessian transpose of component @a c of a vector field
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHessTranspose2d(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   regs2d_t_t<VDIM, DIM, MQ1> &reg,
   real_t (&sm0)[MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][DIM])
{
   static_assert(DIM == 2, "VectorHessTranspose2d requires DIM == 2");
   VectorHessTransposeY2dA<VDIM, DIM, MQ1>(d1d, q1d, c, B, G, reg, sm0, sm1);
   VectorHessTransposeX2dA<VDIM, DIM, MQ1>(d1d, q1d, c, G, H, sm1, reg);
   VectorHessTransposeY2dB<VDIM, DIM, MQ1>(d1d, q1d, c, H, reg, sm0, sm1);
   VectorHessTransposeX2dB<VDIM, DIM, MQ1>(d1d, q1d, c, B, sm1, reg);
}

/// 2D Scalar Hessian Write
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteHessDofs2d(
   const int d1d, const int c, const int e,
   regs2d_m_t<DIM, DIM, MQ1> &reg, const DeviceTensor<5, real_t> &YE)
{
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
      {
         const real_t u = reg[dy][dx][0][0];
         const real_t v = reg[dy][dx][1][1];
         YE(dx, dy, 0, c, e) += (u + v);
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Vector Hessian Write
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteHessDofs2d(
   const int d1d, const int c, const int e,
   regs2d_t_t<VDIM, DIM, MQ1> &reg, const DeviceTensor<5, real_t> &YE)
{
   MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
      {
         const real_t u = reg[dy][dx][c][0][0];
         const real_t v = reg[dy][dx][c][1][1];
         YE(dx, dy, 0, c, e) += (u + v);
      }
   }
   MFEM_SYNC_THREAD;
}


///////////////////////////////////////////////////////////////////////////////
template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs3d(const int e, const int d1d,
                                        const DeviceTensor<5, const real_t> &XE,
                                        real_t (&sm)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            MFEM_UNROLL(DIM)
            for (int c = 0; c < DIM; ++c)
            {
               sm[dz][dy][dx][c] = XE(dx, dy, dz, c, e);
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs3d(const int e, const int d1d, const int c,
                                        const DeviceTensor<5, const real_t> &XE,
                                        real_t (&sm)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            sm[dz][dy][dx][0] = XE(dx, dy, dz, c, e);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void LoadDofs3d(const int e, const int d1d,
                                        const DeviceTensor<5, const real_t> &XE,
                                        real_t (&sm)[MQ1][MQ1][MQ1][DIM])
{
   if constexpr (VDIM == 1)
   {
      LoadDofs3d(e, d1d, 0, XE, sm);
   }
   else
   {
      LoadDofs3d(e, d1d, XE, sm);
   }
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Eval, 1/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalX(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                   real_t (&sm1)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dx = 0; dx < d1d; ++dx)
            {
               u = std::fma(B[dx][qx], sm0[dz][dy][dx][0], u);
            }
            sm1[dz][dy][qx][0] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Eval, 2/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalY(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                   real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dy = 0; dy < d1d; ++dy)
            {
               u = std::fma(B[dy][qy], sm1[dz][dy][qx][0], u);
            }
            sm0[dz][qy][qx][0] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Eval, 3/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalZ(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                   regs3d_v_t<1,MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dz = 0; dz < d1d; ++dz)
            {
               u = std::fma(B[dz][qz], sm0[dz][qy][qx][0], u);
            }
            reg[qz][qy][qx][0] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Eval
template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void Eval3d(const int d1d, const int q1d,
                                    const real_t (*B)[MQ1],
                                    real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                    real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                    regs3d_v_t<1,MQ1> &reg)
{
   EvalX(d1d, q1d, B, sm0, sm1); // Grad X
   EvalY(d1d, q1d, B, sm1, sm0); // Grad Y
   EvalZ(d1d, q1d, B, sm0, reg); // Grad Z
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalX(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                   real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                   regs3d_v_t<VDIM,MQ1> &)
{
   static_assert(VDIM <= DIM, "shared value workspace must fit VDIM");
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            MFEM_UNROLL(VDIM)
            for (int c = 0; c < VDIM; ++c)
            {
               real_t u = 0.0;
               MFEM_UNROLL(MQ1)
               for (int dx = 0; dx < d1d; ++dx)
               {
                  u = std::fma(B[dx][qx], sm0[dz][dy][dx][c], u);
               }
               sm1[dz][dy][qx][c] = u;
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalY(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                   real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                   regs3d_v_t<VDIM,MQ1> &)
{
   static_assert(VDIM <= DIM, "shared value workspace must fit VDIM");
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            MFEM_UNROLL(VDIM)
            for (int c = 0; c < VDIM; ++c)
            {
               real_t u = 0.0;
               MFEM_UNROLL(MQ1)
               for (int dy = 0; dy < d1d; ++dy)
               {
                  u = std::fma(B[dy][qy], sm1[dz][dy][qx][c], u);
               }
               sm0[dz][qy][qx][c] = u;
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalZ(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                   regs3d_v_t<VDIM,MQ1> &reg)
{
   static_assert(VDIM <= DIM, "shared value workspace must fit VDIM");
   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            MFEM_UNROLL(VDIM)
            for (int c = 0; c < VDIM; ++c)
            {
               real_t u = 0.0;
               MFEM_UNROLL(MQ1)
               for (int dz = 0; dz < d1d; ++dz)
               {
                  u = std::fma(B[dz][qz], sm0[dz][qy][qx][c], u);
               }
               reg[qz][qy][qx][c] = u;
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void Eval3d(const int d1d, const int q1d,
                                    const real_t (*B)[MQ1],
                                    real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                    real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                    regs3d_v_t<VDIM,MQ1> &reg)
{
   EvalX<VDIM, DIM, MQ1>(d1d, q1d, B, sm0, sm1, reg);
   EvalY<VDIM, DIM, MQ1>(d1d, q1d, B, sm1, sm0, reg);
   EvalZ<VDIM, DIM, MQ1>(d1d, q1d, B, sm0, reg);
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Gradient, 1/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradX(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (*G)[MQ1],
                                   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                   real_t (&sm1)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            real_t u = 0.0, v = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dx = 0; dx < d1d; ++dx)
            {
               const auto x = sm0[dz][dy][dx][0];
               u = std::fma(B[dx][qx], x, u);
               v = std::fma(G[dx][qx], x, v);
            }
            sm1[dz][dy][qx][0] = u;
            sm1[dz][dy][qx][1] = v;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Gradient, 2/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradY(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (*G)[MQ1],
                                   const real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                   real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            real_t u = 0.0, v = 0.0, w = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dy = 0; dy < d1d; ++dy)
            {
               u = std::fma(sm1[dz][dy][qx][1], B[dy][qy], u);
               v = std::fma(sm1[dz][dy][qx][0], G[dy][qy], v);
               w = std::fma(sm1[dz][dy][qx][0], B[dy][qy], w);
            }
            sm0[dz][qy][qx][0] = u;
            sm0[dz][qy][qx][1] = v;
            sm0[dz][qy][qx][2] = w;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Gradient, 3/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradZ(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (*G)[MQ1],
                                   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                   regs3d_v_t<DIM,MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            MFEM_UNROLL(MQ1)
            for (int dz = 0; dz < d1d; ++dz)
            {
               u[0] = std::fma(B[dz][qz], sm0[dz][qy][qx][0], u[0]);
               u[1] = std::fma(B[dz][qz], sm0[dz][qy][qx][1], u[1]);
               u[2] = std::fma(G[dz][qz], sm0[dz][qy][qx][2], u[2]);
            }
            reg[qz][qy][qx][0] = u[0];
            reg[qz][qy][qx][1] = u[1];
            reg[qz][qy][qx][2] = u[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Vector Gradient, 3/3 only
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGradZ(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1],
   const real_t (*G)[MQ1],
   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
   regs3d_m_t<VDIM, DIM, MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            MFEM_UNROLL(MQ1)
            for (int dz = 0; dz < d1d; ++dz)
            {
               u[0] = std::fma(B[dz][qz], sm0[dz][qy][qx][0], u[0]);
               u[1] = std::fma(B[dz][qz], sm0[dz][qy][qx][1], u[1]);
               u[2] = std::fma(G[dz][qz], sm0[dz][qy][qx][2], u[2]);
            }
            reg[qz][qy][qx][c][0] = u[0];
            reg[qz][qy][qx][c][1] = u[1];
            reg[qz][qy][qx][c][2] = u[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D scalar gradient
template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void Grad3d(const int d1d, const int q1d,
                                    const real_t (*B)[MQ1],
                                    const real_t (*G)[MQ1],
                                    real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                    real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                    regs3d_v_t<DIM,MQ1> &reg)
{
   GradX(d1d, q1d, B, G, sm0, sm1); // Grad X
   GradY(d1d, q1d, B, G, sm1, sm0); // Grad Y
   GradZ(d1d, q1d, B, G, sm0, reg); // Grad Z
}

///////////////////////////////////////////////////////////////////////////////
/// 3D vector gradient
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGrad3d(const int d1d, const int q1d,
                                          const int c,
                                          const real_t (*B)[MQ1],
                                          const real_t (*G)[MQ1],
                                          real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                          real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                          regs3d_m_t<VDIM, DIM, MQ1> &reg)
{
   GradX(d1d, q1d, B, G, sm0, sm1); // Grad X
   GradY(d1d, q1d, B, G, sm1, sm0); // Grad Y
   VectorGradZ(d1d, q1d, c, B, G, sm0, reg); // Grad Z
}

///////////////////////////////////////////////////////////////////////////////
// 3D Hessian.
//
// Same per dimension split as Hess2d, but now each stage has enough slots to
// hold 3 components at the time, so no A/B batvch split is required.


/// 3D Hessian, X stage.
/// - sm0[...,0] = u
/// - sm1 = {B_x u, G_x u, H_x u}
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessX(
   const int d1d, const int q1d,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
   real_t (&sm1)[MQ1][MQ1][MQ1][DIM])
{
   static_assert(DIM == 3, "HessX requires DIM == 3");
   MFEM_FOREACH_THREAD_DIRECT(dz, z, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            real_t bx = 0.0, gx = 0.0, hx = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dx = 0; dx < d1d; ++dx)
            {
               const real_t x = sm0[dz][dy][dx][0];
               bx = std::fma(B[dx][qx], x, bx);
               gx = std::fma(G[dx][qx], x, gx);
               hx = std::fma(H[dx][qx], x, hx);
            }
            sm1[dz][dy][qx][0] = bx;
            sm1[dz][dy][qx][1] = gx;
            sm1[dz][dy][qx][2] = hx;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Hessian, Y stage.
/// - sm1 = {B_x u, G_x u, H_x u}
/// - sm0 = {B_y B_x u, B_y G_x u, B_y H_x u,
///          G_y B_x u, G_y G_x u, G_y H_x u} = {u_xx, u_xy, u_xz, u_yx, u_yy, u_yz}
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessY(
   const int d1d, const int q1d,
   const real_t (*M0)[MQ1], const int c0,
   const real_t (*M1)[MQ1], const int c1,
   const real_t (*M2)[MQ1], const int c2,
   const real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
   real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   static_assert(DIM == 3, "HessY requires DIM == 3");
   MFEM_FOREACH_THREAD_DIRECT(dz, z, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            real_t u = 0.0, v = 0.0, w = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dy = 0; dy < d1d; ++dy)
            {
               u = std::fma(M0[dy][qy], sm1[dz][dy][qx][c0], u);
               v = std::fma(M1[dy][qy], sm1[dz][dy][qx][c1], v);
               w = std::fma(M2[dy][qy], sm1[dz][dy][qx][c2], w);
            }
            sm0[dz][qy][qx][0] = u;
            sm0[dz][qy][qx][1] = v;
            sm0[dz][qy][qx][2] = w;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D scalar Hessian, Z stage.
/// - sm0 = {B_y B_x u, B_y G_x u, B_y H_x u,
///         G_y B_x u, G_y G_x u, G_y H_x u} = {u_xx, u_xy, u_xz, u_yx, u_yy, u_yz}
/// - reg = {u_xx, u_xy, u_xz, u_yx, u_yy, u_yz, u_zx, u_zy, u_zz}
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessZ(
   const int d1d, const int q1d,
   const real_t (*M0)[MQ1], const real_t (*M1)[MQ1], const real_t (*M2)[MQ1],
   const int (&ij)[3][2], const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
   regs3d_m_t<DIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 3, "HessZ requires DIM == 3");
   MFEM_FOREACH_THREAD_DIRECT(qz, z, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            MFEM_UNROLL(MQ1)
            for (int dz = 0; dz < d1d; ++dz)
            {
               u[0] = std::fma(M0[dz][qz], sm0[dz][qy][qx][0], u[0]);
               u[1] = std::fma(M1[dz][qz], sm0[dz][qy][qx][1], u[1]);
               u[2] = std::fma(M2[dz][qz], sm0[dz][qy][qx][2], u[2]);
            }
            MFEM_UNROLL(3)
            for (int k = 0; k < 3; ++k)
            {
               reg[qz][qy][qx][ij[k][0]][ij[k][1]] = u[k];
               reg[qz][qy][qx][ij[k][1]][ij[k][0]] = u[k];
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Hessian of component @a c of a vector field, Z stage.
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHessZ(
   const int d1d, const int q1d, const int c,
   const real_t (*M0)[MQ1], const real_t (*M1)[MQ1], const real_t (*M2)[MQ1],
   const int (&ij)[3][2], const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
   regs3d_t_t<VDIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 3, "VectorHessZ requires DIM == 3");
   MFEM_FOREACH_THREAD_DIRECT(qz, z, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            MFEM_UNROLL(MQ1)
            for (int dz = 0; dz < d1d; ++dz)
            {
               u[0] = std::fma(M0[dz][qz], sm0[dz][qy][qx][0], u[0]);
               u[1] = std::fma(M1[dz][qz], sm0[dz][qy][qx][1], u[1]);
               u[2] = std::fma(M2[dz][qz], sm0[dz][qy][qx][2], u[2]);
            }
            MFEM_UNROLL(3)
            for (int k = 0; k < 3; ++k)
            {
               reg[qz][qy][qx][c][ij[k][0]][ij[k][1]] = u[k];
               reg[qz][qy][qx][c][ij[k][1]][ij[k][0]] = u[k];
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D scalar Hessian
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void Hess3d(
   const int d1d, const int q1d,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   real_t (&sm0)[MQ1][MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
   regs3d_m_t<DIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 3, "Hess3d requires DIM == 3");
   // sm1 = {B_x u, G_x u, H_x u}; it survives both batches, which reuse sm0
   // (dead after the X pass) as their Y-stage target.
   HessX<DIM, MQ1>(d1d, q1d, B, G, H, sm0, sm1);

   // Batch A: Y states = {B_y H_x u, G_y G_x u, H_y B_x u}; B_z completes
   // {u_xx, u_xy, u_yy}.
   const int ij_a[3][2] = {{0, 0}, {0, 1}, {1, 1}};
   HessY<DIM, MQ1>(d1d, q1d, B, 2, G, 1, H, 0, sm1, sm0);
   HessZ<DIM, MQ1>(d1d, q1d, B, B, B, ij_a, sm0, reg);

   // Batch B: Y states = {B_y G_x u, G_y B_x u, B_y B_x u}; {G_z, G_z, H_z}
   // completes {u_xz, u_yz, u_zz}.
   const int ij_b[3][2] = {{0, 2}, {1, 2}, {2, 2}};
   HessY<DIM, MQ1>(d1d, q1d, B, 1, G, 0, B, 0, sm1, sm0);
   HessZ<DIM, MQ1>(d1d, q1d, G, G, H, ij_b, sm0, reg);
}

/// 3D Hessian of component @a c of a vector field
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHess3d(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   real_t (&sm0)[MQ1][MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
   regs3d_t_t<VDIM, DIM, MQ1> &reg)
{
   static_assert(DIM == 3, "VectorHess3d requires DIM == 3");
   // X pass: sm1 = {B_x u_c, G_x u_c, H_x u_c}.
   HessX<DIM, MQ1>(d1d, q1d, B, G, H, sm0, sm1);

   // First Y pass: sm0 = {B_y H_x u_c, G_y G_x u_c, H_y B_x u_c}.
   const int ij_a[3][2] = {{0, 0}, {0, 1}, {1, 1}};
   HessY<DIM, MQ1>(d1d, q1d, B, 2, G, 1, H, 0, sm1, sm0);
   // First Z pass: reg[c] receives {u_xx, u_xy, u_yy}.
   VectorHessZ<VDIM, DIM, MQ1>(d1d, q1d, c, B, B, B, ij_a, sm0, reg);

   // Second Y pass: sm0 = {B_y G_x u_c, G_y B_x u_c, B_y B_x u_c}.
   const int ij_b[3][2] = {{0, 2}, {1, 2}, {2, 2}};
   HessY<DIM, MQ1>(d1d, q1d, B, 1, G, 0, B, 0, sm1, sm0);
   // Second Z pass: reg[c] receives {u_xz, u_yz, u_zz}.
   VectorHessZ<VDIM, DIM, MQ1>(d1d, q1d, c, G, G, H, ij_b, sm0, reg);
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Eval Transposed, 1/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose3dX(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              regs3d_v_t<1,MQ1> &reg,
                                              real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                              real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            sm1[qz][qy][qx][0] = reg[qz][qy][qx][0];
         }
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qx = 0; qx < q1d; ++qx)
            {
               u = std::fma(sm1[qz][qy][qx][0], B[dx][qx], u);
            }
            sm0[qz][qy][dx][0] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Eval Transposed, 2/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose3dY(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                              real_t (&sm1)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qy = 0; qy < q1d; ++qy)
            {
               u = std::fma(sm0[qz][qy][dx][0], B[dy][qy], u);
            }
            sm1[qz][dy][dx][0] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Eval Transposed, 3/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose3dZ(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                              regs3d_v_t<1,MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qz = 0; qz < q1d; ++qz)
            {
               u = std::fma(sm1[qz][dy][dx][0], B[dz][qz], u);
            }
            reg[dz][dy][dx][0] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Eval Transposed
template <int SDIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose3d(const int d1d, const int q1d,
                                             const real_t (*B)[MQ1],
                                             regs3d_v_t<1,MQ1> &reg,
                                             real_t (&sm1)[MQ1][MQ1][MQ1][SDIM],
                                             real_t (&sm0)[MQ1][MQ1][MQ1][SDIM])
{
   EvalTranspose3dX<SDIM, MQ1>(d1d, q1d, B, reg, sm1, sm0); // Eval^T X
   EvalTranspose3dY(d1d, q1d, B, sm0, sm1); // Eval^T Y
   EvalTranspose3dZ<SDIM, MQ1>(d1d, q1d, B, sm1, reg); // Eval^T Z
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose3dX(
   const int d1d, const int q1d,
   const real_t (*B)[MQ1],
   regs3d_v_t<VDIM,MQ1> &reg,
   real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
   real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   static_assert(VDIM <= DIM, "shared value workspace must fit VDIM");
   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            MFEM_UNROLL(VDIM)
            for (int c = 0; c < VDIM; ++c)
            {
               sm1[qz][qy][qx][c] = reg[qz][qy][qx][c];
            }
         }
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            MFEM_UNROLL(VDIM)
            for (int c = 0; c < VDIM; ++c)
            {
               real_t u = 0.0;
               MFEM_UNROLL(MQ1)
               for (int qx = 0; qx < q1d; ++qx)
               {
                  u = std::fma(sm1[qz][qy][qx][c], B[dx][qx], u);
               }
               sm0[qz][qy][dx][c] = u;
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose3dY(
   const int d1d, const int q1d,
   const real_t (*B)[MQ1],
   real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
   real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
   regs3d_v_t<VDIM,MQ1> &)
{
   static_assert(VDIM <= DIM, "shared value workspace must fit VDIM");
   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            MFEM_UNROLL(VDIM)
            for (int c = 0; c < VDIM; ++c)
            {
               real_t u = 0.0;
               MFEM_UNROLL(MQ1)
               for (int qy = 0; qy < q1d; ++qy)
               {
                  u = std::fma(sm0[qz][qy][dx][c], B[dy][qy], u);
               }
               sm1[qz][dy][dx][c] = u;
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose3dZ(
   const int d1d, const int q1d,
   const real_t (*B)[MQ1],
   real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
   regs3d_v_t<VDIM,MQ1> &reg)
{
   static_assert(VDIM <= DIM, "shared value workspace must fit VDIM");
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            MFEM_UNROLL(VDIM)
            for (int c = 0; c < VDIM; ++c)
            {
               real_t u = 0.0;
               MFEM_UNROLL(MQ1)
               for (int qz = 0; qz < q1d; ++qz)
               {
                  u = std::fma(sm1[qz][dy][dx][c], B[dz][qz], u);
               }
               reg[dz][dy][dx][c] = u;
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalTranspose3d(const int d1d, const int q1d,
                                             const real_t (*B)[MQ1],
                                             regs3d_v_t<VDIM,MQ1> &reg,
                                             real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                             real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   EvalTranspose3dX<VDIM, DIM, MQ1>(d1d, q1d, B, reg, sm1, sm0);
   EvalTranspose3dY<VDIM, DIM, MQ1>(d1d, q1d, B, sm0, sm1, reg);
   EvalTranspose3dZ<VDIM, DIM, MQ1>(d1d, q1d, B, sm1, reg);
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Gradient Transposed, 1/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose3dX(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              const real_t (*G)[MQ1],
                                              regs3d_v_t<DIM,MQ1> &reg,
                                              real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                              real_t (&sm0)[MQ1][MQ1][MQ1][DIM])

{
   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            sm1[qz][qy][qx][0] = reg[qz][qy][qx][0];
            sm1[qz][qy][qx][1] = reg[qz][qy][qx][1];
            sm1[qz][qy][qx][2] = reg[qz][qy][qx][2];
         }
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            real_t u = 0.0, v = 0.0, w = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qx = 0; qx < q1d; ++qx)
            {
               u = std::fma(sm1[qz][qy][qx][0], G[dx][qx], u);
               v = std::fma(sm1[qz][qy][qx][1], B[dx][qx], v);
               w = std::fma(sm1[qz][qy][qx][2], B[dx][qx], w);
            }
            sm0[qz][qy][dx][0] = u;
            sm0[qz][qy][dx][1] = v;
            sm0[qz][qy][dx][2] = w;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Vector Gradient Transposed, 1/3
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGradTranspose3dX(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1],
   const real_t (*G)[MQ1],
   regs3d_m_t<VDIM, DIM, MQ1> &reg,
   real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
   real_t (&sm0)[MQ1][MQ1][MQ1][DIM])

{
   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx,x,q1d)
         {
            sm1[qz][qy][qx][0] = reg[qz][qy][qx][c][0];
            sm1[qz][qy][qx][1] = reg[qz][qy][qx][c][1];
            sm1[qz][qy][qx][2] = reg[qz][qy][qx][c][2];
         }
      }
   }
   MFEM_SYNC_THREAD;

   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy,y,q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            real_t u = 0.0, v = 0.0, w = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qx = 0; qx < q1d; ++qx)
            {
               u = std::fma(sm1[qz][qy][qx][0], G[dx][qx], u);
               v = std::fma(sm1[qz][qy][qx][1], B[dx][qx], v);
               w = std::fma(sm1[qz][qy][qx][2], B[dx][qx], w);
            }
            sm0[qz][qy][dx][0] = u;
            sm0[qz][qy][dx][1] = v;
            sm0[qz][qy][dx][2] = w;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Gradient Transposed, 2/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose3dY(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              const real_t (*G)[MQ1],
                                              real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                              real_t (&sm1)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(qz,z,q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            real_t u = 0.0, v = 0.0, w = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qy = 0; qy < q1d; ++qy)
            {
               u = std::fma(sm0[qz][qy][dx][0], B[dy][qy], u);
               v = std::fma(sm0[qz][qy][dx][1], G[dy][qy], v);
               w = std::fma(sm0[qz][qy][dx][2], B[dy][qy], w);
            }
            sm1[qz][dy][dx][0] = u;
            sm1[qz][dy][dx][1] = v;
            sm1[qz][dy][dx][2] = w;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Gradient Transposed, 3/3
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose3dZ(const int d1d, const int q1d,
                                              const real_t (*B)[MQ1],
                                              const real_t (*G)[MQ1],
                                              real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                              regs3d_v_t<DIM,MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            real_t u = 0.0, v = 0.0, w = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qz = 0; qz < q1d; ++qz)
            {
               u = std::fma(sm1[qz][dy][dx][0], B[dz][qz], u);
               v = std::fma(sm1[qz][dy][dx][1], B[dz][qz], v);
               w = std::fma(sm1[qz][dy][dx][2], G[dz][qz], w);
            }
            reg[dz][dy][dx][0] = u;
            reg[dz][dy][dx][1] = v;
            reg[dz][dy][dx][2] = w;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Vector Gradient Transposed, 3/3
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGradTranspose3dZ(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1],
   const real_t (*G)[MQ1],
   real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
   regs3d_m_t<VDIM, DIM, MQ1> &reg)
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            real_t u = 0.0, v = 0.0, w = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qz = 0; qz < q1d; ++qz)
            {
               u = std::fma(sm1[qz][dy][dx][0], B[dz][qz], u);
               v = std::fma(sm1[qz][dy][dx][1], B[dz][qz], v);
               w = std::fma(sm1[qz][dy][dx][2], G[dz][qz], w);
            }
            reg[dz][dy][dx][c][0] = u;
            reg[dz][dy][dx][c][1] = v;
            reg[dz][dy][dx][c][2] = w;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

///////////////////////////////////////////////////////////////////////////////
/// 3D scalar gradient transposed
template <int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradTranspose3d(const int d1d, const int q1d,
                                             const real_t (*B)[MQ1],
                                             const real_t (*G)[MQ1],
                                             regs3d_v_t<DIM,MQ1> &reg,
                                             real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                             real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   GradTranspose3dX(d1d, q1d, B, G, reg, sm1, sm0); // Grad^T X
   GradTranspose3dY(d1d, q1d, B, G, sm0, sm1); // Grad^T Y
   GradTranspose3dZ(d1d, q1d, B, G, sm1, reg); // Grad^T Z
}

///////////////////////////////////////////////////////////////////////////////
/// 3D vector gradient
template <int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGradTranspose3d(const int d1d, const int q1d,
                                                   const int c,
                                                   const real_t (*B)[MQ1],
                                                   const real_t (*G)[MQ1],
                                                   real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                                   real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                                   regs3d_m_t<VDIM, DIM, MQ1> &reg)
{
   VectorGradTranspose3dX(d1d, q1d, c, B, G, reg, sm1, sm0); // Grad X
   GradTranspose3dY(d1d, q1d, B, G, sm0, sm1); // Grad Y
   VectorGradTranspose3dZ(d1d, q1d, c, B, G, sm1, reg); // Grad Z
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Eval Write
template<int MQ1>
inline MFEM_HOST_DEVICE void WriteEvalDofs3d(const int d1d,
                                             const int c, const int e,
                                             regs3d_v_t<1,MQ1> &reg,
                                             const DeviceTensor<5, real_t> &YE)
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            YE(dx, dy, dz, c, e) += reg[dz][dy][dx][0];
         }
      }
   }
}

template<int VDIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteEvalDofs3d(const int d1d,
                                             const int c, const int e,
                                             regs3d_v_t<VDIM,MQ1> &reg,
                                             const DeviceTensor<5, real_t> &YE)
{
   MFEM_CONTRACT_VAR(c);
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            MFEM_UNROLL(VDIM)
            for (int vc = 0; vc < VDIM; ++vc)
            {
               YE(dx, dy, dz, vc, e) += reg[dz][dy][dx][vc];
            }
         }
      }
   }
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Scalar Gradient Write
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteGradDofs3d(const int d1d,
                                             const int c, const int e,
                                             regs3d_v_t<DIM,MQ1> &reg,
                                             const DeviceTensor<5, real_t> &YE)
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            const real_t u = reg[dz][dy][dx][0];
            const real_t v = reg[dz][dy][dx][1];
            const real_t w = reg[dz][dy][dx][2];
            YE(dx, dy, dz, c, e) += (u + v + w);
         }
      }
   }
}

///////////////////////////////////////////////////////////////////////////////
/// 3D Vector Gradient Write
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteGradDofs3d(const int d1d,
                                             const int c, const int e,
                                             regs3d_m_t<VDIM, DIM, MQ1> &reg,
                                             const DeviceTensor<5, real_t> &YE)
{
   MFEM_FOREACH_THREAD_DIRECT(dz,z,d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy,y,d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx,x,d1d)
         {
            const real_t u = reg[dz][dy][dx][c][0];
            const real_t v = reg[dz][dy][dx][c][1];
            const real_t w = reg[dz][dy][dx][c][2];
            YE(dx, dy, dz, c, e) += (u + v + w);
         }
      }
   }
}

// ────────────────────────────────────────────────────────────────────────────
// 3D Hessian transpose used for LO
//
// Same adjoint as HessTranspose2D case, but bathced differently to fit in shared memory.
// workspace M[2][MQ1]^d[DIM] sized for DIM chains but we need DIM(DIM+1)/2 for the Hessian.

/// 3D Hessian transpose, Z stage: sm1[dz][qy][qx] = sum_qz Mz[dz][qz] sm0[...].
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTransposeZ3d(
   const int d1d, const int q1d, const real_t (*Mz)[MQ1],
   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
   real_t (&sm1)[MQ1][MQ1][MQ1][DIM])
{
   static_assert(DIM == 3, "HessTransposeZ3d requires DIM == 3");
   MFEM_FOREACH_THREAD_DIRECT(dz, z, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qz = 0; qz < q1d; ++qz)
            {
               u = std::fma(Mz[dz][qz], sm0[qz][qy][qx][0], u);
            }
            sm1[dz][qy][qx][0] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Hessian transpose, Y stage: sm1[dz][dy][qx][1] from sm1[dz][qy][qx][0].
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTransposeY3d(
   const int d1d, const int q1d, const real_t (*My)[MQ1],
   real_t (&sm1)[MQ1][MQ1][MQ1][DIM])
{
   static_assert(DIM == 3, "HessTransposeY3d requires DIM == 3");
   MFEM_FOREACH_THREAD_DIRECT(dz, z, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qy = 0; qy < q1d; ++qy)
            {
               u = std::fma(My[dy][qy], sm1[dz][qy][qx][0], u);
            }
            sm1[dz][dy][qx][1] = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Hessian transpose, X stage. Accumulates, one call per entry.
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTransposeX3d(
   const int d1d, const int q1d, const real_t (*Mx)[MQ1],
   const real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
   real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   static_assert(DIM == 3, "HessTransposeX3d requires DIM == 3");
   MFEM_FOREACH_THREAD_DIRECT(dz, z, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qx = 0; qx < q1d; ++qx)
            {
               u = std::fma(Mx[dx][qx], sm1[dz][dy][qx][1], u);
            }
            sm0[dz][dy][dx][1] += u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Zero the dof-space accumulator of the 3D Hessian transpose.
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTransposeInit3d(
   const int d1d, real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(dz, z, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            sm0[dz][dy][dx][1] = 0.0;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Stage the symmetrized (i, j) entry of a scalar-field Hessian output.
/// We include both components to consume the symmetric part as well
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTransposeLoad3d(
   const int q1d, const int i, const int j,
   regs3d_m_t<DIM, DIM, MQ1> &reg, real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(qz, z, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            sm0[qz][qy][qx][0] =
               (i == j) ? reg[qz][qy][qx][i][j]
               : reg[qz][qy][qx][i][j] + reg[qz][qy][qx][j][i];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Stage the symmetrized (@a i, @a j) entry of component @a c of a
/// vector-field Hessian output.
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHessTransposeLoad3d(
   const int q1d, const int c, const int i, const int j,
   regs3d_t_t<VDIM, DIM, MQ1> &reg, real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD_DIRECT(qz, z, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            sm0[qz][qy][qx][0] =
               (i == j) ? reg[qz][qy][qx][c][i][j]
               : reg[qz][qy][qx][c][i][j] + reg[qz][qy][qx][c][j][i];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D scalar-field Hessian transpose
///
/// Similar to HessTranspose2D, but we batch differently to fit in shared mem.
/// For 3D Hessian there's DIM(DIM+1)/2 chains, but we only have DIM in the shared workspace.
///
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void HessTranspose3d(
   const int d1d, const int q1d,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   regs3d_m_t<DIM, DIM, MQ1> &reg,
   real_t (&sm0)[MQ1][MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][MQ1][DIM])
{
   static_assert(DIM == 3, "HessTranspose3d requires DIM == 3");
   // six chains for components are summed in place, so we reset the accumulator
   HessTransposeInit3d<DIM, MQ1>(d1d, sm0);
   for (int i = 0; i < DIM; ++i)
   {
      // Upper tri only, the other half is consumed in HessTranspose stages
      for (int j = i; j < DIM; ++j)
      {
         // reg --> sm0[..0]
         HessTransposeLoad3d<DIM, MQ1>(q1d, i, j, reg, sm0);
         // sm0[..0] --> sm1[..0], contracting qz -> dz
         HessTransposeZ3d<DIM, MQ1>(d1d, q1d, HessDir(i, j, 2, B, G, H),
                                    sm0, sm1);
         // sm1[..0] --> sm1[..1], contracting qy -> dy
         HessTransposeY3d<DIM, MQ1>(d1d, q1d, HessDir(i, j, 1, B, G, H), sm1);
         // sm1[..1] --> sm0[..1] accumulator, contracting qx -> dx
         HessTransposeX3d<DIM, MQ1>(d1d, q1d, HessDir(i, j, 0, B, G, H),
                                    sm1, sm0);
      }
   }
}

/// 3D Hessian transpose of component @a c of a vector field
template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorHessTranspose3d(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1], const real_t (*H)[MQ1],
   regs3d_t_t<VDIM, DIM, MQ1> &reg,
   real_t (&sm0)[MQ1][MQ1][MQ1][DIM], real_t (&sm1)[MQ1][MQ1][MQ1][DIM])
{
   static_assert(DIM == 3, "VectorHessTranspose3d requires DIM == 3");
   HessTransposeInit3d<DIM, MQ1>(d1d, sm0);
   for (int i = 0; i < DIM; ++i)
   {
      for (int j = i; j < DIM; ++j)
      {
         VectorHessTransposeLoad3d<VDIM, DIM, MQ1>(q1d, c, i, j, reg, sm0);
         HessTransposeZ3d<DIM, MQ1>(d1d, q1d, HessDir(i, j, 2, B, G, H),
                                    sm0, sm1);
         HessTransposeY3d<DIM, MQ1>(d1d, q1d, HessDir(i, j, 1, B, G, H), sm1);
         HessTransposeX3d<DIM, MQ1>(d1d, q1d, HessDir(i, j, 0, B, G, H),
                                    sm1, sm0);
      }
   }
}

/// 3D Hessian Write, from the accumulator filled by HessTranspose3d
template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void WriteHessDofs3d(
   const int d1d, const int c, const int e,
   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM], const DeviceTensor<5, real_t> &YE)
{
   MFEM_FOREACH_THREAD_DIRECT(dz, z, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, d1d)
         {
            YE(dx, dy, dz, c, e) += sm0[dz][dy][dx][1];
         }
      }
   }
   MFEM_SYNC_THREAD;
}



/// Load B1d matrix into shared memory
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void LoadB(const int D1D, const int Q1D,
                                   const ConstDeviceMatrix &b,
                                   real_t (&sB)[MQ1*MD1])
{
   const int tidz = MFEM_THREAD_ID(z);
   DeviceMatrix B(sB, D1D, Q1D);

   if (tidz == 0)
   {
      MFEM_FOREACH_THREAD(d,y,D1D)
      {
         MFEM_FOREACH_THREAD(q,x,Q1D)
         {
            B(d,q) = b(q,d);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load Bt1d matrix into shared memory
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void LoadBt(const int D1D, const int Q1D,
                                    const ConstDeviceMatrix &b,
                                    real_t (&sB)[MQ1*MD1])
{
   const int tidz = MFEM_THREAD_ID(z);
   DeviceMatrix Bt(sB, Q1D, D1D);

   if (tidz == 0)
   {
      MFEM_FOREACH_THREAD(d,y,D1D)
      {
         MFEM_FOREACH_THREAD(q,x,Q1D)
         {
            Bt(q,d) = b(q,d);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load B1d & G1d matrices into shared memory
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void LoadBG(const int D1D, const int Q1D,
                                    const ConstDeviceMatrix &b,
                                    const ConstDeviceMatrix &g,
                                    real_t (&sBG)[2][MQ1*MD1])
{
   const int tidz = MFEM_THREAD_ID(z);
   DeviceMatrix B(sBG[0], D1D, Q1D);
   DeviceMatrix G(sBG[1], D1D, Q1D);

   if (tidz == 0)
   {
      MFEM_FOREACH_THREAD(d,y,D1D)
      {
         MFEM_FOREACH_THREAD(q,x,Q1D)
         {
            B(d,q) = b(q,d);
            G(d,q) = g(q,d);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load Bt1d & Gt1d matrices into shared memory
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void LoadBGt(const int D1D, const int Q1D,
                                     const ConstDeviceMatrix &b,
                                     const ConstDeviceMatrix &g,
                                     real_t (&sBG)[2][MQ1*MD1])
{
   const int tidz = MFEM_THREAD_ID(z);
   DeviceMatrix Bt(sBG[0], Q1D, D1D);
   DeviceMatrix Gt(sBG[1], Q1D, D1D);

   if (tidz == 0)
   {
      MFEM_FOREACH_THREAD(d,y,D1D)
      {
         MFEM_FOREACH_THREAD(q,x,Q1D)
         {
            Bt(q,d) = b(q,d);
            Gt(q,d) = g(q,d);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load 2D input scalar into given DeviceMatrix
MFEM_HOST_DEVICE inline void LoadX(const int e, const int D1D,
                                   const DeviceTensor<3, const real_t> &x,
                                   DeviceMatrix &DD)
{
   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         DD(dx,dy) = x(dx,dy,e);
      }
   }
   MFEM_SYNC_THREAD;
}


/// Load 2D input scalar into shared memory
template<int MD1, int NBZ>
MFEM_HOST_DEVICE inline void LoadX(const int e, const int D1D,
                                   const DeviceTensor<3, const real_t> &x,
                                   real_t (&sX)[NBZ][MD1*MD1])
{
   const int tidz = MFEM_THREAD_ID(z);
   DeviceMatrix X(sX[tidz], D1D, D1D);
   LoadX(e, D1D, x, X);
}

/// Load 2D input scalar into shared memory, with comp
MFEM_HOST_DEVICE inline void LoadX(const int e, const int D1D, const int c,
                                   const DeviceTensor<4, const real_t> &x,
                                   DeviceMatrix &DD)
{
   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         DD(dx,dy) = x(dx,dy,c,e);
      }
   }
   MFEM_SYNC_THREAD;
}

template<int MD1, int NBZ>
MFEM_HOST_DEVICE inline void LoadX(const int e, const int D1D, const int c,
                                   const DeviceTensor<4, const real_t> &x,
                                   real_t (&sm)[NBZ][MD1*MD1])
{
   const int tidz = MFEM_THREAD_ID(z);
   DeviceMatrix DD(sm[tidz], D1D, D1D);
   LoadX(e,D1D,c,x,DD);
}

/// 2D Scalar Evaluation, 1/2
MFEM_HOST_DEVICE inline void EvalX(const int D1D, const int Q1D,
                                   ConstDeviceMatrix &B,
                                   DeviceMatrix &DD,
                                   DeviceMatrix &DQ)
{
   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         real_t u = 0.0;
         for (int dx = 0; dx < D1D; ++dx)
         {
            u += B(dx,qx) * DD(dx,dy);
         }
         DQ(dy,qx) = u;
      }
   }
   MFEM_SYNC_THREAD;
}

template<int MD1, int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void EvalX(const int D1D, const int Q1D,
                                   const real_t (&sB)[MQ1*MD1],
                                   real_t (&sDD)[NBZ][MD1*MD1],
                                   real_t (&sDQ)[NBZ][MD1*MQ1])
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix B(sB, D1D, Q1D);
   DeviceMatrix DD(sDD[tidz], D1D, D1D);
   DeviceMatrix DQ(sDQ[tidz], D1D, Q1D);
   EvalX(D1D,Q1D,B,DD,DQ);
}

/// 2D Scalar Evaluation, 2/2
MFEM_HOST_DEVICE inline void EvalY(const int D1D, const int Q1D,
                                   ConstDeviceMatrix &B,
                                   DeviceMatrix &DQ,
                                   DeviceMatrix &QQ)
{
   MFEM_FOREACH_THREAD(qy,y,Q1D)
   {
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         real_t u = 0.0;
         for (int dy = 0; dy < D1D; ++dy)
         {
            u += DQ(dy,qx) * B(dy,qy);
         }
         QQ(qx,qy) = u;
      }
   }
   MFEM_SYNC_THREAD;
}

template<int MD1, int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void EvalY(const int D1D, const int Q1D,
                                   const real_t (&sB)[MQ1*MD1],
                                   real_t (&sDQ)[NBZ][MD1*MQ1],
                                   real_t (&sQQ)[NBZ][MQ1*MQ1])
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix B(sB, D1D, Q1D);
   DeviceMatrix DQ(sDQ[tidz], D1D, Q1D);
   DeviceMatrix QQ(sQQ[tidz], Q1D, Q1D);
   EvalY(D1D,Q1D,B,DQ,QQ);
}

/// Pull 2D Scalar Evaluation
MFEM_HOST_DEVICE inline void PullEval(const int qx, const int qy,
                                      DeviceMatrix &QQ,
                                      real_t &P)
{
   P = QQ(qx,qy);
}

template<int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void PullEval(const int Q1D,
                                      const int qx, const int qy,
                                      real_t (&sQQ)[NBZ][MQ1*MQ1],
                                      real_t &P)
{
   const int tidz = MFEM_THREAD_ID(z);
   DeviceMatrix QQ(sQQ[tidz], Q1D, Q1D);
   PullEval(qx,qy,QQ,P);
}

/// Load 2D input vector into shared memory
template<int MD1, int NBZ>
MFEM_HOST_DEVICE inline void LoadX(const int e, const int D1D,
                                   const DeviceTensor<4, const real_t> &X,
                                   real_t (&sX)[2][NBZ][MD1*MD1])
{
   const int tidz = MFEM_THREAD_ID(z);
   DeviceMatrix X0(sX[0][tidz], D1D, D1D);
   DeviceMatrix X1(sX[1][tidz], D1D, D1D);

   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         X0(dx,dy) = X(dx,dy,0,e);
         X1(dx,dy) = X(dx,dy,1,e);
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Evaluation, 1/2 (only B)
template<int MD1, int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void EvalX(const int D1D, const int Q1D,
                                   const real_t (&sB)[MQ1*MD1],
                                   const real_t (&sX)[2][NBZ][MD1*MD1],
                                   real_t (&sDQ)[2][NBZ][MD1*MQ1])
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix B(sB, D1D, Q1D);
   ConstDeviceMatrix X0(sX[0][tidz], D1D, D1D);
   ConstDeviceMatrix X1(sX[1][tidz], D1D, D1D);
   DeviceMatrix DQ0(sDQ[0][tidz], Q1D, D1D);
   DeviceMatrix DQ1(sDQ[1][tidz], Q1D, D1D);

   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         real_t u[2] = {0.0, 0.0};
         for (int dx = 0; dx < D1D; ++dx)
         {
            const real_t xx = X0(dx,dy);
            const real_t xy = X1(dx,dy);
            u[0] += B(dx,qx) * xx;
            u[1] += B(dx,qx) * xy;
         }
         DQ0(qx,dy) = u[0];
         DQ1(qx,dy) = u[1];
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Evaluation, 2/2 (only B)
template<int MD1, int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void EvalY(const int D1D, const int Q1D,
                                   const real_t (&sB)[MQ1*MD1],
                                   const real_t (&sDQ)[2][NBZ][MD1*MQ1],
                                   real_t (&sQQ)[2][NBZ][MQ1*MQ1])
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix B(sB, D1D, Q1D);
   ConstDeviceMatrix DQ0(sDQ[0][tidz], Q1D, D1D);
   ConstDeviceMatrix DQ1(sDQ[1][tidz], Q1D, D1D);
   DeviceMatrix QQ0(sQQ[0][tidz], Q1D, Q1D);
   DeviceMatrix QQ1(sQQ[1][tidz], Q1D, Q1D);

   MFEM_FOREACH_THREAD(qy,y,Q1D)
   {
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         real_t u[2] = {0.0, 0.0};
         for (int dy = 0; dy < D1D; ++dy)
         {
            u[0] += DQ0(qx,dy) * B(dy,qy);
            u[1] += DQ1(qx,dy) * B(dy,qy);
         }
         QQ0(qx,qy) = u[0];
         QQ1(qx,qy) = u[1];
      }
   }
   MFEM_SYNC_THREAD;
}

/// Pull 2D Evaluation
template<int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void PullEval(const int Q1D,
                                      const int qx, const int qy,
                                      const real_t (&sQQ)[2][NBZ][MQ1*MQ1],
                                      real_t (&P)[2])
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix QQ0(sQQ[0][tidz], Q1D, Q1D);
   ConstDeviceMatrix QQ1(sQQ[1][tidz], Q1D, Q1D);

   P[0] = QQ0(qx,qy);
   P[1] = QQ1(qx,qy);
}

/// Push 2D Evaluation
template<int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void PushEval(const int Q1D,
                                      const int qx, const int qy,
                                      const real_t *P,
                                      real_t (&sQQ)[2][NBZ][MQ1*MQ1])
{
   const int tidz = MFEM_THREAD_ID(z);
   DeviceMatrix QQ0(sQQ[0][tidz], Q1D, Q1D);
   DeviceMatrix QQ1(sQQ[1][tidz], Q1D, Q1D);

   QQ0(qx,qy) = P[0];
   QQ1(qx,qy) = P[1];
}

/// 2D Transposed evaluation, 1/2
template<int MD1, int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void EvalXt(const int D1D, const int Q1D,
                                    const real_t (&sB)[MQ1*MD1],
                                    const real_t (&sQQ)[2][NBZ][MQ1*MQ1],
                                    real_t (&sDQ)[2][NBZ][MD1*MQ1])
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix Bt(sB, Q1D, D1D);
   ConstDeviceMatrix QQ0(sQQ[0][tidz], Q1D, Q1D);
   ConstDeviceMatrix QQ1(sQQ[1][tidz], Q1D, Q1D);
   DeviceMatrix DQ0(sDQ[0][tidz], Q1D, D1D);
   DeviceMatrix DQ1(sDQ[1][tidz], Q1D, D1D);

   MFEM_FOREACH_THREAD(qy,y,Q1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         real_t u[2] = {0.0, 0.0};
         for (int qx = 0; qx < Q1D; ++qx)
         {
            u[0] += QQ0(qx,qy) * Bt(qx,dx);
            u[1] += QQ1(qx,qy) * Bt(qx,dx);
         }
         DQ0(qy,dx) = u[0];
         DQ1(qy,dx) = u[1];
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Transposed evaluation, 2/2
template<int MD1, int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void EvalYt(const int D1D, const int Q1D,
                                    const real_t (&sB)[MQ1*MD1],
                                    const real_t (&sDQ)[2][NBZ][MD1*MQ1],
                                    const DeviceTensor<4> &Y, // output
                                    const int e)
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix Bt(sB, Q1D, D1D);
   ConstDeviceMatrix DQ0(sDQ[0][tidz], Q1D, D1D);
   ConstDeviceMatrix DQ1(sDQ[1][tidz], Q1D, D1D);

   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         real_t u[2] = {0.0, 0.0};
         for (int qy = 0; qy < Q1D; ++qy)
         {
            u[0] += Bt(qy,dy) * DQ0(qy,dx);
            u[1] += Bt(qy,dy) * DQ1(qy,dx);
         }
         Y(dx,dy,0,e) += u[0];
         Y(dx,dy,1,e) += u[1];
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Gradient, 1/2
template<int MD1, int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void GradX(const int D1D, const int Q1D,
                                   const real_t (&sBG)[2][MQ1*MD1],
                                   const real_t (&sX)[2][NBZ][MD1*MD1],
                                   real_t (&sDQ)[4][NBZ][MD1*MQ1])
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix B(sBG[0], D1D, Q1D);
   ConstDeviceMatrix G(sBG[1], D1D, Q1D);
   ConstDeviceMatrix X0(sX[0][tidz], D1D, D1D);
   ConstDeviceMatrix X1(sX[1][tidz], D1D, D1D);
   DeviceMatrix X0B(sDQ[0][tidz], Q1D, D1D);
   DeviceMatrix X0G(sDQ[1][tidz], Q1D, D1D);
   DeviceMatrix X1B(sDQ[2][tidz], Q1D, D1D);
   DeviceMatrix X1G(sDQ[3][tidz], Q1D, D1D);

   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         real_t u[2] = {0.0, 0.0};
         real_t v[2] = {0.0, 0.0};
         for (int dx = 0; dx < D1D; ++dx)
         {
            const real_t Bx = B(dx,qx);
            const real_t Gx = G(dx,qx);
            const real_t x0 = X0(dx,dy);
            const real_t x1 = X1(dx,dy);
            u[0] += Bx * x0;
            v[0] += Gx * x0;
            u[1] += Bx * x1;
            v[1] += Gx * x1;
         }
         X0B(qx,dy) = u[0];
         X0G(qx,dy) = v[0];
         X1B(qx,dy) = u[1];
         X1G(qx,dy) = v[1];
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Gradient, 2/2
template<int MD1, int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void GradY(const int D1D, const int Q1D,
                                   const real_t (&sBG)[2][MQ1*MD1],
                                   const real_t (&sDQ)[4][NBZ][MD1*MQ1],
                                   real_t (&sQQ)[4][NBZ][MQ1*MQ1])
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix B(sBG[0], D1D, Q1D);
   ConstDeviceMatrix G(sBG[1], D1D, Q1D);
   ConstDeviceMatrix X0B(sDQ[0][tidz], Q1D, D1D);
   ConstDeviceMatrix X0G(sDQ[1][tidz], Q1D, D1D);
   ConstDeviceMatrix X1B(sDQ[2][tidz], Q1D, D1D);
   ConstDeviceMatrix X1G(sDQ[3][tidz], Q1D, D1D);
   DeviceMatrix X0GB(sQQ[0][tidz], Q1D, Q1D);
   DeviceMatrix X0BG(sQQ[1][tidz], Q1D, Q1D);
   DeviceMatrix X1GB(sQQ[2][tidz], Q1D, Q1D);
   DeviceMatrix X1BG(sQQ[3][tidz], Q1D, Q1D);

   MFEM_FOREACH_THREAD(qy,y,Q1D)
   {
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         real_t u[2] = {0.0, 0.0};
         real_t v[2] = {0.0, 0.0};
         for (int dy = 0; dy < D1D; ++dy)
         {
            const real_t By = B(dy,qy);
            const real_t Gy = G(dy,qy);
            u[0] += X0G(qx,dy) * By;
            v[0] += X0B(qx,dy) * Gy;
            u[1] += X1G(qx,dy) * By;
            v[1] += X1B(qx,dy) * Gy;
         }
         X0GB(qx,qy) = u[0];
         X0BG(qx,qy) = v[0];
         X1GB(qx,qy) = u[1];
         X1BG(qx,qy) = v[1];
      }
   }
   MFEM_SYNC_THREAD;
}

/// Pull 2D Gradient
template<int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void PullGrad(const int Q1D,
                                      const int qx, const int qy,
                                      const real_t (&sQQ)[4][NBZ][MQ1*MQ1],
                                      real_t *Jpr)
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix X0GB(sQQ[0][tidz], Q1D, Q1D);
   ConstDeviceMatrix X0BG(sQQ[1][tidz], Q1D, Q1D);
   ConstDeviceMatrix X1GB(sQQ[2][tidz], Q1D, Q1D);
   ConstDeviceMatrix X1BG(sQQ[3][tidz], Q1D, Q1D);

   Jpr[0] = X0GB(qx,qy);
   Jpr[1] = X1GB(qx,qy);
   Jpr[2] = X0BG(qx,qy);
   Jpr[3] = X1BG(qx,qy);
}

/// Push 2D Gradient
template<int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void PushGrad(const int Q1D,
                                      const int qx, const int qy,
                                      const real_t *A,
                                      real_t (&sQQ)[4][NBZ][MQ1*MQ1])
{
   const int tidz = MFEM_THREAD_ID(z);
   DeviceMatrix X0GB(sQQ[0][tidz], Q1D, Q1D);
   DeviceMatrix X0BG(sQQ[1][tidz], Q1D, Q1D);
   DeviceMatrix X1GB(sQQ[2][tidz], Q1D, Q1D);
   DeviceMatrix X1BG(sQQ[3][tidz], Q1D, Q1D);

   X0GB(qx,qy) = A[0];
   X1GB(qx,qy) = A[2];
   X0BG(qx,qy) = A[1];
   X1BG(qx,qy) = A[3];
}

/// 2D Transposed gradient, 1/2
template<int MD1, int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void GradYt(const int D1D, const int Q1D,
                                    const real_t (&sBG)[2][MQ1*MD1],
                                    const real_t (&GQ)[4][NBZ][MQ1*MQ1],
                                    real_t (&GD)[4][NBZ][MD1*MQ1])
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix Bt(sBG[0], Q1D, D1D);
   ConstDeviceMatrix Gt(sBG[1], Q1D, D1D);
   ConstDeviceMatrix QQx0(GQ[0][tidz], Q1D, Q1D);
   ConstDeviceMatrix QQx1(GQ[1][tidz], Q1D, Q1D);
   ConstDeviceMatrix QQy0(GQ[2][tidz], Q1D, Q1D);
   ConstDeviceMatrix QQy1(GQ[3][tidz], Q1D, Q1D);
   DeviceMatrix DQxB(GD[0][tidz], Q1D, D1D);
   DeviceMatrix DQxG(GD[1][tidz], Q1D, D1D);
   DeviceMatrix DQyB(GD[2][tidz], Q1D, D1D);
   DeviceMatrix DQyG(GD[3][tidz], Q1D, D1D);

   MFEM_FOREACH_THREAD(qy,y,Q1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         real_t u[2] = {0.0, 0.0};
         real_t v[2] = {0.0, 0.0};
         for (int qx = 0; qx < Q1D; ++qx)
         {
            u[0] += Gt(qx,dx) * QQx0(qx,qy);
            u[1] += Gt(qx,dx) * QQy0(qx,qy);
            v[0] += Bt(qx,dx) * QQx1(qx,qy);
            v[1] += Bt(qx,dx) * QQy1(qx,qy);
         }
         DQxB(qy,dx) = u[0];
         DQyB(qy,dx) = u[1];
         DQxG(qy,dx) = v[0];
         DQyG(qy,dx) = v[1];
      }
   }
   MFEM_SYNC_THREAD;
}

/// 2D Transposed gradient, 2/2
template<int MD1, int MQ1, int NBZ>
MFEM_HOST_DEVICE inline void GradXt(const int D1D, const int Q1D,
                                    const real_t (&sBG)[2][MQ1*MD1],
                                    const real_t (&GD)[4][NBZ][MD1*MQ1],
                                    const DeviceTensor<4> &Y, // output
                                    const int e)
{
   const int tidz = MFEM_THREAD_ID(z);
   ConstDeviceMatrix Bt(sBG[0], Q1D, D1D);
   ConstDeviceMatrix Gt(sBG[1], Q1D, D1D);
   ConstDeviceMatrix DQxB(GD[0][tidz], Q1D, D1D);
   ConstDeviceMatrix DQxG(GD[1][tidz], Q1D, D1D);
   ConstDeviceMatrix DQyB(GD[2][tidz], Q1D, D1D);
   ConstDeviceMatrix DQyG(GD[3][tidz], Q1D, D1D);

   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         real_t u[2] = {0.0, 0.0};
         real_t v[2] = {0.0, 0.0};
         for (int qy = 0; qy < Q1D; ++qy)
         {
            u[0] += DQxB(qy,dx) * Bt(qy,dy);
            u[1] += DQyB(qy,dx) * Bt(qy,dy);
            v[0] += DQxG(qy,dx) * Gt(qy,dy);
            v[1] += DQyG(qy,dx) * Gt(qy,dy);
         }
         Y(dx,dy,0,e) += u[0] + v[0];
         Y(dx,dy,1,e) += u[1] + v[1];
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load 3D scalar input vector into shared memory
MFEM_HOST_DEVICE inline void LoadX(const int e, const int D1D,
                                   const DeviceTensor<4, const real_t> &x,
                                   DeviceCube &X)
{
   MFEM_FOREACH_THREAD(dz,z,D1D)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            X(dx,dy,dz) = x(dx,dy,dz,e);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template<int MD1>
MFEM_HOST_DEVICE inline void LoadX(const int e, const int D1D,
                                   const DeviceTensor<4, const real_t> &x,
                                   real_t (&sm)[MD1*MD1*MD1])
{
   DeviceCube X(sm, D1D,D1D,D1D);
   LoadX(e,D1D,x,X);
}

/// Load 3D scalar input vector into shared memory, with comp & DeviceTensor
MFEM_HOST_DEVICE inline void LoadX(const int e, const int D1D, const int c,
                                   const DeviceTensor<5, const real_t> &x,
                                   DeviceTensor<3> &X)
{
   MFEM_FOREACH_THREAD(dz,z,D1D)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            X(dx,dy,dz) = x(dx,dy,dz,c,e);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Load 3D scalar input vector into shared memory, with comp & pointer
template<int MD1>
MFEM_HOST_DEVICE inline void LoadX(const int e, const int D1D, const int c,
                                   const DeviceTensor<5, const real_t> &x,
                                   real_t (&sm)[MD1*MD1*MD1])
{
   DeviceCube X(sm, D1D, D1D, D1D);
   return LoadX<MD1>(e,D1D,c,x,X);
}

/// 3D Scalar Evaluation, 1/3
MFEM_HOST_DEVICE inline void EvalX(const int D1D, const int Q1D,
                                   ConstDeviceMatrix &B,
                                   const DeviceCube &DDD,
                                   DeviceCube &DDQ)
{
   MFEM_FOREACH_THREAD(dz,z,D1D)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            real_t u = 0.0;
            for (int dx = 0; dx < D1D; ++dx)
            {
               const real_t Bx = B(dx,qx);
               u += Bx * DDD(dx,dy,dz);
            }
            DDQ(dz,dy,qx) = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void EvalX(const int D1D, const int Q1D,
                                   const real_t (&sB)[MQ1*MD1],
                                   const real_t (&sDDD)[MD1*MD1*MD1],
                                   real_t (&sDDQ)[MD1*MD1*MQ1])
{
   ConstDeviceMatrix B(sB, D1D, Q1D);
   const DeviceCube DDD(sDDD, D1D, D1D, D1D);
   DeviceCube DDQ(sDDQ, Q1D, D1D, D1D);
   EvalX(D1D,Q1D,B,DDD,DDQ);
}

/// 3D Scalar Evaluation, 2/3
MFEM_HOST_DEVICE inline void EvalY(const int D1D, const int Q1D,
                                   ConstDeviceMatrix &B,
                                   const DeviceCube &DDQ,
                                   DeviceCube &DQQ)
{
   MFEM_FOREACH_THREAD(dz,z,D1D)
   {
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            real_t u = 0.0;
            for (int dy = 0; dy < D1D; ++dy)
            {
               const real_t By = B(dy,qy);
               u += DDQ(dz,dy,qx) * By;
            }
            DQQ(dz,qy,qx) = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void EvalY(const int D1D, const int Q1D,
                                   const real_t (&sB)[MQ1*MD1],
                                   const real_t (&sDDQ)[MD1*MD1*MQ1],
                                   real_t (&sDQQ)[MD1*MQ1*MQ1])
{
   ConstDeviceMatrix B(sB, D1D, Q1D);
   const DeviceCube DDQ(sDDQ, Q1D, D1D, D1D);
   DeviceCube DQQ(sDQQ, Q1D, Q1D, D1D);
   EvalY(D1D,Q1D,B,DDQ,DQQ);
}

/// 3D Scalar Evaluation, 3/3
MFEM_HOST_DEVICE inline void EvalZ(const int D1D, const int Q1D,
                                   ConstDeviceMatrix &B,
                                   const DeviceCube &DQQ,
                                   DeviceCube &QQQ)
{
   MFEM_FOREACH_THREAD(qz,z,Q1D)
   {
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            real_t u = 0.0;
            for (int dz = 0; dz < D1D; ++dz)
            {
               const real_t Bz = B(dz,qz);
               u += DQQ(dz,qy,qx) * Bz;
            }
            QQQ(qz,qy,qx) = u;
         }
      }
   }
   MFEM_SYNC_THREAD;
}

template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void EvalZ(const int D1D, const int Q1D,
                                   const real_t (&sB)[MQ1*MD1],
                                   const real_t (&sDQQ)[MD1*MQ1*MQ1],
                                   real_t (&sQQQ)[MQ1*MQ1*MQ1])
{
   ConstDeviceMatrix B(sB, D1D, Q1D);
   const DeviceCube DQQ(sDQQ, Q1D, Q1D, D1D);
   DeviceCube QQQ(sQQQ, Q1D, Q1D, Q1D);
   EvalZ(D1D,Q1D,B,DQQ,QQQ);
}

/// Pull 3D Scalar Evaluation
MFEM_HOST_DEVICE inline void PullEval(const int x, const int y, const int z,
                                      const DeviceCube &QQQ,
                                      real_t &X)
{
   X = QQQ(z,y,x);
}

template<int MQ1>
MFEM_HOST_DEVICE inline void PullEval(const int Q1D,
                                      const int x, const int y, const int z,
                                      const real_t (&sQQQ)[MQ1*MQ1*MQ1],
                                      real_t &X)
{
   const DeviceCube QQQ(sQQQ, Q1D, Q1D, Q1D);
   PullEval(x,y,z,QQQ,X);
}

/// Load 3D input vector into shared memory
template<int MD1>
MFEM_HOST_DEVICE inline void LoadX(const int e, const int D1D,
                                   const DeviceTensor<5, const real_t> &X,
                                   real_t (*sm)[MD1*MD1*MD1])
{
   DeviceCube Xx(sm[0], D1D, D1D, D1D);
   DeviceCube Xy(sm[1], D1D, D1D, D1D);
   DeviceCube Xz(sm[2], D1D, D1D, D1D);

   MFEM_FOREACH_THREAD(dz,z,D1D)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            Xx(dx,dy,dz) = X(dx,dy,dz,0,e);
            Xy(dx,dy,dz) = X(dx,dy,dz,1,e);
            Xz(dx,dy,dz) = X(dx,dy,dz,2,e);
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Vector Evaluation, 1/3 (only B)
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void EvalX(const int D1D, const int Q1D,
                                   const real_t (&sB)[MQ1*MD1],
                                   const real_t (&sDDD)[3][MD1*MD1*MD1],
                                   real_t (&sDDQ)[3][MD1*MD1*MQ1])
{
   ConstDeviceMatrix B(sB, D1D, Q1D);
   ConstDeviceCube Xx(sDDD[0], D1D, D1D, D1D);
   ConstDeviceCube Xy(sDDD[1], D1D, D1D, D1D);
   ConstDeviceCube Xz(sDDD[2], D1D, D1D, D1D);
   DeviceCube XxB(sDDQ[0], Q1D, D1D, D1D);
   DeviceCube XyB(sDDQ[1], Q1D, D1D, D1D);
   DeviceCube XzB(sDDQ[2], Q1D, D1D, D1D);

   MFEM_FOREACH_THREAD(dz,z,D1D)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            for (int dx = 0; dx < D1D; ++dx)
            {
               const real_t Bx = B(dx,qx);
               u[0] += Bx * Xx(dx,dy,dz);
               u[1] += Bx * Xy(dx,dy,dz);
               u[2] += Bx * Xz(dx,dy,dz);
            }
            XxB(qx,dy,dz) = u[0];
            XyB(qx,dy,dz) = u[1];
            XzB(qx,dy,dz) = u[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Vector Evaluation, 2/3 (only B)
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void EvalY(const int D1D, const int Q1D,
                                   const real_t (&sB)[MQ1*MD1],
                                   const real_t (&sDDQ)[3][MD1*MD1*MQ1],
                                   real_t (&sDQQ)[3][MD1*MQ1*MQ1])
{
   ConstDeviceMatrix B(sB, D1D, Q1D);
   ConstDeviceCube XxB(sDDQ[0], Q1D, D1D, D1D);
   ConstDeviceCube XyB(sDDQ[1], Q1D, D1D, D1D);
   ConstDeviceCube XzB(sDDQ[2], Q1D, D1D, D1D);
   DeviceCube XxBB(sDQQ[0], Q1D, Q1D, D1D);
   DeviceCube XyBB(sDQQ[1], Q1D, Q1D, D1D);
   DeviceCube XzBB(sDQQ[2], Q1D, Q1D, D1D);

   MFEM_FOREACH_THREAD(dz,z,D1D)
   {
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            for (int dy = 0; dy < D1D; ++dy)
            {
               const real_t By = B(dy,qy);
               u[0] += XxB(qx,dy,dz) * By;
               u[1] += XyB(qx,dy,dz) * By;
               u[2] += XzB(qx,dy,dz) * By;
            }
            XxBB(qx,qy,dz) = u[0];
            XyBB(qx,qy,dz) = u[1];
            XzBB(qx,qy,dz) = u[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Vector Evaluation, 3/3 (only B)
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void EvalZ(const int D1D, const int Q1D,
                                   const real_t (&sB)[MQ1*MD1],
                                   const real_t (&sDQQ)[3][MD1*MQ1*MQ1],
                                   real_t (&sQQQ)[3][MQ1*MQ1*MQ1])
{
   ConstDeviceMatrix B(sB, D1D, Q1D);
   ConstDeviceCube XxBB(sDQQ[0], Q1D, Q1D, D1D);
   ConstDeviceCube XyBB(sDQQ[1], Q1D, Q1D, D1D);
   ConstDeviceCube XzBB(sDQQ[2], Q1D, Q1D, D1D);
   DeviceCube XxBBB(sQQQ[0], Q1D, Q1D, Q1D);
   DeviceCube XyBBB(sQQQ[1], Q1D, Q1D, Q1D);
   DeviceCube XzBBB(sQQQ[2], Q1D, Q1D, Q1D);

   MFEM_FOREACH_THREAD(qz,z,Q1D)
   {
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            for (int dz = 0; dz < D1D; ++dz)
            {
               const real_t Bz = B(dz,qz);
               u[0] += XxBB(qx,qy,dz) * Bz;
               u[1] += XyBB(qx,qy,dz) * Bz;
               u[2] += XzBB(qx,qy,dz) * Bz;
            }
            XxBBB(qx,qy,qz) = u[0];
            XyBBB(qx,qy,qz) = u[1];
            XzBBB(qx,qy,qz) = u[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Pull 3D Vector Evaluation
template<int MQ1>
MFEM_HOST_DEVICE inline void PullEval(const int Q1D,
                                      const int x, const int y, const int z,
                                      const real_t (&sQQQ)[3][MQ1*MQ1*MQ1],
                                      real_t (&X)[3])
{
   ConstDeviceCube XxBBB(sQQQ[0], Q1D, Q1D, Q1D);
   ConstDeviceCube XyBBB(sQQQ[1], Q1D, Q1D, Q1D);
   ConstDeviceCube XzBBB(sQQQ[2], Q1D, Q1D, Q1D);

   X[0] = XxBBB(x,y,z);
   X[1] = XyBBB(x,y,z);
   X[2] = XzBBB(x,y,z);
}

/// Push 3D Vector Evaluation
template<int MQ1>
MFEM_HOST_DEVICE inline void PushEval(const int Q1D,
                                      const int x, const int y, const int z,
                                      const real_t (&A)[3],
                                      real_t (&sQQQ)[3][MQ1*MQ1*MQ1])
{
   DeviceCube XxBBB(sQQQ[0], Q1D, Q1D, Q1D);
   DeviceCube XyBBB(sQQQ[1], Q1D, Q1D, Q1D);
   DeviceCube XzBBB(sQQQ[2], Q1D, Q1D, Q1D);

   XxBBB(x,y,z) = A[0];
   XyBBB(x,y,z) = A[1];
   XzBBB(x,y,z) = A[2];
}

/// 3D Transposed Vector Evaluation, 1/3
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void EvalXt(const int D1D, const int Q1D,
                                    const real_t (&sB)[MQ1*MD1],
                                    const real_t (&sQQQ)[3][MQ1*MQ1*MQ1],
                                    real_t (&sDQQ)[3][MD1*MQ1*MQ1])
{
   ConstDeviceMatrix Bt(sB, Q1D, D1D);
   ConstDeviceCube XxBBB(sQQQ[0], Q1D, Q1D, Q1D);
   ConstDeviceCube XyBBB(sQQQ[1], Q1D, Q1D, Q1D);
   ConstDeviceCube XzBBB(sQQQ[2], Q1D, Q1D, Q1D);
   DeviceCube XxBB(sDQQ[0], Q1D, Q1D, D1D);
   DeviceCube XyBB(sDQQ[1], Q1D, Q1D, D1D);
   DeviceCube XzBB(sDQQ[2], Q1D, Q1D, D1D);

   MFEM_FOREACH_THREAD(qz,z,Q1D)
   {
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            for (int qx = 0; qx < Q1D; ++qx)
            {
               const real_t Btx = Bt(qx,dx);
               u[0] += XxBBB(qx,qy,qz) * Btx;
               u[1] += XyBBB(qx,qy,qz) * Btx;
               u[2] += XzBBB(qx,qy,qz) * Btx;
            }
            XxBB(qz,qy,dx) = u[0];
            XyBB(qz,qy,dx) = u[1];
            XzBB(qz,qy,dx) = u[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Transposed Vector Evaluation, 2/3
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void EvalYt(const int D1D, const int Q1D,
                                    const real_t (&sB)[MQ1*MD1],
                                    const real_t (&sDQQ)[3][MD1*MQ1*MQ1],
                                    real_t (&sDDQ)[3][MD1*MD1*MQ1])
{
   ConstDeviceMatrix Bt(sB, Q1D, D1D);
   ConstDeviceCube XxBB(sDQQ[0], Q1D, Q1D, D1D);
   ConstDeviceCube XyBB(sDQQ[1], Q1D, Q1D, D1D);
   ConstDeviceCube XzBB(sDQQ[2], Q1D, Q1D, D1D);
   DeviceCube XxB(sDDQ[0], Q1D, D1D, D1D);
   DeviceCube XyB(sDDQ[1], Q1D, D1D, D1D);
   DeviceCube XzB(sDDQ[2], Q1D, D1D, D1D);

   MFEM_FOREACH_THREAD(qz,z,Q1D)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            for (int qy = 0; qy < Q1D; ++qy)
            {
               const real_t Bty = Bt(qy,dy);
               u[0] += XxBB(qz,qy,dx) * Bty;
               u[1] += XyBB(qz,qy,dx) * Bty;
               u[2] += XzBB(qz,qy,dx) * Bty;

            }
            XxB(qz,dy,dx) = u[0];
            XyB(qz,dy,dx) = u[1];
            XzB(qz,dy,dx)= u[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Transposed Vector Evaluation, 3/3
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void EvalZt(const int D1D, const int Q1D,
                                    const real_t (&sB)[MQ1*MD1],
                                    const real_t (&sDDQ)[3][MD1*MD1*MQ1],
                                    const DeviceTensor<5> &Y, // output
                                    const int e)
{
   ConstDeviceMatrix Bt(sB, Q1D, D1D);
   ConstDeviceCube XxB(sDDQ[0], Q1D, D1D, D1D);
   ConstDeviceCube XyB(sDDQ[1], Q1D, D1D, D1D);
   ConstDeviceCube XzB(sDDQ[2], Q1D, D1D, D1D);

   MFEM_FOREACH_THREAD(dz,z,D1D)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            for (int qz = 0; qz < Q1D; ++qz)
            {
               const real_t Btz = Bt(qz,dz);
               u[0] += XxB(qz,dy,dx) * Btz;
               u[1] += XyB(qz,dy,dx) * Btz;
               u[2] += XzB(qz,dy,dx) * Btz;
            }
            Y(dx,dy,dz,0,e) += u[0];
            Y(dx,dy,dz,1,e) += u[1];
            Y(dx,dy,dz,2,e) += u[2];
         }
      }
   }
}

/// 3D Gradient, 1/3
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void GradX(const int D1D, const int Q1D,
                                   const real_t (*sBG)[MQ1*MD1],
                                   const real_t (*sDDD)[MD1*MD1*MD1],
                                   real_t (*sDDQ)[MD1*MD1*MQ1])
{
   ConstDeviceMatrix B(sBG[0], D1D, Q1D);
   ConstDeviceMatrix G(sBG[1], D1D, Q1D);
   ConstDeviceCube Xx(sDDD[0], D1D, D1D, D1D);
   ConstDeviceCube Xy(sDDD[1], D1D, D1D, D1D);
   ConstDeviceCube Xz(sDDD[2], D1D, D1D, D1D);
   DeviceCube XxB(sDDQ[0], Q1D, D1D, D1D);
   DeviceCube XxG(sDDQ[1], Q1D, D1D, D1D);
   DeviceCube XyB(sDDQ[2], Q1D, D1D, D1D);
   DeviceCube XyG(sDDQ[3], Q1D, D1D, D1D);
   DeviceCube XzB(sDDQ[4], Q1D, D1D, D1D);
   DeviceCube XzG(sDDQ[5], Q1D, D1D, D1D);

   MFEM_FOREACH_THREAD(dz,z,D1D)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            real_t v[3] = {0.0, 0.0, 0.0};
            for (int dx = 0; dx < D1D; ++dx)
            {
               const real_t xx = Xx(dx,dy,dz);
               const real_t xy = Xy(dx,dy,dz);
               const real_t xz = Xz(dx,dy,dz);
               const real_t Bx = B(dx,qx);
               const real_t Gx = G(dx,qx);
               u[0] += Bx * xx;
               u[1] += Bx * xy;
               u[2] += Bx * xz;

               v[0] += Gx * xx;
               v[1] += Gx * xy;
               v[2] += Gx * xz;
            }
            XxB(qx,dy,dz) = u[0];
            XyB(qx,dy,dz) = u[1];
            XzB(qx,dy,dz) = u[2];

            XxG(qx,dy,dz) = v[0];
            XyG(qx,dy,dz) = v[1];
            XzG(qx,dy,dz) = v[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Gradient, 2/3
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void GradY(const int D1D, const int Q1D,
                                   const real_t (*sBG)[MQ1*MD1],
                                   const real_t (*sDDQ)[MD1*MD1*MQ1],
                                   real_t (*sDQQ)[MD1*MQ1*MQ1])
{
   ConstDeviceMatrix B(sBG[0], D1D, Q1D);
   ConstDeviceMatrix G(sBG[1], D1D, Q1D);
   ConstDeviceCube XxB(sDDQ[0], Q1D, D1D, D1D);
   ConstDeviceCube XxG(sDDQ[1], Q1D, D1D, D1D);
   ConstDeviceCube XyB(sDDQ[2], Q1D, D1D, D1D);
   ConstDeviceCube XyG(sDDQ[3], Q1D, D1D, D1D);
   ConstDeviceCube XzB(sDDQ[4], Q1D, D1D, D1D);
   ConstDeviceCube XzG(sDDQ[5], Q1D, D1D, D1D);
   DeviceCube XxBB(sDQQ[0], Q1D, Q1D, D1D);
   DeviceCube XxBG(sDQQ[1], Q1D, Q1D, D1D);
   DeviceCube XxGB(sDQQ[2], Q1D, Q1D, D1D);
   DeviceCube XyBB(sDQQ[3], Q1D, Q1D, D1D);
   DeviceCube XyBG(sDQQ[4], Q1D, Q1D, D1D);
   DeviceCube XyGB(sDQQ[5], Q1D, Q1D, D1D);
   DeviceCube XzBB(sDQQ[6], Q1D, Q1D, D1D);
   DeviceCube XzBG(sDQQ[7], Q1D, Q1D, D1D);
   DeviceCube XzGB(sDQQ[8], Q1D, Q1D, D1D);

   MFEM_FOREACH_THREAD(dz,z,D1D)
   {
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            real_t v[3] = {0.0, 0.0, 0.0};
            real_t w[3] = {0.0, 0.0, 0.0};
            for (int dy = 0; dy < D1D; ++dy)
            {
               const real_t By = B(dy,qy);
               const real_t Gy = G(dy,qy);

               u[0] += XxB(qx,dy,dz) * By;
               u[1] += XyB(qx,dy,dz) * By;
               u[2] += XzB(qx,dy,dz) * By;

               v[0] += XxG(qx,dy,dz) * By;
               v[1] += XyG(qx,dy,dz) * By;
               v[2] += XzG(qx,dy,dz) * By;

               w[0] += XxB(qx,dy,dz) * Gy;
               w[1] += XyB(qx,dy,dz) * Gy;
               w[2] += XzB(qx,dy,dz) * Gy;
            }
            XxBB(qx,qy,dz) = u[0];
            XyBB(qx,qy,dz) = u[1];
            XzBB(qx,qy,dz) = u[2];

            XxBG(qx,qy,dz) = v[0];
            XyBG(qx,qy,dz) = v[1];
            XzBG(qx,qy,dz) = v[2];

            XxGB(qx,qy,dz) = w[0];
            XyGB(qx,qy,dz) = w[1];
            XzGB(qx,qy,dz) = w[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Gradient, 3/3
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void GradZ(const int D1D, const int Q1D,
                                   const real_t (*sBG)[MQ1*MD1],
                                   const real_t (*sDQQ)[MD1*MQ1*MQ1],
                                   real_t (*sQQQ)[MQ1*MQ1*MQ1])
{
   ConstDeviceMatrix B(sBG[0], D1D, Q1D);
   ConstDeviceMatrix G(sBG[1], D1D, Q1D);
   ConstDeviceCube XxBB(sDQQ[0], Q1D, Q1D, D1D);
   ConstDeviceCube XxBG(sDQQ[1], Q1D, Q1D, D1D);
   ConstDeviceCube XxGB(sDQQ[2], Q1D, Q1D, D1D);
   ConstDeviceCube XyBB(sDQQ[3], Q1D, Q1D, D1D);
   ConstDeviceCube XyBG(sDQQ[4], Q1D, Q1D, D1D);
   ConstDeviceCube XyGB(sDQQ[5], Q1D, Q1D, D1D);
   ConstDeviceCube XzBB(sDQQ[6], Q1D, Q1D, D1D);
   ConstDeviceCube XzBG(sDQQ[7], Q1D, Q1D, D1D);
   ConstDeviceCube XzGB(sDQQ[8], Q1D, Q1D, D1D);
   DeviceCube XxBBG(sQQQ[0], Q1D, Q1D, Q1D);
   DeviceCube XxBGB(sQQQ[1], Q1D, Q1D, Q1D);
   DeviceCube XxGBB(sQQQ[2], Q1D, Q1D, Q1D);
   DeviceCube XyBBG(sQQQ[3], Q1D, Q1D, Q1D);
   DeviceCube XyBGB(sQQQ[4], Q1D, Q1D, Q1D);
   DeviceCube XyGBB(sQQQ[5], Q1D, Q1D, Q1D);
   DeviceCube XzBBG(sQQQ[6], Q1D, Q1D, Q1D);
   DeviceCube XzBGB(sQQQ[7], Q1D, Q1D, Q1D);
   DeviceCube XzGBB(sQQQ[8], Q1D, Q1D, Q1D);

   MFEM_FOREACH_THREAD(qz,z,Q1D)
   {
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            real_t v[3] = {0.0, 0.0, 0.0};
            real_t w[3] = {0.0, 0.0, 0.0};
            for (int dz = 0; dz < D1D; ++dz)
            {
               const real_t Bz = B(dz,qz);
               const real_t Gz = G(dz,qz);

               u[0] += XxBG(qx,qy,dz) * Bz;
               u[1] += XyBG(qx,qy,dz) * Bz;
               u[2] += XzBG(qx,qy,dz) * Bz;

               v[0] += XxGB(qx,qy,dz) * Bz;
               v[1] += XyGB(qx,qy,dz) * Bz;
               v[2] += XzGB(qx,qy,dz) * Bz;

               w[0] += XxBB(qx,qy,dz) * Gz;
               w[1] += XyBB(qx,qy,dz) * Gz;
               w[2] += XzBB(qx,qy,dz) * Gz;
            }
            XxBBG(qx,qy,qz) = u[0];
            XyBBG(qx,qy,qz) = u[1];
            XzBBG(qx,qy,qz) = u[2];

            XxBGB(qx,qy,qz) = v[0];
            XyBGB(qx,qy,qz) = v[1];
            XzBGB(qx,qy,qz) = v[2];

            XxGBB(qx,qy,qz)= w[0];
            XyGBB(qx,qy,qz) = w[1];
            XzGBB(qx,qy,qz) = w[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// Pull 3D Gradient
template<int MQ1>
MFEM_HOST_DEVICE inline void PullGrad(const int Q1D,
                                      const int x, const int y, const int z,
                                      const real_t (*sQQQ)[MQ1*MQ1*MQ1],
                                      real_t *Jpr)
{
   ConstDeviceCube XxBBG(sQQQ[0], Q1D, Q1D, Q1D);
   ConstDeviceCube XxBGB(sQQQ[1], Q1D, Q1D, Q1D);
   ConstDeviceCube XxGBB(sQQQ[2], Q1D, Q1D, Q1D);
   ConstDeviceCube XyBBG(sQQQ[3], Q1D, Q1D, Q1D);
   ConstDeviceCube XyBGB(sQQQ[4], Q1D, Q1D, Q1D);
   ConstDeviceCube XyGBB(sQQQ[5], Q1D, Q1D, Q1D);
   ConstDeviceCube XzBBG(sQQQ[6], Q1D, Q1D, Q1D);
   ConstDeviceCube XzBGB(sQQQ[7], Q1D, Q1D, Q1D);
   ConstDeviceCube XzGBB(sQQQ[8], Q1D, Q1D, Q1D);

   Jpr[0] = XxBBG(x,y,z);
   Jpr[3] = XxBGB(x,y,z);
   Jpr[6] = XxGBB(x,y,z);
   Jpr[1] = XyBBG(x,y,z);
   Jpr[4] = XyBGB(x,y,z);
   Jpr[7] = XyGBB(x,y,z);
   Jpr[2] = XzBBG(x,y,z);
   Jpr[5] = XzBGB(x,y,z);
   Jpr[8] = XzGBB(x,y,z);
}

/// Push 3D Gradient
template<int MQ1>
MFEM_HOST_DEVICE inline void PushGrad(const int Q1D,
                                      const int x, const int y, const int z,
                                      const real_t *A,
                                      real_t (&sQQQ)[9][MQ1*MQ1*MQ1])
{
   DeviceCube XxBBG(sQQQ[0], Q1D, Q1D, Q1D);
   DeviceCube XxBGB(sQQQ[1], Q1D, Q1D, Q1D);
   DeviceCube XxGBB(sQQQ[2], Q1D, Q1D, Q1D);
   DeviceCube XyBBG(sQQQ[3], Q1D, Q1D, Q1D);
   DeviceCube XyBGB(sQQQ[4], Q1D, Q1D, Q1D);
   DeviceCube XyGBB(sQQQ[5], Q1D, Q1D, Q1D);
   DeviceCube XzBBG(sQQQ[6], Q1D, Q1D, Q1D);
   DeviceCube XzBGB(sQQQ[7], Q1D, Q1D, Q1D);
   DeviceCube XzGBB(sQQQ[8], Q1D, Q1D, Q1D);

   XxBBG(x,y,z) = A[0];
   XxBGB(x,y,z) = A[1];
   XxGBB(x,y,z) = A[2];
   XyBBG(x,y,z) = A[3];
   XyBGB(x,y,z) = A[4];
   XyGBB(x,y,z) = A[5];
   XzBBG(x,y,z) = A[6];
   XzBGB(x,y,z) = A[7];
   XzGBB(x,y,z) = A[8];
}

/// 3D Transposed Gradient, 1/3
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void GradZt(const int D1D, const int Q1D,
                                    const real_t (&sBG)[2][MQ1*MD1],
                                    const real_t (&sQQQ)[9][MQ1*MQ1*MQ1],
                                    real_t (&sDQQ)[9][MD1*MQ1*MQ1])
{

   ConstDeviceMatrix Bt(sBG[0], Q1D, D1D);
   ConstDeviceMatrix Gt(sBG[1], Q1D, D1D);
   ConstDeviceCube XxBBG(sQQQ[0], Q1D, Q1D, Q1D);
   ConstDeviceCube XxBGB(sQQQ[1], Q1D, Q1D, Q1D);
   ConstDeviceCube XxGBB(sQQQ[2], Q1D, Q1D, Q1D);
   ConstDeviceCube XyBBG(sQQQ[3], Q1D, Q1D, Q1D);
   ConstDeviceCube XyBGB(sQQQ[4], Q1D, Q1D, Q1D);
   ConstDeviceCube XyGBB(sQQQ[5], Q1D, Q1D, Q1D);
   ConstDeviceCube XzBBG(sQQQ[6], Q1D, Q1D, Q1D);
   ConstDeviceCube XzBGB(sQQQ[7], Q1D, Q1D, Q1D);
   ConstDeviceCube XzGBB(sQQQ[8], Q1D, Q1D, Q1D);
   DeviceCube XxBB(sDQQ[0], Q1D, Q1D, D1D);
   DeviceCube XxBG(sDQQ[1], Q1D, Q1D, D1D);
   DeviceCube XxGB(sDQQ[2], Q1D, Q1D, D1D);
   DeviceCube XyBB(sDQQ[3], Q1D, Q1D, D1D);
   DeviceCube XyBG(sDQQ[4], Q1D, Q1D, D1D);
   DeviceCube XyGB(sDQQ[5], Q1D, Q1D, D1D);
   DeviceCube XzBB(sDQQ[6], Q1D, Q1D, D1D);
   DeviceCube XzBG(sDQQ[7], Q1D, Q1D, D1D);
   DeviceCube XzGB(sDQQ[8], Q1D, Q1D, D1D);

   MFEM_FOREACH_THREAD(qz,z,Q1D)
   {
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            real_t v[3] = {0.0, 0.0, 0.0};
            real_t w[3] = {0.0, 0.0, 0.0};
            for (int qx = 0; qx < Q1D; ++qx)
            {
               const real_t Btx = Bt(qx,dx);
               const real_t Gtx = Gt(qx,dx);

               u[0] += XxBBG(qx,qy,qz) * Gtx;
               v[0] += XxBGB(qx,qy,qz) * Btx;
               w[0] += XxGBB(qx,qy,qz) * Btx;

               u[1] += XyBBG(qx,qy,qz) * Gtx;
               v[1] += XyBGB(qx,qy,qz) * Btx;
               w[1] += XyGBB(qx,qy,qz) * Btx;

               u[2] += XzBBG(qx,qy,qz) * Gtx;
               v[2] += XzBGB(qx,qy,qz) * Btx;
               w[2] += XzGBB(qx,qy,qz) * Btx;
            }
            XxBB(qz,qy,dx) = u[0];
            XxBG(qz,qy,dx) = v[0];
            XxGB(qz,qy,dx) = w[0];

            XyBB(qz,qy,dx) = u[1];
            XyBG(qz,qy,dx) = v[1];
            XyGB(qz,qy,dx) = w[1];

            XzBB(qz,qy,dx) = u[2];
            XzBG(qz,qy,dx) = v[2];
            XzGB(qz,qy,dx) = w[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Transposed Gradient, 2/3
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void GradYt(const int D1D, const int Q1D,
                                    const real_t (&sBG)[2][MQ1*MD1],
                                    const real_t (&sDQQ)[9][MD1*MQ1*MQ1],
                                    real_t (&sDDQ)[9][MD1*MD1*MQ1])
{
   ConstDeviceMatrix Bt(sBG[0], Q1D, D1D);
   ConstDeviceMatrix Gt(sBG[1], Q1D, D1D);
   ConstDeviceCube XxBB(sDQQ[0], Q1D, Q1D, D1D);
   ConstDeviceCube XxBG(sDQQ[1], Q1D, Q1D, D1D);
   ConstDeviceCube XxGB(sDQQ[2], Q1D, Q1D, D1D);
   ConstDeviceCube XyBB(sDQQ[3], Q1D, Q1D, D1D);
   ConstDeviceCube XyBG(sDQQ[4], Q1D, Q1D, D1D);
   ConstDeviceCube XyGB(sDQQ[5], Q1D, Q1D, D1D);
   ConstDeviceCube XzBB(sDQQ[6], Q1D, Q1D, D1D);
   ConstDeviceCube XzBG(sDQQ[7], Q1D, Q1D, D1D);
   ConstDeviceCube XzGB(sDQQ[8], Q1D, Q1D, D1D);
   DeviceCube XxB(sDDQ[0], Q1D, D1D, D1D);
   DeviceCube XxG(sDDQ[1], Q1D, D1D, D1D);
   DeviceCube XyB(sDDQ[2], Q1D, D1D, D1D);
   DeviceCube XyG(sDDQ[3], Q1D, D1D, D1D);
   DeviceCube XzB(sDDQ[4], Q1D, D1D, D1D);
   DeviceCube XzG(sDDQ[5], Q1D, D1D, D1D);
   DeviceCube XxC(sDDQ[6], Q1D, D1D, D1D);
   DeviceCube XyC(sDDQ[7], Q1D, D1D, D1D);
   DeviceCube XzC(sDDQ[8], Q1D, D1D, D1D);

   MFEM_FOREACH_THREAD(qz,z,Q1D)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            real_t v[3] = {0.0, 0.0, 0.0};
            real_t w[3] = {0.0, 0.0, 0.0};
            for (int qy = 0; qy < Q1D; ++qy)
            {
               const real_t Bty = Bt(qy,dy);
               const real_t Gty = Gt(qy,dy);

               u[0] += XxBB(qz,qy,dx) * Bty;
               v[0] += XxBG(qz,qy,dx) * Gty;
               w[0] += XxGB(qz,qy,dx) * Bty;

               u[1] += XyBB(qz,qy,dx) * Bty;
               v[1] += XyBG(qz,qy,dx) * Gty;
               w[1] += XyGB(qz,qy,dx) * Bty;

               u[2] += XzBB(qz,qy,dx) * Bty;
               v[2] += XzBG(qz,qy,dx) * Gty;
               w[2] += XzGB(qz,qy,dx) * Bty;

            }
            XxB(qz,dy,dx) = u[0];
            XxC(qz,dy,dx) = v[0];
            XxG(qz,dy,dx) = w[0];

            XyB(qz,dy,dx) = u[1];
            XyC(qz,dy,dx) = v[1];
            XyG(qz,dy,dx) = w[1];

            XzB(qz,dy,dx) = u[2];
            XzC(qz,dy,dx) = v[2];
            XzG(qz,dy,dx) = w[2];
         }
      }
   }
   MFEM_SYNC_THREAD;
}

/// 3D Transposed Gradient, 3/3
template<int MD1, int MQ1>
MFEM_HOST_DEVICE inline void GradXt(const int D1D, const int Q1D,
                                    const real_t (&sBG)[2][MQ1*MD1],
                                    const real_t (&sDDQ)[9][MD1*MD1*MQ1],
                                    const DeviceTensor<5> &Y, // output
                                    const int e)
{
   ConstDeviceMatrix Bt(sBG[0], Q1D, D1D);
   ConstDeviceMatrix Gt(sBG[1], Q1D, D1D);
   ConstDeviceCube XxB(sDDQ[0], Q1D, D1D, D1D);
   ConstDeviceCube XxG(sDDQ[1], Q1D, D1D, D1D);
   ConstDeviceCube XyB(sDDQ[2], Q1D, D1D, D1D);
   ConstDeviceCube XyG(sDDQ[3], Q1D, D1D, D1D);
   ConstDeviceCube XzB(sDDQ[4], Q1D, D1D, D1D);
   ConstDeviceCube XzG(sDDQ[5], Q1D, D1D, D1D);
   ConstDeviceCube XxC(sDDQ[6], Q1D, D1D, D1D);
   ConstDeviceCube XyC(sDDQ[7], Q1D, D1D, D1D);
   ConstDeviceCube XzC(sDDQ[8], Q1D, D1D, D1D);

   MFEM_FOREACH_THREAD(dz,z,D1D)
   {
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            real_t u[3] = {0.0, 0.0, 0.0};
            real_t v[3] = {0.0, 0.0, 0.0};
            real_t w[3] = {0.0, 0.0, 0.0};
            for (int qz = 0; qz < Q1D; ++qz)
            {
               const real_t Btz = Bt(qz,dz);
               const real_t Gtz = Gt(qz,dz);

               u[0] += XxB(qz,dy,dx) * Btz;
               v[0] += XxC(qz,dy,dx) * Btz;
               w[0] += XxG(qz,dy,dx) * Gtz;

               u[1] += XyB(qz,dy,dx) * Btz;
               v[1] += XyC(qz,dy,dx)* Btz;
               w[1] += XyG(qz,dy,dx) * Gtz;

               u[2] += XzB(qz,dy,dx) * Btz;
               v[2] += XzC(qz,dy,dx) * Btz;
               w[2] += XzG(qz,dy,dx) * Gtz;
            }
            Y(dx,dy,dz,0,e) += u[0] + v[0] + w[0];
            Y(dx,dy,dz,1,e) += u[1] + v[1] + w[1];
            Y(dx,dy,dz,2,e) += u[2] + v[2] + w[2];
         }
      }
   }
}

} // namespace internal::kernels::mfem
