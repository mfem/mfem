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

#include "../../../kernels.hpp"
namespace ker = mfem::kernels::internal;

#include "../../util.hpp" // for ThreadBlocks
#include "../util.hpp"    // for as_tensor
#include "util.hpp"

namespace mfem::future
{

// ────────────────────────────────────────────────────────────────────────────
inline constexpr int LocalQFLOBackendMQ1() { return 8; }

// ────────────────────────────────────────────────────────────────────────────
/// Register type for one LO q-function parameter
template<typename KerOps, typename T, int rank = qf_param_shape<T>::rank>
struct lo_qreg;

template<typename KerOps, typename T>
struct lo_qreg<KerOps, T, 0>
{
   using type = typename KerOps::template qreg_t<1>;
};

template<typename KerOps, typename T>
struct lo_qreg<KerOps, T, 1>
{
   static constexpr int e0 = qf_param_shape<T>::extents[0];
   using type = typename KerOps::template qreg_t<e0>;
};

template<typename KerOps, typename T>
struct lo_qreg<KerOps, T, 2>
{
   static constexpr int e0 = qf_param_shape<T>::extents[0];
   static constexpr int e1 = qf_param_shape<T>::extents[1];
   using type = typename KerOps::template qreg_vd_t<e0, e1>;
};

template<typename KerOps, typename T>
using lo_qreg_t = typename lo_qreg<KerOps, T>::type;

template<typename T, int rank = qf_param_shape<T>::rank>
struct qf_value_vdim
{
   static constexpr int value = qf_param_shape<T>::extents[rank - 1];
};

template<typename T>
struct qf_value_vdim<T, 0>
{
   static constexpr int value = 1;
};

template<typename T>
inline constexpr int qf_value_vdim_v = qf_value_vdim<T>::value;

// ────────────────────────────────────────────────────────────────────────────
namespace lok
{

template<int DIM, typename Reg>
MFEM_HOST_DEVICE inline auto &at(Reg &reg, int qx, int qy, int qz)
{
   if constexpr (DIM == 1)
   {
      MFEM_CONTRACT_VAR(qy);
      MFEM_CONTRACT_VAR(qz);
      return reg[qx];
   }
   else if constexpr (DIM == 2)
   {
      MFEM_CONTRACT_VAR(qz);
      return reg[qy][qx];
   }
   else
   {
      return reg[qz][qy][qx];
   }
}

template<int DIM, typename T, typename Reg>
MFEM_HOST_DEVICE inline auto load_at(Reg &reg, int qx, int qy, int qz)
{
   constexpr int RNK = qf_param_shape<T>::rank;
   auto &qp = at<DIM>(reg, qx, qy, qz);
   if constexpr (RNK == 0) { T t{}; t = qp[0]; return t; }
   else if constexpr (RNK == 1)
   {
      constexpr int e0 = qf_param_shape<T>::extents[0];
      T t{};
      MFEM_UNROLL(e0)
      for (int dd = 0; dd < e0; ++dd) { t(dd) = qp[dd]; }
      return t;
   }
   else
   {
      constexpr int e0 = qf_param_shape<T>::extents[0];
      constexpr int e1 = qf_param_shape<T>::extents[1];
      T t;
      MFEM_UNROLL(e0)
      for (int i = 0; i < e0; ++i)
      {
         MFEM_UNROLL(e1)
         for (int j = 0; j < e1; ++j) { t(i, j) = qp[i][j]; }
      }
      return t;
   }
}

template<bool tangent, typename U>
MFEM_HOST_DEVICE inline auto qp_store(const U &v)
{
   if constexpr (tangent) { return qf_store_gradient(v); }
   else
   {
      return qf_store_value(v);
   }
}

// Store primal value or dual tangent at one quadrature point
template<int DIM, typename T, typename Reg, bool tangent>
MFEM_HOST_DEVICE inline void
store_at(Reg &reg, int qx, int qy, int qz, const T &out)
{
   constexpr int RNK = qf_param_shape<T>::rank;
   auto &qp = at<DIM>(reg, qx, qy, qz);
   if constexpr (RNK == 0) { qp[0] = qp_store<tangent>(out); }
   else if constexpr (RNK == 1)
   {
      constexpr int e0 = qf_param_shape<T>::extents[0];
      MFEM_UNROLL(e0)
      for (int dd = 0; dd < e0; ++dd) { qp[dd] = qp_store<tangent>(out(dd)); }
   }
   else
   {
      constexpr int e0 = qf_param_shape<T>::extents[0];
      constexpr int e1 = qf_param_shape<T>::extents[1];
      MFEM_UNROLL(e0)
      for (int i = 0; i < e0; ++i)
      {
         MFEM_UNROLL(e1)
         for (int j = 0; j < e1; ++j)
         {
            qp[i][j] = qp_store<tangent>(out(i, j));
         }
      }
   }
}

// Pull primal/tangent pair into a dual q-function argument
template<int DIM, typename T, typename Reg>
MFEM_HOST_DEVICE inline auto
pull_directional(Reg &preg, Reg &sreg, int qx, int qy, int qz, bool dependent)
{
   if constexpr (!qf_param_uses_dual_v<T>)
   {
      return load_at<DIM, T>(preg, qx, qy, qz);
   }
   else
   {
      if (!dependent) { return load_at<DIM, T>(preg, qx, qy, qz); }
      constexpr int RNK = qf_param_shape<T>::rank;
      auto &pqp = at<DIM>(preg, qx, qy, qz);
      auto &sqp = at<DIM>(sreg, qx, qy, qz);
      if constexpr (RNK == 0) { return T{ pqp[0], sqp[0] }; }
      else if constexpr (RNK == 1)
      {
         constexpr int e0 = qf_param_shape<T>::extents[0];
         T t{};
         MFEM_UNROLL(e0)
         for (int dd = 0; dd < e0; ++dd) { t(dd) = { pqp[dd], sqp[dd] }; }
         return t;
      }
      else
      {
         constexpr int e0 = qf_param_shape<T>::extents[0];
         constexpr int e1 = qf_param_shape<T>::extents[1];
         T t;
         MFEM_UNROLL(e0)
         for (int i = 0; i < e0; ++i)
         {
            MFEM_UNROLL(e1)
            for (int j = 0; j < e1; ++j) { t(i, j) = { pqp[i][j], sqp[i][j] }; }
         }
         return t;
      }
   }
}

} // namespace lok

// ────────────────────────────────────────────────────────────────────────────
/// LO tensor-product kernels
namespace loz
{

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void EvalX(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                   real_t (&sm1)[MQ1][MQ1][MQ1][DIM])
{
   static_assert(VDIM <= DIM, "shared value workspace must fit VDIM");
   MFEM_FOREACH_THREAD(dz, z, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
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
                                   real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   static_assert(VDIM <= DIM, "shared value workspace must fit VDIM");
   MFEM_FOREACH_THREAD(dz, z, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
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
                                   ker::regs3d_v_t<VDIM, MQ1> &reg)
{
   static_assert(VDIM <= DIM, "shared value workspace must fit VDIM");
   MFEM_FOREACH_THREAD(qz, z, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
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

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void Eval3d(const int d1d, const int q1d,
                                    const real_t (*B)[MQ1],
                                    real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                    real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                    ker::regs3d_v_t<VDIM, MQ1> &reg)
{
   loz::EvalX<VDIM, DIM, MQ1>(d1d, q1d, B, sm0, sm1);
   loz::EvalY<VDIM, DIM, MQ1>(d1d, q1d, B, sm1, sm0);
   loz::EvalZ<VDIM, DIM, MQ1>(d1d, q1d, B, sm0, reg);
}

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradX(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (*G)[MQ1],
                                   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                   real_t (&sm1)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD(dz, z, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(dy, y, d1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
         {
            real_t u = 0.0, v = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dx = 0; dx < d1d; ++dx)
            {
               const real_t x = sm0[dz][dy][dx][0];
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

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradY(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (*G)[MQ1],
                                   const real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                   real_t (&sm0)[MQ1][MQ1][MQ1][DIM])
{
   MFEM_FOREACH_THREAD(dz, z, d1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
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

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void GradZ(const int d1d, const int q1d,
                                   const real_t (*B)[MQ1],
                                   const real_t (*G)[MQ1],
                                   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                   ker::regs3d_v_t<DIM, MQ1> &reg)
{
   MFEM_FOREACH_THREAD(qz, z, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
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

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGradZ(
   const int d1d, const int q1d, const int c,
   const real_t (*B)[MQ1], const real_t (*G)[MQ1],
   const real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
   ker::regs3d_m_t<VDIM, DIM, MQ1> &reg)
{
   MFEM_FOREACH_THREAD(qz, z, q1d)
   {
      MFEM_FOREACH_THREAD_DIRECT(qy, y, q1d)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, q1d)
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

template<int DIM, int MQ1>
inline MFEM_HOST_DEVICE void Grad3d(const int d1d, const int q1d,
                                    const real_t (*B)[MQ1],
                                    const real_t (*G)[MQ1],
                                    real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                    real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                    ker::regs3d_v_t<DIM, MQ1> &reg)
{
   loz::GradX<DIM, MQ1>(d1d, q1d, B, G, sm0, sm1);
   loz::GradY<DIM, MQ1>(d1d, q1d, B, G, sm1, sm0);
   loz::GradZ<DIM, MQ1>(d1d, q1d, B, G, sm0, reg);
}

template<int VDIM, int DIM, int MQ1>
inline MFEM_HOST_DEVICE void VectorGrad3d(const int d1d, const int q1d,
                                          const int c,
                                          const real_t (*B)[MQ1],
                                          const real_t (*G)[MQ1],
                                          real_t (&sm0)[MQ1][MQ1][MQ1][DIM],
                                          real_t (&sm1)[MQ1][MQ1][MQ1][DIM],
                                          ker::regs3d_m_t<VDIM, DIM, MQ1> &reg)
{
   loz::GradX<DIM, MQ1>(d1d, q1d, B, G, sm0, sm1);
   loz::GradY<DIM, MQ1>(d1d, q1d, B, G, sm1, sm0);
   loz::VectorGradZ<VDIM, DIM, MQ1>(d1d, q1d, c, B, G, sm0, reg);
}

} // namespace loz

template<int T_DIM, int MQ1, bool LOOP_Z = false>
struct lo_ker_backend
{
   static constexpr int DIM = T_DIM;
   static_assert(DIM >= 1 && DIM <= 3);

   /// Entities per thread block: a 1D block batches the entities of its z
   /// threads, up to 128 threads; 2D and 3D blocks hold one entity.
   static constexpr int BATCH = (DIM == 1 && MQ1 < 128) ? 128 / MQ1 : 1;

   /// Shared-memory slot of the entity of the calling thread.
   static MFEM_HOST_DEVICE MFEM_FORCE_INLINE int slot()
   { return (DIM == 1) ? MFEM_THREAD_ID(z) : 0; }

   template<int VDIM>
   using qreg_t = pick_byDIM<DIM,
         ker::regs1d_v_t<VDIM, MQ1>,
         ker::regs2d_v_t<VDIM, MQ1>,
         ker::regs3d_v_t<VDIM, MQ1>>;

   template<int VDIM, int SDIM>
   using qreg_vd_t = pick_byDIM<DIM,
         ker::regs1d_m_t<VDIM, SDIM, MQ1>,
         ker::regs2d_m_t<VDIM, SDIM, MQ1>,
         ker::regs3d_m_t<VDIM, SDIM, MQ1>>;

   struct Shared1d
   {
      real_t M[BATCH][MQ1][DIM];
      real_t B[MQ1][MQ1], G[MQ1][MQ1];
   };

   struct Shared2d
   {
      real_t M[2][MQ1][MQ1][DIM];
      real_t B[MQ1][MQ1], G[MQ1][MQ1];
   };

   struct Shared3d
   {
      real_t M[2][MQ1][MQ1][MQ1][DIM];
      real_t B[MQ1][MQ1], G[MQ1][MQ1];
   };

   using Shared = pick_byDIM<DIM, Shared1d, Shared2d, Shared3d>;

   template<typename FieldParamT, typename ArgRegT, typename XE_T>
   static MFEM_HOST_DEVICE void load_value(Shared &s,
                                           const int e,
                                           const int d,
                                           const int q,
                                           const real_t *B,
                                           const XE_T &XE,
                                           ArgRegT &rarg)
   {
      ker::LoadMatrix(d, q, B, s.B);
      using field_t = std::remove_cv_t<std::remove_reference_t<FieldParamT>>;
      load_byVDIM<qf_value_vdim_v<field_t>>(s, e, d, q, XE, rarg);
   }

   /// Load the dofs of a Value field with @a VDIM components and interpolate
   /// them to the quadrature points, in @a rarg.
   template<int VDIM, typename ArgRegT, typename XE_T>
   static MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   void load_byVDIM(Shared &s, const int e, const int d, const int q,
                    const XE_T &XE, ArgRegT &rarg)
   {
      if constexpr (VDIM == 1 || VDIM == DIM)
      {
         if constexpr (DIM == 1)
         {
            ker::LoadDofs1d(e, d, 0, XE, s.M[slot()]);
            ker::Eval1d(d, q, s.B, s.M[slot()], rarg);
         }
         else if constexpr (DIM == 2)
         {
            ker::LoadDofs2d<VDIM, DIM, MQ1>(e, d, XE, s.M[0]);
            ker::Eval2d<VDIM, DIM, MQ1>(d, q, s.B, s.M[0], s.M[1], rarg);
         }
         else
         {
            ker::LoadDofs3d<VDIM, DIM, MQ1>(e, d, XE, s.M[0]);
            if constexpr (LOOP_Z)
            {
               loz::Eval3d<VDIM, DIM, MQ1>(d, q, s.B, s.M[0], s.M[1], rarg);
            }
            else
            {
               ker::Eval3d<VDIM, DIM, MQ1>(d, q, s.B, s.M[0], s.M[1], rarg);
            }
         }
      }
      else
      {
         // Handle the case where VDIM is not 1 or DIM by interpolating one component at a time.

         // Register to hold the interpolated component at the quadrature points.
         qreg_t<1> rc;

         // Loop over each component of the vector field.
         for (int c = 0; c < VDIM; ++c)
         {
            // Load and interpolate the c-th component of the vector field.
            if constexpr (DIM == 1)
            {
               ker::LoadDofs1d(e, d, c, XE, s.M[slot()]);
               ker::Eval1d(d, q, s.B, s.M[slot()], rc);
            }
            else if constexpr (DIM == 2)
            {
               ker::LoadDofs2d(e, d, c, XE, s.M[0]);
               ker::Eval2d<1, DIM, MQ1>(d, q, s.B, s.M[0], s.M[1], rc);
            }
            else
            {
               ker::LoadDofs3d(e, d, c, XE, s.M[0]);
               if constexpr (LOOP_Z)
               {
                  loz::Eval3d<1, DIM, MQ1>(d, q, s.B, s.M[0], s.M[1], rc);
               }
               else
               {
                  ker::Eval3d<1, DIM, MQ1>(d, q, s.B, s.M[0], s.M[1], rc);
               }
            }

            // Copy the interpolated component from the register to the corresponding
            // component in the output at the quadrature points.
            MFEM_FOREACH_THREAD_BATCHED(qz, z, nz<DIM>(q), BATCH)
            {
               MFEM_FOREACH_THREAD_DIRECT(qy, y, ny<DIM>(q))
               {
                  MFEM_FOREACH_THREAD_DIRECT(qx, x, q)
                  {
                     lok::at<DIM>(rarg, qx, qy, qz)[c] =
                        lok::at<DIM>(rc, qx, qy, qz)[0];
                  }
               }
            }
         }
      }
   }

   template<int RNK,
            typename ArgRegT,
            typename XE_T,
            typename FieldParamT>
   static MFEM_HOST_DEVICE void load_gradient(Shared &s,
                                              const int e,
                                              const int d,
                                              const int q,
                                              const real_t *B,
                                              const real_t *G,
                                              const XE_T &XE,
                                              ArgRegT &rarg)
   {
      ker::LoadMatrix(d, q, B, s.B);
      ker::LoadMatrix(d, q, G, s.G);
      static_assert(RNK == 1 || RNK == 2);
      if constexpr (RNK == 1)
      {
         static constexpr int SDIM = qf_param_shape<FieldParamT>::extents[0];
         if constexpr (SDIM == DIM)
         {
            if constexpr (DIM == 1)
            {
               ker::LoadDofs1d(e, d, 0, XE, s.M[slot()]);
               ker::Eval1d(d, q, s.G, s.M[slot()], rarg);
            }
            else if constexpr (DIM == 2)
            {
               ker::LoadDofs2d(e, d, 0, XE, s.M[0]);
               ker::Grad2d(d, q, s.B, s.G, s.M[0], s.M[1], rarg);
            }
            else
            {
               ker::LoadDofs3d(e, d, 0, XE, s.M[0]);
               if constexpr (LOOP_Z)
               {
                  loz::Grad3d<DIM, MQ1>(d, q, s.B, s.G, s.M[0], s.M[1], rarg);
               }
               else
               {
                  ker::Grad3d(d, q, s.B, s.G, s.M[0], s.M[1], rarg);
               }
            }
         }
      }
      if constexpr (RNK == 2)
      {
         static constexpr int VDIM = qf_param_shape<FieldParamT>::extents[0];
         static constexpr int SDIM = qf_param_shape<FieldParamT>::extents[1];
         if constexpr (SDIM == DIM)
         {
            for (int c = 0; c < VDIM; ++c)
            {
               if constexpr (DIM == 1)
               {
                  ker::LoadDofs1d(e, d, c, XE, s.M[slot()]);
                  ker::VectorGrad1d(d, q, c, s.G, s.M[slot()], rarg);
               }
               else if constexpr (DIM == 2)
               {
                  ker::LoadDofs2d(e, d, c, XE, s.M[0]);
                  ker::VectorGrad2d(d, q, c, s.B, s.G, s.M[0], s.M[1], rarg);
               }
               else
               {
                  ker::LoadDofs3d(e, d, c, XE, s.M[0]);
                  if constexpr (LOOP_Z)
                  {
                     loz::VectorGrad3d<VDIM, DIM, MQ1>(
                        d, q, c, s.B, s.G, s.M[0], s.M[1], rarg);
                  }
                  else
                  {
                     ker::VectorGrad3d(d, q, c, s.B, s.G, s.M[0], s.M[1], rarg);
                  }
               }
            }
         }
      }
   }

   template<typename FieldParamT, typename ArgRegT, typename YE_T>
   static MFEM_HOST_DEVICE void write_value(Shared &s,
                                            const int e,
                                            const int d,
                                            const int q,
                                            const real_t *B,
                                            const YE_T &YE,
                                            ArgRegT &rarg)
   {
      ker::LoadMatrix(d, q, B, s.B);
      using field_t = std::remove_cv_t<std::remove_reference_t<FieldParamT>>;
      write_byVDIM<qf_value_vdim_v<field_t>>(s, e, d, q, YE, rarg);
   }

   /// Integrate the quadrature point values @a rarg of a Value field with
   /// @a VDIM components against the basis and add them to its dofs in @a YE.
   template<int VDIM, typename ArgRegT, typename YE_T>
   static MFEM_HOST_DEVICE MFEM_FORCE_INLINE
   void write_byVDIM(Shared &s, const int e, const int d, const int q,
                     const YE_T &YE, ArgRegT &rarg)
   {
      if constexpr (VDIM == 1 || VDIM == DIM)
      {
         if constexpr (DIM == 1)
         {
            ker::EvalTranspose1d(d, q, s.B, rarg, s.M[slot()]);
            ker::WriteEvalDofs1d(d, 0, e, rarg, YE);
         }
         else if constexpr (DIM == 2)
         {
            ker::EvalTranspose2d<VDIM, DIM, MQ1>(
               d, q, s.B, rarg, s.M[1], s.M[0]);
            ker::WriteEvalDofs2d<VDIM, MQ1>(d, 0, e, rarg, YE);
         }
         else
         {
            ker::EvalTranspose3d<VDIM, DIM, MQ1>(
               d, q, s.B, rarg, s.M[1], s.M[0]);
            ker::WriteEvalDofs3d<VDIM, MQ1>(d, 0, e, rarg, YE);
         }
      }
      else
      {
         // One component at a time, as in load_byVDIM().
         qreg_t<1> rc;
         for (int c = 0; c < VDIM; ++c)
         {
            // Copy the c-th component of the vector field to the register rc.
            MFEM_FOREACH_THREAD_BATCHED(qz, z, nz<DIM>(q), BATCH)
            {
               MFEM_FOREACH_THREAD_DIRECT(qy, y, ny<DIM>(q))
               {
                  MFEM_FOREACH_THREAD_DIRECT(qx, x, q)
                  {
                     lok::at<DIM>(rc, qx, qy, qz)[0] =
                        lok::at<DIM>(rarg, qx, qy, qz)[c];
                  }
               }
            }

            // Evaluate the transpose of the basis for the single component and write its dofs.
            if constexpr (DIM == 1)
            {
               ker::EvalTranspose1d(d, q, s.B, rc, s.M[slot()]);
               ker::WriteEvalDofs1d(d, c, e, rc, YE);
            }
            else if constexpr (DIM == 2)
            {
               ker::EvalTranspose2d<1, DIM, MQ1>(d, q, s.B, rc, s.M[1], s.M[0]);
               ker::WriteEvalDofs2d<MQ1>(d, c, e, rc, YE);
            }
            else
            {
               ker::EvalTranspose3d<1, DIM, MQ1>(d, q, s.B, rc, s.M[1], s.M[0]);
               ker::WriteEvalDofs3d<MQ1>(d, c, e, rc, YE);
            }
         }
      }
   }

   /// Interpolate a vector element at the quadrature points under field
   /// operator @a FOP.
   template<typename FOP, typename XE_T, typename ArgRegT>
   static MFEM_HOST_DEVICE void load_vector(
      Shared &s, const int e, const DofToQuadMap &m,
      const XE_T &XE, ArgRegT &rarg)
   {
      constexpr int NZ = (DIM == 2) ? 1 : MQ1;
      const int q1d = m.Q1D();
      const int nqz = (DIM == 2) ? 1 : q1d;
      const int na = m.Extent(0, 0), nt = m.Extent(0, 1);
      // Dof extent of component c along axis k, and its 1D factor at (d, q).
      // In 2D both are 1 along z, which makes the z-sweep a copy.
      auto n = [=](int c, int k) { return k < DIM ? (c == k ? na : nt) : 1; };
      auto b = [&](int c, int k, int d, int q)
      { return k < DIM ? (c == k ? s.B : s.G)[d][q] : real_t(1); };
      const int bs = n(0, 0) * n(0, 1) * n(0, 2); // dofs per component

      real_t *X = reinterpret_cast<real_t *>(&s.M[1]);
      auto T0 = reinterpret_cast<real_t (*)[NZ][MQ1][MQ1]>(&s.M[0]);
      auto T1 = reinterpret_cast<real_t (*)[NZ][MQ1][MQ1]>(&s.M[1]);
      const int nx = MFEM_THREAD_SIZE(x), ny = MFEM_THREAD_SIZE(y);
      const int tid = MFEM_THREAD_ID(x) +
                      nx * (MFEM_THREAD_ID(y) + ny * MFEM_THREAD_ID(z));
      for (int i = tid; i < DIM * bs; i += nx * ny * MFEM_THREAD_SIZE(z))
      {
         X[i] = XE(i, 0, 0, 0, e);
      }
      load_vector_bases<FOP>(s, m);
      MFEM_SYNC_THREAD;
      // x-sweep: T0[c][dz][dy][qx]
      for_constexpr<DIM>([&](auto ic)
      {
         constexpr int c = ic.value;
         MFEM_FOREACH_THREAD(dz, z, n(c, 2))
         MFEM_FOREACH_THREAD(dy, y, n(c, 1))
         MFEM_FOREACH_THREAD(qx, x, q1d)
         {
            const real_t *Xc = X + c * bs + n(c, 0) * (dy + n(c, 1) * dz);
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dx = 0; dx < n(c, 0); dx++)
            {
               u += b(c, 0, dx, qx) * Xc[dx];
            }
            T0[c][dz][dy][qx] = u;
         }
      });
      MFEM_SYNC_THREAD;
      // y-sweep: T1[c][dz][qy][qx], over the staged dofs
      for_constexpr<DIM>([&](auto ic)
      {
         constexpr int c = ic.value;
         MFEM_FOREACH_THREAD(dz, z, n(c, 2))
         MFEM_FOREACH_THREAD(qy, y, q1d)
         MFEM_FOREACH_THREAD(qx, x, q1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dy = 0; dy < n(c, 1); dy++)
            {
               u += b(c, 1, dy, qy) * T0[c][dz][dy][qx];
            }
            T1[c][dz][qy][qx] = u;
         }
      });
      MFEM_SYNC_THREAD;
      // z-sweep into the register slots: Value fills slot c, Div sums the
      // components into slot 0
      MFEM_FOREACH_THREAD(qz, z, nqz)
      MFEM_FOREACH_THREAD(qy, y, q1d)
      MFEM_FOREACH_THREAD(qx, x, q1d)
      {
         auto &r = lok::at<DIM>(rarg, qx, qy, qz);
         [[maybe_unused]] real_t sum = 0.0;
         for_constexpr<DIM>([&](auto ic)
         {
            constexpr int c = ic.value;
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int dz = 0; dz < n(c, 2); dz++)
            {
               u += b(c, 2, dz, qz) * T1[c][dz][qy][qx];
            }
            if constexpr (is_div_fop_v<FOP>) { sum += u; }
            else { r[c] = u; }
         });
         if constexpr (is_div_fop_v<FOP>) { r[0] = sum; }
      }
      MFEM_SYNC_THREAD;
   }

   /// Integrate quadrature-point data against a vector element under field
   /// operator @a FOP and add the result into the element vector.
   template<typename FOP, typename YE_T, typename ArgRegT>
   static MFEM_HOST_DEVICE void write_vector(
      Shared &s, const int e, const DofToQuadMap &m,
      const YE_T &YE, ArgRegT &rarg)
   {
      constexpr int NZ = (DIM == 2) ? 1 : MQ1;
      constexpr int NS = is_div_fop_v<FOP> ? 1 : DIM; // register slots
      const int q1d = m.Q1D();
      const int nqz = (DIM == 2) ? 1 : q1d;
      const int na = m.Extent(0, 0), nt = m.Extent(0, 1);
      auto n = [=](int c, int k) { return k < DIM ? (c == k ? na : nt) : 1; };
      auto b = [&](int c, int k, int d, int q)
      { return k < DIM ? (c == k ? s.B : s.G)[d][q] : real_t(1); };
      const int bs = n(0, 0) * n(0, 1) * n(0, 2);

      auto Q = reinterpret_cast<real_t (*)[NZ][MQ1][MQ1]>(&s.M[0]);
      auto T1 = reinterpret_cast<real_t (*)[NZ][MQ1][MQ1]>(&s.M[1]);
      auto T2 = Q;
      // Other threads may still read shared memory from the previous sweep
      MFEM_SYNC_THREAD;
      load_vector_bases<FOP>(s, m);
      // Gather the slots in shared memory: each z-thread holds only its qz
      MFEM_FOREACH_THREAD(qz, z, nqz)
      MFEM_FOREACH_THREAD(qy, y, q1d)
      MFEM_FOREACH_THREAD(qx, x, q1d)
      {
         const auto &r = lok::at<DIM>(rarg, qx, qy, qz);
         for_constexpr<NS>([&](auto i) { Q[i][qz][qy][qx] = r[i]; });
      }
      MFEM_SYNC_THREAD;
      // z-sweep: T1[c][dz][qy][qx]
      for_constexpr<DIM>([&](auto ic)
      {
         constexpr int c = ic.value, sl = (NS == 1) ? 0 : c;
         MFEM_FOREACH_THREAD(dz, z, n(c, 2))
         MFEM_FOREACH_THREAD(qy, y, q1d)
         MFEM_FOREACH_THREAD(qx, x, q1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qz = 0; qz < nqz; qz++)
            {
               u += b(c, 2, dz, qz) * Q[sl][qz][qy][qx];
            }
            T1[c][dz][qy][qx] = u;
         }
      });
      MFEM_SYNC_THREAD;
      // y-sweep: T2[c][dz][dy][qx], over the gathered slots
      for_constexpr<DIM>([&](auto ic)
      {
         constexpr int c = ic.value;
         MFEM_FOREACH_THREAD(dz, z, n(c, 2))
         MFEM_FOREACH_THREAD(dy, y, n(c, 1))
         MFEM_FOREACH_THREAD(qx, x, q1d)
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qy = 0; qy < q1d; qy++)
            {
               u += b(c, 1, dy, qy) * T1[c][dz][qy][qx];
            }
            T2[c][dz][dy][qx] = u;
         }
      });
      MFEM_SYNC_THREAD;
      // x-sweep, added into the element vector
      for_constexpr<DIM>([&](auto ic)
      {
         constexpr int c = ic.value;
         MFEM_FOREACH_THREAD(dz, z, n(c, 2))
         MFEM_FOREACH_THREAD(dy, y, n(c, 1))
         MFEM_FOREACH_THREAD(dx, x, n(c, 0))
         {
            real_t u = 0.0;
            MFEM_UNROLL(MQ1)
            for (int qx = 0; qx < q1d; qx++)
            {
               u += b(c, 0, dx, qx) * T2[c][dz][dy][qx];
            }
            YE(c * bs + dx + n(c, 0) * (dy + n(c, 1) * dz), 0, 0, 0, e) += u;
         }
      });
      MFEM_SYNC_THREAD;
   }
private:

   /// Stage the 1D factors of a vector element in shared memory as
   /// [dof][qp]: s.B along a component's own direction, s.G across it.
   // Value and Div fop need only these two. Same extents for component blocks
   /// up to a permutation.
   template<typename FOP>
   static MFEM_HOST_DEVICE void load_vector_bases(Shared &s,
                                                  const DofToQuadMap &m)
   {
      static_assert(is_value_fop_v<FOP> || is_div_fop_v<FOP>,
                    "LocalQF: vector elements support Value and Div");
      const int q1d = m.Q1D();
      const int na = m.Extent(0, 0), nt = m.Extent(0, 1);
      // Div differentiates each component along its own direction only
      const real_t *Ba = m.Basis(0, 0, is_div_fop_v<FOP>);
      const real_t *Bt = m.Basis(0, 1, false);
      if (MFEM_THREAD_ID(z) == 0)
      {
         MFEM_FOREACH_THREAD(d, y, na)
         MFEM_FOREACH_THREAD(q, x, q1d) { s.B[d][q] = Ba[q + q1d * d]; }
         MFEM_FOREACH_THREAD(d, y, nt)
         MFEM_FOREACH_THREAD(q, x, q1d) { s.G[d][q] = Bt[q + q1d * d]; }
      }
   }

public:

   template<int RNK,
            typename ArgRegT,
            typename YE_T,
            typename FieldParamT>
   static MFEM_HOST_DEVICE void write_gradient(Shared &s,
                                               const int e,
                                               const int d,
                                               const int q,
                                               const real_t *B,
                                               const real_t *G,
                                               YE_T &YE,
                                               ArgRegT &rarg)
   {
      ker::LoadMatrix(d, q, B, s.B);
      ker::LoadMatrix(d, q, G, s.G);
      static_assert(RNK == 1 || RNK == 2);
      if constexpr (RNK == 1)
      {
         static constexpr int SDIM = qf_param_shape<FieldParamT>::extents[0];
         if constexpr (SDIM == DIM)
         {
            if constexpr (DIM == 1)
            {
               ker::EvalTranspose1d(d, q, s.G, rarg, s.M[slot()]);
               ker::WriteEvalDofs1d(d, 0, e, rarg, YE);
            }
            else if constexpr (DIM == 2)
            {
               ker::GradTranspose2d(d, q, s.B, s.G, rarg, s.M[1], s.M[0]);
               ker::WriteGradDofs2d(d, 0, e, rarg, YE);
            }
            else
            {
               ker::GradTranspose3d(d, q, s.B, s.G, rarg, s.M[1], s.M[0]);
               ker::WriteGradDofs3d(d, 0, e, rarg, YE);
            }
         }
      }
      else if constexpr (RNK == 2)
      {
         static constexpr int VDIM = qf_param_shape<FieldParamT>::extents[0];
         static constexpr int SDIM = qf_param_shape<FieldParamT>::extents[1];
         if constexpr (SDIM == DIM)
         {
            for (int c = 0; c < VDIM; ++c)
            {
               if constexpr (DIM == 1)
               {
                  ker::VectorGradTranspose1d(d, q, c, s.G, rarg, s.M[slot()]);
                  ker::WriteGradDofs1d(d, c, e, rarg, YE);
               }
               else if constexpr (DIM == 2)
               {
                  ker::VectorGradTranspose2d(
                     d, q, c, s.B, s.G, s.M[0], s.M[1], rarg);
                  ker::WriteGradDofs2d(d, c, e, rarg, YE);
               }
               else
               {
                  ker::VectorGradTranspose3d(
                     d, q, c, s.B, s.G, s.M[0], s.M[1], rarg);
                  ker::WriteGradDofs3d(d, c, e, rarg, YE);
               }
            }
         }
      }
      else
      {
         static_assert(false, "Unsupported");
      }
   }
};

// ────────────────────────────────────────────────────────────────────────────
template<int T_DIM, int T_Q1D = LocalQFLOBackendMQ1(), int T_ZTHREADS = T_Q1D>
struct LocalQFLOBackend
{
   // ─────────────────────────────────────────────────────
   static constexpr int DIM = T_DIM, MQ1 = T_Q1D, Q1D = T_Q1D;
   static constexpr int ZTHREADS = T_ZTHREADS;
   static_assert(DIM >= 1 && DIM <= 3);
   static_assert(ZTHREADS > 0 && ZTHREADS <= Q1D);

   // ─────────────────────────────────────────────────────
   using backend_t = lo_ker_backend<DIM, Q1D, (DIM == 3 && ZTHREADS < Q1D)>;

   // ─────────────────────────────────────────────────────
   static constexpr int BATCH = backend_t::BATCH;

   // ─────────────────────────────────────────────────────
   /// Threads of a block over @a batch <= BATCH entities: @a q1d per axis of
   /// the entity, plus one z thread per entity of a 1D batch.
   static inline ThreadBlocks thread_blocks(const int q1d, const int batch = 1)
   {
      MFEM_ASSERT(q1d <= Q1D, "q1d must be <= " << Q1D);
      MFEM_ASSERT(batch >= 1 && batch <= BATCH, "batch must be <= " << BATCH);
      return { q1d, (DIM > 1) ? q1d : 1,
               (DIM > 2) ? std::min(q1d, ZTHREADS) : batch, batch };
   }

   // ─────────────────────────────────────────────────────
   static inline constexpr int MAX_THREADS_PER_BLOCK()
   { return Q1D * ((DIM > 1) ? Q1D : 1) * ((DIM > 2) ? ZTHREADS : BATCH); }

   // ─────────────────────────────────────────────────────
   using Shared = typename backend_t::Shared;

   // ─────────────────────────────────────────────────────
   /// Sum-factorized contraction of quadrature data against the product of
   /// two 1D weights per axis:
   ///
   ///   Y(dx, dy, dz) = sum_q  prod_a wt(a, q_a, d_a) * wi(a, q_a, d_a)
   ///                          * cache(q),   q = qx + q1d * (qy + q1d * qz)
   ///
   /// Each axis may have its own dof extent, as the component blocks of an ND/RT element
   /// do; the z axis is dropped in 2D.
   template<typename WT, typename WI, typename Cache, typename AddY>
   static MFEM_HOST_DEVICE inline void DiagContract(Shared &s,
                                                    const int ndx,
                                                    const int ndy,
                                                    const int ndz_in,
                                                    const int q1d,
                                                    WT wt,
                                                    WI wi,
                                                    Cache cache,
                                                    AddY add_y)
   {
      MFEM_CONTRACT_VAR(ndz_in);
      real_t *base = reinterpret_cast<real_t *>(&s.M[0]);
      auto s0 = reinterpret_cast<real_t(*)[Q1D][Q1D]>(base);

      // Stage the per-axis weight products wt * wi in shared memory, after
      // the contraction buffers: two Q1D^3 slabs in 3D, one Q1D^2 in 2D.
      auto W = reinterpret_cast<real_t(*)[Q1D][Q1D]>(
                  base + (DIM == 3 ? 2 * Q1D * Q1D * Q1D : Q1D * Q1D));
      // 1D reads wt * wi directly: no staging, and its z threads hold
      // different elements.
      static_assert(DIM == 1 || sizeof(s.M) >= sizeof(real_t) *
                    (DIM == 3 ? 2 * Q1D * Q1D * Q1D + 3 * Q1D * Q1D
                     : 3 * Q1D * Q1D), "DiagContract shared scratch too small");
      // Unrolled so nd[a] stays in registers; one z slice writes, the
      // others would store the same values.
      const int nd[3] = { ndx, ndy, ndz_in };
      if (DIM > 1 && MFEM_THREAD_ID(z) == 0)
      {
         MFEM_UNROLL(DIM)
         for (int a = 0; a < DIM; a++)
         {
            MFEM_FOREACH_THREAD(d, y, nd[a])
            MFEM_FOREACH_THREAD(q, x, q1d)
            { W[a][d][q] = wt(a, q, d) * wi(a, q, d); }
         }
      }
      MFEM_SYNC_THREAD;

      if constexpr (DIM == 3)
      {
         auto s1 =
            reinterpret_cast<real_t(*)[Q1D][Q1D]>(base + Q1D * Q1D * Q1D);

         // reduce qz → dz : s0[dz][qy][qx]
         MFEM_FOREACH_THREAD(dz, z, ndz_in)
         MFEM_FOREACH_THREAD(qy, y, q1d)
         MFEM_FOREACH_THREAD(qx, x, q1d)
         {
            real_t u = 0.0;
            for (int qz = 0; qz < q1d; qz++)
            {
               const int q = qx + (qy + qz * q1d) * q1d;
               u += W[2][dz][qz] * cache(q);
            }
            s0[dz][qy][qx] = u;
         }
         MFEM_SYNC_THREAD;

         // reduce qy → dy : s1[dz][dy][qx]
         MFEM_FOREACH_THREAD(dz, z, ndz_in)
         MFEM_FOREACH_THREAD(dy, y, ndy)
         MFEM_FOREACH_THREAD(qx, x, q1d)
         {
            real_t u = 0.0;
            for (int qy = 0; qy < q1d; qy++)
            {
               u += W[1][dy][qy] * s0[dz][qy][qx];
            }
            s1[dz][dy][qx] = u;
         }
         MFEM_SYNC_THREAD;

         // reduce qx → dx : Y(dx,dy,dz)
         MFEM_FOREACH_THREAD(dz, z, ndz_in)
         MFEM_FOREACH_THREAD(dy, y, ndy)
         MFEM_FOREACH_THREAD(dx, x, ndx)
         {
            real_t u = 0.0;
            for (int qx = 0; qx < q1d; qx++)
            {
               u += W[0][dx][qx] * s1[dz][dy][qx];
            }
            add_y(dx, dy, dz, u);
         }
         MFEM_SYNC_THREAD;
      }
      else if constexpr (DIM == 2)
      {
         // reduce qy → dy : s0[0][dy][qx]
         MFEM_FOREACH_THREAD(dy, y, ndy)
         MFEM_FOREACH_THREAD(qx, x, q1d)
         {
            real_t u = 0.0;
            for (int qy = 0; qy < q1d; qy++)
            {
               const int q = qx + qy * q1d;
               u += W[1][dy][qy] * cache(q);
            }
            s0[0][dy][qx] = u;
         }
         MFEM_SYNC_THREAD;

         // reduce qx → dx : Y(dx,dy,0)
         MFEM_FOREACH_THREAD(dy, y, ndy)
         MFEM_FOREACH_THREAD(dx, x, ndx)
         {
            real_t u = 0.0;
            for (int qx = 0; qx < q1d; qx++)
            {
               u += W[0][dx][qx] * s0[0][dy][qx];
            }
            add_y(dx, dy, 0, u);
         }
         MFEM_SYNC_THREAD;
      }
      else
      {
         // reduce qx → dx : Y(dx,0,0)
         MFEM_FOREACH_THREAD(dx, x, ndx)
         {
            real_t u = 0.0;
            for (int qx = 0; qx < q1d; qx++)
            {
               u += wt(0, qx, dx) * wi(0, qx, dx) * cache(qx);
            }
            add_y(dx, 0, 0, u);
         }
         MFEM_SYNC_THREAD;
      }
   }

   // ─────────────────────────────────────────────────────
   template<typename T>
   using QReg = lo_qreg_t<backend_t, T>;

   // ─────────────────────────────────────────────────────
   /// Interpolate a field to quadrature points.
   /// Since we dispatch based on the DofToQuadMap, we can handle both
   /// scalar and vector FE.
   template<typename ArgRegT, typename XE_T, typename FieldParamT>
   static inline MFEM_HOST_DEVICE void LoadValue(Shared &s,
                                                 const int e,
                                                 const DofToQuadMap &dtq,
                                                 const XE_T &XE,
                                                 ArgRegT &rarg)
   {
      if (dtq.IsVectorFE())
      {
         backend_t::template load_vector<Value<>>(s, e, dtq, XE, rarg);
         return;
      }
      backend_t::template load_value<FieldParamT>(
         s, e, dtq.D1D(), dtq.Q1D(), dtq.B, XE, rarg);
   }

   // ─────────────────────────────────────────────────────
   /// Evaluate the reference divergence of a field at quadrature points.
   template<typename ArgRegT, typename XE_T>
   static inline MFEM_HOST_DEVICE void LoadDiv(Shared &s,
                                               const int e,
                                               const DofToQuadMap &dtq,
                                               const XE_T &XE,
                                               ArgRegT &rarg)
   {
      backend_t::template load_vector<Div<>>(s, e, dtq, XE, rarg);
   }

   // ─────────────────────────────────────────────────────
   template<int RNK,
            typename ArgRegT,
            typename XE_T,
            typename FieldParamT>
   static inline MFEM_HOST_DEVICE void LoadGradient(Shared &s,
                                                    const int e,
                                                    const DofToQuadMap &dtq,
                                                    const XE_T &XE,
                                                    ArgRegT &rarg)
   {
      backend_t::template load_gradient<RNK, ArgRegT, XE_T, FieldParamT>(
         s, e, dtq.D1D(), dtq.Q1D(), dtq.B, dtq.G, XE, rarg);
   }

   // ─────────────────────────────────────────────────────
   template<typename T>
   static MFEM_HOST_DEVICE inline auto
   qp_pull(QReg<T> &reg, int qx, int qy, int qz)
   {
      if constexpr (qf_param_uses_dual_v<T>)
      {
         return lok::load_at<DIM, T>(reg, qx, qy, qz);
      }
      else
      {
         constexpr int RNK = qf_param_shape<T>::rank;
         if constexpr (RNK == 0)
         {
            return as_tensor<real_t>(&lok::at<DIM>(reg, qx, qy, qz)[0]);
         }
         else if constexpr (RNK == 1)
         {
            constexpr int e0 = qf_param_shape<T>::extents[0];
            return as_tensor<real_t, e0>(&lok::at<DIM>(reg, qx, qy, qz)[0]);
         }
         else if constexpr (RNK == 2)
         {
            constexpr int e0 = qf_param_shape<T>::extents[0];
            constexpr int e1 = qf_param_shape<T>::extents[1];
            return as_tensor<real_t, e0, e1>(
                      &lok::at<DIM>(reg, qx, qy, qz)[0][0]);
         }
         else
         {
            static_assert(false, "Unsupported");
         }
      }
   }

   // ─────────────────────────────────────────────────────
   template<typename T>
   static MFEM_HOST_DEVICE inline auto qp_pull_directional(
      QReg<T> &preg, QReg<T> &sreg, int qx, int qy, int qz, bool dependent)
   { return lok::pull_directional<DIM, T>(preg, sreg, qx, qy, qz, dependent); }

   // ─────────────────────────────────────────────────────
   template<typename DT, typename XE_T>
   static MFEM_HOST_DEVICE inline DT identity_qp_pull_dual(bool dependent,
                                                           const XE_T &XP,
                                                           const XE_T &XD,
                                                           int qx,
                                                           int qy,
                                                           int qz,
                                                           int e)
   {
      constexpr int RNK = qf_param_shape<DT>::rank;
      if constexpr (RNK == 0)
      {
         DT t{};
         t.value = XP(0, qx, qy, qz, e);
         t.gradient = dependent ? XD(0, qx, qy, qz, e) : 0.0;
         return t;
      }
      else if constexpr (RNK == 1)
      {
         constexpr int e0 = qf_param_shape<DT>::extents[0];
         DT t{};
         MFEM_UNROLL(e0)
         for (int dd = 0; dd < e0; ++dd)
         {
            t(dd).value = XP(dd, qx, qy, qz, e);
            t(dd).gradient = dependent ? XD(dd, qx, qy, qz, e) : 0.0;
         }
         return t;
      }
      else if constexpr (RNK == 2)
      {
         constexpr int e0 = qf_param_shape<DT>::extents[0];
         constexpr int e1 = qf_param_shape<DT>::extents[1];
         DT t{};
         MFEM_UNROLL(e0)
         for (int i = 0; i < e0; ++i)
         {
            MFEM_UNROLL(e1)
            for (int j = 0; j < e1; ++j)
            {
               t(i, j).value = XP(i + e0 * j, qx, qy, qz, e);
               t(i, j).gradient =
                  dependent ? XD(i + e0 * j, qx, qy, qz, e) : 0.0;
            }
         }
         return t;
      }
      else
      {
         static_assert(false, "Unsupported");
      }
   }

   // ─────────────────────────────────────────────────────
   template<typename T>
   static MFEM_HOST_DEVICE inline void
   qp_push(QReg<T> &reg, int qx, int qy, int qz, const T &out)
   {
      if constexpr (qf_param_uses_dual_v<T>)
      {
         lok::store_at<DIM, T, decltype(reg), false>(reg, qx, qy, qz, out);
      }
      else
      {
         constexpr int RNK = qf_param_shape<T>::rank;
         if constexpr (RNK == 0)
         {
            as_tensor<real_t>(&lok::at<DIM>(reg, qx, qy, qz)[0]) = out;
         }
         else if constexpr (RNK == 1)
         {
            constexpr int e0 = qf_param_shape<T>::extents[0];
            as_tensor<real_t, e0>(&lok::at<DIM>(reg, qx, qy, qz)[0]) = out;
         }
         else if constexpr (RNK == 2)
         {
            constexpr int e0 = qf_param_shape<T>::extents[0];
            constexpr int e1 = qf_param_shape<T>::extents[1];
            as_tensor<real_t, e0, e1>(&lok::at<DIM>(reg, qx, qy, qz)[0][0]) =
               out;
         }
         else
         {
            static_assert(false, "Unsupported");
         }
      }
   }

   // ─────────────────────────────────────────────────────
   template<typename T>
   static MFEM_HOST_DEVICE inline void
   qp_push_tangent(QReg<T> &reg, int qx, int qy, int qz, const T &out)
   {
      if constexpr (!qf_param_uses_dual_v<T>)
      {
         qp_push<T>(reg, qx, qy, qz, out);
      }
      else
      {
         lok::store_at<DIM, T, decltype(reg), true>(reg, qx, qy, qz, out);
      }
   }

   // ─────────────────────────────────────────────────────
   template<typename DT, typename YE_T>
   static MFEM_HOST_DEVICE inline void identity_qp_write_value(
      YE_T &YE, int qx, int qy, int qz, int e, const DT &qout)
   {
      constexpr int RNK = qf_param_shape<DT>::rank;
      if constexpr (qf_param_uses_dual_v<DT>)
      {
         if constexpr (RNK == 0)
         {
            YE(0, qx, qy, qz, e) = qf_store_value(qout);
         }
         else if constexpr (RNK == 1)
         {
            constexpr int e0 = qf_param_shape<DT>::extents[0];
            MFEM_UNROLL(e0)
            for (int dd = 0; dd < e0; ++dd)
            {
               YE(dd, qx, qy, qz, e) = qf_store_value(qout(dd));
            }
         }
         else if constexpr (RNK == 2)
         {
            constexpr int e0 = qf_param_shape<DT>::extents[0];
            constexpr int e1 = qf_param_shape<DT>::extents[1];
            MFEM_UNROLL(e0)
            for (int i = 0; i < e0; ++i)
            {
               MFEM_UNROLL(e1)
               for (int j = 0; j < e1; ++j)
               {
                  YE(i + e0 * j, qx, qy, qz, e) = qf_store_value(qout(i, j));
               }
            }
         }
         else
         {
            static_assert(false, "Unsupported");
         }
      }
   }

   // ─────────────────────────────────────────────────────
   template<typename DT, typename YE_T>
   static MFEM_HOST_DEVICE inline void identity_qp_write_tangent(
      YE_T &YE, int qx, int qy, int qz, int e, const DT &qout)
   {
      constexpr int RNK = qf_param_shape<DT>::rank;
      if constexpr (qf_param_uses_dual_v<DT>)
      {
         if constexpr (RNK == 0)
         {
            YE(0, qx, qy, qz, e) = qf_store_gradient(qout);
         }
         else if constexpr (RNK == 1)
         {
            constexpr int e0 = qf_param_shape<DT>::extents[0];
            MFEM_UNROLL(e0)
            for (int dd = 0; dd < e0; ++dd)
            {
               YE(dd, qx, qy, qz, e) = qf_store_gradient(qout(dd));
            }
         }
         else if constexpr (RNK == 2)
         {
            constexpr int e0 = qf_param_shape<DT>::extents[0];
            constexpr int e1 = qf_param_shape<DT>::extents[1];
            MFEM_UNROLL(e0)
            for (int i = 0; i < e0; ++i)
            {
               MFEM_UNROLL(e1)
               for (int j = 0; j < e1; ++j)
               {
                  YE(i + e0 * j, qx, qy, qz, e) = qf_store_gradient(qout(i, j));
               }
            }
         }
         else
         {
            static_assert(false, "Unsupported");
         }
      }
   }

   // ─────────────────────────────────────────────────────
   /// Integrate qp scalars against test basis functions.
   /// Since we dispatch based on the DofToQuadMap, we can deal with both
   /// scalar and vector FE.
   template<typename ArgRegT, typename YE_T, typename FieldParamT>
   static inline MFEM_HOST_DEVICE void WriteValue(Shared &s,
                                                  const int e,
                                                  const DofToQuadMap &dtq,
                                                  const YE_T &YE,
                                                  ArgRegT &rarg)
   {
      if (dtq.IsVectorFE())
      {
         backend_t::template write_vector<Value<>>(s, e, dtq, YE, rarg);
         return;
      }
      backend_t::template write_value<FieldParamT>(
         s, e, dtq.D1D(), dtq.Q1D(), dtq.B, YE, rarg);
   }

   // ─────────────────────────────────────────────────────
   /// Integrate qp scalars against divergence of test basis.
   template<typename ArgRegT, typename YE_T>
   static inline MFEM_HOST_DEVICE void WriteDiv(Shared &s,
                                                const int e,
                                                const DofToQuadMap &dtq,
                                                const YE_T &YE,
                                                ArgRegT &rarg)
   {
      backend_t::template write_vector<Div<>>(s, e, dtq, YE, rarg);
   }

   // ─────────────────────────────────────────────────────
   template<int RNK,
            typename ArgRegT,
            typename YE_T,
            typename FieldParamT>
   static inline MFEM_HOST_DEVICE void WriteGradient(Shared &s,
                                                     const int e,
                                                     const DofToQuadMap &dtq,
                                                     YE_T &YE,
                                                     ArgRegT &rarg)
   {
      backend_t::template write_gradient<RNK, ArgRegT, YE_T, FieldParamT>(
         s, e, dtq.D1D(), dtq.Q1D(), dtq.B, dtq.G, YE, rarg);
   }
};

/// @brief Dispatch to a compile-time LO kernel matching runtime @a q1d.
template <typename LOKernelTable, int DIM, int MQ1 = LocalQFLOBackendMQ1()>
inline typename LOKernelTable::KernelSignature
DispatchLOKernelByQ1D(int q1d)
{
   MFEM_VERIFY(q1d >= 2 && q1d <= MQ1,
               "Unsupported LO quadrature order: " << q1d);
   // 1D: one point per thread, a single kernel serves every q1d <= MQ1
   if constexpr (DIM == 1) { return LOKernelTable::template Kernel<1, MQ1>(); }
   else
   {
      switch (q1d)
      {
         case 2: return LOKernelTable::template Kernel<DIM, 2>();
         case 3:
            if constexpr (MQ1 >= 3)
            {
               return LOKernelTable::template Kernel<DIM, 3>();
            }
            break;
         case 4:
            if constexpr (MQ1 >= 4)
            {
               return LOKernelTable::template Kernel<DIM, 4>();
            }
            break;
         case 5:
            if constexpr (MQ1 >= 5)
            {
               return LOKernelTable::template Kernel<DIM, 5>();
            }
            break;
         case 6:
            if constexpr (MQ1 >= 6)
            {
               return LOKernelTable::template Kernel<DIM, 6>();
            }
            break;
         case 7:
            if constexpr (MQ1 >= 7)
            {
               return LOKernelTable::template Kernel<DIM, 7>();
            }
            break;
         case 8:
            if constexpr (MQ1 >= 8)
            {
               return LOKernelTable::template Kernel<DIM, 8>();
            }
            break;
         default: return nullptr;
      }
   }
   return nullptr;
}

/// @brief Select the compile-time LO kernel for runtime @a dim.
///
/// QFDIM is deduced at compile-time from the q-function signature.
/// If it is not possible to deduce the dimension (QFDIM=0), we fallback
/// to the original runtime dispatching, which means we emit the 1D, 2D and 3D
/// branches.
template <typename LOKernelTable, int QFDIM, int MQ1 = LocalQFLOBackendMQ1()>
inline typename LOKernelTable::KernelSignature
DispatchLOKernelByDim(int dim, int q1d)
{
   if constexpr (QFDIM >= 1 && QFDIM <= 3)
   {
      MFEM_VERIFY(dim == QFDIM,
                  "mesh dimension " << dim << " does not match the " << QFDIM
                  << "D q-function signature this integrator was built from");
      return DispatchLOKernelByQ1D<LOKernelTable, QFDIM, MQ1>(q1d);
   }
   else
   {
      // Couldn't deduce the dimension from the q-function signature,
      // we fall back to original runtime dispatching.
      if (dim == 1)
      {
         return DispatchLOKernelByQ1D<LOKernelTable, 1, MQ1>(q1d);
      }
      if (dim == 2)
      {
         return DispatchLOKernelByQ1D<LOKernelTable, 2, MQ1>(q1d);
      }
      if (dim == 3)
      {
         return DispatchLOKernelByQ1D<LOKernelTable, 3, MQ1>(q1d);
      }
      MFEM_ABORT("Unsupported dimension " << dim);
      return nullptr;
   }
}

} // namespace mfem::future
