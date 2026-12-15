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

#include "../../integrator_ctx.hpp"
#include "../../../kernels.hpp"

#include "kernels.hpp"
#include "util.hpp"

#include <algorithm>
#include <array>
#include <type_traits>
#include <vector>

namespace ker = mfem::kernels::internal;

namespace mfem::future::LocalQFImpl
{

namespace detail
{

template<int DIM>
MFEM_HOST_DEVICE inline int tensor_idx(int x, int y, int z, int N)
{
   static_assert(DIM >= 1 && DIM <= 3);
   if constexpr (DIM < 3) { assert(z == 0); }
   return x + N * (y + N * z);
}

template<int DIM>
MFEM_HOST_DEVICE inline real_t
trial_basis_weight_value(const DeviceTensor<3, const real_t> &B,
                         const int qx,
                         const int qy,
                         const int qz,
                         const int Jx,
                         const int Jy,
                         const int Jz)
{
   static_assert(DIM >= 1 && DIM <= 3);
   return B(qx, 0, Jx) * ((DIM > 1) ? B(qy, 0, Jy) : 1.0) *
          ((DIM > 2) ? B(qz, 0, Jz) : 1.0);
}

template<int DIM>
MFEM_HOST_DEVICE inline real_t
trial_basis_weight_gradient(const DeviceTensor<3, const real_t> &B,
                            const DeviceTensor<3, const real_t> &G,
                            const int m,
                            const int qx,
                            const int qy,
                            const int qz,
                            const int Jx,
                            const int Jy,
                            const int Jz)
{
   const auto Gx = G(qx, 0, Jx), Gy = G(qy, 0, Jy);
   const auto Bx = B(qx, 0, Jx), By = B(qy, 0, Jy);
   if constexpr (DIM == 1)
   {
      MFEM_CONTRACT_VAR(m & qz & Jz);
      return Gx;
   }
   else if constexpr (DIM == 2)
   {
      MFEM_CONTRACT_VAR(qz & Jz);
      return (m == 0) ? Gx * By : Bx * Gy;
   }
   else
   {
      const auto Bz = B(qz, 0, Jz), Gz = G(qz, 0, Jz);
      return (m == 0)   ? Gx * By * Bz
             : (m == 1) ? Bx * Gy * Bz
             : (m == 2) ? Bx * By * Gz
             : (assert(false), 0.0);
   }
}

// Takes the unified per-axis basis for vector FE and returns weight for given axis, qp, dof
MFEM_HOST_DEVICE inline real_t
vector_fe_weight(const real_t *const *basis, const int q1d, const int axis,
                 const int q, const int d)
{
   return basis[axis][q + q1d * d];
}


template<int DIM, int MQ1, typename Shared, typename output_t>
MFEM_HOST_DEVICE void
map_quadrature_data_to_fields(DeviceTensor<2, real_t> &y,
                              const DeviceTensor<3, real_t> &f,
                              const output_t &output,
                              const DofToQuadMap &dtq,
                              Shared &s,
                              const int tv_dof = -1)
{
   using output_fop_t = std::decay_t<output_t>;
   const auto B = dtq.B, G = dtq.G;
   const bool f_slab = (tv_dof >= 0);
   const int vdim = output.vdim;
   const int vd_begin = f_slab ? tv_dof : 0;
   const int vd_end = f_slab ? tv_dof + 1 : vdim;

   if constexpr (is_value_fop_v<output_fop_t>)
   {
      const auto [q1d, unused, d1d] = B.GetShape();
      MFEM_CONTRACT_VAR(unused);
      const int test_dim = output.size_on_qp / vdim;
      MFEM_CONTRACT_VAR(test_dim);
      const int f_vdim = f_slab ? 1 : vdim;

      if constexpr (DIM == 1)
      {
         const auto fqp = Reshape(&f(0, 0, 0), f_vdim, test_dim, q1d);
         auto yd = Reshape(&y(0, 0), d1d, vdim);
         for (int vd = vd_begin; vd < vd_end; vd++)
         {
            const int fi = f_slab ? 0 : vd;
            MFEM_FOREACH_THREAD(dx, x, d1d)
            {
               real_t u = 0.0;
               for (int qx = 0; qx < q1d; qx++) { u += B(qx, 0, dx) * fqp(fi, 0, qx); }
               yd(dx, vd) += u;
            }
            MFEM_SYNC_THREAD;
         }
      }
      else if constexpr (DIM == 2)
      {
         const auto fqp = Reshape(&f(0, 0, 0), f_vdim, test_dim, q1d, q1d);
         auto yd = Reshape(&y(0, 0), d1d, d1d, vdim);
         ker::LoadMatrix(d1d, q1d, B, s.B);
         ker::s_regs2d_t<MQ1> r_qp, Y;
         for (int vd = vd_begin; vd < vd_end; vd++)
         {
            const int fi = f_slab ? 0 : vd;
            MFEM_FOREACH_THREAD(qy, y, q1d)
            MFEM_FOREACH_THREAD(qx, x, q1d)
            { r_qp[qy][qx] = fqp(fi, 0, qx, qy); }
            MFEM_SYNC_THREAD;
            ker::Eval2d<MQ1, true>(d1d, q1d, s.M, s.B, r_qp, Y);
            MFEM_FOREACH_THREAD(dy, y, d1d)
            MFEM_FOREACH_THREAD(dx, x, d1d) { yd(dx, dy, vd) += Y[dy][dx]; }
            MFEM_SYNC_THREAD;
         }
      }
      else
      {
         const auto fqp = Reshape(&f(0, 0, 0), f_vdim, test_dim, q1d, q1d, q1d);
         auto yd = Reshape(&y(0, 0), d1d, d1d, d1d, vdim);
         ker::LoadMatrix(d1d, q1d, B, s.B);
         ker::s_regs3d_t<MQ1> f_qp, Y;
         for (int vd = vd_begin; vd < vd_end; vd++)
         {
            const int fi = f_slab ? 0 : vd;
            for (int qz = 0; qz < q1d; qz++)
            {
               MFEM_FOREACH_THREAD(qy, y, q1d)
               MFEM_FOREACH_THREAD(qx, x, q1d)
               { f_qp[qz][qy][qx] = fqp(fi, 0, qx, qy, qz); }
            }
            MFEM_SYNC_THREAD;
            ker::Eval3d<MQ1, true>(d1d, q1d, s.M, s.B, f_qp, Y);
            for (int dz = 0; dz < d1d; dz++)
            {
               MFEM_FOREACH_THREAD(dy, y, d1d)
               MFEM_FOREACH_THREAD(dx, x, d1d)
               { yd(dx, dy, dz, vd) += Y[dz][dy][dx]; }
            }
            MFEM_SYNC_THREAD;
         }
      }
   }
   else if constexpr (is_gradient_fop_v<output_fop_t>)
   {
      const auto [q1d, unused, d1d] = G.GetShape();
      MFEM_CONTRACT_VAR(unused);
      const int test_dim = output.size_on_qp / vdim;
      const int f_vdim = f_slab ? 1 : vdim;

      if constexpr (DIM == 1)
      {
         const auto fqp = Reshape(&f(0, 0, 0), f_vdim, test_dim, q1d);
         auto yd = Reshape(&y(0, 0), d1d, vdim);
         for (int vd = vd_begin; vd < vd_end; vd++)
         {
            const int fi = f_slab ? 0 : vd;
            MFEM_FOREACH_THREAD(dx, x, d1d)
            {
               real_t u = 0.0;
               for (int qx = 0; qx < q1d; qx++) { u += G(qx, 0, dx) * fqp(fi, 0, qx); }
               yd(dx, vd) += u;
            }
            MFEM_SYNC_THREAD;
         }
      }
      else if constexpr (DIM == 2)
      {
         const auto fqp = Reshape(&f(0, 0, 0), f_vdim, test_dim, q1d, q1d);
         auto yd = Reshape(&y(0, 0), d1d, d1d, vdim);
         ker::LoadMatrix(d1d, q1d, B, s.B);
         ker::LoadMatrix(d1d, q1d, G, s.G);
         ker::m_regs2d_t<1, DIM, MQ1> X, Y;
         for (int vd = vd_begin; vd < vd_end; vd++)
         {
            const int fi = f_slab ? 0 : vd;
            MFEM_FOREACH_THREAD(qx, x, q1d)
            MFEM_FOREACH_THREAD(qy, y, q1d)
            for (int k = 0; k < DIM; k++)
            {
               X[0][k][qy][qx] = fqp(fi, k, qx, qy);
            }
            MFEM_SYNC_THREAD;
            ker::Grad2d<1, DIM, MQ1, true>(d1d, q1d, s.M, s.B, s.G, X, Y);
            MFEM_FOREACH_THREAD(dy, y, d1d)
            MFEM_FOREACH_THREAD(dx, x, d1d)
            {
               real_t u = 0.0;
               for (int k = 0; k < DIM; k++) { u += Y[0][k][dy][dx]; }
               yd(dx, dy, vd) += u;
            }
            MFEM_SYNC_THREAD;
         }
      }
      else
      {
         const auto fqp = Reshape(&f(0, 0, 0), f_vdim, test_dim, q1d, q1d, q1d);
         auto yd = Reshape(&y(0, 0), d1d, d1d, d1d, vdim);
         ker::LoadMatrix(d1d, q1d, B, s.B);
         ker::LoadMatrix(d1d, q1d, G, s.G);
         ker::m_regs3d_t<1, DIM, MQ1> X, Y;
         for (int vd = vd_begin; vd < vd_end; vd++)
         {
            const int fi = f_slab ? 0 : vd;
            for (int qz = 0; qz < q1d; qz++)
            {
               MFEM_FOREACH_THREAD(qy, y, q1d)
               MFEM_FOREACH_THREAD(qx, x, q1d)
               for (int k = 0; k < DIM; k++)
               {
                  X[0][k][qz][qy][qx] = fqp(fi, k, qx, qy, qz);
               }
            }
            MFEM_SYNC_THREAD;
            ker::Grad3d<1, DIM, MQ1, true>(d1d, q1d, s.M, s.B, s.G, X, Y);
            for (int dz = 0; dz < d1d; dz++)
            {
               MFEM_FOREACH_THREAD(dy, y, d1d)
               MFEM_FOREACH_THREAD(dx, x, d1d)
               {
                  real_t u = 0.0;
                  for (int k = 0; k < DIM; k++) { u += Y[0][k][dz][dy][dx]; }
                  yd(dx, dy, dz, vd) += u;
               }
            }
            MFEM_SYNC_THREAD;
         }
      }
   }
   else if constexpr (is_identity_fop_v<output_fop_t>)
   {
      const auto [q1d, unused, d1d] = B.GetShape();
      MFEM_CONTRACT_VAR(unused);
      MFEM_CONTRACT_VAR(d1d);

      const int f_sq = f_slab ? 1 : output.size_on_qp;
      const int sq_begin = f_slab ? tv_dof : 0;
      const int sq_end = f_slab ? tv_dof + 1 : output.size_on_qp;

      const int qy1d = ny<DIM>(q1d), qz1d = nz<DIM>(q1d);
      const auto fqp = Reshape(&f(0, 0, 0), f_sq, q1d, qy1d, qz1d);
      auto yqp = Reshape(&y(0, 0), output.size_on_qp, q1d, qy1d, qz1d);
      for (int sq = sq_begin; sq < sq_end; sq++)
      {
         for (int qz = 0; qz < qz1d; qz++)
         {
            MFEM_FOREACH_THREAD(qy, y, qy1d)
            MFEM_FOREACH_THREAD(qx, x, q1d)
            { yqp(sq, qx, qy, qz) = fqp(0, qx, qy, qz); }
         }
         MFEM_SYNC_THREAD;
      }
   }
   else
   {
      MFEM_ABORT_KERNEL("quadrature data mapping to field is not implemented"
                        " for this field descriptor with sum factorization on"
                        " tensor product elements");
   }
}


/// Contract fhat against the test basis of a tensor-product vector element,
/// accumulating one column of the element matrix.
//
//
template<int DIM, typename backend_t, typename output_fop_t, typename Shared>
MFEM_HOST_DEVICE void
map_quadrature_data_to_vector_fe(DeviceTensor<2, real_t> &y,
                                 const DeviceTensor<3, real_t> &f,
                                 const DofToQuadMap &dtq,
                                 Shared &s)
{
   static_assert(is_value_fop_v<output_fop_t> || is_div_fop_v<output_fop_t>,
                 "vector FE sparse assembly supports Value and Div outputs");

   const int q1d = dtq.Q1D();
   for (int c = 0; c < dtq.range_dim; c++)
   {
      const VecTerm vt = vector_term<output_fop_t>(c, 0);
      const real_t *basis[3] = { dtq.Basis(c, 0, vt.deriv_dir == 0),
                                 dtq.Basis(c, 1, vt.deriv_dir == 1),
                                 dtq.Basis(c, 2, vt.deriv_dir == 2)
                               };

      const int ndx = dtq.Extent(c, 0);
      const int ndy = dtq.Extent(c, 1);
      const int ndz = (DIM == 2) ? 1 : dtq.Extent(c, 2);
      const int off = dtq.Offset(c);

      backend_t::DiagContract(
         s, ndx, ndy, ndz, q1d,
         [&](int axis, int q, int d)
      { return vector_fe_weight(basis, q1d, axis, q, d); },
      [&](int, int, int) { return real_t(1.0); },
      [&](int q) { return f(0, vt.slot, q); },
      [&](int dx, int dy, int dz, real_t u)
      { y(off + dx + ndx * (dy + ndy * dz), 0) += u; });
   }
}

/// Capacity of the shared fhat slab through which sparse assembly
/// contracts one element-matrix column: four values per quadrature point at
/// the largest supported q1d.
template<int DIM, int MQ1>
constexpr int fhat_slab_capacity()
{
   return 4 * MQ1 * ny<DIM>(MQ1) * nz<DIM>(MQ1);
}

template<int DIM,
         int MQ1,
         typename backend_t,
         typename Shared,
         typename input_fop_ts,
         std::size_t n_inputs,
         typename output_fop_t>
MFEM_HOST_DEVICE inline MFEM_FORCE_INLINE
void assemble_element_mat_sumfact(
   const DeviceTensor<5, real_t> &Ae,
   const DeviceTensor<5, const real_t> &qpdc,
   const int e,
   const DeviceTensor<1, const real_t> &itod,
   const input_fop_ts &inputs,
   const output_fop_t &output,
   const std::array<DofToQuadMap, n_inputs> &input_dtq_maps,
   const DofToQuadMap &output_dtq,
   const int row_offset,
   const int test_vdim,
   const int test_op_dim,
   const int q1d,
   const int num_trial_dof_1d,
   real_t *fhat_storage,
   Shared &smem)
{
   // fhat holds one element-matrix column at the quadrature points. The caller
   // allocates it once and every output reuses it in turn.
   static constexpr int FHAT_SLAB_MAX = fhat_slab_capacity<DIM, MQ1>();

   static constexpr bool grad_out = is_gradient_fop_v<output_fop_t>;
   static constexpr bool ident_out = is_identity_fop_v<output_fop_t>;

   // qpdc shape: (nq, trial_vdim, total_trial_op_dim, output_size_on_qp, ne),
   // where output_size_on_qp spans every output FieldOperator (multi-output mode).
   // The columns are vdim fastest, see derivative_cache_col. The rows of one
   // output start at @a row_offset and are laid out as i * test_op_dim + k,
   // matching how DerivativeSetup writes the cache.
   const int trial_vdim = qpdc.GetShape()[1];
   const int num_test_dof = Ae.GetShape()[0];
   const int nq = qpdc.GetShape()[0];
   const int size_on_qp = output.size_on_qp;

#if !(defined(MFEM_USE_CUDA) || defined(MFEM_USE_HIP))
   MFEM_VERIFY(test_op_dim <= DIM,
               "DerivativeAssemble: test_op_dim exceeds spatial DIM");
   MFEM_VERIFY(test_op_dim * nq <= FHAT_SLAB_MAX,
               "DerivativeAssemble: fhat slab exceeds capacity");
#endif

   const auto &inputs_ref = inputs;

   // Iterate quadrature points using the thread-block mapping
   const auto foreach_qp = [&](auto &&body)
   {
      for (int qz = 0; qz < nz<DIM>(q1d); qz++)
      {
         MFEM_FOREACH_THREAD(qy, y, ny<DIM>(q1d))
         MFEM_FOREACH_THREAD(qx, x, q1d) { body(qx, qy, qz); }
      }
   };

   const auto zero_slab = [&](const int n_comp)
   {
      foreach_qp([&](const int qx, const int qy, const int qz)
      {
         const int q = tensor_idx<DIM>(qx, qy, qz, q1d);
         for (int k = 0; k < n_comp; k++) { fhat_storage[k * nq + q] = 0.0; }
      });
      MFEM_SYNC_THREAD;
   };

   const auto accumulate_tv = [&](const int Jx,
                                  const int Jy,
                                  const int Jz,
                                  const int j,
                                  const int tv,
                                  const int tod_only = -1)
   {
      int m_offset = 0;
      for_constexpr<n_inputs>([&](auto inp)
      {
         using fop_t = std::decay_t<decltype(get<inp>(inputs_ref))>;

         const int trial_op_dim = static_cast<int>(itod(static_cast<int>(inp)));
         if (trial_op_dim == 0) { return; }

         const auto &B = input_dtq_maps[inp].B;
         const auto &G = input_dtq_maps[inp].G;

         if constexpr (is_value_fop<fop_t>::value)
         {
            foreach_qp([&](const int qx, const int qy, const int qz)
            {
               const int q = tensor_idx<DIM>(qx, qy, qz, q1d);
               const real_t w =
                  trial_basis_weight_value<DIM>(B, qx, qy, qz, Jx, Jy, Jz);
               for (int m = 0; m < trial_op_dim; m++)
               {
                  for (int k = 0; k < test_op_dim; k++)
                  {
                     if (tod_only >= 0 && k != tod_only) { continue; }
                     const real_t f = qpdc(q, j, m + m_offset, row_offset + tv * test_op_dim + k, e);
                     if constexpr (grad_out && !ident_out)
                     {
                        fhat_storage[k * nq + q] += f * w;
                     }
                     else
                     {
                        fhat_storage[q] += f * w;
                     }
                  }
               }
            });
         }
         else if constexpr (is_gradient_fop<fop_t>::value)
         {
            foreach_qp([&](const int qx, const int qy, const int qz)
            {
               const int q = tensor_idx<DIM>(qx, qy, qz, q1d);
               for (int m = 0; m < trial_op_dim; m++)
               {
                  const real_t w = trial_basis_weight_gradient<DIM>(
                                      B, G, m, qx, qy, qz, Jx, Jy, Jz);
                  for (int k = 0; k < test_op_dim; k++)
                  {
                     if (tod_only >= 0 && k != tod_only) { continue; }
                     const real_t f =
                        qpdc(q, j, m + m_offset,
                             row_offset + tv * test_op_dim + k, e);
                     if constexpr (grad_out && !ident_out)
                     {
                        fhat_storage[k * nq + q] += f * w;
                     }
                     else
                     {
                        fhat_storage[q] += f * w;
                     }
                  }
               }
            });
         }
         else
         {
            MFEM_ABORT_KERNEL("sum factorized sparse matrix assemble routine "
                              "not implemented for field operator");
         }
         MFEM_SYNC_THREAD;
         m_offset += trial_op_dim;
      });
   };

   // ── Vector tensor-product (ND/RT) blocks ─────────────────────────────────

   // Check if there is a vector finite element among the input fields
   const DofToQuadMap *tvfe_ptr = nullptr;
   for_constexpr<n_inputs>([&](auto inp)
   {
      if (tvfe_ptr == nullptr &&
          static_cast<int>(itod(static_cast<int>(inp))) != 0 &&
          input_dtq_maps[inp].IsVectorFE())
      {
         tvfe_ptr = &input_dtq_maps[inp];
      }
   });

   // Vector trial FE assembly branch
   if (tvfe_ptr != nullptr)
   {
      const DofToQuadMap &tvfe = *tvfe_ptr;
      for (int tv = 0; tv < test_vdim; tv++)
      {
         for (int cj = 0; cj < tvfe.range_dim; cj++)
         {
            const int ex = tvfe.Extent(cj, 0);
            const int ey = tvfe.Extent(cj, 1);
            const int ez = (DIM == 2) ? 1 : tvfe.Extent(cj, 2);
            const int off_j = tvfe.Offset(cj);

            for (int Jz = 0; Jz < ez; Jz++)
            {
               for (int Jy = 0; Jy < ey; Jy++)
               {
                  for (int Jx = 0; Jx < ex; Jx++)
                  {
                     // 1. Select one vector-FE trial dof and its element-matrix column.
                     const int J = off_j + Jx + ex * (Jy + ey * Jz);
                     auto bvtfhat =
                        Reshape(&Ae(0, 0, J, 0, e), num_test_dof, test_vdim);
                     auto fhat = Reshape(&fhat_storage[0], 1, test_op_dim, nq);

                     // 2. Zero initialize fhat for the current test component
                     for (int tod = 0; tod < test_op_dim; tod++)
                     {
                        foreach_qp([&](const int qx, const int qy, const int qz)
                        {
                           const int q = tensor_idx<DIM>(qx, qy, qz, q1d);
                           fhat(0, tod, q) = 0.0;
                        });
                     }
                     MFEM_SYNC_THREAD;

                     // 3. Loop over input fields and assemble contributions
                     int m_offset = 0;
                     for_constexpr<n_inputs>([&](auto s2)
                     {
                        using fop_t =
                           std::decay_t<decltype(get<s2>(inputs_ref))>;
                        const int trial_op_dim =
                           static_cast<int>(itod(static_cast<int>(s2)));
                        if (trial_op_dim == 0) { return; }

                        if constexpr (is_value_fop_v<fop_t> ||
                                      is_div_fop_v<fop_t>)
                        {
                           const auto &vfe = input_dtq_maps[s2];
                           const VecTerm vt = vector_term<fop_t>(cj, 0);
                           const real_t *basis[3] =
                           {
                              vfe.Basis(cj, 0, vt.deriv_dir == 0),
                              vfe.Basis(cj, 1, vt.deriv_dir == 1),
                              vfe.Basis(cj, 2, vt.deriv_dir == 2)
                           };

                           const int col = m_offset + vt.slot;

                           foreach_qp([&](const int qx, const int qy,
                                          const int qz)
                           {
                              const int q = tensor_idx<DIM>(qx, qy, qz, q1d);
                              const real_t w =
                                 basis[0][qx + q1d * Jx] *
                                 basis[1][qy + q1d * Jy] *
                                 ((DIM == 3) ? basis[2][qz + q1d * Jz] : 1.0);
                              for (int k = 0; k < test_op_dim; k++)
                              {
                                 const real_t f = qpdc(q, 0, col,
                                                       row_offset + tv * test_op_dim + k, e);
                                 fhat(0, k, q) += f * w;
                              }
                           });
                        }
                        else
                        {
                           MFEM_ABORT_KERNEL(
                              "sum factorized sparse matrix assemble routine "
                              "not implemented for field operator");
                        }
                        MFEM_SYNC_THREAD;
                        m_offset += trial_op_dim;
                     });

                     // 4. Project the quadrature result through the transpose test basis.
                     if (output_dtq.IsVectorFE())
                     {
                        if constexpr (is_value_fop_v<output_fop_t> ||
                                      is_div_fop_v<output_fop_t>)
                        {
                           map_quadrature_data_to_vector_fe<
                           DIM, backend_t, output_fop_t>(
                              bvtfhat, fhat, output_dtq, smem);
                        }
                        else
                        {
                           MFEM_ABORT_KERNEL(
                              "vector FE sparse assembly supports Value and Div outputs");
                        }
                     }
                     else
                     {
                        map_quadrature_data_to_fields<DIM, MQ1>(
                           bvtfhat, fhat, output, output_dtq, smem, tv);
                     }
                  }
               }
            }
         }
      }
      return;
   }

   // Scalar trial FE assembly branch
   for (int Jz = 0; Jz < nz<DIM>(num_trial_dof_1d); Jz++)
   {
      for (int Jy = 0; Jy < ny<DIM>(num_trial_dof_1d); Jy++)
      {
         for (int Jx = 0; Jx < num_trial_dof_1d; Jx++)
         {
            const int J = tensor_idx<DIM>(Jx, Jy, Jz, num_trial_dof_1d);
            for (int j = 0; j < trial_vdim; j++)
            {
               auto bvtfhat =
                  Reshape(&Ae(0, 0, J, j, e), num_test_dof, test_vdim);
               const int fhat_size = test_vdim * test_op_dim * nq;

               if (fhat_size <= FHAT_SLAB_MAX)
               {
                  auto fhat =
                     Reshape(&fhat_storage[0], test_vdim, test_op_dim, nq);
                  for (int tv = 0; tv < test_vdim; tv++)
                  {
                     for (int tod = 0; tod < test_op_dim; tod++)
                     {
                        foreach_qp([&](const int qx, const int qy, const int qz)
                        {
                           const int q = tensor_idx<DIM>(qx, qy, qz, q1d);
                           fhat(tv, tod, q) = 0.0;
                        });
                     }
                  }
                  MFEM_SYNC_THREAD;

                  int m_offset = 0;
                  for_constexpr<n_inputs>([&](auto inp)
                  {
                     using fop_t = std::decay_t<decltype(get<inp>(inputs_ref))>;

                     const int trial_op_dim =
                        static_cast<int>(itod(static_cast<int>(inp)));
                     if (trial_op_dim == 0) { return; }

                     const auto &B = input_dtq_maps[inp].B;
                     const auto &G = input_dtq_maps[inp].G;

                     if constexpr (is_value_fop<fop_t>::value)
                     {
                        foreach_qp([&](const int qx, const int qy, const int qz)
                        {
                           const int q = tensor_idx<DIM>(qx, qy, qz, q1d);
                           const real_t w = trial_basis_weight_value<DIM>(
                                               B, qx, qy, qz, Jx, Jy, Jz);
                           for (int m = 0; m < trial_op_dim; m++)
                           {
                              for (int i = 0; i < test_vdim; i++)
                              {
                                 for (int k = 0; k < test_op_dim; k++)
                                 {
                                    const real_t f =
                                       qpdc(q, j, m + m_offset, row_offset + i * test_op_dim + k, e);
                                    fhat(i, k, q) += f * w;
                                 }
                              }
                           }
                        });
                     }
                     else if constexpr (is_gradient_fop<fop_t>::value)
                     {
                        foreach_qp([&](const int qx, const int qy, const int qz)
                        {
                           const int q = tensor_idx<DIM>(qx, qy, qz, q1d);
                           for (int m = 0; m < trial_op_dim; m++)
                           {
                              const real_t w = trial_basis_weight_gradient<DIM>(
                                                  B, G, m, qx, qy, qz, Jx, Jy, Jz);
                              for (int i = 0; i < test_vdim; i++)
                              {
                                 for (int k = 0; k < test_op_dim; k++)
                                 {
                                    const real_t f =
                                       qpdc(q, j, m + m_offset,
                                            row_offset + i * test_op_dim + k,
                                            e);
                                    fhat(i, k, q) += f * w;
                                 }
                              }
                           }
                        });
                     }
                     else
                     {
                        MFEM_ABORT_KERNEL(
                           "sum factorized sparse matrix assemble routine "
                           "not implemented for field operator");
                     }
                     MFEM_SYNC_THREAD;
                     m_offset += trial_op_dim;
                  });
                  if (output_dtq.IsVectorFE())
                  {
                     if constexpr (is_value_fop_v<output_fop_t> ||
                                   is_div_fop_v<output_fop_t>)
                     {
                        map_quadrature_data_to_vector_fe<
                        DIM, backend_t, output_fop_t>(
                           bvtfhat, fhat, output_dtq, smem);
                     }
                     else
                     {
                        MFEM_ABORT_KERNEL(
                           "vector FE sparse assembly supports Value and Div outputs");
                     }
                  }
                  else
                  {
                     map_quadrature_data_to_fields<DIM, MQ1>(
                        bvtfhat, fhat, output, output_dtq, smem);
                  }
               }
               else if constexpr (ident_out)
               {
                  for (int sq = 0; sq < size_on_qp; sq++)
                  {
                     const int tv = sq / test_op_dim;
                     const int tod = sq % test_op_dim;
                     zero_slab(1);
                     accumulate_tv(Jx, Jy, Jz, j, tv, tod);
                     auto f_slab = Reshape(&fhat_storage[0], 1, 1, nq);
                     map_quadrature_data_to_fields<DIM, MQ1>(
                        bvtfhat, f_slab, output, output_dtq, smem, sq);
                  }
               }
               else if constexpr (grad_out)
               {
                  for (int tv = 0; tv < test_vdim; tv++)
                  {
                     zero_slab(test_op_dim);
                     accumulate_tv(Jx, Jy, Jz, j, tv);
                     auto f_slab =
                        Reshape(&fhat_storage[0], 1, test_op_dim, nq);
                     map_quadrature_data_to_fields<DIM, MQ1>(
                        bvtfhat, f_slab, output, output_dtq, smem, tv);
                  }
               }
               else
               {
                  for (int tv = 0; tv < test_vdim; tv++)
                  {
                     zero_slab(1);
                     accumulate_tv(Jx, Jy, Jz, j, tv);
                     auto f_slab = Reshape(&fhat_storage[0], 1, 1, nq);
                     map_quadrature_data_to_fields<DIM, MQ1>(
                        bvtfhat, f_slab, output, output_dtq, smem, tv);
                  }
               }
            }
         }
      }
   }
}

} // namespace detail

// ────────────────────────────────────────────────────────────────────────────
// Assemble sparse Jacobian from cached quadrature derivatives (tensor 2D/3D)
template<int derivative_id,
         typename qfunc_t,
         typename inputs_t,
         typename outputs_t,
         typename entity_t>
class DerivativeAssemble
{
   static constexpr auto inout_tuple =
   merge_mfem_tuples_as_empty_std_tuple(inputs_t {}, outputs_t{});
   static constexpr auto filtered_inout_tuple = filter_fields(inout_tuple);
   static constexpr size_t nfields =
      count_unique_field_ids(filtered_inout_tuple);

   static constexpr std::size_t n_inputs = tuple_size<inputs_t>::value;
   static constexpr std::size_t n_outputs = tuple_size<outputs_t>::value;

   const IntegratorContext<entity_t> ctx;
   const size_t qp_cache_slot;
   inputs_t inputs;
   outputs_t outputs;
   const bool use_sum_factorization;
   const std::vector<const DofToQuad *> dtqs;
   const std::array<DofToQuadMap, n_inputs> input_dtq_maps;
   const std::array<DofToQuadMap, n_outputs> output_dtq_maps;
   const std::array<bool, n_inputs> input_is_dependent;

   /// Tile size the kernel must be built at: the shared B/G arrays are square
   /// [MQ1][MQ1] but hold a q1d x d1d matrix, so MQ1 must cover both extents.
   int tile_size() const
   { return kernel_tile_size(q1d, input_dtq_maps, output_dtq_maps); }

   const size_t trial_field_uf;
   /// Column space of every row block. GetDerivative differentiates w.r.t. one
   /// field, so there is exactly one trial space. Null when that field is not
   /// an FE space, in which case nothing can be assembled.
   const ParFiniteElementSpace *trial_fes;
   /// Per-output row geometry of the quadrature point cache. DerivativeSetup
   /// lays that cache out over every output FieldOperator, so reading it needs
   /// all of them.
   const std::array<int, n_outputs> out_vdim;
   const std::array<int, n_outputs> out_op_dim;
   const std::array<int, n_outputs> out_offsets;
   const int output_size_on_qp;
   /// Output operators grouped by field in first-appearance order. Descriptor
   /// indices map those local groups back to the ordering of ctx.outfds.
   const std::shared_ptr<const OutputFieldGroups<outputs_t>> output_groups;
   const std::vector<bool> group_assemblable;
   const int trial_vdim;
   const int trial_op_dim;
   const int num_trial_dof;
   const int dim, ne, nq, q1d;
   const int num_trial_dof_1d;
   const int total_trial_op_dim;
   mutable Vector inputs_trial_op_dim;
public:
   DerivativeAssemble() = delete;

   DerivativeAssemble(IntegratorContext<entity_t> ctx_in,
                      qfunc_t /*qfunc*/,
                      inputs_t inputs_in,
                      outputs_t outputs_in,
                      size_t qp_cache_slot_in,
                      std::shared_ptr<const OutputFieldGroups<outputs_t>>
                      output_groups_in):
      ctx(ctx_in), qp_cache_slot(qp_cache_slot_in), inputs(inputs_in),
      outputs(outputs_in), use_sum_factorization(
         [&]
   {
      const Element::Type etype =
         Element::TypeFromGeometry(ctx_in.mesh.GetTypicalElementGeometry());
      return (etype == Element::SEGMENT || etype == Element::QUADRILATERAL ||
              etype == Element::HEXAHEDRON);
   }()),
   dtqs(
      [&]
   {
      const DofToQuad::Mode dtq_mode = use_sum_factorization
      ? DofToQuad::Mode::TENSOR
      : DofToQuad::Mode::FULL;
      std::vector<const DofToQuad *> maps;
      maps.reserve(ctx_in.unionfds.size());
      for (const auto &field : ctx_in.unionfds)
      {
         maps.emplace_back(
            GetDofToQuad<entity_t>(field, ctx_in.ir, dtq_mode));
      }
      return maps;
   }()),
   input_dtq_maps(create_dtq_maps<entity_t>(
                     inputs,
                     dtqs,
                     create_union_field_map_for_dtq(ctx_in, inputs),
                     ctx_in.unionfds,
                     ctx_in.ir)),
   output_dtq_maps(create_dtq_maps<entity_t>(
                      outputs,
                      dtqs,
                      create_union_field_map_for_dtq(ctx_in, outputs),
                      ctx_in.unionfds,
                      ctx_in.ir)),
   input_is_dependent(compute_input_is_dependent(inputs, derivative_id)),
   trial_field_uf(find_union_field_index(ctx_in, derivative_id)),
   trial_fes(
      [&]() -> const ParFiniteElementSpace *
   {
      // Not every field is an FE space: a derivative w.r.t. a ParameterSpace or
      // a QuadratureSpace has no basis to assemble columns against. That is
      // only an error if assembly is actually requested, so keep it null here
      // and report it in operator() instead of aborting registration.
      if (trial_field_uf >= ctx_in.unionfds.size()) { return nullptr; }
      const auto *fes = std::get_if<const ParFiniteElementSpace *>(
         &ctx_in.unionfds[trial_field_uf].data);
      return fes ? *fes : nullptr;
   }()),
   out_vdim(get_vdim(outputs)),
   out_op_dim(compute_out_op_dim(outputs)),
   out_offsets(compute_out_offsets(out_vdim, out_op_dim)),
   output_size_on_qp(
      [&]
   {
      int s = 0;
      for_constexpr_host<n_outputs>([&](auto o) { s += get<o>(outputs).size_on_qp; });
      return s;
   }()),
   output_groups(std::move(output_groups_in)),
   group_assemblable(
      [&]
   {
      // A row block can only be assembled when both its trial and test fields are
      // ParFiniteElementSpaces. Quadrature and parameter spaces have no element
      // basis or ElementRestriction through which to form a SparseMatrix.
      //
      // Identity outputs are also excluded for now as it has no supported mapping from
      // its pointwise quadrature rows into that FE row space.
      std::vector<bool> v(output_groups->field_ids.size(), false);
      if (trial_fes == nullptr) { return v; }
      for (size_t g = 0; g < v.size(); g++)
      {
         v[g] = output_groups->fes[g] != nullptr;
      }
      for_constexpr_host<n_outputs>([&](auto o)
      {
         using output_fop_t = std::decay_t<decltype(get<o>(outputs))>;
         if constexpr (is_identity_fop_v<output_fop_t>)
         {
            v[output_groups->output_to_group[o]] = false;
         }
      });
      return v;
   }()),
   trial_vdim(compute_trial_vdim(inputs, derivative_id)), trial_op_dim(
      [&]
   {
      int top = 0;
      for_constexpr_host<n_inputs>([&](auto i)
      {
         if (get<i>(inputs).GetFieldId() == derivative_id)
         {
            top = get<i>(inputs).size_on_qp / get<i>(inputs).vdim;
         }
      });
      return top;
   }()),
   num_trial_dof(trial_fes ?
                 EntityTraits<entity_t>::TypicalFE(*trial_fes)->GetDof() : 0),
   dim(GetEntityDimension<entity_t>(ctx_in.mesh)), ne(ctx_in.nentities),
   nq(ctx_in.ir.GetNPoints()), q1d(tensor_1d_size(nq, dim)),
   num_trial_dof_1d(
      [&]
   {
      // Dof extent of the trial basis (only the scalar trial branch uses it).
      int n = 0;
      for_constexpr<n_inputs>([&](auto i)
      {
         if (trial_fes && input_is_dependent[i]) { n = input_dtq_maps[i].D1D(); }
      });
      return n;
   }()), total_trial_op_dim(
      [&]
   {
      const auto in_qp_sizes =
      get_input_size_on_qp(inputs, std::make_index_sequence<n_inputs>{});
      return compute_total_trial_op_dim(
         inputs, input_is_dependent, in_qp_sizes);
   }()),
   inputs_trial_op_dim()
   {
      MFEM_ASSERT(nfields <= ctx.unionfds.size(),
                  "LocalQFBackend: the q-function uses more fields than the "
                  "operator has");
      MFEM_ASSERT(trial_field_uf != SIZE_MAX,
                  "DerivativeAssemble: trial field not found in unionfds");

      MFEM_ASSERT(trial_vdim > 0,
                  "LocalQFBackend: could not determine trial vdim");
      MFEM_ASSERT(total_trial_op_dim > 0,
                  "LocalQFBackend: no dependent inputs found");

      inputs_trial_op_dim.UseDevice(true);
      inputs_trial_op_dim.SetSize(n_inputs);
      auto inputs_trial_op_dim_host = inputs_trial_op_dim.HostWrite();
      for_constexpr_host<n_inputs>([&](auto i)
      {
         inputs_trial_op_dim_host[i] =
            input_is_dependent[i]
            ? get<i>(inputs).size_on_qp / get<i>(inputs).vdim
            : 0;
      });
   }

   /// @brief Add the entity matrices of every assemblable output field to
   /// @a banks, see future::detail::EntityMatrices.
   ///
   /// @a banks is indexed by position in ctx.outfds, so banks[f] receives the
   /// row block belonging to output field f. Slots this integrator writes
   /// nothing assemblable to -- quadrature or parameter spaces, or fields it
   /// does not touch at all -- are left alone.
   void operator()(std::vector<future::detail::EntityMatrices> &banks,
                   const std::vector<Vector> &qp_caches) const
   {
      const Vector &qp_cache = qp_caches[qp_cache_slot];
      if (ctx.marked_entities.Size() == 0) { return; }

      const bool any_assemblable =
         std::find(group_assemblable.begin(), group_assemblable.end(), true) !=
         group_assemblable.end();
      if (!any_assemblable) { return; }

      if (!(use_sum_factorization && dim >= 1 && dim <= 3))
      {
         MFEM_ABORT("DerivativeAssemble optimized path is implemented "
                    "for tensor-product elements only");
      }

      MFEM_VERIFY(trial_fes != nullptr,
                  "DerivativeAssemble: the differentiated field is not a "
                  "ParFiniteElementSpace, so the columns of the derivative "
                  "have no basis to be assembled against");

      if (banks.size() < ctx.outfds.size()) { banks.resize(ctx.outfds.size()); }

      for (size_t g = 0; g < output_groups->field_ids.size(); g++)
      {
         if (!group_assemblable[g]) { continue; }

         const long long bank_size =
            static_cast<long long>(output_groups->num_test_dof[g]) *
            output_groups->test_vdim[g] * num_trial_dof * trial_vdim * ne;
         MFEM_VERIFY(bank_size <= std::numeric_limits<int>::max(),
                     "DerivativeAssemble: the entity matrices, "
                     << bank_size << " entries, do not fit in a Vector");
         const ParFiniteElementSpace *test_fes = output_groups->fes[g];
         const size_t f = g;
         future::detail::EntityMatrices &m = banks[f];
         if (!m.used)
         {
            // The kernel accumulates into the bank, so the first integrator of
            // an assembly clears it: otherwise assembling twice (the next
            // Newton step, say) would double every entry.
            if (m.data.Size() != bank_size)
            {
               m.data.SetSize(static_cast<int>(bank_size),
                              Device::GetDeviceMemoryType());
               m.data.UseDevice(true);
            }
            m.data = 0.0;
            m.test_fes = test_fes;
            m.trial_fes = trial_fes;
            m.restriction = EntityTraits<entity_t>::restriction;
            m.used = true;
         }
         MFEM_VERIFY(m.data.Size() == bank_size && m.test_fes == test_fes &&
                     m.trial_fes == trial_fes,
                     "DerivativeAssemble: the integrators of one entity type "
                     "disagree on the entity matrices of a row block");

         DerivativeAssembleHO::Run(dim,
                                   tile_size(),
                                   ctx,
                                   qp_cache,
                                   m.data,
                                   inputs,
                                   outputs,
                                   input_dtq_maps,
                                   output_dtq_maps,
                                   out_vdim,
                                   out_op_dim,
                                   out_offsets,
                                   output_groups->output_to_group,
                                   static_cast<int>(g),
                                   output_size_on_qp,
                                   inputs_trial_op_dim,
                                   output_groups->test_vdim[g],
                                   output_groups->num_test_dof[g],
                                   num_trial_dof,
                                   num_trial_dof_1d,
                                   trial_vdim,
                                   total_trial_op_dim,
                                   nq,
                                   ne,
                                   q1d,
                                   dim);
      }
   }

   // Quadrature points per dimension the kernel is sized for
   template<typename backend_t, int T_Q1D>
   static constexpr int max_q1d_v = T_Q1D ? T_Q1D : backend_t::MQ1;

   template<typename backend_t = LocalQFHOBackend<3>, int T_Q1D = 0>
   static void derivative_assemble_callback(
      const IntegratorContext<entity_t> &ctx,
      const Vector &qp_cache,
      Vector &Ae_mem,
      const inputs_t &inputs,
      const outputs_t &outputs,
      const std::array<DofToQuadMap, n_inputs> &input_dtq_maps,
      const std::array<DofToQuadMap, n_outputs> &output_dtq_maps,
      const std::array<int, n_outputs> &out_vdim,
      const std::array<int, n_outputs> &out_op_dim,
      const std::array<int, n_outputs> &out_offsets,
      const std::array<int, n_outputs> &out_group,
      const int group,
      const int output_size_on_qp,
      const Vector &inputs_trial_op_dim,
      const int test_vdim,
      const int num_test_dof,
      const int num_trial_dof,
      const int num_trial_dof_1d,
      const int trial_vdim,
      const int total_trial_op_dim,
      const int nq,
      const int ne,
      const int q1d,
      const int dim)
   {
      static constexpr int DIM = backend_t::DIM;
      static constexpr int MQ1 = max_q1d_v<backend_t, T_Q1D>;
      static constexpr int MNQ = MQ1 * ny<DIM>(MQ1) * nz<DIM>(MQ1);

      MFEM_VERIFY(dim == DIM,
                  "DerivativeAssemble: mesh dim does not match backend");
      MFEM_VERIFY(dim == GetEntityDimension<entity_t>(ctx.mesh),
                  "Dimension mismatch");
      MFEM_VERIFY(q1d <= MQ1, "q1d exceeds backend MQ1 limit");
      MFEM_VERIFY(nq <= MNQ,
                  "DerivativeAssemble: nq exceeds backend quadrature capacity");
      for_constexpr_host<n_outputs>([&](auto o)
      {
         if (out_group[o] != group) { return; }
         MFEM_VERIFY(out_op_dim[o] <= DIM,
                     "DerivativeAssemble: test_op_dim exceeds spatial DIM");
      });
      if (ctx.marked_entities.Size() == 0) { return; }

      const int *d_entities = ctx.marked_entities.Read();

      const auto qpdc = Reshape(qp_cache.Read(),
                                nq,
                                trial_vdim,
                                total_trial_op_dim,
                                output_size_on_qp,
                                ne);
      const auto itod = Reshape(inputs_trial_op_dim.Read(), n_inputs);

      auto Ae = Reshape(Ae_mem.ReadWrite(),
                        num_test_dof,
                        test_vdim,
                        num_trial_dof,
                        trial_vdim,
                        ne);

      dfem::forall(
         [=] MFEM_HOST_DEVICE(const int ek, void *) MFEM_FORCE_INLINE
      {
         const int e = d_entities[ek];

         MFEM_CONTRACT_VAR(out_group);
         MFEM_CONTRACT_VAR(group);
         MFEM_CONTRACT_VAR(Ae);
         MFEM_CONTRACT_VAR(qpdc);
         MFEM_CONTRACT_VAR(itod);
         MFEM_CONTRACT_VAR(inputs);
         MFEM_CONTRACT_VAR(outputs);
         MFEM_CONTRACT_VAR(input_dtq_maps);
         MFEM_CONTRACT_VAR(output_dtq_maps);
         MFEM_CONTRACT_VAR(out_offsets);
         MFEM_CONTRACT_VAR(out_vdim);
         MFEM_CONTRACT_VAR(out_op_dim);
         MFEM_CONTRACT_VAR(q1d);
         MFEM_CONTRACT_VAR(num_trial_dof_1d);

         static constexpr int DIM = backend_t::DIM;
         static constexpr int MQ1 = max_q1d_v<backend_t, T_Q1D>;

         static constexpr int fhat_slab_size =
         detail::fhat_slab_capacity<DIM, MQ1>();

         MFEM_SHARED typename backend_t::Shared s;
         // One slab shared by every output. Declaring it inside the templated
         // per-output kernel allocates one per output instead, and static
         // shared memory is summed across instantiations on device.
         MFEM_SHARED real_t fhat_storage[fhat_slab_size];

         // Each output contributes its own rows of the cache, contracted
         // against its own test basis operation; map_quadrature_data_to_fields
         // accumulates, so the element matrix is the sum over the outputs that
         // belong to this row block. Outputs on other test fields are skipped
         // here and picked up by their own launch, which has its own Ae.
         //
         // A launch only ever happens for an assemblable row block, and such a
         // block contains no Identity output, so the is_identity_fop_v test
         // below never rejects anything at run time. It is there to keep
         // assemble_element_mat_sumfact from being instantiated for a fop it
         // cannot handle.
         for_constexpr<n_outputs>([&](auto o)
         {
            using output_fop_t = std::decay_t<decltype(get<o>(outputs))>;

            if constexpr (!is_identity_fop_v<output_fop_t>)
            {
               // Uniform across the thread block, so returning early here
               // cannot desynchronise the barriers below.
               if (out_group[o] != group) { return; }

               // The outputs share fhat_storage, so one has to be done with it
               // before the next zeroes it.
               MFEM_SYNC_THREAD;
               detail::assemble_element_mat_sumfact<backend_t::DIM,
                      max_q1d_v<backend_t, T_Q1D>, backend_t>(Ae,
                                                              qpdc,
                                                              e,
                                                              itod,
                                                              inputs,
                                                              get<o>(outputs),
                                                              input_dtq_maps,
                                                              output_dtq_maps[o],
                                                              out_offsets[o],
                                                              out_vdim[o],
                                                              out_op_dim[o],
                                                              q1d,
                                                              num_trial_dof_1d,
                                                              fhat_storage,
                                                              s);
            }
         });
      },
      ctx.marked_entities.Size(),
      backend_t::thread_blocks(
         kernel_tile_size(q1d, input_dtq_maps, output_dtq_maps)),
      0,
      nullptr);
   }

   using AssembleKernelType =
      decltype(&DerivativeAssemble::derivative_assemble_callback<>);
   MFEM_REGISTER_KERNELS_HEADER_ONLY(DerivativeAssembleHO,
                                     AssembleKernelType,
                                     (int, int));
};

template<int derivative_id,
         typename qfunc_t,
         typename inputs_t,
         typename outputs_t,
         typename entity_t>
template<int DIM, int Q1D>
inline
typename DerivativeAssemble<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>::
AssembleKernelType
DerivativeAssemble<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>::
DerivativeAssembleHO::Kernel()
{
   static_assert(DIM >= 1 && DIM <= 3);
   using assemble_t =
      DerivativeAssemble<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>;
   return assemble_t::template derivative_assemble_callback<
             LocalQFHOBackend<DIM, Q1D>>;
}

template<int derivative_id,
         typename qfunc_t,
         typename inputs_t,
         typename outputs_t,
         typename entity_t>
inline
typename DerivativeAssemble<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>::
AssembleKernelType
DerivativeAssemble<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>::
DerivativeAssembleHO::Fallback(int dim, int q1d)
{
   using assemble_t =
      DerivativeAssemble<derivative_id, qfunc_t, inputs_t, outputs_t, entity_t>;
   using DerivativeAssembleHO = typename assemble_t::DerivativeAssembleHO;
   // We don't route thru DispatchHOKernelByDim() as for other callbacks
   // since this kernel caps 3D at MQ1 = 8 but leaves 2D on the default.
   constexpr int QFDIM = deduce_qf_dim<qfunc_t, inputs_t, outputs_t>();
   if constexpr (QFDIM == 1)
   {
      MFEM_VERIFY(dim == 1, "mesh dimension " << dim << " does not match the "
                  "1D q-function signature this integrator was built from");
      return DispatchHOKernelByQ1D<DerivativeAssembleHO, 1>(q1d);
   }
   else if constexpr (QFDIM == 2)
   {
      MFEM_VERIFY(dim == 2, "mesh dimension " << dim << " does not match the "
                  "2D q-function signature this integrator was built from");
      return DispatchHOKernelByQ1D<DerivativeAssembleHO, 2>(q1d);
   }
   else if constexpr (QFDIM == 3)
   {
      MFEM_VERIFY(dim == 3, "mesh dimension " << dim << " does not match the "
                  "3D q-function signature this integrator was built from");
      return DispatchHOKernelByQ1D<DerivativeAssembleHO, 3, 8>(q1d);
   }
   else
   {
      if (dim == 1)
      {
         return DispatchHOKernelByQ1D<DerivativeAssembleHO, 1>(q1d);
      }
      if (dim == 2)
      {
         return DispatchHOKernelByQ1D<DerivativeAssembleHO, 2>(q1d);
      }
      if (dim == 3)
      {
         return DispatchHOKernelByQ1D<DerivativeAssembleHO, 3, 8>(q1d);
      }
      MFEM_ABORT("Unsupported dimension " << dim);
      return nullptr;
   }
}

} // namespace mfem::future::LocalQFImpl
