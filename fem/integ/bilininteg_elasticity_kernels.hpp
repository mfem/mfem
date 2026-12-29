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

/**
 * @file
 * @brief Header for small strain, isotropic, linear elasticity kernels.
 *
 *        Strong form:    -div(sigma(u))
 *
 *        The constitutive model is given in terms of Lame parameters,
 *        sigma(u) = lambda*div(u)I + 2*mu*sym(grad(u)).
 *        The weak form implemented is (suppressing integral)
 *
 *        Weak form :     lambda*div(u)*div(v) + 2*mu*sym(grad(u))*sym(grad(v))
 *
 *        DATA LAYOUT ASSUMPTIONS :
 *        Finite element space - any Ordering (the kernels act on E-vectors)
 *        Finite element basis - GetEVectorOrdering(fespace)
 *        Quadrature functions - QVectorLayout::byNODES
 *        All elements in "fespace" are the same.
 */

#ifndef MFEM_BILININTEG_ELASTICITY_KERNELS_HPP
#define MFEM_BILININTEG_ELASTICITY_KERNELS_HPP

#include "../../config/config.hpp"
#include "../../general/array.hpp"
#include "../../general/forall.hpp"
#include "../../linalg/dtensor.hpp"
#include "../../linalg/vector.hpp"
#include "../../linalg/tensor.hpp"
#include "../bilininteg.hpp"
#include "../quadinterpolator.hpp"
#include "../coefficient.hpp"
#include "../qfunction.hpp"
#include <limits>

namespace mfem
{
namespace internal
{

/// Thread block size cap for the generic kernels: element-local extents
/// (nDofs, numPoints) are unbounded, the MFEM_FOREACH_THREAD loops stride.
#ifdef MFEM_USE_HIP
constexpr int ELASTICITY_BLOCKS = MFEM_HIP_BLOCKS;
#else
constexpr int ELASTICITY_BLOCKS = MFEM_CUDA_BLOCKS;
#endif

/// Fill the inverse Jacobians in the compact PA data.
/// Layout: [invJ(0,0), ..., invJ(d-1,d-1), lambda*detJ*w,
///          mu*detJ*w], with quadrature point as the fastest index.
void ElasticitySetupPAGeometry(int dim, const GeometricFactors &geom,
                               Vector &pa_data);

/// Overwrite only the two weighted material entries in the compact PA data.
void ElasticityUpdatePAMaterial(int dim, int nq, const Vector &JxW,
                                const CoefficientVector &lambda,
                                const CoefficientVector &mu, real_t lambda_scale,
                                real_t mu_scale, Vector &pa_data);

/// Generic reference-gradient fallback, valid for all supported H1 elements.
void ElasticityAddMultPA(const int dim, const int nDofs,
                         const FiniteElementSpace &fespace,
                         const DofToQuad &maps, const Vector &pa_data,
                         const Vector &x, QuadratureFunction &QVec, Vector &y);

void ElasticityAssembleDiagonalPA(const int dim, const int nDofs,
                                  const DofToQuad &maps,
                                  const IntegrationRule &ir,
                                  const Vector &pa_data, Vector &diag);

constexpr int ELASTICITY_EA_SCRATCH_ENTRIES = 32*1024*1024/sizeof(real_t);

void ElasticityAssembleEA(const int dim, const int i_block,
                          const int j_block, const int nDofs,
                          const IntegrationRule &ir,
                          const DofToQuad &maps,
                          const Vector &pa_data, Vector &emat,
                          const bool add,
                          int scratchEntries = ELASTICITY_EA_SCRATCH_ENTRIES);

void ElasticityAssembleEAVector(const int dim, const int nDofs,
                                const IntegrationRule &ir, const DofToQuad &maps,
                                const Vector &pa_data, Vector &emat, const bool add,
                                int scratchEntries = ELASTICITY_EA_SCRATCH_ENTRIES);


template<int dim>
void ElasticitySetupPAGeometry_(const GeometricFactors &geom, Vector &pa_data)
{
   using future::inv;
   using future::make_tensor;

   static constexpr int d = dim;
   static constexpr int entries = d*d + 2;
   const int numPoints = geom.IntRule->GetNPoints();
   const int numEls = geom.mesh->GetNE();

   pa_data.SetSize(entries*(numPoints*numEls));
   pa_data.UseDevice(true);
   const auto J = Reshape(geom.J.Read(), numPoints, d, d, numEls);
   auto D = Reshape(pa_data.Write(), numPoints, entries, numEls);

   mfem::forall_2D(numEls, std::min(numPoints, ELASTICITY_BLOCKS), 1,
                   [=] MFEM_HOST_DEVICE (int e)
   {
      MFEM_FOREACH_THREAD(p, x, numPoints)
      {
         const auto invJ = inv(make_tensor<d, d>(
         [&](int i, int j) { return J(p, i, j, e); }));

         for (int i = 0; i < d; ++i)
         {
            for (int j = 0; j < d; ++j)
            {
               D(p, i*d + j, e) = invJ(i, j);
            }
         }
      }
   });
}


template<int dim, int i_block = -1, int j_block = -1>
void ElasticityAddMultPA_(const int nDofs,
                          const FiniteElementSpace &fespace,
                          const DofToQuad &maps,
                          const Vector &pa_data,
                          const Vector &x,
                          QuadratureFunction &QVec,
                          Vector &y)
{
   using future::make_tensor;
   using future::tensor;

   static_assert((i_block < 0) == (j_block < 0),
                 "i_block and j_block must both be set or both omitted.");
   static constexpr int d = dim;
   static constexpr int qSize = i_block < 0 ? d : 1;
   static constexpr bool component = i_block >= 0;
   static constexpr int entries = d*d + 2;

   const int numEls = fespace.GetNE();
   if (numEls == 0) { return; }

   const auto &ir = QVec.GetIntRule(0);
   const QuadratureInterpolator *EToQ =
      fespace.GetQuadratureInterpolator(ir);
   EToQ->SetOutputLayout(QVectorLayout::byNODES);
   EToQ->DisableTensorProducts(maps.mode != DofToQuad::LEXICOGRAPHIC_FULL);

   // Reference derivatives avoid the geometric inverse performed by
   // PhysDerivatives. The compact PA data supplies inv(J) below.
   EToQ->Derivatives(x, QVec);

   const int numPoints = ir.GetNPoints();
   const int ntx = std::min(std::max(nDofs, numPoints), 128);
   const int nqad = numPoints * qSize * d * numEls;
   auto *q_mem = QVec.ReadWrite();
   const auto Q = Reshape(q_mem, numPoints, qSize, d, numEls);
   auto Flux = Reshape(q_mem + nqad, numPoints, qSize, d, numEls);
   const auto D = Reshape(pa_data.Read(), numPoints, entries, numEls);
   const auto G = Reshape(maps.G.Read(), numPoints, d, nDofs);
   auto Y = Reshape(y.ReadWrite(), nDofs, qSize, numEls);

   // Constitutive evaluation and G^T reduction in one launch. Tensor-product
   // elements normally bypass this path through ApplyPAKernels.
   mfem::forall_2D(numEls, ntx, qSize,
                   [=] MFEM_HOST_DEVICE (int e)
   {
      MFEM_FOREACH_THREAD(p, x, numPoints)
      {
         MFEM_FOREACH_THREAD(a, y, qSize)
         {
            const auto invJ = make_tensor<d, d>([&](int i, int j)
            {
               return D(p, i*d + j, e);
            });
            const real_t alpha = D(p, d*d, e);
            const real_t beta = D(p, d*d + 1, e);
            // NVCC extended lambdas cannot first-capture a variable inside
            // if constexpr; touch Q and Flux here so both branches can use them.
            MFEM_CONTRACT_VAR(Q);
            MFEM_CONTRACT_VAR(Flux);

            if constexpr (component)
            {
               tensor<real_t, d> dudi;
               tensor<real_t, d> grad;
               for (int m = 0; m < d; ++m)
               {
                  dudi(m) = Q(p, 0, m, e);
               }
               for (int b = 0; b < d; ++b)
               {
                  grad(b) = 0.0;
                  for (int m = 0; m < d; ++m)
                  {
                     grad(b) += dudi(m)*invJ(m, b);
                  }
               }

               for (int m = 0; m < d; ++m)
               {
                  real_t flux = alpha*invJ(m, i_block)*grad(j_block)
                                + beta*invJ(m, j_block)*grad(i_block);
                  if constexpr (i_block == j_block)
                  {
                     for (int b = 0; b < d; ++b)
                     {
                        flux += beta*invJ(m, b)*grad(b);
                     }
                  }
                  Flux(p, 0, m, e) = flux;
               }
            }
            else
            {
               tensor<real_t, d> grad_row;
               tensor<real_t, d> grad_col;
               for (int b = 0; b < d; ++b)
               {
                  real_t row = 0.0;
                  real_t col = 0.0;
                  for (int m = 0; m < d; ++m)
                  {
                     row += Q(p, a, m, e)*invJ(m, b);
                     col += Q(p, b, m, e)*invJ(m, a);
                  }
                  grad_row(b) = row;
                  grad_col(b) = col;
               }

               real_t div_u = 0.0;
               for (int c = 0; c < d; ++c)
               {
                  for (int m = 0; m < d; ++m)
                  {
                     div_u += Q(p, c, m, e)*invJ(m, c);
                  }
               }

               for (int m = 0; m < d; ++m)
               {
                  real_t flux = 0.0;
                  for (int b = 0; b < d; ++b)
                  {
                     real_t sw = beta*(grad_row(b) + grad_col(b));
                     if (a == b)
                     {
                        sw += alpha*div_u;
                     }
                     flux += invJ(m, b)*sw;
                  }
                  Flux(p, a, m, e) = flux;
               }
            }
         }
      }

      MFEM_SYNC_THREAD;

      MFEM_FOREACH_THREAD(i, x, nDofs)
      {
         MFEM_FOREACH_THREAD(a, y, qSize)
         {
            real_t value = 0.0;
            for (int m = 0; m < d; ++m)
            {
               for (int p = 0; p < numPoints; ++p)
               {
                  value += Flux(p, a, m, e)*G(p, m, i);
               }
            }
            Y(i, a, e) += value;
         }
      }
   });
}


template<int dim>
void ElasticityAssembleDiagonalPA_(const int nDofs,
                                   const DofToQuad &maps,
                                   const IntegrationRule &ir,
                                   const Vector &pa_data,
                                   Vector &diag)
{
   using future::make_tensor;
   using future::tensor;

   static constexpr int d = dim;
   static constexpr int entries = d*d + 2;
   const int numPoints = ir.GetNPoints();
   const int numEls = pa_data.Size()/(entries*numPoints);
   const auto D = Reshape(pa_data.Read(), numPoints, entries, numEls);
   const auto G = Reshape(maps.G.Read(), numPoints, d, nDofs);
   auto diagDev = Reshape(diag.ReadWrite(), nDofs, d, numEls);

   mfem::forall_2D(numEls, std::min(nDofs, ELASTICITY_BLOCKS), 1,
                   [=] MFEM_HOST_DEVICE (int e)
   {
      MFEM_FOREACH_THREAD(i, x, nDofs)
      {
         for (int p = 0; p < numPoints; ++p)
         {
            const auto invJ = make_tensor<d, d>([&](int r, int c)
            {
               return D(p, r*d + c, e);
            });
            tensor<real_t, d> grad;
            for (int b = 0; b < d; ++b)
            {
               grad(b) = 0.0;
               for (int m = 0; m < d; ++m)
               {
                  grad(b) += G(p, m, i)*invJ(m, b);
               }
            }

            real_t norm2 = 0.0;
            for (int b = 0; b < d; ++b)
            {
               norm2 += grad(b)*grad(b);
            }
            const real_t alpha = D(p, d*d, e);
            const real_t beta = D(p, d*d + 1, e);
            for (int a = 0; a < d; ++a)
            {
               diagDev(i, a, e) += beta*norm2 + (alpha + beta)*grad(a)*grad(a);
            }
         }
      }
   });
}


template<int d>
void ElasticityAssembleEAComponentBatch(const int i_block, const int j_block,
                                        const ConstDeviceCube &D,
                                        const DeviceTensor<4> &PG,
                                        const DeviceCube &E, const bool add)
{
   const int nDofs = PG.GetShape()[0];
   const int numPoints = D.GetShape()[0];
   const int numEls = D.GetShape()[2];
   const int nt = std::min(nDofs, 16);
   mfem::forall_2D(numEls, nt, nt,
                   [=] MFEM_HOST_DEVICE (int e)
   {
      MFEM_FOREACH_THREAD(trial, y, nDofs)
      {
         MFEM_FOREACH_THREAD(test, x, nDofs)
         {
            real_t sum = 0.0;
            for (int p = 0; p < numPoints; ++p)
            {
               real_t dot = 0.0;
               for (int b = 0; b < d; ++b)
               {
                  dot += PG(trial, b, p, e)*PG(test, b, p, e);
               }
               const real_t alpha = D(p, d*d, e);
               const real_t beta = D(p, d*d + 1, e);
               sum += alpha*PG(trial, j_block, p, e)*PG(test, i_block, p, e)
                      + beta*PG(trial, i_block, p, e)*PG(test, j_block, p, e);
               if (i_block == j_block)
               {
                  sum += beta*dot;
               }
            }

            // MFEM E-matrices use (trial dof, test dof, element).
            if (add)
            {
               E(trial, test, e) += sum;
            }
            else
            {
               E(trial, test, e) = sum;
            }
         }
      }
   });
}


template<int d>
void ElasticityAssembleEAVectorBatch(const ConstDeviceCube &D,
                                     const DeviceTensor<4> &PG,
                                     const DeviceCube &ematDev, const bool add)
{
   const int nDofs = PG.GetShape()[0];
   const int numPoints = D.GetShape()[0];
   const int numEls = D.GetShape()[2];
   // Assemble the element matrices. With u = phi_J e_b and v = phi_I e_a,
   //    the entry of the element matrix in row (I,a) and column (J,b) is
   //    lambda*(dphi_I/dx_a)*(dphi_J/dx_b)
   //    + mu*(delta_ab*grad(phi_I).grad(phi_J) + (dphi_I/dx_b)*(dphi_J/dx_a)).
   //    It is stored at emat(J + b*nDofs, I + a*nDofs, e), following the
   //    convention of the EA operator (see EABilinearFormExtension). The
   //    matrix is symmetric, so only the blocks with I <= J are computed, and
   //    the blocks with I > J are obtained by transposition.
   // Limit the thread block size; the thread loops below are strided.
   const int nThreads = nDofs < 16 ? nDofs : 16;
   mfem::forall_2D(numEls, nThreads, nThreads, [=] MFEM_HOST_DEVICE (int e)
   {
      MFEM_FOREACH_THREAD(JDof, y, nDofs)
      {
         MFEM_FOREACH_THREAD(IDof, x, nDofs)
         {
            if (IDof > JDof) { continue; }
            real_t A[d][d];
            for (int a = 0; a < d; a++)
            {
               for (int b = 0; b < d; b++) { A[a][b] = 0.0; }
            }
            for (int p = 0; p < numPoints; p++)
            {
               real_t gI[d], gJ[d];
               real_t gIgJ = 0.0;
               for (int c = 0; c < d; c++)
               {
                  gI[c] = PG(IDof, c, p, e);
                  gJ[c] = PG(JDof, c, p, e);
                  gIgJ += gI[c]*gJ[c];
               }
               const real_t wl = D(p, d*d, e);
               const real_t wm = D(p, d*d + 1, e);
               for (int a = 0; a < d; a++)
               {
                  for (int b = 0; b < d; b++)
                  {
                     A[a][b] += wl*gI[a]*gJ[b]
                                + wm*(gI[b]*gJ[a] + ((a == b) ? gIgJ : 0.0));
                  }
               }
            }
            for (int a = 0; a < d; a++)
            {
               for (int b = 0; b < d; b++)
               {
                  const int iI = IDof + a*nDofs, iJ = JDof + b*nDofs;
                  if (add) { ematDev(iJ, iI, e) += A[a][b]; }
                  else { ematDev(iJ, iI, e) = A[a][b]; }
                  // The (J,I) block is the transpose of the (I,J) block
                  if (IDof == JDof) { continue; }
                  if (add) { ematDev(iI, iJ, e) += A[a][b]; }
                  else { ematDev(iI, iJ, e) = A[a][b]; }
               }
            }
         }
      }
   });
}

inline int ElasticityEABatchSize(int numEls, long long gradEntries,
                                 int scratchEntries)
{
   MFEM_VERIFY(gradEntries > 0 &&
               gradEntries <= std::numeric_limits<int>::max(),
               "Physical gradients for one element must fit in a Vector.");
   return std::min(numEls, std::max(1, int(scratchEntries/gradEntries)));
}

template<int d, bool full>
void ElasticityAssembleEABatches(
   const int nDofs, const IntegrationRule &ir, const DofToQuad &maps,
   const Vector &pa_data, Vector &emat, const bool add,
   const int i_block, const int j_block, const int scratchEntries)
{
   constexpr int entries = d*d + 2;
   const int numPoints = ir.GetNPoints();
   const int numEls = pa_data.Size()/entries/numPoints;
   if (numEls == 0) { return; }
   const long long gradEntries = 1LL*nDofs*d*numPoints;
   const int capacity = ElasticityEABatchSize(numEls, gradEntries,
                                              scratchEntries);
   const int matrixDofs = full ? d*nDofs : nDofs;
   const long long matrixEntries = 1LL*matrixDofs*matrixDofs;
   MFEM_VERIFY(matrixEntries <= std::numeric_limits<int>::max() &&
               matrixEntries*numEls == emat.Size(),
               "Invalid element matrix size.");

   const auto G = Reshape(maps.G.Read(), numPoints, d, nDofs);
   const real_t *data = pa_data.Read();
   real_t *matrices = add ? emat.ReadWrite() : emat.Write();
   Vector pgrad(int(capacity*gradEntries), Device::GetDeviceMemoryType());
   real_t *grad = pgrad.Write();
   for (int first = 0; first < numEls; )
   {
      const int count = std::min(capacity, numEls - first);
      const auto D = Reshape(data + first*entries*numPoints,
                             numPoints, entries, count);
      const auto E = Reshape(matrices + first*matrixEntries,
                             matrixDofs, matrixDofs, count);
      const auto PG = Reshape(grad, nDofs, d, numPoints, count);
      mfem::forall(nDofs*numPoints*count, [=] MFEM_HOST_DEVICE (int idx)
      {
         const int i = idx % nDofs;
         const int p = (idx / nDofs) % numPoints;
         const int e = idx / nDofs / numPoints;
         for (int c = 0; c < d; c++)
         {
            real_t g = 0.0;
            for (int m = 0; m < d; m++) { g += G(p, m, i)*D(p, m*d + c, e); }
            PG(i, c, p, e) = g;
         }
      });
      if constexpr (full)
      {
         ElasticityAssembleEAVectorBatch<d>(D, PG, E, add);
      }
      else
      {
         ElasticityAssembleEAComponentBatch<d>(i_block, j_block, D, PG, E, add);
      }
      first += count;
   }
}


// ---------------------------------------------------------------------------
// Fused tensor-product kernels
// ---------------------------------------------------------------------------

template<int D1D, int Q1D>
void ElasticityAddMultPATensor2D_(const int numEls,
                                  const DofToQuad &maps,
                                  const Vector &pa_data,
                                  const Vector &x,
                                  Vector &y)
{
   using future::tensor;
   static constexpr int d = 2;
   static constexpr int entries = 6;

   const auto b = Reshape(maps.B.Read(), Q1D, D1D);
   const auto g = Reshape(maps.G.Read(), Q1D, D1D);

   const auto D = Reshape(pa_data.Read(), Q1D, Q1D, entries, numEls);
   const auto X = Reshape(x.Read(), D1D, D1D, d, numEls);
   auto Y = Reshape(y.ReadWrite(), D1D, D1D, d, numEls);

   mfem::forall_2D(numEls, Q1D, Q1D,
                   [=] MFEM_HOST_DEVICE (int e)
   {
      MFEM_SHARED tensor<real_t, Q1D, D1D> B;
      MFEM_SHARED tensor<real_t, Q1D, D1D> G;
      MFEM_SHARED tensor<real_t, 2, Q1D, D1D> S;
      MFEM_SHARED tensor<real_t, Q1D, Q1D, d, d> Q;

      MFEM_FOREACH_THREAD_DIRECT(i, y, D1D)
      {
         MFEM_FOREACH_THREAD_DIRECT(q, x, Q1D)
         {
            B(q, i) = b(q, i);
            G(q, i) = g(q, i);
         }
      }
      MFEM_SYNC_THREAD;

      // Reference gradients: sum factorization in x, then y.
      for (int c = 0; c < d; ++c)
      {
         MFEM_FOREACH_THREAD_DIRECT(dy, y, D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qx, x, Q1D)
            {
               real_t value = 0.0;
               real_t deriv = 0.0;
               for (int dx = 0; dx < D1D; ++dx)
               {
                  const real_t u = X(dx, dy, c, e);
                  value += B(qx, dx)*u;
                  deriv += G(qx, dx)*u;
               }
               S(0, qx, dy) = value;
               S(1, qx, dy) = deriv;
            }
         }
         MFEM_SYNC_THREAD;

         MFEM_FOREACH_THREAD_DIRECT(qy, y, Q1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qx, x, Q1D)
            {
               real_t du0 = 0.0;
               real_t du1 = 0.0;
               for (int dy = 0; dy < D1D; ++dy)
               {
                  du0 += S(1, qx, dy)*B(qy, dy);
                  du1 += S(0, qx, dy)*G(qy, dy);
               }
               Q(qx, qy, c, 0) = du0;
               Q(qx, qy, c, 1) = du1;
            }
         }
         MFEM_SYNC_THREAD;
      }

      // Constitutive operation and Piola pullback, in place.
      MFEM_FOREACH_THREAD_DIRECT(qy, y, Q1D)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, Q1D)
         {
            tensor<real_t, d, d> invJ;
            tensor<real_t, d, d> dudi;
            tensor<real_t, d, d> grad;
            tensor<real_t, d, d> sigma_w;
            for (int i = 0; i < d; ++i)
            {
               for (int j = 0; j < d; ++j)
               {
                  invJ(i, j) = D(qx, qy, i*d + j, e);
                  dudi(i, j) = Q(qx, qy, i, j);
               }
            }
            for (int a = 0; a < d; ++a)
            {
               for (int b = 0; b < d; ++b)
               {
                  grad(a, b) = 0.0;
                  for (int m = 0; m < d; ++m)
                  {
                     grad(a, b) += dudi(a, m)*invJ(m, b);
                  }
               }
            }
            const real_t alpha = D(qx, qy, d*d, e);
            const real_t beta = D(qx, qy, d*d + 1, e);
            const real_t div_u = grad(0, 0) + grad(1, 1);
            for (int a = 0; a < d; ++a)
            {
               for (int b = 0; b < d; ++b)
               {
                  sigma_w(a, b) = beta*(grad(a, b) + grad(b, a));
                  if (a == b) { sigma_w(a, b) += alpha*div_u; }
               }
            }
            for (int m = 0; m < d; ++m)
            {
               for (int a = 0; a < d; ++a)
               {
                  real_t flux = 0.0;
                  for (int b = 0; b < d; ++b)
                  {
                     flux += invJ(m, b)*sigma_w(a, b);
                  }
                  Q(qx, qy, m, a) = flux;
               }
            }
         }
      }
      MFEM_SYNC_THREAD;

      // Transposed gradient: x contraction, then y contraction.
      for (int c = 0; c < d; ++c)
      {
         MFEM_FOREACH_THREAD_DIRECT(qy, y, Q1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(dx, x, D1D)
            {
               real_t r0 = 0.0;
               real_t r1 = 0.0;
               for (int qx = 0; qx < Q1D; ++qx)
               {
                  r0 += G(qx, dx)*Q(qx, qy, 0, c);
                  r1 += B(qx, dx)*Q(qx, qy, 1, c);
               }
               S(0, qy, dx) = r0;
               S(1, qy, dx) = r1;
            }
         }
         MFEM_SYNC_THREAD;

         MFEM_FOREACH_THREAD_DIRECT(dy, y, D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(dx, x, D1D)
            {
               real_t value = 0.0;
               for (int qy = 0; qy < Q1D; ++qy)
               {
                  value += B(qy, dy)*S(0, qy, dx)
                           + G(qy, dy)*S(1, qy, dx);
               }
               Y(dx, dy, c, e) += value;
            }
         }
         MFEM_SYNC_THREAD;
      }
   });
}


template<int D1D, int Q1D>
void ElasticityAddMultPATensor3D_(const int numEls,
                                  const DofToQuad &maps,
                                  const Vector &pa_data,
                                  const Vector &x,
                                  Vector &y)
{
   using future::tensor;
   static constexpr int d = 3;
   static constexpr int entries = 11;

   const auto b = Reshape(maps.B.Read(), Q1D, D1D);
   const auto g = Reshape(maps.G.Read(), Q1D, D1D);

   const auto D = Reshape(pa_data.Read(), Q1D, Q1D, Q1D, entries, numEls);
   const auto X = Reshape(x.Read(), D1D, D1D, D1D, d, numEls);
   auto Y = Reshape(y.ReadWrite(), D1D, D1D, D1D, d, numEls);

   mfem::forall_3D(numEls, Q1D, Q1D, Q1D,
                   [=] MFEM_HOST_DEVICE (int e)
   {
      // Shared data consist of the one-dimensional basis maps, three Q1D^3
      // work arrays, the 3x3 q-point gradient/flux tensor, and a
      // 3*D1D^2*Q1D transpose scratch tensor. Dispatch is limited to Q1D <= 7
      // to keep double-precision shared memory below common device limits
      // (about 42 KiB at D1D=Q1D=7, including B and G).
      MFEM_SHARED tensor<real_t, Q1D, D1D> B;
      MFEM_SHARED tensor<real_t, Q1D, D1D> G;
      MFEM_SHARED tensor<real_t, 3, Q1D, Q1D, Q1D> S;
      MFEM_SHARED tensor<real_t, Q1D, Q1D, Q1D, d, d> Q;
      MFEM_SHARED tensor<real_t, 3, D1D, D1D, Q1D> T;

      if (MFEM_THREAD_ID(z) == 0)
      {
         MFEM_FOREACH_THREAD_DIRECT(i, y, D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(q, x, Q1D)
            {
               B(q, i) = b(q, i);
               G(q, i) = g(q, i);
            }
         }
      }
      MFEM_SYNC_THREAD;

      for (int c = 0; c < d; ++c)
      {
         // x contraction: B and G.
         MFEM_FOREACH_THREAD_DIRECT(dz, z, D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(dy, y, D1D)
            {
               MFEM_FOREACH_THREAD_DIRECT(qx, x, Q1D)
               {
                  real_t value = 0.0;
                  real_t deriv = 0.0;
                  for (int dx = 0; dx < D1D; ++dx)
                  {
                     const real_t u = X(dx, dy, dz, c, e);
                     value += B(qx, dx)*u;
                     deriv += G(qx, dx)*u;
                  }
                  S(0, qx, dy, dz) = value;
                  S(1, qx, dy, dz) = deriv;
               }
            }
         }
         MFEM_SYNC_THREAD;

         // y contraction. Q temporarily stores data indexed by dz.
         MFEM_FOREACH_THREAD_DIRECT(dz, z, D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qy, y, Q1D)
            {
               MFEM_FOREACH_THREAD_DIRECT(qx, x, Q1D)
               {
                  real_t du0 = 0.0;
                  real_t du1 = 0.0;
                  real_t value = 0.0;
                  for (int dy = 0; dy < D1D; ++dy)
                  {
                     du0 += S(1, qx, dy, dz)*B(qy, dy);
                     du1 += S(0, qx, dy, dz)*G(qy, dy);
                     value += S(0, qx, dy, dz)*B(qy, dy);
                  }
                  Q(qx, qy, dz, c, 0) = du0;
                  Q(qx, qy, dz, c, 1) = du1;
                  Q(qx, qy, dz, c, 2) = value;
               }
            }
         }
         MFEM_SYNC_THREAD;

         // z contraction into S.
         MFEM_FOREACH_THREAD_DIRECT(qz, z, Q1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qy, y, Q1D)
            {
               MFEM_FOREACH_THREAD_DIRECT(qx, x, Q1D)
               {
                  real_t du0 = 0.0;
                  real_t du1 = 0.0;
                  real_t du2 = 0.0;
                  for (int dz = 0; dz < D1D; ++dz)
                  {
                     du0 += Q(qx, qy, dz, c, 0)*B(qz, dz);
                     du1 += Q(qx, qy, dz, c, 1)*B(qz, dz);
                     du2 += Q(qx, qy, dz, c, 2)*G(qz, dz);
                  }
                  S(0, qx, qy, qz) = du0;
                  S(1, qx, qy, qz) = du1;
                  S(2, qx, qy, qz) = du2;
               }
            }
         }
         MFEM_SYNC_THREAD;

         MFEM_FOREACH_THREAD_DIRECT(qz, z, Q1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qy, y, Q1D)
            {
               MFEM_FOREACH_THREAD_DIRECT(qx, x, Q1D)
               {
                  for (int m = 0; m < d; ++m)
                  {
                     Q(qx, qy, qz, c, m) = S(m, qx, qy, qz);
                  }
               }
            }
         }
         MFEM_SYNC_THREAD;
      }

      // Constitutive operation and reference-space flux.
      MFEM_FOREACH_THREAD_DIRECT(qz, z, Q1D)
      {
         MFEM_FOREACH_THREAD_DIRECT(qy, y, Q1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qx, x, Q1D)
            {
               tensor<real_t, d, d> invJ;
               tensor<real_t, d, d> dudi;
               tensor<real_t, d, d> grad;
               tensor<real_t, d, d> sigma_w;
               for (int i = 0; i < d; ++i)
               {
                  for (int j = 0; j < d; ++j)
                  {
                     invJ(i, j) = D(qx, qy, qz, i*d + j, e);
                     dudi(i, j) = Q(qx, qy, qz, i, j);
                  }
               }
               for (int a = 0; a < d; ++a)
               {
                  for (int b = 0; b < d; ++b)
                  {
                     grad(a, b) = 0.0;
                     for (int m = 0; m < d; ++m)
                     {
                        grad(a, b) += dudi(a, m)*invJ(m, b);
                     }
                  }
               }
               const real_t alpha = D(qx, qy, qz, d*d, e);
               const real_t beta = D(qx, qy, qz, d*d + 1, e);
               const real_t div_u = grad(0, 0) + grad(1, 1) + grad(2, 2);
               for (int a = 0; a < d; ++a)
               {
                  for (int b = 0; b < d; ++b)
                  {
                     sigma_w(a, b) = beta*(grad(a, b) + grad(b, a));
                     if (a == b) { sigma_w(a, b) += alpha*div_u; }
                  }
               }
               for (int m = 0; m < d; ++m)
               {
                  for (int a = 0; a < d; ++a)
                  {
                     real_t flux = 0.0;
                     for (int b = 0; b < d; ++b)
                     {
                        flux += invJ(m, b)*sigma_w(a, b);
                     }
                     Q(qx, qy, qz, m, a) = flux;
                  }
               }
            }
         }
      }
      MFEM_SYNC_THREAD;

      for (int c = 0; c < d; ++c)
      {
         // x transpose.
         MFEM_FOREACH_THREAD_DIRECT(qz, z, Q1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qy, y, Q1D)
            {
               MFEM_FOREACH_THREAD_DIRECT(dx, x, D1D)
               {
                  real_t r0 = 0.0;
                  real_t r1 = 0.0;
                  real_t r2 = 0.0;
                  for (int qx = 0; qx < Q1D; ++qx)
                  {
                     r0 += G(qx, dx)*Q(qx, qy, qz, 0, c);
                     r1 += B(qx, dx)*Q(qx, qy, qz, 1, c);
                     r2 += B(qx, dx)*Q(qx, qy, qz, 2, c);
                  }
                  S(0, dx, qy, qz) = r0;
                  S(1, dx, qy, qz) = r1;
                  S(2, dx, qy, qz) = r2;
               }
            }
         }
         MFEM_SYNC_THREAD;

         // y transpose. Use dedicated scratch so that processing one output
         // component cannot overwrite flux data needed by later components.
         MFEM_FOREACH_THREAD_DIRECT(qz, z, Q1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(dy, y, D1D)
            {
               MFEM_FOREACH_THREAD_DIRECT(dx, x, D1D)
               {
                  real_t r0 = 0.0;
                  real_t r1 = 0.0;
                  real_t r2 = 0.0;
                  for (int qy = 0; qy < Q1D; ++qy)
                  {
                     r0 += B(qy, dy)*S(0, dx, qy, qz);
                     r1 += G(qy, dy)*S(1, dx, qy, qz);
                     r2 += B(qy, dy)*S(2, dx, qy, qz);
                  }
                  T(0, dx, dy, qz) = r0;
                  T(1, dx, dy, qz) = r1;
                  T(2, dx, dy, qz) = r2;
               }
            }
         }
         MFEM_SYNC_THREAD;

         // z transpose and accumulation.
         MFEM_FOREACH_THREAD_DIRECT(dz, z, D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(dy, y, D1D)
            {
               MFEM_FOREACH_THREAD_DIRECT(dx, x, D1D)
               {
                  real_t value = 0.0;
                  for (int qz = 0; qz < Q1D; ++qz)
                  {
                     value += B(qz, dz)*T(0, dx, dy, qz)
                              + B(qz, dz)*T(1, dx, dy, qz)
                              + G(qz, dz)*T(2, dx, dy, qz);
                  }
                  Y(dx, dy, dz, c, e) += value;
               }
            }
         }
         MFEM_SYNC_THREAD;
      }
   });
}

} // namespace internal

/// \cond DO_NOT_DOCUMENT
template<int DIM, int D1D, int Q1D>
ElasticityIntegrator::ApplyKernelType
ElasticityIntegrator::ApplyPAKernels::Kernel()
{
   static_assert(DIM == 2 || DIM == 3,
                 "Elasticity tensor PA requires 2D or 3D.");
   static_assert(D1D > 0 && D1D <= Q1D,
                 "Elasticity tensor PA requires 0 < D1D <= Q1D.");
   if constexpr (DIM == 2)
   {
      static_assert(Q1D <= DofQuadLimits::MAX_Q1D,
                    "2D elasticity tensor PA exceeds the supported Q1D.");
      return internal::ElasticityAddMultPATensor2D_<D1D, Q1D>;
   }
   else
   {
      static_assert(Q1D <= 7, "3D elasticity tensor PA requires Q1D <= 7.");
      return internal::ElasticityAddMultPATensor3D_<D1D, Q1D>;
   }
}
/// \endcond

} // namespace mfem

#endif // MFEM_BILININTEG_ELASTICITY_KERNELS_HPP
