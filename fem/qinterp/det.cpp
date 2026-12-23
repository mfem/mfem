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

#include "det.hpp"
#include "../../linalg/tensor.hpp"

namespace mfem
{

namespace internal
{
namespace quadrature_interpolator
{

template <int DIM, int SDIM>
static void DetAtPoints(const int ne, const real_t *basis, const real_t *grad,
                        const real_t *nodes, real_t *det, const int d1d,
                        const int q1d, Vector *)
{
   const int nz = DIM == 3 ? d1d : 1;
   const int nq = q1d*q1d*(DIM == 3 ? q1d : 1);
   const auto B = Reshape(basis, q1d, d1d);
   const auto G = Reshape(grad, q1d, d1d);
   const auto X = Reshape(nodes, d1d, d1d, nz, SDIM, ne);
   const auto Y = Reshape(det, nq, ne);
   mfem::forall(nq, ne, [=] MFEM_HOST_DEVICE (int point, int elem)
   {
      const int qx = point % q1d, qy = (point / q1d) % q1d;
      const int qz = point / (q1d*q1d);
      future::tensor<real_t,SDIM,DIM> jacobian{};
      for (int dz = 0; dz < nz; ++dz)
      {
         const real_t bz = DIM == 3 ? B(qz,dz) : 1.0;
         const real_t gz = DIM == 3 ? G(qz,dz) : 0.0;
         for (int dy = 0; dy < d1d; ++dy)
         {
            const real_t by = B(qy,dy), gy = G(qy,dy);
            for (int dx = 0; dx < d1d; ++dx)
            {
               const real_t bx = B(qx,dx), gx = G(qx,dx);
               const real_t wx = gx*by*bz, wy = bx*gy*bz, wz = bx*by*gz;
               for (int comp = 0; comp < SDIM; ++comp)
               {
                  const real_t value = X(dx,dy,dz,comp,elem);
                  jacobian[comp][0] += value * wx;
                  jacobian[comp][1] += value * wy;
                  if constexpr (DIM == 3) { jacobian[comp][2] += value * wz; }
               }
            }
         }
      }
      Y(point,elem) = future::weight(jacobian);
   });
}

void InitDetKernels()
{
   // 2D
   QuadratureInterpolator::AddDetSpecializations<2,2,2,2>();
   QuadratureInterpolator::AddDetSpecializations<2,2,2,3>();
   QuadratureInterpolator::AddDetSpecializations<2,2,2,4>();
   QuadratureInterpolator::AddDetSpecializations<2,2,2,6>();
   QuadratureInterpolator::AddDetSpecializations<2,2,2,11>();
   QuadratureInterpolator::AddDetSpecializations<2,2,3,4>();
   QuadratureInterpolator::AddDetSpecializations<2,2,3,6>();
   QuadratureInterpolator::AddDetSpecializations<2,2,4,4>();
   QuadratureInterpolator::AddDetSpecializations<2,2,4,6>();
   QuadratureInterpolator::AddDetSpecializations<2,2,5,6>();
   // 3D
   QuadratureInterpolator::AddDetSpecializations<3,3,2,4>();
   QuadratureInterpolator::AddDetSpecializations<3,3,3,3>();
   QuadratureInterpolator::AddDetSpecializations<3,3,3,5>();
   QuadratureInterpolator::AddDetSpecializations<3,3,3,6>();
   QuadratureInterpolator::AddDetSpecializations<3,3,4,6>();
   QuadratureInterpolator::AddDetSpecializations<3,3,3,4>();
}

} // namespace quadrature_interpolator
} // namespace internal

/// @cond Suppress_Doxygen_warnings

QuadratureInterpolator::DetKernelType
QuadratureInterpolator::DetKernels::Fallback(int DIM, int SDIM, int D1D,
                                             int Q1D)
{
   if (DIM == 1)
   {
      if (SDIM == 1) { return internal::quadrature_interpolator::Det1D; }
      else if (SDIM == 2) { return internal::quadrature_interpolator::Det1DSurface<0,0,2>; }
      else if (SDIM == 3) { return internal::quadrature_interpolator::Det1DSurface<0,0,3>; }
      else { MFEM_ABORT(""); }
   }
   const auto &limits = DeviceDofQuadLimits::Get();
   if (D1D > limits.MAX_D1D || Q1D > limits.MAX_Q1D)
   {
      using internal::quadrature_interpolator::DetAtPoints;
      if (DIM == 2 && SDIM == 2) { return DetAtPoints<2,2>; }
      if (DIM == 2 && SDIM == 3) { return DetAtPoints<2,3>; }
      if (DIM == 3 && SDIM == 3) { return DetAtPoints<3,3>; }
      MFEM_ABORT("Unsupported dimensions for determinants.");
   }
   if (DIM == 2 && SDIM == 2) { return internal::quadrature_interpolator::Det2D; }
   else if (DIM == 2 && SDIM == 3) { return internal::quadrature_interpolator::Det2DSurface; }
   else if (DIM == 3)
   {
      if (std::max(D1D, Q1D) <= limits.MAX_DET_1D)
      {
         return internal::quadrature_interpolator::Det3D<0,0,true>;
      }
      return internal::quadrature_interpolator::Det3D<0,0,false>;
   }
   else { MFEM_ABORT(""); }
}

/// @endcond

} // namespace mfem
