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

#include "../bilininteg.hpp"
#include "bilininteg_elasticity_kernels.hpp"

namespace mfem
{

namespace internal
{

void ElasticitySetupPAGeometry(int dim, const GeometricFactors &geom,
                               Vector &pa_data)
{
   if (dim == 2)
   {
      ElasticitySetupPAGeometry_<2>(geom, pa_data);
   }
   else if (dim == 3)
   {
      ElasticitySetupPAGeometry_<3>(geom, pa_data);
   }
   else
   {
      MFEM_ABORT("Elasticity PA is implemented only in dimensions 2 and 3.");
   }
}

void ElasticityUpdatePAMaterial(int dim, int nq, const Vector &JxW,
                                const CoefficientVector &lambda,
                                const CoefficientVector &mu, real_t lambda_scale,
                                real_t mu_scale, Vector &pa_data)
{
   const bool const_lambda = lambda.Size() == 1, const_mu = mu.Size() == 1;
   const int size = JxW.Size();
   MFEM_VERIFY((const_lambda || lambda.Size() == size) &&
               (const_mu || mu.Size() == size), "Unexpected Lame coefficient size.");
   const auto *lam = lambda.Read(), *muv = mu.Read(), *weights = JxW.Read();
   const int offset = dim*dim;
   auto data = Reshape(pa_data.ReadWrite(), nq, offset + 2, size/nq);
   mfem::forall(size, [=] MFEM_HOST_DEVICE(int k)
   {
      const int point = k%nq, element = k/nq;
      data(point, offset, element) =
         lambda_scale*lam[const_lambda ? 0 : k]*weights[k];
      data(point, offset + 1, element) =
         mu_scale*muv[const_mu ? 0 : k]*weights[k];
   });
}

void ElasticityAddMultPA(const int dim, const int nDofs,
                         const FiniteElementSpace &fespace,
                         const DofToQuad &maps,
                         const Vector &pa_data,
                         const Vector &x,
                         QuadratureFunction &QVec,
                         Vector &y)
{
   if (dim == 2)
   {
      ElasticityAddMultPA_<2>(nDofs, fespace, maps, pa_data, x, QVec, y);
   }
   else if (dim == 3)
   {
      ElasticityAddMultPA_<3>(nDofs, fespace, maps, pa_data, x, QVec, y);
   }
   else
   {
      MFEM_ABORT("Elasticity PA is implemented only in dimensions 2 and 3.");
   }
}

void ElasticityAssembleDiagonalPA(const int dim, const int nDofs,
                                  const DofToQuad &maps,
                                  const IntegrationRule &ir,
                                  const Vector &pa_data,
                                  Vector &diag)
{
   if (dim == 2)
   {
      ElasticityAssembleDiagonalPA_<2>(nDofs, maps, ir, pa_data, diag);
   }
   else if (dim == 3)
   {
      ElasticityAssembleDiagonalPA_<3>(nDofs, maps, ir, pa_data, diag);
   }
   else
   {
      MFEM_ABORT("Elasticity PA is implemented only in dimensions 2 and 3.");
   }
}

void ElasticityAssembleEA(const int dim, const int i_block,
                          const int j_block, const int nDofs,
                          const IntegrationRule &ir,
                          const DofToQuad &maps,
                          const Vector &pa_data,
                          Vector &emat, const bool add, int scratchEntries)
{
   if (dim == 2)
   {
      ElasticityAssembleEABatches<2, false>(nDofs, ir, maps, pa_data, emat, add,
                                            i_block, j_block, scratchEntries);
   }
   else if (dim == 3)
   {
      ElasticityAssembleEABatches<3, false>(nDofs, ir, maps, pa_data, emat, add,
                                            i_block, j_block, scratchEntries);
   }
   else
   {
      MFEM_ABORT("Elasticity EA is implemented only in dimensions 2 and 3.");
   }
}

void ElasticityAssembleEAVector(const int dim, const int nDofs,
                                const IntegrationRule &ir, const DofToQuad &maps,
                                const Vector &pa_data, Vector &emat, const bool add,
                                int scratchEntries)
{
   switch (dim)
   {
      case 2:
         ElasticityAssembleEABatches<2, true>(nDofs, ir, maps, pa_data,
                                              emat, add, 0, 0, scratchEntries);
         break;
      case 3:
         ElasticityAssembleEABatches<3, true>(nDofs, ir, maps, pa_data,
                                              emat, add, 0, 0, scratchEntries);
         break;
      default:
         MFEM_ABORT("Only dimensions 2 and 3 supported.");
   }
}

} // namespace internal

/// \cond DO_NOT_DOCUMENT

ElasticityIntegrator::ApplyKernelType
ElasticityIntegrator::ApplyPAKernels::Fallback(int dim, int, int)
{
   MFEM_CONTRACT_VAR(dim);
   MFEM_ABORT("No specialized elasticity tensor PA kernel for this (D1D, Q1D).");
   return nullptr;
}

void ElasticityIntegrator::InitKernels()
{
   static Kernels kernels;
}

ElasticityIntegrator::Kernels::Kernels()
{
   // 2D: Q = P+1, P+2, P+3
   ElasticityIntegrator::AddSpecialization<2,2,2>();
   ElasticityIntegrator::AddSpecialization<2,2,3>();
   ElasticityIntegrator::AddSpecialization<2,2,4>();
   ElasticityIntegrator::AddSpecialization<2,3,3>();
   ElasticityIntegrator::AddSpecialization<2,3,4>();
   ElasticityIntegrator::AddSpecialization<2,3,5>();
   ElasticityIntegrator::AddSpecialization<2,4,4>();
   ElasticityIntegrator::AddSpecialization<2,4,5>();
   ElasticityIntegrator::AddSpecialization<2,4,6>();
   ElasticityIntegrator::AddSpecialization<2,5,5>();
   ElasticityIntegrator::AddSpecialization<2,5,6>();
   ElasticityIntegrator::AddSpecialization<2,5,7>();
   ElasticityIntegrator::AddSpecialization<2,6,6>();
   ElasticityIntegrator::AddSpecialization<2,6,7>();
   ElasticityIntegrator::AddSpecialization<2,6,8>();
   ElasticityIntegrator::AddSpecialization<2,7,7>();
   ElasticityIntegrator::AddSpecialization<2,7,8>();
   ElasticityIntegrator::AddSpecialization<2,7,9>();
   ElasticityIntegrator::AddSpecialization<2,8,8>();
   ElasticityIntegrator::AddSpecialization<2,8,9>();
   ElasticityIntegrator::AddSpecialization<2,8,10>();
   // 3D
   ElasticityIntegrator::AddSpecialization<3,2,2>();
   ElasticityIntegrator::AddSpecialization<3,2,3>();
   ElasticityIntegrator::AddSpecialization<3,2,4>();
   ElasticityIntegrator::AddSpecialization<3,3,3>();
   ElasticityIntegrator::AddSpecialization<3,3,4>();
   ElasticityIntegrator::AddSpecialization<3,3,5>();
   ElasticityIntegrator::AddSpecialization<3,4,4>();
   ElasticityIntegrator::AddSpecialization<3,4,5>();
   ElasticityIntegrator::AddSpecialization<3,4,6>();
   ElasticityIntegrator::AddSpecialization<3,5,5>();
   ElasticityIntegrator::AddSpecialization<3,5,6>();
   ElasticityIntegrator::AddSpecialization<3,5,7>();
   ElasticityIntegrator::AddSpecialization<3,6,6>();
   ElasticityIntegrator::AddSpecialization<3,6,7>();
   ElasticityIntegrator::AddSpecialization<3,7,7>();
}

template<int DIM, int I, int J>
ElasticityComponentIntegrator::ApplyKernelType
ElasticityComponentIntegrator::ApplyPAKernels::Kernel()
{
   return internal::ElasticityAddMultPA_<DIM, I, J>;
}

ElasticityComponentIntegrator::ApplyKernelType
ElasticityComponentIntegrator::ApplyPAKernels::Fallback(int dim, int i, int j)
{
   MFEM_ABORT("Invalid elasticity component block (" << dim << ", "
              << i << ", " << j << ").");
   return nullptr;
}

ElasticityComponentIntegrator::Kernels::Kernels()
{
   ElasticityComponentIntegrator::AddSpecialization<2,0,0>();
   ElasticityComponentIntegrator::AddSpecialization<2,0,1>();
   ElasticityComponentIntegrator::AddSpecialization<2,1,0>();
   ElasticityComponentIntegrator::AddSpecialization<2,1,1>();
   ElasticityComponentIntegrator::AddSpecialization<3,0,0>();
   ElasticityComponentIntegrator::AddSpecialization<3,0,1>();
   ElasticityComponentIntegrator::AddSpecialization<3,0,2>();
   ElasticityComponentIntegrator::AddSpecialization<3,1,0>();
   ElasticityComponentIntegrator::AddSpecialization<3,1,1>();
   ElasticityComponentIntegrator::AddSpecialization<3,1,2>();
   ElasticityComponentIntegrator::AddSpecialization<3,2,0>();
   ElasticityComponentIntegrator::AddSpecialization<3,2,1>();
   ElasticityComponentIntegrator::AddSpecialization<3,2,2>();
}

/// \endcond DO_NOT_DOCUMENT

} // namespace mfem
