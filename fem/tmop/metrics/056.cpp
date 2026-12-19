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

#include "../pa.hpp"
#include "../mult/mult2.hpp"
#include "../tools/energy2.hpp"
#include "../assemble/grad2.hpp"

namespace mfem
{

struct TMOP_PA_Metric_056 : TMOP_PA_Metric_2D
{
   MFEM_HOST_DEVICE real_t EvalW(const real_t (&Jpt)[4],
                                 const real_t *) const final
   {
      kernels::InvariantsEvaluator2D ie(Args<>().J(Jpt));
      const real_t I2b = ie.Get_I2b();
      return 0.5 * (I2b + 1.0 / I2b) - 1.0;
   }

   MFEM_HOST_DEVICE void EvalP(const real_t (&Jpt)[4],
                               const real_t *w, real_t (&P)[4]) const final
   {
      EvalP<real_t>(Jpt, w, P);
   }

   /// EvalP with all computations in the floating point type @a T
   template <typename T>
   MFEM_HOST_DEVICE void EvalP(const T (&Jpt)[4],
                               const real_t *w, T (&P)[4]) const
   {
      MFEM_CONTRACT_VAR(w);
      // 0.5*(1 - 1/I2b^2)*dI2b
      T dI2b[4];
      kernels::TInvariantsEvaluator2D<T> ie(Args<T>().J(Jpt).dI2b(dI2b));
      const T I2b = ie.Get_I2b();
      kernels::Set(2, 2, T(0.5) * (T(1.0) - T(1.0) / (I2b * I2b)),
                   ie.Get_dI2b(), P);
   }

   MFEM_HOST_DEVICE void AssembleH(const int qx, const int qy,
                                   const int e,
                                   const real_t weight,
                                   const real_t (&Jpt)[4],
                                   const real_t *w,
                                   const DeviceTensor<7> &H) const final
   {
      AssembleH<real_t>(qx, qy, e, weight, Jpt, w, H);
   }

   /// AssembleH with all computations in the floating point type @a T
   template <typename T>
   MFEM_HOST_DEVICE void AssembleH(const int qx, const int qy,
                                   const int e,
                                   const T weight,
                                   const T (&Jpt)[4],
                                   const real_t *w,
                                   const DeviceTensor<7> &H) const
   {
      MFEM_CONTRACT_VAR(w);
      // (T(0.5) - T(0.5)/I2b^2)*ddI2b + (1/I2b^3)*(dI2b x dI2b)
      T dI2b[4], ddI2b[4];
      kernels::TInvariantsEvaluator2D<T> ie(Args<T>().J(Jpt).dI2b(dI2b).ddI2b(ddI2b));
      const T I2b = ie.Get_I2b();
      DeviceTensor<2, const T> di2b(ie.Get_dI2b(), DIM, DIM);
      for (int i = 0; i < DIM; i++)
      {
         for (int j = 0; j < DIM; j++)
         {
            DeviceTensor<2, const T> ddi2b(ie.Get_ddI2b(i, j), DIM, DIM);
            for (int r = 0; r < DIM; r++)
            {
               for (int c = 0; c < DIM; c++)
               {
                  H(r, c, i, j, qx, qy, e) =
                     weight * (T(0.5) - T(0.5) / (I2b * I2b)) * ddi2b(r, c) +
                     weight / (I2b * I2b * I2b) * di2b(r, c) * di2b(i, j);
               }
            }
         }
      }
   }
};

using metric = TMOP_PA_Metric_056;

using assemble = TMOPAssembleGradPA2D<double>;
using assemble_fp32 = TMOPAssembleGradPA2D<float>;
using energy = TMOPEnergyPA2D;
using mult = TMOPAddMultPA2D<double>;
using mult_fp32 = TMOPAddMultPA2D<float>;

MFEM_TMOP_REGISTER_METRIC(metric, assemble, energy, mult, 56)
MFEM_TMOP_REGISTER_METRIC_INSTANCE(56, metric, mult_fp32)
MFEM_TMOP_REGISTER_METRIC_INSTANCE(56, metric, assemble_fp32)

} // namespace mfem
