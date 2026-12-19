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

struct TMOP_PA_Metric_080 : TMOP_PA_Metric_2D
{
   MFEM_HOST_DEVICE real_t EvalW(const real_t (&Jpt)[4],
                                 const real_t *w) const final
   {
      kernels::InvariantsEvaluator2D ie(Args<>().J(Jpt));
      const real_t eval_w_02 = 0.5 * ie.Get_I1b() - 1.0;
      const real_t I2b = ie.Get_I2b();
      const real_t eval_w_77 = 0.5 * (I2b * I2b + 1. / (I2b * I2b) - 2.);
      return w[0] * eval_w_02 + w[1] * eval_w_77;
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
      // w0 P_2 + w1 P_77
      T dI1b[4], dI2[4], dI2b[4];
      kernels::TInvariantsEvaluator2D<T> ie(
         Args<T>().J(Jpt).dI1b(dI1b).dI2(dI2).dI2b(dI2b));
      kernels::Set(2, 2, T(w[0]) * T(0.5), ie.Get_dI1b(), P);
      const T I2 = ie.Get_I2();
      kernels::Add(2, 2, T(w[1]) * T(0.5) * (T(1.0) - T(1.0) / (I2 * I2)),
                   ie.Get_dI2(), P);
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
      // w0 H_2 + w1 H_77
      T ddI1[4], ddI1b[4], dI2[4], dI2b[4], ddI2[4];
      kernels::TInvariantsEvaluator2D<T> ie(
         Args<T>().J(Jpt).dI2(dI2).ddI1(ddI1).ddI1b(ddI1b).dI2b(dI2b).ddI2(ddI2));

      const T I2 = ie.Get_I2(), I2inv_sq = T(1.0) / (I2 * I2);
      DeviceTensor<2, const T> di2(ie.Get_dI2(), DIM, DIM);
      for (int i = 0; i < DIM; i++)
      {
         for (int j = 0; j < DIM; j++)
         {
            DeviceTensor<2, const T> ddi1b(ie.Get_ddI1b(i, j), DIM, DIM);
            DeviceTensor<2, const T> ddi2(ie.Get_ddI2(i, j), DIM, DIM);
            for (int r = 0; r < DIM; r++)
            {
               for (int c = 0; c < DIM; c++)
               {
                  H(r, c, i, j, qx, qy, e) =
                     T(w[0]) * T(0.5) * weight * ddi1b(r, c) +
                     T(w[1]) * (weight * T(0.5) * (T(1.0) - I2inv_sq) * ddi2(r, c) +
                                weight * (I2inv_sq / I2) * di2(r, c) * di2(i, j));
               }
            }
         }
      }
   }
};

using metric = TMOP_PA_Metric_080;

using assemble = TMOPAssembleGradPA2D<double>;
using assemble_fp32 = TMOPAssembleGradPA2D<float>;
using energy = TMOPEnergyPA2D;
using mult = TMOPAddMultPA2D<double>;
using mult_fp32 = TMOPAddMultPA2D<float>;

MFEM_TMOP_REGISTER_METRIC(metric, assemble, energy, mult, 80)
MFEM_TMOP_REGISTER_METRIC_INSTANCE(80, metric, mult_fp32)
MFEM_TMOP_REGISTER_METRIC_INSTANCE(80, metric, assemble_fp32)

} // namespace mfem
