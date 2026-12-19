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

struct TMOP_PA_Metric_007 : TMOP_PA_Metric_2D
{
   MFEM_HOST_DEVICE real_t EvalW(const real_t (&Jpt)[4],
                                 const real_t *) const final
   {
      kernels::InvariantsEvaluator2D ie(Args<>().J(Jpt));
      return ie.Get_I1() * (1.0 + 1.0 / ie.Get_I2()) - 4.0;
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
      T dI1[4], dI2[4], dI2b[4];
      kernels::TInvariantsEvaluator2D<T> ie(
         Args<T>().J(Jpt).dI1(dI1).dI2(dI2).dI2b(dI2b));
      const T I2 = ie.Get_I2();
      kernels::Add(2, 2, T(1.0) + T(1.0) / I2, ie.Get_dI1(),
                   -ie.Get_I1() / (I2 * I2), ie.Get_dI2(), P);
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
      T ddI1[4], ddI2[4], dI1[4], dI2[4], dI2b[4];
      kernels::TInvariantsEvaluator2D<T> ie(
         Args<T>().J(Jpt).ddI1(ddI1).ddI2(ddI2).dI1(dI1).dI2(dI2).dI2b(dI2b));
      const T c1 = T(1.) / ie.Get_I2();
      const T c2 = weight * c1 * c1;
      const T c3 = ie.Get_I1() * c2;
      DeviceTensor<2, const T> di1(ie.Get_dI1(), DIM, DIM);
      DeviceTensor<2, const T> di2(ie.Get_dI2(), DIM, DIM);

      for (int i = 0; i < DIM; i++)
      {
         for (int j = 0; j < DIM; j++)
         {
            DeviceTensor<2, const T> ddi1(ie.Get_ddI1(i, j), DIM, DIM);
            DeviceTensor<2, const T> ddi2(ie.Get_ddI2(i, j), DIM, DIM);
            for (int r = 0; r < DIM; r++)
            {
               for (int c = 0; c < DIM; c++)
               {
                  H(r, c, i, j, qx, qy, e) =
                     weight * (T(1.0) + c1) * ddi1(r, c) - c3 * ddi2(r, c) -
                     c2 * (di1(i, j) * di2(r, c) + di2(i, j) * di1(r, c)) +
                     T(2.0) * c1 * c3 * di2(r, c) * di2(i, j);
               }
            }
         }
      }
   }
};

using metric = TMOP_PA_Metric_007;

using assemble = TMOPAssembleGradPA2D<double>;
using assemble_fp32 = TMOPAssembleGradPA2D<float>;
using energy = TMOPEnergyPA2D;
using mult = TMOPAddMultPA2D<double>;
using mult_fp32 = TMOPAddMultPA2D<float>;

MFEM_TMOP_REGISTER_METRIC(metric, assemble, energy, mult, 7)
MFEM_TMOP_REGISTER_METRIC_INSTANCE(7, metric, mult_fp32)
MFEM_TMOP_REGISTER_METRIC_INSTANCE(7, metric, assemble_fp32)

} // namespace mfem
