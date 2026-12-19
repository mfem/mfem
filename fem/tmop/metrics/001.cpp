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

struct TMOP_PA_Metric_001 : TMOP_PA_Metric_2D
{
   MFEM_HOST_DEVICE real_t EvalW(const real_t (&Jpt)[4],
                                 const real_t *) const final
   {
      kernels::InvariantsEvaluator2D ie(Args<>().J(Jpt));
      return ie.Get_I1();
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
      T dI1[4];
      kernels::TInvariantsEvaluator2D<T> ie(Args<T>().J(Jpt).dI1(dI1));
      kernels::Set(2, 2, T(1.0), ie.Get_dI1(), P);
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
      // weight * ddI1
      T ddI1[4];
      kernels::TInvariantsEvaluator2D<T> ie(Args<T>().J(Jpt).ddI1(ddI1));
      for (int i = 0; i < DIM; i++)
      {
         for (int j = 0; j < DIM; j++)
         {
            DeviceTensor<2, const T> ddi1(ie.Get_ddI1(i, j), DIM, DIM);
            for (int r = 0; r < DIM; r++)
            {
               for (int c = 0; c < DIM; c++)
               {
                  const T h = ddi1(r, c);
                  H(r, c, i, j, qx, qy, e) = weight * h;
               }
            }
         }
      }
   }
};

using metric = TMOP_PA_Metric_001;

using assemble = TMOPAssembleGradPA2D<double>;
using assemble_fp32 = TMOPAssembleGradPA2D<float>;
using energy = TMOPEnergyPA2D;
using mult = TMOPAddMultPA2D<double>;
using mult_fp32 = TMOPAddMultPA2D<float>;

MFEM_TMOP_REGISTER_METRIC(metric, assemble, energy, mult, 1)
MFEM_TMOP_REGISTER_METRIC_INSTANCE(1, metric, mult_fp32)
MFEM_TMOP_REGISTER_METRIC_INSTANCE(1, metric, assemble_fp32)

} // namespace mfem
