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
#include "grad2.hpp"

namespace mfem
{

void TMOP_Integrator::AssembleGradPA_2D(const Vector &x) const
{
   auto KernelMid = [](int mid, auto &ker)
   {
      // Calls TMOPAssembleGradPA2D<>::Mult for the given mid.
      if (mid == 1) { return tmop::Kernel<1>(ker); }
      if (mid == 2) { return tmop::Kernel<2>(ker); }
      if (mid == 7) { return tmop::Kernel<7>(ker); }
      if (mid == 56) { return tmop::Kernel<56>(ker); }
      if (mid == 77) { return tmop::Kernel<77>(ker); }
      if (mid == 80) { return tmop::Kernel<80>(ker); }
      if (mid == 94) { return tmop::Kernel<94>(ker); }
      MFEM_ABORT("Unsupported TMOP metric " << mid);
   };

   const int mid = metric->Id();
   TMOPAssembleGradPA2D<float> ker(this, x);
   KernelMid(mid, ker);
   /*if (PA.prof_grad_assemble.Enabled())
   {
      // Compute H with the float kernel into PA.H_f (the kernel writes PA.H,
      // so the vectors are swapped around the call).
      PA.H_f.UseDevice(true);
      PA.H_f.SetSize(PA.H.Size());
      PA.H.Swap(PA.H_f);
      TMOPAssembleGradPA2D<float> ker_f(this, x);
      KernelMid(mid, ker_f);
      PA.H.Swap(PA.H_f);
      PA.prof_grad_assemble.Profile(x, PA.H, PA.H_f);
   }*/
}

} // namespace mfem
