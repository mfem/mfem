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
#include "mult2.hpp"

namespace mfem
{

void TMOP_Integrator::AddMultPA_2D(const Vector &x, Vector &y) const
{
   const int mid = metric->Id();

   // Floating point type used inside the kernel (hardcoded for now).
   using kernel_fp_t = real_t; // double or float

   TMOPAddMultPA2D<kernel_fp_t> ker(this, x, y);

   // Calls TMOPAddMultPA2D<kernel_fp_t>::Mult for the given mid.
   if (mid == 1) { return tmop::Kernel<1>(ker); }
   if (mid == 2) { return tmop::Kernel<2>(ker); }
   if (mid == 7) { return tmop::Kernel<7>(ker); }
   if (mid == 56) { return tmop::Kernel<56>(ker); }
   if (mid == 77) { return tmop::Kernel<77>(ker); }
   if (mid == 80) { return tmop::Kernel<80>(ker); }
   if (mid == 94) { return tmop::Kernel<94>(ker); }

   MFEM_ABORT("Unsupported TMOP metric " << mid);
}

} // namespace mfem
