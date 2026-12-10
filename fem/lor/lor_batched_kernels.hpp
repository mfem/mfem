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

#ifndef MFEM_LOR_BATCHED_KERNELS_HPP
#define MFEM_LOR_BATCHED_KERNELS_HPP

#include "lor_batched.hpp"
#include "lor_h1.hpp"
#include "lor_dg.hpp"
#include "lor_nd.hpp"
#include "lor_rt.hpp"
#include "../kernel_dispatch.hpp"
#include "../../general/forall.hpp"

/// \cond DO_NOT_DOCUMENT

namespace mfem
{
namespace internal
{

template <int DIM, int ORDER, typename LOR_KERNEL>
void Assemble_(LOR_KERNEL &kernel, int sdim)
{
   if constexpr (DIM == 2)
   {
      if (sdim == 2) { kernel.template Assemble2D<ORDER,2>(); }
      else if (sdim == 3) { kernel.template Assemble2D<ORDER,3>(); }
      else { MFEM_ABORT("Unsupported space dimension."); }
   }
   else if constexpr (DIM == 3)
   {
      MFEM_VERIFY(sdim == 3, "Unsupported space dimension.");
      kernel.template Assemble3D<ORDER>();
   }
   else { MFEM_ABORT("Unsupported dimension."); }
}

template <typename LOR_KERNEL>
struct BatchedLORAssemblyKernels
{
   using KernelType = void (*)(LOR_KERNEL &, int);
   MFEM_REGISTER_KERNELS(AssembleKernels,
                         KernelType,
                         (int, int));

   BatchedLORAssemblyKernels()
   {
      AssembleKernels::template Specialization<2,1>::Add();
      AssembleKernels::template Specialization<2,2>::Add();
      AssembleKernels::template Specialization<2,3>::Add();
      AssembleKernels::template Specialization<2,4>::Add();
      AssembleKernels::template Specialization<2,5>::Add();
      AssembleKernels::template Specialization<3,1>::Add();
      AssembleKernels::template Specialization<3,2>::Add();
      AssembleKernels::template Specialization<3,3>::Add();
      AssembleKernels::template Specialization<3,4>::Add();
      AssembleKernels::template Specialization<3,5>::Add();
   }

   /// Return the dispatch table after registering the built-in kernels.
   static AssembleKernels &Get()
   {
      static BatchedLORAssemblyKernels kernels;
      return AssembleKernels::Get();
   }
};

template <typename LOR_KERNEL>
template <int DIM, int ORDER>
typename BatchedLORAssemblyKernels<LOR_KERNEL>::KernelType
BatchedLORAssemblyKernels<LOR_KERNEL>::AssembleKernels::Kernel()
{
   return Assemble_<DIM, ORDER, LOR_KERNEL>;
}

template <typename LOR_KERNEL>
typename BatchedLORAssemblyKernels<LOR_KERNEL>::KernelType
BatchedLORAssemblyKernels<LOR_KERNEL>::AssembleKernels::Fallback(int dim,
                                                                 int order)
{
   MFEM_ABORT("No batched LOR kernel for dimension " << dim
              << " and order " << order << "!");
}

} // namespace internal

} // namespace mfem

/// \endcond DO_NOT_DOCUMENT

#endif
