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

void ElasticityIntegrator::AssembleEA(const FiniteElementSpace &fes,
                                      Vector &emat, const bool add)
{
   const auto &ea_maps = SetUpAssemblyData(fes);
   if (fes.GetNE() == 0) { return; }
   internal::ElasticityAssembleEAVector(vdim, ndofs, *q_space_rule, ea_maps,
                                        pa_data, emat, add);
}

void ElasticityComponentIntegrator::AssembleEA(const FiniteElementSpace &fes,
                                               Vector &emat,
                                               const bool add)
{
   SetUpAssemblyData(fes);
   if (fes.GetNE() == 0) { return; }
   internal::ElasticityAssembleEA(parent.vdim, i_block, j_block, maps->ndof,
                                  *parent.q_space_rule, *maps, parent.pa_data,
                                  emat, add);
}

} // namespace mfem
