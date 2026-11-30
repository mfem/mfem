// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
#ifndef MFEM_LOR_INTEGRATOR
#define MFEM_LOR_INTEGRATOR

#include "../coefficient.hpp"

namespace mfem
{

/// Mathematical terms implemented by the existing batched LOR kernels.
enum class LORIntegratorType
{
   Unsupported, Mass, Diffusion, VectorFEMass, CurlCurl, DivDiv
};

/// Borrowed physical coefficient to project at the LOR collocation points.
/// A null coefficient means one; Unsupported means that no equivalent term
/// can be supplied. The coefficient must outlive LOR assembly.
struct BatchedLORIntegratorInfo
{
   LORIntegratorType type = LORIntegratorType::Unsupported;
   CoefficientBase *coefficient = nullptr;
   real_t scale = 1.0;
};

/// Optional interface for integrators equivalent to a supported LOR term.
/// Implementations must report the full physical form, including scaling,
/// rather than cached high-order quadrature or geometry-weighted PA data.
class BatchedLORIntegrator
{
public:
   virtual BatchedLORIntegratorInfo GetBatchedLORIntegratorInfo() const = 0;
   virtual ~BatchedLORIntegrator() = default;
};

class BilinearFormIntegrator;
/// Describe a native MFEM integrator or an integrator implementing the interface.
BatchedLORIntegratorInfo GetBatchedLORIntegratorInfo(
   const BilinearFormIntegrator &integrator);

}
#endif
