#ifndef MFEM_MESHFREE_RBF_SPECTRUM_HPP
#define MFEM_MESHFREE_RBF_SPECTRUM_HPP

#include "mfem.hpp"
#if defined(MFEM_USE_LAPACK) && defined(MFEM_USE_DOUBLE)
#if defined(MFEM_USE_CUDA)
#include <cusolverDn.h>
#elif defined(MFEM_USE_HIP)
#include <rocsolver/rocsolver.h>
#endif

namespace mfem
{
namespace meshfree
{
namespace internal
{

enum class SpectrumStatus { Accepted, Failed, RankDeficient, IllConditioned };

struct MeasuredSpectrum
{
   int rank;
   real_t condition;
   SpectrumStatus status;
};

class RBFSpectrumSolver
{
public:
   RBFSpectrumSolver() = default;
   RBFSpectrumSolver(const RBFSpectrumSolver &) = delete;
   RBFSpectrumSolver &operator=(const RBFSpectrumSolver &) = delete;
   ~RBFSpectrumSolver();
   void Measure(const DenseTensor &matrices, real_t condition_limit, Array<MeasuredSpectrum> &result);

private:
#if defined(MFEM_USE_CUDA)
   cusolverDnHandle_t handle = nullptr;
#elif defined(MFEM_USE_HIP)
   rocblas_handle handle = nullptr;
#endif
   Vector scratch, singular, workspace, off_diagonal;
   Array<int> info;
};

}
}
}
#endif
#endif
