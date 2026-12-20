#include "rbf_spectrum.hpp"
#if defined(MFEM_USE_LAPACK) && defined(MFEM_USE_DOUBLE)
#include "linalg/lapack.hpp"
#include <algorithm>
#include <limits>

namespace mfem
{
namespace meshfree
{
namespace internal
{

RBFSpectrumSolver::~RBFSpectrumSolver()
{
#if defined(MFEM_USE_CUDA)
   if (handle) { cusolverDnDestroy(handle); }
#elif defined(MFEM_USE_HIP)
   if (handle) { rocblas_destroy_handle(handle); }
#endif
}

void RBFSpectrumSolver::Measure(const DenseTensor &matrices, real_t condition_limit,
                                Array<MeasuredSpectrum> &result)
{
   int rows = matrices.SizeI(), cols = matrices.SizeJ();
   const int batch = matrices.SizeK(), stride = rows*cols;
   result.SetSize(batch);
   if (!batch) { return; }
   singular.SetSize(cols*batch);
   info.SetSize(batch);
#ifdef MFEM_USE_CUDA_OR_HIP
   if (Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK))
   {
      scratch.SetSize(matrices.TotalSize());
      auto data = scratch.Write();
      auto input = matrices.Read();
      mfem::forall(matrices.TotalSize(), [=] MFEM_HOST_DEVICE (int entry)
      { data[entry] = input[entry]; });
      auto sigma = singular.Write();
      auto status = info.Write();
#ifdef MFEM_USE_CUDA
      if (!handle)
      { MFEM_VERIFY(cusolverDnCreate(&handle) == CUSOLVER_STATUS_SUCCESS, "cuSOLVER initialization failed."); }
      int length = 0;
      MFEM_VERIFY(cusolverDnDgesvd_bufferSize(handle, rows, cols, &length) == CUSOLVER_STATUS_SUCCESS,
                  "cuSOLVER SVD workspace query failed.");
      workspace.SetSize(length);
      off_diagonal.SetSize(cols);
      auto work = workspace.Write(), extra = off_diagonal.Write();
      for (int slot = 0; slot < batch; ++slot)
      {
         MFEM_VERIFY(cusolverDnDgesvd(handle, 'N', 'N', rows, cols, data+slot*stride, rows,
                                      sigma+slot*cols, nullptr, rows, nullptr, cols, work, length,
                                      extra, status+slot) == CUSOLVER_STATUS_SUCCESS,
                     "cuSOLVER could not execute the local SVD.");
      }
#elif defined(MFEM_USE_HIP)
      if (!handle)
      { MFEM_VERIFY(rocblas_create_handle(&handle) == rocblas_status_success, "rocBLAS initialization failed."); }
      off_diagonal.SetSize(cols*batch);
      MFEM_VERIFY(rocsolver_dgesvd_strided_batched(handle, rocblas_svect_none, rocblas_svect_none,
                     rows, cols, data, rows, stride, sigma, cols, nullptr, 1, 0, nullptr, 1, 0,
                     off_diagonal.Write(), cols, rocblas_outofplace, status, batch) == rocblas_status_success,
                  "rocSOLVER could not execute the local SVD.");
#endif
   }
   else
#endif
   {
      const auto input = matrices.HostRead();
      scratch.SetSize(stride);
      int length = std::max(3*cols+rows, 5*cols), one = 1;
      workspace.SetSize(length);
      auto data = scratch.HostWrite(), work = workspace.HostWrite(), sigma = singular.HostWrite();
      auto status = info.HostWrite();
      char no_vectors = 'N';
      real_t unused = 0;
      for (int slot = 0; slot < batch; ++slot)
      {
         std::copy_n(input+slot*stride, stride, data);
         MFEM_LAPACK_PREFIX(gesvd_)(&no_vectors, &no_vectors, &rows, &cols, data, &rows,
                                    sigma+slot*cols, &unused, &one, &unused, &one, work,
                                    &length, status+slot);
      }
   }
   const auto sigma = singular.Read();
   const auto status = info.Read();
   const auto measured = result.Write();
   const real_t tolerance = 100*std::numeric_limits<real_t>::epsilon()*rows;
   const real_t inf = std::numeric_limits<real_t>::infinity();
   mfem::forall(batch, [=] MFEM_HOST_DEVICE (int slot)
   {
      measured[slot].status = SpectrumStatus::Failed;
      measured[slot].rank = 0;
      measured[slot].condition = inf;
      if (status[slot] != 0) { return; }
      const auto values = sigma+slot*cols;
      const real_t cutoff = tolerance*values[0];
      int rank = 0;
      for (int singular_index = 0; singular_index < cols; ++singular_index)
      {
         if (!(values[singular_index] >= 0 && values[singular_index] < inf)) { return; }
         rank += values[singular_index] > cutoff;
      }
      measured[slot].rank = rank;
      if (values[cols-1] > 0) { measured[slot].condition = values[0]/values[cols-1]; }
      measured[slot].status = rank != cols ? SpectrumStatus::RankDeficient :
                              measured[slot].condition > condition_limit ? SpectrumStatus::IllConditioned :
                              SpectrumStatus::Accepted;
   });
}

}
}
}
#endif
