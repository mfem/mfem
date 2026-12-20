#ifndef MFEM_WHITE_NOISE_CHOLESKY_NATIVE_HPP
#define MFEM_WHITE_NOISE_CHOLESKY_NATIVE_HPP

#include "mfem.hpp"
#include "general/forall.hpp"

#ifdef MFEM_USE_CUDA
#include <cusolverDn.h>
#endif

namespace mfem::internal
{

inline void FactorCholeskyNative(Vector &factors, int dofs, int elements)
{
   MFEM_VERIFY(dofs >= 0 && elements >= 0, "Negative Cholesky batch dimensions");
   if (elements == 0 || dofs == 0)
   {
      MFEM_VERIFY(factors.Size() == 0, "Expected an empty Cholesky batch");
      return;
   }

   const int stride = factors.Size() / elements;
   MFEM_VERIFY(static_cast<long long>(dofs) * dofs == stride &&
               factors.Size() % elements == 0,
               "Expected " << elements << " contiguous " << dofs << " x " << dofs
               << " matrices, got " << factors.Size() << " entries");

#ifdef MFEM_USE_CUDA
   if (Device::Allows(Backend::CUDA_MASK))
   {
      real_t *base = factors.ReadWrite();
      Array<real_t *> matrices(elements);
      Array<int> info(elements);
      real_t **device_matrices = matrices.Write();
      int *device_info = info.Write();
      mfem::forall(elements, [=] MFEM_HOST_DEVICE (int element)
      {
         device_matrices[element] = base + element * stride;
      });

      cusolverDnHandle_t handle;
      const auto created = cusolverDnCreate(&handle);
      MFEM_VERIFY(created == CUSOLVER_STATUS_SUCCESS,
                  "cusolverDnCreate failed: status " << created);
      const auto potrf = MFEM_PRECISION_SWITCH(cusolverDnDpotrfBatched,
                                                cusolverDnSpotrfBatched);
      const auto status = potrf(handle, CUBLAS_FILL_MODE_LOWER, dofs,
                                device_matrices, dofs, device_info, elements);
      const auto destroyed = cusolverDnDestroy(handle);
      MFEM_VERIFY(status == CUSOLVER_STATUS_SUCCESS,
                  "cuSOLVER batched POTRF failed: status " << status);
      MFEM_VERIFY(destroyed == CUSOLVER_STATUS_SUCCESS,
                  "cusolverDnDestroy failed: status " << destroyed);

      const int *host_info = info.HostRead();
      for (int element = 0; element < elements; ++element)
      {
         MFEM_VERIFY(host_info[element] == 0, "Cholesky failed for element "
                     << element << ": POTRF info = " << host_info[element]);
      }
      return;
   }
#endif

   MFEM_VERIFY(!Device::Allows(Backend::DEVICE_MASK),
               "Native Cholesky requires CPU or CUDA");
   real_t *base = factors.HostReadWrite();
   for (int element = 0; element < elements; ++element)
   {
      CholeskyFactors matrix(base + element * stride);
      MFEM_VERIFY(matrix.Factor(dofs), "Cholesky failed for element " << element);
   }
}

}

#endif
