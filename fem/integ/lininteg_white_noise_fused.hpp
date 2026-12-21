#ifndef MFEM_LININTEG_WHITE_NOISE_FUSED_HPP
#define MFEM_LININTEG_WHITE_NOISE_FUSED_HPP

#include "../fe/fe_base.hpp"
#include "../../general/forall.hpp"

namespace mfem::internal
{

#if defined(MFEM_USE_HIP) && defined(__HIP__)
template <int Width>
void WhiteNoiseFusedHexKernel(int elements, int components, const int *active,
                              const real_t *basis, const real_t *scale,
                              const real_t *normals, real_t *result)
{
   HipWrap2D(elements * components, [=] MFEM_DEVICE (int group)
   {
      const int element = group / components;
      if (!active[element]) { return; }
      const int component = group % components;
      const int column_x = hipThreadIdx_x, column_y = hipThreadIdx_y;
      constexpr int plane = Width * Width, volume = plane * Width;
      const int column = column_x + Width * column_y;
      MFEM_SHARED real_t shape[Width][Width];
      MFEM_SHARED real_t weighted[Width][Width];
      MFEM_SHARED real_t after_x[Width][Width];
      shape[column_y][column_x] = basis[column];
      real_t sums[Width] = {};
      for (int point_z = 0; point_z < Width; ++point_z)
      {
         const int point = column + plane * point_z + volume * element;
         weighted[column_y][column_x] = scale[point] *
                                        normals[component + components * point];
         MFEM_SYNC_THREAD;
         real_t sum_x = 0.0;
         for (int point_x = 0; point_x < Width; ++point_x)
         {
            sum_x += shape[column_x][point_x] * weighted[column_y][point_x];
         }
         after_x[column_y][column_x] = sum_x;
         MFEM_SYNC_THREAD;
         real_t sum_y = 0.0;
         for (int point_y = 0; point_y < Width; ++point_y)
         {
            sum_y += shape[column_y][point_y] * after_x[point_y][column_x];
         }
         for (int dof_z = 0; dof_z < Width; ++dof_z)
         {
            sums[dof_z] += shape[dof_z][point_z] * sum_y;
         }
      }
      for (int dof_z = 0; dof_z < Width; ++dof_z)
      {
         result[column + plane * dof_z + volume * group] += sums[dof_z];
      }
   }, Width, Width, 1);
}
#endif

inline void WhiteNoiseFusedHex(const DofToQuad &maps, int elements,
                               int components, const Array<int> &markers,
                               const Vector &weights, const Vector &normals,
                               Vector &element_rhs)
{
#if defined(MFEM_USE_HIP) && defined(__HIP__)
   using Kernel = decltype(&WhiteNoiseFusedHexKernel<2>);
   static constexpr Kernel kernels[] =
   {
      WhiteNoiseFusedHexKernel<2>, WhiteNoiseFusedHexKernel<3>,
      WhiteNoiseFusedHexKernel<4>, WhiteNoiseFusedHexKernel<5>,
      WhiteNoiseFusedHexKernel<6>, WhiteNoiseFusedHexKernel<7>,
      WhiteNoiseFusedHexKernel<8>, WhiteNoiseFusedHexKernel<9>,
      WhiteNoiseFusedHexKernel<10>, WhiteNoiseFusedHexKernel<11>
   };
   kernels[maps.ndof - 2](elements, components, markers.Read(), maps.B.Read(),
                          weights.Read(), normals.Read(), element_rhs.ReadWrite());
#else
   MFEM_ABORT("The fused white-noise kernel requires a HIP build.");
#endif
}

}

#endif
