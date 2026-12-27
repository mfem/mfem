#ifndef MFEM_BILININTEG_DIFFUSION_MASS_KERNELS_HPP
#define MFEM_BILININTEG_DIFFUSION_MASS_KERNELS_HPP

#include "../fe/fe_base.hpp"
#include "../../general/device.hpp"
#include "../../general/forall.hpp"
#include "../../linalg/dtensor.hpp"
#include "../../linalg/vector.hpp"

#include <algorithm>
#include <array>
#include <type_traits>
#include <vector>

namespace mfem::internal
{
namespace diffusion_mass
{

struct Basis
{
   const real_t *B, *G, *Bt, *Gt;
};

template <int Width, int Columns, bool Add = false>
inline void SquareProject(const real_t *left, const real_t *right,
                          real_t *output)
{
   for (int row = 0; row < Width; ++row)
   {
      for (int col = 0; col < Columns; ++col)
      {
         real_t sum = left[row * Width] * right[col];
         for (int inner = 1; inner < Width; ++inner)
         {
            sum += left[row * Width + inner] * right[inner * Columns + col];
         }
         if constexpr (Add) { output[row * Columns + col] += sum; }
         else { output[row * Columns + col] = sum; }
      }
   }
}

template <int Width>
inline void SquareHex(const Basis &basis, const real_t *metric,
                      const real_t *mass, const real_t *input, real_t *output)
{
   constexpr int plane = Width * Width, volume = plane * Width;
   real_t xy[3][volume], quad[4][volume];
   for (int dz = 0; dz < Width; ++dz)
   {
      const int offset = dz * plane;
      real_t value[plane], grad_x[plane];
      SquareProject<Width, Width>(input + offset, basis.B, value);
      SquareProject<Width, Width>(input + offset, basis.G, grad_x);
      SquareProject<Width, Width>(basis.Bt, value, xy[0] + offset);
      SquareProject<Width, Width>(basis.Bt, grad_x, xy[1] + offset);
      SquareProject<Width, Width>(basis.Gt, value, xy[2] + offset);
   }
   SquareProject<Width, plane>(basis.Bt, xy[0], quad[0]);
   SquareProject<Width, plane>(basis.Bt, xy[1], quad[1]);
   SquareProject<Width, plane>(basis.Bt, xy[2], quad[2]);
   SquareProject<Width, plane>(basis.Gt, xy[0], quad[3]);

   for (int point = 0; point < volume; ++point)
   {
      const auto *tensor = metric + point;
      const real_t grad_x = quad[1][point], grad_y = quad[2][point];
      const real_t grad_z = quad[3][point];
      quad[0][point] *= mass[point];
      quad[1][point] = tensor[0] * grad_x + tensor[volume] * grad_y
                       + tensor[2 * volume] * grad_z;
      quad[2][point] = tensor[volume] * grad_x + tensor[3 * volume] * grad_y
                       + tensor[4 * volume] * grad_z;
      quad[3][point] = tensor[2 * volume] * grad_x + tensor[4 * volume] * grad_y
                       + tensor[5 * volume] * grad_z;
   }

   SquareProject<Width, plane>(basis.B, quad[0], xy[0]);
   SquareProject<Width, plane, true>(basis.G, quad[3], xy[0]);
   SquareProject<Width, plane>(basis.B, quad[1], xy[1]);
   SquareProject<Width, plane>(basis.B, quad[2], xy[2]);
   for (int dz = 0; dz < Width; ++dz)
   {
      const int offset = dz * plane;
      real_t value[plane], flux_x[plane];
      SquareProject<Width, Width>(basis.B, xy[0] + offset, value);
      SquareProject<Width, Width, true>(basis.G, xy[2] + offset, value);
      SquareProject<Width, Width>(basis.B, xy[1] + offset, flux_x);
      SquareProject<Width, Width, true>(value, basis.Bt, output + offset);
      SquareProject<Width, Width, true>(flux_x, basis.Gt, output + offset);
   }
}

template <int Axis, bool CarryZ, int Width>
inline void ForwardSlice(int dofs, int points, int point, const Basis &basis,
                         const real_t *input, real_t *slice)
{
   const int nd = Width ? Width : dofs;
   const int nq = Width ? Width : points;
   const int columns = Axis == 2 ? nd * nd : nd;
   std::fill_n(slice, (2 + CarryZ) * columns, real_t(0));
   for (int dof = 0; dof < nd; ++dof)
   {
      const real_t shape = basis.B[point + nq * dof];
      const real_t deriv = basis.G[point + nq * dof];
      const real_t *row = input + columns * dof;
      for (int col = 0; col < columns; ++col)
      {
         slice[col] += shape * row[col];
         slice[columns + col] += deriv * row[col];
         if constexpr (CarryZ)
         {
            slice[2 * columns + col] += shape * row[nd * columns + col];
         }
      }
   }
}

template <int Axis, bool CarryZ, int Width>
inline void AddTransposeSlice(int dofs, int point, const Basis &basis,
                              const real_t *slice, real_t *output)
{
   const int nd = Width ? Width : dofs;
   const int columns = Axis == 2 ? nd * nd : nd;
   for (int dof = 0; dof < nd; ++dof)
   {
      const real_t shape = basis.Bt[dof + nd * point];
      const real_t deriv = basis.Gt[dof + nd * point];
      real_t *row = output + columns * dof;
      for (int col = 0; col < columns; ++col)
      {
         row[col] += shape * slice[col] + deriv * slice[columns + col];
         if constexpr (CarryZ)
         {
            row[nd * columns + col] += shape * slice[2 * columns + col];
         }
      }
   }
}

template <int Dim, int Width>
inline void ApplyXY(int dofs, int points, int element_points, const Basis &basis,
                    const real_t *metric, const real_t *mass,
                    const real_t *input, real_t *output, real_t *work)
{
   const int nd = Width ? Width : dofs;
   const int nq = Width ? Width : points;
   real_t *row = work;
   real_t *quad = row + Dim * nd;
   for (int qy = 0; qy < nq; ++qy)
   {
      ForwardSlice<1, Dim == 3, Width>(nd, nq, qy, basis, input, row);
      std::fill_n(quad, (Dim + 1) * nq, real_t(0));
      for (int dx = 0; dx < nd; ++dx)
      {
         for (int qx = 0; qx < nq; ++qx)
         {
            const real_t shape = basis.B[qx + nq * dx];
            quad[qx] += shape * row[dx];
            quad[nq + qx] += basis.G[qx + nq * dx] * row[dx];
            quad[2 * nq + qx] += shape * row[nd + dx];
            if constexpr (Dim == 3)
            {
               quad[3 * nq + qx] += shape * row[2 * nd + dx];
            }
         }
      }

      std::fill_n(row, Dim * nd, real_t(0));
      for (int qx = 0; qx < nq; ++qx)
      {
         const int point = qx + nq * qy;
         const real_t *tensor = metric + point;
         const real_t value = mass[point] * quad[qx];
         const real_t grad_x = quad[nq + qx];
         const real_t grad_y = quad[2 * nq + qx];
         const real_t cross_xy = tensor[element_points];
         real_t flux_x = tensor[0] * grad_x + cross_xy * grad_y;
         real_t flux_y = cross_xy * grad_x;
         real_t flux_z = 0;
         if constexpr (Dim == 3)
         {
            const real_t grad_z = quad[3 * nq + qx];
            const real_t cross_xz = tensor[2 * element_points];
            const real_t cross_yz = tensor[4 * element_points];
            flux_x += cross_xz * grad_z;
            flux_y += tensor[3 * element_points] * grad_y + cross_yz * grad_z;
            flux_z = cross_xz * grad_x + cross_yz * grad_y
                     + tensor[5 * element_points] * grad_z;
         }
         else
         {
            flux_y += tensor[2 * element_points] * grad_y;
         }

         for (int dx = 0; dx < nd; ++dx)
         {
            const real_t shape = basis.Bt[dx + nd * qx];
            row[dx] += shape * value + basis.Gt[dx + nd * qx] * flux_x;
            row[nd + dx] += shape * flux_y;
            if constexpr (Dim == 3) { row[2 * nd + dx] += shape * flux_z; }
         }
      }
      AddTransposeSlice<1, Dim == 3, Width>(nd, qy, basis, row, output);
   }
}

template <int Dim>
constexpr int ScratchSize(int dofs, int points)
{
   return (Dim == 3 ? 4 * dofs * dofs : 0) + Dim * dofs + (Dim + 1) * points;
}

template <int Dim, int Width>
inline void ApplyElements(int dofs, int points, int ne, int element_dofs,
                          int element_points, const Basis &basis,
                          const real_t *metric, const real_t *mass,
                          const real_t *input, real_t *output)
{
   if constexpr (Dim == 3 && Width != 0)
   {
      constexpr int volume = Width * Width * Width;
#ifdef MFEM_USE_OPENMP
      #pragma omp parallel for schedule(static) if(ne > 1 && Device::Allows(Backend::OMP_MASK))
#endif
      for (int element = 0; element < ne; ++element)
      {
         const int offset = element * volume;
         SquareHex<Width>(basis, metric + 6 * offset, mass + offset,
                          input + offset, output + offset);
      }
      return;
   }
   const int nd = Width ? Width : dofs;
   const int nq = Width ? Width : points;
   constexpr int entries = Dim * (Dim + 1) / 2;
#ifdef MFEM_USE_OPENMP
   #pragma omp parallel if(ne > 1 && Device::Allows(Backend::OMP_MASK))
#endif
   {
      using Workspace = std::conditional_t<Width == 0, std::vector<real_t>,
            std::array<real_t, ScratchSize<Dim>(Width, Width)>>;
      Workspace scratch;
      if constexpr (Width == 0) { scratch.resize(ScratchSize<Dim>(nd, nq)); }
      std::vector<real_t> saved;
      if (input == output) { saved.resize(element_dofs); }
#ifdef MFEM_USE_OPENMP
      #pragma omp for schedule(static)
#endif
      for (int element = 0; element < ne; ++element)
      {
         const real_t *source = input + element * element_dofs;
         real_t *target = output + element * element_dofs;
         const real_t *weights = mass + element * element_points;
         const real_t *tensor = metric + element * (entries * element_points);
         if (input == output)
         {
            std::copy_n(source, element_dofs, saved.data());
            source = saved.data();
         }
         if constexpr (Dim == 2)
         {
            ApplyXY<Dim, Width>(nd, nq, element_points, basis, tensor, weights,
                                source, target, scratch.data());
         }
         else
         {
            const int plane = nd * nd;
            real_t *forward = scratch.data();
            real_t *backward = forward + 2 * plane;
            real_t *row_work = backward + 2 * plane;
            for (int qz = 0; qz < nq; ++qz)
            {
               ForwardSlice<2, false, Width>(nd, nq, qz, basis, source, forward);
               std::fill_n(backward, 2 * plane, real_t(0));
               const int offset = qz * nq * nq;
               ApplyXY<Dim, Width>(nd, nq, element_points, basis, tensor + offset,
                                   weights + offset, forward, backward, row_work);
               AddTransposeSlice<2, false, Width>(nd, qz, basis, backward, target);
            }
         }
      }
   }
}

template <int Dim>
inline void Dispatch(int dofs, int points, int ne, int element_dofs,
                     int element_points, const Basis &basis, const real_t *metric,
                     const real_t *mass, const real_t *input, real_t *output)
{
   auto apply = ApplyElements<Dim, 0>;
   if (dofs == points)
   {
      if constexpr (Dim == 3)
      {
         if (dofs == 3) { apply = ApplyElements<3, 3>; }
         if (dofs == 4) { apply = ApplyElements<3, 4>; }
         if (dofs == 6) { apply = ApplyElements<3, 6>; }
         if (dofs == 9) { apply = ApplyElements<3, 9>; }
      }
      if (dofs == 5) { apply = ApplyElements<Dim, 5>; }
      if (dofs == 7) { apply = ApplyElements<Dim, 7>; }
   }
   apply(dofs, points, ne, element_dofs, element_points, basis, metric, mass,
         input, output);
}

constexpr int device_max_1d = 14;

template <int Dim, int Width, bool Square = false>
void DeviceApply(int dofs, int points, int ne, const DofToQuad &maps,
                 const Vector &diffusion, const Vector &mass,
                 const Vector &x, Vector &y)
{
   const int nd = Square ? Width : dofs, nq = Square ? Width : points;
   const int block = std::max(nd, nq);
   const int depth = Dim == 3 ? nd : 1, slices = Dim == 3 ? nq : 1;
   const int nodes = nd*nd*depth, samples = nq*nq*slices;
   constexpr int entries = Dim*(Dim+1)/2;
   const auto *basis = maps.B.Read(), *grad = maps.G.Read();
   const auto *metric = diffusion.Read(), *reaction = mass.Read();
   const auto *input = x.Read();
   auto *output = y.ReadWrite();
   mfem::forall_2D(ne, block, block, [=] MFEM_HOST_DEVICE (int element)
   {
      const real_t *field = input + nodes*element;
      real_t *residual = output + nodes*element;
      MFEM_SHARED real_t shape[Width][Width], deriv[Width][Width];
      MFEM_SHARED real_t plane[Dim+1][Width][Width];
      MFEM_SHARED real_t lines[Dim][Width][Width];
      MFEM_SHARED real_t result[Dim == 3 ? Width*Width*Width : 1];
      MFEM_FOREACH_THREAD(dof,y,nd)
      {
         MFEM_FOREACH_THREAD(point,x,nq)
         {
            shape[dof][point] = basis[point + nq*dof];
            deriv[dof][point] = grad[point + nq*dof];
         }
      }
      MFEM_SYNC_THREAD;
      for (int qz = 0; qz < slices; ++qz)
      {
         if constexpr (Dim == 3)
         {
            MFEM_FOREACH_THREAD(dy,y,nd)
            {
               MFEM_FOREACH_THREAD(dx,x,nd)
               {
                  real_t value = 0, grad_z = 0;
                  for (int dz = 0; dz < nd; ++dz)
                  {
                     const real_t node = field[dx + nd*(dy + nd*dz)];
                     value += shape[dz][qz]*node;
                     grad_z += deriv[dz][qz]*node;
                  }
                  plane[0][dy][dx] = value;
                  plane[1][dy][dx] = grad_z;
               }
            }
            MFEM_SYNC_THREAD;
         }
         MFEM_FOREACH_THREAD(dy,y,nd)
         {
            MFEM_FOREACH_THREAD(qx,x,nq)
            {
               real_t value = 0, grad_x = 0, grad_z = 0;
               for (int dx = 0; dx < nd; ++dx)
               {
                  const real_t node = Dim == 3 ? plane[0][dy][dx] : field[dx + nd*dy];
                  value += shape[dx][qx]*node;
                  grad_x += deriv[dx][qx]*node;
                  if constexpr (Dim == 3) { grad_z += shape[dx][qx]*plane[1][dy][dx]; }
               }
               lines[0][dy][qx] = value;
               lines[1][dy][qx] = grad_x;
               if constexpr (Dim == 3) { lines[2][dy][qx] = grad_z; }
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(qy,y,nq)
         {
            MFEM_FOREACH_THREAD(qx,x,nq)
            {
               real_t value = 0, grad_x = 0, grad_y = 0, grad_z = 0;
               for (int dy = 0; dy < nd; ++dy)
               {
                  value += shape[dy][qy]*lines[0][dy][qx];
                  grad_x += shape[dy][qy]*lines[1][dy][qx];
                  grad_y += deriv[dy][qy]*lines[0][dy][qx];
                  if constexpr (Dim == 3) { grad_z += shape[dy][qy]*lines[2][dy][qx]; }
               }
               const int point = qx + nq*(qy + nq*qz);
               const real_t *tensor = metric + samples*entries*element + point;
               plane[0][qy][qx] = reaction[point + samples*element]*value;
               if constexpr (Dim == 2)
               {
                  plane[1][qy][qx] = tensor[0]*grad_x + tensor[samples]*grad_y;
                  plane[2][qy][qx] = tensor[samples]*grad_x + tensor[2*samples]*grad_y;
               }
               else
               {
                  plane[1][qy][qx] = tensor[0]*grad_x + tensor[samples]*grad_y +
                                     tensor[2*samples]*grad_z;
                  plane[2][qy][qx] = tensor[samples]*grad_x + tensor[3*samples]*grad_y +
                                     tensor[4*samples]*grad_z;
                  plane[3][qy][qx] = tensor[2*samples]*grad_x + tensor[4*samples]*grad_y +
                                     tensor[5*samples]*grad_z;
               }
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(dy,y,nd)
         {
            MFEM_FOREACH_THREAD(qx,x,nq)
            {
               real_t value = 0, flux_x = 0, flux_z = 0;
               for (int qy = 0; qy < nq; ++qy)
               {
                  value += shape[dy][qy]*plane[0][qy][qx] + deriv[dy][qy]*plane[2][qy][qx];
                  flux_x += shape[dy][qy]*plane[1][qy][qx];
                  if constexpr (Dim == 3) { flux_z += shape[dy][qy]*plane[3][qy][qx]; }
               }
               lines[0][dy][qx] = value;
               lines[1][dy][qx] = flux_x;
               if constexpr (Dim == 3) { lines[2][dy][qx] = flux_z; }
            }
         }
         MFEM_SYNC_THREAD;
         MFEM_FOREACH_THREAD(dy,y,nd)
         {
            MFEM_FOREACH_THREAD(dx,x,nd)
            {
               real_t value = 0, flux_z = 0;
               for (int qx = 0; qx < nq; ++qx)
               {
                  value += shape[dx][qx]*lines[0][dy][qx] + deriv[dx][qx]*lines[1][dy][qx];
                  if constexpr (Dim == 3) { flux_z += shape[dx][qx]*lines[2][dy][qx]; }
               }
               if constexpr (Dim == 2) { residual[dx + nd*dy] += value; }
               else
               {
                  for (int dz = 0; dz < nd; ++dz)
                  {
                     const int node = dx + nd*(dy + nd*dz);
                     const real_t sum = (qz ? result[node] : 0) +
                                        shape[dz][qz]*value + deriv[dz][qz]*flux_z;
                     if (qz+1 == slices) { residual[node] += sum; }
                     else { result[node] = sum; }
                  }
               }
            }
         }
         MFEM_SYNC_THREAD;
      }
   });
}

template <int Dim>
void DispatchDeviceApply(int dofs, int points, int ne, const DofToQuad &maps,
                         const Vector &diffusion, const Vector &mass,
                         const Vector &x, Vector &y)
{
   const int width = std::max(dofs, points);
   MFEM_VERIFY(width <= device_max_1d, "Unsupported fused diffusion-mass tile size.");
   const auto kernel = dofs == 5 && points == 5 ? DeviceApply<Dim,5,true> :
                       dofs == 7 && points == 7 ? DeviceApply<Dim,7,true> :
                       width <= 7 ? DeviceApply<Dim,7> :
                       width <= 10 ? DeviceApply<Dim,10> : DeviceApply<Dim,device_max_1d>;
   kernel(dofs, points, ne, maps, diffusion, mass, x, y);
}

template <int Dim, int MaxD, int MaxQ, bool Fixed = true>
inline void DeviceDiagonal(int dofs1D, int quad1D, int ne, const DofToQuad &maps,
                          const Vector &diffusion, const Vector &mass, Vector &diag)
{
   constexpr int entries = Dim * (Dim + 1) / 2;
   const int points = quad1D * quad1D * (Dim == 3 ? quad1D : 1);
   const int planes = ne * (Dim == 3 ? dofs1D : 1);
   const int width = dofs1D > quad1D ? dofs1D : quad1D;
   const auto basis = Reshape(maps.B.Read(), quad1D, dofs1D);
   const auto grad = Reshape(maps.G.Read(), quad1D, dofs1D);
   const real_t *tensors = diffusion.Read(), *weights = mass.Read();
   const auto diagonal = Reshape(diag.ReadWrite(), dofs1D, dofs1D, planes);

   mfem::forall_2D(planes, width, width, [=] MFEM_HOST_DEVICE (int plane)
   {
      const int nd = Fixed ? MaxD : dofs1D;
      const int nq = Fixed ? MaxQ : quad1D;
      const int element = Dim == 3 ? plane / nd : plane;
      const auto metric = Reshape(tensors + points*entries*element, points, entries);
      const real_t *reaction = weights + points*element;
      enum { BB, BG, GG };
      enum { Value, XX, XY, YY, XZ, YZ };
      MFEM_SHARED real_t products[3][MaxQ][MaxD];
      MFEM_SHARED real_t after_z[Dim == 3 ? 6 : 4][MaxQ][MaxQ];
      MFEM_SHARED real_t after_y[3][MaxD][MaxQ];

      MFEM_FOREACH_THREAD_DIRECT(dof, y, nd)
      {
         MFEM_FOREACH_THREAD_DIRECT(quad, x, nq)
         {
            const real_t value = basis(quad, dof), deriv = grad(quad, dof);
            products[BB][quad][dof] = value * value;
            products[BG][quad][dof] = value * deriv;
            products[GG][quad][dof] = deriv * deriv;
         }
      }
      if constexpr (Dim == 3) { MFEM_SYNC_THREAD; }

      MFEM_FOREACH_THREAD_DIRECT(qy, y, nq)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, nq)
         {
            const int point_xy = qx + nq * qy;
            if constexpr (Dim == 2)
            {
               after_z[Value][qy][qx] = reaction[point_xy];
               after_z[XX][qy][qx] = metric(point_xy, 0);
               after_z[XY][qy][qx] = metric(point_xy, 1);
               after_z[YY][qy][qx] = metric(point_xy, 2);
            }
            else
            {
               const int dz = plane % nd;
               real_t value = 0, xx = 0, xy = 0, yy = 0, xz = 0, yz = 0;
               for (int qz = 0; qz < nq; ++qz)
               {
                  const int point = point_xy + nq * nq * qz;
                  const real_t bb = products[BB][qz][dz];
                  const real_t bg = products[BG][qz][dz];
                  const real_t gg = products[GG][qz][dz];
                  value += bb * reaction[point] + gg * metric(point, 5);
                  xx += bb * metric(point, 0);
                  xy += bb * metric(point, 1);
                  xz += bg * metric(point, 2);
                  yy += bb * metric(point, 3);
                  yz += bg * metric(point, 4);
               }
               after_z[Value][qy][qx] = value;
               after_z[XX][qy][qx] = xx;
               after_z[XY][qy][qx] = xy;
               after_z[YY][qy][qx] = yy;
               after_z[XZ][qy][qx] = xz;
               after_z[YZ][qy][qx] = yz;
            }
         }
      }
      MFEM_SYNC_THREAD;

      MFEM_FOREACH_THREAD_DIRECT(dy, y, nd)
      {
         MFEM_FOREACH_THREAD_DIRECT(qx, x, nq)
         {
            real_t value = 0, mixed = 0, deriv = 0;
            for (int qy = 0; qy < nq; ++qy)
            {
               const real_t bb = products[BB][qy][dy];
               const real_t bg = products[BG][qy][dy];
               const real_t gg = products[GG][qy][dy];
               value += bb * after_z[Value][qy][qx] + gg * after_z[YY][qy][qx];
               mixed += bg * after_z[XY][qy][qx];
               deriv += bb * after_z[XX][qy][qx];
               if constexpr (Dim == 3)
               {
                  value += 2 * bg * after_z[YZ][qy][qx];
                  mixed += bb * after_z[XZ][qy][qx];
               }
            }
            after_y[BB][dy][qx] = value;
            after_y[BG][dy][qx] = 2 * mixed;
            after_y[GG][dy][qx] = deriv;
         }
      }
      MFEM_SYNC_THREAD;

      MFEM_FOREACH_THREAD_DIRECT(dy, y, nd)
      {
         MFEM_FOREACH_THREAD_DIRECT(dx, x, nd)
         {
            real_t sum = 0;
            for (int qx = 0; qx < nq; ++qx)
            {
               sum += products[BB][qx][dx] * after_y[BB][dy][qx]
                      + products[BG][qx][dx] * after_y[BG][dy][qx]
                      + products[GG][qx][dx] * after_y[GG][dy][qx];
            }
            diagonal(dx, dy, plane) += sum;
         }
      }
   });
}

template <int Dim>
inline void DispatchDeviceDiagonal(int dofs1D, int quad1D, int ne,
                                   const DofToQuad &maps, const Vector &diffusion,
                                   const Vector &mass, Vector &diag)
{
   auto add = DeviceDiagonal<Dim, device_max_1d, device_max_1d, false>;
   if (dofs1D <= 8 && quad1D <= 8) { add = DeviceDiagonal<Dim, 8, 8, false>; }
   if (dofs1D == 5 && quad1D == 5) { add = DeviceDiagonal<Dim, 5, 5>; }
   if (dofs1D == 5 && quad1D == 6) { add = DeviceDiagonal<Dim, 5, 6>; }
   if (dofs1D == 7 && quad1D == 7) { add = DeviceDiagonal<Dim, 7, 7>; }
   if (dofs1D == 7 && quad1D == 8) { add = DeviceDiagonal<Dim, 7, 8>; }
   add(dofs1D, quad1D, ne, maps, diffusion, mass, diag);
}

}

inline void PADiffusionMassApply(int dim, int dofs1D, int quad1D, int ne,
                                 const DofToQuad &maps, const Vector &diffusion,
                                 const Vector &mass, const Vector &x, Vector &y)
{
   if (ne == 0) { return; }
   MFEM_VERIFY((dim == 2 || dim == 3) && ne > 0 && dofs1D > 0 && quad1D > 0,
               "Invalid tensor diffusion-mass dimensions.");
   int element_dofs = 1, element_points = 1;
   for (int axis = 0; axis < dim; ++axis)
   {
      MFEM_VERIFY(element_dofs <= x.Size() / ne / dofs1D &&
                  element_points <= mass.Size() / ne / quad1D,
                  "Invalid diffusion-mass input or quadrature vector size.");
      element_dofs *= dofs1D;
      element_points *= quad1D;
   }
   MFEM_VERIFY(element_dofs <= y.Size() / ne &&
               element_points <= diffusion.Size() / ne / (dim * (dim + 1) / 2),
               "Invalid diffusion-mass output or metric vector size.");
   const int map_size = dofs1D * quad1D;
   MFEM_VERIFY(maps.B.Size() >= map_size && maps.Bt.Size() >= map_size &&
               maps.G.Size() >= map_size && maps.Gt.Size() >= map_size,
               "Invalid tensor basis map size.");
   const diffusion_mass::Basis basis = {maps.B.HostRead(), maps.G.HostRead(),
                                        maps.Bt.HostRead(), maps.Gt.HostRead()};
   const auto dispatch = dim == 2 ? diffusion_mass::Dispatch<2> :
                         diffusion_mass::Dispatch<3>;
   dispatch(dofs1D, quad1D, ne, element_dofs, element_points, basis,
            diffusion.HostRead(), mass.HostRead(), x.HostRead(), y.HostReadWrite());
}

inline void PADiffusionMassDeviceDiagonal(int dim, int dofs1D, int quad1D,
                                          int ne, const DofToQuad &maps,
                                          const Vector &diffusion,
                                          const Vector &mass, Vector &diag)
{
   if (ne == 0) { return; }
   MFEM_VERIFY(ne > 0 && (dim == 2 || dim == 3),
               "Expected scalar diffusion-mass data on quads or hexes.");
   MFEM_VERIFY(dofs1D > 0 && dofs1D <= diffusion_mass::device_max_1d &&
               quad1D > 0 && quad1D <= diffusion_mass::device_max_1d,
               "Diffusion-mass device diagonal requires 1 <= D1D, Q1D <= "
               << diffusion_mass::device_max_1d);
   const int map_size = dofs1D * quad1D;
   MFEM_VERIFY(maps.B.Size() == map_size && maps.G.Size() == map_size,
               "Expected scalar 1D tensor basis and derivative maps.");
   const long long points = 1LL * ne * quad1D * quad1D * (dim == 3 ? quad1D : 1);
   const long long dofs = 1LL * ne * dofs1D * dofs1D * (dim == 3 ? dofs1D : 1);
   MFEM_VERIFY(mass.Size() == points && diffusion.Size() == points * (dim == 3 ? 6 : 3) &&
               diag.Size() == dofs, "Invalid packed diffusion-mass diagonal data sizes.");

   const auto add = dim == 2 ? diffusion_mass::DispatchDeviceDiagonal<2> :
                    diffusion_mass::DispatchDeviceDiagonal<3>;
   add(dofs1D, quad1D, ne, maps, diffusion, mass, diag);
}

}

#endif
