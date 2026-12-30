// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org/.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#include "analyticsurf.hpp"
#include "../../general/forall.hpp"

#include <algorithm>
#include <utility>

namespace mfem
{

CompositeSurfaceTransformation::CompositeSurfaceTransformation
(const Array<AnalyticSurface *> &surf, Array<int> dof_surface,
 int vector_dim, Ordering::Type ordering)
   : surfaces(surf), dof_to_surface(std::move(dof_surface)), vdim(vector_dim)
{
   MFEM_VERIFY(vdim > 0, "invalid vector dimension");
   MFEM_VERIFY(ordering == Ordering::byNODES,
               "CompositeSurfaceTransformation requires Ordering::byNODES.");
   for (int i = 0; i < dof_to_surface.Size(); i++)
   {
      MFEM_VERIFY(dof_to_surface[i] >= -1 &&
                  dof_to_surface[i] < surfaces.Size(),
                  "Invalid analytic surface index.");
      if (dof_to_surface[i] >= 0) { surface_dofs.Append(i); }
   }
}

const AnalyticSurface *CompositeSurfaceTransformation::GetSurface(int dof_id) const
{
   if (surfaces.Size() == 0)       { return nullptr; }
   if (dof_to_surface[dof_id] < 0) { return nullptr; }

   return surfaces[dof_to_surface[dof_id]];
}

void CompositeSurfaceTransformation::AssembleMapJacobian(const Vector &t,
                                                         int dim, Vector &jac) const
{
   const int ndof = dof_to_surface.Size();
   const int nsurf_dof = surface_dofs.Size();
   MFEM_VERIFY(t.Size() == dim * ndof, "invalid parametric state size");
   jac.SetSize(dim * dim * nsurf_dof, Device::GetMemoryType());
   jac.UseDevice(true);
   if (nsurf_dof == 0) { return; }
   real_t *J = jac.HostWrite();
   std::fill(J, J + jac.Size(), 0.0);

   const real_t *T = t.HostRead();
   const int *SDOF = surface_dofs.HostRead();
   for (int s = 0; s < nsurf_dof; s++)
   {
      const int i = SDOF[s];
      const AnalyticSurface *surface = GetSurface(i);
      MFEM_ASSERT(surface, "invalid analytic surface dof");

      real_t param[3] = { 0.0, 0.0, 0.0 };
      for (int d = 0; d < dim; d++) { param[d] = T[i + d * ndof]; }

      DenseMatrix deriv;
      surface->Deriv_1(param, deriv);
      const int nparam = surface->NumParams();
      MFEM_VERIFY(deriv.Height() == dim && nparam <= dim,
                  "invalid analytic surface derivative");
      for (int c = 0; c < dim; c++)
      {
         for (int a = 0; a < nparam; a++)
         {
            J[s + nsurf_dof * (c + dim * a)] = deriv(c, a);
         }
      }
   }
}

void CompositeSurfaceTransformation::AssembleMapHessian(const Vector &t,
                                                        int dim) const
{
   const int ndof = dof_to_surface.Size();
   const int nsurf_dof = surface_dofs.Size();
   MFEM_VERIFY(t.Size() == dim * ndof, "invalid parametric state size");
   map_hess.SetSize(dim * dim * dim * nsurf_dof, Device::GetMemoryType());
   map_hess.UseDevice(true);
   if (nsurf_dof == 0) { return; }
   real_t *H = map_hess.HostWrite();
   std::fill(H, H + map_hess.Size(), 0.0);

   const real_t *T = t.HostRead();
   const int *SDOF = surface_dofs.HostRead();
   for (int s = 0; s < nsurf_dof; s++)
   {
      const int i = SDOF[s];
      const AnalyticSurface *surface = GetSurface(i);
      MFEM_ASSERT(surface, "invalid analytic surface dof");

      real_t param[3] = { 0.0, 0.0, 0.0 };
      for (int d = 0; d < dim; d++) { param[d] = T[i + d * ndof]; }

      DenseTensor deriv;
      surface->Deriv_2(param, deriv);
      const int nparam = surface->NumParams();
      MFEM_VERIFY(deriv.SizeI() == dim && deriv.SizeJ() == nparam &&
                  deriv.SizeK() == nparam && nparam <= dim,
                  "invalid analytic surface second derivative");
      for (int c = 0; c < dim; c++)
      {
         for (int a = 0; a < nparam; a++)
         {
            for (int b = 0; b < nparam; b++)
            {
               H[s + nsurf_dof * (c + dim * (a + dim * b))] = deriv(c, a, b);
            }
         }
      }
   }
}

void CompositeSurfaceTransformation::ConvertPhysCoordToParam(
   const Vector &coord_x, Vector &coord_t)
{
   coord_t = coord_x;
   coord_x.HostRead();
   coord_t.HostReadWrite();
   for (int s = 0; s < surfaces.Size(); s++)
   {
      surfaces[s]->ConvertPhysCoordToParam(coord_x, coord_t,
                                           dof_to_surface, s);
   }
}

void CompositeSurfaceTransformation::ConvertParamCoordToPhys(
   const Vector &coord_t, Vector &coord_x) const
{
   coord_x = coord_t;
   coord_t.HostRead();
   coord_x.HostReadWrite();
   for (int s = 0; s < surfaces.Size(); s++)
   {
      surfaces[s]->ConvertParamCoordToPhys(coord_t, coord_x,
                                           dof_to_surface, s);
   }
}

void CompositeSurfaceTransformation::PushForwardTangent(const Vector &t,
                                                        const Vector &dt,
                                                        Vector &dx) const
{
   MFEM_VERIFY(t.Size() == dt.Size(), "incompatible state and direction");
   MFEM_VERIFY(t.Size() == vdim * dof_to_surface.Size(),
               "invalid parametric state size");

   AssembleMapJacobian(t, vdim, map_jac);

   ApplyMapJacobian(dt, dx, vdim);
}

void CompositeSurfaceTransformation::ApplyMapJacobian(const Vector &dt,
                                                      Vector &dx, int dim) const
{
   const int ndof = dof_to_surface.Size();
   const int nsurf_dof = surface_dofs.Size();
   dx.SetSize(dt.Size(), Device::GetMemoryType());
   dx.UseDevice(true);
   dx = dt;
   if (nsurf_dof == 0) { return; }
   const real_t *J = map_jac.Read();
   const int *SDOF = surface_dofs.Read();
   const real_t *DT = dt.Read();
   real_t *DX = dx.Write();

   mfem::forall(nsurf_dof, [=] MFEM_HOST_DEVICE (int s)
   {
      const int i = SDOF[s];
      for (int c = 0; c < dim; c++)
      {
         real_t value = 0.0;
         for (int a = 0; a < dim; a++)
         {
            value += J[s + nsurf_dof * (c + dim * a)] * DT[i + a * ndof];
         }
         DX[i + c * ndof] = value;
      }
   });
}

void CompositeSurfaceTransformation::PullBackDual(const Vector &t,
                                                  const Vector &rx,
                                                  Vector &rt) const
{
   MFEM_VERIFY(t.Size() == rx.Size(), "incompatible state and dual vector");
   MFEM_VERIFY(t.Size() == vdim * dof_to_surface.Size(),
               "invalid parametric state size");

   const int ndof = dof_to_surface.Size();
   const int nsurf_dof = surface_dofs.Size();
   AssembleMapJacobian(t, vdim, map_jac_work);

   rt.SetSize(t.Size(), Device::GetMemoryType());
   rt.UseDevice(true);
   rt = rx;
   if (nsurf_dof == 0) { return; }
   const real_t *J = map_jac_work.Read();
   const int *SDOF = surface_dofs.Read();
   const real_t *RX = rx.Read();
   real_t *RT = rt.Write();

   mfem::forall(nsurf_dof, [=] MFEM_HOST_DEVICE (int s)
   {
      const int i = SDOF[s];
      for (int a = 0; a < vdim; a++)
      {
         real_t value = 0.0;
         for (int c = 0; c < vdim; c++)
         {
            value += J[s + nsurf_dof * (c + vdim * a)] * RX[i + c * ndof];
         }
         RT[i + a * ndof] = value;
      }
   });
}

void CompositeSurfaceTransformation::CacheEvalPoint(const Vector &t) const
{
   MFEM_VERIFY(t.Size() == vdim * dof_to_surface.Size(),
               "invalid parametric state size");

   AssembleMapJacobian(t, vdim, map_jac);
   AssembleMapHessian(t, vdim);
   ParametricStateTransformation::CacheEvalPoint(t);
}

void CompositeSurfaceTransformation::PushForwardTangentAtEvalPoint(
   const Vector &dt, Vector &dx) const
{
   MFEM_VERIFY(eval_point && dt.Size() == vdim * dof_to_surface.Size(),
               "incompatible state and direction");

   ApplyMapJacobian(dt, dx, vdim);
}

void CompositeSurfaceTransformation::PullBackHessianAction(
   const Vector &t, const Vector &rx, const Vector &dt,
   const Vector &hx_dx, Vector &rt) const
{
   MFEM_VERIFY(t.Size() == rx.Size() && t.Size() == dt.Size() &&
               t.Size() == hx_dx.Size(),
               "incompatible gradient action vectors");
   MFEM_VERIFY(t.Size() == vdim * dof_to_surface.Size(),
               "invalid parametric state size");

   AssembleMapJacobian(t, vdim, map_jac);
   AssembleMapHessian(t, vdim);

   ApplyMapHessianAction(rx, dt, hx_dx, rt, vdim);
}

void CompositeSurfaceTransformation::ApplyMapHessianAction(
   const Vector &rx, const Vector &dt, const Vector &hx_dx, Vector &rt,
   int dim) const
{
   const int ndof = dof_to_surface.Size();
   const int nsurf_dof = surface_dofs.Size();
   rt.SetSize(rx.Size(), Device::GetMemoryType());
   rt.UseDevice(true);
   rt = hx_dx;
   if (nsurf_dof == 0) { return; }
   const real_t *J = map_jac.Read();
   const real_t *H = map_hess.Read();
   const int *SDOF = surface_dofs.Read();
   const real_t *RX = rx.Read();
   const real_t *DT = dt.Read();
   const real_t *HX_DX = hx_dx.Read();
   real_t *RT = rt.Write();

   mfem::forall(nsurf_dof, [=] MFEM_HOST_DEVICE (int s)
   {
      const int i = SDOF[s];
      for (int a = 0; a < dim; a++)
      {
         real_t value = 0.0;
         for (int c = 0; c < dim; c++)
         {
            value += J[s + nsurf_dof * (c + dim * a)] * HX_DX[i + c * ndof];
            for (int b = 0; b < dim; b++)
            {
               value += RX[i + c * ndof] *
                        H[s + nsurf_dof * (c + dim * (a + dim * b))] *
                        DT[i + b * ndof];
            }
         }
         RT[i + a * ndof] = value;
      }
   });
}

void CompositeSurfaceTransformation::PullBackHessianActionAtEvalPoint(
   const Vector &rx, const Vector &dt, const Vector &hx_dx, Vector &rt) const
{
   const int ndof = dof_to_surface.Size();
   MFEM_VERIFY(eval_point && rx.Size() == vdim * ndof &&
               dt.Size() == rx.Size() && hx_dx.Size() == rx.Size(),
               "incompatible gradient action vectors");

   ApplyMapHessianAction(rx, dt, hx_dx, rt, vdim);
}

void Analytic2DCurve::ConvertPhysCoordToParam(const Vector &coord_x,
                                              Vector &coord_t,
                                              const Array<int> &dof_to_surface,
                                              int surface_id)
{
   const int ndof = coord_x.Size() / 2;
   real_t t;
   dists.SetSize(ndof);
   dists = 0.0;
   dists.HostReadWrite();
   for (int i = 0; i < ndof; i++)
   {
      if (dof_to_surface[i] == surface_id)
      {
         t_of_xy(coord_x(i), coord_x(ndof + i), dists(i), t);
         coord_t(i)        = t;
         coord_t(ndof + i) = 0.0;
      }
   }
}

void Analytic2DCurve::ConvertParamCoordToPhys(const Vector &coord_t,
                                              Vector &coord_x,
                                              const Array<int> &dof_to_surface,
                                              int surface_id) const
{
   const int ndof = coord_x.Size() / 2;
   if (dists.Size() == 0)
   {
      // No previous physical-to-parametric conversion: start on the curve.
      dists.SetSize(ndof);
      dists = 0.0;
   }
   MFEM_ASSERT(dists.Size() == ndof, "displacement size != node count.");
   dists.HostRead();
   real_t x, y;
   for (int i = 0; i < ndof; i++)
   {
      if (dof_to_surface[i] == surface_id)
      {
         xy_of_t(coord_t(i), dists(i), x, y);
         coord_x(i)        = x;
         coord_x(ndof + i) = y;
      }
   }
}

void Analytic2DCurve::Deriv_1(const real_t *param, DenseMatrix &deriv) const
{
   deriv.SetSize(2, 1);
   deriv(0, 0) = dx_dt(param[0]);
   deriv(1, 0) = dy_dt(param[0]);
}

void Analytic2DCurve::Deriv_2(const real_t *param, DenseTensor &deriv) const
{
   deriv.SetSize(2, 1, 1);
   deriv(0, 0, 0) = dx_dtdt(param[0]);
   deriv(1, 0, 0) = dy_dtdt(param[0]);
}

void Analytic3DCurve::ConvertPhysCoordToParam(const Vector &coord_x,
                                              Vector &coord_t,
                                              const Array<int> &dof_to_surface,
                                              int surface_id)
{
   const int ndof = coord_x.Size() / 3;
   real_t t;
   dists.SetSize(2 * ndof);
   dists = 0.0;
   dists.HostReadWrite();
   for (int i = 0; i < ndof; i++)
   {
      if (dof_to_surface[i] == surface_id)
      {
         t_of_xyz(coord_x(i), coord_x(ndof + i), coord_x(2 * ndof + i),
                  dists(i), dists(ndof + i), t);
         coord_t(i)            = t;
         coord_t(ndof + i)     = 0.0;
         coord_t(2 * ndof + i) = 0.0;
      }
   }
}

void Analytic3DCurve::ConvertParamCoordToPhys(const Vector &coord_t,
                                              Vector &coord_x,
                                              const Array<int> &dof_to_surface,
                                              int surface_id) const
{
   const int ndof = coord_x.Size() / 3;
   if (dists.Size() == 0)
   {
      // No previous physical-to-parametric conversion: start on the curve.
      dists.SetSize(2 * ndof);
      dists = 0.0;
   }
   MFEM_ASSERT(dists.Size() == 2 * ndof, "displacement size != node count.");
   dists.HostRead();
   real_t x, y, z;
   for (int i = 0; i < ndof; i++)
   {
      if (dof_to_surface[i] == surface_id)
      {
         xyz_of_t(coord_t(i), dists(i), dists(ndof + i),
                  x, y, z);
         coord_x(i)            = x;
         coord_x(ndof + i)     = y;
         coord_x(2 * ndof + i) = z;
      }
   }
}

void Analytic3DCurve::Deriv_1(const real_t *param, DenseMatrix &deriv) const
{
   deriv.SetSize(3, 1);
   deriv(0, 0) = dx_dt(param[0]);
   deriv(1, 0) = dy_dt(param[0]);
   deriv(2, 0) = dz_dt(param[0]);
}

void Analytic3DCurve::Deriv_2(const real_t *param, DenseTensor &deriv) const
{
   deriv.SetSize(3, 1, 1);
   deriv(0, 0, 0) = dx_dtdt(param[0]);
   deriv(1, 0, 0) = dy_dtdt(param[0]);
   deriv(2, 0, 0) = dz_dtdt(param[0]);
}

void Analytic3DSurface::ConvertPhysCoordToParam(const Vector &coord_x,
                                                Vector &coord_t,
                                                const Array<int> &dof_to_surface,
                                                int surface_id)
{
   const int ndof = coord_x.Size() / 3;
   real_t u, v;
   dists.SetSize(ndof);
   dists = 0.0;
   dists.HostReadWrite();
   for (int i = 0; i < ndof; i++)
   {
      if (dof_to_surface[i] == surface_id)
      {
         uv_of_xyz(coord_x(i), coord_x(ndof + i), coord_x(2 * ndof + i),
                   dists(i), u, v);
         coord_t(i)            = u;
         coord_t(ndof + i)     = v;
         coord_t(2 * ndof + i) = 0.0;
      }
   }
}

void Analytic3DSurface::ConvertParamCoordToPhys(const Vector &coord_t,
                                                Vector &coord_x,
                                                const Array<int> &dof_to_surface,
                                                int surface_id) const
{
   const int ndof = coord_x.Size() / 3;
   if (dists.Size() == 0)
   {
      // No previous physical-to-parametric conversion: start on the surface.
      dists.SetSize(ndof);
      dists = 0.0;
   }
   MFEM_ASSERT(dists.Size() == ndof, "displacement size != node count.");
   dists.HostRead();
   real_t x, y, z;
   for (int i = 0; i < ndof; i++)
   {
      if (dof_to_surface[i] == surface_id)
      {
         xyz_of_uv(coord_t(i), coord_t(ndof + i), dists(i), x, y, z);
         coord_x(i)            = x;
         coord_x(ndof + i)     = y;
         coord_x(2 * ndof + i) = z;
      }
   }
}

void Analytic3DSurface::Deriv_1(const real_t *param, DenseMatrix &deriv) const
{
   deriv.SetSize(3, 2);
   deriv(0, 0) = dx_du(param[0], param[1]);
   deriv(1, 0) = dy_du(param[0], param[1]);
   deriv(2, 0) = dz_du(param[0], param[1]);
   deriv(0, 1) = dx_dv(param[0], param[1]);
   deriv(1, 1) = dy_dv(param[0], param[1]);
   deriv(2, 1) = dz_dv(param[0], param[1]);
}

void Analytic3DSurface::Deriv_2(const real_t *param, DenseTensor &deriv) const
{
   deriv.SetSize(3, 2, 2);
   deriv(0, 0, 0) = dx_dudu(param[0], param[1]);
   deriv(1, 0, 0) = dy_dudu(param[0], param[1]);
   deriv(2, 0, 0) = dz_dudu(param[0], param[1]);
   deriv(0, 0, 1) = dx_dudv(param[0], param[1]);
   deriv(1, 0, 1) = dy_dudv(param[0], param[1]);
   deriv(2, 0, 1) = dz_dudv(param[0], param[1]);
   deriv(0, 1, 0) = deriv(0, 0, 1);
   deriv(1, 1, 0) = deriv(1, 0, 1);
   deriv(2, 1, 0) = deriv(2, 0, 1);
   deriv(0, 1, 1) = dx_dvdv(param[0], param[1]);
   deriv(1, 1, 1) = dy_dvdv(param[0], param[1]);
   deriv(2, 1, 1) = dz_dvdv(param[0], param[1]);
}

} // namespace mfem
