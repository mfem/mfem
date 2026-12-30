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

#ifndef MFEM_ANALYTICSURF
#define MFEM_ANALYTICSURF

#include "../nonlinearform.hpp"

namespace mfem
{

/// Abstract analytic curve or surface used to constrain mesh nodes.
class AnalyticSurface
{
protected:
   friend class CompositeSurfaceTransformation;

   /// Per-node normal displacement from the analytic surface.
   /// This displacement is preserved by the physical-to-parametric-to-physical
   /// conversion: x -> (t, dists) -> x.
   /// It is simply added back during conversion and omitted from parametric
   /// derivatives, which is an approximation when it would affect the map.
   mutable Vector dists;

public:
   virtual ~AnalyticSurface() = default;

   /// Go from physical to parametric coordinates on the whole mesh.
   /// If the point is not on the curve, computes its offset.
   /// 2D curve: (x, y)    -> t.
   /// 3D curve: (x, y, z) -> t.
   /// 3D surf:  (x, y, z) -> (u, v).
   virtual void ConvertPhysCoordToParam(const Vector &coord_x,
                                        Vector &coord_t,
                                        const Array<int> &dof_to_surface,
                                        int surface_id) = 0;

   /// Go from parametric to physical coordinates on the whole mesh:
   /// 2D curve: t      -> (x, y).
   /// 3D curve: t      -> (x, y, z).
   /// 3D surf:  (u, v) -> (x, y, z).
   virtual void ConvertParamCoordToPhys(const Vector &coord_t,
                                        Vector &coord_x,
                                        const Array<int> &dof_to_surface,
                                        int surface_id) const = 0;

   /// Number of free parameters stored for each constrained node.
   virtual int NumParams() const = 0;

   /// First derivatives at a point:
   /// 2D curve:  t     -> (dx/dt, dy/dt).
   /// 3D curve:  t     -> (dx/dt, dy/dt, dz/dt).
   /// 3D surf:  (u, v) -> (dx/du, dy/du, dz/du, dx/dv, dy/dv, dz/dv).
   virtual void Deriv_1(const real_t *param, DenseMatrix &deriv) const = 0;

   /// Second derivatives at a point:
   /// 2D curve:  t     -> (dx_dtdt, dy_dtdt).
   /// 3D curve:  t     -> (dx_dtdt, dy_dtdt, dz_dtdt).
   /// 3D surf:  (u, v) -> (dx/dudu, dx/dudv, dx/dvdv, ...).
   virtual void Deriv_2(const real_t *param, DenseTensor &deriv) const = 0;
};

/// Mesh-wide parametric transformation composed from analytic surfaces.
class CompositeSurfaceTransformation : public ParametricStateTransformation
{
protected:
   /// Non-owning surface pointers; the pointed-to objects must outlive this.
   Array<AnalyticSurface *> surfaces;
   Array<int> dof_to_surface;
   /// Local dofs constrained by an analytic surface.
   Array<int> surface_dofs;
   /// Used for caching gradients and jacobians - reused during the
   /// action of the Hessian during the linear solve in Newton.
   mutable Vector map_jac, map_hess;
   /// Reusable Jacobian scratch space for explicit-state dual pullbacks - used
   /// during line search, where the state changes often.
   mutable Vector map_jac_work;
   const int vdim;

   /// Assemble the nodal Jacobian dx/dt = DPhi(t) for all surface dofs.
   void AssembleMapJacobian(const Vector &t, int dim, Vector &jac) const;

   /// Assemble the nodal Hessian D2Phi(t) for all surface dofs.
   void AssembleMapHessian(const Vector &t, int dim) const;

   /// Apply the cached nodal Jacobian DPhi(t) to a tangent vector.
   void ApplyMapJacobian(const Vector &dt, Vector &dx, int dim) const;

   /// Apply the cached pullback Hessian action to a tangent vector.
   void ApplyMapHessianAction(const Vector &rx, const Vector &dt,
                              const Vector &hx_dx, Vector &rt,
                              int dim) const;

public:
   /// Construct a mesh-wide transformation from all surfaces and their nodes.
   CompositeSurfaceTransformation(const Array<AnalyticSurface *> &surf,
                                  Array<int> dof_surface,
                                  int vector_dim,
                                  Ordering::Type ordering);

   /// Surface corresponding to dof_id.
   const AnalyticSurface *GetSurface(int dof_id) const;

   /// Convert a physical nodal state to its parametric representation.
   void ConvertPhysCoordToParam(const Vector &coord_x,
                                Vector &coord_t);

   /// Convert a parametric nodal state to its physical representation.
   void ConvertParamCoordToPhys(const Vector &coord_t,
                                Vector &coord_x) const;

   /// Transform a parametric nodal state to its physical state.
   void TransformState(const Vector &t, Vector &x) const override
   { ConvertParamCoordToPhys(t, x); }

   /// Transform a physical nodal state to its parametric state.
   void InverseTransformState(const Vector &x, Vector &t) override
   { ConvertPhysCoordToParam(x, t); }

   /// Push forward a nodal tangent at the parametric state @a t.
   void PushForwardTangent(const Vector &t, const Vector &dt,
                           Vector &dx) const override;

   /// Pull back a nodal physical dual vector at the parametric state @a t.
   void PullBackDual(const Vector &t, const Vector &rx,
                     Vector &rt) const override;

   /// Cache nodal map derivatives evaluated at the parametric state @a t.
   void CacheEvalPoint(const Vector &t) const override;

   /// Push forward a nodal tangent at the cached evaluation point.
   void PushForwardTangentAtEvalPoint(const Vector &dt,
                                      Vector &dx) const override;

   /// Pull back a nodal Hessian action at the cached evaluation point.
   void PullBackHessianActionAtEvalPoint(
      const Vector &rx, const Vector &dt, const Vector &hx_dx,
      Vector &rt) const override;

   /// Pull back a nodal Hessian action at the parametric state @a t.
   void PullBackHessianAction(const Vector &t, const Vector &rx,
                              const Vector &dt, const Vector &hx_dx,
                              Vector &rt) const override;
};

/// Base class for analytic curves embedded in two dimensions.
/// The mesh-wide conversion methods assume Ordering::byNODES.
class Analytic2DCurve : public AnalyticSurface
{
public:
   /// (x, y) -> t on the whole curve.
   void ConvertPhysCoordToParam(const Vector &coord_x,
                                Vector &coord_t,
                                const Array<int> &dof_to_surface,
                                int surface_id) override;

   /// t -> (x, y) on the whole curve.
   void ConvertParamCoordToPhys(const Vector &coord_t,
                                Vector &coord_x,
                                const Array<int> &dof_to_surface,
                                int surface_id) const override;

   int NumParams() const override { return 1; }

   /// t -> (dx_dt, dy_dt).
   void Deriv_1(const real_t *param, DenseMatrix &deriv) const override;

   /// t -> (dx_dtdt, dy_dtdt).
   void Deriv_2(const real_t *param, DenseTensor &deriv) const override;

   virtual void t_of_xy(real_t x, real_t y,
                        real_t &dist, real_t &t) const = 0;
   virtual void xy_of_t(real_t t, real_t dist,
                        real_t &x, real_t &y) const = 0;

   virtual real_t dx_dt(real_t t) const = 0;
   virtual real_t dy_dt(real_t t) const = 0;

   virtual real_t dx_dtdt(real_t t) const = 0;
   virtual real_t dy_dtdt(real_t t) const = 0;
};

/// Base class for analytic curves embedded in three dimensions.
/// The mesh-wide conversion methods assume Ordering::byNODES.
class Analytic3DCurve : public AnalyticSurface
{
public:
   /// (x,y,z) -> t on the whole curve.
   void ConvertPhysCoordToParam(const Vector &coord_x,
                                Vector &coord_t,
                                const Array<int> &dof_to_surface,
                                int surface_id) override;

   /// t -> (x,y,z) on the whole curve.
   void ConvertParamCoordToPhys(const Vector &coord_t,
                                Vector &coord_x,
                                const Array<int> &dof_to_surface,
                                int surface_id) const override;

   int NumParams() const override { return 1; }

   /// t -> (dx_dt, dy_dt, dz_dt).
   void Deriv_1(const real_t *param, DenseMatrix &deriv) const override;

   /// t -> (dx_dtdt, dy_dtdt, dz_dtdt).
   void Deriv_2(const real_t *param, DenseTensor &deriv) const override;

   virtual void t_of_xyz(real_t x, real_t y, real_t z,
                         real_t &dist1, real_t &dist2, real_t &t) const = 0;
   virtual void xyz_of_t(real_t t, real_t dist1, real_t dist2,
                         real_t &x, real_t &y, real_t &z) const = 0;

   virtual real_t dx_dt(real_t t) const = 0;
   virtual real_t dy_dt(real_t t) const = 0;
   virtual real_t dz_dt(real_t t) const = 0;

   virtual real_t dx_dtdt(real_t t) const = 0;
   virtual real_t dy_dtdt(real_t t) const = 0;
   virtual real_t dz_dtdt(real_t t) const = 0;
};

/// Base class for analytic surfaces embedded in three dimensions.
/// The mesh-wide conversion methods assume Ordering::byNODES.
class Analytic3DSurface : public AnalyticSurface
{
public:
   /// (x,y,z) -> (u,v) on whole surface.
   void ConvertPhysCoordToParam(const Vector &coord_x,
                                Vector &coord_t,
                                const Array<int> &dof_to_surface,
                                int surface_id) override;

   /// (u,v) -> (x,y,z) on whole surface.
   void ConvertParamCoordToPhys(const Vector &coord_t,
                                Vector &coord_x,
                                const Array<int> &dof_to_surface,
                                int surface_id) const override;

   int NumParams() const override { return 2; }

   /// (u,v) -> (dx_du, dx_dv
   ///           dy_du, dy_dv,
   ///           dz_du, dz_dv)
   void Deriv_1(const real_t *param, DenseMatrix &deriv) const override;

   /// (u,v) -> ( (dx_dudu, dx_dudv    (dx_dudv, dx_dvdv,
   ///             dy_dudu, dy_dudv,    dy_dudv, dy_dvdv,
   ///             dz_dudu, dz_dudv),   dz_dudv, dz_dvdv) )
   void Deriv_2(const real_t *param, DenseTensor &deriv) const override;

   virtual void uv_of_xyz(real_t x, real_t y, real_t z,
                          real_t &dist, real_t &u, real_t &v) const = 0;
   virtual void xyz_of_uv(real_t u, real_t v, real_t dist,
                          real_t &x, real_t &y, real_t &z) const = 0;

   virtual real_t dx_du(real_t u, real_t v) const = 0;
   virtual real_t dy_du(real_t u, real_t v) const = 0;
   virtual real_t dz_du(real_t u, real_t v) const = 0;
   virtual real_t dx_dv(real_t u, real_t v) const = 0;
   virtual real_t dy_dv(real_t u, real_t v) const = 0;
   virtual real_t dz_dv(real_t u, real_t v) const = 0;

   virtual real_t dx_dudu(real_t u, real_t v) const = 0;
   virtual real_t dy_dudu(real_t u, real_t v) const = 0;
   virtual real_t dz_dudu(real_t u, real_t v) const = 0;
   virtual real_t dx_dudv(real_t u, real_t v) const = 0;
   virtual real_t dy_dudv(real_t u, real_t v) const = 0;
   virtual real_t dz_dudv(real_t u, real_t v) const = 0;
   virtual real_t dx_dvdv(real_t u, real_t v) const = 0;
   virtual real_t dy_dvdv(real_t u, real_t v) const = 0;
   virtual real_t dz_dvdv(real_t u, real_t v) const = 0;
};

}
#endif
