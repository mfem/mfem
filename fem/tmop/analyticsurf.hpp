// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.
//
// This file is part of CEED, a collection of benchmarks, miniapps, software
// libraries and APIs for efficient high-order finite element and spectral
// element discretizations for exascale applications. For more information and
// source code availability see http://github.com/ceed.
//
// The CEED research is supported by the Exascale Computing Project 17-SC-20-SC,
// a collaborative effort of two U.S. Department of Energy organizations (Office
// of Science and the National Nuclear Security Administration) responsible for
// the planning and preparation of a capable exascale ecosystem, including
// software, applications, hardware, advanced system engineering and early
// testbed platforms, in support of the nation's exascale computing imperative.

#ifndef MFEM_ANALYTICSURF
#define MFEM_ANALYTICSURF

#include "../nonlinearform.hpp"

namespace mfem
{

/// Abstract analytic curve or surface used to constrain mesh nodes.
class AnalyticSurface
{
protected:
   friend class AnalyticCompositeSurface;

   /// Per-node normal displacement from the analytic surface.
   /// This displacement is preserved by the physical-to-parametric-to-physical
   /// conversion: x -> (t, dists) -> x.
   Vector dists;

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
   virtual void Deriv_1(const double *param, DenseMatrix &deriv) const = 0;

   /// Second derivatives at a point:
   /// 2D curve:  t     -> (dx_dtdt, dy_dtdt).
   /// 3D curve:  t     -> (dx_dtdt, dy_dtdt, dz_dtdt).
   /// 3D surf:  (u, v) -> (dx/dudu, dx/dudv, dx/dvdv, ...).
   virtual void Deriv_2(const double *param, DenseTensor &deriv) const = 0;
};

/// Mesh-wide parametric transformation composed from analytic surfaces.
class AnalyticCompositeSurface : public ParametricStateTransformation
{
protected:
   const Array<AnalyticSurface *> &surfaces;
   Array<int> dof_to_surface;
   mutable Vector map_jac;
   mutable Vector map_hess;
   mutable int map_dim = 0;

   /// Assemble the nodal Jacobian dx/dt = DPhi(t) for all surface dofs.
   void AssembleMapJacobian(const Vector &t, int dim) const;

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
   AnalyticCompositeSurface(const Array<AnalyticSurface *> &surf,
                            Array<int> dof_surface);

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
   void Deriv_1(const double *param, DenseMatrix &deriv) const override;

   /// t -> (dx_dtdt, dy_dtdt).
   void Deriv_2(const double *param, DenseTensor &deriv) const override;

   virtual void t_of_xy(double x, double y,
                        double &dist, double &t) const = 0;
   virtual void xy_of_t(double t, double dist,
                        double &x, double &y) const = 0;

   virtual double dx_dt(double t) const = 0;
   virtual double dy_dt(double t) const = 0;

   virtual double dx_dtdt(double t) const = 0;
   virtual double dy_dtdt(double t) const = 0;
};

/// Base class for analytic curves embedded in three dimensions.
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
   void Deriv_1(const double *param, DenseMatrix &deriv) const override;

   /// t -> (dx_dtdt, dy_dtdt, dz_dtdt).
   void Deriv_2(const double *param, DenseTensor &deriv) const override;

   virtual void t_of_xyz(double x, double y, double z,
                         double &dist1, double &dist2, double &t) const = 0;
   virtual void xyz_of_t(double t, double dist1, double dist2,
                         double &x, double &y, double &z) const = 0;

   virtual double dx_dt(double t) const = 0;
   virtual double dy_dt(double t) const = 0;
   virtual double dz_dt(double t) const = 0;

   virtual double dx_dtdt(double t) const = 0;
   virtual double dy_dtdt(double t) const = 0;
   virtual double dz_dtdt(double t) const = 0;
};

/// Base class for analytic surfaces embedded in three dimensions.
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
   void Deriv_1(const double *param, DenseMatrix &deriv) const override;

   /// (u,v) -> ( (dx_dudu, dx_dudv    (dx_dudv, dx_dvdv,
   ///             dy_dudu, dy_dudv,    dy_dudv, dy_dvdv,
   ///             dz_dudu, dz_dudv),   dz_dudv, dz_dvdv) )
   void Deriv_2(const double *param, DenseTensor &deriv) const override;

   virtual void uv_of_xyz(double x, double y, double z,
                          double &dist, double &u, double &v) const = 0;
   virtual void xyz_of_uv(double u, double v, double dist,
                          double &x, double &y, double &z) const = 0;

   virtual double dx_du(double u, double v) const = 0;
   virtual double dy_du(double u, double v) const = 0;
   virtual double dz_du(double u, double v) const = 0;
   virtual double dx_dv(double u, double v) const = 0;
   virtual double dy_dv(double u, double v) const = 0;
   virtual double dz_dv(double u, double v) const = 0;

   virtual double dx_dudu(double u, double v) const = 0;
   virtual double dy_dudu(double u, double v) const = 0;
   virtual double dz_dudu(double u, double v) const = 0;
   virtual double dx_dudv(double u, double v) const = 0;
   virtual double dy_dudv(double u, double v) const = 0;
   virtual double dz_dudv(double u, double v) const = 0;
   virtual double dx_dvdv(double u, double v) const = 0;
   virtual double dy_dvdv(double u, double v) const = 0;
   virtual double dz_dvdv(double u, double v) const = 0;
};

}
#endif
