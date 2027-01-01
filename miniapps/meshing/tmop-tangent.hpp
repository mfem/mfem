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

// MFEM Mesh Optimizer Miniapp - Serial/Parallel Shared Code

#include "mfem.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>

using namespace mfem;
using namespace std;

// x = t.
// y = 0.
// The distance is the error in y.
class Line_Bottom : public Analytic2DCurve
{
public:
   void t_of_xy(real_t x, real_t y, real_t &dist, real_t &t) const override
   {
      t    = x;
      dist = y - 0.0;
   }
   void xy_of_t(real_t t, real_t dist, real_t &x, real_t &y) const override
   {
      x = t;
      y = 0.0 + dist;
   }

   virtual real_t dx_dt(real_t t) const override { return 1.0; }
   virtual real_t dy_dt(real_t t) const override { return 0.0; }
   virtual real_t dx_dtdt(real_t t) const override { return 0.0; }
   virtual real_t dy_dtdt(real_t t) const override { return 0.0; }
};

// x = 0.
// y = t.
// The distance is the error in x.
class Line_Left : public Analytic2DCurve
{
public:
   void t_of_xy(real_t x, real_t y, real_t &dist, real_t &t) const override
   {
      t    = y;
      dist = x - 0.0;
   }
   void xy_of_t(real_t t, real_t dist, real_t &x, real_t &y) const override
   {
      x = 0.0 + dist;
      y = t;
   }

   virtual real_t dx_dt(real_t t) const override { return 0.0; }
   virtual real_t dy_dt(real_t t) const override { return 1.0; }
   virtual real_t dx_dtdt(real_t t) const override { return 0.0; }
   virtual real_t dy_dtdt(real_t t) const override { return 0.0; }
};

// x = [1.0 + a sin(c pi) + b] t.
// y = 1 + a sin(c pi t) + b t.
// The distance is the error in y.
class Curve_Sine_Top : public Analytic2DCurve
{
private:
   const real_t a, b, c, x_scale;

public:
   Curve_Sine_Top(real_t a_, real_t b_, real_t c_)
      : a(a_), b(b_), c(c_), x_scale(1.0 + a * sin(c * M_PI) + b) { }

   void t_of_xy(real_t x, real_t y, real_t &dist, real_t &t) const override
   {
      t    = x / x_scale;
      dist = y - (1.0 + a * sin(c * M_PI * t) + b * t);
   }
   void xy_of_t(real_t t, real_t dist, real_t &x, real_t &y) const override
   {
      x = x_scale * t;
      y = dist + 1.0 + a * sin(c * M_PI * t) + b * t;
   }

   virtual real_t dx_dt(real_t t) const override
   { return x_scale; }
   virtual real_t dy_dt(real_t t) const override
   { return a * c * M_PI * cos(c * M_PI * t) + b; }

   virtual real_t dx_dtdt(real_t t) const override { return 0.0; }
   virtual real_t dy_dtdt(real_t t) const override
   { return -a * c * c * M_PI * M_PI * sin(c * M_PI * t); }
};

// x = 1 + a sin(s pi t) + b t.
// y = [1.0 + a sin(s pi) + b] t.
// The distance is the error in x.
class Curve_Sine_Right : public Analytic2DCurve
{
private:
   const real_t a, b, c, y_scale;

public:
   Curve_Sine_Right(real_t a_, real_t b_, real_t c_)
      : a(a_), b(b_), c(c_), y_scale(1.0 + a * sin(c * M_PI) + b) { }

   void t_of_xy(real_t x, real_t y, real_t &dist, real_t &t) const override
   {
      t    = y / y_scale;
      dist = x - (1.0 + a * sin(c * M_PI * t) + b * t);
   }
   void xy_of_t(real_t t,  real_t dist, real_t &x, real_t &y) const override
   {
      x = dist + 1.0 + a * sin(c * M_PI * t) + b * t;
      y = y_scale * t;
   }

   virtual real_t dx_dt(real_t t) const override
   { return a * c * M_PI * cos(c * M_PI * t) + b; }
   virtual real_t dy_dt(real_t t) const override
   { return y_scale; }


   virtual real_t dx_dtdt(real_t t) const override
   { return -a * c * c * M_PI * M_PI * sin(c * M_PI * t); }
   virtual real_t dy_dtdt(real_t t) const override
   { return 0.0; }
};

class AxisAlignedEdge : public Analytic3DCurve
{
private:
   const int axis;
   const real_t fixed_1;
   const real_t fixed_2;

public:
   // Creates straight edge aligned with an axis (0 <-> x, 1 <-> y, 2 <-> z).
   // fixed_1 and fixed_2 give the coordinates on the normal plane to the axis.
   AxisAlignedEdge(int axis_, real_t fixed_1_, real_t fixed_2_)
      : axis(axis_),
        fixed_1(fixed_1_),
        fixed_2(fixed_2_) { }

   void t_of_xyz(real_t x, real_t y, real_t z,
                 real_t &dist1, real_t &dist2, real_t &t) const override
   {
      if (axis == 0)
      {
         t = x;
         dist1 = y - fixed_1;
         dist2 = z - fixed_2;
      }
      else if (axis == 1)
      {
         t = y;
         dist1 = x - fixed_1;
         dist2 = z - fixed_2;
      }
      else
      {
         t = z;
         dist1 = x - fixed_1;
         dist2 = y - fixed_2;
      }
   }

   void xyz_of_t(real_t t, real_t dist1, real_t dist2,
                 real_t &x, real_t &y, real_t &z) const override
   {
      if (axis == 0)
      {
         x = t;
         y = fixed_1 + dist1;
         z = fixed_2 + dist2;
      }
      else if (axis == 1)
      {
         x = fixed_1 + dist1;
         y = t;
         z = fixed_2 + dist2;
      }
      else
      {
         x = fixed_1 + dist1;
         y = fixed_2 + dist2;
         z = t;
      }
   }

   real_t dx_dt(real_t) const override { return axis == 0 ? 1.0 : 0.0; }
   real_t dy_dt(real_t) const override { return axis == 1 ? 1.0 : 0.0; }
   real_t dz_dt(real_t) const override { return axis == 2 ? 1.0 : 0.0; }

   real_t dx_dtdt(real_t) const override { return 0.0; }
   real_t dy_dtdt(real_t) const override { return 0.0; }
   real_t dz_dtdt(real_t) const override { return 0.0; }
};

class AxisAlignedPlane : public Analytic3DSurface
{
private:
   const int normal_axis;
   const real_t fixed_value;

public:
   AxisAlignedPlane(int normal_axis_, real_t fixed_value_)
      : normal_axis(normal_axis_),
        fixed_value(fixed_value_) { }

   void uv_of_xyz(real_t x, real_t y, real_t z,
                  real_t &dist, real_t &u, real_t &v) const override
   {
      if (normal_axis == 0)
      {
         dist = x - fixed_value;
         u = y;
         v = z;
      }
      else if (normal_axis == 1)
      {
         dist = y - fixed_value;
         u = x;
         v = z;
      }
      else
      {
         dist = z - fixed_value;
         u = x;
         v = y;
      }
   }

   void xyz_of_uv(real_t u, real_t v, real_t dist,
                  real_t &x, real_t &y, real_t &z) const override
   {
      if (normal_axis == 0)
      {
         x = fixed_value + dist;
         y = u;
         z = v;
      }
      else if (normal_axis == 1)
      {
         x = u;
         y = fixed_value + dist;
         z = v;
      }
      else
      {
         x = u;
         y = v;
         z = fixed_value + dist;
      }
   }

   real_t dx_du(real_t, real_t) const override { return normal_axis == 1 || normal_axis == 2 ? 1.0 : 0.0; }
   real_t dy_du(real_t, real_t) const override { return normal_axis == 0 ? 1.0 : 0.0; }
   real_t dz_du(real_t, real_t) const override { return 0.0; }
   real_t dx_dv(real_t, real_t) const override { return 0.0; }
   real_t dy_dv(real_t, real_t) const override { return normal_axis == 2 ? 1.0 : 0.0; }
   real_t dz_dv(real_t, real_t) const override { return normal_axis == 0 || normal_axis == 1 ? 1.0 : 0.0; }

   real_t dx_dudu(real_t, real_t) const override { return 0.0; }
   real_t dy_dudu(real_t, real_t) const override { return 0.0; }
   real_t dz_dudu(real_t, real_t) const override { return 0.0; }
   real_t dx_dudv(real_t, real_t) const override { return 0.0; }
   real_t dy_dudv(real_t, real_t) const override { return 0.0; }
   real_t dz_dudv(real_t, real_t) const override { return 0.0; }
   real_t dx_dvdv(real_t, real_t) const override { return 0.0; }
   real_t dy_dvdv(real_t, real_t) const override { return 0.0; }
   real_t dz_dvdv(real_t, real_t) const override { return 0.0; }
};

class CubeEdge_XY : public Analytic3DCurve
{
private:
   const real_t a, b, c;
   const real_t s = sin(c * M_PI);

public:
   CubeEdge_XY(real_t a_, real_t b_, real_t c_)
      : a(a_), b(b_), c(c_) { }

   void t_of_xyz(real_t x, real_t y, real_t z,
                 real_t &dist1, real_t &dist2, real_t &t) const override
   {
      t = std::max(real_t(0.0), std::min(real_t(1.0), z));
      for (int it = 0; it < 12; it++)
      {
         const real_t f = z_of_t(t) - z;
         const real_t df = dz_dt(t);
         if (std::abs(df) < 1e-12) { break; }
         const real_t dt = -f / df;
         t = std::max(real_t(0.0), std::min(real_t(1.0), t + dt));
         if (std::abs(dt) < 1e-12) { break; }
      }
      dist1 = x - x_of_t(t);
      dist2 = y - y_of_t(t);
   }

   void xyz_of_t(real_t t, real_t dist1, real_t dist2,
                 real_t &x, real_t &y, real_t &z) const override
   {
      x = x_of_t(t) + dist1;
      y = y_of_t(t) + dist2;
      z = z_of_t(t);
   }

   real_t dx_dt(real_t t) const override
   { return a * s * c * M_PI * cos(c * M_PI * t) + b; }
   real_t dy_dt(real_t t) const override
   { return a * s * c * M_PI * cos(c * M_PI * t) + b; }
   real_t dz_dt(real_t t) const override
   { return 1.0 + 0.5 * a * s * s * M_PI * cos(0.5 * M_PI * t) + b; }

   real_t dx_dtdt(real_t t) const override
   { return -a * s * c * c * M_PI * M_PI * sin(c * M_PI * t); }
   real_t dy_dtdt(real_t t) const override
   { return -a * s * c * c * M_PI * M_PI * sin(c * M_PI * t); }
   real_t dz_dtdt(real_t t) const override
   { return -0.25 * a * s * s * M_PI * M_PI * sin(0.5 * M_PI * t); }

private:
   real_t x_of_t(real_t t) const
   { return 1.0 + a * s * sin(c * M_PI * t) + b * t; }
   real_t y_of_t(real_t t) const
   { return 1.0 + a * s * sin(c * M_PI * t) + b * t; }
   real_t z_of_t(real_t t) const
   { return t + a * s * s * sin(0.5 * M_PI * t) + b * t; }
};

class CubeEdge_XZ : public Analytic3DCurve
{
private:
   const real_t a, b, c;
   const real_t s = sin(c * M_PI);

public:
   CubeEdge_XZ(real_t a_, real_t b_, real_t c_)
      : a(a_), b(b_), c(c_) { }

   void t_of_xyz(real_t x, real_t y, real_t z,
                 real_t &dist1, real_t &dist2, real_t &t) const override
   {
      // Because the transformation is nonlinear, the problem to find t
      // to parameterize the curve is solved using Newton's method.
      t = std::max(real_t(0.0), std::min(real_t(1.0), y));
      for (int it = 0; it < 12; it++)
      {
         const real_t f = y_of_t(t) - y;
         const real_t df = dy_dt(t);
         if (std::abs(df) < 1e-12) { break; }
         const real_t dt = -f / df;
         t = std::max(real_t(0.0), std::min(real_t(1.0), t + dt));
         if (std::abs(dt) < 1e-12) { break; }
      }
      dist1 = x - x_of_t(t);
      dist2 = z - z_of_t(t);
   }

   void xyz_of_t(real_t t, real_t dist1, real_t dist2,
                 real_t &x, real_t &y, real_t &z) const override
   {
      x = x_of_t(t) + dist1;
      y = y_of_t(t);
      z = z_of_t(t) + dist2;
   }

   real_t dx_dt(real_t t) const override
   { return a * s * c * M_PI * cos(c * M_PI * t) + b; }
   real_t dy_dt(real_t t) const override
   { return 1.0 + 0.5 * a * s * s * M_PI * cos(0.5 * M_PI * t) + b; }
   real_t dz_dt(real_t t) const override
   { return a * s * c * M_PI * cos(c * M_PI * t) + b; }

   real_t dx_dtdt(real_t t) const override
   { return -a * s * c * c * M_PI * M_PI * sin(c * M_PI * t); }
   real_t dy_dtdt(real_t t) const override
   { return -0.25 * a * s * s * M_PI * M_PI * sin(0.5 * M_PI * t); }
   real_t dz_dtdt(real_t t) const override
   { return -a * s * c * c * M_PI * M_PI * sin(c * M_PI * t); }

private:
   real_t x_of_t(real_t t) const
   { return 1.0 + a * s * sin(c * M_PI * t) + b * t; }
   real_t y_of_t(real_t t) const
   { return t + a * s * s * sin(0.5 * M_PI * t) + b * t; }
   real_t z_of_t(real_t t) const
   { return 1.0 + a * s * sin(c * M_PI * t) + b * t; }
};

class CubeEdge_YZ : public Analytic3DCurve
{
private:
   const real_t a, b, c;
   const real_t s = sin(c * M_PI);

public:
   CubeEdge_YZ(real_t a_, real_t b_, real_t c_)
      : a(a_), b(b_), c(c_) { }

   void t_of_xyz(real_t x, real_t y, real_t z,
                 real_t &dist1, real_t &dist2, real_t &t) const override
   {
      // Because the transformation is nonlinear, the problem to find t
      // to parameterize the curve is solved using Newton's method.
      t = std::max(real_t(0.0), std::min(real_t(1.0), x));
      for (int it = 0; it < 12; it++)
      {
         const real_t f = x_of_t(t) - x;
         const real_t df = dx_dt(t);
         if (std::abs(df) < 1e-12) { break; }
         const real_t dt = -f / df;
         t = std::max(real_t(0.0), std::min(real_t(1.0), t + dt));
         if (std::abs(dt) < 1e-12) { break; }
      }
      dist1 = y - y_of_t(t);
      dist2 = z - z_of_t(t);
   }

   void xyz_of_t(real_t t, real_t dist1, real_t dist2,
                 real_t &x, real_t &y, real_t &z) const override
   {
      x = x_of_t(t);
      y = y_of_t(t) + dist1;
      z = z_of_t(t) + dist2;
   }

   real_t dx_dt(real_t t) const override
   { return 1.0 + 0.5 * a * s * s * M_PI * cos(0.5 * M_PI * t) + b; }
   real_t dy_dt(real_t t) const override
   { return a * s * c * M_PI * cos(c * M_PI * t) + b; }
   real_t dz_dt(real_t t) const override
   { return a * s * c * M_PI * cos(c * M_PI * t) + b; }

   real_t dx_dtdt(real_t t) const override
   { return -0.25 * a * s * s * M_PI * M_PI * sin(0.5 * M_PI * t); }
   real_t dy_dtdt(real_t t) const override
   { return -a * s * c * c * M_PI * M_PI * sin(c * M_PI * t); }
   real_t dz_dtdt(real_t t) const override
   { return -a * s * c * c * M_PI * M_PI * sin(c * M_PI * t); }

private:
   real_t x_of_t(real_t t) const
   { return t + a * s * s * sin(0.5 * M_PI * t) + b * t; }
   real_t y_of_t(real_t t) const
   { return 1.0 + a * s * sin(c * M_PI * t) + b * t; }
   real_t z_of_t(real_t t) const
   { return 1.0 + a * s * sin(c * M_PI * t) + b * t; }
};

class CubeFace_X : public Analytic3DSurface
{
private:
   const real_t a, b, c;
   const real_t s = sin(c * M_PI);

public:
   CubeFace_X(real_t a_, real_t b_, real_t c_)
      : a(a_), b(b_), c(c_) { }

   void uv_of_xyz(real_t x, real_t y, real_t z,
                  real_t &dist, real_t &u, real_t &v) const override
   {
      // Because the transformation is nonlinear, the problem to find u and v
      // to parameterize the surface is solved using Newton's method.
      u = std::max(real_t(0.0), std::min(real_t(1.0), y));
      v = std::max(real_t(0.0), std::min(real_t(1.0), z));
      for (int it = 0; it < 15; it++)
      {
         const real_t r1 = y_of_uv(u, v) - y;
         const real_t r2 = z_of_uv(u, v) - z;
         const real_t j11 = dy_du(u, v);
         const real_t j12 = dy_dv(u, v);
         const real_t j21 = dz_du(u, v);
         const real_t j22 = dz_dv(u, v);
         const real_t det = j11 * j22 - j12 * j21;
         if (std::abs(det) < 1e-12) { break; }
         const real_t du = (-r1 * j22 + r2 * j12) / det;
         const real_t dv = (-j11 * r2 + j21 * r1) / det;
         u = std::max(real_t(0.0), std::min(real_t(1.0), u + du));
         v = std::max(real_t(0.0), std::min(real_t(1.0), v + dv));
         if (std::max(std::abs(du), std::abs(dv)) < 1e-12) { break; }
      }
      dist = x - x_of_uv(u, v);
   }

   void xyz_of_uv(real_t u, real_t v, real_t dist,
                  real_t &x, real_t &y, real_t &z) const override
   {
      x = x_of_uv(u, v) + dist;
      y = y_of_uv(u, v);
      z = z_of_uv(u, v);
   }

   real_t dx_du(real_t u, real_t v) const override
   { return a * c * M_PI * cos(c * M_PI * u) * sin(c * M_PI * v) + b * v; }
   real_t dy_du(real_t u, real_t v) const override
   { return 1.0 + 0.5 * a * s * M_PI * cos(0.5 * M_PI * u) * sin(c * M_PI * v) + b * v; }
   real_t dz_du(real_t u, real_t v) const override
   { return a * s * c * M_PI * cos(c * M_PI * u) * sin(0.5 * M_PI * v) + b * v; }
   real_t dx_dv(real_t u, real_t v) const override
   { return a * c * M_PI * sin(c * M_PI * u) * cos(c * M_PI * v) + b * u; }
   real_t dy_dv(real_t u, real_t v) const override
   { return a * s * c * M_PI * sin(0.5 * M_PI * u) * cos(c * M_PI * v) + b * u; }
   real_t dz_dv(real_t u, real_t v) const override
   { return 1.0 + 0.5 * a * s * M_PI * sin(c * M_PI * u) * cos(0.5 * M_PI * v) + b * u; }

   real_t dx_dudu(real_t u, real_t v) const override
   { return -a * c * c * M_PI * M_PI * sin(c * M_PI * u) * sin(c * M_PI * v); }
   real_t dy_dudu(real_t u, real_t v) const override
   { return -0.25 * a * s * M_PI * M_PI * sin(0.5 * M_PI * u) * sin(c * M_PI * v); }
   real_t dz_dudu(real_t u, real_t v) const override
   { return -a * s * c * c * M_PI * M_PI * sin(c * M_PI * u) * sin(0.5 * M_PI * v); }
   real_t dx_dudv(real_t u, real_t v) const override
   { return a * c * c * M_PI * M_PI * cos(c * M_PI * u) * cos(c * M_PI * v) + b; }
   real_t dy_dudv(real_t u, real_t v) const override
   { return 0.5 * a * s * c * M_PI * M_PI * cos(0.5 * M_PI * u) * cos(c * M_PI * v) + b; }
   real_t dz_dudv(real_t u, real_t v) const override
   { return 0.5 * a * s * c * M_PI * M_PI * cos(c * M_PI * u) * cos(0.5 * M_PI * v) + b; }
   real_t dx_dvdv(real_t u, real_t v) const override
   { return -a * c * c * M_PI * M_PI * sin(c * M_PI * u) * sin(c * M_PI * v); }
   real_t dy_dvdv(real_t u, real_t v) const override
   { return -a * s * c * c * M_PI * M_PI * sin(0.5 * M_PI * u) * sin(c * M_PI * v); }
   real_t dz_dvdv(real_t u, real_t v) const override
   { return -0.25 * a * s * M_PI * M_PI * sin(c * M_PI * u) * sin(0.5 * M_PI * v); }

private:
   real_t x_of_uv(real_t u, real_t v) const
   { return 1.0 + a * sin(c * M_PI * u) * sin(c * M_PI * v) + b * u * v; }
   real_t y_of_uv(real_t u, real_t v) const
   { return u + a * s * sin(0.5 * M_PI * u) * sin(c * M_PI * v) + b * u * v; }
   real_t z_of_uv(real_t u, real_t v) const
   { return v + a * s * sin(c * M_PI * u) * sin(0.5 * M_PI * v) + b * u * v; }
};

class CubeFace_Y : public Analytic3DSurface
{
private:
   const real_t a, b, c;
   const real_t s = sin(c * M_PI);

public:
   CubeFace_Y(real_t a_, real_t b_, real_t c_)
      : a(a_), b(b_), c(c_) { }

   void uv_of_xyz(real_t x, real_t y, real_t z,
                  real_t &dist, real_t &u, real_t &v) const override
   {
      // Because the transformation is nonlinear, the problem to find u and v
      // to parameterize the surface is solved using Newton's method.
      u = std::max(real_t(0.0), std::min(real_t(1.0), x));
      v = std::max(real_t(0.0), std::min(real_t(1.0), z));
      for (int it = 0; it < 15; it++)
      {
         const real_t r1 = x_of_uv(u, v) - x;
         const real_t r2 = z_of_uv(u, v) - z;
         const real_t j11 = dx_du(u, v);
         const real_t j12 = dx_dv(u, v);
         const real_t j21 = dz_du(u, v);
         const real_t j22 = dz_dv(u, v);
         const real_t det = j11 * j22 - j12 * j21;
         if (std::abs(det) < 1e-12) { break; }
         const real_t du = (-r1 * j22 + r2 * j12) / det;
         const real_t dv = (-j11 * r2 + j21 * r1) / det;
         u = std::max(real_t(0.0), std::min(real_t(1.0), u + du));
         v = std::max(real_t(0.0), std::min(real_t(1.0), v + dv));
         if (std::max(std::abs(du), std::abs(dv)) < 1e-12) { break; }
      }
      dist = y - y_of_uv(u, v);
   }

   void xyz_of_uv(real_t u, real_t v, real_t dist,
                  real_t &x, real_t &y, real_t &z) const override
   {
      x = x_of_uv(u, v);
      y = y_of_uv(u, v) + dist;
      z = z_of_uv(u, v);
   }

   real_t dx_du(real_t u, real_t v) const override
   { return 1.0 + 0.5 * a * s * M_PI * cos(0.5 * M_PI * u) * sin(c * M_PI * v) + b * v; }
   real_t dy_du(real_t u, real_t v) const override
   { return a * c * M_PI * cos(c * M_PI * u) * sin(c * M_PI * v) + b * v; }
   real_t dz_du(real_t u, real_t v) const override
   { return a * s * c * M_PI * cos(c * M_PI * u) * sin(0.5 * M_PI * v) + b * v; }
   real_t dx_dv(real_t u, real_t v) const override
   { return a * s * c * M_PI * sin(0.5 * M_PI * u) * cos(c * M_PI * v) + b * u; }
   real_t dy_dv(real_t u, real_t v) const override
   { return a * c * M_PI * sin(c * M_PI * u) * cos(c * M_PI * v) + b * u; }
   real_t dz_dv(real_t u, real_t v) const override
   { return 1.0 + 0.5 * a * s * M_PI * sin(c * M_PI * u) * cos(0.5 * M_PI * v) + b * u; }

   real_t dx_dudu(real_t u, real_t v) const override
   { return -0.25 * a * s * M_PI * M_PI * sin(0.5 * M_PI * u) * sin(c * M_PI * v); }
   real_t dy_dudu(real_t u, real_t v) const override
   { return -a * c * c * M_PI * M_PI * sin(c * M_PI * u) * sin(c * M_PI * v); }
   real_t dz_dudu(real_t u, real_t v) const override
   { return -a * s * c * c * M_PI * M_PI * sin(c * M_PI * u) * sin(0.5 * M_PI * v); }
   real_t dx_dudv(real_t u, real_t v) const override
   { return 0.5 * a * s * c * M_PI * M_PI * cos(0.5 * M_PI * u) * cos(c * M_PI * v) + b; }
   real_t dy_dudv(real_t u, real_t v) const override
   { return a * c * c * M_PI * M_PI * cos(c * M_PI * u) * cos(c * M_PI * v) + b; }
   real_t dz_dudv(real_t u, real_t v) const override
   { return 0.5 * a * s * c * M_PI * M_PI * cos(c * M_PI * u) * cos(0.5 * M_PI * v) + b; }
   real_t dx_dvdv(real_t u, real_t v) const override
   { return -a * s * c * c * M_PI * M_PI * sin(0.5 * M_PI * u) * sin(c * M_PI * v); }
   real_t dy_dvdv(real_t u, real_t v) const override
   { return -a * c * c * M_PI * M_PI * sin(c * M_PI * u) * sin(c * M_PI * v); }
   real_t dz_dvdv(real_t u, real_t v) const override
   { return -0.25 * a * s * M_PI * M_PI * sin(c * M_PI * u) * sin(0.5 * M_PI * v); }

private:
   real_t x_of_uv(real_t u, real_t v) const
   { return u + a * s * sin(0.5 * M_PI * u) * sin(c * M_PI * v) + b * u * v; }
   real_t y_of_uv(real_t u, real_t v) const
   { return 1.0 + a * sin(c * M_PI * u) * sin(c * M_PI * v) + b * u * v; }
   real_t z_of_uv(real_t u, real_t v) const
   { return v + a * s * sin(c * M_PI * u) * sin(0.5 * M_PI * v) + b * u * v; }
};

class CubeFace_Z : public Analytic3DSurface
{
private:
   const real_t a, b, c;
   const real_t s = sin(c * M_PI);

public:
   CubeFace_Z(real_t a_, real_t b_, real_t c_)
      : a(a_), b(b_), c(c_) { }

   void uv_of_xyz(real_t x, real_t y, real_t z,
                  real_t &dist, real_t &u, real_t &v) const override
   {
      // Because the transformation is nonlinear, the problem to find u and v
      // to parameterize the surface is solved using Newton's method.
      u = std::max(real_t(0.0), std::min(real_t(1.0), x));
      v = std::max(real_t(0.0), std::min(real_t(1.0), y));
      for (int it = 0; it < 15; it++)
      {
         const real_t r1 = x_of_uv(u, v) - x;
         const real_t r2 = y_of_uv(u, v) - y;
         const real_t j11 = dx_du(u, v);
         const real_t j12 = dx_dv(u, v);
         const real_t j21 = dy_du(u, v);
         const real_t j22 = dy_dv(u, v);
         const real_t det = j11 * j22 - j12 * j21;
         if (std::abs(det) < 1e-12) { break; }
         const real_t du = (-r1 * j22 + r2 * j12) / det;
         const real_t dv = (-j11 * r2 + j21 * r1) / det;
         u = std::max(real_t(0.0), std::min(real_t(1.0), u + du));
         v = std::max(real_t(0.0), std::min(real_t(1.0), v + dv));
         if (std::max(std::abs(du), std::abs(dv)) < 1e-12) { break; }
      }
      dist = z - z_of_uv(u, v);
   }

   void xyz_of_uv(real_t u, real_t v, real_t dist,
                  real_t &x, real_t &y, real_t &z) const override
   {
      x = x_of_uv(u, v);
      y = y_of_uv(u, v);
      z = z_of_uv(u, v) + dist;
   }

   real_t dx_du(real_t u, real_t v) const override
   { return 1.0 + 0.5 * a * s * M_PI * cos(0.5 * M_PI * u) * sin(c * M_PI * v) + b * v; }
   real_t dy_du(real_t u, real_t v) const override
   { return a * s * c * M_PI * cos(c * M_PI * u) * sin(0.5 * M_PI * v) + b * v; }
   real_t dz_du(real_t u, real_t v) const override
   { return a * c * M_PI * cos(c * M_PI * u) * sin(c * M_PI * v) + b * v; }
   real_t dx_dv(real_t u, real_t v) const override
   { return a * s * c * M_PI * sin(0.5 * M_PI * u) * cos(c * M_PI * v) + b * u; }
   real_t dy_dv(real_t u, real_t v) const override
   { return 1.0 + 0.5 * a * s * M_PI * sin(c * M_PI * u) * cos(0.5 * M_PI * v) + b * u; }
   real_t dz_dv(real_t u, real_t v) const override
   { return a * c * M_PI * sin(c * M_PI * u) * cos(c * M_PI * v) + b * u; }

   real_t dx_dudu(real_t u, real_t v) const override
   { return -0.25 * a * s * M_PI * M_PI * sin(0.5 * M_PI * u) * sin(c * M_PI * v); }
   real_t dy_dudu(real_t u, real_t v) const override
   { return -a * s * c * c * M_PI * M_PI * sin(c * M_PI * u) * sin(0.5 * M_PI * v); }
   real_t dz_dudu(real_t u, real_t v) const override
   { return -a * c * c * M_PI * M_PI * sin(c * M_PI * u) * sin(c * M_PI * v); }
   real_t dx_dudv(real_t u, real_t v) const override
   { return 0.5 * a * s * c * M_PI * M_PI * cos(0.5 * M_PI * u) * cos(c * M_PI * v) + b; }
   real_t dy_dudv(real_t u, real_t v) const override
   { return 0.5 * a * s * c * M_PI * M_PI * cos(c * M_PI * u) * cos(0.5 * M_PI * v) + b; }
   real_t dz_dudv(real_t u, real_t v) const override
   { return a * c * c * M_PI * M_PI * cos(c * M_PI * u) * cos(c * M_PI * v) + b; }
   real_t dx_dvdv(real_t u, real_t v) const override
   { return -a * s * c * c * M_PI * M_PI * sin(0.5 * M_PI * u) * sin(c * M_PI * v); }
   real_t dy_dvdv(real_t u, real_t v) const override
   { return -0.25 * a * s * M_PI * M_PI * sin(c * M_PI * u) * sin(0.5 * M_PI * v); }
   real_t dz_dvdv(real_t u, real_t v) const override
   { return -a * c * c * M_PI * M_PI * sin(c * M_PI * u) * sin(c * M_PI * v); }

private:
   real_t x_of_uv(real_t u, real_t v) const
   { return u + a * s * sin(0.5 * M_PI * u) * sin(c * M_PI * v) + b * u * v; }
   real_t y_of_uv(real_t u, real_t v) const
   { return v + a * s * sin(c * M_PI * u) * sin(0.5 * M_PI * v) + b * u * v; }
   real_t z_of_uv(real_t u, real_t v) const
   { return 1.0 + a * sin(c * M_PI * u) * sin(c * M_PI * v) + b * u * v; }
};
