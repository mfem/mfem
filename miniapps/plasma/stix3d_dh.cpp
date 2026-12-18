// Copyright (c) 2010-2022, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.
//
//   -----------------------------------------------------------------------
//   Stix3D_DH Miniapp: Cold Plasma Electromagnetic Simulation Code
//   -----------------------------------------------------------------------
//
//   Assumes that all sources and boundary conditions oscillate with the same
//   frequency although not necessarily in phase with one another.  This
//   assumption implies that we can factor out the time dependence which we
//   take to be of the form exp(-i omega t).  With these assumptions we can
//   write the Maxwell equations for D and H in the form:
//
//   -i omega D    = Curl H - J
//    i omega mu H = Curl epsilon^{-1} D
//
//   Which combine to yield:
//
//   Curl epsilon^{-1} Curl H - omega^2 mu H = Curl epsilon^{-1} J
//
//   In a cold plasma the dielectric tensor, epsilon, is complex-valued and
//   anisotropic.  The anisotropy aligns with the external magnetic field and
//   the values depend on the properties of the plasma including the masses and
//   charges of its constituent ion species.
//
//   For a magnetic field aligned with the z-axis the dielectric tensor has
//   the form:
//              | S  -iD 0 |
//    epsilon = |iD   S  0 |
//              | 0   0  P |
//
//   Where:
//      S = 1 - Sum_species omega_p^2 / (omega^2 - omega_c^2)
//      D = Sum_species omega_p^2 omega_c / (omega^2 - omega_c^2)
//      P = 1 - Sum_species omega_p^2 / omega^2
//
//   and:
//      omega_p is the plasma frequency
//      omega_c is the cyclotron frequency
//      omega   is the driving frequency
//
//   The plasma and cyclotron frequencies depend primarily on the properties
//   of the ion species.  We also include a complex-valued mass correction
//   which depends on the plasma temperature.
//
//   We discretize this equation with H(Curl) a.k.a Nedelec basis
//   functions.  The curl curl operator must be handled with
//   integration by parts which yields a surface integral:
//
//   (W, Curl epsilon^{-1} Curl H) = (Curl W, epsilon^{-1} Curl H)
//               + (W, n x (epsilon^{-1} Curl H))_{\Gamma}
//
//   or
//
//   (W, Curl epsilon^{-1} Curl H) = (Curl W, epsilon^{-1} Curl H)
//               - i omega (W, n x E)_{\Gamma}
//
//   Assuming J = 0 on the boundary
//
//   The non-linear sheath boundary condition can be used to set the
//   components of E that are tangent to the boundary. The governing
//   equations are:
//
//      E_t = - Grad Phi_{RF} (where Phi_{RF} is the sheath potential)
//      Phi_{RF} = i omega z_{sh} D_n
//
//   Where D_n is the normal component of D = epsilon E and z_{sh}
//   is the sheath impedance. The impedance z_{sh} is a function of the
//   plasma density, plasma temperature, ion charges, ion masses,
//   magnetic field strength, and the sheath potential itself. Clearly the
//   dependence on the potential is the source of the non-linearity.
//
//   The sheath boundary condition can be easily incorporated into the
//   weak form of the curl-curl operator:
//
//   (W, Curl epsilon^{-1} Curl H) = (Curl W, epsilon^{-1} Curl H)
//               + i omega (W, n x Grad Phi_{RF})_{\Gamma}
//
//   To compute Phi_{RF} we augment the Maxwell equations with the
//   relation between D_n and Phi_{RF}:
//
//      - i omega z_{sh} D_n + Phi_{RF} = 0
//
//   or
//
//      z_{sh} Curl H + Phi_{RF} = 0
//
// Compile with: make stix3d_dh
//
// Sample runs:
//
//   By default the sources and fields are all zero
//     mpirun -np 4 stix3d_dh
//

#include "cold_plasma_dielectric_coefs.hpp"
#include "cold_plasma_dielectric_dh_solver.hpp"
#include "../common/mesh_extras.hpp"
#include "plasma.hpp"
#include "interp_data.hpp"
#include "g_eqdsk_data.hpp"
#include <fstream>
#include <iostream>
#include <cmath>
#include <complex>

using namespace std;
using namespace mfem;
using namespace mfem::common;
using namespace mfem::plasma;


class VectorConstantCylCoefficient : public VectorCoefficient
{
private:
   bool cyl;
   Vector vec;
   mutable Vector x;
public:
   /** The constant vector v is defined in either cartesian or cylindrical
       coordinates.

       If cyl == true
          v = (v_r, v_phi, v_z)
       Else
          v = (v_x, v_y, v_z)
   */
   VectorConstantCylCoefficient(bool cyl_, const Vector &v)
      : VectorCoefficient(3), cyl(cyl_), vec(v), x(3) {}
   using VectorCoefficient::Eval;

   ///  Evaluate the vector coefficient at @a ip.
   virtual void Eval(Vector &V, ElementTransformation &T,
                     const IntegrationPoint &ip)
   {
      if (cyl)
      {
         V.SetSize(3);

         T.Transform(ip, x);

         double r = sqrt(x[0] * x[0] + x[1] * x[1]);
         double cosphi = x[0] / r;
         double sinphi = x[1] / r;

         V[0] = vec[0] * cosphi - vec[1] * sinphi / r;
         V[1] = vec[0] * sinphi + vec[1] * cosphi / r;
         V[2] = vec[2];
      }
      else
      {
         V = vec;
      }
   }

   /// Return a reference to the constant vector in this class.
   const Vector& GetVec() { return vec; }
};

class KCoefficient : public Coefficient
{
private:
   bool coords3d_;
   int nphi_;
   mutable Vector x_;

public:
   KCoefficient(bool coords3d, const int &nphi)
      : coords3d_(coords3d), nphi_(nphi), x_(3) {}

   double Eval(ElementTransformation &T,
                     const IntegrationPoint &ip)
   {
      T.Transform(ip, x_);
      double r = sqrt(x_[0] * x_[0] + x_[1] * x_[1]);
      if (coords3d_)
      {
         r = sqrt(x_[0] * x_[0] + x_[2] * x_[2]);
      }

      return nphi_ / r;
   }
};

// Admittance for Absorbing Boundary Condition
Coefficient * SetupImpedanceCoefficient(const Mesh & mesh,
                                        const Array<int> & abcs);

// Storage for user-supplied, real-valued impedance
static Vector pw_eta_(0);      // Piecewise impedance values
static Vector pw_bdr_eta_(0);  // Piecewise impedance values (by bdr attr)

// Storage for user-supplied, complex-valued impedance
//static Vector pw_eta_re_(0);      // Piecewise real impedance
//static Vector pw_eta_inv_re_(0);  // Piecewise inverse real impedance
//static Vector pw_eta_im_(0);      // Piecewise imaginary impedance
//static Vector pw_eta_inv_im_(0);  // Piecewise inverse imaginary impedance

// Current Density Function
static bool j_cyl_ = false;
static Vector rod_params_
(0); // Amplitude of x, y, z current source, position in 2D, and radius
static Vector slab_params_
(0); // Amplitude of x, y, z current source, position in 2D, and size in 2D
static Vector curve_params_
(0); // Text here
static int slab_profile_;
static int vol_profile_ = 0;

void rod_current_source_r(const Vector &x, Vector &j);
void rod_current_source_i(const Vector &x, Vector &j);
void slab_current_source_r(const Vector &x, Vector &j);
void slab_current_source_i(const Vector &x, Vector &j);
void curve_current_source_r(const Vector &x, Vector &j);
void curve_current_source_i(const Vector &x, Vector &j);
void j_src_r(const Vector &x, Vector &j)
{
   if (rod_params_.Size() > 0)
   {
      rod_current_source_r(x, j);
   }
   else if (slab_params_.Size() > 0)
   {
      slab_current_source_r(x, j);
   }
   else if (curve_params_.Size() > 0)
   {
      curve_current_source_r(x, j);
   }
}
void j_src_i(const Vector &x, Vector &j)
{
   if (rod_params_.Size() > 0)
   {
      rod_current_source_i(x, j);
   }
   else if (slab_params_.Size() > 0)
   {
      slab_current_source_i(x, j);
   }
   else if (curve_params_.Size() > 0)
   {
      curve_current_source_i(x, j);
   }
}

// Electric Field Boundary Condition: The following function returns zero but
// any function could be used.
void e_bc_r(const Vector &x, Vector &E);
void e_bc_i(const Vector &x, Vector &E);

// ---------------------------------------------------------------------
// Coaxial TEM port fields.
//
// Each port is described by 10 parameters (in -portbcv or the -portbc file):
//    V0  theta  b  a  x0 y0 z0  nx ny nz
// V0, theta : forward (incident) voltage amplitude and phase
// b, a      : outer conductor inner radius and inner conductor radius
// x0,y0,z0  : a point on the coax axis lying in the port plane
// nx,ny,nz  : unit normal of the port pointing INTO the computational
//             domain (direction of the incident wave), e.g. (-1,0,0)
//
// TEM mode:  H_inc = V0 e^{i theta} / (2 pi rho Z0) phi_hat,
//            phi_hat = n_in x rho_hat,  Z0 = eta0/(2 pi) ln(b/a),
//            so that the incident power is |V0|^2 / (2 Z0).
// ---------------------------------------------------------------------
class CoaxTEMBase : public VectorCoefficient
{
protected:
   const Vector params_;
   int index_;
   bool realPart_;
   mutable Vector x_;

   // Incident TEM wave at the evaluation point:
   //    H_inc = H phi_hat,   E_inc = eta0 H rho_hat.
   // Returns false at points on the coax axis.
   bool IncidentH(ElementTransformation &T, const IntegrationPoint &ip,
                  complex<double> &H, Vector &phi_hat,
                  Vector *rho_hat = NULL) const
   {
      T.Transform(ip, x_);

      const double V0    = params_[index_ + 0];
      const double theta = params_[index_ + 1];
      const double b     = params_[index_ + 2];
      const double a     = params_[index_ + 3];

      Vector c(3), n(3);
      for (int k=0; k<3; k++)
      {
         c[k] = params_[index_ + 4 + k];
         n[k] = params_[index_ + 7 + k];
      }
      n /= n.Norml2();

      // Radial vector in the port plane
      Vector rho(3);
      for (int k=0; k<3; k++) { rho[k] = x_[k] - c[k]; }
      const double rn = rho * n;
      for (int k=0; k<3; k++) { rho[k] -= rn * n[k]; }
      const double rhonorm = rho.Norml2();
      if (rhonorm < 1e-12 * b) { return false; }

      if (rho_hat) { rho_hat->SetSize(3); rho_hat->Set(1.0 / rhonorm, rho); }

      // phi_hat = n x rho_hat
      phi_hat.SetSize(3);
      phi_hat[0] = (n[1]*rho[2] - n[2]*rho[1]) / rhonorm;
      phi_hat[1] = (n[2]*rho[0] - n[0]*rho[2]) / rhonorm;
      phi_hat[2] = (n[0]*rho[1] - n[1]*rho[0]) / rhonorm;

      const double eta0 = sqrt(mu0_ / epsilon0_);
      const double Z0   = eta0 / (2.0 * M_PI) * log(b / a);

      H = V0 * exp(complex<double>(0.0, theta)) / (2.0 * M_PI * rhonorm * Z0);
      return true;
   }

public:
   CoaxTEMBase(const Vector &params, int index, bool realPart)
      : VectorCoefficient(3), params_(params), index_(index),
        realPart_(realPart), x_(3)
   {
      MFEM_VERIFY(params.Size() >= index + 10,
                  "Coax port requires 10 parameters per port: "
                  "V0 theta b a x0 y0 z0 nx ny nz");
      MFEM_VERIFY(params[index + 2] > params[index + 3] &&
                  params[index + 3] > 0.0,
                  "Coax port requires b > a > 0.");
   }
};

// Total tangential H on the port (Dirichlet, i.e. ideal current source).
// Kept for backwards compatibility; use with -port-dbc.
class PortBCHfield : public CoaxTEMBase
{
public:
   PortBCHfield(const Vector &params, int index, bool realPart)
      : CoaxTEMBase(params, index, realPart) {}

   void Eval(Vector &V, ElementTransformation &T,
             const IntegrationPoint &ip)
   {
      V.SetSize(3); V = 0.0;
      complex<double> H; Vector phi_hat;
      if (!IncidentH(T, ip, H, phi_hat)) { return; }
      const double s = realPart_ ? H.real() : H.imag();
      V.Set(s, phi_hat);
   }
};

// Source term for a matched TEM port (default).
//
// With outward normal n, the H-formulation boundary term is
//    i omega \oint (n x E) . conj(v).
// Splitting the port field into an incident wave (travelling along -n)
// and an outgoing reflected wave gives
//    n x E = eta0 H_t - 2 eta0 H_inc,t = eta0 H_t + n x (2 E_inc).
// The eta0 H_t part is supplied by the absorbing BC on the port surface
// (eta = eta0, the TEM wave impedance).
//
// The solver adds Neumann data K through VectorFEBoundaryTangentLFIntegrator,
// which assembles i omega \int (n x K) . v  (note the n x).  Hence the
// source is simply
//    K = 2 E_inc = 2 eta0 H_inc rho_hat   (radial, tangent to the port).
class PortIncidentK : public CoaxTEMBase
{
public:
   PortIncidentK(const Vector &params, int index, bool realPart)
      : CoaxTEMBase(params, index, realPart) {}

   void Eval(Vector &V, ElementTransformation &T,
             const IntegrationPoint &ip)
   {
      V.SetSize(3); V = 0.0;
      complex<double> H; Vector phi_hat, rho_hat;
      if (!IncidentH(T, ip, H, phi_hat, &rho_hat)) { return; }
      const complex<double> K = 2.0 * sqrt(mu0_ / epsilon0_) * H;
      const double s = realPart_ ? K.real() : K.imag();
      V.Set(s, rho_hat);
   }
};

class ColdPlasmaPlaneWaveH: public VectorCoefficient
{
public:
   ColdPlasmaPlaneWaveH(char type,
                        double omega,
                        const Vector & B,
                        const Vector & number,
                        const Vector & charge,
                        const Vector & mass,
                        const Vector & temp,
                        int nuprof,
                        double res_lim,
                        bool realPart);

   void SetCurrentSlab(double Jy, double xJ, double delta, double Lx)
   { Jy_ = Jy; xJ_ = xJ; dx_ = delta, Lx_ = Lx; }

   void SetPhaseShift(const Vector & beta)
   { beta_r_ = beta; beta_i_ = 0.0; }
   void SetPhaseShift(const Vector & beta_r,
                      const Vector & beta_i)
   { beta_r_ = beta_r; beta_i_ = beta_i; }

   void GetWaveVector(Vector & k_r, Vector & k_i) const
   { k_r = k_r_; k_i = k_i_; }

   void Eval(Vector &V, ElementTransformation &T,
             const IntegrationPoint &ip);

private:
   char type_;
   bool realPart_;
   int nuprof_;
   double res_lim_;
   double omega_;
   double Bmag_;
   double Jy_;
   double xJ_;
   double dx_;
   double Lx_;
   complex<double> kappa_;
   Vector b_;   // Normalized vector in direction of B
   Vector bc_;  // Normalized vector perpendicular to b_, (by-bz,bz-bx,bx-by)
   Vector bcc_; // Normalized vector perpendicular to b_ and bc_
   Vector h_r_;
   Vector h_i_;
   Vector k_r_;
   Vector k_i_;
   Vector beta_r_;
   Vector beta_i_;

   // const Vector & B_;
   const Vector & numbers_;
   const Vector & charges_;
   const Vector & masses_;
   const Vector & temps_;

   complex<double> S_;
   complex<double> D_;
   complex<double> P_;
};

class ColdPlasmaPlaneWaveE: public VectorCoefficient
{
public:
   ColdPlasmaPlaneWaveE(char type,
                        double omega,
                        const Vector & B,
                        const Vector & number,
                        const Vector & charge,
                        const Vector & mass,
                        const Vector & temp,
                        int nuprof,
                        double res_lim,
                        bool realPart);

   void SetCurrentSlab(double Jy, double xJ, double delta, double Lx)
   { Jy_ = Jy; xJ_ = xJ; dx_ = delta, Lx_ = Lx; }

   void SetPhaseShift(const Vector & beta)
   { beta_r_ = beta; beta_i_ = 0.0; }
   void SetPhaseShift(const Vector & beta_r,
                      const Vector & beta_i)
   { beta_r_ = beta_r; beta_i_ = beta_i; }

   void GetWaveVector(Vector & k_r, Vector & k_i) const
   { k_r = k_r_; k_i = k_i_; }

   void Eval(Vector &V, ElementTransformation &T,
             const IntegrationPoint &ip);

private:
   char type_;
   bool realPart_;
   int nuprof_;
   double res_lim_;
   double omega_;
   double Bmag_;
   double Jy_;
   double xJ_;
   double dx_;
   double Lx_;
   complex<double> kappa_;
   Vector b_;   // Normalized vector in direction of B
   Vector bc_;  // Normalized vector perpendicular to b_, (by-bz,bz-bx,bx-by)
   Vector bcc_; // Normalized vector perpendicular to b_ and bc_
   Vector e_r_;
   Vector e_i_;
   Vector k_r_;
   Vector k_i_;
   Vector beta_r_;
   Vector beta_i_;

   // const Vector & B_;
   const Vector & numbers_;
   const Vector & charges_;
   const Vector & masses_;
   const Vector & temps_;

   complex<double> S_;
   complex<double> D_;
   complex<double> P_;
};

void AdaptInitialMesh(ParMesh &pmesh,
                      ParFiniteElementSpace &err_fespace,
                      ParFiniteElementSpace & H1FESpace,
                      ParFiniteElementSpace & H1VFESpace,
                      ParFiniteElementSpace & HCurlFESpace,
                      ParFiniteElementSpace & HDivFESpace,
                      ParFiniteElementSpace & L2FESpace,
                      VectorCoefficient & BCoef,
                      VectorCoefficient & kReCoef,
                      Coefficient & rhoCoef,
                      Coefficient & TeCoef,
                      Coefficient & TiCoef,
                      Coefficient & nueCoef,
                      Coefficient & nuiCoef,
                      const Vector & numbers,
                      int & size_h1,
                      int & size_l2,
                      Array<int> & density_offsets,
                      Array<int> & temperature_offsets,
                      BlockVector & density,
                      BlockVector & temperature,
                      ParGridFunction & BField,
                      ParGridFunction & k_gf,
                      ParGridFunction & density_gf,
                      ParGridFunction & temperature_gf,
                      ParGridFunction & iontemp_gf,
                      ParGridFunction & nue_gf,
                      ParGridFunction & nui_gf,
                      Coefficient &ReCoef,
                      Coefficient &ImCoef,
                      int p, double tol, int max_its, int max_dofs,
                      bool visualization);

void Update(ParFiniteElementSpace & H1FESpace,
            ParFiniteElementSpace & H1VFESpace,
            ParFiniteElementSpace & HCurlFESpace,
            ParFiniteElementSpace & HDivFESpace,
            ParFiniteElementSpace & L2FESpace,
            VectorCoefficient & BCoef,
            VectorCoefficient & kReCoef,
            Coefficient & rhoCoef,
            Coefficient & TeCoef,
            Coefficient & TiCoef,
            Coefficient & nueCoef,
            Coefficient & nuiCoef,
            const Vector & numbers,
            int & size_h1,
            int & size_l2,
            Array<int> & density_offsets,
            Array<int> & temperature_offsets,
            BlockVector & density,
            BlockVector & temperature,
            ParGridFunction & BField,
            ParGridFunction & k_gf,
            ParGridFunction & density_gf,
            ParGridFunction & temperature_gf,
            ParGridFunction & iontemp_gf,
            ParGridFunction & nue_gf,
            ParGridFunction & nui_gf);

//static double freq_ = 1.0e9;

// Mesh Size
//static Vector mesh_dim_(0); // x, y, z dimensions of mesh

// Prints the program's logo to the given output stream
void display_banner(ostream & os);

int main(int argc, char *argv[])
{
   Mpi::Init(argc, argv);
   if (!Mpi::Root()) { mfem::out.Disable(); mfem::err.Disable(); }

   if (Mpi::Root()){display_banner(cout);}

   int logging = 1;

   // Parse command-line options.
   const char *mesh_file = "ellipse_origin_h0pt0625_o3.mesh";
   int mesh_order = -1;
   double init_amr_tol = 1e-5;
   int init_amr_max_its = 10;
   int init_amr_max_dofs = 100000;
   int ser_ref_levels = 0;
   int order = 1;
   int visit_lod = -1;
   int maxit = 100;
   int sol = 7;
   int prec = 1;
   bool amr_stix = false;
   int amr_coef = 0;
   bool herm_conv = false;
   bool vis_u = false;
   bool visualization = false;
   bool visit = true;
   bool pml = false;
   bool port_dbc = false; // false: matched TEM port, true: Dirichlet H port
   bool thermal = false;
   bool nonTok = false;      // -nonTok: warm k_par from the local L-wave relation
   double nt_kfloor = 1.0;   // -nt-kfloor: smooth floor on the -nonTok k_parallel
   double warm_kmin = 1.0;   // -warm-kmin: k_par below which the warm routines use 18 1/m
   int stix_frame = -1;      // -stix-frame: -1 auto, 0 slab (z), 1 toroidal
   bool coords3d = false;

   double freq = 1.0e6;
   const char * wave_type = " ";

   Vector BVec(3);
   BVec = 0.0; BVec(0) = 0.1;

   bool phase_shift = false;
   Vector kVec;
   Vector kReVec;
   Vector kImVec;
   int nphitherm = 45;

   Vector numbers;
   Vector charges;
   Vector masses;
   Vector temps;
   Vector minority;
   Vector temp_charges;
   double nue = 0;
   double nui = 0;
   double Ti = 0;

   const char *mdpt_data = "";
   const char *mtpt_data = "";
   const char *dp_rz_data = "";
   const char *tp_rz_data = "";

   PlasmaProfile::Type dpt_def = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type dpt_vac = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type dpt_sol = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type dpt_cor = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type tpt_def = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type tpt_vac = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type tpt_sol = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type tpt_cor = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type nept = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type nipt = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type nipt_vac = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type nipt_sol = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type nipt_cor = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type nept_vac = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type nept_sol = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type nept_cor = PlasmaProfile::CONSTANT;
   PlasmaProfile::Type tipt = PlasmaProfile::CONSTANT;
   BFieldProfile::Type bpt = BFieldProfile::CONSTANT;
   Array<int> dpa_vac;
   Array<int> dpa_sol;
   Array<int> dpa_cor;
   Array<int> tpa_vac;
   Array<int> tpa_sol;
   Array<int> tpa_cor;
   Array<int> nipa_vac;
   Array<int> nipa_sol;
   Array<int> nipa_cor;
   Array<int> nepa_vac;
   Array<int> nepa_sol;
   Array<int> nepa_cor;
   Vector dpp_def;
   Vector dpp_vac;
   Vector dpp_sol;
   Vector dpp_cor;
   Vector tpp_def;
   Vector tpp_vac;
   Vector tpp_sol;
   Vector tpp_cor;
   Vector bpp;
   Vector nepp;
   Vector nipp;
   Vector nipp_vac;
   Vector nipp_sol;
   Vector nipp_cor;
   Vector nepp_vac;
   Vector nepp_sol;
   Vector nepp_cor;
   Vector tipp;
   int nuprof = 0;
   double res_lim = 0.01;

   Array<int> abcs; // Absorbing BC attributes
   Array<int> sbca; // Sheath BC attributes
   Array<int> peca; // Perfect Magnetic Conductor BC attributes
   Array<int> dbca1; // Dirichlet BC attributes
   Array<int> dbca2; // Dirichlet BC attributes
   Array<int> dbcas; // Dirichlet BC attributes for multi-strap antenna source
   Array<int> dbcaw; // Dirichlet BC attributes for plane wave source
   Array<int> nbca1; // Neumann BC attributes
   Array<int> nbca2; // Neumann BC attributes
   Array<int> nbcaw; // Neumann BC attributes for plane wave source
   Array<int> portbca; // Port BC attributes
   Vector dbcv1; // Dirichlet BC values
   Vector dbcv2; // Dirichlet BC values
   Vector nbcv1; // Neumann BC values
   Vector nbcv2; // Neumann BC values
   Vector portbcv; // Port BC values

   int msa_n = 0;
   Vector msa_p(0);
   Vector msa_c(0);

   SolverOptions solOpts;
   solOpts.maxIter = 1000;
   solOpts.kDim = 50;
   solOpts.printLvl = 1;
   solOpts.relTol = 1e-4;
   solOpts.absTol = 1e-6;
   solOpts.euLvl = 1;

   bool logo = false;
   bool cyl = false;
   bool per_y = false;
   bool check_eps_inv = false;
   bool pa = false;
   const char *device_config = "cpu";
   const char *eqdsk_file = "";
   const char *portbc_file = "";

   OptionsParser args(argc, argv);
   args.AddOption(&logo, "-logo", "--print-logo", "-no-logo",
                  "--no-print-logo", "Print logo and exit.");
   args.AddOption(&mesh_file, "-m", "--mesh",
                  "Mesh file to use.");
   args.AddOption(&mesh_order, "-mo", "--mesh-order",
                  "Geometry order for cylindrically symmetric mesh.");
   args.AddOption(&cyl, "-cyl", "--cylindrical-coords", "-cart",
                  "--cartesian-coords",
                  "Cartesian (x, y, z) coordinates or "
                  "Cylindrical (z, rho, phi).");
   args.AddOption(&per_y, "-per-y", "--periodic-in-y", "-no-per-y",
                  "--not-periodic-in-y",
                  "The input mesh is periodic in the y-direction.");
   args.AddOption(&ser_ref_levels, "-rs", "--refine-serial",
                  "Number of times to refine the mesh uniformly in serial.");
   args.AddOption(&amr_stix, "-amr-stix", "--init-amr-stix", "-no-amr-stix",
                  "--no-init-amr-stix",
                  "Initial AMR to capture Stix S or P coefficient.");
   args.AddOption(&amr_coef, "-amr-coef", "--init-amr-coef",
                  "Choose which Stix coef to refine, 0 - S, 1 - P.");
   args.AddOption(&init_amr_tol, "-iatol", "--init-amr-tol",
                  "Initial AMR tolerance.");
   args.AddOption(&init_amr_max_its, "-iamit", "--init-amr-max-its",
                  "Initial AMR Maximum Number of Iterations.");
   args.AddOption(&init_amr_max_dofs, "-iamdof", "--init-amr-max-dofs",
                  "Initial AMR Maximum Number of DoFs.");
   args.AddOption(&order, "-o", "--order",
                  "Finite element order (polynomial degree).");
   // args.AddOption(&nspecies, "-ns", "--num-species",
   //               "Number of ion species.");
   args.AddOption(&freq, "-f", "--frequency",
                  "Frequency in Hertz (of course...)");
   args.AddOption(&mdpt_data, "-mdpt-data", "--mesh-density-data-values",
                  "Input density data.");
   args.AddOption(&dp_rz_data, "-dp-rz-data", "--density-rz-data",
                  "Scattered density data file (columns: R Z value), "
                  "used by density profile type 24 (SCATTERED_RZ).");
   args.AddOption((int*)&dpt_def, "-dp", "--density-profile",
                  "Density Profile Type (for ions): \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine, "
                  "24 - Scattered RZ data (see -dp-rz-data).");
   args.AddOption(&dpp_def, "-dpp", "--density-profile-params",
                  "Density Profile Parameters:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&dpa_vac, "-dpa-vac", "-vacuum-density-profile-attr",
                  "Density Profile Vacuum Attributes");
   args.AddOption((int*)&dpt_vac, "-dp-vac", "--vacuum-density-profile",
                  "Density Profile Type (for ions) in Vacuum: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&dpp_vac, "-dpp-vac", "--vacuum-density-profile-params",
                  "Density Profile Parameters in Vacuum:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&dpa_sol, "-dpa-sol", "-sol-density-profile-attr",
                  "Density Profile Scrape-off Layer Attributes");
   args.AddOption((int*)&dpt_sol, "-dp-sol", "--sol-density-profile",
                  "Density Profile Type (for ions) in Scrape-off Layer: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&dpp_sol, "-dpp-sol", "--sol-density-profile-params",
                  "Density Profile Parameters in Scrape-off Layer:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&dpa_cor, "-dpa-core", "-core-density-profile-attr",
                  "Density Profile Core Attributes");
   args.AddOption((int*)&dpt_cor, "-dp-core", "--core-density-profile",
                  "Density Profile Type (for ions) in Core region: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&dpp_cor, "-dpp-core", "--core-density-profile-params",
                  "Density Profile Parameters in Core region:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption((int*)&bpt, "-bp", "--Bfield-profile",
                  "BField Profile Type: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&bpp, "-bpp", "--Bfield-profile-params",
                  "BField Profile Parameters:\n"
                  "  B_P: value at -1, value at 1, "
                  "radius in x, radius in y, location of center, Bz, placeholder.");
   args.AddOption(&mtpt_data, "-mtpt-data", "--mesh-temperature-data-values",
                  "Input temperature data.");
   args.AddOption(&tp_rz_data, "-tp-rz-data", "--temperature-rz-data",
                  "Scattered temperature data file (columns: R Z value), "
                  "used by temperature profile type 24 (SCATTERED_RZ).");
   args.AddOption((int*)&tpt_def, "-tp", "--temperature-profile",
                  "Temperature Profile Type: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyperbolic Tangent, 3 - Elliptic Cosine, "
                  "24 - Scattered RZ data (see -tp-rz-data).");
   args.AddOption(&tpp_def, "-tpp", "--temperature-profile-params",
                  "Temperature Profile Parameters: \n"
                  "   CONSTANT: temperature value \n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&tpa_vac, "-tpa-vac", "-vac-temp-profile-attr",
                  "Temperature Profile (for ions) in Vacuum");
   args.AddOption((int*)&tpt_vac, "-tp-vac", "--vac-temp-profile",
                  "Temperature Profile Type (for ions) in Vacuum: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&tpp_vac, "-tpp-vac", "--vac-temp-profile-params",
                  "Temperature Profile Parameters in Vacuum:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&tpa_sol, "-tpa-sol", "-sol-temp-profile-attr",
                  "Temperature Profile Scrape-off Layer Attributes");
   args.AddOption((int*)&tpt_sol, "-tp-sol", "--sol-temp-profile",
                  "Temperature Profile Type (for ions) in Scrape-off Layer: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&tpp_sol, "-tpp-sol", "--sol-temp-profile-params",
                  "Temperature Profile Parameters in Scrape-off Layer:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&tpa_cor, "-tpa-core", "-core-temp-profile-attr",
                  "Temperature Profile Core Attributes");
   args.AddOption((int*)&tpt_cor, "-tp-core", "--core-temp-profile",
                  "Temperature Profile Type (for ions) in Core region: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&tpp_cor, "-tpp-core", "--core-temp-profile-params",
                  "Temperature Profile Parameters in Core region:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption((int*)&nept, "-nep", "--electron-collision-profile",
                  "Electron Collisions Profile Type: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyperbolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&nepp, "-nepp", "--electron-collisions-profile-params",
                  "Electron Collisions Profile Parameters: \n"
                  "   CONSTANT: temperature value \n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&nepa_vac, "-nepa-vac", "-vac-ne-profile-attr",
                  "Electron Collisions Profile in Vacuum");
   args.AddOption((int*)&nept_vac, "-nep-vac", "--vac-ne-profile",
                  "Electron Collisions Profile Type in Vacuum: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&nepp_vac, "-nepp-vac", "--vac-ne-profile-params",
                  "Electron Collisions Profile Parameters in Vacuum:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&nepa_sol, "-nepa-sol", "-sol-ne-profile-attr",
                  "Electron Collisions Profile Scrape-off Layer Attributes");
   args.AddOption((int*)&nept_sol, "-nep-sol", "--sol-ne-profile",
                  "Electron Collisions Profile Type in Scrape-off Layer: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&nepp_sol, "-nepp-sol", "--sol-ne-profile-params",
                  "Electron Collisions Profile Parameters in Scrape-off Layer:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&nepa_cor, "-nepa-core", "-core-ne-profile-attr",
                  "Electron Collisions Profile Core Attributes");
   args.AddOption((int*)&nept_cor, "-nep-core", "--core-ne-profile",
                  "Electron Collisions Profile Type (for ions) in Core region: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&nepp_cor, "-nepp-core", "--core-ne-profile-params",
                  "Electron Collisions Profile Parameters in Core region:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption((int*)&nipt, "-nip", "--ion-collision-profile",
                  "Ion Collisions Profile Type: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyperbolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&nipp, "-nipp", "--ion-collisions-profile-params",
                  "Ion Collisions Profile Parameters: \n"
                  "   CONSTANT: temperature value \n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&nipa_vac, "-nipa-vac", "-vac-ni-profile-attr",
                  "Ion Collisions Profile (for ions) in Vacuum");
   args.AddOption((int*)&nipt_vac, "-nip-vac", "--vac-ni-profile",
                  "Ion Collisions Profile Type (for ions) in Vacuum: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&nipp_vac, "-nipp-vac", "--vac-ni-profile-params",
                  "Ion Collisions Profile Parameters in Vacuum:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&nipa_sol, "-nipa-sol", "-sol-ni-profile-attr",
                  "Ion Collisions Profile Scrape-off Layer Attributes");
   args.AddOption((int*)&nipt_sol, "-nip-sol", "--sol-ni-profile",
                  "Ion Collisions Profile Type (for ions) in Scrape-off Layer: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&nipp_sol, "-nipp-sol", "--sol-ni-profile-params",
                  "Ion Collisions Profile Parameters in Scrape-off Layer:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&nipa_cor, "-nipa-core", "-core-ni-profile-attr",
                  "Ion Collisions Profile Core Attributes");
   args.AddOption((int*)&nipt_cor, "-nip-core", "--core-ni-profile",
                  "Ion Collisions Profile Type (for ions) in Core region: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyprebolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&nipp_cor, "-nipp-core", "--core-ni-profile-params",
                  "Ion Collisions Profile Parameters in Core region:\n"
                  "   CONSTANT: density value\n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption((int*)&tipt, "-tip", "--min-ion-temp-profile",
                  "Minority Ion Temperature Profile Type: \n"
                  "0 - Constant, 1 - Constant Gradient, "
                  "2 - Hyperbolic Tangent, 3 - Elliptic Cosine.");
   args.AddOption(&tipp, "-tipp", "--min-ion-temp-profile-params",
                  "Minority Ion Temperature Profile Parameters: \n"
                  "   CONSTANT: temperature value \n"
                  "   GRADIENT: value, location, gradient (7 params)\n"
                  "   TANH:     value at 0, value at 1, skin depth, "
                  "location of 0 point, unit vector along gradient, "
                  "   ELLIPTIC_COS: value at -1, value at 1, "
                  "radius in x, radius in y, location of center.");
   args.AddOption(&nuprof, "-nuprof", "--collisional-profile",
                  "Temperature Profile Type: \n"
                  "0 - Standard e-i Collision Freq, 1 - Custom Freq.");
   args.AddOption(&res_lim, "-res-lim", "--resonance-limiter",
                  "Resonance limit factor [0,1).");
   args.AddOption(&wave_type, "-w", "--wave-type",
                  "Wave type: 'R' - Right Circularly Polarized, "
                  "'L' - Left Circularly Polarized, "
                  "'O' - Ordinary, 'X' - Extraordinary, "
                  "'J' - Current Slab (in conjunction with -slab), "
                  "'Z' - Zero");
   args.AddOption(&kVec, "-k-vec", "--phase-vector",
                  "Phase shift vector across periodic directions."
                  " For complex phase shifts input 3 real phase shifts "
                  "followed by 3 imaginary phase shifts");
   args.AddOption(&nphitherm, "-nphitherm", "--nphithermal",
                  "N_parallel to use for thermal dielectric.");
   args.AddOption(&msa_n, "-ns", "--num-straps","");
   args.AddOption(&msa_p, "-sp", "--strap-params","");
   args.AddOption(&msa_c, "-sc", "--strap-currents","");
   //args.AddOption(&numbers, "-num", "--number-densites",
   //               "Number densities of the various species");
   args.AddOption(&charges, "-q", "--charges",
                  "Charges of the various species "
                  "(in units of electron charge)");
   //args.AddOption(&masses, "-mass", "--masses",
   //               "Masses of the various species (in amu)");
   args.AddOption(&minority, "-min", "--minority",
                  "Minority Ion Species: charge, mass (amu), concentration."
                  " Concentration being: n_min/n_e");
   args.AddOption(&prec, "-pc", "--precond",
                  "Preconditioner: 1 - Diagonal Scaling, 2 - ParaSails, "
                  "3 - Euclid, 4 - AMS");
   args.AddOption(&sol, "-s", "--solver",
                  "Solver: 1 - GMRES, 2 - FGMRES, 3 - MINRES"
#ifdef MFEM_USE_SUPERLU
                  ", 4 - SuperLU"
#endif
#ifdef MFEM_USE_STRUMPACK
                  ", 5 - STRUMPACK"
#endif
                 );
   args.AddOption(&solOpts.maxIter, "-sol-it", "--solver-iterations",
                  "Maximum number of solver iterations.");
   args.AddOption(&solOpts.kDim, "-sol-k-dim", "--solver-krylov-dimension",
                  "Krylov space dimension for GMRES and FGMRES.");
   args.AddOption(&solOpts.relTol, "-sol-tol", "--solver-tolerance",
                  "Relative tolerance for GMRES or FGMRES.");
   args.AddOption(&solOpts.absTol, "-sol-abs-tol",
                  "--solver-absolute-tolerance",
                  "Absolute tolerance for GMRES or FGMRES.");
   args.AddOption(&solOpts.printLvl, "-sol-prnt-lvl", "--solver-print-level",
                  "Logging level for solvers.");
   args.AddOption(&solOpts.euLvl, "-eu-lvl", "--euclid-level",
                  "Euclid factorization level for ILU(k).");
   args.AddOption(&pw_eta_, "-pwz", "--piecewise-eta",
                  "Piecewise values of Impedance (one value per abc surface)");
   /*
   args.AddOption(&pw_eta_re_, "-pwz-r", "--piecewise-eta-r",
                  "Piecewise values of Real part of Complex Impedance "
                  "(one value per abc surface)");
   args.AddOption(&pw_eta_im_, "-pwz-i", "--piecewise-eta-i",
                  "Piecewise values of Imaginary part of Complex Impedance "
                  "(one value per abc surface)");
   */
   args.AddOption(&rod_params_, "-rod", "--rod_params",
                  "3D Vector Amplitude (Real x,y,z, Imag x,y,z), "
                  "2D Position, Radius");
   args.AddOption(&slab_params_, "-slab", "--slab_params",
                  "3D Vector Amplitude (Real x,y,z, Imag x,y,z), "
                  "2D Position, 2D Size");
   args.AddOption(&slab_profile_, "-slab-prof", "--slab_profile",
                  "0 (Constant) or 1 (Sin Function)");
   args.AddOption(&curve_params_, "-curve", "--curve_params",
                  "2D Vector Amplitude (Real theta,phi, theta,phi)");
   args.AddOption(&vol_profile_, "-vol-prof", "--vol_profile",
                  "0 (Constant) or 1 (Sin Function)");
   args.AddOption(&abcs, "-abcs", "--absorbing-bc-surf",
                  "Absorbing Boundary Condition Surfaces");
   args.AddOption(&sbca, "-sbcs", "--sheath-bc-surf",
                  "Sheath Boundary Condition Surfaces");
   args.AddOption(&peca, "-pecs", "--pec-bc-surf",
                  "Perfect Magnetic Conductor Boundary Condition Surfaces");
   args.AddOption(&dbcaw, "-dbcs-pw", "--dirichlet-bc-pw-surf",
                  "Dirichlet Boundary Condition Surfaces Using Plane Wave");
   args.AddOption(&dbca1, "-dbcs1", "--dirichlet-bc-1-surf",
                  "Dirichlet Boundary Condition Surfaces Using Value 1");
   args.AddOption(&dbca2, "-dbcs2", "--dirichlet-bc-2-surf",
                  "Dirichlet Boundary Condition Surfaces Using Value 2");
   args.AddOption(&dbcv1, "-dbcv1", "--dirichlet-bc-1-vals",
                  "Dirichlet Boundary Condition Value 1 (v_x v_y v_z)"
                  " or (Re(v_x) Re(v_y) Re(v_z) Im(v_x) Im(v_y) Im(v_z))");
   args.AddOption(&dbcv2, "-dbcv2", "--dirichlet-bc-2-vals",
                  "Dirichlet Boundary Condition Value 2 (v_x v_y v_z)"
                  " or (Re(v_x) Re(v_y) Re(v_z) Im(v_x) Im(v_y) Im(v_z))");
   args.AddOption(&dbcas, "-dbcs-msa", "--dirichlet-bc-straps",
                  "Dirichlet Boundary Condition Surfaces Using "
                  "Multi-Strap Antenna");
   args.AddOption(&nbca1, "-nbcs1", "--neumann-bc-1-surf",
                  "Neumann Boundary Condition Surfaces Using Value 1");
   args.AddOption(&nbca2, "-nbcs2", "--neumann-bc-2-surf",
                  "Neumann Boundary Condition Surfaces Using Value 2");
   args.AddOption(&nbcaw, "-nbcs-pw", "--neumann-bc-pw-surf",
                  "Neumann Boundary Condition Surfaces Using Plane Wave");
   args.AddOption(&nbcv1, "-nbcv1", "--neumann-bc-1-vals",
                  "Neuamnn Boundary Condition (surface current) "
                  "Value 1 (v_x v_y v_z) or "
                  "(Re(v_x) Re(v_y) Re(v_z) Im(v_x) Im(v_y) Im(v_z))");
   args.AddOption(&nbcv2, "-nbcv2", "--neumann-bc-2-vals",
                  "Neumann Boundary Condition (surface current) "
                  "Value 2 (v_x v_y v_z) or "
                  "(Re(v_x) Re(v_y) Re(v_z) Im(v_x) Im(v_y) Im(v_z))");
   args.AddOption(&portbca, "-portbca", "--port-bc-surf",
                  "Port Boundary Condition Surfaces");
   args.AddOption(&portbcv, "-portbcv", "--port-bc-vals",
                  "Port Boundary Condition Values, 10 per port: "
                  "V0 theta b a x0 y0 z0 nx ny nz "
                  "(n = unit normal pointing into the domain)");
   args.AddOption(&portbc_file, "-portbc", "--portbc-file",
                  "Port BC input file.");
   args.AddOption(&port_dbc, "-port-dbc", "--port-dirichlet",
                  "-port-matched", "--port-matched",
                  "Coax port type: Dirichlet tangential H (ideal current "
                  "source, reflecting) or matched TEM port (absorbing + "
                  "incident wave, default).");
   args.AddOption(&maxit, "-maxit", "--max-amr-iterations",
                  "Max number of iterations in the main AMR loop.");
   args.AddOption(&herm_conv, "-herm", "--hermitian", "-no-herm",
                  "--no-hermitian", "Use convention for Hermitian operators.");
   args.AddOption(&vis_u, "-vis-u", "--visualize-energy", "-no-vis-u",
                  "--no-visualize-energy",
                  "Enable or disable visualization of energy density.");
   args.AddOption(&visualization, "-vis", "--visualization", "-no-vis",
                  "--no-visualization",
                  "Enable or disable GLVis visualization.");
   args.AddOption(&visit, "-visit", "--visit", "-no-visit", "--no-visit",
                  "Enable or disable VisIt visualization.");
   args.AddOption(&visit_lod, "-visit-lod", "--visit-levels-of-detail",
                  "VisIt levels of detail (sub-samples per element edge); "
                  "default 2*order-1 to resolve the high-order power maps.");
   args.AddOption(&pml, "-pml", "--pml", "-no-pml", "--no-pml",
                  "Enable or disable Cartesian PML");
   args.AddOption(&thermal, "-warm", "--warm", "-cold", "--cold",
                  "Enable or disable thermal corrections to dielectric");
   args.AddOption(&nonTok, "-nonTok", "--nonTok", "-Tok", "--Tok",
                  "Enable or disable non tokamak k_|| for thermal dielectric: "
                  "with -warm, k_|| solves the warm parallel L-wave relation "
                  "k = (omega/c)|sqrt(L_warm(k))| at each point (cold L "
                  "away from the ion cyclotron resonances, finite through "
                  "them; evanescence rate where L < 0), then "
                  "k_|| = sqrt(k^2 + kfloor^2) with -nt-kfloor.");
   args.AddOption(&nt_kfloor, "-nt-kfloor", "--nonTok-kpar-floor",
                  "With -warm -nonTok: smooth lower bound on k_|| [1/m] "
                  "(keep >= -warm-kmin to avoid the 18 1/m fallback).");
   args.AddOption(&warm_kmin, "-warm-kmin", "--warm-kpar-min",
                  "With -warm: k_|| [1/m] below which the warm dielectric "
                  "falls back to 18 1/m (default 1). Use 0 with -nonTok "
                  "-nt-kfloor 0 to keep the physical k_||.");
   args.AddOption(&stix_frame, "-stix-frame", "--stix-frame",
                  "Toroidal reference of the Stix frame (warm k_perp "
                  "orientation and E+/E-): -1 auto (toroidal for -cyl, "
                  "-bp 5 B_EQDSK_POLOIDAL or -bp 9 B_MIR), 0 slab "
                  "(constant z), 1 toroidal (phi_hat about z; about y with "
                  "-zyx or B_MIR).");
   args.AddOption(&pa, "-pa", "--partial-assembly", "-no-pa",
                  "--no-partial-assembly", "Enable Partial Assembly.");
   args.AddOption(&device_config, "-d", "--device",
                  "Device configuration string, see Device::Configure().");
   args.AddOption(&eqdsk_file, "-eqdsk", "--eqdsk-file",
                  "G EQDSK input file.");
   args.AddOption(&coords3d,  "-zyx", "--zyxy", "-xzy", "--xzy",
                  "Sets 3D Cartesian coords in Cylindrical coords:"
                  "Z,Y,X -> R,Z,Phi (true) and X,Z,Y -> R,Z,Phi (false)");
   args.Parse();
   if (!args.Good())
   {
      if (Mpi::Root())
      {
         args.PrintUsage(cout);
      }
      return 1;
   }
   Device device(device_config);
   if (Mpi::Root())
   {
      device.Print();
   }
   if (logo)
   {
      return 1;
   }
   if (Mpi::Root())
   {
      device.Print();
   }

   if (dpp_def.Size() == 0)
   {
      dpp_def.SetSize(1);
      dpp_def[0] = 1.0e19;
   }

   if (nepp.Size() == 0)
   {
      nepp.SetSize(1);
      nepp[0] = 0;
   }
   if (nipp.Size() == 0)
   {
      nipp.SetSize(1);
      nipp[0] = 0;
   }
   if (tipp.Size() == 0)
   {
      tipp.SetSize(1);
      tipp[0] = 0;
   }

   if (bpp.Size() == 0)
   {
      bpt = BFieldProfile::CONSTANT;
      bpp.SetSize(3);
      bpp[0] = 0.0; bpp[1] = 0.1; bpp[2] = 0.0;
   }
   if (bpt == BFieldProfile::CONSTANT)
   {
      BVec = bpp;
   }

   // Warm k_parallel settings and the Stix frame (see cold_plasma_dielectric_coefs)
   SetNonTokKfloor(nt_kfloor);
   SetWarmKparMin(warm_kmin);
   if (nonTok && !thermal && Mpi::Root())
   {
      cout << "Warning: -nonTok only affects the warm dielectric; it has no "
              "effect without -warm." << endl;
   }
   {
      // Toroidal reference for axisymmetric geometries: -cyl, an EQDSK
      // poloidal field (axis z, or y with -zyx) or the mirror profile B_MIR
      // (always axis y: R = sqrt(x^2 + z^2), Z = y). Slab otherwise; this
      // includes B_TOR, whose field is along phi_hat itself (the constant z
      // reference then gives k_perp along R), and B_WHAM (x-y slab layout).
      bool toroidal = (stix_frame == 1);
      if (stix_frame < 0)
      {
         toroidal = cyl ||
                    bpt == BFieldProfile::B_EQDSK_POLOIDAL ||
                    bpt == BFieldProfile::B_MIR;
      }
      int axis = -1;
      if (toroidal)
      {
         axis = (bpt == BFieldProfile::B_MIR || (coords3d && !cyl)) ? 1 : 2;
      }
      SetStixFrameToroidalAxis(axis);
      if (Mpi::Root())
      {
         cout << "Stix frame reference: "
              << (axis == 2 ? "phi_hat about z" :
                  axis == 1 ? "phi_hat about y" : "constant z (slab)") << endl;
      }
   }

   if (charges.Size() == 0)
   {
      if (minority.Size() == 0)
      {
         charges.SetSize(2);
         charges[0] = -1.0;
         charges[1] =  1.0;

         masses.SetSize(2);
         masses[0] = me_u_;
         masses[1] = 2.01410178;
      }
      else
      {
         charges.SetSize(3);
         charges[0] = -1.0;
         charges[1] =  1.0;
         charges[2] = minority[0];

         masses.SetSize(3);
         masses[0] = me_u_;
         masses[1] = 2.01410178;
         masses[2] = minority[1];
      }
   }
   if (minority.Size() == 0)
   {
      // Single ion species (set to D)
      if (charges.Size() == 2)
      {
         numbers.SetSize(2);
         masses.SetSize(2);
         masses[0] = me_u_;
         masses[1] = 2.01410178;
         switch (dpt_def)
         {
            case PlasmaProfile::CONSTANT:
               numbers[0] = dpp_def[0];
               numbers[1] = dpp_def[0];
               break;
            case PlasmaProfile::GRADIENT:
               numbers[0] = dpp_def[0];
               numbers[1] = dpp_def[0];
               break;
            default:
               numbers[0] = 1.0e19;
               numbers[1] = 1.0e19;
               break;
         }
      }
      // Two ion species (set to D and T)
      else
      {
         numbers.SetSize(3);
         masses.SetSize(3);
         masses[0] = me_u_;
         masses[1] = 2.01410178;
         masses[2] = 3.01604928;
         switch (dpt_def)
         {
            case PlasmaProfile::CONSTANT:
               numbers[0] = dpp_def[0];
               numbers[1] = 0.5*dpp_def[0];
               numbers[2] = 0.5*dpp_def[0];
               break;
            case PlasmaProfile::GRADIENT:
               numbers[0] = dpp_def[0];
               numbers[1] = 0.5*dpp_def[0];
               numbers[2] = 0.5*dpp_def[0];
               break;
            default:
               numbers[0] = 1.0e19;
               numbers[1] = 0.5*1.0e19;
               numbers[2] = 0.5*1.0e19;
               break;
         }
      }
   }
   if (minority.Size() > 0)
   {
      // Single bulk ion species (set to D) + minority species
      if (charges.Size() == 2)
      {
         temp_charges.SetSize(3);
         temp_charges[0] = charges[0];
         temp_charges[1] = charges[1];
         temp_charges[2] = minority[0];
         charges.SetSize(3);
         charges = temp_charges;

         numbers.SetSize(3);
         masses.SetSize(3);
         masses[0] = me_u_;
         masses[1] = 2.01410178;
         masses[2] = minority[1];
         switch (dpt_def)
         {
            case PlasmaProfile::CONSTANT:
               numbers[0] = dpp_def[0];
               numbers[1] = (1.0-minority[0]*minority[2])*dpp_def[0];
               numbers[2] = minority[2]*dpp_def[0];
               break;
            case PlasmaProfile::GRADIENT:
               numbers[0] = dpp_def[0];
               numbers[1] = (1.0-minority[0]*minority[2])*dpp_def[0];
               numbers[2] = minority[2]*dpp_def[0];
               break;
            default:
               numbers[0] = 1.0e19;
               numbers[1] = (1.0-minority[0]*minority[2])*1.0e19;
               numbers[2] = minority[2]*1.0e19;
               break;
         }
      }
      // Two bulk ion species (set to D and T) + minority species 
      else
      {
         temp_charges.SetSize(4);
         temp_charges[0] = charges[0];
         temp_charges[1] = charges[1];
         temp_charges[2] = charges[2];
         temp_charges[3] = minority[0];
         charges.SetSize(4);
         charges = temp_charges;

         numbers.SetSize(4);
         masses.SetSize(4);
         masses[0] = me_u_;
         masses[1] = 2.01410178;
         masses[2] = 3.01604928;
         masses[3] = minority[1];
         switch (dpt_def)
         {
            case PlasmaProfile::CONSTANT:
               numbers[0] = dpp_def[0];
               numbers[1] = 0.5*(1.0-minority[0]*minority[2])*dpp_def[0];
               numbers[2] = 0.5*(1.0-minority[0]*minority[2])*dpp_def[0];
               numbers[3] = minority[2]*dpp_def[0];
               break;
            case PlasmaProfile::GRADIENT:
               numbers[0] = dpp_def[0];
               numbers[1] = 0.5*(1.0-minority[0]*minority[2])*dpp_def[0];
               numbers[2] = 0.5*(1.0-minority[0]*minority[2])*dpp_def[0];
               numbers[3] = minority[2]*dpp_def[0];
               break;
            default:
               numbers[0] = 1.0e19;
               numbers[1] = 0.5*(1.0-minority[0]*minority[2])*1.0e19;
               numbers[2] = 0.5*(1.0-minority[0]*minority[2])*1.0e19;
               numbers[3] = minority[2]*1.0e19;
               break;
         }
      }
   }
   if (temps.Size() == 0)
   {
      temps.SetSize(numbers.Size());
      if (tpp_def.Size() == 0)
      {
         tpp_def.SetSize(1);
         tpp_def[0] = 1.0e3;
         for (int i=0; i<numbers.Size(); i++) {temps[i] = tpp_def[0];}
      }
      else
      {
         switch (tpt_def)
         {
            case PlasmaProfile::CONSTANT:
               for (int i=0; i<numbers.Size(); i++) {temps[i] = tpp_def[0];}
               break;
            case PlasmaProfile::GRADIENT:
               for (int i=0; i<numbers.Size(); i++) {temps[i] = tpp_def[0];}
               break;
            default:
               for (int i=0; i<numbers.Size(); i++) {temps[i] = 1e3;}
               break;
         }
      }
   }

   double omega = 2.0 * M_PI * freq;
   if (kVec.Size() != 0)
   {
      phase_shift = true;
   }

   if (Mpi::Root())
   {
      args.PrintOptions(cout);
   }

   ComplexOperator::Convention conv =
      herm_conv ? ComplexOperator::HERMITIAN : ComplexOperator::BLOCK_SYMMETRIC;

   if (Mpi::Root())
   {
      double lam0 = c0_ / freq;
      double Bmag = 5.4; //BVec.Norml2();
      double kvecmag = kVec.Norml2();
      double Rval = 0.0;
      double Lval = 0.0;

      std::complex<double> S = S_cold_plasma(omega, kvecmag, Bmag, nue, nui, numbers,
                                             charges, masses, temps, Ti, nuprof, res_lim,
                                             Rval,Lval);
      std::complex<double> P = P_cold_plasma(omega, kvecmag, nue, nui, numbers,
                                             charges, masses, temps, Ti, nuprof);
      std::complex<double> D = D_cold_plasma(omega, kvecmag, Bmag, nue, nui, numbers,
                                             charges, masses, temps, Ti, nuprof, res_lim,
                                             Rval,Lval);
      std::complex<double> R = R_cold_plasma(omega, Bmag, nue, nui, numbers,
                                             charges, masses, temps, Ti, nuprof);
      std::complex<double> L = L_cold_plasma(omega, Bmag, nue, nui, numbers,
                                             charges, masses, temps, Ti, nuprof, res_lim);

      cout << "\nConvenient Terms:\n";
      cout << "R = " << R << ",\tL = " << L << endl;
      cout << "S = " << S << ",\tD = " << D << ",\tP = " << P << endl;

      cout << "\nSpecies Properties (number, charge, mass):\n";
      for (int i=0; i<numbers.Size(); i++)
      {
         cout << numbers[i] << '\t' << charges[i] << '\t' << masses[i] << '\n';
      }
      cout << "\nPlasma and Cyclotron Frequencies by Species (GHz):\n";
      for (int i=0; i<numbers.Size(); i++)
      {
         cout << omega_p(numbers[i], charges[i], masses[i]) / (2.0e9 * M_PI)
              << '\t'
              << omega_c(Bmag, charges[i], masses[i]) / (2.0e9 * M_PI) << '\n';
      }

      cout << "\nWavelengths (meters):\n";
      cout << "   Free Space Wavelength: " << lam0 << '\n';
      /*
      if (S < D)
      {
         cout << "   Decaying L mode:       " << lam0 / sqrt(D-S) << '\n';
      }
      else
      {
         cout << "   Oscillating L mode:    " << lam0 / sqrt(S-D) << '\n';
      }
      if (S < - D)
      {
         cout << "   Decaying R mode:       " << lam0 / sqrt(-S-D) << '\n';
      }
      else
      {
         cout << "   Oscillating R mode:    " << lam0 / sqrt(S+D) << '\n';
      }
      if (P < 0)
      {
         cout << "   Decaying O mode:       " << lam0 / sqrt(-P) << '\n';
      }
      else
      {
         cout << "   Oscillating O mode:    " << lam0 / sqrt(P) << '\n';
      }
      if ((S * S - D * D) / S < 0)
      {
         cout << "   Decaying X mode:       " << lam0 * sqrt(-S/(S*S-D*D))
              << '\n';
      }
      else
      {
         cout << "   Oscillating X mode:    " << lam0 * sqrt(S/(S*S-D*D))
              << '\n';
      }
      */
      cout << endl;
   }

   // Read the (serial) mesh from the given mesh file on all processors.  We
   // can handle triangular, quadrilateral, tetrahedral, hexahedral, surface
   // and volume meshes with the same code.
   if ( Mpi::Root() && logging > 0 ) 
   { 
      cout << "Building Mesh ..." << endl; 
   }

   tic_toc.Clear();
   tic_toc.Start();

   Mesh * mesh = new Mesh(mesh_file, 1, 1);

   tic_toc.Stop();

   if (Mpi::Root() && logging > 0 )
   {
      cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
   }

   // Ensure that quad and hex meshes are treated as non-conforming.
   /*
   if (maxit > 1 || amr_stix)
   {
      mesh->EnsureNCMesh();
   }
   */

   // Define a parallel mesh by a partitioning of the serial mesh. Refine
   // this mesh further in parallel to increase the resolution. Once the
   // parallel mesh is defined, the serial mesh can be deleted.
   if ( Mpi::Root() && logging > 0 )
   { cout << "Building Parallel Mesh ..." << endl; }
   ParMesh pmesh(MPI_COMM_WORLD, *mesh);
   delete mesh;

   if (Mpi::Root())
   {
      cout << "Starting initialization." << endl;
   }

   H1_ParFESpace H1FESpace(&pmesh, order, pmesh.Dimension());
   H1_ParFESpace H1VFESpace(&pmesh, order, pmesh.Dimension(),
                            BasisType::GaussLobatto, 3);
   ND_ParFESpace HCurlFESpace(&pmesh, order, pmesh.Dimension());
   RT_ParFESpace HDivFESpace(&pmesh, order, pmesh.Dimension());
   L2_ParFESpace L2FESpace(&pmesh, order, pmesh.Dimension(),
                           BasisType::GaussLobatto, 3);

   ParGridFunction BField(&HDivFESpace);
   ParGridFunction temperature_gf;
   ParGridFunction density_gf;
   ParGridFunction nue_gf(&H1FESpace);
   ParGridFunction nui_gf(&H1FESpace);
   ParGridFunction iontemp_gf(&H1FESpace);

   ParGridFunction exx_r_gf(&L2FESpace);
   ParGridFunction exy_r_gf(&L2FESpace);
   ParGridFunction exz_r_gf(&L2FESpace);
   ParGridFunction eyx_r_gf(&L2FESpace);
   ParGridFunction eyy_r_gf(&L2FESpace);
   ParGridFunction eyz_r_gf(&L2FESpace);
   ParGridFunction ezx_r_gf(&L2FESpace);
   ParGridFunction ezy_r_gf(&L2FESpace);
   ParGridFunction ezz_r_gf(&L2FESpace);

   ParGridFunction exx_i_gf(&L2FESpace);
   ParGridFunction exy_i_gf(&L2FESpace);
   ParGridFunction exz_i_gf(&L2FESpace);
   ParGridFunction eyx_i_gf(&L2FESpace);
   ParGridFunction eyy_i_gf(&L2FESpace);
   ParGridFunction eyz_i_gf(&L2FESpace);
   ParGridFunction ezx_i_gf(&L2FESpace);
   ParGridFunction ezy_i_gf(&L2FESpace);
   ParGridFunction ezz_i_gf(&L2FESpace);

   G_EQDSK_Data *eqdsk = NULL;
   {
      named_ifgzstream ieqdsk(eqdsk_file);
      if (ieqdsk)
      {
         eqdsk = new G_EQDSK_Data(ieqdsk);
         if (Mpi::Root())
         {
            eqdsk->PrintInfo();
            if (logging > 0)
            {
               eqdsk->DumpGnuPlotData("stix3d_dh_eqdsk");
            }
         }
      }
   }

   Interp_Data *interp_DENdata = NULL;
   Interp_Data *interp_TEMPdata = NULL;

   {
      named_ifgzstream idendata(mdpt_data);
      named_ifgzstream itempdata(mtpt_data);
      if (idendata)
      {
         interp_DENdata = new Interp_Data(idendata);
         if (Mpi::Root())
         {
            interp_DENdata->PrintInfo();
         }
      }
      if (itempdata)
      {
         interp_TEMPdata = new Interp_Data(itempdata);
      }
   }

   ScatteredRZData *scattered_DENdata = NULL;
   ScatteredRZData *scattered_TEMPdata = NULL;

   {
      // Every rank reads the full file; each rank only evaluates it at
      // its own DOFs during ProjectCoefficient.
      named_ifgzstream idenrz(dp_rz_data);
      named_ifgzstream itemprz(tp_rz_data);
      if (idenrz)
      {
         scattered_DENdata = new ScatteredRZData(idenrz);
         if (Mpi::Root()) { scattered_DENdata->PrintInfo(); }
      }
      if (itemprz)
      {
         scattered_TEMPdata = new ScatteredRZData(itemprz);
         if (Mpi::Root()) { scattered_TEMPdata->PrintInfo(); }
      }
   }

   BFieldProfile::CoordSystem b_coord_sys =
      cyl ? BFieldProfile::POLOIDAL : BFieldProfile::CARTESIAN_3D;
   BFieldProfile BCoef(bpt, bpp, true, false, b_coord_sys, coords3d, eqdsk);
   BFieldProfile BUnitCoef(bpt, bpp, true, true, b_coord_sys, coords3d, eqdsk);

   BField.ProjectCoefficient(BCoef);

   PlasmaProfile::CoordSystem coord_sys =
      cyl ? PlasmaProfile::POLOIDAL : PlasmaProfile::CARTESIAN_3D;

   PlasmaProfile TiCoef(tipt, tipp, true, coord_sys, coords3d, eqdsk);
   iontemp_gf.ProjectCoefficient(TiCoef);

   int size_h1 = H1FESpace.GetVSize();
   int size_l2 = L2FESpace.GetVSize();

   Array<int> density_offsets(numbers.Size() + 1);
   Array<int> temperature_offsets(numbers.Size() + 2);

   density_offsets[0] = 0;
   temperature_offsets[0] = 0;
   temperature_offsets[1] = size_h1;

   for (int i=1; i<=numbers.Size(); i++)
   {
      density_offsets[i]     = density_offsets[i - 1] + size_l2;
      temperature_offsets[i + 1] = temperature_offsets[i] + size_h1;
   }

   BlockVector density(density_offsets);
   BlockVector temperature(temperature_offsets);

   if (Mpi::Root())
   {
      cout << "Creating plasma profile." << endl;
   }

   PlasmaProfile TeCoef(tpt_def, tpp_def, true, coord_sys, coords3d, eqdsk,
                        interp_TEMPdata, scattered_TEMPdata);
   if (tpa_vac.Size() > 0)
   {
      TeCoef.SetParams(tpa_vac, tpt_vac, tpp_vac);
   }
   if (tpa_sol.Size() > 0)
   {
      TeCoef.SetParams(tpa_sol, tpt_sol, tpp_sol);
   }
   if (tpa_cor.Size() > 0)
   {
      TeCoef.SetParams(tpa_cor, tpt_cor, tpp_cor);
   }

   PlasmaProfile rhoCoef(dpt_def, dpp_def, true, coord_sys, coords3d, eqdsk,
                         interp_DENdata, scattered_DENdata);
   if (dpa_vac.Size() > 0)
   {
      rhoCoef.SetParams(dpa_vac, dpt_vac, dpp_vac);
   }
   if (dpa_sol.Size() > 0)
   {
      rhoCoef.SetParams(dpa_sol, dpt_sol, dpp_sol);
   }
   if (dpa_cor.Size() > 0)
   {
      rhoCoef.SetParams(dpa_cor, dpt_cor, dpp_cor);
   }

   PlasmaProfile nueCoef(nept, nepp, true, coord_sys, coords3d, eqdsk);
   if (nepa_vac.Size() > 0)
   {
      nueCoef.SetParams(nepa_vac, nept_vac, nepp_vac);
   }
   if (nepa_sol.Size() > 0)
   {
      nueCoef.SetParams(nepa_sol, nept_sol, nepp_sol);
   }
   if (nepa_cor.Size() > 0)
   {
      nueCoef.SetParams(nepa_cor, nept_cor, nepp_cor);
   }

   nue_gf.ProjectCoefficient(nueCoef);

   PlasmaProfile nuiCoef(nipt, nipp, true, coord_sys, coords3d, eqdsk);
   if (nipa_vac.Size() > 0)
   {
      nuiCoef.SetParams(nipa_vac, nipt_vac, nipp_vac);
   }
   if (nipa_sol.Size() > 0)
   {
      nuiCoef.SetParams(nipa_sol, nipt_sol, nipp_sol);
   }
   if (nipa_cor.Size() > 0)
   {
      nuiCoef.SetParams(nipa_cor, nipt_cor, nipp_cor);
   }

   nui_gf.ProjectCoefficient(nuiCoef);

   // Every block holds the same profile (density scaled per species), so
   // project once into block 0 and copy. This avoids re-evaluating
   // expensive coefficients (e.g. SCATTERED_RZ) once per species.
   temperature_gf.MakeRef(&H1FESpace, temperature.GetBlock(0).GetMemory());
   temperature_gf.ProjectCoefficient(TeCoef);
   for (int i=1; i<=numbers.Size(); i++)
   {
      temperature.GetBlock(i) = temperature.GetBlock(0);
   }
   density_gf.MakeRef(&L2FESpace, density.GetBlock(0).GetMemory());
   density_gf.ProjectCoefficient(rhoCoef);
   for (int i=1; i<charges.Size(); i++)
   {
      density.GetBlock(i) = density.GetBlock(0);
      density.GetBlock(i) *= numbers[i]/numbers[0];
   }

   ColdPlasmaPlaneWaveH HReCoef(wave_type[0], omega, BVec,
                                numbers, charges, masses, temps,
                                nuprof, res_lim, true);
   ColdPlasmaPlaneWaveH HImCoef(wave_type[0], omega, BVec,
                                numbers, charges, masses, temps,
                                nuprof, res_lim, false);

   ColdPlasmaPlaneWaveE EReCoef(wave_type[0], omega, BVec,
                                numbers, charges, masses, temps,
                                nuprof, res_lim, true);
   ColdPlasmaPlaneWaveE EImCoef(wave_type[0], omega, BVec,
                                numbers, charges, masses, temps,
                                nuprof, res_lim, false);

   if (wave_type[0] != ' ')
   {
      Vector kr(3), ki(3);
      HReCoef.GetWaveVector(kr, ki);

      if (Mpi::Root())
      {
         mfem::out << "Plane wave propagation vector: ("
                << complex<double>(kr(0),ki(0)) << ","
                << complex<double>(kr(1),ki(1)) << ","
                << complex<double>(kr(2),ki(2)) << ")" << endl;

      }

      if (!phase_shift)
      {
         kVec.SetSize(6);
         kVec = 0.0;

         if (per_y)
         {
            kVec[1] = kr[1];
            kVec[4] = ki[1];
         }

         kVec[2] = kr[2];
         kVec[5] = ki[2];

         phase_shift = true;
      }
      else if (kVec.Size() < 6)
      {
         kr = kVec;
         ki = 0.0;
         kVec.SetSize(6);
         for (int i=0; i<3; i++) { kVec[i] = kr[i]; }
         for (int i=0; i<3; i++) { kVec[3+i] = ki[i]; }
      }

      kReVec.SetDataAndSize(&kVec[0], 3);
      kImVec.SetDataAndSize(&kVec[3], 3);

      HReCoef.SetPhaseShift(kReVec, kImVec);
      HImCoef.SetPhaseShift(kReVec, kImVec);
      EReCoef.SetPhaseShift(kReVec, kImVec);
      EImCoef.SetPhaseShift(kReVec, kImVec);
   }
   else
   {
      // Default: no phase shift, k = 0.  Without this, kReVec/kImVec stay
      // empty when neither -k-vec nor -w is given, and the logging output
      // and k-vector coefficients below read through a null pointer.
      if (!phase_shift)
      {
         kReVec.SetSize(3); kReVec = 0.0;
         kImVec.SetSize(3); kImVec = 0.0;
      }
      else
      {
         if (kVec.Size() >= 3)
         {
            kReVec.SetDataAndSize(&kVec[0], 3);
         }
         else
         {
            kReVec.SetSize(3);
            kReVec = 0.0;
         }
         if (kVec.Size() >= 6)
         {
            kImVec.SetDataAndSize(&kVec[3], 3);
         }
         else
         {
            kImVec.SetSize(3);
            kImVec = 0.0;
         }
      }
   }

   if ( Mpi::Root() && logging > 0 )
   {
      mfem::out << "Setting phase shift of ("
         << complex<double>(kReVec[0],kImVec[0]) << ","
         << complex<double>(kReVec[1],kImVec[1]) << ","
         << complex<double>(kReVec[2],kImVec[2]) << ")" << endl;
   }

   VectorConstantCylCoefficient kReCoef(cyl, kReVec);
   VectorConstantCylCoefficient kImCoef(cyl, kImVec);

   ParComplexGridFunction kcomplex_gf(&H1VFESpace);
   kcomplex_gf.ProjectCoefficient(kReCoef, kImCoef);

   ParGridFunction k_gf(&H1VFESpace);
   k_gf.ProjectCoefficient(kReCoef);

   // Setting kparallel for thermal dielectric:
   KCoefficient kThermal(coords3d,nphitherm);
   //ConstantCoefficient kThermal(nphitherm);
   ParGridFunction ktherm_gf(&H1VFESpace);
   ktherm_gf.ProjectCoefficient(kThermal);

   if (amr_stix)
   {
      if (amr_coef == 1)
      {
         if (Mpi::Root())
         {
            cout << "Adapting mesh to Stix 'P' coefficient." << endl;
         }

         StixPCoef RePCoef(BField, k_gf, nue_gf, nui_gf, density, temperature,
                           iontemp_gf, L2FESpace, H1FESpace,
                           omega, charges, masses, nuprof, res_lim,
                           true, false, false);
         StixPCoef ImPCoef(BField, k_gf, nue_gf, nui_gf, density, temperature,
                           iontemp_gf, L2FESpace, H1FESpace,
                           omega, charges, masses, nuprof, res_lim,
                           false, false, false);

         L2_ParFESpace err_fes(&pmesh, 0, pmesh.Dimension());

         AdaptInitialMesh(pmesh, err_fes,
                          H1FESpace, H1VFESpace, HCurlFESpace, HDivFESpace, L2FESpace,
                          BCoef, kReCoef, rhoCoef, TeCoef, TiCoef,
                          nueCoef, nuiCoef, numbers,
                          size_h1, size_l2,
                          density_offsets, temperature_offsets,
                          density, temperature,
                          BField, k_gf, density_gf, temperature_gf, iontemp_gf,
                          nue_gf, nui_gf,
                          RePCoef, ImPCoef,
                          order,
                          init_amr_tol, init_amr_max_its, init_amr_max_dofs,
                          visualization);
      }
      else
      {
         if (Mpi::Root())
         {
            cout << "Adapting mesh to Stix 'S' coefficient." << endl;
         }

         StixSCoef ReSCoef(BField, k_gf, nue_gf, nui_gf, density, temperature,
                           iontemp_gf, L2FESpace, H1FESpace,
                           omega, charges, masses, nuprof, res_lim,
                           true, false, false);
         StixSCoef ImSCoef(BField, k_gf, nue_gf, nui_gf, density, temperature,
                           iontemp_gf, L2FESpace, H1FESpace,
                           omega, charges, masses, nuprof, res_lim,
                           false, false, false);

         L2_ParFESpace err_fes(&pmesh, 0, pmesh.Dimension());

         AdaptInitialMesh(pmesh, err_fes,
                          H1FESpace, H1VFESpace, HCurlFESpace, HDivFESpace, L2FESpace,
                          BCoef, kReCoef, rhoCoef, TeCoef, TiCoef,
                          nueCoef, nuiCoef, numbers,
                          size_h1, size_l2,
                          density_offsets, temperature_offsets,
                          density, temperature,
                          BField, k_gf, density_gf, temperature_gf, iontemp_gf,
                          nue_gf, nui_gf,
                          ReSCoef, ImSCoef,
                          order,
                          init_amr_tol, init_amr_max_its, init_amr_max_dofs,
                          visualization);
      }
   }


   if (Mpi::Root())
   {
      cout << "Creating coefficients for Maxwell equations." << endl;
   }

   // Create a coefficient describing the surface admittance
   // A matched coax port needs an absorbing BC (eta = eta0) on the port
   // surface to carry away the reflected TEM wave.  Add the port
   // attributes to the absorbing surfaces unless they are already there.
   if (portbca.Size() > 0 && !port_dbc &&
       !(abcs.Size() == 1 && abcs[0] == -1))
   {
      for (int i=0; i<portbca.Size(); i++)
      {
         if (abcs.Find(portbca[i]) >= 0) { continue; }
         MFEM_VERIFY(pw_eta_.Size() == 0,
                     "Matched coax port: when -pwz is used, the port "
                     "attribute " << portbca[i] << " must be listed in -abcs "
                     "with impedance eta0 = 376.73 Ohm.");
         abcs.Append(portbca[i]);
      }
      if (Mpi::Root())
      {
         cout << "Absorbing surfaces (incl. matched coax ports): ";
         abcs.Print(cout);
      }
   }

   Coefficient * etaCoef = SetupImpedanceCoefficient(pmesh, abcs);

   // Create tensor coefficients describing the dielectric permittivity
   InverseDielectricTensor epsilonInv_real(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, true, thermal, nonTok);
   InverseDielectricTensor epsilonInv_imag(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, false, thermal, nonTok);
   DielectricTensor epsilon_real(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, true, thermal, nonTok);
   DielectricTensor epsilon_imag(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, false, thermal, nonTok);
   SusceptibilityTensor suscept_real(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, true, thermal, nonTok);
   SusceptibilityTensor suscept_imag(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, false, thermal, nonTok);
   SusceptibilityTensorbySpecies suscept_real_electrons(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, true, thermal, nonTok, 0);
   SusceptibilityTensorbySpecies suscept_imag_electrons(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, false, thermal, nonTok, 0);
   SusceptibilityTensorbySpecies suscept_real_ion1(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, true, thermal, nonTok, 1);
   SusceptibilityTensorbySpecies suscept_imag_ion1(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, false, thermal, nonTok, 1);

   SusceptibilityTensorbySpecies *suscept_real_ion2 = NULL;
   SusceptibilityTensorbySpecies *suscept_imag_ion2 = NULL;

   if (numbers.Size() > 2)
   {
      suscept_real_ion2 = new SusceptibilityTensorbySpecies(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, true, thermal, nonTok, 2);
      suscept_imag_ion2 = new SusceptibilityTensorbySpecies(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, false, thermal, nonTok, 2);     
   }

   SusceptibilityTensorbySpecies *suscept_real_ion3 = NULL;
   SusceptibilityTensorbySpecies *suscept_imag_ion3 = NULL;

   if (numbers.Size() > 3)
   {
      suscept_real_ion3 = new SusceptibilityTensorbySpecies(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, true, thermal, nonTok, 3);
      suscept_imag_ion3 = new SusceptibilityTensorbySpecies(BField, ktherm_gf, nue_gf, nui_gf, density,
                                           temperature, iontemp_gf,
                                           L2FESpace, H1FESpace,
                                           omega, charges, masses, nuprof,
                                           res_lim, false, thermal, nonTok, 3);
   }

   SPDDielectricTensor epsilon_abs(BField, ktherm_gf, nue_gf, nui_gf, density,
                                   temperature,
                                   iontemp_gf, L2FESpace, H1FESpace,
                                   omega, charges, masses, nuprof, res_lim);
   SheathImpedance z_r(BField, density, temperature,
                       L2FESpace, H1FESpace,
                       omega, charges, masses, true);
   SheathImpedance z_i(BField, density, temperature,
                       L2FESpace, H1FESpace,
                       omega, charges, masses, false);

   MatrixProductCoefficient Ep_epInv_real1(epsilon_real,epsilonInv_real);
   MatrixProductCoefficient Ep_epInv_real2(epsilon_imag,epsilonInv_imag);

   MatrixProductCoefficient Ep_epInv_imag1(epsilon_real,epsilonInv_imag);
   MatrixProductCoefficient Ep_epInv_imag2(epsilon_imag,epsilonInv_real);

   MatrixSumCoefficient Ep_epInv_real(Ep_epInv_real1,Ep_epInv_real2,1.0,-1.0);
   MatrixSumCoefficient Ep_epInv_imag(Ep_epInv_imag1,Ep_epInv_imag2);

   lambdaPML invlambdaPML_real(true,false,true);
   lambdaPML invlambdaPML_imag(false,false,true);

   sigmaPML sigma_real(true,false,false);
   sigmaPML sigma_imag(false,false,false);

   // sigma * epsilon^-1

   MatrixProductCoefficient sigEpsilon_real1(sigma_real,epsilonInv_real);
   MatrixProductCoefficient sigEpsilon_real2(sigma_imag,epsilonInv_imag);

   MatrixProductCoefficient sigEpsilon_imag1(sigma_real,epsilonInv_imag);
   MatrixProductCoefficient sigEpsilon_imag2(sigma_imag,epsilonInv_real);

   MatrixSumCoefficient sigEpsilon_real(sigEpsilon_real1,sigEpsilon_real2,1.0,-1.0);
   MatrixSumCoefficient sigEpsilon_imag(sigEpsilon_imag1,sigEpsilon_imag2);

   // epsilon_PML^-1 = sigma * epsilon^-1 * Lambda^-1

   MatrixProductCoefficient sigEpsilonlambdainv_real1(sigEpsilon_real,invlambdaPML_real);
   MatrixProductCoefficient sigEpsilonlambdainv_real2(sigEpsilon_imag,invlambdaPML_imag);

   MatrixProductCoefficient sigEpsilonlambdainv_imag1(sigEpsilon_real,invlambdaPML_imag);
   MatrixProductCoefficient sigEpsilonlambdainv_imag2(sigEpsilon_imag,invlambdaPML_real);

   MatrixSumCoefficient epsilonInvPML_real(sigEpsilonlambdainv_real1,sigEpsilonlambdainv_real2,1.0,-1.0);
   MatrixSumCoefficient epsilonInvPML_imag(sigEpsilonlambdainv_imag1,sigEpsilonlambdainv_imag2);

   // Create a coefficient describing the magnetic permeability
   ConstantCoefficient muCoef(mu0_);

   // PML for permeability tensor:

   MatrixCoefficient *muPML_real = NULL;
   MatrixCoefficient *muPML_imag = NULL;

   IdentityMatrixCoefficient identityM(3);
   ScalarMatrixProductCoefficient muReCoef(mu0_, identityM);

   DenseMatrix mat(3);
   mat = 0.0; 
   MatrixConstantCoefficient muImCoef(mat);

   // PML for permeability tensor:

   lambdaPML lambdaPML_real(true,false,false);
   lambdaPML lambdaPML_imag(false,false,false);

   sigmaPML invSigma_real(true,false,true);
   sigmaPML invSigma_imag(false,false,true);

   // mu * Sigma^-1

   MatrixProductCoefficient muinvSigma_real(muReCoef,invSigma_real);
   MatrixProductCoefficient muinvSigma_imag(muReCoef,invSigma_imag);

   // mu_PML = Lambda * mu * Sigma^-1

   MatrixProductCoefficient lamb_mu_invsig_real1(lambdaPML_real, muinvSigma_real);
   MatrixProductCoefficient lamb_mu_invsig_real2(lambdaPML_imag, muinvSigma_imag);

   MatrixProductCoefficient lamb_mu_invsig_imag1(lambdaPML_real, muinvSigma_imag);
   MatrixProductCoefficient lamb_mu_invsig_imag2(lambdaPML_imag, muinvSigma_real);

   if (pml)
   {
      muPML_real = new MatrixSumCoefficient(lamb_mu_invsig_real1,lamb_mu_invsig_real2,1.0,-1.0);
      muPML_imag = new MatrixSumCoefficient(lamb_mu_invsig_imag1,lamb_mu_invsig_imag2);
   }

   MatrixComponentCoefficient exx_r(Ep_epInv_real,0,0);
   MatrixComponentCoefficient exy_r(Ep_epInv_real,0,1);
   MatrixComponentCoefficient exz_r(Ep_epInv_real,0,2);
   MatrixComponentCoefficient eyx_r(Ep_epInv_real,1,0);
   MatrixComponentCoefficient eyy_r(Ep_epInv_real,1,1);
   MatrixComponentCoefficient eyz_r(Ep_epInv_real,1,2);
   MatrixComponentCoefficient ezx_r(Ep_epInv_real,2,0);
   MatrixComponentCoefficient ezy_r(Ep_epInv_real,2,1);
   MatrixComponentCoefficient ezz_r(Ep_epInv_real,2,2);

   MatrixComponentCoefficient exx_i(Ep_epInv_imag,0,0);
   MatrixComponentCoefficient exy_i(Ep_epInv_imag,0,1);
   MatrixComponentCoefficient exz_i(Ep_epInv_imag,0,2);
   MatrixComponentCoefficient eyx_i(Ep_epInv_imag,1,0);
   MatrixComponentCoefficient eyy_i(Ep_epInv_imag,1,1);
   MatrixComponentCoefficient eyz_i(Ep_epInv_imag,1,2);
   MatrixComponentCoefficient ezx_i(Ep_epInv_imag,2,0);
   MatrixComponentCoefficient ezy_i(Ep_epInv_imag,2,1);
   MatrixComponentCoefficient ezz_i(Ep_epInv_imag,2,2);

   exx_r_gf.ProjectCoefficient(exx_r);
   exy_r_gf.ProjectCoefficient(exy_r);
   exz_r_gf.ProjectCoefficient(exz_r);
   eyx_r_gf.ProjectCoefficient(eyx_r);
   eyy_r_gf.ProjectCoefficient(eyy_r);
   eyz_r_gf.ProjectCoefficient(eyz_r);
   ezx_r_gf.ProjectCoefficient(ezx_r);
   ezy_r_gf.ProjectCoefficient(ezy_r);
   ezz_r_gf.ProjectCoefficient(ezz_r);

   exx_i_gf.ProjectCoefficient(exx_i);
   exy_i_gf.ProjectCoefficient(exy_i);
   exz_i_gf.ProjectCoefficient(exz_i);
   eyx_i_gf.ProjectCoefficient(eyx_i);
   eyy_i_gf.ProjectCoefficient(eyy_i);
   eyz_i_gf.ProjectCoefficient(eyz_i);
   ezx_i_gf.ProjectCoefficient(ezx_i);
   ezy_i_gf.ProjectCoefficient(ezy_i);
   ezz_i_gf.ProjectCoefficient(ezz_i);

   if (check_eps_inv)
   {
      DielectricTensor epsilon_real(BField, ktherm_gf, nue_gf, nui_gf,
                                    density, temperature, iontemp_gf,
                                    L2FESpace, H1FESpace,
                                    omega, charges, masses, nuprof, res_lim,
                                    true, thermal, nonTok);
      DielectricTensor epsilon_imag(BField, ktherm_gf, nue_gf, nui_gf,
                                    density, temperature, iontemp_gf,
                                    L2FESpace, H1FESpace,
                                    omega, charges, masses, nuprof, res_lim,
                                    false, thermal, nonTok);
      DenseMatrix epsInvRe(3,3);
      DenseMatrix epsInvIm(3,3);
      DenseMatrix epsRe(3,3);
      DenseMatrix epsIm(3,3);

      DenseMatrix IRe(3,3);
      DenseMatrix IIm(3,3);

      for (int i=0; i<pmesh.GetNE(); i++)
      {
         ElementTransformation *T = pmesh.GetElementTransformation(i);
         Geometry::Type g = pmesh.GetElementBaseGeometry(i);
         const IntegrationPoint &ip = Geometries.GetCenter(g);

         epsilonInv_real.Eval(epsInvRe, *T, ip);
         epsilonInv_imag.Eval(epsInvIm, *T, ip);

         epsilon_real.Eval(epsRe, *T, ip);
         epsilon_imag.Eval(epsIm, *T, ip);

         Mult(epsInvRe, epsRe, IRe);
         AddMult_a(-1.0, epsInvIm, epsIm, IRe);

         Mult(epsInvRe, epsIm, IIm);
         AddMult(epsInvIm, epsRe, IIm);

         IRe(0,0) -= 1.0;
         IRe(1,1) -= 1.0;
         IRe(2,2) -= 1.0;

         double nrmRe = IRe.MaxMaxNorm();
         double nrmIm = IIm.MaxMaxNorm();

         if (nrmRe + nrmIm > 1e-13)
         {
            cout << "element " << i << " on processor "
                 << Mpi::WorldRank() << endl;
            IRe.Print(cout);
            IIm.Print(cout);
            cout << endl;
         }
      }
   }

   /*
   if (visualization && wave_type[0] != ' ')
   {
      if (Mpi::Root())
      {
         cout << "Visualize input fields." << endl;
      }
      ParComplexGridFunction HField(&HCurlFESpace);
      HField.ProjectCoefficient(HReCoef, HImCoef);
      ParComplexGridFunction EField(&HCurlFESpace);
      EField.ProjectCoefficient(EReCoef, EImCoef);

      Vector zeroVec(3); zeroVec = 0.0;
      VectorConstantCoefficient zeroCoef(zeroVec);
      double max_Hr = HField.real().ComputeMaxError(zeroCoef);
      double max_Hi = HField.imag().ComputeMaxError(zeroCoef);
      double max_Er = EField.real().ComputeMaxError(zeroCoef);
      double max_Ei = EField.imag().ComputeMaxError(zeroCoef);

      char vishost[] = "localhost";
      int  visport   = 19916;

      int Wx = 0, Wy = 0; // window position
      int Ww = 350, Wh = 350; // window size
      int offx = Ww+10, offy = Wh+45; // window offsets

      socketstream sock_Hr, sock_Hi, sock_Er, sock_Ei, sock_B;
      sock_Hr.precision(8);
      sock_Hi.precision(8);
      sock_Er.precision(8);
      sock_Ei.precision(8);
      sock_B.precision(8);

      ostringstream hr_keys, hi_keys;
      hr_keys << "aaAcPPPPvvv valuerange 0.0 " << max_Hr;
      hi_keys << "aaAcPPPPvvv valuerange 0.0 " << max_Hi;

      ostringstream er_keys, ei_keys;
      er_keys << "aaAcpppppvvv valuerange 0.0 " << max_Er;
      ei_keys << "aaAcpppppvvv valuerange 0.0 " << max_Ei;

      Wy += offy;
      VisualizeField(sock_Hr, vishost, visport,
                     HField.real(), "Exact Magnetic Field, Re(H)",
                     Wx, Wy, Ww, Wh, hr_keys.str().c_str());

      Wx += offx;
      VisualizeField(sock_Hi, vishost, visport,
                     HField.imag(), "Exact Magnetic Field, Im(H)",
                     Wx, Wy, Ww, Wh, hi_keys.str().c_str());

      Wx += offx;
      VisualizeField(sock_Er, vishost, visport,
                     EField.real(), "Exact Electric Field, Re(E)",
                     Wx, Wy, Ww, Wh, er_keys.str().c_str());
      Wx += offx;
      VisualizeField(sock_Ei, vishost, visport,
                     EField.imag(), "Exact Electric Field, Im(E)",
                     Wx, Wy, Ww, Wh, ei_keys.str().c_str());

      Wx -= offx;
      Wy += offy;

      VisualizeField(sock_B, vishost, visport,
                     BField, "Background Magnetic Field",
                     Wx, Wy, Ww, Wh);

      for (int i=0; i<charges.Size(); i++)
      {
         Wx += offx;

         socketstream sock;
         sock.precision(8);

         stringstream oss;
         oss << "Density Species " << i;
         density_gf.MakeRef(&L2FESpace, density.GetBlock(i).GetMemory());
         VisualizeField(sock, vishost, visport,
                        density_gf, oss.str().c_str(),
                        Wx, Wy, Ww, Wh);
      }
   }
   */

   if (Mpi::Root())
   {
      cout << "Setup boundary conditions." << endl;
   }

   if (portbc_file[0] != '\0' && portbcv.Size() == 0)
   {
      std::ifstream infile(portbc_file);
      if (!infile) 
      {
        if (Mpi::Root()){std::cerr << "Error: could not open file.\n";}
        return 1;
      }

      Array<double> arr;
      double val;

      while (infile >> val)
      {
        arr.Append(val);
      }

      if (Mpi::Root())
      {
         cout << "Reading in " << arr.Size()/10 << " Port BC Input(s)" << endl;
      }

      infile.close();

      if (arr.Size() % 10 != 0)
      {
         if (Mpi::Root())
         {
            cout << "Incorrect number of port BC inputs! Need 10 for each port." << endl;
         }
         return 1;
      }

      portbcv.SetSize(arr.Size());

      for (int i = 0; i < arr.Size(); i++)
      {
         portbcv(i) = arr[i];
      }

   }

   if (portbca.Size() > 0)
   {
      MFEM_VERIFY(portbcv.Size() == 10 * portbca.Size(),
                  "Coax port: need 10 values (V0 theta b a x0 y0 z0 nx ny nz) "
                  "per port surface; got " << portbcv.Size() << " values for "
                  << portbca.Size() << " port(s).");
      if (Mpi::Root())
      {
         cout << "Coax port type: "
              << (port_dbc ? "Dirichlet tangential H (current source)"
                  : "matched TEM (absorbing + incident wave)") << endl;
      }
   }

   // Setup coefficients for Dirichlet BC
   // (In the H formulation PEC walls are natural: impose nothing.
   //  -pecs sets n x H = 0, i.e. a perfect MAGNETIC conductor.)
   int dbcsSize = (peca.Size() > 0) + (dbca1.Size() > 0) + (dbca2.Size() > 0) +
                  (dbcas.Size() > 0) + (dbcaw.Size() > 0);
   if (port_dbc) { dbcsSize += portbca.Size(); }

   Array<ComplexVectorCoefficientByAttr*> dbcs(dbcsSize);

   Vector zeroVec(3); zeroVec = 0.0;
   Vector dbc1ReVec;
   Vector dbc1ImVec;
   Vector dbc2ReVec;
   Vector dbc2ImVec;

   if (dbcv1.Size() >= 3)
   {
      dbc1ReVec.SetDataAndSize(&dbcv1[0], 3);
   }
   else
   {
      dbc1ReVec.SetDataAndSize(&zeroVec[0], 3);
   }
   if (dbcv1.Size() >= 6)
   {
      dbc1ImVec.SetDataAndSize(&dbcv1[3], 3);
   }
   else
   {
      dbc1ImVec.SetDataAndSize(&zeroVec[0], 3);
   }
   if (dbcv2.Size() >= 3)
   {
      dbc2ReVec.SetDataAndSize(&dbcv2[0], 3);
   }
   else
   {
      dbc2ReVec.SetDataAndSize(&zeroVec[0], 3);
   }
   if (dbcv2.Size() >= 6)
   {
      dbc2ImVec.SetDataAndSize(&dbcv2[3], 3);
   }
   else
   {
      dbc2ImVec.SetDataAndSize(&zeroVec[0], 3);
   }

   VectorConstantCoefficient zeroCoef(zeroVec);
   VectorConstantCoefficient dbc1ReCoef(dbc1ReVec);
   VectorConstantCoefficient dbc1ImCoef(dbc1ImVec);
   VectorConstantCoefficient dbc2ReCoef(dbc2ReVec);
   VectorConstantCoefficient dbc2ImCoef(dbc2ImVec);

   if (dbcsSize > 0)
   {
      int c = 0;
      if (peca.Size() > 0)
      {
         dbcs[c] = new ComplexVectorCoefficientByAttr;
         dbcs[c]->attr = peca;
         dbcs[c]->real = &zeroCoef;
         dbcs[c]->imag = &zeroCoef;
         c++;
      }
      if (dbca1.Size() > 0)
      {
         dbcs[c] = new ComplexVectorCoefficientByAttr;
         dbcs[c]->attr = dbca1;
         dbcs[c]->real = &dbc1ReCoef;
         dbcs[c]->imag = &dbc1ImCoef;
         c++;
      }
      if (dbca2.Size() > 0)
      {
         dbcs[c] = new ComplexVectorCoefficientByAttr;
         dbcs[c]->attr = dbca2;
         dbcs[c]->real = &dbc2ReCoef;
         dbcs[c]->imag = &dbc2ImCoef;
         c++;
      }
      if (dbcas.Size() > 0)
      {

         dbcs[c] = new ComplexVectorCoefficientByAttr;
         dbcs[c]->attr = dbcas;
         dbcs[c]->real = &zeroCoef; //&HReStrapCoef;
         dbcs[c]->imag = &zeroCoef; //&HImStrapCoef;
         c++;
      }
      if (dbcaw.Size() > 0)
      {
         dbcs[c] = new ComplexVectorCoefficientByAttr;
         dbcs[c]->attr = dbcaw;
         dbcs[c]->real = &zeroCoef; //&HReCoef;
         dbcs[c]->imag = &zeroCoef; //&HImCoef;
         c++;
      }

      if (port_dbc && portbca.Size() > 0)
      {
         for (int i=0; i<portbca.Size(); i++)
         {
            int index = i*10;
            dbcs[c] = new ComplexVectorCoefficientByAttr;
            dbcs[c]->attr.SetSize(1);
            dbcs[c]->attr[0]=portbca[i];
            dbcs[c]->real = new PortBCHfield(portbcv, index, true);
            dbcs[c]->imag = new PortBCHfield(portbcv, index, false);
            if (Mpi::Root())
            {
               mfem::out << "Dirichlet port surface: ";
               dbcs[c]->attr.Print(mfem::out);
            }
            c++;
         }
      }

      /*
      Array<int> temp_attribute(1);
      if (portbca.Size() > 0)
      {
         for (int i=0; i<portbca.Size(); i++)
         {
            int index = i*9;
            temp_attribute = portbca[i];
            dbcs[c] = new ComplexVectorCoefficientByAttr;
            dbcs[c]->attr = temp_attribute;
            dbcs[c]->real = new PortBCHfield(portbcv,index);
            dbcs[c]->imag = &zeroCoef;
            mfem::out << "Port Surfaces: "; dbcs[c]->attr.Print(mfem::out);
            c++;
         }
      }
      */
   }

   int nbcsSize = (nbca1.Size() > 0) + (nbca2.Size() > 0) + (nbcaw.Size() > 0);
   if (!port_dbc) { nbcsSize += portbca.Size(); }

   Array<ComplexVectorCoefficientByAttr*> nbcs(nbcsSize);

   Vector nbc1ReVec;
   Vector nbc1ImVec;
   Vector nbc2ReVec;
   Vector nbc2ImVec;

   if (nbcv1.Size() >= 3)
   {
      nbc1ReVec.SetDataAndSize(&nbcv1[0], 3);
   }
   else
   {
      nbc1ReVec.SetDataAndSize(&zeroVec[0], 3);
   }
   if (nbcv1.Size() >= 6)
   {
      nbc1ImVec.SetDataAndSize(&nbcv1[3], 3);
   }
   else
   {
      nbc1ImVec.SetDataAndSize(&zeroVec[0], 3);
   }
   if (nbcv2.Size() >= 3)
   {
      nbc2ReVec.SetDataAndSize(&nbcv2[0], 3);
   }
   else
   {
      nbc2ReVec.SetDataAndSize(&zeroVec[0], 3);
   }
   if (nbcv2.Size() >= 6)
   {
      nbc2ImVec.SetDataAndSize(&nbcv2[3], 3);
   }
   else
   {
      nbc2ImVec.SetDataAndSize(&zeroVec[0], 3);
   }

   VectorConstantCoefficient nbc1ReCoef(nbc1ReVec);
   VectorConstantCoefficient nbc1ImCoef(nbc1ImVec);
   VectorConstantCoefficient nbc2ReCoef(nbc2ReVec);
   VectorConstantCoefficient nbc2ImCoef(nbc2ImVec);

   if (nbcsSize > 0)
   {
      int c = 0;
      if (nbca1.Size() > 0)
      {
         nbcs[c] = new ComplexVectorCoefficientByAttr;
         nbcs[c]->attr = nbca1;
         nbcs[c]->real = &nbc1ReCoef;
         nbcs[c]->imag = &nbc1ImCoef;
         c++;
      }
      if (nbca2.Size() > 0)
      {
         nbcs[c] = new ComplexVectorCoefficientByAttr;
         nbcs[c]->attr = nbca2;
         nbcs[c]->real = &nbc2ReCoef;
         nbcs[c]->imag = &nbc2ImCoef;
         c++;
      }
      if (nbcaw.Size() > 0)
      {
         nbcs[c] = new ComplexVectorCoefficientByAttr;
         nbcs[c]->attr = nbcaw;
         nbcs[c]->real = &EReCoef;
         nbcs[c]->imag = &EImCoef;
         c++;
      }
      // Matched TEM port: incident-wave source K = 2 E_inc (radial).
      // The reflected wave is absorbed by the ABC added to abcs above.
      if (!port_dbc && portbca.Size() > 0)
      {
         for (int i=0; i<portbca.Size(); i++)
         {
            int index = i*10;
            nbcs[c] = new ComplexVectorCoefficientByAttr;
            nbcs[c]->attr.SetSize(1);
            nbcs[c]->attr[0]=portbca[i];
            nbcs[c]->real = new PortIncidentK(portbcv, index, true);
            nbcs[c]->imag = new PortIncidentK(portbcv, index, false);
            if (Mpi::Root())
            {
               mfem::out << "Matched port surface: ";
               nbcs[c]->attr.Print(mfem::out);
            }
            c++;
         }
      }
   }

   Array<ComplexCoefficientByAttr*> sbcs((sbca.Size() > 0)? 1 : 0);
   if (sbca.Size() > 0)
   {
      sbcs[0] = new ComplexCoefficientByAttr;
      sbcs[0]->real = &z_r;
      sbcs[0]->imag = &z_i;
      sbcs[0]->attr = sbca;
      AttrToMarker(pmesh.bdr_attributes.Max(), sbcs[0]->attr,
                   sbcs[0]->attr_marker);
   }

   if (Mpi::Root())
   {
      cout << "Creating Cold Plasma Dielectric solver." << endl;
   }

   // Create the cold plasma EM solver
   CPDSolverDH CPD(pmesh, order, omega,
                   (CPDSolverDH::SolverType)sol, solOpts,
                   (CPDSolverDH::PrecondType)prec,
                   conv, BUnitCoef,
                   (pml) ? (MatrixCoefficient&) epsilonInvPML_real : (MatrixCoefficient&) epsilonInv_real,
                   (pml) ? (MatrixCoefficient&) epsilonInvPML_imag : (MatrixCoefficient&) epsilonInv_imag,
                   epsilon_abs, suscept_real, suscept_imag,
                   suscept_real_electrons, suscept_imag_electrons,
                   suscept_real_ion1, suscept_imag_ion1,
                   (numbers.Size() > 2) ? suscept_real_ion2 : NULL,
                   (numbers.Size() > 2) ? suscept_imag_ion2 : NULL,
                   (numbers.Size() > 3) ? suscept_real_ion3 : NULL,
                   (numbers.Size() > 3) ? suscept_imag_ion3 : NULL,
                   (pml) ?  muPML_real : NULL,
                   (pml) ?  muPML_imag : NULL,
                   muCoef, etaCoef,
                   (phase_shift) ? &kReCoef : NULL,
                   (phase_shift) ? &kImCoef : NULL,
                   abcs,
                   dbcs, nbcs, sbcs,
                   // e_bc_r, e_bc_i,
                   // EReCoef, EImCoef,
                   (rod_params_.Size() > 0 ||slab_params_.Size() > 0 ||curve_params_.Size() > 0) ?
                   j_src_r : NULL,
                   (rod_params_.Size() > 0 ||slab_params_.Size() > 0 ||curve_params_.Size() > 0) ?
                   j_src_i : NULL, vis_u, pa);

   // Initialize GLVis visualization
   if (visualization)
   {
      CPD.InitializeGLVis();
   }

   // Initialize VisIt visualization
   VisItDataCollection visit_dc("STIX3D-DH-AMR-Parallel", &pmesh);
   visit_dc.SetLevelsOfDetail(visit_lod > 0 ? visit_lod :
                              std::max(1, 2 * order - 1));

   if ( visit )
   {
      CPD.RegisterVisItFields(visit_dc);

      temperature_gf.MakeRef(&H1FESpace, temperature.GetBlock(0).GetMemory());
      visit_dc.RegisterField("Electron_Temp", &temperature_gf);

      density_gf.MakeRef(&L2FESpace, density.GetBlock(0).GetMemory());
      visit_dc.RegisterField("Electron_Density", &density_gf);

      /*
      exx_r_gf *= 1/epsilon0_;
      exy_r_gf *= 1/epsilon0_;
      exz_r_gf *= 1/epsilon0_;
      eyx_r_gf *= 1/epsilon0_;
      eyy_r_gf *= 1/epsilon0_;
      eyz_r_gf *= 1/epsilon0_;
      ezx_r_gf *= 1/epsilon0_;
      ezy_r_gf *= 1/epsilon0_;
      ezz_r_gf *= 1/epsilon0_;

      exx_i_gf *= 1/epsilon0_;
      exy_i_gf *= 1/epsilon0_;
      exz_i_gf *= 1/epsilon0_;
      eyx_i_gf *= 1/epsilon0_;
      eyy_i_gf *= 1/epsilon0_;
      eyz_i_gf *= 1/epsilon0_;
      ezx_i_gf *= 1/epsilon0_;
      ezy_i_gf *= 1/epsilon0_;
      ezz_i_gf *= 1/epsilon0_;
      */

      visit_dc.RegisterField("epRe_xx", &exx_r_gf);
      visit_dc.RegisterField("epRe_xy", &exy_r_gf);
      visit_dc.RegisterField("epRe_xz", &exz_r_gf);
      visit_dc.RegisterField("epRe_yx", &eyx_r_gf);
      visit_dc.RegisterField("epRe_yy", &eyy_r_gf);
      visit_dc.RegisterField("epRe_yz", &eyz_r_gf);
      visit_dc.RegisterField("epRe_zx", &ezx_r_gf);
      visit_dc.RegisterField("epRe_zy", &ezy_r_gf);
      visit_dc.RegisterField("epRe_zz", &ezz_r_gf);

      visit_dc.RegisterField("epIm_xx", &exx_i_gf);
      visit_dc.RegisterField("epIm_xy", &exy_i_gf);
      visit_dc.RegisterField("epIm_xz", &exz_i_gf);
      visit_dc.RegisterField("epIm_yx", &eyx_i_gf);
      visit_dc.RegisterField("epIm_yy", &eyy_i_gf);
      visit_dc.RegisterField("epIm_yz", &eyz_i_gf);
      visit_dc.RegisterField("epIm_zx", &ezx_i_gf);
      visit_dc.RegisterField("epIm_zy", &ezy_i_gf);
      visit_dc.RegisterField("epIm_zz", &ezz_i_gf);

      visit_dc.RegisterField("Electron_Collisional_Profile", &nue_gf);
      visit_dc.RegisterField("Ion_Collisional_Profile", &nui_gf);

      //visit_dc.RegisterField("Min_Ion_Temp", &iontemp_gf);

      visit_dc.RegisterField("B_background", &BField);

      visit_dc.SetCycle(0);
      visit_dc.Save();
   }
   if (Mpi::Root()) { cout << "Initialization done." << endl; }

   // The main AMR loop. In each iteration we solve the problem on the current
   // mesh, visualize the solution, estimate the error on all elements, refine
   // the worst elements and update all objects to work with the new mesh. We
   // refine until the maximum number of dofs in the Nedelec finite element
   // space reaches 10 million.
   const int max_dofs = 10000000;
   for (int it = 1; it <= maxit; it++)
   {
      if (Mpi::Root())
      {
         cout << "\nAMR Iteration " << it << endl;
      }

      // Display the current number of DoFs in each finite element space
      CPD.PrintSizes();

      // Assemble all forms
      CPD.Assemble();

      // Solve the system and compute any auxiliary fields
      CPD.Solve();

      /*
      // Compute error
      double glb_error = CPD.GetError(EReCoef, EImCoef);
      if (Mpi::Root())
      {
         cout << "Global L2 Error " << glb_error << endl;
      }
      */

      // Determine the current size of the linear system
      int prob_size = CPD.GetProblemSize();

      // Write fields to disk for VisIt
      if ( visit )
      {
         CPD.WriteVisItFields(it);
      }

      // Send the solution by socket to a GLVis server.
      if (visualization)
      {
         CPD.DisplayToGLVis();
      }

      if (Mpi::Root())
      {
         cout << "AMR iteration " << it << " complete." << endl;
      }

      // Check stopping criteria
      if (prob_size > max_dofs)
      {
         if (Mpi::Root())
         {
            cout << "Reached maximum number of dofs, exiting..." << endl;
         }
         break;
      }
      if ( it == maxit )
      {
         break;
      }

      // Wait for user input. Ask every 10th iteration.
      char c = 'c';
      if (Mpi::Root() && (it % 10 == 0))
      {
         cout << "press (q)uit or (c)ontinue --> " << flush;
         cin >> c;
      }
      MPI_Bcast(&c, 1, MPI_CHAR, 0, MPI_COMM_WORLD);

      if (c != 'c')
      {
         break;
      }

      // Estimate element errors using the Zienkiewicz-Zhu error estimator.
      Vector errors(pmesh.GetNE());
      CPD.GetErrorEstimates(errors);

      double local_max_err = errors.Max();
      double global_max_err;
      MPI_Allreduce(&local_max_err, &global_max_err, 1,
                    MPI_DOUBLE, MPI_MAX, pmesh.GetComm());

      // Refine the elements whose error is larger than a fraction of the
      // maximum element error.
      const double frac = 0.5;
      double threshold = frac * global_max_err;
      if (Mpi::Root()) { cout << "Refining ..." << endl; }
      {
         pmesh.RefineByError(errors, threshold);
         /*
              Array<Refinement> refs;
              for (int i=0; i<pmesh.GetNE(); i++)
              {
                 if (errors[i] > threshold)
                 {
                    refs.Append(Refinement(i, 3));
                 }
              }
              if (refs.Size() > 0)
              {
                 pmesh.GeneralRefinement(refs);
              }
         */
      }

      // Update the magnetostatic solver to reflect the new state of the mesh.
      Update(H1FESpace, H1VFESpace, HCurlFESpace, HDivFESpace, L2FESpace, BCoef,
             kReCoef, rhoCoef, TeCoef, TiCoef,
             nueCoef, nuiCoef, numbers,
             size_h1, size_l2,
             density_offsets, temperature_offsets,
             density, temperature,
             BField, k_gf, density_gf, temperature_gf, iontemp_gf,
             nue_gf, nui_gf);
      CPD.Update();

      if (pmesh.Nonconforming() && Mpi::WorldSize() > 1 && false)
      {
         if (Mpi::Root()) { cout << "Rebalancing ..." << endl; }
         pmesh.Rebalance();

         // Update again after rebalancing
         Update(H1FESpace, H1VFESpace, HCurlFESpace, HDivFESpace, L2FESpace, BCoef,
                kReCoef, rhoCoef, TeCoef, TiCoef,
                nueCoef, nuiCoef, numbers,
                size_h1, size_l2,
                density_offsets, temperature_offsets,
                density, temperature,
                BField, k_gf, density_gf, temperature_gf, iontemp_gf,
                nue_gf, nui_gf);
         CPD.Update();
      }
   }

   // Send the solution by socket to a GLVis server.
   if (visualization)
   {
      CPD.DisplayAnimationToGLVis();
   }


   delete suscept_real_ion2;
   delete suscept_imag_ion2;
   delete suscept_real_ion3;
   delete suscept_imag_ion3;

   MPI_Barrier(MPI_COMM_WORLD);

   return 0;
}

void AdaptInitialMesh(ParMesh &pmesh, ParFiniteElementSpace &err_fespace,
                      ParFiniteElementSpace & H1FESpace,
                      ParFiniteElementSpace & H1VFESpace,
                      ParFiniteElementSpace & HCurlFESpace,
                      ParFiniteElementSpace & HDivFESpace,
                      ParFiniteElementSpace & L2FESpace,
                      VectorCoefficient & BCoef,
                      VectorCoefficient & kReCoef,
                      Coefficient & rhoCoef,
                      Coefficient & TeCoef,
                      Coefficient & TiCoef,
                      Coefficient & nueCoef,
                      Coefficient & nuiCoef,
                      const Vector & numbers,
                      int & size_h1,
                      int & size_l2,
                      Array<int> & density_offsets,
                      Array<int> & temperature_offsets,
                      BlockVector & density,
                      BlockVector & temperature,
                      ParGridFunction & BField,
                      ParGridFunction & k_gf,
                      ParGridFunction & density_gf,
                      ParGridFunction & temperature_gf,
                      ParGridFunction & iontemp_gf,
                      ParGridFunction & nue_gf,
                      ParGridFunction & nui_gf,
                      Coefficient &ReCoef,
                      Coefficient &ImCoef,
                      int p, double tol, int max_its, int max_dofs,
                      bool visualization)
{
   ConstantCoefficient zeroCoef(0.0);

   ParComplexGridFunction gf(&L2FESpace);

   ComplexLpErrorEstimator estimator(p, ReCoef, ImCoef, gf);

   ThresholdRefiner refiner(estimator);
   refiner.SetTotalErrorFraction(0);
   refiner.SetTotalErrorNormP(p);
   refiner.SetLocalErrorGoal(tol);

   vector<socketstream> sout(2);
   char vishost[] = "localhost";
   int  visport   = 19916;

   int Wx = 0, Wy = 0; // window position
   int Ww = 275, Wh = 250; // window size
   int offx = Ww + 3;

   for (int it = 0; it < max_its; it++)
   {
      HYPRE_Int global_dofs = L2FESpace.GlobalTrueVSize();
      if (Mpi::Root())
      {
         cout << "\nAMR iteration " << it << endl;
         cout << "Number of L2 unknowns: " << global_dofs << endl;
      }

      gf.ProjectCoefficient(ReCoef, ImCoef);

      double l2_nrm = gf.ComputeL2Error(zeroCoef, zeroCoef);
      double l2_err = gf.ComputeL2Error(ReCoef, ImCoef);
      if (Mpi::Root())
      {
         if (l2_nrm > 0.0)
         {
            cout << "Relative L2 Error: " << l2_err << " / " << l2_nrm
                 << " = " << l2_err / l2_nrm
                 << endl;
         }
         else
         {
            cout << "L2 Error: " << l2_err << endl;
         }
      }

      // 19. Send the solution by socket to a GLVis server.
      if (visualization)
      {
         VisualizeField(sout[0], vishost, visport, gf.real(),
                        "Stix S Real",
                        Wx, Wy, Ww, Wh);
         Wx += offx;

         VisualizeField(sout[1], vishost, visport, gf.imag(),
                        "Stix S Imaginary",
                        Wx, Wy, Ww, Wh);
      }

      if (global_dofs > max_dofs)
      {
         if (Mpi::Root())
         {
            cout << "Reached the maximum number of dofs. Stop." << endl;
         }
         break;
      }

      // 20. Call the refiner to modify the mesh. The refiner calls the error
      //     estimator to obtain element errors, then it selects elements to be
      //     refined and finally it modifies the mesh. The Stop() method can be
      //     used to determine if a stopping criterion was met.
      refiner.Apply(pmesh);
      if (refiner.Stop())
      {
         if (Mpi::Root())
         {
            cout << "Stopping criterion satisfied. Stop." << endl;
         }
         break;
      }

      // 21. Update the finite element space (recalculate the number of DOFs,
      //     etc.) and create a grid function update matrix. Apply the matrix
      //     to any GridFunctions over the space. In this case, the update
      //     matrix is an interpolation matrix so the updated GridFunction will
      //     still represent the same function as before refinement.
      Update(H1FESpace, H1VFESpace, HCurlFESpace, HDivFESpace, L2FESpace,
             BCoef, kReCoef, rhoCoef, TeCoef, TiCoef,
             nueCoef, nuiCoef, numbers,
             size_h1, size_l2,
             density_offsets, temperature_offsets,
             density, temperature,
             BField, k_gf, density_gf, temperature_gf, iontemp_gf,
             nue_gf, nui_gf);

      err_fespace.Update();
      gf.Update();

      // 22. Load balance the mesh, and update the space and solution. Currently
      //     available only for nonconforming meshes.
      if (pmesh.Nonconforming())
      {
         pmesh.Rebalance();

         // Update the space and the GridFunction. This time the update matrix
         // redistributes the GridFunction among the processors.
         Update(H1FESpace, H1VFESpace, HCurlFESpace, HDivFESpace, L2FESpace,
                BCoef, kReCoef, rhoCoef, TeCoef, TiCoef,
                nueCoef, nuiCoef, numbers,
                size_h1, size_l2,
                density_offsets, temperature_offsets,
                density, temperature,
                BField, k_gf, density_gf, temperature_gf, iontemp_gf,
                nue_gf, nui_gf);

         err_fespace.Update();
         gf.Update();
      }

   }
   if (Mpi::Root())
   {
      cout << endl;
   }
}

void Update(ParFiniteElementSpace & H1FESpace,
            ParFiniteElementSpace & H1VFESpace,
            ParFiniteElementSpace & HCurlFESpace,
            ParFiniteElementSpace & HDivFESpace,
            ParFiniteElementSpace & L2FESpace,
            VectorCoefficient & BCoef,
            VectorCoefficient & kReCoef,
            Coefficient & rhoCoef,
            Coefficient & TeCoef,
            Coefficient & TiCoef,
            Coefficient & nueCoef,
            Coefficient & nuiCoef,
            const Vector & numbers,
            int & size_h1,
            int & size_l2,
            Array<int> & density_offsets,
            Array<int> & temperature_offsets,
            BlockVector & density,
            BlockVector & temperature,
            ParGridFunction & BField,
            ParGridFunction & k_gf,
            ParGridFunction & density_gf,
            ParGridFunction & temperature_gf,
            ParGridFunction & iontemp_gf,
            ParGridFunction & nue_gf,
            ParGridFunction & nui_gf)
{
   H1FESpace.Update();
   H1VFESpace.Update();
   HCurlFESpace.Update();
   HDivFESpace.Update();
   L2FESpace.Update();

   BField.Update();
   BField.ProjectCoefficient(BCoef);

   k_gf.Update();
   k_gf.ProjectCoefficient(kReCoef);

   nue_gf.Update();
   nue_gf.ProjectCoefficient(nueCoef);
   nui_gf.Update();
   nui_gf.ProjectCoefficient(nuiCoef);

   iontemp_gf.Update();
   iontemp_gf.ProjectCoefficient(TiCoef);

   size_l2 = L2FESpace.GetVSize();
   for (int i=1; i<density_offsets.Size(); i++)
   {
      density_offsets[i] = density_offsets[i - 1] + size_l2;
   }
   density.Update(density_offsets);
   // Project once and copy, scaling each species' block by its share of
   // the electron density (same as the initial projection in main)
   density_gf.MakeRef(&L2FESpace, density.GetBlock(0).GetMemory());
   density_gf.ProjectCoefficient(rhoCoef);
   for (int i=1; i<density_offsets.Size()-1; i++)
   {
      density.GetBlock(i) = density.GetBlock(0);
      density.GetBlock(i) *= numbers[i]/numbers[0];
   }

   size_h1 = H1FESpace.GetVSize();
   for (int i=1; i<temperature_offsets.Size(); i++)
   {
      temperature_offsets[i] = temperature_offsets[i - 1] + size_h1;
   }
   temperature.Update(temperature_offsets);
   temperature_gf.MakeRef(&H1FESpace, temperature.GetBlock(0).GetMemory());
   temperature_gf.ProjectCoefficient(TeCoef);
   for (int i=1; i<temperature_offsets.Size()-1; i++)
   {
      temperature.GetBlock(i) = temperature.GetBlock(0);
   }
}

const char * banner[6] =
{
   R"(  _________ __   __        ________       ___________    ___ ___  )",
   R"( /   _____//  |_|__|__  ___\_____  \   __| _/\______ \  /   |   \ )",
   R"( \_____  \\   __\  \  \/  /  _(__  <  / __ |  |    |  \/    ~    \)",
   R"( /        \|  | |  |>    <  /       \/ /_/ |  |    `   \    Y    /)",
   R"(/_______  /|__| |__/__/\_ \/______  /\____ | /_______  /\___|_  / )",
   R"(        \/               \/       \/      \/         \/       \/  )"
};

// Print the stix3d ascii logo to the given ostream
void display_banner(ostream & os)
{
   for (int i=0; i<6; i++)
   {
      os << banner[i] << endl;
   }
   os << endl
      << "* Thomas H. Stix was a pioneer in the use of radio frequency"
      << " waves to heat" << endl
      << "  terrestrial plasmas to solar temperatures. He made important"
      << " contributions" << endl
      << "  to experimental and theoretic plasma physics. In the Stix"
      << " application, the" << endl
      << "  plasma dielectric for the wave equation is formulated using"
      << " the \"Stix\"" << endl
      << "  notation, \"S, D, P\"." << endl<< endl << flush;
}

void record_cmd_line(int argc, char *argv[])
{
   ofstream ofs("stix3d_dh_cmd.txt");

   for (int i=0; i<argc; i++)
   {
      ofs << argv[i] << " ";
      if (strcmp(argv[i], "-bm"     ) == 0 ||
          strcmp(argv[i], "-cm"     ) == 0 ||
          strcmp(argv[i], "-sm"     ) == 0 ||
          strcmp(argv[i], "-bpp"    ) == 0 ||
          strcmp(argv[i], "-dpp"    ) == 0 ||
          strcmp(argv[i], "-dpp-vac") == 0 ||
          strcmp(argv[i], "-dpp-sol") == 0 ||
          strcmp(argv[i], "-dpp-cor") == 0 ||
          strcmp(argv[i], "-dpa-vac") == 0 ||
          strcmp(argv[i], "-dpa-sol") == 0 ||
          strcmp(argv[i], "-dpa-cor") == 0 ||
          strcmp(argv[i], "-tpp"    ) == 0 ||
          strcmp(argv[i], "-tpp-vac") == 0 ||
          strcmp(argv[i], "-tpp-sol") == 0 ||
          strcmp(argv[i], "-tpp-cor") == 0 ||
          strcmp(argv[i], "-tpa-sol") == 0 ||
          strcmp(argv[i], "-tpa-cor") == 0 ||
          strcmp(argv[i], "-nepp"   ) == 0 ||
          strcmp(argv[i], "-nipp"   ) == 0 ||
          strcmp(argv[i], "-B"      ) == 0 ||
          strcmp(argv[i], "-k-vec"  ) == 0 ||
          strcmp(argv[i], "-q"      ) == 0 ||
          strcmp(argv[i], "-min"    ) == 0 ||
          strcmp(argv[i], "-jsrc"   ) == 0 ||
          strcmp(argv[i], "-rod"    ) == 0 ||
          strcmp(argv[i], "-slab"   ) == 0 ||
          strcmp(argv[i], "-curve"  ) == 0 ||
          strcmp(argv[i], "-sp"     ) == 0 ||
          strcmp(argv[i], "-abcs"   ) == 0 ||
          strcmp(argv[i], "-sbcs"   ) == 0 ||
          strcmp(argv[i], "-pecs"   ) == 0 ||
          strcmp(argv[i], "-dbcs-msa") == 0 ||
          strcmp(argv[i], "-dbcs-pw") == 0 ||
          strcmp(argv[i], "-dbcs1"  ) == 0 ||
          strcmp(argv[i], "-dbcs2"  ) == 0 ||
          strcmp(argv[i], "-dbcv1"  ) == 0 ||
          strcmp(argv[i], "-dbcv2"  ) == 0 ||
          strcmp(argv[i], "-nbcs"   ) == 0 ||
          strcmp(argv[i], "-nbcs1"  ) == 0 ||
          strcmp(argv[i], "-nbcs2"  ) == 0 ||
          strcmp(argv[i], "-nbcv"   ) == 0 ||
          strcmp(argv[i], "-nbcv1"  ) == 0 ||
          strcmp(argv[i], "-nbcv2"  ) == 0)
      {
         ofs << "'" << argv[++i] << "' ";
      }
   }
   ofs << endl << flush;
   ofs.close();
}

// The Impedance is an optional coefficient defined on boundary surfaces which
// can be used in conjunction with absorbing boundary conditions.
Coefficient *
SetupImpedanceCoefficient(const Mesh & mesh, const Array<int> & abcs)
{
   Coefficient * coef = NULL;

   if ( pw_eta_.Size() > 0 )
   {
      MFEM_VERIFY(pw_eta_.Size() == abcs.Size(),
                  "Each impedance value must be associated with exactly one "
                  "absorbing boundary surface.");

      pw_bdr_eta_.SetSize(mesh.bdr_attributes.Max());

      if ( abcs[0] == -1 )
      {
         pw_bdr_eta_ = pw_eta_[0];
      }
      else
      {
         pw_bdr_eta_ = 0.0;

         for (int i=0; i<pw_eta_.Size(); i++)
         {
            pw_bdr_eta_[abcs[i]-1] = pw_eta_[i];
         }
      }
      coef = new PWConstCoefficient(pw_bdr_eta_);
   }

   return coef;
}

void rod_current_source_r(const Vector &x, Vector &j)
{
   // NOT UP TO DATE
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");

   j.SetSize(x.Size());
   j = 0.0;

   bool cmplx = rod_params_.Size() == 9;

   int o = 3 + (cmplx ? 3 : 0);

   double x0 = rod_params_(o+0);
   double y0 = rod_params_(o+1);
   double radius = rod_params_(o+2);

   double r = (j_cyl_) ? sqrt(x[0] * x[0] + x[1] * x[1]) : x[0];
   double z = (j_cyl_) ? x[2] : x[1];

   double r2 = (r - x0) * (r - x0) + (z - y0) * (z - y0);

   if (r2 <= radius * radius)
   {
      if (!j_cyl_)
      {
         j(0) = rod_params_(0);
         j(1) = rod_params_(1);
         j(2) = rod_params_(2);
      }
      else
      {
         double cosphi = x[0] / r;
         double sinphi = x[1] / r;

         double j_r   = rod_params_(0);
         double j_phi = rod_params_(1);
         double j_z   = rod_params_(2);

         j(0) = j_r * cosphi - j_phi * sinphi;
         j(1) = j_r * sinphi + j_phi * cosphi;
         j(2) = j_z;
      }
   }
   // j *= height;
}

void rod_current_source_i(const Vector &x, Vector &j)
{
   // NOT UP TO DATE
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");

   j.SetSize(x.Size());
   j = 0.0;

   bool cmplx = rod_params_.Size() == 9;

   int o = 3 + (cmplx ? 3 : 0);

   double x0 = rod_params_(o+0);
   double y0 = rod_params_(o+1);
   double radius = rod_params_(o+2);

   double r = (j_cyl_) ? sqrt(x[0] * x[0] + x[1] * x[1]) : x[0];
   double z = (j_cyl_) ? x[2] : x[1];

   double r2 = (r - x0) * (r - x0) + (z - y0) * (z - y0);

   if (r2 <= radius * radius)
   {
      if (cmplx)
      {
         if (!j_cyl_)
         {
            j(0) = rod_params_(3);
            j(1) = rod_params_(4);
            j(2) = rod_params_(5);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = rod_params_(3);
            double j_phi = rod_params_(4);
            double j_z   = rod_params_(5);

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
      }
   }
   // j *= height;
}

void slab_current_source_r(const Vector &x, Vector &j)
{
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");

   j.SetSize(x.Size());
   j = 0.0;

   bool cmplx = slab_params_.Size() == 12;

   int o = 3 + (cmplx ? 3 : 0);

   double x0 = slab_params_(o+0);
   double y0 = slab_params_(o+1);
   double z0 = slab_params_(o+2);
   double dx = slab_params_(o+3);
   double dy = slab_params_(o+4);
   double dz = slab_params_(o+5);

   double xr = x[0];
   double y = x[1];
   double z = x[2];

   if (xr >= x0-0.5*dx && xr <= x0+0.5*dx &&
       y >= y0-0.5*dy && y <= y0+0.5*dy &&
       z >= z0-0.5*dz && z <= z0+0.5*dz )
   {

      j(0) = slab_params_(0);
      j(1) = slab_params_(1);
      j(2) = slab_params_(2);

      if (slab_profile_ == 1)
      { j *= 0.5 * (1.0 + sin(M_PI*((2.0 * (y - y0) + dy)/dy - 0.5))); }
   }
}

void slab_current_source_i(const Vector &x, Vector &j)
{
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");

   j.SetSize(x.Size());
   j = 0.0;

   bool cmplx = slab_params_.Size() == 12;

   int o = 3 + (cmplx ? 3 : 0);

   double x0 = slab_params_(o+0);
   double y0 = slab_params_(o+1);
   double z0 = slab_params_(o+2);
   double dx = slab_params_(o+3);
   double dy = slab_params_(o+4);
   double dz = slab_params_(o+5);

   double xr = x[0];
   double y = x[1];
   double z = x[2];

   if (xr >= x0-0.5*dx && xr <= x0+0.5*dx &&
       y >= y0-0.5*dy && y <= y0+0.5*dy &&
       z >= z0-0.5*dz && z <= z0+0.5*dz )
   {
      if (cmplx)
      {

         j(0) = slab_params_(3);
         j(1) = slab_params_(4);
         j(2) = slab_params_(5);

         if (slab_profile_ == 1)
         { j *= 0.5 * (1.0 + sin(M_PI*((2.0 * (y - y0) + dy)/dy - 0.5))); }
      }
   }
}

void curve_current_source_v0_r(const Vector &x, Vector &j)
{
   // NOT UP TO DATE
   // 1 antenna with real amplitude
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");
   MFEM_VERIFY(curve_params_.Size() > 2, "data missing from curve_params_");

   j.SetSize(x.Size());
   j = 0.0;

   double r = (j_cyl_) ? sqrt(x[0] * x[0] + x[1] * x[1]) : x[0];
   double z = (j_cyl_) ? x[2] : x[1];

   double theta = atan2(z, r);

   double rmin = 2.415 + 0.035;
   double rmax = rmin + 0.02;
   double length = 0.325;

   double rthetamax = (3.8*M_PI)/180.0;
   double rthetamin = (-1.0*3.8*M_PI)/180.0;
   double theta_ext = rthetamax - rthetamin;

   /*
   double length = 0.325; 

   double rmin = 0.25;
   double rmax = 0.255;

   double rthetamax = 0.2/rmin;
   double rthetamin = -0.2/rmin;
   double theta_ext = rthetamax - rthetamin;
   */

   if (theta >= rthetamin && theta <= rthetamax &&
       r >= rmin && r <= rmax)
   {
      if (!j_cyl_)
      {
         j(0) = -1.0*curve_params_(1)*sin(theta);
         j(1) = curve_params_(1)*cos(theta);
         j(2) = curve_params_(2);
      }
      else
      {
         double cosphi = x[0] / r;
         double sinphi = x[1] / r;

         double j_r   = -curve_params_(1)*sin(theta);
         double j_phi = curve_params_(2);
         double j_z   = curve_params_(1)*cos(theta);

         j(0) = j_r * cosphi - j_phi * sinphi;
         j(1) = j_r * sinphi + j_phi * cosphi;
         j(2) = j_z;
      }
      if (vol_profile_ == 1)
      {
         double arc_len = rmin*fabs(theta);
         j *= 0.5 * (1.0 + sin(M_PI*((2.0 * arc_len + length)/length - 0.5)));
      }
   }
}

void curve_current_source_v0_i(const Vector &x, Vector &j)
{
   // NOT UP TO DATE
   // 1 antenna with complex amplitude
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");

   j.SetSize(x.Size());
   j = 0.0;

   if (curve_params_.Size() < 7)
   {
      return;
   }

   else
   {
      double r = (j_cyl_) ? sqrt(x[0] * x[0] + x[1] * x[1]) : x[0];
      double z = (j_cyl_) ? x[2] : x[1];

      double theta = atan2(z, r);

      double rmin = 2.415 + 0.035;
      double rmax = rmin + 0.02;
      double length = 0.325;
      double rthetamax = (3.8*M_PI)/180.0;
      double rthetamin = (-1.0*3.8*M_PI)/180.0;
      double theta_ext = rthetamax - rthetamin;
      /*
      double length = 0.325; 

      double rmin = 0.25;
      double rmax = 0.255;

      double rthetamax = 0.2/rmin;
      double rthetamin = -0.2/rmin;
      double theta_ext = rthetamax - rthetamin;
      */

      if (theta >= rthetamin && theta <= rthetamax &&
          r >= rmin && r <= rmax)
      {
         if (!j_cyl_)
         {
            j(0) = -1.0*curve_params_(5)*sin(theta);
            j(1) = curve_params_(5)*cos(theta);
            j(2) = curve_params_(6);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = -curve_params_(5)*sin(theta);
            double j_phi = curve_params_(6);
            double j_z   = curve_params_(5)*cos(theta);

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double arc_len = rmin*fabs(theta);
            j *= 0.5 * (1.0 + sin(M_PI*((2.0 * arc_len + length)/length - 0.5)));
         }
      }
   }
}

void curve_current_source_v1_r(const Vector &x, Vector &j)
{
   // NOT UP TO DATE
   // 1 or 2 antenna with real amplitude(s)
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");
   MFEM_VERIFY(curve_params_.Size() > 0, "data missing from curve_params_");
   if (curve_params_(0) == 1)
   {
      MFEM_VERIFY(curve_params_.Size() > 2, "data missing from curve_params_");
   }
   else
   {
      MFEM_VERIFY(curve_params_.Size() > 4, "data missing from curve_params_");
   }

   j.SetSize(x.Size());
   j = 0.0;

   double r = (j_cyl_) ? sqrt(x[0] * x[0] + x[1] * x[1]) : x[0];
   double z = (j_cyl_) ? x[2] : x[1];

   double theta = atan2(z, r);

   double thetamax1 = 8.71;
   double thetamin1 = 1.11;
   double thetamax2 = -1.25;
   double thetamin2 = -8.85;

   double theta_ext = thetamax1 - thetamin1;
   double rmin = (2.415 + 0.035);

   double xmin = rmin*cos(theta);
   double xmax = xmin + 0.04;

   double zmin1 = rmin * sin((M_PI * thetamin1) / 180.);
   double zmax1 = rmin * sin((M_PI * thetamax1) / 180.);

   if (curve_params_(0) == 1)
   {
      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1)
      {
         if (!j_cyl_)
         {
            j(0) = -1.0*curve_params_(1)*sin(theta);
            j(1) = curve_params_(1)*cos(theta);
            j(2) = curve_params_(2);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = -curve_params_(1)*sin(theta);
            double j_phi = curve_params_(2);
            double j_z   = curve_params_(1)*cos(theta);

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double arc_len = rmin*fabs(theta) - rmin*(theta_ext/2.0 + thetamin1)*
                             (M_PI/180.);
            double dlant = rmin*((theta_ext*M_PI)/180.);
            j *= 0.5 * (1.0 + sin(M_PI*((2.0 * arc_len + dlant)/dlant - 0.5)));
         }
      }
   }
   else
   {
      double zmin2 = rmin * sin((M_PI * thetamin2) / 180.);
      double zmax2 = rmin * sin((M_PI * thetamax2) / 180.);

      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1)
      {
         if (!j_cyl_)
         {
            j(0) = -1.0*curve_params_(1)*sin(theta);
            j(1) = curve_params_(1)*cos(theta);
            j(2) = curve_params_(2);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = -curve_params_(1)*sin(theta);
            double j_phi = curve_params_(2);
            double j_z   = curve_params_(1)*cos(theta);

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double arc_len = rmin*fabs(theta) - rmin*(theta_ext/2.0 + thetamin1)*
                             (M_PI/180.);
            double dlant = rmin*((theta_ext*M_PI)/180.);
            j *= 0.5 * (1.0 + sin(M_PI*((2.0 * arc_len + dlant)/dlant - 0.5)));
         }
      }
      else if (r >= xmin && r <= xmax &&
               z >= zmin2 && z <= zmax2)
      {
         if (!j_cyl_)
         {
            j(0) = -1.0*curve_params_(3)*sin(theta);
            j(1) = curve_params_(3)*cos(theta);
            j(2) = curve_params_(4);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = -curve_params_(3)*sin(theta);
            double j_phi = curve_params_(4);
            double j_z   = curve_params_(3)*cos(theta);

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double arc_len = rmin*fabs(theta) - rmin*(theta_ext/2.0 + fabs(thetamax2))*
                             (M_PI/180.);
            double dlant = rmin*((theta_ext*M_PI)/180.);
            j *= 0.5 * (1.0 + sin(M_PI*((2.0 * arc_len + dlant)/dlant - 0.5)));
         }
      }
   }
}

void curve_current_source_v1_i(const Vector &x, Vector &j)
{
   // NOT UP TO DATE
   // 1 or 2 antennas with complex amplitude(s)
   MFEM_ASSERT(x.Size() == 3,"current source requires 3D space.");

   j.SetSize(x.Size());
   j = 0.0;

   double r = (j_cyl_) ? sqrt(x[0] * x[0] + x[1] * x[1]) : x[0];
   double z = (j_cyl_) ? x[2] : x[1];

   double theta = atan2(z, r);

   double thetamax1 = 8.71;
   double thetamin1 = 1.11;
   double thetamax2 = -1.25;
   double thetamin2 = -8.85;

   double theta_ext = thetamax1 - thetamin1;
   double rmin = (2.415 + 0.035);

   double xmin = rmin*cos(theta);
   double xmax = xmin + 0.04;

   double zmin1 = rmin * sin((M_PI * thetamin1) / 180.);
   double zmax1 = rmin * sin((M_PI * thetamax1) / 180.);

   if (curve_params_.Size() < 7)
   {
      return;
   }

   else if (curve_params_(0) == 1 && curve_params_.Size() < 8)
   {
      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1)
      {
         if (!j_cyl_)
         {
            j(0) = -1.0*curve_params_(5)*sin(theta);
            j(1) = curve_params_(5)*cos(theta);
            j(2) = curve_params_(6);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = -curve_params_(5)*sin(theta);
            double j_phi = curve_params_(6);
            double j_z   = curve_params_(5)*cos(theta);

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double arc_len = rmin*fabs(theta) - rmin*(theta_ext/2.0 + thetamin1)*
                             (M_PI/180.);
            double dlant = rmin*((theta_ext*M_PI)/180.);
            j *= 0.5 * (1.0 + sin(M_PI*((2.0 * arc_len + dlant)/dlant - 0.5)));
         }
      }
   }
   else
   {
      double zmin2 = rmin * sin((M_PI * thetamin2) / 180.);
      double zmax2 = rmin * sin((M_PI * thetamax2) / 180.);

      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1)
      {
         if (!j_cyl_)
         {
            j(0) = -1.0*curve_params_(5)*sin(theta);
            j(1) = curve_params_(5)*cos(theta);
            j(2) = curve_params_(6);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = -curve_params_(5)*sin(theta);
            double j_phi = curve_params_(6);
            double j_z   = curve_params_(5)*cos(theta);

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double arc_len = rmin*fabs(theta) - rmin*(theta_ext/2.0 + thetamin1)*
                             (M_PI/180.);
            double dlant = rmin*((theta_ext*M_PI)/180.);
            j *= 0.5 * (1.0 + sin(M_PI*((2.0 * arc_len + dlant)/dlant - 0.5)));
         }
      }
      else if (r >= xmin && r <= xmax &&
               z >= zmin2 && z <= zmax2)
      {
         if (!j_cyl_)
         {
            j(0) = -1.0*curve_params_(7)*sin(theta);
            j(1) = curve_params_(7)*cos(theta);
            j(2) = curve_params_(8);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = -curve_params_(7)*sin(theta);
            double j_phi = curve_params_(8);
            double j_z   = curve_params_(7)*cos(theta);

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double arc_len = rmin*fabs(theta) - rmin*(theta_ext/2.0 + fabs(thetamax2))*
                             (M_PI/180.);
            double dlant = rmin*((theta_ext*M_PI)/180.);
            j *= 0.5 * (1.0 + sin(M_PI*((2.0 * arc_len + dlant)/dlant - 0.5)));
         }
      }
   }
}

void curve_current_source_v2_r(const Vector &x, Vector &j)
{
   // NOT UP TO DATE
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");
   MFEM_VERIFY(curve_params_.Size() > 0, "data missing from curve_params_");
   if (curve_params_(0) == 1)
   {
      MFEM_VERIFY(curve_params_.Size() > 2, "data missing from curve_params_");
   }
   else
   {
      MFEM_VERIFY(curve_params_.Size() > 4, "data missing from curve_params_");
   }

   j.SetSize(x.Size());
   j = 0.0;

   double r = (j_cyl_) ? sqrt(x[0] * x[0] + x[1] * x[1]) : x[0];
   double z = (j_cyl_) ? x[2] : x[1];

   double zmin1 = 0.0466;
   double zmax1 = 0.3655;

   double xmin = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195;
   double xmax = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195 + 0.02;

   double b = 0.415;
   double c = 0.15;

   if (curve_params_(0) == 1)
   {
      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,
                                                                                       4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(1)/mag;
            j(2) = curve_params_(2);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(2);
            double j_z   = curve_params_(1)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0
                             - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - 0.0466232;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }

      }
   }
   else
   {
      double zmin2 = -0.3709;
      double zmax2 = -0.0523;

      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,
                                                                                       4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(1)/mag;
            j(2) = curve_params_(2);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(2);
            double j_z   = curve_params_(1)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0
                             - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - 0.0466232;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
      else if (r >= xmin && r <= xmax &&
               z >= zmin2 && z <= zmax2)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,
                                                                                       4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(3)/mag;
            j(2) = curve_params_(4);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(4);
            double j_z   = curve_params_(3)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0
                                   - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) - 0.0523328;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   }
}

void curve_current_source_v2_i(const Vector &x, Vector &j)
{
   // NOT UP TO DATE
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");

   j.SetSize(x.Size());
   j = 0.0;

   double r = (j_cyl_) ? sqrt(x[0] * x[0] + x[1] * x[1]) : x[0];
   double z = (j_cyl_) ? x[2] : x[1];

   double zmin1 = 0.0466;
   double zmax1 = 0.3655;

   double xmin = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195;
   double xmax = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195 + 0.02;

   double b = 0.415;
   double c = 0.15;

   if (curve_params_.Size() < 7)
   {
      return;
   }

   if (curve_params_(0) != 1)
   {
      MFEM_VERIFY(curve_params_.Size() > 8, "data missing from curve_params_");
   }

   else if (curve_params_(0) == 1 && curve_params_.Size() < 8)
   {
      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,
                                                                                       4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(5)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(6)/mag;
            j(2) = curve_params_(5);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(5)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(5);
            double j_z   = curve_params_(6)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0
                             - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - 0.0466232;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }

      }
   }
   else
   {
      double zmin2 = -0.3709;
      double zmax2 = -0.0523;

      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,
                                                                                       4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(5)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(6)/mag;
            j(2) = curve_params_(5);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(5)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(5);
            double j_z   = curve_params_(6)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0
                             - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - 0.0466232;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
      else if (r >= xmin && r <= xmax &&
               z >= zmin2 && z <= zmax2)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,
                                                                                       4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(7)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(7)/mag;
            j(2) = curve_params_(8);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(7)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(8);
            double j_z   = curve_params_(7)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0
                                   - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) - 0.0523328;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   }
}

void curve_current_source_v3_r(const Vector &x, Vector &j)
{
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");

   j.SetSize(x.Size());
   j = 0.0;

   //double r = (j_cyl_) ? sqrt(x[0] * x[0] + x[1] * x[1]) : x[0];
   //double z = (j_cyl_) ? x[2] : x[1];

   double r = x[0]; //sqrt(x[0] * x[0] + x[1] * x[1]);
   double z = x[1];
   double phi = x[2];

   double xmin = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195;
   double xmax = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195 + 0.02;

   double b = 0.415;
   double c = 0.15;

   double ant_shift = -0.37;

   // Configurations:
   double A = curve_params_(5); // Standard dipole: 0/pi/0/pi
   //double B = curve_params_(6); // Modified dipole: 0/pi/pi/0

   // Top Strap 1:
   double mmax1 = (0.42984 - 0.4433) / ( -0.20004 + 0.257712);
   double bmax1 = 0.4433 - mmax1*(-0.257712+ant_shift);
   double mmin1 = (0.12209 - 0.13554) / ( -0.28256 + 0.34023);
   double bmin1 = 0.13554 - mmin1*(-0.34023+ant_shift);
   double zmin1 = mmin1*phi+bmin1;
   double zmax1 = mmax1*phi+bmax1;

   double nmax1 = (0.141755 - 0.3978) / (-0.264109 + 0.1953);
   double cmax1 = 0.141755 - nmax1*(-0.264109);
   double nmin1 = (0.15912 - 0.41574) / (-0.341 + 0.27219);
   double cmin1 = 0.15912 - nmin1*(-0.341);
   double phi1min = (z - cmin1)/nmin1 + ant_shift;
   double phi1max = (z - cmax1)/nmax1 + ant_shift;
   if (r >= xmin && r <= xmax &&
      z >= zmin1 && z <= zmax1 &&
      phi >= phi1min && phi <= phi1max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(1)/mag;
            j(2) = curve_params_(2);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(2);
            double j_z   = curve_params_(1)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - zmin1;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Bottom Strap 5:
   double mmax5 = (0.0206 - 0.0047) / ( -0.257 + 0.2);
   double bmax5 = 0.0206 - mmax5*(-0.257+ant_shift);
   double mmin5 = (-0.29051 + 0.306439) / ( -0.3402 + 0.28253);
   double bmin5 = -0.29051 - mmin5*(-0.3402+ant_shift);
   double zmin5 = mmin5*phi+bmin5;
   double zmax5 = mmax5*phi+bmax5;

   double nmax5 = (-0.281149 + 0.021702) / (-0.264077 + 0.1953579);
   double cmax5 = -0.281149 - nmax5*(-0.264077);
   double nmin5 = (-0.2599138 + 0.000466305) / (-0.340973 + 0.2722536);
   double cmin5 = -0.2599138 - nmin5*(-0.340973);
   double phi5min = (z - cmin5)/nmin5 + ant_shift;
   double phi5max = (z - cmax5)/nmax5 + ant_shift;
   if (r >= xmin && r <= xmax &&
       z >= zmin5 && z <= zmax5 &&
       phi >= phi5min && phi <= phi5max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(3)/mag;
            j(2) = curve_params_(4);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(4);
            double j_z   = curve_params_(3)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) + zmax5;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Top Strap 2:
   double mmax2 = (0.4 - 0.38539) / ( -0.080414 + 0.021405);
   double bmax2 = 0.4 - mmax2*(-0.080414+ant_shift);
   double mmin2 = (0.09264 - 0.07803) / ( -0.16142 + 0.1024);
   double bmin2 = 0.09264 - mmin2*(-0.16142+ant_shift);
   double zmin2 = mmin2*phi+bmin2;
   double zmax2 = mmax2*phi+bmax2;

   double nmax2 = (0.097177 - 0.3531825) / (-0.08289 + 0.01541);
   double cmax2 = 0.097177 - nmax2*(-0.08289);
   double nmin2 = (0.11777 - 0.37377) / (-0.166083 + 0.098606);
   double cmin2 = 0.11777 - nmin2*(-0.166083);
   double phi2min = (z - cmin2)/nmin2 + ant_shift;
   double phi2max = (z - cmax2)/nmax2 + ant_shift;
   if (r >= xmin && r <= xmax &&
      z >= zmin2 && z <= zmax2 &&
      phi >= phi2min && phi <= phi2max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = A*curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = A*curve_params_(1)/mag;
            j(2) = A*curve_params_(2);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = A*curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = A*curve_params_(2);
            double j_z   = A*curve_params_(1)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - zmin2;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Bottom Strap 6:
   double mmax6 = (-0.02973 + 0.04518) / ( -0.08045 + 0.021445);
   double bmax6 = -0.02973 - mmax6*(-0.08045+ant_shift);
   double mmin6 = (-0.33823 + 0.35369) / ( -0.16143 + 0.102426);
   double bmin6 = -0.33823 - mmin6*(-0.16143+ant_shift);
   double zmin6 = mmin6*phi+bmin6;
   double zmax6 = mmax6*phi+bmax6;

   double nmax6 = (-0.328264 + 0.071308) / (-0.0828886 + 0.0154384);
   double cmax6 = -0.328264 - nmax6*(-0.0828886);
   double nmin6 = (-0.30647 + 0.049515) / (-0.166083 + 0.09863);
   double cmin6 = -0.30647 - nmin6*(-0.16608);
   double phi6min = (z - cmin6)/nmin6 + ant_shift;
   double phi6max = (z - cmax6)/nmax6 + ant_shift;
   if (r >= xmin && r <= xmax &&
       z >= zmin6 && z <= zmax6 &&
       phi >= phi6min && phi <= phi6max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = A*curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = A*curve_params_(3)/mag;
            j(2) = A*curve_params_(4);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = A*curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = A*curve_params_(4);
            double j_z   = A*curve_params_(3)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) + zmax6;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Top Strap 3:
   double mmax3 = (0.35369 - 0.33823) / ( 0.10242 - 0.161434);
   double bmax3 = 0.35369 - mmax3*(0.10242+ant_shift);
   double mmin3 = (0.045188 - 0.02973) / ( 0.021445 - 0.08045);
   double bmin3 = 0.045188 - mmin3*(0.021445+ant_shift);
   double zmin3 = mmin3*phi+bmin3;
   double zmax3 = mmax3*phi+bmax3;

   double nmax3 = (0.049515 - 0.30647) / (0.09863 - 0.16608);
   double cmax3 = 0.049515 - nmax3*(0.09863);
   double nmin3 = (0.071308 - 0.32826) / (0.0154384 - 0.08288);
   double cmin3 = 0.071308 - nmin3*(0.0154384);
   double phi3min = (z - cmin3)/nmin3 + ant_shift;
   double phi3max = (z - cmax3)/nmax3 + ant_shift;
   if (r >= xmin && r <= xmax &&
      z >= zmin3 && z <= zmax3 &&
      phi >= phi3min && phi <= phi3max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(1)/mag;
            j(2) = curve_params_(2);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(2);
            double j_z   = curve_params_(1)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - zmin3;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Bottom Strap 7:
   double mmax7 = (-0.078038 + 0.0926469) / ( 0.102418 - 0.161427);
   double bmax7 = -0.078038 - mmax7*(0.102418+ant_shift);
   double mmin7 = (-0.38539 + 0.4) / ( 0.0214 - 0.080414);
   double bmin7 = -0.38539 - mmin7*(0.0214+ant_shift);
   double zmin7 = mmin7*phi+bmin7;
   double zmax7 = mmax7*phi+bmax7;

   double nmax7 = (-0.3737786 + 0.11777) / (0.0986063 - 0.166083);
   double cmax7 = -0.3737786 - nmax7*(0.0986063);
   double nmin7 = (-0.3531825 + 0.097177) / (0.0154139 - 0.08289);
   double cmin7 = -0.3531825 - nmin7*(0.0154139);
   double phi7min = (z - cmin7)/nmin7 + ant_shift;
   double phi7max = (z - cmax7)/nmax7 + ant_shift;
   if (r >= xmin && r <= xmax &&
       z >= zmin7 && z <= zmax7 &&
       phi >= phi7min && phi <= phi7max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(3)/mag;
            j(2) = curve_params_(4);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(4);
            double j_z   = curve_params_(3)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) + zmax7;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Top Strap 4:
   double mmax4 = (0.30643 - 0.290512) / ( 0.282533 - 0.3402);
   double bmax4 = 0.30643 - mmax4*(0.282533+ant_shift);
   double mmin4 = (-0.0047 + 0.0206) / ( 0.2 - 0.25779);
   double bmin4 = -0.0047 - mmin4*(0.2+ant_shift);
   double zmin4 = mmin4*phi+bmin4;
   double zmax4 = mmax4*phi+bmax4;

   double nmax4 = (0.00046630 - 0.25991) / (0.2722536 - 0.34097);
   double cmax4 = 0.00046630 - nmax4*(0.2722536);
   double nmin4 = (0.021702 - 0.281149) / (0.1953579 - 0.264077);
   double cmin4 = 0.021702 - nmin4*(0.1953579);
   double phi4min = (z - cmin4)/nmin4 + ant_shift;
   double phi4max = (z - cmax4)/nmax4 + ant_shift;
   if (r >= xmin && r <= xmax &&
      z >= zmin4 && z <= zmax4 &&
      phi >= phi4min && phi <= phi4max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = A*curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = A*curve_params_(1)/mag;
            j(2) = A*curve_params_(2);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = A*curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = A*curve_params_(2);
            double j_z   = A*curve_params_(1)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - zmin4;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Bottom Strap 8:
   double mmax8 = (-0.122085 + 0.13554) / ( 0.28256 - 0.34023);
   double bmax8 = -0.122085 - mmax8*(0.28256+ant_shift);
   double mmin8 = (-0.42984 + 0.4433) / ( 0.2 - 0.257712);
   double bmin8 = -0.42984 - mmin8*(0.2+ant_shift);
   double zmin8 = mmin8*phi+bmin8;
   double zmax8 = mmax8*phi+bmax8;

   double nmax8 = (-0.415745 + 0.15912) / (0.2721959 - 0.34100496);
   double cmax8 = -0.415745 - nmax8*(0.2721959);
   double nmin8 = (-0.3978 + 0.1411755) / (0.1953 - 0.2641092);
   double cmin8 = -0.3978 - nmin8*(0.1953);
   double phi8min = (z - cmin8)/nmin8 + ant_shift;
   double phi8max = (z - cmax8)/nmax8 + ant_shift;
   if (r >= xmin && r <= xmax &&
       z >= zmin8 && z <= zmax8 &&
       phi >= phi8min && phi <= phi8max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(3)/mag;
            j(2) = curve_params_(4);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(4);
            double j_z   = curve_params_(3)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) + zmax8;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   }

void curve_current_source_v3_i(const Vector &x, Vector &j)
{
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");

   j.SetSize(x.Size());
   j = 0.0;

   double r = (j_cyl_) ? sqrt(x[0] * x[0] + x[1] * x[1]) : x[0];
   double z = (j_cyl_) ? x[2] : x[1];

   double xmin = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195;
   double xmax = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195 + 0.02;

   double b = 0.415;
   double c = 0.15;

   double ant_shift = 1.7;

   // Configurations:
   double A = curve_params_(5); // Standard dipole: 0/pi/0/pi

   // Top Strap 1:
   double mmax1 = (0.42984 - 0.4433) / ( -0.20004 + 0.257712);
   double bmax1 = 0.4433 - mmax1*(-0.257712);
   double mmin1 = (0.12209 - 0.13554) / ( -0.28256 + 0.34023);
   double bmin1 = 0.13554 - mmin1*(-0.34023);
   double zmin1 = mmin1*x[1]+bmin1;
   double zmax1 = mmax1*x[1]+bmax1;

   double nmax1 = (0.141755 - 0.3978) / (-0.264109 + 0.1953);
   double cmax1 = 0.141755 - nmax1*(-0.264109);
   double nmin1 = (0.15912 - 0.41574) / (-0.341 + 0.27219);
   double cmin1 = 0.15912 - nmin1*(-0.341);
   double phi1min = (z - cmin1)/nmin1 + ant_shift;
   double phi1max = (z - cmax1)/nmax1 + ant_shift;
   if (r >= xmin && r <= xmax &&
      z >= zmin1 && z <= zmax1 &&
      x[1] >= phi1min && x[1] <= phi1max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(6)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(6)/mag;
            j(2) = curve_params_(7);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(6)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(7);
            double j_z   = curve_params_(6)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - zmin1;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Bottom Strap 5:
   double mmax5 = (0.0206 - 0.0047) / ( -0.257 + 0.2);
   double bmax5 = 0.0206 - mmax5*(-0.257);
   double mmin5 = (-0.29051 + 0.306439) / ( -0.3402 + 0.28253);
   double bmin5 = -0.29051 - mmin5*(-0.3402);
   double zmin5 = mmin5*x[1]+bmin5;
   double zmax5 = mmax5*x[1]+bmax5;

   double nmax5 = (-0.281149 + 0.021702) / (-0.264077 + 0.1953579);
   double cmax5 = -0.281149 - nmax5*(-0.264077);
   double nmin5 = (-0.2599138 + 0.000466305) / (-0.340973 + 0.2722536);
   double cmin5 = -0.2599138 - nmin5*(-0.340973);
   double phi5min = (z - cmin5)/nmin5 + ant_shift;
   double phi5max = (z - cmax5)/nmax5 + ant_shift;
   if (r >= xmin && r <= xmax &&
       z >= zmin5 && z <= zmax5 &&
       x[1] >= phi5min && x[1] <= phi5max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(8)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(8)/mag;
            j(2) = curve_params_(9);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(8)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(9);
            double j_z   = curve_params_(8)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) + zmax5;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Top Strap 2:
   double mmax2 = (0.4 - 0.38539) / ( -0.080414 + 0.021405);
   double bmax2 = 0.4 - mmax2*(-0.080414);
   double mmin2 = (0.09264 - 0.07803) / ( -0.16142 + 0.1024);
   double bmin2 = 0.09264 - mmin2*(-0.16142);
   double zmin2 = mmin2*x[1]+bmin2;
   double zmax2 = mmax2*x[1]+bmax2;

   double nmax2 = (0.097177 - 0.3531825) / (-0.08289 + 0.01541);
   double cmax2 = 0.097177 - nmax2*(-0.08289);
   double nmin2 = (0.11777 - 0.37377) / (-0.166083 + 0.098606);
   double cmin2 = 0.11777 - nmin2*(-0.166083);
   double phi2min = (z - cmin2)/nmin2 + ant_shift;
   double phi2max = (z - cmax2)/nmax2 + ant_shift;
   if (r >= xmin && r <= xmax &&
      z >= zmin2 && z <= zmax2 &&
      x[1] >= phi2min && x[1] <= phi2max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = A*curve_params_(6)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = A*curve_params_(6)/mag;
            j(2) = A*curve_params_(7);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = A*curve_params_(6)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = A*curve_params_(6);
            double j_z   = A*curve_params_(7)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - zmin2;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Bottom Strap 6:
   double mmax6 = (-0.02973 + 0.04518) / ( -0.08045 + 0.021445);
   double bmax6 = -0.02973 - mmax6*(-0.08045);
   double mmin6 = (-0.33823 + 0.35369) / ( -0.16143 + 0.102426);
   double bmin6 = -0.33823 - mmin6*(-0.16143);
   double zmin6 = mmin6*x[1]+bmin6;
   double zmax6 = mmax6*x[1]+bmax6;

   double nmax6 = (-0.328264 + 0.071308) / (-0.0828886 + 0.0154384);
   double cmax6 = -0.328264 - nmax6*(-0.0828886);
   double nmin6 = (-0.30647 + 0.049515) / (-0.166083 + 0.09863);
   double cmin6 = -0.30647 - nmin6*(-0.16608);
   double phi6min = (z - cmin6)/nmin6 + ant_shift;
   double phi6max = (z - cmax6)/nmax6 + ant_shift;
   if (r >= xmin && r <= xmax &&
       z >= zmin6 && z <= zmax6 &&
       x[1] >= phi6min && x[1] <= phi6max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = A*curve_params_(8)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = A*curve_params_(8)/mag;
            j(2) = A*curve_params_(9);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(8)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(9);
            double j_z   = curve_params_(8)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) + zmax6;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Top Strap 3:
   double mmax3 = (0.35369 - 0.33823) / ( 0.10242 - 0.161434);
   double bmax3 = 0.35369 - mmax3*(0.10242);
   double mmin3 = (0.045188 - 0.02973) / ( 0.021445 - 0.08045);
   double bmin3 = 0.045188 - mmin3*(0.021445);
   double zmin3 = mmin3*x[1]+bmin3;
   double zmax3 = mmax3*x[1]+bmax3;

   double nmax3 = (0.049515 - 0.30647) / (0.09863 - 0.16608);
   double cmax3 = 0.049515 - nmax3*(0.09863);
   double nmin3 = (0.071308 - 0.32826) / (0.0154384 - 0.08288);
   double cmin3 = 0.071308 - nmin3*(0.0154384);
   double phi3min = (z - cmin3)/nmin3 + ant_shift;
   double phi3max = (z - cmax3)/nmax3 + ant_shift;
   if (r >= xmin && r <= xmax &&
      z >= zmin3 && z <= zmax3 &&
      x[1] >= phi3min && x[1] <= phi3max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(6)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(6)/mag;
            j(2) = curve_params_(7);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(6)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(7);
            double j_z   = curve_params_(6)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - zmin3;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Bottom Strap 7:
   double mmax7 = (-0.078038 + 0.0926469) / ( 0.102418 - 0.161427);
   double bmax7 = -0.078038 - mmax7*(0.102418);
   double mmin7 = (-0.38539 + 0.4) / ( 0.0214 - 0.080414);
   double bmin7 = -0.38539 - mmin7*(0.0214);
   double zmin7 = mmin7*x[1]+bmin7;
   double zmax7 = mmax7*x[1]+bmax7;

   double nmax7 = (-0.3737786 + 0.11777) / (0.0986063 - 0.166083);
   double cmax7 = -0.3737786 - nmax7*(0.0986063);
   double nmin7 = (-0.3531825 + 0.097177) / (0.0154139 - 0.08289);
   double cmin7 = -0.3531825 - nmin7*(0.0154139);
   double phi7min = (z - cmin7)/nmin7 + ant_shift;
   double phi7max = (z - cmax7)/nmax7 + ant_shift;
   if (r >= xmin && r <= xmax &&
       z >= zmin7 && z <= zmax7 &&
       x[1] >= phi7min && x[1] <= phi7max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(8)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(8)/mag;
            j(2) = curve_params_(9);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(8)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(9);
            double j_z   = curve_params_(8)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) + zmax7;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Top Strap 4:
   double mmax4 = (0.30643 - 0.290512) / ( 0.282533 - 0.3402);
   double bmax4 = 0.30643 - mmax4*(0.282533);
   double mmin4 = (-0.0047 + 0.0206) / ( 0.2 - 0.25779);
   double bmin4 = -0.0047 - mmin4*(0.2);
   double zmin4 = mmin4*x[1]+bmin4;
   double zmax4 = mmax4*x[1]+bmax4;

   double nmax4 = (0.00046630 - 0.25991) / (0.2722536 - 0.34097);
   double cmax4 = 0.00046630 - nmax4*(0.2722536);
   double nmin4 = (0.021702 - 0.281149) / (0.1953579 - 0.264077);
   double cmin4 = 0.021702 - nmin4*(0.1953579);
   double phi4min = (z - cmin4)/nmin4 + ant_shift;
   double phi4max = (z - cmax4)/nmax4 + ant_shift;
   if (r >= xmin && r <= xmax &&
      z >= zmin4 && z <= zmax4 &&
      x[1] >= phi4min && x[1] <= phi4max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = A*curve_params_(6)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = A*curve_params_(6)/mag;
            j(2) = A*curve_params_(7);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = A*curve_params_(6)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = A*curve_params_(7);
            double j_z   = A*curve_params_(6)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - zmin4;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   // Bottom Strap 8:
   double mmax8 = (-0.122085 + 0.13554) / ( 0.28256 - 0.34023);
   double bmax8 = -0.122085 - mmax8*(0.28256);
   double mmin8 = (-0.42984 + 0.4433) / ( 0.2 - 0.257712);
   double bmin8 = -0.42984 - mmin8*(0.2);
   double zmin8 = mmin8*x[1]+bmin8;
   double zmax8 = mmax8*x[1]+bmax8;

   double nmax8 = (-0.415745 + 0.15912) / (0.2721959 - 0.34100496);
   double cmax8 = -0.415745 - nmax8*(0.2721959);
   double nmin8 = (-0.3978 + 0.1411755) / (0.1953 - 0.2641092);
   double cmin8 = -0.3978 - nmin8*(0.1953);
   double phi8min = (z - cmin8)/nmin8 + ant_shift;
   double phi8max = (z - cmax8)/nmax8 + ant_shift;
   if (r >= xmin && r <= xmax &&
       z >= zmin8 && z <= zmax8 &&
       x[1] >= phi8min && x[1] <= phi8max)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = A*curve_params_(8)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = A*curve_params_(8)/mag;
            j(2) = A*curve_params_(9);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = A*curve_params_(8)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = A*curve_params_(9);
            double j_z   = A*curve_params_(8)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.325;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) + zmax8;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   }

void curve_current_source_v4_r(const Vector &x, Vector &j)
{
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");

   j.SetSize(x.Size());
   j = 0.0;

   double r = sqrt(x[0] * x[0] + x[1] * x[1]);
   double z = x[2];
   double phi = atan2(x[1],x[0])*180.0/M_PI;

   double zmin1 = 0.0466;
   double zmax1 = 0.3655;

   double xmin = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195;
   double xmax = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195 + 0.02;

   double b = 0.415;
   double c = 0.15;

      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1 &&
          phi >= 8.0 && phi <= 12.0)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(2) = curve_params_(1)/mag;
            j(1) = curve_params_(2);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(2);
            double j_z   = curve_params_(1)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         
         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - 0.0466232;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
         
      }
      /*
      double zmin2 = -0.3709;
      double zmax2 = -0.0523;

      if (r >= xmin && r <= xmax &&
         z >= zmin2 && z <= zmax2 &&
         phi >= 8.0 && phi <= 12.0)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(3)/mag;
            j(2) = curve_params_(4);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(4);
            double j_z   = curve_params_(3)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) - 0.0523328;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
      */
      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1 &&
          phi >= 16.0 && phi <= 20.0)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(2) = curve_params_(1)/mag;
            j(1) = curve_params_(2);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = -1.0*curve_params_(1)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = -1.0*curve_params_(2);
            double j_z   = -1.0*curve_params_(1)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         
         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - 0.0466232;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
         
      }
      /*
      if (r >= xmin && r <= xmax &&
         z >= zmin2 && z <= zmax2 &&
         phi >= 16.0 && phi <= 20.0)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(3)/mag;
            j(2) = curve_params_(4);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(3)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(4);
            double j_z   = curve_params_(3)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) - 0.0523328;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
      */
}

void curve_current_source_v4_i(const Vector &x, Vector &j)
{
   MFEM_ASSERT(x.Size() == 3, "current source requires 3D space.");

   j.SetSize(x.Size());
   j = 0.0;

   double r = sqrt(x[0] * x[0] + x[1] * x[1]);
   double z = x[2];

   double zmin1 = 0.0466;
   double zmax1 = 0.3655;

   double xmin = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195;
   double xmax = 2.44-0.415*pow(z,2.0)-0.150*pow(z,4.0)+0.0195 + 0.02;

   double b = 0.415;
   double c = 0.15;

   if (curve_params_.Size() < 6)
   {
      return;
   }

   else if (curve_params_(0) == 1 && curve_params_.Size() < 8)
   {
      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(5)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(6)/mag;
            j(2) = curve_params_(5);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(5)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(5);
            double j_z   = curve_params_(6)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         
         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - 0.0466232;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
         
      }
   }
   else
   {
      double zmin2 = -0.3709;
      double zmax2 = -0.0523;

      if (r >= xmin && r <= xmax &&
          z >= zmin1 && z <= zmax1)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(5)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(6)/mag;
            j(2) = curve_params_(5);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(5)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(5);
            double j_z   = curve_params_(6)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }

         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0 - 0.0466232;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
      else if (r >= xmin && r <= xmax &&
               z >= zmin2 && z <= zmax2)
      {
         double mag = sqrt(4*pow(b,2.0)*pow(z,2.0)+16*pow(c,2.0)*pow(z,6.0)-16*b*c*pow(z,4.0) + 1);
         if (!j_cyl_)
         {
            j(0) = curve_params_(7)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            j(1) = curve_params_(7)/mag;
            j(2) = curve_params_(8);
         }
         else
         {
            double cosphi = x[0] / r;
            double sinphi = x[1] / r;

            double j_r   = curve_params_(7)*(-2*b*z - 4*c*pow(z,3.0))/mag;
            double j_phi = curve_params_(8);
            double j_z   = curve_params_(7)/mag;

            j(0) = j_r * cosphi - j_phi * sinphi;
            j(1) = j_r * sinphi + j_phi * cosphi;
            j(2) = j_z;
         }
         if (vol_profile_ == 1)
         {
            double dlant = 0.328835;
            double arc_len = -1.0*(z + (4*pow(b,2.0)*pow(z,3.0))/3.0 
               - (16.0/5)*b*c*pow(z,5.0) + (16*pow(c,2.0)*pow(z,7.0))/7.0) - 0.0523328;
            j *= pow(cos((M_PI/dlant)*((arc_len+dlant) - dlant/2)),2.0);
         }
      }
   }
}


void curve_current_source_r(const Vector &x, Vector &j)
{
   curve_current_source_v4_r(x, j);
}

void curve_current_source_i(const Vector &x, Vector &j)
{
   curve_current_source_v4_i(x, j);
}

void e_bc_r(const Vector &x, Vector &E)
{
   E.SetSize(3);
   E = 0.0;

}

void e_bc_i(const Vector &x, Vector &E)
{
   E.SetSize(3);
   E = 0.0;
}
ColdPlasmaPlaneWaveH::ColdPlasmaPlaneWaveH(char type,
                                           double omega,
                                           const Vector & B,
                                           const Vector & number,
                                           const Vector & charge,
                                           const Vector & mass,
                                           const Vector & temp,
                                           int nuprof,
                                           double res_lim,
                                           bool realPart)
   : VectorCoefficient(3),
     type_(type),
     realPart_(realPart),
     nuprof_(nuprof),
     res_lim_(res_lim),
     omega_(omega),
     Bmag_(B.Norml2()),
     Jy_(0.0),
     xJ_(0.5),
     dx_(0.05),
     Lx_(1.0),
     kappa_(0.0),
     b_(B),
     bc_(3),
     bcc_(3),
     h_r_(3),
     h_i_(3),
     k_r_(3),
     k_i_(3),
     beta_r_(3),
     beta_i_(3),
     numbers_(number),
     charges_(charge),
     masses_(mass),
     temps_(temp)
{
   b_ *= 1.0 / Bmag_;

   {
      double bx = b_(0);
      double by = b_(1);
      double bz = b_(2);

      bc_(0) = by - bz;
      bc_(1) = bz - bx;
      bc_(2) = bx - by;

      bcc_(0) = by*by + bz*bz - bx*(by + bz);
      bcc_(1) = bz*bz + bx*bx - by*(bz + bx);
      bcc_(2) = bx*bx + by*by - bz*(bx + by);

      bc_  *= 1.0 / bc_.Norml2();
      bcc_ *= 1.0 / bcc_.Norml2();
   }

   beta_r_ = 0.0;
   beta_i_ = 0.0;

   double nue_ = 0;
   double nui_ = 0;
   double Ti_ = 0;
   double k_ = 18;
   double Rval_ = 0.0;
   double Lval_ = 0.0;
   double res_lim_ = 0.0;

   S_ = S_cold_plasma(omega_, k_, Bmag_, nue_, nui_, numbers_, charges_, masses_,
                      temps_, Ti_,
                      nuprof_, res_lim_, Rval_, Lval_);
   D_ = D_cold_plasma(omega_, k_, Bmag_, nue_, nui_, numbers_, charges_, masses_,
                      temps_, Ti_,
                      nuprof_, res_lim_, Rval_, Lval_);
   P_ = P_cold_plasma(omega_, k_, nue_, nui_, numbers_, charges_, masses_,
                      temps_, Ti_, nuprof_);

   switch (type_)
   {
      case 'L':
      {
         kappa_ = omega_ * sqrt(S_ - D_) / c0_;
         if (kappa_.imag() < 0.0) { kappa_ *= -1.0; }

         k_r_.Set(kappa_.real(), b_);
         k_i_.Set(kappa_.imag(), b_);

         complex<double> h = sqrt((S_ - D_) * (epsilon0_ / mu0_));

         h_r_.Set(-M_SQRT1_2 * h.real(), bcc_);
         h_r_.Add(-M_SQRT1_2 * h.imag(), bc_);
         h_i_.Set( M_SQRT1_2 * h.real(), bc_);
         h_i_.Add(-M_SQRT1_2 * h.imag(), bcc_);
      }
      break;
      case 'R':
      {
         kappa_ = omega_ * sqrt(S_ + D_) / c0_;
         if (kappa_.imag() < 0.0) { kappa_ *= -1.0; }

         k_r_.Set(kappa_.real(), b_);
         k_i_.Set(kappa_.imag(), b_);

         complex<double> h = sqrt((S_ + D_) * (epsilon0_ / mu0_));

         h_r_.Set(-M_SQRT1_2 * h.real(), bcc_);
         h_r_.Add( M_SQRT1_2 * h.imag(), bc_);
         h_i_.Set(-M_SQRT1_2 * h.real(), bc_);
         h_i_.Add(-M_SQRT1_2 * h.imag(), bcc_);
      }
      break;
      case 'O':
      {
         kappa_ = omega_ * sqrt(P_) / c0_;
         if (kappa_.imag() < 0.0) { kappa_ *= -1.0; }

         k_r_.Set(kappa_.real(), bc_);
         k_i_.Set(kappa_.imag(), bc_);

         complex<double> h = sqrt(P_ * (epsilon0_ / mu0_));

         h_r_.Set(h.real(), bcc_);
         h_i_.Set(h.imag(), bcc_);
      }
      break;
      case 'X':
      {
         kappa_ = omega_ * sqrt(S_ - D_ * D_ / S_) / c0_;
         if (kappa_.imag() < 0.0) { kappa_ *= -1.0; }

         k_r_.Set(kappa_.real(), bc_);
         k_i_.Set(kappa_.imag(), bc_);

         complex<double> h = S_ * sqrt(S_ - D_ * D_ / S_);
         h *= sqrt((epsilon0_ / mu0_) / (S_ * S_ + D_ * D_));

         h_r_.Set(-h.real(), b_);
         h_i_.Set(-h.imag(), b_);
      }
      break;
      case 'J':
         // MFEM_VERIFY(fabs(B_[2]) == Bmag_,
         //             "Current slab require a magnetic field in the z-direction.");
         h_r_ = 0.0;
         h_i_ = 0.0;
         k_r_ = 0.0;
         k_i_ = 0.0;
         break;
      default:
         h_r_ = 0.0;
         h_i_ = 0.0;
         k_r_ = 0.0;
         k_i_ = 0.0;
   }
}

void ColdPlasmaPlaneWaveH::Eval(Vector &V, ElementTransformation &T,
                                const IntegrationPoint &ip)
{
   V.SetSize(3);

   double x_data[3];
   Vector x(x_data, 3);
   T.Transform(ip, x);

   complex<double> i = complex<double>(0.0,1.0);

   switch (type_)
   {
      case 'L': // Left Circularly Polarized, propagating along B
      case 'R': // Right Circularly Polarized, propagating along B
      case 'O': // Ordinary wave propagating perpendicular to B
      case 'X': // eXtraordinary wave propagating perpendicular to B
      {
         complex<double> kx = 0.0;
         for (int d=0; d<3; d++)
         {
            kx += (k_r_[d] - beta_r_[d] + i * (k_i_[d] - beta_i_[d])) * x[d];
         }
         complex<double> phase = exp(i * kx);
         double phase_r = phase.real();
         double phase_i = phase.imag();

         if (realPart_)
         {
            for (int d=0; d<3; d++)
            {
               V[d] = h_r_[d] * phase_r - h_i_[d] * phase_i;
            }
         }
         else
         {
            for (int d=0; d<3; d++)
            {
               V[d] = h_r_[d] * phase_i + h_i_[d] * phase_r;
            }
         }
      }
      break;
      case 'J':  // Slab of current density perpendicular to propagation
      {
         if (true/* k_.Size() == 0 */)
         {
            complex<double> kE = omega_ * sqrt(S_ - D_ * D_ / S_) / c0_;

            complex<double> skL = sin(kE * Lx_);
            complex<double> E0 = i * Jy_ /
                                 (omega_ * epsilon0_ * skL *
                                  (S_ * S_ - D_ * D_));

            complex<double> Ex = i * D_ * E0;
            complex<double> Ey = S_ * E0;

            if (x[0] <= xJ_ - 0.5 * dx_)
            {
               complex<double> skLJ = sin(kE * (Lx_ - xJ_));
               complex<double> skd  = sin(kE * 0.5 * dx_);
               complex<double> skx  = sin(kE * x[0]);

               Ex *= -2.0 * skLJ * skd * skx;
               Ey *= -2.0 * skLJ * skd * skx;
            }
            else if (x[0] <= xJ_ + 0.5 * dx_)
            {
               complex<double> ck1  = cos(kE * (Lx_ - xJ_ - 0.5 * dx_));
               complex<double> ck2  = cos(kE * (xJ_ - 0.5 * dx_));
               complex<double> skx  = sin(kE * x[0]);
               complex<double> skLx = sin(kE * (Lx_ - x[0]));

               Ex *= skL - ck1 * skx - ck2 * skLx;
               Ey *= skL - ck1 * skx - ck2 * skLx;
            }
            else
            {
               complex<double> skJ  = sin(kE * xJ_);
               complex<double> skd  = sin(kE * 0.5 * dx_);
               complex<double> skLx = sin(kE * (Lx_ - x[0]));

               Ex *= -2.0 * skJ * skd * skLx;
               Ey *= -2.0 * skJ * skd * skLx;
            }

            if (realPart_)
            {
               V[0] = Ex.real();
               V[1] = Ey.real();
               V[2] = 0.0;
            }
            else
            {
               V[0] = Ex.imag();
               V[1] = Ey.imag();
               V[2] = 0.0;
            }
         }
         else
         {
            // General phase shift
            V = 0.0; // For now...
         }
      }
      break;
      case 'Z':
         V = 0.0;
         break;
   }
}


ColdPlasmaPlaneWaveE::ColdPlasmaPlaneWaveE(char type,
                                           double omega,
                                           const Vector & B,
                                           const Vector & number,
                                           const Vector & charge,
                                           const Vector & mass,
                                           const Vector & temp,
                                           int nuprof,
                                           double res_lim,
                                           bool realPart)
   : VectorCoefficient(3),
     type_(type),
     realPart_(realPart),
     nuprof_(nuprof),
     res_lim_(res_lim),
     omega_(omega),
     Bmag_(B.Norml2()),
     Jy_(0.0),
     xJ_(0.5),
     dx_(0.05),
     Lx_(1.0),
     kappa_(0.0),
     b_(B),
     bc_(3),
     bcc_(3),
     e_r_(3),
     e_i_(3),
     k_r_(3),
     k_i_(3),
     beta_r_(3),
     beta_i_(3),
     numbers_(number),
     charges_(charge),
     masses_(mass),
     temps_(temp)
{
   b_ *= 1.0 / Bmag_;

   {
      double bx = b_(0);
      double by = b_(1);
      double bz = b_(2);

      bc_(0) = by - bz;
      bc_(1) = bz - bx;
      bc_(2) = bx - by;

      bcc_(0) = by*by + bz*bz - bx*(by + bz);
      bcc_(1) = bz*bz + bx*bx - by*(bz + bx);
      bcc_(2) = bx*bx + by*by - bz*(bx + by);

      bc_  *= 1.0 / bc_.Norml2();
      bcc_ *= 1.0 / bcc_.Norml2();
   }

   beta_r_ = 0.0;
   beta_i_ = 0.0;

   double nue_ = 0;
   double nui_ = 0;
   double Ti_ = 0;
   double k_ = 18;
   double Rval_ = 0.0;
   double Lval_ = 0.0;
   double res_lim_ = 0.0;

   S_ = S_cold_plasma(omega_, k_, Bmag_, nue_, nui_, numbers_, charges_, masses_,
                      temps_, Ti_,
                      nuprof_, res_lim_, Rval_, Lval_);
   D_ = D_cold_plasma(omega_, k_, Bmag_, nue_, nui_, numbers_, charges_, masses_,
                      temps_, Ti_,
                      nuprof_, res_lim_, Rval_, Lval_);
   P_ = P_cold_plasma(omega_, k_, nue_, nui_, numbers_, charges_, masses_,
                      temps_, Ti_, nuprof_);

   switch (type_)
   {
      case 'L':
      {
         kappa_ = omega_ * sqrt(S_ - D_) / c0_;
         if (kappa_.imag() < 0.0) { kappa_ *= -1.0; }

         k_r_.Set(kappa_.real(), b_);
         k_i_.Set(kappa_.imag(), b_);

         e_r_.Set(M_SQRT1_2, bc_);
         e_i_.Set(M_SQRT1_2, bcc_);
      }
      break;
      case 'R':
      {
         kappa_ = omega_ * sqrt(S_ + D_) / c0_;
         if (kappa_.imag() < 0.0) { kappa_ *= -1.0; }

         k_r_.Set(kappa_.real(), b_);
         k_i_.Set(kappa_.imag(), b_);

         e_r_.Set( M_SQRT1_2, bc_);
         e_i_.Set(-M_SQRT1_2, bcc_);
      }
      break;
      case 'O':
      {
         kappa_ = omega_ * sqrt(P_) / c0_;
         if (kappa_.imag() < 0.0) { kappa_ *= -1.0; }

         k_r_.Set(kappa_.real(), bc_);
         k_i_.Set(kappa_.imag(), bc_);

         e_r_.Set(1.0, b_);
         e_i_ = 0.0;
      }
      break;
      case 'X':
      {
         kappa_ = omega_ * sqrt(S_ - D_ * D_ / S_) / c0_;
         if (kappa_.imag() < 0.0) { kappa_ *= -1.0; }

         k_r_.Set(kappa_.real(), bc_);
         k_i_.Set(kappa_.imag(), bc_);

         complex<double> den = sqrt(S_ * S_ + D_ * D_);
         complex<double> ec  = D_ / den;
         complex<double> ecc = S_ / den;

         e_r_.Set(ecc.real(), bcc_);
         e_r_.Add(ec.imag(), bc_);
         e_i_.Set(-ec.real(), bc_);
         e_i_.Add(ecc.imag(), bcc_);
      }
      break;
      case 'J':
         // MFEM_VERIFY(fabs(B_[2]) == Bmag_,
         //           "Current slab require a magnetic field in the z-direction.");
         e_r_ = 0.0;
         e_i_ = 0.0;
         k_r_ = 0.0;
         k_i_ = 0.0;
         break;
      default:
         e_r_ = 0.0;
         e_i_ = 0.0;
         k_r_ = 0.0;
         k_i_ = 0.0;
   }
}

void ColdPlasmaPlaneWaveE::Eval(Vector &V, ElementTransformation &T,
                                const IntegrationPoint &ip)
{
   V.SetSize(3);

   double x_data[3];
   Vector x(x_data, 3);
   T.Transform(ip, x);

   complex<double> i = complex<double>(0.0,1.0);

   switch (type_)
   {
      case 'L': // Left Circularly Polarized, propagating along B
      case 'R': // Right Circularly Polarized, propagating along B
      case 'O': // Ordinary wave propagating perpendicular to B
      case 'X': // eXtraordinary wave propagating perpendicular to B
      {
         complex<double> kx = 0.0;
         for (int d=0; d<3; d++)
         {
            kx += (k_r_[d] - beta_r_[d] + i * (k_i_[d] - beta_i_[d])) * x[d];
         }
         complex<double> phase = exp(i * kx);
         double phase_r = phase.real();
         double phase_i = phase.imag();

         if (realPart_)
         {
            for (int d=0; d<3; d++)
            {
               V[d] = e_r_[d] * phase_r - e_i_[d] * phase_i;
            }
         }
         else
         {
            for (int d=0; d<3; d++)
            {
               V[d] = e_r_[d] * phase_i + e_i_[d] * phase_r;
            }
         }
      }
      break;
      case 'J':  // Slab of current density perpendicular to propagation
      {
         // if (k_r_.Size() == 0 && k_i_.Size() == 0)
         //     {
         complex<double> kE = omega_ * sqrt(S_ - D_ * D_ / S_) / c0_;

         complex<double> skL = sin(kE * Lx_);
         complex<double> E0 = -1.0 * i * Jy_ /
                              (omega_ * epsilon0_ * skL *
                               (S_ * S_ - D_ * D_));

         complex<double> Ex = i * D_ * E0;
         complex<double> Ey = S_ * E0;

         if (x[0] <= xJ_ - 0.5 * dx_)
         {
            complex<double> skLJ = sin(kE * (Lx_ - xJ_));
            complex<double> skd  = sin(kE * 0.5 * dx_);
            complex<double> skx  = sin(kE * x[0]);

            Ex *= -2.0 * skLJ * skd * skx;
            Ey *= -2.0 * skLJ * skd * skx;
         }
         else if (x[0] <= xJ_ + 0.5 * dx_)
         {
            complex<double> ck1  = cos(kE * (Lx_ - xJ_ - 0.5 * dx_));
            complex<double> ck2  = cos(kE * (xJ_ - 0.5 * dx_));
            complex<double> skx  = sin(kE * x[0]);
            complex<double> skLx = sin(kE * (Lx_ - x[0]));

            Ex *= skL - ck1 * skx - ck2 * skLx;
            Ey *= skL - ck1 * skx - ck2 * skLx;
         }
         else
         {
            complex<double> skJ  = sin(kE * xJ_);
            complex<double> skd  = sin(kE * 0.5 * dx_);
            complex<double> skLx = sin(kE * (Lx_ - x[0]));

            Ex *= -2.0 * skJ * skd * skLx;
            Ey *= -2.0 * skJ * skd * skLx;
         }

         if (realPart_)
         {
            V[0] = Ex.real();
            V[1] = Ey.real();
            V[2] = 0.0;
         }
         else
         {
            V[0] = Ex.imag();
            V[1] = Ey.imag();
            V[2] = 0.0;
         }
         // }
         /*
         else
         {
         // General phase shift
         V = 0.0; // For now...
         }
         */
      }
      break;
      case 'Z':
         V = 0.0;
         break;
   }
}