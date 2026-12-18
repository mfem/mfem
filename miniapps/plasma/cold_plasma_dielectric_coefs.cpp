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

#include "cold_plasma_dielectric_coefs.hpp"
#include "Faddeeva.cc"

using namespace std;
namespace mfem
{
using namespace common;

namespace plasma
{

// k_parallel [1/m] used by the warm-plasma dielectric wherever the supplied
// k is below 1 1/m (e.g. no phase factor). Set from stix3d with -kpar.
static double warm_kpar_default_ = 18.0;
void   SetWarmKparDefault(double kpar) { warm_kpar_default_ = kpar; }
double GetWarmKparDefault() { return warm_kpar_default_; }

// Threshold [1/m] below which the warm routines replace the supplied k_par
// by warm_kpar_default_. Default 1 (the original behaviour). Lower it (e.g. 0)
// to pass small physical k_par through, as with -nonTok -nt-kfloor 0.
// k_par <= 0 always falls back, to avoid dividing by zero.
// Set from stix2d with -warm-kmin.
static double warm_kpar_min_ = 1.0;
void   SetWarmKparMin(double kmin) { warm_kpar_min_ = kmin; }
double GetWarmKparMin() { return warm_kpar_min_; }

// Smooth lower bound [1/m] on the -nonTok k_parallel (see nontok_kpar).
// Keep it >= warm_kpar_min_ (-warm-kmin) so the fallback to
// warm_kpar_default_ in the warm routines never fires; with -warm-kmin 0,
// -nt-kfloor 0 gives the physical (unfloored) k_par. Set with -nt-kfloor.
static double nontok_kfloor_ = 1.0;
void   SetNonTokKfloor(double kfloor) { nontok_kfloor_ = kfloor; }
double GetNonTokKfloor() { return nontok_kfloor_; }

complex<double> Zfunction(complex<double> xi)
{
   return complex<double>(0,1)*sqrt(M_PI)*Faddeeva::w(xi);
}

// Conventions (exp(-i omega t)), signed Om_s = q_s B / m_s:
//   R_s = -wp^2 / ( w (w + i nu_s + Om_s) )
//   L_s = -wp^2 / ( w (w + i nu_s + i nu_res - Om_s) )
//   P_s = -wp^2 / ( w (w + i nu_s) )
//   R = 1 + sum R_s,  L = 1 + sum L_s,  S = (R+L)/2,  D = (R-L)/2,  P = 1 + sum P_s
// Electrons (i == 0): collisions ONLY through m_eff = m (1 + i nu_ei/omega)  (nu_s = 0)
// Ions (i >= 1):      omega -> omega + i*nui in every denominator
// nu_res = res_lim * omega * exp(-(1 - Re(Om)/omega)^2): extra L-only damping near the
//   cyclotron resonance. It affects L, S and D, but NOT R or P.

// ---------------------------------------------------------------- shared helpers

// Per-species R and L contributions.
static inline void species_RL(double omega,
                              double nu_R,
                              double nu_L,
                              const complex<double> & w_p,
                              const complex<double> & w_c,
                              complex<double> & Rs,
                              complex<double> & Ls)
{
   const complex<double> I(0.0, 1.0);
   const complex<double> wp2 = w_p * w_p;
   Rs = -wp2 / (omega * (omega + I * nu_R + w_c));
   Ls = -wp2 / (omega * (omega + I * nu_L - w_c));
}

// 1 + i nu_ei/omega, the factor multiplying the electron mass.
static inline complex<double>
electron_collision_correction(double omega,
                              double nue,
                              int nuprof,
                              const Vector & number,
                              const Vector & charge,
                              const Vector & mass,
                              const Vector & temp)
{
   double n = fabs(number[0]);
   double q = charge[0];
   double m = mass[0];
   double Te = fabs(temp[0]) * q_;
   double coul_log = CoulombLog(n, Te);
   double nuei = (nuprof == 0) ?
                 nu_ei(q, coul_log, m, Te, n) + nue :
                 nue;
   return complex<double>(1.0, nuei / omega);
}

// Extra L-only damping near the cyclotron resonance.
static inline double resonance_damping(double omega,
                                       double res_lim,
                                       const complex<double> & w_c)
{
   if (res_lim == 0.0) { return 0.0; }
   return res_lim * omega * exp(-pow(1.0 - w_c.real() / omega, 2));
}

// Everything one species needs.
struct SpeciesTerms
{
   complex<double> Rs, Ls, Ps;
};

static inline SpeciesTerms species_terms(int i,
                                         double omega,
                                         double Bmag,
                                         double nui,
                                         double res_lim,
                                         const complex<double> & collision_correction,
                                         const Vector & number,
                                         const Vector & charge,
                                         const Vector & mass)
{
   const complex<double> I(0.0, 1.0);
   double n = fabs(number[i]);                         
   double q = charge[i];
   double m = mass[i];
   complex<double> m_eff = m;
   if (i == 0) { m_eff = m * collision_correction; }

   complex<double> w_c = omega_c(Bmag, q, m_eff);
   complex<double> w_p = omega_p(n, q, m_eff);

   double nu_s = (i == 0) ? 0.0 : nui;
   double nu_res = resonance_damping(omega, res_lim, w_c);

   SpeciesTerms t;
   species_RL(omega, nu_s, nu_s + nu_res, w_p, w_c, t.Rs, t.Ls);
   t.Ps = -w_p * w_p / (omega * (omega + I * nu_s));
   return t;
}

complex<double> S_cold_plasma(double omega,
                              double kparallel,
                              double Bmag,
                              double nue,
                              double nui,
                              const Vector & number,
                              const Vector & charge,
                              const Vector & mass,
                              const Vector & temp,
                              double iontemp,
                              int nuprof,
                              double res_lim,
                              double Rval,
                              double Lval)
{
   complex<double> cc = electron_collision_correction(omega, nue, nuprof,
                                                      number, charge, mass, temp);
   complex<double> val(1.0, 0.0);
   for (int i=0; i<number.Size(); i++)
   {
      SpeciesTerms t = species_terms(i, omega, Bmag, nui, res_lim, cc,
                                     number, charge, mass);
      val += 0.5 * (t.Rs + t.Ls);
   }

   return val;
}

complex<double> D_cold_plasma(double omega,
                              double kparallel,
                              double Bmag,
                              double nue,
                              double nui,
                              const Vector & number,
                              const Vector & charge,
                              const Vector & mass,
                              const Vector & temp,
                              double iontemp,
                              int nuprof,
                              double res_lim,
                              double Rval,
                              double Lval)
{
   complex<double> cc = electron_collision_correction(omega, nue, nuprof,
                                                      number, charge, mass, temp);
   complex<double> val(0.0, 0.0);
   for (int i=0; i<number.Size(); i++)
   {
      SpeciesTerms t = species_terms(i, omega, Bmag, nui, res_lim, cc,
                                     number, charge, mass);
      val += 0.5 * (t.Rs - t.Ls);
   }
   return val;
}

complex<double> P_cold_plasma(double omega,
                              double kparallel,
                              double nue,
                              double nui,
                              const Vector & number,
                              const Vector & charge,
                              const Vector & mass,
                              const Vector & temp,
                              double iontemp,
                              int nuprof)
{
   complex<double> cc = electron_collision_correction(omega, nue, nuprof,
                                                      number, charge, mass, temp);
   complex<double> val(1.0, 0.0);
   for (int i=0; i<number.Size(); i++)
   {
      SpeciesTerms t = species_terms(i, omega, 0.0, nui, 0.0, cc,
                                     number, charge, mass);
      val += t.Ps;
   }
   return val;
}

void SDP_cold_plasma_by_species(double omega,
                                double Bmag,
                                double nue,
                                double nui,
                                const Vector & number,
                                const Vector & charge,
                                const Vector & mass,
                                const Vector & temp,
                                int nuprof,
                                double res_lim,
                                int i,
                                complex<double> & S,
                                complex<double> & D,
                                complex<double> & P)
{
   complex<double> cc = electron_collision_correction(omega, nue, nuprof,
                                                      number, charge, mass, temp);
   SpeciesTerms t = species_terms(i, omega, Bmag, nui, res_lim, cc,
                                  number, charge, mass);
   // Same per-species terms that S_cold_plasma, D_cold_plasma and
   // P_cold_plasma sum over (P_s does not depend on Bmag or res_lim)
   S = 0.5 * (t.Rs + t.Ls);
   D = 0.5 * (t.Rs - t.Ls);
   P = t.Ps;
}

void StixCoefs_cold_plasma(Vector &V,
                           double omega,
                           double Bmag,
                           double nue,
                           double nui,
                           const Vector & number,
                           const Vector & charge,
                           const Vector & mass,
                           const Vector & temp,
                           double iontemp,
                           int nuprof,
                           double res_lim,
                           bool realPart)
{
   V.SetSize(5);
   complex<double> cc = electron_collision_correction(omega, nue, nuprof,
                                                      number, charge, mass, temp);
   complex<double> S(1.0, 0.0);
   complex<double> P(1.0, 0.0);
   complex<double> D(0.0, 0.0);
   complex<double> R(1.0, 0.0);
   complex<double> L(1.0, 0.0);

   for (int i=0; i<number.Size(); i++)
   {
      SpeciesTerms t = species_terms(i, omega, Bmag, nui, res_lim, cc,
                                     number, charge, mass);
      R += t.Rs;
      L += t.Ls;
      S += 0.5 * (t.Rs + t.Ls);
      D += 0.5 * (t.Rs - t.Ls);
      P += t.Ps;
   }
   if (realPart)
   {
      V[0] = S.real();
      V[1] = P.real();
      V[2] = D.real();
      V[3] = R.real();
      V[4] = L.real();
   }
   else
   {
      V[0] = S.imag();
      V[1] = P.imag();
      V[2] = D.imag();
      V[3] = R.imag();
      V[4] = L.imag();
   }
}

complex<double> R_cold_plasma(double omega,
                              double Bmag,
                              double nue,
                              double nui,
                              const Vector & number,
                              const Vector & charge,
                              const Vector & mass,
                              const Vector & temp,
                              double iontemp,
                              int nuprof)
{
   complex<double> cc = electron_collision_correction(omega, nue, nuprof,
                                                      number, charge, mass, temp);
   complex<double> val(1.0, 0.0);
   for (int i=0; i<number.Size(); i++)
   {
      SpeciesTerms t = species_terms(i, omega, Bmag, nui, 0.0, cc,
                                     number, charge, mass);
      val += t.Rs;
   }
   return val;
}

complex<double> L_cold_plasma(double omega,
                              double Bmag,
                              double nue,
                              double nui,
                              const Vector & number,
                              const Vector & charge,
                              const Vector & mass,
                              const Vector & temp,
                              double iontemp,
                              int nuprof,
                              double res_lim)
{
   complex<double> cc = electron_collision_correction(omega, nue, nuprof,
                                                      number, charge, mass, temp);
   complex<double> val(1.0, 0.0);
   for (int i=0; i<number.Size(); i++)
   {
      SpeciesTerms t = species_terms(i, omega, Bmag, nui, res_lim, cc,
                                     number, charge, mass);
      val += t.Ls;
   }
   return val;
}

// Artificial ion damping at the LH resonance (S = 0) and the
// ion-ion hybrid / fast-wave resonance (S = n_par^2).
static inline double resonance_nu(double omega, double kparallel, double nui,
                                  double Rval, double Lval)
{
   const double c0 = 3e8;
   const double npar2 = pow(kparallel * c0 / omega, 2);
   const double S = 0.5 * (Rval + Lval);

   const double lh_width  = 10.0;          // width in S around S = 0
   const double iih_width = 0.2 * npar2;   // width in S around S = n_par^2 (~4 mm here)

   const double x_lh  = S / lh_width;
   const double x_iih = (S - npar2) / iih_width;

   double g = 0.0;
   if (fabs(x_lh)  < 5.0) { g += exp(-x_lh  * x_lh ); }
   if (fabs(x_iih) < 5.0) { g += exp(-x_iih * x_iih); }
   return nui * g / omega;
}

complex<double> epxx_warm_plasma_by_species(double omega,
                              double kparallel,
                              double Bmag,
                              double nue,
                              double nui,
                              const Vector & number,
                              const Vector & charge,
                              const Vector & mass,
                              const Vector & temp,
                              double iontemp,
                              int nuprof,
                              double Rval,
                              double Lval,
                              int i)
{
   if (kparallel < warm_kpar_min_ || kparallel <= 0.0) { kparallel = warm_kpar_default_; }
   double n = fabs(number[i]);  
   double q = charge[i];
   double m = mass[i];
   double Te = fabs(temp[0]) * q_;
   double Ti = iontemp * q_;

   double coul_log = CoulombLog(n, Te);
   double nuei = (nuprof == 0) ?
                 nu_ei(q, coul_log, m, Te, n) :
                 nue;
   complex<double> collision_correction(1.0, nuei/omega);
   complex<double> m_eff = m;
   if (i == 0) { m_eff = m * collision_correction; }

   complex<double> w_c = omega_c(Bmag, q, m_eff);
   complex<double> w_p = omega_p(n, q, m_eff);
   double T = Te;
   if (i == 3) {T = Te + Ti;}
   complex<double> vth = vthermal(T, m_eff);

   complex<double> comp_val(0.0,1.0);
   double rho_i = 0.0;
   for (int j=1; j<number.Size(); j++)
   {
      double temp_den = fabs(number[j]); 
      rho_i += temp_den*mass[j]*amu_;
   }
   double kperp = (omega*sqrt(mu0_*rho_i))/Bmag;
   complex<double> lambda = pow(kperp*vth,2.0)/(2.0*pow(w_c,2.0));

   complex<double> omega_eff(omega, 0.0);
   if (i != 0)
   {
      omega_eff = omega * (1.0 + comp_val * resonance_nu(omega, kparallel, nui, Rval, Lval));
   }

   // n = 0 harmonic is zero

   // n = 1 harmonic:
   complex<double> Zp1 = Zfunction((omega_eff - w_c)/(kparallel*vth));
   complex<double> Zm1 = Zfunction((omega_eff + w_c)/(kparallel*vth));

   complex<double> n1 = ((w_p*w_p)/omega)*(0.5)*(1.0 - lambda)*((Zp1+Zm1)/(kparallel*vth));

   complex<double> Zp2 = Zfunction((omega_eff - 2.0*w_c)/(kparallel*vth));
   complex<double> Zm2 = Zfunction((omega_eff + 2.0*w_c)/(kparallel*vth));
      
   complex<double> n2 = ((w_p*w_p)/omega)*lambda*(0.5)*((Zp2+Zm2)/(kparallel*vth));
         
   return n1 + n2;
}


complex<double> epyy_warm_plasma_by_species(double omega,
                              double kparallel,
                              double Bmag,
                              double nue,
                              double nui,
                              const Vector & number,
                              const Vector & charge,
                              const Vector & mass,
                              const Vector & temp,
                              double iontemp,
                              int nuprof,
                              double Rval,
                              double Lval,
                              int i)
{
   if (kparallel < warm_kpar_min_ || kparallel <= 0.0) { kparallel = warm_kpar_default_; }
   double n = fabs(number[i]);  
   double q = charge[i];
   double m = mass[i];
   double Te = fabs(temp[0]) * q_;
   double Ti = iontemp * q_;
   
   double coul_log = CoulombLog(n, Te);
   double nuei = (nuprof == 0) ?
                 nu_ei(q, coul_log, m, Te, n) :
                 nue;
   complex<double> collision_correction(1.0, nuei/omega);
   complex<double> m_eff = m;
   if (i == 0) { m_eff = m * collision_correction; }

   complex<double> w_c = omega_c(Bmag, q, m_eff);
   complex<double> w_p = omega_p(n, q, m_eff);
   double T = Te;
   if (i == 3) {T = Te + Ti;}
   complex<double> vth = vthermal(T, m_eff);

   complex<double> comp_val(0.0,1.0);
   double rho_i = 0.0;
   for (int j=1; j<number.Size(); j++)
   {
      double temp_den = fabs(number[j]); 
      rho_i += temp_den*mass[j]*amu_;
   }
   double kperp = (omega*sqrt(mu0_*rho_i))/Bmag;
   complex<double> lambda = pow(kperp*vth,2.0)/(2.0*pow(w_c,2.0));

   complex<double> omega_eff(omega, 0.0);
   if (i != 0)
   {
      omega_eff = omega * (1.0 + comp_val * resonance_nu(omega, kparallel, nui, Rval, Lval));
   }

   // n = 0 harmonic:
   complex<double> Z0 = Zfunction(omega_eff/(kparallel*vth));
   complex<double> n0 = (2.0*lambda)*((w_p*w_p)/omega)*(Z0/(kparallel*vth));

   // n = 1 harmonic:
   complex<double> Zp1 = Zfunction((omega_eff - w_c)/(kparallel*vth));
   complex<double> Zm1 = Zfunction((omega_eff + w_c)/(kparallel*vth));

   complex<double> n1 = ((w_p*w_p)/omega)*(0.5)*(1.0 - 3.0*lambda)*((Zp1+Zm1)/(kparallel*vth));

   complex<double> Zp2 = Zfunction((omega_eff - 2.0*w_c)/(kparallel*vth));
   complex<double> Zm2 = Zfunction((omega_eff + 2.0*w_c)/(kparallel*vth));
      
   complex<double> n2 = ((w_p*w_p)/omega)*lambda*(0.5)*((Zp2+Zm2)/(kparallel*vth));

   return n0 + n1 + n2;
}


complex<double> epxy_warm_plasma_by_species(double omega,
                              double kparallel,
                              double Bmag,
                              double nue,
                              double nui,
                              const Vector & number,
                              const Vector & charge,
                              const Vector & mass,
                              const Vector & temp,
                              double iontemp,
                              int nuprof,
                              double Rval,
                              double Lval,
                              int i)
{
   if (kparallel < warm_kpar_min_ || kparallel <= 0.0) { kparallel = warm_kpar_default_; }
   double n = fabs(number[i]);  
   double q = charge[i];
   double m = mass[i];
   double Te = fabs(temp[0]) * q_;
   double Ti = iontemp * q_;
   
   double coul_log = CoulombLog(n, Te);
   double nuei = (nuprof == 0) ?
                 nu_ei(q, coul_log, m, Te, n) :
                 nue;
   complex<double> collision_correction(1.0, nuei/omega);
   complex<double> m_eff = m;
   if (i == 0) { m_eff = m * collision_correction; }

   complex<double> w_c = omega_c(Bmag, q, m_eff);
   complex<double> w_p = omega_p(n, q, m_eff);
   double T = Te;
   if (i == 3) {T = Te + Ti;}
   complex<double> vth = vthermal(T, m_eff);

   complex<double> comp_val(0.0,1.0);
   double rho_i = 0.0;
   for (int j=1; j<number.Size(); j++)
   {
      double temp_den = fabs(number[j]); 
      rho_i += temp_den*mass[j]*amu_;
   }
   double kperp = (omega*sqrt(mu0_*rho_i))/Bmag;
   complex<double> lambda = pow(kperp*vth,2.0)/(2.0*pow(w_c,2.0));

   complex<double> omega_eff(omega, 0.0);
   if (i != 0)
   {
      omega_eff = omega * (1.0 + comp_val * resonance_nu(omega, kparallel, nui, Rval, Lval));
   }

   // n = 0 harmonic is zero

   // n = 1 harmonic:
   complex<double> Zp1 = Zfunction((omega_eff - w_c)/(kparallel*vth));
   complex<double> Zm1 = Zfunction((omega_eff + w_c)/(kparallel*vth));

   complex<double> n1 = ((w_p*w_p)/omega)*(-0.5)*(1.0-2.0*lambda)*((Zp1-Zm1)/(kparallel*vth));

   complex<double> Zp2 = Zfunction((omega_eff - 2.0*w_c)/(kparallel*vth));
   complex<double> Zm2 = Zfunction((omega_eff + 2.0*w_c)/(kparallel*vth));
      
   complex<double> n2 = ((w_p*w_p)/omega)*lambda*(-0.5)*((Zp2-Zm2)/(kparallel*vth));
         
   return n1 + n2;
}

complex<double> epzz_warm_plasma_by_species(double omega,
                              double Bmag,
                              double kparallel,
                              double nue,
                              const Vector & number,
                              const Vector & charge,
                              const Vector & mass,
                              const Vector & temp,
                              double iontemp,
                              int nuprof,
                              int i)
{
   if (kparallel < warm_kpar_min_ || kparallel <= 0.0) { kparallel = warm_kpar_default_; }
   double n = fabs(number[i]);  
   double q = charge[i];
   double m = mass[i];
   double Te = fabs(temp[0]) * q_;
   double Ti = iontemp * q_;
   
   double coul_log = CoulombLog(n, Te);
   double nuei = (nuprof == 0) ?
                 nu_ei(q, coul_log, m, Te, n) :
                 nue;
   complex<double> collision_correction(1.0, nuei/omega);
   complex<double> m_eff = m;
   if (i == 0) { m_eff = m * collision_correction; }

   complex<double> w_c = omega_c(Bmag, q, m_eff);
   complex<double> w_p = omega_p(n, q, m_eff);
   double T = Te;
   if (i == 3) {T = Te + Ti;}
   complex<double> vth = vthermal(T, m_eff);

   complex<double> comp_val(0.0,1.0);
   double rho_i = 0.0;
   for (int j=1; j<number.Size(); j++)
   {
      double temp_den = fabs(number[j]); 
      rho_i += temp_den*mass[j]*amu_;
   }
   double kperp = (omega*sqrt(mu0_*rho_i))/Bmag;
   complex<double> lambda = pow(kperp*vth,2.0)/(2.0*pow(w_c,2.0));

   // n = 0 harmonic:
   complex<double> zeta0 = omega/(kparallel*vth);
   complex<double> Z0 = Zfunction(zeta0);
   complex<double> B0 = (1.0/kparallel)*(1.0 + zeta0*Z0);

   return ((w_p*w_p)/omega)*(2.0*omega)/(kparallel*vth*vth)*(1.0 - lambda)*B0;
}


complex<double> epyz_warm_plasma_by_species(double omega,
                              double kparallel,
                              double Bmag,
                              double nue,
                              double nui,
                              const Vector & number,
                              const Vector & charge,
                              const Vector & mass,
                              const Vector & temp,
                              double iontemp,
                              int nuprof,
                              double Rval,
                              double Lval,
                              int i)
{
   if (kparallel < warm_kpar_min_ || kparallel <= 0.0) { kparallel = warm_kpar_default_; }
   double n = fabs(number[i]);  
   double q = charge[i];
   double m = mass[i];
   double Te = fabs(temp[0]) * q_;
   double Ti = iontemp * q_;
   
   double coul_log = CoulombLog(n, Te);
   double nuei = (nuprof == 0) ?
                 nu_ei(q, coul_log, m, Te, n) :
                 nue;
   complex<double> collision_correction(1.0, nuei/omega);
   complex<double> m_eff = m;
   if (i == 0) { m_eff = m * collision_correction; }

   complex<double> w_c = omega_c(Bmag, q, m_eff);
   complex<double> w_p = omega_p(n, q, m_eff);
   double T = Te;
   if (i == 3) {T = Te + Ti;}
   complex<double> vth = vthermal(T, m_eff);

   complex<double> comp_val(0.0,1.0);
   double rho_i = 0.0;
   for (int j=1; j<number.Size(); j++)
   {
      double temp_den = fabs(number[j]); 
      rho_i += temp_den*mass[j]*amu_;
   }
   double kperp = (omega*sqrt(mu0_*rho_i))/Bmag;
   complex<double> lambda = pow(kperp*vth,2.0)/(2.0*pow(w_c,2.0));

   // n = 0 harmonic:
   complex<double> zeta0 = omega/(kparallel*vth);
   complex<double> Z0 = Zfunction(zeta0);
   complex<double> B0 = (1.0/kparallel)*(1.0 + zeta0*Z0);
         
   return ((w_p*w_p)/omega)*(kperp/(2.0*w_c))*(2.0-3.0*lambda)*B0;
}


// Undamped warm-plasma S = 1 + sum_s Re(eps_xx,s), evaluated with nui = 0 so
// resonance_nu() contributes nothing. Used ONLY in the thermal branches to
// centre the artificial resonance damping on the warm S = 0 (LH) and
// S = n_par^2 (ion-ion hybrid) layers. Cold-plasma coefficients never call it.
static double warm_S_trigger(double omega,
                             double kparallel,
                             double Bmag,
                             double nue,
                             const Vector & number,
                             const Vector & charge,
                             const Vector & mass,
                             const Vector & temp,
                             double iontemp,
                             int nuprof)
{
   double S = 1.0;
   for (int i=0; i<number.Size(); i++)
   {
      S += epxx_warm_plasma_by_species(omega, kparallel, Bmag, nue, 0.0,
                                       number, charge, mass, temp, iontemp,
                                       nuprof, 0.0, 0.0, i).real();
   }
   return S;
}

// Warm-plasma L for parallel propagation at a given k_parallel:
//   L = 1 + L_e(cold, with the electron collision correction)
//         + sum_ions (wp_s^2/omega) Z((omega - Om_s)/(k vth_s)) / (k vth_s)
// This is the n = 1 term of epxx - epxy with lambda -> 0, and reduces to the
// cold L_s = -wp^2/(omega (omega - Om_s)) for k vth_s << |omega - Om_s|.
// Ion vth uses the same temperature as the warm routines (Te, or Te + Ti
// for species 3) so it matches the Doppler width they actually use.
static complex<double> L_warm_parallel(double omega,
                                       double Bmag,
                                       double kpar,
                                       const complex<double> & cc,
                                       const Vector & number,
                                       const Vector & charge,
                                       const Vector & mass,
                                       const Vector & temp,
                                       double iontemp)
{
   SpeciesTerms te = species_terms(0, omega, Bmag, 0.0, 0.0, cc,
                                   number, charge, mass);
   complex<double> L = 1.0 + te.Ls;

   const double Te = fabs(temp[0]) * q_;
   for (int i=1; i<number.Size(); i++)
   {
      double n = fabs(number[i]);
      if (n <= 0.0) { continue; }
      double wc  = omega_c(Bmag, charge[i], mass[i]);
      double wp  = omega_p(n, charge[i], mass[i]);
      double T   = (i == 3) ? Te + iontemp * q_ : Te;
      double kv  = kpar * vthermal(T, mass[i]);
      if (kv > 1e-12 * omega)
      {
         L += (wp * wp / omega) * Zfunction((omega - wc) / kv) / kv;
      }
      else
      {
         L += -wp * wp / (omega * (omega - wc));   // cold limit
      }
   }
   return L;
}

// k_parallel for -nonTok (L-wave launch, e.g. a levitated dipole), thermal
// branches only. Replaces k_par = Re(sqrt(L_cold)) * omega/c, which diverges
// at the cold ion cyclotron resonances (L -> +-inf, inf/NaN exactly at
// omega = Om_i) and drops to 0 where L < 0, so the warm routines jumped to the
// 18 1/m default there.
//
// Here k_par solves the warm parallel L-wave relation self-consistently,
//    k = (omega/c) |sqrt(L_warm(k))|,
// by the damped fixed-point iteration k <- sqrt(k * g(k)). Where L > 0 this
// is the propagating k_par; where L < 0 it is the evanescence rate, and it
// stays finite and continuous through every ion resonance, all ion species
// included (near a resonance it approaches (omega wp^2/(c^2 vth))^(1/3)).
// A smooth floor is then applied: k = sqrt(k^2 + kfloor^2).
static double nontok_kpar(double omega,
                          double Bmag,
                          const Vector & number,
                          const Vector & charge,
                          const Vector & mass,
                          const Vector & temp,
                          double iontemp,
                          int nuprof)
{
   const double k0 = omega / 3e8;
   const complex<double> cc = electron_collision_correction(omega, 0.0, nuprof,
                                                            number, charge,
                                                            mass, temp);

   // Initial guess from the cold L, kept finite
   complex<double> Lc = L_cold_plasma(omega, Bmag, 0.0, 0.0,
                                      number, charge, mass,
                                      temp, 0.0, nuprof, 0.0);
   double k = k0 * std::abs(sqrt(Lc));
   if (!std::isfinite(k) || k > 1e3) { k = 1e3; }
   if (k < 1e-3) { k = 1e-3; }

   for (int it=0; it<50; it++)
   {
      complex<double> Lw = L_warm_parallel(omega, Bmag, k, cc, number, charge,
                                           mass, temp, iontemp);
      double g = k0 * std::abs(sqrt(Lw));
      if (!std::isfinite(g)) { break; }
      g = std::max(g, 1e-3);
      double knew = sqrt(k * g);
      bool done = fabs(knew - k) < 1e-6 * k;
      k = knew;
      if (done) { break; }
   }

   return sqrt(k * k + nontok_kfloor_ * nontok_kfloor_);
}

// ------------------------------------------------------------------------
// Stix frame shared by the warm dielectric (lab <-> Stix rotation) and the
// E_+/E_- diagnostics (StixFrame):
//    z' = b_hat,  y' = toroidal reference projected perpendicular to b,
//    x' = y' x b  (k_perp direction of the warm tensor; in-plane, across
//                  flux surfaces for an axisymmetric poloidal field)
// The toroidal reference is phi_hat about the device axis for 3D toroidal
// geometry (stix2d -cyl wedge: x = R cos phi, y = R sin phi, z = Z; stix3d
// with an axisymmetric B profile), and the constant component 2 otherwise
// (the out-of-plane z of the stix2d slab x = R, y = Z, z, or a stix3d slab
// run). The constant choice reproduces the original rotation exactly; the
// toroidal one replaces the vertical Z, which had put k_perp along phi and
// flipped it at the midplane.
//    stix_frame_axis_ = -1 : constant reference (0, 0, 1)
//                        2 : phi_hat about the z axis (R = sqrt(x^2 + y^2))
//                        1 : phi_hat about the y axis (R = sqrt(x^2 + z^2),
//                            stix3d -zyx layout)
// ------------------------------------------------------------------------
static int stix_frame_axis_ = -1;
void SetStixFrameToroidalAxis(int axis)
{
   stix_frame_axis_ = (axis == 1 || axis == 2) ? axis : -1;
}
void SetStixFrameCylindrical(bool cyl) { stix_frame_axis_ = cyl ? 2 : -1; }

void StixPerpBasis(const double b[3], const double a[3],
                   double ex[3], double ey[3])
{
   double ab = a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
   for (int i=0; i<3; i++) { ey[i] = a[i] - ab * b[i]; }
   double ny = sqrt(ey[0]*ey[0] + ey[1]*ey[1] + ey[2]*ey[2]);
   if (ny < 1e-12)
   {
      // b parallel to the reference: use y (or x) instead
      const double alt[3] = { (fabs(b[1]) < 0.9) ? 0.0 : 1.0,
                              (fabs(b[1]) < 0.9) ? 1.0 : 0.0, 0.0 };
      ab = alt[0]*b[0] + alt[1]*b[1] + alt[2]*b[2];
      for (int i=0; i<3; i++) { ey[i] = alt[i] - ab * b[i]; }
      ny = sqrt(ey[0]*ey[0] + ey[1]*ey[1] + ey[2]*ey[2]);
   }
   for (int i=0; i<3; i++) { ey[i] /= ny; }

   ex[0] = ey[1]*b[2] - ey[2]*b[1];
   ex[1] = ey[2]*b[0] - ey[0]*b[2];
   ex[2] = ey[0]*b[1] - ey[1]*b[0];
}

// Toroidal reference direction at the point (see above)
static void stix_reference(ElementTransformation &T,
                           const IntegrationPoint &ip, double a[3])
{
   a[0] = 0.0; a[1] = 0.0; a[2] = 1.0;
   if (stix_frame_axis_ < 0) { return; }

   Vector xyz(3);
   T.SetIntPoint(&ip);
   T.Transform(ip, xyz);
   if (stix_frame_axis_ == 2)
   {
      const double r = sqrt(xyz[0] * xyz[0] + xyz[1] * xyz[1]);
      if (r > 0.0) { a[0] = -xyz[1] / r; a[1] = xyz[0] / r; a[2] = 0.0; }
      else         { a[0] = 0.0;         a[1] = 1.0;        a[2] = 0.0; }
   }
   else
   {
      const double r = sqrt(xyz[0] * xyz[0] + xyz[2] * xyz[2]);
      if (r > 0.0) { a[0] = xyz[2] / r; a[1] = 0.0; a[2] = -xyz[0] / r; }
      else         { a[0] = 1.0;        a[1] = 0.0; a[2] = 0.0; }
   }
}

// Rotate a warm-plasma tensor given in the Stix frame (exx, eyy, ezz, exy,
// eyz) into the lab frame: ep = R M R^T, R = [x' y' b] (columns), with
//    M = [ exx      -i exy    0      ]
//        [ i exy     eyy     -i eyz  ]
//        [ 0         i eyz    ezz    ]
// This is exactly what the original general-orientation formula computed
// (to round-off), so slab (-cart) results are unchanged. Note: the original
// special case for b along z used +i eyz in M(1,2) instead; it was only hit
// for b exactly along z and has been dropped in favour of this convention.
// The rotation is linear, so it applies to the total or one species.
static void stix_to_lab(const double b[3], const double a[3],
                        const complex<double> & exx,
                        const complex<double> & eyy,
                        const complex<double> & ezz,
                        const complex<double> & exy,
                        const complex<double> & eyz,
                        complex<double> ep[3][3])
{
   const complex<double> I(0.0, 1.0);
   double ex[3], ey[3];
   StixPerpBasis(b, a, ex, ey);
   const double * R[3] = { ex, ey, b };   // R[k][i] = column k, component i

   const complex<double> M[3][3] =
   {
      { exx,     -I * exy,  0.0      },
      { I * exy,  eyy,     -I * eyz  },
      { 0.0,      I * eyz,  ezz      }
   };

   for (int i=0; i<3; i++)
   {
      for (int j=0; j<3; j++)
      {
         complex<double> sum(0.0, 0.0);
         for (int k=0; k<3; k++)
         {
            for (int l=0; l<3; l++)
            {
               if (M[k][l] == 0.0) { continue; }
               sum += R[k][i] * M[k][l] * R[l][j];
            }
         }
         ep[i][j] = sum;
      }
   }
}

// """""""""""""""""""""""""""""""""""""""""""""""""""""""
// Jim's old sheath impedance parameterization code for Kohno et al 2017
double gabsANY(double x)
{
   return 0.00013542350902761945 - 0.052148081768838075*x 
         + 0.2834385542799402*x*exp(-x) + 0.03053282857790852*pow(x,2.0) 
         - 0.006477393187352886*pow(x,3.0) + 0.0006099729221975197*pow(x,4.0) 
         - 0.00002165822780075613*pow(x, 5.0);
}

double gargANY(double x)
{
   return -1.5282736631594822 + 0.7292398258852378*x 
            - 0.17951815090296652*pow(x,2.0) + 0.01982701480205563*pow(x,3.0) 
            - 0.0008171081897105175*pow(x,4.0) + 1.8339439276641656*tanh(0.91*x);
}

complex<double> ficmplxANY1(double x)
{
   complex<double> val(0,1);
   return gabsANY(x)*exp(val*gargANY(x));
}

double xafun(double x)
{
   return 1.0042042386309231 - 0.040348243785481734*x 
      + 0.0015928747555414683*pow(x, 2.0) - 0.000028423592601970268*pow(x,3.0)
      + 0.06435835731325179*tanh(0.5*x);
}

double maxfun(double x)
{
   return 0.10853383673713796 - 0.006244170771533145*x 
         + 0.00024234826741913128*pow(x,2.0) 
         - 4.199121776132657e-6*pow(x,3.0)+ 0.008906384119401499*tanh(0.5*x);
}

complex<double> ficmplxANY(double omega, double vpp)
{return (maxfun(vpp)/maxfun(10))*ficmplxANY1(omega*xafun(10)/xafun(vpp));}

double vrectfun(double x)
{   return 3.069981715829813 + 0.06248514679413549*x + 0.04681196334146159*pow(x,2.0) 
    - 0.002436325220160285*pow(x,3.0) + 0.00004692674475799567*pow(x,4.0);}

complex<double> fdcmplxANY(double omega, double vpp)
{
   complex<double> val(0,1);
   double delta = pow(vrectfun(vpp),(3.0/4.0));
   complex<double> zinvd = -val*omega/delta;
   return zinvd;
}

complex<double> fecmplxANY(double vpp)
{   return 1.4912697017617276 - 0.39149171343072803*exp(-vpp) - 0.35029055741496556*vpp 
   + 0.04370283762859965*pow(vpp, 2.0) - 0.0029806529060161235*pow(vpp, 3.0) 
   + 0.00010448291016092317*pow(vpp, 4.0) - 1.4687221698127053e-6*pow(vpp, 5.0);}

complex<double> ftotcmplxANY(double omega, double vpp)
{ return ficmplxANY(omega, vpp) + fdcmplxANY(omega, vpp) + fecmplxANY(vpp);}

// """""""""""""""""""""""""""""""""""""""""""""""""""""""

double mu(double mass_e, double mass_i)
{
   return sqrt(mass_i / (2.0 * M_PI * mass_e));
}

double ff(double x)
{
   double a0 = 3.18553;
   double a1 = 3.70285;
   double a2 = 3.81991;
   double b1 = 1.13352;
   double b2 = 1.24171;
   double a3 = (2.0 * b2) / M_PI;
   double num = a0 + (a1 + (a2 + a3 * x) * x) * x;
   double den = 1.0 + (b1 + b2 * x) * x;

   return (num / den);
}

double gg(double w)
{
   double c0 = 0.966463;
   double c1 = 0.141639;

   return (c0+c1*tanh(w));
}

double phi0avg(double w, double xi)
{
   return (ff(gg(w)*xi));
}

double he(double x)
{
   double h1 = 0.607405;
   double h2 = 0.325497;
   double g1 = 0.624392;
   double g2 = 0.500595;
   double g3 = (M_PI * h2) / 4.0;
   double num = 1.0 + (h1 + h2 * x) * x;
   double den = 1.0 + (g1 + (g2 + g3 * x) * x) * x;

   return (num/den);
}

double phips(double bx, double wci, double mass_e, double mass_i)
{
   double mu_val = mu(mass_e, mass_i);
   double d3 = 0.995721;
   double arg = sqrt((mu_val * mu_val * bx * bx + 1.0)/(mu_val * mu_val + 1.0));
   double num = -log(arg);
   double den = 1.0 + d3 * wci * wci;

   return (num/den);
}

double niw(double wci, double bx, double phi, double mass_e,
           double mass_i)
{
   double d0 = 0.794443;
   double d1 = 0.803531;
   double d2 = 0.182378;
   double d4 = 0.0000901468;
   double nu1 = 1.455592;
   double abx = fabs(bx);
   double phid = phi - phips(abx,wci, mass_e, mass_i);
   double pre = d0 /(d2 + sqrt(phid));
   double wcip = wci * pow(phid, 0.25);
   double num = abx * abx + d4 + d1 * d1 * pow(wcip, (2.0*nu1));
   double den = 1.0 + d4 + d1 * d1 * pow(wcip, (2.0 * nu1));

   return (pre*sqrt(num/den));
}

double ye(double bx, double xi)
{
   double h0 = 1.161585;
   double abx = fabs(bx);

   return (h0*abx*he(xi));
}

double niww(double w, double wci, double bx, double xi,
            double mass_e, double mass_i)
{
   double k0 = 3.7616;
   double k1 = 0.22202;
   double phis = k0 + k1*(xi-k0);
   double phipr = phis + (phi0avg(w,xi)-phis)*tanh(w);

   return (niw(wci,bx,phipr,mass_e,mass_i));
}

complex<double> yd(double w, double wci, double bx, double xi,
                   double mass_e, double mass_i)
{
   double s0 = 1.12415;
   double delta = sqrt(phi0avg(w,xi)/niww(w,wci,bx,xi,mass_e,mass_i));
   complex<double> val(0.0, 1.0);

   return (-s0*val*(w/delta));
}

complex<double> yi(double w, double wci, double bx, double xi,
                   double mass_e, double mass_i)
{
   complex<double> val(0.0, 1.0);
   double p0 = 1.05554;
   complex<double> p1(0.797659, 0.0);
   double p2 = 1.47405;
   double p3 = 0.809615;
   double eps = 0.0001;
   complex<double> gfactornum(w * w - bx * bx * wci * wci, eps);
   complex<double> gfactorden(w * w - wci * wci, eps);
   complex<double> gfactor = gfactornum/gfactorden;
   double niwwa = niww(w,wci,bx,xi,mass_e,mass_i);
   double phi0avga = phi0avg(w,xi);
   complex<double> gamcup(fabs(bx)/(niwwa*sqrt(phi0avga)), 0.0);
   complex<double> wcup(p3*w/sqrt(niwwa), 0.0);
   complex<double> yicupden1 = wcup * wcup/gfactor - p1;
   complex<double> yicupden2 = p2*gamcup*wcup*val;
   complex<double> yicupden = yicupden1 + yicupden2;
   complex<double> yicup = val*p0*wcup/yicupden;

   return ((niwwa * yicup) / sqrt(phi0avga));
}

complex<double> ytot(double w, double wci, double bx, double xi,
                     double mass_e, double mass_i)
{
   complex<double> ytot = ye(bx,xi) +
                          yd(w,wci,bx,xi,mass_e,mass_i) + yi(w,wci,bx,xi,mass_e,mass_i);
   return (ytot);
}

double debye(double Te, double n0)
{
   if (n0 < 0.0){n0 = -n0;}
   return sqrt((epsilon0_*Te*q_)/(n0*q_*q_));
}

SheathBase::SheathBase(const BlockVector & density,
                       const BlockVector & temp,
                       const ParFiniteElementSpace & L2FESpace,
                       const ParFiniteElementSpace & H1FESpace,
                       double omega,
                       const Vector & charges,
                       const Vector & masses,
                       bool realPart)
   : density_(density),
     temp_(temp),
     potential_(NULL),
     Hiter_(NULL),
     L2FESpace_(L2FESpace),
     H1FESpace_(H1FESpace),
     omega_(omega),
     realPart_(realPart),
     charges_(charges),
     masses_(masses)
{
}

SheathBase::SheathBase(const SheathBase &sb, bool realPart)
   : density_(sb.density_),
     temp_(sb.temp_),
     potential_(sb.potential_),
     Hiter_(sb.Hiter_),
     L2FESpace_(sb.L2FESpace_),
     H1FESpace_(sb.H1FESpace_),
     omega_(sb.omega_),
     realPart_(realPart),
     charges_(sb.charges_),
     masses_(sb.masses_)
{}

double SheathBase::EvalIonDensity(ElementTransformation &T,
                                  const IntegrationPoint &ip)
{
   density_gf_.MakeRef(const_cast<ParFiniteElementSpace*>(&L2FESpace_),
                       const_cast<Vector&>(density_.GetBlock(1)).GetMemory());
   return density_gf_.GetValue(T, ip);
}

double SheathBase::EvalElectronTemp(ElementTransformation &T,
                                    const IntegrationPoint &ip)
{
   temperature_gf_.MakeRef(const_cast<ParFiniteElementSpace*>(&H1FESpace_),
                           const_cast<Vector&>(temp_.GetBlock(0)).GetMemory());
   return temperature_gf_.GetValue(T, ip);
}

complex<double> SheathBase::EvalSheathPotential(ElementTransformation &T,
                                                const IntegrationPoint &ip)
{
   double phir = (potential_) ? potential_->real().GetValue(T, ip) : 0.0 ;
   double phii = (potential_) ? potential_->imag().GetValue(T, ip) : 0.0 ;
   // Issue error here....
   return complex<double>(phir, phii);
}

RectifiedSheathPotential::RectifiedSheathPotential(
   const BlockVector & density,
   const BlockVector & temp,
   const ParFiniteElementSpace & L2FESpace,
   const ParFiniteElementSpace & H1FESpace,
   double omega,
   const Vector & charges,
   const Vector & masses,
   bool realPart)
   : SheathBase(density, temp, L2FESpace, H1FESpace,
                omega, charges, masses, realPart)
{}

double RectifiedSheathPotential::Eval(ElementTransformation &T,
                                      const IntegrationPoint &ip)
{
   double density_val = EvalIonDensity(T, ip);
   double temp_val = 10.0; //EvalElectronTemp(T, ip);

   double wpi = omega_p(density_val, charges_[1], masses_[1]);
   double w_norm = omega_ / wpi;

   complex<double> phi = EvalSheathPotential(T, ip);
   double phi_mag = sqrt(pow(phi.real(), 2) + pow(phi.imag(), 2));
   double volt_norm = (phi_mag)/temp_val ; // V zero-to-peak
   if (isnan(volt_norm)) {volt_norm = 0.0;}

   return phi0avg(w_norm, volt_norm) * temp_val;
}

BFieldAngle::BFieldAngle(
   const ParGridFunction & B,
   const BlockVector & density,
   const BlockVector & temp,
   const ParFiniteElementSpace & L2FESpace,
   const ParFiniteElementSpace & H1FESpace,
   double omega,
   const Vector & charges,
   const Vector & masses,
   bool realPart)
   : SheathBase(density, temp, L2FESpace, H1FESpace,
                omega, charges, masses, realPart),
     B_(B)
{}

double BFieldAngle::Eval(ElementTransformation &T,
                         const IntegrationPoint &ip)
{
   Vector B(3);
   B_.GetVectorValue(T, ip, B);
   Vector nor(T.GetSpaceDim());
   CalcOrtho(T.Jacobian(), nor);
   double normag = nor.Norml2();
   double bn = abs((B * nor)/(normag));

   return bn;
}

HTangential::HTangential(const ParGridFunction & H)
   : VectorCoefficient(3),
     H_(H)
{}

void HTangential::Eval(Vector &Ht, ElementTransformation &T,
                       const IntegrationPoint &ip)
{
   H_.GetVectorValue(T, ip, Ht);
   Vector nor(T.GetSpaceDim());
   CalcOrtho(T.Jacobian(), nor);
   double normag = nor.Norml2();
   nor *= 1.0/normag;
   double Hn = nor * Ht;
   Ht.Add(-Hn,nor);
}

SheathImpedance::SheathImpedance(const ParGridFunction & B,
                                 const BlockVector & density,
                                 const BlockVector & temp,
                                 const ParFiniteElementSpace & L2FESpace,
                                 const ParFiniteElementSpace & H1FESpace,
                                 double omega,
                                 const Vector & charges,
                                 const Vector & masses,
                                 bool realPart)
   : SheathBase(density, temp, L2FESpace, H1FESpace,
                omega, charges, masses, realPart),
     B_(B)
{}

double SheathImpedance::Eval(ElementTransformation &T,
                             const IntegrationPoint &ip)
{
   // Collect density, temperature, magnetic field, and potential field values
   Vector B(3);
   B_.GetVectorValue(T, ip, B);
   double Bmag = B.Norml2();                         // Units: T

   complex<double> phi = EvalSheathPotential(T, ip); // Units: V

   double density_val = fabs(EvalIonDensity(T, ip));       // Units: # / m^3

   //if (density_val < 0.0){ density_val = -density_val;}

   double temp_val = 10.0; //EvalElectronTemp(T, ip);        // Units: eV

   //density_val = 1e18;

   double wci = omega_c(Bmag, charges_[1], masses_[1]);        // Units: s^{-1}
   double wpi = omega_p(density_val, charges_[1], masses_[1]); // Units: s^{-1}

   double w_norm = omega_ / wpi; // Unitless
   double wci_norm = wci / wpi;  // Unitless
   double phi_mag = sqrt(pow(phi.real(), 2) + pow(phi.imag(), 2));
   double debye_length = debye(temp_val, density_val); // Units: m
   Vector nor(T.GetSpaceDim());
   CalcOrtho(T.Jacobian(), nor);
   double normag = nor.Norml2();
   double bn = (B * nor)/(normag*Bmag); // Unitless
   double min_angle = sqrt(masses_[0]/masses_[1]);

   // Setting up normalized V_RF:
   // Jim's newest parametrization (Myra et al 2017):
   double volt_norm = (phi_mag)/temp_val ; // Unitless: V zero-to-peak

   // Jim's old parametrization (Kohno et al 2017):
   //double volt_norm = (2*phi_mag)/temp_val ; // Unitless: V peak-to-peak

   //if ( volt_norm == 0){volt_norm = 190.5/temp_val;} // Initial Guess
   // This is only for old parameterization
   //if ( volt_norm > 20) {cout << "Warning: V_RF > Z Parameterization Limit!" << endl;}

   // Calculating Sheath Impedance:
   // Jim's newest parametrization (Myra et al 2017):
   if (isnan(volt_norm)) {volt_norm = 0.0;}

   
   complex<double> zsheath_norm = 1.0 / ytot(w_norm, wci_norm, bn, volt_norm,
                                             masses_[0], masses_[1]);
   
   // Jim's old parametrization (Kohno et al 2017):
   //complex<double> zsheath_norm = 1.0 / ftotcmplxANY(w_norm, volt_norm);

   // Fixed sheath impedance:
   //complex<double> zsheath_norm(0.6, 0.4);

   if (isnan(zsheath_norm.real()))
   {
      zsheath_norm = complex<double>(0.0, zsheath_norm.imag());
   }
   if (isnan(zsheath_norm.imag()))
   {
      zsheath_norm = complex<double>(zsheath_norm.real(), 0.0);
   }

   // If bn is < the minimum angle of sheath formation
   if (abs(bn) < min_angle) {zsheath_norm = complex<double>(0.0, 0.0);}
   //if (abs(bn) < min_angle) {bn = 0.017;}

   // 0.5+(*Hiter_)*0.5;
   if (realPart_)
   {
      return (zsheath_norm.real()*debye_length)/(epsilon0_*wpi); // Units: Ohm m^2
   }
   else
   {
      return (zsheath_norm.imag()*debye_length)/(epsilon0_*wpi); // Units: Ohm m^2
   }
}

SheathPower::SheathPower(const ParGridFunction & B,
                         const BlockVector & density,
                         const BlockVector & temp,
                         const ParFiniteElementSpace & L2FESpace,
                         const ParFiniteElementSpace & H1FESpace,
                         double omega,
                         const Vector & charges,
                         const Vector & masses,
                         bool realPart)
   : SheathBase(density, temp, L2FESpace, H1FESpace,
                omega, charges, masses, realPart),
     B_(B)
{}

double SheathPower::Eval(ElementTransformation &T,
                             const IntegrationPoint &ip)
{
   // Collect density, temperature, magnetic field, and potential field values
   Vector B(3);
   B_.GetVectorValue(T, ip, B);
   double Bmag = B.Norml2();                         // Units: T
   double density_val = EvalIonDensity(T, ip);       // Units: # / m^3
   complex<double> phi = EvalSheathPotential(T, ip);

   if (density_val < 0.0){ density_val = -density_val;}

   double temp_val = 10.0; //EvalElectronTemp(T, ip);        // Units: eV

   double wci = omega_c(Bmag, charges_[1], masses_[1]);        // Units: s^{-1}
   double wpi = omega_p(density_val, charges_[1], masses_[1]); // Units: s^{-1}

   double w_norm = omega_ / wpi; // Unitless
   double wci_norm = wci / wpi;  // Unitless
   double phi_mag = sqrt(pow(phi.real(), 2) + pow(phi.imag(), 2));
   double debye_length = debye(temp_val, density_val); // Units: m
   Vector nor(T.GetSpaceDim());
   CalcOrtho(T.Jacobian(), nor);
   double normag = nor.Norml2();
   double bn = (B * nor)/(normag*Bmag); // Unitless
   double min_angle = sqrt(masses_[0]/masses_[1]);

   // Setting up normalized V_RF:
   // Jim's newest parametrization (Myra et al 2017):
   double volt_norm = (phi_mag)/temp_val ; // Unitless: V zero-to-peak

   // Calculating Sheath Impedance:
   // Jim's newest parametrization (Myra et al 2017):
   if (isnan(volt_norm)) {volt_norm = 0.0;}

   complex<double> zsheath_norm = 1.0 / ( ye(bn, volt_norm) + 
                                          yi(w_norm, wci_norm, bn,
                                          volt_norm, masses_[0], masses_[1]) );

   double dc_volt_norm = phi0avg(w_norm, volt_norm); // Unitless
   double sheath_width = debye_length*pow(dc_volt_norm, 0.75); // (Myra 2021 Tutorial)

   if (isnan(zsheath_norm.real()))
   {
      zsheath_norm = complex<double>(0.0, zsheath_norm.imag());
   }
   if (isnan(zsheath_norm.imag()))
   {
      zsheath_norm = complex<double>(zsheath_norm.real(), 0.0);
   }

   // If bn is < the minimum angle of sheath formation
   if (abs(bn) < min_angle) {zsheath_norm = complex<double>(0.0, 0.0);}

   double zsheath_real = (zsheath_norm.real()*debye_length)/(epsilon0_*wpi);

   double yei_real = 0.0;
   if (zsheath_real != 0.0){yei_real = 1.0 / zsheath_real;}

   return yei_real*sheath_width;
}

StixCoefBase::StixCoefBase(const ParGridFunction & B,
                           const ParGridFunction & k,
                           const ParGridFunction & nue,
                           const ParGridFunction & nui,
                           const BlockVector & density,
                           const BlockVector & temp,
                           const ParGridFunction & iontemp,
                           const ParFiniteElementSpace & L2FESpace,
                           const ParFiniteElementSpace & H1FESpace,
                           double omega,
                           const Vector & charges,
                           const Vector & masses,
                           int nuprof,
                           double res_lim,
                           bool realPart,
                           bool thermal,
                           bool nonTok)
   : B_(B),
     k_(k),
     nue_(nue),
     nui_(nui),
     density_(density),
     temp_(temp),
     iontemp_(iontemp),
     L2FESpace_(L2FESpace),
     H1FESpace_(H1FESpace),
     omega_(omega),
     realPart_(realPart),
     thermal_(thermal),
     nonTok_(nonTok),
     nuprof_(nuprof),
     res_lim_(res_lim),
     BVec_(3),
     KVec_(3),
     charges_(charges),
     masses_(masses)
{
   density_vals_.SetSize(charges_.Size());
   temp_vals_.SetSize(charges_.Size());
}

StixCoefBase::StixCoefBase(StixCoefBase & s)
   : B_(s.GetBField()),
     k_(s.GetKVec()),
     nue_(s.GetNue()),
     nui_(s.GetNui()),
     density_(s.GetDensityFields()),
     temp_(s.GetTemperatureFields()),
     iontemp_(s.GetTi()),
     L2FESpace_(s.GetDensityFESpace()),
     H1FESpace_(s.GetTemperatureFESpace()),
     omega_(s.GetOmega()),
     realPart_(s.GetRealPartFlag()),
     thermal_(s.GetthermalFlag()),
     nonTok_(s.GetNonTokFlag()),
     nuprof_(s.GetNuProf()),
     res_lim_(s.GetResonanceLimitorFactor()),
     BVec_(3),
     charges_(s.GetCharges()),
     masses_(s.GetMasses())
{
   density_vals_.SetSize(charges_.Size());
   temp_vals_.SetSize(charges_.Size());
}

double StixCoefBase::getBMagnitude(ElementTransformation &T,
                                   const IntegrationPoint &ip)
{
   B_.GetVectorValue(T.ElementNo, ip, BVec_);

   return BVec_.Norml2();
}

double StixCoefBase::getKvecMagnitude(ElementTransformation &T,
                                      const IntegrationPoint &ip)
{
   k_.GetVectorValue(T.ElementNo, ip, KVec_);

   return KVec_.Norml2();
}

void StixCoefBase::fillDensityVals(ElementTransformation &T,
                                   const IntegrationPoint &ip)
{
   for (int i=0; i<density_vals_.Size(); i++)
   {
      density_gf_.MakeRef(const_cast<ParFiniteElementSpace*>(&L2FESpace_),
                          const_cast<Vector&>(density_.GetBlock(i)).GetMemory());
      density_vals_[i] = density_gf_.GetValue(T.ElementNo, ip);
   }
}

void StixCoefBase::fillTemperatureVals(ElementTransformation &T,
                                       const IntegrationPoint &ip)
{
   for (int i=0; i<temp_vals_.Size(); i++)
   {
      temperature_gf_.MakeRef(const_cast<ParFiniteElementSpace*>(&H1FESpace_),
                              const_cast<Vector&>(temp_.GetBlock(i)).GetMemory());
      temp_vals_[i] = temperature_gf_.GetValue(T.ElementNo, ip);
   }
}

StixLCoef::StixLCoef(const ParGridFunction & B,
                     const ParGridFunction & k,
                     const ParGridFunction & nue,
                     const ParGridFunction & nui,
                     const BlockVector & density,
                     const BlockVector & temp,
                     const ParGridFunction & iontemp,
                     const ParFiniteElementSpace & L2FESpace,
                     const ParFiniteElementSpace & H1FESpace,
                     double omega,
                     const Vector & charges,
                     const Vector & masses,
                     int nuprof,
                     double res_lim,
                     bool realPart,
                     bool thermal,
                     bool nonTok)
   : StixCoefBase(B, k, nue, nui, density, temp, iontemp, L2FESpace, H1FESpace,
                  omega,
                  charges, masses, nuprof, res_lim, realPart, thermal, nonTok)
{}

double StixLCoef::Eval(ElementTransformation &T,
                       const IntegrationPoint &ip)
{
   // Collect density, temperature, and magnetic field values
   double Bmag = this->getBMagnitude(T, ip);
   double kparallel = this->getKvecMagnitude(T, ip);
   nue_vals_ = nue_.GetValue(T, ip);
   nui_vals_ = nui_.GetValue(T, ip);
   Ti_vals_ = iontemp_.GetValue(T, ip);

   this->fillDensityVals(T, ip);
   this->fillTemperatureVals(T, ip);

   // Evaluate Stix Coefficient
   complex<double> R = R_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_,
                                     charges_, masses_, temp_vals_,
                                     Ti_vals_, nuprof_);
   complex<double> L = L_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_);

   if (thermal_)
   {
      if (nonTok_)
      {
         kparallel = nontok_kpar(omega_, Bmag, density_vals_, charges_, masses_,
                                 temp_vals_, Ti_vals_, nuprof_);
      }
      // Trigger for resonance_nu: undamped warm S (thermal branch only)
      double S_trig = warm_S_trigger(omega_, kparallel, Bmag, nue_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);
      complex<double> exx(1.0,0.0);
      complex<double> exy(0.0,0.0);

      for (int i=0; i<density_vals_.Size(); i++)
      {
         complex<double> exx_s = epxx_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         complex<double> exy_s = epxy_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         exx += exx_s;
         exy += exy_s;
      }

      L = exx - exy;
   }

   // Return the selected component
   if (realPart_)
   {
      return L.real();
   }
   else
   {
      return L.imag();
   }
}

StixRCoef::StixRCoef(const ParGridFunction & B,
                     const ParGridFunction & k,
                     const ParGridFunction & nue,
                     const ParGridFunction & nui,
                     const BlockVector & density,
                     const BlockVector & temp,
                     const ParGridFunction & iontemp,
                     const ParFiniteElementSpace & L2FESpace,
                     const ParFiniteElementSpace & H1FESpace,
                     double omega,
                     const Vector & charges,
                     const Vector & masses,
                     int nuprof,
                     double res_lim,
                     bool realPart,
                     bool thermal,
                     bool nonTok)
   : StixCoefBase(B, k, nue, nui, density, temp, iontemp, L2FESpace, H1FESpace,
                  omega,
                  charges, masses, nuprof, res_lim, realPart, thermal, nonTok)
{}

double StixRCoef::Eval(ElementTransformation &T,
                       const IntegrationPoint &ip)
{
   // Collect density, temperature, and magnetic field values
   double Bmag = this->getBMagnitude(T, ip);
   double kparallel = this->getKvecMagnitude(T, ip);
   nue_vals_ = nue_.GetValue(T, ip);
   nui_vals_ = nui_.GetValue(T, ip);
   Ti_vals_ = iontemp_.GetValue(T, ip);

   this->fillDensityVals(T, ip);
   this->fillTemperatureVals(T, ip);

   // Evaluate Stix Coefficient
   complex<double> R = R_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_,
                                     charges_, masses_, temp_vals_,
                                     Ti_vals_, nuprof_);
   complex<double> L = L_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_);

   if (thermal_)
   {
      if (nonTok_)
      {
         kparallel = nontok_kpar(omega_, Bmag, density_vals_, charges_, masses_,
                                 temp_vals_, Ti_vals_, nuprof_);
      }
      // Trigger for resonance_nu: undamped warm S (thermal branch only)
      double S_trig = warm_S_trigger(omega_, kparallel, Bmag, nue_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);
      complex<double> exx(1.0,0.0);
      complex<double> exy(0.0,0.0);

      for (int i=0; i<density_vals_.Size(); i++)
      {
         complex<double> exx_s = epxx_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         complex<double> exy_s = epxy_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         exx += exx_s;
         exy += exy_s;
      }

      R = exx + exy;
   }

   // Return the selected component
   if (realPart_)
   {
      return R.real();
   }
   else
   {
      return R.imag();
   }
}

StixSCoef::StixSCoef(const ParGridFunction & B,
                     const ParGridFunction & k,
                     const ParGridFunction & nue,
                     const ParGridFunction & nui,
                     const BlockVector & density,
                     const BlockVector & temp,
                     const ParGridFunction & iontemp,
                     const ParFiniteElementSpace & L2FESpace,
                     const ParFiniteElementSpace & H1FESpace,
                     double omega,
                     const Vector & charges,
                     const Vector & masses,
                     int nuprof,
                     double res_lim,
                     bool realPart,
                     bool thermal,
                     bool nonTok)
   : StixCoefBase(B, k, nue, nui, density, temp, iontemp, L2FESpace, H1FESpace,
                  omega,
                  charges, masses, nuprof, res_lim, realPart, thermal, nonTok)
{}

double StixSCoef::Eval(ElementTransformation &T,
                       const IntegrationPoint &ip)
{
   // Collect density, temperature, and magnetic field values
   double Bmag = this->getBMagnitude(T, ip);
   double kparallel = this->getKvecMagnitude(T, ip);
   nue_vals_ = nue_.GetValue(T, ip);
   nui_vals_ = nui_.GetValue(T, ip);
   Ti_vals_ = iontemp_.GetValue(T, ip);

   this->fillDensityVals(T, ip);
   this->fillTemperatureVals(T, ip);

   // Evaluate Stix Coefficient
   complex<double> R = R_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);
   complex<double> L = L_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_);

   complex<double> S = S_cold_plasma(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_, R.real(),L.real());
   complex<double> exx(1.0,0.0);
   if (thermal_)
   {
      if (nonTok_)
      {
         kparallel = nontok_kpar(omega_, Bmag, density_vals_, charges_, masses_,
                                 temp_vals_, Ti_vals_, nuprof_);
      }
      // Trigger for resonance_nu: undamped warm S (thermal branch only)
      double S_trig = warm_S_trigger(omega_, kparallel, Bmag, nue_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);
      for (int i=0; i<density_vals_.Size(); i++)
      {
         complex<double> exx_s = epxx_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         exx += exx_s;
      }
   }

   // Return the selected component
   if (realPart_)
   {
      if (thermal_){return exx.real();}
      else {return S.real();} 
   }
   else
   {
      if (thermal_){return exx.imag();}
      else {return S.imag();} 
   }
}

StixDCoef::StixDCoef(const ParGridFunction & B,
                     const ParGridFunction & k,
                     const ParGridFunction & nue,
                     const ParGridFunction & nui,
                     const BlockVector & density,
                     const BlockVector & temp,
                     const ParGridFunction & iontemp,
                     const ParFiniteElementSpace & L2FESpace,
                     const ParFiniteElementSpace & H1FESpace,
                     double omega,
                     const Vector & charges,
                     const Vector & masses,
                     int nuprof,
                     double res_lim,
                     bool realPart,
                     bool thermal,
                     bool nonTok)
   : StixCoefBase(B, k, nue, nui, density, temp, iontemp, L2FESpace, H1FESpace,
                  omega,
                  charges, masses, nuprof, res_lim, realPart, thermal, nonTok)
{}

double StixDCoef::Eval(ElementTransformation &T,
                       const IntegrationPoint &ip)
{
   // Collect density, temperature, and magnetic field values
   double Bmag = this->getBMagnitude(T, ip);
   double kparallel = this->getKvecMagnitude(T, ip);
   nue_vals_ = nue_.GetValue(T, ip);
   nui_vals_ = nui_.GetValue(T, ip);
   Ti_vals_ = iontemp_.GetValue(T, ip);

   this->fillDensityVals(T, ip);
   this->fillTemperatureVals(T, ip);

   // Evaluate Stix Coefficient
   complex<double> R = R_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);
   complex<double> L = L_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_);

   complex<double> D = D_cold_plasma(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_, R.real(),L.real());

   complex<double> exy(0.0,0.0);

   if (thermal_)
   {    
      if (nonTok_)
      {
         kparallel = nontok_kpar(omega_, Bmag, density_vals_, charges_, masses_,
                                 temp_vals_, Ti_vals_, nuprof_);
      }  
      // Trigger for resonance_nu: undamped warm S (thermal branch only)
      double S_trig = warm_S_trigger(omega_, kparallel, Bmag, nue_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);
      for (int i=0; i<density_vals_.Size(); i++)
      {
         complex<double> exy_s = epxy_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         exy += exy_s;
      }
   }

   // Return the selected component
   if (realPart_)
   {
      if (thermal_){return exy.real();}
      else {return D.real();} 
   }
   else
   {
      if (thermal_){return exy.imag();}
      else {return D.imag();} 
   }
}

StixPCoef::StixPCoef(const ParGridFunction & B,
                     const ParGridFunction & k,
                     const ParGridFunction & nue,
                     const ParGridFunction & nui,
                     const BlockVector & density,
                     const BlockVector & temp,
                     const ParGridFunction & iontemp,
                     const ParFiniteElementSpace & L2FESpace,
                     const ParFiniteElementSpace & H1FESpace,
                     double omega,
                     const Vector & charges,
                     const Vector & masses,
                     int nuprof,
                     double res_lim,
                     bool realPart,
                     bool thermal,
                     bool nonTok)
   : StixCoefBase(B, k, nue, nui, density, temp, iontemp, L2FESpace, H1FESpace,
                  omega,
                  charges, masses, nuprof, res_lim, realPart, thermal, nonTok)
{}

double StixPCoef::Eval(ElementTransformation &T,
                       const IntegrationPoint &ip)
{
   // Collect density and temperature field values
   double kparallel = this->getKvecMagnitude(T, ip);
   double Bmag_ = this->getBMagnitude(T, ip);
   nue_vals_ = nue_.GetValue(T, ip);
   nui_vals_ = nui_.GetValue(T, ip);
   Ti_vals_ = iontemp_.GetValue(T, ip);

   this->fillDensityVals(T, ip);
   this->fillTemperatureVals(T, ip);

   // Evaluate Stix Coefficient
   complex<double> P = P_cold_plasma(omega_, kparallel, nue_vals_, nui_vals_, density_vals_,
                                     charges_, masses_, temp_vals_, Ti_vals_, nuprof_);

   complex<double> ezz(1.0,0.0);

   if (thermal_)
   {
      if (nonTok_)
      {
         kparallel = nontok_kpar(omega_, Bmag_, density_vals_, charges_, masses_,
                                 temp_vals_, Ti_vals_, nuprof_);
      }
      for (int i=0; i<density_vals_.Size(); i++)
      {
         complex<double> ezz_s = epzz_warm_plasma_by_species(omega_, Bmag_, kparallel, nue_vals_, density_vals_,
                                        charges_, masses_, temp_vals_, Ti_vals_, nuprof_, i);
         ezz += ezz_s;
      }
   }

   // Return the selected component
   if (realPart_)
   {
      if (thermal_){return ezz.real();}
      else {return P.real();} 
   }
   else
   {
      if (thermal_){return ezz.imag();}
      else {return P.imag();} 
   }
}

StixTensorBase::StixTensorBase(const ParGridFunction & B,
                               const ParGridFunction & k,
                               const ParGridFunction & nue,
                               const ParGridFunction & nui,
                               const BlockVector & density,
                               const BlockVector & temp,
                               const ParGridFunction & iontemp,
                               const ParFiniteElementSpace & L2FESpace,
                               const ParFiniteElementSpace & H1FESpace,
                               double omega,
                               const Vector & charges,
                               const Vector & masses,
                               int nuprof,
                               double res_lim,
                               bool realPart,
                               bool thermal,
                               bool nonTok)
   : StixCoefBase(B, k, nue, nui, density, temp, iontemp, L2FESpace, H1FESpace,
                  omega, charges, masses, nuprof, res_lim, realPart, thermal, nonTok)
{}

void StixTensorBase::addParallelComp(double P, DenseMatrix & eps)
{
   // For b = B/|B|, add P * b b^T to epsilon
   for (int i=0; i<3; i++)
   {
      eps(i,i) += P * BVec_(i) * BVec_(i);
      for (int j = i+1; j<3; j++)
      {
         double eij = P * BVec_(i) * BVec_(j);
         eps(i,j) += eij;
         eps(j,i) += eij;
      }
   }
}

void StixTensorBase::addPerpDiagComp(double S, DenseMatrix & eps)
{
   // For b = B/|B|, add S * (I - b b^T) to epsilon
   for (int i=0; i<3; i++)
   {
      eps(i,i) += S * (1.0 - BVec_(i) * BVec_(i));
      for (int j = i+1; j<3; j++)
      {
         double eij = S * BVec_(i) * BVec_(j);
         eps(i,j) -= eij;
         eps(j,i) -= eij;
      }
   }
}

void StixTensorBase::addPerpSkewComp(double D, DenseMatrix & eps)
{
   // For b = B/|B|, add D * b\times to epsilon
   eps(1,2) -= D * BVec_(0);
   eps(2,1) += D * BVec_(0);

   eps(2,0) -= D * BVec_(1);
   eps(0,2) += D * BVec_(1);

   eps(0,1) -= D * BVec_(2);
   eps(1,0) += D * BVec_(2);
   
}

DielectricTensor::DielectricTensor(const ParGridFunction & B,
                                   const ParGridFunction & k,
                                   const ParGridFunction & nue,
                                   const ParGridFunction & nui,
                                   const BlockVector & density,
                                   const BlockVector & temp,
                                   const ParGridFunction & iontemp,
                                   const ParFiniteElementSpace & L2FESpace,
                                   const ParFiniteElementSpace & H1FESpace,
                                   double omega,
                                   const Vector & charges,
                                   const Vector & masses,
                                   int nuprof,
                                   double res_lim,
                                   bool realPart,
                                   bool thermal,
                                   bool nonTok)
   : MatrixCoefficient(3),
     StixTensorBase(B, k, nue, nui, density, temp, iontemp, L2FESpace, H1FESpace,
                    omega,
                    charges, masses, nuprof, res_lim, realPart, thermal, nonTok)
{}

void DielectricTensor::Eval(DenseMatrix &epsilon, ElementTransformation &T,
                            const IntegrationPoint &ip)
{
   // Initialize dielectric tensor to appropriate size
   epsilon.SetSize(3); epsilon = 0.0;

   // Collect density, temperature, and magnetic field values
   double Bmag = this->getBMagnitude(T, ip);
   BVec_ /= Bmag;
   double kparallel = this->getKvecMagnitude(T, ip);
   nue_vals_ = nue_.GetValue(T, ip);
   nui_vals_ = nui_.GetValue(T, ip);
   Ti_vals_ = iontemp_.GetValue(T, ip);

   this->fillDensityVals(T, ip);
   this->fillTemperatureVals(T, ip);

   // Evaluate the Stix Coefficients
   complex<double> R = R_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);
   complex<double> L = L_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_);
   complex<double> S = S_cold_plasma(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_, R.real(),L.real());
   complex<double> P = P_cold_plasma(omega_, kparallel, nue_vals_, nui_vals_, density_vals_,
                                     charges_, masses_, temp_vals_, Ti_vals_, nuprof_);
   complex<double> D = D_cold_plasma(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_, R.real(),L.real());
   
   if (thermal_)
   {  
      if (nonTok_)
      {
         kparallel = nontok_kpar(omega_, Bmag, density_vals_, charges_, masses_,
                                 temp_vals_, Ti_vals_, nuprof_);
      }
      // Trigger for resonance_nu: undamped warm S (thermal branch only)
      double S_trig = warm_S_trigger(omega_, kparallel, Bmag, nue_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);
      complex<double> exx(1.0,0.0);
      complex<double> eyy(1.0,0.0);
      complex<double> ezz(1.0,0.0);

      complex<double> exy(0.0,0.0);
      complex<double> eyz(0.0,0.0);

      for (int i=0; i<density_vals_.Size(); i++)
      {
         complex<double> exx_s = epxx_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         complex<double> eyy_s = epyy_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         complex<double> exy_s = epxy_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         complex<double> eyz_s = epyz_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         complex<double> ezz_s = epzz_warm_plasma_by_species(omega_, Bmag, kparallel, nue_vals_, density_vals_,
                                        charges_, masses_, temp_vals_, Ti_vals_, nuprof_, i);

         exx += exx_s;
         eyy += eyy_s;
         ezz += ezz_s;

         exy += exy_s;
         eyz += eyz_s;
      }

      // Stix frame -> lab frame (shared with SusceptibilityTensor and the
      // E_+/E_- diagnostics)
      complex<double> val(0.0,1.0);
      double bh[3] = { BVec_(0), BVec_(1), BVec_(2) };
      double aref[3];
      stix_reference(T, ip, aref);
      complex<double> epl[3][3];
      stix_to_lab(bh, aref, exx, eyy, ezz, exy, eyz, epl);

      complex<double> ep00 = epl[0][0], ep01 = epl[0][1], ep02 = epl[0][2];
      complex<double> ep10 = epl[1][0], ep11 = epl[1][1], ep12 = epl[1][2];
      complex<double> ep20 = epl[2][0], ep21 = epl[2][1], ep22 = epl[2][2];

      epsilon(0,0) = realPart_ ? ep00.real() :  ep00.imag();
      epsilon(0,1) = realPart_ ? ep01.real() :  ep01.imag();
      epsilon(0,2) = realPart_ ? ep02.real() :  ep02.imag();

      epsilon(1,0) = realPart_ ? ep10.real() :  ep10.imag();
      epsilon(1,1) = realPart_ ? ep11.real() :  ep11.imag();
      epsilon(1,2) = realPart_ ? ep12.real() :  ep12.imag();

      epsilon(2,0) = realPart_ ? ep20.real() :  ep20.imag();
      epsilon(2,1) = realPart_ ? ep21.real() :  ep21.imag();
      epsilon(2,2) = realPart_ ? ep22.real() :  ep22.imag();
   }
   else
   {
      this->addParallelComp(realPart_ ?  P.real() : P.imag(), epsilon);
      this->addPerpDiagComp(realPart_ ?  S.real() : S.imag(), epsilon);
      this->addPerpSkewComp(realPart_ ? -D.imag() : D.real(), epsilon);      
   }
   
   /*   
   if ( (abs(S.real()) - 1.0) < 1.0)
   {
      epsilon(0,0) = 1.0;
      epsilon(1,1) = 1.0;
      epsilon(2,2) = 1.0;

      if (!realPart_)
      {
         epsilon(0,0) = 0.0;
         epsilon(1,1) = 0.0;
         epsilon(2,2) = 0.0;
      } 

   }
   else
   {
      // salt water dielectric
      complex<double> val(0.0,1.0);
      complex<double> er = 80.0 - val*600.0;

      epsilon(0,0) = er.real();
      epsilon(1,1) = er.real();
      epsilon(2,2) = er.real();

      if (!realPart_)
      {
         epsilon(0,0) = er.imag();
         epsilon(1,1) = er.imag();
         epsilon(2,2) = er.imag();
      }      
   }
   */
   
   epsilon *= epsilon0_;

   /*
   Vector lambda(3);
   epsilon.Eigenvalues(lambda);
   if (realPart_)
      cout << "Dielectric tensor eigenvalues: "
           << lambda[0] << " " << lambda[1] << " " << lambda[2]
      << " for B " << B[0] << " " << B[1] << " " << B[2]
      << " and rho " << density_vals_[0]
      << " " << density_vals_[1] << " " << density_vals_[2]
      << endl;
   else
      cout << "Conductivity tensor eigenvalues: "
           << lambda[0] << " " << lambda[1] << " " << lambda[2] << endl;
   */
}

InverseDielectricTensor::InverseDielectricTensor(
   const ParGridFunction & B,
   const ParGridFunction & k,
   const ParGridFunction & nue,
   const ParGridFunction & nui,
   const BlockVector & density,
   const BlockVector & temp,
   const ParGridFunction & iontemp,
   const ParFiniteElementSpace & L2FESpace,
   const ParFiniteElementSpace & H1FESpace,
   double omega,
   const Vector & charges,
   const Vector & masses,
   int nuprof,
   double res_lim,
   bool realPart,
   bool thermal,
   bool nonTok)
   : MatrixCoefficient(3),
     StixTensorBase(B, k, nue, nui, density, temp, iontemp, L2FESpace, H1FESpace,
                    omega,
                    charges, masses, nuprof, res_lim, realPart, thermal, nonTok)
{}

void InverseDielectricTensor::Eval(DenseMatrix &epsilonInv,
                                   ElementTransformation &T,
                                   const IntegrationPoint &ip)
{
   // Initialize dielectric tensor to appropriate size
   epsilonInv.SetSize(3); epsilonInv = 0.0;

   // Collect density, temperature, and magnetic field values
   double Bmag = this->getBMagnitude(T, ip);
   BVec_ /= Bmag;
   double kparallel = this->getKvecMagnitude(T,ip);
   nue_vals_ = nue_.GetValue(T, ip);
   nui_vals_ = nui_.GetValue(T, ip);
   Ti_vals_ = iontemp_.GetValue(T, ip);

   this->fillDensityVals(T, ip);
   this->fillTemperatureVals(T, ip);

   // Evaluate the Stix Coefficients
   complex<double> R = R_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);
   complex<double> L = L_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_);
   complex<double> S = S_cold_plasma(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_, R.real(),L.real());
   complex<double> P = P_cold_plasma(omega_, kparallel, nue_vals_, nui_vals_, density_vals_,
                                     charges_, masses_, temp_vals_, Ti_vals_, nuprof_);
   complex<double> D = D_cold_plasma(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_, R.real(),L.real());

   if (thermal_)
   {
      if (nonTok_)
      {
         kparallel = nontok_kpar(omega_, Bmag, density_vals_, charges_, masses_,
                                 temp_vals_, Ti_vals_, nuprof_);
      }
      // Trigger for resonance_nu: undamped warm S (thermal branch only)
      double S_trig = warm_S_trigger(omega_, kparallel, Bmag, nue_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);
      complex<double> exx(1.0,0.0);
      complex<double> eyy(1.0,0.0);
      complex<double> ezz(1.0,0.0);

      complex<double> exy(0.0,0.0);
      complex<double> eyz(0.0,0.0);

      for (int i=0; i<density_vals_.Size(); i++)
      {
         complex<double> exx_s = epxx_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         complex<double> eyy_s = epyy_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         complex<double> exy_s = epxy_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         complex<double> eyz_s = epyz_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         complex<double> ezz_s = epzz_warm_plasma_by_species(omega_, Bmag, kparallel, nue_vals_, density_vals_,
                                        charges_, masses_, temp_vals_, Ti_vals_, nuprof_, i);

         exx += exx_s;
         eyy += eyy_s;
         ezz += ezz_s;

         exy += exy_s;
         eyz += eyz_s;
      }

      // Stix frame -> lab frame (shared with SusceptibilityTensor and the
      // E_+/E_- diagnostics)
      complex<double> val(0.0,1.0);
      double bh[3] = { BVec_(0), BVec_(1), BVec_(2) };
      double aref[3];
      stix_reference(T, ip, aref);
      complex<double> epl[3][3];
      stix_to_lab(bh, aref, exx, eyy, ezz, exy, eyz, epl);

      complex<double> ep00 = epl[0][0], ep01 = epl[0][1], ep02 = epl[0][2];
      complex<double> ep10 = epl[1][0], ep11 = epl[1][1], ep12 = epl[1][2];
      complex<double> ep20 = epl[2][0], ep21 = epl[2][1], ep22 = epl[2][2];

      // need to compute the inverse of epsilon:
      // finding the determinant:
      complex<double> det_epsilon = ep00*(ep11*ep22 - ep12*ep21) - ep01*(ep10*ep22-ep12*ep20) + ep02*(ep10*ep21-ep11*ep20);
      complex<double> inv_det_epsilon = (det_epsilon.real() - val*det_epsilon.imag())/(pow(det_epsilon.real(),2.0)
                                                                                     +pow(det_epsilon.imag(),2.0));
      if (fabs(det_epsilon) == 0.0){cout << "DETERMINANT IS ZERO!!";}
      // need to find Adjugate matrix of epsilon and multiply by inv det:

      complex<double> A00 = (ep11*ep22 - ep12*ep21)*inv_det_epsilon;
      complex<double> A01 = -(ep01*ep22 - ep02*ep21)*inv_det_epsilon;
      complex<double> A02 = (ep01*ep12 - ep02*ep11)*inv_det_epsilon;

      complex<double> A10 = -(ep10*ep22 - ep12*ep20)*inv_det_epsilon;
      complex<double> A11 = (ep00*ep22 - ep02*ep20)*inv_det_epsilon;
      complex<double> A12 = -(ep00*ep12 - ep02*ep10)*inv_det_epsilon;

      complex<double> A20 = (ep10*ep21 - ep11*ep20)*inv_det_epsilon;
      complex<double> A21 = -(ep00*ep21-ep01*ep20)*inv_det_epsilon;
      complex<double> A22 = (ep00*ep11 - ep01*ep10)*inv_det_epsilon;

      epsilonInv(0,0) = realPart_ ? A00.real() :  A00.imag();
      epsilonInv(0,1) = realPart_ ? A01.real() :  A01.imag();
      epsilonInv(0,2) = realPart_ ? A02.real() :  A02.imag();

      epsilonInv(1,0) = realPart_ ? A10.real() :  A10.imag();
      epsilonInv(1,1) = realPart_ ? A11.real() :  A11.imag();
      epsilonInv(1,2) = realPart_ ? A12.real() :  A12.imag();

      epsilonInv(2,0) = realPart_ ? A20.real() :  A20.imag();
      epsilonInv(2,1) = realPart_ ? A21.real() :  A21.imag();
      epsilonInv(2,2) = realPart_ ? A22.real() :  A22.imag();
   }
   else
   {
      complex<double> Q = S * S - D * D;
      complex<double> QInv = 1.0 / Q;
      complex<double> SInv = S * QInv;
      complex<double> PInv = 1.0 / P;
      complex<double> DInv = D * QInv;

      this->addParallelComp(realPart_ ? PInv.real() :  PInv.imag(), epsilonInv);
      this->addPerpDiagComp(realPart_ ? SInv.real() :  SInv.imag(), epsilonInv);
      this->addPerpSkewComp(realPart_ ? DInv.imag() : -DInv.real(), epsilonInv);
   }

   epsilonInv *= 1.0 / epsilon0_;
}

// ------------------------------------------------------------------------
// Susceptibility (conductivity-like) tensors used for the absorbed power.
//
// Both classes return
//    real part:  omega * epsilon0 * Im(chi)
//    imag part: -omega * epsilon0 * Re(chi)
// i.e. sigma = -i omega epsilon0 chi, so that the time-averaged absorbed
// power density is p = 1/2 Re(E^* . sigma . E). chi = epsilon/epsilon0 - I
// (total) or chi_s (one species). By construction
//    SusceptibilityTensor == sum_s SusceptibilityTensorbySpecies(s)
// for both the cold and the thermal branches.
// ------------------------------------------------------------------------

// sigma/(omega epsilon0) from chi: real part Im(chi), imag part -Re(chi)
static void suscept_from_chi(const complex<double> chi[3][3], bool realPart,
                             DenseMatrix & suscept)
{
   for (int i=0; i<3; i++)
   {
      for (int j=0; j<3; j++)
      {
         suscept(i,j) = realPart ? chi[i][j].imag() : -chi[i][j].real();
      }
   }
}

SusceptibilityTensor::SusceptibilityTensor(const ParGridFunction & B,
                                           const ParGridFunction & k,
                                           const ParGridFunction & nue,
                                           const ParGridFunction & nui,
                                           const BlockVector & density,
                                           const BlockVector & temp,
                                           const ParGridFunction & iontemp,
                                           const ParFiniteElementSpace & L2FESpace,
                                           const ParFiniteElementSpace & H1FESpace,
                                           double omega,
                                           const Vector & charges,
                                           const Vector & masses,
                                           int nuprof,
                                           double res_lim,
                                           bool realPart,
                                           bool thermal,
                                           bool nonTok)
   : MatrixCoefficient(3),
     StixTensorBase(B, k, nue, nui, density, temp, iontemp, L2FESpace, H1FESpace,
                    omega,
                    charges, masses, nuprof, res_lim, realPart, thermal, nonTok)
{}

void SusceptibilityTensor::Eval(DenseMatrix &suscept, ElementTransformation &T,
                                const IntegrationPoint &ip)
{
   suscept.SetSize(3); suscept = 0.0;

   // Collect density, temperature, and magnetic field values
   double Bmag = this->getBMagnitude(T, ip);
   BVec_ /= Bmag;

   double kparallel = this->getKvecMagnitude(T, ip);
   nue_vals_ = nue_.GetValue(T, ip);
   nui_vals_ = nui_.GetValue(T, ip);
   Ti_vals_ = iontemp_.GetValue(T, ip);

   this->fillDensityVals(T, ip);
   this->fillTemperatureVals(T, ip);

   if (thermal_)
   {
      if (nonTok_)
      {
         kparallel = nontok_kpar(omega_, Bmag, density_vals_, charges_, masses_,
                                 temp_vals_, Ti_vals_, nuprof_);
      }
      // Trigger for resonance_nu: undamped warm S (thermal branch only)
      double S_trig = warm_S_trigger(omega_, kparallel, Bmag, nue_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);

      // Sum of all species, no vacuum term
      complex<double> exx(0.0,0.0), eyy(0.0,0.0), ezz(0.0,0.0);
      complex<double> exy(0.0,0.0), eyz(0.0,0.0);

      for (int i=0; i<density_vals_.Size(); i++)
      {
         exx += epxx_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                            density_vals_, charges_, masses_,
                                            temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         eyy += epyy_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                            density_vals_, charges_, masses_,
                                            temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         exy += epxy_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                            density_vals_, charges_, masses_,
                                            temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         eyz += epyz_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                            density_vals_, charges_, masses_,
                                            temp_vals_, Ti_vals_, nuprof_, S_trig, S_trig, i);
         ezz += epzz_warm_plasma_by_species(omega_, Bmag, kparallel, nue_vals_, density_vals_,
                                            charges_, masses_, temp_vals_, Ti_vals_, nuprof_, i);
      }

      complex<double> chi[3][3];
      double bh[3] = { BVec_(0), BVec_(1), BVec_(2) };
      double aref[3];
      stix_reference(T, ip, aref);
      stix_to_lab(bh, aref, exx, eyy, ezz, exy, eyz, chi);
      suscept_from_chi(chi, realPart_, suscept);
   }
   else
   {
      complex<double> R = R_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_);
      complex<double> L = L_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, res_lim_);
      complex<double> S = S_cold_plasma(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, res_lim_,
                                        R.real(), L.real());
      complex<double> P = P_cold_plasma(omega_, kparallel, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_);
      complex<double> D = D_cold_plasma(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                        density_vals_, charges_, masses_,
                                        temp_vals_, Ti_vals_, nuprof_, res_lim_,
                                        R.real(), L.real());

      // chi = epsilon - I: subtract the vacuum term from S and P
      this->addParallelComp(realPart_ ?  P.imag() : 1.0 - P.real(), suscept);
      this->addPerpDiagComp(realPart_ ?  S.imag() : 1.0 - S.real(), suscept);
      this->addPerpSkewComp(realPart_ ?  D.real() : D.imag(), suscept);
   }

   suscept *= omega_*epsilon0_;
}

SusceptibilityTensorbySpecies::SusceptibilityTensorbySpecies(
   const ParGridFunction & B,
   const ParGridFunction & k,
   const ParGridFunction & nue,
   const ParGridFunction & nui,
   const BlockVector & density,
   const BlockVector & temp,
   const ParGridFunction & iontemp,
   const ParFiniteElementSpace & L2FESpace,
   const ParFiniteElementSpace & H1FESpace,
   double omega,
   const Vector & charges,
   const Vector & masses,
   int nuprof,
   double res_lim,
   bool realPart,
   bool thermal,
   bool nonTok,
   int species)
   : MatrixCoefficient(3),
     StixTensorBase(B, k, nue, nui, density, temp, iontemp, L2FESpace, H1FESpace,
                    omega,
                    charges, masses, nuprof, res_lim, realPart, thermal, nonTok),
     species_(species)
{
   MFEM_VERIFY(species_ >= 0 && species_ < charges_.Size(),
               "SusceptibilityTensorbySpecies: invalid species index "
               << species_ << " (number of species = "
               << charges_.Size() << ")");
}

void SusceptibilityTensorbySpecies::Eval(DenseMatrix &suscept,
                                         ElementTransformation &T,
                                         const IntegrationPoint &ip)
{
   suscept.SetSize(3); suscept = 0.0;

   // Collect density, temperature, and magnetic field values
   double Bmag = this->getBMagnitude(T, ip);
   BVec_ /= Bmag;

   double kparallel = this->getKvecMagnitude(T, ip);
   nue_vals_ = nue_.GetValue(T, ip);
   nui_vals_ = nui_.GetValue(T, ip);
   Ti_vals_ = iontemp_.GetValue(T, ip);

   this->fillDensityVals(T, ip);
   this->fillTemperatureVals(T, ip);

   const int i = species_;

   if (thermal_)
   {
      if (nonTok_)
      {
         kparallel = nontok_kpar(omega_, Bmag, density_vals_, charges_, masses_,
                                 temp_vals_, Ti_vals_, nuprof_);
      }
      // Trigger for resonance_nu: undamped warm S (thermal branch only)
      double S_trig = warm_S_trigger(omega_, kparallel, Bmag, nue_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);

      complex<double> exx = epxx_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                                        density_vals_, charges_, masses_, temp_vals_,
                                                        Ti_vals_, nuprof_, S_trig, S_trig, i);
      complex<double> eyy = epyy_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                                        density_vals_, charges_, masses_, temp_vals_,
                                                        Ti_vals_, nuprof_, S_trig, S_trig, i);
      complex<double> exy = epxy_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                                        density_vals_, charges_, masses_, temp_vals_,
                                                        Ti_vals_, nuprof_, S_trig, S_trig, i);
      complex<double> eyz = epyz_warm_plasma_by_species(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                                        density_vals_, charges_, masses_, temp_vals_,
                                                        Ti_vals_, nuprof_, S_trig, S_trig, i);
      complex<double> ezz = epzz_warm_plasma_by_species(omega_, Bmag, kparallel, nue_vals_,
                                                        density_vals_, charges_, masses_, temp_vals_,
                                                        Ti_vals_, nuprof_, i);

      complex<double> chi[3][3];
      double bh[3] = { BVec_(0), BVec_(1), BVec_(2) };
      double aref[3];
      stix_reference(T, ip, aref);
      stix_to_lab(bh, aref, exx, eyy, ezz, exy, eyz, chi);
      suscept_from_chi(chi, realPart_, suscept);
   }
   else
   {
      // Cold plasma: this species' share of S, D and P (no vacuum term).
      // Previously this branch was disabled, which made every species
      // report zero absorbed power in cold-plasma runs.
      complex<double> S, D, P;
      SDP_cold_plasma_by_species(omega_, Bmag, nue_vals_, nui_vals_,
                                 density_vals_, charges_, masses_,
                                 temp_vals_, nuprof_, res_lim_, i,
                                 S, D, P);

      this->addParallelComp(realPart_ ?  P.imag() : -P.real(), suscept);
      this->addPerpDiagComp(realPart_ ?  S.imag() : -S.real(), suscept);
      this->addPerpSkewComp(realPart_ ?  D.real() :  D.imag(), suscept);
   }

   suscept *= omega_*epsilon0_;
}

SPDDielectricTensor::SPDDielectricTensor(
   const ParGridFunction & B,
   const ParGridFunction & k,
   const ParGridFunction & nue,
   const ParGridFunction & nui,
   const BlockVector & density,
   const BlockVector & temp,
   const ParGridFunction & iontemp,
   const ParFiniteElementSpace & L2FESpace,
   const ParFiniteElementSpace & H1FESpace,
   double omega,
   const Vector & charges,
   const Vector & masses,
   int nuprof,
   double res_lim)
   : MatrixCoefficient(3),
     StixCoefBase(B, k, nue, nui, density, temp, iontemp, L2FESpace, H1FESpace,
                  omega,
                  charges, masses, nuprof, res_lim, true, false, false)
{}

void SPDDielectricTensor::Eval(DenseMatrix &epsilon, ElementTransformation &T,
                               const IntegrationPoint &ip)
{
   // Initialize dielectric tensor to appropriate size
   epsilon.SetSize(3);

   // Collect density, temperature, and magnetic field values
   double Bmag = this->getBMagnitude(T, ip);
   BVec_ /= Bmag;
   double kparallel = this->getKvecMagnitude(T,ip);
   nue_vals_ = nue_.GetValue(T, ip);
   nui_vals_ = nui_.GetValue(T, ip);
   Ti_vals_ = iontemp_.GetValue(T, ip);

   this->fillDensityVals(T, ip);
   this->fillTemperatureVals(T, ip);
   /*
   Vector B(3);
   B_.GetVectorValue(T.ElementNo, ip, B);
   double Bmag = B.Norml2();
   double th = atan2(B(2), B(0));
   double ph = atan2(B(0) * cos(th) + B(2) * sin(th), -B(1));

   for (int i=0; i<density_vals_.Size(); i++)
   {
      density_gf_.MakeRef(const_cast<ParFiniteElementSpace*>(&L2FESpace_),
                          const_cast<Vector&>(density_.GetBlock(i)));
      density_vals_[i] = density_gf_.GetValue(T.ElementNo, ip);
   }

   for (int i=0; i<temp_vals_.Size(); i++)
   {
      temperature_gf_.MakeRef(const_cast<ParFiniteElementSpace*>(&H1FESpace_),
                              const_cast<Vector&>(temp_.GetBlock(i)));
      temp_vals_[i] = temperature_gf_.GetValue(T.ElementNo, ip);
   }
   */
   complex<double> R = R_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_);
   complex<double> L = L_cold_plasma(omega_, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_);
   complex<double> S = S_cold_plasma(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_, R.real(),L.real());
   complex<double> P = P_cold_plasma(omega_, kparallel, nue_vals_, nui_vals_, density_vals_,
                                     charges_, masses_, temp_vals_, Ti_vals_, nuprof_);
   complex<double> D = D_cold_plasma(omega_, kparallel, Bmag, nue_vals_, nui_vals_,
                                     density_vals_, charges_, masses_,
                                     temp_vals_, Ti_vals_, nuprof_, res_lim_, R.real(),L.real());

   epsilon(0,0) = abs(S + (P - S) * BVec_(0) * BVec_(0));
   epsilon(1,1) = abs(S + (P - S) * BVec_(1) * BVec_(1));
   epsilon(2,2) = abs(S + (P - S) * BVec_(2) * BVec_(2));
   epsilon(0,1) = abs((P - S) * BVec_(0) * BVec_(1) - D * BVec_(2));
   epsilon(1,0) = abs((P - S) * BVec_(1) * BVec_(0) + D * BVec_(2));
   epsilon(0,2) = abs((P - S) * BVec_(0) * BVec_(2) + D * BVec_(1));
   epsilon(2,0) = abs((P - S) * BVec_(2) * BVec_(0) - D * BVec_(1));
   epsilon(1,2) = abs((P - S) * BVec_(1) * BVec_(2) - D * BVec_(0));
   epsilon(2,1) = abs((P - S) * BVec_(2) * BVec_(1) + D * BVec_(0));
   /*
   epsilon(0,0) = abs((P - S) * pow(sin(ph), 2) * pow(cos(th), 2) + S);
   epsilon(1,1) = abs((P - S) * pow(cos(ph), 2) + S);
   epsilon(2,2) = abs((P - S) * pow(sin(ph), 2) * pow(sin(th), 2) + S);
   epsilon(0,1) = abs((P - S) * cos(ph) * cos(th) * sin(ph) -
                      D * sin(th) * sin(ph));
   epsilon(0,2) = abs((P - S) * pow(sin(ph), 2) * sin(th) * cos(th) -
                      D * cos(ph));
   epsilon(1,2) = abs((P - S) * sin(th) * cos(ph) * sin(ph) +
                      D * cos(th) * sin(ph));
   epsilon(1,0) = abs((P - S) * cos(ph) * cos(th) * sin(ph) +
                      D * sin(th) * sin(ph));
   epsilon(2,1) = abs((P - S) * sin(th) * cos(ph) * sin(ph) -
                      D * cos(th) * sin(ph));
   epsilon(2,0) = abs((P - S) * pow(sin(ph), 2) * sin(th) * cos(th) +
                      D * cos(ph));
   */
   /*
    double aP = fabs(P);
    double aSD = 0.5 * (fabs(S + D) + fabs(S - D));

   epsilon(0,0) =  (aP - aSD) * pow(sin(ph), 2) * pow(cos(th), 2) + aSD;
   epsilon(1,1) =  (aP - aSD) * pow(cos(ph), 2) + aSD;
   epsilon(2,2) =  (aP - aSD) * pow(sin(ph), 2) * pow(sin(th), 2) + aSD;
   epsilon(0,1) = -(aP - aSD) * cos(ph) * cos(th) * sin(ph);
   epsilon(0,2) =  (aP - aSD) * pow(sin(ph), 2) * sin(th) * cos(th);
   epsilon(1,2) = -(aP - aSD) * sin(th) * cos(ph) * sin(ph);
   epsilon(1,0) = epsilon(0,1);
   epsilon(2,1) = epsilon(1,2);
   epsilon(0,2) = epsilon(2,0);
    */

   epsilon *= epsilon0_;
}

CylRotMat::CylRotMat(bool cart2cyl): MatrixCoefficient(3), xyz_(3), cart2cyl_(cart2cyl)
{
   xyz_ = 0.0;
}

void CylRotMat::Eval(DenseMatrix &rotMat, ElementTransformation &T,
                               const IntegrationPoint &ip)
   {
      rotMat.SetSize(3);
      T.Transform(ip, xyz_);

      double th = atan2(xyz_[1], xyz_[0]);

      rotMat(0,0) = cos(th);
      rotMat(1,1) = cos(th);
      rotMat(2,2) = 1.0;   

      rotMat(0,2) = 0.0;
      rotMat(1,2) = 0.0;
      rotMat(2,1) = 0.0;
      rotMat(0,2) = 0.0;

      rotMat(0,1) = -sin(th);
      rotMat(1,0) = sin(th);

      if (cart2cyl_)
      {
         rotMat(0,1) = sin(th);
         rotMat(1,0) = -sin(th);
      }
   }

lambdaPML::lambdaPML(bool realPart,
                     bool cyl,
                     bool inverse): 
                     MatrixCoefficient(3), xyz_(3), realPart_(realPart), 
                     cyl_(cyl), inverse_(inverse)
{
   xyz_ = 0.0;
}

void lambdaPML::Eval(DenseMatrix &lambdaPML, ElementTransformation &T,
                               const IntegrationPoint &ip)
   {
      lambdaPML.SetSize(3); lambdaPML = 0.0;
      T.Transform(ip, xyz_);

      // need to figure out the starting location of PML to be compatible 
      complex<double> val(0.0,1.0);
      complex<double> constant(1.0,0.0);

      // Cartesian coordinates: (PML in x, y, and z)
      complex<double> sig_u = constant;
      complex<double> sig_v = constant;
      complex<double> sig_w = constant;

      
      double x0 = 2.2404;
      double delta_x = 0.1404;

      if (xyz_[0] <= x0)
      {
         sig_u = 1.0 + (1.0 + 2.0*val)*pow((fabs(xyz_[0]-x0)/delta_x),2.0); // x
      }
      
      double y0 = 0.42; //0.565;
      double y1 = 0.08; // -0.565;
      double delta_y = 0.08; //0.22;
      if (xyz_[1] >= y0)
      {
         sig_v = 1.0 + (1.0 + 2.0*val)*pow((fabs(xyz_[1]-y0)/delta_y),2.0); // y
      }
      if (xyz_[1] <= y1)
      {
         sig_v = 1.0 + (1.0 + 2.0*val)*pow((fabs(xyz_[1]-y1)/delta_y),2.0); // y
      }

      double z0 = 0.48; //0.3;
      double z1 = 0.08; //-0.3;
      double delta_z = 0.08; //0.2;
      if (xyz_[2] >= z0)
      {
         sig_w = 1.0 + (1.0 + 2.0*val)*pow((fabs(xyz_[2]-z0)/delta_z),2.0); // z
      }
      if (xyz_[2] <= z1)
      {
         sig_w = 1.0 + (1.0 + 2.0*val)*pow((fabs(xyz_[2]-z1)/delta_z),2.0); // z
      }

      /*
      double x0 = 0.2;
      double x1 = 0.8;
      double delta_x = x0;
      if (xyz_[0] <= x0)
      {
         sig_u = 1.0 + (1.0 - 2.0*val)*pow((fabs(xyz_[0]-x0)/delta_x),2.0); // x
      }
      if (xyz_[0] >= x1)
      {
         sig_u = 1.0 + (1.0 - 2.0*val)*pow((fabs(xyz_[0]-x1)/delta_x),2.0); // x
      }

      
      /*
      double x1 = 0.5;
      double delta_x = 2.5;
      if (xyz_[2] >= x1)
      {
         sig_w = 1.0 + (1.0 - 2.0*val)*pow((fabs(xyz_[2]-x1)/delta_x),2.0); // x
      }

      if (cyl_)
      {
         // Cylindrical coordinates: (PML in theta)
         double th = atan2(xyz_[1], xyz_[0]);
         double delta_th = 10.0*(M_PI/180.0);

         sig_u = constant; // R
         sig_v = 1.0 - (1.0 - 2.0*val)*pow((th/delta_th),2.0); // Theta
         sig_w = constant; // Z
      }
      */

      complex<double> lam_xx = sig_v*sig_w;
      complex<double> lam_yy = sig_u*sig_w;
      complex<double> lam_zz = sig_u*sig_v;

      lambdaPML(0,0) = lam_xx.real(); 
      lambdaPML(1,1) = lam_yy.real();
      lambdaPML(2,2) = lam_zz.real();

      if (!realPart_)
      {
         lambdaPML(0,0) = lam_xx.imag(); 
         lambdaPML(1,1) = lam_yy.imag();
         lambdaPML(2,2) = lam_zz.imag();
      }

      if (inverse_)
      {
         double denom_u = pow(lam_xx.real(),2.0) + pow(lam_xx.imag(),2.0);
         double denom_v = pow(lam_yy.real(),2.0) + pow(lam_yy.imag(),2.0);
         double denom_w = pow(lam_zz.real(),2.0) + pow(lam_zz.imag(),2.0);

         lambdaPML(0,0) = lam_xx.real()/denom_u; 
         lambdaPML(1,1) = lam_yy.real()/denom_v;
         lambdaPML(2,2) = lam_zz.real()/denom_w;

         if (!realPart_)
         {
            lambdaPML(0,0) = -(lam_xx.imag()/denom_u); 
            lambdaPML(1,1) = -(lam_yy.imag()/denom_v);
            lambdaPML(2,2) = -(lam_zz.imag()/denom_w);
         }
      }
   }

sigmaPML::sigmaPML(bool realPart,
                   bool cyl,
                   bool inverse): 
                         MatrixCoefficient(3), xyz_(3), realPart_(realPart), 
                         cyl_(cyl), inverse_(inverse)
{
   xyz_ = 0.0;
}

void sigmaPML::Eval(DenseMatrix &sigmaPML, ElementTransformation &T,
                               const IntegrationPoint &ip)
   {
      sigmaPML.SetSize(3); sigmaPML = 0.0;
      T.Transform(ip, xyz_);

      // need to figure out the starting location of PML to be compatible 
      complex<double> val(0.0,1.0);
      complex<double> constant(1.0,0.0);

      // Cartesian coordinates: (PML in x, y, and z)
      complex<double> sig_u = constant;
      complex<double> sig_v = constant;
      complex<double> sig_w = constant;

      double x0 = 2.2404;
      double delta_x = 0.1404;

      if (xyz_[0] <= x0)
      {
         sig_u = 1.0 + (1.0 + 2.0*val)*pow((fabs(xyz_[0]-x0)/delta_x),2.0); // x
      }
      
      double y0 = 0.42; //0.565;
      double y1 = 0.08; // -0.565;
      double delta_y = 0.08; //0.22;
      if (xyz_[1] >= y0)
      {
         sig_v = 1.0 + (1.0 + 2.0*val)*pow((fabs(xyz_[1]-y0)/delta_y),2.0); // y
      }
      if (xyz_[1] <= y1)
      {
         sig_v = 1.0 + (1.0 + 2.0*val)*pow((fabs(xyz_[1]-y1)/delta_y),2.0); // y
      }

      double z0 = 0.48; //0.3;
      double z1 = 0.08; //-0.3;
      double delta_z = 0.08; //0.2;
      if (xyz_[2] >= z0)
      {
         sig_w = 1.0 + (1.0 + 2.0*val)*pow((fabs(xyz_[2]-z0)/delta_z),2.0); // z
      }
      if (xyz_[2] <= z1)
      {
         sig_w = 1.0 + (1.0 + 2.0*val)*pow((fabs(xyz_[2]-z1)/delta_z),2.0); // z
      }
   
      /*
      double x0 = 0.2;
      double x1 = 0.8;
      double delta_x = x0;
      if (xyz_[0] <= x0)
      {
         sig_u = 1.0 + (1.0 - 2.0*val)*pow((fabs(xyz_[0]-x0)/delta_x),2.0); // x
      }
      if (xyz_[0] >= x1)
      {
         sig_u = 1.0 + (1.0 - 2.0*val)*pow((fabs(xyz_[0]-x1)/delta_x),2.0); // x
      }
      
      double x1 = 0.5;
      double delta_x = 2.5;
      if (xyz_[2] >= x1)
      {
         sig_w = 1.0 + (1.0 - 2.0*val)*pow((fabs(xyz_[2]-x1)/delta_x),2.0); // x
      }
      
      if (cyl_)
      {
         // Cylindrical coordinates: (PML in theta)
         double th = atan2(xyz_[2], xyz_[0]);
         double delta_th = 10.0*(M_PI/180.0);

         sig_u = constant; // R
         sig_v = 1.0 - (1.0 - 2.0*val)*pow((th/delta_th),2.0); // Theta
         sig_w = constant; // Z
      }
      */

      sigmaPML(0,0) = sig_u.imag(); 
      sigmaPML(1,1) = sig_v.imag(); 
      sigmaPML(2,2) = sig_w.imag(); 

      if (realPart_)
      {
         sigmaPML(0,0) = sig_u.real(); 
         sigmaPML(1,1) = sig_v.real();
         sigmaPML(2,2) = sig_w.real();
      }

      if (inverse_)
      {
         double denom_u = pow(sig_u.real(),2.0) + pow(sig_u.imag(),2.0);
         double denom_v = pow(sig_v.real(),2.0) + pow(sig_v.imag(),2.0);
         double denom_w = pow(sig_w.real(),2.0) + pow(sig_w.imag(),2.0);

         sigmaPML(0,0) = sig_u.real()/denom_u; 
         sigmaPML(1,1) = sig_v.real()/denom_v;
         sigmaPML(2,2) = sig_w.real()/denom_w;

         if (!realPart_)
         {
            sigmaPML(0,0) = -(sig_u.imag()/denom_u); 
            sigmaPML(1,1) = -(sig_v.imag()/denom_v);
            sigmaPML(2,2) = -(sig_w.imag()/denom_w);
         }
      }
   }

PlasmaProfile::PlasmaProfile(Type type, const Vector & params,
                             bool dim, CoordSystem sys,
                             bool coords3d,
                             G_EQDSK_Data *eqdsk,
                             Interp_Data *interp_field,
                             ScatteredRZData *scattered)
   : cyl_(sys == POLOIDAL), coords3d_(coords3d), eqdsk_(eqdsk), 
     interp_field_(interp_field), scattered_(scattered), dim_(dim),
     xyz_(3), rz_(2)
{
   MFEM_VERIFY(params.Size() == np_[type],
               "Incorrect number of parameters, " << params.Size()
               << ", for profile of type: " << type << ".");
   CheckInputs(type); 

   paramsByAttr_[0] = 0;
   params_.resize(1);
   params_[0].type = type;
   params_[0].params = params;

   xyz_ = 0.0;
   rz_  = 0.0;
}

void PlasmaProfile::SetParams(Type type, const Vector &params)
{
   MFEM_VERIFY(params.Size() == np_[type],
               "Incorrect number of parameters, " << params.Size()
               << ", for profile of type: " << type << ".");
   CheckInputs(type); 

   params_[0].type = type;
   params_[0].params = params;
}

void PlasmaProfile::SetParams(const Array<int> attr,
                              Type type, const Vector &params)
{
   MFEM_VERIFY(params.Size() == np_[type],
               "Incorrect number of parameters, " << params.Size()
               << ", for profile of type: " << type << ".");
   CheckInputs(type); 

   const int i = params_.size();
   params_.resize(i+1);
   params_[i].type = type;
   params_[i].params = params;

   for (int j=0; j<attr.Size(); j++)
   {
      paramsByAttr_[attr[j]] = i;
   }
}

void PlasmaProfile::CheckInputs(Type type) const
{
   MFEM_VERIFY(!NeedsInterpData(type) || interp_field_,
               "PlasmaProfile type " << type << " needs a data file, but none "
               "was loaded. Check that the file given to -mdpt-data (density) "
               "or -mtpt-data (temperature) exists in the run directory.");
   MFEM_VERIFY(!NeedsEQDSK(type) || eqdsk_,
               "PlasmaProfile type " << type << " needs an EQDSK file, but none "
               "was loaded. Check the -eqdsk file.");
   MFEM_VERIFY(!NeedsScatteredData(type) || scattered_,
               "PlasmaProfile type " << type << " needs scattered (R, Z, value) "
               "data, but none was loaded. Check the file given to "
               "-dp-rz-data (density) or -tp-rz-data (temperature).");
}

double PlasmaProfile::Eval(ElementTransformation &T,
                           const IntegrationPoint &ip)
{
   const int att = T.Attribute;
   std::map<int, int>::const_iterator p = paramsByAttr_.find(att);
   if (p != paramsByAttr_.end())
   {
      const int i = p->second;
      return EvalByType(params_[i].type, params_[i].params, T, ip);
   }
   return EvalByType(params_[0].type, params_[0].params, T, ip);
}

double PlasmaProfile::EvalByType(Type type,
                                 const Vector &params,
                                 ElementTransformation &T,
                                 const IntegrationPoint &ip)
{
   if (type != CONSTANT)
   {
      T.Transform(ip, xyz_);

      if (cyl_)
      {
         rz_[0] = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
         rz_[1] = xyz_[2];
      }
   }

   switch (type)
   {
      case CONSTANT:
         return params[0];
         break;
      case GRADIENT:
      {
         Vector x0(const_cast<double*>(&params[1]), 3);
         Vector grad(const_cast<double*>(&params[4]),3);

         if (!cyl_)
         {
            xyz_ -= x0;

            return params[0] + (grad * xyz_);
         }
         else
         {
            // x0 and grad have three components (r, phi, z) but we
            // assume no phi dependence.
            rz_[0] -= x0[0];
            rz_[1] -= x0[2];
            return params[0] + (grad[0] * rz_[0] + grad[2] * rz_[1]);
         }
      }
      break;
      case TANH:
      {
         Vector x0(const_cast<double*>(&params[3]), 3);
         Vector grad(const_cast<double*>(&params[6]), 3);

         double a = 0.0;

         if (!cyl_)
         {
            xyz_ -= x0;
            a = 0.5 * log(3.0) * (grad * xyz_) / params[2];
         }
         else
         {
            rz_[0] -= x0[0];
            rz_[1] -= x0[2];
            a = 0.5 * log(3.0) * (grad[0] * rz_[0] + grad[2] * rz_[1]) / params[2];
         }

         if (fabs(a) < 10.0)
         {
            return params[0] + (params[1] - params[0]) * tanh(a);
         }
         else
         {
            return params[1];
         }
      }
      break;
      case ELLIPTIC_COS:
      {
         double pmin = params[0];
         double pmax = params[1];
         double a = params[2];
         double b = params[3];
         Vector x0(const_cast<double*>(&params[4]), 3);

         double r = 0.0;

         if (!cyl_)
         {
            xyz_ -= x0;
            r = pow(xyz_[0] / a, 2) + pow(xyz_[1] / b, 2);
         }
         else
         {
            rz_[0] -= x0[0];
            rz_[1] -= x0[2];
            r = pow(rz_[0] / a, 2) + pow(rz_[1] / b, 2);
         }
         return pmin + (pmax - pmin) * (0.5 - 0.5 * cos(M_PI * sqrt(r)));
      }
      break;
      case PARABOLIC:
      {
         double pmin = params[0];
         double pmax = params[1];
         Vector x0(const_cast<double*>(&params[2]), 3);

         double rho = 0.0;

         if (!cyl_)
         {
            xyz_ -= x0;
            rho = sqrt(pow(xyz_[0], 2) + pow(xyz_[1], 2));
         }
         else
         {
            rz_[0] -= x0[0];
            rz_[1] -= x0[2];
            rho = sqrt(rz_ * rz_);
         }
         //return pmax - (pmax - pmin) * r;
         return pmax*exp(-pow(rho,2.0)/pow(pmin,2.0));
      }
      break;
      case PEDESTAL:
      {
         double pmin = params[0];
         double pmax = params[1];
         double lambda_n = params[2]; // Damping length
         double nu = params[3]; // Strength of decline
         Vector x0(const_cast<double*>(&params[4]), 3);

         double rho = 0.0;

         if (!cyl_)
         {
            xyz_ -= x0;
            rho = pow(pow(xyz_[0], 2) + pow(xyz_[1], 2), 0.5);
         }
         else
         {
            rz_[0] -= x0[0];
            rz_[1] -= x0[2];
            rho = sqrt(rz_ * rz_);
         }

         return (pmax - pmin) * pow(cosh(pow((rho / lambda_n), nu)), -1.0) + pmin;
      }
      break;
      case NUABSORB:
      {
         double nu0 = params[0];
         double decay = params[1];
         double shift = params[2];

         // For stix2d:
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         // For stix3d:
         double phi = 0.0;
         if (dim_)
         {
            r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            z = xyz_[2];
            phi = atan2(xyz_[1],xyz_[0]);  

            if (coords3d_)
            {
               r = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
               z = xyz_[1]; 
               phi = atan2(xyz_[0],xyz_[2]);
            }          
         }

         double d = (cyl_ || dim_) ? r : xyz_[0];
          // nu0*(phi*phi) + 
         return (nu0*exp(-(xyz_[0]-shift)/decay));
      }
      break;
      case NUE:
      {
         double nu0 = params[0];
         double decay = params[1];
         double shift = params[2];
         double nu0_2 = params[3];
         double decay_2 = params[4];
         double shift2 = params[5];
         double rho = sqrt(cyl_ ? (rz_ * rz_) :
                           (pow(xyz_[0], 2) + pow(xyz_[1], 2)));

         double d = cyl_ ? rz_[0] : xyz_[0];

         double val = nu0*exp(-(xyz_[0]-shift)/decay);

         return  val;
               //2e8*exp(pow(xyz_[1],2.0)/0.07)+2e8*exp(pow(xyz_[2],2.0)/0.05);
                //+ nu0_2*exp(-pow((d-2.45),2.0)/decay_2);
      }
      break;
      case NUI:
      {
         double rad_res_loc = params[0];
         double nu0 = params[1];
         double width = params[2];
         double rho = sqrt(cyl_ ? (rz_ * rz_):
                           (pow(xyz_[0], 2) + pow(xyz_[1], 2)));

         double d = cyl_ ? rz_[0] : xyz_[0];

         return nu0*exp(-pow(d-rad_res_loc, 2)/width);
      }
      break;
      case CMODDEN:
      {
         double rho = sqrt(cyl_ ? (rz_ * rz_) :
                           (pow(xyz_[0], 2) + pow(xyz_[1], 2)));

         double pmin1 = 1e11;
         double pmax1 = (2e20 - 1.5e19);
         double lam1 = 0.885;
         double n1 = 300.0;
         double ne1 = (pmax1 - pmin1)* pow(cosh(pow((rho / lam1), n1)), -1.0) + pmin1;

         double pmin2 = 1e11;
         double pmax2 = 1.5e19;
         double lam2 = 0.8885;
         double n2 = 48.0;
         double ne2 = (pmax2 - pmin2)* pow(cosh(pow((rho / lam2), n2)), -1.0) + pmin2;

         return ne1 + ne2;
      }
      break;
      case POLOIDAL_H_MODE_DEN:
      {
         // For stix2d:
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         // For stix3d:
         if (dim_)
         {
            r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            z = xyz_[2];

            if (coords3d_)
            {
               r = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
               z = xyz_[1]; 
            }            
         }

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = r; xTokVec[1] = z;

         double psiRZ = 0.0;
         psiRZ = eqdsk_->InterpPsiRZ(xTokVec);

         double psiRZ_center = eqdsk_->GetPsiCenter();
         double psiRZ_edge = eqdsk_->GetPsiBdry();

         double val = fabs((psiRZ - psiRZ_center)/(psiRZ_center - psiRZ_edge));

         int bool_limits = 0;

         if (z >= -1.183 && z <= 1.19) {bool_limits = 1;}

         /*
         // CORE DENSITY:
         double Coreden = 4.2e20;
         double LCFSden = 8.4e19;
         double nuee = 3.0;
         double nuei = 3.0;
         if (val < 1.0 && bool_limits == 1)
         {
            ne = (Coreden - LCFSden)*pow(1 - pow(sqrt(val), nuei), nuee) + LCFSden;
         }

         // DENSITY NEAR TOP/BOTTOM DIVERTOR:
         if (val < 1.0 && bool_limits == 0) {ne = 1e12;}

         // SOL DENSITY:
         if ( val >= 1.0)
         {
            // Scale lengths:
            double sl1 = 0.015;
            double sl2 = 0.006;
            double sl3 = 0.001;
            double Olim = LCFSden*exp(-(2.425 - 2.415)/sl1);
            double FRden = Olim*exp(-(2.445 - 2.425)/sl2);

            double temp_norm = (sqrt(val) - 1.0) / fabs(1.078669548034668 - 1.0);
            double tempr = temp_norm*(fabs(2.476101398468018-2.415)) + 2.415;

            if (tempr >= 2.415 && tempr <= 2.425 )
            {
               ne = LCFSden*exp(-(tempr-2.415)/sl1);
            }
            else if (tempr > 2.425 && tempr <= 2.445 )
            {
               ne = Olim*exp(-(tempr-2.425)/sl2);
            }
            else
            {
               ne = FRden*exp(-(tempr-2.445)/sl3);
               if (ne < 1e12) {ne = 1e12;}
            }
         }
         */

         // FLOOR DENSITY:
         double pval = 1e12;

         // Core:
         double pmin1 = params[0];
         double pmax1 = params[1];
         double lam1 = params[2];
         double n1 = params[3];

         double pmin2 = params[4];
         double pmax2 = params[5];
         double lam2 = params[6];
         double n2 = params[7];

         double LCFS_den = params[8];
         double sl1 = 0.015;
         double sl2 = 0.006;
         double sl3 = 0.006;
         double case_type = params[9];
         double scale = params[10];

         // Original PRD: (case_type will be taken as 0)
         double psi_Olim = 1.0178;

         // H8:
         if (case_type == 1){psi_Olim = 1.1159;}
         // H12:
         if (case_type == 2){psi_Olim = 1.1088;}
         // L12:
         if (case_type == 3){psi_Olim = 1.0979;}

         double ne1 = (pmax1 - pmin1)* pow(cosh(pow((sqrt(val) / lam1), n1)),
                                           -1.0) + pmin1;
         double ne2 = (pmax2 - pmin2)* pow(cosh(pow((sqrt(val) / lam2), n2)),
                                           -1.0) + pmin2;
         if (val <= 1.0)
         {
            if (ne1+ne2 < LCFS_den){pval = LCFS_den;}
            else {pval = ne1 + ne2;} 
         }
         // SOL:
         else
         {
            if (val > 1.0 && sqrt(val) <= psi_Olim)
            {
               pval = LCFS_den*exp(-(sqrt(val) - 1.0)/sl1);
               //if (pval < 3e18){pval = 1e12;}
            }
            else 
            {
               pval = 1e12;
               if (bool_limits == 1)
               {
                  pval = (LCFS_den*exp(-(psi_Olim - 1.0)/sl1))*exp(-(sqrt(val) - psi_Olim)/sl2);
                  //if (pval < 3e18){pval = 1e12;}
               }
            }
         }

         return pval*scale;
      }
      break;
      case POLOIDAL_H_MODE_TEMP:
      {
         // For stix2d:
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         // For stix3d:
         if (dim_)
         {
            r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            z = xyz_[2];   

            if (coords3d_)
            {
               r = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
               z = xyz_[1]; 
            }         
         }

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = r; xTokVec[1] = z;

         double psiRZ = 0.0;
         psiRZ = eqdsk_->InterpPsiRZ(xTokVec);

         double psiRZ_center = eqdsk_->GetPsiCenter();
         double psiRZ_edge = eqdsk_->GetPsiBdry();

         double val = fabs((psiRZ - psiRZ_center)/(psiRZ_center - psiRZ_edge));

         int bool_limits = 0;

         if (z >= -1.183 && z <= 1.19) {bool_limits = 1;}

         double norm_sqrt_psi = 1.0;
         if (val < 1 && bool_limits == 1) {norm_sqrt_psi = sqrt(val);}

         // FLOOR/SOL TEMP:
         double Te = 100;

         // CORE TEMP:
         /*
         double Core = 22.3e3;
         double LCFS = 100;
         double nuee = 1.0;
         double nuei = 1.5;
         if (val < 1.0 && bool_limits == 1)
         {
            Te = (Core - LCFS)*pow(1 - pow(sqrt(val), nuei), nuee) + LCFS;
         }
         */

         double pmin1 = params[0];
         double pmax1 = params[1];
         double lam1 = params[2];
         double n1 = params[3];
         
         double pmin2 = params[4];
         double pmax2 = params[5];
         double lam2 = params[6];
         double n2 = params[7];

         double te1 = (pmax1 - pmin1)* pow(cosh(pow((sqrt(val) / lam1), n1)),
                                           -1.0) + pmin1;

         double te2 = (pmax2 - pmin2)* pow(cosh(pow((sqrt(val) / lam2), n2)),
                                           -1.0) + pmin2;
         
         if (val < 1.0 && bool_limits == 1)
         {
            if ((te1 + te2)*1e3 < 100.0){Te = 100.0;}
            else {Te = (te1 + te2)*1e3; }
         }

         return Te;
      }
      break;
      case POLOIDAL_CORE:
      {
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = r; xTokVec[1] = z;

         double psiRZ = 0.0;
         psiRZ = eqdsk_->InterpPsiRZ(xTokVec);

         double psiRZ_center = eqdsk_->GetPsiCenter();
         double psiRZ_edge = eqdsk_->GetPsiBdry();

         double val = fabs((psiRZ - psiRZ_center)/(psiRZ_center - psiRZ_edge));

         int bool_limits = 0;

         if (z >= -1.183 && z <= 1.19) {bool_limits = 1;}

         double norm_sqrt_psi = 1.0;
         if (val < 1 && bool_limits == 1) {norm_sqrt_psi = sqrt(val);}

         double pmin1 = params[0];
         double pmax1 = params[1];
         double lam1 = params[2];
         double n1 = params[3];

         double pmin2 = params[4];
         double pmax2 = params[5];
         double lam2 = params[6];
         double n2 = params[7];
         
         /*
         double pmin1 = 1e11;
         double pmax1 = (4.339e20 - 2e20);
         double lam1 = 0.46;
         double n1 = 0.89;
         */
         
         double ne1 = (pmax1 - pmin1)* pow(cosh(pow((sqrt(val) / lam1), n1)),
                                           -1.0) + pmin1;
         /*
         double pmin2 = 3.20449e19 - 5.9e19;
         double pmax2 = 2e20;
         double lam2 = 0.97;
         double n2 = 70.0;
         */
         
         double ne2 = (pmax2 - pmin2)* pow(cosh(pow((sqrt(val) / lam2), n2)),
                                           -1.0) + pmin2;
         double pval = ne1 + ne2;

         /*
         double pmax = 4.2e20;
         double pmin = 8.4e19;
         double nuee = 1.0;
         double nuei = 1.5;
         double pval = pmin;
         if (val < 1.0 && bool_limits == 1)
         {
            pval = (pmax - pmin)*pow(1 - pow(sqrt(val), nuei), nuee) + pmin;
         }
         */
         
         return pval;
      }
      break;
      case POLOIDAL_SOL:
      {
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = r; xTokVec[1] = z;

         double psiRZ = 0.0;
         psiRZ = eqdsk_->InterpPsiRZ(xTokVec);

         double psiRZ_center = eqdsk_->GetPsiCenter();
         double psiRZ_edge = eqdsk_->GetPsiBdry();

         double val = fabs((psiRZ - psiRZ_center)/(psiRZ_center - psiRZ_edge));

         int bool_limits = 0;

         if (z >= -1.183 && z <= 1.19) {bool_limits = 1;}

         double norm_sqrt_psi = 1.0;
         if (val < 1 && bool_limits == 1) {norm_sqrt_psi = sqrt(val);}

         double pmin = params[0];
         double pmax = params[1];
         double sl1 = params[2];
         double sl2 = params[3];
         double sl3 = params[4];
         double case_type = params[5];

         // FLOOR VALUE:
         double pval = pmin;

         // CORE VALUE:
         if (val < 1.0 && bool_limits == 1) {pval = pmax;}

         // VALUE NEAR TOP/BOTTOM DIVERTOR:
         else if (val < 1.0 && bool_limits == 0) {pval = pmax;}

         // SOL VALUE:
         
         else if ( val >= 1.0)
         {
            // Scale lengths:
            //double sl1 = 0.01; //0.006;
            //double sl2 = 0.006; //0.002;
            //double sl3 = 0.001;

            /*
            double Olim = pmax*exp(-(2.425 - 2.415)/sl1);
            double FR = Olim*exp(-(2.445 - 2.425)/sl2);

            double temp_norm = (sqrt(val) - 1.0) / fabs(1.078669548034668 - 1.0);
            double tempr = temp_norm*(fabs(2.476101398468018-2.415)) + 2.415;

            if (tempr >= 2.415 && tempr <= 2.425 )
            {
               pval = pmax*exp(-(tempr-2.415)/sl1);
            }
            else if (tempr > 2.425 && tempr <= 2.445 )
            {
               pval = Olim*exp(-(tempr-2.425)/sl2);
            }
            else
            {
               pval = FR*exp(-(tempr-2.445)/sl3);
               if (pval < pmin) {pval = pmin;}
            }
         }
         */
         /* 
         if (sqrt(val) > 1.0 && sqrt(val) <= 1.01)
            {
               pval = pmax*exp(-(sqrt(val) - 1.0)/sl1);
            }
         else if (sqrt(val) > 1.01 && sqrt(val) <= 1.036)
           {
               pval = (pmax*exp(-(1.01 - 1.0)/sl1))*exp(-(sqrt(val) - 1.01)/sl2);
           }
         else
           {
               pval = ((pmax*exp(-(1.01 - 1.0)/sl1))*exp(-(1.036 - 1.01)/sl2))*exp(-(sqrt(val) - 1.036)/sl3);
               if (pval < 1e14){pval = 1e14;}
            }
         }
          // LFS:
          
            double rho = sqrt(pow(r,2.0)+pow(z,2.0));
            if ( rho > 1.925)
            {
               if (sqrt(val) > 1.0 && sqrt(val) <= 1.0178)
               {
                  pval = pmax*exp(-(sqrt(val) - 1.0)/sl1);
               }
               else
              {
                  pval = (pmax*exp(-(1.0178 - 1.0)/sl1))*exp(-(sqrt(val) - 1.0178)/sl2);
                  if (pval < 1e12){pval = 1e12;}
               }
            }
            else
            {
               pval = pmax*exp(-(sqrt(val) - 1.0)/sl3);
               if (pval < 1e12){pval = 1e12;}
            }
         */
         // Original PRD: (case_type will be taken as 0)

         double psi_Olim = 1.0178;

         // H8:
         if (case_type == 1){psi_Olim = 1.1159;}
         // H12:
         if (case_type == 2){psi_Olim = 1.1088;}
         // L12:
         if (case_type == 3){psi_Olim = 1.0979;}

         if (val > 1.0 && sqrt(val) <= psi_Olim)
         {
            pval = pmax*exp(-(sqrt(val) - 1.0)/sl1);
            if (pval < 2e18){pval = 1e12;}
         }
         else 
         {
            pval = (pmax*exp(-(psi_Olim - 1.0)/sl1))*exp(-(sqrt(val) - psi_Olim)/sl2);
            if (pval < 2e18){pval = 1e12;}
         }

         }
            
         return pval;
      }
      break;
      case POLOIDAL_MIN_TEMP:
      {
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         double concentration = params[0]; // n_min/ne
         double mass = params[1]; // in amu

         double A = 9.56300019e-02;
         double B = 4.2;
         double C = -1.47586242e-06;
         double D = 2.02106; // Location of wave-particle resonance
         double sincfunc = A*(sin(B*z - C)/(B*z - C)) + D;

         double temp = 80e3*(0.05/concentration);
         double doppler_width = 2*((18*vthermal(temp * q_,
                                                mass)*1.85)/(2.0*M_PI*120e6)); // [m]
         double width = 2*pow((doppler_width + 0.02)/(2*2.355),2.0);

         return temp*exp(-pow(r-sincfunc, 2.0)/width) - 0.3*temp*pow(z,
                                                                     2.0)*exp(-pow(r-sincfunc, 2.0)/width);
      }
      break;
      case RHO_CORE:
      {
         // For stix2d:
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         // For stix3d:
         if (dim_)
         {
            r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            z = xyz_[2]; 

            if (coords3d_)
            {
               r = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
               z = xyz_[1]; 
            }           
         }

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = r; xTokVec[1] = z;

         double psiRZ = 0.0;
         psiRZ = eqdsk_->InterpPsiRZ(xTokVec);

         double psiRZ_center = eqdsk_->GetPsiCenter();
         double psiRZ_edge = eqdsk_->GetPsiBdry();

         int bool_limits = 0;

         if (z >= -1.1 && z <= 1.035) {bool_limits = 1;}

         double val = fabs((psiRZ - psiRZ_center)/(psiRZ_center - psiRZ_edge));
         
         double pmax = params[0];
         double pmin = params[1];
         double nuei = params[2];
         double nuee = params[3];
         double LCFS_den = params[4];
         double pval = LCFS_den;
         double psi_Olim = 1.0206410642555706;
         double sl1 = 0.03;
         double sl2 = 0.01;


         if (val < 1.0 && bool_limits == 1)
         {
            pval = (pmax - pmin)*pow(1 - pow(sqrt(val), nuei), nuee) + pmin;
            if (pval < LCFS_den){pval = LCFS_den;}
         }
         else
         {
            if ( r > 1.85)
            {
               if (val > 1.0 && sqrt(val) <= psi_Olim)
               {
                  pval = LCFS_den*exp(-(sqrt(val) - 1.0)/sl1);
                  if (pval < 2e18){pval = 1e12;}
               }
               else 
               {
                  pval = 1e12;
               }
            }
            else
            {
               pval = LCFS_den*exp(-(sqrt(val) - 1.0)/sl1);
               if (pval < 1e17){pval = 1e12;}             
            }

         }
         return pval;
      }
      break;
      case INTERP_VALUE:
      {
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         if (dim_)
         {
            r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            z = xyz_[2];   

            if (coords3d_)
            {
               r = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
               z = xyz_[1]; 
            }     
         }

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = r; xTokVec[1] = z;

         double field = params[0];

         double value = 0.0;
         value = interp_field_->InterpDataRZ(xTokVec);
         if (value < 1e12 && field == 1){value = 1e12;}
         else if (value < 1.0 && field == 0){value = 1.0;}

         return value;
      }
      break;
      case SIMP_SHEATH:
      {
         double pmax = 1.431937986e20;
         double pmin = params[1];
         double lambda_n = params[2]; // Damping length
         double nu = 45.0; // Strength of decline
         double den = params[0];

         double pmin1 = 1.0;
         double pmax1 = 17.6e3;
         double lam1 = 2.02;
         double n1 = 9.0;

         double pmin2 = 0.0e3; 
         double pmax2  = 3.5e3;
         double lam2 =  2.4;
         double n2 = 210.0;

         double val = 0.0;
         if (den == 1)
         {
            
            //val = (pmax - pmin) * pow(cosh(pow((xyz_[0] / lambda_n), nu)), -1.0) + pmin;
            //double m = (pmax-pmin)/(2.2404-params[2]);
            //double b = pmax - m*2.2404;
            //val = m*xyz_[0] + b;
            val = interp_field_->InterpDataR(xyz_[0]);
            double xpml = 2.2404;
            if (xyz_[0] <= xpml){val = pmax;}
            //if (xyz_[0] >= 2.45){val = pmin*exp(-(xyz_[0]-2.45)/0.02);}
            if (val < pmin || xyz_[0] >= 2.48){val = pmin;}
         }
         else
         {
            val = interp_field_->InterpDataR(xyz_[0]);
            double xpml = 2.2404;
            if (xyz_[0] <= xpml){val = 6.051345465e3;}
            if (val < pmin){val = pmin;}
            if (xyz_[0] >= 2.45){val = 1.0;}
         
            //double te1 = (pmax1 - pmin1)* pow(cosh(pow((xyz_[0] / lam1), n1)),
            //                               -1.0) + pmin1;
         
            //double te2 = (pmax2 - pmin2)* pow(cosh(pow((xyz_[0] / lam2), n2)),
            //                               -1.0) + pmin2;
            //val = te1 + te2;
            //if (xyz_[0] <= 2.2404){val = 6103.17078;}
            //if (xyz_[0] >= 2.404){val = 1.0;}
         }

         return val;
      }
      break;
      case CUSTOM:
      {
         double pmin = params[0];
         double pmax = params[1];
         double val = pmax*exp(-(xyz_[0]-2.45)/0.006);
         if (val < pmin){val = pmin;}

         double L  = 0.65 / log(1.43e6);              // = 0.04586 m
         double ne = 1.43e20 * exp(-(xyz_[0] - 1.9) / L);   // 1.43e20 at 1.9 m, 1e14 at 2.55 m

         return ne;//pmax*pow((pmin/pmax),xyz_[0]);
      }
      break;
      case LDIP:
      {
         // setting coordinates: ------------------
         // For stix2d:
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         // For stix3d:
         if (dim_)
         {
            r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            z = xyz_[2]; 

            if (coords3d_)
            {
               r = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
               z = xyz_[1]; 
            }           
         }

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = r; xTokVec[1] = z;

         // finding interpolated data: ------------
         double psiRZ = 0.0;
         psiRZ = eqdsk_->InterpPsiRZ(xTokVec);

         double floor_val = params[1];
         double value = 1.0;

         // density profile: ----------------------
         if (params[0] == 0)
         {
            value = interp_field_->InterpDataR(psiRZ);
            if (value < floor_val){value = 1e8;}
            //value = 64.0*value;
         }    
         
         if (params[0] == 1)
         {
            value = interp_field_->InterpDataR(psiRZ);
            if (value < floor_val){value = 10.0;}
         }
         
         return value;
      }
      break;
      case LDIP_DAMP:
      {
         // setting coordinates: ------------------
         // For stix2d:
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         // For stix3d:
         if (dim_)
         {
            r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            z = xyz_[2]; 

            if (coords3d_)
            {
               r = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
               z = xyz_[1]; 
            }           
         }

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = r; xTokVec[1] = z;

         // finding B field data: -----------------
         double cosphi = xyz_[0] / rz_[0];
         double sinphi = xyz_[1] / rz_[0];

         double b_pol_data[2];
         Vector b_pol(b_pol_data, 2); b_pol = 0.0;
         double b_tor = 0.0;

         eqdsk_->InterpBPolRZ(rz_, b_pol);
         b_tor = eqdsk_->InterpBTorRZ(rz_);
         double coros = params[4];
         double fluxfactor = 1.0;
         if (coros != 0) {fluxfactor = 2.0*M_PI;}

         double Bmag = sqrt(b_pol[0]*b_pol[0] + b_pol[1]*b_pol[1] 
            + (b_tor*b_tor*fluxfactor*fluxfactor))/fluxfactor;
         // artifical temp profile: ---------------

         double mmin = params[0]*1.66054e-27;
         double md = 2.01410178*1.66054e-27;
         double q = 1.6022e-19;

         double w_cmin = q*Bmag/mmin;
         double w_cd = q*Bmag/md;
         double f = params[1];

         double nw1 = (f*2.0*M_PI) / w_cmin;
         double nw2 = (f*2.0*M_PI) / w_cd;
         double floor_val = params[2];
         double gwidth = params[3];

         double value1 = floor_val*exp(-pow((nw1 - 1.0),2.0)/gwidth) 
                       + (6e-3)*floor_val*exp(-pow((nw1 - 2.0),2.0)/gwidth) 
                       + (1e-4)*floor_val*exp(-pow((nw1 - 3.0),2.0)/gwidth)
                       + (2e-6)*floor_val*exp(-pow((nw1 - 4.0),2.0)/gwidth);
         /*
         double value2 = floor_val*exp(-pow((nw2 - 1.0),2.0)/gwidth) 
                       + floor_val*exp(-pow((nw2 - 2.0),2.0)/gwidth) 
                       + floor_val*exp(-pow((nw2 - 3.0),2.0)/gwidth)
                       + floor_val*exp(-pow((nw2 - 4.0),2.0)/gwidth);
         */

         return value1;
      }
      break;
      case MIRROR:
      {
         const double R = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);

         // Evaluate slightly off the axis: at R = 0 InterpBPolRZ skips the
         // 1/R and would return B_Z = dPsi/dR = 0 instead of its finite limit.
         const double r_min = 1e-4 * eqdsk_->GetRExtent();

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = std::max(R, r_min);
         xTokVec[1] = xyz_[1];

         double psiRZ = 0.0;
         psiRZ = eqdsk_->InterpPsiRZ(xTokVec);

         //double psiRZ_center = eqdsk_->GetPsiCenter();
         //double psiRZ_edge = eqdsk_->GetPsiBdry();
         //double norm_psi_ = fabs((psiRZ - psiRZ_center)/(psiRZ_center - psiRZ_edge));

         double value = 0.0;
         double floor_val = params[0];

         value = interp_field_->InterpDataR(psiRZ);
         if (value < floor_val){value = floor_val;}

         return value;
      }
      break;
      case WEST_DEN:
      {
         // For stix2d:
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         // For stix3d:
         if (dim_)
         {
            r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            z = xyz_[2];

            if (coords3d_)
            {
               r = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
               z = xyz_[1];
            }
         }

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = r; xTokVec[1] = z;

         double psiRZ = 0.0;
         psiRZ = eqdsk_->InterpPsiRZ(xTokVec);

         double psiRZ_center = eqdsk_->GetPsiCenter();
         double psiRZ_edge = eqdsk_->GetPsiBdry();

         double val = fabs((psiRZ - psiRZ_center)/(psiRZ_center - psiRZ_edge));

         double n_core       = params[0];
         double n_floor      = params[1];
         double psi_half_lfs = params[2];
         double delta_lfs    = params[3];
         double psi_half_hfs = params[4];
         double delta_hfs    = params[5];
         double k            = params[6];
         double r_axis       = params[7];
         double z_axis       = params[8];
         double z_xpt        = params[9];

         // Geometric poloidal angle (0 = LFS midplane, +-pi = HFS midplane)
         // and LFS->HFS blending weight:
         double theta = atan2(z - z_axis, r - r_axis);
         double w = pow(0.5 * (1.0 - cos(theta)), k);

         double psi_half = psi_half_lfs + (psi_half_hfs - psi_half_lfs) * w;
         double delta    = delta_lfs    + (delta_hfs    - delta_lfs)    * w;

         // Private-flux region (below the X-point, psiN < 1): mirror psiN
         // about the separatrix so the density decays away from it.
         double psi_eff = (z < z_xpt && val < 1.0) ? 2.0 - val : val;

         double arg = (psi_eff - psi_half) / delta;
         if (arg > 700.0) { return n_floor; } // avoid exp overflow

         return n_floor + (n_core - n_floor) / (1.0 + exp(arg));
      }
      break;
      case WEST_TE:
      {
         // For stix2d:
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         // For stix3d:
         if (dim_)
         {
            r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            z = xyz_[2];

            if (coords3d_)
            {
               r = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
               z = xyz_[1];
            }
         }

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = r; xTokVec[1] = z;

         double psiRZ = eqdsk_->InterpPsiRZ(xTokVec);
         double psiRZ_center = eqdsk_->GetPsiCenter();
         double psiRZ_edge = eqdsk_->GetPsiBdry();

         double val = fabs((psiRZ - psiRZ_center)/(psiRZ_center - psiRZ_edge));

         double T0      = params[0]; // on-axis Te           [eV]
         double Tsep    = params[1]; // separatrix Te        [eV]
         double alpha   = params[2]; // core shape exponent
         double beta    = params[3]; // core shape exponent
         double lam     = params[4]; // SOL e-folding width (in chosen coord)
         double use_rho = params[5]; // 0: x = psiN, 1: x = sqrt(psiN)
         double T_floor = params[6]; // minimum Te           [eV]
         double z_xpt   = params[7]; // X-point Z            [m]

         // Private-flux region (below the X-point, psiN < 1): mirror psiN
         // about the separatrix so Te decays away from it like the SOL.
         double psi_eff = (z < z_xpt && val < 1.0) ? 2.0 - val : val;
         double x = (use_rho != 0.0) ? sqrt(psi_eff) : psi_eff;

         double Te = 0.0;
         if (x <= 1.0)
         {
            Te = Tsep + (T0 - Tsep) * pow(1.0 - pow(x, alpha), beta);
         }
         else
         {
            double arg = (x - 1.0) / lam;
            Te = (arg > 700.0) ? 0.0 : Tsep * exp(-arg); // avoid underflow
         }

         return (Te < T_floor) ? T_floor : Te;
      }
      break;
      case SCATTERED_RZ:
      {
         // Same (r, z) selection as INTERP_VALUE
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         if (dim_)
         {
            r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            z = xyz_[2];

            if (coords3d_)
            {
               r = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
               z = xyz_[1];
            }
         }

         const int    k     = (int)params[0];
         const double p     = params[1];
         const double floor = params[2];

         const double value = scattered_->Eval(r, z, k, p);
         return (value < floor) ? floor : value;
      }
      break;
      default:
         return 0.0;
   }
}

BFieldProfile::BFieldProfile(Type type, const Vector & params, bool dim,
                           bool unit, CoordSystem sys, bool coords3d, G_EQDSK_Data *eqdsk)
   : VectorCoefficient(3), type_(type), p_(params),
     cyl_(sys == POLOIDAL), coords3d_(coords3d), dim_(dim), unit_(unit),
     eqdsk_(eqdsk), /*x3_(3),*/ xyz_(3), rz_(2)
{
   MFEM_VERIFY(params.Size() == np_[type],
               "Incorrect number of parameters, " << params.Size()
               << ", for profile of type: " << type << ".");

   MFEM_VERIFY(type != B_EQDSK_POLOIDAL || eqdsk,
               "BFieldProfile: Profile type B_EQDSK_POLOIDAL was chosen "
               "but the G_EQDSK_Data object is NULL.");

   xyz_ = 0.0;
   rz_  = 0.0;
}

void BFieldProfile::Eval(Vector &V, ElementTransformation &T,
                         const IntegrationPoint &ip)
{
   V.SetSize(3);
   //cout << "Entering BField Prof Eval" << endl;
   if (type_ != CONSTANT || cyl_)
   {
      // x3_ = 0.0;
      T.SetIntPoint(&ip);
      T.Transform(ip, xyz_);

      if (cyl_)
      {
         rz_[0] = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
         rz_[1] = xyz_[2];
      }
   }
   switch (type_)
   {
      case CONSTANT:
         if (!cyl_)
         {
            //double r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            //double phi = atan2(xyz_[2],xyz_[0]);
            if (unit_)
            {
               double bmag = sqrt( pow(p_[0], 2) + pow(p_[1], 2) + pow(p_[2], 2));

               V[0] = p_[0] / bmag;
               V[1] = p_[1] / bmag;
               V[2] = p_[2] / bmag;
            }
            else
            {
               V[0] = p_[0];
               V[1] = p_[1];
               V[2] = p_[2];
            }
         }
         else
         {

            double cosphi = xyz_[0] / rz_[0];
            double sinphi = xyz_[1] / rz_[0];

            if (unit_)
            {
               double bmag = sqrt(pow(p_[0], 2) + pow(rz_[0] * p_[1], 2) +
                                  pow(p_[2], 2));
               V[0] = (p_[0] * cosphi - rz_[0] * p_[1] * sinphi) / bmag;
               V[1] = (p_[0] * sinphi + rz_[0] * p_[1] * cosphi) / bmag;
               V[2] = p_[2] / bmag;
            }
            else
            {
               V[0] = p_[0] * cosphi - rz_[0] * p_[1] * sinphi;
               V[1] = p_[0] * sinphi + rz_[0] * p_[1] * cosphi;
               V[2] = p_[2];
            }
         }
         break;
      case B_P1:
      {
         MFEM_VERIFY(!cyl_, "BFieldProfile B_P1 does not yet support "
                     "cylindrical symmetry.")
         double bp_abs = p_[0];
         double a = p_[1];
         double b = p_[2];
         Vector x0(&p_[3], 3);
         double bz = p_[6];
         if (!cyl_)
         {
            xyz_ -= x0;
            double r = pow(xyz_[0] / a, 2) + pow(xyz_[1] / b, 2);
            double bp = bp_abs * sin(3 * sqrt(r));
            bz *= 1.0/(0.68 + xyz_[0]);
            double theta = atan2(xyz_[1], xyz_[0]);

            if (unit_)
            {
               double bmag = pow( pow(bp, 2) + pow(bz, 2), 0.5);
               V[0] = -bp * sin(theta) / bmag;
               V[1] = bp * cos(theta) / bmag;
               V[2] = bz / bmag;
            }
            else
            {
               V[0] = -bp * sin(theta);
               V[1] = bp * cos(theta);
               V[2] = bz;
            }
         }
      }
      break;
      case B_P2:
      {
         MFEM_VERIFY(!cyl_, "BFieldProfile B_P2 does not yet support "
                     "cylindrical symmetry.")
         double bp_val = p_[0];
         // double a = p_[1];
         // double b = p_[2];
         Vector x0(&p_[3], 3);

         if (!cyl_)
         {
            xyz_ -= x0;
            // double r = pow(x_[0] / a, 2) + pow(x_[1] / b, 2);
            double theta = atan2(xyz_[1], xyz_[0]);

            if (unit_)
            {
               double bmag = pow( pow(bp_val, 2), 0.5);
               V[0] = -bp_val * sin(theta) / bmag;
               V[1] = bp_val * cos(theta) / bmag;
               V[2] = 0 / bmag;
            }
            else
            {
               V[0] = -bp_val * sin(theta);
               V[1] = bp_val * cos(theta);
               V[2] = 0;
            }
         }
      }
      break;
      case B_P_KOHNO:
      {
         MFEM_VERIFY(!cyl_, "BFieldProfile B_P_KOHNO does not yet support "
                     "cylindrical symmetry.")
         double rmin = p_[0]; // Minor radius
         double rmaj = p_[1]; // Major radius
         double q0 = p_[2]; // Safety factor on magnetic axis
         double qa = p_[3]; // Edge safety factor
         Vector x0(&p_[4], 3); // Magnetic field axis
         double bz0 = p_[7]; // B toroidal

         if (!cyl_)
         {
            xyz_ -= x0;
            double rho = sqrt(pow(xyz_[0], 2) + pow(xyz_[1], 2));
            double coef = pow(rmin,2.0)/(qa-q0);
            double bp_coef = (coef*((2*(qa-q0)*rho))/(pow(rmin,2.0)*q0 + (qa-q0)*pow(rho,
                                                                                     2.0)));
            double theta = atan2(xyz_[1],xyz_[0]);

            if (unit_)
            {
               double bmag = sqrt( pow(bp_coef, 2) + pow(bz0,2));

               V[0] = -bp_coef * sin(theta) / bmag;
               V[1] = bp_coef * cos(theta) / bmag;
               V[2] = bz0 / bmag;
            }
            else
            {
               V[0] = -bp_coef * sin(theta);
               V[1] = bp_coef * cos(theta);
               V[2] = bz0;
            }
         }
      }
      break;
      case B_EQDSK_TOPDOWN:
      {
         // Step 0: Extract parameters
         double u0 = p_[0];
         double v0 = p_[1];
         double z0 = p_[2];
         double theta = M_PI * p_[3] / 180.0;
         double st = sin(theta);
         double ct = cos(theta);

         if (!cyl_)
         {
            // if ( xyz_[0] < 0.4){xyz_[0] = 0.4;}

            // Step 1: Compute coordinates in 3D the Tokamak geometry
            double x_tok = xyz_[0] - u0;
            double y_tok = (xyz_[1] - v0) * st;
            double z_tok = (xyz_[1] - v0) * ct + z0;
            double r_tok = sqrt(x_tok * x_tok + y_tok * y_tok);

            // Step 2: Interpolate B field in poloidal cross section
            double x_tok_data[2];
            Vector xTokVec(x_tok_data, 2);
            xTokVec[0] = r_tok; xTokVec[1] = z_tok;

            double b_pol_data[2];
            Vector b_pol(b_pol_data, 2); b_pol = 0.0;
            double b_tor = 0.0;

            eqdsk_->InterpBPolRZ(xTokVec, b_pol);
            b_tor = eqdsk_->InterpBTorRZ(xTokVec);

            // Step 3: Rotate B field from a poloidal cross section into
            //         the full Tokamak
            double b_tok_data[3];
            Vector b_tok(b_tok_data, 3);
            b_tok[0] = (b_pol[0] * x_tok - b_tor * y_tok) / r_tok;
            b_tok[1] = (b_pol[0] * y_tok + b_tor * x_tok) / r_tok;
            b_tok[2] = b_pol[1];

            // Step 4: Rotate B field into the slanted computational plane
            V[0] = b_tok[0];
            V[1] = b_tok[2] * ct + b_tok[1] * st;
            V[2] = b_tok[2] * st - b_tok[1] * ct;
         }
         else
         {
            MFEM_VERIFY(fabs(theta) < 1e-4,
                        "A slanted domain is incompatible with "
                        "cylindrical symmetry.");

            // Step 1: Compute coordinates in 3D the Tokamak geometry
            double x_tok = xyz_[0];
            double y_tok = xyz_[1];
            double z_tok = xyz_[2];
            double r_tok = rz_[0];

            // Step 2: Interpolate B field in poloidal cross section
            double x_tok_data[2];
            Vector xTokVec(x_tok_data, 2);
            xTokVec[0] = r_tok; xTokVec[1] = z_tok;

            double b_pol_data[2];
            Vector b_pol(b_pol_data, 2); b_pol = 0.0;
            double b_tor = 0.0;

            eqdsk_->InterpBPolRZ(xTokVec, b_pol);
            b_tor = eqdsk_->InterpBTorRZ(xTokVec);

            // Step 3: Rotate B field out of xz plane
            double cosphi = x_tok / r_tok;
            double sinphi = y_tok / r_tok;

            V[0] = b_pol[0] * cosphi - b_tor * sinphi;
            V[1] = b_pol[0] * sinphi + b_tor * cosphi;
            V[2] = b_pol[1];
         }

         if (unit_)
         {
            double vmag = sqrt(V * V);
            V /= vmag;
         }
      }
      break;
      case B_EQDSK_POLOIDAL:
      {
         //|B| = \sqrt(Fpol^2+d\Psi/dZ^2+d\Psi/dR^2)/R
         //where Fpol== R*Bphi , BR = - 1/R d\Psi/dZ, BZ = 1/R d\Psi/dR

         double b_pol_data[2];
         Vector b_pol(b_pol_data, 2); b_pol = 0.0;
         double b_tor = 0.0;
         double coros = p_[0];
         double fluxfactor = 1.0;

         if (!cyl_)
         {
            double x_tok_data[2];
            Vector xTokVec(x_tok_data, 2);
            xTokVec[0] = xyz_[0]; xTokVec[1] = xyz_[1];

            eqdsk_->InterpBPolRZ(xTokVec, b_pol);
            b_tor = eqdsk_->InterpBTorRZ(xTokVec);
            if (coros != 0) {fluxfactor = 2.0*M_PI;}

            V[0] = b_pol[0] / fluxfactor;
            V[1] = b_pol[1] / fluxfactor;
            V[2] = b_tor;

            if (dim_)
            {  
               Vector new_rz(2);
               new_rz[0] = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
               new_rz[1] = xyz_[2]; 

               if (coords3d_)
               {
                  new_rz[0] = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
                  new_rz[1] = xyz_[1]; 
               }     

               double cosphi = xyz_[0] / new_rz[0];
               double sinphi = xyz_[1] / new_rz[0];

               eqdsk_->InterpBPolRZ(new_rz, b_pol);
               b_tor = eqdsk_->InterpBTorRZ(new_rz);
               if (coros != 0) {fluxfactor = 2.0*M_PI;}
    
               /*
               V[0] = (b_pol[0] / fluxfactor); //* cosphi - b_tor * sinphi;
               V[1] = b_tor;
               V[2] = (b_pol[1] / fluxfactor); //* sinphi + b_tor * cosphi;    
               */  
               
               V[0] = (b_pol[0] / fluxfactor) * cosphi - b_tor * sinphi;
               V[1] = (b_pol[0] / fluxfactor) * sinphi + b_tor * cosphi;
               V[2] = (b_pol[1] / fluxfactor);
            }
         }
         else
         {
            double cosphi = xyz_[0] / rz_[0];
            double sinphi = xyz_[1] / rz_[0];

            eqdsk_->InterpBPolRZ(rz_, b_pol);
            b_tor = eqdsk_->InterpBTorRZ(rz_);
            if (coros != 0) {fluxfactor = 2.0*M_PI;}

            V[0] = (b_pol[0] / fluxfactor) * cosphi - b_tor * sinphi;
            V[1] = (b_pol[0] / fluxfactor) * sinphi + b_tor * cosphi;
            V[2] = (b_pol[1] / fluxfactor);
         }
         //V *= 4.4;

         if (unit_)
         {
            double vmag = sqrt(V * V);
            V /= vmag;
         }
      }
      break;
      case B_TOR:
      {
         // For stix2d:
         double r = cyl_ ? rz_[0] : xyz_[0];
         double z = cyl_ ? rz_[1] : xyz_[1];

         // For stix3d:
         if (dim_)
         {
            r = sqrt(xyz_[0] * xyz_[0] + xyz_[1] * xyz_[1]);
            z = xyz_[2];  

            if (coords3d_)
            {
               r = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);
               z = xyz_[1]; 
            }          
         }

         V[0] = (-p_[0]*xyz_[1])/pow(r,2.0);
         V[1] = (p_[0]*xyz_[0])/pow(r,2.0); 
         V[2] = 0.0;

         if (unit_)
         {
            double vmag = sqrt(V * V);
            V /= vmag;
         }
      }
      break;
      case B_WHAM:
      {
         double a = p_[0];
         double b = p_[1];
         if (!cyl_)
         {
            V[0] = a + b * pow(xyz_[0], 4);
            V[1] = -2.0 * b * xyz_[1] * pow(xyz_[0], 3);
            V[2] = 0.0;
         }
         else
         {
            double cosphi = xyz_[0] / rz_[0];
            double sinphi = xyz_[1] / rz_[0];

            double Vr = a + b * pow(rz_[0], 4);
            double Vz = -2.0 * b * rz_[1] * pow(rz_[0], 3);

            V[0] = Vr * cosphi;
            V[1] = Vr * sinphi;
            V[2] = Vz;
         }

         if (unit_)
         {
            double vmag = sqrt(V * V);
            V /= vmag;
         }

      }
      break;
      case B_R:
      {
         double r = xyz_[0];
         double z = xyz_[2]; 

         V[0] = (1.85*p_[0])/r;
         V[1] = (1.85*p_[1])/r; 
         V[2] = (1.85*p_[2])/r;

         double xpml = 2.2404;
         if (xyz_[0] <= 2.2404)
         {
            V[0] = (1.85*p_[0])/xpml; 
            V[1] = (1.85*p_[1])/xpml; 
            V[2] = (1.85*p_[2])/xpml; 
         }


         if (unit_)
         {
            double vmag = sqrt(V * V);
            V /= vmag;
         }
      }
      break;
      case B_MIR:
      {
         // EQDSK fields are given in cylindrical (R, phi, Z). The 3D mesh is
         // the (R, Z) section revolved about the y axis, so
         //    R = sqrt(x^2 + z^2),  Z = y,  x = R cos(phi),  z = -R sin(phi)
         //    R_hat   = ( x/R, 0,  z/R)
         //    Z_hat   = (   0, 1,    0)
         //    phi_hat = ( z/R, 0, -x/R)      (R_hat x phi_hat = Z_hat)
         // BR = -1/R dPsi/dZ,  BZ = 1/R dPsi/dR,  Bphi = Fpol/R
         double b_pol_data[2];
         Vector b_pol(b_pol_data, 2); b_pol = 0.0;
         double b_tor = 0.0;

         const double R = sqrt(xyz_[0] * xyz_[0] + xyz_[2] * xyz_[2]);

         // Evaluate slightly off the axis: at R = 0 InterpBPolRZ skips the
         // 1/R and would return B_Z = dPsi/dR = 0 instead of its finite limit.
         const double r_min = 1e-4 * eqdsk_->GetRExtent();

         double x_tok_data[2];
         Vector xTokVec(x_tok_data, 2);
         xTokVec[0] = std::max(R, r_min);
         xTokVec[1] = xyz_[1];

         eqdsk_->InterpBPolRZ(xTokVec, b_pol);   // (B_R, B_Z)
         b_tor = eqdsk_->InterpBTorRZ(xTokVec);  //  B_phi
         if (R < r_min) { b_tor = 0.0; }         // no B_phi on the axis

         // Unit vectors in the (x, z) plane (any direction works on the axis,
         // where B_R and B_phi vanish by symmetry)
         const double cx = (R > 0.0) ? xyz_[0] / R : 1.0;
         const double cz = (R > 0.0) ? xyz_[2] / R : 0.0;

         V[0] = b_pol[0] * cx + b_tor * cz;   // B_R R_hat + B_phi phi_hat
         V[1] = b_pol[1];                     // B_Z along y
         V[2] = b_pol[0] * cz - b_tor * cx;

         if (unit_)
         {
            double vmag = sqrt(V * V);
            if (vmag > 0.0) { V /= vmag; }
         }
      }
      break;
      default:
         if (!cyl_)
         {
            if (unit_)
            {
               V[0] = 0.0;
               V[1] = 0.0;
               V[2] = 1.0;
            }
            else
            {
               V[0] = 0.0;
               V[1] = 0.0;
               V[2] = 5.4;
            }
         }
         else
         {
            double cosphi = xyz_[0] / rz_[0];
            double sinphi = xyz_[1] / rz_[0];

            V[0] = -sinphi;
            V[1] =  cosphi;
            V[2] = 0.0;

            if (!unit_)
            {
               V *= 5.4;
            }
         }
   }
   //cout << "Leaving BField Prof Eval" << endl;
}

StixFrame::StixFrame(const ParGridFunction & B,
                     bool xdir, CoordSystem sys)
   : VectorCoefficient(3), B_(B), xdir_(xdir),
     cyl_(sys == POLOIDAL), xyz_(3), rz_(2), BUnitVec_(3)
{
   xyz_ = 0.0;
   rz_  = 0.0;
   BUnitVec_ = 0.0;
}

// Returns e_x / sqrt(2) (xdir = true) or e_y / sqrt(2) (xdir = false) of
// the same Stix frame used by the warm dielectric (x' = k_perp direction,
// y' = toroidal, see stix_to_lab), so that
//    E_+ = (E.e_x + i E.e_y)/sqrt(2)   left-hand,  couples to L (ions)
//    E_- = (E.e_x - i E.e_y)/sqrt(2)   right-hand, couples to R (electrons)
// for the exp(-i omega t) convention used here, with (e_x, e_y, b_hat)
// right-handed and orthonormal. (Previously the rotation used a
// position-dependent "zhat", which made e_x and e_y non-orthogonal and not
// perpendicular to b, flipped their handedness, and gave NaN on some planes.)
void StixFrame::Eval(Vector &V, ElementTransformation &T,
                     const IntegrationPoint &ip)
{
   V.SetSize(3); V = 0.0;

   B_.GetVectorValue(T.ElementNo, ip, BUnitVec_);
   const double bmag = BUnitVec_.Norml2();
   if (!(bmag > 0.0)) { return; }

   const double b[3] = { BUnitVec_[0] / bmag, BUnitVec_[1] / bmag,
                         (BUnitVec_.Size() > 2) ? BUnitVec_[2] / bmag : 0.0 };
   double a[3];
   stix_reference(T, ip, a);

   double ex[3], ey[3];
   StixPerpBasis(b, a, ex, ey);

   const double * e = xdir_ ? ex : ey;
   for (int i=0; i<3; i++) { V[i] = e[i] * M_SQRT1_2; }
}


} // namespace plasma

} // namespace mfem