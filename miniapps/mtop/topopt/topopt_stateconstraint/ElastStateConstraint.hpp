#pragma once

// Coefficients for the elasticity state-constraint drivers (ElastMaxDisp*).
// SIMPCoefficient / SIMPGradCoefficient are copied from
// ../topopt_maxlen/ElastTopOpt.hpp so this folder does not depend on it.
// Do not include together with DiffuStateConstraint.hpp (it defines its own SIMP classes).

#include "mfem.hpp"
#include <cmath>

using namespace std;
using namespace mfem;

// SIMP coefficient: r(rho) = E_min + rho^exponent (E_max - E_min),  rho clipped to [0,1].
// The argument is either a grid function directly or any coefficient.
class SIMPCoefficient : public Coefficient
{
protected:
   GridFunctionCoefficient rho_gf_cf;
   Coefficient *rho_cf;
   real_t E_min, E_max, exponent;

public:
   SIMPCoefficient(GridFunction *rho_, real_t E_min_ = 1e-6,
                   real_t E_max_ = 1.0, real_t exponent_ = 3.0)
      : rho_gf_cf(rho_), rho_cf(&rho_gf_cf), E_min(E_min_), E_max(E_max_),
        exponent(exponent_) { }

   SIMPCoefficient(Coefficient &rho_, real_t E_min_ = 1e-6,
                   real_t E_max_ = 1.0, real_t exponent_ = 3.0)
      : rho_cf(&rho_), E_min(E_min_), E_max(E_max_), exponent(exponent_) { }

   real_t Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      real_t val = rho_cf->Eval(T, ip);
      val = std::max(real_t(0), std::min(real_t(1), val));
      return E_min + std::pow(val, exponent) * (E_max - E_min);
   }
};

// r'(rho) = exponent rho^(exponent-1) (E_max - E_min)
class SIMPGradCoefficient : public Coefficient
{
protected:
   GridFunctionCoefficient rho_gf_cf;
   Coefficient *rho_cf;
   real_t E_min, E_max, exponent;

public:
   SIMPGradCoefficient(GridFunction *rho_, real_t E_min_ = 1e-6,
                       real_t E_max_ = 1.0, real_t exponent_ = 3.0)
      : rho_gf_cf(rho_), rho_cf(&rho_gf_cf), E_min(E_min_), E_max(E_max_),
        exponent(exponent_) { }

   SIMPGradCoefficient(Coefficient &rho_, real_t E_min_ = 1e-6,
                       real_t E_max_ = 1.0, real_t exponent_ = 3.0)
      : rho_cf(&rho_), E_min(E_min_), E_max(E_max_), exponent(exponent_) { }

   real_t Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      real_t val = rho_cf->Eval(T, ip);
      val = std::max(real_t(0), std::min(real_t(1), val));
      return exponent * std::pow(val, exponent - 1.0) * (E_max - E_min);
   }
};

// Mixed strain energy density with the unit-modulus isotropic tensor C0:
//    ε(u) : C0 : ε(z) = λ0 div u div z + 2 μ0 ε(u) : ε(z),
//    λ0 = ν / ((1+ν)(1−2ν)),   μ0 = 1 / (2(1+ν)).
// Multiply by E'(rho~) in the caller to get the adjoint sensitivity integrand
// z^T (dK/drho~) u.  With z = u it is the strain energy density psi0(u).
class StrainCrossCoefficient : public Coefficient
{
protected:
   GridFunction *u, *z;
   real_t lambda0, mu0;
   DenseMatrix Gu, Gz;

public:
   StrainCrossCoefficient(GridFunction *u_, GridFunction *z_, real_t nu)
      : u(u_), z(z_),
        lambda0(nu / ((1.0 + nu) * (1.0 - 2.0 * nu))),
        mu0(1.0 / (2.0 * (1.0 + nu))) { }

   real_t GetLambda0() const { return lambda0; }
   real_t GetMu0() const { return mu0; }

   real_t Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      u->GetVectorGradient(T, Gu);
      z->GetVectorGradient(T, Gz);
      real_t ee = 0.0;
      for (int a = 0; a < Gu.Height(); a++)
      {
         for (int b = 0; b < Gu.Width(); b++)
         {
            ee += 0.25 * (Gu(a, b) + Gu(b, a)) * (Gz(a, b) + Gz(b, a));
         }
      }
      return lambda0 * Gu.Trace() * Gz.Trace() + 2.0 * mu0 * ee;
   }
};
