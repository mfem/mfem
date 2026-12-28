#pragma once

#include "mfem.hpp"
#include <cmath>
#include <memory>

using namespace std;
using namespace mfem;

// Coefficients and the heat solver for the heat-conduction state-constraint
// drivers (DiffuMaxTemp*).  Their quantities of interest are in qoi.hpp.
// Do not include together with ElastStateConstraint.hpp (both define
// SIMPCoefficient).


// SIMP coefficient for thermal conductivity: k(rho~) = k_min + rho~^exponent (k_max - k_min).
class SIMPCoefficient : public Coefficient
{
protected:
   GridFunction *rho_filter;
   real_t k_min, k_max, exponent;

public:
   SIMPCoefficient(GridFunction *rho_filter_, real_t k_min_ = 1e-6,
                   real_t k_max_ = 1.0, real_t exponent_ = 3.0)
      : rho_filter(rho_filter_), k_min(k_min_), k_max(k_max_),
        exponent(exponent_) { }

   real_t Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      real_t val = std::max(real_t(0), std::min(real_t(1), rho_filter->GetValue(T, ip)));
      return k_min + std::pow(val, exponent) * (k_max - k_min);
   }
};

class SIMPGradCoefficient : public SIMPCoefficient
{
public:
   using SIMPCoefficient::SIMPCoefficient;   // inherits members + constructor

   real_t Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      real_t val = std::max(real_t(0), std::min(real_t(1), rho_filter->GetValue(T, ip)));
      return exponent * std::pow(val, exponent - 1.0) * (k_max - k_min);
   }
};

// SIMP conductivity with a solid conductivity that depends on the element
// attribute (several solid materials):
//    k(rho~) = k_min + rho~^p (k_max[attr] - k_min),   k_max[a-1] for attribute a
class PWSIMPCoefficient : public Coefficient
{
protected:
   GridFunction *rho_filter;
   real_t k_min, exponent;
   Vector k_max;                 // solid conductivity per element attribute

public:
   PWSIMPCoefficient(GridFunction *rho_filter_, real_t k_min_, const Vector &k_max_,
                     real_t exponent_ = 3.0)
      : rho_filter(rho_filter_), k_min(k_min_), exponent(exponent_), k_max(k_max_) { }

   real_t Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      real_t val = std::max(real_t(0), std::min(real_t(1), rho_filter->GetValue(T, ip)));
      return k_min + std::pow(val, exponent) * (k_max(T.Attribute - 1) - k_min);
   }
};

// d k / d rho~ for PWSIMPCoefficient (ignores the clamp of rho~ to [0,1])
class PWSIMPGradCoefficient : public PWSIMPCoefficient
{
public:
   using PWSIMPCoefficient::PWSIMPCoefficient;

   real_t Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      real_t val = std::max(real_t(0), std::min(real_t(1), rho_filter->GetValue(T, ip)));
      return exponent * std::pow(val, exponent - 1.0) * (k_max(T.Attribute - 1) - k_min);
   }
};

// grad T . grad lambda coefficient.  Multiply by k'(rho~) in the caller to get
// the adjoint sensitivity integrand  k'(rho~) grad T . grad lambda.
class GradTGradLambdaCoefficient : public Coefficient
{
protected:
   GridFunction *T, *lambda;
   Vector gradT, gradL;

public:
   GradTGradLambdaCoefficient(GridFunction *T_, GridFunction *lambda_)
      : T(T_), lambda(lambda_) { }

   real_t Eval(ElementTransformation &Trans, const IntegrationPoint &ip) override
   {
      T->GetGradient(Trans, gradT);
      lambda->GetGradient(Trans, gradL);
      return gradT * gradL;
   }
};

// Heat-flux magnitude |q| = k(rho~) |grad T|  (q = -k(rho~) grad T), for output.
class FluxNormCoefficient : public Coefficient
{
protected:
   GridFunction *T;
   Coefficient *kappa;        // k(rho~), e.g. SIMPCoefficient  (not owned)
   Vector gradT;

public:
   FluxNormCoefficient(GridFunction *T_, Coefficient &kappa_)
      : T(T_), kappa(&kappa_) { }

   real_t Eval(ElementTransformation &Trans, const IntegrationPoint &ip) override
   {
      T->GetGradient(Trans, gradT);
      return kappa->Eval(Trans, ip) * gradT.Norml2();
   }
};

// Heat diffusion solver: -div(k(rho~) grad T) = q,  T = T_a on each essential
// boundary attribute a (SetEssentialBC(a, T_a); constant per attribute).  K(rho~) is symmetric, so the adjoint uses the same
// matrix, AMG and PCG with homogeneous essential BC.
//
// Usage per design iteration:   Assemble();  FSolve();  [ASolve(rhs);]
// Solve() = Assemble() + FSolve()  (kept for existing drivers).
class DiffusionSolver
{
protected:
   ParFiniteElementSpace *fes;
   FiniteElementCollection *fec = nullptr;
   bool own_fes = true;
   Coefficient *kappa;        // SIMP conductivity k(rho~)   (not owned)
   Coefficient *q = nullptr;  // heat source                 (not owned)
   Coefficient *g = nullptr;  // prescribed boundary influx   (not owned)
   Array<int> flux_bdr;       // boundary marker of the influx
   Array<int> ess_bdr;        // essential boundary marker
   Array<int> ess_tdof_list;
   Vector ess_values;         // Dirichlet value per boundary attribute
   ParGridFunction T;         // forward solution
   ParGridFunction lambda;    // adjoint solution

   // Assembled system for the current design (rebuilt by Assemble()).
   std::unique_ptr<ParBilinearForm> a;
   std::unique_ptr<ParLinearForm> b;
   OperatorPtr A;
   Vector B, X;
   std::unique_ptr<HypreBoomerAMG> amg;
   std::unique_ptr<HyprePCG> pcg;

   void ClearSystem()
   {
      pcg.reset();  amg.reset();   // reference A, release first
      A.Clear();
      b.reset();  a.reset();       // a owns the HypreParMatrix behind A
   }

public:
   DiffusionSolver(ParMesh *pmesh, int order, Coefficient &kappa_)
      : kappa(&kappa_)
   {
      fec = new H1_FECollection(order, pmesh->Dimension());
      fes = new ParFiniteElementSpace(pmesh, fec);
      T.SetSpace(fes);       T = 0.0;
      lambda.SetSpace(fes);  lambda = 0.0;
      ess_bdr.SetSize(pmesh->bdr_attributes.Max());
      ess_bdr = 0;
      ess_values.SetSize(ess_bdr.Size());
      ess_values = 0.0;
   }

   // Use an externally owned (scalar H1) state space.
   DiffusionSolver(ParFiniteElementSpace &state_fes, Coefficient &kappa_)
      : fes(&state_fes), own_fes(false), kappa(&kappa_)
   {
      T.SetSpace(fes);       T = 0.0;
      lambda.SetSpace(fes);  lambda = 0.0;
      ess_bdr.SetSize(fes->GetParMesh()->bdr_attributes.Max());
      ess_bdr = 0;
      ess_values.SetSize(ess_bdr.Size());
      ess_values = 0.0;
   }

   ~DiffusionSolver()
   {
      ClearSystem();
      if (own_fes) { delete fes; delete fec; }
   }

   void SetEssentialBC(int attr, real_t value)
   {
      ess_bdr[attr-1] = 1;
      ess_values(attr-1) = value;
   }

   void SetHeatSource(Coefficient &q_) { q = &q_; }

   // Prescribed heat influx  -k ∇T·n = g  on boundary attribute attr (natural
   // BC, adds ∫ g v to the right-hand side; g > 0 is heat entering Ω).
   void SetBoundaryFlux(int attr, Coefficient &g_)
   {
      g = &g_;
      flux_bdr.SetSize(fes->GetParMesh()->bdr_attributes.Max());
      flux_bdr = 0;
      flux_bdr[attr-1] = 1;
   }

   // Assemble K(rho~) and q for the current design and set up AMG/PCG.
   void Assemble()
   {
      MFEM_VERIFY(q, "heat source not set");
      ClearSystem();
      fes->GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

      a.reset(new ParBilinearForm(fes));
      a->AddDomainIntegrator(new DiffusionIntegrator(*kappa));
      a->Assemble();

      b.reset(new ParLinearForm(fes));
      b->AddDomainIntegrator(new DomainLFIntegrator(*q));
      if (g) { b->AddBoundaryIntegrator(new BoundaryLFIntegrator(*g), flux_bdr); }
      b->Assemble();

      T = 0.0;
      PWConstCoefficient ess_cf(ess_values);
      T.ProjectBdrCoefficient(ess_cf, ess_bdr);
      a->FormLinearSystem(ess_tdof_list, T, *b, A, X, B);

      HypreParMatrix &Ah = *A.As<HypreParMatrix>();
      amg.reset(new HypreBoomerAMG(Ah));
      amg->SetPrintLevel(0);

      pcg.reset(new HyprePCG(Ah));
      pcg->SetTol(1e-12);
      pcg->SetMaxIter(2000);
      pcg->SetPrintLevel(0);
      pcg->SetPreconditioner(*amg);
   }

   // Forward solve:  K T = q,  T = T_a on the essential boundary attributes.
   void FSolve()
   {
      MFEM_VERIFY(pcg, "call Assemble() before FSolve()");
      pcg->Mult(B, X);
      a->RecoverFEMSolution(X, *b, T);
   }

   // Adjoint solve:  K lambda = rhs,  lambda = 0 on the essential boundary.
   // rhs is a true-dof vector on GetFESpace(); its essential entries are
   // ignored (set to zero).
   void ASolve(const Vector &rhs)
   {
      MFEM_VERIFY(pcg, "call Assemble() before ASolve()");
      MFEM_VERIFY(rhs.Size() == fes->GetTrueVSize(), "adjoint rhs size mismatch");
      Vector R(rhs), L(rhs.Size());
      R.SetSubVector(ess_tdof_list, 0.0);
      L = 0.0;
      pcg->Mult(R, L);
      lambda.SetFromTrueDofs(L);
   }

   // Assemble and solve  -div(k(rho~) grad T) = q  for the current design.
   void Solve() { Assemble(); FSolve(); }

   ParGridFunction& GetTemperature() { return T; }
   ParGridFunction& GetAdjoint() { return lambda; }
   ParFiniteElementSpace* GetFESpace() { return fes; }
   const Array<int>& GetEssentialTrueDofs() const { return ess_tdof_list; }
};
