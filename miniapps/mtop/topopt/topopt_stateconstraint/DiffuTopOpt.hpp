#pragma once

#include "mfem.hpp"
#include <cmath>
#include <memory>
#include "../QuantityOfInterest.hpp"

using namespace std;
using namespace mfem;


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

// |grad T|^2 coefficient.  Multiply by k(rho~) in the caller to get dissipation.
class GradTNorm2Coefficient : public Coefficient
{
protected:
   GridFunction *T = nullptr;
   Vector gradT;

public:
   GradTNorm2Coefficient(GridFunction *T_) : T(T_)
   {
      MFEM_ASSERT(T, "temperature not set");
   }

   real_t Eval(ElementTransformation &Trans, const IntegrationPoint &ip) override
   {
      T->GetGradient(Trans, gradT);
      return gradT * gradT;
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

// Heat diffusion solver: -div(k(rho~) grad T) = q,  T = ess_value on the
// essential boundary.  K(rho~) is symmetric, so the adjoint uses the same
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
   Array<int> ess_bdr;        // essential boundary marker
   Array<int> ess_tdof_list;
   real_t ess_value = 0.0;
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
   }

   // Use an externally owned (scalar H1) state space.
   DiffusionSolver(ParFiniteElementSpace &state_fes, Coefficient &kappa_)
      : fes(&state_fes), own_fes(false), kappa(&kappa_)
   {
      T.SetSpace(fes);       T = 0.0;
      lambda.SetSpace(fes);  lambda = 0.0;
      ess_bdr.SetSize(fes->GetParMesh()->bdr_attributes.Max());
      ess_bdr = 0;
   }

   ~DiffusionSolver()
   {
      ClearSystem();
      if (own_fes) { delete fes; delete fec; }
   }

   void SetEssentialBC(int attr, real_t value)
   {
      ess_bdr[attr-1] = 1;
      ess_value = value;
   }

   void SetHeatSource(Coefficient &q_) { q = &q_; }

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
      b->Assemble();

      T = ess_value;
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

   // Forward solve:  K T = q,  T = ess_value on the essential boundary.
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

// Heat dissipation objective: J = ∫ k(rho~) |grad T|^2 dx
class HeatObjective : public QuantityOfInterest
{
protected:
   ParFiniteElementSpace *fes;
   MPI_Comm comm;
   Coefficient &integrand;   // caller owns; should evaluate k(rho~)|grad T|^2

public:
   HeatObjective(MPI_Comm comm_, ParFiniteElementSpace *fes_, Coefficient &integrand_)
      : fes(fes_), comm(comm_), integrand(integrand_) { }

   real_t Eval() override
   {
      ParLinearForm lf(fes);
      lf.AddDomainIntegrator(new DomainLFIntegrator(integrand));
      lf.Assemble();
      std::unique_ptr<HypreParVector> v(lf.ParallelAssemble());

      real_t loc, val;
      loc = v->Sum();
      MPI_Allreduce(&loc, &val, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
      return val;
   }
};

// Max-temperature slack residual
//     G = 1/(2s) ||T - α||²_{L2(Ω)},    s = T_max² |Ω|,
// with α a slack field in the temperature space, bounded 0 ≤ α ≤ T_max.
// Uses the assembled true-dof mass matrix M, so  G = 1/(2s) rᵀ M r  with
// r = T − α, and the gradients below are its exact derivatives.
class MaxTempResidual : public QuantityOfInterest
{
protected:
    MPI_Comm comm;
    ParFiniteElementSpace *fes;     // temperature space (T and α)
    ParGridFunction *T, *alpha;     // borrowed, live
    std::unique_ptr<HypreParMatrix> M;
    real_t scale;                   // s = T_max² |Ω|
    Vector r, Mr;                   // r = T − α (true dofs),  M r

    void Update()
    {
        Vector a_tv;
        T->GetTrueDofs(r);
        alpha->GetTrueDofs(a_tv);
        r -= a_tv;
        Mr.SetSize(r.Size());
        M->Mult(r, Mr);
    }

public:
    MaxTempResidual(ParGridFunction &T_, ParGridFunction &alpha_, real_t T_max)
    : comm(T_.ParFESpace()->GetComm()), fes(T_.ParFESpace()),
      T(&T_), alpha(&alpha_)
    {
        MFEM_VERIFY(alpha_.ParFESpace() == fes, "T and alpha must share a space");

        ParBilinearForm m(fes);
        m.AddDomainIntegrator(new MassIntegrator);
        m.Assemble();
        m.Finalize();
        M.reset(m.ParallelAssemble());

        ConstantCoefficient one(1.0);
        ParLinearForm vol(fes);
        vol.AddDomainIntegrator(new DomainLFIntegrator(one));
        vol.Assemble();
        std::unique_ptr<HypreParVector> v(vol.ParallelAssemble());
        real_t loc = v->Sum(), domain_volume;
        MPI_Allreduce(&loc, &domain_volume, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);

        scale = T_max * T_max * domain_volume;
    }

    // G = 1/(2s) (T − α)ᵀ M (T − α)
    real_t Eval() override
    {
        Update();
        return 0.5 * InnerProduct(comm, r, Mr) / scale;
    }

    // dG/dT = M (T − α)/s,   dG/dα = −M (T − α)/s   (true-dof vectors)
    void GetGrad(Vector &dGdT, Vector &dGdalpha) override
    {
        Update();
        dGdT = Mr;
        dGdT /= scale;
        dGdalpha = dGdT;
        dGdalpha.Neg();
    }
};

// p-norm of the temperature (volume-averaged):
//
//    P(T) = ( 1/|Ω| ∫ |T|^p dx )^{1/p}            P ≤ max|T|,   P → max|T| as p → ∞
//    dP/dT_i = P^{1−p} / |Ω| ∫ |T|^{p−1} sgn(T) φ_i dx
//
// Evaluated with a fixed scale s > 0 (the driver passes s = T_max), which is
// algebraically identical but keeps every power O(1) instead of O(T^p):
//    P       = s ( 1/|Ω| ∫ |T/s|^p dx )^{1/p}
//    dP/dT_i = (P/s)^{1−p} / |Ω| ∫ |T/s|^{p−1} sgn(T) φ_i dx
//
// T ≥ 0 by the maximum principle (q ≥ 0, T = 0 on the sink); |T| only guards
// against small high-order undershoots.  |T|^p is a polynomial of degree
// p * fe_order on each element.  By default (ir_order = 0) both the value and
// the gradient use a rule of order ceil(p) * fe_order (exact on affine elements),
// updated when p changes.  ir_order > 0 fixes the rule for all p: cost then no
// longer grows with p, and P is the discrete aggregate over that fixed point set
// (exact only for p * fe_order <= ir_order); value and gradient stay consistent.
class TemperaturePNorm : public QuantityOfInterest
{
protected:
   ParGridFunction &T;
   ParFiniteElementSpace *fes;
   MPI_Comm comm;
   real_t p;
   real_t s;                       // scale, P is evaluated through T/s
   int ir_order;
   bool auto_ir_order;             // ir_order follows ceil(p) * fe_order
   real_t domain_volume;

   // |T/s|^q sgn(T)^signed  at a quadrature point
   class PowCoefficient : public Coefficient
   {
      GridFunction &T;
      real_t q, s;
      bool signed_;
   public:
      PowCoefficient(GridFunction &T_, real_t q_, real_t s_, bool signed__)
         : T(T_), q(q_), s(s_), signed_(signed__) { }
      real_t Eval(ElementTransformation &Tr, const IntegrationPoint &ip) override
      {
         const real_t t = T.GetValue(Tr, ip) / s;
         const real_t v = std::pow(std::abs(t), q);
         return (signed_ && t < 0.0) ? -v : v;
      }
   };

   const IntegrationRule &GetRule(int e) const
   {
      return IntRules.Get(fes->GetFE(e)->GetGeomType(), ir_order);
   }

   // global  ∫ |T/s|^p dx
   real_t IntegratePow()
   {
      PowCoefficient Tp(T, p, s, false);
      real_t loc = 0.0;
      for (int e = 0; e < fes->GetNE(); e++)
      {
         ElementTransformation *Tr = fes->GetElementTransformation(e);
         const IntegrationRule &ir = GetRule(e);
         for (int k = 0; k < ir.GetNPoints(); k++)
         {
            const IntegrationPoint &ip = ir.IntPoint(k);
            Tr->SetIntPoint(&ip);
            loc += ip.weight * Tr->Weight() * Tp.Eval(*Tr, ip);
         }
      }
      real_t glob;
      MPI_Allreduce(&loc, &glob, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
      return glob;
   }

public:
   TemperaturePNorm(ParGridFunction &T_, real_t p_, real_t scale = 1.0, int ir_order_ = 0)
      : T(T_), fes(T_.ParFESpace()), comm(T_.ParFESpace()->GetComm()), p(p_), s(scale)
   {
      MFEM_VERIFY(p >= 1.0, "p-norm exponent must be >= 1");
      MFEM_VERIFY(s > 0.0, "p-norm scale must be > 0");
      auto_ir_order = (ir_order_ <= 0);
      ir_order = auto_ir_order ? (int)std::ceil(p) * fes->GetMaxElementOrder()
                               : ir_order_;

      ConstantCoefficient one(1.0);
      ParLinearForm vol(fes);
      vol.AddDomainIntegrator(new DomainLFIntegrator(one));
      vol.Assemble();
      ParGridFunction ones(fes);  ones = 1.0;
      domain_volume = vol(ones);   // ParLinearForm::operator() is global
   }

   // P(T) for the current T
   real_t Eval() override
   {
      return s * std::pow(IntegratePow() / domain_volume, 1.0 / p);
   }

   // dP/dT as a true-dof vector on T's space
   void GetGrad(Vector &dPdT) override
   {
      const real_t P = Eval();
      PowCoefficient Tp1(T, p - 1.0, s, true);

      ParLinearForm lf(fes);
      // a single rule for all elements (one element type in this mesh)
      lf.AddDomainIntegrator(new DomainLFIntegrator(Tp1, &GetRule(0)));
      lf.Assemble();
      std::unique_ptr<HypreParVector> v(lf.ParallelAssemble());

      dPdT.SetSize(fes->GetTrueVSize());
      dPdT = *v;
      dPdT *= (P > 0.0) ? std::pow(P / s, 1.0 - p) / domain_volume : 0.0;
   }

   real_t GetDomainVolume() const { return domain_volume; }
   int GetIntRuleOrder() const { return ir_order; }
   real_t GetExponent() const { return p; }

   // change p (continuation); the default rule order follows ceil(p) * fe_order
   void SetExponent(real_t p_)
   {
      MFEM_VERIFY(p_ >= 1.0, "p-norm exponent must be >= 1");
      p = p_;
      if (auto_ir_order) { ir_order = (int)std::ceil(p) * fes->GetMaxElementOrder(); }
   }
};

// Kreisselmeier–Steinhauser (KS) aggregate of the temperature (volume-averaged):
//
//    KS(T) = T* + 1/β ln( 1/|Ω| ∫ exp(β (T − T*)) dx ),     β = β̂ / T_max
//    dKS/dT_i = ∫ w φ_i dx,   w = exp(β (T − T*)) / ∫ exp(β (T − T*)) dx
//
// KS ≤ ess sup T and KS → ess sup T as β → ∞ (log-mean-exp, so it
// underestimates the max, like the averaged p-norm).  β̂ is dimensionless: the
// relative gap (max T − KS)/T_max scales like 1/β̂.  The shift T* (global max of
// the true-dof values of T) cancels exactly; it only keeps exp() from
// overflowing.  exp() is not a polynomial, so no rule is exact; by default
// (ir_order = 0) a rule of order 4 * fe_order is used, ir_order > 0 sets it.
// The rule does not depend on β̂.  SetBeta() changes β̂ (continuation).
class TemperatureKS : public QuantityOfInterest
{
protected:
   ParGridFunction &T;
   ParFiniteElementSpace *fes;
   MPI_Comm comm;
   real_t beta;                    // dimensional, β = β̂ / T_max
   real_t T_max;
   int ir_order;                   // default 4 * fe_order
   real_t domain_volume;

   // exp(β (T − T*)) at a quadrature point
   class ExpCoefficient : public Coefficient
   {
      GridFunction &T;
      real_t beta, shift;
   public:
      ExpCoefficient(GridFunction &T_, real_t beta_, real_t shift_)
         : T(T_), beta(beta_), shift(shift_) { }
      real_t Eval(ElementTransformation &Tr, const IntegrationPoint &ip) override
      {
         return std::exp(beta * (T.GetValue(Tr, ip) - shift));
      }
   };

   const IntegrationRule &GetRule(int e) const
   {
      return IntRules.Get(fes->GetFE(e)->GetGeomType(), ir_order);
   }

   // T* = global max of the true-dof values of T
   real_t Shift() const
   {
      Vector T_tv;
      T.GetTrueDofs(T_tv);
      real_t loc = T_tv.Max(), glob;
      MPI_Allreduce(&loc, &glob, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX, comm);
      return glob;
   }

   // global  ∫ exp(β (T − T*)) dx
   real_t IntegrateExp(real_t shift)
   {
      ExpCoefficient E(T, beta, shift);
      real_t loc = 0.0;
      for (int e = 0; e < fes->GetNE(); e++)
      {
         ElementTransformation *Tr = fes->GetElementTransformation(e);
         const IntegrationRule &ir = GetRule(e);
         for (int k = 0; k < ir.GetNPoints(); k++)
         {
            const IntegrationPoint &ip = ir.IntPoint(k);
            Tr->SetIntPoint(&ip);
            loc += ip.weight * Tr->Weight() * E.Eval(*Tr, ip);
         }
      }
      real_t glob;
      MPI_Allreduce(&loc, &glob, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
      return glob;
   }

public:
   TemperatureKS(ParGridFunction &T_, real_t beta_hat, real_t T_max_, int ir_order_ = 0)
      : T(T_), fes(T_.ParFESpace()), comm(T_.ParFESpace()->GetComm()),
        beta(beta_hat / T_max_), T_max(T_max_)
   {
      MFEM_VERIFY(beta_hat > 0.0 && T_max > 0.0, "KS needs beta > 0 and T_max > 0");
      ir_order = (ir_order_ > 0) ? ir_order_ : 4 * fes->GetMaxElementOrder();

      ConstantCoefficient one(1.0);
      ParLinearForm vol(fes);
      vol.AddDomainIntegrator(new DomainLFIntegrator(one));
      vol.Assemble();
      ParGridFunction ones(fes);  ones = 1.0;
      domain_volume = vol(ones);   // ParLinearForm::operator() is global
   }

   // KS(T) for the current T
   real_t Eval() override
   {
      const real_t shift = Shift();
      return shift + std::log(IntegrateExp(shift) / domain_volume) / beta;
   }

   // dKS/dT as a true-dof vector on T's space
   void GetGrad(Vector &dKSdT) override
   {
      const real_t shift = Shift();
      const real_t Z = IntegrateExp(shift);
      ExpCoefficient E(T, beta, shift);

      ParLinearForm lf(fes);
      // a single rule for all elements (one element type in this mesh)
      lf.AddDomainIntegrator(new DomainLFIntegrator(E, &GetRule(0)));
      lf.Assemble();
      std::unique_ptr<HypreParVector> v(lf.ParallelAssemble());

      dKSdT.SetSize(fes->GetTrueVSize());
      dKSdT = *v;
      dKSdT /= Z;
   }

   real_t GetDomainVolume() const { return domain_volume; }
   int GetIntRuleOrder() const { return ir_order; }
   real_t GetBetaHat() const { return beta * T_max; }

   // change β̂ (continuation)
   void SetBeta(real_t beta_hat)
   {
      MFEM_VERIFY(beta_hat > 0.0, "KS needs beta > 0");
      beta = beta_hat / T_max;
   }
};
