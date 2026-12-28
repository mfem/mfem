#pragma once

// Quantities of interest for the state-constraint drivers in this folder.
// Sections: volume (shared), heat conduction (DiffuMaxTemp*), linear
// elasticity (ElastMaxDisp*).  VolumeResidual is copied from
// ../topopt_maxlen/qoi.hpp so this folder does not depend on topopt_maxlen.

#include "mfem.hpp"
#include "../QuantityOfInterest.hpp"
#include <cmath>
#include <limits>
#include <memory>

using namespace std;
using namespace mfem;

class VolumeResidual : public QuantityOfInterest
{
protected:
    MPI_Comm comm;
    ParFiniteElementSpace *fes;

    Coefficient *rho_design;        // density entering the volume, e.g. H_d(rho~)
    Coefficient *rho_design_grad;   // its derivative w.r.t. the field fes discretizes

    real_t domain_volume = 0.0;
    real_t Vstar = 0.0;

    Array<int> attr_marker;      // empty => integrate over the whole mesh
    bool       restricted = false;

    void AddIntegrator(ParLinearForm &lf, Coefficient *cf)
    {
        if (restricted)
        {
            lf.AddDomainIntegrator(new DomainLFIntegrator(*cf), attr_marker);
        }
        else
        {
            lf.AddDomainIntegrator(new DomainLFIntegrator(*cf));
        }
    }

public:
    // elem_marker (optional): 1-based element-attribute marker restricting every
    // integral (and hence Vstar) to the marked attributes.  Pass nullptr / an
    // empty array to integrate over the whole mesh.
    VolumeResidual(MPI_Comm comm_, ParFiniteElementSpace *fes_,
                   Coefficient *rho_design_, Coefficient *rho_design_grad_,
                   real_t vol_fraction, const Array<int> *elem_marker = nullptr)
    : comm(comm_), fes(fes_), rho_design(rho_design_),
      rho_design_grad(rho_design_grad_)
    {
        if (elem_marker && elem_marker->Size() > 0)
        {
            elem_marker->Copy(attr_marker);
            restricted = true;
        }

        ConstantCoefficient one_cf(1.0);

        ParLinearForm vol_form(fes);
        AddIntegrator(vol_form, &one_cf);
        vol_form.Assemble();
        std::unique_ptr<HypreParVector> vol_w(vol_form.ParallelAssemble());

        real_t loc = vol_w->Sum();
        MPI_Allreduce(&loc, &domain_volume, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
        Vstar = vol_fraction * domain_volume;
    }
    ~VolumeResidual() { }

    // G = ∫ rho_design / Vstar   (∫ over the marked attributes when restricted)
    real_t Eval() override
    {
        ParLinearForm lf(fes);
        AddIntegrator(lf, rho_design);
        lf.Assemble();
        std::unique_ptr<HypreParVector> v(lf.ParallelAssemble());   // ∫ rho_design

        real_t loc, val;
        loc = v->Sum();
        MPI_Allreduce(&loc, &val, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
        return val / Vstar;
    }

    // dG/drho~ = (rho_design'(rho~), phi_i) / Vstar
    void GetGrad(Vector &grad) override
    {
        ParLinearForm lf(fes);
        AddIntegrator(lf, rho_design_grad);
        lf.Assemble();
        std::unique_ptr<HypreParVector> v(lf.ParallelAssemble());

        grad = *v;
        grad /= Vstar;
    }
};


// ---------------------------------------------------------------------------
// Heat conduction (DiffuMaxTemp*): max-temperature constraints
// ---------------------------------------------------------------------------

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

// Max-flux slack residual, with the flux measured by the temperature gradient
// (scalar slack on its squared magnitude)
//     G = 1/(2s) Σ_q m_q W_q (w_q − α_q)²,     s = q_max⁴ |Ω_c|,
//     w_q = |∇T(x_q)|²
// at the points x_q of a QuadratureSpace qs, with α a slack QuadratureFunction
// on the same points, bounded 0 ≤ α ≤ q_max².  W_q = w_ip det J is the
// quadrature weight and m_q ∈ {0,1} restricts G to the constrained region Ω_c,
// |Ω_c| = Σ_q m_q W_q.  G → 0 gives |∇T(x_q)| ≤ q_max at every point of Ω_c.
//
// The slack lives on quadrature points because |∇T|² is discontinuous across
// elements: a slack in an H1 (or polynomial L2) space could not match it, so G
// could not be driven to zero.
//
// G is a sum over the points of qs, so with r_q = w_q − α_q the exact
// derivatives are
//     dG/dα_q  = −m_q W_q r_q / s
//     dG/dT_j  = Σ_q m_q W_q r_q 2 ∇T·∇φ_j / s          (adjoint load)
// G does not depend on ρ~ directly: dG/dρ~ is the adjoint term only.
class MaxFluxResidual : public QuantityOfInterest
{
protected:
    MPI_Comm comm;
    ParGridFunction *T;                // borrowed, live
    QuadratureSpace *qs;
    const QuadratureFunction *alpha;   // slack, borrowed, live
    const QuadratureFunction *mask;    // m_q ∈ {0,1}
    int dim;
    real_t omega_c = 0.0;              // |Ω_c|
    real_t scale;                      // s = q_max⁴ |Ω_c|

    // Cached at the quadrature points by Update().
    Vector W, w, r;                    // weight, |∇T|², w − α
    Vector gradT;                      // ∇T, dim values per point

    void ComputeWeights()
    {
        W.SetSize(qs->GetSize());
        for (int e = 0; e < qs->GetNE(); e++)
        {
            ElementTransformation *Tr = qs->GetTransformation(e);
            const IntegrationRule &ir = qs->GetIntRule(e);
            const int off = qs->Offset(e);
            for (int i = 0; i < ir.GetNPoints(); i++)
            {
                const IntegrationPoint &ip = ir.IntPoint(i);
                Tr->SetIntPoint(&ip);
                W(off + i) = ip.weight * Tr->Weight();
            }
        }
    }

    void Update()
    {
        const int N = qs->GetSize();
        w.SetSize(N);  r.SetSize(N);
        gradT.SetSize(dim * N);
        Vector g(dim);
        for (int e = 0; e < qs->GetNE(); e++)
        {
            ElementTransformation *Tr = qs->GetTransformation(e);
            const IntegrationRule &ir = qs->GetIntRule(e);
            const int off = qs->Offset(e);
            for (int i = 0; i < ir.GetNPoints(); i++)
            {
                const IntegrationPoint &ip = ir.IntPoint(i);
                Tr->SetIntPoint(&ip);
                const int q = off + i;

                T->GetGradient(*Tr, g);
                w(q) = g * g;                                   // |∇T|²
                r(q) = w(q) - (*alpha)(q);
                for (int d = 0; d < dim; d++) { gradT(q*dim + d) = g(d); }
            }
        }
    }

public:
    MaxFluxResidual(ParGridFunction &T_, QuadratureFunction &alpha_,
                    const QuadratureFunction &mask_, real_t q_max)
    : comm(T_.ParFESpace()->GetComm()), T(&T_),
      qs(dynamic_cast<QuadratureSpace*>(alpha_.GetSpace())), alpha(&alpha_),
      mask(&mask_), dim(T_.ParFESpace()->GetParMesh()->Dimension())
    {
        MFEM_VERIFY(qs, "alpha must live on a QuadratureSpace");
        MFEM_VERIFY(mask_.GetSpace() == alpha_.GetSpace(),
                    "alpha and mask must share a QuadratureSpace");
        MFEM_VERIFY(alpha_.GetVDim() == 1 && mask_.GetVDim() == 1,
                    "alpha and mask must be scalar QuadratureFunctions");

        ComputeWeights();
        real_t loc = 0.0;
        for (int q = 0; q < qs->GetSize(); q++) { loc += (*mask)(q) * W(q); }
        MPI_Allreduce(&loc, &omega_c, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
        MFEM_VERIFY(omega_c > 0.0, "constrained region Ω_c is empty");

        scale = q_max * q_max * q_max * q_max * omega_c;
    }

    // G = 1/(2s) Σ_q m_q W_q (w_q − α_q)²
    real_t Eval() override
    {
        Update();
        real_t loc = 0.0, val;
        for (int q = 0; q < qs->GetSize(); q++) { loc += (*mask)(q) * W(q) * r(q) * r(q); }
        MPI_Allreduce(&loc, &val, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
        return 0.5 * val / scale;
    }

    // dGdT:     true-dof vector on T's space (adjoint load, adjoint rhs = −dGdT)
    // dGdalpha: one value per quadrature point of qs
    void GetGrad(Vector &dGdT, Vector &dGdalpha) override
    {
        Update();
        ParFiniteElementSpace *fes = T->ParFESpace();
        Vector bL(fes->GetVSize());
        bL = 0.0;

        Array<int> vdofs;
        DenseMatrix dshape;
        Vector elvec, g(dim);
        for (int e = 0; e < qs->GetNE(); e++)
        {
            const FiniteElement *fe = fes->GetFE(e);
            const int nd = fe->GetDof();
            fes->GetElementVDofs(e, vdofs);
            dshape.SetSize(nd, dim);
            elvec.SetSize(nd);
            elvec = 0.0;

            ElementTransformation *Tr = qs->GetTransformation(e);
            const IntegrationRule &ir = qs->GetIntRule(e);
            const int off = qs->Offset(e);
            for (int i = 0; i < ir.GetNPoints(); i++)
            {
                const int q = off + i;
                if ((*mask)(q) == 0.0) { continue; }
                Tr->SetIntPoint(&ir.IntPoint(i));
                fe->CalcPhysDShape(*Tr, dshape);
                for (int d = 0; d < dim; d++) { g(d) = gradT(q*dim + d); }
                const real_t c = (*mask)(q) * W(q) * r(q) * 2.0 / scale;
                dshape.AddMult_a(c, g, elvec);
            }
            bL.AddElementVector(vdofs, elvec);
        }
        dGdT.SetSize(fes->GetTrueVSize());
        fes->GetProlongationMatrix()->MultTranspose(bL, dGdT);

        dGdalpha.SetSize(qs->GetSize());
        for (int q = 0; q < qs->GetSize(); q++)
        {
            dGdalpha(q) = -(*mask)(q) * W(q) * r(q) / scale;
        }
    }

    // w = |∇T|² at the quadrature points (valid after Eval() / GetGrad()).
    const Vector &FluxNorm2() const { return w; }

    // max_q |∇T(x_q)| over the points of Ω_c (global; valid after Eval() /
    // GetGrad()).
    real_t MaxFluxNorm()
    {
        real_t loc = 0.0, val;
        for (int q = 0; q < qs->GetSize(); q++)
        {
            if ((*mask)(q) != 0.0) { loc = std::max(loc, w(q)); }
        }
        MPI_Allreduce(&loc, &val, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX, comm);
        return std::sqrt(val);
    }

    real_t ConstrainedVolume() const { return omega_c; }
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

// ---------------------------------------------------------------------------
// Linear elasticity (ElastMaxDisp*): max-displacement constraint
// ---------------------------------------------------------------------------

// Nodal squared displacement magnitude
//     w_j = |u(x_j)|² = Σ_k u_{k,j}²
// as a true-dof vector on the scalar space that shares u's H1 collection.
// u's space must be byNODES, so its true dofs are [u_1 | … | u_d], each block
// laid out like the scalar space's true dofs:  u_{k,j} = u_tv[k*ms + j].
inline void NodalDispNorm2(const Vector &u_tv, int dim, Vector &w)
{
    MFEM_VERIFY(u_tv.Size() % dim == 0, "displacement size is not a multiple of dim");
    const int ms = u_tv.Size() / dim;
    w.SetSize(ms);
    w = 0.0;
    for (int k = 0; k < dim; k++)
    {
        for (int j = 0; j < ms; j++)
        {
            w[j] += u_tv[k*ms + j] * u_tv[k*ms + j];
        }
    }
}

// Density-weighted max-displacement slack residual
//     G = 1/(2s) ||w − α||²_{L2(Ω)},    s = u_max⁴ |Ω|,
//     w_j = χ(ρ~_j) |u(x_j)|²,    χ(ρ~) = clip(ρ~, 0, 1)^q,
// with α a slack field on the scalar space, bounded 0 ≤ α ≤ u_max².  G → 0
// gives χ(ρ~_j) |u(x_j)|² ≤ u_max² at every node: |u| ≤ u_max in solid
// (ρ~ = 1), no bound in void (ρ~ = 0).  q = 0 is the unweighted |u| ≤ u_max.
//
// ρ~ must be on a scalar H1 space with the same true-dof layout as α (same
// order, same mesh), so ρ~_j is the filtered density at node x_j.
//
// With r = w − α and g = M r / s (M the true-dof scalar mass matrix), the
// exact derivatives are
//     dG/dα        = −g
//     dG/du_{k,j}  = 2 χ(ρ~_j) u_{k,j} g_j
//     ∂G/∂ρ~_j     = χ'(ρ~_j) |u(x_j)|² g_j    (direct term; add to the adjoint
//                                               term before the backward filter)
//
// Usage: call Update() once after u, α and ρ~ change (i.e. after every
// elasticity solve); every other method reads the state cached by the last
// Update() and does not recompute it.
class MaxDispResidual : public QuantityOfInterest
{
protected:
    MPI_Comm comm;
    ParGridFunction *u, *alpha, *rho_filter;   // borrowed, live
    real_t q;                                  // weight exponent, χ = ρ~^q
    int dim;
    std::unique_ptr<HypreParMatrix> M;         // scalar mass matrix (true dofs)
    real_t scale;                              // s = u_max⁴ |Ω|
    Vector u_tv, rf_tv;                        // true dofs of u and ρ~
    Vector n2, chi, dchi;                      // |u|², χ(ρ~), χ'(ρ~) at the nodes
    Vector w, r, Mr;                           // w = χ |u|²,  r = w − α,  M r

    real_t GlobalMax(real_t loc) const
    {
        real_t glob;
        MPI_Allreduce(&loc, &glob, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX, comm);
        return glob;
    }

public:
    // Recompute |u|², χ(ρ~), χ'(ρ~), w, r = w − α and M r from the current
    // u, α, ρ~.  Collective (one parallel mat-vec).
    void Update()
    {
        u->GetTrueDofs(u_tv);
        NodalDispNorm2(u_tv, dim, n2);
        const int ms = n2.Size();

        rho_filter->GetTrueDofs(rf_tv);
        chi.SetSize(ms);  dchi.SetSize(ms);
        for (int j = 0; j < ms; j++)
        {
            const real_t t = rf_tv[j];
            if (q == 0.0)      { chi[j] = 1.0; dchi[j] = 0.0; }
            else if (t <= 0.0) { chi[j] = 0.0; dchi[j] = 0.0; }
            else if (t >= 1.0) { chi[j] = 1.0; dchi[j] = 0.0; }
            else
            {
                chi[j]  = std::pow(t, q);
                dchi[j] = q * std::pow(t, q - 1.0);
            }
        }

        Vector a_tv;
        alpha->GetTrueDofs(a_tv);
        w.SetSize(ms);
        for (int j = 0; j < ms; j++) { w[j] = chi[j] * n2[j]; }
        r = w;
        r -= a_tv;
        Mr.SetSize(ms);
        M->Mult(r, Mr);
    }

    MaxDispResidual(ParGridFunction &u_, ParGridFunction &alpha_, real_t u_max,
                    ParGridFunction *rho_filter_, real_t q_)
    : comm(u_.ParFESpace()->GetComm()), u(&u_), alpha(&alpha_),
      rho_filter(rho_filter_), q(q_), dim(u_.ParFESpace()->GetVDim())
    {
        ParFiniteElementSpace *ufes = u->ParFESpace();
        ParFiniteElementSpace *sfes = alpha->ParFESpace();
        ParFiniteElementSpace *rfes = rho_filter->ParFESpace();
        MFEM_VERIFY(u_max > 0.0, "u_max must be > 0");
        MFEM_VERIFY(q == 0.0 || q >= 1.0, "weight exponent must be 0 or >= 1");
        MFEM_VERIFY(ufes->GetOrdering() == Ordering::byNODES,
                    "displacement space must use Ordering::byNODES");
        MFEM_VERIFY(sfes->GetVDim() == 1 &&
                    ufes->GetTrueVSize() == dim * sfes->GetTrueVSize(),
                    "u and alpha must share one H1 collection");
        MFEM_VERIFY(rfes->GetVDim() == 1 &&
                    rfes->GetFE(0)->GetOrder() == sfes->GetFE(0)->GetOrder() &&
                    rfes->GetTrueVSize() == sfes->GetTrueVSize(),
                    "rho~ must share alpha's true-dof layout");

        ParBilinearForm m(sfes);
        m.AddDomainIntegrator(new MassIntegrator);
        m.Assemble();
        m.Finalize();
        M.reset(m.ParallelAssemble());

        ConstantCoefficient one(1.0);
        ParLinearForm vol(sfes);
        vol.AddDomainIntegrator(new DomainLFIntegrator(one));
        vol.Assemble();
        std::unique_ptr<HypreParVector> v(vol.ParallelAssemble());
        real_t loc = v->Sum(), domain_volume;
        MPI_Allreduce(&loc, &domain_volume, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);

        scale = std::pow(u_max, 4) * domain_volume;
    }

    // G = 1/(2s) (w − α)ᵀ M (w − α)
    real_t Eval() override
    {
        return 0.5 * InnerProduct(comm, r, Mr) / scale;
    }

    // dG/du (true dofs on u's space),  dG/dα (true dofs on α's space)
    void GetGrad(Vector &dGdu, Vector &dGdalpha) override
    {
        const int ms = w.Size();
        dGdu.SetSize(u_tv.Size());
        for (int k = 0; k < dim; k++)
        {
            for (int j = 0; j < ms; j++)
            {
                dGdu[k*ms + j] = 2.0 * chi[j] * u_tv[k*ms + j] * Mr[j] / scale;
            }
        }
        dGdalpha = Mr;
        dGdalpha /= -scale;
    }

    // direct term ∂G/∂ρ~ = χ'(ρ~) |u|² M r / s  (true dofs on ρ~'s space)
    void GetGradRhoFilter(Vector &dGdrf)
    {
        dGdrf.SetSize(w.Size());
        for (int j = 0; j < w.Size(); j++) { dGdrf[j] = dchi[j] * n2[j] * Mr[j] / scale; }
    }

    // w = χ |u|² at the nodes (true dofs on α's space)
    const Vector &GetWeightedNorm2() const { return w; }

    // max_j |u(x_j)| over all nodes (global)
    real_t MaxDisp() const
    {
        return std::sqrt(GlobalMax(n2.Size() > 0 ? n2.Max() : 0.0));
    }

    // max_j |u(x_j)| over the solid nodes ρ~_j >= threshold (global; 0 if none)
    real_t MaxSolidDisp(real_t threshold = 0.5) const
    {
        real_t loc = 0.0;
        for (int j = 0; j < n2.Size(); j++)
        {
            if (rf_tv[j] >= threshold) { loc = std::max(loc, n2[j]); }
        }
        return std::sqrt(GlobalMax(loc));
    }
};
