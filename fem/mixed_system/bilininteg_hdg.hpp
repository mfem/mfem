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

#ifndef MFEM_BILININTEG_HDG
#define MFEM_BILININTEG_HDG

#include "../bilininteg.hpp"
#include <cmath>
#include <limits>

namespace mfem
{

/** @brief The normal velocity $u \cdot n$ at a face point, as every HDG
    integrator in this file forms it, with a value that is zero in exact
    arithmetic returned as exactly zero.

    @a un is `vu * nor`, computed by the caller as before, so every value that
    is not snapped is bit-for-bit what it was. It is replaced by 0 when
    $|u \cdot n| \le 64\,\epsilon\,|u|\,|n|$: a velocity within about 1e-14
    radians of the face's tangent plane, which no discretisation can tell from
    a tangential one.

    **Why it matters.** A face whose only potential integrator is a convection
    term and which carries no flux constraint -- a characteristic wall, where
    the velocity is tangential -- has trace rows that are empty in exact
    arithmetic. The trace matrix then gives them a unit diagonal
    (HDGTraceDiagIdentity(), SparseMatrix::SetDiagIdentity()), and that test
    is EXACT: one stored entry, below 1e-16. In floating point the normal comes
    from the face Jacobian, so `vu * nor` is a few ulp of $|u||n|$ rather than 0
    (measured: up to 4.8 epsilon on a rotated rectangle), every
    `if (w != 0.0)` admits it, the rows fill with entries of 1e-18, and the
    trace matrix is singular. Whether a given face computes exactly 0 depends
    on the arithmetic path -- gffp's prism mesh gave exact zeros under MKL's
    default code path and 1e-17 under `MKL_CBWR=COMPATIBLE`, through `dgemm`
    in the Jacobian when MFEM_USE_LAPACK is set -- and UMFPack factors the
    singular matrix with a warning only, returning NaN in those dofs, which
    the recovery then spreads into the potential.

    The norms are scaled by their largest component, so velocities and faces
    far below 1 (gffp runs diffusivities to 1e-200) neither underflow into a
    false zero nor change the test. */
inline real_t HDGSnapNormalVelocity(real_t un, const Vector &vu,
                                    const Vector &nor)
{
   if (un == 0.0) { return un; }
   const auto scaled_norm = [](const Vector &x)
   {
      real_t m = 0.0;
      for (int i = 0; i < x.Size(); i++) { m = std::max(m, std::fabs(x(i))); }
      if (m == 0.0) { return m; }
      real_t s = 0.0;
      for (int i = 0; i < x.Size(); i++) { s += (x(i) / m) * (x(i) / m); }
      return m * std::sqrt(s);
   };
   const real_t tol = 64 * std::numeric_limits<real_t>::epsilon();
   // Compare |un| / |vu| against tol |nor|, so that neither product of two
   // small norms is formed.
   const real_t nv = scaled_norm(vu);
   if (nv == 0.0) { return 0.0; }
   return (std::fabs(un) / nv <= tol * scaled_norm(nor)) ? real_t(0.0) : un;
}

/** Integrator for the DG form:
    $$
      \alpha \langle (u \cdot n) \{v\},[w] \rangle,
    $$
    where $v$ and $w$ are the trial and test variables, respectively, and $\rho$/$u$ are
    given scalar/vector coefficients. $\{v\}$ represents the average value of $v$ on
    the face and $[v]$ is the jump such that $\{v\}=(v_++v_-)/2$ and $[v]=(v_+-v_-)$ for the
    face with $+$ and $-$ sides. For boundary elements, $v_-=0$. The vector coefficient,
    $u$, is assumed to be continuous across the faces and when given the scalar coefficient.

    The corresponding HDG stabilization is then
    $$\begin{align}
        \langle \{\tau\} v_\pm, w_\pm \rangle, & -\langle \tau_\mp \lambda,          w_\pm \rangle,\\
        \langle \{\tau\} v_\pm, \mu   \rangle, & -\langle (\tau_+ + \tau_-) \lambda, \mu   \rangle,
    \end{align}$$
    where $\tau_\pm = |\alpha (u \cdot n)| \pm \alpha (u \cdot n)$
    and $\lambda$, $\mu$ are the trial and test trace functions, respectively.

    On a boundary face, where only the $+$ side exists and $n$ is the outward
    normal, the trace-trace term is halved to $\langle \{\tau\} \lambda, \mu
    \rangle$. The element row is then the consistent one-sided flux,
    $\alpha (u \cdot n) \lambda + |\alpha (u \cdot n)| (u - \lambda)$, but the
    trace row is $|\alpha (u \cdot n)| (u - \lambda)$, with no convective flux
    in it on either sign of $u \cdot n$. A flux datum imposed through the trace
    row (a linear form on the trace space, as in miniapps/hdg/convdiff)
    therefore converges to the DIFFUSIVE normal flux on every boundary face,
    inflow and outflow alike. HDGConvectionUpwindedIntegrator differs here: what
    a datum means there depends on the sign of $u \cdot n$.
    */
class HDGConvectionCenteredIntegrator : public DGTraceIntegrator
{
#ifndef MFEM_THREAD_SAFE
   Vector tr_shape, shape1, shape2;
#endif

public:
   HDGConvectionCenteredIntegrator(VectorCoefficient &u_, real_t a = 1.)
      : DGTraceIntegrator(u_, a, 0.) { }

   void AssembleHDGFaceMatrix(const FiniteElement &trace_el,
                              const FiniteElement &el1,
                              const FiniteElement &el2,
                              FaceElementTransformations &Trans,
                              DenseMatrix &elmat) override;

   void AssembleHDGFaceMatrix(int side, const FiniteElement &trace_el,
                              const FiniteElement &el,
                              FaceElementTransformations &Trans,
                              DenseMatrix &elmat) override;

   void AssembleHDGFaceVector(int type,
                              const FiniteElement &trace_face_fe,
                              const FiniteElement &fe,
                              FaceElementTransformations &Tr,
                              const Vector &trfun, const Vector &elfun,
                              Vector &elvect) override;
};

/** Integrator for the DG form:
    $$
      \alpha \langle (u \cdot n) \{v\},[w] \rangle + \beta \langle |u \cdot n| [v],[w] \rangle,
    $$
    where $v$ and $w$ are the trial and test variables, respectively, and $\rho$/$u$ are
    given scalar/vector coefficients. $\{v\}$ represents the average value of $v$ on
    the face and $[v]$ is the jump such that $\{v\}=(v_++v_-)/2$ and $[v]=(v_+-v_-)$ for the
    face with $+$ and $-$ sides. For boundary elements, $v_-=0$. The vector coefficient,
    $u$, is assumed to be continuous across the faces and when given the scalar coefficient.

    The corresponding HDG stabilization is then
    $$\begin{align}
        \langle \tau_\pm v_\pm, w_\pm \rangle, & -\langle \tau_\mp \lambda,          w_\pm \rangle,\\
        \langle \tau_\pm v_\pm, \mu   \rangle, & -\langle (\tau_+ + \tau_-) \lambda, \mu   \rangle,
    \end{align}$$
    where $\tau_\pm = (\beta |u \cdot n| \pm 1/2 \alpha (u \cdot n))$
    and $\lambda$, $\mu$ are the trial and test trace functions, respectively.

    On a boundary face, where only the $+$ side exists and $n$ is the outward
    normal, the element row is the consistent one-sided flux,
    $\tau_+ u - \tau_- \lambda = \alpha (u \cdot n) \lambda + \tau_+ (u -
    \lambda)$, but the trace row is $\tau_+ u - (\tau_+ + \tau_-) \lambda =
    \tau_+ (u - \lambda) - \tau_- \lambda$, short of the consistent row by
    $\tau_+ \lambda$. A flux datum imposed through the trace row (a linear form
    on the trace space, as in miniapps/hdg/convdiff) therefore means different
    things on the two kinds of face. With the default $\beta = \alpha/2$,
    $\tau_+ = 0$ on inflow ($u \cdot n < 0$) and $\tau_- = 0$ on outflow, so as
    $u - \lambda \to 0$ the datum converges to
    - on an INFLOW face, the TOTAL (diffusive plus convective) normal flux,
      since the trace row's convective part is $\alpha (u \cdot n) \lambda$;
    - on an OUTFLOW face, the DIFFUSIVE normal flux alone (Danckwerts' outflow
      condition), since the trace row's convective part vanishes.

    With $\beta \neq \alpha/2$ the trace row's convective part is
    $-\tau_- \lambda$ on both kinds of face, which is neither. A homogeneous
    natural condition on an outflow face is thus a zero diffusive flux, which is
    what convdiff's "Neumann BC must be applied only for the heat flux" refers
    to. A total-flux datum on an outflow face is not imposed. On convdiff's
    problem 2 with the solution shifted by a constant, it gives an $O(1)$ error
    that does not decrease under refinement. Adding $\langle \tau_+ \lambda, \mu
    \rangle$ to those faces' trace-trace block (a boundary face integrator
    beside this one, with the same $\alpha$ and $\beta$) imposes it, and
    recovers the diffusive-datum arm's errors to three digits at orders 1 and 2.
    That condition is exponentially ill-conditioned in the Peclet number,
    though: in 1-D, $-\kappa T'' + c T' = 0$, $T(0) = 0$, with total flux $g$
    at the outflow end, gives $T = -(g/c)(e^{c x/\kappa} - 1)$. At
    $\kappa = 0.01$ on that problem, no mesh up to 256 x 256 converged.
    */
class HDGConvectionUpwindedIntegrator : public DGTraceIntegrator
{
#ifndef MFEM_THREAD_SAFE
   Vector tr_shape, shape1, shape2;
#endif

public:
   /// Construct integrator with $\beta = \alpha/2$.
   HDGConvectionUpwindedIntegrator(VectorCoefficient &u_, real_t a = 1.)
      : DGTraceIntegrator(u_, a) { }

   HDGConvectionUpwindedIntegrator(VectorCoefficient &u_, real_t a, real_t b)
      : DGTraceIntegrator(u_, a, b) { }

   void AssembleHDGFaceMatrix(const FiniteElement &trace_el,
                              const FiniteElement &el1,
                              const FiniteElement &el2,
                              FaceElementTransformations &Trans,
                              DenseMatrix &elmat) override;

   void AssembleHDGFaceMatrix(int side, const FiniteElement &trace_el,
                              const FiniteElement &el,
                              FaceElementTransformations &Trans,
                              DenseMatrix &elmat) override;

   void AssembleHDGFaceVector(int type,
                              const FiniteElement &trace_face_fe,
                              const FiniteElement &fe,
                              FaceElementTransformations &Tr,
                              const Vector &trfun, const Vector &elfun,
                              Vector &elvect) override;
};

/** @brief Stabilization function of the HDG numerical flux,
    $$
       \hat q_h + \hat F_h = q_h + F(\hat u_h)
                            + s(u_h, \hat u_h)(u_h - \hat u_h) n .
    $$

    This is Eq. (5) of Nguyen, Peraire and Cockburn, J. Comput. Phys. 228
    (2009) 8841-8855, in which $s$ is a function of the potential and of its
    own trace rather than a coefficient. Their section 2.4 splits it as
    $s = s_{diff} + s_{conv}(u_h, \hat u_h)$ with $s_{diff} = \kappa/\ell$
    constant, and for a linear flux the positivity bound of their Eq. (7)
    reduces $s_{conv}$ to a constant as well -- which is exactly the
    stabilization HDGDiffusionIntegrator and HDGConvectionUpwindedIntegrator
    already apply. The constant case is therefore not a special case bolted on
    here; it is the specialization those integrators implement, and it keeps
    its own assembly path.

    A derived class that leaves IsConstant() true costs nothing at run time:
    the integrators query it once per face, never per quadrature point.

    A class that returns false makes the face term nonlinear in the unknowns
    even for a linear equation, so it is only meaningful on the residual and
    gradient assembly, which are the only paths that see the state. The
    bilinear-form path refuses it rather than silently dropping the
    dependence. */
class HDGStabilization
{
public:
   virtual ~HDGStabilization() { }

   /** @brief True when $s$ depends on neither the potential nor its trace.
       The default is the constant case. */
   virtual bool IsConstant() const { return true; }

   /** @brief The stabilization at one quadrature point.
       @param s_diff the value the integrator forms on its own, that is the
                     constant part built from the diffusion coefficient and the
                     local element size, with any quadrature weight removed
       @param un     the normal component of the convective velocity, unscaled
       @param u      the potential at the point
       @param uhat   the trace of the potential at the point
       @param Tr     element transformation, with the integration point set */
   virtual real_t Eval(real_t s_diff, real_t un, real_t u, real_t uhat,
                       ElementTransformation &Tr) const
   { return s_diff; }

   /** @brief The derivatives of $s$ with respect to the potential and to its
       trace, written $\partial_1 s$ and $\partial_2 s$ in Eq. (15) of the
       reference. Called only when IsConstant() is false.

       These are not optional refinements. In a hybridized method the Jacobian
       is never assembled globally, so omitting them gives no wrong answer,
       only slow Newton convergence -- a failure that survives a passing
       regression suite. */
   virtual void EvalGrad(real_t s_diff, real_t un, real_t u, real_t uhat,
                         ElementTransformation &Tr,
                         real_t &d1s, real_t &d2s) const
   { d1s = 0.; d2s = 0.; }
};

/** Integrator for the H/LDG diffusion stabilization term
    The LDG stabilization takes the form
    $$
        1/2 \beta \langle \{h^{-1} Q\} [v], [w] \rangle
    $$
    where $Q$ is a scalar or matrix diffusion coefficient and $v$, $w$ are the trial
    and test functions, respectively.

    The corresponding HDG stabilization is then
    $$\begin{align}
        \langle \tau_\pm v_\pm, w_\pm \rangle, & -\langle \tau_\pm \lambda,          w_\pm \rangle,\\
        \langle \tau_\pm v_\pm, \mu   \rangle, & -\langle (\tau_+ + \tau_-) \lambda, \mu   \rangle,
    \end{align}$$
    where $\tau_\pm = (\beta \pm 1/2 \alpha (u \cdot n) / |u \cdot n|) \{h^{-1} Q\}$
    and $\lambda$, $\mu$ are the trial and test trace functions, respectively. The vector
    coefficient $u$ is assumed continuous across the faces. */
class HDGDiffusionIntegrator : public BilinearFormIntegrator
{
protected:
   VectorCoefficient *v;
   Coefficient *Q;
   MatrixCoefficient *MQ;
   real_t alpha, beta;
   const HDGStabilization *stab{};

   /** @brief The weighted stabilization at one quadrature point.

       With no user object this is the built-in expression, unchanged and with
       no call. With one, the quadrature weight is divided out so that the
       object sees s itself, and put back afterwards. @a u and @a uhat are only
       meaningful where the state is available; the bilinear paths pass zero,
       which is why they insist the object be constant. */
   inline real_t StabValue(real_t wq, real_t ba, real_t un, real_t face_w,
                           real_t u, real_t uhat,
                           ElementTransformation &Tr) const
   {
      if (!stab) { return wq * ba; }
      const real_t s_diff = (face_w != 0.) ? (wq * ba / face_w) : 0.;
      return face_w * stab->Eval(s_diff, un, u, uhat, Tr);
   }

   /** @brief Per-point scratch, and a MEMBER only in a build that cannot
       thread.

       This used to read "these are not thread-safe!", which was true and is
       now handled the way MFEM handles it everywhere else: members when
       MFEM_THREAD_SAFE is off, method-local declarations when it is on -- see
       FluxFunction::ComputeFluxDotN() for the same pattern. Each method sizes
       what it uses, so the local declarations are bare.

       **And this IS on the element-local hot path, which is not obvious.**
       A BilinearFormIntegrator derives from NonlinearFormIntegrator, so one
       can be registered on the nonlinear potential form, and
       MixedSystemForm::Assemble() collects that form's interior face integrators
       into a SumNLFIntegrator and hands it to SetConstraintIntegrators() as
       c_nlfi_p. MixedSystemHybridization then calls AssembleHDGFaceGrad() and
       AssembleHDGFaceVector() on it once per element per evaluation, which is
       how every nonlinear HDG diffusion problem in this tree is posed. */
#ifndef MFEM_THREAD_SAFE
   Vector tr_shape, shape1, shape2, vu, nor, nh, ni;
   Vector nor_Jt, nor_Ji, ni_Jt, ni_Ji;
   DenseMatrix mq;
#endif

public:
   /// Construct integrator with $\alpha = 0$ and $\beta = a$.
   HDGDiffusionIntegrator(const real_t a = 0.5)
      : v(NULL), Q(NULL), MQ(NULL), alpha(0.), beta(a) { }

   /// Construct integrator with $\alpha = 0$ and $\beta = a$.
   HDGDiffusionIntegrator(Coefficient &q, const real_t a = 0.5)
      : v(NULL), Q(&q), MQ(NULL), alpha(0.), beta(a) { }

   /// Construct integrator with $\alpha = 0$ and $\beta = a$.
   HDGDiffusionIntegrator(MatrixCoefficient &q, const real_t a = 0.5)
      : v(NULL), Q(NULL), MQ(&q), alpha(0.), beta(a) { }

   /// Construct integrator with $\alpha = a$ and $\beta = a/2$.
   HDGDiffusionIntegrator(VectorCoefficient &v_, const real_t a = 0.5)
      : v(&v_), Q(NULL), MQ(NULL), alpha(a), beta(0.5*a) { }

   /// Construct integrator with $\alpha = a$ and $\beta = a/2$.
   HDGDiffusionIntegrator(VectorCoefficient &v_, Coefficient &q,
                          const real_t a = 0.5)
      : v(&v_), Q(&q), MQ(NULL), alpha(a), beta(0.5*a) { }

   /// Construct integrator with $\alpha = a$ and $\beta = a/2$.
   HDGDiffusionIntegrator(VectorCoefficient &v_, MatrixCoefficient &q,
                          const real_t a = 0.5)
      : v(&v_), Q(NULL), MQ(&q), alpha(a), beta(0.5*a) { }

   /** @brief Replace the stabilization with a user supplied one.

       The object is referenced, not owned, and must outlive the integrator.
       Leaving it unset keeps the built-in constant stabilization and the
       assembly path that goes with it. */
   void SetStabilization(const HDGStabilization &s) { stab = &s; }

   const HDGStabilization *GetStabilization() const { return stab; }

   using BilinearFormIntegrator::AssembleFaceMatrix;
   void AssembleFaceMatrix(const FiniteElement &el1,
                           const FiniteElement &el2,
                           FaceElementTransformations &Trans,
                           DenseMatrix &elmat) override;

   void AssembleHDGFaceMatrix(const FiniteElement &trace_el,
                              const FiniteElement &el1,
                              const FiniteElement &el2,
                              FaceElementTransformations &Trans,
                              DenseMatrix &elmat) override;

   void AssembleHDGFaceMatrix(int side, const FiniteElement &trace_el,
                              const FiniteElement &el,
                              FaceElementTransformations &Trans,
                              DenseMatrix &elmat) override;

   void AssembleHDGFaceVector(int type,
                              const FiniteElement &trace_face_fe,
                              const FiniteElement &fe,
                              FaceElementTransformations &Tr,
                              const Vector &trfun, const Vector &elfun,
                              Vector &elvect) override;

   /** @brief The gradient of the face residual.

       Overridden rather than inherited because the base class builds it from
       AssembleHDGFaceMatrix(), which cannot see the state and so cannot carry
       the derivatives of a solution dependent stabilization. */
   void AssembleHDGFaceGrad(int type,
                            const FiniteElement &trace_face_fe,
                            const FiniteElement &fe,
                            FaceElementTransformations &Tr,
                            const Vector &trfun, const Vector &elfun,
                            DenseMatrix &elmat) override;

   real_t ComputeHDGFaceEnergy(int side,
                               const FiniteElement &trace_face_fe,
                               const FiniteElement &fe,
                               FaceElementTransformations &Tr,
                               const Vector &trfun, const Vector &elfun,
                               Vector *d_energy = NULL) override;
};

}

#endif //MFEM_BILININTEG_HDG
