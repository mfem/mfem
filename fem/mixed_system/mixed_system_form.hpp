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

#ifndef MFEM_MIXED_SYSTEM_FORM
#define MFEM_MIXED_SYSTEM_FORM

#include "../../config/config.hpp"
#include "../bilinearform.hpp"
#include "../nonlinearform.hpp"
#include "mixed_system_reduction.hpp"
#include "mixed_system_hybridization.hpp"

namespace mfem
{

class FrozenDualFluxCoefficient;

/** @brief The points at which the batched reconstruction asks a caller's flux
    law, and the law's two tables there; see
    MixedSystemForm::ReconstructFluxAndPot(..., Law).

    Every array is device-resident, element-outermost, one rule across the
    mesh: the flux mass's own, which is also the rule its load is integrated
    at. `qe = q + NQ*e` numbers point q of element e. */
struct MixedSystemFluxLawTable
{
   /// Elements, points per element, space dimension, and the law's size,
   /// `num_equations * dim` (dim, as the batched route takes one field).
   int NE = 0, NQ = 0, sdim = 0, n = 0;
   /// (sdim, NQ, NE): the physical points.
   Vector X;
   /// (NQ, NE): the potential the law is frozen at, at the points.
   Vector P;
   /// (n, n, NQ, NE): the law's Jacobian in the flux at ZERO flux,
   /// FrozenDualFluxCoefficient's K, entry (k, l) at `k + n*l`. Zeroed before
   /// the law is called.
   Vector K;
   /// (n, NQ, NE): the law's value at ZERO flux,
   /// FrozenDualFluxOffsetCoefficient's V. Zeroed before the law is called.
   Vector G;
};

/** @brief Call @a law at every point of @a t on the device:
    `law(e, q, x, p, K, g)`, x the point (sdim), p the frozen potential there,
    K (n x n, column-major) and g (n) written by the law. */
template <typename Law>
void MixedSystemFluxLawEval(MixedSystemFluxLawTable &t, const Law &law)
{
   const int nq = t.NQ, sdim = t.sdim, n = t.n;
   const real_t *d_x = t.X.Read(), *d_p = t.P.Read();
   t.K.UseDevice(true);
   t.G.UseDevice(true);
   t.K = 0.0;
   t.G = 0.0;
   real_t *d_k = t.K.ReadWrite(), *d_g = t.G.ReadWrite();
   const Law f = law;
   mfem::forall(t.NQ * t.NE, [=] MFEM_HOST_DEVICE (int qe)
   {
      f(qe / nq, qe % nq, d_x + sdim * qe, d_p[qe], d_k + n * n * qe,
        d_g + n * qe);
   });
}

/** @brief A caller's flux law, type-erased so that the reconstruction's
    non-template code can ask it at the moment it has the points: the
    kernel is MixedSystemFluxLawEval() instantiated in the CALLER's translation
    unit, where the law's type is known. @a used comes back true when the
    law was evaluated. */
struct MixedSystemFluxLawSeam
{
   const void *law;
   void (*eval)(MixedSystemFluxLawTable &, const void *);
   bool used = false;

   template <typename Law>
   explicit MixedSystemFluxLawSeam(const Law &l) : law(&l), eval(&Thunk<Law>) { }

private:
   template <typename Law>
   static void Thunk(MixedSystemFluxLawTable &t, const void *l)
   {
      MixedSystemFluxLawEval(t, *static_cast<const Law*>(l));
   }
};

/// Block bilinear form for mixed systems
/** Class MixedSystemForm represents a mixed system with (anti)symmetric weak
    form structure common for parabolic and elliptic problems. It can be written
    as the following block system (not necessarily symmetric):
    \verbatim
        ┌        ┐┌   ┐   ┌    ┐
        | Mu ±Bᵀ || u | _ | bu |
        | B  Mp  || p | ̅  | bp |
        └        ┘└   ┘   └    ┘
    \endverbatim
    where @a u is the flux (continuous or discontinuous) and @a p is the
    potential (assumed always discontinuous). The bilinear forms @a Mu
    and @a Mp are the mass terms of the flux and potential respectively. The
    mixed bilinear form @a B is the divergence of flux (in a generalized sense)
    and @a bu and @a bp are the right-hand-side terms of the flux and potential
    respectively. The r.h.s terms can be constructed internally or
    provided externally (see FormLinearSystem()).

    The sign convention of the system is chosen in the constructor
    MixedSystemForm(). Given the set of the forms (Mu, B, Mp), either a
    symmetric system without a sign change (#bsym == false) or with a flipped
    sign (#bsym == true) is formed respectively:
    \verbatim
        ┌       ┐        ┌        ┐
        | Mu Bᵀ |        | Mu -Bᵀ |
        | B  Mp |   or   | -B -Mp |
        └       ┘        └        ┘
    \endverbatim

    The individual terms of the system are accessed through Get*Form() or
    Get*RHS() methods, where the non-const versions construct the corresponding
    forms at the first occurence. After setting up the (bi)linear forms, the
    system is assembled through Assemble() and finalized by Finalize(),
    similarly to BilinearForm. Furthermore, the elimination of the essential
    TDOFs and construction of the discrete linear system is done through
    FormLinearSystem() followed by RecoverFEMSolution(). Note the primary
    variables and the r.h.s terms are packed together in BlockVector%s
    (with offsets obtained through GetOffsets()).

    A notable feature of MixedSystemForm is the capability to perform algebraic
    reduction or hybridization of the system. To reduce the system by
    elimination of discontinuous fluxes, use EnableFluxReduction(). Similarly,
    elimination of potentials (without face integrators) is triggered by
    EnablePotentialReduction() before the assembling process. Alternatively,
    the system can be hybridized in terms of the total flux by
    EnableHybridization(), reducing the system to the trace unknowns through
    MixedSystemHybridization. In any case, the reductions are performed in
    FormSystemMatrix() or FormLinearSystem(), where the original set of the
    quantities (flux and potential) is recovered though RecoverFEMSolution().

    Additionally, reconstruction of the superconvergent quantities can be
    performed after solution of the hybridized system has been obtained.

    **The local problem the reconstruction solves is not the assembled problem
    restricted to an element**, and the difference matters to anyone extending
    it. It carries the element's flux mass, its divergence and the HDG
    constraint, all on spaces one order higher, and it is driven by the
    reconstructed total flux and by the element average of the computed
    potential. Its trace unknown is free on *every* face, boundary faces
    included, so a boundary condition reaches it through the total flux rather
    than through the forms. Only the domain integrators of the mass forms are
    lifted onto the enriched space for that reason; the potential mass's face
    integrators reach it by the separate route of the hybridization's
    potential constraint. Lifting a boundary-face term on the flux mass onto
    it as well was tried and measured on `miniapps/hdg/extension`, where such a
    term carries half of a transferred Dirichlet datum: it costs the
    postprocessed potential its order, k+2 falling to about 1.25, because it
    imposes one half of a boundary condition against a trace that is free to
    answer it.
    It combines the original solution (flux and potential) with the trace
    solution to obtain the normally continuous total flux through
    ReconstructTotalFlux(). The second step is reconstruction of the fluxes
    and potentials with the increased polynomial order through
    ReconstructFluxAndPot(). Both steps are combined in Reconstruct(). Refer
    to MixedSystemHybridization for more detailed explanation of the process.
 */
class MixedSystemReconstructionOperator;
class HDGStabilization;

/** @brief One direction of MixedSystemForm::ReconstructTangent(): a direction of
    the hybridized state, and where the reconstruction's derivative along it
    goes.

    @a dsol and @a dsol_r are laid out as the state's `sol` and `sol_r`. The
    four outputs are given the state's reconstructed spaces when they have
    none (by reference: the state's grid functions must outlive them), and
    must otherwise be on those spaces. */
struct MixedSystemTangentDirection
{
   const BlockVector *dsol = nullptr;   ///< the flux and potential direction
   const Vector *dsol_r = nullptr;      ///< the trace direction
   GridFunction *dut = nullptr;         ///< the total flux's derivative
   GridFunction *du = nullptr;          ///< the enriched flux's
   GridFunction *dp = nullptr;          ///< the enriched potential's
   GridFunction *dtr = nullptr;         ///< the enriched trace's
   /** @brief The per-element route's derivative of the stabilization along
       this direction: its Eval(), at a face point and a side's element
       transformation, returns dtau there. It must say IsConstant() (its
       value is a function of position: it reads the state and the
       direction itself, as a frozen stabilization reads the state) and is
       swapped into every HDGDiffusionIntegrator of the potential constraint
       for the direction's passes; the arguments Eval() is given there are
       not the state's. Null: dtau is zero, and the tangent is the
       reconstruction of the direction with everything frozen at the state.
       Not read by the batched route, which takes dtau from callables. */
   const HDGStabilization *dtau = nullptr;
};

class MixedSystemForm : public Operator
{
public:
   /** @brief Whether a FACE constraint on the NONLINEAR potential mass form
       is assembled once or read at every residual.

       Both are bilinear in the unknowns -- an HDG face stabilization is a
       BilinearFormIntegrator and so is an upwinded convection -- so the type
       cannot tell them apart and the caller has to say. The question is not
       what the integrator IS, it is whether its COEFFICIENT moves.

       @a Frozen is the default and is what every existing caller gets: the
       nonlinear form's face integrators are folded in with the linear form's
       and assembled once, which is what makes E, G, H and D one-off and the
       batched face kernel reachable.

       @a Live keeps them on the hybridization's nonlinear slot, where they
       are evaluated at every residual and every gradient. For a coefficient
       that is a function of another field of a coupled system -- a drift
       velocity carrying an unknown, which moves at every Newton step -- that
       is the difference between re-reading it and re-assembling the whole
       form to move it. The caller who asked for this measured 92.7 ms of
       Update() + Assemble() + Finalize() against 8.9 ms for the gradient and
       1.0 ms for the trace solve: 90% of a coupled Newton step spent
       assembling in order to move one coefficient.

       It costs the face term's assembly per evaluation, which is the price
       the frozen route exists to avoid. Ask for it on the form that moves and
       leave the rest on GetPotentialMassForm(), which stays frozen either
       way -- the two halves coexist. */
   enum class FaceConstraintMode
   {
      /// Fold into the linear constraint and assemble once (the default).
      Frozen,
      /// Keep on the nonlinear slot and re-evaluate at every residual.
      Live,
   };

private:
protected:
   Array<int> offsets;      ///< block offsets (VDOFs)
   Array<int> toffsets;     ///< block offsets (TDOFs)

   FiniteElementSpace *fes_u;   ///< flux FE space
   FiniteElementSpace *fes_p;   ///< potential FE space

   bool bsym;   ///< sign convention, see MixedSystemForm()

   /// See FaceConstraintMode; read by EnableHybridization() and only there.
   FaceConstraintMode fc_mode{FaceConstraintMode::Frozen};

   std::unique_ptr<BilinearForm> M_u;       ///< flux mass form
   std::unique_ptr<BilinearForm> M_p;       ///< potential mass form
   std::unique_ptr<NonlinearForm> Mnl_u;
   std::unique_ptr<NonlinearForm> Mnl_p;
   std::unique_ptr<MixedBilinearForm> B;    ///< flux divergence form
   std::unique_ptr<BlockNonlinearForm> Mnl;
   std::unique_ptr<LinearForm> b_u;         ///< flux r.h.s
   std::unique_ptr<LinearForm> b_p;         ///< potential r.h.s.
   /** @brief Skeleton r.h.s., on the hybridization's constraint space.

       Unlike @a b_u and @a b_p this owns its storage: @a block_b has two
       blocks and the skeleton is not one of them. */
   std::unique_ptr<LinearForm> b_t;

   mutable OperatorHandle opM_u;    ///< flux mass operator
   mutable OperatorHandle opM_p;    ///< potential mass operator
   mutable OperatorHandle opB;      ///< flux divergence operator
   mutable OperatorHandle opBt;     ///< transposed flux divergence operator
   mutable OperatorHandle opG;

   /// The assembly level of the form (full, partial, etc.)
   AssemblyLevel assembly{AssemblyLevel::LEGACY};

   std::unique_ptr<BlockOperator> block_op; ///< block operator
   std::unique_ptr<BlockVector> block_b;    ///< block r.h.s.
   mutable std::unique_ptr<BlockOperator> block_grad;

   std::unique_ptr<MixedSystemReduction> reduction;           ///< reduction
   std::unique_ptr<MixedSystemHybridization> hybridization;   ///< hybridization

   /// Indicates the Mesh::sequence corresponding to the current state
   long sequence = -1;

   /** @brief The flux mass of a solution-dependent law, linearised about the
       computed potential, for the reconstruction below.

       Declared before @a reconstruction so that it outlives the form whose
       integrator refers to it. */
   mutable std::unique_ptr<MatrixCoefficient> Mu_nl_coeff;

   /// The MixedSystemForm of the reconstructed super-convergent system
   mutable std::unique_ptr<MixedSystemForm> reconstruction;

   /** @brief The potential mass integrators of a non-linear form, to be frozen
       at the computed potential by the reconstruction below.

       Referenced, not owned: #Mnl_p keeps the integrators. The list is a
       reference rather than a lifted form because the Jacobian has to be taken
       afresh at every call, exactly as #Mu_nl_coeff does for the flux. */
   mutable Array<NonlinearFormIntegrator*> Mp_nl_lift;

   void UpdateOffsetsAndSize();
   void UpdateTOffsetsAndSize();
   void EnableReduction(const Array<int> &ess_flux_tdof_list,
                        MixedSystemReduction *reduction);

   /** @brief Assemble the boundary face integrators of the flux mass form into
       the hybridized element blocks.

       BilinearForm::ComputeElementMatrix(), which the hybridized assembly uses
       to obtain the element block, sums the *domain* integrators only, so a
       boundary face integrator added to the flux mass form would otherwise be
       dropped without a word. The contribution of such an integrator is
       element-local -- a boundary face belongs to one element -- so it is
       simply added to that element's block.

       Wanted by the extension-from-subdomains boundary treatment, where the
       Dirichlet datum on the true boundary is transferred to the computational
       one along paths and so depends on the flux of the element owning the
       face; see extension_hdg.hpp.

       @note **NOTHING IN THIS TREE REACHES IT.** Established by grep rather
       than by reading: no miniapp under miniapps/hdg puts a boundary face
       integrator on either flux mass form (every AddBdrFaceIntegrator there
       goes on the divergence form, the potential mass, or a linear form), none
       of the 152 regression references can, since convdiff has no option that
       would install one, and **no BilinearFormIntegrator in the library fits
       any of the three flux spaces this branch uses**: AssembleFaceMatrix()
       has to return the one-sided block of the adjacent element at
       (element dofs x vdim) square, and BoundaryMassIntegrator is a scalar
       MassIntegrator -- vdim times too small on an L2 flux space of vdim =
       dim, and with no scalar shape to evaluate at all on RT or broken RT --
       while VectorMassIntegrator and VectorFEMassIntegrator have no
       AssembleFaceMatrix() to begin with. Claimed of those three spaces and
       not universally: a scalar (vdim == 1, non-vector) flux space would
       admit BoundaryMassIntegrator, and nothing here builds one. The two callers in the tree are unit
       tests, each with an integrator written in the test file
       (tests/unit/fem/test_mixed_system_hybridization.cpp and
       test_mixed_system_reconstruction.cpp), and the batched pass adds a third.

       @note **"IN THIS TREE" IS DOING REAL WORK IN THE NOTE ABOVE, AND ONE
       BRANCH FALSIFIES IT.** mfem::HDGExtensionIntegrator, on
       gf-hdg-subdomains-dev, is exactly the class the paragraph says the
       library does not contain: a BilinearFormIntegrator whose
       AssembleFaceMatrix() returns `elmat.SetSize(dof * dim)` over the
       adjacent element alone, registered with
       GetFluxMassForm()->AddBdrFaceIntegrator() on a marker, and it is what
       this routine was written for in the first place. MEQ install it on
       every curved and free-boundary problem they run, so in their
       integration tree this path is not merely reachable, it is the
       production one.

       Two consequences that only exist where the branches meet. The size
       MFEM_VERIFY in AssembleFluxMassBdrMatricesBatched() is satisfied by
       that class -- checked by reading extension_hdg.cpp, since neither
       branch alone can run the pair -- and the batched pass is
       integrator-agnostic by construction, so it needs nothing from that
       class and that class needs nothing from it. What neither branch can
       do is TEST the combination, and nothing has.

       @note **And it is not called at all in parallel.**
       ParMixedSystemForm::Assemble() has the element loop but no boundary flux mass
       pass, so a boundary face integrator on pM_u is silently dropped on more
       than one rank -- checked by reading pmixed_system_form.cpp, not fixed here,
       and untested because the parallel tree is not this worktree's. Boundary
       elements of a ParMesh are genuine domain boundary and never shared, so
       the pass itself would be rank-local and correct. */
   void AssembleFluxMassBdrFaces(int skip_zeros);
   void AssembleDivLDGFaces(int skip_zeros);
   void AssemblePotLDGFaces(int skip_zeros);
   void AssemblePotHDGFaces(int skip_zeros);

   /** @brief Whether Assemble()'s three hybridized element loops may run on
       several threads.

       They are embarrassingly parallel for a reason that is worth stating,
       because it is NOT true of MixedSystemHybridization::ComputeH()'s scatter and
       that is the loop this one gets compared to: with
       MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS defined -- and it is, in
       mixed_system_hybridization.hpp -- the `M->AssembleElementMatrix()` call that
       would scatter into an unfinalized SparseMatrix is compiled OUT of all
       three, so nothing in the loop body touches a shared sparse structure.
       What is left writes element @a i's own slice of Af_data / Ae_data (and
       the divergence and potential equivalents), whose offsets are disjoint
       by construction. There is no colouring to build and no partial matrix
       to reduce.

       The one shared write left is `A_empty = false` and the two like it,
       which every thread sets to the same value on every element.

       Three things must hold, and each is checked rather than assumed:
       OpenMP must be compiled in; the ELIM_BCS macro must be defined, or the
       sparse scatter above comes back and the loop is unsafe; and the caller
       must have promised that the registered integrators are reentrant, via
       MixedSystemHybridization::SetIntegratorsThreadSafe(). That last one is not
       optional here the way it is for MultNL(): these loops exist to
       EVALUATE domain integrators, so unlike the element-local loops -- where
       a linear integrator is never evaluated and the promise is only needed
       when a nonlinear one is installed -- there is no configuration in which
       this loop is safe without it.

       **And that last point WIDENS what SetIntegratorsThreadSafe() promises,
       which is an ordering hazard rather than a documentation nicety.** Its
       existing doxygen, and hdgperf's justification for making the promise
       under `-lin`, both reason about the integrators MultNL()'s element loop
       evaluates -- and argue that a LINEAR VectorMassIntegrator does not
       count because that loop never evaluates it. This loop does. So the same
       flag now also has to cover the linear DOMAIN integrators. Of the six
       reachable ones, `VectorMassIntegrator` and `VectorDivergenceIntegrator`
       -- the two the discontinuous (L2) path installs -- were the only two
       whose scratch was not declared under `#ifndef MFEM_THREAD_SAFE`;
       `VectorFEMassIntegrator`, `VectorFEDivergenceIntegrator` and
       `ConvectionIntegrator` already were. **Both are guarded now**, by the
       commit that put eight integrators behind that macro, and that commit is
       a PRECONDITION of this one rather than a companion to it: with those
       two unguarded, `hdgperf -lin -thr` -- which makes the promise -- would
       have started racing the moment this landed. The ordering is the whole
       reason the two changes are separate commits.

       `RestrictedVectorDivergenceIntegrator` is worth knowing about
       separately: it guards its own `full` but holds a
       `VectorDivergenceIntegrator` BY VALUE, so it inherited that one's
       unguarded scratch and guarding it alone would have achieved nothing.
       Guarding the base fixes it, and changes this class's layout too --
       which is the layout trap this family has paid for eight times, and why
       every tree needed a clean build. */
   bool CanThreadAssembly() const;

   void AllocBlockOp(bool nonconforming = false);
   void AllocRHS();
   const Operator* ConstructBT(const MixedBilinearForm *B) const;
   const Operator* ConstructBT(const OperatorHandle &B) const;

   void NonblockMult(const Vector &x, Vector &y) const;

   /** The local problems, on this, the enriched form. @a frozen is the law the
       flux mass was frozen from, if it was: its value at zero flux is the
       flux right-hand side (see FrozenDualFluxOffsetCoefficient). */
   /// Per-element data BuildReconstructionOperator() freezes; see there.
   struct ReconFreeze;
   /// The batched tangent's directions, for ReconstructFluxAndPotBatched().
   struct ReconTangent;

   /** @a elem_list restricts the local problems to those elements, leaving
       every other dof of @a u, @a p and @a tr as it was; @a freeze captures
       (or replays) each listed element's local matrix and flux-law offset.
       Both are for ReconstructElements() and BuildReconstructionOperator();
       either one takes the per-element route. */
   void ReconstructFluxAndPot(const MixedSystemHybridization &h,
                              const GridFunction &pc,
                              const GridFunction &ut, GridFunction &u, GridFunction &p,
                              GridFunction &tr,
                              const Array<NonlinearFormIntegrator*> *Mp_nl = NULL,
                              const FrozenDualFluxCoefficient *frozen = NULL,
                              const Array<int> *elem_list = NULL,
                              ReconFreeze *freeze = NULL,
                              MixedSystemFluxLawSeam *law = NULL,
                              ReconTangent *tangent = NULL) const;

   /// ReconstructTotalFlux() on lists; see MixedSystemHybridization::ReconstructTotalFluxOn().
   void ReconstructTotalFluxOn(const BlockVector &sol, const Vector &sol_r,
                               GridFunction &ut, const Array<int> *face_list,
                               const Array<int> *elem_list) const;

   /// ReconstructFluxAndPot() on a list, optionally frozen; see the protected
   /// overload. @a law, the caller's flux law, is for the batched route only.
   void ReconstructFluxAndPotOn(const BlockVector &sol, const GridFunction &ut,
                                GridFunction &u, GridFunction &p, GridFunction &tr,
                                const Array<int> *elem_list,
                                ReconFreeze *freeze,
                                MixedSystemFluxLawSeam *law = NULL) const;
   /** The overload above with ReconstructTangent()'s batched directions. A
       separate overload rather than a defaulted parameter: the template
       ReconstructFluxAndPot(..., Law) calls the one above from the CALLER'S
       translation unit, so its symbol is part of what objects compiled
       against an older header link to. */
   void ReconstructFluxAndPotOn(const BlockVector &sol, const GridFunction &ut,
                                GridFunction &u, GridFunction &p, GridFunction &tr,
                                const Array<int> *elem_list,
                                ReconFreeze *freeze, MixedSystemFluxLawSeam *law,
                                ReconTangent *tangent) const;

   /// The total flux's space, made as ReconstructTotalFlux() makes it, if
   /// @a ut has none.
   void MakeTotalFluxSpace(GridFunction &ut) const;
   /// Whether the total flux law is the identity (no convective or
   /// hyperbolic term on the potential mass); see ReconstructTotalFlux().
   bool TotalFluxLawIsIdentity() const;
   /// Whether it is affine in the state: no HyperbolicFormIntegrator.
   bool TotalFluxLawIsAffine() const;

   /** @brief ReconstructTangent()'s batched route, after its template has
       evaluated the caller's callables: @a du_s, @a duh_s and @a dtau_s are
       each direction's values at the seam's points, @a dtau_r its dtau at
       the reconstruction's. False, having written nothing the per-element
       route does not overwrite, when the batched route declines. */
   bool ReconstructTangentBatched(const BlockVector &sol, const Vector &sol_r,
                                  GridFunction &ut, GridFunction &u,
                                  GridFunction &p, GridFunction &tr,
                                  std::vector<MixedSystemTangentDirection> &dirs,
                                  const std::vector<Vector> &du_s,
                                  const std::vector<Vector> &duh_s,
                                  const std::vector<Vector> &dtau_s,
                                  const std::vector<Vector> &dtau_r) const;

   /** @brief The local problems of ReconstructFluxAndPot() assembled, factored
       and solved in batches, one element per kernel thread, on whatever
       Device is configured.

       Called on the RECONSTRUCTION form, as the per-element route is. Its
       pieces: the flux mass and the divergence from HDGElementMassBatched()
       and HDGElementDivBatched() on the enriched spaces, the constraint from
       HDGNormalTraceJumpBatched() and the potential constraint from
       HDGFaceSideBatched() for every (element, face) pair, the right-hand
       side and the closure from reference tables and HDGElementGeometry, and
       BatchedLinAlg's LU. In chunks bounded in reals, because every local
       matrix at once is 1.4 GB on meq's largest mesh.

       **The enriched trace is the serial replay's, without the replay.** The
       replay leaves on each face the solution of the LAST element in element
       order to list it, so that is the face's owner, and the owner alone
       writes it: no race, and the same choice the per-element route makes.

       @a frozen is the per-element route's: a frozen law's value at zero
       flux, taken per element on the host by that route's own integrator and
       rule, is the flux rows' right-hand side, so the two routes agree to the
       bit (see FrozenDualFluxOffsetCoefficient).

       @a law, when given beside @a frozen, replaces the host evaluation of
       both: see ReconstructFluxAndPot(..., Law) and FluxLawTable().

       Returns false, having done nothing, unless ReconstructionCanBatch(). */
   bool ReconstructFluxAndPotBatched(const MixedSystemHybridization &h,
                                     const GridFunction &pc,
                                     const GridFunction &ut, GridFunction &u,
                                     GridFunction &p, GridFunction &tr,
                                     const Array<NonlinearFormIntegrator*> *Mp_nl,
                                     const FrozenDualFluxCoefficient *frozen,
                                     MixedSystemFluxLawSeam *law = NULL,
                                     ReconTangent *tangent = NULL)
   const;

   /** @brief The frozen flux mass's weights and load from a caller's law, on
       the device: @a law asked at the mass's points with the potential @a pc
       there, then @a Mu (as HDGElementMassBatched()) and @a Gu (NU per
       element, `(g, v)`) formed from its tables. False, having called
       nothing, when the configuration does not admit it: the mass is not ONE
       VectorMassIntegrator on a VALUE-mapped space, its load would sit at
       another rule, or HDGElementPointsOnDevice() declines the mesh. */
   bool FluxLawTable(const GridFunction &pc, const Array<int> &pc_vd,
                     MixedSystemFluxLawSeam &law, Vector &Mu, Vector &Gu) const;

   /** @brief Whether ReconstructFluxAndPotBatched() can take this
       reconstruction form, with @a h's constraints, on these spaces.

       AssemblyMode::Batched on @a h; a serial mesh; one field; a flux mass and
       a divergence the element kernels take; NO lifted convective or
       hyperbolic term (they are assembled by their own integrators); a flux
       constraint HDGNormalTraceJumpCanBatch() takes and a linear potential
       constraint HDGFaceSideCanBatch() takes; a scalar RT total flux without
       a DofTransformation, whose face dofs match the enriched trace's. */
   bool ReconstructionCanBatch(const MixedSystemHybridization &h,
                               const FiniteElementSpace &fes_tr,
                               const FiniteElementSpace &fes_pc,
                               const FiniteElementSpace &fes_ut,
                               const Array<NonlinearFormIntegrator*> *Mp_nl) const;

public:
   friend class Gradient;
   class Gradient : public Operator
   {
      const MixedSystemForm &p;
      const Operator &G;
      mutable std::unique_ptr<BlockOperator> block_grad;
      mutable std::array<std::array<std::unique_ptr<SparseMatrix>,2>,2> smats;

   public:
      Gradient(const MixedSystemForm &p, const Vector &x)
         : Operator(p.Width()), p(p), G(p.Mnl->GetGradient(x)) { }

      void Mult(const Vector &x, Vector &y) const override;
      const BlockOperator& BlockMatrices() const;
   };

   /// Constructor
   /** @param fes_u         flux space
       @param fes_p         potential space
       @param bsymmetrize   sign convention of the mixed formulation, where
                            false keeps all terms without a change, while true
                            flips the sign of B and Mp to obtain a symmetric
                            system with -Bᵀ in the flux equation
    */
   MixedSystemForm(FiniteElementSpace *fes_u, FiniteElementSpace *fes_p,
                   bool bsymmetrize = true);

   /// Get VDOF block offsets
   inline const Array<int>& GetOffsets() const { return offsets; }

   /// Get TDOF block offsets
   inline const Array<int>& GetTrueOffsets() const { return toffsets; }

   /// @name Flux mass
   ///@{

   /// Get the flux mass form (non-const)
   /** @note The form is constructed if it has not been already. */
   BilinearForm *GetFluxMassForm();

   /// Get the flux mass form (const)
   const BilinearForm *GetFluxMassForm() const { return M_u.get(); }

   NonlinearForm *GetFluxMassNonlinearForm();
   const NonlinearForm *GetFluxMassNonlinearForm() const { return Mnl_u.get(); }

   ///@}

   /// @name Potential mass
   ///@{

   /// Get the potential mass form (non-const)
   /** @note The form is constructed if it has not been already. */
   BilinearForm *GetPotentialMassForm();

   /// Get the potential mass form (const)
   const BilinearForm *GetPotentialMassForm() const { return M_p.get(); }

   /** @brief Get the nonlinear potential mass form (non-const)
       @note The form is constructed if it has not been already.

       **Its DOMAIN integrators are read by EnableHybridization() and only
       there.** One added afterwards is installed into nothing and says so
       nowhere -- the term is simply absent from the residual and the
       gradient, and every size and norm still looks right.

       The route afterwards is
       MixedSystemHybridization::SetPotMassNonlinearIntegrator(), which is public
       and which Reset() does NOT clear, so it survives the
       Update() / Assemble() / Finalize() cycle a re-assembling caller needs.
       NPC callers are the whole affected population, because NPC lives on the
       hybridization: a DAE operator wrapping a MixedSystemForm is handed one that
       is already hybridized and cannot go back. */
   NonlinearForm *GetPotentialMassNonlinearForm();
   const NonlinearForm *GetPotentialMassNonlinearForm() const { return Mnl_p.get(); }

   /** @brief Ask for this form's nonlinear face constraint to be read live.

       Must be set BEFORE EnableHybridization(), which is the only reader:
       it is what routes GetPotentialMassNonlinearForm()'s face integrators
       to the hybridization's live slot instead of folding them into the
       frozen one, and the hybridization is built there. Setting it
       afterwards does nothing, silently, for the same reason an integrator
       added to a form afterwards does.

       Live mode needs MixedSystemHybridization::EnableNPC(); Finalize() refuses
       otherwise rather than producing a frozen answer.

       **IT COVERS INTERIOR AND BOUNDARY FACES ALIKE**, and it is worth saying
       because the opposite was reported and measured. MixedSystemForm::Assemble()
       sends GetPotentialMassNonlinearForm()'s BOUNDARY face integrators to
       AddBdrPotConstraintIntegrator()'s NONLINEAR overload under this mode,
       which is the list ConstructGrad()'s and LocalNLOperator's boundary
       loops read, and both of those loops sit inside `if (c_nlfi_p)`, which
       live mode fills. The interior and boundary choices are made from the
       same flag a few lines apart and cannot disagree. Measured, by moving
       the BOUNDARY integrator's coefficient alone and leaving the interior
       one still: the residual and the reduced gradient both track it to
       1e-16, on 2-D quads, 3-D hexes and 3-D wedges, with and without a
       boundary face integrator on B or a boundary stabilization on M_p, and
       on a mesh periodic in one direction.

       **WHAT IT DOES NOT COVER IS A LOAD, AND THAT IS WHERE A CALLER WILL
       LOSE A DAY.** This mode is about the OPERATOR. A LinearForm carrying
       the same moving coefficient -- GetPotentialRHS() with a
       BoundaryFlowIntegrator holding the velocity is the case that arose --
       has no live route at all and is assembled when Assemble() is called
       and never again. The caller owes it a re-assembly, which is
       `rhs->Assemble()` and a copy into the right-hand side, with no
       Update() and no Finalize() so the gradient is not destroyed.

       **The failure is quiet and it looks exactly like this mode not
       working.** A consumer measured their live arm at 4.6e-03 from the
       correctly-assembled operator where an interior-only arm reached
       3.2e-18, and read it as the boundary faces staying frozen. Reproduced
       here and attributed by three controls, each of which removes the
       residue while leaving the constraint untouched: refreshing the load
       takes 2.2e-02 to 1.8e-16, removing the load integrator gives 1.8e-16,
       and making the velocity's boundary-NORMAL component zero gives
       1.8e-16 -- that last being why their interior-only arm looked perfect,
       since a load whose boundary term is identically zero has nothing to
       freeze. The discriminator is cheap and worth running before suspecting
       this mode: **re-assemble the loads and see whether the residue goes.**

       @note An operator taken from NPCGradient() is frozen at the state and
       the coefficient it was taken at; a later move does not leak into an
       application of it. Measured bit-identical, which is what makes a
       gradient safe to hold across a coefficient change. */
   void SetFaceConstraintMode(FaceConstraintMode mode) { fc_mode = mode; }

   /// See SetFaceConstraintMode().
   FaceConstraintMode GetFaceConstraintMode() const { return fc_mode; }

   ///@}

   /// @name Flux divergence
   ///@{

   /// Get the flux divergence form (non-const)
   /** @note The form is constructed if it has not been already. */
   MixedBilinearForm *GetFluxDivForm();

   /// Get the flux divergence form (const)
   const MixedBilinearForm *GetFluxDivForm() const { return B.get(); }

   ///@}

   BlockNonlinearForm *GetBlockNonlinearForm();
   const BlockNonlinearForm *GetBlockNonlinearForm() const { return Mnl.get(); }

   /// @name Flux r.h.s.
   ///@{

   /// Get the flux right-hand-side form (non-const)
   /** @note The form is constructed if it has not been already. */
   LinearForm *GetFluxRHS();

   /// Get the flux right-hand-side form (const)
   const LinearForm *GetFluxRHS() const { return b_u.get(); }

   ///@}

   /// @name Potential r.h.s.
   ///@{

   /** @brief Get the potential right-hand-side form (non-const)

       @note The form is constructed if it has not been already.

       @note WITH A DEVICE CONFIGURED, A CALLER WHO ACCUMULATES THIS INTO ITS
       OWN BlockVector MUST SyncAliasMemory() AFTERWARDS. The hybridized
       routines are host loops over raw pointers, and

           rhs.GetBlock(1) += *mixed_system.GetPotentialRHS();

       is a DEVICE operation on an alias of @a rhs: it leaves the result in
       that alias's device buffer, and the second view a caller builds to pass
       to FormLinearSystem() gets a fresh alias marked host-valid whatever the
       real state, so the loops read stale zeros. Measured under both
       `-d cuda` and `-d debug`: the reduced trace right-hand side comes back
       EXACTLY zero, the trace solve returns zero, the recovered fields are
       quietly wrong, and nothing errors. The validity flags say
       `hostvalid=1 devvalid=0` on the very block whose host buffer is zeros,
       so neither a HostRead() nor a guard can catch it.

           rhs.GetBlock(1) += *mixed_system.GetPotentialRHS();
           rhs.GetBlock(1).SyncAliasMemory(rhs);      // <-- and this

       Assemble() already does exactly this for the form's own b_u and b_p.
       None of it applies to a host-only build. */
   LinearForm *GetPotentialRHS();

   /// Get the potential right-hand-side form (const)
   const LinearForm *GetPotentialRHS() const { return b_p.get(); }

   ///@}

   /// @name Skeleton r.h.s.
   ///@{

   /** @brief Get the right-hand-side form on the SKELETON (non-const).

       The third load of the three, and the one this class went without for a
       long time: a term tested against the trace unknown -- a prescribed
       numerical flux, a Neumann datum taken weakly on the skeleton -- had no
       slot, and callers added it by hand to whichever vector their route
       exposed. Both routes carry it now, and neither needs the caller to do
       anything beyond assembling into this form.

       @note Requires EnableHybridization() first: the constraint space is not
             known before that, and this form is built on it. The form is
             constructed if it has not been already.

       @note The sign is a right-hand side, matching GetFluxRHS() and
             GetPotentialRHS(): it is ADDED to the reduced trace system and
             SUBTRACTED from the NPC residual, which are the same convention
             read off @f$r = A x - b@f$. Worth stating because getting it
             wrong does NOT stop a solve converging -- it converges to a
             different answer, by 0.2% in the norm of the trace and 128.7 in
             the vector on the case that measured it. A test comparing norms,
             or checking only that Newton converged, passes on a sign error. */
   LinearForm *GetTraceRHS();

   /// Get the skeleton right-hand-side form (const)
   const LinearForm *GetTraceRHS() const { return b_t.get(); }

   ///@}

   /// Set the desired assembly level.
   /** Valid choices are:

       - AssemblyLevel::LEGACY (default)
       - AssemblyLevel::FULL
       - AssemblyLevel::PARTIAL
       - AssemblyLevel::ELEMENT
       - AssemblyLevel::NONE

       If used, this method must be called before assembly. */
   void SetAssemblyLevel(AssemblyLevel assembly_level);

   /// Returns the assembly level
   AssemblyLevel GetAssemblyLevel() const { return assembly; }

   /// Enable flux reduction
   /** For details see the description for class MixedSystemFluxReduction. This
       method should be called before assembly. */
   void EnableFluxReduction();

   /// Enable potential reduction
   /** For details see the description for class MixedSystemPotentialReduction.
       This method should be called before assembly. */
   void EnablePotentialReduction(const Array<int> &ess_flux_tdof_list);

   /// Get the applied reduction
   /** @see EnableFluxReduction() and EnablePotentialReduction() */
   MixedSystemReduction *GetReduction() const { return reduction.get(); }

   /// Enable hybridization
   /** For details see the description for class MixedSystemHybridization. This
       method should be called before assembly. */
   void EnableHybridization(FiniteElementSpace *constr_space,
                            BilinearFormIntegrator *constr_flux_integ,
                            const Array<int> &ess_flux_tdof_list);

   /// Get the applied hybridization
   MixedSystemHybridization *GetHybridization() const { return hybridization.get(); }

   /// Assembles the form i.e. sums over all integrators
   /** All bilinear forms are assembled internally, including the right-hand-
       side linear forms (if they are used). */
   void Assemble(int skip_zeros = 1);

   /// Finalizes the form
   /** All bilinear forms are finalized and the internal block operator is
       constructed for Mult() or GetGradient() methods, or the sparse matrix is
       assembled in the case of hybridization or reduction. */
   void Finalize(int skip_zeros = 1);

   /** @brief Form the linear system A X = B, corresponding to this bilinear
       form and the linear form @a b(.). */
   /** This method applies any necessary transformations to the linear system
       such as: eliminating boundary conditions; applying conforming
       constraints for non-conforming meshes; reduction or hybridization.

       The GridFunction-size vector @a x must contain the essential VDOF
       values. The right-hand-side vector @a b must be initialized.

       The vector @a X is initialized with a suitable initial guess, the
       essential entries of @a X are set to the corresponding VDOF values of
       @a x and all other entries are set to zero (@a copy_interior == 0) or
       copied from @a x (@a copy_interior != 0). For hybridization or
       reduction, the values of @a x are not used, but the initial guess can
       be provided in @a X directly (with @a copy_interior == 0).

       This method can be called multiple times (with the same @a ess_tdof_list
       array) to initialize different right-hand sides and boundary condition
       values -- but with hybridization, only if @a B is emptied or zeroed
       between the calls; see the next paragraph.

       **With hybridization, @a B is an input as well as an output.** If it
       already has the size of the reduced system, its contents are taken as a
       load on the trace (in trace true dofs) and the reduction of @a b is
       ADDED to them; otherwise it is resized and zeroed first. That is how a
       trace-space LinearForm, such as a Neumann condition, enters the system:
       miniapps/hdg/mixed_system_op.cpp assembles one into @a B before calling. The
       consequence is that a second call on the same @a B returns the sum of
       both reductions, so a caller re-forming the system for a new load
       passes @a B empty or zeroed. On the nonlinear route the reduction adds
       nothing and @a B is left as passed. See
       MixedSystemHybridization::ReduceRHS(). With reduction, or with no
       transformation, @a B is overwritten.

       After solving the linear system, the finite element solution @a x can be
       recovered by calling RecoverFEMSolution() (with the same vectors @a X,
       @a b, and @a x).

       @note If there are no transformations, @a X simply reuses the data of
             @a x.

       @note WITH A DEVICE CONFIGURED, A CALLER THAT HOLDS ITS OWN LONG-LIVED
       MakeRef() ALIASES OF @a x OR @a b OWES A SyncAliasMemory() BEFORE
       CALLING. This routine and everything under it -- EliminateVDofsInRHS()
       in particular, whose nonlinear branch reads the two blocks on the
       host -- are host loops, so they read whatever the base's validity
       flags claim. An
       alias written under a device marks the ALIAS device-valid;
       Memory::SyncAlias() then AliasProtect()s the base's host range and, as
       its own comment says, leaves the BASE's flags untouched. Every view
       built from the base afterwards inherits that lie.

       Under `Device("debug")` the result is a named fault on a protected
       page. Under CUDA nothing is protected, the stale host copy is simply
       used, and the symptom arrives several layers away -- for one consumer
       it was "the bordered Jacobian is singular", a message about a border,
       reported from a solve, two layers from the memory that caused it, and
       it cost them a day. **A library-side test cannot see a caller's
       aliases**, which is why this is doxygen and not a guard. The
       instrument that finds it in an afternoon is `Device("debug")` plus a
       breakpoint on `mprotect` conditioned on the faulting page, which names
       the protector directly.

       See GetPotentialRHS() for the same mechanism reached from the other
       side, where it is the caller's accumulation into @a b rather than into
       @a x. None of it applies to a host-only build. */
   virtual void FormLinearSystem(const Array<int> &ess_flux_tdof_list,
                                 BlockVector &x, BlockVector &b, OperatorHandle &A, Vector &X,
                                 Vector &B, int copy_interior = 0);

   /** @brief Form the linear system A X = B, corresponding to this bilinear
       form and its internal right-hand-side linear form. */
   /** @see FormLinearSystem(const Array<int> &, BlockVector &, BlockVector &,
                             OperatorHandle &, Vector &, Vector &, int) */
   virtual void FormLinearSystem(const Array<int> &ess_flux_tdof_list,
                                 BlockVector &x, OperatorHandle &A, Vector &X, Vector &B,
                                 int copy_interior = 0);

   /** @brief Form the linear system A X = B, corresponding to this bilinear
       form and the linear form @a b(.). */
   /** Version of the method FormLinearSystem() where the system matrix is
       returned in the variable @a A, of type OpType, holding a *reference* to
       the system matrix (created with the method OpType::MakeRef()). The
       reference will be invalidated when SetOperatorType(), Update(), or the
       destructor is called. */
   template <typename OpType>
   void FormLinearSystem(const Array<int> &ess_flux_tdof_list,
                         BlockVector &x, BlockVector &b,
                         OpType &A, Vector &X_, Vector &B_,
                         int copy_interior = 0)
   {
      OperatorHandle Ah;
      FormLinearSystem(ess_flux_tdof_list, x, b, Ah, X_, B_, copy_interior);
      OpType *A_ptr = Ah.Is<OpType>();
      MFEM_VERIFY(A_ptr, "invalid OpType used");
      A.MakeRef(*A_ptr);
   }

   /** @brief Form the linear system A X = B, corresponding to this bilinear
       form and its internal right-hand-side linear form. */
   /** Version of the method FormLinearSystem() where the system matrix is
       returned in the variable @a A, of type OpType, holding a *reference* to
       the system matrix (created with the method OpType::MakeRef()). The
       reference will be invalidated when SetOperatorType(), Update(), or the
       destructor is called. */
   template <typename OpType>
   void FormLinearSystem(const Array<int> &ess_flux_tdof_list,
                         BlockVector &x, OpType &A, Vector &X_, Vector &B_,
                         int copy_interior = 0)
   {
      OperatorHandle Ah;
      FormLinearSystem(ess_flux_tdof_list, x, Ah, X_, B_, copy_interior);
      OpType *A_ptr = Ah.Is<OpType>();
      MFEM_VERIFY(A_ptr, "invalid OpType used");
      A.MakeRef(*A_ptr);
   }

   /// Form the linear system matrix @a A, see FormLinearSystem() for details.
   virtual void FormSystemMatrix(const Array<int> &ess_flux_tdof_list,
                                 OperatorHandle &A);

   /// Form the linear system matrix A, see FormLinearSystem() for details.
   /** Version of the method FormSystemMatrix() where the system matrix is
       returned in the variable @a A, of type OpType, holding a *reference* to
       the system matrix (created with the method OpType::MakeRef()). The
       reference will be invalidated when SetOperatorType(), Update(), or the
       destructor is called. */
   template <typename OpType>
   void FormSystemMatrix(const Array<int> &ess_flux_tdof_list, OpType &A)
   {
      OperatorHandle Ah;
      FormSystemMatrix(ess_flux_tdof_list, Ah);
      OpType *A_ptr = Ah.Is<OpType>();
      MFEM_VERIFY(A_ptr, "invalid OpType used");
      A.MakeRef(*A_ptr);
   }

   /** @brief Not available, use RecoverFEMSolution(const Vector &, const
       BlockVector &, BlockVector &) instead. */
   void RecoverFEMSolution(const Vector &X, const Vector &b, Vector &x) override
   { MFEM_ABORT("This class uses BlockVectors instead of Vectors."); }

   /// Recover the solution of a linear system formed with FormLinearSystem().
   /** Call this method after solving a linear system constructed using the
       FormLinearSystem() method to recover the solution as a GridFunction-size
       vector in @a x. Use the same arguments as in the FormLinearSystem() call.
   */
   virtual void RecoverFEMSolution(const Vector &X, const BlockVector &b,
                                   BlockVector &x);

   /// Recover the solution of a linear system formed with FormLinearSystem().
   /** Call this method after solving a linear system constructed using the
       FormLinearSystem() method to recover the solution as a GridFunction-size
       vector in @a x. Use the same arguments as in the FormLinearSystem() call.
   */
   virtual void RecoverFEMSolution(const Vector &X, BlockVector &x);

   /// Reconstruct the total flux from the provided hybridized solution.
   /** The total flux function is continuous and its finite element space is
       assumed to have equal number of DOFs at faces as the trace variable.
       The definition of the total flux inside the elements is deduced from
       the potential integrators used. If no finite element space is assigned
       to the grid function, Raviart-Thomas space is constructed and owned by
       the function, with `vdim` equal to the potential's.

       @note **Systems.** Both this and ReconstructFluxAndPot() below are
       general in `vdim`, and the potential's `vdim` is what the number of
       fields is read from. The trace space must carry the same number; the
       flux may carry it either way and which one is read from its range type,
       `neq*dim` on a scalar-range space (L2, H1) and `neq` on an H(div) one.
       Blocks are laid out as the rest of the branch lays them out -- field
       outermost -- which is what GetElementVDofs() and GetFaceVDofs() produce
       locally whatever the space's Ordering is, so neither ordering is
       required or special-cased. */
   void ReconstructTotalFlux(const BlockVector &sol, const Vector &sol_r,
                             GridFunction &ut) const;

   /// Reconstruct the flux, potential and traces from solution and total flux.
   /** The reconstructed quantities are in finite element spaces of one order
       higher than the original spaces. If no are assigned to the functions,
       they are automatically constructed from the primary ones and owned by
       the functions, carrying the same number of fields.

       For a system the local problem is closed by **one average per field**,
       each in that field's own block of rows -- see the note in the body,
       which says why the count and the placement are both forced rather than
       chosen. Measured on a block-diagonal two-field problem at k = 1 and
       k = 2, the postprocessed potential gains a full order over the computed
       one in every field, and field 0 of a system reproduces the same field
       solved alone to the linear solver's tolerance.

       @note **A system with a solution-dependent flux law needs a
       discontinuous flux space.** The law is lifted onto the enriched space by
       freezing it at the computed potential, and FrozenDualFluxCoefficient is
       neq*dim square -- which is what the VectorMassIntegrator a scalar-range
       flux space takes wants, and not what VectorFEMassIntegrator wants, that
       reading a dim-square coefficient and returning an ndof-square block. At
       neq > 1 on an H(div) flux the element matrix therefore came out neq
       times too small in each direction and the local solve ran off the end of
       it; it is a loud refusal now. A block-diagonal wrapper is not the
       repair, because the law couples the fields and the coupled vector-FE
       mass it would need does not exist in the tree. The discontinuous flux
       space has this at every neq, measured on the coupled nonlinear
       manufactured problem in tests/unit/fem/test_mixed_system_nonlinear_mms.cpp:
       k+1 in the computed potential going to k+2 in the postprocessed one, in
       both fields, at k = 1 and k = 2.

       @note **THE ENRICHED TRACE IS WHICHEVER ELEMENT VISITED THE FACE LAST,
       and nothing said so before this note.** Each element solves a local
       problem whose trace is free on every one of its faces, boundary faces
       included, so the two elements either side of an interior face each
       produce a value for that face's enriched trace dofs -- and the scatter
       ASSIGNS, rather than accumulating or averaging. Measured by reversing
       the element order on one fixed solution: |u*| = 7.9321522926801267 and
       |p*| = 5.7077841841727244 are identical to seventeen digits both ways,
       while |tr*| moves 5.4581137616313953 -> 5.3635341954733962, about 2% of
       its own norm.

       The enriched FLUX shares its face dofs as well whenever its space is
       conforming -- an RT or broken-RT flux, whose enriched clone is H(div)
       too -- so formally the same "last writer wins" reaches it. **Measured,
       it does not matter there, and that is worth knowing rather than
       assuming.** Scattering from several threads on the RT configuration of
       tests/unit/fem/test_mixed_system_threaded_assembly.cpp moves the enriched
       trace by 1.0e+00 to 8.5e+07 and the enriched flux by 1.8e-15 to
       6.0e-08 -- round-off against a trace of that size. The two local
       problems disagree about the trace and agree about the flux, whose
       normal component both of them pin to the same total flux on the face.
       The enriched potential is discontinuous in every configuration and is
       exactly order independent.

       Neither trace value is more right than the other: the two local
       problems genuinely disagree on the face, that disagreement being the
       same thing that makes the postprocessed potential superconverge. What a
       caller comparing two runs needs to know is that the trace is the one
       field of the three a reordering can move by more than round-off.

       @note **Threaded, and the arrangement is FORCED by the note above.**
       The element loop runs in parallel when the hybridization is in
       MixedSystemHybridization::AssemblyMode::Threaded AND the caller has made the
       MixedSystemHybridization::SetIntegratorsThreadSafe() promise. Both, because
       this loop evaluates two LINEAR FACE integrators -- the flux
       constraint's AssembleFaceMatrix() and the potential constraint's
       AssembleHDGFaceMatrix() -- which MultNL()'s audit behind that flag
       never covered, so a caller who has promised only for that loop has not
       promised for this one. Without the promise this routine is exactly the
       serial loop it always was, whatever the mode.

       Because the writes are order dependent, **no colouring can reproduce
       the serial answer** -- a colouring changes which element writes last,
       which changes the trace. So the routine SOLVES in parallel and REPLAYS
       the writes serially in element order, a chunk of elements at a time so
       that the buffered local solutions are bounded rather than proportional
       to the mesh. That is bit for bit the serial result at every thread
       count, pinned by "The threaded rich reconstruction is bit-for-bit the
       serial one" in tests/unit/fem/test_mixed_system_threaded_assembly.cpp. Move
       the scatter inside the parallel region and that case fails on the
       enriched trace and on nothing else -- 7.7e-02 at two threads on the
       smallest DG configuration it carries, with the total flux, the enriched
       flux and the enriched potential all still bit-identical.

       **Measured, MKL pinned to one thread and OMP_WAIT_POLICY=passive**, on
       DG quadrilaterals and hexahedra, speedup of the whole routine against
       the serial mode:

           2-D  64^2  k=2   4096 el   0.99  1.74  2.63  4.65 x
           2-D  96^2  k=1   9216 el   0.92  1.79  2.29  3.47 x
           3-D  12^3  k=2   1728 el   0.98  1.61  3.03  4.54 x
                                      nt=1     2     4     8

       The one-thread column is a TAX, not noise: entering a parallel region
       and rebuilding the per-thread workspace costs 1-8% and the same tax is
       recorded on the NPC traversal. The k=1 row scales worst because the
       serial replay is a larger share of a cheaper solve, which is the
       Amdahl bound this arrangement buys the bit-for-bit answer with.

       MixedSystemHybridization::ReconstructTotalFlux(), the other half of
       Reconstruct(), is threaded the same way (that sentence used to say it
       was serial, and had not been true for some time).

       **Under AssemblyMode::Batched both halves are kernels**, where the
       configuration allows: ReconstructFluxAndPotBatched() for this one and
       MixedSystemHybridization::ReconstructTotalFluxBatched() for the total flux.
       Under a Device, where these host loops run on one core, that is the
       route: on meq's problem shape, 103k triangles at k = 2 on an RTX 2070,
       the two halves went from 4.8 s and 10.1 s to 0.55 s and 1.4 s, and what
       is left is mostly the host's evaluation of a FunctionCoefficient and
       of the stabilization hook at the face points. CanBatchReconstruction()
       says, after a call, which route it took. */
   void ReconstructFluxAndPot(const BlockVector &sol, const GridFunction &ut,
                              GridFunction &u, GridFunction &p, GridFunction &tr) const;

   /** @brief Whether the LAST ReconstructFluxAndPot() into these grid
       functions took the batched route, ReconstructFluxAndPotBatched().

       Asked after the call, because the call is what builds the enriched
       spaces and the reconstruction form it asks about. Under
       AssemblyMode::Batched on the hybridization; see
       ReconstructionCanBatch() for the rest. */
   bool CanBatchReconstruction(const GridFunction &ut, const GridFunction &u,
                               const GridFunction &p,
                               const GridFunction &tr) const;

   /// Reconstruct all quantities from hybridized solution.
   /** The reconstruction combines the reconstruction of the total flux through
       ReconstructTotalFlux() and the primary quantities through
       ReconstructFluxAndPot(). See them for details.
    */
   void Reconstruct(const BlockVector &sol, const Vector &sol_r, GridFunction &ut,
                    GridFunction &u, GridFunction &p, GridFunction &tr) const
   {
      ReconstructTotalFlux(sol, sol_r, ut);
      ReconstructFluxAndPot(sol, ut, u, p, tr);
   }

   /** @brief ReconstructFluxAndPot() with a solution-dependent flux law's
       frozen tables evaluated ON THE DEVICE by the caller's @a law: meq's
       request (3).

       Where the flux mass is a law (a MixedConductionNLFIntegrator on the
       block nonlinear form and no flux mass form), the reconstruction
       freezes it at the computed potential p_h: the mass weighs the law's
       Jacobian in the flux at zero flux, K(x, p_h(x)), and the flux rows'
       right-hand side carries its value at zero flux, g(x, p_h(x)) -- see
       FrozenDualFluxCoefficient and FrozenDualFluxOffsetCoefficient. Both are
       host virtuals, called per point. With @a law, the batched route
       (CanBatchReconstruction()) instead tabulates the points of the flux
       mass's rule and p_h at them on the device, and calls

           law(e, q, x, p, K, g)   // MFEM_HOST_DEVICE; see MixedSystemFluxLawEval()

       once per point in a kernel, e the element, q the point, x its sdim
       coordinates, p the potential there; the law writes K (n x n,
       column-major, K[k + n*l] = d(dual flux)_k / d(flux)_l) and g (n), both
       zeroed beforehand, n = dim for the one field the batched route takes.
       The library forms the mass weights and the load from them on the
       device, and the local problems proceed as before. Nothing the law
       returns goes through the host.

       It is the law at the SAME linearisation the host route takes (at zero
       flux, at p_h), so the two agree to round-off when the law is the
       MixedFluxFunction's; pinned by "The batched reconstruction takes a
       frozen flux law from the caller's device callable".

       @returns whether @a law was evaluated. False when the flux mass is no
       law (then there is nothing to freeze and @a law is not needed), when
       the reconstruction takes the per-element route, or when the batched
       route cannot tabulate (see FluxLawTable()); in each of those the
       result is ReconstructFluxAndPot()'s, through the host law, exactly. */
   template <typename Law>
   bool ReconstructFluxAndPot(const BlockVector &sol, const GridFunction &ut,
                              GridFunction &u, GridFunction &p, GridFunction &tr,
                              Law law) const
   {
      MixedSystemFluxLawSeam seam(law);
      ReconstructFluxAndPotOn(sol, ut, u, p, tr, NULL, NULL, &seam);
      return seam.used;
   }

   /// Reconstruct() with the frozen flux law from @a law; see
   /// ReconstructFluxAndPot(..., Law).
   template <typename Law>
   bool Reconstruct(const BlockVector &sol, const Vector &sol_r, GridFunction &ut,
                    GridFunction &u, GridFunction &p, GridFunction &tr,
                    Law law) const
   {
      ReconstructTotalFlux(sol, sol_r, ut);
      return ReconstructFluxAndPot(sol, ut, u, p, tr, law);
   }

   /** @brief Reconstruct() on the elements of @a elems only.

       The local problems of the listed elements are solved, and the total
       flux is reconstructed on their faces and interiors, which is all they
       read; every other dof of @a ut, @a u, @a p and @a tr is left as it
       was. The work is proportional to the list. On the listed elements the
       result is what Reconstruct() gives there, by the same per-element
       route (this one never takes the batched route), with
       MixedSystemHybridization::SetLocalRefinement() respected.

       **An element's reconstruction reads a PATCH, not the element alone**:
       the total flux on a face is formed from both elements beside it (their
       fluxes and potentials) and the face's trace. A caller that changes the
       state on a neighbour changes this element's answer. */
   void ReconstructElements(const BlockVector &sol, const Vector &sol_r,
                            const Array<int> &elems, GridFunction &ut,
                            GridFunction &u, GridFunction &p,
                            GridFunction &tr) const;

   /** @brief The reconstruction on @a elems as an explicit element-local
       operator, for evaluating it cheaply and for its transpose.

       For each listed element @a e it builds the dense matrix R_e and the
       offset c_e with (u*, p*) on e = R_e x_in + c_e, where x_in are the
       entries of the state (@a sol's flux and potential blocks, and @a sol_r)
       that e's reconstruction reads -- its own and its face neighbours' flux
       and potential, and the trace on its faces -- and the outputs are e's
       entries of @a u and @a p (the enriched flux and potential; created as
       Reconstruct() creates them if they have no space). See
       MixedSystemReconstructionOperator for how to apply it on a device, transposed
       or not.

       **What R_e is.** It is built at the state (@a sol, @a sol_r) by
       probing: the element's local matrix, and a frozen flux law's value at
       zero flux, are taken at that state and held, and the inputs are
       perturbed one at a time through the total flux and the local load.
       R_e is therefore the derivative of the reconstruction with its local
       matrix and its flux-law offset FROZEN at the state -- the exact
       derivative wherever neither depends on the potential (a bilinear flux
       mass and no potential-dependent integrator on the local problem), the
       frozen-coefficient linearisation otherwise. The total flux must be
       affine in the state (the identity, or a convective flux with a given
       velocity); a nonlinear one (a HyperbolicFormIntegrator's flux
       function) is refused: one extra probe along a random direction checks
       it, and aborts with a message if the map is not affine to round-off.

       Cost: one restricted reconstruction per input of each listed element
       (about 80 at k = 2 on triangles), on the host. Respects
       MixedSystemHybridization::SetLocalRefinement(). @a ut, @a u, @a p and @a tr
       are written on the listed elements as ReconstructElements() writes
       them, at the state. */
   void BuildReconstructionOperator(const BlockVector &sol,
                                    const Vector &sol_r,
                                    const Array<int> &elems, GridFunction &ut,
                                    GridFunction &u, GridFunction &p,
                                    GridFunction &tr,
                                    MixedSystemReconstructionOperator &op) const;

   /** @brief The derivative of Reconstruct() along one or more directions
       of the hybridized state, with a stabilization that depends on the
       state: meq's request (HDG-RECONSTRUCT-TAU-DERIVATIVE).

       Reconstruct() reads the potential constraint's stabilization tau at
       the state (frozen there: an IsConstant() stabilization on this route,
       MixedSystemHybridization::FreezeFaceStabilization() on the batched one), and
       both of its halves are LINEAR in tau: the total flux through the
       constraint's face vector, the local problems through its face blocks.
       So with T and A(tau) the total flux map and an element's local matrix,
       y0 the element's OWN local solution at the state (its own enriched
       trace on each of its faces, not the face's last writer),

           dut = T(tau0)[dx] + T_tau[x0] dtau
           A(tau0) dy = b(dut, dp_avg) - A_tau(dtau) y0

       where T_tau and A_tau are the constraint's face vector and blocks with
       the stabilization replaced by dtau. Both are evaluated by the
       constraint's own integrators: an HDGDiffusionIntegrator's face terms
       are `face_w s (u - uhat)` and nothing else, so with s := dtau they are
       exactly the derivative, with no difference taken.

       Writes the state's reconstruction into @a ut, @a u, @a p and @a tr,
       as Reconstruct() would, and each direction's tangent into its outputs.
       One local matrix per element serves the state and every direction.
       MixedSystemHybridization::SetLocalRefinement() is respected: each direction
       takes the one refinement pass Reconstruct() takes, with
       `A_tau(dtau) y0` accumulated in double.

       **This overload is the per-element route**, and takes dtau from
       MixedSystemTangentDirection::dtau, a host stabilization per direction. It
       runs serially, stores every element's local matrix and local solution
       for the call, and factors each element's matrix once per direction.
       See the overload with callables for the batched one.

       What it holds: everything the local problem reads other than tau is
       held at the state -- in particular a frozen nonlinear potential
       block, which Reconstruct() of the direction would take at the
       direction. With every dtau null the tangent is therefore Reconstruct()
       of the direction with its local matrices taken at the state, which
       where nothing else depends on the state is Reconstruct() of the
       direction to the bit.

       Refused: a frozen flux law (its own tangent is a separate request), a
       nonlinear total flux law (a HyperbolicFormIntegrator), and -- where a
       direction has a dtau -- a potential constraint holding anything but
       HDGDiffusionIntegrators with a stabilization. */
   void ReconstructTangent(const BlockVector &sol, const Vector &sol_r,
                           GridFunction &ut, GridFunction &u, GridFunction &p,
                           GridFunction &tr,
                           std::vector<MixedSystemTangentDirection> &dirs) const;

   /** @brief ReconstructTangent() with dtau formed on the DEVICE from the
       caller's callables: the batched route.

       @a tau is the live stabilization's callable, as NPCResidual() and
       FreezeFaceStabilization() take it, and is called at the state with its
       derivative pointers set. @a extra is called as

           real_t extra(const HDGFacePoint &pt, int dir)   // MFEM_HOST_DEVICE

       at every point of both tables for every direction @a dir, @a pt
       carrying the STATE's values, and returns the part of dtau that is not
       through the solution at the point -- meq's labels and profile
       parameters, which move tau with no du. At each point

           dtau = (ds/du) du + (ds/duhat) duhat + extra(pt, dir),

       du and duhat the direction's potential and trace there. That is
       formed at the reconstruction's points (the local problems, whose
       table this call freezes at the state as FreezeFaceStabilization()
       does, and leaves frozen) and at the seam's (the total flux, which on
       this route is a device pass over the live constraint; see
       MixedSystemHybridization::ReconstructTotalFluxLiveBatched() -- so the state's
       total flux here agrees with Reconstruct()'s host loop to round-off,
       not to the bit). Every element's local matrix is factored once, in
       batches, and serves the state and every direction.

       Where the batched route declines -- no seam
       (MixedSystemHybridization::CanBatchFaceStabilization()), the reconstruction
       not batchable (CanBatchReconstruction()'s conditions), a total flux
       law that is not the identity, a frozen flux law -- this is the
       per-element overload, which then needs every direction's
       MixedSystemTangentDirection::dtau. @returns whether the batched route ran. */
   template <typename Stab, typename Extra>
   bool ReconstructTangent(const BlockVector &sol, const Vector &sol_r,
                           GridFunction &ut, GridFunction &u, GridFunction &p,
                           GridFunction &tr,
                           std::vector<MixedSystemTangentDirection> &dirs,
                           Stab tau, Extra extra) const
   {
      MixedSystemHybridization *h = hybridization.get();
      HDGFaceStabWork ws, wr;
      if (h && h->TangentStatePrepare(sol.GetBlock(1), sol_r, ws, wr))
      {
         HDGFaceStabilizationEval(ws, tau);
         HDGFaceStabilizationEval(wr, tau);
         h->TangentStateFinish();
         const int D = (int)dirs.size();
         std::vector<Vector> du_s(D), duh_s(D), dtau_s(D), dtau_r(D);
         Vector du_r, duh_r;
         for (int i = 0; i < D; i++)
         {
            MFEM_VERIFY(dirs[i].dsol && dirs[i].dsol_r,
                        "tangent direction " << i << " has no state direction");
            HDGFaceStabWork ks, kr;
            h->TangentDirectionPrepare(dirs[i].dsol->GetBlock(1), *dirs[i].dsol_r,
                                       ws, wr, du_s[i], duh_s[i], du_r, duh_r,
                                       dtau_s[i], dtau_r[i], ks, kr);
            HDGFaceStabilizationEval(ks, HDGTangentStab<Extra>
            {
               extra, i, ws.nq, ws.d1s, ws.d2s, du_s[i].Read(), duh_s[i].Read()
            });
            HDGFaceStabilizationEval(kr, HDGTangentStab<Extra>
            {
               extra, i, wr.nq, wr.d1s, wr.d2s, du_r.Read(), duh_r.Read()
            });
         }
         if (ReconstructTangentBatched(sol, sol_r, ut, u, p, tr, dirs, du_s,
                                       duh_s, dtau_s, dtau_r)) { return true; }
      }
      ReconstructTangent(sol, sol_r, ut, u, p, tr, dirs);
      return false;
   }

   /// Use the stored eliminated part of the system to modify the r.h.s.
   /** @param tdofs_flux   list of flux true DOFs
       @param x            solution vector providing the true DOF values
       @param b            (true) right hand side vector
   */
   void EliminateTrueDofsInRHS(const Array<int> &tdofs_flux,
                               const BlockVector &x, BlockVector &b);

   /// Use the stored eliminated part of the system to modify the r.h.s.
   /** @param vdofs_flux   list of flux VDOFs (non-directional, i.e. >= 0)
       @param x            solution vector providing the VDOF values
       @param b            right hand side vector
   */
   void EliminateVDofsInRHS(const Array<int> &vdofs_flux,
                            const BlockVector &x, BlockVector &b);

   /// Operator application
   void Mult (const Vector & x, Vector & y) const override;

   /// Evaluate the gradient operator at the point @a x.
   /** Can be used only after Finalize() without enabled hybridization or
       reduction. */
   Operator &GetGradient(const Vector &x) const override;

   /// Return the associated flux FE space.
   FiniteElementSpace *FluxFESpace() { return fes_u; }
   /// Read-only access to the associated flux FiniteElementSpace.
   const FiniteElementSpace *FluxFESpace() const { return fes_u; }

   /// Return the associated potential FE space.
   FiniteElementSpace *PotentialFESpace() { return fes_p; }
   /// Read-only access to the associated potential FiniteElementSpace.
   const FiniteElementSpace *PotentialFESpace() const { return fes_p; }

   /** @brief Update the FiniteElementSpace%s and delete all data associated
       with the old ones. */
   virtual void Update();

   /// Destroys the form.
   virtual ~MixedSystemForm() = default;
};

/** @brief MixedSystemForm::Reconstruct() on a list of elements as explicit
    element-local affine maps, built by MixedSystemForm::BuildReconstructionOperator()
    and applied here, forward or transposed, on whatever Device is configured.

    For listed element i the map is y_i = R_i x_i + c_i. Its inputs x_i are
    raw entries of the STACKED state [flux | potential | trace] -- the
    solution's flux block, its potential block and the hybridized trace, in
    that order, by storage index -- and its outputs y_i raw entries of the
    stacked [u* | p*], the enriched flux and potential. Indices are storage
    indices, not signed vdofs: the probe that built R_i perturbed storage.

    Mult() writes only the listed elements' outputs. MultTranspose() applies
    the transpose of the LINEAR part, sum_i R_i^T w_i, which is what a caller
    chaining the derivative of a functional of (u*, p*) needs; the offsets c_i
    do not enter it. Inputs are shared between elements of the list wherever
    two listed elements are neighbours, so MultTranspose() colours the list
    (no two elements of a colour share an input) and launches the colours in
    turn: the sums are in a fixed order and the result repeats to the bit on
    any device.

    The operator is the reconstruction AT THE STATE it was built at: see
    MixedSystemForm::BuildReconstructionOperator() for what is frozen there. */
class MixedSystemReconstructionOperator
{
   friend class MixedSystemForm;

   Array<int> elems;
   Array<int> in_offsets, out_offsets, R_offsets;
   Array<int> in_idx, out_idx;
   Vector R, c;
   int n_u = 0, n_p = 0, n_r = 0, n_us = 0, n_ps = 0;
   /// MultTranspose()'s colouring of the list; built by the builder.
   Array<int> colour_order, colour_offsets;

public:
   /// The listed elements, in the order the per-element data follow.
   const Array<int> &GetElements() const { return elems; }

   /** @brief Element @a i's matrix R_i (outputs by inputs), its offset c_i,
       and the stacked storage indices of its inputs and outputs. */
   void GetElementMatrix(int i, DenseMatrix &Ri, Vector &ci,
                         Array<int> &in, Array<int> &out) const;

   /** @brief y = R x + c on the listed elements: reads @a sol's flux and
       potential blocks and @a sol_r, writes the listed elements' entries of
       @a us and @a ps (the enriched flux and potential) and nothing else. */
   void Mult(const BlockVector &sol, const Vector &sol_r, Vector &us,
             Vector &ps) const;

   /** @brief g = sum_i R_i^T w_i, the transpose of the linear part, from
       weights @a w_us and @a w_ps on the enriched flux and potential (only
       the listed elements' entries are read) into @a g_sol's flux and
       potential blocks and @a g_r, which are SET (zero where no listed
       element reads). */
   void MultTranspose(const Vector &w_us, const Vector &w_ps,
                      BlockVector &g_sol, Vector &g_r) const;
};

} // namespace mfem

#endif // MFEM_MIXED_SYSTEM_FORM
