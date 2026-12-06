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

#include "mixed_system_hybridization.hpp"
#include "bilininteg_hdg.hpp"
#include "../nonlininteg_mixed.hpp"
#include "../../linalg/batched/batched.hpp"
#include "../../general/forall.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <map>
#include <typeinfo>
#include <vector>
#ifdef MFEM_USE_OPENMP
#include <omp.h>
#endif

#include "../../mesh/segment.hpp"
#include "../../mesh/triangle.hpp"
#include "../../mesh/quadrilateral.hpp"

namespace mfem
{

namespace
{

/** @brief Pick the store a BATCHED route should read the (1,0) block from:
    @a bg when the Jacobian's (1,0) block is live, and the linear @a bf
    otherwise.

    The batched mirror of MixedSystemHybridization::GetGradBMatrix(), and it exists
    for the same reason -- one funnel, so a site that forgets the distinction
    cannot exist. Only the NON-transposed use of B takes this. The transposed
    one is the (0,1) block, which carries its own addend in Bnl_data and must
    not be handed this one as well; the dense MultInv() holds two views for
    exactly that reason and the batched route holds two tensors. */
inline const Vector &GradBStore(bool gradient, bool bg_empty,
                                const Vector &bg, const Vector &bf)
{
   return (gradient && !bg_empty) ? bg : bf;
}

} // anonymous namespace

MixedSystemHybridization::MixedSystemHybridization(FiniteElementSpace *fes_u_,
                                                   FiniteElementSpace *fes_p_,
                                                   FiniteElementSpace *fes_c_,
                                                   bool bsymmetrize)
   : Hybridization(fes_u_, fes_c_),
     fes_p(*fes_p_), bsym(bsymmetrize)
{
#ifdef MFEM_USE_MPI
   pfes = dynamic_cast<ParFiniteElementSpace*>(&fes);
   pfes_p = dynamic_cast<ParFiniteElementSpace*>(&fes_p);
   c_pfes = dynamic_cast<ParFiniteElementSpace*>(&c_fes);
#endif
   SetLocalNLSolver(LSsolveType::LBFGS);
   SetLocalNLPreconditioner(LPrecType::GMRES);
   // Through SetAssemblyMode() rather than assigned, so that a default the
   // build cannot honour is refused here exactly as a direct request is.
   if (GetDefaultAssemblyMode() != AssemblyMode::Serial)
   {
      SetAssemblyMode(GetDefaultAssemblyMode());
   }
}

namespace
{
/// SetDefaultAssemblyMode()'s, file-local so that it is in no object's layout.
MixedSystemHybridization::AssemblyMode default_asm_mode =
   MixedSystemHybridization::AssemblyMode::Serial;
}

void MixedSystemHybridization::SetDefaultAssemblyMode(AssemblyMode mode)
{
   default_asm_mode = mode;
}

MixedSystemHybridization::AssemblyMode
MixedSystemHybridization::GetDefaultAssemblyMode()
{
   return default_asm_mode;
}

/** @brief Zero @a n entries at @a d, on the device when @a on_dev. A free
    function for the nvcc reason on TransposeBlocksScaled(); the two
    overloads below hand it the pointer their container's Write() returns,
    which is what marks the zeroed side as the only valid one.

    With @a threads -- the callers pass ThreadHostLoops() -- a host zero runs
    as one OpenMP region. The arrays Init() zeroes are fresh, so the zero is
    their first touch: page faults, not stores, and they are what is left of
    EnableHybridization() once ConstructC()'s face loop is threaded (MEQ's
    request, 2026-12-03: A, B, D, E, G and C were about a third of the call
    at eight threads). A zero is the same bits however it is split. Never
    from inside a region: the lazy AllocD() in AssemblePotMassMatrix() can be
    reached from an element loop, and there the zero stays serial. */
static void HDGZeroBlockData(real_t *d, int n, bool on_dev, bool threads)
{
#ifdef MFEM_USE_OPENMP
   if (threads && !on_dev && !omp_in_parallel())
   {
      #pragma omp parallel for schedule(static)
      for (int i = 0; i < n; i++) { d[i] = 0.0; }
      return;
   }
#else
   MFEM_CONTRACT_VAR(threads);
#endif
   mfem::forall_switch(on_dev, n, [=] MFEM_HOST_DEVICE (int i) { d[i] = 0.0; });
}

/// A local block array, zeroed where the next writer will write it.
static void HDGZeroBlocks(Vector &a, bool on_dev, bool threads = false)
{
   HDGZeroBlockData(a.Write(on_dev), a.Size(), on_dev, threads);
}

/// The same for Hybridization::Af_data, which is an Array<real_t>.
static void HDGZeroBlocks(Array<real_t> &a, bool on_dev, bool threads = false)
{
   HDGZeroBlockData(a.Write(on_dev), a.Size(), on_dev, threads);
}

/** @brief `dst = src` for a backup of a local block array, on the device when
    @a src is valid there. Finalize() takes these just before the blocks are
    factored in place, and on the batched route both the factorisation and
    the consumers of the backup are kernels. A host copy then wrote the
    backup into fresh host pages (meq's ff3: 118 MB for A), and the first
    kernel to read it uploaded it again. A device copy leaves the backup valid
    on the device only. Its host readers sync for themselves:
    SyncLocalBlocksToHost() reads both backups, and CopyLinearGradBlocks()
    takes HostRead(). */
template <typename T>
static void HDGCopyBlocks(const T &src, T &dst)
{
   if (!src.GetMemory().DeviceIsValid()) { dst = src; return; }
   const int n = src.Size();
   dst.SetSize(n);
   dst.Write();   // the destination's valid side, before the copy picks one
   dst.GetMemory().CopyFrom(src.GetMemory(), n);
}

/** @brief The connectivity TraceAssemblyMode::Batched assembles against.

    Cached behind a pointer so that adding to it costs no rebuild anywhere;
    see the declaration. Every array here is a function of the mesh and the
    trace space, and BuildTraceHMap() carries the argument for why the
    PATTERN can be too. */
/** @brief The element-blocked face blocks LinearResidualBatched() multiplies,
    gathered ONCE rather than per residual evaluation, plus that routine's
    per-call workspace.

    **TWO costs sank this route, each about the size of the element loop's
    entire work, and removing either one alone left it a regression.** That is
    the finding, and it corrects an earlier note here that named only the
    first.

    The gather. Ct, E, G and H live at per-face offsets whose stride is NOT
    uniform -- a boundary face's Ct block is (na, nc) where an interior face's
    is (2na, nc) -- so a BatchedLinAlg tensor over them needs a gather, and
    the element-blocked (na, T) form needs one regardless because an element's
    faces are not adjacent in those arrays. Per call that is
    na*T*NE + 2*nd*T*NE + T*T*NE doubles moved, about 40 MB at order 3.

    The workspace. Eight Vectors of na*NE / nd*NE / T*NE, constructed and
    destroyed per evaluation -- 4.7 MB of new/delete at order 3 on 48x48
    quads. They are held here now and only SetSize()d.

    Measured on a linear NPC residual, 48x48, 20 evaluations, against the
    element loop (seconds; the ratio is the element loop over this route):

        order      cached+held   gather per call   element loop
        1 quad       0.0123          0.0633           0.1170     9.5x / 1.8x
        1 tri        0.0191          0.1183           0.1860     9.7x / 1.6x
        2 quad       0.0662          0.2608           0.1727     2.6x / 0.66x
        2 tri        0.0695          0.2865           0.2590     3.7x / 0.90x
        3 quad       0.1885          0.6883           0.2952     1.6x / 0.43x
        3 tri        0.1639          0.5432           0.3729     2.3x / 0.69x

    The middle column is this cache disabled with the workspace still held:
    a regression from order 2 up, which is what says the gather is real. The
    earlier numbers, 0.62x and 0.42x, were taken with BOTH costs present and
    were attributed here to the gather alone -- caching it moved them to
    0.60x and 0.45x, i.e. not at all, and only hoisting the allocations
    turned the route around. **When two costs are the same size, fixing one
    and re-measuring looks exactly like fixing nothing.**

    **Valid until Reset(), and that is exact rather than hopeful.** The route
    fires only when every integrator is linear, and in that case E, G and H
    are written by AssemblePotHDGFaces() at assembly time and by nothing
    afterwards -- ConstructGrad()'s writes to them are inside `if (c_nlfi_p)`
    and `if (c_nlfi)`, both of which CanBatchLinearResidual() refuses. Ct is
    built once in ConstructC(). Re-assembly goes through Reset(), which clears
    this. */
struct MixedSystemHybridization::ResidualCache
{
   int nf{0}, nc{0}, na{0}, nd{0};
   Array<int> face_map;              ///< BuildElementHFaceMap()'s, with H
   Vector Ct_all, E_all, G_all, H_all;

   /** @brief The element matrices of a "nonlinear" form whose integrators are
       all BilinearFormIntegrators, assembled ONCE.

       `BilinearFormIntegrator` derives from `NonlinearFormIntegrator`, and
       its AssembleElementVector() assembles the element matrix and multiplies
       -- "general but not efficient", says its own comment. So a caller that
       puts a VectorMassIntegrator on the flux mass NONLINEAR form, which
       convdiff and anisodiff both do, re-assembles a constant matrix on every
       residual evaluation. Assembled here once instead.

       Kept SEPARATE from Af_lin_data / Df_lin_data deliberately:
       ConstructGrad() and AddMultA()/AddMultDE() handle m_nlfi_u and
       m_nlfi_p on their own branch, so merging would double-count on every
       route that is not this one. Empty when the slot is absent.

       Worth, measured on the same fixture as the table above with the mass
       terms moved to the nonlinear slots -- which is `convdiff -nl`'s shape
       and where the route refused outright before: 14.2x, 13.4x, 4.5x, 5.4x,
       3.9x, 6.0x over orders 1-3 on quads and triangles. Larger than the
       linear case because the loop it replaces was re-assembling the element
       matrix as well as multiplying by it. */
   Vector Au_all, Dp_all;

   /// Per-call workspace, held here so a residual evaluation allocates
   /// nothing: eight Vectors of na*NE / nd*NE / T*NE, which at order 3 on
   /// 48x48 quads is 4.7 MB of new/delete per call.
   Vector u_all, p_all, bu_all, bp_all, x_all, ru_all, rp_all, y_all;

   /** @brief The quadrature tables NonlinearResidualBatched()'s kernel reads,
       built once and only when that route is asked for.

       One shape table for the mesh, which is what the single-geometry
       single-dof-count condition buys, against per-element coordinates and
       weights. @a q_nq is zero until they are built. */
   int q_nq{0}, q_dim{0};
   Vector q_shape, q_coord, q_weight;

   /** @brief The flux-law seam's tables (CanBatchFluxLaw()): the flux and
       potential reference shapes at the MixedConductionNLFIntegrator's rule,
       and the points and weights there. @a fl_nq is zero until built. */
   int fl_nq{0};
   Vector fl_shape_u, fl_shape_p, fl_coord, fl_weight;

   /** @brief The caller's face stabilization seam: every (element, local
       face) pair's points, tabulated once by BuildFaceStabTables(), and the
       per-call state and stabilization. See CanBatchFaceStabilization().

       @a state is 0 until asked, 1 when built and -1 when refused, so a
       refusal is asked once. Pairs are `e*nf + lf`, NP = NE*nf, and every
       (nq, NP) table is point-major. */
   struct FaceTables
   {
      int state{0}, nq{0}, dim{0};
      const IntegrationRule *ir{nullptr};
      Array<int> el, face, active;   ///< (NP)
      /// (NP) offsets of the pair's own E and G blocks, and of its face's H.
      Array<int> Eo, Go, Ho;
      /// The faces that carry the term, each with its one or two pairs in
      /// ascending element order (-1 where there is no second): H is summed
      /// per face in that order, so it does not depend on thread timing.
      Array<int> hface_pairs;        ///< (2, n_hfaces)
      Vector coord;                  ///< (dim, nq, NP)
      Vector facew, sdiff, un;       ///< (nq, NP)
      Vector sel;                    ///< (nq, nd, NP)
      Vector str;                    ///< (nq, nc), one table
      Vector u, uhat, s, d1s, d2s;   ///< (nq, NP), per call
      /// (nq, NP) the caller's ds/dtau_K, and its element gradient (nd, NE),
      /// for the next FaceStabGradFinish() only; see FaceStabElementPrepare().
      Vector dsK;
      const Vector *tau_grad{nullptr};
   };
   /// The residual's and the gradient's faces.
   FaceTables fs;
   /** The reconstruction's: every face of every element with the INTERIOR
       integrator, as MixedSystemForm::ReconstructFluxAndPot() applies the live
       constraint, and the stabilization frozen in its @a s when
       @a fr_frozen; see FreezeFaceStabilization(). */
   FaceTables fr;
   bool fr_frozen{false};

   /** @brief SetCompensatedResidual()'s state. The potential and trace rows
       leave ResidualRowsBatched() as unevaluated pairs (hi, lo), their sum
       the row to about twice real_t's precision; rp_all and y_all are then
       ZEROED, so whatever is added after (the caller's integrand, the face
       stabilization seam, a caller's element term) lands in them alone, and
       NonlinearResidualFinish() folds them into the pair by a compensated
       sum before the one rounding. The flux row has no later term and is
       rounded where it is formed. */
   Vector rp_hi, rp_lo, y_hi, y_lo;
   /** The trace scatter's inverse: trace L-dof t receives the element slots
       tr_slot[tr_ptr[t]] .. tr_slot[tr_ptr[t+1]-1], in increasing slot
       order, so the compensated sum runs in one fixed order and needs no
       atomic. Built on first use from el_c_dofs. */
   Array<int> tr_ptr, tr_slot;
   /** Set by a compensated NonlinearResidualFinish() that folded the
       skeleton load into the trace sum, so that NPCResidualFinish() does not
       subtract it a second time in plain arithmetic; cleared there. */
   bool trace_rhs_folded{false};
   /// rp/y pairs left by ResidualRowsBatched(), for the next Finish.
   bool pairs{false};
};

struct MixedSystemHybridization::TraceHMap
{
   int nf{0};        ///< faces per element, one count for the whole mesh
   int nc{0};        ///< trace vdofs per face, one count for the whole mesh
   int NF{0};        ///< faces in the mesh
   int NE{0};        ///< elements in the mesh
   int ncdofs{0};    ///< rows of H, and c_fes.GetVSize()
   int nnz{0};       ///< nonzeros of the structural pattern

   /// (NF*nc) the global trace vdof of each (face, local dof).
   Array<int> face_dofs;
   /// (NE*nf) the global face of each (element, local face).
   Array<int> el_face;
   /** @brief (ncdofs+1) the CSR row offsets, in row order, and (nnz) the
       column indices: the whole pattern, built once and copied into each
       matrix the mode assembles.

       Built on the host, once per mesh; building it as a kernel would save
       nothing measurable. **Where each matrix's copy of it lives is
       BuildTraceHPattern()'s question, not this one's.** Both arrays keep a
       valid host copy for the whole life of the map, since nothing writes
       them after this, and a device copy once something has read them
       there: the scatter kernel reads @a I, and a gradient's pattern is
       copied from the device copies of both.

       This used to say that the pattern never left the host because "every
       consumer of the assembled matrix wants it on the host anyway". That
       stopped being true when SetDiagIdentity() and the essential-row
       elimination became HDGTraceDiagIdentity() and HDGTraceEliminateRows(),
       and it was never true of cuDSS. A host pattern in every gradient then
       cost one upload of @a I and @a J per linearisation, which meq measured:
       12 x 1,310,436 B of @a J under ReducedGradient() on a 4848-triangle
       k = 2 mesh. */
   Array<int> I, J;
   /** @brief (NE*nf*nf) where element @a el's (f1 columns, f2 rows) block
       goes, as `2*slot + side`: @a slot is the position of f1 in f2's @a nb
       list, and @a side is 0 when @a el is the lowest-numbered element
       contributing to that (face, face) pair and 1 when it is the other one.
       Indexed `(el*nf + lf2)*nf + lf1`. */
   Array<int> el_slot;
};

/** @brief What the element-major NPC traversal reads besides the blocks
    themselves; see CanBatchNPCTraversal().

    Offsets and a mask, never values: the face blocks are read where they
    live at every call, because E and G move under FaceConstraintMode::Live.
    Built on the host once, like every other connectivity map here. */
struct MixedSystemHybridization::NPCTraversalMap
{
   bool ok{false};
   int nf{0}, nc{0}, na{0}, nd{0};
   /// BuildElementHFaceMap()'s, without H: per (element, local face), the
   /// offset of this element's side into Ct_data and into E_data / G_data.
   Array<int> face_map;
   /// (NE*nf) 1 where TraceRowIsBC() holds for the face, whose Ct^T term
   /// NPCReduce() drops.
   Array<int> bc;
   /// Per-call workspace, (n, K, NE) each, so a call allocates nothing once
   /// the column count has been seen.
   Vector ru_all, rp_all, du_all, dp_all;
};

MixedSystemHybridization::~MixedSystemHybridization()
{
   if (own_m_nlfi_u) { delete m_nlfi_u; }
   if (own_m_nlfi_p) { delete m_nlfi_p; }
   if (own_m_nlfi) { delete m_nlfi; }
   if (!extern_bdr_constr_pot_integs)
   {
      for (size_t k=0; k < boundary_constraint_pot_integs.size(); k++)
      { delete boundary_constraint_pot_integs[k]; }
      for (size_t k=0; k < boundary_constraint_pot_nonlin_integs.size(); k++)
      { delete boundary_constraint_pot_nonlin_integs[k]; }
      for (size_t k=0; k < boundary_constraint_nonlin_integs.size(); k++)
      { delete boundary_constraint_nonlin_integs[k]; }
   }
}

/** @brief A LINEAR potential face constraint.

    This may be combined with a NONLINEAR potential mass, and used not to be.
    Both this and SetPotMassNonlinearIntegrator() carried a bare MFEM_VERIFY
    refusing the combination, with no reason given; the reason was that the
    constraint's contribution to D is assembled into Df_data at assembly time
    and ConstructGrad() zeroes Df_data to make room for the nonlinear mass's
    Jacobian, so the contribution was destroyed after the first gradient.
    Finalize() now backs it up into Df_lin_data on the PotNL branch and the
    three D consumers add it as a further term rather than an alternative --
    see the comment on that backup.

    The combination is not exotic. A caller whose potential mass is nonlinear
    must put it on a NonlinearForm, and the HDG face stabilization goes on the
    SAME form; `convdiff` installs the identical HDGDiffusionIntegrator either
    way. MixedSystemForm::EnableHybridization() now routes such a constraint here,
    which assembles E, G, H and D once instead of once per element per Newton
    evaluation and makes the batched face kernel reachable on a nonlinear
    problem. */
void MixedSystemHybridization::SetConstraintIntegrators(
   BilinearFormIntegrator *c_flux_integ, BilinearFormIntegrator *c_pot_integ)
{
   c_bfi.reset(c_flux_integ);
   c_bfi_p.reset(c_pot_integ);
   c_nlfi_p.reset();
   c_nlfi.reset();
}

void MixedSystemHybridization::SetConstraintIntegrators(
   BilinearFormIntegrator *c_flux_integ, NonlinearFormIntegrator *c_pot_integ)
{
   c_bfi.reset(c_flux_integ);
   c_bfi_p.reset();
   c_nlfi_p.reset(c_pot_integ);
   c_nlfi.reset();
}

void MixedSystemHybridization::SetConstraintIntegrators(
   BilinearFormIntegrator *c_flux_integ, BlockNonlinearFormIntegrator *c_integ)
{
   c_bfi.reset(c_flux_integ);
   c_bfi_p.reset();
   c_nlfi_p.reset();
   c_nlfi.reset(c_integ);
}

void MixedSystemHybridization::SetPotConstraintNonlinearIntegrator(
   NonlinearFormIntegrator *c_pot_integ)
{
   // c_bfi_p is deliberately NOT cleared; see the doxygen. c_nlfi is, because
   // a BLOCK nonlinear face constraint writes the same E, G and H blocks and
   // the two have never coexisted -- the backup below would have to be shared
   // three ways and nothing asks for it.
   MFEM_VERIFY(!c_nlfi, "a block nonlinear face constraint and a live "
               "potential one write the same blocks; only one of them may be "
               "set");
   c_nlfi_p.reset(c_pot_integ);
}

void MixedSystemHybridization::SetFluxMassNonlinearIntegrator(
   NonlinearFormIntegrator *flux_integ, bool own)
{
   if (own_m_nlfi_u) { delete m_nlfi_u; }
   own_m_nlfi_u = own;
   m_nlfi_u = flux_integ;
}

void MixedSystemHybridization::SetPotMassNonlinearIntegrator(
   NonlinearFormIntegrator *pot_integ, bool own)
{
   // A linear constraint alongside this is supported; see
   // SetConstraintIntegrators(BilinearFormIntegrator*, BilinearFormIntegrator*).
   if (own_m_nlfi_p) { delete m_nlfi_p; }
   own_m_nlfi_p = own;
   m_nlfi_p = pot_integ;
}

void MixedSystemHybridization::SetBlockNonlinearIntegrator(
   BlockNonlinearFormIntegrator *block_integ, bool own)
{
   if (own_m_nlfi) { delete m_nlfi; }
   own_m_nlfi = own;
   m_nlfi = block_integ;
}

void MixedSystemHybridization::Init(const Array<int> &ess_flux_tdof_list)
{
   const int NE = fes.GetNE();

   if (Ct_data.Size()) { return; }

   /* **Force the trace space's face -> dof table, and it is a one-line fix to
      the largest allocation site in an HDG solve.**

      FiniteElementSpace::GetFaceDofs() has a fast path -- `if (face_dof &&
      variant == 0) { face_dof->GetRow(face, dofs); ... }` -- and a slow path
      that declares `Array<int> V, E, Eo;` fresh on every call. Nothing here
      built the table, so every GetFaceVDofs() took the slow path, and in 2D a
      face IS an edge, so Mesh::GetFaceEdges() does `edges.SetSize(1)` on two
      of those empty arrays: TWO four-byte new[]/delete[] per call. This class
      asks per (element, local face) per residual and per gradient, from
      MultNL(), ScatterElementH(), NPCReduce() and NPCRecover().

      Measured with DHAT on `convdiff -p 6 -nl -dg -hb -npc` at 256 elements:
      46,089 blocks of 90,949 -- more than half of every heap block in the run
      -- from that one four-byte array.

      The table is what the slow path would have computed, stored: its builder
      calls GetFaceDofs() itself, so the values including their sign encoding
      are identical by construction. FiniteElementSpace::Destroy() frees it, so
      an Update() or a mesh refinement invalidates it with no help from here.

      **Not for a variable-order space**, and that guard is the reason to read
      the member's own comment: `face_dof` holds VARIANT 0 only, and the slow
      path returns the face's own order from var_face_orders where the fast
      path returns the collection's. This branch has no per-face trace order --
      that is gf-hdg-p-adaptivity's -- but the guard costs nothing and the
      failure would be silent. */
   if (!c_fes.IsVariableOrder()) { c_fes.GetFaceToDofTable(); }

   /* The two per-element passes below -- the sizes and the essential marks,
      each a GetElementVDofs() per element -- run as OpenMP regions under
      ThreadHostLoops(), with the zero-fills further down (HDGZeroBlockData());
      MEQ's request of 2026-12-03, after ConstructC()'s face loop. Each
      element writes only its own entries, sizes go through a serial scan, and
      the results are integers: the same at any thread count. The three-
      argument GetElementVDofs() because the two-argument one writes the
      space's shared DofTransformation. */
   const bool thr = ThreadHostLoops();

   // count the number of dofs in the discontinuous version of fes:
   hat_offsets.SetSize(NE+1);
   hat_offsets[0] = 0;
   {
      ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
      #pragma omp parallel if (thr)
#endif
      {
         Array<int> vd;
         DofTransformation dt;
#ifdef MFEM_USE_OPENMP
         #pragma omp for schedule(static)
#endif
         for (int i = 0; i < NE; i++)
         {
            if (trap.Raised()) { continue; }
            try
            {
               fes.GetElementVDofs(i, vd, dt);
               hat_offsets[i+1] = vd.Size();
            }
            catch (...) { trap.Capture(); }
         }
      }
      trap.Rethrow();
   }
   for (int i = 0; i < NE; i++) { hat_offsets[i+1] += hat_offsets[i]; }
   const int num_hat_dofs = hat_offsets[NE];

   // Define the "free" (0) and "essential" (1) hat_dofs.
   // The "essential" hat_dofs are those that depend only on essential cdofs;
   // all other hat_dofs are "free".
   hat_dofs_marker.SetSize(num_hat_dofs);
   Array<int> free_tdof_marker;
   if (ParallelU())
   {
#ifdef MFEM_USE_MPI
      free_tdof_marker.SetSize(pfes->TrueVSize());
#endif
   }
   else
   {
      free_tdof_marker.SetSize(fes.GetConformingVSize());
   }

   free_tdof_marker = 1;
   for (int i = 0; i < ess_flux_tdof_list.Size(); i++)
   {
      free_tdof_marker[ess_flux_tdof_list[i]] = 0;
   }
   Array<int> free_vdofs_marker;
   if (ParallelU())
   {
#ifdef MFEM_USE_MPI
      HypreParMatrix *P = pfes->Dof_TrueDof_Matrix();
      free_vdofs_marker.SetSize(fes.GetVSize());
      P->BooleanMult(1, free_tdof_marker, 0, free_vdofs_marker);
#endif
   }
   else
   {
      const SparseMatrix *cP = fes.GetConformingProlongation();
      if (!cP)
      {
         free_vdofs_marker.MakeRef(free_tdof_marker);
      }
      else
      {
         free_vdofs_marker.SetSize(fes.GetVSize());
         cP->BooleanMult(free_tdof_marker, free_vdofs_marker);
      }
   }

   {
      ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
      #pragma omp parallel if (thr)
#endif
      {
         Array<int> vdofs;
         DofTransformation dt;
#ifdef MFEM_USE_OPENMP
         #pragma omp for schedule(static)
#endif
         for (int i = 0; i < NE; i++)
         {
            if (trap.Raised()) { continue; }
            try
            {
               fes.GetElementVDofs(i, vdofs, dt);
               FiniteElementSpace::AdjustVDofs(vdofs);
               for (int j = 0; j < vdofs.Size(); j++)
               {
                  hat_dofs_marker[hat_offsets[i]+j] = ! free_vdofs_marker[vdofs[j]];
               }
            }
            catch (...) { trap.Capture(); }
         }
      }
      trap.Rethrow();
   }

   free_tdof_marker.DeleteAll();
   free_vdofs_marker.DeleteAll();

   // Define Af_offsets and Af_f_offsets
   Af_offsets.SetSize(NE+1);
   Af_offsets[0] = 0;
   Af_f_offsets.SetSize(NE+1);
   Af_f_offsets[0] = 0;

   for (int i = 0; i < NE; i++)
   {
      int f_size = 0; // count the "free" hat_dofs in element i
      for (int j = hat_offsets[i]; j < hat_offsets[i+1]; j++)
      {
         if (hat_dofs_marker[j] != 1) { f_size++; }
      }
      Af_offsets[i+1] = Af_offsets[i] + f_size*f_size;
      Af_f_offsets[i+1] = Af_f_offsets[i] + f_size;
   }

   // Zeroed where the batched element kernel will accumulate into it; see
   // ZeroBlocksOnDevice() and SyncLocalBlocksToHost().
   const bool zero_dev = ZeroBlocksOnDevice();
   Af_data.SetSize(Af_offsets[NE]); HDGZeroBlocks(Af_data, zero_dev, thr);
   Af_ipiv.SetSize(Af_f_offsets[NE]);

   // Everything about a restricted flux that does NOT depend on EnableNPC()
   // having been called yet, so that ConstructC()'s shape guard below reports
   // a wrong number of equations or a vector-range space as what it is rather
   // than as a block of the wrong height.
   CheckRestrictedFluxConfiguration();

   // Assemble the constraint matrix C
   ConstructC();

   // Define Bf_offsets, Df_offsets and Df_f_offsets
   Bf_offsets.SetSize(NE+1);
   Bf_offsets[0] = 0;
   Df_offsets.SetSize(NE+1);
   Df_offsets[0] = 0;
   Df_f_offsets.SetSize(NE+1);
   Df_f_offsets[0] = 0;
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   Ae_offsets.SetSize(NE+1);
   Ae_offsets[0] = 0;
   Be_offsets.SetSize(NE+1);
   Be_offsets[0] = 0;
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   for (int i = 0; i < NE; i++)
   {
      int f_size = Af_f_offsets[i+1] - Af_f_offsets[i];
      int d_size = fes_p.GetFE(i)->GetDof() * fes_p.GetVDim();
      Bf_offsets[i+1] = Bf_offsets[i] + f_size*d_size;
      Df_offsets[i+1] = Df_offsets[i] + d_size*d_size;
      Df_f_offsets[i+1] = Df_f_offsets[i] + d_size;
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
      int a_size = hat_offsets[i+1] - hat_offsets[i];
      int e_size = a_size - f_size;
      Ae_offsets[i+1] = Ae_offsets[i] + e_size*a_size;
      Be_offsets[i+1] = Be_offsets[i] + e_size*d_size;
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   }

   Bf_data.SetSize(Bf_offsets[NE]); HDGZeroBlocks(Bf_data, zero_dev, thr);
   // A nonlinear potential mass allocates D lazily, in ReducedGradient(),
   // because ConstructGrad() is what fills it. Anything assembled LINEARLY
   // into D needs it at assembly time instead, so it is allocated here when
   // we can see that coming.
   //
   // This condition is now a FAST PATH, not a correctness requirement, and
   // that distinction was paid for: `c_bfi_p` is visible here while the
   // linear potential mass form is not, so the test reads "a linear face
   // constraint exists" where the question is "linear D content exists".
   // A linear M_p with only a DOMAIN integrator, alongside a nonlinear
   // Mnl_p, satisfies neither half -- and segfaulted in
   // DenseMatrix::operator+= on an unsized Df_data. AssemblePotMassMatrix()
   // now allocates what it writes, so getting this test wrong costs one
   // branch per element and nothing else.
   if (!m_nlfi_p || c_bfi_p)
   {
      AllocD(zero_dev);
   }
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   Ae_data.SetSize(Ae_offsets[NE]); HDGZeroBlocks(Ae_data, zero_dev, thr);
   Be_data.SetSize(Be_offsets[NE]); HDGZeroBlocks(Be_data, zero_dev, thr);
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   if (c_bfi_p)
   {
      AllocEG(zero_dev);
      if (NPCEnabled())
      {
         AllocH(zero_dev);
      }
   }
}

void MixedSystemHybridization::SetEssentialBC(const Array<int> &bdr_attr_is_ess)
{
   c_fes.GetEssentialTrueDofs(bdr_attr_is_ess, ess_tdof_list);
}

void MixedSystemHybridization::SetEssentialVDofs(
   const Array<int> &ess_vdofs_list)
{
   if (c_fes.Conforming() && !ParallelC())
   {
      ess_vdofs_list.Copy(ess_tdof_list); // ess_vdofs_list --> ess_tdof_list
   }
   else
   {
      Array<int> ess_vdof_marker, ess_tdof_marker;
      FiniteElementSpace::ListToMarker(ess_vdofs_list, c_fes.GetVSize(),
                                       ess_vdof_marker);
      if (!ParallelC())
      {
         c_fes.ConvertToConformingVDofs(ess_vdof_marker, ess_tdof_marker);
      }
      else
      {
#ifdef MFEM_USE_MPI
         ess_tdof_marker.SetSize(c_pfes->GetTrueVSize());
         c_pfes->Dof_TrueDof_Matrix()->BooleanMultTranspose(1, ess_vdof_marker,
                                                            0, ess_tdof_marker);
#else
         MFEM_ABORT("internal MFEM error");
#endif
      }
      FiniteElementSpace::MarkerToList(ess_tdof_marker, ess_tdof_list);
   }
}

/** @brief Assemble an element matrix of @a Mu.

    Accumulates, as AssemblePotMassMatrix() and AssembleDivMatrix() do, because
    an element receives its flux mass block in more than one pass: the domain
    integrators first, then any boundary face integrator of the flux mass form
    -- see MixedSystemForm::AssembleFluxMassBdrFaces(). The storage is therefore
    zeroed at Init() and by Reset(). */
void MixedSystemHybridization::AssembleFluxMassMatrix(int el,
                                                      const DenseMatrix &A)
{
   const int o = hat_offsets[el];
   const int s = hat_offsets[el+1] - o;
   // The element matrix has to be (hat dofs) square, and until this guard it
   // was read to that extent WITHOUT being checked -- the MFEM_ASSERT below
   // checks the index total, is debug-only, and cannot see a wrongly SHAPED
   // argument at all. A caller who hands over the wrong shape therefore gets
   // an out-of-bounds READ: no fault where it happens, plausible garbage in
   // Af_data, and a crash or not depending on the heap.
   //
   // Reached, not hypothetical. A bare VectorMassIntegrator on a flux space
   // whose vdim is neq*dim takes its own vdim from the SPACE DIMENSION when
   // the coefficient is scalar, so it produces (nd*dim) square where this
   // wants (nd*neq*dim) -- 2x2 against 4x4 at order 0. It presented as a
   // SIGSEGV in an unrelated test file, under some Catch2 filters and not
   // others, and not under gdb. AddressSanitizer on this translation unit
   // named it in one run; three hours of bisection had not.
   MFEM_VERIFY(A.Height() == s && A.Width() == s,
               "flux mass element matrix is " << A.Height() << "x" << A.Width()
               << ", expected " << s << "x" << s
               << " -- see the note above on VectorMassIntegrator's vdim");

   // **A non-finite entry, refused by name, and this is gffp's report.**
   // It is the whole of what kappa = 0 does: VectorMassIntegrator(1/kappa)
   // writes infinities, the LU turns them into NaNs, the trace solve returns
   // NaNs -- and NOTHING SAYS SO. Vector::Norml2() guards its reduction with
   // `fabs(v) > 0`, which is false for a NaN, so it SKIPS NaN entries and
   // returns the norm of the remainder; an all-NaN vector reads as exactly 0.
   // A caller checking a residual norm is therefore told the solve was
   // perfect. Their measurement: an error norm of NaN, no abort, no exception
   // and no solver failure flag.
   //
   // Here rather than in InvertA(), which is where the asymmetry with
   // InvertD()'s two MFEM_ABORTs was reported: this is where the value
   // ARRIVES from the integrator, it is host-resident by construction so no
   // device sync is forced, it names the coefficient rather than a symptom
   // three routines downstream, and it runs once per element per assembly
   // rather than once per Newton step. An O(s^2) scan in front of an O(s^3)
   // factorisation.
   //
   // Finiteness ONLY, and the non-positivity gffp also asked for is
   // deliberately not checked: this routine ACCUMULATES -- domain integrators
   // first, then any boundary face integrator -- so it cannot tell which pass
   // it is looking at, and the flux mass legitimately receives nonsymmetric
   // additions with no sign property at all (HDGExtensionIntegrator's lifting,
   // on gf-hdg-subdomains-dev). A check that is right here and wrong on a
   // sibling branch is worse than no check.
   for (int j = 0; j < s; j++)
   {
      for (int i = 0; i < s; i++)
      {
         MFEM_VERIFY(IsFinite(A(i, j)),
                     "the flux mass element matrix on element " << el
                     << " has a non-finite entry at (" << i << ", " << j
                     << "). A VectorMassIntegrator built on 1/kappa produces "
                     "exactly this from kappa = 0: a direction in which the "
                     "medium does not diffuse asks for an infinite "
                     "coefficient. A flux that does not CARRY that direction "
                     "is what such a problem wants -- see "
                     "RestrictedVectorDivergenceIntegrator. Left alone this is "
                     "silent, the NaNs it becomes being invisible to "
                     "Vector::Norml2().");
      }
   }

   int Af_el_idx = Af_offsets[el];
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   int Ae_el_idx = Ae_offsets[el];
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   for (int j = 0; j < s; j++)
   {
      if (hat_dofs_marker[o + j] == 1)
      {
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
         for (int i = 0; i < s; i++)
         {
            Ae_data[Ae_el_idx++] += A(i, j);
         }
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
         continue;
      }
      for (int i = 0; i < s; i++)
      {
         if (hat_dofs_marker[o + i] == 1) { continue; }
         Af_data[Af_el_idx++] += A(i, j);
      }
   }
   MFEM_ASSERT(Af_el_idx == Af_offsets[el+1], "Internal error");
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   MFEM_ASSERT(Ae_el_idx == Ae_offsets[el+1], "Internal error");
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   A_empty = false;
}

void MixedSystemHybridization::AssemblePotMassMatrix(int el,
                                                     const DenseMatrix &D)
{
   // **This routine allocates what it writes.** Init() also allocates D, but
   // it has to GUESS whether anything will be assembled into it: it cannot
   // see the forms, only c_bfi_p, so its condition `!m_nlfi_p || c_bfi_p`
   // reads "a linear face constraint exists" where the question is "linear
   // potential-mass content exists". A LINEAR M_p carrying only a DOMAIN
   // integrator, alongside a nonlinear Mnl_p, satisfies neither half and was
   // never allocated -- and this is the one place that then writes, through
   // an unsized Df_data. Measured: MixedSystemForm::Assemble() segfaulted in
   // DenseMatrix::operator+= on exactly that configuration, with a
   // three-arm control showing the crash needs only the two DOMAIN
   // integrators (a face integrator on Mnl_p is dropped either way and is a
   // separate matter). Both assembly routes reach D through here -- the
   // domain pass directly and ComputeAndAssemblePotFaceMatrix() at its tail
   // -- so this is the single choke point, and the guard fires at most once
   // because AllocD() sizes Df_data. Same idiom as ReducedGradient()'s three
   // `if (!Df_data.Size())` sites; the invariant is local rather than
   // distributed across a guess made in Init().
   if (!Df_data.Size()) { AllocD(); }

   const int s = Df_f_offsets[el+1] - Df_f_offsets[el];
   DenseMatrix D_i(&Df_data[Df_offsets[el]], s, s);
   MFEM_ASSERT(D.Size() == s, "Incompatible sizes");

   D_i += D;

   D_empty = false;
}

void MixedSystemHybridization::AssembleDivMatrix(int el, const DenseMatrix &B)
{
   div_assembled = true;
   const int o = hat_offsets[el];
   const int w = hat_offsets[el+1] - o;
   const int h = Df_f_offsets[el+1] - Df_f_offsets[el];

   // **The shape, and this is a release-build VERIFY rather than an assert.**
   // The loop below reads B(i, j) over the block it has SIZED, so an element
   // matrix that is wider than the flux space owns is read as a prefix and
   // the extra columns are silently discarded. That is not hypothetical: a
   // scalar-range flux of vdim < sdim assembled with the stock
   // VectorDivergenceIntegrator -- which sizes its block from
   // Trans.GetSpaceDim() and not from the space -- returned err_p = 6.8e-01
   // on a problem whose exact answer is in the discrete space and whose
   // correct answer is 1.5e-15, with no abort anywhere and CheckFinite() == 0.
   // One comparison per element per assembly buys the refusal.
   MFEM_VERIFY(B.Height() == h && B.Width() == w,
               "the divergence element matrix on element " << el << " is "
               << B.Height() << " x " << B.Width() << " where the flux and "
               "potential spaces own " << h << " x " << w << ". A flux space "
               "carrying fewer components than the mesh has dimensions needs "
               "RestrictedVectorDivergenceIntegrator, the stock "
               "VectorDivergenceIntegrator sizing its block from the space "
               "dimension.");
   int Bf_el_idx = Bf_offsets[el];
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   int Be_el_idx = Be_offsets[el];
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   for (int j = 0; j < w; j++)
   {
      if (hat_dofs_marker[o + j] == 1)
      {
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
         for (int i = 0; i < h; i++)
         {
            Be_data[Be_el_idx++] += B(i, j);
         }
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
         continue;
      }
      for (int i = 0; i < h; i++)
      {
         Bf_data[Bf_el_idx++] += B(i, j);
      }
   }
   MFEM_ASSERT(Bf_el_idx == Bf_offsets[el+1], "Internal error");
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   MFEM_ASSERT(Be_el_idx == Be_offsets[el+1], "Internal error");
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
}

void MixedSystemHybridization::ComputeAndAssemblePotFaceMatrix(
   int face, DenseMatrix &elmat1, DenseMatrix &elmat2, Array<int> &vdofs1,
   Array<int> &vdofs2, int skip_zeros)
{
   Mesh *mesh = fes_p.GetMesh();
   const int num_faces = mesh->GetNumFaces();
   const FiniteElement *tr_fe, *fe1, *fe2;
   DenseMatrix elmat;
   int ndof1, ndof2;
   bool save2 = false;

   tr_fe = c_fes.GetFaceElement(face);
   const int c_dof = tr_fe->GetDof() * c_fes.GetVDim();

   int el1, el2;
   mesh->GetFaceElements(face, &el1, &el2);
   fes_p.GetElementVDofs(el1, vdofs1);
   fe1 = fes_p.GetFE(el1);
   ndof1 = vdofs1.Size();
   FaceElementTransformations *ftr = NULL;

   int inf1, inf2, nc;
   if (mesh->Nonconforming())
   {
      mesh->GetFaceInfos(face, &inf1, &inf2, &nc);
      MFEM_ASSERT(nc < 0 || el2 >= 0 ||
                  inf2 >= 0, "Master face should not be integrated directly!");
   }
   else
   {
      inf1 = inf2 = nc = -1;
   }

   if (el2 >= 0)
   {
      ftr = mesh->GetFaceElementTransformations(face);
      save2 = true;
   }
#ifdef MFEM_USE_MPI
   else if (ParallelC())
   {
      ParMesh *pmesh = c_pfes->GetParMesh();
      if (pmesh->FaceIsTrueInterior(face))
      {
         ftr = pmesh->GetSharedFaceTransformationsByLocalIndex(face);
      }
   }
#endif

   if (save2)
   {
      fes_p.GetElementVDofs(ftr->Elem2No, vdofs2);
      fe2 = fes_p.GetFE(ftr->Elem2No);
      ndof2 = vdofs2.Size();
      c_bfi_p->AssembleHDGFaceMatrix(*tr_fe, *fe1, *fe2, *ftr, elmat);
   }
   else
   {
      if (!ftr) { ftr = mesh->GetFaceElementTransformations(face); }
      vdofs2.SetSize(0);
      ndof2 = 0;
      c_bfi_p->AssembleHDGFaceMatrix(0, *tr_fe, *fe1, *ftr, elmat);
   }

   MFEM_ASSERT(elmat.Width() == ndof1+ndof2+c_dof &&
               elmat.Height() == ndof1+ndof2+c_dof,
               "Size mismatch");

   // assemble D element matrices
   elmat1.CopyMN(elmat, ndof1, ndof1, 0, 0);
   AssemblePotMassMatrix(ftr->Elem1No, elmat1);
   if (save2)
   {
      elmat2.CopyMN(elmat, ndof2, ndof2, ndof1, ndof1);
      AssemblePotMassMatrix(ftr->Elem2No, elmat2);
   }

   // assemble E and G constraints
   if (nc >= 0 && face >= num_faces)
   {
      DenseMatrix E_f_1, G_f_1;
      E_f_1.CopyMN(elmat, ndof1, c_dof, 0, ndof1+ndof2);
      G_f_1.CopyMN(elmat, c_dof, ndof1, ndof1+ndof2, 0);
      AssembleNCSlaveEGFaceMatrix(face, E_f_1, G_f_1);
   }
   else
   {
      DenseMatrix E_f_1(&E_data[E_offsets[face]], ndof1, c_dof);
      DenseMatrix G_f_1(&G_data[G_offsets[face]], c_dof, ndof1);
      E_f_1.CopyMN(elmat, ndof1, c_dof, 0, ndof1+ndof2);
      G_f_1.CopyMN(elmat, c_dof, ndof1, ndof1+ndof2, 0);
   }
   if (save2)
   {
      if (nc >= 0)
      {
         // interior slave face
         DenseMatrix E_f_2, G_f_2;
         E_f_2.CopyMN(elmat, ndof2, c_dof, ndof1, ndof1+ndof2);
         G_f_2.CopyMN(elmat, c_dof, ndof2, ndof1+ndof2, ndof1);
         AssembleNCSlaveEGFaceMatrix(face, E_f_2, G_f_2);
      }
      else
      {
         DenseMatrix E_f_2(&E_data[E_offsets[face] + c_dof*ndof1], ndof2, c_dof);
         DenseMatrix G_f_2(&G_data[G_offsets[face] + c_dof*ndof1], c_dof, ndof2);
         E_f_2.CopyMN(elmat, ndof2, c_dof, ndof1, ndof1+ndof2);
         G_f_2.CopyMN(elmat, c_dof, ndof2, ndof1+ndof2, ndof1);
      }
   }

   // assemble H matrix. This is not merely allocation: it decides WHERE the
   // face H goes -- element-wise into H_data, which NPC reads through
   // GetHFaceMatrix(), or straight into the global sparse H, which only the
   // reduced solve reads. A linear form used to take the second branch
   // unconditionally, leaving GetHFaceMatrix() over a null pointer.
   if (NPCEnabled())
   {
      if (face < num_faces)
      {
         DenseMatrix H_f(&H_data[H_offsets[face]], c_dof, c_dof);
         H_f.CopyMN(elmat, c_dof, c_dof, ndof1+ndof2, ndof1+ndof2);
      }
      else
      {
         DenseMatrix H_f;
         H_f.CopyMN(elmat, c_dof, c_dof, ndof1+ndof2, ndof1+ndof2);
         AssembleNCSlaveHFaceMatrix(face, H_f);
      }
   }
   else if (face < num_faces)
   {
      Array<int> c_dofs;
      c_fes.GetFaceVDofs(face, c_dofs);

      if (!H) { H.reset(new SparseMatrix(c_fes.GetVSize())); }
      DenseMatrix H_f;
      H_f.CopyMN(elmat, c_dof, c_dof, ndof1+ndof2, ndof1+ndof2);
      H->AddSubMatrix(c_dofs, c_dofs, H_f, skip_zeros);
   }
   else
   {
      int face_master = -1;
      DenseMatrix H_f, ItHI_f;
      H_f.CopyMN(elmat, c_dof, c_dof, ndof1+ndof2, ndof1+ndof2);
      face_getter fx([this, &ItHI_f, &face_master](int f, DenseMatrix &m)
      {
         const int c_size = c_fes.GetFaceElement(f)->GetDof() * c_fes.GetVDim();
         ItHI_f.SetSize(c_size);
         m.Reset(ItHI_f.GetData(), c_size, c_size);
         face_master = f;
      });
      AssembleNCSlaveFaceMatrix(face, face_getter(), NULL, face_getter(), NULL,
                                fx, &H_f);

      if (face_master < 0) { return; } // ghost master?
      if (!H) { H.reset(new SparseMatrix(c_fes.GetVSize())); }
      Array<int> c_dofs;
      c_fes.GetFaceVDofs(face_master, c_dofs);
      H->AddSubMatrix(c_dofs, c_dofs, ItHI_f, skip_zeros);
   }
}

/// The integrators the batched face assembly would be asked to apply.
void MixedSystemHybridization::PotFaceConstraintIntegrators(
   Array<BilinearFormIntegrator*> &integs) const
{
   integs.SetSize(0);
   BilinearFormIntegrator *cbfi = c_bfi_p.get();
   if (!cbfi) { return; }

   // **Looking THROUGH the SumIntegrator is what makes this reachable at
   // all.** MixedSystemForm::EnableHybridization() wraps a form's interior face
   // integrators in one unconditionally, even when there is exactly one, so a
   // dynamic_cast on c_bfi_p itself never matched for any caller that goes
   // through MixedSystemForm -- which is every caller in the tree.
   // AssemblyMode::Batched was therefore dead code, silently, and a timing
   // comparison did not show it: the run-to-run scatter on convdiff's
   // assembly is wider than the AtomicAdd cost the mode adds.
   if (auto *sum = dynamic_cast<SumIntegrator*>(cbfi))
   {
      for (int i = 0; i < sum->NumIntegrators(); i++)
      {
         integs.Append(sum->GetIntegrator(i));
      }
      return;
   }
   integs.Append(cbfi);
}

void MixedSystemHybridization::HatDofMaps(Array<int> &free_map,
                                          Array<int> &ess_map,
                                          Array<int> &ess_offsets) const
{
   const int NE = fes.GetNE();
   free_map.SetSize(Af_f_offsets.Last());
   ess_offsets.SetSize(NE + 1);
   ess_offsets[0] = 0;
   for (int el = 0; el < NE; el++)
   {
      const int o = hat_offsets[el];
      const int a = hat_offsets[el+1] - o;
      const int nf = Af_f_offsets[el+1] - Af_f_offsets[el];
      ess_offsets[el+1] = ess_offsets[el] + (a - nf);
   }
   ess_map.SetSize(ess_offsets.Last());

   for (int el = 0; el < NE; el++)
   {
      const int o = hat_offsets[el];
      const int a = hat_offsets[el+1] - o;
      int f = Af_f_offsets[el], e = ess_offsets[el];
      for (int i = 0; i < a; i++)
      {
         if (hat_dofs_marker[o + i] == 1) { ess_map[e++] = i; }
         else { free_map[f++] = i; }
      }
      MFEM_ASSERT(f == Af_f_offsets[el+1] && e == ess_offsets[el+1],
                  "Internal error.");
   }
}

bool MixedSystemHybridization::CanBatchElementMass(
   BilinearForm *M, const FiniteElementSpace &f) const
{
   if (asm_mode != AssemblyMode::Batched) { return false; }
   if (!M) { return false; }
   Array<BilinearFormIntegrator*> *dbfi = M->GetDBFI();
   if (!dbfi || dbfi->Size() == 0) { return false; }
   return HDGElementMassCanBatch(f, *dbfi);
}

bool MixedSystemHybridization::AssembleFluxMassMatricesBatched(
   BilinearForm *M_u)
{
   if (!CanBatchElementMass(M_u, fes)) { return false; }

   Vector emat;
   HDGElementMassBatched(fes, *M_u->GetDBFI(), emat);

   const int NE = fes.GetNE();
   Array<int> free_map, ess_map, ess_offsets;
   HatDofMaps(free_map, ess_map, ess_offsets);

   // The scatter is the mask AssembleFluxMassMatrix() applies per element,
   // written once: a free COLUMN goes to Af in its own compacted indexing, an
   // essential one goes to Ae with every row of the element. Both accumulate,
   // as the per-element routine does.
   Vector Afv, Aev;
   Afv.NewMemoryAndSize(Af_data.GetMemory(), Af_data.Size(), false);
   const auto d_M = emat.Read();
   const int *d_fm = free_map.Read(), *d_em = ess_map.Read();
   const int *d_eo = ess_offsets.Read();
   const int *d_ho = hat_offsets.Read();
   const int *d_ao = Af_offsets.Read(), *d_afo = Af_f_offsets.Read();
   real_t *d_Af = Afv.ReadWrite();
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   Aev.NewMemoryAndSize(Ae_data.GetMemory(), Ae_data.Size(), false);
   const int *d_aeo = Ae_offsets.Read();
   real_t *d_Ae = Aev.ReadWrite();
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      const int a = d_ho[e+1] - d_ho[e];
      const int nf = d_afo[e+1] - d_afo[e];
      const int nes = d_eo[e+1] - d_eo[e];
      const real_t *M = d_M + a * a * e;

      for (int jj = 0; jj < nf; jj++)
      {
         const int j = d_fm[d_afo[e] + jj];
         for (int ii = 0; ii < nf; ii++)
         {
            const int i = d_fm[d_afo[e] + ii];
            d_Af[d_ao[e] + ii + nf * jj] += M[i + a * j];
         }
      }
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
      for (int jj = 0; jj < nes; jj++)
      {
         const int j = d_em[d_eo[e] + jj];
         for (int i = 0; i < a; i++)
         {
            d_Ae[d_aeo[e] + i + a * jj] += M[i + a * j];
         }
      }
#else
      MFEM_CONTRACT_VAR(nes);
      MFEM_CONTRACT_VAR(d_em);
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   });

   Af_data.GetMemory().Sync(Afv.GetMemory());
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   Ae_data.GetMemory().Sync(Aev.GetMemory());
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   A_empty = false;

   // NO copy back here, and this line used to be one. MixedSystemForm::Assemble()
   // runs AssembleFluxMassBdrFaces() immediately after this, and that pass
   // may be a kernel too (AssembleFluxMassBdrMatricesBatched()); syncing
   // between them would pull Af and Ae to the host only to push them back.
   // MixedSystemForm::AssembleFluxMassBdrFaces() syncs once, after either pass,
   // exactly as AssemblePotHDGFaces() does for the potential group -- and it
   // must, because everything downstream reads these through raw pointers.
   //
   // The sync that was here was needed only because the boundary pass was
   // host code accumulating into Af through AssembleFluxMassMatrix(). Under
   // Device("debug") that read faults on an mprotected page; under CUDA it
   // silently reads a stale buffer. Measured with the boundary pass forced
   // back onto the host and this line removed: the fault lands in
   // AssembleFluxMassMatrix(), naming neither the array nor the routine that
   // left it there.
   return true;
}

void MixedSystemHybridization::FluxMassBdrWork(BilinearForm *M_u,
                                               Array<int> &bdr_els,
                                               Array<int> &integs,
                                               Array<int> &elems) const
{
   bdr_els.SetSize(0);
   integs.SetSize(0);
   elems.SetSize(0);
   if (!M_u) { return; }

   Array<BilinearFormIntegrator*> *bfbfi = M_u->GetBFBFI();
   if (!bfbfi || bfbfi->Size() == 0) { return; }
   Array<Array<int>*> &markers = *M_u->GetBFBFI_Marker();

   Mesh *mesh = fes.GetMesh();
   const int nattr = mesh->bdr_attributes.Size() ? mesh->bdr_attributes.Max() : 0;
   MFEM_CONTRACT_VAR(nattr);

   for (int b = 0; b < fes.GetNBE(); b++)
   {
      // A PERIODIC MESH KEEPS THE BOUNDARY ELEMENTS whose faces the
      // identification turned interior. This is the same
      // Mesh::GetBdrFaceTransformations() null test the loop in
      // MixedSystemForm::AssembleFluxMassBdrFaces() uses, so the kernel inherits
      // the guard rather than restating it -- and it must, or the two routes
      // would differ by one contribution per leftover element.
      FaceElementTransformations *ftr = mesh->GetBdrFaceTransformations(b);
      if (!ftr) { continue; }

      const int attr = mesh->GetBdrAttribute(b);
      for (int k = 0; k < bfbfi->Size(); k++)
      {
         const Array<int> *m = markers[k];
         MFEM_ASSERT(!m || m->Size() == nattr,
                     "invalid boundary marker for boundary face integrator #"
                     << k << ", counting from zero");
         if (m && (*m)[attr-1] == 0) { continue; }
         bdr_els.Append(b);
         integs.Append(k);
         elems.Append(ftr->Elem1No);
      }
   }
}

bool MixedSystemHybridization::CanBatchFluxMassBdrFaces(BilinearForm *M_u) const
{
   if (asm_mode != AssemblyMode::Batched) { return false; }
   if (!M_u) { return false; }
   Array<BilinearFormIntegrator*> *bfbfi = M_u->GetBFBFI();
   if (!bfbfi || bfbfi->Size() == 0) { return false; }

   Array<int> bdr_els, integs, elems;
   FluxMassBdrWork(M_u, bdr_els, integs, elems);
   return bdr_els.Size() > 0;
}

bool MixedSystemHybridization::AssembleFluxMassBdrMatricesBatched(
   BilinearForm *M_u,
   int skip_zeros)
{
   if (!CanBatchFluxMassBdrFaces(M_u)) { return false; }

   Array<int> bdr_els, integs, elems;
   FluxMassBdrWork(M_u, bdr_els, integs, elems);
   const int NC = bdr_els.Size();

   Array<BilinearFormIntegrator*> &bfbfi = *M_u->GetBFBFI();
   Mesh *mesh = fes.GetMesh();
   const int NE = fes.GetNE();
   const int vd = fes.GetVDim();

   // THE OFFSETS, ON THE HOST, and this is not defensive -- it is the fault
   // the debug backend threw the first time this routine ran under a Device.
   // AssembleFluxMassMatricesBatched() ran just before it and handed these
   // same arrays to a kernel; Array<int>::Read() defaults to on_dev = true,
   // so they came back DEVICE-valid while the host half below indexes them
   // raw as hat_offsets[e+1]. Under Device("debug") that is a SIGSEGV inside
   // this function with an address and nothing else; under CUDA it would read
   // stale memory and size the blocks wrongly.
   //
   // **The general shape, and it is worth more than the fix**: the offset
   // arrays are SHARED between the passes, so the second kernel of a chain
   // has to host-read whatever the first one made device-valid. The element
   // pass never had to, being the first. Only the offsets, not the data --
   // Af_data and Ae_data stay device-resident, which is the whole point of
   // batching this pass at all.
   hat_offsets.HostRead();
   Af_f_offsets.HostRead();
   hat_dofs_marker.HostRead();

   // The contributions GROUPED BY ELEMENT, keeping the loop's order within
   // each element. One thread per element then sums that element's blocks in
   // exactly the order AssembleFluxMassMatrix() would have been called in, so
   // every entry sees the same sequence of additions and the result is
   // bit-for-bit rather than round-off. One thread per CONTRIBUTION would
   // have needed AtomicAdd -- a corner element carries two boundary faces --
   // and would then have been neither.
   Array<int> ecount(NE);
   ecount = 0;
   for (int c = 0; c < NC; c++) { ecount[elems[c]]++; }

   Array<int> wel, wbeg, fill(NE);
   int nslot = 0;
   for (int e = 0; e < NE; e++)
   {
      if (ecount[e] == 0) { continue; }
      wel.Append(e);
      wbeg.Append(nslot);
      fill[e] = nslot;
      nslot += ecount[e];
   }
   wbeg.Append(nslot);
   MFEM_ASSERT(nslot == NC, "internal error");

   Array<int> slot_of(NC);
   for (int c = 0; c < NC; c++) { slot_of[c] = fill[elems[c]]++; }

   // Where each slot's block starts. Sizes vary with the element, so this is
   // an offset array rather than one stride -- which costs nothing and is
   // what lets a mixed-order or mixed-geometry mesh through a gate that
   // otherwise would have had to refuse it.
   Array<int> poff(NC + 1);
   poff[0] = 0;
   for (int w = 0; w < wel.Size(); w++)
   {
      const int e = wel[w];
      const int a = hat_offsets[e+1] - hat_offsets[e];
      for (int s = wbeg[w]; s < wbeg[w+1]; s++) { poff[s+1] = poff[s] + a * a; }
   }

   Vector pack(poff[NC]);
   pack.UseDevice(true);

   // THE INTEGRATORS, on the host, in the loop's own (boundary element,
   // integrator) order -- the pack slot is permuted, the evaluation is not.
   // AssembleFaceMatrix() takes a FaceElementTransformations and a
   // FiniteElement, neither of which carries any MFEM_HOST_DEVICE, so there
   // is nothing to move here and no family to dispatch on; see the doxygen.
   //
   // **THREADED, under a Device too, on SetIntegratorsThreadSafe().** meq
   // profiled a form build on their ff3 case under CUDA: this loop was 14% of
   // it on one core, nearly all inside an extension integrator's path search
   // calling their level set. Each slot is written by one iteration and each
   // thread builds its own transformations, so the integrators are the only
   // shared objects, and the caller's promise is what covers them -- here as
   // for the element loops, where the same promise lets a nonlinear
   // integrator be entered from several threads. **The promise therefore
   // covers the flux mass form's boundary face integrators as well, and an
   // extension integrator's path, with whatever level set it calls.**
   //
   // ThreadHostLoops() refuses any Device, because MFEM's memory maps are not
   // thread-safe and the element loops' per-thread scratch reaches them. This
   // loop allocates only what the integrators allocate, and with the host
   // memory type plain HOST -- every CUDA or HIP Device that does not ask for
   // another -- a host allocation is new/delete and never enters a map. So
   // the test here is that memory type rather than the Device. Under
   // Device("debug"), whose host memory is registered, the loop stays serial.
   // What the loop does READ that a kernel may have written is the mesh's
   // nodes, which a transformation gathers per face; they are made readable
   // once, outside the region, so that no thread moves them.
   {
#if defined(MFEM_USE_OPENMP) && defined(MFEM_THREAD_SAFE) && \
    defined(MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS)
      const bool threaded = integ_thread_safe &&
                            Device::GetHostMemoryType() == MemoryType::HOST;
#else
      const bool threaded = false;
#endif
      if (threaded && mesh->GetNodes()) { mesh->GetNodes()->HostRead(); }
      real_t *pw = pack.HostWrite();
      ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
      #pragma omp parallel if (threaded)
#endif
      {
         DenseMatrix elmat;
         // Per thread, as GetBdrFaceTransformations(int)'s own are per mesh:
         // that overload fills these same three through the overload below.
         FaceElementTransformations ftr;
         IsoparametricTransformation tr1, tr2;
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
         Array<int> vdofs;
#endif //!MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
#ifdef MFEM_USE_OPENMP
         // Dynamic: a path search's cost varies with the face.
         #pragma omp for schedule(dynamic, 8)
#endif
         for (int c = 0; c < NC; c++)
         {
            if (trap.Raised()) { continue; }
            try
            {
               const int e = elems[c];
               const int a = hat_offsets[e+1] - hat_offsets[e];
               mesh->GetBdrFaceTransformations(bdr_els[c], ftr, tr1, tr2);
               const FiniteElement *fe1 = fes.GetFE(e);
               // The second element is a dummy on a boundary face, as in the
               // loop this replaces: never used, but a null reference cannot
               // be formed.
               bfbfi[integs[c]]->AssembleFaceMatrix(*fe1, *fe1, ftr, elmat);
               MFEM_VERIFY(elmat.Height() == fe1->GetDof() * vd &&
                           elmat.Width() == elmat.Height() &&
                           elmat.Height() == a,
                           "the flux mass boundary face integrator must return "
                           "the block of the adjacent element alone");
               const int o = poff[slot_of[c]];
               const real_t *ed = elmat.GetData();
               for (int i = 0; i < a * a; i++) { pw[o + i] = ed[i]; }
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
               // The sparse flux mass, which the loop this replaces
               // accumulates into on the same pass. Host sparse work either
               // way, and the element kernels above simply drop it --
               // unreachable, since MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS is
               // defined unconditionally at the top of mixed_system_hybridization.hpp,
               // but not a gap worth copying. Never threaded: see above.
               fes.GetElementVDofs(e, vdofs);
               M_u->SpMat().AddSubMatrix(vdofs, vdofs, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
            }
            catch (...) { trap.Capture(); }
         }
      }
      trap.Rethrow();
   }
   MFEM_CONTRACT_VAR(skip_zeros);

   Array<int> free_map, ess_map, ess_offsets;
   HatDofMaps(free_map, ess_map, ess_offsets);

   // The scatter is AssembleFluxMassMatrix()'s mask, the same one
   // AssembleFluxMassMatricesBatched() writes for the element blocks: a free
   // COLUMN goes to Af in its own compacted indexing, an essential one goes
   // to Ae with every row of the element.
   Vector Afv, Aev;
   Afv.NewMemoryAndSize(Af_data.GetMemory(), Af_data.Size(), false);
   const auto d_p = pack.Read();
   const int *d_we = wel.Read(), *d_wb = wbeg.Read(), *d_po = poff.Read();
   const int *d_fm = free_map.Read(), *d_em = ess_map.Read();
   const int *d_eo = ess_offsets.Read();
   const int *d_ho = hat_offsets.Read();
   const int *d_ao = Af_offsets.Read(), *d_afo = Af_f_offsets.Read();
   real_t *d_Af = Afv.ReadWrite();
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   Aev.NewMemoryAndSize(Ae_data.GetMemory(), Ae_data.Size(), false);
   const int *d_aeo = Ae_offsets.Read();
   real_t *d_Ae = Aev.ReadWrite();
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   mfem::forall(wel.Size(), [=] MFEM_HOST_DEVICE (int w)
   {
      const int e = d_we[w];
      const int a = d_ho[e+1] - d_ho[e];
      const int nf = d_afo[e+1] - d_afo[e];
      const int nes = d_eo[e+1] - d_eo[e];

      for (int s = d_wb[w]; s < d_wb[w+1]; s++)
      {
         const real_t *M = d_p + d_po[s];

         for (int jj = 0; jj < nf; jj++)
         {
            const int j = d_fm[d_afo[e] + jj];
            for (int ii = 0; ii < nf; ii++)
            {
               const int i = d_fm[d_afo[e] + ii];
               d_Af[d_ao[e] + ii + nf * jj] += M[i + a * j];
            }
         }
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
         for (int jj = 0; jj < nes; jj++)
         {
            const int j = d_em[d_eo[e] + jj];
            for (int i = 0; i < a; i++)
            {
               d_Ae[d_aeo[e] + i + a * jj] += M[i + a * j];
            }
         }
#else
         MFEM_CONTRACT_VAR(nes);
         MFEM_CONTRACT_VAR(d_em);
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
      }
   });

   Af_data.GetMemory().Sync(Afv.GetMemory());
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   Ae_data.GetMemory().Sync(Aev.GetMemory());
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   A_empty = false;

   // No copy back, for the reason on the element pass above:
   // MixedSystemForm::AssembleFluxMassBdrFaces() syncs once after this.
   return true;
}

bool MixedSystemHybridization::AssemblePotMassMatricesBatched(BilinearForm *M_p)
{
   if (!CanBatchElementMass(M_p, fes_p)) { return false; }

   Vector emat;
   HDGElementMassBatched(fes_p, *M_p->GetDBFI(), emat);

   const int NE = fes_p.GetNE();
   const int N = fes_p.GetFE(0)->GetDof() * fes_p.GetVDim();

   Vector Dv;
   Dv.NewMemoryAndSize(Df_data.GetMemory(), Df_data.Size(), false);
   const auto d_M = emat.Read();
   const int *d_do = Df_offsets.Read();
   real_t *d_D = Dv.ReadWrite();
   const int n = N;

   // No mask here: the potential block keeps every element dof, so this is
   // AssemblePotMassMatrix()'s `D_i += D` for every element at once.
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      const real_t *M = d_M + n * n * e;
      real_t *D = d_D + d_do[e];
      for (int i = 0; i < n * n; i++) { D[i] += M[i]; }
   });

   Df_data.GetMemory().Sync(Dv.GetMemory());
   D_empty = false;

   // As for the flux: AssemblePotHDGFaces() follows, and its boundary pass is
   // host code accumulating into D whenever the boundary kernel is refused --
   // which is most of the time. That pass takes D itself, and D's other host
   // readers sync for themselves, so this leaves the blocks where they are;
   // see SyncLocalBlocksToHost().
   SyncLocalBlocksToHost(LB_NONE, LB_EVERY);
   return true;
}

bool MixedSystemHybridization::CanBatchDiv(MixedBilinearForm *B) const
{
   if (asm_mode != AssemblyMode::Batched) { return false; }
   if (!B) { return false; }
   Array<BilinearFormIntegrator*> *dbfi = B->GetDBFI();
   if (!dbfi || dbfi->Size() == 0) { return false; }
   return HDGElementDivCanBatch(fes, fes_p, *dbfi);
}

bool MixedSystemHybridization::AssembleDivMatricesBatched(MixedBilinearForm *B)
{
   Vector emat;
   if (compensated_assembly)
   {
      // SetCompensatedAssembly(): whatever the assembly mode, B from the
      // exact kernel, or an abort -- never the plain route quietly.
      std::string why;
      Array<BilinearFormIntegrator*> *dbfi = B ? B->GetDBFI() : nullptr;
      const bool ok = CanCompensateAssembly(&why);
      MFEM_VERIFY(ok, "SetCompensatedAssembly() is on, but " << why);
      auto *dv = (dbfi && dbfi->Size() == 1)
                 ? dynamic_cast<VectorDivergenceIntegrator*>((*dbfi)[0])
                 : nullptr;
      MFEM_VERIFY(dv && typeid(*dv) == typeid(VectorDivergenceIntegrator)
                  && !dv->GetCoefficient(),
                  "SetCompensatedAssembly() is on, but B's domain "
                  "integrators are not one VectorDivergenceIntegrator "
                  "without a coefficient");
      HDGCompensatedDivBatched(fes, fes_p, emat);
   }
   else
   {
      if (!CanBatchDiv(B)) { return false; }
      HDGElementDivBatched(fes, fes_p, *B->GetDBFI(), emat);
   }
   div_assembled = true;

   const int NE = fes.GetNE();
   Array<int> free_map, ess_map, ess_offsets;
   HatDofMaps(free_map, ess_map, ess_offsets);

   Vector Bfv, Bev;
   Bfv.NewMemoryAndSize(Bf_data.GetMemory(), Bf_data.Size(), false);
   const auto d_M = emat.Read();
   const int *d_fm = free_map.Read(), *d_em = ess_map.Read();
   const int *d_eo = ess_offsets.Read();
   const int *d_ho = hat_offsets.Read();
   const int *d_bo = Bf_offsets.Read(), *d_afo = Af_f_offsets.Read();
   const int *d_dfo = Df_f_offsets.Read();
   real_t *d_Bf = Bfv.ReadWrite();
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   Bev.NewMemoryAndSize(Be_data.GetMemory(), Be_data.Size(), false);
   const int *d_beo = Be_offsets.Read();
   real_t *d_Be = Bev.ReadWrite();
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      const int a = d_ho[e+1] - d_ho[e];        // hat (flux) dofs
      const int h = d_dfo[e+1] - d_dfo[e];      // potential dofs
      const int nf = d_afo[e+1] - d_afo[e];
      const int nes = d_eo[e+1] - d_eo[e];
      const real_t *M = d_M + h * a * e;

      for (int jj = 0; jj < nf; jj++)
      {
         const int j = d_fm[d_afo[e] + jj];
         for (int i = 0; i < h; i++)
         {
            d_Bf[d_bo[e] + i + h * jj] += M[i + h * j];
         }
      }
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
      for (int jj = 0; jj < nes; jj++)
      {
         const int j = d_em[d_eo[e] + jj];
         for (int i = 0; i < h; i++)
         {
            d_Be[d_beo[e] + i + h * jj] += M[i + h * j];
         }
      }
#else
      MFEM_CONTRACT_VAR(nes);
      MFEM_CONTRACT_VAR(d_em);
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   });

   Bf_data.GetMemory().Sync(Bfv.GetMemory());
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   Be_data.GetMemory().Sync(Bev.GetMemory());
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   // AssembleDivLDGFaces() and the potential mass loop follow, both host code
   // reading these through raw pointers; see the flux mass. B and Be made
   // readable and nothing else: the potential mass loop takes what it writes
   // itself.
   SyncLocalBlocksToHost(LB_NONE, LB_EVERY & ~LB_DIV);
   return true;
}

void MixedSystemHybridization::PotBdrFaceLists(
   std::vector<Array<int>> &lists, Array<int> &all,
   Array<BilinearFormIntegrator*> &integs) const
{
   Mesh *mesh = fes_p.GetMesh();
   const int nint = NumBdrPotConstraintIntegrators();

   integs.SetSize(0);
   for (int k = 0; k < nint; k++)
   {
      integs.Append(boundary_constraint_pot_integs[k]);
   }
   lists.assign(nint, Array<int>());
   all.SetSize(0);

   for (int b = 0; b < mesh->GetNBE(); b++)
   {
      // A PERIODIC MESH KEEPS THE BOUNDARY ELEMENTS whose faces the
      // identification turned interior, and GetBdrElementFaceIndex() then
      // hands back an interior face whose two-sided E, G and H the interior
      // pass has already filled. Mesh::GetBdrFaceTransformations() returning
      // null is how every other boundary loop in this class drops them, and
      // it is how this one does; see MixedSystemForm::AssemblePotHDGFaces().
      if (!mesh->GetBdrFaceTransformations(b)) { continue; }
      const int face = mesh->GetBdrElementFaceIndex(b);
      const int attr = mesh->GetBdrAttribute(b);
      bool any = false;
      for (int k = 0; k < nint; k++)
      {
         const Array<int> *m = boundary_constraint_pot_integs_marker[k];
         if (m && (*m)[attr-1] == 0) { continue; }
         lists[k].Append(face);
         any = true;
      }
      if (any) { all.Append(face); }
   }
}

bool MixedSystemHybridization::CanBatchPotBdrFaceAssembly() const
{
   if (asm_mode != AssemblyMode::Batched) { return false; }
   // H's destination, which is policy; see CanBatchPotFaceAssembly() for the
   // decision and for what lifting it would cost.
   if (!NPCEnabled()) { return false; }

   /* Parallel was refused here too, "for the same reasons", and on this
      predicate the shared-face half never applied at all: a boundary face is
      rank-local by construction -- it has no second element on any rank -- so
      there is no partition boundary for this list to drop. It was inherited
      from the interior predicate's wording rather than asked. The interior
      one is now measured and lifted, and this one is covered by the same
      case, which asserts bdr_taken beside taken for exactly that reason. */
   if (NumBdrPotConstraintIntegrators() == 0) { return false; }

   std::vector<Array<int>> lists;
   Array<int> all;
   Array<BilinearFormIntegrator*> integs;
   PotBdrFaceLists(lists, all, integs);
   if (all.Size() == 0) { return false; }
   return HDGBdrFaceScatterCanBatch(c_fes, fes_p, integs, lists);
}

bool MixedSystemHybridization::AssemblePotBdrFaceMatricesBatched()
{
   if (!CanBatchPotBdrFaceAssembly()) { return false; }

   std::vector<Array<int>> lists;
   Array<int> all;
   Array<BilinearFormIntegrator*> integs;
   PotBdrFaceLists(lists, all, integs);

   Vector Ev, Gv, Hv, Dv;
   Ev.NewMemoryAndSize(E_data.GetMemory(), E_data.Size(), false);
   Gv.NewMemoryAndSize(G_data.GetMemory(), G_data.Size(), false);
   Hv.NewMemoryAndSize(H_data.GetMemory(), H_data.Size(), false);
   Dv.NewMemoryAndSize(Df_data.GetMemory(), Df_data.Size(), false);

   HDGBdrFaceScatterBatched(c_fes, fes_p, integs, lists, all, E_offsets,
                            H_offsets, Df_offsets, Ev, Gv, Hv, Dv);

   E_data.GetMemory().Sync(Ev.GetMemory());
   G_data.GetMemory().Sync(Gv.GetMemory());
   H_data.GetMemory().Sync(Hv.GetMemory());
   Df_data.GetMemory().Sync(Dv.GetMemory());
   D_empty = false;

   return true;
}

int MixedSystemHybridization::NumPotFaceConstraintIntegrators() const
{
   Array<BilinearFormIntegrator*> integs;
   PotFaceConstraintIntegrators(integs);
   return integs.Size();
}

bool MixedSystemHybridization::CanBatchPotFaceAssembly() const
{
   if (asm_mode != AssemblyMode::Batched) { return false; }

   /* **NPC only, and that is POLICY rather than a defect or a to-do.** The
      kernel writes H into H_data, which is where the per-face route puts it
      ONLY under NPC; otherwise that route scatters H straight into the
      assembled sparse matrix during Assemble() and nothing ever reads H_data
      (ComputeAndAssemblePotFaceMatrix()), so taking the kernel there would
      put the face term where the reduced solve does not look.

      Two destinations for one block is what makes this a policy question
      rather than a missing scatter. Lifting it EITHER way was costed: a
      second scatter H_data -> H after the kernel serves this predicate and
      entrenches the split, leaving CanBatchTraceAssembly() refusing for the
      same reason; unifying on H_data -- AllocH() ungated, the assembly
      writing H_data always, and ComputeElementH() adding the face block in
      ComputeHMode::Linear as it already does in Gradient -- removes the split
      and both refusals at once, at the price of changing the accumulation
      order of the assembled H for every non-NPC hybridized problem carrying
      a face constraint, which this suite compares by exact iteration count.

      **The caller's decision is that the non-NPC route is not owed the
      device path**, which is this branch's standing scope: the job here is to
      make classic NPC HDG work well, and a finding about the inherited
      reduced route is recorded where the code is rather than becoming work.
      So this refusal is where that decision lives, and the paragraph above is
      the design, kept because the question will be asked again. */
   if (!NPCEnabled()) { return false; }

   /* **Parallel is NOT refused, and the refusal that stood here reasoned from
      a true premise to a false conclusion.** It read: a shared face is not
      interior by Mesh::FaceIsInterior(), which is what the face list is built
      from, so in parallel the kernel would silently drop every face on a
      partition boundary.

      The premise is right -- FaceIsInterior() is `Elem2No >= 0` and a shared
      face has no local Elem2 -- and the conclusion does not follow, because
      the kernel REPLACES MixedSystemForm::AssemblePotHDGFaces()'s per-face loop and
      that loop skips faces on exactly the same test. The partition boundary is
      assembled by a different routine that this does not touch and does not
      replace: ParMixedSystemForm::AssemblePotHDGSharedFaces(), a loop over
      ParMesh::GetSharedFace() reaching ComputeAndAssemblePotFaceMatrix()'s own
      shared branch. So InteriorFaceList() is not an incomplete list of the
      faces of the mesh -- it is the exact list of faces the loop being
      replaced would have visited.

      Measured rather than re-reasoned, because a reading is what the refusal
      was: "The batched HDG face kernel assembles the per-face operator in
      parallel" in tests/unit/fem/test_mixed_system_batched_face.cpp applies both
      operators to the same two globally-seeded trace vectors on more than one
      rank. A dropped partition boundary would move exactly the trace rows the
      ranks share, by O(1) -- an HDG stabilization is the largest term on those
      rows -- and not by round-off. It reproduces the per-face route.

      The shared faces now have a kernel of their own, and it is a third
      routine rather than an extension of this list: see
      CanBatchPotSharedFaceAssembly() and HDGSharedFaceScatterBatched(). This
      one's list is unchanged and still means what it says. */

   Array<BilinearFormIntegrator*> integs;
   PotFaceConstraintIntegrators(integs);
   if (integs.Size() == 0) { return false; }

   Array<int> flist;
   InteriorFaceList(flist);
   return HDGFaceScatterCanBatch(c_fes, fes_p, integs, flist);
}

bool MixedSystemHybridization::CanBatchLocalResidual() const
{
   if (asm_mode != AssemblyMode::Batched) { return false; }

   // MultNlMode::AtFields is NPC's mode and the only one that evaluates the
   // local residual at supplied fields; every other mode SOLVES the local
   // problem, and a precomputed residual is no use to a solve.
   if (!NPCEnabled()) { return false; }

   /* **Parallel is NOT refused, and the refusal that stood here was a
      statement about coverage rather than about behaviour.** It read: the
      kernel needs nothing from a neighbour -- NPCCheck() refuses a conforming
      flux space, so every element's flux dofs are its own and this loop is
      rank-local, exactly as NPCResidual()'s own comment says -- and it is
      declined only because it has never been RUN on more than one rank.
      Which made lifting it a test, and the test is
      "The batched local residual reaches an NPC caller in parallel" in
      tests/unit/fem/test_mixed_system_batched_residual.cpp.

      It holds. The NPC residual is identical between AssemblyMode::Serial and
      Batched on two ranks at orders 0, 1 and 2, in all three rows, and the
      case fails 3 assertions with the refusal restored -- the `taken` half,
      which is what says the route was reached rather than fallen back to.

      Why it was ever in doubt: BuildElementDofMaps() gathers mixed_system_u through
      el_u_dofs, built from GetFDofs() over the LOCAL elements, and the kernel
      writes one flat slice per local element. Both the element count and the
      dof numbering move under a partition, so a map carrying a serial
      assumption would hand the element loop another element's slice -- a
      wrong answer and not a crash. It carries none: every index in that
      routine is rank-local by construction.

      Note what is NOT the same question. The face kernels each ask about a
      LIST of faces, and this one touches no face at all -- the interior
      kernel's list is exactly what MixedSystemForm::AssemblePotHDGFaces() would
      have visited, and the partition boundary has a kernel of its own
      (CanBatchPotSharedFaceAssembly()). This predicate never had a list to
      be incomplete. */

   if (!m_nlfi) { return false; }
   if (!HDGMixedConductionResidualCanBatch(fes, m_nlfi)) { return false; }

   // One flux block per element, and it has to be the element's WHOLE vdof
   // set: the kernel writes ndof*vdim entries per element into a flat array
   // in GetElementVDofs() order, while GetFDofs() drops essential flux dofs
   // -- which would shorten one element's slice and shift every slice after
   // it. An L2 flux has no essential dofs, so this is a check rather than a
   // restriction there; on an H(div) flux it is the restriction, and the
   // integrator gate refuses that space anyway.
   const int NE = fes.GetNE();
   if (NE == 0) { return false; }
   const int na = UniformBlockSize(Af_f_offsets, NE);
   return na > 0 && na == fes.GetFE(0)->GetDof() * fes.GetVDim();
}

void MixedSystemHybridization::NLFaceConstraintIntegrators(
   Array<NonlinearFormIntegrator*> &integs,
   Array<BlockNonlinearFormIntegrator*> &bintegs) const
{
   integs.SetSize(0);
   bintegs.SetSize(0);

   // Looking THROUGH the sum is what makes any of this reachable, exactly as
   // in PotFaceConstraintIntegrators(): MixedSystemForm::EnableHybridization()
   // wraps a form's interior face integrators in a SumNLFIntegrator or a
   // SumBlockNLFIntegrator unconditionally, even when there is one, so a
   // dynamic_cast on the slot itself never matches what is inside.
   if (NonlinearFormIntegrator *c = c_nlfi_p.get())
   {
      if (auto *sum = dynamic_cast<SumNLFIntegrator*>(c))
      {
         for (int i = 0; i < sum->NumIntegrators(); i++)
         { integs.Append(sum->GetIntegrator(i)); }
      }
      else { integs.Append(c); }
   }
   if (BlockNonlinearFormIntegrator *c = c_nlfi.get())
   {
      if (auto *sum = dynamic_cast<SumBlockNLFIntegrator*>(c))
      {
         for (int i = 0; i < sum->NumIntegrators(); i++)
         { bintegs.Append(sum->GetIntegrator(i)); }
      }
      else { bintegs.Append(c); }
   }
}

bool MixedSystemHybridization::CanBatchNLFaceGrad() const
{
   if (asm_mode != AssemblyMode::Batched) { return false; }

   // NPC only, and for a reason that is not the same as
   // CanBatchPotFaceAssembly()'s. The batched pass runs AFTER the element
   // loop, so it needs the element states to still exist -- and only
   // MultNlMode::GradAtFields has them, in mixed_system_u / mixed_system_p as Newton state.
   // Under MultNlMode::Grad the fields are produced by MultInvNL() inside the
   // loop and are local to it.
   if (!NPCEnabled()) { return false; }

   // A system's blocks are field-outermost, which is what byNODES gives and
   // what every integrator here indexes; byVDIM would interleave them.
   if (fes_p.GetVDim() > 1 && fes_p.GetOrdering() != Ordering::byNODES)
   { return false; }
   if (c_fes.GetVDim() > 1 && c_fes.GetOrdering() != Ordering::byNODES)
   { return false; }

   // A LIVE constraint beside a frozen one: the kernel writes E and G for
   // every interior face at once and knows nothing of the seeding
   // ConstructGrad() does, so it would drop the frozen half. Refused rather
   // than taught, the combination being new and the kernel opt-in.
   if (E_lin_data.Size()) { return false; }

   // A nonconforming MASTER face's coupling reaches the coarse element only
   // through the master-to-slave transfer, and the pair kernels write one
   // block per interior face in that face's OWN trace dofs. InteriorFaceList()
   // does not list masters, so the kernel would not merely misplace the coarse
   // side's blocks -- it would drop them. Refused rather than taught; the
   // element loop handles the expansion.
   if (HasNCMasterFaces()) { return false; }

   Array<NonlinearFormIntegrator*> integs;
   Array<BlockNonlinearFormIntegrator*> bintegs;
   NLFaceConstraintIntegrators(integs, bintegs);
   if (integs.Size() + bintegs.Size() == 0) { return false; }

   Array<int> flist;
   InteriorFaceList(flist);
   if (!HDGNLFaceGradCanBatch(c_fes, fes_p, &fes, integs, bintegs, flist))
   { return false; }

   /* **Parallel is no longer refused, and unlike the LINEAR face kernel's
      refusal this one had to be EARNED rather than withdrawn.** It read: a
      shared face is not Mesh::FaceIsInterior(), so in parallel the pair list
      would silently drop every partition boundary. That is true here. The
      element loop these kernels displace skips on `FTr->Elem2No >= 0`, and a
      shared FaceElementTransformations HAS an Elem2No -- the neighbour's
      shifted index -- so with batching on the loop would skip exactly the
      faces InteriorFaceList() cannot contain. The linear kernel's twin of
      this sentence did not follow because MixedSystemForm's loop skips on
      FaceIsInterior() itself; this one does.

      So the lift is a second LIST rather than a predicate change: the shared
      faces are batched too, one pair per face instead of two, through the
      same kernels with a ParMesh. A shared face is one-sided from this rank
      and the element loop always treated it that way -- it never sets
      `type |= 1` there, Elem1No being the local element -- so a shared face
      IS a side-0 pair and needs no new arithmetic, only a source of
      transformations and a side count. That is HDGFacePairSource.

      Measured, and the arms separate the two halves of the claim: lifting
      this predicate WITHOUT batching the shared faces passes at one rank and
      fails at two by 2% to 8% relative, which is the drop the refusal named;
      with them batched the two routes agree to 1e-11 relative at 1, 2, 3 and
      4 ranks. And the per-pair route this is compared against was itself
      checked first -- nothing in this tree had run a nonlinear face
      constraint in parallel -- and is rank-independent to 15 digits. The case
      is "The batched state-carrying face gradient agrees with the per-pair
      route in parallel". */
   return SharedNLFacesCanBatch(integs, bintegs, false);
}

/** @brief Whether this rank's SHARED faces admit the batched pair route.

    True in serial and true where there are none, so a caller can ask
    unconditionally. @a residual picks the stricter of the two predicates,
    exactly as the interior list's caller does. */
bool MixedSystemHybridization::SharedNLFacesCanBatch(
   const Array<NonlinearFormIntegrator*> &integs,
   const Array<BlockNonlinearFormIntegrator*> &bintegs, bool residual) const
{
#ifdef MFEM_USE_MPI
   if (!ParallelC()) { return true; }

   Array<int> sflist;
   SharedFaceList(sflist);
   if (sflist.Size() == 0) { return true; }

   ParMesh *pmesh = c_pfes->GetParMesh();
   return residual
          ? HDGNLFaceResidualCanBatch(c_fes, fes_p, &fes, integs, bintegs,
                                      sflist, pmesh)
          : HDGNLFaceGradCanBatch(c_fes, fes_p, &fes, integs, bintegs, sflist,
                                  pmesh);
#else
   MFEM_CONTRACT_VAR(integs);
   MFEM_CONTRACT_VAR(bintegs);
   MFEM_CONTRACT_VAR(residual);
   return true;
#endif
}

/** @brief The nonlinear interior-face constraint's RESIDUAL for every face at
    once, added into the potential row of @a r_local and the trace row @a y.

    Tier 1 of the nonlinear extension, and the sibling of
    AssembleNLFaceGradBatched(): same face list, same pair indexing, same
    state gather, and HDGNLFaceResidualBatched() is the gradient kernel one
    tensor rank lower. What differs is only the destination -- a residual goes
    to the two rows rather than to E, G, H and D.

    @return false when the integrators do not admit it, leaving the caller's
            element loop to do the work. */
bool MixedSystemHybridization::CanBatchNLFaceResidual() const
{
   // The caller's choice, and the same gate CanBatchNLFaceGrad() carries:
   // the two are the residual and the Jacobian of one constraint and a
   // configuration that batches one should batch the other.
   if (asm_mode != AssemblyMode::Batched) { return false; }

   Array<NonlinearFormIntegrator*> integs;
   Array<BlockNonlinearFormIntegrator*> bintegs;
   NLFaceConstraintIntegrators(integs, bintegs);
   if (integs.Size() + bintegs.Size() == 0) { return false; }

   // Parallel is not refused; see CanBatchNLFaceGrad(), where the shared
   // list and why it is needed are written up.
   if (!NPCEnabled()) { return false; }
   if (fes_p.GetVDim() > 1 && fes_p.GetOrdering() != Ordering::byNODES)
   { return false; }
   if (c_fes.GetVDim() > 1 && c_fes.GetOrdering() != Ordering::byNODES)
   { return false; }

   // A nonconforming MASTER face's coupling reaches the coarse element only
   // through the master-to-slave transfer, and the pair kernels write one
   // block per interior face in that face's OWN trace dofs. InteriorFaceList()
   // does not list masters, so the kernel would not merely misplace the coarse
   // side's blocks -- it would drop them. Refused rather than taught; the
   // element loop handles the expansion.
   if (HasNCMasterFaces()) { return false; }

   // **A boundary constraint is NOT a refusal, and asking for one was the
   // whole reason this predicate never fired.** Both skip sites -- MultNL()'s
   // face loop and LocalNLOperator::AddMultDE() -- test `FTr->Elem2No >= 0`
   // before skipping, so the boundary branch runs in the element loop exactly
   // as it did before, and this kernel covers the interior faces the loop
   // then leaves alone. The first draft refused
   // boundary_constraint_pot_nonlin_integs on the grounds that a half-applied
   // constraint drops the boundary term silently; that is a real failure mode
   // (BdrHyperbolicDirichletIntegrator) but it is not this code's, and the
   // gradient's CanBatchNLFaceGrad() -- verified against the per-pair loop --
   // admits the same fixtures with no such test. Measured: every one of the
   // 74 refusals across [Batched] was this condition, so the route was dead.

   Array<int> flist;
   InteriorFaceList(flist);
   if (flist.Size() == 0) { return false; }
   if (!HDGNLFaceResidualCanBatch(c_fes, fes_p, &fes, integs, bintegs, flist))
   { return false; }
   if (!SharedNLFacesCanBatch(integs, bintegs, true)) { return false; }

   // The uniformity the pair gather needs, asked here rather than discovered
   // half way through the gather -- MultNL() has already SKIPPED the element
   // loop's interior face work by the time the routine runs, so a refusal
   // there would silently drop the term. **The predicate has to be the
   // routine's whole condition**, which is the lesson
   // CanBatchTraceAssembly() was rewritten for.
   const int LDD = Df_f_offsets[1] - Df_f_offsets[0];
   const int LDC = c_fes.GetFaceElement(flist[0])->GetDof() * c_fes.GetVDim();
   if (!NLFacePairsUniform(flist, 2, LDD, LDC)) { return false; }

#ifdef MFEM_USE_MPI
   // The same question of the shared list, at ONE side. Its faces reach the
   // same gather and the same block sizes, and a rank whose partition makes
   // them non-uniform must refuse the whole route rather than half of it --
   // MultNL() has already skipped the element loop's interior face work by
   // the time the routine runs.
   if (ParallelC())
   {
      Array<int> sflist;
      SharedFaceList(sflist);
      if (!NLFacePairsUniform(sflist, 1, LDD, LDC)) { return false; }
   }
#endif
   return true;
}

/// The uniformity the pair gather needs, over @a flist at @a ns sides a face.
bool MixedSystemHybridization::NLFacePairsUniform(const Array<int> &flist,
                                                  int ns,
                                                  int LDD, int LDC) const
{
   Mesh *mesh = fes_p.GetMesh();
   Array<int> p_dofs, c_dofs;
   for (int fi = 0; fi < flist.Size(); fi++)
   {
      const int f = flist[fi];
      c_fes.GetFaceVDofs(f, c_dofs);
      if (c_dofs.Size() != LDC) { return false; }
      int el1, el2;
      mesh->GetFaceElements(f, &el1, &el2);
      const int els[2] = { el1, el2 };
      for (int side = 0; side < ns; side++)
      {
         const int el = els[side];
         if (el < 0) { return false; }
         if (Df_f_offsets[el+1] - Df_f_offsets[el] != LDD) { return false; }
         fes_p.GetElementVDofs(el, p_dofs);
         if (p_dofs.Size() != LDD) { return false; }
      }
   }
   return true;
}

bool MixedSystemHybridization::AssembleNLFaceResidualBatched(
   const Vector &x, BlockVector &r_local, Vector &y, bool checked) const
{
   // **@a checked exists because the predicate is not cheap and MultNL()
   // has already paid for it.** It walks every interior face building four
   // dof lists per face, and MultNL() must ask BEFORE the element loop while
   // this runs after it -- so asking again here doubled the cost of a route
   // whose whole margin is the per-face frame it removes. Measured, 48x48,
   // 20 NPC residuals: 0.4811 -> 0.4298 s at order 1 on quads and
   // 2.0853 -> 1.8656 at order 3 on triangles, which moved the route from
   // 1.05x-1.24x against the per-face loop to 1.17x-1.36x. **A predicate
   // that walks the mesh is not free, and this one was being paid twice.**
   // A parameter and not a cached member, per this class's standing rule
   // that a new data member is a `make clean` in every tree.
   if (!checked && !CanBatchNLFaceResidual()) { return false; }

   Array<NonlinearFormIntegrator*> integs;
   Array<BlockNonlinearFormIntegrator*> bintegs;
   NLFaceConstraintIntegrators(integs, bintegs);
   Array<int> flist;
   InteriorFaceList(flist);
   Mesh *mesh = fes_p.GetMesh();
   const int LDD = Df_f_offsets[1] - Df_f_offsets[0];
   const int LDC = c_fes.GetFaceElement(flist[0])->GetDof() * c_fes.GetVDim();

   // ONE PASS PER LIST, and the shared list is the second. A shared face is
   // one pair rather than two and its transformations come from the ParMesh;
   // everything else -- the gather, the kernel, the scatter -- is the same,
   // which is why HDGFacePairSource exists and a second kernel does not. See
   // CanBatchNLFaceGrad() for why the partition boundary has to be covered
   // here rather than left to the element loop.
   Array<int> p_dofs, c_dofs;
   Vector p_l, x_f, blk;
   auto pass = [&](const Array<int> &list, int ns, ParMesh *pmesh)
   {
      const int NF = list.Size();
      if (NF == 0) { return; }
      const int NP = ns * NF;

      // The same gather AssembleNLFaceGradBatched() does, and it should be
      // shared with it the moment either changes.
      Vector el_state(NP * LDD), tr_state(NP * LDC);
      Array<int> pair_el(NP), pair_face(NP);
      for (int fi = 0; fi < NF; fi++)
      {
         const int f = list[fi];
         int el1, el2;
         mesh->GetFaceElements(f, &el1, &el2);
         const int els[2] = { el1, el2 };
         c_fes.GetFaceVDofs(f, c_dofs);
         x.GetSubVector(c_dofs, x_f);
         for (int side = 0; side < ns; side++)
         {
            const int p = ns * fi + side;
            const int el = els[side];
            fes_p.GetElementVDofs(el, p_dofs);
            mixed_system_p.GetSubVector(p_dofs, p_l);
            for (int i = 0; i < LDD; i++) { el_state(p * LDD + i) = p_l(i); }
            for (int i = 0; i < LDC; i++) { tr_state(p * LDC + i) = x_f(i); }
            pair_el[p] = el;
            pair_face[p] = f;
         }
      }

      Vector r_el, r_tr;
      HDGNLFaceResidualBatched(c_fes, fes_p, &fes, integs, bintegs, list,
                               el_state, tr_state, r_el, r_tr, pmesh);

      // The scatter stays on the host: it is one AddElementVector per pair
      // over dof lists this routine already has, and the pairs of an element
      // collide on the potential row exactly as the element loop's faces do.
      // Batching it wants the (element, local face) maps
      // LinearResidualBatched() uses, which this route does not build -- a
      // real next step, not a defect.
      const real_t *pre = r_el.HostRead(), *prt = r_tr.HostRead();
      for (int p = 0; p < NP; p++)
      {
         fes_p.GetElementVDofs(pair_el[p], p_dofs);
         blk.SetSize(LDD);
         for (int i = 0; i < LDD; i++) { blk(i) = pre[p * LDD + i]; }
         r_local.GetBlock(1).AddElementVector(p_dofs, blk);

         c_fes.GetFaceVDofs(pair_face[p], c_dofs);
         blk.SetSize(LDC);
         for (int i = 0; i < LDC; i++) { blk(i) = prt[p * LDC + i]; }
         y.AddElementVector(c_dofs, blk);
      }
   };

   pass(flist, 2, NULL);
#ifdef MFEM_USE_MPI
   if (ParallelC())
   {
      Array<int> sflist;
      SharedFaceList(sflist);
      pass(sflist, 1, c_pfes->GetParMesh());
   }
#endif
   return true;
}

bool MixedSystemHybridization::AssembleNLFaceGradBatched(const Vector &x) const
{
   if (!CanBatchNLFaceGrad()) { return false; }

   Array<NonlinearFormIntegrator*> integs;
   Array<BlockNonlinearFormIntegrator*> bintegs;
   NLFaceConstraintIntegrators(integs, bintegs);

   Array<int> flist, sflist;
   InteriorFaceList(flist);
#ifdef MFEM_USE_MPI
   if (ParallelC()) { SharedFaceList(sflist); }
#endif
   if (flist.Size() == 0 && sflist.Size() == 0) { return true; }

   Mesh *mesh = fes_p.GetMesh();
   const int LDD = Df_f_offsets[1] - Df_f_offsets[0];
   const int LDC = c_fes.GetFaceElement(
                      flist.Size() ? flist[0] : sflist[0])->GetDof() * c_fes.GetVDim();

   Array<int> p_dofs, c_dofs;
   Vector p_l, x_f;

   // ONE PASS PER LIST; the shared list is the second and carries one pair
   // per face rather than two. See CanBatchNLFaceGrad() for why the partition
   // boundary has to be covered here rather than left to the element loop,
   // and HDGFacePairSource for why this is a second list and not a second
   // kernel.
   auto pass = [&](const Array<int> &list, int ns, ParMesh *pmesh)
   {
      const int NF = list.Size();
      if (NF == 0) { return; }
      const int NP = ns * NF;

      Array<int> D_off(NP), E_off(NP), G_off(NP), H_off(NP);
      Vector el_state(NP * LDD), tr_state(NP * LDC);

      for (int fi = 0; fi < NF; fi++)
      {
         const int f = list[fi];
         int el1, el2;
         mesh->GetFaceElements(f, &el1, &el2);
         const int els[2] = { el1, el2 };

         c_fes.GetFaceVDofs(f, c_dofs);
         x.GetSubVector(c_dofs, x_f);
         MFEM_VERIFY(x_f.Size() == LDC, "trace block size is not uniform");

         for (int side = 0; side < ns; side++)
         {
            const int p = ns * fi + side;
            const int el = els[side];
            MFEM_VERIFY(Df_f_offsets[el+1] - Df_f_offsets[el] == LDD,
                        "potential block size is not uniform");

            D_off[p] = Df_offsets[el];
            // Side 2's E and G blocks follow side 1's, which is the offset
            // AssembleHDGGrad() computes from ELEMENT 1's potential dof
            // count -- LDD here, the batched route having already refused a
            // non-uniform potential block just above. A SHARED
            // face has no side 2 and AllocEG() sized it for one, so ns == 1
            // keeps this at zero -- which is where the per-pair route leaves
            // that face's blocks too.
            const int eg = side ? (LDC * LDD) : 0;
            E_off[p] = E_offsets[f] + eg;
            G_off[p] = G_offsets[f] + eg;
            H_off[p] = H_offsets[f];

            fes_p.GetElementVDofs(el, p_dofs);
            MFEM_VERIFY(p_dofs.Size() == LDD, "potential vdof count is not "
                        "uniform: " << p_dofs.Size() << " against " << LDD);
            mixed_system_p.GetSubVector(p_dofs, p_l);
            for (int i = 0; i < LDD; i++) { el_state(p * LDD + i) = p_l(i); }
            for (int i = 0; i < LDC; i++) { tr_state(p * LDC + i) = x_f(i); }
         }
      }

      HDGNLFaceGradScatterBatched(c_fes, fes_p, &fes, integs, bintegs, list,
                                  el_state, tr_state, D_off, E_off, G_off,
                                  H_off, Df_data, E_data, G_data, H_data,
                                  pmesh);
   };

   // D, E, G and H arrive here from the HOST element loop, which reached them
   // through raw pointers -- and a raw host write does not invalidate a
   // device copy. What makes the ReadWrite() below see them at all is that
   // SyncLocalBlocksToHost(), at the top of MultNL(), hands the host
   // OWNERSHIP and not merely a readable copy; see the note there, which
   // carries the measurement. Without that this kernel accumulated onto the
   // previous gradient's device data from the second evaluation onward.
   pass(flist, 2, NULL);
#ifdef MFEM_USE_MPI
   if (sflist.Size()) { pass(sflist, 1, c_pfes->GetParMesh()); }
#endif

   // The kernel took D, E, G and H through Vector::ReadWrite(), whose default
   // is on_dev = true, so they come back marked valid on the device -- and
   // ComputeH(), which runs next, indexes them raw as &Df_data[...] on the
   // host. Found by running it: under Device("debug") the batched route
   // faulted inside NPCGradient() at order 0 with an address and nothing
   // else, where the per-pair route got through. Same shape as the offsets
   // note on SyncLocalBlocksToHost() itself, and the same fix.
   SyncLocalBlocksToHost();
   return true;
}

/// The interior faces, which is what the batched face assembly covers.
void MixedSystemHybridization::InteriorFaceList(Array<int> &flist) const
{
   Mesh *mesh = fes_p.GetMesh();
   flist.SetSize(0);
   for (int f = 0; f < mesh->GetNumFaces(); f++)
   {
      if (mesh->FaceIsInterior(f)) { flist.Append(f); }
   }
}

bool MixedSystemHybridization::AssemblePotFaceMatricesBatched()
{
   if (!CanBatchPotFaceAssembly()) { return false; }

   Array<BilinearFormIntegrator*> integs;
   PotFaceConstraintIntegrators(integs);

   Array<int> flist;
   InteriorFaceList(flist);
   if (flist.Size() == 0) { return true; }

   // Vector views carrying the arrays' Memory -- not GetData(), for the
   // reason on InvertA(): a raw pointer pins the kernel to the host.
   Vector Ev, Gv, Hv, Dv;
   Ev.NewMemoryAndSize(E_data.GetMemory(), E_data.Size(), false);
   Gv.NewMemoryAndSize(G_data.GetMemory(), G_data.Size(), false);
   Hv.NewMemoryAndSize(H_data.GetMemory(), H_data.Size(), false);
   Dv.NewMemoryAndSize(Df_data.GetMemory(), Df_data.Size(), false);

   HDGFaceScatterBatched(c_fes, fes_p, integs, flist, E_offsets, H_offsets,
                         Df_offsets, Ev, Gv, Hv, Dv);

   E_data.GetMemory().Sync(Ev.GetMemory());
   G_data.GetMemory().Sync(Gv.GetMemory());
   H_data.GetMemory().Sync(Hv.GetMemory());
   Df_data.GetMemory().Sync(Dv.GetMemory());
   D_empty = false;

   // NO copy back here. The boundary pass runs next and may be a kernel too,
   // and syncing between them would pull D to the host only to push it back.
   // MixedSystemForm::AssemblePotHDGFaces() calls SyncLocalBlocksToHost() once,
   // after both -- which it must, because ComputeElementH() and every face
   // loop after it read these through raw pointers.
   //
   // That sync is not optional and its absence is not a warning. Under
   // Device("debug") the first host reader faults, in
   // DenseMatrix::operator+= inside AssemblePotMassMatrix(), naming neither
   // the array nor the routine that left it there; under CUDA it does not
   // fault at all and the answer comes back 60% wrong.
   return true;
}

#ifdef MFEM_USE_MPI

/// This rank's shared faces, by local face index.
void MixedSystemHybridization::SharedFaceList(Array<int> &flist) const
{
   flist.SetSize(0);
   if (!ParallelC()) { return; }

   ParMesh *pmesh = c_pfes->GetParMesh();
   const int nsf = pmesh->GetNSharedFaces();
   flist.Reserve(nsf);
   for (int i = 0; i < nsf; i++) { flist.Append(pmesh->GetSharedFace(i)); }
}

bool MixedSystemHybridization::CanBatchPotSharedFaceAssembly() const
{
   if (asm_mode != AssemblyMode::Batched) { return false; }

   // NPC only, and it is CanBatchPotFaceAssembly()'s policy rather than a
   // second decision: the kernel writes H into H_data, which is where the
   // per-face route puts it only under NPC. The design for lifting it, and
   // the caller's decision not to, are recorded there.
   if (!NPCEnabled()) { return false; }

   // A serial run of a parallel build has no shared faces and no ParMesh to
   // ask; the empty list below would say the same thing, one virtual call
   // later.
   if (!ParallelC()) { return false; }

   /* **A nonconforming shared face is refused, and this one IS a missing
      road rather than an inherited wording.** ComputeAndAssemblePotFaceMatrix()
      carries an NC branch for the slave faces -- AssembleNCSlaveEGFaceMatrix()
      onto the master's slot, AssembleNCSlaveHFaceMatrix() for the trace block
      -- and this kernel writes each face's own slot directly, so on a mesh
      with hanging nodes it would put the slave's blocks where nothing reads
      them. The element-major loops learned that transfer; these face kernels
      have not, and CanBatchNLFaceGrad() declines HasNCMasterFaces() for the
      same reason. Refused on the whole mesh rather than per face because the
      kernel takes one list. */
   Mesh *mesh = fes_p.GetMesh();
   if (mesh->Nonconforming()) { return false; }

   Array<BilinearFormIntegrator*> integs;
   PotFaceConstraintIntegrators(integs);
   if (integs.Size() == 0) { return false; }

   Array<int> flist;
   SharedFaceList(flist);
   if (flist.Size() == 0) { return false; }

   return HDGSharedFaceScatterCanBatch(c_fes, fes_p, *c_pfes->GetParMesh(),
                                       integs, flist);
}

bool MixedSystemHybridization::AssemblePotSharedFaceMatricesBatched()
{
   if (!CanBatchPotSharedFaceAssembly()) { return false; }

   Array<BilinearFormIntegrator*> integs;
   PotFaceConstraintIntegrators(integs);

   Array<int> flist;
   SharedFaceList(flist);

   // Vector views carrying the arrays' Memory -- not GetData(), for the
   // reason on InvertA(): a raw pointer pins the kernel to the host.
   Vector Ev, Gv, Hv, Dv;
   Ev.NewMemoryAndSize(E_data.GetMemory(), E_data.Size(), false);
   Gv.NewMemoryAndSize(G_data.GetMemory(), G_data.Size(), false);
   Hv.NewMemoryAndSize(H_data.GetMemory(), H_data.Size(), false);
   Dv.NewMemoryAndSize(Df_data.GetMemory(), Df_data.Size(), false);

   HDGSharedFaceScatterBatched(c_fes, fes_p, *c_pfes->GetParMesh(), integs,
                               flist, E_offsets, H_offsets, Df_offsets,
                               Ev, Gv, Hv, Dv);

   E_data.GetMemory().Sync(Ev.GetMemory());
   G_data.GetMemory().Sync(Gv.GetMemory());
   H_data.GetMemory().Sync(Hv.GetMemory());
   Df_data.GetMemory().Sync(Dv.GetMemory());
   D_empty = false;

   // **The sync IS here, where the interior pass deliberately leaves it to its
   // caller.** MixedSystemForm::AssemblePotHDGFaces() runs the interior and boundary
   // passes back to back and syncs once after both; this pass runs from
   // ParMixedSystemForm::AssemblePotHDGSharedFaces(), AFTER that sync has already
   // happened, and nothing follows it. Leaving it out is not a warning: under
   // Device("debug") the first host reader faults inside
   // AssemblePotMassMatrix(), naming neither the array nor the routine that
   // left it there, and under CUDA it does not fault at all. The face blocks
   // made readable and D left, as at the end of MixedSystemForm's face group; see
   // SyncLocalBlocksToHost().
   SyncLocalBlocksToHost(LB_NONE, LB_EVERY & ~LB_FACE);

   return true;
}

#endif // MFEM_USE_MPI

void MixedSystemHybridization::ComputeAndAssemblePotBdrFaceMatrix(
   int bface, DenseMatrix &elmat1, Array<int> &vdofs, int skip_zeros)
{
   Mesh *mesh = fes_p.GetMesh();
   const FiniteElement *tr_fe, *fe;
   DenseMatrix elmat, elmat_aux, h_elmat;
   Array<int> c_dofs;

   const int face = mesh->GetBdrElementFaceIndex(bface);
   tr_fe = c_fes.GetFaceElement(face);
   c_fes.GetFaceVDofs(face, c_dofs);
   const int c_dof = c_dofs.Size();

   FaceElementTransformations *ftr = mesh->GetFaceElementTransformations(face);
   fes_p.GetElementVDofs(ftr->Elem1No, vdofs);
   fe = fes_p.GetFE(ftr->Elem1No);
   const int ndof = fe->GetDof() * fes_p.GetVDim();

   MFEM_ASSERT(boundary_constraint_pot_integs.size() > 0,
               "No boundary constraint integrators");

   const int bdr_attr = mesh->GetBdrAttribute(bface);
   for (size_t i = 0; i < boundary_constraint_pot_integs.size(); i++)
   {
      if (boundary_constraint_pot_integs_marker[i]
          && (*boundary_constraint_pot_integs_marker[i])[bdr_attr-1] == 0) { continue; }

      boundary_constraint_pot_integs[i]->AssembleHDGFaceMatrix(*tr_fe, *fe, *fe, *ftr,
                                                               elmat_aux);

      if (elmat.Size() > 0)
      { elmat += elmat_aux; }
      else
      { elmat = elmat_aux; }
   }

   if (elmat.Size() == 0) { return; }

   MFEM_ASSERT(elmat.Width() == ndof+c_dof &&
               elmat.Height() == ndof+c_dof,
               "Size mismatch");

   // assemble D element matrices
   elmat1.CopyMN(elmat, ndof, ndof, 0, 0);
   AssemblePotMassMatrix(ftr->Elem1No, elmat1);

   // assemble E constraint
   DenseMatrix E_f_1(&E_data[E_offsets[face]], ndof, c_dof);
   E_f_1.CopyMN(elmat, ndof, c_dof, 0, ndof);

   // assemble G constraint
   DenseMatrix G_f(&G_data[G_offsets[face]], c_dof, ndof);
   G_f.CopyMN(elmat, c_dof, ndof, ndof, 0);

   // assemble H matrix -- the same choice of destination as the interior case
   if (NPCEnabled())
   {
      DenseMatrix H_f(&H_data[H_offsets[face]], c_dof, c_dof);
      H_f.CopyMN(elmat, c_dof, c_dof, ndof, ndof);
   }
   else
   {
      if (!H) { H.reset(new SparseMatrix(c_fes.GetVSize())); }
      h_elmat.CopyMN(elmat, c_dof, c_dof, ndof, ndof);
      H->AddSubMatrix(c_dofs, c_dofs, h_elmat, skip_zeros);
   }
}

/** Filtered IN PLACE, and neither the temporary nor the DeleteAll() this used
    to carry is an accident of style.

    It read `Array<int> vdofs; fes.GetElementVDofs(el, vdofs); fdofs.DeleteAll();
    ... fdofs.Append(...)`, which is two allocations per call and one free of
    the CALLER's buffer. The temporary starts at capacity zero, so
    GetElementVDofs() allocates it and DofsToVDofs() then grows it to vdim
    times that -- two malloc/free pairs -- and DeleteAll() guarantees the
    caller reallocates on the next element however carefully it hoisted its
    array. Measured over `convdiff -p 6 -nl -dg -hb -npc` at 256 elements:
    6,912 blocks of 90,949, from this routine and GetEDofs() together.

    The retained dofs are a subsequence of the full list, so the filter can run
    in place with one cursor and no second array. */
void MixedSystemHybridization::GetFDofs(int el, Array<int> &fdofs) const
{
   const int o = hat_offsets[el];
   const int s = hat_offsets[el+1] - o;
   fes.GetElementVDofs(el, fdofs);
   MFEM_ASSERT(fdofs.Size() == s, "Incompatible DOF sizes");
   int k = 0;
   for (int i = 0; i < s; i++)
   {
      if (hat_dofs_marker[i + o] != 1) { fdofs[k++] = fdofs[i]; }
   }
   fdofs.SetSize(k);
}

/// The eliminated dofs, filtered in place; see GetFDofs() for why in place.
void MixedSystemHybridization::GetEDofs(int el, Array<int> &edofs) const
{
   const int o = hat_offsets[el];
   const int s = hat_offsets[el+1] - o;
   fes.GetElementVDofs(el, edofs);
   MFEM_ASSERT(edofs.Size() == s, "Incompatible DOF sizes");
   int k = 0;
   for (int i = 0; i < s; i++)
   {
      if (hat_dofs_marker[i + o] == 1) { edofs[k++] = edofs[i]; }
   }
   edofs.SetSize(k);
}

FaceElementTransformations *MixedSystemHybridization::GetFaceTransformation(
   int f) const
{
   int el1, el2;
   fes.GetMesh()->GetFaceElements(f, &el1, &el2);

   FaceElementTransformations *FTr;
   if (el2 >= 0)
   {
      FTr = fes.GetMesh()->GetFaceElementTransformations(f);
   }
#ifdef MFEM_USE_MPI
   else if (ParallelC() && c_pfes->GetParMesh()->FaceIsTrueInterior(f))
   {
      FTr = c_pfes->GetParMesh()->GetSharedFaceTransformationsByLocalIndex(f);
   }
#endif
   else
   {
      FTr = fes.GetMesh()->GetFaceElementTransformations(f, 21);
   }

   return FTr;
}

void MixedSystemHybridization::BuildElementDofMaps() const
{
   const int NE = fes.GetNE();
   const int na = Af_f_offsets.Last(), nd = Df_f_offsets.Last();
   // el_c_dofs is built in this same pass, so this early-out covers it: if
   // the u/p maps are here then the trace map was either built or
   // deliberately emptied. Asking about its SIZE instead would rebuild the
   // whole thing every call on a mesh that cannot support it.
   if (el_u_dofs.Size() == na && el_p_dofs.Size() == nd) { return; }

   el_u_dofs.SetSize(na);
   el_p_dofs.SetSize(nd);

   Array<int> u_vdofs, p_dofs;
   for (int el = 0; el < NE; el++)
   {
      GetFDofs(el, u_vdofs);
      MFEM_ASSERT(u_vdofs.Size() == Af_f_offsets[el+1] - Af_f_offsets[el],
                  "Internal error.");
      std::copy(u_vdofs.begin(), u_vdofs.end(),
                el_u_dofs.begin() + Af_f_offsets[el]);

      fes_p.GetElementVDofs(el, p_dofs);
      MFEM_ASSERT(p_dofs.Size() == Df_f_offsets[el+1] - Df_f_offsets[el],
                  "Internal error.");
      std::copy(p_dofs.begin(), p_dofs.end(),
                el_p_dofs.begin() + Df_f_offsets[el]);
   }

   // The TRACE map, which is the third of the three and the one the batched
   // linear residual gathers x with. Only buildable when the mesh gives one
   // face count per element and one trace size per face -- the same
   // uniformity BuildElementHFaceMap() asks for, and for the same reason: the
   // element-blocked trace vector has to have one stride. Left EMPTY when it
   // does not hold, which is what CanBatchLinearResidual() tests.
   {
      Array<int> faces, c_dofs;
      GetElementFaces(0, faces);
      const int nf = faces.Size();
      const int vdim = c_fes.GetVDim();
      const int nc = (nf > 0)
                     ? c_fes.GetFaceElement(faces[0])->GetDof() * vdim : 0;
      bool uniform = (nf > 0 && nc > 0);
      if (uniform)
      {
         el_c_dofs.SetSize(NE*nf*nc);
         for (int el = 0; el < NE && uniform; el++)
         {
            GetElementFaces(el, faces);
            if (faces.Size() != nf) { uniform = false; break; }
            for (int lf = 0; lf < nf; lf++)
            {
               c_fes.GetFaceVDofs(faces[lf], c_dofs);
               if (c_dofs.Size() != nc) { uniform = false; break; }
               for (int j = 0; j < nc; j++)
               {
                  // A negative index is an orientation flip, which the gather
                  // kernels do not decode. Refused rather than mishandled;
                  // DG_Interface produces none.
                  if (c_dofs[j] < 0) { uniform = false; break; }
                  el_c_dofs[(el*nf + lf)*nc + j] = c_dofs[j];
               }
            }
         }
      }
      if (!uniform) { el_c_dofs.SetSize(0); }
      else { el_c_dofs.UseDevice(true); }
   }

   // The kernel side of GetSubVector()/SetSubVector() is chosen by
   // dofs.UseDevice() || elemvect.UseDevice(), so this is half of what sends
   // the gather to the device; the blocked vector at each call site is the
   // other half.
   el_u_dofs.UseDevice(true);
   el_p_dofs.UseDevice(true);
}

void MixedSystemHybridization::FaceBlocksToHost() const
{
   // And the offsets they are indexed by: the seam's and the batched face
   // kernels read those on the device too, and a raw Array<int>::operator[]
   // after that faults under Device("debug").
   if (Ct_offsets.Size()) { Ct_offsets.HostRead(); }
   if (E_offsets.Size()) { E_offsets.HostRead(); }
   if (G_offsets.Size()) { G_offsets.HostRead(); }
   if (H_offsets.Size()) { H_offsets.HostRead(); }
   if (Ct_data.Size()) { Ct_data.HostRead(); }
   if (E_data.Size()) { E_data.HostRead(); }
   if (G_data.Size()) { G_data.HostRead(); }
   if (H_data.Size()) { H_data.HostRead(); }
   if (Bnl_data.Size()) { Bnl_data.HostRead(); }
}

void MixedSystemHybridization::SyncLocalBlocksToHost(unsigned own,
                                                     unsigned leave) const
{
   MFEM_ASSERT(!(own & leave), "an array cannot be both owned and left");

   // The OFFSET arrays as well as the data, and they are the sharper half.
   // The batched element mass hands these straight to a kernel, so
   // Array<int>::Read() -- whose default is on_dev = true -- marks them valid
   // there; and every host reader indexes them raw, as Af_offsets[el]. The
   // fault that follows names an address and nothing else. Same shape as the
   // Af_ipiv note on InvertA(), and found the same way.
   if (hat_offsets.Size()) { hat_offsets.HostRead(); }
   if (Af_offsets.Size()) { Af_offsets.HostRead(); }
   if (Af_f_offsets.Size()) { Af_f_offsets.HostRead(); }
   if (Bf_offsets.Size()) { Bf_offsets.HostRead(); }
   if (Df_offsets.Size()) { Df_offsets.HostRead(); }
   if (Df_f_offsets.Size()) { Df_f_offsets.HostRead(); }
   if (E_offsets.Size()) { E_offsets.HostRead(); }
   if (H_offsets.Size()) { H_offsets.HostRead(); }
   // Ct's too, which every host face loop indexes raw (GetCtFaceMatrix()),
   // and which the seam and HDGMarkEmptyTraceRows() read on the device.
   if (Ct_offsets.Size()) { Ct_offsets.HostRead(); }
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   if (Ae_offsets.Size()) { Ae_offsets.HostRead(); }
   if (Be_offsets.Size()) { Be_offsets.HostRead(); }
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   // HostReadWrite() AND NOT HostRead(), which is the whole of a defect that
   // cost two device-only wrong answers; the reason is on the declaration.
   // A read leaves BOTH copies valid, and every host loop below writes these
   // blocks through raw pointers, which does not invalidate the device side --
   // so the next kernel found a valid, stale device copy and skipped its
   // upload. Taking ownership here is what makes the host loop's work the
   // thing a kernel sees.
   //
   // Only what @a own names, though: a sync followed by READERS alone leaves
   // the device copies valid, so the next kernel need not upload what no one
   // touched. See the declaration for the sites and the rule that makes it
   // safe. And not at all what @a leave names, whose host readers sync for
   // themselves. The offsets above are synced whatever it says: the batched
   // branches' host face loops index them too.
   auto sync = [own, leave](unsigned set, auto &a)
   {
      if (!a.Size() || (leave & set)) { return; }
      if (own & set) { a.HostReadWrite(); }
      else { a.HostRead(); }
   };
   if (Ct_data.Size()) { Ct_data.HostRead(); }
   sync(LB_FACE, E_data);
   sync(LB_FACE, G_data);
   sync(LB_FACE, H_data);
   sync(LB_FLUX, Af_data);
   sync(LB_FACTORS, Af_ipiv);
   sync(LB_DIV, Bf_data);
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   // The ELIMINATED blocks, which the batched flux mass writes alongside Af
   // and which EliminateVDofsInRHS() reads on the host. They were missing
   // from this list and the debug backend faulted on Ae the first time the
   // mass kernel ran with a Device configured.
   sync(LB_ELIM, Ae_data);
   sync(LB_DIV, Be_data);
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   sync(LB_BNL, Bnl_data);
   sync(LB_POT, Df_data);
   // Read, whatever @a own says: nothing writes the linear backup through a
   // raw pointer -- Finalize() fills it by Vector assignment, and its readers
   // (ConstructGrad()'s `D += D_lin`, ComputeElementH() under FluxNL, the
   // `Df_data += Df_lin_data` kernel) only read it.
   if (Df_lin_data.Size()) { Df_lin_data.HostRead(); }
   // A's backup the same way, which Finalize() now copies on the device when
   // A is valid there (HDGCopyBlocks()). Left with A when @a leave names
   // #LB_FLUX: its readers are A's.
   if (Af_lin_data.Size() && !(leave & LB_FLUX)) { Af_lin_data.HostRead(); }
   sync(LB_FACTORS, Df_ipiv);
   sync(LB_FACTORS, Sf_data);
   sync(LB_FACTORS, Sf_ipiv);
   // Ct_data stays on HostRead() above, and it is a declaration of scope
   // rather than a judgement that it is safe: it is not `mutable`, so a const
   // method cannot take ownership of it, and nothing rewrites it on the host
   // BETWEEN two kernel passes -- ConstructC() builds it once and takes it
   // itself when a host pass follows its kernel. Ae_data, Bf_data and
   // Be_data were in the same position until the blocks started being
   // zeroed on the device, which made the host assembly fallbacks raw
   // writers after a device write. They now name #LB_ELIM and #LB_DIV.
}

void MixedSystemHybridization::BuildElementColouring() const
{
   if (colour_offsets.Size() > 0) { return; }

   Mesh *mesh = fes.GetMesh();
   const int NE = fes.GetNE();

   Array<int> colours;
   mesh->GetElementColoring(colours);

   int ncol = 0;
   for (int el = 0; el < NE; el++) { ncol = std::max(ncol, colours[el] + 1); }

   // counting sort of the elements by colour
   colour_offsets.SetSize(ncol + 1);
   colour_offsets = 0;
   for (int el = 0; el < NE; el++) { colour_offsets[colours[el] + 1]++; }
   colour_offsets.PartialSum();

   Array<int> fill(colour_offsets);
   colour_order.SetSize(NE);
   for (int el = 0; el < NE; el++) { colour_order[fill[colours[el]]++] = el; }

   // Warm whatever the element loop would otherwise build lazily inside the
   // parallel region. These are all const accessors that fill a shared table
   // on first use, and a race there is not a wrong answer but a corrupt one.
   // Cheap insurance, once, and it is why this lives with the colouring
   // rather than beside it.
   if (NE > 0)
   {
      Array<int> dofs, faces, oris;
      switch (mesh->Dimension())
      {
         case 1: mesh->GetElementVertices(0, faces); break;
         case 2: mesh->GetElementEdges(0, faces, oris); break;
         case 3: mesh->GetElementFaces(0, faces, oris); break;
      }
      fes_p.GetElementVDofs(0, dofs);
      GetFDofs(0, dofs);
      for (int f = 0; f < faces.Size(); f++)
      {
         c_fes.GetFaceVDofs(faces[f], dofs);
         c_fes.GetFaceElement(faces[f]);
      }
   }
}

FaceElementTransformations *MixedSystemHybridization::GetFaceTransformation(
   int f, TransWorkspace &ws) const
{
   // The same three branches as the shared-cache overload above, through the
   // caller-allocated Mesh/ParMesh entry points. Kept as a separate function
   // rather than a defaulted argument so the serial path is provably the one
   // it always was.
   int el1, el2;
   fes.GetMesh()->GetFaceElements(f, &el1, &el2);

   if (el2 >= 0)
   {
      fes.GetMesh()->GetFaceElementTransformations(f, ws.face, ws.f1, ws.f2);
   }
#ifdef MFEM_USE_MPI
   else if (ParallelC() && c_pfes->GetParMesh()->FaceIsTrueInterior(f))
   {
      c_pfes->GetParMesh()->GetSharedFaceTransformationsByLocalIndex(
         f, ws.face, ws.f1, ws.f2);
   }
#endif
   else
   {
      fes.GetMesh()->GetFaceElementTransformations(f, ws.face, ws.f1, ws.f2, 21);
   }

   return &ws.face;
}

void MixedSystemHybridization::AssembleCtFaceMatrix(int face,
                                                    const DenseMatrix &elmat)
{
   const Mesh *mesh = fes.GetMesh();
   const int num_faces = mesh->GetNumFaces();
   int el1, el2;
   mesh->GetFaceElements(face, &el1, &el2);

   const int hat_size_1 = hat_offsets[el1+1] - hat_offsets[el1];
   const int f_size_1 = Af_f_offsets[el1+1] - Af_f_offsets[el1];
   const int c_size = c_fes.GetFaceElement(face)->GetDof() * c_fes.GetVDim();

   int inf1, inf2, nc;
   if (mesh->Nonconforming())
   {
      mesh->GetFaceInfos(face, &inf1, &inf2, &nc);
      MFEM_ASSERT(nc < 0 || el2 >= 0 ||
                  inf2 >= 0, "Master face should not be integrated directly!");
   }
   else
   {
      inf1 = inf2 = nc = -1;
   }

   //el1
   if (nc >= 0 && face >= num_faces)
   {
      // ghost slave
      DenseMatrix Ct_face(f_size_1, c_size);
      AssembleCtSubMatrix(el1, elmat, Ct_face);
      AssembleNCSlaveCtFaceMatrix(face, Ct_face);
      return;
   }
   DenseMatrix Ct_face_1(&Ct_data[Ct_offsets[face]], f_size_1, c_size);
   AssembleCtSubMatrix(el1, elmat, Ct_face_1);

   //el2
   if (el2 >= 0)
   {
      //const int hat_size_2 = hat_offsets[el2+1] - hat_offsets[el2];
      const int f_size_2 = Af_f_offsets[el2+1] - Af_f_offsets[el2];

      if (nc >= 0)
      {
         //interior slave
         DenseMatrix Ct_face(f_size_2, c_size);
         AssembleCtSubMatrix(el2, elmat, Ct_face, hat_size_1);
         AssembleNCSlaveCtFaceMatrix(face, Ct_face);
         return;
      }
      DenseMatrix Ct_face_2(&Ct_data[Ct_offsets[face] + f_size_1*c_size],
                            f_size_2, c_size);
      AssembleCtSubMatrix(el2, elmat, Ct_face_2, hat_size_1);
   }
}

void MixedSystemHybridization::AssembleCtSubMatrix(int el,
                                                   const DenseMatrix &elmat,
                                                   DenseMatrix &Ct_, int ioff)
{
   const int hat_offset = hat_offsets[el];
   const int hat_size = hat_offsets[el+1] - hat_offset;

   int row = 0;
   for (int i = 0; i < hat_size; i++)
   {
      // Atomic because ConstructC()'s threaded face loop reaches this from
      // every face of an element at once; see there. The mark below only ever
      // turns a 0 into a -1, so this read of "is it 1" sees the same answer
      // whichever face got there first.
      int mark;
#ifdef MFEM_USE_OPENMP
      #pragma omp atomic read
#endif
      mark = hat_dofs_marker[hat_offset + i];
      if (mark == 1) { continue; }
      bool bzero = true;
      for (int j = 0; j < Ct_.Width(); j++)
      {
         const real_t val = elmat(i + ioff, j);
         if (val == 0.) { continue; }
         Ct_(row, j) = val;
         bzero = false;
      }
      if (!bzero)
      {
         //mark the hat dof as "boundary" if the row is non-zero
#ifdef MFEM_USE_OPENMP
         #pragma omp atomic write
#endif
         hat_dofs_marker[hat_offset + i] = -1;
      }
      row++;
   }
   MFEM_ASSERT(row == Af_f_offsets[el+1] - Af_f_offsets[el], "Internal error.");
}

/** @brief The transfer matrix from a nonconforming MASTER face's trace dofs
    to one SLAVE sub-face's, orientation and sign included.

    `I` comes back with the slave's dof count as its height and the master's as
    its width, so it maps master coefficients to slave ones: the trace function
    the master carries, restricted to the slave. That direction is what both
    consumers want -- the linear route compounds a slave block onto the master
    as `I^T B_s I`, and the element-major nonlinear route evaluates at
    `I lambda_m` and transfers the result back with `I^T`.

    Returns false when @a slave_face is not a slave, or when its master is a
    ghost (`>= GetNumFaces()`), which a caller must treat as "nothing to do"
    rather than as an error.

    **This was extracted rather than written.** It is the block that sat inside
    AssembleNCSlaveFaceMatrix(), moved out unchanged, and the reason for moving
    it is the acceptance test for a nonlinear face constraint on a hanging-node
    mesh: the two routes must agree to round-off, which is a far weaker claim if
    they build their transfers from two copies of this arithmetic. There is now
    one copy. */
bool MixedSystemHybridization::GetNCSlaveTransfer(int slave_face,
                                                  DenseMatrix &I,
                                                  int &master_face) const
{
   const Mesh *mesh = fes.GetMesh();
   if (!mesh->Nonconforming()) { return false; }

   const int dim = mesh->Dimension();
   const int num_faces = mesh->GetNumFaces();
   auto &nclist = mesh->ncmesh->GetNCList(dim-1);
   const FiniteElementCollection *c_fec = c_fes.FEColl();

   auto find = nclist.GetMeshIdAndType(slave_face);
   if (find.type != NCMesh::NCList::MeshIdType::SLAVE) { return false; }
   const NCMesh::Slave &slave = static_cast<const NCMesh::Slave&>(*find.id);
   if (slave.master >= num_faces) { return false; }

   master_face = slave.master;

   const Geometry::Type geom_m = mesh->GetFaceGeometry(slave.master);
   const Geometry::Type geom_s = slave.Geom();

   IsoparametricTransformation T;
   DenseMatrix Iraw;

   const FiniteElement *fe_m = c_fes.GetFaceElement(slave.master);
   switch (geom_m)
   {
      case Geometry::SQUARE:   T.SetFE(&QuadrilateralFE); break;
      case Geometry::TRIANGLE: T.SetFE(&TriangleFE); break;
      case Geometry::SEGMENT:  T.SetFE(&SegmentFE); break;
      default: MFEM_ABORT("unsupported geometry");
   }

   nclist.OrientedPointMatrix(slave, T.GetPointMat());
   const FiniteElement *fe_s = c_fes.GetFaceElement(slave.index);
   fe_s->GetTransferMatrix(*fe_m, T, Iraw);

   // get master/slave orientation and DOFs ordering
   int ori_m = 0, ori_s = 0;

   if (dim == 2)
   {
      // In 2D, DOF ordering follows orientation of the edges, which is not
      // accounted for in the point matrix or face info.
      Array<int> edges_m, oris_m;

      // get master edge/face orientation
      mesh->GetFaceEdges(slave.master, edges_m, oris_m);
      ori_m = oris_m[0] > 0 ? 0 : 1;

      // get slave edge/face orientation
      if (slave.index < num_faces)
      {
         // regular slave
         Array<int> edges_s, oris_s;
         mesh->GetFaceEdges(slave.index, edges_s, oris_s);
         ori_s = oris_s[0] > 0 ? 0 : 1;
      }
      else
      {
         // ghost slave
         int verts[4], edges[4], oris[4];
         mesh->ncmesh->GetFaceVerticesEdges(slave, verts, edges, oris);
         ori_s = oris[0] > 0 ? 0 : 1;

         // check for inverted orientation
         int sinf1, sinf2;
         mesh->GetFaceInfos(slave.index, &sinf1, &sinf2);
         if (Mesh::DecodeFaceInfoOrientation(sinf2)) { ori_s ^= 1; }
      }
   }
   else if (dim == 3)
   {
      // In 3D, DOF ordering is simply given by the face info.
      int minf1, minf2;
      mesh->GetFaceInfos(slave.master, &minf1, &minf2);
      ori_m = Mesh::DecodeFaceInfoOrientation(minf1);

      // get slave face orientation
      int sinf1, sinf2;
      mesh->GetFaceInfos(slave.index, &sinf1, &sinf2);
      ori_s = Mesh::DecodeFaceInfoOrientation(sinf1);

      if (slave.index >= num_faces)
      {
         // check for inverted orientation
         if (Mesh::DecodeFaceInfoOrientation(sinf2)) { ori_s ^= 1; }
      }
   }

   if (ori_m || ori_s)
   {
      // reorder the transfer matrix
      I.SetSize(Iraw.Height(), Iraw.Width());

      Array<int> dofs_m, dofs_s;
      c_fec->SubDofOrder(geom_m, Geometry::Dimension[geom_m], ori_m, dofs_m);
      c_fec->SubDofOrder(geom_s, Geometry::Dimension[geom_s], ori_s, dofs_s);

      for (int j = 0; j < Iraw.Width(); j++)
         for (int i = 0; i < Iraw.Height(); i++)
         {
            const int io_i = UnsignIndex(dofs_s[i]);
            const int io_j = UnsignIndex(dofs_m[j]);
            bool sign = false;
            if (dofs_s[i] < 0) { sign = !sign; }
            if (dofs_m[j] < 0) { sign = !sign; }
            I(io_i, io_j) = (sign)?(-Iraw(i,j)):(+Iraw(i,j));
         }
   }
   else
   {
      I = Iraw;
   }
   return true;
}

/** @brief Whether this mesh carries a nonconforming MASTER face.

    The gate for every route that assembles a face term into the face's own
    trace dofs: a master's term does not live there. O(number of masters),
    and a conforming mesh answers without touching the NCList. */
/** @brief Boundary attributes whose trace row is a boundary condition.

    Stored as the marker rather than expanded per face: see the member. The
    face-to-boundary-element map is forced here rather than left to Finalize(),
    because a caller may read the flag before then and an empty @a f_2_b would
    answer "no" for every face. */
void MixedSystemHybridization::SetTraceBCAttributes(const Array<int>
                                                    &bdr_attr_marker)
{
   bdr_attr_marker.Copy(bc_trace_marker);
   // NPCTraversalMap carries a per-face copy of this marker.
   npc_map.reset();
   if (bc_trace_marker.Size() > 0 && f_2_b.Size() == 0)
   {
      f_2_b = fes.GetMesh()->GetFaceToBdrElMap();
   }
}

bool MixedSystemHybridization::TraceRowIsBC(int face) const
{
   if (bc_trace_marker.Size() == 0) { return false; }
   MFEM_ASSERT(f_2_b.Size() > 0, "the face-to-boundary map is not built");
   const int be = f_2_b[face];
   if (be < 0) { return false; }   // interior, or a nonconforming master
   const int attr = fes.GetMesh()->GetBdrAttribute(be);
   MFEM_ASSERT(attr >= 1 && attr <= bc_trace_marker.Size(),
               "boundary attribute " << attr << " is outside the trace-BC "
               "marker, which is " << bc_trace_marker.Size() << " long");
   return bc_trace_marker[attr-1] != 0;
}

bool MixedSystemHybridization::HasNCMasterFaces() const
{
   const Mesh *mesh = fes.GetMesh();
   if (!mesh->Nonconforming()) { return false; }

   const int dim = mesh->Dimension();
   const int num_faces = mesh->GetNumFaces();
   auto &nclist = mesh->ncmesh->GetNCList(dim-1);
   for (const NCMesh::Master &m : nclist.masters)
   {
      if (m.index < num_faces) { return true; }
   }
   return false;
}

/** @brief The slave sub-faces a nonconforming MASTER face is tiled by.

    A master face is the coarse side of a hanging node: Mesh::GenerateNCFaceInfo()
    leaves it `Elem2No == -1` and `Elem2Inf == -1` with an `NCFace` record, so
    it looks like a boundary face to anything that tests only for a second
    element and like an interior face to anything that tests only `NCFace`.
    Neither is true, and the face term it carries belongs on the slaves.

    @return false, with @a slaves emptied, for every other kind of face -- and
            for a master whose slaves are all ghosts, which is a parallel
            configuration this route does not serve. */
bool MixedSystemHybridization::GetNCMasterSlaves(int face,
                                                 Array<int> &slaves) const
{
   slaves.SetSize(0);

   const Mesh *mesh = fes.GetMesh();
   if (!mesh->Nonconforming()) { return false; }

   int el1, el2, inf1, inf2, nc;
   mesh->GetFaceElements(face, &el1, &el2);
   mesh->GetFaceInfos(face, &inf1, &inf2, &nc);
   // The three tests together are what identifies a master and nothing else:
   // a slave has el2 >= 0, a conforming face has nc < 0, and a ghost slave --
   // whose master is on another rank -- has inf2 >= 0.
   if (el2 >= 0 || nc < 0 || inf2 >= 0) { return false; }

   const int dim = mesh->Dimension();
   const int num_faces = mesh->GetNumFaces();
   auto &nclist = mesh->ncmesh->GetNCList(dim-1);

   auto find = nclist.GetMeshIdAndType(face);
   if (find.type != NCMesh::NCList::MeshIdType::MASTER) { return false; }
   const NCMesh::Master &master = static_cast<const NCMesh::Master&>(*find.id);

   for (int i = master.slaves_begin; i < master.slaves_end; i++)
   {
      const int s = nclist.slaves[i].index;
      // A degenerate slave (< 0) has no face, and a ghost one (>= num_faces)
      // has no local element -- GenerateNCFaceInfo() skips both, so neither
      // has the face info an integrator would need.
      if (s < 0 || s >= num_faces) { continue; }
      slaves.Append(s);
   }
   return slaves.Size() > 0;
}

/** @brief One slave sub-face of a master face, set up for an element-major
    nonlinear face integrator.

    Everything the integrator needs that differs from the master: the slave's
    own two-sided transformation, and the master trace restricted to it. The
    trace element is the slave's and the caller takes that from
    `c_fes.GetFaceElement(slave)`.

    **@a x_s is computed as `I lambda_m` and not read out of the prolonged
    trace vector at the slave's dofs**, though on a conforming trace vector
    the two are the same number. The point is that the operator is then a
    function of the master block it was handed, which is what makes the
    transferred gradient its exact derivative and what lets GradMult apply
    the assembled blocks to the same input. */
FaceElementTransformations *MixedSystemHybridization::SetupNCSlaveFace(
   int slave, const Vector &x_m, DenseMatrix &I, Vector &x_s,
   FaceElementTransformations &FTr, IsoparametricTransformation &T1,
   IsoparametricTransformation &T2) const
{
   int master_unused;
   const bool ok = GetNCSlaveTransfer(slave, I, master_unused);
   MFEM_ASSERT(ok, "not a slave face with a local master");
   MFEM_CONTRACT_VAR(ok);
   MFEM_ASSERT(I.Width() == x_m.Size(), "the master trace block is "
               << x_m.Size() << " long and the transfer expects "
               << I.Width());

   x_s.SetSize(I.Height());
   I.Mult(x_m, x_s);

   fes.GetMesh()->GetFaceElementTransformations(slave, FTr, T1, T2);
   MFEM_ASSERT(FTr.Elem2No >= 0, "a slave sub-face has two elements");
   return &FTr;
}

void MixedSystemHybridization::AssembleNCSlaveFaceMatrix(int f,
                                                         face_getter fx_Ct, const DenseMatrix *Ct_,
                                                         face_getter fx_C, const DenseMatrix *C_,
                                                         face_getter fx_H, const DenseMatrix *H_)
{
   const Mesh *mesh = fes.GetMesh();
#ifdef MFEM_DEBUG
   int el1, el2, inf1, inf2, nc;
   mesh->GetFaceElements(f, &el1, &el2);
   mesh->GetFaceInfos(f, &inf1, &inf2, &nc);
   MFEM_ASSERT(nc >= 0 && (el2 >= 0 || inf2 >= 0), "Not a slave face");
#endif

   const int dim = mesh->Dimension();
   const int num_faces = mesh->GetNumFaces();
   auto &nclist = mesh->ncmesh->GetNCList(dim-1);
   const FiniteElementCollection *c_fec = c_fes.FEColl();

   auto find = nclist.GetMeshIdAndType(f);
   MFEM_ASSERT(find.type == NCMesh::NCList::MeshIdType::SLAVE, "Not a slave face");
   const NCMesh::Slave &slave = static_cast<const NCMesh::Slave&>(*find.id);

   if (slave.master >= num_faces) { return; }

#ifdef MFEM_DEBUG
   mesh->GetFaceElements(slave.master, &el1, &el2);
   mesh->GetFaceInfos(slave.master, &inf1, &inf2, &nc);
   MFEM_ASSERT(nc >= 0 && el2 < 0, "Not a master face");
#endif
   DenseMatrix Ct_m, C_m, H_m, Io;

   // compound the master matrix from the slave ones
   if (fx_Ct)
   {
      fx_Ct(slave.master, Ct_m);
   }
   if (fx_C)
   {
      fx_C(slave.master, C_m);
   }
   if (fx_H)
   {
      fx_H(slave.master, H_m);
   }

   {
      int master_unused;
      const bool ok = GetNCSlaveTransfer(f, Io, master_unused);
      MFEM_ASSERT(ok, "not a slave face with a local master");
      MFEM_CONTRACT_VAR(ok);
   }

   if (c_fes.GetVDim() > 0)
   {
      const int vdim = c_fes.GetVDim();
      const int dofs_in =  Io.Height();
      const int dofs_out = Io.Width();
      if (fx_Ct)
      {
         const int dofs_el = Ct_->Height();
         DenseMatrix Ct_d(dofs_el, dofs_in);
         DenseMatrix Ct_md(dofs_el, dofs_out);
         for (int d = 0; d < vdim; d++)
         {
            Ct_d.CopyMN(*Ct_, dofs_el, dofs_in, 0, d*dofs_in);
            mfem::Mult(Ct_d, Io, Ct_md);
            Ct_m.AddMatrix(Ct_md, 0, d*dofs_out);
         }
      }
      if (fx_C)
      {
         const int dofs_el = C_->Width();
         DenseMatrix C_d(dofs_in, dofs_el);
         DenseMatrix C_md(dofs_out, dofs_el);
         for (int d = 0; d < vdim; d++)
         {
            C_d.CopyMN(*C_, dofs_in, dofs_el, d*dofs_in, 0);
            mfem::MultAtB(Io, C_d, C_md);
            C_m.AddMatrix(C_md, d*dofs_out, 0);
         }
      }
      if (fx_H)
      {
         DenseMatrix H_d(dofs_in);
         DenseMatrix H_md(dofs_out);
         for (int di = 0; di < vdim; di++)
            for (int dj = 0; dj < vdim; dj++)
            {
               H_d.CopyMN(*H_, dofs_in, dofs_in, di*dofs_in, dj*dofs_in);
               RAP(H_d, Io, H_md);
               H_m.AddMatrix(H_md, di*dofs_out, dj*dofs_out);
            }
      }
   }
   else
   {
      if (fx_Ct)
      {
         mfem::AddMult(*Ct_, Io, Ct_m);
      }
      if (fx_C)
      {
         mfem::AddMultAtB(Io, *C_, C_m);
      }
      if (fx_H)
      {
         DenseMatrix H_ma(H_m.Height(), H_m.Width());
         RAP(*H_, Io, H_ma);
         H_m += H_ma;
      }
   }
}

void MixedSystemHybridization::AssembleNCSlaveCtFaceMatrix(int face,
                                                           const DenseMatrix &Ct_)
{
   AssembleNCSlaveFaceMatrix(face,
   [this](int f, DenseMatrix &m) { GetCtFaceMatrix(f, 0, m); }, &Ct_);
}

void MixedSystemHybridization::AssembleNCSlaveEGFaceMatrix(int face,
                                                           const DenseMatrix &E, const DenseMatrix &G)
{
   AssembleNCSlaveFaceMatrix(face,
   [this](int f, DenseMatrix &m) { GetEFaceMatrix(f, 0, m); }, &E,
   [this](int f, DenseMatrix &m) { GetGFaceMatrix(f, 0, m); }, &G);
}

void MixedSystemHybridization::AssembleNCSlaveHFaceMatrix(int face,
                                                          const DenseMatrix &H)
{
   AssembleNCSlaveFaceMatrix(face,
                             face_getter(), NULL,
                             face_getter(), NULL,
   [this](int f, DenseMatrix &m) { GetHFaceMatrix(f, m); }, &H);
}

/** @brief The flux-constraint element matrix has to have the shape
    ConstructC() sized for, and until this existed nothing checked it.

    AssembleCtSubMatrix() reads `elmat(i + ioff, j)` with @a ioff the FIRST
    element's hat size, so an element matrix laid out at a larger stride --
    which is what the stock NormalTraceJumpIntegrator produces for a flux
    space of `vdim < dim`, it indexing its rows by the mesh dimension -- puts
    element 2's block on top of element 1's second component. Measured: the
    answer comes back finite, unflagged and 100% wrong. Once per face at
    assembly.

    The expected height is `(nd1 + nd2) * fes.GetVDim()` and that spelling is
    right for both range types: a scalar-range space of vdim m owns
    `GetDof() * m` per element, and an H(div) element owns `GetDof()` against
    a vdim of 1. */
static void CheckConstraintBlockShape(const DenseMatrix &elmat,
                                      const FiniteElement &fe1,
                                      const FiniteElement &fe2,
                                      const FaceElementTransformations &FTr,
                                      int flux_vdim, int c_size, int face)
{
   const int nd1 = fe1.GetDof();
   const int nd2 = (FTr.Elem2No >= 0) ? fe2.GetDof() : 0;
   const int expect = (nd1 + nd2) * flux_vdim;
   MFEM_VERIFY(elmat.Height() == expect && elmat.Width() == c_size,
               "the flux constraint element matrix on face " << face << " is "
               << elmat.Height() << " x " << elmat.Width() << " where the flux "
               "and trace spaces own " << expect << " x " << c_size << ". A "
               "flux space carrying fewer components than the mesh has "
               "dimensions needs RestrictedNormalTraceJumpIntegrator, the "
               "stock NormalTraceJumpIntegrator indexing its rows by the mesh "
               "dimension.");
}

void HDGCompactConstraintSides(int NF, int ns, int NR, int TRD, real_t mtol,
                               const Vector &blocks, const Array<int> &fo,
                               const Array<int> &h1, const Array<int> &h2,
                               const Array<int> &fs1, const Array<int> &row,
                               Vector &Ct_data);

void MixedSystemHybridization::ConstructC()
{
   Mesh *mesh = fes.GetMesh();
   int num_faces = mesh->GetNumFaces();

#if defined(MFEM_USE_DOUBLE)
   constexpr real_t mtol = 1e-12;
#elif defined(MFEM_USE_SINGLE)
   constexpr real_t mtol = 4e-6;
#else
#error "Only single and double precision are supported!"
   constexpr real_t mtol = 1.;
#endif

   // Define Ct_offsets and allocate Ct_data
   Ct_offsets.SetSize(num_faces+1);
   Ct_offsets[0] = 0;
   for (int f = 0; f < num_faces; f++)
   {
      int el1, el2, inf1, inf2, nc = -1;
      mesh->GetFaceElements(f, &el1, &el2);
      if (mesh->Nonconforming())
      {
         mesh->GetFaceInfos(f, &inf1, &inf2, &nc);
      }

      int f_size = Af_f_offsets[el1+1] - Af_f_offsets[el1];
      if (el2 >= 0 && nc < 0)
      {
         f_size += Af_f_offsets[el2+1] - Af_f_offsets[el2];
      }
      const int c_size = c_fes.GetFaceElement(f)->GetDof() * c_fes.GetVDim();
      Ct_offsets[f+1] = Ct_offsets[f] + c_size * f_size;
   }

   Ct_data.SetSize(Ct_offsets[num_faces]);
   const bool batched = compensated_assembly || CanBatchConstraintAssembly();
   if (batched)
   {
      // Zeroed where the kernel will write, so that the faces it does not
      // visit -- the boundary ones -- read zero without an upload of zeros.
      Ct_data.UseDevice(true);
      Ct_data = 0.;
   }
   else { HDGZeroBlocks(Ct_data, false, ThreadHostLoops()); }

   // Assemble the constraint element matrices
   if (c_bfi && compensated_assembly)
   {
      // SetCompensatedAssembly(): every face from the exact kernel.
      ConstructCCompensated(mtol);
   }
   else if (c_bfi)
   {
      DenseMatrix elmat;

      // The interior faces in one kernel where the integrator and the spaces
      // allow it; see CanBatchConstraintAssembly(). Everything below this --
      // the shared faces and the boundary constraint integrators -- writes
      // through raw host pointers, so the host takes the array back first
      // when any of it will run, and only reads it back otherwise: every
      // later reader of Ct indexes it raw on the host, and
      // SyncLocalBlocksToHost() would read it back anyway.
      const bool interior_done = batched && ConstructCInteriorBatched(mtol);

      // The boundary faces as one kernel per boundary integrator, beside the
      // interior ones, when each passes HDGNormalTraceJumpCanBatch() and no
      // boundary face carries two of them: AssembleCtSubMatrix() writes only
      // the NONZERO entries, so two integrators on one face overlay, where
      // the compaction writes the whole block. The thresholding and the
      // compaction are the interior kernel's at one side
      // (HDGCompactConstraintSides()), as ConstructCCompensated() does. The
      // hat dofs' -1 mark AssembleCtSubMatrix() leaves on a nonzero row is
      // not set here; nothing distinguishes -1 from 0 (every reader asks
      // == 1). Device-route audit, 2026-11-20: this was a host pass over
      // every boundary element building a transformation each.
      bool bdr_done = boundary_constraint_integs.empty();
      if (interior_done && !bdr_done)
      {
         bdr_done = true;
         for (size_t k = 0; k < boundary_constraint_integs.size() && bdr_done;
              k++)
         {
            bdr_done = HDGNormalTraceJumpCanBatch(c_fes, fes,
                                                  boundary_constraint_integs[k]);
         }
         std::vector<Array<int>> klist(boundary_constraint_integs.size());
         for (int be = 0; be < mesh->GetNBE() && bdr_done; be++)
         {
            const int f = mesh->GetBdrElementFaceIndex(be);
            int e1, e2;
            mesh->GetFaceElements(f, &e1, &e2);
            // GetBdrFaceTransformations() returns null on such a face (a
            // periodic mesh's leftover boundary element), and the host pass
            // skips it.
            if (e2 >= 0) { continue; }
            const int attr = mesh->GetBdrAttribute(be);
            int n_on = 0;
            for (size_t k = 0; k < boundary_constraint_integs.size(); k++)
            {
               const Array<int> *mk = boundary_constraint_integs_marker[k];
               if (mk && (*mk)[attr-1] == 0) { continue; }
               klist[k].Append(f);
               n_on++;
            }
            if (n_on > 1) { bdr_done = false; }
         }
         if (bdr_done)
         {
            const int NE = mesh->GetNE();
            const int NR = fes.GetFE(0)->GetDof() * fes.GetVDim();
            Array<int> row(hat_offsets[NE]);
            for (int el = 0; el < NE; el++)
            {
               int r = 0;
               for (int i = hat_offsets[el]; i < hat_offsets[el+1]; i++)
               {
                  row[i] = (hat_dofs_marker[i] == 1) ? -1 : r++;
               }
            }
            for (size_t k = 0; k < klist.size(); k++)
            {
               const Array<int> &flist = klist[k];
               const int NB = flist.Size();
               if (NB == 0) { continue; }
               const int TRD = c_fes.GetFaceElement(flist[0])->GetDof()
                               * c_fes.GetVDim();
               Array<int> sides(NB), fo(2 * NB), h1(NB), h2(NB), fs1(NB);
               sides = 0;
               h2 = 0;
               for (int fi = 0; fi < NB; fi++)
               {
                  int el1, el2;
                  mesh->GetFaceElements(flist[fi], &el1, &el2);
                  MFEM_ASSERT(hat_offsets[el1+1] - hat_offsets[el1] == NR,
                              "an element's hat dofs are not its constraint rows");
                  fo[fi] = Ct_offsets[flist[fi]];
                  fo[fi + NB] = Ct_offsets[flist[fi] + 1];
                  h1[fi] = hat_offsets[el1];
                  fs1[fi] = Af_f_offsets[el1+1] - Af_f_offsets[el1];
               }
               Vector blocks;
               HDGNormalTraceJumpBatched(c_fes, fes, *boundary_constraint_integs[k],
                                         flist, sides, blocks);
               HDGCompactConstraintSides(NB, 1, NR, TRD, mtol, blocks, fo, h1,
                                         h2, fs1, row, Ct_data);
            }
         }
      }

      if (interior_done)
      {
         bool host_writes = !bdr_done;
#ifdef MFEM_USE_MPI
         if (c_pfes && c_pfes->GetParMesh()->GetNSharedFaces() > 0)
         {
            host_writes = true;
         }
#endif
         if (host_writes) { Ct_data.HostReadWrite(); }
         else { Ct_data.HostRead(); }
      }

      // THE INTERIOR FACES ON THE HOST, threaded when the hybridization's
      // assembly mode threads host loops (ThreadHostLoops(): OpenMP and
      // MFEM_THREAD_SAFE built in, Threaded or Batched AT INIT() -- in
      // practice SetDefaultAssemblyMode() -- and no Device).
      //
      // meq measured this loop as the whole of EnableHybridization() on one
      // core: 0.07 s at 1.00 busy cores of an eight-thread run, 10,638
      // triangles at k = 2, and a flat profile of the same call here puts
      // ~95% of it in this loop (the integrator, the triangle's CalcShape()
      // LU solves, the compaction); Init()'s sizing and zero-fills are ~2%.
      //
      // **The same bits at any thread count, by construction.** Each face
      // writes only its own Ct_offsets block, so there is no scatter to put
      // in order; each thread builds its own transformations and scratch.
      // The one cross-face write is AssembleCtSubMatrix()'s -1 mark on an
      // element's hat dofs, the same value from each of the element's faces,
      // and it is atomic there. Three conditions keep it to what that
      // argument covers:
      // - a CONFORMING mesh: a slave face writes its MASTER's block through
      //   AssembleNCSlaveCtFaceMatrix(), so two slaves of one master would
      //   race;
      // - the constraint integrator is exactly NormalTraceJumpIntegrator,
      //   whose scratch is local under MFEM_THREAD_SAFE. Any other is the
      //   caller's, and the caller's promise (SetIntegratorsThreadSafe())
      //   cannot be made yet: this hybridization is created by the same
      //   EnableHybridization() call that runs Init();
      // - the shared faces and the boundary constraint integrators keep their
      //   serial loops below.
      {
#if defined(MFEM_USE_OPENMP) && defined(MFEM_THREAD_SAFE)
         const bool threaded = !interior_done && ThreadHostLoops() &&
                               !mesh->Nonconforming() &&
                               typeid(*c_bfi) == typeid(NormalTraceJumpIntegrator);
#else
         const bool threaded = false;
#endif
         // Made readable once, outside the region, so that no thread moves
         // them; a transformation gathers them per element.
         if (threaded && mesh->GetNodes()) { mesh->GetNodes()->HostRead(); }
         ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
         #pragma omp parallel if (threaded)
#endif
         {
            // Per thread, in place of the mesh's own FaceElemTr, which
            // GetInteriorFaceTransformations(int) fills for every caller.
            DenseMatrix face_mat;
            FaceElementTransformations ftr;
            IsoparametricTransformation tr1, tr2;
#ifdef MFEM_USE_OPENMP
            #pragma omp for schedule(static)
#endif
            for (int f = 0; f < (interior_done ? 0 : num_faces); f++)
            {
               if (trap.Raised()) { continue; }
               try
               {
                  mesh->GetInteriorFaceTransformations(f, ftr, tr1, tr2);
                  if (ftr.GetGeometryType() == Geometry::INVALID) { continue; }

                  const FiniteElement *fe1 = fes.GetFE(ftr.Elem1No);
                  const FiniteElement *fe2 = fes.GetFE(ftr.Elem2No);

                  c_bfi->AssembleFaceMatrix(*c_fes.GetFaceElement(f),
                                            *fe1, *fe2, ftr, face_mat);
                  CheckConstraintBlockShape(face_mat, *fe1, *fe2, ftr,
                                            fes.GetVDim(),
                                            c_fes.GetFaceElement(f)->GetDof()
                                            * c_fes.GetVDim(), f);
                  // zero-out small elements in face_mat
                  face_mat.Threshold(mtol * face_mat.MaxMaxNorm());

                  // assemble the matrix
                  AssembleCtFaceMatrix(f, face_mat);
               }
               catch (...) { trap.Capture(); }
            }
         }
         trap.Rethrow();
      }

#ifdef MFEM_USE_MPI
      if (ParallelU()) { pfes->ExchangeFaceNbrData(); }
      ParMesh *pmesh = NULL;
      if (pfes) { pmesh = pfes->GetParMesh(); }
      else if (c_pfes) { pmesh = c_pfes->GetParMesh(); }
      const int NE = mesh->GetNE();

      if (pmesh)
      {
         const int num_shared_faces = pmesh->GetNSharedFaces();
         for (int sf = 0; sf < num_shared_faces; sf++)
         {
            const int f = pmesh->GetSharedFace(sf);
            FaceElementTransformations *FTr = pmesh->GetSharedFaceTransformations(sf);

            const FiniteElement *fe1 = fes.GetFE(FTr->Elem1No);
            const FiniteElement *fe2 =
               (pfes)?(pfes->GetFaceNbrFE(FTr->Elem2No - NE)):(fe1);

            c_bfi->AssembleFaceMatrix(*c_fes.GetFaceElement(f),
                                      *fe1, *fe2, *FTr, elmat);
            CheckConstraintBlockShape(elmat, *fe1, *fe2, *FTr, fes.GetVDim(),
                                      c_fes.GetFaceElement(f)->GetDof()
                                      * c_fes.GetVDim(), f);
            // zero-out small elements in elmat
            elmat.Threshold(mtol * elmat.MaxMaxNorm());

            // assemble the matrix
            AssembleCtFaceMatrix(f, elmat);
         }
      }
#endif

      if (boundary_constraint_integs.size() && !(interior_done && bdr_done))
      {
         const FiniteElement *fe1, *fe2;
         const FiniteElement *face_el;

         // Which boundary attributes need to be processed?
         Array<int> bdr_attr_marker(mesh->bdr_attributes.Size() ?
                                    mesh->bdr_attributes.Max() : 0);
         bdr_attr_marker = 0;
         for (size_t k = 0; k < boundary_constraint_integs.size(); k++)
         {
            if (boundary_constraint_integs_marker[k] == NULL)
            {
               bdr_attr_marker = 1;
               break;
            }
            Array<int> &bdr_marker = *boundary_constraint_integs_marker[k];
            MFEM_ASSERT(bdr_marker.Size() == bdr_attr_marker.Size(),
                        "invalid boundary marker for boundary face integrator #"
                        << k << ", counting from zero");
            for (int i = 0; i < bdr_attr_marker.Size(); i++)
            {
               bdr_attr_marker[i] |= bdr_marker[i];
            }
         }

         for (int i = 0; i < fes.GetNBE(); i++)
         {
            const int bdr_attr = mesh->GetBdrAttribute(i);
            if (bdr_attr_marker[bdr_attr-1] == 0) { continue; }

            FaceElementTransformations *FTr = mesh->GetBdrFaceTransformations(i);
            if (!FTr) { continue; }

            int iface = mesh->GetBdrElementFaceIndex(i);
            face_el = c_fes.GetFaceElement(iface);
            fe1 = fes.GetFE (FTr -> Elem1No);
            // The fe2 object is really a dummy and not used on the boundaries,
            // but we can't dereference a NULL pointer, and we don't want to
            // actually make a fake element.
            fe2 = fe1;
            for (size_t k = 0; k < boundary_constraint_integs.size(); k++)
            {
               if (boundary_constraint_integs_marker[k] &&
                   (*boundary_constraint_integs_marker[k])[bdr_attr-1] == 0) { continue; }

               boundary_constraint_integs[k]->AssembleFaceMatrix(*face_el, *fe1, *fe2, *FTr,
                                                                 elmat);
               CheckConstraintBlockShape(elmat, *fe1, *fe2, *FTr, fes.GetVDim(),
                                         face_el->GetDof() * c_fes.GetVDim(),
                                         iface);
               // zero-out small elements in elmat
               elmat.Threshold(mtol * elmat.MaxMaxNorm());

               // assemble the matrix
               AssembleCtFaceMatrix(iface, elmat);
            }
         }
      }
   }
   else
   {
      // Check if c_fes is really needed here.
      MFEM_ABORT("TODO: algebraic definition of C");
   }
}

/** @brief ConstructCInteriorBatched()'s threshold and compaction: each face's
    two stacked side blocks thresholded at @a mtol of their largest entry and
    stored into its compacted rows of @a Ct, as AssembleCtFaceMatrix() does.

    A free function and not a member, for the nvcc reason on
    TransposeBlocksScaled(): the caller is private. */
void HDGCompactConstraint(int NF, int NR, int TRD, real_t mtol,
                          const Vector &blocks, const Array<int> &fo,
                          const Array<int> &h1, const Array<int> &h2,
                          const Array<int> &fs1, const Array<int> &fs2,
                          const Array<int> &row, Vector &Ct_data)
{
   const real_t *d_B = blocks.Read();
   const int *d_fo = fo.Read(), *d_h1 = h1.Read(), *d_h2 = h2.Read();
   const int *d_fs1 = fs1.Read(), *d_fs2 = fs2.Read(), *d_row = row.Read();
   real_t *d_C = Ct_data.ReadWrite();
   const int nr = NR, trd = TRD;
   const real_t tol_rel = mtol;

   mfem::forall(NF, [=] MFEM_HOST_DEVICE (int fi)
   {
      const real_t *B1 = d_B + 2 * nr * trd * fi;
      const real_t *B2 = B1 + nr * trd;
      // elmat.Threshold(mtol * elmat.MaxMaxNorm()) over BOTH sides, the
      // essential rows included, which is the matrix the per-face loop
      // thresholds.
      real_t m = 0.0;
      for (int i = 0; i < 2 * nr * trd; i++)
      {
         const real_t a = fabs(B1[i]);
         if (m < a) { m = a; }
      }
      const real_t tol = tol_rel * m;

      for (int side = 0; side < 2; side++)
      {
         const real_t *B = side ? B2 : B1;
         const int h = side ? d_h2[fi] : d_h1[fi];
         const int fs = side ? d_fs2[fi] : d_fs1[fi];
         real_t *C = d_C + d_fo[fi] + (side ? d_fs1[fi] * trd : 0);
         for (int i = 0; i < nr; i++)
         {
            const int r = d_row[h + i];
            if (r < 0) { continue; }
            for (int j = 0; j < trd; j++)
            {
               const real_t v = B[i + nr * j];
               C[r + fs * j] = (fabs(v) <= tol) ? 0.0 : v;
            }
         }
      }
   });
}

bool MixedSystemHybridization::CanBatchConstraintAssembly() const
{
   if (asm_mode != AssemblyMode::Batched) { return false; }
   return HDGNormalTraceJumpCanBatch(c_fes, fes, c_bfi.get());
}

bool MixedSystemHybridization::ConstructCInteriorBatched(real_t mtol)
{
   if (!CanBatchConstraintAssembly()) { return false; }

   Array<int> flist;
   InteriorFaceList(flist);
   const int NF = flist.Size();
   if (NF == 0) { return true; }

   // Both sides of every interior face, side 1 then side 2, which stacked
   // are the integrator's own element matrix.
   Array<int> faces(2 * NF), sides(2 * NF);
   for (int fi = 0; fi < NF; fi++)
   {
      faces[2 * fi] = faces[2 * fi + 1] = flist[fi];
      sides[2 * fi] = 0;
      sides[2 * fi + 1] = 1;
   }
   Vector blocks;
   HDGNormalTraceJumpBatched(c_fes, fes, *c_bfi, faces, sides, blocks);

   const Mesh *mesh = fes.GetMesh();
   const int NE = mesh->GetNE();
   const int NR = fes.GetFE(0)->GetDof() * fes.GetVDim();
   const int TRD = c_fes.GetFaceElement(flist[0])->GetDof() * c_fes.GetVDim();

   // Per face: where its Ct block starts, and each side's first hat dof and
   // compacted height -- what AssembleCtFaceMatrix() looks up per call.
   Array<int> fo(NF), h1(NF), h2(NF), fs1(NF), fs2(NF);
   for (int fi = 0; fi < NF; fi++)
   {
      int el1, el2;
      mesh->GetFaceElements(flist[fi], &el1, &el2);
      MFEM_ASSERT(hat_offsets[el1+1] - hat_offsets[el1] == NR
                  && hat_offsets[el2+1] - hat_offsets[el2] == NR,
                  "an element's hat dofs are not its constraint rows");
      fo[fi] = Ct_offsets[flist[fi]];
      h1[fi] = hat_offsets[el1];
      h2[fi] = hat_offsets[el2];
      fs1[fi] = Af_f_offsets[el1+1] - Af_f_offsets[el1];
      fs2[fi] = Af_f_offsets[el2+1] - Af_f_offsets[el2];
   }
   // Each hat dof's row in its element's compacted block, or -1 where it is
   // essential -- AssembleCtSubMatrix()'s `row`, taken once. That routine
   // also marks a hat dof -1 when its row comes out nonzero; nothing reads
   // that mark (every reader tests `== 1`), so it is not reproduced.
   Array<int> row(hat_offsets[NE]);
   for (int el = 0; el < NE; el++)
   {
      int r = 0;
      for (int i = hat_offsets[el]; i < hat_offsets[el+1]; i++)
      {
         row[i] = (hat_dofs_marker[i] == 1) ? -1 : r++;
      }
   }

   HDGCompactConstraint(NF, NR, TRD, mtol, blocks, fo, h1, h2, fs1, fs2, row,
                        Ct_data);
   return true;
}

/** @brief HDGCompactConstraint() for items of @a ns sides (1: a boundary
    face's side 1; 2: an interior face, side 1 then side 2): each item's
    stacked blocks thresholded at @a mtol of their largest entry, stored into
    its compacted rows. A free function for the nvcc reason. */
void HDGCompactConstraintSides(int NF, int ns, int NR, int TRD, real_t mtol,
                               const Vector &blocks, const Array<int> &fo,
                               const Array<int> &h1, const Array<int> &h2,
                               const Array<int> &fs1, const Array<int> &row,
                               Vector &Ct_data)
{
   const real_t *d_B = blocks.Read();
   const int *d_fo = fo.Read(), *d_h1 = h1.Read(), *d_h2 = h2.Read();
   const int *d_fs1 = fs1.Read(), *d_row = row.Read();
   real_t *d_C = Ct_data.ReadWrite();
   const int nr = NR, trd = TRD, nsd = ns;
   const real_t tol_rel = mtol;
   mfem::forall(NF, [=] MFEM_HOST_DEVICE (int fi)
   {
      const real_t *B0 = d_B + nsd * nr * trd * fi;
      real_t m = 0.0;
      for (int i = 0; i < nsd * nr * trd; i++)
      {
         const real_t a = fabs(B0[i]);
         if (m < a) { m = a; }
      }
      const real_t tol = tol_rel * m;
      for (int side = 0; side < nsd; side++)
      {
         const real_t *B = B0 + side * nr * trd;
         const int h = side ? d_h2[fi] : d_h1[fi];
         const int fs = side ? (d_fo[fi + NF] - d_fo[fi]) / trd - d_fs1[fi]
                        : d_fs1[fi];
         real_t *C = d_C + d_fo[fi] + (side ? d_fs1[fi] * trd : 0);
         for (int i = 0; i < nr; i++)
         {
            const int r = d_row[h + i];
            if (r < 0) { continue; }
            for (int j = 0; j < trd; j++)
            {
               const real_t v = B[i + nr * j];
               C[r + fs * j] = (fabs(v) <= tol) ? 0.0 : v;
            }
         }
      }
   });
}

bool MixedSystemHybridization::CanCompensateAssembly(std::string *why) const
{
   auto no = [&](const char *w) { if (why) { *why = w; } return false; };
   if (ParallelC()) { return no("the constraint space is parallel"); }
   if (c_nlfi || !boundary_constraint_nonlin_integs.empty())
   { return no("a nonlinear flux constraint"); }
   if (!c_bfi || typeid(*c_bfi) != typeid(NormalTraceJumpIntegrator))
   { return no("the flux constraint is not a NormalTraceJumpIntegrator"); }
   const real_t sign =
      static_cast<const NormalTraceJumpIntegrator&>(*c_bfi).GetSign();
   for (BilinearFormIntegrator *b : boundary_constraint_integs)
   {
      if (!b || typeid(*b) != typeid(NormalTraceJumpIntegrator)
          || static_cast<const NormalTraceJumpIntegrator*>(b)->GetSign() != sign)
      {
         return no("a boundary constraint integrator other than the flux "
                   "constraint's NormalTraceJumpIntegrator");
      }
   }
   return HDGCompensatedAssemblyCanBatch(fes, fes_p, c_fes, why);
}

void MixedSystemHybridization::SetCompensatedAssembly(bool on)
{
   if (on == compensated_assembly) { return; }
   MFEM_VERIFY(!div_assembled, "SetCompensatedAssembly() after B was "
               "assembled; call it between EnableHybridization() and "
               "Assemble().");
   if (on)
   {
      std::string why;
      const bool ok = CanCompensateAssembly(&why);
      MFEM_VERIFY(ok, "SetCompensatedAssembly() cannot take this "
                  "configuration: " << why);
   }
   compensated_assembly = on;
   // Init() built C inside MixedSystemForm::EnableHybridization(); build it again
   // the way the switch now says.
   if (Ct_offsets.Size() > 0) { ConstructC(); }
}

void MixedSystemHybridization::ConstructCCompensated(real_t mtol)
{
   std::string why;
   const bool ok = CanCompensateAssembly(&why);
   MFEM_VERIFY(ok, "SetCompensatedAssembly() is on, but " << why);

   const Mesh *mesh = fes.GetMesh();
   const int NE = mesh->GetNE();
   const int NR = fes.GetFE(0)->GetDof() * fes.GetVDim();
   const real_t sign =
      static_cast<const NormalTraceJumpIntegrator&>(*c_bfi).GetSign();

   // Each hat dof's row in its element's compacted block, or -1 where it is
   // essential; see ConstructCInteriorBatched().
   Array<int> row(hat_offsets[NE]);
   for (int el = 0; el < NE; el++)
   {
      int r = 0;
      for (int i = hat_offsets[el]; i < hat_offsets[el+1]; i++)
      {
         row[i] = (hat_dofs_marker[i] == 1) ? -1 : r++;
      }
   }

   for (int pass = 0; pass < 2; pass++)
   {
      // pass 0: interior faces, both sides; pass 1: the boundary faces any
      // boundary constraint integrator marks, side 1 (one block per face:
      // every such integrator is the same NormalTraceJumpIntegrator, and
      // AssembleCtFaceMatrix() overwrites).
      Array<int> flist;
      if (pass == 0) { InteriorFaceList(flist); }
      else if (!boundary_constraint_integs.empty())
      {
         Array<int> mark(mesh->bdr_attributes.Size()
                         ? mesh->bdr_attributes.Max() : 0);
         mark = 0;
         for (size_t k = 0; k < boundary_constraint_integs.size(); k++)
         {
            if (!boundary_constraint_integs_marker[k]) { mark = 1; break; }
            const Array<int> &bm = *boundary_constraint_integs_marker[k];
            for (int i = 0; i < mark.Size(); i++) { mark[i] |= bm[i]; }
         }
         for (int be = 0; be < mesh->GetNBE(); be++)
         {
            if (mark[mesh->GetBdrAttribute(be) - 1] == 0) { continue; }
            const int f = mesh->GetBdrElementFaceIndex(be);
            int e1, e2;
            mesh->GetFaceElements(f, &e1, &e2);
            // A periodic mesh's leftover boundary element on an interior
            // face: GetBdrFaceTransformations() is null there, and the loop
            // this replaces skips it.
            if (e2 >= 0) { continue; }
            flist.Append(f);
         }
      }
      const int NF = flist.Size();
      if (NF == 0) { continue; }
      const int ns = pass == 0 ? 2 : 1;
      const int TRD = c_fes.GetFaceElement(flist[0])->GetDof() * c_fes.GetVDim();
      Array<int> faces(ns * NF), sides(ns * NF);
      for (int fi = 0; fi < NF; fi++)
      {
         for (int sd = 0; sd < ns; sd++)
         {
            faces[ns * fi + sd] = flist[fi];
            sides[ns * fi + sd] = sd;
         }
      }
      Vector blocks;
      HDGCompensatedTraceJumpBatched(c_fes, fes, fes_p, sign, faces, sides,
                                     blocks);
      // fo carries NF + 1 extra entries: fo[fi + NF] is face fi's block end,
      // so the kernel has side 2's compacted height without another array.
      Array<int> fo(2 * NF), h1(NF), h2(NF), fs1(NF);
      for (int fi = 0; fi < NF; fi++)
      {
         int el1, el2;
         mesh->GetFaceElements(flist[fi], &el1, &el2);
         MFEM_ASSERT(hat_offsets[el1+1] - hat_offsets[el1] == NR,
                     "an element's hat dofs are not its constraint rows");
         fo[fi] = Ct_offsets[flist[fi]];
         fo[fi + NF] = Ct_offsets[flist[fi] + 1];
         h1[fi] = hat_offsets[el1];
         h2[fi] = (el2 >= 0) ? hat_offsets[el2] : 0;
         fs1[fi] = Af_f_offsets[el1+1] - Af_f_offsets[el1];
      }
      HDGCompactConstraintSides(NF, ns, NR, TRD, mtol, blocks, fo, h1, h2,
                                fs1, row, Ct_data);
   }
   // Every later reader of Ct indexes it raw on the host; see ConstructC().
   Ct_data.HostRead();
}

void MixedSystemHybridization::AllocD(bool on_dev) const
{
   Df_data.SetSize(Df_offsets.Last());
   HDGZeroBlocks(Df_data, on_dev, ThreadHostLoops());
   Df_ipiv.SetSize(Df_f_offsets.Last());
}

void MixedSystemHybridization::AllocEG(bool on_dev) const
{
   Mesh *mesh = fes.GetMesh();
   const int num_faces = mesh->GetNumFaces();

   // Define E_offsets and allocate E_data and G_data
   E_offsets.SetSize(num_faces+1);
   E_offsets[0] = 0;
   for (int f = 0; f < num_faces; f++)
   {
      int el1, el2, inf1, inf2, nc = -1;
      mesh->GetFaceElements(f, &el1, &el2);
      if (mesh->Nonconforming())
      {
         mesh->GetFaceInfos(f, &inf1, &inf2, &nc);
      }

      int d_size = Df_f_offsets[el1+1] - Df_f_offsets[el1];
      if (el2 >= 0 && nc < 0)
      {
         d_size += Df_f_offsets[el2+1] - Df_f_offsets[el2];
      }
      const int c_size = c_fes.GetFaceElement(f)->GetDof() * c_fes.GetVDim();
      E_offsets[f+1] = E_offsets[f] + c_size * d_size;
   }

   E_data.SetSize(E_offsets.Last());
   HDGZeroBlocks(E_data, on_dev, ThreadHostLoops());
   G_data.SetSize(G_offsets.Last());
   HDGZeroBlocks(G_data, on_dev, ThreadHostLoops());
}

void MixedSystemHybridization::AllocH(bool on_dev) const
{
   Mesh *mesh = fes.GetMesh();
   int num_faces = mesh->GetNumFaces();

   // Define E_offsets and allocate E_data and G_data
   H_offsets.SetSize(num_faces+1);
   H_offsets[0] = 0;
   for (int f = 0; f < num_faces; f++)
   {
      const int c_size = c_fes.GetFaceElement(f)->GetDof() * c_fes.GetVDim();
      H_offsets[f+1] = H_offsets[f] + c_size * c_size;
   }

   H_data.SetSize(H_offsets[num_faces]);
   HDGZeroBlocks(H_data, on_dev, ThreadHostLoops());
}

int MixedSystemHybridization::UniformBlockSize(const Array<int> &f_offsets,
                                               int NE)
{
   if (NE <= 0) { return -1; }

   const int n = f_offsets[1] - f_offsets[0];
   for (int el = 1; el < NE; el++)
   {
      if (f_offsets[el+1] - f_offsets[el] != n) { return -1; }
   }
   return n;
}

bool MixedSystemHybridization::CanBatchLocalFactor() const
{
   const int NE = fes.GetNE();

   // A zero common size is uniform and vacuous -- an absent D block, say --
   // so it is the -1 of "not all equal" that disqualifies, not a size of 0.
   return UniformBlockSize(Af_f_offsets, NE) >= 0 &&
          UniformBlockSize(Df_f_offsets, NE) >= 0;
}

void MixedSystemHybridization::SetLocalFactorMode(LocalFactorMode mode)
{
   lfac_mode = mode;
}

void MixedSystemHybridization::InvertA()
{
   const int NE = fes.GetNE();

   const int n = (lfac_mode == LocalFactorMode::Batched)
                 ? UniformBlockSize(Af_f_offsets, NE) : -1;
   if (n > 0)
   {
      // Af_data already has the memory order DenseTensor wants -- NE
      // contiguous n*n blocks, Af_offsets[el] == el*n*n -- and the tensor is
      // a non-owning view of it, so this factors the same array in place.
      // Af_ipiv is likewise el*n, which is the (n, NE) shape LUFactor writes.
      //
      // NewMemoryAndSize AND NOT THE RAW-POINTER CONSTRUCTOR, which is what
      // decides whether this can run on a device at all. DenseTensor(real_t*,
      // ...) goes through Memory::Wrap() and sets VALID_HOST with no device
      // type, so the batched backend -- which is an mfem::forall over
      // ReadWrite() -- would be pinned to the host however the Device is
      // configured. Passing the Memory carries its device state instead, and
      // own_mem is false because Af_data owns it.
      DenseTensor A;
      A.NewMemoryAndSize(Af_data.GetMemory(), n, n, NE, false);
      BatchedLinAlg::LUFactor(A, Af_ipiv);
      // The factors are Af_data's own memory, so whichever side the backend
      // left valid is the side Af_data now reports; the host readers below
      // and in MultInv() go through Array::operator[], which does not sync.
      //
      // Af_ipiv is the sharper half of that and is worth stating: it is
      // written through Array::Write(), whose default is on_dev = true, so on
      // a device it comes back device-valid, and LUFactors uses its entries
      // as ARRAY INDICES (ipiv[i] - 1). A host reader would index on
      // uninitialised memory, which a synthetic probe duly segfaults on.
      //
      // **THAT USED TO SAY NOTHING REACHES IT, AND THAT IS WITHDRAWN.** The
      // argument was: InvertA() runs only for LocalOpType::PotNL and FluxNL,
      // whose local solves are MultInvNL(), and a nonlinear local solve does
      // not run with a device configured at all -- it aborts in LBFGSSolver
      // on a NaN. Both halves are true and the conclusion does not follow,
      // because NPC has no local nonlinear solve: it reaches the host
      // MultInv() directly, on a PotNL problem, and indexes these pivots
      // there. Measured -- the NPC case in
      // tests/unit/miniapps/test_debug_device.cpp faults on exactly this
      // page under Device("debug"), and HostIsValid() reports 1 while it
      // does.
      //
      // SyncLocalBlocksToHost() is what closes it, called from MultNL() and
      // ComputeH(). The shape of the mistake is the one this branch keeps
      // finding: "X is unguarded" and "something reaches the gap" are two
      // claims, and the second was argued from one caller instead of
      // enumerated.
      Af_data.GetMemory().Sync(A.GetMemory());
      return;
   }

   // The host factorisation writes A and its pivots in place through raw
   // pointers, and the assembly may have left A valid on the device: its end
   // syncs only make the blocks readable. So it takes them first, as every
   // raw writer does; see SyncLocalBlocksToHost().
   Af_data.HostReadWrite();
   Af_ipiv.HostReadWrite();
   for (int el = 0; el < NE; el++)
   {
      int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];

      // Decompose A

      LUFactors LU_A(&Af_data[Af_offsets[el]], &Af_ipiv[Af_f_offsets[el]]);

      LU_A.Factor(a_dofs_size);
   }
}

void MixedSystemHybridization::InvertD()
{
   const int NE = fes.GetNE();

#ifdef MFEM_DEBUG
   // Checked for every element whichever way the factorisation is done, so
   // that the two modes fail on the same inputs as well as agreeing on the
   // rest. A read: the assembly may have left D valid on the device only.
   Df_data.HostRead();
   for (int el = 0; el < NE; el++)
   {
      const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];
      DenseMatrix D(&Df_data[Df_offsets[el]], d_dofs_size, d_dofs_size);
      const real_t norm = D.MaxMaxNorm();
      if (norm == 0.)
      {
         MFEM_ABORT("Inverting an empty matrix!");
      }
      if (D.Rank(norm * 1e-12) < d_dofs_size)
      {
         MFEM_ABORT("Inverting a singular matrix!");
      }
   }
#endif

   const int n = (lfac_mode == LocalFactorMode::Batched)
                 ? UniformBlockSize(Df_f_offsets, NE) : -1;
   if (n > 0)
   {
      // Carrying the Memory rather than a raw pointer, for the reason on
      // InvertA(): the raw-pointer constructor pins the batched backend to
      // the host whatever the Device is configured as.
      DenseTensor D;
      D.NewMemoryAndSize(Df_data.GetMemory(), n, n, NE, false);
      BatchedLinAlg::LUFactor(D, Df_ipiv);
      Df_data.GetMemory().Sync(D.GetMemory());
      return;
   }

   // Taken first, as in InvertA().
   Df_data.HostReadWrite();
   Df_ipiv.HostReadWrite();
   for (int el = 0; el < NE; el++)
   {
      int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];

      // Decompose D

      LUFactors LU_D(&Df_data[Df_offsets[el]], &Df_ipiv[Df_f_offsets[el]]);

      LU_D.Factor(d_dofs_size);
   }
}

void MixedSystemHybridization::GetElementFaces(int el, Array<int> &faces) const
{
   const Mesh *mesh = fes.GetMesh();
   const int dim = mesh->Dimension();

#ifdef MFEM_THREAD_SAFE
   Array<int> oris;
#else
   static Array<int> oris;
#endif

   switch (dim)
   {
      case 1:
         mesh->GetElementVertices(el, faces);
         break;
      case 2:
         mesh->GetElementEdges(el, faces, oris);
         break;
      case 3:
         mesh->GetElementFaces(el, faces, oris);
         break;
   }
}

bool MixedSystemHybridization::GetBnlMatrix(int el, DenseMatrix &Bnl) const
{
   if (Bnl_empty || Bnl_data.Size() != Bf_offsets.Last()) { return false; }

   const int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];
   Bnl.UseExternalData(const_cast<real_t*>(&Bnl_data[Bf_offsets[el]]),
                       a_dofs_size, d_dofs_size);
   return true;
}

int MixedSystemHybridization::GetElementTraceSize(const Array<int> &faces) const
{
   int size = 0;
   for (int f = 0; f < faces.Size(); f++)
   {
      size += c_fes.GetFaceElement(faces[f])->GetDof() * c_fes.GetVDim();
   }
   return size;
}

int MixedSystemHybridization::AssemblyChunkSize(int NE) const
{
   // The chunk bounds the block buffer, so it must not grow with the mesh:
   // an order-2 hex has 54 trace dofs and therefore a 23 kB block, which at
   // one buffer for the whole mesh would be gigabytes on a mesh worth
   // threading. It must still be long enough that the serial scatter between
   // chunks is not the synchronisation point.
   int chunk = 256;
#ifdef MFEM_USE_OPENMP
   if (ThreadHostLoops())
   {
      chunk = std::max(chunk, 8 * omp_get_max_threads());
   }
#endif
   return std::min(chunk, std::max(NE, 1));
}

/** @brief @a Bt <- @a sgn times the transpose of each of @a NE blocks of @a B,
    which are (@a nd, @a na) column-major and become (@a na, @a nd).

    A free function and not a member, and nvcc is why: an extended
    __host__ __device__ lambda may not be defined inside a member function with
    private or protected access, which FactorElementsBatched() has. The other
    batched kernels in fem/mixed_system are namespace-scope functions for the same
    reason; see bilininteg_hdg.cpp. */
void TransposeBlocksScaled(const Vector &B, int na, int nd, int NE,
                           real_t sgn, Vector &Bt)
{
   const int nb = na*nd;
   const auto d_B = B.Read();
   auto d_Bt = Bt.Write();
   // One thread per ELEMENT and the block transposed by inner loops. A thread
   // per entry needs three integer divisions to recover (i, j, el) and that
   // was measurable -- see HDGGatherFaceCols(), where the same shape of
   // kernel cost 0.19 s of a 0.95 s loop before it was written this way.
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int el)
   {
      const real_t *b = d_B + el*nb;
      real_t *bt = d_Bt + el*nb;
      // B's block is (nd, na) column-major, so B(j, i) sits at i*nd + j.
      for (int j = 0; j < nd; j++)
      {
         for (int i = 0; i < na; i++) { bt[j*na + i] = sgn * b[i*nd + j]; }
      }
   });
}

/** @brief Gather one (@a m, @a nc) column-major block per (element, local
    face) into the element-blocked (@a m, @a nf*nc, @a nel) tensor @a dst.

    @a map carries three offsets per (element, local face) -- into Ct_data,
    into E_data/G_data, and into H_data -- and @a comp picks which. It is
    built once for the whole mesh, so element @a e of the chunk is element
    @a el_0 + e of that map; that is what keeps it one array rather than one
    per chunk.

    A free function and not a member, for the nvcc reason spelled out on
    TransposeBlocksScaled(). */
void HDGGatherFaceCols(const Vector &src, const Array<int> &map, int comp,
                       int m, int nc, int nf, int el_0, int nel, Vector &dst)
{
   const int T = nf*nc;
   const auto d_src = src.Read();
   const auto d_map = map.Read();
   auto d_dst = dst.Write();
   // One thread per (element, face) and the block copied by inner loops, NOT
   // one thread per entry. The flat form needs four integer divisions per
   // output entry to recover (i, j, lf, e), and integer division is not a
   // cheap instruction: measured, that alone was 0.19 s of a 0.95 s face-pair
   // loop at n=128, for a copy that moves 28 MB. This leaves two divisions
   // per BLOCK and the copy contiguous on both sides.
   mfem::forall(nf*nel, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int lf = idx % nf;
      const int e  = idx / nf;
      const real_t *src = d_src + d_map[3*((el_0 + e)*nf + lf) + comp];
      real_t *dst = d_dst + e*m*T + lf*nc*m;
      for (int j = 0; j < nc; j++)
      {
         for (int i = 0; i < m; i++) { dst[j*m + i] = src[j*m + i]; }
      }
   });
}

/** @brief The same gather for a block stacked by ROWS: one (@a nc, @a n)
    block per (element, local face) into an (@a nf*nc, @a n, @a nel) tensor.

    G is the one stored that way -- (trace dofs, potential dofs) rather than
    the (potential dofs, trace dofs) of E -- so its element block is a column
    of face blocks where E's is a row of them. */
void HDGGatherFaceRows(const Vector &src, const Array<int> &map, int comp,
                       int nc, int n, int nf, int el_0, int nel, Vector &dst)
{
   const int T = nf*nc;
   const auto d_src = src.Read();
   const auto d_map = map.Read();
   auto d_dst = dst.Write();
   mfem::forall(nf*nel, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int lf = idx % nf;
      const int e  = idx / nf;
      const real_t *src = d_src + d_map[3*((el_0 + e)*nf + lf) + comp];
      real_t *dst = d_dst + e*T*n + lf*nc;
      for (int j = 0; j < n; j++)
      {
         for (int i = 0; i < nc; i++) { dst[j*T + i] = src[j*nc + i]; }
      }
   });
}

/** @brief Add each face's own (@a nc, @a nc) block to the matching DIAGONAL
    block of the element's (T, T) matrix, T = @a nf*nc.

    An offset of -1 says this element is not the face's first, which is how
    the element loop states "integrate the face contribution only on one
    side". */
void HDGAddFaceDiagBlocks(const Vector &src, const Array<int> &map, int comp,
                          int nc, int nf, int el_0, int nel, Vector &dst)
{
   const int T = nf*nc;
   const auto d_src = src.Read();
   const auto d_map = map.Read();
   auto d_dst = dst.ReadWrite();
   mfem::forall(nf*nel, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int lf = idx % nf;
      const int e  = idx / nf;
      const int o  = d_map[3*((el_0 + e)*nf + lf) + comp];
      if (o < 0) { return; }
      const real_t *src = d_src + o;
      real_t *dst = d_dst + e*T*T + lf*nc*T + lf*nc;
      for (int j = 0; j < nc; j++)
      {
         for (int i = 0; i < nc; i++) { dst[j*T + i] += src[j*nc + i]; }
      }
   });
}

/** @brief Repack the element's (T, T) matrix into the (f2, f1) BLOCK layout
    ComputeElementH() leaves behind and ScatterElementH() replays: f1 outer,
    f2 inner, each block contiguous and column-major.

    The two layouts differ -- the matrix runs whole columns of length T where
    the buffer runs one face block at a time -- so this is a real permutation
    and not a reinterpretation. Written as a kernel over the BUFFER, whose
    linear index decomposes into (i2, j1, f2, f1, e) with exactly the strides
    the buffer has; only the read is scattered. */
void HDGPackElementH(const Vector &Hfull, int nc, int nf, int nel,
                     Vector &Hel)
{
   const int T = nf*nc;
   const auto d_H = Hfull.Read();
   auto d_buf = Hel.Write();
   mfem::forall(nf*nf*nel, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int f2 = idx % nf;
      const int f1 = (idx / nf) % nf;
      const int e  = idx / (nf*nf);
      const real_t *src = d_H + e*T*T + f1*nc*T + f2*nc;
      real_t *dst = d_buf + e*T*T + (f1*nf + f2)*nc*nc;
      for (int j1 = 0; j1 < nc; j1++)
      {
         for (int i2 = 0; i2 < nc; i2++)
         { dst[j1*nc + i2] = src[j1*T + i2]; }
      }
   });
}

bool MixedSystemHybridization::BatchedLocalFactorStorage(int &na, int &nd) const
{
   na = nd = 0;
   if (lfac_mode != LocalFactorMode::Batched) { return false; }

   const int NE = fes.GetNE();
   na = UniformBlockSize(Af_f_offsets, NE);
   nd = UniformBlockSize(Df_f_offsets, NE);
   // The same STORAGE conditions CanBatchLocalSolve() asks for, and for the
   // same reason: what the DenseTensor views need is one block size and the
   // el*n*n layout, not a particular local operator. A zero size is uniform
   // and degenerate -- there is no Schur complement to form without a D.
   if (na <= 0 || nd <= 0) { return false; }
   if (Af_data.Size() != Af_offsets.Last() ||
       Df_data.Size() != Df_offsets.Last() ||
       Bf_data.Size() != Bf_offsets.Last()) { return false; }

   return true;
}

/** @brief The blocks of ComputeElementH() that do not move across a Newton
    loop; see the declaration for which they are and why.

    Laid out per element with a base offset and a running pointer, rather than
    one offset array per face, because the fill and the read walk the faces in
    the same order and a running pointer is then exact whatever the widths.
    That matters: a per-face trace width is not constant under p-adaptivity. */
struct MixedSystemHybridization::CondensationCache
{
   Array<int> aict_el;   ///< element -> base offset into AiCt_all
   Array<int> bc_el;     ///< element -> base offset into BAiCt_all / CAiBt_all
   Array<int> pair_el;   ///< element -> base offset into CAiCt_all
   Vector AiBt_all;      ///< A^-1 (-/+B^T), na*nd per element
   Vector AiCt_all;      ///< A^-1 C^T, na*nc per element face
   Vector BAiCt_all;     ///< B A^-1 C^T - E, nd*nc per element face
   Vector CAiBt_all;     ///< C A^-1 B^T + G, nc*nd per element face
   Vector CAiCt_all;     ///< C A^-1 C^T, nc*nc per element face PAIR
   Array<char> filled;   ///< per element; the loop fills its own slice
   /** @brief Whether @a AiBt_all is filled, which is a SEPARATE question from
       @a filled and needs its own flag.

       @a filled is per element and is about the face half, written at the end
       of ComputeElementH(). FactorElementsBatched() fills AiBt for the whole
       mesh in one call and never reaches that loop, so one flag cannot serve
       both: a batched factorisation would otherwise have to claim the face
       products it has not computed. */
   bool aibt_filled = false;

   /** @brief The face-pair half again, in the BATCHED route's layout.

       Separate buffers rather than shared ones, and the reason is layout and
       not caution. The serial route stores a face's block at
       `cofs[f]*<rows>` -- a concatenation of nf blocks -- while the kernel
       wants one (rows, T, nel) tensor per chunk, whose column j spans every
       face. For BAiCt the two coincide; for C A^-1 B^T + G and for the pair
       block they do not, and converting between them every gradient would
       cost more than the solve being saved. Only one of the two routes ever
       runs for a given mesh, so only one set is ever filled.

       What is kept is what does NOT move across a Newton loop: the bracket
       (B A^-1 C^T - E) before S^-1 is applied to it, (C A^-1 B^T + G), and
       -C A^-1 C^T before the state-dependent product is added on top. The
       Schur solve and that product are all a replayed gradient does. */
   Vector bt_bracket;    ///< (nd, T) per element
   Vector bt_CAiBt;      ///< (T, nd) per element
   Vector bt_Hconst;     ///< (T, T) per element, -C A^-1 C^T only
   Array<char> bt_filled;///< per element; a chunk fills its own slice

   /** @brief ComputeH()'s batched face map, BuildElementHFaceMap() with H.

       Kept because nothing it is built from moves between gradients: na, nd
       and the Ct, E and H offsets are fixed until Reset(), which drops this
       cache. It is built on the host and read by kernels, so building it per
       gradient was an upload per gradient as well (meq: 174,528 B a gradient
       at 4848 triangles, k = 2). @a fm_na is 0 until it has been built. */
   Array<int> face_map;
   int fm_na = 0, fm_nd = 0, fm_nf = 0, fm_nc = 0;

   /// Size the batched slices for this mesh, once; @a T is nf*nc.
   void SizeBatched(int NE, int nd, int T)
   {
      if (bt_filled.Size() == NE &&
          bt_bracket.Size() == NE*nd*T &&
          bt_CAiBt.Size() == NE*T*nd &&
          bt_Hconst.Size() == NE*T*T) { return; }
      /* **The MemoryType is named, and UseDevice() is not enough to get it.**
         Vector::SetSize(int) PRESERVES the memory type it already has --
         MemoryType::HOST on a fresh Vector -- and UseDevice() sets a flag
         without changing it, so the buffer comes out an unregistered host
         block. An alias Memory into an unregistered base is unregistered too,
         and Memory::CopyFrom() then takes its `neither is Registered` branch,
         which is a straight memcpy between two host pointers. Under
         Device("debug") one of those pages is protected and it segfaults.

         Measured rather than reasoned, and it took a backtrace: with
         UseDevice() alone this faults on the REPLAY at
         `Hfull = Hconst_c`, and at order 0 it silently returns a trace
         operator of 24 nonzeros where the first gradient gave 132. With no
         Device configured GetDeviceMemoryType() is HOST, so a host build
         allocates exactly as it did before. */
      const MemoryType dmt = Device::GetDeviceMemoryType();
      bt_bracket.UseDevice(true);
      bt_CAiBt.UseDevice(true);
      bt_Hconst.UseDevice(true);
      bt_bracket.SetSize(NE*nd*T, dmt);
      bt_CAiBt.SetSize(NE*T*nd, dmt);
      bt_Hconst.SetSize(NE*T*T, dmt);
      bt_filled.SetSize(NE);
      bt_filled = 0;
   }
};

// Defined here rather than beside SerialHWorkspace because
// FactorElementsBatched() below reads it: the batched factorisation
// fills the cache's AiBt now instead of a local of ComputeH().
namespace
{
/** @brief How many times FactorElementsBatched() has actually SOLVED for
    A^-1(-/+B^T), as against replaying it from the condensation cache.

    File static rather than a member, for the reason GetComputeHTime()'s
    accumulator gives: a data member here is a class-layout change that every
    translation unit including mfem.hpp sees. It exists because a cache cannot
    be told from a recomputation by its answer -- that is what a cache IS --
    so the only way to know the replay fires is to count. */
long &BatchedAiBtSolves() { static long n = 0; return n; }
/// The same, for the batched face-pair route's constant products.
long &BatchedFaceFills() { static long n = 0; return n; }
}

long MixedSystemHybridization::GetBatchedAiBtSolves()
{
   return BatchedAiBtSolves();
}

long MixedSystemHybridization::GetBatchedFaceFills()
{
   return BatchedFaceFills();
}

void MixedSystemHybridization::ResetBatchedCacheCounts()
{
   BatchedAiBtSolves() = 0;
   BatchedFaceFills() = 0;
}

bool MixedSystemHybridization::FactorElementsBatched(ComputeHMode mode,
                                                     Vector &AiBt_all,
                                                     CondensationCache *cc) const
{
   int na, nd;
   if (!BatchedLocalFactorStorage(na, nd)) { return false; }

   const int NE = fes.GetNE();
   const bool gradient = (mode != ComputeHMode::Linear);
   // Where the Schur complement goes -- the question ComputeElementH() asks,
   // and for the reason written there: in FluxNL, Df_data holds the factored
   // LINEAR potential mass that the local solve needs, so the complement goes
   // to Sf_data instead.
   const bool to_S = (gradient && lop_type == LocalOpType::FluxNL);
   if (to_S && (Sf_data.Size() != Df_data.Size() ||
                Df_lin_data.Size() != Df_data.Size())) { return false; }

   // Decompose A. NewMemoryAndSize and not the raw-pointer constructor, for
   // the reason spelled out in InvertA().
   DenseTensor A;
   A.NewMemoryAndSize(Af_data.GetMemory(), na, na, NE, false);

   // SetLocalRefinement()'s copies, taken before the factorisation and the
   // Schur update below overwrite A and D in place, on whichever side the
   // blocks are. The views are copies of the Memory objects, so their reads
   // are carried back to the owners' flags.
   if (!gradient && local_refinement)
   {
      Vector A_v, D_v;
      A_v.NewMemoryAndSize(Af_data.GetMemory(), Af_data.Size(), false);
      D_v.NewMemoryAndSize(Df_data.GetMemory(), Df_data.Size(), false);
      A_v.UseDevice(true);
      D_v.UseDevice(true);
      Af_unf_data.UseDevice(true);
      Df_unf_data.UseDevice(true);
      Af_unf_data = A_v;
      Df_unf_data = D_v;
      Af_data.GetMemory().Sync(A_v.GetMemory());
      Df_data.GetMemory().Sync(D_v.GetMemory());
   }

   if (!gradient || lop_type != LocalOpType::PotNL)
   {
      BatchedLinAlg::LUFactor(A, Af_ipiv);
      Af_data.GetMemory().Sync(A.GetMemory());
   }

   // AiBt = A^-1 times the negated (0,1) block, one element's (na, nd) block
   // at Bf_offsets[el] -- the same slot B fills transposed, and the shape Bnl
   // is already stored in.
   //
   // **And it does not move across a Newton loop when @a cc says so**, which
   // is the whole of the cache's overlap with this routine: A is constant
   // under PotNL (nothing above refactors it) and B is the linear divergence
   // block, so this product is state-independent and the caller has handed us
   // its own storage to leave it in. CanCacheCondensation() requires
   // Bnl_empty, so the subtraction below cannot be live when @a cc is.
   if (!cc || !cc->aibt_filled)
   {
      MFEM_ASSERT(!cc || Bnl_empty,
                  "a cached AiBt cannot carry a state-dependent (0,1) block");
      AiBt_all.SetSize(na*nd*NE);
      AiBt_all.UseDevice(true);
      TransposeBlocksScaled(Bf_data, na, nd, NE, (bsym)?(1.):(-1.), AiBt_all);
      if (gradient && !Bnl_empty && Bnl_data.Size() == Bf_offsets.Last())
      {
         // The guard GetBnlMatrix() applies per element, applied once --
         // neither half of it depends on the element.
         Vector Bnl_v;
         Bnl_v.NewMemoryAndSize(Bnl_data.GetMemory(), Bnl_data.Size(), false);
         Bnl_v.UseDevice(true);
         AiBt_all -= Bnl_v;
      }
      BatchedLinAlg::LUSolve(A, Af_ipiv, AiBt_all);
      BatchedAiBtSolves()++;
      if (cc) { cc->aibt_filled = true; }
   }
   MFEM_ASSERT(AiBt_all.Size() == na*nd*NE, "the replayed AiBt is the wrong size");

   // Construct and decompose the Schur complement
   // The (1,0) role. This B multiplies A^-1 B^T from the LEFT, so on a
   // gradient pass it is the JACOBIAN's (1,0) block and takes Bg_data;
   // AiBt_all above was built from the (0,1) role, which stays linear and
   // carries its own addend in Bnl_data. The dense ComputeElementH() holds
   // two views for the same reason.
   DenseTensor B;
   B.NewMemoryAndSize(GradBStore(gradient, Bg_empty, Bg_data, Bf_data)
                      .GetMemory(), nd, na, NE, false);
   Vector &S_store = (to_S)?(Sf_data):(Df_data);
   Array<int> &S_ipiv = (to_S)?(Sf_ipiv):(Df_ipiv);
   if (to_S)
   {
      Vector D_lin;
      D_lin.NewMemoryAndSize(Df_lin_data.GetMemory(), Df_lin_data.Size(),
                             false);
      D_lin.UseDevice(true);
      Sf_data.UseDevice(true);
      Sf_data = D_lin;
   }
   Vector S_v;
   S_v.NewMemoryAndSize(S_store.GetMemory(), S_store.Size(), false);
   S_v.UseDevice(true);
   // beta = 1, which is y + A x and not a fused subtraction; see
   // MultInvBatched() for why that distinction is worth stating.
   BatchedLinAlg::AddMult(B, AiBt_all, S_v, 1.0, 1.0);
   S_store.GetMemory().Sync(S_v.GetMemory());

   DenseTensor S;
   S.NewMemoryAndSize(S_store.GetMemory(), nd, nd, NE, false);
   BatchedLinAlg::LUFactor(S, S_ipiv);
   S_store.GetMemory().Sync(S.GetMemory());

   return true;
}

bool MixedSystemHybridization::BuildElementHFaceMap(int na, int nd, bool with_h,
                                                    int &nf, int &nc,
                                                    Array<int> &face_map) const
{
   const Mesh *mesh = fes.GetMesh();
   const int NE = mesh->GetNE();
   if (NE <= 0) { return false; }

   const int vdim = c_fes.GetVDim();

   Array<int> faces;
   GetElementFaces(0, faces);
   nf = faces.Size();
   if (nf <= 0) { return false; }
   nc = c_fes.GetFaceElement(faces[0])->GetDof() * vdim;
   if (nc <= 0) { return false; }

   face_map.SetSize(3*NE*nf);
   for (int el = 0; el < NE; el++)
   {
      GetElementFaces(el, faces);
      if (faces.Size() != nf) { return false; }
      for (int lf = 0; lf < nf; lf++)
      {
         const int f = faces[lf];
         if (c_fes.GetFaceElement(f)->GetDof() * vdim != nc) { return false; }

         int el1, el2;
         mesh->GetFaceElements(f, &el1, &el2);
         // The element loop's own test, and it is a test on the FACE rather
         // than on the element: side 0 is the face's first element. A shared
         // face of a ParMesh has el2 < 0 and its local element is always the
         // first, so nothing here is serial-only.
         const int side = (el1 != el) ? 1 : 0;

         const int k = 3*(el*nf + lf);
         face_map[k    ] = Ct_offsets[f] + side*na*nc;
         // E and G share E_offsets, and with one block size their second
         // side sits the same distance in: E is (nd, nc) and G is (nc, nd).
         face_map[k + 1] = E_offsets[f] + side*nd*nc;
         face_map[k + 2] = (with_h && side == 0) ? H_offsets[f] : -1;
      }
   }

   face_map.UseDevice(true);
   return true;
}

void MixedSystemHybridization::ComputeElementsHBatched(
   ComputeHMode mode, int el_0, int nel, int na, int nd, int nf, int nc,
   const Vector &AiBt_all, const Array<int> &face_map,
   ElementHWorkspace &ws, Vector &Hel, CondensationCache *cc) const
{
   const bool gradient = (mode != ComputeHMode::Linear);
   const bool with_eg = (c_bfi_p || mode == ComputeHMode::Gradient);
   // Where the Schur complement was left; the same question, and the same
   // answer, as FactorElementsBatched().
   const bool to_S = (gradient && lop_type == LocalOpType::FluxNL);
   const int T = nf*nc;

   if (nel <= 0 || T <= 0) { return; }

   // Chunk views of the element-blocked stores. An ALIAS Memory and not a raw
   // pointer, for the reason InvertA() gives at length: the raw-pointer
   // DenseTensor constructor goes through Memory::Wrap(), which sets
   // VALID_HOST with no device type, and that pins the batched kernels to the
   // host however the Device is configured.
   Memory<real_t> A_mem(Af_data.GetMemory(), el_0*na*na, nel*na*na);
   DenseTensor A;
   A.NewMemoryAndSize(A_mem, na, na, nel, false);
   Array<int> A_ipiv;
   A_ipiv.MakeRef(Af_ipiv.GetMemory(), el_0*na, nel*na);

   // Non-transposed below, in B A^-1 C^T - E, so this is the (1,0) role and
   // takes the Jacobian's block on a gradient pass. See FactorElementsBatched().
   Memory<real_t> B_mem(GradBStore(gradient, Bg_empty, Bg_data,
                                   Bf_data).GetMemory(),
                        el_0*na*nd, nel*na*nd);
   DenseTensor B;
   B.NewMemoryAndSize(B_mem, nd, na, nel, false);

   Vector &S_store = (to_S) ? (Sf_data) : (Df_data);
   Array<int> &S_store_ipiv = (to_S) ? (Sf_ipiv) : (Df_ipiv);
   Memory<real_t> S_mem(S_store.GetMemory(), el_0*nd*nd, nel*nd*nd);
   DenseTensor S;
   S.NewMemoryAndSize(S_mem, nd, nd, nel, false);
   Array<int> S_ipiv;
   S_ipiv.MakeRef(S_store_ipiv.GetMemory(), el_0*nd, nel*nd);

   Memory<real_t> AiBt_mem(AiBt_all.GetMemory(), el_0*na*nd, nel*na*nd);
   Vector AiBt;
   AiBt.NewMemoryAndSize(AiBt_mem, nel*na*nd, false);
   AiBt.UseDevice(true);

   // The caller's scratch, and SetSize() on a Vector that is already big
   // enough is free; see ElementHWorkspace for what making these locals cost.
   Vector &Ct_el = ws.Ct, &AiCt = ws.AiCt, &BAiCt = ws.BAiCt,
           &CAiBt = ws.CAiBt, &Hfull = ws.Hfull;
   BAiCt.SetSize(nd*T*nel);
   CAiBt.SetSize(T*nd*nel);
   Hfull.SetSize(T*T*nel);

   /** **The chunk's slices of the condensation cache.** Alias Memory views
       and never GetData(): a raw host pointer into a buffer a kernel wrote
       is the defect this file records twice, and every read and write below
       is a whole-Vector assignment, which Vector::operator= performs on
       whichever side the data is valid -- it calls Write() on the destination
       when either side has UseDevice, so a device build copies device to
       device and a host build copies on the host. Neither route ever takes an
       address here. */
   Vector bracket_c, CAiBt_c, Hconst_c;
   bool replay = false;
   if (cc)
   {
      cc->SizeBatched(fes.GetNE(), nd, T);
      Memory<real_t> br_mem(cc->bt_bracket.GetMemory(), el_0*nd*T, nel*nd*T);
      bracket_c.NewMemoryAndSize(br_mem, nel*nd*T, false);
      bracket_c.UseDevice(true);
      Memory<real_t> cb_mem(cc->bt_CAiBt.GetMemory(), el_0*T*nd, nel*T*nd);
      CAiBt_c.NewMemoryAndSize(cb_mem, nel*T*nd, false);
      CAiBt_c.UseDevice(true);
      Memory<real_t> hc_mem(cc->bt_Hconst.GetMemory(), el_0*T*T, nel*T*T);
      Hconst_c.NewMemoryAndSize(hc_mem, nel*T*T, false);
      Hconst_c.UseDevice(true);
      // Keyed on the chunk's first element. Chunk boundaries are a function
      // of the mesh size alone (AssemblyChunkSize), so they are the same on
      // every gradient and a chunk is filled or not as a whole.
      replay = (cc->bt_filled[el_0] != 0);
   }

   if (!replay)
   {
      Ct_el.SetSize(na*T*nel);
      AiCt.SetSize(na*T*nel);

      HDGGatherFaceCols(Ct_data, face_map, 0, na, nc, nf, el_0, nel, Ct_el);

      // A^-1 C^T, for every face of every element of the chunk in one solve.
      AiCt = Ct_el;
      BatchedLinAlg::LUSolve(A, A_ipiv, AiCt);

      // S^-1 (B A^-1 C^T - E). The subtraction is its own pass and is NOT
      // folded into the AddMult's beta: AddMult scales y before accumulating,
      // so a pre-loaded -E would have the product summed on top of it, where
      // the element loop sums the product and then subtracts. See
      // MultInvBatched().
      BatchedLinAlg::AddMult(B, AiCt, BAiCt, 1.0, 0.0);
      if (with_eg)
      {
         Vector &E_el = ws.EG;
         E_el.SetSize(nd*T*nel);
         HDGGatherFaceCols(E_data, face_map, 1, nd, nc, nf, el_0, nel, E_el);
         BAiCt -= E_el;
      }
      // The BRACKET, taken before S^-1 is applied to it: S moves with D and
      // this does not.
      if (cc) { bracket_c = BAiCt; }
   }
   else
   {
      BAiCt = bracket_c;
   }

   BatchedLinAlg::LUSolve(S, S_ipiv, BAiCt);

   if (!replay)
   {
      // The tensor views of the two products come after the writes that fill
      // them, and that is load-bearing on a device: a DenseTensor holds a
      // COPY of the Memory, so it carries the validity flags as they stood
      // when it was made. FactorElementsBatched() states the same thing from
      // the other end, where it has to Sync() back.
      DenseTensor Ct_t;
      Ct_t.NewMemoryAndSize(Ct_el.GetMemory(), na, T, nel, false);

      // -C A^-1 C^T
      BatchedLinAlg::AddMult(Ct_t, AiCt, Hfull, 1.0, 0.0, BatchedLinAlg::Op::T);
      Hfull.Neg();
      // Snapshot HERE and not after the product below, so that a replayed
      // chunk adds the state-dependent term to the same starting value in the
      // same order. Folding the H diagonal in as well would reassociate a
      // three-term sum and cost the bitwise agreement with the element loop
      // that test_mixed_system_batched_factor.cpp asserts.
      if (cc) { Hconst_c = Hfull; }

      // C A^-1 B^T + G
      BatchedLinAlg::AddMult(Ct_t, AiBt, CAiBt, 1.0, 0.0, BatchedLinAlg::Op::T);
      if (with_eg)
      {
         Vector &G_el = ws.EG;
         G_el.SetSize(T*nd*nel);
         HDGGatherFaceRows(G_data, face_map, 1, nc, nd, nf, el_0, nel, G_el);
         CAiBt += G_el;
      }
      if (cc)
      {
         CAiBt_c = CAiBt;
         for (int e = el_0; e < el_0 + nel; e++) { cc->bt_filled[e] = 1; }
         BatchedFaceFills()++;
      }
   }
   else
   {
      Hfull = Hconst_c;
      CAiBt = CAiBt_c;
   }

   DenseTensor CAiBt_t;
   CAiBt_t.NewMemoryAndSize(CAiBt.GetMemory(), T, nd, nel, false);
   BatchedLinAlg::AddMult(CAiBt_t, BAiCt, Hfull, 1.0, 1.0);

   if (mode == ComputeHMode::Gradient)
   {
      HDGAddFaceDiagBlocks(H_data, face_map, 2, nc, nf, el_0, nel, Hfull);
   }

   HDGPackElementH(Hfull, nc, nf, nel, Hel);
}

/** @brief ScatterElementH()'s scratch: this element's face list, its faces'
    trace vdofs gathered once end to end, and two Array views onto them.

    **The face vdofs were being asked for nf*(nf+1) times per element** -- once
    in the f1 loop and once per f2 inside it -- and each ask is two four-byte
    malloc/free pairs, because FiniteElementSpace::GetFaceDofs() declares
    `Array<int> V, E, Eo;` fresh and in 2D Mesh::GetFaceEdges() does
    `edges.SetSize(1)` on them. Measured with DHAT on `convdiff -p 6 -nl -dg
    -hb -npc` at 256 elements: 21,504 blocks of 90,949, the single largest
    allocation site in an HDG solve, at 4 bytes each. Gathered once per
    element it is nf asks instead of nf*(nf+1). */
struct MixedSystemHybridization::SerialHWorkspace
{
   Array<int> faces;    ///< the element's faces
   Array<int> dofs;     ///< every face's trace vdofs, end to end
   Array<int> offs;     ///< where each face's block starts in @a dofs
   Array<int> v1, v2;   ///< views onto @a dofs; see the &rows != &cols note
   Array<int> scratch;  ///< GetFaceVDofs()'s destination during the gather
   /// ComputeElementH()'s dense temporaries, four per element before they
   /// were hoisted; DenseMatrix::SetSize() does not shrink, so they size once.
   DenseMatrix AiBt, AiCt, BAiCt, CAiBt;
   /// The f2-only half of the face-PAIR loop, hoisted; see ComputeElementH().
   Vector CAiBt_all;
   /** @brief The element's faces' A^-1 C^T and S^-1 (B A^-1 C^T - E) end to
       end, so each is one multi-column solve rather than one a face; see
       ComputeElementH(). AiCt_all is used only when the condensation cache is
       not live, which owns that buffer itself; BAiCt_all always is, the S
       solve being in place and the cache's bracket having to survive it. */
   Vector AiCt_all, BAiCt_all;
   Array<int> cofs;     ///< where each face's block starts in @a CAiBt_all
};


bool MixedSystemHybridization::CanCacheCondensation() const
{
   // **PotNL and nothing else.** The whole premise is that A, B and the trace
   // constraint are fixed while D moves, which is what that local operator
   // means: only the potential mass is non-linear. Under FluxNL the flux mass
   // is the moving block and A^-1 is not reusable at all; under FullNL both
   // move. Linear problems never take a second gradient, so there is nothing
   // to amortise.
   if (lop_type != LocalOpType::PotNL) { return false; }

   // A BLOCK non-linear integrator writes the (0,1) gradient through
   // Bnl_data, so AiBt would move with the state; see GetBnlMatrix().
   if (!Bnl_empty) { return false; }
   if (m_nlfi || m_nlfi_u) { return false; }

   // A non-linear face constraint rewrites E, G and H at every gradient, and
   // three of the six cached products are built from them.
   if (c_nlfi_p || c_nlfi) { return false; }
   if (!boundary_constraint_pot_nonlin_integs.empty()) { return false; }
   if (!boundary_constraint_nonlin_integs.empty()) { return false; }

   // **LocalFactorMode::Batched is NOT a refusal, and this is where that
   // changed.** It used to be one, on the grounds that "the batched
   // factorisation owns AiBt and the Schur complement itself and hands them
   // in; caching underneath it would be two owners of one buffer". That was a
   // true description of the STORAGE and never of the arithmetic: under
   // PotNL, A is not refactored on a gradient at all (FactorElementsBatched()
   // has the same guard), the Schur complement genuinely moves with D and is
   // not cacheable in either route, and the one thing that route recomputes
   // needlessly is A^-1(-/+B^T) -- which is exactly what this cache holds.
   //
   // The ownership question is answered by ComputeH() handing that routine
   // the cache's own buffer as its destination, so there is one owner and the
   // second gradient replays instead of solving. The layouts were already the
   // same: both index element el at Bf_offsets[el], and the batched route
   // refuses unless Bf_data.Size() == Bf_offsets.Last().
   //
   // What does NOT compose yet is the face half under the batched face-pair
   // kernel: ComputeElementsHBatched() takes no cache and recomputes A^-1C^T,
   // the bracket and the two products every gradient. A mesh that batches the
   // factorisation but not the face loop -- mixed elements at order 0, where
   // the blocks are uniform but the face COUNTS are not -- gets both halves.

   return fes.GetNE() > 0;
}

MixedSystemHybridization::CondensationCache *
MixedSystemHybridization::EnsureCondensationCache() const
{
   if (cond_cache) { return cond_cache.get(); }
   if (!CanCacheCondensation()) { return NULL; }

   const int NE = fes.GetNE();
   std::unique_ptr<CondensationCache> c(new CondensationCache);
   c->aict_el.SetSize(NE + 1);
   c->bc_el.SetSize(NE + 1);
   c->pair_el.SetSize(NE + 1);
   c->aict_el[0] = c->bc_el[0] = c->pair_el[0] = 0;

   Array<int> faces;
   for (int el = 0; el < NE; el++)
   {
      const int na = Af_f_offsets[el+1] - Af_f_offsets[el];
      const int nd = Df_f_offsets[el+1] - Df_f_offsets[el];
      GetElementFaces(el, faces);

      int cw_sum = 0, pair_sum = 0;
      Array<int> w(faces.Size());
      for (int f = 0; f < faces.Size(); f++)
      {
         w[f] = c_fes.GetFaceElement(faces[f])->GetDof() * c_fes.GetVDim();
         cw_sum += w[f];
      }
      for (int f1 = 0; f1 < faces.Size(); f1++)
         for (int f2 = 0; f2 < faces.Size(); f2++)
         {
            pair_sum += w[f2] * w[f1];
         }

      c->aict_el[el+1] = c->aict_el[el] + na * cw_sum;
      c->bc_el[el+1]   = c->bc_el[el]   + nd * cw_sum;
      c->pair_el[el+1] = c->pair_el[el] + pair_sum;
   }

   // UseDevice first, for the reason SizeBatched() gives at length: the
   // batched factorisation writes this with a kernel and
   // ComputeElementsHBatched() then reads it through an alias Memory, and an
   // alias into an unregistered host block cannot carry device validity.
   c->AiBt_all.UseDevice(true);
   c->AiBt_all.SetSize(Bf_offsets.Last(), Device::GetDeviceMemoryType());
   c->AiCt_all.SetSize(c->aict_el.Last());
   c->BAiCt_all.SetSize(c->bc_el.Last());
   c->CAiBt_all.SetSize(c->bc_el.Last());
   c->CAiCt_all.SetSize(c->pair_el.Last());
   c->filled.SetSize(NE);
   c->filled = 0;

   cond_cache = std::move(c);
   return cond_cache.get();
}

void MixedSystemHybridization::GetGradBMatrix(int el, bool gradient,
                                              DenseMatrix &B) const
{
   const int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];
   const Vector &src = (gradient && !Bg_empty) ? Bg_data : Bf_data;
   B.Reset(const_cast<real_t*>(&src[Bf_offsets[el]]),
           d_dofs_size, a_dofs_size);
}

void MixedSystemHybridization::ComputeElementH(int el, ComputeHMode mode,
                                               real_t *Hel,
                                               SerialHWorkspace &ws,
                                               const Vector *AiBt_all,
                                               CondensationCache *cc) const
{
   const bool assemble = (mode != ComputeHMode::GradientFactorOnly);
   const bool gradient = (mode != ComputeHMode::Linear);

   const int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];

   // FactorElementsBatched() already did everything down to the Schur
   // complement's LU, for every element at once; all that is wanted here is
   // the views onto what it left.
   const bool prefactored = (AiBt_all != NULL);

   // **@a cc is acquired by the CALLER, outside the OpenMP region.** Building
   // it here would have every thread race to construct it on the first
   // gradient, which is the shared-scratch race a lazy initialiser inside a
   // parallel region always is. It cannot fire where MFEM_THREAD_SAFE is off
   // and AssemblyMode::Threaded therefore aborts, and it fires in any build
   // that has both -- which is every build that wants the threaded assembly.
   //
   // Once built, each element writes only its own slice and its own flag
   // byte, which are distinct memory locations, so the FILL is safe threaded.
   const bool cc_read = (cc && cc->filled[el] != 0);

   // SetLocalRefinement()'s copies of the blocks as assembled, before the
   // factorisation and the Schur update below overwrite them. Sized by
   // ComputeH(), above the loop. Each element writes only its own slice.
   if (!prefactored && !gradient && local_refinement)
   {
      real_t *Au = Af_unf_data.GetData() + Af_offsets[el];
      real_t *Du = Df_unf_data.GetData() + Df_offsets[el];
      for (int i = 0; i < a_dofs_size * a_dofs_size; i++)
      {
         Au[i] = Af_data[Af_offsets[el] + i];
      }
      for (int i = 0; i < d_dofs_size * d_dofs_size; i++)
      {
         Du[i] = Df_data(Df_offsets[el] + i);
      }
   }

   // Decompose A
   LUFactors LU_A(&Af_data[Af_offsets[el]], &Af_ipiv[Af_f_offsets[el]]);
   if (!prefactored && (!gradient || lop_type != LocalOpType::PotNL))
   {
      LU_A.Factor(a_dofs_size);
   }

   // Construct Schur complement
   // TWO views, for the reason spelled out in MultInv(): B is read
   // non-transposed as the (1,0) block and TRANSPOSED just below to build the
   // (0,1) block, which carries its own addend in Bnl_data. One view for both
   // roles applies the (1,0) addend twice, in the wrong place.
   const DenseMatrix B(const_cast<real_t*>(&Bf_data[Bf_offsets[el]]),
                       d_dofs_size, a_dofs_size);
   DenseMatrix Bg;
   GetGradBMatrix(el, gradient, Bg);
   DenseMatrix D(&Df_data[Df_offsets[el]], d_dofs_size, d_dofs_size);
   // From @a ws and not a local, here and for the three below: see
   // SerialHWorkspace. Four DenseMatrix objects per element per gradient,
   // 2,048 malloc/free pairs and 1.1 MB on a 256-element problem.
   DenseMatrix &AiBt = ws.AiBt;

   // AiBt is A^-1 times the negated (0,1) block, which everything below
   // -- the Schur complement and the C A^-1 B^T + G product -- is built
   // from. The (0,1) block is -/+B^T from the linear divergence form plus,
   // for a solution-dependent flux law, d(flux residual)/dp; subtracting
   // the latter here is what puts it into both.
   if (prefactored)
   {
      AiBt.UseExternalData(
         const_cast<real_t*>(AiBt_all->GetData()) + Bf_offsets[el],
         a_dofs_size, d_dofs_size);
   }
   else if (cc_read)
   {
      AiBt.UseExternalData(cc->AiBt_all.GetData() + Bf_offsets[el],
                           a_dofs_size, d_dofs_size);
   }
   else
   {
      if (cc)
      {
         AiBt.UseExternalData(cc->AiBt_all.GetData() + Bf_offsets[el],
                              a_dofs_size, d_dofs_size);
      }
      else
      {
         AiBt.SetSize(a_dofs_size, d_dofs_size);
      }
      AiBt.Transpose(B);
      if (!bsym) { AiBt.Neg(); }
      DenseMatrix Bnl;
      if (gradient && GetBnlMatrix(el, Bnl))
      {
         AiBt -= Bnl;
      }
      LU_A.Solve(AiBt.Height(), AiBt.Width(), AiBt.GetData());
   }

   LUFactors LU_S;
   if (!gradient || lop_type != LocalOpType::FluxNL)
   {
      if (!prefactored)
      {
         // **B A^-1 B^T is constant here and is deliberately NOT cached.**
         // Caching it means forming the product into a zero matrix and then
         // adding, where AddMult() accumulates into D directly -- the same
         // arithmetic in a different order, so the last bits move. That costs
         // the bitwise identity between this route and
         // FactorElementsBatched(), which test_mixed_system_batched_factor.cpp
         // asserts with BitwiseEqual() and which is a real invariant in a
         // build without LAPACK, where the two are the same routine.
         //
         // Measured before it was given up: it also tipped two stiff NPC
         // cases out of convergence at their iteration cap. It is 432 of the
         // ~5,700 flops an element's condensation costs at meq's dimensions,
         // i.e. under 8%, so the trade is a poor one. Everything else the
         // cache holds is stored and replayed BIT for BIT.
         mfem::AddMult(Bg, AiBt, D);
      }

      // Decompose Schur complement
      LU_S.data = D.GetData();
      LU_S.ipiv = &Df_ipiv[Df_f_offsets[el]];
      if (!prefactored) { LU_S.Factor(d_dofs_size); }
   }
   else
   {
      // FluxNL: Df_data holds the FACTORED LINEAR potential mass, which
      // LocalFluxNLOperator::SolveP() needs on every local iteration, so the
      // Schur complement cannot go there. It goes to Sf_data, which exists
      // for exactly this and which MultInv() reads whenever it applies the
      // Jacobian's blocks.
      //
      // It used to be built into a function-local temporary and discarded.
      // That made the matrix-free gradient unrepresentable in this mode --
      // hence a refusal that named GradientMode::MatrixFree, which was the
      // symptom rather than the cause -- and left MultInv() reading the
      // potential mass where it expected a Schur complement. With the default
      // Assembled gradient nothing complained and the answer was silently
      // wrong; see HDG-ORDERING-API.md finding 3.
      MFEM_VERIFY(Sf_data.Size() == Df_data.Size(),
                  "FluxNL Schur storage was not allocated; it is sized in "
                  "Finalize() where lop_type is decided.");
      DenseMatrix S_el(&Sf_data[Df_offsets[el]], d_dofs_size, d_dofs_size);
      if (!prefactored)
      {
         const DenseMatrix D_lin(&Df_lin_data[Df_offsets[el]],
                                 d_dofs_size, d_dofs_size);
         S_el = D_lin;
         mfem::AddMult(Bg, AiBt, S_el);
      }

      // Decompose Schur complement
      LU_S.data = S_el.GetData();
      LU_S.ipiv = &Sf_ipiv[Df_f_offsets[el]];
      if (!prefactored) { LU_S.Factor(d_dofs_size); }
   }

   if (!assemble) { return; }

   Array<int> &faces = ws.faces;
   GetElementFaces(el, faces);

   DenseMatrix &AiCt = ws.AiCt, &BAiCt = ws.BAiCt, &CAiBt = ws.CAiBt;
   DenseMatrix H_l;   ///< a view, via UseExternalData(): never allocates
   real_t *Hp = Hel;

   // **(C A^-1 B^T + G) depends on f2 and NOT on f1**, and the pair loop
   // below used to rebuild it for every (f1, f2) -- nf times per element
   // instead of once per face. Hoisted here, which is free: no cache, no
   // state that outlives the call, and the arithmetic is identical because
   // the product was never a function of f1.
   //
   // At meq's dimensions (na=12, nd=6, nc=3, nf=3) it is the single largest
   // item in the loop: 216 flops a pair, so 1944 per element per gradient
   // against 648 once hoisted.
   const int nfaces = faces.Size();
   Array<int> &cofs = ws.cofs;
   cofs.SetSize(nfaces + 1);
   cofs[0] = 0;
   for (int f = 0; f < nfaces; f++)
   {
      int e1, e2;
      fes.GetMesh()->GetFaceElements(faces[f], &e1, &e2);
      DenseMatrix Ctf;
      GetCtFaceMatrix(faces[f], e1 != el, Ctf);
      cofs[f+1] = cofs[f] + Ctf.Width();
   }

   // When the cache is live this lands in it and survives the call; otherwise
   // it is the workspace's, sized once and reused down the element loop.
   real_t *CAiBt_p;
   if (cc)
   {
      MFEM_ASSERT(cc->bc_el[el] + cofs.Last()*d_dofs_size <= cc->bc_el[el+1],
                  "condensation cache face widths disagree with the fill pass");
      CAiBt_p = cc->CAiBt_all.GetData() + cc->bc_el[el];
   }
   else
   {
      ws.CAiBt_all.SetSize(cofs.Last() * B.Height());
      CAiBt_p = ws.CAiBt_all.GetData();
   }
   if (!cc_read)
   {
      for (int f = 0; f < nfaces; f++)
      {
         int e1, e2;
         fes.GetMesh()->GetFaceElements(faces[f], &e1, &e2);
         DenseMatrix Ctf;
         GetCtFaceMatrix(faces[f], e1 != el, Ctf);

         DenseMatrix CAiBt_f(CAiBt_p + cofs[f]*B.Height(),
                             Ctf.Width(), B.Height());
         // A BOUNDARY-CONDITION row carries no flux constraint, so the
         // `C A^-1 B^T` half of its (C A^-1 B^T + G) factor is dropped and
         // only G survives; see SetTraceBCAttributes().
         if (TraceRowIsBC(faces[f])) { CAiBt_f = 0.; }
         else { mfem::MultAtB(Ctf, AiBt, CAiBt_f); }
         if (c_bfi_p || mode == ComputeHMode::Gradient)
         {
            DenseMatrix G;
            GetGFaceMatrix(faces[f], e1 != el, G);
            CAiBt_f += G;
         }
      }
   }

   // The element's face-PAIR blocks run contiguously in the cache, and the
   // fill and the read walk f1/f2 in the same order, so one running pointer
   // is exact whatever the per-face widths are.
   real_t *pair_p = cc ? (cc->CAiCt_all.GetData() + cc->pair_el[el]) : NULL;

   // **The two condensation solves are ONE multi-column solve an element, not
   // one a face.** A^-1 C^T and S^-1 (B A^-1 C^T - E) apply the same
   // factorisation to every face's C^T, and a face's block sits contiguously
   // with leading dimension a_dofs_size / d_dofs_size -- so the element's
   // faces together ARE the right-hand side of a single
   // LUFactors::Solve(m, n, X), whose n has always been the column count.
   //
   // Without LAPACK Solve() is LSolve() then USolve() over columns and every
   // column is independent, so the result is bitwise what the per-face loop
   // gave -- which is what this tree's suite checks, MFEM_USE_LAPACK being NO
   // here. With LAPACK it is one dgetrs an element instead of one a face, and
   // one dgemm instead of nf; that is where the saving is, and it is a
   // configuration this tree cannot measure.
   //
   // **And on LAPACK the last bits may move, which is a caveat and not a
   // defect.** A triangular solve and a GEMM are free to block differently
   // for nine columns than for three, so the reduction can reassociate. A
   // caller holding two configurations to a BITWISE comparison -- as meq does
   // -- should expect the same footnote TraceAssemblyMode::Batched already
   // carries, and compare to a tolerance across a library change.
   //
   // **The S solve is the one that pays on EVERY gradient.** The condensation
   // cache holds the bracket (B A^-1 C^T - E), which does not move across a
   // Newton loop, but S moves with D -- so this runs whether the cache is
   // live or not, and it acts on a COPY for exactly that reason,
   // LUFactors::Solve being in place.
   MFEM_ASSERT(Bg.Height() == d_dofs_size, "the Schur block and B disagree");
   const int cw = cofs.Last();

   real_t *AiCt_p;
   if (cc) { AiCt_p = cc->AiCt_all.GetData() + cc->aict_el[el]; }
   else
   {
      ws.AiCt_all.SetSize(cw * a_dofs_size);
      AiCt_p = ws.AiCt_all.GetData();
   }

   ws.BAiCt_all.SetSize(cw * d_dofs_size);
   real_t * const BAiCt_p = ws.BAiCt_all.GetData();
   // Where the bracket lives: the cache's own storage when it is live, so the
   // fill lands where the next gradient reads it, and the workspace otherwise
   // -- in which case the solve below is in place and there is nothing to
   // copy, which is what the original per-face code did.
   real_t * const bracket_p =
      cc ? (cc->BAiCt_all.GetData() + cc->bc_el[el]) : BAiCt_p;

   if (!cc_read)
   {
      for (int f = 0; f < nfaces; f++)
      {
         int e1, e2;
         fes.GetMesh()->GetFaceElements(faces[f], &e1, &e2);
         DenseMatrix Ctf;
         GetCtFaceMatrix(faces[f], e1 != el, Ctf);
         DenseMatrix AiCt_f(AiCt_p + cofs[f]*a_dofs_size,
                            a_dofs_size, Ctf.Width());
         AiCt_f = Ctf;
      }
      LU_A.Solve(a_dofs_size, cw, AiCt_p);

      DenseMatrix AiCt_w(AiCt_p, a_dofs_size, cw);
      DenseMatrix bracket_w(bracket_p, d_dofs_size, cw);
      mfem::Mult(Bg, AiCt_w, bracket_w);

      if (c_bfi_p || mode == ComputeHMode::Gradient)
      {
         for (int f = 0; f < nfaces; f++)
         {
            int e1, e2;
            fes.GetMesh()->GetFaceElements(faces[f], &e1, &e2);
            DenseMatrix E;
            GetEFaceMatrix(faces[f], e1 != el, E);
            DenseMatrix bracket_f(bracket_p + cofs[f]*d_dofs_size,
                                  d_dofs_size, cofs[f+1] - cofs[f]);
            bracket_f -= E;
         }
      }
   }
   if (cc) { std::copy(bracket_p, bracket_p + cw*d_dofs_size, BAiCt_p); }
   LU_S.Solve(d_dofs_size, cw, BAiCt_p);

   // Mult C^T
   for (int f1 = 0; f1 < faces.Size(); f1++)
   {
      int el1_1, el1_2;
      fes.GetMesh()->GetFaceElements(faces[f1], &el1_1, &el1_2);
      DenseMatrix Ct1;
      GetCtFaceMatrix(faces[f1], el1_1 != el, Ct1);

      // Views on the element-wide blocks solved above; the f2 loop reads
      // AiCt for the -C A^-1 C^T term and BAiCt for the other one.
      AiCt.UseExternalData(AiCt_p + cofs[f1]*a_dofs_size,
                           a_dofs_size, Ct1.Width());
      BAiCt.UseExternalData(BAiCt_p + cofs[f1]*d_dofs_size,
                            d_dofs_size, Ct1.Width());

      for (int f2 = 0; f2 < faces.Size(); f2++)
      {
         int el2_1, el2_2;
         fes.GetMesh()->GetFaceElements(faces[f2], &el2_1, &el2_2);
         DenseMatrix Ct2;
         GetCtFaceMatrix(faces[f2], el2_1 != el, Ct2);

         // The block lands in the buffer rather than in H_ directly; the
         // arithmetic below is unchanged, and ScatterElementH() walks the
         // same two loops in the same order to add them.
         H_l.UseExternalData(Hp, Ct2.Width(), Ct1.Width());

         //- C A^-1 C^T, constant across a Newton loop
         // The ROW is f2 -- H_l is Ct2.Width() tall -- so this is where a
         // boundary-condition row drops its C. The COLUMN factor Ct1 is C^T
         // and stays: the trace still enters the element's own problem.
         const bool bc_row = TraceRowIsBC(faces[f2]);
         if (cc)
         {
            DenseMatrix CAiCt(pair_p, Ct2.Width(), Ct1.Width());
            if (!cc_read)
            {
               if (bc_row) { CAiCt = 0.; }
               else { mfem::MultAtB(Ct2, AiCt, CAiCt); }
            }
            H_l = CAiCt;
            pair_p += Ct2.Width() * Ct1.Width();
         }
         else if (bc_row) { H_l = 0.; }
         else
         {
            mfem::MultAtB(Ct2, AiCt, H_l);
         }
         H_l.Neg();

         //(C A^-1 B^T + G) S^-1 (B A^-1 C^T - E), the left factor hoisted
         CAiBt.UseExternalData(CAiBt_p + cofs[f2]*B.Height(),
                               Ct2.Width(), B.Height());

         mfem::AddMult(CAiBt, BAiCt, H_l);

         if (f1 == f2)
         {
            //integrate the face contrbution only on one (first) side
            if (mode == ComputeHMode::Gradient && el2_1 == el)
            {
               DenseMatrix H_f;
               GetHFaceMatrix(faces[f1], H_f);
               H_l += H_f;
            }
         }

         Hp += Ct2.Width() * Ct1.Width();
      }
   }

   if (cc) { cc->filled[el] = 1; }
}


void MixedSystemHybridization::ScatterElementH(int el, const real_t *Hel,
                                               SparseMatrix &H_,
                                               SerialHWorkspace &ws) const
{
   const int skip_zeros = 1;

   Array<int> &faces = ws.faces;
   GetElementFaces(el, faces);

   // The gather, once. Note ws.dofs must not reallocate between the MakeRef()
   // views below and their use, which is why it is filled completely first.
   const int nf = faces.Size();
   ws.offs.SetSize(nf + 1);
   ws.dofs.SetSize(0);
   ws.offs[0] = 0;
   for (int f = 0; f < nf; f++)
   {
      c_fes.GetFaceVDofs(faces[f], ws.scratch);
      ws.dofs.Append(ws.scratch);
      ws.offs[f+1] = ws.dofs.Size();
   }

   const real_t *Hp = Hel;
   DenseMatrix H_l;

   for (int f1 = 0; f1 < nf; f1++)
   {
      Array<int> &c_dofs_1 = ws.v1;
      c_dofs_1.MakeRef(ws.dofs.GetData() + ws.offs[f1],
                       ws.offs[f1+1] - ws.offs[f1]);

      for (int f2 = 0; f2 < nf; f2++)
      {
         Array<int> &c_dofs_2 = ws.v2;
         c_dofs_2.MakeRef(ws.dofs.GetData() + ws.offs[f2],
                          ws.offs[f2+1] - ws.offs[f2]);

         H_l.UseExternalData(const_cast<real_t*>(Hp), c_dofs_2.Size(),
                             c_dofs_1.Size());

         if (f1 == f2)
         {
            // Both index arrays are one object here, as they were when this
            // was a single loop, and that is load-bearing: AddSubMatrix()
            // reads &rows != &cols to decide whether skip_zeros may drop an
            // entry whose transpose is nonzero. Passing two equal but
            // distinct arrays would give H_ a different sparsity pattern.
            H_.AddSubMatrix(c_dofs_1, c_dofs_1, H_l, skip_zeros);
         }
         else
         {
            H_.AddSubMatrix(c_dofs_2, c_dofs_1, H_l, skip_zeros);
         }

         Hp += c_dofs_2.Size() * c_dofs_1.Size();
      }
   }

   MFEM_ASSERT(Hp - Hel == GetElementTraceSize(faces) *
               GetElementTraceSize(faces),
               "element H block buffer over- or under-run");
}

/** @brief Add one chunk's element blocks into the CSR data array.

    @a side selects the pass: 0 assigns, 1 accumulates. One thread per
    (element, f1, f2) BLOCK with the (i2, j1) loops inside, which leaves two
    integer divisions per thread rather than four per entry -- the arithmetic
    that was 40% of ComputeElementsHBatched()'s first version.

    The source block is the (f1 outer, f2 inner) layout ComputeElementH()
    leaves and ScatterElementH() replays: rows are f2's dofs, columns are
    f1's, column-major. */
void HDGScatterElementsH(const Array<int> &el_slot, const Array<int> &el_face,
                         const Array<int> &face_dofs, const Array<int> &I,
                         int el_0, int nel, int nf, int nc, int side,
                         const Vector &Hel, Vector &V)
{
   const int T = nf*nc;
   const auto d_slot = el_slot.Read();
   const auto d_elface = el_face.Read();
   const auto d_fdofs = face_dofs.Read();
   const auto d_I = I.Read();
   const auto d_Hel = Hel.Read();
   auto d_V = V.ReadWrite();
   mfem::forall(nel*nf*nf, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int lf1 = idx % nf;
      const int lf2 = (idx / nf) % nf;
      const int e = idx / (nf*nf);
      const int el = el_0 + e;
      const int code = d_slot[(el*nf + lf2)*nf + lf1];
      if ((code & 1) != side) { return; }
      // The columns of f1 sit at one slot of the row's neighbour list, nc of
      // them together, which is the whole reason a per-nonzero index can be
      // recovered from arithmetic instead of stored.
      const int coff = (code >> 1)*nc;
      const int f2 = d_elface[el*nf + lf2];
      const real_t *src = d_Hel + e*T*T + (lf1*nf + lf2)*nc*nc;
      for (int i2 = 0; i2 < nc; i2++)
      {
         const int k = d_I[d_fdofs[f2*nc + i2]] + coff;
         for (int j1 = 0; j1 < nc; j1++)
         {
            const real_t val = src[j1*nc + i2];
            if (side == 0) { d_V[k + j1] = val; }
            else { d_V[k + j1] += val; }
         }
      }
   });
}

/** @brief Whether @a nlfi is linear despite its type -- i.e. is really a
    BilinearFormIntegrator.

    `class BilinearFormIntegrator : public NonlinearFormIntegrator`
    (fem/bilininteg.hpp), so installing one on a NONLINEAR form compiles, and
    convdiff and anisodiff both do it: a VectorMassIntegrator on the flux mass
    and a ConservativeConvectionIntegrator on the potential mass. The default
    AssembleElementVector() (fem/bilininteg.cpp) then assembles the element
    matrix and multiplies -- "general but not efficient", says its own comment
    -- on EVERY residual evaluation, for a matrix that never changes.

    **A SumNLFIntegrator is looked THROUGH, and it has to be**:
    MixedSystemForm::EnableHybridization() wraps a nonlinear mass form's domain
    integrators in one unconditionally, even when there is exactly one, so
    nothing ever arrives here as a bare BilinearFormIntegrator. The first
    draft refused the wrapper on the grounds that nothing in the tree builds
    one on these two slots; measured, every convdiff `-nl` run builds one, and
    the refusal made the whole route dead code. That is the second time this
    exact wrapper has done that -- see SumNLFIntegrator::NumIntegrators(),
    which exists because AssemblyMode::Batched was dead for the same reason.

    The sum is linear only if EVERY member is, and a member that is itself a
    sum is looked through too. */
bool HDGIntegratorIsLinear(const NonlinearFormIntegrator *nlfi)
{
   if (!nlfi) { return false; }
   if (auto *snlfi = dynamic_cast<const SumNLFIntegrator*>(nlfi))
   {
      const int n = snlfi->NumIntegrators();
      if (n == 0) { return false; }
      for (int i = 0; i < n; i++)
      {
         if (!HDGIntegratorIsLinear(snlfi->GetIntegrator(i))) { return false; }
      }
      return true;
   }
   return dynamic_cast<const BilinearFormIntegrator*>(nlfi) != NULL;
}

/** @brief The ONE integration rule @a nlfi is evaluated at, or null.

    Looks through MixedSystemForm::EnableHybridization()'s SumNLFIntegrator wrapper,
    which it installs unconditionally -- even for a single integrator -- so
    asking the handle directly always returns null and always would have. That
    is the whole reason this exists and it is the same trap
    HDGIntegratorIsLinear() is written around.

    **A sum of MORE THAN ONE is refused rather than resolved**, and not because
    the rules might differ: a caller supplying one integrand is supplying it
    for the whole slot, so a second integrator in the sum is a term the kernel
    would silently drop. Refused where it can be seen. */
static const IntegrationRule *HDGNLFIntegratorRule(
   const NonlinearFormIntegrator *nlfi)
{
   if (!nlfi) { return NULL; }
   if (auto *snlfi = dynamic_cast<const SumNLFIntegrator*>(nlfi))
   {
      if (snlfi->NumIntegrators() != 1) { return NULL; }
      return HDGNLFIntegratorRule(snlfi->GetIntegrator(0));
   }
   return nlfi->GetIntRule();
}

/// Add @a nlfi's element matrices into @a p, an (n, n, NE) column-major store.
static void HDGAddLinearNLF(const NonlinearFormIntegrator *nlfi,
                            FiniteElementSpace &fes, int n, real_t *p)
{
   if (auto *snlfi = dynamic_cast<const SumNLFIntegrator*>(nlfi))
   {
      for (int i = 0; i < snlfi->NumIntegrators(); i++)
      { HDGAddLinearNLF(snlfi->GetIntegrator(i), fes, n, p); }
      return;
   }
   auto *bfi = const_cast<BilinearFormIntegrator*>(
                  dynamic_cast<const BilinearFormIntegrator*>(nlfi));
   MFEM_VERIFY(bfi, "not a bilinear integrator");
   const int NE = fes.GetNE();
   DenseMatrix elmat;
   IsoparametricTransformation Tr;
   for (int el = 0; el < NE; el++)
   {
      fes.GetMesh()->GetElementTransformation(el, &Tr);
      bfi->AssembleElementMatrix(*fes.GetFE(el), Tr, elmat);
      MFEM_VERIFY(elmat.Height() == n && elmat.Width() == n,
                  "a linear nonlinear-form integrator gave a "
                  << elmat.Height() << "x" << elmat.Width()
                  << " block where " << n << "x" << n << " was wanted");
      for (int c = 0; c < n; c++)
         for (int r = 0; r < n; r++)
         { p[el*n*n + c*n + r] += elmat(r, c); }
   }
}

/** @brief Assemble @a nlfi -- which HDGIntegratorIsLinear() has said is
    bilinear, possibly under a sum -- into one (@a n, @a n, NE) block store,
    once. */
void HDGAssembleLinearNLF(const NonlinearFormIntegrator *nlfi,
                          FiniteElementSpace &fes, int n, Vector &out)
{
   const int NE = fes.GetNE();
   out.SetSize(n*n*NE);
   out.UseDevice(true);
   real_t *p = out.HostWrite();
   std::fill(p, p + n*n*NE, 0.0);
   HDGAddLinearNLF(nlfi, fes, n, p);
}

bool MixedSystemHybridization::CanBatchLinearResidual() const
{
   // NPC only: this replaces MultNlMode::AtFields's element loop, which is
   // the mode whose fields are Newton state rather than produced by a local
   // solve.
   if (!NPCEnabled()) { return false; }
   // A shared face has one of its elements on another rank, so neither the
   // element-blocked gather nor the two-contributions trace scatter survives.
   if (ParallelC()) { return false; }

   // **A trace row that is a boundary condition cannot be expressed here.**
   // SetTraceBCAttributes() drops C from the trace row of the marked faces
   // and keeps C^T on the flux row; this route gathers Ct once per element
   // into one blocked tensor and applies it with BatchedLinAlg, so the two
   // directions are one product and there is no per-face row to leave out.
   // Refused rather than branched, the same answer the batched ComputeH()
   // and the batched face kernels give -- and it is not cosmetic: without
   // it this route silently returns the UNMASKED residual, every mask in
   // MultNL() being bypassed along with the element loop that carries them.
   // That is what the unit case "A trace row that is a boundary condition
   // drops the flux constraint" failed on.
   if (HasTraceBCFaces()) { return false; }

   // **Every nonlinearity is a refusal, and that is the whole scope of this
   // routine.** A nonlinear integrator of any kind means the local residual
   // is an integrator evaluation rather than a matrix product, and there is
   // nothing to batch with BatchedLinAlg. The batched LOCAL RESIDUAL
   // (CanBatchLocalResidual) is the other half of that story and covers the
   // element integrator; this covers the case where there is none.
   // A BLOCK nonlinearity is refused outright: its two rows couple and there
   // is no matrix to assemble once.
   if (m_nlfi) { return false; }
   // **But a "nonlinear" flux or potential mass whose integrators are all
   // BilinearFormIntegrators is LINEAR**, and that is what convdiff and
   // anisodiff install. Admitted, and assembled once; see
   // HDGNonlinearFormIsLinear() and the ResidualCache fields.
   if (m_nlfi_u && !HDGIntegratorIsLinear(m_nlfi_u)) { return false; }
   if (m_nlfi_p && !HDGIntegratorIsLinear(m_nlfi_p)) { return false; }
   // **And BOTH halves or neither.** Freezing a bilinear mass slot into
   // once-assembled blocks is only safe if the GRADIENT freezes with it, and
   // the two specialised local operators put that out of reach:
   // LocalOpType::PotNL factors Af_data in place and ConstructGrad() leaves
   // Df_data alone, so CopyLinearGradBlocks() cannot apply there and the
   // gradient stays live. Refusing here is what keeps the residual live to
   // match. Measured before this guard, on m_nlfi_p alone (which IS the
   // PotNL branch): the residual froze at its first parameter value while
   // the gradient tracked, 8.0e-3 to 4.0e-2 apart over five 1% steps. See
   // EnsureResidualCache().
   //
   // convdiff -nl is unaffected -- a nonlinear flux mass with a linear face
   // constraint lands on FullNL, where CopyLinearGradBlocks() does apply.
   if ((m_nlfi_u || m_nlfi_p)
       && (lop_type == LocalOpType::PotNL || lop_type == LocalOpType::FluxNL))
   { return false; }
   if (c_nlfi_p || c_nlfi) { return false; }
   if (!boundary_constraint_pot_nonlin_integs.empty()) { return false; }
   if (!boundary_constraint_nonlin_integs.empty()) { return false; }
   // The E, G and H terms are taken only when the face constraint is linear
   // and present; without it the element loop skips them and the arithmetic
   // below would add terms the loop does not. Refused rather than branched.
   if (!c_bfi_p) { return false; }

   // The blocks the products need, at one size each.
   const int NE = fes.GetNE();
   if (NE <= 0) { return false; }
   const int na = UniformBlockSize(Af_f_offsets, NE);
   const int nd = UniformBlockSize(Df_f_offsets, NE);
   if (na <= 0 || nd <= 0) { return false; }
   // **The two rows differ, and they differ because the element loop's two
   // routines differ.** AddMultA() is `if (m_nlfi_u) ... else if (!A_empty)`
   // -- an ALTERNATIVE, so a nonlinear flux mass REPLACES the linear one --
   // while AddMultDE() adds the linear D alongside m_nlfi_p whenever D is
   // non-empty, because Df_lin_data then holds linear content -- a face
   // constraint, a linear domain mass, or both -- that nothing else
   // supplies. So an empty linear A is fine when m_nlfi_u will stand in for
   // it, and an empty linear D never is.
   if (!m_nlfi_u && A_empty) { return false; }
   if (D_empty) { return false; }
   if (!m_nlfi_u && Af_lin_data.Size() != Af_offsets.Last()) { return false; }
   if (Df_lin_data.Size() != Df_offsets.Last()) { return false; }
   if (Bf_data.Size() != Bf_offsets.Last()) { return false; }

   // And the trace map, which is where the one-face-count-per-element and
   // one-trace-size-per-face conditions are actually tested.
   BuildElementDofMaps();
   if (el_c_dofs.Size() == 0) { return false; }
   return true;
}

/** @brief Add each element's own T-vector into @a y at the trace dofs
    @a el_c_dofs names, accumulating.

    **The one place here that needs an atomic, and the one place it is
    provably deterministic anyway.** A trace dof belongs to one face and a
    face has at most two elements, so every entry of @a y receives at most two
    contributions -- and MultNL() zeroes y before the loop, so the sum is
    `0 + a + b` whichever order they arrive in. IEEE addition of two terms is
    commutative to the bit and `0 + a` is exact, so the atomic costs no
    determinism. That argument fails the moment y is not zeroed or a dof can
    have three contributors, which is why it is written down rather than
    assumed. */
void HDGScatterTraceRows(const Vector &src, const Array<int> &map,
                         int nf, int nc, int NE, Vector &y)
{
   const int T = nf*nc;
   const auto d_src = src.Read();
   const auto d_map = map.Read();
   auto d_y = y.ReadWrite();
   mfem::forall(NE*nf, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int lf = idx % nf;
      const int e = idx / nf;
      const real_t *s = d_src + e*T + lf*nc;
      const int *m = d_map + (e*nf + lf)*nc;
      for (int j = 0; j < nc; j++) { AtomicAdd(d_y[m[j]], s[j]); }
   });
}

namespace
{

/** @name Error-free transformations, for SetCompensatedResidual()

    Ogita, Rump and Oishi, "Accurate sum and dot product", SIAM J. Sci.
    Comput. 26 (2005). TwoSum gives `s + e == a + b` exactly; TwoProduct
    gives `p + e == a b` exactly, by one FMA. A row accumulated through them
    (their Dot2) is an unevaluated pair (s, c) whose rounded sum is as
    accurate as the row formed in twice the working precision and rounded:
    the error is eps |row| plus a term of order (n eps)^2 times the sum of
    the magnitudes, where plain accumulation leaves n eps times that sum.
    All in real_t, so single precision never touches the FP64 units.

    Nothing here may be contracted or reassociated. MFEM builds with
    `-std=c++17`, under which GCC does not contract (-ffp-contract=off);
    nvcc contracts a product into a following add, and there is no such
    product in TwoSum, while TwoProduct asks for its FMA explicitly. */
///@{
MFEM_HOST_DEVICE inline real_t HDGFma(real_t a, real_t b, real_t c)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
   return fma(a, b, c);
#else
   return std::fma(a, b, c);
#endif
}

/// s + e = a + b exactly, s = fl(a + b).
MFEM_HOST_DEVICE inline void HDGTwoSum(real_t a, real_t b, real_t &s,
                                       real_t &e)
{
   s = a + b;
   const real_t z = s - a;
   e = (a - (s - z)) + (b - z);
}

/// The pair (s, c) += v: the sum exact in s + e, e carried into c.
MFEM_HOST_DEVICE inline void HDGPairAdd(real_t v, real_t &s, real_t &c)
{
   real_t e;
   HDGTwoSum(s, v, s, e);
   c += e;
}

/// The pair (s, c) += a x: Dot2's step, the product exact in p + pe.
MFEM_HOST_DEVICE inline void HDGPairAddProduct(real_t a, real_t x, real_t &s,
                                               real_t &c)
{
   const real_t p = a * x;
   const real_t pe = HDGFma(a, x, -p);
   real_t se;
   HDGTwoSum(s, p, s, se);
   c += pe + se;
}
///@}

} // namespace

/** @brief ResidualRowsBatched()'s three rows as compensated dot products --
    SetCompensatedResidual()'s arithmetic, one thread per row of an element.

    The terms are the plain route's, with its signs (see there), each row
    ONE sum over every product and load it holds, so the cancellation
    between, say, the flux mass, the divergence and the trace coupling of a
    flux row happens inside the pair rather than between rounded partial
    results. The flux row is rounded at once into @a ru (nothing is added to
    it later); the potential and trace rows are left as pairs (@a rp_hi,
    @a rp_lo) and (@a y_hi, @a y_lo) for NonlinearResidualFinish().

    @a A is the flux block in use (the linear A, or the nonlinear flux mass
    form's constant part), @a D and @a Dp may be null, and every block is the
    plain route's DenseTensor view, read in its column-major layout. */
void HDGCompensatedRows(int NE, int na, int nd, int T, real_t sgn,
                        const DenseTensor *A, const DenseTensor &B,
                        const DenseTensor *D, const DenseTensor *Dp,
                        const DenseTensor &Ct, const DenseTensor &E,
                        const DenseTensor &G, const DenseTensor &H,
                        const Vector &u, const Vector &p, const Vector &x,
                        const Vector &bu, const Vector &bp, Vector &ru,
                        Vector &rp_hi, Vector &rp_lo, Vector &y_hi,
                        Vector &y_lo)
{
   const real_t *d_A = A ? A->Read() : nullptr, *d_B = B.Read();
   const real_t *d_D = D ? D->Read() : nullptr;
   const real_t *d_Dp = Dp ? Dp->Read() : nullptr;
   const real_t *d_Ct = Ct.Read(), *d_E = E.Read();
   const real_t *d_G = G.Read(), *d_H = H.Read();
   const real_t *d_u = u.Read(), *d_p = p.Read(), *d_x = x.Read();
   const real_t *d_bu = bu.Read(), *d_bp = bp.Read();
   real_t *d_ru = ru.Write();
   real_t *d_rph = rp_hi.Write(), *d_rpl = rp_lo.Write();
   real_t *d_yh = y_hi.Write(), *d_yl = y_lo.Write();
   const int R = na + nd + T;
   mfem::forall(R * NE, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int r = idx % R, e = idx / R;
      const real_t *ue = d_u + na * e, *pe = d_p + nd * e, *xe = d_x + T * e;
      const real_t *Ae = d_A ? d_A + na * na * e : nullptr;  // A(i,j) = Ae[i + na j]
      const real_t *Be = d_B + nd * na * e;   // B(k,j)  = Be[k + nd j]
      const real_t *Cte = d_Ct + na * T * e;  // Ct(i,t) = Cte[i + na t]
      const real_t *Ee = d_E + nd * T * e;    // E(k,t)  = Ee[k + nd t]
      const real_t *Ge = d_G + T * nd * e;    // G(t,j)  = Ge[t + T j]
      const real_t *He = d_H + T * T * e;     // H(t,s)  = He[t + T s]
      real_t s = 0.0, c = 0.0;
      if (r < na)
      {
         // ru = A u + sgn B^T p + Ct x - bu
         const int i = r;
         if (Ae)
         {
            for (int j = 0; j < na; j++) { HDGPairAddProduct(Ae[i + na * j], ue[j], s, c); }
         }
         for (int k = 0; k < nd; k++) { HDGPairAddProduct(sgn * Be[k + nd * i], pe[k], s, c); }
         for (int t = 0; t < T; t++) { HDGPairAddProduct(Cte[i + na * t], xe[t], s, c); }
         HDGPairAdd(-d_bu[na * e + i], s, c);
         d_ru[na * e + i] = s + c;
      }
      else if (r < na + nd)
      {
         // rp = B u + D p + Dp p + E x - sgn bp
         const int k = r - na;
         for (int j = 0; j < na; j++) { HDGPairAddProduct(Be[k + nd * j], ue[j], s, c); }
         if (d_D)
         {
            const real_t *De = d_D + nd * nd * e;
            for (int j = 0; j < nd; j++) { HDGPairAddProduct(De[k + nd * j], pe[j], s, c); }
         }
         if (d_Dp)
         {
            const real_t *De = d_Dp + nd * nd * e;
            for (int j = 0; j < nd; j++) { HDGPairAddProduct(De[k + nd * j], pe[j], s, c); }
         }
         for (int t = 0; t < T; t++) { HDGPairAddProduct(Ee[k + nd * t], xe[t], s, c); }
         HDGPairAdd(-sgn * d_bp[nd * e + k], s, c);
         d_rph[nd * e + k] = s;
         d_rpl[nd * e + k] = c;
      }
      else
      {
         // y = Ct^T u + G p + H x
         const int t = r - na - nd;
         for (int i = 0; i < na; i++) { HDGPairAddProduct(Cte[i + na * t], ue[i], s, c); }
         for (int j = 0; j < nd; j++) { HDGPairAddProduct(Ge[t + T * j], pe[j], s, c); }
         for (int q = 0; q < T; q++) { HDGPairAddProduct(He[t + T * q], xe[q], s, c); }
         d_yh[T * e + t] = s;
         d_yl[T * e + t] = c;
      }
   });
}

/// @a v = fl(hi + lo + v) entry by entry, the sum compensated.
void HDGFoldPairs(const Vector &hi, const Vector &lo, Vector &v)
{
   const real_t *d_h = hi.Read(), *d_l = lo.Read();
   real_t *d_v = v.ReadWrite();
   mfem::forall(v.Size(), [=] MFEM_HOST_DEVICE (int i)
   {
      real_t s = d_h[i], c = d_l[i];
      HDGPairAdd(d_v[i], s, c);
      d_v[i] = s + c;
   });
}

/** @brief HDGScatterTraceRows() for SetCompensatedResidual(): every trace
    dof the sum of its element slots' pairs (@a hi, @a lo) and later terms
    @a add, by a compensated sum in increasing slot order, minus @a load at
    the dof when given, rounded once. @a y is OVERWRITTEN, every entry,
    a dof no slot names taking zero (or -@a load).

    No atomic: one thread per dof gathers through the inverse map @a ptr /
    @a slot, so the order -- and so every bit -- is fixed. */
void HDGCompensatedTraceScatter(const Vector &hi, const Vector &lo,
                                const Vector &add, const Array<int> &ptr,
                                const Array<int> &slot, const Vector *load,
                                Vector &y)
{
   const real_t *d_h = hi.Read(), *d_l = lo.Read(), *d_a = add.Read();
   const real_t *d_ld = load ? load->Read() : nullptr;
   const int *d_ptr = ptr.Read(), *d_sl = slot.Read();
   real_t *d_y = y.Write();
   mfem::forall(y.Size(), [=] MFEM_HOST_DEVICE (int t)
   {
      real_t s = 0.0, c = 0.0;
      for (int k = d_ptr[t]; k < d_ptr[t + 1]; k++)
      {
         const int q = d_sl[k];
         HDGPairAdd(d_h[q], s, c);
         c += d_l[q];
         HDGPairAdd(d_a[q], s, c);
      }
      if (d_ld) { HDGPairAdd(-d_ld[t], s, c); }
      d_y[t] = s + c;
   });
}

/** @brief SparseMatrix::SetDiagIdentity(), as one kernel.

    Same arithmetic and same test: a row with exactly one entry whose value is
    below 1e-16 gets a unit diagonal, because that entry IS the diagonal in a
    one-entry row of a square matrix. Everything else is left alone.

    It exists so that a trace matrix the batched assembly left on the device
    does not have to come back for it. The host routine indexes I and A
    through Memory::operator[], which neither syncs nor invalidates, so
    calling it on a device-resident matrix reads a stale host copy.

    @a use_dev is the caller's, not inferred: the serial route builds H as a
    linked list on the host and finalises it there, and moving that matrix to
    the device for one pass over the diagonal would cost more than it saves. */
void HDGTraceDiagIdentity(SparseMatrix &H, bool use_dev)
{
   const int n = H.Height();
   const auto d_I = H.ReadI(use_dev);
   auto d_A = H.ReadWriteData(use_dev);
   mfem::forall_switch(use_dev, n, [=] MFEM_HOST_DEVICE (int i)
   {
      if (d_I[i+1] == d_I[i] + 1 && fabs(d_A[d_I[i]]) < 1e-16)
      {
         d_A[d_I[i]] = 1.0;
      }
   });
}

/** @brief SparseMatrix::EliminateRow(row, dpolicy) over @a rows, as one
    kernel, for a FINALIZED matrix.

    The rows are disjoint -- an essential trace dof names one row -- so there
    is nothing to reduce and no atomic. Each thread zeroes its row and, under
    DIAG_ONE, writes 1 on the diagonal in the same pass, where the host
    routine zeroes and then calls SearchRow() to place the diagonal.

    **That fusion is only equivalent because the diagonal entry is present**,
    which on this pattern it always is: a face is its own neighbour, so every
    row's block for its own face is in the matrix and carries the diagonal.
    SearchRow() would abort on a finalized matrix if it were absent, and the
    kernel would instead leave the row zero; MFEM_ASSERT_KERNEL says so in a
    debug build rather than letting the two disagree silently.

    @a use_dev is the caller's, for HDGTraceDiagIdentity()'s reason. */
void HDGTraceEliminateRows(SparseMatrix &H, const Array<int> &rows,
                           Operator::DiagonalPolicy dpolicy, bool use_dev)
{
   MFEM_VERIFY(dpolicy == Operator::DIAG_ONE || dpolicy == Operator::DIAG_ZERO,
               "HDGTraceEliminateRows: DIAG_KEEP has no meaning here");
   MFEM_VERIFY(dpolicy != Operator::DIAG_ONE || H.Height() == H.Width(),
               "DIAG_ONE wants a square matrix");
   if (rows.Size() == 0) { return; }

   const bool diag_one = (dpolicy == Operator::DIAG_ONE);
   const auto d_rows = rows.Read(use_dev);
   const auto d_I = H.ReadI(use_dev);
   const auto d_J = H.ReadJ(use_dev);
   auto d_A = H.ReadWriteData(use_dev);
   mfem::forall_switch(use_dev, rows.Size(), [=] MFEM_HOST_DEVICE (int k)
   {
      const int r = d_rows[k];
      bool found = false;
      for (int j = d_I[r]; j < d_I[r+1]; j++)
      {
         const bool is_diag = (d_J[j] == r);
         found = found || is_diag;
         d_A[j] = (is_diag && diag_one) ? 1.0 : 0.0;
      }
      MFEM_ASSERT_KERNEL(found || !diag_one,
                         "DIAG_ONE on a row with no diagonal entry");
   });
}

/** @brief Build ResidualCache if it is not built, and say whether it is
    usable. Shared by LinearResidualBatched() and CopyLinearGradBlocks(),
    which is not an accident: **the two have to be built from the same blocks
    or the residual and the gradient are of different operators.**

    That is not hypothetical. Tier 2 admitted a bilinear integrator on a
    NONLINEAR mass form and assembled it once here, while
    CopyLinearGradBlocks() went on refusing whenever m_nlfi_p was set -- so
    the gradient re-evaluated the integrator and tracked a moving coefficient
    while the residual stayed frozen at its first value. Measured on a
    parametric ConservativeConvectionIntegrator: the residual was wrong by
    8.0e-3, 1.6e-2, 2.4e-2, 3.2e-2, 4.0e-2 as the parameter moved by 1% steps,
    growing linearly, with the gradient correct to 1.1e-14 throughout and no
    warning either way. This branch's own record says what that costs: a
    hybridized Jacobian that does not match its residual gives no wrong
    answer, only a Newton that misbehaves, and it took LBFGS-against-Newton
    to find the last one.

    So the frozen blocks now feed BOTH, and a caller whose coefficients move
    calls InvalidateCoefficientCache().

    ### What this mechanism costs, and the one change that would delete it

    Four separate pieces of machinery exist only to support this cache, and
    they are worth listing together because they have a single cause:

    1. HDGIntegratorIsLinear() has to DISCOVER at run time that something
       typed as nonlinear is in fact bilinear, recursing through
       SumNLFIntegrator and asking dynamic_cast.
    2. That discovery is not sufficient on its own. CanBatchLinearResidual()
       must additionally refuse LocalOpType::PotNL and FluxNL, because those
       two layouts factor one block in place and cannot freeze the gradient
       to match -- so the residual must be kept live to match IT.
    3. A caller whose coefficients move must call
       InvalidateCoefficientCache() by hand, because no type distinguishes a
       bilinear integrator holding a frozen coefficient from one holding a
       live one.
    4. The residual and the gradient must be built from the same blocks, per
       the measurement above, which is why this function exists at all
       rather than each route building its own.

    All four follow from one fact: NonlinearFormIntegrator::
    AssembleElementVector() hands back a vector and says NOTHING about which
    part of it was state-independent. The cache is a run-time reconstruction
    of information the interface discarded, and every item above is a place
    where the reconstruction can be wrong.

    **An interpolatory formulation would make all four unnecessary rather
    than easier**, and that is the caller's observation, recorded here
    because it is the structural answer and this is where the cost is paid.
    If a nonlinear integrator were required to present itself as a FIXED
    shape matrix times a nodal factor -- the nonlinearity collocated at
    interpolation nodes, as in interpolatory HDG -- then the invariant part
    would be in the TYPE instead of being inferred: there is nothing to
    detect, because the shape matrix is constant by construction; nothing to
    invalidate when the state or a parameter moves, because only the geometry
    touches the shape matrix; and the residual and the gradient share that
    matrix by construction, so the defect measured above becomes
    unrepresentable rather than guarded against.

    **It is not a refactor, and must not be adopted as one.** Collocating a
    nonlinearity at nodes is a different quadrature from integrating it, so
    it changes the discrete problem -- every answer and every reference
    moves. The right order is to adopt it for its own merits, if the
    superconvergence and the reassembly saving justify it, and to take the
    deletion of items 1-4 as a consequence. Adopting it to delete cache code
    would be choosing a discretisation to suit an implementation.

    Where that decision is taken: `gf-interp-hdg-dev` builds the
    interpolatory formulation (HDGInterpolatoryReactionIntegrator and
    HDGPostprocessBlocks in fem/mixed_system/reaction_hdg.* and postprocess_hdg.*),
    so the question "do the superconvergence and the reassembly saving
    justify changing the discrete problem?" is answerable there and nowhere
    else. It is open. */
bool MixedSystemHybridization::EnsureResidualCache(int na, int nd) const
{
   const int NE = fes.GetNE();
   if (res_cache)
   {
      return res_cache->na == na && res_cache->nd == nd
             && res_cache->nf * res_cache->nc > 0;
   }
   {
      std::unique_ptr<ResidualCache> c(new ResidualCache);
      // with_h, because the trace row needs H and the map is what carries
      // the "first side only" convention as an offset of -1.
      if (!BuildElementHFaceMap(na, nd, true, c->nf, c->nc, c->face_map))
      { return false; }
      const int Tc = c->nf * c->nc;
      if (Tc <= 0) { return false; }
      c->na = na;
      c->nd = nd;
      c->Ct_all.SetSize(na*Tc*NE);
      c->E_all.SetSize(nd*Tc*NE);
      c->G_all.SetSize(Tc*nd*NE);
      c->H_all.SetSize(Tc*Tc*NE);
      c->Ct_all.UseDevice(true);
      c->E_all.UseDevice(true);
      c->G_all.UseDevice(true);
      c->H_all.UseDevice(true);
      // Ct comes out (na, T) per element, so ONE product Ct*x_el is the sum
      // over the element's faces -- the element loop's own face loop, without
      // the loop. Likewise E is (nd, T) and G is (T, nd).
      HDGGatherFaceCols(Ct_data, c->face_map, 0, na, c->nc, c->nf, 0, NE,
                        c->Ct_all);
      // H is DIAGONAL per face inside the element's (T, T) block and is added
      // rather than written, so it is zeroed first.
      c->H_all = 0.;
      // **Only a LINEAR face constraint is frozen into E, G and H.** A live
      // one (c_nlfi_p, which only the caller's stabilization seam brings
      // here; every other route refuses it) rewrites those arrays at every
      // gradient, so gathering them would freeze whichever linearisation
      // happened to be there -- and before the first gradient E and G are
      // not even allocated. The seam adds the live term itself; with no
      // linear half the frozen one is zero.
      if (c_bfi_p)
      {
         HDGGatherFaceCols(E_data, c->face_map, 1, nd, c->nc, c->nf, 0, NE,
                           c->E_all);
         HDGGatherFaceRows(G_data, c->face_map, 1, c->nc, nd, c->nf, 0, NE,
                           c->G_all);
         HDGAddFaceDiagBlocks(H_data, c->face_map, 2, c->nc, c->nf, 0, NE,
                              c->H_all);
      }
      else
      {
         c->E_all = 0.;
         c->G_all = 0.;
      }
      // The gathers READ these on the device, and host loops index them raw
      // (GetCtFaceMatrix() in ReconstructTotalFlux(); the face loops of
      // ReduceRHS()), which under Device("debug") faults on the pages the
      // read protected. Every route reaching here used to pass through a
      // SyncLocalBlocksToHost() before any such reader, and that routine
      // HostRead()s Ct unconditionally; the face stabilization's freeze can
      // go straight to Reconstruct(). So this moves that read earlier and
      // adds none: a flag check where the host copy is valid, and where a
      // batched constraint assembly left Ct on the device, the one download
      // the first gradient's SyncLocalBlocksToHost() would make anyway.
      Ct_data.HostRead();
      if (c_bfi_p)
      {
         E_data.HostRead();
         G_data.HostRead();
         H_data.HostRead();
      }
      // Tier 2: a "nonlinear" mass form whose integrators are all bilinear is
      // constant, so it is assembled ONCE here instead of per residual
      // evaluation by BilinearFormIntegrator::AssembleElementVector(). The
      // predicate has already established both are of that kind.
      //
      // **Gated on the LINEARITY and not on the slot being occupied**, because
      // NonlinearResidualBatched() shares this cache with a slot that is
      // genuinely nonlinear -- and HDGAssembleLinearNLF() aborts on one, by
      // name, which is what it did the first time that route ran. A no-op for
      // the linear route, whose predicate has already established both slots
      // are bilinear; the nonlinear one leaves Dp_all empty and supplies that
      // term from the caller's integrand instead.
      if (m_nlfi_u && HDGIntegratorIsLinear(m_nlfi_u))
      { HDGAssembleLinearNLF(m_nlfi_u, fes, na, c->Au_all); }
      if (m_nlfi_p && HDGIntegratorIsLinear(m_nlfi_p))
      { HDGAssembleLinearNLF(m_nlfi_p, fes_p, nd, c->Dp_all); }
      res_cache = std::move(c);
   }
   return true;
}

bool MixedSystemHybridization::LinearResidualBatched(
   const Vector &x, const Vector &bu, const Vector &bp,
   BlockVector &r_local, Vector &y) const
{
   if (!CanBatchLinearResidual()) { return false; }
   // `true`: the frozen Dp cache stands in for a bilinear m_nlfi_p, which is
   // this route's whole premise and is exactly what the nonlinear sibling
   // must NOT do.
   if (!ResidualRowsBatched(x, bu, bp, true)) { return false; }
   // MultNL()'s AtFields mode is the only caller and NPCResidualFinish()
   // follows it, so a compensated trace row may take the skeleton load.
   NonlinearResidualFinish(r_local, y, true);
   return true;
}

/** @brief Carry the validity flags of ResidualRowsBatched()'s views back to
    the arrays they view.

    **A DenseTensor built with NewMemoryAndSize(X.GetMemory(), ...) is a COPY
    of X's Memory object, not an alias**, so reading it on the device moves
    X's data up and records that in the COPY's flags alone. X itself goes on
    saying its device copy is invalid, and the next direct device read of X
    copies host-to-device again -- from a host page Device("debug") has by
    then protected. meq reported the fault at NonlinearGradientFinish()'s
    `Df_data += Df_lin_data`, reached only when the caller-integrand residual
    had run between two caller-integrand gradients, and it reproduces here as
    "The caller-integrand NPC gradient under a device" at order 2 with three
    calls: this routine's D view of Df_lin_data is the other Memory. Under
    CUDA the same bookkeeping gap is not a fault but a redundant h2d copy per
    evaluation.

    The same idiom as the four `Df_data.GetMemory().Sync(Dv.GetMemory())`
    sites elsewhere in this file. Only the three views of arrays the library
    also reads DIRECTLY are carried back; the rest view ResidualCache storage
    that nothing reads except through a view like these. **The D line is the
    measured one** -- without it the case faults again, exactly where meq
    said; A and B are carried on the same reasoning and were not separately
    falsified. */
void MixedSystemHybridization::SyncResidualViews(const DenseTensor &A,
                                                 const DenseTensor &B,
                                                 const DenseTensor &D) const
{
   if (!m_nlfi_u && !A_empty)
   {
      const_cast<Array<real_t>&>(Af_lin_data).GetMemory().Sync(A.GetMemory());
   }
   Bf_data.GetMemory().Sync(B.GetMemory());
   if (!D_empty) { Df_lin_data.GetMemory().Sync(D.GetMemory()); }
}

/** @brief Every row of the local residual EXCEPT the scatter, shared by
    LinearResidualBatched() and NonlinearResidualPrepare().

    @a frozen_dp says whether a nonlinear potential mass slot is represented
    by the once-assembled ResidualCache::Dp_all -- true for the linear route,
    whose predicate has established the slot is bilinear, and false for the
    nonlinear one, where the caller's integrand supplies that term afterwards
    and adding both would count it twice.

    Shared rather than copied because the two differ in one product out of
    eleven, and a second copy of the sign conventions below is the kind of
    thing this branch has had to withdraw before. */
bool MixedSystemHybridization::ResidualRowsBatched(
   const Vector &x, const Vector &bu, const Vector &bp,
   bool frozen_dp) const
{
   const int NE = fes.GetNE();
   const int na = UniformBlockSize(Af_f_offsets, NE);
   const int nd = UniformBlockSize(Df_f_offsets, NE);

   if (!EnsureResidualCache(na, nd)) { return false; }
   const ResidualCache &rc = *res_cache;
   const int nf = rc.nf, nc = rc.nc;
   const int T = nf*nc;
   if (T <= 0 || rc.na != na || rc.nd != nd) { return false; }

   // ---- the gathers. GetSubVector() is already an mfem::forall over the dof
   // map (linalg/vector.cpp), so these are kernels; UseDevice(true) on the
   // blocked side is the other half of sending them there, per
   // BuildElementDofMaps().
   ResidualCache &wk = const_cast<ResidualCache&>(rc);
   Vector &u_all = wk.u_all, &p_all = wk.p_all, &bu_all = wk.bu_all;
   Vector &bp_all = wk.bp_all, &x_all = wk.x_all;
   u_all.SetSize(na*NE);
   p_all.SetSize(nd*NE);
   bu_all.SetSize(na*NE);
   bp_all.SetSize(nd*NE);
   x_all.SetSize(T*NE);
   u_all.UseDevice(true);
   p_all.UseDevice(true);
   bu_all.UseDevice(true);
   bp_all.UseDevice(true);
   x_all.UseDevice(true);
   mixed_system_u.GetSubVector(el_u_dofs, u_all);
   mixed_system_p.GetSubVector(el_p_dofs, p_all);
   bu.GetSubVector(el_u_dofs, bu_all);
   bp.GetSubVector(el_p_dofs, bp_all);
   x.GetSubVector(el_c_dofs, x_all);

   // ---- the face blocks come from the cache above, not from a gather here.
   DenseTensor A, B, D, Ct, E, G, H;
   // No linear flux mass is possible on the flux-law route alone
   // (CanBatchFluxLaw()), where the caller's law is the whole of it and is
   // added to the flux row afterwards; the row then starts from zero.
   const bool with_A = m_nlfi_u || !A_empty;
   if (!m_nlfi_u && !A_empty)
   {
      A.NewMemoryAndSize(const_cast<Array<real_t>&>(Af_lin_data).GetMemory(),
                         na, na, NE, false);
   }
   // Bf_data and not Bg_data, which is not an oversight. Bg_data is the
   // JACOBIAN's (1,0) block; a residual takes the linear constraint plus
   // whatever the integrator's own potential row supplies, exactly as the
   // per-element LocalNLOperator::Mult() does. A first draft refused this
   // route whenever Bg_data was live, which was the wrong reason for a
   // correct-by-accident refusal -- CanBatchLocalResidual() admits only a
   // MixedConductionNLFIntegrator, which writes no (1,0) block at all.
   B.NewMemoryAndSize(Bf_data.GetMemory(), nd, na, NE, false);
   // No linear potential content at all is possible beside a LIVE face
   // constraint -- the face term is then the seam's and the mass the
   // caller's -- and is what D_empty says; the element loop's AddMultDE()
   // skips the term on the same flag.
   if (!D_empty)
   {
      D.NewMemoryAndSize(Df_lin_data.GetMemory(), nd, nd, NE, false);
   }
   Ct.NewMemoryAndSize(rc.Ct_all.GetMemory(), na, T, NE, false);
   E.NewMemoryAndSize(rc.E_all.GetMemory(), nd, T, NE, false);
   G.NewMemoryAndSize(rc.G_all.GetMemory(), T, nd, NE, false);
   H.NewMemoryAndSize(rc.H_all.GetMemory(), T, T, NE, false);

   // ---- the flux row.  ru = A u + sgn B^T p - bu + C^T x
   //
   // The signs are the element loop's, read off it rather than rederived:
   // LocalNLOperator::Mult() forms `bu = B^T p`, negates it under bsym, then
   // adds A u; and MultNL() forms `bu_l = bu - Ct x` before LocalResidual()
   // subtracts it. So the Ct term arrives with a PLUS here because it was
   // subtracted from something that is then subtracted.
   const real_t sgn = bsym ? -1.0 : 1.0;
   Vector &ru_all = wk.ru_all, &rp_all = wk.rp_all, &y_all = wk.y_all;
   ru_all.SetSize(na*NE);
   rp_all.SetSize(nd*NE);
   y_all.SetSize(T*NE);
   ru_all.UseDevice(true);
   rp_all.UseDevice(true);
   y_all.UseDevice(true);

   if (compensated_residual)
   {
      // The same rows, each one compensated dot product; see
      // SetCompensatedResidual() and HDGCompensatedRows().
      DenseTensor Au, Dp;
      if (m_nlfi_u)
      {
         Au.NewMemoryAndSize(const_cast<Vector&>(rc.Au_all).GetMemory(),
                             na, na, NE, false);
      }
      const bool with_dp = m_nlfi_p && frozen_dp;
      if (with_dp)
      {
         Dp.NewMemoryAndSize(const_cast<Vector&>(rc.Dp_all).GetMemory(),
                             nd, nd, NE, false);
      }
      for (Vector *v : { &wk.rp_hi, &wk.rp_lo })
      {
         v->SetSize(nd*NE);
         v->UseDevice(true);
      }
      for (Vector *v : { &wk.y_hi, &wk.y_lo })
      {
         v->SetSize(T*NE);
         v->UseDevice(true);
      }
      HDGCompensatedRows(NE, na, nd, T, sgn,
                         with_A ? (m_nlfi_u ? &Au : &A) : nullptr, B,
                         D_empty ? nullptr : &D, with_dp ? &Dp : nullptr,
                         Ct, E, G, H, u_all, p_all, x_all, bu_all, bp_all,
                         ru_all, wk.rp_hi, wk.rp_lo, wk.y_hi, wk.y_lo);
      // Whatever is added to these rows from here on is folded into the
      // pairs by NonlinearResidualFinish().
      rp_all = 0.;
      y_all = 0.;
      wk.pairs = true;
      SyncResidualViews(A, B, D);
      return true;
   }
   wk.pairs = false;

   if (m_nlfi_u)
   {
      // The nonlinear flux mass form's constant part, INSTEAD of the linear
      // A -- see the predicate, and AddMultA(), which this mirrors.
      DenseTensor Au;
      Au.NewMemoryAndSize(const_cast<Vector&>(rc.Au_all).GetMemory(),
                          na, na, NE, false);
      BatchedLinAlg::Mult(Au, u_all, ru_all);                   // Au u
   }
   else if (with_A)
   {
      BatchedLinAlg::Mult(A, u_all, ru_all);                    // A u
   }
   else
   {
      ru_all = 0.;
   }
   BatchedLinAlg::AddMult(B, p_all, ru_all, sgn, 1.0,
                          BatchedLinAlg::Op::T);   // + sgn B^T p
   BatchedLinAlg::AddMult(Ct, x_all, ru_all, 1.0, 1.0);         // + Ct x
   ru_all -= bu_all;                                            // - bu

   // ---- the potential row. rp = B u + D p - sgn bp + E x, where the element
   // loop negates its bp_l under bsym before subtracting.
   BatchedLinAlg::Mult(B, u_all, rp_all);                       // B u
   if (!D_empty)
   {
      BatchedLinAlg::AddMult(D, p_all, rp_all, 1.0, 1.0);       // + D p
   }
   if (m_nlfi_p && frozen_dp)
   {
      DenseTensor Dp;
      Dp.NewMemoryAndSize(const_cast<Vector&>(rc.Dp_all).GetMemory(),
                          nd, nd, NE, false);
      BatchedLinAlg::AddMult(Dp, p_all, rp_all, 1.0, 1.0);      // + Dp p
   }
   BatchedLinAlg::AddMult(E, x_all, rp_all, 1.0, 1.0);          // + E x
   rp_all.Add(-sgn, bp_all);                                    // - sgn bp

   // ---- the trace row. y = C u + G p + H x, H on the first side only, which
   // the -1 offsets in the map already arranged.
   BatchedLinAlg::AddMult(Ct, u_all, y_all, 1.0, 0.0,
                          BatchedLinAlg::Op::T);   // Ct^T u
   BatchedLinAlg::AddMult(G, p_all, y_all, 1.0, 1.0);           // + G p
   BatchedLinAlg::AddMult(H, x_all, y_all, 1.0, 1.0);           // + H x

   SyncResidualViews(A, B, D);

   return true;
}

bool MixedSystemHybridization::CanBatchNonlinearResidual() const
{
   return CanBatchNonlinearResidual(false);
}

bool MixedSystemHybridization::CanBatchNonlinearGradient() const
{
   return CanBatchNonlinearGradient(false);
}

bool MixedSystemHybridization::CanBatchNonlinearResidual(
   bool face_stabilization) const
{
   return CanBatchNLRoute(face_stabilization, false);
}

bool MixedSystemHybridization::CanBatchFluxLaw() const
{
   return CanBatchFluxLaw(false);
}

bool MixedSystemHybridization::CanBatchFluxLaw(bool face_stabilization) const
{
   return CanBatchNLRoute(face_stabilization, true);
}

bool MixedSystemHybridization::CanBatchNLRoute(bool face_stabilization,
                                               bool flux_law) const
{
   // Everything CanBatchLinearResidual() asks for its own reasons, restated
   // rather than called: that predicate REFUSES the two conditions this one
   // requires, so it cannot be delegated to.
   if (!NPCEnabled()) { return false; }
   if (ParallelC()) { return false; }
   if (HasTraceBCFaces()) { return false; }
   // The flux law is the caller's on the flux-law route, and nowhere else.
   if (m_nlfi && !flux_law) { return false; }
   if (c_nlfi) { return false; }
   if (!boundary_constraint_nonlin_integs.empty()) { return false; }
   // A LIVE potential face constraint is evaluated per call, which is an
   // integrator the batched rows cannot -- unless the caller supplies its
   // stabilization through the seam, the face counterpart of the integrand
   // below; see CanBatchFaceStabilization(). Without a live one, a linear
   // constraint is what puts the face term in E, G and H.
   const bool live = c_nlfi_p || !boundary_constraint_pot_nonlin_integs.empty();
   if (live)
   {
      if (!face_stabilization || !CanBatchFaceStabilization()) { return false; }
   }
   else if (!c_bfi_p) { return false; }

   // **The two this route exists for.** A genuinely nonlinear potential mass,
   // which is the caller's integrand, and LocalOpType::PotNL, which is the
   // mode that leaves it as the only nonlinearity. A bilinear slot belongs on
   // the LINEAR route, which assembles it once and is strictly better.
   if (!m_nlfi_p || HDGIntegratorIsLinear(m_nlfi_p)) { return false; }
   // PotNL implies this, and it is what makes the flux row expressible: a
   // nonlinear flux mass would have to be evaluated too and there is no
   // second integrand. On the flux-law route the law is that integrand, and
   // a nonlinear flux mass beside it would still be a third.
   if (m_nlfi_u) { return false; }
   if (!flux_law)
   {
      if (lop_type != LocalOpType::PotNL) { return false; }
   }
   else
   {
      // FullNL, its flux nonlinearity ONE mixed conduction integrator of one
      // equation on a scalar-valued flux space of vdim = dim: the shape
      // HDGFluxLawQuadrature() contracts, and the layout of its blocks.
      if (lop_type != LocalOpType::FullNL) { return false; }
      auto *mc = dynamic_cast<MixedConductionNLFIntegrator*>(m_nlfi);
      if (!mc) { return false; }
      const MixedFluxFunction &fun = mc->GetFluxFunction();
      Mesh *fm = fes.GetMesh();
      if (!fm || fes.GetNE() == 0) { return false; }
      const int sdim = fm->SpaceDimension();
      if (fun.num_equations != 1 || fun.dim != sdim || sdim > 3)
      { return false; }
      if (fes.GetVDim() != sdim) { return false; }
      const FiniteElement &fu0 = *fes.GetFE(0);
      if (fu0.GetRangeType() != FiniteElement::SCALAR
          || fu0.GetMapType() != FiniteElement::VALUE) { return false; }
      // One rule for the mesh: one geometry and dof count (asked below of
      // the potential, here of the flux), and nodes of one order.
      const FiniteElementSpace *nfes = fm->GetNodalFESpace();
      if (nfes && nfes->IsVariableOrder()) { return false; }
      for (int e = 1; e < fes.GetNE(); e++)
      {
         if (fes.GetFE(e)->GetDof() != fu0.GetDof()
             || fes.GetFE(e)->GetOrder() != fu0.GetOrder()) { return false; }
      }
   }

   // The rule is the integrator's and this does not choose one; see the
   // doxygen. An integrator that leaves it null picks per element from the
   // element, which a single mesh-wide table cannot reproduce.
   if (!HDGNLFIntegratorRule(m_nlfi_p)) { return false; }

   const int NE = fes.GetNE();
   if (NE <= 0) { return false; }
   const int na = UniformBlockSize(Af_f_offsets, NE);
   const int nd = UniformBlockSize(Df_f_offsets, NE);
   if (na <= 0 || nd <= 0) { return false; }

   // PotNL backs BOTH of these up before it claims the live arrays -- see the
   // doxygen, it is the fact the route rests on -- so this is a check that
   // Finalize() ran and not a hope. **D may be empty beside a live face
   // constraint**: there is then no linear potential content at all (meq's
   // configuration -- a source on the nonlinear slot and the face term live),
   // PotNL backs nothing up, and the rows skip the term on the same flag the
   // element loop does.
   // The flux-law route may have no linear flux mass at all: the law is
   // then the whole of it, which is meq's anisotropic configuration.
   if (A_empty && !flux_law) { return false; }
   if (D_empty && !live) { return false; }
   if (!A_empty && Af_lin_data.Size() != Af_offsets.Last()) { return false; }
   if (flux_law)
   {
      // The blocks the gradient assigns, laid out as the kernel indexes
      // them; see FluxLawGradientPrepare().
      if (na != fes.GetFE(0)->GetDof() * fes.GetVDim()) { return false; }
      if (Af_offsets.Last() != na*na*NE) { return false; }
      if (Bf_offsets.Last() != na*nd*NE) { return false; }
   }
   if (!D_empty && Df_lin_data.Size() != Df_offsets.Last()) { return false; }
   if (Bf_data.Size() != Bf_offsets.Last()) { return false; }

   // One element geometry and one potential dof count, so one shape table
   // serves the mesh -- HDGElementMassCanBatch()'s condition, asked here of
   // the potential space.
   Mesh *mesh = fes_p.GetMesh();
   if (!mesh) { return false; }
   const Geometry::Type g = mesh->GetElementBaseGeometry(0);
   const int nd0 = fes_p.GetFE(0)->GetDof();
   if (fes_p.GetVDim() != 1) { return false; }
   if (nd0 * fes_p.GetVDim() != nd) { return false; }
   for (int e = 1; e < NE; e++)
   {
      if (mesh->GetElementBaseGeometry(e) != g) { return false; }
      if (fes_p.GetFE(e)->GetDof() != nd0) { return false; }
   }

   BuildElementDofMaps();
   if (el_c_dofs.Size() == 0) { return false; }
   return true;
}

/** @brief Build (once) the mesh-wide shape table and the per-point physical
    coordinate and weight that both caller-integrand routes evaluate against,
    and report the rule's size.

    Extracted from NonlinearResidualPrepare() VERBATIM when the gradient route
    arrived, because the two must quadrature identically or their outputs are
    not a residual and its own Jacobian. Having one copy is the only thing
    that makes that a fact rather than a convention. */
void MixedSystemHybridization::EnsureElementQuadratureTables(int &nq_out,
                                                             int &dim_out) const
{
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   const int NE = fes_p.GetNE();
   const int nd = rc.nd;
   Mesh *mesh = fes_p.GetMesh();
   const IntegrationRule &ir = *HDGNLFIntegratorRule(m_nlfi_p);
   const int nq = ir.GetNPoints();
   const int dim = mesh->SpaceDimension();

   // Built once. The mesh does not move inside a Newton loop, and a caller
   // whose coefficients or mesh do move drops the whole cache through
   // Reset(), exactly as for the face blocks beside these.
   if (rc.q_nq != nq || rc.q_dim != dim || rc.q_shape.Size() != nq*nd)
   {
      rc.q_shape.SetSize(nq*nd);
      rc.q_coord.SetSize(dim*nq*NE);
      rc.q_weight.SetSize(nq*NE);
      rc.q_shape.UseDevice(true);
      rc.q_coord.UseDevice(true);
      rc.q_weight.UseDevice(true);

      rc.q_nq = nq;
      rc.q_dim = dim;


      // The REFERENCE shape, once: CalcShape() and not CalcPhysShape(),
      // because an L2 potential is map_type VALUE and the two then agree,
      // and because one table for the mesh is the whole point. A space whose
      // map_type divided by Trans.Weight() would need a table per element and
      // is refused by the vdim and dof-count conditions above being asked of
      // fes_p rather than of a general space.
      // Built on the device (HDGRuleShapes()).
      HDGRuleShapes(*fes_p.GetFE(0), ir, &rc.q_shape);

      // The points and weights in a kernel where the mesh admits it, from the
      // elements' point matrices: on the host the same bits as the loop
      // below, which was all of it until meq's profile found the loop (0.3 s
      // of one core on a DIII-D level-3 mesh, most of it EvalWeight()).
      if (HDGElementPointsOnDevice(*mesh))
      {
         HDGElementPointsAndWeights(*mesh, ir, rc.q_coord, rc.q_weight);
      }
      else
      {
         real_t *d_x = rc.q_coord.HostWrite();
         real_t *d_w = rc.q_weight.HostWrite();
         Vector xq(dim);
         for (int e = 0; e < NE; e++)
         {
            ElementTransformation *Tr = mesh->GetElementTransformation(e);
            for (int q = 0; q < nq; q++)
            {
               const IntegrationPoint &ip = ir.IntPoint(q);
               Tr->SetIntPoint(&ip);
               Tr->Transform(ip, xq);
               for (int d = 0; d < dim; d++)
               { d_x[d + dim*(q + nq*e)] = xq(d); }
               d_w[q + nq*e] = ip.weight * Tr->Weight();
            }
         }
      }
   }

   nq_out = nq;
   dim_out = dim;
}


bool MixedSystemHybridization::NonlinearResidualPrepare(
   const Vector &x, const Vector &bu, const Vector &bp,
   HDGNLResidualWork &w) const
{
   return NonlinearResidualPrepare(x, bu, bp, w, false);
}

bool MixedSystemHybridization::NonlinearResidualPrepare(
   const Vector &x, const Vector &bu, const Vector &bp,
   HDGNLResidualWork &w, bool face_stabilization) const
{
   if (!CanBatchNonlinearResidual(face_stabilization)) { return false; }
   // `false`: the caller's integrand supplies the potential slot's term, so
   // the frozen cache must NOT also supply it.
   if (!ResidualRowsBatched(x, bu, bp, false)) { return false; }

   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   const int NE = fes_p.GetNE();
   const int nd = rc.nd;
   int nq = 0, dim = 0;
   EnsureElementQuadratureTables(nq, dim);

   w.NE = NE;
   w.nd = nd;
   w.nq = nq;
   w.dim = dim;
   w.shape = rc.q_shape.Read();
   w.coord = rc.q_coord.Read();
   w.weight = rc.q_weight.Read();
   w.p = rc.p_all.Read();
   w.rp = rc.rp_all.ReadWrite();
   return true;
}

/** @brief The scatter, shared by both batched residual routes.

    The field rows are disjoint per element -- an L2 element owns its dofs --
    so they need no accumulation and no atomic; the trace row is the one that
    collides, and see HDGScatterTraceRows().

    **@a y IS ZEROED HERE, and it was not until this routine had a second
    caller.** HDGScatterTraceRows() ACCUMULATES, an interior trace dof taking
    a contribution from each of its two elements, so the destination has to
    start at zero -- and it always did, because MultNL() opens with `y = 0.0`
    and LinearResidualBatched() is called from inside it. The dependency was
    invisible for exactly as long as there was one caller.

    **What it cost to find is worth writing down.** The second caller reaches
    this without going through MultNL() at all, and the symptom was a trace
    row that was EXACT at order 1 and wrong on every interior face at order 2
    -- because the order-1 output vector happened to come back from a fresh
    allocation that was already zero. Everything up to the scatter was
    identical between the two routes and measured so: the gathered face
    blocks agree to ten digits, and `|u|`, `|p|`, `|x|`, `|ru|` and `|y_all|`
    are equal digit for digit. Only the destination differed, and only in
    what was in it beforehand. */
void MixedSystemHybridization::NonlinearResidualFinish(BlockVector &r_local,
                                                       Vector &y,
                                                       bool fold_trace_rhs) const
{
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   const int NE = fes.GetNE();
   const bool pairs = rc.pairs;
   rc.pairs = false;
   rc.trace_rhs_folded = false;
   // The potential row's later terms into its pair, one rounding.
   if (pairs) { HDGFoldPairs(rc.rp_hi, rc.rp_lo, rc.rp_all); }

   r_local.GetBlock(0).UseDevice(true);
   r_local.GetBlock(1).UseDevice(true);
   // Zeroed ON THE DEVICE, through the blocks, before the scatter. The zero
   // NPCResidualStart() gave @a r_local is a whole-vector operation, so it
   // reached the parent's flags and not the blocks', and SetSubVector()
   // opens its destination with ReadWrite(): each block's host page went UP
   // only for the kernel to overwrite it (meq: a flux and a potential block
   // per residual, 18.6 MB per run). A block's own `= 0.` is a Write() on the
   // alias plus a fill kernel, so nothing moves, and a dof the map did not
   // name keeps the zero it had. The SyncAliasMemory() below still brings
   // the blocks DOWN when the parent is host-valid, which it is whenever
   // NPCResidualStart() zeroed it on the host (r.UseDevice() false): the
   // residual lands where that zero put it. Moving it is NPCResidualStart()'s
   // question and not this routine's, because the element-loop route
   // accumulates into the same blocks on the host.
   r_local.GetBlock(0) = 0.;
   r_local.GetBlock(1) = 0.;
   r_local.GetBlock(0).SetSubVector(el_u_dofs, rc.ru_all);
   r_local.GetBlock(1).SetSubVector(el_p_dofs, rc.rp_all);
   r_local.GetBlock(0).SyncAliasMemory(r_local);
   r_local.GetBlock(1).SyncAliasMemory(r_local);

   y.UseDevice(true);
   if (pairs)
   {
      // The inverse of el_c_dofs, built once: dof t's slots in increasing
      // order, so that the compensated sum is taken in one fixed order.
      const int nt = y.Size(), ns = el_c_dofs.Size();
      if (rc.tr_ptr.Size() != nt + 1 || rc.tr_slot.Size() != ns)
      {
         const int *m = el_c_dofs.HostRead();
         rc.tr_ptr.SetSize(nt + 1);
         rc.tr_ptr = 0;
         for (int k = 0; k < ns; k++)
         {
            MFEM_ASSERT(m[k] >= 0 && m[k] < nt, "trace map out of range");
            rc.tr_ptr[m[k] + 1]++;
         }
         rc.tr_ptr.PartialSum();
         rc.tr_slot.SetSize(ns);
         Array<int> next(nt);
         for (int t = 0; t < nt; t++) { next[t] = rc.tr_ptr[t]; }
         for (int k = 0; k < ns; k++) { rc.tr_slot[next[m[k]]++] = k; }
      }
      // The skeleton load joins the sum when the caller will not subtract it
      // afterwards (NPCResidualFinish(), told through trace_rhs_folded): the
      // trace row cancels against it as the field rows cancel internally.
      const bool fold = fold_trace_rhs && trace_rhs && !TraceProlongation()
                        && trace_rhs->Size() == y.Size();
      HDGCompensatedTraceScatter(rc.y_hi, rc.y_lo, rc.y_all, rc.tr_ptr,
                                 rc.tr_slot, fold ? trace_rhs : nullptr, y);
      rc.trace_rhs_folded = fold;
      return;
   }
   y = 0.0;
   HDGScatterTraceRows(const_cast<Vector&>(rc.y_all), el_c_dofs, rc.nf, rc.nc,
                       NE, y);
}

bool MixedSystemHybridization::CanCompensateElementLoop() const
{
   // CanBatchNLRoute()'s structure, restated for a route whose integrand is
   // the integrators: no rule condition, no geometry condition, and the live
   // face constraint taken as the element loop takes it, not through a seam.
   if (!NPCEnabled()) { return false; }
   if (ParallelC()) { return false; }
   if (HasTraceBCFaces()) { return false; }
   if (lop_type != LocalOpType::PotNL) { return false; }
   // A flux nonlinearity would have to join the flux row, which
   // HDGCompensatedRows() rounds at once; not built.
   if (m_nlfi || m_nlfi_u || c_nlfi) { return false; }
   if (!boundary_constraint_nonlin_integs.empty()) { return false; }
   // The element loop reaches the boundary potential integrators only beside
   // c_nlfi_p (AddMultDE(), and the trace row's `c_nlfi_p || c_nlfi`), so
   // that is what "live" is here.
   const bool live = (c_nlfi_p != nullptr);
   if (live)
   {
      // No frozen half beside the live one: EnsureResidualCache() gathers E,
      // G and H only for a linear constraint, and a live one rewrites E_data
      // at every gradient. CanBatchFaceStabilization() refuses the same.
      if (c_bfi_p || E_lin_data.Size()) { return false; }
   }
   else
   {
      if (!c_bfi_p) { return false; }
      if (!boundary_constraint_pot_nonlin_integs.empty()) { return false; }
   }
   // The face loop below visits each face once, as itself.
   if (HasNCMasterFaces()) { return false; }

   const int NE = fes.GetNE();
   if (NE <= 0) { return false; }
   const int na = UniformBlockSize(Af_f_offsets, NE);
   const int nd = UniformBlockSize(Df_f_offsets, NE);
   if (na <= 0 || nd <= 0) { return false; }
   // What ResidualRowsBatched() reads; PotNL backs A and D up in Finalize().
   if (A_empty || Af_lin_data.Size() != Af_offsets.Last()) { return false; }
   if (D_empty && !live) { return false; }
   if (!D_empty && Df_lin_data.Size() != Df_offsets.Last()) { return false; }
   if (Bf_data.Size() != Bf_offsets.Last()) { return false; }

   BuildElementDofMaps();
   if (el_c_dofs.Size() == 0) { return false; }
   // The face block offsets the element maps index; with no linear
   // constraint nothing has built them before the first gradient. As
   // CanBatchFaceStabilization() does, and for the trap's reason: a new
   // route builds what it reads.
   if (live)
   {
      if (!E_data.Size() || !G_data.Size()) { AllocEG(); }
      if (!H_data.Size()) { AllocH(); }
   }
   return EnsureResidualCache(na, nd);
}

bool MixedSystemHybridization::CompensatedElementResidual(
   const Vector &x, const Vector &bu, const Vector &bp, BlockVector &r_local,
   Vector &y, bool threaded) const
{
   if (!CanCompensateElementLoop()) { return false; }
   MFEM_ASSERT(compensated_residual, "the compensated route without the switch");
   // `false`: the integrator supplies the potential slot's term below, so
   // the frozen cache must not also supply it.
   if (!ResidualRowsBatched(x, bu, bp, false)) { return false; }

   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   MFEM_VERIFY(rc.pairs, "the compensated rows were not formed");
   Mesh *mesh = fes.GetMesh();
   const int NE = fes.GetNE();
   const int nd = rc.nd, nf = rc.nf, nc = rc.nc, T = nf * nc;
   const bool live = (c_nlfi_p != nullptr);
   if (live && f_2_b.Size() == 0) { f_2_b = mesh->GetFaceToBdrElMap(); }

   // The rows' LATER terms, which NonlinearResidualFinish() folds into the
   // pairs before their one rounding: rp_all per potential row, y_all per
   // (element, face) trace slot. Both arrive zeroed from the rows above, and
   // every element writes only its own, so the loop needs no colouring.
   const real_t *hp = rc.p_all.HostRead();
   const real_t *hx = rc.x_all.HostRead();
   real_t *hrp = rc.rp_all.HostReadWrite();
   real_t *hy = rc.y_all.HostReadWrite();

   const int ELEM_TRACE = NonlinearFormIntegrator::HDGFaceType::ELEM
                          | NonlinearFormIntegrator::HDGFaceType::TRACE;
   const int CONSTR_FACE = NonlinearFormIntegrator::HDGFaceType::CONSTR
                           | NonlinearFormIntegrator::HDGFaceType::FACE;

   ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
   #pragma omp parallel if (threaded)
#endif
   {
      TransWorkspace ws;
      Array<int> faces;
      Vector v;
#ifdef MFEM_USE_OPENMP
      #pragma omp for schedule(dynamic)
#endif
      for (int e = 0; e < NE; e++)
      {
         if (trap.Raised()) { continue; }
         try
         {
            const FiniteElement &fe_p = *fes_p.GetFE(e);
            const Vector p_l(const_cast<real_t*>(hp + nd * e), nd);
            real_t *rpe = hrp + nd * e;
            auto add_p = [&]()
            {
               MFEM_ASSERT(v.Size() == nd, "a potential row of another size");
               for (int k = 0; k < nd; k++) { rpe[k] += v(k); }
            };

            // The potential mass slot, as AddMultDE() evaluates it.
            if (m_nlfi_p)
            {
               mesh->GetElementTransformation(e, &ws.elem);
               m_nlfi_p->AssembleElementVector(fe_p, ws.elem, p_l, v);
               add_p();
            }
            if (!live) { continue; }

            // The live face constraint: its element side onto the potential
            // row (AddMultDE()), its constraint side onto this element's
            // trace slot (MultNL()'s trace row), each with the loop's type.
            GetElementFaces(e, faces);
            MFEM_ASSERT(faces.Size() == nf, "a face count the map does not hold");
            for (int f = 0; f < nf; f++)
            {
               const int face = faces[f];
               const Vector x_f(const_cast<real_t*>(hx + T * e + nc * f), nc);
               real_t *ye = hy + T * e + nc * f;
               auto add_y = [&]()
               {
                  if (v.Size() == 0) { return; }
                  MFEM_ASSERT(v.Size() == nc, "a trace row of another size");
                  for (int j = 0; j < nc; j++) { ye[j] += v(j); }
               };
               FaceElementTransformations *FTr = GetFaceTransformation(face, ws);
               const FiniteElement &tr_fe = *c_fes.GetFaceElement(face);
               if (FTr->Elem2No >= 0)
               {
                  const int side = (FTr->Elem1No != e) ? 1 : 0;
                  v.SetSize(0);
                  c_nlfi_p->AssembleHDGFaceVector(ELEM_TRACE | side, tr_fe,
                                                  fe_p, *FTr, x_f, p_l, v);
                  add_p();
                  v.SetSize(0);
                  c_nlfi_p->AssembleHDGFaceVector(CONSTR_FACE | side, tr_fe,
                                                  fe_p, *FTr, x_f, p_l, v);
                  add_y();
               }
               else
               {
                  const int bdr_attr = mesh->GetBdrAttribute(f_2_b[face]);
                  for (size_t i = 0;
                       i < boundary_constraint_pot_nonlin_integs.size(); i++)
                  {
                     const Array<int> *mk =
                        boundary_constraint_pot_nonlin_integs_marker[i];
                     if (mk && (*mk)[bdr_attr-1] == 0) { continue; }
                     NonlinearFormIntegrator *bi =
                        boundary_constraint_pot_nonlin_integs[i];
                     v.SetSize(0);
                     bi->AssembleHDGFaceVector(ELEM_TRACE, tr_fe, fe_p, *FTr,
                                               x_f, p_l, v);
                     add_p();
                     v.SetSize(0);
                     bi->AssembleHDGFaceVector(CONSTR_FACE, tr_fe, fe_p, *FTr,
                                               x_f, p_l, v);
                     add_y();
                  }
               }
            }
         }
         catch (...) { trap.Capture(); }
      }
   }
   trap.Rethrow();

   // MultNL()'s AtFields mode is the only caller and NPCResidualFinish()
   // follows it, as for LinearResidualBatched().
   NonlinearResidualFinish(r_local, y, true);
   return true;
}

bool MixedSystemHybridization::CanBatchNonlinearGradient(
   bool face_stabilization) const
{
   // DELEGATED rather than restated, which is the opposite of what
   // CanBatchNonlinearResidual() does to CanBatchLinearResidual() and for the
   // opposite reason: there the two predicates genuinely disagree -- one
   // refuses the conditions the other requires -- while here the residual and
   // its own Jacobian must be taken on the SAME configuration or they are not
   // a pair. A gradient that batched where the residual did not would be a
   // Jacobian of something else.
   //
   // It is therefore conservative in one known way, and deliberately: the
   // residual predicate asks for Bf_data and Af_lin_data to be sized, which
   // this route never reads, so a configuration could in principle batch its
   // gradient and not its residual. Nobody wants that half, and widening a
   // predicate is how the two drift apart.
   if (!CanBatchNonlinearResidual(face_stabilization)) { return false; }

   // D is the destination. ReducedGradient() allocates it on entry and this
   // runs BEFORE that, so allocate on the same rule rather than refusing a
   // first linearisation.
   if (!Df_data.Size()) { AllocD(); }
   if (Df_data.Size() != Df_offsets.Last()) { return false; }
   return true;
}

bool MixedSystemHybridization::NonlinearGradientPrepare(
   HDGNLResidualWork &w) const
{
   return NonlinearGradientPrepare(w, false);
}

bool MixedSystemHybridization::NonlinearGradientPrepare(
   HDGNLResidualWork &w, bool face_stabilization) const
{
   if (!CanBatchNonlinearGradient(face_stabilization)) { return false; }

   const int NE = fes_p.GetNE();
   const int na = UniformBlockSize(Af_f_offsets, NE);
   const int nd = UniformBlockSize(Df_f_offsets, NE);
   if (!EnsureResidualCache(na, nd)) { return false; }
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);

   // The gather, and the ONE place this differs from the residual's: it reads
   // @a mixed_system_p and nothing else. MultNlMode::GradAtFields linearises at the
   // Newton state rather than at fields produced from the trace -- that is
   // what the mode means -- so the state member IS the linearisation point,
   // and there is no b, no bu and no bp to take part.
   rc.p_all.SetSize(nd*NE);
   rc.p_all.UseDevice(true);
   mixed_system_p.GetSubVector(el_p_dofs, rc.p_all);

   int nq = 0, dim = 0;
   EnsureElementQuadratureTables(nq, dim);

   w.NE = NE;
   w.nd = nd;
   w.nq = nq;
   w.dim = dim;
   w.shape = rc.q_shape.Read();
   w.coord = rc.q_coord.Read();
   w.weight = rc.q_weight.Read();
   w.p = rc.p_all.Read();
   /* The kernel indexes element e's block at `nd*nd*e`, which is
      `Df_offsets[e]` exactly WHEN the blocks are uniform -- Init() builds
      that array as a running sum of `d_size*d_size`. CanBatchNonlinearGradient()
      has already required uniformity through UniformBlockSize(), so this
      cannot fire; it is here because the kernel does the arithmetic itself
      rather than reading the offsets, and a silent layout change there would
      write one element's Jacobian over another's. */
   MFEM_ASSERT(Df_offsets.Last() == nd*nd*NE,
               "D is laid out " << Df_offsets.Last() << " long against the "
               << nd*nd*NE << " the kernel's indexing assumes");
   // Write(), not ReadWrite(): the kernel ASSIGNS every element's block, so
   // the previous linearisation need not be faulted in from the device.
   w.gD = Df_data.Write();
   return true;
}

/** @brief Add the linear part of D, which the kernel deliberately does not.

    This is ConstructGrad()'s

        if (!ad_done && !D_empty && lop_type != FluxNL) { D += D_lin; }

    with the loop taken off it. Both operands are laid out by @a Df_offsets
    and both are the whole array, so the per-element DenseMatrix views the
    element loop needs are not needed here and this is one vector add.

    The LocalOpType is not re-tested: CanBatchNonlinearGradient() requires
    `lop_type == PotNL` outright. @a D_empty is, because beside a LIVE face
    constraint taken through the caller's seam there may be no linear
    potential content at all (CanBatchNonlinearResidual()), and then there is
    nothing to add -- which is ConstructGrad()'s `!D_empty` test too. */
void MixedSystemHybridization::NonlinearGradientFinish() const
{
   // Nothing linear to add beside a live face constraint with no linear
   // content; see CanBatchNonlinearResidual().
   if (D_empty) { return; }
   MFEM_ASSERT(Df_lin_data.Size() == Df_data.Size(),
               "The linear D is sized " << Df_lin_data.Size()
               << " against D's " << Df_data.Size());
   Df_data += Df_lin_data;
}

// ---------------------------------------------------------------------------
// The caller's flux law (LocalOpType::FullNL). See CanBatchFluxLaw().

void MixedSystemHybridization::EnsureFluxLawTables(int &nq_out) const
{
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   auto *mc = dynamic_cast<MixedConductionNLFIntegrator*>(m_nlfi);
   MFEM_ASSERT(mc, "the flux-law route needs a MixedConductionNLFIntegrator");
   Mesh *mesh = fes.GetMesh();
   const int NE = fes.GetNE();
   const FiniteElement &fe_u = *fes.GetFE(0);
   const FiniteElement &fe_p = *fes_p.GetFE(0);
   ElementTransformation *Tr0 = mesh->GetElementTransformation(0);
   // The integrator's own rule, through its own accessor, so the law is
   // asked where AssembleElementVector() and AssembleElementGrad() ask it.
   const IntegrationRule &ir = mc->GetElementIntRule(fe_u, *Tr0);
   const int nq = ir.GetNPoints();
   const int nu = fe_u.GetDof(), nd = fe_p.GetDof();
   const int dim = mesh->SpaceDimension();
   if (rc.fl_nq != nq || rc.fl_shape_u.Size() != nq*nu
       || rc.fl_shape_p.Size() != nq*nd)
   {
      rc.fl_shape_u.SetSize(nq*nu);
      rc.fl_shape_p.SetSize(nq*nd);
      rc.fl_coord.SetSize(dim*nq*NE);
      rc.fl_weight.SetSize(nq*NE);
      for (Vector *v :
           {
              &rc.fl_shape_u, &rc.fl_shape_p, &rc.fl_coord,
              &rc.fl_weight
           })
      { v->UseDevice(true); }
      // CalcShape(), as the integrator calls it for a scalar-valued flux
      // and the potential; both are VALUE-mapped, so one table each.
      // Built on the device (HDGRuleShapes()).
      HDGRuleShapes(fe_u, ir, &rc.fl_shape_u);
      HDGRuleShapes(fe_p, ir, &rc.fl_shape_p);
      // The points and weights as EnsureElementQuadratureTables() takes
      // them.
      if (HDGElementPointsOnDevice(*mesh))
      {
         HDGElementPointsAndWeights(*mesh, ir, rc.fl_coord, rc.fl_weight);
      }
      else
      {
         real_t *d_x = rc.fl_coord.HostWrite();
         real_t *d_w = rc.fl_weight.HostWrite();
         Vector xq(dim);
         for (int e = 0; e < NE; e++)
         {
            ElementTransformation *Tr = mesh->GetElementTransformation(e);
            for (int q = 0; q < nq; q++)
            {
               const IntegrationPoint &ip = ir.IntPoint(q);
               Tr->SetIntPoint(&ip);
               Tr->Transform(ip, xq);
               for (int d = 0; d < dim; d++)
               { d_x[d + dim*(q + nq*e)] = xq(d); }
               d_w[q + nq*e] = ip.weight * Tr->Weight();
            }
         }
      }
      rc.fl_nq = nq;
   }
   nq_out = nq;
}

void MixedSystemHybridization::FluxLawWork(HDGFluxLawWork &lw) const
{
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   int nq = 0;
   EnsureFluxLawTables(nq);
   lw.NE = fes.GetNE();
   lw.dim = fes.GetMesh()->SpaceDimension();
   lw.nu = fes.GetFE(0)->GetDof();
   lw.na = rc.na;
   lw.nd = rc.nd;
   lw.nq = nq;
   MFEM_ASSERT(lw.na == lw.nu * lw.dim, "flux block " << lw.na << " is not "
               << lw.nu << " x " << lw.dim);
   lw.shape_u = rc.fl_shape_u.Read();
   lw.shape_p = rc.fl_shape_p.Read();
   lw.coord = rc.fl_coord.Read();
   lw.weight = rc.fl_weight.Read();
   lw.u = rc.u_all.Read();
   lw.p = rc.p_all.Read();
}

bool MixedSystemHybridization::FluxLawResidualPrepare(
   const Vector &x, const Vector &bu, const Vector &bp, HDGNLResidualWork &w,
   HDGFluxLawWork &lw, bool face_stabilization) const
{
   if (!CanBatchFluxLaw(face_stabilization)) { return false; }
   // The rows, with no linear flux mass where there is none (the law is
   // then the flux row's whole mass term) and the integrand's slot left to
   // the caller; see ResidualRowsBatched().
   if (!ResidualRowsBatched(x, bu, bp, false)) { return false; }

   // NonlinearResidualPrepare()'s tail: the potential integrand's tables.
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   int nq = 0, dim = 0;
   EnsureElementQuadratureTables(nq, dim);
   w.NE = fes_p.GetNE();
   w.nd = rc.nd;
   w.nq = nq;
   w.dim = dim;
   w.shape = rc.q_shape.Read();
   w.coord = rc.q_coord.Read();
   w.weight = rc.q_weight.Read();
   w.p = rc.p_all.Read();
   w.rp = rc.rp_all.ReadWrite();

   // The law's: at the fields the rows gathered, into the flux row. Under
   // SetCompensatedResidual() that row is already rounded, and the law's
   // sum joins it plainly, as the integrand's joins the potential row's
   // pair.
   FluxLawWork(lw);
   lw.ru = rc.ru_all.ReadWrite();
   lw.gA = nullptr;
   lw.gB = nullptr;
   return true;
}

bool MixedSystemHybridization::FluxLawGradientPrepare(
   HDGNLResidualWork &w, HDGFluxLawWork &lw, bool face_stabilization) const
{
   if (!CanBatchFluxLaw(face_stabilization)) { return false; }
   // D is the integrand's destination, as in CanBatchNonlinearGradient().
   if (!Df_data.Size()) { AllocD(); }
   if (Df_data.Size() != Df_offsets.Last()) { return false; }

   const int NE = fes_p.GetNE();
   const int na = UniformBlockSize(Af_f_offsets, NE);
   const int nd = UniformBlockSize(Df_f_offsets, NE);
   if (!EnsureResidualCache(na, nd)) { return false; }
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);

   // The linearisation point is the Newton state, as in
   // NonlinearGradientPrepare(); the law reads the flux too.
   rc.p_all.SetSize(nd*NE);
   rc.p_all.UseDevice(true);
   mixed_system_p.GetSubVector(el_p_dofs, rc.p_all);
   rc.u_all.SetSize(na*NE);
   rc.u_all.UseDevice(true);
   mixed_system_u.GetSubVector(el_u_dofs, rc.u_all);

   int nq = 0, dim = 0;
   EnsureElementQuadratureTables(nq, dim);
   w.NE = NE;
   w.nd = nd;
   w.nq = nq;
   w.dim = dim;
   w.shape = rc.q_shape.Read();
   w.coord = rc.q_coord.Read();
   w.weight = rc.q_weight.Read();
   w.p = rc.p_all.Read();
   MFEM_ASSERT(Df_offsets.Last() == nd*nd*NE, "D layout");
   w.gD = Df_data.Write();

   // A and the (0,1) block, ASSIGNED as ConstructGrad() assigns grad_A and
   // grad_Aup, laid out `na*na*e` and `na*nd*e` (CanBatchFluxLaw() checked
   // the offsets). Sized here if the first linearisation finds them so; the
   // host loop sizes Bnl lazily the same way.
   if (Af_data.Size() != Af_offsets.Last())
   {
      Af_data.SetSize(Af_offsets.Last());
      Af_data = 0.;
   }
   if (Af_ipiv.Size() != Af_f_offsets.Last())
   {
      Af_ipiv.SetSize(Af_f_offsets.Last());
   }
   if (Bnl_data.Size() != Bf_offsets.Last())
   {
      Bnl_data.SetSize(Bf_offsets.Last());
      Bnl_data = 0.;
   }
   FluxLawWork(lw);
   lw.ru = nullptr;
   lw.gA = Af_data.Write();
   Bnl_data.UseDevice(true);
   lw.gB = Bnl_data.Write();
   return true;
}

/** @brief ConstructGrad()'s additions after the integrators' blocks, with
    the loop taken off: D's linear part (NonlinearGradientFinish()), a linear
    flux mass beside the law into A, and the (0,1) block marked written. */
void MixedSystemHybridization::FluxLawGradientFinish() const
{
   NonlinearGradientFinish();
   if (!A_empty)
   {
      MFEM_ASSERT(Af_lin_data.Size() == Af_data.Size(), "linear A layout");
      Vector A_v, L_v;
      A_v.NewMemoryAndSize(Af_data.GetMemory(), Af_data.Size(), false);
      L_v.NewMemoryAndSize(const_cast<Array<real_t>&>(Af_lin_data).GetMemory(),
                           Af_lin_data.Size(), false);
      A_v.UseDevice(true);
      L_v.UseDevice(true);
      A_v += L_v;
      Af_data.GetMemory().Sync(A_v.GetMemory());
      const_cast<Array<real_t>&>(Af_lin_data).GetMemory().Sync(
         L_v.GetMemory());
   }
   Bnl_empty = false;
}

// ---------------------------------------------------------------------------
// The caller's element-local term (meq's cut elements). See NPCResidual() and
// NPCGradient() with @a elements.

namespace
{

/** @brief Check a term's element list on the host: every entry in range,
    none twice (the batched add gives each listed element's block to one
    thread, and a repeat would race), and each with @a nd potential dofs. */
void HDGCheckElementTerm(const FiniteElementSpace &fes_p,
                         const Array<int> &elements, int nd)
{
   const int NE = fes_p.GetNE();
   const int *el = elements.HostRead();
   Array<bool> seen(NE);
   seen = false;
   for (int k = 0; k < elements.Size(); k++)
   {
      const int e = el[k];
      MFEM_VERIFY(e >= 0 && e < NE, "element term: element " << e
                  << " is not one of the " << NE << " local elements");
      MFEM_VERIFY(!seen[e], "element term: element " << e
                  << " is listed twice");
      seen[e] = true;
      const int nde = fes_p.GetFE(e)->GetDof() * fes_p.GetVDim();
      MFEM_VERIFY(nde == nd, "element term: element " << e << " has " << nde
                  << " potential dofs against the term's " << nd);
   }
}

/** @brief `dst[el[k]*stride + j] += src[k*stride + j]` for every listed
    element: one element's block per k. The elements are distinct, so no
    two threads write one entry. A free function and not a member: nvcc
    refuses an extended lambda inside a private member function. */
void HDGAddElementBlocks(int n, int stride, const Array<int> &el,
                         const Vector &src, Vector &dst)
{
   const int *d_el = el.Read();
   const real_t *d_src = src.Read();
   real_t *d_dst = dst.ReadWrite();
   mfem::forall(n * stride, [=] MFEM_HOST_DEVICE (int i)
   {
      const int k = i / stride, j = i - k * stride;
      d_dst[d_el[k] * stride + j] += d_src[i];
   });
}

} // anonymous namespace

void MixedSystemHybridization::AddElementTermRows(const Array<int> &elements,
                                                  const Vector &rows, bool batched,
                                                  BlockVector &r) const
{
   const int n = elements.Size();
   if (n == 0) { return; }
   const int nd = rows.Size() / n;
   MFEM_VERIFY(nd > 0 && rows.Size() == nd * n, "element term: "
               << rows.Size() << " row values for " << n << " elements");
   HDGCheckElementTerm(fes_p, elements, nd);

   if (batched)
   {
      // Into the per-element rows the kernel has just written and
      // NonlinearResidualFinish() is about to scatter: on the device, where
      // they are.
      ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
      MFEM_VERIFY(rc.nd == nd, "element term: " << nd << " rows per element"
                  << " against the batched route's " << rc.nd);
      HDGAddElementBlocks(n, nd, elements, rows, rc.rp_all);
      return;
   }

   // After the element loop, which has added each element's rows through
   // AddElementVector() on the host: the same, through the same block.
   Vector &rp = r.GetBlock(1);
   const real_t *h = rows.HostRead();
   Array<int> vdofs;
   for (int k = 0; k < n; k++)
   {
      fes_p.GetElementVDofs(elements[k], vdofs);
      const Vector v(const_cast<real_t*>(h) + k * nd, nd);
      rp.AddElementVector(vdofs, v);
   }
}

void MixedSystemHybridization::AddElementTermBlocks(const Array<int> &elements,
                                                    const Vector &blocks,
                                                    bool batched)
{
   const int n = elements.Size();
   if (n == 0) { return; }
   const int nd2 = blocks.Size() / n;
   const int nd = int(std::lround(std::sqrt(real_t(nd2))));
   MFEM_VERIFY(nd > 0 && nd * nd == nd2 && blocks.Size() == nd2 * n,
               "element term: " << blocks.Size() << " block values for "
               << n << " elements are not n square blocks");
   HDGCheckElementTerm(fes_p, elements, nd);

   if (batched)
   {
      // D as NonlinearGradientBatched() left it, the linear part added and
      // nothing factored yet; ReducedGradient() factors it next. Laid out
      // `nd*nd*e` there (NonlinearGradientPrepare()'s assertion).
      MFEM_VERIFY(Df_data.Size() == nd2 * fes_p.GetNE(), "element term: D"
                  << " is " << Df_data.Size() << " long against "
                  << nd2 * fes_p.GetNE());
      HDGAddElementBlocks(n, nd2, elements, blocks, Df_data);
      return;
   }

   // The element loop assembles D inside ReducedGradient(), so the blocks
   // join the queue that is applied there, between assembly and factoring.
   const real_t *h = blocks.HostRead();
   for (int k = 0; k < n; k++)
   {
      const DenseMatrix dD(const_cast<real_t*>(h) + k * nd2, nd, nd);
      AddNextGradientCorrection(elements[k], dD);
   }
}

// ---------------------------------------------------------------------------
// The caller's face stabilization seam. See CanBatchFaceStabilization().
//
// The kernels are free functions and not members: nvcc refuses an extended
// __host__ __device__ lambda inside a private or protected member function,
// an error a host build never sees (this file's BuildTraceHPattern() note).

namespace
{

/// u and uhat at every point of every active pair, from the element-blocked
/// potential (nd, NE) and trace (nf*nc, NE). An inactive pair reads zero.
void HDGFaceStabStateKernel(int NP, int nq, int nd, int nc, int nf,
                            const Vector &sel, const Vector &str,
                            const Array<int> &active, const Vector &p_all,
                            const Vector &x_all, Vector &u, Vector &uhat)
{
   const int T = nf * nc;
   const auto d_sel = sel.Read();
   const auto d_str = str.Read();
   const auto d_act = active.Read();
   const auto d_p = p_all.Read();
   const auto d_x = x_all.Read();
   auto d_u = u.Write();
   auto d_uh = uhat.Write();
   mfem::forall(NP * nq, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int p = idx / nq, q = idx - nq * p;
      real_t uu = 0., uh = 0.;
      if (d_act[p])
      {
         const int e = p / nf, lf = p - nf * e;
         for (int i = 0; i < nd; i++)
         { uu += d_sel[q + nq * (i + nd * p)] * d_p[nd * e + i]; }
         for (int j = 0; j < nc; j++)
         { uh += d_str[q + nq * j] * d_x[T * e + nc * lf + j]; }
      }
      d_u[idx] = uu;
      d_uh[idx] = uh;
   });
}

/** `face_w s (u - uhat)` against both test spaces, ADDED into the
    element-blocked potential row (nd, NE) and trace row (nf*nc, NE): what
    AssembleHDGFaceVector() adds per (element, face). One thread per element,
    which owns both destinations, so nothing collides. */
void HDGFaceStabResidualKernel(int NE, int nf, int nq, int nd, int nc,
                               const Vector &facew, const Vector &s,
                               const Vector &u, const Vector &uhat,
                               const Vector &sel, const Vector &str,
                               const Array<int> &active,
                               Vector &rp_all, Vector &y_all)
{
   const int T = nf * nc;
   const auto d_fw = facew.Read();
   const auto d_s = s.Read();
   const auto d_u = u.Read();
   const auto d_uh = uhat.Read();
   const auto d_sel = sel.Read();
   const auto d_str = str.Read();
   const auto d_act = active.Read();
   auto d_rp = rp_all.ReadWrite();
   auto d_y = y_all.ReadWrite();
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      for (int lf = 0; lf < nf; lf++)
      {
         const int p = nf * e + lf;
         if (!d_act[p]) { continue; }
         for (int q = 0; q < nq; q++)
         {
            const int idx = q + nq * p;
            const real_t w = d_fw[idx] * d_s[idx] * (d_u[idx] - d_uh[idx]);
            for (int i = 0; i < nd; i++)
            { d_rp[nd * e + i] += w * d_sel[q + nq * (i + nd * p)]; }
            for (int j = 0; j < nc; j++)
            { d_y[T * e + nc * lf + j] += w * d_str[q + nq * j]; }
         }
      }
   });
}

/** The face term's D, E and G: per point the weights
    `w_el = face_w (s + d1s (u - uhat))` and `w_tr = face_w (-s + d2s (u - uhat))`,
    which are AssembleHDGFaceGrad()'s, contracted exactly as
    HDGNLFaceGradScatterBatched() contracts them at neq = 1:

        D += w_el s_el s_el,  E += w_tr s_el s_tr,  G += w_el s_tr s_el.

    D is ADDED (it carries the element mass Jacobian); each active pair's own
    E and G blocks are zeroed first and then accumulated, which is
    ConstructGrad()'s `eg_written` rule for a constraint with no frozen half.
    One thread per element: D and the element's own (face, side) blocks are
    all its own, so there is no atomic. */
void HDGFaceStabGradElemKernel(int NE, int nf, int nq, int nd, int nc,
                               const Vector &facew, const Vector &s,
                               const Vector &d1s, const Vector &d2s,
                               const Vector &u, const Vector &uhat,
                               const Vector &sel, const Vector &str,
                               const Array<int> &active,
                               const Array<int> &Eo, const Array<int> &Go,
                               Vector &Df, Vector &E, Vector &G)
{
   const auto d_fw = facew.Read();
   const auto d_s = s.Read();
   const auto d_d1 = d1s.Read();
   const auto d_d2 = d2s.Read();
   const auto d_u = u.Read();
   const auto d_uh = uhat.Read();
   const auto d_sel = sel.Read();
   const auto d_str = str.Read();
   const auto d_act = active.Read();
   const auto d_Eo = Eo.Read();
   const auto d_Go = Go.Read();
   auto d_D = Df.ReadWrite();
   auto d_E = E.ReadWrite();
   auto d_G = G.ReadWrite();
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      real_t *D_e = d_D + nd * nd * e;
      for (int lf = 0; lf < nf; lf++)
      {
         const int p = nf * e + lf;
         if (!d_act[p]) { continue; }
         real_t *E_p = d_E + d_Eo[p];
         real_t *G_p = d_G + d_Go[p];
         for (int k = 0; k < nd * nc; k++) { E_p[k] = 0.; G_p[k] = 0.; }
         for (int q = 0; q < nq; q++)
         {
            const int idx = q + nq * p;
            const real_t jump = d_u[idx] - d_uh[idx];
            const real_t wel = d_fw[idx] * ( d_s[idx] + d_d1[idx] * jump);
            const real_t wtr = d_fw[idx] * (-d_s[idx] + d_d2[idx] * jump);
            for (int i = 0; i < nd; i++)
            {
               const real_t si = d_sel[q + nq * (i + nd * p)];
               for (int j = 0; j < nd; j++)
               { D_e[i + nd * j] += wel * si * d_sel[q + nq * (j + nd * p)]; }
               for (int j = 0; j < nc; j++)
               { E_p[i + nd * j] += wtr * si * d_str[q + nq * j]; }
            }
            for (int i = 0; i < nc; i++)
            {
               const real_t ti = d_str[q + nq * i];
               for (int j = 0; j < nd; j++)
               { G_p[i + nc * j] += wel * ti * d_sel[q + nq * (j + nd * p)]; }
            }
         }
      }
   });
}

/** The face term's H, `H += w_tr s_tr s_tr`, ADDED onto what ReducedGradient()
    left there. One thread per FACE, its pairs in ascending element order --
    the order the element loop reaches them in -- so the sum does not depend
    on which side finishes first. */
void HDGFaceStabGradHKernel(int nh, int nq, int nc, const Vector &facew,
                            const Vector &s, const Vector &d2s,
                            const Vector &u, const Vector &uhat,
                            const Vector &str, const Array<int> &hpairs,
                            const Array<int> &Ho, Vector &H)
{
   const auto d_fw = facew.Read();
   const auto d_s = s.Read();
   const auto d_d2 = d2s.Read();
   const auto d_u = u.Read();
   const auto d_uh = uhat.Read();
   const auto d_str = str.Read();
   const auto d_hp = hpairs.Read();
   const auto d_Ho = Ho.Read();
   auto d_H = H.ReadWrite();
   mfem::forall(nh, [=] MFEM_HOST_DEVICE (int k)
   {
      for (int side = 0; side < 2; side++)
      {
         const int p = d_hp[2 * k + side];
         if (p < 0) { continue; }
         real_t *H_f = d_H + d_Ho[p];
         for (int q = 0; q < nq; q++)
         {
            const int idx = q + nq * p;
            const real_t jump = d_u[idx] - d_uh[idx];
            const real_t wtr = d_fw[idx] * (-d_s[idx] + d_d2[idx] * jump);
            for (int i = 0; i < nc; i++)
            {
               const real_t ti = wtr * d_str[q + nq * i];
               for (int j = 0; j < nc; j++)
               { H_f[i + nc * j] += ti * d_str[q + nq * j]; }
            }
         }
      }
   });
}

/** The share of a stabilization that depends on its ELEMENT's whole
    potential through one scalar tau_K per element: per point the weight
    `w_K = face_w dsK (u - uhat)`, dsK the caller's ds/dtau_K there, and per
    element the caller's gradient g_K = dtau_K/dp (nd), so that

        D += a ⊗ g_K,  a_i = sum_q w_K s_el,i     (every active pair of K)
        G += b ⊗ g_K,  b_i = sum_q w_K s_tr,i     (that pair's own block)

    the residual's `s (u - uhat)` against both test spaces, differentiated
    through tau_K. E and H do not move: tau_K does not depend on the trace.
    Run after HDGFaceStabGradElemKernel(), which zeroed and filled G; one
    thread per element, every block its own, so no atomic. */
void HDGFaceStabElementTauKernel(int NE, int nf, int nq, int nd, int nc,
                                 const Vector &facew, const Vector &dsK,
                                 const Vector &u, const Vector &uhat,
                                 const Vector &sel, const Vector &str,
                                 const Array<int> &active,
                                 const Array<int> &Go, const Vector &tau_grad,
                                 Vector &Df, Vector &G)
{
   const auto d_fw = facew.Read();
   const auto d_c = dsK.Read();
   const auto d_u = u.Read();
   const auto d_uh = uhat.Read();
   const auto d_sel = sel.Read();
   const auto d_str = str.Read();
   const auto d_act = active.Read();
   const auto d_Go = Go.Read();
   const auto d_g = tau_grad.Read();
   auto d_D = Df.ReadWrite();
   auto d_G = G.ReadWrite();
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      real_t *D_e = d_D + nd * nd * e;
      const real_t *g_e = d_g + nd * e;
      for (int lf = 0; lf < nf; lf++)
      {
         const int p = nf * e + lf;
         if (!d_act[p]) { continue; }
         real_t *G_p = d_G + d_Go[p];
         for (int i = 0; i < nd; i++)
         {
            real_t a = 0.;
            for (int q = 0; q < nq; q++)
            {
               const int idx = q + nq * p;
               a += d_fw[idx] * d_c[idx] * (d_u[idx] - d_uh[idx])
                    * d_sel[q + nq * (i + nd * p)];
            }
            for (int j = 0; j < nd; j++) { D_e[i + nd * j] += a * g_e[j]; }
         }
         for (int i = 0; i < nc; i++)
         {
            real_t b = 0.;
            for (int q = 0; q < nq; q++)
            {
               const int idx = q + nq * p;
               b += d_fw[idx] * d_c[idx] * (d_u[idx] - d_uh[idx])
                    * d_str[q + nq * i];
            }
            for (int j = 0; j < nd; j++) { G_p[i + nc * j] += b * g_e[j]; }
         }
      }
   });
}

/// The stabilization an integrator holds, when the caller will evaluate it.
const HDGDiffusionIntegrator *HDGCallerStabilized(NonlinearFormIntegrator *nlfi)
{
   auto *d = dynamic_cast<HDGDiffusionIntegrator*>(nlfi);
   if (!d) { return nullptr; }
   const HDGStabilization *st = d->GetStabilization();
   return (st && st->EvaluatedByCaller()) ? d : nullptr;
}

} // namespace

bool MixedSystemHybridization::CanBatchFaceStabilization() const
{
   if (!NPCEnabled()) { return false; }
   if (ParallelC()) { return false; }
   if (HasTraceBCFaces()) { return false; }
   if (!c_nlfi_p || c_nlfi || m_nlfi) { return false; }
   if (!boundary_constraint_nonlin_integs.empty()) { return false; }
   // No frozen half: the seam zeroes E and G and adds onto a zero H, so a
   // linear constraint beside the live one would be dropped. The classic
   // batched face kernels refuse the same combination for the same reason.
   if (c_bfi_p || E_lin_data.Size()) { return false; }
   if (HasNCMasterFaces()) { return false; }
   if (TraceProlongation()) { return false; }
   // HDGDiffusionIntegrator is scalar; a system wraps it, and the wrapper is
   // not one of these.
   if (fes_p.GetVDim() != 1 || c_fes.GetVDim() != 1) { return false; }

   Array<NonlinearFormIntegrator*> integs;
   Array<BlockNonlinearFormIntegrator*> bintegs;
   NLFaceConstraintIntegrators(integs, bintegs);
   if (bintegs.Size() != 0 || integs.Size() != 1) { return false; }
   if (!HDGCallerStabilized(integs[0])) { return false; }
   for (NonlinearFormIntegrator *b : boundary_constraint_pot_nonlin_integs)
   {
      if (!HDGCallerStabilized(b)) { return false; }
   }

   const int NE = fes.GetNE();
   if (NE <= 0) { return false; }
   const int na = UniformBlockSize(Af_f_offsets, NE);
   const int nd = UniformBlockSize(Df_f_offsets, NE);
   if (na <= 0 || nd <= 0) { return false; }
   BuildElementDofMaps();
   if (el_c_dofs.Size() == 0) { return false; }
   // The face block offsets the tables and the element maps index. With no
   // linear constraint nothing has built them before the first gradient,
   // whose ReducedGradient() would allocate exactly these, zeroed.
   if (!E_data.Size() || !G_data.Size()) { AllocEG(); }
   if (!H_data.Size()) { AllocH(); }
   if (!EnsureResidualCache(na, nd)) { return false; }
   return BuildFaceStabTables();
}

/** @brief Tabulate every (element, local face) pair's points ONCE.

    Per point it stores what the per-pair host routes compute before they
    call the stabilization -- AssembleHDGFaceGrad() and StabValue() line for
    line: the normal, negated on the second side; the velocity's normal
    component from element 1's point; `wq` from the coefficient; `face_w`;
    and `s_diff = wq (b + a) / face_w`. Plus the physical point (the side's
    own element map at its own point, which is the transformation Eval()
    receives) and the element shapes. None of it depends on the state. */
bool MixedSystemHybridization::BuildFaceStabTables(bool recon) const
{
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   ResidualCache::FaceTables &t = recon ? rc.fr : rc.fs;
   if (t.state) { return t.state > 0; }
   t.state = -1;

   Mesh *mesh = fes_p.GetMesh();
   const int NE = fes_p.GetNE();
   const int nf = rc.nf, nc = rc.nc, nd = rc.nd;
   const int dim = mesh->Dimension();
   if (mesh->SpaceDimension() != dim) { return false; }
   const int NP = NE * nf;

   Array<NonlinearFormIntegrator*> integs;
   Array<BlockNonlinearFormIntegrator*> bintegs;
   NLFaceConstraintIntegrators(integs, bintegs);
   const HDGDiffusionIntegrator *dif_int = HDGCallerStabilized(integs[0]);

   // The face-to-boundary-element map MultNL() builds on its first call;
   // this route may run before any MultNL() has.
   if (f_2_b.Size() == 0) { f_2_b = mesh->GetFaceToBdrElMap(); }

   // The reconstruction integrates on its ENRICHED trace and potential, one
   // degree up, and the integrator's one-sided rule follows their orders --
   // so the reconstruction's table is at THAT rule, the points
   // HDGFaceSideBatched() will contract at. The orders are
   // MixedSystemForm::ReconstructFluxAndPot()'s, by the same expressions: the
   // potential's collection one up, the trace's one up less one for an
   // RT-derived collection (DG_Interface is one). FrozenFaceSideBlocks()
   // checks the rule against the reconstruction's own spaces, so a drift
   // between the two is a refusal and not a contraction at the wrong points.
   std::unique_ptr<FiniteElementCollection> rich_p, rich_tr;
   if (recon)
   {
      const FiniteElementCollection *pc = fes_p.FEColl();
      const FiniteElementCollection *tc = c_fes.FEColl();
      int trs_order = tc->GetOrder() + 1;
      if (dynamic_cast<const RT_FECollection*>(tc)) { trs_order--; }
      rich_p.reset(pc->Clone(pc->GetOrder() + 1));
      rich_tr.reset(tc->Clone(trs_order));
   }

   // **On the device** when every integrator that can apply passes
   // HDGFaceStabTablesOnDevice(): the points, weights, physical points and
   // shapes then come from HDGFaceStabTablesDevice(), with one
   // transformation per (local face, orientation) slot instead of one per
   // pair, and pass 1 asks each integrator's rule ONCE (HDGOneRule() is
   // among the conditions) instead of building a transformation per pair to
   // ask it. The host loop below stays for a velocity, a matrix
   // coefficient, a coefficient only the host can evaluate (meq's
   // FunctionCoefficient radius; a GridFunctionCoefficient of the
   // coordinate field is the device one) and a geometry the device face
   // maps do not take. Device-route audit, 2026-11-20.
   bool dev = (dif_int && HDGFaceStabTablesOnDevice(*dif_int, fes_p));
   if (!recon)
   {
      for (size_t i = 0; dev && i < boundary_constraint_pot_nonlin_integs.size();
           i++)
      {
         const HDGDiffusionIntegrator *b =
            HDGCallerStabilized(boundary_constraint_pot_nonlin_integs[i]);
         dev = b && HDGFaceStabTablesOnDevice(*b, fes_p);
      }
   }
   // The rule each integrator gives, asked of its first pair when dev.
   std::map<const HDGDiffusionIntegrator*, const IntegrationRule*> rule_of;

   // Pass 1: which integrator applies to each pair, and one rule for all.
   std::vector<const HDGDiffusionIntegrator*> pdif(NP, nullptr);
   Array<int> faces;
   const IntegrationRule *ir0 = nullptr;
   Geometry::Type fgeom = Geometry::INVALID;
   for (int e = 0; e < NE; e++)
   {
      GetElementFaces(e, faces);
      if (faces.Size() != nf) { return false; }
      for (int lf = 0; lf < nf; lf++)
      {
         const int f = faces[lf];
         // Elem2No without building the transformation: the face table's.
         int fe1, fe2;
         mesh->GetFaceElements(f, &fe1, &fe2);
         FaceElementTransformations *FTr =
            dev ? nullptr : mesh->GetFaceElementTransformations(f);
         const HDGDiffusionIntegrator *d = nullptr;
         // The reconstruction's local problem applies the INTERIOR integrator
         // on every face of the element, boundary faces included, and reads
         // no boundary integrator -- MixedSystemForm::ReconstructFluxAndPot()'s
         // `c_nlfi_p->AssembleHDGFaceGrad()` per face. Its table follows it.
         if (fe2 >= 0 || recon) { d = dif_int; }
         else if (f_2_b.Size() > f && f_2_b[f] >= 0)
         {
            const int attr = mesh->GetBdrAttribute(f_2_b[f]);
            for (size_t i = 0; i < boundary_constraint_pot_nonlin_integs.size(); i++)
            {
               Array<int> *mk = boundary_constraint_pot_nonlin_integs_marker[i];
               if (mk && (*mk)[attr-1] == 0) { continue; }
               // Two on one face would need two tables; refused.
               if (d) { return false; }
               d = HDGCallerStabilized(boundary_constraint_pot_nonlin_integs[i]);
            }
         }
         if (!d) { continue; }
         const FiniteElement &tr_fe = *c_fes.GetFaceElement(f);
         const FiniteElement &el_fe = *fes_p.GetFE(e);
         if (tr_fe.GetMapType() != FiniteElement::VALUE) { return false; }
         if (tr_fe.GetDof() != nc) { return false; }
         if (fgeom == Geometry::INVALID) { fgeom = tr_fe.GetGeomType(); }
         else if (tr_fe.GetGeomType() != fgeom) { return false; }
         const IntegrationRule *ir = d->GetIntRule();
         if (!ir && dev)
         {
            auto it = rule_of.find(d);
            if (it != rule_of.end()) { ir = it->second; }
            else { FTr = mesh->GetFaceElementTransformations(f); }
         }
         if (!ir && recon)
         {
            ir = &d->GetHDGFaceIntRule(
                    *rich_tr->FiniteElementForGeometry(tr_fe.GetGeomType()),
                    *rich_p->FiniteElementForGeometry(el_fe.GetGeomType()),
                    *FTr);
         }
         else if (!ir) { ir = &d->GetHDGFaceIntRule(tr_fe, el_fe, *FTr); }
         if (dev) { rule_of[d] = ir; }
         if (!ir0) { ir0 = ir; }
         else if (ir != ir0) { return false; }
         pdif[nf * e + lf] = d;
      }
   }
   if (!ir0) { return false; }
   const int nq = ir0->GetNPoints();

   t.ir = ir0;
   t.nq = nq;
   t.dim = dim;
   t.el.SetSize(NP);
   t.face.SetSize(NP);
   t.active.SetSize(NP);
   t.Eo.SetSize(NP);
   t.Go.SetSize(NP);
   t.Ho.SetSize(NP);
   t.coord.SetSize(dim * nq * NP);
   t.facew.SetSize(nq * NP);
   t.sdiff.SetSize(nq * NP);
   t.un.SetSize(nq * NP);
   t.sel.SetSize(nq * nd * NP);
   t.str.SetSize(nq * nc);
   t.coord = 0.;
   t.facew = 0.;
   t.sdiff = 0.;
   t.un = 0.;
   t.sel = 0.;

   std::vector<std::array<int, 2>> fpairs(mesh->GetNumFaces(), {{-1, -1}});
   if (dev)
   {
      // The topology on the host (integers, the one upload), the points on
      // the device, grouped by integrator: each group's items go to their
      // own pairs of the zeroed tables.
      for (Vector *v : { &t.coord, &t.facew, &t.sdiff, &t.un, &t.sel })
      {
         v->UseDevice(true);
         *v = 0.;
      }
      std::map<const HDGDiffusionIntegrator*, std::array<Array<int>, 3>> groups;
      const FiniteElement *tr_fe0 = nullptr;
      for (int e = 0; e < NE; e++)
      {
         GetElementFaces(e, faces);
         for (int lf = 0; lf < nf; lf++)
         {
            const int p = nf * e + lf;
            const int f = faces[lf];
            t.el[p] = e;
            t.face[p] = f;
            t.active[p] = pdif[p] ? 1 : 0;
            t.Eo[p] = t.Go[p] = t.Ho[p] = 0;
            if (!pdif[p]) { continue; }
            int fe1, fe2;
            mesh->GetFaceElements(f, &fe1, &fe2);
            const int side = (fe2 >= 0 && fe1 != e) ? 1 : 0;
            t.Eo[p] = E_offsets[f] + (side ? nc * nd : 0);
            t.Go[p] = G_offsets[f] + (side ? nc * nd : 0);
            t.Ho[p] = H_offsets[f];
            std::array<int, 2> &fp = fpairs[f];
            if (fp[0] < 0) { fp[0] = p; }
            else { fp[1] = p; }
            std::array<Array<int>, 3> &g = groups[pdif[p]];
            g[0].Append(f);
            g[1].Append(side);
            g[2].Append(p);
            if (!tr_fe0) { tr_fe0 = c_fes.GetFaceElement(f); }
         }
      }
      for (auto &g : groups)
      {
         HDGFaceStabTablesDevice(*g.first, fes_p, *ir0, g.second[0],
                                 g.second[1], g.second[2], t.coord, t.facew,
                                 t.sdiff, t.sel);
      }
      // The trace shapes at the rule's points: one reference table, built
      // on the device (HDGRuleShapes()).
      HDGRuleShapes(*tr_fe0, *ir0, &t.str);
   }
   Vector nor(dim), vu(dim), nh(dim), ni(dim), shape(nd), X(dim), tsh(nc);
   DenseMatrix mq(dim);
   bool str_done = false;
   for (int e = 0; e < NE && !dev; e++)
   {
      GetElementFaces(e, faces);
      for (int lf = 0; lf < nf; lf++)
      {
         const int p = nf * e + lf;
         const int f = faces[lf];
         t.el[p] = e;
         t.face[p] = f;
         t.active[p] = pdif[p] ? 1 : 0;
         t.Eo[p] = t.Go[p] = t.Ho[p] = 0;
         const HDGDiffusionIntegrator *d = pdif[p];
         if (!d) { continue; }

         FaceElementTransformations *FTr = mesh->GetFaceElementTransformations(f);
         const int side = (FTr->Elem2No >= 0 && FTr->Elem1No != e) ? 1 : 0;
         // AssembleHDGGrad()'s offsets: the second side's blocks follow the
         // first's, at element 1's potential dof count -- nd, all being one.
         t.Eo[p] = E_offsets[f] + (side ? nc * nd : 0);
         t.Go[p] = G_offsets[f] + (side ? nc * nd : 0);
         t.Ho[p] = H_offsets[f];
         std::array<int, 2> &fp = fpairs[f];
         if (fp[0] < 0) { fp[0] = p; }
         else { fp[1] = p; }

         const FiniteElement &tr_fe = *c_fes.GetFaceElement(f);
         const FiniteElement &el_fe = *fes_p.GetFE(e);
         Coefficient *Q = d->GetCoefficient();
         MatrixCoefficient *MQ = d->GetMatrixCoefficient();
         VectorCoefficient *V = d->GetVelocity();
         for (int q = 0; q < nq; q++)
         {
            const IntegrationPoint &ip = ir0->IntPoint(q);
            FTr->SetAllIntPoints(&ip);
            const IntegrationPoint &eip1 = FTr->GetElement1IntPoint();
            const IntegrationPoint &eip = side ? FTr->GetElement2IntPoint() : eip1;
            ElementTransformation *ElTr = side ? FTr->Elem2 : FTr->Elem1;

            if (!str_done)
            {
               tr_fe.CalcShape(ip, tsh);
               for (int j = 0; j < nc; j++) { t.str[q + nq * j] = tsh(j); }
            }

            if (dim == 1) { nor(0) = 2 * eip1.x - 1.0; }
            else { CalcOrtho(FTr->Jacobian(), nor); }
            if (side) { nor.Neg(); }

            real_t un = 0.;
            if (V) { V->Eval(vu, *FTr->Elem1, eip1); un = HDGSnapNormalVelocity(vu * nor, vu, nor); }

            el_fe.CalcPhysShape(*ElTr, shape);
            real_t wn = ip.weight / ElTr->Weight();
            if (!MQ)
            {
               if (Q) { wn *= Q->Eval(*ElTr, eip); }
               ni.Set(wn, nor);
            }
            else
            {
               nh.Set(wn, nor);
               MQ->Eval(mq, *ElTr, eip);
               mq.MultTranspose(nh, ni);
            }
            const real_t wq = ni * nor;
            const real_t un_raw = un;
            real_t a, b;
            if (un != 0.)
            {
               un /= fabs(un);
               a = 0.5 * d->GetAlpha() * un;
               b = d->GetBeta() * fabs(un);
            }
            else { a = 0.; b = d->GetBeta(); }
            const real_t face_w = ip.weight * nor.Norml2();

            const int idx = q + nq * p;
            t.facew[idx] = face_w;
            t.sdiff[idx] = (face_w != 0.) ? wq * (b + a) / face_w : 0.;
            t.un[idx] = un_raw;
            ElTr->Transform(eip, X);
            for (int k = 0; k < dim; k++) { t.coord[k + dim * idx] = X(k); }
            for (int i = 0; i < nd; i++)
            { t.sel[q + nq * (i + nd * p)] = shape(i); }
         }
         str_done = true;
      }
   }

   int n_hf = 0;
   for (const auto &fp : fpairs) { if (fp[0] >= 0) { n_hf++; } }
   t.hface_pairs.SetSize(2 * n_hf);
   n_hf = 0;
   for (const auto &fp : fpairs)
   {
      if (fp[0] < 0) { continue; }
      t.hface_pairs[2 * n_hf] = fp[0];
      t.hface_pairs[2 * n_hf + 1] = fp[1];
      n_hf++;
   }

   for (Array<int> *a :
        {
           &t.el, &t.face, &t.active, &t.Eo,
           &t.Go, &t.Ho, &t.hface_pairs
        })
   { a->UseDevice(true); }
   for (Vector *v :
        {
           &t.coord, &t.facew, &t.sdiff, &t.un,
           &t.sel, &t.str, &t.u, &t.uhat,
           &t.s, &t.d1s, &t.d2s, &t.dsK
        })
   { v->UseDevice(true); }
   t.state = 1;
   return true;
}

bool MixedSystemHybridization::FaceStabilizationPoints(Array<int> &element,
                                                       Array<int> &face,
                                                       Array<int> &active,
                                                       Vector &coord, int &nq) const
{
   if (!CanBatchFaceStabilization()) { return false; }
   const ResidualCache::FaceTables &t = res_cache->fs;
   const int NP = t.el.Size();
   element.SetSize(NP);
   face.SetSize(NP);
   active.SetSize(NP);
   const int *pe = t.el.HostRead(), *pf = t.face.HostRead();
   const int *pa = t.active.HostRead();
   for (int p = 0; p < NP; p++)
   {
      element[p] = pe[p];
      face[p] = pf[p];
      active[p] = pa[p];
   }
   coord.SetSize(t.coord.Size());
   coord.UseDevice(false);
   const real_t *pc = t.coord.HostRead();
   for (int i = 0; i < coord.Size(); i++) { coord(i) = pc[i]; }
   nq = t.nq;
   return true;
}

void MixedSystemHybridization::FaceStabState(HDGFaceStabWork &w, bool grad,
                                             bool recon) const
{
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   ResidualCache::FaceTables &t = recon ? rc.fr : rc.fs;
   const int NE = fes_p.GetNE();
   const int NP = NE * rc.nf, nq = t.nq;
   t.u.SetSize(nq * NP);
   t.uhat.SetSize(nq * NP);
   t.s.SetSize(nq * NP);
   HDGFaceStabStateKernel(NP, nq, rc.nd, rc.nc, rc.nf, t.sel, t.str,
                          t.active, rc.p_all, rc.x_all, t.u,
                          t.uhat);
   w.NP = NP;
   w.nq = nq;
   w.dim = t.dim;
   w.element = t.el.Read();
   w.face = t.face.Read();
   w.active = t.active.Read();
   w.coord = t.coord.Read();
   w.u = t.u.Read();
   w.uhat = t.uhat.Read();
   w.s_diff = t.sdiff.Read();
   w.un = t.un.Read();
   w.s = t.s.Write();
   w.d1s = w.d2s = nullptr;
   if (grad)
   {
      t.d1s.SetSize(nq * NP);
      t.d2s.SetSize(nq * NP);
      w.d1s = t.d1s.Write();
      w.d2s = t.d2s.Write();
   }
}

bool MixedSystemHybridization::FaceStabResidualPrepare(HDGFaceStabWork &w) const
{
   // ResidualRowsBatched() has run, so the cache exists and p_all and x_all
   // hold this residual's state; the predicate built the tables.
   if (!c_nlfi_p || !res_cache || res_cache->fs.state <= 0) { return false; }
   FaceStabState(w, false);
   return true;
}

void MixedSystemHybridization::FaceStabResidualFinish() const
{
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   ResidualCache::FaceTables &t = rc.fs;
   HDGFaceStabResidualKernel(fes_p.GetNE(), rc.nf, t.nq, rc.nd, rc.nc,
                             t.facew, t.s, t.u, t.uhat,
                             t.sel, t.str, t.active, rc.rp_all,
                             rc.y_all);
}

bool MixedSystemHybridization::FaceStabGradPrepare(const Vector &x_tr,
                                                   HDGFaceStabWork &w) const
{
   // NonlinearGradientPrepare() has gathered p_all from @a mixed_system_p, the
   // linearisation point; the trace is gathered here. No prolongation: the
   // predicate refuses a space that has one.
   if (!c_nlfi_p || !res_cache || res_cache->fs.state <= 0) { return false; }
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   // A gradient takes an element share only when its own call asks.
   rc.fs.tau_grad = nullptr;
   rc.x_all.SetSize(rc.nf * rc.nc * fes_p.GetNE());
   rc.x_all.UseDevice(true);
   x_tr.GetSubVector(el_c_dofs, rc.x_all);
   FaceStabState(w, true);
   return true;
}

void MixedSystemHybridization::FaceStabElementPrepare(const Vector &tau_grad,
                                                      const HDGFaceStabWork &fw,
                                                      HDGFaceStabWork &kw) const
{
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   ResidualCache::FaceTables &t = rc.fs;
   MFEM_VERIFY(tau_grad.Size() == rc.nd * fes_p.GetNE(),
               "the element stabilization's gradient has " << tau_grad.Size()
               << " entries against (potential dofs per element) x (elements)"
               " = " << rc.nd * fes_p.GetNE());
   kw = fw;
   t.dsK.SetSize(fw.nq * fw.NP);
   kw.s = t.dsK.Write();
   kw.d1s = kw.d2s = nullptr;
   t.tau_grad = &tau_grad;
}

void MixedSystemHybridization::FaceStabGradFinish() const
{
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   ResidualCache::FaceTables &t = rc.fs;
   const int NE = fes_p.GetNE();
   HDGFaceStabGradElemKernel(NE, rc.nf, t.nq, rc.nd, rc.nc, t.facew,
                             t.s, t.d1s, t.d2s, t.u,
                             t.uhat, t.sel, t.str, t.active,
                             t.Eo, t.Go, Df_data, E_data, G_data);
   if (t.tau_grad)
   {
      HDGFaceStabElementTauKernel(NE, rc.nf, t.nq, rc.nd, rc.nc, t.facew,
                                  t.dsK, t.u, t.uhat, t.sel, t.str, t.active,
                                  t.Go, *t.tau_grad, Df_data, G_data);
      t.tau_grad = nullptr;
   }
   HDGFaceStabGradHKernel(t.hface_pairs.Size() / 2, t.nq, rc.nc,
                          t.facew, t.s, t.d2s, t.u, t.uhat,
                          t.str, t.hface_pairs, t.Ho, H_data);
}

bool MixedSystemHybridization::FaceStabColumnPrepare(const Vector &x_tr_l,
                                                     HDGFaceStabWork &w) const
{
   if (!CanBatchFaceStabilization()) { return false; }
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   const int NE = fes_p.GetNE();
   rc.p_all.SetSize(rc.nd * NE);
   rc.p_all.UseDevice(true);
   mixed_system_p.GetSubVector(el_p_dofs, rc.p_all);
   rc.x_all.SetSize(rc.nf * rc.nc * NE);
   rc.x_all.UseDevice(true);
   x_tr_l.GetSubVector(el_c_dofs, rc.x_all);
   FaceStabState(w, false);
   return true;
}

void MixedSystemHybridization::FaceStabColumnFinish(BlockVector &r,
                                                    Vector &r_tr_l) const
{
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   ResidualCache::FaceTables &t = rc.fs;
   const int NE = fes_p.GetNE();
   rc.rp_all.SetSize(rc.nd * NE);
   rc.y_all.SetSize(rc.nf * rc.nc * NE);
   rc.rp_all.UseDevice(true);
   rc.y_all.UseDevice(true);
   rc.rp_all = 0.;
   rc.y_all = 0.;
   // fs_s holds the caller's weights in the stabilization's place.
   HDGFaceStabResidualKernel(NE, rc.nf, t.nq, rc.nd, rc.nc, t.facew,
                             t.s, t.u, t.uhat, t.sel,
                             t.str, t.active, rc.rp_all, rc.y_all);
   // As NonlinearResidualFinish() scatters, and for its reasons: the blocks
   // are zeroed through themselves, the flux block stays zero.
   r.GetBlock(0).UseDevice(true);
   r.GetBlock(1).UseDevice(true);
   r.GetBlock(0) = 0.;
   r.GetBlock(1) = 0.;
   r.GetBlock(1).SetSubVector(el_p_dofs, rc.rp_all);
   r.GetBlock(0).SyncAliasMemory(r);
   r.GetBlock(1).SyncAliasMemory(r);
   r_tr_l.UseDevice(true);
   r_tr_l = 0.0;
   HDGScatterTraceRows(rc.y_all, el_c_dofs, rc.nf, rc.nc, NE, r_tr_l);
}

void MixedSystemHybridization::FaceStabColumnTail(Vector &r_tr_l,
                                                  Vector &r_tr) const
{
   // NPCResidualFinish() less the skeleton load: a column is a derivative.
   const Operator *tr_P = TraceProlongation();
   if (tr_P) { tr_P->MultTranspose(r_tr_l, r_tr); }
   else { r_tr_l.SyncAliasMemory(r_tr); }
   r_tr.SetSubVector(ess_tdof_list, 0.);
}

bool MixedSystemHybridization::FreezeFaceStabilizationPrepare(
   const Vector &p, const Vector &tr, HDGFaceStabWork &w) const
{
   if (!CanBatchFaceStabilization()) { return false; }
   if (!BuildFaceStabTables(true)) { return false; }
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   MFEM_VERIFY(p.Size() == fes_p.GetVSize() && tr.Size() == c_fes.GetVSize(),
               "FreezeFaceStabilization() takes the potential and the trace "
               "as the spaces' VDOF vectors");
   const int NE = fes_p.GetNE();
   rc.p_all.SetSize(rc.nd * NE);
   rc.p_all.UseDevice(true);
   p.GetSubVector(el_p_dofs, rc.p_all);
   rc.x_all.SetSize(rc.nf * rc.nc * NE);
   rc.x_all.UseDevice(true);
   tr.GetSubVector(el_c_dofs, rc.x_all);
   FaceStabState(w, false, true);
   rc.fr_frozen = false;
   return true;
}

void MixedSystemHybridization::FreezeFaceStabilizationFinish() const
{
   const_cast<ResidualCache&>(*res_cache).fr_frozen = true;
}

void MixedSystemHybridization::ThawFaceStabilization()
{
   if (res_cache) { res_cache->fr_frozen = false; }
}

bool MixedSystemHybridization::HasFrozenFaceStabilization() const
{
   return res_cache && res_cache->fr_frozen && res_cache->fr.state > 0;
}

bool MixedSystemHybridization::FrozenFaceSideBlocks(const FiniteElementSpace
                                                    &tr_fes,
                                                    const FiniteElementSpace &el_fes,
                                                    const Array<int> &faces,
                                                    const Array<int> &sides,
                                                    Vector &blocks) const
{
   if (!HasFrozenFaceStabilization()) { return false; }
   const ResidualCache::FaceTables &t = res_cache->fr;
   const int NP = t.el.Size();
   if (faces.Size() != NP || sides.Size() != NP || NP == 0) { return false; }
   // The table was taken at the rule the reconstruction's spaces give the
   // interior integrator; asked again of those spaces here, as
   // HDGFaceSideBatched() asks it, and refused if they disagree.
   {
      Array<NonlinearFormIntegrator*> integs;
      Array<BlockNonlinearFormIntegrator*> bintegs;
      NLFaceConstraintIntegrators(integs, bintegs);
      const HDGDiffusionIntegrator *dif =
         integs.Size() ? HDGCallerStabilized(integs[0]) : nullptr;
      if (!dif) { return false; }
      const IntegrationRule *ir = dif->GetIntRule();
      if (!ir)
      {
         FaceElementTransformations *ftr0 =
            el_fes.GetMesh()->GetFaceElementTransformations(faces[0]);
         const FiniteElement &el0 =
            *el_fes.GetFE(sides[0] ? ftr0->Elem2No : ftr0->Elem1No);
         ir = &dif->GetHDGFaceIntRule(*tr_fes.GetFaceElement(faces[0]), el0,
                                      *ftr0);
      }
      if (ir != t.ir) { return false; }
   }
   // The items must be the table's pairs, in its order: element-major over
   // each element's faces, as both orderings come from the same mesh calls.
   Mesh *mesh = fes_p.GetMesh();
   const int *pe = t.el.HostRead(), *pf = t.face.HostRead();
   for (int k = 0; k < NP; k++)
   {
      if (faces[k] != pf[k]) { return false; }
      int e1, e2;
      mesh->GetFaceElements(faces[k], &e1, &e2);
      if ((sides[k] ? e2 : e1) != pe[k]) { return false; }
   }
   // The weight the bilinear route takes from StabValue(), face_w s, with s
   // the frozen stabilization at the point.
   Vector wt(t.facew.Size());
   wt.UseDevice(true);
   wt = t.facew;
   wt *= t.s;
   HDGFaceSideBatched(tr_fes, el_fes, *t.ir, faces, sides, wt, blocks);
   return true;
}

void MixedSystemHybridization::PotConstraintDiffusionIntegrators(
   Array<HDGDiffusionIntegrator*> &difs, bool &others) const
{
   difs.SetSize(0);
   others = false;
   auto take = [&](NonlinearFormIntegrator *nlfi)
   {
      if (auto *d = dynamic_cast<HDGDiffusionIntegrator*>(nlfi)) { difs.Append(d); }
      else { others = true; }
   };
   Array<BilinearFormIntegrator*> bl;
   PotFaceConstraintIntegrators(bl);
   for (BilinearFormIntegrator *b : bl) { take(b); }
   Array<NonlinearFormIntegrator*> nl;
   Array<BlockNonlinearFormIntegrator*> bnl;
   NLFaceConstraintIntegrators(nl, bnl);
   if (bnl.Size()) { others = true; }
   for (NonlinearFormIntegrator *n : nl) { take(n); }
   for (BilinearFormIntegrator *b : boundary_constraint_pot_integs) { take(b); }
   for (NonlinearFormIntegrator *n : boundary_constraint_pot_nonlin_integs)
   { take(n); }
}

bool MixedSystemHybridization::TangentStatePrepare(const Vector &p,
                                                   const Vector &tr,
                                                   HDGFaceStabWork &ws,
                                                   HDGFaceStabWork &wr) const
{
   if (!CanBatchFaceStabilization()) { return false; }
   if (!BuildFaceStabTables(true)) { return false; }
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   MFEM_VERIFY(p.Size() == fes_p.GetVSize() && tr.Size() == c_fes.GetVSize(),
               "the tangent takes the potential and the trace as the spaces' "
               "VDOF vectors");
   const int NE = fes_p.GetNE();
   rc.p_all.SetSize(rc.nd * NE);
   rc.p_all.UseDevice(true);
   p.GetSubVector(el_p_dofs, rc.p_all);
   rc.x_all.SetSize(rc.nf * rc.nc * NE);
   rc.x_all.UseDevice(true);
   tr.GetSubVector(el_c_dofs, rc.x_all);
   // Both tables' state from the one gather: the seam's (the total flux's
   // points) and the reconstruction's (the local problem's).
   FaceStabState(ws, true, false);
   FaceStabState(wr, true, true);
   rc.fr_frozen = false;
   return true;
}

void MixedSystemHybridization::TangentStateFinish() const
{
   const_cast<ResidualCache&>(*res_cache).fr_frozen = true;
}

void MixedSystemHybridization::TangentDirectionPrepare(
   const Vector &dp, const Vector &dtr, const HDGFaceStabWork &ws,
   const HDGFaceStabWork &wr, Vector &du_s, Vector &duh_s, Vector &du_r,
   Vector &duh_r, Vector &dtau_s, Vector &dtau_r, HDGFaceStabWork &ks,
   HDGFaceStabWork &kr) const
{
   ResidualCache &rc = const_cast<ResidualCache&>(*res_cache);
   const int NE = fes_p.GetNE();
   MFEM_VERIFY(dp.Size() == fes_p.GetVSize() && dtr.Size() == c_fes.GetVSize(),
               "a tangent direction's potential and trace must be the spaces' "
               "VDOF vectors");
   // The direction overwrites the gather; the state's values at the points
   // are already in the tables, which @a ws and @a wr read.
   rc.p_all.SetSize(rc.nd * NE);
   rc.p_all.UseDevice(true);
   dp.GetSubVector(el_p_dofs, rc.p_all);
   rc.x_all.SetSize(rc.nf * rc.nc * NE);
   rc.x_all.UseDevice(true);
   dtr.GetSubVector(el_c_dofs, rc.x_all);
   const int NP = NE * rc.nf;
   auto gather = [&](const ResidualCache::FaceTables &t, Vector &du,
                     Vector &duh)
   {
      du.SetSize(t.nq * NP);
      duh.SetSize(t.nq * NP);
      du.UseDevice(true);
      duh.UseDevice(true);
      HDGFaceStabStateKernel(NP, t.nq, rc.nd, rc.nc, rc.nf, t.sel, t.str,
                             t.active, rc.p_all, rc.x_all, du, duh);
   };
   gather(rc.fs, du_s, duh_s);
   gather(rc.fr, du_r, duh_r);
   dtau_s.SetSize(ws.nq * ws.NP);
   dtau_r.SetSize(wr.nq * wr.NP);
   dtau_s.UseDevice(true);
   dtau_r.UseDevice(true);
   ks = ws;
   ks.s = dtau_s.Write();
   ks.d1s = ks.d2s = nullptr;
   kr = wr;
   kr.s = dtau_r.Write();
   kr.d1s = kr.d2s = nullptr;
}

namespace
{
/// `wt = facew * s` over @a n entries from @a off, on the device.
void HDGWeighStab(int off, int n, const Vector &facew, const Vector &s,
                  Vector &wt)
{
   const int o = off;
   const real_t *d_fw = facew.Read(), *d_s = s.Read();
   real_t *d_w = wt.Write();
   mfem::forall(n, [=] MFEM_HOST_DEVICE (int i)
   { d_w[i] = d_fw[o + i] * d_s[o + i]; });
}

/** The live potential constraint's trace rows per face, for
    MixedSystemHybridization::ReconstructTotalFluxLiveBatched(): face @a f's sides
    are pairs @a fpair[2f] and @a fpair[2f+1] (-1 where absent), and each
    point weighs `face_w W` with W as documented there; side 2 is negated, as
    the host route negates the second side's face vector. One thread per
    face, so no atomic. */
void HDGLiveTotalFluxLoad(int NF, int nq, int nc, const Array<int> &fpair,
                          const Vector &facew, const Vector &s,
                          const Vector &u, const Vector &uhat,
                          const Vector *du, const Vector *duh,
                          const Vector *dtau, const Vector &str, Vector &Yf)
{
   const int n = nq, m = nc;
   const int *d_fp = fpair.Read();
   const real_t *d_fw = facew.Read(), *d_s = s.Read();
   const real_t *d_u = u.Read(), *d_uh = uhat.Read();
   const bool dir = (du != nullptr);
   const real_t *d_du = dir ? du->Read() : nullptr;
   const real_t *d_duh = dir ? duh->Read() : nullptr;
   const real_t *d_dt = (dir && dtau) ? dtau->Read() : nullptr;
   const real_t *d_str = str.Read();
   real_t *d_Y = Yf.Write();
   mfem::forall(NF, [=] MFEM_HOST_DEVICE (int f)
   {
      real_t *Y = d_Y + m * f;
      for (int j = 0; j < m; j++) { Y[j] = 0.0; }
      for (int side = 0; side < 2; side++)
      {
         const int p = d_fp[2 * f + side];
         if (p < 0) { continue; }
         const real_t sgn = side ? -1.0 : 1.0;
         for (int q = 0; q < n; q++)
         {
            const int idx = q + n * p;
            const real_t jump = d_u[idx] - d_uh[idx];
            real_t W;
            if (dir)
            {
               W = d_s[idx] * (d_du[idx] - d_duh[idx]);
               if (d_dt) { W += d_dt[idx] * jump; }
            }
            else { W = d_s[idx] * jump; }
            const real_t w = sgn * (d_fw[idx] * W);
            for (int j = 0; j < m; j++) { Y[j] += w * d_str[q + n * j]; }
         }
      }
   });
}
} // namespace

bool MixedSystemHybridization::TangentFaceSideBlocks(
   const FiniteElementSpace &tr_fes, const FiniteElementSpace &el_fes,
   const Array<int> &faces, const Array<int> &sides, int pair0,
   const Vector &s_pts, Vector &blocks) const
{
   if (!HasFrozenFaceStabilization()) { return false; }
   const ResidualCache::FaceTables &t = res_cache->fr;
   const int NP = t.el.Size(), n = faces.Size();
   if (sides.Size() != n || n == 0 || pair0 < 0 || pair0 + n > NP)
   { return false; }
   if (s_pts.Size() != t.nq * NP) { return false; }
   // The rule, asked of these spaces as FrozenFaceSideBlocks() asks it.
   {
      Array<NonlinearFormIntegrator*> integs;
      Array<BlockNonlinearFormIntegrator*> bintegs;
      NLFaceConstraintIntegrators(integs, bintegs);
      const HDGDiffusionIntegrator *dif =
         integs.Size() ? HDGCallerStabilized(integs[0]) : nullptr;
      if (!dif) { return false; }
      const IntegrationRule *ir = dif->GetIntRule();
      if (!ir)
      {
         FaceElementTransformations *ftr0 =
            el_fes.GetMesh()->GetFaceElementTransformations(faces[0]);
         const FiniteElement &el0 =
            *el_fes.GetFE(sides[0] ? ftr0->Elem2No : ftr0->Elem1No);
         ir = &dif->GetHDGFaceIntRule(*tr_fes.GetFaceElement(faces[0]), el0,
                                      *ftr0);
      }
      if (ir != t.ir) { return false; }
   }
   Mesh *mesh = fes_p.GetMesh();
   const int *pe = t.el.HostRead(), *pf = t.face.HostRead();
   for (int k = 0; k < n; k++)
   {
      if (faces[k] != pf[pair0 + k]) { return false; }
      int e1, e2;
      mesh->GetFaceElements(faces[k], &e1, &e2);
      if ((sides[k] ? e2 : e1) != pe[pair0 + k]) { return false; }
   }
   Vector wt(t.nq * n);
   wt.UseDevice(true);
   HDGWeighStab(t.nq * pair0, t.nq * n, t.facew, s_pts, wt);
   HDGFaceSideBatched(tr_fes, el_fes, *t.ir, faces, sides, wt, blocks);
   return true;
}

void MixedSystemHybridization::SetTraceAssemblyMode(TraceAssemblyMode mode)
{
   tasm_mode = mode;
}

const MixedSystemHybridization::TraceHMap
*MixedSystemHybridization::BuildTraceHMap() const
{
   // A refusal is cached as a map with nf == 0, so the conditions below are
   // asked once and not once per linearisation.
   if (trace_h_map) { return (trace_h_map->nf > 0) ? trace_h_map.get() : NULL; }
   trace_h_map.reset(new TraceHMap);
   TraceHMap &m = *trace_h_map;

   // A shared face has one of its elements on another rank, so neither the
   // row ownership nor the two-contributions argument survives -- this map
   // assigns each entry from one of two passes chosen by element index, and
   // the other element is not on this rank to be indexed. That is this map's
   // own reason and not the face kernels': those once refused ParallelC() too
   // and no longer do, the interior list being complete for the loop it
   // replaces and the shared faces having a kernel of their own.
   if (ParallelC()) { return NULL; }

   // The pattern this mode builds is the STRUCTURAL one, which is what the
   // host route's AddSubMatrix(skip_zeros) plus Finalize(0) comes to -- see
   // the declaration for the measurement. Finalize(skip_zeros=1), which the
   // other diagonal policies take, drops every exactly-zero entry instead,
   // and that pattern is a function of the values: it would need a
   // compaction pass per linearisation rather than a map built once.
   // Refused rather than approximated, and no caller in this tree asks for
   // it -- diag_policy is DIAG_ONE everywhere.
   if (diag_policy != DIAG_ONE && diag_policy != DIAG_ZERO) { return NULL; }

   const Mesh *mesh = fes.GetMesh();
   const int NE = mesh->GetNE();
   const int NF = mesh->GetNumFaces();
   if (NE <= 0 || NF <= 0) { return NULL; }

   Array<int> faces;
   GetElementFaces(0, faces);
   const int nf = faces.Size();
   if (nf <= 0) { return NULL; }
   const int vdim = c_fes.GetVDim();
   const int nc = c_fes.GetFaceElement(faces[0])->GetDof() * vdim;
   if (nc <= 0) { return NULL; }
   const int ncdofs = c_fes.GetVSize();

   // (face, local dof) -> trace vdof, and its inverse. Built rather than
   // computed: a face's dofs are NOT contiguous in 2-D, measured across
   // DG_Interface orders 0 to 3, so nothing here may assume f*nc + k.
   m.face_dofs.SetSize(NF*nc);
   Array<int> dof_face(ncdofs);
   dof_face = -1;
   Array<int> fdofs;
   for (int f = 0; f < NF; f++)
   {
      c_fes.GetFaceVDofs(f, fdofs);
      // One dof count for every face. A p-adaptive trace, or a mesh mixing
      // face geometries, fails here and takes the host route.
      //
      // BOTH counts are checked, and they are not the same question. The
      // element block buffer is sized by GetElementTraceSize(), which asks
      // GetFaceElement()->GetDof(), while the scatter indexes rows by
      // GetFaceVDofs(); the kernel's `e*T*T` stride is only right when the
      // two agree on every face.
      if (fdofs.Size() != nc) { return NULL; }
      if (c_fes.GetFaceElement(f)->GetDof() * vdim != nc) { return NULL; }
      for (int k = 0; k < nc; k++)
      {
         const int d = fdofs[k];
         // A negative index is an orientation flip, which would need the
         // value negated as AddSubMatrix does. DG_Interface produces none --
         // measured 0 of them at every order and dimension tried -- so this
         // is a refusal rather than a case to handle.
         if (d < 0 || d >= ncdofs) { return NULL; }
         // The row-ownership condition, and the one that rules out an H1
         // trace: a dof on two faces would be written by two threads.
         if (dof_face[d] >= 0) { return NULL; }
         m.face_dofs[f*nc + k] = d;
         dof_face[d] = f;
      }
   }
   // A dof on no face at all would leave an empty row that the diagonal
   // policy expects to exist.
   for (int d = 0; d < ncdofs; d++) { if (dof_face[d] < 0) { return NULL; } }

   // (element, local face) -> face, and the at-most-two elements of a face.
   m.el_face.SetSize(NE*nf);
   Array<int> f2e(2*NF);
   f2e = -1;
   for (int el = 0; el < NE; el++)
   {
      GetElementFaces(el, faces);
      if (faces.Size() != nf) { return NULL; }
      for (int lf = 0; lf < nf; lf++)
      {
         const int f = faces[lf];
         m.el_face[el*nf + lf] = f;
         // A face listed twice by ONE element -- a one-element-wide periodic
         // mesh does this -- gives that element four blocks in the (f, f)
         // pair, so the entry is a sum of four terms and the two-pass scatter
         // is wrong. Refused, and this is the reason to check it rather than
         // trust "a face has two elements".
         for (int lo = 0; lo < lf; lo++)
         { if (faces[lo] == f) { return NULL; } }
         if (f2e[2*f] < 0) { f2e[2*f] = el; }
         else if (f2e[2*f+1] < 0) { f2e[2*f+1] = el; }
         else { return NULL; }
      }
   }

   // The faces sharing an element with each face, ascending and unique --
   // which IS the row's column layout, one neighbour at a time. Locals and
   // not members: nothing reads them once J and el_slot are built, and a
   // cached array with no reader is a liability rather than documentation.
   Array<int> nb_offsets(NF+1), nb;
   nb_offsets[0] = 0;
   nb.SetSize(0);
   Array<int> nbf;
   for (int f = 0; f < NF; f++)
   {
      nbf.SetSize(0);
      for (int s = 0; s < 2; s++)
      {
         const int el = f2e[2*f + s];
         if (el < 0) { continue; }
         for (int lf = 0; lf < nf; lf++) { nbf.Append(m.el_face[el*nf + lf]); }
      }
      nbf.Sort();
      nbf.Unique();
      for (int i = 0; i < nbf.Size(); i++) { nb.Append(nbf[i]); }
      nb_offsets[f+1] = nb.Size();
   }

   // The CSR row offsets. Every row of a face has the same length, so this is
   // a prefix sum over rows of nc times the face's neighbour count.
   m.I.SetSize(ncdofs+1);
   m.I[0] = 0;
   for (int d = 0; d < ncdofs; d++)
   {
      const int f = dof_face[d];
      m.I[d+1] = m.I[d] + nc*(nb_offsets[f+1] - nb_offsets[f]);
   }
   m.nnz = m.I[ncdofs];

   // The column indices, once. A row of face f lists the dofs of each of f's
   // neighbour faces in turn, nc together -- which is what makes a
   // per-nonzero index recoverable as I[row] + slot*nc + j, and is also why
   // the columns are NOT ascending: a face's dofs are not contiguous, so the
   // blocks interleave. Nothing downstream requires sorted columns, and the
   // host route does not produce them either.
   m.J.SetSize(m.nnz);
   for (int f = 0; f < NF; f++)
   {
      const int begin = nb_offsets[f], end = nb_offsets[f+1];
      for (int i = 0; i < nc; i++)
      {
         int k = m.I[m.face_dofs[f*nc + i]];
         for (int s = begin; s < end; s++)
         {
            const int fj = nb[s];
            for (int j = 0; j < nc; j++) { m.J[k++] = m.face_dofs[fj*nc + j]; }
         }
         MFEM_ASSERT(k == m.I[m.face_dofs[f*nc + i]+1], "row length mismatch");
      }
   }

   // Where each element's (f1 columns, f2 rows) block lands, and which of the
   // pair's at most two elements this one is.
   m.el_slot.SetSize(NE*nf*nf);
   for (int el = 0; el < NE; el++)
   {
      for (int lf2 = 0; lf2 < nf; lf2++)
      {
         const int f2 = m.el_face[el*nf + lf2];
         const int b = nb_offsets[f2], e2 = nb_offsets[f2+1];
         for (int lf1 = 0; lf1 < nf; lf1++)
         {
            const int f1 = m.el_face[el*nf + lf1];
            int slot = -1;
            for (int s = b; s < e2; s++)
            { if (nb[s] == f1) { slot = s - b; break; } }
            MFEM_VERIFY(slot >= 0, "a face pair of an element is missing from "
                        "the face's own neighbour list");
            // Side 0 is the LOWEST-numbered element contributing to this
            // (f2, f1) pair, so counting the lower-numbered contributors is
            // the rank. The elements that can contribute are the two of f2,
            // since the row's face is f2.
            int side = 0;
            for (int s = 0; s < 2; s++)
            {
               const int other = f2e[2*f2 + s];
               if (other < 0 || other >= el) { continue; }
               for (int lf = 0; lf < nf; lf++)
               { if (m.el_face[other*nf + lf] == f1) { side++; break; } }
            }
            MFEM_VERIFY(side < 2, "a trace matrix entry with more than two "
                        "contributing elements");
            m.el_slot[(el*nf + lf2)*nf + lf1] = 2*slot + side;
         }
      }
   }

   // Only what the scatter kernel reads. I is also copied into each matrix,
   // and J only that; BuildTraceHPattern() reads either one wherever its
   // matrix is to live. That is safe on both sides because nothing ever
   // writes them again, so the first sync in each direction is the only one.
   m.face_dofs.UseDevice(true);
   m.el_face.UseDevice(true);
   m.I.UseDevice(true);
   m.el_slot.UseDevice(true);

   m.NF = NF;
   m.NE = NE;
   m.nc = nc;
   m.ncdofs = ncdofs;
   m.nf = nf;      // last: a nonzero nf is what marks the map as usable
   return &m;
}

bool MixedSystemHybridization::CanBatchTraceAssembly() const
{
   if (tasm_mode != TraceAssemblyMode::Batched) { return false; }
   if (!BuildTraceHMap()) { return false; }

   // **And the destination question, which is not the same as the map's and
   // was missing from a first version of this predicate.** The mode builds
   // the CSR, so it can only have a matrix that is empty when ComputeH() is
   // entered -- and on a NON-NPC problem it is not. The face-constraint
   // assembly reaches the sparse H directly during Assemble():
   // ComputeAndAssemblePotFaceMatrix() and its boundary twin write each
   // face's diagonal block to H_data under NPC and to `H->AddSubMatrix()`
   // otherwise, so by Finalize()'s ComputeH() call the reduced route already
   // holds an unfinalized linked-list matrix carrying those terms.
   //
   // This is the offload plan's item 9 -- "the kernel writes H_data and the
   // reduced route reads an assembled sparse H" -- reaching a second kernel,
   // and it is a scope limit rather than a defect: NPC is what this branch is
   // for, and the caller has since made that explicit. The decision, and what
   // lifting it would cost, are on CanBatchPotFaceAssembly(); this predicate
   // is downstream of it, since what blocks the CSR here is exactly the
   // sparse H that route fills.
   //
   // Asked of `H` and not of NPCEnabled() alone, because a problem with no
   // potential face term at all leaves H empty and is fine either way.
   return NPCEnabled() || !H;
}

/** @brief @a n ints from @a src to @a dst as one kernel, wherever the Device
    runs kernels. A free function and not a lambda in its caller because
    nvcc refuses an extended __host__ __device__ lambda inside a private
    member function, and BuildTraceHPattern() is one. */
static void HDGCopyIndices(const int *src, int *dst, int n)
{
   mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) { dst[i] = src[i]; });
}

void MixedSystemHybridization::BuildTraceHPattern(
   const TraceHMap &m, std::unique_ptr<SparseMatrix> &H_, Vector &V,
   bool pattern_on_device) const
{
   // Built finalized, which is the whole point: the host route allocates one
   // RowNode per nonzero every linearisation and walks the list twice to
   // compact it, and none of that structure depends on a value.
   H_.reset(new SparseMatrix);
   H_->OverrideSize(m.ncdofs, m.ncdofs);
   H_->GetMemoryI().New(m.ncdofs+1, H_->GetMemoryI().GetMemoryType());
   H_->GetMemoryJ().New(m.nnz, H_->GetMemoryJ().GetMemoryType());
   H_->GetMemoryData().New(m.nnz, H_->GetMemoryData().GetMemoryType());

   // The pattern, as a copy of the cached one. A copy and not an alias: a
   // matrix aliasing the map's arrays would dangle the moment Reset() dropped
   // the map, and it is nnz ints against the nnz doubles the fill writes
   // anyway.
   //
   // **On the device for a gradient, copied from the map's device copy.**
   // Every reader of a gradient's pattern in this file is a kernel --
   // HDGTraceDiagIdentity() and HDGTraceEliminateRows() -- and a solver that
   // takes it on the device (cuDSS) needs no more. A host copy here was
   // uploaded on every linearisation instead, by whichever kernel read it
   // first. The map's own copies go up once per mesh. A host solver
   // (UMFPackSolver, through HostReadI/J) brings the pattern down once per
   // linearisation instead, which costs what the upload did.
   //
   // On the host otherwise: ComputeHMode::Linear's matrix meets
   // EliminateTraceTrueDofs(), whose SparseMatrix::EliminateRowCol() indexes
   // `I[i]` and `J[k]` raw, and it is assembled once rather than per step.
   if (pattern_on_device)
   {
      HDGCopyIndices(m.I.Read(), H_->WriteI(), m.ncdofs+1);
      HDGCopyIndices(m.J.Read(), H_->WriteJ(), m.nnz);
   }
   else
   {
      H_->GetMemoryI().CopyFromHost(m.I.HostRead(), m.ncdofs+1);
      H_->GetMemoryJ().CopyFromHost(m.J.HostRead(), m.nnz);
   }

   // The scatter ASSIGNS every entry it owns, so this zero is not what makes
   // the answer right -- it is what makes a structural entry no element
   // reaches read as zero rather than as whatever the allocator left.
   V.NewMemoryAndSize(H_->GetMemoryData(), m.nnz, false);
   V.UseDevice(true);
   V = 0.;
}

void MixedSystemHybridization::ScatterElementsHBatched(
   const TraceHMap &m, int el_0, int nel, const Vector &Hel, Vector &V) const
{
   if (nel <= 0) { return; }

   // Two passes and not one: an entry's two elements are in different passes
   // by construction, so neither pass has a write conflict and no atomic is
   // needed. Pass 0 assigns and pass 1 adds, and side 0 is always the lower
   // element index -- so the sum is (lower + higher) however the chunks fall,
   // which is the host loop's own order. A two-term IEEE sum is
   // order-independent regardless, so this is determinism rather than luck.
   for (int side = 0; side < 2; side++)
   {
      HDGScatterElementsH(m.el_slot, m.el_face, m.face_dofs, m.I, el_0, nel,
                          m.nf, m.nc, side, Hel, V);
   }
}

namespace
{

/** @brief The ComputeH() accumulator behind GetComputeHTime().

    File static rather than a member for the reason the accessor's doxygen
    gives: a data member on MixedSystemHybridization is a class-layout change, and
    every translation unit that includes mfem.hpp sees that layout.
    Function-local statics so the initialisation order is not a question. */
real_t &ComputeHSeconds() { static real_t s = 0.0; return s; }
long &ComputeHCalls() { static long n = 0; return n; }

/** @brief Accumulate into ComputeHSeconds() however the scope is left.

    std::chrono and not mfem::StopWatch, which would mean pulling
    general/tic_toc.hpp into this translation unit for two clock reads. */
struct ComputeHTimer
{
   std::chrono::steady_clock::time_point t0;
   ComputeHTimer()
      : t0(std::chrono::steady_clock::now()) { ComputeHCalls()++; }
   ~ComputeHTimer()
   {
      const std::chrono::duration<real_t> dt =
         std::chrono::steady_clock::now() - t0;
      ComputeHSeconds() += dt.count();
   }
};

/** @brief The NPCReduce()/NPCRecover() accumulators behind
    GetNPCTraversalTime(), one per half.

    File static for the reason ComputeHSeconds() is: a data member on
    MixedSystemHybridization is a class-layout change every translation unit that
    includes mfem.hpp would see. The total is the sum of the halves, kept as
    its own accumulator so that it reads exactly what it read before the
    split. */
real_t &NPCTraversalSeconds() { static real_t s = 0.0; return s; }
real_t &NPCReduceSeconds() { static real_t s = 0.0; return s; }
real_t &NPCRecoverSeconds() { static real_t s = 0.0; return s; }
long &NPCTraversalCalls() { static long n = 0; return n; }

/// Which half of the traversal an NPCTraversalTimer is timing.
enum class NPCHalf { Reduce, Recover };

/// Accumulate into NPCTraversalSeconds() and into @a half's own accumulator;
/// see ComputeHTimer.
struct NPCTraversalTimer
{
   std::chrono::steady_clock::time_point t0;
   real_t &half_seconds;
   explicit NPCTraversalTimer(NPCHalf half)
      : t0(std::chrono::steady_clock::now()),
        half_seconds(half == NPCHalf::Reduce ? NPCReduceSeconds()
                     : NPCRecoverSeconds())
   { NPCTraversalCalls()++; }
   ~NPCTraversalTimer()
   {
      const std::chrono::duration<real_t> dt =
         std::chrono::steady_clock::now() - t0;
      NPCTraversalSeconds() += dt.count();
      half_seconds += dt.count();
   }
};

/// MixedSystemNPCSolver's staging accumulator; see MixedSystemNPCSolver::GetStagingTime().
real_t &NPCStagingSeconds() { static real_t s = 0.0; return s; }

/// Accumulate into NPCStagingSeconds() for the scope; see ComputeHTimer.
struct NPCStagingTimer
{
   std::chrono::steady_clock::time_point t0;
   NPCStagingTimer() : t0(std::chrono::steady_clock::now()) { }
   ~NPCStagingTimer()
   {
      const std::chrono::duration<real_t> dt =
         std::chrono::steady_clock::now() - t0;
      NPCStagingSeconds() += dt.count();
   }
};

} // namespace

real_t MixedSystemHybridization::GetComputeHTime() { return ComputeHSeconds(); }

void MixedSystemHybridization::ResetComputeHTime()
{
   ComputeHSeconds() = 0.0;
   ComputeHCalls() = 0;
}

long MixedSystemHybridization::GetComputeHCalls() { return ComputeHCalls(); }

real_t MixedSystemHybridization::GetNPCTraversalTime()
{
   return NPCTraversalSeconds();
}

real_t MixedSystemHybridization::GetNPCReduceTime() { return NPCReduceSeconds(); }

real_t MixedSystemHybridization::GetNPCRecoverTime()
{
   return NPCRecoverSeconds();
}

void MixedSystemHybridization::ResetNPCTraversalTime()
{
   NPCTraversalSeconds() = 0.0;
   NPCReduceSeconds() = 0.0;
   NPCRecoverSeconds() = 0.0;
   NPCTraversalCalls() = 0;
}

long MixedSystemHybridization::GetNPCTraversalCalls() { return NPCTraversalCalls(); }

void MixedSystemHybridization::ComputeH(ComputeHMode mode,
                                        std::unique_ptr<SparseMatrix> &H_) const
{
   // Timed for meq's level-2 split; see GetComputeHTime(). Two clock reads
   // against a leg measured in milliseconds.
   const ComputeHTimer compute_h_timer;

   MFEM_ASSERT(mode != ComputeHMode::Linear || !NPCEnabled(),
               "Cannot assemble H matrix in the non-linear regime");

   // Still needed by the Finalize() below; ScatterElementH() carries its own.
   const int skip_zeros = 1;
   const int NE = fes.GetNE();

   // SetLocalRefinement()'s copies of A and D, sized here, above both the
   // batched factorisation and the threaded element loop that fill them: a
   // resize inside the loop would race.
   if (mode == ComputeHMode::Linear && local_refinement)
   {
      Af_unf_data.SetSize(Af_data.Size());
      Df_unf_data.SetSize(Df_data.Size());
   }

   // The factorisation below is what GradientMode::MatrixFree needs and all it
   // needs; the face loops after it are the assembly, which is what costs one
   // local solve per trace dof of the element. Both modes take the same first
   // half, which is the point of doing it here rather than in ConstructGrad():
   // that duplicate omitted the Jacobian's d(flux residual)/dp and so built a
   // different Schur complement from this one.
   const bool assemble = (mode != ComputeHMode::GradientFactorOnly);

   // The sparse third of this routine, and the last stage that had no device
   // path at all. It replaces both the per-element scatter and the Finalize()
   // below, so it decides how H_ is CREATED as well as how it is filled --
   // one is a linked list to be compacted, the other a CSR that already has
   // its pattern. Only usable on a matrix this routine owns from the start,
   // which on a non-NPC problem it does not: see CanBatchTraceAssembly(),
   // which asks that same question so the predicate cannot claim a route
   // this call did not take.
   const TraceHMap *thmap = (assemble && !H_ && CanBatchTraceAssembly())
                            ? BuildTraceHMap() : NULL;

   // The view of H_'s data the scatter writes through, created once for the
   // whole loop; see BuildTraceHPattern().
   Vector Hcsr;
   if (thmap)
   {
      BuildTraceHPattern(*thmap, H_, Hcsr, mode == ComputeHMode::Gradient);
   }
   else if (assemble && !H_) { H_.reset(new SparseMatrix(c_fes.GetVSize())); }

   // The loop runs in chunks: a chunk's element-local work may happen in any
   // order, and the scatter that follows it is replayed in element order. The
   // buffer is what separates the two, and both halves of that separation are
   // needed.
   //
   // Threading the scatter instead is not an option that was passed over.
   // AddSubMatrix() reaches an unfinalized SparseMatrix through SetColPtr(),
   // and that matrix has one current_row, one column-pointer scratch and one
   // RowNode allocator for the whole matrix -- so two threads adding to
   // *disjoint* rows still collide, and the failure is a hang rather than a
   // wrong answer. Element colouring buys disjoint rows and therefore does not
   // fix this by itself.
   //
   // The two modes then agree bit for bit -- but the ordering is not what
   // buys that, and it was worth measuring rather than asserting. A trace dof
   // lives on a face and a face has at most two elements, so each entry of H_
   // is a sum of at most two contributions, and IEEE addition of two terms
   // does not depend on their order. Scattering a chunk back-to-front instead
   // was tried: it leaves the assembled matrix's effect unchanged, at the same
   // 139 and 119 iterations and the same errors to every digit on the two
   // nonlinear cases that are sensitive enough to have drifted before.
   //
   // So element order is kept because it is free and deterministic, not
   // because exactness needs it. What exactness needs is that the arithmetic
   // above be per-element, which it is: nothing in it is reassociated by the
   // schedule, and the entries themselves are what the sum is over.
   const int chunk = AssemblyChunkSize(NE);

   // **The cache is acquired BEFORE the factorisation, because the
   // factorisation is one of its consumers.** It used to be taken inside the
   // chunk loop and only when `!prefactored`, which is what made the batched
   // local factorisation and the cache alternatives; the batched routine now
   // fills A^-1(-/+B^T) into the cache's own buffer on the first gradient and
   // replays it afterwards. See CanCacheCondensation().
   //
   // Still `assemble`: ComputeHMode::GradientFactorOnly returns before the
   // face loop, so the per-element `filled` flags would be set on a pass that
   // never computed the face half. That costs a MatrixFree gradient the AiBt
   // replay it could otherwise have, which needs the two flags separated at
   // the call site and is not this step.
   CondensationCache * const cc =
      (mode == ComputeHMode::Gradient && assemble)
      ? EnsureCondensationCache() : NULL;

   // Every element's factorisation and Schur complement in one batch, when
   // that is asked for; the loop below then does the face pairs only.
   //
   // The destination is the cache's buffer when there is one, so that the
   // routine has somewhere to leave the product rather than aliasing a local
   // -- an alias would carry its own host/device validity flags, which is a
   // defect this file records twice.
   Vector AiBt_local;
   Vector &AiBt_all = cc ? cc->AiBt_all : AiBt_local;
   const bool prefactored = FactorElementsBatched(mode, AiBt_all, cc);

   // **The host factorisation takes its own arrays.** ComputeElementH()
   // factors A, D and the Schur complement in place through raw pointers, so
   // it needs ownership of them, not just a readable copy. It used to inherit
   // that from the sync at the top of MultNL(), which took everything; that
   // sync now takes only what MultNL()'s own loop writes, and this is the
   // other half of the same change -- the writer owns. See
   // SyncLocalBlocksToHost(). Flag checks only, where MultNL() already left
   // the host the owner.
   if (!prefactored) { SyncLocalBlocksToHost(LB_ALL); }

   // And the FACE-PAIR loop batches with it, when the mesh gives one face
   // count per element and one trace size per face. That turns the whole of
   // ComputeElementH() after the factorisation into five BatchedLinAlg calls
   // and four gather/pack kernels per chunk -- see ComputeElementsHBatched().
   int na = 0, nd = 0, nf = 0, nc = 0;
   // The cache's when there is one, which is every Gradient pass that
   // assembles -- the only mode that runs more than once per Finalize().
   Array<int> face_map_local;
   Array<int> &face_map = cc ? cc->face_map : face_map_local;
   bool batched_asm = false;
   if (prefactored && assemble)
   {
      na = UniformBlockSize(Af_f_offsets, NE);
      nd = UniformBlockSize(Df_f_offsets, NE);
      // The map is built on the host out of these three, and the batched FACE
      // assembly hands them to kernels, which leaves them device-valid; every
      // reader here indexes them raw. Same shape as the Af_ipiv note on
      // InvertA(), so the same repair, and it has to happen BEFORE the map is
      // built rather than in the sync at the end.
      if (Ct_offsets.Size()) { Ct_offsets.HostRead(); }
      if (E_offsets.Size()) { E_offsets.HostRead(); }
      if (H_offsets.Size()) { H_offsets.HostRead(); }
      // A trace row that is a BOUNDARY CONDITION drops C from that row alone,
      // and the batched pass gathers C for every face into one tensor and
      // contracts it -- there is no per-row omission in it. Refused rather
      // than taught; the per-element loop below does the work.
      batched_asm = (na > 0 && nd > 0) && !HasTraceBCFaces();
      if (batched_asm && cc && cc->fm_na == na && cc->fm_nd == nd)
      {
         nf = cc->fm_nf;
         nc = cc->fm_nc;
      }
      else if (batched_asm)
      {
         batched_asm = BuildElementHFaceMap(na, nd,
                                            mode == ComputeHMode::Gradient,
                                            nf, nc, face_map);
         if (batched_asm && cc)
         {
            cc->fm_na = na;
            cc->fm_nd = nd;
            cc->fm_nf = nf;
            cc->fm_nc = nc;
         }
      }
   }

   if (prefactored && !batched_asm)
   {
      // THE copy back, and the only one this route needs. Everything that
      // consumes these blocks is host code reaching them through raw
      // pointers, which do not sync -- so without this it reads stale host
      // memory, the whole matrix and silently, or on the debug backend
      // segfaults on a host pointer whose device copy is the valid one.
      // It is the transfer a full-device path has to remove, and naming it in
      // one place is the point of having it here.
      //
      // **It is unconditional, and an earlier version made it conditional on
      // `assemble` on an argument that turned out to be wrong.**
      // ComputeHMode::GradientFactorOnly has no face loop after it, so it
      // looked like the one end of this chain with nothing to read back. But
      // that mode is what GradientMode::MatrixFree uses, and the apply that
      // follows -- MultNL(GradMult) -- calls the PER-ELEMENT MultInv(), which
      // reads Af_data, Bf_data and both sets of pivots exactly as the face
      // loop does. The device test in tests/unit/miniapps/test_debug_device.cpp
      // segfaults in LUFactors::Solve without this line; there is no
      // device-resident end here yet, and there will not be until the
      // matrix-free apply goes through MultInvBatched().
      AiBt_all.HostRead();
      // Readers only follow -- ComputeElementH() with the factors done writes
      // nothing but its H buffer, and MultInv() only solves -- so nothing is
      // taken over, and the factors keep a valid device copy for the next
      // batched solve. See SyncLocalBlocksToHost() for why that is safe.
      SyncLocalBlocksToHost(LB_NONE);
   }

   // The block buffer is a Vector and not an Array<real_t> because the
   // batched path WRITES it with a kernel; the scatter that reads it is host
   // code either way, and HostRead() below is where that is said.
   Vector Hel_data;
   // Device-resident when EITHER end of the chain is a kernel: the face-pair
   // loop writing it, or the trace scatter reading it. With only the latter
   // the host loop still fills it through HostWrite() and the scatter's
   // Read() uploads it, which is one transfer per chunk and the price of
   // taking half the chain.
   Hel_data.UseDevice(batched_asm || thmap != NULL);
   Array<int> Hel_offsets, faces;

   // Hoisted out of the loop, and deliberately: see ElementHWorkspace.
   ElementHWorkspace ws;
   // Likewise, and for the same reason one level down: see SerialHWorkspace.
   SerialHWorkspace hws;
   if (batched_asm)
   {
      ws.Ct.UseDevice(true);
      ws.AiCt.UseDevice(true);
      ws.EG.UseDevice(true);
      ws.BAiCt.UseDevice(true);
      ws.CAiBt.UseDevice(true);
      ws.Hfull.UseDevice(true);
   }

   // A batched factorisation with the host face-pair loop: ComputeElementH()
   // reads Ct, E, G, H and Bnl raw, and the batched gradient may have
   // written them on the device. The !prefactored branch synced above.
   if (prefactored && !batched_asm && assemble) { FaceBlocksToHost(); }

   for (int el_0 = 0; el_0 < NE; el_0 += chunk)
   {
      const int el_1 = std::min(el_0 + chunk, NE);
      const int nel = el_1 - el_0;

      // Sizing the chunk. **On the batched path every block is (nf nc)^2**
      // -- that is batched_asm's condition -- so nothing per element is asked
      // of the mesh: the face walk below was a host pass over the chunk's
      // elements on every gradient (the device-route audit, 2026-11-20).
      // The offsets themselves are read only by the host branches, the
      // face-pair loop and the CSR scatter without a trace map, so they are
      // filled only where one of those will run. Elsewhere sizing is serial
      // and cheap, and it is what lets the loop below write into a plain
      // array with no allocation of its own.
      if (batched_asm)
      {
         const int blk = nf * nc * nf * nc;
#ifdef MFEM_DEBUG
         // What BuildElementHFaceMap() established, checked as the walk did.
         for (int el = el_0; el < el_1; el++)
         {
            GetElementFaces(el, faces);
            const int t_size = GetElementTraceSize(faces);
            MFEM_ASSERT(t_size * t_size == blk,
                        "the batched face-pair loop needs one trace size");
         }
#endif
         Hel_data.SetSize(nel * blk);
         if (!thmap)
         {
            Hel_offsets.SetSize(nel+1);
            for (int i = 0; i <= nel; i++) { Hel_offsets[i] = i * blk; }
         }
      }
      else
      {
         Hel_offsets.SetSize(nel+1);
         Hel_offsets[0] = 0;
         for (int el = el_0; el < el_1; el++)
         {
            int size = 0;
            if (assemble)
            {
               GetElementFaces(el, faces);
               const int t_size = GetElementTraceSize(faces);
               size = t_size * t_size;
            }
            Hel_offsets[el-el_0+1] = Hel_offsets[el-el_0] + size;
         }
         Hel_data.SetSize(Hel_offsets[nel]);
      }

      if (batched_asm)
      {
         ComputeElementsHBatched(mode, el_0, nel, na, nd, nf, nc, AiBt_all,
                                 face_map, ws, Hel_data, cc);
      }
      else
      {
         real_t * const Hbuf =
            (Hel_data.Size() > 0) ? Hel_data.HostWrite() : NULL;

         const bool thread_h_loop = ThreadHostLoops();
         MFEM_CONTRACT_VAR(thread_h_loop);
         ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
         #pragma omp parallel if (thread_h_loop)
#endif
         {
            // PER THREAD, and that is the whole reason this is a `parallel`
            // region with a `for` inside rather than a `parallel for`: the
            // workspace holds ComputeElementH()'s dense temporaries, and one
            // shared between threads is the race this branch has recorded
            // twice already (SumNLFIntegrator, VectorBlockDiagonalIntegrator).
            // Per CHUNK per thread rather than per element, which is the
            // point -- chunks are hundreds of elements.
            SerialHWorkspace ews;
#ifdef MFEM_USE_OPENMP
            #pragma omp for schedule(dynamic)
#endif
            for (int el = el_0; el < el_1; el++)
            {
               if (trap.Raised()) { continue; }
               try
               {
                  ComputeElementH(el, mode,
                                  Hbuf ? Hbuf + Hel_offsets[el-el_0] : NULL,
                                  ews, prefactored ? &AiBt_all : NULL, cc);
               }
               catch (...) { trap.Capture(); }
            }
         }
         trap.Rethrow();
      }

      if (!assemble) { continue; }

      if (thmap)
      {
         // No HostRead() here, and that is the transfer this mode exists to
         // remove: the blocks stay where the face-pair kernel left them and
         // the CSR data is written in place. Nothing per chunk is host work.
         ScatterElementsHBatched(*thmap, el_0, nel, Hel_data, Hcsr);
         continue;
      }

      // The transfer the scatter needs, and the only one this route takes per
      // chunk. It is what a device-resident assembly of H would have to
      // remove, and removing it means a different scatter -- see
      // SetAssemblyMode() on why the sparse one cannot even be threaded.
      const real_t * const Hbuf_r = Hel_data.HostRead();

      for (int el = el_0; el < el_1; el++)
      {
         ScatterElementH(el, Hbuf_r + Hel_offsets[el-el_0], *H_, hws);
      }
   }


   if (batched_asm)
   {
      // THE copy back, moved to after the loop rather than before it. The
      // face pairs read the local blocks on the device; what still needs them
      // on the host is everything downstream -- the per-element MultInv() the
      // reduced and NPC routes call, and the raw-pointer readers of the
      // offset arrays. The comment on the other branch is the whole argument
      // for why it is unconditional.
      //
      // **AiBt_all is deliberately NOT read back here, and it was.** It is a
      // local of this routine (declared above, dead at the closing brace) and
      // the only host reader of it anywhere is ComputeElementH(), which is
      // the OTHER branch -- so on this path the call moved na*nd*NE doubles
      // down for nobody. 5.3 MB per gradient at order 2 on 64x64. The
      // !batched_asm branch keeps its own read and needs it.
      //
      // **And it takes nothing over, for the reason of the other branch.**
      // It used to, and on the fully batched NPC route the next batched
      // solve then uploaded A's factors, the Schur block and both pivot
      // arrays that no one had written (meq: about twice per Newton step).
      //
      // **Nor does it read the factors back.** Their only host readers are
      // the per-element MultInv() and MultInvBlocked(), whose loops sync for
      // themselves; on the batched branches the next reader is a kernel.
      // meq: 24 MB of a run's 38 MB down, D's factors at every gradient and
      // A's once. The face blocks are still read: ReduceRHS() and
      // ReconstructTotalFlux() index them raw on every route.
      //
      // **Nor, any more, the face blocks and Bnl.** A live face term and the
      // flux law write E, G, H and Bnl on the device every gradient, and this
      // sent them back every gradient for host readers that do not run in an
      // NPC Newton step -- ReconstructTotalFlux() reads only Ct. The readers
      // take them now; see FaceBlocksToHost().
      SyncLocalBlocksToHost(LB_NONE, LB_FLUX | LB_POT | LB_FACTORS | LB_FACE
                            | LB_BNL);
   }

   // Everything past here finalizes the assembled matrix, and there is none
   // in GradientMode::MatrixFree: the loop above did the factorisation, which
   // is the whole of what that mode wanted.
   if (!assemble) { return; }

   if (thmap)
   {
      // Hand H_'s own Memory the flags the scatter left on the view.
      H_->GetMemoryData().Sync(Hcsr.GetMemory());

      // **The values stay where the scatter left them.** The two operations
      // that used to force them down -- SetDiagIdentity() here and the
      // caller's EliminateRow() loop -- are HDGTraceDiagIdentity() and
      // HDGTraceEliminateRows(), so neither needs a host copy.
      //
      // What consumes the matrix decides the rest, and every consumer in this
      // tree synchronises itself: cuDSS takes device pointers, UMFPackSolver
      // goes through HostReadI/J/Data, and SparseMatrix::Gauss_Seidel_forw()'s
      // finalized branch is HostRead/HostReadWrite throughout. A consumer
      // that indexes I, J or A through Memory::operator[] instead would read
      // a stale host copy, and Device("debug") is what names one. One did:
      // EliminateTraceTrueDofs() on the linear route, which now syncs first.
      //
      // Nothing to finalize: the matrix was built as a CSR. Nor is there a
      // diagonal to force -- a face is its own neighbour, so every row's
      // block for its own face is present and carries the diagonal, which is
      // what the SearchRow() loop below is for. BuildTraceHMap() refuses the
      // policies whose pattern is not the structural one.
      MFEM_ASSERT(diag_policy == DIAG_ONE || diag_policy == DIAG_ZERO, "");
   }
   else if (diag_policy == DIAG_ONE || diag_policy == DIAG_ZERO)
   {
      // put zeroes on the diagonal
      for (int i = 0; i < H_->Height(); i++)
      {
         H_->SearchRow(i, i);
      }
      H_->Finalize(0);
   }
   else
   {
      H_->Finalize(skip_zeros);
   }

   if (!ParallelC())
   {
      const SparseMatrix *cP = c_fes.GetConformingProlongation();
      if (cP)
      {
         if (H_->Height() != cP->Width())
         {
            SparseMatrix *cH = mfem::RAP(*cP, *H_, *cP);
            H_.reset(cH);
         }
      }

      // ensure diagonal is non-zero
      if (diag_policy == DIAG_ONE)
      {
         // On the device when the batched assembly put it there, and on the
         // host otherwise: the serial route builds this matrix as a linked
         // list and finalises it on the host, where a device pass would cost
         // two transfers to touch the diagonal.
         HDGTraceDiagIdentity(*H_, thmap != NULL);
      }
   }
}

#ifdef MFEM_USE_MPI
void MixedSystemHybridization::ComputeParH(ComputeHMode mode,
                                           std::unique_ptr<SparseMatrix> &H_, OperatorHandle &pH_) const
{
   ComputeH(mode, H_);

   if (!ParallelC())
   {
      pH_.Reset(H_.get(), false);
   }
   else // parallel
   {
      OperatorHandle dH(pH_.Type()), pP(pH_.Type());
      dH.MakeSquareBlockDiag(c_pfes->GetComm(), c_pfes->GlobalVSize(),
                             c_pfes->GetDofOffsets(), H_.get());
      // TODO - construct Dof_TrueDof_Matrix directly in the pS format
      pP.ConvertFrom(c_pfes->Dof_TrueDof_Matrix());
      pH_.MakePtAP(dH, pP);
      dH.Clear();
      pP.Clear();
      H_.reset();

      if (diag_policy == DIAG_ONE)
      {
         MFEM_ASSERT(pH_.Type() == Operator::Hypre_ParCSR,
                     "Fix of the diagonal is implemented only for HypreParMatrix");
         pH_.As<HypreParMatrix>()->EliminateZeroRows();
      }
   }
}
#endif //MFEM_USE_MPI

void MixedSystemHybridization::GetCtFaceMatrix(
   int f, int side, DenseMatrix &Ct_) const
{
   int el1, el2;
   fes.GetMesh()->GetFaceElements(f, &el1, &el2);

   const int c_size = c_fes.GetFaceElement(f)->GetDof() * c_fes.GetVDim();
   const int f_size_1 = Af_f_offsets[el1+1] - Af_f_offsets[el1];

   if (side == 0)
   {
      Ct_.Reset(const_cast<real_t*>(&Ct_data[Ct_offsets[f]]), f_size_1, c_size);
   }
   else
   {
      MFEM_ASSERT(el2 >= 0, "Invalid element");
      const int f_size_2 = Af_f_offsets[el2+1] - Af_f_offsets[el2];
      Ct_.Reset(const_cast<real_t*>(&Ct_data[Ct_offsets[f] + f_size_1*c_size]),
                f_size_2, c_size);
   }
}

void MixedSystemHybridization::GetEFaceMatrix(
   int f, int side, DenseMatrix &E) const
{
   int el1, el2;
   fes.GetMesh()->GetFaceElements(f, &el1, &el2);

   const int c_size = c_fes.GetFaceElement(f)->GetDof() * c_fes.GetVDim();
   const int d_size_1 = Df_f_offsets[el1+1] - Df_f_offsets[el1];

   if (side == 0)
   {
      E.Reset(&E_data[E_offsets[f]], d_size_1, c_size);
   }
   else
   {
      MFEM_ASSERT(el2 >= 0, "Invalid element");
      const int d_size_2 = Df_f_offsets[el2+1] - Df_f_offsets[el2];
      E.Reset(&E_data[E_offsets[f] + d_size_1*c_size], d_size_2, c_size);
   }
}

void MixedSystemHybridization::GetGFaceMatrix(
   int f, int side, DenseMatrix &G) const
{
   int el1, el2;
   fes.GetMesh()->GetFaceElements(f, &el1, &el2);

   const int c_size = c_fes.GetFaceElement(f)->GetDof() * c_fes.GetVDim();
   const int d_size_1 = Df_f_offsets[el1+1] - Df_f_offsets[el1];

   if (side == 0)
   {
      G.Reset(G_data.GetData() + G_offsets[f], c_size, d_size_1);
   }
   else
   {
      MFEM_ASSERT(el2 >= 0, "Invalid element");
      const int d_size_2 = Df_f_offsets[el2+1] - Df_f_offsets[el2];
      G.Reset(G_data.GetData() + G_offsets[f] + d_size_1*c_size, c_size, d_size_2);
   }
}

void MixedSystemHybridization::GetHFaceMatrix(int f, DenseMatrix &H) const
{
   const int c_size = c_fes.GetFaceElement(f)->GetDof() * c_fes.GetVDim();

   H.Reset(&H_data[H_offsets[f]], c_size, c_size);
}

void MixedSystemHybridization::GetCtSubMatrix(int el, const Array<int> &c_dofs,
                                              DenseMatrix &Ct_l) const
{
   const int hat_offset = hat_offsets[el  ];
   const int hat_size = hat_offsets[el+1] - hat_offset;
   const int f_size = Af_f_offsets[el+1] - Af_f_offsets[el];

   Array<int> vdofs;
   fes.GetElementVDofs(el, vdofs);

   Ct_l.SetSize(f_size, c_dofs.Size());
   Ct_l = 0.;

   int i = 0;
   for (int row = hat_offset; row < hat_offset + hat_size; row++)
   {
      if (hat_dofs_marker[row] == 1) { continue; }
      const int ncols = Ct->RowSize(row);
      const int *cols = Ct->GetRowColumns(row);
      const real_t *vals = Ct->GetRowEntries(row);
      for (int j = 0; j < c_dofs.Size(); j++)
      {
         const int cdof = (c_dofs[j]>=0)?(c_dofs[j]):(-1-c_dofs[j]);
         for (int col = 0; col < ncols; col++)
            if (cols[col] == cdof)
            {
               real_t val = vals[col];
               Ct_l(i,j) = (c_dofs[j] >= 0)?(+val):(-val);
               break;
            }
      }
      i++;
   }
}

void MixedSystemHybridization::Mult(const Vector &x, Vector &y) const
{
   MFEM_VERIFY(bfin, "MixedSystemHybridization must be finalized");

   /* Stated as a check rather than as a convention, for the reason on the
      size announcement at the end of Finalize(): this operator is in the
      trace's TRUE unknowns, the two sizes coincide on a conforming mesh, and
      a caller that got it wrong read PAST the end of its own vectors rather
      than failing. Two comparisons a residual evaluation is a cheap price
      for that. */
   MFEM_VERIFY(x.Size() == Width() && y.Size() == Height(),
               "the reduced trace operator is " << Height() << " long and "
               "was handed x of " << x.Size() << " and y of " << y.Size()
               << ". Size a trace vector from this operator, or from the "
               "reduced right-hand side ReduceRHS() produces.");

   if (H)
   {
      H->Mult(x, y);
      return;
   }

   /* A restricted flux reaches HERE, and it works. This is the NONLINEAR
      reduced route -- NPC never enters it, reaching the trace through
      NPCResidual()/NPCGradient() instead -- and it used to refuse a flux
      carrying fewer components than the mesh has dimensions, on the grounds
      that nothing had run it.

      Something has now. The refusal was policy and not a defect: the two
      restricted integrators assemble blocks this route eliminates by the same
      algebra, which is what the entry guessed, and the measurement is on
      CheckRestrictedFluxConfiguration(), whose matching refusal for the
      LINEAR reduced route went at the same time. The discriminator worth
      knowing from here is that the two routes agree on a WRONG answer -- the
      `-fc x` arm, which restricts the flux to the direction the problem does
      not diffuse in -- and not merely on the exact one. */

   /* ParMultNL() rather than MultNL(), and the name is the only parallel
      thing about it: it is the wrapper that prolongs @a x from the trace's
      TRUE unknowns to the constraint space's VDOFs, runs the element loop
      there, and restricts the result back with the transpose. MultNL()
      addresses the trace by c_fes.GetFaceVDofs() throughout, so a VDOF-long
      vector is the only thing it can be handed.

      This site called it directly, and that is right only while the trace
      prolongation is NULL. **It is not null on a nonconforming mesh**, and
      the reason is easy to miss: DG_Interface_FECollection derives from
      RT_FECollection and so reports GetContType() == NORMAL rather than
      DISCONTINUOUS, so FiniteElementSpace::BuildConformingInterpolation()
      does not take its early exit for a DG trace. Measured on
      data/amr-quad.mesh with one uniform refinement at order 3: the trace
      space is VSize 1056, TrueVSize 928, cP non-null. The element loop then
      indexed a 928-long vector with numbers drawn from 1056 -- valgrind
      names five invalid reads eight bytes past the block, and the run dies
      on IsFinite(norm) inside NewtonSolver.

      Nothing covered it: grouping the _nc_ references by their options,
      every nonlinear one is NOT hybridized and every hybridized one is
      linear, so nonconforming + hybridized + nonlinear had never been run.
      ComputeSolution() has always gone through the wrapper, so the recovery
      half of the same solve was already right.

      **AND THE OPERATOR'S ADVERTISED SIZE DID NOT FOLLOW.** Written here as
      still open, in the same commit that closed it at the end of
      Finalize() -- withdrawn in place rather than deleted, because the
      paragraph that stood here told a reader the fix was somebody else's
      job. Height() and Width() are Hybridization's, set once in its
      constructor to c_fes.GetVSize(), while everything this routine
      consumes and produces is in TRUE dofs; Finalize() now takes the size
      from the trace prolongation and the check at the top of this routine
      holds callers to it. The measurement, the three control arms and the
      coverage gap are there, and the fix is on the trunk. */
   ParMultNL(MultNlMode::Mult, mixed_system_rhs, x, y);

   // Essential trace dofs. There is no assembled matrix on this path to move
   // columns out of, so the constraint is carried the way NonlinearForm
   // carries one: the values ride in @a x, the residual is zero on those rows,
   // the gradient has a unit diagonal there, and Newton therefore leaves them
   // alone. The reduced right-hand side is zeroed to match in
   // EliminateTraceTrueDofsInRHS(). Inert unless SetEssentialBC() was called.
   y.SetSubVector(ess_tdof_list, 0.);
}

Operator &MixedSystemHybridization::GetGradient(const Vector &x) const
{
   MFEM_VERIFY(bfin, "MixedSystemHybridization must be finalized");

   if (H) { return *H; }

   return ReducedGradient(MultNlMode::Grad, x);
}

/** @brief `D[offset + k] += c[k]` for the @a c.Size() entries of one
    element's block, run where @a use_dev says. A free function and not a
    member, because nvcc refuses an extended lambda inside a private member
    function. */
static void HDGAddElementBlock(Vector &D, int offset, const Vector &c,
                               bool use_dev)
{
   const int n = c.Size();
   const auto d_c = c.Read(use_dev);
   auto d_D = D.ReadWrite(use_dev) + offset;
   mfem::forall_switch(use_dev, n, [=] MFEM_HOST_DEVICE (int k)
   {
      d_D[k] += d_c[k];
   });
}

void MixedSystemHybridization::AddNextGradientCorrection(int el,
                                                         const DenseMatrix &dD)
{
   MFEM_VERIFY(el >= 0 && el < fes_p.GetNE(),
               "AddNextGradientCorrection(): element " << el
               << " is not one of this mesh's " << fes_p.GetNE());
   MFEM_VERIFY(dD.Height() == dD.Width(),
               "AddNextGradientCorrection(): the block is " << dD.Height()
               << "x" << dD.Width() << ", not square");
   grad_corr_el.Append(el);
   grad_corr_val.emplace_back(dD.Height() * dD.Width());
   Vector &c = grad_corr_val.back();
   c.UseDevice(true);
   std::copy(dD.HostRead(), dD.HostRead() + c.Size(), c.HostWrite());
}

void MixedSystemHybridization::ApplyNextGradientCorrections(
   MultNlMode mode) const
{
   if (grad_corr_el.Size() == 0) { return; }

   // Each check empties the queue before it fires, so that a caller who
   // catches the error does not carry the corrections into the next step.
   if (mode != MultNlMode::GradAtFields)
   {
      ClearNextGradientCorrections();
      MFEM_ABORT("a gradient correction is consumed by NPCGradient() only");
   }
   if (lop_type == LocalOpType::FluxNL || Df_data.Size() == 0)
   {
      ClearNextGradientCorrections();
      MFEM_ABORT("no assembled potential block for a gradient correction to "
                 "join (LocalOpType::FluxNL, or no potential mass)");
   }

   // Run where D already is: on the device after NonlinearGradientBatched(),
   // on the host after the element loop. HDGTraceEliminateRows() asks the same
   // question for the same reason. Moving D for one block would be a
   // whole-array transfer.
   const bool use_dev = Df_data.GetMemory().DeviceIsValid();
   for (int i = 0; i < grad_corr_el.Size(); i++)
   {
      const int el = grad_corr_el[i];
      const int nd = Df_f_offsets[el+1] - Df_f_offsets[el];
      if (grad_corr_val[i].Size() != nd*nd)
      {
         const int got = grad_corr_val[i].Size();
         ClearNextGradientCorrections();
         MFEM_ABORT("gradient correction on element " << el << " has " << got
                    << " entries against the potential block's " << nd*nd);
      }
      HDGAddElementBlock(Df_data, Df_offsets[el], grad_corr_val[i], use_dev);
   }
   ClearNextGradientCorrections();
}

Operator &MixedSystemHybridization::ReducedGradient(MultNlMode mode,
                                                    const Vector &x_tr,
                                                    bool ad_external) const
{
   return ReducedGradient(mode, x_tr, ad_external, false);
}

Operator &MixedSystemHybridization::ReducedGradient(MultNlMode mode,
                                                    const Vector &x_tr,
                                                    bool ad_external,
                                                    bool faces_external) const
{
   if (!Df_data.Size()) { AllocD(); }// D is resetted in ConstructGrad()
   if (!E_data.Size() || !G_data.Size()) { AllocEG(); }// E and G are rewritten
   if (!H_data.Size()) { AllocH(); }
   else if (c_nlfi_p || c_nlfi)
   {
      // H is resetted here for additive double side integration -- to the
      // FROZEN half when there is one, which is the same statement as
      // `H_data = 0.` whenever there is not.
      if (H_lin_data.Size() == H_data.Size()) { H_data = H_lin_data; }
      else { H_data = 0.; }
   }

   Vector y;//dummy
   BlockVector zero_b;
   const BlockVector &b = (mode == MultNlMode::GradAtFields)
                          ? (ZeroLoad(zero_b, false), zero_b) : mixed_system_rhs;
   // ParMultNL(), for the reason on Mult(): @a x_tr is in the trace's true
   // unknowns and the element loop reads VDOFs. This is the fourth site, and
   // the one the trunk does not have -- NPC reaches the gradient here.
   ParMultNL(mode, b, x_tr, y, ad_external, faces_external);
   // The live face term from the caller's stabilization seam, AFTER the
   // reset of H above (which it adds onto) and before the corrections and
   // the factorisation, which is where the element loop's own face pass
   // sits. See CanBatchFaceStabilization().
   if (faces_external) { FaceStabGradFinish(); }
   // D is assembled on either route and not yet factored: the one point
   // where a caller's correction can join it. See
   // AddNextGradientCorrection().
   ApplyNextGradientCorrections(mode);

   if (grad_mode == GradientMode::Assembled)
   {
      //assemble gradient matrix
      Grad.reset();
      ComputeH(ComputeHMode::Gradient, Grad);
      // Rows only. The columns could be eliminated too, but they need not be --
      // the correction is zero on these dofs, so their columns contribute
      // nothing -- and EliminateRowCol() would demand a structurally symmetric
      // matrix, which the reduced gradient is not.
      //
      // As ONE kernel over the essential rows when the matrix came from the
      // batched trace assembly, which is what keeps it device-resident:
      // SparseMatrix::EliminateRow() reaches I, J and A through
      // Memory::operator[], so the per-row loop would drag the whole CSR to
      // the host and cuDSS would push it straight back. The rows are disjoint
      // so there is nothing to reduce. Same arithmetic, and the original is
      // named in HDGTraceEliminateRows() so the two can be diffed.
      //
      // **Both operands of that loop are indexed RAW**, so both have to be
      // owned here: Array<int>::operator[] on the list, and EliminateRow()
      // reaching I, J and A through Memory::operator[]. Array<int>::Read()
      // defaults to on_dev = true and SetSubVector(ess_tdof_list, ...) hands
      // the list to a kernel, which is how it gets marked device-valid --
      // the same shape SyncLocalBlocksToHost() records for the offset
      // arrays. Device("debug") faults in MmuError() here with no line
      // number; CUDA reads a stale copy.
      // One kernel over the essential rows, which are disjoint. It runs
      // where the matrix already is: device-valid when the batched trace
      // assembly built it, host otherwise. Both operands would otherwise be
      // indexed raw -- Array<int>::operator[] on the list and
      // SparseMatrix::EliminateRow() on I, J and A -- and Array<int>::Read()
      // defaults to on_dev = true, so the list can be device-valid whenever
      // SetSubVector(ess_tdof_list, ...) has handed it to a kernel.
      HDGTraceEliminateRows(*Grad, ess_tdof_list, Operator::DIAG_ONE,
                            Grad->GetMemoryData().DeviceIsValid());
      return *Grad;
   }

   // Matrix-free: the same factorisation, none of the assembly. Gradient::Mult
   // then applies H - [C G] M^-1 [C^T; E] one element at a time.
   Grad.reset();
   std::unique_ptr<SparseMatrix> H_unused;
   ComputeH(ComputeHMode::GradientFactorOnly, H_unused);
   MarkEmptyTraceRows();
   pGrad.Reset(new Gradient(*this));
   return *pGrad;
}

bool MixedSystemHybridization::ElementLoopEvaluatesIntegrators() const
{
   return (m_nlfi || m_nlfi_u || m_nlfi_p
           || c_nlfi_p || c_nlfi
           || !boundary_constraint_nonlin_integs.empty()
           || !boundary_constraint_pot_nonlin_integs.empty());
}

bool MixedSystemHybridization::ThreadedLoopEvaluatesIntegrators(
   MultNlMode mode, bool ad_done) const
{
   // GradMult applies the assembled Jacobian and nothing else: MultInv() on
   // factored blocks, and the face term is excluded there by name because
   // ConstructGrad() has already seeded E, G and H with it.
   if (mode == MultNlMode::GradMult) { return false; }

   // Per face, in ConstructGrad() and in LocalNLOperator alike. The two
   // boundary arrays are only reachable today through their c_nlfi_p /
   // c_nlfi branch, so naming them separately refuses nothing extra now and
   // keeps this true if that ever changes.
   const bool face_nl = (c_nlfi_p || c_nlfi
                         || !boundary_constraint_nonlin_integs.empty()
                         || !boundary_constraint_pot_nonlin_integs.empty());

   // Per element.
   const bool elem_nl = (m_nlfi || m_nlfi_u || m_nlfi_p);

   MFEM_ASSERT(ElementLoopEvaluatesIntegrators() == (elem_nl || face_nl),
               "the public worst case must bound the per-mode answer");

   if (mode == MultNlMode::Grad || mode == MultNlMode::GradAtFields)
   {
      // ConstructGrad(). @a ad_done silences the ELEMENT branches only -- it
      // makes them copy Af_lin_data/Df_lin_data -- and the face branches run
      // regardless, which is the half the old predicate could not see.
      return face_nl || (!ad_done && elem_nl);
   }

   // Mult, Sol and AtFields all reach LocalNLOperator, which evaluates the
   // element integrators on every application and the face ones on every
   // face. AtFields does it once per element; Sol does it once per local
   // Newton iteration, which is where this is most expensive and most likely
   // to be running.
   return elem_nl || face_nl;
}

void MixedSystemHybridization::MultNL(MultNlMode mode, const Vector &bu,
                                      const Vector &bp, const Vector &x, Vector &y,
                                      BlockVector *r_local, bool ad_external) const
{
   MultNL(mode, bu, bp, x, y, r_local, ad_external, false);
}

void MixedSystemHybridization::MultNL(MultNlMode mode, const Vector &bu,
                                      const Vector &bp, const Vector &x, Vector &y,
                                      BlockVector *r_local, bool ad_external,
                                      bool faces_external) const
{
   /* @a x is in the constraint space's VDOFs, because that is what this
      routine indexes it by throughout. The vector a solver hands the operator
      is in the trace's TRUE unknowns, which are fewer whenever the space has
      a conforming prolongation -- so every caller goes through ParMultNL(),
      which prolongs.

      Stated as a check rather than as a convention. Three call sites skipped
      the wrapper and were right only on a conforming mesh; on a nonconforming
      one they read past the end of the reduced vector. One comparison a
      residual evaluation is a cheap price for that not being addable again. */
   MFEM_VERIFY(x.Size() == c_fes.GetVSize(),
               "The trace is addressed by VDOFs here and this vector is "
               << x.Size() << " long where the constraint space has "
               << c_fes.GetVSize() << ". Call ParMultNL(), which prolongs.");

   MFEM_ASSERT(mode != MultNlMode::AtFields || r_local,
               "MultNlMode::AtFields has nowhere to put the local residual");
   // The element loop below is host dense work reaching the local blocks
   // through raw pointers, and LocalFactorMode::Batched may have left them on
   // the device. See SyncLocalBlocksToHost() -- and note that this is the
   // matrix-free gradient's whole route to them, which is where it was found.
   //
   // In GradAtFields the loop is ConstructGrad() and nothing else, so the
   // sync takes over only what that can WRITE; every other mode keeps
   // everything. Read off ConstructGrad() and AssembleHDGGrad():
   //  * A only outside PotNL. Under PotNL, A holds the factored LINEAR flux
   //    mass, which nothing after Finalize() rewrites -- the mixed integrator
   //    is skipped for the flux row and every other A write is guarded by
   //    `lop_type != PotNL`; and PotNL admits no c_nlfi, which is the only
   //    face term that adds into A.
   //  * D when there is a mixed integrator (it writes D unconditionally), a
   //    nonlinear face term (AssembleHDGGrad() adds into it), or the blocks
   //    are not the caller's (`!ad_done`: the loop zeroes and assembles D).
   //    Asked on @a ad_external alone because ad_done is decided below, after
   //    this; CopyLinearGradBlocks() takes its own ownership through
   //    HostWrite(), so the only cost of asking early is a sync it did not
   //    need.
   //  * E, G and H only for a nonlinear face term: SeedLinearEG() and
   //    AssembleHDGGrad() are the loop's only writers, and E_lin_data exists
   //    only beside c_nlfi_p.
   //  * Bnl only for a mixed integrator.
   //  * The factors never: the loop factors nothing. ComputeH() does, and
   //    takes them itself.
   // On meq's route -- PotNL, the caller's batched gradient, a linear face
   // constraint -- that is nothing at all, and the factors and D stay on the
   // device between NonlinearGradientBatched() and the batched factorisation.
   unsigned own = LB_ALL;
   if (mode == MultNlMode::GradAtFields)
   {
      // A live face term the caller's seam has written is not the loop's.
      const bool nl_faces = !faces_external &&
                            (c_nlfi_p || c_nlfi
                             || !boundary_constraint_pot_nonlin_integs.empty()
                             || !boundary_constraint_nonlin_integs.empty());
      // On the flux-law route (CanBatchFluxLaw()) the caller's law has
      // written A and the (0,1) block, and the integrand D, on the device:
      // the mixed integrator is then not the loop's either. ad_external
      // beside m_nlfi arises there and nowhere else, because
      // CanBatchNonlinearGradient() refuses m_nlfi.
      const bool law_ext = ad_external && m_nlfi;
      own = LB_NONE;
      if (lop_type != LocalOpType::PotNL && !law_ext) { own |= LB_FLUX; }
      if ((m_nlfi && !law_ext) || nl_faces || !ad_external) { own |= LB_POT; }
      if (nl_faces) { own |= LB_FACE; }
      if (m_nlfi && !law_ext) { own |= LB_BNL; }
      MFEM_VERIFY(!law_ext || own == LB_NONE, "the caller's flux law wrote "
                  "the element blocks but the element loop still has work");

      // **And when that is nothing, so is the loop.** Every write in
      // ConstructGrad() and AssembleHDGGrad() is behind one of the four
      // conditions above, and in GradAtFields the loop does nothing BUT call
      // ConstructGrad() -- it `continue`s past the trace row -- so with none
      // of them it gathers every element's fields, reads them, and writes
      // nothing. On meq's route that was a download of the fields and of
      // every local block per gradient (meq: 9.8 MB of gathers and 21.5 MB
      // of blocks per run), for a pass that changed no bit. The batched face
      // gradient after the loop needs a nonlinear face term, so it is off
      // here too.
      if (own == LB_NONE)
      {
         y = 0.0;
         return;
      }
   }
   // The seam's face term is written only where the loop would otherwise
   // write nothing at all; anywhere else it would be evaluated twice.
   MFEM_VERIFY(!faces_external, "the caller's face stabilization was supplied "
               "but the element loop still has work to do");
   // The sync for the element loop is taken just before it, below the
   // batched residual's returns: taken here, it handed every local block to
   // the host (ownership, LB_ALL) on every batched residual, which reads
   // none of them there -- and the next kernel uploaded them all again (the
   // device-route audit, 2026-11-20). Nothing between here and the loop
   // indexes a local block raw.
   const int NE = fes.GetNE();
   const int dim = fes.GetMesh()->Dimension();

   BlockVector yb;
   if (mode == MultNlMode::Sol)
   {
      yb.Update(y, mixed_system_offsets);
   }
   else
   {
      y = 0.0;
   }

   if (f_2_b.Size() == 0)
   {
      f_2_b = fes.GetMesh()->GetFaceToBdrElMap();
   }

   // NPC's element integrator as ONE kernel for the whole mesh, before the
   // element loop rather than inside it. See CanBatchLocalResidual() for what
   // is admitted and what is not; the element loop below then reads its own
   // slice instead of calling the integrator.
   //
   // The HostRead() is the transfer the offload plan's gate is about: the
   // consumer here is a host element loop, so a kernel landed on its own
   // pays it. Measured on `convdiff -p 2 -o 3 -dg -hb -nld -npc -nls 3 -bam`
   // at 128x128 and reported in the commit; it is a link in a chain that is
   // not yet closed, not a speedup.
   Vector ru_batched;
   const bool batched_lr = (mode == MultNlMode::AtFields)
                           && CanBatchLocalResidual();
   if (batched_lr)
   {
      BuildElementDofMaps();
      Vector u_all(el_u_dofs.Size());
      u_all.UseDevice(true);
      mixed_system_u.GetSubVector(el_u_dofs, u_all);
      HDGMixedConductionResidualBatched(fes, m_nlfi, u_all, ru_batched);
      // Back to the host, AND it has to stop advertising itself as device
      // data. Vector's element-wise operators take
      // `use_dev = UseDevice() || v.UseDevice()`, so a device-flagged slice
      // makes `bu += *elem_flux_row` inside LocalNLOperator a DEVICE
      // operation and leaves bu device-valid -- where every reader after it
      // is host code: B.MultTranspose(), the DenseMatrix AddMults, the
      // subtraction of bu_l.
      //
      // Measured under Device("debug"), and it is not subtle: without the
      // UseDevice(false) the FLUX row of the NPC residual comes out 2.7e-2
      // and 5.0e-2 wrong at orders 1 and 2, against a row norm of 0.29 and
      // 0.34, while the potential and trace rows stay exact to 4.4e-16. A
      // ten per cent error in exactly the one block this kernel writes, and
      // completely invisible with no Device configured -- which is why
      // tests/unit/miniapps/test_debug_device.cpp carries a case for it.
      ru_batched.HostRead();
      ru_batched.UseDevice(false);
   }

   // Serial keeps the original element order exactly, so its answer is the one
   // it always was; threaded walks the colours, and within a colour no two
   // elements share a face. See BuildElementColouring().
   //
   // **AssemblyMode::Batched declines here where Threaded aborts below**, and
   // the two have to be decided in different places because the colouring is
   // built from this flag while the abort needs `ad_done`, which
   // CopyLinearGradBlocks() has not produced yet and which it produces by
   // COPYING. So the question is asked twice, once conservatively: with
   // `ad_done` false ThreadedLoopEvaluatesIntegrators() returns the LARGER of
   // its two answers, which is the safe one to refuse threading on. The cost
   // is that a Batched caller with no promise loses the colouring on a
   // problem where ad_done would have turned the element integrator off --
   // serial, which is where that caller already was.
   const bool threaded =
      ThreadHostLoops()
      && (integ_thread_safe || asm_mode == AssemblyMode::Threaded
          || !ThreadedLoopEvaluatesIntegrators(mode, false));
   if (threaded) { BuildElementColouring(); }
   const int npasses = threaded ? colour_offsets.Size() - 1 : 1;

   // The state-carrying interior-face constraint gradient, for every
   // (element, face) pair at once, instead of one AssembleHDGFaceGrad() and
   // four DenseMatrix::CopyMN() per pair. Decided ONCE here: asking per
   // element would call CanBatchNLFaceGrad(), which walks every face, inside
   // the element loop. It runs AFTER the loop because D carries the element
   // mass Jacobian the loop sets, and only in GradAtFields because that is
   // the mode whose fields survive the loop. See AssembleNLFaceGradBatched().
   const bool batch_nl_faces = (mode == MultNlMode::GradAtFields) &&
                               CanBatchNLFaceGrad();

   // And the element BLOCKS, when ConstructGrad()'s A and D work is a copy.
   // Once per call for the same reason as the line above. Only in the
   // gradient modes: the residual modes do not touch A or D.
   const bool grad_mode_pass = (mode == MultNlMode::GradAtFields ||
                                mode == MultNlMode::GradMult ||
                                mode == MultNlMode::Grad);
   // `ad_external ||` FIRST, and the short circuit is load-bearing:
   // CopyLinearGradBlocks() WRITES A and D, so calling it after a batched
   // gradient has already written D would overwrite the caller's Jacobian
   // with the linear copy -- silently, and only where both routes apply.
   const bool ad_done = grad_mode_pass &&
                        (ad_external || CopyLinearGradBlocks());

   // **The threaded element loop is safe exactly when it evaluates no
   // integrator, and this is where that can first be asked.** It belongs on
   // SetAssemblyMode() by rights -- it is a property of the mode -- and it
   // cannot live there: ad_done comes from CopyLinearGradBlocks(), which
   // reads A_empty, D_empty, the block array sizes and the residual cache,
   // none of which exist until Assemble() has run. This file already records
   // what happens when a predicate is asked before the state it describes.
   //
   // WHY AN INTEGRATOR IS THE DISCRIMINATOR. Everything else in the loop is
   // dense linear algebra on blocks that are already assembled. An integrator
   // call is the one place two threads meet in an object neither of them
   // owns, and MFEM's integrators are not uniformly thread-safe:
   // VectorMassIntegrator, MassIntegrator and DiffusionIntegrator hold their
   // scratch as plain members with no #ifndef MFEM_THREAD_SAFE, where
   // VectorFEMassIntegrator, ConvectionIntegrator and HyperbolicFormIntegrator
   // guard theirs. 67 of the 99 integrator classes that carry scratch are
   // unguarded, and the library cannot tell which is which -- so it refuses,
   // and SetIntegratorsThreadSafe() is how a caller who KNOWS says so.
   //
   // **This predicate replaced `!ad_done`, which was wrong in both
   // directions, and meq is who caught it.** It over-refused, because
   // CopyLinearGradBlocks() also declines for LocalOpType::PotNL and FluxNL
   // -- where the local block is prefactored and ConstructGrad() copies
   // Af_lin_data/Df_lin_data rather than assembling -- which aborted every
   // run of a consumer whose only live integrator was its own reentrant one.
   // And it under-refused, twice: the residual and local-solve modes evaluate
   // the same integrators through LocalNLOperator and were never asked about,
   // and ConstructGrad()'s face branches run whatever the cache did.
   //
   // Measured: `convdiff -p 6 -nl -thr` returns NaN deterministically at two
   // threads and above, from a flux block that is right on one thread and
   // differently wrong on four; `-p 1` and `-p 2` agree with serial to every
   // digit. Serialising every integrator call does NOT repair it, so this
   // refuses rather than locking -- the honest fix is one integrator instance
   // per thread, which MFEM has no facility for.
   //
   // ABORTS rather than falling back to the serial loop, which is
   // SetAssemblyMode()'s own convention: a caller asking for Threaded is
   // asking a performance question, and a silent downgrade answers it wrongly.
   // The alternative to aborting is a Jacobian that is not the derivative of
   // the residual, which NPC turns into a NaN only by luck.
   //
   // ABORT only where a race is POSSIBLE, and warn otherwise. At one thread
   // the mode is provably safe -- measured, the answer is the serial one --
   // and `-thr` at one thread is exactly how a caller checks that the mode is
   // inert before turning it up. Refusing there would refuse the check. The
   // warning is still emitted, because the verdict otherwise depends on an
   // ENVIRONMENT variable: the same binary and the same flags are safe at
   // OMP_NUM_THREADS=1 and corrupt at 2, and a silent pass at one thread
   // would read as a licence for the configuration rather than for the run.
   if (threaded && !integ_thread_safe
       && ThreadedLoopEvaluatesIntegrators(mode, ad_done))
   {
#ifdef MFEM_USE_OPENMP
      const bool can_race = (omp_get_max_threads() > 1);
#else
      const bool can_race = false;
#endif
      MFEM_VERIFY(!can_race,
                  "AssemblyMode::Threaded is unsafe for this problem: this "
                  "element loop evaluates a nonlinear integrator per element "
                  "or per face, so the same integrator object is entered by "
                  "several threads at once. MFEM's integrators are not "
                  "uniformly thread-safe and this silently corrupts the "
                  "Jacobian -- see SetAssemblyMode(). Use "
                  "AssemblyMode::Serial, or, if you have checked that the "
                  "integrators you installed are reentrant, say so with "
                  "SetIntegratorsThreadSafe().");
      static bool warned = false;
      if (!warned)
      {
         warned = true;
         MFEM_WARNING("AssemblyMode::Threaded is unsafe for this problem and "
                      "is running only because there is one thread. It will "
                      "corrupt the Jacobian at OMP_NUM_THREADS > 1; see "
                      "SetAssemblyMode() and SetIntegratorsThreadSafe().");
      }
   }

   // **Bnl_data is sized HERE when the loop is threaded, and not by the
   // first element to write it.** ConstructGrad() allocates it lazily, which
   // inside the region frees the buffer other threads are writing their own
   // (0,1) blocks through, and lets two threads both see it unallocated and
   // both allocate it. gffp, 2026-09-30: 14 glibc arena assertions and a
   // stack smash at eight threads, the first time a flux law that depends on
   // the potential was threaded. This is what ReducedGradient() already does
   // for D, E, G and H. Zero is what an unwritten block holds, so sizing it
   // early changes nothing a reader sees: every reader consults Bnl_empty,
   // which stays true until an element writes.
   if (threaded && m_nlfi
       && (mode == MultNlMode::Grad || mode == MultNlMode::GradAtFields)
       && Bnl_data.Size() != Bf_offsets.Last())
   {
      Bnl_data.SetSize(Bf_offsets.Last());
      Bnl_data = 0.;
   }

   // Bg_data likewise, for the same reason -- gffp's case was this one, an
   // interpolatory-style (1,0) block under LocalOpType::PotNL. Seeded with
   // the LINEAR block, as ConstructGrad() seeds it and for the reason it
   // gives there, and re-seeded on every call while Bg_empty holds: a thread
   // that reads the flag stale leaves its element's block as the seed, so
   // the seed must be the current Bf_data and not the one of an earlier call
   // that a moving coefficient has since rewritten.
   if (threaded && m_nlfi
       && (mode == MultNlMode::Grad || mode == MultNlMode::GradAtFields)
       && Bg_empty)
   {
      Bg_data.SetSize(Bf_offsets.Last());
      Bg_data = Bf_data;
   }

   // Tier 1: the nonlinear interior-face constraint's RESIDUAL for every face
   // at once, after the loop, exactly as batch_nl_faces does for the
   // gradient. Decided once here for the same reason -- asking per element
   // would walk every face inside the element loop.
   const bool batch_nl_res =
      (mode == MultNlMode::AtFields) && r_local && CanBatchNLFaceResidual();

   // **The whole element loop, when there is no nonlinearity in it.** This
   // was the offload plan's largest open item: MultNL()'s loop is the one
   // stage that had no batched counterpart, it runs once per NPC residual,
   // and it is what made host ownership of Ct, E, G, H and the local blocks
   // mandatory. See LinearResidualBatched().
   if (mode == MultNlMode::AtFields && r_local
       && LinearResidualBatched(x, bu, bp, *r_local, y))
   {
      return;
   }
   // The element loop compensated: the linear rows as the batched route
   // forms them, the integrators evaluated per element and folded in.
   if (compensated_residual && mode == MultNlMode::AtFields && r_local
       && CompensatedElementResidual(x, bu, bp, *r_local, y, threaded))
   {
      return;
   }
   // Refused rather than quietly not done.
   MFEM_VERIFY(!(compensated_residual && mode == MultNlMode::AtFields
                 && r_local),
               "SetCompensatedResidual() is on, but this NPC residual takes "
               "the element loop in a configuration it does not compensate. "
               "It applies where CanBatchLinearResidual() or "
               "CanCompensateElementLoop() holds, or CanBatchNonlinearResidual() "
               "through the caller-integrand NPCResidual().");
   SyncLocalBlocksToHost(own);

   for (int pass = 0; pass < npasses; pass++)
   {
      const int i0 = threaded ? colour_offsets[pass] : 0;
      const int i1 = threaded ? colour_offsets[pass+1] : NE;

      ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
      #pragma omp parallel if (threaded)
#endif
      {
         // Per THREAD, not per element: the same reuse the serial loop got
         // from declaring these once, without the sharing.
         DenseMatrix H;
         BlockVector x_l;
         Array<int> c_dofs;
         Array<int> c_offsets;
         Array<int> faces, oris;
         Vector bu_l, bp_l, u_l, p_l, y_l;
         Vector ru_int;
         Vector mi_wk;   ///< MultInv()'s one temporary, hoisted above the loop
         /// LocalResidual()'s two output rows. Declared per element until
         /// DHAT put 1,548 malloc/free pairs on the two
         /// `Vector::operator=`s that fill them -- operator= calls SetSize(),
         /// which reallocates only when GROWING, so the cost was entirely
         /// that the destination was a fresh Vector every element. Here they
         /// are warm from the second element on. Per THREAD, being inside the
         /// parallel region and above the `omp for`.
         Vector ru_l, rp_l;
         /// The trace face loop's output row, and the block integrator's
         /// argument arrays. Declared per FACE per element until DHAT put
         /// 2,880 malloc/free pairs on `elvec.SetSize(ndofs)` inside
         /// HDGDiffusionIntegrator -- an allocation the frame attributes to
         /// the integrator and that in fact belongs to this caller, because
         /// the destination was a fresh Vector every face. One serves both
         /// branches below: c_nlfi_p and c_nlfi are mutually exclusive by
         /// construction (each SetConstraintIntegrators() overload resets the
         /// others), and even were they not, the two uses are sequential.
         Vector GpHx_l;
         Array<const FiniteElement*> gp_fe_arr;
         Array<const Vector*> gp_x_arr;
         Array<Vector*> gp_y_arr;
         Array<int> u_vdofs, p_dofs;
         TransWorkspace ws;

#ifdef MFEM_USE_OPENMP
         #pragma omp for schedule(dynamic)
#endif
         for (int i = i0; i < i1; i++)
         {
            if (trap.Raised()) { continue; }
            try
            {
               const int el = threaded ? colour_order[i] : i;
               //Load RHS

               if (mode != MultNlMode::GradMult && mode != MultNlMode::GradAtFields)
               {
                  GetFDofs(el, u_vdofs);
                  bu.GetSubVector(u_vdofs, bu_l);

                  fes_p.GetElementVDofs(el, p_dofs);
                  bp.GetSubVector(p_dofs, bp_l);
                  if (bsym)
                  {
                     //In the case of the symmetrized system, the sign is oppposite!
                     bp_l.Neg();
                  }
               }
               else
               {
                  // GradMult has no right-hand side, and GradAtFields does not read
                  // one: ConstructGrad() ignores it. Both still need the dof lists,
                  // GradAtFields because that is how it reaches the retained fields.
                  GetFDofs(el, u_vdofs);
                  fes_p.GetElementVDofs(el, p_dofs);
                  bu_l.SetSize(Af_f_offsets[el+1] - Af_f_offsets[el]);
                  bu_l = 0.;
                  bp_l.SetSize(Df_f_offsets[el+1] - Df_f_offsets[el]);
                  bp_l = 0.;
               }

               switch (dim)
               {
                  case 1:
                     fes.GetMesh()->GetElementVertices(el, faces);
                     break;
                  case 2:
                     fes.GetMesh()->GetElementEdges(el, faces, oris);
                     break;
                  case 3:
                     fes.GetMesh()->GetElementFaces(el, faces, oris);
                     break;
               }

               c_offsets.SetSize(faces.Size()+1);
               c_offsets[0] = 0;
               for (int f = 0; f < faces.Size(); f++)
               {
                  const int c_size = c_fes.GetFaceElement(faces[f])->GetDof() * c_fes.GetVDim();
                  c_offsets[f+1] = c_offsets[f] + c_size;
               }

               x_l.Update(c_offsets);
               for (int f = 0; f < faces.Size(); f++)
               {
                  c_fes.GetFaceVDofs(faces[f], c_dofs);
                  x.GetSubVector(c_dofs, x_l.GetBlock(f));
               }

               // bu - C^T x
               for (int f = 0; f < faces.Size(); f++)
               {
                  int el1, el2;
                  fes.GetMesh()->GetFaceElements(faces[f], &el1, &el2);
                  DenseMatrix Ct;
                  GetCtFaceMatrix(faces[f], el1 != el, Ct);

                  const Vector &x_f = x_l.GetBlock(f);

                  Ct.AddMult_a(-1., x_f, bu_l);

                  //bp - E x
                  if (c_bfi_p || mode == MultNlMode::GradMult)
                  {
                     DenseMatrix E;
                     GetEFaceMatrix(faces[f], el1 != el, E);

                     E.AddMult_a(-1., x_f, bp_l);
                  }
               }

               if (mode != MultNlMode::GradMult)
               {
                  if (mode == MultNlMode::AtFields || mode == MultNlMode::GradAtFields)
                  {
                     // NPC. The fields are Newton state and arrive in mixed_system_u/mixed_system_p;
                     // nothing here solves, substitutes or linearises. That is the
                     // whole difference from every other mode, and it is why NPC has no
                     // local nonlinear iteration to globalise.
                     mixed_system_u.GetSubVector(u_vdofs, u_l);
                     mixed_system_p.GetSubVector(p_dofs, p_l);

                     if (mode == MultNlMode::GradAtFields)
                     {
                        ConstructGrad(el, faces, ws, x_l, u_l, p_l,
                                      batch_nl_faces, ad_done);
                        continue;
                     }

                     // The local rows of F, at exactly these fields. bu_l already
                     // carries -C^T x from the loop above and LocalNLOperator supplies
                     // E x on the potential row, so between them the trace coupling
                     // appears once on each row.
                     if (batched_lr)
                     {
                        // MakeRef and not `ru_int = Vector(ptr, n)`: Vector has a
                        // move assignment, so a prvalue on the right ALIASES the
                        // pointer and everything done to the left-hand side is
                        // written back through it. This is a read-only view and
                        // MakeRef says so.
                        ru_int.MakeRef(ru_batched, Af_f_offsets[el],
                                       u_vdofs.Size());
                        // Memory::MakeAlias() inherits the base's USE_DEVICE
                        // flag, so this is belt as well as braces -- see the
                        // note where ru_batched is filled.
                        ru_int.UseDevice(false);
                     }
                     LocalResidual(el, faces, x_l, bu_l, bp_l, u_l, p_l, ru_l, rp_l,
                                   ws, batched_lr ? &ru_int : NULL, batch_nl_res);
                     r_local->GetBlock(0).AddElementVector(u_vdofs, ru_l);
                     r_local->GetBlock(1).AddElementVector(p_dofs, rp_l);
                     // and fall through to the trace row, which is the same assembly
                     // every other mode uses.
                  }
                  else
                  {
                     //local u
                     if (mixed_system_u.Size() > 0)
                     {
                        //load the initial guess from the non-reduced solution vector
                        mixed_system_u.GetSubVector(u_vdofs, u_l);
                     }
                     else
                     {
                        u_l.SetSize(u_vdofs.Size());
                        u_l = 0.;//initial guess?

                     }

                     //local p
                     if (mixed_system_p.Size() > 0)
                     {
                        //load the initial guess from the non-reduced solution vector
                        mixed_system_p.GetSubVector(p_dofs, p_l);
                     }
                     else
                     {
                        p_l.SetSize(p_dofs.Size());
                        p_l = 0.;//initial guess?
                     }

                     //(A^-1 - A^-1 B^T S^-1 B A^-1) (bu - C^T sol)
                     MultInvNL(el, bu_l, bp_l, x_l, u_l, p_l, ws);
                  }

                  if (mode == MultNlMode::Sol)
                  {
                     yb.GetBlock(0).SetSubVector(u_vdofs, u_l);
                     yb.GetBlock(1).SetSubVector(p_dofs, p_l);
                     continue;
                  }
                  else if (mode == MultNlMode::Grad)
                  {
                     ConstructGrad(el, faces, ws, x_l, u_l, p_l, false, ad_done);
                     continue;
                  }
               }
               else
               {
                  // (A^-1 - A^-1 B^T S^-1 B A^-1) (bu - C^T sol), with the Jacobian's
                  // (0,1) block -- this is a gradient application, so d(flux
                  // residual)/dp belongs in it. Passing the linear -/+B^T alone is what
                  // made the matrix-free gradient disagree with the assembled one
                  // whenever the flux law depended on the potential.
                  MultInv(el, bu_l, bp_l, u_l, p_l, true, &mi_wk);
               }

               // C u_l
               for (int f = 0; f < faces.Size(); f++)
               {
                  int el1, el2;
                  fes.GetMesh()->GetFaceElements(faces[f], &el1, &el2);
                  DenseMatrix Ct;
                  GetCtFaceMatrix(faces[f], el1 != el, Ct);

                  const Vector &x_f = x_l.GetBlock(f);

                  y_l.SetSize(x_f.Size());
                  /* A BOUNDARY-CONDITION row carries no flux constraint; see
                     SetTraceBCAttributes(). The block is still read for its
                     SHAPE, and C^T is untouched on the flux row above. */
                  if (TraceRowIsBC(faces[f])) { y_l = 0.; }
                  else { Ct.MultTranspose(u_l, y_l); }

                  //G p_l + H x_l
                  if (c_bfi_p || mode == MultNlMode::GradMult)
                  {
                     //linear
                     DenseMatrix G;
                     GetGFaceMatrix(faces[f], el1 != el, G);

                     G.AddMult(p_l, y_l);

                     //integrate the face contrbution only on one (first) side
                     if (el1 == el)
                     {
                        GetHFaceMatrix(faces[f], H);
                        H.AddMult(x_f, y_l);
                     }
                  }

                  // And the LIVE half, when one sits beside the frozen one. An
                  // `else` here was right while the two slots were exclusive and
                  // is a silent drop once they are not: each supplies a
                  // different part of the same face term. GradMult is excluded
                  // because there the blocks above ARE the assembled gradient
                  // and already carry both -- ConstructGrad() seeded them.
                  if (mode != MultNlMode::GradMult && (c_nlfi_p || c_nlfi))
                  {
                     /* **A nonconforming MASTER face is visited once per slave
                        sub-face.** The coarse element's face list holds the
                        master, and the face term lives on the slaves -- so the
                        integrator is evaluated on each of them, at the master
                        trace restricted to it, with the slave's own
                        transformation and trace element, and each trace row is
                        carried back to the master's dofs with `I^T`. That is the
                        residual counterpart of AssembleNCSlaveEGFaceMatrix(),
                        and it shares GetNCSlaveTransfer() with it so the two
                        routes cannot build the transfer two different ways.

                        The LINEAR blocks above want none of this: ConstructC()
                        and AssemblePotHDGFaces() have already compounded the
                        coarse side onto the master's dofs, so Ct, E, G and H
                        there are in the master's numbering and are read with the
                        master's own trace block. H on a master slot is zero by
                        the same construction -- the linear route leaves the
                        trace-trace block on the slave, where the FINE element
                        applies all of it.

                        Every other face takes one pass with `nc_master` false
                        and is bit-for-bit the loop this replaced. */
                     Array<int> &nc_slaves = ws.nc_slaves;
                     const bool nc_master = GetNCMasterSlaves(faces[f], nc_slaves);
                     const int n_sub = nc_master ? nc_slaves.Size() : 1;

                     for (int s = 0; s < n_sub; s++)
                     {
                        const int face_s = nc_master ? nc_slaves[s] : faces[f];
                        FaceElementTransformations *FTr_s = NULL;
                        if (nc_master)
                        {
                           FTr_s = SetupNCSlaveFace(face_s, x_f, ws.nc_I, ws.nc_x,
                                                    ws.nc_face, ws.nc_f1, ws.nc_f2);
                           ws.nc_y.SetSize(ws.nc_I.Height());
                           ws.nc_y = 0.;
                        }
                        const Vector &x_s = nc_master ? ws.nc_x : x_f;
                        Vector &y_s = nc_master ? ws.nc_y : y_l;
                        //nonlinear
                        if (c_nlfi_p)
                        {
                           int type = NonlinearFormIntegrator::HDGFaceType::CONSTR
                                      | NonlinearFormIntegrator::HDGFaceType::FACE;

                           FaceElementTransformations *FTr = FTr_s;
                           if (!FTr) { FTr = GetFaceTransformation(face_s, ws); }

                           if (FTr->Elem2No >= 0 && batch_nl_res)
                           {
                              // left to AssembleNLFaceResidualBatched()
                           }
                           else if (FTr->Elem2No >= 0)
                           {
                              //interior
                              if (FTr->Elem1No != el) { type |= 1; }

                              // Cleared before every call: GpHx_l is shared
                              // scratch now, so it carries the last face's size in.
                              // A fresh local arrived at size 0, and the `Size() > 0`
                              // test below -- and `y_s += GpHx_l`'s own size check --
                              // both depend on that. SetSize(0) keeps the buffer.
                              GpHx_l.SetSize(0);

                              c_nlfi_p->AssembleHDGFaceVector(type,
                                                              *c_fes.GetFaceElement(face_s),
                                                              *fes_p.GetFE(el),
                                                              *FTr,
                                                              x_s, p_l, GpHx_l);

                              y_s += GpHx_l;
                           }
                           else
                           {
                              //boundary
                              const int bdr_attr = fes.GetMesh()->GetBdrAttribute(f_2_b[face_s]);

                              for (size_t i = 0; i < boundary_constraint_pot_nonlin_integs.size(); i++)
                              {
                                 if (boundary_constraint_pot_nonlin_integs_marker[i]
                                     && (*boundary_constraint_pot_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

                                 GpHx_l.SetSize(0);   // per integrator; see above

                                 boundary_constraint_pot_nonlin_integs[i]->AssembleHDGFaceVector(type,
                                                                                                 *c_fes.GetFaceElement(face_s),
                                                                                                 *fes_p.GetFE(el),
                                                                                                 *FTr,
                                                                                                 x_s, p_l, GpHx_l);

                                 y_s += GpHx_l;
                              }
                           }
                        }

                        if (c_nlfi)
                        {
                           const FiniteElement *fe_u = fes.GetFE(el);
                           const FiniteElement *fe_p = fes_p.GetFE(el);
                           // From the per-thread block, not four locals per face;
                           // an Array<T> from an initialiser list is a new[] per
                           // construction. See the note on GpHx_l.
                           Array<const FiniteElement*> &fe_arr = gp_fe_arr;
                           Array<const Vector*> &x_arr = gp_x_arr;
                           Array<Vector*> &y_arr = gp_y_arr;
                           fe_arr.SetSize(2); fe_arr[0] = fe_u;  fe_arr[1] = fe_p;
                           x_arr.SetSize(2);  x_arr[0] = &u_l;   x_arr[1] = &p_l;
                           y_arr.SetSize(3);
                           y_arr[0] = NULL; y_arr[1] = NULL; y_arr[2] = &GpHx_l;

                           int type = BlockNonlinearFormIntegrator::HDGFaceType::CONSTR
                                      | BlockNonlinearFormIntegrator::HDGFaceType::FACE;

                           FaceElementTransformations *FTr = FTr_s;
                           if (!FTr) { FTr = GetFaceTransformation(face_s, ws); }

                           if (FTr->Elem2No >= 0)
                           {
                              //interior
                              if (FTr->Elem1No != el) { type |= 1; }

                              // Cleared before every call: GpHx_l is shared
                              // scratch now, so it carries the last face's size in.
                              // A fresh local arrived at size 0, and the `Size() > 0`
                              // test below -- and `y_s += GpHx_l`'s own size check --
                              // both depend on that. SetSize(0) keeps the buffer.
                              GpHx_l.SetSize(0);

                              c_nlfi->AssembleHDGFaceVector(type,
                                                            *c_fes.GetFaceElement(face_s),
                                                            fe_arr,
                                                            *FTr,
                                                            x_s, x_arr, y_arr);

                              if (GpHx_l.Size() > 0) { y_s += GpHx_l; }
                           }
                           else
                           {
                              //boundary
                              const int bdr_attr = fes.GetMesh()->GetBdrAttribute(f_2_b[face_s]);

                              for (size_t i = 0; i < boundary_constraint_nonlin_integs.size(); i++)
                              {
                                 if (boundary_constraint_nonlin_integs_marker[i]
                                     && (*boundary_constraint_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

                                 GpHx_l.SetSize(0);   // per integrator; see above

                                 boundary_constraint_nonlin_integs[i]->AssembleHDGFaceVector(type,
                                                                                             *c_fes.GetFaceElement(face_s),
                                                                                             fe_arr,
                                                                                             *FTr,
                                                                                             x_s, x_arr, y_arr);

                                 if (GpHx_l.Size() > 0) { y_s += GpHx_l; }
                              }
                           }
                        }

                        if (nc_master)
                        {
                           // I^T on the trace row: the slave's rows are the
                           // master's, restricted. The one place the residual
                           // needs the transfer explicitly.
                           ws.nc_I.AddMultTranspose(ws.nc_y, y_l);
                        }
                     }
                  }

                  c_fes.GetFaceVDofs(faces[f], c_dofs);
                  y.AddElementVector(c_dofs, y_l);
               }
            }
            catch (...) { trap.Capture(); }
         }
      }
      trap.Rethrow();
   }

   if (batch_nl_faces) { AssembleNLFaceGradBatched(x); }
   // Tier 1, after the loop for the same reason the gradient's pass is: the
   // element states have to survive it. The element loop skipped the interior
   // face constraint on the strength of the same predicate.
   // VERIFY rather than a plain call: the loop above skipped the interior
   // face constraint on the strength of batch_nl_res, so a routine that
   // declined here would drop the term with no symptom but a wrong answer.
   if (batch_nl_res)
   {
      MFEM_VERIFY(AssembleNLFaceResidualBatched(x, *r_local, y, true),
                  "the batched face residual declined after the element loop "
                  "had already skipped the interior faces for it");
   }
}

void MixedSystemHybridization::ParMultNL(MultNlMode mode,
                                         const BlockVector &b_t,
                                         const Vector &x_t, Vector &y_t,
                                         bool ad_external, bool faces_external) const
{
   Vector x;
   const Operator *tr_cP;

   if (!ParallelC())
   {
      tr_cP = c_fes.GetConformingProlongation();
      if (!tr_cP)
      {
         x.MakeRef(const_cast<Vector&>(x_t), 0, x_t.Size());
      }
      else
      {
         x.SetSize(c_fes.GetVSize());
         tr_cP->Mult(x_t, x);
      }
   }
   else
   {
      x.SetSize(c_fes.GetVSize());
      c_fes.GetProlongationMatrix()->Mult(x_t, x);
   }

   Vector bu;
   const Operator *cR = NULL;

   /* @a b_t IS A DUMMY IN GradMult AND MUST NOT BE TOUCHED. The caller has no
      load to give -- Gradient::Mult()'s own comment says so, and the gradient
      is applied to an increment rather than to a state -- so it passes
      mixed_system_rhs, which on that path is a default-constructed BlockVector.
      GetBlock() on one indexes a null array, and MakeRef() then reads through
      the reference it returns: a segfault inside Memory::MakeAlias, three
      frames below GMRES.

      MultNL() never looks at either block in this mode, sizing bu_l and bp_l
      itself, which is why passing the dummy through the four-argument overload
      was harmless for as long as that was the only route. Routing
      Gradient::Mult() through this wrapper made the dummy reachable by code
      that dereferences it. */
   Vector b_dummy;
   if (mode != MultNlMode::GradMult)
   {
      if (!ParallelU())
      {
         if (!(cR = fes.GetConformingRestriction()))
         {
            bu.MakeRef(const_cast<Vector&>(b_t.GetBlock(0)), 0, fes.GetVSize());
         }
         else
         {
            bu.SetSize(fes.GetVSize());
            cR->MultTranspose(b_t.GetBlock(0), bu);
         }
      }
      else
      {
         bu.SetSize(fes.GetVSize());
         fes.GetRestrictionOperator()->MultTranspose(b_t.GetBlock(0), bu);
      }
   }

   const Vector &bp = (mode == MultNlMode::GradMult) ? b_dummy
                      : b_t.GetBlock(1);
   Vector y;

   // **Whether @a y is an ALIAS of @a y_t, tracked rather than re-derived.**
   // The two MakeRef() branches below have different conditions from the two
   // assembly branches after MultNL(), and an alias needs SyncAliasMemory()
   // exactly where nothing else writes y_t -- see the note at the sync. A
   // flag is cheaper to read than the conjunction, and cannot drift from it.
   bool y_aliases_y_t = false;

   if (mode == MultNlMode::Sol)
   {
      if (!ParallelU() && !cR)
      {
         y.MakeRef(y_t, 0, mixed_system_offsets.Last());
         y_aliases_y_t = true;
      }
      else
      {
         y.SetSize(mixed_system_offsets.Last());
      }
   }
   else if (mode == MultNlMode::Grad || mode == MultNlMode::GradAtFields)
   {
      /* A dummy, and deliberately left empty. MultNL() continues past the
         trace scatter in these modes and never writes @a y, while the caller
         passes an empty Vector -- so aliasing a VSize-long view onto it
         would claim storage that is not there. GetGradient() and
         ReducedGradient() both reach here now that they go through this
         wrapper, and GradAtFields is NPC's gradient pass. */
   }
   else if (!ParallelC() && !tr_cP)
   {
      /* Guarded on the PROLONGATION being absent rather than on the space's
         restriction operator. The two are null together here, so this is not
         a fix so much as saying what the branch means -- and it retires a
         local that is set and never read, which nvcc warns about. */
      y.MakeRef(y_t, 0, c_fes.GetVSize());
      y_aliases_y_t = true;
   }
   else
   {
      y.SetSize(c_fes.GetVSize());
   }

   MultNL(mode, bu, bp, x, y, nullptr, ad_external, faces_external);

   if (mode == MultNlMode::Sol)
   {
      if (ParallelU() || cR)
      {
         BlockVector yb(y, mixed_system_offsets);
         BlockVector yb_t(y_t, mixed_system_toffsets);

         if (!ParallelU())
         {
            cR->Mult(yb.GetBlock(0), yb_t.GetBlock(0));
         }
         else
         {
            fes.GetRestrictionOperator()->Mult(yb.GetBlock(0), yb_t.GetBlock(0));
         }

         yb_t.GetBlock(1) = yb.GetBlock(1);
      }
      else if (y_aliases_y_t)
      {
         // Nothing assembles here, so the ALIAS is the only thing that was
         // written; see the note on the trace branch below, which is the same
         // fault and the one that was measured.
         y.SyncAliasMemory(y_t);
      }
   }
   else if (mode != MultNlMode::Grad && mode != MultNlMode::GradAtFields)
   {
      // A gradient pass leaves nothing in y -- it writes the local blocks --
      // so there is nothing to assemble and y_t is a dummy the caller sized
      // at zero. GradAtFields is NPC's gradient pass and is the same case.
      if (!ParallelC())
      {
         if (tr_cP)
         {
            tr_cP->MultTranspose(y, y_t);
         }
         else if (y_aliases_y_t)
         {
            // **The serial analogue of this line was a measured defect**, and
            // this is the same code shape: y is an alias of y_t, an alias
            // carries its OWN host/device validity flags, and MultNL()'s
            // batched trace row ends in a device kernel
            // (HDGScatterTraceRows()) -- so without this the base keeps a
            // stale host copy and every reader of y_t downstream gets it.
            // NPCResidual() is where it was caught, on CUDA, as a trace
            // residual of exactly 0.0 while both field blocks were right.
            //
            // **NOT VERIFIED ON A DEVICE.** There is no parallel CUDA build
            // in this workspace, so what has been checked for this line is
            // that it compiles and that the non-device parallel baselines are
            // unmoved -- which is a null test, since with no Device the two
            // copies are one and SyncAlias_() has nothing to do. The
            // arithmetic it is meant to repair has never been run here.
            // Whoever first builds MFEM_USE_MPI=YES with MFEM_USE_CUDA=YES
            // should treat this as untested code, not as a fix that held.
            y.SyncAliasMemory(y_t);
         }
      }
      else
      {
         c_fes.GetProlongationMatrix()->MultTranspose(y, y_t);
      }
   }
}

void MixedSystemHybridization::CheckRestrictedFluxConfiguration() const
{
   const Array<int> *comps = GetRestrictedFluxComponents(c_bfi.get());
   if (!comps) { return; }

   const int sdim = fes.GetMesh()->SpaceDimension();
   CheckFluxComponents(*comps, sdim, "MixedSystemHybridization");

   MFEM_VERIFY(fes.GetVDim() == comps->Size(),
               "the flux constraint restricts the flux to " << comps->Size()
               << " component(s) and the flux space has vdim "
               << fes.GetVDim() << "; they are the same number by definition");

   MFEM_VERIFY(fes.GetNE() == 0 ||
               fes.GetFE(0)->GetRangeType() == FiniteElement::SCALAR,
               "a component-restricted flux needs a SCALAR-range space -- one "
               "scalar basis per direction. An H(div) element's components are "
               "intrinsic to it and cannot be dropped one at a time.");

   /* The NPC-only refusal that stood here is GONE, and it was policy rather
      than a defect: the condensation route solves a restricted flux, and both
      halves of it do -- the linear reduced route this check guarded, and the
      nonlinear one MixedSystemHybridization::Mult() guarded.

      Measured on convdiff problem 11, whose exact solution is degree 2 and so
      exactly representable, against the NPC route on the same command. Where
      the answer is above the solver's noise floor the two agree TO EVERY
      PRINTED DIGIT, at orders 1 to 3 and on 4x4 and 8x8:

        -fc y   order 1, 8x8    1.53142e-03 / 9.89778e-04  both routes
        -fc xy  order 1, 8x8    1.84773e-03 / 7.44754e-04  both routes
        -fc x   every arm run   9.91827e-01 / 2.39953e-01  both routes

      The `-fc x` row is the one that carries the argument, and it is the
      falsification arm of the restricted-flux work reused as a discriminator:
      it restricts the flux to the direction the problem does NOT diffuse in,
      so the discrete problem is a different and WRONG one, and the two routes
      agree on its wrong answer to six digits. Two routes agreeing on the right
      answer could be two routes both landing on the exact solution; agreeing
      on a wrong one means they built the same operator.

      At order 2 and above the arms differ at 1e-15 against an exact discrete
      solution -- that is the two solvers' round-off and not a disagreement,
      per this branch's standing note that an equality test between two solvers
      must not compare round-off relatively. */

   MFEM_VERIFY(fes_p.GetVDim() == 1,
               "a component-restricted flux is supported for one equation only; "
               "the potential space has vdim " << fes_p.GetVDim() << ". A "
               "system lays its flux out equation outermost and then component, "
               "which is a different slice from the one the restricted "
               "integrators take.");

   MFEM_VERIFY(!m_nlfi,
               "a component-restricted flux cannot be used with a BLOCK "
               "nonlinear flux law. MixedConductionNLFIntegrator sizes its "
               "element vector from the SPACE dimension and checks it only "
               "under MFEM_DEBUG, so it would be silently wrong. A linear flux "
               "mass is supported -- VectorMassIntegrator::SetVDim() takes the "
               "component count from the caller.");
}

void MixedSystemHybridization::Finalize()
{
   if (bfin) { return; }

   // Before anything is factored: the restricted-flux combinations that are
   // not supported, refused by name. Here rather than in Init() because
   // EnableNPC() is normally called AFTER EnableHybridization(), so Init()
   // cannot see the answer to the question this asks.
   CheckRestrictedFluxConfiguration();

   // Refused here, not when an integrator is added: the interior partner may
   // still be on its way at that point. See
   // HasUnreadBdrConstraintIntegrators().
   MFEM_VERIFY(!HasUnreadBdrConstraintIntegrators(),
               "A nonlinear boundary constraint integrator is read only beside "
               "a nonlinear interior constraint integrator of the same kind: "
               "a NonlinearFormIntegrator from AddBdrPotConstraintIntegrator() "
               "needs a NonlinearFormIntegrator potential constraint from "
               "SetConstraintIntegrators(), and a BlockNonlinearFormIntegrator "
               "from AddBdrConstraintIntegrator() needs a "
               "BlockNonlinearFormIntegrator one. Without it the boundary "
               "integrator would be ignored.");

   /* A nonlinear FACE constraint on a mesh with hanging nodes: the
      element-major loops visit the SLAVE sub-faces, and the refusal that
      stood here is gone.

      The misclassification it was put there for: every element-major face
      loop decided "boundary" by `Elem2No < 0`, which is
      Mesh::FaceIsInterior() inverted and is right on a conforming mesh. On a
      nonconforming one a MASTER face -- the coarse side of a hanging node --
      also has no second element, and GetFaceToBdrElMap() maps it to -1, so
      the boundary branch ran GetBdrAttribute(-1) and dereferenced
      Mesh::boundary at -1. Measured on data/amr-quad.mesh refined once, 16
      element-face slots are of that kind against 0 on a conforming mesh of
      the same shape, and it died at element 6, face 19 -- with NO boundary
      integrator installed, the attribute being read before the loop that
      would have been empty. GetNCMasterSlaves() is now the first test in each
      of those loops, so the branch is never reached for a master.

      WHAT THE LOOPS DO, and it is the linear route's own arrangement rather
      than a second scheme. A coarse element's GetElementFaces() holds the
      master and the face term lives on the slaves, so each loop evaluates its
      integrator once per slave -- at the master trace restricted to it,
      `I lambda_m`, with the slave's own FaceElementTransformations and trace
      element. Where the result goes is decided by which numbering the
      destination is indexed in:

        * ELEMENT rows (the four LocalNLOperator loops, and D here) are the
          coarse element's own, so the sum over slaves IS the row and nothing
          is transferred.
        * E and G are that element's rows against a trace it reaches only
          through the MASTER's dofs, its local block structure having one
          block per entry of its own face list. They go to the master's slot
          carried by `E_s I` and `I^T G_s` -- exactly what
          AssembleNCSlaveEGFaceMatrix() does for the linear blocks, from the
          same GetNCSlaveTransfer().
        * H stays on the SLAVE's slot in the slave's own dofs, which is where
          the linear route leaves it; ComputeH()'s RAP against the trace
          prolongation, or ParMultNL()'s prolong-restrict pair on the
          matrix-free path, carries it to the master's true dofs. Each side
          contributes its own half of tau, so the coarse element's visit and
          the fine element's visit of the same slave add up to the single
          block the linear route writes in one call.
        * the trace ROW of the residual is the one place the transfer appears
          explicitly on the way out: `I^T` in MultNL().

      WHY visiting the slaves rather than rescaling the master, attributed on
      one face. Treating a master as a one-sided interior face was built and
      MEASURED first, and it is not the answer. An HDGDiffusionIntegrator on
      the potential mass form solves the same discrete problem whether
      FaceConstraintMode leaves it Frozen (the linear route) or Live (this
      one), so applying both operators to one fixed trace vector must agree to
      round-off; it does on a conforming mesh -- max|diff| 1.1e-13, relative
      1.5e-14 -- and with the one-sided treatment on data/amr-quad.mesh it was
      3.9e-01, relative 5.8e-02. That comparison is the acceptance test for
      this code and it needs no exact solution, no solve and no tolerance,
      only the two modes on one mesh.

      The built-in stabilization is tau ~ q_e/h_e, formed as
      `wq = ip.weight * |nor|^2 / |J_el|` in StabValue() -- QUADRATIC in the
      face scale, where tiling a master with its slaves supplies only one
      factor of it. So the two objects differ by exact rational factors that
      come from the geometry and not from the state, one-sided against
      compounded:

                                        amr-quad (2 slaves)  amr-hex (4)
          elem-trace, the coarse element's own constraint      2.0      4.0
          trace-trace, which carries BOTH sides' tau         1:2.5    1:2.25

      The arithmetic is exact and hand-checkable. A 2-D slave has
      |nor| = |nor_m|/2 while the coarse |J| is unchanged, so the coarse side's
      weight per slave is a QUARTER of the master's (2 x 1/4 = 1/2, hence 2.0);
      the trace row adds the FINE side's, whose |J| is also quartered, so that
      term comes back at the master's own weight undiminished
      (2 x (1 + 1/4) = 2.5). Order-independent at 1, 2 and 3, refinement-
      independent, and reproduced on fichera-amr and beam-quad-amr.

      The two blocks want DIFFERENT factors, both moving with the dimension
      and with the neighbour's size, so NO rescaling of a one-sided master
      integral can reproduce the slave sum. The discrepancy is GEOMETRIC and
      appears in a LINEAR integrator with a constant coefficient -- no
      nonlinearity is needed to reproduce it, and no solve.

      WITHDRAWN in favour of that: the reading that the difference is the fine
      neighbour's STATE reaching the master's row through sum_s I^T B_s I,
      "exactly the part of the integrand a stabilized HDG face term depends
      on". The fine element does enter, and only through its SIZE in tau.

      The factor measurement needs no transfer matrix, which is what makes it
      one run: tested against the CONSTANT trace function, the transfer is the
      identity (I*1 = 1), so sum_s Block_s . 1 and Block_m . 1 compare like
      for like. That the trace prolongation carries the master's constant to
      each slave unchanged is checked rather than assumed -- cP applied to an
      all-ones true-dof vector is all ones to 1.1e-16 on amr-quad and 3.3e-16
      on amr-hex.

      The pin on the factors is "A one-sided master integral is not the
      compounded slave sum" in tests/unit/fem/test_mixed_system_nonlinear.cpp. It is
      the two SECTIONS together that discriminate: either alone would say only
      that the two objects differ, and it is the factors differing BETWEEN the
      blocks and MOVING with the dimension that rules out a rescaling.

      WHAT IS REFUSED INSTEAD, and it is narrow. The batched pair kernels
      write one block per interior face in that face's own trace dofs and
      InteriorFaceList() does not list masters, so they would DROP the coarse
      side rather than misplace it; CanBatchNLFaceGrad() and
      CanBatchNLFaceResidual() both decline on HasNCMasterFaces(). A master
      whose slaves are all ghosts is a parallel configuration this route does
      not serve and GetNCMasterSlaves() reports as "not a master", which is
      not a silent drop only because ParallelC() is refused above it.

      Coverage was the reason this went unnoticed for so long and it is worth
      stating: grouping the `_nc_` regression references by their recorded
      options, every nonlinear one is NOT hybridized and every hybridized one
      is linear. c_nlfi is filled only by a MixedSystemForm branch marked "REACHED
      BY NOTHING IN THIS TREE". c_nlfi_p is genuinely reachable, through
      SetFaceConstraintMode(Live), which is what made this a live defect and
      not a note. */
   /* c_nlfi and c_nlfi_p ALONE, and that breadth is measured rather than
      chosen: all eight element-major face loops sit inside `if (c_nlfi)` or
      `if (c_nlfi_p)`, so a configuration carrying only BOUNDARY nonlinear
      integrators never reaches one and must not be refused.

      What is refused is a master face whose slaves are not all LOCAL, which
      is a partition cutting through a hanging node. GetNCMasterSlaves()
      reports a master with no local slave as "not a master" -- so without
      this the coarse element would fall through to the boundary branch and
      read GetBdrAttribute(-1), which is the crash the whole expansion exists
      to remove, arriving by a different road. A master with SOME local slaves
      is worse, because it would run and silently drop the rest.

      Refused rather than built: reaching a ghost slave's geometry and trace
      element needs the shared-face entry points. The linear route handles the
      mirror case -- this rank holding the SLAVES of a ghost master -- through
      AssembleNCSlaveFaceMatrix(), and the nonlinear route needs nothing there
      either, a slave face being an ordinary interior face to the fine element
      that owns it.

      **IT FIRES, and on a configuration a user would reach by accident.**
      Written from reading the code, and then swept: `pconvdiff -p 6 -nl -hb
      -dg -o 2` on data/amr-quad.mesh refined once RUNS at 1, 2 and 4 ranks --
      agreeing with the serial answer to every printed digit, 1.83726e-04 --
      and at THREE ranks this refuses, naming 6 non-local slave sub-faces.
      METIS happens to keep each master with its slaves at the other three
      counts. So the guard is not decoration: without it that run would have
      read Mesh::boundary at -1, which is the crash the whole expansion exists
      to remove, arriving by the other road. A rank count is not something a
      caller chooses for the mesh's benefit. */
   if (c_nlfi || c_nlfi_p)
   {
      const Mesh *mesh = fes.GetMesh();
      if (mesh->Nonconforming())
      {
         const int dim = mesh->Dimension();
         const int num_faces = mesh->GetNumFaces();
         auto &nclist = mesh->ncmesh->GetNCList(dim-1);
         int n_cut = 0;
         for (const NCMesh::Master &m : nclist.masters)
         {
            if (m.index >= num_faces) { continue; }   // a ghost master
            for (int i = m.slaves_begin; i < m.slaves_end; i++)
            {
               const int sl = nclist.slaves[i].index;
               if (sl < 0 || sl >= num_faces) { n_cut++; }
            }
         }
         MFEM_VERIFY(n_cut == 0,
                     "a nonlinear face constraint is not supported where a "
                     "partition cuts a hanging node: " << n_cut << " slave "
                     "sub-face(s) of a local master face are not local, and "
                     "the element-major loops reach a slave through the mesh's "
                     "own face transformations. Refine so that a master and "
                     "its slaves share a rank, or use a linear face "
                     "constraint (FaceConstraintMode::Frozen).");
      }
   }


   // A live face constraint beside a frozen one is supported on the NPC path
   // and refused elsewhere. Out of scope rather than known broken: the
   // reduced route builds its H from E, G and H once at this point and again
   // per gradient, and nothing has run the seeding through it. The caller
   // this exists for is on NPC.
   MFEM_VERIFY(!(c_bfi_p && c_nlfi_p) || NPCEnabled(),
               "a live potential face constraint beside a linear one needs "
               "EnableNPC(); see SetPotConstraintNonlinearIntegrator()");

   // The frozen half of the face constraint, kept because the live pass is
   // about to overwrite the blocks that hold it. Only when BOTH slots are
   // filled: with c_bfi_p alone nothing rewrites E, G or H, and with
   // c_nlfi_p alone there is nothing frozen to keep. Assigning a Vector from
   // a Vector copies, which is what is wanted -- E_data and friends are
   // written in place from here on.
   if (c_bfi_p && c_nlfi_p)
   {
      E_lin_data = E_data;
      G_lin_data = G_data;
      H_lin_data = H_data;
   }

   // ComputeH(Linear) factors each element's A and D IN PLACE and keeps no
   // copy, which is right when the only thing ever asked of the hybridization
   // is one reduced solve and wrong for NPC, which needs the blocks
   // themselves at arbitrary states. A form with EnableNPC() is therefore
   // finalized as a fully nonlinear one -- blocks kept, no reduced H, which
   // is correct because NPCGradient() assembles its own.
   if (!NPCEnabled())
   {
#ifndef MFEM_USE_MPI
      ComputeH(ComputeHMode::Linear, H);
#else //MFEM_USE_MPI      
      ComputeParH(ComputeHMode::Linear, H, pH);
      pOp = pH;
#endif //MFEM_USE_MPI
      EliminateTraceTrueDofs(diag_policy);
   }
   else
   {
      // Each of the two specialised modes leaves one of Af_lin_data /
      // Df_lin_data empty, on the guarantee that the corresponding NONLINEAR
      // integrator supplies that block. IsNonlinear() provided that guarantee
      // and bnpc does not, so a form with no nonlinear integrator at all must
      // fall through to FullNL, which is the only branch that backs up both.
      // A BLOCK integrator that writes the POTENTIAL ROW ONLY leaves the flux
      // mass linear, so it belongs on this branch too. The promise is
      // GetBlockRowMask()'s and the sites that act on it are ConstructGrad()
      // and LocalPotNLOperator, both widened for it; a block integrator that
      // writes any other row still falls through to FullNL.
      //
      // Measured, which is why the virtual exists at all: the general path
      // costs 20-26% of a Newton step at order 3 on convdiff and 5-7% at
      // order 2, against nothing at order 1.
      const bool block_pot_row_only =
         m_nlfi && m_nlfi->GetBlockRowMask() == (1 << 1);
      if (IsNonlinear() && !m_nlfi_u && (!m_nlfi || block_pot_row_only)
          && !c_nlfi)
      {
         lop_type = LocalOpType::PotNL;
         // backup the data for gradient construction; on the device when A
         // is there, see HDGCopyBlocks()
         HDGCopyBlocks(Af_data, Af_lin_data);
         // The potential mass is the nonlinear one, so Df_data is about to
         // become the DESTINATION for its per-element Jacobian -- ConstructGrad()
         // zeroes it. Anything already assembled there has to survive.
         //
         // **Not only a face constraint's contribution.** This comment used
         // to add "there is no linear potential mass in this branch, or it
         // would not be nonlinear", and that is false: M_p and Mnl_p can
         // both be present and IsNonlinear() is still true, which is the
         // configuration gffp builds. The arithmetic here is additive either
         // way so the backup is right regardless, but the case the comment
         // said could not arise is a real one -- and downstream it WAS a
         // defect, because the three consumers gated on c_bfi_p. See
         // ConstructGrad(). Backing it up here is what lets a linear c_bfi_p coexist
         // with a nonlinear m_nlfi_p; the three consumers then add it as a
         // further term. Without it that contribution is silently lost after
         // the first gradient, which is what the refusal in
         // SetPotMassNonlinearIntegrator() used to be avoiding.
         if (!D_empty) { HDGCopyBlocks(Df_data, Df_lin_data); }
         InvertA();
      }
      else if (IsNonlinear() && !m_nlfi_p && !c_nlfi_p && !c_bfi_p && !D_empty
               && !m_nlfi && !c_nlfi)
      {
         lop_type = LocalOpType::FluxNL;
         // backup the data for gradient construction
         HDGCopyBlocks(Df_data, Df_lin_data);
         InvertD();
         // Df_data now holds the FACTORED linear potential mass, which the
         // local solve needs, so the Schur complement gets storage of its
         // own. Allocated here rather than in AllocD(), which runs before
         // lop_type is known.
         Sf_data.SetSize(Df_offsets.Last());
         Sf_data = 0.;
         Sf_ipiv.SetSize(Df_f_offsets.Last());
      }
      else
      {
         lop_type = LocalOpType::FullNL;
         if (!A_empty)
         {
            Swap(Af_data, Af_lin_data);
            Af_data.SetSize(Af_offsets.Last());
            Af_data = 0.;
         }

         if (!D_empty)
         {
            Swap(Df_data, Df_lin_data);
            if (!Df_data.Size())
            {
               Df_data.SetSize(Df_offsets.Last());
               Df_data = 0.;
            }
         }
      }

#ifdef MFEM_USE_MPI
      pOp.Reset(new ParOperator(*this));
#endif //MFEM_USE_MPI
   }

   /* **The operator's advertised size, which is NOT what Hybridization's
      constructor set it to.**

      That constructor takes c_fes.GetVSize() (fem/hybridization.cpp), i.e.
      the constraint space's L-dofs, and every entry point of this class
      consumes and produces the trace's TRUE unknowns -- Mult() and
      GetGradient() because they go through ParMultNL(), which prolongs, and
      ReduceRHS() because it sizes the reduced right-hand side to exactly the
      expression below. On a conforming trace space the two agree and nothing
      notices; the whole of this tree's reference coverage is that case.

      They do not agree on a nonconforming mesh, and the reason is easy to
      miss: DG_Interface_FECollection derives from RT_FECollection and so
      reports GetContType() == NORMAL rather than DISCONTINUOUS, so
      FiniteElementSpace::BuildConformingInterpolation() does not take its
      early exit for a DG trace. Measured on data/amr-quad.mesh with one
      uniform refinement: cP is non-null at every order, VSize/TrueVSize
      528/464 at order 1 and 1056/928 at order 3.

      What went wrong with the old size is a READ PAST THE END rather than a
      wrong answer, which is why it survived. NewtonSolver::SetOperator()
      sizes its residual and its correction from Width(), so the correction
      it hands the Krylov solver was VSize long while the solver sized its
      own vectors from the assembled gradient at TrueVSize; GMRES's Update()
      then ran off them. Measured under valgrind on
      `convdiff -m ../../data/amr-quad.mesh -r 1 -o 1 -dg -hb -nl -nld
      -nls 3`: 512 invalid reads of size 16 in Vector::Add, all past a block
      of 3,712 bytes = 464 doubles. Three control arms of the same command
      reported zero and the same answer to six digits -- the same mesh
      LINEAR (that route hands out the assembled SparseMatrix, which was
      always sized correctly), the same mesh with -npc (MixedSystemNPCOperator
      sizes itself from the caller's true-dof offsets), and the same
      nonlinear problem on a CONFORMING mesh. The garbage landed in
      correction entries past the solution vector's own length and was never
      added in, so the answer was right and the read was still wrong.

      Nothing covered it: grouping the _nc_ references by their recorded
      options, every nonlinear one is NOT hybridized and every hybridized one
      is linear, so nonconforming + hybridized + nonlinear had never run.

      The expression is ReduceRHS()'s, deliberately -- the invariant is that
      this operator is exactly as long as the right-hand side that is reduced
      for it, and writing it twice the same way is what makes that checkable.
      Here rather than in the constructor because a prolongation is built
      lazily and Finalize() is the first point at which every caller has
      finished describing the problem. */
   {
      const Operator *tr_P = ParallelC() ? c_fes.GetProlongationMatrix()
                             : c_fes.GetConformingProlongation();
      height = width = (tr_P) ? tr_P->Width() : c_fes.GetVSize();
   }

   bfin = true;
}

void MixedSystemHybridization::EliminateVDofsInRHS(const Array<int> &vdofs_flux,
                                                   const BlockVector &x, BlockVector &b)
{
   if (NPCEnabled())
   {
      MFEM_ASSERT(!ParallelU() && !ParallelP(),
                  "In parallel, use ParallelEliminateTDofsInRHS() instead!");

      //save the rhs for initial guess in the iterative local solve
      mixed_system_u = x.GetBlock(0);
      mixed_system_p = x.GetBlock(1);
   }

   MFEM_ASSERT(x.Size() == fes.GetVSize() + fes_p.GetVSize(),
               "Wrong size of the solution vector!");
   MFEM_ASSERT(b.Size() == fes.GetVSize() + fes_p.GetVSize(),
               "Wrong size of the rhs vector!");

   const int NE = fes.GetNE();

   const Vector &xu = x.GetBlock(0);
   Vector &bu = b.GetBlock(0);
   Vector &bp = b.GetBlock(1);

   // Threaded only when both field spaces are discontinuous, so each
   // element's dofs are its own; see CanThreadFieldLoop().
   const bool threaded = CanThreadFieldLoop();
   ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
   #pragma omp parallel if (threaded)
#endif
   {
      Vector u_e, bu_e, bp_e;
      Array<int> u_vdofs, p_dofs, edofs;
#ifdef MFEM_USE_OPENMP
      #pragma omp for schedule(static)
#endif
      for (int el = 0; el < NE; el++)
      {
         if (trap.Raised()) { continue; }
         try
         {
            GetEDofs(el, edofs);
            if (edofs.Size() == 0) { continue; }

            xu.GetSubVector(edofs, u_e);
            u_e.Neg();

            //bu -= A_e u_e
            const int a_size = hat_offsets[el+1] - hat_offsets[el];
            const DenseMatrix Ae(&Ae_data[Ae_offsets[el]], a_size, edofs.Size());

            bu_e.SetSize(a_size);
            Ae.Mult(u_e, bu_e);

            fes.GetElementVDofs(el, u_vdofs);
            bu.AddElementVector(u_vdofs, bu_e);

            //bp -= B_e u_e
            const int d_size = Df_f_offsets[el+1] - Df_f_offsets[el];
            const DenseMatrix Be(&Be_data[Be_offsets[el]], d_size, edofs.Size());

            bp_e.SetSize(d_size);
            Be.Mult(u_e, bp_e);
            if (bsym)
            {
               //In the case of the symmetrized system, the sign is opposite!
               bp_e.Neg();
            }

            fes_p.GetElementVDofs(el, p_dofs);
            bp.AddElementVector(p_dofs, bp_e);
         }
         catch (...) { trap.Capture(); }
      }
   }
   trap.Rethrow();

   for (int vdof : vdofs_flux)
   {
      bu(vdof) = xu(vdof);//<--can be arbitrary as it is ignored
   }
}

void MixedSystemHybridization::EliminateTrueDofsInRHS(
   const Array<int> &tdofs_flux, const BlockVector &x_t, BlockVector &b_t)
{
   Vector xu, bu;

   if (!ParallelU())
   {
      const Operator *cP = fes.GetConformingProlongation();
      if (!cP)
      {
         xu.MakeRef(const_cast<Vector&>(x_t.GetBlock(0)), 0, fes.GetVSize());
      }
      else
      {
         xu.SetSize(cP->Height());
         cP->Mult(x_t.GetBlock(0), xu);
      }

      const Operator *cR = fes.GetConformingRestriction();
      if (!cR)
      {
         bu.MakeRef(b_t.GetBlock(0), 0, fes.GetVSize());
      }
      else
      {
         bu.SetSize(cR->Width());
         cR->MultTranspose(b_t.GetBlock(0), bu);
      }
   }
   else
   {
      xu.SetSize(fes.GetVSize());
      fes.GetProlongationMatrix()->Mult(x_t.GetBlock(0), xu);
      bu.SetSize(xu.Size());
      fes.GetRestrictionOperator()->MultTranspose(b_t.GetBlock(0), bu);
   }

   if (NPCEnabled())
   {
      //save the rhs for initial guess in the iterative local solve
      mixed_system_u = xu;
      mixed_system_p = x_t.GetBlock(1);
   }

   Vector &bp = b_t.GetBlock(1);

   const int NE = fes.GetNE();

   // Threaded only when both field spaces are discontinuous, so each
   // element's dofs are its own; see CanThreadFieldLoop().
   const bool threaded = CanThreadFieldLoop();
   ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
   #pragma omp parallel if (threaded)
#endif
   {
      Vector u_e, bu_e, bp_e;
      Array<int> u_vdofs, p_dofs, edofs;

#ifdef MFEM_USE_OPENMP
      #pragma omp for schedule(static)
#endif
      for (int el = 0; el < NE; el++)
      {
         if (trap.Raised()) { continue; }
         try
         {
            GetEDofs(el, edofs);
            if (edofs.Size() == 0) { continue; }

            xu.GetSubVector(edofs, u_e);
            u_e.Neg();

            //bu -= A_e u_e
            const int a_size = hat_offsets[el+1] - hat_offsets[el];
            const DenseMatrix Ae(&Ae_data[Ae_offsets[el]], a_size, edofs.Size());

            bu_e.SetSize(a_size);
            Ae.Mult(u_e, bu_e);

            fes.GetElementVDofs(el, u_vdofs);
            bu.AddElementVector(u_vdofs, bu_e);

            //bp -= B_e u_e
            const int d_size = Df_f_offsets[el+1] - Df_f_offsets[el];
            const DenseMatrix Be(&Be_data[Be_offsets[el]], d_size, edofs.Size());

            bp_e.SetSize(d_size);
            Be.Mult(u_e, bp_e);
            if (bsym)
            {
               //In the case of the symmetrized system, the sign is opposite!
               bp_e.Neg();
            }

            fes_p.GetElementVDofs(el, p_dofs);
            bp.AddElementVector(p_dofs, bp_e);
         }
         catch (...) { trap.Capture(); }
      }
   }
   trap.Rethrow();

   if (!ParallelU())
   {
      const Operator *cP = fes.GetConformingProlongation();
      if (cP)
      {
         cP->MultTranspose(bu, b_t.GetBlock(0));
      }
   }
   else
   {
      fes.GetProlongationMatrix()->MultTranspose(bu, b_t.GetBlock(0));
   }

   for (int tdof : tdofs_flux)
   {
      b_t(tdof) = x_t(tdof);//<--can be arbitrary as it is ignored
   }
}

void MixedSystemHybridization::EliminateTraceTrueDofs(const Array<int> &tdofs,
                                                      DiagonalPolicy dpolicy)
{
   if (NPCEnabled()) { return; } // not implemented

   if (!ParallelC())
   {
      He.reset(new SparseMatrix(H->Height()));

      if (tdofs.Size() == 0) { return; }

      // SparseMatrix::EliminateRowCol() indexes I, J and A raw, through
      // Memory::operator[], and WRITES A, so the host copy is taken here and
      // owned. TraceAssemblyMode::Batched leaves the values where its kernel
      // wrote them (see ComputeH()), and before this sync the loop read a host
      // page nothing had written: Device("debug") faulted in it, and under
      // CUDA the essential rows were silently never eliminated. Pinned by
      // "The linear route's batched trace matrix keeps its essential rows
      // under a device".
      H->HostReadI();
      H->HostReadJ();
      H->HostReadWriteData();
      for (int vdof : tdofs)
      {
         H->EliminateRowCol(vdof, *He, dpolicy);
      }

      He->Finalize();
   }
   else
   {
#ifdef MFEM_USE_MPI
      MFEM_ASSERT(pH.Type() == Operator::Hypre_ParCSR,
                  "Implemented for HypreParMatrix only!");
      pHe.Reset(pH.As<HypreParMatrix>()->EliminateRowsCols(tdofs));
#endif //MFEM_USE_MPI
   }
}

void MixedSystemHybridization::EliminateTraceTrueDofs(DiagonalPolicy dpolicy)
{
   EliminateTraceTrueDofs(GetEssentialTrueDofs(), dpolicy);
}

void MixedSystemHybridization::EliminateTraceTrueDofsInRHS(
   const Array<int> &tdofs_,
   const Vector &x, Vector &b)
{
   if (NPCEnabled())
   {
      // Nothing to eliminate -- the reduced operator is nonlinear and there is
      // no assembled matrix to move columns out of. The essential values ride
      // in @a x and the residual is masked on those rows by Mult(), so all
      // that is needed here is a right-hand side that agrees.
      b.SetSubVector(tdofs_, 0.);
      return;
   }

   if (!ParallelC())
   {
      MFEM_VERIFY(H && He, "The hybridization matrix is not assembled!");
      He->AddMult(x, b, -1.);
      H->PartMult(tdofs_, x, b);
   }
   else
   {
#ifdef MFEM_USE_MPI
      MFEM_VERIFY(pH.Ptr() && pHe.Ptr(),
                  "The hybridization matrix is not assembled!");
      pH.As<HypreParMatrix>()->EliminateBC(*pHe.As<HypreParMatrix>(), tdofs_, x, b);
#endif //MFEM_USE_MPI
   }
}

void MixedSystemHybridization::EliminateTraceTrueDofsInRHS(const Vector &x,
                                                           Vector &b)
{
   EliminateTraceTrueDofsInRHS(GetEssentialTrueDofs(), x, b);
}

/** @brief The hanging-node crash this routine used to take is ATTRIBUTED and
    REFUSED now; see Finalize(). This note is what replaced it.

    A hybridized NONLINEAR solve on a mesh with hanging nodes died in
    LocalNLOperator::AddMultBlock() under the local Newton run here, and this
    frame is where a backtrace landed. The cause was never in this routine: a
    nonconforming MASTER face has no second element and no boundary
    attribute, every element-major face loop calls `Elem2No < 0` a boundary
    face, and GetBdrAttribute(-1) then dereferenced Mesh::boundary at -1.

    **Withdraw this note's predecessor, which called it unattributed and said
    the discriminator against convdiff was unknown.** It is neither. convdiff
    is admitted because its face constraint goes down the LINEAR route --
    every `-nld -hb` configuration also puts an HDGDiffusionIntegrator on the
    potential mass form, so c_nlfi stays null; MixedSystemForm's own `else if
    (Mnl)` branch, the only thing that fills it, is marked "REACHED BY
    NOTHING IN THIS TREE" for exactly that reason. c_nlfi_p is reachable,
    through MixedSystemForm::SetFaceConstraintMode(Live), which is what made this
    worth refusing rather than noting.

    Finalize() now refuses the combination, so this routine can no longer be
    entered with a master face in an element's list. What that refusal does
    NOT do is make the case work, and the repair is not the obvious one --
    see it for the measurement that rules the obvious one out. */
void MixedSystemHybridization::MultInvNL(int el, const Vector &bu_l,
                                         const Vector &bp_l, const BlockVector &x_l,
                                         Vector &u_l, Vector &p_l,
                                         TransWorkspace &ws) const
{
   const int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];

   MFEM_ASSERT(bu_l.Size() == a_dofs_size &&
               bp_l.Size() == d_dofs_size, "Incompatible size");

   //prepare vector of local traces

   Array<int> faces, oris;
   const int dim = fes.GetMesh()->Dimension();
   switch (dim)
   {
      case 1:
         fes.GetMesh()->GetElementVertices(el, faces);
         break;
      case 2:
         fes.GetMesh()->GetElementEdges(el, faces, oris);
         break;
      case 3:
         fes.GetMesh()->GetElementFaces(el, faces, oris);
         break;
   }

   //construct the local operator

   LocalNLOperator *lop;

   switch (lop_type)
   {
      case LocalOpType::FluxNL:
         lop = new LocalFluxNLOperator(*this, el, bp_l, x_l, faces, ws);
         break;
      case LocalOpType::PotNL:
         lop = new LocalPotNLOperator(*this, el, bu_l, x_l, faces, ws);
         break;
      case LocalOpType::FullNL:
         lop = new LocalNLOperator(*this, el, x_l, faces, ws);
         break;
   }

   //solve the local system

   IterativeSolver *lsolver;
   bool use_prec;
   switch (lsolve.type)
   {
      case LSsolveType::LBFGS:
         lsolver = new LBFGSSolver();
         use_prec = false;
         break;
      case LSsolveType::LBB:
         lsolver = new LBBSolver();
         use_prec = false;
         break;
      case LSsolveType::Newton:
         lsolver = new NewtonSolver();
         use_prec = true;
         break;
      default:
         MFEM_ABORT("Unknown local solver");
   }

   Solver *prec = NULL;
   if (use_prec)
   {
      IterativeSolver *iter_prec = NULL;
      switch (lsolve.prec.type)
      {
         case LPrecType::GMRES:
            prec = iter_prec = new GMRESSolver();
            break;
         case LPrecType::LU:
            prec = new DenseMatrixLUSolver();
            break;
         default:
            MFEM_ABORT("Unknown local preconditioner");
      }

      if (iter_prec)
      {
         iter_prec->SetMaxIter(lsolve.prec.iters);
         iter_prec->SetRelTol((lsolve.prec.rtol >= 0)?
                              (lsolve.prec.rtol):(lsolve.rtol));
         iter_prec->SetAbsTol((lsolve.prec.atol >= 0)?
                              (lsolve.prec.atol):(lsolve.atol));
      }
   }

   lsolver->SetOperator(*lop);
   if (prec) { lsolver->SetPreconditioner(*prec); }
   lsolver->SetMaxIter(lsolve.iters);
   lsolver->SetRelTol(lsolve.rtol);
   lsolver->SetAbsTol(lsolve.atol);
   lsolver->SetPrintLevel(lsolve.print_lvl);

   switch (lop_type)
   {
      case LocalOpType::FluxNL:
      {
         //solve the flux
         lsolver->SetAbsTol(std::max(bu_l.Norml2() * lsolve.rtol, lsolve.atol));
         lsolver->Mult(bu_l, u_l);

         //solve the potential
         static_cast<LocalFluxNLOperator*>(lop)->SolveP(u_l, p_l);
      }
      break;
      case LocalOpType::PotNL:
      {
         //solve the potential
         lsolver->SetAbsTol(std::max(bp_l.Norml2() * lsolve.rtol, lsolve.atol));
         lsolver->Mult(bp_l, p_l);

         //solve the flux
         static_cast<LocalPotNLOperator*>(lop)->SolveU(p_l, u_l);
      }
      break;
      case LocalOpType::FullNL:
      {
         //rhs
         BlockVector b(lop->GetOffsets());
         b.GetBlock(0) = bu_l;
         b.GetBlock(1) = bp_l;

         //x
         BlockVector x(lop->GetOffsets());
         x.GetBlock(0) = u_l;
         x.GetBlock(1) = p_l;

         //solve the flux and potential
         lsolver->SetAbsTol(std::max(b.Norml2() * lsolve.rtol, lsolve.atol));
         lsolver->Mult(b, x);

         u_l = x.GetBlock(0);
         p_l = x.GetBlock(1);
      }
      break;
   }

   // The one shared write the colouring does not cover, because it is not
   // per element: a plain += here loses counts under threading, and the count
   // is what the NPC regression references compare.
   {
      const int nit = lsolver->GetNumIterations();
#ifdef MFEM_USE_OPENMP
      #pragma omp atomic
#endif
      num_local_nl_iters += nit;
   }

   if (lsolver->GetConverged())
   {
      if (lsolve.print_lvl >= 0)
         mfem::out << "el: " << el
                   << " iters: " << lsolver->GetNumIterations()
                   << " rel. norm: " << lsolver->GetFinalRelNorm()
                   << std::endl;
   }
   else
   {
      // Two things about this branch, found while chasing a set of unit
      // failures that turned out to be somewhere else entirely, and recorded
      // rather than changed because silencing a warning is the caller's call.
      //
      // It ignores lsolve.print_lvl, where the converged branch above honours
      // it -- so SetLocalNLSolver(..., -1), which asks for silence, still
      // prints one line per failing element per outer iteration. On the stiff
      // pedestal at n = 32 that is a steady stream from a test that asked for
      // none.
      //
      // And mfem::out here is unsynchronised, while this routine runs on the
      // element loop that AssemblyMode::Threaded parallelises -- the atomic on
      // num_local_nl_iters a few lines up is there for exactly that reason. A
      // failing local solve under threading therefore races on the stream.
      mfem::out << "el: " << el
                << " not converged in " << lsolver->GetNumIterations()
                << " iters"
                << " rel. norm: " << lsolver->GetFinalRelNorm()
                << std::endl;
   }

   delete lsolver;
   delete prec;
   delete lop;
}

/** @brief MarkEmptyTraceRows() as one kernel over the faces: a face is live
    when any entry of its Ct, G or H block is nonzero, and each of its @a nc
    trace dofs (@a face_dofs, (NF*nc)) is marked 0 if it is, 1 if not.

    The blocks are read where they are -- on the device after a seam or
    batched gradient wrote them there -- so nothing crosses the bus per
    gradient. @a face_dofs is BuildTraceHMap()'s, whose conditions make every
    trace dof belong to exactly ONE face: each marker entry is written by one
    thread, exactly once, and needs no prior fill. @a G and @a H may be empty
    (no potential coupling, no H yet), and are then skipped as the host loop
    skips them. A free function for the nvcc reason on
    TransposeBlocksScaled(). */
void HDGMarkEmptyTraceRows(int NF, int nc, const Array<int> &face_dofs,
                           const Array<int> &Ct_off, const Vector &Ct,
                           const Array<int> &G_off, const Vector &G,
                           const Array<int> &H_off, const Vector &H,
                           Array<int> &marker)
{
   const bool has_G = G.Size() > 0, has_H = H.Size() > 0;
   const int *d_fd = face_dofs.Read();
   const int *d_co = Ct_off.Read();
   const real_t *d_ct = Ct.Read();
   // Named above the kernel whether or not they are used: an extended lambda
   // may not first-capture inside a branch (see the nvcc trap).
   const int *d_go = has_G ? G_off.Read() : nullptr;
   const real_t *d_g = has_G ? G.Read() : nullptr;
   const int *d_ho = has_H ? H_off.Read() : nullptr;
   const real_t *d_h = has_H ? H.Read() : nullptr;
   // Which inputs were host-readable before the kernel's Read(): those are
   // handed back host-readable after it (a flag update, no copy), because
   // host face loops index Ct, its offsets, and on host routes G and H, raw
   // -- CanBatchNPCTraversal()'s Ct_offsets.Last() faulted under
   // Device("debug") on the first run without this. What was valid only on
   // the device (a seam gradient's G and H) stays there: bringing it back
   // is what this kernel exists to avoid, and its host readers sync for
   // themselves (FaceBlocksToHost()).
   const bool hv_co = Ct_off.GetMemory().HostIsValid();
   const bool hv_ct = Ct.GetMemory().HostIsValid();
   const bool hv_go = has_G && G_off.GetMemory().HostIsValid();
   const bool hv_g = has_G && G.GetMemory().HostIsValid();
   const bool hv_ho = has_H && H_off.GetMemory().HostIsValid();
   const bool hv_h = has_H && H.GetMemory().HostIsValid();
   int *d_m = marker.Write();
   mfem::forall(NF, [=] MFEM_HOST_DEVICE (int f)
   {
      bool live = false;
      for (int i = d_co[f]; i < d_co[f+1] && !live; i++)
      {
         if (d_ct[i] != 0.) { live = true; }
      }
      if (has_G)
      {
         for (int i = d_go[f]; i < d_go[f+1] && !live; i++)
         {
            if (d_g[i] != 0.) { live = true; }
         }
      }
      if (has_H)
      {
         for (int i = d_ho[f]; i < d_ho[f+1] && !live; i++)
         {
            if (d_h[i] != 0.) { live = true; }
         }
      }
      for (int k = 0; k < nc; k++) { d_m[d_fd[f*nc + k]] = live ? 0 : 1; }
   });
   if (hv_co) { Ct_off.HostRead(); }
   if (hv_ct) { Ct.HostRead(); }
   if (hv_go) { G_off.HostRead(); }
   if (hv_g) { G.HostRead(); }
   if (hv_ho) { H_off.HostRead(); }
   if (hv_h) { H.HostRead(); }
}

void MixedSystemHybridization::MarkEmptyTraceRows() const
{
   // On the device when the trace space admits BuildTraceHMap()'s
   // (face, local dof) map -- serial, one dof count a face, every dof on
   // exactly one face, DIAG_ONE/ZERO, which is every configuration that
   // reads this marker (Gradient::Mult() applies it under DIAG_ONE only) --
   // and no prolongation to sum through. This runs once per matrix-free
   // gradient, so the host loop below cost a download of Ct, G and H and a
   // pass over every face each time (device-route audit, 2026-11-20). The
   // host loop stays for what the map refuses: a nonconforming trace (the
   // prolongation pass) and a non-uniform face, neither of which a batched
   // route takes.
   const Operator *P = ParallelC() ? c_fes.GetProlongationMatrix()
                       : static_cast<const Operator*>(
                          c_fes.GetConformingProlongation());
   const TraceHMap *tm = P ? NULL : BuildTraceHMap();
   if (tm && tm->ncdofs == c_fes.GetVSize()
       && Ct_offsets.Size() == tm->NF + 1)
   {
      mf_diag_marker.SetSize(tm->ncdofs);
      static const Array<int> no_off;
      static const Vector no_data;
      const bool g = G_data.Size() > 0, h = H_data.Size() > 0;
      HDGMarkEmptyTraceRows(tm->NF, tm->nc, tm->face_dofs, Ct_offsets, Ct_data,
                            g ? G_offsets : no_off, g ? G_data : no_data,
                            h ? H_offsets : no_off, h ? H_data : no_data,
                            mf_diag_marker);
      return;
   }

   // Ct, G and H are read raw below, after a gradient that may have written
   // them on the device; see FaceBlocksToHost().
   FaceBlocksToHost();
   mf_diag_marker.SetSize(c_fes.GetVSize());
   // The previous gradient's Mult() read the marker on the device
   // (HDGCopyMarkedRows()), and it is refilled through raw host writes.
   mf_diag_marker.HostWrite();
   mf_diag_marker = 1;   // 1 = no face carrying this dof contributes anything

   Array<int> c_dofs;
   const int NF = fes.GetMesh()->GetNumFaces();
   for (int f = 0; f < NF; f++)
   {
      // The trace row of a face is Ct^T u_l + G p_l + H x_f, so those three
      // are what can make it non-empty. E is not among them: it feeds the
      // local right-hand side, and if Ct, G and H all vanish the row is zero
      // whatever the local fields are.
      bool live = false;
      for (int i = Ct_offsets[f]; i < Ct_offsets[f+1] && !live; i++)
      {
         if (Ct_data[i] != 0.) { live = true; }
      }
      if (!live && G_data.Size() > 0)
      {
         for (int i = G_offsets[f]; i < G_offsets[f+1] && !live; i++)
         {
            if (G_data[i] != 0.) { live = true; }
         }
      }
      if (!live && H_data.Size() > 0)
      {
         for (int i = H_offsets[f]; i < H_offsets[f+1] && !live; i++)
         {
            if (H_data[i] != 0.) { live = true; }
         }
      }
      if (!live) { continue; }

      c_fes.GetFaceVDofs(f, c_dofs);
      for (int i = 0; i < c_dofs.Size(); i++)
      {
         mf_diag_marker[FiniteElementSpace::DecodeDof(c_dofs[i])] = 0;
      }
   }

   // That marker is in L-dofs, and the operator this is applied in works in
   // true dofs. Where the two differ, a true dof is empty only if every L-dof
   // feeding it is: sum the live flags through the prolongation and read off
   // the zeros. In parallel the assembled counterpart of this is
   // HypreParMatrix::EliminateZeroRows(), which is likewise a true-dof
   // operation.
   if (!P) { return; }

   Vector live_l(mf_diag_marker.Size()), live_t(P->Width());
   for (int i = 0; i < live_l.Size(); i++)
   {
      live_l(i) = mf_diag_marker[i] ? 0.0 : 1.0;
   }
   P->MultTranspose(live_l, live_t);

   mf_diag_marker.SetSize(live_t.Size());
   for (int i = 0; i < live_t.Size(); i++)
   {
      mf_diag_marker[i] = (live_t(i) == 0.0) ? 1 : 0;
   }
}


void MixedSystemHybridization::EnableNPC()
{
   MFEM_VERIFY(!bfin, "EnableNPC() must be called before the hybridization is "
               "finalized; it changes what Finalize() keeps.");
   if (bnpc) { return; }
   bnpc = true;

   // Init() gates AllocH() on NPCEnabled(), so a flag set after it has run
   // leaves H_data empty and GetHFaceMatrix() over a null pointer. Init()
   // normally HAS run by now: the hybridization does not exist until
   // MixedSystemForm::EnableHybridization() has made it, and that is what calls
   // Init(). Ct_data.Size() is Init()'s own "already run" test, reused here.
   if (Ct_data.Size() && !H_data.Size()) { AllocH(); }
}

void MixedSystemHybridization::SetGradientMode(GradientMode mode)
{
   if (mode == grad_mode) { return; }

   grad_mode = mode;

   // Whatever was built belongs to the mode that built it.
   Grad.reset();
   pGrad.Clear();
}

void MixedSystemHybridization::SetAssemblyMode(AssemblyMode mode)
{
   if (mode == AssemblyMode::Threaded)
   {
      // Refused rather than quietly downgraded. A caller that asks for this
      // is asking a performance question, and answering it with the serial
      // loop would report a speedup nobody got.
#ifndef MFEM_USE_OPENMP
      MFEM_ABORT("AssemblyMode::Threaded needs MFEM_USE_OPENMP, and this build "
                 "has none: mfem::forall and every omp pragma in it reduce to "
                 "a serial loop.");
#endif
#ifndef MFEM_THREAD_SAFE
      MFEM_ABORT("AssemblyMode::Threaded needs MFEM_THREAD_SAFE: without it "
                 "GetElementFaces() keeps its orientation scratch in a "
                 "function-local static that every thread would share.");
#endif
      // WARNED rather than aborted, and the asymmetry from the two above is
      // that those are properties of the BUILD while this is a property of a
      // Device the caller may well have configured for something else -- a
      // trace solve on cuDSS, say. Aborting would refuse a configuration that
      // is otherwise sound and merely runs these loops serially.
      //
      // Said once, because the alternative is a caller who asked for threads,
      // did not get them, and has no way to find out but to time it. See
      // ThreadHostLoops() for what was measured.
      if (Device::Allows(Backend::DEVICE_MASK))
      {
         static bool warned = false;
         if (!warned)
         {
            warned = true;
            MFEM_WARNING("AssemblyMode::Threaded has been declined because a "
                         "Device is configured: MFEM's memory bookkeeping is "
                         "live only then and is not thread-safe, and these "
                         "loops build per-thread scratch inside the parallel "
                         "region. The element-local loops run serially; every "
                         "answer is unchanged. See ThreadHostLoops().");
         }
      }
   }

   asm_mode = mode;
}

/** @brief A correctly sized zero load, for the NPC gradient passes.

    ConstructGrad() does not read the right-hand side, so a gradient pass has
    no use for one -- but MultNL() and ParMultNL() both reach into the
    BlockVector they are handed before dispatching, and @a mixed_system_rhs is only
    filled as a side effect of ReduceRHS(), which NPC never calls. Depending on
    that side effect worked in serial only because the tests happened to call
    FormLinearSystem() first, and segfaulted in parallel the moment they did
    not. */
void MixedSystemHybridization::ZeroLoad(BlockVector &b, bool true_dofs) const
{
   Array<int> offs(3);
   offs[0] = 0;
   offs[1] = true_dofs ? fes.GetTrueVSize() : fes.GetVSize();
   offs[2] = true_dofs ? fes_p.GetTrueVSize() : fes_p.GetVSize();
   offs.PartialSum();
   b.Update(offs);
   b = 0.;
}

const Operator *MixedSystemHybridization::TraceProlongation() const
{
#ifdef MFEM_USE_MPI
   if (ParallelC()) { return c_fes.GetProlongationMatrix(); }
#endif
   // NULL for a serial DG_Interface trace space, where true dofs are L-dofs.
   return c_fes.GetConformingProlongation();
}

void MixedSystemHybridization::LocalResidual(int el, const Array<int> &faces,
                                             const BlockVector &x_l,
                                             const Vector &bu_l, const Vector &bp_l,
                                             const Vector &u_l, const Vector &p_l,
                                             Vector &ru_l, Vector &rp_l,
                                             TransWorkspace &ws,
                                             const Vector *elem_flux_row,
                                             bool skip_interior_faces) const
{
   // The local equations are lop(u, p) = (bu_l, bp_l) -- that is what the
   // local nonlinear solve solves in the other ordering -- so the residual is
   // one evaluation of the same operator rather than a solve with it.
   LocalNLOperator lop(*this, el, x_l, faces, ws, elem_flux_row,
                       skip_interior_faces);

   // From @a ws and not two locals: see TransWorkspace::lr_xv.
   BlockVector &xv = ws.lr_xv, &rv = ws.lr_rv;
   xv.Update(lop.GetOffsets());
   rv.Update(lop.GetOffsets());
   xv.GetBlock(0) = u_l;
   xv.GetBlock(1) = p_l;

   lop.Mult(xv, rv);

   ru_l = rv.GetBlock(0);
   ru_l -= bu_l;
   rp_l = rv.GetBlock(1);
   rp_l -= bp_l;
}

void MixedSystemHybridization::MultInv(int el, const Vector &bu,
                                       const Vector &bp,
                                       Vector &u, Vector &p, bool with_bnl,
                                       Vector *wk) const
{
   // ONE temporary, and @a wk is how a caller in an element loop stops it
   // being a fresh allocation per element: Vector::SetSize() does not shrink,
   // so a Vector hoisted above the loop is sized once for the mesh. Measured
   // at 1,024 malloc/free pairs on `convdiff -p 6 -nl -dg -hb -npc` at 256
   // elements -- exactly one per call, from NPCReduce() and NPCRecover().
   // A parameter and not a member, per this class's standing rule.
   //
   // The `AiBtSibp` that used to be declared beside it was never used.
   Vector local_wk;
   Vector &AiBtSiBAibu = wk ? *wk : local_wk;

   const int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];

   MFEM_ASSERT(bu.Size() == a_dofs_size &&
               bp.Size() == d_dofs_size, "Incompatible size");

   // Load LU decomposition of A and Schur complement

   LUFactors LU_A(&Af_data[Af_offsets[el]], &Af_ipiv[Af_f_offsets[el]]);
   // @a with_bnl is exactly "these are the Jacobian's blocks", and under
   // LocalOpType::FluxNL the Jacobian's Schur complement lives in Sf_data --
   // Df_data being the factored linear potential mass there. Everywhere else
   // the two coincide.
   const bool fluxnl_schur = (with_bnl && lop_type == LocalOpType::FluxNL
                              && Sf_data.Size() == Df_data.Size());
   LUFactors LU_S(fluxnl_schur ? &Sf_data[Df_offsets[el]]
                  : &Df_data[Df_offsets[el]],
                  fluxnl_schur ? &Sf_ipiv[Df_f_offsets[el]]
                  : &Df_ipiv[Df_f_offsets[el]]);

   // Load B. TWO views, and the distinction is not cosmetic: this routine
   // uses B in BOTH roles -- non-transposed just below as the (1,0) block,
   // and transposed further down as the (0,1) block, which already carries
   // its own addend in Bnl_data. Substituting one view for both puts the
   // (1,0) addend into the (0,1) application and the first Newton step comes
   // back inf. with_bnl is exactly the "this is a gradient application"
   // predicate the (1,0) block needs; it does not have to be widened.
   const DenseMatrix B(const_cast<real_t*>(&Bf_data[Bf_offsets[el]]),
                       d_dofs_size, a_dofs_size);
   DenseMatrix Bg;
   GetGradBMatrix(el, with_bnl, Bg);

   //u = A^-1 bu
   u.SetSize(bu.Size());
   u = bu;
   LU_A.Solve(u.Size(), 1, u.GetData());

   //p = -S^-1 (B A^-1 bu - bp)
   p.SetSize(bp.Size());
   Bg.Mult(u, p);

   p -= bp;

   LU_S.Solve(p.Size(), 1, p.GetData());
   p.Neg();

   //u += -A^-1 B^T S^-1 (B A^-1 bu - bp)
   AiBtSiBAibu.SetSize(B.Width());
   B.MultTranspose(p, AiBtSiBAibu);

   if (with_bnl)
   {
      // The (0,1) block is s B^T + Bnl with s = -1 when symmetrized, and the
      // term below is applied with the factor -s, so Bnl enters here scaled by
      // s to come out with the factor -1 it needs.
      DenseMatrix Bnl;
      if (GetBnlMatrix(el, Bnl))
      {
         Bnl.AddMult_a((bsym)?(-1.):(1.), p, AiBtSiBAibu);
      }
   }

   LU_A.Solve(AiBtSiBAibu.Size(), 1, AiBtSiBAibu.GetData());

   if (bsym) { u += AiBtSiBAibu; }
   else { u -= AiBtSiBAibu; }
}

void MixedSystemHybridization::RefineLocalSolve(int el, const Vector &bu,
                                                const Vector &bp, Vector &u,
                                                Vector &p) const
{
   MFEM_VERIFY(Af_unf_data.Size() == Af_offsets.Last()
               && Df_unf_data.Size() == Df_offsets.Last(),
               "SetLocalRefinement() was turned on after the hybridized "
               "system was formed, so A and D were factored without a copy; "
               "set it before FormLinearSystem().");

   const int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];

   const DenseMatrix A(Af_unf_data.GetData() + Af_offsets[el],
                       a_dofs_size, a_dofs_size);
   const DenseMatrix D(Df_unf_data.GetData() + Df_offsets[el],
                       d_dofs_size, d_dofs_size);
   const DenseMatrix B(const_cast<real_t*>(&Bf_data[Bf_offsets[el]]),
                       d_dofs_size, a_dofs_size);

   // The system MultInv() solves: A u + s B^T p = bu, B u + D p = bp, with
   // s = -1 when bsym and +1 otherwise. The residual is ACCUMULATED IN DOUBLE
   // whatever real_t is: in single precision that is what takes the
   // potential to the trace's own noise rather than about twice it, and in
   // double it is the same arithmetic.
   const double s = bsym ? -1. : 1.;
   Vector ru(a_dofs_size), rp(d_dofs_size);
   if (compensated_residual)
   {
      // SetCompensatedResidual(): the same rows as compensated dot products
      // in real_t; see HDGLocalResidualBatched().
      const real_t sr = real_t(-s);
      for (int i = 0; i < a_dofs_size; i++)
      {
         real_t sum = bu(i), c = 0.0;
         for (int j = 0; j < a_dofs_size; j++) { HDGPairAddProduct(-A(i,j), u(j), sum, c); }
         for (int j = 0; j < d_dofs_size; j++) { HDGPairAddProduct(sr * B(j,i), p(j), sum, c); }
         ru(i) = sum + c;
      }
      for (int i = 0; i < d_dofs_size; i++)
      {
         real_t sum = bp(i), c = 0.0;
         for (int j = 0; j < a_dofs_size; j++) { HDGPairAddProduct(-B(i,j), u(j), sum, c); }
         for (int j = 0; j < d_dofs_size; j++) { HDGPairAddProduct(-D(i,j), p(j), sum, c); }
         rp(i) = sum + c;
      }
   }
   else
   {
      for (int i = 0; i < a_dofs_size; i++)
      {
         double r = bu(i);
         for (int j = 0; j < a_dofs_size; j++) { r -= double(A(i,j)) * u(j); }
         for (int j = 0; j < d_dofs_size; j++) { r -= s * double(B(j,i)) * p(j); }
         ru(i) = real_t(r);
      }
      for (int i = 0; i < d_dofs_size; i++)
      {
         double r = bp(i);
         for (int j = 0; j < a_dofs_size; j++) { r -= double(B(i,j)) * u(j); }
         for (int j = 0; j < d_dofs_size; j++) { r -= double(D(i,j)) * p(j); }
         rp(i) = real_t(r);
      }
   }

   Vector du, dp;
   MultInv(el, ru, rp, du, dp);
   u += du;
   p += dp;
}

void MixedSystemHybridization::MultInvBlocked(int el, const DenseMatrix &bu,
                                              const DenseMatrix &bp, DenseMatrix &u,
                                              DenseMatrix &p, bool with_bnl,
                                              DenseMatrix *wk) const
{
   // A transcription of MultInv() with the column count carried through.
   // Every line below has a one-column counterpart there and the two are
   // pinned against each other by a unit case; if one changes, so must the
   // other.
   DenseMatrix local_wk;
   DenseMatrix &AiBtSiBAibu = wk ? *wk : local_wk;

   const int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];
   const int ncols = bu.Width();

   MFEM_ASSERT(bu.Height() == a_dofs_size && bp.Height() == d_dofs_size &&
               bp.Width() == ncols, "Incompatible size");

   // Load LU decomposition of A and Schur complement

   LUFactors LU_A(&Af_data[Af_offsets[el]], &Af_ipiv[Af_f_offsets[el]]);
   const bool fluxnl_schur = (with_bnl && lop_type == LocalOpType::FluxNL
                              && Sf_data.Size() == Df_data.Size());
   LUFactors LU_S(fluxnl_schur ? &Sf_data[Df_offsets[el]]
                  : &Df_data[Df_offsets[el]],
                  fluxnl_schur ? &Sf_ipiv[Df_f_offsets[el]]
                  : &Df_ipiv[Df_f_offsets[el]]);

   // Load B

   const DenseMatrix B(const_cast<real_t*>(&Bf_data[Bf_offsets[el]]),
                       d_dofs_size, a_dofs_size);

   //u = A^-1 bu -- one LAPACK call for every column, LUFactors::Solve()'s
   //second argument having been a column count all along
   u.SetSize(a_dofs_size, ncols);
   u = bu;
   LU_A.Solve(a_dofs_size, ncols, u.Data());

   //p = -S^-1 (B A^-1 bu - bp)
   p.SetSize(d_dofs_size, ncols);
   // Qualified: MixedSystemHybridization::Mult() hides the namespace-scope
   // dense product, and so does AddMult() below.
   mfem::Mult(B, u, p);

   p -= bp;

   LU_S.Solve(d_dofs_size, ncols, p.Data());
   p.Neg();

   //u += -A^-1 B^T S^-1 (B A^-1 bu - bp)
   AiBtSiBAibu.SetSize(a_dofs_size, ncols);
   mfem::MultAtB(B, p, AiBtSiBAibu);

   if (with_bnl)
   {
      DenseMatrix Bnl;
      if (GetBnlMatrix(el, Bnl))
      {
         mfem::AddMult_a((bsym)?(-1.):(1.), Bnl, p, AiBtSiBAibu);
      }
   }

   LU_A.Solve(a_dofs_size, ncols, AiBtSiBAibu.Data());

   if (bsym) { u += AiBtSiBAibu; }
   else { u -= AiBtSiBAibu; }
}

bool MixedSystemHybridization::CanBatchLocalSolve() const
{
   const int NE = fes.GetNE();

   // The condition is about STORAGE, not about which local operator is in
   // play: MultInvBatched() is a transcription of MultInv() and is valid
   // wherever MultInv() is, so what it needs is that the three arrays it
   // views as DenseTensors are present, are one block size, and are laid out
   // el*n*n. A first draft tested lop_type != FullNL instead and refused
   // every LINEAR problem, because lop_type is assigned only in the nonlinear
   // branch of Finalize() and its FullNL default therefore also means "not
   // decided". The test's own REQUIRE(can_batch_solve) is what said so.
   //
   // A zero block size is uniform but degenerate here, unlike in
   // CanBatchLocalFactor(): there is no solve to batch without a D block.
   return lfac_mode == LocalFactorMode::Batched
          && UniformBlockSize(Af_f_offsets, NE) > 0
          && UniformBlockSize(Df_f_offsets, NE) > 0
          && Af_data.Size() == Af_offsets.Last()
          && Df_data.Size() == Df_offsets.Last()
          && Bf_data.Size() == Bf_offsets.Last();
}

void MixedSystemHybridization::MultInvBatched(const Vector &bu,
                                              const Vector &bp,
                                              Vector &u, Vector &p,
                                              bool with_bnl) const
{
   const int NE = fes.GetNE();
   const int na = UniformBlockSize(Af_f_offsets, NE);
   const int nd = UniformBlockSize(Df_f_offsets, NE);

   MFEM_VERIFY(na > 0 && nd > 0,
               "The local blocks are not all one size; CanBatchLocalSolve() "
               "answers that before this is called.");
   // K right-hand sides per element, (n, K, NE); see the declaration.
   const int ncols = (na * NE > 0) ? bu.Size() / (na * NE) : 0;
   MFEM_ASSERT(ncols >= 1 && bu.Size() == na * ncols * NE
               && bp.Size() == nd * ncols * NE, "Incompatible size");
   MFEM_CONTRACT_VAR(ncols);

   // Which array holds the Schur complement -- the same question MultInv()
   // asks, and for the same reason.
   const bool fluxnl_schur = (with_bnl && lop_type == LocalOpType::FluxNL
                              && Sf_data.Size() == Df_data.Size());
   const Vector &S_data = fluxnl_schur ? Sf_data : Df_data;
   const Array<int> &S_ipiv = fluxnl_schur ? Sf_ipiv : Df_ipiv;

   // NewMemoryAndSize and not the raw-pointer constructor, for the reason
   // spelled out in InvertA(): the latter goes through Memory::Wrap(), which
   // sets VALID_HOST with no device type and pins every kernel below to the
   // host however the Device is configured.
   DenseTensor A, S, B, Bt;
   A.NewMemoryAndSize(Af_data.GetMemory(), na, na, NE, false);
   S.NewMemoryAndSize(S_data.GetMemory(), nd, nd, NE, false);
   // TWO tensors over the same shape, for the reason the dense MultInv()
   // spells out at length: this routine uses B in BOTH roles -- @a B
   // non-transposed as the (1,0) block, @a Bt transposed as the (0,1) one,
   // which already carries its own addend in Bnl_data. One tensor for both
   // puts the (1,0) addend into the (0,1) application and the first Newton
   // step comes back inf. @a with_bnl is exactly "these are the Jacobian's
   // blocks", the same predicate the dense route passes to
   // GetGradBMatrix(). They are the same memory whenever Bg_data is empty,
   // which is every problem with no solution-dependent (1,0) term.
   B.NewMemoryAndSize(GradBStore(with_bnl, Bg_empty, Bg_data, Bf_data)
                      .GetMemory(), nd, na, NE, false);
   Bt.NewMemoryAndSize(Bf_data.GetMemory(), nd, na, NE, false);

   u.SetSize(bu.Size());
   p.SetSize(bp.Size());

   // Every BatchedLinAlg entry point reads and writes through Read()/Write()
   // with their default on_dev = true, so the tensors go to the device
   // whatever their Memory says. The Vector element-wise operations between
   // them do NOT -- they follow UseDevice() -- so without this the route
   // ping-pongs: the batched product writes p on the device, `p -= bp` pulls
   // it back to run on the host, the next solve pushes it up again. Correct
   // either way, and three transfers per call slower.
   bu.UseDevice(true);
   bp.UseDevice(true);
   u.UseDevice(true);
   p.UseDevice(true);

   //u = A^-1 bu
   u = bu;
   BatchedLinAlg::LUSolve(A, Af_ipiv, u);

   //p = -S^-1 (B A^-1 bu - bp)
   //
   // beta = 0 and a separate subtraction, NOT beta = -1 folding bp into the
   // product: the batched kernel scales y by beta BEFORE accumulating, so
   // -bp + sum and sum - bp round differently and the route stops being
   // bit-for-bit the per-element one. The extra pass is a vector's worth of
   // work against a matrix's.
   BatchedLinAlg::AddMult(B, u, p, 1.0, 0.0);
   p -= bp;
   BatchedLinAlg::LUSolve(S, S_ipiv, p);
   p.Neg();

   //u += -A^-1 (B^T + Bnl) S^-1 (B A^-1 bu - bp)
   Vector t(bu.Size());
   t.UseDevice(true);
   BatchedLinAlg::AddMult(Bt, p, t, 1.0, 0.0, BatchedLinAlg::Op::T);

   if (with_bnl)
   {
      // The guard GetBnlMatrix() applies per element, applied once -- neither
      // half of it depends on the element.
      if (!Bnl_empty && Bnl_data.Size() == Bf_offsets.Last())
      {
         // Bnl is stored TRANSPOSED against B -- (a_dofs, d_dofs) per
         // element, the shape GetBnlMatrix() hands out -- so this is an
         // untransposed product, and it accumulates with the sign MultInv()
         // gives it.
         DenseTensor Bnl;
         Bnl.NewMemoryAndSize(Bnl_data.GetMemory(), na, nd, NE, false);
         BatchedLinAlg::AddMult(Bnl, p, t, (bsym) ? (-1.) : (1.), 1.0);
      }
   }

   BatchedLinAlg::LUSolve(A, Af_ipiv, t);

   if (bsym) { u += t; }
   else { u -= t; }
}

/** @brief When ConstructGrad()'s A and D work is exactly `A = A_lin` and
    `D = D_lin`, do both as whole-array copies and return true.

    **On a problem with no nonlinear ELEMENT integrator that is all it is.**
    ConstructGrad() then runs `A = 0.; A += A_lin;` and `D = 0.; D += D_lin;`
    through DenseMatrix views per element -- 1.66 M host writes per gradient
    at order 2 on 64x64 -- to compute a copy. Hoisted here it is two Vector
    assignments, which are device operations when the storage is
    device-resident, and the element loop then skips the blocks entirely.

    Every condition below is a member flag rather than anything per element,
    which is what makes the whole-array form equivalent: if the branch is a
    copy for one element it is a copy for all of them. Asked once per
    MultNL(), because asking per element is how the face-constraint decision
    used to walk every face inside the element loop.

    See the body for why the copy is a HOST one. */
bool MixedSystemHybridization::CopyLinearGradBlocks() const
{
   // A BLOCK nonlinearity puts a real Jacobian in the blocks, and then it is
   // not a copy.
   if (m_nlfi) { return false; }

   // **A bilinear integrator on a NONLINEAR mass slot is handled here rather
   // than refused, and it has to be.** Refusing sent the gradient back to
   // evaluating the integrator per element while LinearResidualBatched() had
   // already frozen the residual at once-assembled blocks -- two different
   // operators. See EnsureResidualCache() for the measurement.
   //
   // Gated on CanBatchLinearResidual() and not on HDGIntegratorIsLinear()
   // alone, so that gradient-frozen happens exactly when residual-frozen
   // does: if the batched residual declines for any other reason the element
   // loop runs live, and this must then decline too.
   const bool nlf_slots = (m_nlfi_u != NULL) || (m_nlfi_p != NULL);
   if (nlf_slots && !CanBatchLinearResidual()) { return false; }
   // The specialised local operators keep their own block factored in place
   // and ConstructGrad() deliberately leaves it alone.
   if (lop_type == LocalOpType::PotNL || lop_type == LocalOpType::FluxNL)
   { return false; }
   // Nothing to copy FROM. `= 0.` alone is still a whole-array operation but
   // is not what this routine promises, so it is refused rather than
   // half-done.
   // With a bilinear m_nlfi_u standing in for A the linear store is empty,
   // which is the same alternative AddMultA() takes; D is additive either way.
   if (!m_nlfi_u && A_empty) { return false; }
   if (D_empty) { return false; }
   if (!m_nlfi_u && Af_lin_data.Size() != Af_data.Size()) { return false; }
   if (Df_lin_data.Size() != Df_data.Size()) { return false; }
   if (Af_data.Size() == 0 || Df_data.Size() == 0) { return false; }
   if (nlf_slots)
   {
      const int NE = fes.GetNE();
      if (!EnsureResidualCache(UniformBlockSize(Af_f_offsets, NE),
                               UniformBlockSize(Df_f_offsets, NE)))
      { return false; }
      if (m_nlfi_u && res_cache->Au_all.Size() != Af_data.Size())
      { return false; }
      if (m_nlfi_p && res_cache->Dp_all.Size() != Df_data.Size())
      { return false; }
   }

   // **A HOST copy, and it was a device one until Device("debug") segfaulted
   // on it.** A device assignment leaves these two arrays device-valid, and
   // every consumer downstream -- ConstructGrad()'s own DenseMatrix views,
   // LocalNLOperator, the per-element MultInv() -- reaches them through
   // `&Af_data[off]`, a raw host pointer that neither syncs nor invalidates.
   // So the copy has to end with the host owning them, which is this file's
   // standing rule arriving from the other direction: SyncLocalBlocksToHost()
   // exists to take exactly this ownership.
   //
   // The win is not the device then, and it does not need to be: what this
   // removes is 2*NE DenseMatrix constructions and a zero-then-add per
   // element -- 1.66 M host writes at order 2 on 64x64 -- in favour of two
   // memcpys. Making it a device copy needs the CONSUMERS batched first,
   // which is the open item, not this one.
   real_t *a_dst = Af_data.HostWrite();
   const real_t *a_src = m_nlfi_u ? res_cache->Au_all.HostRead()
                         : Af_lin_data.HostRead();
   std::memcpy(a_dst, a_src, Af_data.Size()*sizeof(real_t));
   real_t *d_dst = Df_data.HostWrite();
   const real_t *d_src = Df_lin_data.HostRead();
   std::memcpy(d_dst, d_src, Df_data.Size()*sizeof(real_t));
   // ADDITIVE for D, which mirrors AddMultDE(): the linear store holds the
   // face constraint's contribution and the mass slot's is a further term.
   if (m_nlfi_p)
   {
      const real_t *p_src = res_cache->Dp_all.HostRead();
      const int n = Df_data.Size();
      for (int i = 0; i < n; i++) { d_dst[i] += p_src[i]; }
   }
   return true;
}

/** @brief Drop what was assembled ONCE on the promise that it does not move.

    A BilinearFormIntegrator installed on a nonlinear mass form is assembled
    once and reused -- see EnsureResidualCache() -- which is right when its
    coefficients are fixed and wrong when they are a parameter the caller
    sweeps. The type system cannot tell those apart, so this is the caller's
    declaration that they moved. Cheap: the blocks are rebuilt on the next
    residual or gradient.

    It does NOT clear Af_data, Df_data or the assembled gradient, so it is not
    Reset(): a caller changing a coefficient on a form still has to
    re-Assemble() that form for the LINEAR blocks to follow, which is the
    contract those have always had. */
void MixedSystemHybridization::InvalidateCoefficientCache()
{
   res_cache.reset();
   // The condensation blocks are built from A, B and the trace constraint,
   // every one of which a moving coefficient rewrites; see CondensationCache.
   cond_cache.reset();
}

void MixedSystemHybridization::ConstructGrad(int el, const Array<int> &faces,
                                             TransWorkspace &ws,
                                             const BlockVector &x_l,
                                             const Vector &u_l, const Vector &p_l,
                                             bool skip_interior_faces,
                                             bool ad_done) const
{
   const FiniteElement *fe_u = fes.GetFE(el);
   const FiniteElement *fe_p = fes_p.GetFE(el);
   const int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];
   fes.GetMesh()->GetElementTransformation(el, &ws.elem);
   ElementTransformation *Tr = &ws.elem;

   DenseMatrix A(&Af_data[Af_offsets[el]], a_dofs_size, a_dofs_size);
   DenseMatrix D(&Df_data[Df_offsets[el]], d_dofs_size, d_dofs_size);
   LUFactors LU_A(A.GetData(), &Af_ipiv[Af_f_offsets[el]]);

   if (m_nlfi)
   {
      // Block (0,1) is d(flux residual)/dp. Discarding it -- which is what
      // this did -- leaves the local Jacobian inconsistent with the local
      // residual whenever the flux law depends on the potential, and Newton
      // then converges only to first order in that dependence rather than
      // quadratically. Block (1,0) used to stay NULL on the grounds that the
      // divergence form is linear, so B is already exact in Bf_data. That
      // holds for every flux law, and NOT for a term evaluated at the
      // postprocessed potential, which depends on the flux through u*. It is
      // collected into Bg_data and read back through GetGradBMatrix().
      // Six of the seven out of @a ws; see cg_grad_A there for what they cost
      // as locals and why the clear below is not optional. grad_Apu is a
      // local because only an interpolatory reaction writes it -- an empty
      // DenseMatrix allocates nothing -- and a member on the workspace would
      // change a layout for it.
      Array<const FiniteElement*> &fe_arr = ws.cg_fe_arr;
      Array<const Vector*> &x_arr = ws.cg_x_arr;
      Array2D<DenseMatrix*> &grad_arr = ws.cg_grad_arr;
      DenseMatrix &grad_A = ws.cg_grad_A;
      DenseMatrix &grad_D = ws.cg_grad_D;
      DenseMatrix &grad_Aup = ws.cg_grad_Aup;
      DenseMatrix grad_Apu;
      fe_arr.SetSize(2); fe_arr[0] = fe_u;  fe_arr[1] = fe_p;
      x_arr.SetSize(2);  x_arr[0] = &u_l;   x_arr[1] = &p_l;
      grad_arr.SetSize(2,2);
      grad_arr(0,0) = &grad_A;
      grad_arr(1,0) = &grad_Apu;
      grad_arr(0,1) = &grad_Aup;
      grad_arr(1,1) = &grad_D;
      // "The integrator wrote this block" is read off Height() below, so the
      // previous element's size must not be carried in.
      grad_A.SetSize(0, 0);
      grad_D.SetSize(0, 0);
      grad_Aup.SetSize(0, 0);
      // **Under PotNL the flux row is not asked for, and that is not an
      // optimisation.** A here is the FACTORED linear flux mass -- InvertA()
      // ran at Finalize() and nothing rebuilds it -- so writing anything into
      // it destroys the factorisation every later solve depends on. The
      // integrator promised through GetBlockRowMask() that it writes no flux
      // row, and Finalize() selected this branch on that promise; asking for
      // the blocks anyway would get a zero matrix from a well-behaved
      // implementor and zero the factors.
      const bool pot_row_only = (lop_type == LocalOpType::PotNL);
      if (pot_row_only) { grad_arr(0,0) = NULL; grad_arr(0,1) = NULL; }
      m_nlfi->AssembleElementGrad(fe_arr, *Tr, x_arr, grad_arr);
      if (!pot_row_only)
      {
         if (grad_A.Height() != 0) { A = grad_A; }
         else { A = 0.; }
      }
      if (grad_D.Height() != 0) { D = grad_D; }
      else { D = 0.; }

      if (grad_Aup.Height() != 0)
      {
         MFEM_VERIFY(grad_Aup.Height() == a_dofs_size &&
                     grad_Aup.Width() == d_dofs_size,
                     "The (0,1) element gradient block is "
                     << grad_Aup.Height() << "x" << grad_Aup.Width()
                     << ", expected " << a_dofs_size << "x" << d_dofs_size);
         // Never inside an active parallel region: MultNL() sizes the array
         // before a threaded loop, because reallocating it here frees the
         // buffer every other thread is writing through.
         if (Bnl_data.Size() != Bf_offsets.Last())
         {
#ifdef MFEM_USE_OPENMP
            MFEM_ASSERT(!omp_in_parallel(), "Bnl_data reallocated inside a "
                        "threaded element loop");
#endif
            Bnl_data.SetSize(Bf_offsets.Last());
            Bnl_data = 0.;
         }
         DenseMatrix Bnl(&Bnl_data[Bf_offsets[el]], a_dofs_size, d_dofs_size);
         Bnl = grad_Aup;
         // The flag is the one member every thread of the loop may write, so
         // the write and the read below are atomic. A stale read is harmless:
         // it only skips zeroing the block of an element that wrote none, and
         // while the flag reads true no call has written that block, so it is
         // still the zero it was sized with.
#ifdef MFEM_USE_OPENMP
         #pragma omp atomic write
#endif
         Bnl_empty = false;
      }
      else
      {
         bool bnl_empty;
#ifdef MFEM_USE_OPENMP
         #pragma omp atomic read
#endif
         bnl_empty = Bnl_empty;
         if (!bnl_empty)
         {
            DenseMatrix Bnl(&Bnl_data[Bf_offsets[el]], a_dofs_size,
                            d_dofs_size);
            Bnl = 0.;
         }
      }

      if (grad_Apu.Height() != 0)
      {
         MFEM_VERIFY(grad_Apu.Height() == d_dofs_size &&
                     grad_Apu.Width() == a_dofs_size,
                     "The (1,0) element gradient block is "
                     << grad_Apu.Height() << "x" << grad_Apu.Width()
                     << ", expected " << d_dofs_size << "x" << a_dofs_size);
         // Never inside an active parallel region; MultNL() sizes and seeds
         // the array before a threaded loop.
         if (Bg_data.Size() != Bf_offsets.Last())
         {
#ifdef MFEM_USE_OPENMP
            MFEM_ASSERT(!omp_in_parallel(), "Bg_data reallocated inside a "
                        "threaded element loop");
#endif
            Bg_data.SetSize(Bf_offsets.Last());
            // Seeded with the LINEAR block, not with zero, and that is not
            // tidiness. Bnl_data can be zero-filled because it is an ADDEND:
            // an element whose block was never written contributes nothing.
            // This array REPLACES B at its readers, and Bg_empty goes false
            // as soon as the FIRST element writes, which exposes every
            // element the loop has not reached yet. Zero-filled, those read
            // B = 0, the Schur complement loses its divergence form, and the
            // first Newton step comes back inf.
            Bg_data = Bf_data;
         }
         // B PLUS the addend, not the addend alone: unlike Bnl_data, which
         // is an addend applied at four sites, every reader of this block
         // holds a VIEW onto Bf_data, which cannot be added into in place.
         DenseMatrix Bg(&Bg_data[Bf_offsets[el]], d_dofs_size, a_dofs_size);
         const DenseMatrix Bl(const_cast<real_t*>(&Bf_data[Bf_offsets[el]]),
                              d_dofs_size, a_dofs_size);
         Bg = Bl;
         Bg += grad_Apu;
         // Atomic for the reason Bnl_empty's is above. A stale read here
         // leaves an element that wrote nothing at the seed, which MultNL()
         // made the current Bf_data.
#ifdef MFEM_USE_OPENMP
         #pragma omp atomic write
#endif
         Bg_empty = false;
      }
      else
      {
         bool bg_empty;
#ifdef MFEM_USE_OPENMP
         #pragma omp atomic read
#endif
         bg_empty = Bg_empty;
         if (!bg_empty)
         {
            DenseMatrix Bg(&Bg_data[Bf_offsets[el]], d_dofs_size, a_dofs_size);
            const DenseMatrix Bl(const_cast<real_t*>(&Bf_data[Bf_offsets[el]]),
                                 d_dofs_size, a_dofs_size);
            Bg = Bl;
         }
      }
   }
   else if (!ad_done)
   {
      // if only linear data are present, A is already factored
      if (lop_type != LocalOpType::PotNL)
      {
         A = 0.;
      }
      // if only linear data are present, D is already factored
      if (lop_type != LocalOpType::FluxNL)
      {
         D = 0.;
      }
   }

   // **`!ad_done` belongs on the NONLINEAR branches too, and leaving it off
   // DOUBLE COUNTED.** CopyLinearGradBlocks() has already written A and D
   // when ad_done, so every write here is a second one. Before Tier 2 that
   // could not happen -- the copy refused outright whenever m_nlfi_u was set,
   // A_empty being true in that case -- so `if (m_nlfi_u)` needed no guard
   // and had none. Tier 2 made the copy handle a bilinear integrator on a
   // nonlinear slot, i.e. made ad_done and m_nlfi_u coexist, and the
   // unguarded `A += grad_A` then added the element flux mass on top of the
   // copy of itself.
   //
   // Measured on convdiff's own -nl shape (a plain VectorMassIntegrator on
   // GetFluxMassNonlinearForm()): the RESIDUAL was bit-identical to the
   // element loop -- 2.9217004681959e+00 to every digit -- while |S v| came
   // back 1.4826943370698e+01 against the loop's 2.5716073704950e+01. A
   // gradient that is not the derivative of the residual, again, and it cost
   // 20 of the 152 serial references: the 8 Newton and -npc cases DIVERGED
   // at a fixed ratio of 0.37 over 1000 iterations, and the 12 that merely
   // drifted were the ones whose default solver is LBFGS, which never asks
   // for a gradient. That split is what said "gradient", not "residual",
   // before anything was read.
   if (!ad_done && m_nlfi_u)
   {
      // ws.cg_grad_A rather than a local; nothing reads its size here, the
      // integrator sizing it itself, but it is the same object the block
      // branch above uses and so is cleared on the same rule.
      DenseMatrix &grad_A = ws.cg_grad_A;
      grad_A.SetSize(0, 0);
      m_nlfi_u->AssembleElementGrad(*fe_u, *Tr, u_l, grad_A);
      A += grad_A;
   }
   else if (!ad_done && !A_empty && lop_type != LocalOpType::PotNL)
   {
      DenseMatrix A_lin(const_cast<real_t*>(&Af_lin_data[Af_offsets[el]]),
                        a_dofs_size, a_dofs_size);
      A += A_lin;
   }

   if (!ad_done && m_nlfi_p)
   {
      DenseMatrix &grad_D = ws.cg_grad_D;
      grad_D.SetSize(0, 0);
      m_nlfi_p->AssembleElementGrad(*fe_p, *Tr, p_l, grad_D);
      D += grad_D;
   }
   // The linear D is an ADDITIONAL term, not an alternative, whenever a
   // nonlinear potential mass is present: Df_lin_data then holds whatever
   // was assembled linearly -- a linear face constraint, a linear M_p domain
   // mass, or both -- and nothing else supplies it. `!D_empty` is the exact
   // test for that, and is the whole condition.
   //
   // It used to read `(!m_nlfi_p || c_bfi_p) && !D_empty`, which was
   // REDUNDANT rather than wrong: Init() refused to allocate D under that
   // same condition, so !D_empty could not be true without it. Making
   // AssemblePotMassMatrix() allocate what it writes broke that coupling and
   // turned the c_bfi_p half into a live defect -- a linear M_p domain mass
   // alongside a nonlinear Mnl_p would have been assembled and then dropped
   // from both the residual and the gradient, silently, while D_empty said
   // it was there. Two other copies of this condition, in
   // LocalNLOperator's residual and gradient, were the same defect.
   if (!ad_done && !D_empty && lop_type != LocalOpType::FluxNL)
   {
      DenseMatrix D_lin(&Df_lin_data[Df_offsets[el]], d_dofs_size, d_dofs_size);
      D += D_lin;
   }

   // D and H accumulate over every integrator that touches a face; E and G did
   // not, because they hold one block per face and side and are rewritten
   // rather than reset between passes. A face reached by MORE THAN ONE
   // constraint integrator therefore kept only the LAST one's E and G, while
   // the residual added all of them -- so the gradient stopped being the
   // derivative of the residual. A boundary face is exactly that case: the
   // interior integrators arrive already summed into c_nlfi_p / c_nlfi, while
   // the boundary ones are kept as a list and applied one at a time.
   //
   // Measured on navierstokes -p 1 -stokes, a LINEAR problem where a correct
   // Jacobian converges in one Newton step: 35 steps at a fixed residual ratio
   // of 0.517, which is a fixed-point iteration rather than Newton. What named
   // the mechanism was adding a THIRD boundary integrator that is identically
   // zero -- it cannot change the residual by a bit -- and watching the case
   // that took one step take 61.
   //
   // It was invisible until a boundary trace component was left free, because
   // an essential trace dof gets a unit row and an eliminated column and a
   // wrong boundary E and G never reach the reduced system: -bcfull converges
   // in one step on the mesh where -bcphys took 35.
   //
   // The flag is per face and spans BOTH loops below, since c_nlfi_p and
   // c_nlfi write the same block.
   // From @a ws, not a local: one allocation per element per gradient, 512
   // pairs on the DHAT command, and the last site in this routine after the
   // six above. `= false` over the whole array is the initialisation it
   // needs anyway, so the hoist changes nothing about its use.
   Array<bool> &eg_written = ws.cg_eg_written;
   eg_written.SetSize(faces.Size());
   eg_written = false;

   // The frozen half of E and G, put back before the live pass accumulates on
   // top of it. This is the E/G counterpart of the `D += D_lin` above and it
   // has to go through @a eg_written rather than through an addition, because
   // those blocks are REWRITTEN rather than reset: seeding them and then
   // declaring them written is exactly what the flag is for. H needs nothing
   // here -- ReducedGradient() seeds it where it used to zero it.
   if (E_lin_data.Size())
   {
      for (int f = 0; f < faces.Size(); f++)
      {
         SeedLinearEG(el, faces[f], x_l.GetBlock(f).Size(), eg_written[f]);
      }
   }

   if (c_nlfi_p)
   {
      //bp += E x
      for (int f = 0; f < faces.Size(); f++)
      {
         const Vector &x_f = x_l.GetBlock(f);

         /* **A nonconforming MASTER face's gradient goes to the slaves too.**
            The same expansion the residual makes in MultNL(), and it has to be
            the same one: E and G are the coarse element's rows against a trace
            it reaches only through the master's dofs, so each slave's blocks
            are carried onto the master's slot with `E_s I` and `I^T G_s` --
            the transfer AssembleNCSlaveEGFaceMatrix() applies to the linear
            blocks, from the same GetNCSlaveTransfer(). H is left in the
            slave's own dofs, where the linear route leaves it and where
            ComputeH()'s RAP against the trace prolongation picks it up.

            @a eg_written is per face and therefore SHARED across the slaves of
            one master: the first slave clears the master's block and the rest
            accumulate onto it, which is exactly what the flag means one level
            up. */
         if (GetNCMasterSlaves(faces[f], ws.nc_slaves))
         {
            for (int s = 0; s < ws.nc_slaves.Size(); s++)
            {
               FaceElementTransformations *FTr_s =
                  SetupNCSlaveFace(ws.nc_slaves[s], x_f, ws.nc_I, ws.nc_x,
                                   ws.nc_face, ws.nc_f1, ws.nc_f2);
               AssembleHDGGrad(el, FTr_s, *c_nlfi_p, ws.nc_x, p_l,
                               eg_written[f], ws, &ws.nc_I, faces[f]);
            }
            continue;
         }

         FaceElementTransformations *FTr = GetFaceTransformation(faces[f], ws);

         if (FTr->Elem2No >= 0)
         {
            //interior -- left to AssembleNLFaceGradBatched() when asked
            if (skip_interior_faces) { continue; }
            AssembleHDGGrad(el, FTr, *c_nlfi_p, x_f, p_l, eg_written[f], ws);
         }
         else
         {
            //boundary
            const int bdr_attr = fes.GetMesh()->GetBdrAttribute(f_2_b[faces[f]]);

            for (size_t i = 0; i < boundary_constraint_pot_nonlin_integs.size(); i++)
            {
               if (boundary_constraint_pot_nonlin_integs_marker[i]
                   && (*boundary_constraint_pot_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

               AssembleHDGGrad(el, FTr, *boundary_constraint_pot_nonlin_integs[i], x_f,
                               p_l, eg_written[f], ws);
            }
         }
      }
   }

   if (c_nlfi)
   {
      //bp += E x
      for (int f = 0; f < faces.Size(); f++)
      {
         const Vector &x_f = x_l.GetBlock(f);

         /* The MASTER face, expanded exactly as the c_nlfi_p loop above
            expands it; the note there carries the reasoning. */
         if (GetNCMasterSlaves(faces[f], ws.nc_slaves))
         {
            for (int s = 0; s < ws.nc_slaves.Size(); s++)
            {
               FaceElementTransformations *FTr_s =
                  SetupNCSlaveFace(ws.nc_slaves[s], x_f, ws.nc_I, ws.nc_x,
                                   ws.nc_face, ws.nc_f1, ws.nc_f2);
               AssembleHDGGrad(el, FTr_s, *c_nlfi, ws.nc_x, u_l, p_l,
                               eg_written[f], &ws.nc_I, faces[f]);
            }
            continue;
         }

         FaceElementTransformations *FTr = GetFaceTransformation(faces[f], ws);

         if (FTr->Elem2No >= 0)
         {
            //interior -- left to AssembleNLFaceGradBatched() when asked
            if (skip_interior_faces) { continue; }
            AssembleHDGGrad(el, FTr, *c_nlfi, x_f, u_l, p_l, eg_written[f]);
         }
         else
         {
            //boundary
            const int bdr_attr = fes.GetMesh()->GetBdrAttribute(f_2_b[faces[f]]);

            for (size_t i = 0; i < boundary_constraint_nonlin_integs.size(); i++)
            {
               if (boundary_constraint_nonlin_integs_marker[i]
                   && (*boundary_constraint_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

               AssembleHDGGrad(el, FTr, *boundary_constraint_nonlin_integs[i], x_f,
                               u_l, p_l, eg_written[f]);
            }
         }
      }
   }

   // No factorisation here. It used to happen on the matrix-free path only,
   // duplicating ComputeH()'s and leaving out the Jacobian's (0,1) block, so
   // the two modes built different Schur complements and the matrix-free one
   // was wrong whenever the flux law depended on the potential. Both now go
   // through ComputeH(), which is called for either mode once this pass over
   // the elements is finished.
}

void MixedSystemHybridization::AssembleHDGGrad(
   int el, FaceElementTransformations *FTr, NonlinearFormIntegrator &nlfi,
   const Vector &x_f, const Vector &p_l, bool &eg_written,
   TransWorkspace &ws, const DenseMatrix *I, int face_eg) const
{
   const int f = FTr->Face->ElementNo;
   const FiniteElement *fe_c = c_fes.GetFaceElement(f);
   const FiniteElement *fe_p = fes_p.GetFE(el);
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];
   const int c_dofs_size = x_f.Size();

   int type = NonlinearFormIntegrator::HDGFaceType::ELEM
              | NonlinearFormIntegrator::HDGFaceType::TRACE
              | NonlinearFormIntegrator::HDGFaceType::CONSTR
              | NonlinearFormIntegrator::HDGFaceType::FACE;

   if (FTr->Elem1No != el) { type |= 1; }

   // From @a ws and not four locals: see TransWorkspace::g_elmat. The three
   // destinations' lives do not overlap, so one block temporary serves them.
   DenseMatrix &elmat = ws.g_elmat, &blk = ws.g_blk;

   nlfi.AssembleHDGFaceGrad(type, *fe_c, *fe_p, *FTr, x_f, p_l, elmat);

   // assemble D element matrices
   DenseMatrix D(&Df_data[Df_offsets[el]], d_dofs_size, d_dofs_size);
   blk.CopyMN(elmat, d_dofs_size, d_dofs_size, 0, 0);
   D += blk;

   /* assemble E and G constraints -- clearing on the first writer of this
      face and side, accumulating after it. See the note in ConstructGrad().

      With @a I given, @a FTr is a SLAVE sub-face and these two blocks belong
      to the MASTER @a face_eg: the coarse element's rows are indexed by its
      own face list, which holds the master and not the slaves. `E_s I` and
      `I^T G_s` carry them there, which is the transfer
      AssembleNCSlaveEGFaceMatrix() applies to the linear blocks.

      The SIDE is taken from the destination slot's own first element rather
      than from @a FTr, which on a slave names the FINE element while the
      block being written is the coarse one's. On every other face the two
      are the same element. */
   const int f_eg = (I)?(face_eg):(f);
   const int c_eg = (I)?(I->Width()):(c_dofs_size);
   int eg1, eg2;
   fes.GetMesh()->GetFaceElements(f_eg, &eg1, &eg2);
   /* **The stride to the SECOND element's block is element 1's potential dof
      count, not this element's.** They are equal whenever the two neighbours
      carry the same degree, which was every configuration this tree ran until
      element degrees could differ. AllocEG() sizes the face at
      `c * (d(el1) + d(el2))` and GetEFaceMatrix() reads the second block at
      `d(el1) * c`; a writer striding by its own size disagrees with both.
      Lifted from the trunk, where it is pinned; this branch spells the offset
      out rather than going through the accessors because it addresses the
      MASTER face and the master's width. */
   const int d_eg1 = Df_f_offsets[eg1+1] - Df_f_offsets[eg1];
   const int E_off = (eg1 == el)?(0):(c_eg*d_eg1);

   DenseMatrix E_f(&E_data[E_offsets[f_eg] + E_off], d_dofs_size, c_eg);
   blk.CopyMN(elmat, d_dofs_size, c_dofs_size, 0, d_dofs_size);
   if (I)
   {
      DenseMatrix &EI = ws.nc_eg;
      EI.SetSize(d_dofs_size, c_eg);
      mfem::Mult(blk, *I, EI);
      if (!eg_written) { E_f = EI; }
      else { E_f += EI; }
   }
   else if (!eg_written) { E_f = blk; }
   else { E_f += blk; }

   const int G_off = E_off;
   DenseMatrix G_f(&G_data[G_offsets[f_eg] + G_off], c_eg, d_dofs_size);
   blk.CopyMN(elmat, c_dofs_size, d_dofs_size, d_dofs_size, 0);
   if (I)
   {
      DenseMatrix &ItG = ws.nc_eg;
      ItG.SetSize(c_eg, d_dofs_size);
      mfem::MultAtB(*I, blk, ItG);
      if (!eg_written) { G_f = ItG; }
      else { G_f += ItG; }
   }
   else if (!eg_written) { G_f = blk; }
   else { G_f += blk; }
   eg_written = true;

   /* assemble H matrix -- on the SLAVE's own slot and in its own dofs even
      when @a I is given, and NOT transferred. That is where the linear route
      leaves the trace-trace block of a slave face, and ComputeH()'s
      RAP(cP, H, cP) -- or, on the matrix-free path, ParMultNL()'s
      prolong-restrict pair -- is what carries it to the master's true dofs.
      Each side contributes its own half, so the coarse element's visit here
      and the fine element's visit of the same slave add up to the one block
      the linear route writes in a single call. */
   DenseMatrix H_f(&H_data[H_offsets[f]], c_dofs_size, c_dofs_size);
   blk.CopyMN(elmat, c_dofs_size, c_dofs_size, d_dofs_size, d_dofs_size);
   H_f += blk;
}

void MixedSystemHybridization::SeedLinearEG(int el, int face, int c_dofs_size,
                                            bool &eg_written) const
{
   if (!E_lin_data.Size()) { return; }

   int el1, el2;
   fes.GetMesh()->GetFaceElements(face, &el1, &el2);

   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];
   /* Exactly AssembleHDGGrad()'s offset, and G's is E's -- including its
      defect, which is how this line came to be wrong too: the stride to the
      second block is ELEMENT 1's potential dof count. The COPY LENGTH below
      stays this element's, which is its own block's size and was always
      right. */
   const int d_el1 = Df_f_offsets[el1+1] - Df_f_offsets[el1];
   const int off = (el1 == el) ? 0 : (c_dofs_size * d_el1);
   const int n = c_dofs_size * d_dofs_size;

   real_t *E_dst = &E_data[E_offsets[face] + off];
   const real_t *E_src = &E_lin_data[E_offsets[face] + off];
   real_t *G_dst = &G_data[G_offsets[face] + off];
   const real_t *G_src = &G_lin_data[G_offsets[face] + off];
   for (int i = 0; i < n; i++) { E_dst[i] = E_src[i]; }
   for (int i = 0; i < n; i++) { G_dst[i] = G_src[i]; }

   eg_written = true;
}

void MixedSystemHybridization::AssembleHDGGrad(
   int el, FaceElementTransformations *FTr, BlockNonlinearFormIntegrator &nlfi,
   const Vector &x_f, const Vector &u_l, const Vector &p_l,
   bool &eg_written, const DenseMatrix *I, int face_eg) const
{
   const int f = FTr->Face->ElementNo;
   const FiniteElement *fe_c = c_fes.GetFaceElement(f);
   const FiniteElement *fe_u = fes.GetFE(el);
   const FiniteElement *fe_p = fes_p.GetFE(el);
   const Array<const FiniteElement*> el_arr({fe_u, fe_p});
   const int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];
   const int c_dofs_size = x_f.Size();
   const Array<const Vector*> x_arr({&u_l, &p_l});

   int type = NonlinearFormIntegrator::HDGFaceType::ELEM
              | NonlinearFormIntegrator::HDGFaceType::TRACE
              | NonlinearFormIntegrator::HDGFaceType::CONSTR
              | NonlinearFormIntegrator::HDGFaceType::FACE;

   if (FTr->Elem1No != el) { type |= 1; }

   Array2D<DenseMatrix*> elmats(3, 3);
   DenseMatrix elmat_A, elmat_D, elmat_E, elmat_G, elmat_H;
   elmats = NULL;
   elmats(0,0) = &elmat_A;
   elmats(1,1) = &elmat_D;
   elmats(1,2) = &elmat_E;
   elmats(2,1) = &elmat_G;
   elmats(2,2) = &elmat_H;

   nlfi.AssembleHDGFaceGrad(type, *fe_c, el_arr, *FTr, x_f, x_arr, elmats);

   // assemble A element matrices
   DenseMatrix A(&Af_data[Af_offsets[el]], a_dofs_size, a_dofs_size);
   if (elmat_A.Height() != 0) { A += elmat_A; }

   // assemble D element matrices
   DenseMatrix D(&Df_data[Df_offsets[el]], d_dofs_size, d_dofs_size);
   if (elmat_D.Height() != 0) { D += elmat_D; }

   // assemble E constraint
   //
   // E and G are neither simply written nor simply accumulated, and both of
   // those were tried and are wrong. They hold one block per face and side and
   // are not reset between gradient evaluations, so accumulating
   // unconditionally made GetGradient depend on how many times it had been
   // called -- the second Newton step of a hybridized nonlinear system got a
   // doubled E and G and diverged. Overwriting, which is what replaced it,
   // kept only the LAST integrator's blocks on a face reached by several.
   // @a eg_written separates the two: clear on the first writer of this face
   // and side, accumulate after it. See ConstructGrad().
   //
   // @a I and @a face_eg are the nonconforming MASTER case; the scalar
   // overload above carries the account of why E and G move to the master's
   // slot, why the side comes from that slot's own first element, and why H
   // does not move.
   const int f_eg = (I)?(face_eg):(f);
   const int c_eg = (I)?(I->Width()):(c_dofs_size);
   int eg1, eg2;
   fes.GetMesh()->GetFaceElements(f_eg, &eg1, &eg2);
   /* **The stride to the SECOND element's block is element 1's potential dof
      count, not this element's.** They are equal whenever the two neighbours
      carry the same degree, which was every configuration this tree ran until
      element degrees could differ. AllocEG() sizes the face at
      `c * (d(el1) + d(el2))` and GetEFaceMatrix() reads the second block at
      `d(el1) * c`; a writer striding by its own size disagrees with both.
      Lifted from the trunk, where it is pinned; this branch spells the offset
      out rather than going through the accessors because it addresses the
      MASTER face and the master's width. */
   const int d_eg1 = Df_f_offsets[eg1+1] - Df_f_offsets[eg1];
   const int E_off = (eg1 == el)?(0):(c_eg*d_eg1);
   DenseMatrix E_f(&E_data[E_offsets[f_eg] + E_off], d_dofs_size, c_eg);
   DenseMatrix elmat_EG, elmat_EGI;
   if (elmat_E.Height() != 0)
   {
      elmat_EG.CopyMN(elmat_E, d_dofs_size, c_dofs_size, 0, 0);
      if (I)
      {
         elmat_EGI.SetSize(d_dofs_size, c_eg);
         mfem::Mult(elmat_EG, *I, elmat_EGI);
      }
      const DenseMatrix &blk = (I)?(elmat_EGI):(elmat_EG);
      if (!eg_written) { E_f = blk; }
      else { E_f += blk; }
   }

   // assemble G constraint
   const int G_off = E_off;
   DenseMatrix G_f(&G_data[G_offsets[f_eg] + G_off], c_eg, d_dofs_size);
   if (elmat_G.Height() != 0)
   {
      elmat_EG.CopyMN(elmat_G, c_dofs_size, d_dofs_size, 0, 0);
      if (I)
      {
         elmat_EGI.SetSize(c_eg, d_dofs_size);
         mfem::MultAtB(*I, elmat_EG, elmat_EGI);
      }
      const DenseMatrix &blk = (I)?(elmat_EGI):(elmat_EG);
      if (!eg_written) { G_f = blk; }
      else { G_f += blk; }
   }

   if (elmat_E.Height() != 0 || elmat_G.Height() != 0) { eg_written = true; }

   // assemble H matrix -- the slave's own slot and dofs; see the scalar
   // overload.
   DenseMatrix H_f(&H_data[H_offsets[f]], c_dofs_size, c_dofs_size);
   if (elmat_H.Height() != 0) { H_f += elmat_H; }
}

void MixedSystemHybridization::AddTraceRHS(Vector &b_tr, real_t a) const
{
   if (!trace_rhs) { return; }

   MFEM_VERIFY(trace_rhs->Size() == c_fes.GetVSize(),
               "the skeleton load is " << trace_rhs->Size() << " long and the "
               "constraint space has " << c_fes.GetVSize() << " L-dofs");

   const Operator *tr_P = TraceProlongation();
   if (tr_P)
   {
      // b_tr is in TRUE dofs and the load is assembled in L-dofs, so it
      // arrives the way any linear form does: through P^T.
      tr_P->AddMultTranspose(*trace_rhs, b_tr, a);
   }
   else
   {
      b_tr.Add(a, *trace_rhs);
   }
}

void MixedSystemHybridization::ReduceRHS(const BlockVector &b_t,
                                         Vector &b_tr) const
{
   const Operator *tr_cP = NULL;

   if (NPCEnabled())
   {
      //store RHS for Mult
      if (!mixed_system_offsets.Size())
      {
         mixed_system_offsets.SetSize(3);
         mixed_system_offsets[0] = 0;
         mixed_system_offsets[1] = fes.GetVSize();
         mixed_system_offsets[2] = fes_p.GetVSize();
         mixed_system_offsets.PartialSum();
      }
      if (!mixed_system_toffsets.Size())
      {
         mixed_system_toffsets.SetSize(3);
         mixed_system_toffsets[0] = 0;
         mixed_system_toffsets[1] = fes.GetTrueVSize();
         mixed_system_toffsets[2] = fes_p.GetTrueVSize();
         mixed_system_toffsets.PartialSum();

         mixed_system_rhs.Update(mixed_system_toffsets);
      }
      mixed_system_rhs = b_t;

      //initialize reduced rhs
      if (ParallelC())
      {
         const Operator *tr_P = c_fes.GetProlongationMatrix();
         if (b_tr.Size() != tr_P->Width())
         {
            b_tr.SetSize(tr_P->Width());
            b_tr = 0.;
         }
      }
      else if ((tr_cP = c_fes.GetConformingProlongation()))
      {
         if (b_tr.Size() != tr_cP->Width())
         {
            b_tr.SetSize(tr_cP->Width());
            b_tr = 0.;
         }
      }
      else
      {
         if (b_tr.Size() != c_fes.GetVSize())
         {
            b_tr.SetSize(c_fes.GetVSize());
            b_tr = 0.;
         }
      }
      return;
   }

   Vector bu;

   if (!ParallelU())
   {
      const Operator *cR = fes.GetConformingRestriction();
      if (cR)
      {
         bu.SetSize(cR->Width());
         cR->MultTranspose(b_t.GetBlock(0), bu);
      }
      else
      {
         bu.MakeRef(const_cast<Vector&>(b_t.GetBlock(0)), 0, fes.GetVSize());
      }
   }
   else
   {
      const Operator *R = fes.GetRestrictionOperator();
      bu.SetSize(R->Width());
      R->MultTranspose(b_t.GetBlock(0), bu);
   }

   const Vector &bp = b_t.GetBlock(1);

   Vector b_r;

   if (!ParallelC() && !(tr_cP = c_fes.GetConformingProlongation()))
   {
      if (b_tr.Size() != c_fes.GetVSize())
      {
         b_tr.SetSize(c_fes.GetVSize());
         b_tr = 0.;
      }
      b_r.MakeRef(b_tr, 0, b_tr.Size());
   }
   else
   {
      b_r.SetSize(c_fes.GetVSize());
      b_r = 0.;
   }

   const int NE = fes.GetNE();

   // The local solves for every element in one batch, when that is asked for.
   // The face work below then reads the answers out of these instead of
   // calling MultInv(), and is otherwise untouched -- so the two routes run
   // the same face loop in the same order over the same colouring.
   Vector u_all, p_all;
   const bool batched_solve = CanBatchLocalSolve();
   // MultInv() reads the factors raw, and ComputeH()'s batched branch
   // leaves them where they are. See SyncLocalBlocksToHost().
   if (!batched_solve) { SyncLocalBlocksToHost(LB_NONE); }
   // The face loop below reads the face blocks raw; see FaceBlocksToHost().
   else { FaceBlocksToHost(); }
   if (batched_solve)
   {
      const int na = Af_f_offsets.Last(), nd = Df_f_offsets.Last();
      Vector bu_all(na), bp_all(nd);
      // One kernel each, not a loop of per-element GetSubVector(real_t*)
      // calls: those begin with HostRead() and are host loops whatever the
      // Device is, so they pinned the blocked right-hand side to the host and
      // MultInvBatched() then had to push it back up. See el_u_dofs.
      BuildElementDofMaps();
      bu_all.UseDevice(true);
      bp_all.UseDevice(true);
      bu.GetSubVector(el_u_dofs, bu_all);
      bp.GetSubVector(el_p_dofs, bp_all);
      if (bsym)
      {
         //In the case of the symmetrized system, the sign is opposite!
         bp_all.Neg();
      }
      MultInvBatched(bu_all, bp_all, u_all, p_all);
      u_all.Neg();
      p_all.Neg();
      // THE copy back, and the only one this route needs. The face loop below
      // is host dense work reading u_l/p_l through GetData(), which does not
      // sync, so without this it would read stale host memory -- the whole
      // answer, silently, rather than an error. It is also the transfer a
      // full-device path has to remove, and naming it here is the point of
      // having it in one place.
      u_all.HostRead();
      p_all.HostRead();
   }


   // This loop scatters into the TRACE, so unlike the field loops it needs
   // the colouring -- and unlike them it is then safe whatever the flux space
   // is. Serial keeps the original element order exactly.
   const bool threaded = ThreadHostLoops();
   if (threaded) { BuildElementColouring(); }
   const int npasses = threaded ? colour_offsets.Size() - 1 : 1;

   for (int pass = 0; pass < npasses; pass++)
   {
      const int i0 = threaded ? colour_offsets[pass] : 0;
      const int i1 = threaded ? colour_offsets[pass+1] : NE;

      ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
      #pragma omp parallel if (threaded)
#endif
      {
         Vector b_rl;
         Array<int> c_dofs;
         Array<int> faces;
         Vector bu_l, bp_l, u_l, p_l;
         Vector mi_wk;   ///< MultInv()'s one temporary, hoisted above the loop
         Array<int> u_vdofs, p_dofs;

#ifdef MFEM_USE_OPENMP
         #pragma omp for schedule(dynamic)
#endif
         for (int i = i0; i < i1; i++)
         {
            if (trap.Raised()) { continue; }
            try
            {
               const int el = threaded ? colour_order[i] : i;

               //-A^-1 bu - A^-1 B^T S^-1 B A^-1 bu
               if (batched_solve)
               {
                  u_l.MakeRef(u_all, Af_f_offsets[el],
                              Af_f_offsets[el+1] - Af_f_offsets[el]);
                  p_l.MakeRef(p_all, Df_f_offsets[el],
                              Df_f_offsets[el+1] - Df_f_offsets[el]);
               }
               else
               {
                  // Load RHS

                  GetFDofs(el, u_vdofs);
                  bu.GetSubVector(u_vdofs, bu_l);

                  fes_p.GetElementVDofs(el, p_dofs);
                  bp.GetSubVector(p_dofs, bp_l);
                  if (bsym)
                  {
                     //In the case of the symmetrized system, the sign is opposite!
                     bp_l.Neg();
                  }

                  MultInv(el, bu_l, bp_l, u_l, p_l, false, &mi_wk);
                  u_l.Neg();
                  p_l.Neg();
               }

               GetElementFaces(el, faces);

               // Mult C u + G p
               for (int f = 0; f < faces.Size(); f++)
               {
                  int el1, el2;
                  fes.GetMesh()->GetFaceElements(faces[f], &el1, &el2);
                  DenseMatrix Ct_l;
                  GetCtFaceMatrix(faces[f], el1 != el, Ct_l);

                  b_rl.SetSize(Ct_l.Width());
                  // See SetTraceBCAttributes().
                  if (TraceRowIsBC(faces[f])) { b_rl = 0.; }
                  else { Ct_l.MultTranspose(u_l, b_rl); }

                  if (c_bfi_p)
                  {
                     DenseMatrix G;
                     GetGFaceMatrix(faces[f], el1 != el, G);

                     G.AddMult(p_l, b_rl);
                  }

                  c_fes.GetFaceVDofs(faces[f], c_dofs);
                  b_r.AddElementVector(c_dofs, b_rl);
               }
            }
            catch (...) { trap.Capture(); }
         }
      }
      trap.Rethrow();
   }


   if (!ParallelC())
   {
      if (tr_cP)
      {
         if (b_tr.Size() != tr_cP->Width())
         {
            b_tr.SetSize(tr_cP->Width());
            tr_cP->MultTranspose(b_r, b_tr);
         }
         else
         {
            tr_cP->AddMultTranspose(b_r, b_tr);
         }
      }
   }
   else
   {
      const Operator *tr_P = c_fes.GetProlongationMatrix();

      if (b_tr.Size() != tr_P->Width())
      {
         b_tr.SetSize(tr_P->Width());
         tr_P->MultTranspose(b_r, b_tr);
      }
      else
      {
         tr_P->AddMultTranspose(b_r, b_tr);
      }
   }

   // A load assembled on the SKELETON, if the caller registered one. It is a
   // right-hand side, so it ADDS here and SUBTRACTS from the NPC residual --
   // the two are the same convention read off r = A x - b. Getting this sign
   // wrong does not stop the solve converging: it converges to a different
   // answer, measured at 0.2% in the norm of the trace and 128.7 in the
   // vector, so a test that compares norms passes on it.
   AddTraceRHS(b_tr);
}

void MixedSystemHybridization::ProjectSolution(const BlockVector &sol,
                                               Vector &sol_r) const
{
   MFEM_VERIFY(c_fes.FEColl()->GetContType() !=
               FiniteElementCollection::CONTINUOUS,
               "Continuous trace collections are not supported in projection!");

   Mesh *mesh = c_fes.GetMesh();
   const int nfaces = mesh->GetNumFaces();

   const GridFunction p(&fes_p, const_cast<Vector&>(sol.GetBlock(1)), 0);

   DenseMatrix val_tr;
   Vector val1, val2;
   Array<int> c_vdofs;

   for (int f = 0; f < nfaces; f++)
   {
      FaceElementTransformations *ftr = mesh->GetFaceElementTransformations(f);
      const FiniteElement *c_fe = c_fes.GetFaceElement(f);
      const IntegrationRule &nodes = c_fe->GetNodes();
      c_fes.GetFaceVDofs(f, c_vdofs);
      val_tr.SetSize(nodes.Size(), fes_p.GetVDim());
      MFEM_ASSERT(c_vdofs.Size() == nodes.Size() * fes_p.GetVDim(), "Internal error");

      for (int n = 0; n < nodes.Size(); n++)
      {
         const IntegrationPoint &ip = nodes[n];
         ftr->SetIntPoint(&ip);
         p.GetVectorValue(*ftr->Elem1, ftr->GetElement1IntPoint(), val1);
         if (ftr->Elem2No >= 0)
         {
            p.GetVectorValue(*ftr->Elem2, ftr->GetElement2IntPoint(), val2);
            val1 += val2;
            val1 *= 0.5;
         }
         val_tr.SetRow(n, val1);
      }

      sol_r.SetSubVector(c_vdofs, val_tr.GetData());
   }
}

// ----------------------------------------------------------------- NPC
// Nguyen, Peraire & Cockburn, JCP 228 (2009) 8841-8855, eqs (14)-(18). One
// Newton step on the full (q, u, lambda) system. See the doxygen on
// NPCResidual() for what these four do together and why they are not wrapped
// in an Operator.

void MixedSystemHybridization::NPCCheck() const
{
   MFEM_VERIFY(bfin, "MixedSystemHybridization must be finalized");
   // The refusal is measured, not precautionary, and what it is about is the
   // REPRESENTATION rather than the sign conventions an earlier version of
   // this guard blamed. NPC iterates on the broken state -- one flux copy per
   // element on a shared face, the trace row being what makes the copies agree
   // -- and a conforming H(div) space is exactly one dof per interior face too
   // small to hold it (192 element vdofs against a space of 144, RT order 1 on
   // a 4x4 quad mesh). Both elements then read the same value, their Ct blocks
   // carry opposite signs, and the trace row cancels identically: |C' q| came
   // out 3.2e-16 against a flux row of 9.8 at five random states, where L2
   // gives 7.9-9.0 and broken RT 7.1-8.0 on the same problem. With lambda
   // undriven NPC stalls at |F| = 0.0804, 12% off in the flux and 44% off in
   // the trace, on a problem the reduced route solves in 6 steps.
   //
   // BrokenRT_FECollection is the H(div)-shaped space that does have room, is
   // DISCONTINUOUS and so passes here already, and converges quadratically to
   // the same answer. See the note on NPCResidual().
   MFEM_VERIFY(fes.FEColl()->GetContType() ==
               FiniteElementCollection::DISCONTINUOUS,
               "NPC needs a discontinuous flux space. A conforming H(div) "
               "space cannot represent the broken state NPC iterates on, so "
               "the trace row cancels identically and lambda is never driven; "
               "use BrokenRT_FECollection for an H(div) element. See the note "
               "on NPCResidual().");
   // LocalOpType::FluxNL used to be refused here, because ComputeElementH()
   // discarded its Schur complement into a temporary and MultInv() then read
   // the factored linear potential mass in its place. ComputeElementH() now
   // writes it to Sf_data and MultInv() reads it back, so the mode is
   // supported and the guard is gone.
}

void MixedSystemHybridization::NPCResidual(const BlockVector &b,
                                           const BlockVector &x,
                                           const Vector &x_tr, BlockVector &r,
                                           Vector &r_tr)
{
   // The fields are state. MultNL reads them from mixed_system_u/mixed_system_p and does
   // not touch them. They need no mapping: NPC refuses anything but a
   // discontinuous flux space, so the local blocks are rank-local and their
   // L-dofs are their true dofs.
   Vector x_tr_l, r_tr_l;
   NPCResidualStart(x, x_tr, r, r_tr, x_tr_l, r_tr_l);

   MultNL(MultNlMode::AtFields, b, x_tr_l, r_tr_l, &r);

   NPCResidualFinish(r_tr_l, r_tr);
}

/** @brief NPCResidual()'s head, up to the element loop: the trace
    prolongation, the state, and the two L-dof aliases.

    Split out so that the templated overload -- the one a caller with a device
    integrand uses -- shares every line of it rather than restating the
    prolongation and the essential-dof convention. See
    NonlinearResidualBatched(). */
void MixedSystemHybridization::NPCResidualStart(const BlockVector &x,
                                                const Vector &x_tr, BlockVector &r,
                                                Vector &r_tr, Vector &x_tr_l,
                                                Vector &r_tr_l)
{
   NPCCheck();

   const Operator *tr_P = TraceProlongation();

   // The element loops work in L-dofs; the interface is in true dofs.
   if (tr_P)
   {
      x_tr_l.SetSize(c_fes.GetVSize());
      tr_P->Mult(x_tr, x_tr_l);
   }
   else
   {
      x_tr_l.MakeRef(const_cast<Vector&>(x_tr), 0, x_tr.Size());
   }

   if (tr_P)
   {
      r_tr_l.SetSize(c_fes.GetVSize());
      if (r_tr.Size() != tr_P->Width()) { r_tr.SetSize(tr_P->Width()); }
   }
   else
   {
      if (r_tr.Size() != c_fes.GetVSize()) { r_tr.SetSize(c_fes.GetVSize()); }
      r_tr_l.MakeRef(r_tr, 0, r_tr.Size());
   }

   r = 0.;

   mixed_system_u = x.GetBlock(0);
   mixed_system_p = x.GetBlock(1);
}

/// NPCResidual()'s tail, after the element loop; see NPCResidualStart().
void MixedSystemHybridization::NPCResidualFinish(Vector &r_tr_l, Vector &r_tr)
{
   const Operator *tr_P = TraceProlongation();

   // The trace row is the only one shared between ranks, so it is the only
   // one that has to be assembled.
   //
   // **And when there is nothing to assemble, r_tr_l is an ALIAS of r_tr and
   // still has to be synced.** An alias carries its own host/device validity
   // flags, so a device write through it leaves the base believing its host
   // copy is good. LinearResidualBatched() ends with a device kernel --
   // HDGScatterTraceRows() -- and already calls SyncAliasMemory() on the two
   // FIELD blocks it scatters; the trace row had no equivalent because
   // nothing there knows the base. Measured on CUDA: r_tr came back exactly
   // 0.0 while both field blocks were correct, so AddTraceRHS(),
   // SetSubVector() and the caller's HostRead() below all read the stale
   // buffer. The serial suite cannot see this -- with no Device the two
   // copies are one.
   if (tr_P) { tr_P->MultTranspose(r_tr_l, r_tr); }
   else { r_tr_l.SyncAliasMemory(r_tr); }

   // A load assembled on the SKELETON, if one is registered. It SUBTRACTS
   // here and ADDS in ReduceRHS(), r = A x - b being the same convention read
   // both ways. It goes in before the essential rows are cleared, so a load
   // sitting on an essential dof is discarded rather than fighting the datum.
   if (res_cache && res_cache->trace_rhs_folded)
   {
      // Already in the compensated trace sum; see NonlinearResidualFinish().
      res_cache->trace_rhs_folded = false;
   }
   else { AddTraceRHS(r_tr, -1.0); }

   // Essential trace dofs, carried exactly as Mult() carries them: the values
   // ride in x_tr, the residual is zero on those rows, and NPCGradient()
   // leaves a unit row to match.
   r_tr.SetSubVector(ess_tdof_list, 0.);
}

#ifdef MFEM_USE_MPI
Operator &MixedSystemHybridization::ParReducedGradient(MultNlMode mode,
                                                       const Vector &x_tr,
                                                       bool ad_external) const
{
   if (!Df_data.Size()) { AllocD(); }// D is resetted in ConstructGrad()
   if (!E_data.Size() || !G_data.Size()) { AllocEG(); }// E and G are rewritten
   if (!H_data.Size()) { AllocH(); }
   else if (c_nlfi_p || c_nlfi)
   {
      // The frozen half, exactly as the serial route seeds it; see there.
      if (H_lin_data.Size() == H_data.Size()) { H_data = H_lin_data; }
      else { H_data = 0.; }
   }

   Vector y;//dummy
   BlockVector zero_b;
   const BlockVector &b = (mode == MultNlMode::GradAtFields)
                          ? (ZeroLoad(zero_b, true), zero_b) : mixed_system_rhs;
   ParMultNL(mode, b, x_tr, y, ad_external);
   // D is assembled on either route and not yet factored: the one point
   // where a caller's correction can join it. See
   // AddNextGradientCorrection().
   ApplyNextGradientCorrections(mode);

   if (grad_mode == GradientMode::Assembled)
   {
      Grad.reset();
      pGrad.SetType(pH.Type());
      ComputeParH(ComputeHMode::Gradient, Grad, pGrad);
      if (ess_tdof_list.Size() > 0)
      {
         // Rows and columns here, hypre offering no rows-with-unit-diagonal;
         // the extra column elimination is harmless for the same reason the
         // serial path can skip it.
         delete pGrad.As<HypreParMatrix>()->EliminateRowsCols(ess_tdof_list);
      }
      return *pGrad;
   }

   // Matrix-free: factor the local blocks, assemble nothing.
   Grad.reset();
   std::unique_ptr<SparseMatrix> H_unused;
   ComputeH(ComputeHMode::GradientFactorOnly, H_unused);
   pGrad.Reset(new ParGradient(*this));
   return *pGrad;
}
#endif //MFEM_USE_MPI

Operator &MixedSystemHybridization::NPCGradient(const BlockVector &x,
                                                const Vector &x_tr)
{
   NPCCheck();

   // The fields are state; the pass below assembles and factors the local
   // blocks at them exactly once, and solves nothing.
   mixed_system_u = x.GetBlock(0);
   mixed_system_p = x.GetBlock(1);

#ifdef MFEM_USE_MPI
   if (ParallelC())
   {
      return ParReducedGradient(MultNlMode::GradAtFields, x_tr);
   }
#endif
   return ReducedGradient(MultNlMode::GradAtFields, x_tr);
}

/** @brief Gather column @a j of an element-blocked multi-column vector:
    `dst(i, j, e) = src[map[e*n + i]]`, with @a dst laid out (@a n, @a K,
    @a NE) as MultInvBatched() takes it.

    Vector::GetSubVector() is this kernel for K = 1; it cannot write a strided
    column, hence a routine of its own. The sign decoding is GetSubVector()'s,
    so an orientation-flipped dof reads as it would there. Column 0 WRITES the
    destination and later columns read-write it, so no stale host copy of the
    workspace is ever pushed up. */
void HDGNPCGatherColumn(const Vector &src, const Array<int> &map, int n,
                        int K, int j, int NE, Vector &dst)
{
   const auto d_src = src.Read();
   const auto d_map = map.Read();
   real_t *d_dst = (j == 0) ? dst.Write() : dst.ReadWrite();
   mfem::forall(n*NE, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int i = idx % n;
      const int e = idx / n;
      const int m = d_map[e*n + i];
      d_dst[e*n*K + j*n + i] = (m >= 0) ? d_src[m] : -d_src[-1-m];
   });
}

/** @brief The inverse of HDGNPCGatherColumn(), with SetSubVector()'s
    semantics: `dst[map[e*n + i]] = src(i, j, e)`. Only valid where each dof
    of @a dst is named once, which CanBatchNPCTraversal()'s element-local
    condition guarantees. */
void HDGNPCScatterColumn(const Vector &src, const Array<int> &map, int n,
                         int K, int j, int NE, Vector &dst)
{
   const auto d_src = src.Read();
   const auto d_map = map.Read();
   auto d_dst = dst.ReadWrite();
   mfem::forall(n*NE, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int i = idx % n;
      const int e = idx / n;
      const int m = d_map[e*n + i];
      const real_t v = d_src[e*n*K + j*n + i];
      if (m >= 0) { d_dst[m] = v; }
      else { d_dst[-1-m] = -v; }
   });
}

/** @brief NPCReduce()'s face loop for column @a j, one thread per (element,
    local face): `b = Ct_f^T du_e` (zero on a trace-BC face) `+ G_f dp_e`,
    added into @a y at the face's trace dofs.

    **Written in the host loop's order, term for term**, which is what makes
    the single-column route bit-for-bit the host one on a host backend:
    kernels::MultTranspose() for the Ct^T product (a fresh sum from 0.0 in
    row order) and DenseMatrix::AddMult() for the G product (accumulated into
    the same value, column by column). The AtomicAdd is order-free here for
    HDGScatterTraceRows()'s reason: at most two contributions per trace dof,
    onto a zeroed @a y. */
void HDGNPCReduceFaces(const Vector &Ct, const Vector &G, bool with_g,
                       const Array<int> &face_map, const Array<int> &bc,
                       const Array<int> &c_map, const Vector &du,
                       const Vector &dp, int na, int nd, int nf, int nc,
                       int K, int j, int NE, Vector &y)
{
   const auto d_Ct = Ct.Read();
   const real_t *d_G = with_g ? G.Read() : nullptr;
   const auto d_fm = face_map.Read();
   const auto d_bc = bc.Read();
   const auto d_cm = c_map.Read();
   const auto d_du = du.Read();
   const auto d_dp = dp.Read();
   auto d_y = y.ReadWrite();
   mfem::forall(NE*nf, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int lf = idx % nf;
      const int e = idx / nf;
      const int k = e*nf + lf;
      const real_t *ct = d_Ct + d_fm[3*k];
      const real_t *u = d_du + e*na*K + j*na;
      const real_t *p = d_dp + e*nd*K + j*nd;
      const int *m = d_cm + k*nc;
      const bool is_bc = (d_bc[k] != 0);
      for (int c = 0; c < nc; c++)
      {
         real_t b = 0.0;
         if (!is_bc)
         {
            for (int i = 0; i < na; i++) { b += u[i] * ct[c*na + i]; }
         }
         if (with_g)
         {
            const real_t *g = d_G + d_fm[3*k + 1];
            for (int q = 0; q < nd; q++) { b += p[q] * g[q*nc + c]; }
         }
         AtomicAdd(d_y[m[c]], b);
      }
   });
}

/** @brief NPCRecover()'s face loop for column @a j, one thread per (element,
    local row): `ru += sum_f Ct_f dtr_f` and `rp += sum_f E_f dtr_f`, in
    place on the gathered right-hand sides.

    Each row is accumulated face by face and, within a face, trace dof by
    trace dof -- DenseMatrix::AddMult()'s column loop -- so a row sees the
    same sequence of additions as on the host. Only reads the trace, and
    writes rows the thread owns, so there is nothing to make atomic. */
void HDGNPCRecoverFaces(const Vector &Ct, const Vector &E, bool with_e,
                        const Array<int> &face_map, const Array<int> &c_map,
                        const Vector &dtr, int na, int nd, int nf, int nc,
                        int K, int j, int NE, Vector &ru, Vector &rp)
{
   const auto d_Ct = Ct.Read();
   const real_t *d_E = with_e ? E.Read() : nullptr;
   const auto d_fm = face_map.Read();
   const auto d_cm = c_map.Read();
   const auto d_x = dtr.Read();
   auto d_ru = ru.ReadWrite();
   auto d_rp = rp.ReadWrite();
   const int nrow = na + (with_e ? nd : 0);
   mfem::forall(NE*nrow, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int row = idx % nrow;
      const int e = idx / nrow;
      const bool u_row = (row < na);
      const int i = u_row ? row : row - na;
      const int ld = u_row ? na : nd;
      real_t *dst = u_row ? (d_ru + e*na*K + j*na + i)
                    : (d_rp + e*nd*K + j*nd + i);
      real_t val = *dst;
      for (int lf = 0; lf < nf; lf++)
      {
         const int k = e*nf + lf;
         const real_t *blk = u_row ? (d_Ct + d_fm[3*k]) : (d_E + d_fm[3*k + 1]);
         const int *m = d_cm + k*nc;
         for (int c = 0; c < nc; c++) { val += d_x[m[c]] * blk[c*ld + i]; }
      }
      *dst = val;
   });
}

const MixedSystemHybridization::NPCTraversalMap *
MixedSystemHybridization::BuildNPCTraversalMap() const
{
   if (npc_map) { return npc_map->ok ? npc_map.get() : NULL; }

   // Built once and kept even when it fails, so a mesh that cannot supply
   // the map is not re-walked on every call; Reset() drops it either way.
   npc_map.reset(new NPCTraversalMap);
   NPCTraversalMap &m = *npc_map;

   const int NE = fes.GetNE();
   const int na = UniformBlockSize(Af_f_offsets, NE);
   const int nd = UniformBlockSize(Df_f_offsets, NE);
   if (na <= 0 || nd <= 0) { return NULL; }

   BuildElementDofMaps();
   if (el_c_dofs.Size() == 0) { return NULL; }

   int nf = 0, nc = 0;
   if (!BuildElementHFaceMap(na, nd, false, nf, nc, m.face_map)) { return NULL; }
   // The two maps are built by separate passes over the same face lists, so
   // say they agree rather than assume it: the kernels index one by the
   // other's stride.
   if (el_c_dofs.Size() != NE*nf*nc) { return NULL; }

   m.bc.SetSize(NE*nf);
   Array<int> faces;
   for (int el = 0; el < NE; el++)
   {
      GetElementFaces(el, faces);
      for (int lf = 0; lf < nf; lf++)
      {
         m.bc[el*nf + lf] = TraceRowIsBC(faces[lf]) ? 1 : 0;
      }
   }
   m.bc.UseDevice(true);

   m.nf = nf;
   m.nc = nc;
   m.na = na;
   m.nd = nd;
   m.ru_all.UseDevice(true);
   m.rp_all.UseDevice(true);
   m.du_all.UseDevice(true);
   m.dp_all.UseDevice(true);
   m.ok = true;
   return npc_map.get();
}

bool MixedSystemHybridization::CanBatchNPCTraversal() const
{
   if (!CanBatchLocalSolve()) { return false; }
   // See the declaration: a threaded host keeps its OpenMP loops.
   if (ThreadHostLoops()) { return false; }
   if (!FieldDofsAreElementLocal()) { return false; }
   if (HasNCMasterFaces()) { return false; }
   // Asked per call rather than cached: these are VALUES' sizes, which a
   // Reset() or a re-Finalize() can change under a map that is still valid.
   if (Ct_data.Size() != Ct_offsets.Last()) { return false; }
   if (E_data.Size() > 0 && E_data.Size() != E_offsets.Last()) { return false; }
   if (G_data.Size() > 0 && G_data.Size() != G_offsets.Last()) { return false; }
   return BuildNPCTraversalMap() != NULL;
}

void MixedSystemHybridization::NPCReduceBatched(const Array<const BlockVector *>
                                                &r,
                                                const Array<Vector *> &y) const
{
   const NPCTraversalMap *mp = BuildNPCTraversalMap();
   MFEM_VERIFY(mp, "CanBatchNPCTraversal() answers this before it is called");
   NPCTraversalMap &m = *npc_map;

   const int NE = fes.GetNE();
   const int K = r.Size();
   const int na = m.na, nd = m.nd, nf = m.nf, nc = m.nc;

   m.ru_all.SetSize(na*K*NE);
   m.rp_all.SetSize(nd*K*NE);
   for (int j = 0; j < K; j++)
   {
      HDGNPCGatherColumn(r[j]->GetBlock(0), el_u_dofs, na, K, j, NE, m.ru_all);
      HDGNPCGatherColumn(r[j]->GetBlock(1), el_p_dofs, nd, K, j, NE, m.rp_all);
   }

   // M^-1 F_local with the JACOBIAN's (0,1) block, as MultInv(.., true) in
   // the host loop.
   MultInvBatched(m.ru_all, m.rp_all, m.du_all, m.dp_all, true);

   const bool with_g = (G_data.Size() > 0);
   for (int j = 0; j < K; j++)
   {
      // Zeroed on the device. The caller's UseDevice() is put back by the
      // caller of this routine, once the tail is done; see NPCRecoverBatched().
      y[j]->UseDevice(true);
      *y[j] = 0.;
      HDGNPCReduceFaces(Ct_data, G_data, with_g, m.face_map, m.bc, el_c_dofs,
                        m.du_all, m.dp_all, na, nd, nf, nc, K, j, NE, *y[j]);
   }
   /* **The face blocks go back to the host readable.** The kernels above
      read Ct and G on the device, and everywhere else in this class such a
      kernel is followed by SyncLocalBlocksToHost(), whose standing promise
      is that Ct stays host-READABLE because host loops index it raw --
      GetCtFaceMatrix(), and through it ReconstructTotalFlux(),
      ComputeSolution(), ReduceRHS() and the host legs. These two routines
      were the exception. Under Device("debug") the next such reader faulted
      on the protected host page (meq: SIGABRT in DenseMatrix::MultTranspose()
      from ReconstructTotalFlux(), after a correct solve). The kernels only
      read these blocks, so under CUDA the host copy was already current and
      this is a flag update, not a copy. HostRead() and not the ownership
      SyncLocalBlocksToHost() takes: nothing here wrote them, and the next
      kernel should find its device copy still valid. */
   // Ct only: G is read back by the host readers that need it (see
   // FaceBlocksToHost()), not after every reduction.
   Ct_data.HostRead();
}

void MixedSystemHybridization::NPCRecoverBatched(
   const Array<const BlockVector *> &r, const Array<const Vector *> &dtr_l,
   const Array<BlockVector *> &dx) const
{
   const NPCTraversalMap *mp = BuildNPCTraversalMap();
   MFEM_VERIFY(mp, "CanBatchNPCTraversal() answers this before it is called");
   NPCTraversalMap &m = *npc_map;

   const int NE = fes.GetNE();
   const int K = r.Size();
   const int na = m.na, nd = m.nd, nf = m.nf, nc = m.nc;

   m.ru_all.SetSize(na*K*NE);
   m.rp_all.SetSize(nd*K*NE);
   const bool with_e = (E_data.Size() > 0);
   for (int j = 0; j < K; j++)
   {
      HDGNPCGatherColumn(r[j]->GetBlock(0), el_u_dofs, na, K, j, NE, m.ru_all);
      HDGNPCGatherColumn(r[j]->GetBlock(1), el_p_dofs, nd, K, j, NE, m.rp_all);
      HDGNPCRecoverFaces(Ct_data, E_data, with_e, m.face_map, el_c_dofs,
                         *dtr_l[j], na, nd, nf, nc, K, j, NE,
                         m.ru_all, m.rp_all);
   }

   MultInvBatched(m.ru_all, m.rp_all, m.du_all, m.dp_all, true);
   m.du_all.Neg();
   m.dp_all.Neg();

   for (int j = 0; j < K; j++)
   {
      BlockVector &d = *dx[j];
      /* **The caller's UseDevice() is restored, and that is load-bearing.**
         The data stays where the kernels left it -- device-valid, which is
         the point -- but the FLAG decides where the caller's own next
         whole-vector operation runs. Left set, it moved an ordinary caller's
         `x += dx` and `out = dx` onto the device, and those update only the
         MONOLITHIC flags: the blocks are aliases with flags of their own, so
         they went on claiming the stale host page. The next read of a block
         through Memory::CopyFrom() -- NPCResidual()'s `mixed_system_u =
         x.GetBlock(0)`, or a test comparing out.GetBlock(0) -- then took the
         host page: a fault under Device("debug") and, under CUDA, the
         previous values, silently. Measured on the first hardware run with
         the flag left set: three [GPU] cases O(1) wrong and the debug arm
         faulting. With it restored, a host caller's `x += dx` reads dx
         through HostRead(), which syncs; a caller who set UseDevice() itself
         has asked for device arithmetic and owns the block flags that come
         with it, as for any BlockVector. The earlier batched route behaved
         the same way -- it wrote the blocks through SetSubVector() kernels
         and left the parent's flag alone.

         Syncing the blocks from inside the library instead does NOT work, and
         was tried: SyncToBlocks() on an input trusts the parent, which breaks
         every caller who wrote a BLOCK (`b.GetBlock(1) += rhs`, as the tests
         do) -- the Serial arm's residual came back exactly zero. The library
         cannot know which side a caller wrote; only the caller can. */
      const bool caller_dev = d.UseDevice();
      d.UseDevice(true);
      // Zeroed first because the free-dof maps need not name every dof: an
      // essential flux dof is outside el_u_dofs and its increment is zero.
      d = 0.;
      // **And the zero has to reach the BLOCKS' flags, which `d = 0.` does
      // not.** It is a whole-vector operation, so it marks the parent alone
      // device-valid; each block is an alias with flags of its own, still
      // claiming the host page. The scatter's ReadWrite() on a block then
      // UPLOADED that page over the device zeros -- one flux block and one
      // potential block per column per call (meq, measured: 112 MB per run
      // on a 14-column case) -- and the host page is a fresh, uninitialised
      // allocation in MixedSystemNPCSolver::ArrayMult(), so a dof the map did not
      // name would have taken whatever was there rather than the zero above.
      // None is unnamed today -- CanBatchNPCTraversal() admits only
      // discontinuous spaces with whole uniform blocks -- which is why it
      // cost bytes and not answers. Write() hands each block the device copy
      // without moving anything: an alias's device memory is its base's, at
      // the block's offset, so what it hands back IS the zero just written.
      d.GetBlock(0).Write();
      d.GetBlock(1).Write();
      HDGNPCScatterColumn(m.du_all, el_u_dofs, na, K, j, NE, d.GetBlock(0));
      HDGNPCScatterColumn(m.dp_all, el_p_dofs, nd, K, j, NE, d.GetBlock(1));
      // The blocks were written, not the parent; see ComputeSolution().
      d.SyncFromBlocks();
      d.UseDevice(caller_dev);
   }
   // Back to host-readable, for the reason at the end of NPCReduceBatched();
   // Ct only, as there.
   Ct_data.HostRead();
}

void MixedSystemHybridization::NPCReduce(const BlockVector &r,
                                         const Vector &r_tr,
                                         Vector &b_tr) const
{
   // Timed as half the elimination traversal; see GetNPCTraversalTime().
   const NPCTraversalTimer npc_traversal_timer(NPCHalf::Reduce);

   // b_tr = -( F_lambda - C' M^-1 F_local ), which is eq (18)'s right-hand
   // side. The trace row of the Jacobian is [C' G | H], so the potential
   // enters through G here and through E in NPCRecover() -- the two are
   // different blocks and swapping them is silent.
   const Operator *tr_P = TraceProlongation();

   // The whole routine as kernels, when it can be; see CanBatchNPCTraversal().
   // Nothing below it runs: the host face loop and its HostRead() are the
   // route this replaces.
   if (CanBatchNPCTraversal())
   {
      const int tr_vsize = c_fes.GetVSize();
      // Restored below, for the reason on NPCRecoverBatched().
      const bool caller_dev = b_tr.UseDevice();
      b_tr.UseDevice(true);
      Vector b_tr_l;
      if (tr_P)
      {
         b_tr_l.SetSize(tr_vsize);
         if (b_tr.Size() != tr_P->Width()) { b_tr.SetSize(tr_P->Width()); }
      }
      else if (b_tr.Size() != tr_vsize) { b_tr.SetSize(tr_vsize); }

      Array<const BlockVector *> rr(1);
      Array<Vector *> yy(1);
      rr[0] = &r;
      yy[0] = tr_P ? &b_tr_l : &b_tr;
      NPCReduceBatched(rr, yy);

      if (tr_P) { tr_P->MultTranspose(b_tr_l, b_tr); }
      b_tr -= r_tr;
      b_tr.SetSubVector(ess_tdof_list, 0.);
      b_tr.UseDevice(caller_dev);
      return;
   }

   Vector b_tr_l;
   if (tr_P)
   {
      b_tr_l.SetSize(c_fes.GetVSize());
      if (b_tr.Size() != tr_P->Width()) { b_tr.SetSize(tr_P->Width()); }
   }
   else
   {
      if (b_tr.Size() != c_fes.GetVSize()) { b_tr.SetSize(c_fes.GetVSize()); }
      b_tr_l.MakeRef(b_tr, 0, b_tr.Size());
   }
   b_tr_l = 0.;

   const int NE = fes.GetNE();

   // Every element's M^-1 F_local in one batch, when that is asked for. This
   // is the loop that runs once per NPC Newton step, so it is where batching
   // is worth the most; the face loop below is untouched and reads the
   // answers out of the blocked vectors instead of calling MultInv().
   Vector du_all, dp_all;
   const bool batched_solve = CanBatchLocalSolve();
   // MultInv() reads the factors raw, and ComputeH()'s batched branch
   // leaves them where they are. See SyncLocalBlocksToHost().
   if (!batched_solve) { SyncLocalBlocksToHost(LB_NONE); }
   // The face loop below reads the face blocks raw; see FaceBlocksToHost().
   else { FaceBlocksToHost(); }
   if (batched_solve)
   {
      Vector ru_all(Af_f_offsets.Last()), rp_all(Df_f_offsets.Last());
      // One kernel each; see ReduceRHS() and el_u_dofs.
      BuildElementDofMaps();
      ru_all.UseDevice(true);
      rp_all.UseDevice(true);
      r.GetBlock(0).GetSubVector(el_u_dofs, ru_all);
      r.GetBlock(1).GetSubVector(el_p_dofs, rp_all);
      MultInvBatched(ru_all, rp_all, du_all, dp_all, true);
      // The face loop is host dense work through GetData(), which does not
      // sync; see ReduceRHS().
      du_all.HostRead();
      dp_all.HostRead();
   }

   // **The colouring, and not CanThreadFieldLoop(), and the difference is the
   // whole reason this loop is harder than NPCRecover()'s.** This one
   // SCATTERS into the trace -- b_tr_l.AddElementVector(c_dofs, ...) at face
   // dofs, which both elements of a face reach -- while it only READS the
   // field dofs. So it is exactly ReduceRHS()'s situation: the colouring is
   // what it needs, and having it, the loop is safe whatever the flux space
   // is, an H(div) flux included. Serial keeps the original element order.
   //
   // Threading this is integrator-free, which is what makes it safe where
   // MultNL()'s element loop is not: the body is MultInv() (a dense LU
   // backsolve), the face blocks read out of Ct/G, and dof lookups. No
   // BilinearFormIntegrator is evaluated and no ElementTransformation is
   // built, so the shared-scratch race that SetAssemblyMode() refuses
   // AssemblyMode::Threaded for cannot arise here. That is why this is gated
   // on asm_mode alone and needs no ad_done.
   const bool threaded = ThreadHostLoops();
   if (threaded) { BuildElementColouring(); }
   const int npasses = threaded ? colour_offsets.Size() - 1 : 1;

   for (int pass = 0; pass < npasses; pass++)
   {
      const int i0 = threaded ? colour_offsets[pass] : 0;
      const int i1 = threaded ? colour_offsets[pass+1] : NE;

      ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
      #pragma omp parallel if (threaded)
#endif
      {
         Array<int> u_vdofs, p_dofs, faces, c_dofs;
         Vector ru_l, rp_l, du_l, dp_l, b_rl;
         Vector mi_wk;   ///< MultInv()'s one temporary, hoisted above the loop

#ifdef MFEM_USE_OPENMP
         #pragma omp for schedule(dynamic)
#endif
         for (int i = i0; i < i1; i++)
         {
            if (trap.Raised()) { continue; }
            try
            {
               const int el = threaded ? colour_order[i] : i;

               if (batched_solve)
               {
                  du_l.MakeRef(du_all, Af_f_offsets[el],
                               Af_f_offsets[el+1] - Af_f_offsets[el]);
                  dp_l.MakeRef(dp_all, Df_f_offsets[el],
                               Df_f_offsets[el+1] - Df_f_offsets[el]);
               }
               else
               {
                  GetFDofs(el, u_vdofs);
                  r.GetBlock(0).GetSubVector(u_vdofs, ru_l);
                  fes_p.GetElementVDofs(el, p_dofs);
                  r.GetBlock(1).GetSubVector(p_dofs, rp_l);

                  // M^-1 F_local, with the JACOBIAN's (0,1) block. ReduceRHS()
                  // passes the linear one, which is right for a linear system
                  // and would be a different operator from the Schur complement
                  // here.
                  MultInv(el, ru_l, rp_l, du_l, dp_l, true, &mi_wk);
               }

               GetElementFaces(el, faces);
               for (int f = 0; f < faces.Size(); f++)
               {
                  int el1, el2;
                  fes.GetMesh()->GetFaceElements(faces[f], &el1, &el2);
                  DenseMatrix Ct_l;
                  GetCtFaceMatrix(faces[f], el1 != el, Ct_l);

                  b_rl.SetSize(Ct_l.Width());
                  // See SetTraceBCAttributes().
                  if (TraceRowIsBC(faces[f])) { b_rl = 0.; }
                  else { Ct_l.MultTranspose(du_l, b_rl); }

                  if (G_data.Size() > 0)
                  {
                     DenseMatrix G_l;
                     GetGFaceMatrix(faces[f], el1 != el, G_l);
                     G_l.AddMult(dp_l, b_rl);
                  }

                  c_fes.GetFaceVDofs(faces[f], c_dofs);
                  b_tr_l.AddElementVector(c_dofs, b_rl);
               }
            }
            catch (...) { trap.Capture(); }
         }
      }
      trap.Rethrow();
   }

   // C' M^-1 F_local, assembled across ranks: the trace row is the only one
   // a face shares, and a face on the partition boundary is summed here.
   if (tr_P) { tr_P->MultTranspose(b_tr_l, b_tr); }
   // **With no prolongation b_tr_l is an ALIAS of b_tr, and what was written
   // through it has to be carried up before b_tr is used as a whole.** An
   // alias has validity flags of its own. So on a SECOND call with the same
   // b_tr -- which the previous call's `b_tr -= r_tr` left device-valid under
   // a Device -- the zeroing above ran on the device and the host face loop's
   // scatter on the host copy, correctly synced for the alias; but b_tr itself
   // still named its device copy, the zeros, and the subtraction below read
   // those. The reduced right-hand side was wrong from the second application
   // on and the Newton correction with it. MixedSystemNPCSolver keeps b_tr as a
   // member, so every Newton step after the first took it: reported by meq
   // as an increment 36x too small on a case running this operator, and
   // measured here as the NPC operator taking 9-11 Newton steps where the
   // legs take 6-7 under Device("debug"). Bisected to this vector by
   // resetting each of the solver's five members in turn. The residual's
   // r_tr_l carries the same sync for the same reason (NPCResidualFinish()).
   else { b_tr_l.SyncAliasMemory(b_tr); }

   // and r_tr is already in true dofs
   b_tr -= r_tr;
   b_tr.SetSubVector(ess_tdof_list, 0.);
}

void MixedSystemHybridization::NPCRecover(const BlockVector &r,
                                          const Vector &dtr,
                                          BlockVector &dx) const
{
   // Timed as half the elimination traversal; see GetNPCTraversalTime().
   const NPCTraversalTimer npc_traversal_timer(NPCHalf::Recover);

   // dx_local = -M^-1 ( F_local + [C; E] dtr ). The flux row takes C^T dtr and
   // the potential row E dtr, which is the transpose pair of the blocks
   // NPCReduce() used.

   // The whole routine as kernels, when it can be; see NPCReduce().
   if (CanBatchNPCTraversal())
   {
      const Operator *tr_P = TraceProlongation();
      Vector dtr_l;
      if (tr_P)
      {
         dtr_l.SetSize(c_fes.GetVSize());
         dtr_l.UseDevice(true);
         tr_P->Mult(dtr, dtr_l);
      }
      Array<const BlockVector *> rr(1);
      Array<const Vector *> tt(1);
      Array<BlockVector *> xx(1);
      rr[0] = &r;
      tt[0] = tr_P ? &dtr_l : &dtr;
      xx[0] = &dx;
      NPCRecoverBatched(rr, tt, xx);
      return;
   }

   dx = 0.;

   const Operator *tr_P = TraceProlongation();
   Vector dtr_l;
   if (tr_P)
   {
      dtr_l.SetSize(c_fes.GetVSize());
      tr_P->Mult(dtr, dtr_l);
   }
   else
   {
      dtr_l.MakeRef(const_cast<Vector&>(dtr), 0, dtr.Size());
   }

   const int NE = fes.GetNE();

   // Two passes rather than one, as in ComputeSolution() and for the same
   // reason: here the face terms build the local right-hand side BEFORE the
   // solve, so every element's has to be in before any of them can be solved.
   const bool batched_solve = CanBatchLocalSolve();
   // MultInv() reads the factors raw, and ComputeH()'s batched branch
   // leaves them where they are. See SyncLocalBlocksToHost().
   if (!batched_solve) { SyncLocalBlocksToHost(LB_NONE); }
   // The face loop below reads the face blocks raw; see FaceBlocksToHost().
   else { FaceBlocksToHost(); }
   Vector ru_all, rp_all, du_all, dp_all;
   if (batched_solve)
   {
      ru_all.SetSize(Af_f_offsets.Last());
      rp_all.SetSize(Df_f_offsets.Last());
   }

   // **The easiest loop in the class to thread, and it needs no colouring.**
   // Every write is at the CALLING element's own dofs -- dx's two blocks at
   // u_vdofs/p_dofs, or the parked right-hand side at this element's slice of
   // ru_all/rp_all, whose offsets are disjoint by construction. Everything
   // else (r, dtr_l, Ct, E) is read-only. So CanThreadFieldLoop() is the
   // whole precondition: with two discontinuous spaces each element's field
   // dofs are its own, and with an H(div) flux they are not and this keeps
   // the serial loop it has always had.
   //
   // Integrator-free, like NPCReduce() and unlike MultNL()'s element loop:
   // the body is dense linear algebra and dof lookups, with no
   // BilinearFormIntegrator evaluated and no ElementTransformation built, so
   // the shared-scratch race SetAssemblyMode() refuses Threaded for cannot
   // arise. Gated on asm_mode alone, and needs no ad_done.
   const bool threaded = CanThreadFieldLoop();
   ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
   #pragma omp parallel if (threaded)
#endif
   {
      Array<int> u_vdofs, p_dofs, faces, c_dofs;
      Vector ru_l, rp_l, du_l, dp_l, dtr_f;
      Vector mi_wk;   ///< MultInv()'s one temporary, hoisted above the loop

#ifdef MFEM_USE_OPENMP
      #pragma omp for schedule(static)
#endif
      for (int el = 0; el < NE; el++)
      {
         if (trap.Raised()) { continue; }
         try
         {
            GetFDofs(el, u_vdofs);
            r.GetBlock(0).GetSubVector(u_vdofs, ru_l);
            fes_p.GetElementVDofs(el, p_dofs);
            r.GetBlock(1).GetSubVector(p_dofs, rp_l);

            GetElementFaces(el, faces);
            for (int f = 0; f < faces.Size(); f++)
            {
               int el1, el2;
               fes.GetMesh()->GetFaceElements(faces[f], &el1, &el2);
               c_fes.GetFaceVDofs(faces[f], c_dofs);
               dtr_l.GetSubVector(c_dofs, dtr_f);

               DenseMatrix Ct_l;
               GetCtFaceMatrix(faces[f], el1 != el, Ct_l);
               Ct_l.AddMult(dtr_f, ru_l);

               if (E_data.Size() > 0)
               {
                  DenseMatrix E_l;
                  GetEFaceMatrix(faces[f], el1 != el, E_l);
                  E_l.AddMult(dtr_f, rp_l);
               }
            }

            if (batched_solve)
            {
               std::copy(ru_l.GetData(), ru_l.GetData() + ru_l.Size(),
                         ru_all.GetData() + Af_f_offsets[el]);
               std::copy(rp_l.GetData(), rp_l.GetData() + rp_l.Size(),
                         rp_all.GetData() + Df_f_offsets[el]);
               continue;
            }

            MultInv(el, ru_l, rp_l, du_l, dp_l, true, &mi_wk);
            du_l.Neg();
            dp_l.Neg();

            dx.GetBlock(0).SetSubVector(u_vdofs, du_l);
            dx.GetBlock(1).SetSubVector(p_dofs, dp_l);
         }
         catch (...) { trap.Capture(); }
      }
   }
   trap.Rethrow();

   if (batched_solve)
   {
      MultInvBatched(ru_all, rp_all, du_all, dp_all, true);
      du_all.Neg();
      dp_all.Neg();

      if (FieldDofsAreElementLocal())
      {
         // One kernel each and nothing comes back; see ComputeSolution().
         BuildElementDofMaps();
         dx.GetBlock(0).SetSubVector(el_u_dofs, du_all);
         dx.GetBlock(1).SetSubVector(el_p_dofs, dp_all);
      }
      else
      {
         du_all.HostRead();
         dp_all.HostRead();

         // Serial, and it is the H(div) branch by construction -- the
         // element-local test above took the threadable one. Its scratch is
         // its own now that the element loop's lives inside the parallel
         // region.
         Array<int> u_vdofs, p_dofs;
         for (int el = 0; el < NE; el++)
         {
            GetFDofs(el, u_vdofs);
            dx.GetBlock(0).SetSubVector(u_vdofs,
                                        du_all.GetData() + Af_f_offsets[el]);
            fes_p.GetElementVDofs(el, p_dofs);
            dx.GetBlock(1).SetSubVector(p_dofs,
                                        dp_all.GetData() + Df_f_offsets[el]);
         }
      }
   }

   // The blocks were written, not the parent; see ComputeSolution().
   dx.SyncFromBlocks();
}

void MixedSystemHybridization::NPCReduce(const Array<const BlockVector *> &r,
                                         const Array<const Vector *> &r_tr,
                                         Array<Vector *> &b_tr) const
{
   // The single-vector NPCReduce() with a column count carried through. Read
   // that one for what the arithmetic is; what this adds is that the mesh,
   // the face lookups and the gathers are walked once for all the columns.
   // Timed as half the elimination traversal; see GetNPCTraversalTime().
   const NPCTraversalTimer npc_traversal_timer(NPCHalf::Reduce);

   const int ncols = r.Size();
   MFEM_VERIFY(r_tr.Size() == ncols && b_tr.Size() == ncols,
               "NPCReduce(): r, r_tr and b_tr must have the same length");
   if (ncols == 0) { return; }

   const Operator *tr_P = TraceProlongation();
   const int tr_vsize = c_fes.GetVSize();

   // Every column at once, as kernels, when it can be; see
   // CanBatchNPCTraversal(). This is the overload a bordered Newton spends
   // its time in, and before this it did not batch at all.
   if (CanBatchNPCTraversal())
   {
      std::vector<Vector> y_l(tr_P ? ncols : 0);
      Array<Vector *> yy(ncols);
      // Restored below, for the reason on NPCRecoverBatched().
      std::vector<bool> caller_dev(ncols);
      for (int j = 0; j < ncols; j++)
      {
         MFEM_ASSERT(r[j] && r_tr[j] && b_tr[j], "NPCReduce(): missing Vector");
         caller_dev[j] = b_tr[j]->UseDevice();
         b_tr[j]->UseDevice(true);
         if (tr_P)
         {
            y_l[j].SetSize(tr_vsize);
            if (b_tr[j]->Size() != tr_P->Width()) { b_tr[j]->SetSize(tr_P->Width()); }
            yy[j] = &y_l[j];
         }
         else
         {
            if (b_tr[j]->Size() != tr_vsize) { b_tr[j]->SetSize(tr_vsize); }
            yy[j] = b_tr[j];
         }
      }
      NPCReduceBatched(r, yy);
      for (int j = 0; j < ncols; j++)
      {
         if (tr_P) { tr_P->MultTranspose(y_l[j], *b_tr[j]); }
         *b_tr[j] -= *r_tr[j];
         b_tr[j]->SetSubVector(ess_tdof_list, 0.);
         b_tr[j]->UseDevice(caller_dev[j]);
      }
      return;
   }

   // One local trace accumulator per column. With no prolongation these are
   // references to the outputs, as in the single-vector routine; MakeRef and
   // never `v = Vector(ptr, n)`, which move-assigns and aliases.
   std::vector<Vector> b_tr_l(ncols);
   for (int j = 0; j < ncols; j++)
   {
      MFEM_ASSERT(r[j] && r_tr[j] && b_tr[j], "NPCReduce(): missing Vector");
      if (tr_P)
      {
         b_tr_l[j].SetSize(tr_vsize);
         if (b_tr[j]->Size() != tr_P->Width()) { b_tr[j]->SetSize(tr_P->Width()); }
      }
      else
      {
         if (b_tr[j]->Size() != tr_vsize) { b_tr[j]->SetSize(tr_vsize); }
         b_tr_l[j].MakeRef(*b_tr[j], 0, tr_vsize);
      }
      b_tr_l[j] = 0.;
   }

   const int NE = fes.GetNE();

   // The colouring, exactly as the single-vector NPCReduce() takes it and for
   // the same reason -- this scatters into the trace and only reads the field
   // dofs. **This overload is the one a bordered Newton spends its time in**:
   // the traversal is O(elements x columns) where the integrator-bound legs
   // are O(elements), so the columns multiply this loop and nothing else.
   // MultInvBlocked() reads the factors raw, and ComputeH()'s batched
   // branch leaves them where they are. See SyncLocalBlocksToHost().
   SyncLocalBlocksToHost(LB_NONE);
   const bool threaded = ThreadHostLoops();
   if (threaded) { BuildElementColouring(); }
   const int npasses = threaded ? colour_offsets.Size() - 1 : 1;

   for (int pass = 0; pass < npasses; pass++)
   {
      const int i0 = threaded ? colour_offsets[pass] : 0;
      const int i1 = threaded ? colour_offsets[pass+1] : NE;

      ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
      #pragma omp parallel if (threaded)
#endif
      {
         Array<int> u_vdofs, p_dofs, faces, c_dofs;
         DenseMatrix ru_l, rp_l, du_l, dp_l, b_rl;
         DenseMatrix mi_wk;   ///< MultInvBlocked()'s one temporary, hoisted

#ifdef MFEM_USE_OPENMP
         #pragma omp for schedule(dynamic)
#endif
         for (int i = i0; i < i1; i++)
         {
            if (trap.Raised()) { continue; }
            try
            {
               const int el = threaded ? colour_order[i] : i;

               GetFDofs(el, u_vdofs);
               fes_p.GetElementVDofs(el, p_dofs);
               ru_l.SetSize(u_vdofs.Size(), ncols);
               rp_l.SetSize(p_dofs.Size(), ncols);
               for (int j = 0; j < ncols; j++)
               {
                  // The raw-pointer gather, so that the column view of the
                  // packed matrix is written in place and no Vector is resized
                  // under it.
                  r[j]->GetBlock(0).GetSubVector(u_vdofs, ru_l.GetColumn(j));
                  r[j]->GetBlock(1).GetSubVector(p_dofs, rp_l.GetColumn(j));
               }

               MultInvBlocked(el, ru_l, rp_l, du_l, dp_l, true, &mi_wk);

               GetElementFaces(el, faces);
               for (int f = 0; f < faces.Size(); f++)
               {
                  int el1, el2;
                  fes.GetMesh()->GetFaceElements(faces[f], &el1, &el2);
                  DenseMatrix Ct_l;
                  GetCtFaceMatrix(faces[f], el1 != el, Ct_l);

                  b_rl.SetSize(Ct_l.Width(), ncols);
                  // See SetTraceBCAttributes().
                  if (TraceRowIsBC(faces[f])) { b_rl = 0.; }
                  else { mfem::MultAtB(Ct_l, du_l, b_rl); }

                  if (G_data.Size() > 0)
                  {
                     DenseMatrix G_l;
                     GetGFaceMatrix(faces[f], el1 != el, G_l);
                     mfem::AddMult(G_l, dp_l, b_rl);
                  }

                  c_fes.GetFaceVDofs(faces[f], c_dofs);
                  for (int j = 0; j < ncols; j++)
                  {
                     b_tr_l[j].AddElementVector(c_dofs, b_rl.GetColumn(j));
                  }
               }
            }
            catch (...) { trap.Capture(); }
         }
      }
      trap.Rethrow();
   }

   for (int j = 0; j < ncols; j++)
   {
      if (tr_P) { tr_P->MultTranspose(b_tr_l[j], *b_tr[j]); }
      // The alias sync, for the single-column routine's reason.
      else { b_tr_l[j].SyncAliasMemory(*b_tr[j]); }
      *b_tr[j] -= *r_tr[j];
      b_tr[j]->SetSubVector(ess_tdof_list, 0.);
   }
}

void MixedSystemHybridization::NPCRecover(const Array<const BlockVector *> &r,
                                          const Array<const Vector *> &dtr,
                                          Array<BlockVector *> &dx) const
{
   // Timed as half the elimination traversal; see GetNPCTraversalTime().
   const NPCTraversalTimer npc_traversal_timer(NPCHalf::Recover);

   const int ncols = r.Size();
   MFEM_VERIFY(dtr.Size() == ncols && dx.Size() == ncols,
               "NPCRecover(): r, dtr and dx must have the same length");
   if (ncols == 0) { return; }

   const Operator *tr_P = TraceProlongation();
   const int tr_vsize = c_fes.GetVSize();

   // Every column at once, as kernels, when it can be; see NPCReduce().
   if (CanBatchNPCTraversal())
   {
      std::vector<Vector> t_l(tr_P ? ncols : 0);
      Array<const Vector *> tt(ncols);
      for (int j = 0; j < ncols; j++)
      {
         MFEM_ASSERT(r[j] && dtr[j] && dx[j], "NPCRecover(): missing Vector");
         if (tr_P)
         {
            t_l[j].SetSize(tr_vsize);
            t_l[j].UseDevice(true);
            tr_P->Mult(*dtr[j], t_l[j]);
            tt[j] = &t_l[j];
         }
         else { tt[j] = dtr[j]; }
      }
      NPCRecoverBatched(r, tt, dx);
      return;
   }

   std::vector<Vector> dtr_l(ncols);
   for (int j = 0; j < ncols; j++)
   {
      MFEM_ASSERT(r[j] && dtr[j] && dx[j], "NPCRecover(): missing Vector");
      if (tr_P)
      {
         dtr_l[j].SetSize(tr_vsize);
         tr_P->Mult(*dtr[j], dtr_l[j]);
      }
      else
      {
         dtr_l[j].MakeRef(const_cast<Vector&>(*dtr[j]), 0, dtr[j]->Size());
      }
      *dx[j] = 0.;
   }

   const int NE = fes.GetNE();

   // CanThreadFieldLoop(), as the single-vector NPCRecover() takes it: every
   // write is at the calling element's own field dofs, in every column, so
   // there is nothing to colour. **This overload is where a bordered Newton's
   // recovery cost lives** -- it is O(elements x columns) against the
   // integrator-bound legs' O(elements).
   // MultInvBlocked() reads the factors raw, and ComputeH()'s batched
   // branch leaves them where they are. See SyncLocalBlocksToHost().
   SyncLocalBlocksToHost(LB_NONE);
   const bool threaded = CanThreadFieldLoop();
   ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
   #pragma omp parallel if (threaded)
#endif
   {
      Array<int> u_vdofs, p_dofs, faces, c_dofs;
      DenseMatrix ru_l, rp_l, du_l, dp_l, dtr_f;
      DenseMatrix mi_wk;

#ifdef MFEM_USE_OPENMP
      #pragma omp for schedule(static)
#endif
      for (int el = 0; el < NE; el++)
      {
         if (trap.Raised()) { continue; }
         try
         {
            GetFDofs(el, u_vdofs);
            fes_p.GetElementVDofs(el, p_dofs);
            ru_l.SetSize(u_vdofs.Size(), ncols);
            rp_l.SetSize(p_dofs.Size(), ncols);
            for (int j = 0; j < ncols; j++)
            {
               r[j]->GetBlock(0).GetSubVector(u_vdofs, ru_l.GetColumn(j));
               r[j]->GetBlock(1).GetSubVector(p_dofs, rp_l.GetColumn(j));
            }

            GetElementFaces(el, faces);
            for (int f = 0; f < faces.Size(); f++)
            {
               int el1, el2;
               fes.GetMesh()->GetFaceElements(faces[f], &el1, &el2);
               c_fes.GetFaceVDofs(faces[f], c_dofs);
               dtr_f.SetSize(c_dofs.Size(), ncols);
               for (int j = 0; j < ncols; j++)
               {
                  dtr_l[j].GetSubVector(c_dofs, dtr_f.GetColumn(j));
               }

               DenseMatrix Ct_l;
               GetCtFaceMatrix(faces[f], el1 != el, Ct_l);
               mfem::AddMult(Ct_l, dtr_f, ru_l);

               if (E_data.Size() > 0)
               {
                  DenseMatrix E_l;
                  GetEFaceMatrix(faces[f], el1 != el, E_l);
                  mfem::AddMult(E_l, dtr_f, rp_l);
               }
            }

            MultInvBlocked(el, ru_l, rp_l, du_l, dp_l, true, &mi_wk);
            du_l.Neg();
            dp_l.Neg();

            for (int j = 0; j < ncols; j++)
            {
               dx[j]->GetBlock(0).SetSubVector(u_vdofs, du_l.GetColumn(j));
               dx[j]->GetBlock(1).SetSubVector(p_dofs, dp_l.GetColumn(j));
            }
         }
         catch (...) { trap.Capture(); }
      }
   }
   trap.Rethrow();

   // The blocks were written, not the parent; see ComputeSolution().
   for (int j = 0; j < ncols; j++) { dx[j]->SyncFromBlocks(); }
}

/** @brief The local residual SetLocalRefinement() solves, for every element
    at once: ru = bu - A u - s B^T p, rp = bp - B u - D p, with A, B, D the
    blocks as assembled ((na, na), (nd, na), (nd, nd) per element, column
    major, element after element) and u, p, bu, bp (n, NE). One thread a row,
    each ACCUMULATED IN DOUBLE whatever real_t is, as
    MixedSystemHybridization::RefineLocalSolve() does per element -- or, with
    @a comp (SetCompensatedResidual()), as one compensated dot product in
    real_t, which is as accurate and touches no FP64 unit.

    A free function and not a member: nvcc refuses an extended lambda inside a
    private member function. */
static void HDGLocalResidualBatched(int NE, int na, int nd, double s,
                                    const Vector &A, const Vector &B,
                                    const Vector &D, const Vector &bu,
                                    const Vector &bp, const Vector &u,
                                    const Vector &p, Vector &ru, Vector &rp,
                                    bool comp)
{
   const real_t *Ad = A.Read(), *Bd = B.Read(), *Dd = D.Read();
   const real_t *bud = bu.Read(), *bpd = bp.Read();
   const real_t *ud = u.Read(), *pd = p.Read();
   real_t *rud = ru.Write(), *rpd = rp.Write();
   const int n = na + nd;
   mfem::forall(NE * n, [=] MFEM_HOST_DEVICE (int t)
   {
      const int e = t / n, i = t % n;
      const real_t *Ae = Ad + e * na * na;
      const real_t *Be = Bd + e * nd * na;
      const real_t *De = Dd + e * nd * nd;
      const real_t *ue = ud + e * na, *pe = pd + e * nd;
      if (comp)
      {
         // The same rows, -s exact (s is +-1).
         const real_t sr = real_t(-s);
         real_t sum, c = 0.0;
         if (i < na)
         {
            sum = bud[e * na + i];
            for (int j = 0; j < na; j++) { HDGPairAddProduct(-Ae[i + j * na], ue[j], sum, c); }
            for (int j = 0; j < nd; j++) { HDGPairAddProduct(sr * Be[j + i * nd], pe[j], sum, c); }
            rud[e * na + i] = sum + c;
         }
         else
         {
            const int k = i - na;
            sum = bpd[e * nd + k];
            for (int j = 0; j < na; j++) { HDGPairAddProduct(-Be[k + j * nd], ue[j], sum, c); }
            for (int j = 0; j < nd; j++) { HDGPairAddProduct(-De[k + j * nd], pe[j], sum, c); }
            rpd[e * nd + k] = sum + c;
         }
         return;
      }
      if (i < na)
      {
         double r = bud[e * na + i];
         for (int j = 0; j < na; j++) { r -= double(Ae[i + j * na]) * ue[j]; }
         for (int j = 0; j < nd; j++) { r -= s * double(Be[j + i * nd]) * pe[j]; }
         rud[e * na + i] = real_t(r);
      }
      else
      {
         const int k = i - na;
         double r = bpd[e * nd + k];
         for (int j = 0; j < na; j++) { r -= double(Be[k + j * nd]) * ue[j]; }
         for (int j = 0; j < nd; j++) { r -= double(De[k + j * nd]) * pe[j]; }
         rpd[e * nd + k] = real_t(r);
      }
   });
}

void MixedSystemHybridization::ComputeSolution(const BlockVector &b_t,
                                               const Vector &sol_tr, BlockVector &sol_t) const
{
   if (NPCEnabled())
   {
      ParMultNL(MultNlMode::Sol, b_t, sol_tr, sol_t);
      return;
   }

   Vector sol_r;
   if (!ParallelC())
   {
      const SparseMatrix *tr_cP = c_fes.GetConformingProlongation();
      if (!tr_cP)
      {
         // **MakeRef and not SetDataAndSize(sol_tr.GetData(), ...), which is
         // what this was.** GetData() hands back the raw host pointer without
         // syncing, and the Vector built on it is UNREGISTERED -- it has no
         // Memory behind it at all -- so a kernel downstream receives a bare
         // host address where the memory manager expects a device one.
         // GetSubVector()'s forall, reached from here through the recovery
         // below, faults inside the lambda under Device("debug") on four
         // separate cases; on CUDA it reads whatever the host copy last held.
         // MakeRef() is the same non-owning view with the Memory, its
         // registration and its validity flags carried along, and it is the
         // idiom the two branches below already use for bu and u.
         //
         // This is the file's own `v = Vector(ptr, n)` trap wearing a device
         // costume: the aliasing was always the point, and what was missing
         // was that a raw pointer drops everything the Device needs.
         sol_r.MakeRef(const_cast<Vector&>(sol_tr), 0, sol_tr.Size());
      }
      else
      {
         sol_r.SetSize(c_fes.GetVSize());
         tr_cP->Mult(sol_tr, sol_r);
      }
   }
   else
   {
      sol_r.SetSize(c_fes.GetVSize());
      c_fes.GetProlongationMatrix()->Mult(sol_tr, sol_r);
   }

   Vector bu, u;

   if (!ParallelU())
   {
      const Operator *cR = fes.GetConformingRestriction();
      if (!cR)
      {
         bu.MakeRef(const_cast<Vector&>(b_t.GetBlock(0)), 0, fes.GetVSize());
         u.MakeRef(sol_t.GetBlock(0), 0, fes.GetVSize());
      }
      else
      {
         bu.SetSize(fes.GetVSize());
         cR->MultTranspose(b_t.GetBlock(0), bu);
         u.SetSize(bu.Size());
         cR->MultTranspose(sol_t.GetBlock(0), u);
      }
   }
   else
   {
      bu.SetSize(fes.GetVSize());
      fes.GetRestrictionOperator()->MultTranspose(b_t.GetBlock(0), bu);
      u.SetSize(bu.Size());
      fes.GetRestrictionOperator()->MultTranspose(sol_t.GetBlock(0), u);
   }

   const Vector &bp = b_t.GetBlock(1);
   Vector &p = sol_t.GetBlock(1);

   const int NE = fes.GetNE();

   // Unlike ReduceRHS(), the face terms here modify the local right-hand side
   // BEFORE the solve, so the batched route is two passes over the elements
   // rather than one: build every element's (bu - C^T sol, bp - E sol) into
   // the blocked vectors, solve them all at once, then scatter. The face
   // arithmetic itself is the same in both routes.
   const bool batched_solve = CanBatchLocalSolve();
   // MultInv() reads the factors raw, and ComputeH()'s batched branch
   // leaves them where they are. See SyncLocalBlocksToHost().
   if (!batched_solve) { SyncLocalBlocksToHost(LB_NONE); }
   // The face loop below reads the face blocks raw; see FaceBlocksToHost().
   else { FaceBlocksToHost(); }
   // RefineLocalSolve() reads the copies raw, and the batched factorisation
   // may have left them on the device. Once here, not per element inside a
   // threaded loop.
   if (!batched_solve && local_refinement)
   {
      Af_unf_data.HostRead();
      Df_unf_data.HostRead();
   }
   Vector bu_all, bp_all, u_all, p_all;
   if (batched_solve)
   {
      bu_all.SetSize(Af_f_offsets.Last());
      bp_all.SetSize(Df_f_offsets.Last());
   }


   // Threaded only when both field spaces are discontinuous, so each
   // element's dofs are its own; see CanThreadFieldLoop(). This loop only
   // READS the trace, so it needs no colouring even then.
   const bool threaded = CanThreadFieldLoop();
   ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
   #pragma omp parallel if (threaded)
#endif
   {
      Vector sol_rl;
      Array<int> c_dofs;
      Array<int> faces;
      Vector bu_l, bp_l, u_l, p_l;
      Vector mi_wk;   ///< MultInv()'s one temporary, hoisted above the loop
      Array<int> u_vdofs, p_dofs;

#ifdef MFEM_USE_OPENMP
      #pragma omp for schedule(static)
#endif
      for (int el = 0; el < NE; el++)
      {
         if (trap.Raised()) { continue; }
         try
         {
            //Load RHS

            GetFDofs(el, u_vdofs);
            bu.GetSubVector(u_vdofs, bu_l);

            fes_p.GetElementVDofs(el, p_dofs);
            bp.GetSubVector(p_dofs, bp_l);
            if (bsym)
            {
               //In the case of the symmetrized system, the sign is opposite!
               bp_l.Neg();
            }

            GetElementFaces(el, faces);

            // bu - C^T sol
            for (int f = 0; f < faces.Size(); f++)
            {
               int el1, el2;
               fes.GetMesh()->GetFaceElements(faces[f], &el1, &el2);
               DenseMatrix Ct_l;
               GetCtFaceMatrix(faces[f], el1 != el, Ct_l);

               c_fes.GetFaceVDofs(faces[f], c_dofs);
               sol_r.GetSubVector(c_dofs, sol_rl);

               Ct_l.AddMult_a(-1., sol_rl, bu_l);

               //bp - E sol
               if (c_bfi_p)
               {
                  DenseMatrix E;
                  GetEFaceMatrix(faces[f], el1 != el, E);

                  E.AddMult_a(-1., sol_rl, bp_l);
               }
            }

            //(A^-1 - A^-1 B^T S^-1 B A^-1) (bu - C^T sol)
            if (batched_solve)
            {
               // Park this element's right-hand side and come back for the
               // answer once every element's is in.
               std::copy(bu_l.GetData(), bu_l.GetData() + bu_l.Size(),
                         bu_all.GetData() + Af_f_offsets[el]);
               std::copy(bp_l.GetData(), bp_l.GetData() + bp_l.Size(),
                         bp_all.GetData() + Df_f_offsets[el]);
               continue;
            }

            MultInv(el, bu_l, bp_l, u_l, p_l, false, &mi_wk);
            if (local_refinement)
            {
               RefineLocalSolve(el, bu_l, bp_l, u_l, p_l);
            }

            u.SetSubVector(u_vdofs, u_l);
            p.SetSubVector(p_dofs, p_l);
         }
         catch (...) { trap.Capture(); }
      }
   }
   trap.Rethrow();


   if (batched_solve)
   {
      MultInvBatched(bu_all, bp_all, u_all, p_all);
      if (local_refinement)
      {
         // RefineLocalSolve() for every element at once: the residual from
         // the blocks as assembled, accumulated in double, solved on the
         // factors already held, and added.
         MFEM_VERIFY(Af_unf_data.Size() == Af_data.Size()
                     && Df_unf_data.Size() == Df_data.Size(),
                     "SetLocalRefinement() was turned on after the hybridized "
                     "system was formed, so A and D were factored without a "
                     "copy; set it before FormLinearSystem().");
         const int na = UniformBlockSize(Af_f_offsets, NE);
         const int nd = UniformBlockSize(Df_f_offsets, NE);
         Vector ru_all(bu_all.Size()), rp_all(bp_all.Size()), du_all, dp_all;
         ru_all.UseDevice(true);
         rp_all.UseDevice(true);
         HDGLocalResidualBatched(NE, na, nd, bsym ? -1. : 1., Af_unf_data,
                                 Bf_data, Df_unf_data, bu_all, bp_all, u_all,
                                 p_all, ru_all, rp_all, compensated_residual);
         MultInvBatched(ru_all, rp_all, du_all, dp_all);
         u_all += du_all;
         p_all += dp_all;
      }
      if (FieldDofsAreElementLocal())
      {
         // The scatter is one kernel and NOTHING comes back. This is the end
         // of the chain a full-device path has to leave device-resident, so
         // the HostRead() the other branch keeps is deliberately absent here;
         // the fields come back device-valid and the sync below is what makes
         // that legible through sol_t's blocks.
         BuildElementDofMaps();
         u.SetSubVector(el_u_dofs, u_all);
         p.SetSubVector(el_p_dofs, p_all);
      }
      else
      {
         // A shared flux dof is written by both its elements, and an
         // unordered forall would race where the serial loop's
         // last-writer-wins is element order. See FieldDofsAreElementLocal().
         u_all.HostRead();
         p_all.HostRead();

         Array<int> u_vdofs, p_dofs;
         for (int el = 0; el < NE; el++)
         {
            GetFDofs(el, u_vdofs);
            u.SetSubVector(u_vdofs, u_all.GetData() + Af_f_offsets[el]);

            fes_p.GetElementVDofs(el, p_dofs);
            p.SetSubVector(p_dofs, p_all.GetData() + Df_f_offsets[el]);
         }
      }
   }

   if (!ParallelU())
   {
      const Operator *cR = fes.GetConformingRestriction();
      if (cR)
      {
         cR->Mult(u, sol_t.GetBlock(0));
      }
      else
      {
         // u is a MakeRef of block 0, so a device write landed in ITS alias
         // buffer and the block does not know. One more level to go after it.
         u.SyncAliasMemory(sol_t.GetBlock(0));
      }
   }
   else
   {
      fes.GetRestrictionOperator()->Mult(u, sol_t.GetBlock(0));
   }

   // A BlockVector's blocks are aliases into its own storage, so a write made
   // through a block leaves the result in that alias's buffer while a second
   // view over the same range comes back marked host-valid whatever the
   // underlying state. That is the caller contract every device-capable
   // route in this class owes, seen from the inside, and it is why the
   // batched route may leave the fields on the device at all: without this
   // the caller reads stale zeros, silently. Costs nothing when the write was
   // a host one -- SyncAlias only copies flags.
   sol_t.SyncFromBlocks();
}

void MixedSystemHybridization::ReconstructTotalFlux(
   const BlockVector &sol, const Vector &x, total_flux_fun ut_fx,
   GridFunction &ut) const
{
   // The scalar flux law adapted to the system one, so that the reconstruction
   // itself exists once. A caller who wrote against the single-field signature
   // is why this overload is here at all; giving it a system quietly, with
   // only the first field's potential reaching its callback, would be worse
   // than refusing.
   MFEM_VERIFY(ut_fx, "No total flux function was supplied");
   ReconstructTotalFlux(sol, x,
                        [&ut_fx](ElementTransformation &Tr, const Vector &u,
                                 const Vector &p, Vector &utq)
   {
      MFEM_VERIFY(p.Size() == 1, "A scalar total flux function cannot serve a "
                  "system of " << p.Size() << " fields; use the "
                  "total_flux_sys_fun overload.");
      ut_fx(Tr, u, p(0), utq);
   }, ut);
}

void MixedSystemHybridization::ReconstructTotalFlux(
   const BlockVector &sol, const Vector &x, total_flux_sys_fun ut_fx,
   GridFunction &ut) const
{
   ReconstructTotalFluxOn(sol, x, ut_fx, ut, nullptr, nullptr);
}

void MixedSystemHybridization::ReconstructTotalFluxOn(
   const BlockVector &sol, const Vector &x, total_flux_sys_fun ut_fx,
   GridFunction &ut, const Array<int> *face_list,
   const Array<int> *elem_list) const
{
   const Vector &sol_u = sol.GetBlock(0);
   const Vector &sol_p = sol.GetBlock(1);

   const FiniteElementSpace &fes_ut = *ut.FESpace();

   MFEM_ASSERT(fes.GetMesh() == fes_ut.GetMesh(),
               "Different meshes are not supported!");

   MFEM_ASSERT(fes.GetMesh()->Conforming(),
               "Non-conforming meshes are not supported!");

   Mesh *mesh = fes_ut.GetMesh();
#ifdef MFEM_USE_MPI
   ParMesh *pmesh = (c_pfes)?(c_pfes->GetParMesh()):(NULL);
   const int NE = mesh->GetNE();
   ParGridFunction pu, pp;
   if (pfes && pfes_p && pmesh)
   {
      pu.MakeRef(const_cast<ParFiniteElementSpace*>(pfes), const_cast<Vector&>(sol_u),
                 0);
      pu.ExchangeFaceNbrData();
      pp.MakeRef(const_cast<ParFiniteElementSpace*>(pfes_p),
                 const_cast<Vector&>(sol_p),
                 0);
      pp.ExchangeFaceNbrData();
   }
   else if (pfes || pfes_p || pmesh)
   {
      MFEM_ABORT("All, flux, potential and constraint parallel spaces are needed");
   }
#endif

   //element faces

   const int nfaces = mesh->GetNumFaces();
   // The faces this call visits: every face, or @a face_list. Everything per
   // face below is indexed by the POSITION in that list.
   const int NFL = face_list ? face_list->Size() : nfaces;
   const int *fl = face_list ? face_list->HostRead() : nullptr;
   Array<int> f_2_b = mesh->GetFaceToBdrElMap();

   // The number of fields. Every block below -- the constraint's rows, the
   // total flux's dofs, the potential's -- is this many copies of a scalar
   // one, equation outermost, which is the layout GetElementVDofs() and
   // GetFaceVDofs() produce locally whatever the space's Ordering is.
   const int neq = fes_ut.GetVDim();
   MFEM_VERIFY(neq == c_fes.GetVDim() && neq == fes_p.GetVDim(),
               "the total flux, the constraint and the potential must carry "
               "the same number of fields, got " << neq << ", "
               << c_fes.GetVDim() << " and " << fes_p.GetVDim());

   /* **Both loops below are threaded, and neither needs a colouring**, which
      is the whole difference between this routine and
      MixedSystemForm::ReconstructFluxAndPot(). There the enriched TRACE is written
      once per element per face and the last writer decides the answer, so a
      colouring cannot reproduce the serial result and the writes have to be
      replayed in element order. Here the destinations are disjoint by
      construction: the face pass writes face f's own dofs of @a ut, which
      belong to no other face, and the element pass writes element z's
      INTERIOR dofs, which belong to no other element and to no face. The
      element pass READS the face dofs the first pass wrote, which is why
      they are two passes and not one.

      What is buffered is therefore not about ordering but about the WRITE
      PATH. Vector::SetSubVector() begins with a Write(), which on a
      registered buffer is a MemoryManager flag mutation and not a pure
      store, so N threads calling it on one GridFunction is a race even when
      the entries they touch are disjoint. Each pass computes into a plain
      local buffer through a raw host pointer taken ONCE, and scatters
      serially afterwards. That is bit for bit the serial answer by
      construction rather than by measurement, and it costs one vector the
      size of @a ut.

      **What the caller is promising**, beyond SetIntegratorsThreadSafe()'s
      existing reach: @a ut_fx is called from several threads at once. It is
      the caller's own flux law and nothing in this class can audit it; a
      callback holding scratch of its own must not be given to a threaded
      reconstruction. That is now written on SetIntegratorsThreadSafe() too.

      The integrators reached here are `c_bfi`'s AssembleFaceMatrix(),
      `c_bfi_p`/`c_nlfi_p`'s AssembleHDGFaceVector() and the boundary
      constraint lists', all of which the flag already covers, plus one
      MassIntegrator and one VectorFEMassIntegrator that are this routine's
      own and are per-thread below.

      **Measured**, `MKL_NUM_THREADS=1 OMP_WAIT_POLICY=passive`, an order-2
      DG problem on quads in the OpenMP tree, best of three per arm, and
      every arm bit for bit against serial (max|diff| exactly 0.000e+00):

      | elements | serial | 1 thr | 2 | 4 | 8 |
      |---|---|---|---|---|---|
      | 2,304 | 0.1398 s | 0.96x | 1.69x | 2.78x | **3.33x** |
      | 9,216 | 0.5752 s | 1.00x | 1.82x | 3.08x | **3.85x** |

      The one-thread column is the tax for entering a parallel region at
      all, which this branch has measured on other loops and which is a
      property of the region rather than of this routine. The scaling is
      the same shape MixedSystemForm::ReconstructFluxAndPot() shows. */
   bool threaded = ThreadHostLoops() && GetIntegratorsThreadSafe();
#ifdef MFEM_USE_MPI
   /* A shared face reads pu/pp's FaceNbrData, which is fine, and calls
      ParMesh::GetSharedFaceTransformationsByLocalIndex(), which has a
      user-allocated variant -- so this is not an obstacle in principle. It
      is refused because it has not been RUN: neither HDG tree builds
      punit_tests with OpenMP, so a threaded shared-face pass would be code
      no configuration here can execute, and this branch has a standing note
      that a test which cannot run cannot fail. Rank-local faces still
      thread. */
   if (pmesh && pmesh->GetNSharedFaces() > 0) { threaded = false; }
#endif

   /* One serial pass, and it does two jobs. It takes the per-face offsets
      into the buffer, and it WARMS every lazily-built table the parallel
      region will read -- the face-to-dof tables of both spaces and the
      collections' face elements. A table built for the first time from
      inside an OpenMP region is a race no amount of per-thread scratch can
      fix, and this is the same pre-pass ReconstructFluxAndPot() takes. */
   Array<int> f_offs(NFL + 1);
   {
      Array<int> warm;
      f_offs[0] = 0;
      for (int fi = 0; fi < NFL; fi++)
      {
         const int f = fl ? fl[fi] : fi;
         fes_ut.GetFaceVDofs(f, warm);
         f_offs[fi+1] = f_offs[fi] + warm.Size();
         c_fes.GetFaceVDofs(f, warm);
         c_fes.GetFaceElement(f);
         fes_ut.GetFaceElement(f);
      }
   }

   // The sources are read from every thread, so the one flag-mutating call
   // on each is made here, serially. Afterwards GetSubVector()'s HostRead()
   // is a pure read.
   sol_u.HostRead();
   sol_p.HostRead();
   x.HostRead();

   Vector ut_f_buf(f_offs[NFL]);
   real_t *ut_f_data = ut_f_buf.HostWrite();

   ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
   #pragma omp parallel if (threaded)
#endif
   {
      Array<int> vdofs_ut, vdofs_xf, vdofs1, vdofs2, dofs1, dofs2;
      // Ct1 and Ct2 are made to *reference* the stored constraint blocks by
      // GetCtFaceMatrix(), so nothing may be assembled into them: a DenseMatrix
      // that already has the right shape keeps the pointer it was reset to, and
      // the write lands in Ct_data. Ct_own is where every path that writes a
      // constraint matrix puts it.
      DenseMatrix Ct_l, Ct1, Ct2, Ct_own, Mf;
      Vector u1, u2, p1, p2, xf, bf, bf1, bf2, ut_f;
      // Every per-field view below is an ALIAS of the vector it looks into, and
      // never `Vector v(other.GetData() + offset, n)`. A raw wrap owns nothing
      // and is not registered, but Memory<T>::MakeAlias() and a device-class
      // Read/Write/ReadWrite both REGISTER an unregistered base -- setting
      // Registered|OWNS_INTERNAL on the view -- after which the view's own
      // destructor erases the manager entry belonging to whoever really owns
      // the buffer. For field 0 the view starts at the owner's base pointer, so
      // it is the owner's entry that goes, and the next element's `b_z = 0.`
      // aborts in MemoryManager::Write_ with "host pointer is not registered".
      // Under Device("debug") that killed every Reconstruct(); see the case in
      // tests/unit/miniapps/test_debug_device.cpp. An alias also syncs, where a
      // raw GetData() is a host read of a possibly device-valid buffer.
      Vector bf_e, ut_fe;
      MassIntegrator fbfi;
      DenseMatrixInverse Mfi;
      /* In place of the Mesh's shared FaceElementTransformations, which is one
         object per Mesh and so a race the moment two faces are live. The
         three-argument accessor is const and allocates nothing per call. */
      FaceElementTransformations facetrans;
      IsoparametricTransformation ftr1, ftr2;

#ifdef MFEM_USE_OPENMP
      #pragma omp for schedule(static)
#endif

      for (int fi = 0; fi < NFL; fi++)
      {
         const int f = fl ? fl[fi] : fi;
         if (trap.Raised()) { continue; }
         try
         {
            fes_ut.GetFaceVDofs(f, vdofs_ut);
            MFEM_ASSERT(vdofs_ut.Size() == c_fes.GetFaceElement(f)->GetDof() *
                        c_fes.GetVDim(), "Incompatible constraint and total flux spaces");
            bf.SetSize(vdofs_ut.Size());
            ut_f.SetSize(vdofs_ut.Size());

            mesh->GetFaceElementTransformations(f, facetrans, ftr1, ftr2);
            FaceElementTransformations *ftr = &facetrans;
            const FiniteElement *fe_c = c_fes.GetFaceElement(f);

#ifdef MFEM_USE_MPI
            if (pmesh && pmesh->FaceIsTrueInterior(f) && ftr->Elem2No < 0)
            {
               // we do not store face neighbor constraint matrices so we must
               // integrate here over the face
               const FiniteElement *fe1 = fes.GetFE(ftr->Elem1No);
               const int nbr_el = -1 - ftr->Elem2No;
               const FiniteElement *fe2 = pfes->GetFaceNbrFE(nbr_el);
               pmesh->GetSharedFaceTransformationsByLocalIndex(f, facetrans, ftr1,
                                                               ftr2);
               c_bfi->AssembleFaceMatrix(*fe_c, *fe1, *fe2, *ftr, Ct_l);

               //side 1
               fes.GetElementVDofs(ftr->Elem1No, vdofs1);
               sol_u.GetSubVector(vdofs1, u1);
               Ct_own.SetSize(vdofs1.Size(), vdofs_ut.Size());
               Ct_own.CopyMN(Ct_l, vdofs1.Size(), vdofs_ut.Size(), 0, 0);
               Ct_own.MultTranspose(u1, bf);

               //side 2
               pfes->GetFaceNbrElementVDofs(nbr_el, vdofs2);
               pu.FaceNbrData().GetSubVector(vdofs2, u2);
               Ct_own.SetSize(vdofs2.Size(), vdofs_ut.Size());
               Ct_own.CopyMN(Ct_l, vdofs2.Size(), vdofs_ut.Size(), vdofs1.Size(), 0);
               // here we use the constraint integrator as well, but flip the sign
               // corresponding to the opposite normal for the total flux
               Ct_own.AddMultTranspose(u2, bf, -1.);
            }
            else
#endif
            {
               //flux constraint

               //side 1
               const DenseMatrix *Ct1_p;
               if (ftr->Elem2No >= 0)
               {
                  GetCtFaceMatrix(f, 0, Ct1);
                  Ct1_p = &Ct1;
               }
               else
               {
                  // we do not rely on the boundary constraint integrators, which
                  // might or might not be present, and apply the constraint
                  // integrator at the boundaries as well
                  const FiniteElement *fe1 = fes.GetFE(ftr->Elem1No);
                  c_bfi->AssembleFaceMatrix(*fe_c, *fe1, *fe1, *ftr, Ct_own);
                  Ct1_p = &Ct_own;
               }

               fes.GetElementVDofs(ftr->Elem1No, vdofs1);
               sol_u.GetSubVector(vdofs1, u1);
               Ct1_p->MultTranspose(u1, bf);

               //side 2
               if (ftr->Elem2No >= 0)
               {
                  fes.GetElementVDofs(ftr->Elem2No, vdofs2);
                  sol_u.GetSubVector(vdofs2, u2);
                  GetCtFaceMatrix(f, 1, Ct2);
                  // here we use the constraint integrator as well, but flip the sign
                  // corresponding to the opposite normal for the total flux
                  Ct2.AddMultTranspose(u2, bf, -1.);
               }
            }

            //potential constraint

            if ((c_bfi_p || c_nlfi_p) && ftr->Elem2No >= 0)
            {
               // first side
               fes_p.GetElementVDofs(ftr->Elem1No, dofs1);
               sol_p.GetSubVector(dofs1, p1);
               c_fes.GetFaceVDofs(f, vdofs_xf);
               x.GetSubVector(vdofs_xf, xf);

               const FiniteElement *fe1_p = fes_p.GetFE(ftr->Elem1No);
               const FiniteElement *face_fe = c_fes.GetFaceElement(f);

               int type = NonlinearFormIntegrator::HDGFaceType::CONSTR
                          | NonlinearFormIntegrator::HDGFaceType::FACE;

               if (c_bfi_p)
               {
                  c_bfi_p->AssembleHDGFaceVector(type, *face_fe, *fe1_p, *ftr, xf, p1, bf1);
               }
               else
               {
                  c_nlfi_p->AssembleHDGFaceVector(type, *face_fe, *fe1_p, *ftr, xf, p1, bf1);
               }
               bf += bf1;

               // second side
               const FiniteElement *fe2_p;
#ifdef MFEM_USE_MPI
               if (ftr->Elem2No >= NE)
               {
                  const int nbr_el = ftr->Elem2No - NE;
                  pfes_p->GetFaceNbrElementVDofs(nbr_el, dofs2);
                  pp.FaceNbrData().GetSubVector(dofs2, p2);
                  fe2_p = pfes_p->GetFaceNbrFE(nbr_el);
               }
               else
#endif
               {
                  fes_p.GetElementVDofs(ftr->Elem2No, dofs2);
                  sol_p.GetSubVector(dofs2, p2);
                  fe2_p = fes_p.GetFE(ftr->Elem2No);
               }

               type |= 1;
               if (c_bfi_p)
               {
                  c_bfi_p->AssembleHDGFaceVector(type, *face_fe, *fe2_p, *ftr, xf, p2, bf2);
               }
               else
               {
                  c_nlfi_p->AssembleHDGFaceVector(type, *face_fe, *fe2_p, *ftr, xf, p2, bf2);
               }
               bf -= bf2;
            }

            // boundary potential constraint
            // f_2_b[f] >= 0 keeps a nonconforming MASTER face out of this. It has
            // no second element, so Elem2No < 0 alone calls it a boundary face --
            // true on a conforming mesh and false on this one, where it is the
            // COARSE side of a hanging node. GetFaceToBdrElMap() maps it to -1 and
            // GetBdrAttribute(-1) below indexes Mesh::boundary at -1, which is a
            // segfault rather than a wrong answer. See Finalize()'s refusal for
            // the same misclassification in the nonlinear element loop, which is
            // where it was found. Whether a master face owes a contribution here,
            // and by which road, is a separate question this guard does not
            // answer: it only keeps BOUNDARY integrators off a face that has no
            // boundary attribute to be selected by.
            if (ftr->Elem2No < 0 && f_2_b[f] >= 0
                && (!boundary_constraint_pot_integs.empty() ||
                    !boundary_constraint_pot_nonlin_integs.empty()))
            {
               constexpr int type = NonlinearFormIntegrator::HDGFaceType::CONSTR
                                    | NonlinearFormIntegrator::HDGFaceType::FACE;

               const FiniteElement *fe_p = fes_p.GetFE(ftr->Elem1No);
               const FiniteElement *face_fe = c_fes.GetFaceElement(f);

               fes_p.GetElementVDofs(ftr->Elem1No, dofs1);
               sol_p.GetSubVector(dofs1, p1);
               c_fes.GetFaceVDofs(f, vdofs_xf);
               x.GetSubVector(vdofs_xf, xf);

               const int bdr_attr = mesh->GetBdrAttribute(f_2_b[f]);

               // linear
               for (size_t i = 0; i < boundary_constraint_pot_integs.size(); i++)
               {
                  if (boundary_constraint_pot_integs_marker[i]
                      && (*boundary_constraint_pot_integs_marker[i])[bdr_attr-1] == 0) { continue; }

                  boundary_constraint_pot_integs[i]->AssembleHDGFaceVector(type, *face_fe, *fe_p,
                                                                           *ftr, xf, p1, bf1);

                  bf += bf1;
               }

               // nonlinear
               for (size_t i = 0; i < boundary_constraint_pot_nonlin_integs.size(); i++)
               {
                  if (boundary_constraint_pot_nonlin_integs_marker[i]
                      && (*boundary_constraint_pot_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

                  boundary_constraint_pot_nonlin_integs[i]->AssembleHDGFaceVector(type, *face_fe,
                                                                                  *fe_p, *ftr, xf, p1, bf1);

                  bf += bf1;
               }
            }

            //face
            const FiniteElement *fe_utf = fes_ut.GetFaceElement(f);
            fbfi.AssembleElementMatrix2(*fe_utf, *fe_c, *ftr, Mf);

            // Mf is the *scalar* face mass -- MassIntegrator knows nothing of vdim
            // -- while bf and ut_f carry neq blocks. The mass is the same for every
            // field, so factor once and solve neq times against it. Before this the
            // solve was a single scalar one against an neq-times-too-long right-hand
            // side, which for one field is right and for more is a read past the
            // end of the factorisation.
            const int nd_utf = fe_utf->GetDof();
            const int nd_cf = fe_c->GetDof();
            Mfi.Factor(Mf);
            for (int e = 0; e < neq; e++)
            {
               bf_e.MakeRef(bf, e * nd_cf, nd_cf);
               ut_fe.MakeRef(ut_f, e * nd_utf, nd_utf);
               Mfi.Mult(bf_e, ut_fe);
            }
            if (ftr->Elem2No >= 0)
            {
               // the face term should be double integrated to account for both sides
               // so divide the values by two after inversion
               ut_f *= .5;
            }

            // Into the buffer through the raw host pointer, not into @a ut: the
            // entries are disjoint across faces but Vector::SetSubVector() is a
            // Write() on the whole GridFunction and that is not disjoint. The
            // scatter below is serial and identical to what this line used to be.
            {
               real_t *d = ut_f_data + f_offs[fi];
               for (int i = 0; i < ut_f.Size(); i++) { d[i] = ut_f(i); }
            }
         }
         catch (...) { trap.Capture(); }
      }
   }   // omp parallel
   trap.Rethrow();

   // The scatter, serial and in face order, which is what makes the whole
   // pass bit for bit the loop it replaced.
   {
      Array<int> vdofs_ut;
      Vector ut_f;
      for (int fi = 0; fi < NFL; fi++)
      {
         const int f = fl ? fl[fi] : fi;
         fes_ut.GetFaceVDofs(f, vdofs_ut);
         ut_f.MakeRef(ut_f_buf, f_offs[fi], f_offs[fi+1] - f_offs[fi]);
         ut.SetSubVector(vdofs_ut, ut_f);
      }
   }

   if (fes_ut.FEColl()->GetOrder() <= 1) { return; }

   //element interior

   const int dim = mesh->Dimension();
   const int nelem = fes.GetNE();
   // The elements whose interiors this call fills: every element, or
   // @a elem_list, indexed below by POSITION in that list.
   const int NEL = elem_list ? elem_list->Size() : nelem;
   const int *el_l = elem_list ? elem_list->HostRead() : nullptr;

   /* The same two jobs as the face pass's pre-pass: the per-element offsets
      into the interior buffer, and warming the element-to-dof tables. The
      interior count is a SCALAR one, so an element contributes neq blocks of
      it -- the same per-field split the solve below makes. */
   Array<int> e_offs(NEL + 1);
   {
      Array<int> warm;
      e_offs[0] = 0;
      for (int zi = 0; zi < NEL; zi++)
      {
         const int z = el_l ? el_l[zi] : zi;
         fes.GetElementVDofs(z, warm);
         fes_p.GetElementVDofs(z, warm);
         fes_ut.GetElementVDofs(z, warm);
         fes.GetFE(z);
         fes_p.GetFE(z);
         fes_ut.GetFE(z);
         e_offs[zi+1] = e_offs[zi] + neq * fes_ut.GetNumElementInteriorDofs(z);
      }
   }
   // Written by the face pass and read here from every thread, so the one
   // flag-mutating call is made serially, as for the three sources above.
   ut.HostRead();

   Vector ut_i_buf(e_offs[NEL]);
   real_t *ut_i_data = ut_i_buf.HostWrite();

   // The face pass's trap, empty again: its Rethrow() threw or found nothing.
#ifdef MFEM_USE_OPENMP
   #pragma omp parallel if (threaded)
#endif
   {
      VectorFEMassIntegrator Mut;
      Array<int> vdofs, dofs, vdofs_ut, vdofs_ut_b, vdofs_ut_i;
      DenseMatrix Mut_z, Mut_zi;
      DenseMatrix vshape_u, vshape_ut;
      // The flux law is stated per equation throughout: the potential it is
      // handed has neq entries and the flux and total flux neq*dim, the block of
      // equation e occupying [e*dim, (e+1)*dim). One field is the case neq == 1,
      // not the only case.
      Vector shape_u, shape_ut, shape_p;
      Vector u_q(neq * dim), ut_q(neq * dim), p_q(neq);
      Vector u_z, p_z, b_z, b_zi, ut_zb, ut_zi;
      Vector u_ze, u_qe, ut_qe, b_ze;
      DenseMatrixInverse Muti_zi;
      /// In place of the Mesh's shared element transformation; see the face pass.
      IsoparametricTransformation eltrans;

#ifdef MFEM_USE_OPENMP
      #pragma omp for schedule(static)
#endif
      for (int zi = 0; zi < NEL; zi++)
      {
         const int z = el_l ? el_l[zi] : zi;
         if (trap.Raised()) { continue; }
         try
         {
            const FiniteElement *fe_ut = fes_ut.GetFE(z);
            const FiniteElement *fe_u = fes.GetFE(z);
            const FiniteElement *fe_p = fes_p.GetFE(z);

            mesh->GetElementTransformation(z, &eltrans);
            ElementTransformation *Tr = &eltrans;

            fes.GetElementVDofs(z, vdofs);
            sol_u.GetSubVector(vdofs, u_z);

            fes_p.GetElementVDofs(z, dofs);
            sol_p.GetSubVector(dofs, p_z);

            fes_ut.GetElementVDofs(z, vdofs_ut);
            const int nvdofs = vdofs_ut.Size();
            // Every shape below is the SCALAR one -- the element's, not the vdof
            // list's. A shape matrix sized to the vdof count is not merely wasteful:
            // CalcVShape() writes GetDof() rows, so the rest is uninitialised and
            // the contraction that follows mixes fields together.
            const int nd_u = fe_u->GetDof();
            const int nd_p = fe_p->GetDof();
            const int nd_ut = fe_ut->GetDof();
            MFEM_ASSERT(nvdofs == nd_ut * neq, "unexpected total flux vdof count");

            //integrate rhs

            const bool u_is_vector = (fe_u->GetRangeType() == FiniteElement::VECTOR);
            if (u_is_vector)
            {
               vshape_u.SetSize(nd_u, dim);
            }
            else
            {
               shape_u.SetSize(nd_u);
            }
            // One scalar shape per potential dof; the equations share it, which is
            // why this is GetDof() and not the vdof count that fills p_z.
            shape_p.SetSize(nd_p);
            vshape_ut.SetSize(nd_ut, dim);
            shape_ut.SetSize(nd_ut);

            b_z.SetSize(nvdofs);
            b_z = 0.;

            const int order = Tr->OrderW()
                              + std::max(fe_u->GetOrder(), fe_p->GetOrder())
                              + fe_ut->GetOrder();
            const IntegrationRule *ir = &IntRules.Get(fe_ut->GetGeomType(), order);

            for (int i = 0; i < ir->GetNPoints(); i++)
            {
               const IntegrationPoint &ip = ir->IntPoint(i);

               Tr->SetIntPoint(&ip);

               if (u_is_vector)
               {
                  // An H(div) flux carries the vector in the element, so vdim ==
                  // neq and field e is one scalar component: its coefficients are
                  // nd_u apart and share the one vector shape.
                  fe_u->CalcVShape(*Tr, vshape_u);
                  for (int e = 0; e < neq; e++)
                  {
                     u_ze.MakeRef(u_z, e * nd_u, nd_u);
                     u_qe.MakeRef(u_q, e * dim, dim);
                     vshape_u.MultTranspose(u_ze, u_qe);
                  }
               }
               else
               {
                  // A scalar-range flux carries it in vdim, so vdim == neq*dim and
                  // component e*dim+d is field e's d-th. One reshape covers every
                  // field at once, and at neq == 1 it is the reshape that was here.
                  fe_u->CalcPhysShape(*Tr, shape_u);
                  // A reshape rather than an alias, and inert for the reason the
                  // note above gives: nothing takes a MakeRef out of it and
                  // DenseMatrix's products are host-only, so this wrap is never
                  // registered. Measured -- restoring the raw Vector wrap here
                  // keeps the debug-device case green while restoring the one the
                  // elimination aliases out of fails it. Anything added here that
                  // aliases or reaches a device class makes it live.
                  DenseMatrix u_zm(u_z.GetData(), nd_u, neq * dim);
                  u_zm.MultTranspose(shape_u, u_q);
               }

               fe_p->CalcShape(ip, shape_p);
               // p_z holds the element's potential vdofs, equation-major under
               // byNODES, so this reshape gives one value per equation.
               const DenseMatrix p_zm(p_z.GetData(), nd_p, neq);
               p_zm.MultTranspose(shape_p, p_q);

               ut_fx(*Tr, u_q, p_q, ut_q);

               fe_ut->CalcVShape(*Tr, vshape_ut);

               const real_t w = ip.weight * Tr->Weight();
               for (int e = 0; e < neq; e++)
               {
                  ut_qe.MakeRef(ut_q, e * dim, dim);
                  vshape_ut.Mult(ut_qe, shape_ut);
                  b_ze.MakeRef(b_z, e * nd_ut, nd_ut);
                  b_ze.Add(w, shape_ut);
               }
            }

            //assemble mass matrix

            Mut.AssembleElementMatrix(*fe_ut, *Tr, Mut_z);

            //eliminate boundary rows

            // GetNumElementInteriorDofs() is a SCALAR count, so the interior dofs
            // are the tail of each FIELD's block of the vdof list, not the tail of
            // the list. Taking them as `nvdofs - nidofs` and slicing from the front
            // is right when there is one field and wrong for every other -- it puts
            // most of field 0 in the "boundary" set and reads field neq-1's block as
            // the interior. Both the elimination and the solve are therefore per
            // field, against the one scalar mass, which is the same for all of them.
            const int nidofs = fes_ut.GetNumElementInteriorDofs(z);
            const int nbdofs = nd_ut - nidofs;

            Mut_zi.CopyMN(Mut_z, nidofs, nidofs, nbdofs, nbdofs);
            Muti_zi.Factor(Mut_zi);

            for (int e = 0; e < neq; e++)
            {
               vdofs_ut_b.MakeRef(vdofs_ut.GetMemory(), e * nd_ut, nbdofs);
               ut.GetSubVector(vdofs_ut_b, ut_zb);

               b_ze.MakeRef(b_z, e * nd_ut, nd_ut);
               for (int j = 0; j < nbdofs; j++)
               {
                  for (int i = 0; i < nidofs; i++)
                  {
                     b_ze(i+nbdofs) -= Mut_z(i+nbdofs,j) * ut_zb(j);
                  }
               }

               //solve for the interior dofs

               ut_zi.SetSize(Mut_zi.Width());
               b_zi.MakeRef(b_z, e * nd_ut + nbdofs, nidofs);
               Muti_zi.Mult(b_zi, ut_zi);

               // Into the buffer, for the face pass's reason. Field e's block sits
               // at e * nidofs within the element's slice, which is the order the
               // scatter below reads them back in.
               {
                  real_t *d = ut_i_data + e_offs[zi] + e * nidofs;
                  for (int i = 0; i < nidofs; i++) { d[i] = ut_zi(i); }
               }
            }
         }
         catch (...) { trap.Capture(); }
      }
   }   // omp parallel
   trap.Rethrow();

   // The scatter, serial and in element order.
   {
      Array<int> vdofs_ut, vdofs_ut_i;
      Vector ut_zi;
      for (int zi = 0; zi < NEL; zi++)
      {
         const int z = el_l ? el_l[zi] : zi;
         const int nidofs = fes_ut.GetNumElementInteriorDofs(z);
         if (nidofs == 0) { continue; }
         const int nd_ut = fes_ut.GetFE(z)->GetDof();
         const int nbdofs = nd_ut - nidofs;
         fes_ut.GetElementVDofs(z, vdofs_ut);
         for (int e = 0; e < neq; e++)
         {
            vdofs_ut_i.MakeRef(vdofs_ut.GetMemory(), e * nd_ut + nbdofs, nidofs);
            ut_zi.MakeRef(ut_i_buf, e_offs[zi] + e * nidofs, nidofs);
            ut.SetSubVector(vdofs_ut_i, ut_zi);
         }
      }
   }
}

/** @brief The value of @a v at a SIGNED index, MFEM's convention for a dof
    whose orientation is reversed: `-1 - j` stands for `-v[j]`. */
MFEM_HOST_DEVICE inline real_t HDGSignedAt(const real_t *v, int j)
{
   return (j >= 0) ? v[j] : -v[-1 - j];
}

/// Store @a a into @a v at a SIGNED index; see HDGSignedAt().
MFEM_HOST_DEVICE inline void HDGSignedSet(real_t *v, int j, real_t a)
{
   if (j >= 0) { v[j] = a; }
   else { v[-1 - j] = -a; }
}

/** @brief Solve the (@a n x @a n) column-major system in @a A (leading
    dimension @a lda) for @a b in place, by Gaussian elimination with partial
    pivoting. @a A is overwritten. For the small per-element blocks a kernel
    thread owns, where a batched call would cost a gather and a scatter. */
MFEM_HOST_DEVICE inline void HDGSmallSolve(real_t *A, int lda, real_t *b, int n)
{
   for (int k = 0; k < n; k++)
   {
      int p = k;
      real_t m = fabs(A[k + lda * k]);
      for (int i = k + 1; i < n; i++)
      {
         const real_t a = fabs(A[i + lda * k]);
         if (a > m) { m = a; p = i; }
      }
      if (p != k)
      {
         for (int j = 0; j < n; j++)
         {
            const real_t t = A[k + lda * j];
            A[k + lda * j] = A[p + lda * j];
            A[p + lda * j] = t;
         }
         const real_t t = b[k]; b[k] = b[p]; b[p] = t;
      }
      const real_t piv = A[k + lda * k];
      for (int i = k + 1; i < n; i++)
      {
         const real_t l = A[i + lda * k] / piv;
         if (l == 0.0) { continue; }
         for (int j = k + 1; j < n; j++) { A[i + lda * j] -= l * A[k + lda * j]; }
         b[i] -= l * b[k];
      }
   }
   for (int k = n - 1; k >= 0; k--)
   {
      real_t s = b[k];
      for (int j = k + 1; j < n; j++) { s -= A[k + lda * j] * b[j]; }
      b[k] = s / A[k + lda * k];
   }
}

/** @brief The face pass of MixedSystemHybridization::ReconstructTotalFluxBatched():
    every face's right-hand side, its face-mass solve and the store into the
    total flux. One thread per face, and no two write the same dof.

    A free function and not a member, for the nvcc reason on
    TransposeBlocksScaled(). */
void HDGTotalFluxFaces(int NF, int NR, int NP, int TRD,
                       const Array<int> &el1, const Array<int> &el2,
                       const Array<int> &ct_off, const Array<int> &b_idx,
                       const Array<int> &pi_idx, const Array<int> &pb_idx,
                       int nbi,
                       const Array<int> &u_vd, const Array<int> &p_vd,
                       const Array<int> &x_vd, const Array<int> &ut_vd,
                       const Vector &Ct, const Vector &Cb,
                       const Vector &Pi, const Vector &Pb,
                       const Vector &Minv,
                       const Vector &sol_u, const Vector &sol_p,
                       const Vector &x, Vector &bf_buf, Vector &ut,
                       const Vector *Yf)
{
   // The live constraint's trace rows per face, from the caller's seam
   // (ReconstructTotalFluxLiveBatched()); null on the bilinear route.
   const real_t *d_Y = Yf ? Yf->Read() : nullptr;
   const int *d_el1 = el1.Read(), *d_el2 = el2.Read();
   const int *d_ct = ct_off.Read(), *d_bi = b_idx.Read();
   const int *d_pi = pi_idx.Read(), *d_pb = pb_idx.Read();
   const int *d_uvd = u_vd.Read(), *d_pvd = p_vd.Read();
   const int *d_xvd = x_vd.Read(), *d_utvd = ut_vd.Read();
   const real_t *d_Ct = Ct.Read(), *d_Cb = Cb.Read();
   const real_t *d_Pi = Pi.Read(), *d_Pb = Pb.Read();
   const real_t *d_Mi = Minv.Read();
   const real_t *d_u = sol_u.Read(), *d_p = sol_p.Read(), *d_x = x.Read();
   real_t *d_bf = bf_buf.Write();
   // Every dof of @a ut this pass is responsible for is written below, so
   // nothing is uploaded; the interior ones are the element pass's.
   real_t *d_ut = ut.Write();
   const int nr = NR, np = NP, trd = TRD, nb = nbi, nf = NF;
   const int N = NP + TRD;

   mfem::forall(NF, [=] MFEM_HOST_DEVICE (int f)
   {
      real_t *bf = d_bf + trd * f;
      const int e1 = d_el1[f], e2 = d_el2[f];
      const int *xv = d_xvd + trd * f;

      // The flux constraint: the stored blocks on an interior face, side 2
      // subtracted for the opposite normal; a block assembled here on a
      // boundary face, where nothing is stored.
      for (int j = 0; j < trd; j++)
      {
         real_t s = 0.0;
         if (e2 >= 0)
         {
            const real_t *C1 = d_Ct + d_ct[f];
            for (int i = 0; i < nr; i++)
            {
               s += C1[i + nr * j] * HDGSignedAt(d_u, d_uvd[nr * e1 + i]);
            }
         }
         else
         {
            const real_t *C1 = d_Cb + nr * trd * d_bi[f];
            for (int i = 0; i < nr; i++)
            {
               s += C1[i + nr * j] * HDGSignedAt(d_u, d_uvd[nr * e1 + i]);
            }
         }
         bf[j] = s;
      }
      if (e2 >= 0)
      {
         const real_t *C2 = d_Ct + d_ct[f] + nr * trd;
         for (int j = 0; j < trd; j++)
         {
            real_t s = 0.0;
            for (int i = 0; i < nr; i++)
            {
               s += C2[i + nr * j] * HDGSignedAt(d_u, d_uvd[nr * e2 + i]);
            }
            bf[j] -= s;
         }
      }

      // The potential constraint's trace rows, G p + H x, one side at a time.
      auto add_side = [&](const real_t *B, int el, real_t sgn)
      {
         for (int j = 0; j < trd; j++)
         {
            real_t s = 0.0;
            for (int i = 0; i < np; i++)
            {
               s += B[(np + j) + N * i] * HDGSignedAt(d_p, d_pvd[np * el + i]);
            }
            for (int l = 0; l < trd; l++)
            {
               s += B[(np + j) + N * (np + l)] * HDGSignedAt(d_x, xv[l]);
            }
            bf[j] += sgn * s;
         }
      };
      if (e2 >= 0 && d_pi[f] >= 0)
      {
         // Two items per interior face, side 1 then side 2.
         const real_t *B1 = d_Pi + 2 * N * N * d_pi[f];
         add_side(B1, e1, 1.0);
         add_side(B1 + N * N, e2, -1.0);
      }
      for (int k = 0; k < nb; k++)
      {
         const int idx = d_pb[nf * k + f];
         if (idx >= 0) { add_side(d_Pb + N * N * idx, e1, 1.0); }
      }
      if (d_Y)
      {
         for (int j = 0; j < trd; j++) { bf[j] += d_Y[trd * f + j]; }
      }

      // The face mass solve, against the one inverse every face shares; and
      // the halving of an interior face, which both sides integrated.
      const real_t half = (e2 >= 0) ? 0.5 : 1.0;
      const int *uv = d_utvd + trd * f;
      for (int i = 0; i < trd; i++)
      {
         real_t s = 0.0;
         for (int j = 0; j < trd; j++) { s += d_Mi[i + trd * j] * bf[j]; }
         HDGSignedSet(d_ut, uv[i], half * s);
      }
   });
}

/** @brief The element pass of MixedSystemHybridization::ReconstructTotalFluxBatched():
    each element's interior total-flux dofs, from the flux at its quadrature
    points and the face dofs the face pass wrote. One thread per element. */
void HDGTotalFluxElements(int NE, int ND, int dim, int NDUT, int nid,
                          int NQB, int NQM,
                          const Vector &wb, const Vector &wm,
                          const Vector &su, const Vector &vb, const Vector &vm,
                          const Vector &Jb, const Vector &detb,
                          const Vector &Jm, const Vector &detm,
                          const Array<int> &u_vd, const Array<int> &ut_evd,
                          const Vector &sol_u, Vector &scratch, Vector &ut)
{
   const int nd = ND, sdim = dim, ndut = NDUT, ni = nid, nb = NDUT - nid;
   const int nqb = NQB, nqm = NQM, nr = ND * dim;
   const real_t *d_wb = wb.Read(), *d_wm = wm.Read();
   const auto d_su = Reshape(su.Read(), NQB, ND);
   const auto d_vb = Reshape(vb.Read(), NQB, NDUT, dim);
   const auto d_vm = Reshape(vm.Read(), NQM, NDUT, dim);
   const auto d_Jb = Reshape(Jb.Read(), NQB, dim, dim, NE);
   const auto d_db = Reshape(detb.Read(), NQB, NE);
   const auto d_Jm = Reshape(Jm.Read(), NQM, dim, dim, NE);
   const auto d_dm = Reshape(detm.Read(), NQM, NE);
   const int *d_uvd = u_vd.Read(), *d_utvd = ut_evd.Read();
   const real_t *d_u = sol_u.Read();
   real_t *d_s = scratch.Write();
   real_t *d_ut = ut.ReadWrite();
   const int ssz = NDUT * NDUT + NDUT;

   // The mass, VectorFEMassIntegrator's, ONE THREAD PER ENTRY at its own
   // rule: Piola-mapped RT shapes, v = J v_ref / det J, as CalcVShape(Tr)
   // gives them, and the lower triangle's association -- entry (a, c), a >= c,
   // accumulated and mirrored -- so each entry is the integrator's number.
   // One thread per element doing the whole block from global memory was
   // 416 ms a call on meq's mesh (103k triangles, RT_2), nsys.
   mfem::forall(NE * ndut * ndut, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int r = idx % ndut, cl = (idx / ndut) % ndut;
      const int z = idx / (ndut * ndut);
      const int a = (r >= cl) ? r : cl, c = (r >= cl) ? cl : r;
      real_t sum = 0.0;
      for (int q = 0; q < nqm; q++)
      {
         const real_t det = d_dm(q, z);
         const real_t w = d_wm[q] * det;
         real_t s = 0.0;
         for (int d = 0; d < sdim; d++)
         {
            real_t va = 0.0, vc = 0.0;
            for (int k = 0; k < sdim; k++)
            {
               va += d_Jm(q, d, k, z) * d_vm(q, a, k);
               vc += d_Jm(q, d, k, z) * d_vm(q, c, k);
            }
            s += (va / det) * (vc / det);
         }
         sum += w * s;
      }
      d_s[ssz * z + r + ndut * cl] = sum;
   });

   // The right-hand side, (u_h, v) at the flux rule, one thread per entry.
   mfem::forall(NE * ndut, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int a = idx % ndut, z = idx / ndut;
      const int *uv = d_uvd + nr * z;
      real_t sum = 0.0;
      for (int q = 0; q < nqb; q++)
      {
         const real_t det = d_db(q, z);
         const real_t w = d_wb[q] * det;
         real_t s = 0.0;
         for (int d = 0; d < sdim; d++)
         {
            real_t uq = 0.0;
            for (int i = 0; i < nd; i++)
            {
               uq += d_su(q, i) * HDGSignedAt(d_u, uv[i + nd * d]);
            }
            real_t v = 0.0;
            for (int k = 0; k < sdim; k++) { v += d_Jb(q, d, k, z) * d_vb(q, a, k); }
            s += (v / det) * uq;
         }
         sum += w * s;
      }
      d_s[ssz * z + ndut * ndut + a] = sum;
   });

   // Eliminate the face dofs, which the face pass fixed, and solve for the
   // interior ones -- the tail of the element's dof list. One thread per
   // element; the block is a handful of rows.
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int z)
   {
      real_t *M = d_s + ssz * z;
      real_t *b = M + ndut * ndut;
      const int *tv = d_utvd + ndut * z;
      for (int i = 0; i < ni; i++)
      {
         real_t s = b[nb + i];
         for (int j = 0; j < nb; j++)
         {
            s -= M[(nb + i) + ndut * j] * HDGSignedAt(d_ut, tv[j]);
         }
         b[nb + i] = s;
      }
      HDGSmallSolve(M + nb + ndut * nb, ndut, b + nb, ni);
      for (int i = 0; i < ni; i++) { HDGSignedSet(d_ut, tv[nb + i], b[nb + i]); }
   });
}

bool MixedSystemHybridization::CanBatchReconstructTotalFlux(
   const FiniteElementSpace &fes_ut) const
{
   if (asm_mode != AssemblyMode::Batched) { return false; }
#ifdef MFEM_USE_MPI
   // Serial only. A shared face reads the neighbour's flux and potential
   // through FaceNbrData, which this route does not gather.
   if (pfes || pfes_p || c_pfes) { return false; }
#endif
   if (c_nlfi_p || !boundary_constraint_pot_nonlin_integs.empty())
   { return false; }
   if (!HDGNormalTraceJumpCanBatch(c_fes, fes, c_bfi.get())) { return false; }

   Array<BilinearFormIntegrator*> integs;
   PotFaceConstraintIntegrators(integs);
   if (integs.Size() && !HDGFaceSideCanBatch(c_fes, fes_p, integs))
   { return false; }
   for (BilinearFormIntegrator *b : boundary_constraint_pot_integs)
   {
      Array<BilinearFormIntegrator*> one;
      one.Append(b);
      if (!HDGFaceSideCanBatch(c_fes, fes_p, one)) { return false; }
   }

   return TotalFluxSpacesCanBatch(fes_ut);
}

bool MixedSystemHybridization::TotalFluxSpacesCanBatch(
   const FiniteElementSpace &fes_ut) const
{
   // The stored C has a row per hat dof only when none is essential; the
   // host route multiplies it by the whole element vector either way.
   if (Af_f_offsets.Size() == 0 || Af_f_offsets.Last() != hat_offsets.Last())
   { return false; }

   if (fes_ut.GetMesh() != fes.GetMesh() || fes_ut.GetVDim() != 1)
   { return false; }
   if (!dynamic_cast<const RT_FECollection*>(fes_ut.FEColl())) { return false; }
   if (fes_ut.IsVariableOrder()) { return false; }
   const Mesh &mesh = *fes.GetMesh();
   if (mesh.GetNumFaces() == 0) { return false; }
   if (fes_ut.GetFaceElement(0)->GetDof() != c_fes.GetFaceElement(0)->GetDof()
       || fes_ut.GetFaceElement(0)->GetMapType() != FiniteElement::INTEGRAL)
   { return false; }
   {
      // A DofTransformation -- 3-D RT on tetrahedra at higher order -- would
      // have to be applied to the shapes; refused rather than carried.
      Array<int> vd;
      DofTransformation dt;
      fes_ut.GetElementVDofs(0, vd, dt);
      if (!dt.IsIdentity()) { return false; }
   }
   return true;
}

/** @brief @a parts laid end to end in @a out, which is already their total
    size: one kernel per part, run where the parts are. A free function for
    the nvcc reason on TransposeBlocksScaled(). */
void HDGConcatBlocks(const std::vector<Vector> &parts, Vector &out)
{
   int total = 0;
   for (const Vector &v : parts) { total += v.Size(); }
   MFEM_VERIFY(out.Size() == total, "the parts' total is " << total
               << ", not " << out.Size());
   if (total == 0) { return; }
   real_t *d_out = out.Write();
   int off = 0;
   for (const Vector &v : parts)
   {
      const int n = v.Size();
      if (n == 0) { continue; }
      const real_t *d_v = v.Read();
      real_t *d_o = d_out + off;
      mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) { d_o[i] = d_v[i]; });
      off += n;
   }
}

bool MixedSystemHybridization::ReconstructTotalFluxBatched(
   const BlockVector &sol,
   const Vector &x,
   GridFunction &ut) const
{
   if (!CanBatchReconstructTotalFlux(*ut.FESpace())) { return false; }
   TotalFluxBatchedCore(sol.GetBlock(0), sol.GetBlock(1), x, ut, nullptr);
   return true;
}

bool MixedSystemHybridization::CanBatchReconstructTotalFluxLive(
   const FiniteElementSpace &fes_ut) const
{
   if (asm_mode != AssemblyMode::Batched) { return false; }
#ifdef MFEM_USE_MPI
   if (pfes || pfes_p || c_pfes) { return false; }
#endif
   if (!c_nlfi_p) { return false; }
   // The live constraint alone: a linear one beside it would have to be
   // contracted too, and the seam refuses that pairing anyway.
   if (c_bfi_p || !boundary_constraint_pot_integs.empty()) { return false; }
   if (!CanBatchFaceStabilization()) { return false; }
   if (!HDGNormalTraceJumpCanBatch(c_fes, fes, c_bfi.get())) { return false; }
   if (!TotalFluxSpacesCanBatch(fes_ut)) { return false; }
   // The seam's trace rows are in each pair's el_c_dofs order and the face
   // pass's in the face's own; the load below assumes they are one order.
   const ResidualCache &rc = *res_cache;
   const ResidualCache::FaceTables &t = rc.fs;
   const int TRD = c_fes.GetFaceElement(0)->GetDof();
   if (rc.nc != TRD) { return false; }
   const int T = rc.nf * rc.nc;
   const int *pe = t.el.HostRead(), *pf = t.face.HostRead();
   const int *pa = t.active.HostRead();
   const int *pc = el_c_dofs.HostRead();
   Array<int> vd;
   for (int p = 0; p < t.el.Size(); p++)
   {
      if (!pa[p]) { continue; }
      const int e = pe[p], lf = p - rc.nf * e;
      c_fes.GetFaceVDofs(pf[p], vd);
      if (vd.Size() != rc.nc) { return false; }
      for (int j = 0; j < rc.nc; j++)
      {
         if (pc[T * e + rc.nc * lf + j] != vd[j]) { return false; }
      }
   }
   return true;
}

bool MixedSystemHybridization::ReconstructTotalFluxLiveBatched(
   const Vector &sol_u, GridFunction &ut, const Vector *du, const Vector *duh,
   const Vector *dtau) const
{
   if (!CanBatchReconstructTotalFluxLive(*ut.FESpace())) { return false; }
   const ResidualCache &rc = *res_cache;
   const ResidualCache::FaceTables &t = rc.fs;
   Mesh &mesh = *fes.GetMesh();
   const int NF = mesh.GetNumFaces();
   // Each face's pairs by side, from the table's own lists.
   Array<int> fpair(2 * NF);
   fpair = -1;
   {
      const int *pe = t.el.HostRead(), *pf = t.face.HostRead();
      const int *pa = t.active.HostRead();
      for (int p = 0; p < t.el.Size(); p++)
      {
         if (!pa[p]) { continue; }
         int e1, e2;
         mesh.GetFaceElements(pf[p], &e1, &e2);
         fpair[2 * pf[p] + ((pe[p] == e1) ? 0 : 1)] = p;
      }
   }
   Vector Yf(NF * rc.nc);
   Yf.UseDevice(true);
   HDGLiveTotalFluxLoad(NF, t.nq, rc.nc, fpair, t.facew, t.s, t.u, t.uhat,
                        du, duh, dtau, t.str, Yf);
   Vector none;
   TotalFluxBatchedCore(sol_u, none, none, ut, &Yf);
   return true;
}

void MixedSystemHybridization::TotalFluxBatchedCore(const Vector &sol_u,
                                                    const Vector &sol_p,
                                                    const Vector &x,
                                                    GridFunction &ut,
                                                    const Vector *Yf) const
{
   const FiniteElementSpace &fes_ut = *ut.FESpace();
   Mesh &mesh = *fes.GetMesh();
   const int NF = mesh.GetNumFaces(), NE = mesh.GetNE();
   const int dim = mesh.Dimension();

   const int ND = fes.GetFE(0)->GetDof(), NR = ND * dim;
   const int NP = fes_p.GetFE(0)->GetDof();
   const int TRD = c_fes.GetFaceElement(0)->GetDof();

   // ---- The index maps, on the host, once per call. --------------------
   Array<int> u_vd(NE * NR), p_vd(NE * NP), vd;
   for (int z = 0; z < NE; z++)
   {
      fes.GetElementVDofs(z, vd);
      for (int i = 0; i < NR; i++) { u_vd[NR * z + i] = vd[i]; }
      fes_p.GetElementVDofs(z, vd);
      for (int i = 0; i < NP; i++) { p_vd[NP * z + i] = vd[i]; }
   }
   Array<int> el1(NF), el2(NF), ct_off(NF), x_vd(NF * TRD), ut_vd(NF * TRD);
   Array<int> b_idx(NF), pi_idx(NF);
   Array<int> bface, iface2, iside2;
   Array<BilinearFormIntegrator*> integs;
   PotFaceConstraintIntegrators(integs);
   for (int f = 0; f < NF; f++)
   {
      int e1, e2;
      mesh.GetFaceElements(f, &e1, &e2);
      el1[f] = e1;
      el2[f] = e2;
      ct_off[f] = Ct_offsets[f];
      c_fes.GetFaceVDofs(f, vd);
      for (int j = 0; j < TRD; j++) { x_vd[TRD * f + j] = vd[j]; }
      fes_ut.GetFaceVDofs(f, vd);
      for (int j = 0; j < TRD; j++) { ut_vd[TRD * f + j] = vd[j]; }
      b_idx[f] = -1;
      pi_idx[f] = -1;
      if (e2 < 0) { b_idx[f] = bface.Size(); bface.Append(f); }
      else if (integs.Size())
      {
         pi_idx[f] = iface2.Size() / 2;
         iface2.Append(f); iside2.Append(0);
         iface2.Append(f); iside2.Append(1);
      }
   }

   // ---- The blocks, in kernels. ----------------------------------------
   // C on the boundary faces, which ConstructC() stores nothing for: the
   // host route applies the constraint integrator there itself.
   Vector Cb;
   {
      Array<int> bside(bface.Size());
      bside = 0;
      HDGNormalTraceJumpBatched(c_fes, fes, *c_bfi, bface, bside, Cb);
   }
   // The potential constraint, one side at a time.
   Vector Pi;
   if (integs.Size())
   {
      HDGFaceSideBatched(c_fes, fes_p, integs, iface2, iside2, Pi);
   }
   // The boundary constraint integrators, each on the faces its marker takes.
   const int nbi = (int)boundary_constraint_pot_integs.size();
   Array<int> pb_idx(std::max(nbi, 1) * NF);
   pb_idx = -1;
   Vector Pb;
   if (nbi > 0)
   {
      const Array<int> f_2_b = mesh.GetFaceToBdrElMap();
      std::vector<Vector> parts(nbi);
      int total = 0;
      for (int k = 0; k < nbi; k++)
      {
         Array<int> fl, sl;
         const Array<int> *m = boundary_constraint_pot_integs_marker[k];
         for (int f : bface)
         {
            if (f_2_b[f] < 0) { continue; }
            const int attr = mesh.GetBdrAttribute(f_2_b[f]);
            if (m && (*m)[attr - 1] == 0) { continue; }
            pb_idx[NF * k + f] = total + fl.Size();
            fl.Append(f);
            sl.Append(0);
         }
         Array<BilinearFormIntegrator*> one;
         one.Append(boundary_constraint_pot_integs[k]);
         HDGFaceSideBatched(c_fes, fes_p, one, fl, sl, parts[k]);
         total += fl.Size();
      }
      // Concatenated on the host: the boundary faces are few, and a device
      // copy into an alias of Pb would need its flags carried back by hand.
      const int N = NP + TRD;
      Pb.SetSize(N * N * total);
      Pb.UseDevice(true);
      // Concatenated where the parts are -- on the device when
      // HDGFaceSideBatched() put them there -- and not through a download,
      // a host copy and an upload (device-route audit, 2026-11-20).
      HDGConcatBlocks(parts, Pb);
   }

   // The face mass. MassIntegrator between the total flux's INTEGRAL-mapped
   // face element and the trace's VALUE-mapped one, and the transformation
   // weight cancels between the map and the measure, so every face of one
   // geometry has the same matrix up to round-off. Inverted once.
   Vector Minv(TRD * TRD);
   {
      DenseMatrix Mf, Mi;
      MassIntegrator fbfi;
      FaceElementTransformations *ftr = mesh.GetFaceElementTransformations(0);
      fbfi.AssembleElementMatrix2(*fes_ut.GetFaceElement(0),
                                  *c_fes.GetFaceElement(0), *ftr, Mf);
      DenseMatrixInverse inv(Mf);
      inv.GetInverseMatrix(Mi);
      Minv.UseDevice(true);
      real_t *pm = Minv.HostWrite();
      for (int j = 0; j < TRD; j++)
         for (int i = 0; i < TRD; i++) { pm[i + TRD * j] = Mi(i, j); }
   }

   Vector bf_buf(NF * TRD);
   bf_buf.UseDevice(true);
   HDGTotalFluxFaces(NF, NR, NP, TRD, el1, el2, ct_off, b_idx, pi_idx, pb_idx,
                     nbi, u_vd, p_vd, x_vd, ut_vd, Ct_data, Cb, Pi, Pb, Minv,
                     sol_u, sol_p, x, bf_buf, ut, Yf);
   // C was read on the device, and every host loop that reads it indexes it
   // raw (GetCtFaceMatrix()); under Device("debug") a device read re-protects
   // the host pages even though the host copy stays valid, so the next host
   // reader -- the per-element reconstruction, ReduceRHS() -- would fault.
   // Free under CUDA: nothing is copied. The rule every kernel reading C
   // keeps; see SyncLocalBlocksToHost().
   Ct_data.HostRead();

   if (fes_ut.FEColl()->GetOrder() <= 1) { return; }

   // ---- The element interior. ------------------------------------------
   const FiniteElement &fe_u = *fes.GetFE(0);
   const FiniteElement &fe_p = *fes_p.GetFE(0);
   const FiniteElement &fe_ut = *fes_ut.GetFE(0);
   const int NDUT = fe_ut.GetDof();
   const int nid = fes_ut.GetNumElementInteriorDofs(0);
   const int orderw = mesh.GetElementTransformation(0)->OrderW();
   const IntegrationRule &irb = IntRules.Get(
                                   fe_ut.GetGeomType(),
                                   orderw + std::max(fe_u.GetOrder(), fe_p.GetOrder()) + fe_ut.GetOrder());
   const IntegrationRule &irm = IntRules.Get(fe_ut.GetGeomType(),
                                             orderw + 2 * fe_ut.GetOrder());
   const int NQB = irb.GetNPoints(), NQM = irm.GetNPoints();

   Vector wb(NQB), wm(NQM), su, vb(NQB * NDUT * dim), vm(NQM * NDUT * dim);
   for (Vector *v : {&wb, &wm, &vb, &vm}) { v->UseDevice(true); }
   // The flux shapes on the device (HDGRuleShapes()). The total flux space's
   // VECTOR shapes (an H(div) element) are not among what HDGDeviceShapes()
   // builds and stay a host reference table.
   HDGRuleShapes(fe_u, irb, &su);
   {
      real_t *pwb = wb.HostWrite(), *pwm = wm.HostWrite();
      real_t *pvb = vb.HostWrite(), *pvm = vm.HostWrite();
      DenseMatrix v(NDUT, dim);
      for (int q = 0; q < NQB; q++)
      {
         const IntegrationPoint &ip = irb.IntPoint(q);
         pwb[q] = ip.weight;
         fe_ut.CalcVShape(ip, v);
         for (int d = 0; d < dim; d++)
            for (int a = 0; a < NDUT; a++) { pvb[q + NQB * (a + NDUT * d)] = v(a, d); }
      }
      for (int q = 0; q < NQM; q++)
      {
         const IntegrationPoint &ip = irm.IntPoint(q);
         pwm[q] = ip.weight;
         fe_ut.CalcVShape(ip, v);
         for (int d = 0; d < dim; d++)
            for (int a = 0; a < NDUT; a++) { pvm[q + NQM * (a + NDUT * d)] = v(a, d); }
      }
   }
   // Not Mesh::GetGeometricFactors(), which would add nodes to a mesh
   // without them; see HDGElementGeometry.
   const int gflags = GeometricFactors::JACOBIANS
                      | GeometricFactors::DETERMINANTS;
   const HDGElementGeometry gb(mesh, irb, gflags);
   const HDGElementGeometry gm(mesh, irm, gflags);

   Array<int> ut_evd(NE * NDUT);
   for (int z = 0; z < NE; z++)
   {
      fes_ut.GetElementVDofs(z, vd);
      for (int a = 0; a < NDUT; a++) { ut_evd[NDUT * z + a] = vd[a]; }
   }
   Vector scratch(NE * (NDUT * NDUT + NDUT));
   scratch.UseDevice(true);
   HDGTotalFluxElements(NE, ND, dim, NDUT, nid, NQB, NQM, wb, wm, su, vb, vm,
                        gb.J(), gb.DetJ(), gm.J(), gm.DetJ(), u_vd, ut_evd, sol_u,
                        scratch, ut);
}

void MixedSystemHybridization::Reset()
{
   Hybridization::Reset();
   bfin = false;
   div_assembled = false;
   He.reset();
   pHe.Clear();
   Grad.reset();
   pGrad.Clear();

   // Connectivity only, so a Reset() that keeps the mesh and the trace space
   // keeps it valid -- but Reset() is also what a caller runs before
   // reconfiguring, and SetTraceOrders()-style changes to the trace space
   // would invalidate every offset in it. Dropped, and rebuilt lazily on the
   // next ComputeH(); it costs one host pass over the elements.
   trace_h_map.reset();
   npc_map.reset();
   // The face blocks it holds are re-assembled by whatever follows a Reset().
   res_cache.reset();
   cond_cache.reset();

   // Refilled by the next Finalize(), and dropped here rather than left
   // stale: a Reset() is what a caller runs before reconfiguring, and a
   // backup of a constraint that is no longer installed would be added to
   // every gradient.
   E_lin_data.SetSize(0);
   G_lin_data.SetSize(0);
   H_lin_data.SetSize(0);

   // Where the next assembly will write them, as in Init().
   const bool zero_dev = ZeroBlocksOnDevice();
   const bool zero_thr = ThreadHostLoops();
   A_empty = true;
   HDGZeroBlocks(Af_data, zero_dev, zero_thr);
   HDGZeroBlocks(Bf_data, zero_dev, zero_thr);
   if (Df_data.Size())
   {
      HDGZeroBlocks(Df_data, zero_dev, zero_thr);
      D_empty = true;
   }
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   HDGZeroBlocks(Ae_data, zero_dev, zero_thr);
   HDGZeroBlocks(Be_data, zero_dev, zero_thr);
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
}

/** @brief `y[rows[k]] = x[rows[k]]` for every k, as one kernel: the unit rows
    of an operator that is applied rather than assembled. A free function for
    the nvcc reason on TransposeBlocksScaled(). */
void HDGCopyRows(const Array<int> &rows, const Vector &x, Vector &y)
{
   if (rows.Size() == 0) { return; }
   const auto d_r = rows.Read();
   const auto d_x = x.Read();
   auto d_y = y.ReadWrite();
   mfem::forall(rows.Size(), [=] MFEM_HOST_DEVICE (int k)
   {
      d_y[d_r[k]] = d_x[d_r[k]];
   });
}

/// The same for the rows @a marker flags nonzero, @a marker being y's size.
void HDGCopyMarkedRows(const Array<int> &marker, const Vector &x, Vector &y)
{
   if (marker.Size() == 0) { return; }
   const auto d_m = marker.Read();
   const auto d_x = x.Read();
   auto d_y = y.ReadWrite();
   mfem::forall(marker.Size(), [=] MFEM_HOST_DEVICE (int i)
   {
      if (d_m[i]) { d_y[i] = d_x[i]; }
   });
}

void MixedSystemHybridization::Gradient::Mult(const Vector &x, Vector &y) const
{
   //note that rhs is not used, it is only a dummy
   // ParMultNL(), for the reason on MixedSystemHybridization::Mult().
   dh.ParMultNL(MultNlMode::GradMult, dh.mixed_system_rhs, x, y);

   // The unit row the assembled mode gets from EliminateRow(DIAG_ONE). Without
   // it these rows come back as whatever the Schur complement makes of them
   // and the two modes are different operators -- and this one is singular
   // against a residual that is zero there.
   //
   // **A kernel and not `y(dof) = x(dof)`**, and that is a defect fixed rather
   // than a style choice. Vector::operator() is a raw host access, which is
   // right only while the Krylov vectors live on the host -- and they did,
   // only because NPCReduce() used to hand its right-hand side back host-valid.
   // With the traversal on the device (CanBatchNPCTraversal()) the right-hand
   // side arrives device-resident, GMRES keeps its basis there, and
   // Device("debug") faulted on the first of these rows. Under CUDA the same
   // line would have read a stale host copy, silently.
   HDGCopyRows(dh.ess_tdof_list, x, y);

   // And the unit row the assembled mode gets from SetDiagIdentity(), which
   // regularises rows nothing contributed to. There is no matrix here for it
   // to act on, so it is applied by hand; see mf_diag_marker.
   if (dh.diag_policy == DIAG_ONE)
   {
      HDGCopyMarkedRows(dh.mf_diag_marker, x, y);
   }
}

#ifdef MFEM_USE_MPI
void MixedSystemHybridization::ParOperator::Mult(const Vector &x,
                                                 Vector &y) const
{
   MFEM_VERIFY(dh.bfin, "MixedSystemHybridization must be finalized");

   if (dh.pH.Ptr())
   {
      dh.pH->Mult(x, y);
      return;
   }

   dh.ParMultNL(MultNlMode::Mult, dh.mixed_system_rhs, x, y);

   y.SetSubVector(dh.ess_tdof_list, 0.);   // see the serial Mult()
}
Operator &MixedSystemHybridization::ParOperator::GetGradient(
   const Vector &x) const
{
   MFEM_VERIFY(dh.bfin, "MixedSystemHybridization must be finalized");

   if (dh.pH.Ptr()) { return *dh.pH.Ptr(); }

   if (!dh.Df_data.Size()) { dh.AllocD(); }// D is resetted in ConstructGrad()
   if (!dh.E_data.Size() || !dh.G_data.Size()) { dh.AllocEG(); }// E and G are rewritten
   if (!dh.H_data.Size()) { dh.AllocH(); }
   else if (dh.c_nlfi_p || dh.c_nlfi)
   {
      // H is resetted here for additive double side integration
      dh.H_data = 0.;
   }

   Vector y;//dummy
   dh.ParMultNL(MultNlMode::Grad, dh.mixed_system_rhs, x, y);

   if (dh.grad_mode == GradientMode::Assembled)
   {
      //assemble gradient matrix
      dh.Grad.reset();
      pGrad.SetType(dh.pH.Type());
      dh.ComputeParH(ComputeHMode::Gradient, dh.Grad, pGrad);
      if (dh.ess_tdof_list.Size() > 0)
      {
         // Rows and columns here, hypre offering no rows-with-unit-diagonal;
         // the extra column elimination is harmless for the same reason the
         // serial path can skip it.
         delete pGrad.As<HypreParMatrix>()->EliminateRowsCols(dh.ess_tdof_list);
      }
      return *pGrad;
   }

   // Matrix-free: factor the local blocks, assemble nothing.
   dh.Grad.reset();
   std::unique_ptr<SparseMatrix> H_unused;
   dh.ComputeH(ComputeHMode::GradientFactorOnly, H_unused);
   pGrad.Reset(new ParGradient(dh));
   return *pGrad;
}

void MixedSystemHybridization::ParGradient::Mult(const Vector &x,
                                                 Vector &y) const
{
   // The load is a dummy -- GradMult applies the Jacobian and MultNL() zeroes
   // its local right-hand sides rather than reading this one -- but it cannot
   // be `mixed_system_rhs`, and that is the whole of the difference from the serial
   // Gradient::Mult() above. ParMultNL() restricts b's blocks to L-dofs BEFORE
   // it dispatches, so it dereferences the load whether the mode uses it or
   // not, and `mixed_system_rhs` is sized only as a side effect of ReduceRHS(), which
   // FormLinearSystem() calls. A caller that drives NPC directly -- as
   // miniapps/hdg/pnavierstokes does -- never goes through that path, so this
   // read an unsized BlockVector and segfaulted on the first matrix-free
   // gradient. Serial escapes it because MultNL() takes bu and bp by reference
   // and never touches them in this mode.
   //
   // A zero load of the right shape is the same substitution ParReducedGradient
   // already makes for MultNlMode::GradAtFields, and it cannot change any
   // answer: nothing in GradMult reads it.
   BlockVector zero_b;
   dh.ZeroLoad(zero_b, true);
   dh.ParMultNL(MultNlMode::GradMult, zero_b, x, y);

   // The unit row; see the serial Gradient::Mult(). The assembled parallel
   // path eliminates the columns as well, which this does not -- harmless for
   // the same reason it is harmless serially, the correction being zero on
   // these dofs.
   for (int i = 0; i < dh.ess_tdof_list.Size(); i++)
   {
      const int dof = dh.ess_tdof_list[i];
      y(dof) = x(dof);
   }
}
#endif // MFEM_USE_MPI

MixedSystemHybridization::LocalNLOperator::LocalNLOperator(
   const MixedSystemHybridization &dh_, int el_, const BlockVector &trps_,
   const Array<int> &faces_, TransWorkspace &ws_,
   const Vector *elem_flux_row_, bool skip_interior_faces)
   : skip_int_faces(skip_interior_faces),
     dh(dh_), el(el_), trps(trps_), faces(faces_),
     a_dofs_size(dh.Af_f_offsets[el+1] - dh.Af_f_offsets[el]),
     d_dofs_size(dh.Df_f_offsets[el+1] - dh.Df_f_offsets[el]),
     B(const_cast<real_t*>(&dh.Bf_data[dh.Bf_offsets[el]]),
       d_dofs_size, a_dofs_size),
     Bt(B), ws(ws_), elem_flux_row(elem_flux_row_),
     offsets(ws_.lop_offsets),
     Au(ws_.lop_Au), Dp(ws_.lop_Dp), DpEx(ws_.lop_DpEx),
     grad_A(ws_.lop_grad_A), grad_D(ws_.lop_grad_D),
     grad_Aup(ws_.lop_grad_Aup), grad_Bt(ws_.lop_grad_Bt)
{
   width = height = a_dofs_size + d_dofs_size;

   // @a offsets is a reference into @a ws, so it is FILLED here rather than
   // built in the initialiser list. It used to be `offsets({0, a, a+d})`, an
   // Array<int> from an initialiser list, i.e. one new[] of three ints per
   // element per evaluation. SetSize() does not shrink, so this reallocates
   // only if a later element is wider.
   ws.lop_offsets.SetSize(3);
   ws.lop_offsets[0] = 0;
   ws.lop_offsets[1] = a_dofs_size;
   ws.lop_offsets[2] = a_dofs_size + d_dofs_size;

   fe_u = dh.fes.GetFE(el);
   fe_p = dh.fes_p.GetFE(el);

   const Mesh *mesh = dh.fes.GetMesh();

   // Every transformation below belongs to @a ws and is reused across the
   // element loop; see TransWorkspace::lop_elem for what that is worth and
   // what it replaced. The vectors are sized FIRST, so the pointers taken
   // afterwards cannot be invalidated by a later growth.
   Tr = &ws.lop_elem;
   if (faces.Size() <= 0)
   {
      mesh->GetElementTransformation(el, Tr);
   }

   // face transformations
   if ((int)ws.lop_faces.size() < faces.Size())
   {
      ws.lop_faces.resize(faces.Size());
      ws.lop_nbrs.resize(faces.Size());
   }
   for (int f = 0; f < faces.Size(); f++)
   {
      FaceElementTransformations *FTr = &ws.lop_faces[f];
      // Which side of the face this element is on, and whether the face has a
      // second element, WITHOUT building any geometry. This was a third call
      // to GetFaceElementTransformations() at mask 0 -- a mask that asks for
      // no transformation at all, so its only product was Elem1No and
      // Elem2No, which Mesh::GetFaceElements() reads out of the same
      // faces_info entry. MultNL()'s own face loops already ask that way two
      // loops further down.
      //
      // Measured on `convdiff -p 1 -o 2 -dg -hb -nl -npc -nls 3 -gm 0` at
      // 128x128: 196,608 probe calls per solve, and 0.0075 s of them against
      // an instrumentation floor of about 0.008 s for that many timer scopes
      // -- so its cost is under 2% of NPCResidual and not separable from the
      // measurement. It goes because a call whose purpose is invisible is
      // worth more removed than kept, not because it was hot.
      //
      // The remaining call is NOT removable and the doc entry that asked for
      // it to be is wrong: it is made twice per interior face per residual
      // evaluation, once from each element, and it must be, because
      // LocalNLOperator holds every face of ONE element live at once with
      // Elem1/Elem2 bound to that element's own transformation objects. One
      // shared FaceElementTransformations per face needs a face-major loop,
      // which is a different operator, not a saving.
      int el1_f, el2_f;
      mesh->GetFaceElements(faces[f], &el1_f, &el2_f);
      IsoparametricTransformation *Tr1, *Tr2;
      if (el2_f >= 0)
      {
         IsoparametricTransformation *Nbr = &ws.lop_nbrs[f];
         if (el1_f == el)
         {
            Tr1 = Tr;
            Tr2 = Nbr;
         }
         else
         {
            Tr1 = Nbr;
            Tr2 = Tr;
         }

         mesh->GetFaceElementTransformations(faces[f], *FTr, *Tr1, *Tr2);
      }
#ifdef MFEM_USE_MPI
      else if (dh.ParallelC() &&
               dh.c_pfes->GetParMesh()->FaceIsTrueInterior(faces[f]))
      {
         IsoparametricTransformation *Nbr = &ws.lop_nbrs[f];
         if (el1_f == el)
         {
            Tr1 = Tr;
            Tr2 = Nbr;
         }
         else
         {
            Tr1 = Nbr;
            Tr2 = Tr;
         }

         dh.c_pfes->GetParMesh()->GetSharedFaceTransformationsByLocalIndex(faces[f],
                                                                           *FTr, *Tr1, *Tr2);
      }
#endif
      else
      {
         Tr1 = Tr2 = Tr;

         mesh->GetFaceElementTransformations(faces[f], *FTr, *Tr1, *Tr2, 21);
      }
   }
}

void MixedSystemHybridization::LocalNLOperator::AddMultBlock(const Vector &u_l,
                                                             const Vector &p_l, Vector &bu, Vector &bp) const
{
   // Equivalent to the two `if`s below both failing, and it is what keeps the
   // argument arrays off the no-integrator path.
   if (!dh.m_nlfi && !dh.c_nlfi) { return; }

   // From @a ws and not three locals per branch: an Array<T> built from an
   // initialiser list is a new[] per construction, and this runs per element
   // per residual evaluation. Both branches want the same fe_arr and x_arr,
   // so they are filled once; only y_arr differs, and SetSize() does not
   // shrink, so the 2-then-3 sizing below costs no reallocation.
   Array<const FiniteElement*> &fe_arr = ws.lop_fe_arr;
   Array<const Vector*> &x_arr = ws.lop_x_arr;
   Array<Vector*> &y_arr = ws.lop_y_arr;
   fe_arr.SetSize(2); fe_arr[0] = fe_u;  fe_arr[1] = fe_p;
   x_arr.SetSize(2);  x_arr[0] = &u_l;   x_arr[1] = &p_l;

   if (dh.m_nlfi)
   {
      if (elem_flux_row)
      {
         // Already computed for every element at once; see
         // MixedSystemHybridization::CanBatchLocalResidual(). Nothing is added to
         // bp because the gate admits only a MixedConductionNLFIntegrator,
         // whose AssembleElementVector() sets its potential row to size zero
         // -- which the per-element branch below then skips. That is a
         // property of the admitted integrator, so it is the gate's business
         // rather than something to test for here.
         MFEM_ASSERT(elem_flux_row->Size() == bu.Size(), "Incompatible size");
         bu += *elem_flux_row;
      }
      else
      {
         //element contribution
         y_arr.SetSize(2); y_arr[0] = &Au; y_arr[1] = &Dp;

         // **Cleared before every call, and this is not defensive.** @a Au and
         // @a Dp live in @a ws now, so they carry the last element's size in;
         // the `Size() != 0` tests below read "the integrator wrote this row",
         // which was true only while these were fresh locals. SetSize(0)
         // keeps the allocation -- Array/Vector shrink the size, not the
         // buffer -- so the clear is free and the hoist still holds.
         Au.SetSize(0); Dp.SetSize(0);

         dh.m_nlfi->AssembleElementVector(fe_arr, *Tr, x_arr, y_arr);
         if (Au.Size() != 0) { bu += Au; }
         if (Dp.Size() != 0) { bp += Dp; }
      }
   }

   if (dh.c_nlfi)
   {
      //face contribution
      y_arr.SetSize(3);
      y_arr[0] = &Au; y_arr[1] = &Dp; y_arr[2] = NULL;

      for (int f = 0; f < faces.Size(); f++)
      {
         /* **The nonconforming MASTER face, expanded onto its slave
            sub-faces.** A coarse element's face list holds the master while
            the face term lives on the slaves, so the integrator is evaluated
            once per slave -- at the master trace restricted to it, with the
            slave's own transformation and trace element. These four
            LocalNLOperator loops produce ELEMENT rows only, so nothing has to
            be carried back: the sum over slaves IS the coarse element's row,
            which is why the transfer appears here on the input alone.

            `FTr->Elem1No != el` needs no change and sets the side bit as it
            always did -- on a slave sub-face the coarse element is the second
            one. Every other face takes a single pass with @a nc_master false.

            See MixedSystemHybridization::MultNL() for the trace row, which does
            need `I^T`, and AssembleHDGGrad() for E and G. */
         Array<int> &nc_slaves = ws.nc_slaves;
         const bool nc_master = dh.GetNCMasterSlaves(faces[f], nc_slaves);
         const int n_sub = nc_master ? nc_slaves.Size() : 1;
         const Vector &trp_m = trps.GetBlock(f);

         for (int s = 0; s < n_sub; s++)
         {
            const int face_s = nc_master ? nc_slaves[s] : faces[f];
            FaceElementTransformations *FTr = &ws.lop_faces[f];
            if (nc_master)
            {
               FTr = dh.SetupNCSlaveFace(face_s, trp_m, ws.nc_I, ws.nc_x,
                                         ws.nc_face, ws.nc_f1, ws.nc_f2);
            }

            int type = BlockNonlinearFormIntegrator::HDGFaceType::ELEM
                       | BlockNonlinearFormIntegrator::HDGFaceType::TRACE;

            const Vector &trp_f = nc_master ? ws.nc_x : trp_m;

            if (FTr->Elem2No >= 0)
            {
               //interior
               if (FTr->Elem1No != el) { type |= 1; }

               // Per FACE, for the reason given at the element call above.
               Au.SetSize(0); Dp.SetSize(0);

               dh.c_nlfi->AssembleHDGFaceVector(type, *dh.c_fes.GetFaceElement(face_s),
                                                fe_arr, *FTr, trp_f, x_arr, y_arr);

               if (Au.Size() != 0) { bu += Au; }
               if (Dp.Size() != 0) { bp += Dp; }
            }
            else
            {
               //boundary
               const int bdr_attr = dh.fes.GetMesh()->GetBdrAttribute(dh.f_2_b[face_s]);

               for (size_t i = 0; i < dh.boundary_constraint_nonlin_integs.size(); i++)
               {
                  if (dh.boundary_constraint_nonlin_integs_marker[i]
                      && (*dh.boundary_constraint_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

                  // Per boundary INTEGRATOR, same reason again.
                  Au.SetSize(0); Dp.SetSize(0);

                  dh.boundary_constraint_nonlin_integs[i]->AssembleHDGFaceVector(type,
                                                                                 *dh.c_fes.GetFaceElement(face_s),
                                                                                 fe_arr,
                                                                                 *FTr,
                                                                                 trp_f, x_arr, y_arr);

                  if (Au.Size() != 0) { bu += Au; }
                  if (Dp.Size() != 0) { bp += Dp; }
               }
            }
         }
      }
   }
}

void MixedSystemHybridization::LocalNLOperator::AddMultA(const Vector &u_l,
                                                         Vector &bu) const
{
   //bu += A u_l
   if (dh.m_nlfi_u)
   {
      dh.m_nlfi_u->AssembleElementVector(*fe_u, *Tr, u_l, Au);
      bu += Au;
   }
   else if (!dh.A_empty)
   {
      const DenseMatrix A(const_cast<real_t*>(&dh.Af_lin_data[dh.Af_offsets[el]]),
                          a_dofs_size, a_dofs_size);
      A.AddMult(u_l, bu);
   }
}

void MixedSystemHybridization::LocalNLOperator::AddMultDE(const Vector &p_l,
                                                          Vector &bp) const
{
   //bp += D p_l
   if (dh.m_nlfi_p)
   {
      dh.m_nlfi_p->AssembleElementVector(*fe_p, *Tr, p_l, Dp);
      bp += Dp;
   }
   // The linear D is an ADDITIONAL term whenever a nonlinear potential mass
   // is present, and !D_empty is the exact test for "Df_lin_data holds
   // linear content nothing else supplies". See ConstructGrad(), which
   // carries the note on why the old c_bfi_p half of this condition was a
   // defect once AssemblePotMassMatrix() began allocating what it writes.
   if (!dh.D_empty)
   {
      const DenseMatrix D(&dh.Df_lin_data[dh.Df_offsets[el]],
                          d_dofs_size, d_dofs_size);
      D.AddMult(p_l, bp);
   }

   if (dh.c_nlfi_p)
   {
      //bp += E x
      for (int f = 0; f < faces.Size(); f++)
      {
         /* The MASTER face, expanded onto its slave sub-faces; the
            account is on the same expansion in AddMultBlock(). */
         Array<int> &nc_slaves = ws.nc_slaves;
         const bool nc_master = dh.GetNCMasterSlaves(faces[f], nc_slaves);
         const int n_sub = nc_master ? nc_slaves.Size() : 1;
         const Vector &trp_m = trps.GetBlock(f);

         for (int s = 0; s < n_sub; s++)
         {
            const int face_s = nc_master ? nc_slaves[s] : faces[f];
            FaceElementTransformations *FTr = &ws.lop_faces[f];
            if (nc_master)
            {
               FTr = dh.SetupNCSlaveFace(face_s, trp_m, ws.nc_I, ws.nc_x,
                                         ws.nc_face, ws.nc_f1, ws.nc_f2);
            }

            int type = NonlinearFormIntegrator::HDGFaceType::ELEM
                       | NonlinearFormIntegrator::HDGFaceType::TRACE;

            const Vector &trp_f = nc_master ? ws.nc_x : trp_m;

            if (FTr->Elem2No >= 0)
            {
               //interior -- left to AssembleNLFaceResidualBatched() when asked,
               //exactly as ConstructGrad() leaves it to the gradient's kernel
               if (skip_int_faces) { continue; }
               if (FTr->Elem1No != el) { type |= 1; }

               dh.c_nlfi_p->AssembleHDGFaceVector(type, *dh.c_fes.GetFaceElement(face_s),
                                                  *fe_p, *FTr, trp_f, p_l, DpEx);

               bp += DpEx;
            }
            else
            {
               //boundary
               const int bdr_attr = dh.fes.GetMesh()->GetBdrAttribute(dh.f_2_b[face_s]);

               for (size_t i = 0; i < dh.boundary_constraint_pot_nonlin_integs.size(); i++)
               {
                  if (dh.boundary_constraint_pot_nonlin_integs_marker[i]
                      && (*dh.boundary_constraint_pot_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

                  dh.boundary_constraint_pot_nonlin_integs[i]->AssembleHDGFaceVector(type,
                                                                                     *dh.c_fes.GetFaceElement(face_s),
                                                                                     *fe_p, *FTr, trp_f, p_l, DpEx);

                  bp += DpEx;
               }
            }
         }
      }
   }
}

/** @brief Add the BLOCK integrator's element and face Jacobians into
    @a grad_A, @a grad_D and @a grad_Aup.

    **This used to take `DenseMatrix &gA, &gD` and both were DEAD**: each
    branch declared locals of the same names that shadowed them, and the
    accumulation went into the members instead. It worked only because the
    one caller passed those very members. Removed rather than wired up --
    the same shadowing that hid five declarations in bilininteg_hdg.cpp, and
    a parameter nothing reads is worse than no parameter. */
void MixedSystemHybridization::LocalNLOperator::AddGradBlock(const Vector &u_l,
                                                             const Vector &p_l) const
{
   if (!dh.m_nlfi && !dh.c_nlfi) { return; }

   // From @a ws and not fresh locals per branch; see
   // TransWorkspace::lop_gA. The integrator writes each of these and it is
   // added in immediately, so one set serves both branches and AddGradA() /
   // AddGradDE() after them.
   DenseMatrix &gA = ws.lop_gA, &gD = ws.lop_gD, &gAup = ws.lop_gAup;
   Array<const FiniteElement*> &fe_arr = ws.lop_fe_arr;
   Array<const Vector*> &x_arr = ws.lop_x_arr;
   Array2D<DenseMatrix*> &grad_arr = ws.lop_grad_arr;
   fe_arr.SetSize(2); fe_arr[0] = fe_u; fe_arr[1] = fe_p;
   x_arr.SetSize(2);  x_arr[0] = &u_l;  x_arr[1] = &p_l;

   if (dh.m_nlfi)
   {
      //element contribution
      grad_arr.SetSize(2,2);
      grad_arr = NULL;
      grad_arr(0,0) = &gA;
      grad_arr(0,1) = &gAup;
      grad_arr(1,1) = &gD;

      // **Cleared before the call, for the same reason AddMultBlock() clears
      // Au and Dp**: these live in @a ws now, so the `Height() != 0` tests
      // below would otherwise read the LAST element's size and add a stale
      // block. SetSize(0,0) keeps the allocation, DenseMatrix::data being an
      // Array that shrinks its size and not its buffer, so the clear costs
      // nothing and the hoist stands.
      gA.SetSize(0,0); gD.SetSize(0,0); gAup.SetSize(0,0);

      dh.m_nlfi->AssembleElementGrad(fe_arr, *Tr, x_arr, grad_arr);
      if (gA.Height() != 0) { grad_A += gA; }
      if (gD.Height() != 0) { grad_D += gD; }
      // d(flux residual)/dp. The element-local Newton needs it for the same
      // reason the trace gradient does: without it the local Jacobian does
      // not match the local residual and the inner solve stalls.
      if (gAup.Height() != 0)
      {
         if (grad_Aup.Height() == 0)
         {
            grad_Aup.SetSize(a_dofs_size, d_dofs_size);
            grad_Aup = 0.;
         }
         grad_Aup += gAup;
      }
   }

   if (dh.c_nlfi)
   {
      //face contribution
      grad_arr.SetSize(3,3);
      grad_arr = NULL;
      grad_arr(0,0) = &gA;
      grad_arr(1,1) = &gD;

      for (int f = 0; f < faces.Size(); f++)
      {
         /* The MASTER face, expanded onto its slave sub-faces; the
            account is on the same expansion in AddMultBlock(). */
         Array<int> &nc_slaves = ws.nc_slaves;
         const bool nc_master = dh.GetNCMasterSlaves(faces[f], nc_slaves);
         const int n_sub = nc_master ? nc_slaves.Size() : 1;
         const Vector &trp_m = trps.GetBlock(f);

         for (int s = 0; s < n_sub; s++)
         {
            const int face_s = nc_master ? nc_slaves[s] : faces[f];
            FaceElementTransformations *FTr = &ws.lop_faces[f];
            if (nc_master)
            {
               FTr = dh.SetupNCSlaveFace(face_s, trp_m, ws.nc_I, ws.nc_x,
                                         ws.nc_face, ws.nc_f1, ws.nc_f2);
            }

            int type = BlockNonlinearFormIntegrator::HDGFaceType::ELEM;

            const Vector &trp_f = nc_master ? ws.nc_x : trp_m;

            if (FTr->Elem2No >= 0)
            {
               //interior
               if (FTr->Elem1No != el) { type |= 1; }

               // Per FACE; see the element call above.
               gA.SetSize(0,0); gD.SetSize(0,0);

               dh.c_nlfi->AssembleHDGFaceGrad(type, *dh.c_fes.GetFaceElement(face_s),
                                              fe_arr, *FTr, trp_f, x_arr, grad_arr);

               if (gA.Height() != 0) { grad_A += gA; }
               if (gD.Height() != 0) { grad_D += gD; }
            }
            else
            {
               //boundary
               const int bdr_attr = dh.fes.GetMesh()->GetBdrAttribute(dh.f_2_b[face_s]);

               for (size_t i = 0; i < dh.boundary_constraint_nonlin_integs.size(); i++)
               {
                  if (dh.boundary_constraint_nonlin_integs_marker[i]
                      && (*dh.boundary_constraint_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

                  // Per boundary INTEGRATOR; see the element call above.
                  gA.SetSize(0,0); gD.SetSize(0,0);

                  dh.boundary_constraint_nonlin_integs[i]->AssembleHDGFaceGrad(type,
                                                                               *dh.c_fes.GetFaceElement(face_s),
                                                                               fe_arr,
                                                                               *FTr,
                                                                               trp_f, x_arr, grad_arr);

                  if (gA.Height() != 0) { grad_A += gA; }
                  if (gD.Height() != 0) { grad_D += gD; }
               }
            }
         }
      }
   }
}

void MixedSystemHybridization::LocalNLOperator::AddGradBlockPot(
   const Vector &u_l, const Vector &p_l, DenseMatrix &grad) const
{
   if (!dh.m_nlfi) { return; }

   // From @a ws and not locals, for the reason AddGradBlock() gives; and
   // cleared before the call for the reason it gives as well -- these carry
   // the LAST element's size in, so the Height() test below would add a
   // stale block.
   DenseMatrix &gD = ws.lop_gD;
   Array<const FiniteElement*> &fe_arr = ws.lop_fe_arr;
   Array<const Vector*> &x_arr = ws.lop_x_arr;
   Array2D<DenseMatrix*> &grad_arr = ws.lop_grad_arr;
   fe_arr.SetSize(2); fe_arr[0] = fe_u; fe_arr[1] = fe_p;
   x_arr.SetSize(2);  x_arr[0] = &u_l;  x_arr[1] = &p_l;
   grad_arr.SetSize(2,2);
   grad_arr = NULL;
   grad_arr(1,1) = &gD;
   gD.SetSize(0,0);

   dh.m_nlfi->AssembleElementGrad(fe_arr, *Tr, x_arr, grad_arr);
   if (gD.Height() != 0) { grad += gD; }
}

void MixedSystemHybridization::LocalNLOperator::AddGradA(const Vector &u_l,
                                                         DenseMatrix &grad) const
{
   //grad += A
   if (dh.m_nlfi_u)
   {
      // From @a ws; a local here shadowed the member of the same name and
      // allocated per element. See TransWorkspace::lop_gA.
      DenseMatrix &gA = ws.lop_gA;
      dh.m_nlfi_u->AssembleElementGrad(*fe_u, *Tr, u_l, gA);
      grad += gA;
   }
   else if (!dh.A_empty)
   {
      DenseMatrix A(const_cast<real_t*>(&dh.Af_lin_data[dh.Af_offsets[el]]),
                    a_dofs_size, a_dofs_size);
      grad += A;
   }
}

void MixedSystemHybridization::LocalNLOperator::AddGradDE(const Vector &p_l,
                                                          DenseMatrix &grad) const
{
   //grad += D
   if (dh.m_nlfi_p)
   {
      // From @a ws; see AddGradA().
      DenseMatrix &gD = ws.lop_gD;
      dh.m_nlfi_p->AssembleElementGrad(*fe_p, *Tr, p_l, gD);
      grad += gD;
   }
   // The linear D is an ADDITIONAL term whenever a nonlinear potential mass
   // is present, and !D_empty is the exact test for "Df_lin_data holds
   // linear content nothing else supplies". See ConstructGrad(), which
   // carries the note on why the old c_bfi_p half of this condition was a
   // defect once AssemblePotMassMatrix() began allocating what it writes.
   if (!dh.D_empty)
   {
      DenseMatrix D(&dh.Df_lin_data[dh.Df_offsets[el]], d_dofs_size, d_dofs_size);
      grad += D;
   }

   if (dh.c_nlfi_p)
   {
      DenseMatrix grad_Df;

      //grad += D_f
      for (int f = 0; f < faces.Size(); f++)
      {
         /* The MASTER face, expanded onto its slave sub-faces; the
            account is on the same expansion in AddMultBlock(). */
         Array<int> &nc_slaves = ws.nc_slaves;
         const bool nc_master = dh.GetNCMasterSlaves(faces[f], nc_slaves);
         const int n_sub = nc_master ? nc_slaves.Size() : 1;
         const Vector &trp_m = trps.GetBlock(f);

         for (int s = 0; s < n_sub; s++)
         {
            const int face_s = nc_master ? nc_slaves[s] : faces[f];
            FaceElementTransformations *FTr = &ws.lop_faces[f];
            if (nc_master)
            {
               FTr = dh.SetupNCSlaveFace(face_s, trp_m, ws.nc_I, ws.nc_x,
                                         ws.nc_face, ws.nc_f1, ws.nc_f2);
            }

            int type = NonlinearFormIntegrator::HDGFaceType::ELEM;

            const Vector &trp_f = nc_master ? ws.nc_x : trp_m;

            if (FTr->Elem2No >= 0)
            {
               //interior
               if (FTr->Elem1No != el) { type |= 1; }

               dh.c_nlfi_p->AssembleHDGFaceGrad(type, *dh.c_fes.GetFaceElement(face_s),
                                                *fe_p, *FTr, trp_f, p_l, grad_Df);

               grad += grad_Df;
            }
            else
            {
               //boundary
               const int bdr_attr = dh.fes.GetMesh()->GetBdrAttribute(dh.f_2_b[face_s]);

               for (size_t i = 0; i < dh.boundary_constraint_pot_nonlin_integs.size(); i++)
               {
                  if (dh.boundary_constraint_pot_nonlin_integs_marker[i]
                      && (*dh.boundary_constraint_pot_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

                  dh.boundary_constraint_pot_nonlin_integs[i]->AssembleHDGFaceGrad(type,
                                                                                   *dh.c_fes.GetFaceElement(face_s),
                                                                                   *fe_p, *FTr, trp_f, p_l, grad_Df);

                  grad += grad_Df;
               }
            }
         }
      }
   }
}

BlockOperator &MixedSystemHybridization::LocalNLOperator::Grad() const
{
   // Rebuilt only when the block structure changes; see the declaration for
   // why this is lazy and why reuse cannot read a stale block pointer.
   // RowOffsets()[1] is the flux block's size, so the two tests together
   // identify the structure exactly.
   if (!ws.lop_grad || ws.lop_grad->Height() != height
       || ws.lop_grad->RowOffsets()[1] != a_dofs_size)
   {
      ws.lop_grad.reset(new BlockOperator(offsets));
   }
   return *ws.lop_grad;
}

void MixedSystemHybridization::LocalNLOperator::Mult(const Vector &x,
                                                     Vector &y) const
{
   MFEM_ASSERT(x.Size() == Width() && y.Size() == Height(), "Incompatible size");
   // **This operator is host arithmetic and its caller's vectors are not.**
   // NewtonSolver::SetOperator() sets UseDevice(true) on its residual and
   // correction unconditionally (linalg/solvers.cpp), and MultInvNL() builds
   // one of those PER ELEMENT for the local solve -- so under a Device they
   // arrive device-valid, and everything below reaches them through
   // DenseMatrix::AddMult() and Vector::Neg(), i.e. Vector::GetData(), a raw
   // host pointer that neither syncs nor invalidates. Device("debug") faults
   // in MmuError() on the protected page; CUDA reads a stale one and the
   // trace solve diverges to inf. Taking ownership here rather than at each
   // raw read is the same move SyncLocalBlocksToHost() makes for the blocks.
   // UseDevice(false) and not HostReadWrite() alone: taking the host copy
   // validates it but leaves the FLAG set, so the very next MFEM vector
   // operation goes straight back to the device -- `bp += Dp` in AddMultDE()
   // is the one that did, between the sync and the raw read three lines
   // later. The flag is mutable, and the solver these belong to is
   // constructed per element in MultInvNL() and destroyed with it, so
   // nothing outside this solve sees the change. At these sizes -- a handful
   // of dofs -- host is also where this arithmetic belongs.
   x.UseDevice(false);
   y.UseDevice(false);
   x.HostRead();
   y.HostReadWrite();


   // From @a ws and not two locals: a BlockVector over caller-owned data
   // still allocates its own array of block views, which was 1,536
   // malloc/free pairs per 256-element problem here. Update() re-points them
   // at this element's offsets. See TransWorkspace::lop_xv.
   BlockVector &x_l = ws.lop_xv, &b = ws.lop_bv;
   x_l.Update(const_cast<Vector&>(x), offsets);
   const Vector &u_l = x_l.GetBlock(0);
   const Vector &p_l = x_l.GetBlock(1);
   b.Update(y, offsets);
   Vector &bu = b.GetBlock(0);
   Vector &bp = b.GetBlock(1);

   //bu = B^T p
   B.MultTranspose(p_l, bu);
   if (dh.bsym) { bu.Neg(); }

   //bu += A u
   AddMultA(u_l, bu);

   //bp = B u
   B.Mult(u_l, bp);

   //bp += D p
   AddMultDE(p_l, bp);

   //bu += A u_l - B^T p_l
   //bp += B u_l + D p_l + E x_f
   AddMultBlock(u_l, p_l, bu, bp);
}

Operator &MixedSystemHybridization::LocalNLOperator::GetGradient(
   const Vector &x) const
{
   MFEM_ASSERT(x.Size() == Width(), "Incompatible size");
   x.UseDevice(false);   // see Mult()
   x.HostRead();

   BlockVector &x_l = ws.lop_xv;
   x_l.Update(const_cast<Vector&>(x), offsets);
   const Vector &u_l = x_l.GetBlock(0);
   const Vector &p_l = x_l.GetBlock(1);

   BlockOperator &grad = Grad();

   grad_A.SetSize(a_dofs_size);
   grad_D.SetSize(d_dofs_size);
   grad_A = 0.;
   grad_D = 0.;
   grad_Aup.SetSize(0, 0);

   //block
   AddGradBlock(u_l, p_l);

   //A
   AddGradA(u_l, grad_A);
   grad.SetDiagonalBlock(0, &grad_A);

   //B
   // The Jacobian's (1,0), which is B unless an integrator supplied an
   // addend. Not B itself: Bt aliases it for the (0,1) block.
   dh.GetGradBMatrix(el, true, const_cast<DenseMatrix&>(Bg));
   grad.SetBlock(1, 0, &const_cast<DenseMatrix&>(Bg));

   //B^T, plus d(flux residual)/dp when the flux law supplies one
   if (grad_Aup.Height() != 0)
   {
      grad_Bt.SetSize(a_dofs_size, d_dofs_size);
      grad_Bt.Transpose(B);
      if (dh.bsym) { grad_Bt.Neg(); }
      grad_Bt += grad_Aup;
      grad.SetBlock(0, 1, &grad_Bt);
   }
   else
   {
      grad.SetBlock(0, 1, &const_cast<TransposeOperator&>(Bt),
                    (dh.bsym)?(-1.):(+1.));
   }

   //D
   AddGradDE(p_l, grad_D);
   grad.SetDiagonalBlock(1, &grad_D);

   return grad;
}

MixedSystemHybridization::LocalFluxNLOperator::LocalFluxNLOperator(
   const MixedSystemHybridization &dh_, int el_, const Vector &bp_,
   const BlockVector &trps_, const Array<int> &faces_,
   TransWorkspace &ws)
   : LocalNLOperator(dh_, el_, trps_, faces_, ws), bp(bp_),
     LU_D(&dh.Df_data[dh.Df_offsets[el]], &dh.Df_ipiv[dh.Df_f_offsets[el]]),
     p_l(ws.lop_other)
{
   MFEM_ASSERT(bp.Size() == d_dofs_size, "Incompatible size");

   width = height = a_dofs_size;
}

void MixedSystemHybridization::LocalFluxNLOperator::SolveP(const Vector &u_l,
                                                           Vector &p_l) const
{
   p_l = bp;

   //bp - E x - B^T p
   B.AddMult(u_l, p_l, -1.);

   //p = D^-1 rp
   LU_D.Solve(d_dofs_size, 1, p_l.GetData());
}

void MixedSystemHybridization::LocalFluxNLOperator::Mult(const Vector &u_l,
                                                         Vector &bu) const
{
   MFEM_ASSERT(u_l.Size() == a_dofs_size &&
               bu.Size() == a_dofs_size, "Incompatible size");
   u_l.UseDevice(false);    // see LocalNLOperator::Mult()
   bu.UseDevice(false);
   u_l.HostRead();
   bu.HostReadWrite();

   SolveP(u_l, p_l);

   //bu = B^T p
   B.MultTranspose(p_l, bu);
   if (dh.bsym) { bu.Neg(); }

   AddMultA(u_l, bu);
}

Operator &MixedSystemHybridization::LocalFluxNLOperator::GetGradient(
   const Vector &u_l) const
{
   MFEM_ASSERT(u_l.Size() == a_dofs_size, "Incompatible size");
   u_l.UseDevice(false);   // see LocalNLOperator::Mult()
   u_l.HostRead();

   SolveP(u_l, p_l);

   //grad = B^T D^-1 B
   DenseMatrix DiB = B;

   LU_D.Solve(d_dofs_size, a_dofs_size, DiB.GetData());
   grad_A.SetSize(a_dofs_size);
   MultAtB(B, DiB, grad_A);
   if (!dh.bsym) { grad_A.Neg(); }

   //grad += A
   AddGradA(u_l, grad_A);

   return grad_A;
}

MixedSystemHybridization::LocalPotNLOperator::LocalPotNLOperator(
   const MixedSystemHybridization &dh_, int el_, const Vector &bu_,
   const BlockVector &trps_, const Array<int> &faces_,
   TransWorkspace &ws)
   : LocalNLOperator(dh_, el_, trps_, faces_, ws), bu(bu_),
     LU_A(&dh.Af_data[dh.Af_offsets[el]], &dh.Af_ipiv[dh.Af_f_offsets[el]]),
     u_l(ws.lop_other)
{
   MFEM_ASSERT(bu.Size() == a_dofs_size, "Incompatible size");

   width = height = d_dofs_size;
}

void MixedSystemHybridization::LocalPotNLOperator::SolveU(const Vector &p_l,
                                                          Vector &u_l) const
{
   u_l = bu;

   //bu - C^T x + B^T p
   B.AddMultTranspose(p_l, u_l, (dh.bsym)?(+1.):(-1.));

   //u = A^-1 ru
   LU_A.Solve(a_dofs_size, 1, u_l.GetData());
}

void MixedSystemHybridization::LocalPotNLOperator::Mult(const Vector &p_l,
                                                        Vector &bp) const
{
   MFEM_ASSERT(p_l.Size() == d_dofs_size &&
               bp.Size() == d_dofs_size, "Incompatible size");
   p_l.UseDevice(false);    // see LocalNLOperator::Mult()
   bp.UseDevice(false);
   p_l.HostRead();
   bp.HostReadWrite();

   SolveU(p_l, u_l);

   //bp = B u
   B.Mult(u_l, bp);

   AddMultDE(p_l, bp);

   // The BLOCK integrator's potential row. Without this a block integrator
   // admitted to this branch by GetBlockRowMask() is never evaluated at all
   // -- AddMultDE() knows m_nlfi_p, the linear D and c_nlfi_p, and nothing
   // else reaches m_nlfi -- so the reaction would simply vanish from the
   // residual while the gradient carried it. @a bu_scratch is written only
   // if the integrator breaks its promise and writes the flux row, which
   // AddMultBlock() guards on Au.Size().
   if (dh.m_nlfi || dh.c_nlfi)
   {
      Vector &bu_scratch = ws.lop_bu_pot;
      bu_scratch.SetSize(a_dofs_size);
      bu_scratch = 0.0;
      AddMultBlock(u_l, p_l, bu_scratch, bp);
   }
}

Operator &MixedSystemHybridization::LocalPotNLOperator::GetGradient(
   const Vector &p_l) const
{
   MFEM_ASSERT(p_l.Size() == d_dofs_size, "Incompatible size");
   p_l.UseDevice(false);   // see LocalNLOperator::Mult()
   p_l.HostRead();

   SolveU(p_l, u_l);

   // grad = (B + dR_p/du) A^-1 B^T
   //
   // TWO factors and they are different blocks, which the single `B` here
   // used to hide. Eliminating u gives du/dp = -A^-1 B^T, so the RIGHT
   // factor is the flux row's (0,1) block -- linear, this branch being taken
   // only when nothing writes the flux row. The LEFT factor is the
   // POTENTIAL row's derivative with respect to u, which a block integrator
   // evaluated at the postprocessed field supplies; it is collected in
   // Bg_data and is the linear B whenever nothing supplies one.
   dh.GetGradBMatrix(el, true, const_cast<DenseMatrix&>(Bg));
   DenseMatrix BAi = Bg;

   LU_A.RightSolve(a_dofs_size, d_dofs_size, BAi.GetData());
   grad_D.SetSize(d_dofs_size);
   MultABt(BAi, B, grad_D);
   if (!dh.bsym) { grad_D.Neg(); }

   //grad += D
   AddGradDE(p_l, grad_D);

   // and the BLOCK integrator's (1,1). The flux-row blocks are not asked for
   // -- see ConstructGrad(), where asking would zero the factored A.
   AddGradBlockPot(u_l, p_l, grad_D);

   return grad_D;
}

// ------------------------------------------------- NPC as an MFEM Operator

MixedSystemNPCOperator::MixedSystemNPCOperator(MixedSystemHybridization &dh_,
                                               const Array<int> &offsets_,
                                               const BlockVector &load_)
   : Operator(offsets_.Last()), dh(&dh_), load(load_), offsets(offsets_)
{
   MFEM_VERIFY(offsets.Size() == 4,
               "offsets must be {0, flux, potential, trace}, partial-summed");
   loc_offsets.SetSize(3);
   loc_offsets[0] = 0;
   loc_offsets[1] = offsets[1] - offsets[0];
   loc_offsets[2] = offsets[2] - offsets[1];
   loc_offsets.PartialSum();
}

void MixedSystemNPCOperator::Mult(const Vector &x, Vector &y) const
{
   const BlockVector xb(const_cast<Vector&>(x), offsets);
   BlockVector yb(y, offsets);

   x_loc.Update(loc_offsets);
   x_loc.GetBlock(0) = xb.GetBlock(0);
   x_loc.GetBlock(1) = xb.GetBlock(1);
   // The INPUT half of the sync below. The two assignments write x_loc's
   // BLOCKS, which are aliases with validity flags of their own, and leave
   // x_loc itself naming whatever copy it held before. This routine wrote the
   // blocks, so this routine carries them up; see GetGradient().
   //
   // **Kept because it makes the flags right, NOT because it was measured to
   // matter here**, and the difference is worth stating. meq reported this
   // pair as the cause of a Newton that took 4x the steps under CUDA. Nothing
   // in this class reads x_loc as a whole: NPCResidual() and both
   // NPCGradient() overloads take x.GetBlock(0) and x.GetBlock(1). Removing
   // both syncs changes nothing on the reproducer in
   // tests/unit/fem/mixed_system_plain_npc.hpp. What that reproducer DID convict
   // -- 9-11 Newton steps against the legs' 6-7 under Device("debug") -- was
   // NPCReduce()'s unsynced alias of b_tr, which MixedSystemNPCSolver reuses across
   // steps; see the note there.
   x_loc.SyncFromBlocks();
   r_loc.Update(loc_offsets);

   dh->NPCResidual(load, x_loc, xb.GetBlock(2), r_loc, r_tr);

   yb.GetBlock(0) = r_loc.GetBlock(0);
   yb.GetBlock(1) = r_loc.GetBlock(1);
   yb.GetBlock(2) = r_tr;

   // **BOTH hops, and each one is a separate Memory.** BlockVector(Vector &v,
   // offsets) does MakeRef(v, ...), so yb is an ALIAS of y and each block is
   // an alias of yb -- three Memory objects with three sets of validity flags.
   // Writing the blocks tells neither yb nor y. SyncFromBlocks() carries the
   // blocks up to yb and SyncAliasMemory() carries yb up to y; without the
   // second, y still believes its own host copy is current.
   //
   // This is the residual meq's Newton evaluates -- their M-80 names this
   // exact routine as the `residual` leg -- and an unsynced y here reads as
   // whatever y last held, which for a fresh NewtonSolver work vector is
   // zero. A zero residual at iteration 0 is a converged Newton that takes no
   // steps and leaves the fields at the initial iterate, whose potential
   // block is zero under NPC. That is M-79's symptom exactly.
   yb.SyncFromBlocks();
   // **The second hop is kept on reasoning, NOT on a measurement**, and that
   // is said here because this branch's habit is the reverse. yb is itself an
   // alias of y, so SyncFromBlocks() -- which only carries the blocks up to
   // yb -- leaves y's own flags untouched, and y is what the caller reads.
   //
   // Nothing here or in meq has managed to construct a case that separates
   // one hop from two: with SyncFromBlocks() alone, meq's whole solve runs
   // clean under Device("debug") and matches the host to every printed digit,
   // and the case in mixed_system_plain_npc.hpp passes on both backends -- including
   // an assertion written specifically to catch a d2h migration, which comes
   // back device-resident either way. So this line is not known to be load
   // bearing. It is kept because it is free, because it makes the flags right
   // rather than right-by-accident, and because the alternative rests on
   // SyncAlias() repairing y by moving data that the offload plan wants left
   // where it is.
   yb.SyncAliasMemory(y);
}

Operator &MixedSystemNPCOperator::GetGradient(const Vector &x) const
{
   const BlockVector xb(const_cast<Vector&>(x), offsets);

   x_loc.Update(loc_offsets);
   x_loc.GetBlock(0) = xb.GetBlock(0);
   x_loc.GetBlock(1) = xb.GetBlock(1);
   x_loc.SyncFromBlocks();   // see Mult()

   Operator &S = dh->NPCGradient(x_loc, xb.GetBlock(2));
   jac.reset(new Jacobian(*dh, S, offsets, loc_offsets));
   return *jac;
}

MixedSystemNPCSolver::MixedSystemNPCSolver(Solver &trace_solver_)
   : Solver(0), trace_solver(trace_solver_) { }

void MixedSystemNPCSolver::SetOperator(const Operator &op)
{
   jac = dynamic_cast<const MixedSystemNPCOperator::Jacobian*>(&op);
   MFEM_VERIFY(jac, "MixedSystemNPCSolver needs the handle from "
               "MixedSystemNPCOperator::GetGradient()");
   height = width = jac->Height();

   // The trace system is a different matrix every Newton step, so the trace
   // solver is re-pointed at it every step.
   trace_solver.SetOperator(jac->S);
}

void MixedSystemNPCSolver::Mult(const Vector &b, Vector &x) const
{
   MFEM_VERIFY(jac, "SetOperator() first");

   const BlockVector bb(const_cast<Vector&>(b), jac->offsets);
   BlockVector xb(x, jac->offsets);

   {
      const NPCStagingTimer staging;   // see GetStagingTime()
      r_loc.Update(jac->loc_offsets);
      r_loc.GetBlock(0) = bb.GetBlock(0);
      r_loc.GetBlock(1) = bb.GetBlock(1);
      r_tr = bb.GetBlock(2);
   }

   // eq (18): reduce to the trace, solve there, recover the local increments.
   jac->dh.NPCReduce(r_loc, r_tr, b_tr);

   {
      const NPCStagingTimer staging;
      dtr.SetSize(b_tr.Size());
      dtr = 0.;
   }
   trace_solver.Mult(b_tr, dtr);

   {
      const NPCStagingTimer staging;
      dx_loc.Update(jac->loc_offsets);
   }
   jac->dh.NPCRecover(r_loc, dtr, dx_loc);

   const NPCStagingTimer staging;

   // NPCRecover() and NPCReduce() give the increment to ADD; NewtonSolver and
   // KINSolver both apply x_new = x - correction, so the sign flips here. The
   // one place the two conventions meet.
   xb.GetBlock(0) = dx_loc.GetBlock(0);
   xb.GetBlock(1) = dx_loc.GetBlock(1);
   xb.GetBlock(2) = dtr;
   // See MixedSystemNPCOperator::Mult() for the two hops. The ORDER is the extra
   // constraint here: Neg() acts on xb's own Memory, so the blocks have to be
   // carried up to xb BEFORE it and xb carried up to x AFTER it. Sync either
   // one on the wrong side and the negation is applied to a copy nobody
   // reads.
   xb.SyncFromBlocks();
   xb.Neg();
   xb.SyncAliasMemory(x);
}

void MixedSystemNPCSolver::ArrayMult(const Array<const Vector *> &X,
                                     Array<Vector *> &Y) const
{
   MFEM_VERIFY(jac, "SetOperator() first");
   MFEM_VERIFY(X.Size() == Y.Size(),
               "Number of columns mismatch in MixedSystemNPCSolver::Mult!");

   const int ncols = X.Size();
   if (ncols == 0) { return; }

   if (ncols == 1)
   {
      MFEM_ASSERT(X[0] && Y[0], "Missing Vector in MixedSystemNPCSolver::Mult!");
      Mult(*X[0], *Y[0]);
      return;
   }

   // **The columns are VIEWED in place, not copied.** The local layout is
   // the operator's first two blocks (MixedSystemNPCOperator builds loc_offsets
   // that way), so r and dx are BlockVector aliases of the caller's X[j] and
   // Y[j], and r_tr and dtr are aliases of their trace blocks. All of these
   // go through MakeRef() and so carry each column's Memory and flags, which
   // a raw-pointer view would not on a Device.
   //
   // This replaced a staging copy: per column, two BlockVectors allocated
   // and filled, three block copies in, three out. The note that stood here
   // said those allocations were "a handful per call against a factored
   // trace solve". **That was wrong, and is withdrawn.** Measured through
   // GetStagingTime(): 55-61 ms a call at order 2 and 79-132 ms at order 3
   // on 5184 quads and 20 columns, serial whatever the thread count. A
   // bordered Newton found the same remainder flat at 32 ms a call, 38% of
   // its leg at eight threads. What is left is the zero fill of each trace
   // increment and the sign flip.
   //
   // An in-place column (X[j] and Y[j] the same vector) is copied once on
   // the way in, so that the recovery cannot overwrite the residual it
   // reads. The copies made that safe before, and this keeps it so.
   const Array<int> &offs = jac->offsets;
   const int ntr = offs[3] - offs[2];

   std::vector<BlockVector> r_views(ncols), dx_views(ncols);
   std::vector<Vector> r_trs(ncols), b_trs(ncols), dtrs(ncols), in_copy(ncols);

   Array<const BlockVector *> r_ptr(ncols);
   Array<BlockVector *> dx_ptr(ncols);
   Array<const Vector *> r_tr_ptr(ncols), dtr_cptr(ncols);
   Array<Vector *> b_tr_ptr(ncols), dtr_ptr(ncols);

   {
      const NPCStagingTimer staging;   // see GetStagingTime()
      for (int j = 0; j < ncols; j++)
      {
         MFEM_ASSERT(X[j] && Y[j], "Missing Vector in MixedSystemNPCSolver::Mult!");
         MFEM_ASSERT(X[j]->Size() == offs.Last() && Y[j]->Size() == offs.Last(),
                     "MixedSystemNPCSolver::ArrayMult(): column of the wrong size");
         Vector *in = const_cast<Vector*>(X[j]);
         if (in->GetData() == Y[j]->GetData())
         {
            in_copy[j] = *X[j];
            in = &in_copy[j];
         }
         r_views[j].Update(*in, jac->loc_offsets);
         r_trs[j].MakeRef(*in, offs[2], ntr);
         dx_views[j].Update(*Y[j], jac->loc_offsets);
         dtrs[j].MakeRef(*Y[j], offs[2], ntr);

         r_ptr[j] = &r_views[j];
         r_tr_ptr[j] = &r_trs[j];
         b_tr_ptr[j] = &b_trs[j];
         dtr_ptr[j] = &dtrs[j];
         dtr_cptr[j] = &dtrs[j];
         dx_ptr[j] = &dx_views[j];
      }
   }

   // eq (18), all the columns at once: one pass over the mesh to reduce, one
   // call to the trace solver, one pass back to recover.
   jac->dh.NPCReduce(r_ptr, r_tr_ptr, b_tr_ptr);

   {
      const NPCStagingTimer staging;
      for (int j = 0; j < ncols; j++)
      {
         MFEM_ASSERT(b_trs[j].Size() == ntr, "trace block size mismatch");
         dtrs[j] = 0.;
      }
   }
   // Solver::ArrayMult() and not a loop over Mult(): a trace solver that
   // overrides it walks its factors once, and Operator::ArrayMult()'s base
   // implementation is that loop for one that does not.
   trace_solver.ArrayMult(b_tr_ptr, dtr_ptr);

   jac->dh.NPCRecover(r_ptr, dtr_cptr, dx_ptr);

   const NPCStagingTimer staging;
   for (int j = 0; j < ncols; j++)
   {
      // The increments were written through the views, the field blocks
      // through dx's own blocks. Carry each up to Y[j] -- blocks to the dx
      // view, then both views to Y[j] -- before the sign flip acts on Y[j]'s
      // own Memory; see Mult() for why the order is a constraint.
      dx_views[j].SyncFromBlocks();
      dx_views[j].SyncAliasMemory(*Y[j]);
      dtrs[j].SyncAliasMemory(*Y[j]);
      Y[j]->Neg();
   }
}

real_t MixedSystemNPCSolver::GetStagingTime() { return NPCStagingSeconds(); }

void MixedSystemNPCSolver::ResetStagingTime() { NPCStagingSeconds() = 0.0; }

} // namespace mfem
