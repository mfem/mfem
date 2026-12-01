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

#include "mixed_system_form.hpp"
#include "bilininteg_hdg.hpp"
#include "../hyperbolic.hpp"
#include "../nonlininteg_mixed.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <vector>
#include "../../general/forall.hpp"
#include "../../linalg/batched/batched.hpp"

namespace mfem
{

MixedSystemForm::MixedSystemForm(FiniteElementSpace *fes_u_,
                                 FiniteElementSpace *fes_p_,
                                 bool bsym_)
   : fes_u(fes_u_), fes_p(fes_p_), bsym(bsym_)
{
   sequence = fes_u->GetSequence();
   UpdateOffsetsAndSize();
}

void MixedSystemForm::UpdateOffsetsAndSize()
{
   offsets.SetSize(3);
   offsets[0] = 0;
   offsets[1] = fes_u->GetVSize();
   offsets[2] = fes_p->GetVSize();
   offsets.PartialSum();

   toffsets.MakeRef(offsets);

   width = height = offsets.Last();

   block_op.reset();
   block_grad.reset();
   if (block_b) { block_b->Update(offsets); *block_b = 0.; }
}

void MixedSystemForm::UpdateTOffsetsAndSize()
{
   if (!toffsets.OwnsData()) { toffsets.DeleteAll(); }
   toffsets.SetSize(3);
   toffsets[0] = 0;
   toffsets[1] = fes_u->GetTrueVSize();
   toffsets[2] = fes_p->GetVSize();
   toffsets.PartialSum();

   width = height = toffsets.Last();

   block_op.reset();
   block_grad.reset();
}

BilinearForm* MixedSystemForm::GetFluxMassForm()
{
   if (!M_u)
   {
      M_u.reset(new BilinearForm(fes_u));
      M_u->SetAssemblyLevel(assembly);
   }
   return M_u.get();
}

BilinearForm* MixedSystemForm::GetPotentialMassForm()
{
   if (!M_p)
   {
      M_p.reset(new BilinearForm(fes_p));
      M_p->SetAssemblyLevel(assembly);
   }
   return M_p.get();
}

NonlinearForm *MixedSystemForm::GetFluxMassNonlinearForm()
{
   if (!Mnl_u) { Mnl_u.reset(new NonlinearForm(fes_u)); }
   return Mnl_u.get();
}

NonlinearForm* MixedSystemForm::GetPotentialMassNonlinearForm()
{
   if (!Mnl_p) { Mnl_p.reset(new NonlinearForm(fes_p)); }
   return Mnl_p.get();
}

MixedBilinearForm* MixedSystemForm::GetFluxDivForm()
{
   if (!B)
   {
      B.reset(new MixedBilinearForm(fes_u, fes_p));
      B->SetAssemblyLevel(assembly);
   }
   return B.get();
}

BlockNonlinearForm *MixedSystemForm::GetBlockNonlinearForm()
{
   if (!Mnl)
   {
      Array<FiniteElementSpace*> fes({fes_u, fes_p});
      Mnl.reset(new BlockNonlinearForm(fes));
   }
   return Mnl.get();
}

LinearForm *MixedSystemForm::GetFluxRHS()
{
   if (!b_u)
   {
      AllocRHS();
      b_u.reset(new LinearForm());
      b_u->MakeRef(fes_u, block_b->GetBlock(0), 0);
   }
   return b_u.get();
}

LinearForm *MixedSystemForm::GetPotentialRHS()
{
   if (!b_p)
   {
      AllocRHS();
      b_p.reset(new LinearForm());
      b_p->MakeRef(fes_p, block_b->GetBlock(1), 0);
   }
   return b_p.get();
}

LinearForm *MixedSystemForm::GetTraceRHS()
{
   if (!b_t)
   {
      MFEM_VERIFY(hybridization,
                  "GetTraceRHS() needs the constraint space, so it has to "
                  "follow EnableHybridization()");
      b_t.reset(new LinearForm(
                   const_cast<FiniteElementSpace*>(
                      hybridization->ConstraintFESpace())));
      // Registered HERE and not in Assemble(), so that the order the caller
      // reaches for the form in cannot matter. Doing it in Assemble() meant a
      // caller who filled the form afterwards -- which is the natural order
      // for a load that is computed rather than assembled from integrators --
      // silently got no load at all.
      hybridization->SetTraceRHS(b_t.get());
   }
   return b_t.get();
}

void MixedSystemForm::SetAssemblyLevel(AssemblyLevel assembly_level)
{
   assembly = assembly_level;

   if (M_u) { M_u->SetAssemblyLevel(assembly); }
   if (M_p) { M_p->SetAssemblyLevel(assembly); }
   if (Mnl_u) { Mnl_u->SetAssemblyLevel(assembly); }
   if (Mnl_p) { Mnl_p->SetAssemblyLevel(assembly); }
   if (B) { B->SetAssemblyLevel(assembly); }
}

void MixedSystemForm::EnableReduction(const Array<int> &ess_flux_tdof_list,
                                      MixedSystemReduction *reduction_)
{
   MFEM_ASSERT(!Mnl, "Reduction cannot be used with block nonlinear forms");

   reduction.reset();
   if (assembly != AssemblyLevel::LEGACY)
   {
      MFEM_WARNING("Reduction not supported for this assembly level");
      delete reduction_;
      return;
   }
   reduction.reset(reduction_);

   // Automatically load the flux mass integrators
   if (Mnl_u)
   {
      NonlinearFormIntegrator *flux_integ = NULL;
      auto dnlfi = Mnl_u->GetDNFI();
      if (dnlfi->Size())
      {
         SumNLFIntegrator *snlfi = new SumNLFIntegrator(false);
         for (NonlinearFormIntegrator *nlfi : *dnlfi)
         {
            snlfi->AddIntegrator(nlfi);
         }
         flux_integ = snlfi;
      }
      reduction->SetFluxMassNonlinearIntegrator(flux_integ);
   }

   // Automatically load the potential mass integrators
   if (Mnl_p)
   {
      NonlinearFormIntegrator *pot_integ = NULL;
      auto dnlfi = Mnl_p->GetDNFI();
      if (dnlfi->Size())
      {
         SumNLFIntegrator *snlfi = new SumNLFIntegrator(false);
         for (NonlinearFormIntegrator *nlfi : *dnlfi)
         {
            snlfi->AddIntegrator(nlfi);
         }
         pot_integ = snlfi;
      }
      reduction->SetPotMassNonlinearIntegrator(pot_integ);
   }

   reduction->Init(ess_flux_tdof_list);
}

void MixedSystemForm::EnableFluxReduction()
{
   MFEM_ASSERT(M_u || Mnl_u,
               "Mass forms for the fluxes must be set prior to this call!");

   Array<int> ess_flux_tdof_list; //empty
   EnableReduction(ess_flux_tdof_list,
                   new MixedSystemFluxReduction(fes_u, fes_p, bsym));
}

void MixedSystemForm::EnablePotentialReduction(
   const Array<int> &ess_flux_tdof_list)
{
   MFEM_ASSERT((M_u || Mnl_u) && (M_p || Mnl_p),
               "Mass forms for the fluxes and potentials must be set prior to this call!");

   EnableReduction(ess_flux_tdof_list,
                   new MixedSystemPotentialReduction(fes_u, fes_p, bsym));
}

/** @brief Is every face integrator this NonlinearForm carries actually a
    BilinearFormIntegrator, i.e. linear in the state?

    A caller whose potential mass is nonlinear has to put the potential mass on
    a NonlinearForm, and the HDG face stabilization then goes on the SAME form
    -- `convdiff` installs the identical HDGDiffusionIntegrator on the linear
    form when the mass is linear and on the nonlinear one when it is not. So a
    constraint that is linear in every term routinely arrives as a
    NonlinearForm's face integrators, and taking it as nonlinear costs a great
    deal: the constraint blocks E, G, H and D are then rebuilt from the
    integrator once per element per Newton evaluation instead of once at
    assembly, the batched face kernel is unreachable (its gate is
    MixedSystemHybridization::PotFaceConstraintIntegrators(), which reads c_bfi_p),
    and the residual evaluates the integrator rather than applying an
    assembled block.

    Measured on `convdiff -p 1 -o 2 -dg -hb -nl -npc -nls 3`, 128x128, with a
    direct trace solve: ConstructGrad() was 0.36 s of a 2.33 s NPC step
    before, essentially all of it this constraint.

    It is all-or-nothing across the interior AND boundary lists on purpose.
    The two are stored separately (c_bfi_p / c_nlfi_p against the boundary
    lists), but the residual's boundary loop lives inside the c_nlfi_p branch,
    so a linear interior with a nonlinear boundary would set c_bfi_p and leave
    the boundary terms with nothing to evaluate them.

    **And it requires the problem to be nonlinear for some OTHER reason**,
    which is not an optimisation but a correctness condition.
    MixedSystemHybridization::IsNonlinear() reads c_nlfi_p, so moving a constraint
    off it can make a problem classify as LINEAR -- and for a problem whose
    only nonlinear-form content is this constraint, that is exactly what
    happens. `convdiff -p 1 -dg -hb -nl` is such a case: the sole occupant of
    the potential mass NonlinearForm is an HDGDiffusionIntegrator, so the
    problem really is linear and `-nl` merely forces it down the nonlinear
    path. Reclassifying it changes the whole solve route, and measured, it
    produced a NaN in GMRES on the first Newton step. Requiring another
    nonlinearity keeps the classification exactly where it was, so nothing
    that used to be nonlinear stops being so.

    There is nothing to gain in the reclassifying case anyway: with no other
    nonlinearity there is no Newton loop re-evaluating the constraint.

    **The dynamic_cast is not by itself a linearity test, and it does not have
    to be.** A BilinearFormIntegrator may override AssembleHDGFaceVector() and
    AssembleHDGFaceGrad() and carry state through them --
    HDGDiffusionIntegrator does exactly that, so that a solution dependent
    SetStabilization() can contribute its derivatives, and says so on
    AssembleHDGFaceGrad(). What makes the cast safe is that the route below
    reaches such an integrator only through AssembleHDGFaceMatrix(), which
    cannot see the state and REFUSES rather than guesses:
    `MFEM_VERIFY(!stab || stab->IsConstant(), "A state dependent stabilization
    makes the face term nonlinear")`. So a genuinely nonlinear one aborts
    loudly at assembly instead of quietly assembling a different operator. An
    integrator added later that carries state through the vector form WITHOUT
    such a guard would be admitted here wrongly; the guard belongs on the
    integrator, next to the state it hides. */
static bool FaceIntegratorsAreLinear(const std::unique_ptr<NonlinearForm>
                                     &Mnl_p,
                                     bool nonlinear_elsewhere)
{
   if (!nonlinear_elsewhere) { return false; }
   auto fnlfi = Mnl_p->GetInteriorFaceIntegrators();
   auto bfnlfi = Mnl_p->GetBdrFaceIntegrators();
   if (fnlfi.Size() == 0) { return false; }
   for (int i = 0; i < fnlfi.Size(); i++)
   {
      if (!dynamic_cast<BilinearFormIntegrator*>(fnlfi[i])) { return false; }
   }
   for (int i = 0; i < bfnlfi.Size(); i++)
   {
      if (!dynamic_cast<BilinearFormIntegrator*>(bfnlfi[i])) { return false; }
   }
   return true;
}

/** @brief Are ALL of @a Mnl_p's face integrators, interior and boundary,
    plain BilinearFormIntegrators?

    FaceIntegratorsAreLinear() asks the same question and then some: it also
    requires the problem to be nonlinear for some OTHER reason, because it
    decides whether to MOVE a constraint off the nonlinear route and
    IsNonlinear() reads c_nlfi_p. This variant is for the case where the
    linear route is already taken -- M_p exists, so c_bfi_p is being set
    whatever we do here -- and there that extra condition would refuse a
    perfectly bilinear integrator for a reason that does not apply. */
static bool AllFaceIntegratorsAreBilinear(const std::unique_ptr<NonlinearForm>
                                          &Mnl_p)
{
   for (NonlinearFormIntegrator *nlfi : Mnl_p->GetInteriorFaceIntegrators())
   { if (!dynamic_cast<BilinearFormIntegrator*>(nlfi)) { return false; } }
   for (NonlinearFormIntegrator *nlfi : Mnl_p->GetBdrFaceIntegrators())
   { if (!dynamic_cast<BilinearFormIntegrator*>(nlfi)) { return false; } }
   return true;
}

/// What to say when a face term on Mnl_p cannot be folded into c_bfi_p.
static const char *MnlPFaceRefusal()
{
   return "A face integrator on the potential mass NONLINEAR form is not read "
          "when a LINEAR potential mass form exists as well, and this one is "
          "not a BilinearFormIntegrator, so it cannot be folded into the "
          "linear constraint either. Put the HDG face constraint on the "
          "linear potential mass form (GetPotentialMassForm()), or move the "
          "whole potential mass onto the nonlinear form so the constraint is "
          "read from there. Carrying a linear and a nonlinear face constraint "
          "at once is what SetFaceConstraintMode(FaceConstraintMode::Live) "
          "does, and it needs EnableNPC(); see "
          "MixedSystemHybridization::SetPotConstraintNonlinearIntegrator().";
}

void MixedSystemForm::EnableHybridization(FiniteElementSpace *constr_space,
                                          BilinearFormIntegrator *constr_flux_integ,
                                          const Array<int> &ess_flux_tdof_list)
{
   MFEM_ASSERT(M_u || Mnl_u || Mnl,
               "Mass form for the fluxes must be set prior to this call!");

   hybridization.reset();
   if (assembly != AssemblyLevel::LEGACY)
   {
      delete constr_flux_integ;
      MFEM_WARNING("Hybridization not supported for this assembly level");
      return;
   }
   hybridization.reset(
      new MixedSystemHybridization(fes_u, fes_p, constr_space, bsym));

   // Is the problem nonlinear for a reason OTHER than the potential face
   // constraint? Required before that constraint may be moved to the linear
   // route, because IsNonlinear() reads c_nlfi_p -- see
   // FaceIntegratorsAreLinear().
   const bool nl_elsewhere =
      (Mnl_u && Mnl_u->GetDNFI() && Mnl_u->GetDNFI()->Size() > 0) ||
      (Mnl_p && Mnl_p->GetDNFI() && Mnl_p->GetDNFI()->Size() > 0) ||
      (Mnl != nullptr);

   // Automatically load the potential constraint operator from the face integrators
   if (M_p)
   {
      SumIntegrator *sbfi = NULL;
      auto fbfi = M_p->GetFBFI();
      if (fbfi->Size())
      {
         sbfi = new SumIntegrator(false);
         for (BilinearFormIntegrator *bfi : *fbfi)
         {
            sbfi->AddIntegrator(bfi);
         }
      }

      // **Mnl_p's face integrators are read HERE too, and used to be
      // dropped.** This branch tests M_p alone, so it shadows both `else if
      // (Mnl_p)` branches below, and a face constraint put on the nonlinear
      // potential mass form while a linear one existed reached nobody: no
      // warning, the stabilization simply absent. Measured by toggling one
      // such integrator with a loud coefficient (7.5, td 4.0) and comparing
      // bit for bit -- |r_tr| came back 2.9217004681959e+00 either way, to
      // every digit. It is worse than it sounds, because
      // GetPotentialMassForm() CONSTRUCTS the form on demand: merely asking
      // for M_p was enough to silence a constraint on Mnl_p.
      //
      // Folding them into the same SumIntegrator is the whole repair for the
      // bilinear case, and it is the case that occurs -- an HDG face
      // stabilization is a BilinearFormIntegrator, and so is a parametric
      // HDGConvectionUpwindedIntegrator, which derives from
      // DGTraceIntegrator. They are then assembled ONCE, which is what the
      // linear route is for.
      //
      // A genuinely nonlinear one is REFUSED rather than folded or dropped:
      // c_bfi_p and c_nlfi_p are one slot (each SetConstraintIntegrators()
      // overload resets the others), and making them coexist needs a linear
      // backup for E, G and H. Refusing names that, which a silent drop
      // did not.
      //
      // **Unless the caller asked for them to stay LIVE.** Folding freezes
      // the coefficient as well as the operator, and a face integrator whose
      // coefficient is a function of another field of a coupled system has to
      // be re-read rather than re-assembled. FaceConstraintMode::Live puts
      // them on the hybridization's nonlinear slot instead, where M_p's stay
      // frozen beside them; see MixedSystemForm::SetFaceConstraintMode().
      SumNLFIntegrator *live = NULL;
      if (Mnl_p && Mnl_p->GetInteriorFaceIntegrators().Size() > 0)
      {
         if (fc_mode == FaceConstraintMode::Live)
         {
            live = new SumNLFIntegrator(false);
            for (NonlinearFormIntegrator *nlfi : Mnl_p->GetInteriorFaceIntegrators())
            {
               live->AddIntegrator(nlfi);
            }
         }
         else
         {
            MFEM_VERIFY(AllFaceIntegratorsAreBilinear(Mnl_p), MnlPFaceRefusal());
            if (!sbfi) { sbfi = new SumIntegrator(false); }
            for (NonlinearFormIntegrator *nlfi : Mnl_p->GetInteriorFaceIntegrators())
            {
               sbfi->AddIntegrator(static_cast<BilinearFormIntegrator*>(nlfi));
            }
         }
      }
      hybridization->SetConstraintIntegrators(constr_flux_integ,
                                              (BilinearFormIntegrator*)sbfi);
      // AFTER SetConstraintIntegrators(), which clears this slot.
      if (live) { hybridization->SetPotConstraintNonlinearIntegrator(live); }
   }
   else if (Mnl_p && fc_mode == FaceConstraintMode::Frozen
            && FaceIntegratorsAreLinear(Mnl_p, nl_elsewhere))
   {
      // A linear constraint that merely happens to sit on a NonlinearForm.
      // Taking the c_bfi_p route assembles E, G, H and D once instead of once
      // per Newton evaluation, and is what makes the batched face kernel
      // reachable on a nonlinear problem. See FaceIntegratorsAreLinear().
      SumIntegrator *sbfi = new SumIntegrator(false);
      for (NonlinearFormIntegrator *nlfi : Mnl_p->GetInteriorFaceIntegrators())
      {
         sbfi->AddIntegrator(static_cast<BilinearFormIntegrator*>(nlfi));
      }
      hybridization->SetConstraintIntegrators(constr_flux_integ, sbfi);
   }
   else if (Mnl_p)
   {
      NonlinearFormIntegrator *constr_pot_integ = NULL;
      auto fnlfi = Mnl_p->GetInteriorFaceIntegrators();
      if (fnlfi.Size())
      {
         SumNLFIntegrator *snlfi = new SumNLFIntegrator(false);
         for (NonlinearFormIntegrator *nlfi : fnlfi)
         {
            snlfi->AddIntegrator(nlfi);
         }
         constr_pot_integ = snlfi;
      }
      hybridization->SetConstraintIntegrators(constr_flux_integ, constr_pot_integ);
   }
   else if (Mnl)
   {
      // REACHED BY NOTHING IN THIS TREE, and that was measured rather than
      // read off the conditions. Printing which branch above fires for each
      // of the 152 serial regression references: 17 fill c_nlfi_p, 5 reach
      // here with an EMPTY interior-face list, and none reaches here with a
      // MixedConductionNLFIntegrator in hand -- because every `-nld -hb`
      // configuration in convdiff and anisodiff also puts an
      // HDGDiffusionIntegrator on the potential mass form, which makes M_p or
      // Mnl_p non-null and takes one of the branches above.
      //
      // The consequence is a SILENT DROP: in 12 of the 20 `-nld -hb`
      // references the block nonlinear form carries one interior-face
      // integrator that nothing here ever reads, so its face stabilization
      // vanishes with no warning. The answer is not wrong in those cases --
      // the HDGDiffusionIntegrator on the mass form supplies a stabilization
      // of the same shape and the same `-td` -- so the references are what
      // they always were, and repairing it means letting c_bfi_p and c_nlfi
      // coexist, which is a change to four readers and a new linear backup
      // for E, G and H. Recorded here rather than repaired.
      BlockNonlinearFormIntegrator *constr_integ = NULL;
      auto fnlfi = Mnl->GetInteriorFaceIntegrators();
      if (fnlfi.Size())
      {
         SumBlockNLFIntegrator *snlfi = new SumBlockNLFIntegrator(false);
         for (BlockNonlinearFormIntegrator *nlfi : fnlfi)
         {
            snlfi->AddIntegrator(nlfi);
         }
         constr_integ = snlfi;
      }
      hybridization->SetConstraintIntegrators(constr_flux_integ, constr_integ);
   }
   else
   {
      hybridization->SetConstraintIntegrators(constr_flux_integ,
                                              (BilinearFormIntegrator*)NULL);
   }

   // Automatically load the flux mass integrators
   if (Mnl_u)
   {
      NonlinearFormIntegrator *flux_integ = NULL;
      auto dnlfi = Mnl_u->GetDNFI();
      if (dnlfi->Size())
      {
         SumNLFIntegrator *snlfi = new SumNLFIntegrator(false);
         for (NonlinearFormIntegrator *nlfi : *dnlfi)
         {
            snlfi->AddIntegrator(nlfi);
         }
         flux_integ = snlfi;
      }
      hybridization->SetFluxMassNonlinearIntegrator(flux_integ);
   }

   // Automatically load the potential mass integrators
   if (Mnl_p)
   {
      NonlinearFormIntegrator *pot_integ = NULL;
      auto dnlfi = Mnl_p->GetDNFI();
      if (dnlfi->Size())
      {
         SumNLFIntegrator *snlfi = new SumNLFIntegrator(false);
         for (NonlinearFormIntegrator *nlfi : *dnlfi)
         {
            snlfi->AddIntegrator(nlfi);
         }
         pot_integ = snlfi;
      }
      hybridization->SetPotMassNonlinearIntegrator(pot_integ);
   }

   // Automatically load the block integrators
   //
   // **Only the FIRST domain integrator is taken, and the rest are silently
   // dropped.** MixedSystemHybridization::m_nlfi is one pointer and there is no
   // block analogue of the SumNLFIntegrator wrapper used for the potential
   // mass twenty lines up, so a second AddDomainIntegrator() on this form
   // contributes to nothing -- no warning, the term just vanishes. The same
   // shape as the face integrators MixedSystemHybridization refuses by name; found
   // while adding GetBlockRowMask(), whose promise a wrapper would have to
   // forward as the OR of its parts. Recorded rather than fixed: nothing in
   // this tree installs two, and changing it is a decision about the
   // hybridization's interface rather than a repair.
   if (Mnl)
   {
      BlockNonlinearFormIntegrator *block_integ = NULL;
      auto &dnlfi = Mnl->GetDomainIntegrators();
      block_integ = dnlfi[0];
      hybridization->SetBlockNonlinearIntegrator(block_integ, false);
   }

   // Automatically add the boundary flux constraint integrators
   if (B)
   {
      auto bfbfi_marker = B->GetBFBFI_Marker();
      hybridization->UseExternalBdrFluxConstraintIntegrators();

      for (Array<int> *bfi_marker : *bfbfi_marker)
      {
         if (bfi_marker)
         {
            hybridization->AddBdrFluxConstraintIntegrator(constr_flux_integ, *bfi_marker);
         }
         else
         {
            hybridization->AddBdrFluxConstraintIntegrator(constr_flux_integ);
         }
      }
   }

   // Automatically add the boundary potential constraint integrators
   if (M_p)
   {
      auto bfbfi = M_p->GetBFBFI();
      auto bfbfi_marker = M_p->GetBFBFI_Marker();
      hybridization->UseExternalBdrPotConstraintIntegrators();

      for (int i = 0; i < bfbfi->Size(); i++)
      {
         BilinearFormIntegrator *bfi = (*bfbfi)[i];
         Array<int> *bfi_marker = (*bfbfi_marker)[i];
         if (bfi_marker)
         {
            hybridization->AddBdrPotConstraintIntegrator(bfi, *bfi_marker);
         }
         else
         {
            hybridization->AddBdrPotConstraintIntegrator(bfi);
         }
      }

      // And Mnl_p's boundary face integrators, dropped by this branch for
      // the same reason as the interior ones -- see the interior chain
      // above. This half is additive rather than a single slot, since the
      // boundary constraints are a LIST, so folding costs nothing.
      //
      // Bilinear only, and that is not conservatism: ConstructGrad()'s
      // boundary loop lives INSIDE `if (c_nlfi_p)`, so a nonlinear boundary
      // constraint added while the interior route is linear would be
      // accepted here and then read by nobody -- the same silent drop one
      // level down. Refused with the same message.
      if (Mnl_p && Mnl_p->GetBdrFaceIntegrators().Size() > 0)
      {
         auto bfnlfi = Mnl_p->GetBdrFaceIntegrators();
         auto bfnlfi_marker = Mnl_p->GetBdrFaceIntegratorsMarkers();
         // Live mode sends them to the NONLINEAR boundary list, which is the
         // list ConstructGrad()'s and LocalNLOperator's boundary loops read --
         // both of which sit inside `if (c_nlfi_p)`, which live mode fills.
         // The interior choice above and this one therefore agree by
         // construction, which is what the frozen branch's own comment asks
         // for.
         const bool to_live = (fc_mode == FaceConstraintMode::Live);
         if (!to_live)
         {
            MFEM_VERIFY(AllFaceIntegratorsAreBilinear(Mnl_p), MnlPFaceRefusal());
         }
         for (int i = 0; i < bfnlfi.Size(); i++)
         {
            Array<int> *nlfi_marker = bfnlfi_marker[i];
            if (to_live)
            {
               NonlinearFormIntegrator *nlfi = bfnlfi[i];
               if (nlfi_marker)
               {
                  hybridization->AddBdrPotConstraintIntegrator(nlfi, *nlfi_marker);
               }
               else
               {
                  hybridization->AddBdrPotConstraintIntegrator(nlfi);
               }
               continue;
            }
            BilinearFormIntegrator *bfi =
               static_cast<BilinearFormIntegrator*>(bfnlfi[i]);
            if (nlfi_marker)
            {
               hybridization->AddBdrPotConstraintIntegrator(bfi, *nlfi_marker);
            }
            else
            {
               hybridization->AddBdrPotConstraintIntegrator(bfi);
            }
         }
      }
   }
   else if (Mnl_p)
   {
      // Matches the interior choice above: FaceIntegratorsAreLinear() is
      // all-or-nothing across both lists, AND FaceConstraintMode::Live sends
      // the interior to the live slot whatever the integrators are, so it
      // must send these to the live list too. It did not: under Live with no
      // M_p, a bilinear boundary integrator (an HDGDiffusionIntegrator) went
      // to the BILINEAR boundary list, which nothing beside a live interior
      // constraint assembles, and was dropped -- the residual with and
      // without it differed by exactly zero (meq's reaction-following tau,
      // whose fitted-boundary stabilization is this). Pinned by "Live and
      // frozen face constraints are one problem with no linear potential
      // form".
      const bool linear = (fc_mode == FaceConstraintMode::Frozen)
                          && FaceIntegratorsAreLinear(Mnl_p, nl_elsewhere);
      auto bfnlfi = Mnl_p->GetBdrFaceIntegrators();
      auto bfnlfi_marker = Mnl_p->GetBdrFaceIntegratorsMarkers();
      hybridization->UseExternalBdrPotConstraintIntegrators();

      for (int i = 0; i < bfnlfi.Size(); i++)
      {
         NonlinearFormIntegrator *nlfi = bfnlfi[i];
         Array<int> *nlfi_marker = bfnlfi_marker[i];
         if (linear)
         {
            BilinearFormIntegrator *bfi =
               static_cast<BilinearFormIntegrator*>(nlfi);
            if (nlfi_marker)
            {
               hybridization->AddBdrPotConstraintIntegrator(bfi, *nlfi_marker);
            }
            else
            {
               hybridization->AddBdrPotConstraintIntegrator(bfi);
            }
         }
         else if (nlfi_marker)
         {
            hybridization->AddBdrPotConstraintIntegrator(nlfi, *nlfi_marker);
         }
         else
         {
            hybridization->AddBdrPotConstraintIntegrator(nlfi);
         }
      }
   }
   else if (Mnl)
   {
      auto bfnlfi = Mnl->GetBdrFaceIntegrators();
      auto bfnlfi_marker = Mnl->GetBdrFaceIntegratorsMarkers();
      hybridization->UseExternalBdrPotConstraintIntegrators();

      for (int i = 0; i < bfnlfi.Size(); i++)
      {
         BlockNonlinearFormIntegrator *nlfi = bfnlfi[i];
         Array<int> *nlfi_marker = bfnlfi_marker[i];
         if (nlfi_marker)
         {
            hybridization->AddBdrConstraintIntegrator(nlfi, *nlfi_marker);
         }
         else
         {
            hybridization->AddBdrConstraintIntegrator(nlfi);
         }
      }
   }

   hybridization->Init(ess_flux_tdof_list);
}

/** @brief The flux components stated on the divergence and on the flux
    constraint have to agree.

    The two shape guards inside MixedSystemHybridization compare each block against
    what the SPACE owns, which catches an unrestricted integrator on a short
    flux space and catches a restriction of the wrong SIZE. It cannot catch a
    restriction of the right size to the wrong DIRECTIONS, because both blocks
    are then exactly the shape the space expects. This can, and it is the only
    place that sees both objects.

    Silent on a configuration that restricts neither. */
static void CheckRestrictedFluxAgreement(MixedBilinearForm *B,
                                         const BilinearFormIntegrator *c_bfi)
{
   const Array<int> *cc = GetRestrictedFluxComponents(c_bfi);
   Array<BilinearFormIntegrator*> *dbfi = B->GetDBFI();
   for (int k = 0; k < dbfi->Size(); k++)
   {
      const Array<int> *bc = GetRestrictedFluxComponents((*dbfi)[k]);
      if (!bc && !cc) { continue; }
      MFEM_VERIFY(bc && cc,
                  "one of the flux divergence and the flux constraint restricts "
                  "the flux to a subset of the Cartesian directions and the "
                  "other does not. Both take the same list, or neither: "
                  "RestrictedVectorDivergenceIntegrator on the divergence form "
                  "and RestrictedNormalTraceJumpIntegrator as the constraint.");
      MFEM_VERIFY(bc->Size() == cc->Size(),
                  "the flux divergence restricts to " << bc->Size()
                  << " component(s) and the flux constraint to " << cc->Size());
      for (int i = 0; i < bc->Size(); i++)
      {
         MFEM_VERIFY((*bc)[i] == (*cc)[i],
                     "the flux divergence and the flux constraint disagree on "
                     "flux component " << i << ": direction " << (*bc)[i]
                     << " against " << (*cc)[i] << ". They describe one space "
                     "and its component order is part of it.");
      }
   }
}

bool MixedSystemForm::CanThreadAssembly() const
{
#if defined(MFEM_USE_OPENMP) && defined(MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS)
   if (!hybridization || !hybridization->ThreadHostLoops() ||
       !hybridization->GetIntegratorsThreadSafe())
   {
      return false;
   }

   // A variable-order space builds its element FE lazily, through
   // FiniteElementSpace's `var_orders` cache, and two threads asking for an
   // order that is not there yet race on it. Every other reader in this loop
   // is const. Refused rather than locked: the loop is worth having on the
   // uniform-order case it was measured on, and a lock around GetFE() would
   // be paid on every element for a configuration that is not this one.
   if ((fes_u && fes_u->IsVariableOrder()) ||
       (fes_p && fes_p->IsVariableOrder()))
   {
      return false;
   }

   return true;
#else
   return false;
#endif
}

void MixedSystemForm::Assemble(int skip_zeros)
{
   // Checked here rather than where the load is assembled, because the load is
   // usually assembled by the CALLER -- convdiff's gform is Update()d onto a
   // block of its own right-hand side -- while every caller reaches this. It
   // is a check on the REGISTRATION, so it costs one dynamic_cast per boundary
   // face integrator per assembly and fires before any arithmetic happens.
   CheckRestrictedFluxLoad(b_u.get(), fes_u->GetVDim(),
                           fes_u->GetMesh()->SpaceDimension());

   if (M_u)
   {
      if (hybridization)
      {
         // The batched route does the same element loop in one kernel, from
         // the form's DOMAIN integrators only -- the boundary faces below are
         // routed separately either way. It refuses unless
         // AssemblyMode::Batched is asked for; see
         // AssembleFluxMassMatricesBatched().
         if (!hybridization->AssembleFluxMassMatricesBatched(M_u.get()))
         {
            // Host code accumulating into A and Ae through raw pointers, which
            // ZeroBlocksOnDevice() may have zeroed on the device: taken first,
            // as every host assembly loop is. Outside the parallel region.
            hybridization->TakeLocalBlocksToHost(MixedSystemHybridization::LB_FLUX |
                                                 MixedSystemHybridization::LB_ELIM);
            const bool threaded = CanThreadAssembly();
            const int NE = fes_u->GetNE();

            // Element-wise integration
            ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
            #pragma omp parallel if (threaded)
#endif
            {
               // Per thread, which is the whole of what the reentrant
               // ComputeElementMatrix() overload needs from its caller.
               DenseMatrix elmat, work;
               IsoparametricTransformation eltrans;
#ifdef MFEM_USE_OPENMP
               #pragma omp for schedule(static)
#endif
               for (int i = 0; i < NE; i++)
               {
                  if (trap.Raised()) { continue; }
                  try
                  {
                     M_u->ComputeElementMatrix(i, elmat, eltrans, work);
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
                     M_u->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
                     hybridization->AssembleFluxMassMatrix(i, elmat);
                  }
                  catch (...) { trap.Capture(); }
               }
            }
            trap.Rethrow();
         }

         AssembleFluxMassBdrFaces(skip_zeros);
      }
      else if (reduction)
      {
         DenseMatrix elmat;

         // Element-wise integration
         for (int i = 0; i < fes_u -> GetNE(); i++)
         {
            M_u->ComputeElementMatrix(i, elmat);
#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            M_u->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            reduction->AssembleFluxMassMatrix(i, elmat);
         }
      }
      else
      {
         M_u->Assemble(skip_zeros);
      }
   }
   else if (Mnl_u)
   {
      Mnl_u->Setup();
   }

   if (B)
   {
      if (hybridization)
      {
         // **The divergence and the constraint have to name the SAME
         // directions, and shapes alone cannot say so.** Two lists of equal
         // length that differ in their entries -- {0,1} against {1,2} of
         // three -- pass every size check in the tree and assemble a
         // divergence of one pair of directions against a normal trace of
         // another. The result is a consistent-looking operator for a problem
         // nobody posed. One comparison per assembly.
         CheckRestrictedFluxAgreement(B.get(),
                                      hybridization->GetFluxConstraintIntegrator());

         // As for the two masses: the domain integrators only. B's FACE
         // integrators are a marker for the constraint on the hybridized path
         // and are never evaluated here, so there is nothing for the kernel to
         // miss; see EnableHybridization().
         if (!hybridization->AssembleDivMatricesBatched(B.get()))
         {
            // B and Be, taken first; see the flux mass.
            hybridization->TakeLocalBlocksToHost(MixedSystemHybridization::LB_DIV);
            const bool threaded = CanThreadAssembly();
            const int NE = fes_u->GetNE();

            // Element-wise integration
            ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
            #pragma omp parallel if (threaded)
#endif
            {
               DenseMatrix elmat, work;
               IsoparametricTransformation eltrans;
#ifdef MFEM_USE_OPENMP
               #pragma omp for schedule(static)
#endif
               for (int i = 0; i < NE; i++)
               {
                  if (trap.Raised()) { continue; }
                  try
                  {
                     B->ComputeElementMatrix(i, elmat, eltrans, work);
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
                     B->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
                     hybridization->AssembleDivMatrix(i, elmat);
                  }
                  catch (...) { trap.Capture(); }
               }
            }
            trap.Rethrow();
         }
      }
      else if (reduction)
      {
         DenseMatrix elmat;

         // Element-wise integration
         for (int i = 0; i < fes_u -> GetNE(); i++)
         {
            B->ComputeElementMatrix(i, elmat);
#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            B->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            reduction->AssembleDivMatrix(i, elmat);
         }

         AssembleDivLDGFaces(skip_zeros);
      }
      else
      {
         B->Assemble(skip_zeros);
      }
   }

   if (M_p)
   {
      if (hybridization)
      {
         // As for the flux mass: the domain integrators only, the faces below
         // routed separately. See AssemblePotMassMatricesBatched().
         if (!hybridization->AssemblePotMassMatricesBatched(M_p.get()))
         {
            // D, taken first; see the flux mass.
            hybridization->TakeLocalBlocksToHost(MixedSystemHybridization::LB_POT);
            const bool threaded = CanThreadAssembly();
            const int NE = fes_p->GetNE();

            // Element-wise integration
            ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
            #pragma omp parallel if (threaded)
#endif
            {
               DenseMatrix elmat, work;
               IsoparametricTransformation eltrans;
#ifdef MFEM_USE_OPENMP
               #pragma omp for schedule(static)
#endif
               for (int i = 0; i < NE; i++)
               {
                  if (trap.Raised()) { continue; }
                  try
                  {
                     M_p->ComputeElementMatrix(i, elmat, eltrans, work);
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
                     M_p->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
                     hybridization->AssemblePotMassMatrix(i, elmat);
                  }
                  catch (...) { trap.Capture(); }
               }
            }
            trap.Rethrow();
         }

         AssemblePotHDGFaces(skip_zeros);
      }
      else if (reduction)
      {
         DenseMatrix elmat;

         // Element-wise integration
         for (int i = 0; i < fes_p -> GetNE(); i++)
         {
            M_p->ComputeElementMatrix(i, elmat);
#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            M_p->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            reduction->AssemblePotMassMatrix(i, elmat);
         }

         AssemblePotLDGFaces(skip_zeros);
      }
      else
      {
         M_p->Assemble(skip_zeros);
      }
   }
   else if (Mnl_p)
   {
      Mnl_p->Setup();

      /* The potential MASS is on this NonlinearForm -- so there is no M_p and
         the block above did not run -- but its FACE constraint may be linear,
         in which case EnableHybridization() routed it to c_bfi_p. This pass is
         what fills E, G, H and D from it. Without it they stay zero, the trace
         system is singular, and GMRES returns beta = -nan on the first Newton
         step. GetPotConstraintIntegrator() is exactly "the constraint took the
         linear route", so it is the right test and not a proxy for one. */
      if (hybridization && hybridization->GetPotConstraintIntegrator())
      {
         AssemblePotHDGFaces(skip_zeros);
      }
   }

   if (b_u)
   {
      b_u->Assemble();
      b_u->SyncAliasMemory(*block_b);
   }

   if (b_p)
   {
      b_p->Assemble();
      b_p->SyncAliasMemory(*block_b);
   }

   // The skeleton load owns its storage and is not part of block_b, so it is
   // assembled here and handed to the hybridization, which is what makes both
   // routes carry it without the caller wiring anything.
   if (b_t) { b_t->Assemble(); }
}

void MixedSystemForm::Finalize(int skip_zeros)
{
   AllocBlockOp();

   if (block_op)
   {
      if (M_u)
      {
         M_u->Finalize(skip_zeros);
         block_op->SetDiagonalBlock(0, M_u.get());
      }
      else if (Mnl_u)
      {
         block_op->SetDiagonalBlock(0, Mnl_u.get());
      }

      if (M_p)
      {
         M_p->Finalize(skip_zeros);
         block_op->SetDiagonalBlock(1, M_p.get(), (bsym)?(-1.):(+1.));
      }
      else if (Mnl_p)
      {
         block_op->SetDiagonalBlock(1, Mnl_p.get(), (bsym)?(-1.):(+1.));
      }

      if (B)
      {
         B->Finalize(skip_zeros);

         if (!opBt.Ptr()) { ConstructBT(B.get()); }

         block_op->SetBlock(0, 1, opBt.Ptr(), (bsym)?(-1.):(+1.));
         block_op->SetBlock(1, 0, B.get(), (bsym)?(-1.):(+1.));
      }
   }

   if (hybridization)
   {
      hybridization->Finalize();
   }
   else if (reduction)
   {
      reduction->Finalize();
   }
}

void MixedSystemForm::FormLinearSystem(
   const Array<int> &ess_flux_tdof_list,
   BlockVector &x, BlockVector &b, OperatorHandle &A, Vector &X_, Vector &B_,
   int copy_interior)
{
   const SparseMatrix *P = fes_u->GetConformingProlongation();

   if (assembly != AssemblyLevel::LEGACY)
   {
      AllocBlockOp(true);

      if (!P)
      {
         X_.MakeRef(x, 0, x.Size());
         B_.MakeRef(b, 0, b.Size());
      }
      else
      {
         X_.SetSize(toffsets.Last());
         B_.SetSize(toffsets.Last());
      }

      BlockVector X_b(X_, toffsets), B_b(B_, toffsets);

      Array<int> ess_pot_tdof_list;//empty for discontinuous potentials

      // flux
      if (M_u)
      {
         M_u->FormLinearSystem(ess_flux_tdof_list, x.GetBlock(0), b.GetBlock(0), opM_u,
                               X_b.GetBlock(0), B_b.GetBlock(0), copy_interior);
         block_op->SetDiagonalBlock(0, opM_u.Ptr());
      }
      else
      {
         if (Mnl_u)
         {
            Mnl_u->SetEssentialTrueDofs(ess_flux_tdof_list);
            B_b.GetBlock(0).SetSubVector(ess_flux_tdof_list, 0.);
            block_op->SetDiagonalBlock(0, Mnl_u.get());
         }
         else if (Mnl)
         {
            Array<Array<int>*> ess_tdof_lists
            {
               const_cast<Array<int>*>(&ess_flux_tdof_list),
               const_cast<Array<int>*>(&ess_pot_tdof_list)
            };
            Array<Vector*> rhss
            {
               &B_b.GetBlock(0),
               &B_b.GetBlock(1)
            };
            Mnl->SetEssentialTrueDofs(ess_tdof_lists, rhss);
         }

         if (P)
         {
            P->MultTranspose(b.GetBlock(0), B_b.GetBlock(0));
            const Operator *R = fes_u->GetRestrictionOperator();
            R->Mult(x.GetBlock(0), X_b.GetBlock(0));
         }

         if (!copy_interior)
         {
            X_b.GetBlock(0).SetSubVectorComplement(ess_flux_tdof_list, 0.0);
         }
      }

      // potential
      if (M_p)
      {
         Operator *oper_M;
         M_p->FormSystemOperator(ess_pot_tdof_list, oper_M);
         opM_p.Reset(oper_M);
         block_op->SetDiagonalBlock(1, opM_p.Ptr(), (bsym)?(-1.):(+1.));
      }
      else if (Mnl_p)
      {
         block_op->SetDiagonalBlock(1, Mnl_p.get(), (bsym)?(-1.):(+1.));
      }

      if (P)
      {
         B_b.GetBlock(1) = b.GetBlock(1);
      }

      if (copy_interior && P)
      {
         X_b.GetBlock(1) = x.GetBlock(1);
      }
      else
      {
         X_b.GetBlock(1) = 0.;
      }

      // divergence
      if (B)
      {
         Vector bp(fes_p->GetVSize()), Bp;
         bp = 0.;

         B->FormRectangularLinearSystem(ess_flux_tdof_list, ess_pot_tdof_list,
                                        x.GetBlock(0), bp, opB, X_b.GetBlock(0), Bp);

         if (bsym)
         {
            //In the case of the symmetrized system, the sign is opposite!
            B_b.GetBlock(1) -= Bp;
         }
         else
         {
            B_b.GetBlock(1) += Bp;
         }

         ConstructBT(opB);

         block_op->SetBlock(0, 1, opBt.Ptr(), (bsym)?(-1.):(+1.));
         block_op->SetBlock(1, 0, opB.Ptr(), (bsym)?(-1.):(+1.));
      }

      if (Mnl)
      {
         A.Reset(this, false);
      }
      else
      {
         A.Reset(block_op.get(), false);
      }

      return;
   }

   FormSystemMatrix(ess_flux_tdof_list, A);

   if (!P) // conforming space
   {
      if (hybridization || reduction)
      {
         // Reduction to the single equation system
         EliminateVDofsInRHS(ess_flux_tdof_list, x, b);
         if (hybridization)
         {
            hybridization->ReduceRHS(b, B_);
         }
         else
         {
            reduction->ReduceRHS(b, B_);
         }

         if (X_.Size() != B_.Size())
         {
            X_.SetSize(B_.Size());
            X_ = 0.0;
         }
         else if (!copy_interior)
         {
            X_ = 0.0;
         }
         else if (hybridization)
         {
            hybridization->EliminateTraceTrueDofsInRHS(X_, B_);
         }
      }
      else
      {
         // A, X and B point to the same data as mat, x and b
         EliminateVDofsInRHS(ess_flux_tdof_list, x, b);
         X_.MakeRef(x, 0, x.Size());
         B_.MakeRef(b, 0, b.Size());
         if (!copy_interior)
         {
            x.GetBlock(0).SetSubVectorComplement(ess_flux_tdof_list, 0.0);
            x.GetBlock(1) = 0.;
         }
      }
   }
   else // non-conforming space
   {
      if (hybridization || reduction)
      {
         // Reduction to the Lagrange multipliers system
         const SparseMatrix *R = fes_u->GetConformingRestriction();
         BlockVector conf_b(toffsets), conf_x(toffsets);
         P->MultTranspose(b.GetBlock(0), conf_b.GetBlock(0));
         conf_b.GetBlock(1) = b.GetBlock(1);
         R->Mult(x.GetBlock(0), conf_x.GetBlock(0));
         conf_x.GetBlock(1) = x.GetBlock(1);
         EliminateTrueDofsInRHS(ess_flux_tdof_list, conf_x, conf_b);
         R->MultTranspose(conf_b.GetBlock(0),
                          b.GetBlock(0)); // store eliminated rhs in b
         b.GetBlock(1) = conf_b.GetBlock(1);
         if (hybridization)
         {
            hybridization->ReduceRHS(conf_b, B_);
         }
         else
         {
            reduction->ReduceRHS(conf_b, B_);
         }

         if (X_.Size() != B_.Size())
         {
            X_.SetSize(B_.Size());
            X_ = 0.0;
         }
         else if (!copy_interior)
         {
            X_ = 0.0;
         }
         else if (hybridization)
         {
            hybridization->EliminateTraceTrueDofsInRHS(X_, B_);
         }
      }
      else
      {
         // Variational restriction with P
         const SparseMatrix *R = fes_u->GetConformingRestriction();
         B_.SetSize(toffsets.Last());
         BlockVector block_B(B_, toffsets);
         P->MultTranspose(b.GetBlock(0), block_B.GetBlock(0));
         block_B.GetBlock(1) = b.GetBlock(1);
         X_.SetSize(toffsets.Last());
         BlockVector block_X(X_, toffsets);
         R->Mult(x.GetBlock(0), block_X.GetBlock(0));
         block_X.GetBlock(1) = x.GetBlock(1);
         EliminateTrueDofsInRHS(ess_flux_tdof_list, block_X, block_B);
         if (!copy_interior)
         {
            block_X.GetBlock(0).SetSubVectorComplement(ess_flux_tdof_list, 0.0);
            block_X.GetBlock(1) = 0.;
         }
      }
   }
}

void MixedSystemForm::FormLinearSystem(const Array<int> &ess_flux_tdof_list,
                                       BlockVector &x, OperatorHandle &A,
                                       Vector &X_, Vector &B_, int copy_interior)
{
   AllocRHS();

   FormLinearSystem(ess_flux_tdof_list, x, *block_b, A, X_, B_, copy_interior);
}

void MixedSystemForm::FormSystemMatrix(const Array<int> &ess_flux_tdof_list,
                                       OperatorHandle &A)
{
   AllocBlockOp(true);

   if (block_op)
   {
      Array<int> ess_pot_tdof_list;//empty for discontinuous potentials

      if (M_u)
      {
         M_u->FormSystemMatrix(ess_flux_tdof_list, opM_u);
         block_op->SetDiagonalBlock(0, opM_u.Ptr());
      }
      else if (Mnl_u)
      {
         Mnl_u->SetEssentialTrueDofs(ess_flux_tdof_list);
         block_op->SetDiagonalBlock(0, Mnl_u.get());
      }
      else if (Mnl)
      {
         Array<Array<int>*> ess_tdof_lists
         {
            const_cast<Array<int>*>(&ess_flux_tdof_list),
            const_cast<Array<int>*>(&ess_pot_tdof_list)
         };
         Array<Vector*> rhss(2); rhss = NULL;
         Mnl->SetEssentialTrueDofs(ess_tdof_lists, rhss);
      }

      if (M_p)
      {
         M_p->FormSystemMatrix(ess_pot_tdof_list, opM_p);
         block_op->SetDiagonalBlock(1, opM_p.Ptr(), (bsym)?(-1.):(+1.));
      }
      else if (Mnl_p)
      {
         block_op->SetDiagonalBlock(1, Mnl_p.get(), (bsym)?(-1.):(+1.));
      }

      if (B)
      {
         B->FormRectangularSystemMatrix(ess_flux_tdof_list, ess_pot_tdof_list, opB);

         ConstructBT(opB);

         block_op->SetBlock(0, 1, opBt.Ptr(), (bsym)?(-1.):(+1.));
         block_op->SetBlock(1, 0, opB.Ptr(), (bsym)?(-1.):(+1.));
      }
   }

   if (hybridization)
   {
      hybridization->Finalize();
      if (!Mnl_u && !Mnl_p && !Mnl)
      {
         A.Reset(&hybridization->GetMatrix(), false);
      }
      else
      {
         A.Reset(hybridization.get(), false);
      }
   }
   else if (reduction)
   {
      reduction->Finalize();
      if (!Mnl_u && !Mnl_p && !Mnl)
      {
         A.Reset(&reduction->GetMatrix(), false);
      }
      else
      {
         A.Reset(reduction.get(), false);
      }
   }
   else
   {
      A.Reset(this, false);
   }
}

void MixedSystemForm::RecoverFEMSolution(const Vector &X, const BlockVector &b,
                                         BlockVector &x)
{
   const SparseMatrix *P = fes_u->GetConformingProlongation();
   if (!P) // conforming space
   {
      if (hybridization)
      {
         hybridization->ComputeSolution(b, X, x);
      }
      else if (reduction)
      {
         reduction->ComputeSolution(b, X, x);
      }
      else
      {
         BlockVector X_b(const_cast<Vector&>(X), offsets);
         if (M_u)
         {
            M_u->RecoverFEMSolution(X_b.GetBlock(0), b.GetBlock(0), x.GetBlock(0));
         }
         if (M_p)
         {
            M_p->RecoverFEMSolution(X_b.GetBlock(1), b.GetBlock(1), x.GetBlock(1));
         }
      }
   }
   else // non-conforming space
   {
      if (hybridization || reduction)
      {
         // Primal unknowns recovery
         const SparseMatrix *R = fes_u->GetConformingRestriction();
         BlockVector conf_b(toffsets), conf_x(toffsets);
         P->MultTranspose(b.GetBlock(0), conf_b.GetBlock(0));
         conf_b.GetBlock(1) = b.GetBlock(1);
         R->Mult(x.GetBlock(0), conf_x.GetBlock(0));
         conf_x.GetBlock(1) = x.GetBlock(1);

         if (hybridization)
         {
            hybridization->ComputeSolution(conf_b, X, conf_x);
         }
         else
         {
            reduction->ComputeSolution(conf_b, X, conf_x);
         }

         P->Mult(conf_x.GetBlock(0), x.GetBlock(0));
         x.GetBlock(1) = conf_x.GetBlock(1);
      }
      else
      {
         // Apply conforming prolongation
         BlockVector X_b(const_cast<Vector&>(X), toffsets);
         P->Mult(X_b.GetBlock(0), x.GetBlock(0));
         x.GetBlock(1) = X_b.GetBlock(1);
      }
   }
}

void MixedSystemForm::RecoverFEMSolution(const Vector &X, BlockVector &x)
{
   MFEM_ASSERT(block_b, "RHS does not exist");

   RecoverFEMSolution(X, *block_b, x);
}

/** @brief Whether @a integ is a T, looking inside a block-diagonal wrapper.

    A system installs one VectorBlockDiagonalIntegrator per term, replicating a
    scalar integrator once per equation. A dynamic_cast for a particular
    integrator type therefore has to look inside it: the wrapper is not a
    ConvectionIntegrator however convective its blocks are, and a filter that
    does not unwrap classifies every term of a system as the opposite of what
    it is. BilinearFormIntegrator derives from NonlinearFormIntegrator, so this
    serves the non-linear lists too. */
template <typename T>
static bool IsOrWraps(NonlinearFormIntegrator *integ)
{
   if (dynamic_cast<T*>(integ)) { return true; }
   if (auto *blk = dynamic_cast<VectorBlockDiagonalIntegrator*>(integ))
   {
      // The blocks of one wrapper are replicas of a single term, so the first
      // decides for all of them.
      return dynamic_cast<T*>(blk->GetIntegrator(0)) != NULL;
   }
   return false;
}

void MixedSystemForm::ReconstructTotalFlux(const BlockVector &sol,
                                           const Vector &sol_r, GridFunction &ut) const
{
   ReconstructTotalFluxOn(sol, sol_r, ut, nullptr, nullptr);
}

void MixedSystemForm::MakeTotalFluxSpace(GridFunction &ut) const
{
   if (ut.FESpace()) { return; }
   const int neq = fes_p->GetVDim();
   Mesh *mesh = fes_u->GetMesh();
   const int dim = fes_u->GetMesh()->Dimension();
   const FiniteElementCollection *u_coll = fes_u->FEColl();
   int ut_order = u_coll->GetOrder();
   if (dynamic_cast<const RT_FECollection*>(u_coll)
       || dynamic_cast<const BrokenRT_FECollection*>(u_coll)) { ut_order--; }
   FiniteElementCollection *ut_coll = new RT_FECollection(ut_order, dim);
   FiniteElementSpace *ut_space = NULL;
#ifdef MFEM_USE_MPI
   ParMesh *pmesh = dynamic_cast<ParMesh*>(mesh);
   if (pmesh)
   {
      ut_space = new ParFiniteElementSpace(pmesh, ut_coll, neq);
   }
   else
#endif //MFEM_USE_MPI
   {
      ut_space = new FiniteElementSpace(mesh, ut_coll, neq);
   }

   ut.SetSpace(ut_space);
   ut.MakeOwner(ut_coll);
   // Defined everywhere: a restricted call writes only its own elements.
   ut = 0.0;
}

bool MixedSystemForm::TotalFluxLawIsIdentity() const
{
   // ReconstructTotalFluxOn()'s choice of law, asked the same way.
   if (M_p && M_p->GetDBFI())
   {
      for (BilinearFormIntegrator *dbfi : *M_p->GetDBFI())
      {
         if (dynamic_cast<ConvectionIntegrator*>(dbfi)
             || dynamic_cast<ConservativeConvectionIntegrator*>(dbfi))
         { return false; }
      }
   }
   else if (Mnl_p && Mnl_p->GetDNFI())
   {
      for (NonlinearFormIntegrator *dnfi : *Mnl_p->GetDNFI())
      {
         if (dynamic_cast<ConvectionIntegrator*>(dnfi)
             || dynamic_cast<ConservativeConvectionIntegrator*>(dnfi)
             || dynamic_cast<HyperbolicFormIntegrator*>(dnfi))
         { return false; }
      }
   }
   return true;
}

bool MixedSystemForm::TotalFluxLawIsAffine() const
{
   if (M_p && M_p->GetDBFI()) { return true; }
   if (Mnl_p && Mnl_p->GetDNFI())
   {
      for (NonlinearFormIntegrator *dnfi : *Mnl_p->GetDNFI())
      {
         // The first convective integrator decides the law, as there.
         if (dynamic_cast<ConvectionIntegrator*>(dnfi)
             || dynamic_cast<ConservativeConvectionIntegrator*>(dnfi))
         { return true; }
         if (dynamic_cast<HyperbolicFormIntegrator*>(dnfi)) { return false; }
      }
   }
   return true;
}

void MixedSystemForm::ReconstructTotalFluxOn(const BlockVector &sol,
                                             const Vector &sol_r, GridFunction &ut,
                                             const Array<int> *face_list,
                                             const Array<int> *elem_list) const
{
   if (!hybridization) { return; }

   // One field or many. The total flux carries one block per equation and the
   // block layout is the one the whole branch uses -- equation outermost --
   // so the space below is built with vdim rather than as a scalar. The three
   // spaces have to agree on the count: the flux law is stated per equation
   // (see MixedSystemHybridization::total_flux_fun) and the constraint's face dofs
   // are what the total flux's are matched against.
   const int neq = fes_p->GetVDim();
   MFEM_VERIFY(neq == hybridization->ConstraintFESpace()->GetVDim(),
               "the potential carries " << neq << " field(s) and the trace "
               << hybridization->ConstraintFESpace()->GetVDim()
               << "; reconstruction needs them equal");

   // automatically set up the finite element space
   MakeTotalFluxSpace(ut);

   VectorCoefficient *vel = NULL;
   const FluxFunction *flux_fun = NULL;
   if (M_p && M_p->GetDBFI())
   {
      auto &dbfis = *M_p->GetDBFI();
      if (dbfis.Size())
      {
         for (BilinearFormIntegrator *dbfi : dbfis)
         {
            auto *ci = dynamic_cast<ConvectionIntegrator*>(dbfi);
            if (ci) { vel = &ci->GetVelocity(); break; }

            auto *cci = dynamic_cast<ConservativeConvectionIntegrator*>(dbfi);
            if (cci) { vel = &cci->GetVelocity(); break; }
         }
      }
   }
   else if (Mnl_p && Mnl_p->GetDNFI())
   {
      auto &dnfis = *Mnl_p->GetDNFI();
      if (dnfis.Size())
      {
         for (NonlinearFormIntegrator *dnfi : dnfis)
         {
            auto *ci = dynamic_cast<ConvectionIntegrator*>(dnfi);
            if (ci) { vel = &ci->GetVelocity(); break; }

            auto *cci = dynamic_cast<ConservativeConvectionIntegrator*>(dnfi);
            if (cci) { vel = &cci->GetVelocity(); break; }

            auto *hi = dynamic_cast<HyperbolicFormIntegrator*>(dnfi);
            if (hi) { flux_fun = &hi->GetFluxFunction(); break; }
         }
      }
   }

   if (vel)
   {
      auto fx = [vel](ElementTransformation &Tr, const Vector &q,
                      const Vector &p, Vector &qt)
      {
         qt = q;

         // One velocity, every equation convected by it: the block of
         // equation e picks up p(e) times it.
         const int neq = p.Size();
         const int dim = q.Size() / neq;
         Vector cp(dim);
         vel->Eval(cp, Tr, Tr.GetIntPoint());
         for (int e = 0; e < neq; e++)
         {
            Vector qt_e(qt.GetData() + e * dim, dim);
            qt_e.Add(p(e), cp);
         }
      };
      hybridization->ReconstructTotalFluxOn(sol, sol_r, fx, ut, face_list,
                                            elem_list);
   }
   else if (flux_fun)
   {
      auto fx = [flux_fun](ElementTransformation &Tr, const Vector &q,
                           const Vector &p, Vector &qt)
      {
         qt = q;

         // ComputeFlux() is already stated per equation -- a state vector in,
         // an (neq x dim) flux out -- so only the shape passed to it moves.
         const int neq = p.Size();
         Vector qc(q.Size());
         DenseMatrix flux(qc.GetData(), neq, q.Size() / neq);
         flux_fun->ComputeFlux(p, Tr, flux);
         qt += qc;
      };
      hybridization->ReconstructTotalFluxOn(sol, sol_r, fx, ut, face_list,
                                            elem_list);
   }
   else
   {
      // The identity law is the one a kernel can take without a callback.
      // The batched route is a whole-mesh pass; a list takes the loop.
      if (!face_list && !elem_list &&
          hybridization->ReconstructTotalFluxBatched(sol, sol_r, ut)) { return; }

      auto fx = [](ElementTransformation &Tr, const Vector &q, const Vector &p,
                   Vector &qt)
      {
         qt = q;
      };
      hybridization->ReconstructTotalFluxOn(sol, sol_r, fx, ut, face_list,
                                            elem_list);
   }
}

void MixedSystemForm::ReconstructFluxAndPot(const BlockVector &sol,
                                            const GridFunction &ut, GridFunction &u,
                                            GridFunction &p, GridFunction &tr) const
{
   ReconstructFluxAndPotOn(sol, ut, u, p, tr, nullptr, nullptr);
}

void MixedSystemForm::ReconstructFluxAndPotOn(const BlockVector &sol,
                                              const GridFunction &ut, GridFunction &u,
                                              GridFunction &p, GridFunction &tr,
                                              const Array<int> *elem_list,
                                              ReconFreeze *freeze,
                                              MixedSystemFluxLawSeam *law) const
{
   ReconstructFluxAndPotOn(sol, ut, u, p, tr, elem_list, freeze, law, nullptr);
}

void MixedSystemForm::ReconstructFluxAndPotOn(const BlockVector &sol,
                                              const GridFunction &ut, GridFunction &u,
                                              GridFunction &p, GridFunction &tr,
                                              const Array<int> *elem_list,
                                              ReconFreeze *freeze,
                                              MixedSystemFluxLawSeam *law,
                                              ReconTangent *tangent) const
{
   if (!hybridization) { return; }

   // One field or many; see ReconstructTotalFlux() above for the layout and
   // why the two counts have to agree.
   const int neq = fes_p->GetVDim();
   MFEM_VERIFY(neq == hybridization->ConstraintFESpace()->GetVDim(),
               "the potential carries " << neq << " field(s) and the trace "
               << hybridization->ConstraintFESpace()->GetVDim()
               << "; reconstruction needs them equal");

   // flux space
   if (!u.FESpace())
   {
      Mesh *mesh = fes_u->GetMesh();
      const FiniteElementCollection *u_coll = fes_u->FEColl();
      int us_order = u_coll->GetOrder() + 1;
      if (dynamic_cast<const RT_FECollection*>(u_coll)
          || dynamic_cast<const BrokenRT_FECollection*>(u_coll)) { us_order--; }
      const int vdim = fes_u->GetVDim();
      FiniteElementCollection *us_coll = u_coll->Clone(us_order);
      FiniteElementSpace *us_space;
#ifdef MFEM_USE_MPI
      ParMesh *pmesh = dynamic_cast<ParMesh*>(mesh);
      if (pmesh)
      {
         us_space = new ParFiniteElementSpace(pmesh, us_coll, vdim);
      }
      else
#endif //MFEM_USE_MPI
      {
         us_space = new FiniteElementSpace(mesh, us_coll, vdim);
      }

      u.SetSpace(us_space);
      u.MakeOwner(us_coll);
      // Defined everywhere: a restricted call writes only its own elements.
      u = 0.0;
   }

   // potential space
   if (!p.FESpace())
   {
      Mesh *mesh = fes_p->GetMesh();
      const FiniteElementCollection *p_coll = fes_p->FEColl();
      const int ps_order = p_coll->GetOrder() + 1;
      FiniteElementCollection *ps_coll = p_coll->Clone(ps_order);
      FiniteElementSpace *ps_space;
#ifdef MFEM_USE_MPI
      ParMesh *pmesh = dynamic_cast<ParMesh*>(mesh);
      if (pmesh)
      {
         ps_space = new ParFiniteElementSpace(pmesh, ps_coll, neq);
      }
      else
#endif //MFEM_USE_MPI
      {
         ps_space = new FiniteElementSpace(mesh, ps_coll, neq);
      }
      p.SetSpace(ps_space);
      p.MakeOwner(ps_coll);
      // Defined everywhere: a restricted call writes only its own elements.
      p = 0.0;
   }

   // trace space
   if (!tr.FESpace())
   {
      Mesh *mesh = fes_u->GetMesh();
      const FiniteElementCollection *tr_coll =
         hybridization->ConstraintFESpace()->FEColl();
      int trs_order = tr_coll->GetOrder() + 1;
      if (dynamic_cast<const RT_FECollection*>(tr_coll)) { trs_order--; }
      FiniteElementCollection *trs_coll = tr_coll->Clone(trs_order);
      FiniteElementSpace *trs_space;
#ifdef MFEM_USE_MPI
      ParMesh *pmesh = dynamic_cast<ParMesh*>(mesh);
      if (pmesh)
      {
         trs_space = new ParFiniteElementSpace(pmesh, trs_coll, neq);
      }
      else
#endif //MFEM_USE_MPI
      {
         trs_space = new FiniteElementSpace(mesh, trs_coll, neq);
      }

      tr.SetSpace(trs_space);
      tr.MakeOwner(trs_coll);
      // Defined everywhere: a restricted call writes only its own elements.
      tr = 0.0;
   }

   GridFunction pc(const_cast<FiniteElementSpace*>(fes_p),
                   const_cast<Vector&>(sol.GetBlock(1)), 0);

   // A solution-dependent flux law has no linear mass form to lift onto the
   // enriched space, so one is built by freezing the law at the computed
   // potential. That has to be redone every call, hence the form cannot be
   // cached in that case.
   //
   // Decided on the flux mass's DOMAIN integrators, not on the form's
   // existence: only those are lifted (see below), so a flux mass form holding
   // nothing but boundary-face terms -- an extension's HDGExtensionIntegrator
   // is one -- is, for the local problem, no flux mass at all. Tested on
   // M_u's existence, such a form took the lift branch, lifted nothing, and
   // the law on the block form was silently never consulted.
   const bool Mu_domain = M_u && M_u->GetDBFI()->Size();
   const bool Mnlu_domain = Mnl_u && Mnl_u->GetDNFI()->Size();
   const bool frozen_flux = !Mu_domain && !Mnlu_domain;

   // A law beside a linear flux mass would be dropped the same way, since only
   // one of the two is lifted. Nothing builds that today, so it is refused
   // rather than supported.
   if (!frozen_flux && Mnl)
   {
      for (BlockNonlinearFormIntegrator *bnlfi : Mnl->GetDomainIntegrators())
      {
         MFEM_VERIFY(!dynamic_cast<MixedConductionNLFIntegrator*>(bnlfi),
                     "Reconstruction lifts either a flux mass form's domain "
                     "integrators or a MixedConductionNLFIntegrator's law, "
                     "not both: the law beside the "
                     << (Mu_domain ? "bilinear" : "nonlinear")
                     << " flux mass would be dropped.");
      }
   }

   // define reconstructed MixedSystemForm
   if (frozen_flux || !reconstruction ||
       reconstruction->FluxFESpace() != u.FESpace() ||
       reconstruction->PotentialFESpace() != p.FESpace())
   {
      reconstruction.reset(new MixedSystemForm(u.FESpace(), p.FESpace()));

      // Only the domain integrators of the flux mass are lifted, and that is
      // deliberate rather than an omission -- see the note above the class
      // definition of the reconstruction in mixed_system_form.hpp. The local problem
      // is not the assembled problem restricted to an element: its trace is
      // free on every face, boundary faces included, and the boundary
      // condition reaches it through the reconstructed total flux and the
      // element average rather than through the forms. Lifting a boundary
      // face term onto it was tried and measured, and it costs the
      // postprocessed potential its order -- k+2 falls to about 1.25 on the
      // extension miniapp, with the error 5e4 times larger at k = 2.
      BilinearForm *Mu_s = reconstruction->GetFluxMassForm();
      if (Mu_domain)
      {
         auto Mu_dbfi = *M_u->GetDBFI();
         for (BilinearFormIntegrator *bfi : Mu_dbfi)
         {
            Mu_s->AddDomainIntegrator(bfi);
         }
         Mu_s->UseExternalIntegrators();
      }
      else if (!frozen_flux)
      {
         // A nonlinear flux form carrying linear integrators -- convdiff's
         // -nlu -- can have its mass reused exactly as it stands.
         for (NonlinearFormIntegrator *nlfi : *Mnl_u->GetDNFI())
         {
            auto *bfi = dynamic_cast<BilinearFormIntegrator*>(nlfi);
            MFEM_VERIFY(bfi, "Reconstruction needs a flux mass that assembles "
                        "as a bilinear form.");
            Mu_s->AddDomainIntegrator(bfi);
         }
         Mu_s->UseExternalIntegrators();
      }
      else
      {
         const MixedFluxFunction *flux_fun = NULL;
         if (Mnl)
         {
            for (BlockNonlinearFormIntegrator *bnlfi : Mnl->GetDomainIntegrators())
            {
               auto *mc = dynamic_cast<MixedConductionNLFIntegrator*>(bnlfi);
               if (mc) { flux_fun = &mc->GetFluxFunction(); break; }
            }
         }
         MFEM_VERIFY(flux_fun, "Reconstruction found no flux mass: neither a "
                     "bilinear form nor a MixedConductionNLFIntegrator to "
                     "linearise.");

         // Linearise about the computed potential. Mu_s owns the integrator;
         // the coefficient it points at is held by this MixedSystemForm, and is
         // replaced only after the old form has been destroyed above.
         Mu_nl_coeff.reset(new FrozenDualFluxCoefficient(*flux_fun, pc));
         const FiniteElement *fe_u = u.FESpace()->GetFE(0);
         if (fe_u->GetRangeType() == FiniteElement::VECTOR)
         {
            // An H(div) flux carrying a system has no integrator to lift onto.
            // FrozenDualFluxCoefficient is neq*dim square, which is what
            // VectorMassIntegrator wants for a scalar-range flux space of that
            // vdim; VectorFEMassIntegrator instead reads a dim-square
            // coefficient and returns an ndof-square block, so at neq > 1 the
            // element matrix comes out neq times too small in each direction
            // and the local solve runs off the end of it -- a segfault in
            // LUFactors::Solve, found by running this path rather than by
            // reading it.
            //
            // A block-diagonal wrapper is NOT the repair. The law couples the
            // fields -- D is neq-square -- so the flux mass block (i,j) is
            // the integral of D_ij(p) phi_a . phi_b, which is not block
            // diagonal and which no integrator in the tree assembles. What is
            // missing is a genuinely coupled vector-FE mass, and writing one
            // is a piece of work rather than a fix. The scalar-range flux
            // space has this at every neq today.
            MFEM_VERIFY(neq == 1,
                        "the rich reconstruction cannot lift a solution-"
                        "dependent flux law onto an H(div) flux space "
                        "carrying " << neq << " fields: the frozen law "
                        "couples them and VectorFEMassIntegrator assembles "
                        "one field's block. Use a discontinuous flux space, "
                        "or HDGPotentialPostprocessor, which is general in "
                        "vdim");
            Mu_s->AddDomainIntegrator(new VectorFEMassIntegrator(*Mu_nl_coeff));
         }
         else
         {
            Mu_s->AddDomainIntegrator(new VectorMassIntegrator(*Mu_nl_coeff));
         }
      }

      MixedBilinearForm *B_s = reconstruction->GetFluxDivForm();
      auto B_dbfi = *B->GetDBFI();
      for (BilinearFormIntegrator *bfi : B_dbfi)
      {
         B_s->AddDomainIntegrator(bfi);
      }
      B_s->UseExternalIntegrators();

      if (M_p)
      {
         BilinearForm *Mp_s = reconstruction->GetPotentialMassForm();
         auto Mp_dbfi = *M_p->GetDBFI();
         for (BilinearFormIntegrator *bfi : Mp_dbfi)
         {
            // A reaction-like term is not part of the local problem the
            // postprocessing solves. NPC eq (25) is a pure Neumann problem in
            // the enriched potential, driven by the total flux and closed by
            // the element average; it carries the diffusion and the
            // stabilisation and nothing else. Convective and hyperbolic terms
            // are kept because they *are* the local operator here; the rest
            // are omitted rather than moved to the right-hand side.
            if (IsOrWraps<ConvectionIntegrator>(bfi)
                || IsOrWraps<ConservativeConvectionIntegrator>(bfi))
            {
               Mp_s->AddDomainIntegrator(bfi);
            }
         }

         auto Mt_fbfi = *M_p->GetFBFI();
         for (BilinearFormIntegrator *fbfi : Mt_fbfi)
         {
            Mp_s->AddInteriorFaceIntegrator(fbfi);
         }

         Mp_s->UseExternalIntegrators();
      }
   }

   // The potential block on a non-linear form. There is nothing to lift onto
   // the enriched space -- a non-linear integrator has no element matrix -- so
   // the element term is taken as the Jacobian frozen at the computed
   // potential, which is the same treatment the flux mass gets above and
   // reduces to the M_p branch exactly when the integrators are bilinear.
   // The list is refreshed on every call because the freezing point moves.
   Mp_nl_lift.DeleteAll();
   if (!M_p && Mnl_p)
   {
      for (NonlinearFormIntegrator *nlfi : *Mnl_p->GetDNFI())
      {
         Mp_nl_lift.Append(nlfi);
      }

      // The face constraint comes from the hybridization, whose non-linear
      // potential integrator is the sum of exactly these. Its gradient is
      // taken at the computed potential and at a zero trace, which is only
      // the block the local problem needs if the trace cannot enter it --
      // the reconstruction is never given the trace solution. Refuse rather
      // than linearise about a state that is not the computed one.
      for (NonlinearFormIntegrator *nlfi : Mnl_p->GetInteriorFaceIntegrators())
      {
         auto *bfi = dynamic_cast<BilinearFormIntegrator*>(nlfi);
         MFEM_VERIFY(bfi, "Reconstruction needs a potential constraint whose "
                     "gradient does not depend on the trace; this one is "
                     "genuinely non-linear on the face.");
         // A state-dependent one is taken FROZEN AS DATA by the batched
         // route (MixedSystemHybridization::FreezeFaceStabilization()); the
         // per-element route refuses it again where it would read it.
         auto *hdi = dynamic_cast<HDGDiffusionIntegrator*>(nlfi);
         MFEM_VERIFY(!hdi || !hdi->GetStabilization()
                     || hdi->GetStabilization()->IsConstant()
                     || hybridization->HasFrozenFaceStabilization(),
                     "Reconstruction needs a potential constraint whose "
                     "gradient does not depend on the trace; this "
                     "stabilization is state dependent. Freeze it at the "
                     "solved state (FreezeFaceStabilization(), batched route "
                     "only) or make it IsConstant().");
      }
   }

   // The frozen law's value at zero flux goes to the local problem's flux
   // right-hand side; see FrozenDualFluxOffsetCoefficient.
   const auto *frozen = frozen_flux
                        ? dynamic_cast<const FrozenDualFluxCoefficient*>(Mu_nl_coeff.get())
                        : nullptr;
   reconstruction->ReconstructFluxAndPot(*hybridization, pc, ut, u, p, tr,
                                         &Mp_nl_lift, frozen, elem_list, freeze,
                                         law, tangent);
}

namespace
{

/** @brief Per-thread scratch for the element body of
    MixedSystemForm::ReconstructFluxAndPot().

    Everything that body used to declare above its element loop, plus the two
    pieces the reentrant ComputeElementMatrix() overloads take from their
    caller and the three transformations that stand in for the Mesh's shared
    ones. Hoisted rather than declared per element for the reason this branch
    has measured twice: a per-element DenseMatrix is a malloc, and the element
    loops here were 90,949 of them before the allocation rounds.

    It is a FILE-LOCAL type, held by value on each thread's stack, so it is
    nobody's layout and no header moves for it -- the trap this branch has
    paid for eight times. */
struct ReconstructWorkspace
{
   DenseMatrix elmat, Mu_z, Mp_z, B_z, Ct_f, Ct_fz, DEGH_f, D_fz, Mp_k, P_lift;
   /// ReconstructTangent()'s A_tau(dtau): the constraint's blocks alone.
   DenseMatrix Atau;
   /// The accumulator the reentrant ComputeElementMatrix() needs when a form
   /// carries more than one domain integrator; untouched when it carries one.
   DenseMatrix ce_work;
   DenseMatrixInverse inv;
   Vector rhs, rhs_p, shape_p, shape_pc;
   Vector shape_ut, shape_tr, ut_f, rhs_f;
   Vector p_lift, trfun_z;
   Vector sol_pc, mass_p, sum_pc;
   Array<int> vdofs_u, dofs_p, dofs_pc, vdofs_ut;

   /// MixedSystemHybridization::SetLocalRefinement()'s local load, held in double,
   /// and what the one refinement pass needs; untouched when it is off.
   std::vector<double> rhs_d, sum_d;
   Vector divshape, ut_el, res, cor;
   Array<int> vdofs_ut_el;
   DofTransformation doftrans_ut;

   /// In place of the Mesh's shared element transformation, which is one
   /// object per Mesh and so a race the moment two elements are live.
   IsoparametricTransformation eltrans;
   /// In place of the Mesh's shared face transformation and its two sides.
   FaceElementTransformations facetrans;
   IsoparametricTransformation f1, f2;

   /// The element driver, one instance per thread; see its construction.
   VectorDomainLFIntegrator *bp = nullptr;
   /// A frozen law's load, one instance per thread like #bp; null unless the
   /// flux mass is a frozen law.
   LinearFormIntegrator *g = nullptr;
   Vector g_e;

   /** @brief In place of FiniteElementSpace's own `mutable DofTransformation
       DoFTrans`, which the one-argument GetElementVDofs() writes into.

       Nothing here READS the returned transformation -- the dof array itself
       is transformation independent -- so this looks like a write nobody
       cares about. It is not: SetFaceOrientations() is `Fo_ = Fo`, an
       Array<int> copy assignment, so two threads gathering dofs from one
       space at once can be allocating and freeing that member's buffer
       simultaneously. It fires only where DoFTransArray[geom] is non-null,
       i.e. an H(curl) or H(div) space whose dofs depend on face orientation,
       which is exactly the RT flux this routine also serves. Taking the
       explicit overload removes the question rather than arguing it is
       benign, and costs one object per thread. */
   DofTransformation doftrans;

   /// The scatter's own, so that it allocates nothing per element either.
   Array<int> s_vdofs_u, s_dofs_p, s_vdofs_tr;
   Vector s_sol_u, s_sol_p, s_sol_tr_f;
};

} // anonymous namespace

/** What BuildReconstructionOperator() holds fixed while it probes an element:
    the element's local matrix and, under a frozen flux law, the law's value
    at zero flux (the flux rows' load). Captured at the state on the first,
    capturing, pass and replayed on every probe after it. */
struct MixedSystemForm::ReconFreeze
{
   bool capture = true;
   /** ReconstructTangent()'s replay: the potential constraint's blocks, as
       the swapped-in dtau stabilization assembles them, applied to the
       element's own local solution at the state and moved across. */
   bool tangent = false;
   /// @a y0: the element's own local solution, taken on the capturing pass.
   struct Rec { DenseMatrix elmat; Vector g_e; Vector y0; };
   std::map<int, Rec> rec;
};

/** ReconstructTangent()'s batched directions: each one's total flux, its
    potential, its outputs, and dtau at the reconstruction table's points.
    @a declined is set where the batched route will not take them, so the
    caller can fall back having written nothing it does not overwrite. */
struct MixedSystemForm::ReconTangent
{
   std::vector<MixedSystemTangentDirection> *dirs = nullptr;
   const std::vector<Vector> *dtau_r = nullptr;
   bool declined = false;
};

void MixedSystemForm::ReconstructFluxAndPot(const MixedSystemHybridization &h,
                                            const GridFunction &pc,
                                            const GridFunction &ut, GridFunction &u,
                                            GridFunction &p, GridFunction &tr,
                                            const Array<NonlinearFormIntegrator*> *Mp_nl,
                                            const FrozenDualFluxCoefficient *frozen,
                                            const Array<int> *elem_list,
                                            ReconFreeze *freeze,
                                            MixedSystemFluxLawSeam *law,
                                            ReconTangent *tangent)
const
{
   MFEM_VERIFY(!freeze || elem_list, "a frozen reconstruction needs a list");
   BilinearFormIntegrator *c_bfi = h.GetFluxConstraintIntegrator();
   BilinearFormIntegrator *c_bfi_p = h.GetPotConstraintIntegrator();
   NonlinearFormIntegrator *c_nlfi_p = h.GetPotConstraintNonlinearIntegrator();
   const bool pot_nl = (Mp_nl && Mp_nl->Size());
   FiniteElementSpace *fes_tr = tr.FESpace();
   const FiniteElementSpace *fes_pc = pc.FESpace();
   const FiniteElementSpace *fes_ut = ut.FESpace();
   Mesh *mesh = fes_u->GetMesh();
#ifdef MFEM_USE_MPI
   ParMesh *pmesh = dynamic_cast<ParMesh*>(mesh);
#endif //MFEM_USE_MPI
   const int dim = mesh->Dimension();
   const int NE = mesh->GetNE();

   // The number of fields, and the one thing that makes the local problem
   // below a system rather than a scalar one. Every block of the element
   // matrix is neq copies of a scalar block laid out equation outermost --
   // that is what VectorBlockDiagonalIntegrator builds, what the base
   // BilinearFormIntegrator::AssembleHDGFaceMatrix(int side, ...) slices, and
   // what GetElementVDofs()/GetFaceVDofs() give locally under either
   // Ordering. So the *slicing* below needs nothing new; only the sizes, the
   // right-hand side and the closure rows do.
   const int neq = fes_p->GetVDim();
   MFEM_VERIFY(fes_tr->GetVDim() == neq && fes_ut->GetVDim() == neq,
               "the enriched trace and the total flux must carry " << neq
               << " field(s), got " << fes_tr->GetVDim() << " and "
               << fes_ut->GetVDim());

   // The element driver, per field. At neq == 1 this is bit for bit the
   // scalar DomainLFIntegrator(DivergenceGridFunctionCoefficient) it replaced
   // -- see the note in VectorDivergenceGridFunctionCoefficient::Eval(), which
   // was written to divide rather than scale by a reciprocal so that it is.
   //
   // The COEFFICIENT is shared across threads and the INTEGRATOR is not.
   // Eval() above reads the grid function and writes only its output and its
   // own locals, so one instance serves every thread; VectorDomainLFIntegrator
   // holds `shape` and `Qvec`, and although both sit behind
   // `#ifndef MFEM_THREAD_SAFE` upstream, giving each thread its own instance
   // costs nothing and takes this integrator out of the promise the caller
   // makes with SetIntegratorsThreadSafe() altogether. It is ours, not the
   // caller's, so it should not be in that promise.
   VectorDivergenceGridFunctionCoefficient bp_coeff(&ut, neq);

   // A frozen law's value at zero flux, which the flux rows carry as -(g, v);
   // see FrozenDualFluxOffsetCoefficient. Integrated on the frozen mass's
   // own rule, 2k + OrderW, since the two are halves of one dual flux. The
   // coefficient is shared as bp_coeff is, and like it is reentrant under
   // MFEM_THREAD_SAFE; the integrator is per thread as bp is, and has to be:
   // VectorFEDomainLFIntegrator's scratch is not behind that switch at all.
   std::unique_ptr<FrozenDualFluxOffsetCoefficient> g_coeff;
   if (frozen) { g_coeff.reset(new FrozenDualFluxOffsetCoefficient(*frozen)); }
   auto make_g = [&]() -> LinearFormIntegrator*
   {
      if (!g_coeff) { return nullptr; }
      if (fes_u->GetFE(0)->GetRangeType() == FiniteElement::VECTOR)
      {
         return new VectorFEDomainLFIntegrator(*g_coeff);
      }
      return new VectorDomainLFIntegrator(*g_coeff);
   };

   // The batched route, wherever everything the local problem is built from
   // has a kernel; see ReconstructFluxAndPotBatched(). What follows is the
   // per-element route, and under AssemblyMode::Serial the exact one.
   // A list, or a frozen pass, takes the per-element route: the batched one
   // is a whole-mesh pass and holds nothing per element.
   if (tangent)
   {
      // The batched tangent, or nothing: its caller falls back to the
      // per-element tangent as a whole.
      if (frozen || elem_list ||
          !ReconstructFluxAndPotBatched(h, pc, ut, u, p, tr, Mp_nl, frozen,
                                        law, tangent))
      {
         tangent->declined = true;
      }
      return;
   }
   if (!elem_list &&
       ReconstructFluxAndPotBatched(h, pc, ut, u, p, tr, Mp_nl, frozen, law))
   {
      return;
   }

   // A stabilization frozen AS DATA is the batched route's alone. Here the
   // live constraint's gradient would be taken at a zero trace and the
   // table ignored, so a state-dependent one is refused as it always was.
   if (c_nlfi_p)
   {
      Array<NonlinearFormIntegrator*> live;
      if (auto *sum = dynamic_cast<SumNLFIntegrator*>(c_nlfi_p))
      {
         for (int i = 0; i < sum->NumIntegrators(); i++)
         { live.Append(sum->GetIntegrator(i)); }
      }
      else { live.Append(c_nlfi_p); }
      for (NonlinearFormIntegrator *nlfi : live)
      {
         auto *hdi = dynamic_cast<HDGDiffusionIntegrator*>(nlfi);
         MFEM_VERIFY(!hdi || !hdi->GetStabilization()
                     || hdi->GetStabilization()->IsConstant(),
                     "the per-element reconstruction needs a constant "
                     "stabilization; one frozen as data "
                     "(FreezeFaceStabilization()) is read only by the "
                     "batched route, which declined here");
      }
   }

   // A list writes its own elements' dofs and leaves every other one as it
   // was, so only a whole-mesh pass clears.
   if (!elem_list)
   {
      u = 0.;
      p = 0.;
      tr = 0.;
   }

   // The element's faces, by whatever they are called in this dimension.
   auto element_faces = [&](int z, Array<int> &faces, Array<int> &oris)
   {
      switch (dim)
      {
         case 1:
            mesh->GetElementVertices(z, faces);
            break;
         case 2:
            mesh->GetElementEdges(z, faces, oris);
            break;
         case 3:
            mesh->GetElementFaces(z, faces, oris);
            break;
      }
   };

   // ------------------------------------------------------------------
   // One element's local problem: assembled, closed and solved into @a sol.
   // It reads the computed solution and the mesh and writes nothing outside
   // @a w and @a sol, which is what makes the loop over it parallelisable.
   // ------------------------------------------------------------------
   // MixedSystemHybridization::SetLocalRefinement() reaches the reconstruction:
   // the local load is formed and HELD in double, the solve takes it
   // rounded, and one pass against the double load refines the result. The
   // load's rounding is what sets this route's floor in single precision --
   // the divergence rows above all, a cancelling sum of flux dofs -- while
   // the local solve itself is backward stable.
   const bool refine = h.GetLocalRefinement();

   auto solve_element = [&](int z, const Array<int> &faces,
                            ReconstructWorkspace &w, Vector &sol)
   {
      fes_u->GetElementVDofs(z, w.vdofs_u, w.doftrans);
      fes_p->GetElementVDofs(z, w.dofs_p, w.doftrans);
      const int ndof_u = w.vdofs_u.Size();
      const int ndof_p = w.dofs_p.Size();
      // The scalar count, which is what every shape function and every
      // per-field offset is stated in. ndof_p is neq of these.
      const int ndof_p_s = ndof_p / neq;

      int ndof_tr = 0;
      for (int f : faces)
      {
         ndof_tr += neq * fes_tr->GetFaceElement(f)->GetDof();
      }

      const int elmat_w = ndof_u + ndof_p + ndof_tr;
      const int elmat_h = elmat_w;
      w.elmat.SetSize(elmat_h, elmat_w);
      w.elmat = 0.;
      // ReconstructTangent()'s replay; see ReconFreeze::tangent.
      const bool tangent_pass = freeze && freeze->tangent && !freeze->capture;
      if (tangent_pass)
      {
         w.Atau.SetSize(elmat_h, elmat_w);
         w.Atau = 0.;
      }

      w.rhs.SetSize(elmat_h);
      w.rhs = 0.;
      if (refine) { w.rhs_d.assign(elmat_h, 0.0); }

      const FiniteElement *fe_p = fes_p->GetFE(z);
      // The caller's own transformation rather than the Mesh's shared one.
      // The three ComputeElementMatrix() calls below refill it with this very
      // element's geometry, exactly as the one-argument overloads refilled the
      // shared one that this routine used to hold a pointer to -- so the
      // aliasing, and the answer, are what they always were.
      mesh->GetElementTransformation(z, &w.eltrans);
      ElementTransformation *Tr = &w.eltrans;

      fes_pc->GetElementVDofs(z, w.dofs_pc, w.doftrans);
      pc.GetSubVector(w.dofs_pc, w.sol_pc);
      const int ndof_pc_s = w.dofs_pc.Size() / neq;

      // The computed potential lifted onto the enriched space, the state that
      // a frozen non-linear block is taken at. The enriched space contains the
      // original one, so the embedding is exact and the lift adds nothing of
      // its own.
      if (pot_nl || c_nlfi_p)
      {
         // Project() is between the two SCALAR elements, so the lift matrix
         // is shared by every field and applied to each block in turn.
         fe_p->Project(*fes_pc->GetFE(z), *Tr, w.P_lift);
         w.p_lift.SetSize(ndof_p);
         for (int e = 0; e < neq; e++)
         {
            const Vector src(w.sol_pc.GetData() + e * ndof_pc_s, ndof_pc_s);
            Vector dst(w.p_lift.GetData() + e * ndof_p_s, ndof_p_s);
            w.P_lift.Mult(src, dst);
         }
      }

      M_u->ComputeElementMatrix(z, w.Mu_z, w.eltrans, w.ce_work);
      w.elmat.CopyMN(w.Mu_z, 0, 0);

      B->ComputeElementMatrix(z, w.B_z, w.eltrans, w.ce_work);
      w.elmat.CopyMN(w.B_z, ndof_u, 0);
      w.B_z.Neg();
      w.elmat.CopyMNt(w.B_z, 0, ndof_u);

      if (M_p)
      {
         M_p->ComputeElementMatrix(z, w.Mp_z, w.eltrans, w.ce_work);
         w.elmat.CopyMN(w.Mp_z, ndof_u, ndof_u);
      }
      else if (pot_nl)
      {
         w.Mp_z.SetSize(ndof_p);
         w.Mp_z = 0.;

         for (NonlinearFormIntegrator *nlfi : *Mp_nl)
         {
            // As in the M_p branch above: only the terms that are part of the
            // local operator are taken, and for the same reason.
            if (!IsOrWraps<ConvectionIntegrator>(nlfi)
                && !IsOrWraps<ConservativeConvectionIntegrator>(nlfi)
                && !IsOrWraps<HyperbolicFormIntegrator>(nlfi))
            {
               continue;
            }

            // For a bilinear integrator this is the element matrix itself, so
            // the branch coincides with the M_p one term by term.
            nlfi->AssembleElementGrad(*fe_p, *Tr, w.p_lift, w.Mp_k);
            w.Mp_z += w.Mp_k;
         }
         w.elmat.CopyMN(w.Mp_z, ndof_u, ndof_u);
      }

      // rhs

      w.rhs_p.MakeRef(w.rhs, ndof_u, ndof_p);

      // element term
      if (!refine)
      {
         w.bp->AssembleRHSElementVect(*fe_p, *Tr, w.rhs_p);
      }
      else
      {
         // bp's own quadrature (VectorDomainLFIntegrator's default rule, 2k)
         // with the divergence and the sums in double, per field. On an RT
         // total flux the divergence is the reference one, the Piola weight
         // cancelling, with the dof transformation applied as
         // GridFunction::GetDivergence() applies it; any other space falls
         // back to the coefficient's real_t value.
         const FiniteElement *fe_ut_el = fes_ut->GetFE(z);
         const bool rt = (fe_ut_el->GetRangeType() == FiniteElement::VECTOR);
         const int ndof_ute = fe_ut_el->GetDof();
         if (rt)
         {
            fes_ut->GetElementVDofs(z, w.vdofs_ut_el, w.doftrans_ut);
            ut.GetSubVector(w.vdofs_ut_el, w.ut_el);
            w.doftrans_ut.InvTransformPrimal(w.ut_el);
            w.divshape.SetSize(ndof_ute);
         }
         Vector qvec(neq);
         w.shape_p.SetSize(ndof_p_s);
         const IntegrationRule &ir = IntRules.Get(fe_p->GetGeomType(),
                                                  2 * fe_p->GetOrder());
         for (int q = 0; q < ir.GetNPoints(); q++)
         {
            const IntegrationPoint &ip = ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            if (rt) { fe_ut_el->CalcDivShape(ip, w.divshape); }
            else { bp_coeff.Eval(qvec, *Tr, ip); }
            fe_p->CalcPhysShape(*Tr, w.shape_p);
            for (int e = 0; e < neq; e++)
            {
               double val = 0.0;
               if (rt)
               {
                  for (int j = 0; j < ndof_ute; j++)
                  {
                     val += double(w.ut_el(e * ndof_ute + j))
                            * double(w.divshape(j));
                  }
               }
               else { val = double(Tr->Weight()) * double(qvec(e)); }
               for (int i = 0; i < ndof_p_s; i++)
               {
                  w.rhs_d[ndof_u + e * ndof_p_s + i] +=
                     double(ip.weight) * val * double(w.shape_p(i));
               }
            }
         }
         for (int i = 0; i < ndof_p; i++)
         {
            w.rhs_p(i) = real_t(w.rhs_d[ndof_u + i]);
         }
      }

      // the frozen law at zero flux, moved across
      if (w.g)
      {
         const FiniteElement *fe_u = fes_u->GetFE(z);
         w.g->SetIntRule(&IntRules.Get(fe_u->GetGeomType(),
                                       2 * fe_u->GetOrder() + Tr->OrderW()));
         if (freeze && !freeze->capture)
         {
            // The law's offset as it was at the state, not at the probe.
            w.g_e = freeze->rec.at(z).g_e;
         }
         else
         {
            w.g->AssembleRHSElementVect(*fe_u, *Tr, w.g_e);
            if (freeze) { freeze->rec.at(z).g_e = w.g_e; }
         }
         MFEM_ASSERT(w.g_e.Size() == ndof_u, "flux load size");
         for (int i = 0; i < ndof_u; i++) { w.rhs(i) -= w.g_e(i); }
         if (refine)
         {
            for (int i = 0; i < ndof_u; i++) { w.rhs_d[i] -= double(w.g_e(i)); }
         }
      }

      // face terms

      int off_tr = ndof_u + ndof_p;
      for (int f : faces)
      {
         const FiniteElement *fe_tr = fes_tr->GetFaceElement(f);
         const int ndof_tr_fs = fe_tr->GetDof();
         const int ndof_tr_f = neq * ndof_tr_fs;
         // Again the caller's own rather than the Mesh's shared cache, which
         // is one FaceElementTransformations and two IsoparametricTransforms
         // for the whole Mesh.
         mesh->GetFaceElementTransformations(f, w.facetrans, w.f1, w.f2);
         FaceElementTransformations *FTr = &w.facetrans;
#ifdef MFEM_USE_MPI
         if (FTr->Elem2No < 0 && pmesh && pmesh->FaceIsTrueInterior(f))
         {
            pmesh->GetSharedFaceTransformationsByLocalIndex(f, w.facetrans,
                                                            w.f1, w.f2);
         }
#endif //MFEM_USE_MPI

         // flux constraint
         const FiniteElement *fe_u1 = fes_u->GetFE(FTr->Elem1No);
         const FiniteElement *fe_u2 = (FTr->Elem2No >= 0)?(fes_u->GetFE(FTr->Elem2No)):
                                      (fe_u1);

         c_bfi->AssembleFaceMatrix(*fe_tr, *fe_u1, *fe_u2, *FTr, w.Ct_f);

         const int off_u = (FTr->Elem1No == z)?(0):(fe_u1->GetDof() * fes_u->GetVDim());
         w.Ct_fz.CopyMN(w.Ct_f, ndof_u, ndof_tr_f, off_u, 0);

         w.elmat.CopyMN(w.Ct_fz, 0, off_tr);
         w.elmat.CopyMNt(w.Ct_fz, off_tr, 0);

         //potential constraint
         if (c_bfi_p || c_nlfi_p)
         {
            const int side = (FTr->Elem1No == z)?(0):(1);
            if (c_bfi_p)
            {
               c_bfi_p->AssembleHDGFaceMatrix(side, *fe_tr, *fe_p, *FTr, w.DEGH_f);
            }
            else
            {
               // The constraint of a non-linear potential form. Its gradient
               // is the block the local problem needs, and it is laid out just
               // as AssembleHDGFaceMatrix() lays out its own when the whole
               // mask is asked for. The trace is passed as zero: the caller
               // has already refused every integrator whose gradient could
               // notice, because the reconstruction is not given the trace
               // solution to linearise about.
               constexpr int mask = NonlinearFormIntegrator::HDGFaceType::ELEM
                                    | NonlinearFormIntegrator::HDGFaceType::TRACE
                                    | NonlinearFormIntegrator::HDGFaceType::CONSTR
                                    | NonlinearFormIntegrator::HDGFaceType::FACE;
               w.trfun_z.SetSize(ndof_tr_f);
               w.trfun_z = 0.;
               c_nlfi_p->AssembleHDGFaceGrad(mask | side, *fe_tr, *fe_p, *FTr,
                                             w.trfun_z, w.p_lift, w.DEGH_f);
            }

            w.D_fz.CopyMN(w.DEGH_f, ndof_p, ndof_p, 0, 0);
            w.elmat.AddMatrix(w.D_fz, ndof_u, ndof_u);
            w.elmat.CopyMN(w.DEGH_f, ndof_p, ndof_tr_f, 0, ndof_p, ndof_u, off_tr);
            w.elmat.CopyMN(w.DEGH_f, ndof_tr_f, ndof_p, ndof_p, 0, off_tr, ndof_u);
            w.elmat.CopyMN(w.DEGH_f, ndof_tr_f, ndof_tr_f, ndof_p, ndof_p, off_tr,
                           off_tr);
            if (tangent_pass)
            {
               // Assembled with the direction's dtau swapped in, so these
               // blocks are A_tau(dtau): the face terms are linear in the
               // stabilization and carry nothing else.
               w.Atau.AddMatrix(w.D_fz, ndof_u, ndof_u);
               w.Atau.CopyMN(w.DEGH_f, ndof_p, ndof_tr_f, 0, ndof_p, ndof_u, off_tr);
               w.Atau.CopyMN(w.DEGH_f, ndof_tr_f, ndof_p, ndof_p, 0, off_tr, ndof_u);
               w.Atau.CopyMN(w.DEGH_f, ndof_tr_f, ndof_tr_f, ndof_p, ndof_p,
                             off_tr, off_tr);
            }
         }

         // rhs
         const FiniteElement *fe_ut = fes_ut->GetFaceElement(f);
         const int ndof_ut_f = fe_ut->GetDof();
         int order = fe_ut->GetOrder() + fe_tr->GetOrder();
         if (fe_tr->GetMapType() != FiniteElement::VALUE) { order += FTr->OrderW(); }
         const IntegrationRule &ir = IntRules.Get(fe_ut->GetGeomType(), order);

         // Both shapes are scalar; the fields share them and differ only in
         // which block of ut_f is contracted and which block of rhs_f is
         // written.
         w.shape_ut.SetSize(ndof_ut_f);
         w.shape_tr.SetSize(ndof_tr_fs);
         w.rhs_f.MakeRef(w.rhs, off_tr, ndof_tr_f);
         w.rhs_f = 0.;

         fes_ut->GetFaceVDofs(f, w.vdofs_ut);
         ut.GetSubVector(w.vdofs_ut, w.ut_f);
         MFEM_ASSERT(w.vdofs_ut.Size() == neq * ndof_ut_f,
                     "the total flux has " << w.vdofs_ut.Size()
                     << " face vdofs, expected " << neq * ndof_ut_f);

         MFEM_ASSERT(fe_ut->GetMapType() == FiniteElement::INTEGRAL,
                     "Non-integral face");

         for (int q = 0; q < ir.GetNPoints(); q++)
         {
            const IntegrationPoint &ip = ir.IntPoint(q);
            fe_ut->CalcShape(ip, w.shape_ut);
            fe_tr->CalcShape(ip, w.shape_tr);

            for (int e = 0; e < neq; e++)
            {
               if (refine)
               {
                  double ut_q = 0.0;
                  for (int j = 0; j < ndof_ut_f; j++)
                  {
                     ut_q += double(w.shape_ut(j))
                             * double(w.ut_f(e * ndof_ut_f + j));
                  }
                  double w_q = double(ip.weight) * ut_q;
                  if (fe_tr->GetMapType() == FiniteElement::INTEGRAL)
                  {
                     FTr->SetIntPoint(&ip);
                     w_q /= double(FTr->Weight());
                  }
                  for (int i = 0; i < ndof_tr_fs; i++)
                  {
                     w.rhs_d[off_tr + e * ndof_tr_fs + i] +=
                        w_q * double(w.shape_tr(i));
                  }
                  continue;
               }
               const Vector ut_fe(w.ut_f.GetData() + e * ndof_ut_f, ndof_ut_f);
               const real_t ut_q = w.shape_ut * ut_fe;

               // The arithmetic is written in exactly the order the scalar
               // version used -- multiply by ut_q, then divide by the face
               // weight -- because reassociating it moves the last bit and
               // this path has to reproduce the one-field answer exactly.
               real_t w_q = ip.weight * ut_q;
               if (fe_tr->GetMapType() == FiniteElement::INTEGRAL)
               {
                  FTr->SetIntPoint(&ip);
                  w_q /= FTr->Weight();
               }

               Vector rhs_fe(w.rhs_f.GetData() + e * ndof_tr_fs, ndof_tr_fs);
               rhs_fe.Add(w_q, w.shape_tr);
            }
         }

         if (refine)
         {
            const double sgn = (FTr->Elem1No != z) ? -1.0 : 1.0;
            for (int i = 0; i < ndof_tr_f; i++)
            {
               w.rhs_d[off_tr + i] *= sgn;
               w.rhs_f(i) = real_t(w.rhs_d[off_tr + i]);
            }
         }
         else if (FTr->Elem1No != z) { w.rhs_f.Neg(); }

         off_tr += ndof_tr_f;
      }

      // Close the local problem with the element average of the computed
      // potential -- the second part of NPC eq (25), and unconditional. The
      // problem is a pure Neumann one by construction: the total flux driving
      // it is in H(div), so the element's flux balance is already satisfied
      // and the potential is determined only up to a constant. There is
      // nothing to decide here, and so nothing to get wrong.
      //
      // **For a system there are neq constants, not one, and neq closure rows.**
      // The count and the placement are both forced, and neither is a choice:
      //
      //  * The count. The right-hand side of the potential rows is driven
      //    entirely by ut, and ut is in H(div) with vdim == neq, so field e's
      //    own element balance int_K div ut_e = int_dK ut_e.n holds
      //    identically for EACH e. Each field's potential rows are therefore
      //    rank deficient by exactly one and its potential is fixed only up to
      //    a constant. The null space is neq dimensional -- spanned by the
      //    per-field constants -- so neq conditions are needed and neq
      //    equations may be dropped.
      //  * The placement. Row ndof_u + e*ndof_p_s + i belongs to field e; a
      //    row of field e's block says nothing about field f's constant. Put
      //    all neq closures in one block and neq-1 constants stay free while
      //    that block is overdetermined -- a singular matrix, silently solved.
      //    So one closure lands in each field's own block, and its datum is
      //    that field's own element average, which is what makes each
      //    component superconverge for the same reason the scalar one does.
      //
      // Which row within the block is free; the first is what the scalar code
      // used, so e == 0 reproduces it exactly.
      //
      // **The closure is unconditional, and it is only CORRECT while the
      // lifted local operator keeps the per-field constant in its null space.**
      // If that operator is full rank, replacing a row does not remove a
      // redundancy -- it discards a real equation and adds one already implied.
      // The matrix stays invertible, so there is no abort and no warning, only
      // a wrong postprocessed field.
      //
      // Not every term lifted here keeps it. Measured, ||M.1||_inf / ||M||_inf
      // on one element's potential block at order 2:
      //
      //     DiffusionIntegrator (control)            9.5e-17   keeps it
      //     ConvectionIntegrator, (b.grad u, v)      1.7e-16   keeps it
      //     ConservativeConvectionIntegrator         1.03      DOES NOT
      //     HyperbolicFormIntegrator, neq = 1        1.03      DOES NOT
      //     HyperbolicFormIntegrator, Euler, neq = 4 0.94      DOES NOT
      //
      // The split is the CONSERVATIVE (divergence) form, not hyperbolicity:
      // (b.grad u, v) differentiates the state so a constant dies, while
      // -(u, b.grad v) and (F(u), grad v) differentiate the test function and
      // leave int_dK (J.n) phi_i. ConservativeConvectionIntegrator is bilinear
      // and convdiff -p 2 puts it on the potential mass form, so the
      // configuration is reachable at neq == 1 and not only for a system.
      //
      // **Whether anything actually breaks is NOT established**, and the two
      // reasons matter more than the table. First, the null vector of this
      // local problem is (u = 0, p = c, tr = c) -- the trace is an unknown here
      // and each row's cancellation pairs a potential term with a trace one, so
      // the element block alone is the wrong object to test. Second, an
      // end-to-end sweep of convdiff -p 2 -rec against the convection-free -p 1
      // gave the same rates either way, and both gave k+1 where the unit tests
      // give k+2, because convdiff's error quadrature is 2*order+1 against an
      // enriched field of order order+1: that study measures the miniapp's
      // rule, not this closure. The decisive experiment is a manufactured
      // problem with a constant divergence-free b at 2*order+6 quadrature.
      //
      // HDGPotentialPostprocessor is immune to all of it, structurally rather
      // than by luck: its matrix is AddMult_a_AAt(w, dshape_s, A) and nothing
      // else -- the Neumann stiffness, whatever the PDE -- with the physics
      // entering only through its right-hand side. No convective term, no
      // trace, no coupling between fields.
      {
         // adjust the element average of potential
         const FiniteElement *fe_pc = fes_pc->GetFE(z);
         const int order = fe_p->GetOrder() + Tr->OrderW();
         const IntegrationRule &ir = IntRules.Get(fe_p->GetGeomType(), order);
         // Refill after the integrators above have walked it to their own last
         // quadrature point; the object is the caller's, the call is the same.
         mesh->GetElementTransformation(z, &w.eltrans);
         w.shape_p.SetSize(ndof_p_s);
         w.shape_pc.SetSize(ndof_pc_s);

         // The mass row is the same for every field -- it is built from the
         // scalar shape -- so only the datum is per field.
         w.sum_pc.SetSize(neq);
         w.sum_pc = 0.;
         if (refine) { w.sum_d.assign(neq, 0.0); }
         w.mass_p.SetSize(ndof_p_s);
         w.mass_p = 0.;
         for (int q = 0; q < ir.GetNPoints(); q++)
         {
            const IntegrationPoint &ip = ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            fe_pc->CalcShape(ip, w.shape_pc);
            const real_t w_q = ip.weight * Tr->Weight();
            for (int e = 0; e < neq; e++)
            {
               const Vector pc_e(w.sol_pc.GetData() + e * ndof_pc_s, ndof_pc_s);
               const real_t val = w.shape_pc * pc_e;
               w.sum_pc(e) += val * w_q;
               if (refine)
               {
                  double val_d = 0.0;
                  for (int j = 0; j < ndof_pc_s; j++)
                  {
                     val_d += double(w.shape_pc(j)) * double(pc_e(j));
                  }
                  w.sum_d[e] += val_d * double(w_q);
               }
            }

            fe_p->CalcShape(ip, w.shape_p);
            w.mass_p.Add(w_q, w.shape_p);
         }

         // replace one potential equation per field by that field's average
         for (int e = 0; e < neq; e++)
         {
            const int i_p = e * ndof_p_s;
            w.elmat.SetRow(ndof_u + i_p, 0.);
            for (int i = 0; i < ndof_p_s; i++)
            {
               w.elmat(ndof_u + i_p, ndof_u + i_p + i) = w.mass_p(i);
            }
            w.rhs(ndof_u + i_p) = w.sum_pc(e);
            if (refine)
            {
               w.rhs_d[ndof_u + i_p] = w.sum_d[e];
               w.rhs(ndof_u + i_p) = real_t(w.sum_d[e]);
            }
         }
      }

      if (tangent_pass)
      {
         // - A_tau(dtau) y0, moved across. The closure rows are the
         // closure's, which carries no tau, so A_tau's rows there go; in
         // double under SetLocalRefinement(), as the load is.
         const Vector &y0 = freeze->rec.at(z).y0;
         MFEM_ASSERT(y0.Size() == elmat_w, "element " << z << "'s state solution");
         for (int e = 0; e < neq; e++) { w.Atau.SetRow(ndof_u + e * ndof_p_s, 0.); }
         for (int i = 0; i < elmat_h; i++)
         {
            if (refine)
            {
               double a = 0.0;
               for (int j = 0; j < elmat_w; j++)
               { a += double(w.Atau(i, j)) * double(y0(j)); }
               w.rhs_d[i] -= a;
               w.rhs(i) = real_t(w.rhs_d[i]);
            }
            else
            {
               real_t a = 0.0;
               for (int j = 0; j < elmat_w; j++) { a += w.Atau(i, j) * y0(j); }
               w.rhs(i) -= a;
            }
         }
      }

      // LU decompose
      if (freeze)
      {
         // The local matrix as it was at the state; a probe changes only the
         // load. Replaced before the factorisation, so the refinement pass
         // below takes it too.
         auto &rec = freeze->rec.at(z);
         if (freeze->capture) { rec.elmat = w.elmat; }
         else { w.elmat = rec.elmat; }
      }
      w.inv.Factor(w.elmat);
      sol.SetSize(w.rhs.Size());
      w.inv.Mult(w.rhs, sol);

      if (refine)
      {
         // One pass against the load held in double: the residual
         // accumulated in double, solved on the same factors.
         w.res.SetSize(sol.Size());
         for (int i = 0; i < elmat_h; i++)
         {
            double r = w.rhs_d[i];
            for (int j = 0; j < elmat_w; j++)
            {
               r -= double(w.elmat(i, j)) * double(sol(j));
            }
            w.res(i) = real_t(r);
         }
         w.cor.SetSize(sol.Size());
         w.inv.Mult(w.res, w.cor);
         sol += w.cor;
      }
      // The element's own local solution at the state, for a tangent's
      // replay: its own trace on its faces, which the scatter may overwrite.
      if (freeze && freeze->capture) { freeze->rec.at(z).y0 = sol; }
   };

   // ------------------------------------------------------------------
   // One element's share of the answer, written out. SEPARATE from the solve
   // above, and that separation is the whole reason this loop can be threaded
   // at all -- see the note below.
   // ------------------------------------------------------------------
   auto scatter_element = [&](int z, const Array<int> &faces,
                              Vector &sol, ReconstructWorkspace &w)
   {
      fes_u->GetElementVDofs(z, w.s_vdofs_u);
      fes_p->GetElementVDofs(z, w.s_dofs_p);

      // save the reconstructed flux and potential
      w.s_sol_u.MakeRef(sol, 0, w.s_vdofs_u.Size());
      u.SetSubVector(w.s_vdofs_u, w.s_sol_u);
      w.s_sol_p.MakeRef(sol, w.s_vdofs_u.Size(), w.s_dofs_p.Size());
      p.SetSubVector(w.s_dofs_p, w.s_sol_p);

      // save the traces
      int off_tr = w.s_vdofs_u.Size() + w.s_dofs_p.Size();
      for (int f : faces)
      {
         fes_tr->GetFaceVDofs(f, w.s_vdofs_tr);
         w.s_sol_tr_f.MakeRef(sol, off_tr, w.s_vdofs_tr.Size());
         tr.SetSubVector(w.s_vdofs_tr, w.s_sol_tr_f);
         off_tr += w.s_vdofs_tr.Size();
      }
   };

   /* **Threading, and why the loop is split in two rather than simply run in
      parallel.**

      The solve above is element local: it reads the mesh, the computed
      solution and the total flux, and writes only its own workspace. The
      SCATTER below is not, and the reason is sharper than "two elements might
      touch the same dof".

      **The enriched trace is whichever element visited the face last, and
      nothing said so before this comment.** Each element solves a local
      problem whose trace is free on EVERY face, so the two elements either
      side of an interior face produce two different values for that face's
      trace dofs -- and `tr.SetSubVector()` ASSIGNS. Reversing the element
      order leaves the reconstructed flux and potential identical to 17 digits
      (|u*| = 7.9321522926801267, |p*| = 5.7077841841727244, both ways) and
      moves the trace: |tr*| = 5.4581137616313953 forwards, 5.3635341954733962
      backwards.

      The FLUX is face-shared too when its enriched space is conforming -- an
      RT or broken-RT flux -- so formally the same reaches it. **Measured, it
      does not, to any size that matters**: racing the scatter on the RT
      configuration of tests/unit/fem/test_mixed_system_threaded_assembly.cpp moves
      `tr` by 1.0e+00 to 8.5e+07 and `u` by 1.8e-15 to 6.0e-08. The two local
      problems disagree about the trace and agree about the flux, whose normal
      component both of them pin to the same total flux on the face. The
      potential's enriched space is discontinuous, so it is exactly order
      independent.

      So there is no colouring that preserves the answer: a colouring changes
      which element writes last, which changes `tr` by 2% of its own norm.
      **Compute in parallel, then replay the writes serially in element
      order** -- the only arrangement that is bit for bit the serial one,
      which is the standard this branch holds its threaded loops to and the
      standard `AssemblyMode::Threaded` states in its own doxygen. The price
      is a buffer of local solutions, bounded rather than proportional to the
      mesh; see the chunk loop below.

      **What the caller is promising.** The gate is the assembly mode plus
      SetIntegratorsThreadSafe(), and this loop reaches integrators the
      earlier audits behind that flag did NOT cover: `c_bfi`'s
      AssembleFaceMatrix() and `c_bfi_p`'s AssembleHDGFaceMatrix(), which are
      LINEAR face integrators and so outside MultNL()'s promise, and the
      flux law a solution-dependent flux mass is frozen from. That widening is
      written on SetIntegratorsThreadSafe() itself, which used to name this
      routine as the un-audited gap. What it covers there is the law's OWN
      callbacks: the two coefficients the law reaches this loop through,
      FrozenDualFluxCoefficient and FrozenDualFluxOffsetCoefficient, are ours,
      one instance each shared by every thread, and reentrant under
      MFEM_THREAD_SAFE. They were not, once -- the first wrote mutable scratch
      and read the potential through the space's shared DofTransformation --
      and a caller could not have made them so; meq found it by reading. The stock integrators
      this path installs -- NormalTraceJumpIntegrator, HDGDiffusionIntegrator,
      VectorMassIntegrator, VectorFEMassIntegrator, VectorDivergenceIntegrator
      and the two convection integrators -- are all behind
      `#ifndef MFEM_THREAD_SAFE`, checked rather than assumed, and
      AssemblyMode::Threaded already refuses a build without it. */
   const bool threaded = h.ThreadHostLoops() && h.GetIntegratorsThreadSafe();

   if (!threaded || elem_list)
   {
      ReconstructWorkspace w;
      VectorDomainLFIntegrator bp(bp_coeff);
      w.bp = &bp;
      std::unique_ptr<LinearFormIntegrator> g(make_g());
      w.g = g.get();
      Array<int> faces, oris;
      Vector sol;

      const int nl = elem_list ? elem_list->Size() : NE;
      for (int zi = 0; zi < nl; zi++)
      {
         const int z = elem_list ? (*elem_list)[zi] : zi;
         if (freeze && freeze->capture) { freeze->rec[z]; }
         element_faces(z, faces, oris);
         solve_element(z, faces, w, sol);
         scatter_element(z, faces, sol, w);
      }
      return;
   }

   // The face lists and the local-solution offsets, taken once. This pass is
   // also what warms every lazily-built table the accessors above reach --
   // the space's element-to-dof tables, the mesh's element-to-face tables and
   // the trace and total-flux face dofs -- so that the parallel region below
   // only READS them. A table built for the first time from inside an OpenMP
   // region is a race that no amount of per-thread scratch can fix.
   Array<int> sol_offs(NE + 1), face_offs(NE + 1), all_faces;
   {
      Array<int> faces, oris, vdofs_u, dofs_p, vdofs_w;
      sol_offs[0] = 0;
      face_offs[0] = 0;
      for (int z = 0; z < NE; z++)
      {
         fes_u->GetElementVDofs(z, vdofs_u);
         fes_p->GetElementVDofs(z, dofs_p);
         fes_pc->GetElementVDofs(z, vdofs_w);

         element_faces(z, faces, oris);
         int ndof_tr = 0;
         for (int f : faces)
         {
            ndof_tr += neq * fes_tr->GetFaceElement(f)->GetDof();
            fes_tr->GetFaceVDofs(f, vdofs_w);
            fes_ut->GetFaceVDofs(f, vdofs_w);
            fes_ut->GetFaceElement(f);
         }

         all_faces.Append(faces);
         face_offs[z + 1] = all_faces.Size();
         sol_offs[z + 1] = sol_offs[z] + vdofs_u.Size() + dofs_p.Size() + ndof_tr;
      }
   }

   // A CHUNK of local solutions at a time, rather than all of them. Holding
   // every element's at once is the obvious arrangement and it costs about as
   // much again as the three enriched fields this routine is producing --
   // 735 MB on a 64-cubed hex mesh at order 2, which is not a buffer to take
   // without asking. A chunk bounded by its own size in reals gives the same
   // answer for a fixed, small one: the chunks are processed in order and the
   // replay inside each is in element order, so the last writer to any shared
   // dof is the element the serial loop would have left there. The cap is in
   // REALS and not in elements because the per-element size runs from a
   // handful at order 0 to a few thousand for a 3-D system, and it is the
   // product that has to be bounded.
   constexpr int chunk_cap = 1 << 20;   // 8 MB at double precision
   Vector sol_buf;

   // The replay's workspace, outside the chunk loop so that it grows once.
   ReconstructWorkspace scat;
   Array<int> scat_faces;
   Vector scat_sol;

   int z_beg = 0;
   while (z_beg < NE)
   {
      // At least one element, whatever its size, and then as many more as fit.
      int z_end = z_beg + 1;
      while (z_end < NE && sol_offs[z_end + 1] - sol_offs[z_beg] <= chunk_cap)
      {
         z_end++;
      }
      const int base = sol_offs[z_beg];
      sol_buf.SetSize(sol_offs[z_end] - base);

      ThreadedExceptionTrap trap;
#ifdef MFEM_USE_OPENMP
      #pragma omp parallel
#endif
      {
         ReconstructWorkspace w;
         VectorDomainLFIntegrator bp(bp_coeff);
         w.bp = &bp;
         std::unique_ptr<LinearFormIntegrator> g(make_g());
         w.g = g.get();
         Array<int> faces;
         Vector sol;

#ifdef MFEM_USE_OPENMP
         #pragma omp for schedule(static)
#endif
         for (int z = z_beg; z < z_end; z++)
         {
            if (trap.Raised()) { continue; }
            try
            {
               faces.MakeRef(all_faces.GetData() + face_offs[z],
                             face_offs[z + 1] - face_offs[z]);
               sol.MakeRef(sol_buf, sol_offs[z] - base,
                           sol_offs[z + 1] - sol_offs[z]);
               solve_element(z, faces, w, sol);
               // The slice was sized from the same three counts the local problem
               // is built from, so a mismatch means one of them moved between the
               // two passes -- and Vector::SetSize() would have shrunk the view
               // rather than said so, leaving the tail of the slice unwritten.
               MFEM_ASSERT(sol.Size() == sol_offs[z + 1] - sol_offs[z],
                           "element " << z << "'s local problem is "
                           << sol.Size() << " rows, its slice "
                           << sol_offs[z + 1] - sol_offs[z]);
            }
            catch (...) { trap.Capture(); }
         }
      }
      trap.Rethrow();

      // The replay, serial and in element order. See the note above.
      for (int z = z_beg; z < z_end; z++)
      {
         scat_faces.MakeRef(all_faces.GetData() + face_offs[z],
                            face_offs[z + 1] - face_offs[z]);
         scat_sol.MakeRef(sol_buf, sol_offs[z] - base,
                          sol_offs[z + 1] - sol_offs[z]);
         scatter_element(z, scat_faces, scat_sol, scat);
      }

      z_beg = z_end;
   }
}

/// MFEM's signed-index read; see MixedSystemHybridization's HDGSignedAt().
MFEM_HOST_DEVICE inline real_t HDGReconSignedAt(const real_t *v, int j)
{
   return (j >= 0) ? v[j] : -v[-1 - j];
}

/** @brief HDGReconAssemble()'s RIGHT-HAND SIDE alone, for elements
    [@a z0, @a z0 + @a nc): the closure's element average of @a pc, the
    divergence rows from @a ut, the face rows <ut . n, mu>, and a frozen law's
    load @a Gu if it has entries. ReconstructTangent() forms each direction's
    load with it, against the state's matrices. */
void HDGReconRHS(int z0, int nc, int NU, int NP, int NFE, int TRD, int TRUT,
                 int NDUT, int NPC, const Array<int> &side,
                 int NQE, const Vector &we, const Vector &phe,
                 const Vector &dve, const Vector &dete,
                 int NQF, const Vector &wf, const Vector &trf,
                 const Vector &utf,
                 int NQC, const Vector &wc, const Vector &pcc,
                 const Vector &detc,
                 const Array<int> &ut_evd, const Array<int> &ut_fvd,
                 const Array<int> &pc_vd, const Vector &ut, const Vector &pc,
                 const Vector &Gu, Vector &rhs)
{
   const int nu = NU, np = NP, nfe = NFE, trd = TRD, ndut = NDUT, npc = NPC;
   const int trut = TRUT;
   const int N = NU + NP + NFE * TRD;
   const int nqe = NQE, nqf = NQF, nqc = NQC, zb = z0;
   const int *d_side = side.Read();
   const real_t *d_we = we.Read(), *d_wf = wf.Read(), *d_wc = wc.Read();
   const auto d_phe = Reshape(phe.Read(), NQE, NP);
   const auto d_dve = Reshape(dve.Read(), NQE, NDUT);
   const auto d_trf = Reshape(trf.Read(), NQF, TRD);
   const auto d_utf = Reshape(utf.Read(), NQF, TRUT);
   const auto d_pcc = Reshape(pcc.Read(), NQC, NPC);
   const real_t *d_dete = dete.Read(), *d_detc = detc.Read();
   const int *d_utevd = ut_evd.Read(), *d_utfvd = ut_fvd.Read();
   const int *d_pcvd = pc_vd.Read();
   const real_t *d_ut = ut.Read(), *d_pc = pc.Read();
   // A frozen law's load per element, NU each, or nothing.
   const real_t *d_g = Gu.Size() ? Gu.Read() : nullptr;
   real_t *d_r = rhs.Write();

   // The RIGHT-HAND SIDE, one thread per entry.
   mfem::forall(nc * N, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int r = idx % N, c = idx / N;
      const int z = zb + c;
      real_t v = 0.0;
      if (r == nu)
      {
         const int *pv = d_pcvd + npc * z;
         for (int q = 0; q < nqc; q++)
         {
            const real_t w = d_wc[q] * d_detc[q + nqc * z];
            real_t val = 0.0;
            for (int i = 0; i < npc; i++)
            {
               val += d_pcc(q, i) * HDGReconSignedAt(d_pc, pv[i]);
            }
            v += val * w;
         }
      }
      else if (r > nu && r < nu + np)
      {
         // (div u*_t, w), VectorDomainLFIntegrator's arithmetic.
         const int i = r - nu;
         const int *tv = d_utevd + ndut * z;
         for (int q = 0; q < nqe; q++)
         {
            real_t s = 0.0;
            for (int a = 0; a < ndut; a++)
            {
               s += d_dve(q, a) * HDGReconSignedAt(d_ut, tv[a]);
            }
            const real_t det = d_dete[q + nqe * z];
            const real_t cf = det * (s / det);
            v += d_we[q] * cf * d_phe(q, i);
         }
      }
      else if (r >= nu + np)
      {
         // <u*_t . n, mu>, negated on the face's second side.
         const int j = (r - nu - np) / trd, l = (r - nu - np) % trd;
         const int k = nfe * z + j;
         const int *fv = d_utfvd + trut * k;
         const real_t sgn = d_side[k] ? -1.0 : 1.0;
         for (int q = 0; q < nqf; q++)
         {
            real_t s = 0.0;
            for (int a = 0; a < trut; a++)
            {
               s += d_utf(q, a) * HDGReconSignedAt(d_ut, fv[a]);
            }
            const real_t w = d_wf[q] * s;
            v += sgn * (w * d_trf(q, l));
         }
      }
      else if (r < nu && d_g)
      {
         // A frozen law's value at zero flux, moved across: -(g, v).
         v = -d_g[r + nu * z];
      }
      d_r[r + N * c] = v;
   });
}

/** @brief ReconstructTangent()'s `- A_tau(dtau) y0` on elements
    [@a z0, @a z0 + @a nc): @a Pt the chunk's one-sided potential face
    blocks at dtau (HDGFaceSideBatched()'s layout, item nfe c + j), @a y0 the
    chunk's local solutions at the state, subtracted from @a rhs entry by
    entry as HDGReconAssemble() places the blocks -- the flux rows carry
    none, and the closure row is the closure's. With @a lo, the load is the
    pair (@a rhs, @a lo) of HDGReconLoadDouble(), and the product is
    accumulated and subtracted in double before the pair is re-split. */
void HDGReconTauApply(int nc, int NU, int NP, int NFE, int TRD,
                      const Vector &Pt, const Vector &y0, Vector &rhs,
                      Vector *lo)
{
   const int nu = NU, np = NP, nfe = NFE, trd = TRD;
   const int N = NU + NP + NFE * TRD, NPT = NP + TRD;
   const real_t *d_P = Pt.Read(), *d_y = y0.Read();
   real_t *d_r = rhs.ReadWrite();
   real_t *d_lo = lo ? lo->ReadWrite() : nullptr;
   mfem::forall(nc * N, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int r = idx % N, c = idx / N;
      if (r <= nu) { return; }
      const real_t *y = d_y + N * c;
      double a = 0.0;
      real_t ar = 0.0;
      if (r < nu + np)
      {
         const int ai = r - nu;
         for (int j = 0; j < nfe; j++)
         {
            const real_t *B = d_P + NPT * NPT * (nfe * c + j);
            for (int i = 0; i < np; i++)
            {
               const real_t b = B[ai + NPT * i], yv = y[nu + i];
               if (d_lo) { a += double(b) * double(yv); }
               else { ar += b * yv; }
            }
            for (int l = 0; l < trd; l++)
            {
               const real_t b = B[ai + NPT * (np + l)];
               const real_t yv = y[nu + np + trd * j + l];
               if (d_lo) { a += double(b) * double(yv); }
               else { ar += b * yv; }
            }
         }
      }
      else
      {
         const int j = (r - nu - np) / trd, l = (r - nu - np) % trd;
         const real_t *B = d_P + NPT * NPT * (nfe * c + j);
         for (int i = 0; i < np; i++)
         {
            const real_t b = B[(np + l) + NPT * i], yv = y[nu + i];
            if (d_lo) { a += double(b) * double(yv); }
            else { ar += b * yv; }
         }
         for (int m = 0; m < trd; m++)
         {
            const real_t b = B[(np + l) + NPT * (np + m)];
            const real_t yv = y[nu + np + trd * j + m];
            if (d_lo) { a += double(b) * double(yv); }
            else { ar += b * yv; }
         }
      }
      if (d_lo)
      {
         const double v = double(d_r[idx]) + double(d_lo[idx]) - a;
         const real_t h = real_t(v);
         d_r[idx] = h;
         d_lo[idx] = real_t(v - double(h));
      }
      else { d_r[idx] -= ar; }
   });
}

/** @brief Assemble the local problems of elements [@a z0, @a z0 + @a nc) of
    MixedSystemForm::ReconstructFluxAndPotBatched() into @a A (N x N each,
    column-major) and @a rhs, in the per-element route's order of writes.

    A free function and not a member, for the nvcc reason recorded on
    MixedSystemHybridization's TransposeBlocksScaled(). */
void HDGReconAssemble(int z0, int nc, int NU, int NP, int NFE, int TRD,
                      int TRUT, int NDUT, int NPC, bool have_pot,
                      const Vector &Mu, const Vector &Bd, const Vector &Ct,
                      const Vector &Pf, const Array<int> &side,
                      int NQE, const Vector &we, const Vector &phe,
                      const Vector &dve, const Vector &dete,
                      int NQF, const Vector &wf, const Vector &trf,
                      const Vector &utf,
                      int NQC, const Vector &wc, const Vector &phc,
                      const Vector &pcc, const Vector &detc,
                      const Array<int> &ut_evd, const Array<int> &ut_fvd,
                      const Array<int> &pc_vd, const Vector &ut,
                      const Vector &pc, const Vector &Gu, DenseTensor &A,
                      Vector &rhs)
{
   const int nu = NU, np = NP, nfe = NFE, trd = TRD;
   const int N = NU + NP + NFE * TRD, NPT = NP + TRD;
   const int nqc = NQC, zb = z0;
   const bool pot = have_pot;
   const real_t *d_Mu = Mu.Read(), *d_Bd = Bd.Read(), *d_Ct = Ct.Read();
   const real_t *d_Pf = pot ? Pf.Read() : nullptr;
   const real_t *d_wc = wc.Read();
   const auto d_phc = Reshape(phc.Read(), NQC, NP);
   const real_t *d_detc = detc.Read();
   real_t *d_A = A.Write();

   // The MATRIX, one thread per entry. Each entry belongs to exactly one block
   // of the local problem, and the thread finds which and computes it in the
   // per-element route's order: the flux mass, the divergence and its negated
   // transpose, each face's constraint and its transpose, the potential
   // constraint's D summed over the faces in the element's own order and its
   // E, G and H, and the closure row. One thread per element filling the
   // whole 42 x 42 block was 110 ms a call on meq's mesh (nsys).
   mfem::forall(nc * N * N, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int r = idx % N, cl = (idx / N) % N, c = idx / (N * N);
      const int z = zb + c;
      real_t v = 0.0;
      if (r == nu)
      {
         // The closure: the first potential equation replaced by the element
         // average of the computed potential.
         if (cl >= nu && cl < nu + np)
         {
            const int i = cl - nu;
            for (int q = 0; q < nqc; q++)
            {
               v += (d_wc[q] * d_detc[q + nqc * z]) * d_phc(q, i);
            }
         }
      }
      else if (r < nu)
      {
         if (cl < nu) { v = d_Mu[r + nu * cl + nu * nu * z]; }
         else if (cl < nu + np) { v = -d_Bd[(cl - nu) + np * r + np * nu * z]; }
         else
         {
            const int j = (cl - nu - np) / trd, l = (cl - nu - np) % trd;
            v = d_Ct[r + nu * l + nu * trd * (nfe * z + j)];
         }
      }
      else if (r < nu + np)
      {
         const int a = r - nu;
         if (cl < nu) { v = d_Bd[a + np * cl + np * nu * z]; }
         else if (cl < nu + np)
         {
            if (pot)
            {
               for (int j = 0; j < nfe; j++)
               {
                  v += d_Pf[a + NPT * (cl - nu) + NPT * NPT * (nfe * z + j)];
               }
            }
         }
         else if (pot)
         {
            const int j = (cl - nu - np) / trd, l = (cl - nu - np) % trd;
            v = d_Pf[a + NPT * (np + l) + NPT * NPT * (nfe * z + j)];
         }
      }
      else
      {
         const int j = (r - nu - np) / trd, l = (r - nu - np) % trd;
         const int k = nfe * z + j;
         if (cl < nu) { v = d_Ct[cl + nu * l + nu * trd * k]; }
         else if (cl < nu + np)
         {
            if (pot) { v = d_Pf[(np + l) + NPT * (cl - nu) + NPT * NPT * k]; }
         }
         else if (pot)
         {
            const int jj = (cl - nu - np) / trd, m = (cl - nu - np) % trd;
            if (jj == j) { v = d_Pf[(np + l) + NPT * (np + m) + NPT * NPT * k]; }
         }
      }
      d_A[r + N * cl + N * N * c] = v;
   });

   HDGReconRHS(z0, nc, NU, NP, NFE, TRD, TRUT, NDUT, NPC, side, NQE, we, phe,
               dve, dete, NQF, wf, trf, utf, NQC, wc, pcc, detc, ut_evd, ut_fvd,
               pc_vd, ut, pc, Gu, rhs);
}

/** @brief HDGReconAssemble()'s LOAD, formed in double, for
    MixedSystemHybridization::SetLocalRefinement(): row for row the same quadrature
    and the same reads, every sum accumulated in double, and the double held
    as two real_t parts, @a hi (what the solve takes) and @a lo (the rest),
    since a Vector cannot hold a double in a single-precision build. In a
    double build @a lo is zero. The matrix is not touched. */
void HDGReconLoadDouble(int z0, int nc, int NU, int NP, int NFE, int TRD,
                        int TRUT, int NDUT, int NPC, const Array<int> &side,
                        int NQE, const Vector &we, const Vector &phe,
                        const Vector &dve, const Vector &dete,
                        int NQF, const Vector &wf, const Vector &trf,
                        const Vector &utf,
                        int NQC, const Vector &wc, const Vector &pcc,
                        const Vector &detc,
                        const Array<int> &ut_evd, const Array<int> &ut_fvd,
                        const Array<int> &pc_vd, const Vector &ut,
                        const Vector &pc, const Vector &Gu,
                        Vector &hi, Vector &lo)
{
   const int nu = NU, np = NP, nfe = NFE, trd = TRD, ndut = NDUT, npc = NPC;
   const int trut = TRUT;
   const int N = NU + NP + NFE * TRD;
   const int nqe = NQE, nqf = NQF, nqc = NQC, zb = z0;
   const int *d_side = side.Read();
   const real_t *d_we = we.Read(), *d_wf = wf.Read(), *d_wc = wc.Read();
   const auto d_phe = Reshape(phe.Read(), NQE, NP);
   const auto d_dve = Reshape(dve.Read(), NQE, NDUT);
   const auto d_trf = Reshape(trf.Read(), NQF, TRD);
   const auto d_utf = Reshape(utf.Read(), NQF, TRUT);
   const auto d_pcc = Reshape(pcc.Read(), NQC, NPC);
   const real_t *d_dete = dete.Read(), *d_detc = detc.Read();
   const int *d_utevd = ut_evd.Read(), *d_utfvd = ut_fvd.Read();
   const int *d_pcvd = pc_vd.Read();
   const real_t *d_ut = ut.Read(), *d_pc = pc.Read();
   const real_t *d_g = Gu.Size() ? Gu.Read() : nullptr;
   real_t *d_hi = hi.Write(), *d_lo = lo.Write();

   mfem::forall(nc * N, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int r = idx % N, c = idx / N;
      const int z = zb + c;
      double v = 0.0;
      if (r == nu)
      {
         const int *pv = d_pcvd + npc * z;
         for (int q = 0; q < nqc; q++)
         {
            const double w = double(d_wc[q] * d_detc[q + nqc * z]);
            double val = 0.0;
            for (int i = 0; i < npc; i++)
            {
               val += double(d_pcc(q, i)) * double(HDGReconSignedAt(d_pc, pv[i]));
            }
            v += val * w;
         }
      }
      else if (r > nu && r < nu + np)
      {
         const int i = r - nu;
         const int *tv = d_utevd + ndut * z;
         for (int q = 0; q < nqe; q++)
         {
            // The Piola weight cancels: det * (s / det) is s.
            double s = 0.0;
            for (int a = 0; a < ndut; a++)
            {
               s += double(d_dve(q, a)) * double(HDGReconSignedAt(d_ut, tv[a]));
            }
            v += double(d_we[q]) * s * double(d_phe(q, i));
         }
      }
      else if (r >= nu + np)
      {
         const int j = (r - nu - np) / trd, l = (r - nu - np) % trd;
         const int k = nfe * z + j;
         const int *fv = d_utfvd + trut * k;
         const double sgn = d_side[k] ? -1.0 : 1.0;
         for (int q = 0; q < nqf; q++)
         {
            double s = 0.0;
            for (int a = 0; a < trut; a++)
            {
               s += double(d_utf(q, a)) * double(HDGReconSignedAt(d_ut, fv[a]));
            }
            v += sgn * (double(d_wf[q]) * s * double(d_trf(q, l)));
         }
      }
      else if (r < nu && d_g)
      {
         v = -double(d_g[r + nu * z]);
      }
      const real_t h = real_t(v);
      d_hi[r + N * c] = h;
      d_lo[r + N * c] = real_t(v - double(h));
   });
}

/** @brief The residual of SetLocalRefinement()'s one pass over the batched
    reconstruction: @a res = (@a hi + @a lo) - @a A0 @a x per element, with
    @a A0 the local matrices as assembled (N x N each, column major), every
    sum accumulated in double. */
void HDGReconResidual(int nc, int N, const Vector &A0, const Vector &x,
                      const Vector &hi, const Vector &lo, Vector &res)
{
   const int n = N;
   const real_t *d_A = A0.Read(), *d_x = x.Read();
   const real_t *d_hi = hi.Read(), *d_lo = lo.Read();
   real_t *d_r = res.Write();
   mfem::forall(nc * N, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int r = idx % n, c = idx / n;
      const real_t *Ac = d_A + n * n * c;
      const real_t *xc = d_x + n * c;
      double v = double(d_hi[idx]) + double(d_lo[idx]);
      for (int j = 0; j < n; j++) { v -= double(Ac[r + n * j]) * double(xc[j]); }
      d_r[idx] = real_t(v);
   });
}

/** @brief Store the local solutions of elements [@a z0, @a z0 + @a nc) into
    the enriched flux, potential and trace. The trace of a face is written by
    its OWNER alone -- the highest-numbered element listing it, which is the
    one the serial replay leaves there -- so no two threads write one dof. */
void HDGReconScatter(int z0, int nc, int NU, int NP, int NFE, int TRD,
                     const Array<int> &u_vd, const Array<int> &p_vd,
                     const Array<int> &el_face, const Array<int> &owner,
                     const Array<int> &tr_vd, const Vector &sol,
                     Vector &u, Vector &p, Vector &tr)
{
   const int nu = NU, np = NP, nfe = NFE, trd = TRD, zb = z0;
   const int N = NU + NP + NFE * TRD;
   const int *d_uvd = u_vd.Read(), *d_pvd = p_vd.Read();
   const int *d_ef = el_face.Read(), *d_own = owner.Read();
   const int *d_trvd = tr_vd.Read();
   const real_t *d_s = sol.Read();
   // Write(), not ReadWrite(): across the chunks every dof of all three is
   // written exactly once, and Write() keeps the device buffer it returned for
   // the previous chunk, so nothing need be uploaded.
   real_t *d_u = u.Write(), *d_p = p.Write(), *d_tr = tr.Write();

   mfem::forall(nc, [=] MFEM_HOST_DEVICE (int c)
   {
      const int z = zb + c;
      const real_t *s = d_s + N * c;
      for (int i = 0; i < nu; i++)
      {
         const int j = d_uvd[nu * z + i];
         if (j >= 0) { d_u[j] = s[i]; }
         else { d_u[-1 - j] = -s[i]; }
      }
      for (int i = 0; i < np; i++)
      {
         const int j = d_pvd[np * z + i];
         if (j >= 0) { d_p[j] = s[nu + i]; }
         else { d_p[-1 - j] = -s[nu + i]; }
      }
      for (int k = 0; k < nfe; k++)
      {
         const int f = d_ef[nfe * z + k];
         if (d_own[f] != z) { continue; }
         for (int l = 0; l < trd; l++)
         {
            const int j = d_trvd[trd * f + l];
            const real_t v = s[nu + np + trd * k + l];
            if (j >= 0) { d_tr[j] = v; }
            else { d_tr[-1 - j] = -v; }
         }
      }
   });
}

namespace
{
/// The scalar integrators a potential constraint sums, SumIntegrator unwrapped.
void ReconPotIntegrators(BilinearFormIntegrator *c,
                         Array<BilinearFormIntegrator*> &integs)
{
   integs.SetSize(0);
   if (!c) { return; }
   if (auto *sum = dynamic_cast<SumIntegrator*>(c))
   {
      for (int i = 0; i < sum->NumIntegrators(); i++)
      {
         integs.Append(sum->GetIntegrator(i));
      }
      return;
   }
   integs.Append(c);
}

/// Whether @a nlfi is one the local problem lifts; see ReconstructFluxAndPot().
bool ReconLifted(NonlinearFormIntegrator *nlfi)
{
   return IsOrWraps<ConvectionIntegrator>(nlfi)
          || IsOrWraps<ConservativeConvectionIntegrator>(nlfi)
          || IsOrWraps<HyperbolicFormIntegrator>(nlfi);
}
} // namespace

bool MixedSystemForm::ReconstructionCanBatch(
   const MixedSystemHybridization &h, const FiniteElementSpace &fes_tr,
   const FiniteElementSpace &fes_pc, const FiniteElementSpace &fes_ut,
   const Array<NonlinearFormIntegrator*> *Mp_nl) const
{
   if (h.GetAssemblyMode() != MixedSystemHybridization::AssemblyMode::Batched)
   { return false; }
   Mesh *mesh = fes_u->GetMesh();
#ifdef MFEM_USE_MPI
   // Serial only: a shared face's transformation is the parallel mesh's.
   if (dynamic_cast<ParMesh*>(mesh)) { return false; }
#endif
   if (fes_p->GetVDim() != 1) { return false; }
   if (!M_u || !HDGElementMassCanBatch(*fes_u, *M_u->GetDBFI())) { return false; }
   if (!B || !HDGElementDivCanBatch(*fes_u, *fes_p, *B->GetDBFI()))
   { return false; }
   // A lifted convective or hyperbolic term is assembled per element by its
   // integrator, and none of those has a kernel here.
   if (M_p && M_p->GetDBFI()->Size() > 0) { return false; }
   if (Mp_nl)
   {
      for (NonlinearFormIntegrator *nlfi : *Mp_nl)
      {
         if (ReconLifted(nlfi)) { return false; }
      }
   }
   if (!HDGNormalTraceJumpCanBatch(fes_tr, *fes_u,
                                   h.GetFluxConstraintIntegrator()))
   { return false; }
   // A live constraint only with its stabilization frozen as data; see
   // MixedSystemHybridization::FreezeFaceStabilization().
   if (h.GetPotConstraintNonlinearIntegrator()
       && !h.HasFrozenFaceStabilization()) { return false; }
   Array<BilinearFormIntegrator*> integs;
   ReconPotIntegrators(h.GetPotConstraintIntegrator(), integs);
   if (integs.Size() && !HDGFaceSideCanBatch(fes_tr, *fes_p, integs))
   { return false; }

   if (fes_ut.GetVDim() != 1 || fes_ut.IsVariableOrder()
       || !dynamic_cast<const RT_FECollection*>(fes_ut.FEColl()))
   { return false; }
   {
      Array<int> vd;
      DofTransformation dt;
      fes_ut.GetElementVDofs(0, vd, dt);
      if (!dt.IsIdentity()) { return false; }
   }
   if (fes_pc.GetVDim() != 1 || fes_pc.IsVariableOrder()
       || fes_pc.GetFE(0)->GetMapType() != FiniteElement::VALUE)
   { return false; }
   if (mesh->GetNumFaces() == 0
       || fes_ut.GetFaceElement(0)->GetMapType() != FiniteElement::INTEGRAL)
   { return false; }
   return true;
}

bool MixedSystemForm::CanBatchReconstruction(const GridFunction &ut,
                                             const GridFunction &u,
                                             const GridFunction &p,
                                             const GridFunction &tr) const
{
   if (!hybridization || !reconstruction) { return false; }
   if (!ut.FESpace() || !tr.FESpace() || !u.FESpace() || !p.FESpace())
   { return false; }
   if (reconstruction->FluxFESpace() != u.FESpace()
       || reconstruction->PotentialFESpace() != p.FESpace()) { return false; }
   return reconstruction->ReconstructionCanBatch(*hybridization, *tr.FESpace(),
                                                 *fes_p, *ut.FESpace(),
                                                 &Mp_nl_lift);
}

namespace
{

/** The frozen potential at every point: @a sh (NQ, NPC) the scalar,
    VALUE-mapped element's reference shapes, @a vd its element vdofs into
    @a pc. Into @a P (NQ, NE). Free, for nvcc; see FluxLawTable(). */
void HDGLawPotential(int NE, int NQ, int NPC, const Vector &sh,
                     const Vector &pc, const Array<int> &vd, Vector &P)
{
   const real_t *d_s = sh.Read();
   const real_t *d_pc = pc.Read();
   const int *d_vd = vd.Read();
   real_t *d_P = P.Write();
   const int nq = NQ, npc = NPC;
   mfem::forall(NQ * NE, [=] MFEM_HOST_DEVICE (int qe)
   {
      const int q = qe % nq, e = qe / nq;
      real_t v = 0.0;
      for (int i = 0; i < npc; i++)
      {
         v += d_s[q + nq * i] * d_pc[d_vd[i + npc * e]];
      }
      d_P[qe] = v;
   });
}

/// The mass weights: @a W (point weight, per point) times each of @a K's
/// @a nn entries at that point, into @a wt.
void HDGLawMassWeights(int nn, const Vector &W, const Vector &K, Vector &wt)
{
   wt.SetSize(K.Size());
   wt.UseDevice(true);
   const real_t *d_W = W.Read();
   const real_t *d_K = K.Read();
   real_t *d_wt = wt.Write();
   mfem::forall(K.Size(), [=] MFEM_HOST_DEVICE (int i)
   {
      d_wt[i] = d_W[i / nn] * d_K[i];
   });
}

/// The load (g, v): @a G (n, NQ, NE), @a sh (NQ, ND), into @a Gu
/// (ND * n, NE), field-outermost as VectorDomainLFIntegrator writes it.
void HDGLawLoad(int NE, int NQ, int ND, int n, const Vector &sh,
                const Vector &W, const Vector &G, Vector &Gu)
{
   const int NU = ND * n;
   Gu.SetSize(NU * NE);
   Gu.UseDevice(true);
   const real_t *d_s = sh.Read();
   const real_t *d_W = W.Read();
   const real_t *d_G = G.Read();
   real_t *d_g = Gu.Write();
   const int nq = NQ, nd = ND, nu = NU, nv = n;
   mfem::forall(NU * NE, [=] MFEM_HOST_DEVICE (int ie)
   {
      const int i = ie % nu, e = ie / nu;
      const int a = i % nd, d = i / nd;
      real_t v = 0.0;
      for (int q = 0; q < nq; q++)
      {
         const int qe = q + nq * e;
         v += (d_W[qe] * d_G[d + nv * qe]) * d_s[q + nq * a];
      }
      d_g[ie] = v;
   });
}

} // namespace

bool MixedSystemForm::FluxLawTable(const GridFunction &pc,
                                   const Array<int> &pc_vd,
                                   MixedSystemFluxLawSeam &law, Vector &Mu,
                                   Vector &Gu) const
{
   Mesh &mesh = *fes_u->GetMesh();
   const int NE = mesh.GetNE();
   if (NE == 0 || !M_u || M_u->GetDBFI()->Size() != 1) { return false; }
   auto *vm = dynamic_cast<VectorMassIntegrator*>((*M_u->GetDBFI())[0]);
   if (!vm || !vm->GetMatrixCoefficient()) { return false; }
   const FiniteElement &fe_u = *fes_u->GetFE(0);
   const FiniteElement &fe_pc = *pc.FESpace()->GetFE(0);
   if (fe_u.GetMapType() != FiniteElement::VALUE
       || fe_pc.GetMapType() != FiniteElement::VALUE
       || pc.FESpace()->GetVDim() != 1
       || !HDGElementPointsOnDevice(mesh)) { return false; }

   // The mass's rule, and the load's: the per-element route integrates the
   // load at 2k + OrderW, which is the mass's own unless the integrator was
   // given another. One table serves both only when they are one rule.
   ElementTransformation &T0 = *mesh.GetElementTransformation(0);
   const IntegrationRule &ir = vm->GetElementIntRule(fe_u, T0);
   if (&ir != &IntRules.Get(fe_u.GetGeomType(),
                            2 * fe_u.GetOrder() + T0.OrderW()))
   { return false; }

   const int NQ = ir.GetNPoints();
   const int ND = fe_u.GetDof();
   const int n = fes_u->GetVDim();
   const int NPC = fe_pc.GetDof();
   const int sdim = mesh.SpaceDimension();
   MFEM_VERIFY(vm->GetMatrixCoefficient()->GetHeight() == n,
               "the frozen law is " << vm->GetMatrixCoefficient()->GetHeight()
               << " square, the flux space has vdim " << n);

   MixedSystemFluxLawTable t;
   t.NE = NE;
   t.NQ = NQ;
   t.sdim = sdim;
   t.n = n;
   t.K.SetSize(n * n * NQ * NE);
   t.G.SetSize(n * NQ * NE);
   t.P.SetSize(NQ * NE);
   t.P.UseDevice(true);

   // The points and their weights, ip.weight times the Jacobian's, as the
   // host's Transform() and Weight() give them.
   Vector W;
   HDGElementPointsAndWeights(mesh, ir, t.X, W);

   // The frozen potential at the points: one reference table, the
   // coefficient's GetValue() arithmetic (a VALUE-mapped scalar space).
   {
      Vector sh;
      HDGRuleShapes(fe_pc, ir, &sh);
      HDGLawPotential(NE, NQ, NPC, sh, pc, pc_vd, t.P);
   }

   // The caller's kernel.
   law.eval(t, law.law);
   law.used = true;

   // The mass weights, as HDGElementMassBatched() forms a MatrixCoefficient's
   // on the host: the point's weight times K's entry.
   {
      Vector wt;
      HDGLawMassWeights(n * n, W, t.K, wt);
      HDGElementMassBatched(*fes_u, ir, wt, Mu);
   }

   // The load (g, v), NU per element, field-outermost as
   // VectorDomainLFIntegrator writes it.
   {
      Vector sh;
      HDGRuleShapes(fe_u, ir, &sh);
      HDGLawLoad(NE, NQ, ND, n, sh, W, t.G, Gu);
   }
   return true;
}

bool MixedSystemForm::ReconstructFluxAndPotBatched(
   const MixedSystemHybridization &h, const GridFunction &pc,
   const GridFunction &ut,
   GridFunction &u, GridFunction &p, GridFunction &tr,
   const Array<NonlinearFormIntegrator*> *Mp_nl,
   const FrozenDualFluxCoefficient *frozen, MixedSystemFluxLawSeam *law,
   ReconTangent *tangent) const
{
   const FiniteElementSpace &fes_tr = *tr.FESpace();
   const FiniteElementSpace &fes_pc = *pc.FESpace();
   const FiniteElementSpace &fes_ut = *ut.FESpace();
   if (!ReconstructionCanBatch(h, fes_tr, fes_pc, fes_ut, Mp_nl))
   { return false; }

   Mesh &mesh = *fes_u->GetMesh();
   const int NE = mesh.GetNE(), NF = mesh.GetNumFaces();
   const int dim = mesh.Dimension();
   const Geometry::Type geom = mesh.GetElementBaseGeometry(0);
   const int NFE = Geometries.NumBdr(geom);
   const FiniteElement &fe_u = *fes_u->GetFE(0);
   const FiniteElement &fe_p = *fes_p->GetFE(0);
   const FiniteElement &fe_pc = *fes_pc.GetFE(0);
   const FiniteElement &fe_ut = *fes_ut.GetFE(0);
   const FiniteElement &fe_tr = *fes_tr.GetFaceElement(0);
   const FiniteElement &fe_utf = *fes_ut.GetFaceElement(0);
   const int NU = fe_u.GetDof() * fes_u->GetVDim();
   const int NP = fe_p.GetDof();
   const int NPC = fe_pc.GetDof();
   const int NDUT = fe_ut.GetDof();
   const int TRD = fe_tr.GetDof();
   // The total flux's face dofs, which are NOT the enriched trace's: that is
   // one order higher.
   const int TRUT = fe_utf.GetDof();
   const int N = NU + NP + NFE * TRD;

   // ---- The element's faces and each one's side, as the host route sees
   // them; and each face's owner, the last element to list it. ------------
   Array<int> el_face(NE * NFE), side(NE * NFE), owner(NF);
   owner = -1;
   {
      Array<int> fl, oris;
      for (int z = 0; z < NE; z++)
      {
         if (dim == 2) { mesh.GetElementEdges(z, fl, oris); }
         else { mesh.GetElementFaces(z, fl, oris); }
         MFEM_VERIFY(fl.Size() == NFE, "element " << z << " has " << fl.Size()
                     << " faces, not " << NFE);
         for (int j = 0; j < NFE; j++)
         {
            int e1, e2;
            mesh.GetFaceElements(fl[j], &e1, &e2);
            el_face[NFE * z + j] = fl[j];
            side[NFE * z + j] = (e1 == z) ? 0 : 1;
            owner[fl[j]] = z;
         }
      }
   }

   // ---- The index maps. -----------------------------------------------
   Array<int> u_vd(NE * NU), p_vd(NE * NP), pc_vd(NE * NPC),
         ut_evd(NE * NDUT), ut_fvd(NE * NFE * TRUT), tr_vd(NF * TRD), vd;
   for (int z = 0; z < NE; z++)
   {
      fes_u->GetElementVDofs(z, vd);
      for (int i = 0; i < NU; i++) { u_vd[NU * z + i] = vd[i]; }
      fes_p->GetElementVDofs(z, vd);
      for (int i = 0; i < NP; i++) { p_vd[NP * z + i] = vd[i]; }
      fes_pc.GetElementVDofs(z, vd);
      for (int i = 0; i < NPC; i++) { pc_vd[NPC * z + i] = vd[i]; }
      fes_ut.GetElementVDofs(z, vd);
      for (int i = 0; i < NDUT; i++) { ut_evd[NDUT * z + i] = vd[i]; }
   }
   for (int k = 0; k < NE * NFE; k++)
   {
      fes_ut.GetFaceVDofs(el_face[k], vd);
      for (int l = 0; l < TRUT; l++) { ut_fvd[TRUT * k + l] = vd[l]; }
   }
   for (int f = 0; f < NF; f++)
   {
      fes_tr.GetFaceVDofs(f, vd);
      for (int l = 0; l < TRD; l++) { tr_vd[TRD * f + l] = vd[l]; }
   }

   // ---- The blocks, in kernels. ----------------------------------------
   Vector Mu, Bd, Ct, Pf;
   Vector Gu;
   // A frozen law from the caller's device callable: the mass and its load
   // from the law's tables, nothing per point on the host.
   const bool law_tabled = frozen && law
                           && FluxLawTable(pc, pc_vd, *law, Mu, Gu);
   if (!law_tabled)
   {
      HDGElementMassBatched(*fes_u, *M_u->GetDBFI(), Mu);
   }
   // A frozen law's load: on the host, by the per-element route's own
   // integrator and rule, so that the two routes agree to the bit. A host
   // loop beside the frozen mass's, which evaluates its coefficient on the
   // host too; see FrozenDualFluxOffsetCoefficient.
   if (frozen && !law_tabled)
   {
      FrozenDualFluxOffsetCoefficient g_coeff(*frozen);
      std::unique_ptr<LinearFormIntegrator> g;
      if (fe_u.GetRangeType() == FiniteElement::VECTOR)
      {
         g.reset(new VectorFEDomainLFIntegrator(g_coeff));
      }
      else { g.reset(new VectorDomainLFIntegrator(g_coeff)); }
      Gu.SetSize(NU * NE);
      real_t *pg = Gu.HostWrite();
      IsoparametricTransformation T;
      Vector g_e;
      for (int z = 0; z < NE; z++)
      {
         mesh.GetElementTransformation(z, &T);
         const FiniteElement *fe_z = fes_u->GetFE(z);
         g->SetIntRule(&IntRules.Get(fe_z->GetGeomType(),
                                     2 * fe_z->GetOrder() + T.OrderW()));
         g->AssembleRHSElementVect(*fe_z, T, g_e);
         MFEM_ASSERT(g_e.Size() == NU, "flux load size");
         for (int i = 0; i < NU; i++) { pg[i + NU * z] = g_e(i); }
      }
   }
   HDGElementDivBatched(*fes_u, *fes_p, *B->GetDBFI(), Bd);
   HDGNormalTraceJumpBatched(fes_tr, *fes_u, *h.GetFluxConstraintIntegrator(),
                             el_face, side, Ct);
   Array<BilinearFormIntegrator*> integs;
   ReconPotIntegrators(h.GetPotConstraintIntegrator(), integs);
   bool have_pot = integs.Size() > 0;
   // A tangent's dtau is the live constraint's, at the frozen table's points.
   if (tangent && (have_pot || !h.HasFrozenFaceStabilization())) { return false; }
   if (have_pot) { HDGFaceSideBatched(fes_tr, *fes_p, integs, el_face, side, Pf); }
   else if (h.HasFrozenFaceStabilization())
   {
      // The live constraint, its stabilization frozen as data: the same
      // one-sided blocks, with `face_w s` from the table.
      MFEM_VERIFY(h.FrozenFaceSideBlocks(fes_tr, *fes_p, el_face, side, Pf),
                  "the frozen stabilization's table is not this mesh's faces");
      have_pot = true;
   }

   // ---- The right-hand side's tables. ----------------------------------
   // The element term at VectorDomainLFIntegrator's default rule, the face
   // term at the host route's, and the closure at its own.
   const int orderw = mesh.GetElementTransformation(0)->OrderW();
   const IntegrationRule &ire = IntRules.Get(geom, 2 * fe_p.GetOrder());
   const IntegrationRule &irf = IntRules.Get(fe_utf.GetGeomType(),
                                             fe_utf.GetOrder() + fe_tr.GetOrder()
                                             + ((fe_tr.GetMapType() != FiniteElement::VALUE)
                                                ? mesh.GetFaceTransformation(0)->OrderW() : 0));
   const IntegrationRule &irc = IntRules.Get(geom, fe_p.GetOrder() + orderw);
   MFEM_VERIFY(fe_tr.GetMapType() == FiniteElement::VALUE,
               "an INTEGRAL-mapped trace divides by the face weight per face");
   const int NQE = ire.GetNPoints(), NQF = irf.GetNPoints(),
             NQC = irc.GetNPoints();
   Vector we(NQE), phe, dve(NQE * NDUT);
   Vector wf(NQF), trf, utf;
   Vector wc(NQC), phc, pcc;
   for (Vector *v : {&we, &dve, &wf, &wc}) { v->UseDevice(true); }
   // The scalar reference tables on the device (HDGRuleShapes()); the total
   // flux's DIVERGENCE table (an H(div) element, which HDGDeviceShapes() does
   // not build) and the rules' weights on the host.
   HDGRuleShapes(fe_p, ire, &phe);
   HDGRuleShapes(fe_tr, irf, &trf);
   HDGRuleShapes(fe_utf, irf, &utf);
   HDGRuleShapes(fe_p, irc, &phc);
   HDGRuleShapes(fe_pc, irc, &pcc);
   {
      Vector s(NDUT);
      real_t *pwe = we.HostWrite(), *pdve = dve.HostWrite();
      for (int q = 0; q < NQE; q++)
      {
         const IntegrationPoint &ip = ire.IntPoint(q);
         pwe[q] = ip.weight;
         fe_ut.CalcDivShape(ip, s);
         for (int a = 0; a < NDUT; a++) { pdve[q + NQE * a] = s(a); }
      }
      real_t *pwf = wf.HostWrite();
      for (int q = 0; q < NQF; q++) { pwf[q] = irf.IntPoint(q).weight; }
      real_t *pwc = wc.HostWrite();
      for (int q = 0; q < NQC; q++) { pwc[q] = irc.IntPoint(q).weight; }
   }
   // Not Mesh::GetGeometricFactors(), which would add nodes to a mesh
   // without them; see HDGElementGeometry.
   const HDGElementGeometry ge(mesh, ire, GeometricFactors::DETERMINANTS);
   const HDGElementGeometry gc(mesh, irc, GeometricFactors::DETERMINANTS);

   // ---- Assemble, factor, solve and store, a chunk of elements at a time.
   // The local matrices are N^2 each -- 1764 reals at k = 2 in 2-D -- so all
   // of them at once is a gigabyte and a half on meq's largest mesh. A chunk
   // bounded in reals keeps the working set fixed.
   constexpr int chunk_cap = 1 << 24;   // 128 MB at double precision
   const int chunk = std::max(1, std::min(NE, chunk_cap / (N * N)));
   DenseTensor A;
   Vector rhs;
   rhs.UseDevice(true);
   Array<int> piv;
   const bool refine = h.GetLocalRefinement();
   Vector rhs_hi, rhs_lo, A0, res;
   rhs_hi.UseDevice(true);
   rhs_lo.UseDevice(true);
   A0.UseDevice(true);
   res.UseDevice(true);
   // ReconstructTangent(): each direction's outputs on the state's spaces.
   const int ND = tangent ? (int)tangent->dirs->size() : 0;
   for (int i = 0; i < ND; i++)
   {
      MixedSystemTangentDirection &d = (*tangent->dirs)[i];
      for (std::pair<GridFunction*, GridFunction*> g :
           {
              std::make_pair(d.du, &u), std::make_pair(d.dp, &p),
              std::make_pair(d.dtr, &tr)
           })
      {
         if (!g.first->FESpace()) { g.first->SetSpace(g.second->FESpace()); }
         MFEM_VERIFY(g.first->FESpace() == g.second->FESpace(),
                     "tangent direction " << i << ": an output is not on the "
                     "state's reconstructed space");
      }
   }
   Vector rhs_t, lo_t, hi_t, Pt;
   rhs_t.UseDevice(true);
   lo_t.UseDevice(true);
   hi_t.UseDevice(true);
   Array<int> fc, sc;
   const Vector no_load;

   for (int z0 = 0; z0 < NE; z0 += chunk)
   {
      const int nc = std::min(chunk, NE - z0);
      A.SetSize(N, N, nc);
      rhs.SetSize(N * nc);
      HDGReconAssemble(z0, nc, NU, NP, NFE, TRD, TRUT, NDUT, NPC, have_pot,
                       Mu, Bd,
                       Ct, Pf, side, NQE, we, phe, dve, ge.DetJ(), NQF, wf, trf,
                       utf, NQC, wc, phc, pcc, gc.DetJ(), ut_evd, ut_fvd, pc_vd,
                       ut, pc, Gu, A, rhs);
      if (refine)
      {
         // SetLocalRefinement(): the load again, in double (hi + lo), and the
         // matrices as assembled, before the factorisation overwrites them.
         // The view is a copy of A's Memory, so its read is carried back.
         rhs_lo.SetSize(N * nc);
         HDGReconLoadDouble(z0, nc, NU, NP, NFE, TRD, TRUT, NDUT, NPC, side,
                            NQE, we, phe, dve, ge.DetJ(), NQF, wf, trf, utf,
                            NQC, wc, pcc, gc.DetJ(), ut_evd, ut_fvd, pc_vd,
                            ut, pc, Gu, rhs, rhs_lo);
         rhs_hi = rhs;
         Vector A_v;
         A_v.NewMemoryAndSize(A.GetMemory(), N * N * nc, false);
         A_v.UseDevice(true);
         A0 = A_v;
         A.GetMemory().Sync(A_v.GetMemory());
      }
      BatchedLinAlg::LUFactor(A, piv);
      BatchedLinAlg::LUSolve(A, piv, rhs);
      if (refine)
      {
         res.SetSize(N * nc);
         HDGReconResidual(nc, N, A0, rhs, rhs_hi, rhs_lo, res);
         BatchedLinAlg::LUSolve(A, piv, res);
         rhs += res;
      }
      HDGReconScatter(z0, nc, NU, NP, NFE, TRD, u_vd, p_vd, el_face, owner,
                      tr_vd, rhs, u, p, tr);

      // ReconstructTangent()'s directions, against the factors just taken:
      // each one's load from its total flux and potential, less
      // A_tau(dtau) y0 with y0 = the state's local solutions, in @a rhs.
      if (ND > 0)
      {
         // Copies, not views: both lists have been read on the device, and a
         // MakeRef() of a registered buffer would be read raw on the host
         // (a fault under Device("debug")) and register an alias besides.
         const int *pe = el_face.HostRead(), *ps = side.HostRead();
         fc.SetSize(NFE * nc);
         sc.SetSize(NFE * nc);
         for (int k = 0; k < NFE * nc; k++)
         {
            fc[k] = pe[NFE * z0 + k];
            sc[k] = ps[NFE * z0 + k];
         }
      }
      for (int i = 0; i < ND; i++)
      {
         MixedSystemTangentDirection &d = (*tangent->dirs)[i];
         const Vector &dpc = d.dsol->GetBlock(1);
         rhs_t.SetSize(N * nc);
         if (refine)
         {
            lo_t.SetSize(N * nc);
            HDGReconLoadDouble(z0, nc, NU, NP, NFE, TRD, TRUT, NDUT, NPC, side,
                               NQE, we, phe, dve, ge.DetJ(), NQF, wf, trf, utf,
                               NQC, wc, pcc, gc.DetJ(), ut_evd, ut_fvd, pc_vd,
                               *d.dut, dpc, no_load, rhs_t, lo_t);
         }
         else
         {
            HDGReconRHS(z0, nc, NU, NP, NFE, TRD, TRUT, NDUT, NPC, side, NQE,
                        we, phe, dve, ge.DetJ(), NQF, wf, trf, utf, NQC, wc,
                        pcc, gc.DetJ(), ut_evd, ut_fvd, pc_vd, *d.dut, dpc,
                        no_load, rhs_t);
         }
         MFEM_VERIFY(h.TangentFaceSideBlocks(fes_tr, *fes_p, fc, sc, NFE * z0,
                                             (*tangent->dtau_r)[i], Pt),
                     "the tangent's dtau table is not this reconstruction's");
         HDGReconTauApply(nc, NU, NP, NFE, TRD, Pt, rhs, rhs_t,
                          refine ? &lo_t : nullptr);
         if (refine) { hi_t = rhs_t; }
         BatchedLinAlg::LUSolve(A, piv, rhs_t);
         if (refine)
         {
            res.SetSize(N * nc);
            HDGReconResidual(nc, N, A0, rhs_t, hi_t, lo_t, res);
            BatchedLinAlg::LUSolve(A, piv, res);
            rhs_t += res;
         }
         HDGReconScatter(z0, nc, NU, NP, NFE, TRD, u_vd, p_vd, el_face, owner,
                         tr_vd, rhs_t, *d.du, *d.dp, *d.dtr);
      }
   }
   return true;
}

void MixedSystemForm::EliminateTrueDofsInRHS(const Array<int> &tdofs_flux,
                                             const BlockVector &x, BlockVector &b)
{
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   if (hybridization)
   {
      hybridization->EliminateTrueDofsInRHS(tdofs_flux, x, b);
      return;
   }
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
#ifdef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
   if (reduction)
   {
      reduction->EliminateTrueDofsInRHS(tdofs_flux, x, b);
      return;
   }
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
   EliminateVDofsInRHS(tdofs_flux, x, b);
}

void MixedSystemForm::EliminateVDofsInRHS(const Array<int> &vdofs_flux,
                                          const BlockVector &x, BlockVector &b)
{
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   if (hybridization)
   {
      hybridization->EliminateVDofsInRHS(vdofs_flux, x, b);
      return;
   }
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
#ifdef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
   if (reduction)
   {
      reduction->EliminateVDofsInRHS(vdofs_flux, x, b);
      return;
   }
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
   if (B)
   {
      if (bsym)
      {
         //In the case of the symmetrized system, the sign is opposite!
         Vector b_(fes_p->GetVSize());
         b_ = 0.;
         B->EliminateTrialVDofsInRHS(vdofs_flux, x.GetBlock(0), b_);
         b.GetBlock(1) -= b_;
      }
      else
      {
         B->EliminateTrialVDofsInRHS(vdofs_flux, x.GetBlock(0), b.GetBlock(1));
      }
   }
   if (M_u)
   {
      M_u->EliminateVDofsInRHS(vdofs_flux, x.GetBlock(0), b.GetBlock(0));
   }
   else if (Mnl_u || Mnl)
   {
      b.GetBlock(0).SetSubVector(vdofs_flux, 0.);
   }
}

void MixedSystemForm::Mult(const Vector &x, Vector &y) const
{
   if (!block_op)
   {
      NonblockMult(x, y);
   }
   else
   {
      block_op->Mult(x, y);
   }
   if (Mnl)
   {
      if (bsym)
      {
         BlockVector ynl(toffsets);
         Mnl->Mult(x, ynl);
         ynl.GetBlock(1).Neg();
         y += ynl;
      }
      else
      {
         Mnl->AddMult(x, y);
      }
   }
}

void MixedSystemForm::NonblockMult(const Vector &x, Vector &y) const
{
   const BlockVector xb(const_cast<Vector&>(x), offsets);
   BlockVector yb(y, offsets);

   if (M_u) { M_u->Mult(xb.GetBlock(0), yb.GetBlock(0)); }
   else { yb.GetBlock(0) = 0.; }

   if (M_p)
   {
      M_p->Mult(xb.GetBlock(1), yb.GetBlock(1));
      if (bsym) { yb.GetBlock(1).Neg(); }
   }
   else { yb.GetBlock(1) = 0.; }

   if (B)
   {
      B->AddMult(xb.GetBlock(0), yb.GetBlock(1), (bsym)?(-1.):(+1.));
      B->AddMultTranspose(xb.GetBlock(1), yb.GetBlock(0), (bsym)?(-1.):(+1.));
   }
}

Operator &MixedSystemForm::GetGradient(const Vector &x) const
{
   const BlockVector bx(const_cast<Vector&>(x), toffsets);

   if (!Mnl && !Mnl_u && !Mnl_p)
   {
      MFEM_VERIFY(block_op, "MixedSystemForm must be finalized!");
      return *block_op;
   }

   if (Mnl_u || Mnl_p)
   {
      if (!block_grad)
      {
         block_grad.reset(new BlockOperator(toffsets));
      }

      if (opM_u.Ptr())
      {
         block_grad->SetDiagonalBlock(0, opM_u.Ptr());
      }
      else if (M_u)
      {
         block_grad->SetDiagonalBlock(0, M_u.get());
      }
      else if (Mnl_u)
      {
         block_grad->SetDiagonalBlock(0, &Mnl_u->GetGradient(bx.GetBlock(0)));
      }

      if (opM_p.Ptr())
      {
         block_grad->SetDiagonalBlock(1, opM_p.Ptr(), (bsym)?(-1.):(+1.));
      }
      else if (M_p)
      {
         block_grad->SetDiagonalBlock(1, M_p.get(), (bsym)?(-1.):(+1.));
      }
      else if (Mnl_p)
      {
         block_grad->SetDiagonalBlock(1, &Mnl_p->GetGradient(bx.GetBlock(1)),
                                      (bsym)?(-1.):(+1.));
      }

      if (B)
      {
         if (!opB.Ptr() || !opBt.Ptr())
         {
            opB.Reset(B.get(), false);
            ConstructBT(B.get());
         }
         block_grad->SetBlock(0, 1, opBt.Ptr(), (bsym)?(-1.):(+1.));
         block_grad->SetBlock(1, 0, opB.Ptr(), (bsym)?(-1.):(+1.));
      }

      if (!Mnl) { return *block_grad; }
   }

   opG.Reset(new Gradient(*this, x));
   return *opG.Ptr();
}

void MixedSystemForm::Gradient::Mult(const Vector &x, Vector &y) const
{
   if (p.block_grad)
   {
      p.block_grad->Mult(x, y);
   }
   else
   {
      p.block_op->Mult(x, y);
   }

   if (p.bsym)
   {
      BlockVector ynl(p.toffsets);
      G.Mult(x, ynl);
      ynl.GetBlock(1).Neg();
      y += ynl;
   }
   else
   {
      G.AddMult(x, y);
   }
}

const BlockOperator &MixedSystemForm::Gradient::BlockMatrices() const
{
   if (block_grad) { return *block_grad.get(); }

   block_grad.reset(new BlockOperator(p.toffsets));

   const BlockOperator *bop = (p.block_grad)?(p.block_grad.get()):
                              (p.block_op.get());
   const BlockOperator *bgrad = static_cast<const BlockOperator*>(&G);

   for (int i = 0; i < 2; i++)
      for (int j = 0; j < 2; j++)
      {
         //off-diagonals of bgrad are expected to be zero
         if (i == j && !bop->IsZeroBlock(i,j) && !bgrad->IsZeroBlock(i,j))
         {
            const SparseMatrix *sop = dynamic_cast<const SparseMatrix*>(
                                         &(bop->GetBlock(i,j)));
            const SparseMatrix *sgrad = dynamic_cast<const SparseMatrix*>(
                                           &(bgrad->GetBlock(i,j)));

            MFEM_ASSERT(sop && sgrad, "Not a SparseMatrix!");

            smats[i][j].reset(mfem::Add(*sop, *sgrad));
            block_grad->SetBlock(i, j, smats[i][j].get(), bop->GetBlockCoef(i,j));
         }
         else
         {
            const Operator *op;
            real_t c;
            if (!bop->IsZeroBlock(i,j))
            {
               op = &(bop->GetBlock(i,j));
               c = bop->GetBlockCoef(i,j);
            }
            else
            {
               op = &(bgrad->GetBlock(i,j));
               c = (i != 0 && p.bsym)?(-1):(+1.);
            }
            // transpose operator is passed as is
            MFEM_ASSERT((i == 0 && j == 1) ||
                        dynamic_cast<const SparseMatrix*>(op), "Not a SparseMatrix!");
            block_grad->SetBlock(i, j, const_cast<Operator*>(op), c);
         }
      }

   return *block_grad;
}

void MixedSystemForm::Update()
{
   // Check for different size (e.g. assembled form on non-conforming space)
   // or different sequence number.
   const bool full_update = (fes_u->GetVSize() != offsets[1] - offsets[0]
                             || fes_p->GetVSize() != offsets[2] - offsets[1]
                             || sequence < fes_u->GetSequence());

   UpdateOffsetsAndSize();

   if (M_u) { M_u->Update(); }
   if (M_p) { M_p->Update(); }
   if (Mnl_u) { Mnl_u->Update(); }
   if (Mnl_p) { Mnl_p->Update(); }
   if (B) { B->Update(); }
   if (Mnl) { Mnl->Update(); }
   if (b_u) { b_u->Update(fes_u, block_b->GetBlock(0), 0); }
   if (b_p) { b_p->Update(fes_p, block_b->GetBlock(1), 0); }
   // The skeleton load owns its storage, so it re-sizes rather than
   // re-references. The hybridization's borrowed pointer stays valid.
   if (b_t) { b_t->Update(); }

   opBt.Clear();

   if (full_update)
   {
      reduction.reset();
      hybridization.reset();
      sequence = fes_u->GetSequence();
   }
   else
   {
      if (reduction) { reduction->Reset(); }
      if (hybridization) { hybridization->Reset(); }
   }
   reconstruction.reset();
}

void MixedSystemForm::AssembleDivLDGFaces(int skip_zeros)
{
   Mesh *mesh = fes_p->GetMesh();
   FaceElementTransformations *tr;
#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
   DenseMatrix elmat1, elmat2;
   Array<int> tr_vdofs1, te_vdofs1, tr_vdofs2, te_vdofs2;
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS

   auto &interior_face_integs = *B->GetFBFI();

   if (interior_face_integs.Size())
   {
      DenseMatrix elmat, elem_mat;

      int nfaces = mesh->GetNumFaces();
      for (int f = 0; f < nfaces; f++)
      {
         tr = mesh -> GetInteriorFaceTransformations (f);
         if (tr == NULL) { continue; }

         const FiniteElement *trial_fe1 = fes_u->GetFE(tr->Elem1No);
         const FiniteElement *trial_fe2 = fes_u->GetFE(tr->Elem2No);
         const FiniteElement *test_fe1 = fes_p->GetFE(tr->Elem1No);
         const FiniteElement *test_fe2 = fes_p->GetFE(tr->Elem2No);

         interior_face_integs[0]->AssembleFaceMatrix(*trial_fe1, *test_fe1, *trial_fe2,
                                                     *test_fe2, *tr, elmat);
         for (int i = 1; i < interior_face_integs.Size(); i++)
         {
            interior_face_integs[i]->AssembleFaceMatrix(*trial_fe1, *test_fe1, *trial_fe2,
                                                        *test_fe2, *tr, elem_mat);
            elmat += elem_mat;
         }

         reduction->AssembleDivFaceMatrix(f, elmat);

#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
         fes_u->GetElementVDofs(tr->Elem1No, tr_vdofs1);
         fes_p->GetElementVDofs(tr->Elem1No, te_vdofs1);
         fes_u->GetElementVDofs(tr->Elem2No, tr_vdofs2);
         fes_p->GetElementVDofs(tr->Elem2No, te_vdofs2);
         tr_vdofs1.Append(tr_vdofs2);
         te_vdofs1.Append(te_vdofs2);
         B->SpMat().AddSubMatrix(te_vdofs1, tr_vdofs1, elmat, skip_zeros);
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
      }
   }

   auto &boundary_face_integs = *B->GetBFBFI();
   auto &boundary_face_integs_marker = *B->GetBFBFI_Marker();

   if (boundary_face_integs.Size())
   {
      DenseMatrix elmat, elem_mat;

      // Which boundary attributes need to be processed?
      Array<int> bdr_attr_marker(mesh->bdr_attributes.Size() ?
                                 mesh->bdr_attributes.Max() : 0);
      bdr_attr_marker = 0;
      for (int k = 0; k < boundary_face_integs_marker.Size(); k++)
      {
         if (boundary_face_integs_marker[k] == NULL)
         {
            bdr_attr_marker = 1;
            break;
         }
         Array<int> &bdr_marker = *boundary_face_integs_marker[k];
         MFEM_ASSERT(bdr_marker.Size() == bdr_attr_marker.Size(),
                     "invalid boundary marker for boundary face integrator #"
                     << k << ", counting from zero");
         for (int i = 0; i < bdr_attr_marker.Size(); i++)
         {
            bdr_attr_marker[i] |= bdr_marker[i];
         }
      }

      for (int be = 0; be < fes_p -> GetNBE(); be++)
      {
         const int bdr_attr = mesh->GetBdrAttribute(be);
         if (bdr_attr_marker[bdr_attr-1] == 0) { continue; }

         tr = mesh -> GetBdrFaceTransformations (be);
         if (tr != NULL)
         {
            const FiniteElement *trial_fe1 = fes_u->GetFE(tr->Elem1No);
            const FiniteElement *test_fe1 = fes_p->GetFE(tr->Elem1No);
            const int tr_ndof1 = trial_fe1->GetDof() * fes_u->GetVDim();
            const int te_ndof1 = test_fe1->GetDof() * fes_p->GetVDim();

            elmat.SetSize(te_ndof1, tr_ndof1);
            elmat = 0.;

            for (int i = 0; i < boundary_face_integs.Size(); i++)
            {
               if (boundary_face_integs_marker[i]
                   && (*boundary_face_integs_marker[i])[bdr_attr-1] == 0) { continue; }

               boundary_face_integs[i]->AssembleFaceMatrix(*trial_fe1, *test_fe1, *trial_fe1,
                                                           *test_fe1, *tr, elem_mat);
               elmat += elem_mat;
            }

            const int face = mesh->GetBdrElementFaceIndex(be);
            reduction->AssembleDivFaceMatrix(face, elmat);

#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            fes_u->GetElementVDofs(tr->Elem1No, tr_vdofs1);
            fes_p->GetElementVDofs(tr->Elem1No, te_vdofs1);
            B->SpMat().AddSubMatrix(te_vdofs1, tr_vdofs1, elmat, skip_zeros);
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
         }
      }
   }
}

void MixedSystemForm::AssemblePotLDGFaces(int skip_zeros)
{
   Mesh *mesh = fes_p->GetMesh();
   FaceElementTransformations *tr;
#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
   DenseMatrix elmat1, elmat2;
   Array<int> vdofs1, vdofs2;
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS

   auto &interior_face_integs = *M_p->GetFBFI();

   if (interior_face_integs.Size())
   {
      DenseMatrix elmat, elem_mat;

      int nfaces = mesh->GetNumFaces();
      for (int f = 0; f < nfaces; f++)
      {
         tr = mesh -> GetInteriorFaceTransformations (f);
         if (tr == NULL) { continue; }

         const FiniteElement *fe1 = fes_p->GetFE(tr->Elem1No);
         const FiniteElement *fe2 = fes_p->GetFE(tr->Elem2No);

         interior_face_integs[0]->AssembleFaceMatrix(*fe1, *fe2, *tr, elmat);
         for (int i = 1; i < interior_face_integs.Size(); i++)
         {
            interior_face_integs[i]->AssembleFaceMatrix(*fe1, *fe2, *tr, elem_mat);
            elmat += elem_mat;
         }

         reduction->AssemblePotFaceMatrix(f, elmat);

#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
         fes_p->GetElementVDofs(tr->Elem1No, vdofs1);
         const int ndof1 = vdofs1.Size();
         elmat1.CopyMN(elmat, ndof1, ndof1, 0, 0);
         M_p->SpMat().AddSubMatrix(vdofs1, vdofs1, elmat1, skip_zeros);

         fes_p->GetElementVDofs(tr->Elem2No, vdofs2);
         const int ndof2 = vdofs2.Size();
         elmat2.CopyMN(elmat, ndof2, ndof2, ndof1, ndof1);
         M_p->SpMat().AddSubMatrix(vdofs2, vdofs2, elmat2, skip_zeros);
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
      }
   }

   auto &boundary_face_integs = *M_p->GetBFBFI();
   auto &boundary_face_integs_marker = *M_p->GetBFBFI_Marker();

   if (boundary_face_integs.Size())
   {
      DenseMatrix elmat, elem_mat;

      // Which boundary attributes need to be processed?
      Array<int> bdr_attr_marker(mesh->bdr_attributes.Size() ?
                                 mesh->bdr_attributes.Max() : 0);
      bdr_attr_marker = 0;
      for (int k = 0; k < boundary_face_integs_marker.Size(); k++)
      {
         if (boundary_face_integs_marker[k] == NULL)
         {
            bdr_attr_marker = 1;
            break;
         }
         Array<int> &bdr_marker = *boundary_face_integs_marker[k];
         MFEM_ASSERT(bdr_marker.Size() == bdr_attr_marker.Size(),
                     "invalid boundary marker for boundary face integrator #"
                     << k << ", counting from zero");
         for (int i = 0; i < bdr_attr_marker.Size(); i++)
         {
            bdr_attr_marker[i] |= bdr_marker[i];
         }
      }

      for (int be = 0; be < fes_p -> GetNBE(); be++)
      {
         const int bdr_attr = mesh->GetBdrAttribute(be);
         if (bdr_attr_marker[bdr_attr-1] == 0) { continue; }

         tr = mesh -> GetBdrFaceTransformations (be);
         if (tr != NULL)
         {
            const FiniteElement *fe1 = fes_p->GetFE(tr->Elem1No);
            const int ndof1 = fe1->GetDof() * fes_p->GetVDim();

            elmat.SetSize(ndof1);
            elmat = 0.;

            for (int i = 0; i < boundary_face_integs.Size(); i++)
            {
               if (boundary_face_integs_marker[i]
                   && (*boundary_face_integs_marker[i])[bdr_attr-1] == 0) { continue; }

               boundary_face_integs[i]->AssembleFaceMatrix(*fe1, *fe1, *tr, elem_mat);
               elmat += elem_mat;
            }

            const int face = mesh->GetBdrElementFaceIndex(be);
            reduction->AssemblePotFaceMatrix(face, elmat);

#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            fes_p->GetElementVDofs(tr->Elem1No, vdofs1);
            M_p->SpMat().AddSubMatrix(vdofs1, vdofs1, elmat, skip_zeros);
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
         }
      }
   }
}

void MixedSystemForm::AssembleFluxMassBdrFaces(int skip_zeros)
{
   Array<BilinearFormIntegrator*> &boundary_face_integs = *M_u->GetBFBFI();
   const int num_boundary_face_integs = boundary_face_integs.Size();

   // The batched pass replaces the whole loop below, markers and the
   // periodic-mesh guard included; it builds its own work list from the same
   // two rules. See AssembleFluxMassBdrMatricesBatched(), and note that what
   // it batches is the SCATTER -- the integrators are evaluated on the host
   // either way, there being no integrator family here to dispatch on.
   if (num_boundary_face_integs > 0 &&
       !hybridization->AssembleFluxMassBdrMatricesBatched(M_u.get(), skip_zeros))
   {
      // BEFORE the loop, because the loop is host code accumulating into Af
      // and Ae through raw pointers and the element pass above may have been
      // a kernel. The one at the end of this routine is then a no-op on this
      // branch, the host copies already being valid.
      //
      // **Not reachable today, and saying so is the point.**
      // CanBatchFluxMassBdrFaces() accepts exactly when this loop would have
      // work to do, so under AssemblyMode::Batched the two are never both
      // live: work admitted means the kernel was taken, and no work admitted
      // means this loop reads nothing. It is here because the gate is the only
      // thing making that true -- add one refusal to it (a vdim condition, a
      // geometry condition, ParallelC()) and this line is what stands between
      // that and a fault naming neither the array nor the routine that left it
      // there. Measured, with the gate forced false by a probe while work was
      // admitted: without this line the fault lands inside
      // MixedSystemHybridization::AssembleFluxMassMatrix() under Device("debug").
      // Exactly what it writes, A and Ae; Ae was only made readable here
      // until the blocks were zeroed on the device (#LB_ELIM).
      hybridization->TakeLocalBlocksToHost(MixedSystemHybridization::LB_FLUX |
                                           MixedSystemHybridization::LB_ELIM);

      Array<Array<int>*> &boundary_face_integs_marker = *M_u->GetBFBFI_Marker();
      Mesh *mesh = fes_u->GetMesh();
      DenseMatrix elmat;

      // Which boundary attributes need to be processed?
      Array<int> bdr_attr_marker(mesh->bdr_attributes.Size() ?
                                 mesh->bdr_attributes.Max() : 0);
      bdr_attr_marker = 0;
      for (int k = 0; k < num_boundary_face_integs; k++)
      {
         if (boundary_face_integs_marker[k] == NULL)
         {
            bdr_attr_marker = 1;
            break;
         }
         Array<int> &bdr_marker = *boundary_face_integs_marker[k];
         MFEM_ASSERT(bdr_marker.Size() == bdr_attr_marker.Size(),
                     "invalid boundary marker for boundary face integrator #"
                     << k << ", counting from zero");
         for (int i = 0; i < bdr_attr_marker.Size(); i++)
         {
            bdr_attr_marker[i] |= bdr_marker[i];
         }
      }

      for (int i = 0; i < fes_u->GetNBE(); i++)
      {
         const int bdr_attr = mesh->GetBdrAttribute(i);
         if (bdr_attr_marker[bdr_attr-1] == 0) { continue; }

         FaceElementTransformations *FTr = mesh->GetBdrFaceTransformations(i);
         if (!FTr) { continue; }

         const FiniteElement *fe1 = fes_u->GetFE(FTr->Elem1No);
         // The second element is a dummy on a boundary face, as elsewhere: it
         // is never used, but a null reference cannot be formed.
         const FiniteElement *fe2 = fe1;

         for (int k = 0; k < num_boundary_face_integs; k++)
         {
            if (boundary_face_integs_marker[k] &&
                (*boundary_face_integs_marker[k])[bdr_attr-1] == 0) { continue; }

            boundary_face_integs[k]->AssembleFaceMatrix(*fe1, *fe2, *FTr, elmat);
            MFEM_VERIFY(elmat.Height() == fe1->GetDof() * fes_u->GetVDim() &&
                        elmat.Width() == elmat.Height(),
                        "the flux mass boundary face integrator must return the "
                        "block of the adjacent element alone");
            hybridization->AssembleFluxMassMatrix(FTr->Elem1No, elmat);
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
            Array<int> vdofs;
            fes_u->GetElementVDofs(FTr->Elem1No, vdofs);
            M_u->SpMat().AddSubMatrix(vdofs, vdofs, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
         }
      }
   }

   // Once, after BOTH passes of the flux mass group, and this is where the
   // sync that used to sit at the end of AssembleFluxMassMatricesBatched()
   // went. Either pass may have been a device kernel, and everything
   // downstream -- ComputeElementH(), the local factorisation, the per-element
   // MultInv() -- reads Af, Ae and the offset arrays through raw pointers,
   // which do not sync. Same sequencing, and the same reason, as the end of
   // AssemblePotHDGFaces().
   //
   // It is UNCONDITIONAL, including when there are no boundary integrators at
   // all: the element pass alone can have left the blocks device-valid, and
   // ComputeH() syncs only under LocalFactorMode::Batched, so nothing further
   // down guarantees it.
   //
   // Owning nothing, and reading only Ae. Taking everything here is what used
   // to stop a host pass leaving a stale device copy behind; the host passes
   // now take what they write before writing, so the device copies stay valid
   // and the next kernel uploads nothing. A is LEFT: its host readers sync
   // for themselves. See SyncLocalBlocksToHost().
   hybridization->SyncLocalBlocksToHost(
      MixedSystemHybridization::LB_NONE,
      MixedSystemHybridization::LB_EVERY & ~MixedSystemHybridization::LB_ELIM);
}

void MixedSystemForm::AssemblePotHDGFaces(int skip_zeros)
{
   Mesh *mesh = fes_p->GetMesh();
   DenseMatrix elmat1, elmat2;
   Array<int> vdofs1, vdofs2;

   if (hybridization->GetPotConstraintIntegrator() &&
       !hybridization->AssemblePotFaceMatricesBatched())
   {
      // E, G, H and D, written through raw pointers; taken first, as in
      // Assemble().
      hybridization->TakeLocalBlocksToHost(MixedSystemHybridization::LB_FACE |
                                           MixedSystemHybridization::LB_POT);
      int nfaces = mesh->GetNumFaces();
      for (int f = 0; f < nfaces; f++)
      {
         if (!mesh->FaceIsInterior(f)) { continue; }

         hybridization->ComputeAndAssemblePotFaceMatrix(f, elmat1, elmat2, vdofs1,
                                                        vdofs2);
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
         // M_p is NULL when the potential mass lives on a NonlinearForm and
         // only the constraint came down the linear route -- there is then no
         // sparse potential mass to accumulate into, and nothing wants one.
         if (M_p)
         {
            if (M_p)
            {
               M_p->SpMat().AddSubMatrix(vdofs1, vdofs1, elmat1, skip_zeros);
            }
            M_p->SpMat().AddSubMatrix(vdofs2, vdofs2, elmat2, skip_zeros);
         }
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
      }
   }

   const int num_boundary_face_integs =
      hybridization->NumBdrPotConstraintIntegrators();

   // The batched boundary pass replaces the whole loop below, markers and
   // periodic-mesh guard included; it builds its own face lists from the same
   // two rules. It refuses far more often than it accepts -- see
   // CanBatchPotBdrFaceAssembly().
   if (num_boundary_face_integs > 0 &&
       !hybridization->AssemblePotBdrFaceMatricesBatched())
   {
      // As for the interior pass, and needed even when that pass was the host
      // one: a batched interior pass leaves the face blocks on the device.
      hybridization->TakeLocalBlocksToHost(MixedSystemHybridization::LB_FACE |
                                           MixedSystemHybridization::LB_POT);

      // Which boundary attributes need to be processed?
      Array<int> bdr_attr_marker(mesh->bdr_attributes.Size() ?
                                 mesh->bdr_attributes.Max() : 0);
      bdr_attr_marker = 0;
      for (int k = 0; k < num_boundary_face_integs; k++)
      {
         Array<int> *boundary_face_integs_marker =
            hybridization->GetBdrPotConstraintIntegratorMarker(k);
         if (boundary_face_integs_marker == NULL)
         {
            bdr_attr_marker = 1;
            break;
         }
         Array<int> &bdr_marker = *boundary_face_integs_marker;
         MFEM_ASSERT(bdr_marker.Size() == bdr_attr_marker.Size(),
                     "invalid boundary marker for boundary face integrator #"
                     << k << ", counting from zero");
         for (int i = 0; i < bdr_attr_marker.Size(); i++)
         {
            bdr_attr_marker[i] |= bdr_marker[i];
         }
      }

      for (int f = 0; f < fes_p->GetNBE(); f++)
      {
         const int bdr_attr = mesh->GetBdrAttribute(f);
         if (bdr_attr_marker[bdr_attr-1] == 0) { continue; }

         // A PERIODIC MESH KEEPS THE BOUNDARY ELEMENTS WHOSE FACES THE
         // IDENTIFICATION TURNED INTERIOR, and GetBdrElementFaceIndex() then
         // hands back an interior face. ComputeAndAssemblePotBdrFaceMatrix()
         // writes ONE element's E, G and H over that face's slot with
         // CopyMN, which assigns -- so on an interior face it destroys the
         // two-sided blocks the interior pass has already assembled, whatever
         // the integrator's own value. An identically-zero boundary
         // integrator was measured to move the recovered potential by 23%.
         // Every other boundary loop in this file and in
         // MixedSystemHybridization::ConstructC drops these through
         // GetBdrFaceTransformations() returning null; this one has to as well.
         if (!mesh->GetBdrFaceTransformations(f)) { continue; }

         hybridization->ComputeAndAssemblePotBdrFaceMatrix(f, elmat1, vdofs1);
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
         M_p->SpMat().AddSubMatrix(vdofs1, vdofs1, elmat1, skip_zeros);
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
      }
   }

   // Once, after BOTH passes. Either may have been a device kernel, and
   // everything downstream -- ComputeElementH(), the face loops, the boundary
   // flux pass -- reads E, G, H and D through raw pointers, which do not sync.
   // Owning nothing, as at the end of the flux mass group: the host passes
   // took what they wrote before writing it. E, G and H made readable, and D
   // left, its host readers syncing for themselves.
   hybridization->SyncLocalBlocksToHost(
      MixedSystemHybridization::LB_NONE,
      MixedSystemHybridization::LB_EVERY & ~MixedSystemHybridization::LB_FACE);
}

void MixedSystemForm::AllocBlockOp(bool nonconforming)
{
   if (nonconforming) { UpdateTOffsetsAndSize(); }

   bool noblock = false;
#ifdef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
   noblock = noblock || reduction;
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   noblock = noblock || hybridization;
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   if (!noblock)
   {
      block_op.reset(new BlockOperator(toffsets));
   }
}

void MixedSystemForm::AllocRHS()
{
   if (block_b) { return; }
   block_b.reset(new BlockVector(offsets));
   *block_b = 0.;
}

const Operator *MixedSystemForm::ConstructBT(const MixedBilinearForm *B_) const
{
   if (B_->HasSpMat())
   {
      opBt.Reset(Transpose(B_->SpMat()));
   }
   else
   {
      opBt.Reset(new TransposeOperator(B_));
   }
   return opBt.Ptr();
}

const Operator* MixedSystemForm::ConstructBT(const OperatorHandle &B_) const
{
   if (B_.Type() == Operator::Type::MFEM_SPARSEMAT)
   {
      opBt.Reset(Transpose(*B_.As<SparseMatrix>()));
   }
#ifdef MFEM_USE_MPI
   else if (B_.Type() == Operator::Type::Hypre_ParCSR)
   {
      opBt.Reset(B_.As<HypreParMatrix>()->Transpose());
   }
#endif //MFEM_USE_MPI
   else
   {
      opBt.Reset(new TransposeOperator(B_.Ptr()));
   }
   return opBt.Ptr();
}

namespace
{
/// The element's faces, by whatever they are called in this dimension.
void HDGReconElementFaces(Mesh &mesh, int z, Array<int> &faces)
{
   Array<int> oris;
   switch (mesh.Dimension())
   {
      case 1: mesh.GetElementVertices(z, faces); break;
      case 2: mesh.GetElementEdges(z, faces, oris); break;
      default: mesh.GetElementFaces(z, faces, oris); break;
   }
}

/// Storage index of a possibly signed vdof.
inline int HDGRawIndex(int v) { return (v >= 0) ? v : -1 - v; }
}

namespace
{
/** Every HDGDiffusionIntegrator of the potential constraint given @a s for
    the life of the object, and its own back after: ReconstructTangent()'s
    per-element route assembles a direction's A_tau(dtau) and T_tau dtau with
    the integrators' own code this way. Serial: the integrators are shared. */
class HDGStabSwap
{
   Array<HDGDiffusionIntegrator*> &difs;
   std::vector<const HDGStabilization*> old;
public:
   HDGStabSwap(Array<HDGDiffusionIntegrator*> &d, const HDGStabilization &s)
      : difs(d)
   {
      for (HDGDiffusionIntegrator *i : difs)
      {
         old.push_back(i->GetStabilization());
         i->SetStabilization(s);
      }
   }
   ~HDGStabSwap()
   {
      // In reverse, so an integrator listed twice ends with its own.
      for (int k = difs.Size() - 1; k >= 0; k--)
      {
         difs[k]->SetStabilization(*old[k]);
      }
   }
};

/// A direction's output on the state's space, given it if it has none.
void HDGTangentSpace(GridFunction *g, const GridFunction &state, int i)
{
   MFEM_VERIFY(g, "tangent direction " << i << " is missing an output");
   if (!g->FESpace())
   {
      g->SetSpace(const_cast<FiniteElementSpace*>(state.FESpace()));
   }
   MFEM_VERIFY(g->FESpace() == state.FESpace(), "tangent direction " << i
               << ": an output is not on the state's reconstructed space");
}
} // namespace

void MixedSystemForm::ReconstructTangent(const BlockVector &sol,
                                         const Vector &sol_r,
                                         GridFunction &ut, GridFunction &u,
                                         GridFunction &p, GridFunction &tr,
                                         std::vector<MixedSystemTangentDirection> &dirs) const
{
   MFEM_VERIFY(hybridization, "ReconstructTangent() needs a hybridization");
   // A frozen flux law's own tangent (K and g along dp and dq) is not
   // carried; nor is a nonlinear total flux law's.
   {
      const bool Mu_domain = M_u && M_u->GetDBFI()->Size();
      const bool Mnlu_domain = Mnl_u && Mnl_u->GetDNFI()->Size();
      MFEM_VERIFY(Mu_domain || Mnlu_domain, "ReconstructTangent() does not "
                  "take a frozen flux law: its tangent moves K and g too");
   }
   MFEM_VERIFY(TotalFluxLawIsAffine(), "ReconstructTangent() needs a total "
               "flux affine in the state; a HyperbolicFormIntegrator's is not");

   const int D = (int)dirs.size();
   bool any_dtau = false;
   for (int i = 0; i < D; i++)
   {
      MFEM_VERIFY(dirs[i].dsol && dirs[i].dsol_r,
                  "tangent direction " << i << " has no state direction");
      if (dirs[i].dtau)
      {
         MFEM_VERIFY(dirs[i].dtau->IsConstant(), "tangent direction " << i
                     << ": the dtau stabilization must say IsConstant()");
         any_dtau = true;
      }
   }
   Array<HDGDiffusionIntegrator*> difs;
   if (any_dtau)
   {
      bool others = false;
      hybridization->PotConstraintDiffusionIntegrators(difs, others);
      MFEM_VERIFY(!others && difs.Size(), "the tangent's dtau term needs a "
                  "potential constraint of HDGDiffusionIntegrators alone");
      for (HDGDiffusionIntegrator *d : difs)
      {
         MFEM_VERIFY(d->GetStabilization(), "the tangent's dtau term needs "
                     "every HDGDiffusionIntegrator of the potential "
                     "constraint to hold a stabilization");
      }
   }

   // ---- The total flux: the state's, then each direction's: the map at
   // the state's tau applied to the direction, plus T_tau[x0] dtau -- the
   // constraint's face vector at the state with dtau in tau's place, with
   // no flux (zero) and the identity law, since it is the response to a
   // face load alone.
   ReconstructTotalFlux(sol, sol_r, ut);
   BlockVector zp(offsets);
   GridFunction utB;
   if (any_dtau)
   {
      zp.GetBlock(0) = 0.0;
      zp.GetBlock(1) = sol.GetBlock(1);
      zp.SyncFromBlocks();
      utB.SetSpace(ut.FESpace());
   }
   for (int i = 0; i < D; i++)
   {
      HDGTangentSpace(dirs[i].dut, ut, i);
      ReconstructTotalFlux(*dirs[i].dsol, *dirs[i].dsol_r, *dirs[i].dut);
      if (!dirs[i].dtau) { continue; }
      HDGStabSwap swap(difs, *dirs[i].dtau);
      auto fx = [](ElementTransformation &, const Vector &q, const Vector &,
                   Vector &qt)
      {
         qt = q;
      };
      utB = 0.0;
      hybridization->ReconstructTotalFluxOn(zp, sol_r, fx, utB, nullptr,
                                            nullptr);
      *dirs[i].dut += utB;
   }

   // ---- The local problems: captured at the state (the matrices and
   // every element's own local solution), then replayed per direction.
   const int NE = fes_p->GetNE();
   Array<int> all(NE);
   for (int z = 0; z < NE; z++) { all[z] = z; }
   ReconFreeze fz;
   ReconstructFluxAndPotOn(sol, ut, u, p, tr, &all, &fz);
   fz.capture = false;
   for (int i = 0; i < D; i++)
   {
      HDGTangentSpace(dirs[i].du, u, i);
      HDGTangentSpace(dirs[i].dp, p, i);
      HDGTangentSpace(dirs[i].dtr, tr, i);
      fz.tangent = (dirs[i].dtau != nullptr);
      std::unique_ptr<HDGStabSwap> swap;
      if (fz.tangent) { swap.reset(new HDGStabSwap(difs, *dirs[i].dtau)); }
      ReconstructFluxAndPotOn(*dirs[i].dsol, *dirs[i].dut, *dirs[i].du,
                              *dirs[i].dp, *dirs[i].dtr, &all, &fz);
   }
}

bool MixedSystemForm::ReconstructTangentBatched(
   const BlockVector &sol, const Vector &sol_r, GridFunction &ut,
   GridFunction &u, GridFunction &p, GridFunction &tr,
   std::vector<MixedSystemTangentDirection> &dirs, const std::vector<Vector> &du_s,
   const std::vector<Vector> &duh_s, const std::vector<Vector> &dtau_s,
   const std::vector<Vector> &dtau_r) const
{
   if (!hybridization || !TotalFluxLawIsIdentity()) { return false; }
   {
      // A frozen flux law: declined here as ReconstructFluxAndPot() would.
      const bool Mu_domain = M_u && M_u->GetDBFI()->Size();
      const bool Mnlu_domain = Mnl_u && Mnl_u->GetDNFI()->Size();
      if (!Mu_domain && !Mnlu_domain) { return false; }
   }
   MakeTotalFluxSpace(ut);
   if (!hybridization->CanBatchReconstructTotalFluxLive(*ut.FESpace()))
   { return false; }
   const int D = (int)dirs.size();

   // ---- The total flux, the state's and each direction's, on the device.
   hybridization->ReconstructTotalFluxLiveBatched(sol.GetBlock(0), ut, nullptr,
                                                  nullptr, nullptr);
   for (int i = 0; i < D; i++)
   {
      HDGTangentSpace(dirs[i].dut, ut, i);
      hybridization->ReconstructTotalFluxLiveBatched(
         dirs[i].dsol->GetBlock(0), *dirs[i].dut, &du_s[i], &duh_s[i],
         &dtau_s[i]);
   }

   // ---- The local problems, every direction against one factorisation.
   ReconTangent tb;
   tb.dirs = &dirs;
   tb.dtau_r = &dtau_r;
   ReconstructFluxAndPotOn(sol, ut, u, p, tr, nullptr, nullptr, nullptr, &tb);
   return !tb.declined;
}

void MixedSystemForm::ReconstructElements(const BlockVector &sol,
                                          const Vector &sol_r,
                                          const Array<int> &elems, GridFunction &ut,
                                          GridFunction &u, GridFunction &p,
                                          GridFunction &tr) const
{
   MFEM_VERIFY(hybridization, "ReconstructElements() needs a hybridization");
   Mesh &mesh = *fes_u->GetMesh();
   Array<int> faces, all_faces;
   for (int z : elems)
   {
      HDGReconElementFaces(mesh, z, faces);
      all_faces.Append(faces);
   }
   all_faces.Sort();
   all_faces.Unique();
   ReconstructTotalFluxOn(sol, sol_r, ut, &all_faces, &elems);
   ReconstructFluxAndPotOn(sol, ut, u, p, tr, &elems, nullptr);
}

void MixedSystemForm::BuildReconstructionOperator(const BlockVector &sol,
                                                  const Vector &sol_r,
                                                  const Array<int> &elems,
                                                  GridFunction &ut, GridFunction &u,
                                                  GridFunction &p, GridFunction &tr,
                                                  MixedSystemReconstructionOperator &op) const
{
   MFEM_VERIFY(hybridization,
               "BuildReconstructionOperator() needs a hybridization");
   Mesh &mesh = *fes_u->GetMesh();
   const FiniteElementSpace &c_fes = *hybridization->ConstraintFESpace();
   const int NE = mesh.GetNE();
   const int NL = elems.Size();

   // The state, captured: every listed element's local matrix (and a frozen
   // law's offset) at (sol, sol_r), held for the probes below.
   ReconFreeze freeze;
   {
      Array<int> faces, all_faces;
      for (int z : elems)
      {
         HDGReconElementFaces(mesh, z, faces);
         all_faces.Append(faces);
      }
      all_faces.Sort();
      all_faces.Unique();
      freeze.capture = true;
      ReconstructTotalFluxOn(sol, sol_r, ut, &all_faces, &elems);
      ReconstructFluxAndPotOn(sol, ut, u, p, tr, &elems, &freeze);
      freeze.capture = false;
   }

   op.n_u = sol.GetBlock(0).Size();
   op.n_p = sol.GetBlock(1).Size();
   op.n_r = sol_r.Size();
   op.n_us = u.Size();
   op.n_ps = p.Size();
   const int n_u = op.n_u, n_p = op.n_p, n_us = op.n_us;

   // Working copies, perturbed one entry at a time and restored exactly.
   // BlockVector keeps a POINTER to its offsets, so they are named.
   Array<int> xs_offs(3);
   xs_offs[0] = 0;
   xs_offs[1] = n_u;
   xs_offs[2] = n_u + n_p;
   BlockVector xs(xs_offs);
   xs.GetBlock(0) = sol.GetBlock(0);
   xs.GetBlock(1) = sol.GetBlock(1);
   xs.SyncFromBlocks();
   Vector xr(sol_r);
   GridFunction ut_w(ut.FESpace()), us_w(u.FESpace()), ps_w(p.FESpace()),
                tr_w(tr.FESpace());
   ut_w = ut;
   us_w = 0.0;
   ps_w = 0.0;
   tr_w = 0.0;
   real_t *xu = xs.GetBlock(0).HostReadWrite();
   real_t *xp = xs.GetBlock(1).HostReadWrite();
   real_t *xt = xr.HostReadWrite();
   auto entry = [&](int k) -> real_t&
   {
      return (k < n_u) ? xu[k] : (k < n_u + n_p) ? xp[k - n_u]
      : xt[k - n_u - n_p];
   };

   op.elems = elems;
   op.in_offsets.SetSize(NL + 1);
   op.out_offsets.SetSize(NL + 1);
   op.R_offsets.SetSize(NL + 1);
   op.in_offsets[0] = op.out_offsets[0] = op.R_offsets[0] = 0;
   op.in_idx.DeleteAll();
   op.out_idx.DeleteAll();
   std::vector<real_t> R_all, c_all;

   Array<int> faces, vd, in, out, one(1);
   Vector y0, y, yd;
   for (int i = 0; i < NL; i++)
   {
      const int z = elems[i];
      one[0] = z;
      HDGReconElementFaces(mesh, z, faces);

      // What z's reconstruction reads: the flux and potential of z and of
      // every face neighbour (the total flux on a face is formed from both
      // sides), and the trace on z's faces.
      Array<int> patch;
      patch.Append(z);
      for (int f : faces)
      {
         int e1, e2;
         mesh.GetFaceElements(f, &e1, &e2);
         if (e1 >= 0 && e1 < NE && e1 != z) { patch.Append(e1); }
         if (e2 >= 0 && e2 < NE && e2 != z) { patch.Append(e2); }
      }
      in.SetSize(0);
      for (int e : patch)
      {
         fes_u->GetElementVDofs(e, vd);
         for (int v : vd) { in.Append(HDGRawIndex(v)); }
         fes_p->GetElementVDofs(e, vd);
         for (int v : vd) { in.Append(n_u + HDGRawIndex(v)); }
      }
      for (int f : faces)
      {
         c_fes.GetFaceVDofs(f, vd);
         for (int v : vd) { in.Append(n_u + n_p + HDGRawIndex(v)); }
      }
      in.Sort();
      in.Unique();
      out.SetSize(0);
      u.FESpace()->GetElementVDofs(z, vd);
      for (int v : vd) { out.Append(HDGRawIndex(v)); }
      p.FESpace()->GetElementVDofs(z, vd);
      for (int v : vd) { out.Append(n_us + HDGRawIndex(v)); }
      const int ni = in.Size(), no = out.Size();

      auto eval = [&](Vector &yv)
      {
         ReconstructTotalFluxOn(xs, xr, ut_w, &faces, &one);
         ReconstructFluxAndPotOn(xs, ut_w, us_w, ps_w, tr_w, &one, &freeze);
         const real_t *du = us_w.HostRead(), *dp = ps_w.HostRead();
         yv.SetSize(no);
         for (int r = 0; r < no; r++)
         {
            const int o = out[r];
            yv(r) = (o < n_us) ? du[o] : dp[o - n_us];
         }
         // The probes write through raw host pointers taken above; the
         // reconstruction reads the copies on the host, and nothing here
         // moved them.
      };

      eval(y0);
      DenseMatrix Ri(no, ni);
      for (int j = 0; j < ni; j++)
      {
         real_t &v = entry(in[j]);
         const real_t save = v;
         v = save + real_t(1.0);
         const real_t delta = v - save;
         eval(y);
         v = save;
         for (int r = 0; r < no; r++) { Ri(r, j) = (y(r) - y0(r)) / delta; }
      }

      // The map has to be affine for R_i to be it: one probe along a fixed
      // pseudo-random direction, against the prediction.
      {
         Vector dd(ni), save(ni);
         for (int j = 0; j < ni; j++)
         {
            real_t &v = entry(in[j]);
            save(j) = v;
            v = save(j) + real_t(std::sin(1.7 * j + 0.3));
            dd(j) = v - save(j);
         }
         eval(yd);
         for (int j = 0; j < ni; j++) { entry(in[j]) = save(j); }
         Vector pred(y0);
         Ri.AddMult(dd, pred);
         real_t err = 0.0, scale = 0.0;
         for (int r = 0; r < no; r++)
         {
            err = std::max(err, std::abs(yd(r) - pred(r)));
            scale = std::max(scale, std::abs(y0(r)) + std::abs(pred(r) - y0(r)));
         }
         const real_t tol = 1e4 * std::numeric_limits<real_t>::epsilon();
         MFEM_VERIFY(err <= tol * std::max(scale, real_t(1.0)),
                     "BuildReconstructionOperator(): element " << z
                     << "'s reconstruction is not affine in the state (a "
                     "probe along a random direction misses R x by " << err
                     << " of " << scale << "): the total flux or the local "
                     "load is nonlinear in it -- a HyperbolicFormIntegrator's "
                     "flux function, say. Only an affine reconstruction has "
                     "an operator to build.");
      }

      // The offset: y0 = R x0 + c.
      Vector x0(ni), ci(y0);
      for (int j = 0; j < ni; j++) { x0(j) = entry(in[j]); }
      Ri.AddMult_a(-1.0, x0, ci);

      op.in_idx.Append(in);
      op.out_idx.Append(out);
      op.in_offsets[i + 1] = op.in_offsets[i] + ni;
      op.out_offsets[i + 1] = op.out_offsets[i] + no;
      op.R_offsets[i + 1] = op.R_offsets[i] + no * ni;
      R_all.insert(R_all.end(), Ri.Data(), Ri.Data() + no * ni);
      c_all.insert(c_all.end(), ci.GetData(), ci.GetData() + no);
   }
   op.R.SetSize((int)R_all.size());
   std::copy(R_all.begin(), R_all.end(), op.R.HostWrite());
   op.c.SetSize((int)c_all.size());
   std::copy(c_all.begin(), c_all.end(), op.c.HostWrite());

   // MultTranspose()'s colouring: greedy in list order, no two elements of a
   // colour reading one input, so a colour's scatter has no collisions and
   // the colours, launched in turn, sum in a fixed order.
   {
      std::map<int, unsigned long long> used;
      Array<int> colour(NL);
      int ncol = 0;
      for (int i = 0; i < NL; i++)
      {
         unsigned long long busy = 0;
         for (int t = op.in_offsets[i]; t < op.in_offsets[i + 1]; t++)
         {
            auto it = used.find(op.in_idx[t]);
            if (it != used.end()) { busy |= it->second; }
         }
         int col = 0;
         while (col < 64 && ((busy >> col) & 1ULL)) { col++; }
         MFEM_VERIFY(col < 64, "more than 64 colours in the element list");
         colour[i] = col;
         ncol = std::max(ncol, col + 1);
         for (int t = op.in_offsets[i]; t < op.in_offsets[i + 1]; t++)
         {
            used[op.in_idx[t]] |= (1ULL << col);
         }
      }
      op.colour_offsets.SetSize(ncol + 1);
      op.colour_offsets = 0;
      for (int i = 0; i < NL; i++) { op.colour_offsets[colour[i] + 1]++; }
      op.colour_offsets.PartialSum();
      op.colour_order.SetSize(NL);
      Array<int> fill(op.colour_offsets);
      for (int i = 0; i < NL; i++) { op.colour_order[fill[colour[i]]++] = i; }
   }
}

void MixedSystemReconstructionOperator::GetElementMatrix(int i, DenseMatrix &Ri,
                                                         Vector &ci, Array<int> &in,
                                                         Array<int> &out) const
{
   // HostRead() pointers throughout: the kernels may have read these on the
   // device, and a raw [] after that faults under Device("debug").
   const int *io = in_offsets.HostRead(), *oo = out_offsets.HostRead();
   const int *ro = R_offsets.HostRead();
   const int *ii = in_idx.HostRead(), *oi = out_idx.HostRead();
   const int ni = io[i + 1] - io[i];
   const int no = oo[i + 1] - oo[i];
   const real_t *Rd = R.HostRead();
   Ri.SetSize(no, ni);
   std::copy(Rd + ro[i], Rd + ro[i] + no * ni, Ri.Data());
   ci.SetSize(no);
   const real_t *cd = c.HostRead();
   std::copy(cd + oo[i], cd + oo[i] + no, ci.GetData());
   in.SetSize(ni);
   out.SetSize(no);
   for (int t = 0; t < ni; t++) { in[t] = ii[io[i] + t]; }
   for (int t = 0; t < no; t++) { out[t] = oi[oo[i] + t]; }
}

/** y = R x + c over the listed elements, one thread per output entry; a free
    function, for the nvcc reason on TransposeBlocksScaled(). */
static void HDGReconOpMult(int NL, int n_u, int n_p, int n_us,
                           const Array<int> &in_off, const Array<int> &out_off,
                           const Array<int> &R_off, const Array<int> &in_idx,
                           const Array<int> &out_idx, const Vector &R,
                           const Vector &c, const Vector &xu, const Vector &xp,
                           const Vector &xr, Vector &us, Vector &ps)
{
   const int nout = out_off.HostRead()[NL];
   // The element of each output entry, for the flat thread index.
   Array<int> out_el(nout);
   {
      const int *oo = out_off.HostRead();
      for (int i = 0; i < NL; i++)
      {
         for (int t = oo[i]; t < oo[i + 1]; t++) { out_el[t] = i; }
      }
   }
   const int *d_io = in_off.Read(), *d_oo = out_off.Read();
   const int *d_ro = R_off.Read(), *d_in = in_idx.Read();
   const int *d_out = out_idx.Read(), *d_oe = out_el.Read();
   const real_t *d_R = R.Read(), *d_c = c.Read();
   const real_t *d_xu = xu.Read(), *d_xp = xp.Read(), *d_xr = xr.Read();
   real_t *d_us = us.ReadWrite(), *d_ps = ps.ReadWrite();
   const int nu = n_u, np = n_p, nus = n_us;
   mfem::forall(nout, [=] MFEM_HOST_DEVICE (int t)
   {
      const int i = d_oe[t];
      const int r = t - d_oo[i];
      const int no = d_oo[i + 1] - d_oo[i];
      const int i0 = d_io[i], ni = d_io[i + 1] - i0;
      const real_t *Ri = d_R + d_ro[i];
      real_t y = d_c[t];
      for (int j = 0; j < ni; j++)
      {
         const int k = d_in[i0 + j];
         const real_t xk = (k < nu) ? d_xu[k] : (k < nu + np) ? d_xp[k - nu]
                           : d_xr[k - nu - np];
         y += Ri[r + no * j] * xk;
      }
      const int o = d_out[t];
      if (o < nus) { d_us[o] = y; }
      else { d_ps[o - nus] = y; }
   });
}

/** g += R^T w over the elements of one colour, one thread per input entry;
    within a colour no two elements share an input, so the += is exclusive. */
static void HDGReconOpMultTransposeColour(int nt, const Array<int> &tlist,
                                          int t0, int n_u, int n_p, int n_us,
                                          const Array<int> &in_el,
                                          const Array<int> &in_off,
                                          const Array<int> &out_off,
                                          const Array<int> &R_off,
                                          const Array<int> &in_idx,
                                          const Array<int> &out_idx,
                                          const Vector &R, const Vector &wu,
                                          const Vector &wp, Vector &gu,
                                          Vector &gp, Vector &gr)
{
   const int *d_tl = tlist.Read(), *d_ie = in_el.Read();
   const int *d_io = in_off.Read(), *d_oo = out_off.Read();
   const int *d_ro = R_off.Read(), *d_in = in_idx.Read(), *d_out = out_idx.Read();
   const real_t *d_R = R.Read(), *d_wu = wu.Read(), *d_wp = wp.Read();
   real_t *d_gu = gu.ReadWrite(), *d_gp = gp.ReadWrite(), *d_gr = gr.ReadWrite();
   const int nu = n_u, np = n_p, nus = n_us, base = t0;
   mfem::forall(nt, [=] MFEM_HOST_DEVICE (int s)
   {
      const int t = d_tl[base + s];
      const int i = d_ie[t];
      const int j = t - d_io[i];
      const int o0 = d_oo[i], no = d_oo[i + 1] - o0;
      const real_t *Ri = d_R + d_ro[i];
      real_t g = 0.0;
      for (int r = 0; r < no; r++)
      {
         const int o = d_out[o0 + r];
         const real_t w = (o < nus) ? d_wu[o] : d_wp[o - nus];
         g += Ri[r + no * j] * w;
      }
      const int k = d_in[t];
      if (k < nu) { d_gu[k] += g; }
      else if (k < nu + np) { d_gp[k - nu] += g; }
      else { d_gr[k - nu - np] += g; }
   });
}

void MixedSystemReconstructionOperator::Mult(const BlockVector &sol,
                                             const Vector &sol_r, Vector &us,
                                             Vector &ps) const
{
   MFEM_VERIFY(sol.GetBlock(0).Size() == n_u && sol.GetBlock(1).Size() == n_p
               && sol_r.Size() == n_r && us.Size() == n_us && ps.Size() == n_ps,
               "MixedSystemReconstructionOperator::Mult(): sizes differ from the "
               "state it was built at");
   sol.SyncToBlocks();
   HDGReconOpMult(elems.Size(), n_u, n_p, n_us, in_offsets, out_offsets,
                  R_offsets, in_idx, out_idx, R, c, sol.GetBlock(0),
                  sol.GetBlock(1), sol_r, us, ps);
}

void MixedSystemReconstructionOperator::MultTranspose(const Vector &w_us,
                                                      const Vector &w_ps,
                                                      BlockVector &g_sol,
                                                      Vector &g_r) const
{
   MFEM_VERIFY(w_us.Size() == n_us && w_ps.Size() == n_ps
               && g_sol.GetBlock(0).Size() == n_u
               && g_sol.GetBlock(1).Size() == n_p && g_r.Size() == n_r,
               "MixedSystemReconstructionOperator::MultTranspose(): sizes differ "
               "from the state it was built at");
   const int NL = elems.Size();
   Vector &gu = g_sol.GetBlock(0), &gp = g_sol.GetBlock(1);
   gu.UseDevice(true);
   gp.UseDevice(true);
   g_r.UseDevice(true);
   gu = 0.0;
   gp = 0.0;
   g_r = 0.0;
   // The input entries colour by colour, and the element of each. Through
   // HostRead() pointers: Mult()'s kernel may have read these on the device,
   // and a raw [] after that faults under Device("debug").
   const int *io = in_offsets.HostRead();
   const int *co = colour_offsets.HostRead(), *cord = colour_order.HostRead();
   Array<int> tlist(io[NL]), in_el(io[NL]), toffs(1);
   toffs[0] = 0;
   {
      int n = 0;
      for (int col = 0; col + 1 < colour_offsets.Size(); col++)
      {
         for (int q = co[col]; q < co[col + 1]; q++)
         {
            const int i = cord[q];
            for (int t = io[i]; t < io[i + 1]; t++)
            {
               tlist[n++] = t;
               in_el[t] = i;
            }
         }
         toffs.Append(n);
      }
   }
   for (int col = 0; col + 1 < toffs.Size(); col++)
   {
      const int nt = toffs[col + 1] - toffs[col];
      if (nt == 0) { continue; }
      HDGReconOpMultTransposeColour(nt, tlist, toffs[col], n_u, n_p, n_us,
                                    in_el, in_offsets, out_offsets, R_offsets,
                                    in_idx, out_idx, R, w_us, w_ps, gu, gp,
                                    g_r);
   }
   g_sol.SyncFromBlocks();
}

} // namespace mfem
