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

#include "../../config/config.hpp"

#ifdef MFEM_USE_MPI

#include "pmixed_system_form.hpp"

namespace mfem
{
ParMixedSystemForm::ParMixedSystemForm(ParFiniteElementSpace *fes_u_,
                                       ParFiniteElementSpace *fes_p_, bool bsym_)
   : MixedSystemForm(fes_u_, fes_p_, bsym_), pfes_u(*fes_u_), pfes_p(*fes_p_)
{
   UpdateTOffsets();
}

void ParMixedSystemForm::UpdateTOffsets()
{
   if (!toffsets.OwnsData()) { toffsets.DeleteAll(); }
   toffsets.SetSize(3);
   toffsets[0] = 0;
   toffsets[1] = pfes_u.GetTrueVSize();
   toffsets[2] = pfes_p.GetTrueVSize();
   toffsets.PartialSum();
}

BilinearForm *ParMixedSystemForm::GetFluxMassForm()
{
   if (!pM_u)
   {
      M_u.reset(pM_u = new ParBilinearForm(&pfes_u));
      pM_u->SetAssemblyLevel(assembly);
   }
   return pM_u;
}

BilinearForm *ParMixedSystemForm::GetPotentialMassForm()
{
   if (!pM_p)
   {
      M_p.reset(pM_p = new ParBilinearForm(&pfes_p));
      pM_p->SetAssemblyLevel(assembly);
   }
   return pM_p;
}

NonlinearForm *ParMixedSystemForm::GetFluxMassNonlinearForm()
{
   if (!pMnl_u) { Mnl_u.reset(pMnl_u = new ParNonlinearForm(&pfes_u)); }
   return pMnl_u;
}

NonlinearForm *ParMixedSystemForm::GetPotentialMassNonlinearForm()
{
   if (!pMnl_p) { Mnl_p.reset(pMnl_p = new ParNonlinearForm(&pfes_p)); }
   return pMnl_p;
}

MixedBilinearForm *ParMixedSystemForm::GetFluxDivForm()
{
   if (!pB)
   {
      B.reset(pB = new ParMixedBilinearForm(&pfes_u, &pfes_p));
      pB->SetAssemblyLevel(assembly);
   }
   return pB;
}

ParBlockNonlinearForm *ParMixedSystemForm::GetParBlockNonlinearForm()
{
   if (!pMnl)
   {
      Array<ParFiniteElementSpace*> fes({&pfes_u, &pfes_p});
      Mnl.reset(pMnl = new ParBlockNonlinearForm(fes));
   }
   return pMnl;
}

LinearForm *ParMixedSystemForm::GetFluxRHS()
{
   if (!pb_u)
   {
      AllocRHS();
      pb_u = new ParLinearForm();
      pb_u->MakeRef(&pfes_u, block_b->GetBlock(0), 0);
      b_u.reset(pb_u);
   }
   return pb_u;
}

LinearForm *ParMixedSystemForm::GetPotentialRHS()
{
   if (!pb_p)
   {
      AllocRHS();
      pb_p = new ParLinearForm();
      pb_p->MakeRef(&pfes_p, block_b->GetBlock(1), 0);
      b_p.reset(pb_p);
   }
   return pb_p;
}

void ParMixedSystemForm::Assemble(int skip_zeros)
{
   if (pB || pM_p || pMnl_p)
   {
      pfes_u.ExchangeFaceNbrData();
      pfes_p.ExchangeFaceNbrData();
   }

   if (pM_u)
   {
      if (hybridization)
      {
         DenseMatrix elmat;
         // Host code writing the local blocks through raw pointers, which
         // MixedSystemHybridization::ZeroBlocksOnDevice() may have zeroed on the
         // device: taken first, as in MixedSystemForm::Assemble().
         hybridization->TakeLocalBlocksToHost(MixedSystemHybridization::LB_FLUX |
                                              MixedSystemHybridization::LB_ELIM);

         // Element-wise integration
         for (int i = 0; i < fes_u -> GetNE(); i++)
         {
            pM_u->ComputeElementMatrix(i, elmat);
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
            pM_u->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
            hybridization->AssembleFluxMassMatrix(i, elmat);
         }
      }
      else if (reduction)
      {
         DenseMatrix elmat;

         // Element-wise integration
         for (int i = 0; i < fes_u -> GetNE(); i++)
         {
            pM_u->ComputeElementMatrix(i, elmat);
#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            pM_u->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            reduction->AssembleFluxMassMatrix(i, elmat);
         }
      }
      else
      {
         pM_u->Assemble(skip_zeros);
      }
   }
   else if (Mnl_u)
   {
      Mnl_u->Setup();
   }

   if (pB)
   {
      if (hybridization)
      {
         DenseMatrix elmat;
         // Taken first; see the flux mass.
         hybridization->TakeLocalBlocksToHost(MixedSystemHybridization::LB_DIV);

         // Element-wise integration
         for (int i = 0; i < fes_u -> GetNE(); i++)
         {
            pB->ComputeElementMatrix(i, elmat);
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
            pB->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
            hybridization->AssembleDivMatrix(i, elmat);
         }
      }
      else if (reduction)
      {
         DenseMatrix elmat;

         // Element-wise integration
         for (int i = 0; i < fes_u -> GetNE(); i++)
         {
            pB->ComputeElementMatrix(i, elmat);
#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            pB->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            reduction->AssembleDivMatrix(i, elmat);
         }

         AssembleDivLDGFaces(skip_zeros);
         AssembleDivLDGSharedFaces(skip_zeros);
      }
      else
      {
         pB->Assemble(skip_zeros);
      }
   }

   if (pM_p)
   {
      if (hybridization)
      {
         DenseMatrix elmat;
         // Taken first; see the flux mass.
         hybridization->TakeLocalBlocksToHost(MixedSystemHybridization::LB_POT);

         // Element-wise integration
         for (int i = 0; i < fes_p -> GetNE(); i++)
         {
            pM_p->ComputeElementMatrix(i, elmat);
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
            pM_p->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
            hybridization->AssemblePotMassMatrix(i, elmat);
         }

         AssemblePotHDGFaces(skip_zeros);
         AssemblePotHDGSharedFaces(skip_zeros);
      }
      else if (reduction)
      {
         DenseMatrix elmat;

         // Element-wise integration
         for (int i = 0; i < fes_p -> GetNE(); i++)
         {
            pM_p->ComputeElementMatrix(i, elmat);
#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            pM_p->AssembleElementMatrix(i, elmat, skip_zeros);
#endif //!MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
            reduction->AssemblePotMassMatrix(i, elmat);
         }

         AssemblePotLDGFaces(skip_zeros);
         AssemblePotLDGSharedFaces(skip_zeros);
      }
      else
      {
         pM_p->Assemble(skip_zeros);
      }
   }
   else if (Mnl_p)
   {
      Mnl_p->Setup();

      /* The serial branch's exact twin, and it was missed once. Fixing
         MixedSystemForm::Assemble() alone leaves the parallel path assembling no
         constraint at all: the trace system is then singular, and where the
         serial run fails loudly with beta = -nan out of GMRES, the parallel
         one merely grinds -- `pconvdiff -nx 10 -ny 10 -p 1 -o 2 -dg -hb -nl
         -nld` sat at 95% CPU for 23 minutes on a 10x10 mesh. A hang is the
         same defect wearing a slower face. */
      if (hybridization && hybridization->GetPotConstraintIntegrator())
      {
         AssemblePotHDGFaces(skip_zeros);
         AssemblePotHDGSharedFaces(skip_zeros);
      }
   }

   if (pb_u)
   {
      pb_u->Assemble();
      pb_u->SyncAliasMemory(*block_b);
   }

   if (pb_p)
   {
      pb_p->Assemble();
      pb_p->SyncAliasMemory(*block_b);
   }
}

void ParMixedSystemForm::Finalize(int skip_zeros)
{
   AllocBlockOp();

   if (block_op)
   {
      if (M_u)
      {
         M_u->Finalize(skip_zeros);
      }

      if (M_p)
      {
         M_p->Finalize(skip_zeros);
      }

      if (B)
      {
         B->Finalize(skip_zeros);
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

void ParMixedSystemForm::FormLinearSystem(
   const Array<int> &ess_flux_tdof_list, BlockVector &x, BlockVector &b,
   OperatorHandle &A, Vector &X_, Vector &B_, int copy_interior)
{
   if (assembly != AssemblyLevel::LEGACY)
   {
      AllocBlockOp();

      X_.SetSize(toffsets.Last());
      B_.SetSize(toffsets.Last());

      BlockVector X_b(X_, toffsets), B_b(B_, toffsets);

      Array<int> ess_pot_tdof_list;//empty for discontinuous potentials

      // flux
      if (pM_u)
      {
         pM_u->FormLinearSystem(ess_flux_tdof_list, x.GetBlock(0), b.GetBlock(0), opM_u,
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

         const Operator *P = pfes_u.GetProlongationMatrix();
         P->MultTranspose(b.GetBlock(0), B_b.GetBlock(0));
         const Operator *R = pfes_u.GetRestrictionOperator();
         R->Mult(x.GetBlock(0), X_b.GetBlock(0));

         if (!copy_interior)
         {
            X_b.GetBlock(0).SetSubVectorComplement(ess_flux_tdof_list, 0.0);
         }
      }

      // potential
      if (pM_p)
      {
         Operator *oper_M;
         pM_p->FormSystemOperator(ess_pot_tdof_list, oper_M);
         opM_p.Reset(oper_M);
         block_op->SetDiagonalBlock(1, opM_p.Ptr(), (bsym)?(-1.):(+1.));
      }
      else if (Mnl_p)
      {
         block_op->SetDiagonalBlock(1, Mnl_p.get(), (bsym)?(-1.):(+1.));
      }

      B_b.GetBlock(1) = b.GetBlock(1);

      if (copy_interior)
      {
         X_b.GetBlock(1) = x.GetBlock(1);
      }
      else
      {
         X_b.GetBlock(1) = 0.;
      }

      // divergence
      if (pB)
      {
         Vector bp(fes_p->GetVSize()), Bp;
         bp = 0.;

         pB->FormRectangularLinearSystem(ess_flux_tdof_list, ess_pot_tdof_list,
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

      A.Reset(new ParOperator(*this));

      return;
   }

   // Finish the matrix assembly and perform BC elimination, storing the
   // eliminated part of the matrix.
   FormSystemMatrix(ess_flux_tdof_list, A);

   // Transform the system and perform the elimination in B, based on the
   // essential BC values from x. Restrict the BC part of x in X, and set the
   // non-BC part to zero. Since there is no good initial guess for the Lagrange
   // multipliers, set X = 0.0 for hybridization.
   if (reduction || hybridization)
   {
      // Reduction to the single equation system
      BlockVector true_X(toffsets), true_B(toffsets);

      const Operator &P = *pfes_u.GetProlongationMatrix();
      const Operator &R = *pfes_u.GetRestrictionOperator();
      P.MultTranspose(b.GetBlock(0), true_B.GetBlock(0));
      R.Mult(x.GetBlock(0), true_X.GetBlock(0));

      true_B.GetBlock(1) = b.GetBlock(1);
      true_X.GetBlock(1) = x.GetBlock(1);

      ParallelEliminateTDofsInRHS(ess_flux_tdof_list, true_X, true_B);

      R.MultTranspose(true_B.GetBlock(0), b.GetBlock(0));
      b.GetBlock(1) = true_B.GetBlock(1);

      if (hybridization)
      {
         hybridization->ReduceRHS(true_B, B_);
      }
      else
      {
         reduction->ReduceRHS(true_B, B_);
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
      X_.SetSize(toffsets.Last());
      B_.SetSize(toffsets.Last());
      BlockVector block_X(X_, toffsets), block_B(B_, toffsets);

      // Variational restriction with P
      const Operator &P = *pfes_u.GetProlongationMatrix();
      const Operator &R = *pfes_u.GetRestrictionOperator();
      P.MultTranspose(b.GetBlock(0), block_B.GetBlock(0));
      R.Mult(x.GetBlock(0), block_X.GetBlock(0));

      block_B.GetBlock(1) = b.GetBlock(1);
      block_X.GetBlock(1) = x.GetBlock(1);

      ParallelEliminateTDofsInRHS(ess_flux_tdof_list, block_X, block_B);
      if (!copy_interior)
      {
         block_X.GetBlock(0).SetSubVectorComplement(ess_flux_tdof_list, 0.0);
         block_X.GetBlock(1) = 0.;
      }
   }
}

void ParMixedSystemForm::FormLinearSystem(const Array<int> &ess_flux_tdof_list,
                                          BlockVector &x, OperatorHandle &A, Vector &X_, Vector &B_, int copy_interior)
{
   AllocRHS();

   FormLinearSystem(ess_flux_tdof_list, x, *block_b, A, X_, B_, copy_interior);
}

void ParMixedSystemForm::FormSystemMatrix(const Array<int> &ess_flux_tdof_list,
                                          OperatorHandle &A)
{
   AllocBlockOp();

   if (block_op)
   {
      Array<int> ess_pot_tdof_list;//empty for discontinuous potentials

      if (pM_u)
      {
         pM_u->FormSystemMatrix(ess_flux_tdof_list, opM_u);
         block_op->SetDiagonalBlock(0, opM_u.Ptr());
      }
      else if (Mnl_u)
      {
         pMnl_u->SetEssentialTrueDofs(ess_flux_tdof_list);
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
         pMnl->SetEssentialTrueDofs(ess_tdof_lists, rhss);
      }

      if (pM_p)
      {
         pM_p->FormSystemMatrix(ess_pot_tdof_list, opM_p);
         block_op->SetDiagonalBlock(1, opM_p.Ptr(), (bsym)?(-1.):(+1.));
      }
      else if (Mnl_p)
      {
         block_op->SetDiagonalBlock(1, Mnl_p.get(), (bsym)?(-1.):(+1.));
      }

      if (pB)
      {
         pB->FormRectangularSystemMatrix(ess_flux_tdof_list, ess_pot_tdof_list, opB);

         ConstructBT(opB);

         block_op->SetBlock(0, 1, opBt.Ptr(), (bsym)?(-1.):(+1.));
         block_op->SetBlock(1, 0, opB.Ptr(), (bsym)?(-1.):(+1.));
      }

   }

   if (hybridization)
   {
      hybridization->Finalize();
      hybridization->GetParallelOperator(A);
   }
   else if (reduction)
   {
      reduction->Finalize();
      if (!Mnl_u && !Mnl_p && !Mnl)
      {
         reduction->GetParallelMatrix(A);
      }
      else
      {
         MFEM_ABORT("Not implemented");
         //A.Reset(reduction, false);
      }
   }
   else
   {
      A.Reset(new ParOperator(*this));
   }
}

void ParMixedSystemForm::RecoverFEMSolution(const Vector &X_,
                                            const BlockVector &b,
                                            BlockVector &x)
{
   if (reduction || hybridization)
   {
      // Primal unknowns recovery
      BlockVector true_X(toffsets), true_B(toffsets);

      const Operator &P = *pfes_u.GetProlongationMatrix();
      const Operator &R = *pfes_u.GetRestrictionOperator();
      P.MultTranspose(b.GetBlock(0), true_B.GetBlock(0));
      R.Mult(x.GetBlock(0), true_X.GetBlock(0));

      true_B.GetBlock(1) = b.GetBlock(1);
      true_X.GetBlock(1) = x.GetBlock(1);

      if (hybridization)
      {
         hybridization->ComputeSolution(true_B, X_, true_X);
      }
      else if (reduction)
      {
         reduction->ComputeSolution(true_B, X_, true_X);
      }

      P.Mult(true_X.GetBlock(0), x.GetBlock(0));
      x.GetBlock(1) = true_X.GetBlock(1);
   }
   else
   {
      BlockVector X(const_cast<Vector&>(X_), toffsets);
      if (pM_u)
      {
         pM_u->RecoverFEMSolution(X.GetBlock(0), b.GetBlock(0), x.GetBlock(0));
      }
      else
      {
         // Apply conforming prolongation
         const Operator &P = *pfes_u.GetProlongationMatrix();
         P.Mult(X.GetBlock(0), x.GetBlock(0));
      }

      if (pM_p)
      {
         pM_p->RecoverFEMSolution(X.GetBlock(1), b.GetBlock(1), x.GetBlock(1));
      }
      else
      {
         x.GetBlock(1) = X.GetBlock(1);
      }
   }
}

void ParMixedSystemForm::RecoverFEMSolution(const Vector &X, BlockVector &x)
{
   MFEM_ASSERT(block_b, "RHS does not exist");

   RecoverFEMSolution(X, *block_b, x);
}

void ParMixedSystemForm::ParallelEliminateTDofsInRHS(const Array<int>
                                                     &tdofs_flux,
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
   if (pB)
   {
      if (bsym)
      {
         //In the case of the symmetrized system, the sign is opposite!
         Vector b_(fes_p->GetVSize());
         b_ = 0.;
         pB->ParallelEliminateTrialTDofsInRHS(tdofs_flux, x.GetBlock(0), b_);
         b.GetBlock(1) -= b_;
      }
      else
      {
         pB->ParallelEliminateTrialTDofsInRHS(tdofs_flux, x.GetBlock(0), b.GetBlock(1));
      }
   }
   if (pM_u)
   {
      pM_u->ParallelEliminateTDofsInRHS(tdofs_flux, x.GetBlock(0), b.GetBlock(0));
   }
   else if (pMnl_u || pMnl)
   {
      b.GetBlock(0).SetSubVector(tdofs_flux, 0.);
   }
}

void ParMixedSystemForm::Mult(const Vector &x, Vector &y) const
{
   NonblockMult(x, y);
}

void ParMixedSystemForm::ParOperator::Mult(const Vector &x, Vector &y) const
{
   mixed_system.block_op->Mult(x, y);
   if (mixed_system.pMnl)
   {
      if (mixed_system.bsym)
      {
         BlockVector ynl(mixed_system.toffsets);
         mixed_system.pMnl->Mult(x, ynl);
         ynl.GetBlock(1).Neg();
         y += ynl;
      }
      else
      {
         mixed_system.pMnl->AddMult(x, y);
      }
   }
}

Operator &ParMixedSystemForm::ParOperator::GetGradient(const Vector &x) const
{
   const BlockVector bx(const_cast<Vector&>(x), mixed_system.toffsets);

   if (!mixed_system.Mnl && !mixed_system.Mnl_u && !mixed_system.Mnl_p) { return *mixed_system.block_op; }

   if (mixed_system.Mnl_u || mixed_system.Mnl_p)
   {
      if (!block_grad)
      {
         block_grad.reset(new BlockOperator(mixed_system.toffsets));
      }

      if (mixed_system.opM_u.Ptr())
      {
         block_grad->SetDiagonalBlock(0, mixed_system.opM_u.Ptr());
      }
      else if (mixed_system.pM_u)
      {
         block_grad->SetDiagonalBlock(0,
                                      mixed_system.pM_u->ParallelAssembleInternalMatrix());
      }
      else if (mixed_system.pMnl_u)
      {
         block_grad->SetDiagonalBlock(0,
                                      &mixed_system.pMnl_u->GetGradient(bx.GetBlock(0)));
      }

      if (mixed_system.opM_p.Ptr())
      {
         block_grad->SetDiagonalBlock(1, mixed_system.opM_p.Ptr(),
                                      (mixed_system.bsym)?(-1.):(+1.));
      }
      else if (mixed_system.pM_p)
      {
         block_grad->SetDiagonalBlock(1,
                                      mixed_system.pM_p->ParallelAssembleInternalMatrix(),
                                      (mixed_system.bsym)?(-1.):(+1.));
      }
      else if (mixed_system.pMnl_p)
      {
         block_grad->SetDiagonalBlock(1,
                                      &mixed_system.pMnl_p->GetGradient(bx.GetBlock(1)),
                                      (mixed_system.bsym)?(-1.):(+1.));
      }

      if (mixed_system.pB)
      {
         if (!mixed_system.opB.Ptr() || !mixed_system.opBt.Ptr())
         {
            HypreParMatrix *hB = mixed_system.pB->ParallelAssembleInternalMatrix();
            mixed_system.opB.Reset(hB, false);
            mixed_system.ConstructBT(mixed_system.opB);
         }
         block_grad->SetBlock(0, 1, mixed_system.opBt.Ptr(),
                              (mixed_system.bsym)?(-1.):(+1.));
         block_grad->SetBlock(1, 0, mixed_system.opB.Ptr(),
                              (mixed_system.bsym)?(-1.):(+1.));
      }

      if (!mixed_system.Mnl) { return *block_grad; }
   }

   opG.Reset(new ParGradient(*this, x));
   return *opG.Ptr();
}

void ParMixedSystemForm::ParGradient::Mult(const Vector &x, Vector &y) const
{
   if (block_grad)
   {
      block_grad->Mult(x, y);
      return;
   }

   if (p.block_grad)
   {
      p.block_grad->Mult(x, y);
   }
   else
   {
      p.mixed_system.block_op->Mult(x, y);
   }

   if (p.mixed_system.bsym)
   {
      BlockVector ynl(p.mixed_system.toffsets);
      G.Mult(x, ynl);
      ynl.GetBlock(1).Neg();
      y += ynl;
   }
   else
   {
      G.AddMult(x, y);
   }
}

const BlockOperator& ParMixedSystemForm::ParGradient::BlockMatrices() const
{
   if (block_grad) { return *block_grad.get(); }

   block_grad.reset(new BlockOperator(p.mixed_system.toffsets));

   const BlockOperator *bop = (p.block_grad)?(p.block_grad.get()):
                              (p.mixed_system.block_op.get());
   const BlockOperator *bgrad = static_cast<const BlockOperator*>(&G);

   for (int i = 0; i < 2; i++)
      for (int j = 0; j < 2; j++)
      {
         //off-diagonals of bgrad are expected to be zero
         if (i == j && !bop->IsZeroBlock(i,j) && !bgrad->IsZeroBlock(i,j))
         {
            const HypreParMatrix *hop = dynamic_cast<const HypreParMatrix*>(
                                           &(bop->GetBlock(i,j)));
            const HypreParMatrix *hgrad = dynamic_cast<const HypreParMatrix*>(
                                             &(bgrad->GetBlock(i,j)));

            MFEM_ASSERT(hop && hgrad, "Not a HypreParMatrix!");

            hmats[i][j].reset(ParAdd(hop, hgrad));
            block_grad->SetBlock(i, j, hmats[i][j].get(), bop->GetBlockCoef(i,j));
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
               c = (i != 0 && p.mixed_system.bsym)?(-1):(+1.);
            }
            // transpose operator is passed as is
            MFEM_ASSERT((i == 0 && j == 1) ||
                        dynamic_cast<const HypreParMatrix*>(op), "Not a HypreParMatrix!");
            block_grad->SetBlock(i, j, const_cast<Operator*>(op), c);
         }
      }

   return *block_grad;
}

void ParMixedSystemForm::Update()
{
   MixedSystemForm::Update();
   UpdateTOffsets();
}

void ParMixedSystemForm::AllocBlockOp()
{
   bool noblock = false;
#ifdef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
   noblock = noblock || reduction || hybridization;
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS

   if (!noblock)
   {
      block_op.reset(new BlockOperator(toffsets));
   }
}

void ParMixedSystemForm::AssembleDivLDGSharedFaces(int skip_zeros)
{
   ParMesh *pmesh = pfes_p.GetParMesh();
   const int NE = pmesh->GetNE();
   FaceElementTransformations *tr;
#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
   MFEM_ABORT("Not supported");
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS

   auto &interior_face_integs = *B->GetFBFI();

   if (interior_face_integs.Size())
   {
      DenseMatrix elmat, elem_mat;

      const int nsfaces = pmesh->GetNSharedFaces();
      for (int sf = 0; sf < nsfaces; sf++)
      {
         tr = pmesh->GetSharedFaceTransformations(sf);

         const FiniteElement *trial_fe1 = pfes_u.GetFE(tr->Elem1No);
         const FiniteElement *trial_fe2 = pfes_u.GetFaceNbrFE(tr->Elem2No - NE);
         const FiniteElement *test_fe1 = pfes_p.GetFE(tr->Elem1No);
         const FiniteElement *test_fe2 = pfes_p.GetFaceNbrFE(tr->Elem2No - NE);

         interior_face_integs[0]->AssembleFaceMatrix(*trial_fe1, *test_fe1, *trial_fe2,
                                                     *test_fe2, *tr, elmat);
         for (int i = 1; i < interior_face_integs.Size(); i++)
         {
            interior_face_integs[i]->AssembleFaceMatrix(*trial_fe1, *test_fe1, *trial_fe2,
                                                        *test_fe2, *tr, elem_mat);
            elmat += elem_mat;
         }

         reduction->AssembleDivSharedFaceMatrix(sf, elmat);
      }
   }
}

void ParMixedSystemForm::AssemblePotLDGSharedFaces(int skip_zeros)
{
   ParMesh *pmesh = pfes_p.GetParMesh();
   const int NE = pmesh->GetNE();
   FaceElementTransformations *tr;
#ifndef MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS
   MFEM_ABORT("Not supported");
#endif //MFEM_MIXED_SYSTEM_REDUCTION_ELIM_BCS

   auto &interior_face_integs = *M_p->GetFBFI();

   if (interior_face_integs.Size())
   {
      DenseMatrix elmat, elem_mat;

      const int nsfaces = pmesh->GetNSharedFaces();
      for (int sf = 0; sf < nsfaces; sf++)
      {
         tr = pmesh->GetSharedFaceTransformations(sf);

         const FiniteElement *fe1 = pfes_p.GetFE(tr->Elem1No);
         const FiniteElement *fe2 = pfes_p.GetFaceNbrFE(tr->Elem2No - NE);

         interior_face_integs[0]->AssembleFaceMatrix(*fe1, *fe2, *tr, elmat);
         for (int i = 1; i < interior_face_integs.Size(); i++)
         {
            interior_face_integs[i]->AssembleFaceMatrix(*fe1, *fe2, *tr, elem_mat);
            elmat += elem_mat;
         }

         reduction->AssemblePotSharedFaceMatrix(sf, elmat);
      }
   }
}

void ParMixedSystemForm::AssemblePotHDGSharedFaces(int skip_zeros)
{
   ParMesh *pmesh = pfes_p.GetParMesh();
   DenseMatrix elmat1, elmat2;
   Array<int> vdofs1, vdofs2;
#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   MFEM_ABORT("Not supported");
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   // The batched shared-face pass replaces the whole loop below, and it
   // builds its own list from the same GetSharedFace() enumeration. It
   // refuses far more often than it accepts -- see
   // MixedSystemHybridization::CanBatchPotSharedFaceAssembly() -- and it syncs the
   // local blocks itself, this being the last pass of the assembly rather
   // than one of two.
   if (hybridization->GetPotConstraintIntegrator() &&
       !hybridization->AssemblePotSharedFaceMatricesBatched())
   {
      // E, G, H and D, taken first; see MixedSystemForm::AssemblePotHDGFaces().
      hybridization->TakeLocalBlocksToHost(MixedSystemHybridization::LB_FACE |
                                           MixedSystemHybridization::LB_POT);
      int nsfaces = pmesh->GetNSharedFaces();
      for (int i = 0; i < nsfaces; i++)
      {
         const int f = pmesh->GetSharedFace(i);
         hybridization->ComputeAndAssemblePotFaceMatrix(f, elmat1, elmat2, vdofs1,
                                                        vdofs2, skip_zeros);
      }
   }
}
}

#endif // MFEM_USE_MPI
