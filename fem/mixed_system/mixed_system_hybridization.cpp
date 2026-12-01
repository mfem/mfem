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
#include <limits>

#include "../../mesh/segment.hpp"
#include "../../mesh/triangle.hpp"
#include "../../mesh/quadrilateral.hpp"

namespace mfem
{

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
}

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

void MixedSystemHybridization::SetConstraintIntegrators(
   BilinearFormIntegrator *c_flux_integ, BilinearFormIntegrator *c_pot_integ)
{
   MFEM_VERIFY(!m_nlfi_p, "Linear constraint cannot work with a non-linear mass");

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
   MFEM_VERIFY(!c_bfi_p, "Non-linear mass cannot work with a linear constraint");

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

   // count the number of dofs in the discontinuous version of fes:
   Array<int> vdofs;
   int num_hat_dofs = 0;
   hat_offsets.SetSize(NE+1);
   hat_offsets[0] = 0;
   for (int i = 0; i < NE; i++)
   {
      fes.GetElementVDofs(i, vdofs);
      num_hat_dofs += vdofs.Size();
      hat_offsets[i+1] = num_hat_dofs;
   }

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

   for (int i = 0; i < NE; i++)
   {
      fes.GetElementVDofs(i, vdofs);
      FiniteElementSpace::AdjustVDofs(vdofs);
      for (int j = 0; j < vdofs.Size(); j++)
      {
         hat_dofs_marker[hat_offsets[i]+j] = ! free_vdofs_marker[vdofs[j]];
      }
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

   Af_data.SetSize(Af_offsets[NE]); Af_data = 0.;
   Af_ipiv.SetSize(Af_f_offsets[NE]);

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

   Bf_data.SetSize(Bf_offsets[NE]); Bf_data = 0.;
   if (!m_nlfi_p)
   {
      AllocD();
   }
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   Ae_data.SetSize(Ae_offsets[NE]); Ae_data = 0.;
   Be_data.SetSize(Be_offsets[NE]); Be_data = 0.;
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS

   AllocTraceBlocks();

   // The constrained trace depends on the space, which Init() is re-reading.
   ctr_built = false;
   ctr_E.clear();
   ctr_R.clear();
}

/** @brief Allocate everything whose size comes from the trace element.

    Split out of Init() because SetTraceOrders() has to redo it: Init() runs
    from MixedSystemForm::EnableHybridization(), so it has already built C, E, G and
    H at the uniform degree by the time any caller can state a per-face one. */
void MixedSystemHybridization::AllocTraceBlocks()
{
   if (c_bfi_p)
   {
      AllocEG();
      if (IsNonlinear())
      {
         AllocH();
      }
   }
}

void MixedSystemHybridization::SetEssentialBC(const Array<int> &bdr_attr_is_ess)
{
   c_fes.GetEssentialTrueDofs(bdr_attr_is_ess, ess_tdof_list);
   ess_tdof_list.Copy(ess_tdof_user);
}

void MixedSystemHybridization::TraceVDofsToTDofs(const Array<int> &vdofs,
                                                 Array<int> &tdofs) const
{
   if (c_fes.Conforming() && !ParallelC())
   {
      vdofs.Copy(tdofs);   // the two numberings coincide
      return;
   }

   Array<int> vdof_marker, tdof_marker;
   FiniteElementSpace::ListToMarker(vdofs, c_fes.GetVSize(), vdof_marker);
   if (!ParallelC())
   {
      c_fes.ConvertToConformingVDofs(vdof_marker, tdof_marker);
   }
   else
   {
#ifdef MFEM_USE_MPI
      tdof_marker.SetSize(c_pfes->GetTrueVSize());
      c_pfes->Dof_TrueDof_Matrix()->BooleanMultTranspose(1, vdof_marker,
                                                         0, tdof_marker);
#else
      MFEM_ABORT("internal MFEM error");
#endif
   }
   FiniteElementSpace::MarkerToList(tdof_marker, tdofs);
}

void MixedSystemHybridization::SetEssentialVDofs(
   const Array<int> &ess_vdofs_list)
{
   TraceVDofsToTDofs(ess_vdofs_list, ess_tdof_list);
   ess_tdof_list.Copy(ess_tdof_user);
}

void MixedSystemHybridization::MapEssentialTraceDofs()
{
   if (tr_order.Size() == 0)
   {
      // The constraint space's true DOFs are the reduced unknowns, so the
      // caller's list is already in the right numbering.
      ess_tdof_user.Copy(ess_tdof_list);
      return;
   }

   BuildTraceConstraint();

   Array<int> mark;
   FiniteElementSpace::ListToMarker(ess_tdof_user, ctr_ntdof, mark);

   ess_tdof_list.DeleteAll();
   const int vdim = c_fes.GetVDim();
   Array<int> vdofs;
   for (int f = 0; f < tr_order.Size(); f++)
   {
      const int nt_f = (ctr_offsets[f+1] - ctr_offsets[f]) / vdim;
      if (nt_f == 0) { continue; }

      c_fes.GetFaceVDofs(f, vdofs);
      const int nt_max = vdofs.Size() / vdim;
      for (int k = 0; k < vdim; k++)
      {
         int n_ess = 0;
         for (int j = 0; j < nt_max; j++)
         {
            const int vd = vdofs[k*nt_max + j];
            const int t = ctr_vdof2tdof[(vd >= 0) ? vd : (-1 - vd)];
            if (t >= 0 && mark[t]) { n_ess++; }
         }
         /* All of a face's slots in a field or none of them. A trace face's
            DOFs are its own -- nothing else on the mesh shares them -- so an
            essential boundary condition takes the whole face, and the
            constrained unknowns of that face are then all essential. A
            partial marking would mean the datum is being imposed on a
            subspace this route cannot name. */
         MFEM_VERIFY(n_ess == 0 || n_ess == nt_max,
                     "Face " << f << " has " << n_ess << " of " << nt_max
                     << " slots essential in field " << k << ". A trace "
                     "face's DOFs are face-interior, so an essential "
                     "condition takes all of them or none.");
         if (n_ess == 0) { continue; }
         for (int i = 0; i < nt_f; i++)
         {
            ess_tdof_list.Append(ctr_offsets[f] + k*nt_f + i);
         }
      }
   }
   ess_tdof_list.Sort();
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
   const int s = Df_f_offsets[el+1] - Df_f_offsets[el];
   DenseMatrix D_i(&Df_data[Df_offsets[el]], s, s);
   MFEM_ASSERT(D.Size() == s, "Incompatible sizes");

   D_i += D;

   D_empty = false;
}

void MixedSystemHybridization::AssembleDivMatrix(int el, const DenseMatrix &B)
{
   const int o = hat_offsets[el];
   const int w = hat_offsets[el+1] - o;
   const int h = Df_f_offsets[el+1] - Df_f_offsets[el];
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

   tr_fe = TraceFE(face);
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

   // assemble H matrix
   if (IsNonlinear())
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
      TraceVDofs(face, c_dofs);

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
         const int c_size = TraceFE(f)->GetDof() * c_fes.GetVDim();
         ItHI_f.SetSize(c_size);
         m.Reset(ItHI_f.GetData(), c_size, c_size);
         face_master = f;
      });
      AssembleNCSlaveFaceMatrix(face, face_getter(), NULL, face_getter(), NULL,
                                fx, &H_f);

      if (face_master < 0) { return; } // ghost master?
      if (!H) { H.reset(new SparseMatrix(c_fes.GetVSize())); }
      Array<int> c_dofs;
      TraceVDofs(face_master, c_dofs);
      H->AddSubMatrix(c_dofs, c_dofs, ItHI_f, skip_zeros);
   }
}

void MixedSystemHybridization::ComputeAndAssemblePotBdrFaceMatrix(
   int bface, DenseMatrix &elmat1, Array<int> &vdofs, int skip_zeros)
{
   Mesh *mesh = fes_p.GetMesh();
   const FiniteElement *tr_fe, *fe;
   DenseMatrix elmat, elmat_aux, h_elmat;
   Array<int> c_dofs;

   const int face = mesh->GetBdrElementFaceIndex(bface);
   tr_fe = TraceFE(face);
   TraceVDofs(face, c_dofs);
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

   // assemble H matrix
   if (IsNonlinear())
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

void MixedSystemHybridization::GetFDofs(int el, Array<int> &fdofs) const
{
   const int o = hat_offsets[el];
   const int s = hat_offsets[el+1] - o;
   Array<int> vdofs;
   fes.GetElementVDofs(el, vdofs);
   MFEM_ASSERT(vdofs.Size() == s, "Incompatible DOF sizes");
   fdofs.DeleteAll();
   fdofs.Reserve(s);
   for (int i = 0; i < s; i++)
   {
      if (hat_dofs_marker[i + o] != 1)
      {
         fdofs.Append(vdofs[i]);
      }
   }
}

void MixedSystemHybridization::GetEDofs(int el, Array<int> &edofs) const
{
   const int o = hat_offsets[el];
   const int s = hat_offsets[el+1] - o;
   Array<int> vdofs;
   fes.GetElementVDofs(el, vdofs);
   MFEM_ASSERT(vdofs.Size() == s, "Incompatible DOF sizes");
   edofs.DeleteAll();
   edofs.Reserve(s);
   for (int i = 0; i < s; i++)
   {
      if (hat_dofs_marker[i + o] == 1)
      {
         edofs.Append(vdofs[i]);
      }
   }
}

void MixedSystemHybridization::FaceOrdersFromElementOrders(
   Mesh &mesh, const Array<int> &elem_order, TraceOrderRule rule,
   int cap, Array<int> &face_order)
{
   MFEM_VERIFY(elem_order.Size() == mesh.GetNE(),
               "One element order per element is needed: got "
               << elem_order.Size() << " for " << mesh.GetNE() << " elements.");

   const int nf = mesh.GetNumFaces();
   face_order.SetSize(nf);
   for (int f = 0; f < nf; f++)
   {
      int el1, el2;
      mesh.GetFaceElements(f, &el1, &el2);
      int p = elem_order[el1];
      if (el2 >= 0)
      {
         p = (rule == TraceOrderRule::Min) ? std::min(p, elem_order[el2])
             : std::max(p, elem_order[el2]);
      }
      face_order[f] = std::min(p, cap);
   }

#ifdef MFEM_USE_MPI
   /* A SHARED FACE REPORTS NO SECOND ELEMENT, so the loop above gave it this
      rank's degree alone and the two ranks either side could disagree -- which
      would be two different trace spaces on one face. The neighbour's degree
      is one number per element across a face neighbourhood, and
      ParGridFunction already exchanges exactly that: an L2 space of order zero
      has one dof per element, so its face-neighbour data IS the neighbouring
      degrees and no new protocol is needed.

      The rule is then applied on both sides of the face to the same pair, so
      the ranks agree by construction rather than by convention -- min and max
      are both symmetric. */
   ParMesh *pmesh = dynamic_cast<ParMesh*>(&mesh);
   if (pmesh && pmesh->GetNSharedFaces() > 0)
   {
      L2_FECollection l2_0(0, pmesh->Dimension());
      ParFiniteElementSpace fes_0(pmesh, &l2_0);
      ParGridFunction deg(&fes_0);

      Array<int> dofs;
      for (int e = 0; e < pmesh->GetNE(); e++)
      {
         fes_0.GetElementDofs(e, dofs);
         deg(dofs[0]) = (real_t)elem_order[e];
      }
      deg.ExchangeFaceNbrData();
      const Vector &nbr = deg.FaceNbrData();

      const int NE = pmesh->GetNE();
      for (int sf = 0; sf < pmesh->GetNSharedFaces(); sf++)
      {
         const int f = pmesh->GetSharedFace(sf);
         if (f < 0 || f >= nf) { continue; }

         FaceElementTransformations *FTr =
            pmesh->GetSharedFaceTransformations(sf);
         if (!FTr || FTr->Elem1No < 0 || FTr->Elem2No < NE) { continue; }

         fes_0.GetFaceNbrElementVDofs(FTr->Elem2No - NE, dofs);
         const int q = (int)std::lround(nbr(dofs[0]));

         int p = elem_order[FTr->Elem1No];
         p = (rule == TraceOrderRule::Min) ? std::min(p, q) : std::max(p, q);
         face_order[f] = std::min(p, cap);
      }
   }
#endif

   /* A HANGING-NODE FAMILY CARRIES ONE TRACE UNKNOWN, on its master face, so
      it has one degree and the whole family is given it.

      The master face is never integrated directly -- its own entry above says
      nothing -- while each slave's does, having seen a fine element and the
      coarse one. So the family's degree is the rule taken over the slaves.

      This used to force the family to `cap` instead, and that was a real
      limitation rather than a choice: the retired route stored a coarse
      function as coarse coefficients, while the conforming prolongation
      interpolates master onto slave in the CEILING basis, and the two cannot
      both hold on a face it touches. Constraining rather than retiring stores
      ceiling coefficients, so the prolongation is right and a family can be
      coarsened like any other face. */
   if (mesh.Nonconforming() && mesh.ncmesh)
   {
      const NCMesh::NCList &nclist =
         mesh.ncmesh->GetNCList(mesh.Dimension() - 1);
      for (int m = 0; m < nclist.masters.Size(); m++)
      {
         const NCMesh::Master &master = nclist.masters[m];
         if (master.index < 0 || master.index >= nf) { continue; }  // ghost

         int p = -1;
         for (int sl = master.slaves_begin; sl < master.slaves_end; sl++)
         {
            const int sf = nclist.slaves[sl].index;
            if (sf < 0 || sf >= nf) { continue; }
            p = (p < 0) ? face_order[sf]
                : ((rule == TraceOrderRule::Min) ? std::min(p, face_order[sf])
                   : std::max(p, face_order[sf]));
         }
         if (p < 0) { continue; }

         face_order[master.index] = p;
         for (int sl = master.slaves_begin; sl < master.slaves_end; sl++)
         {
            const int sf = nclist.slaves[sl].index;
            if (sf < 0 || sf >= nf) { continue; }
            face_order[sf] = p;
         }
      }
   }
}

void MixedSystemHybridization::SetTraceOrders(const Array<int> &face_order)
{
   MFEM_VERIFY(!bfin, "Trace orders must be set before Finalize(), which is "
               "where the local block sizes are fixed.");

   ctr_built = false;
   ctr_E.clear();
   ctr_R.clear();

   if (face_order.Size() == 0) { tr_order.DeleteAll(); return; }

   const Mesh *mesh = c_fes.GetMesh();
   MFEM_VERIFY(face_order.Size() == mesh->GetNumFaces(),
               "One trace order per mesh face is needed: got "
               << face_order.Size() << " for " << mesh->GetNumFaces()
               << " faces.");

   // The bound is the degree the constraint space actually puts on a face, and
   // it is read off an element rather than from FEColl()->GetOrder(), because
   // for the trace collections that matter here those two differ.
   // DG_Interface_FECollection(p) inherits RT's convention and reports
   // GetOrder() == p+1 while its face elements are of degree p, so a bound
   // taken from the collection would be one too lenient -- and the extra
   // degree does not fail loudly, see below.
   const int p_max = c_fes.GetFaceElement(0)->GetOrder();
   for (int f = 0; f < face_order.Size(); f++)
   {
      MFEM_VERIFY(face_order[f] >= 0 && face_order[f] <= p_max,
                  "Trace order " << face_order[f] << " on face " << f
                  << " is outside [0, " << p_max << "], the degree the "
                  "constraint space carries on a face.");
   }

   MFEM_VERIFY(Ct_data.Size() > 0,
               "SetTraceOrders() needs the hybridization initialised first; "
               "call it after MixedSystemForm::EnableHybridization().");

   /* The two refusals that used to stand here -- a hanging-node family below
      the ceiling, and a face shared between ranks below it -- are gone, and
      so is the retirement they protected. Both said the same thing: the
      route stored a coarse function as coarse coefficients in the ceiling's
      slots, which is a private convention, and the conforming prolongation
      and the parallel true-DOF map are both public readers of those slots.
      Constraining rather than retiring makes the stored coefficients the
      ceiling's own, so both readers are right and neither case needs a rule.

      What is still required of a family is that it carry ONE degree, because
      it carries one unknown; FaceOrdersFromElementOrders() gives it one and
      BuildTraceConstraint() only ever reads the master's. */

   face_order.Copy(tr_order);

   // FiniteElementCollection::GetFE(geom, q) takes the *collection's* order,
   // which is not in general the degree of the element it returns -- its own
   // doxygen says so. For these collections it happens to mean degree q at
   // every q except q == GetOrder(), where it short-circuits to the base
   // collection and returns degree q-1 instead. That case is excluded by the
   // bound above, so passing the degree straight through is right; but it is
   // right by a coincidence of conventions, and a coincidence is worth
   // checking once, here, rather than discovering as a face that quietly
   // carries a degree nobody asked for.
   for (int f = 0; f < tr_order.Size(); f++)
   {
      const FiniteElement *fe = FaceDegreeFE(f);
      MFEM_VERIFY(fe && fe->GetOrder() == tr_order[f],
                  "The constraint collection returned a degree-"
                  << (fe ? fe->GetOrder() : -1) << " element for face " << f
                  << ", which asked for degree " << tr_order[f] << ".");
      MFEM_VERIFY(fe->GetDof() <= c_fes.GetFaceElement(f)->GetDof(),
                  "Face " << f << " asks for " << fe->GetDof()
                  << " dofs but owns only "
                  << c_fes.GetFaceElement(f)->GetDof() << ".");
   }

   /* C, E, G and H are sized from the trace element, and this rebuilds them.
      Under the present sizing that is a no-op -- TraceFE() is the ceiling's
      element whatever the degrees, so Init() already built them at the right
      size -- and it is kept for two reasons. Taking the local blocks back
      down to p_f would need it back, and a contract that tightens again
      later is worse than one that never loosened. And it was a real defect
      once: Init() runs from EnableHybridization(), before any caller can
      state a degree, so when the blocks DID follow p_f nothing rebuilt them
      and the dof count came out right while the system did not -- a flux
      wrong by 4.4 to 6.9 in a problem whose own norm is 2.4 to 3.1. */
   ConstructC();
   AllocTraceBlocks();
   Reset();
}

const FiniteElement *MixedSystemHybridization::TraceFE(int f) const
{
   return c_fes.GetFaceElement(f);
}

const FiniteElement *MixedSystemHybridization::FaceDegreeFE(int f) const
{
   if (tr_order.Size() == 0) { return c_fes.GetFaceElement(f); }

   return c_fes.FEColl()->GetFE(c_fes.GetMesh()->GetFaceGeometry(f),
                                tr_order[f]);
}

void MixedSystemHybridization::TraceVDofs(int f, Array<int> &vdofs) const
{
   c_fes.GetFaceVDofs(f, vdofs);
}

const DenseMatrix &MixedSystemHybridization::TraceEmbedding(int f) const
{
   const Geometry::Type geom = c_fes.GetMesh()->GetFaceGeometry(f);
   const auto key = std::make_pair((int)geom, tr_order[f]);
   auto it = ctr_E.find(key);
   if (it != ctr_E.end()) { return it->second; }

   const FiniteElement *fe_hi = c_fes.GetFaceElement(f);
   const FiniteElement *fe_lo = FaceDegreeFE(f);
   const int n_hi = fe_hi->GetDof(), n_lo = fe_lo->GetDof();

   DenseMatrix E(n_hi, n_lo), R(n_lo, n_hi);
   Vector shape(n_lo);
   for (int j = 0; j < n_hi; j++)
   {
      fe_lo->CalcShape(fe_hi->GetNodes().IntPoint(j), shape);
      for (int i = 0; i < n_lo; i++) { E(j, i) = shape(i); }
   }
   shape.SetSize(n_hi);
   for (int i = 0; i < n_lo; i++)
   {
      fe_hi->CalcShape(fe_lo->GetNodes().IntPoint(i), shape);
      for (int j = 0; j < n_hi; j++) { R(i, j) = shape(j); }
   }

   /* R E = I, checked rather than assumed, once per distinct key.

      It is the premise the whole constrained route rests on -- that the
      coarse space is contained in the ceiling and that both are nodal, so
      that embedding a coarse function and reading it back returns it. A
      collection for which that is false would otherwise discretise something
      else without saying so. */
   DenseMatrix RE(n_lo);
   mfem::Mult(R, E, RE);
   real_t err = 0.;
   for (int i = 0; i < n_lo; i++)
      for (int j = 0; j < n_lo; j++)
      {
         // real_t(), not a bare 1.0 -- the literal is a double, so under
         // MFEM_PRECISION = single std::max cannot deduce and the whole
         // translation unit fails to compile. Reported by MEQ, who build the
         // integration tree that way; the idiom is estimators_hdg.cpp's.
         err = std::max(err, std::abs(RE(i, j) - ((i == j) ? real_t(1.0)
                                                  : real_t(0.0))));
      }
   /* **The tolerance FOLLOWS real_t, and a literal here was unsatisfiable in
      a single-precision build.** It used to be `1e-10`, which is three orders
      BELOW FP32's epsilon of 1.19e-07 -- so an R E that is the identity to
      everything the format can represent still reports a departure of order
      1e-07 and aborts. The compile fix above does not touch that: it makes
      the line build and leaves the guard impossible.

      **1e4 epsilons, and the factor is measured rather than chosen.** Over
      every key the [PAdapt] suite builds -- 43 calls, four distinct
      (n_lo, n_hi) pairs -- the largest departure is 2.22e-16, which is
      EXACTLY ONE double epsilon, so this carries four orders of headroom in
      double (2.2e-12, tighter than the old literal by two) and is 1.2e-03 in
      single. A collection whose lower degrees are not subspaces of its higher
      ones departs by O(1) and fails either way, which is what the guard is
      for; the floor grows like the inner dimension n_hi, which is 4 here and
      would have to reach ~1e4 before the headroom was spent. */
   const real_t tol = real_t(1e4) * std::numeric_limits<real_t>::epsilon();
   MFEM_VERIFY(err < tol,
               "The degree-" << tr_order[f] << " trace element is not "
               "contained in the ceiling's on face " << f << ": R E departs "
               "from the identity by " << err << ", against a tolerance of "
               << tol << ". The constrained route "
               "needs a nodal collection whose lower degrees are subspaces "
               "of its higher ones.");

   ctr_R.emplace(key, std::move(R));
   return ctr_E.emplace(key, std::move(E)).first->second;
}

const DenseMatrix &MixedSystemHybridization::TraceRestrictionMat(int f) const
{
   TraceEmbedding(f);   // fills both
   const Geometry::Type geom = c_fes.GetMesh()->GetFaceGeometry(f);
   return ctr_R.at(std::make_pair((int)geom, tr_order[f]));
}

/** @brief Build the constrained trace numbering and its prolongation.

    A face contributes constrained unknowns exactly when its slots are true
    DOFs here, and that one rule covers all three cases: every face in serial
    on a conforming space, every face that is not a hanging-node slave on a
    nonconforming one, and every owned face in parallel. It relies on a face's
    DOFs being all independent or all dependent, all owned or all not, which
    holds because a DG_Interface face's DOFs are face-interior; the loop
    asserts it rather than trusting it. */
void MixedSystemHybridization::BuildTraceConstraint() const
{
   if (ctr_built) { return; }
   ctr_built = true;

   ctr_offsets.DeleteAll();
   ctr_PE.reset();
   ctr_Pv.reset();
   if (tr_order.Size() == 0) { return; }

   const int NF = tr_order.Size();
   const int vdim = c_fes.GetVDim();
   const int nvd = c_fes.GetVSize();

   // VDOF -> true DOF, and the ceiling's true size with it. Kept, because
   // MapEssentialTraceDofs() needs the same map to place the caller's
   // essential DOFs in the constrained numbering.
   Array<int> &vdof2tdof = ctr_vdof2tdof;
   vdof2tdof.SetSize(nvd);
   int &ntdof = ctr_ntdof;
   if (ParallelC())
   {
#ifdef MFEM_USE_MPI
      for (int i = 0; i < nvd; i++)
      {
         vdof2tdof[i] = c_pfes->GetLocalTDofNumber(i);
      }
      ntdof = c_pfes->GetTrueVSize();
#else
      MFEM_ABORT("internal MFEM error");
#endif
   }
   else if (const SparseMatrix *cR = c_fes.GetConformingRestriction())
   {
      vdof2tdof = -1;
      const int *I = cR->GetI(), *J = cR->GetJ();
      const real_t *V = cR->GetData();
      for (int t = 0; t < cR->Height(); t++)
      {
         MFEM_VERIFY(I[t+1] == I[t] + 1 && V[I[t]] == 1.0,
                     "The conforming restriction of the constraint space is "
                     "not a plain selection on row " << t << "; the "
                     "constrained trace numbering assumes it is.");
         vdof2tdof[J[I[t]]] = t;
      }
      ntdof = cR->Height();
   }
   else
   {
      for (int i = 0; i < nvd; i++) { vdof2tdof[i] = i; }
      ntdof = nvd;
   }

   Array<int> vdofs;
   ctr_offsets.SetSize(NF + 1);
   ctr_offsets[0] = 0;
   for (int f = 0; f < NF; f++)
   {
      c_fes.GetFaceVDofs(f, vdofs);
      int owned = 0;
      for (int i = 0; i < vdofs.Size(); i++)
      {
         const int vd = (vdofs[i] >= 0) ? vdofs[i] : (-1 - vdofs[i]);
         if (vdof2tdof[vd] >= 0) { owned++; }
      }
      MFEM_VERIFY(owned == 0 || owned == vdofs.Size(),
                  "Face " << f << " has " << owned << " of " << vdofs.Size()
                  << " slots as true DOFs. A trace face's DOFs are "
                  "face-interior, so they are all independent or none are, "
                  "and the constrained numbering counts them per face.");
      ctr_offsets[f+1] = ctr_offsets[f]
                         + ((owned > 0) ? FaceDegreeFE(f)->GetDof() * vdim : 0);
   }

   ctr_PE.reset(new SparseMatrix(ntdof, ctr_offsets[NF]));
   for (int f = 0; f < NF; f++)
   {
      const int nt_f = (ctr_offsets[f+1] - ctr_offsets[f]) / vdim;
      if (nt_f == 0) { continue; }

      c_fes.GetFaceVDofs(f, vdofs);
      const int nt_max = vdofs.Size() / vdim;
      const DenseMatrix &E = TraceEmbedding(f);
      MFEM_ASSERT(E.Height() == nt_max && E.Width() == nt_f, "");

      /* Fields are outermost in GetFaceVDofs() whatever the space's Ordering,
         so each occupies its own run of nt_max slots and E acts within it.

         AND THE ORDER WITHIN A RUN IS NOT ASCENDING. GetFaceVDofs() returns a
         face's DOFs in the face ELEMENT's dof order, which for a reversed
         orientation is descending -- face 2 of a 3x3 Cartesian mesh comes back
         as {5, 4}. Row j of E therefore has to go in at vdofs[j] and not at
         some base plus j, which is what makes the constraint express the right
         subspace on every face rather than on the ones that happen to point
         the same way.

         The columns are ours, and are numbered in the coarse element's own
         order. That is a different numbering from the one a degree-p_f SPACE
         would use -- it would apply the same orientation permutation -- and it
         does not matter, because nothing outside this class names a
         constrained unknown. It matters when comparing against such a space,
         which is what the unit test "The constrained ceiling system IS the
         coarse system" has to map through, and did not at first: the identity
         read as broken by exactly that reversal. */
      for (int k = 0; k < vdim; k++)
      {
         for (int j = 0; j < nt_max; j++)
         {
            const int vd = vdofs[k*nt_max + j];
            const int t = vdof2tdof[(vd >= 0) ? vd : (-1 - vd)];
            const real_t sgn = (vd >= 0) ? 1.0 : -1.0;
            for (int i = 0; i < nt_f; i++)
            {
               if (E(j, i) != 0.0)
               {
                  ctr_PE->Add(t, ctr_offsets[f] + k*nt_f + i, sgn * E(j, i));
               }
            }
         }
      }
   }
   ctr_PE->Finalize();

   if (!ParallelC())
   {
      // cP is null exactly when it would be the identity, and then ctr_PE
      // already maps to VDOFs.
      const SparseMatrix *cP = c_fes.GetConformingProlongation();
      if (cP) { ctr_Pv.reset(mfem::Mult(*cP, *ctr_PE)); }
      return;
   }

#ifdef MFEM_USE_MPI
   /* In parallel the composition is the other way round -- the constraint
      acts on TRUE DOFs and the space's own map carries those to LDOFs -- and
      that ordering is what makes a shared face work at all.

      Only the owner of a face has true DOFs there, so only the owner builds
      an E for it, in its own reference ordering; the other rank never sees a
      coarse basis and receives LDOF values through Dof_TrueDof exactly as it
      always did. Orientation therefore stops being this route's problem: it
      is handled at the ceiling, by the space, as it is for a uniform trace.
      That is the whole of the shared-face repair, and it is why the retired
      route could not have one -- there the interpretation of a slot was
      per-rank, and no exchange can fix a disagreement about what a number
      means. */
   ParMesh *pm = c_pfes->GetParMesh();
   HYPRE_BigInt loc = ctr_offsets.Last();
   Array<HYPRE_BigInt> *offs[1] = { &ctr_col_starts };
   pm->GenerateOffsets(1, &loc, offs);

   OperatorHandle Pc(Operator::Hypre_ParCSR);
   Pc.MakeRectangularBlockDiag(c_pfes->GetComm(), c_pfes->GlobalTrueVSize(),
                               ctr_col_starts.Last(),
                               c_pfes->GetTrueDofOffsets(),
                               ctr_col_starts.GetData(), ctr_PE.get());
   ctr_pP.reset(mfem::ParMult(c_pfes->Dof_TrueDof_Matrix(),
                              Pc.As<HypreParMatrix>()));
   ctr_pP->CopyRowStarts();
   ctr_pP->CopyColStarts();
   Pc.Clear();
#endif
}

#ifdef MFEM_USE_MPI
HypreParMatrix *MixedSystemHybridization::GetParTraceProlongation() const
{
   MFEM_ASSERT(ParallelC(), "use GetTraceProlongationMatrix() in serial");
   if (tr_order.Size() == 0) { return c_pfes->Dof_TrueDof_Matrix(); }
   BuildTraceConstraint();
   return ctr_pP.get();
}
#endif

int MixedSystemHybridization::GetTraceTrueVSize() const
{
   if (tr_order.Size() == 0) { return c_fes.GetTrueVSize(); }
   BuildTraceConstraint();
   return ctr_offsets.Last();
}

const SparseMatrix *MixedSystemHybridization::GetTraceProlongationMatrix() const
{
   MFEM_ASSERT(!ParallelC(), "use GetParTraceProlongation() in parallel");
   if (tr_order.Size() == 0) { return c_fes.GetConformingProlongation(); }
   BuildTraceConstraint();
   return ctr_Pv ? ctr_Pv.get() : ctr_PE.get();
}

const Operator *MixedSystemHybridization::GetTraceProlongation() const
{
   if (!ParallelC()) { return GetTraceProlongationMatrix(); }
#ifdef MFEM_USE_MPI
   return GetParTraceProlongation();
#else
   MFEM_ABORT("internal MFEM error");
#endif
}

void MixedSystemHybridization::ProlongTrace(const Vector &X_c, Vector &x) const
{
   x.SetSize(c_fes.GetVSize());
   const Operator *P = GetTraceProlongation();
   if (!P) { x = X_c; return; }
   P->Mult(X_c, x);
}

void MixedSystemHybridization::RestrictTrace(const Vector &x, Vector &X_c) const
{
   if (tr_order.Size() == 0)
   {
      const Operator *cR = c_fes.GetRestrictionOperator();
      if (!cR) { X_c = x; return; }
      X_c.SetSize(cR->Height());
      cR->Mult(x, X_c);
      return;
   }

   BuildTraceConstraint();
   X_c.SetSize(ctr_offsets.Last());
   X_c = 0.;

   const int vdim = c_fes.GetVDim();
   Array<int> vdofs;
   Vector xf, cf;
   for (int f = 0; f < tr_order.Size(); f++)
   {
      const int nt_f = (ctr_offsets[f+1] - ctr_offsets[f]) / vdim;
      if (nt_f == 0) { continue; }

      c_fes.GetFaceVDofs(f, vdofs);
      const int nt_max = vdofs.Size() / vdim;
      const DenseMatrix &R = TraceRestrictionMat(f);

      xf.SetSize(nt_max);
      cf.SetSize(nt_f);
      for (int k = 0; k < vdim; k++)
      {
         for (int j = 0; j < nt_max; j++)
         {
            const int vd = vdofs[k*nt_max + j];
            xf(j) = (vd >= 0) ? x(vd) : -x(-1 - vd);
         }
         R.Mult(xf, cf);
         for (int i = 0; i < nt_f; i++)
         {
            X_c(ctr_offsets[f] + k*nt_f + i) = cf(i);
         }
      }
   }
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

void MixedSystemHybridization::AssembleCtFaceMatrix(int face,
                                                    const DenseMatrix &elmat)
{
   const Mesh *mesh = fes.GetMesh();
   const int num_faces = mesh->GetNumFaces();
   int el1, el2;
   mesh->GetFaceElements(face, &el1, &el2);

   const int hat_size_1 = hat_offsets[el1+1] - hat_offsets[el1];
   const int f_size_1 = Af_f_offsets[el1+1] - Af_f_offsets[el1];
   const int c_size = TraceFE(face)->GetDof() * c_fes.GetVDim();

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
      if (hat_dofs_marker[hat_offset + i] == 1) { continue; }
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
         hat_dofs_marker[hat_offset + i] = -1;
      }
      row++;
   }
   MFEM_ASSERT(row == Af_f_offsets[el+1] - Af_f_offsets[el], "Internal error.");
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
   const Geometry::Type geom_m = mesh->GetFaceGeometry(slave.master);
   const Geometry::Type geom_s = slave.Geom();

   IsoparametricTransformation T;
   DenseMatrix Ct_m, C_m, H_m, I, Io;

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

   const FiniteElement *fe_m = TraceFE(slave.master);
   switch (geom_m)
   {
      case Geometry::SQUARE:   T.SetFE(&QuadrilateralFE); break;
      case Geometry::TRIANGLE: T.SetFE(&TriangleFE); break;
      case Geometry::SEGMENT:  T.SetFE(&SegmentFE); break;
      default: MFEM_ABORT("unsupported geometry");
   }

   nclist.OrientedPointMatrix(slave, T.GetPointMat());
   const FiniteElement *fe_s = TraceFE(slave.index);
   fe_s->GetTransferMatrix(*fe_m, T, I);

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
      Io.SetSize(I.Height(), I.Width());

      Array<int> dofs_m, dofs_s;
      c_fec->SubDofOrder(geom_m, Geometry::Dimension[geom_m], ori_m, dofs_m);
      c_fec->SubDofOrder(geom_s, Geometry::Dimension[geom_s], ori_s, dofs_s);

      /* SubDofOrder() answers at the COLLECTION's degree, which under a
         per-face trace degree need not be what this family carries. Where it
         is not, the permutation has more entries than the transfer matrix has
         rows and each is an index into a basis the face does not use, so the
         loop below writes past the end of Io -- measured as
         `malloc(): unaligned tcache chunk detected` inside the NEXT call,
         which is how a silent overrun presents.

         SetTraceOrders() holds that shut by refusing a hanging-node family
         below the ceiling, so this cannot fire today and a collection cloned
         at the family's degree, which does repair it, was removed again rather
         than left as an unreachable branch. The check stays: it is what turns
         relaxing that rule from heap corruption into a message. */
      MFEM_VERIFY(dofs_s.Size() == I.Height() && dofs_m.Size() == I.Width(),
                  "The trace dof ordering has " << dofs_s.Size() << " and "
                  << dofs_m.Size() << " entries for a " << I.Height() << "x"
                  << I.Width() << " transfer matrix on face " << slave.index
                  << " of master " << slave.master << ". A hanging-node family "
                  "below the trace ceiling would do this; SetTraceOrders() "
                  "refuses one, so something else has.");

      for (int j = 0; j < I.Width(); j++)
         for (int i = 0; i < I.Height(); i++)
         {
            const int io_i = UnsignIndex(dofs_s[i]);
            const int io_j = UnsignIndex(dofs_m[j]);
            bool sign = false;
            if (dofs_s[i] < 0) { sign = !sign; }
            if (dofs_m[j] < 0) { sign = !sign; }
            Io(io_i, io_j) = (sign)?(-I(i,j)):(+I(i,j));
         }
   }
   else
   {
      // no reordering needed
      Io.Reset(I.GetData(), I.Height(), I.Width());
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
      const int c_size = TraceFE(f)->GetDof() * c_fes.GetVDim();
      Ct_offsets[f+1] = Ct_offsets[f] + c_size * f_size;
   }

   Ct_data.SetSize(Ct_offsets[num_faces]); Ct_data = 0.;

   // Assemble the constraint element matrices
   if (c_bfi)
   {
      DenseMatrix elmat;

      for (int f = 0; f < num_faces; f++)
      {
         FaceElementTransformations *FTr = mesh->GetInteriorFaceTransformations(f);
         if (!FTr) { continue; }

         const FiniteElement *fe1 = fes.GetFE(FTr->Elem1No);
         const FiniteElement *fe2 = fes.GetFE(FTr->Elem2No);

         c_bfi->AssembleFaceMatrix(*TraceFE(f),
                                   *fe1, *fe2, *FTr, elmat);
         // zero-out small elements in elmat
         elmat.Threshold(mtol * elmat.MaxMaxNorm());

         // assemble the matrix
         AssembleCtFaceMatrix(f, elmat);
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

            c_bfi->AssembleFaceMatrix(*TraceFE(f),
                                      *fe1, *fe2, *FTr, elmat);
            // zero-out small elements in elmat
            elmat.Threshold(mtol * elmat.MaxMaxNorm());

            // assemble the matrix
            AssembleCtFaceMatrix(f, elmat);
         }
      }
#endif

      if (boundary_constraint_integs.size())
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
            face_el = TraceFE(iface);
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

void MixedSystemHybridization::AllocD() const
{
   Df_data.SetSize(Df_offsets.Last()); Df_data = 0.;
   Df_ipiv.SetSize(Df_f_offsets.Last());
}

void MixedSystemHybridization::AllocEG() const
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
      const int c_size = TraceFE(f)->GetDof() * c_fes.GetVDim();
      E_offsets[f+1] = E_offsets[f] + c_size * d_size;
   }

   E_data.SetSize(E_offsets.Last()); E_data = 0.;
   G_data.SetSize(G_offsets.Last()); G_data = 0.;
}

void MixedSystemHybridization::AllocH() const
{
   Mesh *mesh = fes.GetMesh();
   int num_faces = mesh->GetNumFaces();

   // Define E_offsets and allocate E_data and G_data
   H_offsets.SetSize(num_faces+1);
   H_offsets[0] = 0;
   for (int f = 0; f < num_faces; f++)
   {
      const int c_size = TraceFE(f)->GetDof() * c_fes.GetVDim();
      H_offsets[f+1] = H_offsets[f] + c_size * c_size;
   }

   H_data.SetSize(H_offsets[num_faces]); H_data = 0.;
}

void MixedSystemHybridization::InvertA()
{
   const int NE = fes.GetNE();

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

   for (int el = 0; el < NE; el++)
   {
      int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];

      // Decompose D

#ifdef MFEM_DEBUG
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
#endif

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

void MixedSystemHybridization::ComputeH(ComputeHMode mode,
                                        std::unique_ptr<SparseMatrix> &H_) const
{
   MFEM_ASSERT(mode != ComputeHMode::Linear || !IsNonlinear(),
               "Cannot assemble H matrix in the non-linear regime");

   const int skip_zeros = 1;
   const int NE = fes.GetNE();
   DenseMatrix S;
   Array<int> S_ipiv;
   DenseMatrix AiBt, AiCt, BAiCt, CAiBt, H_l;
   Array<int> c_dofs_1, c_dofs_2;
   Array<int> faces;
   /** @brief The element's faces' A^-1 C^T and S^-1 (B A^-1 C^T - E) end to
       end, so that each is one multi-column solve rather than one a face.
       AiCt and BAiCt above are views into these and own no data. */
   Vector AiCt_all, BAiCt_all;
   Array<int> cofs;     ///< where each face's block starts in those two
   if (!H_) { H_.reset(new SparseMatrix(c_fes.GetVSize())); }

   for (int el = 0; el < NE; el++)
   {
      int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
      int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];

      // The blocks as assembled, for SetLocalRefinement()'s residual, before
      // the factorisation and the Schur update below overwrite them.
      const bool keep_unfactored = (mode == ComputeHMode::Linear
                                    && local_refinement);
      if (keep_unfactored)
      {
         if (el == 0)
         {
            Af_unf_data.SetSize(Af_offsets.Last());
            Df_unf_data.SetSize(Df_offsets.Last());
         }
         for (int i = 0; i < a_dofs_size * a_dofs_size; i++)
         {
            Af_unf_data(Af_offsets[el] + i) = Af_data[Af_offsets[el] + i];
         }
         for (int i = 0; i < d_dofs_size * d_dofs_size; i++)
         {
            Df_unf_data(Df_offsets[el] + i) = Df_data(Df_offsets[el] + i);
         }
      }

      // Decompose A
      LUFactors LU_A(&Af_data[Af_offsets[el]], &Af_ipiv[Af_f_offsets[el]]);
      if (mode == ComputeHMode::Linear || lop_type != LocalOpType::PotNL)
      {
         LU_A.Factor(a_dofs_size);
      }

      // Construct Schur complement
      const DenseMatrix B(const_cast<real_t*>(&Bf_data[Bf_offsets[el]]),
                          d_dofs_size, a_dofs_size);
      DenseMatrix D(&Df_data[Df_offsets[el]], d_dofs_size, d_dofs_size);
      AiBt.SetSize(a_dofs_size, d_dofs_size);

      // AiBt is A^-1 times the negated (0,1) block, which everything below
      // -- the Schur complement and the C A^-1 B^T + G product -- is built
      // from. The (0,1) block is -/+B^T from the linear divergence form plus,
      // for a solution-dependent flux law, d(flux residual)/dp; subtracting
      // the latter here is what puts it into both.
      AiBt.Transpose(B);
      if (!bsym) { AiBt.Neg(); }
      DenseMatrix Bnl;
      if (mode == ComputeHMode::Gradient && GetBnlMatrix(el, Bnl))
      {
         AiBt -= Bnl;
      }
      LU_A.Solve(AiBt.Height(), AiBt.Width(), AiBt.GetData());

      LUFactors LU_S;
      if (mode == ComputeHMode::Linear || lop_type != LocalOpType::FluxNL)
      {
         mfem::AddMult(B, AiBt, D);

         // Decompose Schur complement
         LU_S.data = D.GetData();
         LU_S.ipiv = &Df_ipiv[Df_f_offsets[el]];
         LU_S.Factor(d_dofs_size);
      }
      else
      {
         const DenseMatrix D_lin(&Df_lin_data[Df_offsets[el]],
                                 d_dofs_size, d_dofs_size);
         S = D_lin;
         mfem::AddMult(B, AiBt, S);

         // Decompose Schur complement
         LU_S.data = S.GetData();
         S_ipiv.SetSize(d_dofs_size);
         LU_S.ipiv = S_ipiv.GetData();
         LU_S.Factor(d_dofs_size);
      }

      GetElementFaces(el, faces);

      // **The two condensation solves are ONE multi-column solve an element,
      // not one a face.** A^-1 C^T and S^-1 (B A^-1 C^T - E) apply the same
      // factorisation to every face's C^T, and a face's block sits
      // contiguously with leading dimension a_dofs_size / d_dofs_size -- so
      // the element's faces together ARE the right-hand side of a single
      // LUFactors::Solve(m, n, X), whose n has always been the column count.
      //
      // Without LAPACK Solve() is LSolve() then USolve() over columns and
      // every column is independent, so the result is bitwise what the
      // per-face loop gave -- which is what this tree's suite checks,
      // MFEM_USE_LAPACK being NO here. With LAPACK it is one dgetrs an
      // element instead of one a face, and one dgemm instead of nf; that is
      // where the saving is, and it is a configuration this tree cannot
      // measure.
      //
      // **And on LAPACK the last bits may move, which is a caveat and not a
      // defect.** A triangular solve and a GEMM are free to block differently
      // for nine columns than for three, so the reduction can reassociate. A
      // caller holding two configurations to a BITWISE comparison should
      // expect that across this change, and compare to a tolerance instead.
      MFEM_ASSERT(B.Height() == d_dofs_size, "the Schur block and B disagree");
      const int nfaces = faces.Size();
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
      const int cw = cofs.Last();

      // Sized once and reused down the element loop. A face's width is read
      // from cofs rather than assumed uniform, so a per-face trace order is
      // carried exactly as the per-face code carried it.
      AiCt_all.SetSize(cw * a_dofs_size);
      real_t * const AiCt_p = AiCt_all.GetData();
      BAiCt_all.SetSize(cw * d_dofs_size);
      real_t * const BAiCt_p = BAiCt_all.GetData();

      //A^-1 C^T, the whole element in one solve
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

      //S^-1 (B A^-1 C^T - E), likewise -- one product and one solve
      DenseMatrix AiCt_w(AiCt_p, a_dofs_size, cw);
      DenseMatrix BAiCt_w(BAiCt_p, d_dofs_size, cw);
      mfem::Mult(B, AiCt_w, BAiCt_w);

      if (c_bfi_p || mode == ComputeHMode::Gradient)
      {
         for (int f = 0; f < nfaces; f++)
         {
            int e1, e2;
            fes.GetMesh()->GetFaceElements(faces[f], &e1, &e2);
            DenseMatrix E;
            GetEFaceMatrix(faces[f], e1 != el, E);
            DenseMatrix BAiCt_f(BAiCt_p + cofs[f]*d_dofs_size,
                                d_dofs_size, cofs[f+1] - cofs[f]);
            BAiCt_f -= E;
         }
      }
      LU_S.Solve(d_dofs_size, cw, BAiCt_p);

      // Mult C^T
      for (int f1 = 0; f1 < faces.Size(); f1++)
      {
         TraceVDofs(faces[f1], c_dofs_1);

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

            //- C A^-1 C^T
            H_l.SetSize(Ct2.Width(), Ct1.Width());
            mfem::MultAtB(Ct2, AiCt, H_l);
            H_l.Neg();

            //(C A^-1 B^T + G) S^-1 (B A^-1 C^T - E)
            CAiBt.SetSize(Ct2.Width(), B.Height());
            mfem::MultAtB(Ct2, AiBt, CAiBt);

            if (c_bfi_p || mode == ComputeHMode::Gradient)
            {
               DenseMatrix G;
               GetGFaceMatrix(faces[f2], el2_1 != el, G);

               CAiBt += G;
            }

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
               H_->AddSubMatrix(c_dofs_1, c_dofs_1, H_l, skip_zeros);
            }
            else
            {
               TraceVDofs(faces[f2], c_dofs_2);
               H_->AddSubMatrix(c_dofs_2, c_dofs_1, H_l, skip_zeros);
            }
         }

      }
   }

   if (diag_policy == DIAG_ONE || diag_policy == DIAG_ZERO)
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
      /* Through the hybridization's own prolongation, which IS the space's
         while the trace is uniform and is the space's composed with the
         per-face constraint once it is not. The reduced system is then in
         the constrained unknowns -- one per degree of freedom a face
         actually has -- rather than in the ceiling's slots with the surplus
         carrying unit rows. */
      /* Guarded on the ROW size, not on the columns.

         This read `H_->Height() != P->Width()`, which was a safe way to ask
         "has this already been reduced?" while P was the conforming
         prolongation and could only ever shrink. The constrained prolongation
         need not: at a uniform degree it is square -- E is the identity and
         all it does is carry each face's block to where the space put it,
         which is a permutation, because GetFaceVDofs() is not ascending on a
         reversed face. The old test then said "already reduced" and skipped
         the RAP, leaving H in the space's numbering while the right-hand side
         had been reduced into ours. Measured as the null test failing by 0.28
         and 0.54 with the fields recovered from a system that did not match
         its load. */
      const SparseMatrix *P = GetTraceProlongationMatrix();
      if (P && H_->Height() == P->Height())
      {
         H_.reset(mfem::RAP(*P, *H_, *P));
      }

      /* Ensure the diagonal is non-zero, and through EliminateZeroRows()
         rather than SetDiagIdentity(), which cannot do it after a RAP.

         SetDiagIdentity() only fixes a row with EXACTLY ONE entry that is
         zero, which is what a row untouched by any integrator looks like once
         ComputeH() has inserted an explicit zero on its diagonal. Restricting
         by the constraint spreads that row over the face's constrained
         unknowns, so it comes back with nt(p_f) entries, all zero, and the
         fix-up silently did nothing: the reduced matrix was singular and
         UMFPack returned a NaN that surfaced as GMRES aborting on IsFinite.
         EliminateZeroRows() is the general form -- it is what the parallel
         branch has always used -- and it agrees with SetDiagIdentity() on the
         single-entry rows that were the only ones reachable before. */
      if (diag_policy == DIAG_ONE)
      {
         H_->EliminateZeroRows(0.0);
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
      pP.ConvertFrom(GetParTraceProlongation());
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

   const int c_size = TraceFE(f)->GetDof() * c_fes.GetVDim();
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

   const int c_size = TraceFE(f)->GetDof() * c_fes.GetVDim();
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

   const int c_size = TraceFE(f)->GetDof() * c_fes.GetVDim();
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
   const int c_size = TraceFE(f)->GetDof() * c_fes.GetVDim();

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
      half of the same solve was already right. */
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

   if (!Df_data.Size()) { AllocD(); }// D is resetted in ConstructGrad()
   if (!E_data.Size() || !G_data.Size()) { AllocEG(); }// E and G are rewritten
   if (!H_data.Size()) { AllocH(); }
   else if (c_nlfi_p || c_nlfi)
   {
      // H is resetted here for additive double side integration
      H_data = 0.;
   }

   Vector y;//dummy
   // Through the wrapper, for the reason on Mult(): @a x is in the trace's
   // true unknowns and the element loop reads VDOFs, so the linearisation
   // point was being read from the wrong numbering on a nonconforming mesh.
   ParMultNL(MultNlMode::Grad, mixed_system_rhs, x, y);

#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_GRAD_MAT
   //assemble gradient matrix
   Grad.reset();
   ComputeH(ComputeHMode::Gradient, Grad);
   // Rows only. The columns could be eliminated too, but they need not be --
   // the correction is zero on these dofs, so their columns contribute
   // nothing -- and EliminateRowCol() would demand a structurally symmetric
   // matrix, which the reduced gradient is not.
   for (int i = 0; i < ess_tdof_list.Size(); i++)
   {
      Grad->EliminateRow(ess_tdof_list[i], Matrix::DIAG_ONE);
   }
   return *Grad;
#else
   //construct gradient operator
   pGrad.Reset(new Gradient(*this));
   return *pGrad;
#endif
}

void MixedSystemHybridization::MultNL(MultNlMode mode, const Vector &bu,
                                      const Vector &bp, const Vector &x, Vector &y) const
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

   const int NE = fes.GetNE();
   const int dim = fes.GetMesh()->Dimension();
   DenseMatrix H;
   BlockVector x_l;
   Array<int> c_dofs;
   Array<int> c_offsets;
   Array<int> faces, oris;
   Vector bu_l, bp_l, u_l, p_l, y_l;
   Array<int> u_vdofs, p_dofs;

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

   for (int el = 0; el < NE; el++)
   {
      //Load RHS

      if (mode != MultNlMode::GradMult)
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
         const int c_size = TraceFE(faces[f])->GetDof() * c_fes.GetVDim();
         c_offsets[f+1] = c_offsets[f] + c_size;
      }

      x_l.Update(c_offsets);
      for (int f = 0; f < faces.Size(); f++)
      {
         TraceVDofs(faces[f], c_dofs);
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
         MultInvNL(el, bu_l, bp_l, x_l, u_l, p_l);

         if (mode == MultNlMode::Sol)
         {
            yb.GetBlock(0).SetSubVector(u_vdofs, u_l);
            yb.GetBlock(1).SetSubVector(p_dofs, p_l);
            continue;
         }
         else if (mode == MultNlMode::Grad)
         {
            ConstructGrad(el, faces, x_l, u_l, p_l);
            continue;
         }
      }
      else
      {
         //(A^-1 - A^-1 B^T S^-1 B A^-1) (bu - C^T sol)
         MultInv(el, bu_l, bp_l, u_l, p_l);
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
         Ct.MultTranspose(u_l, y_l);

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
         else
         {
            //nonlinear
            if (c_nlfi_p)
            {
               Vector GpHx_l;
               int type = NonlinearFormIntegrator::HDGFaceType::CONSTR
                          | NonlinearFormIntegrator::HDGFaceType::FACE;

               FaceElementTransformations *FTr = GetFaceTransformation(faces[f]);

               if (FTr->Elem2No >= 0)
               {
                  //interior
                  if (FTr->Elem1No != el) { type |= 1; }

                  c_nlfi_p->AssembleHDGFaceVector(type,
                                                  *TraceFE(faces[f]),
                                                  *fes_p.GetFE(el),
                                                  *FTr,
                                                  x_f, p_l, GpHx_l);

                  y_l += GpHx_l;
               }
               else
               {
                  //boundary
                  const int bdr_attr = fes.GetMesh()->GetBdrAttribute(f_2_b[faces[f]]);

                  for (size_t i = 0; i < boundary_constraint_pot_nonlin_integs.size(); i++)
                  {
                     if (boundary_constraint_pot_nonlin_integs_marker[i]
                         && (*boundary_constraint_pot_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

                     boundary_constraint_pot_nonlin_integs[i]->AssembleHDGFaceVector(type,
                                                                                     *TraceFE(faces[f]),
                                                                                     *fes_p.GetFE(el),
                                                                                     *FTr,
                                                                                     x_f, p_l, GpHx_l);

                     y_l += GpHx_l;
                  }
               }
            }

            if (c_nlfi)
            {
               Vector GpHx_l;
               const FiniteElement *fe_u = fes.GetFE(el);
               const FiniteElement *fe_p = fes_p.GetFE(el);
               Array<const FiniteElement*> fe_arr({fe_u, fe_p});
               Array<const Vector*> x_arr({&u_l, &p_l});
               Array<Vector*> y_arr((Vector*[]) {NULL, NULL, &GpHx_l});

               int type = BlockNonlinearFormIntegrator::HDGFaceType::CONSTR
                          | BlockNonlinearFormIntegrator::HDGFaceType::FACE;

               FaceElementTransformations *FTr = GetFaceTransformation(faces[f]);

               if (FTr->Elem2No >= 0)
               {
                  //interior
                  if (FTr->Elem1No != el) { type |= 1; }

                  c_nlfi->AssembleHDGFaceVector(type,
                                                *TraceFE(faces[f]),
                                                fe_arr,
                                                *FTr,
                                                x_f, x_arr, y_arr);

                  if (GpHx_l.Size() > 0) { y_l += GpHx_l; }
               }
               else
               {
                  //boundary
                  const int bdr_attr = fes.GetMesh()->GetBdrAttribute(f_2_b[faces[f]]);

                  for (size_t i = 0; i < boundary_constraint_nonlin_integs.size(); i++)
                  {
                     if (boundary_constraint_nonlin_integs_marker[i]
                         && (*boundary_constraint_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

                     boundary_constraint_nonlin_integs[i]->AssembleHDGFaceVector(type,
                                                                                 *TraceFE(faces[f]),
                                                                                 fe_arr,
                                                                                 *FTr,
                                                                                 x_f, x_arr, y_arr);

                     if (GpHx_l.Size() > 0) { y_l += GpHx_l; }
                  }
               }
            }
         }

         TraceVDofs(faces[f], c_dofs);
         y.AddElementVector(c_dofs, y_l);
      }
   }
}

void MixedSystemHybridization::ParMultNL(MultNlMode mode,
                                         const BlockVector &b_t,
                                         const Vector &x_t, Vector &y_t) const
{
   Vector x;
   const Operator *tr_cP;

   if (!ParallelC())
   {
      tr_cP = GetTraceProlongationMatrix();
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
      GetTraceProlongation()->Mult(x_t, x);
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

   if (mode == MultNlMode::Sol)
   {
      if (!ParallelU() && !cR)
      {
         y.MakeRef(y_t, 0, mixed_system_offsets.Last());
      }
      else
      {
         y.SetSize(mixed_system_offsets.Last());
      }
   }
   else if (mode == MultNlMode::Grad)
   {
      /* A dummy, and deliberately left empty. MultNL() continues past the
         trace scatter in this mode and never writes @a y, while the caller
         passes an empty Vector -- so aliasing a VSize-long view onto it
         would claim storage that is not there. GetGradient() reaches here
         now that it goes through this wrapper. */
   }
   else if (!ParallelC() && !tr_cP)
   {
      /* Guarded on the PROLONGATION being absent rather than on the space's
         restriction operator. The two are null together here, so this is not
         a fix so much as saying what the branch means -- and it retires a
         local that is set and never read, which nvcc warns about. */
      y.MakeRef(y_t, 0, c_fes.GetVSize());
   }
   else
   {
      y.SetSize(c_fes.GetVSize());
   }

   MultNL(mode, bu, bp, x, y);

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
   }
   else if (mode != MultNlMode::Grad)
   {
      if (!ParallelC())
      {
         if (tr_cP)
         {
            tr_cP->MultTranspose(y, y_t);
         }
      }
      else
      {
         GetTraceProlongation()->MultTranspose(y, y_t);
      }
   }
}

/** @brief Does this mesh carry a nonconforming MASTER face with a local
    slave -- the coarse side of a hanging node?

    Lifted from `gf-hdg-linearise-first`, where it gates the element-major
    expansion that makes such a face work. Here it gates the REFUSAL of the
    configuration that expansion exists for, so the two branches ask the
    question the same way and a test can ask it without tripping the refusal.
    O(number of masters) and short-circuits on a conforming mesh. */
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

void MixedSystemHybridization::Finalize()
{
   if (bfin) { return; }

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

   /* **A nonlinear FACE constraint on a mesh with hanging nodes is refused,
      because the element-local loops cannot express one and SEGFAULT rather
      than say so.**

      The misclassification: every element-major face loop here decides
      "boundary" by `Elem2No < 0`, which is Mesh::FaceIsInterior() inverted and
      is right on a conforming mesh. On a nonconforming one a MASTER face --
      the coarse side of a hanging node -- also has no second element, and
      GetFaceToBdrElMap() maps it to -1, so the boundary branch runs
      GetBdrAttribute(-1) and dereferences Mesh::boundary at -1. Reproduced on
      `data/amr-quad.mesh` refined once, order 1, with an HDGDiffusionIntegrator
      on the NONLINEAR potential mass form: SIGSEGV, with NO boundary
      integrator installed, the attribute being read before the loop that
      would have been empty.

      Why a refusal and not a guard. The linear route is face-major and
      nonconforming-aware: FaceIsInterior() skips masters, the face term is
      assembled on the SLAVE sub-faces, and AssembleNCSlaveEGFaceMatrix() and
      its siblings transfer those blocks onto the master's dofs. The nonlinear
      route is element-major over GetElementFaces(), and a coarse element's
      list holds the MASTER face and not its slaves -- so there is no road by
      which the slave contributions can reach it.

      Treating a master face as a one-sided interior face was built and
      MEASURED on `gf-hdg-linearise-first`, and is NOT the answer. An
      HDGDiffusionIntegrator on the potential mass form solves the same
      discrete problem through either route, so applying both to one fixed
      trace vector must agree to round-off. It does on a conforming mesh --
      max|diff| 1.1e-13 -- and with the one-sided treatment on amr-quad it is
      3.9e-01, relative 5.8e-02. Shipping it would have traded a crash for a
      silent six-percent error. That comparison is the acceptance test for
      anyone implementing the real expansion: no exact solution, no solve and
      no tolerance, only the two routes on one mesh.

      **The expansion IS implemented, on `gf-hdg-linearise-first`** --
      GetNCMasterSlaves(), SetupNCSlaveFace() and one sub-loop per site -- and
      it is trunk material by the same test this guard is. It has not been
      lifted because it is written against that branch's TransWorkspace, which
      this one does not have, so it is a re-expression rather than a
      cherry-pick. Until it lands, this refuses instead of crashing. */
   if ((c_nlfi || c_nlfi_p) && HasNCMasterFaces())
   {
      {
         const Mesh *mesh = fes.GetMesh();
         if (f_2_b.Size() == 0) { f_2_b = mesh->GetFaceToBdrElMap(); }
         int n_master = 0;
         for (int f = 0; f < mesh->GetNumFaces(); f++)
         {
            int el1, el2;
            mesh->GetFaceElements(f, &el1, &el2);
            if (el2 < 0 && f_2_b[f] < 0) { n_master++; }
         }
         MFEM_VERIFY(n_master == 0,
                     "a nonlinear face constraint is not supported on a mesh "
                     "with hanging nodes: " << n_master << " nonconforming "
                     "master face(s) carry no second element and no boundary "
                     "attribute, and the element-local loops have no way to "
                     "reach the slave faces that carry their coupling. Use a "
                     "linear face constraint, or a conforming mesh.");
      }
   }

   // Before anything reads ess_tdof_list: ComputeH() eliminates with it and
   // EliminateTraceTrueDofs() gives it the diagonal policy.
   MapEssentialTraceDofs();

   /* And the Operator size, which is the reduced system's and not the
      constraint space's. MixedSystemForm::FormSystemMatrix() hands `this` to the
      caller as the operator for a nonlinear hybridized solve, so a wrong
      size here is a wrong size in the Newton solver. It was
      c_fes.GetVSize(), which is right only when the space is conforming and
      serial; constraining a face makes the two differ in every case.

      **The trunk says the same thing in its own terms and its block is NOT
      taken here.** gf-hdg-dev's Finalize() ENDS with
      `height = width = tr_P ? tr_P->Width() : c_fes.GetVSize()`, taken from
      the trace SPACE's prolongation because that is ReduceRHS()'s expression
      there. GetTraceTrueVSize() is that generalised: c_fes.GetTrueVSize()
      while no face has been given a degree, and the constrained count once
      one has.

      Taking both is what merging that commit does if nobody looks. The two
      edits sit in different halves of one function, so git conflicts on
      neither and the trunk's, being last, wins -- and it sizes the operator
      at the CEILING, 72 against 48 at order 1 and gap 1 on the 3x3 fixture
      in test_mixed_system_padapt.cpp. **The trunk's own new check in Mult() is what
      caught it**, on the first suite run after the merge, which is the
      argument for that check rather than for a convention.

      What the trunk's block carries and this line does not is the
      measurement, so here it is: the two sizes differ on a NONCONFORMING
      mesh as well, DG_Interface_FECollection deriving from RT_FECollection
      and so reporting GetContType() == NORMAL, which stops
      FiniteElementSpace::BuildConformingInterpolation() taking its DG early
      exit -- 512 invalid reads under valgrind on
      `convdiff -m ../../data/amr-quad.mesh -r 1 -o 1 -dg -hb -nl -nld
      -nls 3`, against 0 on three control arms that print the same answer.
      Two routes to one wrong size, and this line closes both. */
   width = height = GetTraceTrueVSize();

   if (!IsNonlinear())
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
      if (!m_nlfi_u && !m_nlfi && !c_nlfi)
      {
         lop_type = LocalOpType::PotNL;
         // backup the data for gradient construction
         Af_lin_data = Af_data;
         InvertA();
      }
      else if (!m_nlfi_p && !c_nlfi_p && !D_empty && !m_nlfi && !c_nlfi)
      {
         lop_type = LocalOpType::FluxNL;
         // backup the data for gradient construction
         Df_lin_data = Df_data;
         InvertD();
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

   bfin = true;
}

void MixedSystemHybridization::EliminateVDofsInRHS(const Array<int> &vdofs_flux,
                                                   const BlockVector &x, BlockVector &b)
{
   if (IsNonlinear())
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
   Vector u_e, bu_e, bp_e;
   Array<int> u_vdofs, p_dofs, edofs;

   const Vector &xu = x.GetBlock(0);
   Vector &bu = b.GetBlock(0);
   Vector &bp = b.GetBlock(1);

   for (int el = 0; el < NE; el++)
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

   if (IsNonlinear())
   {
      //save the rhs for initial guess in the iterative local solve
      mixed_system_u = xu;
      mixed_system_p = x_t.GetBlock(1);
   }

   Vector &bp = b_t.GetBlock(1);

   const int NE = fes.GetNE();
   Vector u_e, bu_e, bp_e;
   Array<int> u_vdofs, p_dofs, edofs;

   for (int el = 0; el < NE; el++)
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
   if (IsNonlinear()) { return; } // not implemented

   if (!ParallelC())
   {
      He.reset(new SparseMatrix(H->Height()));

      if (tdofs.Size() == 0) { return; }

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
   if (IsNonlinear())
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

void MixedSystemHybridization::MultInvNL(int el, const Vector &bu_l,
                                         const Vector &bp_l, const BlockVector &x_l,
                                         Vector &u_l, Vector &p_l) const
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
         lop = new LocalFluxNLOperator(*this, el, bp_l, x_l, faces);
         break;
      case LocalOpType::PotNL:
         lop = new LocalPotNLOperator(*this, el, bu_l, x_l, faces);
         break;
      case LocalOpType::FullNL:
         lop = new LocalNLOperator(*this, el, x_l, faces);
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
      mfem::out << "el: " << el
                << " not convered in " << lsolver->GetNumIterations() << " iters"
                << " rel. norm: " << lsolver->GetFinalRelNorm()
                << std::endl;
   }

   delete lsolver;
   delete prec;
   delete lop;
}

void MixedSystemHybridization::MultInv(int el, const Vector &bu,
                                       const Vector &bp,
                                       Vector &u, Vector &p) const
{
   Vector AiBtSiBAibu, AiBtSibp;

   const int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];

   MFEM_ASSERT(bu.Size() == a_dofs_size &&
               bp.Size() == d_dofs_size, "Incompatible size");

   // Load LU decomposition of A and Schur complement

   LUFactors LU_A(&Af_data[Af_offsets[el]], &Af_ipiv[Af_f_offsets[el]]);
   LUFactors LU_S(&Df_data[Df_offsets[el]], &Df_ipiv[Df_f_offsets[el]]);

   // Load B

   const DenseMatrix B(const_cast<real_t*>(&Bf_data[Bf_offsets[el]]),
                       d_dofs_size, a_dofs_size);

   //u = A^-1 bu
   u.SetSize(bu.Size());
   u = bu;
   LU_A.Solve(u.Size(), 1, u.GetData());

   //p = -S^-1 (B A^-1 bu - bp)
   p.SetSize(bp.Size());
   B.Mult(u, p);

   p -= bp;

   LU_S.Solve(p.Size(), 1, p.GetData());
   p.Neg();

   //u += -A^-1 B^T S^-1 (B A^-1 bu - bp)
   AiBtSiBAibu.SetSize(B.Width());
   B.MultTranspose(p, AiBtSiBAibu);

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

   Vector du, dp;
   MultInv(el, ru, rp, du, dp);
   u += du;
   p += dp;
}

void MixedSystemHybridization::ConstructGrad(int el, const Array<int> &faces,
                                             const BlockVector &x_l,
                                             const Vector &u_l, const Vector &p_l) const
{
   const FiniteElement *fe_u = fes.GetFE(el);
   const FiniteElement *fe_p = fes_p.GetFE(el);
   const int a_dofs_size = Af_f_offsets[el+1] - Af_f_offsets[el];
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];
   ElementTransformation *Tr = fes.GetElementTransformation(el);

   DenseMatrix A(&Af_data[Af_offsets[el]], a_dofs_size, a_dofs_size);
   DenseMatrix D(&Df_data[Df_offsets[el]], d_dofs_size, d_dofs_size);
   LUFactors LU_A(A.GetData(), &Af_ipiv[Af_f_offsets[el]]);

   if (m_nlfi)
   {
      // Block (0,1) is d(flux residual)/dp. Discarding it -- which is what
      // this did -- leaves the local Jacobian inconsistent with the local
      // residual whenever the flux law depends on the potential, and Newton
      // then converges only to first order in that dependence rather than
      // quadratically. Block (1,0) stays NULL: the divergence form is linear,
      // so B is already exact in Bf_data.
      Array<const FiniteElement*> fe_arr({fe_u, fe_p});
      Array<const Vector*> x_arr({&u_l, &p_l});
      Array2D<DenseMatrix*> grad_arr(2,2);
      DenseMatrix grad_A, grad_D, grad_Aup;
      grad_arr(0,0) = &grad_A;
      grad_arr(1,0) = NULL;
      grad_arr(0,1) = &grad_Aup;
      grad_arr(1,1) = &grad_D;
      m_nlfi->AssembleElementGrad(fe_arr, *Tr, x_arr, grad_arr);
      if (grad_A.Height() != 0) { A = grad_A; }
      else { A = 0.; }
      if (grad_D.Height() != 0) { D = grad_D; }
      else { D = 0.; }

      if (grad_Aup.Height() != 0)
      {
         MFEM_VERIFY(grad_Aup.Height() == a_dofs_size &&
                     grad_Aup.Width() == d_dofs_size,
                     "The (0,1) element gradient block is "
                     << grad_Aup.Height() << "x" << grad_Aup.Width()
                     << ", expected " << a_dofs_size << "x" << d_dofs_size);
         if (Bnl_data.Size() != Bf_offsets.Last())
         {
            Bnl_data.SetSize(Bf_offsets.Last());
            Bnl_data = 0.;
         }
         DenseMatrix Bnl(&Bnl_data[Bf_offsets[el]], a_dofs_size, d_dofs_size);
         Bnl = grad_Aup;
         Bnl_empty = false;
      }
      else if (!Bnl_empty)
      {
         DenseMatrix Bnl(&Bnl_data[Bf_offsets[el]], a_dofs_size, d_dofs_size);
         Bnl = 0.;
      }
   }
   else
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

   if (m_nlfi_u)
   {
      DenseMatrix grad_A;
      m_nlfi_u->AssembleElementGrad(*fe_u, *Tr, u_l, grad_A);
      A += grad_A;
   }
   else if (!A_empty && lop_type != LocalOpType::PotNL)
   {
      DenseMatrix A_lin(const_cast<real_t*>(&Af_lin_data[Af_offsets[el]]),
                        a_dofs_size, a_dofs_size);
      A += A_lin;
   }

   if (m_nlfi_p)
   {
      DenseMatrix grad_D;
      m_nlfi_p->AssembleElementGrad(*fe_p, *Tr, p_l, grad_D);
      D += grad_D;
   }
   else if (!D_empty && lop_type != LocalOpType::FluxNL)
   {
      DenseMatrix D_lin(&Df_lin_data[Df_offsets[el]], d_dofs_size, d_dofs_size);
      D += D_lin;
   }

   if (c_nlfi_p)
   {
      //bp += E x
      for (int f = 0; f < faces.Size(); f++)
      {
         const Vector &x_f = x_l.GetBlock(f);

         FaceElementTransformations *FTr = GetFaceTransformation(faces[f]);

         if (FTr->Elem2No >= 0)
         {
            //interior
            AssembleHDGGrad(el, FTr, *c_nlfi_p, x_f, p_l);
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
                               p_l);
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

         FaceElementTransformations *FTr = GetFaceTransformation(faces[f]);

         if (FTr->Elem2No >= 0)
         {
            //interior
            AssembleHDGGrad(el, FTr, *c_nlfi, x_f, u_l, p_l);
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
                               u_l, p_l);
            }
         }
      }
   }

#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_GRAD_MAT
   if (lop_type != LocalOpType::PotNL)
   {
      // Decompose A
      LU_A.Factor(a_dofs_size);
   }

   if (lop_type != LocalOpType::FluxNL)
   {
      // Construct Schur complement
      const DenseMatrix B(const_cast<real_t*>(&Bf_data[Bf_offsets[el]]),
                          d_dofs_size, a_dofs_size);
      DenseMatrix AiBt(a_dofs_size, d_dofs_size);

      AiBt.Transpose(B);
      if (!bsym) { AiBt.Neg(); }
      LU_A.Solve(AiBt.Height(), AiBt.Width(), AiBt.GetData());
      mfem::AddMult(B, AiBt, D);

      // Decompose Schur complement
      LUFactors LU_S(D.GetData(), &Df_ipiv[Df_f_offsets[el]]);

      LU_S.Factor(d_dofs_size);
   }
   else
   {
      MFEM_ABORT("Not implemented");
   }
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_GRAD_MAT
}

void MixedSystemHybridization::AssembleHDGGrad(
   int el, FaceElementTransformations *FTr, NonlinearFormIntegrator &nlfi,
   const Vector &x_f, const Vector &p_l) const
{
   const int f = FTr->Face->ElementNo;
   const FiniteElement *fe_c = TraceFE(f);
   const FiniteElement *fe_p = fes_p.GetFE(el);
   const int d_dofs_size = Df_f_offsets[el+1] - Df_f_offsets[el];
   const int c_dofs_size = x_f.Size();

   int type = NonlinearFormIntegrator::HDGFaceType::ELEM
              | NonlinearFormIntegrator::HDGFaceType::TRACE
              | NonlinearFormIntegrator::HDGFaceType::CONSTR
              | NonlinearFormIntegrator::HDGFaceType::FACE;

   if (FTr->Elem1No != el) { type |= 1; }

   DenseMatrix elmat;

   nlfi.AssembleHDGFaceGrad(type, *fe_c, *fe_p, *FTr, x_f, p_l, elmat);

   // assemble D element matrices
   DenseMatrix D(&Df_data[Df_offsets[el]], d_dofs_size, d_dofs_size);
   DenseMatrix elmat_D;
   elmat_D.CopyMN(elmat, d_dofs_size, d_dofs_size, 0, 0);
   D += elmat_D;

   // assemble E constraint
   /* **The second element's block starts after the FIRST element's, so the
      stride is element 1's potential dof count and not this element's.** They
      are equal whenever the two neighbours carry the same degree, which is
      every configuration in this tree but a `p`-adaptive one -- so this was
      invisible until element degrees could differ. AllocEG() sizes the face
      at `c_size * (d_size(el1) + d_size(el2))` and GetEFaceMatrix() reads the
      second block at `d_size(el1) * c_size`; a writer that strides by its own
      size disagrees with both. Taken from the accessors rather than
      recomputed, so there is one place that knows the layout. */
   const int side = (FTr->Elem1No == el) ? 0 : 1;
   DenseMatrix E_f;
   GetEFaceMatrix(f, side, E_f);
   E_f.CopyMN(elmat, d_dofs_size, c_dofs_size, 0, d_dofs_size);

   // assemble G constraint
   DenseMatrix G_f;
   GetGFaceMatrix(f, side, G_f);
   G_f.CopyMN(elmat, c_dofs_size, d_dofs_size, d_dofs_size, 0);

   // assemble H matrix
   DenseMatrix H_f(&H_data[H_offsets[f]], c_dofs_size, c_dofs_size);
   DenseMatrix elmat_H;
   elmat_H.CopyMN(elmat, c_dofs_size, c_dofs_size, d_dofs_size, d_dofs_size);
   H_f += elmat_H;
}

void MixedSystemHybridization::AssembleHDGGrad(
   int el, FaceElementTransformations *FTr, BlockNonlinearFormIntegrator &nlfi,
   const Vector &x_f, const Vector &u_l, const Vector &p_l) const
{
   const int f = FTr->Face->ElementNo;
   const FiniteElement *fe_c = TraceFE(f);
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
   // E and G are written, not accumulated. Only H is reset between gradient
   // evaluations -- it takes a contribution from each side of a face -- while
   // E and G hold one block per face and side, and every other writer in this
   // file overwrites them. Accumulating here made GetGradient depend on how
   // many times it had been called: the second Newton step of a hybridized
   // nonlinear system got a doubled E and G, and the iteration diverged.
   // Through the accessors, for the reason on the scalar overload above: the
   // second element's block is offset by ELEMENT 1's potential dof count, and
   // an offset spelled out here would be a second place to get it wrong.
   const int side = (FTr->Elem1No == el) ? 0 : 1;
   DenseMatrix E_f;
   GetEFaceMatrix(f, side, E_f);
   if (elmat_E.Height() != 0)
   {
      E_f.CopyMN(elmat_E, d_dofs_size, c_dofs_size, 0, 0);
   }

   // assemble G constraint
   DenseMatrix G_f;
   GetGFaceMatrix(f, side, G_f);
   if (elmat_G.Height() != 0)
   {
      G_f.CopyMN(elmat_G, c_dofs_size, d_dofs_size, 0, 0);
   }

   // assemble H matrix
   DenseMatrix H_f(&H_data[H_offsets[f]], c_dofs_size, c_dofs_size);
   if (elmat_H.Height() != 0) { H_f += elmat_H; }
}

void MixedSystemHybridization::ReduceRHS(const BlockVector &b_t,
                                         Vector &b_tr) const
{
   const Operator *tr_cP = NULL;

   if (IsNonlinear())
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
         const Operator *tr_P = GetTraceProlongation();
         if (b_tr.Size() != tr_P->Width())
         {
            b_tr.SetSize(tr_P->Width());
            b_tr = 0.;
         }
      }
      else if ((tr_cP = GetTraceProlongationMatrix()))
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

   if (!ParallelC() && !(tr_cP = GetTraceProlongationMatrix()))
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
   Vector b_rl;
   Array<int> c_dofs;
   Array<int> faces;
   Vector bu_l, bp_l, u_l, p_l;
   Array<int> u_vdofs, p_dofs;

   for (int el = 0; el < NE; el++)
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

      //-A^-1 bu - A^-1 B^T S^-1 B A^-1 bu
      MultInv(el, bu_l, bp_l, u_l, p_l);
      u_l.Neg();
      p_l.Neg();

      GetElementFaces(el, faces);

      // Mult C u + G p
      for (int f = 0; f < faces.Size(); f++)
      {
         int el1, el2;
         fes.GetMesh()->GetFaceElements(faces[f], &el1, &el2);
         DenseMatrix Ct_l;
         GetCtFaceMatrix(faces[f], el1 != el, Ct_l);

         b_rl.SetSize(Ct_l.Width());
         Ct_l.MultTranspose(u_l, b_rl);

         if (c_bfi_p)
         {
            DenseMatrix G;
            GetGFaceMatrix(faces[f], el1 != el, G);

            G.AddMult(p_l, b_rl);
         }

         TraceVDofs(faces[f], c_dofs);
         b_r.AddElementVector(c_dofs, b_rl);
      }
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
      const Operator *tr_P = GetTraceProlongation();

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
      const FiniteElement *c_fe = TraceFE(f);
      const IntegrationRule &nodes = c_fe->GetNodes();
      TraceVDofs(f, c_vdofs);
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

void MixedSystemHybridization::ComputeSolution(const BlockVector &b_t,
                                               const Vector &sol_tr, BlockVector &sol_t) const
{
   if (IsNonlinear())
   {
      ParMultNL(MultNlMode::Sol, b_t, sol_tr, sol_t);
      return;
   }

   Vector sol_r;
   if (!ParallelC())
   {
      const SparseMatrix *tr_cP = GetTraceProlongationMatrix();
      if (!tr_cP)
      {
         sol_r.SetDataAndSize(sol_tr.GetData(), sol_tr.Size());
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
      GetTraceProlongation()->Mult(sol_tr, sol_r);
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
   Vector sol_rl;
   Array<int> c_dofs;
   Array<int> faces;
   Vector bu_l, bp_l, u_l, p_l;
   Array<int> u_vdofs, p_dofs;

   for (int el = 0; el < NE; el++)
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

         TraceVDofs(faces[f], c_dofs);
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
      MultInv(el, bu_l, bp_l, u_l, p_l);
      if (local_refinement) { RefineLocalSolve(el, bu_l, bp_l, u_l, p_l); }

      u.SetSubVector(u_vdofs, u_l);
      p.SetSubVector(p_dofs, p_l);
   }

   if (!ParallelU())
   {
      const Operator *cR = fes.GetConformingRestriction();
      if (cR)
      {
         cR->Mult(u, sol_t.GetBlock(0));
      }
   }
   else
   {
      fes.GetRestrictionOperator()->Mult(u, sol_t.GetBlock(0));
   }
}

void MixedSystemHybridization::ReconstructTotalFlux(
   const BlockVector &sol, const Vector &x, total_flux_fun ut_fx,
   GridFunction &ut) const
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

   /* **The face loop below writes only FACE DOFs, and an RT total flux has
      interior ones too.** GridFunction::SetSpace() sizes without
      initialising, so those were whatever the allocation held. It reproduces
      to every printed digit here over six runs -- a fresh mmap is zero-filled,
      so a first-touch allocation reads as zero deterministically -- and that
      is luck of the allocator rather than a contract. Zeroed so the interior
      is defined; it cannot move a number on this path, which is the check
      that it was reading zero all along. */
   ut = 0.;

   const int nfaces = mesh->GetNumFaces();
   Array<int> f_2_b = mesh->GetFaceToBdrElMap();
   Array<int> vdofs_ut, vdofs_xf, vdofs1, vdofs2, dofs1, dofs2;
   // Ct1 and Ct2 are made to *reference* the stored constraint blocks by
   // GetCtFaceMatrix(), so nothing may be assembled into them: a DenseMatrix
   // that already has the right shape keeps the pointer it was reset to, and
   // the write lands in Ct_data. Ct_own is where every path that writes a
   // constraint matrix puts it.
   DenseMatrix Ct_l, Ct1, Ct2, Ct_own, Mf;
   Vector u1, u2, p1, p2, xf, bf, bf1, bf2, ut_f;
   MassIntegrator fbfi;
   DenseMatrixInverse Mfi;

   for (int f = 0; f < nfaces; f++)
   {
      fes_ut.GetFaceVDofs(f, vdofs_ut);
      /* MFEM_VERIFY, not MFEM_ASSERT, and the difference cost a session. An
         assert is compiled out of a release build, so a caller who supplied a
         total flux space of the wrong degree got no word of it here and
         aborted forty lines below inside DenseMatrixInverse::Factor with
         "DenseMatrix is not square" -- a message that names neither space and
         sent the last reader looking in MixedSystemForm. The contract is exactly
         this line: @a ut carries one value per trace DOF. */
      MFEM_VERIFY(vdofs_ut.Size() == TraceFE(f)->GetDof() * c_fes.GetVDim(),
                  "The total flux space must match the trace: face " << f
                  << " has " << vdofs_ut.Size() << " total-flux VDOFs against "
                  << TraceFE(f)->GetDof() * c_fes.GetVDim()
                  << " trace DOFs. Build it at the CONSTRAINT space's face "
                  "degree, not the flux space's.");
      bf.SetSize(vdofs_ut.Size());
      ut_f.SetSize(vdofs_ut.Size());

      FaceElementTransformations *ftr = mesh->GetFaceElementTransformations(f);
      const FiniteElement *fe_c = TraceFE(f);

#ifdef MFEM_USE_MPI
      if (pmesh && pmesh->FaceIsTrueInterior(f) && ftr->Elem2No < 0)
      {
         // we do not store face neighbor constraint matrices so we must
         // integrate here over the face
         const FiniteElement *fe1 = fes.GetFE(ftr->Elem1No);
         const int nbr_el = -1 - ftr->Elem2No;
         const FiniteElement *fe2 = pfes->GetFaceNbrFE(nbr_el);
         ftr = pmesh->GetSharedFaceTransformationsByLocalIndex(f);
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
         TraceVDofs(f, vdofs_xf);
         x.GetSubVector(vdofs_xf, xf);

         const FiniteElement *fe1_p = fes_p.GetFE(ftr->Elem1No);
         const FiniteElement *face_fe = TraceFE(f);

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
      if (ftr->Elem2No < 0 && (!boundary_constraint_pot_integs.empty() ||
                               !boundary_constraint_pot_nonlin_integs.empty()))
      {
         constexpr int type = NonlinearFormIntegrator::HDGFaceType::CONSTR
                              | NonlinearFormIntegrator::HDGFaceType::FACE;

         const FiniteElement *fe_p = fes_p.GetFE(ftr->Elem1No);
         const FiniteElement *face_fe = TraceFE(f);

         fes_p.GetElementVDofs(ftr->Elem1No, dofs1);
         sol_p.GetSubVector(dofs1, p1);
         TraceVDofs(f, vdofs_xf);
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
      fbfi.AssembleElementMatrix2(*fes_ut.GetFaceElement(f), *fe_c,
                                  *ftr, Mf);

      Mfi.Factor(Mf);
      Mfi.Mult(bf, ut_f);
      if (ftr->Elem2No >= 0)
      {
         // the face term should be double integrated to account for both sides
         // so divide the values by two after inversion
         ut_f *= .5;
      }

      ut.SetSubVector(vdofs_ut, ut_f);
   }

   if (fes_ut.FEColl()->GetOrder() <= 1) { return; }

   //element interior

   const int dim = mesh->Dimension();
   VectorFEMassIntegrator Mut;
   Array<int> vdofs, dofs, vdofs_ut_b, vdofs_ut_i;
   DenseMatrix Mut_z, Mut_zi;
   DenseMatrix vshape_u, vshape_ut;
   // The potential is per equation, so the value handed to the flux law is a
   // vector of neq entries rather than a number -- one field is the case
   // neq == 1, not the only case.
   const int neq_p = fes_p.GetVDim();
   Vector shape_u, shape_ut, shape_p, u_q(dim), ut_q(dim), p_q(neq_p);
   Vector u_z, p_z, b_z, b_zi, ut_zb, ut_zi;
   DenseMatrixInverse Muti_zi;

   for (int z = 0; z < fes.GetNE(); z++)
   {
      const FiniteElement *fe_ut = fes_ut.GetFE(z);
      const FiniteElement *fe_u = fes.GetFE(z);
      const FiniteElement *fe_p = fes_p.GetFE(z);

      ElementTransformation *Tr = mesh->GetElementTransformation(z);

      fes.GetElementVDofs(z, vdofs);
      sol_u.GetSubVector(vdofs, u_z);

      fes_p.GetElementVDofs(z, dofs);
      sol_p.GetSubVector(dofs, p_z);

      fes_ut.GetElementVDofs(z, vdofs_ut);
      const int nvdofs = vdofs_ut.Size();

      //integrate rhs

      if (fe_u->GetRangeType() == FiniteElement::VECTOR)
      {
         vshape_u.SetSize(vdofs.Size(), dim);
      }
      else
      {
         shape_u.SetSize(fe_u->GetDof());
      }
      // One scalar shape per potential dof; the equations share it, which is
      // why this is GetDof() and not the vdof count that fills p_z.
      shape_p.SetSize(fe_p->GetDof());
      vshape_ut.SetSize(nvdofs, dim);
      shape_ut.SetSize(nvdofs);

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

         if (fe_u->GetRangeType() == FiniteElement::VECTOR)
         {
            fe_u->CalcVShape(*Tr, vshape_u);
            vshape_u.MultTranspose(u_z, u_q);
         }
         else
         {
            fe_u->CalcPhysShape(*Tr, shape_u);
            DenseMatrix u_zm(u_z.GetData(), shape_u.Size(), dim);
            u_zm.MultTranspose(shape_u, u_q);
         }

         fe_p->CalcShape(ip, shape_p);
         // p_z holds the element's potential vdofs, equation-major under
         // byNODES, so this reshape gives one value per equation.
         const DenseMatrix p_zm(p_z.GetData(), shape_p.Size(), neq_p);
         p_zm.MultTranspose(shape_p, p_q);

         ut_fx(*Tr, u_q, p_q, ut_q);

         fe_ut->CalcVShape(*Tr, vshape_ut);
         vshape_ut.Mult(ut_q, shape_ut);

         const real_t w = ip.weight * Tr->Weight();
         b_z.Add(w, shape_ut);
      }

      //assemble mass matrix

      Mut.AssembleElementMatrix(*fe_ut, *Tr, Mut_z);

      //eliminate boundary rows

      const int nidofs = fes_ut.GetNumElementInteriorDofs(z);
      const int nbdofs = nvdofs - nidofs;
      vdofs_ut_b.MakeRef(vdofs_ut.GetData(), nbdofs);
      ut.GetSubVector(vdofs_ut_b, ut_zb);

      for (int j = 0; j < nbdofs; j++)
      {
         for (int i = 0; i < nidofs; i++)
         {
            b_z(i+nbdofs) -= Mut_z(i+nbdofs,j) * ut_zb(j);
         }
      }

      Mut_zi.CopyMN(Mut_z, nidofs, nidofs, nbdofs, nbdofs);

      //solve for the interior dofs

      Muti_zi.Factor(Mut_zi);
      ut_zi.SetSize(Mut_zi.Width());
      b_zi.MakeRef(b_z, nbdofs, nidofs);
      Muti_zi.Mult(b_zi, ut_zi);

      vdofs_ut_i.MakeRef(vdofs_ut.GetData()+nbdofs, nidofs);
      ut.SetSubVector(vdofs_ut_i, ut_zi);
   }
}

void MixedSystemHybridization::Reset()
{
   Hybridization::Reset();
   bfin = false;
   He.reset();
   pHe.Clear();
   Grad.reset();
   pGrad.Clear();

   A_empty = true;
   Af_data = 0.;
   Bf_data = 0.;
   if (Df_data.Size())
   {
      Df_data = 0.;
      D_empty = true;
   }
#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
   Ae_data = 0.;
   Be_data = 0.;
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_ELIM_BCS
}

#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_GRAD_MAT
void MixedSystemHybridization::Gradient::Mult(const Vector &x, Vector &y) const
{
   //note that rhs is not used, it is only a dummy
   // ParMultNL(), for the reason on MixedSystemHybridization::Mult().
   dh.ParMultNL(MultNlMode::GradMult, dh.mixed_system_rhs, x, y);
}
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_GRAD_MAT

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

#ifdef MFEM_MIXED_SYSTEM_HYBRIDIZATION_GRAD_MAT
   //assemble gradient matrix
   dh.Grad.reset();
   pGrad.SetType(dh.pH.Type());
   dh.ComputeParH(ComputeHMode::Gradient, dh.Grad, pGrad);
   if (dh.ess_tdof_list.Size() > 0)
   {
      // Rows and columns here, hypre offering no rows-with-unit-diagonal; the
      // extra column elimination is harmless for the same reason the serial
      // path can skip it.
      delete pGrad.As<HypreParMatrix>()->EliminateRowsCols(dh.ess_tdof_list);
   }
#else
   //construct gradient operator
   pGrad.Reset(new ParGradient(dh));
#endif
   return *pGrad;
}

#ifndef MFEM_MIXED_SYSTEM_HYBRIDIZATION_GRAD_MAT
void MixedSystemHybridization::ParGradient::Mult(const Vector &x,
                                                 Vector &y) const
{
   //note that rhs is not used, it is only a dummy
   dh.ParMultNL(MultNlMode::GradMult, dh.mixed_system_rhs, x, y);
}
#endif //MFEM_MIXED_SYSTEM_HYBRIDIZATION_GRAD_MAT
#endif // MFEM_USE_MPI

MixedSystemHybridization::LocalNLOperator::LocalNLOperator(
   const MixedSystemHybridization &dh_, int el_, const BlockVector &trps_,
   const Array<int> &faces_)
   : dh(dh_), el(el_), trps(trps_), faces(faces_),
     a_dofs_size(dh.Af_f_offsets[el+1] - dh.Af_f_offsets[el]),
     d_dofs_size(dh.Df_f_offsets[el+1] - dh.Df_f_offsets[el]),
     B(const_cast<real_t*>(&dh.Bf_data[dh.Bf_offsets[el]]),
       d_dofs_size, a_dofs_size),
     Bt(B), offsets({0, a_dofs_size, a_dofs_size+d_dofs_size}), grad(offsets)
{
   width = height = a_dofs_size + d_dofs_size;

   fe_u = dh.fes.GetFE(el);
   fe_p = dh.fes_p.GetFE(el);

   const Mesh *mesh = dh.fes.GetMesh();

   // element transformation
   Tr = new IsoparametricTransformation();
   if (faces.Size() <= 0)
   {
      mesh->GetElementTransformation(el, Tr);
   }

   // face transformations
   FTrs.resize(faces.Size());
   NbrTrs.resize(faces.Size());
   for (int f = 0; f < faces.Size(); f++)
   {
      FaceElementTransformations *&FTr = FTrs[f];
      FTr = new FaceElementTransformations();
      mesh->GetFaceElementTransformations(faces[f], *FTr, *Tr, *Tr, 0);
      IsoparametricTransformation *Tr1, *Tr2;
      if (FTr->Elem2No >= 0)
      {
         NbrTrs[f] = new IsoparametricTransformation();
         if (FTr->Elem1No == el)
         {
            Tr1 = Tr;
            Tr2 = NbrTrs[f];
         }
         else
         {
            Tr1 = NbrTrs[f];
            Tr2 = Tr;
         }

         mesh->GetFaceElementTransformations(faces[f], *FTr, *Tr1, *Tr2);
      }
#ifdef MFEM_USE_MPI
      else if (dh.ParallelC() &&
               dh.c_pfes->GetParMesh()->FaceIsTrueInterior(faces[f]))
      {
         NbrTrs[f] = new IsoparametricTransformation();
         if (FTr->Elem1No == el)
         {
            Tr1 = Tr;
            Tr2 = NbrTrs[f];
         }
         else
         {
            Tr1 = NbrTrs[f];
            Tr2 = Tr;
         }

         dh.c_pfes->GetParMesh()->GetSharedFaceTransformationsByLocalIndex(faces[f],
                                                                           *FTr, *Tr1, *Tr2);
      }
#endif
      else
      {
         NbrTrs[f] = NULL;
         Tr1 = Tr2 = Tr;

         mesh->GetFaceElementTransformations(faces[f], *FTr, *Tr1, *Tr2, 21);
      }
   }
}

MixedSystemHybridization::LocalNLOperator::~LocalNLOperator()
{
   delete Tr;
   for (int f = 0; f < faces.Size(); f++)
   {
      delete FTrs[f];
      delete NbrTrs[f];
   }
}

void MixedSystemHybridization::LocalNLOperator::AddMultBlock(const Vector &u_l,
                                                             const Vector &p_l, Vector &bu, Vector &bp) const
{
   if (dh.m_nlfi)
   {
      //element contribution
      Array<const FiniteElement*> fe_arr({fe_u, fe_p});
      Array<const Vector*> x_arr({&u_l, &p_l});
      Array<Vector*> y_arr({&Au, &Dp});

      dh.m_nlfi->AssembleElementVector(fe_arr, *Tr, x_arr, y_arr);
      if (Au.Size() != 0) { bu += Au; }
      if (Dp.Size() != 0) { bp += Dp; }
   }

   if (dh.c_nlfi)
   {
      //face contribution
      Array<const FiniteElement*> fe_arr({fe_u, fe_p});
      Array<const Vector*> x_arr({&u_l, &p_l});
      Array<Vector*> y_arr({&Au, &Dp, (Vector*)NULL});

      for (int f = 0; f < faces.Size(); f++)
      {
         FaceElementTransformations *FTr = FTrs[f];

         int type = BlockNonlinearFormIntegrator::HDGFaceType::ELEM
                    | BlockNonlinearFormIntegrator::HDGFaceType::TRACE;

         const Vector &trp_f = trps.GetBlock(f);

         if (FTr->Elem2No >= 0)
         {
            //interior
            if (FTr->Elem1No != el) { type |= 1; }

            dh.c_nlfi->AssembleHDGFaceVector(type, *dh.TraceFE(faces[f]),
                                             fe_arr, *FTr, trp_f, x_arr, y_arr);

            if (Au.Size() != 0) { bu += Au; }
            if (Dp.Size() != 0) { bp += Dp; }
         }
         else
         {
            //boundary
            const int bdr_attr = dh.fes.GetMesh()->GetBdrAttribute(dh.f_2_b[faces[f]]);

            for (size_t i = 0; i < dh.boundary_constraint_nonlin_integs.size(); i++)
            {
               if (dh.boundary_constraint_nonlin_integs_marker[i]
                   && (*dh.boundary_constraint_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

               dh.boundary_constraint_nonlin_integs[i]->AssembleHDGFaceVector(type,
                                                                              *dh.TraceFE(faces[f]),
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
   else if (!dh.D_empty)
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
         FaceElementTransformations *FTr = FTrs[f];

         int type = NonlinearFormIntegrator::HDGFaceType::ELEM
                    | NonlinearFormIntegrator::HDGFaceType::TRACE;

         const Vector &trp_f = trps.GetBlock(f);

         if (FTr->Elem2No >= 0)
         {
            //interior
            if (FTr->Elem1No != el) { type |= 1; }

            dh.c_nlfi_p->AssembleHDGFaceVector(type, *dh.TraceFE(faces[f]),
                                               *fe_p, *FTr, trp_f, p_l, DpEx);

            bp += DpEx;
         }
         else
         {
            //boundary
            const int bdr_attr = dh.fes.GetMesh()->GetBdrAttribute(dh.f_2_b[faces[f]]);

            for (size_t i = 0; i < dh.boundary_constraint_pot_nonlin_integs.size(); i++)
            {
               if (dh.boundary_constraint_pot_nonlin_integs_marker[i]
                   && (*dh.boundary_constraint_pot_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

               dh.boundary_constraint_pot_nonlin_integs[i]->AssembleHDGFaceVector(type,
                                                                                  *dh.TraceFE(faces[f]),
                                                                                  *fe_p, *FTr, trp_f, p_l, DpEx);

               bp += DpEx;
            }
         }
      }
   }
}

void MixedSystemHybridization::LocalNLOperator::AddGradBlock(const Vector &u_l,
                                                             const Vector &p_l, DenseMatrix &gA, DenseMatrix &gD) const
{
   if (dh.m_nlfi)
   {
      //element contribution
      DenseMatrix gA, gD, gAup;
      Array<const FiniteElement*> fe_arr({fe_u, fe_p});
      Array<const Vector*> x_arr({&u_l, &p_l});
      Array2D<DenseMatrix*> grad_arr(2,2);
      grad_arr = NULL;
      grad_arr(0,0) = &gA;
      grad_arr(0,1) = &gAup;
      grad_arr(1,1) = &gD;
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
      DenseMatrix gA, gD;
      Array<const FiniteElement*> fe_arr({fe_u, fe_p});
      Array<const Vector*> x_arr({&u_l, &p_l});
      Array2D<DenseMatrix*> grad_arr(3,3);
      grad_arr = NULL;
      grad_arr(0,0) = &gA;
      grad_arr(1,1) = &gD;

      for (int f = 0; f < faces.Size(); f++)
      {
         FaceElementTransformations *FTr = FTrs[f];

         int type = BlockNonlinearFormIntegrator::HDGFaceType::ELEM;

         const Vector &trp_f = trps.GetBlock(f);

         if (FTr->Elem2No >= 0)
         {
            //interior
            if (FTr->Elem1No != el) { type |= 1; }

            dh.c_nlfi->AssembleHDGFaceGrad(type, *dh.TraceFE(faces[f]),
                                           fe_arr, *FTr, trp_f, x_arr, grad_arr);

            if (gA.Height() != 0) { grad_A += gA; }
            if (gD.Height() != 0) { grad_D += gD; }
         }
         else
         {
            //boundary
            const int bdr_attr = dh.fes.GetMesh()->GetBdrAttribute(dh.f_2_b[faces[f]]);

            for (size_t i = 0; i < dh.boundary_constraint_nonlin_integs.size(); i++)
            {
               if (dh.boundary_constraint_nonlin_integs_marker[i]
                   && (*dh.boundary_constraint_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

               dh.boundary_constraint_nonlin_integs[i]->AssembleHDGFaceGrad(type,
                                                                            *dh.TraceFE(faces[f]),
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

void MixedSystemHybridization::LocalNLOperator::AddGradA(const Vector &u_l,
                                                         DenseMatrix &grad) const
{
   //grad += A
   if (dh.m_nlfi_u)
   {
      DenseMatrix grad_A;
      dh.m_nlfi_u->AssembleElementGrad(*fe_u, *Tr, u_l, grad_A);
      grad += grad_A;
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
      DenseMatrix grad_D;
      dh.m_nlfi_p->AssembleElementGrad(*fe_p, *Tr, p_l, grad_D);
      grad += grad_D;
   }
   else if (!dh.D_empty)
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
         FaceElementTransformations *FTr = FTrs[f];

         int type = NonlinearFormIntegrator::HDGFaceType::ELEM;

         const Vector &trp_f = trps.GetBlock(f);

         if (FTr->Elem2No >= 0)
         {
            //interior
            if (FTr->Elem1No != el) { type |= 1; }

            dh.c_nlfi_p->AssembleHDGFaceGrad(type, *dh.TraceFE(faces[f]),
                                             *fe_p, *FTr, trp_f, p_l, grad_Df);

            grad += grad_Df;
         }
         else
         {
            //boundary
            const int bdr_attr = dh.fes.GetMesh()->GetBdrAttribute(dh.f_2_b[faces[f]]);

            for (size_t i = 0; i < dh.boundary_constraint_pot_nonlin_integs.size(); i++)
            {
               if (dh.boundary_constraint_pot_nonlin_integs_marker[i]
                   && (*dh.boundary_constraint_pot_nonlin_integs_marker[i])[bdr_attr-1] == 0) { continue; }

               dh.boundary_constraint_pot_nonlin_integs[i]->AssembleHDGFaceGrad(type,
                                                                                *dh.TraceFE(faces[f]),
                                                                                *fe_p, *FTr, trp_f, p_l, grad_Df);

               grad += grad_Df;
            }
         }
      }
   }
}

void MixedSystemHybridization::LocalNLOperator::Mult(const Vector &x,
                                                     Vector &y) const
{
   MFEM_ASSERT(x.Size() == Width() && y.Size() == Height(), "Incompatible size");

   const BlockVector x_l(const_cast<Vector&>(x), offsets);
   const Vector &u_l = x_l.GetBlock(0);
   const Vector &p_l = x_l.GetBlock(1);
   BlockVector b(y, offsets);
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

   const BlockVector x_l(const_cast<Vector&>(x), offsets);
   const Vector &u_l = x_l.GetBlock(0);
   const Vector &p_l = x_l.GetBlock(1);

   grad_A.SetSize(a_dofs_size);
   grad_D.SetSize(d_dofs_size);
   grad_A = 0.;
   grad_D = 0.;
   grad_Aup.SetSize(0, 0);

   //block
   AddGradBlock(u_l, p_l, grad_A, grad_D);

   //A
   AddGradA(u_l, grad_A);
   grad.SetDiagonalBlock(0, &grad_A);

   //B
   grad.SetBlock(1, 0, &const_cast<DenseMatrix&>(B));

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
   const BlockVector &trps_, const Array<int> &faces_)
   : LocalNLOperator(dh_, el_, trps_, faces_), bp(bp_),
     LU_D(&dh.Df_data[dh.Df_offsets[el]], &dh.Df_ipiv[dh.Df_f_offsets[el]])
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
   const BlockVector &trps_, const Array<int> &faces_)
   : LocalNLOperator(dh_, el_, trps_, faces_), bu(bu_),
     LU_A(&dh.Af_data[dh.Af_offsets[el]], &dh.Af_ipiv[dh.Af_f_offsets[el]])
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

   SolveU(p_l, u_l);

   //bp = B u
   B.Mult(u_l, bp);

   AddMultDE(p_l, bp);
}

Operator &MixedSystemHybridization::LocalPotNLOperator::GetGradient(
   const Vector &p_l) const
{
   MFEM_ASSERT(p_l.Size() == d_dofs_size, "Incompatible size");

   SolveU(p_l, u_l);

   //grad = B A^-1 B^T
   DenseMatrix BAi = B;

   LU_A.RightSolve(a_dofs_size, d_dofs_size, BAi.GetData());
   grad_D.SetSize(d_dofs_size);
   MultABt(BAi, B, grad_D);
   if (!dh.bsym) { grad_D.Neg(); }

   //grad += D
   AddGradDE(p_l, grad_D);

   return grad_D;
}

} // namespace mfem
