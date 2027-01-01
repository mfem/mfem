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

#include "hybridization.hpp"
#include "hybridization_ext.hpp"
#include "gridfunc.hpp"

#ifdef MFEM_USE_MPI
#include "pfespace.hpp"
#endif

#include <map>

// uncomment next line for debugging: write C and P to file
// #define MFEM_DEBUG_HYBRIDIZATION_CP
#ifdef MFEM_DEBUG_HYBRIDIZATION_CP
#include <fstream>
#endif

namespace mfem
{

Hybridization::Hybridization(FiniteElementSpace *fespace,
                             FiniteElementSpace *c_fespace)
   : fes(*fespace), c_fes(*c_fespace)
{
#ifdef MFEM_USE_MPI
   pH.SetType(Operator::Hypre_ParCSR);
#endif
}

Hybridization::~Hybridization()
{
   if (!extern_bdr_constr_integs)
   {
      for (size_t k=0; k < boundary_constraint_integs.size(); k++)
      { delete boundary_constraint_integs[k]; }
   }
}

void Hybridization::EnableDeviceExecution()
{
   ext.reset(new HybridizationExtension(*this));
}

void Hybridization::ConstructC()
{
   const int num_hat_dofs = hat_offsets.Last();
   Array<int> vdofs, vdofs2, c_vdofs;

#if defined(MFEM_USE_DOUBLE)
   constexpr real_t mtol = 1e-12;
#elif defined(MFEM_USE_SINGLE)
   constexpr real_t mtol = 4e-6;
#else
#error "Only single and double precision are supported!"
   constexpr real_t mtol = 1.;
#endif

   int c_num_face_nbr_dofs = 0;
#ifdef MFEM_USE_MPI
   ParFiniteElementSpace *c_pfes = dynamic_cast<ParFiniteElementSpace*>(&c_fes);
   ParMesh *pmesh = c_pfes ? c_pfes->GetParMesh() : NULL;
   HYPRE_BigInt num_shared_slave_faces = 0, glob_num_shared_slave_faces = 0;
   if (c_pfes)
   {
      if (pmesh->Nonconforming())
      {
         const int dim = pmesh->Dimension();
         const NCMesh::NCList &shared = pmesh->pncmesh->GetSharedList(dim-1);
         num_shared_slave_faces = (HYPRE_BigInt) shared.slaves.Size();
         MPI_Allreduce(&num_shared_slave_faces, &glob_num_shared_slave_faces, 1,
                       HYPRE_MPI_BIG_INT, MPI_SUM, pmesh->GetComm());
         MFEM_ASSERT(glob_num_shared_slave_faces%2 == 0, "");
         glob_num_shared_slave_faces /= 2;
         if (glob_num_shared_slave_faces)
         {
            c_pfes->ExchangeFaceNbrData();
            c_num_face_nbr_dofs = c_pfes->GetFaceNbrVSize();
         }
#ifdef MFEM_DEBUG_HERE
         MFEM_WARNING('[' << c_pfes->GetMyRank() <<
                      "] num_shared_slave_faces = " << num_shared_slave_faces
                      << ", glob_num_shared_slave_faces = "
                      << glob_num_shared_slave_faces
                      << "\n   num_face_nbr_dofs = " << c_num_face_nbr_dofs
                      << ", num_shared_faces = " << pmesh->GetNSharedFaces());
#undef MFEM_DEBUG_HERE
#endif
      }
   }
#endif

   const int c_vsize = c_fes.GetVSize();
   Ct.reset(new SparseMatrix(num_hat_dofs, c_vsize + c_num_face_nbr_dofs));

   if (c_bfi)
   {
      const int skip_zeros = 1;
      DenseMatrix elmat;
      FaceElementTransformations *FTr;
      Mesh *mesh = fes.GetMesh();
      int num_faces = mesh->GetNumFaces();
      for (int i = 0; i < num_faces; i++)
      {
         FTr = mesh->GetInteriorFaceTransformations(i);
         if (!FTr) { continue; }

         // No constraints between elements of the same block
         if (!ElementBlocks() &&
             el_to_block[FTr->Elem1No] == el_to_block[FTr->Elem2No])
         {
            continue;
         }
         GetElementHatDofs(FTr->Elem1No, vdofs);
         GetElementHatDofs(FTr->Elem2No, vdofs2);
         vdofs.Append(vdofs2);
         c_fes.GetFaceVDofs(i, c_vdofs);
         c_bfi->AssembleFaceMatrix(*c_fes.GetFaceElement(i),
                                   *fes.GetFE(FTr->Elem1No),
                                   *fes.GetFE(FTr->Elem2No),
                                   *FTr, elmat);
         // zero-out small elements in elmat
         elmat.Threshold(mtol * elmat.MaxMaxNorm());
         Ct->AddSubMatrix(vdofs, c_vdofs, elmat, skip_zeros);
      }

      if (!boundary_constraint_integs.empty())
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

            FTr = mesh->GetBdrFaceTransformations(i);
            if (!FTr) { continue; }

            GetElementHatDofs(FTr->Elem1No, vdofs);
            int iface = mesh->GetBdrElementFaceIndex(i);
            c_fes.GetFaceVDofs(iface, c_vdofs);
            face_el = c_fes.GetFaceElement(iface);
            fe1 = fes.GetFE(FTr -> Elem1No);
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
               Ct->AddSubMatrix(vdofs, c_vdofs, elmat, skip_zeros);
            }
         }
      }
#ifdef MFEM_USE_MPI
      if (pmesh)
      {
         // Assemble local contribution to Ct from shared faces
         const int num_shared_faces = pmesh->GetNSharedFaces();
         for (int i = 0; i < num_shared_faces; i++)
         {
            const int face_no = pmesh->GetSharedFace(i);
            const bool ghost_sface = (face_no >= num_faces);
            const FiniteElement *fe, *face_fe;
            if (!ghost_sface)
            {
               FTr = pmesh->GetFaceElementTransformations(face_no);
               MFEM_ASSERT(FTr->Elem2No < 0, "");
               face_fe = c_fes.GetFaceElement(face_no);
               c_fes.GetFaceVDofs(face_no, c_vdofs);
            }
            else
            {
               const int fill2 = false; // only need side "1" data
               FTr = pmesh->GetSharedFaceTransformations(i, fill2);
               face_fe = c_pfes->GetFaceNbrFaceFE(face_no);
               c_pfes->GetFaceNbrFaceVDofs(face_no, c_vdofs);
               FiniteElementSpace::AdjustVDofs(c_vdofs);
               for (int j = 0; j < c_vdofs.Size(); j++)
               {
                  c_vdofs[j] += c_vsize;
               }
            }
            GetElementHatDofs(FTr->Elem1No, vdofs);
            fe = fes.GetFE(FTr->Elem1No);
            c_bfi->AssembleFaceMatrix(*face_fe, *fe, *fe, *FTr, elmat);
            // zero-out small elements in elmat
            elmat.Threshold(mtol * elmat.MaxMaxNorm());
            Ct->AddSubMatrix(vdofs, c_vdofs, elmat, skip_zeros);
         }
         if (glob_num_shared_slave_faces)
         {
            // Convert Ct to parallel and then transpose it:
            Ct->Finalize(skip_zeros);
            HYPRE_BigInt Ct_num_rows = Ct->Height();
            Array<HYPRE_BigInt> Ct_rows;
            Array<HYPRE_BigInt> *offsets[1] = { &Ct_rows };
            pmesh->GenerateOffsets(1, &Ct_num_rows, offsets);
            Array<HYPRE_BigInt> Ct_J(Ct->NumNonZeroElems());
            HYPRE_BigInt c_ldof_offset = c_pfes->GetMyDofOffset();
            const HYPRE_BigInt *c_face_nbr_glob_ldof =
               c_pfes->GetFaceNbrGlobalDofMap();
            int *J = Ct->GetJ();
            for (int i = 0; i < Ct_J.Size(); i++)
            {
               Ct_J[i] = J[i] < c_vsize ?
                         J[i] + c_ldof_offset :
                         c_face_nbr_glob_ldof[J[i] - c_vsize];
            }
            HypreParMatrix pCt(pmesh->GetComm(), Ct->Height(),
                               Ct_rows.Last(), c_pfes->GlobalVSize(),
                               Ct->GetI(), Ct_J.GetData(), Ct->GetData(),
                               Ct_rows, c_pfes->GetDofOffsets());
            Ct_J.DeleteAll();
            pC.reset(pCt.Transpose());
         }
         if (pmesh->Nonconforming())
         {
            // TODO - Construct P_pc directly in the pH format
            P_pc.reset(c_pfes->GetPartialConformingInterpolation());
         }
      }
#endif
      Ct->Finalize(skip_zeros);
   }
   else
   {
      // Check if c_fes is really needed here.
      MFEM_ABORT("TODO: algebraic definition of C");
   }
}

void Hybridization::Init(const Array<int> &ess_tdof_list)
{
   if (Ct) { return; }

   ess_tdof_list.Copy(ess_tdofs);

   if (ext)
   {
      ext->Init(ess_tdof_list);
      return;
   }

   // Define the broken ("hat") space and the element-to-hat map
   InitHatSpace();
   const int num_hat_dofs = hat_offsets.Last();
   const int NE = fes.GetNE();
   Array<int> vdofs, hat_dofs;

   // Assemble the constraint matrix C
   ConstructC();

#ifdef MFEM_DEBUG_HYBRIDIZATION_CP
   // Debug: write C and P to file
   {
      std::ofstream C_file("C_matrix.txt");
      SparseMatrix *C = Transpose(*Ct);
      C->PrintMatlab(C_file);
      delete C;

      const SparseMatrix *P = fes.GetConformingProlongation();
      if (P)
      {
         std::ofstream P_file("P_matrix.txt");
         P->PrintMatlab(P_file);
      }
   }
#endif

   // Define the "free" (0) and "essential" (1) hat_dofs.
   // The "essential" hat_dofs are those that depend only on essential cdofs;
   // all other hat_dofs are "free".
   hat_dofs_marker.SetSize(num_hat_dofs);
   Array<int> free_tdof_marker;
#ifdef MFEM_USE_MPI
   ParFiniteElementSpace *pfes = dynamic_cast<ParFiniteElementSpace*>(&fes);
   free_tdof_marker.SetSize(pfes ? pfes->TrueVSize() :
                            fes.GetConformingVSize());
#else
   free_tdof_marker.SetSize(fes.GetConformingVSize());
#endif
   free_tdof_marker = 1;
   for (int i = 0; i < ess_tdof_list.Size(); i++)
   {
      free_tdof_marker[ess_tdof_list[i]] = 0;
   }
   Array<int> free_vdofs_marker;
#ifdef MFEM_USE_MPI
   if (!pfes)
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
   else
   {
      HypreParMatrix *P = pfes->Dof_TrueDof_Matrix();
      free_vdofs_marker.SetSize(fes.GetVSize());
      P->BooleanMult(1, free_tdof_marker, 0, free_vdofs_marker);
   }
#else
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
#endif
   for (int i = 0; i < NE; i++)
   {
      fes.GetElementVDofs(i, vdofs);
      FiniteElementSpace::AdjustVDofs(vdofs);
      GetElementHatDofs(i, hat_dofs);
      FiniteElementSpace::AdjustVDofs(hat_dofs);
      for (int j = 0; j < vdofs.Size(); j++)
      {
         hat_dofs_marker[hat_dofs[j]] = ! free_vdofs_marker[vdofs[j]];
      }
   }
#ifndef MFEM_DEBUG
   // In DEBUG mode this array is used below.
   free_tdof_marker.DeleteAll();
#endif
   free_vdofs_marker.DeleteAll();
   // Split the "free" (0) hat_dofs into "internal" (0) or "boundary" (-1).
   // The "internal" hat_dofs are those "free" hat_dofs for which the
   // corresponding column in C is zero; otherwise the free hat_dof is
   // "boundary".
   for (int i = 0; i < num_hat_dofs; i++)
   {
      // skip "essential" hat_dofs and empty rows in Ct
      if (hat_dofs_marker[i] != 1 && Ct->RowSize(i) > 0)
      {
         hat_dofs_marker[i] = -1; // mark this hat_dof as "boundary"
      }
   }

   InitBlockData();

#ifdef MFEM_DEBUG
   // check that Ref = 0
   const SparseMatrix *R = fes.GetRestrictionMatrix();
   if (!R) { return; }
   Array<int> vdof_marker(fes.GetVSize()); // 0 - f, 1 - e
   vdof_marker = 0;
   for (int i = 0; i < NE; i++)
   {
      fes.GetElementVDofs(i, vdofs);
      FiniteElementSpace::AdjustVDofs(vdofs);
      GetElementHatDofs(i, hat_dofs);
      FiniteElementSpace::AdjustVDofs(hat_dofs);
      for (int j = 0; j < vdofs.Size(); j++)
      {
         if (hat_dofs_marker[hat_dofs[j]] == 1) // "essential" hat dof
         {
            vdof_marker[vdofs[j]] = 1;
         }
      }
   }
   for (int tdof = 0; tdof < R->Height(); tdof++)
   {
      if (free_tdof_marker[tdof]) { continue; }

      const int ncols = R->RowSize(tdof);
      const int *cols = R->GetRowColumns(tdof);
      const real_t *vals = R->GetRowEntries(tdof);
      for (int j = 0; j < ncols; j++)
      {
         if (std::abs(vals[j]) != 0.0 && vdof_marker[cols[j]] == 0)
         {
            MFEM_ABORT("Ref != 0");
         }
      }
   }
#endif
}

void Hybridization::SetBlocks(const Array<int> &elem_to_block)
{
   MFEM_VERIFY(!ext, "SetBlocks() is not supported with device execution");
   MFEM_VERIFY(elem_to_block.Size() == fes.GetNE(),
               "SetBlocks(): one block index per element is required");
   elem_to_block.Copy(el_to_block);

   if (Ct)
   {
      // Initialize again with the new blocks
      Ct.reset();
      H.reset();
#ifdef MFEM_USE_MPI
      pC.reset();
      P_pc.reset();
      pH.Clear();
#endif
      blocks.clear();
      Af.Clear();
      Array<int> ess;
      ess_tdofs.Copy(ess);
      Init(ess);
   }
}

void Hybridization::InitHatSpace()
{
   const int NE = fes.GetNE();
   Array<int> vdofs;

   // Element-to-hat map storage
   el_hat_offsets.SetSize(NE+1);
   el_hat_offsets[0] = 0;
   for (int el = 0; el < NE; el++)
   {
      fes.GetElementVDofs(el, vdofs);
      el_hat_offsets[el+1] = el_hat_offsets[el] + vdofs.Size();
   }
   el_hat.SetSize(el_hat_offsets[NE]);

   if (ElementBlocks())
   {
      // One block per element; the hat basis is the element basis.
      hat_offsets = el_hat_offsets;
      for (int k = 0; k < el_hat.Size(); k++) { el_hat[k] = k; }
      hat_vdofs.DeleteAll();
      return;
   }

   // General blocks: the hat dofs of a block are the distinct vdofs of its
   // elements, in the order of first appearance, with the global orientation.
   int num_blocks = 0;
   for (int el = 0; el < NE; el++)
   {
      MFEM_VERIFY(el_to_block[el] >= 0, "invalid block index");
      num_blocks = std::max(num_blocks, el_to_block[el] + 1);
   }
   Table block_to_el;
   Transpose(el_to_block, block_to_el, num_blocks);

   // Within a block, continuity is imposed by sharing vdofs. That does not
   // hold across a nonconforming face, where the hanging dofs depend on the
   // coarse side through the conforming prolongation, so such faces must lie
   // between blocks, where C imposes the continuity.
   Mesh &mesh = *fes.GetMesh();
   if (mesh.Nonconforming())
   {
      for (int f = 0; f < mesh.GetNumFaces(); f++)
      {
         const Mesh::FaceInformation info = mesh.GetFaceInformation(f);
         if (!info.IsInterior() || info.IsConforming() || !info.IsLocal())
         {
            continue;
         }
         const int e1 = info.element[0].index, e2 = info.element[1].index;
         MFEM_VERIFY(e1 < 0 || e2 < 0 || e1 >= NE || e2 >= NE ||
                     el_to_block[e1] != el_to_block[e2],
                     "SetBlocks(): elements " << e1 << " and " << e2
                     << " share a nonconforming face but are in the same "
                     "block " << el_to_block[e1] << "; nonconforming faces "
                     "must lie between blocks");
      }
   }

   Array<int> vdof_to_hat(fes.GetVSize()), vdof_stamp(fes.GetVSize());
   vdof_stamp = -1;
   hat_offsets.SetSize(num_blocks+1);
   hat_offsets[0] = 0;
   hat_vdofs.SetSize(0);
   for (int b = 0; b < num_blocks; b++)
   {
      MFEM_VERIFY(block_to_el.RowSize(b) > 0, "empty block " << b);
      int n = 0;
      const int *els = block_to_el.GetRow(b);
      for (int k = 0; k < block_to_el.RowSize(b); k++)
      {
         const int el = els[k];
         fes.GetElementVDofs(el, vdofs);
         for (int j = 0; j < vdofs.Size(); j++)
         {
            const int v = vdofs[j];
            const int av = (v >= 0) ? v : -1-v;
            if (vdof_stamp[av] != b)
            {
               vdof_stamp[av] = b;
               vdof_to_hat[av] = hat_offsets[b] + n++;
               hat_vdofs.Append(av);
            }
            const int h = vdof_to_hat[av];
            el_hat[el_hat_offsets[el] + j] = (v >= 0) ? h : -1-h;
         }
      }
      hat_offsets[b+1] = hat_offsets[b] + n;
   }
}

void Hybridization::GetElementHatDofs(int el, Array<int> &hat_dofs) const
{
   const int start = el_hat_offsets[el];
   const int n = el_hat_offsets[el+1] - start;
   hat_dofs.SetSize(n);
   for (int j = 0; j < n; j++) { hat_dofs[j] = el_hat[start + j]; }
}

void Hybridization::GetBlockVDofs(int b, Array<int> &vdofs) const
{
   MFEM_VERIFY(!ElementBlocks(), "GetBlockVDofs(): general blocks only");
   const int start = hat_offsets[b];
   vdofs.SetSize(hat_offsets[b+1] - start);
   for (int i = 0; i < vdofs.Size(); i++) { vdofs[i] = hat_vdofs[start + i]; }
}

void Hybridization::InitBlockData()
{
   const int num_blocks = GetNumBlocks();
   blocks.clear();
   blocks.resize(num_blocks);

   // Order the free dofs of each block as [internal; boundary].
   Array<int> f_sizes(num_blocks);
   for (int b = 0; b < num_blocks; b++)
   {
      BlockData &bd = blocks[b];
      const int h_start = hat_offsets[b];
      const int h_size = hat_offsets[b+1] - h_start;
      bd.f_dofs.Reserve(h_size);
      for (int j = 0; j < h_size; j++)
      {
         if (hat_dofs_marker[h_start + j] == 0) { bd.f_dofs.Append(j); }
      }
      bd.num_internal = bd.f_dofs.Size();
      for (int j = 0; j < h_size; j++)
      {
         if (hat_dofs_marker[h_start + j] == -1) { bd.f_dofs.Append(j); }
      }
      f_sizes[b] = bd.f_dofs.Size();
   }

   // With one block per element, the free blocks are stored as dense matrices
   if (ElementBlocks()) { Af.SetSizes(f_sizes); }
   else { Af.Clear(); }
}

void Hybridization::AddElementMatrix(int el, const DenseMatrix &A, bool add)
{
   if (ElementBlocks())
   {
      DenseMatrix &A_f = Af[el];
      const Array<int> &f = blocks[el].f_dofs;
      for (int j = 0; j < f.Size(); j++)
      {
         for (int i = 0; i < f.Size(); i++)
         {
            if (add) { A_f(i,j) += A(f[i],f[j]); }
            else     { A_f(i,j)  = A(f[i],f[j]); }
         }
      }
      return;
   }

   // General blocks: add to the block matrix, in block-local numbering
   const int b = el_to_block[el];
   BlockData &bd = blocks[b];
   MFEM_VERIFY(!bd.A_op, "block " << b << " has an operator set with "
               "SetBlockOperator()");
   const int h_start = hat_offsets[b];
   if (!bd.A_sum)
   {
      bd.A_sum.reset(new SparseMatrix(hat_offsets[b+1] - h_start));
   }
   Array<int> loc;
   GetElementHatDofs(el, loc);
   for (int j = 0; j < loc.Size(); j++)
   {
      loc[j] = (loc[j] >= 0) ? loc[j] - h_start : -1-((-1-loc[j]) - h_start);
   }
   const int skip_zeros = 0;
   bd.A_sum->AddSubMatrix(loc, loc, A, skip_zeros);
}

void Hybridization::AssembleMatrix(int el, const DenseMatrix &A)
{
   if (ext)
   {
      ext->AssembleMatrix(el, A);
      return;
   }
   AddElementMatrix(el, A, false);
}

void Hybridization::AssembleBlockMatrix(int b, const Array<int> &vdofs,
                                        const SparseMatrix &A)
{
   MFEM_VERIFY(!ElementBlocks(), "AssembleBlockMatrix(): general blocks only");
   BlockData &bd = blocks[b];
   MFEM_VERIFY(!bd.A_op, "block " << b << " has an operator set with "
               "SetBlockOperator()");
   MFEM_VERIFY(vdofs.Size() == A.Height() && vdofs.Size() == A.Width(),
               "AssembleBlockMatrix(): invalid sizes");
   const int h_start = hat_offsets[b];
   const int h_size = hat_offsets[b+1] - h_start;
   if (!bd.A_sum) { bd.A_sum.reset(new SparseMatrix(h_size)); }

   // Map the given numbering to the block-local one, with signs
   Array<int> vdof_to_loc(fes.GetVSize());
   vdof_to_loc = -1;
   for (int i = 0; i < h_size; i++) { vdof_to_loc[hat_vdofs[h_start + i]] = i; }
   Array<int> loc(vdofs.Size());
   for (int k = 0; k < vdofs.Size(); k++)
   {
      const int v = vdofs[k];
      const int av = (v >= 0) ? v : -1-v;
      const int l = vdof_to_loc[av];
      MFEM_VERIFY(l >= 0, "vdof " << av << " is not in block " << b);
      loc[k] = (v >= 0) ? l : -1-l;
   }
   Array<int> cols;
   Vector row;
   for (int k = 0; k < A.Height(); k++)
   {
      A.GetRow(k, cols, row);
      const int i = loc[k];
      const int ai = (i >= 0) ? i : -1-i;
      for (int c = 0; c < cols.Size(); c++)
      {
         const int j = loc[cols[c]];
         const int aj = (j >= 0) ? j : -1-j;
         const real_t sign = ((i >= 0) == (j >= 0)) ? 1.0 : -1.0;
         bd.A_sum->Add(ai, aj, sign*row(c));
      }
   }
}

void Hybridization::SetBlockOperator(int b, const Array<int> &vdofs,
                                     const Operator *A, bool own)
{
   MFEM_VERIFY(!ElementBlocks(), "SetBlockOperator(): general blocks only");
   MFEM_VERIFY(vdofs.Size() == A->Height() && vdofs.Size() == A->Width(),
               "SetBlockOperator(): invalid sizes");
   BlockData &bd = blocks[b];
   bd.A_sum.reset();
   bd.A_op = A;
   vdofs.Copy(bd.A_op_vdofs);
   bd.A_op_owned.reset(own ? const_cast<Operator*>(A) : nullptr);
}

void Hybridization::AssembleElementMatrices(const class DenseTensor &el_mats)
{
   if (ext)
   {
      ext->AssembleElementMatrices(el_mats);
      return;
   }

   for (int e = 0; e < el_mats.SizeK(); ++e)
   {
      AssembleMatrix(e, el_mats(e));
   }
}

void Hybridization::AssembleBdrMatrix(int bdr_el, const DenseMatrix &A)
{
   if (ext)
   {
      ext->AssembleBdrMatrix(bdr_el, A);
      return;
   }

   // Not tested.
#ifdef MFEM_DEBUG
   Array<int> vdofs, bvdofs;
   fes.GetBdrElementVDofs(bdr_el, bvdofs);
#endif

   int el;
   DenseMatrix B(A);
   Array<int> e2f;

   {
      int info, vdim = fes.GetVDim();
      Array<int> lvdofs;
      Mesh *mesh = fes.GetMesh();
      mesh->GetBdrElementAdjacentElement(bdr_el, el, info);
      e2f.SetSize(el_hat_offsets[el+1]-el_hat_offsets[el], -1);
      lvdofs.Reserve(A.Height());
      fes.FEColl()->SubDofOrder(mesh->GetElementBaseGeometry(el),
                                mesh->Dimension()-1, info, lvdofs);
      // Convert local element dofs to local element vdofs.
      Ordering::DofsToVDofs<Ordering::byNODES>(e2f.Size()/vdim, vdim, lvdofs);
      MFEM_ASSERT(lvdofs.Size() == A.Height(), "internal error");
#ifdef MFEM_DEBUG
      fes.GetElementVDofs(el, vdofs);
      for (int i = 0; i < lvdofs.Size(); i++)
      {
         int bd = lvdofs[i];
         bd = (bd >= 0) ? vdofs[bd] : -1-vdofs[-1-bd];
         MFEM_ASSERT(bvdofs[i] == bd, "internal error");
      }
#endif
      B.AdjustDofDirection(lvdofs);
      FiniteElementSpace::AdjustVDofs(lvdofs);
      // Create a map from local element vdofs to local boundary (face) vdofs.
      for (int i = 0; i < lvdofs.Size(); i++)
      {
         e2f[lvdofs[i]] = i;
      }
   }

   // Expand B to an element matrix and add it
   DenseMatrix A_el(e2f.Size());
   A_el = 0.0;
   for (int j = 0; j < e2f.Size(); j++)
   {
      if (e2f[j] == -1) { continue; }
      for (int i = 0; i < e2f.Size(); i++)
      {
         if (e2f[i] == -1) { continue; }
         A_el(i,j) = B(e2f[i],e2f[j]);
      }
   }
   AddElementMatrix(el, A_el, true);
}

void Hybridization::SetupBlockSolver(int b)
{
   BlockData &bd = blocks[b];
   const int f_size = bd.f_dofs.Size();
   const int b_size = f_size - bd.num_internal;
   const int h_start = hat_offsets[b];

   // The block operator and the selection Pf of the free dofs from its
   // numbering
   const Operator *A_src = nullptr;
   if (bd.A_op)
   {
      A_src = bd.A_op;
      const Array<int> &src_vdofs = bd.A_op_vdofs;
      // vdof_to_src[v] = +/-(k+1) if vdof v is entry k of the operator's
      // numbering (with sign), 0 if it is not in it.
      Array<int> vdof_to_src(fes.GetVSize());
      vdof_to_src = 0;
      for (int k = 0; k < src_vdofs.Size(); k++)
      {
         const int v = src_vdofs[k];
         vdof_to_src[(v >= 0) ? v : -1-v] = (v >= 0) ? k+1 : -(k+1);
      }
      bd.Pf.reset(new SparseMatrix(src_vdofs.Size(), f_size));
      for (int i = 0; i < f_size; i++)
      {
         const int k = vdof_to_src[hat_vdofs[h_start + bd.f_dofs[i]]];
         MFEM_VERIFY(k != 0, "the operator of block " << b
                     << " misses a free dof");
         if (k > 0) { bd.Pf->Set(k-1, i, 1.0); }
         else       { bd.Pf->Set(-k-1, i, -1.0); }
      }
   }
   else
   {
      MFEM_VERIFY(bd.A_sum, "no matrix assembled for block " << b);
      bd.A_sum->Finalize();
      A_src = bd.A_sum.get();
      bd.Pf.reset(new SparseMatrix(hat_offsets[b+1] - h_start, f_size));
      for (int i = 0; i < f_size; i++) { bd.Pf->Set(bd.f_dofs[i], i, 1.0); }
   }
   bd.Pf->Finalize();

   // The free block operator A_f = Pf^T A Pf: a SparseMatrix if possible
   const SparseMatrix *A_sp = dynamic_cast<const SparseMatrix*>(A_src);
   if (A_sp && A_sp->Finalized())
   {
      bd.A_f.reset(RAP(*bd.Pf, *A_sp, *bd.Pf));
   }
   else if (A_sp)
   {
      SparseMatrix A_copy(*A_sp);
      A_copy.Finalize();
      bd.A_f.reset(RAP(*bd.Pf, A_copy, *bd.Pf));
   }
   else
   {
      bd.A_f.reset(new RAPOperator(*bd.Pf, *A_src, *bd.Pf));
   }

   bd.solver.reset(block_solver_factory ? block_solver_factory(b)
                   : new DenseSchurBlockSolver);
   MFEM_VERIFY(bd.solver, "the block solver factory returned NULL");
   bd.solver->SetOperator(*bd.A_f, b_size);
}

void Hybridization::ComputeH()
{
   if (ext)
   {
      ext->ConstructH();
      return;
   }

   const int skip_zeros = 1;
   Array<int> c_dof_marker(Ct->Width());
   Array<int> b_dofs, c_dofs;
   const int num_blocks = GetNumBlocks();
   DenseMatrix Cb_t, Sb_inv_Cb_t, Hb;
#ifndef MFEM_USE_MPI
   H.reset(new SparseMatrix(Ct->Width()));
#else
   if (!pC)
   {
      H.reset(new SparseMatrix(Ct->Width()));
   }
   // V = Sb^{-1} Cb^T, for parallel non-conforming meshes
   SparseMatrix *V = pC ? new SparseMatrix(Ct->Height(), Ct->Width()) : NULL;
#endif

   SetupBlockSolvers();

   c_dof_marker = -1;
   int c_mark_start = 0;
   for (int b = 0; b < num_blocks; b++)
   {
      BlockData &bd = blocks[b];
      const int b_size = bd.f_dofs.Size() - bd.num_internal;

      // Global hat indices of the "boundary" dofs (the tail of f_dofs)
      b_dofs.SetSize(b_size);
      for (int i = 0; i < b_size; i++)
      {
         b_dofs[i] = hat_offsets[b] + bd.f_dofs[bd.num_internal + i];
      }

      // Extract Cb_t from Ct, define c_dofs
      c_dofs.SetSize(0);
      for (int i = 0; i < b_dofs.Size(); i++)
      {
         const int row = b_dofs[i];
         const int ncols = Ct->RowSize(row);
         const int *cols = Ct->GetRowColumns(row);
         for (int j = 0; j < ncols; j++)
         {
            const int c_dof = cols[j];
            if (c_dof_marker[c_dof] < c_mark_start)
            {
               c_dof_marker[c_dof] = c_mark_start + c_dofs.Size();
               c_dofs.Append(c_dof);
            }
         }
      }
      Cb_t.SetSize(b_dofs.Size(), c_dofs.Size());
      Cb_t = 0.0;
      for (int i = 0; i < b_dofs.Size(); i++)
      {
         const int row = b_dofs[i];
         const int ncols = Ct->RowSize(row);
         const int *cols = Ct->GetRowColumns(row);
         const real_t *vals = Ct->GetRowEntries(row);
         for (int j = 0; j < ncols; j++)
         {
            const int loc_j = c_dof_marker[cols[j]] - c_mark_start;
            Cb_t(i,loc_j) = vals[j];
         }
      }

      // A block without constraint dofs does not contribute to H
      const int nc = c_dofs.Size();
      if (nc == 0) { continue; }

      // Sb_inv_Cb_t = Sb^{-1} Cb^t
      Sb_inv_Cb_t = Cb_t;
      bd.solver->SolveSchur(Sb_inv_Cb_t);
#ifdef MFEM_USE_MPI
      if (!pC)
#endif
      {
         // Hb = Cb Sb^{-1} Cb^t
         Hb.SetSize(nc);
         MultAtB(Cb_t, Sb_inv_Cb_t, Hb);

         // Assemble Hb into H
         H->AddSubMatrix(c_dofs, c_dofs, Hb, skip_zeros);
      }
#ifdef MFEM_USE_MPI
      else
      {
         V->AddSubMatrix(b_dofs, c_dofs, Sb_inv_Cb_t, skip_zeros);
      }
#endif

      c_mark_start += c_dofs.Size();
      MFEM_VERIFY(c_mark_start >= 0, "overflow"); // check for overflow
   }
   const bool fix_empty_rows = true;
#ifndef MFEM_USE_MPI
   H->Finalize(skip_zeros, fix_empty_rows);
#else
   ParFiniteElementSpace *c_pfes = dynamic_cast<ParFiniteElementSpace*>(&c_fes);
   if (!pC)
   {
      H->Finalize(skip_zeros, fix_empty_rows);
      if (!c_pfes) { return; }

      OperatorHandle pP(pH.Type()), dH(pH.Type());
      // TODO - construct P_pc / Dof_TrueDof_Matrix directly in the pH format
      pP.ConvertFrom(P_pc ? P_pc.get() : c_pfes->Dof_TrueDof_Matrix());
      dH.MakeSquareBlockDiag(c_pfes->GetComm(),c_pfes->GlobalVSize(),
                             c_pfes->GetDofOffsets(), H.get());
      pH.MakePtAP(dH, pP);
      H.reset();
   }
   else
   {
      V->Finalize();
      Array<HYPRE_BigInt> V_J(V->NumNonZeroElems());
      MFEM_ASSERT(c_pfes, "");
      const int c_vsize = c_fes.GetVSize();
      HYPRE_BigInt c_ldof_offset = c_pfes->GetMyDofOffset();
      const HYPRE_BigInt *c_face_nbr_glob_ldof = c_pfes->GetFaceNbrGlobalDofMap();
      int *J = V->GetJ();
      for (int i = 0; i < V_J.Size(); i++)
      {
         V_J[i] = J[i] < c_vsize ?
                  J[i] + c_ldof_offset :
                  c_face_nbr_glob_ldof[J[i] - c_vsize];
      }
      // TODO - lpH directly in the pH format
      HypreParMatrix *lpH;
      {
         HypreParMatrix pV(c_pfes->GetComm(), V->Height(),
                           pC->GetGlobalNumCols(), pC->GetGlobalNumRows(),
                           V->GetI(), V_J.GetData(), V->GetData(),
                           pC->ColPart(), pC->RowPart());
         // The above constructor makes copies of all input arrays, so we can
         // safely delete V_J and V:
         V_J.DeleteAll();
         delete V;
         lpH = ParMult(pC.get(), &pV);
      }
      OperatorHandle pP(pH.Type()), plpH(pH.Type());
      // TODO - construct P_pc directly in the pH format
      pP.ConvertFrom(P_pc.get());
      plpH.ConvertFrom(lpH);
      MFEM_VERIFY(pH.Type() != Operator::PETSC_MATIS, "To be implemented");
      pH.MakePtAP(plpH, pP);
      delete lpH;

      HypreParMatrix *hH = pH.As<HypreParMatrix>();
      MFEM_ASSERT(hH, "");

      SparseMatrix H_diag;
      hH->GetDiag(H_diag);
      H_diag.SetDiagIdentity();
   }
#endif
}

namespace
{
/// The matrix-free hybridized operator H = C Af^{-1} C^t.
class HybridizedOperator : public Operator
{
   const Hybridization &h;
public:
   HybridizedOperator(const Hybridization &h_, int size)
      : Operator(size), h(h_) { }
   void Mult(const Vector &x, Vector &y) const override { h.MultH(x, y); }
};

/// The (lumped or Dirichlet) preconditioner for H.
class HybridizationPreconditioner : public Solver
{
   const Hybridization &h;
public:
   HybridizationPreconditioner(const Hybridization &h_, int size)
      : Solver(size), h(h_) { }
   void SetOperator(const Operator &) override { }
   void Mult(const Vector &x, Vector &y) const override
   { h.MultPreconditioner(x, y); }
};
}

void Hybridization::Finalize()
{
   if (matrix_free_h)
   {
      if (!H_op)
      {
         SetupBlockSolvers();
         FindUncoupledMultipliers();
         H_op.reset(new HybridizedOperator(*this, ReducedSize()));
      }
   }
   else
   {
#ifndef MFEM_USE_MPI
      if (!H) { ComputeH(); }
#else
      if (!H && !pH.Ptr()) { ComputeH(); }
#endif
   }
   if (prec_type != PreconditionerType::NONE && !prec)
   {
      SetupPreconditioner();
   }
}

void Hybridization::MultAfInv(const Vector &b, const Vector *lambda, Vector &bf,
                              bool boundary_only) const
{
   // b1 = Rf^t b (assuming that Ref = 0)
   Vector b1;
   const SparseMatrix *R = fes.GetRestrictionMatrix();
   if (!R)
   {
      b1.SetDataAndSize(b.GetData(), b.Size());
   }
   else
   {
      b1.SetSize(fes.GetVSize());
      R->MultTranspose(b, b1);
   }

   // r = R^t b1 in the hat space: the value of a shared vdof goes to the first
   // element that visits it, the other copies get 0. Any left inverse R of P
   // gives the same final solution.
   const int NE = fes.GetNE();
   const int num_hat_dofs = hat_offsets.Last();
   Array<int> vdofs, hat_dofs;
   Vector r(num_hat_dofs);
   r = 0.0;
   Array<bool> vdof_marker(b1.Size());
   vdof_marker = false;
   for (int el = 0; el < NE; el++)
   {
      fes.GetElementVDofs(el, vdofs);
      GetElementHatDofs(el, hat_dofs);
      for (int j = 0; j < vdofs.Size(); j++)
      {
         const int v = vdofs[j], h = hat_dofs[j];
         const int av = (v >= 0) ? v : -1-v;
         if (vdof_marker[av]) { continue; }
         vdof_marker[av] = true;
         const real_t sign = ((v >= 0) == (h >= 0)) ? 1.0 : -1.0;
         r((h >= 0) ? h : -1-h) = sign*b1(av);
      }
   }

   bf.SetSize(num_hat_dofs);
   if (lambda)
   {
      // r -= Ct lambda
      MultCt(*lambda, bf);
      r -= bf;
   }

   // Apply Af^{-1}, block by block; essential entries of bf are set to 0.
   bf = 0.0;
   Vector x;
   DenseMatrix X;
   for (int blk = 0; blk < GetNumBlocks(); blk++)
   {
      const BlockData &bd = blocks[blk];
      const int h_start = hat_offsets[blk];
      const int f_size = bd.f_dofs.Size();
      x.SetSize(f_size);
      for (int i = 0; i < f_size; i++) { x(i) = r(h_start + bd.f_dofs[i]); }
      if (boundary_only)
      {
         bd.solver->SolveBoundaryPart(x);
      }
      else
      {
         X.UseExternalData(x.GetData(), f_size, 1);
         bd.solver->Solve(X);
      }
      for (int i = 0; i < f_size; i++) { bf(h_start + bd.f_dofs[i]) = x(i); }
   }
}

void Hybridization::ReduceRHS(const Vector &b, Vector &b_r) const
{
   if (ext)
   {
      ext->ReduceRHS(b, b_r);
      return;
   }

   // bf = Af^{-1} Rf^t b
   Vector bf;
   MultAfInv(b, nullptr, bf, true);

   // b_r = Cf bf
   MultC(bf, b_r);
}

void Hybridization::ComputeSolution(const Vector &b, const Vector &sol_r,
                                    Vector &sol) const
{
   if (ext)
   {
      ext->ComputeSolution(b, sol_r, sol);
      return;
   }

   // bf = Af^{-1} ( Rf^t b - Cf^t sol_r )
   Vector bf;
   MultAfInv(b, &sol_r, bf, false);

   // sol = Rf bf
   GridFunction s;
   const SparseMatrix *R = fes.GetRestrictionMatrix();
   if (!R)
   {
      MFEM_ASSERT(sol.Size() == fes.GetVSize(), "");
      s.MakeRef(&fes, sol, 0);
   }
   else
   {
      s.SetSpace(&fes);
      R->MultTranspose(sol, s);
   }
   const int NE = fes.GetMesh()->GetNE();
   Array<int> vdofs, hat_dofs;
   for (int el = 0; el < NE; el++)
   {
      fes.GetElementVDofs(el, vdofs);
      GetElementHatDofs(el, hat_dofs);
      for (int j = 0; j < vdofs.Size(); j++)
      {
         const int v = vdofs[j], h = hat_dofs[j];
         const int ah = (h >= 0) ? h : -1-h;
         if (hat_dofs_marker[ah] == 1) { continue; } // skip essential b.c.
         const real_t sign = ((v >= 0) == (h >= 0)) ? 1.0 : -1.0;
         s((v >= 0) ? v : -1-v) = sign*bf(ah);
      }
   }
   if (R)
   {
      R->Mult(s, sol); // assuming that Ref = 0
   }
}

void Hybridization::Reset()
{
   H.reset();
   H_op.reset();
   prec.reset();
   prec_K_comps.clear();
   prec_K_inv.clear();
   prec_uncoupled.DeleteAll();
#ifdef MFEM_USE_MPI
   pH.Clear();
#endif
   for (BlockData &bd : blocks)
   {
      bd.solver.reset();
      bd.A_sum.reset();
      bd.A_op = nullptr;
      bd.A_op_vdofs.DeleteAll();
      bd.A_op_owned.reset();
      bd.Pf.reset();
      bd.A_f.reset();
      bd.A_bb.reset();
      bd.Pb.reset();
   }
   if (ext) { ext->Reset(); }
}


void Hybridization::SetMatrixFreeH(bool mf)
{
   MFEM_VERIFY(!(mf && ext), "SetMatrixFreeH() is not supported with device "
               "execution");
   MFEM_VERIFY(!HIsFinalized(), "SetMatrixFreeH() must be called before "
               "Finalize() or after Reset()");
   matrix_free_h = mf;
}

bool Hybridization::HIsFinalized() const
{
#ifdef MFEM_USE_MPI
   if (pH.Ptr()) { return true; }
#endif
   return H || H_op;
}

void Hybridization::SetPreconditionerType(PreconditionerType type)
{
   MFEM_VERIFY(!(type != PreconditionerType::NONE && ext),
               "SetPreconditionerType() is not supported with device "
               "execution");
   MFEM_VERIFY(!HIsFinalized(), "SetPreconditionerType() must be called "
               "before Finalize() or after Reset()");
   prec_type = type;
}

void Hybridization::SetupBoundaryBlock(int b)
{
   BlockData &bd = blocks[b];
   const int f_size = bd.f_dofs.Size();
   const int m = bd.num_internal, b_size = f_size - m;
   if (ElementBlocks())
   {
      const DenseMatrix &A = Af[b];
      DenseMatrix *A_bb = new DenseMatrix(b_size);
      for (int j = 0; j < b_size; j++)
      {
         for (int i = 0; i < b_size; i++) { (*A_bb)(i, j) = A(m+i, m+j); }
      }
      bd.A_bb.reset(A_bb);
      return;
   }
   // General blocks: A_bb = Pb^T A_f Pb, explicit if A_f is a SparseMatrix
   bd.Pb.reset(new SparseMatrix(f_size, b_size));
   for (int i = 0; i < b_size; i++) { bd.Pb->Set(m+i, i, 1.0); }
   bd.Pb->Finalize();
   const SparseMatrix *A_sp = dynamic_cast<const SparseMatrix*>(bd.A_f.get());
   if (A_sp && A_sp->Finalized())
   {
      bd.A_bb.reset(RAP(*bd.Pb, *A_sp, *bd.Pb));
      bd.Pb.reset();
   }
   else
   {
      bd.A_bb.reset(new RAPOperator(*bd.Pb, *bd.A_f, *bd.Pb));
   }
}

void Hybridization::SetupPreconditioner()
{
   if (prec_type == PreconditionerType::DIRICHLET)
   {
      for (int b = 0; b < GetNumBlocks(); b++)
      {
         MFEM_VERIFY(blocks[b].solver->SupportsMultSchur(),
                     "the Dirichlet preconditioner needs block solvers that "
                     "support MultSchur(); block " << b << " does not");
      }
   }

   // Mask of the free boundary hat dofs: H only sees C on these dofs, so
   // K = C Mask C^t.
   Vector mask(hat_offsets.Last());
   for (int h = 0; h < mask.Size(); h++)
   {
      mask(h) = (hat_dofs_marker[h] == -1) ? 1.0 : 0.0;
   }
   std::unique_ptr<SparseMatrix> K_ser;
   auto masked_CCt = [&]()
   {
      SparseMatrix Ct_m(*Ct);
      Ct_m.ScaleRows(mask);
      std::unique_ptr<SparseMatrix> C_m(Transpose(Ct_m));
      return Mult(*C_m, Ct_m);
   };
   // The local part of K in the reduced space
   const SparseMatrix *K_loc = nullptr;
#ifdef MFEM_USE_MPI
   std::unique_ptr<HypreParMatrix> K_par;
   SparseMatrix K_diag;
   ParFiniteElementSpace *c_pfes = dynamic_cast<ParFiniteElementSpace*>(&c_fes);
   if (c_pfes)
   {
      std::unique_ptr<HypreParMatrix> K_L;
      if (pC)
      {
         std::unique_ptr<HypreParMatrix> Ct_m(pC->Transpose());
         Ct_m->ScaleRows(mask);
         K_L.reset(ParMult(pC.get(), Ct_m.get()));
      }
      else
      {
         K_ser.reset(masked_CCt());
         K_L.reset(new HypreParMatrix(c_pfes->GetComm(), c_pfes->GlobalVSize(),
                                      c_pfes->GetDofOffsets(), K_ser.get()));
      }
      HypreParMatrix *P = P_pc ? P_pc.get() : c_pfes->Dof_TrueDof_Matrix();
      K_par.reset(RAP(K_L.get(), P));
      K_par->GetDiag(K_diag);
      K_loc = &K_diag;
   }
   else
#endif
   {
      K_ser.reset(masked_CCt());
      K_loc = K_ser.get();
   }

   // Connected components of the graph of K_loc (nonzero entries only), and
   // the inverses of the corresponding diagonal blocks
   const int n = K_loc->Height();
   MFEM_VERIFY(n == ReducedSize(), "internal error");
   const int *I = K_loc->GetI(), *J = K_loc->GetJ();
   const real_t *V = K_loc->GetData();
   Vector diag;
   K_loc->GetDiag(diag);
   prec_K_comps.clear();
   prec_K_inv.clear();
   prec_uncoupled.SetSize(0);
   Array<int> comp_of(n), local(n);
   comp_of = -1;
   Array<int> queue;
   for (int i0 = 0; i0 < n; i0++)
   {
      if (comp_of[i0] >= 0) { continue; }
      if (diag(i0) == 0.0)
      {
         prec_uncoupled.Append(i0);
         comp_of[i0] = -2;
         continue;
      }
      const int c = (int) prec_K_comps.size();
      prec_K_comps.emplace_back();
      Array<int> &comp = prec_K_comps.back();
      queue.SetSize(0);
      queue.Append(i0);
      comp_of[i0] = c;
      for (int q = 0; q < queue.Size(); q++)
      {
         const int i = queue[q];
         comp.Append(i);
         for (int k = I[i]; k < I[i+1]; k++)
         {
            if (V[k] != 0.0 && comp_of[J[k]] == -1)
            {
               comp_of[J[k]] = c;
               queue.Append(J[k]);
            }
         }
      }
      const int cs = comp.Size();
      for (int a = 0; a < cs; a++) { local[comp[a]] = a; }
      prec_K_inv.emplace_back(cs);
      DenseMatrix &Kc = prec_K_inv.back();
      Kc = 0.0;
      for (int a = 0; a < cs; a++)
      {
         const int i = comp[a];
         for (int k = I[i]; k < I[i+1]; k++)
         {
            if (comp_of[J[k]] == c) { Kc(a, local[J[k]]) = V[k]; }
         }
      }
      Kc.Invert();
   }
   prec.reset(new HybridizationPreconditioner(*this, n));
}

void Hybridization::PrecSolveK(const Vector &x, Vector &y) const
{
   y.SetSize(x.Size());
   y = 0.0;
   Vector xc, yc;
   for (size_t c = 0; c < prec_K_comps.size(); c++)
   {
      x.GetSubVector(prec_K_comps[c], xc);
      yc.SetSize(xc.Size());
      prec_K_inv[c].Mult(xc, yc);
      y.SetSubVector(prec_K_comps[c], yc);
   }
}

void Hybridization::MultPreconditioner(const Vector &x, Vector &y) const
{
   MFEM_VERIFY(prec, "the preconditioner is not set up");
   const bool lumped = (prec_type == PreconditionerType::LUMPED);
   // g = K^{-1} x, u = Ct g
   Vector g, u;
   PrecSolveK(x, g);
   MultCt(g, u);
   // z = S~ u on the boundary dofs of each block: S~_b = A_bb (lumped) or
   // S_b (Dirichlet)
   Vector z(u.Size()), ub, zb;
   DenseMatrix vb;
   z = 0.0;
   for (int blk = 0; blk < GetNumBlocks(); blk++)
   {
      const BlockData &bd = blocks[blk];
      const int h_start = hat_offsets[blk];
      const int b_size = bd.f_dofs.Size() - bd.num_internal;
      if (b_size == 0) { continue; }
      const int *b_dofs = bd.f_dofs.GetData() + bd.num_internal;
      if (lumped)
      {
         ub.SetSize(b_size);
         zb.SetSize(b_size);
         for (int i = 0; i < b_size; i++) { ub(i) = u(h_start + b_dofs[i]); }
         bd.A_bb->Mult(ub, zb);
         for (int i = 0; i < b_size; i++) { z(h_start + b_dofs[i]) = zb(i); }
      }
      else
      {
         vb.SetSize(b_size, 1);
         for (int i = 0; i < b_size; i++) { vb(i, 0) = u(h_start + b_dofs[i]); }
         bd.solver->MultSchur(vb);
         for (int i = 0; i < b_size; i++) { z(h_start + b_dofs[i]) = vb(i, 0); }
      }
   }
   // y = K^{-1} C z, and the identity on the uncoupled multipliers
   Vector w;
   MultC(z, w);
   PrecSolveK(w, y);
   for (int i : prec_uncoupled) { y(i) = x(i); }
}

void Hybridization::SetupBlockSolvers()
{
   for (int b = 0; b < GetNumBlocks(); b++)
   {
      BlockData &bd = blocks[b];
      const int b_size = bd.f_dofs.Size() - bd.num_internal;
      if (ElementBlocks())
      {
         // Factor the free block of the element matrix in place; this also
         // gives the factors of the Schur complement on the boundary dofs.
         if (prec_type == PreconditionerType::LUMPED) { SetupBoundaryBlock(b); }
         DenseSchurBlockSolver *solver = new DenseSchurBlockSolver;
         solver->FactorInPlace(Af[b], b_size);
         bd.solver.reset(solver);
      }
      else
      {
         SetupBlockSolver(b);
         if (prec_type == PreconditionerType::LUMPED) { SetupBoundaryBlock(b); }
      }
   }
}

int Hybridization::ReducedSize() const
{
#ifdef MFEM_USE_MPI
   ParFiniteElementSpace *c_pfes = dynamic_cast<ParFiniteElementSpace*>(&c_fes);
   if (c_pfes)
   {
      return (P_pc ? P_pc.get() : c_pfes->GetProlongationMatrix())->Width();
   }
#endif
   return Ct->Width();
}

void Hybridization::MultCt(const Vector &lambda, Vector &u) const
{
   u.SetSize(hat_offsets.Last());
#ifdef MFEM_USE_MPI
   ParFiniteElementSpace *c_pfes = dynamic_cast<ParFiniteElementSpace*>(&c_fes);
   if (c_pfes)
   {
      Vector L(c_pfes->GetVSize());
      (P_pc ? P_pc.get() : c_pfes->GetProlongationMatrix())->Mult(lambda, L);
      pC ? pC->MultTranspose(L, u) : Ct->Mult(L, u);
      return;
   }
#endif
   Ct->Mult(lambda, u);
}

void Hybridization::MultC(const Vector &u, Vector &lambda, bool abs) const
{
#ifdef MFEM_USE_MPI
   ParFiniteElementSpace *c_pfes = dynamic_cast<ParFiniteElementSpace*>(&c_fes);
   if (c_pfes)
   {
      Vector bl(pC ? pC->Height() : Ct->Width());
      if (pC) { abs ? pC->AbsMult(u, bl) : pC->Mult(u, bl); }
      else { abs ? Ct->AbsMultTranspose(u, bl) : Ct->MultTranspose(u, bl); }
      lambda.SetSize(ReducedSize());
      // With one processor, GetProlongationMatrix() may be an
      // IdentityOperator, which has no AbsMultTranspose()
      const Operator *P = P_pc ? P_pc.get() :
                          abs ? c_pfes->Dof_TrueDof_Matrix() :
                          c_pfes->GetProlongationMatrix();
      abs ? P->AbsMultTranspose(bl, lambda) : P->MultTranspose(bl, lambda);
      return;
   }
#endif
   lambda.SetSize(Ct->Width());
   abs ? Ct->AbsMultTranspose(u, lambda) : Ct->MultTranspose(u, lambda);
}

void Hybridization::FindUncoupledMultipliers()
{
   // A multiplier dof is coupled if |C| maps the indicator of the boundary
   // hat dofs to a nonzero value on it (no cancellation with |C|).
   Vector indicator(hat_offsets.Last()), coupling;
   for (int h = 0; h < indicator.Size(); h++)
   {
      indicator(h) = (hat_dofs_marker[h] == -1) ? 1.0 : 0.0;
   }
   MultC(indicator, coupling, true);
   uncoupled_lambda.SetSize(0);
   for (int i = 0; i < coupling.Size(); i++)
   {
      if (coupling(i) == 0.0) { uncoupled_lambda.Append(i); }
   }
}

const Operator &Hybridization::GetOperator() const
{
   if (matrix_free_h)
   {
      MFEM_VERIFY(H_op, "call Finalize() first");
      return *H_op;
   }
#ifdef MFEM_USE_MPI
   if (pH.Ptr()) { return *pH.Ptr(); }
#endif
   MFEM_VERIFY(H, "call Finalize() first");
   return *H;
}

void Hybridization::MultH(const Vector &x, Vector &y) const
{
   // u = Ct x
   Vector u;
   MultCt(x, u);

   // bf = Sb^{-1} ub, block by block. Ct x is zero on the internal dofs and
   // C only acts on the boundary dofs, so only the boundary-to-boundary map
   // of each block (the inverse of its Schur complement) is needed.
   Vector bf(u.Size());
   bf = 0.0;
   DenseMatrix vb;
   for (int blk = 0; blk < GetNumBlocks(); blk++)
   {
      const BlockData &bd = blocks[blk];
      const int h_start = hat_offsets[blk];
      const int b_size = bd.f_dofs.Size() - bd.num_internal;
      if (b_size == 0) { continue; }
      const int *b_dofs = bd.f_dofs.GetData() + bd.num_internal;
      vb.SetSize(b_size, 1);
      for (int i = 0; i < b_size; i++) { vb(i, 0) = u(h_start + b_dofs[i]); }
      bd.solver->SolveSchur(vb);
      for (int i = 0; i < b_size; i++) { bf(h_start + b_dofs[i]) = vb(i, 0); }
   }

   // y = C bf, with the identity on the uncoupled multipliers
   MultC(bf, y);
   for (int i : uncoupled_lambda) { y(i) += x(i); }
}

void HybridizationBlockSolver::MultSchur(DenseMatrix &) const
{
   MFEM_ABORT("MultSchur() is not implemented by this block solver");
}

void HybridizationBlockSolver::SolveSchur(DenseMatrix &Xb) const
{
   MFEM_ASSERT(Xb.Height() == num_boundary, "invalid size");
   const int m = size - num_boundary, r = Xb.Width();
   DenseMatrix X(size, r);
   X = 0.0;
   for (int j = 0; j < r; j++)
   {
      for (int i = 0; i < num_boundary; i++) { X(m+i, j) = Xb(i, j); }
   }
   Solve(X);
   for (int j = 0; j < r; j++)
   {
      for (int i = 0; i < num_boundary; i++) { Xb(i, j) = X(m+i, j); }
   }
}

void HybridizationBlockSolver::SolveBoundaryPart(Vector &x) const
{
   MFEM_ASSERT(x.Size() == size, "invalid size");
   DenseMatrix X(x.GetData(), size, 1);
   Solve(X);
   for (int i = 0; i < size - num_boundary; i++) { x(i) = 0.0; }
}

void DenseSchurBlockSolver::Factor()
{
   ipiv.SetSize(size);
   lu = SchurLUFactors(LU.Data(), ipiv.GetData(), size - num_boundary, size);
   MFEM_VERIFY(lu.Factor(), "DenseSchurBlockSolver: singular block matrix");
}

void DenseSchurBlockSolver::SetOperator(const Operator &A, int num_boundary_)
{
   MFEM_VERIFY(A.Height() == A.Width(), "a square operator is required");
   size = A.Height();
   num_boundary = num_boundary_;
   MFEM_VERIFY(0 <= num_boundary && num_boundary <= size, "invalid sizes");

   // Build an owned dense copy; swapping in a new matrix also releases a
   // previous view from FactorInPlace().
   DenseMatrix A_dense(size);
   if (const DenseMatrix *dm = dynamic_cast<const DenseMatrix*>(&A))
   {
      A_dense = *dm;
   }
   else if (const SparseMatrix *sp = dynamic_cast<const SparseMatrix*>(&A))
   {
      sp->ToDenseMatrix(A_dense);
   }
   else
   {
      Vector e(size), col(size);
      e = 0.0;
      for (int j = 0; j < size; j++)
      {
         e(j) = 1.0;
         A.Mult(e, col);
         A_dense.SetCol(j, col);
         e(j) = 0.0;
      }
   }
   LU.Swap(A_dense);
   Factor();
}

void DenseSchurBlockSolver::FactorInPlace(DenseMatrix &A, int num_boundary_)
{
   MFEM_VERIFY(A.Height() == A.Width(), "a square matrix is required");
   size = A.Height();
   num_boundary = num_boundary_;
   MFEM_VERIFY(0 <= num_boundary && num_boundary <= size, "invalid sizes");
   DenseMatrix view(A.Data(), size, size);
   LU.Swap(view);
   Factor();
}

void DenseSchurBlockSolver::Solve(DenseMatrix &X) const
{
   MFEM_ASSERT(X.Height() == size, "invalid size");
   lu.Solve(X.Width(), X.Data());
}

void DenseSchurBlockSolver::SolveSchur(DenseMatrix &Xb) const
{
   MFEM_ASSERT(Xb.Height() == num_boundary, "invalid size");
   lu.SolveSchur(Xb.Width(), Xb.Data());
}

void DenseSchurBlockSolver::MultSchur(DenseMatrix &Xb) const
{
   MFEM_ASSERT(Xb.Height() == num_boundary, "invalid size");
   lu.MultSchur(Xb.Width(), Xb.Data());
}

void DenseSchurBlockSolver::SolveBoundaryPart(Vector &x) const
{
   MFEM_ASSERT(x.Size() == size, "invalid size");
   real_t *d = x.GetData();
   const int m = size - num_boundary;
   lu.EliminateFirstBlock(1, d);
   lu.SolveSchur(1, d + m);
   for (int i = 0; i < m; i++) { d[i] = 0.0; }
}

void SolverBlockSolver::SetOperator(const Operator &A, int num_boundary_)
{
   MFEM_VERIFY(A.Height() == A.Width(), "a square operator is required");
   size = A.Height();
   num_boundary = num_boundary_;
   solver->SetOperator(A);
}

void SolverBlockSolver::Solve(DenseMatrix &X) const
{
   MFEM_ASSERT(X.Height() == size, "invalid size");
   Vector b(size), y(size);
   for (int j = 0; j < X.Width(); j++)
   {
      X.GetColumn(j, b);
      y = 0.0;
      solver->Mult(b, y);
      X.SetCol(j, y);
   }
}

}
