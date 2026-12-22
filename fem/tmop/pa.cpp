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

#include "../tmop.hpp"
#include "../tmop_tools.hpp"
#include "../gridfunc.hpp"
#include "../../linalg/dtensor.hpp"

namespace mfem
{

void TMOP_Integrator::AssembleGradPA(const Vector &de,
                                     const FiniteElementSpace &fes)
{
   MFEM_VERIFY(PA.enabled, "PA extension setup has not been done!");
   MFEM_VERIFY(PA.fes == &fes, "");
   // TODO: we need a more robust way to check that the 'fes' used when
   // AssemblePA() was called has not been modified or completely destroyed and
   // a new object created at the same address.

   // Form the Vector of node positions, depending on what's the input.
   Vector xe(de.Size());
   xe.UseDevice(true);
   if (x_0)
   {
      // The input is the displacement.
      add(PA.X0, de, xe);
   }
   else { xe = de; }

   if (PA.Jtr_needs_update || targetC->UsesPhysicalCoordinates())
   {
      ComputeAllElementTargets(xe);
      PA.Jtr_debug_grad = true;
   }

   if (PA.dim == 2)
   {
      AssembleGradPA_2D(xe);
      if (lim_coeff) { AssembleGradPA_C0_2D(xe); }
      if (adapt_lim_gf.Size() > 0) { AssembleGradPA_AdaptLim_2D(xe); }
   }

   if (PA.dim == 3)
   {
      AssembleGradPA_3D(xe);
      if (lim_coeff) { AssembleGradPA_C0_3D(xe); }
      if (adapt_lim_gf.Size() > 0) { AssembleGradPA_AdaptLim_3D(xe); }
   }
}

void TMOP_Integrator::AssemblePA_Limiting()
{
   const MemoryType mt =
      (pa_mt == MemoryType::DEFAULT) ? Device::GetDeviceMemoryType() : pa_mt;
   // Return immediately if limiting is not enabled
   if (lim_coeff == nullptr) { return; }
   MFEM_VERIFY(lim_nodes0, "internal error");

   MFEM_VERIFY(PA.enabled, "AssemblePA_Limiting but PA is not enabled!");
   MFEM_VERIFY(lim_func, "No TMOP_LimiterFunction specification!")
   MFEM_VERIFY(
      dynamic_cast<TMOP_QuadraticLimiter *>(lim_func) ||
      dynamic_cast<TMOP_ExponentialLimiter *>(lim_func),
      "Only TMOP_QuadraticLimiter and TMOP_ExponentialLimiter are supported");

   const FiniteElementSpace *fes = PA.fes;
   const int NE = PA.ne;
   if (NE == 0) { return; } // Quick return for empty processors
   const IntegrationRule &ir = *PA.ir;

   const ElementDofOrdering ordering = ElementDofOrdering::LEXICOGRAPHIC;

   // H0 for lim_coeff, (dim x dim) Q-vector
   PA.H0.UseDevice(true);
   PA.H0.SetSize(PA.dim * PA.dim * PA.nq * NE, mt);

   // lim_coeff -> PA.C0 (Q-vector)
   PA.C0.UseDevice(true);
   if (auto *cQ = dynamic_cast<ConstantCoefficient *>(lim_coeff))
   {
      PA.C0.SetSize(1, Device::GetMemoryType());
      PA.C0.HostWrite();
      PA.C0(0) = cQ->constant;
   }
   else
   {
      PA.C0.SetSize(PA.nq * PA.ne, Device::GetMemoryType());
      auto C0 = Reshape(PA.C0.HostWrite(), PA.nq, PA.ne);
      for (int e = 0; e < NE; ++e)
      {
         ElementTransformation &T = *fes->GetElementTransformation(e);
         for (int q = 0; q < ir.GetNPoints(); ++q)
         {
            C0(q, e) = lim_coeff->Eval(T, ir.IntPoint(q));
         }
      }
   }

   // lim_nodes0 -> PA.XL (E-vector)
   MFEM_VERIFY(lim_nodes0->FESpace()->GetVSize() == fes->GetVSize(), "");
   const Operator *n0_R = fes->GetElementRestriction(ordering);
   PA.XL.SetSize(n0_R->Height(), Device::GetMemoryType());
   PA.XL.UseDevice(true);
   n0_R->Mult(*lim_nodes0, PA.XL);

   // Limiting distances: lim_dist -> PA.LD (E-vector)
   // TODO: remove the hack for the case lim_dist == NULL.
   const FiniteElementSpace *limfes = (lim_dist) ? lim_dist->FESpace() : fes;
   const FiniteElement &lim_fe = *limfes->GetTypicalFE();
   PA.maps_lim = &lim_fe.GetDofToQuad(ir, DofToQuad::TENSOR);
   PA.LD.SetSize(NE * lim_fe.GetDof(), Device::GetMemoryType());
   PA.LD.UseDevice(true);
   if (lim_dist)
   {
      const Operator *ld_R = limfes->GetElementRestriction(ordering);
      ld_R->Mult(*lim_dist, PA.LD);
   }
   else { PA.LD = 1.0; }
}

void TargetConstructor::ComputeAllElementTargets(const FiniteElementSpace &fes,
                                                 const IntegrationRule &ir,
                                                 const Vector &xe,
                                                 DenseTensor &Jtr) const
{
   MFEM_VERIFY(Jtr.SizeI() == Jtr.SizeJ() && Jtr.SizeI() > 1, "");
   const int dim = Jtr.SizeI();
   bool done = false;
   if (dim == 2) { done = ComputeAllElementTargets<2>(fes, ir, xe, Jtr); }
   if (dim == 3) { done = ComputeAllElementTargets<3>(fes, ir, xe, Jtr); }

   if (!done) { ComputeAllElementTargets_Fallback(fes, ir, xe, Jtr); }
}

void AnalyticAdaptTC::ComputeAllElementTargets(const FiniteElementSpace &fes,
                                               const IntegrationRule &ir,
                                               const Vector &xe,
                                               DenseTensor &Jtr) const
{
   ComputeAllElementTargets_Fallback(fes, ir, xe, Jtr);
}

// Code paths leading to ComputeElementTargets:
// - GetElementEnergy(elfun) which is done through GetGridFunctionEnergyPA(x)
// - AssembleElementVectorExact(elfun)
// - AssembleElementGradExact(elfun)
// - EnableNormalization(x) -> ComputeNormalizationEnergies(x)
// - (AssembleElementVectorFD(elfun))
// - (AssembleElementGradFD(elfun))
// ============================================================================
//      - TargetConstructor():
//          - IDEAL_SHAPE_UNIT_SIZE: Wideal
//          - IDEAL_SHAPE_EQUAL_SIZE: α * Wideal
//          - IDEAL_SHAPE_GIVEN_SIZE: β * Wideal
//          - GIVEN_SHAPE_AND_SIZE:   β * Wideal
//      - AnalyticAdaptTC(elfun):
//          - GIVEN_FULL: matrix_tspec->Eval(Jtr(elfun))
//      - DiscreteAdaptTC():
//          - IDEAL_SHAPE_GIVEN_SIZE: size^{1.0/dim} * Jtr(i)  (size)
//          - GIVEN_SHAPE_AND_SIZE:   Jtr(i) *= D_rho          (ratio)
//                                    Jtr(i) *= Q_phi          (skew)
//                                    Jtr(i) *= R_theta        (orientation)
void TMOP_Integrator::ComputeAllElementTargets(const Vector &xe) const
{
   PA.Jtr_needs_update = false;
   PA.Jtr_debug_grad = false;
   const FiniteElementSpace *fes = PA.fes;
   if (PA.ne == 0) { return; } // Quick return for empty processors
   const IntegrationRule &ir = *PA.ir;

   const FiniteElement &fe = *fes->GetTypicalFE();
   MFEM_VERIFY(PA.ir == &EnergyIntegrationRule(fe),
               "TMOP_Integrator::ComputeAllElementTargets() called with "
               "different IntegrationRule than the one used in AssemblePA()!");

   // Compute PA.Jtr for all elements
   targetC->ComputeAllElementTargets(*fes, ir, xe, PA.Jtr);
}

void TMOP_Integrator::UpdateCoefficientsPA(const Vector &xloc)
{
   // The Coefficients for adaptive limiting are assumed fixed during mesh
   // optimization and PA.ALC is assembled only once.
   // When these are GridFunctionCoefficients, updating them would
   // require a remap of their underlying fields, which TMOP doesn't do.
   if (PA.MC.Size() == 1 && PA.C0.Size() <= 1) { return; }

   // Mesh-position-dependent coefficients are evaluated on the CPU for now.
   if (PA.MC.Size() > 1) { PA.MC.HostWrite(); }
   if (PA.C0.Size() > 1) { PA.C0.HostWrite(); }

   const IntegrationRule &ir = *PA.ir;
   auto T = new IsoparametricTransformation;
   for (int e = 0; e < PA.ne; ++e)
   {
      // Uses the current node positions.
      PA.fes->GetMesh()->GetElementTransformation(e, xloc, T);

      if (PA.MC.Size() > 1)
      {
         for (int q = 0; q < PA.nq; ++q)
         {
            PA.MC(q + e * PA.nq) = metric_coeff->Eval(*T, ir.IntPoint(q));
         }
      }

      if (PA.C0.Size() > 1)
      {
         for (int q = 0; q < PA.nq; ++q)
         {
            PA.C0(q + e * PA.nq) = lim_coeff->Eval(*T, ir.IntPoint(q));
         }
      }
   }

   delete T;
}

void TMOP_Integrator::AssemblePA(const FiniteElementSpace &fes)
{
   const MemoryType mt =
      (pa_mt == MemoryType::DEFAULT) ? Device::GetDeviceMemoryType() : pa_mt;
   MFEM_VERIFY(surf_fit_gf == nullptr && surf_fit_pos == nullptr,
               "Surface fitting is not supported with partial assembly.");

   PA.enabled = true;
   PA.nal = 0;
   PA.fes = &fes;
   Mesh *mesh = fes.GetMesh();
   const int ne = PA.ne = mesh->GetNE();
   PA.prof_mult.Init(ne);
   PA.prof_grad_mult.Init(ne);
   PA.prof_grad_assemble.Init(ne);
   PA.prof_grad_diag.Init(ne);
   if (ne == 0) { return; } // Quick return for empty processors
   const int dim = PA.dim = mesh->Dimension();

   MFEM_VERIFY(PA.dim == 2 || PA.dim == 3, "Not yet implemented!");
   MFEM_VERIFY(mesh->GetNumGeometries(dim) <= 1,
               "TMOP+PA does not support mixed meshes.");
   MFEM_VERIFY(mesh->HasGeometry(Geometry::SQUARE) ||
               mesh->HasGeometry(Geometry::CUBE),
               "TMOP+PA only supports squares and cubes.");
   MFEM_VERIFY(!fes.IsVariableOrder(), "variable orders are not supported");
   MFEM_VERIFY(fes.GetOrdering() == Ordering::byNODES,
               "TMOP+PAP only supports Ordering::byNODES!");

   const FiniteElement &fe = *fes.GetTypicalFE();
   PA.ir = &EnergyIntegrationRule(fe);
   const IntegrationRule &ir = *PA.ir;
   const int nq = PA.nq = ir.GetNPoints();
   const DofToQuad::Mode mode = DofToQuad::TENSOR;
   PA.maps = &fe.GetDofToQuad(ir, mode);
   // Note - initial mesh. TODO delete this?
   PA.geom = mesh->GetGeometricFactors(ir, GeometricFactors::JACOBIANS);

   // Initial node positions.
   // PA.X0 is also updated in TMOP_Integrator::SetInitialMeshPos.
   if (x_0 != nullptr)
   {
      const ElementDofOrdering ord = ElementDofOrdering::LEXICOGRAPHIC;
      auto n0_R = x_0->FESpace()->GetElementRestriction(ord);
      PA.X0.UseDevice(true);
      PA.X0.SetSize(n0_R->Height(), Device::GetMemoryType());
      n0_R->Mult(*x_0, PA.X0);
   }

   // Energy vector, scalar Q-vector
   PA.E.UseDevice(true);
   PA.E.SetSize(ne * nq, Device::GetDeviceMemoryType());

   // H for Grad, (dim x dim) Q-vector
   PA.H.UseDevice(true);
   PA.H.SetSize(dim * dim * dim * dim * nq * ne, mt);

   // Scalar Q-vector of '1', used to compute sums via dot product
   PA.O.UseDevice(true);
   PA.O.SetSize(ne * nq, Device::GetDeviceMemoryType());
   PA.O = 1.0;

   if (metric_coeff)
   {
      if (auto cc = dynamic_cast<ConstantCoefficient *>(metric_coeff))
      {
         PA.MC.SetSize(1, Device::GetMemoryType());
         PA.MC.HostWrite();
         PA.MC(0) = cc->constant;
      }
      else
      {
         PA.MC.SetSize(PA.nq * PA.ne, Device::GetMemoryType());
         auto M0 = Reshape(PA.MC.HostWrite(), PA.nq, PA.ne);
         for (int e = 0; e < PA.ne; ++e)
         {
            ElementTransformation &T = *PA.fes->GetElementTransformation(e);
            for (int q = 0; q < ir.GetNPoints(); ++q)
            {
               // Note that this is always on the initial mesh.
               M0(q,e) = metric_coeff->Eval(T, ir.IntPoint(q));
            }
         }
      }
   }
   else
   {
      PA.MC.SetSize(1, Device::GetMemoryType());
      PA.MC.HostWrite();
      PA.MC(0) = 1.0;
   }

   // Setup ref->target Jacobians, PA.Jtr, (dim x dim) Q-vector, DenseTensor
   PA.Jtr.SetSize(dim, dim, PA.ne * PA.nq, mt);
   PA.Jtr_needs_update = true;
   PA.Jtr_debug_grad = false;

   // Limiting: lim_coeff -> PA.C0, lim_nodes0 -> PA.XL, lim_dist -> PA.LD, PA.H0
   if (lim_coeff)    { AssemblePA_Limiting(); }
   // Adaptive limiting: adapt_lim_coeff -> PA.ALC, adapt_lim_gf -> PA.ALF,
   //                    adapt_lim_gf0 -> PA.ALF0, adapt_lim_delta_max -> PA.ALD
   if (adapt_lim_gf.Size() > 0) { AssemblePA_AdaptLim(); }
}

void TMOP_Integrator::AssemblePA_AdaptLim()
{
   PA.nal = adapt_lim_coeff.Size();
   MFEM_VERIFY(PA.nal > 0, "internal error");

   MFEM_VERIFY(adapt_lim_gf.Size() == PA.nal && adapt_lim_gf0.Size() == PA.nal,
               "internal error");
   const FiniteElementSpace *alfes = adapt_lim_gf[0]->FESpace();
   MFEM_VERIFY(alfes && alfes->GetVDim() == 1, "internal error");

   MFEM_VERIFY(strcmp(alfes->FEColl()->Name(), PA.fes->FEColl()->Name()) == 0 &&
               alfes->FEColl()->GetOrder() == PA.fes->FEColl()->GetOrder(),
               "The PA code assumes the same FE spaces for mesh and limiting.");

   PA.AL_grads_assembled = false;

   // adapt_lim_coeff -> PA.ALC
   // Keep the ConstantCoefficient fast-path when all coefficients are
   // constant. Otherwise, use one Q-vector block per coefficient. Same-mesh
   // scalar GridFunctionCoefficients are projected on the device. All
   // adaptive-limiting coefficients are assembled once and remain fixed.
   bool all_const = true;
   for (int c = 0; c < PA.nal; c++)
   {
      auto cc = dynamic_cast<ConstantCoefficient *>(adapt_lim_coeff[c]);
      auto gfc = dynamic_cast<GridFunctionCoefficient *>(adapt_lim_coeff[c]);
      MFEM_VERIFY(cc || gfc,
                  "Adaptive limiting PA: only ConstantCoefficients or "
                  "GridFunctionCoefficients are supported.");
      if (gfc) { all_const = false; }
   }
   PA.ALC.UseDevice(true);

   if (all_const)
   {
      PA.ALC.SetSize(PA.nal, Device::GetMemoryType());
      real_t *ALC_all = PA.ALC.HostWrite();
      for (int c = 0; c < PA.nal; c++)
      {
         auto *cc = dynamic_cast<ConstantCoefficient *>(adapt_lim_coeff[c]);
         MFEM_VERIFY(cc, "internal error");
         ALC_all[c] = cc->constant;
      }
   }
   else
   {
      const int block_size = PA.nq * PA.ne;
      PA.ALC.SetSize(PA.nal * block_size, Device::GetMemoryType());
      QuadratureSpace qs(*PA.fes->GetMesh(), *PA.ir);
      Vector ALC_c;
      for (int c = 0; c < PA.nal; c++)
      {
         ALC_c.MakeRef(PA.ALC, c * block_size, block_size);
         QuadratureFunction qf(qs, Device::GetMemoryType());
         auto cc = dynamic_cast<ConstantCoefficient *>(adapt_lim_coeff[c]);
         auto gfc = dynamic_cast<GridFunctionCoefficient *>(adapt_lim_coeff[c]);
         MFEM_VERIFY(cc || gfc, "internal error");
         if (cc)
         {
            cc->Project(qf);
         }
         else
         {
            const GridFunction *gf = gfc->GetGridFunction();
            const FiniteElementSpace *gf_fes = gf ? gf->FESpace() : nullptr;
            MFEM_VERIFY(gf_fes,
                        "Adaptive limiting PA: GridFunctionCoefficient must "
                        "contain a valid GridFunction.");
            if (gf_fes->GetVDim() == 1 &&
                gf_fes->GetMesh() == PA.fes->GetMesh())
            {
               gfc->Project(qf);
            }
            else
            {
               // Fall back to the generic projection through Eval, preserving
               // the FA behavior.
               adapt_lim_coeff[c]->Coefficient::Project(qf);
            }
         }
         MFEM_VERIFY(qf.Size() == block_size, "internal error");
         ALC_c = qf;
      }
   }

   const ElementDofOrdering ordering = ElementDofOrdering::LEXICOGRAPHIC;

   const FiniteElement *fe_n = PA.fes->GetTypicalFE();
   // GetNodes() for tensor H1 elements with H1_DOF_MAP is stored in NATIVE
   // order (via dof_map), while DofToQuad::TENSOR assumes LEXICOGRAPHIC
   // ordering of the integration points.
   const IntegrationRule &nodes = fe_n->GetNodes();
   const auto *nfe = dynamic_cast<const NodalFiniteElement *>(fe_n);
   const Array<int> *lex = (nfe && nfe->GetLexicographicOrdering().Size() > 0)
                           ? &nfe->GetLexicographicOrdering() : nullptr;
   if (!lex)
   {
      PA.maps_nodes = &fe_n->GetDofToQuad(nodes, DofToQuad::TENSOR);
   }
   else
   {
      IntegrationRule lex_nodes(nodes.GetNPoints());
      MFEM_VERIFY(lex->Size() == nodes.GetNPoints(), "");
      for (int i = 0; i < nodes.GetNPoints(); i++)
      {
         lex_nodes.IntPoint(i) = nodes.IntPoint((*lex)[i]);
      }
      PA.maps_nodes = &fe_n->GetDofToQuad(lex_nodes, DofToQuad::TENSOR);
   }

   // Restrict each adaptive limiting field into separate contiguous E-vectors
   // (one block per adaptive limiting term).
   const Operator *alf_R = alfes->GetElementRestriction(ordering);
   const int ndofs = alfes->GetVSize();

   const int Esize = alf_R->Height();
   PA.ALF.SetSize(PA.nal * Esize, Device::GetMemoryType());
   PA.ALF.UseDevice(true);
   PA.ALFmF0.SetSize(PA.nal * Esize, Device::GetMemoryType());
   PA.ALFmF0.UseDevice(true);

   Vector ALFc, ALF0c;
   for (int c = 0; c < PA.nal; c++)
   {
      ALFc.MakeRef(PA.ALF, c * Esize, Esize);
      ALF0c.MakeRef(PA.ALFmF0, c * Esize, Esize);

      MFEM_VERIFY(adapt_lim_gf[c]->Size() == ndofs, "internal error");
      MFEM_VERIFY(adapt_lim_gf0[c]->Size() == ndofs, "internal error");
      alf_R->Mult(*adapt_lim_gf[c], ALFc);
      alf_R->Mult(*adapt_lim_gf0[c], ALF0c);
   }

   // Build differences in-place: ALFmF0 = ALF - ALF0.
   PA.ALFmF0 *= -1.0;
   PA.ALFmF0 += PA.ALF;

   // Per-field delta_max values.
   MFEM_VERIFY(adapt_lim_delta_max.Size() == PA.nal, "internal error");
   PA.ALD.SetSize(PA.nal);
   PA.ALD.HostWrite();
   for (int c = 0; c < PA.nal; c++) { PA.ALD(c) = adapt_lim_delta_max[c]; }

   // Allocate storage for gradient and Hessian of ALF at quadrature points
   // These will be filled during AssembleGradPA
   const int dim = PA.dim;
   PA.ALFG.UseDevice(true);
   PA.ALFG.SetSize(PA.nal * dim * PA.nq * PA.ne, Device::GetMemoryType());
   PA.ALFH.UseDevice(true);
   PA.ALFH.SetSize(PA.nal * dim * dim * PA.nq * PA.ne, Device::GetMemoryType());

}

void TMOP_Integrator::AssembleGradDiagonalPA(Vector &de) const
{
   // This method must be called after AssembleGradPA().

   MFEM_VERIFY(PA.Jtr_needs_update == false, "");

   if (targetC->UsesPhysicalCoordinates())
   {
      MFEM_VERIFY(PA.Jtr_debug_grad == true,
                  "AssembleGradPA() was not called"
                  " or Jtr was overwritten by another method!");
   }

   if (PA.dim == 2)
   {
      AssembleDiagonalPA_2D(de);
      if (lim_coeff) { AssembleDiagonalPA_C0_2D(de); }
      if (adapt_lim_gf.Size() > 0) { AssembleDiagonalPA_AdaptLim_2D(de); }
   }

   if (PA.dim == 3)
   {
      AssembleDiagonalPA_3D(de);
      if (lim_coeff) { AssembleDiagonalPA_C0_3D(de); }
      if (adapt_lim_gf.Size() > 0) { AssembleDiagonalPA_AdaptLim_3D(de); }
   }
}

void TMOP_Integrator::AddMultPA(const Vector &de, Vector &ye) const
{
   // This method must be called after AssemblePA().

   // Form the Vector of node positions, depending on what's the input.
   Vector xe(de.Size());
   xe.UseDevice(true);
   if (x_0)
   {
      // The input is the displacement.
      add(PA.X0, de, xe);
   }
   else { xe = de; }

   if (PA.Jtr_needs_update || targetC->UsesPhysicalCoordinates())
   {
      ComputeAllElementTargets(xe);
   }

   if (PA.dim == 2)
   {
      AddMultPA_2D(xe, ye);
      if (lim_coeff) { AddMultPA_C0_2D(xe, ye); }
      if (adapt_lim_gf.Size() > 0)
      {
         // AddMultPA_AdaptLim_2D uses the precomputed AdaptLim field gradient
         // at quadrature points (PA.ALFG). Ensure it is up-to-date for the
         // current mesh configuration.
         AssembleGradPA_AdaptLim_2D(xe);
         AddMultPA_AdaptLim_2D(xe, ye);
      }

   }

   if (PA.dim == 3)
   {
      AddMultPA_3D(xe, ye);
      if (lim_coeff) { AddMultPA_C0_3D(xe, ye); }
      if (adapt_lim_gf.Size() > 0)
      {
         AssembleGradPA_AdaptLim_3D(xe);
         AddMultPA_AdaptLim_3D(xe, ye);
      }
   }
}

void TMOP_Integrator::AddMultGradPA(const Vector &re, Vector &ce) const
{
   // This method must be called after AssembleGradPA().

   MFEM_VERIFY(PA.Jtr_needs_update == false, "");

   if (targetC->UsesPhysicalCoordinates())
   {
      MFEM_VERIFY(PA.Jtr_debug_grad == true,
                  "AssembleGradPA() was not called or "
                  "Jtr was overwritten by another method!");
   }

   if (PA.dim == 2)
   {
      AddMultGradPA_2D(re, ce);
      if (lim_coeff) { AddMultGradPA_C0_2D(re, ce); }
      if (adapt_lim_gf.Size() > 0) { AddMultGradPA_AdaptLim_2D(re, ce); }
   }

   if (PA.dim == 3)
   {
      AddMultGradPA_3D(re, ce);
      if (lim_coeff) { AddMultGradPA_C0_3D(re, ce); }
      if (adapt_lim_gf.Size() > 0) { AddMultGradPA_AdaptLim_3D(re, ce); }
   }
}

real_t TMOP_Integrator::GetLocalStateEnergyPA(const Vector &de) const
{
   // This method must be called after AssemblePA().

   // Form the Vector of node positions, depending on what's the input.
   Vector xe(de.Size());
   xe.UseDevice(true);
   if (x_0)
   {
      // The input is the displacement.
      add(PA.X0, de, xe);
   }
   else { xe = de; }

   real_t energy = 0.0;

   if (PA.Jtr_needs_update || targetC->UsesPhysicalCoordinates())
   {
      ComputeAllElementTargets(xe);
   }

   if (PA.dim == 2)
   {
      GetLocalStateEnergyPA_2D(xe, energy);
      if (lim_coeff) { energy += GetLocalStateEnergyPA_C0_2D(xe); }
      if (adapt_lim_gf.Size() > 0)
      { energy += GetLocalStateEnergyPA_AdaptLim_2D(); }
   }

   if (PA.dim == 3)
   {
      GetLocalStateEnergyPA_3D(xe, energy);
      if (lim_coeff) { energy += GetLocalStateEnergyPA_C0_3D(xe); }
      if (adapt_lim_gf.Size() > 0)
      { energy += GetLocalStateEnergyPA_AdaptLim_3D(); }
   }

   return energy;
}

} // namespace mfem
