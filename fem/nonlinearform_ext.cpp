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

// Implementations of classes FABilinearFormExtension, EABilinearFormExtension,
// PABilinearFormExtension and MFBilinearFormExtension.

#include "../general/forall.hpp"
#include "nonlinearform.hpp"
#include "ceed/interface/util.hpp"

namespace mfem
{

// Add to y the entries of x of the elements whose attribute is marked in
// markers. Both are E-vectors with nd entries per element. This is the same
// as AddWithMarkers_ in bilinearform_ext.cpp.
static void AddWithMarkers_(const int ne, const int nd, const Vector &x,
                            const Array<int> &markers,
                            const Array<int> &attributes, Vector &y)
{
   const auto d_x = Reshape(x.Read(), nd, ne);
   const auto d_m = Reshape(markers.Read(), markers.Size());
   const auto d_attr = Reshape(attributes.Read(), ne);
   auto d_y = Reshape(y.ReadWrite(), nd, ne);
   mfem::forall(ne, [=] MFEM_HOST_DEVICE (int e)
   {
      const int attr = d_attr[e];
      if (attr <= 0 || d_m[attr - 1] == 0) { return; }
      for (int i = 0; i < nd; ++i)
      {
         d_y(i, e) += d_x(i, e);
      }
   });
}

// Accumulate into the E-vector y the contribution of an integrator, which
// add_contribution adds on every element to the E-vector it is given. Without
// markers, add_contribution adds into y directly. With markers, it adds into
// the zeroed work vector tmp, and only the elements with a marked attribute
// are then added to y.
template <typename AddContribution>
static void AddMarkedContribution_(const Array<int> *markers,
                                   const Array<int> *attributes,
                                   Vector &tmp, Vector &y,
                                   AddContribution &&add_contribution)
{
   if (!markers)
   {
      add_contribution(y);
      return;
   }
   MFEM_ASSERT(attributes, "Assemble() must be called first");
   const int ne = attributes->Size();
   if (ne == 0) { return; }
   tmp.SetSize(y.Size());
   tmp.UseDevice(true);
   tmp = 0.0;
   add_contribution(tmp);
   AddWithMarkers_(ne, y.Size() / ne, tmp, *markers, *attributes, y);
}

NonlinearFormExtension::NonlinearFormExtension(const NonlinearForm *nlf)
   : Operator(nlf->FESpace()->GetVSize()), nlf(nlf) { }

PANonlinearFormExtension::PANonlinearFormExtension(const NonlinearForm *nlf):
   NonlinearFormExtension(nlf),
   fes(*nlf->FESpace()),
   dnfi(*nlf->GetDNFI()),
   dnfi_marker(*nlf->GetDNFI_Marker()),
   elemR(nullptr),
   elem_attributes(nullptr),
   Grad(*this)
{
   if (!DeviceCanUseCeed())
   {
      elemR = fes.GetElementRestriction(ElementDofOrdering::LEXICOGRAPHIC);
      // TODO: optimize for the case when 'elemR' is identity
      xe.SetSize(elemR->Height(), Device::GetMemoryType());
      ye.SetSize(elemR->Height(), Device::GetMemoryType());
   }
   ye.UseDevice(true);
}

real_t PANonlinearFormExtension::GetGridFunctionEnergy(const Vector &x) const
{
   real_t energy = 0.0;
   // The integrators return the energy summed over all the elements, so it
   // cannot be restricted to the marked elements afterwards
   for (int i = 0; i < dnfi.Size(); i++)
   {
      MFEM_VERIFY(dnfi_marker[i] == NULL,
                  "GetGridFunctionEnergy does not support element markers with "
                  "partial assembly");
   }

   elemR->Mult(x, xe);
   for (int i = 0; i < dnfi.Size(); i++)
   {
      energy += dnfi[i]->GetLocalStateEnergyPA(xe);
   }
   return energy;
}

void PANonlinearFormExtension::Assemble()
{
   MFEM_VERIFY(nlf->GetInteriorFaceIntegrators().Size() == 0 &&
               nlf->GetBdrFaceIntegrators().Size() == 0,
               "face integrators are not supported yet");

   for (int i = 0; i < dnfi.Size(); ++i) { dnfi[i]->AssemblePA(fes); }

   // Gather the attributes of all the elements, for the integrators that are
   // restricted to the elements with marked attributes
   const Mesh &mesh = *fes.GetMesh();
   elem_attributes = &mesh.GetElementAttributes();
   const int max_attr = mesh.attributes.Size() ? mesh.attributes.Max() : 0;
   for (int i = 0; i < dnfi.Size(); ++i)
   {
      if (dnfi_marker[i] == NULL) { continue; }
      MFEM_VERIFY(dnfi_marker[i]->Size() == max_attr,
                  "invalid element marker for domain integrator #"
                  << i << ", counting from zero");
      MFEM_VERIFY(!DeviceCanUseCeed(),
                  "Element markers are not supported with libCEED");
   }
}

void PANonlinearFormExtension::Mult(const Vector &x, Vector &y) const
{
   if (!DeviceCanUseCeed())
   {
      ye = 0.0;
      elemR->Mult(x, xe);
      for (int i = 0; i < dnfi.Size(); ++i)
      {
         auto add_mult = [&](Vector &y_e) { dnfi[i]->AddMultPA(xe, y_e); };
         AddMarkedContribution_(dnfi_marker[i], elem_attributes, tmp_evec, ye,
                                add_mult);
      }
      elemR->MultTranspose(ye, y);
   }
   else
   {
      y.UseDevice(true); // typically this is a large vector, so store on device
      y = 0.0;
      for (int i = 0; i < dnfi.Size(); ++i)
      {
         dnfi[i]->AddMultPA(x, y);
      }
   }
}

Operator &PANonlinearFormExtension::GetGradient(const Vector &x) const
{
   Grad.AssembleGrad(x);
   return Grad;
}

void PANonlinearFormExtension::Update()
{
   height = width = fes.GetVSize();
   elemR = fes.GetElementRestriction(ElementDofOrdering::LEXICOGRAPHIC);
   xe.SetSize(elemR->Height());
   ye.SetSize(elemR->Height());
   Grad.Update();
}

PANonlinearFormExtension::Gradient::Gradient(const PANonlinearFormExtension &e):
   Operator(e.Height()), ext(e)
{ }

void PANonlinearFormExtension::Gradient::AssembleGrad(const Vector &g)
{
   if (DeviceCanUseCeed())
   {
      for (int i = 0; i < ext.dnfi.Size(); ++i)
      {
         MFEM_VERIFY(dynamic_cast<VectorConvectionNLFIntegrator *>
                     (ext.dnfi[i]) == nullptr,
                     "VectorConvectionNLFIntegrator PA gradients are not supported "
                     "with the libCEED backend");
      }
   }

   ext.elemR->Mult(g, ext.xe);
   for (int i = 0; i < ext.dnfi.Size(); ++i)
   {
      ext.dnfi[i]->AssembleGradPA(ext.xe, ext.fes);
   }
}

void PANonlinearFormExtension::Gradient::Mult(const Vector &x, Vector &y) const
{
   ext.ye = 0.0;
   ext.elemR->Mult(x, ext.xe);
   for (int i = 0; i < ext.dnfi.Size(); ++i)
   {
      auto add_mult_grad = [&](Vector &y_e)
      {
         ext.dnfi[i]->AddMultGradPA(ext.xe, y_e);
      };
      AddMarkedContribution_(ext.dnfi_marker[i], ext.elem_attributes,
                             ext.tmp_evec, ext.ye, add_mult_grad);
   }
   ext.elemR->MultTranspose(ext.ye, y);
}

void PANonlinearFormExtension::Gradient::AssembleDiagonal(Vector &diag) const
{
   MFEM_ASSERT(diag.Size() == Height(),
               "Vector for holding diagonal has wrong size!");
   ext.ye = 0.0;
   for (int i = 0; i < ext.dnfi.Size(); ++i)
   {
      auto assemble_diagonal = [&](Vector &d_e)
      {
         ext.dnfi[i]->AssembleGradDiagonalPA(d_e);
      };
      AddMarkedContribution_(ext.dnfi_marker[i], ext.elem_attributes,
                             ext.tmp_evec, ext.ye, assemble_diagonal);
   }
   ext.elemR->AbsMultTranspose(ext.ye, diag);
}

void PANonlinearFormExtension::Gradient::Update()
{
   height = width = ext.Height();
}


MFNonlinearFormExtension::MFNonlinearFormExtension(const NonlinearForm *form):
   NonlinearFormExtension(form), fes(*form->FESpace())
{
   if (!DeviceCanUseCeed())
   {
      const ElementDofOrdering ordering = ElementDofOrdering::LEXICOGRAPHIC;
      elem_restrict_lex = fes.GetElementRestriction(ordering);
      if (elem_restrict_lex) // replace with a check for not identity
      {
         localX.SetSize(elem_restrict_lex->Height(), Device::GetMemoryType());
         localY.SetSize(elem_restrict_lex->Height(), Device::GetMemoryType());
         localY.UseDevice(true); // ensure 'localY = 0.0' is done on device
      }
   }
}

void MFNonlinearFormExtension::Assemble()
{
   const Array<NonlinearFormIntegrator*> &integrators = *nlf->GetDNFI();
   const Array<Array<int>*> &markers = *nlf->GetDNFI_Marker();
   const int Ni = integrators.Size();
   for (int i = 0; i < Ni; ++i)
   {
      MFEM_VERIFY(markers[i] == NULL,
                  "Element markers are not supported with AssemblyLevel::NONE");
      integrators[i]->AssembleMF(fes);
   }
}

void MFNonlinearFormExtension::Mult(const Vector &x, Vector &y) const
{
   const Array<NonlinearFormIntegrator*> &integrators = *nlf->GetDNFI();
   const int iSz = integrators.Size();
   // replace the check 'elem_restrict_lex' with a check for not identity
   if (elem_restrict_lex && !DeviceCanUseCeed())
   {
      elem_restrict_lex->Mult(x, localX);
      localY = 0.0;
      for (int i = 0; i < iSz; ++i)
      {
         integrators[i]->AddMultMF(localX, localY);
      }
      elem_restrict_lex->MultTranspose(localY, y);
   }
   else
   {
      y.UseDevice(true); // typically this is a large vector, so store on device
      y = 0.0;
      for (int i = 0; i < iSz; ++i)
      {
         integrators[i]->AddMultMF(x, y);
      }
   }
}

void MFNonlinearFormExtension::Update()
{
   height = width = fes.GetVSize();
   const ElementDofOrdering ordering = ElementDofOrdering::LEXICOGRAPHIC;
   elem_restrict_lex = fes.GetElementRestriction(ordering);
   if (elem_restrict_lex) // replace with a check for not identity
   {
      localX.SetSize(elem_restrict_lex->Height(), Device::GetMemoryType());
      localY.SetSize(elem_restrict_lex->Height(), Device::GetMemoryType());
   }
}

} // namespace mfem
