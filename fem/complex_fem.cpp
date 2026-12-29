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

#include "complex_fem.hpp"
#include "../general/forall.hpp"
#include "../general/text.hpp"

using namespace std;

namespace mfem
{

ComplexGridFunction::ComplexGridFunction(FiniteElementSpace *f)
   : Vector(2*(f->GetVSize())), fes(f), fec_owned(NULL)
{
   UseDevice(true);
   this->Vector::operator=(0.0);

   gfr = new GridFunction();
   gfr->MakeRef(fes, *this, 0);

   gfi = new GridFunction();
   gfi->MakeRef(fes, *this, fes->GetVSize());

   fes_sequence = fes->GetSequence();
}

ComplexGridFunction::ComplexGridFunction(Mesh *m, std::istream &input)
   : Vector(), fes(NULL), fec_owned(NULL)
{
   string buff;

   // Grid functions are stored on the device
   UseDevice(true);

   input >> std::ws;
   getline(input, buff);  // 'ComplexGridFunction'
   filter_dos(buff);
   if (buff != "ComplexGridFunction")
   {
      MFEM_ABORT("unrecognized file header: " << buff);
   }

   fes = new FiniteElementSpace;
   fec_owned = fes->Load(m, input);

   skip_comment_lines(input, '#');
   istream::int_type next_char = input.peek();
   if (next_char == 'N') // First letter of "NURBS_patches"
   {
      getline(input, buff);
      filter_dos(buff);
      if (buff == "NURBS_patches")
      {
         MFEM_ABORT("NURBS not yet supported with ComplexGridFunction objects");
      }
      else
      {
         MFEM_ABORT("unknown section: " << buff);
      }
   }
   else
   {
      Vector::Load(input, 2*fes->GetVSize());

      // if the mesh is a legacy (v1.1) NC mesh, it has old vertex ordering
      if (fes->Nonconforming() &&
          fes->GetMesh()->ncmesh->IsLegacyLoaded())
      {
         // LegacyNCReorder();
         MFEM_ABORT("LegacyNCReorder not supported for "
                    "ComplexGridFunction objects");
      }
   }

   gfr = new GridFunction();
   gfr->MakeRef(fes, *this, 0);

   gfi = new GridFunction();
   gfi->MakeRef(fes, *this, fes->GetVSize());

   fes_sequence = fes->GetSequence();
}

ComplexGridFunction::ComplexGridFunction(const ComplexGridFunction &rhs)
   : Vector(rhs), fes(rhs.fes), fec_owned(NULL), fes_sequence(rhs.fes_sequence)
{
   UseDevice(true);

   // the real and imaginary parts have to alias the copy's own data
   gfr = new GridFunction(*rhs.gfr);
   gfr->Vector::MakeRef(*this, 0, rhs.gfr->Size());

   gfi = new GridFunction(*rhs.gfi);
   gfi->Vector::MakeRef(*this, rhs.gfr->Size(), rhs.gfi->Size());
}

void ComplexGridFunction::Destroy()
{
   delete gfr; delete gfi;

   if (fec_owned)
   {
      delete fes;
      delete fec_owned;
      fec_owned = NULL;
   }
}

void
ComplexGridFunction::Update()
{
   if (fes->GetSequence() == fes_sequence)
   {
      return; // space and grid function are in sync, no-op
   }
   fes_sequence = fes->GetSequence();

   const int vsize = fes->GetVSize();

   const Operator *T = fes->GetUpdateOperator();
   if (T)
   {
      // Update the individual GridFunction objects. This will allocate new data
      // arrays for each GridFunction.
      gfr->Update();
      gfi->Update();

      // Our data array now contains old data as well as being the wrong size so
      // reallocate it.
      UseDevice(true);
      this->SetSize(2 * vsize);
      this->Vector::operator=(0.0);

      // Create temporary vectors which point to the new data array
      Vector gf_r; gf_r.MakeRef(*this, 0, vsize);
      Vector gf_i; gf_i.MakeRef(*this, vsize, vsize);

      // Copy the updated GridFunctions into the new data array
      gf_r = *gfr;
      gf_i = *gfi;
      gf_r.SyncAliasMemory(*this);
      gf_i.SyncAliasMemory(*this);

      // Replace the individual data arrays with pointers into the new data
      // array
      gfr->MakeRef(*this, 0, vsize);
      gfi->MakeRef(*this, vsize, vsize);
   }
   else
   {
      // The existing data will not be transferred to the new GridFunctions so
      // delete it and allocate a new array
      UseDevice(true);
      this->SetSize(2 * vsize);
      this->Vector::operator=(0.0);

      // Point the individual GridFunctions to the new data array
      gfr->MakeRef(*this, 0, vsize);
      gfi->MakeRef(*this, vsize, vsize);

      // These updates will only set the proper 'sequence' value within the
      // individual GridFunction objects because their sizes are already correct
      gfr->Update();
      gfi->Update();
   }
}

int ComplexGridFunction::VectorDim() const
{
   const FiniteElement *fe = fes->GetTypicalFE();
   if (!fe || fe->GetRangeType() == FiniteElement::SCALAR)
   {
      return fes->GetVDim();
   }
   return fes->GetVDim()*std::max(fes->GetMesh()->SpaceDimension(),
                                  fe->GetRangeDim());
}

void
ComplexGridFunction::ProjectCoefficient(Coefficient &real_coeff,
                                        Coefficient &imag_coeff)
{
   gfr->SyncMemory(*this);
   gfi->SyncMemory(*this);
   gfr->ProjectCoefficient(real_coeff);
   gfi->ProjectCoefficient(imag_coeff);
   gfr->SyncAliasMemory(*this);
   gfi->SyncAliasMemory(*this);
}

void
ComplexGridFunction::ProjectCoefficient(Coefficient &real_coeff)
{
   gfr->SyncMemory(*this);
   gfi->SyncMemory(*this);
   gfr->ProjectCoefficient(real_coeff);
   *gfi = 0.0;
   gfr->SyncAliasMemory(*this);
   gfi->SyncAliasMemory(*this);
}

void
ComplexGridFunction::ProjectCoefficient(ComplexCoefficient &coeff)
{
   this->ProjectCoefficient(coeff.real(), coeff.imag());
}

void
ComplexGridFunction::ProjectCoefficient(VectorCoefficient &real_vcoeff,
                                        VectorCoefficient &imag_vcoeff)
{
   gfr->SyncMemory(*this);
   gfi->SyncMemory(*this);
   gfr->ProjectCoefficient(real_vcoeff);
   gfi->ProjectCoefficient(imag_vcoeff);
   gfr->SyncAliasMemory(*this);
   gfi->SyncAliasMemory(*this);
}

void
ComplexGridFunction::ProjectCoefficient(VectorCoefficient &real_vcoeff)
{
   gfr->SyncMemory(*this);
   gfi->SyncMemory(*this);
   gfr->ProjectCoefficient(real_vcoeff);
   *gfi = 0.0;
   gfr->SyncAliasMemory(*this);
   gfi->SyncAliasMemory(*this);
}

void
ComplexGridFunction::ProjectCoefficient(ComplexVectorCoefficient &vcoeff)
{
   this->ProjectCoefficient(vcoeff.real(), vcoeff.imag());
}

void
ComplexGridFunction::ProjectBdrCoefficient(Coefficient &real_coeff,
                                           Coefficient &imag_coeff,
                                           Array<int> &attr)
{
   gfr->SyncMemory(*this);
   gfi->SyncMemory(*this);
   gfr->ProjectBdrCoefficient(real_coeff, attr);
   gfi->ProjectBdrCoefficient(imag_coeff, attr);
   gfr->SyncAliasMemory(*this);
   gfi->SyncAliasMemory(*this);
}

void
ComplexGridFunction::ProjectBdrCoefficient(Coefficient &real_coeff,
                                           Array<int> &attr)
{
   ConstantCoefficient zero_coeff(0.0);
   gfr->SyncMemory(*this);
   gfi->SyncMemory(*this);
   gfr->ProjectBdrCoefficient(real_coeff, attr);
   gfi->ProjectBdrCoefficient(zero_coeff, attr);
   gfr->SyncAliasMemory(*this);
   gfi->SyncAliasMemory(*this);
}

void
ComplexGridFunction::ProjectBdrCoefficient(ComplexCoefficient &coeff,
                                           Array<int> &attr)
{
   this->ProjectBdrCoefficient(coeff.real(), coeff.imag(), attr);
}

void
ComplexGridFunction::ProjectBdrCoefficientNormal(VectorCoefficient &real_vcoeff,
                                                 VectorCoefficient &imag_vcoeff,
                                                 Array<int> &attr)
{
   gfr->SyncMemory(*this);
   gfi->SyncMemory(*this);
   gfr->ProjectBdrCoefficientNormal(real_vcoeff, attr);
   gfi->ProjectBdrCoefficientNormal(imag_vcoeff, attr);
   gfr->SyncAliasMemory(*this);
   gfi->SyncAliasMemory(*this);
}

void
ComplexGridFunction::ProjectBdrCoefficientNormal(VectorCoefficient &real_vcoeff,
                                                 Array<int> &attr)
{
   Vector zero_vec(real_vcoeff.GetVDim()); zero_vec = 0.;
   VectorConstantCoefficient zero_vcoeff(zero_vec);
   gfr->SyncMemory(*this);
   gfi->SyncMemory(*this);
   gfr->ProjectBdrCoefficientNormal(real_vcoeff, attr);
   gfi->ProjectBdrCoefficientNormal(zero_vcoeff, attr);
   gfr->SyncAliasMemory(*this);
   gfi->SyncAliasMemory(*this);
}

void
ComplexGridFunction::ProjectBdrCoefficientNormal(
   ComplexVectorCoefficient &vcoeff,
   Array<int> &attr)
{
   this->ProjectBdrCoefficientNormal(vcoeff.real(), vcoeff.imag(), attr);
}

void
ComplexGridFunction::ProjectBdrCoefficientTangent(VectorCoefficient
                                                  &real_vcoeff,
                                                  VectorCoefficient
                                                  &imag_vcoeff,
                                                  Array<int> &attr)
{
   gfr->SyncMemory(*this);
   gfi->SyncMemory(*this);
   gfr->ProjectBdrCoefficientTangent(real_vcoeff, attr);
   gfi->ProjectBdrCoefficientTangent(imag_vcoeff, attr);
   gfr->SyncAliasMemory(*this);
   gfi->SyncAliasMemory(*this);
}

void
ComplexGridFunction::ProjectBdrCoefficientTangent(VectorCoefficient
                                                  &real_vcoeff,
                                                  Array<int> &attr)
{
   Vector zero_vec(real_vcoeff.GetVDim()); zero_vec = 0.;
   VectorConstantCoefficient zero_vcoeff(zero_vec);
   gfr->SyncMemory(*this);
   gfi->SyncMemory(*this);
   gfr->ProjectBdrCoefficientTangent(real_vcoeff, attr);
   gfi->ProjectBdrCoefficientTangent(zero_vcoeff, attr);
   gfr->SyncAliasMemory(*this);
   gfi->SyncAliasMemory(*this);
}

void
ComplexGridFunction::ProjectBdrCoefficientTangent(
   ComplexVectorCoefficient &vcoeff,
   Array<int> &attr)
{
   this->ProjectBdrCoefficientTangent(vcoeff.real(), vcoeff.imag(), attr);
}

real_t
ComplexGridFunction::ComputeL2Error(Coefficient &re_exsol,
                                    Coefficient &im_exsol,
                                    const IntegrationRule *irs[],
                                    const Array<int> *elems) const
{
   real_t err_r = gfr->ComputeL2Error(re_exsol, irs, elems);
   real_t err_i = gfi->ComputeL2Error(im_exsol, irs, elems);

   return std::hypot(err_r, err_i);
}

real_t
ComplexGridFunction::ComputeL2Error(Coefficient &re_exsol,
                                    const IntegrationRule *irs[],
                                    const Array<int> *elems) const
{
   ConstantCoefficient zero_coef(0.0);

   real_t err_r = gfr->ComputeL2Error(re_exsol, irs, elems);
   real_t err_i = gfi->ComputeL2Error(zero_coef, irs, elems);

   return std::hypot(err_r, err_i);
}

real_t
ComplexGridFunction::ComputeL2Error(VectorCoefficient &re_exsol,
                                    VectorCoefficient &im_exsol,
                                    const IntegrationRule *irs[],
                                    const Array<int> *elems) const
{
   real_t err_r = gfr->ComputeL2Error(re_exsol, irs, elems);
   real_t err_i = gfi->ComputeL2Error(im_exsol, irs, elems);

   return std::hypot(err_r, err_i);
}

real_t
ComplexGridFunction::ComputeL2Error(VectorCoefficient &re_exsol,
                                    const IntegrationRule *irs[],
                                    const Array<int> *elems) const
{
   Vector zero_vec(re_exsol.GetVDim()); zero_vec = 0.0;
   VectorConstantCoefficient zero_coef(zero_vec);

   real_t err_r = gfr->ComputeL2Error(re_exsol, irs, elems);
   real_t err_i = gfi->ComputeL2Error(zero_coef, irs, elems);

   return std::hypot(err_r, err_i);
}

real_t
ComplexGridFunction::ComputeLpError(const real_t p,
                                    Coefficient &exsolr,
                                    Coefficient &exsoli,
                                    Coefficient *weight,
                                    const IntegrationRule *irs[],
                                    const Array<int> *elems) const
{
   real_t error = 0.0;
   const FiniteElement *fe;
   ElementTransformation *T;
   Vector valsr;
   Vector valsi;

   const GridFunction& gf_r = real();
   const GridFunction& gf_i = imag();

   for (int i = 0; i < fes->GetNE(); i++)
   {
      if (elems != NULL && (*elems)[i] == 0) { continue; }
      fe = fes->GetFE(i);
      const IntegrationRule *ir;
      if (irs)
      {
         ir = irs[fe->GetGeomType()];
      }
      else
      {
         int intorder = 2*fe->GetOrder() + 3;
         ir = &(IntRules.Get(fe->GetGeomType(), intorder));
      }
      real_t elem_error = 0.0;
      gf_r.GetValues(i, *ir, valsr);
      gf_i.GetValues(i, *ir, valsi);
      T = fes->GetElementTransformation(i);
      for (int j = 0; j < ir->GetNPoints(); j++)
      {
         const IntegrationPoint &ip = ir->IntPoint(j);
         T->SetIntPoint(&ip);
         real_t diffr = valsr(j) - exsolr.Eval(*T, ip);
         real_t diffi = valsi(j) - exsoli.Eval(*T, ip);
         real_t diff = std::hypot(diffr, diffi);
         if (p < infinity())
         {
            diff = pow(diff, p);
            if (weight)
            {
               diff *= weight->Eval(*T, ip);
            }
            elem_error += ip.weight * T->Weight() * diff;
         }
         else
         {
            if (weight)
            {
               diff *= weight->Eval(*T, ip);
            }
            error = std::max(error, diff);
         }
      }
      if (p < infinity())
      {
         // negative quadrature weights may cause the error to be negative
         error += fabs(elem_error);
      }
   }

   if (p < infinity())
   {
      error = pow(error, 1./p);
   }

   return error;
}

void ComplexGridFunction::Save(std::ostream &os) const
{
   os << "ComplexGridFunction\n";
   fes->Save(os);
   os << '\n';
   if (fes->GetOrdering() == Ordering::byNODES)
   {
      Vector::Print(os, 1);
   }
   else
   {
      Vector::Print(os, fes->GetVDim());
   }
   os.flush();
}

void ComplexGridFunction::Save(const char *fname, int precision) const
{
   ofstream ofs(fname);
   ofs.precision(precision);
   Save(ofs);
}

std::ostream &operator<<(std::ostream &os, const ComplexGridFunction &sol)
{
   sol.Save(os);
   return os;
}


ComplexLinearForm::ComplexLinearForm(FiniteElementSpace *fes,
                                     ComplexOperator::Convention convention)
   : Vector(2*(fes->GetVSize())),
     conv(convention)
{
   UseDevice(true);
   this->Vector::operator=(0.0);

   lfr = new LinearForm();
   lfr->MakeRef(fes, *this, 0);

   lfi = new LinearForm();
   lfi->MakeRef(fes, *this, fes->GetVSize());
}

ComplexLinearForm::ComplexLinearForm(FiniteElementSpace *fes,
                                     LinearForm *lf_r, LinearForm *lf_i,
                                     ComplexOperator::Convention convention)
   : Vector(2*(fes->GetVSize())),
     conv(convention)
{
   UseDevice(true);
   this->Vector::operator=(0.0);

   lfr = new LinearForm(fes, lf_r);
   lfi = new LinearForm(fes, lf_i);

   lfr->MakeRef(fes, *this, 0);
   lfi->MakeRef(fes, *this, fes->GetVSize());
}

ComplexLinearForm::~ComplexLinearForm()
{
   delete lfr;
   delete lfi;
}

void
ComplexLinearForm::AddDomainIntegrator(LinearFormIntegrator *lfi_real,
                                       LinearFormIntegrator *lfi_imag)
{
   if ( lfi_real ) { lfr->AddDomainIntegrator(lfi_real); }
   if ( lfi_imag ) { lfi->AddDomainIntegrator(lfi_imag); }
}

void
ComplexLinearForm::AddDomainIntegrator(LinearFormIntegrator *lfi_real,
                                       LinearFormIntegrator *lfi_imag,
                                       Array<int> &elem_attr_marker)
{
   if ( lfi_real ) { lfr->AddDomainIntegrator(lfi_real, elem_attr_marker); }
   if ( lfi_imag ) { lfi->AddDomainIntegrator(lfi_imag, elem_attr_marker); }
}

void
ComplexLinearForm::AddBoundaryIntegrator(LinearFormIntegrator *lfi_real,
                                         LinearFormIntegrator *lfi_imag)
{
   if ( lfi_real ) { lfr->AddBoundaryIntegrator(lfi_real); }
   if ( lfi_imag ) { lfi->AddBoundaryIntegrator(lfi_imag); }
}

void
ComplexLinearForm::AddBoundaryIntegrator(LinearFormIntegrator *lfi_real,
                                         LinearFormIntegrator *lfi_imag,
                                         Array<int> &bdr_attr_marker)
{
   if ( lfi_real ) { lfr->AddBoundaryIntegrator(lfi_real, bdr_attr_marker); }
   if ( lfi_imag ) { lfi->AddBoundaryIntegrator(lfi_imag, bdr_attr_marker); }
}

void
ComplexLinearForm::AddBdrFaceIntegrator(LinearFormIntegrator *lfi_real,
                                        LinearFormIntegrator *lfi_imag)
{
   if ( lfi_real ) { lfr->AddBdrFaceIntegrator(lfi_real); }
   if ( lfi_imag ) { lfi->AddBdrFaceIntegrator(lfi_imag); }
}

void
ComplexLinearForm::AddBdrFaceIntegrator(LinearFormIntegrator *lfi_real,
                                        LinearFormIntegrator *lfi_imag,
                                        Array<int> &bdr_attr_marker)
{
   if ( lfi_real ) { lfr->AddBdrFaceIntegrator(lfi_real, bdr_attr_marker); }
   if ( lfi_imag ) { lfi->AddBdrFaceIntegrator(lfi_imag, bdr_attr_marker); }
}

void
ComplexLinearForm::Update()
{
   FiniteElementSpace *fes = lfr->FESpace();
   this->Update(fes);
}

void
ComplexLinearForm::Update(FiniteElementSpace *fes)
{
   UseDevice(true);
   SetSize(2 * fes->GetVSize());
   this->Vector::operator=(0.0);

   lfr->MakeRef(fes, *this, 0);
   lfi->MakeRef(fes, *this, fes->GetVSize());
}

void
ComplexLinearForm::Assemble()
{
   lfr->SyncMemory(*this);
   lfi->SyncMemory(*this);
   lfr->Assemble();
   lfi->Assemble();
   if (conv == ComplexOperator::BLOCK_SYMMETRIC) { *lfi *= -1.0; }
   lfr->SyncAliasMemory(*this);
   lfi->SyncAliasMemory(*this);
}

complex_t
ComplexLinearForm::operator()(const ComplexGridFunction &gf) const
{
   real_t s = (conv == ComplexOperator::HERMITIAN) ? 1.0 : -1.0;
   lfr->SyncMemory(*this);
   lfi->SyncMemory(*this);
   return complex_t((*lfr)(gf.real()) - s * (*lfi)(gf.imag()),
                    (*lfr)(gf.imag()) + s * (*lfi)(gf.real()));
}


bool SesquilinearForm::RealInteg()
{
   int nint = blfr->GetFBFI()->Size() + blfr->GetDBFI()->Size() +
              blfr->GetBBFI()->Size() + blfr->GetBFBFI()->Size();
   return (nint != 0);
}

bool SesquilinearForm::ImagInteg()
{
   int nint = blfi->GetFBFI()->Size() + blfi->GetDBFI()->Size() +
              blfi->GetBBFI()->Size() + blfi->GetBFBFI()->Size();
   return (nint != 0);
}

SesquilinearForm::SesquilinearForm(FiniteElementSpace *f,
                                   ComplexOperator::Convention convention)
   : conv(convention),
     blfr(new BilinearForm(f)),
     blfi(new BilinearForm(f))
{}

SesquilinearForm::SesquilinearForm(FiniteElementSpace *f,
                                   BilinearForm *bfr, BilinearForm *bfi,
                                   ComplexOperator::Convention convention)
   : conv(convention),
     blfr(new BilinearForm(f,bfr)),
     blfi(new BilinearForm(f,bfi))
{}

void SesquilinearForm::SetDiagonalPolicy(mfem::Matrix::DiagonalPolicy dpolicy)
{
   diag_policy = dpolicy;
}

SesquilinearForm::~SesquilinearForm()
{
   delete blfr;
   delete blfi;
}

void SesquilinearForm::AddDomainIntegrator(BilinearFormIntegrator *bfi_real,
                                           BilinearFormIntegrator *bfi_imag)
{
   if (bfi_real) { blfr->AddDomainIntegrator(bfi_real); }
   if (bfi_imag) { blfi->AddDomainIntegrator(bfi_imag); }
}

void SesquilinearForm::AddDomainIntegrator(BilinearFormIntegrator *bfi_real,
                                           BilinearFormIntegrator *bfi_imag,
                                           Array<int> & elem_marker)
{
   if (bfi_real) { blfr->AddDomainIntegrator(bfi_real, elem_marker); }
   if (bfi_imag) { blfi->AddDomainIntegrator(bfi_imag, elem_marker); }
}

void
SesquilinearForm::AddBoundaryIntegrator(BilinearFormIntegrator *bfi_real,
                                        BilinearFormIntegrator *bfi_imag)
{
   if (bfi_real) { blfr->AddBoundaryIntegrator(bfi_real); }
   if (bfi_imag) { blfi->AddBoundaryIntegrator(bfi_imag); }
}

void
SesquilinearForm::AddBoundaryIntegrator(BilinearFormIntegrator *bfi_real,
                                        BilinearFormIntegrator *bfi_imag,
                                        Array<int> & bdr_marker)
{
   if (bfi_real) { blfr->AddBoundaryIntegrator(bfi_real, bdr_marker); }
   if (bfi_imag) { blfi->AddBoundaryIntegrator(bfi_imag, bdr_marker); }
}

void
SesquilinearForm::AddInteriorFaceIntegrator(BilinearFormIntegrator *bfi_real,
                                            BilinearFormIntegrator *bfi_imag)
{
   if (bfi_real) { blfr->AddInteriorFaceIntegrator(bfi_real); }
   if (bfi_imag) { blfi->AddInteriorFaceIntegrator(bfi_imag); }
}

void SesquilinearForm::AddBdrFaceIntegrator(BilinearFormIntegrator *bfi_real,
                                            BilinearFormIntegrator *bfi_imag)
{
   if (bfi_real) { blfr->AddBdrFaceIntegrator(bfi_real); }
   if (bfi_imag) { blfi->AddBdrFaceIntegrator(bfi_imag); }
}

void SesquilinearForm::AddBdrFaceIntegrator(BilinearFormIntegrator *bfi_real,
                                            BilinearFormIntegrator *bfi_imag,
                                            Array<int> &bdr_marker)
{
   if (bfi_real) { blfr->AddBdrFaceIntegrator(bfi_real, bdr_marker); }
   if (bfi_imag) { blfi->AddBdrFaceIntegrator(bfi_imag, bdr_marker); }
}

void
SesquilinearForm::Assemble(int skip_zeros)
{
   blfr->Assemble(skip_zeros);
   blfi->Assemble(skip_zeros);
}

void
SesquilinearForm::Finalize(int skip_zeros)
{
   blfr->Finalize(skip_zeros);
   blfi->Finalize(skip_zeros);
}

ComplexSparseMatrix *
SesquilinearForm::AssembleComplexSparseMatrix()
{
   return new ComplexSparseMatrix(&blfr->SpMat(),
                                  &blfi->SpMat(),
                                  false, false, conv);
}

void
SesquilinearForm::BuildComplexOperator(OperatorHandle &A_r,
                                       OperatorHandle &A_i,
                                       OperatorHandle &A) const
{
   // A = A_r + i A_i
   A.Clear();
   if ((!A_r.Ptr() || A_r.Type() == Operator::MFEM_SPARSEMAT) &&
       (!A_i.Ptr() || A_i.Type() == Operator::MFEM_SPARSEMAT))
   {
      ComplexSparseMatrix * A_sp =
         new ComplexSparseMatrix(A_r.As<SparseMatrix>(),
                                 A_i.As<SparseMatrix>(),
                                 A_r.OwnsOperator(),
                                 A_i.OwnsOperator(),
                                 conv);
      A.Reset<ComplexSparseMatrix>(A_sp, true);
   }
   else
   {
      ComplexOperator * A_op =
         new ComplexOperator(A_r.Ptr(),
                             A_i.Ptr(),
                             A_r.OwnsOperator(),
                             A_i.OwnsOperator(),
                             conv);
      A.Reset<ComplexOperator>(A_op, true);
   }
   A_r.SetOperatorOwner(false);
   A_i.SetOperatorOwner(false);
}

void
SesquilinearForm::FormLinearSystem(const Array<int> &ess_tdof_list,
                                   Vector &x, Vector &b,
                                   OperatorHandle &A,
                                   Vector &X, Vector &B,
                                   int ci)
{
   FiniteElementSpace *fes = blfr->FESpace();
   const int vsize = fes->GetVSize();

   // Allocate temporary vector
   Vector b_0;
   b_0.UseDevice(true);
   b_0.SetSize(vsize);
   b_0 = 0.0;

   // Extract the real and imaginary parts of the input vectors
   MFEM_ASSERT(x.Size() == 2 * vsize, "Input GridFunction of incorrect size!");
   x.Read();
   Vector x_r; x_r.MakeRef(x, 0, vsize);
   Vector x_i; x_i.MakeRef(x, vsize, vsize);

   MFEM_ASSERT(b.Size() == 2 * vsize, "Input LinearForm of incorrect size!");
   b.Read();
   Vector b_r; b_r.MakeRef(b, 0, vsize);
   Vector b_i; b_i.MakeRef(b, vsize, vsize);

   if (conv == ComplexOperator::BLOCK_SYMMETRIC) { b_i *= -1.0; }

   const int tvsize = fes->GetTrueVSize();
   OperatorHandle A_r, A_i;

   X.UseDevice(true);
   X.SetSize(2 * tvsize);
   X = 0.0;

   B.UseDevice(true);
   B.SetSize(2 * tvsize);
   B = 0.0;

   Vector X_r; X_r.MakeRef(X, 0, tvsize);
   Vector X_i; X_i.MakeRef(X, tvsize, tvsize);
   Vector B_r; B_r.MakeRef(B, 0, tvsize);
   Vector B_i; B_i.MakeRef(B, tvsize, tvsize);

   Vector X_0, B_0;

   if (RealInteg())
   {
      blfr->SetDiagonalPolicy(diag_policy);

      b_0 = b_r;
      blfr->FormLinearSystem(ess_tdof_list, x_r, b_0, A_r, X_0, B_0, ci);
      X_r = X_0; B_r = B_0;

      b_0 = b_i;
      blfr->FormLinearSystem(ess_tdof_list, x_i, b_0, A_r, X_0, B_0, ci);
      X_i = X_0; B_i = B_0;

      if (ImagInteg())
      {
         blfi->SetDiagonalPolicy(mfem::Matrix::DiagonalPolicy::DIAG_ZERO);

         b_0 = 0.0;
         blfi->FormLinearSystem(ess_tdof_list, x_i, b_0, A_i, X_0, B_0, false);
         B_r -= B_0;

         b_0 = 0.0;
         blfi->FormLinearSystem(ess_tdof_list, x_r, b_0, A_i, X_0, B_0, false);
         B_i += B_0;
      }
   }
   else if (ImagInteg())
   {
      blfi->SetDiagonalPolicy(diag_policy);

      b_0 = b_i;
      blfi->FormLinearSystem(ess_tdof_list, x_r, b_0, A_i, X_0, B_0, ci);
      X_r = X_0; B_i = B_0;

      b_0 = b_r; b_0 *= -1.0;
      blfi->FormLinearSystem(ess_tdof_list, x_i, b_0, A_i, X_0, B_0, ci);
      X_i = X_0; B_r = B_0; B_r *= -1.0;
   }
   else
   {
      MFEM_ABORT("Real and Imaginary part of the Sesquilinear form are empty");
   }

   if (RealInteg() && ImagInteg())
   {
      // Modify RHS and off-diagonal blocks (imaginary parts of the matrix) to
      // conform with standard essential BC treatment
      if (A_i.Is<ConstrainedOperator>())
      {
         const int n = ess_tdof_list.Size();
         auto d_B_r = B_r.Write();
         auto d_B_i = B_i.Write();
         auto d_X_r = X_r.Read();
         auto d_X_i = X_i.Read();
         auto d_idx = ess_tdof_list.Read();
         mfem::forall(n, [=] MFEM_HOST_DEVICE (int i)
         {
            const int j = d_idx[i];
            d_B_r[j] = d_X_r[j];
            d_B_i[j] = d_X_i[j];
         });
         A_i.As<ConstrainedOperator>()->SetDiagonalPolicy
         (mfem::Operator::DiagonalPolicy::DIAG_ZERO);
      }
   }

   if (conv == ComplexOperator::BLOCK_SYMMETRIC)
   {
      B_i *= -1.0;
      b_i *= -1.0;
   }

   x_r.SyncAliasMemory(x);
   x_i.SyncAliasMemory(x);
   b_r.SyncAliasMemory(b);
   b_i.SyncAliasMemory(b);

   X_r.SyncAliasMemory(X);
   X_i.SyncAliasMemory(X);
   B_r.SyncAliasMemory(B);
   B_i.SyncAliasMemory(B);

   BuildComplexOperator(A_r, A_i, A);
}

void
SesquilinearForm::FormSystemMatrix(const Array<int> &ess_tdof_list,
                                   OperatorHandle &A)

{
   OperatorHandle A_r, A_i;
   if (RealInteg())
   {
      blfr->SetDiagonalPolicy(diag_policy);
      blfr->FormSystemMatrix(ess_tdof_list, A_r);
   }
   if (ImagInteg())
   {
      blfi->SetDiagonalPolicy(RealInteg() ?
                              mfem::Matrix::DiagonalPolicy::DIAG_ZERO :
                              diag_policy);
      blfi->FormSystemMatrix(ess_tdof_list, A_i);
   }
   if (!RealInteg() && !ImagInteg())
   {
      MFEM_ABORT("Both Real and Imaginary part of the Sesquilinear form are empty");
   }

   if (RealInteg() && ImagInteg())
   {
      // Modify off-diagonal blocks (imaginary parts of the matrix) to conform
      // with standard essential BC treatment
      if (A_i.Is<ConstrainedOperator>())
      {
         A_i.As<ConstrainedOperator>()->SetDiagonalPolicy
         (mfem::Operator::DiagonalPolicy::DIAG_ZERO);
      }
   }

   BuildComplexOperator(A_r, A_i, A);
}

void
SesquilinearForm::RecoverFEMSolution(const Vector &X, const Vector &b,
                                     Vector &x)
{
   FiniteElementSpace *fes = blfr->FESpace();

   const SparseMatrix *P = fes->GetConformingProlongation();
   if (!P)
   {
      x = X;
      return;
   }

   const int vsize  = fes->GetVSize();
   const int tvsize = X.Size() / 2;

   X.Read();
   Vector X_r; X_r.MakeRef(const_cast<Vector&>(X), 0, tvsize);
   Vector X_i; X_i.MakeRef(const_cast<Vector&>(X), tvsize, tvsize);

   x.Write();
   Vector x_r; x_r.MakeRef(x, 0, vsize);
   Vector x_i; x_i.MakeRef(x, vsize, vsize);

   // Apply conforming prolongation
   P->Mult(X_r, x_r);
   P->Mult(X_i, x_i);

   x_r.SyncAliasMemory(x);
   x_i.SyncAliasMemory(x);
}

void
SesquilinearForm::Update(FiniteElementSpace *nfes)
{
   if ( blfr ) { blfr->Update(nfes); }
   if ( blfi ) { blfi->Update(nfes); }
}

bool
MixedSesquilinearForm::RealInteg()
{
   int nint = mblfr->GetDBFI()->Size() + mblfr->GetBBFI()->Size() +
              mblfr->GetFBFI()->Size() + mblfr->GetBFBFI()->Size() +
              mblfr->GetTFBFI()->Size() + mblfr->GetBTFBFI()->Size();
   return (nint != 0);
}

bool
MixedSesquilinearForm::ImagInteg()
{
   int nint = mblfi->GetDBFI()->Size() + mblfi->GetBBFI()->Size() +
              mblfi->GetFBFI()->Size() + mblfi->GetBFBFI()->Size() +
              mblfi->GetTFBFI()->Size() + mblfi->GetBTFBFI()->Size();
   return (nint != 0);
}

MixedSesquilinearForm::MixedSesquilinearForm(FiniteElementSpace * trial_fes,
                                             FiniteElementSpace * test_fes,
                                             ComplexOperator::Convention convention)
   : conv(convention),
     mblfr(new mfem::MixedBilinearForm(trial_fes, test_fes)),
     mblfi(new mfem::MixedBilinearForm(trial_fes, test_fes))
{
}

MixedSesquilinearForm::MixedSesquilinearForm(FiniteElementSpace * trial_fes,
                                             FiniteElementSpace * test_fes,
                                             MixedBilinearForm * bfr,
                                             MixedBilinearForm * bfi,
                                             ComplexOperator::Convention convention)
   : conv(convention),
     mblfr(new MixedBilinearForm(trial_fes, test_fes, bfr)),
     mblfi(new MixedBilinearForm(trial_fes, test_fes, bfi))
{
}

MixedSesquilinearForm::~MixedSesquilinearForm()
{
   delete mblfr;
   delete mblfi;
}

void
MixedSesquilinearForm::AddDomainIntegrator(BilinearFormIntegrator * bfi_real,
                                           BilinearFormIntegrator * bfi_imag)
{
   if (bfi_real)
   {
      mblfr->AddDomainIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      mblfi->AddDomainIntegrator(bfi_imag);
   }
}

void
MixedSesquilinearForm::AddDomainIntegrator(BilinearFormIntegrator * bfi_real,
                                           BilinearFormIntegrator * bfi_imag,
                                           Array<int> & elem_marker)
{
   if (bfi_real)
   {
      mblfr->AddDomainIntegrator(bfi_real, elem_marker);
   }
   if (bfi_imag)
   {
      mblfi->AddDomainIntegrator(bfi_imag, elem_marker);
   }
}

void
MixedSesquilinearForm::AddBoundaryIntegrator(BilinearFormIntegrator * bfi_real,
                                             BilinearFormIntegrator * bfi_imag)
{
   if (bfi_real)
   {
      mblfr->AddBoundaryIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      mblfi->AddBoundaryIntegrator(bfi_imag);
   }
}

void
MixedSesquilinearForm::AddBoundaryIntegrator(BilinearFormIntegrator * bfi_real,
                                             BilinearFormIntegrator * bfi_imag,
                                             Array<int> & bdr_marker)
{
   if (bfi_real)
   {
      mblfr->AddBoundaryIntegrator(bfi_real, bdr_marker);
   }
   if (bfi_imag)
   {
      mblfi->AddBoundaryIntegrator(bfi_imag, bdr_marker);
   }
}

void
MixedSesquilinearForm::AddInteriorFaceIntegrator(BilinearFormIntegrator *
                                                 bfi_real,
                                                 BilinearFormIntegrator * bfi_imag)
{
   if (bfi_real)
   {
      mblfr->AddInteriorFaceIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      mblfi->AddInteriorFaceIntegrator(bfi_imag);
   }
}

void
MixedSesquilinearForm::AddBdrFaceIntegrator(BilinearFormIntegrator * bfi_real,
                                            BilinearFormIntegrator * bfi_imag)
{
   if (bfi_real)
   {
      mblfr->AddBdrFaceIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      mblfi->AddBdrFaceIntegrator(bfi_imag);
   }
}

void
MixedSesquilinearForm::AddBdrFaceIntegrator(BilinearFormIntegrator * bfi_real,
                                            BilinearFormIntegrator * bfi_imag,
                                            Array<int> & bdr_marker)
{
   if (bfi_real)
   {
      mblfr->AddBdrFaceIntegrator(bfi_real, bdr_marker);
   }
   if (bfi_imag)
   {
      mblfi->AddBdrFaceIntegrator(bfi_imag, bdr_marker);
   }
}

void MixedSesquilinearForm::AddTraceFaceIntegrator(BilinearFormIntegrator *
                                                   bfi_real,
                                                   BilinearFormIntegrator * bfi_imag)
{
   if (bfi_real)
   {
      mblfr->AddTraceFaceIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      mblfi->AddTraceFaceIntegrator(bfi_imag);
   }
}

void MixedSesquilinearForm::AddBdrTraceFaceIntegrator(BilinearFormIntegrator
                                                      *bfi_real,
                                                      BilinearFormIntegrator *bfi_imag)
{
   if (bfi_real)
   {
      mblfr->AddBdrTraceFaceIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      mblfi->AddBdrTraceFaceIntegrator(bfi_imag);
   }
}

void MixedSesquilinearForm::AddBdrTraceFaceIntegrator(BilinearFormIntegrator
                                                      *bfi_real,
                                                      BilinearFormIntegrator *bfi_imag,
                                                      Array<int> &bdr_marker)
{
   if (bfi_real)
   {
      mblfr->AddBdrTraceFaceIntegrator(bfi_real, bdr_marker);
   }
   if (bfi_imag)
   {
      mblfi->AddBdrTraceFaceIntegrator(bfi_imag, bdr_marker);
   }
}

void
MixedSesquilinearForm::Assemble(int skip_zeros)
{
   mblfr->Assemble(skip_zeros);
   mblfi->Assemble(skip_zeros);
}

void
MixedSesquilinearForm::Finalize(int skip_zeros)
{
   mblfr->Finalize(skip_zeros);
   mblfi->Finalize(skip_zeros);
}

ComplexSparseMatrix *
MixedSesquilinearForm::AssembleComplexSparseMatrix()
{
   return new mfem::ComplexSparseMatrix(
             &mblfr->SpMat(), &mblfi->SpMat(), false, false, conv);
}

void
MixedSesquilinearForm::FormRectangularLinearSystem(const Array<int> &
                                                   ess_trial_tdof_list,
                                                   const Array<int> & ess_test_tdof_list,
                                                   Vector & x,
                                                   Vector & b,
                                                   OperatorHandle & A,
                                                   Vector & X,
                                                   Vector & B)
{
   FiniteElementSpace * fes_trial = mblfr->TrialFESpace();
   FiniteElementSpace * fes_test = mblfr->TestFESpace();
   const int vsize_trial = fes_trial->GetVSize();
   const int vsize_test = fes_test->GetVSize();

   // Allocate temporary Vector
   Vector b_0;
   b_0.UseDevice(true);
   b_0.SetSize(vsize_test);
   b_0 = 0.0;

   // Extract the real and imaginary parts of the input Vectors
   MFEM_ASSERT(x.Size() == 2 * vsize_trial,
               "Input GridFunction of incorrect size!");
   x.Read();
   Vector x_r;
   x_r.MakeRef(x, 0, vsize_trial);
   Vector x_i;
   x_i.MakeRef(x, vsize_trial, vsize_trial);

   MFEM_ASSERT(b.Size() == 2 * vsize_test, "Input LinearForm of incorrect size!");
   b.Read();
   Vector b_r;
   b_r.MakeRef(b, 0, vsize_test);
   Vector b_i;
   b_i.MakeRef(b, vsize_test, vsize_test);

   if (conv == ComplexOperator::BLOCK_SYMMETRIC)
   {
      b_i *= -1.0;
   }

   const int tvsize_trial = fes_trial->GetTrueVSize();
   const int tvsize_test = fes_test->GetTrueVSize();
   OperatorHandle A_r, A_i;

   X.UseDevice(true);
   X.SetSize(2 * tvsize_trial);
   X = 0.0;

   B.UseDevice(true);
   B.SetSize(2 * tvsize_test);
   B = 0.0;

   Vector X_r;
   X_r.MakeRef(X, 0, tvsize_trial);
   Vector X_i;
   X_i.MakeRef(X, tvsize_trial, tvsize_trial);
   Vector B_r;
   B_r.MakeRef(B, 0, tvsize_test);
   Vector B_i;
   B_i.MakeRef(B, tvsize_test, tvsize_test);

   Vector X_0, B_0;

   if (RealInteg())
   {
      b_0 = b_r;
      mblfr->FormRectangularLinearSystem(
         ess_trial_tdof_list, ess_test_tdof_list, x_r, b_0, A_r, X_0, B_0);
      X_r = X_0;
      B_r = B_0;

      b_0 = b_i;
      mblfr->FormRectangularLinearSystem(
         ess_trial_tdof_list, ess_test_tdof_list, x_i, b_0, A_r, X_0, B_0);
      X_i = X_0;
      B_i = B_0;

      if (ImagInteg())
      {
         b_0 = 0.0;
         mblfi->FormRectangularLinearSystem(
            ess_trial_tdof_list, ess_test_tdof_list, x_i, b_0, A_i, X_0, B_0);
         B_r -= B_0;

         b_0 = 0.0;
         mblfi->FormRectangularLinearSystem(
            ess_trial_tdof_list, ess_test_tdof_list, x_r, b_0, A_i, X_0, B_0);
         B_i += B_0;
      }
   }
   else if (ImagInteg())
   {
      b_0 = b_i;
      mblfi->FormRectangularLinearSystem(
         ess_trial_tdof_list, ess_test_tdof_list, x_r, b_0, A_i, X_0, B_0);
      X_r = X_0;
      B_i = B_0;

      b_0 = b_r;
      b_0 *= -1.0;
      mblfi->FormRectangularLinearSystem(
         ess_trial_tdof_list, ess_test_tdof_list, x_i, b_0, A_i, X_0, B_0);
      X_i = X_0;
      B_r = B_0;
      B_r *= -1.0;
   }
   else
   {
      MFEM_ABORT("Real and Imaginary part of the Mixed Sesquilinear form are empty");
   }

   if (conv == ComplexOperator::BLOCK_SYMMETRIC)
   {
      B_i *= -1.0;
      b_i *= -1.0;
   }

   x_r.SyncAliasMemory(x);
   x_i.SyncAliasMemory(x);
   b_r.SyncAliasMemory(b);
   b_i.SyncAliasMemory(b);

   X_r.SyncAliasMemory(X);
   X_i.SyncAliasMemory(X);
   B_r.SyncAliasMemory(B);
   B_i.SyncAliasMemory(B);

   // A = A_r + i A_i
   A.Clear();
   if ((!A_r.Ptr() || A_r.Type() == Operator::MFEM_SPARSEMAT) &&
       (!A_i.Ptr() || A_i.Type() == Operator::MFEM_SPARSEMAT))
   {
      ComplexSparseMatrix * A_hyp =
         new ComplexSparseMatrix(A_r.As<SparseMatrix>(),
                                 A_i.As<SparseMatrix>(),
                                 A_r.OwnsOperator(),
                                 A_i.OwnsOperator(),
                                 conv);
      A.Reset<ComplexSparseMatrix>(A_hyp, true);
   }
   else
   {
      ComplexOperator * A_op = new ComplexOperator(A_r.As<Operator>(),
                                                   A_i.As<Operator>(),
                                                   A_r.OwnsOperator(),
                                                   A_i.OwnsOperator(),
                                                   conv);
      A.Reset<ComplexOperator>(A_op, true);
   }
   A_r.SetOperatorOwner(false);
   A_i.SetOperatorOwner(false);
}

void
MixedSesquilinearForm::FormRectangularSystemMatrix(const mfem::Array<int> &
                                                   ess_trial_tdof_list,
                                                   const mfem::Array<int> & ess_test_tdof_list,
                                                   mfem::OperatorHandle & A)
{
   OperatorHandle A_r, A_i;
   if (RealInteg())
   {
      mblfr->FormRectangularSystemMatrix(ess_trial_tdof_list, ess_test_tdof_list,
                                         A_r);
   }
   if (ImagInteg())
   {
      mblfi->FormRectangularSystemMatrix(ess_trial_tdof_list, ess_test_tdof_list,
                                         A_i);
   }
   if (!RealInteg() && !ImagInteg())
   {
      MFEM_ABORT("Both Real and Imaginary part of the Mixed Sesquilinear form are empty");
   }

   // A = A_r + i A_i
   A.Clear();
   if ((!A_r.Ptr() || A_r.Type() == Operator::MFEM_SPARSEMAT) &&
       (!A_i.Ptr() || A_i.Type() == Operator::MFEM_SPARSEMAT))
   {
      ComplexSparseMatrix * A_hyp =
         new ComplexSparseMatrix(A_r.As<SparseMatrix>(),
                                 A_i.As<SparseMatrix>(),
                                 A_r.OwnsOperator(),
                                 A_i.OwnsOperator(),
                                 conv);
      A.Reset<ComplexSparseMatrix>(A_hyp, true);
   }
   else
   {
      ComplexOperator * A_op = new ComplexOperator(A_r.As<Operator>(),
                                                   A_i.As<Operator>(),
                                                   A_r.OwnsOperator(),
                                                   A_i.OwnsOperator(),
                                                   conv);
      A.Reset<ComplexOperator>(A_op, true);
   }
   A_r.SetOperatorOwner(false);
   A_i.SetOperatorOwner(false);
}

void
MixedSesquilinearForm::Update()
{
   mblfr->Update();
   mblfi->Update();
}


#ifdef MFEM_USE_MPI

ParComplexGridFunction::ParComplexGridFunction(ParFiniteElementSpace *pf)
   : Vector(2*(pf->GetVSize())), pfes(pf), fec_owned(NULL)
{
   UseDevice(true);
   this->Vector::operator=(0.0);

   pgfr = new ParGridFunction();
   pgfr->MakeRef(pfes, *this, 0);

   pgfi = new ParGridFunction();
   pgfi->MakeRef(pfes, *this, pfes->GetVSize());

   fes_sequence = pfes->GetSequence();
}

ParComplexGridFunction::ParComplexGridFunction(ParMesh *m, std::istream &input)
   : Vector(), pfes(NULL), fec_owned(NULL)
{
   string buff;

   // Grid functions are stored on the device
   UseDevice(true);

   input >> std::ws;
   getline(input, buff);  // 'ParComplexGridFunction'
   filter_dos(buff);
   if (buff != "ParComplexGridFunction")
   {
      MFEM_ABORT("unrecognized file header: " << buff);
   }

   FiniteElementSpace *fes = new FiniteElementSpace;
   fec_owned = fes->Load(m, input);

   pfes = new ParFiniteElementSpace(m, fec_owned, fes->GetVDim(),
                                    fes->GetOrdering());

   delete fes;

   skip_comment_lines(input, '#');
   istream::int_type next_char = input.peek();
   if (next_char == 'N') // First letter of "NURBS_patches"
   {
      getline(input, buff);
      filter_dos(buff);
      if (buff == "NURBS_patches")
      {
         MFEM_ABORT("NURBS not yet supported with ComplexGridFunction objects");
      }
      else
      {
         MFEM_ABORT("unknown section: " << buff);
      }
   }
   else
   {
      int vsize = pfes->GetVSize();
      Vector::Load(input, 2*vsize);

      real_t *h_data = HostReadWrite();
      pfes->ApplyDofSigns(h_data);
      pfes->ApplyDofSigns(h_data + vsize);


      // if the mesh is a legacy (v1.1) NC mesh, it has old vertex ordering
      if (pfes->Nonconforming() &&
          pfes->GetMesh()->ncmesh->IsLegacyLoaded())
      {
         // LegacyNCReorder();
         MFEM_ABORT("LegacyNCReorder not supported for "
                    "ComplexGridFunction objects");
      }
   }

   pgfr = new ParGridFunction();
   pgfr->MakeRef(pfes, *this, 0);

   pgfi = new ParGridFunction();
   pgfi->MakeRef(pfes, *this, pfes->GetVSize());

   fes_sequence = pfes->GetSequence();
}

ParComplexGridFunction::ParComplexGridFunction(
   const ParComplexGridFunction &rhs)
   : Vector(rhs), pfes(rhs.pfes), fec_owned(NULL), fes_sequence(rhs.fes_sequence)
{
   UseDevice(true);

   // the real and imaginary parts have to alias the copy's own data
   pgfr = new ParGridFunction(*rhs.pgfr);
   pgfr->Vector::MakeRef(*this, 0, rhs.pgfr->Size());

   pgfi = new ParGridFunction(*rhs.pgfi);
   pgfi->Vector::MakeRef(*this, rhs.pgfr->Size(), rhs.pgfi->Size());
}

void ParComplexGridFunction::Destroy()
{
   delete pgfr; delete pgfi;

   if (fec_owned)
   {
      delete pfes;
      delete fec_owned;
      fec_owned = NULL;
   }
}

void
ParComplexGridFunction::Update()
{
   if (pfes->GetSequence() == fes_sequence)
   {
      return; // space and grid function are in sync, no-op
   }
   fes_sequence = pfes->GetSequence();

   const int vsize = pfes->GetVSize();

   const Operator *T = pfes->GetUpdateOperator();
   if (T)
   {
      // Update the individual GridFunction objects. This will allocate new data
      // arrays for each GridFunction.
      pgfr->Update();
      pgfi->Update();

      // Our data array now contains old data as well as being the wrong size so
      // reallocate it.
      UseDevice(true);
      this->SetSize(2 * vsize);
      this->Vector::operator=(0.0);

      // Create temporary vectors which point to the new data array
      Vector gf_r; gf_r.MakeRef(*this, 0, vsize);
      Vector gf_i; gf_i.MakeRef(*this, vsize, vsize);

      // Copy the updated GridFunctions into the new data array
      gf_r = *pgfr; gf_r.SyncAliasMemory(*this);
      gf_i = *pgfi; gf_i.SyncAliasMemory(*this);

      // Replace the individual data arrays with pointers into the new data
      // array
      pgfr->MakeRef(*this, 0, vsize);
      pgfi->MakeRef(*this, vsize, vsize);
   }
   else
   {
      // The existing data will not be transferred to the new GridFunctions so
      // delete it and allocate a new array
      UseDevice(true);
      this->SetSize(2 * vsize);
      this->Vector::operator=(0.0);

      // Point the individual GridFunctions to the new data array
      pgfr->MakeRef(*this, 0, vsize);
      pgfi->MakeRef(*this, vsize, vsize);

      // These updates will only set the proper 'sequence' value within the
      // individual GridFunction objects because their sizes are already correct
      pgfr->Update();
      pgfi->Update();
   }
}

int ParComplexGridFunction::VectorDim() const
{
   const FiniteElement *fe = pfes->GetTypicalFE();
   if (!fe || fe->GetRangeType() == FiniteElement::SCALAR)
   {
      return pfes->GetVDim();
   }
   return pfes->GetVDim()*std::max(pfes->GetMesh()->SpaceDimension(),
                                   fe->GetRangeDim());
}

void
ParComplexGridFunction::ProjectCoefficient(Coefficient &real_coeff,
                                           Coefficient &imag_coeff)
{
   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->ProjectCoefficient(real_coeff);
   pgfi->ProjectCoefficient(imag_coeff);
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);
}

void
ParComplexGridFunction::ProjectCoefficient(Coefficient &real_coeff)
{
   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->ProjectCoefficient(real_coeff);
   *pgfi = 0.0;
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);
}

void
ParComplexGridFunction::ProjectCoefficient(VectorCoefficient &real_vcoeff,
                                           VectorCoefficient &imag_vcoeff)
{
   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->ProjectCoefficient(real_vcoeff);
   pgfi->ProjectCoefficient(imag_vcoeff);
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);
}

void
ParComplexGridFunction::ProjectCoefficient(VectorCoefficient &real_vcoeff)
{
   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->ProjectCoefficient(real_vcoeff);
   *pgfi = 0.0;
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);
}

void
ParComplexGridFunction::ProjectBdrCoefficient(Coefficient &real_coeff,
                                              Coefficient &imag_coeff,
                                              Array<int> &attr)
{
   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->ProjectBdrCoefficient(real_coeff, attr);
   pgfi->ProjectBdrCoefficient(imag_coeff, attr);
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);
}

void
ParComplexGridFunction::ProjectBdrCoefficient(Coefficient &real_coeff,
                                              Array<int> &attr)
{
   ConstantCoefficient zero_coeff(0.0);
   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->ProjectBdrCoefficient(real_coeff, attr);
   pgfi->ProjectBdrCoefficient(zero_coeff, attr);
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);
}

void
ParComplexGridFunction::ProjectBdrCoefficientNormal(VectorCoefficient
                                                    &real_vcoeff,
                                                    VectorCoefficient
                                                    &imag_vcoeff,
                                                    Array<int> &attr)
{
   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->ProjectBdrCoefficientNormal(real_vcoeff, attr);
   pgfi->ProjectBdrCoefficientNormal(imag_vcoeff, attr);
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);
}

void
ParComplexGridFunction::ProjectBdrCoefficientNormal(VectorCoefficient
                                                    &real_vcoeff,
                                                    Array<int> &attr)
{
   Vector zero_vec(real_vcoeff.GetVDim()); zero_vec = 0.;
   VectorConstantCoefficient zero_vcoeff(zero_vec);
   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->ProjectBdrCoefficientNormal(real_vcoeff, attr);
   pgfi->ProjectBdrCoefficientNormal(zero_vcoeff, attr);
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);
}

void
ParComplexGridFunction::ProjectBdrCoefficientTangent(VectorCoefficient
                                                     &real_vcoeff,
                                                     VectorCoefficient
                                                     &imag_vcoeff,
                                                     Array<int> &attr)
{
   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->ProjectBdrCoefficientTangent(real_vcoeff, attr);
   pgfi->ProjectBdrCoefficientTangent(imag_vcoeff, attr);
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);
}

void
ParComplexGridFunction::ProjectBdrCoefficientTangent(VectorCoefficient
                                                     &real_vcoeff,
                                                     Array<int> &attr)
{
   Vector zero_vec(real_vcoeff.GetVDim()); zero_vec = 0.;
   VectorConstantCoefficient zero_vcoeff(zero_vec);
   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->ProjectBdrCoefficientTangent(real_vcoeff, attr);
   pgfi->ProjectBdrCoefficientTangent(zero_vcoeff, attr);
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);
}

void
ParComplexGridFunction::Distribute(const Vector *tv)
{
   const int tvsize = pfes->GetTrueVSize();

   tv->Read();
   Vector tvr; tvr.MakeRef(const_cast<Vector&>(*tv), 0, tvsize);
   Vector tvi; tvi.MakeRef(const_cast<Vector&>(*tv), tvsize, tvsize);

   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->Distribute(tvr);
   pgfi->Distribute(tvi);
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);
}

void
ParComplexGridFunction::ParallelProject(Vector &tv) const
{
   const int tvsize = pfes->GetTrueVSize();

   tv.Write();
   Vector tvr; tvr.MakeRef(tv, 0, tvsize);
   Vector tvi; tvi.MakeRef(tv, tvsize, tvsize);

   pgfr->SyncMemory(*this);
   pgfi->SyncMemory(*this);
   pgfr->ParallelProject(tvr);
   pgfi->ParallelProject(tvi);
   pgfr->SyncAliasMemory(*this);
   pgfi->SyncAliasMemory(*this);

   tvr.SyncAliasMemory(tv);
   tvi.SyncAliasMemory(tv);
}

real_t
ParComplexGridFunction::ComputeL2Error(Coefficient &exsolr,
                                       const IntegrationRule *irs[],
                                       Array<int> *elems) const
{
   ConstantCoefficient zeroCoef(0.0);

   real_t err_r = pgfr->ComputeL2Error(exsolr, irs, elems);
   real_t err_i = pgfi->ComputeL2Error(zeroCoef, irs, elems);
   return std::hypot(err_r, err_i);
}

real_t
ParComplexGridFunction::ComputeL2Error(VectorCoefficient &exsolr,
                                       const IntegrationRule *irs[],
                                       Array<int> *elems) const
{
   Vector zeroVec(exsolr.GetVDim()); zeroVec = 0.0;
   VectorConstantCoefficient zeroCoef(zeroVec);

   real_t err_r = pgfr->ComputeL2Error(exsolr, irs, elems);
   real_t err_i = pgfi->ComputeL2Error(zeroCoef, irs, elems);
   return std::hypot(err_r, err_i);
}

real_t
ParComplexGridFunction::ComputeLpError(const real_t p,
                                       Coefficient &exsolr,
                                       Coefficient &exsoli,
                                       Coefficient *weight,
                                       const IntegrationRule *irs[],
                                       const Array<int> *elems) const
{
   real_t error = 0.0;
   Vector valsr;
   Vector valsi;

   for (int i = 0; i < pfes->GetNE(); i++)
   {
      if (elems != NULL && (*elems)[i] == 0) { continue; }

      const FiniteElement *fe = pfes->GetFE(i);
      const IntegrationRule *ir;
      if (irs)
      {
         ir = irs[fe->GetGeomType()];
      }
      else
      {
         const int intorder = 2*fe->GetOrder() + 3;
         ir = &(IntRules.Get(fe->GetGeomType(), intorder));
      }

      real_t elem_error = 0.0;
      pgfr->GetValues(i, *ir, valsr);
      pgfi->GetValues(i, *ir, valsi);
      ElementTransformation *T = pfes->GetElementTransformation(i);
      for (int j = 0; j < ir->GetNPoints(); j++)
      {
         const IntegrationPoint &ip = ir->IntPoint(j);
         T->SetIntPoint(&ip);
         real_t diff = std::hypot(valsr(j) - exsolr.Eval(*T, ip),
                                  valsi(j) - exsoli.Eval(*T, ip));
         if (p < infinity())
         {
            diff = pow(diff, p);
            if (weight) { diff *= weight->Eval(*T, ip); }
            elem_error += ip.weight * T->Weight() * diff;
         }
         else
         {
            if (weight) { diff *= weight->Eval(*T, ip); }
            error = std::max(error, diff);
         }
      }
      if (p < infinity())
      {
         // Negative quadrature weights may cause the error to be negative.
         error += fabs(elem_error);
      }
   }

   if (p < infinity())
   {
      error = pow(error, 1.0/p);
   }
   return GlobalLpNorm(p, error, pfes->GetComm());
}

void ParComplexGridFunction::Save(std::ostream &os) const
{
   os << "ParComplexGridFunction\n";
   pfes->Save(os);
   os << '\n';

   int vsize = pfes->GetVSize();
   // We use const_cast + HostRead (instead of HostReadWrite) because we only
   // need to change the host data temporarily and this way we do not invalidate
   // the data if it is on device. If we use HostReadWrite here, later calls to
   // Read or ReadWrite will need to copy the data from host to device. With the
   // approach used here, the host-to-device copy is avoided.
   real_t *h_data = const_cast<real_t*>(HostRead());
   pfes->ApplyDofSigns(h_data);
   pfes->ApplyDofSigns(h_data + vsize);

   if (pfes->GetOrdering() == Ordering::byNODES)
   {
      Vector::Print(os, 1);
   }
   else
   {
      Vector::Print(os, pfes->GetVDim());
   }

   pfes->ApplyDofSigns(h_data);
   pfes->ApplyDofSigns(h_data + vsize);

   os.flush();
}

void ParComplexGridFunction::Save(const char *fname, int precision) const
{
   int rank = pfes->GetMyRank();
   ostringstream fname_with_suffix;
   fname_with_suffix << fname << "." << setfill('0') << setw(6) << rank;
   ofstream ofs(fname_with_suffix.str().c_str());
   ofs.precision(precision);
   Save(ofs);
}

std::ostream &operator<<(std::ostream &os, const ParComplexGridFunction &sol)
{
   sol.Save(os);
   return os;
}


ParComplexLinearForm::ParComplexLinearForm(ParFiniteElementSpace *pfes,
                                           ComplexOperator::Convention
                                           convention)
   : Vector(2*(pfes->GetVSize())),
     conv(convention)
{
   UseDevice(true);
   this->Vector::operator=(0.0);

   plfr = new ParLinearForm();
   plfr->MakeRef(pfes, *this, 0);

   plfi = new ParLinearForm();
   plfi->MakeRef(pfes, *this, pfes->GetVSize());

   HYPRE_BigInt *tdof_offsets_fes = pfes->GetTrueDofOffsets();

   int n = (HYPRE_AssumedPartitionCheck()) ? 2 : pfes->GetNRanks();
   tdof_offsets = new HYPRE_BigInt[n+1];

   for (int i = 0; i <= n; i++)
   {
      tdof_offsets[i] = 2 * tdof_offsets_fes[i];
   }
}


ParComplexLinearForm::ParComplexLinearForm(ParFiniteElementSpace *pfes,
                                           ParLinearForm *plf_r,
                                           ParLinearForm *plf_i,
                                           ComplexOperator::Convention
                                           convention)
   : Vector(2*(pfes->GetVSize())),
     conv(convention)
{
   UseDevice(true);
   this->Vector::operator=(0.0);

   plfr = new ParLinearForm(pfes, plf_r);
   plfi = new ParLinearForm(pfes, plf_i);

   plfr->MakeRef(pfes, *this, 0);
   plfi->MakeRef(pfes, *this, pfes->GetVSize());

   HYPRE_BigInt *tdof_offsets_fes = pfes->GetTrueDofOffsets();

   int n = (HYPRE_AssumedPartitionCheck()) ? 2 : pfes->GetNRanks();
   tdof_offsets = new HYPRE_BigInt[n+1];

   for (int i = 0; i <= n; i++)
   {
      tdof_offsets[i] = 2 * tdof_offsets_fes[i];
   }
}

ParComplexLinearForm::~ParComplexLinearForm()
{
   delete plfr;
   delete plfi;
   delete [] tdof_offsets;
}

void
ParComplexLinearForm::AddDomainIntegrator(LinearFormIntegrator *lfi_real,
                                          LinearFormIntegrator *lfi_imag)
{
   if ( lfi_real ) { plfr->AddDomainIntegrator(lfi_real); }
   if ( lfi_imag ) { plfi->AddDomainIntegrator(lfi_imag); }
}

void
ParComplexLinearForm::AddDomainIntegrator(LinearFormIntegrator *lfi_real,
                                          LinearFormIntegrator *lfi_imag,
                                          Array<int> &elem_attr_marker)
{
   if ( lfi_real ) { plfr->AddDomainIntegrator(lfi_real, elem_attr_marker); }
   if ( lfi_imag ) { plfi->AddDomainIntegrator(lfi_imag, elem_attr_marker); }
}

void
ParComplexLinearForm::AddBoundaryIntegrator(LinearFormIntegrator *lfi_real,
                                            LinearFormIntegrator *lfi_imag)
{
   if ( lfi_real ) { plfr->AddBoundaryIntegrator(lfi_real); }
   if ( lfi_imag ) { plfi->AddBoundaryIntegrator(lfi_imag); }
}

void
ParComplexLinearForm::AddBoundaryIntegrator(LinearFormIntegrator *lfi_real,
                                            LinearFormIntegrator *lfi_imag,
                                            Array<int> &bdr_attr_marker)
{
   if ( lfi_real ) { plfr->AddBoundaryIntegrator(lfi_real, bdr_attr_marker); }
   if ( lfi_imag ) { plfi->AddBoundaryIntegrator(lfi_imag, bdr_attr_marker); }
}

void
ParComplexLinearForm::AddBdrFaceIntegrator(LinearFormIntegrator *lfi_real,
                                           LinearFormIntegrator *lfi_imag)
{
   if ( lfi_real ) { plfr->AddBdrFaceIntegrator(lfi_real); }
   if ( lfi_imag ) { plfi->AddBdrFaceIntegrator(lfi_imag); }
}

void
ParComplexLinearForm::AddBdrFaceIntegrator(LinearFormIntegrator *lfi_real,
                                           LinearFormIntegrator *lfi_imag,
                                           Array<int> &bdr_attr_marker)
{
   if ( lfi_real ) { plfr->AddBdrFaceIntegrator(lfi_real, bdr_attr_marker); }
   if ( lfi_imag ) { plfi->AddBdrFaceIntegrator(lfi_imag, bdr_attr_marker); }
}

void
ParComplexLinearForm::Update(ParFiniteElementSpace *pf)
{
   ParFiniteElementSpace *pfes = (pf != NULL) ? pf : plfr->ParFESpace();

   UseDevice(true);
   SetSize(2 * pfes->GetVSize());
   this->Vector::operator=(0.0);

   plfr->MakeRef(pfes, *this, 0);
   plfi->MakeRef(pfes, *this, pfes->GetVSize());
}

void
ParComplexLinearForm::Assemble()
{
   plfr->SyncMemory(*this);
   plfi->SyncMemory(*this);
   plfr->Assemble();
   plfi->Assemble();
   if (conv == ComplexOperator::BLOCK_SYMMETRIC) { *plfi *= -1.0; }
   plfr->SyncAliasMemory(*this);
   plfi->SyncAliasMemory(*this);
}

void
ParComplexLinearForm::ParallelAssemble(Vector &tv)
{
   const int tvsize = plfr->ParFESpace()->GetTrueVSize();

   tv.Write();
   Vector tvr; tvr.MakeRef(tv, 0, tvsize);
   Vector tvi; tvi.MakeRef(tv, tvsize, tvsize);

   plfr->SyncMemory(*this);
   plfi->SyncMemory(*this);
   plfr->ParallelAssemble(tvr);
   plfi->ParallelAssemble(tvi);
   plfr->SyncAliasMemory(*this);
   plfi->SyncAliasMemory(*this);

   tvr.SyncAliasMemory(tv);
   tvi.SyncAliasMemory(tv);
}

HypreParVector *
ParComplexLinearForm::ParallelAssemble()
{
   const ParFiniteElementSpace *pfes = plfr->ParFESpace();
   const int tvsize = pfes->GetTrueVSize();

   HypreParVector *tv = new HypreParVector(pfes->GetComm(),
                                           2*(pfes->GlobalTrueVSize()),
                                           tdof_offsets);

   tv->Write();
   Vector tvr; tvr.MakeRef(*tv, 0, tvsize);
   Vector tvi; tvi.MakeRef(*tv, tvsize, tvsize);

   plfr->SyncMemory(*this);
   plfi->SyncMemory(*this);
   plfr->ParallelAssemble(tvr);
   plfi->ParallelAssemble(tvi);
   plfr->SyncAliasMemory(*this);
   plfi->SyncAliasMemory(*this);

   tvr.SyncAliasMemory(*tv);
   tvi.SyncAliasMemory(*tv);

   return tv;
}

complex_t
ParComplexLinearForm::operator()(const ParComplexGridFunction &gf) const
{
   plfr->SyncMemory(*this);
   plfi->SyncMemory(*this);
   real_t s = (conv == ComplexOperator::HERMITIAN) ? 1.0 : -1.0;
   return complex_t((*plfr)(gf.real()) - s * (*plfi)(gf.imag()),
                    (*plfr)(gf.imag()) + s * (*plfi)(gf.real()));
}


bool ParSesquilinearForm::RealInteg()
{
   int nint = pblfr->GetFBFI()->Size() + pblfr->GetDBFI()->Size() +
              pblfr->GetBBFI()->Size() + pblfr->GetBFBFI()->Size();
   return (nint != 0);
}

bool ParSesquilinearForm::ImagInteg()
{
   int nint = pblfi->GetFBFI()->Size() + pblfi->GetDBFI()->Size() +
              pblfi->GetBBFI()->Size() + pblfi->GetBFBFI()->Size();
   return (nint != 0);
}

ParSesquilinearForm::ParSesquilinearForm(ParFiniteElementSpace *pf,
                                         ComplexOperator::Convention
                                         convention)
   : conv(convention),
     pblfr(new ParBilinearForm(pf)),
     pblfi(new ParBilinearForm(pf))
{}

ParSesquilinearForm::ParSesquilinearForm(ParFiniteElementSpace *pf,
                                         ParBilinearForm *pbfr,
                                         ParBilinearForm *pbfi,
                                         ComplexOperator::Convention convention)
   : conv(convention),
     pblfr(new ParBilinearForm(pf,pbfr)),
     pblfi(new ParBilinearForm(pf,pbfi))
{}

ParSesquilinearForm::~ParSesquilinearForm()
{
   delete pblfr;
   delete pblfi;
}

void ParSesquilinearForm::AddDomainIntegrator(BilinearFormIntegrator *bfi_real,
                                              BilinearFormIntegrator *bfi_imag)
{
   if (bfi_real) { pblfr->AddDomainIntegrator(bfi_real); }
   if (bfi_imag) { pblfi->AddDomainIntegrator(bfi_imag); }
}

void ParSesquilinearForm::AddDomainIntegrator(BilinearFormIntegrator *bfi_real,
                                              BilinearFormIntegrator *bfi_imag,
                                              Array<int> & elem_marker)
{
   if (bfi_real) { pblfr->AddDomainIntegrator(bfi_real, elem_marker); }
   if (bfi_imag) { pblfi->AddDomainIntegrator(bfi_imag, elem_marker); }
}

void
ParSesquilinearForm::AddBoundaryIntegrator(BilinearFormIntegrator *bfi_real,
                                           BilinearFormIntegrator *bfi_imag)
{
   if (bfi_real) { pblfr->AddBoundaryIntegrator(bfi_real); }
   if (bfi_imag) { pblfi->AddBoundaryIntegrator(bfi_imag); }
}

void
ParSesquilinearForm::AddBoundaryIntegrator(BilinearFormIntegrator *bfi_real,
                                           BilinearFormIntegrator *bfi_imag,
                                           Array<int> & bdr_marker)
{
   if (bfi_real) { pblfr->AddBoundaryIntegrator(bfi_real, bdr_marker); }
   if (bfi_imag) { pblfi->AddBoundaryIntegrator(bfi_imag, bdr_marker); }
}

void
ParSesquilinearForm::AddInteriorFaceIntegrator(BilinearFormIntegrator *bfi_real,
                                               BilinearFormIntegrator *bfi_imag)
{
   if (bfi_real) { pblfr->AddInteriorFaceIntegrator(bfi_real); }
   if (bfi_imag) { pblfi->AddInteriorFaceIntegrator(bfi_imag); }
}

void
ParSesquilinearForm::AddBdrFaceIntegrator(BilinearFormIntegrator *bfi_real,
                                          BilinearFormIntegrator *bfi_imag)
{
   if (bfi_real) { pblfr->AddBdrFaceIntegrator(bfi_real); }
   if (bfi_imag) { pblfi->AddBdrFaceIntegrator(bfi_imag); }
}

void
ParSesquilinearForm::AddBdrFaceIntegrator(BilinearFormIntegrator *bfi_real,
                                          BilinearFormIntegrator *bfi_imag,
                                          Array<int> &bdr_marker)
{
   if (bfi_real) { pblfr->AddBdrFaceIntegrator(bfi_real, bdr_marker); }
   if (bfi_imag) { pblfi->AddBdrFaceIntegrator(bfi_imag, bdr_marker); }
}

void
ParSesquilinearForm::Assemble(int skip_zeros)
{
   pblfr->Assemble(skip_zeros);
   pblfi->Assemble(skip_zeros);
}

void
ParSesquilinearForm::Finalize(int skip_zeros)
{
   pblfr->Finalize(skip_zeros);
   pblfi->Finalize(skip_zeros);
}

ComplexHypreParMatrix *
ParSesquilinearForm::ParallelAssemble()
{
   return new ComplexHypreParMatrix(pblfr->ParallelAssemble(),
                                    pblfi->ParallelAssemble(),
                                    true, true, conv);
}

void
ParSesquilinearForm::BuildComplexOperator(OperatorHandle &A_r,
                                          OperatorHandle &A_i,
                                          OperatorHandle &A) const
{
   // A = A_r + i A_i
   A.Clear();
   if ((!A_r.Ptr() || A_r.Type() == Operator::Hypre_ParCSR) &&
       (!A_i.Ptr() || A_i.Type() == Operator::Hypre_ParCSR))
   {
      ComplexHypreParMatrix * A_hyp =
         new ComplexHypreParMatrix(A_r.As<HypreParMatrix>(),
                                   A_i.As<HypreParMatrix>(),
                                   A_r.OwnsOperator(),
                                   A_i.OwnsOperator(),
                                   conv);
      A.Reset<ComplexHypreParMatrix>(A_hyp, true);
   }
   else
   {
      ComplexOperator * A_op =
         new ComplexOperator(A_r.As<Operator>(),
                             A_i.As<Operator>(),
                             A_r.OwnsOperator(),
                             A_i.OwnsOperator(),
                             conv);
      A.Reset<ComplexOperator>(A_op, true);
   }
   A_r.SetOperatorOwner(false);
   A_i.SetOperatorOwner(false);
}

namespace
{
struct ZeroDiagonalHypreKernel
{
   const int *ess_tdof_list;
   const HYPRE_Int *diag_i;
   real_t *diag_data;

   void MFEM_HOST_DEVICE operator()(int k) const
   {
      const int j = ess_tdof_list[k];
      if (diag_i[j] < diag_i[j + 1])
      {
         diag_data[diag_i[j]] = 0.0;
      }
   }
};
}

void
ParSesquilinearForm::SetImaginaryEssentialDiagonalToZero(
   const Array<int> &ess_tdof_list, OperatorHandle &A)
{
   if (A.Type() == Operator::Hypre_ParCSR)
   {
      const int n = ess_tdof_list.Size();
      HypreParMatrix *Ah;
      A.Get(Ah);
      hypre_ParCSRMatrix *Aih = *Ah;
      Ah->HypreReadWrite();
      const int *d_ess_tdof_list =
         ess_tdof_list.GetMemory().Read(GetHypreForallMemoryClass(), n);
      HYPRE_Int *d_diag_i = Aih->diag->i;
      real_t *d_diag_data = Aih->diag->data;
      mfem::hypre_forall(n, ZeroDiagonalHypreKernel
      {
         d_ess_tdof_list, d_diag_i, d_diag_data
      });
   }
   else
   {
      A.As<ConstrainedOperator>()->SetDiagonalPolicy
      (mfem::Operator::DiagonalPolicy::DIAG_ZERO);
   }
}

void
ParSesquilinearForm::FormLinearSystem(const Array<int> &ess_tdof_list,
                                      Vector &x, Vector &b,
                                      OperatorHandle &A,
                                      Vector &X, Vector &B,
                                      int ci)
{
   ParFiniteElementSpace *pfes = pblfr->ParFESpace();
   const int vsize = pfes->GetVSize();

   // Allocate temporary vector
   Vector b_0;
   b_0.UseDevice(true);
   b_0.SetSize(vsize);
   b_0 = 0.0;

   // Extract the real and imaginary parts of the input vectors
   MFEM_ASSERT(x.Size() == 2 * vsize, "Input GridFunction of incorrect size!");
   x.Read();
   Vector x_r; x_r.MakeRef(x, 0, vsize);
   Vector x_i; x_i.MakeRef(x, vsize, vsize);

   MFEM_ASSERT(b.Size() == 2 * vsize, "Input LinearForm of incorrect size!");
   b.Read();
   Vector b_r; b_r.MakeRef(b, 0, vsize);
   Vector b_i; b_i.MakeRef(b, vsize, vsize);

   if (conv == ComplexOperator::BLOCK_SYMMETRIC) { b_i *= -1.0; }

   const int tvsize = pfes->GetTrueVSize();
   OperatorHandle A_r, A_i;

   X.UseDevice(true);
   X.SetSize(2 * tvsize);
   X = 0.0;

   B.UseDevice(true);
   B.SetSize(2 * tvsize);
   B = 0.0;

   Vector X_r; X_r.MakeRef(X, 0, tvsize);
   Vector X_i; X_i.MakeRef(X, tvsize, tvsize);
   Vector B_r; B_r.MakeRef(B, 0, tvsize);
   Vector B_i; B_i.MakeRef(B, tvsize, tvsize);

   Vector X_0, B_0;

   if (RealInteg())
   {
      b_0 = b_r;
      pblfr->FormLinearSystem(ess_tdof_list, x_r, b_0, A_r, X_0, B_0, ci);
      X_r = X_0; B_r = B_0;

      b_0 = b_i;
      pblfr->FormLinearSystem(ess_tdof_list, x_i, b_0, A_r, X_0, B_0, ci);
      X_i = X_0; B_i = B_0;

      if (ImagInteg())
      {
         b_0 = 0.0;
         pblfi->FormLinearSystem(ess_tdof_list, x_i, b_0, A_i, X_0, B_0, false);
         B_r -= B_0;

         b_0 = 0.0;
         pblfi->FormLinearSystem(ess_tdof_list, x_r, b_0, A_i, X_0, B_0, false);
         B_i += B_0;
      }
   }
   else if (ImagInteg())
   {
      b_0 = b_i;
      pblfi->FormLinearSystem(ess_tdof_list, x_r, b_0, A_i, X_0, B_0, ci);
      X_r = X_0; B_i = B_0;

      b_0 = b_r; b_0 *= -1.0;
      pblfi->FormLinearSystem(ess_tdof_list, x_i, b_0, A_i, X_0, B_0, ci);
      X_i = X_0; B_r = B_0; B_r *= -1.0;
   }
   else
   {
      MFEM_ABORT("Real and Imaginary part of the Sesquilinear form are empty");
   }

   if (RealInteg() && ImagInteg())
   {
      // Modify RHS to conform with standard essential BC treatment
      const int n = ess_tdof_list.Size();
      auto d_B_r = B_r.Write();
      auto d_B_i = B_i.Write();
      auto d_X_r = X_r.Read();
      auto d_X_i = X_i.Read();
      auto d_idx = ess_tdof_list.Read();
      mfem::forall(n, [=] MFEM_HOST_DEVICE (int i)
      {
         const int j = d_idx[i];
         d_B_r[j] = d_X_r[j];
         d_B_i[j] = d_X_i[j];
      });
      // Modify off-diagonal blocks (imaginary parts of the matrix) to conform
      // with standard essential BC treatment
      SetImaginaryEssentialDiagonalToZero(ess_tdof_list, A_i);
   }

   if (conv == ComplexOperator::BLOCK_SYMMETRIC)
   {
      B_i *= -1.0;
      b_i *= -1.0;
   }

   x_r.SyncAliasMemory(x);
   x_i.SyncAliasMemory(x);
   b_r.SyncAliasMemory(b);
   b_i.SyncAliasMemory(b);

   X_r.SyncAliasMemory(X);
   X_i.SyncAliasMemory(X);
   B_r.SyncAliasMemory(B);
   B_i.SyncAliasMemory(B);

   BuildComplexOperator(A_r, A_i, A);
}

void
ParSesquilinearForm::FormSystemMatrix(const Array<int> &ess_tdof_list,
                                      OperatorHandle &A)
{
   OperatorHandle A_r, A_i;
   if (RealInteg())
   {
      pblfr->FormSystemMatrix(ess_tdof_list, A_r);
   }
   if (ImagInteg())
   {
      pblfi->FormSystemMatrix(ess_tdof_list, A_i);
   }
   if (!RealInteg() && !ImagInteg())
   {
      MFEM_ABORT("Both Real and Imaginary part of the Sesquilinear form are empty");
   }

   if (RealInteg() && ImagInteg())
   {
      // Modify off-diagonal blocks (imaginary parts of the matrix) to conform
      // with standard essential BC treatment
      SetImaginaryEssentialDiagonalToZero(ess_tdof_list, A_i);
   }

   BuildComplexOperator(A_r, A_i, A);
}

void
ParSesquilinearForm::RecoverFEMSolution(const Vector &X, const Vector &b,
                                        Vector &x)
{
   ParFiniteElementSpace *pfes = pblfr->ParFESpace();

   const Operator &P = *pfes->GetProlongationMatrix();

   const int vsize  = pfes->GetVSize();
   const int tvsize = X.Size() / 2;

   X.Read();
   Vector X_r; X_r.MakeRef(const_cast<Vector&>(X), 0, tvsize);
   Vector X_i; X_i.MakeRef(const_cast<Vector&>(X), tvsize, tvsize);

   x.Write();
   Vector x_r; x_r.MakeRef(x, 0, vsize);
   Vector x_i; x_i.MakeRef(x, vsize, vsize);

   // Apply conforming prolongation
   P.Mult(X_r, x_r);
   P.Mult(X_i, x_i);

   x_r.SyncAliasMemory(x);
   x_i.SyncAliasMemory(x);
}

void
ParSesquilinearForm::Update(FiniteElementSpace *nfes)
{
   if ( pblfr ) { pblfr->Update(nfes); }
   if ( pblfi ) { pblfi->Update(nfes); }
}

bool
ParMixedSesquilinearForm::RealInteg()
{
   int nint = pmblfr->GetDBFI()->Size() + pmblfr->GetBBFI()->Size() +
              pmblfr->GetFBFI()->Size() + pmblfr->GetBFBFI()->Size() +
              pmblfr->GetTFBFI()->Size() + pmblfr->GetBTFBFI()->Size();
   return (nint != 0);
}

bool
ParMixedSesquilinearForm::ImagInteg()
{
   int nint = pmblfi->GetDBFI()->Size() + pmblfi->GetBBFI()->Size() +
              pmblfi->GetFBFI()->Size() + pmblfi->GetBFBFI()->Size() +
              pmblfi->GetTFBFI()->Size() + pmblfi->GetBTFBFI()->Size();
   return (nint != 0);
}

ParMixedSesquilinearForm::ParMixedSesquilinearForm(ParFiniteElementSpace *
                                                   trial_fes,
                                                   ParFiniteElementSpace * test_fes,
                                                   ComplexOperator::Convention convention)
   : conv(convention),
     pmblfr(new ParMixedBilinearForm(trial_fes, test_fes)),
     pmblfi(new ParMixedBilinearForm(trial_fes, test_fes))
{
}

ParMixedSesquilinearForm::ParMixedSesquilinearForm(ParFiniteElementSpace *
                                                   trial_fes,
                                                   ParFiniteElementSpace * test_fes,
                                                   ParMixedBilinearForm * pbfr,
                                                   ParMixedBilinearForm * pbfi,
                                                   ComplexOperator::Convention convention)
   : conv(convention),
     pmblfr(new ParMixedBilinearForm(trial_fes, test_fes, pbfr)),
     pmblfi(new ParMixedBilinearForm(trial_fes, test_fes, pbfi))
{
}

ParMixedSesquilinearForm::~ParMixedSesquilinearForm()
{
   delete pmblfr;
   delete pmblfi;
}

void
ParMixedSesquilinearForm::AddDomainIntegrator(BilinearFormIntegrator * bfi_real,
                                              BilinearFormIntegrator * bfi_imag)
{
   if (bfi_real)
   {
      pmblfr->AddDomainIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      pmblfi->AddDomainIntegrator(bfi_imag);
   }
}

void
ParMixedSesquilinearForm::AddDomainIntegrator(BilinearFormIntegrator * bfi_real,
                                              BilinearFormIntegrator * bfi_imag,
                                              Array<int> & elem_marker)
{
   if (bfi_real)
   {
      pmblfr->AddDomainIntegrator(bfi_real, elem_marker);
   }
   if (bfi_imag)
   {
      pmblfi->AddDomainIntegrator(bfi_imag, elem_marker);
   }
}

void
ParMixedSesquilinearForm::AddBoundaryIntegrator(BilinearFormIntegrator *
                                                bfi_real,
                                                BilinearFormIntegrator * bfi_imag)
{
   if (bfi_real)
   {
      pmblfr->AddBoundaryIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      pmblfi->AddBoundaryIntegrator(bfi_imag);
   }
}

void
ParMixedSesquilinearForm::AddBoundaryIntegrator(BilinearFormIntegrator *
                                                bfi_real,
                                                BilinearFormIntegrator * bfi_imag,
                                                Array<int> & bdr_marker)
{
   if (bfi_real)
   {
      pmblfr->AddBoundaryIntegrator(bfi_real, bdr_marker);
   }
   if (bfi_imag)
   {
      pmblfi->AddBoundaryIntegrator(bfi_imag, bdr_marker);
   }
}

void
ParMixedSesquilinearForm::AddInteriorFaceIntegrator(BilinearFormIntegrator *
                                                    bfi_real,
                                                    BilinearFormIntegrator * bfi_imag)
{
   if (bfi_real)
   {
      pmblfr->AddInteriorFaceIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      pmblfi->AddInteriorFaceIntegrator(bfi_imag);
   }
}

void
ParMixedSesquilinearForm::AddBdrFaceIntegrator(BilinearFormIntegrator *
                                               bfi_real,
                                               BilinearFormIntegrator * bfi_imag)
{
   if (bfi_real)
   {
      pmblfr->AddBdrFaceIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      pmblfi->AddBdrFaceIntegrator(bfi_imag);
   }
}

void
ParMixedSesquilinearForm::AddBdrFaceIntegrator(BilinearFormIntegrator *
                                               bfi_real,
                                               BilinearFormIntegrator * bfi_imag,
                                               Array<int> & bdr_marker)
{
   if (bfi_real)
   {
      pmblfr->AddBdrFaceIntegrator(bfi_real, bdr_marker);
   }
   if (bfi_imag)
   {
      pmblfi->AddBdrFaceIntegrator(bfi_imag, bdr_marker);
   }
}

void ParMixedSesquilinearForm::AddTraceFaceIntegrator(BilinearFormIntegrator *
                                                      bfi_real,
                                                      BilinearFormIntegrator * bfi_imag)
{
   if (bfi_real)
   {
      pmblfr->AddTraceFaceIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      pmblfi->AddTraceFaceIntegrator(bfi_imag);
   }
}

void ParMixedSesquilinearForm::AddBdrTraceFaceIntegrator(
   BilinearFormIntegrator *bfi_real,
   BilinearFormIntegrator *bfi_imag)
{
   if (bfi_real)
   {
      pmblfr->AddBdrTraceFaceIntegrator(bfi_real);
   }
   if (bfi_imag)
   {
      pmblfi->AddBdrTraceFaceIntegrator(bfi_imag);
   }
}

void ParMixedSesquilinearForm::AddBdrTraceFaceIntegrator(
   BilinearFormIntegrator *bfi_real,
   BilinearFormIntegrator *bfi_imag,
   Array<int> &bdr_marker)
{
   if (bfi_real)
   {
      pmblfr->AddBdrTraceFaceIntegrator(bfi_real, bdr_marker);
   }
   if (bfi_imag)
   {
      pmblfi->AddBdrTraceFaceIntegrator(bfi_imag, bdr_marker);
   }
}

void
ParMixedSesquilinearForm::Assemble(int skip_zeros)
{
   pmblfr->Assemble(skip_zeros);
   pmblfi->Assemble(skip_zeros);
}

void
ParMixedSesquilinearForm::Finalize(int skip_zeros)
{
   pmblfr->Finalize(skip_zeros);
   pmblfi->Finalize(skip_zeros);
}

ComplexHypreParMatrix *
ParMixedSesquilinearForm::ParallelAssemble()
{
   return new ComplexHypreParMatrix(
             pmblfr->ParallelAssemble(), pmblfi->ParallelAssemble(), true, true, conv);
}

void
ParMixedSesquilinearForm::FormRectangularLinearSystem(const Array<int> &
                                                      ess_trial_tdof_list,
                                                      const Array<int> & ess_test_tdof_list,
                                                      Vector & x,
                                                      Vector & b,
                                                      OperatorHandle & A,
                                                      Vector & X,
                                                      Vector & B)
{
   FiniteElementSpace * pfes_trial = pmblfr->TrialFESpace();
   FiniteElementSpace * pfes_test = pmblfr->TestFESpace();
   const int vsize_trial = pfes_trial->GetVSize();
   const int vsize_test = pfes_test->GetVSize();

   // Allocate temporary Vector
   Vector b_0;
   b_0.UseDevice(true);
   b_0.SetSize(vsize_test);
   b_0 = 0.0;

   // Extract the real and imaginary parts of the input Vectors
   MFEM_ASSERT(x.Size() == 2 * vsize_trial,
               "Input GridFunction of incorrect size!");
   x.Read();
   Vector x_r;
   x_r.MakeRef(x, 0, vsize_trial);
   Vector x_i;
   x_i.MakeRef(x, vsize_trial, vsize_trial);

   MFEM_ASSERT(b.Size() == 2 * vsize_test, "Input LinearForm of incorrect size!");
   b.Read();
   Vector b_r;
   b_r.MakeRef(b, 0, vsize_test);
   Vector b_i;
   b_i.MakeRef(b, vsize_test, vsize_test);

   if (conv == ComplexOperator::BLOCK_SYMMETRIC)
   {
      b_i *= -1.0;
   }

   const int tvsize_trial = pfes_trial->GetTrueVSize();
   const int tvsize_test = pfes_test->GetTrueVSize();
   OperatorHandle A_r, A_i;

   X.UseDevice(true);
   X.SetSize(2 * tvsize_trial);
   X = 0.0;

   B.UseDevice(true);
   B.SetSize(2 * tvsize_test);
   B = 0.0;

   Vector X_r;
   X_r.MakeRef(X, 0, tvsize_trial);
   Vector X_i;
   X_i.MakeRef(X, tvsize_trial, tvsize_trial);
   Vector B_r;
   B_r.MakeRef(B, 0, tvsize_test);
   Vector B_i;
   B_i.MakeRef(B, tvsize_test, tvsize_test);

   Vector X_0, B_0;

   if (RealInteg())
   {
      b_0 = b_r;
      pmblfr->FormRectangularLinearSystem(
         ess_trial_tdof_list, ess_test_tdof_list, x_r, b_0, A_r, X_0, B_0);
      X_r = X_0;
      B_r = B_0;

      b_0 = b_i;
      pmblfr->FormRectangularLinearSystem(
         ess_trial_tdof_list, ess_test_tdof_list, x_i, b_0, A_r, X_0, B_0);
      X_i = X_0;
      B_i = B_0;

      if (ImagInteg())
      {
         b_0 = 0.0;
         pmblfi->FormRectangularLinearSystem(
            ess_trial_tdof_list, ess_test_tdof_list, x_i, b_0, A_i, X_0, B_0);
         B_r -= B_0;

         b_0 = 0.0;
         pmblfi->FormRectangularLinearSystem(
            ess_trial_tdof_list, ess_test_tdof_list, x_r, b_0, A_i, X_0, B_0);
         B_i += B_0;
      }
   }
   else if (ImagInteg())
   {
      b_0 = b_i;
      pmblfi->FormRectangularLinearSystem(
         ess_trial_tdof_list, ess_test_tdof_list, x_r, b_0, A_i, X_0, B_0);
      X_r = X_0;
      B_i = B_0;

      b_0 = b_r;
      b_0 *= -1.0;
      pmblfi->FormRectangularLinearSystem(
         ess_trial_tdof_list, ess_test_tdof_list, x_i, b_0, A_i, X_0, B_0);
      X_i = X_0;
      B_r = B_0;
      B_r *= -1.0;
   }
   else
   {
      MFEM_ABORT("Real and Imaginary part of the Mixed Sesquilinear form are empty");
   }

   if (conv == ComplexOperator::BLOCK_SYMMETRIC)
   {
      B_i *= -1.0;
      b_i *= -1.0;
   }

   x_r.SyncAliasMemory(x);
   x_i.SyncAliasMemory(x);
   b_r.SyncAliasMemory(b);
   b_i.SyncAliasMemory(b);

   X_r.SyncAliasMemory(X);
   X_i.SyncAliasMemory(X);
   B_r.SyncAliasMemory(B);
   B_i.SyncAliasMemory(B);

   // A = A_r + i A_i
   A.Clear();
   if ((!A_r.Ptr() || A_r.Type() == Operator::Hypre_ParCSR) &&
       (!A_i.Ptr() || A_i.Type() == Operator::Hypre_ParCSR))
   {
      ComplexHypreParMatrix * A_hyp =
         new ComplexHypreParMatrix(A_r.As<HypreParMatrix>(),
                                   A_i.As<HypreParMatrix>(),
                                   A_r.OwnsOperator(),
                                   A_i.OwnsOperator(),
                                   conv);
      A.Reset<ComplexHypreParMatrix>(A_hyp, true);
   }
   else
   {
      ComplexOperator * A_op = new ComplexOperator(A_r.As<Operator>(),
                                                   A_i.As<Operator>(),
                                                   A_r.OwnsOperator(),
                                                   A_i.OwnsOperator(),
                                                   conv);
      A.Reset<ComplexOperator>(A_op, true);
   }
   A_r.SetOperatorOwner(false);
   A_i.SetOperatorOwner(false);
}

void
ParMixedSesquilinearForm::FormRectangularSystemMatrix(const Array<int> &
                                                      ess_trial_tdof_list,
                                                      const Array<int> & ess_test_tdof_list,
                                                      OperatorHandle & A)
{
   OperatorHandle A_r, A_i;
   if (RealInteg())
   {
      pmblfr->FormRectangularSystemMatrix(ess_trial_tdof_list, ess_test_tdof_list,
                                          A_r);
   }
   if (ImagInteg())
   {
      pmblfi->FormRectangularSystemMatrix(ess_trial_tdof_list, ess_test_tdof_list,
                                          A_i);
   }
   if (!RealInteg() && !ImagInteg())
   {
      MFEM_ABORT("Both Real and Imaginary part of the Mixed Sesquilinear form are empty");
   }

   // A = A_r + i A_i
   A.Clear();
   if ((!A_r.Ptr() || A_r.Type() == Operator::Hypre_ParCSR) &&
       (!A_i.Ptr() || A_i.Type() == Operator::Hypre_ParCSR))
   {
      ComplexHypreParMatrix * A_hyp =
         new ComplexHypreParMatrix(A_r.As<HypreParMatrix>(),
                                   A_i.As<HypreParMatrix>(),
                                   A_r.OwnsOperator(),
                                   A_i.OwnsOperator(),
                                   conv);
      A.Reset<ComplexHypreParMatrix>(A_hyp, true);
   }
   else
   {
      ComplexOperator * A_op = new ComplexOperator(A_r.As<Operator>(),
                                                   A_i.As<Operator>(),
                                                   A_r.OwnsOperator(),
                                                   A_i.OwnsOperator(),
                                                   conv);
      A.Reset<ComplexOperator>(A_op, true);
   }
   A_r.SetOperatorOwner(false);
   A_i.SetOperatorOwner(false);
}

void
ParMixedSesquilinearForm::Update()
{
   pmblfr->Update();
   pmblfi->Update();
}



#endif // MFEM_USE_MPI

}
