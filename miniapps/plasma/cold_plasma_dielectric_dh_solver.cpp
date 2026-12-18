// Copyright (c) 2010-2022, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#include "cold_plasma_dielectric_dh_solver.hpp"
#include <iomanip>
#include <sstream>
#include "cold_plasma_dielectric_coefs.hpp"

#ifdef MFEM_USE_MPI

using namespace std;

namespace mfem
{
using namespace common;

namespace plasma
{
/*
double phi_r_func(const Vector &x)
{
return x[0] + 2.0 * x[1];
}
double phi_i_func(const Vector &x)
{
return 3.0 * x[0] - 2.0 * x[1];
}
*/
// Used for combining scalar coefficients
//double prodFunc(double a, double b) { return a * b; }
/*
ElectricEnergyDensityCoef::ElectricEnergyDensityCoef(VectorCoefficient &Er,
                                                     VectorCoefficient &Ei,
                                                     MatrixCoefficient &epsr,
                                                     MatrixCoefficient &epsi)
   :  ErCoef_(Er),
      EiCoef_(Ei),
      epsrCoef_(epsr),
      epsiCoef_(epsi),
      Er_(3),
      Ei_(3),
      Dr_(3),
      Di_(3),
      eps_r_(3),
      eps_i_(3)
{}

double ElectricEnergyDensityCoef::Eval(ElementTransformation &T,
                                       const IntegrationPoint &ip)
{
   ErCoef_.Eval(Er_, T, ip);
   EiCoef_.Eval(Ei_, T, ip);

   epsrCoef_.Eval(eps_r_, T, ip);
   epsiCoef_.Eval(eps_i_, T, ip);

   if (T.ElementNo == 1)
   {
      cout << "eps_r" << endl;
      eps_r_.Print(std::cout, 3);
      cout << "eps_i" << endl;
      eps_i_.Print(std::cout, 3);
   }

   eps_r_.Mult(Er_, Dr_);
   eps_i_.AddMult_a(-1.0, Ei_, Dr_);

   eps_i_.Mult(Er_, Di_);
   eps_r_.AddMult(Ei_, Di_);

   double u = (Er_ * Dr_) + (Ei_ * Di_);

   return 0.5 * u;
}

MagneticEnergyDensityCoef::MagneticEnergyDensityCoef(double omega,
                                                     VectorCoefficient &dEr,
                                                     VectorCoefficient &dEi,
                                                     Coefficient &muInv)
   : omega_(omega),
     dErCoef_(dEr),
     dEiCoef_(dEi),
     muInvCoef_(muInv),
     Br_(3),
     Bi_(3)
{}

double MagneticEnergyDensityCoef::Eval(ElementTransformation &T,
                                       const IntegrationPoint &ip)
{
   dErCoef_.Eval(Bi_, T, ip); Bi_ /=  omega_;
   dEiCoef_.Eval(Br_, T, ip); Br_ /= -omega_;

   double muInv = muInvCoef_.Eval(T, ip);

   double u = ((Br_ * Br_) + (Bi_ * Bi_)) * muInv;

   return 0.5 * u;
}

EnergyDensityCoef::EnergyDensityCoef(double omega,
                                     VectorCoefficient &Er,
                                     VectorCoefficient &Ei,
                                     VectorCoefficient &dEr,
                                     VectorCoefficient &dEi,
                                     MatrixCoefficient &epsr,
                                     MatrixCoefficient &epsi,
                                     Coefficient &muInv)
   : omega_(omega),
     ErCoef_(Er),
     EiCoef_(Ei),
     dErCoef_(dEr),
     dEiCoef_(dEi),
     epsrCoef_(epsr),
     epsiCoef_(epsi),
     muInvCoef_(muInv),
     Er_(3),
     Ei_(3),
     Dr_(3),
     Di_(3),
     Br_(3),
     Bi_(3),
     eps_r_(3),
     eps_i_(3)
{}

double EnergyDensityCoef::Eval(ElementTransformation &T,
                               const IntegrationPoint &ip)
{
   ErCoef_.Eval(Er_, T, ip);
   EiCoef_.Eval(Ei_, T, ip);

   dErCoef_.Eval(Bi_, T, ip); Bi_ /=  omega_;
   dEiCoef_.Eval(Br_, T, ip); Br_ /= -omega_;

   epsrCoef_.Eval(eps_r_, T, ip);
   epsiCoef_.Eval(eps_i_, T, ip);

   eps_r_.Mult(Er_, Dr_);
   eps_i_.AddMult_a(-1.0, Ei_, Dr_);

   eps_i_.Mult(Er_, Di_);
   eps_r_.AddMult(Ei_, Di_);

   double muInv = muInvCoef_.Eval(T, ip);

   double u = (Er_ * Dr_) + (Ei_ * Di_) + ((Br_ * Br_) + (Bi_ * Bi_)) * muInv;

   return 0.5 * u;
}
 */
PoyntingVectorReCoefDH::PoyntingVectorReCoefDH(double omega,
                                               VectorCoefficient &Er,
                                               VectorCoefficient &Ei,
                                               VectorCoefficient &Hr,
                                               VectorCoefficient &Hi)
   : VectorCoefficient(3),
     omega_(omega),
     ErCoef_(Er),
     EiCoef_(Ei),
     HrCoef_(Hr),
     HiCoef_(Hi),
     Er_(3),
     Ei_(3),
     Hr_(3),
     Hi_(3)
{}

void PoyntingVectorReCoefDH::Eval(Vector &S, ElementTransformation &T,
                                  const IntegrationPoint &ip)
{
   ErCoef_.Eval(Er_, T, ip);
   EiCoef_.Eval(Ei_, T, ip);

   HrCoef_.Eval(Hr_, T, ip);
   HiCoef_.Eval(Hi_, T, ip);

   S.SetSize(3);

   S[0] = Er_[1] * Hr_[2] - Er_[2] * Hr_[1] +
          Ei_[1] * Hi_[2] - Ei_[2] * Hi_[1] ;

   S[1] = Er_[2] * Hr_[0] - Er_[0] * Hr_[2] +
          Ei_[2] * Hi_[0] - Ei_[0] * Hi_[2] ;

   S[2] = Er_[0] * Hr_[1] - Er_[1] * Hr_[0] +
          Ei_[0] * Hi_[1] - Ei_[1] * Hi_[0] ;

   S *= 0.5;
}

PoyntingVectorImCoefDH::PoyntingVectorImCoefDH(double omega,
                                               VectorCoefficient &Er,
                                               VectorCoefficient &Ei,
                                               VectorCoefficient &Hr,
                                               VectorCoefficient &Hi)
   : VectorCoefficient(3),
     omega_(omega),
     ErCoef_(Er),
     EiCoef_(Ei),
     HrCoef_(Hr),
     HiCoef_(Hi),
     Er_(3),
     Ei_(3),
     Hr_(3),
     Hi_(3)
{}

void PoyntingVectorImCoefDH::Eval(Vector &S, ElementTransformation &T,
                                  const IntegrationPoint &ip)
{
   ErCoef_.Eval(Er_, T, ip);
   EiCoef_.Eval(Ei_, T, ip);

   HrCoef_.Eval(Hr_, T, ip);
   HiCoef_.Eval(Hi_, T, ip);

   S.SetSize(3);

   S[0] = Er_[1] * Hi_[2] - Er_[2] * Hi_[1] -
          Ei_[1] * Hr_[2] + Ei_[2] * Hr_[1] ;

   S[1] = Er_[2] * Hi_[0] - Er_[0] * Hi_[2] -
          Ei_[2] * Hr_[0] + Ei_[0] * Hr_[2] ;

   S[2] = Er_[0] * Hi_[1] - Er_[1] * Hi_[0] -
          Ei_[0] * Hr_[1] + Ei_[1] * Hr_[0] ;

   S *= 0.5;
}

void nxGradIntegrator::AssembleElementMatrix2(const FiniteElement &trial_fe,
                                              const FiniteElement &test_fe,
                                              ElementTransformation &Trans,
                                              DenseMatrix &elmat)
{
   int  test_nd = test_fe.GetDof();
   int trial_nd = trial_fe.GetDof();
   int     sdim = Trans.GetSpaceDim();
   double w;

#ifdef MFEM_THREAD_SAFE
   Vector nor, nxj;
   DenseMatrix test_shape;
   DenseMatrix trial_dshape;
#endif

   nor.SetSize(sdim);
   nxj.SetSize(sdim);
   test_shape.SetSize(test_nd, sdim);
   trial_dshape.SetSize(trial_nd, sdim);

   elmat.SetSize(test_nd, trial_nd);

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      int ir_order = this->GetIntegrationOrder(trial_fe, test_fe, Trans);
      ir = &IntRules.Get(trial_fe.GetGeomType(), ir_order);
   }

   elmat = 0.0;
   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);
      Trans.SetIntPoint(&ip);

      CalcOrtho(Trans.Jacobian(), nor);

      test_fe.CalcPhysVShape(Trans, test_shape);
      trial_fe.CalcPhysDShape(Trans, trial_dshape);

      w = ip.weight;
      if (Q)
      {
         w *= Q->Eval(Trans, ip);
      }

      for (int j=0; j<trial_nd; j++)
      {
         // Compute cross product
         nxj[0] = nor[1] * trial_dshape(j,2) - nor[2] * trial_dshape(j,1);
         nxj[1] = nor[2] * trial_dshape(j,0) - nor[0] * trial_dshape(j,2);
         nxj[2] = nor[0] * trial_dshape(j,1) - nor[1] * trial_dshape(j,0);

         for (int i=0; i<test_nd; i++)
         {
            // Compute inner product
            elmat(i,j) += w * (nxj[0] * test_shape(i,0) +
                               nxj[1] * test_shape(i,1) +
                               nxj[2] * test_shape(i,2));
         }
      }

   }
}

void nxkIntegrator::AssembleElementMatrix2(const FiniteElement &trial_fe,
                                           const FiniteElement &test_fe,
                                           ElementTransformation &Trans,
                                           DenseMatrix &elmat)
{
   int  test_nd = test_fe.GetDof();
   int trial_nd = trial_fe.GetDof();
   int     sdim = Trans.GetSpaceDim();
   double w;

#ifdef MFEM_THREAD_SAFE
   Vector nor, nxj, k;
   DenseMatrix test_shape;
   Vector trial_shape;
#endif

   nor.SetSize(sdim);
   nxj.SetSize(sdim);
   k.SetSize(sdim);
   test_shape.SetSize(test_nd, sdim);
   trial_shape.SetSize(trial_nd);

   elmat.SetSize(test_nd, trial_nd);

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      int ir_order = this->GetIntegrationOrder(trial_fe, test_fe, Trans);
      ir = &IntRules.Get(trial_fe.GetGeomType(), ir_order);
   }

   elmat = 0.0;
   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);
      Trans.SetIntPoint(&ip);

      CalcOrtho(Trans.Jacobian(), nor);

      K->Eval(k, Trans, ip);

      // Compute cross product
      nxj[0] = nor[1] * k[2] - nor[2] * k[1];
      nxj[1] = nor[2] * k[0] - nor[0] * k[2];
      nxj[2] = nor[0] * k[1] - nor[1] * k[0];

      w = ip.weight;
      if (Q)
      {
         w *= Q->Eval(Trans, ip);
      }

      test_fe.CalcPhysVShape(Trans, test_shape);
      trial_fe.CalcPhysShape(Trans, trial_shape);

      for (int j=0; j<trial_nd; j++)
      {
         for (int i=0; i<test_nd; i++)
         {
            // Compute inner product
            elmat(i,j) += w * (nxj[0] * test_shape(i,0) +
                               nxj[1] * test_shape(i,1) +
                               nxj[2] * test_shape(i,2)) * trial_shape[j];
         }
      }

   }
}

void zkxIntegrator::AssembleElementMatrix2(const FiniteElement &trial_fe,
                                           const FiniteElement &test_fe,
                                           ElementTransformation &Trans,
                                           DenseMatrix &elmat)
{
   int  test_nd = test_fe.GetDof();
   int trial_nd = trial_fe.GetDof();
   int     sdim = Trans.GetSpaceDim();
   double w;

#ifdef MFEM_THREAD_SAFE
   Vector nor, nxj, k;
   Vector test_shape;
   DenseMatrix trial_shape;
#endif

   nor.SetSize(sdim);
   nxj.SetSize(sdim);
   k.SetSize(sdim);
   test_shape.SetSize(test_nd);
   trial_shape.SetSize(trial_nd, sdim);

   elmat.SetSize(test_nd, trial_nd);

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      int ir_order = this->GetIntegrationOrder(trial_fe, test_fe, Trans);
      ir = &IntRules.Get(trial_fe.GetGeomType(), ir_order);
   }

   elmat = 0.0;
   for (int p = 0; p < ir->GetNPoints(); p++)
   {
      const IntegrationPoint &ip = ir->IntPoint(p);
      Trans.SetIntPoint(&ip);

      CalcOrtho(Trans.Jacobian(), nor);

      K->Eval(k, Trans, ip);

      // Compute cross product
      nxj[0] = nor[1] * k[2] - nor[2] * k[1];
      nxj[1] = nor[2] * k[0] - nor[0] * k[2];
      nxj[2] = nor[0] * k[1] - nor[1] * k[0];

      w = a * ip.weight;
      if (Z)
      {
         w *= Z->Eval(Trans, ip);
      }

      test_fe.CalcPhysShape(Trans, test_shape);
      trial_fe.CalcPhysVShape(Trans, trial_shape);

      for (int j=0; j<trial_nd; j++)
      {
         for (int i=0; i<test_nd; i++)
         {
            // Compute inner product
            elmat(i,j) += w * (nxj[0] * trial_shape(j,0) +
                               nxj[1] * trial_shape(j,1) +
                               nxj[2] * trial_shape(j,2)) * test_shape[i];
         }
      }

   }
}

CPDSolverDH::CPDSolverDH(ParMesh & pmesh, int order, double omega,
                         CPDSolverDH::SolverType sol, SolverOptions & sOpts,
                         CPDSolverDH::PrecondType prec,
                         ComplexOperator::Convention conv,
                         VectorCoefficient & BCoef,
                         MatrixCoefficient & epsInvReCoef,
                         MatrixCoefficient & epsInvImCoef,
                         MatrixCoefficient & epsAbsCoef,
                         MatrixCoefficient & susceptReCoef,
                         MatrixCoefficient & susceptImCoef,
                         MatrixCoefficient & susceptReCoef_e,
                         MatrixCoefficient & susceptImCoef_e,
                         MatrixCoefficient & susceptReCoef_i1,
                         MatrixCoefficient & susceptImCoef_i1,
                         MatrixCoefficient * susceptReCoef_i2,
                         MatrixCoefficient * susceptImCoef_i2,
                         MatrixCoefficient * susceptReCoef_i3,
                         MatrixCoefficient * susceptImCoef_i3,
                         MatrixCoefficient * muReCoef,
                         MatrixCoefficient * muImCoef,
                         Coefficient & muCoef,
                         Coefficient * etaCoef,
                         VectorCoefficient * kReCoef,
                         VectorCoefficient * kImCoef,
                         Array<int> & abcs,
                         Array<ComplexVectorCoefficientByAttr*> & dbcs,
                         Array<ComplexVectorCoefficientByAttr*> & nbcs,
                         Array<ComplexCoefficientByAttr*> & sbcs,
                         void (*j_r_src)(const Vector&, Vector&),
                         void (*j_i_src)(const Vector&, Vector&),
                         bool vis_u, bool pa, bool dim2)
   : myid_(0),
     num_procs_(1),
     order_(order),
     logging_(1),
     sol_(sol),
     solOpts_(sOpts),
     prec_(prec),
     conv_(conv),
     ownsEta_(etaCoef == NULL),
     vis_u_(vis_u),
     pa_(pa),
     dim2_(dim2),
     omega_(omega),
     pmesh_(&pmesh),
     L2FESpace_(NULL),
     L2FESpace2p_(NULL),
     L2VFESpace_(NULL),
     H1FESpace_(NULL),
     HCurlFESpace_(NULL),
     HDivFESpace_(NULL),
     HDivFESpace2p_(NULL),
     a1_(NULL),
     // b1_(NULL),
     nxD01_(NULL),
     d21EpsInv_(NULL),
     // m2_(NULL),
     m3_(NULL),
     M3_(NULL),
     PHIr_(NULL),
     PHIi_(NULL),
     // m12EpsRe_(NULL),
     // m12EpsIm_(NULL),
     m1_(NULL),
     m21EpsInv_(NULL),
     negOneCoef_(-1.0),
     sheathPowCoef_(NULL),
     m0_(NULL),
     // n20ZRe_(NULL),
     // n20ZIm_(NULL),
     nzD12_(NULL),
     grad_(NULL),
     curl_(NULL),
     kReCross_(NULL),
     kImCross_(NULL),
     h_(NULL),
     hr_(NULL),
     hi_(NULL),
     temp_(NULL),
     //ht_real_(NULL),
     //ht_imag_(NULL),
     e_(NULL),
     // e_tmp_(NULL),
     d_(NULL),
     j_(NULL),
     curlj_(NULL),
     phi_(NULL),
     prev_phi_(NULL),
     H_iter_(0),
     // temp_(NULL),
     // phi_tmp_(NULL),
     rectPot_(NULL),
     sheath_pow_(NULL),
     Bn_(NULL),
     rhs1_(NULL),
     rhs0_(NULL),
     e_t_(NULL),
     e_b_(NULL),
     h_b_(NULL),
     e_perp_(NULL),
     e_plus_(NULL),
     e_min_(NULL),
     power_absorp_t_(NULL),
     h_v_(NULL),
     e_v_(NULL),
     d_v_(NULL),
     phi_v_(NULL),
     j_v_(NULL),
     b_hat_(NULL),
     // u_(NULL),
     // uE_(NULL),
     // uB_(NULL),
     S_(NULL),
     StixS_(NULL),
     StixD_(NULL),
     StixP_(NULL),
     EpsPara_(NULL),
     BCoef_(&BCoef),
     // epsReCoef_(&epsReCoef),
     // epsImCoef_(&epsImCoef),
     epsInvReCoef_(&epsInvReCoef),
     epsInvImCoef_(&epsInvImCoef),
     susceptReCoef_(&susceptReCoef),
     susceptImCoef_(&susceptImCoef),
     susceptReCoef_e_(&susceptReCoef_e),
     susceptImCoef_e_(&susceptImCoef_e),
     susceptReCoef_i1_(&susceptReCoef_i1),
     susceptImCoef_i1_(&susceptImCoef_i1),
     susceptReCoef_i2_(susceptReCoef_i2),
     susceptImCoef_i2_(susceptImCoef_i2),
     susceptReCoef_i3_(susceptReCoef_i3),
     susceptImCoef_i3_(susceptImCoef_i3),
     pabs_total_(0.0),
     power_scale_(1.0),
     // epsAbsCoef_(&epsAbsCoef),
     muCoef_(&muCoef),
     muReCoef_(muReCoef),
     muImCoef_(muImCoef),
     muInvReCoef_(muCoef, -1),
     etaCoef_(etaCoef),
     kReCoef_(kReCoef),
     kImCoef_(kImCoef),
     SReCoef_(NULL),
     SImCoef_(NULL),
     DReCoef_(NULL),
     DImCoef_(NULL),
     PReCoef_(NULL),
     PImCoef_(NULL),
     omegaCoef_(new ConstantCoefficient(omega_)),
     negOmegaCoef_(new ConstantCoefficient(-omega_)),
     omega2Coef_(new ConstantCoefficient(pow(omega_, 2))),
     negOmega2Coef_(new ConstantCoefficient(-pow(omega_, 2))),
     abcCoef_(NULL),
     sinkx_(NULL),
     coskx_(NULL),
     negsinkx_(NULL),
     // negMuInvCoef_(NULL),
     massCoef_(NULL),
     massReCoef_(NULL),
     massImCoef_(NULL),
     posMassCoef_(NULL),
     kekReCoef_(kReCoef_, kImCoef_, epsInvReCoef_, epsInvImCoef_, true, -1.0),
     kekImCoef_(kReCoef_, kImCoef_, epsInvReCoef_, epsInvImCoef_, false, -1.0),
     keReCoef_(kReCoef_, kImCoef_, epsInvReCoef_, epsInvImCoef_, true),
     keImCoef_(kReCoef_, kImCoef_, epsInvReCoef_, epsInvImCoef_, false, -1.0),
     ekReCoef_(kReCoef_, kImCoef_, epsInvReCoef_, epsInvImCoef_, true),
     ekImCoef_(kReCoef_, kImCoef_, epsInvReCoef_, epsInvImCoef_, false, -1.0),
     // negMuInvkxkxCoef_(NULL),
     // negMuInvkCoef_(NULL),
     jrCoef_(NULL),
     jiCoef_(NULL),
     rhsrCoef_(NULL),
     rhsiCoef_(NULL),
     erCoef_(NULL),
     eiCoef_(NULL),
     hrCoef_(NULL),
     hiCoef_(NULL),
     // uCoef_(omega_, erCoef_, eiCoef_, derCoef_, deiCoef_,
     //       *epsReCoef_, *epsImCoef_, *muInvCoef_),
     // uECoef_(erCoef_, eiCoef_, *epsReCoef_, *epsImCoef_),
     // uBCoef_(omega_, derCoef_, deiCoef_, *muInvCoef_),
     SrCoef_(omega_, erCoef_, eiCoef_, hrCoef_, hiCoef_),
     SiCoef_(omega_, erCoef_, eiCoef_, hrCoef_, hiCoef_),
     j_r_src_(j_r_src),
     j_i_src_(j_i_src),
     // e_r_bc_(e_r_bc),
     // e_i_bc_(e_i_bc),
     dbcs_(&dbcs),
     nbcs_(&nbcs),
     nkbcs_(NULL),
     sbcs_(&sbcs),
     visit_dc_(NULL)
{
   // Initialize MPI variables
   MPI_Comm_size(pmesh_->GetComm(), &num_procs_);
   MPI_Comm_rank(pmesh_->GetComm(), &myid_);

   if ( myid_ == 0 && logging_ > 0 )
   {
      cout << "Constructing CPDSolverDH ..." << endl;
   }

   tic_toc.Clear();
   tic_toc.Start();

   // Define compatible parallel finite element spaces on the parallel
   // mesh. Here we use arbitrary order H1, Nedelec, and Raviart-Thomas finite
   // elements.
   H1FESpace_    = new H1_ParFESpace(pmesh_,order,pmesh_->Dimension());
   HCurlFESpace_ = new ND_ParFESpace(pmesh_,order,pmesh_->Dimension());
   HDivFESpace_  = new RT_ParFESpace(pmesh_,order,pmesh_->Dimension());
   L2FESpace_    = new L2_ParFESpace(pmesh_,order-1,pmesh_->Dimension());

   if (BCoef_ || kReCoef_ || kImCoef_)
   {
      L2VFESpace_ = new L2_ParFESpace(pmesh_,order,pmesh_->Dimension(),
                                      pmesh_->SpaceDimension());
   }
   if (BCoef_)
   {
      e_b_ = new ParComplexGridFunction(L2FESpace_);
      *e_b_ = 0.0;
      h_b_ = new ParComplexGridFunction(L2FESpace_);
      *h_b_ = 0.0;
      e_perp_ = new ParComplexGridFunction(L2VFESpace_);
      *e_perp_ = 0.0;
      e_plus_ = new ParComplexGridFunction(L2FESpace_);
      *e_plus_ = 0.0;
      e_min_ = new ParComplexGridFunction(L2FESpace_);
      *e_min_ = 0.0;
      b_hat_ = new ParGridFunction(HDivFESpace_);
      EpsPara_ = new ParComplexGridFunction(L2FESpace_);
   }
   // Per-species susceptibilities (not owned): electrons, ion 1, ion 2, ion 3
   {
      MatrixCoefficient * sr[4] = { susceptReCoef_e_, susceptReCoef_i1_,
                                    susceptReCoef_i2_, susceptReCoef_i3_
                                  };
      MatrixCoefficient * si[4] = { susceptImCoef_e_, susceptImCoef_i1_,
                                    susceptImCoef_i2_, susceptImCoef_i3_
                                  };
      for (int i=0; i<4; i++)
      {
         if (sr[i] && si[i])
         {
            susceptReSpecies_.Append(sr[i]);
            susceptImSpecies_.Append(si[i]);
            speciesId_.Append(i);
         }
      }
      pabs_species_.SetSize(susceptReSpecies_.Size());
      pabs_species_ = 0.0;
   }

   // Absorbed power density maps [W/m^3]
   // Discontinuous space for the power maps: the power density is a
   // product of two order-p fields, and a continuous (H1) projection only
   // samples it at shared nodes, which shows up as element-scale noise.
   if (L2FESpace2p_ == NULL)
   {
      L2FESpace2p_ = new L2_ParFESpace(pmesh_, 2*order-1, pmesh_->Dimension());
   }
   power_absorp_t_ = new ParGridFunction(L2FESpace2p_);
   *power_absorp_t_ = 0.0;

   power_absorp_s_.SetSize(susceptReSpecies_.Size());
   for (int i=0; i<power_absorp_s_.Size(); i++)
   {
      power_absorp_s_[i] = new ParGridFunction(L2FESpace2p_);
      *power_absorp_s_[i] = 0.0;
   }

   if (kReCoef_ || kImCoef_)
   {
      e_t_ = new ParGridFunction(L2VFESpace_);
      h_v_ = new ParComplexGridFunction(L2VFESpace_);
      e_v_ = new ParComplexGridFunction(L2VFESpace_);
      d_v_ = new ParComplexGridFunction(L2VFESpace_);
      j_v_ = new ParComplexGridFunction(L2VFESpace_);
      if (sbcs_->Size() > 0)
      {
         phi_v_ = new ParComplexGridFunction(L2FESpace_);
      }

      sinkx_ = new ComplexPhaseCoefficient(*kReCoef_, *kImCoef_, sin);
      coskx_ = new ComplexPhaseCoefficient(*kReCoef_, *kImCoef_, cos);
      negsinkx_ = new ProductCoefficient(-1.0, *sinkx_);

      // negMuInvCoef_ = new ProductCoefficient(-1.0, *muInvCoef_);
      // negMuInvkCoef_ = new ScalarVectorProductCoefficient(*negMuInvCoef_,
      //                                                    *kCoef_);
      // negMuInvkxkxCoef_ = new CrossCrossCoefficient(*muInvCoef_, *kCoef_);
   }
   else
   {
      e_t_ = new ParGridFunction(HCurlFESpace_);
   }

   // HDivFESpace_  = new RT_ParFESpace(pmesh_,order,pmesh_->Dimension());
   if (false)
   {
      GridFunction * nodes = pmesh_->GetNodes();
      cout << "nodes is " << nodes << endl;
      for (int i=0; i<HCurlFESpace_->GetNBE(); i++)
      {
         const FiniteElement &be = *HCurlFESpace_->GetBE(i);
         ElementTransformation *eltrans = HCurlFESpace_->GetBdrElementTransformation (i);
         cout << i << '\t' << pmesh_->GetBdrAttribute(i)
              << '\t' << be.GetGeomType()
              << '\t' << eltrans->ElementNo
              << '\t' << eltrans->Attribute
              << endl;
      }
   }

   blockTrueOffsets_.SetSize(3);
   blockTrueOffsets_[0] = 0;
   blockTrueOffsets_[1] = HCurlFESpace_->TrueVSize();
   blockTrueOffsets_[2] = HCurlFESpace_->TrueVSize();
   blockTrueOffsets_.PartialSum();

   this->collectBdrAttributes(*dbcs_, dbc_bdr_marker_);
   this->locateTrueDBCDofs(dbc_bdr_marker_,
                           dbc_nd_tdofs_);

   this->collectBdrAttributes(*sbcs_, sbc_bdr_marker_);
   this->locateTrueSBCDofs(sbc_bdr_marker_, non_sbc_h1_tdofs_,
                           sbc_nd_tdofs_);

   if ( sbcs_->Size() > 0 )
   {
      if ( myid_ == 0 && logging_ > 0 ) {cout << "Building nxD01_" << endl;}
      nxD01_ = new ParMixedSesquilinearForm(H1FESpace_, HCurlFESpace_, conv_);
      nxD01_->AddBoundaryIntegrator(NULL,
                                    new nxGradIntegrator(*omegaCoef_),
                                    sbc_bdr_marker_);
      if (kReCoef_ || kImCoef_)
      {
         nxD01_->AddBoundaryIntegrator((kReCoef_) ?
                                       new nxkIntegrator(*kReCoef_,
                                                         *negOmegaCoef_) : NULL,
                                       (kImCoef_) ?
                                       new nxkIntegrator(*kImCoef_,
                                                         *negOmegaCoef_) : NULL,
                                       sbc_bdr_marker_);
      }
      if ( myid_ == 0 && logging_ > 0 ) {cout << "Done Building nxD01_" << endl;}
   }

   // Setup various coefficients
   /*
   // Vector Potential on the outer surface
   if ( a_bc_ == NULL )
   {
      Vector Zero(3);
      Zero = 0.0;
      aBCCoef_ = new VectorConstantCoefficient(Zero);
   }
   else
   {
      aBCCoef_ = new VectorFunctionCoefficient(pmesh_->SpaceDimension(),
                                               *a_bc_);
   }
   */
   if (muReCoef_)
   {
      massReCoef_ = new ScalarMatrixProductCoefficient(*negOmega2Coef_,
                                         *muReCoef_);
      massImCoef_ = new ScalarMatrixProductCoefficient(*negOmega2Coef_,
                                         *muImCoef_);      
   }
   else
   {
      massCoef_ = new ProductCoefficient(*negOmega2Coef_,
                                         *muCoef_);
   }

   posMassCoef_ = new ProductCoefficient(*omega2Coef_,
                                         *muCoef_);

   // Impedance of free space

   if ( abcs.Size() > 0 )
   {
      if ( myid_ == 0 && logging_ > 0 )
      {
         cout << "Creating Admittance Coefficient" << endl;
      }

      abc_bdr_marker_.SetSize(pmesh.bdr_attributes.Max());
      if ( abcs.Size() == 1 && abcs[0] < 0 )
      {
         // Mark all boundaries as absorbing
         abc_bdr_marker_ = 1;
      }
      else
      {
         // Mark select boundaries as absorbing
         abc_bdr_marker_ = 0;
         for (int i=0; i<abcs.Size(); i++)
         {
            abc_bdr_marker_[abcs[i]-1] = 1;
         }
      }

      if ( etaCoef_ == NULL )
      {
         etaCoef_ = new ConstantCoefficient(sqrt(mu0_/epsilon0_));
      }
      abcCoef_ = new TransformedCoefficient(negOmegaCoef_, etaCoef_,
                                            prodFunc);
   }

   // Volume Current Density
   if ( j_r_src_ != NULL )
   {
      jrCoef_ = new VectorFunctionCoefficient(pmesh_->SpaceDimension(),
                                              j_r_src_);
   }
   else
   {
      Vector j(3); j = 0.0;
      jrCoef_ = new VectorConstantCoefficient(j);
   }
   if ( j_i_src_ != NULL )
   {
      jiCoef_ = new VectorFunctionCoefficient(pmesh_->SpaceDimension(),
                                              j_i_src_);
   }
   else
   {
      Vector j(3); j = 0.0;
      jiCoef_ = new VectorConstantCoefficient(j);
   }
   //rhsrCoef_ = new ScalarVectorProductCoefficient(omega_, *jiCoef_);
   //rhsiCoef_ = new ScalarVectorProductCoefficient(-omega_, *jrCoef_);

   if (nbcs_->Size() > 0)
   {
      nkbcs_ = new Array<ComplexVectorCoefficientByAttr*>(nbcs_->Size());
      for (int i=0; i<nbcs_->Size(); i++)
      {
         (*nkbcs_)[i] = new ComplexVectorCoefficientByAttr;
         (*nkbcs_)[i]->attr = (*nbcs_)[i]->attr;
         (*nkbcs_)[i]->attr_marker.SetSize(pmesh.bdr_attributes.Max());
         (*nkbcs_)[i]->attr_marker = 0;
         for (int j=0; j<(*nbcs_)[i]->attr.Size(); j++)
         {
            (*nkbcs_)[i]->attr_marker[(*nbcs_)[i]->attr[j] - 1] = 1;
         }

         (*nkbcs_)[i]->real =
            new ScalarVectorProductCoefficient(-omega_, *(*nbcs_)[i]->imag);
         (*nkbcs_)[i]->imag =
            new ScalarVectorProductCoefficient(omega_, *(*nbcs_)[i]->real);
      }
   }
   /*
   // Magnetization
   if ( m_src_ != NULL )
   {
      mCoef_ = new VectorFunctionCoefficient(pmesh_->SpaceDimension(),
                                             m_src_);
   }
   */
   // Bilinear Forms
   a1_ = new ParSesquilinearForm(HCurlFESpace_, conv_);
   if (pa_) { a1_->SetAssemblyLevel(AssemblyLevel::PARTIAL); }
   a1_->AddDomainIntegrator(new CurlCurlIntegrator(*epsInvReCoef_),
                            new CurlCurlIntegrator(*epsInvImCoef_));
   if (muReCoef_)
   {
      a1_->AddDomainIntegrator(new VectorFEMassIntegrator(*massReCoef_), new VectorFEMassIntegrator(*massImCoef_)); 
   }
   else
   {
      a1_->AddDomainIntegrator(new VectorFEMassIntegrator(*massCoef_), NULL);  
   }
   
   if (kReCoef_ || kImCoef_)
   {
      if (pa_)
      {
         MFEM_ABORT("kCoef_: Partial Assembly has not yet been implemented for "
                    "MixedCrossCurlIntegrator and MixedWeakCurlCrossIntegrator.");
      }
      a1_->AddDomainIntegrator(new VectorFEMassIntegrator(kekReCoef_),
                               new VectorFEMassIntegrator(kekImCoef_));
      a1_->AddDomainIntegrator(new MixedVectorCurlIntegrator(keImCoef_),
                               new MixedVectorCurlIntegrator(keReCoef_));
      a1_->AddDomainIntegrator(new MixedVectorWeakCurlIntegrator(ekImCoef_),
                               new MixedVectorWeakCurlIntegrator(ekReCoef_));

      kReCross_ = new ParDiscreteLinearOperator(HCurlFESpace_, HDivFESpace_);
      kReCross_->AddDomainInterpolator(
         new VectorCrossProductInterpolator(*kReCoef_));

      kImCross_ = new ParDiscreteLinearOperator(HCurlFESpace_, HDivFESpace_);
      kImCross_->AddDomainInterpolator(
         new VectorCrossProductInterpolator(*kImCoef_));
   }
   if ( abcCoef_ )
   {
      if (pa_)
      {
         MFEM_ABORT("abcCoef_: Partial Assembly has not yet been tested for "
                    "this BoundaryIntegrator.");
      }
      a1_->AddBoundaryIntegrator(NULL, new VectorFEMassIntegrator(*abcCoef_),
                                 abc_bdr_marker_);
   }
   /*
   if ( sbcReCoef_ && sbcImCoef_ )
   {
      if (pa_)
      {
         MFEM_ABORT("sbcCoef_: Partial Assembly has not yet been tested for "
                    "this BoundaryIntegrator.");
      }
      a1_->AddBoundaryIntegrator(new VectorFEMassIntegrator(*sbcReCoef_),
                                 new VectorFEMassIntegrator(*sbcImCoef_),
                                 sbc_marker_);
   }
   */
   /*
   b1_ = new ParBilinearForm(HCurlFESpace_);
   if (pa_) { b1_->SetAssemblyLevel(AssemblyLevel::PARTIAL); }
   b1_->AddDomainIntegrator(new CurlCurlIntegrator(*muInvCoef_));
   // b1_->AddDomainIntegrator(new VectorFEMassIntegrator(*epsAbsCoef_));
   b1_->AddDomainIntegrator(new VectorFEMassIntegrator(*posMassCoef_));
   //b1_->AddDomainIntegrator(new VectorFEMassIntegrator(*massImCoef_));
   */
   d21EpsInv_ = new ParMixedSesquilinearForm(HDivFESpace_, HCurlFESpace_,
                                             conv_);
   d21EpsInv_->AddDomainIntegrator(
      new MixedVectorWeakCurlIntegrator(*epsInvReCoef_),
      new MixedVectorWeakCurlIntegrator(*epsInvImCoef_));

   if (kReCoef_ || kImCoef_)
   {
      d21EpsInv_->AddDomainIntegrator(new VectorFEMassIntegrator(keImCoef_),
                                      new VectorFEMassIntegrator(keReCoef_));
   }
   /*
   m2_ = new ParBilinearForm(HDivFESpace_);
   if (pa_) { m2_->SetAssemblyLevel(AssemblyLevel::PARTIAL); }
   m2_->AddDomainIntegrator(new VectorFEMassIntegrator);

   m12EpsRe_ = new ParMixedBilinearForm(HCurlFESpace_, HDivFESpace_);
   m12EpsIm_ = new ParMixedBilinearForm(HCurlFESpace_, HDivFESpace_);
   m12EpsRe_->AddDomainIntegrator(new VectorFEMassIntegrator(*epsReCoef_));
   m12EpsIm_->AddDomainIntegrator(new VectorFEMassIntegrator(*epsImCoef_));
   */
   if (pa_)
   {
      // TODO: PA
      //m12EpsRe_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
      //m12EpsIm_->SetAssemblyLevel(AssemblyLevel::PARTIAL);
   }
   m1_ = new ParSesquilinearForm(HCurlFESpace_, conv_);
   if (pa_) { m1_->SetAssemblyLevel(AssemblyLevel::PARTIAL); }
   m1_->AddDomainIntegrator(new VectorFEMassIntegrator, NULL);

   m21EpsInv_ = new ParMixedSesquilinearForm(HDivFESpace_, HCurlFESpace_, conv_);
   m21EpsInv_->AddDomainIntegrator(new VectorFEMassIntegrator(*epsInvReCoef_),
                                   new VectorFEMassIntegrator(*epsInvImCoef_));

   // For Core power dissipation
   // Core = volume attribute 4, SOL = volume attribute 3 (if present).
   // Guard the indices: meshes with fewer attributes (e.g. 1..3) would
   // otherwise write past the end of the marker arrays.
   core_attr_marker_.SetSize(pmesh.attributes.Max());
   core_attr_marker_ = 0;
   if (core_attr_marker_.Size() > 3) { core_attr_marker_[3] = 1; }

   sol_attr_marker_.SetSize(pmesh.attributes.Max());
   sol_attr_marker_ = 0;
   if (sol_attr_marker_.Size() > 2) { sol_attr_marker_[2] = 1; }


   if (sbcs_->Size() > 0)
   {
      // TODO: PA does not support BoundaryIntegrator yet
      /*
      m0_ = new ParBilinearForm(H1FESpace_);

      n20ZRe_ = new ParMixedBilinearForm(HDivFESpace_, H1FESpace_);
      n20ZIm_ = new ParMixedBilinearForm(HDivFESpace_, H1FESpace_);
      */
      m0_ = new ParSesquilinearForm(H1FESpace_, conv_);
      nzD12_ = new ParMixedSesquilinearForm(HCurlFESpace_, H1FESpace_, conv_);
      m3_ = new ParBilinearForm(H1FESpace_);


      for (int i=0; i<sbcs_->Size(); i++)
      {
         ComplexCoefficientByAttr * sbc = (*sbcs_)[i];
         /*
              m0_->AddBoundaryIntegrator(new MassIntegrator, sbc.attr_marker);

              n20ZRe_->AddBoundaryIntegrator(new MassIntegrator(*sbc.real),
                                             sbc.attr_marker);
              n20ZIm_->AddBoundaryIntegrator(new MassIntegrator(*sbc.imag),
                                             sbc.attr_marker);
         */
         m0_->AddBoundaryIntegrator(new MassIntegrator(negOneCoef_), NULL,
                                    sbc->attr_marker);
         nzD12_->AddBoundaryIntegrator(new VectorFECurlIntegrator(*sbc->real),
                                       new VectorFECurlIntegrator(*sbc->imag),
                                       sbc->attr_marker);
         m3_->AddBoundaryIntegrator(new MassIntegrator(*sheathPowCoef_),
                                       sbc->attr_marker);

         if (kReCoef_)
         {
            nzD12_->AddBoundaryIntegrator(new zkxIntegrator(*sbc->imag,
                                                            *kReCoef_, -1.0),
                                          new zkxIntegrator(*sbc->real,
                                                            *kReCoef_,  1.0),
                                          sbc->attr_marker);
         }
         if (kImCoef_)
         {
            nzD12_->AddBoundaryIntegrator(new zkxIntegrator(*sbc->real,
                                                            *kImCoef_, -1.0),
                                          new zkxIntegrator(*sbc->imag,
                                                            *kImCoef_, -1.0),
                                          sbc->attr_marker);
         }
      }
   }

   // Build grid functions
   h_  = new ParComplexGridFunction(HCurlFESpace_);
   *h_ = 0.0;

   hr_  = new ParGridFunction(HCurlFESpace_);
   *hr_ = 0.0;
   hi_  = new ParGridFunction(HCurlFESpace_);
   *hi_ = 0.0;

   temp_ = new ParGridFunction(HCurlFESpace_);
   *temp_ = 0.0;

   //ht_real_  = new ParGridFunction(HCurlFESpace_);
   //*ht_real_ = 0.0;
   //ht_imag_  = new ParGridFunction(HCurlFESpace_);
   //*ht_imag_ = 0.0;

   e_  = new ParComplexGridFunction(HCurlFESpace_);
   *e_ = 0.0;

   d_  = new ParComplexGridFunction(HDivFESpace_);
   *d_ = 0.0;

   j_  = new ParComplexGridFunction(HDivFESpace_);
   *j_ = 0.0;

   curlj_  = new ParComplexLinearForm(HCurlFESpace_, conv_);
   curlj_->real() = 0.0;
   curlj_->imag() = 0.0;

   prev_phi_  = new ParComplexGridFunction(H1FESpace_);
   phi_  = new ParComplexGridFunction(H1FESpace_);
   *prev_phi_ = 0.0;
   *phi_ = 0.0;

   curl_ = new ParDiscreteCurlOperator(HCurlFESpace_, HDivFESpace_);

   if (sbcs_->Size() > 0)
   {  
      /*
      PlasmaProfile::Type dpt = PlasmaProfile::GRADIENT;
      Vector dpp(7);
      dpp[0] = 424.0; dpp[1] = 0; dpp[2] = 0; dpp[3] = 0; dpp[4] = 7848.0; dpp[5] = 0; dpp[6] = 0;
      PlasmaProfile rhoCoef(dpt, dpp);
      phi_->ProjectCoefficient(rhoCoef, rhoCoef);
      */

      rectPot_ = new ParGridFunction(H1FESpace_);
      *rectPot_ = 0.0;
      sheath_pow_ = new ParGridFunction(H1FESpace_);
      *sheath_pow_ = 0.0;

      Bn_ = new ParGridFunction(L2FESpace_);
      *Bn_ = 0.0;

      ComplexCoefficientByAttr * sbc = (*sbcs_)[0];
      SheathBase * sb = dynamic_cast<SheathBase*>(sbc->real);
      sheathPowCoef_ = new SheathPower(*sb, *b_hat_, true);
      sheathPowCoef_->SetPotential(*phi_);

      for (int i=0; i<sbcs_->Size(); i++)
      {

         ComplexCoefficientByAttr * sbc = (*sbcs_)[i];
         SheathImpedance * z_r = dynamic_cast<SheathImpedance*>(sbc->real);
         SheathImpedance * z_i = dynamic_cast<SheathImpedance*>(sbc->imag);

         if (z_r)
         {
            z_r->SetPotential(*phi_);
            z_r->SetHiter(&H_iter_);
         }

         if (z_i)
         {
            z_i->SetPotential(*phi_);
            z_i->SetHiter(&H_iter_);
         }
      }

      grad_ = new ParDiscreteGradOperator(H1FESpace_, HCurlFESpace_);
   }
   // solNorm_ = e_->ComputeL2Error(const_cast<VectorCoefficient&>(erCoef_),
   //                               const_cast<VectorCoefficient&>(eiCoef_));

   rhs1_ = new ParComplexLinearForm(HCurlFESpace_, conv_);
   rhs0_ = new ParComplexLinearForm(H1FESpace_, conv_);
   // rhs_->AddDomainIntegrator(new VectorFEDomainLFIntegrator(*rhsrCoef_),
   //                        new VectorFEDomainLFIntegrator(*rhsiCoef_));
   if (nkbcs_ != NULL)
   {
      for (int i=0; i<nkbcs_->Size(); i++)
      {
         rhs1_->AddBoundaryIntegrator(new VectorFEBoundaryTangentLFIntegrator
                                      (*(*nkbcs_)[i]->real),
                                      new VectorFEBoundaryTangentLFIntegrator
                                      (*(*nkbcs_)[i]->imag),
                                      (*nkbcs_)[i]->attr_marker);

      }
   }

   rhs1_->real().Vector::operator=(0.0);
   rhs1_->imag().Vector::operator=(0.0);
   rhs0_->real().Vector::operator=(0.0);
   rhs0_->imag().Vector::operator=(0.0);
   /*
   if (vis_u_)
   {
      if (L2FESpace2p_ == NULL)
      {
         L2FESpace2p_ = new L2_ParFESpace(pmesh_,2*order-1,pmesh_->Dimension());
      }
      u_ = new ParGridFunction(L2FESpace2p_);
      uE_ = new ParGridFunction(L2FESpace2p_);
      uB_ = new ParGridFunction(L2FESpace2p_);

      HDivFESpace2p_ = new RT_ParFESpace(pmesh_,2*order,pmesh_->Dimension());
      S_ = new ParComplexGridFunction(HDivFESpace2p_);

      erCoef_.SetGridFunction(&e_->real());
      eiCoef_.SetGridFunction(&e_->imag());

      derCoef_.SetGridFunction(&e_->real());
      deiCoef_.SetGridFunction(&e_->imag());
   }
   */
   HDivFESpace2p_ = new RT_ParFESpace(pmesh_,2*order,pmesh_->Dimension());
   S_ = new ParComplexGridFunction(HDivFESpace2p_);

   erCoef_.SetGridFunction(&e_->real());
   eiCoef_.SetGridFunction(&e_->imag());

   hrCoef_.SetGridFunction(&h_->real());
   hiCoef_.SetGridFunction(&h_->imag());
   {
      StixCoefBase * s = dynamic_cast<StixCoefBase*>(epsInvReCoef_);

      if (s != NULL)
      {
         SReCoef_ = new StixSCoef(*s);
         SImCoef_ = new StixSCoef(*s);
         DReCoef_ = new StixDCoef(*s);
         DImCoef_ = new StixDCoef(*s);
         PReCoef_ = new StixPCoef(*s);
         PImCoef_ = new StixPCoef(*s);

         dynamic_cast<StixCoefBase*>(SImCoef_)->SetImaginaryPart();
         dynamic_cast<StixCoefBase*>(DImCoef_)->SetImaginaryPart();
         dynamic_cast<StixCoefBase*>(PImCoef_)->SetImaginaryPart();

         StixS_ = new ParComplexGridFunction(L2FESpace_);
         StixD_ = new ParComplexGridFunction(L2FESpace_);
         StixP_ = new ParComplexGridFunction(L2FESpace_);
      }
   }

   tic_toc.Stop();

   if ( myid_ == 0 && logging_ > 0 )
   {
      cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
   }
}

CPDSolverDH::~CPDSolverDH()
{
   // delete negMuInvkxkxCoef_;
   // delete negMuInvkCoef_;
   // delete negMuInvCoef_;
   if (nkbcs_)
   {
      for (int i=0; i<nkbcs_->Size(); i++)
      {
         delete (*nkbcs_)[i];
      }
   }

   delete negsinkx_;
   delete coskx_;
   delete sinkx_;
   // delete rhsrCoef_;
   // delete rhsiCoef_;
   delete jrCoef_;
   delete jiCoef_;
   // delete erCoef_;
   // delete eiCoef_;
   delete SReCoef_;
   delete SImCoef_;
   delete DReCoef_;
   delete DImCoef_;
   delete PReCoef_;
   delete PImCoef_;
   delete massCoef_;
   delete massReCoef_;
   delete massImCoef_;
   delete posMassCoef_;
   delete abcCoef_;
   if ( ownsEta_ ) { delete etaCoef_; }
   delete omegaCoef_;
   delete negOmegaCoef_;
   delete omega2Coef_;
   delete negOmega2Coef_;

   // delete DivFreeProj_;
   // delete SurfCur_;

   if (h_v_ != h_) { delete h_v_; }
   if (e_v_ != e_) { delete e_v_; }
   if (d_v_ != d_) { delete d_v_; }
   if (j_v_ != j_) { delete j_v_; }
   if (phi_v_ != phi_) {delete phi_v_;}
   delete e_b_;
   delete h_b_;
   delete e_perp_;
   delete e_plus_;
   delete e_min_;
   delete power_absorp_t_;
   for (int i=0; i<power_absorp_s_.Size(); i++)
   {
      delete power_absorp_s_[i];
   }
   delete b_hat_;
   // delete e_r_;
   // delete e_i_;
   delete h_;
   delete hr_;
   delete hi_;
   delete temp_;
   //delete ht_real_;
   //delete ht_imag_;
   delete e_;
   delete d_;
   delete j_;
   delete curlj_;
   // delete temp_;
   delete phi_;
   delete prev_phi_;
   // delete phi_tmp_;
   delete rectPot_;
   delete sheath_pow_;
   delete Bn_;
   // delete b_;
   // delete h_;
   // delete u_;
   // delete uE_;
   // delete uB_;
   delete StixS_;
   delete StixD_;
   delete StixP_;
   delete EpsPara_;
   // delete j_r_;
   // delete j_i_;
   // delete j_;
   // delete k_;
   // delete m_;
   // delete bd_;
   delete rhs1_;
   delete rhs0_;
   delete e_t_;
   // delete jd_r_;
   // delete jd_i_;
   delete grad_;
   delete curl_;
   delete kReCross_;
   delete kImCross_;

   delete a1_;
   delete nxD01_;
   // delete b1_;
   delete d21EpsInv_;
   // delete m2_;
   delete m3_;
   delete M3_;
   delete PHIr_;
   delete PHIi_;
   delete sheathPowCoef_;
   // delete m12EpsRe_;
   // delete m12EpsIm_;
   delete m1_;
   delete m21EpsInv_;
   delete m0_;
   // delete n20ZRe_;
   // delete n20ZIm_;
   delete nzD12_;
   // delete curlMuInvCurl_;
   // delete hCurlMass_;
   // delete hDivHCurlMuInv_;
   // delete weakCurlMuInv_;

   delete L2FESpace_;
   delete L2FESpace2p_;
   delete L2VFESpace_;
   delete H1FESpace_;
   delete HCurlFESpace_;
   delete HDivFESpace_;
   delete HDivFESpace2p_;

   map<string,socketstream*>::iterator mit;
   for (mit=socks_.begin(); mit!=socks_.end(); mit++)
   {
      delete mit->second;
   }
}

HYPRE_Int
CPDSolverDH::GetProblemSize()
{
   return 2 * HCurlFESpace_->GlobalTrueVSize();
}

void
CPDSolverDH::PrintSizes()
{
   HYPRE_Int size_h1 = H1FESpace_->GlobalTrueVSize();
   HYPRE_Int size_nd = HCurlFESpace_->GlobalTrueVSize();
   HYPRE_Int size_rt = HDivFESpace_->GlobalTrueVSize();
   if (myid_ == 0)
   {
      cout << "Number of H1      unknowns: " << size_h1 << endl;
      cout << "Number of H(Curl) unknowns: " << size_nd << endl;
      cout << "Number of H(Div)  unknowns: " << size_rt << endl;
   }
}

void
CPDSolverDH::Assemble()
{
   if ( myid_ == 0 && logging_ > 0 ) { cout << "Assembling ..." << endl; }

   if ( myid_ == 0 && logging_ > 0 )
   { cout << "  Curl(1/eps Curl) - omega^2 mu ..." << flush; }
   tic_toc.Clear();
   tic_toc.Start();

   // a0_->Assemble();
   // a0_->Finalize();

   a1_->Assemble(0);
   if (!pa_) { a1_->Finalize(0); }

   tic_toc.Stop();
   if ( myid_ == 0 && logging_ > 0 )
   {
      cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
   }
   // if ( myid_ == 0 && logging_ > 0 )
   // { cout << "  Curl(1/mu Curl) + omega^2 |epsilon| ..." << flush; }
   // tic_toc.Clear();
   // tic_toc.Start();

   // b1_->Assemble();
   // if (!pa_) { b1_->Finalize(); }

   // tic_toc.Stop();
   // if ( myid_ == 0 && logging_ > 0 )
   //  {
   //   cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
   // }
   if (nxD01_)
   {
      if ( myid_ == 0 && logging_ > 0 )
      { cout << "  n x Grad ..." << flush; }
      tic_toc.Clear();
      tic_toc.Start();

      nxD01_->Assemble();

      tic_toc.Stop();
      if ( myid_ == 0 && logging_ > 0 )
      {
         cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
      }
   }

   if ( myid_ == 0 && logging_ > 0 )
   { cout << "  Curl(1/eps) ..." << flush; }
   tic_toc.Clear();
   tic_toc.Start();

   d21EpsInv_->Assemble();
   if (!pa_) { d21EpsInv_->Finalize(); }

   tic_toc.Stop();
   if ( myid_ == 0 && logging_ > 0 )
   {
      cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
   }

   if ( myid_ == 0 && logging_ > 0 )
   { cout << "  H(Curl) mass matrix ..." << flush; }
   tic_toc.Clear();
   tic_toc.Start();

   // m2_->Assemble();
   // if (!pa_) { m2_->Finalize(); }
   m1_->Assemble();
   if (!pa_) { m1_->Finalize(); }

   tic_toc.Stop();
   if ( myid_ == 0 && logging_ > 0 )
   {
      cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
   }
   /*
   if ( myid_ == 0 && logging_ > 0 )
   { cout << "  (epsilon u, v), u in H(Curl), v in H(Div)..." << flush; }
   tic_toc.Clear();
   tic_toc.Start();

   // TODO: PA
   m12EpsRe_->Assemble();
   m12EpsRe_->Finalize();
   //if (!pa_) m12EpsRe_->Finalize();

   // TODO: PA
   m12EpsIm_->Assemble();
   m12EpsIm_->Finalize();
   //if (!pa_) m12EpsIm_->Finalize();
   */
   if ( myid_ == 0 && logging_ > 0 )
   { cout << "  (epsilon^{-1} u, v), u in H(Div), v in H(Curl)..." << flush; }
   tic_toc.Clear();
   tic_toc.Start();

   // TODO: PA
   m21EpsInv_->Assemble();
   m21EpsInv_->Finalize();
   //if (!pa_) m21EpsInv_->Finalize();

   if (m0_)
   {
      tic_toc.Stop();
      if ( myid_ == 0 && logging_ > 0 )
      {
         cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
      }
      if ( myid_ == 0 && logging_ > 0 )
      { cout << "  H1 mass matrix ..." << flush; }
      tic_toc.Clear();
      tic_toc.Start();

      // TODO: PA
      m0_->Assemble();
      m0_->Finalize();
      //if (!pa_) m0_->Finalize();

      tic_toc.Stop();
      if ( myid_ == 0 && logging_ > 0 )
      {
         cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
      }
      // if ( myid_ == 0 && logging_ > 0 )
      // { cout << "  (z n.u, v), u in H(Div), v in H1..." << flush; }
      // tic_toc.Clear();
      // tic_toc.Start();

      // n20ZRe_->Assemble();
      // n20ZRe_->Finalize();
      //if (!pa_) n20ZRe_->Finalize();

      // n20ZIm_->Assemble();
      // n20ZIm_->Finalize();
      //if (!pa_) n20ZIm_->Finalize();

      if ( myid_ == 0 && logging_ > 0 )
      { cout << "  (z n.Curl u, v), u in H(Curl), v in H1..." << flush; }
      tic_toc.Clear();
      tic_toc.Start();

      nzD12_->Assemble();
      nzD12_->Finalize();

      m3_->Assemble();
      m3_->Finalize();

      tic_toc.Stop();
      if ( myid_ == 0 && logging_ > 0 )
      {
         cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
      }
   }

   tic_toc.Stop();
   if ( myid_ == 0 && logging_ > 0 )
   {
      cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
   }


   if ( myid_ == 0 && logging_ > 0 )
   { cout << "  Source term..." << flush; }
   tic_toc.Clear();
   tic_toc.Start();

   // rhs1_->Assemble();

   if ( grad_ )
   {
      grad_->Assemble();
      grad_->Finalize();
   }
   curl_->Assemble();
   curl_->Finalize();

   if ( kReCross_ )
   {
      kReCross_->Assemble();
      kReCross_->Finalize();
   }
   if ( kImCross_ )
   {
      kImCross_->Assemble();
      kImCross_->Finalize();
   }
   /*
   curlMuInvCurl_->Assemble();
   curlMuInvCurl_->Finalize();
   hDivHCurlMuInv_->Assemble();
   hDivHCurlMuInv_->Finalize();
   hCurlMass_->Assemble();
   hCurlMass_->Finalize();
   if ( weakCurlMuInv_ )
   {
      weakCurlMuInv_->Assemble();
      weakCurlMuInv_->Finalize();
   }
   */
   tic_toc.Stop();

   if ( myid_ == 0 && logging_ > 0 )
   {
      cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
   }
}

void
CPDSolverDH::Update()
{
   if ( myid_ == 0 && logging_ > 0 ) { cout << "Updating ..." << endl; }

   tic_toc.Clear();
   tic_toc.Start();

   // Inform the spaces that the mesh has changed
   // Note: we don't need to interpolate any GridFunctions on the new mesh
   // so we pass 'false' to skip creation of any transformation matrices.
   // H1FESpace_->Update(false);
   if (L2FESpace_) { L2FESpace_->Update(); }
   if (L2FESpace2p_) { L2FESpace2p_->Update(false); }
   if (L2VFESpace_) { L2VFESpace_->Update(); }
   H1FESpace_->Update();
   HCurlFESpace_->Update();
   HDivFESpace_->Update();
   if (HDivFESpace2p_) { HDivFESpace2p_->Update(false); }
   /*
   if (dbcs_->Size() > 0)
   {
      HCurlFESpace_->GetEssentialTrueDofs(dbc_bdr_marker_, dbc_nd_tdofs_);
   }
   if (sbcs_->Size() > 0)
   {
      HCurlFESpace_->GetEssentialTrueDofs(sbc_bdr_marker_, sbc_nd_tdofs_);
   }
   */
   this->locateTrueDBCDofs(dbc_bdr_marker_,
                           dbc_nd_tdofs_);
   this->locateTrueSBCDofs(sbc_bdr_marker_, non_sbc_h1_tdofs_,
                           sbc_nd_tdofs_);

   blockTrueOffsets_[0] = 0;
   blockTrueOffsets_[1] = HCurlFESpace_->TrueVSize();
   blockTrueOffsets_[2] = HCurlFESpace_->TrueVSize();
   blockTrueOffsets_.PartialSum();

   // Inform the grid functions that the space has changed.
   h_->Update();
   hr_->Update();
   hi_->Update();
   temp_->Update();
   //ht_real_->Update();
   //ht_imag_->Update();
   e_->Update();
   d_->Update();
   j_->Update();
   curlj_->Update();
   phi_->Update();
   prev_phi_->Update();
   // temp_->Update();
   // if (u_) { u_->Update(); }
   // if (uE_) { uE_->Update(); }
   // if (uB_) { uB_->Update(); }
   if (S_) { S_->Update(); }
   if (e_t_) { e_t_->Update(); }
   if (e_b_) { e_b_->Update(); }
   if (h_b_) { h_b_->Update(); }
   if (e_perp_) { e_perp_->Update(); }
   if (e_plus_) { e_plus_->Update(); }
   if (e_min_) { e_min_->Update(); }
   if (power_absorp_t_) { power_absorp_t_->Update(); }
   for (int i=0; i<power_absorp_s_.Size(); i++)
   {
      power_absorp_s_[i]->Update();
   }
   if (h_v_) { h_v_->Update(); }
   if (e_v_) { e_v_->Update(); }
   if (d_v_) { d_v_->Update(); }
   if (j_v_) { j_v_->Update(); }
   if (phi_v_) { phi_v_->Update(); }
   if (rectPot_) { rectPot_ ->Update();}
   if (sheath_pow_){sheath_pow_->Update();}
   if (Bn_) { Bn_ ->Update();}
   if (b_hat_) { b_hat_->Update(); }
   if (StixS_) { StixS_->Update(); }
   if (StixD_) { StixD_->Update(); }
   if (StixP_) { StixP_->Update(); }
   // e_r_->Update();
   // e_i_->Update();
   // h_->Update();
   // b_->Update();
   // bd_->Update();
   rhs1_->Update();
   rhs0_->Update();
   // jd_i_->Update();
   // if ( jr_ ) { jr_->Update(); }
   // if ( j_  ) {  j_->Update(); }
   // if ( j_r_  ) {  j_r_->Update(); }
   // if ( j_i_  ) {  j_i_->Update(); }
   // if ( k_  ) {  k_->Update(); }
   // if ( m_  ) {  m_->Update(); }

   // Inform the bilinear forms that the space has changed.
   // a0_->Update();
   a1_->Update();
   if (nxD01_) { nxD01_->Update(); }
   // b1_->Update();
   d21EpsInv_->Update();
   // m2_->Update();
   // m12EpsRe_->Update();
   // m12EpsIm_->Update();
   m1_->Update();
   m21EpsInv_->Update();
   if (m0_)
   {
      m0_->Update();
      // n20ZRe_->Update();
      // n20ZIm_->Update();
      nzD12_->Update();
      m3_->Update();
      //PHIr_->Update();
      //PHIi_->Update();
   }
   // curlMuInvCurl_->Update();
   // hCurlMass_->Update();
   // hDivHCurlMuInv_->Update();
   // if ( weakCurlMuInv_ ) { weakCurlMuInv_->Update(); }

   // Inform the other objects that the space has changed.
   curl_->Update();
   if ( grad_ ) { grad_->Update(); }
   if ( kReCross_ ) { kReCross_->Update(); }
   if ( kImCross_ ) { kImCross_->Update(); }
   // if ( DivFreeProj_ ) { DivFreeProj_->Update(); }
   // if ( SurfCur_     ) { SurfCur_->Update(); }
   tic_toc.Stop();

   if ( myid_ == 0 && logging_ > 0 )
   {
      cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
   }
}

void
CPDSolverDH::Solve()
{
   if ( myid_ == 0 && logging_ > 0 ) { cout << "Running solver ... " << endl; }

   // Apply Neumann BCs (if present) or zero the RHS
   rhs1_->Assemble();

   // Set the current density
   j_->ProjectCoefficient(*jrCoef_, *jiCoef_);

   if (logging_ > 0)
   {
      Vector zeroVec(3); zeroVec = 0.0;
      VectorConstantCoefficient zeroVCoef(zeroVec);

      double nrmj = j_->ComputeL2Error(zeroVCoef, zeroVCoef);
      if (myid_ == 0) { cout << "norm of J: " << nrmj << endl; }
   }

   d21EpsInv_->Mult(*j_, *curlj_);
   *rhs1_ += *curlj_;

   /*
   *phi_ = 0.0;

   if (nxD01_)
   {
      nxD01_->real().AddMult(phi_->imag(), rhs1_->real(), -omega_);
      nxD01_->imag().AddMult(phi_->real(), rhs1_->imag(),  omega_);
   }
   */
   *h_ = 0.0;

   OperatorHandle A1;
   Vector H, RHS1;
   if (dbcs_->Size() > 0)
   {
      Array<int> attr_marker(pmesh_->bdr_attributes.Max());
      Array<int> ess_bdr_vdofs;
      for (int i = 0; i<dbcs_->Size(); i++)
      {
         attr_marker = 0;
         for (int j=0; j<(*dbcs_)[i]->attr.Size(); j++)
         {
            attr_marker[(*dbcs_)[i]->attr[j] - 1] = 1;
         }
         // Determine marker array in vDoF space
         HCurlFESpace_->GetEssentialVDofs(attr_marker, ess_bdr_vdofs);

         temp_->ProjectCoefficient(*(*dbcs_)[i]->real);
         for (int j=0; j<ess_bdr_vdofs.Size(); j++)
         {
            if (ess_bdr_vdofs[j]) { h_->real()[j] = (*temp_)[j]; }
         }

         temp_->ProjectCoefficient(*(*dbcs_)[i]->imag);
         for (int j=0; j<ess_bdr_vdofs.Size(); j++)
         {
            if (ess_bdr_vdofs[j]) { h_->imag()[j] = (*temp_)[j]; }
         }

      }

         // create temp GF (follow temp_ pargridfunction, 956) -> project real + imag dbcs values onto temp GF (ProjectCoefficient) -> 
         // over the whole volume -> get essential_VDOFS from dbcs_marker array 
         // -> copy onto H GF (follow EB formulation around line 1709)
      
      if (logging_ > 1)
      {
         Vector zeroVec(3); zeroVec = 0.0;
         VectorConstantCoefficient zeroVCoef(zeroVec);

         double nrmh = h_->ComputeL2Error(zeroVCoef, zeroVCoef);
         if (myid_ == 0) { cout << "norm of H (w DBC): " << nrmh << endl; }
      }
   }


   a1_->FormLinearSystem(dbc_nd_tdofs_, *h_, *rhs1_, A1, H, RHS1);

   tic_toc.Clear();
   tic_toc.Start();

   ComplexHypreParMatrix * A1Z = A1.As<ComplexHypreParMatrix>();
   HypreParMatrix * A1C = (sol_ != SolverType::ZMUMPS) ?
                          A1Z->GetSystemMatrix() : NULL;

   Solver * AInv = nullptr;

#ifdef MFEM_USE_SUPERLU
   SuperLURowLocMatrix * A_SuperLU = nullptr;
   if (sol_ == SolverType::SUPERLU)
   {
      if ( myid_ == 0 && logging_ > 0 )
      {
         cout << "SuperLU Solver Requested" << endl;
      }
      A_SuperLU = new SuperLURowLocMatrix(*A1C);
      AInv = new SuperLUSolver(MPI_COMM_WORLD);
      AInv->SetOperator(*A_SuperLU);
   }
#endif
#ifdef MFEM_USE_MUMPS
   if (sol_ == SolverType::DMUMPS)
   {
      if ( myid_ == 0 && logging_ > 0 )
      {
         cout << "MUMPS (Real) Solver Requested" << endl;
      }
      AInv = new MUMPSSolver(MPI_COMM_WORLD);
      AInv->SetOperator(*A1C);
   }
   if (sol_ == SolverType::ZMUMPS)
   {
      if ( myid_ == 0 && logging_ > 0 )
      {
         cout << "MUMPS (Complex) Solver Requested" << endl;
      }
      AInv = new ComplexMUMPSSolver;
      AInv->SetOperator(*A1);
   }
#endif
   if (!AInv) { MFEM_VERIFY(AInv, "Direct Solver pointer is null"); }

   if (sbcs_->Size() > 0)
   {
      OperatorHandle B, C, D;

      nxD01_->FormRectangularSystemMatrix(non_sbc_h1_tdofs_, dbc_nd_tdofs_, B);
      m0_->FormSystemMatrix(non_sbc_h1_tdofs_, D);

      {
         /*
           if (B.As<ComplexHypreParMatrix>()->hasRealPart())
           { B.As<ComplexHypreParMatrix>()->real().Print("nxD01_Re.mat"); }
           if (B.As<ComplexHypreParMatrix>()->hasImagPart())
           { B.As<ComplexHypreParMatrix>()->imag().Print("nxD01_Im.mat"); }
           if (D.As<ComplexHypreParMatrix>()->hasRealPart())
           { D.As<ComplexHypreParMatrix>()->real().Print("m0_Re.mat"); }
           if (D.As<ComplexHypreParMatrix>()->hasImagPart())
           { D.As<ComplexHypreParMatrix>()->imag().Print("m0_Im.mat"); }
          */
      }

      rhs0_->real() = 0.0;
      rhs0_->imag() = 0.0;

      Vector RHS0(2 * H1FESpace_->GetTrueVSize()); RHS0 = 0.0;
      Vector PHI(2 * H1FESpace_->GetTrueVSize()); PHI = 0.0;

      //int H_iter = 0;
      double phi_diff = std::numeric_limits<double>::max();
      GridFunctionCoefficient prevPhiReCoef(&prev_phi_->real());
      GridFunctionCoefficient prevPhiImCoef(&prev_phi_->imag());
      /*
      if (myid_ == 0) { cout << "Reading in previous solution" << endl; }
      for (int i=0;i<num_procs_;i++)
          {
              string filename = "PHI_np" + to_string(myid_)+ ".txt";
              ifstream indata;
              indata.open(filename);
              for (int j=0; j<PHI.Size(); j++)
              {
                  indata >> PHI[j];
              }
              indata.close();
          }
          phi_->Distribute(PHI);
      */
      while (H_iter_ < 3)
      {
         nzD12_->Update();
         nzD12_->Assemble();
         nzD12_->Finalize();
         nzD12_->FormRectangularSystemMatrix(dbc_nd_tdofs_,
                                             non_sbc_h1_tdofs_, C);
         {
            /*
            if (C.As<ComplexHypreParMatrix>()->hasRealPart())
            { C.As<ComplexHypreParMatrix>()->real().Print("nzD12_Re.mat"); }
            if (C.As<ComplexHypreParMatrix>()->hasImagPart())
            { C.As<ComplexHypreParMatrix>()->imag().Print("nzD12_Im.mat"); }
             */
         }

         SchurComplimentOperator schur(*AInv, &(*B), &(*C), *D);

         const Vector & RHS = schur.GetRHSVector(RHS1, RHS0);

         GMRESSolver gmres(MPI_COMM_WORLD);
         gmres.SetKDim(200);
         gmres.SetRelTol(1e-5);
         gmres.SetAbsTol(1e-5);
         gmres.SetMaxIter(5000);
         gmres.SetPrintLevel(1);
         gmres.SetOperator(schur);

         gmres.Mult(RHS, PHI);

         m0_->RecoverFEMSolution(PHI, *rhs0_, *phi_);

         schur.Solve(RHS1, PHI, H);

         double dr = phi_->real().ComputeL2Error(prevPhiReCoef);
         double di = phi_->imag().ComputeL2Error(prevPhiImCoef);
         phi_diff = sqrt(dr*dr + di*di);

         if (myid_ == 0) { cout << H_iter_ << '\t' << phi_diff << endl; }

         m3_->Update();

         prev_phi_->Vector::operator=((Vector&)(*phi_));

         H_iter_++;

         /*
         if ( phi_diff < 1e-5) {
             if (myid_ == 0) { cout << "Writing out solution" << endl; }
         for ( int i=0;i<num_procs_;i++)
          {
              ofstream ofs;
              string filename = "PHI_np" + to_string(myid_) + ".txt";
              ofs.open(filename);
              for (int j=0; j<PHI.Size(); j++)
              {
                  ofs << PHI[j] << '\n';
              }
              ofs.close();
          }
         }
         */
         if ( phi_diff < 1e-5) {break;}
         //if ( H_iter_ > 7) {break;}
      }
      if (myid_ == 0)
      {
         cout << " Outer H field calculation done in " << H_iter_
              << " iteration(s)." << endl;
      }
   }
   else
   {
      AInv->Mult(RHS1, H);

      *phi_ = 0.0;
   }
   delete AInv;
   delete A1C;
#ifdef MFEM_USE_SUPERLU
   if (sol_ == SolverType::SUPERLU) { delete A_SuperLU; }
#endif

   a1_->RecoverFEMSolution(H, *rhs1_, *h_);

   if (logging_ > 0)
   {
      Vector zeroVec(3); zeroVec = 0.0;
      VectorConstantCoefficient zeroVCoef(zeroVec);

      double nrmh = h_->ComputeL2Error(zeroVCoef, zeroVCoef);
      if (myid_ == 0) 
      { 
         cout << "norm of H: " << nrmh << endl; 
         cout << " Solver done in " << tic_toc.RealTime() << " seconds." << endl;
      }

      if (sbcs_->Size() > 0)
      {
         m3_->Assemble();
         m3_->Finalize();

         ConstantCoefficient zeroCoef(0.0);

         double phinorm = phi_->ComputeL2Error(zeroCoef, zeroCoef);
         if (myid_ == 0) { cout << "norm of Phi: " << phinorm << endl; }

         // Rebuilt on every solve (the H1 space changes under AMR)
         delete PHIr_; PHIr_ = phi_->real().ParallelProject();
         delete PHIi_; PHIi_ = phi_->imag().ParallelProject();
         delete M3_;   M3_   = m3_->ParallelAssemble();
         double sheath_diss = GetSheathDissipation();

         if (myid_ == 0) { cout << "Sheath Dissipation: " << sheath_diss << endl; }
      }
   }

   // Compute D from H and J:  D = (Curl(H) - J) / (-i omega)
   this->computeD(*h_, *j_, *d_);

   // Compute E from D: E = epsilon^{-1} D with BC given by -Grad(phi)
   this->computeE(*d_, *e_);

   this->ComputePowerAbsorption();

   if (myid_ == 0)
   {
      cout << " Solve done." << endl;
   }
}

void CPDSolverDH::collectBdrAttributes(const Array<AttributeArrays*> & aa,
                                       Array<int> & bdr_attr_marker)
{
   bdr_attr_marker.SetSize(pmesh_->bdr_attributes.Max());
   bdr_attr_marker = 0;
   //cout << "BOUNDARY" << endl;
   //pmesh_->bdr_attributes.Print(cout);
   if ( aa.Size() > 0 )
   {
      if ( aa.Size() == 1 && aa[0]->attr[0] == -1 )
      {
         bdr_attr_marker = 1;
      }
      else
      {
         for (int i=0; i<aa.Size(); i++)
         {
            for (int j=0; j<aa[i]->attr.Size(); j++)
            {
               bdr_attr_marker[aa[i]->attr[j]-1] = 1;
            }
         }
      }
   }
}

void CPDSolverDH::locateTrueDBCDofs(const Array<int> & dbc_bdr_marker,
                                    Array<int> & dbc_nd_tdofs)
{
   int mmax = dbc_bdr_marker.Max();
   int mmin = dbc_bdr_marker.Min();
   if (mmax != 0 || mmin != 0)
   {
      HCurlFESpace_->GetEssentialTrueDofs(dbc_bdr_marker, dbc_nd_tdofs);
   }
}

void CPDSolverDH::locateTrueSBCDofs(const Array<int> & sbc_bdr_marker,
                                    Array<int> & non_sbc_h1_tdofs,
                                    Array<int> & sbc_nd_tdofs)
{
   int mmax = sbc_bdr_marker.Max();
   int mmin = sbc_bdr_marker.Min();
   if (mmax != 0 || mmin != 0)
   {
      Array<int> sbc_h1_tdof;
      H1FESpace_->GetEssentialTrueDofs(sbc_bdr_marker, sbc_h1_tdof);

      Array<int> sbc_h1_tdof_marker;
      H1FESpace_->ListToMarker(sbc_h1_tdof, H1FESpace_->GetTrueVSize(),
                               sbc_h1_tdof_marker, 1);

      // Invert marker
      for (int i=0; i<sbc_h1_tdof_marker.Size(); i++)
      {
         sbc_h1_tdof_marker[i] = 1 - sbc_h1_tdof_marker[i];
      }

      H1FESpace_->MarkerToList(sbc_h1_tdof_marker, non_sbc_h1_tdofs);

      HCurlFESpace_->GetEssentialTrueDofs(sbc_bdr_marker, sbc_nd_tdofs);
   }
}

// Compute D from H and J:  D = (Curl(H) - J) / (-i omega)
void CPDSolverDH::computeD(const ParComplexGridFunction & h,
                           const ParComplexGridFunction & j,
                           ParComplexGridFunction & d)
{
   if (myid_ == 0)
   {
      cout << "Computing D as i (Curl(H) - J) / omega." << endl;
   }

   d.real().Set( 1.0 / omega_, j.imag());
   d.imag().Set(-1.0 / omega_, j.real());

   // D = Curl(H) / (-i omega) = i Curl(H) / omega
   curl_->AddMult(h.imag(), d.real(),-1.0 / omega_);
   curl_->AddMult(h.real(), d.imag(), 1.0 / omega_);

   if (kReCoef_ || kImCoef_)
   {
      // D = i k x H / (-i omega) = -k x H / omega
      kReCross_->AddMult(h.real(), d.real(), -1.0 / omega_);
      kReCross_->AddMult(h.imag(), d.imag(), -1.0 / omega_);

      kImCross_->AddMult(h.imag(), d.real(), -1.0 / omega_);
      kImCross_->AddMult(h.real(), d.imag(), -1.0 / omega_);
   }

   if (logging_ > 1)
   {
      Vector zeroVec(3); zeroVec = 0.0;
      VectorConstantCoefficient zeroVCoef(zeroVec);

      double nrmd = d.ComputeL2Error(zeroVCoef, zeroVCoef);
      if (myid_ == 0) { cout << "norm of D: " << nrmd << endl; }
   }
}

// Compute E from D: E = epsilon^{-1} D with BC given by -Grad(phi)
void CPDSolverDH::computeE(const ParComplexGridFunction & d,
                           ParComplexGridFunction & e)
{
   if (myid_ == 0)
   {
      cout << "Computing E as epsilon^{-1} D." << endl;
   }

   m21EpsInv_->Mult(d, *rhs1_);
   // print rhs1_ to check for NANS
   rhs1_->SyncAlias();

   if (sbcs_->Size() > 0)
   {
      grad_->Mult(phi_->real(), e.real());
      grad_->Mult(phi_->imag(), e.imag());
   }
   else
   {
      e = 0.0;
   }

   OperatorHandle M1;
   Vector E, RHS1;

   m1_->FormLinearSystem(sbc_nd_tdofs_, e, *rhs1_, M1, E, RHS1);

   /*
   bool minres = true;
   if (minres)
   {

     HypreDiagScale diag_r(M1.As<ComplexHypreParMatrix>()->real());
     Operator * diag_i = &diag_r;

     BlockDiagonalPreconditioner diag(blockTrueOffsets_);
     diag.SetDiagonalBlock(0, &diag_r);
     diag.SetDiagonalBlock(1, diag_i);
     diag.owns_blocks = 0;
     

     MINRESSolver minres(HCurlFESpace_->GetComm());
     minres.SetPreconditioner(diag);
     minres.SetOperator(*M1.Ptr());
     minres.SetRelTol(solOpts_.relTol);
     minres.SetMaxIter(solOpts_.maxIter);
     minres.SetPrintLevel(solOpts_.printLvl+1);

     minres.Mult(RHS1, E);
   }
   else
   {
     GMRESSolver gmres(MPI_COMM_WORLD);
     gmres.SetOperator(*M1.Ptr());
     gmres.SetKDim(solOpts_.kDim);
     gmres.SetRelTol(solOpts_.relTol);
     gmres.SetAbsTol(solOpts_.absTol);
     gmres.SetMaxIter(solOpts_.maxIter);
     gmres.SetPrintLevel(1);

     gmres.Mult(RHS1, E);
   }
   */

   tic_toc.Clear();
   tic_toc.Start();
   

#ifdef MFEM_USE_MUMPS
   {

      bool dmumps = true;
      if (dmumps)
      {
         if ( myid_ == 0 && logging_ > 0 )
         {
            cout << "MUMPS Solver for E" << endl;
         }

         ComplexHypreParMatrix * M1Z = M1.As<ComplexHypreParMatrix>();
         HypreParMatrix * M1C = M1Z->GetSystemMatrix();
         MUMPSSolver MInv(MPI_COMM_WORLD);
         //MInv.SetReorderingStrategy(MUMPSSolver::PARMETIS);
         MInv.SetOperator(*M1C);
         MInv.Mult(RHS1, E);
         delete M1C;
      }
      else
      {
         if ( myid_ == 0 && logging_ > 0 )
         {
            cout << "ComplexMUMPS Solver for E" << endl;
         }

         ComplexMUMPSSolver MInv;
         MInv.SetOperator(*M1);
         MInv.Mult(RHS1, E);
      }
   }
#else
#ifdef MFEM_USE_SUPERLU
   {
      if ( myid_ == 0 && logging_ > 0 )
      {
         cout << "SuperLU Solver for E" << endl;
      }

      ComplexHypreParMatrix * M1Z = M1.As<ComplexHypreParMatrix>();
      HypreParMatrix * M1C = M1Z->GetSystemMatrix();
      SuperLURowLocMatrix M_SuperLU(*M1C);
      SuperLUSolver MInv(MPI_COMM_WORLD);
      MInv.SetOperator(M_SuperLU);
      MInv.Mult(RHS1, E);

      delete M1C;
   }
#endif
#endif

   m1_->RecoverFEMSolution(E, *rhs1_, e);

   if (logging_ > 0)
   {
      Vector zeroVec(3); zeroVec = 0.0;
      VectorConstantCoefficient zeroVCoef(zeroVec);

      double nrme = e.ComputeL2Error(zeroVCoef, zeroVCoef);

      if (myid_ == 0) 
      { 
         cout << "norm of E: " << nrme << endl; 
         //cout << "Global Dissipation: " << global_diss << endl; 
      }

      tic_toc.Stop();

      if ( myid_ == 0 && logging_ > 0 )
      {
         cout << " done in " << tic_toc.RealTime() << " seconds." << endl;
      }
   }
}

double
CPDSolverDH::GetEFieldError(const VectorCoefficient & EReCoef,
                            const VectorCoefficient & EImCoef) const
{
   ParComplexGridFunction z(e_->ParFESpace());
   z = 0.0;

   double solNorm = z.ComputeL2Error(const_cast<VectorCoefficient&>(EReCoef),
                                     const_cast<VectorCoefficient&>(EImCoef));


   double solErr = e_->ComputeL2Error(const_cast<VectorCoefficient&>(EReCoef),
                                      const_cast<VectorCoefficient&>(EImCoef));

   return (solNorm > 0.0) ? solErr / solNorm : solErr;
}

double
CPDSolverDH::GetHFieldError(const VectorCoefficient & HReCoef,
                            const VectorCoefficient & HImCoef) const
{
   ParComplexGridFunction z(h_->ParFESpace());
   z = 0.0;

   double solNorm = z.ComputeL2Error(const_cast<VectorCoefficient&>(HReCoef),
                                     const_cast<VectorCoefficient&>(HImCoef));


   double solErr = h_->ComputeL2Error(const_cast<VectorCoefficient&>(HReCoef),
                                      const_cast<VectorCoefficient&>(HImCoef));

   return (solNorm > 0.0) ? solErr / solNorm : solErr;
}

void
CPDSolverDH::GetErrorEstimates(Vector & errors)
{
   if ( myid_ == 0 && logging_ > 0 )
   { cout << "Estimating Error ... " << flush; }

   // Space for the discontinuous (original) flux
   CurlCurlIntegrator flux_integrator(muInvReCoef_);
   RT_FECollection flux_fec(order_-1, pmesh_->SpaceDimension());
   ParFiniteElementSpace flux_fes(pmesh_, &flux_fec);

   // Space for the smoothed (conforming) flux
   double norm_p = 1;
   ND_FECollection smooth_flux_fec(order_, pmesh_->Dimension());
   ParFiniteElementSpace smooth_flux_fes(pmesh_, &smooth_flux_fec);

   Vector err_i(errors.Size());

   L2ZZErrorEstimator(flux_integrator, e_->real(),
                      smooth_flux_fes, flux_fes, errors, norm_p);
   L2ZZErrorEstimator(flux_integrator, e_->imag(),
                      smooth_flux_fes, flux_fes, err_i, norm_p);

   errors += err_i;

   if ( myid_ == 0 && logging_ > 0 ) { cout << "done." << endl; }
}

double CPDSolverDH::GetVolume() const
{
   double global_volume = 0.0;
   double local_volume = 0.0;
   MPI_Comm comm = pmesh_->GetComm();

   for (int j=0; j<pmesh_->GetNE(); j++)
   {
      local_volume += pmesh_->GetElementVolume(j);
   }
   MPI_Allreduce(&local_volume, &global_volume, 1, MPITypeMap<double>::mpi_type, MPI_SUM,
                    comm);

   return global_volume;
}

double
CPDSolverDH::GetAbsorbedPower(MatrixCoefficient & sigr,
                              MatrixCoefficient & sigi,
                              const Array<int> * attr_marker) const
{
   VectorGridFunctionCoefficient Er(&e_->real());
   VectorGridFunctionCoefficient Ei(&e_->imag());

   SusceptPowerDensityCoef p(Er, Ei, sigr, sigi);

   return IntegrateScalarCoefficient(*pmesh_, p, order_, attr_marker);
}

double
CPDSolverDH::GetSpeciesDissipation(int species) const
{
   for (int i=0; i<speciesId_.Size(); i++)
   {
      if (speciesId_[i] == species) { return pabs_species_[i]; }
   }
   return 0.0;
}

double
CPDSolverDH::GetCoreDissipation() const
{
   return GetAbsorbedPower(*susceptReCoef_, *susceptImCoef_,
                           &core_attr_marker_);
}

double
CPDSolverDH::GetSOLDissipation() const
{
   return GetAbsorbedPower(*susceptReCoef_, *susceptImCoef_,
                           &sol_attr_marker_);
}

double
CPDSolverDH::GetSheathDissipation() const
{
   if (M3_ == NULL || PHIr_ == NULL || PHIi_ == NULL) { return 0.0; }

   // 1/2 (phi_r . M3 phi_r + phi_i . M3 phi_i), work vectors sized from M3_
   Vector tmp(M3_->Height());
   double diss = 0.0;

   M3_->Mult(*PHIr_, tmp);
   diss += InnerProduct(pmesh_->GetComm(), *PHIr_, tmp);

   M3_->Mult(*PHIi_, tmp);
   diss += InnerProduct(pmesh_->GetComm(), *PHIi_, tmp);

   return 0.5 * diss;
}

std::string
CPDSolverDH::speciesName(int species) const
{
   if (species == 0) { return "Electrons"; }

   std::ostringstream oss;
   oss << "Ion " << species;

   StixCoefBase * sb = dynamic_cast<StixCoefBase*>(susceptReCoef_);
   if (sb != NULL && species < sb->GetCharges().Size())
   {
      oss << " (q = " << sb->GetCharges()[species]
          << ", m = " << sb->GetMasses()[species] << " amu)";
   }
   return oss.str();
}

void
CPDSolverDH::ComputePowerAbsorption()
{
   if ( myid_ == 0 && logging_ > 0 )
   {
      cout << "Computing absorbed power ..." << endl;
   }

   // Total: from the full susceptibility tensor
   pabs_total_ = GetAbsorbedPower(*susceptReCoef_, *susceptImCoef_);

   // Breakdown by species
   double pabs_sum = 0.0;
   for (int i=0; i<susceptReSpecies_.Size(); i++)
   {
      pabs_species_[i] = GetAbsorbedPower(*susceptReSpecies_[i],
                                          *susceptImSpecies_[i]);
      pabs_sum += pabs_species_[i];
   }

   if (myid_ == 0)
   {
      const bool scaled = (power_scale_ != 1.0);

      std::ios_base::fmtflags f(cout.flags());
      std::streamsize prec = cout.precision();

      cout << endl;
      cout << "---------------- Absorbed RF power ----------------" << endl;
      cout << std::scientific << std::setprecision(6);
      cout << " Total absorbed power      : " << pabs_total_
           << " W (computational domain)" << endl;
      if (scaled)
      {
         cout << " Total absorbed power      : " << pabs_total_ * power_scale_
              << " " << power_scale_label_ << endl;
      }

      for (int i=0; i<susceptReSpecies_.Size(); i++)
      {
         double frac = (pabs_total_ != 0.0) ?
                       100.0 * pabs_species_[i] / pabs_total_ : 0.0;
         cout << "   " << std::left << std::setw(34)
              << speciesName(speciesId_[i]) << std::right << ": "
              << pabs_species_[i] << " W  (" << std::fixed
              << std::setprecision(2) << frac << " %)"
              << std::scientific << std::setprecision(6);
         if (scaled)
         {
            cout << "  -> " << pabs_species_[i] * power_scale_
                 << " " << power_scale_label_;
         }
         cout << endl;
      }

      if (susceptReSpecies_.Size() > 0)
      {
         cout << " Sum over species          : " << pabs_sum << " W" << endl;

         double rel_diff = (pabs_total_ != 0.0) ?
                           fabs(pabs_sum - pabs_total_) / fabs(pabs_total_) : 0.0;
         cout << " |sum - total| / |total|   : " << rel_diff << endl;
         if (rel_diff > 1e-6)
         {
            cout << " WARNING: species powers do not add up to the total "
                 << "(is a species missing from the breakdown?)" << endl;
         }
      }
      if (pabs_total_ < 0.0)
      {
         cout << " WARNING: negative total absorbed power "
              << "(check sign conventions / active regions)." << endl;
      }
      cout << "---------------------------------------------------" << endl;
      cout << endl;

      cout.flags(f);
      cout.precision(prec);
   }
}

void
CPDSolverDH::RegisterVisItFields(VisItDataCollection & visit_dc)
{
   visit_dc_ = &visit_dc;

   visit_dc.RegisterField("Re_H", &h_->real());
   visit_dc.RegisterField("Im_H", &h_->imag());

   //visit_dc.RegisterField("Re_Ht", ht_real_);
   //visit_dc.RegisterField("Im_Ht", ht_imag_);

   visit_dc.RegisterField("Re_E", &e_->real());
   visit_dc.RegisterField("Im_E", &e_->imag());

   visit_dc.RegisterField("Re_D", &d_->real());
   visit_dc.RegisterField("Im_D", &d_->imag());

   if (sbcs_->Size() > 0)
   {
      visit_dc.RegisterField("Re_Phi", &phi_->real());
      visit_dc.RegisterField("Im_Phi", &phi_->imag());
      visit_dc.RegisterField("Sheath_Power", sheath_pow_);
   }

   if ( rectPot_ )
   {
      visit_dc.RegisterField("Rec_Phi", rectPot_);
   }

   /*
   if ( Bn_ )
   {
      visit_dc.RegisterField("Bn", Bn_);
   }
   */

   if ( BCoef_)
   {
      visit_dc.RegisterField("B_hat", b_hat_);
      visit_dc.RegisterField("Re_EB", &e_b_->real());
      visit_dc.RegisterField("Im_EB", &e_b_->imag());
      visit_dc.RegisterField("Re_EPerp", &e_perp_->real());
      visit_dc.RegisterField("Im_EPerp", &e_perp_->imag());
      visit_dc.RegisterField("Re_Emin", &e_min_->real());
      visit_dc.RegisterField("Im_Emin", &e_min_->imag());
      visit_dc.RegisterField("Re_Eplus", &e_plus_->real());
      visit_dc.RegisterField("Im_Eplus", &e_plus_->imag());
      visit_dc.RegisterField("Re_HB", &h_b_->real());
      visit_dc.RegisterField("Im_HB", &h_b_->imag());
      // visit_dc.RegisterField("Re_EpsPara", &EpsPara_->real());
      // visit_dc.RegisterField("Im_EpsPara", &EpsPara_->imag());
   }
   // Absorbed power density maps [W/m^3]
   visit_dc.RegisterField("Power_Absorp", power_absorp_t_);
   for (int i=0; i<power_absorp_s_.Size(); i++)
   {
      std::ostringstream name;
      if (speciesId_[i] == 0) { name << "Power_Absorp_E"; }
      else                    { name << "Power_Absorp_I" << speciesId_[i]; }
      visit_dc.RegisterField(name.str(), power_absorp_s_[i]);
   }

   // visit_dc.RegisterField("Er", e_r_);
   // visit_dc.RegisterField("Ei", e_i_);
   // visit_dc.RegisterField("B", b_);
   // visit_dc.RegisterField("H", h_);
   if ( j_ )
   {
      visit_dc.RegisterField("Re_J", &j_->real());
      visit_dc.RegisterField("Im_J", &j_->imag());
   }
   visit_dc.RegisterField("Re_S", &S_->real());
   visit_dc.RegisterField("Im_S", &S_->imag());
   /*
   if ( u_ )
   {
      visit_dc.RegisterField("U", u_);
      visit_dc.RegisterField("U_E", uE_);
      visit_dc.RegisterField("U_B", uB_);
      visit_dc.RegisterField("Re_S", &S_->real());
      visit_dc.RegisterField("Im_S", &S_->imag());
      // visit_dc.RegisterField("Im(u)", &u_->imag());
   }
    */
   if ( StixS_ )
   {
      visit_dc.RegisterField("Re_StixS", &StixS_->real());
      visit_dc.RegisterField("Im_StixS", &StixS_->imag());
      visit_dc.RegisterField("Re_StixD", &StixD_->real());
      visit_dc.RegisterField("Im_StixD", &StixD_->imag());
      visit_dc.RegisterField("Re_StixP", &StixP_->real());
      visit_dc.RegisterField("Im_StixP", &StixP_->imag());
   }

   // if ( j_r_ ) { visit_dc.RegisterField("Jr", j_r_); }
   // if ( j_i_ ) { visit_dc.RegisterField("Ji", j_i_); }
   // if ( k_ ) { visit_dc.RegisterField("K", k_); }
   // if ( m_ ) { visit_dc.RegisterField("M", m_); }
   // if ( SurfCur_ ) { visit_dc.RegisterField("Psi", SurfCur_->GetPsi()); }
}

void
CPDSolverDH::WriteVisItFields(int it)
{
   if ( visit_dc_ )
   {
      if (myid_ == 0) { cout << "Writing VisIt files ..." << flush; }

      //Array<int> bdr_marker;
      //bdr_marker.SetSize(pmesh_->bdr_attributes.Max());
      //bdr_marker = 1;

      //VectorGridFunctionCoefficient h_r(&h_->real());
      //if (myid_ == 0){ cout << "SIZE.... " << sbc_bdr_marker_.Size() << endl; }
      //if (myid_ == 0){ sbc_bdr_marker_.Print(cout); }

      //MPI_Barrier(MPI_COMM_WORLD);
      //HTangential HtReCoef(h_->real());

      //ht_real_->ProjectBdrCoefficient(HtReCoef, sbc_bdr_marker_);
      //ht_real_->ProjectBdrCoefficientTangent(h_r, sbc_bdr_marker_);

      //VectorGridFunctionCoefficient h_i(&h_->imag());

      //HTangential HtImCoef(h_->imag());
      //ht_imag_->ProjectBdrCoefficient(HtImCoef, sbc_bdr_marker_);
      //ht_imag_->ProjectBdrCoefficientTangent(h_i,sbc_bdr_marker_);

      /*
      if ( j_ )
      {
         j_->ProjectCoefficient(*jrCoef_, *jiCoef_);
      }
      */
      /*
      if ( u_ )
      {
         u_->ProjectCoefficient(uCoef_);
         uE_->ProjectCoefficient(uECoef_);
         uB_->ProjectCoefficient(uBCoef_);
         S_->ProjectCoefficient(SrCoef_, SiCoef_);
      }
      */

      S_->ProjectCoefficient(SrCoef_, SiCoef_);
      if ( StixS_ )
      {
         StixS_->ProjectCoefficient(*SReCoef_, *SImCoef_);
         StixD_->ProjectCoefficient(*DReCoef_, *DImCoef_);
         StixP_->ProjectCoefficient(*PReCoef_, *PImCoef_);
      }

      if ( rectPot_ )
      {
         ComplexCoefficientByAttr * sbc = (*sbcs_)[0];
         SheathBase * sb = dynamic_cast<SheathBase*>(sbc->real);

         if (sb != NULL)
         {
            RectifiedSheathPotential rectPotCoef(*sb, true);
            rectPot_->ProjectCoefficient(rectPotCoef);

            //SheathPower sheathPowCoef(*sb, *b_hat_, true);
            sheath_pow_->ProjectCoefficient(*sheathPowCoef_);

            /*
            if ( Bn_ && BCoef_ )
            {
               //if (myid_ == 0){ cout << "SIZE.... " << sbc_bdr_marker_.Size() << endl; }
               //if (myid_ == 0){ sbc_bdr_marker_.Print(cout); }
               b_hat_->ProjectCoefficient(*BCoef_);
               BFieldAngle BnCoef(*sb, *b_hat_,  true);
               //Bn_->ProjectBdrCoefficientNormal(*BCoef_, sbc_bdr_marker_);
               //Bn_->ProjectBdrCoefficient(BnCoef, sbc_bdr_marker_);
               Bn_->ProjectCoefficient(BnCoef);
            }
            */
         }
      }

      if ( BCoef_)
      {
         b_hat_->ProjectCoefficient(*BCoef_);

         VectorGridFunctionCoefficient e_r(&e_->real());
         VectorGridFunctionCoefficient e_i(&e_->imag());
         InnerProductCoefficient ebrCoef(e_r, *BCoef_);
         InnerProductCoefficient ebiCoef(e_i, *BCoef_);

         e_b_->ProjectCoefficient(ebrCoef, ebiCoef);

         VectorGridFunctionCoefficient h_r(&h_->real());
         VectorGridFunctionCoefficient h_i(&h_->imag());
         InnerProductCoefficient hbrCoef(h_r, *BCoef_);
         InnerProductCoefficient hbiCoef(h_i, *BCoef_);

         h_b_->ProjectCoefficient(hbrCoef, hbiCoef);

         IdentityMatrixCoefficient identityM(3);
         OuterProductCoefficient bb(*BCoef_, *BCoef_);
         MatrixSumCoefficient Ibb(identityM, bb, 1.0, -1.0);
         MatrixVectorProductCoefficient eperp_rCoef(Ibb, e_r);
         MatrixVectorProductCoefficient eperp_iCoef(Ibb, e_i);

         e_perp_ ->ProjectCoefficient(eperp_rCoef, eperp_iCoef);

         // Finding E+ and E-
         //bool cyl = true;
         //PlasmaProfile::CoordSystem coord_sys = cyl ? PlasmaProfile::POLOIDAL : PlasmaProfile::CARTESIAN_3D;
         StixFrame xStix(*b_hat_,true);
         StixFrame yStix(*b_hat_,false);

         InnerProductCoefficient ReExStix(xStix, e_r);
         InnerProductCoefficient ReEyStix(yStix, e_r);
         InnerProductCoefficient ImExStix(xStix, e_i);
         InnerProductCoefficient ImEyStix(yStix, e_i);

         // exp(-i omega t), right-handed (x, y, b) Stix frame:
         //   E_+ = (Ex + i Ey)/sqrt(2)  left-hand,  ion resonant (L)
         //   E_- = (Ex - i Ey)/sqrt(2)  right-hand, electron resonant (R)
         // (the 1/sqrt(2) is inside StixFrame). With E = Er + i Ei:
         //   Re E_+ = Re Ex - Im Ey,   Im E_+ = Im Ex + Re Ey
         //   Re E_- = Re Ex + Im Ey,   Im E_- = Im Ex - Re Ey
         SumCoefficient eplus_r(ReExStix,ImEyStix,1.0,-1.0);
         SumCoefficient eplus_i(ImExStix,ReEyStix);
         SumCoefficient emin_r(ReExStix,ImEyStix);
         SumCoefficient emin_i(ImExStix,ReEyStix,1.0,-1.0);

         e_plus_->ProjectCoefficient(eplus_r,eplus_i);
         e_min_->ProjectCoefficient(emin_r,emin_i);

         /*
              MatrixVectorProductCoefficient ReEpsB(*epsReCoef_, *BCoef_);
              MatrixVectorProductCoefficient ImEpsB(*epsImCoef_, *BCoef_);
              InnerProductCoefficient ReEpsParaCoef(*BCoef_, ReEpsB);
              InnerProductCoefficient ImEpsParaCoef(*BCoef_, ImEpsB);

              EpsPara_->ProjectCoefficient(ReEpsParaCoef, ImEpsParaCoef);
              *EpsPara_ *= 1.0 / epsilon0_;
         */
      }

      // Absorbed power density maps
      {
         VectorGridFunctionCoefficient e_r(&e_->real());
         VectorGridFunctionCoefficient e_i(&e_->imag());

         SusceptPowerDensityCoef pTot(e_r, e_i,
                                      *susceptReCoef_, *susceptImCoef_);
         power_absorp_t_->ProjectCoefficient(pTot);

         for (int i=0; i<power_absorp_s_.Size(); i++)
         {
            SusceptPowerDensityCoef pS(e_r, e_i,
                                       *susceptReSpecies_[i],
                                       *susceptImSpecies_[i]);
            power_absorp_s_[i]->ProjectCoefficient(pS);
         }
      }


      //ComplexCoefficientByAttr & sbc = (*sbcs_)[0];
      //SheathBase * sb = dynamic_cast<SheathBase*>(sbc.real);

      /*
      if (sb != NULL)
      {
        RectifiedSheathPotential rectPotCoefR(*sb, true);
        RectifiedSheathPotential rectPotCoefI(*sb, false);

        rectPot_->ProjectCoefficient(rectPotCoefR, rectPotCoefI);
       }
       */

      HYPRE_Int prob_size = this->GetProblemSize();
      visit_dc_->SetCycle(it);
      visit_dc_->SetTime(prob_size);
      visit_dc_->Save();

      if (myid_ == 0) { cout << " done." << endl; }
   }
}

void
CPDSolverDH::InitializeGLVis()
{
   if ( myid_ == 0 ) { cout << "Opening GLVis sockets." << endl; }

   socks_["Hr"] = new socketstream;
   socks_["Hr"]->precision(8);

   socks_["Hi"] = new socketstream;
   socks_["Hi"]->precision(8);

   socks_["Er"] = new socketstream;
   socks_["Er"]->precision(8);

   socks_["Ei"] = new socketstream;
   socks_["Ei"]->precision(8);
   /*
   socks_["Dr"] = new socketstream;
   socks_["Dr"]->precision(8);

   socks_["Di"] = new socketstream;
   socks_["Di"]->precision(8);
   */
   /*
   if (sbcs_->Size() > 0)
   {
      socks_["Phir"] = new socketstream;
      socks_["Phir"]->precision(8);

      socks_["Phii"] = new socketstream;
      socks_["Phii"]->precision(8);

      socks_["RecPhi"] = new socketstream;
      socks_["RecPhi"]->precision(8);
   }

   if (BCoef_)
   {
      socks_["EBr"] = new socketstream;
      socks_["EBr"]->precision(8);

      socks_["EBi"] = new socketstream;
      socks_["EBi"]->precision(8);
   }
   */
   // socks_["B"] = new socketstream;
   // socks_["B"]->precision(8);

   // socks_["H"] = new socketstream;
   // socks_["H"]->precision(8);

   /*
   if ( j_ )
   {
      socks_["Jr"] = new socketstream;
      socks_["Jr"]->precision(8);

      socks_["Ji"] = new socketstream;
      socks_["Ji"]->precision(8);
   }
   */
   /*
   if ( u_ )
   {
      socks_["U"] = new socketstream;
      socks_["U"]->precision(8);

      socks_["U_E"] = new socketstream;
      socks_["U_E"]->precision(8);

      socks_["U_B"] = new socketstream;
      socks_["U_B"]->precision(8);

      socks_["Sr"] = new socketstream;
      socks_["Sr"]->precision(8);

      socks_["Si"] = new socketstream;
      socks_["Si"]->precision(8);
   }
   */
   /*
   if ( k_ )
   {
      socks_["K"] = new socketstream;
      socks_["K"]->precision(8);
      socks_["Psi"] = new socketstream;
      socks_["Psi"]->precision(8);
   }
   if ( m_ )
   {
      socks_["M"] = new socketstream;
      socks_["M"]->precision(8);
   }
   */
   if ( myid_ == 0 ) { cout << "GLVis sockets open." << endl; }
}

void
CPDSolverDH::DisplayToGLVis()
{
   if (myid_ == 0) { cout << "Sending data to GLVis ..." << flush; }

   char vishost[] = "localhost";
   int  visport   = 19916;

   int Wx = 0, Wy = 0; // window position
   int Ww = 350, Wh = 350; // window size
   int offx = Ww+10, offy = Wh+45; // window offsets

   if (kReCoef_ || kImCoef_)
   {
      VectorGridFunctionCoefficient h_r(&h_->real());
      VectorGridFunctionCoefficient h_i(&h_->imag());
      VectorSumCoefficient hrCoef(h_r, h_i, *coskx_, *negsinkx_);
      VectorSumCoefficient hiCoef(h_i, h_r, *coskx_, *sinkx_);

      h_v_->ProjectCoefficient(hrCoef, hiCoef);

      VectorGridFunctionCoefficient e_r(&e_->real());
      VectorGridFunctionCoefficient e_i(&e_->imag());
      VectorSumCoefficient erCoef(e_r, e_i, *coskx_, *negsinkx_);
      VectorSumCoefficient eiCoef(e_i, e_r, *coskx_, *sinkx_);

      e_v_->ProjectCoefficient(erCoef, eiCoef);

      VectorGridFunctionCoefficient d_r(&d_->real());
      VectorGridFunctionCoefficient d_i(&d_->imag());
      VectorSumCoefficient drCoef(d_r, d_i, *coskx_, *negsinkx_);
      VectorSumCoefficient diCoef(d_i, d_r, *coskx_, *sinkx_);

      d_v_->ProjectCoefficient(drCoef, diCoef);

      if (sbcs_->Size() > 0)
      {
         GridFunctionCoefficient phi_r(&phi_->real());
         GridFunctionCoefficient phi_i(&phi_->imag());
         ProductCoefficient cosphi_r(phi_r, *coskx_);
         ProductCoefficient cosphi_i(phi_i, *coskx_);
         ProductCoefficient sinphi_r(phi_r, *sinkx_);
         ProductCoefficient negsinphi_i(phi_i, *negsinkx_);
         SumCoefficient phirCoef(cosphi_r, negsinphi_i);
         SumCoefficient phiiCoef(cosphi_i, sinphi_r);

         phi_v_->ProjectCoefficient(phirCoef, phiiCoef);
      }
   }
   else
   {
      h_v_ = h_;
      e_v_ = e_;
      d_v_ = d_;
      phi_v_ = phi_;
   }

   ostringstream hr_keys, hi_keys;
   hr_keys << "aaAcPPPP";
   hi_keys << "aaAcPPPP";

   VisualizeField(*socks_["Hr"], vishost, visport,
                  h_v_->real(), "Magnetic Field, Re(H)", Wx, Wy, Ww, Wh,
                  hr_keys.str().c_str());
   Wx += offx;

   VisualizeField(*socks_["Hi"], vishost, visport,
                  h_v_->imag(), "Magnetic Field, Im(H)", Wx, Wy, Ww, Wh,
                  hr_keys.str().c_str());

   Wx += offx;

   ostringstream er_keys, ei_keys;
   er_keys << "aaAcppppp";
   ei_keys << "aaAcppppp";

   VisualizeField(*socks_["Er"], vishost, visport,
                  e_v_->real(), "Electric Field, Re(E)", Wx, Wy, Ww, Wh,
                  er_keys.str().c_str());
   Wx += offx;

   VisualizeField(*socks_["Ei"], vishost, visport,
                  e_v_->imag(), "Electric Field, Im(E)", Wx, Wy, Ww, Wh,
                  ei_keys.str().c_str());

   /*
   Wx += offx;
   VisualizeField(*socks_["Dr"], vishost, visport,
                 d_v_->real(), "Electric Flux, Re(D)", Wx, Wy, Ww, Wh);
   Wx += offx;

   VisualizeField(*socks_["Di"], vishost, visport,
                 d_v_->imag(), "Electric Flux, Im(D)", Wx, Wy, Ww, Wh);
    */
   /*
   if (sbcs_->Size() > 0)
   {
      ostringstream pr_keys, pi_keys;
      pr_keys << "aaAc";
      pi_keys << "aaAc";

      Wx += offx;
      VisualizeField(*socks_["Phir"], vishost, visport,
                     phi_v_->real(), "Sheath Potential, Re(Phi)",
                     Wx, Wy, Ww, Wh, pr_keys.str().c_str());
      Wx += offx;

      VisualizeField(*socks_["Phii"], vishost, visport,
                     phi_v_->imag(), "Sheath Potential, Im(Phi)",
                     Wx, Wy, Ww, Wh, pi_keys.str().c_str());

      /*

      Wx += offx;
      VisualizeField(*socks_["RecPhi"], vishost, visport,
                    rectPot_->real(), "Rectified Potential, RecPhi", Wx, Wy, Ww, Wh);
       

   }
   */
   /*
   if (BCoef_)
   {
      VectorGridFunctionCoefficient e_r(&e_v_->real());
      VectorGridFunctionCoefficient e_i(&e_v_->imag());
      InnerProductCoefficient ebrCoef(e_r, *BCoef_);
      InnerProductCoefficient ebiCoef(e_i, *BCoef_);

      e_b_->ProjectCoefficient(ebrCoef, ebiCoef);

      ostringstream ebr_keys, ebi_keys;
      ebr_keys << "aaAc";
      ebi_keys << "aaAc";

      VisualizeField(*socks_["EBr"], vishost, visport,
                     e_b_->real(), "Parallel Electric Field, Re(E.B)",
                     Wx, Wy, Ww, Wh, ebr_keys.str().c_str());
      Wx += offx;

      VisualizeField(*socks_["EBi"], vishost, visport,
                     e_b_->imag(), "Parallel Electric Field, Im(E.B)",
                     Wx, Wy, Ww, Wh, ebi_keys.str().c_str());
      Wx += offx;
   }
   */
   /*
   Wx += offx;
   VisualizeField(*socks_["B"], vishost, visport,
                  *b_, "Magnetic Flux Density (B)", Wx, Wy, Ww, Wh);
   Wx += offx;
   VisualizeField(*socks_["H"], vishost, visport,
                  *h_, "Magnetic Field (H)", Wx, Wy, Ww, Wh);
   Wx += offx;
   */
   /*
   if ( j_ )
   {
      Wx = 0; Wy += offy; // next line

      // j_->ProjectCoefficient(*jrCoef_, *jiCoef_);

      if (kReCoef_ || kImCoef_)
      {
         VectorGridFunctionCoefficient j_r(&j_->real());
         VectorGridFunctionCoefficient j_i(&j_->imag());
         VectorSumCoefficient jrCoef(j_r, j_i, *coskx_, *negsinkx_);
         VectorSumCoefficient jiCoef(j_i, j_r, *coskx_, *sinkx_);

         j_v_->ProjectCoefficient(jrCoef, jiCoef);
      }
      else
      {
         j_v_ = j_;
      }

      VisualizeField(*socks_["Jr"], vishost, visport,
                     j_v_->real(), "Current Density, Re(J)", Wx, Wy, Ww, Wh);
      Wx += offx;
      VisualizeField(*socks_["Ji"], vishost, visport,
                     j_v_->imag(), "Current Density, Im(J)", Wx, Wy, Ww, Wh);
   }
   Wx = 0; Wy += offy; // next line
   Wx += offx;

   S_->ProjectCoefficient(SrCoef_, SiCoef_);
   VisualizeField(*socks_["Sr"], vishost, visport,
                  S_->real(), "Poynting Vector, Re(S)", Wx, Wy, Ww, Wh);
   Wx += offx;
   VisualizeField(*socks_["Si"], vishost, visport,
                  S_->imag(), "Poynting Vector, Im(S)", Wx, Wy, Ww, Wh);
   */
   /*
   if ( u_ )
   {
      Wx = 0; Wy += offy; // next line

      u_->ProjectCoefficient(uCoef_);
      uE_->ProjectCoefficient(uECoef_);
      uB_->ProjectCoefficient(uBCoef_);
      S_->ProjectCoefficient(SrCoef_, SiCoef_);

      VisualizeField(*socks_["U"], vishost, visport,
                     *u_, "Energy Density, U", Wx, Wy, Ww, Wh);

      Wx += offx;
      VisualizeField(*socks_["U_E"], vishost, visport,
                     *uE_, "Energy Density, U_E", Wx, Wy, Ww, Wh);

      Wx += offx;
      VisualizeField(*socks_["U_B"], vishost, visport,
                     *uB_, "Energy Density, U_B", Wx, Wy, Ww, Wh);

      Wx += offx;
      VisualizeField(*socks_["Sr"], vishost, visport,
                     S_->real(), "Poynting Vector, Re(S)", Wx, Wy, Ww, Wh);
      Wx += offx;
      VisualizeField(*socks_["Si"], vishost, visport,
                     S_->imag(), "Poynting Vector, Im(S)", Wx, Wy, Ww, Wh);
   }
   */
   Wx = 0; Wy += offy; // next line
   /*
   if ( k_ )
   {
      VisualizeField(*socks_["K"], vishost, visport,
                     *k_, "Surface Current Density (K)", Wx, Wy, Ww, Wh);
      Wx += offx;
      VisualizeField(*socks_["Psi"], vishost, visport,
                     *SurfCur_->GetPsi(),
                     "Surface Current Potential (Psi)", Wx, Wy, Ww, Wh);
      Wx += offx;
   }
   if ( m_ )
   {
      VisualizeField(*socks_["M"], vishost, visport,
                     *m_, "Magnetization (M)", Wx, Wy, Ww, Wh);
      Wx += offx;
   }
   */
   if (myid_ == 0) { cout << " done." << endl; }
}

void
CPDSolverDH::DisplayAnimationToGLVis()
{
   if (myid_ == 0) { cout << "Sending animation data to GLVis ..." << flush; }

   if (kReCoef_ || kImCoef_)
   {
      VectorGridFunctionCoefficient e_r(&e_->real());
      VectorGridFunctionCoefficient e_i(&e_->imag());
      VectorSumCoefficient erCoef(e_r, e_i, *coskx_, *negsinkx_);
      VectorSumCoefficient eiCoef(e_i, e_r, *coskx_, *sinkx_);

      e_v_->ProjectCoefficient(erCoef, eiCoef);
   }
   else
   {
      e_v_ = e_;
   }

   Vector zeroVec(3); zeroVec = 0.0;
   VectorConstantCoefficient zeroCoef(zeroVec);

   double norm_r = e_v_->real().ComputeMaxError(zeroCoef);
   double norm_i = e_v_->imag().ComputeMaxError(zeroCoef);

   *e_t_ = e_v_->real();

   char vishost[] = "localhost";
   int  visport   = 19916;
   socketstream sol_sock(vishost, visport);
   sol_sock << "parallel " << num_procs_ << " " << myid_ << "\n";
   sol_sock.precision(8);
   sol_sock << "solution\n" << *pmesh_ << *e_t_
            << "window_title 'Harmonic Solution (t = 0.0 T)'"
            << "valuerange 0.0 " << max(norm_r, norm_i) << "\n"
            << "autoscale off\n"
            << "keys cvvvppppp\n"
            << "pause\n" << flush;
   if (myid_ == 0)
      cout << "GLVis visualization paused."
           << " Press space (in the GLVis window) to resume it.\n";
   int num_frames = 24;
   int i = 0;
   while (sol_sock)
   {
      double t = (double)(i % num_frames) / num_frames;
      ostringstream oss;
      oss << "Harmonic Solution (t = " << t << " T)";

      add( cos( 2.0 * M_PI * t), e_v_->real(),
           sin( -2.0 * M_PI * t), e_v_->imag(), *e_t_);
      sol_sock << "parallel " << num_procs_ << " " << myid_ << "\n";
      sol_sock << "solution\n" << *pmesh_ << *e_t_
               << "window_title '" << oss.str() << "'" << flush;
      i++;
   }
}

} // namespace plasma

} // namespace mfem

#endif // MFEM_USE_MPI
