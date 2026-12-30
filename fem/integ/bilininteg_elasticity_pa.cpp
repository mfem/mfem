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

#include "../bilininteg.hpp"
#include "../qfunction.hpp"
#include "bilininteg_elasticity_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace mfem
{

namespace
{
bool HasIsotropicTensorPoints(const IntegrationRule &rule, int dim)
{
   const int count = rule.GetNPoints();
   if (count == 0) { return false; }
   const int width = std::lround(dim == 2 ? std::sqrt(count) : std::cbrt(count));
   if (1LL*width*width*(dim == 3 ? width : 1) != count) { return false; }
   const IntegrationPoint *points = rule.HostRead();
   for (int index = 0; index < count; ++index)
   {
      const IntegrationPoint &point = points[index];
      if (point.x != points[index % width].x ||
          point.y != points[(index / width) % width].x ||
          (dim == 3 && point.z != points[index / width / width].x))
      {
         return false;
      }
   }
   return true;
}

void VerifyTensorGradientLimits(const FiniteElementSpace &fes,
                                const IntegrationRule &rule)
{
   if (!UsesTensorBasis(fes)) { return; }

   const auto &maps = fes.GetTypicalFE()->GetDofToQuad(rule, DofToQuad::TENSOR);
   const auto &limits = DeviceDofQuadLimits::Get();
   const int dim = fes.GetMesh()->Dimension();
   const int max_d1d = dim == 3 ? limits.MAX_INTERP_1D : limits.MAX_D1D;
   const int max_q1d = dim == 3 ? limits.MAX_INTERP_1D : limits.MAX_Q1D;
   MFEM_VERIFY(maps.ndof <= max_d1d && maps.nqpt <= max_q1d,
               "Elasticity tensor gradient in " << dim
               << "D requires D1D <= " << max_d1d << " and Q1D <= " << max_q1d
               << "; got D1D=" << maps.ndof << ", Q1D=" << maps.nqpt << '.');
}

void VerifyElasticityPASpace(const FiniteElementSpace &fes,
                             const int expected_vdim)
{
   Mesh &mesh = *fes.GetMesh();
   const int dim = mesh.Dimension();

   MFEM_VERIFY(!Device::Allows(Backend::CEED_MASK),
               "Elasticity PA/EA does not support CEED backends: "
               "the native kernels require element restriction.");
   MFEM_VERIFY(dim == 2 || dim == 3,
               "Elasticity PA is implemented only in dimensions 2 and 3.");
   MFEM_VERIFY(dim == mesh.SpaceDimension(),
               "Elasticity PA does not support embedded meshes.");
   MFEM_VERIFY(fes.GetVDim() == expected_vdim,
               "Unexpected vector dimension for elasticity PA.");
   MFEM_VERIFY(!fes.IsVariableOrder(),
               "Elasticity PA does not support variable-order spaces.");
   // Empty MPI partitions (GetNE()==0) must succeed: setup and apply kernels
   // are zero-length foralls. GetTypicalFE() already handles that case.
   MFEM_VERIFY(mesh.GetNumGeometries(dim) <= 1,
               "Elasticity PA requires a single element geometry.");
   const FiniteElement &typical_fe = *fes.GetTypicalFE();
   MFEM_VERIFY(GetEVectorOrdering(fes) == ElementDofOrdering::NATIVE ||
               !dynamic_cast<const PositiveFiniteElement*>(&typical_fe),
               "The positive (Bernstein) basis is not supported for this element type.");
   MFEM_VERIFY(typical_fe.GetRangeType() == FiniteElement::SCALAR &&
               typical_fe.GetMapType() == FiniteElement::VALUE,
               "Elasticity PA requires scalar, VALUE-mapped finite elements.");
}

const IntegrationRule &ElasticityPARule(const FiniteElementSpace &fes,
                                        const IntegrationRule *rule)
{
   if (rule) { return *rule; }
   const auto &T = *fes.GetMesh()->GetTypicalElementTransformation();
   const int order = 2 * T.OrderGrad(fes.GetTypicalFE());
   return IntRules.Get(T.GetGeometryType(), order);
}

} // namespace

void ElasticityIntegrator::SetUpQuadratureSpaceAndCoefficients(
   const FiniteElementSpace &fes)
{
   EnsureSharedPAData(*fes.GetMesh(), ElasticityPARule(fes, IntRule));
}

void ElasticityIntegrator::EnsureSharedPAData(Mesh &mesh,
                                              const IntegrationRule &rule)
{
   MFEM_VERIFY(mu != nullptr, "The shear modulus coefficient is not set.");
   vdim = mesh.Dimension();
   const int nq = rule.GetNPoints();
   const auto geometry = mesh.GetTypicalElementGeometry();
   if (Geometry::IsTensorProduct(geometry))
   {
      const auto &limits = DeviceDofQuadLimits::Get();
      const int max_q1d = vdim == 3 ? limits.MAX_INTERP_1D : limits.MAX_Q1D;
      int max_points = max_q1d*max_q1d*(vdim == 3 ? max_q1d : 1);
      if (Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK))
      {
         max_points = std::min(1024, max_points);
      }
      MFEM_VERIFY(nq <= max_points,
                  "Elasticity PA/EA tensor geometry supports at most "
                  << max_points << " quadrature points per element in " << vdim
                  << "D; the integration rule has " << nq << '.');
   }
   const long long size = 1LL*mesh.GetNE()*nq;
   MFEM_VERIFY(size <= std::numeric_limits<int>::max()/(vdim*vdim + 2),
               "The size of the quadrature data exceeds the maximum Vector size.");
   // Component QuadratureFunctions keep a raw pointer to this space, so a
   // refresh replaces it only when the mesh, rule, or layout changes.
   if (!q_space || q_space->GetMesh() != &mesh ||
       q_space->GetGeometryIntRule(geometry) != &rule || q_space->GetSize() != size)
   {
      MFEM_VERIFY(!Geometry::IsTensorProduct(geometry) ||
                  HasIsotropicTensorPoints(rule, vdim),
                  "Elasticity PA/EA on quadrilaterals and hexahedra requires "
                  "isotropic tensor-product quadrature points in x-fastest order.");
      maps = nullptr;
      q_vec.reset();
      lambda_quad.reset();
      mu_quad.reset();
      q_space = std::make_unique<QuadratureSpace>(mesh, rule);
      ++q_space_sequence;
      pa_geom_sequence = -1;
   }

   if (pa_geom_sequence != mesh.GetNodesSequence())
   {
      if (const auto *nodes = mesh.GetNodalFESpace())
      {
         VerifyTensorGradientLimits(*nodes, rule);
      }
      const int flags = GeometricFactors::JACOBIANS | GeometricFactors::DETERMINANTS;
      const auto *geom = mesh.GetGeometricFactors(rule, flags);
      internal::ElasticitySetupPAGeometry(vdim, *geom, pa_data);
      pa_geom_sequence = mesh.GetNodesSequence();
   }

   const bool separate_lambda = lambda && lambda != mu;
   lambda_quad = separate_lambda ? std::make_unique<CoefficientVector>(
                    *lambda, *q_space, CoefficientStorage::CONSTANTS) : nullptr;
   mu_quad = std::make_unique<CoefficientVector>(
                *mu, *q_space, CoefficientStorage::CONSTANTS);
   internal::ElasticityUpdatePAMaterial(
      vdim, nq, q_space->GetWeights(), separate_lambda ? *lambda_quad : *mu_quad,
      *mu_quad, lambda ? 1.0 : q_lambda, lambda ? 1.0 : q_mu, pa_data);
}

const DofToQuad &ElasticityIntegrator::SetUpAssemblyData(
   const FiniteElementSpace &fes)
{
   maps = nullptr;
   fespace = &fes;
   Mesh &mesh = *fespace->GetMesh();
   VerifyElasticityPASpace(fes, mesh.Dimension());

   const auto &fe = *fes.GetTypicalFE();
   ndofs = fe.GetDof();
   SetUpQuadratureSpaceAndCoefficients(fes);

   const auto ordering = GetEVectorOrdering(*fespace);
   const auto mode =
      ordering == ElementDofOrdering::NATIVE ?
      DofToQuad::FULL : DofToQuad::LEXICOGRAPHIC_FULL;
   const auto &rule = *q_space->GetGeometryIntRule(fe.GetGeomType());
   return fe.GetDofToQuad(rule, mode);
}

void ElasticityIntegrator::AssemblePA(const FiniteElementSpace &fes)
{
   const auto &pa_maps = SetUpAssemblyData(fes);
   tensor_maps = nullptr;
   tensor_apply = nullptr;
   const FiniteElement &fe = *fespace->GetTypicalFE();
   // Tensor kernels require lexicographic element vectors. Unspecialized
   // D1D/Q1D pairs keep the generic maps and skip the aborting Fallback.
   if (pa_maps.mode == DofToQuad::LEXICOGRAPHIC_FULL &&
       dynamic_cast<const TensorBasisElement *>(&fe) != nullptr)
   {
      const auto &tensor = fe.GetDofToQuad(*pa_maps.IntRule, DofToQuad::TENSOR);
      const auto &table = ApplyPAKernels::GetDispatchTable();
      const auto it = table.find({vdim, tensor.ndof, tensor.nqpt});
      if (it != table.end())
      {
         tensor_maps = &tensor;
         tensor_apply = it->second;
      }
   }
   if (!tensor_apply)
   {
      VerifyTensorGradientLimits(fes, *pa_maps.IntRule);
      MFEM_VERIFY(2LL*vdim*vdim*q_space->GetSize() <=
                  std::numeric_limits<int>::max(),
                  "The generic elasticity PA workspace exceeds the maximum Vector size.");
      if (!q_vec)
      {
         q_vec = std::make_unique<QuadratureFunction>(*q_space, 2*vdim*vdim);
      }
   }
   maps = &pa_maps;
}

void ElasticityIntegrator::AssembleDiagonalPA(Vector &diag)
{
   MFEM_VERIFY(maps,
               "Reassemble the elasticity parent for its current quadrature space.");
   internal::ElasticityAssembleDiagonalPA(vdim, ndofs, *maps, *maps->IntRule,
                                          pa_data, diag);
}

void ElasticityIntegrator::AddMultPA(const Vector &x, Vector &y) const
{
   MFEM_VERIFY(maps,
               "Reassemble the elasticity parent for its current quadrature space.");
   if (tensor_apply)
   {
      tensor_apply(fespace->GetNE(), *tensor_maps, pa_data, x, y);
      return;
   }

   internal::ElasticityAddMultPA(vdim, ndofs, *fespace, *maps, pa_data,
                                 x, *q_vec, y);
}

void ElasticityIntegrator::AddMultTransposePA(const Vector &x, Vector &y) const
{
   AddMultPA(x, y); // Operator is symmetric
}

void ElasticityComponentIntegrator::SetUpAssemblyData(
   const FiniteElementSpace &fes)
{
   q_space_sequence = -1;
   Mesh &mesh = *fes.GetMesh();
   const int dim = mesh.Dimension();
   VerifyElasticityPASpace(fes, 1);
   MFEM_VERIFY(i_block >= 0 && i_block < dim &&
               j_block >= 0 && j_block < dim,
               "Elasticity component block index is out of range.");

   fespace = &fes;
   if (parent.q_space)
   {
      MFEM_VERIFY(parent.q_space->GetMesh() == &mesh,
                  "Elasticity component and parent use different meshes.");
      MFEM_VERIFY(parent.vdim == dim,
                  "Elasticity component and parent dimensions differ.");
   }

   const IntegrationRule *override_rule = parent.IntRule;
   if (!parent.fespace && !override_rule) { override_rule = IntRule; }
   const auto &rule = ElasticityPARule(parent.fespace ? *parent.fespace : fes,
                                       override_rule);
   MFEM_VERIFY(!IntRule || IntRule == &rule,
               "Elasticity component and parent integration rules differ.");
   parent.EnsureSharedPAData(mesh, rule);

   const auto ordering = GetEVectorOrdering(*fespace);
   const auto mode =
      ordering == ElementDofOrdering::NATIVE ? DofToQuad::FULL :
      DofToQuad::LEXICOGRAPHIC_FULL;
   maps = &fespace->GetTypicalFE()->GetDofToQuad(rule, mode);
}

void ElasticityComponentIntegrator::AssemblePA(const FiniteElementSpace &fes)
{
   const long previous_sequence = q_space_sequence;
   SetUpAssemblyData(fes);
   VerifyTensorGradientLimits(fes, *maps->IntRule);
   if (!q_vec || previous_sequence != parent.q_space_sequence)
   {
      q_vec = std::make_unique<QuadratureFunction>(*parent.q_space,
                                                   2*parent.vdim);
   }
   q_space_sequence = parent.q_space_sequence;
}

void ElasticityComponentIntegrator::ApplyPA(int row, int col, const Vector &x,
                                           Vector &y) const
{
   MFEM_VERIFY(q_vec && q_space_sequence == parent.q_space_sequence,
               "Reassemble the elasticity component for the parent's "
               "current quadrature space before applying it.");
   ApplyPAKernels::Run(parent.vdim, row, col, maps->ndof, *fespace, *maps,
                       parent.pa_data, x, *q_vec, y);
}

void ElasticityComponentIntegrator::AddMultPA(const Vector &x,
                                              Vector &y) const
{
   ApplyPA(i_block, j_block, x, y);
}

void ElasticityComponentIntegrator::AddMultTransposePA(
   const Vector &x, Vector &y) const
{
   ApplyPA(j_block, i_block, x, y);
}

} // namespace mfem
