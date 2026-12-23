#ifndef SEC73_PILOT_ROOTS_HPP
#define SEC73_PILOT_ROOTS_HPP

#include "mfem.hpp"
#include "fem/qfunction_random.hpp"
#include "../../../performance/white_noise_cholesky_kernels.hpp"

#include <cmath>

namespace sec73
{

enum class RootKind { Quadrature, ElementCholesky, ArchivedReference, FusedQuadrature };

inline bool IsDenseRoot(RootKind kind)
{
   return kind == RootKind::ElementCholesky || kind == RootKind::ArchivedReference;
}

inline const char *RootArm(RootKind kind)
{
   return IsDenseRoot(kind) ? "D" : kind == RootKind::FusedQuadrature ? "Q-fused" : "Q";
}

inline const char *RootName(RootKind kind)
{
   if (kind == RootKind::Quadrature) { return "staged-quadrature"; }
   if (kind == RootKind::FusedQuadrature) { return "fused-quadrature"; }
   return kind == RootKind::ElementCholesky ? "element-cholesky" : "shared-reference-cholesky";
}

class LoadRoot
{
public:
   virtual ~LoadRoot() = default;
   virtual void Draw(std::uint64_t draw, mfem::Vector &rhs) = 0;
};

class QuadratureRoot final : public LoadRoot
{
   mfem::QuadratureSpace quadrature;
   mfem::QuadratureFunction normals;
   const std::uint64_t seed;
   const std::uint32_t stream;
   mfem::ParLinearForm load;

public:
   using Kernel = mfem::QuadratureWhiteNoiseLFIntegrator::TensorKernel;
   QuadratureRoot(mfem::ParFiniteElementSpace &space, const mfem::IntegrationRule &rule,
                  std::uint64_t seed, Kernel kernel = Kernel::Staged)
      : quadrature(*space.GetParMesh(), rule), normals(quadrature), seed(seed),
        stream(space.GetMyRank()), load(&space)
   {
      auto *noise = new mfem::QuadratureWhiteNoiseLFIntegrator(space, normals, kernel);
      noise->UseBasisCache(true);
      load.AddDomainIntegrator(noise);
      MFEM_VERIFY(load.SupportsDevice(), "Expected tensor load assembly.");
      load.UseFastAssembly(true);
   }

   void Draw(std::uint64_t draw, mfem::Vector &rhs) override
   {
      mfem::FillGaussian(normals, seed, stream, draw);
      load.Assemble();
      load.ParallelAssemble(rhs);
   }
};

class DenseRoot final : public LoadRoot
{
   const std::uint64_t seed;
   const int rank, dofs;
   const mfem::Operator &restriction;
   mfem::Vector factors, normals, element_load;
   mfem::ParLinearForm load;

public:
   DenseRoot(mfem::ParFiniteElementSpace &space, const mfem::IntegrationRule &rule, std::uint64_t seed_)
      : seed(seed_), rank(space.GetMyRank()), dofs(space.GetTypicalFE()->GetDof()),
        restriction(*space.GetElementRestriction(mfem::ElementDofOrdering::NATIVE)),
        normals(restriction.Height()), element_load(restriction.Height()), load(&space)
   {
      mfem::internal::AssembleCholeskyMass(space, rule, factors);
      mfem::internal::FactorCholeskyHost(factors, dofs, space.GetNE());
   }

   void Draw(std::uint64_t draw, mfem::Vector &rhs) override
   {
      mfem::internal::FillGaussianVector(seed, rank, draw, normals);
      mfem::internal::ApplyCholesky(factors, normals, element_load, dofs, 1);
      restriction.MultTranspose(element_load, load);
      load.ParallelAssemble(rhs);
   }
};

#ifdef MFEM_USE_LAPACK
extern "C" void dtrmm_(const char *, const char *, const char *, const char *, const int *, const int *,
                       const double *, const double *, const int *, double *, const int *);
#endif

class ArchivedReferenceRoot final : public LoadRoot
{
   const std::uint64_t seed;
   const int rank, dofs, elements;
   const mfem::Operator &restriction;
   mfem::DenseMatrix lower;
   mfem::Vector columns;
   mfem::ParLinearForm load;
   double scale;

public:
   ArchivedReferenceRoot(mfem::ParFiniteElementSpace &space, const mfem::IntegrationRule &rule, std::uint64_t seed_)
      : seed(seed_), rank(space.GetMyRank()), dofs(space.GetTypicalFE()->GetDof()), elements(space.GetNE()),
        restriction(*space.GetElementRestriction(mfem::ElementDofOrdering::NATIVE)), columns(dofs*elements), load(&space)
   {
      mfem::IsoparametricTransformation identity;
      identity.SetIdentityTransformation(mfem::Geometry::CUBE);
      mfem::MassIntegrator(&rule).AssembleElementMatrix(*space.GetTypicalFE(), identity, lower);
      MFEM_VERIFY(mfem::CholeskyFactors(lower.Data()).Factor(dofs), "Reference mass factorization failed.");
      auto &physical = *space.GetElementTransformation(0);
      physical.SetIntPoint(&mfem::Geometries.GetCenter(mfem::Geometry::CUBE));
      scale = std::sqrt(physical.Weight());
   }

   void Draw(std::uint64_t draw, mfem::Vector &rhs) override
   {
      mfem::internal::FillGaussianVector(seed, rank, draw, columns);
#ifdef MFEM_USE_LAPACK
      dtrmm_("L", "L", "N", "N", &dofs, &elements, &scale, lower.Data(), &dofs, columns.HostReadWrite(), &dofs);
#else
      mfem::CholeskyFactors(lower.Data()).LMult(dofs, elements, columns.HostReadWrite());
      columns *= scale;
#endif
      restriction.MultTranspose(columns, load);
      load.ParallelAssemble(rhs);
   }
};

}

#endif
