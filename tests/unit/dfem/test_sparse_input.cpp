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

#include "../unit_tests.hpp"

#include "mfem.hpp"

#ifdef MFEM_USE_MPI

#include "../../../fem/dfem/doperator.hpp"
#include "../../../fem/dfem/backends/local_qf/prelude.hpp"
#include "../../../fem/dfem/backends/global_qf/prelude.hpp"

using namespace mfem;
using namespace mfem::future;

#ifdef MFEM_USE_ENZYME
using dscalar_t = real_t;
#else
using dscalar_t = dual<real_t, real_t>;
#endif

// A mass operator whose density mixes the materials present at each quadrature
// point. The materials vary per point, and their volume fractions and densities
// are SparseParameterSpace fields read as sparse_tensor. The result is checked
// against MassIntegrator with the same density as a QuadratureFunction.

// Mass with the density sum_k frac(k) scale[id(k)] (rho(k)[0] + 2 rho(k)[1])
// over the materials k at the point
template <int DIM> struct mixture_mass_qf
{
   MFEM_HOST_DEVICE inline
   void operator()(const dscalar_t &u,
                   const sparse_tensor<const real_t> &frac,
                   const sparse_tensor<const dscalar_t, 2> &rho,
                   const tensor<real_t, DIM, DIM> &J,
                   const real_t &w,
                   dscalar_t &v) const
   {
      constexpr real_t scale[] = {1.0, 2.0, 0.5}; // per material id
      dscalar_t m{};
      for (std::size_t k = 0; k < rho.size(); k++)
      {
         const real_t f = frac(k);
         const auto r = rho(k);
         m += f * scale[rho.id(k)] * (r[0] + 2.0 * r[1]);
      }
      v = m * u * w * det(J);
   }
};

// The global q-function of mixture_mass_qf
template <int DIM> struct mixture_mass_global_qf
{
   void operator()(tensor_array<const dscalar_t> &u,
                   sparse_tensor_array<const real_t> &frac,
                   sparse_tensor_array<const dscalar_t, 2> &rho,
                   tensor_array<const real_t, DIM, DIM> &J,
                   tensor_array<const real_t> &w,
                   tensor_array<dscalar_t> &v) const
   {
      mfem::forall<UseEnzyme>(w.size(), [=] MFEM_HOST_DEVICE(int q)
      {
         const dscalar_t uq = u(q);
         const real_t wq = w(q);
         dscalar_t vq{};
         mixture_mass_qf<DIM> {}(uq, frac(q), rho(q), J(q), wq, vq);
         v(q) = vq;
      });
   }
};

// The density frac(k) scale[id(k)] (rho(k)[0] + 2 rho(k)[1]) of each material
// at the point, a sparse output
struct material_density_qf
{
   MFEM_HOST_DEVICE inline
   void operator()(const sparse_tensor<const real_t> &frac,
                   const sparse_tensor<const dscalar_t, 2> &rho,
                   sparse_tensor<dscalar_t> &d) const
   {
      constexpr real_t scale[] = {1.0, 2.0, 0.5}; // per material id
      for (std::size_t k = 0; k < rho.size(); k++)
      {
         const real_t f = frac(k);
         const auto r = rho(k);
         d(k) = f * scale[rho.id(k)] * (r[0] + 2.0 * r[1]);
      }
   }
};

// Reference mixture density at each point
static void mixture_density(const Array<int> &offsets, const Array<int> &ids,
                            const Vector &frac, const Vector &rho,
                            QuadratureFunction &m)
{
   const int *o = offsets.Read(), *id = ids.Read();
   const real_t *f = frac.Read(), *r = rho.Read();
   real_t *M = m.Write();
   mfem::forall(m.Size(), [=] MFEM_HOST_DEVICE (int p)
   {
      const real_t scale[] = {1.0, 2.0, 0.5};
      real_t s = 0.0;
      for (int j = o[p]; j < o[p + 1]; j++)
      {
         s += f[j] * scale[id[j]] * (r[2 * j] + 2.0 * r[2 * j + 1]);
      }
      M[p] = s;
   });
}

// Material offsets and ids of @a npts points, 0 to 3 materials per point with
// ids 0 to 2, some points empty. Point q has (7q + 3) % 4 materials with ids
// (q + k) % 3, so the counts repeat 3, 2, 1, 0 and the first points are, with
// Mk the material of id k,
//
//   point q   0          1       2    3  4          5
//   ids       M0 M1 M2 | M1 M2 | M2 |  | M1 M2 M0 | M2 M0 | ...
//   offsets   0          3       5    6  6          9       11
//
// Entry j holds frac[j] and rho[2j], rho[2j + 1] of material ids[j].
static void BuildMaterials(const int npts, Array<int> &offsets, Array<int> &ids)
{
   offsets.SetSize(npts + 1);
   offsets[0] = 0;
   ids.SetSize(0);
   for (int q = 0; q < npts; q++)
   {
      const int count = (7 * q + 3) % 4;
      for (int k = 0; k < count; k++) { ids.Append((q + k) % 3); }
      offsets[q + 1] = offsets[q] + count;
   }
}

template <int DIM, typename backend_t, typename qf_t>
void sparse_mass(int p)
{
   CAPTURE(DIM, p);

   // Mesh, its nodes and the integration rule
   Mesh smesh = DIM == 2 ?
                Mesh::MakeCartesian2D(4, 3, Element::QUADRILATERAL) :
                Mesh::MakeCartesian3D(3, 2, 2, Element::HEXAHEDRON);
   ParMesh pmesh(MPI_COMM_WORLD, smesh);
   smesh.Clear();
   pmesh.EnsureNodes();
   auto *nodes = static_cast<ParGridFunction *>(pmesh.GetNodes());
   ParFiniteElementSpace *mfes = nodes->ParFESpace();

   Array<int> all_domain_attr(pmesh.attributes.Max());
   all_domain_attr = 1;

   const auto *ir = &IntRules.Get(pmesh.GetTypicalElementGeometry(), 2 * p);
   const int ne = pmesh.GetNE(), nq = ir->GetNPoints();

   // The FE field u
   H1_FECollection fec(p, DIM);
   ParFiniteElementSpace pfes(&pmesh, &fec);
   const int tvsize = pfes.GetTrueVSize();

   // The materials of each point and their data
   Array<int> offsets, ids;
   BuildMaterials(ne * nq, offsets, ids);
   // Volume fraction (scalar) and density (two components) of each material
   SparseParameterSpace frac_space(offsets, ids), rho_space(offsets, ids, 2);
   const int nnz = frac_space.GetTrueVSize();

   Vector frac(nnz), rho(2 * nnz), drho(2 * nnz);
   frac.Randomize(2);
   rho.Randomize(3);
   drho.Randomize(4);

   // Fields and field operators of the dFEM operator
   static constexpr int U = 0, FRAC = 1, RHO = 2, Coords = 3;
   const auto in_fds = std::vector
   {
      FieldDescriptor{ U, &pfes },
      FieldDescriptor{ FRAC, &frac_space },
      FieldDescriptor{ RHO, &rho_space },
      FieldDescriptor{ Coords, mfes }
   };
   const auto out_fds = std::vector{ FieldDescriptor{ U, &pfes } };

   using IT = Inputs<Value<U>, Identity<FRAC>, Identity<RHO>, Gradient<Coords>,
         Weight>;
   using OT = Outputs<Value<U>>;

   // Input u, the legacy and dFEM results, and the mesh nodes
   Vector X(tvsize), Y(tvsize), Z(tvsize), N;
   X.Randomize(1);
   nodes->GetTrueDofs(N);
   ParGridFunction x(&pfes), y(&pfes), z(&pfes);
   x.SetFromTrueDofs(X);
   ConstantCoefficient zero(0.0);

   // Legacy mass with the mixture density of @a r as coefficient
   QuadratureSpace qspace(pmesh, *ir);
   QuadratureFunction m(qspace);
   auto legacy_mult = [&](const Vector &r, Vector &R)
   {
      mixture_density(offsets, ids, frac, r, m);
      QuadratureFunctionCoefficient mc(m);
      ParBilinearForm blf(&pfes);
      blf.AddDomainIntegrator(new MassIntegrator(mc, ir));
      blf.Assemble();
      blf.Finalize();
      blf.Mult(x, y);
      pfes.GetProlongationMatrix()->MultTranspose(y, R);
   };

   // Checks A == B, overwrites A with the difference
   auto check_result = [&](Vector &A, const Vector &B)
   {
      A -= B;
      z.SetFromTrueDofs(A);
      REQUIRE(z.ComputeMaxError(zero) == MFEM_Approx(0.0));
   };

   qf_t qfn;

   SECTION("Action")
   {
      DifferentiableOperator dop(in_fds, out_fds, pmesh);
      dop.AddDomainIntegrator<backend_t>(
         qfn, IT {}, OT {}, *ir, all_domain_attr);

      MultiVector MX{X, frac, rho, N}, MZ{Z};
      dop.Mult(MX, MZ);
      legacy_mult(rho, Y);
      check_result(Y, Z);
   }

   SECTION("Sparse output")
   {
      static constexpr int D = 4;
      const auto fds = std::vector
      {
         FieldDescriptor{ FRAC, &frac_space },
         FieldDescriptor{ RHO, &rho_space }
      };
      DifferentiableOperator dop(fds, { FieldDescriptor{ D, &frac_space } },
                                 pmesh);
      material_density_qf dqf;
      dop.AddDomainIntegrator<backend_t>(
         dqf, Inputs<Identity<FRAC>, Identity<RHO>> {},
         Outputs<Identity<D>> {}, *ir, all_domain_attr);

      Vector d(nnz);
      MultiVector MX{frac, rho}, MD{d};
      dop.Mult(MX, MD);
      Vector dref(nnz);
      const real_t scale[] = {1.0, 2.0, 0.5};
      for (int j = 0; j < nnz; j++)
      {
         dref(j) = frac(j) * scale[ids[j]] *
                   (rho(2 * j) + 2.0 * rho(2 * j + 1));
      }
      d -= dref;
      REQUIRE(d.Normlinf() == MFEM_Approx(0.0));
   }

   SECTION("JVP w.r.t. the FE field, sparse inputs inactive")
   {
      constexpr auto kernels = DerivativeKernels::Action |
                               DerivativeKernels::Apply;
      DifferentiableOperator dop(in_fds, out_fds, pmesh);
      dop.AddDomainIntegrator<backend_t, kernels>(
         qfn, IT {}, OT {}, *ir, all_domain_attr, Derivatives<U> {});

      MultiVector MX{X, frac, rho, N}, MZ{Z};
      legacy_mult(rho, Y);
      for (const bool use_cache : {false, true})
      {
         CAPTURE(use_cache);
         Vector R(Y);
         auto dRdU = dop.GetDerivative(U, MX, use_cache);
         dRdU->Mult(X, MZ);
         check_result(R, Z);
      }
   }

   SECTION("JVP and its transpose w.r.t. a sparse input")
   {
      constexpr auto kernels = DerivativeKernels::Action |
                               DerivativeKernels::Apply |
                               DerivativeKernels::ApplyTranspose;
      DifferentiableOperator dop(in_fds, out_fds, pmesh);
      dop.AddDomainIntegrator<backend_t, kernels>(
         qfn, IT {}, OT {}, *ir, all_domain_attr, Derivatives<RHO> {});

      // R is linear in rho, so the JVP is R(drho)
      MultiVector MX{X, frac, rho, N}, MZ{Z};
      legacy_mult(drho, Y);
      for (const bool use_cached_setup : {false, true})
      {
         CAPTURE(use_cached_setup);
         Vector R(Y);
         auto dRdRho = dop.GetDerivative(RHO, MX, use_cached_setup);
         dRdRho->Mult(drho, MZ);
         check_result(R, Z);
      }

      // The transpose gives v . (J drho) = (J^T v) . drho
      Vector V(tvsize), G(2 * nnz);
      V.Randomize(5);
      MultiVector MV{V};
      auto dRdRho = dop.GetDerivative(RHO, MX, true);
      dRdRho->MultTranspose(MV, G);
      const MPI_Comm comm = pmesh.GetComm();
      REQUIRE(InnerProduct(comm, G, drho) ==
              MFEM_Approx(InnerProduct(comm, V, Z)));
   }
}

TEST_CASE("dFEM sparse input 2D", "[Parallel][dFEM][GPU]")
{
   const auto p = GENERATE(1, 2, 3);
   SECTION("LocalQF")
   {
      sparse_mass<2, LocalQFBackend, mixture_mass_qf<2>>(p);
   }
   SECTION("GlobalQF")
   {
      sparse_mass<2, GlobalQFBackend, mixture_mass_global_qf<2>>(p);
   }
}

TEST_CASE("dFEM sparse input 3D", "[Parallel][dFEM][GPU]")
{
   const auto p = GENERATE(1, 2);
   SECTION("LocalQF")
   {
      sparse_mass<3, LocalQFBackend, mixture_mass_qf<3>>(p);
   }
   SECTION("GlobalQF")
   {
      sparse_mass<3, GlobalQFBackend, mixture_mass_global_qf<3>>(p);
   }
}

#endif // MFEM_USE_MPI
