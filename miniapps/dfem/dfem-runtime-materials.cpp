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
//
//      --------------------------------------------------------------------
//      dFEM: mixed-material mass operator with sparse material densities
//      --------------------------------------------------------------------
//
// Compile with: make dfem-runtime-materials
//
// Sample runs:  mpirun -np 4 dfem-runtime-materials
//               mpirun -np 4 dfem-runtime-materials -nm 13
//               mpirun -np 4 dfem-runtime-materials -nm 40 -r 3 -o 3
//               mpirun -np 4 dfem-runtime-materials -lqf
//
// Device sample runs:
//               mpirun -np 4 dfem-runtime-materials -d cuda
//
// Description:  Mass operator on a mesh of M elements with n materials, n
//               chosen at runtime (-nm). Material m occupies the vertical
//               stripe m/n <= x < (m+1)/n, so elements cut by a stripe
//               boundary contain several materials (mixed elements):
//
//                  R(u, rho)_i = \int sigma(x) u phi_i dx,
//
//                  1 / sigma|_e = \sum_{m in e} 1 / rho_{m,e},
//
//               where the sum runs only over the materials present in element
//               e and rho_{m,e} is the density of material m in e. The mixing
//               rule is nonlinear and couples all materials present in an
//               element.
//
//               Material data is stored sparsely. A CSR MaterialMap lists, for
//               every element, the materials present in it. Every quadrature
//               point of an element holds the materials of the element, so the
//               densities live on a SparseParameterSpace with one entry per
//               (point, material) pair, local to each rank. The material of
//               each entry is its id.
//
//               The local quadrature function (-lqf) reads the densities of
//               one point as a sparse_tensor, the global one (-gqf, default)
//               those of all points as a sparse_tensor_array, the entries of
//               point q as rho(q). The number of materials per point is a
//               runtime size, no slots are padded and n appears in no template
//               argument.
//
//               The example checks, for dR/du and dR/drho:
//
//               - the JVP (Mult) against central finite differences, and
//               - the VJP (MultTranspose) against the JVP, <lambda, J d> =
//                 <J^T lambda, d>.
//
//               The primal residual is checked against a MassIntegrator with an
//               equivalent hand-written Coefficient.

#include "mfem.hpp"
#include "../../fem/dfem/doperator.hpp"
#include "../../linalg/tensor_arrays.hpp"

#include <array>
#include <cmath>
#include <iomanip>
#include <limits>

using namespace mfem;
using namespace mfem::future;

#ifdef MFEM_USE_ENZYME
using dreal_t = real_t;
#else
using dreal_t = dual<real_t, real_t>;
#endif

/// Sparse element -> material incidence in CSR format.
///
/// The materials of element e are mats[offsets[e]] ... mats[offsets[e+1]-1].
struct MaterialMap
{
   int nmat = 0;
   Array<int> offsets; // size M + 1
   Array<int> mats;    // size nnz

   int NumElements() const { return offsets.Size() - 1; }
   int MaxPerElement() const
   {
      int k = 0;
      for (int e = 0; e < NumElements(); e++)
      {
         k = std::max(k, offsets[e + 1] - offsets[e]);
      }
      return k;
   }
};

/// Material m occupies the stripe m/n <= x < (m+1)/n. Builds the element ->
/// material map of the local elements: element e contains material m if their
/// x-ranges overlap.
void BuildStripeMaterials(ParMesh &mesh, int nmat, MaterialMap &map)
{
   const int ne = mesh.GetNE();
   map.nmat = nmat;
   map.offsets.SetSize(ne + 1);
   map.offsets[0] = 0;
   map.mats.SetSize(0);

   Array<int> verts;
   for (int e = 0; e < ne; e++)
   {
      mesh.GetElementVertices(e, verts);
      real_t x0 = mesh.GetVertex(verts[0])[0], x1 = x0;
      for (int v : verts)
      {
         x0 = std::min(x0, mesh.GetVertex(v)[0]);
         x1 = std::max(x1, mesh.GetVertex(v)[0]);
      }
      for (int m = 0; m < nmat; m++)
      {
         const real_t overlap = std::min(x1, real_t(m + 1) / nmat) -
                                std::max(x0, real_t(m) / nmat);
         if (overlap > 1e-12 * (x1 - x0))
         {
            map.mats.Append(m);
         }
      }
      map.offsets[e + 1] = map.mats.Size();
   }
}

/// The point offsets and material ids of the SparseParameterSpace of the
/// densities. The @a nqp points of element e hold the materials of e.
void BuildPointMaterials(const MaterialMap &map, int nqp, Array<int> &offsets,
                         Array<int> &ids)
{
   offsets.SetSize(map.NumElements() * nqp + 1);
   offsets[0] = 0;
   ids.SetSize(0);
   for (int e = 0; e < map.NumElements(); e++)
   {
      for (int q = 0; q < nqp; q++)
      {
         for (int i = map.offsets[e]; i < map.offsets[e + 1]; i++)
         {
            ids.Append(map.mats[i]);
         }
         offsets[q + nqp * e + 1] = ids.Size();
      }
   }
}

/// sigma u v with 1/sigma = sum_k 1 / rho_k over the materials of the point.
template <int DIM>
struct MixtureMassLocalQF
{
   MFEM_HOST_DEVICE inline
   void operator()(const dreal_t &u,
                   const sparse_tensor<const dreal_t> &rho,
                   const tensor<real_t, DIM, DIM> &J,
                   const real_t &w,
                   dreal_t &v) const
   {
      dreal_t inv_sigma{};
      for (std::size_t k = 0; k < rho.size(); k++)
      {
         const dreal_t r = rho(k);
         inv_sigma += 1.0 / r;
      }
      v = u / inv_sigma * (det(J) * w);
   }
};

/// MixtureMassLocalQF at all points.
template <int DIM>
struct MixtureMassGlobalQF
{
   void operator()(tensor_array<const dreal_t> &u,
                   sparse_tensor_array<const dreal_t> &rho,
                   tensor_array<const real_t, DIM, DIM> &J,
                   tensor_array<const real_t> &weights,
                   tensor_array<dreal_t> &v) const
   {
      mfem::forall<UseEnzyme>(weights.size(), [=] MFEM_HOST_DEVICE(int q)
      {
         const dreal_t uq = u(q);
         const real_t wq = weights(q);
         // Reuse the local quadrature function for this point.
         dreal_t vq{};
         MixtureMassLocalQF<DIM> {}(uq, rho(q), J(q), wq, vq);
         v(q) = vq;
      });
   }
};

/// Reference coefficient for the primal check: sigma at point ip of element
/// e, computed directly from the CSR data.
class MixtureCoefficient : public Coefficient
{
public:
   MixtureCoefficient(const Array<int> &offsets, int nqp, const Vector &rho) :
      offsets(offsets), nqp(nqp), rho(rho) {}

   real_t Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      const int p = ip.index + nqp * T.ElementNo;
      real_t inv_sigma = 0.0;
      for (int i = offsets[p]; i < offsets[p + 1]; i++)
      {
         inv_sigma += 1.0 / rho(i);
      }
      return 1.0 / inv_sigma;
   }

private:
   const Array<int> &offsets;
   const int nqp;
   const Vector &rho;
};

int main(int argc, char *argv[])
{
   Mpi::Init();
   const int myid = Mpi::WorldRank();
   Hypre::Init();

   // Round-off scale of real_t, which is float in single precision builds.
   // The finite difference step and the check tolerances derive from it.
   const real_t eps = std::numeric_limits<real_t>::epsilon();

   int nmat = 5;
   int order = 2;
   int refinements = 2;
   real_t fd_eps = std::cbrt(eps); // balances truncation and round-off
   bool global_qf = true;
   const char *device_config = "cpu";

   OptionsParser args(argc, argv);
   args.AddOption(&nmat, "-nm", "--num-materials", "Number of materials.");
   args.AddOption(&order, "-o", "--order", "Finite element order.");
   args.AddOption(&refinements, "-r", "--refine",
                  "Number of uniform serial refinements.");
   args.AddOption(&fd_eps, "-eps", "--fd-eps", "Finite difference step.");
   args.AddOption(&global_qf, "-gqf", "--global-qf", "-lqf", "--local-qf",
                  "Use the global or the local quadrature function.");
   args.AddOption(&device_config, "-d", "--device",
                  "Device configuration string, see Device::Configure().");
   args.ParseCheck();
   MFEM_VERIFY(nmat > 0, "need at least one material");

   Device device(device_config);
   if (myid == 0) { device.Print(); }

   constexpr int DIM = 2;

   Mesh smesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   for (int l = 0; l < refinements; l++) { smesh.UniformRefinement(); }
   ParMesh pmesh(MPI_COMM_WORLD, smesh);
   smesh.Clear();
   pmesh.EnsureNodes();
   const MPI_Comm comm = pmesh.GetComm();
   auto *nodes = static_cast<ParGridFunction *>(pmesh.GetNodes());
   ParFiniteElementSpace &nfes = *nodes->ParFESpace();

   H1_FECollection fec(order, DIM);
   ParFiniteElementSpace u_fes(&pmesh, &fec);
   const IntegrationRule &ir =
      IntRules.Get(pmesh.GetTypicalElementGeometry(), 2 * order + 2);

   // Sparse material layout of the local elements.
   MaterialMap map;
   BuildStripeMaterials(pmesh, nmat, map);

   const int nqp = ir.GetNPoints();
   Array<int> offsets, ids;
   BuildPointMaterials(map, nqp, offsets, ids);
   SparseParameterSpace rho_space(offsets, ids);

   {
      long long loc[3] = {pmesh.GetNE(), ids.Size(), 0}, glob[3];
      for (int e = 0; e < pmesh.GetNE(); e++)
      {
         loc[2] += (map.offsets[e + 1] - map.offsets[e] > 1);
      }
      MPI_Allreduce(loc, glob, 3, MPI_LONG_LONG, MPI_SUM, comm);
      int kmax = map.MaxPerElement(), kmax_glob;
      MPI_Allreduce(&kmax, &kmax_glob, 1, MPI_INT, MPI_MAX, comm);
      if (myid == 0)
      {
         std::cout << "Number of unknowns (u):   " << u_fes.GlobalTrueVSize()
                   << "\nElements M:               " << glob[0]
                   << " (" << glob[2] << " mixed)"
                   << "\nMaterials n:              " << nmat
                   << "\n(point, material) pairs:   " << glob[1]
                   << " (dense would be n M nqp = " << glob[0] * nmat * nqp
                   << ")\nMax materials per element: " << kmax_glob << "\n";
      }
   }

   // Field IDs. U and RHO double as indices into the std::array states below.
   static constexpr int U = 0, RHO = 1, X = 2;

   const std::vector<FieldDescriptor> in_fds =
   {
      {U, &u_fes}, {RHO, &rho_space}, {X, &nfes}
   };
   const std::vector<FieldDescriptor> out_fds = {{U, &u_fes}};
   DifferentiableOperator R(in_fds, out_fds, pmesh);

   Array<int> all_attr(pmesh.attributes.Max());
   all_attr = 1;

   constexpr auto kernels =
      DerivativeKernels::Action | DerivativeKernels::ApplyTranspose;
   using inputs = Inputs<Value<U>, Identity<RHO>, Gradient<X>, Weight>;
   if (global_qf)
   {
      MixtureMassGlobalQF<DIM> qf;
      R.AddDomainIntegrator<GlobalQFBackend, kernels>(
         qf, inputs {}, Outputs<Value<U>> {}, ir, all_attr,
         Derivatives<U, RHO> {});
   }
   else
   {
      MixtureMassLocalQF<DIM> qf;
      R.AddDomainIntegrator<LocalQFBackend, kernels>(
         qf, inputs {}, Outputs<Value<U>> {}, ir, all_attr,
         Derivatives<U, RHO> {});
   }

   // State. rho differs per material and varies from element to element.
   ParGridFunction u_gf(&u_fes);
   FunctionCoefficient u_coef([](const Vector &x)
   {
      return std::sin(M_PI * x(0)) * std::cos(0.5 * M_PI * x(1)) + x(0) * x(1);
   });
   u_gf.ProjectCoefficient(u_coef);
   Vector u(u_fes.GetTrueVSize()), x(nfes.GetTrueVSize());
   u_gf.GetTrueDofs(u);
   nodes->GetTrueDofs(x);

   ParameterFunction rho(rho_space);
   for (int e = 0; e < pmesh.GetNE(); e++)
   {
      Vector c;
      pmesh.GetElementCenter(e, c);
      const real_t s = 1.0 + 0.3 * std::sin(2.0 * M_PI * c(0)) *
                       std::cos(M_PI * c(1));
      for (int j = offsets[nqp * e]; j < offsets[nqp * (e + 1)]; j++)
      {
         rho(j) = (1.0 + 0.25 * ids[j]) * s;
      }
   }

   // Exact identities hold up to round-off, central differences up to about
   // eps^(2/3) with the step above.
   const real_t tol_exact = 1e3 * eps;
   const real_t tol_fd = 1e3 * std::cbrt(eps * eps);

   const int n = u_fes.GetTrueVSize();
   bool pass = true;
   auto report = [&](const std::string &what, real_t error, real_t tol)
   {
      const bool ok = error <= tol;
      pass = pass && ok;
      if (myid == 0)
      {
         std::cout << std::left << std::setw(44) << what << std::right
                   << std::scientific << std::setprecision(3) << error
                   << (ok ? "  ok" : "  FAIL") << std::defaultfloat << "\n";
      }
   };

   // Residual for the differentiable inputs (u, rho).
   using state_t = std::array<Vector, 2>;
   auto residual = [&](const state_t &st, Vector &r)
   {
      MultiVector res{r};
      R.Mult(MultiVector{st[U], st[RHO], x}, res);
   };
   const state_t state{u, rho};

   // 1) Primal residual against MassIntegrator with the same sigma.
   {
      Vector r(n), r_ref(n);
      residual(state, r);

      MixtureCoefficient sigma(offsets, nqp, rho);
      ParBilinearForm a(&u_fes);
      a.AddDomainIntegrator(new MassIntegrator(sigma, &ir));
      a.Assemble();
      a.Finalize();
      std::unique_ptr<HypreParMatrix> A(a.ParallelAssemble());
      A->Mult(u, r_ref);

      r -= r_ref;
      report("|R - R_ref| / |R_ref|",
             std::sqrt(InnerProduct(comm, r, r) /
                       InnerProduct(comm, r_ref, r_ref)), tol_exact);
   }

   // 2) JVP vs FD and VJP vs JVP for each derivative.
   MultiVector state_mv{u, rho, x};
   Vector lambda(n);
   lambda.Randomize(1234 + myid);

   const std::array<const char *, 2> names{"u", "rho"};
   for (int id : {U, RHO})
   {
      auto dR = R.GetDerivative(id, state_mv);
      const int width = state[id].Size();
      MFEM_VERIFY(dR->Width() == width, "unexpected derivative width");

      Vector d(width);
      d.Randomize(77 + myid);

      // JVP
      Vector Jd(n);
      {
         MultiVector Jd_mv{Jd};
         dR->Mult(d, Jd_mv);
      }

      // Central finite differences of the residual
      state_t plus = state, minus = state;
      plus[id].Add(fd_eps, d);
      minus[id].Add(-fd_eps, d);
      Vector rp(n), rm(n), fd(n);
      residual(plus, rp);
      residual(minus, rm);
      subtract(1.0 / (2.0 * fd_eps), rp, rm, fd);

      Vector diff(Jd);
      diff -= fd;
      report(std::string("|dR/d") + names[id] + " d - FD| / |FD|",
             std::sqrt(InnerProduct(comm, diff, diff) /
                       InnerProduct(comm, fd, fd)), tol_fd);

      // VJP
      Vector JTl(width);
      {
         MultiVector l_mv{lambda}, JTl_mv{JTl};
         dR->MultTranspose(l_mv, JTl_mv);
      }
      const real_t lhs = InnerProduct(comm, lambda, Jd);
      const real_t rhs = InnerProduct(comm, JTl, d);
      report(std::string("|<l, dR/d") + names[id] + " d> - <dR/d" +
             names[id] + "^T l, d>| / |.|",
             std::abs(lhs - rhs) / std::abs(lhs), tol_exact);
   }

   if (myid == 0) { std::cout << (pass ? "\nPASSED" : "\nFAILED") << std::endl; }
   return pass ? 0 : 1;
}
