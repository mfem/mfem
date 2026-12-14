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

using namespace mfem;
using namespace mfem::future;

#ifdef MFEM_USE_ENZYME
using dscalar_t = real_t;
#else
using dscalar_t = dual<real_t, real_t>;
#endif

// Mass with the coefficient c given at the quadrature points
template <int DIM> struct point_mass_qf
{
   MFEM_HOST_DEVICE inline
   void operator()(const dscalar_t &u,
                   const real_t &c,
                   const tensor<real_t, DIM, DIM> &J,
                   const real_t &w,
                   dscalar_t &v) const
   {
      v = c * u * w * det(J);
   }
};

template <int DIM>
void parameter_space_mass(int p)
{
   CAPTURE(DIM, p);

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

   H1_FECollection fec(p, DIM);
   ParFiniteElementSpace pfes(&pmesh, &fec);
   const int tvsize = pfes.GetTrueVSize();

   // The coefficient at the points, read by Identity from a ParameterSpace
   QuadratureSpace qspace(pmesh, *ir);
   QuadratureFunction c(qspace);
   c.Randomize(2);
   UniformParameterSpace c_space(pmesh, *ir, 1);
   REQUIRE(c_space.GetTrueVSize() == c.Size());

   static constexpr int U = 0, C = 1, Coords = 2;
   const auto in_fds = std::vector
   {
      FieldDescriptor{ U, &pfes },
      FieldDescriptor{ C, &c_space },
      FieldDescriptor{ Coords, mfes }
   };
   const auto out_fds = std::vector{ FieldDescriptor{ U, &pfes } };

   DifferentiableOperator dop(in_fds, out_fds, pmesh);
   point_mass_qf<DIM> qfn;
   dop.AddDomainIntegrator<LocalQFBackend>(
      qfn, Inputs<Value<U>, Identity<C>, Gradient<Coords>, Weight> {},
      Outputs<Value<U>> {}, *ir, all_domain_attr);

   Vector X(tvsize), Y(tvsize), Z(tvsize), N;
   X.Randomize(1);
   nodes->GetTrueDofs(N);
   MultiVector MX{X, c, N}, MZ{Z};
   dop.Mult(MX, MZ);

   // Legacy mass with c as coefficient
   ParGridFunction x(&pfes), y(&pfes), z(&pfes);
   x.SetFromTrueDofs(X);
   QuadratureFunctionCoefficient cc(c);
   ParBilinearForm blf(&pfes);
   blf.AddDomainIntegrator(new MassIntegrator(cc, ir));
   blf.Assemble();
   blf.Finalize();
   blf.Mult(x, y);
   pfes.GetProlongationMatrix()->MultTranspose(y, Y);

   Y -= Z;
   z.SetFromTrueDofs(Y);
   ConstantCoefficient zero(0.0);
   REQUIRE(z.ComputeMaxError(zero) == MFEM_Approx(0.0));
}

TEST_CASE("dFEM Identity on a ParameterSpace 2D", "[Parallel][dFEM][GPU]")
{
   const auto p = GENERATE(1, 2, 3);
   parameter_space_mass<2>(p);
}

TEST_CASE("dFEM Identity on a ParameterSpace 3D", "[Parallel][dFEM][GPU]")
{
   const auto p = GENERATE(1, 2);
   parameter_space_mass<3>(p);
}

#endif // MFEM_USE_MPI
