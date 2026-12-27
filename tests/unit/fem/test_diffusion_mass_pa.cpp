#include "mfem.hpp"
#include "unit_tests.hpp"

#include <cmath>
#include <limits>

using namespace mfem;

namespace
{

constexpr real_t tolerance = 4096 * std::numeric_limits<real_t>::epsilon();

Mesh NodalMesh(int dimension, int nx, int ny, int nz)
{
   Mesh mesh = dimension == 2 ?
               Mesh::MakeCartesian2D(nx, ny, Element::QUADRILATERAL, true) :
               Mesh::MakeCartesian3D(nx, ny, nz, Element::HEXAHEDRON);
   mesh.SetCurvature(2);
   return mesh;
}

Mesh DistortedMesh(int dimension, int nx = 2, int ny = 1, int nz = 1)
{
   Mesh mesh = NodalMesh(dimension, nx, ny, nz);
   mesh.Transform([](const Vector &point, Vector &mapped)
   {
      mapped(0) = point(0) + 0.12 * point(1) * (point(0) + point(1));
      mapped(1) = point(1) + 0.08 * point(0) * (1.0 - point(1));
      if (point.Size() == 3)
      {
         mapped(0) += 0.09 * point(1) * point(2);
         mapped(1) += 0.07 * point(0) * point(2);
         mapped(2) = point(2) + 0.13 * point(0) * (point(1) + point(2));
      }
   });
   return mesh;
}

real_t Diffusivity(const Vector &point)
{
   return 1.2 + 0.4 * point(0) * point(1) +
          (point.Size() == 3 ? 0.3 * point(2) : 0.0);
}

real_t SignedReaction(const Vector &point)
{
   return 4.0 * (point(0) - 0.65) + 0.5 * std::sin(7.0 * point(1)) +
          (point.Size() == 3 ? 0.6 * point(2) : 0.0);
}

void CheckVector(const char *operation, const Vector &actual,
                 const Vector &expected)
{
   INFO(operation);
   REQUIRE(actual.Size() == expected.Size());
   Vector difference(actual);
   difference -= expected;
   REQUIRE(difference.CheckFinite() == 0);
   REQUIRE(difference.Normlinf() <= tolerance * (1 + expected.Normlinf()));
}

}

TEST_CASE("DiffusionMassIntegrator accumulates into element vectors",
          "[DiffusionMassIntegrator][PartialAssembly][NativePA]")
{
   const int dimension = GENERATE(2, 3);
   const int order = GENERATE(2, 3, 4, 5, 6, 8);
   const int q1d = order + GENERATE(1, 2);
   CAPTURE(dimension, order, q1d);

   Mesh mesh = DistortedMesh(dimension);
   H1_FECollection collection(order, dimension);
   FiniteElementSpace space(&mesh, &collection);
   const FiniteElement &element = *space.GetFE(0);
   const auto &rule = IntRules.Get(element.GetGeomType(), 2 * q1d - 1);
   const auto &map = element.GetDofToQuad(rule, DofToQuad::TENSOR);
   REQUIRE(map.ndof == order + 1);
   REQUIRE(map.nqpt == q1d);

   FunctionCoefficient diffusion(Diffusivity), reaction(SignedReaction);
   DiffusionIntegrator stiffness(diffusion, &rule);
   MassIntegrator mass(reaction, &rule);
   DiffusionMassIntegrator fused(diffusion, reaction, &rule);
   stiffness.AssemblePA(space);
   mass.AssemblePA(space);
   fused.AssemblePA(space);

   Vector input(mesh.GetNE() * element.GetDof()), initial(input.Size());
   input.Randomize(17);
   input.ReadWrite();
   initial.Randomize(31);
   auto check_add = [&](const char *operation, auto apply)
   {
      INFO(operation);
      Vector expected(initial), actual(initial);
      expected.ReadWrite();
      actual.ReadWrite();
      apply(stiffness, expected);
      apply(mass, expected);
      apply(fused, actual);
      if (Device::Allows(Backend::DEVICE_MASK))
      {
         REQUIRE(actual.GetMemory().DeviceIsValid());
      }
      CheckVector(operation, actual, expected);
   };
   check_add("AddMultPA", [&](auto &integ, Vector &out)
   {
      integ.AddMultPA(input, out);
   });
   check_add("AddMultTransposePA", [&](auto &integ, Vector &out)
   {
      integ.AddMultTransposePA(input, out);
   });
   check_add("AssembleDiagonalPA", [](auto &integ, Vector &out)
   {
      integ.AssembleDiagonalPA(out);
   });
}

TEST_CASE("DiffusionMassIntegrator matches split PA at 2197 true DOFs",
          "[DiffusionMassIntegrator][PartialAssembly][NativePA]")
{
   const int order = GENERATE(4, 6);
   const int cells = order == 4 ? 3 : 2;
   CAPTURE(order, cells);
   Mesh mesh = DistortedMesh(3, cells, cells, cells);
   H1_FECollection collection(order, 3);
   FiniteElementSpace space(&mesh, &collection);
   REQUIRE(space.GetTrueVSize() == 2197);

   const auto &rule = IntRules.Get(Geometry::CUBE, 2 * order + 1);
   FunctionCoefficient diffusion(Diffusivity), reaction(SignedReaction);
   BilinearForm fused(&space), split(&space);
   fused.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   split.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   fused.AddDomainIntegrator(new DiffusionMassIntegrator(diffusion, reaction,
                                                         &rule));
   split.AddDomainIntegrator(new DiffusionIntegrator(diffusion, &rule));
   split.AddDomainIntegrator(new MassIntegrator(reaction, &rule));
   fused.Assemble();
   split.Assemble();

   const Array<int> no_essential_dofs;
   OperatorHandle fused_op, split_op;
   fused.FormSystemMatrix(no_essential_dofs, fused_op);
   split.FormSystemMatrix(no_essential_dofs, split_op);
   Vector input(space.GetTrueVSize());
   Vector actual(input.Size()), expected(input.Size());
   input.Randomize(67);
   input.ReadWrite();
   fused_op->Mult(input, actual);
   split_op->Mult(input, expected);
   CheckVector("true-DOF Mult", actual, expected);
}

TEST_CASE("DiffusionMassIntegrator integrates a linear field at the device tile limit",
          "[DiffusionMassIntegrator][PartialAssembly][NativePA]")
{
   constexpr int width = 14, order = width-1, rule_order = 2*width-3;
   IntegrationRules lobatto(0, Quadrature1D::GaussLobatto);
   const auto &rule = lobatto.Get(Geometry::CUBE, rule_order);
   const auto &line = lobatto.Get(Geometry::SEGMENT, rule_order);
   Mesh mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
   H1_FECollection collection(order, 3, BasisType::GaussLobatto);
   FiniteElementSpace space(&mesh, &collection);
   ConstantCoefficient diffusion(2), mass(-3);
   DiffusionMassIntegrator fused(diffusion, mass, &rule);
   fused.AssemblePA(space);

   const auto &maps = space.GetFE(0)->GetDofToQuad(rule, DofToQuad::TENSOR);
   REQUIRE(maps.ndof == width);
   REQUIRE(maps.nqpt == width);
   const auto *grad = maps.G.HostRead();
   real_t stiffness[width] = {};
   for (int dof = 0; dof < width; ++dof)
   {
      for (int point = 0; point < width; ++point)
      {
         const real_t deriv = grad[point + width*dof];
         stiffness[dof] += line.IntPoint(point).weight*deriv*deriv;
      }
   }
   const int size = space.GetVSize();
   Vector field(size), expected(size), expected_diag(size), action(size), diag(size);
   for (int index = 0; index < size; ++index)
   {
      const int dx = index % width, dy = index / width % width, dz = index / (width*width);
      const real_t wx = line.IntPoint(dx).weight, wy = line.IntPoint(dy).weight;
      const real_t wz = line.IntPoint(dz).weight, weight = wx*wy*wz;
      field(index) = line.IntPoint(dx).x;
      expected(index) = mass.constant*weight*field(index) +
                        diffusion.constant*wy*wz*((dx == width-1) - (dx == 0));
      expected_diag(index) = mass.constant*weight + diffusion.constant*
                             (stiffness[dx]*wy*wz + wx*stiffness[dy]*wz + wx*wy*stiffness[dz]);
   }
   action = 0.0;
   diag = 0.0;
   fused.AddMultPA(field, action);
   fused.AssembleDiagonalPA(diag);
   CheckVector("14-wide linear-field action", action, expected);
   CheckVector("14-wide collocated diagonal", diag, expected_diag);
}

TEST_CASE("DiffusionMassIntegrator matches full assembly on curved elements",
          "[DiffusionMassIntegrator][PartialAssembly]")
{
   const int dimension = GENERATE(2, 3);
   const bool use_default = GENERATE(false, true);
   const int order = use_default ? 2 : (dimension == 2 ? 6 : 4);
   CAPTURE(dimension, order, use_default);

   Mesh mesh = DistortedMesh(dimension);
   H1_FECollection collection(order, dimension);
   FiniteElementSpace space(&mesh, &collection);
   const FiniteElement &element = *space.GetFE(0);
   const auto &trans = *space.GetElementTransformation(0);
   const IntegrationRule &rule =
      use_default ? MassIntegrator::GetRule(element, element, trans) :
      IntRules.Get(element.GetGeomType(), 2 * order - 1);
   if (use_default)
   {
      REQUIRE(rule.GetNPoints() !=
              DiffusionIntegrator::GetRule(element, element).GetNPoints());
   }

   FunctionCoefficient diffusion(Diffusivity), reaction(SignedReaction);
   BilinearForm full(&space), partial(&space);
   full.AddDomainIntegrator(new DiffusionIntegrator(diffusion, &rule));
   full.AddDomainIntegrator(new MassIntegrator(reaction, &rule));
   full.ComputeElementMatrices();
   full.Assemble();
   full.Finalize();

   auto *fused = new DiffusionMassIntegrator(diffusion, reaction,
                                             use_default ? nullptr : &rule);
   partial.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   partial.AddDomainIntegrator(fused);
   for (int cell = 0; cell < mesh.GetNE(); ++cell)
   {
      CAPTURE(cell);
      DenseMatrix actual, expected;
      full.ComputeElementMatrix(cell, expected);
      auto &cell_trans = *space.GetElementTransformation(cell);
      fused->AssembleElementMatrix(*space.GetFE(cell), cell_trans, actual);
      REQUIRE(actual.Height() == expected.Height());
      REQUIRE(actual.Width() == expected.Width());
      actual -= expected;
      REQUIRE(actual.CheckFinite() == 0);
      REQUIRE(actual.MaxMaxNorm() <= tolerance * (1 + expected.MaxMaxNorm()));
   }

   partial.Assemble();
   Vector input(space.GetVSize()), actual(input.Size()), expected(input.Size());
   input.Randomize(43);
   partial.Mult(input, actual);
   full.SpMat().Mult(input, expected);
   CheckVector("Mult", actual, expected);
   partial.MultTranspose(input, actual);
   full.SpMat().MultTranspose(input, expected);
   CheckVector("MultTranspose", actual, expected);
   partial.AssembleDiagonal(actual);
   full.SpMat().GetDiag(expected);
   CheckVector("AssembleDiagonal", actual, expected);

   input = 1.0;
   partial.Mult(input, actual);
   full.SpMat().Mult(input, expected);
   CheckVector("reaction on a constant field", actual, expected);
}

TEST_CASE("DiffusionMassIntegrator reassembles constant coefficients",
          "[DiffusionMassIntegrator][PartialAssembly][NativePA]")
{
   const int dimension = GENERATE(2, 3);
   const int order = GENERATE(4, 6);
   CAPTURE(dimension, order);
   IntegrationRules lobatto(0, Quadrature1D::GaussLobatto);
   Mesh mesh = DistortedMesh(dimension);
   REQUIRE(mesh.GetNodes() != nullptr);
   H1_FECollection collection(order, dimension);
   FiniteElementSpace space(&mesh, &collection);
   const auto geometry = space.GetFE(0)->GetGeomType();
   const auto &rule = IntRules.Get(geometry, 2 * order + 1);

   ConstantCoefficient diffusion(1.5), reaction(2.0);
   BilinearForm partial(&space);
   partial.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   auto *fused = new DiffusionMassIntegrator(diffusion, reaction, &rule);
   partial.AddDomainIntegrator(fused);
   Vector input(space.GetVSize()), actual(input.Size()), expected(input.Size());
   input.Randomize(53);

   auto check_reassembly = [&](const char *stage, const IntegrationRule &ir)
   {
      CAPTURE(stage, diffusion.constant, reaction.constant);
      partial.Assemble();
      BilinearForm split(&space);
      split.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      split.AddDomainIntegrator(new DiffusionIntegrator(diffusion, &ir));
      split.AddDomainIntegrator(new MassIntegrator(reaction, &ir));
      split.Assemble();

      split.Mult(input, expected);
      partial.Mult(input, actual);
      CheckVector("constant-coefficient Mult", actual, expected);
      split.AssembleDiagonal(expected);
      partial.AssembleDiagonal(actual);
      CheckVector("constant-coefficient AssembleDiagonal", actual, expected);
   };
   check_reassembly("initial", rule);
   diffusion.constant = 0.75;
   reaction.constant = -3.5;
   check_reassembly("changed coefficients", rule);
   mesh.Transform([](const Vector &point, Vector &mapped)
   {
      mapped = point;
      mapped(0) = 1.2 * point(0) + 0.2 * point(1);
   });
   check_reassembly("changed geometry", rule);
   const auto &custom_rule = lobatto.Get(geometry, 2 * order + 1);
   REQUIRE(custom_rule.GetNPoints() > rule.GetNPoints());
   fused->SetIntegrationRule(custom_rule);
   check_reassembly("changed tensor rule", custom_rule);
}

TEST_CASE("DiffusionMassIntegrator reassembles device-current quadrature values",
          "[DiffusionMassIntegrator][PartialAssembly][NativePA]")
{
   constexpr int order = 4;
   Mesh mesh = DistortedMesh(3);
   H1_FECollection collection(order, 3);
   FiniteElementSpace space(&mesh, &collection);
   const auto &rule = IntRules.Get(Geometry::CUBE, 2 * order + 1);
   QuadratureSpace quadrature(mesh, rule);
   QuadratureFunction values(quadrature);
   QuadratureFunctionCoefficient diffusion(values);
   ConstantCoefficient reaction(-0.75);
   DiffusionMassIntegrator fused(diffusion, reaction, &rule);

   Vector input(space.GetNE() * space.GetFE(0)->GetDof());
   input.Randomize(71);
   Vector before(input.Size()), after(input.Size());
   auto check = [&](const char *stage, Vector &actual)
   {
      INFO(stage);
      const bool on_device = Device::Allows(Backend::DEVICE_MASK);
      if (on_device)
      {
         REQUIRE(values.GetMemory().DeviceIsValid());
         REQUIRE_FALSE(values.GetMemory().HostIsValid());
      }
      fused.AssemblePA(space);
      if (on_device) { REQUIRE_FALSE(values.GetMemory().HostIsValid()); }

      DiffusionIntegrator stiffness(diffusion, &rule);
      MassIntegrator mass(reaction, &rule);
      stiffness.AssemblePA(space);
      mass.AssemblePA(space);
      Vector expected(input.Size());
      expected = 0.0;
      actual = 0.0;
      stiffness.AddMultPA(input, expected);
      mass.AddMultPA(input, expected);
      fused.AddMultPA(input, actual);
      CheckVector("quadrature-coefficient AddMultPA", actual, expected);
   };

   values.Randomize(73);
   values += 1.0;
   check("initial assembly", before);
   values *= 2.0;
   check("updated quadrature values", after);
   after -= before;
   REQUIRE(after.Normlinf() > tolerance * (1 + before.Normlinf()));
}

#ifdef MFEM_USE_EXCEPTIONS
TEST_CASE("DiffusionMassIntegrator rejects invalid Jacobians during reassembly",
          "[DiffusionMassIntegrator][PartialAssembly][NativePA]")
{
   const int dimension = GENERATE(2, 3);
   const real_t scale = GENERATE(real_t(-1), real_t(0),
                                 std::numeric_limits<real_t>::quiet_NaN());
   const bool variable = GENERATE(false, true);
   CAPTURE(dimension, scale, variable);
   IntegrationRules lobatto(0, Quadrature1D::GaussLobatto);
   Mesh mesh = NodalMesh(dimension, 2, 1, 1);
   H1_FECollection collection(2, dimension);
   FiniteElementSpace space(&mesh, &collection);
   ConstantCoefficient diffusion(1.0), constant_reaction(-1.0);
   FunctionCoefficient signed_reaction(SignedReaction);
   Coefficient &reaction = variable ? static_cast<Coefficient&>(signed_reaction)
                           : constant_reaction;
   const auto &rule = (variable ? lobatto : IntRules).Get(
                         space.GetFE(0)->GetGeomType(), 7);
   DiffusionMassIntegrator fused(diffusion, reaction, &rule);
   fused.AssemblePA(space);
   mesh.Transform([scale](const Vector &point, Vector &mapped)
   {
      mapped = point;
      const real_t offset = point(0) - 0.5;
      mapped(0) = offset <= 0.0 ? offset : scale * offset;
   });
   REQUIRE_THROWS_WITH(fused.AssemblePA(space),
                       Catch::Matchers::Contains("invalid Jacobian"));
}
#endif

#ifdef MFEM_USE_MPI
TEST_CASE("DiffusionMassIntegrator PA with an empty element partition",
          "[DiffusionMassIntegrator][PartialAssembly][Parallel]")
{
   if (Mpi::WorldSize() != 2) { return; }

   Mesh serial = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL, true);
   const int partition[] = {0};
   ParMesh mesh(MPI_COMM_WORLD, serial, partition);
   H1_FECollection collection(1, 2);
   ParFiniteElementSpace space(&mesh, &collection);
   const int owned = Mpi::WorldRank() == 0 ? 1 : 0;
   const int layout_ok = mesh.GetNE() == owned &&
                         space.GetVSize() == 4 * owned && !mesh.GetNodes();
   int all_ok;
   MPI_Allreduce(&layout_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   REQUIRE(all_ok == 1);

   ConstantCoefficient diffusion(3.0), reaction(-2.0);
   for (bool ensure_nodes : {false, true})
   {
      CAPTURE(ensure_nodes);
      if (ensure_nodes) { mesh.EnsureNodes(); }
      ParBilinearForm partial(&space);
      partial.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      partial.AddDomainIntegrator(new DiffusionMassIntegrator(diffusion,
                                                             reaction));
      partial.Assemble();
      Vector ones(space.GetVSize()), residual(ones.Size());
      ones = 1.0;
      partial.Mult(ones, residual);
      residual -= reaction.constant / 4.0;
      const real_t error_sq = InnerProduct(MPI_COMM_WORLD, residual, residual);
      REQUIRE(error_sq <= tolerance * tolerance);
   }
}
#endif
