#include "mfem.hpp"
#include "sec73_pmultigrid.hpp"
#include "sec73_smoothers.hpp"
#include "../examples/sec73_pilot_roots.hpp"
#include "fem/qfunction_random.hpp"
#include "../../../performance/white_noise_cholesky_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace
{

std::unique_ptr<mfem::HypreParMatrix> AssembleReference(
   mfem::ParFiniteElementSpace &space, mfem::BilinearFormIntegrator *integrator)
{
   mfem::ParBilinearForm form(&space);
   form.SetAssemblyLevel(mfem::AssemblyLevel::LEGACY);
   form.AddDomainIntegrator(integrator);
   form.Assemble();
   form.Finalize();
   return std::unique_ptr<mfem::HypreParMatrix>(form.ParallelAssemble());
}

constexpr double tolerance = 1e-12;
constexpr std::uint64_t replay_seed = (std::uint64_t{73} << 32) + 19;

double RelativeError(double squared_difference, double squared_reference)
{
   if (!std::isfinite(squared_difference) || !std::isfinite(squared_reference) ||
       squared_reference <= 0.0)
   {
      return std::numeric_limits<double>::infinity();
   }
   return std::sqrt(squared_difference / squared_reference);
}

double GramError(const mfem::DenseMatrix &root, const mfem::DenseMatrix &mass)
{
   mfem::DenseMatrix gram(mass.Height());
   mfem::MultABt(root, root, gram);
   gram -= mass;
   if (gram.CheckFinite() || mass.CheckFinite())
   {
      return std::numeric_limits<double>::infinity();
   }
   return RelativeError(gram.FNorm2(), mass.FNorm2());
}

void GatherOwnedRows(mfem::DenseMatrix &columns, MPI_Comm comm)
{
   MPI_Allreduce(MPI_IN_PLACE, columns.Data(), columns.TotalSize(),
                 MPI_DOUBLE, MPI_SUM, comm);
}

bool MatchesPhiloxSlots(const mfem::Vector &normals, int rank, std::uint64_t draw)
{
   const double *actual = normals.HostRead();
   const double two_pi = 2.0 * std::acos(-1.0);
   auto uniform = [](std::uint32_t word) { return std::ldexp(word + 0.5, -32); };
   auto matches = [](double value, double expected)
   {
      return std::abs(value - expected) <= 16 * std::numeric_limits<double>::epsilon()
             * std::max(1.0, std::abs(expected));
   };
   for (int entry = 0; entry < normals.Size(); entry += 2)
   {
      const auto block = mfem::internal::Philox4x32(
                            std::uint32_t(entry / 2), std::uint32_t(rank),
                            std::uint32_t(draw), std::uint32_t(draw >> 32),
                            std::uint32_t(replay_seed), std::uint32_t(replay_seed >> 32));
      const auto pair = std::polar(std::sqrt(-2.0 * std::log(uniform(block.words[0]))),
                                   two_pi * uniform(block.words[1]));
      if (!matches(actual[entry], pair.real()) ||
          (entry + 1 < normals.Size() && !matches(actual[entry + 1], pair.imag())))
      {
         std::cerr << "Philox slot mismatch: rank=" << rank << ", draw=" << draw
                   << ", pair=" << entry / 2 << '\n';
         return false;
      }
   }
   return true;
}

bool SameBits(const mfem::Vector &left, const mfem::Vector &right)
{
   return left.Size() == right.Size() &&
          std::memcmp(left.HostRead(), right.HostRead(), left.Size() * sizeof(mfem::real_t)) == 0;
}

template <typename Generate, typename AssembleLocal>
void CheckRandomDraws(const char *name, mfem::ParFiniteElementSpace &space,
                      mfem::Vector &normals, mfem::ParLinearForm &load,
                      Generate generate, AssembleLocal assemble_local)
{
   auto require = [&](bool local_ok, const char *message)
   {
      int ok = local_ok;
      MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, space.GetComm());
      if (!ok) { throw std::runtime_error(std::string(name) + ": " + message); }
   };
   mfem::Vector true_load(space.GetTrueVSize());
   auto draw = [&](std::uint64_t sample)
   {
      generate(sample);
      require(MatchesPhiloxSlots(normals, space.GetMyRank(), sample),
              "generated normals do not match their assigned Philox slots");
      assemble_local();
      load.ParallelAssemble(true_load);
      require(true_load.CheckFinite() == 0, "nonfinite assembled load");
   };

   constexpr std::uint64_t first_draw = 11;
   constexpr std::uint64_t other_draw = first_draw + (std::uint64_t{1} << 32);
   require(normals.Size() == space.GetFE(0)->GetDof(), "wrong patch normal count");
   draw(first_draw);
   const mfem::Vector saved_normals(normals), saved_load(true_load);
   draw(other_draw);
   require(!SameBits(true_load, saved_load), "new draw did not change the assembled load");
   draw(first_draw);
   require(SameBits(normals, saved_normals), "normal buffer did not replay bitwise");
   require(SameBits(true_load, saved_load), "assembled true load did not replay bitwise");
   if (space.GetMyRank() == 0)
   {
      std::cout << name << ": verified " << 2 * space.GetNRanks() * normals.Size()
                << " assigned Philox normal slots; normals and true load replay bitwise\n";
   }
}

template <typename Generate, typename AssembleLocal>
void CheckLoadRoot(const char *name, mfem::ParFiniteElementSpace &space,
                   mfem::Vector &normals, mfem::ParLinearForm &load,
                   Generate generate, AssembleLocal assemble_local,
                   const mfem::DenseMatrix &element_mass, const mfem::DenseMatrix &true_mass)
{
   const int rank = space.GetMyRank();
   const int ranks = space.GetNRanks();
   const int first = static_cast<int>(space.GetMyTDofOffset());
   const int inputs = normals.Size();
   mfem::Array<int> element_dofs;
   space.GetElementDofs(0, element_dofs);
   mfem::DenseMatrix element_root(element_dofs.Size(), inputs);
   mfem::DenseMatrix true_root(true_mass.Height(), ranks * inputs);
   true_root = 0.0;
   mfem::Vector true_load(space.GetTrueVSize());
   for (int owner = 0; owner < ranks; ++owner)
   {
      for (int column = 0; column < inputs; ++column)
      {
         normals = 0.0;
         if (rank == owner) { normals.HostReadWrite()[column] = 1.0; }
         assemble_local();
         if (rank == owner)
         {
            load.GetSubVector(element_dofs, element_root.GetColumn(column));
         }
         load.ParallelAssemble(true_load);
         std::copy_n(true_load.HostRead(), true_load.Size(),
                     true_root.GetColumn(owner * inputs + column) + first);
      }
   }
   GatherOwnedRows(true_root, space.GetComm());
   double element_error = GramError(element_root, element_mass);
   MPI_Allreduce(MPI_IN_PLACE, &element_error, 1, MPI_DOUBLE, MPI_MAX, space.GetComm());
   const double true_error = GramError(true_root, true_mass);
   if (rank == 0)
   {
      std::cout << name << " relative Gram errors: worst element = " << element_error
                << ", assembled = " << true_error << '\n';
   }
   if (!(element_error <= tolerance && true_error <= tolerance))
   {
      throw std::runtime_error("Load Gram matrix does not match the reference mass.");
   }
   CheckRandomDraws(name, space, normals, load, generate, assemble_local);
}

void CheckLoadRoots(mfem::ParFiniteElementSpace &space,
                    const mfem::IntegrationRule &rule,
                    const mfem::IntegrationRule &ref_rule,
                    const mfem::DenseMatrix &true_mass)
{
   const auto &element = *space.GetFE(0);
   auto &physical = *space.GetElementTransformation(0);
   mfem::DenseMatrix element_mass;
   mfem::MassIntegrator(&ref_rule).AssembleElementMatrix(element, physical, element_mass);

   mfem::QuadratureSpace quadrature(*space.GetParMesh(), rule);
   mfem::QuadratureFunction quad_normals(quadrature);
   const auto stream = std::uint32_t(space.GetMyRank());
   mfem::ParLinearForm quad_load(&space);
   using Kernel = mfem::QuadratureWhiteNoiseLFIntegrator::TensorKernel;
   auto *staged = new mfem::QuadratureWhiteNoiseLFIntegrator(space, quad_normals,
                                                             Kernel::Staged);
   staged->UseBasisCache(true);
   quad_load.AddDomainIntegrator(staged);
   MFEM_VERIFY(quad_load.SupportsDevice(), "Expected the fast tensor assembly path.");
   quad_load.UseFastAssembly(true);
   CheckLoadRoot("Q (staged quadrature)", space, quad_normals, quad_load,
                 [&](std::uint64_t draw) { mfem::FillGaussian(quad_normals, replay_seed, stream, draw); },
                 [&] { quad_load.Assemble(); }, element_mass, true_mass);

   const int dofs = element.GetDof();
   mfem::Vector lower;
   mfem::internal::AssembleCholeskyMass(space, rule, lower);
   mfem::internal::FactorCholeskyHost(lower, dofs, space.GetNE());
   const auto *restriction = space.GetElementRestriction(mfem::ElementDofOrdering::NATIVE);
   mfem::Vector dense_normals(dofs), element_load(dofs);
   mfem::ParLinearForm dense_load(&space);
   CheckLoadRoot("D (dense Cholesky)", space, dense_normals, dense_load,
                 [&](std::uint64_t draw)
   {
      mfem::internal::FillGaussianVector(replay_seed, stream, draw, dense_normals);
   }, [&]
   {
      mfem::internal::ApplyCholesky(lower, dense_normals, element_load, dofs, 1);
      restriction->MultTranspose(element_load, dense_load);
   }, element_mass, true_mass);
}

struct PartialLevel
{
   const mfem::IntegrationRule &rule;
   mfem::ConstantCoefficient reaction{4.0};
   mfem::ParBilinearForm form;
   mfem::OperatorPtr op{mfem::Operator::ANY_TYPE};

   explicit PartialLevel(mfem::ParFiniteElementSpace &space)
      : rule(mfem::IntRules.Get(mfem::Geometry::CUBE, 2 * space.GetOrder(0) + 1)),
        form(&space)
   {
      const int side = space.GetOrder(0) + 1;
      MFEM_VERIFY(rule.GetNPoints() == side * side * side,
                  "Expected p+1 Gauss points per axis for the load and PA operator.");
      form.SetAssemblyLevel(mfem::AssemblyLevel::PARTIAL);
      form.AddDomainIntegrator(new mfem::DiffusionIntegrator(&rule));
      form.AddDomainIntegrator(new mfem::MassIntegrator(reaction, &rule));
      form.Assemble();
      mfem::Array<int> no_essential_dofs;
      form.FormSystemMatrix(no_essential_dofs, op);
   }
};

const mfem::IntegrationRule &ReferenceRule(const mfem::ParFiniteElementSpace &space)
{
   return mfem::IntRules.Get(mfem::Geometry::CUBE, 2 * space.GetOrder(0) + 3);
}

struct ReferenceForms
{
   std::unique_ptr<mfem::HypreParMatrix> stiffness, mass;

   explicit ReferenceForms(mfem::ParFiniteElementSpace &space)
      : stiffness(AssembleReference(space, new mfem::DiffusionIntegrator(&ReferenceRule(space)))),
        mass(AssembleReference(space, new mfem::MassIntegrator(&ReferenceRule(space)))) { }
};

double ReferenceOperatorError(mfem::ParFiniteElementSpace &space, const mfem::Operator &actual,
                              const ReferenceForms &forms, mfem::DenseMatrix *true_mass = nullptr,
                              const mfem::Vector *row_sums = nullptr)
{
   const HYPRE_BigInt global_size = space.GlobalTrueVSize();
   const int local_size = space.GetTrueVSize();
   const HYPRE_BigInt first = space.GetMyTDofOffset();
   mfem::Vector basis(local_size), difference(local_size);
   mfem::Vector reference(local_size), mass_column(local_size);
   if (true_mass)
   {
      true_mass->SetSize(static_cast<int>(global_size));
      *true_mass = 0.0;
   }
   double squared_norms[2] = {};
   for (HYPRE_BigInt column = 0; column < global_size; ++column)
   {
      basis = 0.0;
      if (column >= first && column < first + local_size)
      {
         basis(static_cast<int>(column - first)) = 1.0;
      }
      actual.Mult(basis, difference);
      forms.stiffness->Mult(basis, reference);
      if (row_sums)
      {
         for (int row = 0; row < local_size; ++row) { mass_column(row) = (*row_sums)(row) * basis(row); }
      }
      else { forms.mass->Mult(basis, mass_column); }
      if (true_mass)
      {
         std::copy_n(mass_column.HostRead(), local_size,
                     true_mass->GetColumn(static_cast<int>(column)) + first);
      }
      reference.Add(4.0, mass_column);
      difference -= reference;
      squared_norms[0] += difference * difference;
      squared_norms[1] += reference * reference;
   }
   MPI_Allreduce(MPI_IN_PLACE, squared_norms, 2, MPI_DOUBLE, MPI_SUM, space.GetComm());
   if (true_mass) { GatherOwnedRows(*true_mass, space.GetComm()); }
   return RelativeError(squared_norms[0], squared_norms[1]);
}

void CheckTransfer(mfem::ParFiniteElementSpace &coarse, mfem::ParFiniteElementSpace &fine,
                   const mfem::Operator &fine_operator)
{
   mfem::TrueTransferOperator prolongation(coarse, fine);
   mfem::RAPOperator galerkin(prolongation, fine_operator, prolongation);
   const double relative_error = ReferenceOperatorError(coarse, galerkin, ReferenceForms(coarse));

   mfem::Vector coarse_constant(coarse.GetTrueVSize()), fine_error(fine.GetTrueVSize());
   coarse_constant = 1.0;
   prolongation.Mult(coarse_constant, fine_error);
   fine_error -= 1.0;
   double constant_error = fine_error.CheckFinite() ? std::numeric_limits<double>::infinity()
                           : fine_error.Normlinf();
   MPI_Allreduce(MPI_IN_PLACE, &constant_error, 1, MPI_DOUBLE, MPI_MAX, coarse.GetComm());
   if (coarse.GetMyRank() == 0)
   {
      std::cout << "Q" << fine.GetOrder(0) << " -> Q" << coarse.GetOrder(0)
                << ": relative Galerkin error = " << relative_error
                << ", max constant interpolation error = " << constant_error << '\n';
   }
   if (!(relative_error <= tolerance && constant_error <= tolerance))
   {
      throw std::runtime_error("p-transfer failed the Galerkin or constant-mode check.");
   }
}

void CheckDensePilotRoot(MPI_Comm comm, int degree)
{
   mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(2, 2, 2, mfem::Element::HEXAHEDRON, 1., 1., 1., false);
   for (int vertex = 0; vertex < serial.GetNV(); ++vertex)
   {
      auto *point = serial.GetVertex(vertex);
      if (point[0] == 0.5 && point[1] == 0.5 && point[2] == 0.5) { point[0] += 0.125; }
   }
   const int partition[] = {0, 1, 0, 1, 0, 1, 0, 1};
   mfem::ParMesh mesh(comm, serial, partition);
   mfem::H1_FECollection collection(degree, 3, mfem::BasisType::GaussLobatto);
   mfem::ParFiniteElementSpace space(&mesh, &collection);
   const auto &rule = mfem::IntRules.Get(mfem::Geometry::CUBE, 2*degree+1);
   sec73::DenseRoot root(space, rule, replay_seed);
   mfem::Vector actual(space.GetTrueVSize()), expected(actual.Size());
   root.Draw(37, actual);
   const int count = space.GetTypicalFE()->GetDof();
   mfem::Vector normals(count*space.GetNE());
   mfem::internal::FillGaussianVector(replay_seed, space.GetMyRank(), 37, normals);
   mfem::ParLinearForm local(&space);
   local = 0.0;
   mfem::Array<int> indices;
   mfem::DenseMatrix physical_mass;
   mfem::MassIntegrator mass(&ReferenceRule(space));
   for (int element = 0; element < space.GetNE(); ++element)
   {
      mass.AssembleElementMatrix(*space.GetFE(element), *space.GetElementTransformation(element), physical_mass);
      mfem::CholeskyFactors factor(physical_mass.Data());
      MFEM_VERIFY(factor.Factor(count), "Physical mass is not positive definite.");
      mfem::Vector values(normals.GetData()+element*count, count);
      factor.LMult(count, 1, values.GetData());
      space.GetElementDofs(element, indices);
      local.AddElementVector(indices, values);
   }
   local.ParallelAssemble(expected);
   actual -= expected;
   const double error = RelativeError(mfem::InnerProduct(comm, actual, actual), mfem::InnerProduct(comm, expected, expected));
   if (!(error <= tolerance)) { throw std::runtime_error("Dense load on warped hexes differs from physical element reference."); }
}

void CheckPatch(MPI_Comm comm, int degree)
{
   CheckDensePilotRoot(comm, degree);
   mfem::Mesh serial_mesh = mfem::Mesh::MakeCartesian3D(
                               2, 1, 1, mfem::Element::HEXAHEDRON);
   const int partition[] = {0, 1};
   mfem::ParMesh mesh(comm, serial_mesh, partition);
   mfem::H1_FECollection collection(degree, 3, mfem::BasisType::GaussLobatto);
   mfem::ParFiniteElementSpace space(&mesh, &collection);
   const HYPRE_BigInt global_size = space.GlobalTrueVSize();
   const int side = degree + 1;
   int valid_patch = mesh.GetNE() == 1 && mesh.GetNSharedFaces() == 1 &&
                     space.GetVSize() == side * side * side &&
                     global_size == (2 * degree + 1) * side * side;
   MPI_Allreduce(MPI_IN_PLACE, &valid_patch, 1, MPI_INT, MPI_MIN, comm);
   if (!valid_patch)
   {
      throw std::runtime_error("Invalid two-hex shared-face patch or true-DOF layout.");
   }

   PartialLevel partial(space);
   const ReferenceForms reference(space);
   mfem::DenseMatrix true_mass;
   const double relative_error = ReferenceOperatorError(space, *partial.op, reference, &true_mass);
   if (mfem::Mpi::Root())
   {
      std::cout << "Q" << degree << " two-hex patch: " << global_size
                << " true-DOF columns; relative Frobenius error = " << relative_error << '\n';
   }
   if (!(relative_error <= tolerance))
   {
      throw std::runtime_error("Partial assembly does not match the reference K + 4M.");
   }
   CheckLoadRoots(space, partial.rule, ReferenceRule(space), true_mass);
   CheckSec73Cycles(partial.form, *partial.op, *reference.stiffness, *reference.mass);

   if (degree == 1)
   {
      for (int base_degree : {1, 2, 3})
      {
         hybrid::Sec73CoarseComponents components(mesh, base_degree, false), lumped(mesh, base_degree, true);
         auto &base = components.Space();
         const ReferenceForms base_reference(base);
         mfem::Vector ones(base.GetTrueVSize()), row_sums(ones.Size());
         ones = 1.0;
         base_reference.mass->Mult(ones, row_sums);
         if (!(ReferenceOperatorError(base, *components.ShiftedMatrix(), base_reference) <= tolerance &&
               ReferenceOperatorError(base, *lumped.ShiftedMatrix(), base_reference, nullptr, &row_sums) <= tolerance))
         {
            throw std::runtime_error("Assembled coarse shift differs from independent stiffness plus consistent or row-lumped mass.");
         }
      }
      return;
   }
   mfem::H1_FECollection base_collection(1, 3, mfem::BasisType::GaussLobatto);
   mfem::ParFiniteElementSpace base(&mesh, &base_collection);
   if (degree > 2)
   {
      mfem::H1_FECollection middle_collection(degree / 2, 3, mfem::BasisType::GaussLobatto);
      mfem::ParFiniteElementSpace middle(&mesh, &middle_collection);
      PartialLevel middle_partial(middle);
      CheckTransfer(middle, space, *partial.op);
      CheckTransfer(base, middle, *middle_partial.op);
      CheckSec73Smoothers(middle_partial.form, *middle_partial.op);
   }
   CheckTransfer(base, space, *partial.op);
   CheckSec73Smoothers(partial.form, *partial.op);
}

}

int main(int argc, char *argv[])
{
   mfem::Mpi::Init(argc, argv);
   if (mfem::Mpi::WorldSize() != 2)
   {
      if (mfem::Mpi::Root()) { std::cerr << "This test requires exactly two MPI ranks.\n"; }
      return 1;
   }
   mfem::Hypre::Init();
   mfem::Device device("cpu");
   int degree = 1;
   mfem::OptionsParser options(argc, argv);
   options.AddOption(&degree, "-o", "--order", "Section 7.3 polynomial degree (1, 2, 4, 6 or 8).");
   options.Parse();
   if (!options.Good() || !hybrid::Sec73SupportedOrder(degree))
   {
      if (mfem::Mpi::Root()) { options.PrintUsage(std::cerr); }
      return 1;
   }
   try { CheckPatch(MPI_COMM_WORLD, degree); }
   catch (const std::exception &error)
   {
      if (mfem::Mpi::Root()) { std::cerr << error.what() << '\n'; }
      return 1;
   }
   return 0;
}
