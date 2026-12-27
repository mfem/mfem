#include "legacy_shifted_solver.hpp"
#include "../src/affine_shifted_matrix.hpp"

#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace
{

void Check(bool condition, const char *message)
{
   const int local_success = condition;
   int global_success = 0;
   MPI_Allreduce(&local_success, &global_success, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if (!global_success) { throw std::runtime_error(message); }
}

mfem::real_t Norm(const mfem::Vector &vector)
{
   return std::sqrt(mfem::InnerProduct(MPI_COMM_WORLD, vector, vector));
}

struct Storage
{
   explicit Storage(const mfem::HypreParMatrix &matrix)
      : matrix(&matrix)
   {
      HYPRE_Int remote_columns_count = 0;
      matrix.GetOffdColMap(column_map, remote_columns_count);
      local_rows = Pointer(matrix.GetDiagMemoryI());
      local_columns = Pointer(matrix.GetDiagMemoryJ());
      local_values = Pointer(matrix.GetDiagMemoryData());
      remote_rows = Pointer(matrix.GetOffdMemoryI());
      remote_columns = Pointer(matrix.GetOffdMemoryJ());
      remote_values = Pointer(matrix.GetOffdMemoryData());
      matrix.HypreRead();
   }

   template <typename Value>
   static const Value *Pointer(const mfem::Memory<Value> &memory)
   {
      return memory.Capacity() ?
         memory.Read(mfem::GetHypreMemoryClass(), memory.Capacity()) : nullptr;
   }

   void CheckUnchanged(const mfem::HypreParMatrix &current) const
   {
      const Storage other(current);
      Check(matrix == other.matrix && local_rows == other.local_rows &&
            local_columns == other.local_columns && local_values == other.local_values &&
            remote_rows == other.remote_rows && remote_columns == other.remote_columns &&
            remote_values == other.remote_values && column_map == other.column_map,
            "A shift change replaced matrix storage or its CSR graph.");
   }

   const mfem::HypreParMatrix *matrix;
   const HYPRE_Int *local_rows, *local_columns, *remote_rows, *remote_columns;
   const mfem::real_t *local_values, *remote_values;
   HYPRE_BigInt *column_map = nullptr;
};

std::unique_ptr<mfem::HypreParMatrix> Component(int stride, bool empty_first_rank)
{
   const int rank = mfem::Mpi::WorldRank();
   const int ranks = mfem::Mpi::WorldSize();
   const int local_size = empty_first_rank && rank == 0 ? 0 : 5;
   const HYPRE_BigInt global_size = 5 * (ranks - (empty_first_rank ? 1 : 0));
   std::vector<HYPRE_BigInt> partition(ranks + 1);
   for (int process = 0; process <= ranks; ++process)
   {
      partition[process] = 5 * (process - (empty_first_rank && process > 0 ? 1 : 0));
   }
   const auto *starts = partition.data() + (HYPRE_AssumedPartitionCheck() ? rank : 0);
   std::vector<int> offsets(local_size + 1, 0);
   std::vector<HYPRE_BigInt> columns;
   std::vector<mfem::real_t> values;
   for (int row = 0; row < local_size; ++row)
   {
      const HYPRE_BigInt global_row = partition[rank] + row;
      std::map<HYPRE_BigInt, mfem::real_t> entries;
      entries[global_row] = 4.0;
      entries[(global_row + stride) % global_size] = 0.25;
      entries[(global_row + global_size - stride) % global_size] = 0.25;
      for (const auto &entry : entries)
      {
         columns.push_back(entry.first);
         values.push_back(entry.second);
      }
      offsets[row + 1] = static_cast<int>(columns.size());
   }
   return std::make_unique<mfem::HypreParMatrix>(
      MPI_COMM_WORLD, local_size, global_size, global_size, offsets.data(),
      columns.data(), values.data(), starts, starts);
}

void CheckUnion(int constraints, bool empty_first_rank = false)
{
   auto stiffness = Component(1, empty_first_rank);
   auto mass = Component(2, empty_first_rank);
   mfem::Array<int> essential;
   if (constraints == 1 &&
       mfem::Mpi::WorldRank() == (empty_first_rank ? 1 : 0))
   {
      essential.Append(0);
   }
   if (constraints == 2)
   {
      for (int index = 0; index < stiffness->Height(); ++index) { essential.Append(index); }
   }
   hybrid::detail::AffineShiftedMatrix family(*stiffness, *mass, essential);
   if (constraints)
   {
      stiffness->EliminateBC(essential, mfem::Operator::DIAG_ONE);
      mass->EliminateBC(essential, mfem::Operator::DIAG_ZERO);
   }
   mfem::Vector probe(stiffness->Height()), expected(probe.Size()), work(probe.Size());
   mfem::Vector actual(probe.Size()), first_action(probe.Size());
   for (auto *vector : {&probe, &expected, &work, &actual, &first_action})
   {
      vector->UseDevice(true);
   }
   mfem::real_t *probe_values = probe.HostWrite();
   for (int index = 0; index < probe.Size(); ++index)
   {
      probe_values[index] = std::cos(index + 0.7 * mfem::Mpi::WorldRank());
   }
   family.Update(0.25);
   const Storage storage(family.Matrix());
   family.Matrix().Mult(probe, first_action);
   for (const mfem::real_t scale : {0.25, 1e8, 1e-8, 5.0, 1e100, 0.25})
   {
      family.Update(scale);
      storage.CheckUnchanged(family.Matrix());
      stiffness->Mult(probe, expected);
      mass->Mult(probe, work);
      expected.Add(scale, work);
      family.Matrix().Mult(probe, actual);
      actual -= expected;
      Check(Norm(actual) < 2e-13 * Norm(expected), "Union-pattern affine action is wrong.");
      family.Matrix().MultTranspose(probe, actual);
      actual -= expected;
      Check(Norm(actual) < 2e-13 * Norm(expected), "Cached transpose contains stale values.");
      const auto bound = family.ScaledRowSumBound();
      probe = 1.0;
      family.Matrix().Mult(probe, actual);
      actual /= family.Diagonal();
      Check(bound >= actual.Max() && std::isfinite(bound),
            "Cached spectral bound is below the exact nonnegative row sum.");
      probe_values = probe.HostWrite();
      for (int index = 0; index < probe.Size(); ++index)
      {
         probe_values[index] = std::cos(index + 0.7 * mfem::Mpi::WorldRank());
      }
   }
   family.Matrix().Mult(probe, actual);
   actual -= first_action;
   Check(Norm(actual) == 0.0, "Nonmonotone shifts accumulated numerical drift.");
}

void CheckP1Cache(int constraints)
{
   mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(3, 3, mfem::Element::QUADRILATERAL);
   mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
   mfem::H1_FECollection collection(3, 2);
   mfem::ParFiniteElementSpace space(&mesh, &collection);
   mfem::FunctionCoefficient diffusion([](const mfem::Vector &point)
   {
      return 0.1 + point(0) * point(0);
   });
   mfem::ParBilinearForm stiffness_form(&space), mass_form(&space);
   stiffness_form.AddDomainIntegrator(new mfem::DiffusionIntegrator(diffusion));
   mass_form.AddDomainIntegrator(new mfem::MassIntegrator);
   stiffness_form.Assemble(0);
   stiffness_form.Finalize(0);
   mass_form.Assemble(0);
   mass_form.Finalize(0);
   std::unique_ptr<mfem::HypreParMatrix> stiffness(stiffness_form.ParallelAssemble());
   std::unique_ptr<mfem::HypreParMatrix> mass(mass_form.ParallelAssemble());
   mfem::Array<int> essential;
   if (constraints == 1 && mfem::Mpi::WorldRank() == 0) { essential.Append(0); }
   if (constraints == 2)
   {
      for (int index = 0; index < space.GetTrueVSize(); ++index) { essential.Append(index); }
   }
   hybrid::detail::AffineShiftedMatrix family(*stiffness, *mass, essential);
   hybrid::P1AMGVcycle cached(space, 3, essential), reference(space, 3, essential);
   cached.SetOperatorPair(*stiffness, *mass);
   std::unique_ptr<Storage> coarse_storage;
   for (const mfem::real_t scale : {0.3, 1e8, 1e-4, 100.0, 0.3})
   {
      family.Update(scale);
      const auto bound = family.ScaledRowSumBound();
      cached.SetShiftedOperator(family.Matrix(), scale, family.Diagonal(), bound);
      reference.SetOperator(family.Matrix());
      if (!coarse_storage) { coarse_storage = std::make_unique<Storage>(cached.CoarseMatrix()); }
      coarse_storage->CheckUnchanged(cached.CoarseMatrix());
      Check(bound >= reference.ScaledEigenvalueUpperBound() * (1.0 - 1e-14),
            "Cached bound is smaller than the directly scanned row-sum bound.");
      mfem::Vector probe(cached.CoarseMatrix().Width());
      mfem::Vector expected(probe.Size()), actual(probe.Size());
      for (auto *vector : {&probe, &expected, &actual}) { vector->UseDevice(true); }
      mfem::real_t *values = probe.HostWrite();
      for (int index = 0; index < probe.Size(); ++index) { values[index] = std::cos(index + 0.2); }
      reference.CoarseMatrix().Mult(probe, expected);
      cached.CoarseMatrix().Mult(probe, actual);
      actual -= expected;
      Check(Norm(actual) <= 2e-12 * Norm(expected),
            "Cached coarse pair differs from per-shift Galerkin projection.");
      if (constraints == 2) { continue; }
      mfem::Vector error(space.GetTrueVSize()), load(error.Size()), correction(error.Size());
      for (auto *vector : {&error, &load, &correction}) { vector->UseDevice(true); }
      values = error.HostWrite();
      for (int index = 0; index < error.Size(); ++index) { values[index] = std::sin(index + 0.8); }
      error.SetSubVector(essential, 0.0);
      family.Matrix().Mult(error, load);
      const auto initial_energy = mfem::InnerProduct(MPI_COMM_WORLD, error, load);
      cached.FineSmoother().Mult(load, correction);
      error -= correction;
      family.Matrix().Mult(error, load);
      const auto final_energy = mfem::InnerProduct(MPI_COMM_WORLD, error, load);
      Check(final_energy >= 0.0 && final_energy < initial_energy,
            "The cached-bound Chebyshev smoother does not contract.");
   }
   cached.SetOperator(family.Matrix());
   Check(std::isfinite(cached.ScaledEigenvalueUpperBound()),
         "The standalone SetOperator fallback failed after cached use.");

   for (const auto mode : {hybrid::ShiftedPreconditioner::BoomerAMG,
                           hybrid::ShiftedPreconditioner::P1AMGVcycle,
                           hybrid::ShiftedPreconditioner::Diagonal})
   {
      hybrid::ShiftedSolverOptions options;
      options.preconditioner = mode;
      hybrid::LegacyShiftedSolver solver(space, diffusion, 0.3, options);
      solver.SetEssentialTrueDofs(essential);
      solver.Assemble();
      solver.SetShift(0.0);
      const Storage storage(solver.SystemMatrix());
      mfem::Vector probe(space.GetTrueVSize()), expected(probe.Size()), actual(probe.Size());
      for (auto *vector : {&probe, &expected, &actual}) { vector->UseDevice(true); }
      probe = 1.0;
      for (const mfem::real_t shift : {0.0, 1e8, 1e-8, 100.0, 0.0})
      {
         solver.SetShift(shift);
         storage.CheckUnchanged(solver.SystemMatrix());
         family.Update(0.3 + shift);
         family.Matrix().Mult(probe, expected);
         solver.SystemMatrix().Mult(probe, actual);
         actual -= expected;
         Check(Norm(actual) <= 2e-12 * Norm(expected),
               "Preconditioner setup changed the affine matrix entry ordering.");
         mfem::Vector solution;
         const auto result = solver.Solve(expected, solution);
         Check(result.converged, "A cached-shift solve did not converge.");
      }
      Check(solver.AssemblyCount() == 1 && solver.SetupCount() == 5,
            "Shift caching repeated assembly or failed to reuse an identical shift.");
   }
}

}

int main(int argc, char *argv[])
{
   mfem::Mpi::Init(argc, argv);
   mfem::Hypre::Init();
   const char *device_name = "cpu";
   mfem::OptionsParser arguments(argc, argv);
   arguments.AddOption(&device_name, "-d", "--device", "MFEM device.");
   arguments.Parse();
   if (!arguments.Good()) { return 1; }
   mfem::Device device(device_name);
   try
   {
      for (const int constraints : {0, 1, 2})
      {
         CheckUnion(constraints);
         if (mfem::Mpi::WorldSize() > 1) { CheckUnion(constraints, true); }
         CheckP1Cache(constraints);
      }
      if (mfem::Mpi::WorldRank() == 0) { std::cout << "Shift cache tests passed.\n"; }
   }
   catch (const std::exception &error)
   {
      std::cerr << error.what() << '\n';
      return 1;
   }
   return 0;
}
