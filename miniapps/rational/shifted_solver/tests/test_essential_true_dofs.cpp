#include "legacy_shifted_solver.hpp"

#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace
{

void Check(bool condition, const char *message)
{
   const int local_success = condition ? 1 : 0;
   int global_success = 0;
   MPI_Allreduce(&local_success, &global_success, 1, MPI_INT, MPI_MIN,
                 MPI_COMM_WORLD);
   if (!global_success) { throw std::runtime_error(message); }
}

template <typename Exception, typename Function>
void CheckThrows(Function function, const char *message)
{
   bool caught = false;
   try { function(); }
   catch (const Exception &) { caught = true; }
   Check(caught, message);
}

mfem::real_t Dot(const mfem::Vector &first, const mfem::Vector &second)
{
   return mfem::InnerProduct(MPI_COMM_WORLD, first, second);
}

mfem::real_t Norm(const mfem::Vector &vector)
{
   return std::sqrt(Dot(vector, vector));
}

mfem::Vector Field(mfem::ParFiniteElementSpace &space, mfem::real_t frequency)
{
   mfem::FunctionCoefficient coefficient([frequency](const mfem::Vector &position)
   {
      mfem::real_t value = 1.0;
      for (int axis = 0; axis < position.Size(); ++axis)
      {
         value += std::sin(frequency * (axis + 1.0) * position(axis));
      }
      return value;
   });
   mfem::ParGridFunction field(&space);
   field.ProjectCoefficient(coefficient);
   mfem::Vector result;
   field.GetTrueDofs(result);
   result.UseDevice(true);
   return result;
}

mfem::Array<int> BoundaryDofs(mfem::ParFiniteElementSpace &space)
{
   mfem::Array<int> marker(space.GetParMesh()->bdr_attributes.Max());
   marker = 1;
   mfem::Array<int> result;
   space.GetEssentialTrueDofs(marker, result);
   return result;
}

void CheckConstrainedCycle(mfem::ParFiniteElementSpace &space,
                           const mfem::HypreParMatrix &matrix,
                           const mfem::Array<int> &essential)
{
   hybrid::P1AMGVcycle cycle(space, 3, essential);
   cycle.SetOperator(matrix);
   const auto &prolongation = cycle.Prolongation();
   mfem::Vector coarse(prolongation.Width());
   mfem::Vector coarse_action(prolongation.Width());
   mfem::Vector expected_coarse(prolongation.Width());
   mfem::Vector fine(space.GetTrueVSize());
   mfem::Vector action(space.GetTrueVSize());
   coarse.UseDevice(true);
   coarse_action.UseDevice(true);
   expected_coarse.UseDevice(true);
   fine.UseDevice(true);
   action.UseDevice(true);
   coarse = 1.0;
   prolongation.Mult(coarse, fine);
   mfem::Vector constrained_values;
   fine.GetSubVector(essential, constrained_values);
   Check(Norm(constrained_values) == 0.0,
         "The P1 transfer does not preserve fine essential constraints.");
   matrix.Mult(fine, action);
   prolongation.MultTranspose(action, expected_coarse);
   expected_coarse.SetSubVector(cycle.EssentialCoarseTrueDofs(), 1.0);
   cycle.CoarseMatrix().Mult(coarse, coarse_action);
   coarse_action -= expected_coarse;
   Check(Norm(coarse_action) <= 3e-12 * Norm(expected_coarse),
         "The constrained coarse matrix is not Galerkin with identity rows.");

   auto first = Field(space, 3.1);
   auto second = Field(space, 8.7);
   mfem::Vector first_action(space.GetTrueVSize());
   mfem::Vector second_action(space.GetTrueVSize());
   first_action.UseDevice(true);
   second_action.UseDevice(true);
   cycle.Mult(first, first_action);
   cycle.Mult(second, second_action);
   const mfem::real_t first_energy = Dot(first, first_action);
   const mfem::real_t second_energy = Dot(second, second_action);
   Check(first_energy > 0.0 && second_energy > 0.0,
         "The constrained P1 cycle is not positive.");
   Check(std::abs(Dot(first, second_action) - Dot(second, first_action)) <
         2e-11 * std::sqrt(first_energy * second_energy),
         "The constrained P1 cycle is not symmetric.");
   add(0.3, first, -0.7, second, fine);
   cycle.Mult(fine, action);
   action.Add(-0.3, first_action);
   action.Add(0.7, second_action);
   Check(Norm(action) < 2e-11 * (Norm(first_action) + Norm(second_action)),
         "The constrained P1 cycle is not linear.");
   first.SetSubVector(essential, 0.0);
   cycle.Mult(first, first_action);
   first_action.GetSubVector(essential, constrained_values);
   Check(Norm(constrained_values) == 0.0,
         "The P1 cycle injected nonzero essential corrections.");
   matrix.Mult(second, action);
   const mfem::real_t initial_energy = Dot(second, action);
   cycle.FineSmoother().Mult(action, fine);
   subtract(second, fine, fine);
   matrix.Mult(fine, action);
   const mfem::real_t final_energy = Dot(fine, action);
   Check(final_energy >= 0.0 && final_energy < initial_energy,
         "Constrained fine smoothing did not contract the energy norm.");
}

template <typename Diffusion>
void CheckConstraints(mfem::ParFiniteElementSpace &space, Diffusion &diffusion,
                       const mfem::Array<int> &essential,
                       hybrid::ShiftedPreconditioner preconditioner)
{
   hybrid::ShiftedSolverOptions options;
   options.preconditioner = preconditioner;
   options.relative_tolerance = 1e-11;
   hybrid::LegacyShiftedSolver solver(space, diffusion, 0.7, options);
   mfem::Array<int> supplied;
   for (int index = essential.Size() - 1; index >= 0; --index)
   {
      supplied.Append(essential[index]);
      supplied.Append(essential[index]);
   }
   supplied.UseDevice(true);
   supplied.ReadWrite();
   solver.SetEssentialTrueDofs(supplied);
   supplied.HostWrite();
   supplied = -1;
   solver.Assemble();
   auto probe = Field(space, 4.3);
   mfem::Vector exact(probe);
   exact.UseDevice(true);
   exact.SetSubVector(essential, 0.0);
   mfem::Vector load(space.GetTrueVSize());
   mfem::Vector expected(space.GetTrueVSize());
   mfem::Vector difference(space.GetTrueVSize());
   load.UseDevice(true);
   expected.UseDevice(true);
   difference.UseDevice(true);
   mfem::Vector solution;
   int setups = 0;
   for (const mfem::real_t shift : {0.0, 0.4, 100.0})
   {
      solver.SetShift(shift);
      solver.SetShift(shift);
      Check(solver.SetupCount() == ++setups && solver.AssemblyCount() == 1,
            "Constrained shifted setup was not reused.");
      mfem::ConstantCoefficient reaction(0.7 + shift);
      mfem::ParBilinearForm reference(&space);
      reference.SetAssemblyLevel(mfem::AssemblyLevel::LEGACY);
      reference.AddDomainIntegrator(new mfem::DiffusionIntegrator(diffusion));
      reference.AddDomainIntegrator(new mfem::MassIntegrator(reaction));
      reference.Assemble(0);
      reference.Finalize(0);
      std::unique_ptr<mfem::HypreParMatrix> raw_matrix(reference.ParallelAssemble());
      raw_matrix->Mult(exact, expected);
      mfem::Vector essential_values;
      probe.GetSubVector(essential, essential_values);
      expected.SetSubVector(essential, essential_values);
      solver.SystemMatrix().Mult(probe, difference);
      difference -= expected;
      Check(Norm(difference) <= 3e-12 * Norm(expected),
            "Essential rows/columns or unit diagonals are incorrect.");

      raw_matrix->Mult(exact, load);
      load.SetSubVector(essential, 37.0);
      mfem::Vector original_load(load);
      original_load.UseDevice(true);
      for (int repetition = 0; repetition < 2; ++repetition)
      {
         const auto info = solver.Solve(load, solution);
         Check(info.converged, "The constrained shifted solve did not converge.");
         difference = solution;
         difference -= exact;
         Check(Norm(difference) < 5e-9 * (1.0 + Norm(exact)),
               "The constrained manufactured solution is incorrect.");
         solution.GetSubVector(essential, essential_values);
         Check(Norm(essential_values) == 0.0,
               "The solution does not have exact zero essential entries.");
         expected = load;
         expected.SetSubVector(essential, 0.0);
         solver.SystemMatrix().Mult(solution, difference);
         difference -= expected;
         Check(std::abs(Norm(difference) - info.absolute_residual) <=
               1e-13 * (1.0 + Norm(expected)),
               "Residual diagnostics do not use the constrained load.");
         difference = load;
         difference -= original_load;
         Check(Norm(difference) == 0.0, "Constraint handling modified the input load.");
      }
      load = 0.0;
      load.SetSubVector(essential, 9.0);
      const auto zero_info = solver.Solve(load, solution);
      Check(zero_info.converged && zero_info.iterations == 0 && Norm(solution) == 0.0,
            "An essential-only load did not return an immediate zero solution.");
      if (preconditioner == hybrid::ShiftedPreconditioner::P1AMGVcycle)
      {
         CheckConstrainedCycle(space, solver.SystemMatrix(), essential);
      }
   }
   mfem::ParBilinearForm mass_reference(&space);
   mass_reference.SetAssemblyLevel(mfem::AssemblyLevel::LEGACY);
   mass_reference.AddDomainIntegrator(new mfem::MassIntegrator);
   mass_reference.Assemble(0);
   mass_reference.Finalize(0);
   std::unique_ptr<mfem::HypreParMatrix> raw_mass(mass_reference.ParallelAssemble());
   raw_mass->Mult(probe, expected);
   solver.MassMatrix().Mult(probe, difference);
   difference -= expected;
   Check(Norm(difference) <= 2e-13 * Norm(expected),
         "Essential elimination modified the physical mass matrix.");
}

void CheckCase(int dimension, mfem::Element::Type element_type,
               hybrid::ShiftedPreconditioner preconditioner)
{
   mfem::Mesh serial = dimension == 2 ?
      mfem::Mesh::MakeCartesian2D(3, 3, element_type) :
      mfem::Mesh::MakeCartesian3D(2, 2, 2, element_type);
   mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
   mfem::H1_FECollection collection(3, dimension);
   mfem::ParFiniteElementSpace space(&mesh, &collection);
   auto essential = BoundaryDofs(space);
   mfem::FunctionCoefficient scalar([](const mfem::Vector &position)
   {
      return 0.2 + position(0) * position(0);
   });
   mfem::MatrixFunctionCoefficient tensor(dimension,
      [dimension](const mfem::Vector &position, mfem::DenseMatrix &value)
   {
      value.SetSize(dimension);
      value = 0.0;
      for (int axis = 0; axis < dimension; ++axis)
      {
         value(axis, axis) = 0.3 + axis + position(axis) * position(axis);
      }
      value(0, 1) = value(1, 0) = 0.05;
   });
   CheckConstraints(space, scalar, essential, preconditioner);
   CheckConstraints(space, tensor, essential, preconditioner);
   if (dimension == 2 && element_type == mfem::Element::QUADRILATERAL)
   {
      mfem::Array<int> selected;
      if (mfem::Mpi::WorldRank() == 0)
      {
         for (int dof = space.GetTrueVSize() - 1; dof >= 0; --dof)
         {
            if (essential.Find(dof) < 0) { selected.Append(dof); break; }
         }
      }
      CheckConstraints(space, tensor, selected, preconditioner);
      selected.SetSize(space.GetTrueVSize());
      for (int dof = 0; dof < selected.Size(); ++dof) { selected[dof] = dof; }
      CheckConstraints(space, tensor, selected, preconditioner);
      selected.SetSize(0);
      CheckConstraints(space, scalar, selected, preconditioner);
   }
}

void CheckLifecycle()
{
   mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(3, 3, mfem::Element::QUADRILATERAL);
   mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
   mfem::H1_FECollection collection(2, 2);
   mfem::ParFiniteElementSpace space(&mesh, &collection);
   mfem::ConstantCoefficient diffusion(1.0);
   hybrid::LegacyShiftedSolver solver(space, diffusion, 1.0);
   auto essential = BoundaryDofs(space);
   solver.SetEssentialTrueDofs(essential);
   solver.Assemble();
   solver.SetShift(0.5);
   for (const int invalid_index : {-1, space.GetTrueVSize()})
   {
      mfem::Array<int> invalid;
      if (mfem::Mpi::WorldRank() == 0) { invalid.Append(invalid_index); }
      CheckThrows<std::invalid_argument>([&]() { solver.SetEssentialTrueDofs(invalid); },
                                         "An invalid rank-local list was accepted.");
      Check(solver.SystemMatrix().Height() == space.GetTrueVSize(),
            "An invalid list destroyed the previous setup.");
   }
   solver.SetEssentialTrueDofs(essential);
   CheckThrows<std::logic_error>([&]() { solver.SetShift(0.5); },
                                  "Replacing constraints did not invalidate assembly.");
   solver.Assemble();
   solver.SetShift(0.5);
   mesh.UniformRefinement();
   space.Update();
   CheckThrows<std::logic_error>([&]() { solver.Assemble(); },
                                  "Stale essential DOFs survived mesh refinement.");
   essential = BoundaryDofs(space);
   solver.SetEssentialTrueDofs(essential);
   solver.Assemble();
   solver.SetShift(0.5);
   essential.SetSize(0);
   solver.SetEssentialTrueDofs(essential);
   solver.Assemble();
   solver.SetShift(0.5);
   mfem::Vector exact(space.GetTrueVSize());
   mfem::Vector load(space.GetTrueVSize());
   mfem::Vector solution;
   exact = 1.0;
   solver.MassMatrix().Mult(exact, load);
   load *= 1.5;
   const auto info = solver.Solve(load, solution);
   solution -= exact;
   Check(info.converged && Norm(solution) < 1e-8 * Norm(exact),
         "Clearing the list did not restore the Neumann constant mode.");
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
      for (const auto preconditioner : {hybrid::ShiftedPreconditioner::BoomerAMG,
                                       hybrid::ShiftedPreconditioner::P1AMGVcycle,
                                       hybrid::ShiftedPreconditioner::Diagonal})
      {
         CheckCase(2, mfem::Element::QUADRILATERAL, preconditioner);
         CheckCase(2, mfem::Element::TRIANGLE, preconditioner);
         CheckCase(3, mfem::Element::HEXAHEDRON, preconditioner);
         CheckCase(3, mfem::Element::TETRAHEDRON, preconditioner);
      }
      CheckLifecycle();
      if (mfem::Mpi::WorldRank() == 0)
      {
         std::cout << "Essential true-DOF tests passed on " << device_name << ".\n";
      }
      return 0;
   }
   catch (const std::exception &error)
   {
      if (mfem::Mpi::WorldRank() == 0) { std::cerr << error.what() << '\n'; }
      return 1;
   }
}
