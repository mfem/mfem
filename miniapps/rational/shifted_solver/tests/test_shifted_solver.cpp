#include "legacy_shifted_solver.hpp"

#include <cmath>
#include <iostream>
#include <limits>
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

mfem::real_t GlobalNorm(const mfem::Vector &vector)
{
   return std::sqrt(mfem::InnerProduct(MPI_COMM_WORLD, vector, vector));
}

mfem::Vector ExactSolution(mfem::ParFiniteElementSpace &space)
{
   mfem::FunctionCoefficient coefficient([](const mfem::Vector &position)
   {
      mfem::real_t value = 0.3;
      for (int axis = 0; axis < position.Size(); ++axis)
      {
         value += std::sin((axis + 2.0) * 2.3 * position(axis));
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

std::unique_ptr<mfem::HypreParMatrix> ReferenceMatrix(
   mfem::ParFiniteElementSpace &space, mfem::MatrixCoefficient &diffusion,
   mfem::real_t reaction, mfem::real_t shift)
{
   mfem::ConstantCoefficient shifted_reaction(reaction + shift);
   mfem::ParBilinearForm reference_form(&space);
   reference_form.SetAssemblyLevel(mfem::AssemblyLevel::LEGACY);
   reference_form.AddDomainIntegrator(new mfem::DiffusionIntegrator(diffusion));
   reference_form.AddDomainIntegrator(new mfem::MassIntegrator(shifted_reaction));
   reference_form.Assemble(0);
   reference_form.Finalize(0);
   return std::unique_ptr<mfem::HypreParMatrix>(reference_form.ParallelAssemble());
}

void CheckSolve(hybrid::LegacyShiftedSolver &solver,
                mfem::ParFiniteElementSpace &space,
                mfem::MatrixCoefficient &diffusion, mfem::real_t reaction,
                mfem::real_t shift)
{
   solver.SetShift(shift);
   const int setups = solver.SetupCount();
   solver.SetShift(shift);
   Check(solver.SetupCount() == setups, "The same shift rebuilt solver setup.");
   auto reference = ReferenceMatrix(space, diffusion, reaction, shift);
   mfem::Vector exact = ExactSolution(space);
   mfem::Vector true_load(space.GetTrueVSize());
   mfem::Vector difference(space.GetTrueVSize());
   true_load.UseDevice(true);
   difference.UseDevice(true);
   reference->Mult(exact, true_load);
   solver.SystemMatrix().Mult(exact, difference);
   difference -= true_load;
   Check(GlobalNorm(difference) / GlobalNorm(true_load) < 2e-13,
         "Shifted operator differs from independent combined assembly.");
   mfem::Vector original_load(true_load);
   original_load.UseDevice(true);
   mfem::Vector solution;
   for (int repetition = 0; repetition < 2; ++repetition)
   {
      const auto info = solver.Solve(true_load, solution);
      if (!info.converged && mfem::Mpi::WorldRank() == 0)
      {
         std::cerr << "Failed shift=" << shift << " repetition=" << repetition
                   << " iterations=" << info.iterations
                   << " relative_residual=" << info.relative_residual << '\n';
      }
      Check(info.converged, "Manufactured shifted solve did not converge.");
      Check(info.relative_residual < 1e-11, "True residual is too large.");
      difference = solution;
      difference -= exact;
      Check(GlobalNorm(difference) / GlobalNorm(exact) < 5e-9,
            "Manufactured solution error is too large.");
      difference = true_load;
      difference -= original_load;
      Check(GlobalNorm(difference) == 0.0, "Solve changed its input load.");
      true_load *= -1.7;
      original_load *= -1.7;
      exact *= -1.7;
   }
   Check(solver.SetupCount() == setups, "Solves rebuilt the preconditioner.");
   true_load = 0.0;
   solution = 123.0;
   const auto zero_info = solver.Solve(true_load, solution);
   Check(zero_info.converged && zero_info.iterations == 0 &&
         zero_info.relative_residual == 0.0 && GlobalNorm(solution) == 0.0,
         "Zero load did not produce an immediate zero solution.");

   exact = 1.0;
   solver.MassMatrix().Mult(exact, true_load);
   true_load *= reaction + shift;
   const auto constant_info = solver.Solve(true_load, solution);
   difference = solution;
   difference -= exact;
   Check(constant_info.converged &&
         GlobalNorm(difference) / GlobalNorm(exact) < 5e-9,
         "Neumann constant mode or mass-matrix shift is incorrect.");
}

void CheckScaledLoads(hybrid::ShiftedPreconditioner preconditioner)
{
   auto serial = mfem::Mesh::MakeCartesian2D(2, 2, mfem::Element::QUADRILATERAL);
   mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
   mfem::H1_FECollection collection(1, 2);
   mfem::ParFiniteElementSpace space(&mesh, &collection);
   mfem::ConstantCoefficient diffusion(1.0);
   hybrid::ShiftedSolverOptions options;
   options.preconditioner = preconditioner;
   options.absolute_tolerance = 1e-230;
   hybrid::LegacyShiftedSolver solver(space, diffusion, 1.0, options);
   solver.Assemble();
   solver.SetShift(0.0);

   mfem::Vector exact = ExactSolution(space);
   mfem::Vector load(exact.Size()), scaled_load(exact.Size()), solution, residual(exact.Size());
   solver.SystemMatrix().Mult(exact, load);
   const mfem::real_t load_norm = GlobalNorm(load);
   for (mfem::real_t scale : {1e-200, 1e200, 1.0})
   {
      scaled_load = load;
      scaled_load *= scale;
      const auto info = solver.Solve(scaled_load, solution);
      solver.SystemMatrix().Mult(solution, residual);
      residual -= scaled_load;
      residual /= scale;
      const mfem::real_t relative = GlobalNorm(residual) / load_norm;
      Check(info.converged && info.iterations > 0 && relative <= options.relative_tolerance,
            "PCG failed to solve the rescaled load to the requested tolerance.");
      Check(std::abs(relative - info.relative_residual) <= 1e-15 &&
            std::abs(relative - info.absolute_residual / scale / load_norm) <= 1e-15,
            "Residual diagnostics are not in the original load's units.");
      solution /= scale;
      solution -= exact;
      Check(GlobalNorm(solution) / GlobalNorm(exact) < 1e-9,
            "Rescaling the load changed the solution.");
   }
   scaled_load = load;
   scaled_load *= 1e-250;
   const auto info = solver.Solve(scaled_load, solution);
   Check(info.converged && info.iterations == 0 && info.relative_residual == 1.0 &&
         std::abs(info.absolute_residual / 1e-250 / load_norm - 1.0) < 1e-14 &&
         GlobalNorm(solution) == 0.0, "Absolute tolerance must be in the original units.");
}

mfem::real_t ScalarDiffusionValue(const mfem::Vector &position, mfem::real_t time)
{
   mfem::real_t value = 0.7 + 0.3 * time;
   for (int axis = 0; axis < position.Size(); ++axis)
   {
      value += (axis + 1.0) * position(axis) * position(axis);
   }
   return value;
}

void CheckScalarCoefficients(mfem::ParFiniteElementSpace &space,
                             const hybrid::ShiftedSolverOptions &options)
{
   const int dimension = space.GetParMesh()->SpaceDimension();
   const mfem::real_t reaction = 1.3;
   mfem::DenseMatrix identity(dimension);
   identity = 0.0;
   for (int axis = 0; axis < dimension; ++axis) { identity(axis, axis) = 1.0; }
   mfem::ConstantCoefficient constant_diffusion(0.6);
   mfem::MatrixFunctionCoefficient constant_tensor(identity, constant_diffusion);
   hybrid::LegacyShiftedSolver constant_solver(space, constant_diffusion,
                                               reaction, options);
   constant_solver.Assemble();
   for (const mfem::real_t shift : {0.0, 0.4, 8.0})
   {
      CheckSolve(constant_solver, space, constant_tensor, reaction, shift);
   }
   Check(constant_solver.AssemblyCount() == 1 &&
         constant_solver.SetupCount() == 3,
         "Scalar shift changes did not reuse element assembly.");
   constant_diffusion.constant = 1.7;
   constant_solver.Assemble();
   CheckThrows<std::logic_error>([&]() { constant_solver.SystemMatrix(); },
                                  "Scalar reassembly retained the old shift.");
   CheckSolve(constant_solver, space, constant_tensor, reaction, 0.4);
   Check(constant_solver.AssemblyCount() == 2 &&
         constant_solver.SetupCount() == 4,
         "Scalar coefficient reassembly lost setup accounting.");

   mfem::real_t reference_time = 0.25;
   mfem::FunctionCoefficient varying_diffusion(ScalarDiffusionValue);
   varying_diffusion.SetTime(reference_time);
   mfem::MatrixFunctionCoefficient varying_tensor(dimension,
      [dimension, &reference_time](const mfem::Vector &position,
                                   mfem::DenseMatrix &tensor)
   {
      tensor.SetSize(dimension);
      tensor = 0.0;
      const mfem::real_t value = ScalarDiffusionValue(position, reference_time);
      for (int axis = 0; axis < dimension; ++axis)
      {
         tensor(axis, axis) = value;
      }
   });
   hybrid::LegacyShiftedSolver varying_solver(space, varying_diffusion,
                                              reaction, options);
   varying_solver.Assemble();
   Check(varying_diffusion.GetTime() == reference_time,
         "Scalar assembly changed the caller's coefficient time.");
   for (const mfem::real_t shift : {0.0, 0.4, 8.0})
   {
      CheckSolve(varying_solver, space, varying_tensor, reaction, shift);
   }
   reference_time = 0.75;
   varying_diffusion.SetTime(reference_time);
   varying_solver.Assemble();
   Check(varying_diffusion.GetTime() == reference_time,
         "Scalar reassembly changed the caller's coefficient time.");
   CheckSolve(varying_solver, space, varying_tensor, reaction, 0.4);
   Check(varying_solver.AssemblyCount() == 2 && varying_solver.SetupCount() == 4,
         "Time-dependent scalar reassembly lost setup accounting.");
}

void CheckDiagonalStep(hybrid::LegacyShiftedSolver &solver,
                        const mfem::Vector &load, const mfem::Vector &solution)
{
   mfem::Vector diagonal(load.Size());
   solver.SystemMatrix().GetDiag(diagonal);
   mfem::Vector expected(load.Size());
   expected.UseDevice(true);
   const mfem::real_t *diagonal_values = diagonal.HostRead();
   const mfem::real_t *load_values = load.HostRead();
   mfem::real_t *expected_values = expected.HostWrite();
   bool positive_diagonal = true;
   for (int row = 0; row < load.Size(); ++row)
   {
      positive_diagonal = positive_diagonal &&
         std::isfinite(diagonal_values[row]) && diagonal_values[row] > 0.0;
      expected_values[row] = load_values[row] / diagonal_values[row];
   }
   Check(positive_diagonal, "The shifted diagonal must be finite and positive.");
   mfem::Vector action(load.Size());
   action.UseDevice(true);
   solver.SystemMatrix().Mult(expected, action);
   const mfem::real_t step =
      mfem::InnerProduct(MPI_COMM_WORLD, load, expected) /
      mfem::InnerProduct(MPI_COMM_WORLD, expected, action);
   expected *= step;
   mfem::Vector difference(solution);
   difference.UseDevice(true);
   difference -= expected;
   Check(GlobalNorm(difference) < 1e-12 * GlobalNorm(expected),
         "The first PCG iterate does not use the shifted inverse diagonal.");
}

void CheckCase(int dimension, mfem::Element::Type element_type, int order,
               hybrid::ShiftedPreconditioner preconditioner)
{
   if (mfem::Mpi::WorldRank() == 0)
   {
      std::cout << "Case dimension=" << dimension << " element=" << element_type
                << " order=" << order << " p1-amg="
                << (preconditioner == hybrid::ShiftedPreconditioner::P1AMGVcycle)
                << " diagonal="
                << (preconditioner == hybrid::ShiftedPreconditioner::Diagonal)
                << std::endl;
   }
   mfem::Mesh serial_mesh = dimension == 2 ?
      mfem::Mesh::MakeCartesian2D(4, 4, element_type) :
      mfem::Mesh::MakeCartesian3D(2, 2, 2, element_type);
   mfem::ParMesh mesh(MPI_COMM_WORLD, serial_mesh);
   mfem::H1_FECollection collection(order, dimension);
   mfem::ParFiniteElementSpace space(&mesh, &collection);
   mfem::real_t material_scale = 1.0;
   mfem::MatrixFunctionCoefficient diffusion(dimension,
      [dimension, &material_scale](const mfem::Vector &position,
                                  mfem::DenseMatrix &tensor)
   {
      tensor.SetSize(dimension);
      for (int row = 0; row < dimension; ++row)
      {
         for (int column = 0; column < dimension; ++column)
         {
            tensor(row, column) = material_scale *
               (0.2 + position(row)) * (0.2 + position(column));
         }
         tensor(row, row) += material_scale * (0.2 + row);
      }
   });
   const mfem::real_t reaction = 1.3;
   hybrid::ShiftedSolverOptions options;
   options.relative_tolerance = 1e-11;
   options.preconditioner = preconditioner;
   hybrid::LegacyShiftedSolver solver(space, diffusion, reaction, options);
   CheckThrows<std::logic_error>([&]() { solver.SetShift(0.0); },
                                  "SetShift accepted an unassembled operator.");
   solver.Assemble();
   CheckThrows<std::logic_error>([&]() { solver.SystemMatrix(); },
                                  "SystemMatrix accepted a missing shift.");
   CheckThrows<std::invalid_argument>([&]() { solver.SetShift(-1.0); },
                                       "A negative shift was accepted.");
   CheckThrows<std::invalid_argument>([&]()
   {
      solver.SetShift(std::numeric_limits<mfem::real_t>::quiet_NaN());
   }, "A NaN shift was accepted.");
   for (const mfem::real_t shift : {0.0, 0.4, 8.0})
   {
      CheckSolve(solver, space, diffusion, reaction, shift);
   }
   Check(solver.AssemblyCount() == 1 && solver.SetupCount() == 3,
         "Changing shifts reassembled elements or lost setup accounting.");
   if (preconditioner == hybrid::ShiftedPreconditioner::P1AMGVcycle)
   {
      Check(solver.CoarseTrueSize() > 0 &&
            solver.CoarseTrueSize() <= space.GlobalTrueVSize() &&
            solver.SmootherEigenvalueUpperBound() >= 1.0,
            "Invalid P1 coarse-space or smoother diagnostics.");
   }
   else
   {
      Check(solver.CoarseTrueSize() == 0 &&
            solver.SmootherEigenvalueUpperBound() == 0.0,
            "A non-P1 preconditioner reported P1 hierarchy diagnostics.");
   }

   material_scale = 2.0;
   solver.Assemble();
   CheckSolve(solver, space, diffusion, reaction, 0.4);
   Check(solver.AssemblyCount() == 2 && solver.SetupCount() == 4,
         "Reassembly did not invalidate the old shifted system.");

   mfem::DenseMatrix constant_tensor(dimension);
   constant_tensor = 0.0;
   for (int axis = 0; axis < dimension; ++axis)
   {
      constant_tensor(axis, axis) = 0.1 + axis;
   }
   constant_tensor(0, 1) = constant_tensor(1, 0) = 0.05;
   mfem::MatrixConstantCoefficient constant_diffusion(constant_tensor);
   hybrid::LegacyShiftedSolver constant_solver(space, constant_diffusion,
                                               reaction, options);
   constant_solver.Assemble();
   CheckSolve(constant_solver, space, constant_diffusion, reaction, 0.7);

   CheckScalarCoefficients(space, options);

   if (dimension == 2 && element_type == mfem::Element::QUADRILATERAL &&
       order == 2)
   {
      hybrid::ShiftedSolverOptions limited_options;
      limited_options.preconditioner = preconditioner;
      limited_options.maximum_iterations = 1;
      limited_options.relative_tolerance = 1e-14;
      hybrid::LegacyShiftedSolver limited_solver(space, diffusion, reaction,
                                                 limited_options);
      limited_solver.Assemble();
      limited_solver.SetShift(0.2);
      mfem::Vector exact = ExactSolution(space);
      mfem::Vector load(space.GetTrueVSize());
      mfem::Vector solution;
      limited_solver.SystemMatrix().Mult(exact, load);
      const auto limited_info = limited_solver.Solve(load, solution);
      Check(!limited_info.converged && limited_info.iterations == 1,
            "An unconverged solve was not reported correctly.");
      Check(HYPRE_GetError() == 0,
            "Expected nonconvergence left a stale hypre error flag.");

      if (preconditioner == hybrid::ShiftedPreconditioner::Diagonal)
      {
         CheckDiagonalStep(limited_solver, load, solution);
         limited_solver.SetShift(1e4);
         limited_solver.SystemMatrix().Mult(exact, load);
         const auto shifted_info = limited_solver.Solve(load, solution);
         Check(shifted_info.iterations == 1,
               "The large-shift diagonal solve did not take one PCG step.");
         CheckDiagonalStep(limited_solver, load, solution);
      }

      mesh.UniformRefinement();
      space.Update();
      CheckThrows<std::logic_error>([&]() { solver.SetShift(0.4); },
                                     "A stale finite-element space was accepted.");
      solver.Assemble();
      CheckSolve(solver, space, diffusion, reaction, 0.4);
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
      for (const auto preconditioner : {hybrid::ShiftedPreconditioner::BoomerAMG,
                                       hybrid::ShiftedPreconditioner::P1AMGVcycle,
                                       hybrid::ShiftedPreconditioner::Diagonal})
      {
         CheckScaledLoads(preconditioner);
         for (const int order : {1, 2, 3})
         {
            CheckCase(2, mfem::Element::QUADRILATERAL, order, preconditioner);
            CheckCase(2, mfem::Element::TRIANGLE, order, preconditioner);
            CheckCase(3, mfem::Element::HEXAHEDRON, order, preconditioner);
            CheckCase(3, mfem::Element::TETRAHEDRON, order, preconditioner);
         }
      }
      if (mfem::Mpi::WorldRank() == 0)
      {
         std::cout << "Shifted solver tests passed on " << device_name << ".\n";
      }
      return 0;
   }
   catch (const std::exception &error)
   {
      if (mfem::Mpi::WorldRank() == 0) { std::cerr << error.what() << '\n'; }
      return 1;
   }
}
