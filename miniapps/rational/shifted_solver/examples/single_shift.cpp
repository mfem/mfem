#include "legacy_shifted_solver.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{

mfem::real_t GlobalNorm(MPI_Comm communicator, const mfem::Vector &vector)
{
   return std::sqrt(mfem::InnerProduct(communicator, vector, vector));
}

}

int main(int argc, char *argv[])
{
   mfem::Mpi::Init(argc, argv);
   mfem::Hypre::Init();
   const int rank = mfem::Mpi::WorldRank();
   const char *device_name = "cpu";
   const char *preconditioner_name = "amg";
   bool dirichlet = false;
   int dimension = 2;
   int cells = 8;
   int order = 2;
   mfem::real_t shift = 0.5;
   mfem::real_t reaction = 1.0;
   hybrid::ShiftedSolverOptions solver_options;
   mfem::OptionsParser arguments(argc, argv);
   arguments.AddOption(&device_name, "-d", "--device", "MFEM device: cpu, cuda, hip.");
   arguments.AddOption(&dimension, "-dim", "--dimension", "Mesh dimension: 2 or 3.");
   arguments.AddOption(&cells, "-n", "--cells", "Elements in each coordinate direction.");
   arguments.AddOption(&order, "-o", "--order", "H1 polynomial order.");
   arguments.AddOption(&shift, "-s", "--shift", "Nonnegative mass-matrix shift.");
   arguments.AddOption(&reaction, "-r", "--reaction", "Positive reaction coefficient.");
   arguments.AddOption(&solver_options.relative_tolerance, "-tol", "--tolerance",
                       "PCG relative residual tolerance.");
   arguments.AddOption(&preconditioner_name, "-pc", "--preconditioner",
                       "Preconditioner: amg, p1-amg, or diagonal.");
   arguments.AddOption(&solver_options.chebyshev_degree, "-sd", "--smoother-degree",
                       "P1 V-cycle Chebyshev degree, from 1 to 5.");
   arguments.AddOption(&dirichlet, "-dbc", "--dirichlet", "-nbc", "--neumann",
                       "Impose zero Dirichlet values on the entire boundary.");
   arguments.Parse();
   if (!arguments.Good())
   {
      if (rank == 0) { arguments.PrintUsage(std::cerr); }
      return 1;
   }

   try
   {
      if (std::string(preconditioner_name) == "p1-amg")
      {
         solver_options.preconditioner = hybrid::ShiftedPreconditioner::P1AMGVcycle;
      }
      else if (std::string(preconditioner_name) == "diagonal")
      {
         solver_options.preconditioner = hybrid::ShiftedPreconditioner::Diagonal;
      }
      else if (std::string(preconditioner_name) != "amg")
      {
         throw std::invalid_argument(
            "Preconditioner must be amg, p1-amg, or diagonal.");
      }
      if ((dimension != 2 && dimension != 3) || cells < 1 || order < 1)
      {
         throw std::invalid_argument("Use dimension 2/3 and positive cells/order.");
      }
      mfem::Device device(device_name);
      mfem::Mesh serial_mesh = dimension == 2 ?
         mfem::Mesh::MakeCartesian2D(cells, cells, mfem::Element::QUADRILATERAL) :
         mfem::Mesh::MakeCartesian3D(cells, cells, cells,
                                     mfem::Element::HEXAHEDRON);
      mfem::ParMesh mesh(MPI_COMM_WORLD, serial_mesh);
      mfem::H1_FECollection collection(order, dimension);
      mfem::ParFiniteElementSpace space(&mesh, &collection);
      mfem::MatrixFunctionCoefficient diffusion(dimension,
         [dimension](const mfem::Vector &position, mfem::DenseMatrix &tensor)
      {
         tensor.SetSize(dimension);
         tensor = 0.0;
         tensor(0, 0) = 0.1 + 0.1 * position(0);
         tensor(1, 1) = 1.0 + 0.1 * position(1);
         tensor(0, 1) = tensor(1, 0) = 0.05;
         if (dimension == 3)
         {
            tensor(2, 2) = 0.4 + 0.1 * position(2);
            tensor(1, 2) = tensor(2, 1) = 0.03;
         }
      });
      hybrid::LegacyShiftedSolver solver(space, diffusion, reaction,
                                         solver_options);
      mfem::Array<int> essential_true_dofs;
      if (dirichlet)
      {
         mfem::Array<int> boundary_marker(mesh.bdr_attributes.Max());
         boundary_marker = 1;
         space.GetEssentialTrueDofs(boundary_marker, essential_true_dofs);
         solver.SetEssentialTrueDofs(essential_true_dofs);
      }
      solver.Assemble();
      solver.SetShift(shift);

      mfem::FunctionCoefficient exact_coefficient(
         [](const mfem::Vector &position)
      {
         return 1.0 + 0.2 * std::sin(7.0 * position(0)) +
                0.1 * std::cos(5.0 * position(1));
      });
      mfem::ParGridFunction exact_field(&space);
      exact_field.ProjectCoefficient(exact_coefficient);
      mfem::Vector exact_solution;
      exact_field.GetTrueDofs(exact_solution);
      exact_solution.UseDevice(true);
      exact_solution.SetSubVector(essential_true_dofs, 0.0);
      mfem::Vector true_load(space.GetTrueVSize());
      true_load.UseDevice(true);
      mfem::Vector true_solution;
      mfem::Vector error(space.GetTrueVSize());
      error.UseDevice(true);
      bool success = true;
      if (rank == 0)
      {
         std::cout << "rhs,true_dofs,shift,gpu,iterations,relative_residual,"
                      "relative_solution_error,assembly_seconds,setup_seconds,"
                      "solve_seconds,setups,preconditioner,coarse_true_dofs,"
                      "smoother_scaled_upper_bound,dirichlet\n";
      }
      for (int right_hand_side = 1; right_hand_side <= 2; ++right_hand_side)
      {
         solver.SetShift(shift);
         solver.SystemMatrix().Mult(exact_solution, true_load);
         const auto info = solver.Solve(true_load, true_solution);
         error = true_solution;
         error -= exact_solution;
         const mfem::real_t exact_norm = GlobalNorm(space.GetComm(), exact_solution);
         const mfem::real_t error_norm = GlobalNorm(space.GetComm(), error);
         const mfem::real_t relative_error = exact_norm > 0.0 ?
                                              error_norm / exact_norm : error_norm;
         success = success && info.converged && relative_error < 1e-8;
         if (rank == 0)
         {
            std::cout << std::setprecision(12) << right_hand_side << ','
                      << space.GlobalTrueVSize() << ',' << shift << ','
                      << solver.UsesGPU() << ',' << info.iterations << ','
                      << info.relative_residual << ',' << relative_error << ','
                      << solver.AssemblySeconds() << ',' << solver.SetupSeconds()
                      << ',' << info.solve_seconds << ',' << solver.SetupCount()
                      << ',' << preconditioner_name << ',' << solver.CoarseTrueSize()
                      << ',' << solver.SmootherEigenvalueUpperBound()
                      << ',' << dirichlet << '\n';
         }
         exact_solution *= 1.5;
      }
      return success ? 0 : 2;
   }
   catch (const std::exception &error)
   {
      if (rank == 0) { std::cerr << error.what() << '\n'; }
      return 1;
   }
}
