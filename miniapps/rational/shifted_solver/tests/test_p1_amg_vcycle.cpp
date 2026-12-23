#include "legacy_shifted_solver.hpp"

#include <cmath>
#include <iostream>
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

mfem::real_t Dot(const mfem::Vector &left, const mfem::Vector &right)
{
   return mfem::InnerProduct(MPI_COMM_WORLD, left, right);
}

mfem::real_t Norm(const mfem::Vector &vector)
{
   return std::sqrt(Dot(vector, vector));
}

mfem::Vector Field(mfem::ParFiniteElementSpace &space, mfem::real_t frequency)
{
   mfem::FunctionCoefficient coefficient([frequency](const mfem::Vector &position)
   {
      mfem::real_t value = 0.3;
      for (int axis = 0; axis < position.Size(); ++axis)
      {
         value += std::cos(frequency * (axis + 1.0) * position(axis));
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

void CheckCycle(int dimension, mfem::Element::Type element_type, int order)
{
   mfem::Mesh serial_mesh = dimension == 2 ?
      mfem::Mesh::MakeCartesian2D(3, 3, element_type) :
      mfem::Mesh::MakeCartesian3D(2, 2, 2, element_type);
   mfem::ParMesh mesh(MPI_COMM_WORLD, serial_mesh);
   mfem::H1_FECollection collection(order, dimension);
   mfem::ParFiniteElementSpace space(&mesh, &collection);
   mfem::MatrixFunctionCoefficient diffusion(dimension,
      [dimension](const mfem::Vector &position, mfem::DenseMatrix &tensor)
   {
      tensor.SetSize(dimension);
      tensor = 0.0;
      for (int axis = 0; axis < dimension; ++axis)
      {
         tensor(axis, axis) = 0.02 + axis + 0.01 * position(axis);
      }
      tensor(0, 1) = tensor(1, 0) = 0.08;
   });
   hybrid::LegacyShiftedSolver solver(space, diffusion, 0.3);
   solver.Assemble();
   auto first = Field(space, 3.7);
   auto second = Field(space, 11.3);
   mfem::Vector first_action(space.GetTrueVSize());
   mfem::Vector second_action(space.GetTrueVSize());
   mfem::Vector work(space.GetTrueVSize());
   mfem::Vector residual(space.GetTrueVSize());
   first_action.UseDevice(true);
   second_action.UseDevice(true);
   work.UseDevice(true);
   residual.UseDevice(true);

   for (const int degree : {1, 2, 3, 4, 5})
   {
      hybrid::P1AMGVcycle cycle(space, degree);
      const auto *original_transfer = &cycle.Prolongation();
      Check(cycle.CoarseTrueSize() < space.GlobalTrueVSize(),
            "The P1 space did not reduce the high-order dimension.");
      for (const mfem::real_t shift : {0.0, 1.0, 100.0})
      {
         solver.SetShift(shift);
         const auto &matrix = solver.SystemMatrix();
         cycle.SetOperator(matrix);
         Check(&cycle.Prolongation() == original_transfer,
               "Updating the shifted operator rebuilt the p-transfer.");
         const auto &prolongation = cycle.Prolongation();
         mfem::Vector coarse_vector(prolongation.Width());
         mfem::Vector coarse_action(prolongation.Width());
         mfem::Vector restricted_action(prolongation.Width());
         coarse_vector.UseDevice(true);
         coarse_action.UseDevice(true);
         restricted_action.UseDevice(true);
         coarse_vector = 1.0;
         prolongation.Mult(coarse_vector, work);
         work -= 1.0;
         Check(Norm(work) < 2e-12 * std::sqrt(space.GlobalTrueVSize()),
               "The p-transfer does not reproduce constants.");
         prolongation.MultTranspose(first, coarse_vector);
         prolongation.Mult(coarse_vector, work);
         matrix.Mult(work, residual);
         prolongation.MultTranspose(residual, restricted_action);
         cycle.CoarseMatrix().Mult(coarse_vector, coarse_action);
         coarse_action -= restricted_action;
         Check(Norm(coarse_action) <= 2e-12 * Norm(restricted_action),
               "The coarse matrix is not the Galerkin product.");

         first_action = 100.0;
         cycle.Mult(first, first_action);
         cycle.Mult(second, second_action);
         const auto first_energy = Dot(first, first_action);
         const auto second_energy = Dot(second, second_action);
         Check(first_energy > 0.0 && second_energy > 0.0,
               "The V-cycle is not positive on the test vectors.");
         Check(std::abs(Dot(first, second_action) - Dot(second, first_action)) <=
               2e-11 * std::sqrt(first_energy * second_energy),
               "The V-cycle is not symmetric.");
         add(0.3, first, -0.7, second, work);
         cycle.Mult(work, residual);
         residual.Add(-0.3, first_action);
         residual.Add(0.7, second_action);
         Check(Norm(residual) < 2e-11 * (Norm(first_action) + Norm(second_action)),
               "The V-cycle is not a fixed linear map.");
         cycle.MultTranspose(first, work);
         work -= first_action;
         Check(Norm(work) < 2e-12 * Norm(first_action),
               "Transpose application or zero-start behavior is incorrect.");

         for (const mfem::Vector *error : {&first, &second})
         {
            matrix.Mult(*error, residual);
            const auto initial_energy = Dot(*error, residual);
            cycle.FineSmoother().Mult(residual, work);
            subtract(*error, work, work);
            matrix.Mult(work, residual);
            const auto final_energy = Dot(work, residual);
            Check(final_energy >= 0.0 && final_energy < initial_energy,
                  "The Chebyshev smoother failed to contract the energy norm.");
         }
      }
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
      CheckCycle(2, mfem::Element::QUADRILATERAL, 4);
      CheckCycle(2, mfem::Element::TRIANGLE, 4);
      CheckCycle(3, mfem::Element::HEXAHEDRON, 3);
      CheckCycle(3, mfem::Element::TETRAHEDRON, 3);
      if (mfem::Mpi::WorldRank() == 0)
      {
         std::cout << "P1 AMG V-cycle algebra and smoother tests passed.\n";
      }
      return 0;
   }
   catch (const std::exception &error)
   {
      if (mfem::Mpi::WorldRank() == 0) { std::cerr << error.what() << '\n'; }
      return 1;
   }
}
