#ifndef HYBRID_LEGACY_SHIFTED_SOLVER_HPP
#define HYBRID_LEGACY_SHIFTED_SOLVER_HPP

#include "mfem.hpp"
#include "p1_amg_vcycle.hpp"

#include <memory>

namespace hybrid
{

namespace detail
{
class EuclideanResidualController;
}

enum class ShiftedPreconditioner
{
   BoomerAMG,
   P1AMGVcycle,
   Diagonal
};

struct ShiftedSolverOptions
{
   mfem::real_t relative_tolerance = 1e-12;
   mfem::real_t absolute_tolerance = 0.0;
   int maximum_iterations = 2000;
   int print_level = 0;
   ShiftedPreconditioner preconditioner = ShiftedPreconditioner::BoomerAMG;
   int chebyshev_degree = 3;
};

struct ShiftedSolveInfo
{
   bool converged = false;
   int iterations = 0;
   mfem::real_t absolute_residual = 0.0;
   mfem::real_t relative_residual = 0.0;
   double solve_seconds = 0.0;
};

class LegacyShiftedSolver
{
public:
   LegacyShiftedSolver(mfem::ParFiniteElementSpace &space,
                       mfem::MatrixCoefficient &diffusion,
                       mfem::real_t reaction,
                       const ShiftedSolverOptions &options = {});

   LegacyShiftedSolver(mfem::ParFiniteElementSpace &space,
                       mfem::Coefficient &diffusion,
                       mfem::real_t reaction,
                       const ShiftedSolverOptions &options = {});

   ~LegacyShiftedSolver();

   LegacyShiftedSolver(const LegacyShiftedSolver &) = delete;
   LegacyShiftedSolver &operator=(const LegacyShiftedSolver &) = delete;

   void SetEssentialTrueDofs(const mfem::Array<int> &essential_true_dofs);
   void Assemble();
   void SetShift(mfem::real_t shift);
   ShiftedSolveInfo Solve(const mfem::Vector &true_load,
                          mfem::Vector &true_solution);

   const mfem::HypreParMatrix &MassMatrix() const;
   const mfem::HypreParMatrix &SystemMatrix() const;

   bool UsesGPU() const;
   int AssemblyCount() const { return assembly_count_; }
   int SetupCount() const { return setup_count_; }
   double AssemblySeconds() const { return assembly_seconds_; }
   double SetupSeconds() const { return setup_seconds_; }
   mfem::real_t SmootherEigenvalueUpperBound() const;
   HYPRE_BigInt CoarseTrueSize() const;

private:
   void Initialize();
   void ResetAssembly();
   void VerifySpace() const;
   void VerifyAssembly() const;

   mfem::ParFiniteElementSpace &space_;
   mfem::MatrixCoefficient *matrix_diffusion_ = nullptr;
   mfem::Coefficient *scalar_diffusion_ = nullptr;
   mfem::real_t reaction_;
   ShiftedSolverOptions options_;
   mfem::Array<int> essential_true_dofs_;
   bool has_essential_dofs_ = false;
   long essential_space_sequence_ = -1;
   long essential_mesh_sequence_ = -1;
   long space_sequence_ = -1;
   long mesh_sequence_ = -1;
   long nodes_sequence_ = -1;
   mfem::real_t shift_ = -1.0;
   int assembly_count_ = 0;
   int setup_count_ = 0;
   double assembly_seconds_ = 0.0;
   double setup_seconds_ = 0.0;

   std::unique_ptr<mfem::HypreParMatrix> stiffness_;
   std::unique_ptr<mfem::HypreParMatrix> mass_;
   std::unique_ptr<detail::AffineShiftedMatrix> affine_system_;
   mfem::HypreParMatrix *system_ = nullptr;
   std::unique_ptr<mfem::HypreSolver> preconditioner_;
   std::unique_ptr<P1AMGVcycle> p1_preconditioner_;
   std::unique_ptr<detail::EuclideanResidualController> residual_controller_;
   std::unique_ptr<mfem::CGSolver> p1_solver_;
   std::unique_ptr<mfem::HyprePCG> solver_;
   mfem::Vector residual_;
   mfem::Vector normalized_load_;
};

}

#endif
