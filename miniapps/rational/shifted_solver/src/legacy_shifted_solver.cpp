#include "legacy_shifted_solver.hpp"
#include "affine_shifted_matrix.hpp"
#include "essential_true_dofs.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace hybrid
{
namespace
{

void Require(bool condition, const char *message)
{
   if (!condition) { throw std::invalid_argument(message); }
}

double MaximumSeconds(MPI_Comm communicator, double start)
{
   const double local_seconds = MPI_Wtime() - start;
   double maximum_seconds = 0.0;
   MPI_Allreduce(&local_seconds, &maximum_seconds, 1, MPI_DOUBLE, MPI_MAX,
                 communicator);
   return maximum_seconds;
}

mfem::real_t GlobalNorm(MPI_Comm communicator, const mfem::Vector &vector)
{
   return std::sqrt(mfem::InnerProduct(communicator, vector, vector));
}

mfem::real_t Normalize(MPI_Comm comm, mfem::Vector &vector)
{
   const mfem::real_t maximum = mfem::ParNormlp(vector, mfem::infinity(), comm);
   if (maximum == 0.0 || !std::isfinite(maximum)) { return 1.0; }
   const mfem::real_t scale = std::max(std::numeric_limits<mfem::real_t>::min(),
                                       std::scalbn(1.0, std::ilogb(maximum)));
   if (scale != 1.0) { vector /= scale; }
   return scale;
}

}

namespace detail
{

class EuclideanResidualController : public mfem::IterativeSolverController
{
public:
   explicit EuclideanResidualController(MPI_Comm communicator)
      : communicator_(communicator) { }

   void SetThreshold(mfem::real_t threshold) { threshold_ = threshold; }

   void MonitorResidual(int, mfem::real_t,
                         const mfem::Vector &residual, bool final) override
   {
      if (final) { return; }
      const mfem::real_t norm = GlobalNorm(communicator_, residual);
      converged = std::isfinite(norm) && norm <= threshold_;
   }

private:
   MPI_Comm communicator_;
   mfem::real_t threshold_ = 0.0;
};

}

namespace
{

void VerifyDevice()
{
   const bool device_requested = mfem::Device::Allows(
      mfem::Backend::DEVICE_MASK & ~mfem::Backend::DEBUG_DEVICE);
   if (!device_requested) { return; }

   Require(mfem::Device::Allows(mfem::Backend::CUDA_MASK |
                               mfem::Backend::HIP_MASK),
           "Assembled GPU solves require a CUDA or HIP MFEM backend.");
#if !defined(HYPRE_USING_GPU) || MFEM_HYPRE_VERSION < 23100
   throw std::runtime_error(
      "GPU solves require GPU-enabled hypre >= 2.31 and matching MFEM CUDA/HIP "
      "support; CPU hypre is not a GPU solver.");
#else
   Require(mfem::Hypre::configure_runtime_policy_from_mfem,
           "Keep hypre's runtime policy synchronized with MFEM's Device.");
   Require(mfem::HypreUsingGPU(),
           "Initialize hypre and configure MFEM's Device before the solver.");
#endif
}

class CheckedDiffusionCoefficient : public mfem::MatrixCoefficient
{
public:
   explicit CheckedDiffusionCoefficient(mfem::MatrixCoefficient &coefficient)
      : mfem::MatrixCoefficient(coefficient.GetHeight()),
        coefficient_(coefficient) { }

   void Eval(mfem::DenseMatrix &matrix,
             mfem::ElementTransformation &transformation,
             const mfem::IntegrationPoint &point) override
   {
      coefficient_.Eval(matrix, transformation, point);
      MFEM_VERIFY(matrix.Height() == height && matrix.Width() == width,
                  "Diffusion coefficient returned an incorrectly sized tensor.");
      mfem::real_t scale = 0.0;
      for (int row = 0; row < height; ++row)
      {
         for (int column = 0; column < width; ++column)
         {
            MFEM_VERIFY(std::isfinite(matrix(row, column)),
                        "Diffusion tensor must be finite.");
            scale = std::max(scale, std::abs(matrix(row, column)));
         }
      }
      MFEM_VERIFY(scale > 0.0, "Diffusion tensor must be positive definite.");
      const mfem::real_t tolerance =
         64.0 * std::numeric_limits<mfem::real_t>::epsilon();
      mfem::DenseMatrix factor(height);
      factor = 0.0;
      for (int row = 0; row < height; ++row)
      {
         for (int column = 0; column <= row; ++column)
         {
            MFEM_VERIFY(std::abs(matrix(row, column) / scale -
                                 matrix(column, row) / scale) <= tolerance,
                        "PCG requires a symmetric diffusion tensor.");
            const mfem::real_t symmetric_value =
               0.5 * matrix(row, column) + 0.5 * matrix(column, row);
            mfem::real_t pivot = symmetric_value / scale;
            for (int previous = 0; previous < column; ++previous)
            {
               pivot -= factor(row, previous) * factor(column, previous);
            }
            if (row == column)
            {
               MFEM_VERIFY(std::isfinite(pivot) && pivot > 0.0,
                           "Diffusion tensor must be positive definite.");
               factor(row, column) = std::sqrt(pivot);
            }
            else
            {
               factor(row, column) = pivot / factor(column, column);
            }
         }
      }
   }

private:
   mfem::MatrixCoefficient &coefficient_;
};

}

LegacyShiftedSolver::~LegacyShiftedSolver() = default;

LegacyShiftedSolver::LegacyShiftedSolver(
   mfem::ParFiniteElementSpace &space, mfem::MatrixCoefficient &diffusion,
   mfem::real_t reaction, const ShiftedSolverOptions &options)
   : space_(space), matrix_diffusion_(&diffusion), reaction_(reaction),
     options_(options)
{
   Initialize();
}

LegacyShiftedSolver::LegacyShiftedSolver(
   mfem::ParFiniteElementSpace &space, mfem::Coefficient &diffusion,
   mfem::real_t reaction, const ShiftedSolverOptions &options)
   : space_(space), scalar_diffusion_(&diffusion), reaction_(reaction),
     options_(options)
{
   Initialize();
}

void LegacyShiftedSolver::Initialize()
{
   VerifyDevice();
   VerifySpace();
   Require(std::isfinite(reaction_) && reaction_ > 0.0,
           "Shifted solves require a positive finite reaction.");
   Require(std::isfinite(options_.relative_tolerance) &&
           options_.relative_tolerance > 0.0 &&
           options_.relative_tolerance < 1.0,
           "Relative tolerance must be between zero and one.");
   Require(std::isfinite(options_.absolute_tolerance) &&
           options_.absolute_tolerance >= 0.0,
           "Absolute tolerance must be finite and nonnegative.");
   Require(options_.maximum_iterations > 0,
           "Maximum iterations must be positive.");
   Require(options_.preconditioner == ShiftedPreconditioner::BoomerAMG ||
           options_.preconditioner == ShiftedPreconditioner::P1AMGVcycle ||
           options_.preconditioner == ShiftedPreconditioner::Diagonal,
           "Unknown shifted preconditioner.");
   if (options_.preconditioner == ShiftedPreconditioner::P1AMGVcycle)
   {
      Require(options_.chebyshev_degree >= 1 && options_.chebyshev_degree <= 5,
              "Chebyshev degree must be between 1 and 5.");
   }
   residual_.UseDevice(true);
   normalized_load_.UseDevice(true);
}

void LegacyShiftedSolver::SetEssentialTrueDofs(
   const mfem::Array<int> &essential_true_dofs)
{
   VerifySpace();
   mfem::Array<int> updated_dofs;
   const bool has_constraints = detail::CopyEssentialTrueDofs(
      space_, essential_true_dofs, updated_dofs);
   ResetAssembly();
   updated_dofs.Copy(essential_true_dofs_);
   has_essential_dofs_ = has_constraints;
   essential_space_sequence_ = space_.GetSequence();
   essential_mesh_sequence_ = space_.GetParMesh()->GetSequence();
}

void LegacyShiftedSolver::VerifySpace() const
{
   const mfem::ParMesh &mesh = *space_.GetParMesh();
   Require(space_.GetVDim() == 1 &&
           dynamic_cast<const mfem::H1_FECollection *>(space_.FEColl()),
           "The shifted solver requires a scalar H1 finite-element space.");
   Require(mesh.Dimension() >= 1 && mesh.Dimension() <= 3 &&
           mesh.Dimension() == mesh.SpaceDimension(),
           "Only volume meshes in dimensions 1, 2, and 3 are supported.");
   if (matrix_diffusion_)
   {
      Require(matrix_diffusion_->GetHeight() == mesh.SpaceDimension() &&
              matrix_diffusion_->GetWidth() == mesh.SpaceDimension(),
              "Diffusion tensor dimensions must match the mesh.");
   }
   if (options_.preconditioner == ShiftedPreconditioner::P1AMGVcycle)
   {
      Require(!space_.IsVariableOrder() && !space_.Nonconforming(),
              "P1 AMG requires a uniform-order, conforming H1 space.");
   }
}

void LegacyShiftedSolver::VerifyAssembly() const
{
   if (!mass_ || space_.GetSequence() != space_sequence_ ||
       space_.GetParMesh()->GetSequence() != mesh_sequence_ ||
       space_.GetParMesh()->GetNodesSequence() != nodes_sequence_)
   {
      throw std::logic_error("Call Assemble() after creating or changing the space.");
   }
}

void LegacyShiftedSolver::ResetAssembly()
{
   p1_solver_.reset();
   residual_controller_.reset();
   p1_preconditioner_.reset();
   solver_.reset();
   preconditioner_.reset();
   system_ = nullptr;
   affine_system_.reset();
   stiffness_.reset();
   mass_.reset();
   shift_ = -1.0;
   assembly_seconds_ = 0.0;
   setup_seconds_ = 0.0;
}

void LegacyShiftedSolver::Assemble()
{
   VerifyDevice();
   VerifySpace();
   const int local_current = !has_essential_dofs_ ||
      (essential_space_sequence_ == space_.GetSequence() &&
       essential_mesh_sequence_ == space_.GetParMesh()->GetSequence());
   int global_current = 0;
   MPI_Allreduce(&local_current, &global_current, 1, MPI_INT, MPI_MIN,
                 space_.GetComm());
   if (!global_current)
   {
      throw std::logic_error(
         "Call SetEssentialTrueDofs() with updated indices after mesh/space changes.");
   }
   ResetAssembly();
   const double start = MPI_Wtime();

   std::unique_ptr<CheckedDiffusionCoefficient> checked_matrix;
   std::unique_ptr<mfem::TransformedCoefficient> checked_scalar;
   mfem::ParBilinearForm stiffness_form(&space_);
   mfem::ParBilinearForm mass_form(&space_);
   stiffness_form.SetAssemblyLevel(mfem::AssemblyLevel::LEGACY);
   mass_form.SetAssemblyLevel(mfem::AssemblyLevel::LEGACY);
   if (matrix_diffusion_)
   {
      checked_matrix =
         std::make_unique<CheckedDiffusionCoefficient>(*matrix_diffusion_);
      stiffness_form.AddDomainIntegrator(
         new mfem::DiffusionIntegrator(*checked_matrix));
   }
   else
   {
      checked_scalar = std::make_unique<mfem::TransformedCoefficient>(
         scalar_diffusion_, [](mfem::real_t value)
      {
         MFEM_VERIFY(std::isfinite(value) && value > 0.0,
                     "Scalar diffusion coefficient must be finite and positive.");
         return value;
      });
      checked_scalar->SetTime(scalar_diffusion_->GetTime());
      stiffness_form.AddDomainIntegrator(
         new mfem::DiffusionIntegrator(*checked_scalar));
   }
   mass_form.AddDomainIntegrator(new mfem::MassIntegrator);
   stiffness_form.Assemble(0);
   mass_form.Assemble(0);
   stiffness_form.Finalize(0);
   mass_form.Finalize(0);
   stiffness_.reset(stiffness_form.ParallelAssemble());
   mass_.reset(mass_form.ParallelAssemble());
   affine_system_ = std::make_unique<detail::AffineShiftedMatrix>(
      *stiffness_, *mass_, essential_true_dofs_);
   if (options_.preconditioner == ShiftedPreconditioner::P1AMGVcycle)
   {
      p1_preconditioner_ = std::make_unique<P1AMGVcycle>(
         space_, options_.chebyshev_degree, essential_true_dofs_);
      p1_preconditioner_->SetOperatorPair(*stiffness_, *mass_);
   }

   space_sequence_ = space_.GetSequence();
   mesh_sequence_ = space_.GetParMesh()->GetSequence();
   nodes_sequence_ = space_.GetParMesh()->GetNodesSequence();
   residual_.SetSize(space_.GetTrueVSize());
   ++assembly_count_;
   assembly_seconds_ = MaximumSeconds(space_.GetComm(), start);
}

void LegacyShiftedSolver::SetShift(mfem::real_t shift)
{
   VerifyAssembly();
   Require(std::isfinite(shift) && shift >= 0.0 &&
           std::isfinite(reaction_ + shift),
           "Shift must be finite, nonnegative, and compatible with reaction.");
   if ((solver_ || p1_solver_) && shift == shift_) { return; }
   const double start = MPI_Wtime();
   p1_solver_.reset();
   residual_controller_.reset();
   solver_.reset();
   preconditioner_.reset();
   affine_system_->Update(reaction_ + shift);
   system_ = &affine_system_->Matrix();
   if (p1_preconditioner_)
   {
      p1_preconditioner_->SetShiftedOperator(
         *system_, reaction_ + shift, affine_system_->Diagonal(),
         affine_system_->ScaledRowSumBound());
      p1_solver_ = std::make_unique<mfem::CGSolver>(space_.GetComm());
      residual_controller_ = std::make_unique<detail::EuclideanResidualController>(
         space_.GetComm());
      p1_solver_->SetController(*residual_controller_);
      p1_solver_->SetRelTol(0.0);
      p1_solver_->SetAbsTol(0.0);
      p1_solver_->SetMaxIter(options_.maximum_iterations);
      p1_solver_->SetPrintLevel(options_.print_level);
      p1_solver_->iterative_mode = false;
      p1_solver_->SetOperator(*system_);
      p1_solver_->SetPreconditioner(*p1_preconditioner_);
   }
   else
   {
      if (options_.preconditioner == ShiftedPreconditioner::Diagonal)
      {
         preconditioner_ = std::make_unique<mfem::HypreDiagScale>(*system_);
      }
      else
      {
         auto amg = std::make_unique<mfem::HypreBoomerAMG>(*system_);
         amg->SetPrintLevel(0);
         preconditioner_ = std::move(amg);
      }
      solver_ = std::make_unique<mfem::HyprePCG>(*system_);
      solver_->SetTol(options_.relative_tolerance);
      solver_->SetMaxIter(options_.maximum_iterations);
      solver_->SetPrintLevel(options_.print_level);
      solver_->SetLogging(1);
      if (options_.preconditioner == ShiftedPreconditioner::Diagonal)
      {
         solver_->SetUseTwoNorm(true);
         HYPRE_PCGSetRecomputeResidual(*solver_, 1);
      }
      else
      {
         solver_->SetResidualConvergenceOptions(10);
      }
      solver_->SetZeroInitialIterate();
      solver_->SetPreconditioner(*preconditioner_);
      mfem::Vector zero_load(space_.GetTrueVSize());
      zero_load.UseDevice(true);
      zero_load = 0.0;
      residual_ = 0.0;
      solver_->Setup(zero_load, residual_);
      solver_->SetErrorMode(mfem::HypreSolver::WARN_HYPRE_ERRORS);
   }
   shift_ = shift;
   ++setup_count_;
   setup_seconds_ = MaximumSeconds(space_.GetComm(), start);
}

ShiftedSolveInfo LegacyShiftedSolver::Solve(
   const mfem::Vector &true_load, mfem::Vector &true_solution)
{
   VerifyAssembly();
   if (!solver_ && !p1_solver_)
   {
      throw std::logic_error("Call SetShift() before Solve().");
   }
   Require(true_load.Size() == space_.GetTrueVSize(),
           "Load must contain this rank's true DOFs.");
   Require(&true_load != &true_solution,
           "Load and solution must use separate vector storage.");
   const double start = MPI_Wtime();
   ShiftedSolveInfo info;
   true_solution.SetSize(space_.GetTrueVSize());
   true_solution.UseDevice(true);
   true_solution = 0.0;
   normalized_load_ = true_load;
   if (has_essential_dofs_)
   {
      normalized_load_.SetSubVector(essential_true_dofs_, 0.0);
   }
   const MPI_Comm comm = space_.GetComm();
   const mfem::real_t load_scale = Normalize(comm, normalized_load_);
   const mfem::real_t normalized_norm = GlobalNorm(comm, normalized_load_);
   const mfem::real_t load_norm = load_scale * normalized_norm;
   MFEM_VERIFY(std::isfinite(load_norm), "Load norm must be finite.");
   if (load_norm <= options_.absolute_tolerance)
   {
      info.absolute_residual = load_norm;
      info.relative_residual = load_norm > 0.0 ? 1.0 : 0.0;
   }
   else
   {
      const mfem::real_t absolute_tolerance = options_.absolute_tolerance / load_scale;
      if (p1_solver_)
      {
         residual_controller_->SetThreshold(std::max(absolute_tolerance,
                                            options_.relative_tolerance * normalized_norm));
         p1_solver_->Mult(normalized_load_, true_solution);
         info.iterations = p1_solver_->GetNumIterations();
      }
      else
      {
         solver_->SetAbsTol(absolute_tolerance);
         solver_->Mult(normalized_load_, true_solution);
         solver_->GetNumIterations(info.iterations);
      }
      const HYPRE_Int hypre_error = HYPRE_GetError();
      MFEM_VERIFY((hypre_error & ~HYPRE_ERROR_CONV) == 0,
                  "hypre failed during the shifted solve: " << hypre_error);
      if (hypre_error & HYPRE_ERROR_CONV)
      {
         HYPRE_ClearError(HYPRE_ERROR_CONV);
      }
      true_solution.SetSubVector(essential_true_dofs_, 0.0);
      true_solution *= load_scale;
      system_->Mult(true_solution, residual_);
      residual_ -= true_load;
      if (has_essential_dofs_) { residual_.SetSubVector(essential_true_dofs_, 0.0); }
      const mfem::real_t residual_scale = Normalize(comm, residual_);
      info.absolute_residual = residual_scale * GlobalNorm(comm, residual_);
      info.relative_residual = info.absolute_residual / load_norm;
   }
   info.converged = std::isfinite(info.absolute_residual) &&
                    (info.absolute_residual <= options_.absolute_tolerance ||
                     info.relative_residual <= options_.relative_tolerance);
   info.solve_seconds = MaximumSeconds(space_.GetComm(), start);
   return info;
}

const mfem::HypreParMatrix &LegacyShiftedSolver::MassMatrix() const
{
   VerifyAssembly();
   return *mass_;
}

const mfem::HypreParMatrix &LegacyShiftedSolver::SystemMatrix() const
{
   VerifyAssembly();
   if (!system_) { throw std::logic_error("Call SetShift() before SystemMatrix()."); }
   return *system_;
}

bool LegacyShiftedSolver::UsesGPU() const
{
   return mfem::HypreUsingGPU();
}

mfem::real_t LegacyShiftedSolver::SmootherEigenvalueUpperBound() const
{
   SystemMatrix();
   return p1_preconditioner_ ?
          p1_preconditioner_->ScaledEigenvalueUpperBound() : 0.0;
}

HYPRE_BigInt LegacyShiftedSolver::CoarseTrueSize() const
{
   VerifyAssembly();
   return p1_preconditioner_ ? p1_preconditioner_->CoarseTrueSize() : 0;
}

}
