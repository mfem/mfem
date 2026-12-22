#include "p1_amg_vcycle.hpp"
#include "affine_shifted_matrix.hpp"
#include "essential_true_dofs.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace hybrid
{
namespace
{

mfem::real_t ScaledRowSumBound(const mfem::HypreParMatrix &matrix,
                               const mfem::Vector &diagonal)
{
   mfem::SparseMatrix local_block;
   mfem::SparseMatrix remote_block;
   HYPRE_BigInt *column_map = nullptr;
   matrix.GetDiag(local_block);
   matrix.GetOffd(remote_block, column_map);
   const int *local_rows = local_block.HostReadI();
   const int *remote_rows = remote_block.HostReadI();
   const mfem::real_t *local_values = local_block.HostReadData();
   const mfem::real_t *remote_values = remote_block.HostReadData();
   const mfem::real_t *diagonal_values = diagonal.HostRead();
   mfem::real_t local_bound = 0.0;
   for (int row = 0; row < matrix.Height(); ++row)
   {
      MFEM_VERIFY(std::isfinite(diagonal_values[row]) &&
                  diagonal_values[row] > 0.0,
                  "Chebyshev smoothing requires a positive finite diagonal.");
      long double absolute_sum = 0.0;
      for (int entry = local_rows[row]; entry < local_rows[row + 1]; ++entry)
      {
         absolute_sum += std::abs(static_cast<long double>(local_values[entry]));
      }
      for (int entry = remote_rows[row]; entry < remote_rows[row + 1]; ++entry)
      {
         absolute_sum += std::abs(static_cast<long double>(remote_values[entry]));
      }
      const mfem::real_t row_bound =
         static_cast<mfem::real_t>(absolute_sum / diagonal_values[row]);
      MFEM_VERIFY(std::isfinite(row_bound), "Nonfinite scaled row sum.");
      local_bound = std::max(local_bound, row_bound);
   }
   mfem::real_t global_bound = 0.0;
   MPI_Allreduce(&local_bound, &global_bound, 1, MFEM_MPI_REAL_T, MPI_MAX,
                 matrix.GetComm());
   global_bound *= 1.0 + 128.0 * std::numeric_limits<mfem::real_t>::epsilon();
   global_bound = std::nextafter(global_bound,
                                 std::numeric_limits<mfem::real_t>::infinity());
   MFEM_VERIFY(std::isfinite(global_bound) && global_bound > 0.0,
               "Invalid upper bound for diagonally scaled eigenvalues.");
   matrix.HypreRead();
   return global_bound;
}

}

P1AMGVcycle::~P1AMGVcycle() = default;

P1AMGVcycle::P1AMGVcycle(mfem::ParFiniteElementSpace &fine_space,
                         int chebyshev_degree,
                         const mfem::Array<int> &essential_true_dofs)
   : mfem::Solver(fine_space.GetTrueVSize()), fine_space_(fine_space),
     chebyshev_degree_(chebyshev_degree),
     space_sequence_(fine_space.GetSequence()),
     mesh_sequence_(fine_space.GetParMesh()->GetSequence()),
     coarse_collection_(1, fine_space.GetParMesh()->Dimension()),
     coarse_space_(fine_space.GetParMesh(), &coarse_collection_)
{
   if (chebyshev_degree_ < 1 || chebyshev_degree_ > 5)
   {
      throw std::invalid_argument("Chebyshev degree must be between 1 and 5.");
   }
   VerifySpace();
   has_essential_dofs_ = detail::CopyEssentialTrueDofs(
      fine_space_, essential_true_dofs, essential_dofs_);
   transfer_ = std::make_unique<mfem::PRefinementTransferOperator>(
      coarse_space_, fine_space_, true);
   unconstrained_prolongation_ = dynamic_cast<const mfem::HypreParMatrix *>(
      transfer_->GetTrueTransferOperator());
   MFEM_VERIFY(unconstrained_prolongation_,
               "An assembled parallel p-transfer is required.");
   prolongation_ = unconstrained_prolongation_;
   if (has_essential_dofs_)
   {
      mfem::Vector fine_marker(height);
      mfem::Vector coarse_marker(coarse_space_.GetTrueVSize());
      fine_marker.UseDevice(true);
      coarse_marker.UseDevice(true);
      fine_marker = 0.0;
      fine_marker.SetSubVector(essential_dofs_, 1.0);
      unconstrained_prolongation_->AbsMultTranspose(fine_marker, coarse_marker);
      const mfem::real_t *coarse_values = coarse_marker.HostRead();
      for (int dof = 0; dof < coarse_marker.Size(); ++dof)
      {
         MFEM_VERIFY(std::isfinite(coarse_values[dof]),
                     "Nonfinite constrained p-transfer coefficient.");
         if (coarse_values[dof] > 0.0) { coarse_essential_dofs_.Append(dof); }
      }
      constrained_prolongation_ =
         std::make_unique<mfem::HypreParMatrix>(*unconstrained_prolongation_);
      std::unique_ptr<mfem::HypreParMatrix> removed_columns(
         constrained_prolongation_->EliminateCols(coarse_essential_dofs_));
      constrained_prolongation_->EliminateRows(essential_dofs_);
      prolongation_ = constrained_prolongation_.get();
   }
   diagonal_.UseDevice(true);
   residual_.SetSize(height);
   correction_.SetSize(height);
   coarse_load_.SetSize(coarse_space_.GetTrueVSize());
   coarse_solution_.SetSize(coarse_space_.GetTrueVSize());
   residual_.UseDevice(true);
   correction_.UseDevice(true);
   coarse_load_.UseDevice(true);
   coarse_solution_.UseDevice(true);
}

void P1AMGVcycle::VerifySpace() const
{
   if (fine_space_.GetVDim() != 1 ||
       !dynamic_cast<const mfem::H1_FECollection *>(fine_space_.FEColl()) ||
       fine_space_.IsVariableOrder() || fine_space_.Nonconforming() ||
       fine_space_.GetMesh()->Dimension() !=
       fine_space_.GetMesh()->SpaceDimension())
   {
      throw std::invalid_argument(
         "P1 AMG requires a uniform-order, conforming scalar H1 volume space.");
   }
   if (fine_space_.GetSequence() != space_sequence_ ||
       fine_space_.GetParMesh()->GetSequence() != mesh_sequence_)
   {
      throw std::logic_error("Recreate the P1 V-cycle after changing the space.");
   }
}

void P1AMGVcycle::VerifySetup() const
{
   VerifySpace();
   if (!smoother_ || !coarse_solver_)
   {
      throw std::logic_error("Call SetOperator() before applying the P1 V-cycle.");
   }
}

void P1AMGVcycle::SetOperator(const mfem::Operator &op)
{
   VerifySpace();
   const auto *matrix = dynamic_cast<const mfem::HypreParMatrix *>(&op);
   if (!matrix || matrix->Height() != height || matrix->Width() != width)
   {
      throw std::invalid_argument("P1 AMG requires a matching true-DOF HypreParMatrix.");
   }
   smoother_.reset();
   coarse_solver_.reset();
   coarse_family_.reset();
   fine_matrix_ = matrix;
   fine_matrix_->HypreRead();
   fine_matrix_->GetDiag(diagonal_);
   eigenvalue_upper_bound_ = ScaledRowSumBound(*fine_matrix_, diagonal_);
   unconstrained_prolongation_->HypreRead();
   coarse_matrix_.reset(mfem::RAP(fine_matrix_, unconstrained_prolongation_));
   if (has_essential_dofs_)
   {
      coarse_matrix_->EliminateBC(coarse_essential_dofs_, mfem::Operator::DIAG_ONE);
   }
   BuildSolvers();
}

void P1AMGVcycle::SetOperatorPair(const mfem::HypreParMatrix &stiffness,
                                 const mfem::HypreParMatrix &mass)
{
   VerifySpace();
   if (stiffness.Height() != height || stiffness.Width() != width ||
       mass.Height() != height || mass.Width() != width)
   {
      throw std::invalid_argument("P1 components must match the fine true-DOF space.");
   }
   smoother_.reset();
   coarse_solver_.reset();
   coarse_matrix_.reset();
   coarse_family_.reset();
   fine_matrix_ = nullptr;
   stiffness.HypreRead();
   mass.HypreRead();
   unconstrained_prolongation_->HypreRead();
   std::unique_ptr<mfem::HypreParMatrix> coarse_stiffness(
      mfem::RAP(&stiffness, unconstrained_prolongation_));
   std::unique_ptr<mfem::HypreParMatrix> coarse_mass(
      mfem::RAP(&mass, unconstrained_prolongation_));
   coarse_family_ = std::make_unique<detail::AffineShiftedMatrix>(
      *coarse_stiffness, *coarse_mass, coarse_essential_dofs_);
}

void P1AMGVcycle::SetShiftedOperator(const mfem::HypreParMatrix &matrix,
                                    mfem::real_t mass_scale,
                                    const mfem::Vector &diagonal,
                                    mfem::real_t eigenvalue_upper_bound)
{
   VerifySpace();
   if (!coarse_family_)
   {
      throw std::logic_error("Call SetOperatorPair() before SetShiftedOperator().");
   }
   if (matrix.Height() != height || matrix.Width() != width ||
       diagonal.Size() != height || !std::isfinite(eigenvalue_upper_bound) ||
       eigenvalue_upper_bound <= 0.0)
   {
      throw std::invalid_argument("Invalid shifted P1 matrix, diagonal, or spectral bound.");
   }
   smoother_.reset();
   coarse_solver_.reset();
   coarse_family_->Update(mass_scale);
   fine_matrix_ = &matrix;
   diagonal_ = diagonal;
   eigenvalue_upper_bound_ = eigenvalue_upper_bound;
   BuildSolvers();
}

void P1AMGVcycle::BuildSolvers()
{
   smoother_ = std::make_unique<mfem::OperatorChebyshevSmoother>(
      *fine_matrix_, diagonal_, essential_dofs_, chebyshev_degree_,
      eigenvalue_upper_bound_);
   const auto &coarse_matrix = coarse_family_ ? coarse_family_->Matrix() : *coarse_matrix_;
   coarse_solver_ = std::make_unique<mfem::HypreBoomerAMG>(coarse_matrix);
   coarse_solver_->SetPrintLevel(0);
   coarse_solver_->SetMaxIter(1);
   coarse_solver_->SetTol(0.0);
   coarse_solver_->SetCycleType(1);
   coarse_solver_->SetRelaxType(18);
   HYPRE_BoomerAMGSetNumSweeps(*coarse_solver_, 1);
   HYPRE_BoomerAMGSetCycleRelaxType(*coarse_solver_, 9, 3);
   coarse_solver_->iterative_mode = false;
   coarse_load_ = 0.0;
   coarse_solution_ = 0.0;
   coarse_solver_->Setup(coarse_load_, coarse_solution_);
}

void P1AMGVcycle::Mult(const mfem::Vector &load, mfem::Vector &solution) const
{
   VerifySetup();
   MFEM_VERIFY(load.Size() == height && solution.Size() == height,
               "P1 V-cycle vectors must match the fine true-DOF space.");
   MFEM_VERIFY(&load != &solution, "P1 V-cycle vectors must not alias.");
   smoother_->Mult(load, solution);
   fine_matrix_->Mult(solution, residual_);
   subtract(load, residual_, residual_);
   prolongation_->MultTranspose(residual_, coarse_load_);
   coarse_solver_->Mult(coarse_load_, coarse_solution_);
   prolongation_->Mult(coarse_solution_, correction_);
   solution += correction_;
   fine_matrix_->Mult(solution, residual_);
   subtract(load, residual_, residual_);
   smoother_->MultTranspose(residual_, correction_);
   solution += correction_;
}

void P1AMGVcycle::MultTranspose(const mfem::Vector &load,
                               mfem::Vector &solution) const
{
   Mult(load, solution);
}

const mfem::HypreParMatrix &P1AMGVcycle::Prolongation() const
{
   VerifySpace();
   return *prolongation_;
}

const mfem::HypreParMatrix &P1AMGVcycle::CoarseMatrix() const
{
   VerifySetup();
   return coarse_family_ ? coarse_family_->Matrix() : *coarse_matrix_;
}

const mfem::OperatorChebyshevSmoother &P1AMGVcycle::FineSmoother() const
{
   VerifySetup();
   return *smoother_;
}

mfem::real_t P1AMGVcycle::ScaledEigenvalueUpperBound() const
{
   VerifySetup();
   return eigenvalue_upper_bound_;
}

HYPRE_BigInt P1AMGVcycle::CoarseTrueSize() const
{
   VerifySpace();
   return coarse_space_.GlobalTrueVSize();
}

const mfem::Array<int> &P1AMGVcycle::EssentialCoarseTrueDofs() const
{
   VerifySpace();
   return coarse_essential_dofs_;
}

}
