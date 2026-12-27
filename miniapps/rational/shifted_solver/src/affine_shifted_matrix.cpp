#include "affine_shifted_matrix.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace hybrid
{
namespace detail
{
namespace
{

using ComponentRow = std::map<HYPRE_BigInt,
      std::pair<mfem::real_t, mfem::real_t>>;

int PartitionIndex(MPI_Comm communicator)
{
   int rank = 0;
   if (!HYPRE_AssumedPartitionCheck()) { MPI_Comm_rank(communicator, &rank); }
   return rank;
}

void Accumulate(const mfem::HypreParMatrix &matrix, bool mass_component,
                std::vector<ComponentRow> &rows)
{
   mfem::SparseMatrix local_block, remote_block;
   HYPRE_BigInt *column_map = nullptr;
   matrix.GetDiag(local_block);
   matrix.GetOffd(remote_block, column_map);
   const HYPRE_BigInt first_column =
      matrix.ColPart()[PartitionIndex(matrix.GetComm())];
   for (const auto *block : {&local_block, &remote_block})
   {
      const int *offsets = block->HostReadI();
      const int *columns = block->HostReadJ();
      const mfem::real_t *values = block->HostReadData();
      for (int row = 0; row < matrix.Height(); ++row)
      {
         for (int entry = offsets[row]; entry < offsets[row + 1]; ++entry)
         {
            const HYPRE_BigInt column = block == &local_block ?
               first_column + columns[entry] : column_map[columns[entry]];
            auto &components = rows[row][column];
            auto &value = mass_component ? components.second : components.first;
            value += values[entry];
            MFEM_VERIFY(std::isfinite(value), "Nonfinite affine matrix entry.");
         }
      }
   }
   matrix.HypreRead();
}

mfem::real_t RoundUp(long double value)
{
   if (value == 0.0L) { return 0.0; }
   const mfem::real_t rounded = static_cast<mfem::real_t>(value) *
      (1.0 + 64.0 * std::numeric_limits<mfem::real_t>::epsilon());
   const mfem::real_t result = std::nextafter(
      rounded, std::numeric_limits<mfem::real_t>::infinity());
   MFEM_VERIFY(std::isfinite(result), "Nonfinite component absolute row sum.");
   return result;
}

void UpdateValues(const mfem::Vector &stiffness, mfem::real_t scale,
                  const mfem::Vector &mass, mfem::Memory<mfem::real_t> &memory)
{
   if (!stiffness.Size()) { return; }
   mfem::Vector values(nullptr, stiffness.Size());
   values.GetMemory().Swap(memory);
   values.UseDevice(true);
   try
   {
      add(stiffness, scale, mass, values);
   }
   catch (...)
   {
      values.GetMemory().Swap(memory);
      throw;
   }
   values.GetMemory().Swap(memory);
}

}

AffineShiftedMatrix::AffineShiftedMatrix(
   const mfem::HypreParMatrix &stiffness, const mfem::HypreParMatrix &mass,
   const mfem::Array<int> &essential_dofs)
{
   int communicator_relation = MPI_UNEQUAL;
   MPI_Comm_compare(stiffness.GetComm(), mass.GetComm(), &communicator_relation);
   const int partition_index = PartitionIndex(stiffness.GetComm());
   int compatible =
      (communicator_relation == MPI_IDENT || communicator_relation == MPI_CONGRUENT) &&
      stiffness.Height() == mass.Height() &&
      stiffness.Height() == stiffness.Width() &&
      mass.Height() == mass.Width() &&
      stiffness.GetGlobalNumRows() == stiffness.GetGlobalNumCols() &&
      stiffness.GetGlobalNumRows() == mass.GetGlobalNumRows() &&
      mass.GetGlobalNumRows() == mass.GetGlobalNumCols();
   for (int endpoint = partition_index; endpoint <= partition_index + 1; ++endpoint)
   {
      compatible = compatible &&
         stiffness.RowPart()[endpoint] == stiffness.ColPart()[endpoint] &&
         stiffness.RowPart()[endpoint] == mass.RowPart()[endpoint] &&
         stiffness.RowPart()[endpoint] == mass.ColPart()[endpoint];
   }
   int globally_compatible = 0;
   MPI_Allreduce(&compatible, &globally_compatible, 1, MPI_INT, MPI_MIN,
                 stiffness.GetComm());
   if (!globally_compatible)
   {
      throw std::invalid_argument("Affine components must have matching square partitions.");
   }
   const int size = stiffness.Height();
   const HYPRE_BigInt first_column = stiffness.ColPart()[partition_index];
   std::vector<ComponentRow> rows(size);
   Accumulate(stiffness, false, rows);
   Accumulate(mass, true, rows);
   std::vector<int> offsets(size + 1, 0);
   std::vector<HYPRE_BigInt> columns;
   for (int row = 0; row < size; ++row)
   {
      rows[row][first_column + row];
      for (const auto &entry : rows[row]) { columns.push_back(entry.first); }
      MFEM_VERIFY(columns.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
                  "Affine matrix exceeds local CSR index capacity.");
      offsets[row + 1] = static_cast<int>(columns.size());
   }
   std::vector<mfem::real_t> mask(columns.size(), 1.0);
   matrix_ = std::make_unique<mfem::HypreParMatrix>(
      stiffness.GetComm(), size, stiffness.GetGlobalNumRows(),
      stiffness.GetGlobalNumCols(), offsets.data(), columns.data(), mask.data(),
      stiffness.RowPart(), stiffness.ColPart());
   const int local_constraints = essential_dofs.Size() > 0;
   int global_constraints = 0;
   MPI_Allreduce(&local_constraints, &global_constraints, 1, MPI_INT, MPI_MAX,
                 stiffness.GetComm());
   std::vector<bool> essential(size, false);
   const int *essential_indices = essential_dofs.HostRead();
   for (int index = 0; index < essential_dofs.Size(); ++index)
   {
      MFEM_VERIFY(essential_indices[index] >= 0 && essential_indices[index] < size,
                  "Essential index outside affine matrix partition.");
      essential[essential_indices[index]] = true;
   }
   if (global_constraints)
   {
      matrix_->EliminateBC(essential_dofs, mfem::Operator::DIAG_ZERO);
   }

   for (auto *vector : {&stiffness_diagonal_, &mass_diagonal_,
                       &stiffness_row_sums_, &mass_row_sums_,
                       &diagonal_, &numerator_, &denominator_})
   {
      vector->SetSize(size);
      vector->UseDevice(true);
   }
   mfem::real_t *stiffness_diagonal = stiffness_diagonal_.HostWrite();
   mfem::real_t *mass_diagonal = mass_diagonal_.HostWrite();
   std::vector<long double> stiffness_sums(size, 0.0L), mass_sums(size, 0.0L);
   mfem::SparseMatrix local_block, remote_block;
   HYPRE_BigInt *column_map = nullptr;
   matrix_->GetDiag(local_block);
   matrix_->GetOffd(remote_block, column_map);
   for (const auto *block : {&local_block, &remote_block})
   {
      const bool local = block == &local_block;
      auto &stiffness_entries = local ? stiffness_local_ : stiffness_remote_;
      auto &mass_entries = local ? mass_local_ : mass_remote_;
      stiffness_entries.SetSize(block->NumNonZeroElems());
      mass_entries.SetSize(block->NumNonZeroElems());
      stiffness_entries.UseDevice(true);
      mass_entries.UseDevice(true);
      mfem::real_t *stiffness_values = stiffness_entries.HostWrite();
      mfem::real_t *mass_values = mass_entries.HostWrite();
      const int *block_offsets = block->HostReadI();
      const int *block_columns = block->HostReadJ();
      const mfem::real_t *block_mask = block->HostReadData();
      for (int row = 0; row < size; ++row)
      {
         for (int entry = block_offsets[row]; entry < block_offsets[row + 1]; ++entry)
         {
            const HYPRE_BigInt column = local ?
               first_column + block_columns[entry] : column_map[block_columns[entry]];
            const bool diagonal = column == first_column + row;
            const auto &components = rows[row].at(column);
            const mfem::real_t stiffness_value = essential[row] && diagonal ? 1.0 :
               (block_mask[entry] != 0.0 ? components.first : 0.0);
            const mfem::real_t mass_value = block_mask[entry] != 0.0 ?
               components.second : 0.0;
            stiffness_values[entry] = stiffness_value;
            mass_values[entry] = mass_value;
            stiffness_sums[row] += std::abs(static_cast<long double>(stiffness_value));
            mass_sums[row] += std::abs(static_cast<long double>(mass_value));
            if (diagonal)
            {
               stiffness_diagonal[row] = stiffness_value;
               mass_diagonal[row] = mass_value;
            }
         }
      }
   }
   mfem::real_t *stiffness_sums_data = stiffness_row_sums_.HostWrite();
   mfem::real_t *mass_sums_data = mass_row_sums_.HostWrite();
   for (int row = 0; row < size; ++row)
   {
      stiffness_sums_data[row] = RoundUp(stiffness_sums[row]);
      mass_sums_data[row] = RoundUp(mass_sums[row]);
   }
   matrix_->HypreRead();
}

void AffineShiftedMatrix::Update(mfem::real_t mass_scale)
{
   if (!std::isfinite(mass_scale) || mass_scale <= 0.0)
   {
      throw std::invalid_argument("The affine mass scale must be finite and positive.");
   }
   add(stiffness_diagonal_, mass_scale, mass_diagonal_, diagonal_);
   const int valid = !diagonal_.Size() ||
      (diagonal_.Min() > 0.0 && std::isfinite(diagonal_.Max()));
   int globally_valid = 0;
   MPI_Allreduce(&valid, &globally_valid, 1, MPI_INT, MPI_MIN, matrix_->GetComm());
   MFEM_VERIFY(globally_valid, "Shifted matrix requires a positive finite diagonal.");
   matrix_->ResetTranspose();
   UpdateValues(stiffness_local_, mass_scale, mass_local_, matrix_->GetDiagMemoryData());
   UpdateValues(stiffness_remote_, mass_scale, mass_remote_, matrix_->GetOffdMemoryData());
   matrix_->HypreRead();
   mass_scale_ = mass_scale;
}

mfem::real_t AffineShiftedMatrix::ScaledRowSumBound()
{
   MFEM_VERIFY(mass_scale_ > 0.0, "Update the affine matrix before computing its bound.");
   const mfem::real_t stiffness_scale = mass_scale_ > 1.0 ? 1.0 / mass_scale_ : 1.0;
   const mfem::real_t mass_scale = mass_scale_ > 1.0 ? 1.0 : mass_scale_;
   add(stiffness_scale, stiffness_row_sums_, mass_scale, mass_row_sums_, numerator_);
   add(stiffness_scale, stiffness_diagonal_, mass_scale, mass_diagonal_, denominator_);
   numerator_ /= denominator_;
   const mfem::real_t local_bound = numerator_.Size() ? numerator_.Max() : 0.0;
   mfem::real_t global_bound = 0.0;
   MPI_Allreduce(&local_bound, &global_bound, 1, MFEM_MPI_REAL_T, MPI_MAX,
                 matrix_->GetComm());
   global_bound *= 1.0 + 128.0 * std::numeric_limits<mfem::real_t>::epsilon();
   global_bound = std::nextafter(global_bound,
                                 std::numeric_limits<mfem::real_t>::infinity());
   MFEM_VERIFY(std::isfinite(global_bound) && global_bound > 0.0,
               "Invalid cached scaled row-sum bound.");
   return global_bound;
}

}
}
