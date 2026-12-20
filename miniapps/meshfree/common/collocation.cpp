#include "collocation.hpp"

namespace mfem
{
namespace meshfree
{

std::vector<std::unique_ptr<SparseMatrix>> AssembleCollocationMatrices(
   const PointSpace &trial, const PointSet &queries,
   const Array<int> &row_points,
   const std::vector<StencilFunctional> &functionals,
   std::ostream &out)
{
   std::shared_ptr<const PointBasis> basis = trial.Tabulate(queries, row_points, functionals, out);
   std::vector<std::unique_ptr<SparseMatrix>> matrices;
   if (!basis) { return matrices; }
   for (int functional_index = 0; functional_index < basis->NumFunctionals(); ++functional_index)
   {
      matrices.push_back(PointBasisOperator(trial, basis, functional_index).Assemble());
   }
   return matrices;
}

std::unique_ptr<SparseMatrix> ReduceDirichletSystem(
   const SparseMatrix &rows, const Array<int> &free_dofs,
   const Vector &prescribed, Vector &rhs)
{
   const int size = free_dofs.Size();
   MFEM_VERIFY(rows.Finalized() && rows.Height() == size &&
               rhs.Size() == size && rows.Width() == prescribed.Size(),
               "Invalid Dirichlet system dimensions.");
   Array<int> reduced(rows.Width());
   reduced = -1;
   const auto free = free_dofs.HostRead();
   for (int index = 0; index < size; ++index)
   {
      const int dof = free[index];
      MFEM_VERIFY(dof >= 0 && dof < rows.Width() && reduced[dof] < 0,
                  "Invalid or repeated free DOF.");
      reduced[dof] = index;
   }
   auto matrix = std::make_unique<SparseMatrix>(size);
   const auto offsets = rows.HostReadI(), columns = rows.HostReadJ();
   const auto values = rows.HostReadData();
   const auto boundary = prescribed.HostRead();
   auto lifted = rhs.HostReadWrite();
   for (int row = 0; row < size; ++row)
   {
      for (int entry = offsets[row]; entry < offsets[row+1]; ++entry)
      {
         const int full = columns[entry], column = reduced[full];
         if (column < 0) { lifted[row] -= values[entry]*boundary[full]; }
         else { matrix->Add(row, column, values[entry]); }
      }
   }
   matrix->Finalize();
   return matrix;
}

}
}
