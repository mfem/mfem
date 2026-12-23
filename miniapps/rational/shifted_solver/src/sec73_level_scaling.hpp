#ifndef HYBRID_SEC73_LEVEL_SCALING_HPP
#define HYBRID_SEC73_LEVEL_SCALING_HPP

#include "sec73_pmultigrid.hpp"

#include <cmath>
#include <limits>

namespace hybrid
{
namespace detail
{

struct Sec73LevelScaling
{
   mfem::Vector diagonal, row_majorants;
   mfem::real_t upper_bound;

   explicit Sec73LevelScaling(const mfem::ParBilinearForm &form,
                              Sec73CycleOptions::UniformCellRowBound uniform_bound = nullptr)
   {
      auto &space = *form.ParFESpace();
      MFEM_VERIFY(form.GetAssemblyLevel() == mfem::AssemblyLevel::PARTIAL &&
                  space.Conforming() && space.GetVDim() == 1 &&
                  dynamic_cast<const mfem::H1_FECollection *>(space.FEColl()),
                  "Expected a conforming scalar Neumann H1 partial-assembly level.");
      diagonal.SetSize(space.GetTrueVSize());
      form.AssembleDiagonal(diagonal);

      mfem::ParLinearForm local_sums(&space);
      local_sums = 0.0;
      mfem::Array<int> dofs;
      mfem::DenseMatrix element_matrix;
      mfem::Vector sums;
      for (int element = 0; element < space.GetNE(); ++element)
      {
         if (uniform_bound && !element) { uniform_bound(form, sums); }
         if (!uniform_bound)
         {
            form.ComputeElementMatrix(element, element_matrix);
            element_matrix.GetRowl1(sums);
         }
         if (!uniform_bound || !element)
         {
            const auto eps = std::numeric_limits<mfem::real_t>::epsilon();
            sums *= 1.0 + 8.0 * (sums.Size() + 8) * eps;
         }
         space.GetElementDofs(element, dofs);
         local_sums.AddElementVector(dofs, sums);
      }
      row_majorants.SetSize(space.GetTrueVSize());
      local_sums.ParallelAssemble(row_majorants);
      auto *rows = row_majorants.HostReadWrite();
      for (int row = 0; row < row_majorants.Size(); ++row)
      {
         rows[row] = std::nextafter(rows[row], std::numeric_limits<mfem::real_t>::infinity());
      }
      const mfem::Array<int> no_essential_dofs;
      upper_bound = mfem::Chebyshev4Smoother::MaxScaledAbsRowSum(
                       row_majorants, diagonal, no_essential_dofs, space.GetComm());
   }
};

std::unique_ptr<mfem::Solver> MakeSec73Smoother(Sec73Smoother kind, int degree,
                                                const mfem::Operator &op,
                                                const Sec73LevelScaling &scaling,
                                                const mfem::Array<int> &essential);

}
}

#endif
