#ifndef MFEM_MESHFREE_COLLOCATION_HPP
#define MFEM_MESHFREE_COLLOCATION_HPP

#include "point_space.hpp"

namespace mfem
{
namespace meshfree
{

/** Assemble one matrix per scalar functional, applied componentwise.
    Row r*vdim+c evaluates component c at query row_points[r]; columns follow
    the trial coefficient order. All components reuse the same scalar basis row.
    No PDE signs, coefficients or boundary rules are applied.
    On numerical rejection, report the query and return an empty vector. */
std::vector<std::unique_ptr<SparseMatrix>> AssembleCollocationMatrices(
   const PointSpace &trial, const PointSet &queries,
   const Array<int> &row_points,
   const std::vector<StencilFunctional> &functionals,
   std::ostream &out);

/** Form A_II and replace f_I by f_I - A_IB g_B from interior collocation
    rows. free_dofs[r] is the trial coefficient index of interior unknown r;
    remaining columns use prescribed values in full trial coefficient order.
    The input matrix is not modified and need not have reciprocal entries. */
std::unique_ptr<SparseMatrix> ReduceDirichletSystem(
   const SparseMatrix &rows, const Array<int> &free_dofs,
   const Vector &prescribed, Vector &rhs);

}
}
#endif
