#ifndef HYBRID_AFFINE_SHIFTED_MATRIX_HPP
#define HYBRID_AFFINE_SHIFTED_MATRIX_HPP

#include "mfem.hpp"

#include <memory>

namespace hybrid
{
namespace detail
{

class AffineShiftedMatrix
{
public:
   AffineShiftedMatrix(const mfem::HypreParMatrix &stiffness,
                       const mfem::HypreParMatrix &mass,
                       const mfem::Array<int> &essential_dofs);

   void Update(mfem::real_t mass_scale);
   mfem::HypreParMatrix &Matrix() { return *matrix_; }
   const mfem::HypreParMatrix &Matrix() const { return *matrix_; }
   const mfem::Vector &Diagonal() const { return diagonal_; }
   mfem::real_t ScaledRowSumBound();

private:
   std::unique_ptr<mfem::HypreParMatrix> matrix_;
   mfem::Vector stiffness_local_, mass_local_;
   mfem::Vector stiffness_remote_, mass_remote_;
   mfem::Vector stiffness_diagonal_, mass_diagonal_;
   mfem::Vector stiffness_row_sums_, mass_row_sums_;
   mfem::Vector diagonal_, numerator_, denominator_;
   mfem::real_t mass_scale_ = 0.0;
};

}
}

#endif
