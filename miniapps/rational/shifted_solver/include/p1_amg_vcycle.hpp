#ifndef HYBRID_P1_AMG_VCYCLE_HPP
#define HYBRID_P1_AMG_VCYCLE_HPP

#include "mfem.hpp"

#include <memory>

namespace hybrid
{

namespace detail
{
class AffineShiftedMatrix;
}

class P1AMGVcycle : public mfem::Solver
{
public:
   explicit P1AMGVcycle(mfem::ParFiniteElementSpace &fine_space,
                        int chebyshev_degree = 3,
                        const mfem::Array<int> &essential_true_dofs = {});

   ~P1AMGVcycle() override;

   void SetOperator(const mfem::Operator &op) override;
   void SetOperatorPair(const mfem::HypreParMatrix &stiffness,
                        const mfem::HypreParMatrix &mass);
   void SetShiftedOperator(const mfem::HypreParMatrix &matrix,
                           mfem::real_t mass_scale,
                           const mfem::Vector &diagonal,
                           mfem::real_t eigenvalue_upper_bound);
   void Mult(const mfem::Vector &load, mfem::Vector &solution) const override;
   void MultTranspose(const mfem::Vector &load,
                      mfem::Vector &solution) const override;

   const mfem::HypreParMatrix &Prolongation() const;
   const mfem::HypreParMatrix &CoarseMatrix() const;
   const mfem::OperatorChebyshevSmoother &FineSmoother() const;
   mfem::real_t ScaledEigenvalueUpperBound() const;
   HYPRE_BigInt CoarseTrueSize() const;
   const mfem::Array<int> &EssentialCoarseTrueDofs() const;

private:
   void VerifySpace() const;
   void VerifySetup() const;
   void BuildSolvers();

   mfem::ParFiniteElementSpace &fine_space_;
   int chebyshev_degree_;
   long space_sequence_;
   long mesh_sequence_;
   mfem::H1_FECollection coarse_collection_;
   mfem::ParFiniteElementSpace coarse_space_;
   std::unique_ptr<mfem::PRefinementTransferOperator> transfer_;
   std::unique_ptr<mfem::HypreParMatrix> constrained_prolongation_;
   const mfem::HypreParMatrix *unconstrained_prolongation_ = nullptr;
   const mfem::HypreParMatrix *prolongation_ = nullptr;
   const mfem::HypreParMatrix *fine_matrix_ = nullptr;
   std::unique_ptr<mfem::HypreParMatrix> coarse_matrix_;
   std::unique_ptr<detail::AffineShiftedMatrix> coarse_family_;
   mfem::Vector diagonal_;
   mfem::Array<int> essential_dofs_;
   mfem::Array<int> coarse_essential_dofs_;
   bool has_essential_dofs_ = false;
   mfem::real_t eigenvalue_upper_bound_ = 0.0;
   std::unique_ptr<mfem::OperatorChebyshevSmoother> smoother_;
   std::unique_ptr<mfem::HypreBoomerAMG> coarse_solver_;
   mutable mfem::Vector residual_;
   mutable mfem::Vector correction_;
   mutable mfem::Vector coarse_load_;
   mutable mfem::Vector coarse_solution_;
};

}

#endif
