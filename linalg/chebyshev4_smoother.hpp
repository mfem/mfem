#ifndef MFEM_CHEBYSHEV4_SMOOTHER_HPP
#define MFEM_CHEBYSHEV4_SMOOTHER_HPP

#include "operator.hpp"

namespace mfem
{

/** @brief Diagonally preconditioned fourth-kind Chebyshev smoother for a
    symmetric positive definite operator.

    For order k, the plain error polynomial at t in the spectrum of
    D^{-1} A / lambda_max is W_k(1-2t)/(2k+1). The optimized variant weights
    only the accumulated correction, not the residual recurrence (Phillips &
    Fischer, Algorithm 2.2 and Table 5, arXiv:2210.03179; see also Lottes,
    arXiv:2202.08830).

    Mult uses k-1 operator applications from a zero guess, or k applications
    in iterative mode, with no additional global reductions. */
class Chebyshev4Smoother : public Solver
{
public:
   enum class Kind { FOURTH, OPT_FOURTH };
   static constexpr Kind FOURTH = Kind::FOURTH;
   static constexpr Kind OPT_FOURTH = Kind::OPT_FOURTH;
   static constexpr int MAX_OPT_ORDER = 16;

   /** @brief Construct with an explicit upper bound on rho(D^{-1} A).

       @a oper must outlive the smoother. D is the supplied @a diagonal, with
       ones substituted at @a ess_tdofs, where @a oper must have an isolated
       identity block (DIAG_ONE).
       Nonessential entries must be finite and positive. Neither the diagonal
       nor the essential list is borrowed. Construction is noncollective: the
       caller supplies the same global bound, order and kind on every rank.
       A power/Ritz estimate is not a certified upper bound.
       @a order must be positive, and at most MAX_OPT_ORDER for OPT_FOURTH. */
   Chebyshev4Smoother(const Operator &oper, const Vector &diagonal,
                      const Array<int> &ess_tdofs, int order, real_t lambda_max,
                      Kind kind = OPT_FOURTH);

   /** @brief Bound rho(D^{-1} A) by the maximum scaled absolute row sum.

       For each owned free true dof i, @a abs_row_sums[i] must majorize
       sum_j |A_ij| over ALL global columns, including off-rank contributions.
       For example, accumulate element absolute row majorants to true dofs
       before taking the maximum. A*1 or sums over a local diagonal block do
       not suffice. The caller is responsible for rounding when accumulating
       these majorants; this helper rounds the final row scaling outward.
       Essential rows contribute exactly one, ignoring their input slots.

       In MPI builds this setup call is collective on the required level
       communicator (MPI_COMM_SELF for a serial level). Empty owners must
       participate; the level as a whole must be nonempty. No communicator or
       row data is retained. Pass the result as the constructor's lambda_max. */
   static real_t MaxScaledAbsRowSum(const Vector &abs_row_sums,
                                    const Vector &diagonal,
                                    const Array<int> &ess_tdofs
#ifdef MFEM_USE_MPI
                                    , MPI_Comm comm
#endif
                                   );

   /// Apply a zero-guess correction, or add the correction for b-Ax to x.
   void Mult(const Vector &b, Vector &x) const override;

   /// The zero-guess correction operator is symmetric for symmetric A.
   void MultTranspose(const Vector &b, Vector &x) const override { Mult(b, x); }

   /// Accept only the setup operator; rebuild if its diagonal or bound changes.
   void SetOperator(const Operator &op) override;

   int GetOrder() const { return order; }
   real_t GetLambdaMax() const { return lambda_max; }
   MemoryClass GetMemoryClass() const override { return Device::GetMemoryClass(); }

private:
   const Operator &oper;
   const int order;
   const real_t lambda_max;
   const real_t *weights;
   Vector scaled_inverse;
   mutable Vector residual, direction, action;
};

}

#endif
