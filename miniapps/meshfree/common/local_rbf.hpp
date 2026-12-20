#ifndef MFEM_MESHFREE_LOCAL_RBF_HPP
#define MFEM_MESHFREE_LOCAL_RBF_HPP

#include "point_space.hpp"
#include <functional>
#include <limits>

namespace mfem
{
namespace meshfree
{
#if defined(MFEM_USE_LAPACK) && defined(MFEM_USE_DOUBLE)

/// Outcome of testing one RBF-FD support and its requested functionals.
enum class LocalRBFFailure
{
   None, InsufficientSources, CoincidentSources, InvalidScale, SvdFailure,
   PolynomialRank, PolynomialCondition, AugmentedRank, AugmentedCondition,
   Factorization, BackwardError, PolynomialMoments, UnrepresentableWeights,
   NonfiniteFieldValue
};

const char *LocalRBFFailureName(LocalRBFFailure failure);

/** One attempted support, with source IDs in selection order. Unevaluated
    spectra have rank zero; unevaluated errors and conditions are infinite.
    Errors are maxima over requested functionals. On acceptance the weight
    norm is the largest physical column one-norm scaled by rho^order. */
struct LocalRBFAttempt
{
   struct Spectrum
   {
      int rank = 0;
      real_t condition = std::numeric_limits<real_t>::infinity();
   };
   int requested = 0;
   long double search_radius = 0;
   real_t scale = 0;
   std::vector<std::uint64_t> source_ids;
   Spectrum polynomial, augmented;
   real_t backward_error = std::numeric_limits<real_t>::infinity();
   real_t moment_error = std::numeric_limits<real_t>::infinity();
   real_t scaled_weight_norm = 0;
   /// Index of a rejected RHS, or -1 for shared failures and accepted rows.
   int failed_functional = -1;
   LocalRBFFailure failure = LocalRBFFailure::None;
};

/** Cubic polyharmonic spline interpolation augmented by degree-three polynomials.
    Each batch assembles local matrices on the configured MFEM device and
    shares one LU across all requested functionals. CUDA/HIP use vendor SVD;
    CPU/debug use LAPACK. Weight construction uses host neighbor indices,
    coordinate normalization and final residual/moment checks. Direct
    evaluation solves for one interpolant per field component and evaluates
    all requested functionals on device without any weight solve. With an
    explicit device/debug search, direct evaluation validates and
    consumes the fixed-stride indices on device, including normalization and
    coefficient gathers. Retry scheduling and solver status still use the host.
    Rejected queries return a reason, not partial weights. */
class LocalRBFApproximation final : public PointApproximation
{
public:
   /// Weight construction only: called once per query with its ordered history.
   /// Direct field evaluation does not construct or report weight rows.
   using Report = std::function<void(const PointBasisWeights &,
                                     const std::vector<LocalRBFAttempt> &)>;

   /** nominal_spacing is the physical spacing h, not the generator's 1/h.
       Evaluators copy the optional report callback; any referenced state must
       outlive its use. The result and history are valid during the call. All
       numerical checks run even without a callback. */
   explicit LocalRBFApproximation(real_t nominal_spacing, Report report = {});
   /** Reuse this nonnull search across evaluators, batches and fields.
       The PointSpace must use the same source PointSet object as the search. */
   LocalRBFApproximation(std::shared_ptr<const PointNeighborSearch> search,
                         real_t nominal_spacing, Report report = {});
   bool IsInterpolatory() const override { return true; }

private:
   std::unique_ptr<PointBasisEvaluator> CreateEvaluator(
      std::shared_ptr<const PointSet> sources,
      const std::vector<StencilFunctional> &functionals) const override;

   const real_t spacing;
   const Report report;
   std::shared_ptr<const PointNeighborSearch> search;
};
#endif
}
}
#endif
