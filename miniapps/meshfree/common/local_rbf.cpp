#include "local_rbf.hpp"
#if defined(MFEM_USE_LAPACK) && defined(MFEM_USE_DOUBLE)
#include "point_search.hpp"
#include "rbf_spectrum.hpp"
#include "detail/squared_distance.hpp"
#include "linalg/kernels.hpp"
#include <algorithm>
#include <cmath>

namespace mfem
{
namespace meshfree
{
const char *LocalRBFFailureName(LocalRBFFailure failure)
{
   switch (failure)
   {
      case LocalRBFFailure::None: return "none";
      case LocalRBFFailure::InsufficientSources: return "insufficient sources";
      case LocalRBFFailure::CoincidentSources: return "coincident sources";
      case LocalRBFFailure::InvalidScale: return "invalid distance or scale";
      case LocalRBFFailure::SvdFailure: return "SVD failed";
      case LocalRBFFailure::PolynomialRank: return "polynomial rank";
      case LocalRBFFailure::PolynomialCondition: return "polynomial condition";
      case LocalRBFFailure::AugmentedRank: return "augmented rank";
      case LocalRBFFailure::AugmentedCondition: return "augmented condition";
      case LocalRBFFailure::Factorization: return "LU factorization";
      case LocalRBFFailure::BackwardError: return "local solve backward error";
      case LocalRBFFailure::PolynomialMoments: return "polynomial moments";
      case LocalRBFFailure::UnrepresentableWeights: return "unrepresentable weights";
      case LocalRBFFailure::NonfiniteFieldValue: return "nonfinite field evaluation";
   }
   return "unknown stencil failure";
}

namespace
{

constexpr real_t epsilon = std::numeric_limits<real_t>::epsilon();
constexpr real_t moment_limit = 1e-10;

struct FunctionalData
{
   StencilFunctional::Kind kind;
   int first, second, order;
};

struct PolynomialTerm
{
   int powers[3], degree;
};

MFEM_HOST_DEVICE real_t MonomialAction(FunctionalData functional, const PolynomialTerm &term)
{
   if (term.degree != functional.order) { return 0; }
   using Kind = StencilFunctional::Kind;
   const int first = functional.first, second = functional.second;
   const auto powers = term.powers;
   switch (functional.kind)
   {
      case Kind::Value: return 1;
      case Kind::First: return powers[first] == 1;
      case Kind::Second:
         return first == second ? powers[first] == 2 :
                powers[first] == 1 && powers[second] == 1;
      case Kind::Laplacian: return powers[0] == 2 || powers[1] == 2 || powers[2] == 2;
   }
   MFEM_ABORT_KERNEL("Unknown stencil functional.");
   return 0;
}

MFEM_HOST_DEVICE real_t CubicKernelAction(FunctionalData functional, const real_t *site,
                                          real_t radius, int dim)
{
   if (radius == 0) { return 0; }
   using Kind = StencilFunctional::Kind;
   const int first = functional.first, second = functional.second;
   switch (functional.kind)
   {
      case Kind::Value: return radius*radius*radius;
      case Kind::First: return -3*radius*site[first];
      case Kind::Second:
         return 3*((first == second ? radius : 0) +
                   (site[first]/radius)*site[second]);
      case Kind::Laplacian: return 3*(dim+1)*radius;
   }
   MFEM_ABORT_KERNEL("Unknown stencil functional.");
   return 0;
}

Array<PolynomialTerm> PolynomialTerms(int dimension)
{
   Array<PolynomialTerm> terms;
   for (int degree = 0; degree <= 3; ++degree)
   {
      for (int first = 0; first <= degree; ++first)
      {
         for (int second = 0; second <= degree-first; ++second)
         {
            const int third = degree-first-second;
            if (dimension == 3 || !third)
            { terms.Append(PolynomialTerm{{first, second, third}, degree}); }
         }
      }
   }
   return terms;
}

LocalRBFFailure CheckFunctionalSolution(const DenseMatrix &system, long double matrix_norm,
                                        const real_t *rhs, const real_t *solution, int order,
                                        int count, const real_t *physical, LocalRBFAttempt &attempt)
{
   const int size = system.Height();
   const real_t previous_moment_error = attempt.moment_error;
   attempt.moment_error = infinity();
   long double residual_norm = 0;
   real_t rhs_norm = 0, solution_norm = 0;
   for (int equation_index = 0; equation_index < size; ++equation_index)
   {
      if (!std::isfinite(solution[equation_index]))
      {
         attempt.backward_error = infinity();
         return LocalRBFFailure::BackwardError;
      }
      rhs_norm = std::max(rhs_norm, std::abs(rhs[equation_index]));
      solution_norm = std::max(solution_norm, std::abs(solution[equation_index]));
      long double residual = -rhs[equation_index];
      for (int basis_index = 0; basis_index < size; ++basis_index)
      {
         residual += static_cast<long double>(system(equation_index, basis_index))*solution[basis_index];
      }
      residual_norm = std::max(residual_norm, std::abs(residual));
   }
   const long double denom = matrix_norm*solution_norm + rhs_norm;
   const real_t error = denom > 0 ? residual_norm/denom :
                        (residual_norm == 0 ? 0 : infinity());
   attempt.backward_error = std::max(attempt.backward_error, error);
   if (!(error <= 100*size*epsilon))
   {
      return LocalRBFFailure::BackwardError;
   }

   const long double scale = attempt.scale;
   std::vector<long double> rescaled(count);
   long double weight_norm = 0;
   for (int support_slot = 0; support_slot < count; ++support_slot)
   {
      long double value = physical[support_slot];
      if (!std::isfinite(value))
      {
         return LocalRBFFailure::UnrepresentableWeights;
      }
      for (int power = 0; power < order; ++power) { value *= scale; }
      rescaled[support_slot] = value;
      weight_norm += std::abs(value);
   }
   long double scaled_error = 0, physical_error = 0;
   for (int equation_index = count; equation_index < size; ++equation_index)
   {
      long double scaled = -rhs[equation_index], returned = -rhs[equation_index];
      for (int support_slot = 0; support_slot < count; ++support_slot)
      {
         const long double basis = system(equation_index, support_slot);
         scaled += basis*solution[support_slot];
         returned += basis*rescaled[support_slot];
      }
      scaled_error = std::max(scaled_error, std::abs(scaled));
      physical_error = std::max(physical_error, std::abs(returned));
   }
   attempt.moment_error = std::max(previous_moment_error,
                                   real_t(std::max(scaled_error, physical_error)));
   if (!(scaled_error <= moment_limit))
   {
      return LocalRBFFailure::PolynomialMoments;
   }
   if (!(physical_error <= moment_limit))
   {
      return LocalRBFFailure::UnrepresentableWeights;
   }
   attempt.scaled_weight_norm = std::max(attempt.scaled_weight_norm,
                                         real_t(weight_norm));
   return LocalRBFFailure::None;
}

LocalRBFFailure CheckSolution(const DenseMatrix &system, const DenseMatrix &rhs,
                              const std::vector<StencilFunctional> &functionals,
                              int count, const real_t *solution, const real_t *physical,
                              LocalRBFAttempt &attempt)
{
   const int size = system.Height();
   long double matrix_norm = 0;
   for (int equation_index = 0; equation_index < size; ++equation_index)
   {
      long double row_norm = 0;
      for (int basis_index = 0; basis_index < size; ++basis_index)
      { row_norm += std::abs(system(equation_index, basis_index)); }
      matrix_norm = std::max(matrix_norm, row_norm);
   }
   attempt.backward_error = attempt.moment_error = 0;
   for (int functional_index = 0; functional_index < rhs.Width(); ++functional_index)
   {
      const auto failure = CheckFunctionalSolution(system, matrix_norm, rhs.GetColumn(functional_index),
                                                   solution+functional_index*size,
                                                   functionals[functional_index].Order(), count,
                                                   physical+functional_index*count, attempt);
      if (failure != LocalRBFFailure::None)
      {
         attempt.failed_functional = functional_index;
         return failure;
      }
   }
   return LocalRBFFailure::None;
}

struct QueryWork
{
   LocalRBFAttempt attempt;
   std::vector<LocalRBFAttempt> history;
   bool finished = false;
};

long double EnclosingRadius(const real_t *center, const real_t *site, int dim,
                            real_t spacing)
{
   long double width = 0;
   for (int axis = 0; axis < dim; ++axis)
   { width = std::max(width, std::abs(static_cast<long double>(center[axis]) - site[axis])); }
   if (width == 0) { return 2.0L*spacing; }
   int width_exp = std::numeric_limits<real_t>::max_exponent + 1, spacing_exp;
   if (std::isfinite(width)) { std::frexp(width, &width_exp); }
   std::frexp(spacing, &spacing_exp);
   int doublings = std::max(1, width_exp - spacing_exp);
   auto outside = [&](int shift)
   { return detail::ExactSquaredDifference::CompareRadius(center, site, dim, spacing, shift) > 0; };
   while (outside(doublings)) { ++doublings; }
   while (doublings > 1 && !outside(doublings-1)) { --doublings; }
   return std::ldexp(static_cast<long double>(spacing), doublings);
}

Array<int> CheckSpectra(internal::RBFSpectrumSolver &solver, const DenseTensor &matrices,
                        const Array<int> &queries, bool polynomial, std::vector<QueryWork> &work)
{
   Array<internal::MeasuredSpectrum> results;
   solver.Measure(matrices, polynomial ? 1e8 : 1e10, results);
   const auto measured = results.HostRead();
   Array<int> accepted;
   for (int slot = 0; slot < queries.Size(); ++slot)
   {
      auto &attempt = work[queries[slot]].attempt;
      const auto &spectrum = measured[slot];
      if (spectrum.status == internal::SpectrumStatus::Failed)
      { attempt.failure = LocalRBFFailure::SvdFailure; continue; }
      (polynomial ? attempt.polynomial : attempt.augmented) = {spectrum.rank, spectrum.condition};
      if (spectrum.status == internal::SpectrumStatus::RankDeficient)
      {
         attempt.failure = polynomial ? LocalRBFFailure::PolynomialRank : LocalRBFFailure::AugmentedRank;
      }
      else if (spectrum.status == internal::SpectrumStatus::IllConditioned)
      {
         attempt.failure = polynomial ? LocalRBFFailure::PolynomialCondition : LocalRBFFailure::AugmentedCondition;
      }
      else { accepted.Append(slot); }
   }
   return accepted;
}

void BuildPolynomialBatch(const DenseTensor &normalized, const Array<PolynomialTerm> &terms,
                          DenseTensor &polynomial)
{
   const int dim = normalized.SizeI(), count = normalized.SizeJ(), batch = normalized.SizeK();
   const int num_terms = terms.Size();
   auto sites = Reshape(normalized.Read(), dim, count, batch);
   auto basis = terms.Read();
   auto output = polynomial.Write();
   mfem::forall(polynomial.TotalSize(), [=] MFEM_HOST_DEVICE (int entry)
   {
      const int support_slot = entry%count, term = entry/count%num_terms, slot = entry/(count*num_terms);
      real_t value = 1;
      for (int axis = 0; axis < dim; ++axis)
      {
         for (int power = 1; power <= basis[term].powers[axis]; ++power)
         { value *= sites(axis, support_slot, slot)/power; }
      }
      output[entry] = value;
   });
}

void BuildSystemBatch(const DenseTensor &normalized, const DenseTensor &polynomial,
                      const Array<int> &selected, DenseTensor &systems)
{
   const int dim = normalized.SizeI(), count = normalized.SizeJ(), batch = normalized.SizeK();
   const int size = systems.SizeI();
   auto sites = Reshape(normalized.Read(), dim, count, batch);
   auto poly = Reshape(polynomial.Read(), count, polynomial.SizeJ(), batch);
   auto selected_slots = selected.Read();
   auto matrix = systems.Write();
   mfem::forall(systems.TotalSize(), [=] MFEM_HOST_DEVICE (int entry)
   {
      const int equation_index = entry%size, basis_index = entry/size%size;
      const int slot = selected_slots[entry/(size*size)];
      real_t value = 0;
      if (equation_index < count && basis_index < count)
      {
         real_t squared = 0;
         for (int axis = 0; axis < dim; ++axis)
         {
            const real_t delta = sites(axis, equation_index, slot)-sites(axis, basis_index, slot);
            squared += delta*delta;
         }
         const real_t radius = sqrt(squared);
         value = radius*radius*radius;
      }
      else if (equation_index < count) { value = poly(equation_index, basis_index-count, slot); }
      else if (basis_index < count) { value = poly(basis_index, equation_index-count, slot); }
      matrix[entry] = value;
   });
}

MFEM_HOST_DEVICE real_t FunctionalEntry(FunctionalData action, int basis_index, int count,
                                        const real_t *sites, int dim, const PolynomialTerm *basis)
{
   if (basis_index >= count) { return MonomialAction(action, basis[basis_index-count]); }
   const real_t *site = sites+basis_index*dim;
   real_t squared = 0;
   for (int axis = 0; axis < dim; ++axis) { squared += site[axis]*site[axis]; }
   return CubicKernelAction(action, site, sqrt(squared), dim);
}

void BuildFunctionalBatch(const DenseTensor &normalized, const Array<int> &selected,
                          const Array<PolynomialTerm> &terms, const Array<FunctionalData> &functionals,
                          DenseTensor &rhs)
{
   const int dim = normalized.SizeI(), count = normalized.SizeJ();
   const int size = rhs.SizeI(), num_functionals = rhs.SizeJ();
   auto sites = normalized.Read();
   auto selected_slots = selected.Read();
   auto basis = terms.Read();
   auto actions = functionals.Read();
   auto right = rhs.Write();
   mfem::forall(rhs.TotalSize(), [=] MFEM_HOST_DEVICE (int entry)
   {
      const int basis_index = entry%size, functional_index = entry/size%num_functionals;
      const int slot = selected_slots[entry/(size*num_functionals)];
      right[entry] = FunctionalEntry(actions[functional_index], basis_index, count,
                                     sites+slot*count*dim, dim, basis);
   });
}

void SolveBatch(const DenseTensor &systems, const DenseTensor &rhs, const Array<int> &accepted,
                const Array<int> &query_slots, int count, const PointNeighborBatch &neighbors,
                const std::vector<StencilFunctional> &functionals,
                std::vector<QueryWork> &work, std::vector<PointBasisWeights> &stencils)
{
   const int batch = accepted.Size();
   if (!batch) { return; }
   const int size = systems.SizeI(), num_functionals = rhs.SizeJ();
   Vector factors(batch*size*size), solutions(batch*size*num_functionals), scales(batch);
   Vector weights(batch*count*num_functionals);
   Array<int> pivots(batch*size), success(batch), orders(num_functionals);
   for (int functional_index = 0; functional_index < num_functionals; ++functional_index)
   { orders[functional_index] = functionals[functional_index].Order(); }
   for (int local = 0; local < batch; ++local)
   {
      scales[local] = work[query_slots[accepted[local]]].attempt.scale;
   }
   const auto slots = accepted.Read();
   const auto matrices = systems.Read(), right = rhs.Read();
   real_t *lu = factors.Write(), *sol = solutions.Write(), *physical = weights.Write();
   mfem::forall(factors.Size(), [=] MFEM_HOST_DEVICE (int entry)
   {
      const int stride = size*size;
      lu[entry] = matrices[slots[entry/stride]*stride+entry%stride];
   });
   mfem::forall(solutions.Size(), [=] MFEM_HOST_DEVICE (int entry)
   {
      const int stride = size*num_functionals;
      sol[entry] = right[slots[entry/stride]*stride+entry%stride];
   });
   int *pivot = pivots.Write(), *ok = success.Write();
   const real_t *scale = scales.Read();
   const int *order = orders.Read();
   mfem::forall(batch, [=] MFEM_HOST_DEVICE (int local)
   {
      real_t *matrix = lu+local*size*size;
      int *perm = pivot+local*size;
      ok[local] = kernels::LUFactor(matrix, size, perm);
      if (!ok[local]) { return; }
      for (int functional_index = 0; functional_index < num_functionals; ++functional_index)
      {
         const int block = local*num_functionals+functional_index;
         real_t *solution = sol+block*size;
         kernels::LUSolve(matrix, size, perm, solution);
         for (int support_slot = 0; support_slot < count; ++support_slot)
         {
            real_t value = solution[support_slot];
            for (int power = 0; power < order[functional_index]; ++power) { value /= scale[local]; }
            physical[block*count+support_slot] = value;
         }
      }
   });
   const real_t *solved = solutions.HostRead(), *returned = weights.HostRead();
   const int *ok_host = success.HostRead();
   const int *host_slots = accepted.HostRead();
   const int *sources = neighbors.source_indices.HostRead();
   systems.HostRead();
   rhs.HostRead();
   for (int local = 0; local < batch; ++local)
   {
      const int slot = host_slots[local], query_slot = query_slots[slot];
      QueryWork &query = work[query_slot];
      const real_t *values = returned+local*count*num_functionals;
      query.attempt.failure = ok_host[local] ?
                              CheckSolution(systems(slot), rhs(slot), functionals, count,
                                            solved+local*size*num_functionals, values, query.attempt) :
                              LocalRBFFailure::Factorization;
      if (query.attempt.failure != LocalRBFFailure::None) { continue; }
      PointBasisWeights &stencil = stencils[query_slot];
      stencil.weights.SetSize(count, num_functionals);
      std::copy_n(values, count*num_functionals, stencil.weights.Data());
      stencil.source_indices.SetSize(count);
      std::copy_n(sources + query_slot*neighbors.stride, count, stencil.source_indices.HostWrite());
   }
}

class LocalRBFEvaluator final : public PointBasisEvaluator
{
public:
   LocalRBFEvaluator(std::shared_ptr<const PointNeighborSearch> search, real_t spacing,
                  const std::vector<StencilFunctional> &functionals,
                  const LocalRBFApproximation::Report &report);
   std::vector<PointBasisWeights> ComputeWeights(
      const PointSet &queries, const Array<int> &indices) const override;

private:
   bool ApplyBatch(const PointSet &queries, const Array<int> &indices,
                   FieldView field, int first_slot, std::ostream &errors) const override;
   template <typename Solve>
   void VisitSystems(const PointSet &queries, const Array<int> &indices,
                     PointNeighborBatch &neighbors, std::vector<QueryWork> &work, bool direct, Solve solve) const;

   std::shared_ptr<const PointNeighborSearch> search;
   const real_t spacing;
   std::vector<StencilFunctional> functionals;
   Array<PolynomialTerm> terms;
   Array<FunctionalData> actions;
   LocalRBFApproximation::Report report;
   const std::vector<std::uint64_t> &duplicate_ids;
};

LocalRBFEvaluator::LocalRBFEvaluator(
   std::shared_ptr<const PointNeighborSearch> neighbor_search, real_t nominal_spacing,
   const std::vector<StencilFunctional> &requested,
   const LocalRBFApproximation::Report &report)
   : search(std::move(neighbor_search)), spacing(nominal_spacing),
     functionals(requested), terms(PolynomialTerms(search->Sources()->Dimension())), report(report),
     duplicate_ids(search->CoincidentSourceIds())
{
   for (const auto &action : functionals)
   {
      actions.Append(FunctionalData{action.GetKind(), action.FirstAxis(), action.SecondAxis(), action.Order()});
   }
}


void Reject(PointBasisWeights &stencil, const LocalRBFAttempt &attempt)
{
   stencil.failure = LocalRBFFailureName(attempt.failure);
   if (attempt.failed_functional >= 0)
   {
      stencil.failure += " (functional " + std::to_string(attempt.failed_functional) + ")";
   }
}

struct PrefixScales
{
   enum class Status { Valid, SearchFailed, InvalidIndex };
   real_t scale[3];
   Status status;
};

void MeasureDevicePrefixes(const PointSet &sources, const PointSet &queries, const Array<int> &indices,
                           const PointNeighborBatch &neighbors, int num_terms, Array<PrefixScales> &prefixes)
{
   const int batch = indices.Size(), dim = sources.Dimension(), stride = neighbors.stride;
   const int num_sources = sources.Size();
   const auto order = indices.Read(), source = neighbors.source_indices.Read();
   const auto failures = neighbors.failures.Read();
   const auto counts = neighbors.candidate_counts.Read();
   const auto coordinates = sources.DeviceCoordinates(), centers = queries.DeviceCoordinates();
   prefixes.SetSize(batch);
   auto output = prefixes.Write();
   mfem::forall(batch, [=] MFEM_HOST_DEVICE (int slot)
   {
      PrefixScales result{};
      if (failures[slot] != SupportFailure::None || counts[slot] != stride)
      {
         result.status = PrefixScales::Status::SearchFailed;
         output[slot] = result;
         return;
      }
      for (int entry = 0; entry < stride; ++entry)
      {
         const int local = source[slot*stride+entry];
         if (local < 0 || local >= num_sources)
         {
            result.status = PrefixScales::Status::InvalidIndex;
            output[slot] = result;
            return;
         }
      }
      const auto center = centers+order[slot]*dim;
      for (int count = 2*num_terms; count <= stride; count += num_terms)
      {
         const auto farthest = coordinates+source[slot*stride+count-1]*dim;
         real_t scale = 0;
         for (int axis = 0; axis < dim; ++axis) { scale = hypot(scale, center[axis]-farthest[axis]); }
         result.scale[count/num_terms-2] = scale;
      }
      output[slot] = result;
   });
   const auto checked = prefixes.HostRead();
   bool valid_indices = true;
   for (int slot = 0; slot < batch; ++slot)
   {
      MFEM_VERIFY(checked[slot].status != PrefixScales::Status::SearchFailed, "Nearest RBF search failed.");
      valid_indices &= checked[slot].status == PrefixScales::Status::Valid;
   }
   MFEM_VERIFY(valid_indices, "Nearest RBF batch contains an invalid source index.");
}

void NormalizeDeviceSites(const PointSet &sources, const PointSet &queries, const Array<int> &indices,
                          const PointNeighborBatch &neighbors, const Array<int> &candidates,
                          const Array<PrefixScales> &prefixes, int level, DenseTensor &normalized)
{
   const int dim = normalized.SizeI(), count = normalized.SizeJ(), stride = neighbors.stride;
   const auto slots = candidates.Read(), order = indices.Read(), source = neighbors.source_indices.Read();
   const auto coordinates = sources.DeviceCoordinates(), centers = queries.DeviceCoordinates();
   const auto scales = prefixes.Read();
   auto sites = normalized.Write();
   mfem::forall(count*candidates.Size(), [=] MFEM_HOST_DEVICE (int entry)
   {
      const int slot = slots[entry/count];
      const auto point = coordinates+source[slot*stride+entry%count]*dim;
      const auto center = centers+order[slot]*dim;
      const real_t scale = scales[slot].scale[level];
      for (int axis = 0; axis < dim; ++axis)
      {
#ifdef MFEM_DEVICE_COMPILE
         const real_t delta = point[axis]-center[axis];
         sites[entry*dim+axis] = fabs(delta) > std::numeric_limits<real_t>::max() && scale > 1 ?
                                 (0.5*point[axis]-0.5*center[axis])/(0.5*scale) : delta/scale;
#else
         sites[entry*dim+axis] = (static_cast<long double>(point[axis])-center[axis])/scale;
#endif
      }
   });
}

void NormalizeHostSites(const PointSet &sources, const PointSet &queries, const int *order,
                        const PointNeighborBatch &neighbors, const Array<int> &candidates,
                        const std::vector<QueryWork> &work, DenseTensor &normalized)
{
   const int dim = normalized.SizeI(), count = normalized.SizeJ(), batch = candidates.Size();
   auto sites = Reshape(normalized.HostWrite(), dim, count, batch);
   const real_t *coordinates = sources.Coordinates(), *centers = queries.Coordinates();
   const int *source_indices = neighbors.source_indices.HostRead();
   for (int slot = 0; slot < batch; ++slot)
   {
      const int index = candidates[slot];
      const auto &query = work[index];
      const auto center = centers+order[index]*dim;
      for (int support_slot = 0; support_slot < count; ++support_slot)
      {
         const auto point = coordinates+source_indices[index*neighbors.stride+support_slot]*dim;
         for (int axis = 0; axis < dim; ++axis)
         {
            sites(axis, support_slot, slot) =
               (static_cast<long double>(point[axis])-center[axis])/query.attempt.scale;
         }
      }
   }
}

template <typename Solve>
void PrepareAndSolve(const PointSet &sources, const PointSet &queries, const Array<int> &indices,
                     const PointNeighborBatch &neighbors, const Array<int> &candidates, int count, const Array<PolynomialTerm> &terms,
                     const Array<PrefixScales> *prefixes, internal::RBFSpectrumSolver &solver,
                     std::vector<QueryWork> &work, Solve &solve)
{
   const int batch = candidates.Size(), dim = sources.Dimension(), size = count+terms.Size();
   if (!batch) { return; }
   MFEM_VERIFY(batch <= std::numeric_limits<int>::max()/size/size,
               "RBF batch workspace exceeds int capacity; reduce batch size.");
   DenseTensor normalized(dim, count, batch), poly(count, terms.Size(), batch);
   if (prefixes)
   {
      NormalizeDeviceSites(sources, queries, indices, neighbors, candidates, *prefixes,
                           count/terms.Size()-2, normalized);
      candidates.HostRead();
   }
   else { NormalizeHostSites(sources, queries, indices.HostRead(), neighbors, candidates, work, normalized); }
   BuildPolynomialBatch(normalized, terms, poly);
   const auto selected = CheckSpectra(solver, poly, candidates, true, work);
   if (!selected.Size()) { return; }
   DenseTensor systems(size, size, selected.Size());
   Array<int> query_slots;
   for (int slot : selected) { query_slots.Append(candidates[slot]); }
   BuildSystemBatch(normalized, poly, selected, systems);
   const auto accepted = CheckSpectra(solver, systems, query_slots, false, work);
   if (accepted.Size()) { solve(systems, normalized, selected, accepted, query_slots); }
}

template <typename Solve>
void LocalRBFEvaluator::VisitSystems(const PointSet &queries, const Array<int> &indices,
                                     PointNeighborBatch &neighbors, std::vector<QueryWork> &work, bool direct, Solve solve) const
{
   const auto &sources = search->Sources();
   const int dim = sources->Dimension(), num_terms = terms.Size();
   const bool trace = !direct && report;
   const bool device_setup = direct && search->GetBackend() != PointNeighborSearch::Backend::Host;
   MFEM_VERIFY(queries.Dimension() == dim, "Query and source dimensions differ.");
   const int *order = indices.HostRead();
   SupportOptions options;
   options.count = std::min(sources->Size(), 4*num_terms);
   for (int slot = 0; slot < indices.Size(); ++slot)
   {
      MFEM_VERIFY(order[slot] >= 0 && order[slot] < queries.Size(), "Stencil query index is out of range.");
      const real_t *center = queries.Coordinates()+order[slot]*dim;
      const int self = sources->FindLocal(queries.Key(order[slot]));
      MFEM_VERIFY(self < 0 || std::equal(center, center+dim, sources->Coordinates()+self*dim),
                  "Matching stencil point identities have different coordinates.");
      if (!duplicate_ids.empty())
      {
         QueryWork &query = work[slot];
         query.attempt.source_ids = duplicate_ids;
         query.attempt.failure = LocalRBFFailure::CoincidentSources;
         if (trace) { query.history.push_back(query.attempt); }
      }
   }
   if (!duplicate_ids.empty()) { return; }
   {
      PointNeighborWorkspace workspace;
      search->FindBatch(queries, indices, options, workspace, neighbors);
   }
   MFEM_VERIFY(neighbors.Size() == indices.Size() && neighbors.candidate_counts.Size() == indices.Size() &&
               neighbors.stride == int(options.count) && (!device_setup || !neighbors.offsets.Size()) &&
               std::uint64_t(neighbors.source_indices.Size()) == indices.Size()*options.count,
               "Invalid nearest RBF batch layout.");
   Array<PrefixScales> prefixes;
   if (device_setup) { MeasureDevicePrefixes(*sources, queries, indices, neighbors, num_terms, prefixes); }
   else
   {
      const auto *failures = neighbors.failures.HostRead();
      const int *counts = neighbors.candidate_counts.HostRead();
      for (int slot = 0; slot < indices.Size(); ++slot)
      {
         MFEM_VERIFY(failures[slot] == SupportFailure::None && counts[slot] == neighbors.stride,
                     "Nearest RBF search failed.");
      }
      const int *locals = neighbors.source_indices.HostRead();
      for (int entry = 0; entry < neighbors.source_indices.Size(); ++entry)
      {
         MFEM_VERIFY(locals[entry] >= 0 && locals[entry] < sources->Size(),
                     "Nearest RBF batch contains an invalid source index.");
      }
      order = indices.HostRead();
   }
   internal::RBFSpectrumSolver solver;
   for (int count = 2*num_terms; count <= 4*num_terms; count += num_terms)
   {
      if (std::all_of(work.begin(), work.end(), [](const QueryWork &query) { return query.finished; })) { break; }
      Array<int> candidates;
      const int *source_indices = device_setup ? nullptr : neighbors.source_indices.HostRead();
      const auto scales = device_setup ? prefixes.HostRead() : nullptr;
      for (int slot = 0; slot < indices.Size(); ++slot)
      {
         QueryWork &query = work[slot];
         if (query.finished) { continue; }
         LocalRBFAttempt &attempt = query.attempt;
         attempt = LocalRBFAttempt{};
         attempt.requested = count;
         const int selected = std::min(count, neighbors.stride);
         real_t scale = 0;
         if (device_setup) { scale = scales[slot].scale[count/num_terms-2]; }
         else
         {
            const auto *center = queries.Coordinates() + order[slot]*dim;
            const int start = slot*neighbors.stride;
            const auto *farthest = selected ? sources->Coordinates() + source_indices[start+selected-1]*dim : nullptr;
            if (trace)
            {
               attempt.search_radius = farthest ? EnclosingRadius(center, farthest, dim, spacing) : 2.0L*spacing;
               for (int entry = 0; entry < selected; ++entry)
               { attempt.source_ids.push_back(sources->Ids()[source_indices[start+entry]]); }
            }
            if (selected == count)
            {
               for (int axis = 0; axis < dim; ++axis)
               { scale = std::hypot(scale, center[axis] - farthest[axis]); }
            }
         }
         if (selected < count) { attempt.failure = LocalRBFFailure::InsufficientSources; }
         else if (!(scale > 0 && std::isfinite(scale))) { attempt.failure = LocalRBFFailure::InvalidScale; }
         else { attempt.scale = scale; candidates.Append(slot); }
      }
      PrepareAndSolve(*sources, queries, indices, neighbors, candidates, count, terms,
                      device_setup ? &prefixes : nullptr, solver, work, solve);
      for (int slot = 0; slot < indices.Size(); ++slot)
      {
         QueryWork &query = work[slot];
         if (query.finished) { continue; }
         const auto failure = query.attempt.failure;
         query.finished = failure == LocalRBFFailure::None || count == 4*num_terms ||
                          failure == LocalRBFFailure::InsufficientSources ||
                          failure == LocalRBFFailure::NonfiniteFieldValue;
         if (trace) { query.history.push_back(query.attempt); }
      }
   }
}

std::vector<PointBasisWeights> LocalRBFEvaluator::ComputeWeights(
   const PointSet &queries, const Array<int> &indices) const
{
   std::vector<PointBasisWeights> stencils(indices.Size());
   std::vector<QueryWork> work(indices.Size());
   PointNeighborBatch neighbors;
   VisitSystems(queries, indices, neighbors, work, false, [&](DenseTensor &systems, const DenseTensor &normalized,
                const Array<int> &selected, const Array<int> &accepted, const Array<int> &query_slots)
   {
      MFEM_VERIFY(selected.Size() <= std::numeric_limits<int>::max()/systems.SizeI()/actions.Size(),
                  "RBF right-hand sides exceed int capacity; reduce batch size.");
      DenseTensor rhs(systems.SizeI(), actions.Size(), selected.Size());
      BuildFunctionalBatch(normalized, selected, terms, actions, rhs);
      SolveBatch(systems, rhs, accepted, query_slots, normalized.SizeJ(), neighbors, functionals, work, stencils);
   });
   for (int query_slot = 0; query_slot < indices.Size(); ++query_slot)
   {
      auto &stencil = stencils[query_slot];
      stencil.query = queries.Key(indices[query_slot]);
      stencil.source_namespace = search->Sources()->PointNamespace();
      if (!stencil.Accepted()) { Reject(stencil, work[query_slot].attempt); }
      if (report) { report(stencil, work[query_slot].history); }
   }
   return stencils;
}

void ApplyInterpolants(DenseTensor &systems, const DenseTensor &normalized,
                       const Array<int> &selected, const Array<int> &accepted, const Array<int> &query_slots,
                       const PointNeighborBatch &neighbors,
                       const Array<PolynomialTerm> &terms, const Array<FunctionalData> &functionals,
                       PointBasisEvaluator::FieldView field, std::vector<QueryWork> &work)
{
   const int batch = accepted.Size(), size = systems.SizeI(), dim = normalized.SizeI();
   const int count = normalized.SizeJ(), num_functionals = functionals.Size();
   Array<int> pivots(batch*size);
   Array<LocalRBFFailure> status(batch);
   Vector scales(batch), interpolants(batch*size);
   for (int local = 0; local < batch; ++local)
   {
      const auto &query = work[query_slots[accepted[local]]];
      scales[local] = query.attempt.scale;
   }
   auto matrix = systems.ReadWrite();
   auto sites = normalized.Read();
   auto slots = accepted.Read(), site_slots = selected.Read(), output_slots = query_slots.Read();
   auto source = neighbors.source_indices.Read();
   const int stride = neighbors.stride;
   auto scale = scales.Read();
   auto basis = terms.Read();
   auto actions = functionals.Read();
   auto coefficients = interpolants.Write();
   auto pivot = pivots.Write();
   auto failures = status.Write();
   const real_t max_value = std::numeric_limits<real_t>::max();
   mfem::forall(batch, [=] MFEM_HOST_DEVICE (int local)
   {
      const int slot = slots[local], query_slot = output_slots[slot];
      real_t *lu = matrix+slot*size*size, *interpolant = coefficients+local*size;
      int *perm = pivot+local*size;
      if (!kernels::LUFactor(lu, size, perm))
      { failures[local] = LocalRBFFailure::Factorization; return; }
      const real_t *local_sites = sites+site_slots[slot]*count*dim;
      const int *local_sources = source+query_slot*stride;
      for (int component = 0; component < field.vdim; ++component)
      {
         const int first_dof = local_sources[0]*field.vdim+component;
         const real_t offset = field.coefficients[field.coefficient_indices[first_dof]];
         for (int support_slot = 0; support_slot < count; ++support_slot)
         {
            const int dof = local_sources[support_slot]*field.vdim+component;
            interpolant[support_slot] = field.coefficients[field.coefficient_indices[dof]]-offset;
         }
         for (int basis_index = count; basis_index < size; ++basis_index)
         { interpolant[basis_index] = 0; }
         kernels::LUSolve(lu, size, perm, interpolant);
         for (int functional_index = 0; functional_index < num_functionals; ++functional_index)
         {
            const auto action = actions[functional_index];
            real_t value = 0;
            for (int basis_index = 0; basis_index < size; ++basis_index)
            {
               value += FunctionalEntry(action, basis_index, count, local_sites, dim, basis)
                        *interpolant[basis_index];
            }
            for (int power = 0; power < action.order; ++power) { value /= scale[local]; }
            if (action.kind == StencilFunctional::Kind::Value) { value += offset; }
            if (!(value >= -max_value && value <= max_value))
            { failures[local] = LocalRBFFailure::NonfiniteFieldValue; return; }
            field.values[(query_slot*num_functionals+functional_index)*field.vdim+component] = value;
         }
      }
      failures[local] = LocalRBFFailure::None;
   });
   const auto result = status.HostRead();
   const auto host_queries = query_slots.HostRead(), host_slots = accepted.HostRead();
   for (int local = 0; local < batch; ++local)
   { work[host_queries[host_slots[local]]].attempt.failure = result[local]; }
}

bool LocalRBFEvaluator::ApplyBatch(const PointSet &queries, const Array<int> &indices,
                                   FieldView field, int first_slot, std::ostream &errors) const
{
   std::vector<QueryWork> work(indices.Size());
   PointNeighborBatch neighbors;
   VisitSystems(queries, indices, neighbors, work, true, [&](DenseTensor &systems, const DenseTensor &normalized,
                const Array<int> &selected, const Array<int> &accepted, const Array<int> &query_slots)
   { ApplyInterpolants(systems, normalized, selected, accepted, query_slots, neighbors, terms, actions, field, work); });
   for (int slot = 0; slot < indices.Size(); ++slot)
   {
      if (work[slot].attempt.failure == LocalRBFFailure::None) { continue; }
      const auto key = queries.Key(indices.HostRead()[slot]);
      errors << "Rejected field query " << first_slot+slot << " at point "
             << key.point_namespace << ':' << key.id << ": "
             << LocalRBFFailureName(work[slot].attempt.failure) << '\n';
      return false;
   }
   return true;
}

}

LocalRBFApproximation::LocalRBFApproximation(real_t nominal_spacing, Report report)
   : spacing(nominal_spacing), report(std::move(report))
{
   MFEM_VERIFY(std::isfinite(spacing) && spacing > 0,
               "Nominal stencil spacing must be finite and positive.");
}

std::unique_ptr<PointBasisEvaluator> LocalRBFApproximation::CreateEvaluator(
   std::shared_ptr<const PointSet> sources,
   const std::vector<StencilFunctional> &functionals) const
{
   const int dim = sources->Dimension();
   const int max_system_size = 5*(dim == 2 ? 10 : 20);
   const int max_functionals = std::numeric_limits<int>::max()/max_system_size;
   MFEM_VERIFY(functionals.size() <= std::size_t(max_functionals),
               "Too many stencil functionals.");
   MFEM_VERIFY(!search || search->Sources() == sources,
               "RBF neighbor search and space must share the same source point set.");
   auto index = search ? search : PointNeighborSearch::Create(std::move(sources));
   return std::make_unique<LocalRBFEvaluator>(std::move(index), spacing, functionals, report);
}

LocalRBFApproximation::LocalRBFApproximation(std::shared_ptr<const PointNeighborSearch> neighbor_search,
                                           real_t nominal_spacing, Report report)
   : LocalRBFApproximation(nominal_spacing, std::move(report))
{
   MFEM_VERIFY(neighbor_search, "RBF requires a nonnull neighbor search.");
   search = std::move(neighbor_search);
}

}
}
#endif
