#include "meshfree_tests.hpp"
#include "../common/detail/host_search_builds.hpp"
#include "../common/point_set.hpp"
#include "../common/point_search.hpp"
#include "../common/collocation.hpp"
#include "../common/local_rbf.hpp"
#include "../common/rbf_spectrum.hpp"
#if defined(MFEM_USE_LAPACK) && defined(MFEM_USE_DOUBLE)
#include <algorithm>
#include <array>
#include <cmath>
#include <ostream>
#include <sstream>

namespace mfem
{
namespace meshfree
{
namespace
{

using Site = std::array<real_t, 3>;
using Powers = std::array<int, 3>;
using Functional = StencilFunctional;

struct StencilReport
{
   int calls = 0;
   PointKey query{};
   std::vector<LocalRBFAttempt> attempts;

   void operator()(const PointBasisWeights &stencil,
                   const std::vector<LocalRBFAttempt> &history)
   {
      ++calls;
      query = stencil.query;
      attempts = history;
   }
};

PointSpace ScalarSpace(std::shared_ptr<const PointSet> sources, real_t spacing,
                       LocalRBFApproximation::Report report = {},
                       const Array<int> *coefficient_indices = nullptr)
{
   auto family = std::make_shared<LocalRBFApproximation>(spacing, std::move(report));
   return PointSpace(std::move(sources), std::move(family), 1, 0, coefficient_indices);
}

std::shared_ptr<const PointSet> Points(const std::vector<Site> &sites,
                                       int dim, bool reverse = false,
                                       std::uint64_t point_namespace = 12)
{
   const int count = static_cast<int>(sites.size());
   Vector coords(dim*count);
   Array<std::uint64_t> ids(count);
   for (int point_index = 0; point_index < count; ++point_index)
   {
      const int original = reverse ? count-1-point_index : point_index;
      ids[point_index] = (1ULL << 53) + original;
      std::copy_n(sites[original].data(), dim, coords.GetData()+dim*point_index);
   }
   return std::make_shared<const PointSet>(point_namespace, dim, ids, coords);
}

long double Monomial(const real_t *point, const Powers &powers, int dim)
{
   long double value = 1;
   for (int axis = 0; axis < dim; ++axis)
   {
      for (int power = 0; power < powers[axis]; ++power)
      {
         value *= point[axis];
      }
   }
   return value;
}

long double MonomialPartial(const real_t *center, Powers powers, int dim,
                            std::initializer_list<int> axes)
{
   int factor = 1;
   for (int axis : axes)
   {
      if (powers[axis] == 0) { return 0; }
      factor *= powers[axis]--;
   }
   return factor*Monomial(center, powers, dim);
}

template <typename Exact>
real_t CubicError(const PointSet &sources, const PointBasisWeights &result,
                  int functional_index, Exact exact)
{
   const int dim = sources.Dimension();
   const auto coords = sources.Coordinates();
   long double worst = 0;
   for (int first = 0; first <= 3; ++first)
   {
      for (int second = 0; second <= 3-first; ++second)
      {
         const int last = dim == 3 ? 3-first-second : 0;
         for (int third = 0; third <= last; ++third)
         {
            const Powers powers = {first, second, third};
            long double action = 0;
            for (int entry = 0; entry < result.weights.Height(); ++entry)
            {
               action += result.weights(entry, functional_index)*Monomial(
                            coords+dim*result.source_indices[entry], powers, dim);
            }
            const long double error = std::abs(action-exact(powers));
            if (!std::isfinite(error)) { return infinity(); }
            worst = std::max(worst, error);
         }
      }
   }
   return worst;
}

real_t LaplacianCubicError(const PointSet &sources, const real_t *center,
                           const PointBasisWeights &result)
{
   return CubicError(sources, result, 0, [&](const Powers &powers)
   {
      long double laplacian = 0;
      for (int axis = 0; axis < sources.Dimension(); ++axis)
      {
         laplacian += MonomialPartial(center, powers, sources.Dimension(), {axis, axis});
      }
      return laplacian;
   });
}

bool SpectrumBatchCheck()
{
   internal::RBFSpectrumSolver solver;
   const std::pair<int, int> shapes[] = {{80, 20}, {100, 100}};
   for (const auto &shape : shapes)
   {
      const int rows = shape.first, cols = shape.second;
      DenseTensor matrices(rows, cols, 3);
      auto data = matrices.HostWrite();
      std::fill_n(data, matrices.TotalSize(), 0.0);
      const real_t cutoff = 100*std::numeric_limits<real_t>::epsilon()*rows;
      const real_t smallest[] = {2*cutoff, cutoff/2, 0};
      for (int slot = 0; slot < 3; ++slot)
      {
         for (int diagonal_index = 0; diagonal_index < cols; ++diagonal_index)
         { matrices(diagonal_index,diagonal_index,slot) = diagonal_index == cols-1 ? smallest[slot] : 1; }
      }
      Array<internal::MeasuredSpectrum> result;
      solver.Measure(matrices, 1e8, result);
      const auto measured = result.HostRead();
      for (int slot = 0; slot < 3; ++slot)
      {
         if (measured[slot].rank != cols-(slot != 0)) { return false; }
         if (measured[slot].status != (slot == 0 ? internal::SpectrumStatus::IllConditioned :
                                       internal::SpectrumStatus::RankDeficient)) { return false; }
         if (smallest[slot] == 0 ? !std::isinf(measured[slot].condition) :
             !(std::abs(measured[slot].condition*smallest[slot]-1) < 1e-10)) { return false; }
      }
   }
   return true;
}

bool ReferenceWeights(int dim)
{
   const auto cloud = GenerateUnitBallCloud(10, dim, 4, 17);
   const auto queries = Points({{0.12, -0.07, 0.16}, {-0.31, 0.08, 0.03}}, dim, false, 99);
   std::vector<LocalRBFAttempt> attempts;
   const auto space = ScalarSpace(cloud, 0.25, [&](const PointBasisWeights &,
                                  const std::vector<LocalRBFAttempt> &history) { attempts.push_back(history.back()); });
   const auto evaluator = space.CreateEvaluator({Functional::Value(), Functional::Laplacian()});
   const Array<int> order({1, 0, 1});
   const auto batch = evaluator->ComputeWeights(*queries, order);
   const int terms = dim == 2 ? 10 : 20, count = 2*terms, size = count+terms;
   if (batch.size() != std::size_t(order.Size()) || attempts.size() != batch.size()) { return false; }
   for (int slot = 0; slot < order.Size(); ++slot)
   {
      const auto &stencil = batch[slot];
      const auto &attempt = attempts[slot];
      if (!stencil.Accepted() || stencil.source_indices.Size() != count || attempt.requested != count ||
          attempt.polynomial.rank != terms || attempt.augmented.rank != size) { return false; }
      const auto center = queries->Coordinates()+dim*order[slot];
      DenseMatrix sites(dim, count), system(size), poly(count, terms), rhs(size, 2);
      system = 0.0;
      rhs = 0.0;
      for (int source = 0; source < count; ++source)
      {
         const auto point = cloud->Coordinates()+dim*stencil.source_indices[source];
         for (int axis = 0; axis < dim; ++axis) { sites(axis,source) = (point[axis]-center[axis])/attempt.scale; }
         const auto site = sites.GetColumn(source);
         const real_t radius = std::hypot(site[0], site[1], dim == 3 ? site[2] : 0.0);
         rhs(source,0) = std::pow(radius, 3);
         rhs(source,1) = 3*(dim+1)*radius;
         for (int other = 0; other < source; ++other)
         {
            const auto next = sites.GetColumn(other);
            const real_t distance = std::hypot(site[0]-next[0], site[1]-next[1], dim == 3 ? site[2]-next[2] : 0.0);
            system(source,other) = system(other,source) = std::pow(distance, 3);
         }
         int term = 0;
         for (int first = 0; first <= 3; ++first)
         {
            for (int second = 0; second <= 3-first; ++second)
            {
               for (int third = 0; third <= (dim == 3 ? 3-first-second : 0); ++third, ++term)
               {
                  const Powers powers{first, second, third};
                  const real_t value = Monomial(site, powers, dim)/
                                       (std::tgamma(first+1)*std::tgamma(second+1)*std::tgamma(third+1));
                  poly(source,term) = system(source,count+term) = system(count+term,source) = value;
                  const int degree = first+second+third;
                  rhs(count+term,0) = degree == 0;
                  rhs(count+term,1) = degree == 2 && (first == 2 || second == 2 || third == 2);
               }
            }
         }
      }
      Vector singular;
      const auto agrees = [&](const DenseMatrix &matrix, real_t condition)
      {
         matrix.SingularValues(singular);
         return std::abs(condition*singular[singular.Size()-1]/singular[0]-1) < 1e-9;
      };
      if (!agrees(poly, attempt.polynomial.condition) || !agrees(system, attempt.augmented.condition)) { return false; }
      Array<int> pivots(size);
      LUFactors factors(system.Data(), pivots.GetData());
      if (!factors.Factor(size)) { return false; }
      factors.Solve(size, 2, rhs.Data());
      for (int source = 0; source < count; ++source)
      {
         if (!(std::abs(stencil.weights(source,0)-rhs(source,0)) < 1e-10 &&
               std::abs(stencil.weights(source,1)*attempt.scale*attempt.scale-rhs(source,1)) < 1e-9)) { return false; }
      }
   }
   return true;
}

bool DirectFieldEvaluation(int dim, std::ostream &out)
{
   const auto cloud = GenerateUnitBallCloud(10, dim, 4, 17);
   Site node{};
   std::copy_n(cloud->Coordinates(), dim, node.begin());
   const auto queries = Points({{0.12, -0.07, 0.16}, node, {-0.31, 0.08, 0.03}}, dim, false, 99);
   const Array<int> order({2, 0, 2, 1});
   const int last = dim-1, vdim = 2;
   const std::vector<Functional> requests = {Functional::Laplacian(), Functional::Value(),
      Functional::FirstDerivative(last), Functional::SecondDerivative(0,last),
      Functional::SecondDerivative(last,last), Functional::Value()};
   const int num_functionals = static_cast<int>(requests.size());
   StencilReport report;
   auto family = std::make_shared<LocalRBFApproximation>(0.25, std::ref(report));
   Array<int> permutation(vdim*cloud->Size());
   for (int dof = 0; dof < permutation.Size(); ++dof) { permutation[dof] = permutation.Size()-1-dof; }
   PointSpace space(cloud, family, vdim, 0, &permutation);
   const auto tiled = MakeTiledTestSearch(cloud);
   const auto direct_family = tiled ? std::make_shared<LocalRBFApproximation>(tiled, 0.25) : family;
   const PointSpace direct(cloud, direct_family, vdim, 0, &permutation);
   Vector coefficients(space.NumDofs()), values;
   for (int point = 0; point < cloud->Size(); ++point)
   {
      const auto site = cloud->Coordinates()+point*dim;
      const real_t first = site[0], end = site[last];
      coefficients[space.GetCoefficientIndex(point, 0)] = first*end+end*end*end+2*first;
      coefficients[space.GetCoefficientIndex(point, 1)] = std::sin(3*first-2*end)+std::exp(first*end);
   }
   const auto basis = space.Tabulate(*queries, order, requests, out);
   if (!basis || report.calls != order.Size()) { return false; }
   coefficients.ReadWrite();
   Vector all_values;
   if (!space.Evaluate(*queries, requests, coefficients, all_values, out, 2) ||
       all_values.Size() != queries->Size()*num_functionals*vdim) { return false; }
   const auto all = all_values.HostRead();
   for (int batch_size : {1, 3, 8})
   {
      const real_t multiplier = tiled && batch_size == 8 ? -2 : 1;
      if (multiplier != 1) { coefficients *= multiplier; }
      if (!direct.Evaluate(*queries, order, requests, coefficients, values, out, batch_size) ||
          values.Size() != order.Size()*num_functionals*vdim || report.calls != order.Size()) { return false; }
      if (Device::GetDeviceMemoryClass() == MemoryClass::DEVICE &&
          (coefficients.GetMemory().HostIsValid() || values.GetMemory().HostIsValid() ||
           !values.GetMemory().DeviceIsValid()))
      { out << "Direct RBF coefficients/output not device-current.\n"; return false; }
      const real_t *jet = values.HostRead();
      for (int functional_index = 0; functional_index < num_functionals; ++functional_index)
      {
         Vector reference(order.Size()*vdim);
         PointBasisOperator(space, basis, functional_index).Mult(coefficients, reference);
         const auto tabulated = reference.HostRead();
         for (int query_slot = 0; query_slot < order.Size(); ++query_slot)
         {
            const auto site = queries->Coordinates()+order[query_slot]*dim;
            const real_t first = site[0], end = site[last], sample = first*end+end*end*end+2*first;
            const real_t exact[] = {6*end, sample, first+3*end*end, 1, 6*end, sample};
            const real_t *result = jet+(query_slot*num_functionals+functional_index)*vdim;
            const real_t *natural = all+(order[query_slot]*num_functionals+functional_index)*vdim;
            if (!(std::abs(result[0]-multiplier*exact[functional_index]) < 1e-9 &&
                  std::abs(result[0]-multiplier*natural[0]) < 1e-9 && std::abs(result[1]-multiplier*natural[1]) < 1e-9 &&
                  std::abs(result[0]-tabulated[query_slot*vdim]) < 1e-9 &&
                  std::abs(result[1]-tabulated[query_slot*vdim+1]) < 1e-9))
            {
               out << "Direct RBF differs from oracle at slot " << query_slot << ", functional " << functional_index
                   << ", batch size " << batch_size << ", field multiplier " << multiplier << ".\n";
               return false;
            }
         }
      }
   }
   if (!direct.Evaluate(*Points({}, dim), requests, coefficients, all_values) || all_values.Size() ||
       !direct.Evaluate(*queries, Array<int>(), requests, coefficients, values, out) || values.Size())
   { return false; }
   coefficients = infinity();
   std::ostringstream errors;
   return !direct.Evaluate(*queries, order, requests, coefficients, values, errors) && !values.Size() &&
          errors.str().find("nonfinite field evaluation") != std::string::npos;
}

bool ScaledConstantField(std::ostream &out)
{
   const real_t scale = 1e-8;
   const auto disk = GenerateUnitBallCloud(10, 2, 4, 17);
   std::vector<Site> sites(disk->Size());
   for (int point = 0; point < disk->Size(); ++point)
   {
      const real_t *site = disk->Coordinates()+2*point;
      sites[point] = {scale*site[0], scale*site[1], 0};
   }
   const PointSpace space(Points(sites, 2), std::make_shared<LocalRBFApproximation>(scale/4), 2);
   const auto query = Points({{0.12*scale, -0.07*scale, 0}}, 2, false, 99);
   Vector field(space.NumDofs()), values;
   for (int point = 0; point < disk->Size(); ++point)
   {
      field[space.GetCoefficientIndex(point, 0)] = 1;
      field[space.GetCoefficientIndex(point, 1)] = -3;
   }
   const std::vector<Functional> ops = {Functional::Laplacian(), Functional::Value(),
                                        Functional::FirstDerivative(0), Functional::SecondDerivative(0,1)};
   const Vector expected({0, 0, 1, -3, 0, 0, 0, 0});
   if (!space.Evaluate(*query, ops, field, values, out) || values.Size() != expected.Size()) { return false; }
   const auto result = values.HostRead();
   for (int entry = 0; entry < expected.Size(); ++entry)
   {
      if (result[entry] != expected[entry])
      {
         out << "Scaled constant field: entry " << entry << " is " << result[entry]
             << ", expected " << expected[entry] << '\n';
         return false;
      }
   }
   return true;
}

class CountingSearch final : public PointNeighborSearch
{
public:
   explicit CountingSearch(std::shared_ptr<const PointSet> points)
      : PointNeighborSearch(std::move(points)) { }
   int BatchCalls() const { return batch_calls; }
   void FindBatch(const PointSet &queries, const Array<int> &query_indices,
                  const SupportOptions &options, PointNeighborWorkspace &workspace,
                  PointNeighborBatch &result) const override
   {
      ++batch_calls;
      PointNeighborSearch::FindBatch(queries, query_indices, options, workspace, result);
      query_indices.Read();
   }
   bool VisitedEach(const PointSet &queries, int times) const
   {
      const int dim = queries.Dimension();
      if (centers.size() != std::size_t(times*queries.Size())) { return false; }
      for (int slot = 0; slot < queries.Size(); ++slot)
      {
         Site center{};
         std::copy_n(queries.Coordinates()+slot*dim, dim, center.begin());
         if (std::count(centers.begin(), centers.end(), center) != times) { return false; }
      }
      return true;
   }

private:
   mutable int batch_calls = 0;
   mutable std::vector<Site> centers;
   void Visit(Query &query) const override
   {
      centers.push_back({});
      std::copy_n(query.Center(), Sources()->Dimension(), centers.back().begin());
      for (int source = 0; source < Sources()->Size(); ++source) { query.Consider(source); }
   }
};

bool OrderedCoincidences(std::ostream &out)
{
   const auto sources = Points({{0, 1, 0}, {2, -1, 0}, {1, 1, 0},
                                {0, 1, 0}, {2, -1, 0}}, 2, true);
   const auto key_builds = detail::host_search_builds.key_builds;
   const auto empty = PointSourceOrder::Build(Points({}, 2), 1);
   if (empty->Size() || empty->Keys() || detail::host_search_builds.key_builds != key_builds)
   { out << "An empty axis order should not build keys.\n"; return false; }
   const auto order = PointSourceOrder::Build(sources, 1);
   const int locals[] = {3, 0, 4, 1, 2};
   if (!order || order->Size() != 5 || !std::equal(locals, locals+5, order->SourceIndices()))
   { out << "Incorrect y/x/ID source permutation.\n"; return false; }
   const auto search = PointNeighborSearch::CreateOrdered(sources, order, 1);
   const std::vector<std::uint64_t> expected{sources->Ids()[4], sources->Ids()[1]};
   if (!search || search->CoincidentSourceIds() != expected)
   { out << "Ordered duplicate check did not return the canonical ID pair.\n"; return false; }
   if (detail::host_search_builds.key_builds != key_builds)
   { out << "Using the axis permutation should not materialize its keys.\n"; return false; }
   const real_t expected_keys[] = {-1, -1, 1, 1, 1};
   const real_t *keys = order->Keys();
   if (!keys || !std::equal(expected_keys, expected_keys+5, keys) || search->SourceOrder()->Keys() != keys ||
       detail::host_search_builds.key_builds != key_builds + 1)
   { out << "Expected one shared, sorted axis key array after first access.\n"; return false; }
   return true;
}

bool OrderedSearchEvaluation(const std::shared_ptr<const PointSet> &sources,
                             const std::shared_ptr<const PointSet> &queries,
                             std::ostream &out)
{
   const int axis = 1;
   const auto snapshot_copy = std::make_shared<const PointSet>(*sources);
   auto order = PointSourceOrder::Build(sources, axis);
   if (!order || order->SourceIndices()[0] == 0 || !order->Matches(*sources, axis) ||
       order->Matches(*snapshot_copy, axis) || order->Matches(*sources, 0))
   { out << "Expected one nonidentity source order bound to this snapshot and axis.\n"; return false; }

   auto graph_search = PointNeighborSearch::CreateOrdered(sources, order, axis);
   auto field_search = PointNeighborSearch::CreateOrdered(sources, order, axis);
   const auto brute = PointNeighborSearch::Create(snapshot_copy, PointNeighborSearch::Method::BruteForce);
   if (!graph_search || !field_search || graph_search == field_search ||
       graph_search->SourceOrder() != order || field_search->SourceOrder() != order || brute->SourceOrder())
   { out << "Expected independent searches retaining the same prepared order.\n"; return false; }
   const std::weak_ptr<const PointSourceOrder> retained = order;
   order.reset();

   const auto check_graph = [&](const std::shared_ptr<const PointSet> &points, int count)
   {
      SupportOptions options;
      options.count = count;
      const auto graph = SupportGraph::Build(points, *graph_search, options).graph;
      const auto reference = SupportGraph::Build(points, *brute, options).graph;
      if (!graph || !reference || graph->Sources() != sources || graph->Queries() != points ||
          graph->NumEntries() != points->Size()*count || graph->NumEntries() != reference->NumEntries() ||
          !std::equal(graph->RowOffsets(), graph->RowOffsets()+points->Size()+1, reference->RowOffsets()) ||
          !std::equal(graph->Columns(), graph->Columns()+graph->NumEntries(), reference->Columns()))
      { out << "Ordered and brute graph rows differ for k=" << count << ".\n"; return false; }
      if (points == sources && count == 1)
      {
         for (int row = 0; row < points->Size(); ++row)
         {
            if (graph->Columns()[row] != row)
            { out << "Nearest source at its own site is not its original index.\n"; return false; }
         }
      }
      return true;
   };

   StencilReport report;
   const PointSpace direct(sources, std::make_shared<LocalRBFApproximation>(
                              std::move(field_search), 0.25, std::ref(report)));
   const PointSpace reference(snapshot_copy, std::make_shared<LocalRBFApproximation>(brute, 0.25));
   const Array<int> slots({1, 0});
   const std::vector<Functional> ops{Functional::Value(), Functional::FirstDerivative(1), Functional::Laplacian()};
   Vector field(sources->Size()), jet;
   const auto check_field = [&](const PointSet &points)
   {
      if (!direct.Evaluate(points, slots, ops, field, jet, out) ||
          jet.Size() != slots.Size()*int(ops.size()) || report.calls != 0)
      { out << "Expected weight-free ordered evaluation.\n"; return false; }
      const auto basis = reference.Tabulate(points, slots, ops, out);
      if (!basis) { return false; }
      for (int functional = 0; functional < int(ops.size()); ++functional)
      {
         Vector applied(slots.Size());
         PointBasisOperator(reference, basis, functional).Mult(field, applied);
         const auto values = jet.HostRead();
         const auto expected = applied.HostRead();
         for (int slot = 0; slot < slots.Size(); ++slot)
         {
            if (!(std::abs(values[slot*ops.size()+functional]-expected[slot]) < 1e-8))
            {
               out << "Ordered jet differs from brute weights at slot " << slot
                   << ", functional " << functional << ".\n";
               return false;
            }
         }
      }
      return true;
   };

   {
      auto coefficients = field.HostWrite();
      for (int local = 0; local < field.Size(); ++local) { coefficients[local] = std::sin(0.5*local); }
   }
   if (!check_graph(sources, 1) || !check_graph(queries, 1) ||
       !check_graph(queries, 7) || !check_field(*queries)) { return false; }
   const auto moved = Points({{1.625, -0.125, 0}, {2, 0.25, 0}}, 2, false, 99);
   if (!check_graph(moved, 7) || !check_field(*moved)) { return false; }

   graph_search.reset();
   if (retained.expired()) { out << "RBF consumer lost the shared order.\n"; return false; }
   {
      auto coefficients = field.HostWrite();
      for (int local = 0; local < field.Size(); ++local)
      {
         const auto point = sources->Coordinates()+2*local;
         coefficients[local] = point[1]*(point[0]+point[1]);
      }
   }
   if (!check_field(*moved)) { return false; }
   const auto values = jet.HostRead();
   for (int slot = 0; slot < slots.Size(); ++slot)
   {
      const auto point = moved->Coordinates()+2*slots[slot];
      const real_t exact[] = {point[1]*(point[0]+point[1]), point[0]+2*point[1], 2};
      for (int functional = 0; functional < int(ops.size()); ++functional)
      {
         if (!(std::abs(values[slot*ops.size()+functional]-exact[functional]) < 1e-8))
         { out << "Surviving RBF consumer did not reproduce the changed quadratic field.\n"; return false; }
      }
   }
   return true;
}

bool TiledConsumerReuse(const std::shared_ptr<const PointSet> &oracle_sources, std::ostream &out)
{
   if (!Device::Allows(Backend::DEBUG_DEVICE)) { return true; }
   using Search = PointNeighborSearch;
   const auto brute = Search::Create(oracle_sources, Search::Method::BruteForce);
   const PointSpace reference(oracle_sources, std::make_shared<LocalRBFApproximation>(brute, 0.25));
   const std::vector<Functional> ops{Functional::Value(), Functional::FirstDerivative(1), Functional::Laplacian()};
   const Array<int> slots({1, 0, 1});
   SupportOptions options;
   options.count = 1;
   for (bool keep_field : {false, true})
   {
      auto sources = std::make_shared<const PointSet>(*oracle_sources);
      auto nearest = MakeTiledTestSearch(sources);
      auto space = std::make_unique<PointSpace>(sources, std::make_shared<LocalRBFApproximation>(
                                                   MakeTiledTestSearch(sources), 0.25));
      sources.reset();
      PointNeighborWorkspace workspace;
      PointNeighborBatch batch;
      Vector field(oracle_sources->Size()), values, expected;
      for (int step = 0; step < 3; ++step)
      {
         if (step == 2)
         {
            if (keep_field) { nearest.reset(); }
            else { space.reset(); }
         }
         const auto queries = Points({{1.75, 0.25 + step/64.0, 0}, {2.125 + step/32.0, 0.125, 0}}, 2, false, 99);
         real_t *coefficients = field.HostWrite();
         for (int local = 0; local < field.Size(); ++local) { coefficients[local] = std::sin(0.5*local + step); }
         if (space && !reference.Evaluate(*queries, slots, ops, field, expected, out)) { return false; }

         auto expected_builds = detail::host_search_builds;
         ++expected_builds.mirror_packs;
         ++expected_builds.mirror_uploads;
         if (step != 1)
         {
            queries->DeviceCoordinates();
            if (!(detail::host_search_builds == expected_builds))
            { out << "Fresh query mirror was not prepared exactly once.\n"; return false; }
         }
         if (!step) { ++expected_builds.mirror_packs; ++expected_builds.mirror_uploads; ++expected_builds.duplicate_sorts; }
         if (nearest)
         {
            nearest->FindBatch(*queries, slots, options, workspace, batch);
            if (workspace.LastReplayCount() != 1 || batch.stride != 1 || batch.Size() != slots.Size() ||
                batch.source_indices.Size() != slots.Size()) { out << "Expected one tied nearest slot.\n"; return false; }
            for (int slot = 0; slot < slots.Size(); ++slot)
            {
               const auto row = brute->Find(*queries, slots.HostRead()[slot], options);
               if (row.neighbors.size() != 1 || batch.failures.HostRead()[slot] != row.failure ||
                   batch.candidate_counts.HostRead()[slot] != row.candidate_count ||
                   batch.source_indices.HostRead()[slot] != row.neighbors[0].source_index)
               { out << "Shared snapshot returned a different nearest row than brute force.\n"; return false; }
            }
         }
         if (space)
         {
            if (!space->Evaluate(*queries, slots, ops, field, values, out) || values.Size() != expected.Size()) { return false; }
            const auto *actual = values.HostRead(), *oracle = expected.HostRead();
            for (int entry = 0; entry < values.Size(); ++entry)
            {
               if (!(std::abs(actual[entry]-oracle[entry]) < 1e-8))
               { out << "Shared-snapshot field evaluation differs from host brute force.\n"; return false; }
            }
         }
         if (!(detail::host_search_builds == expected_builds))
         { out << "Unexpected source preparation at step " << step << ", keep_field=" << keep_field << ".\n"; return false; }
         if (step == 1)
         {
            queries->DeviceCoordinates();
            if (!(detail::host_search_builds == expected_builds))
            { out << "The warm-search preparation did not belong to the cold query.\n"; return false; }
         }
      }
   }
   return true;
}

bool SharedSearchEvaluation(std::ostream &out)
{
   std::vector<Site> sites;
   for (int index = -10; index <= 10; ++index) { sites.push_back({index/16.0, 0, 0}); }
   for (int column = 0; column < 4; ++column)
   {
      for (int row = 0; row < 4; ++row)
      { sites.push_back({1 + column*0.5, (2*row-3)*0.25, 0}); }
   }
   const auto sources = Points(sites, 2, true);
   const auto queries = Points({{0, 0, 0}, {2.125, 0.125, 0}}, 2, false, 99);
   if (!OrderedSearchEvaluation(sources, queries, out) || !TiledConsumerReuse(sources, out)) { return false; }
   const Array<int> order({1, 0});
   const std::vector<Functional> ops{Functional::Value(), Functional::Laplacian()};
   std::vector<std::vector<std::pair<real_t, std::uint64_t>>> ranked(queries->Size());
   for (int query = 0; query < queries->Size(); ++query)
   {
      const auto center = queries->Coordinates()+2*query;
      for (int source = 0; source < sources->Size(); ++source)
      {
         const auto point = sources->Coordinates()+2*source;
         const real_t dx = point[0]-center[0], dy = point[1]-center[1];
         ranked[query].emplace_back(dx*dx+dy*dy, sources->Ids()[source]);
      }
      std::sort(ranked[query].begin(), ranked[query].end());
   }

   const auto counted = std::make_shared<CountingSearch>(sources);
   SupportOptions options;
   options.count = 20;
   const auto graph = SupportGraph::Build(queries, *counted, options).graph;
   int passes = 1;
   if (!graph || graph->Sources() != sources || !counted->VisitedEach(*queries, passes))
   { out << "Graph did not use the shared search once per query.\n"; return false; }
   for (int query = 0; query < queries->Size(); ++query)
   {
      std::vector<std::uint64_t> ids;
      for (int entry = 0; entry < 20; ++entry) { ids.push_back(ranked[query][entry].second); }
      std::sort(ids.begin(), ids.end());
      const int begin = graph->RowOffsets()[query];
      if (graph->RowOffsets()[query+1]-begin != 20) { return false; }
      for (int entry = 0; entry < 20; ++entry)
      { if (sources->Ids()[graph->Columns()[begin+entry]] != ids[entry]) { return false; } }
   }

   using Method = PointNeighborSearch::Method;
   const auto reference = ScalarSpace(sources, 0.25).Tabulate(*queries, order, ops, out);
   if (!reference) { return false; }
   const auto before_build = detail::host_search_builds;
   std::vector<std::shared_ptr<const PointNeighborSearch>> searches = {
      PointNeighborSearch::Create(sources, Method::BruteForce),
      PointNeighborSearch::Create(sources, Method::KDTree),
      PointNeighborSearch::Create(sources, Method::MortonLBVH),
      PointNeighborSearch::CreateGrid(sources, 0.25), counted
   };
   if (detail::host_search_builds.searches - before_build.searches != 4 ||
       detail::host_search_builds.spatial_orders - before_build.spatial_orders != 3 ||
       detail::host_search_builds.key_builds - before_build.key_builds != 2)
   { out << "Expected four host searches, three spatial orderings and two key generation passes.\n"; return false; }
   if (const auto tiled = MakeTiledTestSearch(sources)) { searches.push_back(tiled); }
   const auto moved = Points({{1.625, -0.125, 0}, {2, 0.25, 0}}, 2, false, 99);
   Vector field(sources->Size()), changed(sources->Size());
   for (int source = 0; source < field.Size(); ++source)
   {
      field[source] = std::sin(0.5*source);
      const auto *point = sources->Coordinates() + 2*source;
      changed[source] = point[1]*(point[0] + point[1]);
   }
   for (const auto &search : searches)
   {
      StencilReport report;
      PointSpace space(sources, std::make_shared<LocalRBFApproximation>(search, 0.25, std::ref(report)));
      const int initial_batches = counted->BatchCalls();
      const auto basis = space.Tabulate(*queries, order, ops, out, order.Size());
      if (search == counted && counted->BatchCalls() != initial_batches+1)
      { out << "Tabulate did not dispatch one FindBatch for both queries.\n"; return false; }
      passes += search == counted;
      if (!basis || !counted->VisitedEach(*queries, passes) || report.calls != order.Size() ||
          !(report.query == queries->Key(0)) || report.attempts.size() != 2)
      { out << "Unexpected tabulation traversal count or retry history.\n"; return false; }
      for (int attempt = 0; attempt < 2; ++attempt)
      {
         const auto &step = report.attempts[attempt];
         const int count = attempt == 0 ? 20 : 30;
         const real_t scale = std::sqrt(ranked[0][count-1].first);
         if (step.requested != count || step.source_ids.size() != std::size_t(count) ||
             step.failure != (attempt == 0 ? LocalRBFFailure::PolynomialRank : LocalRBFFailure::None) ||
             step.search_radius != (attempt == 0 ? 1 : 4) ||
             !(std::abs(step.scale-scale) <= std::numeric_limits<real_t>::epsilon()*scale)) { return false; }
         for (int entry = 0; entry < count; ++entry)
         { if (step.source_ids[entry] != ranked[0][entry].second) { return false; } }
      }

      Vector direct;
      passes += search == counted;
      const PointSpace unreported(sources, std::make_shared<LocalRBFApproximation>(search, 0.25));
      const auto &field_space = search->GetBackend() == PointNeighborSearch::Backend::Host ? space : unreported;
      if (!field_space.Evaluate(*queries, ops, field, direct) ||
          direct.Size() != queries->Size()*int(ops.size()) || report.calls != order.Size() ||
          !counted->VisitedEach(*queries, passes))
      { out << "Weight-free evaluation did not use one search per query.\n"; return false; }
      if (search == counted && counted->BatchCalls() != initial_batches+2)
      { out << "Evaluate did not dispatch one FindBatch for both queries.\n"; return false; }
      for (int functional = 0; functional < int(ops.size()); ++functional)
      {
         Vector applied(order.Size());
         PointBasisOperator(space, basis, functional).Mult(field, applied);
         const auto table = basis->Read(functional, false), base = reference->Read(functional, false);
         const auto values = applied.HostRead(), jet = direct.HostRead();
         for (int slot = 0; slot < order.Size(); ++slot)
         {
            const int query = order[slot], count = query == 0 ? 30 : 20;
            if (!(basis->QueryKey(slot) == queries->Key(query)) ||
                table.offsets[slot+1]-table.offsets[slot] != count ||
                base.offsets[slot+1]-base.offsets[slot] != count ||
                !(std::abs(values[slot]-jet[query*ops.size()+functional]) < 1e-8))
            { out << "Tabulated and direct field outputs or support sizes differ.\n"; return false; }
            for (int local = 0; local < count; ++local)
            {
               const int entry = table.offsets[slot]+local, other = base.offsets[slot]+local;
               if (sources->Ids()[table.source_indices[entry]] != ranked[query][local].second ||
                   table.source_indices[entry] != base.source_indices[other] ||
                   !(std::abs(table.weights[entry]-base.weights[other]) < 1e-10))
               { out << "Tabulated source order or physical weights differ.\n"; return false; }
            }
         }
      }
      if (!counted->VisitedEach(*queries, passes)) { return false; }
      if (search != counted && search->GetBackend() == PointNeighborSearch::Backend::Host)
      {
         const auto warm = detail::host_search_builds;
         if (!space.Evaluate(*moved, ops, changed, direct, out)) { return false; }
         if (!(detail::host_search_builds == warm))
         { out << "Changing query positions and coefficients rebuilt the source index.\n"; return false; }
         const auto *jet = direct.HostRead();
         for (int slot = 0; slot < moved->Size(); ++slot)
         {
            const auto *point = moved->Coordinates() + 2*slot;
            if (!(std::abs(jet[2*slot] - point[1]*(point[0]+point[1])) < 1e-9 &&
                  std::abs(jet[2*slot+1] - 2) < 1e-9))
            { out << "Warm host evaluation did not reproduce the changed field.\n"; return false; }
         }
      }
   }
   return true;
}

bool ExactSupportBoundary(std::ostream &out)
{
   std::vector<Site> sites;
   for (int point = 0; point < 18; ++point)
   { sites.push_back({(point/5-2)*0.125, (point%5-2)*0.125, 0}); }
   const real_t tiny = std::ldexp(real_t(1), -128);
   sites.insert(sites.end(), {{1, 2*tiny, 0}, {-1, 0, 0}, {tiny, -1, 0}});
   const auto sources = Points(sites, 2), query = Points({{0, 0, 0}}, 2, false, 99);
   using Method = PointNeighborSearch::Method;
   for (auto method : {Method::BruteForce, Method::KDTree})
   {
      const auto search = PointNeighborSearch::Create(sources, method);
      StencilReport report;
      PointSpace space(sources, std::make_shared<LocalRBFApproximation>(search, 0.5, std::ref(report)));
      const auto row = space.CreateEvaluator({Functional::Value()})->ComputeWeights(*query, 0);
      if (!row.Accepted() || row.source_indices.Size() != 20 || report.attempts.size() != 1 ||
          row.source_indices[18] != 19 || row.source_indices[19] != 20)
      { out << "RBF cutoff treated distinct exact distances as an ID tie.\n"; return false; }
      const auto radius = report.attempts.front().search_radius;
      if (radius != 2)
      { out << "Expected doubled support radius 2; got " << radius << " for a source outside radius 1.\n"; return false; }
   }
   return true;
}

bool UnusedDistantSource(std::ostream &out)
{
   const int count = 20;
   std::vector<Site> sites;
   for (int point = 0; point < count; ++point)
   { sites.push_back({(point/5-2)*0.125, (point%5-2)*0.125, 0}); }
   const auto local = Points(sites, 2);
   sites.push_back({1e200, 0, 0});
   const auto padded = Points(sites, 2);
   const Site center{0.03125, 0.09375, 0};
   const auto query = Points({center}, 2, false, 99);
   const Array<int> order({0});
   const std::vector<Functional> ops{Functional::Value(), Functional::Laplacian()};
   const auto polynomial = [](const Site &site) { return 1+site[0]*site[0]+2*site[1]*site[1]; };
   const real_t exact[] = {polynomial(center), 6};
   using Method = PointNeighborSearch::Method;
   for (auto method : {Method::BruteForce, Method::KDTree})
   {
      for (const auto &sources : {local, padded})
      {
         const auto search = PointNeighborSearch::Create(sources, method);
         StencilReport report;
         PointSpace space(sources, std::make_shared<LocalRBFApproximation>(search, 0.5, std::ref(report)));
         const auto basis = space.Tabulate(*query, order, ops, out);
         if (!basis || report.calls != 1 || report.attempts.size() != 1 ||
             report.attempts[0].requested != count || report.attempts[0].failure != LocalRBFFailure::None)
         { out << "Expected first support to succeed with " << sources->Size() << " sources.\n"; return false; }
         Vector field(sources->Size()), direct;
         for (int point = 0; point < count; ++point) { field[point] = polynomial(sites[point]); }
         if (sources == padded) { field[count] = std::numeric_limits<real_t>::quiet_NaN(); }
         if (!space.Evaluate(*query, order, ops, field, direct, out) ||
             direct.Size() != int(ops.size()) || report.calls != 1) { return false; }
         for (int functional = 0; functional < int(ops.size()); ++functional)
         {
            Vector applied(1);
            PointBasisOperator(space, basis, functional).Mult(field, applied);
            if (!(std::abs(applied.HostRead()[0]-exact[functional]) < 1e-10 &&
                  std::abs(direct.HostRead()[functional]-exact[functional]) < 1e-10))
            { out << "Incorrect local field result with " << sources->Size() << " sources.\n"; return false; }
         }
      }
   }
   return true;
}

bool CloudRows(int dim, int inverse_spacing, bool jitter, std::ostream &out)
{
   const auto cloud = GenerateUnitBallCloud(10, dim, inverse_spacing,
                      jitter ? std::optional<std::uint64_t>(17) : std::nullopt);
   StencilReport report;
   const auto space = ScalarSpace(cloud, 1.0/inverse_spacing, std::ref(report));
   const auto evaluator = space.CreateEvaluator({Functional::Laplacian()});
   int interior = 0, boundary = 0, grown = 0;
   real_t worst = 0, moments = 0, backward = 0;
   for (int query_index = 0; query_index < cloud->Size(); ++query_index)
   {
      const auto result = evaluator->ComputeWeights(*cloud, query_index);
      if (report.calls != query_index+1 || !(report.query == result.query) ||
          report.attempts.empty()) { return false; }
      const auto &last = report.attempts.back();
      if (!result.Accepted() || !result.failure.empty() ||
          !(result.query == cloud->Key(query_index)) ||
          result.source_namespace != cloud->PointNamespace() ||
          result.weights.Height() != result.source_indices.Size() ||
          result.weights.Width() != 1 ||
          last.source_ids.size() != std::size_t(result.source_indices.Size()) ||
          result.source_indices[0] != query_index || last.source_ids[0] != cloud->Ids()[query_index] ||
          !(last.moment_error <= 1e-10) ||
          !(last.polynomial.condition <= 1e8) ||
          !(last.augmented.condition <= 1e10))
      {
         out << "Cloud row failed: dim=" << dim << " m=" << inverse_spacing
             << " row=" << query_index << " failure="
             << LocalRBFFailureName(last.failure)
             << " ranks=" << last.polynomial.rank << '/' << last.augmented.rank
             << " conditions=" << last.polynomial.condition << '/'
             << last.augmented.condition << '\n';
         return false;
      }
      for (int entry = 0; entry < result.source_indices.Size(); ++entry)
      {
         if (cloud->Ids()[result.source_indices[entry]] != last.source_ids[entry])
         {
            return false;
         }
      }
      worst = std::max(worst, LaplacianCubicError(*cloud, cloud->Coordinates()+dim*query_index,
                                                 result));
      moments = std::max(moments, last.moment_error);
      backward = std::max(backward, last.backward_error);
      (cloud->Attributes()[query_index] == CloudInterior ? interior : boundary)++;
      grown += report.attempts.size() > 1;
   }
   out << dim << "D h=1/" << inverse_spacing
       << (jitter ? " seed=17" : " regular")
       << " interior=" << interior << " boundary=" << boundary << " grown="
       << grown << " max cubic error=" << worst << " scaled moment=" << moments
       << " backward error=" << backward << '\n';
   return interior > 0 && boundary > 0 && worst < 1e-9;
}

bool KernelPatch(int dim)
{
   const auto cloud = GenerateUnitBallCloud(10, dim, 4);
   const auto queries = Points({{0, 0, 0}, {0.012, -0.018, 0.015}}, dim, false, 99);
   std::vector<Functional> functionals{Functional::Value()};
   for (int axis = 0; axis < dim; ++axis)
   { functionals.push_back(Functional::FirstDerivative(axis)); }
   for (int first = 0; first < dim; ++first)
   {
      for (int second = first; second < dim; ++second)
      { functionals.push_back(Functional::SecondDerivative(first, second)); }
   }
   functionals.push_back(Functional::Laplacian());
   const auto evaluator = ScalarSpace(cloud, 0.25).CreateEvaluator(functionals);
   const int coeffs[] = {1, -4, 6, -4, 1};
   for (int query_index = 0; query_index < queries->Size(); ++query_index)
   {
      const auto result = evaluator->ComputeWeights(*queries, query_index);
      if (!result.Accepted() || result.weights.Width() != int(functionals.size()))
      { return false; }
      const auto center = queries->Coordinates() + dim*query_index;
      int polynomial_column = 0;
      const auto reproduces = [&](std::initializer_list<int> axes)
      {
         return CubicError(*cloud, result, polynomial_column++, [&](const Powers &powers)
         { return MonomialPartial(center, powers, dim, axes); }) < 1e-10;
      };
      if (!reproduces({})) { return false; }
      for (int axis = 0; axis < dim; ++axis)
      { if (!reproduces({axis})) { return false; } }
      for (int first = 0; first < dim; ++first)
      {
         for (int second = first; second < dim; ++second)
         { if (!reproduces({first, second})) { return false; } }
      }
      Vector exact(functionals.size()), samples(result.weights.Height());
      exact = 0.0;
      samples = 0.0;
      for (int knot = 0; knot < 5; ++knot)
      {
         const real_t shift = (knot-2)*0.25;
         const Site delta{center[0]-shift, center[1], dim == 3 ? center[2] : 0};
         const real_t radius = std::hypot(delta[0], delta[1], delta[2]);
         int functional_index = 0;
         const real_t coeff = coeffs[knot];
         exact[functional_index++] += coeff*std::pow(radius, 3);
         for (int axis = 0; axis < dim; ++axis)
         { exact[functional_index++] += coeff*3*radius*delta[axis]; }
         for (int first = 0; first < dim; ++first)
         {
            for (int second = first; second < dim; ++second)
            {
               const real_t mixed = radius == 0 ? 0 : delta[first]*delta[second]/radius;
               exact[functional_index++] += coeff*3*(mixed + (first == second ? radius : 0));
            }
         }
         exact[functional_index] += coeff*3*(dim+1)*radius;
         bool found = false;
         for (int entry = 0; entry < samples.Size(); ++entry)
         {
            const auto point = cloud->Coordinates()+dim*result.source_indices[entry];
            const real_t distance = std::hypot(point[0]-shift, point[1],
                                               dim == 3 ? point[2] : 0);
            found |= distance == 0;
            samples[entry] += coeff*std::pow(distance, 3);
         }
         if (!found) { return false; }
      }
      Vector action(exact.Size());
      result.weights.MultTranspose(samples, action);
      action -= exact;
      if (action.CheckFinite() || action.Normlinf() >= 1e-10) { return false; }
   }
   return true;
}

std::vector<Site> Grid()
{
   std::vector<Site> grid;
   for (int ix = -3; ix <= 3; ++ix)
   {
      for (int iy = -3; iy <= 3; ++iy)
      {
         grid.push_back({real_t(ix), real_t(iy), 0});
      }
   }
   return grid;
}

bool Invariance()
{
   auto sites = Grid();
   const std::vector<Site> centers{{0, 0, 0}, {0.25, 0.375, 0}};
   const auto queries = Points(centers, 2, false, 99);
   const auto reversed = Points(centers, 2, true, 99);
   const std::vector<Functional> ops =
   {
      Functional::Value(), Functional::FirstDerivative(1),
      Functional::SecondDerivative(0, 1), Functional::Laplacian()
   };
   StencilReport base_report, permuted_report, scaled_report;
   const auto original = ScalarSpace(Points(sites, 2), 0.125,
                                     std::ref(base_report)).CreateEvaluator(ops);
   const auto permuted =
      ScalarSpace(Points(sites, 2, true), 0.125,
                  std::ref(permuted_report)).CreateEvaluator(ops);
   const auto transform = [](Site point)
   {
      return Site{8*point[0]+32, 8*point[1]-16, 0};
   };
   std::transform(sites.begin(), sites.end(), sites.begin(), transform);
   const auto moved = Points({transform(centers[0]), transform(centers[1])},
                             2, false, 99);
   const auto dilated = ScalarSpace(Points(sites, 2), 1,
                                    std::ref(scaled_report)).CreateEvaluator(ops);
   for (int query_index = 0; query_index < 2; ++query_index)
   {
      const auto base = original->ComputeWeights(*queries, query_index);
      const auto other = permuted->ComputeWeights(*reversed, 1-query_index);
      const auto scaled = dilated->ComputeWeights(*moved, query_index);
      if (base_report.attempts.empty() || permuted_report.attempts.empty() ||
          scaled_report.attempts.empty()) { return false; }
      const auto &last = base_report.attempts.back();
      if (!base.Accepted() || !other.Accepted() || !scaled.Accepted() ||
          !(base.query == other.query) ||
          last.search_radius <= 0.25 ||
          last.source_ids != permuted_report.attempts.back().source_ids ||
          last.source_ids != scaled_report.attempts.back().source_ids ||
          scaled_report.attempts.back().scale != 8*last.scale)
      { return false; }
      const int dilation[] = {1, 8, 64, 64};
      for (int functional_index = 0; functional_index < base.weights.Width(); ++functional_index)
      {
         for (int entry = 0; entry < base.weights.Height(); ++entry)
         {
            const real_t weight = base.weights(entry, functional_index);
            if (weight != other.weights(entry, functional_index) ||
                !(std::abs(weight - dilation[functional_index]*scaled.weights(entry, functional_index)) < 1e-12))
            { return false; }
         }
      }
   }
   return true;
}

bool PoissonPatch(std::ostream &out)
{
   const auto sites = Grid();
   const std::vector<Site> centers{{0.25, 0.375, 0}, {-0.5, 0.25, 0}};
   const auto queries = Points(centers, 2, true, 99);
   const Array<int> row_points({1, 0});
   const auto sources = Points(sites, 2, true);
   Array<int> coefficient_indices(sources->Size());
   Vector values(sources->Size());
   for (int point = 0; point < sources->Size(); ++point)
   {
      const int coefficient_index = (point+11)%sources->Size();
      coefficient_indices[point] = coefficient_index;
      const auto coord = sources->Coordinates()+2*point;
      values[coefficient_index] = 1 + coord[0]*coord[0]*coord[0] +
                         (coord[0]+coord[1])*coord[1]*coord[1];
   }
   const auto trial = ScalarSpace(sources, 1, {}, &coefficient_indices);
   const std::vector<Functional> laplacian{Functional::Laplacian()};
   const auto evaluator = trial.CreateEvaluator(laplacian);
   auto matrices = AssembleCollocationMatrices(trial, *queries, row_points,
                                               laplacian, out);
   if (matrices.empty()) { return false; }
   *matrices[0] *= -1;
   Vector negative(row_points.Size());
   matrices[0]->Mult(values, negative);
   const auto negative_values = negative.HostRead();
   const auto trial_values = values.HostRead();
   for (int query_slot = 0; query_slot < row_points.Size(); ++query_slot)
   {
      auto stencil = evaluator->ComputeWeights(*queries, row_points[query_slot]);
      if (!stencil.Accepted()) { return false; }
      real_t positive = 0;
      for (int entry = 0; entry < stencil.weights.Height(); ++entry)
      {
         const int coefficient_index = coefficient_indices[stencil.source_indices[entry]];
         positive += stencil.weights(entry, 0)*trial_values[coefficient_index];
      }
      const real_t exact = 8*centers[query_slot][0]+6*centers[query_slot][1];
      if (!(std::abs(positive-exact) < 1e-11 &&
            std::abs(negative_values[query_slot]+exact) < 1e-11)) { return false; }
      stencil.weights(0, 0) = std::numeric_limits<real_t>::quiet_NaN();
      if (!std::isinf(LaplacianCubicError(*sources, centers[query_slot].data(), stencil)))
      { return false; }
   }

   const Array<int> interior({30, 16, 24});
   Array<int> free_dofs(interior.Size());
   Vector rhs(interior.Size()), exact(interior.Size()), action(interior.Size());
   Vector prescribed(values);
   auto boundary_values = prescribed.HostReadWrite();
   for (int row = 0; row < interior.Size(); ++row)
   {
      const int point = interior[row];
      const auto coord = sources->Coordinates()+2*point;
      rhs[row] = -8*coord[0]-6*coord[1];
      free_dofs[row] = coefficient_indices[point];
      exact[row] = boundary_values[coefficient_indices[point]];
      boundary_values[coefficient_indices[point]] = std::numeric_limits<real_t>::quiet_NaN();
   }
   matrices = AssembleCollocationMatrices(trial, *sources, interior,
                                          laplacian, out);
   if (matrices.empty()) { return false; }
   *matrices[0] *= -1;
   auto reduced = ReduceDirichletSystem(*matrices[0], free_dofs, prescribed, rhs);
   reduced->Mult(exact, action);
   action -= rhs;
   return action.CheckFinite() == 0 && action.Normlinf() < 1e-11;
}

bool AdvectionDiffusionReaction(std::ostream &out)
{
   const auto sources = Points(Grid(), 2, true);
   Array<int> coefficient_indices(sources->Size()), interior, free_dofs;
   Vector prescribed(sources->Size());
   for (int point = 0; point < sources->Size(); ++point)
   {
      const int coefficient_index = (point+7)%sources->Size();
      coefficient_indices[point] = coefficient_index;
      const auto coord = sources->Coordinates() + 2*point;
      const real_t xcoord = coord[0], ycoord = coord[1];
      prescribed[coefficient_index] = 1 + xcoord + (xcoord*xcoord+ycoord*ycoord)*ycoord;
      if (std::abs(xcoord) < 3 && std::abs(ycoord) < 3)
      {
         interior.Append(point);
         free_dofs.Append(coefficient_index);
      }
   }
   const auto trial = ScalarSpace(sources, 1, {}, &coefficient_indices);
   const std::vector<Functional> ops =
   {Functional::Value(), Functional::FirstDerivative(0), Functional::Laplacian()};
   auto matrices = AssembleCollocationMatrices(trial, *sources, interior,
                                               ops, out);
   if (matrices.size() != 3) { return false; }
   const int size = interior.Size();
   Vector velocity(size), rhs(size), exact(size);
   for (int row = 0; row < size; ++row)
   {
      const auto coord = sources->Coordinates() + 2*interior[row];
      const real_t xcoord = coord[0], ycoord = coord[1];
      velocity[row] = 1 + ycoord/4;
      exact[row] = prescribed[free_dofs[row]];
      rhs[row] = 2*exact[row] + velocity[row]*(1 + 2*xcoord*ycoord) - 8*ycoord;
   }
   matrices[1]->ScaleRows(velocity);
   std::unique_ptr<SparseMatrix> transport(Add(2, *matrices[0], 1, *matrices[1]));
   std::unique_ptr<SparseMatrix> rows(Add(1, *transport, -1, *matrices[2]));
   auto reduced = ReduceDirichletSystem(*rows, free_dofs, prescribed, rhs);
   DenseMatrix system;
   reduced->ToDenseMatrix(system);
   Array<int> pivots(size);
   LUFactors factors(system.Data(), pivots.GetData());
   if (!factors.Factor(size)) { return false; }
   factors.Solve(size, 1, rhs.HostReadWrite());
   rhs -= exact;
   return !rhs.CheckFinite() && rhs.Normlinf() < 1e-10;
}

bool Diagnostics(std::ostream &out)
{
   const auto query = Points({{0, 0, 0}}, 2, false, 99);
   StencilReport report;
   const auto &attempts = report.attempts;
   const auto build = [&](const std::shared_ptr<const PointSet> &sources)
   {
      const auto space = ScalarSpace(sources, 0.25, std::ref(report));
      return space.CreateEvaluator({Functional::Laplacian()})->ComputeWeights(*query, 0);
   };
   const auto rejected = [&](const PointBasisWeights &result,
                             LocalRBFFailure reason)
   {
      if (!result.Accepted() && result.source_indices.Size() == 0 &&
          result.weights.Height() == 0 && result.weights.Width() == 0 &&
          !attempts.empty() && report.query == result.query &&
          attempts.back().failure == reason &&
          result.failure.find(LocalRBFFailureName(reason)) == 0) { return true; }
      out << "Expected stencil rejection: " << LocalRBFFailureName(reason)
          << ", got " << result.failure << '\n';
      return false;
   };
   std::vector<Site> sites;
   for (int index = -10; index < 10; ++index)
   {
      sites.push_back({index/12.0, 0, 0});
   }
   const auto short_sources = Points(sites, 2);
   const auto short_row = build(short_sources);
   const auto without_report = [&](const std::shared_ptr<const PointSet> &sources)
   {
      auto evaluator = ScalarSpace(sources, 0.25).CreateEvaluator({Functional::Laplacian()});
      return evaluator->ComputeWeights(*query, 0);
   };
   const auto quiet_rejection = without_report(short_sources);
   if (!rejected(short_row, LocalRBFFailure::InsufficientSources) ||
       quiet_rejection.Accepted() || quiet_rejection.failure != short_row.failure ||
       report.calls != 1 || attempts.size() != 2 || attempts[1].requested != 30 ||
       attempts[0].failure != LocalRBFFailure::PolynomialRank)
   { return false; }
   for (int index = 0; index < 20; ++index)
   {
      const double radius = 1.1 + 0.035*index, angle = 2.4*index;
      sites.push_back({radius*std::cos(angle), radius*std::sin(angle), 0});
   }
   const auto grown_sources = Points(sites, 2);
   const auto grown = build(grown_sources);
   const auto quiet = without_report(grown_sources);
   if (!grown.Accepted() || !grown.failure.empty() || report.calls != 2 ||
       attempts.size() != 2 || attempts[0].failure != LocalRBFFailure::PolynomialRank ||
       attempts[1].requested != 30 || grown.weights.Height() != 30 ||
       attempts[1].search_radius < attempts[1].scale ||
       LaplacianCubicError(*grown_sources, query->Coordinates(), grown) > 1e-10)
   { return false; }
   if (quiet.source_indices != grown.source_indices || !quiet.failure.empty() ||
       quiet.weights.Width() != 1 || quiet.weights.Height() != grown.weights.Height())
   { return false; }
   for (int entry = 0; entry < grown.weights.Height(); ++entry)
   { if (quiet.weights(entry, 0) != grown.weights(entry, 0)) { return false; } }
   const std::shared_ptr<const PointSet> mixed_queries = Points({{0, 0, 0}, {1.2, 0.7, 0}}, 2, false, 99);
   const std::unique_ptr<PointBasisEvaluator> evaluator = ScalarSpace(grown_sources, 0.25).
         CreateEvaluator({Functional::Laplacian()});
   const Array<int> selection({1, 0, 1});
   const std::vector<PointBasisWeights> mixed = evaluator->ComputeWeights(*mixed_queries, selection);
   if (mixed.size() != 3 || mixed[0].weights.Height() != 20 || mixed[1].weights.Height() != 30)
   { out << "Expected distinct support sizes in one RBF batch.\n"; return false; }
   const auto direct = ScalarSpace(grown_sources, 0.25);
   Vector samples(direct.NumDofs()), values;
   for (int point = 0; point < samples.Size(); ++point) { samples[point] = std::sin(real_t(point)); }
   if (!direct.Evaluate(*mixed_queries, selection, {Functional::Laplacian()}, samples, values, out))
   { return false; }
   for (int slot = 0; slot < selection.Size(); ++slot)
   {
      const PointBasisWeights single = evaluator->ComputeWeights(*mixed_queries, selection[slot]);
      if (!(single.query == mixed[slot].query) || single.source_indices != mixed[slot].source_indices)
      { return false; }
      real_t expected = 0;
      for (int entry = 0; entry < single.weights.Height(); ++entry)
      {
         if (std::abs(single.weights(entry, 0)-mixed[slot].weights(entry, 0)) > 1e-12) { return false; }
         expected += single.weights(entry, 0)*samples.HostRead()[single.source_indices[entry]];
      }
      if (!(std::abs(values.HostRead()[slot]-expected) < 1e-8)) { return false; }
   }
   std::vector<Site> separated = Grid();
   for (Site &site : separated) { site[0] += 100; }
   for (int index = -22; index <= 22; ++index) { separated.push_back({index/32.0, 0, 0}); }
   const PointSpace split = ScalarSpace(Points(separated, 2), 0.25);
   const std::shared_ptr<const PointSet> split_queries = Points({{0, 0, 0}, {100, 0, 0}}, 2, false, 99);
   const std::vector<PointBasisWeights> split_rows = split.CreateEvaluator({Functional::Laplacian()})
         ->ComputeWeights(*split_queries, selection);
   if (split_rows.size() != 3 || !split_rows[0].Accepted() || split_rows[1].Accepted() ||
       split_rows[1].failure != "polynomial rank" || !split_rows[2].Accepted()) { return false; }
   std::ostringstream failure;
   if (split.Tabulate(*split_queries, selection, {Functional::Laplacian()}, failure, 1) ||
       failure.str().find("Rejected basis query 1 at point ") != 0) { return false; }
   samples.SetSize(split.NumDofs());
   samples = 0.0;
   for (int batch_size : {1, 3})
   {
      std::ostringstream errors;
      if (split.Evaluate(*split_queries, selection, {Functional::Value()}, samples, values, errors, batch_size) ||
          values.Size() || errors.str().find("Rejected field query 1 at point ") != 0 ||
          errors.str().find("polynomial rank") == std::string::npos) { return false; }
   }
   sites = Grid();
   sites.push_back(sites.back());
   const auto duplicate = build(Points(sites, 2));
   if (!rejected(duplicate, LocalRBFFailure::CoincidentSources) ||
       attempts[0].source_ids !=
       std::vector<std::uint64_t>{(1ULL<<53)+48, (1ULL<<53)+49})
   { return false; }
   sites = Grid();
   for (auto &point : sites) { point[1] *= 0.002; }
   const auto thin = build(Points(sites, 2));
   if (!rejected(thin, LocalRBFFailure::PolynomialCondition) ||
       attempts.size() != 3 || attempts.back().polynomial.rank != 10)
   { return false; }
   sites = Grid();
   sites[25] = {0.0001, 0, 0};
   if (!rejected(build(Points(sites, 2)), LocalRBFFailure::AugmentedCondition))
   { return false; }
   for (auto site : Grid()) { site[0] += 100; sites.push_back(site); }
   const auto augmented = ScalarSpace(Points(sites, 2), 0.25).CreateEvaluator({Functional::Laplacian()});
   const auto survivors = augmented->ComputeWeights(*split_queries, selection);
   const auto isolated = augmented->ComputeWeights(*split_queries, 1);
   if (survivors.size() != 3 || survivors[1].failure != "augmented condition" || !isolated.Accepted())
   { out << "Mixed batch did not preserve the augmented-condition rejection.\n"; return false; }
   for (int slot : {0, 2})
   {
      if (!survivors[slot].Accepted() || survivors[slot].source_indices != isolated.source_indices) { return false; }
      for (int entry = 0; entry < isolated.weights.Height(); ++entry)
      {
         if (!(std::abs(survivors[slot].weights(entry,0)-isolated.weights(entry,0)) < 1e-11)) { return false; }
      }
   }
   for (real_t scale : {1e-200, 1e200})
   {
      sites = Grid();
      for (auto &point : sites)
      {
         point[0] *= scale;
         point[1] *= scale;
      }
      const auto space = ScalarSpace(Points(sites, 2), 1, std::ref(report));
      const auto value = space.CreateEvaluator({Functional::Value()});
      const auto batch = space.CreateEvaluator({Functional::Value(),
                                                Functional::Laplacian()});
      const auto value_row = value->ComputeWeights(*query, 0);
      if (!value_row.Accepted())
      { out << "Value stencil rejected at scale " << scale << ": " << value_row.failure << '\n'; return false; }
      const auto result = batch->ComputeWeights(*query, 0);
      if (!rejected(result, LocalRBFFailure::UnrepresentableWeights) ||
          result.failure != "unrepresentable weights (functional 1)" ||
          attempts.back().failed_functional != 1)
      { return false; }
      Vector zero_field(space.NumDofs()), jet;
      zero_field = 0.0;
      if (!space.Evaluate(*query, Array<int>({0}), {Functional::Value(), Functional::Laplacian()},
                          zero_field, jet, out) || jet.Size() != 2 || jet.HostRead()[0] != 0 ||
          jet.HostRead()[1] != 0) { return false; }
   }
   const auto ball = GenerateUnitBallCloud(5, 3, 4);
   sites.clear();
   for (int point_index = 0; point_index < ball->Size(); ++point_index)
   {
      if (ball->Attributes()[point_index] == CloudBoundary)
      {
         const auto point = ball->Coordinates()+3*point_index;
         sites.push_back({point[0], point[1], point[2]});
      }
   }
   for (int pass = 0; pass < 2; ++pass)
   {
      const auto bad = Points(sites, 3);
      const auto space = ScalarSpace(bad, 0.25, std::ref(report));
      const auto evaluator = space.CreateEvaluator({Functional::Laplacian()});
      const auto result = evaluator->ComputeWeights(*bad, 0);
      if (!rejected(result, LocalRBFFailure::PolynomialRank) ||
          attempts.size() != 3 || attempts.back().requested != 80)
      { return false; }
      for (auto &point : sites) { point[2] = 0; }
   }
   return true;
}

}

int RunRbfSetupTests(std::ostream &out)
{
   if (!ScaledConstantField(out)) { return 1; }
   if (!OrderedCoincidences(out)) { return 1; }
   if (!SharedSearchEvaluation(out)) { out << "Shared neighbor search RBF integration failed.\n"; return 1; }
   if (!SpectrumBatchCheck()) { out << "Batched singular spectrum check failed.\n"; return 1; }
   for (int dim : {2, 3})
   {
      if (!ReferenceWeights(dim)) { out << dim << "D LAPACK reference weights or spectra differ.\n"; return 1; }
      if (!DirectFieldEvaluation(dim, out)) { out << dim << "D weight-free field evaluation failed.\n"; return 1; }
      if (!KernelPatch(dim)) { out << "RBF kernel patch failed.\n"; return 1; }
   }
   if (!Diagnostics(out)) { out << "Stencil diagnostics failed.\n"; return 1; }
   if (!ExactSupportBoundary(out)) { return 1; }
   if (!UnusedDistantSource(out)) { return 1; }
   out << "Batched RBF setup, weight-free evaluation, growth/rejections and LAPACK reference checks passed.\n";
   return 0;
}

int RunRbfFdTests(std::ostream &out)
{
   for (int dim : {2, 3})
   {
      if (!KernelPatch(dim)) { out << "RBF kernel patch failed.\n"; return 1; }
      for (int inverse_spacing : {4, 6, 8, 12})
      {
         for (bool jitter : {false, true})
         {
            if (!CloudRows(dim, inverse_spacing, jitter, out)) { return 1; }
         }
      }
   }
   if (!Invariance()) { out << "Stencil invariance failed.\n"; return 1; }
   if (!PoissonPatch(out))
   { out << "Poisson permutation/lifting patch failed.\n"; return 1; }
   if (!AdvectionDiffusionReaction(out))
   { out << "Variable advection-diffusion-reaction solve failed.\n"; return 1; }
   if (!Diagnostics(out)) { out << "Stencil diagnostics failed.\n"; return 1; }
   out << "RBF-FD functional checks and advection-diffusion-reaction solve passed.\n";
   return 0;
}

}
}
#endif
