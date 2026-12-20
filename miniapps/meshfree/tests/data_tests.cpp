#include "meshfree_tests.hpp"
#include "search_checks.hpp"
#include "../common/detail/host_search_builds.hpp"
#include "../common/detail/search_backends.hpp"
#include "../common/point_search.hpp"
#include "../common/point_set.hpp"
#include "../common/point_space.hpp"
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <ostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace mfem
{
namespace meshfree
{
std::shared_ptr<const PointNeighborSearch> MakeTiledTestSearch(std::shared_ptr<const PointSet> sources)
{
   using Search = PointNeighborSearch;
   if (Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK))
   { return Search::Create(sources, Search::Method::BruteForce, Search::Backend::Device); }
   if (Device::Allows(Backend::DEBUG_DEVICE))
   { return Search::Create(sources, Search::Method::BruteForce, Search::Backend::Debug); }
   return nullptr;
}

Table MakeLayoutTable(std::initializer_list<std::initializer_list<int>> rows)
{
   Table layouts;
   layouts.MakeI(static_cast<int>(rows.size()));
   int row = 0;
   for (const auto &slots : rows)
   {
      layouts.AddColumnsInRow(row++, static_cast<int>(slots.size()));
   }
   layouts.MakeJ();
   row = 0;
   for (const auto &slots : rows)
   {
      for (int descriptor : slots) { layouts.AddConnection(row, descriptor); }
      ++row;
   }
   layouts.ShiftUpI();
   return layouts;
}

namespace
{

using testing::SameBatch;

static_assert(!std::is_copy_assignable<PointSet>::value &&
              !std::is_move_assignable<PointSet>::value &&
              !std::is_copy_assignable<PointDofLayout>::value &&
              !std::is_move_assignable<PointDofLayout>::value &&
              !std::is_copy_assignable<PointBasis>::value &&
              !std::is_move_assignable<PointBasis>::value &&
              !std::is_copy_assignable<SupportGraph>::value &&
              !std::is_move_assignable<SupportGraph>::value,
              "Shared immutable objects must not be replaceable.");

static_assert(!std::is_convertible<std::shared_ptr<const PointSet>,
              PointDofLayout>::value, "PointDofLayout construction must be explicit.");

class DataChecks
{
public:
   explicit DataChecks(std::ostream &out) : out(out) { }

   bool Expect(bool condition, const char *name)
   {
      ++checks;
      if (!condition)
      {
         ++failures;
         out << "FAIL: " << name << '\n';
      }
      return condition;
   }

   std::shared_ptr<const SupportGraph> Search(
      std::shared_ptr<const PointSet> queries,
      std::shared_ptr<const PointSet> sources,
      const SupportOptions &options, const char *name)
   {
      auto result = SupportGraph::Build(queries, sources, options);
      Expect(result.graph &&
             result.failure == SupportSearchResult::Failure::None &&
             result.query_index == -1, name);
      return result.graph;
   }

   int Finish()
   {
      out << "meshfree data tests: " << checks - failures << '/' << checks
          << " checks passed; " << failures << " failures\n";
      return failures == 0 ? 0 : 1;
   }

private:
   std::ostream &out;
   int checks = 0;
   int failures = 0;
};

std::shared_ptr<const PointSet> MakePoints(
   std::uint64_t space, int dimension,
   std::initializer_list<std::uint64_t> ids,
   std::initializer_list<real_t> coordinates)
{
   return std::make_shared<const PointSet>(
             space, dimension, Array<std::uint64_t>(ids), Vector(coordinates));
}

std::vector<std::uint64_t> RowIds(const SupportGraph &graph, int row)
{
   std::vector<std::uint64_t> ids;
   for (int entry = graph.RowOffsets()[row];
        entry < graph.RowOffsets()[row + 1]; ++entry)
   {
      ids.push_back(graph.Sources()->Ids()[graph.Columns()[entry]]);
   }
   return ids;
}

void ExpectRow(DataChecks &checks,
               const std::shared_ptr<const SupportGraph> &graph,
               int row, std::initializer_list<std::uint64_t> ids,
               const char *name)
{
   checks.Expect(graph &&
                 RowIds(*graph, row) == std::vector<std::uint64_t>(ids),
                 name);
}

bool SamePersistentRows(const SupportGraph &left, const SupportGraph &right)
{
   if (left.NumRows() != right.NumRows() ||
       left.Queries()->PointNamespace() != right.Queries()->PointNamespace() ||
       left.Sources()->PointNamespace() != right.Sources()->PointNamespace())
   {
      return false;
   }
   for (int row = 0; row < left.NumRows(); ++row)
   {
      const int other = right.Queries()->FindLocal(left.Queries()->Key(row));
      if (other < 0 || RowIds(left, row) != RowIds(right, other))
      {
         return false;
      }
   }
   return true;
}

void CheckPoints(DataChecks &checks)
{
   const std::uint64_t large = (std::uint64_t(1) << 53) + 1;
   Array<std::uint64_t> ids({large, large + 1});
   Vector coordinates({real_t(0), real_t(0), real_t(1), real_t(0)});
   Array<int> attributes({7, 9});
   auto points = std::make_shared<const PointSet>(4, 2, ids, coordinates,
                                                 &attributes);
   ids[0] = 12;
   coordinates[0] = 15;
   attributes[0] = 18;
   checks.Expect(points->Ids()[0] == large && points->Coordinates()[0] == 0 &&
                 points->Attributes()[0] == 7,
                 "point set copies caller storage");
   checks.Expect(points->FindLocal({4, large}) == 0 &&
                 points->FindLocal({4, large + 1}) == 1 &&
                 points->FindLocal({4, 12}) == -1,
                 "exact lookup above 2^53");
   checks.Expect(points->PointNamespace() == 4 &&
                 points->Key(0) == PointKey{4, large} &&
                 points->Key(1) == PointKey{4, large + 1},
                 "complete keys combine shared namespace and stored IDs");
   auto independent = MakePoints(5, 2, {large}, {0, 0});
   checks.Expect(!(independent->Key(0) == points->Key(0)) &&
                 points->FindLocal(independent->Key(0)) == -1 &&
                 independent->FindLocal(points->Key(0)) == -1,
                 "equal integer IDs in different namespaces never alias");
   checks.Expect(PointKey{4, large} < PointKey{4, large + 1} &&
                 PointKey{4, large + 1} < PointKey{5, 0} &&
                 !(PointKey{5, 0} < PointKey{4, large}),
                 "key ordering includes namespace before integer ID");
   auto reordered = MakePoints(4, 2, {large + 1, large}, {1, 0, 0, 0});
   checks.Expect(reordered->Key(1) == points->Key(0) &&
                 reordered->FindLocal(points->Key(0)) == 1 &&
                 reordered->FindLocal(points->Key(1)) == 0,
                 "complete-key lookup survives point reordering");
   checks.Expect(points->NumOwned() == points->Size(), "serial owned prefix");
   auto untagged = MakePoints(4, 2, {large}, {0, 0});
   checks.Expect(untagged->Attributes()[0] == 0, "default point tag is zero");
   checks.Expect(untagged->Key(0) == points->Key(0) &&
                 untagged->FindLocal(points->Key(0)) == 0 &&
                 untagged->FindLocal(points->Key(1)) == -1,
                 "filtered point sets preserve keys, not all members");
}

void CheckSearch(DataChecks &checks)
{
   using Failure = SupportSearchResult::Failure;
   const std::uint64_t center = (std::uint64_t(1) << 53) + 1;
   auto cross = MakePoints(7, 2, {center, 40, 10, 30, 20},
                           {0, 0, 1, 0, -1, 0, 0, 1, 0, -1});
   auto axes = MakePoints(8, 3, {101, 6, 5, 4, 3, 2, 1},
                          {0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0,
                           0, -1, 0, 0, 0, 1, 0, 0, -1});
   SupportOptions options;
   options.count = 3;
   options.self = SelfPolicy::Require;
   auto nearest = checks.Search(cross, cross, options, "2D nearest search");
   if (!nearest) { return; }
   ExpectRow(checks, nearest, 0, {10, 20, center}, "2D tie break and ID order");
   auto permuted = MakePoints(7, 2, {20, 30, center, 10, 40},
                              {0, -1, 0, 1, 0, 0, -1, 0, 1, 0});
   for (const auto &queries : {cross, permuted})
   {
      for (const auto &sources : {cross, permuted})
      {
         auto reordered = checks.Search(queries, sources, options,
                                         "independently permuted search");
         checks.Expect(reordered && SamePersistentRows(*nearest, *reordered),
                       "query/source permutations preserve neighborhoods");
      }
   }
   auto graph = checks.Search(axes, axes, options, "3D nearest search");
   ExpectRow(checks, graph, 0, {1, 2, 101}, "3D equidistant ID ties");
   options.kind = SupportKind::Ball;
   options.radius = 1;
   options.boundary = RadiusBoundary::Open;
   graph = checks.Search(cross, cross, options, "open radius");
   ExpectRow(checks, graph, 0, {center}, "open radius excludes exact boundary");
   options.boundary = RadiusBoundary::Closed;
   graph = checks.Search(cross, cross, options, "closed radius");
   ExpectRow(checks, graph, 0, {10, 20, 30, 40, center}, "closed radius ties");
   graph = checks.Search(axes, axes, options, "3D closed radius");
   ExpectRow(checks, graph, 0, {1, 2, 3, 4, 5, 6, 101}, "3D radius boundary");
   options.self = SelfPolicy::Exclude;
   graph = checks.Search(cross, cross, options, "exclude self");
   ExpectRow(checks, graph, 0, {10, 20, 30, 40}, "exclude by identity");
   options.self = SelfPolicy::Allow;
   options.radius = 0;
   graph = checks.Search(cross, cross, options, "zero closed radius");
   ExpectRow(checks, graph, 0, {center},
             "zero radius includes coincident point");
   options.boundary = RadiusBoundary::Open;
   graph = checks.Search(cross, cross, options, "zero open radius");
   checks.Expect(graph && graph->NumEntries() == 0, "empty rows are valid");
   options.self = SelfPolicy::Require;
   auto missing = SupportGraph::Build(cross, cross, options);
   checks.Expect(!missing.graph && missing.failure == Failure::MissingSelf &&
                 missing.query_index == 0 && missing.query == cross->Key(0) &&
                 missing.candidate_count == 0, "missing-self diagnostics");
   options.boundary = RadiusBoundary::Closed;
   graph = checks.Search(cross, cross, options, "retry with closed boundary");
   ExpectRow(checks, graph, 0, {center}, "recovered required self");
   options.kind = SupportKind::Nearest;
   options.count = 5;
   options.self = SelfPolicy::Exclude;
   const auto insufficient = SupportGraph::Build(cross, cross, options);
   checks.Expect(!insufficient.graph &&
                 insufficient.failure == Failure::InsufficientCandidates &&
                 insufficient.query_index == 0 &&
                 insufficient.query == cross->Key(0) &&
                 insufficient.candidate_count == 4,
                 "insufficient candidates return query identity and count");
   options.count = 4;
   graph = checks.Search(cross, cross, options, "caller-selected count retry");
   ExpectRow(checks, graph, 0, {10, 20, 30, 40}, "retry never changed inputs");
   ExpectRow(checks, nearest, 0, {10, 20, center},
             "previous graph is unchanged");

   options.count = 1;
   options.self = SelfPolicy::Require;
   auto independent = MakePoints(99, 2, {center}, {0, 0});
   missing = SupportGraph::Build(independent, cross, options);
   checks.Expect(!missing.graph && missing.failure == Failure::MissingSelf &&
                 missing.query == independent->Key(0) &&
                 missing.candidate_count == 5, "self is namespaced identity");
   options.self = SelfPolicy::Exclude;
   graph = checks.Search(independent, cross, options, "independent point sets");
   ExpectRow(checks, graph, 0, {center}, "coincidence does not imply self");
   auto large_ids = MakePoints(18, 2, {center + 1, center}, {1, 0, -1, 0});
   options.self = SelfPolicy::Allow;
   graph = checks.Search(independent, large_ids, options, "large-ID ties");
   ExpectRow(checks, graph, 0, {center}, "full uint64 tie precision");
   auto coincident = MakePoints(7, 2, {center, 1}, {0, 0, 0, 0});
   auto self_query = MakePoints(7, 2, {center}, {0, 0});
   options.self = SelfPolicy::Require;
   graph = checks.Search(self_query, coincident, options, "required self tie");
   ExpectRow(checks, graph, 0, {center}, "k counts required self");
   options.self = SelfPolicy::Exclude;
   graph = checks.Search(self_query, coincident, options, "coincident nonself");
   ExpectRow(checks, graph, 0, {1}, "no geometric deduplication");
   auto later_query = MakePoints(7, 2, {center, center + 1}, {0, 0, 1, 0});
   options.self = SelfPolicy::Require;
   missing = SupportGraph::Build(later_query, self_query, options);
   checks.Expect(!missing.graph && missing.failure == Failure::MissingSelf &&
                 missing.query_index == 1 &&
                 missing.query == later_query->Key(1),
                 "a later-row failure exposes no partial graph");

   const real_t extreme = std::numeric_limits<real_t>::max() / real_t(4);
   auto extreme_query = MakePoints(81, 2, {501}, {extreme, extreme});
   auto extreme_sources = MakePoints(82, 2, {30, 20, 10},
                                     {-extreme, -extreme, -extreme, extreme,
                                      extreme, -extreme});
   options.self = SelfPolicy::Allow;
   graph = checks.Search(extreme_query, extreme_sources, options,
                          "extreme finite nearest search");
   ExpectRow(checks, graph, 0, {10}, "extreme finite distances retain ID ties");
   options.kind = SupportKind::Ball;
   options.radius = real_t(2) * extreme;
   options.boundary = RadiusBoundary::Closed;
   graph = checks.Search(extreme_query, extreme_sources, options,
                          "extreme finite closed radius");
   ExpectRow(checks, graph, 0, {10, 20}, "extreme radius includes boundary");
   options.boundary = RadiusBoundary::Open;
   graph = checks.Search(extreme_query, extreme_sources, options,
                          "extreme finite open radius");
   ExpectRow(checks, graph, 0, {}, "extreme radius excludes boundary");
}

void CheckEuclideanComparisons(DataChecks &checks)
{
   const auto origin = MakePoints(7, 3, {1}, {0, 0, 0});
   const auto axial_first = MakePoints(8, 3, {10, 20}, {0, 0, 7, 3, 6, 2});
   const auto axial_last = MakePoints(8, 3, {20, 10}, {3, 6, 2, 0, 0, 7});
   SupportOptions options;
   for (const auto &sources : {axial_first, axial_last})
   {
      options.kind = SupportKind::Nearest;
      options.count = 1;
      auto graph = checks.Search(origin, sources, options, "exact distance tie");
      ExpectRow(checks, graph, 0, {10}, "nearest resolves equal squared distances by ID");
      options.kind = SupportKind::Ball;
      options.radius = 7;
      options.boundary = RadiusBoundary::Open;
      graph = checks.Search(origin, sources, options, "exact open ball");
      ExpectRow(checks, graph, 0, {}, "open ball excludes both distance-seven points");
      options.boundary = RadiusBoundary::Closed;
      graph = checks.Search(origin, sources, options, "exact closed ball");
      ExpectRow(checks, graph, 0, {10, 20}, "closed ball includes both distance-seven points");
   }

   const real_t tiny = std::numeric_limits<real_t>::denorm_min();
   const auto query = MakePoints(7, 2, {1}, {1, 0});
   const auto close = MakePoints(8, 2, {10, 20, 30}, {-tiny, 0, tiny, 0, 0, 0});
   options.kind = SupportKind::Nearest;
   auto graph = checks.Search(query, close, options, "subnormal distance perturbation");
   ExpectRow(checks, graph, 0, {20}, "a rounded subtraction is not an exact tie");
   options.kind = SupportKind::Ball;
   options.radius = 1;
   graph = checks.Search(query, close, options, "subnormal closed boundary");
   ExpectRow(checks, graph, 0, {20, 30}, "closed ball distinguishes all three sides of boundary");
   options.boundary = RadiusBoundary::Open;
   graph = checks.Search(query, close, options, "subnormal open boundary");
   ExpectRow(checks, graph, 0, {20}, "open ball admits only the strictly closer point");

   const real_t largest = std::numeric_limits<real_t>::max();
   const auto extremes = MakePoints(8, 3, {10, 20}, {largest, tiny, 0, largest, 0, 0});
   options.radius = largest;
   options.boundary = RadiusBoundary::Closed;
   graph = checks.Search(origin, extremes, options, "full exponent range");
   ExpectRow(checks, graph, 0, {20}, "a subnormal squared term changes a maximal-radius decision");
}

void CheckSupportShapes(DataChecks &checks)
{
   using Failure = SupportSearchResult::Failure;
   for (int dimension : {2, 3})
   {
      Array<std::uint64_t> ids({50, 40, 30, 20, 10, 60, 70, 80, 90, 100, 110});
      const real_t displacements[][3] =
      {
         {0, 0, 0}, {0, 1.25, 0}, {-1, -1, -1}, {0.75, 0.75, 0.75},
         {1, 0, 0}, {0, 0, 0}, {0.25, -0.25, 0.25}, {-1, 0, 0},
         {1, 0.25, 0.25}, {1, 1, 0}, {0, 0, 0}
      };
      Vector center(dimension);
      Vector coordinates(dimension * ids.Size());
      for (int component = 0; component < dimension; ++component)
      {
         center[component] = 3 + 2 * component;
         for (int source = 0; source < ids.Size(); ++source)
         {
            coordinates[dimension * source + component] =
               center[component] + displacements[source][component];
         }
      }
      coordinates[coordinates.Size() - 1] += real_t(1.25);
      auto query = std::make_shared<const PointSet>(131, dimension,
                   Array<std::uint64_t>({50}), center);
      auto sources = std::make_shared<const PointSet>(131, dimension,
                     ids, coordinates);
      SupportOptions options;
      options.kind = SupportKind::Ball;
      options.radius = 1;
      options.count = std::numeric_limits<std::uint64_t>::max();
      auto graph = checks.Search(query, sources, options, "closed ball search");
      ExpectRow(checks, graph, 0, {10, 50, 60, 70, 80},
                "ball excludes box-only interiors, faces, edges and corners");
      options.boundary = RadiusBoundary::Open;
      graph = checks.Search(query, sources, options, "open ball search");
      ExpectRow(checks, graph, 0, {50, 60, 70},
                "open ball excludes exact spherical boundary");

      options.kind = SupportKind::Box;
      graph = checks.Search(query, sources, options, "open box search");
      ExpectRow(checks, graph, 0, {20, 50, 60, 70},
                "open box contains diagonal interior but excludes boundary");
      options.boundary = RadiusBoundary::Closed;
      graph = checks.Search(query, sources, options, "closed box search");
      ExpectRow(checks, graph, 0, {10, 20, 30, 50, 60, 70, 80, 90, 100},
                "closed box includes faces, edges and corners, not exterior");

      Array<std::uint64_t> reversed_ids(ids.Size());
      Vector reversed_coordinates(coordinates.Size());
      for (int source = 0; source < ids.Size(); ++source)
      {
         const int original = ids.Size() - 1 - source;
         reversed_ids[source] = ids[original];
         for (int component = 0; component < dimension; ++component)
         {
            reversed_coordinates[dimension * source + component] =
               coordinates[dimension * original + component];
         }
      }
      auto reversed = std::make_shared<const PointSet>(131, dimension,
                      reversed_ids, reversed_coordinates);
      auto empty = std::make_shared<const PointSet>(131, dimension,
                   Array<std::uint64_t>(), Vector());
      for (SupportKind kind : {SupportKind::Ball, SupportKind::Box})
      {
         options.kind = kind;
         auto reference = checks.Search(sources, sources, options,
                                        "shape reference neighborhoods");
         for (bool reverse_queries : {false, true})
         {
            graph = checks.Search(reverse_queries ? reversed : sources,
                                  reverse_queries ? sources : reversed,
                                  options, "permuted shape neighborhoods");
            checks.Expect(reference && graph &&
                          SamePersistentRows(*reference, *graph),
                          "ball/box supports survive independent reordering");
         }
         graph = checks.Search(query, empty, options, "shape empty source");
         checks.Expect(graph && graph->NumRows() == 1 &&
                       graph->NumColumns() == 0 && graph->NumEntries() == 0,
                       "empty sources give an empty shape-support row");
         graph = checks.Search(empty, sources, options, "shape empty query");
         checks.Expect(graph && graph->NumRows() == 0 &&
                       graph->NumColumns() == sources->Size() &&
                       graph->NumEntries() == 0,
                       "empty queries retain explicit source count");
      }

      options.kind = SupportKind::Nearest;
      options.count = 4;
      graph = checks.Search(query, sources, options, "nearest after box");
      ExpectRow(checks, graph, 0, {10, 50, 60, 70},
                "nearest still ranks by Euclidean, not max-norm distance");
      options.kind = SupportKind::Box;
      options.count = 0;
      options.radius = 0;
      graph = checks.Search(query, sources, options, "zero closed box");
      ExpectRow(checks, graph, 0, {50, 60},
                "zero closed box contains all coincident identities");
      options.self = SelfPolicy::Exclude;
      graph = checks.Search(query, sources, options, "box exclude self");
      ExpectRow(checks, graph, 0, {60},
                "box self exclusion preserves coincident nonself");
      options.self = SelfPolicy::Require;
      graph = checks.Search(query, sources, options, "box require self");
      ExpectRow(checks, graph, 0, {50, 60},
                "closed box includes required self without dropping others");
      options.self = SelfPolicy::Allow;
      options.boundary = RadiusBoundary::Open;
      graph = checks.Search(query, sources, options, "zero open box");
      ExpectRow(checks, graph, 0, {}, "zero open box is empty");
      options.self = SelfPolicy::Require;
      auto missing = SupportGraph::Build(query, sources, options);
      checks.Expect(!missing.graph && missing.failure == Failure::MissingSelf &&
                    missing.query_index == 0 && missing.query == query->Key(0)
                    && missing.candidate_count == 0,
                    "open zero box reports missing required self");
      options.boundary = RadiusBoundary::Closed;
      auto independent = std::make_shared<const PointSet>(132, dimension,
                         Array<std::uint64_t>({50}), center);
      missing = SupportGraph::Build(independent, sources, options);
      checks.Expect(!missing.graph && missing.failure == Failure::MissingSelf &&
                    missing.query == independent->Key(0) &&
                    missing.candidate_count == 2,
                    "box self identity is namespaced, not geometric");
   }

   const real_t extreme = std::numeric_limits<real_t>::max() / real_t(4);
   auto query = MakePoints(133, 3, {1}, {extreme, extreme, extreme});
   auto sources = MakePoints(134, 3, {30, 20, 10},
                             {-extreme, -extreme, -extreme,
                              -extreme, extreme, extreme,
                              extreme, extreme, -extreme});
   SupportOptions options;
   options.kind = SupportKind::Box;
   options.radius = real_t(2) * extreme;
   auto graph = checks.Search(query, sources, options, "extreme closed box");
   ExpectRow(checks, graph, 0, {10, 20, 30},
             "extreme box includes diagonal corner without squaring");
   options.boundary = RadiusBoundary::Open;
   graph = checks.Search(query, sources, options, "extreme open box");
   ExpectRow(checks, graph, 0, {}, "extreme open box excludes exact boundary");
}

using NeighborValues = std::vector<std::pair<long double, std::uint64_t>>;

struct NeighborBackend
{
   const char *name;
   std::shared_ptr<const PointNeighborSearch> search;

   void Expect(DataChecks &checks, const PointSet &queries, int query_index, const SupportOptions &options,
               const NeighborValues &expected, const char *scenario,
               SupportFailure failure = SupportFailure::None, int count = 0) const
   {
      const auto result = search->Find(queries, query_index, options);
      const auto &sources = *search->Sources();
      bool match = result.failure == failure &&
                   result.candidate_count == (failure == SupportFailure::None ? int(expected.size()) : count) &&
                   result.neighbors.size() == expected.size();
      for (std::size_t slot = 0; match && slot < expected.size(); ++slot)
      {
         const auto &neighbor = result.neighbors[slot];
         match = neighbor.source_index >= 0 && neighbor.source_index < sources.Size() &&
                 sources.Ids()[neighbor.source_index] == expected[slot].second &&
                 neighbor.distance_squared == expected[slot].first;
      }
      std::ostringstream label;
      label << name << ": " << scenario
            << " (" << sources.Dimension() << "D, query " << query_index << ", kind "
            << int(options.kind) << ", k " << options.count << ", radius "
            << options.radius << ", boundary " << int(options.boundary) << ')';
      checks.Expect(match, label.str().c_str());
   }
};

class NeighborBackends
{
   using Search = PointNeighborSearch;
   std::vector<NeighborBackend> backends;
   DataChecks &checks;

public:
   NeighborBackends(DataChecks &checks, std::shared_ptr<const PointSet> sources)
      : backends{{"BruteForce", Search::Create(sources, Search::Method::BruteForce)},
                 {"KDTree", Search::Create(sources, Search::Method::KDTree)},
                 {"MortonLBVH", Search::Create(sources, Search::Method::MortonLBVH)},
                 {"grid width 0.5", Search::CreateGrid(sources, real_t(0.5))},
                 {"grid width 1", Search::CreateGrid(sources, 1)},
                 {"grid width 2.75", Search::CreateGrid(sources, real_t(2.75))}}, checks(checks)
   {
      const auto order = MortonSourceOrder::Build(sources);
      backends.push_back({"shared Morton LBVH", Search::CreateMortonLBVH(order)});
      backends.push_back({"Morton prefix grid", Search::CreateMortonGrid(order, 2)});
      for (const auto &backend : backends)
      { checks.Expect(backend.search->Sources() == sources, "reusable search retains its source point set"); }
   }

   void Expect(const PointSet &queries, int query_index, const SupportOptions &options,
               const NeighborValues &expected, const char *name,
               SupportFailure failure = SupportFailure::None, int count = 0) const
   {
      for (const auto &backend : backends)
      {
         backend.Expect(checks, queries, query_index, options, expected, name, failure, count);
      }
   }
};

void CheckNeighborLattices(DataChecks &checks)
{
   for (int dimension : {2, 3})
   {
      const int side = dimension == 2 ? 9 : 5;
      const int size = dimension == 2 ? side * side : side * side * side;
      const auto queries = dimension == 2 ?
                           MakePoints(90, 2, {1, 2, 3}, {0, 0, -3, 1, 6, -2}) :
                           MakePoints(90, 3, {1, 2, 3}, {0, 0, 0, -2, 1, 1, 0, 4, -1});
      for (bool permute : {false, true})
      {
         Array<std::uint64_t> ids(size);
         Vector coords(size * dimension);
         for (int local = 0; local < size; ++local)
         {
            int index = permute ? (17 * local + 7) % size : local;
            ids[local] = std::numeric_limits<std::uint64_t>::max() - index;
            for (int axis = 0; axis < dimension; ++axis, index /= side)
            {
               coords[local * dimension + axis] = index % side - side / 2;
            }
         }
         auto sources = std::make_shared<const PointSet>(91, dimension, ids, coords);
         NeighborBackends searches(checks, sources);
         for (int query_index = 0; query_index < queries->Size(); ++query_index)
         {
            NeighborValues all;
            std::vector<int> widths(size);
            for (int local = 0; local < size; ++local)
            {
               int squared = 0;
               for (int axis = 0; axis < dimension; ++axis)
               {
                  const int delta = int(coords[dimension * local + axis]) -
                                    int(queries->Coordinates()[dimension * query_index + axis]);
                  widths[local] = std::max(widths[local], std::abs(delta));
                  squared += delta * delta;
               }
               all.emplace_back(squared, ids[local]);
            }
            auto ranked = all;
            std::sort(ranked.begin(), ranked.end());
            SupportOptions options;
            for (int count : {13, 0, size, 1})
            {
               options.count = count;
               searches.Expect(*queries, query_index, options,
                               NeighborValues(ranked.begin(), ranked.begin() + count),
                               "integer lattice k-nearest");
            }
            for (SupportKind kind : {SupportKind::Ball, SupportKind::Box})
            {
               options.kind = kind;
               options.count = std::numeric_limits<std::uint64_t>::max();
               for (real_t radius : {std::nextafter(real_t(2), real_t(0)), real_t(2),
                                     std::nextafter(real_t(2), real_t(3))})
               {
                  options.radius = radius;
                  const long double limit = kind == SupportKind::Box ? radius :
                                            static_cast<long double>(radius) * radius;
                  for (RadiusBoundary boundary : {RadiusBoundary::Closed, RadiusBoundary::Open})
                  {
                     options.boundary = boundary;
                     NeighborValues inside;
                     for (int local = 0; local < size; ++local)
                     {
                        const auto metric = kind == SupportKind::Box ? widths[local] : all[local].first;
                        if (metric < limit || (metric == limit && boundary == RadiusBoundary::Closed))
                        {
                           inside.push_back(all[local]);
                        }
                     }
                     std::sort(inside.begin(), inside.end());
                     searches.Expect(*queries, query_index, options, inside, "integer lattice radius");
                  }
               }
            }
         }
      }
   }
}

void CheckNeighborPolicies(DataChecks &checks)
{
   const auto self = std::numeric_limits<std::uint64_t>::max();
   const auto sources = MakePoints(92, 2, {self, 1, self - 1, 3, 2, 4},
                                   {0, 0, 0, 0, 0, 1, 0, -1, 0, 0, 1, 1});
   const auto query = MakePoints(92, 2, {self}, {0, -real_t(0)});
   const auto foreign = MakePoints(93, 2, {self}, {0, 0});
   NeighborBackends searches(checks, sources);
   SupportOptions options;
   options.count = 2;
   options.self = SelfPolicy::Require;
   searches.Expect(*query, 0, options, {{0, 1}, {0, self}}, "reserve self across coincident ties");
   searches.Expect(*foreign, 0, options, {}, "missing self counts beyond k",
                   SupportFailure::MissingSelf, 6);
   options.count = std::numeric_limits<int>::max();
   searches.Expect(*foreign, 0, options, {}, "missing self precedes insufficient candidates",
                   SupportFailure::MissingSelf, 6);
   options.self = SelfPolicy::Exclude;
   searches.Expect(*query, 0, options, {}, "exclude identity before counting",
                   SupportFailure::InsufficientCandidates, 5);
   options.count = 3;
   searches.Expect(*foreign, 0, options, {{0, 1}, {0, 2}, {0, self}}, "namespace differs");
   searches.Expect(*query, 0, options, {{0, 1}, {0, 2}, {1, 3}}, "reuse after failure");
   for (SupportKind kind : {SupportKind::Ball, SupportKind::Box})
   {
      options.kind = kind;
      options.self = SelfPolicy::Require;
      options.radius = 1;
      options.boundary = RadiusBoundary::Closed;
      searches.Expect(*foreign, 0, options, {}, "missing self counts only points inside shape",
                      SupportFailure::MissingSelf, kind == SupportKind::Ball ? 5 : 6);
      options.radius = 0;
      searches.Expect(*query, 0, options, {{0, 1}, {0, 2}, {0, self}}, "closed zero radius");
      options.boundary = RadiusBoundary::Open;
      searches.Expect(*query, 0, options, {}, "open zero radius excludes required self",
                      SupportFailure::MissingSelf, 0);
   }
   NeighborBackends empty(checks, MakePoints(92, 2, {}, {}));
   options = SupportOptions{};
   empty.Expect(*query, 0, options, {}, "k=0 on empty source");
   options.count = 1;
   empty.Expect(*query, 0, options, {}, "k=1 on empty source",
                SupportFailure::InsufficientCandidates, 0);
   NeighborBackends singleton(checks, query);
   options.self = SelfPolicy::Require;
   singleton.Expect(*query, 0, options, {{0, self}}, "singleton required nearest");
   options.self = SelfPolicy::Exclude;
   singleton.Expect(*query, 0, options, {}, "singleton excluded nearest",
                    SupportFailure::InsufficientCandidates, 0);
   for (SupportKind kind : {SupportKind::Ball, SupportKind::Box})
   {
      options.kind = kind;
      options.self = SelfPolicy::Allow;
      empty.Expect(*query, 0, options, {}, "empty radius source");
      options.self = SelfPolicy::Require;
      empty.Expect(*query, 0, options, {}, "empty radius source lacks self", SupportFailure::MissingSelf, 0);
      options.boundary = RadiusBoundary::Closed;
      singleton.Expect(*query, 0, options, {{0, self}}, "closed zero radius on singleton");
      options.boundary = RadiusBoundary::Open;
      singleton.Expect(*query, 0, options, {}, "open zero radius on singleton", SupportFailure::MissingSelf, 0);
   }

   const auto query_points = MakePoints(92, 2, {self, 99}, {0, 0, 2, 2});
   using Method = PointNeighborSearch::Method;
   options.kind = SupportKind::Nearest;
   for (Method method : {Method::BruteForce, Method::KDTree, Method::MortonLBVH})
   {
      auto index = PointNeighborSearch::Create(sources, method);
      options.count = 4;
      options.self = SelfPolicy::Require;
      auto graph = SupportGraph::Build(query, *index, options);
      ExpectRow(checks, graph.graph, 0, {1, 2, 3, self}, "CSR uses ID order, not public Find order");
      graph = SupportGraph::Build(query_points, *index, options);
      checks.Expect(!graph.graph && graph.failure == SupportFailure::MissingSelf &&
                    graph.query_index == 1 && graph.query == query_points->Key(1) && graph.candidate_count == 6,
                    "reusable graph search propagates later-row count without partial CSR");
   }
}

class ReverseBatchSearch final : public PointNeighborSearch
{
public:
   explicit ReverseBatchSearch(const std::shared_ptr<const PointSet> &sources,
                               bool allow_visit = true)
      : PointNeighborSearch(sources), allow_visit(allow_visit) { }

   mutable bool visited = false;

private:
   const bool allow_visit;
   void Visit(Query &query) const override
   {
      MFEM_VERIFY(allow_visit, "Nearest capacity preflight must not visit sources.");
      visited = true;
      for (int source = Sources()->Size(); source > 0; --source)
      { query.Consider(source - 1); }
   }
};

void CheckBatchBackend(DataChecks &checks, const char *backend,
                       const PointNeighborSearch &search, const PointNeighborSearch &brute,
                       const PointSet &queries)
{
   PointNeighborWorkspace workspace;
   PointNeighborBatch result;
   SupportOptions options;
   auto run = [&](std::initializer_list<int> slots, const char *scenario)
   {
      const std::string label = std::string(backend) + ": " + scenario;
      Array<int> indices(slots);
      if (indices.Size() && Device::Allows(Backend::DEBUG_DEVICE))
      {
         indices.ReadWrite();
         checks.Expect(indices.GetMemory().DeviceIsValid() && !indices.GetMemory().HostIsValid(),
                       (label + ": device-current query indices").c_str());
      }
      if (Device::Allows(Backend::DEBUG_DEVICE))
      {
         if (result.source_indices.Size()) { result.source_indices.ReadWrite(); }
         if (result.offsets.Size()) { result.offsets.ReadWrite(); }
         if (result.Size()) { result.failures.ReadWrite(); result.candidate_counts.ReadWrite(); }
      }
      search.FindBatch(queries, indices, options, workspace, result);
      if (!checks.Expect(result.Size() == static_cast<int>(slots.size()) &&
                         result.failures.Size() == result.Size() &&
                         result.candidate_counts.Size() == result.Size(),
                         (label + ": one status and count per slot").c_str())) { return; }

      const auto *failures = result.failures.HostRead();
      const int *counts = result.candidate_counts.HostRead();
      const int *source_indices = result.source_indices.HostRead();
      const bool nearest = options.kind == SupportKind::Nearest;
      const int stride = nearest && result.source_indices.Size() ?
                         static_cast<int>(options.count) : 0;
      int slot = 0, expected_start = 0;
      for (int query_index : slots)
      {
         const auto reference = brute.Find(queries, query_index, options);
         const int size = reference.failure == SupportFailure::None ?
                          static_cast<int>(reference.neighbors.size()) : 0;
         const int start = result.NeighborOffset(slot);
         std::ostringstream slot_label;
         slot_label << label << ": slot " << slot << " (query " << query_index << ')';
         checks.Expect(failures[slot] == reference.failure && counts[slot] == reference.candidate_count,
                       (slot_label.str() + ": scalar failure and count").c_str());
         if (checks.Expect(result.NeighborCount(slot) == size && start == expected_start &&
                           start <= result.source_indices.Size() && size <= result.source_indices.Size() - start,
                           (slot_label.str() + ": neighbor list extent").c_str()) && size)
         {
            checks.Expect(std::equal(reference.neighbors.begin(), reference.neighbors.end(),
                                     source_indices + start, [](const PointNeighbor &neighbor, int source)
            { return neighbor.source_index == source; }), (slot_label.str() + ": ordered local indices").c_str());
         }
         expected_start += nearest ? stride : size;
         ++slot;
      }
      checks.Expect(result.source_indices.Size() == expected_start,
                    (label + ": flat source-index size").c_str());
   };

   options.count = brute.Sources()->Size();
   run({}, "empty nearest batch with feasible count");
   checks.Expect(result.source_indices.Capacity() < brute.Sources()->Size(),
                 "fresh empty nearest batch does not reserve space for neighbors");
   options.count = 3;
   options.self = SelfPolicy::Require;
   run({2, 0, 2}, "nearest tie with missing self in middle");
   run({0, 1, 0}, "all nearest queries fail despite feasible k");
   checks.Expect(result.source_indices.Size() == 0, "an entirely failed batch has no neighbor entries");
   run({0, 2, 0}, "only the middle nearest query succeeds");
   for (SupportKind kind : {SupportKind::Ball, SupportKind::Box})
   {
      options.kind = kind;
      options.radius = 1;
      options.boundary = RadiusBoundary::Closed;
      options.self = SelfPolicy::Require;
      const bool ball = kind == SupportKind::Ball;
      run({2, 0, 2}, ball ? "closed ball with missing self" : "closed box with missing self");
      options.self = SelfPolicy::Allow;
      run({1, 2, 0, 1, 2}, ball ? "ragged closed ball" : "ragged closed box");
      options.boundary = RadiusBoundary::Open;
      run({0, 1, 2}, ball ? "open ball with empty neighbor list" : "open box with empty neighbor list");
   }
   run({}, "empty radius batch after populated batch");

   options.kind = SupportKind::Nearest;
   options.count = brute.Sources()->Size();
   options.self = SelfPolicy::Exclude;
   run({0, 2, 0}, "fixed stride for a query with insufficient candidates");
   options.count = 0;
   run({2, 1}, "successful zero-count nearest queries");

   constexpr int oversized = 1 << 16;
   options.count = oversized;
   run({}, "empty batch with oversized nearest count");
   checks.Expect(result.source_indices.Capacity() < oversized,
                 "empty nearest batch does not reserve k output entries");
   run({0, 2}, "impossible nearest count after excluding self");
   checks.Expect(result.source_indices.Capacity() < oversized,
                 "impossible nearest batch does not reserve k output entries");
   options.count = 1;
   run({1, 2, 0}, "nearest recovers after all slots failed");
}

void CheckNeighborBatches(DataChecks &checks)
{
   const auto sources = MakePoints(96, 2, {51, 43, 90, 7, 1},
                                   {-1, 0, 1, 0, 0, 0, 0, 1, 1, 1});
   const auto queries = MakePoints(96, 2, {99, 100, 90}, {1, 0, 8, 8, 0, 0});
   using Method = PointNeighborSearch::Method;
   const auto oracle = PointNeighborSearch::Create(sources, Method::BruteForce);
   SupportOptions options;
   options.count = 3;
   options.self = SelfPolicy::Require;
   const auto tied = oracle->Find(*queries, 2, options);
   checks.Expect(tied.failure == SupportFailure::None && tied.neighbors.size() == 3 &&
                 tied.neighbors[0].source_index == 2 && tied.neighbors[1].source_index == 3 &&
                 tied.neighbors[2].source_index == 1, "batch oracle breaks cutoff tie by ID");
   const auto missing = oracle->Find(*queries, 0, options);
   checks.Expect(missing.failure == SupportFailure::MissingSelf && missing.candidate_count == 5 &&
                 missing.neighbors.empty(), "batch oracle reports missing identity despite coincidence");

   for (Method method : {Method::BruteForce, Method::KDTree})
   {
      const auto search = PointNeighborSearch::Create(sources, method);
      CheckBatchBackend(checks, method == Method::BruteForce ? "brute batch" : "KD-tree batch",
                        *search, *oracle, *queries);
   }
   CheckBatchBackend(checks, "Morton LBVH batch", *PointNeighborSearch::Create(sources, Method::MortonLBVH), *oracle, *queries);
   CheckBatchBackend(checks, "grid batch", *PointNeighborSearch::CreateGrid(sources, 1), *oracle, *queries);
   ReverseBatchSearch custom(sources);
   CheckBatchBackend(checks, "custom batch", custom, *oracle, *queries);
   checks.Expect(custom.visited, "injected batch search invokes its custom Visit");

   PointNeighborBatch first, second;
   {
      PointNeighborWorkspace scratch;
      oracle->FindBatch(*queries, Array<int>({2}), options, scratch, first);
      options.kind = SupportKind::Ball;
      options.self = SelfPolicy::Allow;
      options.radius = 100;
      oracle->FindBatch(*queries, Array<int>({1, 0, 2, 1}), options, scratch, second);
   }
   checks.Expect(first.Size() == 1 && first.NeighborCount(0) == 3 && first.source_indices.HostRead()[2] == 1 &&
                 second.Size() == 4 && second.NeighborCount(3) == sources->Size(),
                 "separate batch results survive scratch growth and destruction");
}

void CheckTiledNearest(DataChecks &checks)
{
   constexpr int count = 257, dim = 3;
   constexpr std::uint64_t base = (std::uint64_t(1) << 53) + 1;
   Array<std::uint64_t> ids(count);
   Vector coordinates(dim*count);
   for (int local = 0; local < count; ++local)
   {
      const int position = (37*local) % count;
      ids[local] = base + count - position;
      coordinates[dim*local] = position;
      coordinates[dim*local+1] = 3;
      coordinates[dim*local+2] = real_t(0.5)*position - 2;
   }
   const auto sources = std::make_shared<const PointSet>(123, dim, ids, coordinates);
   const auto queries = MakePoints(124, dim, {11, 22, 33, 44, 55},
                                   {90.25, 2, 7, std::numeric_limits<real_t>::max(), -1, 5,
                                    218.125, 6, 1, 90.5, 8, 43.25, -std::numeric_limits<real_t>::max(), 1, 0});
   const auto *source_ids = sources->Ids(), *query_ids = queries->Ids();
   const auto *source_coords = sources->Coordinates(), *query_coords = queries->Coordinates();
   using Search = PointNeighborSearch;
   const auto oracle = Search::Create(sources, Search::Method::BruteForce);
   checks.Expect(Search::Create(sources)->GetBackend() == Search::Backend::Host &&
                 oracle->GetBackend() == Search::Backend::Host, "nearest search remains host by default");
   const auto tiled = MakeTiledTestSearch(sources);
   if (!tiled) { return; }
   checks.Expect(tiled->Sources() == sources && tiled->GetBackend() ==
                 (Device::Allows(Backend::DEBUG_DEVICE) ? Search::Backend::Debug : Search::Backend::Device),
                 "explicit nearest search retains the snapshot and selected backend");
   auto expected_builds = detail::host_search_builds;
   checks.Expect(sources->DeviceIds() && queries->DeviceIds() &&
                 source_ids[1] == base + count - 37 && query_ids[2] == 33,
                 "uploading ID mirrors leaves previously borrowed host IDs readable");
   expected_builds.mirror_packs += 2;
   expected_builds.mirror_uploads += 2;
   checks.Expect(detail::host_search_builds == expected_builds, "each cold ID mirror packs and becomes device-valid once");

   PointNeighborWorkspace workspace, oracle_workspace;
   PointNeighborBatch result, expected;
   const auto run = [&](const PointQueryView &view, const PointSet &keyed,
                        std::initializer_list<int> slots, int width, int expected_replays, const char *scenario)
   {
      Array<int> indices(slots);
      if (indices.Size()) { indices.ReadWrite(); }
      SupportOptions options;
      options.count = width;
      tiled->FindBatch(view, indices, options, workspace, result);
      std::ostringstream context;
      context << "tiled " << scenario << ", k=" << width << ": ";
      const std::string label = context.str();
      checks.Expect(source_coords[3] == 37 && source_ids[1] == base + count - 37 &&
                    query_coords[6] == 218.125 && query_ids[2] == 33,
                    (label + "pre-upload host pointers remain readable").c_str());
      if (expected_replays >= 0)
      {
         std::ostringstream diagnostic;
         diagnostic << label << "expected " << expected_replays << " replay slots, got " << workspace.LastReplayCount();
         checks.Expect(workspace.LastReplayCount() == expected_replays, diagnostic.str().c_str());
      }
      const auto stats = detail::TiledReplayStats::Get(workspace);
      const int compact = width <= 80 ? workspace.LastReplayCount() : 0;
      checks.Expect(stats.pages == (compact != 0) && stats.coordinate_scalars == std::uint64_t(compact)*dim &&
                    stats.corrected_indices == std::uint64_t(compact)*width && (stats.peak_page_bytes != 0) == (compact != 0),
                    (label + "only compact replay stages centers and corrected lists").c_str());
      if (slots.size() && width > 0 && width <= 80)
      {
         const auto on_device = [](const auto &array)
         { return array.GetMemory().DeviceIsValid() && !array.GetMemory().HostIsValid(); };
         checks.Expect(on_device(result.source_indices) && on_device(result.failures) && on_device(result.candidate_counts),
                       (label + "ranked indices and diagnostics are device-current before oracle comparison").c_str());
      }
      oracle->FindBatch(keyed, Array<int>(slots), options, oracle_workspace, expected);
      checks.Expect(SameBatch(result, expected), (label + "fixed-stride rows, counts and failures match host oracle").c_str());
   };

   const PointQueryView keyed(*queries);
   run(keyed, *queries, {2, 0, 2}, 1, 0, "ordinary slots");
   expected_builds.mirror_packs += 2;
   expected_builds.mirror_uploads += 2;
   checks.Expect(detail::host_search_builds == expected_builds, "first tiled batch prepares only the two coordinate mirrors");
   for (int width : {1, 7, 40, 80})
   { run(keyed, *queries, {2, 1, 2, 4, 0, 1}, width, 3, "mixed ordinary and overflow slots"); }
   run(keyed, *queries, {3, 3}, 7, -1, "exact ties across the cutoff");
   run(keyed, *queries, {1, 1}, 40, 2, "all overflow slots");
   run(keyed, *queries, {0, 2}, 81, 2, "feasible k beyond the tiled maximum");
   run(keyed, *queries, {2, 1}, std::numeric_limits<int>::max(), -1, "impossible k");
   run(keyed, *queries, {0, 1}, 0, -1, "zero k");
   run(keyed, *queries, {}, 40, -1, "empty batch");
   run(PointQueryView(*sources), *sources, {256, 0, 113, 0}, 1, -1, "identical source and query snapshot");

   DenseMatrix matrix(dim, queries->Size());
   std::copy_n(query_coords, matrix.TotalSize(), matrix.HostWrite());
   matrix.ReadWrite();
   run(PointQueryView(matrix), *queries, {1, 2, 0, 1}, 40, 2, "device-current matrix columns");
   for (const auto ordering : {Ordering::byNODES, Ordering::byVDIM})
   {
      Vector packed(dim*queries->Size());
      for (int query = 0; query < queries->Size(); ++query)
      {
         for (int axis = 0; axis < dim; ++axis)
         {
            packed[ordering == Ordering::byNODES ? axis*queries->Size()+query : dim*query+axis] =
               query_coords[dim*query+axis];
         }
      }
      packed.ReadWrite();
      run(PointQueryView(packed, dim, ordering), *queries, {2, 1, 2, 0}, 80, 1,
          ordering == Ordering::byNODES ? "device-current byNODES" : "device-current byVDIM");
   }
   sources->DeviceIds();
   queries->DeviceIds();
   checks.Expect(detail::host_search_builds == expected_builds, "warm ordinary, replay and fallback batches reuse coordinates and IDs");
}

void CheckTiledExactCutoff(DataChecks &checks)
{
   const auto origin = MakePoints(121, 2, {11}, {0, 0});
   const real_t tiny = std::numeric_limits<real_t>::denorm_min();
   const std::uint64_t base = (std::uint64_t(1) << 53);
   const Array<int> indices({0});
   for (bool underflow : {false, true})
   {
      const real_t radius = underflow ? tiny : 1;
      const auto sources = MakePoints(122, 2, {base, base+2, base+1},
                                      {radius, tiny, radius, 0, -radius, 0});
      const auto tiled = MakeTiledTestSearch(sources);
      if (!tiled) { return; }
      PointNeighborWorkspace workspace;
      PointNeighborBatch result;
      const int exact[] = {2, 1, 0};
      for (int width : {1, 2, 3})
      {
         SupportOptions options;
         options.count = width;
         tiled->FindBatch(*origin, indices, options, workspace, result);
         checks.Expect(result.Size() == 1 && result.stride == width && result.NeighborCount(0) == width &&
                       result.source_indices.Size() == width &&
                       std::equal(exact, exact+width, result.source_indices.HostRead()),
                       underflow ? "tiled underflow: recover omitted winner and order exact ties by ID" :
                       "tiled swallowed squared term: closest pair outranks the smaller ID");
      }
      SupportOptions too_many;
      too_many.count = 4;
      tiled->FindBatch(*origin, indices, too_many, workspace, result);
      checks.Expect(result.Size() == 1 && result.stride == 0 && result.offsets.Size() == 0 &&
                    result.source_indices.Size() == 0 && result.failures.HostRead()[0] == SupportFailure::InsufficientCandidates &&
                    result.candidate_counts.Size() == 1 && result.candidate_counts.HostRead()[0] == 3,
                    "infeasible k in the tiled range reports the available count, without a partial list");
   }
}

void CheckTiledReplayScatter(DataChecks &checks)
{
   const auto sources = MakePoints(125, 2, {31, 21, 11}, {-1, 0, 1, 0, 3, 0});
   const auto tiled = MakeTiledTestSearch(sources);
   if (!tiled) { return; }
   const auto queries = MakePoints(126, 2, {4, 6, 8}, {0, 0, 2, 0, -0.75, 0});
   const auto oracle = PointNeighborSearch::Create(sources, PointNeighborSearch::Method::BruteForce);
   constexpr int slots = 1061, width = 2, page_limit = 1024;
   Array<int> indices(slots);
   PointNeighborBatch batch, expected;
   PointNeighborWorkspace workspace, oracle_workspace;
   SupportOptions options;
   options.count = width;
   for (int marked : {slots, page_limit + 1, 1, 0})
   {
      int *order = indices.HostWrite();
      for (int slot = 0; slot < slots; ++slot)
      { order[slot] = (37*slot + 13) % slots < marked ? slot % 2 : 2; }
      indices.ReadWrite();
      tiled->FindBatch(*queries, indices, options, workspace, batch);
      const auto stats = detail::TiledReplayStats::Get(workspace);
      const std::uint64_t page_row = 2*sizeof(real_t) + (width+2)*sizeof(int) + sizeof(SupportFailure);
      checks.Expect(workspace.LastReplayCount() == marked && stats.pages == (marked + page_limit-1)/page_limit &&
                    stats.coordinate_scalars == std::uint64_t(marked)*2 && stats.corrected_indices == std::uint64_t(marked)*width,
                    "compact replay counts both pages and stages only marked rows, including the short final page");
      checks.Expect(stats.selection_bytes == (slots+2)*sizeof(int) && stats.candidate_bytes > 0 &&
                    stats.peak_page_bytes == std::min(marked, page_limit)*page_row,
                    "replay capacity separates batch selection, at most one page, and retained host candidates");
      checks.Expect(batch.source_indices.GetMemory().DeviceIsValid() && !batch.source_indices.GetMemory().HostIsValid(),
                    "scattered neighbor lists remain device-current");
      oracle->FindBatch(*queries, indices, options, oracle_workspace, expected);
      checks.Expect(SameBatch(batch, expected), "all scattered rows, ordering, counts and failures match host brute force");
   }
}

std::uint64_t OutputCapacityBytes(const PointNeighborBatch &batch)
{
   return batch.source_indices.MemoryUsage() + batch.offsets.MemoryUsage() +
          batch.candidate_counts.MemoryUsage() + batch.failures.MemoryUsage();
}

void MakeBatchDeviceCurrent(PointNeighborBatch &batch)
{
   if (!Device::Allows(Backend::DEBUG_DEVICE)) { return; }
   if (batch.source_indices.Size()) { batch.source_indices.ReadWrite(); }
   if (batch.offsets.Size()) { batch.offsets.ReadWrite(); }
   if (batch.Size()) { batch.failures.ReadWrite(); batch.candidate_counts.ReadWrite(); }
}

PointNeighborBatch UnboundedSlice(const PointNeighborSearch &oracle, const PointQueryView &queries,
                                 const Array<int> &indices, const SupportOptions &options, int first, int end)
{
   Array<int> slice(end - first);
   if (slice.Size()) { std::copy_n(indices.HostRead() + first, slice.Size(), slice.HostWrite()); }
   PointNeighborWorkspace workspace;
   PointNeighborBatch batch;
   oracle.FindBatch(queries, slice, options, workspace, batch);
   return batch;
}

void CheckBoundedPull(DataChecks &checks, const PointNeighborSearch &search, const PointNeighborSearch &oracle,
                      const PointQueryView &queries, Array<int> &indices, const SupportOptions &options)
{
   const bool nearest = options.kind == SupportKind::Nearest;
   const auto width = nearest ? options.count : std::uint64_t(search.Sources()->Size());
   PointNeighborLimits limits;
   limits.output_bytes = 2 * (sizeof(SupportFailure) + sizeof(int) + width * sizeof(int)) +
                         (nearest ? 0 : 3 * sizeof(int));
   PointNeighborWorkspace workspace;
   PointNeighborBatch batch;
   for (int first = 0; first < indices.Size(); )
   {
      const int end = std::min(first + 2, indices.Size());
      const auto expected = UnboundedSlice(oracle, queries, indices, options, first, end);
      if (Device::Allows(Backend::DEBUG_DEVICE)) { indices.ReadWrite(); }
      MakeBatchDeviceCurrent(batch);
      const auto status = search.FindBatchBounded(queries, indices, options, limits, workspace, batch,
                                                  first, PointBatchMode::Prefix);
      if (!checks.Expect(status.Ok() && status.next_slot == end, "pull longest complete two-slot prefix")) { return; }
      checks.Expect(status.output_bytes >= OutputCapacityBytes(batch) && status.output_bytes <= limits.output_bytes &&
                    SameBatch(batch, expected), "pulled slice preserves unbounded layout, diagnostics and local indices");
      first = status.next_slot;
   }
   const auto done = search.FindBatchBounded(queries, indices, options, limits, workspace, batch,
                                             indices.Size(), PointBatchMode::Prefix);
   checks.Expect(done.Ok() && done.next_slot == indices.Size() &&
                 SameBatch(batch, UnboundedSlice(oracle, queries, indices, options, indices.Size(), indices.Size())),
                 "pull at end publishes an empty batch at the absolute cursor");
}

void CheckOversizedNeighborList(DataChecks &checks, const PointNeighborSearch &search, const PointNeighborSearch &oracle,
                       const PointQueryView &queries, PointBatchCapacity resource)
{
   SupportOptions ball;
   ball.kind = SupportKind::Ball;
   ball.radius = 2;
   Array<int> indices({2, 3, 1, 2, 1, 3});
   PointNeighborBatch batch;
   PointNeighborWorkspace workspace;
   const Array<int> seed({1, 3});
   const auto seed_batch = UnboundedSlice(oracle, queries, seed, ball, 0, seed.Size());
   const auto seed_status = search.FindBatchBounded(queries, seed, ball, {}, workspace, batch);
   if (!checks.Expect(seed_status.Ok() && SameBatch(batch, seed_batch) && batch.NeighborCount(0) == 0 && batch.NeighborCount(1) == 1 &&
                      seed_status.scratch_bytes > 0, "seed bounded result with an empty neighbor list and a singleton")) { return; }
   PointNeighborLimits limits;
   const bool scratch = resource == PointBatchCapacity::ScratchLimit;
   if (scratch) { limits.scratch_bytes = seed_status.scratch_bytes; }
   else { limits.output_bytes = seed_status.output_bytes; }
   auto rejected = [&](const PointBatchStatus &status)
   {
      return !status.Ok() && status.capacity == resource && status.next_slot == 3 &&
             (scratch ? status.scratch_bytes > limits.scratch_bytes : status.output_bytes > limits.output_bytes);
   };

   if (Device::Allows(Backend::DEBUG_DEVICE)) { indices.ReadWrite(); }
   MakeBatchDeviceCurrent(batch);
   const auto all = search.FindBatchBounded(queries, indices, ball, limits, workspace, batch, 1);
   checks.Expect(rejected(all) && SameBatch(batch, seed_batch), "late All rejection preserves previous result and names absolute slot");
   const auto prefix = search.FindBatchBounded(queries, indices, ball, limits, workspace, batch, 1, PointBatchMode::Prefix);
   const auto before_dense = UnboundedSlice(oracle, queries, indices, ball, 1, 3);
   if (!checks.Expect(prefix.Ok() && prefix.next_slot == 3 && prefix.scratch_bytes <= limits.scratch_bytes &&
                      prefix.output_bytes <= limits.output_bytes && SameBatch(batch, before_dense),
                      "Prefix stops before the oversized neighbor list without dropping a fitting list")) { return; }
   const auto blocked = search.FindBatchBounded(queries, indices, ball, limits, workspace, batch,
                                                prefix.next_slot, PointBatchMode::Prefix);
   checks.Expect(rejected(blocked) && SameBatch(batch, before_dense), "single oversized neighbor list rejects without truncation, skipping or publication");
   const auto retry = search.FindBatchBounded(queries, indices, ball, {}, workspace, batch, prefix.next_slot);
   checks.Expect(retry.Ok() && retry.next_slot == indices.Size() &&
                 SameBatch(batch, UnboundedSlice(oracle, queries, indices, ball, 3, indices.Size())),
                 "relaxing the limit resumes at the same query slot in the same buffers");
}

void CheckRetainedBatchCapacity(DataChecks &checks, const PointNeighborSearch &search, const PointQueryView &queries)
{
   PointNeighborWorkspace workspace;
   PointNeighborBatch batch;
   const Array<int> indices({2, 0, 2});
   SupportOptions all_hit;
   all_hit.kind = SupportKind::Box;
   all_hit.radius = 16;
   search.FindBatch(queries, indices, all_hit, workspace, batch);
   const SupportOptions zero_count;
   const auto warm = search.FindBatchBounded(queries, indices, zero_count, {}, workspace, batch, 2);
   const auto retained = OutputCapacityBytes(batch);
   if (!checks.Expect(warm.Ok() && batch.Size() == 1 && batch.source_indices.Size() == 0 && batch.source_indices.Capacity() > 0 &&
                      warm.output_bytes == retained && warm.scratch_bytes > 0,
                      "zero-count nearest charges capacity retained from unbounded all-hit search")) { return; }
   const PointNeighborBatch saved(batch);
   for (bool scratch : {true, false})
   {
      PointNeighborLimits limits;
      if (scratch) { limits.scratch_bytes = warm.scratch_bytes - 1; }
      else { limits.output_bytes = retained - 1; }
      const auto status = search.FindBatchBounded(queries, indices, zero_count, limits, workspace, batch, 2);
      checks.Expect(!status.Ok() && status.capacity == (scratch ? PointBatchCapacity::ScratchLimit : PointBatchCapacity::OutputLimit) &&
                    status.next_slot == 2 && status.scratch_bytes == warm.scratch_bytes && status.output_bytes == retained &&
                    SameBatch(batch, saved), "a limit one byte below retained host buffer capacity rejects the batch at the initial cursor");
   }
   PointNeighborLimits exact{warm.scratch_bytes, retained};
   const auto status = search.FindBatchBounded(queries, indices, zero_count, exact, workspace, batch, 2);
   checks.Expect(status.Ok() && status.next_slot == indices.Size() && SameBatch(batch, saved), "exact retained budgets permit reuse");
}

void CheckBoundedNeighborBatches(DataChecks &checks)
{
   const auto sources = MakePoints(97, 2, {51, 43, 90, 7, 1, 33, 13, 22},
                                   {-1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, -1, -1, -1, 1, -1});
   const auto points = MakePoints(97, 2, {99, 100, 90, 101}, {1, 0, 8, 8, 0, 0, 3, 0});
   const PointQueryView queries(*points);
   const auto order = PointSourceOrder::Build(sources, 0);
   const int *permutation = order->SourceIndices();
   const auto search = PointNeighborSearch::CreateOrdered(sources, order, 0);
   const auto oracle = PointNeighborSearch::Create(sources, PointNeighborSearch::Method::BruteForce);
   const auto tree = PointNeighborSearch::Create(sources, PointNeighborSearch::Method::KDTree);
   const auto morton = PointNeighborSearch::Create(sources, PointNeighborSearch::Method::MortonLBVH);
   const auto grid = PointNeighborSearch::CreateGrid(sources, real_t(0.75));
   Array<int> indices({0, 2, 1, 2, 3, 2, 0});
   SupportOptions options;
   PointNeighborWorkspace workspace;
   PointNeighborBatch batch;
   auto compare = [&](const Array<int> &slots, const PointNeighborLimits &limits, const char *name)
   {
      const auto expected = UnboundedSlice(*oracle, queries, slots, options, 0, slots.Size());
      for (const auto &index : {search, grid, morton})
      {
         const auto status = index->FindBatchBounded(queries, slots, options, limits, workspace, batch);
         checks.Expect(status.Ok() && status.capacity == PointBatchCapacity::Fits && status.next_slot == slots.Size() &&
                       status.scratch_bytes <= limits.scratch_bytes && status.output_bytes <= limits.output_bytes &&
                       status.output_bytes >= OutputCapacityBytes(batch) && SameBatch(batch, expected),
                       (std::string(index == morton ? "Morton LBVH: " : index == grid ? "grid: " : "ordered: ") + name).c_str());
      }
   };
   compare({}, {0, 0}, "empty nearest fits zero scratch and output");
   options.kind = SupportKind::Ball;
   compare({}, {0, sizeof(int)}, "empty ragged result fits exactly one offset");
   options.radius = 16;
   options.self = SelfPolicy::Require;
   compare(Array<int>({0, 3, 0}), {0, PointNeighborLimits{}.output_bytes}, "all-hit missing-self diagnostics need no candidate scratch");
   checks.Expect(batch.Size() == 3 && batch.candidate_counts.Size() == 3 &&
                 batch.failures.HostRead()[0] == SupportFailure::MissingSelf && batch.NeighborCount(0) == 0 &&
                 batch.candidate_counts.HostRead()[0] == sources->Size() && batch.source_indices.Size() == 0,
                 "zero-scratch ragged failure counts every hit but publishes no neighbors");
   options.kind = SupportKind::Nearest;
   options.count = 3;
   compare(indices, {}, "bounded mixed nearest failures and ties match unbounded");
   for (const auto &index : {search, grid, morton})
   { CheckBoundedPull(checks, *index, *oracle, queries, indices, options); }
   options.self = SelfPolicy::Exclude;
   options.count = sources->Size();
   compare(indices, {}, "bounded queries with insufficient candidates preserve fixed-stride padding");
   for (SupportKind kind : {SupportKind::Ball, SupportKind::Box})
   {
      options.kind = kind;
      options.self = SelfPolicy::Require;
      options.radius = 1;
      for (RadiusBoundary boundary : {RadiusBoundary::Open, RadiusBoundary::Closed})
      {
         options.boundary = boundary;
         compare(indices, {}, "bounded ragged bounds, ties and missing-self diagnostics match unbounded");
         SupportOptions radius = options;
         radius.self = SelfPolicy::Allow;
         const Array<int> tree_slots({0, 3, 2});
         PointNeighborLimits limits;
         limits.output_bytes = 128;
         PointNeighborWorkspace tree_workspace;
         PointNeighborBatch pruned;
         const auto status = tree->FindBatchBounded(queries, tree_slots, radius, limits, tree_workspace, pruned);
         const bool closed = boundary == RadiusBoundary::Closed;
         const int on_split = closed ? (kind == SupportKind::Ball ? 4 : 6) : 1;
         checks.Expect(status.Ok() && status.next_slot == tree_slots.Size() && status.output_bytes <= limits.output_bytes &&
                       SameBatch(pruned, UnboundedSlice(*oracle, queries, tree_slots, radius, 0, tree_slots.Size())) &&
                       pruned.NeighborCount(0) == on_split && pruned.NeighborCount(1) == 0,
                       "bounded KD-tree pruning respects open versus closed ball and box split planes");
      }
      options.self = SelfPolicy::Allow;
      options.radius = 16;
      for (const auto &index : {search, grid, morton})
      { CheckBoundedPull(checks, *index, *oracle, queries, indices, options); }
   }
   for (PointBatchCapacity resource : {PointBatchCapacity::ScratchLimit, PointBatchCapacity::OutputLimit})
   {
      for (const auto &index : {search, grid, morton})
      { CheckOversizedNeighborList(checks, *index, *oracle, queries, resource); }
   }
   CheckRetainedBatchCapacity(checks, *search, queries);
   CheckRetainedBatchCapacity(checks, *morton, queries);
   checks.Expect(search->SourceOrder() == order && search->SourceOrder()->SourceIndices() == permutation,
                 "bounded calls and retries reuse one prepared source order");
}

void CheckBoundedIndexLimit(DataChecks &checks)
{
   constexpr int width = 46341;
   Array<std::uint64_t> ids(width);
   Vector coordinates(2 * width);
   coordinates = 0.0;
   for (int source = 0; source < width; ++source) { ids[source] = source; coordinates[2 * source] = source; }
   const auto sources = std::make_shared<const PointSet>(98, 2, ids, coordinates);
   const ReverseBatchSearch search(sources, false);
   Array<int> indices(width);
   indices = 0;
   SupportOptions nearest;
   nearest.count = width;
   PointNeighborWorkspace workspace;
   PointNeighborBatch batch;
   const auto status = search.FindBatchBounded(PointQueryView(*sources), indices, nearest, {}, workspace, batch);
   checks.Expect(!status.Ok() && status.capacity == PointBatchCapacity::IndexLimit &&
                 status.next_slot == std::numeric_limits<int>::max() / width &&
                 status.output_bytes >= std::uint64_t(width) * width * sizeof(int) && !search.visited &&
                 SameBatch(batch, PointNeighborBatch{}) && OutputCapacityBytes(batch) == 0,
                 "true fixed-stride int overflow rejects before traversal or output allocation");
}

void CheckNeighborSplitPlanes(DataChecks &checks)
{
   const real_t tiny = std::numeric_limits<real_t>::denorm_min();
   const real_t largest = std::numeric_limits<real_t>::max();
   for (int direction : {-1, 1})
   {
      Array<std::uint64_t> ids(64);
      Vector coords(2 * ids.Size());
      for (int local = 0; local < ids.Size(); ++local)
      {
         const int id = (29 * local + 7) % ids.Size();
         ids[local] = id;
         coords[2 * local] = id == 63 ? largest : direction * (id % 3 - 1) * tiny;
         coords[2 * local + 1] = id == 63 ? largest : 0;
      }
      NeighborBackends searches(checks, std::make_shared<const PointSet>(94, 2, ids, coords));
      const auto query = MakePoints(95, 2, {1}, {real_t(direction), 0});
      NeighborValues ranked;
      for (int residue : {2, 1, 0})
      {
         for (int id = residue; id < 63; id += 3) { ranked.emplace_back(1, id); }
      }
      SupportOptions options;
      for (int count : {1, 17, 22, 63})
      {
         options.count = count;
         searches.Expect(*query, 0, options, NeighborValues(ranked.begin(), ranked.begin() + count),
                         "equal split planes and rounded-distance ties");
      }
      options.radius = 1;
      for (SupportKind kind : {SupportKind::Ball, SupportKind::Box})
      {
         options.kind = kind;
         for (RadiusBoundary boundary : {RadiusBoundary::Open, RadiusBoundary::Closed})
         {
            options.boundary = boundary;
            const int count = boundary == RadiusBoundary::Open ? 21 : 42;
            searches.Expect(*query, 0, options, NeighborValues(ranked.begin(), ranked.begin() + count),
                            "exact membership at three adjacent split planes");
         }
      }
   }

   const auto origin = MakePoints(95, 3, {1}, {0, 0, 0});
   NeighborBackends extremes(checks, MakePoints(94, 3, {7, 1, 3, 9},
                             {largest, 0, 0, largest, tiny, 0, -largest, 0, 0, 0, 0, tiny}));
   const long double large_squared = static_cast<long double>(largest) * largest;
   const long double tiny_squared = static_cast<long double>(tiny) * tiny;
   const NeighborValues closed = {{tiny_squared, 9}, {large_squared, 3}, {large_squared, 7}};
   SupportOptions options;
   options.count = 3;
   extremes.Expect(*origin, 0, options, closed, "tiny orthogonal term changes k-nearest cutoff");
   options.kind = SupportKind::Ball;
   options.radius = largest;
   extremes.Expect(*origin, 0, options, closed, "tiny orthogonal term outside largest ball");
   options.boundary = RadiusBoundary::Open;
   extremes.Expect(*origin, 0, options, {{tiny_squared, 9}}, "open largest ball");

   const real_t offset = std::ldexp(real_t(1), -80);
   const auto centers = MakePoints(95, 2, {1, 2}, {-offset, 0, offset, 0});
   NeighborBackends face(checks, MakePoints(94, 2, {9, 7, 3}, {-2, 0, 1, 2, 1, 0}));
   options.kind = SupportKind::Box;
   options.radius = 1;
   options.boundary = RadiusBoundary::Closed;
   face.Expect(*centers, 0, options, {}, "closed unit box excludes (1,0) from center (-2^-80,0)");
   options.boundary = RadiusBoundary::Open;
   const long double inside_width = 1.0L - offset;
   face.Expect(*centers, 1, options, {{inside_width * inside_width, 3}},
               "open unit box reaches (1,0) across split from center (+2^-80,0)");

   if (std::numeric_limits<real_t>::digits >= 32)
   {
      const real_t factor = (1 << 26) + 7;
      const real_t axial = 5 * factor;
      const long double squared = static_cast<long double>(axial) * axial;
      const auto center = MakePoints(95, 2, {1}, {0, 0});
      NeighborBackends split(checks, MakePoints(94, 2, {90, 2, 1},
                             {3 * factor, 4 * factor, axial, axial, axial, 0}));
      options = SupportOptions{};
      options.count = 1;
      split.Expect(*center, 0, options, {{squared, 1}},
                   "far axial ID wins exact 3-4-5 tie despite larger estimated plane bound");
   }

   const auto corner = MakePoints(95, 2, {1}, {largest, 0});
   NeighborBackends wide(checks, MakePoints(94, 2, {10, 20, 30, 40},
                          {largest, 0, 0, 0, -largest, 0, largest, 0}));
   options.kind = SupportKind::Box;
   options.radius = 1;
   if (std::isfinite(static_cast<long double>(largest) + largest))
   {
      wide.Expect(*corner, 0, options, {{0, 10}, {0, 40}}, "opposite extreme outside box");
   }
   else
   {
      wide.Expect(*corner, 0, options, {}, "box overflow preserves source-order partial count",
                  SupportFailure::NonFiniteDistance, 1);
   }
}

void CheckSharedMortonOrder(DataChecks &checks)
{
   using Search = PointNeighborSearch;
   constexpr std::uint64_t base = std::uint64_t(1) << 60;
   const real_t tiny = std::ldexp(real_t(1), -24);
   const auto reference = MakePoints(144, 3,
                                     {base+80,base+50,base+30,base+25,base+60,base+70,base+20,base+40,base+90,base+100},
                                     {1,1,7, 0.5,0.5,7, 0,0,7, tiny,0,7, 0,1,7, 1,0,7, 0,0,7, 0.25,0.25,7,
                                      0.75,0.25,7, 0.25,0.75,7});
   const auto queries = MakePoints(144, 3, {base+30,base+50,base+1,base+2},
                                   {0,0,7, 0.5,0.5,7, 0.5,0,7, -8,9,2});
   const auto brute = Search::Create(reference, Search::Method::BruteForce);
   const Array<int> slots({2,0,1,2,3});
   const PointQueryView view(*queries);
   const auto verify = [&](const Search &index)
   {
      PointNeighborWorkspace workspace;
      PointNeighborBatch batch;
      for (auto kind : {SupportKind::Nearest, SupportKind::Ball, SupportKind::Box})
      {
         for (auto self : {SelfPolicy::Allow, SelfPolicy::Exclude, SelfPolicy::Require})
         {
            for (auto boundary : {RadiusBoundary::Open, RadiusBoundary::Closed})
            {
               SupportOptions options;
               options.kind = kind; options.count = 4; options.radius = 0.5;
               options.self = self; options.boundary = boundary;
               const auto expected = UnboundedSlice(*brute, view, slots, options, 0, slots.Size());
               index.FindBatch(view, slots, options, workspace, batch);
               checks.Expect(SameBatch(batch, expected), "shared Morton rows, local numbering, counts and failures match brute force");
               const auto status = index.FindBatchBounded(view, slots, options, {}, workspace, batch);
               checks.Expect(status.Ok() && SameBatch(batch, expected), "bounded shared Morton batch matches brute force");
            }
         }
      }
   };
   for (bool keep_grid : {false, true})
   {
      auto sources = std::make_shared<const PointSet>(*reference);
      auto expected_builds = detail::host_search_builds;
      auto order = MortonSourceOrder::Build(sources);
      auto tree = Search::CreateMortonLBVH(order);
      auto grid = Search::CreateMortonGrid(order, 1);
      ++expected_builds.key_builds;
      ++expected_builds.spatial_orders;
      expected_builds.searches += 2;
      checks.Expect(detail::host_search_builds == expected_builds, "one key generation and one spatial sort build both Morton views");
      const int permutation[] = {6,3,2,7,5,8,4,9,1,0};
      checks.Expect(order->Size() == 10 && std::equal(permutation, permutation+10, order->SourceIndices()) &&
                    std::is_sorted(order->Keys(), order->Keys()+10) && order->Keys()[0] == order->Keys()[2] &&
                    order->HostIndexBytes() >= 10*(sizeof(std::uint64_t) + sizeof(int)),
                    "shared order interleaves axes and breaks equal keys by full persistent ID");
      {
         const auto root = Search::CreateMortonGrid(order, 0);
         const auto finest = Search::CreateMortonGrid(order, MortonSourceOrder::AxisBits);
         checks.Expect(tree->Sources() == sources && grid->Sources() == sources && grid->OccupiedCellCount() == 4 &&
                       root->OccupiedCellCount() == 1 && finest->OccupiedCellCount() == 8,
                       "occupied prefix runs at root, coarse and full depths use the same snapshot");
         const Array<int> exact_node({1});
         SupportOptions nearest;
         nearest.count = 1;
         const auto expected = UnboundedSlice(*brute, view, exact_node, nearest, 0, 1);
         PointNeighborWorkspace workspace;
         PointNeighborBatch batch;
         root->FindBatch(view, exact_node, nearest, workspace, batch);
         checks.Expect(SameBatch(batch, expected) && workspace.LastGridCandidateVisits() == std::uint64_t(order->Size()),
                       "root Morton cell visits the entire source range");
         finest->FindBatch(view, exact_node, nearest, workspace, batch);
         checks.Expect(SameBatch(batch, expected) && workspace.LastGridCandidateVisits() == 1,
                       "fine Morton cells prune all other sources for an isolated exact node");
      }
      const auto standalone = Search::Create(reference, Search::Method::MortonLBVH);
      checks.Expect(standalone->HostIndexBytes() >= tree->HostIndexBytes() + order->Size()*sizeof(int),
                    "shared tree owns nodes but not a second permutation");
      const std::vector<std::uint64_t> coincident{base+20,base+30};
      checks.Expect(tree->CoincidentSourceIds() == coincident && grid->CoincidentSourceIds() == coincident,
                    "a Morton key collision is not a physical coincidence");
      const std::weak_ptr<const MortonSourceOrder> retained = order;
      sources.reset();
      order.reset();
      const auto warm = detail::host_search_builds;
      verify(*tree);
      verify(*grid);
      (keep_grid ? tree : grid).reset();
      checks.Expect(!retained.expired(), "either surviving view keeps the shared order alive");
      verify(keep_grid ? *grid : *tree);
      checks.Expect(detail::host_search_builds == warm, "queries and releasing a sibling do not rebuild Morton sources");
      (keep_grid ? grid : tree).reset();
      checks.Expect(retained.expired(), "the last view releases the shared order");
   }
   const auto empty = MortonSourceOrder::Build(MakePoints(144, 3, {}, {}));
   checks.Expect(!empty->Size() && !empty->HostIndexBytes() && !Search::CreateMortonLBVH(empty)->HostIndexBytes() &&
                 !Search::CreateMortonGrid(empty, 0)->OccupiedCellCount(), "empty shared Morton views need no index buffers");
}

void CheckMortonGridGroups(DataChecks &checks)
{
   using Search = PointNeighborSearch;
   constexpr std::uint64_t base = std::uint64_t(1) << 60;
   for (int dim : {2, 3})
   {
      const int side = dim == 2 ? 16 : 8;
      const int size = dim == 2 ? side * side : side * side * side;
      Array<std::uint64_t> ids(size);
      Vector coords(dim * size);
      for (int local = 0; local < size; ++local)
      {
         int ordinal = (37 * local + 7) % size;
         ids[local] = base + ordinal;
         for (int axis = 0; axis < dim; ++axis, ordinal /= side) { coords[dim*local + axis] = ordinal % side; }
      }
      const auto sources = std::make_shared<const PointSet>(147, dim, ids, coords);
      const auto oracle = Search::Create(sources);
      const auto order = MortonSourceOrder::Build(sources);
      Vector centers(4 * dim);
      for (int axis = 0; axis < dim; ++axis)
      {
         centers[axis] = 0;
         centers[dim + axis] = side / 2 - (axis == 0 ? real_t(0.5) : 0);
         centers[2*dim + axis] = -side;
         centers[3*dim + axis] = side + 1;
      }
      const PointSet queries(147, dim, Array<std::uint64_t>({base, base+size, base+size+1, base+size+2}), centers);
      const PointQueryView view(queries);
      const Array<int> slots({1, 0, 2, 3, 1}), corner({0}), outside({3});
      PointNeighborWorkspace workspace;
      PointNeighborBatch batch;
      for (int depth : {3, MortonSourceOrder::AxisBits})
      {
         const auto grid = Search::CreateMortonGrid(order, depth);
         SupportOptions options;
         options.count = 1;
         options.radius = real_t(0.5);
         for (auto kind : {SupportKind::Nearest, SupportKind::Ball, SupportKind::Box})
         {
            options.kind = kind;
            options.self = SelfPolicy::Allow;
            options.boundary = RadiusBoundary::Closed;
            const auto before = detail::morton_grid_cells_scanned;
            grid->FindBatch(view, corner, options, workspace, batch);
            const auto scanned = detail::morton_grid_cells_scanned - before;
            checks.Expect(scanned > 0 && scanned <= std::uint64_t(grid->OccupiedCellCount()) / 2 &&
                          SameBatch(batch, UnboundedSlice(*oracle, view, corner, options, 0, 1)),
                          "local Morton query skips whole ranges of fine cells");
            if (kind != SupportKind::Nearest)
            {
               const auto before_miss = detail::morton_grid_cells_scanned;
               grid->FindBatch(view, outside, options, workspace, batch);
               checks.Expect(detail::morton_grid_cells_scanned == before_miss && !workspace.LastGridCandidateVisits() &&
                             SameBatch(batch, UnboundedSlice(*oracle, view, outside, options, 0, 1)),
                             "a radius query beyond every coarse box scans no fine cells");
            }
            for (auto boundary : {RadiusBoundary::Open, RadiusBoundary::Closed})
            {
               options.boundary = boundary;
               for (auto self : {SelfPolicy::Allow, SelfPolicy::Exclude, SelfPolicy::Require})
               {
                  options.self = self;
                  const auto expected = UnboundedSlice(*oracle, view, slots, options, 0, slots.Size());
                  grid->FindBatch(view, slots, options, workspace, batch);
                  checks.Expect(SameBatch(batch, expected), "coarse box faces retain exact boundary and cross-group ID ties");
                  const auto status = grid->FindBatchBounded(view, slots, options, {}, workspace, batch);
                  checks.Expect(status.Ok() && SameBatch(batch, expected), "bounded grouped grid preserves rows and failures");
               }
            }
         }
         options = SupportOptions{};
         options.count = size;
         const auto before = detail::morton_grid_cells_scanned;
         grid->FindBatch(view, outside, options, workspace, batch);
         checks.Expect(detail::morton_grid_cells_scanned - before == std::uint64_t(grid->OccupiedCellCount()) &&
                       workspace.LastGridCandidateVisits() == std::uint64_t(size) &&
                       SameBatch(batch, UnboundedSlice(*oracle, view, outside, options, 0, 1)),
                       "wide nearest with an outside seed scans each cell and each source once");
      }
   }
}

void CheckMortonCollisions(DataChecks &checks)
{
   using Search = PointNeighborSearch;
   constexpr int run = 256, size = run + 3;
   constexpr std::uint64_t base = std::uint64_t(1) << 63;
   const real_t far = std::ldexp(real_t(1), 80);
   const auto queries = MakePoints(140, 3, {base + run - 1, 1, base + run, base + run + 2},
                                   {0, 17, -3, 0, 17, -3, 1, 17, -3, far, 17, -3});
   NeighborValues coincident;
   for (int ordinal = 0; ordinal < run; ++ordinal) { coincident.emplace_back(0, base + ordinal); }
   for (bool permute : {false, true})
   {
      Array<std::uint64_t> ids(size);
      Vector coords(3 * size);
      for (int local = 0; local < size; ++local)
      {
         const int ordinal = permute ? (17 * local + 7) % size : local;
         ids[local] = base + ordinal;
         coords[3 * local] = ordinal < run ? 0 : ordinal == size - 1 ? far : ordinal - run + 1;
         coords[3 * local + 1] = 17;
         coords[3 * local + 2] = -3;
      }
      const auto sources = std::make_shared<const PointSet>(140, 3, ids, coords);
      const NeighborBackend morton{permute ? "MortonLBVH permuted" : "MortonLBVH",
                                  Search::Create(sources, Search::Method::MortonLBVH)};
      SupportOptions options;
      options.count = 2;
      morton.Expect(checks, *queries, 2, options, {{0, base + run}, {1, base}},
                    "resolve distinct coordinates in the same quantization bin");
      options.count = 1;
      morton.Expect(checks, *queries, 3, options, {{0, base + run + 2}}, "isolated outlier");
      options.self = SelfPolicy::Require;
      options.count = 3;
      morton.Expect(checks, *queries, 0, options, {{0, base}, {0, base + 1}, {0, base + run - 1}},
                    "reserve required self at the end of a coincident run");
      const Array<int> slots({2, 1, 0, 3, 1});
      const PointQueryView view(*queries);
      const auto brute = Search::Create(sources, Search::Method::BruteForce);
      PointNeighborBatch batch;
      PointNeighborWorkspace workspace;
      for (SupportKind kind : {SupportKind::Ball, SupportKind::Box})
      {
         options.kind = kind;
         morton.Expect(checks, *queries, 0, options, coincident, "every identity in the closed zero-radius run");
         morton.Expect(checks, *queries, 1, options, {}, "absent identity counts only the coincident run",
                       SupportFailure::MissingSelf, run);
         morton.Expect(checks, *queries, 2, options, {{0, base + run}}, "quantization collision is not coincidence");
         const auto status = morton.search->FindBatchBounded(view, slots, options, {}, workspace, batch);
         checks.Expect(status.Ok() && status.next_slot == slots.Size() &&
                       SameBatch(batch, UnboundedSlice(*brute, view, slots, options, 0, slots.Size())),
                       "bounded Morton count and fill agree on colliding sites, repeated failures and original indices");
      }
   }
}

void CheckMortonCutoffs(DataChecks &checks)
{
   using Search = PointNeighborSearch;
   constexpr int size = 128, tied = 16;
   constexpr std::uint64_t base = std::uint64_t(1) << 63;
   const real_t tiny = std::numeric_limits<real_t>::denorm_min();
   const auto queries = MakePoints(141, 3, {0, 1, 2}, {0, 0, 7, -tiny, 0, 7, tiny, 0, 7});
   NeighborValues all, side[2];
   for (int ordinal = 0; ordinal < tied; ++ordinal)
   {
      all.emplace_back(25, base + ordinal);
      side[ordinal % 2].push_back(all.back());
   }
   for (bool permute : {false, true})
   {
      Array<std::uint64_t> ids(size);
      Vector coords(3 * size);
      for (int local = 0; local < size; ++local)
      {
         const int ordinal = permute ? (37 * local + 7) % size : local;
         const real_t offset = std::ldexp(real_t(std::max(0, 1 + (ordinal / 2) - tied / 2)), 40);
         ids[local] = base + ordinal;
         coords[3 * local] = ordinal % 2 ? 5 + offset : -3 - offset;
         coords[3 * local + 1] = ordinal % 2 ? 0 : 4;
         coords[3 * local + 2] = 7;
      }
      const auto sources = std::make_shared<const PointSet>(142, 3, ids, coords);
      const NeighborBackend morton{permute ? "MortonLBVH permuted" : "MortonLBVH",
                                  Search::Create(sources, Search::Method::MortonLBVH)};
      SupportOptions options;
      options.count = 2;
      morton.Expect(checks, *queries, 0, options, {all[0], all[1]}, "equal cutoff needs IDs from both separated sites");
      for (int group = 0; group < 2; ++group)
      {
         morton.Expect(checks, *queries, group + 1, options, {side[group][0], side[group][1]},
                       "subnormal center shift breaks an apparent 3-4-5 tie");
      }
      options.kind = SupportKind::Ball;
      options.radius = 5;
      for (RadiusBoundary boundary : {RadiusBoundary::Open, RadiusBoundary::Closed})
      {
         options.boundary = boundary;
         morton.Expect(checks, *queries, 0, options, boundary == RadiusBoundary::Closed ? all : NeighborValues{},
                       "axial and diagonal bounds on the same spherical boundary");
         for (int group = 0; group < 2; ++group)
         {
            morton.Expect(checks, *queries, group + 1, options, side[group],
                          "rounded-equal multi-axis bound must not drop a strictly interior site");
         }
      }
   }
}

void CheckMortonDeepTree(DataChecks &checks)
{
   using Search = PointNeighborSearch;
   constexpr int dim = 3, coincident = 128, bits = 21, size = coincident + dim * (bits + 1);
   Array<std::uint64_t> ids(size);
   Vector coords(dim * size);
   coords = 0.0;
   for (int local = 0; local < size; ++local)
   {
      ids[local] = std::numeric_limits<std::uint64_t>::max() - local;
      if (local < coincident) { continue; }
      const int ray = local - coincident;
      coords[dim * local + ray % dim] = std::ldexp(real_t(1), ray / dim - bits);
   }
   const auto sources = std::make_shared<const PointSet>(143, dim, ids, coords);
   const auto morton = Search::Create(sources, Search::Method::MortonLBVH);
   const auto brute = Search::Create(sources, Search::Method::BruteForce);
   const auto origin = MakePoints(144, dim, {1}, {0, 0, 0});
   const PointQueryView queries(*origin);
   const Array<int> slots({0});
   PointNeighborWorkspace workspace;
   PointNeighborBatch batch;
   SupportOptions options;
   options.count = size;
   morton->FindBatch(queries, slots, options, workspace, batch);
   checks.Expect(SameBatch(batch, UnboundedSlice(*brute, queries, slots, options, 0, 1)) &&
                 batch.source_indices.Size() == size, "Morton prefix chain and equal-key run retain all ranked source indices");
   std::ostringstream label;
   label << "deep Morton traversal visits each of " << size << " sources once (visits "
         << workspace.LastMortonCandidateVisits() << ", fallbacks " << workspace.LastMortonScanFallbacks() << ')';
   checks.Expect(workspace.LastMortonCandidateVisits() == size, label.str().c_str());
   morton->FindBatch(queries, Array<int>{}, options, workspace, batch);
   checks.Expect(!workspace.LastMortonNodeVisits() && !workspace.LastMortonCandidateVisits() &&
                 !workspace.LastMortonScanFallbacks(), "empty Morton batch clears all work from the deep traversal");
}

void CheckMortonPruning(DataChecks &checks)
{
   using Search = PointNeighborSearch;
   constexpr int side = 32, size = side * side;
   Array<std::uint64_t> ids(size);
   Vector coords(3 * size);
   for (int local = 0; local < size; ++local)
   {
      const int ordinal = (37 * local + 7) % size;
      ids[local] = size - ordinal;
      coords[3 * local] = 96 + ordinal % side;
      coords[3 * local + 1] = 96 + ordinal / side;
      coords[3 * local + 2] = 7;
   }
   const auto sources = std::make_shared<const PointSet>(145, 3, ids, coords);
   const auto centers = MakePoints(146, 3, {1, 2}, {97, 98, 7, 0, 0, 7});
   const PointQueryView queries(*centers);
   const auto morton = Search::Create(sources, Search::Method::MortonLBVH);
   const auto brute = Search::Create(sources, Search::Method::BruteForce);
   const auto bytes = morton->HostIndexBytes();
   checks.Expect(bytes > 0 && morton->GetBackend() == Search::Backend::Host,
                 "populated Morton search owns a host index");
   PointNeighborWorkspace workspace;
   PointNeighborBatch batch;
   SupportOptions options;
   auto compare = [&](int query, const char *scenario)
   {
      const Array<int> slots({query});
      morton->FindBatch(queries, slots, options, workspace, batch);
      checks.Expect(SameBatch(batch, UnboundedSlice(*brute, queries, slots, options, 0, 1)), scenario);
   };
   options.count = size - 1;
   compare(0, "wide Morton nearest traversal matches brute force");
   const auto wide_nodes = workspace.LastMortonNodeVisits();
   auto expect_pruned = [&](const char *scenario)
   {
      const auto nodes = workspace.LastMortonNodeVisits(), points = workspace.LastMortonCandidateVisits();
      std::ostringstream label;
      label << scenario << ": kind " << int(options.kind) << ", nodes " << nodes << " (wide " << wide_nodes
            << "), candidates " << points << '/' << size << ", fallbacks " << workspace.LastMortonScanFallbacks();
      checks.Expect(nodes * 4 < wide_nodes * 3 && points < size / 2 &&
                    points >= std::uint64_t(batch.source_indices.Size()) && !workspace.LastMortonScanFallbacks(),
                    label.str().c_str());
   };
   options.kind = SupportKind::Ball;
   options.radius = 128;
   compare(1, "ball misses the tile although every axis gap is less than the radius");
   expect_pruned("Morton rejects the diagonal tile using a multi-axis lower bound");
   options.kind = SupportKind::Box;
   compare(1, "box at the same center and radius contains the entire tile");
   checks.Expect(batch.source_indices.Size() == size, "box pruning must not use a Euclidean lower bound");

   options.count = 3;
   options.radius = 1;
   for (SupportKind kind : {SupportKind::Nearest, SupportKind::Ball, SupportKind::Box})
   {
      options.kind = kind;
      compare(0, "local Morton query matches brute force");
      checks.Expect(workspace.LastMortonNodeVisits() > 0 && batch.source_indices.Size() > 0,
                    "nonempty local Morton query records node visits");
      expect_pruned("local Morton query prunes both nodes and source candidates");
   }
   const auto status = morton->FindBatchBounded(queries, Array<int>{}, options, {}, workspace, batch);
   checks.Expect(status.Ok() && !workspace.LastMortonNodeVisits() && !workspace.LastMortonCandidateVisits() &&
                 !workspace.LastMortonScanFallbacks() && morton->HostIndexBytes() == bytes,
                 "empty bounded call clears Morton work counters without growing the index");
}

void CheckGridExtents(DataChecks &checks)
{
   using Search = PointNeighborSearch;
   const real_t half = real_t(0.5), next = std::nextafter(half, real_t(1));
   const auto face = MakePoints(137, 2, {23, 11}, {half, 0, next, 0});
   checks.Expect(Search::CreateGrid(face, real_t(0.1))->OccupiedCellCount() == 2,
                 "exact floor(x/width) separates cells 4 and 5 despite rounded division");
   checks.Expect(Search::CreateGrid(MakePoints(137, 3, {}, {}), 1)->OccupiedCellCount() == 0,
                 "empty grid has no occupied cells");

   const real_t tiny = std::numeric_limits<real_t>::denorm_min();
   const auto subnormal = MakePoints(137, 2, {40, 10, 30}, {-tiny, 0, 2 * tiny, 0, tiny, 0});
   const auto fine = Search::CreateGrid(subnormal, tiny);
   const auto origin = MakePoints(138, 2, {1}, {0, 0});
   SupportOptions ball;
   ball.kind = SupportKind::Ball;
   ball.radius = tiny;
   const auto closed = fine->Find(*origin, 0, ball);
   ball.boundary = RadiusBoundary::Open;
   const auto open = fine->Find(*origin, 0, ball);
   checks.Expect(closed.failure == SupportFailure::None && closed.candidate_count == 2 && closed.neighbors.size() == 2 &&
                 closed.neighbors[0].source_index == 2 && closed.neighbors[1].source_index == 0 &&
                 open.failure == SupportFailure::None && !open.candidate_count && open.neighbors.empty(),
                 "denorm width with small finite cell indices preserves exact boundary and ID order");
   const real_t key_limit = std::ldexp(real_t(1), 63), largest = std::numeric_limits<real_t>::max();
   const auto sources = MakePoints(137, 3, {50, 10, 90, 30, 70, 20},
                                   {4096, 0, tiny, -4096, 0, 0, 4096, 0, 0,
                                    -4097, 0, 0, 4097, -1, 1, 4096, 0, 0});
   const auto points = MakePoints(138, 3, {1, 2, 3, 4, 5},
                                  {0, 0, 0, 4096, 0, 0, key_limit, 1, 1,
                                   -largest, 0, 0, largest, largest, largest});
   const PointQueryView queries(*points);
   const Array<int> slots({4, 0, 2, 1, 3, 0});
   const auto oracle = Search::Create(sources, Search::Method::BruteForce);
   for (real_t width : {real_t(1), real_t(0.1), tiny})
   {
      const auto grid = Search::CreateGrid(sources, width);
      PointNeighborWorkspace workspace;
      PointNeighborBatch batch;
      SupportOptions options;
      auto compare = [&]()
      {
         grid->FindBatch(queries, slots, options, workspace, batch);
         std::ostringstream name;
         name << "grid hole / overflow vs brute: width " << width << ", kind " << int(options.kind)
              << ", radius " << options.radius << ", boundary " << int(options.boundary);
         checks.Expect(SameBatch(batch, UnboundedSlice(*oracle, queries, slots, options, 0, slots.Size())),
                       name.str().c_str());
      };
      options.count = 3;
      compare();
      if (!grid->OccupiedCellCount())
      {
         checks.Expect(workspace.LastGridScanFallbacks() > 0 && workspace.LastGridCandidateVisits() > 0,
                       "unindexable nonempty grid reports its nearest scan work");
      }
      for (SupportKind kind : {SupportKind::Ball, SupportKind::Box})
      {
         options.kind = kind;
         for (real_t radius : {tiny, real_t(4096), largest})
         {
            options.radius = radius;
            for (RadiusBoundary boundary : {RadiusBoundary::Open, RadiusBoundary::Closed})
            { options.boundary = boundary; compare(); }
         }
      }
   }
}

void CheckGridPruning(DataChecks &checks)
{
   using Search = PointNeighborSearch;
   for (int dim : {2, 3})
   {
      const int side = dim == 2 ? 16 : 8;
      const int size = dim == 2 ? side * side : side * side * side;
      for (bool clustered : {false, true})
      {
         Array<std::uint64_t> ids(size);
         Vector coords(dim * size);
         for (int local = 0; local < size; ++local)
         {
            int ordinal = (37 * local + 7) % size;
            ids[local] = std::numeric_limits<std::uint64_t>::max() - ordinal;
            for (int axis = 0; axis < dim; ++axis, ordinal /= side)
            {
               const int digit = ordinal % side, half = side / 2;
               coords[dim * local + axis] = clustered ? 32 * (digit / half) + real_t(0.5) * (digit % half) : digit;
            }
         }
         const auto sources = std::make_shared<const PointSet>(139, dim, ids, coords);
         const auto grid = Search::CreateGrid(sources, 1);
         checks.Expect(grid->OccupiedCellCount() == (clustered ? size / (1 << dim) : size),
                       "grid counts occupied cells rather than points or empty cells");
         const auto oracle = Search::Create(sources, Search::Method::BruteForce);
         const PointQueryView queries(coords, dim, Ordering::byVDIM);
         const Array<int> slots({5, size / 2, 13, 5});
         PointNeighborWorkspace workspace;
         PointNeighborBatch batch;
         SupportOptions options;
         options.count = 1;
         options.radius = real_t(0.625);
         for (SupportKind kind : {SupportKind::Nearest, SupportKind::Ball, SupportKind::Box})
         {
            options.kind = kind;
            const auto expected = UnboundedSlice(*oracle, queries, slots, options, 0, slots.Size());
            grid->FindBatch(queries, slots, options, workspace, batch);
            const std::uint64_t visits = workspace.LastGridCandidateVisits();
            std::ostringstream name;
            name << "local grid pruning: " << dim << "D " << (clustered ? "clustered" : "uniform")
                 << ", kind " << int(kind) << ", visits " << visits << ", fallbacks " << workspace.LastGridScanFallbacks();
            checks.Expect(SameBatch(batch, expected) && visits >= std::uint64_t(expected.source_indices.Size()) &&
                          visits < std::uint64_t(size) * slots.Size() / 2 && workspace.LastGridScanFallbacks() == 0,
                          name.str().c_str());
         }
         grid->FindBatch(queries, Array<int>{}, options, workspace, batch);
         checks.Expect(!workspace.LastGridCandidateVisits() && !workspace.LastGridScanFallbacks(),
                       "empty grid batch resets work counters in reused workspace");
      }
   }
}

void CheckCsrAndEmpty(DataChecks &checks)
{
   auto queries = MakePoints(31, 2, {501, 502}, {0, 0, 2, 0});
   auto sources = MakePoints(32, 2, {10, 20, 30}, {0, 0, 1, 0, 9, 0});
   auto empty = MakePoints(33, 2, {}, {});
   Array<int> offsets({0, 2, 2});
   Array<int> columns({1, 0});
   auto graph = std::make_shared<const SupportGraph>(queries, sources,
                                                     offsets, columns);
   checks.Expect(graph->NumRows() == 2 && graph->NumColumns() == 3 &&
                 graph->NumEntries() == 2, "unused source retains width");
   ExpectRow(checks, graph, 0, {10, 20}, "CSR canonicalizes identity order");
   ExpectRow(checks, graph, 1, {}, "empty row retained");
   offsets[0] = 7;
   columns[0] = -1;
   checks.Expect(graph->RowOffsets()[0] == 0 && graph->Columns()[0] == 0,
                 "graph copies caller CSR arrays");
   std::weak_ptr<const PointSet> source_lifetime = sources;
   std::weak_ptr<const PointSet> query_lifetime = queries;
   sources.reset();
   queries.reset();
   checks.Expect(!source_lifetime.expired() && !query_lifetime.expired() &&
                 graph->Sources()->Coordinates()[4] == 9,
                 "graph retains independent source and query owners");
   sources = graph->Sources();
   queries = graph->Queries();
   graph = std::make_shared<const SupportGraph>(empty, sources, Array<int>({0}),
                                                Array<int>());
   checks.Expect(graph->NumRows() == 0 && graph->NumColumns() == 3 &&
                 graph->RowOffsets()[0] == 0,
                 "zero rows preserve source width");
   SupportOptions options;
   options.kind = SupportKind::Ball;
   options.radius = 1;
   graph = checks.Search(queries, empty, options, "empty radius source");
   checks.Expect(graph && graph->NumRows() == 2 && graph->NumColumns() == 0 &&
                 graph->NumEntries() == 0, "empty source yields empty rows");
   options.kind = SupportKind::Nearest;
   options.count = 1;
   const auto missing = SupportGraph::Build(queries, empty, options);
   checks.Expect(!missing.graph && missing.failure ==
                 SupportSearchResult::Failure::InsufficientCandidates &&
                 missing.candidate_count == 0, "empty nearest source fails");
   checks.Search(empty, sources, options, "empty query search");
   checks.Search(empty, empty, options, "both sets empty");
   options.count = 0;
   checks.Search(queries, empty, options, "zero count permits empty support");

   const auto query = MakePoints(31, 2, {501}, {0, 0});
   const Array<int> single_column({0});
   single_column.Read();
   const SupportGraph single(query, sources, Array<int>({0, 1}), single_column);
   checks.Expect(single.NumEntries() == 1 && single.Columns()[0] == 0,
                 "CSR accepts device-read columns");

   const Array<int> shared_csr({0, 2});
   shared_csr.Read();
   const SupportGraph shared(query, sources, shared_csr, shared_csr);
   checks.Expect(shared.RowOffsets()[0] == 0 && shared.RowOffsets()[1] == 2 &&
                 shared.Columns()[0] == 0 && shared.Columns()[1] == 2,
                 "CSR accepts shared device-read offsets and columns");
}

void CheckMaterializedGraph(DataChecks &checks)
{
   using Search = PointNeighborSearch;
   const auto sources = MakePoints(12, 2, {18, 3, 11, 7}, {1,0, 0,0, -1,0, 0,1});
   const auto queries = MakePoints(12, 2, {101, 3, 102, 18, 103}, {20,20, 0,0, 20,20, 1,0, 20,20});
   const auto missing = MakePoints(12, 2, {3, 18, 404, 405}, {0,0, 1,0, 0,0, 1,0});
   const auto brute = Search::Create(sources);
   for (const auto &search : {brute, Search::Create(sources, Search::Method::KDTree),
                              Search::CreateGrid(sources, 1), Search::Create(sources, Search::Method::MortonLBVH)})
   {
      for (SupportKind kind : {SupportKind::Nearest, SupportKind::Ball, SupportKind::Box})
      {
         SupportOptions options;
         options.kind = kind;
         options.count = 2;
         options.radius = 1;
         options.self = SelfPolicy::Require;
         const auto expected = brute->Find(*missing, 2, options);
         const auto failure = SupportGraph::Build(missing, *search, options);
         checks.Expect(!failure.graph && failure.failure == expected.failure && failure.query_index == 2 &&
                       failure.query == missing->Key(2) && failure.candidate_count == expected.candidate_count,
                       "graph returns exact first failed row and no partial output");

         options.self = SelfPolicy::Allow;
         const auto result = SupportGraph::Build(queries, *search, options);
         if (!checks.Expect(result.graph && result.failure == SupportFailure::None, "reuse search after rejected graph"))
         { continue; }
         int offset = 0;
         const auto *offsets = result.graph->RowOffsets(), *columns = result.graph->Columns();
         for (int row = 0; row < queries->Size(); ++row)
         {
            auto neighbors = brute->Find(*queries, row, options).neighbors;
            std::sort(neighbors.begin(), neighbors.end(), [&](const PointNeighbor &left, const PointNeighbor &right)
            { return sources->Ids()[left.source_index] < sources->Ids()[right.source_index]; });
            if (!checks.Expect(offsets[row] == offset && offsets[row+1] == offset + int(neighbors.size()),
                               "direct CSR offsets include leading, interior and trailing empty radius rows")) { break; }
            for (const auto &neighbor : neighbors)
            { checks.Expect(columns[offset++] == neighbor.source_index, "direct CSR source-local column matches ID-sorted oracle"); }
         }
         checks.Expect(offset == result.graph->NumEntries(), "direct CSR terminal offset");
      }
   }
}

void CheckSpaces(DataChecks &checks)
{
   auto points = MakePoints(61, 2, {101, 202, 303}, {0, 0, 1, 0, 2, 0});
   Table layouts = MakeLayoutTable({{0}, {1, 2, 3}, {}});
   Array<int> point_layouts({0, 1, 2});
   Array<DofDescriptor> descriptors(std::initializer_list<DofDescriptor>
                                   {{7, 0, 11}, {7, 0, 22},
                                    {7, 1, 22}, {7, 0, 33}});
   Array<int> coefficient_indices({2, 0, 3, 1});
   PointDofLayout space(points, descriptors, layouts, point_layouts, 71,
                    &coefficient_indices);
   checks.Expect(space.NumDofs() == 4 &&
                 space.DofOffsets()[0] == 0 && space.DofOffsets()[1] == 1 &&
                 space.DofOffsets()[2] == 4 && space.DofOffsets()[3] == 4,
                 "counts 1,3,0 give offsets 0,1,4,4");
   const DofKey key = space.Key(2);
   checks.Expect(key.owner.id == 202 && key.basis.component == 1 &&
                 key.basis.basis == 22 && space.FindLocal(key) == 2 &&
                 space.CoefficientIndices()[2] == 3, "DOF identity versus numbering");
   descriptors[2].basis = 99;
   coefficient_indices[2] = 0;
   layouts.GetRow(1)[1] = 0;
   layouts.HostReadWriteI()[1] = 0;
   point_layouts[1] = 0;
   checks.Expect(space.Key(2) == key && space.CoefficientIndices()[2] == 3 &&
                 space.DofOffsets()[2] == 4, "space copies all layout inputs");
   layouts.HostReadWriteI()[1] = 1;
   layouts.GetRow(1)[1] = 2;
   point_layouts[1] = 1;
   descriptors[2].basis = 22;
   auto renumbered = std::make_shared<const PointDofLayout>(
                       points, descriptors, layouts, point_layouts, 71);
   checks.Expect(renumbered->Key(2) == key &&
                 renumbered->CoefficientIndices()[2] == 2,
                 "coefficient reordering preserves identity");
   auto permuted = MakePoints(61, 2, {202, 303, 101}, {1, 0, 2, 0, 0, 0});
   Array<DofDescriptor> reordered(std::initializer_list<DofDescriptor>
                                 {{7, 0, 33}, {7, 0, 22},
                                  {7, 1, 22}, {7, 0, 11}});
   Table reordered_layouts = MakeLayoutTable({{3}, {}, {0, 1, 2}});
   renumbered = std::make_shared<const PointDofLayout>(
                   permuted, reordered, reordered_layouts,
                   Array<int>({2, 1, 0}), 71);
   bool identities_preserved = true;
   for (int local = 0; local < space.NumDofs(); ++local)
   {
      identities_preserved = identities_preserved &&
                             renumbered->FindLocal(space.Key(local)) >= 0;
   }
   checks.Expect(identities_preserved &&
                 renumbered->FindLocal(space.Key(0)) == 3,
                 "keys survive point, catalog, layout and slot reordering");
   DofKey other_space = key;
   other_space.space_id = 72;
   checks.Expect(space.FindLocal(other_space) == -1, "DOF space ID");
   std::weak_ptr<const PointSet> lifetime = points;
   points.reset();
   checks.Expect(!lifetime.expired() && space.Points()->Ids()[1] == 202,
                 "space retains its immutable owner");
   auto empty = MakePoints(62, 3, {}, {});
   PointDofLayout empty_space(empty, Array<DofDescriptor>(), Table(0, 0),
                          Array<int>(), 72);
   checks.Expect(empty_space.NumDofs() == 0 &&
                 empty_space.DofOffsets()[0] == 0,
                 "empty space terminal zero");
   const std::uint64_t limit = std::numeric_limits<int>::max();
   checks.Expect(PointDofLayout::CountDofs(
                    Array<std::uint64_t>({limit, std::uint64_t(0)})) ==
                 std::numeric_limits<int>::max(), "exact int count boundary");

   auto sparse_points = MakePoints(63, 2, {1, 2, 3, 4, 5},
                                   {0, 0, 1, 0, 2, 0, 3, 0, 4, 0});
   Array<DofDescriptor> sparse_descriptors(
      std::initializer_list<DofDescriptor>{{7, 1, 11}, {7, 0, 11}});
   PointDofLayout sparse(sparse_points, sparse_descriptors,
                      MakeLayoutTable({{}, {0, 1}, {0}}),
                      Array<int>({0, 1, 0, 2, 0}), 73);
   checks.Expect(sparse.NumDescriptors() == 2 && sparse.NumLayouts() == 3 &&
                 &sparse.Descriptor(0) == &sparse.Descriptor(2),
                 "different layouts share one catalog descriptor");
   checks.Expect(sparse.Key(0).owner == sparse_points->Key(1) &&
                 sparse.Key(1).owner == sparse_points->Key(1) &&
                 sparse.Key(2).owner == sparse_points->Key(3) &&
                 sparse.FindLocal(sparse.Key(0)) == 0 &&
                 sparse.FindLocal(sparse.Key(1)) == 1 &&
                 sparse.FindLocal(sparse.Key(2)) == 2,
                 "nonuniform key lookup skips leading and interior empty rows");
   DofKey missing = sparse.Key(1);
   missing.owner = sparse_points->Key(3);
   checks.Expect(sparse.FindLocal(missing) == -1,
                 "nonuniform lookup searches only the owning point layout");
   missing.owner = sparse_points->Key(2);
   checks.Expect(sparse.FindLocal(missing) == -1,
                 "nonuniform empty point layout has no DOFs");
}

void CheckCatalogSpaces(DataChecks &checks)
{
   auto points = MakePoints(111, 2, {1, 2, 3, 4, 5},
                            {0, 0, 1, 0, 2, 0, 3, 0, 4, 0});
   Array<DofDescriptor> catalog(std::initializer_list<DofDescriptor>
                               {{7, 0, 11}, {7, 0, 22}, {9, 1, 33}});
   Table layouts = MakeLayoutTable({{0}, {1, 0}, {}, {2}});
   Array<int> point_layouts({0, 1, 0, 2, 1});
   Array<int> coefficient_indices({5, 3, 1, 4, 0, 2});
   PointDofLayout space(points, catalog, layouts, point_layouts, 112, &coefficient_indices);
   checks.Expect(space.NumDofs() == 6 && space.NumDescriptors() == 3 &&
                 space.NumLayouts() == 4 && space.DofOffsets()[1] == 1 &&
                 space.DofOffsets()[2] == 3 && space.DofOffsets()[3] == 4 &&
                 space.DofOffsets()[4] == 4 && space.DofOffsets()[5] == 6,
                 "point layout assignments infer counts and offsets");
   checks.Expect(&space.Descriptor(0) == &space.Descriptor(2) &&
                 &space.Descriptor(0) == &space.Descriptor(3) &&
                 &space.Descriptor(0) == &space.Descriptor(5) &&
                 &space.Descriptor(1) == &space.Descriptor(4),
                 "catalog descriptors are shared within and across layouts");
   checks.Expect(space.Key(1).basis.basis == 22 &&
                 space.Key(2).basis.basis == 11 &&
                 space.Key(1).owner == points->Key(1),
                 "layout slot order defines DOF order, not catalog order");
   bool round_trip = true;
   for (int local = 0; local < space.NumDofs(); ++local)
   {
      round_trip = round_trip && space.FindLocal(space.Key(local)) == local;
   }
   checks.Expect(round_trip, "reused catalog layouts round trip all keys");
   DofKey missing = space.Key(0);
   missing.basis = catalog[2];
   checks.Expect(space.FindLocal(missing) == -1,
                 "unused catalog entry does not create a DOF");
   missing.basis = catalog[1];
   checks.Expect(space.FindLocal(missing) == -1,
                 "catalog membership alone does not imply point membership");

   PointDofLayout copy(space);
   checks.Expect(copy.NumDescriptors() == 3 && copy.NumLayouts() == 4 &&
                 copy.Points() == points &&
                 &copy.Descriptor(0) != &space.Descriptor(0) &&
                 &copy.Descriptor(0) == &copy.Descriptor(5) &&
                 copy.FindLocal(space.Key(4)) == 4,
                 "copy owns one independent catalog and reusable layouts");
   const DofKey first = space.Key(0);
   catalog[0].basis = 99;
   layouts.GetRow(1)[0] = 2;
   point_layouts[0] = 2;
   coefficient_indices[0] = 0;
   checks.Expect(space.Key(0) == first && space.Key(1).basis.basis == 22 &&
                 space.NumDofs() == 6 && space.CoefficientIndices()[0] == 5 &&
                 space.FindLocal(first) == 0,
                 "catalog, layouts, assignments and coefficient indices are copied");

   auto empty = MakePoints(111, 2, {}, {});
   PointDofLayout empty_space(empty, catalog, layouts, Array<int>(), 112);
   checks.Expect(empty_space.NumDofs() == 0 &&
                 empty_space.NumDescriptors() == 3 &&
                 empty_space.NumLayouts() == 4 &&
                 empty_space.FindLocal(first) == -1,
                 "empty point sets retain valid unused catalog and layouts");
   PointDofLayout zero_space(points, Array<DofDescriptor>(), Table(1, 0),
                         Array<int>({0, 0, 0, 0, 0}), 112);
   checks.Expect(zero_space.NumDofs() == 0 &&
                 zero_space.NumDescriptors() == 0 &&
                 zero_space.NumLayouts() == 1 &&
                 zero_space.DofOffsets()[5] == 0 &&
                 zero_space.FindLocal(first) == -1,
                 "empty catalog supports an empty layout shared by points");

   const int num_points = 1024;
   Array<std::uint64_t> ids(num_points);
   Vector coordinates(2 * num_points);
   coordinates = real_t(0);
   Array<int> selected(num_points);
   for (int point = 0; point < num_points; ++point)
   {
      ids[point] = point + 1000;
      selected[point] = point % 3;
   }
   auto many_points = std::make_shared<const PointSet>(113, 2, ids,
                                                      coordinates);
   Array<DofDescriptor> shared(std::initializer_list<DofDescriptor>
                              {{0, 0, 0}, {0, 0, 1}});
   PointDofLayout many(many_points, shared, MakeLayoutTable({{0}, {0, 1}, {}}),
                   selected, 114);
   checks.Expect(many.NumDofs() == num_points && many.NumDescriptors() == 2 &&
                 many.NumLayouts() == 3,
                 "1024 nonuniform points store only two descriptors");
   checks.Expect(!(many.Key(0).owner == many.Key(1).owner) &&
                 &many.Descriptor(0) == &many.Descriptor(1),
                 "shared descriptor definitions do not merge independent DOFs");
   bool compact_round_trip = true;
   for (int local = 0; local < many.NumDofs(); ++local)
   {
      const int representative = many.Descriptor(local).basis == 0 ? 0 : 2;
      compact_round_trip = compact_round_trip &&
                           &many.Descriptor(local) ==
                           &many.Descriptor(representative) &&
                           many.FindLocal(many.Key(local)) == local;
   }
   checks.Expect(compact_round_trip,
                 "all nonuniform DOFs reuse catalog storage with exact lookup");
}

void CheckUniformSpaces(DataChecks &checks)
{
   auto points = MakePoints(91, 2, {101, 202, 303}, {0, 0, 1, 0, 2, 0});
   Array<DofDescriptor> scalar_layout(
      std::initializer_list<DofDescriptor>{{7, 0, 11}});
   PointDofLayout scalar(points, scalar_layout, 101);
   checks.Expect(scalar.NumDofs() == 3 &&
                 scalar.NumDescriptors() == 1 && scalar.NumLayouts() == 1 &&
                 scalar.DofOffsets()[0] == 0 && scalar.DofOffsets()[1] == 1 &&
                 scalar.DofOffsets()[2] == 2 && scalar.DofOffsets()[3] == 3,
                 "one shared scalar descriptor gives one DOF per point");
   checks.Expect(&scalar.Descriptor(0) == &scalar.Descriptor(1) &&
                 &scalar.Descriptor(0) == &scalar.Descriptor(2) &&
                 &scalar.Descriptor(0) != scalar_layout.HostRead(),
                 "uniform scalar descriptors share one owned storage entry");
   scalar_layout[0].basis = 99;
   checks.Expect(scalar.Key(2) == DofKey{101, points->Key(2), {7, 0, 11}} &&
                 scalar.CoefficientIndices()[2] == 2,
                 "uniform construction copies layout and numbers DOFs");

   Array<DofDescriptor> layout(std::initializer_list<DofDescriptor>
                              {{7, 1, 22}, {7, 0, 11}, {9, 0, 33}});
   Array<int> coefficient_indices({8, 0, 7, 1, 6, 2, 5, 3, 4});
   PointDofLayout uniform(points, layout, 102, &coefficient_indices);
   checks.Expect(uniform.NumDofs() == 9 && uniform.DofOffsets()[1] == 3 &&
                 uniform.DofOffsets()[2] == 6 &&
                 uniform.DofOffsets()[3] == 9 && uniform.CoefficientIndices()[0] == 8,
                 "uniform field/component/basis layout and coefficient mapping");
   bool shared_layout = true;
   bool round_trip = true;
   for (int local = 0; local < uniform.NumDofs(); ++local)
   {
      shared_layout = shared_layout &&
                      &uniform.Descriptor(local) ==
                      &uniform.Descriptor(local % layout.Size());
      round_trip = round_trip && uniform.FindLocal(uniform.Key(local)) == local;
   }
   checks.Expect(shared_layout, "uniform layout is not expanded per point");
   checks.Expect(round_trip, "uniform keys round trip with unsorted layouts");
   PointDofLayout explicit_layout(points, layout, MakeLayoutTable({{0, 1, 2}}),
                              Array<int>({0, 0, 0}), 102, &coefficient_indices);
   bool equivalent = true;
   for (int local = 0; local < uniform.NumDofs(); ++local)
   {
      equivalent = equivalent &&
                   uniform.Key(local) == explicit_layout.Key(local) &&
                   uniform.CoefficientIndices()[local] ==
                   explicit_layout.CoefficientIndices()[local] &&
                   explicit_layout.FindLocal(uniform.Key(local)) == local;
   }
   checks.Expect(equivalent && explicit_layout.NumDescriptors() == 3 &&
                 explicit_layout.NumLayouts() == 1,
                 "uniform and catalog constructors have identical keys");
   coefficient_indices[0] = 0;
   layout[0].field = 99;
   checks.Expect(uniform.CoefficientIndices()[0] == 8 &&
                 uniform.Descriptor(0).field == 7,
                 "uniform layout and coefficient indices are copied");
   PointDofLayout copy(uniform);
   checks.Expect(&copy.Descriptor(0) != &uniform.Descriptor(0) &&
                 &copy.Descriptor(0) == &copy.Descriptor(3) &&
                 copy.FindLocal(uniform.Key(8)) == 8 &&
                 copy.Points() == points,
                 "uniform copy owns one independent layout and shares points");

   auto permuted = MakePoints(91, 2, {303, 101, 202}, {2, 0, 0, 0, 1, 0});
   Array<DofDescriptor> reordered(std::initializer_list<DofDescriptor>
                                 {{9, 0, 33}, {7, 1, 22}, {7, 0, 11}});
   PointDofLayout reordered_space(permuted, reordered, 102);
   bool identities_preserved = true;
   for (int local = 0; local < uniform.NumDofs(); ++local)
   {
      const int found = reordered_space.FindLocal(uniform.Key(local));
      identities_preserved = identities_preserved && found >= 0 &&
                             reordered_space.Key(found) == uniform.Key(local);
   }
   checks.Expect(identities_preserved &&
                 reordered_space.FindLocal(uniform.Key(0)) == 4,
                 "uniform keys survive point and layout reordering");
   DofKey missing = uniform.Key(0);
   missing.space_id = 103;
   checks.Expect(uniform.FindLocal(missing) == -1, "uniform space ID mismatch");
   missing = uniform.Key(0);
   missing.owner.point_namespace = 92;
   checks.Expect(uniform.FindLocal(missing) == -1,
                 "uniform point namespace mismatch");
   missing = uniform.Key(0);
   missing.owner.id = 999;
   checks.Expect(uniform.FindLocal(missing) == -1, "uniform missing point");
   missing = uniform.Key(0);
   missing.basis.field = 99;
   checks.Expect(uniform.FindLocal(missing) == -1, "uniform missing field");
   missing = uniform.Key(0);
   missing.basis.component = 2;
   checks.Expect(uniform.FindLocal(missing) == -1, "uniform missing component");
   missing = uniform.Key(0);
   missing.basis.basis = 23;
   checks.Expect(uniform.FindLocal(missing) == -1, "uniform missing basis");

   auto empty = MakePoints(91, 2, {}, {});
   PointDofLayout empty_space(empty, reordered, 102);
   checks.Expect(empty_space.NumDofs() == 0 &&
                 empty_space.DofOffsets()[0] == 0 &&
                 empty_space.FindLocal(uniform.Key(0)) == -1,
                 "uniform layout supports an empty point set");
   PointDofLayout zero_dofs(points, Array<DofDescriptor>(), 102);
   checks.Expect(zero_dofs.NumDofs() == 0 &&
                 zero_dofs.DofOffsets()[0] == 0 &&
                 zero_dofs.DofOffsets()[3] == 0 &&
                 zero_dofs.FindLocal(uniform.Key(0)) == -1,
                 "empty shared layout gives zero DOFs at every point");
   const int limit = std::numeric_limits<int>::max();
   checks.Expect(PointDofLayout::CountDofs(1, limit) == limit &&
                 PointDofLayout::CountDofs(0, limit) == 0 &&
                 PointDofLayout::CountDofs(limit - 1, 0) == 0,
                 "uniform count boundaries need no oversized allocation");
}

void CheckSimpleSpaces(DataChecks &checks)
{
   auto points = MakePoints(121, 2, {101, 202}, {0, 0, 1, 0});
   PointDofLayout scalar(points);
   checks.Expect(scalar.NumDofs() == 2 && scalar.NumDescriptors() == 1 &&
                 scalar.NumLayouts() == 1 && scalar.Points() == points &&
                 scalar.Key(1) == DofKey{0, points->Key(1), {0, 0, 0}},
                 "points alone construct a scalar space with default ID");

   PointDofLayout vector_space(points, 3);
   checks.Expect(vector_space.NumDofs() == 6 &&
                 vector_space.NumDescriptors() == 3 &&
                 vector_space.NumLayouts() == 1 &&
                 vector_space.DofOffsets()[1] == 3 &&
                 vector_space.DofOffsets()[2] == 6,
                 "vdim determines the shared component layout");
   bool point_major = true;
   for (int local = 0; local < vector_space.NumDofs(); ++local)
   {
      point_major = point_major && vector_space.Key(local) ==
                    DofKey{0, points->Key(local / 3), {0, local % 3, 0}} &&
                    vector_space.CoefficientIndices()[local] == local &&
                    vector_space.FindLocal(vector_space.Key(local)) == local &&
                    &vector_space.Descriptor(local) ==
                    &vector_space.Descriptor(local % 3);
   }
   checks.Expect(point_major,
                 "vector components are point-major and share descriptors");

   Array<DofDescriptor> layout(std::initializer_list<DofDescriptor>
                              {{0, 0, 0}, {0, 1, 0}, {0, 2, 0}});
   PointDofLayout uniform(points, layout);
   PointDofLayout catalog(points, layout, MakeLayoutTable({{0, 1, 2}}),
                       Array<int>({0, 0}));
   bool equivalent = true;
   for (int local = 0; local < vector_space.NumDofs(); ++local)
   {
      equivalent = equivalent && vector_space.Key(local) == uniform.Key(local)
                   && uniform.Key(local) == catalog.Key(local);
   }
   checks.Expect(equivalent, "all constructors default to the same space ID");

   const std::uint64_t space_id = (std::uint64_t(1) << 53) + 1;
   Array<int> coefficient_indices({5, 3, 1, 4, 2, 0});
   PointDofLayout numbered(points, 3, space_id, &coefficient_indices);
   PointDofLayout explicit_layout(points, layout, space_id, &coefficient_indices);
   equivalent = true;
   for (int local = 0; local < numbered.NumDofs(); ++local)
   {
      equivalent = equivalent &&
                   numbered.Key(local) == explicit_layout.Key(local) &&
                   numbered.CoefficientIndices()[local] == coefficient_indices[local];
   }
   checks.Expect(equivalent && numbered.Key(0).space_id == space_id,
                 "vector constructor accepts full-width IDs and coefficient indices");
   checks.Expect(numbered.FindLocal(vector_space.Key(0)) == -1 &&
                 vector_space.FindLocal(numbered.Key(0)) == -1,
                 "explicit IDs separate otherwise identical vector spaces");
   coefficient_indices[0] = 0;
   checks.Expect(numbered.CoefficientIndices()[0] == 5,
                 "vector constructor copies optional coefficient indices");

   auto empty = MakePoints(122, 2, {}, {});
   PointDofLayout empty_scalar(empty);
   PointDofLayout empty_vector(empty, 3);
   checks.Expect(empty_scalar.NumDofs() == 0 &&
                 empty_scalar.NumDescriptors() == 1 &&
                 empty_scalar.DofOffsets()[0] == 0 &&
                 empty_vector.NumDofs() == 0 &&
                 empty_vector.NumDescriptors() == 3 &&
                 empty_vector.DofOffsets()[0] == 0,
                 "empty scalar and vector spaces retain shared definitions");
}

void CheckConstructionLifetime(DataChecks &checks)
{
   std::weak_ptr<const PointSet> lifetime;
   std::shared_ptr<const PointDofLayout> retained_space;
   std::shared_ptr<const SupportGraph> retained_graph;
   {
      Array<std::uint64_t> ids({101, 202});
      Vector coordinates({real_t(0), real_t(0), real_t(1), real_t(0)});
      Array<int> attributes({3, 7});
      ids.UseDevice(true);
      coordinates.UseDevice(true);
      attributes.UseDevice(true);
      PointSet local_points(81, 2, ids, coordinates, &attributes);
      const auto *saved_ids = local_points.Ids();
      const auto *saved_coordinates = local_points.Coordinates();
      const auto *saved_attributes = local_points.Attributes();
      auto points = std::make_shared<const PointSet>(local_points);
      checks.Expect(saved_ids[1] == 202 && saved_coordinates[2] == 1 &&
                    saved_attributes[1] == 7, "copy preserves borrowed host point data");
      lifetime = points;
      checks.Expect(points->Ids() != local_points.Ids() &&
                    points->Coordinates() != local_points.Coordinates() &&
                    points->Attributes() != local_points.Attributes() &&
                    points->Key(1) == local_points.Key(1) &&
                    points->FindLocal(local_points.Key(1)) == 1 &&
                    points->Coordinates()[2] == 1,
                    "copy construction owns independent point storage");

      Array<DofDescriptor> descriptors(std::initializer_list<DofDescriptor>
                                      {{7, 0, 11}, {7, 0, 22}});
      descriptors.UseDevice(true);
      PointDofLayout space(points, descriptors, MakeLayoutTable({{0}, {1}}),
                       Array<int>({0, 1}), 91);
      const auto &saved_descriptor = space.Descriptor(1);
      retained_space = std::make_shared<const PointDofLayout>(space);
      checks.Expect(saved_descriptor.basis == 22, "copy preserves borrowed descriptor");
      checks.Expect(retained_space->Points() == points &&
                    retained_space->DofOffsets() != space.DofOffsets() &&
                    &retained_space->Descriptor(0) != &space.Descriptor(0) &&
                    retained_space->CoefficientIndices() != space.CoefficientIndices() &&
                    retained_space->FindLocal(space.Key(1)) == 1,
                    "copy construction owns layout and shares point owner");

      SupportGraph graph(points, points, Array<int>({0, 2, 3}),
                          Array<int>({1, 0, 1}));
      retained_graph = std::make_shared<const SupportGraph>(graph);
      checks.Expect(retained_graph->Queries() == points &&
                    retained_graph->Sources() == points &&
                    retained_graph->RowOffsets() != graph.RowOffsets() &&
                    retained_graph->Columns() != graph.Columns() &&
                    SamePersistentRows(*retained_graph, graph),
                    "copy construction owns CSR and shares point owners");
   }
   checks.Expect(!lifetime.expired() && retained_space->NumDofs() == 2 &&
                 retained_space->Points()->Key(1) == PointKey{81, 202} &&
                 retained_space->FindLocal(retained_space->Key(1)) == 1 &&
                 retained_graph->NumEntries() == 3 &&
                 RowIds(*retained_graph, 0) ==
                 std::vector<std::uint64_t>({101, 202}),
                 "copies survive stack originals and caller handles");
   retained_graph.reset();
   checks.Expect(!lifetime.expired() &&
                 retained_space->Points()->Coordinates()[2] == 1,
                 "remaining space keeps shared points alive");
   retained_space.reset();
   checks.Expect(lifetime.expired(), "last owner releases shared point set");
}

}

int RunDataTests(std::ostream &out)
{
   DataChecks checks(out);
   CheckPoints(checks);
   CheckSearch(checks);
   CheckEuclideanComparisons(checks);
   CheckSupportShapes(checks);
   CheckNeighborLattices(checks);
   CheckNeighborPolicies(checks);
   CheckNeighborBatches(checks);
   CheckTiledNearest(checks);
   CheckTiledExactCutoff(checks);
   CheckTiledReplayScatter(checks);
   CheckBoundedNeighborBatches(checks);
   CheckBoundedIndexLimit(checks);
   CheckNeighborSplitPlanes(checks);
   CheckSharedMortonOrder(checks);
   CheckMortonGridGroups(checks);
   CheckMortonCollisions(checks);
   CheckMortonCutoffs(checks);
   CheckMortonDeepTree(checks);
   CheckMortonPruning(checks);
   CheckGridExtents(checks);
   CheckGridPruning(checks);
   CheckCsrAndEmpty(checks);
   CheckMaterializedGraph(checks);
   CheckSpaces(checks);
   CheckCatalogSpaces(checks);
   CheckUniformSpaces(checks);
   CheckSimpleSpaces(checks);
   CheckConstructionLifetime(checks);
   return checks.Finish();
}

}
}
