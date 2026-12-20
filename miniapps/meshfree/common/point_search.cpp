#include "point_search.hpp"
#include "detail/host_search_builds.hpp"
#include "detail/search_backends.hpp"
#include "detail/squared_distance.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <utility>

namespace mfem
{
namespace meshfree
{

std::shared_ptr<const PointSourceOrder> PointSourceOrder::Build(
   std::shared_ptr<const PointSet> sources, int axis)
{
   return std::shared_ptr<const PointSourceOrder>(
             new const PointSourceOrder(std::move(sources), axis));
}

PointSourceOrder::PointSourceOrder(
   std::shared_ptr<const PointSet> source_points, int source_axis)
   : sources(std::move(source_points)), axis(source_axis)
{
   MFEM_VERIFY(sources, "A source point set is required.");
   const int dimension = sources->Dimension();
   MFEM_VERIFY(axis >= 0 && axis < dimension, "Invalid source order axis.");
   const int count = sources->Size();
   if (count == 0) { return; }

   constexpr std::size_t peak_bytes_per_point = sizeof(real_t) + sizeof(int);
   MFEM_VERIFY(static_cast<std::size_t>(count) <=
               std::numeric_limits<std::size_t>::max() / peak_bytes_per_point,
               "Source order storage exceeds addressable size.");

   source_indices.SetSize(count);
   int *indices = source_indices.HostWrite();
   std::iota(indices, indices + count, 0);

   if (count > 1)
   {
      ++detail::host_search_builds.spatial_orders;
      const real_t *coordinates = sources->Coordinates();
      const std::uint64_t *ids = sources->Ids();
      std::sort(indices, indices + count, [=](int left, int right)
      {
         const real_t *left_point = coordinates + std::size_t(left)*dimension;
         const real_t *right_point = coordinates + std::size_t(right)*dimension;
         if (left_point[source_axis] != right_point[source_axis])
         {
            return left_point[source_axis] < right_point[source_axis];
         }
         for (int offset = 1; offset < dimension; ++offset)
         {
            const int component = (source_axis + offset) % dimension;
            if (left_point[component] != right_point[component])
            {
               return left_point[component] < right_point[component];
            }
         }
         return ids[left] < ids[right];
      });
   }
}

const real_t *PointSourceOrder::Keys() const
{
   if (!Size()) { return nullptr; }
   std::call_once(keys_init, [this]()
   {
      const real_t *coordinates = sources->Coordinates();
      const int dimension = sources->Dimension();
      const int *indices = SourceIndices();
      keys.resize(Size());
      for (int slot = 0; slot < Size(); ++slot)
      {
         keys[slot] = coordinates[std::size_t(indices[slot])*dimension + axis];
      }
      ++detail::host_search_builds.key_builds;
   });
   return keys.data();
}

void SupportOptions::Verify() const
{
   MFEM_VERIFY(kind == SupportKind::Nearest || kind == SupportKind::Ball ||
               kind == SupportKind::Box, "Unknown support kind.");
   MFEM_VERIFY(self == SelfPolicy::Allow || self == SelfPolicy::Exclude ||
               self == SelfPolicy::Require, "Unknown self policy.");
   MFEM_VERIFY(boundary == RadiusBoundary::Open || boundary == RadiusBoundary::Closed,
               "Unknown radius boundary policy.");
   if (kind == SupportKind::Nearest)
   {
      MFEM_VERIFY(count <= std::numeric_limits<int>::max(),
                  "Nearest-support storage exceeds int capacity.");
      MFEM_VERIFY(self != SelfPolicy::Require || count > 0,
                  "Required self needs a positive support count.");
   }
   else
   {
      MFEM_VERIFY(std::isfinite(radius) && radius >= 0,
                  "Radius must be finite and nonnegative.");
   }
}

PointNeighborSearch::PointNeighborSearch(std::shared_ptr<const PointSet> points,
                                         std::shared_ptr<const PointSourceOrder> order, Backend backend)
   : sources(std::move(points)), source_order(std::move(order)), backend(backend)
{
   MFEM_VERIFY(sources, "Neighbor search requires a source point set.");
   MFEM_VERIFY(!source_order || source_order->Sources() == sources, "Source order snapshot mismatch.");
   ++detail::host_search_builds.searches;
}

const std::vector<std::uint64_t> &PointNeighborSearch::CoincidentSourceIds() const
{
   return sources->CoincidentSourceIds(source_order ? source_order->SourceIndices() : nullptr);
}

const std::vector<std::uint64_t> &PointSet::CoincidentSourceIds(const int *coordinate_order) const
{
   std::call_once(duplicate_check, [this, coordinate_order]()
   {
      if (Size() < 2) { return; }
      const int dim = Dimension();
      const auto *coords = Coordinates();
      const auto *point_ids = Ids();
      const int *order = coordinate_order;
      std::vector<int> temporary;
      if (!order)
      {
         ++detail::host_search_builds.duplicate_sorts;
         temporary.resize(Size());
         std::iota(temporary.begin(), temporary.end(), 0);
         std::sort(temporary.begin(), temporary.end(), [=](int left, int right)
         {
            for (int axis = 0; axis < dim; ++axis)
            {
               const auto lhs = coords[left*dim+axis], rhs = coords[right*dim+axis];
               if (lhs != rhs) { return lhs < rhs; }
            }
            return point_ids[left] < point_ids[right];
         });
         order = temporary.data();
      }
      const real_t *best = nullptr;
      for (int slot = 1; slot < Size(); ++slot)
      {
         const int left = order[slot-1], right = order[slot];
         const auto *site = coords+left*dim;
         if (std::equal(site, site+dim, coords+right*dim) &&
             (!best || std::lexicographical_compare(site, site+dim, best, best+dim)))
         {
            best = site;
            duplicate_ids = {point_ids[left], point_ids[right]};
            if (!coordinate_order) { break; }
         }
      }
   });
   return duplicate_ids;
}

struct PointNeighborWorkspace::Storage
{
   struct Candidate
   {
      detail::SquaredDistance distance;
      int source;
   };
   Array<Candidate> candidates{MemoryType::HOST};
   detail::TiledReplayStats tiled_replay;
   std::uint64_t grid_candidate_visits = 0, grid_scan_fallbacks = 0;
   std::uint64_t morton_node_visits = 0, morton_candidate_visits = 0, morton_scan_fallbacks = 0;
   real_t center[3];

   static std::uint64_t BytesFor(int count)
   {
      MFEM_VERIFY(count >= 0, "Negative neighbor candidate count.");
      return std::uint64_t(count) * sizeof(Candidate);
   }

   std::uint64_t ScratchBytes() const { return BytesFor(candidates.Capacity()); }

   void Prepare(int capacity)
   {
      MFEM_VERIFY(BytesFor(capacity) <= std::numeric_limits<std::size_t>::max(),
                  "Neighbor candidate storage exceeds addressable size.");
      if (capacity > candidates.Capacity())
      {
         MFEM_VERIFY(!guarded, "Neighbor list exceeds prepared candidate capacity.");
         candidates.SetSize(capacity, MemoryType::HOST);
      }
      candidates.SetSize(0);
   }

   struct CapacityGuard
   {
      explicit CapacityGuard(bool &flag) : flag(flag), previous(flag) { flag = true; }
      CapacityGuard(const CapacityGuard &) = delete;
      CapacityGuard &operator=(const CapacityGuard &) = delete;
      ~CapacityGuard() { flag = previous; }
   private:
      bool &flag;
      const bool previous;
   };

   [[nodiscard]] CapacityGuard GuardCapacity() { return CapacityGuard(guarded); }

   void Append(const Candidate &candidate)
   {
      MFEM_VERIFY(!guarded || candidates.Size() < candidates.Capacity(),
                  "Neighbor traversal exceeded prepared candidate capacity.");
      candidates.Append(candidate);
   }

private:
   bool guarded = false;
};

PointQueryView::PointQueryView(const Vector &coordinates, int dim, Ordering::Type order)
   : memory(&coordinates.GetMemory()), dimension(dim), ordering(order)
{
   MFEM_VERIFY((dim == 2 || dim == 3) && coordinates.Size() % dim == 0,
               "Invalid query coordinate shape.");
   MFEM_VERIFY(order == Ordering::byNODES || order == Ordering::byVDIM,
               "Unknown query coordinate ordering.");
   count = coordinates.Size() / dim;
}

PointQueryView::PointQueryView(const DenseMatrix &coordinates)
   : memory(&coordinates.GetMemory()), dimension(coordinates.Height()),
     count(coordinates.Width()), ordering(Ordering::byVDIM)
{
   MFEM_VERIFY((dimension == 2 || dimension == 3) && count >= 0 &&
               count <= std::numeric_limits<int>::max() / dimension,
               "Invalid query coordinate shape.");
}

PointQueryView::PointQueryView(const PointSet &source)
   : points(&source), dimension(source.Dimension()), count(source.Size()), ordering(Ordering::byVDIM) { }

const real_t *PointQueryView::HostRead() const
{
   return Read(false);
}

const real_t *PointQueryView::Read(bool on_device) const
{
   if (points) { return on_device ? points->DeviceCoordinates() : points->Coordinates(); }
   return mfem::Read(*memory, count * dimension, on_device);
}

const real_t *PointQueryView::Center(const real_t *data, int index, real_t *scratch) const
{
   MFEM_VERIFY(index >= 0 && index < count, "Neighbor query index is out of range.");
   const real_t *center = data + index * (ordering == Ordering::byVDIM ? dimension : 1);
   if (ordering == Ordering::byNODES)
   {
      for (int axis = 0; axis < dimension; ++axis) { scratch[axis] = center[axis * count]; }
      center = scratch;
   }
   if (!points)
   {
      for (int axis = 0; axis < dimension; ++axis)
      { MFEM_VERIFY(std::isfinite(center[axis]), "Nonfinite coordinate at query index " << index); }
   }
   return center;
}

PointNeighborWorkspace::PointNeighborWorkspace() : storage(std::make_unique<Storage>()) { }
PointNeighborWorkspace::~PointNeighborWorkspace() = default;

detail::TiledReplayStats detail::TiledReplayStats::Get(const PointNeighborWorkspace &workspace)
{
   auto stats = workspace.storage->tiled_replay;
   stats.candidate_bytes = workspace.storage->ScratchBytes();
   return stats;
}

void detail::TiledReplayStats::Save(PointNeighborWorkspace &workspace) const
{
   workspace.storage->tiled_replay = *this;
}

std::uint64_t PointNeighborWorkspace::LastGridCandidateVisits() const { return storage->grid_candidate_visits; }
std::uint64_t PointNeighborWorkspace::LastGridScanFallbacks() const { return storage->grid_scan_fallbacks; }
std::uint64_t PointNeighborWorkspace::LastMortonNodeVisits() const { return storage->morton_node_visits; }
std::uint64_t PointNeighborWorkspace::LastMortonCandidateVisits() const { return storage->morton_candidate_visits; }
std::uint64_t PointNeighborWorkspace::LastMortonScanFallbacks() const { return storage->morton_scan_fallbacks; }

void PointNeighborSearch::ResetBatchCounters(PointNeighborWorkspace &workspace) const
{
   workspace.last_replay_count = 0;
   auto &scratch = *workspace.storage;
   scratch.tiled_replay = {};
   scratch.grid_candidate_visits = scratch.grid_scan_fallbacks = 0;
   scratch.morton_node_visits = scratch.morton_candidate_visits = scratch.morton_scan_fallbacks = 0;
}

struct PointNeighborSearch::Query::State
{
   using Storage = PointNeighborWorkspace::Storage;
   using Candidate = Storage::Candidate;
   const SupportOptions &options;
   const real_t *center, *coordinates;
   const std::uint64_t *ids;
   int dimension, size, self, scale;
   real_t origin[3]{}, radius_site[3]{};
   detail::SquaredDistance radius;
   Storage &scratch;
   const bool count_hits;
   int *const radius_columns;
   const int row_size;
   int hits = 0;
   bool found_self = false, nonfinite = false;

   State(const SupportOptions &options, const PointSet &sources, const real_t *center,
         int self, real_t largest, Storage &scratch, bool count_hits, int *radius_columns, int row_size)
      : options(options), center(center), coordinates(sources.Coordinates()),
        ids(sources.Ids()), dimension(sources.Dimension()), size(sources.Size()), self(self),
        scratch(scratch), count_hits(count_hits), radius_columns(radius_columns), row_size(row_size)
   {
      if (options.kind == SupportKind::Ball) { radius_site[0] = options.radius; }
      largest = std::max(largest, radius_site[0]);
      for (int axis = 0; axis < dimension; ++axis)
      { largest = std::max(largest, std::abs(center[axis])); }
      int exponent;
      std::frexp(largest, &exponent);
      scale = -exponent;
      radius = detail::SquaredDistance::Measure(origin, radius_site, dimension, scale);
   }

   bool Closer(const Candidate &left, const Candidate &right) const
   {
      const int cmp = left.distance.Compare(right.distance, dimension);
      return cmp < 0 || (cmp == 0 && ids[left.source] < ids[right.source]);
   }

   int CompareBoxAxis(int axis, real_t site, long double width) const
   {
      if (width < options.radius) { return -1; }
      if (width > options.radius) { return 1; }
      return detail::ExactSquaredDifference::CompareRadius(center + axis, &site, 1,
                                                           options.radius);
   }

   bool InBoundary(int comparison) const
   {
      return comparison < 0 || (comparison == 0 && options.boundary == RadiusBoundary::Closed);
   }

   bool WithinCutoff(const real_t *projected) const
   {
      const auto lower = detail::SquaredDistance::Measure(center, projected, dimension, scale);
      const auto &limit = options.kind == SupportKind::Ball ? radius : scratch.candidates[0].distance;
      const int cmp = lower.Compare(limit, dimension);
      return options.kind == SupportKind::Nearest ? cmp <= 0 : InBoundary(cmp);
   }
};

const real_t *PointNeighborSearch::Query::Center() const { return state.center; }
SupportKind PointNeighborSearch::Query::Kind() const { return state.options.kind; }
bool PointNeighborSearch::Query::HasNearestCutoff() const
{ return state.options.kind == SupportKind::Nearest && state.scratch.candidates.Size() == int(state.options.count); }

void PointNeighborSearch::Query::RecordGridWork(int candidate_visits, bool scan_fallback)
{
   state.scratch.grid_candidate_visits += candidate_visits;
   state.scratch.grid_scan_fallbacks += scan_fallback;
}

void PointNeighborSearch::Query::RecordMortonWork(int node_visits, int candidate_visits, bool scan_fallback)
{
   state.scratch.morton_node_visits += node_visits;
   state.scratch.morton_candidate_visits += candidate_visits;
   state.scratch.morton_scan_fallbacks += scan_fallback;
}

bool PointNeighborSearch::Query::MayCrossPlane(int axis, real_t split) const
{
   MFEM_VERIFY(axis >= 0 && axis < state.dimension && std::isfinite(split),
               "Invalid neighbor search split plane.");
   const auto &options = state.options;
   if (options.kind == SupportKind::Box)
   {
      const long double width = std::abs(static_cast<long double>(state.center[axis]) - split);
      return state.InBoundary(state.CompareBoxAxis(axis, split, width));
   }
   const auto &candidates = state.scratch.candidates;
   if (options.kind == SupportKind::Nearest && candidates.Size() < int(options.count))
   { return true; }
   real_t projected[3];
   std::copy_n(state.center, state.dimension, projected);
   projected[axis] = split;
   return state.WithinCutoff(projected);
}

bool PointNeighborSearch::Query::MayVisitBox(const real_t *lo, const real_t *hi) const
{
   const auto &options = state.options;
   if (options.kind == SupportKind::Nearest && !HasNearestCutoff()) { return true; }
   if (options.kind != SupportKind::Nearest && options.radius == 0 && options.boundary == RadiusBoundary::Open)
   { return false; }
   real_t projected[3];
   bool contains = true;
   for (int axis = 0; axis < state.dimension; ++axis)
   {
      projected[axis] = std::clamp(state.center[axis], lo[axis], hi[axis]);
      if (projected[axis] == state.center[axis]) { continue; }
      contains = false;
      if (options.kind == SupportKind::Box)
      {
         const auto gap = std::abs(static_cast<long double>(state.center[axis]) - projected[axis]);
         if (!state.InBoundary(state.CompareBoxAxis(axis, projected[axis], gap))) { return false; }
      }
   }
   return contains || options.kind == SupportKind::Box || state.WithinCutoff(projected);
}

void PointNeighborSearch::Query::Consider(int source)
{
   MFEM_VERIFY(source >= 0 && source < state.size, "Neighbor search yielded an invalid source index.");
   const auto &options = state.options;
   if (state.nonfinite || (source == state.self && options.self == SelfPolicy::Exclude)) { return; }
   const real_t *site = state.coordinates + source * state.dimension;
   if (options.kind == SupportKind::Box)
   {
      bool inside = true;
      for (int axis = 0; axis < state.dimension; ++axis)
      {
         const long double width = std::abs(static_cast<long double>(state.center[axis]) - site[axis]);
         if (!std::isfinite(width)) { state.nonfinite = true; return; }
         inside = inside && state.InBoundary(state.CompareBoxAxis(axis, site[axis], width));
      }
      if (!inside) { return; }
   }
   const auto distance = detail::SquaredDistance::Measure(state.center, site, state.dimension, state.scale);
   if (options.kind == SupportKind::Ball)
   {
      const int cmp = distance.Compare(state.radius, state.dimension);
      if (!state.InBoundary(cmp)) { return; }
   }
   state.found_self |= source == state.self;
   if (state.count_hits)
   {
      MFEM_VERIFY(state.hits < state.size, "Neighbor traversal repeated a source.");
      if (state.radius_columns)
      {
         MFEM_VERIFY(state.hits < state.row_size, "Neighbor traversal changed after graph preflight.");
         state.radius_columns[state.hits] = source;
      }
      ++state.hits;
      return;
   }
   if (options.kind != SupportKind::Nearest) { state.scratch.Append({distance, source}); return; }
   auto &candidates = state.scratch.candidates;
   auto better = [this, &options](const State::Candidate &left, const State::Candidate &right)
   {
      if (options.self == SelfPolicy::Require && (left.source == state.self) != (right.source == state.self))
      { return left.source == state.self; }
      return state.Closer(left, right);
   };
   const State::Candidate candidate{distance, source};
   if (candidates.Size() == int(options.count))
   {
      if (!better(candidate, candidates[0])) { return; }
      std::pop_heap(candidates.begin(), candidates.end(), better);
      candidates.Last() = candidate;
   }
   else { state.scratch.Append(candidate); }
   std::push_heap(candidates.begin(), candidates.end(), better);
}

PointNeighborResult PointNeighborSearch::Find(const PointSet &queries, int index,
                                             const SupportOptions &options) const
{
   options.Verify();
   MFEM_VERIFY(queries.Dimension() == sources->Dimension(), "Query and source dimensions differ.");
   PointNeighborWorkspace::Storage scratch;
   const auto selected = Collect(PointQueryView(queries), queries.Coordinates(), index, options, scratch, true);
   PointNeighborResult result{{}, selected.failure, selected.candidate_count};
   if (selected.failure != SupportFailure::None) { return result; }
   result.neighbors.reserve(selected.candidate_count);
   for (const auto &candidate : scratch.candidates)
   {
      long double squared = 0;
      for (int axis = 0; axis < sources->Dimension(); ++axis)
      {
         const long double delta = static_cast<long double>(candidate.distance.from[axis]) - candidate.distance.to[axis];
         squared += delta*delta;
      }
      result.neighbors.push_back({candidate.source, squared});
   }
   return result;
}

PointNeighborSearch::Selection PointNeighborSearch::Collect(
   const PointQueryView &queries, const real_t *coordinates, int index, const SupportOptions &options,
   PointNeighborWorkspace::Storage &scratch, bool rank, bool count_hits, int *radius_columns, int row_size) const
{
   auto &candidates = scratch.candidates;
   candidates.SetSize(0);
   const int dim = sources->Dimension();
   const auto *center = queries.Center(coordinates, index, scratch.center);
   int self = -1;
   if (options.self != SelfPolicy::Allow)
   {
      const auto key = queries.points->Key(index);
      self = sources->FindLocal(key);
      MFEM_VERIFY(options.self != SelfPolicy::Require || self < 0 ||
                  std::equal(center, center+dim, sources->Coordinates()+self*dim),
                  "Required self has different coordinates at query " << key.point_namespace << ':' << key.id);
   }
   if (options.kind == SupportKind::Nearest)
   {
      const int available = sources->Size() - (options.self == SelfPolicy::Exclude && self >= 0);
      if (options.self == SelfPolicy::Require && self < 0)
      { return {SupportFailure::MissingSelf, available}; }
      if (options.count > std::size_t(available))
      { return {SupportFailure::InsufficientCandidates, available}; }
      if (!options.count || count_hits) { return {SupportFailure::None, int(options.count)}; }
      scratch.Prepare(int(options.count));
   }
   const real_t largest_coordinate = sources->largest_coordinate;
   Query::State state(options, *sources, center, self, largest_coordinate, scratch, count_hits, radius_columns, row_size);
   Query query(state);
   bool scan_for_overflow = false;
   if (options.kind == SupportKind::Box)
   {
      for (int axis = 0; axis < dim; ++axis)
      { scan_for_overflow |= !std::isfinite(static_cast<long double>(largest_coordinate) + std::abs(center[axis])); }
   }
   if (scan_for_overflow)
   {
      for (int source = 0; source < sources->Size() && !state.nonfinite; ++source) { query.Consider(source); }
   }
   else { Visit(query); }
   const int count = count_hits ? state.hits : candidates.Size();
   if (state.nonfinite) { return {SupportFailure::NonFiniteDistance, count}; }
   if (options.self == SelfPolicy::Require && !state.found_self)
   { return {SupportFailure::MissingSelf, count}; }
   MFEM_VERIFY(options.kind != SupportKind::Nearest || count == int(options.count),
               "Neighbor traversal omitted eligible sources.");
   if (rank && !count_hits && count > 1)
   {
      std::sort(candidates.begin(), candidates.end(),
                [&state](const Query::State::Candidate &left, const Query::State::Candidate &right)
      { return state.Closer(left, right); });
      for (int entry = 1; entry < count; ++entry)
      {
         MFEM_VERIFY(candidates[entry-1].source != candidates[entry].source,
                     "Neighbor traversal repeated a source.");
      }
   }
   return {SupportFailure::None, count};
}

PointNeighborSearch::Selection PointNeighborSearch::CollectGraphRow(
   const PointSet &queries, int index, const SupportOptions &options,
   PointNeighborWorkspace &workspace, int *columns, int row_size) const
{
   const bool nearest = options.kind == SupportKind::Nearest;
   const auto result = Collect(PointQueryView(queries), queries.Coordinates(), index, options,
                               *workspace.storage, false, row_size < 0 || !nearest, nearest ? nullptr : columns, row_size);
   if (row_size >= 0 && result.failure == SupportFailure::None)
   {
      MFEM_VERIFY(result.candidate_count == row_size, "Neighbor traversal changed after graph preflight.");
      if (nearest)
      {
         for (const auto &candidate : workspace.storage->candidates) { *columns++ = candidate.source; }
      }
   }
   return result;
}

int PointNeighborBatch::NeighborCount(int slot) const
{
   MFEM_VERIFY(slot >= 0 && slot < Size(), "Neighbor batch slot is out of range.");
   return failures.HostRead()[slot] == SupportFailure::None ? candidate_counts.HostRead()[slot] : 0;
}

int PointNeighborBatch::NeighborOffset(int slot) const
{
   MFEM_VERIFY(slot >= 0 && slot < Size(), "Neighbor batch slot is out of range.");
   return stride < 0 ? offsets.HostRead()[slot] : (source_indices.Size() ? slot*stride : 0);
}

namespace
{

void VerifyBatchInputs(const PointQueryView &queries, const PointSet &sources,
                       const SupportOptions &options)
{
   options.Verify();
   MFEM_VERIFY(queries.KeyedPoints() || options.self == SelfPolicy::Allow,
               "Coordinate-only queries require SelfPolicy::Allow.");
   MFEM_VERIFY(queries.Dimension() == sources.Dimension(), "Query and source dimensions differ.");
}

template <typename Entry>
Entry *SizeForHostOverwrite(Array<Entry> &buffer, int size)
{
   if (size <= buffer.Capacity()) { buffer.SetSize(size); }
   else { buffer.SetSize(size, Device::GetHostMemoryType()); }
   return mfem::HostWrite(buffer.GetMemory(), buffer.Capacity());
}

int *ExtendSourceIndices(Array<int> &indices, int count)
{
   const int start = indices.Size(), limit = std::numeric_limits<int>::max();
   MFEM_VERIFY(count <= limit-start, "Neighbor batch entries exceed int capacity.");
   const int end = start+count;
   if (end > indices.Capacity())
   {
      const int capacity = indices.Capacity();
      Array<int> grown(std::max(end, capacity + std::min(capacity, limit-capacity)));
      if (start) { std::copy_n(indices.HostRead(), start, grown.HostWrite()); }
      indices.Swap(grown);
   }
   indices.SetSize(end);
   return (start ? indices.HostReadWrite() : indices.HostWrite()) + start;
}

struct HostBatchPlan
{
   std::uint64_t entries = 0;
   int max_neighbors_per_query = 0;
   int max_failed_candidates = 0;

   void Add(int slots, int stride, SupportFailure failure, int count)
   {
      const int size = failure == SupportFailure::None ? count : 0;
      max_neighbors_per_query = std::max(max_neighbors_per_query, size);
      if (stride < 0)
      {
         entries += size;
         if (failure != SupportFailure::None) { max_failed_candidates = std::max(max_failed_candidates, count); }
      }
      else if (max_neighbors_per_query) { entries = std::uint64_t(slots) * stride; }
   }
};

PointBatchStatus CheckBatchCapacity(const PointNeighborBatch &result,
                                    const PointNeighborLimits &limits,
                                    std::uint64_t scratch, int slots, int stride,
                                    std::uint64_t entries, int cursor)
{
   const std::uint64_t offsets = stride < 0 ? std::uint64_t(slots) + 1 : 0;
   const std::uint64_t metadata = std::uint64_t(std::max(slots, result.failures.Capacity())) * sizeof(SupportFailure) +
                                  std::uint64_t(std::max(slots, result.candidate_counts.Capacity())) * sizeof(int) +
                                  std::max<std::uint64_t>(offsets, result.offsets.Capacity()) * sizeof(int);
   const auto indices = std::max<std::uint64_t>(entries, result.source_indices.Capacity());
   const auto max_bytes = std::numeric_limits<std::uint64_t>::max();
   const auto output = indices > (max_bytes - metadata) / sizeof(int) ? max_bytes : metadata + indices * sizeof(int);
   const std::uint64_t max_index = std::numeric_limits<int>::max();
   const auto max_addressable = std::numeric_limits<std::size_t>::max();
   PointBatchCapacity capacity = PointBatchCapacity::Fits;
   if (entries > max_index || offsets > max_index || output > max_addressable || scratch > max_addressable)
   { capacity = PointBatchCapacity::IndexLimit; }
   else if (scratch > limits.scratch_bytes) { capacity = PointBatchCapacity::ScratchLimit; }
   else if (output > limits.output_bytes) { capacity = PointBatchCapacity::OutputLimit; }
   return {capacity, cursor, scratch, output};
}

}

void PointNeighborSearch::FindBatch(const PointSet &queries, const Array<int> &query_indices,
                                    const SupportOptions &options, PointNeighborWorkspace &workspace,
                                    PointNeighborBatch &result) const
{
   FindBatch(PointQueryView(queries), query_indices, options, workspace, result);
}

void PointNeighborSearch::FindBatch(const PointQueryView &queries, const Array<int> &query_indices,
                                    const SupportOptions &options, PointNeighborWorkspace &workspace,
                                    PointNeighborBatch &result) const
{
   ResetBatchCounters(workspace);
   VerifyBatchInputs(queries, *sources, options);
   const int slots = query_indices.Size(), limit = std::numeric_limits<int>::max();
   const bool nearest = options.kind == SupportKind::Nearest;
   result.stride = !nearest ? -1 : (options.count <= std::uint64_t(sources->Size()) ? int(options.count) : 0);
   MFEM_VERIFY(nearest || slots < limit, "Neighbor batch offsets exceed int capacity.");
   MFEM_VERIFY(!nearest || !slots || result.stride <= limit/slots, "Nearest batch storage exceeds int capacity.");
   auto *failures = SizeForHostOverwrite(result.failures, slots);
   int *counts = SizeForHostOverwrite(result.candidate_counts, slots);
   int *offsets = SizeForHostOverwrite(result.offsets, nearest ? 0 : slots+1);
   SizeForHostOverwrite(result.source_indices, 0);
   if (!nearest) { offsets[0] = 0; }
   const int *indices = query_indices.HostRead();
   const real_t *coordinates = queries.HostRead();
   int *fixed = nullptr;
   for (int slot = 0; slot < slots; ++slot)
   {
      const auto selection = Collect(queries, coordinates, indices[slot], options, *workspace.storage, true);
      failures[slot] = selection.failure;
      counts[slot] = selection.candidate_count;
      const int size = selection.failure == SupportFailure::None ? selection.candidate_count : 0;
      if (size)
      {
         if (nearest && !fixed)
         {
            fixed = SizeForHostOverwrite(result.source_indices, slots*result.stride);
            std::fill_n(fixed, slot*result.stride, -1);
         }
         int *destination = nearest ? fixed+slot*result.stride : ExtendSourceIndices(result.source_indices, size);
         for (const auto &candidate : workspace.storage->candidates) { *destination++ = candidate.source; }
      }
      else if (fixed) { std::fill_n(fixed+slot*result.stride, result.stride, -1); }
      if (!nearest) { offsets[slot+1] = result.source_indices.Size(); }
   }
   workspace.storage->candidates.SetSize(0);
}

PointBatchStatus PointNeighborSearch::FindBatchBounded(
   const PointQueryView &queries, const Array<int> &query_indices,
   const SupportOptions &options, const PointNeighborLimits &limits,
   PointNeighborWorkspace &workspace, PointNeighborBatch &result,
   int first_slot, PointBatchMode mode) const
{
   ResetBatchCounters(workspace);
   VerifyBatchInputs(queries, *sources, options);
   MFEM_VERIFY(first_slot >= 0 && first_slot <= query_indices.Size(), "Invalid bounded neighbor batch cursor.");
   MFEM_VERIFY(mode == PointBatchMode::All || mode == PointBatchMode::Prefix, "Unknown bounded neighbor batch mode.");

   const int stride = options.kind != SupportKind::Nearest ? -1 :
                      options.count <= std::uint64_t(sources->Size()) ? int(options.count) : 0;
   auto &scratch = *workspace.storage;
   const auto retained = scratch.ScratchBytes();
   const bool has_slots = first_slot < query_indices.Size();
   const int *indices = has_slots ? query_indices.HostRead() : nullptr;
   const real_t *coordinates = has_slots ? queries.HostRead() : nullptr;
   HostBatchPlan plan;
   auto status = CheckBatchCapacity(result, limits, retained, 0, stride, 0, first_slot);
   for (int slot = first_slot; slot < query_indices.Size(); ++slot)
   {
      const auto selection = Collect(queries, coordinates, indices[slot], options, scratch, false, true);
      auto next = plan;
      const int slots = slot - first_slot + 1;
      next.Add(slots, stride, selection.failure, selection.candidate_count);
      auto proposed = CheckBatchCapacity(result, limits, std::max(retained, scratch.BytesFor(next.max_neighbors_per_query)),
                                         slots, stride, next.entries, slot);
      if (!proposed.Ok())
      {
         if (mode == PointBatchMode::All || slot == first_slot) { return proposed; }
         break;
      }
      plan = next;
      status = proposed;
      status.next_slot = slot + 1;
   }
   if (!status.Ok()) { return status; }

   const int slots = status.next_slot - first_slot, entries = int(plan.entries);
   scratch.Prepare(plan.max_neighbors_per_query);
   const auto capacity_guard = scratch.GuardCapacity();
   const bool recheck_failures = plan.max_failed_candidates > scratch.candidates.Capacity();
   result.stride = stride;
   auto *failures = SizeForHostOverwrite(result.failures, slots);
   int *counts = SizeForHostOverwrite(result.candidate_counts, slots);
   int *offsets = SizeForHostOverwrite(result.offsets, stride < 0 ? slots + 1 : 0);
   int *neighbors = SizeForHostOverwrite(result.source_indices, entries);
   if (stride < 0) { offsets[0] = 0; }
   int written = 0;
   for (int local = 0; local < slots; ++local)
   {
      const int index = indices[first_slot + local];
      Selection selection;
      if (recheck_failures)
      {
         selection = Collect(queries, coordinates, index, options, scratch, false, true);
      }
      if (!recheck_failures || (selection.failure == SupportFailure::None && selection.candidate_count))
      {
         selection = Collect(queries, coordinates, index, options, scratch, true);
      }
      failures[local] = selection.failure;
      counts[local] = selection.candidate_count;
      if (selection.failure == SupportFailure::None && selection.candidate_count)
      {
         MFEM_VERIFY(stride < 0 || (stride > 0 && selection.candidate_count == stride && local < entries / stride),
                     "Neighbor traversal changed after count-only preflight.");
         const int start = stride < 0 ? written : local * stride;
         MFEM_VERIFY(selection.candidate_count <= entries - start, "Neighbor traversal changed after count-only preflight.");
         int *destination = neighbors + start;
         for (const auto &candidate : scratch.candidates) { *destination++ = candidate.source; }
         written += selection.candidate_count;
      }
      else if (stride > 0 && entries) { std::fill_n(neighbors + local * stride, stride, -1); }
      if (stride < 0) { offsets[local + 1] = written; }
   }
   MFEM_VERIFY(stride >= 0 || written == entries, "Neighbor traversal changed after count-only preflight.");
   scratch.candidates.SetSize(0);
   return status;
}

namespace
{

class ScanSearch final : public PointNeighborSearch
{
public:
   explicit ScanSearch(std::shared_ptr<const PointSet> sources, std::shared_ptr<const PointSourceOrder> order = nullptr)
      : PointNeighborSearch(std::move(sources), std::move(order)) { }
private:
   void Visit(Query &query) const override
   {
      if (SourceOrder())
      {
         const int *indices = SourceOrder()->SourceIndices();
         for (int slot = 0; slot < Sources()->Size(); ++slot) { query.Consider(indices[slot]); }
         return;
      }
      for (int source = 0; source < Sources()->Size(); ++source) { query.Consider(source); }
   }
};

class TreeSearch final : public PointNeighborSearch
{
public:
   explicit TreeSearch(std::shared_ptr<const PointSet> sources)
      : PointNeighborSearch(sources), order(sources->Size())
   {
      std::iota(order.begin(), order.end(), 0);
      if (order.size() > 1) { ++detail::host_search_builds.spatial_orders; }
      BuildRange(0, sources->Size(), 0, sources->Coordinates());
   }
   std::uint64_t HostIndexBytes() const override { return std::uint64_t(order.capacity()) * sizeof(int); }
private:
   std::vector<int> order;
   void BuildRange(int begin, int end, int axis, const real_t *coords)
   {
      if (end - begin <= 1) { return; }
      const int middle = begin + (end-begin)/2, dim = Sources()->Dimension();
      std::nth_element(order.begin()+begin, order.begin()+middle, order.begin()+end,
                       [=](int left, int right)
      {
         const auto lhs = coords[left*dim+axis], rhs = coords[right*dim+axis];
         return lhs < rhs || (lhs == rhs && left < right);
      });
      BuildRange(begin, middle, (axis+1)%dim, coords);
      BuildRange(middle+1, end, (axis+1)%dim, coords);
   }

   void VisitRange(Query &query, int begin, int end, int axis, const real_t *coords) const
   {
      if (begin == end) { return; }
      const int middle = begin + (end-begin)/2, dim = Sources()->Dimension();
      const int source = order[middle];
      query.Consider(source);
      if (end-begin == 1) { return; }
      const real_t split = coords[source*dim+axis];
      const bool left_first = query.Center()[axis] < split;
      const int next = (axis+1)%dim;
      VisitRange(query, left_first ? begin : middle+1, left_first ? middle : end, next, coords);
      if (query.MayCrossPlane(axis, split))
      { VisitRange(query, left_first ? middle+1 : begin, left_first ? end : middle, next, coords); }
   }

   void Visit(Query &query) const override
   { VisitRange(query, 0, Sources()->Size(), 0, Sources()->Coordinates()); }
};

}

std::shared_ptr<const PointNeighborSearch> PointNeighborSearch::Create(
   std::shared_ptr<const PointSet> sources, Method method)
{
   return Create(std::move(sources), method, Backend::Host);
}

std::shared_ptr<const PointNeighborSearch> PointNeighborSearch::Create(
   std::shared_ptr<const PointSet> sources, Method method, Backend backend)
{
   MFEM_VERIFY(method == Method::BruteForce || method == Method::KDTree || method == Method::MortonLBVH,
               "Unknown neighbor search method.");
   if (backend != Backend::Host)
   {
      MFEM_VERIFY(backend == Backend::Device || backend == Backend::Debug, "Unknown point search backend.");
      MFEM_VERIFY(method == Method::BruteForce, "Tiled point search supports only brute force.");
      if (backend == Backend::Debug)
      {
         MFEM_VERIFY(Device::Allows(mfem::Backend::DEBUG_DEVICE) &&
                     !Device::Allows(mfem::Backend::CUDA_MASK | mfem::Backend::HIP_MASK),
                     "Debug point search requires the MFEM debug backend.");
      }
      else
      {
         MFEM_VERIFY(Device::Allows(mfem::Backend::CUDA_MASK | mfem::Backend::HIP_MASK),
                     "Device point search requires an active CUDA or HIP backend.");
      }
      return detail::MakeTiledPointSearch(std::move(sources), backend);
   }
   if (method == Method::KDTree) { return std::make_shared<TreeSearch>(std::move(sources)); }
   if (method == Method::MortonLBVH) { return detail::MakeMortonSearch(std::move(sources)); }
   return std::make_shared<ScanSearch>(std::move(sources));
}

std::shared_ptr<const PointNeighborSearch> PointNeighborSearch::CreateOrdered(
   std::shared_ptr<const PointSet> sources, std::shared_ptr<const PointSourceOrder> order, int axis)
{
   MFEM_VERIFY(sources && order && order->Matches(*sources, axis), "Source order snapshot or axis mismatch.");
   return std::make_shared<ScanSearch>(std::move(sources), std::move(order));
}

}
}
