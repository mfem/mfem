#include "detail/search_backends.hpp"
#include "general/forall.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>

namespace mfem
{
namespace meshfree
{
namespace detail
{
namespace
{

constexpr int tile_width = 32;
constexpr int max_fast_count = 80;

struct QueryCoordinates
{
   const real_t *data;
   const int *indices;
   int size, dimension, point_stride, axis_stride;

   MFEM_HOST_DEVICE void Load(int index, real_t *center) const
   {
      for (int axis = 0; axis < dimension; ++axis)
      { center[axis] = data[index * point_stride + axis * axis_stride]; }
   }
};

struct NearestBatch
{
   QueryCoordinates queries;
   int slots, stride, candidate_count;
   SupportFailure failure;
   int *indices, *counts;
   SupportFailure *failures;
   int *replay_slots, *replay_count, *first_invalid;

   MFEM_HOST_DEVICE bool Begin(int slot, real_t *center) const
   {
      if (slot >= slots) { return false; }
      const int index = queries.indices[slot];
      bool valid = index >= 0 && index < queries.size;
      if (valid)
      {
         queries.Load(index, center);
         constexpr real_t largest = std::numeric_limits<real_t>::max();
         for (int axis = 0; axis < queries.dimension; ++axis)
         { valid &= center[axis] >= -largest && center[axis] <= largest; }
      }
      if (!valid)
      {
#ifdef MFEM_DEVICE_COMPILE
         atomicMin(first_invalid, slot);
#else
         if (slot < *first_invalid) { *first_invalid = slot; }
#endif
         return false;
      }
      counts[slot] = candidate_count;
      failures[slot] = failure;
      return true;
   }
};

MFEM_HOST_DEVICE bool Separated(double smaller, double larger)
{
   constexpr double epsilon = std::numeric_limits<double>::epsilon();
   constexpr double floor = MFEM_PRECISION_SWITCH(std::numeric_limits<double>::min(), 0x1p-200);
   return larger - smaller > 128 * (epsilon * larger + floor);
}

template <int Capacity>
struct Shortlist
{
   double distances[Capacity];
   int sources[Capacity];
   int size = 0;
   double first_omitted = std::numeric_limits<double>::infinity();
   bool overflow = false;

   MFEM_HOST_DEVICE void Consider(const real_t *center, const real_t *site,
                                  int dimension, int source, int count)
   {
      double squared = 0;
      for (int axis = 0; axis < dimension; ++axis)
      {
         const double delta = double(center[axis]) - double(site[axis]);
         squared += delta * delta;
      }
      if (!(squared <= std::numeric_limits<double>::max()))
      {
         overflow = true;
         return;
      }
      int rank = size;
      if (size == count)
      {
         --rank;
         if (squared >= distances[rank])
         {
            if (squared < first_omitted) { first_omitted = squared; }
            return;
         }
         first_omitted = distances[rank];
      }
      else { ++size; }
      while (rank && squared < distances[rank - 1])
      {
         distances[rank] = distances[rank - 1];
         sources[rank] = sources[rank - 1];
         --rank;
      }
      distances[rank] = squared;
      sources[rank] = source;
   }

   MFEM_HOST_DEVICE void Finish(const NearestBatch &batch, int slot) const
   {
      bool certified = !overflow;
      for (int rank = 1; certified && rank < size; ++rank)
      { certified = Separated(distances[rank - 1], distances[rank]); }
      if (certified && first_omitted != std::numeric_limits<double>::infinity())
      { certified = Separated(distances[size - 1], first_omitted); }
      if (!certified)
      {
         batch.replay_slots[AtomicAdd(*batch.replay_count, 1)] = slot;
         return;
      }
      for (int rank = 0; rank < size; ++rank)
      { batch.indices[slot * batch.stride + rank] = sources[rank]; }
   }
};

template <int Capacity>
void SelectNearest(NearestBatch batch, const real_t *sources, int source_count)
{
   const int blocks = 1 + (batch.slots - 1) / tile_width;
   const int dimension = batch.queries.dimension;
   ForallWrap<2>(true, blocks, [=] MFEM_DEVICE (int block)
   {
      MFEM_SHARED real_t tile[tile_width * 3];
      const int slot = block * tile_width + MFEM_THREAD_ID(x);
      real_t center[3];
      const bool active = batch.Begin(slot, center);
      Shortlist<Capacity> best;
      for (int first = 0; first < source_count; first += tile_width)
      {
         const int remaining = source_count - first;
         const int length = remaining < tile_width ? remaining : tile_width;
         MFEM_FOREACH_THREAD(entry, x, length * dimension)
         { tile[entry] = sources[first * dimension + entry]; }
         MFEM_SYNC_THREAD;
         if (active)
         {
            for (int local = 0; local < length; ++local)
            {
               best.Consider(center, tile + local * dimension, dimension,
                             first + local, batch.stride);
            }
         }
         MFEM_SYNC_THREAD;
      }
      if (active) { best.Finish(batch, slot); }
   }, [=](int block)
   {
      const int first = block * tile_width;
      const int length = std::min(tile_width, batch.slots - first);
      for (int lane = 0; lane < length; ++lane)
      {
         const int slot = first + lane;
         real_t center[3];
         if (!batch.Begin(slot, center)) { continue; }
         Shortlist<Capacity> best;
         for (int source = 0; source < source_count; ++source)
         {
            best.Consider(center, sources + source * dimension, dimension,
                          source, batch.stride);
         }
         best.Finish(batch, slot);
      }
   }, tile_width, 1, 1);
}

template <typename Entry>
Entry *SizeForDeviceOverwrite(Array<Entry> &buffer, int size)
{
   if (size < buffer.Capacity() && buffer.GetMemory().GetHostMemoryType() == MemoryType::HOST_DEBUG)
   { buffer.DeleteAll(); }
   if (size > buffer.Capacity()) { buffer.SetSize(size, Device::GetHostMemoryType()); }
   else { buffer.SetSize(size); }
   return size ? buffer.Write() : nullptr;
}

void FinishKernel(PointNeighborSearch::Backend backend)
{
   if (backend == PointNeighborSearch::Backend::Device) { MFEM_STREAM_SYNC; }
}

class TiledPointSearch final : public PointNeighborSearch
{
public:
   TiledPointSearch(std::shared_ptr<const PointSet> sources, Backend backend)
      : PointNeighborSearch(std::move(sources), nullptr, backend) { }

   using PointNeighborSearch::FindBatch;

   void FindBatch(const PointQueryView &queries, const Array<int> &query_indices,
                  const SupportOptions &options, PointNeighborWorkspace &workspace,
                  PointNeighborBatch &result) const override
   {
      ResetBatchCounters(workspace);
      if (options.kind != SupportKind::Nearest || options.self != SelfPolicy::Allow ||
          options.count > max_fast_count)
      {
         PointNeighborSearch::FindBatch(queries, query_indices, options, workspace, result);
         if (options.kind == SupportKind::Nearest) { SetReplayCount(workspace, query_indices.Size()); }
         return;
      }
      options.Verify();
      const int dimension = queries.Dimension();
      MFEM_VERIFY(dimension == Sources()->Dimension(), "Query and source dimensions differ.");
      const int slots = query_indices.Size(), source_count = Sources()->Size();
      const int count = int(options.count);
      const bool feasible = count <= source_count;
      const int stride = feasible ? count : 0;
      MFEM_VERIFY(!slots || stride <= std::numeric_limits<int>::max() / slots,
                  "Nearest batch storage exceeds int capacity.");
      result.stride = stride;
      SizeForDeviceOverwrite(result.offsets, 0);
      int *indices = SizeForDeviceOverwrite(result.source_indices, slots * stride);
      int *counts = SizeForDeviceOverwrite(result.candidate_counts, slots);
      auto *failures = SizeForDeviceOverwrite(result.failures, slots);
      if (!slots) { return; }

      Array<int> status(2), replay_slots(stride ? slots : 0);
      int *initial = status.HostWrite();
      initial[0] = 0;
      initial[1] = slots;
      int *device_status = status.ReadWrite();
      const bool interleaved = queries.GetOrdering() == Ordering::byVDIM;
      QueryCoordinates coordinates{queries.Read(true), query_indices.Read(), queries.Size(),
                                   dimension, interleaved ? dimension : 1, interleaved ? 1 : queries.Size()};
      NearestBatch batch{coordinates, slots, stride, feasible ? count : source_count,
                         feasible ? SupportFailure::None : SupportFailure::InsufficientCandidates,
                         indices, counts, failures, stride ? replay_slots.Write() : nullptr,
                         device_status, device_status + 1};
      if (!stride)
      {
         forall(slots, [=] MFEM_HOST_DEVICE (int slot)
         {
            real_t center[3];
            batch.Begin(slot, center);
         });
      }
      else
      {
         const real_t *source_data = Sources()->DeviceCoordinates();
         if (stride <= 8) { SelectNearest<8>(batch, source_data, source_count); }
         else if (stride <= 40) { SelectNearest<40>(batch, source_data, source_count); }
         else { SelectNearest<max_fast_count>(batch, source_data, source_count); }
      }
      FinishKernel(GetBackend());
      const int *summary = status.HostRead();
      if (summary[1] != slots)
      {
         const int index = query_indices.HostRead()[summary[1]];
         MFEM_VERIFY(index >= 0 && index < queries.Size(), "Neighbor query index is out of range.");
         MFEM_VERIFY(false, "Nonfinite coordinate at query index " << index);
      }
      const int replays = summary[0];
      TiledReplayStats stats;
      stats.selection_bytes = status.MemoryUsage() + replay_slots.MemoryUsage();
      if (replays)
      {
         Replay(coordinates, replay_slots, replays, options, workspace, result, stats);
         SetReplayCount(workspace, replays);
      }
      stats.Save(workspace);
   }

   void Replay(QueryCoordinates queries, const Array<int> &replay_slots, int replays,
               const SupportOptions &options, PointNeighborWorkspace &workspace,
               PointNeighborBatch &result, TiledReplayStats &stats) const
   {
      const int page_size = std::min(replays, 1024), stride = result.stride;
      const int dimension = queries.dimension;
      const int *slots = replay_slots.Read();
      int *output = result.source_indices.ReadWrite();
      Vector centers(page_size * dimension);
      Array<int> identity(page_size);
      int *order = identity.HostWrite();
      std::iota(order, order + page_size, 0);
      PointNeighborBatch corrections;
      for (int first = 0; first < replays; )
      {
         const int length = std::min(page_size, replays - first);
         centers.SetSize(length * dimension);
         identity.SetSize(length);
         real_t *packed = centers.Write();
         forall(length, [=] MFEM_HOST_DEVICE (int local)
         {
            const int index = queries.indices[slots[first + local]];
            queries.Load(index, packed + local * dimension);
         });
         FinishKernel(GetBackend());
         PointNeighborSearch::FindBatch(PointQueryView(centers, dimension, Ordering::byVDIM),
                                        identity, options, workspace, corrections);
         const int entries = corrections.source_indices.Size();
         MFEM_ASSERT(entries == length * stride, "Exact nearest replay did not fill its page.");
         const int *corrected = corrections.source_indices.Read();
         forall(entries, [=] MFEM_HOST_DEVICE (int entry)
         {
            output[slots[first + entry / stride] * stride + entry % stride] = corrected[entry];
         });
         FinishKernel(GetBackend());
         ++stats.pages;
         stats.coordinate_scalars += centers.Size();
         stats.corrected_indices += entries;
         const std::uint64_t page_bytes = std::uint64_t(centers.Capacity()) * sizeof(real_t) +
                                          identity.MemoryUsage() + corrections.source_indices.MemoryUsage() +
                                          corrections.candidate_counts.MemoryUsage() + corrections.failures.MemoryUsage() +
                                          corrections.offsets.MemoryUsage();
         stats.peak_page_bytes = std::max(stats.peak_page_bytes, page_bytes);
         first += length;
      }
   }

private:
   void Visit(Query &query) const override
   {
      const int count = Sources()->Size();
      for (int source = 0; source < count; ++source) { query.Consider(source); }
   }
};

}

std::shared_ptr<const PointNeighborSearch> MakeTiledPointSearch(
   std::shared_ptr<const PointSet> sources, PointNeighborSearch::Backend backend)
{
   return std::make_shared<TiledPointSearch>(std::move(sources), backend);
}

}
}
}
