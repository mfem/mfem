#ifndef MFEM_MESHFREE_POINT_SEARCH_HPP
#define MFEM_MESHFREE_POINT_SEARCH_HPP

#include "point_set.hpp"
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

namespace mfem
{
namespace meshfree
{

namespace detail { struct TiledReplayStats; struct MortonTree; class MortonGridSearch; }

/** Immutable host order by increasing coordinates, compared lexicographically
    starting at Axis() and cycling through the remaining axes. Fully coincident
    points are contiguous and ordered by increasing persistent source ID. */
class PointSourceOrder final
{
public:
   /// Retain the original snapshot; axis must be in [0, sources->Dimension()).
   static std::shared_ptr<const PointSourceOrder> Build(
      std::shared_ptr<const PointSet> sources, int axis);

   PointSourceOrder(const PointSourceOrder &) = delete;
   PointSourceOrder(PointSourceOrder &&) = delete;
   PointSourceOrder &operator=(const PointSourceOrder &) = delete;
   PointSourceOrder &operator=(PointSourceOrder &&) = delete;

   const std::shared_ptr<const PointSet> &Sources() const { return sources; }
   int Axis() const { return axis; }
   int Size() const { return source_indices.Size(); }

   /// Sorted primary-axis coordinates, cached on first access for this order's lifetime.
   const real_t *Keys() const;
   /// Sorted slot -> original source-local index, with the same view lifetime.
   const int *SourceIndices() const { return source_indices.HostRead(); }

   /// Equal coordinates or IDs in a distinct snapshot do not match.
   bool Matches(const PointSet &candidate, int candidate_axis) const
   { return sources.get() == &candidate && axis == candidate_axis; }

private:
   PointSourceOrder(std::shared_ptr<const PointSet> source_points, int source_axis);

   const std::shared_ptr<const PointSet> sources;
   const int axis;
   Array<int> source_indices;
   mutable std::once_flag keys_init;
   mutable std::vector<real_t> keys;
};

/** Immutable host order by 21-bit-per-axis Morton key, then persistent ID.
    Bounds, axis interleaving and local numbering belong to the retained snapshot. */
class MortonSourceOrder final
{
public:
   static constexpr int AxisBits = 21;
   static std::shared_ptr<const MortonSourceOrder> Build(std::shared_ptr<const PointSet> sources);
   MortonSourceOrder(const MortonSourceOrder &) = delete;
   MortonSourceOrder &operator=(const MortonSourceOrder &) = delete;

   const std::shared_ptr<const PointSet> &Sources() const { return sources; }
   int Size() const { return sources->Size(); }
   const std::uint64_t *Keys() const { return keys.data(); }
   const int *SourceIndices() const { return source_indices.data(); }
   std::uint64_t HostIndexBytes() const;

private:
   friend struct detail::MortonTree;
   friend class detail::MortonGridSearch;
   explicit MortonSourceOrder(std::shared_ptr<const PointSet> sources);
   std::uint64_t KeyFor(const real_t *point) const;

   const std::shared_ptr<const PointSet> sources;
   std::array<double, 3> lo{}, hi{};
   std::vector<std::uint64_t> keys;
   std::vector<int> source_indices;
};

struct PointNeighbor
{
   /// Local index into the indexed source PointSet, not a persistent ID or DOF.
   int source_index;
   /// Floating-point estimate of the physical squared distance (possibly infinite).
   /// Never use this estimate to re-rank the returned neighbors.
   long double distance_squared;
};

struct PointNeighborResult
{
   /// On success: ordered by exact Euclidean distance, then persistent ID.
   /// On failure: empty; candidate_count gives the diagnostic count.
   std::vector<PointNeighbor> neighbors;
   SupportFailure failure = SupportFailure::None;
   int candidate_count = 0;
};

/// Caller-owned host scratch; its candidate buffer is reused one query at a time.
class PointNeighborWorkspace
{
public:
   PointNeighborWorkspace();
   ~PointNeighborWorkspace();
   /// Number of nearest query slots replayed on the host in the last built-in batch.
   int LastReplayCount() const { return last_replay_count; }
   /// Grid traversal work in the last built-in batch, including bounded preflight.
   std::uint64_t LastGridCandidateVisits() const;
   std::uint64_t LastGridScanFallbacks() const;
   /// Morton traversal work in the last built-in batch, including bounded preflight.
   std::uint64_t LastMortonNodeVisits() const;
   std::uint64_t LastMortonCandidateVisits() const;
   std::uint64_t LastMortonScanFallbacks() const;
private:
   friend class PointNeighborSearch;
   friend struct detail::TiledReplayStats;
   struct Storage;
   std::unique_ptr<Storage> storage;
   int last_replay_count = 0;
};

/** Borrowed physical query coordinates for synchronous searches. The owner
    must outlive the view and keep its shape and layout. Memory access is
    acquired at search time; the view does not reorder coordinates. */
class PointQueryView
{
public:
   /// byNODES: XXX...YYY...; byVDIM: XYXY... . No point identities.
   PointQueryView(const Vector &coordinates, int dimension, Ordering::Type ordering);
   /// One physical point per column. No point identities.
   explicit PointQueryView(const DenseMatrix &coordinates);
   /// Point-interleaved coordinates with the original meshfree identities.
   explicit PointQueryView(const PointSet &points);
   int Size() const { return count; }
   int Dimension() const { return dimension; }
   Ordering::Type GetOrdering() const { return ordering; }
   /// Null for coordinate-only queries; otherwise supplies the original keys.
   const PointSet *KeyedPoints() const { return points; }
   /// Borrow the current host coordinates in GetOrdering() until the next memory handoff.
   const real_t *HostRead() const;
   /// Read on the selected MFEM backend; keyed views use the snapshot's mirror.
   const real_t *Read(bool on_device) const;

private:
   friend class PointNeighborSearch;
   const real_t *Center(const real_t *data, int index, real_t *scratch) const;
   const PointSet *points = nullptr;
   const Memory<real_t> *memory = nullptr;
   int dimension, count;
   Ordering::Type ordering;
};

/** Owns one neighbor list per requested query slot, storing source indices only.
    Nearest uses fixed stride; ball and box use offsets. A failed query returns
    no neighbors regardless of its diagnostic candidate count. An entirely failed
    batch needs no index entries, even for a feasible nearest count. */
struct PointNeighborBatch
{
   /// Number of requested query slots in this result, including failures.
   int Size() const { return failures.Size(); }
   /// Number of neighbors returned for this slot; zero on failure.
   int NeighborCount(int slot) const;
   /// Offset in source_indices; read NeighborCount(slot) entries starting here.
   int NeighborOffset(int slot) const;
   Array<int> source_indices;   ///< Original source-local indices, not sorted slots.
   Array<int> candidate_counts; ///< Diagnostic counts with the same meaning as Find.
   Array<int> offsets;          ///< Neighbor list boundaries (Size()+1); empty for nearest.
   Array<SupportFailure> failures;
   int stride = 0; ///< -1 for ball/box; k for feasible nearest counts, otherwise zero.
};

/** Limits on host buffer capacity in bytes. scratch_bytes covers the workspace
    candidate buffer; output_bytes covers the four result arrays together.
    Capacity retained from earlier calls counts even when unused.
    Inputs, the shared index, allocator overhead and device mirrors are outside
    these budgets. No changes to the legacy, unbounded FindBatch overloads. */
struct PointNeighborLimits
{
   std::uint64_t scratch_bytes = std::numeric_limits<std::uint64_t>::max();
   std::uint64_t output_bytes = std::numeric_limits<std::uint64_t>::max();
};

enum class PointBatchMode { All, Prefix };
enum class PointBatchCapacity { Fits, ScratchLimit, OutputLimit, IndexLimit };

/** On success, next_slot is the absolute first unconsumed slot. On rejection,
    it is the first offending slot (or the initial cursor if retained buffers
    already exceed a limit). scratch_bytes and output_bytes report peak host
    buffer capacity in bytes for the returned page on success, or the capacity
    required through the offending slot on rejection.
    Capacity and geometric failures are distinct: SupportFailure is reported
    per query slot. */
struct PointBatchStatus
{
   PointBatchCapacity capacity;
   int next_slot;
   std::uint64_t scratch_bytes, output_bytes;
   bool Ok() const { return capacity == PointBatchCapacity::Fits; }
};

/** Source-bound, reusable point search. Graphs and approximations can share the
    same instance; the index stores geometry, not neighbor lists or field weights. */
class PointNeighborSearch
{
public:
   enum class Method { BruteForce, KDTree, MortonLBVH };
   enum class Backend { Host, Device, Debug };
   static std::shared_ptr<const PointNeighborSearch> Create(
      std::shared_ptr<const PointSet> sources, Method method = Method::BruteForce);
   /** Opt in to tiled nearest batches on active CUDA/HIP (Device) or the MFEM
       debug backend (Debug). Host is unchanged; bounded and radius queries
       currently use the exact host implementation on all backends. */
   static std::shared_ptr<const PointNeighborSearch> Create(
      std::shared_ptr<const PointSet> sources, Method method, Backend backend);
   Backend GetBackend() const { return backend; }
   /// Bind a full host scan to an existing axis order; does not re-sort or copy it.
   static std::shared_ptr<const PointNeighborSearch> CreateOrdered(
      std::shared_ptr<const PointSet> sources, std::shared_ptr<const PointSourceOrder> order, int axis);
   /// Build a reusable host grid of occupied cells; cell_width must be finite and positive.
   static std::shared_ptr<const PointNeighborSearch> CreateGrid(
      std::shared_ptr<const PointSet> sources, real_t cell_width);
   /// Host LBVH over the supplied order; no new source keys or permutation.
   static std::shared_ptr<const PointNeighborSearch> CreateMortonLBVH(
      std::shared_ptr<const MortonSourceOrder> order);
   /// Occupied Morton-prefix cells, using the leading bits_per_axis (0 through 21).
   static std::shared_ptr<const PointNeighborSearch> CreateMortonGrid(
      std::shared_ptr<const MortonSourceOrder> order, int bits_per_axis);
   /// Zero for other methods, empty grids, or a grid that requires a full scan.
   virtual int OccupiedCellCount() const { return 0; }
   /// Capacity of method-owned host index buffers; excludes the shared snapshot/order and query scratch.
   virtual std::uint64_t HostIndexBytes() const { return 0; }
   virtual ~PointNeighborSearch() = default;
   const std::shared_ptr<const PointSet> &Sources() const { return sources; }
   /// Axis order for CreateOrdered searches; null for other factories.
   const std::shared_ptr<const PointSourceOrder> &SourceOrder() const { return source_order; }

   /// Apply the support policies to one query; nearest requests exactly count.
   PointNeighborResult Find(const PointSet &queries, int query_index,
                            const SupportOptions &options) const;
   /** Default host batch uses Visit and the same exact ranking as Find. Repeated
       query indices produce separate result slots. Output buffers must not alias inputs.
       Workspace and result are reusable, but must not be used concurrently. */
   virtual void FindBatch(const PointSet &queries, const Array<int> &query_indices,
                          const SupportOptions &options, PointNeighborWorkspace &workspace,
                          PointNeighborBatch &result) const;
   /** Common batch entry point, also called by the default PointSet overload.
       Override to specialize both FEM and keyed batches; the host default uses
       Visit. Without KeyedPoints(), only SelfPolicy::Allow is meaningful. */
   virtual void FindBatch(const PointQueryView &queries, const Array<int> &query_indices,
                          const SupportOptions &options, PointNeighborWorkspace &workspace,
                          PointNeighborBatch &result) const;
   /** Exact host search with opt-in byte limits. All returns the entire suffix
       starting at first_slot or leaves result unchanged. Prefix returns the
       longest fitting prefix of that suffix; if even its first query cannot fit,
       result is unchanged. Resume at next_slot. Result slot zero corresponds to
       input slot first_slot. Outputs must not alias inputs. No neighbor list is truncated, and no
       index slice or source rebuild is needed. The default uses Visit, not
       the unbounded FindBatch override; a custom traversal must be repeatable
       and manage any private scratch. */
   virtual PointBatchStatus FindBatchBounded(
      const PointQueryView &queries, const Array<int> &query_indices,
      const SupportOptions &options, const PointNeighborLimits &limits,
      PointNeighborWorkspace &workspace, PointNeighborBatch &result,
      int first_slot = 0, PointBatchMode mode = PointBatchMode::All) const;
   /// First coincident source pair in coordinate/ID order, or empty. Computed once per source set.
   const std::vector<std::uint64_t> &CoincidentSourceIds() const;

protected:
   explicit PointNeighborSearch(std::shared_ptr<const PointSet> sources,
                                std::shared_ptr<const PointSourceOrder> order = nullptr,
                                Backend backend = Backend::Host);
   void SetReplayCount(PointNeighborWorkspace &workspace, int count) const
   { workspace.last_replay_count = count; }
   void ResetBatchCounters(PointNeighborWorkspace &workspace) const;

   /** A traversal calls Consider once per possible source; it may omit regions
       proven not to contribute. MayCrossPlane tests whether a half-space across
       an axis-aligned split from Center can still contribute. Query is borrowed
       for one Visit; the collector handles policy, tie-breaking and ordering. */
   class Query
   {
   public:
      const real_t *Center() const;
      SupportKind Kind() const;
      bool HasNearestCutoff() const;
      bool MayCrossPlane(int axis, real_t split) const;
      /// Test a finite closed physical box (lo <= hi per axis) against the current support cutoff.
      bool MayVisitBox(const real_t *lo, const real_t *hi) const;
      void Consider(int source_index);
      void RecordGridWork(int candidate_visits, bool scan_fallback = false);
      void RecordMortonWork(int node_visits, int candidate_visits, bool scan_fallback = false);
      Query(const Query &) = delete;
      Query &operator=(const Query &) = delete;
   private:
      friend class PointNeighborSearch;
      struct State;
      explicit Query(State &state) : state(state) { }
      State &state;
   };
   virtual void Visit(Query &query) const = 0;

private:
   friend class SupportGraph;
   struct Selection { SupportFailure failure = SupportFailure::None; int candidate_count = 0; };
   Selection Collect(const PointQueryView &queries, const real_t *coordinates, int query_index,
                     const SupportOptions &options,
                     PointNeighborWorkspace::Storage &scratch, bool rank, bool count_hits = false,
                     int *radius_columns = nullptr, int row_size = 0) const;
   Selection CollectGraphRow(const PointSet &queries, int query_index, const SupportOptions &options,
                             PointNeighborWorkspace &workspace, int *columns = nullptr, int row_size = -1) const;
   const std::shared_ptr<const PointSet> sources;
   const std::shared_ptr<const PointSourceOrder> source_order;
   const Backend backend;
};

}
}
#endif
