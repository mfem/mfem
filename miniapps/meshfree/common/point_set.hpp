#ifndef MFEM_MESHFREE_POINT_SET_HPP
#define MFEM_MESHFREE_POINT_SET_HPP

#include "mfem.hpp"
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace mfem
{
namespace meshfree
{

/// Canonical point identity, independent of point and coefficient ordering.
struct PointKey
{
   /// Caller-managed scope shared by sets containing the same point identities.
   std::uint64_t point_namespace;
   /// Persistent integer component, unique within point_namespace.
   std::uint64_t id;

   /// Compare identities, not local indices or coordinates.
   bool operator==(const PointKey &other) const;
   /// Lexicographic identity order, independent of storage permutations.
   bool operator<(const PointKey &other) const;
};

/** Immutable, owning, host-constructed 2D/3D point set.
    Construction copies inputs; no borrowed input memory or mutable storage
    escapes. Point namespaces are caller supplied and persist across rebuilds.
    Equal coordinates alone do not identify equal points. */
class PointSet
{
public:
   /** Copy input into an owning point set. Contract violations use MFEM_VERIFY.
       Coordinates are point-major; dimension must be two or three, lengths
       must agree, integer IDs must be unique within point_namespace, and
       coordinates must be finite. The namespace is stored once per set.
       Attributes are optional integer tags, defaulting to zero. Empty sets
       are valid; all storage sizes must fit MFEM's int-indexed containers. */
   PointSet(std::uint64_t point_namespace, int dimension,
            const Array<std::uint64_t> &ids, const Vector &coordinates,
            const Array<int> *attributes = nullptr);

   /// Copy construction is allowed; existing objects cannot be replaced.
   PointSet(const PointSet &other);
   PointSet &operator=(const PointSet &) = delete;

   /// Number of locally stored points; all points are owned in this serial model.
   int Size() const { return ids.Size(); }
   /// Serial owned prefix length; no ghost storage is implemented.
   int NumOwned() const { return Size(); }
   /// Spatial dimension, either two or three.
   int Dimension() const { return dimension; }
   /// Shared namespace component of this set's point keys.
   std::uint64_t PointNamespace() const { return point_namespace; }
   /// Read-only integer key components, not complete point identities.
   const std::uint64_t *Ids() const { return ids.HostRead(); }
   /// Read-only point-major coordinates, valid for this object's lifetime.
   const real_t *Coordinates() const { return coordinates.HostRead(); }
   /// Snapshot-owned MFEM device mirrors, shared by searches and evaluators.
   /// Access does not invalidate pointers returned by Coordinates() or Ids().
   const real_t *DeviceCoordinates() const;
   const std::uint64_t *DeviceIds() const;
   /// Read-only tags, valid for this object's lifetime.
   const int *Attributes() const { return attributes.HostRead(); }
   /// Identity of a point; requires 0 <= local < Size().
   PointKey Key(int local) const { return {point_namespace, Ids()[local]}; }
   /// Local index of a complete key, or -1 if its namespace or ID is absent.
   int FindLocal(const PointKey &key) const;

private:
   friend class PointNeighborSearch;
   const std::vector<std::uint64_t> &CoincidentSourceIds(const int *coordinate_order) const;
   mutable std::once_flag coordinates_mirror_init, ids_mirror_init;
   mutable Vector mirror_coordinates;
   mutable Array<std::uint64_t> mirror_ids;
   mutable std::once_flag duplicate_check;
   mutable std::vector<std::uint64_t> duplicate_ids;
   real_t largest_coordinate = 0;
   std::uint64_t point_namespace = 0;
   int dimension = 0;
   Array<std::uint64_t> ids;
   Vector coordinates;
   Array<int> attributes;
   std::vector<std::pair<std::uint64_t, int>> identity_to_local;
};

/** CloudInterior and CloudBoundary are specific to GenerateUnitBallCloud.
    A general PointSet can carry other attributes and assigns no universal
    meaning to the integer values 1 and 2. */
enum CloudAttribute : int { CloudInterior = 1, CloudBoundary = 2 };

/** Generate a point cloud for the unit disk (2D) or unit ball (3D).
    @param point_namespace Namespace for the generated point IDs.
    @param dimension Spatial dimension, either 2 or 3.
    @param inverse_spacing Positive number of interior lattice intervals per
           unit length along each axis, not a point count. For example, 4 gives
           nominal spacing h = 1/4; doubling it halves h. Boundary points are
           placed separately and need not be exactly h apart.
    @param perturbation_seed If provided, perturb each interior coordinate by
           at most 0.1h; otherwise leave the interior lattice unchanged. */
std::shared_ptr<const PointSet> GenerateUnitBallCloud(
   std::uint64_t point_namespace, int dimension, int inverse_spacing,
   std::optional<std::uint64_t> perturbation_seed = std::nullopt);

/// Matching means equal namespaced identity, never coincident coordinates alone.
enum class SelfPolicy
{
   Allow,   ///< A matching source competes normally with all other candidates.
   Exclude, ///< Omit the matching identity, but not other coincident points.
   Require  ///< Require and include a matching source with identical coordinates.
};

/// In the selected norm, Open uses distance < radius; Closed uses <= radius.
enum class RadiusBoundary { Open, Closed };

/// Supported host reference searches; none is a numerical stencil validator.
enum class SupportKind
{
   Nearest, ///< k nearest sources in Euclidean distance.
   Ball,    ///< Euclidean ball: disk in 2D, ball in 3D.
   Box      ///< Axis-aligned box with the same half-width on each axis.
};

/// Explicit search policy; only count or radius/boundary applies to a given kind.
struct SupportOptions
{
   SupportKind kind = SupportKind::Nearest;
   std::uint64_t count = 0;
   /// Ball radius or box half-width; unused for Nearest.
   real_t radius = 0;
   RadiusBoundary boundary = RadiusBoundary::Closed;
   SelfPolicy self = SelfPolicy::Allow;
   void Verify() const;
};

enum class SupportFailure { None, InsufficientCandidates, MissingSelf, NonFiniteDistance };
class PointNeighborSearch;
struct SupportSearchResult;

/** Immutable directed geometric CSR sharing query/source point ownership.
    Rows follow query storage order; columns are source-local indices. Each row
    is stored in persistent source-ID order, not distance or local-index order.
    This graph contains no DOFs, weights, numerical rank tests or MPI machinery. */
class SupportGraph
{
public:
   /** Validate and copy CSR, sorting each row by source identity.
       Repeated columns are rejected. Empty rows and empty sets are valid.
       Explicit source size includes unused trailing columns. MFEM_VERIFY
       enforces nonnull, dimension-compatible point sets and valid CSR. */
   SupportGraph(std::shared_ptr<const PointSet> query_points,
                std::shared_ptr<const PointSet> source_points,
                const Array<int> &offsets, const Array<int> &columns);

   /// Copy construction is allowed; existing objects cannot be replaced.
   SupportGraph(const SupportGraph &) = default;
   SupportGraph &operator=(const SupportGraph &) = delete;

   /** Construct supports by a serial brute-force reference search.
       Nearest candidates are ranked by Euclidean distance then persistent
       source ID. Ball uses Euclidean distance; Box uses the maximum absolute
       coordinate difference, giving an axis-aligned support with side length
       2*radius. Both shapes use the selected open/closed boundary rule.
       Require counts self within k, ahead of coincident nonself ties. Radius
       may be zero and must be finite and nonnegative for either shape.
       Required self outside an open zero-radius support fails. Insufficient
       nearest support never silently reduces k. Failures return a null graph
       and query diagnostics. Invalid policies, incompatible point sets,
       inconsistent required-self coordinates, and unrepresentable storage
       use MFEM_VERIFY. Use the overload taking a search to reuse an index. */
   static SupportSearchResult Build(std::shared_ptr<const PointSet> queries,
                                    std::shared_ptr<const PointSet> sources,
                                    const SupportOptions &options);
   /** Build ID-ordered CSR using an existing search. Radius rows are counted
       before filling the final table; custom traversals must be repeatable. */
   static SupportSearchResult Build(std::shared_ptr<const PointSet> queries,
                                    const PointNeighborSearch &search,
                                    const SupportOptions &options);

   /// Shared query owner; determines row identities and row order.
   const std::shared_ptr<const PointSet> &Queries() const { return queries; }
   /// Shared source owner; determines source identities and column indices.
   const std::shared_ptr<const PointSet> &Sources() const { return sources; }
   /// Number of query rows, including empty rows.
   int NumRows() const { return queries->Size(); }
   /// Explicit source size, including unused trailing columns.
   int NumColumns() const { return sources->Size(); }
   /// Number of CSR entries.
   int NumEntries() const { return connectivity.Size_of_connections(); }
   /// Read-only row offsets of length NumRows()+1.
   const int *RowOffsets() const { return connectivity.HostReadI(); }
   /// Read-only source-local columns, ordered by persistent ID within each row.
   const int *Columns() const { return connectivity.HostReadJ(); }

private:
   SupportGraph(std::shared_ptr<const PointSet> query_points,
                std::shared_ptr<const PointSet> source_points);
   std::shared_ptr<const PointSet> queries;
   std::shared_ptr<const PointSet> sources;
   Table connectivity;
};

/** Outcome of a geometric support search, not a generic validation status.
    Success owns a complete graph; failure never exposes a partial graph. */
struct SupportSearchResult
{
   /// Recoverable search outcomes for otherwise contract-valid input.
   using Failure = SupportFailure;

   /// Nonnull on success, including a successfully constructed empty graph.
   std::shared_ptr<const SupportGraph> graph;
   /// Reason for a null graph; None on success.
   Failure failure = Failure::None;
   /// Failed query's local index; -1 on success.
   int query_index = -1;
   /// Persistent failed-query identity; meaningful only on failure.
   PointKey query = {0, 0};
   /// Eligible sources found; partial count for NonFiniteDistance.
   int candidate_count = 0;
};

}
}

#endif
