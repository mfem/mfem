#ifndef MFEM_MESHFREE_FEM_POINT_SEARCH_HPP
#define MFEM_MESHFREE_FEM_POINT_SEARCH_HPP

#include "point_search.hpp"

namespace mfem
{
namespace meshfree
{

/** Host snapshot of physical nodal H1 samples, one per local scalar FE DOF.
    With discontinuous mesh coordinates, all occurrences of a shared DOF must
    map to the same position up to element-scale roundoff. The first position
    is retained; distinct periodic images are unsupported.
    The up-to-date conforming space and mesh are borrowed and must outlive this
    binding. A scalar DOF is a point ID only in the supplied numbering epoch.
    Notify raw mesh edits with NodesUpdated(); call Invalidate() before an
    untracked renumbering. Field values and vector-component ordering are not indexed. */
class H1PointSources
{
public:
   H1PointSources(const FiniteElementSpace &space, std::uint64_t point_namespace);
   H1PointSources(const H1PointSources &) = delete;
   H1PointSources &operator=(const H1PointSources &) = delete;
   bool IsCurrent() const;
   /// Retire this live binding. Already retained snapshots/searches remain historical.
   void Invalidate() { points.reset(); }
   /// Checked at retrieval. A retained snapshot remains valid as historical geometry.
   std::shared_ptr<const PointSet> Snapshot() const;
   /// Map a source-local search result to a current scalar DOF (then use DofToVDof).
   int ScalarDof(int source_index) const;

private:
   const FiniteElementSpace &space;
   const Mesh &mesh;
   const long mesh_sequence, nodes_sequence, space_sequence;
   const bool had_nodes;
   std::shared_ptr<const PointSet> points;
};

/** Physical queries on a volume quadrature space; stores one projected
    coordinate vector, not query IDs, neighbor lists or weights. The current
    space, its unchanged integration rules and mesh must outlive this binding.
    Reconstruct after moving query nodes; recreate the space after a topology
    change. Neither operation requires rebuilding an unchanged source index. */
class VolumeQuadratureQueries
{
public:
   explicit VolumeQuadratureQueries(QuadratureSpace &space);
   VolumeQuadratureQueries(const VolumeQuadratureQueries &) = delete;
   VolumeQuadratureQueries &operator=(const VolumeQuadratureQueries &) = delete;
   bool IsCurrent() const;

   /** Find neighbors in an immutable source snapshot. Input entries are flat
       quadrature ordinals (space.Offset(element) + iq). Result slots follow
       the order of these entries, including repeats; they hold source-local
       indices, not quadrature ordinals or DOFs. Only SelfPolicy::Allow applies. */
   void FindBatch(const PointNeighborSearch &search, const Array<int> &ordinals,
                  const SupportOptions &options, PointNeighborWorkspace &workspace,
                  PointNeighborBatch &result) const;
   /// Live FEM overload: also rejects stale H1 geometry/numbering or a different index snapshot.
   void FindBatch(const H1PointSources &sources, const PointNeighborSearch &search,
                  const Array<int> &ordinals, const SupportOptions &options,
                  PointNeighborWorkspace &workspace, PointNeighborBatch &result) const;

   /** Bounded snapshot search. first_slot and next_slot index the ordinals
       array, not the quadrature space; result slot zero corresponds to first_slot.
       Capacity, prefix and reuse rules match PointNeighborSearch::FindBatchBounded. */
   PointBatchStatus FindBatchBounded(const PointNeighborSearch &search, const Array<int> &ordinals,
                                     const SupportOptions &options, const PointNeighborLimits &limits,
                                     PointNeighborWorkspace &workspace, PointNeighborBatch &result,
                                     int first_slot = 0, PointBatchMode mode = PointBatchMode::All) const;
   /// Bounded live FEM search with the same snapshot checks as live FindBatch.
   PointBatchStatus FindBatchBounded(const H1PointSources &sources, const PointNeighborSearch &search,
                                     const Array<int> &ordinals, const SupportOptions &options,
                                     const PointNeighborLimits &limits, PointNeighborWorkspace &workspace,
                                     PointNeighborBatch &result, int first_slot = 0,
                                     PointBatchMode mode = PointBatchMode::All) const;

private:
   PointQueryView CheckedView() const;
   QuadratureSpace &space;
   const long mesh_sequence, nodes_sequence;
   const bool had_nodes;
   QuadratureFunction positions;
};

}
}
#endif
