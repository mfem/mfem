#ifndef MFEM_MESHFREE_DETAIL_SEARCH_BACKENDS_HPP
#define MFEM_MESHFREE_DETAIL_SEARCH_BACKENDS_HPP

#include "../point_search.hpp"

namespace mfem
{
namespace meshfree
{
namespace detail
{

constexpr int DefaultMortonLeafCapacity = 8;
inline thread_local std::uint64_t morton_grid_cells_scanned = 0;

std::shared_ptr<const PointNeighborSearch> MakeMortonSearch(
   std::shared_ptr<const PointSet> sources,
   int leaf_capacity = DefaultMortonLeafCapacity);

struct TiledReplayStats
{
   int pages = 0;
   std::uint64_t coordinate_scalars = 0, corrected_indices = 0;
   std::uint64_t selection_bytes = 0, peak_page_bytes = 0, candidate_bytes = 0;

   static TiledReplayStats Get(const PointNeighborWorkspace &workspace);
   void Save(PointNeighborWorkspace &workspace) const;
};

std::shared_ptr<const PointNeighborSearch> MakeTiledPointSearch(
   std::shared_ptr<const PointSet> sources, PointNeighborSearch::Backend backend);

}
}
}

#endif
