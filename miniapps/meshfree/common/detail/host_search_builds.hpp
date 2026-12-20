#ifndef MFEM_MESHFREE_DETAIL_HOST_SEARCH_BUILDS_HPP
#define MFEM_MESHFREE_DETAIL_HOST_SEARCH_BUILDS_HPP

#include <cstdint>

namespace mfem
{
namespace meshfree
{
namespace detail
{

/// Calling-thread diagnostics. Count source-wide key/ordering passes, not query
/// ranking. A mirror upload is a nonempty device-invalid to device-valid read.
struct HostSearchBuilds
{
   std::uint64_t searches = 0, spatial_orders = 0, duplicate_sorts = 0;
   std::uint64_t key_builds = 0, mirror_packs = 0, mirror_uploads = 0;

   bool operator==(const HostSearchBuilds &other) const
   {
      return searches == other.searches && spatial_orders == other.spatial_orders &&
             duplicate_sorts == other.duplicate_sorts && key_builds == other.key_builds &&
             mirror_packs == other.mirror_packs && mirror_uploads == other.mirror_uploads;
   }
};

inline thread_local HostSearchBuilds host_search_builds;

}
}
}

#endif
