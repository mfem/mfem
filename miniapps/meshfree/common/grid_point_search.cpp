#include "point_search.hpp"
#include "detail/host_search_builds.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <map>

namespace mfem
{
namespace meshfree
{
namespace
{

using GridKey = std::array<std::int64_t, 3>;

struct UniformGridData
{
   explicit UniformGridData(const PointSet &sources, real_t width);
   bool Locate(const real_t *point, GridKey &key) const;

   const int dimension;
   std::vector<GridKey> keys;
   std::vector<int> offsets, indices;

   std::uint64_t Bytes() const
   {
      std::uint64_t bytes = std::uint64_t(keys.capacity())*sizeof(GridKey) +
                            (std::uint64_t(offsets.capacity()) + indices.capacity())*sizeof(int);
      for (const auto &bins : axes) { bytes += std::uint64_t(bins.capacity())*sizeof(Bin); }
      return bytes;
   }

   int FindCell(const GridKey &key) const
   {
      const auto found = std::lower_bound(keys.begin(), keys.end(), key);
      return found != keys.end() && *found == key ? int(found - keys.begin()) : -1;
   }

   template<class Query> void VisitCell(int cell, Query &query) const
   {
      query.RecordGridWork(offsets[cell+1] - offsets[cell]);
      for (int slot = offsets[cell]; slot < offsets[cell+1]; ++slot) { query.Consider(indices[slot]); }
   }

   template<class Query> void ScanOutside(Query &query, const GridKey &lo, const GridKey &hi) const
   {
      query.RecordGridWork(0, true);
      for (int cell = 0; cell < int(keys.size()); ++cell)
      {
         const auto &key = keys[cell];
         bool inside = true;
         for (int axis = 0; axis < dimension; ++axis)
         { inside &= lo[axis] <= key[axis] && key[axis] <= hi[axis]; }
         if (!inside) { VisitCell(cell, query); }
      }
   }

   template<class Query> bool ReachableBox(Query &query, GridKey &lo, GridKey &hi) const
   {
      lo = hi = {};
      for (int axis = 0; axis < dimension; ++axis)
      {
         const auto &bins = axes[axis];
         const real_t center = query.Center()[axis];
         const auto first = std::partition_point(bins.begin(), bins.end(), [&](const Bin &bin)
         { return bin.high < center && !query.MayCrossPlane(axis, bin.high); });
         const auto end = std::partition_point(first, bins.end(), [&](const Bin &bin)
         { return bin.low <= center || query.MayCrossPlane(axis, bin.low); });
         if (first == end) { return false; }
         lo[axis] = first->key;
         hi[axis] = std::prev(end)->key;
      }
      return true;
   }

private:
   struct Bin { std::int64_t key; real_t low, high; };
   const real_t width;
   std::array<std::vector<Bin>, 3> axes;
};

bool UniformGridData::Locate(const real_t *point, GridKey &key) const
{
   constexpr std::int64_t limit = std::int64_t{1} << 50;
   key = {};
   for (int axis = 0; axis < dimension; ++axis)
   {
      const double quotient = double(point[axis]) / width;
      if (!(quotient >= -limit && quotient <= limit)) { return false; }
      const double integral = std::floor(quotient);
      key[axis] = static_cast<std::int64_t>(integral);
      if (quotient == integral && std::fma(-integral, double(width), double(point[axis])) < 0)
      { --key[axis]; }
      if (key[axis] < -limit) { return false; }
   }
   return true;
}

UniformGridData::UniformGridData(const PointSet &sources, real_t width)
   : dimension(sources.Dimension()), width(width)
{
   MFEM_VERIFY(std::isfinite(width) && width > 0, "Grid cell width must be finite and positive.");
   struct Entry { GridKey key; int source; };
   std::vector<Entry> entries(sources.Size());
   const real_t *points = sources.Coordinates();
   if (!entries.empty()) { ++detail::host_search_builds.key_builds; }
   for (int local = 0; local < sources.Size(); ++local)
   {
      if (!Locate(points + local*dimension, entries[local].key)) { return; }
      entries[local].source = local;
   }
   const auto *ids = sources.Ids();
   if (entries.size() > 1) { ++detail::host_search_builds.spatial_orders; }
   std::sort(entries.begin(), entries.end(), [ids](const Entry &left, const Entry &right)
   { return left.key != right.key ? left.key < right.key : ids[left.source] < ids[right.source]; });

   std::array<std::map<std::int64_t, std::pair<real_t, real_t>>, 3> extrema;
   indices.reserve(entries.size());
   for (const auto &entry : entries)
   {
      if (keys.empty() || entry.key != keys.back())
      {
         keys.push_back(entry.key);
         offsets.push_back(int(indices.size()));
      }
      indices.push_back(entry.source);
      for (int axis = 0; axis < dimension; ++axis)
      {
         const real_t component = points[entry.source*dimension+axis];
         auto &bounds = extrema[axis].try_emplace(entry.key[axis], component, component).first->second;
         bounds.first = std::min(bounds.first, component);
         bounds.second = std::max(bounds.second, component);
      }
   }
   offsets.push_back(int(indices.size()));
   for (int axis = 0; axis < dimension; ++axis)
   {
      axes[axis].reserve(extrema[axis].size());
      for (const auto &bin : extrema[axis])
      { axes[axis].push_back({bin.first, bin.second.first, bin.second.second}); }
   }
}

template<class Query>
void VisitGridRanges(const UniformGridData &grid, Query &query)
{
   GridKey seeded_lo{1, 1, 1}, seeded_hi{};
   const auto seeded = [&](const GridKey &key)
   {
      for (int axis = 0; axis < grid.dimension; ++axis)
      {
         if (key[axis] < seeded_lo[axis] || key[axis] > seeded_hi[axis]) { return false; }
      }
      return true;
   };
   std::size_t probes = 0, visited = 0;
   const auto visit_box = [&](const GridKey &lo, const GridKey &hi)
   {
      if (seeded(lo) && seeded(hi)) { return; }
      ++probes;
      const auto end = std::upper_bound(grid.keys.begin(), grid.keys.end(), hi);
      auto next = std::lower_bound(grid.keys.begin(), end, lo);
      while (next != end)
      {
         const auto cell = next++;
         ++probes;
         int axis = 0;
         while (axis < grid.dimension && lo[axis] <= (*cell)[axis] && (*cell)[axis] <= hi[axis])
         { ++axis; }
         GridKey jump = *cell;
         if (axis == grid.dimension)
         {
            if (!seeded(*cell))
            {
               grid.VisitCell(int(cell - grid.keys.begin()), query);
               ++visited;
               continue;
            }
            jump[axis-1] = seeded_hi[axis-1] + 1;
         }
         else
         {
            if ((*cell)[axis] > hi[axis])
            {
               if (axis == 0) { break; }
               ++jump[axis-1];
            }
            std::copy(lo.begin() + axis, lo.end(), jump.begin() + axis);
         }
         if (next != end && *next < jump) { next = std::lower_bound(next + 1, end, jump); }
      }
   };

   if (query.Kind() == SupportKind::Nearest)
   {
      GridKey home;
      if (!grid.Locate(query.Center(), home))
      {
         grid.ScanOutside(query, seeded_lo, seeded_hi);
         return;
      }
      const int cell = grid.FindCell(home);
      if (cell >= 0) { grid.VisitCell(cell, query); ++visited; }
      seeded_lo = seeded_hi = home;
      for (std::int64_t radius = 1; !query.HasNearestCutoff(); radius *= 2)
      {
         if (visited == grid.keys.size()) { return; }
         if (probes >= grid.keys.size())
         {
            grid.ScanOutside(query, seeded_lo, seeded_hi);
            return;
         }
         GridKey lo = home, hi = home;
         for (int axis = 0; axis < grid.dimension; ++axis)
         {
            lo[axis] -= radius;
            hi[axis] += radius;
         }
         visit_box(lo, hi);
         seeded_lo = lo;
         seeded_hi = hi;
      }
      if (visited == grid.keys.size()) { return; }
   }

   GridKey lo, hi;
   if (grid.ReachableBox(query, lo, hi)) { visit_box(lo, hi); }
}

class GridPointSearch final : public PointNeighborSearch
{
public:
   GridPointSearch(std::shared_ptr<const PointSet> sources, real_t width)
      : PointNeighborSearch(sources), grid(*sources, width) { }
   int OccupiedCellCount() const override { return int(grid.keys.size()); }
   std::uint64_t HostIndexBytes() const override { return grid.Bytes(); }

private:
   const UniformGridData grid;
   void Visit(Query &query) const override
   {
      if (grid.keys.empty())
      {
         const int size = Sources()->Size();
         query.RecordGridWork(size, size != 0);
         for (int local = 0; local < size; ++local) { query.Consider(local); }
         return;
      }
      VisitGridRanges(grid, query);
   }
};

}

std::shared_ptr<const PointNeighborSearch> PointNeighborSearch::CreateGrid(
   std::shared_ptr<const PointSet> sources, real_t cell_width)
{
   return std::make_shared<GridPointSearch>(std::move(sources), cell_width);
}

}
}
