#include "detail/search_backends.hpp"
#include "detail/host_search_builds.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace mfem
{
namespace meshfree
{
namespace
{

constexpr unsigned axis_bins = 1u << MortonSourceOrder::AxisBits;

std::uint64_t Spread21(std::uint64_t bits)
{
   bits = (bits | (bits << 32)) & 0x001f00000000ffffULL;
   bits = (bits | (bits << 16)) & 0x001f0000ff0000ffULL;
   bits = (bits | (bits <<  8)) & 0x100f00f00f00f00fULL;
   bits = (bits | (bits <<  4)) & 0x10c30c30c30c30c3ULL;
   return (bits | (bits <<  2)) & 0x1249249249249249ULL;
}

void BoundMortonRange(const MortonSourceOrder &order, int begin, int end,
                      std::array<real_t, 3> &lo, std::array<real_t, 3> &hi)
{
   const auto *points = order.Sources()->Coordinates();
   const int dimension = order.Sources()->Dimension();
   const int *indices = order.SourceIndices();
   std::copy_n(points + dimension*indices[begin], dimension, lo.begin());
   hi = lo;
   for (int slot = begin + 1; slot < end; ++slot)
   {
      const auto *point = points + dimension*indices[slot];
      for (int axis = 0; axis < dimension; ++axis)
      {
         lo[axis] = std::min(lo[axis], point[axis]);
         hi[axis] = std::max(hi[axis], point[axis]);
      }
   }
}

}

std::shared_ptr<const MortonSourceOrder> MortonSourceOrder::Build(std::shared_ptr<const PointSet> sources)
{
   return std::shared_ptr<const MortonSourceOrder>(new MortonSourceOrder(std::move(sources)));
}

MortonSourceOrder::MortonSourceOrder(std::shared_ptr<const PointSet> points) : sources(std::move(points))
{
   MFEM_VERIFY(sources, "Morton ordering requires a source point set.");
   const int count = Size(), dimension = sources->Dimension();
   if (!count) { return; }
   const auto *coordinates = sources->Coordinates();
   std::copy_n(coordinates, dimension, lo.begin());
   hi = lo;
   for (int local = 1; local < count; ++local)
   {
      for (int axis = 0; axis < dimension; ++axis)
      {
         const double value = coordinates[local*dimension + axis];
         lo[axis] = std::min(lo[axis], value);
         hi[axis] = std::max(hi[axis], value);
      }
   }
   ++detail::host_search_builds.key_builds;
   std::vector<std::uint64_t> local_keys(count);
   for (int local = 0; local < count; ++local) { local_keys[local] = KeyFor(coordinates + local*dimension); }
   source_indices.resize(count);
   std::iota(source_indices.begin(), source_indices.end(), 0);
   const auto *ids = sources->Ids();
   if (count > 1) { ++detail::host_search_builds.spatial_orders; }
   std::sort(source_indices.begin(), source_indices.end(), [&](int left, int right)
   { return local_keys[left] != local_keys[right] ? local_keys[left] < local_keys[right] : ids[left] < ids[right]; });
   keys.resize(count);
   std::transform(source_indices.begin(), source_indices.end(), keys.begin(), [&](int local) { return local_keys[local]; });
}

std::uint64_t MortonSourceOrder::KeyFor(const real_t *point) const
{
   std::uint64_t key = 0;
   for (int axis = 0; axis < sources->Dimension(); ++axis)
   {
      const double value = point[axis];
      if (lo[axis] == hi[axis] || value <= lo[axis]) { continue; }
      unsigned bin = axis_bins - 1;
      if (value < hi[axis])
      {
         constexpr double half_max = std::numeric_limits<double>::max() / 2;
         const double scale = (lo[axis] < -half_max || hi[axis] > half_max) ? 0.5 : 1.0;
         const double origin = lo[axis] * scale, width = hi[axis] * scale - origin;
         const double unit = (value * scale - origin) / width;
         bin = std::min(unsigned(unit * axis_bins), bin);
      }
      key |= Spread21(bin) << axis;
   }
   return key;
}

std::uint64_t MortonSourceOrder::HostIndexBytes() const
{
   return std::uint64_t(keys.capacity()) * sizeof(std::uint64_t) + std::uint64_t(source_indices.capacity()) * sizeof(int);
}

namespace detail
{

struct MortonNode
{
   std::array<real_t, 3> lo{}, hi{};
   int left = -1, right = -1, begin = 0, end = 0;
};

struct MortonTree
{
   MortonTree(std::shared_ptr<const PointSet> sources, int leaf_capacity);
   MortonTree(std::shared_ptr<const MortonSourceOrder> order, int leaf_capacity);
   std::vector<MortonNode> nodes;
   const int *SourceIndices() const { return order ? order->SourceIndices() : indices.data(); }
   std::uint64_t Bytes() const;

private:
   struct Builder;
   const std::shared_ptr<const MortonSourceOrder> order;
   std::vector<int> indices;
};

struct MortonTree::Builder
{
   const MortonSourceOrder &order;
   const int leaf_capacity;
   std::vector<MortonNode> &nodes;
   const std::uint64_t *keys;

   Builder(const MortonSourceOrder &order, int capacity, std::vector<MortonNode> &output)
      : order(order), leaf_capacity(capacity), nodes(output), keys(order.Keys())
   {
      MFEM_VERIFY(capacity > 0, "Morton leaf capacity must be positive.");
      if (order.Size()) { Append(0, order.Size()); }
   }

   int Append(int begin, int end)
   {
      MFEM_VERIFY(nodes.size() < std::numeric_limits<int>::max(), "Too many Morton nodes.");
      const int parent = static_cast<int>(nodes.size());
      nodes.emplace_back();
      nodes[parent].begin = begin;
      nodes[parent].end = end;
      if (end - begin <= leaf_capacity)
      {
         BoundMortonRange(order, begin, end, nodes[parent].lo, nodes[parent].hi);
         return parent;
      }
      const auto first = keys[begin], last = keys[end - 1];
      int split = begin + (end - begin) / 2;
      if (first != last)
      {
         const auto shares_first_prefix = [=](std::uint64_t key) { return (key ^ first) < (key ^ last); };
         split = static_cast<int>(std::partition_point(keys + begin, keys + end, shares_first_prefix) - keys);
      }
      const int left = Append(begin, split);
      const int right = Append(split, end);
      auto &node = nodes[parent];
      node.left = left;
      node.right = right;
      for (int axis = 0; axis < order.Sources()->Dimension(); ++axis)
      {
         node.lo[axis] = std::min(nodes[left].lo[axis], nodes[right].lo[axis]);
         node.hi[axis] = std::max(nodes[left].hi[axis], nodes[right].hi[axis]);
      }
      return parent;
   }
};

MortonTree::MortonTree(std::shared_ptr<const PointSet> sources, int leaf_capacity)
{
   MortonSourceOrder temporary(std::move(sources));
   Builder(temporary, leaf_capacity, nodes);
   indices = std::move(temporary.source_indices);
}

MortonTree::MortonTree(std::shared_ptr<const MortonSourceOrder> shared_order, int leaf_capacity)
   : order(std::move(shared_order))
{
   Builder(*order, leaf_capacity, nodes);
}

std::uint64_t MortonTree::Bytes() const
{
   return std::uint64_t(nodes.capacity()) * sizeof(MortonNode) +
          std::uint64_t(indices.capacity()) * sizeof(int);
}

namespace
{

long double EstimatedBoxDistanceSquared(const MortonNode &node,
                                       const real_t *center, int dimension)
{
   long double squared = 0;
   for (int axis = 0; axis < dimension; ++axis)
   {
      const real_t closest = std::clamp(center[axis], node.lo[axis], node.hi[axis]);
      const long double gap = static_cast<long double>(center[axis]) - closest;
      squared += gap * gap;
   }
   return squared;
}

class MortonPointSearch final : public PointNeighborSearch
{
public:
   MortonPointSearch(std::shared_ptr<const PointSet> sources, int leaf_capacity)
      : PointNeighborSearch(sources), tree(std::move(sources), leaf_capacity) { }
   MortonPointSearch(std::shared_ptr<const MortonSourceOrder> order, int leaf_capacity)
      : PointNeighborSearch(order->Sources()), tree(std::move(order), leaf_capacity) { }

   std::uint64_t HostIndexBytes() const override { return tree.Bytes(); }

private:
   const MortonTree tree;

   void Visit(Query &query) const override
   {
      if (tree.nodes.empty()) { return; }
      const bool nearest = query.Kind() == SupportKind::Nearest;
      const real_t *center = query.Center();
      const int *indices = tree.SourceIndices();
      const int dimension = Sources()->Dimension();
      std::array<int, 64> stack;
      stack[0] = 0;
      int pending = 1, visited = 0, candidates = 0;
      while (pending)
      {
         const MortonNode &node = tree.nodes[stack[--pending]];
         ++visited;
         if (!query.MayVisitBox(node.lo.data(), node.hi.data())) { continue; }

         if (node.left < 0 || pending + 2 > int(stack.size()))
         {
            if (node.left >= 0) { query.RecordMortonWork(0, 0, true); }
            candidates += node.end - node.begin;
            for (int slot = node.begin; slot < node.end; ++slot)
            { query.Consider(indices[slot]); }
            continue;
         }

         int first = node.left, second = node.right;
         if (nearest &&
             EstimatedBoxDistanceSquared(tree.nodes[second], center, dimension) <
             EstimatedBoxDistanceSquared(tree.nodes[first], center, dimension))
         { std::swap(first, second); }
         stack[pending++] = second;
         stack[pending++] = first;
      }
      query.RecordMortonWork(visited, candidates);
   }
};

}

std::shared_ptr<const PointNeighborSearch> MakeMortonSearch(
   std::shared_ptr<const PointSet> sources, int leaf_capacity)
{
   return std::make_shared<MortonPointSearch>(std::move(sources), leaf_capacity);
}

class MortonGridSearch final : public PointNeighborSearch
{
   struct Cell
   {
      std::uint64_t prefix;
      int begin, end;
      std::array<real_t, 3> lo{}, hi{};
   };
   struct Group
   {
      int begin, end;
      std::array<real_t, 3> lo, hi;
   };
   const std::shared_ptr<const MortonSourceOrder> order;
   const int shift;
   std::vector<Cell> cells;
   std::vector<Group> groups;

public:
   MortonGridSearch(std::shared_ptr<const MortonSourceOrder> shared_order, int bits_per_axis)
      : PointNeighborSearch(shared_order->Sources()), order(std::move(shared_order)),
        shift(3 * (MortonSourceOrder::AxisBits - bits_per_axis))
   {
      const auto *keys = order->Keys();
      for (int begin = 0; begin < order->Size(); )
      {
         const auto prefix = keys[begin] >> shift;
         int end = begin + 1;
         while (end < order->Size() && (keys[end] >> shift) == prefix) { ++end; }
         cells.push_back({prefix, begin, end});
         BoundMortonRange(*order, begin, end, cells.back().lo, cells.back().hi);
         begin = end;
      }
      BuildGroups(bits_per_axis);
   }

   int OccupiedCellCount() const override { return int(cells.size()); }
   std::uint64_t HostIndexBytes() const override
   { return std::uint64_t(cells.capacity()) * sizeof(Cell) + std::uint64_t(groups.capacity()) * sizeof(Group); }

private:
   void BuildGroups(int depth)
   {
      const int dimension = Sources()->Dimension();
      const unsigned squared_fanout = 1u << (2 * dimension);
      int group_depth = 0;
      for (auto count = cells.size(); count >= squared_fanout; count /= squared_fanout) { ++group_depth; }
      if (!group_depth) { return; }
      const int drop_bits = 3 * (depth - group_depth);
      for (int begin = 0; begin < OccupiedCellCount(); )
      {
         const auto prefix = cells[begin].prefix >> drop_bits;
         Group group{begin, begin + 1, cells[begin].lo, cells[begin].hi};
         while (group.end < OccupiedCellCount() && (cells[group.end].prefix >> drop_bits) == prefix)
         {
            const auto &cell = cells[group.end++];
            for (int axis = 0; axis < dimension; ++axis)
            {
               group.lo[axis] = std::min(group.lo[axis], cell.lo[axis]);
               group.hi[axis] = std::max(group.hi[axis], cell.hi[axis]);
            }
         }
         groups.push_back(group);
         begin = group.end;
      }
   }

   void Visit(Query &query) const override
   {
      if (cells.empty()) { return; }
      const int *indices = order->SourceIndices();
      const auto visit = [&](const Cell &cell)
      {
         query.RecordGridWork(cell.end - cell.begin);
         for (int slot = cell.begin; slot < cell.end; ++slot) { query.Consider(indices[slot]); }
      };
      const Cell *seed = nullptr;
      const Group *seed_group = nullptr;
      int scanned = 0;
      const auto scan_cells = [&](int begin, int end)
      {
         scanned += end - begin;
         for (int slot = begin; slot < end; ++slot)
         {
            const auto &cell = cells[slot];
            if (&cell != seed && query.MayVisitBox(cell.lo.data(), cell.hi.data())) { visit(cell); }
         }
      };
      if (query.Kind() == SupportKind::Nearest)
      {
         const auto home = order->KeyFor(query.Center()) >> shift;
         const auto found = std::lower_bound(cells.begin(), cells.end(), home,
                                             [](const Cell &cell, std::uint64_t prefix) { return cell.prefix < prefix; });
         seed = found == cells.end() ? &cells.back() : &*found;
         visit(*seed);
         if (!groups.empty() && !query.HasNearestCutoff())
         {
            const int seed_slot = int(seed - cells.data());
            seed_group = &*std::partition_point(groups.begin(), groups.end(),
                                                [seed_slot](const Group &group) { return group.end <= seed_slot; });
            scan_cells(seed_group->begin, seed_group->end);
         }
      }
      if (groups.empty()) { scan_cells(0, OccupiedCellCount()); }
      for (const auto &group : groups)
      {
         if (&group != seed_group && query.MayVisitBox(group.lo.data(), group.hi.data()))
         { scan_cells(group.begin, group.end); }
      }
      morton_grid_cells_scanned += scanned;
   }
};

}

std::shared_ptr<const PointNeighborSearch> PointNeighborSearch::CreateMortonLBVH(
   std::shared_ptr<const MortonSourceOrder> order)
{
   MFEM_VERIFY(order, "A Morton source order is required.");
   return std::make_shared<detail::MortonPointSearch>(std::move(order), detail::DefaultMortonLeafCapacity);
}

std::shared_ptr<const PointNeighborSearch> PointNeighborSearch::CreateMortonGrid(
   std::shared_ptr<const MortonSourceOrder> order, int bits_per_axis)
{
   MFEM_VERIFY(order, "A Morton source order is required.");
   MFEM_VERIFY(bits_per_axis >= 0 && bits_per_axis <= MortonSourceOrder::AxisBits,
               "Morton grid depth must be between 0 and 21.");
   return std::make_shared<detail::MortonGridSearch>(std::move(order), bits_per_axis);
}

}
}
