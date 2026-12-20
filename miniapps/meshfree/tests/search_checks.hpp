#ifndef MFEM_MESHFREE_TESTS_SEARCH_CHECKS_HPP
#define MFEM_MESHFREE_TESTS_SEARCH_CHECKS_HPP

#include "../common/point_search.hpp"
#include <algorithm>
#include <vector>

namespace mfem::meshfree::testing
{
inline bool SameBatch(const PointNeighborBatch &left, const PointNeighborBatch &right)
{
   const auto same = [](const auto &first, const auto &second)
   {
      if (first.Size() != second.Size()) { return false; }
      if (!first.Size()) { return true; }
      const auto *values = first.HostRead();
      return std::equal(values, values + first.Size(), second.HostRead());
   };
   return left.stride == right.stride && same(left.offsets, right.offsets) &&
          same(left.failures, right.failures) && same(left.candidate_counts, right.candidate_counts) &&
          same(left.source_indices, right.source_indices);
}

inline bool VerifyGraph(const SupportGraph &graph, const SupportOptions &options,
                        const PointNeighborSearch &brute)
{
   const auto *offsets = graph.RowOffsets(), *columns = graph.Columns();
   const auto *ids = graph.Sources()->Ids();
   int total = 0;
   for (int row = 0; row < graph.NumRows(); ++row)
   {
      const auto expected = brute.Find(*graph.Queries(), row, options);
      if (expected.failure != SupportFailure::None || offsets[row] != total ||
          offsets[row+1] > graph.NumEntries() || offsets[row+1] - total != expected.candidate_count)
      { return false; }
      std::vector<int> indices;
      for (const auto &neighbor : expected.neighbors) { indices.push_back(neighbor.source_index); }
      std::sort(indices.begin(), indices.end(), [ids](int left, int right) { return ids[left] < ids[right]; });
      for (int index : indices) { if (columns[total++] != index) { return false; } }
   }
   return total == graph.NumEntries();
}

inline std::uint64_t GraphHash(const SupportGraph &graph)
{
   std::uint64_t hash = 14695981039346656037ULL;
   const auto mix = [&](int value) { hash = (hash ^ std::uint32_t(value))*1099511628211ULL; };
   const auto *offsets = graph.RowOffsets(), *columns = graph.Columns();
   for (int row = 0; row <= graph.NumRows(); ++row) { mix(offsets[row]); }
   for (int entry = 0; entry < graph.NumEntries(); ++entry) { mix(columns[entry]); }
   return hash;
}
}

#endif
