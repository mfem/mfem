#include "point_set.hpp"
#include "point_search.hpp"
#include "detail/host_search_builds.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <vector>

namespace mfem
{
namespace meshfree
{

bool PointKey::operator==(const PointKey &other) const
{
   return point_namespace == other.point_namespace && id == other.id;
}

bool PointKey::operator<(const PointKey &other) const
{
   return std::tie(point_namespace, id) <
          std::tie(other.point_namespace, other.id);
}

PointSet::PointSet(std::uint64_t point_namespace, int dimension,
                   const Array<std::uint64_t> &ids, const Vector &coordinates,
                   const Array<int> *attributes)
   : point_namespace(point_namespace), dimension(dimension)
{
   MFEM_VERIFY(dimension == 2 || dimension == 3,
               "Point dimension must be two or three.");
   MFEM_VERIFY(ids.Size() <= std::numeric_limits<int>::max() / dimension,
               "Point coordinate storage exceeds int capacity.");
   MFEM_VERIFY(coordinates.Size() == ids.Size() * dimension &&
               (!attributes || attributes->Size() == ids.Size()),
               "Point data lengths do not agree.");
   const std::uint64_t *input_ids = ids.HostRead();
   const real_t *input_coordinates = coordinates.HostRead();
   std::vector<std::pair<std::uint64_t, int>> lookup;
   lookup.reserve(ids.Size());
   for (int local = 0; local < ids.Size(); ++local)
   {
      for (int component = 0; component < dimension; ++component)
      {
         MFEM_VERIFY(std::isfinite(
                        input_coordinates[dimension * local + component]),
                     "Nonfinite coordinate at point " << point_namespace
                     << ':' << input_ids[local] << ", local index " << local);
         largest_coordinate = std::max(largest_coordinate,
                                       std::abs(input_coordinates[dimension * local + component]));
      }
      lookup.emplace_back(input_ids[local], local);
   }
   std::sort(lookup.begin(), lookup.end());
   for (std::size_t entry = 1; entry < lookup.size(); ++entry)
   {
      MFEM_VERIFY(lookup[entry - 1].first != lookup[entry].first,
                  "Duplicate point ID " << point_namespace << ':'
                  << lookup[entry].first << ", local index "
                  << lookup[entry].second);
   }
   this->ids = ids;
   this->coordinates = coordinates;
   this->attributes.SetSize(ids.Size());
   if (attributes) { this->attributes = *attributes; }
   else { this->attributes = 0; }
   identity_to_local = std::move(lookup);
}

PointSet::PointSet(const PointSet &other)
   : largest_coordinate(other.largest_coordinate), point_namespace(other.point_namespace), dimension(other.dimension),
     ids(other.Size()), coordinates(other.coordinates.Size()),
     attributes(other.Size()), identity_to_local(other.identity_to_local)
{
   if (!Size()) { return; }
   std::copy_n(other.Ids(), Size(), ids.HostWrite());
   std::copy_n(other.Coordinates(), coordinates.Size(), coordinates.HostWrite());
   std::copy_n(other.Attributes(), Size(), attributes.HostWrite());
}

namespace
{

template <typename Buffer>
auto ReadPointMirror(const Buffer &host, Buffer &mirror, std::once_flag &init)
{
   std::call_once(init, [&]()
   {
      if (!host.Size()) { return; }
      mirror.SetSize(host.Size(), Device::GetHostMemoryType());
      std::copy_n(host.HostRead(), host.Size(), mirror.HostWrite());
      ++detail::host_search_builds.mirror_packs;
   });
   const bool resident = mirror.GetMemory().DeviceIsValid();
   const auto *data = mirror.Read();
   if (!resident && mirror.Size() && mirror.GetMemory().DeviceIsValid())
   { ++detail::host_search_builds.mirror_uploads; }
   return data;
}

}

const real_t *PointSet::DeviceCoordinates() const
{
   return ReadPointMirror(coordinates, mirror_coordinates, coordinates_mirror_init);
}

const std::uint64_t *PointSet::DeviceIds() const
{
   return ReadPointMirror(ids, mirror_ids, ids_mirror_init);
}

int PointSet::FindLocal(const PointKey &key) const
{
   if (key.point_namespace != point_namespace) { return -1; }
   const auto found = std::lower_bound(identity_to_local.begin(),
                                      identity_to_local.end(),
                                      std::make_pair(key.id, -1));
   return found != identity_to_local.end() && found->first == key.id ?
          found->second : -1;
}

namespace
{

std::int64_t NextJitter(std::uint64_t &state)
{
   state += 0x9e3779b97f4a7c15ULL;
   std::uint64_t word = state;
   word = (word ^ (word >> 30)) * 0xbf58476d1ce4e5b9ULL;
   word = (word ^ (word >> 27)) * 0x94d049bb133111ebULL;
   word ^= word >> 31;
   return static_cast<std::int64_t>(word >> 32) - (1LL << 31);
}

}

std::shared_ptr<const PointSet> GenerateUnitBallCloud(
   std::uint64_t point_namespace, int dimension, int inverse_spacing,
   std::optional<std::uint64_t> perturbation_seed)
{
   MFEM_VERIFY(dimension == 2 || dimension == 3,
               "Cloud dimension must be two or three.");
   MFEM_VERIFY(inverse_spacing > 0, "Inverse cloud spacing must be positive.");
   const int limit = inverse_spacing - 1;
   const std::int64_t width = 2LL * limit + 1;
   const int capacity = std::numeric_limits<int>::max() / dimension;
   int grid_size = 1;
   for (int axis = 0; axis < dimension; ++axis)
   {
      MFEM_VERIFY(width <= capacity / grid_size,
                  "Cloud coordinate storage exceeds int capacity.");
      grid_size *= static_cast<int>(width);
   }

   const double pi = std::acos(-1.0);
   const double boundary_size = std::ceil(dimension == 2 ?
                                          2*pi*inverse_spacing :
                                          4*pi*inverse_spacing*inverse_spacing);
   MFEM_VERIFY(boundary_size <= capacity - grid_size,
               "Cloud coordinate storage exceeds int capacity.");
   const int boundary_count = static_cast<int>(boundary_size);
   Vector coordinates(dimension * (grid_size + boundary_count));
   real_t *values = coordinates.HostWrite();
   int count = 0;
   std::uint64_t state = perturbation_seed.value_or(0);
   constexpr std::int64_t scale = 10LL << 31;
   const double denominator = static_cast<double>(inverse_spacing * scale);
   const int depth = dimension == 3 ? limit : 0;
   for (int ix = -limit; ix <= limit; ++ix)
   {
      for (int iy = -limit; iy <= limit; ++iy)
      {
         for (int iz = -depth; iz <= depth; ++iz)
         {
            if (ix*ix + iy*iy + iz*iz > limit*limit) { continue; }
            const int site[] = {ix, iy, iz};
            for (int axis = 0; axis < dimension; ++axis)
            {
               const auto jitter = perturbation_seed ? NextJitter(state) : 0;
               const double value = (site[axis]*scale + jitter) / denominator;
               values[count*dimension + axis] = static_cast<real_t>(value);
            }
            ++count;
         }
      }
   }

   const int interior_count = count;
   const double golden_angle = pi * (3 - std::sqrt(5.0));
   for (int boundary = 0; boundary < boundary_count; ++boundary, ++count)
   {
      const double angle = dimension == 2 ? 2*pi*boundary/boundary_count :
                           golden_angle*boundary;
      double radial = 1;
      if (dimension == 3)
      {
         const double height = 1 - (2.0*boundary + 1)/boundary_count;
         values[count*dimension + 2] = static_cast<real_t>(height);
         radial = std::sqrt(1 - height*height);
      }
      values[count*dimension] = static_cast<real_t>(radial*std::cos(angle));
      values[count*dimension + 1] = static_cast<real_t>(radial*std::sin(angle));
   }

   coordinates.SetSize(count * dimension);
   Array<std::uint64_t> ids(count);
   Array<int> attributes(count);
   for (int local = 0; local < count; ++local)
   {
      ids[local] = local;
      attributes[local] = local < interior_count ? CloudInterior :
                          CloudBoundary;
   }
   return std::make_shared<const PointSet>(point_namespace, dimension, ids,
                                          coordinates, &attributes);
}

namespace
{

void VerifyPointSets(const std::shared_ptr<const PointSet> &queries,
                     const std::shared_ptr<const PointSet> &sources)
{
   MFEM_VERIFY(queries && sources,
               "Both query and source point sets are required.");
   MFEM_VERIFY(queries->Dimension() == sources->Dimension(),
               "Query and source dimensions differ.");
   MFEM_VERIFY(queries->Size() < std::numeric_limits<int>::max(),
               "CSR row-offset storage exceeds int capacity.");
}

void OrderGraphRow(int *columns, int count, const std::uint64_t *source_ids, PointKey key)
{
   if (count < 2) { return; }
   std::sort(columns, columns + count, [source_ids](int left, int right)
   { return source_ids[left] < source_ids[right]; });
   MFEM_VERIFY(std::adjacent_find(columns, columns + count) == columns + count,
               "Duplicate CSR source at query " << key.point_namespace << ':' << key.id);
}

}

SupportGraph::SupportGraph(std::shared_ptr<const PointSet> query_points,
                           std::shared_ptr<const PointSet> source_points)
   : queries(std::move(query_points)), sources(std::move(source_points))
{
   VerifyPointSets(queries, sources);
}

SupportGraph::SupportGraph(
   std::shared_ptr<const PointSet> query_points,
   std::shared_ptr<const PointSet> source_points,
   const Array<int> &offsets, const Array<int> &columns)
   : SupportGraph(std::move(query_points), std::move(source_points))
{
   MFEM_VERIFY(offsets.Size() == queries->Size() + 1,
               "CSR requires one offset per row plus one.");
   const int *input_offsets = offsets.HostRead();
   const std::uint64_t *source_ids = sources->Ids();
   MFEM_VERIFY(input_offsets[0] == 0 &&
               input_offsets[queries->Size()] == columns.Size(),
               "CSR endpoint offsets are invalid.");
   for (int row = 0; row < queries->Size(); ++row)
   {
      MFEM_VERIFY(input_offsets[row] >= 0 &&
                  input_offsets[row + 1] >= input_offsets[row] &&
                  input_offsets[row + 1] <= columns.Size(),
                  "CSR offsets must be monotone and bounded; row " << row);
   }
   connectivity.SetDims(NumRows(), columns.Size());
   std::copy_n(input_offsets, offsets.Size(), connectivity.HostWriteI());
   int *output = connectivity.HostWriteJ();
   if (columns.Size()) { std::copy_n(columns.HostRead(), columns.Size(), output); }
   for (int row = 0; row < queries->Size(); ++row)
   {
      const PointKey row_key = queries->Key(row);
      for (int entry = input_offsets[row]; entry < input_offsets[row + 1];
           ++entry)
      {
         MFEM_VERIFY(output[entry] >= 0 && output[entry] < sources->Size(),
                     "Invalid CSR source index at query "
                     << row_key.point_namespace << ':' << row_key.id);
      }
      const int count = input_offsets[row+1] - input_offsets[row];
      if (count) { OrderGraphRow(output + input_offsets[row], count, source_ids, row_key); }
   }
}

SupportSearchResult SupportGraph::Build(
   std::shared_ptr<const PointSet> queries,
   std::shared_ptr<const PointSet> sources, const SupportOptions &options)
{
   VerifyPointSets(queries, sources);
   return Build(std::move(queries), *PointNeighborSearch::Create(std::move(sources)), options);
}

SupportSearchResult SupportGraph::Build(
   std::shared_ptr<const PointSet> queries,
   const PointNeighborSearch &search, const SupportOptions &options)
{
   auto graph = std::shared_ptr<SupportGraph>(new SupportGraph(queries, search.Sources()));
   options.Verify();
   const auto limit = std::uint64_t(std::numeric_limits<int>::max());
   MFEM_VERIFY(options.kind != SupportKind::Nearest || !queries->Size() ||
               options.count <= limit / queries->Size(), "Nearest-support storage exceeds int capacity.");
   auto &table = graph->connectivity;
   table.SetDims(queries->Size(), 0);
   int *counts = table.HostWriteI();
   std::uint64_t entries = 0;
   PointNeighborWorkspace workspace;
   for (int row = 0; row < queries->Size(); ++row)
   {
      const auto result = search.CollectGraphRow(*queries, row, options, workspace);
      if (result.failure != SupportFailure::None)
      { return {{}, result.failure, row, queries->Key(row), result.candidate_count}; }
      entries += result.candidate_count;
      MFEM_VERIFY(entries <= limit && entries <= std::numeric_limits<std::size_t>::max()/sizeof(int),
                  "Support CSR entries exceed int capacity at query " << queries->PointNamespace() << ':' << queries->Ids()[row]);
      counts[row] = result.candidate_count;
   }
   table.MakeJ();
   const int *offsets = table.HostReadI();
   int *columns = table.HostWriteJ();
   const auto *source_ids = search.Sources()->Ids();
   for (int row = 0; row < queries->Size(); ++row)
   {
      const int count = offsets[row+1] - offsets[row];
      int *output = count ? columns + offsets[row] : nullptr;
      const auto result = search.CollectGraphRow(*queries, row, options, workspace, output, count);
      if (result.failure != SupportFailure::None)
      { return {{}, result.failure, row, queries->Key(row), result.candidate_count}; }
      OrderGraphRow(output, count, source_ids, queries->Key(row));
   }
   return {std::move(graph)};
}

}
}
