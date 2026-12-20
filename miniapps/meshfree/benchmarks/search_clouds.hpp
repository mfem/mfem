#ifndef MFEM_MESHFREE_BENCHMARK_SEARCH_CLOUDS_HPP
#define MFEM_MESHFREE_BENCHMARK_SEARCH_CLOUDS_HPP

#include "../common/point_set.hpp"

namespace mfem::meshfree::benchmark
{
enum class Cloud { Regular, Jittered, Clustered, Anisotropic, Sparse };

inline const char *Name(Cloud cloud)
{
   switch (cloud)
   {
      case Cloud::Regular: return "regular";
      case Cloud::Jittered: return "jittered";
      case Cloud::Clustered: return "clustered";
      case Cloud::Anisotropic: return "anisotropic";
      case Cloud::Sparse: return "sparse";
   }
   return "unknown";
}

inline real_t Spacing(Cloud cloud) { return cloud == Cloud::Clustered ? real_t(0.25) : real_t(1); }

inline std::shared_ptr<const PointSet> MakeSources(int dim, Cloud cloud, int size_level)
{
   const int side = (dim == 2 ? 32 : 8) << (size_level + 1), block = side / 4;
   const int count = side * side * (dim == 2 ? 1 : side);
   Array<std::uint64_t> ids(count);
   Vector coordinates(count * dim);
   for (int local = 0; local < count; ++local)
   {
      const int ordinal = (4051 * local + 17) % count;
      ids[local] = (std::uint64_t(1) << 54) + count - ordinal;
      int digits = ordinal;
      for (int axis = 0; axis < dim; ++axis, digits /= side)
      {
         const int digit = digits % side;
         real_t position = digit - side / 2;
         const real_t jitter = real_t((29 * ordinal + 13 * axis) % 17 - 8) / 64;
         if (cloud == Cloud::Jittered) { position += jitter; }
         if (cloud == Cloud::Anisotropic && axis > 0) { position *= axis == 1 ? real_t(1./32) : real_t(1./8); }
         if (cloud == Cloud::Clustered || cloud == Cloud::Sparse)
         {
            const int separation = cloud == Cloud::Sparse ? 512 : block + 3;
            position = (digit / block - 2) * separation + Spacing(cloud) * (digit % block + (cloud == Cloud::Clustered ? jitter : 0));
         }
         coordinates[dim * local + axis] = position;
      }
   }
   return std::make_shared<const PointSet>(1, dim, ids, coordinates);
}

inline Vector MakeQueries(const PointSet &sources, Cloud cloud, bool hole, int count, int phase = 0)
{
   const int dim = sources.Dimension();
   Vector coordinates(dim * count);
   for (int slot = 0; slot < count; ++slot)
   {
      const int anchor = (2017 * slot + 131 * phase + 37) % sources.Size();
      for (int axis = 0; axis < dim; ++axis)
      {
         const real_t offset = Spacing(cloud) * ((13 * slot + 17 * axis + 11 * phase + 7) % 41 - 20) / 64;
         const real_t center = hole && axis == 0 ? -256 : sources.Coordinates()[dim * anchor + axis];
         coordinates[dim * slot + axis] = center + offset;
      }
   }
   return coordinates;
}

}

#endif
