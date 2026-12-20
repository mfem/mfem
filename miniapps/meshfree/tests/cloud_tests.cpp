#include "meshfree_tests.hpp"
#include "../common/point_set.hpp"
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <ostream>

namespace mfem
{
namespace meshfree
{
namespace
{

struct CloudCase
{
   int dimension, inverse_spacing, interior, boundary;
   std::uint64_t checksums[3];
};

constexpr CloudCase cases[] =
{
   {2, 4, 29, 26,
      {0x30b14aed3ef7c674ULL, 0xf681f94a26ad1f8fULL, 0xb53765e44567a1cdULL}},
   {2, 6, 81, 38,
      {0x98db8c163b7616a4ULL, 0x6d8ac731de73f33bULL, 0x877183f519367f21ULL}},
   {2, 8, 149, 51,
      {0x0043fca4ed1ebd5eULL, 0xfb8cc660972e12fcULL, 0xfca84484a146e29fULL}},
   {2, 12, 377, 76,
      {0x524a0f1439438271ULL, 0x05ebf9809bc4f4adULL, 0x341539a0d66df000ULL}},
   {3, 4, 123, 202,
      {0x14b2ef4bc3c89916ULL, 0x7e95d8df723c5d96ULL, 0x62a6cb7bb44a0b2aULL}},
   {3, 6, 515, 453,
      {0xbbba01e94d7eda2fULL, 0x01412469711bb561ULL, 0x847761b37226280dULL}},
   {3, 8, 1419, 805,
      {0xe4933dd4be45d185ULL, 0x4bc540fba38b3250ULL, 0x987451dc13f51503ULL}},
   {3, 12, 5575, 1810,
      {0x939cd3c1e3d44783ULL, 0xad0de8b7eeb2e7d7ULL, 0x656c50981cf63781ULL}}
};

std::uint64_t CoordinateChecksum(const PointSet &cloud)
{
   std::uint64_t hash = 0xcbf29ce484222325ULL;
   const real_t *coordinates = cloud.Coordinates();
   for (int index = 0; index < cloud.Size()*cloud.Dimension(); ++index)
   {
      const float canonical = static_cast<float>(coordinates[index]);
      const auto rounded = std::lround(canonical*0x1p20);
      const auto bits = static_cast<std::uint32_t>(rounded);
      for (int shift = 0; shift < 32; shift += 8)
      {
         hash = (hash ^ ((bits >> shift) & 0xffu)) * 0x100000001b3ULL;
      }
   }
   return hash;
}

bool CheckGeometry(const CloudCase &test, const PointSet &cloud,
                   const PointSet &regular, std::ostream &out)
{
   const double tolerance = 8 * std::numeric_limits<real_t>::epsilon();
   const real_t *values = cloud.Coordinates();
   const real_t *sites = regular.Coordinates();
   for (int local = 0; local < cloud.Size(); ++local)
   {
      const bool interior = local < test.interior;
      const int attribute = interior ? CloudInterior : CloudBoundary;
      bool valid = cloud.Attributes()[local] == attribute &&
                   cloud.Ids()[local] == static_cast<std::uint64_t>(local) &&
                   cloud.Key(local) == regular.Key(local) &&
                   cloud.FindLocal(cloud.Key(local)) == local;
      double radius_squared = 0;
      int lattice_radius_squared = 0;
      for (int axis = 0; axis < test.dimension; ++axis)
      {
         const int index = local*test.dimension + axis;
         const double value = values[index];
         radius_squared += value*value;
         if (interior)
         {
            const int lattice = std::lround(double(sites[index]) *
                                            test.inverse_spacing);
            lattice_radius_squared += lattice*lattice;
            const double expected = double(lattice)/test.inverse_spacing;
            valid &= std::abs(sites[index] - expected) <= tolerance &&
                     std::abs(value - expected) <=
                     0.1/test.inverse_spacing + tolerance;
         }
         else { valid &= value == sites[index]; }
      }
      const int limit = test.inverse_spacing - 1;
      valid &= interior ? radius_squared < 1 &&
               lattice_radius_squared <= limit*limit :
               std::abs(radius_squared - 1) <= tolerance;
      if (!valid)
      {
         out << "Invalid cloud point " << local << '\n';
         return false;
      }
   }
   return true;
}

}

int RunCloudTests(std::ostream &out)
{
   constexpr std::uint64_t point_namespace = (1ULL << 53) + 17;
   const auto coarsest = GenerateUnitBallCloud(point_namespace, 2, 1, 0);
   constexpr double jitter_scale = 10.0 * (1LL << 31);
   if (coarsest->Size() != 8 || coarsest->Attributes()[0] != CloudInterior ||
       coarsest->Coordinates()[0] != real_t(1646307385/jitter_scale) ||
       coarsest->Coordinates()[1] != real_t(-294085014/jitter_scale))
   {
      out << "Seed zero must perturb the sole interior site at h=1.\n";
      return 1;
   }
   const std::optional<std::uint64_t> seeds[] = {std::nullopt, 17, 41};
   for (const auto &test : cases)
   {
      const auto generate = [&](std::optional<std::uint64_t> seed)
      {
         return GenerateUnitBallCloud(point_namespace, test.dimension,
                                      test.inverse_spacing, seed);
      };
      const auto regular = generate(std::nullopt);
      for (int variant = 0; variant < 3; ++variant)
      {
         const auto cloud = seeds[variant] ? generate(seeds[variant]) : regular;
         const auto replay = generate(seeds[variant]);
         const auto checksum = CoordinateChecksum(*cloud);
         out << test.dimension << "D h=1/" << test.inverse_spacing << " seed=";
         if (seeds[variant]) { out << *seeds[variant]; }
         else { out << "none"; }
         out << " interior=" << test.interior << " boundary=" << test.boundary
             << " checksum=" << std::hex << checksum << std::dec << '\n';
         if (cloud->Size() != test.interior + test.boundary ||
             cloud->Dimension() != test.dimension ||
             cloud->PointNamespace() != point_namespace ||
             regular->Size() != cloud->Size() ||
             replay->Size() != cloud->Size() ||
             regular->Dimension() != test.dimension ||
             replay->Dimension() != test.dimension)
         {
            out << "Unexpected cloud size, dimension or namespace.\n";
            return 1;
         }
         if (!CheckGeometry(test, *cloud, *regular, out)) { return 1; }
         if (std::memcmp(cloud->Coordinates(), replay->Coordinates(),
                         sizeof(real_t)*cloud->Size()*test.dimension) != 0)
         {
            out << "Repeated generation changed coordinate bits.\n";
            return 1;
         }
         if (checksum != test.checksums[variant])
         {
            out << "Expected checksum " << std::hex << test.checksums[variant]
                << std::dec << '\n';
            return 1;
         }
      }
   }
   out << "All 24 reference clouds passed.\n";
   return 0;
}

}
}
