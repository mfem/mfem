#include "../common/detail/search_backends.hpp"
#include "general/backends.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>

namespace
{
using namespace mfem;
using namespace mfem::meshfree;
using Search = PointNeighborSearch;
constexpr int dimension = 3, sites = 128, slots = 1061, width = 40;

template <typename Entry>
bool Matches(const Array<Entry> &result, const Array<Entry> &expected)
{
   if (result.Size() != expected.Size()) { return false; }
   if (!result.Size()) { return true; }
   if (!result.GetMemory().DeviceIsValid() || result.GetMemory().HostIsValid()) { return false; }
   const Entry *entries = result.HostRead();
   return std::equal(entries, entries + result.Size(), expected.HostRead());
}

bool Measure(const Search &tiled, const Search &oracle, const PointQueryView &queries,
             int marked, const std::string &device_name)
{
   Array<int> indices(slots);
   for (int slot = 0; slot < slots; ++slot)
   {
      const bool tie = marked == slots || (marked == 1 && slot == slots - 2);
      indices[slot] = 2 * ((37 * slot) % (sites - 1)) + int(tie);
   }
   SupportOptions options;
   options.count = width;
   PointNeighborBatch expected, result;
   PointNeighborWorkspace oracle_workspace, workspace;
   oracle.FindBatch(queries, indices, options, oracle_workspace, expected);
   tiled.FindBatch(queries, indices, options, workspace, result);

   std::array<double, 7> samples;
   using Clock = std::chrono::steady_clock;
   const bool on_gpu = tiled.GetBackend() == Search::Backend::Device;
   for (double &sample : samples)
   {
      if (on_gpu) { MFEM_DEVICE_SYNC; }
      const auto start = Clock::now();
      tiled.FindBatch(queries, indices, options, workspace, result);
      if (on_gpu) { MFEM_DEVICE_SYNC; }
      sample = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
   }
   std::sort(samples.begin(), samples.end());
   const auto stats = mfem::meshfree::detail::TiledReplayStats::Get(workspace);
   if (workspace.LastReplayCount() != marked || stats.pages != (marked + 1023)/1024 ||
       stats.coordinate_scalars != std::uint64_t(marked)*dimension || stats.corrected_indices != std::uint64_t(marked)*width ||
       result.stride != expected.stride || !Matches(result.offsets, expected.offsets) ||
       !Matches(result.candidate_counts, expected.candidate_counts) || !Matches(result.failures, expected.failures) ||
       !Matches(result.source_indices, expected.source_indices))
   { std::cerr << "Replay staging, result residency or host-oracle mismatch for " << marked << " marked slots.\n"; return false; }

   const auto scratch = stats.selection_bytes + stats.peak_page_bytes + stats.candidate_bytes;
   const auto output = result.source_indices.MemoryUsage() + result.candidate_counts.MemoryUsage() +
                       result.failures.MemoryUsage() + result.offsets.MemoryUsage();
   std::cout << device_name << ',' << sites << ',' << slots << ',' << width << ',' << workspace.LastReplayCount() << ',' << stats.pages << ','
             << stats.coordinate_scalars << ',' << stats.corrected_indices << ',' << stats.selection_bytes << ','
             << stats.peak_page_bytes << ',' << stats.candidate_bytes << ',' << scratch << ',' << output << ','
             << samples.size() << ',' << std::fixed << std::setprecision(1) << samples[samples.size()/2] << '\n';
   return true;
}
}

int main(int argc, char *argv[])
{
   std::string device_name = "debug";
   mfem::OptionsParser args(argc, argv);
   args.AddOption(&device_name, "-d", "--device", "Replay backend: debug (default), cuda, or hip (when enabled).");
   args.Parse();
   if (args.Help()) { args.PrintHelp(std::cout); return 0; }
   if (!args.Good()) { args.PrintUsage(std::cerr); return 2; }

   mfem::Backend::Id requested;
   if (device_name == "debug") { requested = mfem::Backend::DEBUG_DEVICE; }
#ifdef MFEM_USE_CUDA
   else if (device_name == "cuda") { requested = mfem::Backend::CUDA; }
#endif
#ifdef MFEM_USE_HIP
   else if (device_name == "hip") { requested = mfem::Backend::HIP; }
#endif
   else
   {
      std::cerr << "Unsupported --device: " << device_name << "; select debug or a GPU backend enabled in this build.\n";
      return 2;
   }
   mfem::Device device(device_name);
   if (!mfem::Device::Allows(requested) || mfem::Device::Allows(~(mfem::Backend::CPU | requested)))
   { std::cerr << "Configured device differs from --device; check MFEM_DEVICE.\n"; return 2; }
   mfem::Array<std::uint64_t> ids(sites);
   mfem::Vector coordinates(dimension*sites), centers(dimension*2*(sites-1));
   coordinates = 0.0;
   centers = 0.0;
   for (int site = 0; site < sites; ++site)
   {
      ids[site] = sites - site;
      coordinates[dimension*site] = site;
      if (site + 1 < sites)
      {
         centers[dimension*(2*site)] = site + mfem::real_t(0.25);
         centers[dimension*(2*site+1)] = site + mfem::real_t(0.5);
      }
   }
   const auto sources = std::make_shared<const mfem::meshfree::PointSet>(1, dimension, ids, coordinates);
   const auto oracle = Search::Create(sources, Search::Method::BruteForce);
   const auto backend = requested == mfem::Backend::DEBUG_DEVICE ? Search::Backend::Debug : Search::Backend::Device;
   const auto tiled = Search::Create(sources, Search::Method::BruteForce, backend);
   const mfem::meshfree::PointQueryView queries(centers, dimension, mfem::Ordering::byVDIM);
   std::cout << "device,sources,slots,k,replays,pages,coordinate_scalars,corrected_indices,selection_bytes,"
             << "peak_page_bytes,candidate_bytes,peak_scratch_bytes,output_bytes,repeats,median_batch_us\n";
   for (int marked : {0, 1, slots})
   { if (!Measure(*tiled, *oracle, queries, marked, device_name)) { return 1; } }
   return 0;
}
