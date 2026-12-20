#include "search_clouds.hpp"
#include "../common/detail/host_search_builds.hpp"
#include "../common/detail/search_backends.hpp"
#include "../tests/search_checks.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace
{
using namespace mfem;
using namespace mfem::meshfree;
using namespace mfem::meshfree::benchmark;
using Search = PointNeighborSearch;
using Clock = std::chrono::steady_clock;

bool ExpectedCounts(const PointNeighborBatch &batch, int slots, const SupportOptions &options, bool hole)
{
   if (batch.Size() != slots || batch.candidate_counts.Size() != slots) { return false; }
   for (int slot = 0; slot < slots; ++slot)
   {
      if (batch.failures.HostRead()[slot] != SupportFailure::None) { return false; }
      const int count = batch.candidate_counts.HostRead()[slot];
      if (options.kind == SupportKind::Nearest ? count != int(options.count) : (hole ? count != 0 : count < 1))
      { return false; }
   }
   return true;
}

std::uint64_t Fingerprint(const PointNeighborBatch &batch)
{
   std::uint64_t hash = 14695981039346656037ULL;
   for (const auto *array : {&batch.candidate_counts, &batch.source_indices})
   {
      for (int index = 0; index < array->Size(); ++index)
      { hash = (hash ^ std::uint32_t(array->HostRead()[index])) * 1099511628211ULL; }
   }
   return hash;
}

double ElapsedUs(Clock::time_point start)
{
   return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

double Median(std::vector<double> &samples)
{
   std::sort(samples.begin(), samples.end());
   return (samples[(samples.size()-1)/2] + samples[samples.size()/2]) / 2;
}

const char *KindName(SupportKind kind)
{
   return kind == SupportKind::Nearest ? "nearest" : kind == SupportKind::Ball ? "ball" : "box";
}

struct Runner
{
   const std::string name;
   std::shared_ptr<const Search> search;
   double build_us;
   PointNeighborWorkspace workspace;
   PointNeighborBatch batch;
   std::vector<double> samples;

   template <typename Factory>
   Runner(const char *name, Factory create) : name(name)
   {
      std::array<double, 5> times;
      for (auto &time : times)
      {
         search.reset();
         const auto start = Clock::now();
         search = create();
         time = ElapsedUs(start);
      }
      std::sort(times.begin(), times.end());
      build_us = times[times.size()/2];
   }
};

bool RunCase(std::array<Runner, 4> &runners, const PointQueryView &queries, const Array<int> &slots,
             Cloud cloud, bool hole, const SupportOptions &options, real_t width, int leaf_capacity, int repeats)
{
   const int dim = queries.Dimension();
   const char *region = hole ? "hole" : "local";
   const char *kind = KindName(options.kind);
   const PointNeighborBatch &reference = runners.front().batch;
   for (auto &runner : runners)
   {
      runner.search->FindBatch(queries, slots, options, runner.workspace, runner.batch);
      if (!ExpectedCounts(runner.batch, slots.Size(), options, hole) ||
          !testing::SameBatch(runner.batch, reference))
      {
         std::cerr << "Oracle check failed: " << runner.name << ' ' << Name(cloud) << ' ' << dim << "D "
                   << region << ' ' << kind << " k=" << options.count << " r=" << options.radius << " h=" << width << '\n';
         return false;
      }
      runner.samples.clear();
      runner.samples.reserve(repeats);
   }
   const auto hash = Fingerprint(reference);
   for (int rep = 0; rep < repeats; ++rep)
   {
      for (int step = 0; step < int(runners.size()); ++step)
      {
         auto &runner = runners[(rep + step) % runners.size()];
         const auto start = Clock::now();
         runner.search->FindBatch(queries, slots, options, runner.workspace, runner.batch);
         runner.samples.push_back(ElapsedUs(start));
      }
   }
   for (auto &runner : runners)
   {
      const double median = Median(runner.samples);
      std::cout << dim << ',' << Name(cloud) << ',' << region << ',' << runner.search->Sources()->Size() << ','
                << slots.Size() << ',' << kind << ',' << options.count << ',' << options.radius << ',' << width << ','
                << leaf_capacity << ',' << repeats << ',' << runner.name << ',';
      if (runner.name == "grid")
      {
         std::cout << runner.search->OccupiedCellCount() << ",NA," << runner.workspace.LastGridCandidateVisits()
                   << ',' << runner.workspace.LastGridScanFallbacks();
      }
      else if (runner.name == "morton")
      {
         std::cout << "NA," << runner.workspace.LastMortonNodeVisits() << ',' << runner.workspace.LastMortonCandidateVisits()
                   << ',' << runner.workspace.LastMortonScanFallbacks();
      }
      else { std::cout << "NA,NA,NA,NA"; }
      std::cout << ',' << reference.source_indices.Size() << ',' << hash << ',' << runner.search->HostIndexBytes() << ',' << runner.build_us
                << ',' << median << ',' << median / slots.Size() << '\n';
   }
   return true;
}

enum Layout { SharedPair, IndependentPair, PrefixGrid, PhysicalGrid, LayoutCount };
constexpr const char *layout_names[] = {"shared_pair", "independent_pair", "prefix_grid", "physical_grid"};

struct Indices
{
   std::shared_ptr<const MortonSourceOrder> grid_order, tree_order;
   std::shared_ptr<const Search> grid, tree;

   Indices(Layout layout, const std::shared_ptr<const PointSet> &sources, int depth, real_t width)
   {
      if (layout == PhysicalGrid) { grid = Search::CreateGrid(sources, width); return; }
      grid_order = MortonSourceOrder::Build(sources);
      grid = Search::CreateMortonGrid(grid_order, depth);
      if (layout == PrefixGrid) { return; }
      tree_order = layout == SharedPair ? grid_order : MortonSourceOrder::Build(sources);
      tree = Search::CreateMortonLBVH(tree_order);
   }

   std::uint64_t OrderBytes() const
   {
      return (grid_order ? grid_order->HostIndexBytes() : 0) +
             (tree_order && tree_order != grid_order ? tree_order->HostIndexBytes() : 0);
   }
};

struct ReuseSamples
{
   int cells = 0;
   std::uint64_t key_builds = 0, sorts = 0, order_bytes = 0, tree_bytes = 0, grid_bytes = 0;
   std::vector<double> builds, warm_batches, prefix_medians;
   std::vector<std::vector<double>> prefixes;
};

bool CompareReuse(const std::shared_ptr<const PointSet> &sources, Cloud cloud, bool hole, const Array<int> &slots,
                  const std::vector<PointQueryView> &queries, const SupportOptions &options,
                  real_t width, int depth, int repeats)
{
   namespace diagnostics = mfem::meshfree::detail;
   const auto oracle = Search::Create(sources, Search::Method::BruteForce);
   const int calls = int(queries.size());
   std::vector<PointNeighborBatch> expected(calls);
   PointNeighborWorkspace oracle_workspace;
   for (int call = 0; call < calls; ++call)
   {
      oracle->FindBatch(queries[call], slots, options, oracle_workspace, expected[call]);
      if (!ExpectedCounts(expected[call], slots.Size(), options, hole))
      { std::cerr << "Unexpected brute-force counts on " << Name(cloud) << ", batch " << call << '\n'; return false; }
   }

   std::array<ReuseSamples, LayoutCount> samples;
   for (auto &sample : samples) { sample.prefixes.resize(calls); }
   for (int trial = -1; trial < repeats; ++trial)
   {
      for (int step = 0; step < LayoutCount; ++step)
      {
         const auto layout = Layout((std::max(0, trial) + step) % LayoutCount);
         auto &sample = samples[layout];
         const auto before = diagnostics::host_search_builds;
         const auto start = Clock::now();
         const Indices indices(layout, sources, depth, width);
         const double build = ElapsedUs(start);
         const auto built = diagnostics::host_search_builds;
         PointNeighborWorkspace workspace;
         PointNeighborBatch batch;
         if (trial < 0)
         {
            sample.cells = indices.grid->OccupiedCellCount();
            sample.order_bytes = indices.OrderBytes();
            sample.tree_bytes = indices.tree ? indices.tree->HostIndexBytes() : 0;
            sample.grid_bytes = indices.grid->HostIndexBytes();
            sample.key_builds = built.key_builds - before.key_builds;
            sample.sorts = built.spatial_orders - before.spatial_orders;
            const std::uint64_t orders = layout == IndependentPair ? 2 : 1;
            if (sample.key_builds != orders || sample.sorts != (sample.cells ? orders : 0))
            { std::cerr << "Unexpected build counts for " << layout_names[layout] << '\n'; return false; }
            for (int call = 0; call < calls; ++call)
            {
               for (const auto *view : {indices.grid.get(), indices.tree.get()})
               {
                  if (!view) { continue; }
                  view->FindBatch(queries[call], slots, options, workspace, batch);
                  if (!testing::SameBatch(batch, expected[call]))
                  {
                     std::cerr << "Oracle mismatch: " << layout_names[layout] << ' ' << Name(cloud) << ' '
                               << sources->Dimension() << "D " << KindName(options.kind) << " batch " << call << '\n';
                     return false;
                  }
               }
            }
         }
         else
         {
            sample.builds.push_back(build);
            double query_us = 0, first_us = 0;
            for (int call = 0; call < calls; ++call)
            {
               const auto &view = indices.tree && call % 2 ? indices.tree : indices.grid;
               const auto query_start = Clock::now();
               view->FindBatch(queries[call], slots, options, workspace, batch);
               query_us += ElapsedUs(query_start);
               if (!call) { first_us = query_us; }
               sample.prefixes[call].push_back(build + query_us);
            }
            if (calls > 1) { sample.warm_batches.push_back((query_us - first_us) / (calls - 1)); }
         }
         if (!(diagnostics::host_search_builds == built))
         { std::cerr << "Source geometry rebuilt during queries: " << layout_names[layout] << '\n'; return false; }
      }
   }
   for (auto &sample : samples)
   {
      for (auto &prefix : sample.prefixes) { sample.prefix_medians.push_back(Median(prefix)); }
   }
   for (int layout = 0; layout < LayoutCount; ++layout)
   {
      auto &sample = samples[layout];
      const auto &prefix = sample.prefix_medians;
      std::cout << sources->Dimension() << ',' << Name(cloud) << ',' << (hole ? "hole" : "local") << ','
                << sources->Size() << ',' << slots.Size() << ',' << KindName(options.kind) << ',' << options.count << ','
                << options.radius << ',' << width << ',' << depth << ',' << calls << ',' << repeats << ',' << layout_names[layout]
                << ',' << sample.cells << ',' << sample.key_builds << ',' << sample.sorts << ',' << sample.order_bytes << ','
                << sample.tree_bytes << ',' << sample.grid_bytes << ',' << sample.order_bytes + sample.tree_bytes + sample.grid_bytes
                << ',' << Median(sample.builds) << ',' << prefix.front() << ',' << prefix.back() << ',';
      if (calls > 1) { std::cout << Median(sample.warm_batches); } else { std::cout << "NA"; }
      std::cout << ',';
      if (layout == SharedPair || layout == PrefixGrid)
      {
         const auto &baseline = samples[layout == SharedPair ? IndependentPair : PhysicalGrid].prefix_medians;
         int first = calls;
         while (first && prefix[first-1] < baseline[first-1]) { --first; }
         if (first < calls) { std::cout << first + 1; } else { std::cout << "not_observed"; }
      }
      else { std::cout << "NA"; }
      for (int call = 0; call < calls; ++call) { std::cout << (call ? ';' : ',') << prefix[call]; }
      std::cout << '\n';
   }
   return true;
}

template <typename Run>
bool ForEachCase(const PointSet &sources, Cloud cloud, int calls, Run run)
{
   for (bool hole : {false, true})
   {
      if (hole && cloud != Cloud::Sparse) { continue; }
      Array<int> slots(hole ? 16 : 64);
      for (int slot = 0; slot < slots.Size(); ++slot) { slots[slot] = slot; }
      std::vector<Vector> coordinates;
      std::vector<PointQueryView> queries;
      coordinates.reserve(calls);
      for (int call = 0; call < calls; ++call)
      {
         coordinates.push_back(MakeQueries(sources, cloud, hole, slots.Size(), call));
         queries.emplace_back(coordinates.back(), sources.Dimension(), Ordering::byVDIM);
      }
      SupportOptions options;
      for (int count : {1, 8, 40, 80})
      {
         options.count = count;
         if (!run(hole, slots, queries, options)) { return false; }
      }
      options.count = 0;
      options.radius = real_t(2.125) * Spacing(cloud);
      for (SupportKind kind : {SupportKind::Ball, SupportKind::Box})
      {
         options.kind = kind;
         if (!run(hole, slots, queries, options)) { return false; }
      }
   }
   return true;
}

bool RunCloud(int dim, Cloud cloud, int repeats, real_t width_units, int leaf_capacity, int size_level, int depth, int calls)
{
   const auto sources = MakeSources(dim, cloud, size_level);
   const real_t width = width_units * Spacing(cloud);
   if (depth >= 0)
   {
      return ForEachCase(*sources, cloud, calls, [&](bool hole, const auto &slots, const auto &queries, const auto &options)
      { return CompareReuse(sources, cloud, hole, slots, queries, options, width, depth, repeats); });
   }
   std::array<Runner, 4> runners{{
         {"brute", [&] { return Search::Create(sources, Search::Method::BruteForce, Search::Backend::Host); }},
         {"kd", [&] { return Search::Create(sources, Search::Method::KDTree, Search::Backend::Host); }},
         {"grid", [&] { return Search::CreateGrid(sources, width); }},
         {"morton", [&] { return leaf_capacity ? mfem::meshfree::detail::MakeMortonSearch(sources, leaf_capacity) :
                                  Search::Create(sources, Search::Method::MortonLBVH); }}
      }};
   return ForEachCase(*sources, cloud, 1, [&](bool hole, const auto &slots, const auto &queries, const auto &options)
   { return RunCase(runners, queries.front(), slots, cloud, hole, options, width, leaf_capacity, repeats); });
}
}

int main(int argc, char *argv[])
{
   int repeats = 5, leaf_capacity = 0, size_level = 0, depth = -1, calls = 8;
   mfem::real_t width = 2;
   mfem::OptionsParser args(argc, argv);
   args.AddOption(&repeats, "-r", "--repeats", "Timing trials per case, after full brute-force verification (1-99).");
   args.AddOption(&width, "-w", "--width", "Grid cell width in local source spacings (positive, finite).");
   args.AddOption(&leaf_capacity, "-l", "--leaf-size", "Morton leaf capacity for comparison (0 selects the public factory).");
   args.AddOption(&size_level, "-s", "--size-level", "Source lattice size (-1=smaller, 0=4096 sites, 1=larger).");
   args.AddOption(&depth, "-d", "--morton-depth", "Compare Morton reuse at this prefix depth (0-21); -1 runs the standalone benchmark.");
   args.AddOption(&calls, "-b", "--batches", "Moving batches per Morton reuse trial (1-64); pair trials alternate grid then tree.");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(std::cerr); return args.Help() ? 0 : 2; }
   if (repeats < 1 || repeats > 99 || leaf_capacity < 0 || size_level < -1 || size_level > 1 ||
       !std::isfinite(width) || !(width * mfem::real_t(0.25) > 0))
   { std::cerr << "Invalid repetitions, leaf size, source size or cell width.\n"; return 2; }
   if (depth < -1 || depth > mfem::meshfree::MortonSourceOrder::AxisBits || calls < 1 || calls > 64 ||
       (depth >= 0 && leaf_capacity) || (depth < 0 && calls != 8))
   { std::cerr << "Use --morton-depth 0..21 with --batches 1..64; --leaf-size is standalone only.\n"; return 2; }
   mfem::Device cpu("cpu");
   if (mfem::Device::Allows(~mfem::Backend::CPU))
   { std::cerr << "Run in a single process with MFEM_DEVICE=cpu.\n"; return 2; }
   std::cout << std::setprecision(12);
   if (depth >= 0)
   {
      std::cout << "dim,cloud,region,sources,queries,kind,k,radius,cell_width,depth,batches,repeats,layout,occupied_cells,"
                << "key_builds,source_sorts,order_bytes,tree_bytes,grid_bytes,index_bytes,build_us,one_batch_us,total_us,"
                << "warm_batch_us,break_even_batches,prefix_medians_us\n";
   }
   else
   {
      std::cout << std::setprecision(9) << "dim,cloud,region,sources,queries,kind,k,radius,cell_width,leaf_size_request,repeats,backend,occupied_cells,"
                << "nodes_per_batch,visits_per_batch,fallbacks_per_batch,entries,result_hash,index_bytes,build_us,median_batch_us,median_us_per_query\n";
   }
   for (int dim : {2, 3})
   {
      for (Cloud cloud : {Cloud::Regular, Cloud::Jittered, Cloud::Clustered, Cloud::Anisotropic, Cloud::Sparse})
      { if (!RunCloud(dim, cloud, repeats, width, leaf_capacity, size_level, depth, calls)) { return 1; } }
   }
   return 0;
}
