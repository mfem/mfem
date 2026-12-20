#include "search_clouds.hpp"
#include "../common/detail/host_search_builds.hpp"
#include "../common/local_rbf.hpp"
#include "../common/point_search.hpp"
#include "../tests/search_checks.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>

namespace
{
using namespace mfem;
using namespace mfem::meshfree;
using namespace mfem::meshfree::benchmark;
using Search = PointNeighborSearch;
using Clock = std::chrono::steady_clock;

double ElapsedUs(Clock::time_point start)
{
   return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

bool Run(const std::string &method, int dim, Cloud cloud, int size_level, int slots, int calls, int depth,
         int graph_rows, SupportKind graph_kind, bool verify_graph)
{
   const auto sources = MakeSources(dim, cloud, size_level);
   const auto spacing = Spacing(cloud);
   const auto oracle = verify_graph ? Search::Create(sources) : nullptr;
   const bool ordered_tree = graph_rows && method != "brute";
   const bool independent = method == "independent_grid", paired = independent || method == "shared_grid";
   const auto before_build = detail::host_search_builds;
   auto start = Clock::now();
   const auto order = ordered_tree || method == "prefix_grid" ? MortonSourceOrder::Build(sources) : nullptr;
   const auto search = ordered_tree ? Search::CreateMortonLBVH(order) : order ? Search::CreateMortonGrid(order, depth) :
                       method == "grid" ? Search::CreateGrid(sources, 2*spacing) :
                       Search::Create(sources, method == "kd" ? Search::Method::KDTree :
                                      method == "morton" ? Search::Method::MortonLBVH : Search::Method::BruteForce);
   const double build_us = ElapsedUs(start);
   auto order_bytes = order ? order->HostIndexBytes() : 0;
   const auto base_bytes = search->HostIndexBytes() + order_bytes;
   start = Clock::now();
   const PointSpace space(sources, std::make_shared<LocalRBFApproximation>(search, spacing));
   const double setup_us = ElapsedUs(start);
   auto graph_search = search;
   std::uint64_t view_bytes = 0;
   double view_us = 0;
   if (paired)
   {
      start = Clock::now();
      const auto grid_order = independent ? MortonSourceOrder::Build(sources) : order;
      graph_search = Search::CreateMortonGrid(grid_order, depth);
      view_us = ElapsedUs(start);
      const auto extra_order_bytes = independent ? grid_order->HostIndexBytes() : 0;
      view_bytes = graph_search->HostIndexBytes() + extra_order_bytes;
      order_bytes += extra_order_bytes;
   }
   const auto after_build = detail::host_search_builds;
   auto expected_builds = before_build;
   expected_builds.searches += 1 + paired;
   expected_builds.spatial_orders += (method != "brute") + independent;
   expected_builds.key_builds += (order || method == "grid" || method == "morton") + independent;
   if (!(after_build == expected_builds))
   { std::cerr << "Unexpected cold search/order build count for " << method << '\n'; return false; }

   const std::vector<StencilFunctional> ops{StencilFunctional::Value(), StencilFunctional::FirstDerivative(0),
                                            StencilFunctional::SecondDerivative(0, 1), StencilFunctional::Laplacian()};
   SupportOptions graph_options;
   graph_options.kind = graph_kind;
   graph_options.radius = real_t(2.125)*spacing;
   Array<std::uint64_t> ids(slots), graph_ids(graph_rows);
   std::iota(ids.begin(), ids.end(), 0);
   if (graph_rows) { std::iota(graph_ids.begin(), graph_ids.end(), 0); }
   Vector field(space.NumDofs()), values;
   std::cout << std::setprecision(std::numeric_limits<real_t>::max_digits10)
             << "call,sources,build_us,space_us,evaluate_us,index_bytes,order_bytes,search_builds,key_builds,spatial_orders,duplicate_sorts";
   if (graph_rows) { std::cout << ",view_us,view_bytes,graph_us,entries,csr_hash"; }
   std::cout << ",status,result\n";
   for (int call = 0; call < calls; ++call)
   {
      const PointSet queries(2, dim, ids, MakeQueries(*sources, cloud, false, slots, call));
      auto *coefficients = field.HostWrite();
      for (int local = 0; local < field.Size(); ++local)
      {
         coefficients[local] = std::sin(0.17*local + 0.31*call) + std::cos(0.23*local - 0.11*call);
      }
      std::ostringstream errors;
      const auto before = call == 0 ? before_build : detail::host_search_builds;
      start = Clock::now();
      const bool ok = space.Evaluate(queries, ops, field, values, errors);
      const double evaluate_us = ElapsedUs(start);
      double graph_us = 0;
      std::shared_ptr<const SupportGraph> graph;
      if (graph_rows)
      {
         const auto centers = std::make_shared<const PointSet>(3, dim, graph_ids, MakeQueries(*sources, cloud, false, graph_rows, call));
         start = Clock::now();
         const auto result = SupportGraph::Build(centers, *graph_search, graph_options);
         graph_us = ElapsedUs(start);
         graph = result.graph;
         if (!graph || result.failure != SupportFailure::None ||
             (oracle && !testing::VerifyGraph(*graph, graph_options, *oracle)))
         { std::cerr << "Incorrect graph on call " << call+1 << " for " << method << '\n'; return false; }
      }
      const auto after = detail::host_search_builds;
      const auto builds = after.searches - before.searches, orders = after.spatial_orders - before.spatial_orders;
      const auto sorts = after.duplicate_sorts - before.duplicate_sorts;
      if (call == 0) { ++expected_builds.duplicate_sorts; }
      if (!(after == expected_builds))
      { std::cerr << "Unexpected source rebuild/sort on call " << call+1 << " for " << method << '\n'; return false; }
      if (values.Size() != (ok ? slots*int(ops.size()) : 0) || ok != errors.str().empty())
      { std::cerr << "Unexpected Evaluate output size or diagnostic\n"; return false; }
      std::cout << call+1 << ',' << sources->Size() << ',' << (call ? 0 : build_us) << ',' << (call ? 0 : setup_us)
                << ',' << evaluate_us << ',' << base_bytes + view_bytes << ',' << order_bytes << ',' << builds << ','
                << after.key_builds - before.key_builds << ',' << orders << ',' << sorts;
      if (graph)
      {
         std::cout << ',' << (call ? 0 : view_us) << ',' << view_bytes << ',' << graph_us << ','
                   << graph->NumEntries() << ',' << testing::GraphHash(*graph);
      }
      if (!ok)
      {
         std::cout << ",rejected,\"";
         for (char byte : errors.str()) { if (byte == '"') { std::cout << '"'; } std::cout << byte; }
         std::cout << "\"\n";
         continue;
      }
      std::cout << ",ok,";
      const auto *jet = values.HostRead();
      for (int entry = 0; entry < values.Size(); ++entry)
      {
         if (!std::isfinite(jet[entry])) { std::cerr << "Nonfinite result\n"; return false; }
         std::cout << (entry ? " " : "") << jet[entry];
      }
      std::cout << '\n';
   }
   return true;
}
}

int main(int argc, char *argv[])
{
   const char *method = "brute", *cloud_name = "regular", *graph_kind = "none";
   int dim = 2, size_level = 0, slots = 8, calls = 8, depth = -1, graph_rows = 128;
   bool verify_graph = false;
   mfem::OptionsParser args(argc, argv);
   args.AddOption(&method, "-m", "--method", "Standalone: brute, kd, grid, morton, prefix_grid. Mixed: brute, tree_only, shared_grid, independent_grid.");
   args.AddOption(&depth, "-p", "--morton-depth", "Bits per axis (0-21), required only for a Morton grid.");
   args.AddOption(&graph_kind, "-k", "--graph-kind", "Build a graph after each evaluation: none, ball, box.");
   args.AddOption(&graph_rows, "-r", "--graph-rows", "Moving queries per graph (1-4096).");
   args.AddOption(&verify_graph, "-v", "--verify-graph", "-nv", "--no-verify-graph", "Check every graph row against scalar brute force; do not use for timing.");
   args.AddOption(&cloud_name, "-g", "--cloud", "Cloud: regular, jittered, clustered, sparse.");
   args.AddOption(&dim, "-d", "--dimension", "Physical dimension (2 or 3).");
   args.AddOption(&size_level, "-s", "--size-level", "Source lattice size (-1=smaller, 0=4096 sites, 1=larger).");
   args.AddOption(&slots, "-q", "--queries", "Moving queries in one evaluation (1-4096).");
   args.AddOption(&calls, "-n", "--calls", "Evaluations per fresh source snapshot (1-1024).");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(std::cerr); return args.Help() ? 0 : 2; }
   const std::string selected(method), kind(graph_kind);
   const bool mixed = kind != "none", paired = selected == "shared_grid" || selected == "independent_grid";
   if (paired || selected == "prefix_grid" ? (depth < 0 || depth > mfem::meshfree::MortonSourceOrder::AxisBits) : depth != -1)
   { std::cerr << "Use --morton-depth 0..21 only with a Morton grid.\n"; return 2; }
   const bool valid_method = selected == "brute" || (mixed ? paired || selected == "tree_only" :
                             selected == "kd" || selected == "grid" || selected == "morton" || selected == "prefix_grid");
   if (!valid_method || (mixed && kind != "ball" && kind != "box") || (!mixed && verify_graph) || graph_rows < 1 || graph_rows > 4096 ||
       (dim != 2 && dim != 3) || size_level < -1 || size_level > 1 || slots < 1 || slots > 4096 ||
       calls < 1 || calls > 1024)
   { std::cerr << "Invalid method, dimension, size, query count or call count.\n"; return 2; }
   mfem::Device cpu("cpu");
   if (mfem::Device::Allows(~mfem::Backend::CPU)) { std::cerr << "Use MFEM_DEVICE=cpu.\n"; return 2; }
   for (auto cloud : {Cloud::Regular, Cloud::Jittered, Cloud::Clustered, Cloud::Sparse})
   {
      if (std::string(cloud_name) == Name(cloud))
      {
         return Run(selected, dim, cloud, size_level, slots, calls, depth, mixed ? graph_rows : 0,
                    kind == "box" ? SupportKind::Box : SupportKind::Ball, verify_graph) ? 0 : 1;
      }
   }
   std::cerr << "Unknown cloud: " << cloud_name << '\n';
   return 2;
}
