#include "search_clouds.hpp"
#include "../tests/search_checks.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>

namespace
{
using namespace mfem;
using namespace mfem::meshfree;
using namespace mfem::meshfree::benchmark;
using Search = PointNeighborSearch;

int Run(int dim, int level, int rows, const std::string &method, const std::string &kind, bool verify)
{
   const auto sources = MakeSources(dim, Cloud::Jittered, level);
   Array<std::uint64_t> ids(rows);
   std::iota(ids.begin(), ids.end(), 0);
   const auto queries = std::make_shared<const PointSet>(2, dim, ids, MakeQueries(*sources, Cloud::Jittered, false, rows));
   const auto search = method == "grid" ? Search::CreateGrid(sources, 2) :
                       Search::Create(sources, method == "kd" ? Search::Method::KDTree :
                                      method == "morton" ? Search::Method::MortonLBVH : Search::Method::BruteForce);
   SupportOptions options;
   const bool dense = kind == "dense-ball" || kind == "dense-box";
   if (kind == "nearest") { options.count = dim == 2 ? 40 : 80; }
   else
   {
      options.kind = kind == "ball" || kind == "dense-ball" ? SupportKind::Ball : SupportKind::Box;
      options.radius = dense ? 512 : real_t(2.125);
   }
   const auto start = std::chrono::steady_clock::now();
   const auto result = SupportGraph::Build(queries, *search, options);
   const double elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
   if (!result.graph || result.failure != SupportFailure::None ||
       (dense && result.graph->NumEntries() != std::int64_t(rows)*sources->Size()) ||
       (verify && !testing::VerifyGraph(*result.graph, options, *Search::Create(sources))))
   { std::cerr << "Incorrect support graph: " << method << ' ' << kind << '\n'; return 1; }
   std::cout << std::setprecision(12) << "sources,rows,entries,hash,build_us\n" << sources->Size() << ','
             << rows << ',' << result.graph->NumEntries() << ',' << testing::GraphHash(*result.graph)
             << ',' << elapsed << '\n';
   return 0;
}
}

int main(int argc, char *argv[])
{
   int dim = 2, level = 0, rows = 128;
   const char *method = "brute", *kind = "nearest";
   bool verify = false;
   mfem::OptionsParser args(argc, argv);
   args.AddOption(&dim, "-d", "--dimension", "Physical dimension (2 or 3).");
   args.AddOption(&level, "-s", "--size-level", "Source lattice size (-1=smaller, 0=4096 sites, 1=larger).");
   args.AddOption(&rows, "-q", "--queries", "Number of graph rows (1-4096).");
   args.AddOption(&method, "-m", "--method", "Reusable host index: brute, kd, grid, morton.");
   args.AddOption(&kind, "-k", "--kind", "Support: nearest, ball, box, dense-ball, dense-box.");
   args.AddOption(&verify, "-v", "--verify", "-nv", "--no-verify", "Check every row against scalar brute force after timing.");
   args.Parse();
   if (!args.Good()) { args.PrintUsage(std::cerr); return args.Help() ? 0 : 2; }
   const std::string index(method), support(kind);
   if ((dim != 2 && dim != 3) || level < -1 || level > 1 || rows < 1 || rows > 4096 ||
       (index != "brute" && index != "kd" && index != "grid" && index != "morton") ||
       (support != "nearest" && support != "ball" && support != "box" && support != "dense-ball" && support != "dense-box"))
   { std::cerr << "Invalid dimension, size, row count, method or support.\n"; return 2; }
   mfem::Device cpu("cpu");
   if (mfem::Device::Allows(~mfem::Backend::CPU)) { std::cerr << "Use MFEM_DEVICE=cpu.\n"; return 2; }
   return Run(dim, level, rows, index, support, verify);
}
