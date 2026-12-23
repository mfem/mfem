#include "sec73_pilot_system.hpp"
#include "sec73_production_windows.hpp"
#include "sec73_saved_rhs.hpp"
#ifdef SEC73_MPI_REPLAY
#include "sec73_mpi_trace.hpp"
#endif

#include <algorithm>
#include <charconv>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sys/resource.h>

namespace
{
using namespace sec73;

bool ParseLevels(const char *text, std::vector<int> &levels)
{
   if (!std::strcmp(text, "auto")) { return true; }
   const char *end = text + std::strlen(text);
   for (;;)
   {
      int level;
      const auto parsed = std::from_chars(text, end, level);
      if (parsed.ec != std::errc{} || level < 1) { return false; }
      levels.push_back(level);
      if (parsed.ptr == end) { return true; }
      if (*parsed.ptr != '-') { return false; }
      text = parsed.ptr + 1;
   }
}

int Run(int argc, char **argv)
{
   const char *mode = "", *arm = "", *directory = "", *smoother = "";
   const char *levels_arg = "auto";
   int cells = -1, order = 0, poly = 0, passes = 0, sweeps = 0;
   int block = -1;
   bool middle = false, fused_pa = false, lump_mass = false;
   hybrid::Sec73CycleOptions options;
   mfem::OptionsParser cli(argc, argv);
#ifdef SEC73_MPI_REPLAY
   cli.AddOption(&mode, "-m", "--mode", "mpi-replay (four fields, diagnostic only)", true);
#else
   const char *block_arg = "";
   cli.AddOption(&mode, "-m", "--mode", "gate (saved RHS), pilot (three fields) or production (four timed fields)", true);
   cli.AddOption(&block_arg, "-b", "--block", "Production block ID (0-11), required only in production mode");
#endif
   cli.AddOption(&directory, "-d", "--directory", "Tuning RHS directory, used by gate mode only");
   cli.AddOption(&arm, "-r", "--root", "Q (staged quadrature), Q-fused (CPU fused quadrature), D (element Cholesky), or D-reference (archived diagnostics only)", true);
   cli.AddOption(&order, "-p", "--order", "Finite element order (1, 2, 4, 6, 8)", true);
   cli.AddOption(&cells, "-n", "--cells", "Cartesian hexes per axis (default: 48/order for production, 16 otherwise)");
   cli.AddOption(&smoother, "-s", "--smoother", "none at Q1; l1, jacobi, first, fourth, opt-fourth above Q1", true);
   cli.AddOption(&poly, "-k", "--poly", "0 for non-polynomial smoothers, otherwise 2 or 4", true);
   cli.AddOption(&passes, "-v", "--passes", "Matched pre/post passes (0 at Q1)", true);
   cli.AddOption(&sweeps, "-a", "--amg-sweeps", "Matched coarse AMG sweeps", true);
   cli.AddOption(&options.amg_order, "-ao", "--amg-order", "Assembled AMG input degree: 1 (default), 2 or 3; must match the last explicit level");
   cli.AddOption(&middle, "-mid", "--middle", "-nm", "--no-middle", "Include p/2 between p and Q1");
   cli.AddOption(&levels_arg, "-lv", "--levels", "Fine-to-coarse orders, e.g. 8-5-3-1; auto uses --middle/--no-middle");
   cli.AddOption(&fused_pa, "-fpa", "--fused-pa", "-spa", "--separate-pa", "Fuse the diffusion and mass PA operators (independent of --root)");
   cli.AddOption(&lump_mass, "-lcm", "--lumped-coarse-mass", "-ccm", "--consistent-coarse-mass", "Use row-summed mass only on the assembled AMG input grid");
   cli.AddOption(&lump_mass, "-lqm", "--lumped-q1-mass", "-cqm", "--consistent-q1-mass", "Legacy aliases for the coarse mass options");
   cli.Parse();
   const bool gate = !std::strcmp(mode, "gate");
   const RootKind kind = !std::strcmp(arm, "D") ? RootKind::ElementCholesky :
                         !std::strcmp(arm, "Q-fused") ? RootKind::FusedQuadrature :
                         !std::strcmp(arm, "D-reference") ? RootKind::ArchivedReference : RootKind::Quadrature;
   const bool dense = IsDenseRoot(kind);
   const bool production = !std::strcmp(mode, "production");
   if (cells == -1) { cells = production && order > 0 ? 48/order : 16; }
   const std::array<std::string, 5> names = {"l1", "jacobi", "first", "fourth", "opt-fourth"};
   const auto found = std::find(names.begin(), names.end(), smoother);
   options.intermediate_level = middle;
   const bool valid_hierarchy = ParseLevels(levels_arg, options.levels) && !options.LevelOrders(order).empty();
   const bool valid_level = order == 1 ? !std::strcmp(smoother, "none") && !poly && !passes && (!middle || !options.levels.empty()) :
                            hybrid::Sec73SupportedOrder(order) && found != names.end() && (passes == 1 || passes == 2) &&
                            (found < names.begin()+2 ? poly == 0 : poly == 2 || (poly == 4 && found > names.begin()+2));
#ifdef SEC73_MPI_REPLAY
   const bool valid_mode = !std::strcmp(mode, "mpi-replay");
#else
   const char *block_end = block_arg + std::strlen(block_arg);
   const auto parsed = std::from_chars(block_arg, block_end, block);
   const bool valid_block = parsed.ec == std::errc{} && parsed.ptr == block_end && block >= 0 && block < production_blocks;
   const bool valid_mode = production ? (valid_block && !*directory) :
                           (!*block_arg && ((gate && *directory) || !std::strcmp(mode, "pilot")));
#endif
   const std::array<int, 13> config{gate ? 1 : production ? 2 : 0, int(kind), cells, order, int(found-names.begin()),
                                    poly, passes, sweeps, middle, block, fused_pa, lump_mass, options.amg_order};
   auto common = config;
   MPI_Bcast(common.data(), common.size(), MPI_INT, 0, MPI_COMM_WORLD);
   int valid_options = cli.Good() && valid_mode && config == common && (kind != RootKind::Quadrature || !std::strcmp(arm, "Q")) &&
                       !(production && kind == RootKind::ArchivedReference) &&
                       valid_hierarchy && valid_level && (sweeps == 1 || sweeps == 2) && cells >= 2 && cells <= 48 && cells*order <= 96 &&
                       cells % 2 == 0 && mfem::Mpi::WorldSize() == 2;
   MPI_Allreduce(MPI_IN_PLACE, &valid_options, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if (!valid_options)
   {
      if (mfem::Mpi::Root()) { cli.PrintUsage(std::cerr); }
      return 1;
   }
   if (order > 1) { options.smoother = static_cast<hybrid::Sec73Smoother>(found-names.begin()); }
   options.polynomial_degree = poly ? poly : 2;
   options.smoothing_passes = passes ? passes : 1;
   options.fused_pa = fused_pa;
   options.amg_sweeps = sweeps;
   CellRecord record{};
   const double mesh_start = MPI_Wtime();
   mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(cells, cells, cells, mfem::Element::HEXAHEDRON,
                                                   1.0, 1.0, 1.0, false);
   mfem::Array<int> partition(serial.GetNE());
   for (int element = 0; element < serial.GetNE(); ++element) { partition[element] = element % cells >= cells/2; }
   mfem::ParMesh mesh(MPI_COMM_WORLD, serial, partition.GetData());
   mfem::H1_FECollection collection(order, 3, mfem::BasisType::GaussLobatto);
   mfem::ParFiniteElementSpace space(&mesh, &collection);
   const int side = cells*order + 1;
   const auto global_dofs = space.GlobalTrueVSize();
   Require(mesh.GetNSharedFaces() == cells*cells && global_dofs == side*side*side,
           "Unexpected two-slab interface or global space.");
   record.mesh_s = MPI_Wtime()-mesh_start;
#ifdef SEC73_MPI_REPLAY
   return trace::Replay(space, cells, order, kind, options, smoother, poly, passes, lump_mass);
#endif
   Loads saved;
   if (gate)
   {
      const auto header = Layout(space, cells, order, 0);
      const auto shard = fs::path(directory) / ("n"+std::to_string(cells)+"-q"+std::to_string(order)+"-b0") /
                         ("rank"+std::to_string(space.GetMyRank())+".rhs");
      Fingerprints hashes;
      Require(Read(shard, header, saved, hashes, order, 0), "Invalid saved RHS shard.");
   }
   const int count = gate ? 1 : production ? 4 : 3;
   const auto rng_seed = production ? production_seed : seed;
   MPI_Barrier(space.GetComm());
   const double assembly_start = MPI_Wtime();
   hybrid::Sec73CoarseComponents components(mesh, options.amg_order, lump_mass);
   record.coarse_preassembly_s = MPI_Wtime()-assembly_start;
   const auto amg_dofs = components.Space().GlobalTrueVSize();
   MPI_Barrier(space.GetComm());
   const double start = MPI_Wtime();
   double end, steady_start = 0;
   {
      PilotSystem system(space, order, kind, rng_seed, options, components);
      record.pc_setup_s = system.pc_setup_s;
      hybrid::Sec73PCG solver(space.GetComm(), *system.fine, *system.cycle);
      mfem::Vector rhs(space.GetTrueVSize()), solution(rhs.Size());
      record.setup_s = MPI_Wtime()-start;
      for (int slot = 0; slot < count; ++slot)
      {
         if (production && slot == 2)
         {
            MPI_Barrier(space.GetComm());
            steady_start = MPI_Wtime();
         }
         auto &field = record.fields[slot];
         field.draw = production ? ProductionDraw(cells, order, dense, block, slot) :
                      gate ? DrawId(order, 0, 0) : PilotDraw(order, dense, slot);
         const double begin = MPI_Wtime();
         if (!gate || !dense) { system.root->Draw(field.draw, rhs); }
         else { rhs = saved[0]; }
         if (gate)
         {
            if (kind == RootKind::FusedQuadrature)
            {
               mfem::Vector error(rhs);
               error -= saved[0];
               const double scale = saved[0].Normlinf();
               Require(!error.CheckFinite() && error.Normlinf() <= 128*std::numeric_limits<mfem::real_t>::epsilon()*scale,
                       "Fused load differs from the saved staged RHS.");
            }
            else { Require(!std::memcmp(rhs.HostRead(), saved[0].HostRead(), Bytes(rhs)), "Q did not reproduce saved RHS."); }
            field.rhs_hash = Hash(rhs.HostRead(), Bytes(rhs));
         }
         const double ready = MPI_Wtime();
         field.result = solver.Solve(rhs, solution);
         end = MPI_Wtime();
         field.load_s = ready-begin;
         field.solve_s = end-ready;
         field.elapsed_s = end-start;
         if (production && slot == 3) { record.steady_s = end-steady_start; }
         if (gate) { field.solution_hash = Hash(solution.HostRead(), Bytes(solution)); }
      }
   }
   record.teardown_s = MPI_Wtime()-end;
   struct rusage usage{};
   Require(getrusage(RUSAGE_SELF, &usage) == 0, "Cannot read peak RSS.");
   record.peak_kib = usage.ru_maxrss;
   std::array<CellRecord, 2> ranks;
   MPI_Allgather(&record, sizeof(record), MPI_BYTE, ranks.data(), sizeof(record), MPI_BYTE, space.GetComm());
   const long rss = ranks[0].peak_kib + ranks[1].peak_kib;
   const auto windows = production ? SummarizeProduction(ranks) : std::nullopt;
   bool valid = rss > 0 && rss <= 48L*1024*1024 && (!production || windows.has_value());
   if (mfem::Mpi::Root())
   {
      std::cout << "mode,root,cells,order,smoother,poly,middle,passes,amg_sweeps,rank,slot,draw,rhs_hash,solution_hash,"
                << "status,iterations,restarts,true_residual,mesh_s,setup_s,pc_setup_s,load_s,solve_s,elapsed_s,"
                << "solver_sampler_teardown_s,sum_peak_rss_kib";
      if (production)
      {
         std::cout << ",block,rng_seed,rank_steady_s,cell_valid,cold_rank,steady_rank,four_rank,"
                   << "f_ms,cold_setup_ms,cold_pc_setup_ms,w_ms_per_field,l_ms_per_field,"
                   << "v_ms_per_field,o_ms_per_field,a4_ms_per_field,global_true_dofs,"
                   << (options.amg_order == 1 ? "q1_preassembly_s" : "coarse_preassembly_s,amg_true_dofs");
      }
      std::cout << ",hierarchy," << (options.amg_order == 1 ? "q1_mass" : "coarse_mass")
                << ",sampler_impl,pa_impl\n" << std::setprecision(17);
   }
   for (int rank = 0; rank < 2; ++rank)
   {
      const auto &row = ranks[rank];
      for (int slot = 0; slot < count; ++slot)
      {
         const auto &field = row.fields[slot];
         const auto &result = field.result;
         valid &= result.status == hybrid::Sec73PCGStatus::Converged && result.relative_residual <= 1e-8;
         if (!mfem::Mpi::Root()) { continue; }
         std::cout << mode << ',' << RootArm(kind) << ',' << cells << ',' << order << ',' << smoother << ',' << poly << ','
                   << options.HasIntermediateLevel(order) << ',' << passes << ',' << sweeps << ',' << rank << ',' << slot << ',' << field.draw << ',';
         if (gate) { std::cout << std::hex << field.rhs_hash; }
         std::cout << ',';
         if (gate) { std::cout << std::hex << field.solution_hash; }
         std::cout << std::dec << ',' << Status(result.status) << ',' << result.iterations << ',' << result.restarts
                   << ',' << result.relative_residual << ',' << row.mesh_s << ',' << row.setup_s << ',' << row.pc_setup_s
                   << ',' << field.load_s << ',' << field.solve_s << ',' << field.elapsed_s << ',' << row.teardown_s
                   << ',' << rss;
         if (production)
         {
            std::cout << ',' << block << ',' << rng_seed << ',' << row.steady_s << ',' << windows.has_value();
            if (!rank && !slot && windows)
            {
               std::cout << ',' << windows->cold_rank << ',' << windows->steady_rank << ',' << windows->four_rank
                         << ',' << windows->cold_ms << ',' << windows->setup_ms << ',' << windows->pc_setup_ms
                         << ',' << windows->steady_ms << ',' << windows->load_ms << ',' << windows->solve_ms
                         << ',' << windows->other_ms << ',' << windows->four_ms;
            }
            else { std::cout << std::string(11, ','); }
            std::cout << ',' << global_dofs << ',' << row.coarse_preassembly_s;
            if (options.amg_order != 1) { std::cout << ',' << amg_dofs; }
         }
         std::cout << ',' << options.HierarchyName(order) << ',' << components.MassName() << ',' << RootName(kind) << ',' << options.PAName() << '\n';
      }
   }
   if (production && !valid && mfem::Mpi::Root())
   {
      std::cerr << "Production cell did not pass field, timing, or memory checks; no window summary.\n";
   }
   return valid ? 0 : 1;
}
}

int main(int argc, char **argv)
{
   mfem::Mpi::Init(argc, argv);
   mfem::Hypre::Init();
   mfem::Device device("cpu");
   try { return Run(argc, argv); }
   catch (const std::exception &error)
   {
      if (mfem::Mpi::Root()) { std::cerr << error.what() << '\n'; }
      return 1;
   }
}
