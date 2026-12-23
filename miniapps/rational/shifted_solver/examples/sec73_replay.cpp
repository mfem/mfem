#include "sec73_pcg.hpp"
#include "sec73_pmultigrid.hpp"
#include "sec73_saved_rhs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/resource.h>

namespace
{
using namespace sec73;

void Generate(mfem::ParFiniteElementSpace &space, int order, int block, Loads &loads)
{
   const auto &rule = mfem::IntRules.Get(mfem::Geometry::CUBE, 2*order+1);
   mfem::QuadratureSpace quadrature(*space.GetParMesh(), rule);
   mfem::QuadratureFunction normals(quadrature);
   mfem::ParLinearForm form(&space);
   using Integrator = mfem::QuadratureWhiteNoiseLFIntegrator;
   auto *staged = new Integrator(space, normals, Integrator::TensorKernel::Staged);
   staged->UseBasisCache(true);
   form.AddDomainIntegrator(staged);
   Require(form.SupportsDevice(), "Staged load assembly unavailable.");
   form.UseFastAssembly(true);
   for (int slot = 0; slot < draws; ++slot)
   {
      mfem::FillGaussian(normals, seed, space.GetMyRank(), DrawId(order, block, slot));
      form.Assemble();
      loads[slot].SetSize(space.GetTrueVSize());
      form.ParallelAssemble(loads[slot]);
      Require(!loads[slot].CheckFinite(), "Nonfinite generated RHS.");
   }
}

bool Write(const fs::path &path, const Header &header, const Loads &loads, int order, int block)
{
   std::ofstream output(path, std::ios::binary);
   output.write(reinterpret_cast<const char *>(header.data()), sizeof(header));
   for (int slot = 0; slot < draws; ++slot)
   {
      const auto &load = loads[slot];
      const Word record[] = {DrawId(order, block, slot), Hash(load.HostRead(), Bytes(load))};
      output.write(reinterpret_cast<const char *>(record), sizeof(record));
      output.write(reinterpret_cast<const char *>(load.HostRead()), Bytes(load));
   }
   output.close();
   return output.good();
}


bool Replay(mfem::ParFiniteElementSpace &space, int cells, int order, int block, const char *smoother,
            const hybrid::Sec73CycleOptions &options, const Loads &loads, const Fingerprints &hashes)
{
   const MPI_Comm comm = space.GetComm();
   const int rank = space.GetMyRank();
   std::array<Fingerprints, 2> both_hashes;
   MPI_Gather(hashes.data(), draws, MPI_UINT64_T, both_hashes.data(), draws, MPI_UINT64_T, 0, comm);
   std::array<hybrid::Sec73PCGResult, draws> results;
   std::array<double, draws+2> times;
   hybrid::Sec73Q1Components components(*space.GetParMesh());
   MPI_Barrier(comm);
   const double start = MPI_Wtime();
   const auto &rule = mfem::IntRules.Get(mfem::Geometry::CUBE, 2*order+1);
   mfem::ConstantCoefficient reaction(4.0);
   mfem::ParBilinearForm form(&space);
   form.SetAssemblyLevel(mfem::AssemblyLevel::PARTIAL);
   form.AddDomainIntegrator(new mfem::DiffusionIntegrator(&rule));
   form.AddDomainIntegrator(new mfem::MassIntegrator(reaction, &rule));
   form.Assemble();
   mfem::Array<int> essential;
   mfem::OperatorPtr fine(mfem::Operator::ANY_TYPE);
   form.FormSystemMatrix(essential, fine);
   hybrid::Sec73PMultigrid cycle(form, *fine, options, components);
   hybrid::Sec73PCG solver(comm, *fine, cycle);
   mfem::Vector solution(space.GetTrueVSize());
   double last = MPI_Wtime();
   times[0] = last - start;
   for (int slot = 0; slot < draws; ++slot)
   {
      results[slot] = solver.Solve(loads[slot], solution);
      const double end = MPI_Wtime();
      times[slot+1] = end - last;
      last = end;
   }
   times.back() = last - start;
   std::array<decltype(times), 2> both_times;
   MPI_Gather(times.data(), times.size(), MPI_DOUBLE, both_times.data(), times.size(), MPI_DOUBLE, 0, comm);
   struct rusage usage{};
   Require(getrusage(RUSAGE_SELF, &usage) == 0, "Cannot read process high-water RSS.");
   long peak_kib = usage.ru_maxrss;
   MPI_Allreduce(MPI_IN_PLACE, &peak_kib, 1, MPI_LONG, MPI_SUM, comm);
   bool valid = peak_kib <= 48L*1024*1024;
   for (const auto &result : results) { valid &= result.status == hybrid::Sec73PCGStatus::Converged; }
   if (rank == 0)
   {
      const int critical = both_times[1].back() > both_times[0].back() ? 1 : 0;
      const auto &time = both_times[critical];
      const bool polynomial = options.smoother >= hybrid::Sec73Smoother::First && order > 1;
      const int passes = order == 1 ? 0 : options.smoothing_passes;
      const int applications = 2*passes*(polynomial ? options.polynomial_degree : 1);
      std::cout << "cells,order,block,smoother,poly,passes,middle,amg_sweeps,pa_per_high_level_per_cycle,"
                << "draw,hash0,hash1,status,iterations,restarts,true_residual,solve_s,setup_s,total_s,"
                << "score_s,critical_rank,sum_peak_rss_kib\n" << std::setprecision(17);
      for (int slot = 0; slot < draws; ++slot)
      {
         const auto &result = results[slot];
         std::cout << cells << ',' << order << ',' << block << ',' << (order == 1 ? "none" : smoother) << ','
                   << (polynomial ? options.polynomial_degree : 0) << ',' << passes << ','
                   << options.HasIntermediateLevel(order) << ',' << options.amg_sweeps << ',' << applications
                   << ',' << DrawId(order, block, slot) << ',' << std::hex << both_hashes[0][slot] << ','
                   << both_hashes[1][slot] << std::dec << ',' << Status(result.status) << ',' << result.iterations
                   << ',' << result.restarts << ',' << result.relative_residual << ',' << time[slot+1] << ','
                   << time[0] << ',' << time.back() << ',' << (valid ? time.back()/draws : std::numeric_limits<double>::quiet_NaN())
                   << ',' << critical << ',' << peak_kib << '\n';
      }
   }
   return valid;
}

int Run(int argc, char *argv[])
{
   int cells = 16, order = 1, block = 0;
   const char *mode = "", *root = "", *smoother = "l1";
   hybrid::Sec73CycleOptions options;
   mfem::OptionsParser cli(argc, argv);
   cli.AddOption(&mode, "-m", "--mode", "generate, verify or replay", true);
   cli.AddOption(&root, "-d", "--directory", "Parent directory for saved RHS blocks", true);
   cli.AddOption(&cells, "-n", "--cells", "Cartesian cells per axis");
   cli.AddOption(&order, "-p", "--order", "Polynomial degree (1, 2, 4, 6 or 8)");
   cli.AddOption(&block, "-b", "--block", "Tuning block (0 for screen, 1-3 for confirmation)");
   cli.AddOption(&smoother, "-s", "--smoother", "l1, jacobi, first, fourth or opt-fourth");
   cli.AddOption(&options.polynomial_degree, "-k", "--poly", "Chebyshev degree (2 or 4)");
   cli.AddOption(&options.smoothing_passes, "-v", "--passes", "Matched pre/post passes (1 or 2)");
   cli.AddOption(&options.amg_sweeps, "-a", "--amg-sweeps", "Matched BoomerAMG sweeps (1 or 2)");
   cli.AddOption(&options.intermediate_level, "-mid", "--middle", "-nm", "--no-middle", "Intermediate p-level");
   cli.Parse();
   const bool generate = !std::strcmp(mode, "generate"), verify = !std::strcmp(mode, "verify");
   const std::array<std::string, 5> names = {"l1", "jacobi", "first", "fourth", "opt-fourth"};
   const auto found = std::find(names.begin(), names.end(), smoother);
   if (!cli.Good() || (!generate && !verify && std::strcmp(mode, "replay")) || found == names.end() ||
       !hybrid::Sec73SupportedOrder(order) || cells < 2 || cells > 48 || cells*order > 96 || cells % 2 || block < 0 || block > 3 ||
       mfem::Mpi::WorldSize() != 2)
   {
      if (mfem::Mpi::Root()) { cli.PrintUsage(std::cerr); }
      return 1;
   }
   options.smoother = static_cast<hybrid::Sec73Smoother>(found - names.begin());
   mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(cells, cells, cells, mfem::Element::HEXAHEDRON,
                                                   1.0, 1.0, 1.0, false);
   mfem::Array<int> partition(serial.GetNE());
   for (int element = 0; element < serial.GetNE(); ++element) { partition[element] = element % cells >= cells/2; }
   mfem::ParMesh mesh(MPI_COMM_WORLD, serial, partition.GetData());
   mfem::H1_FECollection collection(order, 3, mfem::BasisType::GaussLobatto);
   mfem::ParFiniteElementSpace space(&mesh, &collection);
   const Header header = Layout(space, cells, order, block);
   const auto dir = fs::path(root) / ("n" + std::to_string(cells) + "-q" + std::to_string(order) + "-b" + std::to_string(block));
   const auto path = dir / ("rank" + std::to_string(space.GetMyRank()) + ".rhs");
   Loads loads;
   Fingerprints hashes;
   if (generate)
   {
      std::error_code error;
      Require(!mfem::Mpi::Root() || fs::create_directories(dir, error), "Cannot create a new RHS block (no overwrites).");
      Generate(space, order, block, loads);
      Require(Write(path, header, loads, order, block), "Failed to write a complete RHS block.");
      return 0;
   }
   Require(Read(path, header, loads, hashes, order, block), "Missing, mismatched or corrupt true-DOF RHS block.");
   if (verify)
   {
      Loads regenerated;
      Generate(space, order, block, regenerated);
      for (int slot = 0; slot < draws; ++slot)
      {
         Require(!std::memcmp(loads[slot].HostRead(), regenerated[slot].HostRead(), Bytes(loads[slot])),
                 "Saved and regenerated RHS differ.");
      }
      return 0;
   }
   return Replay(space, cells, order, block, smoother, options, loads, hashes) ? 0 : 1;
}
}

int main(int argc, char *argv[])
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
