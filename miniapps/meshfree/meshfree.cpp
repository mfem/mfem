#include "mfem.hpp"
#include "poisson_pilot.hpp"
#include "tests/meshfree_tests.hpp"

#include <charconv>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>

static_assert(__cplusplus >= 201703L, "The meshfree miniapp requires C++17.");

namespace mfem
{
namespace meshfree
{
namespace
{

/** @brief Demonstration-only identity using MFEM's device interface.
    Inputs and outputs must be pre-sized and have nonoverlapping storage.
    The operator retains no references to either vector. */
class SmokeIdentityOperator final : public Operator
{
public:
   /// Construct a square identity of the given size.
   explicit SmokeIdentityOperator(int size) : Operator(size) { }

   /// Return the memory class used by the configured MFEM device.
   MemoryClass GetMemoryClass() const override
   {
      return Device::GetMemoryClass();
   }

   /// Copy the input into the output using the configured device.
   void Mult(const Vector &input, Vector &output) const override
   {
      MFEM_VERIFY(input.Size() == Width() && output.Size() == Height(),
                  "Identity input/output sizes do not match the operator.");
      const real_t *input_values = input.Read();
      real_t *output_values = output.Write();
      const int size = Height();
      MFEM_FORALL(index, size,
      {
         output_values[index] = input_values[index];
      });
   }

   /// Apply the transpose identity with the same vector contract as Mult().
   void MultTranspose(const Vector &input, Vector &output) const override
   {
      Mult(input, output);
   }
};

real_t IdentityInputValue(int index, int iteration)
{
   return real_t((iteration == 0 ? 1 : -2) * (index + 1));
}

int CheckIdentityResult(const Vector &input, const Vector &result,
                        int iteration, const char *action, std::ostream &out)
{
   const real_t *input_values = input.HostRead();
   const real_t *result_values = result.HostRead();
   for (int index = 0; index < input.Size(); ++index)
   {
      const real_t expected = IdentityInputValue(index, iteration);
      if (input_values[index] != expected || result_values[index] != expected)
      {
         out << "Identity " << action << " failed: size=" << input.Size()
             << ", iteration=" << iteration << ", index=" << index
             << ", expected=" << expected << ", input=" << input_values[index]
             << ", output=" << result_values[index] << '\n';
         return 1;
      }
   }
   return 0;
}

int RunIdentitySmoke(std::ostream &out)
{
   const int sizes[] = {1, 17};
   for (const int size : sizes)
   {
      SmokeIdentityOperator identity(size);
      if (identity.Height() != size || identity.Width() != size ||
          identity.GetMemoryClass() != Device::GetMemoryClass())
      {
         out << "Identity operator dimensions or memory class are incorrect.\n";
         return 1;
      }

      Vector input(size), forward(size), transpose(size);
      input.UseDevice(true);
      forward.UseDevice(true);
      transpose.UseDevice(true);
      for (int iteration = 0; iteration < 2; ++iteration)
      {
         real_t *input_values = input.HostWrite();
         for (int index = 0; index < size; ++index)
         {
            input_values[index] = IdentityInputValue(index, iteration);
         }
         forward = std::numeric_limits<real_t>::quiet_NaN();
         transpose = std::numeric_limits<real_t>::quiet_NaN();

         identity.Mult(input, forward);
         if (CheckIdentityResult(input, forward, iteration, "Mult", out))
         {
            return 1;
         }
         identity.MultTranspose(input, transpose);
         if (CheckIdentityResult(input, transpose, iteration,
                                 "MultTranspose", out))
         {
            return 1;
         }
      }
   }
   out << "Identity smoke passed: sizes 1 and 17, two input states.\n";
   return 0;
}

#ifdef MFEM_USE_LAPACK
int RunLapackSmoke(std::ostream &out)
{
   const real_t smoke_tolerance = real_t(64) *
                                 std::numeric_limits<real_t>::epsilon();
   const real_t smoke_rank_threshold = real_t(3) * smoke_tolerance;
   const int known_ranks[] = {2, 1};
   for (const int expected_rank : known_ranks)
   {
      DenseMatrix matrix(2);
      matrix(0, 0) = real_t(3);
      matrix(1, 1) = expected_rank == 2 ? real_t(1) : real_t(0);
      Vector singular_values;
      matrix.SingularValues(singular_values);
      if (singular_values.Size() != 2)
      {
         out << "LAPACK smoke returned an incorrect singular-value count.\n";
         return 1;
      }
      const real_t *values = singular_values.HostRead();
      const real_t expected_small = expected_rank == 2 ? real_t(1) : real_t(0);
      if (!std::isfinite(values[0]) || !std::isfinite(values[1]) ||
          std::abs(values[0] - real_t(3)) > smoke_rank_threshold ||
          std::abs(values[1] - expected_small) > smoke_rank_threshold)
      {
         out << "LAPACK smoke singular-value mismatch for expected rank "
             << expected_rank << ": " << values[0] << ", " << values[1] << '\n';
         return 1;
      }
      const int rank = matrix.Rank(smoke_rank_threshold);
      if (rank != expected_rank)
      {
         out << "LAPACK smoke rank mismatch: expected " << expected_rank
             << ", got " << rank << '\n';
         return 1;
      }
   }
   out << "LAPACK smoke passed: known full-rank and rank-deficient matrices.\n"
       << "Toy thresholds only; no production unisolvency policy is tested.\n";
   return 0;
}
#endif

int RunDeviceMode(const std::string &mode, const std::string &device_config,
                  std::ostream &out)
{
   Device device(device_config);
   const Backend::Id requested = device_config == "debug" ? Backend::DEBUG_DEVICE :
                                 device_config == "cuda" ? Backend::CUDA :
                                 device_config == "hip" ? Backend::HIP : Backend::CPU;
   if (!Device::Allows(requested) || Device::Allows(~(Backend::CPU | requested)))
   {
      out << "Configured device differs from --device; check MFEM_DEVICE.\n";
      return 1;
   }
   device.Print(out);
   if (mode == "data") { return RunDataTests(out); }
   if (mode == "fem-search") { return RunFemSearchTests(out); }
   if (mode == "point-space") { return RunPointSpaceTests(out); }
   if (mode == "cloud") { return RunCloudTests(out); }
#ifdef MFEM_USE_LAPACK
   if (mode == "lapack") { return RunLapackSmoke(out); }
#ifdef MFEM_USE_DOUBLE
   if (mode == "rbf-fd") { return RunRbfFdTests(out); }
   if (mode == "rbf-setup") { return RunRbfSetupTests(out); }
   if (mode == "poisson") { return RunPoissonPilot(out); }
#endif
#endif
   return RunIdentitySmoke(out);
}

#ifdef MFEM_USE_MPI
int RunMpiSmoke(int &argc, char **&argv, const std::string &device_config,
                int expected_ranks)
{
   Mpi::Init(argc, argv);
   const int rank = Mpi::WorldRank();
   const int world_size = Mpi::WorldSize();
   std::ostringstream details;
   int local_status = RunDeviceMode("identity", device_config, details);
   if (local_status || rank == 0)
   {
      mfem::out << "MPI rank " << rank << ":\n" << details.str();
   }
   if (world_size != expected_ranks)
   {
      local_status = 1;
      if (rank == 0)
      {
         mfem::err << "MPI smoke expected " << expected_ranks
                   << " ranks, got " << world_size << '\n';
      }
   }
   int global_status = 1;
   const int mpi_status = MPI_Allreduce(&local_status, &global_status, 1,
                                        MPI_INT, MPI_MAX, MPI_COMM_WORLD);
   if (mpi_status != MPI_SUCCESS)
   {
      mfem::err << "MPI smoke status reduction failed on rank "
                << rank << '\n';
      global_status = 1;
   }
   if (rank == 0 && global_status == 0)
   {
      mfem::out << "MPI initialization smoke passed on " << world_size
                << " ranks; identity checks are rank-local only.\n";
   }
   Mpi::Finalize();
   return global_status;
}
#endif

}
}
}

int main(int argc, char *argv[])
{
   std::string smoke, problem;
   std::string device_config = "cpu";
   std::string expected_rank_text = "2";
   std::string contract_case;
   mfem::OptionsParser args(argc, argv);
   args.AddOption(&smoke, "-s", "--smoke",
                  "Smoke mode: identity, lapack, mpi, data, fem-search, point-space, cloud, rbf-setup, or rbf-fd.");
   args.AddOption(&problem, "-p", "--problem",
                  "Manufactured PDE pilot: poisson (CPU), instead of a smoke.");
   args.AddOption(&device_config, "-d", "--device",
                  "MFEM device: cpu, debug, cuda, or hip (when enabled).");
   args.AddOption(&expected_rank_text, "-np", "--expected-ranks",
                  "Expected positive MPI world size (default 2).");
   args.AddOption(&contract_case, "-cc", "--contract-case",
                  "Run one isolated invalid-input test instead of a smoke.");
   args.Parse();
   if (args.Help())
   {
      args.PrintHelp(mfem::out);
      return 0;
   }
   if (!args.Good())
   {
      args.PrintError(mfem::err);
      args.PrintUsage(mfem::err);
      return 1;
   }
   if (!problem.empty() && (problem != "poisson" || !smoke.empty() ||
                            !contract_case.empty() || device_config != "cpu"))
   {
      mfem::err << "Use --problem poisson with --device cpu, "
                << "without a smoke or contract case.\n";
      return 1;
   }
   if (smoke.empty()) { smoke = "identity"; }
   if (smoke != "identity" && smoke != "lapack" && smoke != "mpi" &&
       smoke != "data" && smoke != "fem-search" && smoke != "point-space" &&
       smoke != "cloud" && smoke != "rbf-fd" && smoke != "rbf-setup")
   {
      mfem::err << "Unknown --smoke mode: " << smoke << '\n';
      return 1;
   }
   if (device_config != "cpu" && device_config != "debug"
#ifdef MFEM_USE_CUDA
       && device_config != "cuda"
#endif
#ifdef MFEM_USE_HIP
       && device_config != "hip"
#endif
      )
   {
      mfem::err << "Unsupported --device: " << device_config
                << "; select a device enabled in this build.\n";
      return 1;
   }
   int expected_ranks = 0;
   const char *rank_text_end = expected_rank_text.data() +
                               expected_rank_text.size();
   const auto parsed_rank = std::from_chars(expected_rank_text.data(),
                                            rank_text_end, expected_ranks);
   if (parsed_rank.ec != std::errc() || parsed_rank.ptr != rank_text_end ||
       expected_ranks <= 0)
   {
      mfem::err << "--expected-ranks must be a positive integer "
                << "in int range.\n";
      return 1;
   }
#ifndef MFEM_USE_LAPACK
   if (smoke == "lapack")
   {
      mfem::err << "LAPACK smoke unavailable: MFEM_USE_LAPACK is disabled.\n";
      return 1;
   }
#endif
#if !defined(MFEM_USE_LAPACK) || !defined(MFEM_USE_DOUBLE)
   if (smoke == "rbf-fd" || smoke == "rbf-setup" || problem == "poisson")
   {
      mfem::err << "RBF-FD stencils require LAPACK and double precision.\n";
      return 1;
   }
#endif
   if (!contract_case.empty())
   {
      return mfem::meshfree::RunContractTest(contract_case);
   }
   if (smoke == "mpi")
   {
#ifdef MFEM_USE_MPI
      return mfem::meshfree::RunMpiSmoke(argc, argv, device_config,
                                        expected_ranks);
#else
      mfem::err << "MPI smoke unavailable: MFEM_USE_MPI is disabled.\n";
      return 1;
#endif
   }
   return mfem::meshfree::RunDeviceMode(problem.empty() ? smoke : problem,
                                        device_config, mfem::out);
}
