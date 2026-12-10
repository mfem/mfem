// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#define CATCH_CONFIG_RUNNER
#include "mfem.hpp"
using namespace mfem;

#define CATCH_CONFIG_RUNNER
#include "run_unit_tests.hpp"

using namespace mfem;
#ifndef _WIN32 // Debug device specific tests, not supported on Windows
#include <unistd.h>

struct NullBuf: public std::streambuf { int overflow(int c) override { return c; }};

#include <iosfwd>
#include <csetjmp>
#include <csignal>
#include <cstdlib>

static void TestMemoryTypes(MemoryType mt, bool use_dev, int N = 1024)
{
   Memory<real_t> mem(N, mt);
   REQUIRE(mem.Capacity() == N);
   Vector y;
   y.NewMemoryAndSize(mem, N, true);
   y.UseDevice(use_dev);
   y = 0.0;
   y.HostWrite();
   y[0] = -1.0;
   y.Write();
   y = 1.0;
   y.HostReadWrite();
   y[0] = 0.0;
   REQUIRE(y*y == MFEM_Approx(N-1));
   y.Destroy();
}

static void ScanMemoryTypes()
{
   auto &inst = MemoryManager::Instance();
   const auto h_mt = inst.GetHostMemoryType(),
              d_mt = inst.GetDeviceMemoryType();
   TestMemoryTypes(h_mt, true), TestMemoryTypes(d_mt, true);
   TestMemoryTypes(h_mt, false), TestMemoryTypes(d_mt, false);
}

static void MmuCatch(const int N = 1024)
{
   Vector Y(N);
   Y.UseDevice(true);
   static real_t *h_Y = Y.GetData(); // store host address
   Y = 0.0; // use Y on the device
   // using h_Y raises an MFEM abort that needs to be caught with a new handler
   static jmp_buf env;
   struct sigaction sa;
   sa.sa_flags = SA_SIGINFO;
   sigemptyset(&sa.sa_mask);
   static volatile bool caught_illegal_memory_access = false;
   sa.sa_sigaction = [](int, siginfo_t *si, void*)
   {
      REQUIRE(si->si_addr == h_Y);
      caught_illegal_memory_access = true;
      mfem::out << "Illegal memory access caught at " << si->si_addr << std::endl;
      std::longjmp(env, EXIT_FAILURE); // noreturn, setjmp returns EXIT_FAILURE
   };
   // set the new handlers
   REQUIRE(sigaction(SIGBUS, &sa, nullptr) != -1); // macOS
   REQUIRE(sigaction(SIGSEGV, &sa, nullptr) != -1); // Linux

   if (setjmp(env) == EXIT_SUCCESS) // save the execution context to env
   {
      h_Y[0] = 0.0; // raises a SIGBUS, handler, longjmp
      REQUIRE(false); // should not be here
   }
   REQUIRE(caught_illegal_memory_access); // rewinding to env through setjmp
}

static void Aliases(const int N = 0x1234)
{
   Vector S(2*3*N + N);
   S.UseDevice(true);
   S = -1.0;
   GridFunction X,V,E;
   const int Xsz = 3*N, Vsz = 3*N, Esz = N;
   X.NewMemoryAndSize(Memory<real_t>(S.GetMemory(), 0, Xsz), Xsz, true);
   V.NewMemoryAndSize(Memory<real_t>(S.GetMemory(), Xsz, Vsz), Vsz, true);
   E.NewMemoryAndSize(Memory<real_t>(S.GetMemory(), Xsz + Vsz, Esz), Esz, true);
   X = 1.0;
   S.HostWrite();
   S = -1.0;
   X.Write();
   X = 1.0;
   S.HostRead();
   REQUIRE(S*S == MFEM_Approx(7.0*N));
   V = 2.0;
   REQUIRE(S*S == MFEM_Approx(16.0*N));
   E = 3.0;
   REQUIRE(S*S == MFEM_Approx(24.0*N));
}

TEST_CASE("Array::MakeRef", "[DebugDevice]")
{
   Array<int> x(1), y;
   y.MakeRef(x);
   x.Read();
   REQUIRE_NOTHROW(y.Read());
}

TEST_CASE("DenseMatrixStack data access preserves dimensions", "[DebugDevice]")
{
   Array<int> ni{2, 1};
   Array<int> nj{1, 3};
   DenseMatrixStack matrices(ni, nj, 2);

   // Write() only exposes matrix entries; no device code writes metadata.
   REQUIRE(matrices.Write() != nullptr);
   const real_t *data = matrices.HostRead();

   REQUIRE(matrices.SizeK() == 2);
   REQUIRE(matrices.SizeI(0) == 2);
   REQUIRE(matrices.SizeJ(0) == 1);
   REQUIRE(matrices.SizeI(1) == 1);
   REQUIRE(matrices.SizeJ(1) == 3);
   REQUIRE(matrices.TotalSize() == 5);
   const DenseMatrixStack &const_matrices = matrices;
   REQUIRE(const_matrices.GetData(1) == data + 2);
}

TEST_CASE("MemoryManager/DebugDevice", "[DebugDevice]")
{
   // If MFEM_MEMORY is set, we can start with some non-empty maps,
   // we need to use the number of pointers and aliases there already are
   // present in the maps
   struct NullBuffer: public std::streambuf
   {
      int overflow(int c) override { return c; }
   } null_buffer;
   auto& inst = MemoryManager::Instance();
   std::ostream dev_null(&null_buffer);
   const auto n_ptr = inst.PrintPtrs(dev_null);
   const auto pagesize = sysconf(_SC_PAGE_SIZE);
   REQUIRE(pagesize > 0);

   for (int n = 1; n < 2*pagesize; n+=7)
   {
      Aliases(n);
      REQUIRE(inst.PrintPtrs(dev_null) == n_ptr);
   }

   MmuCatch(pagesize / sizeof(real_t));
   ScanMemoryTypes();

   REQUIRE(inst.PrintPtrs(dev_null) == n_ptr);
}

#if defined(MFEM_USE_MPI) && !defined(HYPRE_USING_GPU)
TEST_CASE("HypreParVector/DebugDevice", "[DebugDevice]")
{
   // The debug device must not protect the host memory of a HypreParVector,
   // which MFEM did not allocate: mprotect would also protect the rest of its
   // page.
   const auto pagesize = sysconf(_SC_PAGE_SIZE);
   REQUIRE(pagesize > 0);
   void *mem = nullptr;
   REQUIRE(posix_memalign(&mem, pagesize, pagesize) == 0);
   real_t *page = static_cast<real_t*>(mem);
   const int n = 8, m = pagesize/sizeof(real_t);
   page[m-1] = 1.0; // other data on the page of the vector
   HYPRE_BigInt col[2] = {0, n};
   {
      HypreParVector x(MPI_COMM_SELF, n, page, col);
      x.UseDevice(true);
      x = 0.0; // write to the device copy
      REQUIRE(page[m-1] == 1.0); // read the host page
   }
   free(page);

   // hypre allocates the data of this vector
   HypreParVector y(MPI_COMM_SELF, n, col);
   REQUIRE(y.GetMemory().GetHostMemoryType() == MemoryType::HOST);

   // An MFEM allocation already has a registration. Reuse it so writes
   // through the hypre wrapper also update the original vector's validity.
   Vector backing(n);
   backing.UseDevice(true);
   backing = 1.0;
   {
      HypreParVector alias(MPI_COMM_SELF, n, backing.HostReadWrite(), col);
      alias.UseDevice(true);
      alias = 2.0;
      REQUIRE(backing.Sum() == MFEM_Approx(2.0*n));
      const real_t *host = backing.HostRead();
      REQUIRE(host[0] == MFEM_Approx(2.0));
      REQUIRE(host[n-1] == MFEM_Approx(2.0));
   }
   backing = 3.0;
   REQUIRE(backing.Sum() == MFEM_Approx(3.0*n));
}
#endif // MFEM_USE_MPI && !HYPRE_USING_GPU

#endif // _WIN32

int main(int argc, char *argv[])
{
#if defined(MFEM_USE_MPI) && !defined(HYPRE_USING_GPU) && !defined(_WIN32)
   Mpi::Init();
   Hypre::Init();
#endif
   Device device("debug");
   return RunCatchSession(argc, argv, {"[DebugDevice]"});
}
