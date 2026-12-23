# Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
# at the Lawrence Livermore National Laboratory. All Rights reserved. See files
# LICENSE and NOTICE for details. LLNL-CODE-806117.
#
# This file is part of the MFEM library. For more information and source code
# availability visit https://mfem.org.
#
# MFEM is free software; you can redistribute it and/or modify it under the
# terms of the BSD-3 license. We welcome feedback and contributions, see file
# CONTRIBUTING.md for details.

# Rosetta will have x86 as a physical CPU, so we need CMAKE_OSX_ARCHITECTURES case too.
if (${CMAKE_SYSTEM_PROCESSOR} MATCHES "ppc|ppc64" OR (APPLE AND "${CMAKE_OSX_ARCHITECTURES}" MATCHES "ppc|ppc64"))
   set(MFEM_PERF_CXX_ARCH_FLAGS "-mcpu=native" "-mtune=native")
elseif (APPLE AND ${CMAKE_SYSTEM_PROCESSOR} MATCHES "arm64")
   set(MFEM_PERF_CXX_ARCH_FLAGS "-mcpu=apple-m1")
elseif (${CMAKE_SYSTEM_PROCESSOR} MATCHES "riscv64")
   set(MFEM_PERF_CXX_ARCH_FLAGS "-march=rv64gc")
else()
   set(MFEM_PERF_CXX_ARCH_FLAGS "-march=native")
endif()

set(PERFORMANCE_CXX_OPTIONS)
if ((${CMAKE_CXX_COMPILER_ID} MATCHES "Clang") OR
    (${CMAKE_CXX_COMPILER_ID} MATCHES "IntelLLVM"))
  list(APPEND PERFORMANCE_CXX_OPTIONS
    ${MFEM_PERF_CXX_ARCH_FLAGS}
    "-fcolor-diagnostics"
    "-fvectorize"
    "-fslp-vectorize"
    "-ffp-contract=fast")
elseif (${CMAKE_CXX_COMPILER_ID} MATCHES "GNU")
  list(APPEND PERFORMANCE_CXX_OPTIONS
    ${MFEM_PERF_CXX_ARCH_FLAGS}
    "-Wall")
  if (NOT MFEM_USE_CUDA)
     list(APPEND PERFORMANCE_CXX_OPTIONS "-pedantic")
  endif()
  if (NOT MFEM_USE_SIMD)
    list(APPEND PERFORMANCE_CXX_OPTIONS "--param" "max-completely-peel-times=3")
  endif()
elseif (${CMAKE_CXX_COMPILER_ID} MATCHES "Intel")
  list(APPEND PERFORMANCE_CXX_OPTIONS "-xHost")
endif()

add_mfem_miniapp(performance_ex1
  MAIN ex1.cpp
  LIBRARIES mfem
  EXTRA_OPTIONS ${PERFORMANCE_CXX_OPTIONS})

add_mfem_miniapp(white_noise_bench
  MAIN white_noise_bench.cpp
  EXTRA_HEADERS white_noise_cholesky_kernels.hpp white_noise_cholesky_native.hpp
  LIBRARIES mfem)

if (MFEM_USE_CUDA)
  target_link_libraries(white_noise_bench PRIVATE CUDA::cusolver)
endif()

if (MFEM_USE_MPI AND MFEM_USE_HIP)
  add_executable(white_noise_bench_4gpu EXCLUDE_FROM_ALL white_noise_bench.cpp)
  target_link_libraries(white_noise_bench_4gpu PRIVATE mfem)
endif()

if (MFEM_ENABLE_TESTING)
  function(add_white_noise_smoke geometry space vdim ordering order)
    set(test_name white_noise_bench_${geometry}_${space}_v${vdim})
    set(test_args -g ${geometry} -s ${space} -vd ${vdim} -ord ${ordering}
      -o ${order} -n 1 -ns 2 -nb 2 -nw 1 -nv 512)
    set(ranks ${MFEM_MPI_NP})
    if (ARGC GREATER 5)
      string(APPEND test_name _${ARGV5})
      list(APPEND test_args -d ${ARGV5})
      set(ranks 1)
    endif()
    if (ARGC GREATER 6)
      string(APPEND test_name _p${order}_${ARGV6})
      list(APPEND test_args -m ${ARGV6})
    endif()
    if (MFEM_USE_MPI)
      add_test(NAME ${test_name}
        COMMAND ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:white_noise_bench> ${test_args}
        ${MPIEXEC_POSTFLAGS})
    else()
      add_test(NAME ${test_name} COMMAND white_noise_bench ${test_args})
    endif()
    set_tests_properties(${test_name} PROPERTIES TIMEOUT 60 LABELS "white-noise")
  endfunction()
  add_white_noise_smoke(quad h1 1 nodes 1)
  add_white_noise_smoke(tri l2 3 vdim 1)
  add_white_noise_smoke(hex h1 3 nodes 1)
  add_white_noise_smoke(tet l2 1 vdim 0)
  add_white_noise_smoke(quad h1 2 vdim 5)
  add_white_noise_smoke(quad h1 1 nodes 2 cpu legacy)
  set_tests_properties(white_noise_bench_quad_h1_v1_cpu_p2_legacy PROPERTIES
    PASS_REGULAR_EXPRESSION ",legacy,[-+0-9.,eE]*,512,,[-+0-9.eE]+,[-+0-9.eE]+,,")
  add_white_noise_smoke(tri h1 2 nodes 10 cpu chol-mfem)
  add_white_noise_smoke(hex h1 1 nodes 4 cpu fused)
  add_white_noise_smoke(hex l2 2 vdim 6 cpu fused)
  foreach(backend IN ITEMS cuda hip)
    string(TOUPPER "${backend}" backend_upper)
    if (MFEM_USE_${backend_upper})
      add_white_noise_smoke(hex h1 1 nodes 1 ${backend} fused)
      add_white_noise_smoke(hex l2 2 vdim 6 ${backend} fused)
      add_white_noise_smoke(hex h1 1 nodes 10 ${backend} fused)
    endif()
  endforeach()
  if (MFEM_USE_CUDA)
    add_white_noise_smoke(quad h1 1 nodes 4 cuda fast)
    add_white_noise_smoke(hex h1 1 nodes 10 cuda fast)
    add_white_noise_smoke(quad h1 2 vdim 5 cuda)
    add_white_noise_smoke(tet l2 2 nodes 3 cuda)
    add_white_noise_smoke(tri h1 2 nodes 10 cuda cholesky)
  endif()
endif()

if (MFEM_ENABLE_TESTING)
  add_test(NAME performance_ex1_ser
    COMMAND performance_ex1 -no-vis -r 2)
endif()

if (MFEM_USE_MPI)
  add_mfem_miniapp(performance_ex1p
    MAIN ex1p.cpp
    LIBRARIES mfem
    EXTRA_OPTIONS ${PERFORMANCE_CXX_OPTIONS})

  if (MFEM_ENABLE_TESTING)
    add_test(NAME performance_ex1p_np=${MFEM_MPI_NP}
      COMMAND ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} ${MFEM_MPI_NP}
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:performance_ex1p> -no-vis -rs 2
      ${MPIEXEC_POSTFLAGS})
  endif()
endif()
