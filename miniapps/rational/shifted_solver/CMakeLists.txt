cmake_minimum_required(VERSION 3.18)
project(HybridShiftedSolver VERSION 0.1.0 LANGUAGES CXX)

find_package(MFEM CONFIG REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)
if(NOT MFEM_USE_MPI OR NOT MFEM_USE_DOUBLE)
  message(FATAL_ERROR "The shifted solver requires MPI-enabled, double-precision MFEM.")
endif()

add_library(hybrid_shifted_solver
  src/legacy_shifted_solver.cpp src/p1_amg_vcycle.cpp src/affine_shifted_matrix.cpp
  src/sec73_pmultigrid.cpp src/sec73_pcg.cpp)
add_library(hybrid::shifted_solver ALIAS hybrid_shifted_solver)
target_compile_features(hybrid_shifted_solver PUBLIC cxx_std_17)
target_include_directories(hybrid_shifted_solver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hybrid_shifted_solver PUBLIC mfem MPI::MPI_CXX)
target_compile_options(hybrid_shifted_solver PRIVATE -Wall -Wextra -Wpedantic)

add_executable(single_shift examples/single_shift.cpp)
target_link_libraries(single_shift PRIVATE hybrid::shifted_solver)
target_compile_options(single_shift PRIVATE -Wall -Wextra -Wpedantic)

add_executable(sec73_replay examples/sec73_replay.cpp)
target_link_libraries(sec73_replay PRIVATE hybrid::shifted_solver)
target_compile_options(sec73_replay PRIVATE -Wall -Wextra -Wpedantic)

add_executable(sec73_pilot examples/sec73_pilot.cpp)
target_link_libraries(sec73_pilot PRIVATE hybrid::shifted_solver)
target_compile_options(sec73_pilot PRIVATE -Wall -Wextra -Wpedantic)

option(SEC73_MPI_DIAGNOSTICS "Build the separate Linux/static-MFEM MPI replay with setup probes" OFF)
if(SEC73_MPI_DIAGNOSTICS)
  get_target_property(mfem_type mfem TYPE)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT mfem_type STREQUAL "STATIC_LIBRARY" OR
     NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
    message(FATAL_ERROR "The Section 7.3 setup probes require static double-precision MFEM, Linux and the GNU C++ ABI.")
  endif()
  add_executable(sec73_pilot_mpi examples/sec73_pilot.cpp examples/sec73_mpi_trace.cpp examples/sec73_mpi_probes.cpp)
  target_link_libraries(sec73_pilot_mpi PRIVATE hybrid::shifted_solver)
  target_compile_definitions(sec73_pilot_mpi PRIVATE SEC73_MPI_REPLAY)
  target_compile_options(sec73_pilot_mpi PRIVATE -Wall -Wextra -Wpedantic)
  foreach(probe HYPRE_BoomerAMGSetup _ZNK4mfem19QuadratureSpaceBase10GetWeightsEv
                _ZN4mfem15CholeskyFactors6FactorEid _ZN4mfem15ParBilinearForm8AssembleEi)
    target_link_options(sec73_pilot_mpi PRIVATE "LINKER:--wrap=${probe}")
  endforeach()
endif()

include(CTest)
set(SHIFTED_SOLVER_GPU_DEVICE "" CACHE STRING "Opt-in GPU tests: cuda or hip")
if(BUILD_TESTING)
  add_executable(test_sec73_production_windows tests/test_sec73_production_windows.cpp)
  target_link_libraries(test_sec73_production_windows PRIVATE hybrid::shifted_solver)
  target_compile_options(test_sec73_production_windows PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME sec73_production_windows COMMAND test_sec73_production_windows)
  add_test(NAME sec73_production_np2 COMMAND ${CMAKE_COMMAND}
    -Ddriver=$<TARGET_FILE:sec73_pilot> -Dlauncher=${MPIEXEC_EXECUTABLE}
    -Dnp_flag=${MPIEXEC_NUMPROC_FLAG} "-Dpreflags=${MPIEXEC_PREFLAGS}" "-Dpostflags=${MPIEXEC_POSTFLAGS}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/sec73_production.cmake)
  set_tests_properties(sec73_production_np2 PROPERTIES PROCESSORS 2 TIMEOUT 120
    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  if(SEC73_MPI_DIAGNOSTICS)
    add_test(NAME sec73_mpi_replay_np2 COMMAND ${CMAKE_COMMAND}
      -Dtrace=$<TARGET_FILE:sec73_pilot_mpi> -Dpilot=$<TARGET_FILE:sec73_pilot> -Dlauncher=${MPIEXEC_EXECUTABLE}
      -Dnp_flag=${MPIEXEC_NUMPROC_FLAG} "-Dpreflags=${MPIEXEC_PREFLAGS}" "-Dpostflags=${MPIEXEC_POSTFLAGS}"
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/sec73_mpi_replay.cmake)
    set_tests_properties(sec73_mpi_replay_np2 PROPERTIES PROCESSORS 2 TIMEOUT 120
      ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  endif()
  add_test(NAME sec73_saved_loads_np2 COMMAND ${CMAKE_COMMAND}
    -Ddriver=$<TARGET_FILE:sec73_replay> -Dpilot=$<TARGET_FILE:sec73_pilot> -Dlauncher=${MPIEXEC_EXECUTABLE}
    -Dnp_flag=${MPIEXEC_NUMPROC_FLAG} "-Dpreflags=${MPIEXEC_PREFLAGS}" "-Dpostflags=${MPIEXEC_POSTFLAGS}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/sec73_saved_loads.cmake)
  set_tests_properties(sec73_saved_loads_np2 PROPERTIES PROCESSORS 2 TIMEOUT 120
    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  add_executable(test_shifted_solver tests/test_shifted_solver.cpp)
  target_link_libraries(test_shifted_solver PRIVATE hybrid::shifted_solver)
  target_compile_options(test_shifted_solver PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(test_p1_amg_vcycle tests/test_p1_amg_vcycle.cpp)
  target_link_libraries(test_p1_amg_vcycle PRIVATE hybrid::shifted_solver)
  target_compile_options(test_p1_amg_vcycle PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(test_essential_true_dofs tests/test_essential_true_dofs.cpp)
  target_link_libraries(test_essential_true_dofs PRIVATE hybrid::shifted_solver)
  target_compile_options(test_essential_true_dofs PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(test_shift_cache tests/test_shift_cache.cpp)
  target_link_libraries(test_shift_cache PRIVATE hybrid::shifted_solver)
  target_compile_options(test_shift_cache PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(test_sec73_patch tests/test_sec73_patch.cpp tests/sec73_smoothers.cpp)
  target_link_libraries(test_sec73_patch PRIVATE hybrid::shifted_solver)
  target_compile_options(test_sec73_patch PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(test_sec73_pcg tests/test_sec73_pcg.cpp)
  target_link_libraries(test_sec73_pcg PRIVATE hybrid::shifted_solver)
  target_compile_options(test_sec73_pcg PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME sec73_pcg_controls_np2
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_sec73_pcg> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(sec73_pcg_controls_np2 PROPERTIES PROCESSORS 2 TIMEOUT 120
    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  foreach(degree 1 2 4 6 8)
    add_test(NAME sec73_patch_q${degree}_np2
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_sec73_patch> ${MPIEXEC_POSTFLAGS}
      --order ${degree})
    set_tests_properties(sec73_patch_q${degree}_np2 PROPERTIES PROCESSORS 2 TIMEOUT 120
      ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  endforeach()
  foreach(ranks 1 2)
    foreach(backend cpu debug)
      add_test(NAME shift_cache_${backend}_np${ranks}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_shift_cache>
        ${MPIEXEC_POSTFLAGS} --device ${backend})
      set_tests_properties(shift_cache_${backend}_np${ranks} PROPERTIES
        TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endforeach()
    add_test(NAME shifted_solver_cpu_np${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_shifted_solver>
      ${MPIEXEC_POSTFLAGS} --device cpu)
    set_tests_properties(shifted_solver_cpu_np${ranks} PROPERTIES
      TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    add_test(NAME p1_amg_vcycle_cpu_np${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_p1_amg_vcycle>
      ${MPIEXEC_POSTFLAGS} --device cpu)
    set_tests_properties(p1_amg_vcycle_cpu_np${ranks} PROPERTIES
      TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    add_test(NAME essential_true_dofs_cpu_np${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_essential_true_dofs>
      ${MPIEXEC_POSTFLAGS} --device cpu)
    set_tests_properties(essential_true_dofs_cpu_np${ranks} PROPERTIES
      TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  endforeach()
  add_test(NAME single_shift_example
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:single_shift>
    ${MPIEXEC_POSTFLAGS} --device cpu)
  set_tests_properties(single_shift_example PROPERTIES
    TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  foreach(dimension 2 3)
    add_test(NAME single_shift_p1_amg_${dimension}d
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:single_shift>
      ${MPIEXEC_POSTFLAGS} --device cpu --dimension ${dimension}
      --cells 3 --order 4 --preconditioner p1-amg --smoother-degree 3)
    set_tests_properties(single_shift_p1_amg_${dimension}d PROPERTIES
      TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    add_test(NAME single_shift_diagonal_${dimension}d
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:single_shift>
      ${MPIEXEC_POSTFLAGS} --device cpu --dimension ${dimension}
      --cells 3 --order 4 --preconditioner diagonal --shift 1e4)
    set_tests_properties(single_shift_diagonal_${dimension}d PROPERTIES
      TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  endforeach()
  foreach(preconditioner amg p1-amg diagonal)
    add_test(NAME single_shift_dirichlet_${preconditioner}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:single_shift>
      ${MPIEXEC_POSTFLAGS} --device cpu --dimension 3 --cells 3 --order 3
      --preconditioner ${preconditioner} --dirichlet)
    set_tests_properties(single_shift_dirichlet_${preconditioner} PROPERTIES
      TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  endforeach()
  add_test(NAME single_shift_dirichlet_all_dofs
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:single_shift>
    ${MPIEXEC_POSTFLAGS} --device cpu --cells 1 --order 1
    --preconditioner p1-amg --dirichlet)
  set_tests_properties(single_shift_dirichlet_all_dofs PROPERTIES
    TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  if(SHIFTED_SOLVER_GPU_DEVICE)
    if(NOT SHIFTED_SOLVER_GPU_DEVICE MATCHES "^(cuda|hip)$")
      message(FATAL_ERROR "SHIFTED_SOLVER_GPU_DEVICE must be cuda or hip.")
    endif()
    add_test(NAME shift_cache_gpu
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_shift_cache>
      ${MPIEXEC_POSTFLAGS} --device ${SHIFTED_SOLVER_GPU_DEVICE})
    set_tests_properties(shift_cache_gpu PROPERTIES
      TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    add_test(NAME shifted_solver_gpu
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_shifted_solver>
      ${MPIEXEC_POSTFLAGS} --device ${SHIFTED_SOLVER_GPU_DEVICE})
    set_tests_properties(shifted_solver_gpu PROPERTIES
      TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    add_test(NAME p1_amg_vcycle_gpu
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_p1_amg_vcycle>
      ${MPIEXEC_POSTFLAGS} --device ${SHIFTED_SOLVER_GPU_DEVICE})
    set_tests_properties(p1_amg_vcycle_gpu PROPERTIES
      TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    add_test(NAME essential_true_dofs_gpu
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_essential_true_dofs>
      ${MPIEXEC_POSTFLAGS} --device ${SHIFTED_SOLVER_GPU_DEVICE})
    set_tests_properties(essential_true_dofs_gpu PROPERTIES
      TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  endif()
endif()
