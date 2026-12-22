cmake_minimum_required(VERSION 3.18)
project(HybridShiftedSolver VERSION 0.1.0 LANGUAGES CXX)

find_package(MFEM CONFIG REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)
if(NOT MFEM_USE_MPI OR NOT MFEM_USE_DOUBLE)
  message(FATAL_ERROR "The shifted solver requires MPI-enabled, double-precision MFEM.")
endif()

add_library(hybrid_shifted_solver
  src/legacy_shifted_solver.cpp src/p1_amg_vcycle.cpp src/affine_shifted_matrix.cpp)
add_library(hybrid::shifted_solver ALIAS hybrid_shifted_solver)
target_compile_features(hybrid_shifted_solver PUBLIC cxx_std_17)
target_include_directories(hybrid_shifted_solver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hybrid_shifted_solver PUBLIC mfem MPI::MPI_CXX)
target_compile_options(hybrid_shifted_solver PRIVATE -Wall -Wextra -Wpedantic)

add_executable(single_shift examples/single_shift.cpp)
target_link_libraries(single_shift PRIVATE hybrid::shifted_solver)
target_compile_options(single_shift PRIVATE -Wall -Wextra -Wpedantic)

include(CTest)
set(SHIFTED_SOLVER_GPU_DEVICE "" CACHE STRING "Opt-in GPU tests: cuda or hip")
if(BUILD_TESTING)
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
