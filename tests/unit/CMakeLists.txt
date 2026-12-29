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

project(mfem-unit-tests NONE)

# Define a target that all examples and miniapps will depend on.
set(MFEM_TEST_EXEC_PREREQUISITES_TARGET_NAME test_exec_prerequisites)
add_custom_target(${MFEM_TEST_EXEC_PREREQUISITES_TARGET_NAME})

# Add a target to copy the mfem data directory to the build directory
# Implementable as a single copy_directory_if_different command w/ CMake >= 3.26
file(GLOB DATA_FILES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/data/*)
add_custom_target(copy_test_data
  COMMAND ${CMAKE_COMMAND} -E make_directory data
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DATA_FILES} data
  COMMENT "Syncing the test data directory ...")
# Add 'copy_test_data' as a prerequisite for test executables, if the source and the
# build directories are not the same.
if (NOT ("${PROJECT_SOURCE_DIR}" STREQUAL "${PROJECT_BINARY_DIR}"))
  add_dependencies(${MFEM_TEST_EXEC_PREREQUISITES_TARGET_NAME} copy_test_data)
  add_dependencies(${MFEM_TEST_EXEC_PREREQUISITES_TARGET_NAME} copy_data)
endif()

# Include the source directory for the unit tests - catch.hpp is there.
include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR})

# The following list can be updated using (in bash):
#    for d in dfem general linalg mesh fem enzyme; do ls -1 $d/*.cpp; done
set(UNIT_TESTS_SRCS
  dfem/test_diffusion.cpp
  dfem/test_divergence.cpp
  dfem/test_lvector_interface.cpp
  dfem/test_mass.cpp
  dfem/test_tuple.cpp
  general/test_array.cpp
  general/test_backends.cpp
  general/test_scan.cpp
  general/test_arrays_by_name.cpp
  general/test_communication.cpp
  general/test_error.cpp
  general/test_mem.cpp
  general/test_ordering.cpp
  general/test_reduction.cpp
  general/test_text.cpp
  general/test_umpire_mem.cpp
  general/test_zlib.cpp
  linalg/test_amgfsolver.cpp
  linalg/test_amgxsolver.cpp
  linalg/test_cg_indefinite.cpp
  linalg/test_chebyshev.cpp
  linalg/test_complex_dense_matrix.cpp
  linalg/test_complex_operator.cpp
  linalg/test_constrainedsolver.cpp
  linalg/test_direct_solvers.cpp
  linalg/test_hypre_ilu.cpp
  linalg/test_hypre_prec.cpp
  linalg/test_hypre_vector.cpp
  linalg/test_ilu.cpp
  linalg/test_matrix_block.cpp
  linalg/test_matrix_dense.cpp
  linalg/test_matrix_hypre.cpp
  linalg/test_matrix_rectangular.cpp
  linalg/test_matrix_sparse.cpp
  linalg/test_matrix_square.cpp
  linalg/test_mma.cpp
  linalg/test_ode.cpp
  linalg/test_ode2.cpp
  linalg/test_operator.cpp
  linalg/test_particlevector.cpp
  linalg/test_petsc_nonlinear.cpp
  linalg/test_sparsesmoothers.cpp
  linalg/test_tensor.cpp
  linalg/test_vector.cpp
  mesh/mesh_test_utils.cpp
  mesh/test_exodus_reader.cpp
  mesh/test_mfem_mesh_reader.cpp
  mesh/test_bb_grid_map.cpp
  mesh/test_exodus_writer.cpp
  mesh/test_face_orientations.cpp
  mesh/test_fms.cpp
  mesh/test_geometric_factors.cpp
  mesh/test_ho_rw.cpp
  mesh/test_mesh.cpp
  mesh/test_ncmesh.cpp
  mesh/test_nurbs.cpp
  mesh/test_periodic_mesh.cpp
  mesh/test_pmesh.cpp
  mesh/test_psubmesh.cpp
  mesh/test_submesh.cpp
  mesh/test_vtu.cpp
  fem/make_permuted_mesh.cpp
  fem/test_1d_bilininteg.cpp
  fem/test_2d_bilininteg.cpp
  fem/test_3d_bilininteg.cpp
  fem/test_assembly_levels.cpp
  fem/test_bdr_edgedof.cpp
  fem/test_bilinearform.cpp
  fem/test_block_operators.cpp
  fem/test_blocknonlinearform.cpp
  fem/test_build_dof_to_arrays.cpp
  fem/test_calccurlshape.cpp
  fem/test_calcdivshape.cpp
  fem/test_calcdshape.cpp
  fem/test_calcshape.cpp
  fem/test_calcvshape.cpp
  fem/test_calchessian.cpp
  fem/test_cmplx_gridfunc_save.cpp
  fem/test_coefficient.cpp
  fem/test_col_lag_der.cpp
  fem/test_datacollection.cpp
  fem/test_derefine.cpp
  fem/test_dgmassinv.cpp
  fem/test_doftrans.cpp
  fem/test_domain_int.cpp
  fem/test_eigs.cpp
  fem/test_elasticity_pa.cpp
  fem/test_estimator.cpp
  fem/test_fa_determinism.cpp
  fem/test_face_elem_trans.cpp
  fem/test_face_permutation.cpp
  fem/test_face_restriction.cpp
  fem/test_fe_compatibility.cpp
  fem/test_fe_fixed.cpp
  fem/test_fe_pos.cpp
  fem/test_fe_symmetry.cpp
  fem/test_fe.cpp
  fem/test_get_value.cpp
  fem/test_getderivative.cpp
  fem/test_getgradient.cpp
  fem/test_getgradients.cpp
  fem/test_gslib.cpp
  fem/test_hp_transfer.cpp
  fem/test_hyperbolic.cpp
  fem/test_intrules.cpp
  fem/test_intruletypes.cpp
  fem/test_inversetransform.cpp
  fem/test_lexicographic_ordering.cpp
  fem/test_lin_interp.cpp
  fem/test_linear_fes.cpp
  fem/test_linearform_ext.cpp
  fem/test_lor_batched.cpp
  fem/test_lor_dg.cpp
  fem/test_lor.cpp
  fem/test_mixedsesqform.cpp
  fem/test_nonlinearform.cpp
  fem/test_operatorjacobismoother.cpp
  fem/test_oscillation.cpp
  fem/test_pa_coeff.cpp
  fem/test_pa_diagonal.cpp
  fem/test_pa_grad.cpp
  fem/test_pa_idinterp.cpp
  fem/test_pa_kernels.cpp
  fem/test_pa_nlvc.cpp
  fem/test_pa_vecdiv.cpp
  fem/test_pa_simplices.cpp
  fem/test_particleset.cpp
  fem/test_pgridfunc_save_serial.cpp
  fem/test_poly1d.cpp
  fem/test_dof_communicator.cpp
  fem/test_project_bdr_par.cpp
  fem/test_project_bdr.cpp
  fem/test_quadf_coef.cpp
  fem/test_quadinterpolator.cpp
  fem/test_quadraturefunc.cpp
  fem/test_r1d_bilininteg.cpp
  fem/test_r2d_bilininteg.cpp
  fem/test_regs.cpp
  fem/test_sparse_matrix.cpp
  fem/test_sum_bilin.cpp
  fem/test_surf_blf.cpp
  fem/test_tet_reorder.cpp
  fem/test_tmop.cpp
  fem/test_transfer.cpp
  fem/test_var_order.cpp
  fem/test_white_noise.cpp
  fem/specializations/test_diffusion_integ.cpp
  fem/specializations/test_mass_integ.cpp
  fem/specializations/test_convection_integ.cpp
  fem/specializations/test_vecmass_integ.cpp
  fem/specializations/test_curlcurl_integ.cpp
  fem/specializations/test_vecdiffusion_integ.cpp
  fem/specializations/test_dgtrace_integ.cpp
  fem/specializations/test_dgdiffusion_integ.cpp
  fem/specializations/test_dgmassinv.cpp
  fem/specializations/test_qinterp_det.cpp
  fem/specializations/test_qinterp_eval.cpp
  fem/specializations/test_qinterp_grad.cpp
  fem/specializations/test_qinterp_tensoreval.cpp
  fem/specializations/test_qinterp_eval_hdiv.cpp
  enzyme/compatibility.cpp
  # The following are tested separately (keep the comment as a reminder).
  # This list can be updated using (in bash):
  #    for d in miniapps ceed; do ls -1 $d/*.cpp; done
  # miniapps/test_debug_device.cpp
  # miniapps/test_sedov.cpp
  # miniapps/test_tmop_pa.cpp
  # ceed/test_ceed.cpp
  # ceed/test_ceed_main.cpp
)

#-----------------------------------------------------------
# SERIAL AND PARALLEL TESTS: unit_tests
#-----------------------------------------------------------
if (MFEM_USE_MPI AND MFEM_USE_DOUBLE AND MFEM_USE_EXCEPTIONS)
    list(APPEND UNIT_TESTS_SRCS miniapps/test_mtop_lor_material.cpp
         miniapps/test_mtop_solver_convergence.cpp
         ${CMAKE_CURRENT_SOURCE_DIR}/../../miniapps/mtop/linear_elasticity_solver.cpp)
endif()
if (MFEM_USE_CUDA)
    set_property(SOURCE unit_test_main.cpp ${UNIT_TESTS_SRCS}
                PROPERTY LANGUAGE CUDA)
endif()
if (MFEM_USE_HIP)
    set_property(SOURCE unit_test_main.cpp ${UNIT_TESTS_SRCS}
               PROPERTY HIP_SOURCE_PROPERTY_FORMAT TRUE)
endif()

add_library(unit_tests_srcs OBJECT ${UNIT_TESTS_SRCS})
target_link_libraries(unit_tests_srcs PUBLIC mfem)
add_dependencies(unit_tests_srcs
      ${MFEM_TEST_EXEC_PREREQUISITES_TARGET_NAME})

# Serial and parallel unit tests share the 'unit_tests' executable.
mfem_add_executable(unit_tests unit_test_main.cpp)
target_link_libraries(unit_tests unit_tests_srcs)
add_dependencies(${MFEM_ALL_TESTS_TARGET_NAME} unit_tests)
# ParSubMesh tests need meshes in ../../miniapps/multidomain
add_dependencies(unit_tests copy_miniapps_multidomain_data)
# NURBS tests need meshes in ../../miniapps/nurbs
add_dependencies(unit_tests copy_miniapps_nurbs_data)

# Register the executable once for each enabled device backend.
# The unit tests can be built and run separately from the rest of the tests:
#   make unit_tests
#   ctest -R unit_tests [-V]
if (MFEM_USE_RAJA)
    include(CMakePushCheckState)
    include(CheckCXXSourceCompiles)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_LIBRARIES RAJA)
    foreach(backend CUDA HIP OPENMP)
        if (MFEM_USE_${backend})
            # Recheck if the RAJA installation or its configuration changed.
            unset(MFEM_RAJA_USE_${backend} CACHE)
            check_cxx_source_compiles("
              #include <RAJA/config.hpp>
              #ifndef RAJA_ENABLE_${backend}
              #error RAJA backend is disabled
              #endif
              int main() { return 0; }
              " MFEM_RAJA_USE_${backend})
        endif()
    endforeach()
    cmake_pop_check_state()
endif()
set(UNIT_TEST_DEVICES cpu)
if (MFEM_USE_CUDA OR MFEM_USE_HIP)
    list(APPEND UNIT_TEST_DEVICES gpu)
    if (MFEM_USE_RAJA AND ((MFEM_USE_CUDA AND MFEM_RAJA_USE_CUDA) OR
                          (MFEM_USE_HIP AND MFEM_RAJA_USE_HIP)))
        list(APPEND UNIT_TEST_DEVICES raja-gpu)
    endif()
endif()
if (MFEM_USE_OPENMP)
    list(APPEND UNIT_TEST_DEVICES omp)
    if (MFEM_USE_RAJA AND MFEM_RAJA_USE_OPENMP)
        list(APPEND UNIT_TEST_DEVICES raja-omp)
    endif()
endif()
if (MFEM_USE_DOUBLE) # otherwise returns MFEM_SKIP_RETURN_VALUE
    foreach(device IN LISTS UNIT_TEST_DEVICES)
        add_test(NAME unit_tests_${device} COMMAND unit_tests --device ${device})
    endforeach()
endif()

#-----------------------------------------------------------
# SEDOV + TMOP TESTS: one serial and one MPI executable per miniapp
#-----------------------------------------------------------
function(add_miniapp_test name test_uvm)
    string(TOUPPER ${name} NAME)
    set(src miniapps/test_${name}.cpp)
    if (MFEM_USE_CUDA)
        set_property(SOURCE ${src} PROPERTY LANGUAGE CUDA)
    endif()
    if (MFEM_USE_HIP)
        set_property(SOURCE ${src} PROPERTY HIP_SOURCE_PROPERTY_FORMAT TRUE)
    endif()

    set(variants serial)
    if (MFEM_USE_MPI)
        list(APPEND variants parallel)
    endif()
    foreach(variant IN LISTS variants)
        if (variant STREQUAL "parallel")
            set(executable p${name}_tests)
        else()
            set(executable ${name}_tests)
        endif()
        mfem_add_executable(${executable} ${src})
        target_link_libraries(${executable} mfem)
        if (variant STREQUAL "parallel")
            target_compile_definitions(${executable} PRIVATE MFEM_${NAME}_MPI=1)
        endif()
        add_dependencies(${executable}
            copy_miniapps_multidomain_data copy_miniapps_nurbs_data
            copy_miniapps_meshing_data ${MFEM_TEST_EXEC_PREREQUISITES_TARGET_NAME})
        add_dependencies(${MFEM_ALL_TESTS_TARGET_NAME} ${executable})

        set(devices ${UNIT_TEST_DEVICES})
        # Parallel TMOP has never supported the debug device.
        if (variant STREQUAL "serial" OR test_uvm)
            # Old GPU hypre cannot switch to CPU for parallel Sedov/debug.
            if (NOT (variant STREQUAL "parallel" AND MFEM_DEBUG AND
                     (HYPRE_USING_CUDA OR HYPRE_USING_HIP) AND
                     MFEM_HYPRE_VERSION LESS 23100))
                list(APPEND devices debug)
            endif()
        endif()
        if (test_uvm AND (MFEM_USE_CUDA OR MFEM_USE_HIP))
            list(APPEND devices gpu:uvm)
        endif()
        if (MFEM_USE_DOUBLE) # otherwise returns MFEM_SKIP_RETURN_VALUE
            foreach(device IN LISTS devices)
                string(REPLACE ":" "_" dev_name ${device})
                if (variant STREQUAL "parallel")
                    foreach(np 1 ${MFEM_MPI_NP})
                        add_test(NAME ${executable}_${dev_name}_np=${np}
                            COMMAND ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} ${np}
                            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${executable}>
                            ${MPIEXEC_POSTFLAGS} --device ${device})
                    endforeach()
                else()
                    add_test(NAME ${executable}_${dev_name}
                        COMMAND ${executable} --device ${device})
                endif()
            endforeach()
        endif()
    endforeach()
endfunction()

add_miniapp_test(sedov ON)
add_miniapp_test(tmop_pa OFF)

#-----------------------------------------------------------
# SERIAL CEED TESTS:
#   ceed_tests, ceed_tests_cuda_{ref,shared,gen}
#-----------------------------------------------------------
# Add 'ceed_tests' executable and test; add extra tests 'ceed_test_*'
if (MFEM_USE_CEED)
    set(CEED_TESTS_SRCS
      ceed/test_ceed.cpp
      ceed/test_ceed_main.cpp)
    if (MFEM_USE_CUDA)
        set_property(SOURCE ${CEED_TESTS_SRCS} PROPERTY LANGUAGE CUDA)
    endif(MFEM_USE_CUDA)
    mfem_add_executable(ceed_tests ${CEED_TESTS_SRCS})
    # some of these meshes aren't actually used right now,
    # but add dependency just in case.
    add_dependencies(ceed_tests copy_miniapps_multidomain_data)
    add_dependencies(ceed_tests copy_miniapps_nurbs_data)
    target_link_libraries(ceed_tests mfem)
    add_dependencies(${MFEM_ALL_TESTS_TARGET_NAME} ceed_tests)
    # Add CEED tests
    add_test(NAME ceed_tests COMMAND ceed_tests)
    if (MFEM_USE_CUDA)
        add_test(NAME ceed_tests_cuda_ref
               COMMAND ceed_tests --device ceed-cuda:/gpu/cuda/ref)
        add_test(NAME ceed_tests_cuda_shared
               COMMAND ceed_tests --device ceed-cuda:/gpu/cuda/shared)
        add_test(NAME ceed_tests_cuda_gen
               COMMAND ceed_tests --device ceed-cuda:/gpu/cuda/gen)
    endif()
endif()

#-----------------------------------------------------------
# PARALLEL RUNS OF unit_tests
#-----------------------------------------------------------
if (MFEM_USE_MPI AND MFEM_USE_DOUBLE)
    foreach(np 1 ${MFEM_MPI_NP})
        foreach(device IN LISTS UNIT_TEST_DEVICES)
            add_test(NAME unit_tests_${device}_np=${np}
                COMMAND ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} ${np}
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:unit_tests>
                ${MPIEXEC_POSTFLAGS} --parallel --device ${device})
        endforeach()
    endforeach()
endif()

#-----------------------------------------------------------
# SERIAL DEBUG-DEVICE TESTS:
#   debug_device_tests
#-----------------------------------------------------------
set(DEBUG_DEVICE_SRCS miniapps/test_debug_device.cpp)
if (MFEM_USE_CUDA)
    set_property(SOURCE ${DEBUG_DEVICE_SRCS} PROPERTY LANGUAGE CUDA)
endif()
if (MFEM_USE_HIP)
    set_property(SOURCE ${DEBUG_DEVICE_SRCS}
                PROPERTY HIP_SOURCE_PROPERTY_FORMAT TRUE)
endif()
mfem_add_executable(debug_device_tests ${DEBUG_DEVICE_SRCS})
target_link_libraries(debug_device_tests mfem)
# some of these meshes aren't actually used right now,
# but add dependency just in case.
add_dependencies(debug_device_tests copy_miniapps_multidomain_data)
add_dependencies(debug_device_tests copy_miniapps_nurbs_data)
add_dependencies(${MFEM_ALL_TESTS_TARGET_NAME} debug_device_tests)
if (MFEM_USE_MPI)
  # debug_device_tests calls Mpi::Init(), so run it with the MPI launcher
  add_test(NAME debug_device_tests
           COMMAND ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 1
           ${MPIEXEC_PREFLAGS} $<TARGET_FILE:debug_device_tests>
           ${MPIEXEC_POSTFLAGS})
else()
  add_test(NAME debug_device_tests COMMAND debug_device_tests)
endif()
