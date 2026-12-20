set(MESHFREE_SEARCH_SOURCES
  common/point_set.cpp common/point_search.cpp common/tiled_point_search.cpp
  common/grid_point_search.cpp common/morton_point_search.cpp)
set(MESHFREE_RBF_SOURCES common/point_space.cpp common/local_rbf.cpp common/rbf_spectrum.cpp)

add_mfem_miniapp(meshfree
  MAIN meshfree.cpp
  EXTRA_SOURCES
    poisson_pilot.cpp
    common/collocation.cpp
    common/fem_point_search.cpp
    ${MESHFREE_SEARCH_SOURCES}
    ${MESHFREE_RBF_SOURCES}
    tests/data_tests.cpp
    tests/fem_search_tests.cpp
    tests/point_space_tests.cpp
    tests/cloud_tests.cpp
    tests/rbf_fd_tests.cpp
    tests/contract_tests.cpp
  EXTRA_HEADERS
    poisson_pilot.hpp
    common/collocation.hpp
    common/fem_point_search.hpp
    common/point_set.hpp
    common/point_search.hpp
    common/detail/search_backends.hpp
    common/detail/squared_distance.hpp
    common/point_space.hpp
    common/local_rbf.hpp
    common/rbf_spectrum.hpp
    tests/meshfree_tests.hpp
    tests/search_checks.hpp
  LIBRARIES mfem Threads::Threads)

if (MFEM_USE_DOUBLE AND MFEM_USE_LAPACK)
  if (MFEM_USE_CUDA)
    set_source_files_properties(benchmarks/evaluate_reuse.cpp PROPERTIES LANGUAGE CUDA)
  endif()
  mfem_add_executable(meshfree-evaluate-bench EXCLUDE_FROM_ALL
    benchmarks/evaluate_reuse.cpp ${MESHFREE_SEARCH_SOURCES} ${MESHFREE_RBF_SOURCES})
  target_link_libraries(meshfree-evaluate-bench PRIVATE mfem Threads::Threads)
  target_compile_features(meshfree-evaluate-bench PRIVATE cxx_std_17)
  set_target_properties(meshfree-evaluate-bench PROPERTIES CXX_EXTENSIONS OFF)
  if (MFEM_USE_CUDA)
    if (TARGET CUDA::cusolver)
      set(MESHFREE_SOLVER_LIBS CUDA::cusolver)
    else()
      set(MESHFREE_SOLVER_LIBS cusolver)
    endif()
  elseif (MFEM_USE_HIP)
    find_package(rocblas CONFIG QUIET)
    find_package(rocsolver CONFIG QUIET)
    if (TARGET roc::rocsolver AND TARGET roc::rocblas)
      set(MESHFREE_SOLVER_LIBS roc::rocsolver roc::rocblas)
    else()
      set(MESHFREE_SOLVER_LIBS rocsolver rocblas)
    endif()
  endif()
  if (MESHFREE_SOLVER_LIBS)
    target_link_libraries(meshfree PRIVATE ${MESHFREE_SOLVER_LIBS})
    target_link_libraries(meshfree-evaluate-bench PRIVATE ${MESHFREE_SOLVER_LIBS})
  endif()
endif()

target_compile_features(meshfree PRIVATE cxx_std_17)
set_target_properties(meshfree PROPERTIES CXX_EXTENSIONS OFF)

function(meshfree_search_benchmark target source)
  if (MFEM_USE_CUDA)
    set_source_files_properties(${source} PROPERTIES LANGUAGE CUDA)
  endif()
  mfem_add_executable(${target} EXCLUDE_FROM_ALL ${source} ${MESHFREE_SEARCH_SOURCES})
  target_link_libraries(${target} PRIVATE mfem Threads::Threads)
  target_compile_features(${target} PRIVATE cxx_std_17)
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
endfunction()
meshfree_search_benchmark(meshfree-neighbor-bench benchmarks/neighbor_search.cpp)
meshfree_search_benchmark(meshfree-graph-bench benchmarks/support_graph.cpp)
meshfree_search_benchmark(meshfree-replay-bench benchmarks/tiled_replay.cpp)

if (MFEM_ENABLE_TESTING)
  add_dependencies(${MFEM_ALL_TESTS_TARGET_NAME} meshfree)

  add_test(NAME meshfree_smoke_cpu
    COMMAND $<TARGET_FILE:meshfree> --smoke identity --device cpu)
  add_test(NAME meshfree_smoke_debug
    COMMAND $<TARGET_FILE:meshfree> --smoke identity --device debug)
  add_test(NAME meshfree_smoke_data
    COMMAND $<TARGET_FILE:meshfree> --smoke data --device cpu)
  add_test(NAME meshfree_smoke_data_debug
    COMMAND $<TARGET_FILE:meshfree> --smoke data --device debug)
  foreach(device cpu debug)
    add_test(NAME meshfree_fem_search_${device}
      COMMAND $<TARGET_FILE:meshfree> --smoke fem-search --device ${device})
  endforeach()
  add_test(NAME meshfree_smoke_cloud
    COMMAND $<TARGET_FILE:meshfree> --smoke cloud --device cpu)
  add_test(NAME meshfree_smoke_point_space
    COMMAND $<TARGET_FILE:meshfree> --smoke point-space --device cpu)
  add_test(NAME meshfree_smoke_point_space_debug
    COMMAND $<TARGET_FILE:meshfree> --smoke point-space --device debug)
  set(MESHFREE_SMOKE_TESTS meshfree_smoke_point_space meshfree_smoke_point_space_debug
    meshfree_smoke_cpu meshfree_smoke_debug meshfree_smoke_data meshfree_smoke_data_debug
    meshfree_smoke_cloud meshfree_fem_search_cpu meshfree_fem_search_debug)
  foreach(device cuda hip)
    string(TOUPPER "${device}" backend)
    if (MFEM_USE_${backend})
      add_test(NAME meshfree_smoke_data_${device}
        COMMAND $<TARGET_FILE:meshfree> --smoke data --device ${device})
      list(APPEND MESHFREE_SMOKE_TESTS meshfree_smoke_data_${device})
    endif()
  endforeach()

  if (MFEM_USE_LAPACK)
    add_test(NAME meshfree_smoke_lapack
      COMMAND $<TARGET_FILE:meshfree> --smoke lapack --device cpu)
    list(APPEND MESHFREE_SMOKE_TESTS meshfree_smoke_lapack)
  endif()

  if (MFEM_USE_LAPACK AND MFEM_USE_DOUBLE)
    set(setup_devices cpu debug)
    if (MFEM_USE_CUDA)
      list(APPEND setup_devices cuda)
    elseif (MFEM_USE_HIP)
      list(APPEND setup_devices hip)
    endif()
    foreach(device IN LISTS setup_devices)
      add_test(NAME meshfree_rbf_setup_${device}
        COMMAND $<TARGET_FILE:meshfree> --smoke rbf-setup --device ${device})
      list(APPEND MESHFREE_SMOKE_TESTS meshfree_rbf_setup_${device})
    endforeach()
    add_test(NAME meshfree_smoke_rbf_fd
      COMMAND $<TARGET_FILE:meshfree> --smoke rbf-fd --device cpu)
    add_test(NAME meshfree_smoke_rbf_fd_debug
      COMMAND $<TARGET_FILE:meshfree> --smoke rbf-fd --device debug)
    list(APPEND MESHFREE_SMOKE_TESTS meshfree_smoke_rbf_fd meshfree_smoke_rbf_fd_debug)
    add_test(NAME meshfree_poisson_pilot
      COMMAND $<TARGET_FILE:meshfree> --problem poisson --device cpu)
    set_tests_properties(meshfree_poisson_pilot PROPERTIES
      LABELS "meshfree;pilot" TIMEOUT 180
      ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")
  else()
    add_test(NAME meshfree_reject_rbf_fd
      COMMAND $<TARGET_FILE:meshfree> --smoke rbf-fd --device cpu)
    add_test(NAME meshfree_reject_rbf_setup
      COMMAND $<TARGET_FILE:meshfree> --smoke rbf-setup --device cpu)
    add_test(NAME meshfree_reject_poisson
      COMMAND $<TARGET_FILE:meshfree> --problem poisson)
    set_tests_properties(meshfree_reject_rbf_fd meshfree_reject_rbf_setup meshfree_reject_poisson PROPERTIES
      WILL_FAIL TRUE LABELS "meshfree;negative")
  endif()

  if (MFEM_USE_MPI)
    add_test(NAME meshfree_smoke_mpi_np2
      COMMAND ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
      $<TARGET_FILE:meshfree> --smoke mpi --expected-ranks 2 --device cpu
      ${MPIEXEC_POSTFLAGS})
    set_tests_properties(meshfree_smoke_mpi_np2 PROPERTIES PROCESSORS 2)
    list(APPEND MESHFREE_SMOKE_TESTS meshfree_smoke_mpi_np2)
  endif()

  set_tests_properties(${MESHFREE_SMOKE_TESTS} PROPERTIES
    LABELS "meshfree;smoke"
    TIMEOUT 60
    ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")
  if (TEST meshfree_smoke_rbf_fd)
    set_tests_properties(meshfree_smoke_rbf_fd meshfree_smoke_rbf_fd_debug PROPERTIES TIMEOUT 180)
  endif()

  add_test(NAME meshfree_reject_unknown_mode
    COMMAND $<TARGET_FILE:meshfree> --smoke unknown)
  set_tests_properties(meshfree_reject_unknown_mode PROPERTIES
    WILL_FAIL TRUE LABELS "meshfree;negative" TIMEOUT 30
    ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")

  set(MESHFREE_CONTRACT_CASES
    "bounded_neighbor_cursor|Invalid bounded neighbor batch cursor."
    "bounded_neighbor_changed_traversal|Neighbor traversal exceeded prepared candidate capacity."
    "graph_fill_grows|Neighbor traversal changed after graph preflight."
    "graph_fill_shrinks|Neighbor traversal changed after graph preflight."
    "fem_stale_source|Stale H1 point sources"
    "fem_source_renumber|Stale H1 point sources"
    "fem_stale_queries|Stale volume quadrature queries"
    "fem_source_mismatch|H1 point source/search snapshot mismatch"
    "fem_non_nodal|Point sources require a conforming nodal H1 space"
    "fem_periodic_source|H1 scalar DOF 0 has multiple physical positions"
    "fem_periodic_source_scaled|H1 scalar DOF 0 has multiple physical positions"
    "fem_coordinate_self|Coordinate-only queries require SelfPolicy::Allow"
    "cloud_dimension|Cloud dimension must be two or three."
    "cloud_zero_spacing|Inverse cloud spacing must be positive."
    "cloud_negative_spacing|Inverse cloud spacing must be positive."
    "cloud_grid_overflow|Cloud coordinate storage exceeds int capacity."
    "cloud_boundary_overflow|Cloud coordinate storage exceeds int capacity."
    "point_dimension|Point dimension must be two or three."
    "point_high_dimension|Point dimension must be two or three."
    "point_coordinates|Point data lengths do not agree."
    "point_attributes|Point data lengths do not agree."
    "point_duplicate|Duplicate point ID 7:9007199254740993"
    "point_nan|Nonfinite coordinate at point 7:9007199254740994"
    "point_inf|Nonfinite coordinate at point 7:9007199254740994"
    "space_points|A point set is required."
    "space_approximation|PointSpace requires an approximation family."
    "space_vector_points|A point set is required."
    "space_vector_zero|Vector dimension must be positive."
    "space_vector_negative|Vector dimension must be positive."
    "space_vector_overflow|Uniform DOF storage exceeds int capacity."
    "space_vector_coefficient_indices_size|Coefficient index count does not match number of DOFs."
    "space_vector_coefficient_indices_duplicate|Coefficient indices must form a permutation"
    "space_table_uninitialized|Layout table must be initialized."
    "space_table_start|Layout table endpoint offsets are invalid."
    "space_table_end|Layout table endpoint offsets are invalid."
    "space_table_negative|Layout table offsets must be monotone and bounded."
    "space_table_range|Layout table offsets must be monotone and bounded."
    "space_table_decreasing|Layout table offsets must be monotone and bounded."
    "space_point_layouts|Each point requires a layout index."
    "space_empty_catalog|Invalid descriptor index in layout 0"
    "space_component|DOF components must be nonnegative"
    "space_catalog_duplicate|Duplicate descriptor in DOF catalog"
    "space_coefficient_indices_size|Coefficient index count does not match number of DOFs."
    "space_coefficient_indices_duplicate|Coefficient indices must form a permutation"
    "space_coefficient_indices_range|Coefficient indices must form a permutation"
    "space_coefficient_indices_negative|Coefficient indices must form a permutation"
    "space_layout_negative|Invalid layout index at point 7:9007199254740994"
    "space_layout_range|Invalid layout index at point 7:9007199254740994"
    "space_layout_descriptor_negative|Invalid descriptor index in layout 1"
    "space_layout_descriptor_range|Invalid descriptor index in layout 1"
    "space_layout_repeated|Repeated descriptor in layout 1"
    "space_unused_layout_descriptor|Invalid descriptor index in layout 2"
    "space_unused_layout_repeated|Repeated descriptor in layout 2"
    "space_unused_catalog_component|DOF components must be nonnegative"
    "space_unused_catalog_duplicate|Duplicate descriptor in DOF catalog"
    "space_empty_points_layout_descriptor|Invalid descriptor index in layout 1"
    "space_no_layouts|Invalid layout index at point 7:9007199254740993"
    "space_catalog_key_negative|Local DOF index is out of range."
    "space_catalog_key_range|Local DOF index is out of range."
    "space_catalog_descriptor_negative|Local DOF index is out of range."
    "space_catalog_descriptor_range|Local DOF index is out of range."
    "space_total_overflow|DOF prefix sum exceeds int capacity at point"
    "space_uniform_points|A point set is required."
    "space_uniform_component|DOF components must be nonnegative"
    "space_uniform_empty_component|DOF components must be nonnegative"
    "space_uniform_duplicate|Duplicate descriptor in DOF catalog"
    "space_uniform_empty_duplicate|Duplicate descriptor in DOF catalog"
    "space_uniform_coefficient_indices_size|Coefficient index count does not match number of DOFs."
    "space_uniform_coefficient_indices_duplicate|Coefficient indices must form a permutation"
    "space_uniform_coefficient_indices_range|Coefficient indices must form a permutation"
    "space_uniform_coefficient_indices_negative|Coefficient indices must form a permutation"
    "space_key_negative|Local DOF index is out of range."
    "space_key_range|Local DOF index is out of range."
    "space_descriptor_negative|Local DOF index is out of range."
    "space_descriptor_range|Local DOF index is out of range."
    "dof_uniform_count_overflow|Uniform DOF storage exceeds int capacity."
    "dof_uniform_storage_overflow|Uniform DOF storage exceeds int capacity."
    "dof_uniform_points_negative|Point count must be nonnegative."
    "dof_uniform_offset_overflow|DOF offset array exceeds int capacity."
    "dof_prefix_overflow|DOF prefix sum exceeds int capacity at point 1"
    "dof_count_overflow|DOF prefix sum exceeds int capacity at point 0"
    "graph_query|Both query and source point sets are required."
    "graph_source|Both query and source point sets are required."
    "graph_dimension|Query and source dimensions differ."
    "csr_length|CSR requires one offset per row plus one."
    "csr_endpoints|CSR endpoint offsets are invalid."
    "csr_monotone|CSR offsets must be monotone and bounded"
    "csr_column|Invalid CSR source index at query 7:9007199254740993"
    "csr_negative|Invalid CSR source index at query 7:9007199254740993"
    "csr_duplicate|Duplicate CSR source at query 7:9007199254740993"
    "search_kind|Unknown support kind."
    "search_null|Neighbor search requires a source point set."
    "search_method|Unknown neighbor search method."
    "grid-width-zero|Grid cell width must be finite and positive."
    "morton-order-null|Morton ordering requires a source point set."
    "morton-tree-null|A Morton source order is required."
    "morton-grid-null|A Morton source order is required."
    "morton-depth-negative|Morton grid depth must be between 0 and 21."
    "morton-depth-large|Morton grid depth must be between 0 and 21."
    "grid-width-negative|Grid cell width must be finite and positive."
    "grid-width-infinite|Grid cell width must be finite and positive."
    "grid-width-nan|Grid cell width must be finite and positive."
    "search-device-on-cpu|Device point search requires an active CUDA or HIP backend."
    "search-debug-on-cpu|Debug point search requires the MFEM debug backend."
    "search-tiled-kdtree|Tiled point search supports only brute force."
    "search-tiled-morton|Tiled point search supports only brute force."
    "search-unknown-backend|Unknown point search backend."
    "search_query_index|Neighbor query index is out of range."
    "order_axis|Invalid source order axis."
    "order_bind_axis|Source order snapshot or axis mismatch."
    "order_bind_snapshot|Source order snapshot or axis mismatch."
    "search_batch_storage_overflow|Nearest batch storage exceeds int capacity."
    "search_self|Unknown self policy."
    "search_boundary|Unknown radius boundary policy."
    "search_radius_negative|Radius must be finite and nonnegative."
    "search_radius_nan|Radius must be finite and nonnegative."
    "search_radius_inf|Radius must be finite and nonnegative."
    "search_box_boundary|Unknown radius boundary policy."
    "search_box_radius_negative|Radius must be finite and nonnegative."
    "search_box_radius_nan|Radius must be finite and nonnegative."
    "search_box_radius_inf|Radius must be finite and nonnegative."
    "search_box_empty_radius|Radius must be finite and nonnegative."
    "search_box_identity|Required self has different coordinates at query 7:9007199254740993"
    "search_self_zero|Required self needs a positive support count."
    "search_identity|Required self has different coordinates at query 7:9007199254740993"
    "search_count_overflow|Nearest-support storage exceeds int capacity."
    "search_storage_overflow|Nearest-support storage exceeds int capacity."
    "dirichlet_free_duplicate|Invalid or repeated free DOF."
    "dirichlet_free_range|Invalid or repeated free DOF.")

  if (MFEM_USE_LAPACK AND MFEM_USE_DOUBLE)
    list(APPEND MESHFREE_CONTRACT_CASES
      "stencil_points|A point set is required."
      "stencil_spacing|Nominal stencil spacing must be finite and positive."
      "stencil_search_null|RBF requires a nonnull neighbor search."
      "stencil_search_sources|RBF neighbor search and space must share the same source point set."
      "stencil_batch_source|Nearest RBF batch contains an invalid source index."
      "stencil_empty|Request at least one stencil functional."
      "stencil_axis|Stencil derivative axis is out of range."
      "stencil_index|Stencil query index is out of range."
      "stencil_identity|Matching stencil point identities have different coordinates."
      "collocation_query_index|Basis query index is out of range.")
  endif()
  foreach(contract_case IN LISTS MESHFREE_CONTRACT_CASES)
    string(REPLACE "|" ";" contract_fields "${contract_case}")
    list(GET contract_fields 0 case_name)
    list(GET contract_fields 1 expected_message)
    add_test(NAME meshfree_contract_${case_name}
      COMMAND ${CMAKE_COMMAND}
      "-DEXECUTABLE=$<TARGET_FILE:meshfree>" "-DCASE=${case_name}"
      "-DEXPECTED=${expected_message}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_contract.cmake")
    set_tests_properties(meshfree_contract_${case_name} PROPERTIES
      LABELS "meshfree;contract" TIMEOUT 30
      ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")
  endforeach()
endif()
