function(hybrid_add_aaa_rational)
  set(BLA_SIZEOF_INTEGER 4)
  list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  find_package(LAPACK REQUIRED)
  find_package(LAPACKE REQUIRED)
  add_library(hybrid_aaa_rational
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/aaa_rational.cpp"
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/aaa_function.cpp"
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/aaa_partial_fractions.cpp")
  add_library(hybrid::aaa_rational ALIAS hybrid_aaa_rational)
  add_library(hybrid::aaa_quadrature ALIAS hybrid_aaa_rational)
  set_target_properties(hybrid_aaa_rational PROPERTIES EXPORT_NAME aaa_rational)
  target_compile_features(hybrid_aaa_rational PUBLIC cxx_std_17)
  target_compile_options(hybrid_aaa_rational PRIVATE -Wall -Wextra -Wpedantic)
  target_include_directories(hybrid_aaa_rational PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../include>
    $<INSTALL_INTERFACE:include>)
  target_link_libraries(hybrid_aaa_rational PRIVATE LAPACKE::LAPACKE LAPACK::LAPACK)
endfunction()
