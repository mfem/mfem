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

# Defines the following variables:
#   - CONDUIT_FOUND
#   - CONDUIT_LIBRARIES
#   - CONDUIT_INCLUDE_DIRS

# check to see if relay requires hdf5, if so make sure to set HDF5
# as a required dep
if(EXISTS ${CONDUIT_DIR}/include/conduit/conduit_relay_hdf5.hpp)
  message(STATUS "Conduit Relay HDF5 Support is ENABLED")
  # we only need  HDF5 if Conduit was built with HDF5 support
  set(Conduit_REQUIRED_PACKAGES "HDF5" CACHE STRING
      "Additional packages required by Conduit.")
  # Suppress warning about HDF5_ROOT being set
  if (POLICY CMP0074)
    cmake_policy(SET CMP0074 NEW)
  endif()
  # HDF5_ROOT is needed in some cases, e.g. when HDF5_TARGET_NAMES is set and
  # MFEM's FindHDF5.cmake is not used.
  set(HDF5_ROOT ${HDF5_DIR} CACHE PATH "")
else()
  message(STATUS "Conduit Relay HDF5 Support is DISABLED")
endif()

include(MfemCmakeUtilities)

if (MFEM_USE_MPI)
  foreach(_component IN ITEMS blueprint_mpi relay_mpi relay_mpi_io)
    list(FIND Conduit_FIND_COMPONENTS ${_component} _component_index)
    if (_component_index EQUAL -1)
      list(APPEND Conduit_FIND_COMPONENTS ${_component})
    endif()
    set(Conduit_FIND_REQUIRED_${_component} TRUE)
  endforeach()

  if (CONDUIT_FOUND AND CONDUIT_LIBRARIES)
    set(_conduit_missing_mpi_lib FALSE)
    foreach(_required_lib IN ITEMS conduit_blueprint_mpi conduit_relay_mpi conduit_relay_mpi_io)
      set(_conduit_found_required_lib FALSE)
      foreach(_lib IN LISTS CONDUIT_LIBRARIES)
        get_filename_component(_lib_name "${_lib}" NAME_WE)
        string(REGEX REPLACE "^lib" "" _lib_name "${_lib_name}")
        if (_lib_name STREQUAL _required_lib)
          set(_conduit_found_required_lib TRUE)
          break()
        endif()
      endforeach()
      if (NOT _conduit_found_required_lib)
        set(_conduit_missing_mpi_lib TRUE)
        break()
      endif()
    endforeach()

    if (_conduit_missing_mpi_lib)
      unset(CONDUIT_FOUND CACHE)
      unset(CONDUIT_INCLUDE_DIR CACHE)
      unset(CONDUIT_INCLUDE_DIRS CACHE)
      unset(CONDUIT_LIBRARY CACHE)
      unset(CONDUIT_LIBRARIES CACHE)
      foreach(_component IN ITEMS blueprint_mpi relay_mpi relay_mpi_io)
        unset(CONDUIT_${_component}_INCLUDE_DIR CACHE)
        unset(CONDUIT_${_component}_LIBRARY CACHE)
      endforeach()
    endif()
  endif()
endif()

mfem_find_package(Conduit CONDUIT CONDUIT_DIR
  "include;include/conduit" conduit.hpp "lib" conduit
  "Paths to headers required by Conduit." "Libraries required by Conduit."
  ADD_COMPONENT blueprint
    "include;include/conduit" conduit_blueprint.hpp "lib" conduit_blueprint
  ADD_COMPONENT blueprint_mpi
    "include;include/conduit" conduit_blueprint_mpi.hpp "lib" conduit_blueprint_mpi
  ADD_COMPONENT relay
    "include;include/conduit" conduit_relay.hpp "lib" conduit_relay
  ADD_COMPONENT relay_mpi_io
    "include;include/conduit" conduit_relay_mpi_io.hpp "lib" conduit_relay_mpi_io
  ADD_COMPONENT relay_mpi
    "include;include/conduit" conduit_relay_mpi.hpp "lib" conduit_relay_mpi)

if (CONDUIT_FOUND AND CONDUIT_LIBRARIES)
  set(_conduit_other_libs)
  unset(_conduit_relay_mpi_io)
  unset(_conduit_blueprint_mpi)
  unset(_conduit_relay_mpi)
  unset(_conduit_relay)
  unset(_conduit_blueprint)
  unset(_conduit)

  foreach(_lib IN LISTS CONDUIT_LIBRARIES)
    get_filename_component(_lib_name "${_lib}" NAME_WE)
    string(REGEX REPLACE "^lib" "" _lib_name "${_lib_name}")

    if (_lib_name STREQUAL "conduit_relay_mpi_io")
      set(_conduit_relay_mpi_io "${_lib}")
    elseif (_lib_name STREQUAL "conduit_blueprint_mpi")
      set(_conduit_blueprint_mpi "${_lib}")
    elseif (_lib_name STREQUAL "conduit_relay_mpi")
      set(_conduit_relay_mpi "${_lib}")
    elseif (_lib_name STREQUAL "conduit_relay")
      set(_conduit_relay "${_lib}")
    elseif (_lib_name STREQUAL "conduit_blueprint")
      set(_conduit_blueprint "${_lib}")
    elseif (_lib_name STREQUAL "conduit")
      set(_conduit "${_lib}")
    else()
      list(APPEND _conduit_other_libs "${_lib}")
    endif()
  endforeach()

  set(CONDUIT_LIBRARIES)
  foreach(_lib IN ITEMS
      "${_conduit_relay_mpi_io}"
      "${_conduit_blueprint_mpi}"
      "${_conduit_relay_mpi}"
      "${_conduit_relay}"
      "${_conduit_blueprint}"
      "${_conduit}")
    if (_lib)
      list(APPEND CONDUIT_LIBRARIES "${_lib}")
    endif()
  endforeach()
  list(APPEND CONDUIT_LIBRARIES ${_conduit_other_libs})
endif()
