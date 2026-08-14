cmake_minimum_required(VERSION 3.24)

if(TARGET nsx::executorch)
  return()
endif()

if(NOT TARGET nsx::core)
  message(FATAL_ERROR "nsx::core must be defined before nsx-executorch is added.")
endif()
if(NOT TARGET nsx::cmsis_core)
  message(FATAL_ERROR "nsx::cmsis_core must be defined before nsx-executorch is added.")
endif()
get_filename_component(NSX_EXECUTORCH_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
if(NOT EXISTS "${NSX_EXECUTORCH_ROOT}/version.txt")
  message(FATAL_ERROR
    "nsx-executorch must be distributed with the complete pinned ExecuTorch source tree.")
endif()

set(NSX_EXECUTORCH_CORTEX_M_SELECT_OPS_LIST "" CACHE STRING
  "Semicolon-separated Cortex-M operators to register; empty registers all")
set(NSX_EXECUTORCH_PORTABLE_SELECT_OPS_LIST "" CACHE STRING
  "Comma-separated portable ATen operators to register; empty disables portable kernels")
set(NSX_EXECUTORCH_CMSIS_NN_PROVIDER "arm" CACHE STRING
  "CMSIS-NN provider used by ExecuTorch Cortex-M kernels: arm or ns")
set_property(CACHE NSX_EXECUTORCH_CMSIS_NN_PROVIDER PROPERTY STRINGS arm ns)
set(NSX_EXECUTORCH_ENABLE_PROFILING OFF CACHE BOOL
  "Enable ExecuTorch EventTracer hooks for per-operator target profiling")

if(NSX_EXECUTORCH_CMSIS_NN_PROVIDER STREQUAL "arm")
  if(NOT TARGET nsx::arm_cmsis_nn)
    message(FATAL_ERROR
      "NSX_EXECUTORCH_CMSIS_NN_PROVIDER=arm requires nsx::arm_cmsis_nn.")
  endif()
  set(_nsx_executorch_cmsis_nn_target nsx::arm_cmsis_nn)
  set(_executorch_cortex_m_cmsis_nn_target cmsis-nn)
  set(_executorch_cortex_m_cmsis_nn_path "${ARM_CMSIS_NN_ROOT}")
  set_property(TARGET nsx_cmsis_nn PROPERTY EXCLUDE_FROM_ALL TRUE)
elseif(NSX_EXECUTORCH_CMSIS_NN_PROVIDER STREQUAL "ns")
  if(NOT TARGET nsx::cmsis_nn)
    message(FATAL_ERROR
      "NSX_EXECUTORCH_CMSIS_NN_PROVIDER=ns requires nsx::cmsis_nn.")
  endif()
  set(_nsx_executorch_cmsis_nn_target nsx::cmsis_nn)
  set(_executorch_cortex_m_cmsis_nn_target nsx_cmsis_nn)
  set(_executorch_cortex_m_cmsis_nn_path "")
else()
  message(FATAL_ERROR
    "NSX_EXECUTORCH_CMSIS_NN_PROVIDER must be arm or ns, got "
    "${NSX_EXECUTORCH_CMSIS_NN_PROVIDER}.")
endif()

if(NSX_EXECUTORCH_PORTABLE_SELECT_OPS_LIST)
  set(_nsx_executorch_build_portable_ops ON)
else()
  set(_nsx_executorch_build_portable_ops OFF)
endif()

# The source tree is acquired and pinned by NSX. ExecuTorch is deliberately
# configured as an ordinary offline CMake subproject: no FetchContent and no
# source download occurs here.
set(EXECUTORCH_BUILD_EXECUTOR_RUNNER OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_DATA_LOADER ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_EVALUE_UTIL OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_RUNNER_UTIL OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_PORTABLE_OPS "${_nsx_executorch_build_portable_ops}" CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_KERNELS_OPTIMIZED OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_KERNELS_QUANTIZED OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_CORTEX_M ON CACHE BOOL "" FORCE)
set(EXECUTORCH_CORTEX_M_SKIP_INSTALL ON CACHE BOOL "" FORCE)
set(EXECUTORCH_CORTEX_M_SELECT_OPS_LIST
    "${NSX_EXECUTORCH_CORTEX_M_SELECT_OPS_LIST}" CACHE STRING "" FORCE)
set(EXECUTORCH_CORTEX_M_CMSIS_NN_TARGET
    "${_executorch_cortex_m_cmsis_nn_target}" CACHE STRING "" FORCE)
set(MAX_KERNEL_NUM 64 CACHE STRING "" FORCE)
set(EXECUTORCH_BUILD_PTHREADPOOL OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_CPUINFO OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_DEVTOOLS OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_ENABLE_LOGGING OFF CACHE BOOL "" FORCE)
# Upstream's high-level option requires the full devtools/ETDump build. The
# core runtime hooks only depend on ET_EVENT_TRACER_ENABLED, so embedded NSX
# builds enable that definition directly and keep devtools out of the image.
set(EXECUTORCH_ENABLE_EVENT_TRACER OFF CACHE BOOL "" FORCE)
if(NSX_EXECUTORCH_ENABLE_PROFILING)
  add_compile_definitions(ET_EVENT_TRACER_ENABLED)
endif()
set(EXECUTORCH_ENABLE_PROGRAM_VERIFICATION ON CACHE BOOL "" FORCE)
set(EXECUTORCH_OPTIMIZE_SIZE ON CACHE BOOL "" FORCE)
set(EXECUTORCH_USE_DL OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_PAL_DEFAULT minimal CACHE STRING "" FORCE)
set(EXECUTORCH_SELECT_OPS_LIST
    "${NSX_EXECUTORCH_PORTABLE_SELECT_OPS_LIST}" CACHE STRING "" FORCE)
set(CMSIS_NN_LOCAL_PATH
    "${_executorch_cortex_m_cmsis_nn_path}" CACHE PATH "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE OFF)

# Upstream headers are included as <executorch/...>. Resolve the include parent
# lexically so a work-dir symlink named "executorch" remains a valid include
# root instead of being canonicalized back to the user's differently named
# checkout.
get_filename_component(_nsx_executorch_source_parent
                       "${NSX_EXECUTORCH_ROOT}/.." ABSOLUTE)
set(EXECUTORCH_SOURCE_PARENT "${_nsx_executorch_source_parent}"
    CACHE PATH "" FORCE)

add_subdirectory("${NSX_EXECUTORCH_ROOT}"
                 "${CMAKE_CURRENT_BINARY_DIR}/executorch" EXCLUDE_FROM_ALL)

if(NSX_EXECUTORCH_CMSIS_NN_PROVIDER STREQUAL "ns")
  target_compile_definitions(cortex_m_kernels PRIVATE
    EXECUTORCH_CORTEX_M_USE_NS_CMSIS_NN=1)
endif()

# ExecuTorch creates concrete targets that do not otherwise inherit the NSX
# board architecture and ABI options. Copy those options privately so upstream
# install exports remain independent of NSX targets.
get_target_property(_nsx_executorch_board_options
                    nsx::board_flags INTERFACE_COMPILE_OPTIONS)
function(_nsx_executorch_apply_board_options directory)
  get_property(_targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
  foreach(_target IN LISTS _targets)
    get_target_property(_target_type "${_target}" TYPE)
    if(NOT _target_type STREQUAL "INTERFACE_LIBRARY"
       AND NOT _target_type STREQUAL "UTILITY")
      target_compile_options("${_target}" PRIVATE
                             ${_nsx_executorch_board_options})
    endif()
  endforeach()

  get_property(_subdirectories DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
  foreach(_subdirectory IN LISTS _subdirectories)
    _nsx_executorch_apply_board_options("${_subdirectory}")
  endforeach()
endfunction()
_nsx_executorch_apply_board_options("${NSX_EXECUTORCH_ROOT}")

add_library(nsx_executorch STATIC src/nsx_executorch.cpp)
add_library(nsx::executorch ALIAS nsx_executorch)
set_target_properties(nsx_executorch PROPERTIES EXPORT_NAME executorch)

target_compile_features(nsx_executorch PUBLIC cxx_std_17)
target_include_directories(nsx_executorch PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/includes-api>
)
target_link_libraries(nsx_executorch PUBLIC
  nsx::core
  nsx::cmsis_core
  ${_nsx_executorch_cmsis_nn_target}
)
target_link_libraries(nsx_executorch PRIVATE
  executorch
  extension_data_loader
  cortex_m_ops_lib
  cortex_m_kernels
)
if(_nsx_executorch_build_portable_ops)
  target_link_libraries(nsx_executorch PRIVATE executorch_kernels)
endif()
