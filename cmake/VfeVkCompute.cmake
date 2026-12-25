# VfeVkCompute.cmake — finds the program's ONE vk_compute (doc-vulkan-font-engine/00_LEER_PRIMERO_vk_compute.tex).
#
#   vfe_use_vk_compute(<out_var>)
#
# sets <out_var> to ON when the target `vkc` exists afterwards, OFF when there is
# no vk_compute (the exact-coverage code then runs on the CPU). Rules:
#
#   * vk_compute lives ONCE per program, in a folder next to the engine
#     (`<engine>/../src-vulkan-compute-engine`, or the older name `<engine>/../vk_compute` when that is the one that exists, or wherever -DVFE_VKC_DIR points), or it was
#     already added by the program (`add_subdirectory(.../vk_compute)` before the
#     engine). The engine never contains a copy.
#   * A copy inside the engine tree  -> FATAL_ERROR (names the path).
#   * Two different copies           -> FATAL_ERROR (names both paths).
#   * None, and VFE_REQUIRE_GPU=ON   -> FATAL_ERROR; otherwise a status line and OFF.
#
# This file only adds the library (no tests, no tools); the program owns the
# VkDevice and hands it to the engine with vkc::import_device.
include_guard(GLOBAL)

set(VFE_VKC_DIR "" CACHE PATH "Folder of the program's single vk_compute (default: ../src-vulkan-compute-engine next to the engine; ../vk_compute if only that exists)")
option(VFE_REQUIRE_GPU "Fail configuring if vk_compute is not available (default: warn and use the CPU)" OFF)

function(_vfe_realpath out path)
  if(path AND EXISTS "${path}")
    get_filename_component(_r "${path}" REALPATH)
  else()
    set(_r "")
  endif()
  set(${out} "${_r}" PARENT_SCOPE)
endfunction()

function(vfe_use_vk_compute out_var)
  set(${out_var} OFF PARENT_SCOPE)
  get_filename_component(_engine "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." REALPATH)

  # 1. a copy inside the engine: never allowed.
  foreach(_rel vk_compute src-vulkan-compute-engine third_party/vk_compute third_party/src-vulkan-compute-engine external/vk_compute)
    if(EXISTS "${_engine}/${_rel}/CMakeLists.txt")
      message(FATAL_ERROR
        "vulkan_font_engine: found a copy of vk_compute INSIDE the engine: ${_engine}/${_rel}\n"
        "vk_compute must exist ONCE per program, as a sibling folder (framework/vk_compute next to "
        "framework/vulkan_font_engine), never inside the engine. Delete this copy and use the sibling "
        "(see doc-vulkan-font-engine/00_LEER_PRIMERO_vk_compute.tex).")
    endif()
  endforeach()

  # 2. what the program already added, and what the engine would add.
  set(_added "")
  if(TARGET vkc)
    get_target_property(_s vkc SOURCE_DIR)
    _vfe_realpath(_added "${_s}")
  endif()
  if(VFE_VKC_DIR)
    set(_wanted_raw "${VFE_VKC_DIR}")
  else()
    set(_wanted_raw "${_engine}/../src-vulkan-compute-engine")
    if(NOT EXISTS "${_wanted_raw}/CMakeLists.txt" AND EXISTS "${_engine}/../vk_compute/CMakeLists.txt")
      set(_wanted_raw "${_engine}/../vk_compute")  # the name before the split of vk_compute
    endif()
  endif()
  _vfe_realpath(_wanted "${_wanted_raw}")
  if(_wanted AND NOT EXISTS "${_wanted}/CMakeLists.txt")
    set(_wanted "")
  endif()

  if(_added AND _wanted AND NOT _added STREQUAL _wanted)
    message(FATAL_ERROR
      "vulkan_font_engine: TWO different copies of vk_compute:\n"
      "  already in this build: ${_added}\n"
      "  the engine's folder:   ${_wanted}\n"
      "vk_compute must exist ONCE per program. Remove the stray copy, or point the engine at the one "
      "the program uses with -DVFE_VKC_DIR=${_added}.")
  endif()

  if(NOT _added AND NOT _wanted)
    if(VFE_REQUIRE_GPU)
      message(FATAL_ERROR
        "vulkan_font_engine: vk_compute not found (looked for ${_wanted_raw}) and VFE_REQUIRE_GPU=ON. "
        "Clone vk_compute as a sibling folder of the engine, or pass -DVFE_VKC_DIR=<path>.")
    endif()
    message(STATUS "vfe: vk_compute not found at '${_wanted_raw}': exact text runs on the CPU "
                   "(same algorithm; set -DVFE_VKC_DIR=<path> to use the GPU)")
    return()
  endif()

  if(NOT TARGET vkc)
    find_path(_vfe_vulkan_headers vulkan/vulkan.h)
    if(NOT _vfe_vulkan_headers)
      if(VFE_REQUIRE_GPU)
        message(FATAL_ERROR "vulkan_font_engine: vk_compute needs the Vulkan headers (package vulkan-headers) and VFE_REQUIRE_GPU=ON.")
      endif()
      message(STATUS "vfe: vk_compute found but the Vulkan headers are missing: exact text runs on the CPU")
      return()
    endif()
    set(VKC_BUILD_TESTS OFF)
    set(VKC_BUILD_TOOLS OFF)
    add_subdirectory("${_wanted}" "${CMAKE_BINARY_DIR}/vfe_vk_compute")
  endif()
  if(_added)
    message(STATUS "vfe: vk_compute from ${_added} (added by the program)")
  else()
    message(STATUS "vfe: vk_compute from ${_wanted}")
  endif()
  set(${out_var} ON PARENT_SCOPE)
endfunction()
