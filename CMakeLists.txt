# vulkan_font_engine (src-vulkan-font-engine) — the engine library and its shaders.
#
# Apps may either add `core/` (add_subdirectory) and link `font_core` (CPU) and/or
# `font_gpu` (Vulkan) by name, or add this folder (it also compiles the Slang shaders to
# SPIR-V when slangc is available). The tests, tools and the documentation live in the
# sibling repositories test-vulkan-font-engine and doc-vulkan-font-engine:
#
#   cmake -S ../test-vulkan-font-engine -B build && cmake --build build && ctest --test-dir build
cmake_minimum_required(VERSION 3.20)
project(vulkan_font_engine LANGUAGES C CXX)

option(VFE_BUILD_SHADERS "Compile the engine's Slang shaders to SPIR-V (needs slangc)" ON)

# Standalone (this folder is the top-level project) or built from the test repository:
# core/ then enables vk_compute by default (programs that add core/ themselves opt in).
set(VFE_STANDALONE ON)
add_subdirectory(core)

if(VFE_BUILD_SHADERS)
    find_program(_vfe_slangc NAMES slangc HINTS "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin")
    if(_vfe_slangc OR VFE_SLANGC)
        include(cmake/VfeShaders.cmake)
        vfe_compile_slang(vfe_shaders ${CMAKE_BINARY_DIR}/shaders ${CMAKE_CURRENT_SOURCE_DIR}/shaders_src
                          glyph_area glyph_resolve text_vert text_frag)
        # T11 kernels: no fused multiply-add, so the GPU's float operations follow the
        # source order the CPU model (core/exact_cov.hh) uses. Measured in T11: it
        # halves the byte differences against the CPU model at no measurable cost.
        set(VFE_SLANG_EXTRA_FLAGS -fp-mode precise)
        vfe_compile_slang(vfe_shaders_exact ${CMAKE_BINARY_DIR}/shaders ${CMAKE_CURRENT_SOURCE_DIR}/shaders_src
                          exact_flatten exact_finalize exact_area
                          exact_flatten_vkc exact_flatten_vkc_legacy exact_area_vkc exact_area_vkc_legacy exact_resolve_vkc exact_probe_bda exact_parity_probe)
        unset(VFE_SLANG_EXTRA_FLAGS)
    else()
        message(STATUS "vfe: slangc not found, shaders not built (set VFE_SLANGC or VULKAN_SDK)")
    endif()
endif()
