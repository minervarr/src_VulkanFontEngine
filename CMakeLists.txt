# vulkan_font_engine (src_VulkanFontEngine): font_core (CPU) + font_gpu (Vulkan) + font_exact, and the Slang shaders.
# Platform-agnostic: no platform SDK headers here; Android/desktop asset loading goes through the
# AssetReader seam (asset_reader.hh), never AAssetManager directly.
#
# Embedding: add_subdirectory(<this folder>) and link `font_core` (CPU) and/or `font_gpu` (Vulkan) by name, or
# compile the shaders yourself from shaders_src/ (cmake/VfeShaders.cmake: vfe_compile_slang). When this folder is
# the top-level project (standalone) it also compiles the shaders (needs slangc); as a subdirectory it does not
# unless you ask (VFE_BUILD_SHADERS).
# Tests, tools and docs live in the sibling repositories test_VulkanFontEngine and doc_VulkanFontEngine:
#
#   cmake -S ../test_VulkanFontEngine -B build && cmake --build build && ctest --test-dir build
cmake_minimum_required(VERSION 3.20)
project(vulkan_font_engine LANGUAGES C CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_vfe_top_level ON)
else()
    set(_vfe_top_level OFF)
endif()
option(VFE_BUILD_SHADERS "Compile the engine's Slang shaders to SPIR-V (needs slangc)" ${_vfe_top_level})
# Kept for the programs that still read it: ON when this folder is the top-level project.
set(VFE_STANDALONE ${_vfe_top_level})

# Platform-agnostic font engine: font_core (CPU) + font_gpu (Vulkan).
# No platform SDK headers here — Android/desktop asset loading goes through the
# AssetReader seam (asset_reader.hh), never AAssetManager directly.

# FreeType is NOT part of the product (T9): it is only the test oracle, and lives in the
# test_VulkanFontEngine repository. This repository contains no tests and no third-party code.

# ── Targets ──────────────────────────────────────────────────────────────────
#
#   font_core    STATIC, CPU only, NO Vulkan and nothing third-party: first-party
#                sfnt/outline/variation/shaper readers, GPOS kerning, glyph
#                rasterization, RasterFont, OutlineCache.
#   font_gpu     STATIC, the Vulkan side: gpu_util + GlyphBaker. Links font_core
#                and Vulkan.
#
# find_package(Vulkan) lives under font_gpu ONLY. font_core never sees a Vulkan
# include path, which is what keeps its sources honest (see CLAUDE.md).

add_library(font_core STATIC
    font.cc
    curve_prims.cc
    sfnt.cc
    glyph_outline.cc
    variation.cc
    cff_outline.cc
    gpos_kern.cc
    shaper.cc
    glyph_raster.cc
    raster_font.cc
    outline_cache.cc
)

target_include_directories(font_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(font_core PUBLIC cxx_std_17)

# FreeType is NOT linked: the product is first party (T9). It is a test oracle
# only, linked by the Debug test executables below.

add_library(font_gpu STATIC
    gpu_util.cc
    glyph_baker.cc
)
target_link_libraries(font_gpu PUBLIC font_core)

if(MSVC)
    target_compile_options(font_core PRIVATE /utf-8)
    target_compile_options(font_gpu  PRIVATE /utf-8)
else()
    target_compile_options(font_core PRIVATE -O2)
    target_compile_options(font_gpu  PRIVATE -O2)
endif()

if(ANDROID)
    # log.hh routes to logcat; Vulkan comes from the NDK sysroot.
    target_link_libraries(font_core PUBLIC android log)
else()
    find_package(Vulkan REQUIRED)
    target_link_libraries(font_gpu PUBLIC Vulkan::Vulkan)
endif()

# ── font_exact: exact glyph coverage for any matrix (T11/T12) ──────────────
# The T11 algorithm in Vulkan compute, with the same algorithm on the CPU as the
# fallback (exact_gpu.hh). Built only when something links it. Nothing outside
# this repository is needed: the GPU half is plain Vulkan, on a device the program
# hands over (the engine never creates one). Without Vulkan headers it is CPU only.
add_library(font_exact STATIC EXCLUDE_FROM_ALL exact_gpu.cc)
target_link_libraries(font_exact PUBLIC font_core)
if(MSVC)
    target_compile_options(font_exact PRIVATE /utf-8)
else()
    target_compile_options(font_exact PRIVATE -O2)
endif()
if(ANDROID)
    target_sources(font_exact PRIVATE exact_vulkan.cc)
    target_compile_definitions(font_exact PRIVATE VFE_EXACT_GPU=1)
    target_link_libraries(font_exact PRIVATE font_gpu vulkan)
else()
    find_package(Vulkan)
    if(Vulkan_FOUND)
        target_sources(font_exact PRIVATE exact_vulkan.cc)
        target_compile_definitions(font_exact PRIVATE VFE_EXACT_GPU=1)
        target_link_libraries(font_exact PRIVATE font_gpu Vulkan::Vulkan)
    endif()
endif()

# ── Slang shaders to SPIR-V ──────────────────────────────────────────────────
if(VFE_BUILD_SHADERS)
    find_program(_vfe_slangc NAMES slangc HINTS "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin")
    if(_vfe_slangc OR VFE_SLANGC)
        include(${CMAKE_CURRENT_LIST_DIR}/cmake/VfeShaders.cmake)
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
