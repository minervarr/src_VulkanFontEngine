# min_text_size: the smallest device-pixel size a font stays legible at,
# derived from its own outline geometry (see min_text_size.cc).
#
# Copyright (C) 2026 nava. Licensed under the GNU AGPLv3 or later; see LICENSE.
#
# HOST build (desktop): applications run it at configure time. It needs nothing
# but the engine's own sources.
#
#   cmake -S . -B build
#   cmake --build build
#   build/min_text_size <font.otf>
cmake_minimum_required(VERSION 3.15)
project(min_text_size CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

get_filename_component(ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
add_executable(min_text_size min_text_size.cc min_feature.cc ${ENGINE_DIR}/glyph_raster.cc
    ${ENGINE_DIR}/sfnt.cc ${ENGINE_DIR}/glyph_outline.cc ${ENGINE_DIR}/variation.cc ${ENGINE_DIR}/cff_outline.cc)
target_include_directories(min_text_size PRIVATE ${ENGINE_DIR})
find_package(Threads REQUIRED)
target_link_libraries(min_text_size PRIVATE Threads::Threads)

if(MSVC)
    target_compile_options(min_text_size PRIVATE /utf-8)
else()
    target_compile_options(min_text_size PRIVATE -Wall -O2)
endif()
