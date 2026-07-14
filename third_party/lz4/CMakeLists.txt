# SPDX-License-Identifier: Apache-2.0
# Project-authored build wrapper for the BSD-2-Clause LZ4 library sources.

cmake_minimum_required(VERSION 3.25)

add_library(lz4_static STATIC lib/lz4.c)
target_include_directories(lz4_static PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/lib")
target_compile_definitions(lz4_static PRIVATE LZ4_DISABLE_DEPRECATE_WARNINGS)
set_target_properties(lz4_static PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME lz4)
add_library(LZ4::lz4 ALIAS lz4_static)
