# VfeShaders.cmake — reusable Slang → SPIR-V compilation for vulkan_font_engine.
#
# A consumer (the library itself, or an app embedding it) gets the font
# engine's shaders compiled without re-deriving the slangc invocation.
#
#   vfe_compile_slang(<target_name> <out_dir> <shader_src_dir> <name> [<name> ...])
#
# compiles each <name>.slang in <shader_src_dir> to <out_dir>/<name>.spv with
# slangc, and groups the results under an ALL custom target named <target_name>
# (add_dependencies(<your_lib> <target_name>) to force them to build first).
#
# The slangc binary is resolved once, in this order:
#   1. -DVFE_SLANGC=/path/to/slangc (explicit override, cached)
#   2. $VULKAN_SDK/bin/slangc (Bin/slangc.exe on a Windows host)
#   3. slangc on PATH
#
# Optional: set VFE_SLANG_EXTRA_FLAGS (a list, e.g. -fp-mode precise) before a
# call to add flags to that call's shaders; unset it afterwards.
# If none of them finds it, configuring fails with a message saying what to set.
# There is deliberately no hard-coded SDK install path.

if(NOT VFE_SLANGC)
    unset(VFE_SLANGC CACHE)
    find_program(VFE_SLANGC NAMES slangc
        HINTS "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin"
        DOC "Path to the Slang compiler (slangc) from the Vulkan SDK")
endif()
if(NOT VFE_SLANGC)
    message(FATAL_ERROR
        "slangc (the Slang compiler) was not found. Install the Vulkan SDK and "
        "set VULKAN_SDK, put slangc on PATH, or pass -DVFE_SLANGC=/path/to/slangc.")
endif()

function(vfe_compile_slang TARGET_NAME OUT_DIR SHADER_SRC_DIR)
    file(MAKE_DIRECTORY ${OUT_DIR})
    set(_spv_outputs "")
    # Shaders may #include each other: any source change rebuilds them all.
    file(GLOB _all_slang ${SHADER_SRC_DIR}/*.slang)
    foreach(SHADER ${ARGN})
        add_custom_command(
            OUTPUT  ${OUT_DIR}/${SHADER}.spv
            COMMAND ${VFE_SLANGC} ${SHADER_SRC_DIR}/${SHADER}.slang
                              -o ${OUT_DIR}/${SHADER}.spv
                              -target spirv ${VFE_SLANG_EXTRA_FLAGS}
            DEPENDS ${SHADER_SRC_DIR}/${SHADER}.slang ${_all_slang}
            COMMENT "Compiling ${SHADER}.slang"
        )
        list(APPEND _spv_outputs ${OUT_DIR}/${SHADER}.spv)
    endforeach()
    add_custom_target(${TARGET_NAME} ALL DEPENDS ${_spv_outputs})
endfunction()
