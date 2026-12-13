cmake_minimum_required(VERSION 3.18)

project(arc-pearl-miner LANGUAGES CXX C)

if(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>")
endif()

set(CMAKE_CXX_STANDARD 17)
include(CTest)

if(BUILD_TESTING)
    add_executable(cp_pool_protocol_test
        tests/cp_pool_protocol_test.cpp
        src/common/cp_json_frame.cpp
        src/common/cp_pool_notify.cpp
        src/common/cp_util.cpp
        src/common/cp_state.cpp)
    target_include_directories(cp_pool_protocol_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
    if(WIN32)
        target_link_libraries(cp_pool_protocol_test PRIVATE bcrypt ws2_32)
    endif()
    add_test(NAME cp_pool_protocol COMMAND cp_pool_protocol_test)

    add_executable(cp_tcp_test tests/cp_tcp_test.cpp src/common/cp_tcp.cpp)
    target_include_directories(cp_tcp_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
    if(WIN32)
        target_link_libraries(cp_tcp_test PRIVATE ws2_32)
    endif()
    add_test(NAME cp_tcp COMMAND cp_tcp_test)

    add_executable(cp_cli_test tests/cp_cli_test.cpp)
    target_include_directories(cp_cli_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
    add_test(NAME cp_cli COMMAND cp_cli_test)

    add_executable(arc_panels_test tests/arc_panels_test.cpp)
    target_include_directories(arc_panels_test PRIVATE src/onednn)
    add_test(NAME arc_panels COMMAND arc_panels_test)
endif()

# BLAKE3 (fetched into third_party/blake3 by build.ps1)
set(B3_DIR ${CMAKE_SOURCE_DIR}/third_party/blake3)
if(NOT EXISTS ${B3_DIR}/blake3.c)
    message(FATAL_ERROR "Missing third_party/blake3/blake3.c. Run build.ps1 to fetch BLAKE3.")
endif()

set(CP_BLAKE3_SOURCES
    ${B3_DIR}/blake3.c
    ${B3_DIR}/blake3_dispatch.c
    ${B3_DIR}/blake3_portable.c
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
    list(APPEND CP_BLAKE3_SOURCES
        ${B3_DIR}/blake3_sse2.c
        ${B3_DIR}/blake3_sse41.c
        ${B3_DIR}/blake3_avx2.c
        ${B3_DIR}/blake3_avx512.c)
    if(MSVC)
        set_source_files_properties(${B3_DIR}/blake3_sse41.c PROPERTIES COMPILE_OPTIONS "/arch:AVX")
        set_source_files_properties(${B3_DIR}/blake3_avx2.c PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        set_source_files_properties(${B3_DIR}/blake3_avx512.c PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
        set_source_files_properties(${B3_DIR}/blake3_sse2.c PROPERTIES COMPILE_OPTIONS "-msse2")
        set_source_files_properties(${B3_DIR}/blake3_sse41.c PROPERTIES COMPILE_OPTIONS "-msse4.1")
        set_source_files_properties(${B3_DIR}/blake3_avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2")
        set_source_files_properties(${B3_DIR}/blake3_avx512.c PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512vl")
    endif()
endif()

# OpenCL headers + import library
set(_OCL_HDR "${CMAKE_SOURCE_DIR}/third_party/opencl-headers")
if(WIN32)
    set(_OCL_LIB "${CMAKE_SOURCE_DIR}/third_party/opencl/lib/x64/OpenCL.lib")
    if(NOT EXISTS "${_OCL_HDR}/CL/cl.h")
        message(FATAL_ERROR "Missing OpenCL headers at ${_OCL_HDR}. Run build.ps1 to fetch Khronos OpenCL-Headers.")
    endif()
    if(NOT EXISTS "${_OCL_LIB}")
        message(FATAL_ERROR "Missing OpenCL import lib at ${_OCL_LIB}.")
    endif()
    add_library(OpenCL::OpenCL UNKNOWN IMPORTED)
    set_target_properties(OpenCL::OpenCL PROPERTIES
        IMPORTED_LOCATION "${_OCL_LIB}"
        INTERFACE_INCLUDE_DIRECTORIES "${_OCL_HDR}")
else()
    find_package(OpenCL REQUIRED)
endif()

# Intel oneDNN / gemmstone / nGEN (XeLP / XeHPG / Xe2 JIT)
set(_ONEDNN_DIR "${CMAKE_SOURCE_DIR}/src/onednn")
set(_GEMMSTONE_ROOT "${_ONEDNN_DIR}/third_party/gemmstone")
set(_ONEDNN_KERNEL_DB "${_GEMMSTONE_ROOT}/selector/db/kernel.db")
set(_ONEDNN_PROBLEM_HPP "${_GEMMSTONE_ROOT}/include/gemmstone/problem.hpp")
set(_ONEDNN_PREP_BAT "${_ONEDNN_DIR}/prepare_onednn_deps.bat")

if(WIN32 AND EXISTS "${_ONEDNN_PREP_BAT}" AND NOT EXISTS "${_ONEDNN_KERNEL_DB}")
    message(STATUS "Fetching gemmstone/nGEN via prepare_onednn_deps.bat")
    execute_process(
        COMMAND cmd /c "${_ONEDNN_PREP_BAT}"
        WORKING_DIRECTORY "${_ONEDNN_DIR}"
        RESULT_VARIABLE _ONEDNN_PREP_RC)
    if(NOT _ONEDNN_PREP_RC EQUAL 0)
        message(FATAL_ERROR "prepare_onednn_deps.bat failed (exit ${_ONEDNN_PREP_RC})")
    endif()
endif()
if(NOT EXISTS "${_ONEDNN_KERNEL_DB}" OR NOT EXISTS "${_ONEDNN_PROBLEM_HPP}")
    message(FATAL_ERROR "Missing vendored gemmstone at ${_GEMMSTONE_ROOT}. Run src/onednn/prepare_onednn_deps.bat (Windows) or prepare_onednn_deps.sh (Linux).")
endif()
file(GLOB _GEMMSTONE_PIECE_SOURCES CONFIGURE_DEPENDS "${_GEMMSTONE_ROOT}/generator/pieces/*.cpp")

# Keep a vendored tree with the original Arc patch usable for A/B builds.
# Only the generator TU sees the second patch, applied to private build copies.
find_package(Git REQUIRED)
set(_arc_pieces "${CMAKE_CURRENT_BINARY_DIR}/arc_pieces")
set(_arc_patch "${_ONEDNN_DIR}/patches/xe2_word_major.patch")
file(MAKE_DIRECTORY "${_arc_pieces}")
foreach(_piece case5_tile_xor.cxx case5_blake3.cxx walk_orders.cxx)
    configure_file("${_GEMMSTONE_ROOT}/generator/pieces/${_piece}" "${_arc_pieces}/${_piece}" COPYONLY)
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_arc_patch}")
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
        "${GIT_EXECUTABLE}" apply --no-index --ignore-whitespace "${_arc_patch}"
    WORKING_DIRECTORY "${_arc_pieces}" RESULT_VARIABLE _arc_patch_rc)
file(STRINGS "${_arc_pieces}/case5_tile_xor.cxx" _arc_gather REGEX "^bool arcWordMajorEligible")
file(STRINGS "${_arc_pieces}/case5_blake3.cxx" _arc_hash REGEX "const bool direct = arcWordMajor")
file(STRINGS "${_arc_pieces}/walk_orders.cxx" _arc_walk REGEX "A zero slice is reserved for Xe2")
if(NOT _arc_patch_rc EQUAL 0 OR NOT _arc_gather OR NOT _arc_hash OR NOT _arc_walk)
    message(FATAL_ERROR "Failed to apply the Xe2 word-major patch to the pinned gemmstone sources")
endif()

set(ARC_MINER_SOURCES
    src/common/main.cpp
    src/common/cp_options.cpp
    src/common/cp_diagnostics.cpp
    src/common/cp_backend_setup.cpp
    src/common/cp_pool_session.cpp
    src/common/cp_tcp.cpp
    src/common/cp_util.cpp
    src/common/cp_json_frame.cpp
    src/common/cp_pool.cpp
    src/common/cp_pool_notify.cpp
    src/common/cp_job_ctrl.cpp
    src/common/cp_mine.cpp
    src/common/cp_fee.cpp
    src/common/cp_algo.cpp
    src/common/cp_share_queue.cpp
    src/common/cp_state.cpp
    src/common/cp_api.cpp
    src/common/cp_worker.cpp
    src/common/cp_noise.c
    src/igcl/arc_igcl.cpp
    ${CP_BLAKE3_SOURCES}
    src/onednn/cp_onednn_worker.cpp
    src/onednn/plan_a_engine.cpp
    src/onednn/case33_gemm_onednn.cpp
    src/onednn/case5_gemm_launch.cpp
    src/onednn/case5_ngen_gemm.cpp
    src/onednn/case5_generator.cpp
    src/onednn/case5_catalog.cpp
    src/onednn/case5_kernel_select.cpp
    ${_GEMMSTONE_ROOT}/selector/kernel_selector.cpp
    ${_GEMMSTONE_ROOT}/selector/kernel_evaluator.cpp
    ${_GEMMSTONE_ROOT}/generator/strategy.cpp
    ${_GEMMSTONE_ROOT}/generator/strategy_parser.cpp
    ${_GEMMSTONE_PIECE_SOURCES}
    src/onednn/third_party/ngen/ngen_register_allocator.cpp
    src/opencl/case33_ocl_prep.cpp
    src/opencl/case32_layout.cpp
    src/opencl/opencl_context.cpp
)

add_executable(arc-pearl-miner ${ARC_MINER_SOURCES})
target_include_directories(arc-pearl-miner PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/common
    ${CMAKE_SOURCE_DIR}/src/opencl
    ${CMAKE_SOURCE_DIR}/src/igcl
    ${_ONEDNN_DIR}
    ${_GEMMSTONE_ROOT}
    ${_GEMMSTONE_ROOT}/include
    ${_GEMMSTONE_ROOT}/generator
    ${_GEMMSTONE_ROOT}/generator/pieces
    ${CMAKE_CURRENT_BINARY_DIR}
    ${_ONEDNN_DIR}/third_party/ngen
    ${B3_DIR}
)
target_compile_definitions(arc-pearl-miner PRIVATE
    CP_ENABLE_CPU=0
    CP_ENABLE_CUDA=0
    CP_ENABLE_OPENCL=0
    CP_ENABLE_ONEDNN=1
    CP_ENABLE_WGPU=0
    CP_ENABLE_HEXAGON=0
    CP_ENABLE_INTEL_NPU=0
    NGEN_SAFE
    NGEN_SHORT_NAMES
    NGEN_LINK_OPENCL
    NGEN_NO_OP_NAMES
    NGEN_NAMESPACE=ngen
    NGEN_CONFIG
    GEMMSTONE_CONFIG
    GEMMSTONE_BUILD_12LP
    _CRT_SECURE_NO_WARNINGS
)
target_link_libraries(arc-pearl-miner PRIVATE OpenCL::OpenCL)

if(BUILD_TESTING)
    find_program(LEAN_EXECUTABLE NAMES lean)
    if(LEAN_EXECUTABLE)
        foreach(proof PackedNoise Xe2Fold Strip8 TwoDpas DualIssueXe2 GraphCycle3Dpas)
            add_test(NAME lean_${proof} COMMAND "${LEAN_EXECUTABLE}" -DwarningAsError=true
                "${CMAKE_SOURCE_DIR}/formal/${proof}.lean")
            set_tests_properties(lean_${proof} PROPERTIES FAIL_REGULAR_EXPRESSION "sorryAx;_native\\.")
        endforeach()
    endif()

    option(ARC_GPU_TESTS "Run offline verification on an Intel Arc B570 (miner device 0)" OFF)
    if(ARC_GPU_TESTS)
        add_executable(arc_pack_test tests/arc_pack_test.cpp src/opencl/opencl_context.cpp)
        target_include_directories(arc_pack_test PRIVATE src/opencl)
        target_link_libraries(arc_pack_test PRIVATE OpenCL::OpenCL)
        add_test(NAME arc_pack COMMAND arc_pack_test B570 8192 5 "${CMAKE_SOURCE_DIR}/src/opencl/kernels")
        add_test(NAME arc_fold COMMAND "${CMAKE_COMMAND}" "-DMINER=$<TARGET_FILE:arc-pearl-miner>"
            -P "${CMAKE_SOURCE_DIR}/tests/xe2_fold.cmake")
        set_tests_properties(arc_fold PROPERTIES
            ENVIRONMENT "CASE5_COOP_AUDIT=1;CP_OCL_PREP_CHECK=1;ARC_CPU_FOLD_AUDIT=1;CASE5_DEBUG_RA=1;CASE5_DEBUG_LAUNCH=1")
    endif()
endif()

add_custom_command(TARGET arc-pearl-miner POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:arc-pearl-miner>/kernels"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_SOURCE_DIR}/src/opencl/kernels/cp_ocl_blake3.cl"
        "$<TARGET_FILE_DIR:arc-pearl-miner>/kernels/cp_ocl_blake3.cl"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_SOURCE_DIR}/src/opencl/kernels/cp_ocl_merkle.cl"
        "$<TARGET_FILE_DIR:arc-pearl-miner>/kernels/cp_ocl_merkle.cl"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_SOURCE_DIR}/src/opencl/kernels/cp_ocl_prep.cl"
        "$<TARGET_FILE_DIR:arc-pearl-miner>/kernels/cp_ocl_prep.cl"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_SOURCE_DIR}/src/opencl/kernels/cp_onednn_jackpot.cl"
        "$<TARGET_FILE_DIR:arc-pearl-miner>/kernels/cp_onednn_jackpot.cl"
    COMMENT "Copy OpenCL prep and Merkle kernels next to arc-pearl-miner")

# Rust plain_proof builder/verifier FFI
option(CP_PROOF_FFI "Build and link the Rust proof FFI" ON)
set(CP_PROOF_FFI_DIR ${CMAKE_SOURCE_DIR}/rust/cp-proof-ffi)
set(CP_PROOF_FFI_MANIFEST ${CP_PROOF_FFI_DIR}/Cargo.toml)
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" "$ENV{USERPROFILE}/.cargo/bin")

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(_cp_cargo_args build)
    set(_cp_cargo_profile debug)
else()
    set(_cp_cargo_args build --release)
    set(_cp_cargo_profile release)
endif()
set(_cp_cargo_out ${CP_PROOF_FFI_DIR}/target/${_cp_cargo_profile})
if(MSVC)
    set(_cp_proof_lib ${_cp_cargo_out}/cp_proof_ffi.lib)
else()
    set(_cp_proof_lib ${_cp_cargo_out}/libcp_proof_ffi.a)
endif()

if(CP_PROOF_FFI AND CARGO_EXECUTABLE AND EXISTS ${CP_PROOF_FFI_MANIFEST})
    file(GLOB _cp_proof_rs CONFIGURE_DEPENDS ${CP_PROOF_FFI_DIR}/src/*.rs)
    add_custom_command(
        OUTPUT ${_cp_proof_lib}
        COMMAND ${CMAKE_COMMAND} -E env
            CARGO_TARGET_DIR=${CP_PROOF_FFI_DIR}/target
            ${CARGO_EXECUTABLE} ${_cp_cargo_args}
            --manifest-path ${CP_PROOF_FFI_MANIFEST}
        WORKING_DIRECTORY ${CP_PROOF_FFI_DIR}
        DEPENDS
            ${CP_PROOF_FFI_MANIFEST}
            ${CP_PROOF_FFI_DIR}/Cargo.lock
            ${_cp_proof_rs}
            ${CMAKE_SOURCE_DIR}/third_party/pearl-blake3/Cargo.toml
            ${CMAKE_SOURCE_DIR}/third_party/zk-pow/Cargo.toml
            ${CMAKE_SOURCE_DIR}/third_party/plonky2/plonky2/Cargo.toml
        COMMENT "Building cp-proof-ffi (cargo ${_cp_cargo_profile})"
        VERBATIM
        USES_TERMINAL
    )
    add_custom_target(cp_proof_ffi_build DEPENDS ${_cp_proof_lib})
    add_dependencies(arc-pearl-miner cp_proof_ffi_build)
    target_link_libraries(arc-pearl-miner PRIVATE ${_cp_proof_lib})
    if(WIN32)
        target_link_libraries(arc-pearl-miner PRIVATE userenv ws2_32 bcrypt ntdll advapi32)
    else()
        target_link_libraries(arc-pearl-miner PRIVATE pthread dl m)
    endif()
else()
    message(WARNING "Rust proof FFI unavailable; linking stub (no pool share submissions)")
    target_sources(arc-pearl-miner PRIVATE src/common/cp_proof_stub.cpp)
endif()

if(MSVC)
    target_compile_options(arc-pearl-miner PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/openmp>
        $<$<COMPILE_LANGUAGE:C>:/openmp>)
    set_source_files_properties(
        src/onednn/case5_generator.cpp
        src/onednn/case5_ngen_gemm.cpp
        src/onednn/case5_kernel_select.cpp
        src/onednn/plan_a_engine.cpp
        PROPERTIES COMPILE_OPTIONS "/bigobj;/Zm200")
    target_link_options(arc-pearl-miner PRIVATE /STACK:8388608)
    target_link_libraries(arc-pearl-miner PRIVATE ws2_32)
else()
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(arc-pearl-miner PRIVATE OpenMP::OpenMP_CXX)
    else()
        target_compile_options(arc-pearl-miner PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-fopenmp>)
        target_link_options(arc-pearl-miner PRIVATE -fopenmp)
    endif()
endif()

# Intel Graphics Control Library (IGCL) telemetry & power/clock tuning CLI (Windows)
if(WIN32 AND EXISTS "${CMAKE_SOURCE_DIR}/src/igcl/arc_tune.cpp")
    add_executable(arc-tune src/igcl/arc_tune.cpp)
    target_include_directories(arc-tune PRIVATE ${CMAKE_SOURCE_DIR}/src/igcl)
endif()
