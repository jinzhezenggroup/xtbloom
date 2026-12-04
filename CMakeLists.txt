cmake_minimum_required(VERSION 3.24)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/xtbloom_version.cmake)
xtbloom_resolve_version(XTBLOOM_VERSION_RELEASE XTBLOOM_VERSION_FULL)

project(
  xtbloom
  VERSION ${XTBLOOM_VERSION_RELEASE}
  DESCRIPTION "Batched CPU and GPU inference for GFN-xTB"
  LANGUAGES C CXX
)

# The product version follows Git tags. ABI generation and SONAME changes are
# independent compatibility decisions and must remain manually reviewed.
set(XTBLOOM_ABI_SOVERSION 0)
set(XTBLOOM_GENERATED_INCLUDE_DIR
  ${CMAKE_CURRENT_BINARY_DIR}/generated/include
)
file(MAKE_DIRECTORY ${XTBLOOM_GENERATED_INCLUDE_DIR}/xtbloom)
configure_file(
  cmake/xtbloom_version.h.in
  ${XTBLOOM_GENERATED_INCLUDE_DIR}/xtbloom/version.h
  @ONLY
)
# Several provider-free ABI tests compile the public header without linking the
# library target. Make the one generated public header visible consistently.
include_directories(BEFORE ${XTBLOOM_GENERATED_INCLUDE_DIR})

include(CheckLanguage)
include(CheckLibraryExists)
include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/xtbloom_cuda_toolkit.cmake)
find_package(Threads REQUIRED)

set(XTBLOOM_ENABLE_CUDA "AUTO" CACHE STRING "Build the CUDA backend: AUTO, ON, or OFF")
set_property(CACHE XTBLOOM_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)
option(XTBLOOM_ENABLE_TORCH_EXT
  "Build the PyTorch stable-ABI integration extension (vendored headers + stub)" ON)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/xtbloom_torch_ext.cmake)

option(XTBLOOM_BUILD_TESTS "Build xtbloom tests" ${PROJECT_IS_TOP_LEVEL})
option(XTBLOOM_CUDA_SCC_DIAGNOSTICS
  "Instrument CUDA SCC with a setup-owned device ledger (not for performance claims)" OFF)
option(XTBLOOM_CUDA_SCC_BENCHMARK_OVERRIDES
  "Allow frozen restricted public SCC graph preferences for isolated benchmarks" OFF)
option(XTBLOOM_BUILD_EXTERNAL_ENERGY_SMOKE
  "Build the isolated external energy SCC callback smoke test (research only)" OFF)
option(XTBLOOM_BUILD_WEB_DEMO
  "Build the GitHub Pages WebAssembly demo assets (requires the Emscripten toolchain)"
  OFF)
option(XTBLOOM_PYTHON_WHEEL
  "Install an unversioned single-copy shared library for a Python wheel" OFF)
option(XTBLOOM_BUNDLE_WHEEL_OPENBLAS
  "Build the private OpenBLAS shim whose dependencies auditwheel vendors" OFF)
option(XTBLOOM_ENABLE_AVX2_DISPATCH
  "Include runtime-selected AVX2/FMA CPU kernels in supported x86-64 builds" ON)
set(XTBLOOM_CPU_LINALG_LIBRARY "" CACHE FILEPATH
  "Optional monolithic shared LP64 LAPACKE+CBLAS runtime with local thread control for the CPU eigensolver (e.g. libscipy_openblas.so or libmkl_rt.so). When unset, compatible runtimes are auto-discovered with find_package(BLAS/LAPACK)."
)

string(TOUPPER "${XTBLOOM_ENABLE_CUDA}" XTBLOOM_ENABLE_CUDA_NORMALIZED)
if(NOT XTBLOOM_ENABLE_CUDA_NORMALIZED MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "XTBLOOM_ENABLE_CUDA must be AUTO, ON, or OFF")
endif()

set(XTBLOOM_HAS_CUDA OFF)
if(NOT XTBLOOM_ENABLE_CUDA_NORMALIZED STREQUAL "OFF")
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    # FindCUDAToolkit is optional provider discovery: its required variable
    # set includes libcudart, while xtbloom can build without provider shared
    # libraries. The enabled compiler remains the authority for toolkit
    # version and the cudart header set.
    find_package(CUDAToolkit QUIET)
    xtbloom_resolve_cuda_toolkit_metadata(
      XTBLOOM_CUDA_TOOLKIT_VERSION
      XTBLOOM_CUDA_TOOLKIT_MAJOR
      XTBLOOM_CUDA_TOOLKIT_MINOR
      XTBLOOM_CUDA_TOOLKIT_INCLUDE_DIRS)
    xtbloom_validate_cuda_runtime_headers(${XTBLOOM_CUDA_TOOLKIT_INCLUDE_DIRS})
    set(XTBLOOM_HAS_CUDA ON)
  elseif(XTBLOOM_ENABLE_CUDA_NORMALIZED STREQUAL "ON")
    message(FATAL_ERROR "XTBLOOM_ENABLE_CUDA=ON, but no CUDA compiler was found")
  endif()
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/xtbloom_cpu_linalg.cmake)

add_library(xtbloom_cpu_dispatch_objects OBJECT
  src/cpu_dispatch/features.cpp
)
target_compile_features(xtbloom_cpu_dispatch_objects PUBLIC cxx_std_17)
target_include_directories(xtbloom_cpu_dispatch_objects PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
set_target_properties(xtbloom_cpu_dispatch_objects PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  INTERPROCEDURAL_OPTIMIZATION OFF
  POSITION_INDEPENDENT_CODE ON
  VISIBILITY_INLINES_HIDDEN YES
)

add_library(xtbloom_gfn2_mulliken_baseline_objects OBJECT
  src/model/gfn2/mulliken_kernels_baseline.cpp
)
target_compile_features(xtbloom_gfn2_mulliken_baseline_objects PUBLIC cxx_std_17)
target_include_directories(xtbloom_gfn2_mulliken_baseline_objects PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
set_target_properties(xtbloom_gfn2_mulliken_baseline_objects PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  INTERPROCEDURAL_OPTIMIZATION OFF
  POSITION_INDEPENDENT_CODE ON
  VISIBILITY_INLINES_HIDDEN YES
)

add_library(xtbloom_integrals_baseline_objects OBJECT
  src/model/common/integrals_kernels_baseline.cpp
)
target_compile_features(xtbloom_integrals_baseline_objects PUBLIC cxx_std_17)
target_include_directories(xtbloom_integrals_baseline_objects PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
set_target_properties(xtbloom_integrals_baseline_objects PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  INTERPROCEDURAL_OPTIMIZATION OFF
  POSITION_INDEPENDENT_CODE ON
  VISIBILITY_INLINES_HIDDEN YES
)

# A single shared library carries the baseline kernels on every architecture.
# Add the AVX2/FMA object only for a single x86-64 target whose compiler accepts
# both flags; universal Apple builds, ARM, and WebAssembly remain baseline-only.
set(XTBLOOM_BUILD_AVX512_FMA_KERNELS OFF)
set(XTBLOOM_BUILD_AVX2_FMA_KERNELS OFF)
set(XTBLOOM_AVX2_FMA_COMPILE_OPTIONS "")
set(XTBLOOM_SINGLE_X86_64_TARGET OFF)
if(XTBLOOM_SYSTEM_PROCESSOR_LOWER MATCHES "^(x86_64|amd64|x64)$" AND NOT EMSCRIPTEN)
  set(XTBLOOM_SINGLE_X86_64_TARGET ON)
  if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES XTBLOOM_OSX_ARCH_COUNT)
    list(GET CMAKE_OSX_ARCHITECTURES 0 XTBLOOM_OSX_FIRST_ARCH)
    if(NOT XTBLOOM_OSX_ARCH_COUNT EQUAL 1 OR NOT XTBLOOM_OSX_FIRST_ARCH STREQUAL "x86_64")
      set(XTBLOOM_SINGLE_X86_64_TARGET OFF)
    endif()
  endif()
endif()
if(XTBLOOM_ENABLE_AVX2_DISPATCH AND XTBLOOM_SINGLE_X86_64_TARGET)
  if(MSVC)
    # MSVC x64 has no supported option that resets a global /arch setting back
    # to the baseline ISA. Reject one before creating multiversioned objects so
    # generic detection and baseline leaves cannot inherit /arch:AVX2.
    get_cmake_property(XTBLOOM_CMAKE_VARIABLES VARIABLES)
    foreach(XTBLOOM_CMAKE_VARIABLE IN LISTS XTBLOOM_CMAKE_VARIABLES)
      if(XTBLOOM_CMAKE_VARIABLE MATCHES "^CMAKE_CXX_FLAGS($|_)")
        string(TOLOWER "${${XTBLOOM_CMAKE_VARIABLE}}"
          XTBLOOM_MSVC_GLOBAL_FLAGS_LOWER)
        if(XTBLOOM_MSVC_GLOBAL_FLAGS_LOWER MATCHES "[-/]arch:")
          message(FATAL_ERROR
            "${XTBLOOM_CMAKE_VARIABLE} contains a global /arch option; "
            "xTBloom CPU dispatch requires baseline-safe generic objects and "
            "adds /arch:AVX2 only to the dedicated AVX2 target")
        endif()
      endif()
    endforeach()
    foreach(XTBLOOM_MSVC_ENVIRONMENT_NAME IN ITEMS CL _CL_)
      if(XTBLOOM_MSVC_ENVIRONMENT_NAME STREQUAL "CL")
        set(XTBLOOM_MSVC_ENVIRONMENT_VALUE "$ENV{CL}")
      else()
        set(XTBLOOM_MSVC_ENVIRONMENT_VALUE "$ENV{_CL_}")
      endif()
      string(TOLOWER "${XTBLOOM_MSVC_ENVIRONMENT_VALUE}"
        XTBLOOM_MSVC_GLOBAL_FLAGS_LOWER)
      if(XTBLOOM_MSVC_GLOBAL_FLAGS_LOWER MATCHES "[-/]arch:")
        message(FATAL_ERROR
          "the ${XTBLOOM_MSVC_ENVIRONMENT_NAME} environment variable contains "
          "a global /arch option; xTBloom CPU dispatch requires baseline-safe "
          "generic objects and adds /arch:AVX2 only to the dedicated AVX2 target")
      endif()
    endforeach()
    unset(XTBLOOM_MSVC_ENVIRONMENT_NAME)
    unset(XTBLOOM_MSVC_ENVIRONMENT_VALUE)
    unset(XTBLOOM_MSVC_GLOBAL_FLAGS_LOWER)
    unset(XTBLOOM_CMAKE_VARIABLE)
    unset(XTBLOOM_CMAKE_VARIABLES)
    check_cxx_compiler_flag("/arch:AVX2" XTBLOOM_CXX_HAS_ARCH_AVX2)
    if(XTBLOOM_CXX_HAS_ARCH_AVX2)
      set(XTBLOOM_BUILD_AVX2_FMA_KERNELS ON)
      set(XTBLOOM_AVX2_FMA_COMPILE_OPTIONS "/arch:AVX2")
      # These objects are dispatch boundaries. /GL- prevents whole-program
      # optimization from merging ISA-specific code into generic code. On x64,
      # omitting /arch is MSVC's supported baseline; /arch:SSE2 is unsupported.
      target_compile_options(xtbloom_cpu_dispatch_objects PRIVATE /GL-)
      target_compile_options(xtbloom_gfn2_mulliken_baseline_objects PRIVATE
        /GL-)
      target_compile_options(xtbloom_integrals_baseline_objects PRIVATE /GL-)
    endif()
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    check_cxx_compiler_flag("-mavx2" XTBLOOM_CXX_HAS_MAVX2)
    check_cxx_compiler_flag("-mfma" XTBLOOM_CXX_HAS_MFMA)
    if(XTBLOOM_CXX_HAS_MAVX2 AND XTBLOOM_CXX_HAS_MFMA)
      check_cxx_compiler_flag("-mavx512f" XTBLOOM_CXX_HAS_MAVX512F)
      if(XTBLOOM_CXX_HAS_MAVX512F)
        set(XTBLOOM_BUILD_AVX512_FMA_KERNELS ON)
      endif()
      set(XTBLOOM_BUILD_AVX2_FMA_KERNELS ON)
      set(XTBLOOM_AVX2_FMA_COMPILE_OPTIONS
        "-march=x86-64;-mtune=generic;-mavx2;-mfma;-fno-lto")
      # Ensure generic detection and baseline leaves stay load-safe even when a
      # surrounding build environment supplies -march=native or LTO.
      target_compile_options(xtbloom_cpu_dispatch_objects PRIVATE
        -march=x86-64 -mtune=generic -mno-avx -mno-avx2 -mno-fma -fno-lto)
      target_compile_options(xtbloom_gfn2_mulliken_baseline_objects PRIVATE
        -march=x86-64 -mtune=generic -mno-avx -mno-avx2 -mno-fma -fno-lto)
      target_compile_options(xtbloom_integrals_baseline_objects PRIVATE
        -march=x86-64 -mtune=generic -mno-avx -mno-avx2 -mno-fma -fno-lto)
    endif()
  endif()
endif()

set(XTBLOOM_GFN2_DISPATCH_OBJECT_TARGETS
  xtbloom_cpu_dispatch_objects
  xtbloom_gfn2_mulliken_baseline_objects
)
set(XTBLOOM_GFN2_DISPATCH_OBJECTS
  $<TARGET_OBJECTS:xtbloom_cpu_dispatch_objects>
  $<TARGET_OBJECTS:xtbloom_gfn2_mulliken_baseline_objects>
)
set(XTBLOOM_COMMON_DISPATCH_OBJECT_TARGETS
  xtbloom_integrals_baseline_objects
)
set(XTBLOOM_COMMON_DISPATCH_OBJECTS
  $<TARGET_OBJECTS:xtbloom_integrals_baseline_objects>
)
if(XTBLOOM_BUILD_AVX2_FMA_KERNELS)
  add_library(xtbloom_gfn2_mulliken_avx2_objects OBJECT
    src/model/gfn2/mulliken_kernels_avx2.cpp
  )
  target_compile_features(xtbloom_gfn2_mulliken_avx2_objects PUBLIC cxx_std_17)
  target_include_directories(xtbloom_gfn2_mulliken_avx2_objects PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  target_compile_options(xtbloom_gfn2_mulliken_avx2_objects PRIVATE
    ${XTBLOOM_AVX2_FMA_COMPILE_OPTIONS})
  if(MSVC)
    target_compile_options(xtbloom_gfn2_mulliken_avx2_objects PRIVATE /GL-)
  endif()
  set_target_properties(xtbloom_gfn2_mulliken_avx2_objects PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    INTERPROCEDURAL_OPTIMIZATION OFF
    POSITION_INDEPENDENT_CODE ON
    VISIBILITY_INLINES_HIDDEN YES
  )
  add_library(xtbloom_integrals_avx2_objects OBJECT
    src/model/common/integrals_kernels_avx2.cpp
  )
  target_compile_features(xtbloom_integrals_avx2_objects PUBLIC cxx_std_17)
  target_include_directories(xtbloom_integrals_avx2_objects PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  target_compile_options(xtbloom_integrals_avx2_objects PRIVATE
    ${XTBLOOM_AVX2_FMA_COMPILE_OPTIONS})
  if(MSVC)
    target_compile_options(xtbloom_integrals_avx2_objects PRIVATE /GL-)
  endif()
  set_target_properties(xtbloom_integrals_avx2_objects PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    INTERPROCEDURAL_OPTIMIZATION OFF
    POSITION_INDEPENDENT_CODE ON
    VISIBILITY_INLINES_HIDDEN YES
  )
  target_compile_definitions(xtbloom_cpu_dispatch_objects PRIVATE
    XTBLOOM_HAS_AVX2_FMA_KERNELS=1)
  list(APPEND XTBLOOM_GFN2_DISPATCH_OBJECT_TARGETS
    xtbloom_gfn2_mulliken_avx2_objects)
  list(APPEND XTBLOOM_GFN2_DISPATCH_OBJECTS
    $<TARGET_OBJECTS:xtbloom_gfn2_mulliken_avx2_objects>)
  list(APPEND XTBLOOM_COMMON_DISPATCH_OBJECT_TARGETS
    xtbloom_integrals_avx2_objects)
  list(APPEND XTBLOOM_COMMON_DISPATCH_OBJECTS
    $<TARGET_OBJECTS:xtbloom_integrals_avx2_objects>)
  message(STATUS "xtbloom CPU ISA dispatch: baseline + AVX2/FMA Mulliken and integral kernels")
else()
  message(STATUS "xtbloom CPU ISA dispatch: baseline Mulliken and integral kernels only")
endif()

if(XTBLOOM_BUILD_AVX512_FMA_KERNELS)
  add_library(xtbloom_gfn2_mulliken_avx512_objects OBJECT
    src/model/gfn2/mulliken_kernels_avx512.cpp
  )
  target_compile_features(xtbloom_gfn2_mulliken_avx512_objects PUBLIC cxx_std_17)
  target_include_directories(xtbloom_gfn2_mulliken_avx512_objects PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  target_compile_options(xtbloom_gfn2_mulliken_avx512_objects PRIVATE
    -march=x86-64 -mtune=generic -mavx2 -mfma -mavx512f -fno-lto)
  set_target_properties(xtbloom_gfn2_mulliken_avx512_objects PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    INTERPROCEDURAL_OPTIMIZATION OFF
    POSITION_INDEPENDENT_CODE ON
    VISIBILITY_INLINES_HIDDEN YES
  )
  target_compile_definitions(xtbloom_cpu_dispatch_objects PRIVATE
    XTBLOOM_HAS_AVX512_FMA_KERNELS=1)
  list(APPEND XTBLOOM_GFN2_DISPATCH_OBJECT_TARGETS
    xtbloom_gfn2_mulliken_avx512_objects)
  list(APPEND XTBLOOM_GFN2_DISPATCH_OBJECTS
    $<TARGET_OBJECTS:xtbloom_gfn2_mulliken_avx512_objects>)
  message(STATUS "xtbloom CPU ISA dispatch: isolated AVX-512/FMA Mulliken kernels")
endif()

add_library(xtbloom_model_common_cpu_objects OBJECT
  src/model/common/sto.cpp
  src/model/common/integrals.cpp
  src/model/common/projection_basis.cpp
  src/model/common/scc_mixer.cpp
  # The generalized eigensolver and fixed periodic charge-response algebra
  # are model-neutral even though their established internal namespace is
  # retained for source compatibility. Both GFN1 and GFN2 consume them.
  src/model/gfn2/eigensolver.cpp
  src/model/gfn2/periodic_embedding.cpp
  # The sealed ES2 implementation is shared by GFN2 arithmetic and GFN1
  # harmonic plan builders. Its legacy namespace remains internal and does
  # not make the rest of the GFN2 physics target a GFN1 dependency.
  src/model/gfn2/es2.cpp
)
target_compile_features(xtbloom_model_common_cpu_objects PUBLIC cxx_std_17)
target_include_directories(xtbloom_model_common_cpu_objects PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
set_target_properties(xtbloom_model_common_cpu_objects PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON
  VISIBILITY_INLINES_HIDDEN YES
)
if(XTBLOOM_BUILD_AVX2_FMA_KERNELS)
  target_compile_definitions(xtbloom_model_common_cpu_objects PRIVATE
    XTBLOOM_HAS_AVX2_FMA_KERNELS=1)
endif()
if(CMAKE_DL_LIBS)
  target_link_libraries(xtbloom_model_common_cpu_objects PUBLIC ${CMAKE_DL_LIBS})
endif()

if(XTBLOOM_CPU_LINALG_RUNTIME)
  target_compile_definitions(xtbloom_model_common_cpu_objects PRIVATE
    "XTBLOOM_CONFIGURED_CPU_LINALG_RUNTIME=\"${XTBLOOM_CPU_LINALG_RUNTIME}\""
  )
endif()
if(XTBLOOM_CPU_LINALG_RUNTIME_IS_MKL)
  target_compile_definitions(xtbloom_model_common_cpu_objects PRIVATE
    XTBLOOM_CONFIGURED_CPU_LINALG_MKL=1
  )
endif()
if(XTBLOOM_CPU_LINALG_SHIM)
  target_compile_definitions(xtbloom_model_common_cpu_objects PRIVATE
    XTBLOOM_CONFIGURED_CPU_LINALG_SHIM=1
  )
  add_dependencies(xtbloom_model_common_cpu_objects xtbloom_mkl_lp64_shim)
endif()
if(XTBLOOM_WHEEL_OPENBLAS)
  if(XTBLOOM_WHEEL_OPENBLAS_PYODIDE)
    target_compile_definitions(xtbloom_model_common_cpu_objects PRIVATE
      XTBLOOM_CONFIGURED_PYODIDE_OPENBLAS=1
      "XTBLOOM_CONFIGURED_PYODIDE_OPENBLAS_CONFIG_PREFIX=\"${XTBLOOM_WHEEL_OPENBLAS_CONFIG_PREFIX}\""
      "XTBLOOM_CONFIGURED_PYODIDE_OPENBLAS_ADAPTER=\"${XTBLOOM_WHEEL_OPENBLAS_ADAPTER_NAME}\""
    )
    add_dependencies(xtbloom_model_common_cpu_objects xtbloom_pyodide_lapacke)
  else()
    target_compile_definitions(xtbloom_model_common_cpu_objects PRIVATE
      XTBLOOM_CONFIGURED_WHEEL_OPENBLAS=1
      "XTBLOOM_CONFIGURED_WHEEL_OPENBLAS_CONFIG_PREFIX=\"${XTBLOOM_WHEEL_OPENBLAS_CONFIG_PREFIX}\""
    )
    if(XTBLOOM_WHEEL_OPENBLAS_DESKTOP)
      target_compile_definitions(xtbloom_model_common_cpu_objects PRIVATE
        "XTBLOOM_CONFIGURED_WHEEL_OPENBLAS_FILENAME=\"${XTBLOOM_WHEEL_OPENBLAS_INSTALL_NAME}\""
      )
    endif()
    if(XTBLOOM_WHEEL_OPENBLAS_LINUX_SHIM)
      add_dependencies(xtbloom_model_common_cpu_objects xtbloom_openblas_lp64_shim)
    elseif(APPLE)
      add_dependencies(xtbloom_model_common_cpu_objects xtbloom_wheel_openblas_provider)
    endif()
  endif()
endif()

add_library(xtbloom_gfn2_cpu_objects OBJECT
  src/backends/common/gfn2_plan_schema.cpp
  src/model/gfn2/aes2.cpp
  src/model/gfn2/alpb.cpp
  src/model/gfn2/basis.cpp
  src/model/gfn2/coordination.cpp
  src/model/gfn2/d4.cpp
  src/model/gfn2/es3.cpp
  src/model/gfn2/external_point_charges.cpp
  src/model/gfn2/force.cpp
  src/model/gfn2/h0.cpp
  src/model/gfn2/lattice.cpp
  src/model/gfn2/mulliken.cpp
  src/model/gfn2/mulliken_kernels.cpp
  src/model/gfn2/periodic_ewald.cpp
  src/model/gfn2/periodic_integrals.cpp
  src/model/gfn2/periodic_multipole.cpp
  src/model/gfn2/periodic_topology.cpp
  src/model/gfn2/repulsion.cpp
  src/model/gfn2/scc_driver.cpp
  src/model/gfn2/scc_mixer.cpp
  src/model/gfn2/spin.cpp
  src/model/gfn2/wavefunction.cpp
)

target_compile_features(xtbloom_gfn2_cpu_objects PUBLIC cxx_std_17)
target_include_directories(xtbloom_gfn2_cpu_objects PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
set_target_properties(xtbloom_gfn2_cpu_objects PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON
  VISIBILITY_INLINES_HIDDEN YES
)
if(XTBLOOM_BUILD_AVX2_FMA_KERNELS)
  target_compile_definitions(xtbloom_gfn2_cpu_objects PRIVATE
    XTBLOOM_HAS_AVX2_FMA_KERNELS=1)
endif()
if(XTBLOOM_BUILD_AVX512_FMA_KERNELS)
  target_compile_definitions(xtbloom_gfn2_cpu_objects PRIVATE
    XTBLOOM_HAS_AVX512_FMA_KERNELS=1)
endif()
# Keep the complete CPU GFN1 implementation in its own object target so the
# public library can publish the already-reserved model tag without merging
# the model-owned source graph into GFN2. Both models share only the reviewed
# CPU linear-algebra/provider boundary above.
add_library(xtbloom_gfn1_cpu_objects OBJECT
  src/model/gfn1/basis.cpp
  src/model/gfn1/coordination.cpp
  src/model/gfn1/d3.cpp
  src/model/gfn1/es2.cpp
  src/model/gfn1/es3.cpp
  src/model/gfn1/external_point_charges.cpp
  src/model/gfn1/force.cpp
  src/model/gfn1/h0.cpp
  src/model/gfn1/halogen.cpp
  src/model/gfn1/mulliken.cpp
  src/model/gfn1/repulsion.cpp
  src/model/gfn1/scc_driver.cpp
  src/model/gfn1/scc_mixer.cpp
  src/model/gfn1/spin.cpp
  src/model/gfn1/wavefunction.cpp
  src/runtime/gfn1_cpu_execution.cpp
)
target_compile_features(xtbloom_gfn1_cpu_objects PUBLIC cxx_std_17)
target_include_directories(xtbloom_gfn1_cpu_objects PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
set_target_properties(xtbloom_gfn1_cpu_objects PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON
  VISIBILITY_INLINES_HIDDEN YES
)

# Interface wrappers include object files as link inputs while propagating the
# object targets' include paths and provider requirements. GFN1 deliberately
# receives only its own terms plus the small shared-model target.
add_library(xtbloom_gfn2_cpu INTERFACE)
target_link_libraries(xtbloom_gfn2_cpu INTERFACE
  ${XTBLOOM_COMMON_DISPATCH_OBJECT_TARGETS}
  ${XTBLOOM_GFN2_DISPATCH_OBJECT_TARGETS}
  xtbloom_model_common_cpu_objects
  xtbloom_gfn2_cpu_objects
  ${XTBLOOM_COMMON_DISPATCH_OBJECTS}
  ${XTBLOOM_GFN2_DISPATCH_OBJECTS}
  $<TARGET_OBJECTS:xtbloom_model_common_cpu_objects>
  $<TARGET_OBJECTS:xtbloom_gfn2_cpu_objects>
)

# CUDA's native-periodic correctness bridge reuses the already validated host
# GFN2 executor while the device Ewald/multipole kernels are still being
# integrated.  White-box CUDA executables link the backend object files
# directly, so the bridge's hidden CPU symbols cannot be resolved from the
# shared xtbloom library.  Keep a private archive for those consumers instead
# of exporting a second public implementation or compiling the same source
# into the CUDA backend object target (which would duplicate symbols in the
# final shared library).
add_library(xtbloom_gfn2_cpu_runtime STATIC
  src/runtime/gfn2_cpu_execution.cpp
)
target_compile_features(xtbloom_gfn2_cpu_runtime PUBLIC cxx_std_17)
target_include_directories(xtbloom_gfn2_cpu_runtime PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${XTBLOOM_GENERATED_INCLUDE_DIR}
)
set_target_properties(xtbloom_gfn2_cpu_runtime PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON
  VISIBILITY_INLINES_HIDDEN YES
)
target_link_libraries(xtbloom_gfn2_cpu_runtime PUBLIC xtbloom_gfn2_cpu)

add_library(xtbloom_gfn1_cpu INTERFACE)
target_link_libraries(xtbloom_gfn1_cpu INTERFACE
  ${XTBLOOM_COMMON_DISPATCH_OBJECT_TARGETS}
  xtbloom_model_common_cpu_objects
  xtbloom_gfn1_cpu_objects
  ${XTBLOOM_COMMON_DISPATCH_OBJECTS}
  $<TARGET_OBJECTS:xtbloom_model_common_cpu_objects>
  $<TARGET_OBJECTS:xtbloom_gfn1_cpu_objects>
)

add_library(xtbloom
  src/api.cpp
  src/runtime/backend.cpp
  src/runtime/gfn2_cpu_execution.cpp
  src/runtime/model_plan.cpp
  src/runtime/model_registry.cpp
  src/runtime/request.cpp
  src/runtime/result_owner.cpp
  src/runtime/validation.cpp
  ${XTBLOOM_COMMON_DISPATCH_OBJECTS}
  ${XTBLOOM_GFN2_DISPATCH_OBJECTS}
  $<TARGET_OBJECTS:xtbloom_model_common_cpu_objects>
  $<TARGET_OBJECTS:xtbloom_gfn1_cpu_objects>
  $<TARGET_OBJECTS:xtbloom_gfn2_cpu_objects>
)
add_library(xtbloom::xtbloom ALIAS xtbloom)

target_compile_features(xtbloom PUBLIC cxx_std_17)
target_include_directories(xtbloom
  PUBLIC
    $<BUILD_INTERFACE:${XTBLOOM_GENERATED_INCLUDE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_definitions(xtbloom PRIVATE XTBLOOM_BUILDING_LIBRARY)
target_link_libraries(xtbloom PRIVATE Threads::Threads)
if(CMAKE_DL_LIBS)
  target_link_libraries(xtbloom PRIVATE ${CMAKE_DL_LIBS})
endif()
set_target_properties(xtbloom PROPERTIES
  CUDA_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
)
if(NOT XTBLOOM_PYTHON_WHEEL)
  # Native SDK installs retain the normal SONAME chain.  Wheel archives often
  # dereference those symlinks and would otherwise store the large CUDA shared
  # object three times, so wheel builds deliberately install one unversioned
  # library instead.
  set_target_properties(xtbloom PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${XTBLOOM_ABI_SOVERSION}
  )
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(xtbloom PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/xtbloom.map"
  )
  set_property(TARGET xtbloom APPEND PROPERTY
    LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/cmake/xtbloom.map
  )
endif()

if(XTBLOOM_HAS_CUDA)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/xtbloom_cuda_backend.cmake)
  target_sources(xtbloom PRIVATE
    $<TARGET_OBJECTS:xtbloom_cuda_backend>
  )
  # The NVIDIA runtime/math/driver libraries are intentionally not linked or
  # exported transitively; startup pre-resolution fills hidden trampoline
  # tables and the installed library does not demand them at load time.
  target_compile_definitions(xtbloom PRIVATE XTBLOOM_HAS_CUDA=1)
  set_target_properties(xtbloom PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_RUNTIME_LIBRARY None
  )
  # xtbloom uses relocatable device code for cross-translation-unit constants,
  # but it does not launch child kernels through CUDA Dynamic Parallelism.
  # Exclude nvcc's otherwise-default static device-runtime input explicitly.
  target_link_options(xtbloom PRIVATE
    "$<DEVICE_LINK:--cudadevrt=none>"
    "LINKER:-z,defs"
  )
endif()

if(XTBLOOM_BUILD_TESTS)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/xtbloom_tests.cmake)
endif()

install(TARGETS xtbloom EXPORT xtbloomTargets)
# Keep the experimental external energy callback header out of any local install
# artifact as well as out of the released xTBloom ABI. It remains available to
# research-only targets from the source tree.
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  PATTERN "xtbloom_external_energy.h" EXCLUDE)
install(FILES ${XTBLOOM_GENERATED_INCLUDE_DIR}/xtbloom/version.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/xtbloom
)
# Legal material is part of the installed SDK contract. Keep project terms,
# third-party notices, and machine-readable provenance together so native
# consumers receive the same audit trail as source and Python distributions.
install(FILES LICENSE CUDA_MKL_LINKING_EXCEPTION THIRD_PARTY_NOTICES.md
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/xtbloom
)
install(DIRECTORY LICENSES/
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/xtbloom/third-party
  # Eigen is acquired and compiled only by the browser target. Its retained
  # legal records belong to the source/sdist and Pages boundaries, not native
  # SDK installs or Python wheels.
  PATTERN "eigen" EXCLUDE
)
install(FILES
  data/parameters/manifest.json
  data/parameters/sto_manifest.json
  data/parameters/spin_manifest.json
  data/parameters/d4_manifest.json
  data/parameters/gfn1_manifest.json
  data/parameters/gfn1_d3_manifest.json
  data/parameters/gfn1_legacy_sto_manifest.json
  data/parameters/mctc_manifest.json
  cmake/3rdparty/implib_manifest.json
  cmake/3rdparty/scipy_openblas32_manifest.json
  cmake/3rdparty/pyodide_openblas_manifest.json
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/xtbloom/provenance
)
install(FILES cmake/3rdparty/torch-stable/manifest.json
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/xtbloom/provenance
  RENAME torch_stable_manifest.json
)
install(FILES data/parameters/d4.NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/xtbloom/third-party/d4
)
install(DIRECTORY data/parameters/licenses/
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/xtbloom/third-party/d4
)
install(EXPORT xtbloomTargets
  FILE xtbloomTargets.cmake
  NAMESPACE xtbloom::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/xtbloom
)

# A CUDA-enabled build records the compatible major version of the CUDA
# runtime it dlopens so the installed CMake config can warn consumers that the
# runtime they have may be incompatible (the library itself no longer links
# against the toolkit; see src/runtime/cuda_dlopen.c).
if(NOT XTBLOOM_HAS_CUDA)
  set(XTBLOOM_CUDA_TOOLKIT_MAJOR 0)
  set(XTBLOOM_CUDA_TOOLKIT_MINOR 0)
endif()
configure_package_config_file(
  cmake/xtbloomConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/xtbloomConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/xtbloom
)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/xtbloomConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/xtbloomConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/xtbloomConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/xtbloom
)

message(STATUS "xtbloom product version: ${XTBLOOM_VERSION_FULL}")
message(STATUS "xtbloom CUDA backend: ${XTBLOOM_HAS_CUDA}")

if(XTBLOOM_BUILD_WEB_DEMO)
  add_subdirectory(web)
endif()

if(XTBLOOM_BUILD_EXTERNAL_ENERGY_SMOKE)
  add_executable(xtbloom_external_energy_callback_smoke tools/external_energy_callback_smoke.cpp)
  target_include_directories(xtbloom_external_energy_callback_smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(xtbloom_external_energy_callback_smoke PRIVATE xtbloom)

  add_executable(xtbloom_external_energy_projection_basis_smoke
    tools/external_energy_projection_basis_smoke.cpp)
  target_include_directories(xtbloom_external_energy_projection_basis_smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(xtbloom_external_energy_projection_basis_smoke PRIVATE
    xtbloom
    xtbloom_cpu_dispatch_objects
    xtbloom_model_common_cpu_objects
    xtbloom_integrals_baseline_objects
    xtbloom_gfn2_cpu_objects
    xtbloom_gfn2_mulliken_baseline_objects)
  if(TARGET xtbloom_integrals_avx2_objects)
    target_link_libraries(xtbloom_external_energy_projection_basis_smoke PRIVATE
      xtbloom_integrals_avx2_objects)
  endif()
  if(TARGET xtbloom_gfn2_mulliken_avx2_objects)
    target_link_libraries(xtbloom_external_energy_projection_basis_smoke PRIVATE
      xtbloom_gfn2_mulliken_avx2_objects)
  endif()
  if(TARGET xtbloom_gfn2_mulliken_avx512_objects)
    target_link_libraries(xtbloom_external_energy_projection_basis_smoke PRIVATE
      xtbloom_gfn2_mulliken_avx512_objects)
  endif()

  # Register the focused executables only in test-enabled source builds. They
  # are never installed, but exercising them in coverage builds validates the
  # extension through the same shared-library boundary used by consumers.
  if(XTBLOOM_BUILD_TESTS)
    add_test(
      NAME xtbloom.external_energy.callback_smoke
      COMMAND xtbloom_external_energy_callback_smoke)
    add_test(
      NAME xtbloom.external_energy.projection_basis_smoke
      COMMAND xtbloom_external_energy_projection_basis_smoke)
    set_tests_properties(
      xtbloom.external_energy.callback_smoke
      xtbloom.external_energy.projection_basis_smoke
      PROPERTIES LABELS "external-energy;public-api")
  endif()
endif()
