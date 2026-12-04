# CPU BLAS/LAPACKE provider discovery, host-isolated MKL shim, and wheel OpenBLAS shims.
# Included from the root CMakeLists.txt.

# Linux provider isolation and its focused tests share one compile-time proof of
# the complete GNU namespace API. musl and other Linux libcs that do not expose
# dlmopen/dlinfo must not accidentally accept an MKL or wheel-isolation build.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_LIBRARIES ${CMAKE_DL_LIBS})
  check_cxx_source_compiles([=[
    #ifndef _GNU_SOURCE
    #define _GNU_SOURCE 1
    #endif
    #include <dlfcn.h>
    #include <link.h>
    int main() {
      void* handle = dlmopen(LM_ID_NEWLM, nullptr, RTLD_NOW | RTLD_LOCAL);
      Lmid_t namespace_id = LM_ID_BASE;
      return handle == nullptr ? 0 : dlinfo(handle, RTLD_DI_LMID, &namespace_id);
    }
  ]=] XTBLOOM_HAS_DLMOPEN_NAMESPACE)
  cmake_pop_check_state()
else()
  set(XTBLOOM_HAS_DLMOPEN_NAMESPACE OFF)
endif()

set(XTBLOOM_MKL_TSS_BRIDGE_COMPILER_SUPPORTED OFF)
if(CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
  set(XTBLOOM_MKL_TSS_BRIDGE_COMPILER_SUPPORTED ON)
endif()

function(xtbloom_add_mkl_pthread_tss_bridge target output_name)
  # This bridge must enter a new namespace before libc/libdl. Keep it free of
  # startup objects, compiler runtimes, sanitizers, and every DT_NEEDED edge.
  # The exact no-runtime link contract is currently proven only for these ELF
  # compiler drivers; rejecting other compilers is safer than silently adding
  # a libc/compiler-runtime dependency before private TSS is bridged.
  if(NOT XTBLOOM_MKL_TSS_BRIDGE_COMPILER_SUPPORTED)
    message(FATAL_ERROR
      "The MKL pthread TSS bridge requires a GNU- or Clang-compatible C compiler"
    )
  endif()
  add_library(${target} SHARED src/runtime/mkl_pthread_tss_bridge.c)
  target_compile_features(${target} PRIVATE c_std_11)
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_options(${target} PRIVATE
    -fno-stack-protector
    -fno-sanitize=all
    -fno-profile-arcs
    -fno-test-coverage
  )
  target_link_options(${target} PRIVATE
    -nostdlib
    -nodefaultlibs
    -nostartfiles
    -fno-sanitize=all
    -fno-profile-arcs
    -fno-test-coverage
    "LINKER:-z,defs"
  )
  set_target_properties(${target} PROPERTIES
    OUTPUT_NAME ${output_name}
    C_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE YES
  )
endfunction()

# The eigensolver requires one dlopen-able runtime that provides LAPACKE and
# CBLAS together. FindBLAS/FindLAPACK may also report split reference libraries
# (for example liblapack.so plus libblas.so), so validate every candidate as a
# self-contained runtime before baking its path into the library or enabling
# production-backend tests.
function(xtbloom_cpu_linalg_has_symbol_set candidate symbol_prefix result)
  set(symbol_set_complete ON)
  foreach(symbol IN ITEMS
      LAPACKE_dpotrf_work
      LAPACKE_dpocon_work
      LAPACKE_dsyevd_work
      cblas_dtrsm
      cblas_dgemm
  )
    unset(XTBLOOM_CPU_LINALG_SYMBOL_FOUND CACHE)
    check_library_exists(
      "${candidate}" "${symbol_prefix}${symbol}" ""
      XTBLOOM_CPU_LINALG_SYMBOL_FOUND
    )
    if(NOT XTBLOOM_CPU_LINALG_SYMBOL_FOUND)
      set(symbol_set_complete OFF)
      unset(XTBLOOM_CPU_LINALG_SYMBOL_FOUND CACHE)
      break()
    endif()
    unset(XTBLOOM_CPU_LINALG_SYMBOL_FOUND CACHE)
  endforeach()
  set(${result} ${symbol_set_complete} PARENT_SCOPE)
endfunction()

function(xtbloom_cpu_linalg_has_local_thread_control candidate result)
  # xtbloom parallelizes over systems. Accept a provider only when each worker
  # can suppress nested BLAS threads without mutating another worker's state.
  set(has_local_thread_control OFF)
  foreach(symbol IN ITEMS
      MKL_Set_Num_Threads_Local
      openblas_set_num_threads_local
      scipy_openblas_set_num_threads_local
  )
    unset(XTBLOOM_CPU_LINALG_THREAD_CONTROL_FOUND CACHE)
    check_library_exists(
      "${candidate}" "${symbol}" ""
      XTBLOOM_CPU_LINALG_THREAD_CONTROL_FOUND
    )
    if(XTBLOOM_CPU_LINALG_THREAD_CONTROL_FOUND)
      set(has_local_thread_control ON)
      unset(XTBLOOM_CPU_LINALG_THREAD_CONTROL_FOUND CACHE)
      break()
    endif()
    unset(XTBLOOM_CPU_LINALG_THREAD_CONTROL_FOUND CACHE)
  endforeach()
  set(${result} ${has_local_thread_control} PARENT_SCOPE)
endfunction()

function(xtbloom_validate_cpu_linalg_runtime candidate result symbol_prefix_result)
  if(NOT EXISTS "${candidate}" OR IS_DIRECTORY "${candidate}")
    set(${result} OFF PARENT_SCOPE)
    set(${symbol_prefix_result} "" PARENT_SCOPE)
    return()
  endif()

  # check_library_exists can successfully link a static archive, but the
  # production backend must be able to dlopen the exact configured path.
  get_filename_component(candidate_realpath "${candidate}" REALPATH)
  string(TOLOWER "${candidate}" candidate_lower)
  string(TOLOWER "${candidate_realpath}" candidate_realpath_lower)
  if(candidate_lower MATCHES "\\.a$" OR candidate_realpath_lower MATCHES "\\.a$")
    set(${result} OFF PARENT_SCOPE)
    set(${symbol_prefix_result} "" PARENT_SCOPE)
    return()
  endif()
  # OpenBLAS publishes its integer ABI in the get_config string embedded in
  # the shared object. Reject INTERFACE64 builds before tests link to them and
  # call the provider directly with xtbloom's 32-bit LapackInt declarations.
  file(STRINGS "${candidate_realpath}" ilp64_markers REGEX "USE64BITINT" LIMIT_COUNT 1)
  if(ilp64_markers)
    set(${result} OFF PARENT_SCOPE)
    set(${symbol_prefix_result} "" PARENT_SCOPE)
    return()
  endif()

  xtbloom_cpu_linalg_has_local_thread_control(
    "${candidate}" has_local_thread_control
  )
  if(NOT has_local_thread_control)
    set(${result} OFF PARENT_SCOPE)
    set(${symbol_prefix_result} "" PARENT_SCOPE)
    return()
  endif()

  xtbloom_cpu_linalg_has_symbol_set("${candidate}" "" has_standard_symbols)
  if(has_standard_symbols)
    set(${result} ON PARENT_SCOPE)
    set(${symbol_prefix_result} "" PARENT_SCOPE)
    return()
  endif()

  # scipy-openblas32 deliberately prefixes its public ABI with ``scipy_`` to
  # avoid interposing on another BLAS already loaded by NumPy or the host.
  xtbloom_cpu_linalg_has_symbol_set("${candidate}" "scipy_" has_scipy_symbols)
  set(${result} ${has_scipy_symbols} PARENT_SCOPE)
  if(has_scipy_symbols)
    set(${symbol_prefix_result} "scipy_" PARENT_SCOPE)
  else()
    set(${symbol_prefix_result} "" PARENT_SCOPE)
  endif()
endfunction()

# Wheels carry a reviewed private OpenBLAS cohort rather than requiring an end
# user provider. Native builds use scipy-openblas32 from the isolated PEP 517
# environment. Pyodide uses the exact official 314.0.4 WebAssembly artifact and
# a narrow LAPACKE adapter; its retained recipe and libf2c source closure are
# verified before CMake accepts the binary. Linux uses a private shim so
# auditwheel follows and collision-renames the ELF dependency closure. macOS
# and Windows copy the already self-contained native cohort under private names.
set(XTBLOOM_WHEEL_OPENBLAS OFF)
set(XTBLOOM_WHEEL_OPENBLAS_LINUX_SHIM OFF)
set(XTBLOOM_WHEEL_OPENBLAS_DESKTOP OFF)
set(XTBLOOM_WHEEL_OPENBLAS_PYODIDE OFF)
if(XTBLOOM_BUNDLE_WHEEL_OPENBLAS AND NOT XTBLOOM_PYTHON_WHEEL)
  message(FATAL_ERROR
    "XTBLOOM_BUNDLE_WHEEL_OPENBLAS requires XTBLOOM_PYTHON_WHEEL=ON")
endif()
if(XTBLOOM_BUNDLE_WHEEL_OPENBLAS)
  if(XTBLOOM_CPU_LINALG_LIBRARY)
    message(FATAL_ERROR
      "XTBLOOM_CPU_LINALG_LIBRARY cannot override the reviewed private provider "
      "in XTBLOOM_PYTHON_WHEEL builds")
  endif()

  string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" xtbloom_wheel_processor)
  if(CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    set(XTBLOOM_WHEEL_OPENBLAS_PLATFORM pyodide)
    set(XTBLOOM_WHEEL_OPENBLAS_ARCH wasm32)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(XTBLOOM_WHEEL_OPENBLAS_PLATFORM linux)
    if(xtbloom_wheel_processor MATCHES "^(x86_64|amd64)$")
      set(XTBLOOM_WHEEL_OPENBLAS_ARCH x86_64)
    elseif(xtbloom_wheel_processor MATCHES "^(aarch64|arm64)$")
      set(XTBLOOM_WHEEL_OPENBLAS_ARCH aarch64)
    else()
      message(FATAL_ERROR
        "Python wheels support private OpenBLAS on Linux x86_64/aarch64, not "
        "'${CMAKE_SYSTEM_PROCESSOR}'")
    endif()
  elseif(APPLE)
    set(XTBLOOM_WHEEL_OPENBLAS_PLATFORM macos)
    if(xtbloom_wheel_processor MATCHES "^(x86_64|amd64)$")
      set(XTBLOOM_WHEEL_OPENBLAS_ARCH x86_64)
    elseif(xtbloom_wheel_processor MATCHES "^(aarch64|arm64)$")
      set(XTBLOOM_WHEEL_OPENBLAS_ARCH arm64)
    else()
      message(FATAL_ERROR
        "Python wheels support private OpenBLAS on macOS x86_64/arm64, not "
        "'${CMAKE_SYSTEM_PROCESSOR}'")
    endif()
  elseif(WIN32)
    set(XTBLOOM_WHEEL_OPENBLAS_PLATFORM windows)
    if(xtbloom_wheel_processor MATCHES "^(x86_64|amd64)$")
      set(XTBLOOM_WHEEL_OPENBLAS_ARCH amd64)
    elseif(xtbloom_wheel_processor MATCHES "^(aarch64|arm64)$")
      set(XTBLOOM_WHEEL_OPENBLAS_ARCH arm64)
    else()
      message(FATAL_ERROR
        "Python wheels support private OpenBLAS on Windows AMD64/ARM64, not "
        "'${CMAKE_SYSTEM_PROCESSOR}'")
    endif()
  else()
    message(FATAL_ERROR
      "Python wheels do not have a reviewed private OpenBLAS provider for "
      "${CMAKE_SYSTEM_NAME}")
  endif()

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # dlmopen is part of the Linux wheel's host-isolation contract, not an
    # optional optimization. Prove namespace creation and inspection before
    # accepting the build input.
    if(NOT XTBLOOM_HAS_DLMOPEN_NAMESPACE)
      message(FATAL_ERROR
        "XTBLOOM_PYTHON_WHEEL requires glibc dlmopen/dlinfo namespace isolation")
    endif()
  endif()

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  if(CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    set(XTBLOOM_OPENBLAS_PROVENANCE
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/3rdparty/pyodide_openblas_manifest.json")
    execute_process(
      COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/ci/resolve-pyodide-openblas.py"
        --manifest "${XTBLOOM_OPENBLAS_PROVENANCE}"
        --cache-dir "${CMAKE_CURRENT_SOURCE_DIR}/build/pyodide-openblas-provider"
        --require-existing
      RESULT_VARIABLE xtbloom_openblas_resolve_status
      OUTPUT_VARIABLE xtbloom_openblas_resolve_output
      ERROR_VARIABLE xtbloom_openblas_resolve_error
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
  else()
    set(XTBLOOM_OPENBLAS_PROVENANCE
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/3rdparty/scipy_openblas32_manifest.json")
    execute_process(
      COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/ci/resolve-openblas-wheel.py"
        --manifest "${XTBLOOM_OPENBLAS_PROVENANCE}"
        --platform "${XTBLOOM_WHEEL_OPENBLAS_PLATFORM}"
        --architecture "${XTBLOOM_WHEEL_OPENBLAS_ARCH}"
      RESULT_VARIABLE xtbloom_openblas_resolve_status
      OUTPUT_VARIABLE xtbloom_openblas_resolve_output
      ERROR_VARIABLE xtbloom_openblas_resolve_error
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
  endif()
  if(NOT xtbloom_openblas_resolve_status EQUAL 0)
    message(FATAL_ERROR
      "failed to resolve the reviewed wheel OpenBLAS build input:\n"
      "${xtbloom_openblas_resolve_error}")
  endif()
  string(JSON XTBLOOM_WHEEL_OPENBLAS_LIBRARY GET
    "${xtbloom_openblas_resolve_output}" provider_path)
  string(JSON XTBLOOM_WHEEL_OPENBLAS_CONFIG_PREFIX GET
    "${xtbloom_openblas_resolve_output}" expected_config_prefix)
  string(JSON XTBLOOM_WHEEL_OPENBLAS_INSTALL_NAME GET
    "${xtbloom_openblas_resolve_output}" provider_install_name)
  if(CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    string(JSON XTBLOOM_WHEEL_OPENBLAS_ADAPTER_NAME GET
      "${xtbloom_openblas_resolve_output}" adapter_install_name)
  endif()
  get_filename_component(XTBLOOM_WHEEL_OPENBLAS_DIRECTORY
    "${XTBLOOM_WHEEL_OPENBLAS_LIBRARY}" DIRECTORY)
  set(XTBLOOM_WHEEL_OPENBLAS ON)
  if(CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    set(XTBLOOM_WHEEL_OPENBLAS_PYODIDE ON)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(XTBLOOM_WHEEL_OPENBLAS_LINUX_SHIM ON)
  else()
    set(XTBLOOM_WHEEL_OPENBLAS_DESKTOP ON)
  endif()
  message(STATUS
    "xtbloom wheel OpenBLAS build input (${XTBLOOM_WHEEL_OPENBLAS_PLATFORM}-"
    "${XTBLOOM_WHEEL_OPENBLAS_ARCH}): ${XTBLOOM_WHEEL_OPENBLAS_LIBRARY}")
endif()

# Bake a verified absolute path into the library so a non-system LP64 runtime
# can be found without LD_LIBRARY_PATH. This remains a lazy dlopen: libxtbloom
# never gains a hard DT_NEEDED dependency that would make the CUDA backend
# unloadable when no BLAS is installed.
set(XTBLOOM_CPU_LINALG_RUNTIME "")
set(XTBLOOM_CPU_LINALG_SYMBOL_PREFIX "")
if(XTBLOOM_CPU_LINALG_LIBRARY)
  set(XTBLOOM_CONFIGURED_CPU_LINALG_LIBRARY "${XTBLOOM_CPU_LINALG_LIBRARY}")
else()
  set(XTBLOOM_CONFIGURED_CPU_LINALG_LIBRARY "")
endif()

if(XTBLOOM_CONFIGURED_CPU_LINALG_LIBRARY)
  xtbloom_validate_cpu_linalg_runtime(
    "${XTBLOOM_CONFIGURED_CPU_LINALG_LIBRARY}"
    configured_runtime_is_compatible
    configured_runtime_symbol_prefix
  )
  if(NOT configured_runtime_is_compatible)
    message(FATAL_ERROR
      "XTBLOOM_CPU_LINALG_LIBRARY=${XTBLOOM_CONFIGURED_CPU_LINALG_LIBRARY} does not provide a "
      "complete LP64 LAPACKE+CBLAS runtime with local thread control"
    )
  endif()
  set(XTBLOOM_CPU_LINALG_RUNTIME "${XTBLOOM_CONFIGURED_CPU_LINALG_LIBRARY}")
  set(XTBLOOM_CPU_LINALG_SYMBOL_PREFIX "${configured_runtime_symbol_prefix}")
elseif(NOT XTBLOOM_WHEEL_OPENBLAS)
  if(DEFINED BLA_SIZEOF_INTEGER)
    set(XTBLOOM_SAVED_BLA_SIZEOF_INTEGER "${BLA_SIZEOF_INTEGER}")
    set(XTBLOOM_HAD_BLA_SIZEOF_INTEGER ON)
  else()
    set(XTBLOOM_HAD_BLA_SIZEOF_INTEGER OFF)
  endif()
  # xtbloom's public and internal eigensolver ABI uses 32-bit LAPACK integers;
  # prevent FindBLAS/FindLAPACK from selecting an ILP64 provider automatically.
  set(BLA_SIZEOF_INTEGER 4)
  find_package(BLAS QUIET)
  if(BLAS_FOUND)
    find_package(LAPACK QUIET)
  endif()
  if(XTBLOOM_HAD_BLA_SIZEOF_INTEGER)
    set(BLA_SIZEOF_INTEGER "${XTBLOOM_SAVED_BLA_SIZEOF_INTEGER}")
  else()
    unset(BLA_SIZEOF_INTEGER)
  endif()
  set(XTBLOOM_CPU_LINALG_CANDIDATES "")
  foreach(candidate IN LISTS LAPACK_LIBRARIES BLAS_LIBRARIES)
    if(NOT IS_ABSOLUTE "${candidate}")
      continue()
    endif()
    string(TOLOWER "${candidate}" candidate_lower)
    if(candidate_lower MATCHES "intel|mkl_rt|openblas|scipy_openblas")
      list(APPEND XTBLOOM_CPU_LINALG_CANDIDATES "${candidate}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES XTBLOOM_CPU_LINALG_CANDIDATES)
  foreach(candidate IN LISTS XTBLOOM_CPU_LINALG_CANDIDATES)
    xtbloom_validate_cpu_linalg_runtime(
      "${candidate}" candidate_is_compatible candidate_symbol_prefix
    )
    if(candidate_is_compatible)
      set(XTBLOOM_CPU_LINALG_RUNTIME "${candidate}")
      set(XTBLOOM_CPU_LINALG_SYMBOL_PREFIX "${candidate_symbol_prefix}")
      break()
    endif()
    message(STATUS
      "xtbloom ignored incomplete CPU linear-algebra runtime: ${candidate}"
    )
  endforeach()
endif()
if(XTBLOOM_CPU_LINALG_RUNTIME)
  message(STATUS "xtbloom CPU eigensolver BLAS/LAPACK runtime: ${XTBLOOM_CPU_LINALG_RUNTIME}")
endif()

# Host-isolated MKL provider shim.
#
# libmkl_rt is an interface-layer dispatcher: loading it and calling
# MKL_Set_Interface_Layer mutates process-global MKL state that an embedding
# application may already own, and MKL_INTERFACE_LAYER can make xtbloom depend on
# the host's MKL lifecycle. When the selected runtime is MKL, build a tiny
# private shim with fixed DT_NEEDED dependencies on libmkl_intel_lp64,
# libmkl_sequential, and libmkl_core. Loading those components directly (never
# libmkl_rt) yields an LP64 + sequential provider. The factory loads the sibling
# shim in a new glibc link-map namespace with RTLD_LOCAL: RTLD_LOCAL by itself
# still permits a globally loaded host libmkl_rt to interpose on dependencies.
# The shim is lazy and never adds a hard DT_NEEDED dependency to libxtbloom.
set(XTBLOOM_CPU_LINALG_SHIM OFF)
set(XTBLOOM_CPU_LINALG_RUNTIME_IS_MKL OFF)
if(XTBLOOM_CPU_LINALG_RUNTIME)
  get_filename_component(xtbloom_linalg_runtime_name
    "${XTBLOOM_CPU_LINALG_RUNTIME}" NAME
  )
  if(xtbloom_linalg_runtime_name MATCHES "mkl_rt")
    set(XTBLOOM_CPU_LINALG_RUNTIME_IS_MKL ON)

    get_filename_component(xtbloom_linalg_runtime_realpath
      "${XTBLOOM_CPU_LINALG_RUNTIME}" REALPATH
    )
    get_filename_component(xtbloom_mkl_component_dir
      "${xtbloom_linalg_runtime_realpath}" DIRECTORY
    )
    get_filename_component(xtbloom_linalg_runtime_realname
      "${xtbloom_linalg_runtime_realpath}" NAME
    )
    get_filename_component(xtbloom_mkl_runtime_suffix
      "${xtbloom_linalg_runtime_realname}" EXT
    )

    # All three components must be the exact SONAME cohort adjacent to the
    # selected runtime. Mixing files across MKLROOT or unrelated installations
    # can bind an ABI-incoherent provider even when every filename exists.
    set(XTBLOOM_HAS_MKL_COMPONENTS ON)
    foreach(component IN ITEMS intel_lp64 sequential core)
      set(component_path
        "${xtbloom_mkl_component_dir}/libmkl_${component}${xtbloom_mkl_runtime_suffix}"
      )
      if(NOT EXISTS "${component_path}" OR IS_DIRECTORY "${component_path}")
        set(XTBLOOM_HAS_MKL_COMPONENTS OFF)
      endif()
      set("XTBLOOM_MKL_${component}_LIB" "${component_path}")
    endforeach()

    if(XTBLOOM_HAS_MKL_COMPONENTS AND XTBLOOM_HAS_DLMOPEN_NAMESPACE)
      xtbloom_add_mkl_pthread_tss_bridge(
        xtbloom_mkl_pthread_tss_bridge xtbloom_mkl_pthread_tss_bridge
      )
      set_target_properties(xtbloom_mkl_pthread_tss_bridge PROPERTIES
        EXPORT_NAME mkl_pthread_tss_bridge
      )
      add_library(xtbloom_mkl_lp64_shim SHARED
        src/runtime/mkl_lp64_shim.cpp
      )
      target_compile_features(xtbloom_mkl_lp64_shim PRIVATE cxx_std_17)
      # Sanitizer runtimes commonly claim pthread key 0 and can be injected as
      # the first DT_NEEDED entry. The bridge must remain first in every build.
      target_compile_options(xtbloom_mkl_lp64_shim PRIVATE -fno-sanitize=all)
      set_target_properties(xtbloom_mkl_lp64_shim PROPERTIES
        EXPORT_NAME mkl_lp64_shim
        OUTPUT_NAME xtbloom_mkl_lp64_shim
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN YES
      )
      get_filename_component(xtbloom_mkl_component_dir
        "${XTBLOOM_MKL_intel_lp64_LIB}" DIRECTORY
      )
      target_link_libraries(xtbloom_mkl_lp64_shim PRIVATE
        # The initialized bridge must precede every provider/runtime DSO in
        # DT_NEEDED order so public and weak internal pthread TSS references
        # bind to it before private libc/libdl constructors can execute.
        xtbloom_mkl_pthread_tss_bridge
        "${XTBLOOM_MKL_intel_lp64_LIB}"
        "${XTBLOOM_MKL_sequential_LIB}"
        "${XTBLOOM_MKL_core_LIB}"
      )
      # The shim itself references none of the MKL symbols directly; its ELF
      # NEEDED records are what make dlopen resolve the whole LP64/sequential
      # component scope together. Force the records even on --as-needed hosts.
      # Emit DT_RPATH deliberately: DT_RUNPATH is searched after LD_LIBRARY_PATH
      # and would allow a same-SONAME component from another MKL installation to
      # replace one member of the configure-time cohort.
      target_link_options(xtbloom_mkl_lp64_shim PRIVATE
        -fno-sanitize=all
        "LINKER:--no-as-needed"
        "LINKER:--disable-new-dtags"
      )
      set_target_properties(xtbloom_mkl_lp64_shim PROPERTIES
        BUILD_RPATH "$ORIGIN;${xtbloom_mkl_component_dir}"
        INSTALL_RPATH "$ORIGIN;${xtbloom_mkl_component_dir}"
        # The runtime resolves only a sibling shim. Keep build-tree tests and
        # installed shared libraries on the same relocation-safe contract.
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
      )
      install(TARGETS
        xtbloom_mkl_pthread_tss_bridge
        xtbloom_mkl_lp64_shim
        EXPORT xtbloomTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      )
      set(XTBLOOM_CPU_LINALG_SHIM ON)
      message(STATUS
        "xtbloom host-isolated MKL LP64 provider shim: enabled"
      )
    else()
      set(mkl_isolation_error
        "XTBLOOM CPU MKL isolation requires dlmopen/dlinfo namespace support "
        "and the exact adjacent libmkl_intel_lp64, libmkl_sequential, and "
        "libmkl_core SONAME cohort"
      )
      if(XTBLOOM_CONFIGURED_CPU_LINALG_LIBRARY)
        message(FATAL_ERROR "${mkl_isolation_error}")
      endif()
      message(STATUS "${mkl_isolation_error}; disabling the auto-discovered runtime")
      set(XTBLOOM_CPU_LINALG_RUNTIME "")
      set(XTBLOOM_CPU_LINALG_SYMBOL_PREFIX "")
      set(XTBLOOM_CPU_LINALG_RUNTIME_IS_MKL OFF)
    endif()
  endif()
endif()

if(XTBLOOM_WHEEL_OPENBLAS_PYODIDE)
  if(NOT XTBLOOM_WHEEL_OPENBLAS_ADAPTER_NAME STREQUAL
      "libxtbloom_pyodide_lapacke.so")
    message(FATAL_ERROR "reviewed Pyodide LAPACKE adapter name differs")
  endif()
  add_library(xtbloom_pyodide_lapacke SHARED
    src/runtime/pyodide_lapacke_lp64_shim.c
  )
  target_compile_definitions(xtbloom_pyodide_lapacke PRIVATE
    "XTBLOOM_PYODIDE_OPENBLAS_FILENAME=\"${XTBLOOM_WHEEL_OPENBLAS_INSTALL_NAME}\""
  )
  # The exported dependency anchor preserves a unique dylink NEEDED edge so
  # pyodide auditwheel can vendor the reviewed provider. Actual dispatch uses
  # dlsym on the exact absolute provider path supplied by the wheel loader.
  target_link_libraries(xtbloom_pyodide_lapacke PRIVATE
    "${XTBLOOM_WHEEL_OPENBLAS_LIBRARY}"
  )
  set_target_properties(xtbloom_pyodide_lapacke PROPERTIES
    OUTPUT_NAME xtbloom_pyodide_lapacke
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    INSTALL_RPATH ""
  )
  install(TARGETS xtbloom_pyodide_lapacke
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  )
endif()

if(XTBLOOM_WHEEL_OPENBLAS_LINUX_SHIM)
  add_library(xtbloom_openblas_lp64_shim SHARED
    src/runtime/openblas_lp64_shim.c
  )
  target_link_libraries(xtbloom_openblas_lp64_shim PRIVATE
    "${XTBLOOM_WHEEL_OPENBLAS_LIBRARY}"
  )
  target_link_options(xtbloom_openblas_lp64_shim PRIVATE
    "LINKER:--no-as-needed"
  )
  set_target_properties(xtbloom_openblas_lp64_shim PROPERTIES
    OUTPUT_NAME xtbloom_openblas_lp64_shim
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    BUILD_RPATH "${XTBLOOM_WHEEL_OPENBLAS_DIRECTORY}"
    # repair-wheel.sh supplies the reviewed directory through LD_LIBRARY_PATH;
    # never record a temporary build-environment path in the unrepaired wheel.
    INSTALL_RPATH ""
  )
  install(TARGETS xtbloom_openblas_lp64_shim
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  )
endif()

if(XTBLOOM_WHEEL_OPENBLAS_DESKTOP)
  string(JSON xtbloom_openblas_file_count LENGTH
    "${xtbloom_openblas_resolve_output}" files)
  math(EXPR xtbloom_openblas_file_last "${xtbloom_openblas_file_count} - 1")

  if(APPLE)
    find_program(XTBLOOM_INSTALL_NAME_TOOL install_name_tool REQUIRED)
    find_program(XTBLOOM_CODESIGN codesign REQUIRED)
    set(XTBLOOM_WHEEL_OPENBLAS_MACOS_OUTPUTS "")
  endif()

  foreach(xtbloom_openblas_file_index RANGE 0 ${xtbloom_openblas_file_last})
    string(JSON xtbloom_openblas_file_path GET
      "${xtbloom_openblas_resolve_output}" files
      ${xtbloom_openblas_file_index} path)
    # JSON preserves Windows native backslashes, but install(FILES) writes its
    # arguments into a generated CMake script where sequences such as ``\U``
    # would be parsed as escapes. Normalize every resolved payload path before
    # it enters build or install rules.
    cmake_path(CONVERT "${xtbloom_openblas_file_path}"
      TO_CMAKE_PATH_LIST xtbloom_openblas_file_path NORMALIZE)
    string(JSON xtbloom_openblas_file_role GET
      "${xtbloom_openblas_resolve_output}" files
      ${xtbloom_openblas_file_index} role)
    string(JSON xtbloom_openblas_install_destination GET
      "${xtbloom_openblas_resolve_output}" files
      ${xtbloom_openblas_file_index} install_destination)
    string(JSON xtbloom_openblas_install_name GET
      "${xtbloom_openblas_resolve_output}" files
      ${xtbloom_openblas_file_index} install_name)

    if(APPLE)
      string(JSON xtbloom_openblas_install_id GET
        "${xtbloom_openblas_resolve_output}" files
        ${xtbloom_openblas_file_index} install_id)
      set(xtbloom_openblas_output
        "${CMAKE_CURRENT_BINARY_DIR}/private-openblas/${xtbloom_openblas_install_name}")

      # Every Mach-O image gets a content-derived xTBloom-private ID and every
      # intra-cohort load command is rewritten to the matching private name.
      # Privateizing only the OpenBLAS image is insufficient: dyld may reuse a
      # previously loaded libgfortran/libquadmath image with the same LC_ID.
      add_custom_command(
        OUTPUT "${xtbloom_openblas_output}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory
          "${CMAKE_CURRENT_BINARY_DIR}/private-openblas"
        COMMAND "${CMAKE_COMMAND}" -E copy
          "${xtbloom_openblas_file_path}"
          "${xtbloom_openblas_output}"
        COMMAND "${XTBLOOM_INSTALL_NAME_TOOL}" -id
          "${xtbloom_openblas_install_id}"
          "${xtbloom_openblas_output}"
        DEPENDS "${xtbloom_openblas_file_path}"
        VERBATIM
        COMMENT "Preparing private scipy-openblas32 image ${xtbloom_openblas_install_name}"
      )

      string(JSON xtbloom_openblas_rewrite_count LENGTH
        "${xtbloom_openblas_resolve_output}" files
        ${xtbloom_openblas_file_index} load_rewrites)
      if(xtbloom_openblas_rewrite_count GREATER 0)
        math(EXPR xtbloom_openblas_rewrite_last
          "${xtbloom_openblas_rewrite_count} - 1")
        foreach(xtbloom_openblas_rewrite_index RANGE 0
            ${xtbloom_openblas_rewrite_last})
          string(JSON xtbloom_openblas_rewrite_from GET
            "${xtbloom_openblas_resolve_output}" files
            ${xtbloom_openblas_file_index} load_rewrites
            ${xtbloom_openblas_rewrite_index} from)
          string(JSON xtbloom_openblas_rewrite_to GET
            "${xtbloom_openblas_resolve_output}" files
            ${xtbloom_openblas_file_index} load_rewrites
            ${xtbloom_openblas_rewrite_index} to)
          add_custom_command(
            OUTPUT "${xtbloom_openblas_output}"
            APPEND
            COMMAND "${XTBLOOM_INSTALL_NAME_TOOL}" -change
              "${xtbloom_openblas_rewrite_from}"
              "${xtbloom_openblas_rewrite_to}"
              "${xtbloom_openblas_output}"
          )
        endforeach()
      endif()
      add_custom_command(
        OUTPUT "${xtbloom_openblas_output}"
        APPEND
        COMMAND "${XTBLOOM_CODESIGN}" --force --sign -
          "${xtbloom_openblas_output}"
      )
      list(APPEND XTBLOOM_WHEEL_OPENBLAS_MACOS_OUTPUTS
        "${xtbloom_openblas_output}")
      install(FILES "${xtbloom_openblas_output}"
        DESTINATION "${xtbloom_openblas_install_destination}"
        RENAME "${xtbloom_openblas_install_name}"
      )
    else()
      # Windows provider DLLs have no ELF/Mach-O install name and can be safely
      # content-renamed while copying.
      install(FILES "${xtbloom_openblas_file_path}"
        DESTINATION "${xtbloom_openblas_install_destination}"
        RENAME "${xtbloom_openblas_install_name}"
      )
    endif()
  endforeach()
  if(APPLE)
    add_custom_target(xtbloom_wheel_openblas_provider ALL
      DEPENDS ${XTBLOOM_WHEEL_OPENBLAS_MACOS_OUTPUTS}
    )
  endif()
endif()
