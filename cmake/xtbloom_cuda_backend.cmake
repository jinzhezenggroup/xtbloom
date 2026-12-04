# CUDA dynamic loader (implib/stubgen) generation and xtbloom_cuda_backend OBJECT target.
# Included from the root CMakeLists.txt when XTBLOOM_HAS_CUDA is ON.

  # implib's hand-written trampolines are GNU ELF assembly for Linux.  Keep the
  # accepted architecture aliases explicit so an unsupported wheel cannot
  # configure successfully and then fail at load time.
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "the CUDA dlopen backend currently requires Linux ELF")
  endif()
  string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _xtbloom_cuda_processor)
  if(_xtbloom_cuda_processor MATCHES "^(x86_64|amd64)$")
    set(XTBLOOM_CUDA_IMPLIB_TARGET x86_64)
  elseif(_xtbloom_cuda_processor MATCHES "^(aarch64|arm64)$")
    set(XTBLOOM_CUDA_IMPLIB_TARGET aarch64)
  else()
    message(FATAL_ERROR
      "the CUDA dlopen backend supports only Linux x86_64 and aarch64, not "
      "'${CMAKE_SYSTEM_PROCESSOR}'")
  endif()

  # The generated shims contain all CUDA-facing host definitions needed by the
  # backend. Neither the host nor device link may silently reintroduce a static
  # CUDA runtime.
  set(CMAKE_CUDA_RUNTIME_LIBRARY None)
  enable_language(C ASM)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)

  set(XTBLOOM_CUDA_IMPLIB_GEN
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/3rdparty/implib/implib-gen.py")
  set(XTBLOOM_CUDA_STUBLIB_GEN
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/implib_stubgen.py")
  set(XTBLOOM_CUDA_IMPLIB_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/cuda_implib")
  file(MAKE_DIRECTORY "${XTBLOOM_CUDA_IMPLIB_DIR}")

  # Curate the object-level names actually referenced by xtbloom.  CUDA headers
  # normalize several source API names to versioned ELF aliases; listing those
  # aliases here keeps -z defs useful and prevents a full-library catch-all from
  # masking a new dependency or an ABI-unsafe fallback category.
  set(XTBLOOM_CUDART_SYMBOLS
    __cudaInitModule
    __cudaPopCallConfiguration
    __cudaPushCallConfiguration
    __cudaRegisterFatBinary
    __cudaRegisterFatBinaryEnd
    __cudaRegisterFunction
    __cudaRegisterVar
    __cudaUnregisterFatBinary
    cudaDeviceGetAttribute
    cudaDeviceSynchronize
    cudaEventCreate
    cudaEventCreateWithFlags
    cudaEventDestroy
    cudaEventElapsedTime
    cudaEventQuery
    cudaEventRecord
    cudaEventSynchronize
    cudaFree
    cudaFreeHost
    cudaGetDevice
    cudaGetDeviceCount
    cudaGetErrorName
    cudaGetErrorString
    cudaGetLastError
    cudaGraphAddNode
    cudaGraphChildGraphNodeGetGraph
    cudaGraphConditionalHandleCreate
    cudaGraphCreate
    cudaGraphDestroy
    cudaGraphExecDestroy
    cudaGraphGetNodes
    cudaGraphInstantiate
    cudaGraphKernelNodeGetParams
    cudaGraphLaunch
    cudaGraphMemcpyNodeGetParams
    cudaGraphNodeGetType
    cudaGraphUpload
    cudaHostGetFlags
    cudaHostRegister
    cudaHostUnregister
    cudaLaunchHostFunc
    cudaLaunchKernel
    cudaMalloc
    cudaMallocHost
    cudaMallocManaged
    cudaMemcpy
    cudaMemcpyAsync
    cudaMemcpyFromSymbol
    cudaMemcpyToSymbol
    cudaMemset
    cudaMemsetAsync
    cudaPeekAtLastError
    cudaPointerGetAttributes
    cudaRuntimeGetVersion
    cudaSetDevice
    cudaStreamBeginCapture
    cudaStreamBeginCaptureToGraph
    cudaStreamCreate
    cudaStreamCreateWithFlags
    cudaStreamDestroy
    cudaStreamEndCapture
    cudaStreamGetCaptureInfo_v2
    cudaStreamGetDevice
    cudaStreamIsCapturing
    cudaStreamQuery
    cudaStreamSynchronize
    cudaStreamUpdateCaptureDependencies
    cudaStreamWaitEvent
  )
  set(XTBLOOM_CUBLAS_SYMBOLS
    cublasCreate_v2
    cublasDestroy_v2
    cublasDtrsmBatched
    cublasGetMathMode
    cublasGetPointerMode_v2
    cublasGetStream_v2
    cublasGetVersion_v2
    cublasSetMathMode
    cublasSetPointerMode_v2
    cublasSetStream_v2
    cublasSetWorkspace_v2
  )
  set(XTBLOOM_CUSOLVER_SYMBOLS
    cusolverDnCreate
    cusolverDnCreateParams
    cusolverDnCreateSyevjInfo
    cusolverDnDestroy
    cusolverDnDestroyParams
    cusolverDnDestroySyevjInfo
    cusolverDnDormtr
    cusolverDnDormtr_bufferSize
    cusolverDnDpotrfBatched
    cusolverDnDsytrd
    cusolverDnDsytrd_bufferSize
    cusolverDnDsyevjBatched
    cusolverDnDsyevjBatched_bufferSize
    cusolverDnGetStream
    cusolverDnSetStream
    cusolverDnXsyevjSetMaxSweeps
    cusolverDnXsyevjSetSortEig
    cusolverDnXsyevjSetTolerance
    cusolverDnXsyevBatched
    cusolverDnXsyevBatched_bufferSize
    cusolverGetProperty
  )
  set(XTBLOOM_CUDA_DRIVER_SYMBOLS
    cuGetErrorString
    cuMemGetAddressRange_v2
  )

  function(xtbloom_write_implib_symbol_file output_path)
    file(WRITE "${output_path}" "")
    foreach(_xtbloom_symbol IN LISTS ARGN)
      file(APPEND "${output_path}" "${_xtbloom_symbol}\n")
    endforeach()
  endfunction()

  function(xtbloom_read_elf_soname library_path output_variable)
    execute_process(
      COMMAND "${XTBLOOM_READELF}" -dW "${library_path}"
      RESULT_VARIABLE _xtbloom_readelf_status
      OUTPUT_VARIABLE _xtbloom_readelf_output
      ERROR_VARIABLE _xtbloom_readelf_error)
    if(NOT _xtbloom_readelf_status EQUAL 0)
      message(FATAL_ERROR
        "failed to read CUDA library SONAME from '${library_path}': "
        "${_xtbloom_readelf_error}")
    endif()
    string(REGEX MATCH "\\(SONAME\\)[^[]*\\[([^]]+)\\]"
      _xtbloom_soname_match "${_xtbloom_readelf_output}")
    if(NOT _xtbloom_soname_match)
      message(FATAL_ERROR "CUDA library '${library_path}' has no ELF SONAME")
    endif()
    set(${output_variable} "${CMAKE_MATCH_1}" PARENT_SCOPE)
  endfunction()

  # The CUDA provider shared libraries are dlopen'd lazily at runtime and are
  # never linked. When the build environment ships them (the usual toolkit
  # layout), the vendored implib scanner derives each shim and SONAME from the
  # real ELF so the artifacts adapt to the exact toolchain version. When they
  # are absent, xtbloom generates byte-identical shims from the curated symbol
  # lists with pinned SONAMEs (overridable cache variables), so configuring
  # and building the CUDA backend requires no provider shared libraries;
  # nvcc's compiler-support files and the cudart headers still come from the
  # CUDA compiler installation.
  # The runtime cohort preflight in cuda_dlopen.c enforces the deployed names
  # and symbol set either way.
  xtbloom_cuda_default_provider_sonames(
    "${XTBLOOM_CUDA_TOOLKIT_MAJOR}"
    _xtbloom_cuda_default_cudart_soname
    _xtbloom_cuda_default_cublas_soname
    _xtbloom_cuda_default_cusolver_soname
    _xtbloom_cuda_default_driver_soname)
  xtbloom_cache_cuda_provider_soname(
    XTBLOOM_CUDA_CUDART_SONAME "${_xtbloom_cuda_default_cudart_soname}"
    "dlopen'd CUDA runtime SONAME used when the build toolkit ships no CUDA libraries")
  xtbloom_cache_cuda_provider_soname(
    XTBLOOM_CUDA_CUBLAS_SONAME "${_xtbloom_cuda_default_cublas_soname}"
    "dlopen'd cuBLAS SONAME used when the build toolkit ships no CUDA libraries")
  xtbloom_cache_cuda_provider_soname(
    XTBLOOM_CUDA_CUSOLVER_SONAME "${_xtbloom_cuda_default_cusolver_soname}"
    "dlopen'd cuSOLVER SONAME used when the build toolkit ships no CUDA libraries")
  xtbloom_cache_cuda_provider_soname(
    XTBLOOM_CUDA_DRIVER_SONAME "${_xtbloom_cuda_default_driver_soname}"
    "dlopen'd CUDA driver SONAME used when the build toolkit ships no CUDA libraries")
  set(_xtbloom_cuda_providers_present ON)
  foreach(_xtbloom_cuda_target IN ITEMS CUDA::cudart CUDA::cublas CUDA::cusolver)
    if(NOT TARGET ${_xtbloom_cuda_target})
      set(_xtbloom_cuda_providers_present OFF)
    endif()
  endforeach()
  if(NOT CUDA_cuda_driver_LIBRARY)
    set(_xtbloom_cuda_providers_present OFF)
  endif()
  if(_xtbloom_cuda_providers_present)
    message(STATUS
      "xtbloom CUDA provider shims: scanning the complete toolkit library cohort")
  else()
    foreach(_xtbloom_cuda_required_soname_var IN ITEMS
        XTBLOOM_CUDA_CUDART_SONAME
        XTBLOOM_CUDA_CUBLAS_SONAME
        XTBLOOM_CUDA_CUSOLVER_SONAME)
      if("${${_xtbloom_cuda_required_soname_var}}" STREQUAL "")
        message(FATAL_ERROR
          "CUDA ${XTBLOOM_CUDA_TOOLKIT_VERSION} has no curated fallback provider "
          "SONAME mapping; set XTBLOOM_CUDA_CUDART_SONAME, "
          "XTBLOOM_CUDA_CUBLAS_SONAME, and XTBLOOM_CUDA_CUSOLVER_SONAME explicitly")
      endif()
    endforeach()
    message(STATUS
      "xtbloom CUDA provider shims: curated symbols with toolkit-major SONAMEs")
  endif()

  set(_xtbloom_cuda_implib_bases
    libcudart.so libcublas.so libcusolver.so libcuda.so)
  set(_xtbloom_cuda_implib_soname_vars
    XTBLOOM_CUDA_CUDART_SONAME
    XTBLOOM_CUDA_CUBLAS_SONAME
    XTBLOOM_CUDA_CUSOLVER_SONAME
    XTBLOOM_CUDA_DRIVER_SONAME)
  set(_xtbloom_cuda_symbol_sets
    XTBLOOM_CUDART_SYMBOLS
    XTBLOOM_CUBLAS_SYMBOLS
    XTBLOOM_CUSOLVER_SYMBOLS
    XTBLOOM_CUDA_DRIVER_SYMBOLS)

  set(_xtbloom_cuda_implib_inputs "")
  if(_xtbloom_cuda_providers_present)
    find_program(XTBLOOM_READELF NAMES readelf REQUIRED)
    foreach(_xtbloom_cuda_target IN ITEMS CUDA::cudart CUDA::cublas CUDA::cusolver)
      get_target_property(_xtbloom_cuda_location
        "${_xtbloom_cuda_target}" IMPORTED_LOCATION)
      if(NOT _xtbloom_cuda_location)
        message(FATAL_ERROR
          "cannot locate ${_xtbloom_cuda_target} for dlopen shim generation")
      endif()
      list(APPEND _xtbloom_cuda_implib_inputs "${_xtbloom_cuda_location}")
    endforeach()
    list(APPEND _xtbloom_cuda_implib_inputs "${CUDA_cuda_driver_LIBRARY}")
  endif()

  set(XTBLOOM_CUDA_DYNLOADER_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/cuda_dlopen.c")
  set(_xtbloom_cuda_sonames "")
  set(_xtbloom_cuda_index 0)
  foreach(_xtbloom_cuda_base _xtbloom_cuda_soname_var _xtbloom_cuda_symbol_set
      IN ZIP_LISTS
        _xtbloom_cuda_implib_bases
        _xtbloom_cuda_implib_soname_vars
        _xtbloom_cuda_symbol_sets)
    set(_xtbloom_cuda_symbol_file
      "${XTBLOOM_CUDA_IMPLIB_DIR}/${_xtbloom_cuda_base}.symbols")
    xtbloom_write_implib_symbol_file(
      "${_xtbloom_cuda_symbol_file}" ${${_xtbloom_cuda_symbol_set}})
    if(_xtbloom_cuda_providers_present)
      list(GET _xtbloom_cuda_implib_inputs ${_xtbloom_cuda_index} _xtbloom_cuda_input)
      get_filename_component(_xtbloom_cuda_input_base "${_xtbloom_cuda_input}" NAME)
      if(NOT _xtbloom_cuda_input_base STREQUAL _xtbloom_cuda_base)
        message(FATAL_ERROR
          "expected ${_xtbloom_cuda_base} from FindCUDAToolkit, got "
          "'${_xtbloom_cuda_input_base}'")
      endif()
      if(_xtbloom_cuda_base STREQUAL "libcuda.so")
        # The driver library may live outside the toolkit tree; its pinned
        # default applies and the runtime preflight still verifies the name.
        set(_xtbloom_cuda_soname "${XTBLOOM_CUDA_DRIVER_SONAME}")
      else()
        xtbloom_read_elf_soname("${_xtbloom_cuda_input}" _xtbloom_cuda_soname)
      endif()
      execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${XTBLOOM_CUDA_IMPLIB_GEN}"
                "${_xtbloom_cuda_input}"
                --target "${XTBLOOM_CUDA_IMPLIB_TARGET}"
                --no-dlopen
                --lazy-load
                --library-load-name "${_xtbloom_cuda_soname}"
                --dlsym-callback xtbloom_cuda_dlsym
                --symbol-list "${_xtbloom_cuda_symbol_file}"
                --outdir "${XTBLOOM_CUDA_IMPLIB_DIR}"
        RESULT_VARIABLE _xtbloom_cuda_implib_result
        OUTPUT_VARIABLE _xtbloom_cuda_implib_output
        ERROR_VARIABLE _xtbloom_cuda_implib_error
        COMMAND_ERROR_IS_FATAL ANY)
    else()
      set(_xtbloom_cuda_soname "${${_xtbloom_cuda_soname_var}}")
      execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${XTBLOOM_CUDA_STUBLIB_GEN}"
                --base-name "${_xtbloom_cuda_base}"
                --symbol-list "${_xtbloom_cuda_symbol_file}"
                --load-name "${_xtbloom_cuda_soname}"
                --target "${XTBLOOM_CUDA_IMPLIB_TARGET}"
                --implib-root "${CMAKE_CURRENT_SOURCE_DIR}/cmake/3rdparty/implib"
                --outdir "${XTBLOOM_CUDA_IMPLIB_DIR}"
        RESULT_VARIABLE _xtbloom_cuda_stublib_result
        OUTPUT_VARIABLE _xtbloom_cuda_stublib_output
        ERROR_VARIABLE _xtbloom_cuda_stublib_error
        COMMAND_ERROR_IS_FATAL ANY)
    endif()
    list(APPEND _xtbloom_cuda_sonames "${_xtbloom_cuda_soname}")
    list(APPEND XTBLOOM_CUDA_DYNLOADER_SOURCES
      "${XTBLOOM_CUDA_IMPLIB_DIR}/${_xtbloom_cuda_base}.tramp.S"
      "${XTBLOOM_CUDA_IMPLIB_DIR}/${_xtbloom_cuda_base}.init.c")
    math(EXPR _xtbloom_cuda_index "${_xtbloom_cuda_index} + 1")
  endforeach()
  list(GET _xtbloom_cuda_sonames 0 XTBLOOM_CUDART_SONAME)
  list(GET _xtbloom_cuda_sonames 1 XTBLOOM_CUBLAS_SONAME)
  list(GET _xtbloom_cuda_sonames 2 XTBLOOM_CUSOLVER_SONAME)
  list(GET _xtbloom_cuda_sonames 3 XTBLOOM_CUDA_DRIVER_SONAME)

  # Runtime bootstrap consumes the same configure-time list used to generate
  # the trampolines, so cohort preflight cannot drift from the link closure.
  set(XTBLOOM_CUDA_DLOPEN_SYMBOLS_HEADER
    "${XTBLOOM_CUDA_IMPLIB_DIR}/cuda_dlopen_symbols.h")
  file(WRITE "${XTBLOOM_CUDA_DLOPEN_SYMBOLS_HEADER}"
    "/* Generated by CMake; do not edit. */\n#pragma once\n")
  foreach(_xtbloom_cuda_name IN ITEMS CUDART CUBLAS CUSOLVER CUDA_DRIVER)
    string(TOLOWER "${_xtbloom_cuda_name}" _xtbloom_cuda_name_lower)
    file(APPEND "${XTBLOOM_CUDA_DLOPEN_SYMBOLS_HEADER}"
      "static const char* const xtbloom_${_xtbloom_cuda_name_lower}_required_symbols[] = {\n")
    foreach(_xtbloom_symbol IN LISTS XTBLOOM_${_xtbloom_cuda_name}_SYMBOLS)
      file(APPEND "${XTBLOOM_CUDA_DLOPEN_SYMBOLS_HEADER}"
        "    \"${_xtbloom_symbol}\",\n")
    endforeach()
    file(APPEND "${XTBLOOM_CUDA_DLOPEN_SYMBOLS_HEADER}"
      "    (const char*)0,\n};\n")
  endforeach()

  add_library(xtbloom_cuda_backend OBJECT
    ${XTBLOOM_CUDA_DYNLOADER_SOURCES}
    src/backends/cuda/external_energy_device_evaluator.cu
    src/backends/cuda/cuda_runtime.cu
    src/runtime/cuda_descriptor_validation.cu
    src/runtime/gfn2_cuda_topology_staging.cu
    src/runtime/gfn2_cuda_host_plans.cu
    src/runtime/gfn2_cuda_execution.cu
    src/runtime/result_owner_cuda.cu
    src/backends/cuda/gfn1_d3_parameters.cu
    src/backends/cuda/gfn1_classical_corrections.cu
    src/backends/cuda/gfn2_aes2.cu
    src/backends/cuda/gfn2_classical_force.cu
    src/backends/cuda/gfn2_d4.cu
    src/backends/cuda/gfn2_density.cu
    src/backends/cuda/gfn2_electric_field.cu
    src/backends/cuda/gfn2_electronic_gradient.cu
    src/backends/cuda/gfn2_energy_force_execution.cu
    src/backends/cuda/gfn2_eigensolver.cu
    src/backends/cuda/gfn2_es2.cu
    src/backends/cuda/gfn2_es3.cu
    src/backends/cuda/gfn2_external_point_charges.cu
    src/backends/cuda/gfn2_force_composition.cu
    src/backends/cuda/gfn2_geometry.cu
    src/backends/cuda/gfn2_preprocessing.cu
    src/backends/cuda/gfn2_public_result_bridge.cu
    src/backends/cuda/gfn2_h0_force.cu
    src/backends/cuda/gfn2_hamiltonian.cu
    src/backends/cuda/gfn2_hamiltonian_force.cu
    src/backends/cuda/gfn2_inference_publication.cu
    src/backends/cuda/gfn2_integrals.cu
    src/backends/cuda/gfn2_mulliken.cu
    src/backends/cuda/gfn2_native_periodic_d4.cu
    src/backends/cuda/gfn2_native_periodic_ewald.cu
    src/backends/cuda/gfn2_native_periodic_multipole.cu
    src/backends/cuda/gfn2_native_periodic_short_range.cu
    src/backends/cuda/gfn2_occupations.cu
    src/backends/cuda/gfn2_pairlist.cu
    src/backends/cuda/gfn2_parameters.cu
    src/backends/cuda/gfn2_plan_schema.cu
    src/backends/cuda/gfn2_periodic_embedding.cu
    src/backends/cuda/periodic_topology.cu
    src/backends/cuda/gfn2_post_scc_potential.cu
    src/backends/cuda/gfn2_repulsion.cu
    src/backends/cuda/gfn2_scc.cu
    src/backends/cuda/gfn2_scc_bridge.cu
    src/backends/cuda/gfn2_scc_classical_energy.cu
    src/backends/cuda/gfn2_scc_energy.cu
    src/backends/cuda/gfn2_scc_free_energy.cu
    src/backends/cuda/gfn2_scc_iteration.cu
    src/backends/cuda/gfn2_scc_loop.cu
    src/backends/cuda/gfn2_scc_iteration_arena.cu
    src/backends/cuda/gfn2_scc_iteration_control.cu
    src/backends/cuda/gfn2_scc_iteration_initialize.cu
    src/backends/cuda/gfn2_scc_iteration_reports.cu
    src/backends/cuda/gfn2_scc_mixer.cu
    src/backends/cuda/gfn2_scc_potential.cu
    src/backends/cuda/gfn2_scc_publication.cu
    src/backends/cuda/gfn2_scc_setup_eigensolver.cu
    src/backends/cuda/gfn2_scc_setup_inputs.cu
    src/backends/cuda/gfn2_scc_setup_topology.cu
    src/backends/cuda/gfn2_spin.cu
    src/backends/cuda/gfn2_terminal_classical_energy.cu
    src/backends/cuda/gfn2_total_energy.cu
  )
  target_include_directories(xtbloom_cuda_backend PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${XTBLOOM_CUDA_TOOLKIT_INCLUDE_DIRS}
  )
  target_include_directories(xtbloom_cuda_backend PRIVATE
    ${XTBLOOM_CUDA_IMPLIB_DIR}
  )
  # The startup bootstrap uses pthread_once and a diagnostic mutex. Preserve
  # that dependency for every executable that consumes the backend objects,
  # not just for the final xtbloom library target.
  target_link_libraries(xtbloom_cuda_backend PUBLIC
    Threads::Threads
    # CUDA host planning reuses the canonical CPU GFN1 plan builders. Expose
    # their object closure to white-box CUDA executables, which link the
    # backend objects directly rather than resolving hidden symbols through
    # libxtbloom.
    xtbloom_gfn1_cpu
    # Native XYZ periodic GFN2 currently uses the CPU periodic evaluator as a
    # correctness bridge. The private archive supplies its hidden executor
    # symbols to white-box CUDA binaries that consume this object target.
    xtbloom_gfn2_cpu_runtime
  )
  # The CUDA runtime/math/driver shared libraries are deliberately NOT linked.
  # The priority-101 bootstrap pre-resolves the complete shim cohort before
  # ordinary NVCC registration constructors run.
  target_compile_definitions(xtbloom_cuda_backend PRIVATE
    XTBLOOM_HAS_CUDA=1
    XTBLOOM_CUDART_SONAME="${XTBLOOM_CUDART_SONAME}"
    XTBLOOM_CUBLAS_SONAME="${XTBLOOM_CUBLAS_SONAME}"
    XTBLOOM_CUSOLVER_SONAME="${XTBLOOM_CUSOLVER_SONAME}"
    XTBLOOM_CUDA_DRIVER_SONAME="${XTBLOOM_CUDA_DRIVER_SONAME}"
  )
  if(XTBLOOM_BUILD_TESTS)
    # White-box CUDA kernels exercise otherwise unreachable transactional
    # failure and overflow boundaries without shipping test entry points in
    # release builds.
    target_compile_definitions(xtbloom_cuda_backend PRIVATE XTBLOOM_CUDA_TEST_HOOKS=1)
  endif()
  if(XTBLOOM_CUDA_SCC_DIAGNOSTICS)
    target_sources(xtbloom_cuda_backend PRIVATE src/backends/cuda/gfn2_scc_diagnostics.cu)
    target_compile_definitions(xtbloom_cuda_backend PRIVATE XTBLOOM_CUDA_SCC_DIAGNOSTICS=1)
  endif()
  if(XTBLOOM_CUDA_SCC_BENCHMARK_OVERRIDES)
    target_compile_definitions(xtbloom_cuda_backend PRIVATE XTBLOOM_CUDA_SCC_BENCHMARK_OVERRIDES=1)
  endif()
  set_target_properties(xtbloom_cuda_backend PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
    CUDA_VISIBILITY_PRESET hidden
    CUDA_RUNTIME_LIBRARY None
    C_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE ON
    VISIBILITY_INLINES_HIDDEN YES
  )
  # The committed sparse pair-list CN consumer (gfn2_pairlist.cu) recomputes
  # coordination pair values from live positions while the dense reference
  # (gfn2_geometry.cu) reads the geometry cache.  The sparse candidate is
  # parity-gated bit-for-bit against dense, which only holds when both files
  # compile the pair evaluation with the same FMA contraction; otherwise every
  # >40-atom CUDA force call is rejected by the gate with 1-ulp differences.
  # Pin both translation units to -fmad=false so the two paths agree exactly.
  set_source_files_properties(
    src/backends/cuda/gfn2_pairlist.cu
    src/backends/cuda/gfn2_geometry.cu
    PROPERTIES COMPILE_OPTIONS "-fmad=false"
  )
