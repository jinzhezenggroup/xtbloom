# Native C/C++/CUDA unit tests, ABI checks, conformance suites, and isolated smoke tests.
# Included from the root CMakeLists.txt when XTBLOOM_BUILD_TESTS is ON.

# Register a C++17 test executable and optional CTest entry.
function(xtbloom_add_cxx_test target_name)
  cmake_parse_arguments(
    ARG
    "LINALG_RUNTIME"
    "TEST_NAME"
    "SOURCES;LIBRARIES;INCLUDES;DEFINITIONS;TEST_ARGS"
    ${ARGN}
  )
  if(NOT ARG_SOURCES)
    message(FATAL_ERROR "xtbloom_add_cxx_test(${target_name}) requires SOURCES")
  endif()
  add_executable(${target_name} ${ARG_SOURCES})
  if(ARG_LIBRARIES)
    target_link_libraries(${target_name} PRIVATE ${ARG_LIBRARIES})
  endif()
  if(ARG_INCLUDES)
    target_include_directories(${target_name} PRIVATE ${ARG_INCLUDES})
  endif()
  if(ARG_DEFINITIONS)
    target_compile_definitions(${target_name} PRIVATE ${ARG_DEFINITIONS})
  endif()
  target_compile_features(${target_name} PRIVATE cxx_std_17)
  if(ARG_TEST_NAME)
    add_test(NAME ${ARG_TEST_NAME} COMMAND ${target_name} ${ARG_TEST_ARGS})
    if(ARG_LINALG_RUNTIME AND XTBLOOM_CPU_LINALG_RUNTIME)
      xtbloom_configure_linalg_runtime_test(${target_name} ${ARG_TEST_NAME})
    endif()
  endif()
endfunction()

# Register a CUDA17 test executable and optional CTest entry.
function(xtbloom_add_cuda_test target_name)
  cmake_parse_arguments(
    ARG
    "NO_SEPARABLE_COMPILATION;NO_HAS_CUDA_DEF;NO_DEFAULT_INCLUDES"
    "TEST_NAME;BUILD_RPATH"
    "SOURCES;LIBRARIES;INCLUDES;DEFINITIONS;TEST_ARGS"
    ${ARGN}
  )
  if(NOT ARG_SOURCES)
    message(FATAL_ERROR "xtbloom_add_cuda_test(${target_name}) requires SOURCES")
  endif()
  add_executable(${target_name} ${ARG_SOURCES})
  if(ARG_LIBRARIES)
    target_link_libraries(${target_name} PRIVATE ${ARG_LIBRARIES})
  endif()
  if(ARG_INCLUDES)
    target_include_directories(${target_name} PRIVATE ${ARG_INCLUDES})
  elseif(NOT ARG_NO_DEFAULT_INCLUDES)
    target_include_directories(${target_name} PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
  endif()
  if(NOT ARG_NO_HAS_CUDA_DEF)
    target_compile_definitions(${target_name} PRIVATE XTBLOOM_HAS_CUDA=1)
  endif()
  if(ARG_DEFINITIONS)
    target_compile_definitions(${target_name} PRIVATE ${ARG_DEFINITIONS})
  endif()
  set_target_properties(${target_name} PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
  )
  if(NOT ARG_NO_SEPARABLE_COMPILATION)
    set_target_properties(${target_name} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  endif()
  if(ARG_BUILD_RPATH)
    set_target_properties(${target_name} PROPERTIES BUILD_RPATH "${ARG_BUILD_RPATH}")
  endif()
  if(ARG_TEST_NAME)
    add_test(NAME ${ARG_TEST_NAME} COMMAND ${target_name} ${ARG_TEST_ARGS})
  endif()
endfunction()

# Register a Python conformance/invariants CTest entry with LP64 runtime environment.
function(xtbloom_add_conformance_python_test test_name)
  cmake_parse_arguments(
    ARG
    "SKIP_UNAVAILABLE"
    ""
    "LABELS;ARGS"
    ${ARGN}
  )
  add_test(
    NAME ${test_name}
    COMMAND ${Python3_EXECUTABLE} ${ARG_ARGS}
  )
  set_tests_properties(${test_name} PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    ENVIRONMENT "MKL_INTERFACE_LAYER=LP64;MKL_THREADING_LAYER=SEQUENTIAL"
    ENVIRONMENT_MODIFICATION
      "${XTBLOOM_RUNTIME_LIBRARY_PATH_VARIABLE}=path_list_prepend:${XTBLOOM_CPU_LINALG_DIRECTORY}"
  )
  if(ARG_LABELS)
    set_tests_properties(${test_name} PROPERTIES LABELS "${ARG_LABELS}")
  endif()
  if(ARG_SKIP_UNAVAILABLE)
    set_tests_properties(${test_name} PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endfunction()

  enable_testing()
  find_package(Threads REQUIRED)
  find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
     XTBLOOM_HAS_DLMOPEN_NAMESPACE AND
     XTBLOOM_MKL_TSS_BRIDGE_COMPILER_SUPPORTED)
    # This provider-independent fixture preserves the glibc <=2.33 bootstrap
    # shape even when CI selects OpenBLAS instead of MKL: bridge first, then
    # private libdl/libpthread, followed by a private dlsym call.
    if(TARGET xtbloom_mkl_pthread_tss_bridge)
      set(xtbloom_mkl_tss_test_bridge xtbloom_mkl_pthread_tss_bridge)
    else()
      set(xtbloom_mkl_tss_test_bridge xtbloom_mkl_pthread_tss_bridge_test)
      xtbloom_add_mkl_pthread_tss_bridge(
        ${xtbloom_mkl_tss_test_bridge} xtbloom_mkl_pthread_tss_bridge_test
      )
    endif()

    add_library(xtbloom_mkl_tss_bootstrap_fixture SHARED
      tests/mkl_tss_bootstrap_fixture.c
    )
    target_compile_features(xtbloom_mkl_tss_bootstrap_fixture PRIVATE c_std_11)
    target_compile_options(xtbloom_mkl_tss_bootstrap_fixture PRIVATE -fno-sanitize=all)
    target_link_options(xtbloom_mkl_tss_bootstrap_fixture PRIVATE
      -fno-sanitize=all
      "LINKER:--no-as-needed"
      "LINKER:--disable-new-dtags"
      "LINKER:-z,defs"
    )
    target_link_libraries(xtbloom_mkl_tss_bootstrap_fixture PRIVATE
      ${xtbloom_mkl_tss_test_bridge}
      "-l:libdl.so.2"
      "-l:libpthread.so.0"
    )
    set_target_properties(xtbloom_mkl_tss_bootstrap_fixture PROPERTIES
      OUTPUT_NAME xtbloom_mkl_tss_bootstrap_fixture
      C_VISIBILITY_PRESET hidden
      BUILD_RPATH "$ORIGIN"
      BUILD_RPATH_USE_ORIGIN TRUE
    )

    add_executable(xtbloom_mkl_tss_bootstrap_test
      tests/mkl_tss_bootstrap_test.c
    )
    target_compile_features(xtbloom_mkl_tss_bootstrap_test PRIVATE c_std_11)
    # ASan and similar runtimes allocate TSS before main. Keep the launcher
    # uninstrumented so its hostile sentinel deterministically owns key 0.
    target_compile_options(xtbloom_mkl_tss_bootstrap_test PRIVATE -fno-sanitize=all)
    target_link_options(xtbloom_mkl_tss_bootstrap_test PRIVATE -fno-sanitize=all)
    target_include_directories(xtbloom_mkl_tss_bootstrap_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(xtbloom_mkl_tss_bootstrap_test PRIVATE
      Threads::Threads
      ${CMAKE_DL_LIBS}
    )
    add_test(
      NAME xtbloom.cpu.mkl_tss_bootstrap
      COMMAND xtbloom_mkl_tss_bootstrap_test
        $<TARGET_FILE:${xtbloom_mkl_tss_test_bridge}>
        $<TARGET_FILE:xtbloom_mkl_tss_bootstrap_fixture>
    )
    find_program(XTBLOOM_MKL_TSS_READELF NAMES readelf llvm-readelf REQUIRED)
    add_test(
      NAME xtbloom.cpu.mkl_tss_bridge_elf
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_mkl_tss_bridge.py
        --readelf ${XTBLOOM_MKL_TSS_READELF}
        --nm ${CMAKE_NM}
        --bridge $<TARGET_FILE:${xtbloom_mkl_tss_test_bridge}>
        --fixture $<TARGET_FILE:xtbloom_mkl_tss_bootstrap_fixture>
    )
    if(TARGET xtbloom_mkl_pthread_tss_bridge)
      add_test(
        NAME xtbloom.cpu.mkl_tss_provider_elf
        COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_mkl_tss_bridge.py
          --readelf ${XTBLOOM_MKL_TSS_READELF}
          --nm ${CMAKE_NM}
          --bridge $<TARGET_FILE:xtbloom_mkl_pthread_tss_bridge>
          --provider $<TARGET_FILE:xtbloom_mkl_lp64_shim>
      )
    endif()
  endif()

  add_test(
    NAME xtbloom.benchmarks.self_test
    COMMAND ${Python3_EXECUTABLE} -m unittest -v
      benchmarks.test_run benchmarks.test_natoms_scaling benchmarks.test_ao_grouping
      benchmarks.test_auto_grouping
      benchmarks.test_convergence_grouping benchmarks.test_convergence_runner
      benchmarks.test_frozen_inputs
      benchmarks.test_build_receipt benchmarks.test_record_build
      benchmarks.test_build_receipt_runner
      benchmarks.test_cuda_crossover benchmarks.test_cuda_crossover_summary
      benchmarks.test_cuda_diagnostics
      benchmarks.test_historical_alkane_inputs
      benchmarks.test_historical_alkane_capture
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  )
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
    RESULT_VARIABLE xtbloom_benchmark_numpy_status
    OUTPUT_QUIET
    ERROR_QUIET
  )
  if(xtbloom_benchmark_numpy_status EQUAL 0)
    add_test(
      NAME xtbloom.benchmarks.omol25_inputs
      COMMAND ${Python3_EXECUTABLE} -m unittest -v benchmarks.test_omol25_inputs
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
  else()
    message(STATUS
      "xtbloom.benchmarks.omol25_inputs NOT REGISTERED: selected Python lacks NumPy; locked project nox tests still require it"
    )
  endif()
  add_test(
    NAME xtbloom.cmake.cuda_toolkit_metadata
    COMMAND ${CMAKE_COMMAND} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/cuda_toolkit_metadata_test.cmake
  )
  add_test(
    NAME xtbloom.cmake.version_resolution
    COMMAND ${CMAKE_COMMAND} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/version_resolution_test.cmake
  )
  # This source-only guard must run in ordinary CPU PR configurations as well
  # as CUDA builds; hosted wheel jobs compile CUDA with tests disabled.
  add_test(
    NAME xtbloom.cuda.kernel_signature_audit
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_cuda_kernel_signatures.py
            --source-root ${CMAKE_CURRENT_SOURCE_DIR}
  )

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The production adapter is platform-neutral C. A tiny fake provider gives
    # native CI deterministic coverage of LAPACKE argument translation and the
    # exact-handle CBLAS path without committing any upstream WebAssembly bytes.
    add_library(xtbloom_pyodide_openblas_fake SHARED
      tests/pyodide_openblas_fake_provider.c
    )
    set_target_properties(xtbloom_pyodide_openblas_fake PROPERTIES
      OUTPUT_NAME xtbloom_pyodide_openblas_fake
    )
    add_executable(xtbloom_pyodide_lapacke_lp64_shim_test
      src/runtime/pyodide_lapacke_lp64_shim.c
      tests/pyodide_lapacke_lp64_shim_test.c
    )
    target_compile_definitions(xtbloom_pyodide_lapacke_lp64_shim_test PRIVATE
      XTBLOOM_PYODIDE_OPENBLAS_FILENAME="libxtbloom_pyodide_openblas_fake.so"
    )
    target_link_libraries(xtbloom_pyodide_lapacke_lp64_shim_test PRIVATE
      xtbloom_pyodide_openblas_fake
      ${CMAKE_DL_LIBS}
    )
    add_test(
      NAME xtbloom.cpu.pyodide_lapacke_lp64_shim
      COMMAND xtbloom_pyodide_lapacke_lp64_shim_test
    )
    set_tests_properties(xtbloom.cpu.pyodide_lapacke_lp64_shim PROPERTIES
      ENVIRONMENT
        "XTBLOOM_PYODIDE_OPENBLAS=$<TARGET_FILE:xtbloom_pyodide_openblas_fake>"
    )
    add_test(
      NAME xtbloom.cpu.pyodide_lapacke_lp64_shim_rejects_relative_provider
      COMMAND xtbloom_pyodide_lapacke_lp64_shim_test
    )
    set_tests_properties(
      xtbloom.cpu.pyodide_lapacke_lp64_shim_rejects_relative_provider
      PROPERTIES ENVIRONMENT
        "XTBLOOM_PYODIDE_OPENBLAS=libxtbloom_pyodide_openblas_fake.so;XTBLOOM_EXPECT_PYODIDE_PROVIDER_UNAVAILABLE=1"
    )
  endif()

  if(XTBLOOM_CPU_LINALG_RUNTIME)
    get_filename_component(XTBLOOM_CPU_LINALG_DIRECTORY
      "${XTBLOOM_CPU_LINALG_RUNTIME}" DIRECTORY
    )
    if(WIN32)
      set(XTBLOOM_RUNTIME_LIBRARY_PATH_VARIABLE PATH)
    elseif(APPLE)
      set(XTBLOOM_RUNTIME_LIBRARY_PATH_VARIABLE DYLD_LIBRARY_PATH)
    else()
      set(XTBLOOM_RUNTIME_LIBRARY_PATH_VARIABLE LD_LIBRARY_PATH)
    endif()

    function(xtbloom_configure_linalg_runtime_test target_name test_name)
      # The production eigensolver dlopens the BLAS/LAPACK runtime by path and
      # soname. Give CTest (including sanitizer builds) an explicit loader path
      # instead of relying only on the executable's build RPATH being inherited
      # by dlopen. The MKL env vars are harmless for OpenBLAS runtimes.
      set_target_properties(${target_name} PROPERTIES
        BUILD_RPATH "${XTBLOOM_CPU_LINALG_DIRECTORY}"
      )
      set_tests_properties(${test_name} PROPERTIES
        ENVIRONMENT "MKL_INTERFACE_LAYER=LP64;MKL_THREADING_LAYER=SEQUENTIAL"
        ENVIRONMENT_MODIFICATION
          "${XTBLOOM_RUNTIME_LIBRARY_PATH_VARIABLE}=path_list_prepend:${XTBLOOM_CPU_LINALG_DIRECTORY}"
      )
    endfunction()
  endif()

  add_executable(xtbloom_c_api_test tests/c_api_test.c)
  target_link_libraries(xtbloom_c_api_test PRIVATE xtbloom::xtbloom)
  set_target_properties(xtbloom_c_api_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
  add_test(NAME xtbloom.c_api COMMAND xtbloom_c_api_test)

  xtbloom_add_cxx_test(xtbloom_request_test
    TEST_NAME xtbloom.request
    SOURCES tests/request_test.cpp src/runtime/request.cpp
    LIBRARIES Threads::Threads
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
  )

  # Exercise the production Torch shutdown gate without Torch, CUDA or BLAS.
  xtbloom_add_cxx_test(xtbloom_torch_pool_shutdown_test
    TEST_NAME xtbloom.torch.pool_shutdown
    SOURCES tests/torch_pool_shutdown_test.cpp
    LIBRARIES Threads::Threads
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  set_tests_properties(xtbloom.torch.pool_shutdown PROPERTIES TIMEOUT 30)

  # The browser adapter test supplies a fake public C ABI so failure
  # publication and optimizer math remain testable without a WASM toolchain or
  # an external BLAS/LAPACK runtime.
  add_executable(xtbloom_web_adapter_test tests/web_adapter_test.c)
  target_include_directories(xtbloom_web_adapter_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  if(NOT WIN32)
    target_link_libraries(xtbloom_web_adapter_test PRIVATE m)
  endif()
  set_target_properties(xtbloom_web_adapter_test PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED YES
  )
  add_test(NAME xtbloom.web.adapter COMMAND xtbloom_web_adapter_test)

  xtbloom_add_cxx_test(xtbloom_result_owner_test TEST_NAME xtbloom.result_owner SOURCES tests/result_owner_test.cpp LIBRARIES xtbloom::xtbloom)

  xtbloom_add_cxx_test(xtbloom_abi_descriptor_fuzz_test
    TEST_NAME xtbloom.abi_descriptor_fuzz
    SOURCES tests/abi_descriptor_fuzz_test.cpp
    LIBRARIES xtbloom::xtbloom
  )

  # Standalone fault-injection binary exercising public C API and runtime
  # allocation-failure branches without adding hooks to production libxtbloom.
  xtbloom_add_cxx_test(xtbloom_allocation_fault_injection_test LINALG_RUNTIME
    TEST_NAME xtbloom.allocation_fault_injection
    SOURCES tests/allocation_fault_injection_test.cpp src/api.cpp src/runtime/backend.cpp src/runtime/gfn2_cpu_execution.cpp src/runtime/model_plan.cpp src/runtime/model_registry.cpp src/runtime/request.cpp src/runtime/result_owner.cpp src/runtime/validation.cpp ${XTBLOOM_COMMON_DISPATCH_OBJECTS} ${XTBLOOM_GFN2_DISPATCH_OBJECTS} $<TARGET_OBJECTS:xtbloom_model_common_cpu_objects> $<TARGET_OBJECTS:xtbloom_gfn1_cpu_objects> $<TARGET_OBJECTS:xtbloom_gfn2_cpu_objects>
    LIBRARIES Threads::Threads ${CMAKE_DL_LIBS}
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${XTBLOOM_GENERATED_INCLUDE_DIR}
    DEFINITIONS XTBLOOM_BUILDING_LIBRARY XTBLOOM_ALLOCATION_FAULT_INJECTION_TESTING=1
  )

  xtbloom_add_cxx_test(xtbloom_runtime_test
    SOURCES tests/runtime_test.cpp
    LIBRARIES xtbloom::xtbloom
  )
  if(XTBLOOM_HAS_CUDA)
    target_compile_definitions(xtbloom_runtime_test PRIVATE XTBLOOM_TEST_HAS_CUDA=1)
  endif()
  add_test(NAME xtbloom.runtime COMMAND xtbloom_runtime_test)
  if(XTBLOOM_CPU_LINALG_RUNTIME)
    xtbloom_configure_linalg_runtime_test(xtbloom_runtime_test xtbloom.runtime)
  endif()

  xtbloom_add_cxx_test(xtbloom_cuda_scc_benchmark_mode_test
    TEST_NAME xtbloom.cuda_scc_benchmark_mode
    SOURCES tests/cuda_scc_benchmark_mode_test.cpp
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/src
  )

  xtbloom_add_cxx_test(xtbloom_cpu_isa_dispatch_test TEST_NAME xtbloom.cpu.isa_dispatch SOURCES tests/cpu_isa_dispatch_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_model_registry_test
    TEST_NAME xtbloom.model_registry
    SOURCES tests/model_registry_test.cpp src/runtime/model_registry.cpp
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
  )

  xtbloom_add_cxx_test(xtbloom_gfn1_cpu_execution_header_test
    TEST_NAME xtbloom.gfn1.execution_header
    SOURCES tests/gfn1_cpu_execution_header_test.cpp
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
  )

  if(XTBLOOM_HAS_CUDA)
    # This host-only test must compile in the provider-free configuration. It
    # verifies that provider status returns remain fixed-width integer domains
    # even when compilers are asked to shorten ordinary enum types.
    xtbloom_add_cxx_test(xtbloom_nvidia_host_api_test
      SOURCES tests/nvidia_host_api_test.cpp
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/src ${XTBLOOM_CUDA_TOOLKIT_INCLUDE_DIRS}
    )
    target_compile_options(xtbloom_nvidia_host_api_test PRIVATE
      $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-fshort-enums>
    )
    add_test(NAME xtbloom.cuda.nvidia_host_api COMMAND xtbloom_nvidia_host_api_test)
  endif()

  if(XTBLOOM_CPU_LINALG_RUNTIME)
    add_executable(xtbloom_cpu_public_inference_test
      tests/cpu_public_inference_test.cpp
    )
    target_link_libraries(xtbloom_cpu_public_inference_test PRIVATE
      xtbloom::xtbloom
      Threads::Threads
    )
    target_compile_features(xtbloom_cpu_public_inference_test PRIVATE cxx_std_17)
    add_test(NAME xtbloom.cpu.public_inference COMMAND xtbloom_cpu_public_inference_test)
    # Keep a stable acceptance-gate name for the GFN1 cases hosted by the
    # combined public CPU inference executable.
    add_test(NAME xtbloom.gfn1.public_inference COMMAND xtbloom_cpu_public_inference_test)
    xtbloom_configure_linalg_runtime_test(
      xtbloom_cpu_public_inference_test xtbloom.cpu.public_inference
    )
    xtbloom_configure_linalg_runtime_test(
      xtbloom_cpu_public_inference_test xtbloom.gfn1.public_inference
    )

    xtbloom_add_cxx_test(xtbloom_gfn2_scc_initial_state_test LINALG_RUNTIME
      TEST_NAME xtbloom.gfn2.scc_initial_state
      SOURCES tests/gfn2_scc_initial_state_test.cpp
      LIBRARIES xtbloom::xtbloom Threads::Threads
    )

    # Issue #360 regression: compile the public CPU runtime into a standalone
    # test binary with deterministic worker observability. The production
    # shared library remains free of test hooks, while this binary still calls
    # the real public C API and the configured production LP64 provider.
    xtbloom_add_cxx_test(xtbloom_cpu_worker_teardown_test LINALG_RUNTIME
      TEST_NAME xtbloom.cpu.worker_teardown
      SOURCES tests/cpu_worker_teardown_test.cpp src/api.cpp src/runtime/backend.cpp src/runtime/gfn2_cpu_execution.cpp src/runtime/model_plan.cpp src/runtime/model_registry.cpp src/runtime/request.cpp src/runtime/result_owner.cpp src/runtime/validation.cpp ${XTBLOOM_COMMON_DISPATCH_OBJECTS} ${XTBLOOM_GFN2_DISPATCH_OBJECTS} $<TARGET_OBJECTS:xtbloom_model_common_cpu_objects> $<TARGET_OBJECTS:xtbloom_gfn1_cpu_objects> $<TARGET_OBJECTS:xtbloom_gfn2_cpu_objects>
      LIBRARIES Threads::Threads ${CMAKE_DL_LIBS}
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${XTBLOOM_GENERATED_INCLUDE_DIR}
      DEFINITIONS XTBLOOM_BUILDING_LIBRARY XTBLOOM_CPU_WORKER_TEARDOWN_TESTING=1
    )
    set_property(TEST xtbloom.cpu.worker_teardown APPEND PROPERTY ENVIRONMENT
      "MALLOC_CHECK_=3"
      "GLIBC_TUNABLES=glibc.malloc.tcache_count=0"
    )

    # The diagnostic has its own public API/runtime closure. Its hidden context
    # resolver never interprets a handle allocated by the production DSO, and
    # the snapshot macro never reaches libxtbloom or the shared model objects.
    xtbloom_add_cxx_test(xtbloom_cpu_scc_snapshot_test LINALG_RUNTIME
      TEST_NAME xtbloom.cpu.scc_snapshot
      SOURCES tests/cpu_scc_snapshot_test.cpp src/api.cpp src/runtime/backend.cpp src/runtime/gfn2_cpu_execution.cpp src/runtime/model_plan.cpp src/runtime/model_registry.cpp src/runtime/request.cpp src/runtime/result_owner.cpp src/runtime/validation.cpp ${XTBLOOM_COMMON_DISPATCH_OBJECTS} ${XTBLOOM_GFN2_DISPATCH_OBJECTS} $<TARGET_OBJECTS:xtbloom_model_common_cpu_objects> $<TARGET_OBJECTS:xtbloom_gfn1_cpu_objects> $<TARGET_OBJECTS:xtbloom_gfn2_cpu_objects>
      LIBRARIES Threads::Threads ${CMAKE_DL_LIBS}
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${XTBLOOM_GENERATED_INCLUDE_DIR}
      DEFINITIONS XTBLOOM_BUILDING_LIBRARY XTBLOOM_PUBLIC_SCC_SNAPSHOT_TESTING=1
    )
    if(BUILD_SHARED_LIBS)
      add_test(NAME xtbloom.cpu.scc_snapshot_json
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpu_scc_snapshot_json_test.py
          --executable $<TARGET_FILE:xtbloom_cpu_scc_snapshot_test>
          --library $<TARGET_FILE:xtbloom>
      )
      xtbloom_configure_linalg_runtime_test(
        xtbloom_cpu_scc_snapshot_test xtbloom.cpu.scc_snapshot_json
      )
    endif()
  endif()

  add_test(
    NAME xtbloom.abi_mirrors
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_abi_mirrors.py
            --source-root ${CMAKE_CURRENT_SOURCE_DIR}
  )
  add_test(
    NAME xtbloom.abi_mirrors_self_test
    COMMAND ${Python3_EXECUTABLE} -m unittest discover
            -s ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi
            -p test_check_abi_mirrors.py -v
  )

  if(BUILD_SHARED_LIBS AND UNIX AND NOT APPLE)
    add_test(
      NAME xtbloom.abi_symbols
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_symbols.py
              --nm ${CMAKE_NM} --library $<TARGET_FILE:xtbloom>
    )
    if(XTBLOOM_HAS_CUDA)
      find_program(XTBLOOM_READELF NAMES readelf REQUIRED)
      add_test(
        NAME xtbloom.abi_cuda_no_proprietary_needed
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_cuda_dependencies.py
                --readelf ${XTBLOOM_READELF} --library $<TARGET_FILE:xtbloom>
      )
      add_test(
        NAME xtbloom.abi_cuda_dependency_checker
        COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi
                -p test_check_cuda_dependencies.py -v
      )
      add_test(
        NAME xtbloom.abi_cuda_direct_dso_load
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_cuda_dlopen_runtime.py
                --library $<TARGET_FILE:xtbloom> --mode load
      )
      add_test(
        NAME xtbloom.abi_cuda_no_runtime_concurrent
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_cuda_dlopen_runtime.py
                --library $<TARGET_FILE:xtbloom>
                --mode concurrent-unavailable --threads 16 --calls-per-thread 16
      )
      set_tests_properties(xtbloom.abi_cuda_no_runtime_concurrent PROPERTIES
        ENVIRONMENT "XTBLOOM_CUDA_FORCE_FALLBACK=1"
      )
    endif()
    if(XTBLOOM_HAS_TORCH_EXT)
      set(XTBLOOM_TORCH_LINKAGE_ARGS
        --symbol-list
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/3rdparty/torch-stable/aoti_symbols.txt
        --library $<TARGET_FILE:xtbloom_torch_ext>
      )
      if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_program(XTBLOOM_READELF NAMES readelf REQUIRED)
        list(APPEND XTBLOOM_TORCH_LINKAGE_ARGS
          --readelf ${XTBLOOM_READELF} --nm ${CMAKE_NM}
        )
      endif()
      add_test(
        NAME xtbloom.abi_torch_extension_linkage
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_torch_extension_linkage.py
                ${XTBLOOM_TORCH_LINKAGE_ARGS}
      )
      set_tests_properties(xtbloom.abi_torch_extension_linkage PROPERTIES
        LABELS "abi;torch"
      )
    endif()
  endif()

  xtbloom_add_cxx_test(xtbloom_batch_validation_test
    TEST_NAME xtbloom.batch_validation
    SOURCES tests/batch_validation_test.cpp src/runtime/model_registry.cpp src/runtime/validation.cpp src/model/gfn2/lattice.cpp
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
  )

  xtbloom_add_cxx_test(xtbloom_plan_schema_test TEST_NAME xtbloom.gfn2.plan_schema SOURCES tests/plan_schema_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  # CUDA runtime tests link CUDA::cudart and run on a real GPU. They are
  # built only when the build environment actually provides the provider
  # libraries; a stub-generation build (nvcc support files plus cudart
  # headers, but no provider shared objects) still
  # compiles and publishes the CUDA backend but cannot exercise it here.
  if(XTBLOOM_HAS_CUDA AND _xtbloom_cuda_providers_present)
    xtbloom_add_cuda_test(xtbloom_cuda_descriptor_validation_test
      TEST_NAME xtbloom.cuda.descriptor_validation
      SOURCES tests/cuda_descriptor_validation_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu CUDA::cudart
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    xtbloom_add_cuda_test(xtbloom_cuda_gfn2_topology_staging_test
      TEST_NAME xtbloom.cuda.gfn2_topology_staging
      SOURCES tests/cuda_gfn2_topology_staging_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu CUDA::cudart
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    xtbloom_add_cuda_test(xtbloom_cuda_gfn2_public_result_bridge_test
      TEST_NAME xtbloom.cuda.gfn2_public_result_bridge
      SOURCES tests/cuda_gfn2_public_result_bridge_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu CUDA::cudart
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    xtbloom_add_cuda_test(xtbloom_cuda_public_api_test
      TEST_NAME xtbloom.cuda.public_api
      SOURCES tests/cuda_public_api_test.cu tests/support/gfn2_scc_test_case.cpp
      LIBRARIES xtbloom::xtbloom xtbloom_gfn2_cpu CUDA::cudart Threads::Threads
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    if(XTBLOOM_CPU_LINALG_RUNTIME)
      xtbloom_configure_linalg_runtime_test(
        xtbloom_cuda_public_api_test xtbloom.cuda.public_api
      )
    endif()

      # Shared-library builds must load the cudart paired with the selected
      # CUDA compiler, even when another toolkit is the system default.
    xtbloom_add_cuda_test(xtbloom_cuda_public_unrestricted_test
      TEST_NAME xtbloom.cuda.public_unrestricted
      SOURCES tests/cuda_public_unrestricted_test.cu
      LIBRARIES xtbloom::xtbloom CUDA::cudart
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
      BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>"
    )

    xtbloom_add_cuda_test(xtbloom_cuda_result_owner_test
      TEST_NAME xtbloom.cuda.result_owner
      SOURCES tests/cuda_result_owner_test.cu
      LIBRARIES xtbloom::xtbloom CUDA::cudart
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
      BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>"
    )

    xtbloom_add_cuda_test(xtbloom_cuda_atomics_test NO_SEPARABLE_COMPILATION NO_HAS_CUDA_DEF
      TEST_NAME xtbloom.cuda.atomics
      SOURCES tests/cuda_atomics_test.cu
      LIBRARIES CUDA::cudart
      DEFINITIONS XTBLOOM_FORCE_FP64_ATOMIC_CAS=1
    )

    xtbloom_add_cuda_test(xtbloom_cuda_parameters_test
      TEST_NAME xtbloom.cuda.parameters
      SOURCES tests/cuda_parameters_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_repulsion_test
      TEST_NAME xtbloom.cuda.repulsion
      SOURCES tests/cuda_repulsion_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_external_point_charges_test
      TEST_NAME xtbloom.cuda.external_point_charges
      SOURCES tests/cuda_external_point_charges_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_classical_force_test
      TEST_NAME xtbloom.cuda.classical_force
      SOURCES tests/cuda_classical_force_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_force_composition_test
      TEST_NAME xtbloom.cuda.force_composition
      SOURCES tests/cuda_force_composition_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_electric_field_test
      TEST_NAME xtbloom.cuda.electric_field
      SOURCES tests/cuda_electric_field_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_geometry_test
      TEST_NAME xtbloom.cuda.geometry
      SOURCES tests/cuda_geometry_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_pairlist_test
      TEST_NAME xtbloom.cuda.pairlist
      SOURCES tests/cuda_pairlist_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    # Focused #70 benchmark.  It measures the sparse bucket build, the dense
    # fallback build, and the coordination reuse cost at batch 1/8/32/128 so
    # the dispatch crossover is anchored by reproducible profiling.
    xtbloom_add_cuda_test(xtbloom_cuda_pairlist_benchmark
      SOURCES tests/cuda_pairlist_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu CUDA::cudart
      DEFINITIONS XTBLOOM_PAIRLIST_BENCHMARK_ONLY=1
    )

    xtbloom_add_cuda_test(xtbloom_cuda_integrals_test
      TEST_NAME xtbloom.cuda.integrals
      SOURCES tests/cuda_integrals_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_integral_force_test
      TEST_NAME xtbloom.cuda.integral_force
      SOURCES tests/cuda_integral_force_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_h0_force_test
      TEST_NAME xtbloom.cuda.h0_force
      SOURCES tests/cuda_h0_force_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_hamiltonian_force_test
      TEST_NAME xtbloom.cuda.hamiltonian_force
      SOURCES tests/cuda_hamiltonian_force_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_hamiltonian_test
      TEST_NAME xtbloom.cuda.hamiltonian
      SOURCES tests/cuda_hamiltonian_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_mulliken_test
      TEST_NAME xtbloom.cuda.mulliken
      SOURCES tests/cuda_mulliken_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_spin_test
      TEST_NAME xtbloom.cuda.spin
      SOURCES tests/cuda_spin_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_occupations_test
      TEST_NAME xtbloom.cuda.occupations
      SOURCES tests/cuda_occupations_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_density_test
      TEST_NAME xtbloom.cuda.density
      SOURCES tests/cuda_density_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_electronic_gradient_test
      TEST_NAME xtbloom.cuda.electronic_gradient
      SOURCES tests/cuda_electronic_gradient_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_energy_force_execution_test
      TEST_NAME xtbloom.cuda.energy_force_execution
      SOURCES tests/cuda_energy_force_execution_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_gfn2_terminal_execution_test
      TEST_NAME xtbloom.cuda.gfn2_terminal_execution
      SOURCES tests/cuda_gfn2_terminal_execution_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    add_executable(xtbloom_cuda_gfn2_runtime_owner_test
      tests/cuda_gfn2_runtime_owner_test.cu
      tests/support/gfn2_scc_test_case.cpp
      # This white-box test exercises the internal context owner directly.
      # Shared-library builds hide that implementation symbol by design, so
      # compile the owner into the test instead of weakening the public ABI.
      src/runtime/backend.cpp
      src/runtime/gfn2_cpu_execution.cpp
    )
    target_link_libraries(xtbloom_cuda_gfn2_runtime_owner_test PRIVATE
      xtbloom::xtbloom
      xtbloom_cuda_backend
      xtbloom_gfn2_cpu
    )
    target_include_directories(xtbloom_cuda_gfn2_runtime_owner_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_definitions(xtbloom_cuda_gfn2_runtime_owner_test
      PRIVATE
        XTBLOOM_HAS_CUDA=1
        XTBLOOM_CUDA_TEST_HOOKS=1
    )
    set_target_properties(xtbloom_cuda_gfn2_runtime_owner_test PROPERTIES
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED YES
      CUDA_SEPARABLE_COMPILATION ON
    )
    add_test(NAME xtbloom.cuda.gfn2_runtime_owner
      COMMAND xtbloom_cuda_gfn2_runtime_owner_test
    )
    add_test(NAME xtbloom.cuda.gfn2_runtime_owner_native_lattice_lifecycle
      COMMAND xtbloom_cuda_gfn2_runtime_owner_test --native-lattice-lifecycle
    )
    add_test(NAME xtbloom.cuda.gfn2_runtime_owner_bounded_fallback
      COMMAND xtbloom_cuda_gfn2_runtime_owner_test --bounded-fallback
    )
    add_test(NAME xtbloom.cuda.gfn2_runtime_owner_request_state
      COMMAND xtbloom_cuda_gfn2_runtime_owner_test --request-state
    )
    add_test(NAME xtbloom.cuda.gfn2_runtime_owner_refresh_chain
      COMMAND xtbloom_cuda_gfn2_runtime_owner_test --refresh-chain
    )
    add_test(NAME xtbloom.cuda.gfn1_host_plan_accounting
      COMMAND xtbloom_cuda_gfn2_runtime_owner_test --gfn1-host-plan-accounting
    )

    xtbloom_add_cuda_test(xtbloom_cuda_gfn2_runtime_parity_test
      TEST_NAME xtbloom.cuda.gfn2_runtime_parity
      SOURCES tests/cuda_gfn2_runtime_parity_test.cu tests/support/gfn2_scc_test_case.cpp
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )
    if(XTBLOOM_CPU_LINALG_RUNTIME)
      xtbloom_configure_linalg_runtime_test(
        xtbloom_cuda_gfn2_runtime_parity_test xtbloom.cuda.gfn2_runtime_parity
      )
    endif()

    add_executable(xtbloom_cuda_gfn2_runtime_graph_test
      tests/cuda_gfn2_runtime_graph_test.cu
      tests/support/gfn2_scc_test_case.cpp
    )
    target_link_libraries(xtbloom_cuda_gfn2_runtime_graph_test PRIVATE
      xtbloom::xtbloom
      xtbloom_cuda_backend
      xtbloom_gfn2_cpu
    )
    target_include_directories(xtbloom_cuda_gfn2_runtime_graph_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_definitions(xtbloom_cuda_gfn2_runtime_graph_test
      PRIVATE XTBLOOM_HAS_CUDA=1
    )
    if(XTBLOOM_CUDA_SCC_BENCHMARK_OVERRIDES)
      target_compile_definitions(xtbloom_cuda_gfn2_runtime_graph_test PRIVATE
        XTBLOOM_CUDA_SCC_BENCHMARK_OVERRIDES=1)
    endif()
    set_target_properties(xtbloom_cuda_gfn2_runtime_graph_test PROPERTIES
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED YES
      CUDA_SEPARABLE_COMPILATION ON
    )
    add_test(NAME xtbloom.cuda.gfn2_runtime_graph
      COMMAND xtbloom_cuda_gfn2_runtime_graph_test
    )
    add_test(NAME xtbloom.cuda.gfn2_runtime_graph_benchmark_modes
      COMMAND xtbloom_cuda_gfn2_runtime_graph_test --benchmark-modes-only)
    set_tests_properties(xtbloom.cuda.gfn2_runtime_graph_benchmark_modes PROPERTIES
      SKIP_RETURN_CODE 77)
    add_test(NAME xtbloom.cuda.gfn2_runtime_graph_failure_exit
      COMMAND ${CMAKE_COMMAND}
        "-DTEST_BINARY=$<TARGET_FILE:xtbloom_cuda_gfn2_runtime_graph_test>"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_gfn2_runtime_graph_failure_exit.cmake)

    xtbloom_add_cuda_test(xtbloom_cuda_gfn2_runtime_cache_diagnostics_test
      TEST_NAME xtbloom.cuda.gfn2_runtime_cache_diagnostics
      SOURCES tests/cuda_gfn2_runtime_cache_diagnostics_test.cu tests/support/gfn2_scc_test_case.cpp
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_gfn2_preprocessing_test
      TEST_NAME xtbloom.cuda.gfn2_preprocessing
      SOURCES tests/cuda_gfn2_preprocessing_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_eigensolver_test
      TEST_NAME xtbloom.cuda.eigensolver
      SOURCES tests/cuda_eigensolver_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    # Focused #80/#131 compaction benchmark. Builds homogeneous and
    # heterogeneous restricted eigensolver buckets, drives canonical
    # active-count tier sweeps, and reports exact-capacity bucket activity
    # (active vs submitted vs completed) with compacted/uncompacted latency
    # crossover for batch sizes 1/8/32/128. Not a CTest test: it is a
    # measurement runner like xtbloom_cuda_scc_loop_benchmark.
    xtbloom_add_cuda_test(xtbloom_cuda_compaction_benchmark
      SOURCES tests/cuda_eigensolver_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
      DEFINITIONS XTBLOOM_COMPACTION_BENCHMARK_ONLY=1
    )

    xtbloom_add_cuda_test(xtbloom_cuda_es3_test
      TEST_NAME xtbloom.cuda.es3
      SOURCES tests/cuda_es3_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_es2_test
      TEST_NAME xtbloom.cuda.es2
      SOURCES tests/cuda_es2_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_aes2_test
      TEST_NAME xtbloom.cuda.aes2
      SOURCES tests/cuda_aes2_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    # Focused #220 benchmark-only executable.  It reuses the scientific AES2
    # fixture but times individual production leaves with CUDA events; it is
    # intentionally not registered as a CTest and never changes the test main.
    xtbloom_add_cuda_test(xtbloom_cuda_aes2_term_benchmark
      SOURCES tests/cuda_aes2_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu CUDA::cudart
      DEFINITIONS XTBLOOM_AES2_TERM_BENCHMARK_ONLY=1
    )

    xtbloom_add_cuda_test(xtbloom_cuda_d4_test
      TEST_NAME xtbloom.cuda.d4
      SOURCES tests/cuda_d4_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    # Focused #220 committed-pair-list D4 term benchmark. Compact and open
    # topologies share the production entry points; error reset, output seeds,
    # and CPU-parity downloads stay outside every measured event range.
    xtbloom_add_cuda_test(xtbloom_cuda_d4_term_benchmark
      SOURCES tests/cuda_d4_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu CUDA::cudart
      DEFINITIONS XTBLOOM_D4_TERM_BENCHMARK_ONLY=1
    )

    xtbloom_add_cuda_test(xtbloom_cuda_periodic_embedding_test
      TEST_NAME xtbloom.cuda.periodic_embedding
      SOURCES tests/cuda_periodic_embedding_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_periodic_topology_test
      TEST_NAME xtbloom.cuda.periodic_topology
      SOURCES tests/cuda_periodic_topology_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_native_periodic_short_range_test
      TEST_NAME xtbloom.cuda.native_periodic_short_range
      SOURCES tests/cuda_native_periodic_short_range_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_native_periodic_ewald_test
      TEST_NAME xtbloom.cuda.native_periodic_ewald
      SOURCES tests/cuda_native_periodic_ewald_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_native_periodic_multipole_test
      TEST_NAME xtbloom.cuda.native_periodic_multipole
      SOURCES tests/cuda_native_periodic_multipole_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_test
      TEST_NAME xtbloom.cuda.scc
      SOURCES tests/cuda_scc_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_plan_schema_test
      TEST_NAME xtbloom.cuda.plan_schema
      SOURCES tests/cuda_plan_schema_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_bridge_test
      TEST_NAME xtbloom.cuda.scc_bridge
      SOURCES tests/cuda_scc_bridge_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_iteration_control_test
      TEST_NAME xtbloom.cuda.scc_iteration_control
      SOURCES tests/cuda_scc_iteration_control_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_iteration_binding_test
      TEST_NAME xtbloom.cuda.scc_iteration_binding
      SOURCES tests/cuda_scc_iteration_binding_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_publication_test
      TEST_NAME xtbloom.cuda.scc_publication
      SOURCES tests/cuda_scc_publication_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_iteration_composer_test
      TEST_NAME xtbloom.cuda.scc_iteration_composer
      SOURCES tests/cuda_scc_iteration_composer_test.cu tests/support/gfn2_scc_test_case.cpp
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_iteration_arena_test
      TEST_NAME xtbloom.cuda.scc_iteration_arena
      SOURCES tests/cuda_scc_iteration_arena_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_gfn1_scalar_contract_test
      TEST_NAME xtbloom.cuda.gfn1_scalar_contract
      SOURCES tests/cuda_gfn1_scalar_contract_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn1_cpu xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_gfn1_classical_corrections_test
      TEST_NAME xtbloom.cuda.gfn1_classical_corrections
      SOURCES tests/cuda_gfn1_classical_corrections_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn1_cpu xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_iteration_initialize_test
      TEST_NAME xtbloom.cuda.scc_iteration_initialize
      SOURCES tests/cuda_scc_iteration_initialize_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_iteration_reports_test
      TEST_NAME xtbloom.cuda.scc_iteration_reports
      SOURCES tests/cuda_scc_iteration_reports_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_setup_topology_test
      TEST_NAME xtbloom.cuda.scc_setup_topology
      SOURCES tests/cuda_scc_setup_topology_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_setup_eigensolver_test
      TEST_NAME xtbloom.cuda.scc_setup_eigensolver
      SOURCES tests/cuda_scc_setup_eigensolver_test.cu tests/support/gfn2_scc_test_case.cpp
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_setup_inputs_test
      TEST_NAME xtbloom.cuda.scc_setup_inputs
      SOURCES tests/cuda_scc_setup_inputs_test.cu tests/support/gfn2_scc_test_case.cpp
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    add_executable(xtbloom_cuda_scc_diagnostics_test tests/cuda_scc_diagnostics_test.cu)
    if(NOT XTBLOOM_CUDA_SCC_DIAGNOSTICS)
      target_sources(xtbloom_cuda_scc_diagnostics_test PRIVATE
        src/backends/cuda/gfn2_scc_diagnostics.cu
      )
    endif()
    target_link_libraries(xtbloom_cuda_scc_diagnostics_test PRIVATE xtbloom_cuda_backend)
    target_include_directories(xtbloom_cuda_scc_diagnostics_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    set_target_properties(xtbloom_cuda_scc_diagnostics_test PROPERTIES
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED YES
      CUDA_SEPARABLE_COMPILATION ON
    )
    add_test(NAME xtbloom.cuda.scc_diagnostics COMMAND xtbloom_cuda_scc_diagnostics_test)
    set_tests_properties(xtbloom.cuda.scc_diagnostics PROPERTIES SKIP_RETURN_CODE 77)
    if(XTBLOOM_CUDA_SCC_DIAGNOSTICS AND BUILD_SHARED_LIBS)
      foreach(diagnostic_memory_mode IN ITEMS host device mixed)
        add_test(NAME xtbloom.cuda.scc_diagnostics_public_${diagnostic_memory_mode}
          COMMAND ${Python3_EXECUTABLE} -m benchmarks.check_cuda_diagnostics
            --library $<TARGET_FILE:xtbloom> --memory-mode ${diagnostic_memory_mode}
        )
        set_tests_properties(xtbloom.cuda.scc_diagnostics_public_${diagnostic_memory_mode} PROPERTIES
          WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
          SKIP_RETURN_CODE 77
          LABELS "cuda;public-api;diagnostics"
        )
      endforeach()
    endif()

    add_executable(xtbloom_cuda_scc_iteration_production_test
      tests/cuda_scc_iteration_production_test.cu
      tests/support/gfn2_scc_test_case.cpp
    )
    target_link_libraries(xtbloom_cuda_scc_iteration_production_test PRIVATE
      xtbloom_cuda_backend
      xtbloom_gfn2_cpu
    )
    target_include_directories(xtbloom_cuda_scc_iteration_production_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_definitions(xtbloom_cuda_scc_iteration_production_test
      PRIVATE XTBLOOM_HAS_CUDA=1
    )
    set_target_properties(xtbloom_cuda_scc_iteration_production_test PROPERTIES
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED YES
      CUDA_SEPARABLE_COMPILATION ON
    )
    add_test(NAME xtbloom.cuda.scc_iteration_production
      COMMAND xtbloom_cuda_scc_iteration_production_test
    )
    add_test(NAME xtbloom.cuda.scc_iteration_direct_control
      COMMAND xtbloom_cuda_scc_iteration_production_test --unrestricted-parity
    )
    add_test(NAME xtbloom.cuda.scc_iteration_host_capture_control
      COMMAND xtbloom_cuda_scc_iteration_production_test --host-capture-control
    )
    add_test(NAME xtbloom.cuda.scc_iteration_device_tail_count
      COMMAND xtbloom_cuda_scc_iteration_production_test --device-tail-count
    )
    add_test(NAME xtbloom.cuda.scc_iteration_crossover_direct_ao41_b1
      COMMAND xtbloom_cuda_scc_iteration_production_test
        --crossover-sanitizer-control 41 1 1 direct
    )
    add_test(NAME xtbloom.cuda.scc_iteration_crossover_host_graph_ao41_b1
      COMMAND xtbloom_cuda_scc_iteration_production_test
        --crossover-sanitizer-control 41 1 1 host-graph
    )
    add_test(NAME xtbloom.cuda.scc_iteration_crossover_direct_ao122_b128
      COMMAND xtbloom_cuda_scc_iteration_production_test
        --crossover-sanitizer-control 122 128 1 direct
    )
    add_test(NAME xtbloom.cuda.scc_iteration_crossover_host_graph_ao122_b128
      COMMAND xtbloom_cuda_scc_iteration_production_test
        --crossover-sanitizer-control 122 128 1 host-graph
    )
    add_test(NAME xtbloom.cuda.scc_iteration_crossover_direct_ao180_b256
      COMMAND xtbloom_cuda_scc_iteration_production_test
        --crossover-sanitizer-control 180 256 4 direct
    )
    add_test(NAME xtbloom.cuda.scc_iteration_crossover_host_graph_ao180_b256
      COMMAND xtbloom_cuda_scc_iteration_production_test
        --crossover-sanitizer-control 180 256 4 host-graph
    )
    set_tests_properties(
      xtbloom.cuda.scc_iteration_crossover_direct_ao41_b1
      xtbloom.cuda.scc_iteration_crossover_host_graph_ao41_b1
      xtbloom.cuda.scc_iteration_crossover_direct_ao122_b128
      xtbloom.cuda.scc_iteration_crossover_host_graph_ao122_b128
      xtbloom.cuda.scc_iteration_crossover_direct_ao180_b256
      xtbloom.cuda.scc_iteration_crossover_host_graph_ao180_b256
      PROPERTIES SKIP_RETURN_CODE 77
    )
    add_test(NAME xtbloom.cuda.scc_iteration_large_singleton
      COMMAND xtbloom_cuda_scc_iteration_production_test --large-singleton-tridiagonal
    )
    add_test(NAME xtbloom.cuda.scc_iteration_deterministic_debug
      COMMAND xtbloom_cuda_scc_iteration_production_test --deterministic-debug
    )
    if(XTBLOOM_CPU_LINALG_RUNTIME)
      add_test(NAME xtbloom.cuda.scc_spin_frozen_replay
        COMMAND xtbloom_cuda_scc_iteration_production_test --spin-frozen-replay
      )
      add_test(NAME xtbloom.cuda.scc_spin_two_origin_replay
        COMMAND xtbloom_cuda_scc_iteration_production_test --spin-two-origin-replay
      )
      set_tests_properties(xtbloom.cuda.scc_spin_frozen_replay
        xtbloom.cuda.scc_spin_two_origin_replay PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1"
        SKIP_RETURN_CODE 77
      )
    endif()

    # Focused #130 benchmark. It reuses the production SCC fixture but runs a
    # one-remaining-iteration state so the conditional WHILE body count and
    # latency can be compared directly with the bounded fallback.
    xtbloom_add_cuda_test(xtbloom_cuda_scc_loop_benchmark
      SOURCES tests/cuda_scc_iteration_production_test.cu tests/support/gfn2_scc_test_case.cpp
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
      DEFINITIONS XTBLOOM_SCC_LOOP_BENCHMARK_ONLY=1
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_iteration_failure_matrix_test
      TEST_NAME xtbloom.cuda.scc_iteration_failure_matrix
      SOURCES tests/cuda_scc_iteration_failure_matrix_test.cu tests/support/gfn2_scc_test_case.cpp
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_electrostatic_components_test
      TEST_NAME xtbloom.cuda.scc_electrostatic_components
      SOURCES tests/cuda_scc_electrostatic_components_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_d4_periodic_test
      TEST_NAME xtbloom.cuda.scc_d4_periodic
      SOURCES tests/cuda_scc_d4_periodic_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_free_energy_test
      TEST_NAME xtbloom.cuda.scc_free_energy
      SOURCES tests/cuda_scc_free_energy_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_total_energy_test
      TEST_NAME xtbloom.cuda.total_energy
      SOURCES tests/cuda_total_energy_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_post_scc_potential_test
      TEST_NAME xtbloom.cuda.post_scc_potential
      SOURCES tests/cuda_post_scc_potential_test.cu
      LIBRARIES xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_energy_test
      TEST_NAME xtbloom.cuda.scc_energy
      SOURCES tests/cuda_scc_energy_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_classical_energy_test
      TEST_NAME xtbloom.cuda.scc_classical_energy
      SOURCES tests/cuda_scc_classical_energy_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_potential_test
      TEST_NAME xtbloom.cuda.scc_potential
      SOURCES tests/cuda_scc_potential_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )

    xtbloom_add_cuda_test(xtbloom_cuda_scc_mixer_test
      TEST_NAME xtbloom.cuda.scc_mixer
      SOURCES tests/cuda_scc_mixer_test.cu
      LIBRARIES xtbloom::xtbloom xtbloom_cuda_backend xtbloom_gfn2_cpu
    )
  endif()

  xtbloom_add_cxx_test(xtbloom_repulsion_test TEST_NAME xtbloom.gfn2.repulsion SOURCES tests/repulsion_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_alpb_test TEST_NAME xtbloom.gfn2.alpb SOURCES tests/alpb_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_coordination_test TEST_NAME xtbloom.gfn2.coordination SOURCES tests/coordination_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_lattice_test TEST_NAME xtbloom.gfn2.lattice SOURCES tests/lattice_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_periodic_short_range_test TEST_NAME xtbloom.gfn2.periodic_short_range SOURCES tests/periodic_short_range_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_periodic_integrals_test TEST_NAME xtbloom.gfn2.periodic_integrals SOURCES tests/periodic_integrals_test.cpp LIBRARIES xtbloom_gfn2_cpu)
  set_tests_properties(xtbloom.gfn2.periodic_integrals PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  )

  xtbloom_add_cxx_test(xtbloom_periodic_ewald_test TEST_NAME xtbloom.gfn2.periodic_ewald SOURCES tests/periodic_ewald_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_periodic_multipole_test TEST_NAME xtbloom.gfn2.periodic_multipole SOURCES tests/periodic_multipole_test.cpp LIBRARIES xtbloom_gfn2_cpu)
  set_tests_properties(xtbloom.gfn2.periodic_ewald PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  )

  xtbloom_add_cxx_test(xtbloom_gfn1_coordination_test TEST_NAME xtbloom.gfn1.coordination SOURCES tests/gfn1_coordination_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_repulsion_test TEST_NAME xtbloom.gfn1.repulsion SOURCES tests/gfn1_repulsion_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_d3_test TEST_NAME xtbloom.gfn1.d3 SOURCES tests/gfn1_d3_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_halogen_test TEST_NAME xtbloom.gfn1.halogen SOURCES tests/gfn1_halogen_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_external_point_charges_test TEST_NAME xtbloom.gfn1.external_point_charges SOURCES tests/gfn1_external_point_charges_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_d4_test TEST_NAME xtbloom.gfn2.d4 SOURCES tests/d4_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_basis_test TEST_NAME xtbloom.gfn2.basis SOURCES tests/basis_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_integrals_test TEST_NAME xtbloom.gfn2.integrals SOURCES tests/integrals_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_basis_test TEST_NAME xtbloom.gfn1.basis SOURCES tests/gfn1_basis_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_integrals_test TEST_NAME xtbloom.gfn1.integrals SOURCES tests/gfn1_integrals_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_multipole_integrals_test TEST_NAME xtbloom.gfn2.multipole_integrals SOURCES tests/multipole_integrals_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_h0_test TEST_NAME xtbloom.gfn2.h0 SOURCES tests/h0_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_h0_test TEST_NAME xtbloom.gfn1.h0 SOURCES tests/gfn1_h0_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_force_test TEST_NAME xtbloom.gfn2.force SOURCES tests/force_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_external_point_charges_test TEST_NAME xtbloom.gfn2.external_point_charges SOURCES tests/external_point_charges_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_periodic_embedding_test TEST_NAME xtbloom.gfn2.periodic_embedding SOURCES tests/periodic_embedding_test.cpp LIBRARIES xtbloom_gfn2_cpu Threads::Threads)

  xtbloom_add_cxx_test(xtbloom_es3_test TEST_NAME xtbloom.gfn2.es3 SOURCES tests/es3_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_es_spin_test TEST_NAME xtbloom.gfn1.es_spin SOURCES tests/gfn1_es_spin_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_spin_test TEST_NAME xtbloom.gfn2.spin SOURCES tests/spin_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_es2_test TEST_NAME xtbloom.gfn2.es2 SOURCES tests/es2_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_aes2_test TEST_NAME xtbloom.gfn2.aes2 SOURCES tests/aes2_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_wavefunction_test TEST_NAME xtbloom.gfn2.wavefunction SOURCES tests/wavefunction_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  add_executable(xtbloom_gfn1_wavefunction_test tests/gfn1_wavefunction_test.cpp)
  target_link_libraries(xtbloom_gfn1_wavefunction_test PRIVATE xtbloom_gfn1_cpu)
  if(XTBLOOM_CPU_LINALG_RUNTIME)
    target_link_libraries(xtbloom_gfn1_wavefunction_test PRIVATE ${XTBLOOM_CPU_LINALG_RUNTIME})
    target_compile_definitions(
      xtbloom_gfn1_wavefunction_test PRIVATE XTBLOOM_TEST_HAS_CPU_LINALG=1
    )
    if(XTBLOOM_CPU_LINALG_SYMBOL_PREFIX STREQUAL "scipy_")
      target_compile_definitions(
        xtbloom_gfn1_wavefunction_test PRIVATE XTBLOOM_TEST_SCIPY_PREFIXED_BLAS=1
      )
    endif()
  endif()
  target_compile_features(xtbloom_gfn1_wavefunction_test PRIVATE cxx_std_17)
  add_test(NAME xtbloom.gfn1.wavefunction COMMAND xtbloom_gfn1_wavefunction_test)
  if(XTBLOOM_CPU_LINALG_RUNTIME)
    xtbloom_configure_linalg_runtime_test(
      xtbloom_gfn1_wavefunction_test xtbloom.gfn1.wavefunction
    )
  endif()

  xtbloom_add_cxx_test(xtbloom_common_scc_mixer_test TEST_NAME xtbloom.common.scc_mixer SOURCES tests/common_scc_mixer_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_scc_mixer_test TEST_NAME xtbloom.gfn1.scc_mixer SOURCES tests/gfn1_scc_mixer_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_mulliken_test TEST_NAME xtbloom.gfn1.mulliken SOURCES tests/gfn1_mulliken_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_force_test TEST_NAME xtbloom.gfn1.force SOURCES tests/gfn1_force_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  xtbloom_add_cxx_test(xtbloom_gfn1_scc_driver_test TEST_NAME xtbloom.gfn1.scc_driver SOURCES tests/gfn1_scc_driver_test.cpp LIBRARIES xtbloom_gfn1_cpu)

  if(XTBLOOM_CPU_LINALG_RUNTIME)
    add_executable(xtbloom_gfn1_cpu_execution_test tests/gfn1_cpu_execution_test.cpp)
    target_link_libraries(xtbloom_gfn1_cpu_execution_test PRIVATE
      xtbloom_gfn1_cpu
      ${XTBLOOM_CPU_LINALG_RUNTIME}
    )
    if(XTBLOOM_CPU_LINALG_SYMBOL_PREFIX STREQUAL "scipy_")
      target_compile_definitions(
        xtbloom_gfn1_cpu_execution_test PRIVATE XTBLOOM_TEST_SCIPY_PREFIXED_BLAS=1
      )
    endif()
    target_compile_features(xtbloom_gfn1_cpu_execution_test PRIVATE cxx_std_17)
    add_test(NAME xtbloom.gfn1.cpu_execution COMMAND xtbloom_gfn1_cpu_execution_test)
    xtbloom_configure_linalg_runtime_test(
      xtbloom_gfn1_cpu_execution_test xtbloom.gfn1.cpu_execution
    )

    # Drive the hidden executor from the immutable GFN1 corpus without adding
    # a production JSON dependency or copying canonical fixture bytes into C++.
    xtbloom_add_cxx_test(xtbloom_gfn1_cpu_probe
      SOURCES tests/gfn1_cpu_probe.cpp
      LIBRARIES xtbloom_gfn1_cpu ${XTBLOOM_CPU_LINALG_RUNTIME}
    )
    add_test(
      NAME xtbloom.gfn1.conformance_cpu
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/gfn1_cpu_conformance.py
        --probe $<TARGET_FILE:xtbloom_gfn1_cpu_probe>
        --source-root ${CMAKE_CURRENT_SOURCE_DIR}
    )
    xtbloom_configure_linalg_runtime_test(
      xtbloom_gfn1_cpu_probe xtbloom.gfn1.conformance_cpu
    )
  endif()

  xtbloom_add_cxx_test(xtbloom_mulliken_test TEST_NAME xtbloom.gfn2.mulliken SOURCES tests/mulliken_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  xtbloom_add_cxx_test(xtbloom_scc_mixer_test TEST_NAME xtbloom.gfn2.scc_mixer SOURCES tests/scc_mixer_test.cpp LIBRARIES xtbloom_gfn2_cpu Threads::Threads)

  xtbloom_add_cxx_test(xtbloom_scc_driver_test TEST_NAME xtbloom.gfn2.scc_driver SOURCES tests/scc_driver_test.cpp LIBRARIES xtbloom_gfn2_cpu)

  # Focused #41 benchmark: per-iteration mixer history transactions must scale
  # with active-system history rather than the total batch history. Not a CTest
  # gate; run standalone to produce issue-scoped evidence.
  xtbloom_add_cxx_test(xtbloom_scc_mixer_transaction_benchmark
    SOURCES benchmarks/scc_mixer_transaction.cpp
    LIBRARIES xtbloom_gfn2_cpu
  )

  if(XTBLOOM_CPU_LINALG_RUNTIME)
    xtbloom_add_cxx_test(xtbloom_eigensolver_test
      SOURCES tests/eigensolver_test.cpp
      LIBRARIES xtbloom_gfn2_cpu ${XTBLOOM_CPU_LINALG_RUNTIME} Threads::Threads
    )
    if(XTBLOOM_CPU_LINALG_SYMBOL_PREFIX STREQUAL "scipy_")
      # The test spies call through to the configured provider directly; use
      # scipy-openblas32's collision-avoiding ABI names when applicable.
      target_compile_definitions(
        xtbloom_eigensolver_test PRIVATE XTBLOOM_TEST_SCIPY_PREFIXED_BLAS=1
      )
    endif()
    add_test(NAME xtbloom.gfn2.eigensolver COMMAND xtbloom_eigensolver_test)
    xtbloom_configure_linalg_runtime_test(
      xtbloom_eigensolver_test xtbloom.gfn2.eigensolver
    )

    if(XTBLOOM_CPU_LINALG_SHIM)
      # Host-isolated LP64 provider evidence (issue #30). This binary links only
      # xtbloom_gfn2_cpu, never a BLAS/MKL runtime, so it can prove that provider
      # libraries stay outside RTLD_DEFAULT and that xtbloom coexists with a
      # globally loaded ILP64 host before and after backend creation.
      xtbloom_add_cxx_test(xtbloom_cpu_linalg_isolation_test LINALG_RUNTIME
        TEST_NAME xtbloom.cpu.linalg_isolation
        SOURCES tests/cpu_linalg_isolation_test.cpp
        LIBRARIES xtbloom_gfn2_cpu ${CMAKE_DL_LIBS}
        DEFINITIONS XTBLOOM_TEST_HAS_MKL_SHIM=1
      )
      # The test itself selects the host interface in fresh children. Do not
      # preselect LP64 through the generic provider-test environment.
      set_tests_properties(xtbloom.cpu.linalg_isolation PROPERTIES
        ENVIRONMENT "MKL_THREADING_LAYER=SEQUENTIAL"
      )

      # Build deliberately unusable libraries with the same MKL component
      # SONAMEs. The adversarial test puts them first in LD_LIBRARY_PATH; only
      # the shim's configure-time DT_RPATH may select the verified cohort.
      set(xtbloom_mkl_decoy_targets "")
      foreach(component IN ITEMS intel_lp64 sequential core)
        set(decoy_target "xtbloom_mkl_${component}_decoy")
        add_library(${decoy_target} SHARED src/runtime/mkl_lp64_shim.cpp)
        target_compile_features(${decoy_target} PRIVATE cxx_std_17)
        set_target_properties(${decoy_target} PROPERTIES
          OUTPUT_NAME "mkl_${component}"
          SUFFIX "${xtbloom_mkl_runtime_suffix}"
          CXX_VISIBILITY_PRESET hidden
          VISIBILITY_INLINES_HIDDEN YES
          LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mkl-decoy"
        )
        list(APPEND xtbloom_mkl_decoy_targets ${decoy_target})
      endforeach()
      add_dependencies(
        xtbloom_cpu_linalg_isolation_test ${xtbloom_mkl_decoy_targets}
      )
      add_test(
        NAME xtbloom.cpu.linalg_isolation_search_path
        COMMAND xtbloom_cpu_linalg_isolation_test --correctness
      )
      set_tests_properties(xtbloom.cpu.linalg_isolation_search_path PROPERTIES
        ENVIRONMENT
          "MKL_THREADING_LAYER=SEQUENTIAL;LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/mkl-decoy:${XTBLOOM_CPU_LINALG_DIRECTORY}"
      )

      # A provider can register a base-registry pthread key in its constructor
      # before symbol verification fails. Its key destructor remains private
      # code, so the failure path must retain the entire namespace until process
      # exit rather than dlclosing it before the calling worker terminates.
      set(xtbloom_mkl_tss_failure_dir
        "${CMAKE_CURRENT_BINARY_DIR}/mkl-tss-failure"
      )
      add_library(xtbloom_mkl_tss_failure_provider SHARED
        tests/mkl_tss_failure_provider.c
      )
      target_compile_features(xtbloom_mkl_tss_failure_provider PRIVATE c_std_11)
      target_compile_options(xtbloom_mkl_tss_failure_provider PRIVATE -fno-sanitize=all)
      target_link_options(xtbloom_mkl_tss_failure_provider PRIVATE
        -fno-sanitize=all
        "LINKER:--no-as-needed"
        "LINKER:--disable-new-dtags"
        "LINKER:-z,defs"
      )
      target_link_libraries(xtbloom_mkl_tss_failure_provider PRIVATE
        xtbloom_mkl_pthread_tss_bridge
      )
      set_target_properties(xtbloom_mkl_tss_failure_provider PROPERTIES
        OUTPUT_NAME xtbloom_mkl_lp64_shim
        C_VISIBILITY_PRESET hidden
        BUILD_RPATH "$ORIGIN"
        LIBRARY_OUTPUT_DIRECTORY "${xtbloom_mkl_tss_failure_dir}"
      )

      xtbloom_add_cxx_test(xtbloom_mkl_tss_failure_retention_test
        SOURCES tests/mkl_tss_failure_retention_test.cpp
        LIBRARIES xtbloom_gfn2_cpu Threads::Threads ${CMAKE_DL_LIBS}
      )
      set_target_properties(xtbloom_mkl_tss_failure_retention_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${xtbloom_mkl_tss_failure_dir}"
      )
      add_dependencies(
        xtbloom_mkl_tss_failure_retention_test
        xtbloom_mkl_tss_failure_provider
        xtbloom_mkl_pthread_tss_bridge
      )
      add_custom_command(TARGET xtbloom_mkl_tss_failure_retention_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "$<TARGET_FILE:xtbloom_mkl_pthread_tss_bridge>"
          "${xtbloom_mkl_tss_failure_dir}"
        COMMENT "Staging the MKL pthread bridge beside the failure-path fixture"
      )
      add_test(
        NAME xtbloom.cpu.mkl_tss_failure_retention
        COMMAND xtbloom_mkl_tss_failure_retention_test
      )
      add_test(
        NAME xtbloom.cpu.mkl_tss_failure_provider_elf
        COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_CURRENT_SOURCE_DIR}/tests/abi/check_mkl_tss_bridge.py
          --readelf ${XTBLOOM_MKL_TSS_READELF}
          --nm ${CMAKE_NM}
          --bridge $<TARGET_FILE:xtbloom_mkl_pthread_tss_bridge>
          --provider $<TARGET_FILE:xtbloom_mkl_tss_failure_provider>
      )
    endif()
  elseif(NOT XTBLOOM_WHEEL_OPENBLAS)
    message(STATUS
      "xtbloom eigensolver test: disabled (set XTBLOOM_CPU_LINALG_LIBRARY or provide a system BLAS to enable)"
    )
  endif()

  if(XTBLOOM_WHEEL_OPENBLAS_LINUX_SHIM)
    # Prove the wheel provider is loaded through the sibling shim in a fresh
    # link-map namespace. The process-global decoy deliberately has the
    # provider's original SONAME but none of its symbols; successful inference
    # therefore proves base-namespace interposition cannot satisfy the shim.
    add_library(xtbloom_openblas_decoy SHARED
      src/runtime/openblas_lp64_shim.c
    )
    set_target_properties(xtbloom_openblas_decoy PROPERTIES
      OUTPUT_NAME scipy_openblas
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/openblas-decoy"
    )
    xtbloom_add_cxx_test(xtbloom_wheel_openblas_isolation_test
      SOURCES tests/cpu_linalg_isolation_test.cpp
      LIBRARIES xtbloom_gfn2_cpu ${CMAKE_DL_LIBS}
      DEFINITIONS XTBLOOM_TEST_HAS_WHEEL_OPENBLAS=1
    )
    add_dependencies(
      xtbloom_wheel_openblas_isolation_test
      xtbloom_openblas_lp64_shim
      xtbloom_openblas_decoy
    )
    add_test(
      NAME xtbloom.cpu.wheel_openblas_isolation
      COMMAND xtbloom_wheel_openblas_isolation_test
    )
    set_tests_properties(xtbloom.cpu.wheel_openblas_isolation PROPERTIES
      ENVIRONMENT
        "XTBLOOM_TEST_OPENBLAS_DECOY=$<TARGET_FILE:xtbloom_openblas_decoy>"
    )
  endif()

  if(XTBLOOM_CPU_LINALG_RUNTIME)
    # Issue #217 investigation gate: pinned temperature-continuation evidence
    # for the separated Me4N+ / Cl- ion pair on the committed tmacl fixture.
    # Requires the real LP64 eigensolver because tmacl has 42 orbitals.
    xtbloom_add_cxx_test(xtbloom_scc_temperature_continuation_test LINALG_RUNTIME
      TEST_NAME xtbloom.gfn2.scc_temperature_continuation
      SOURCES tests/scc_temperature_continuation_test.cpp
      LIBRARIES xtbloom_gfn2_cpu Threads::Threads
      DEFINITIONS XTBLOOM_TMACL_FIXTURE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/inputs/tmacl.xyz"
    )

    # Issues #49/#50/#51: harnesses that drive the production CPU GFN2 SCC
    # driver through the pinned restricted and unrestricted corpora.
    # These are now passing acceptance gates:
    #   * xtbloom_scc_trace_capture drives one case sequentially and compares the
    #     complete closed-loop trajectory with the cpu_closed_loop_v1 profile;
    #   * xtbloom_scc_trace_batch_capture runs several cases in one ragged batch
    #     and proves each lane equals its sequential trajectory, with early
    #     convergence and an optional controlled per-system failure lane;
    #   * xtbloom_scc_trace_replay injects one golden mixed state and compares a
    #     single independently executed iteration (cuda/cpu replay profile).
    # They require the host-isolated LP64 runtime for the eigensolver, so they
    # are only registered when that runtime is present.
    xtbloom_add_cxx_test(xtbloom_scc_trace_capture
      SOURCES tests/scc_trace_capture.cpp
      LIBRARIES xtbloom_gfn2_cpu Threads::Threads
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )

    xtbloom_add_cxx_test(xtbloom_scc_trace_batch_capture
      SOURCES tests/scc_trace_batch_capture.cpp
      LIBRARIES xtbloom_gfn2_cpu Threads::Threads
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )

    xtbloom_add_cxx_test(xtbloom_scc_trace_replay
      SOURCES tests/scc_trace_replay.cpp
      LIBRARIES xtbloom_gfn2_cpu Threads::Threads
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )

    xtbloom_add_cxx_test(xtbloom_scc_trace_mixer
      SOURCES tests/scc_trace_mixer_replay.cpp
      LIBRARIES xtbloom_gfn2_cpu Threads::Threads
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )

    # Native ragged-batch structure test: early-convergence freezing, per-lane
    # status/iteration/flags, controlled per-system failure isolation, and
    # disjoint per-system output placement under the CPU driver.  Registered
    # in every CPU configuration so sanitizer builds cover ragged execution.
    xtbloom_add_cxx_test(xtbloom_scc_trace_harness_native_test LINALG_RUNTIME
      TEST_NAME xtbloom.gfn2.scc_trace_ragged_batch_native
      SOURCES tests/scc_trace_harness_native_test.cpp
      LIBRARIES xtbloom_gfn2_cpu Threads::Threads
      INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/tests
      DEFINITIONS XTBLOOM_SCC_TRACE_SPEC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces/specs"
    )

    # Sequential closed-loop gates keep the versioned restricted and
    # unrestricted contracts independently visible in CTest output.
    add_test(
      NAME xtbloom.gfn2.scc_trace_cpu_closed_loop
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/oracle/tblite_scc_trace/xtbloom_scc_cpu_trace.py
              --capture $<TARGET_FILE:xtbloom_scc_trace_capture>
              --corpus-dir ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces
              --work-dir ${CMAKE_CURRENT_BINARY_DIR}/scc-trace-capture
    )
    xtbloom_configure_linalg_runtime_test(
      xtbloom_scc_trace_capture xtbloom.gfn2.scc_trace_cpu_closed_loop
    )
    add_test(
      NAME xtbloom.gfn2.scc_trace_unrestricted_cpu_closed_loop
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/oracle/tblite_scc_trace/xtbloom_scc_cpu_trace.py
              --capture $<TARGET_FILE:xtbloom_scc_trace_capture>
              --corpus-dir ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces
              --work-dir ${CMAKE_CURRENT_BINARY_DIR}/scc-trace-unrestricted-capture
              --cases oh_radical
    )
    xtbloom_configure_linalg_runtime_test(
      xtbloom_scc_trace_capture xtbloom.gfn2.scc_trace_unrestricted_cpu_closed_loop
    )

    # Ragged batch gate: h3_plus (converges early), nenacl (slowest), and the
    # six-point-charge water dimer run in one heterogeneous batch and each lane
    # must equal its pinned sequential trajectory.  --poison 3 adds a controlled
    # preparation-failure lane that must not corrupt or suppress the peers.
    add_test(
      NAME xtbloom.gfn2.scc_trace_ragged_batch
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/oracle/tblite_scc_trace/xtbloom_scc_cpu_trace.py
              --batch-capture $<TARGET_FILE:xtbloom_scc_trace_batch_capture>
              --corpus-dir ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces
              --work-dir ${CMAKE_CURRENT_BINARY_DIR}/scc-trace-batch
              --batch-cases h3_plus nenacl water_dimer_6pc_hardness
    )
    xtbloom_configure_linalg_runtime_test(
      xtbloom_scc_trace_batch_capture xtbloom.gfn2.scc_trace_ragged_batch
    )
    add_test(
      NAME xtbloom.gfn2.scc_trace_mixed_spin_ragged_batch
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/oracle/tblite_scc_trace/xtbloom_scc_cpu_trace.py
              --batch-capture $<TARGET_FILE:xtbloom_scc_trace_batch_capture>
              --corpus-dir ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces
              --work-dir ${CMAKE_CURRENT_BINARY_DIR}/scc-trace-mixed-spin-batch
              --batch-cases h3_plus oh_radical nenacl
    )
    xtbloom_configure_linalg_runtime_test(
      xtbloom_scc_trace_batch_capture xtbloom.gfn2.scc_trace_mixed_spin_ragged_batch
    )

    # Single-iteration replay gate: every golden iteration replayed from its
    # injected mixed state must equal the pinned iteration snapshot.
    add_test(
      NAME xtbloom.gfn2.scc_trace_cpu_replay
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/oracle/tblite_scc_trace/xtbloom_scc_cpu_trace.py
              --replay $<TARGET_FILE:xtbloom_scc_trace_replay>
              --corpus-dir ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces
              --work-dir ${CMAKE_CURRENT_BINARY_DIR}/scc-trace-replay
              --replay-cases h3_plus nenacl water_dimer_6pc_hardness
    )
    xtbloom_configure_linalg_runtime_test(
      xtbloom_scc_trace_replay xtbloom.gfn2.scc_trace_cpu_replay
    )
    add_test(
      NAME xtbloom.gfn2.scc_trace_unrestricted_cpu_replay
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/oracle/tblite_scc_trace/xtbloom_scc_cpu_trace.py
              --replay $<TARGET_FILE:xtbloom_scc_trace_replay>
              --corpus-dir ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces
              --work-dir ${CMAKE_CURRENT_BINARY_DIR}/scc-trace-unrestricted-replay
              --replay-cases oh_radical
    )
    xtbloom_configure_linalg_runtime_test(
      xtbloom_scc_trace_replay xtbloom.gfn2.scc_trace_unrestricted_cpu_replay
    )

    # Independent Broyden mixer gate: replay the pinned golden residual
    # sequence through xtbloom's production mixer alone and check every state
    # transition reproduces the golden next mixed state.
    add_test(
      NAME xtbloom.gfn2.scc_trace_mixer_replay
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/oracle/tblite_scc_trace/xtbloom_scc_cpu_trace.py
              --mixer $<TARGET_FILE:xtbloom_scc_trace_mixer>
              --corpus-dir ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces
              --work-dir ${CMAKE_CURRENT_BINARY_DIR}/scc-trace-mixer
              --mixer-cases h3_plus nenacl water_dimer_6pc_hardness
    )
    xtbloom_configure_linalg_runtime_test(
      xtbloom_scc_trace_mixer xtbloom.gfn2.scc_trace_mixer_replay
    )
    add_test(
      NAME xtbloom.gfn2.scc_trace_unrestricted_mixer_replay
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tools/oracle/tblite_scc_trace/xtbloom_scc_cpu_trace.py
              --mixer $<TARGET_FILE:xtbloom_scc_trace_mixer>
              --corpus-dir ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces
              --work-dir ${CMAKE_CURRENT_BINARY_DIR}/scc-trace-unrestricted-mixer
              --mixer-cases oh_radical
    )
    xtbloom_configure_linalg_runtime_test(
      xtbloom_scc_trace_mixer xtbloom.gfn2.scc_trace_unrestricted_mixer_replay
    )

    # Issue #343 Phase 1: experimental SCC subspace-reuse diagnostic. Builds
    # the internal capture executable that drives the production CPU driver
    # and streams per-iteration H, C, eps, occupations, density, and timing.
    # tools/scc_reuse/scc_reuse_analyze.py consumes the stream. This is
    # investigation tooling, not a conformance gate.
    xtbloom_add_cxx_test(xtbloom_scc_reuse_capture
      SOURCES tools/scc_reuse/scc_reuse_capture.cpp
      LIBRARIES xtbloom_gfn2_cpu Threads::Threads
    )
    # The analyzer intentionally uses NumPy for stable dense linear algebra.
    # A bare native CMake environment guarantees only an interpreter, so never
    # register a test that will fail later merely because that interpreter has
    # no project dependencies. Required CI selects the locked project Python.
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
      RESULT_VARIABLE xtbloom_scc_reuse_numpy_status
      OUTPUT_QUIET
      ERROR_QUIET
    )
    if(xtbloom_scc_reuse_numpy_status EQUAL 0)
      add_test(
        NAME xtbloom.gfn2.scc_reuse_smoke
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/scc_reuse/smoke_test.py
                --capture $<TARGET_FILE:xtbloom_scc_reuse_capture>
                --spec ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces/specs/h3_plus.spec
                --analyzer ${CMAKE_CURRENT_SOURCE_DIR}/tools/scc_reuse/scc_reuse_analyze.py
      )
      xtbloom_configure_linalg_runtime_test(
        xtbloom_scc_reuse_capture xtbloom.gfn2.scc_reuse_smoke
      )
    else()
      message(STATUS
        "Skipping xtbloom.gfn2.scc_reuse_smoke: ${Python3_EXECUTABLE} cannot import NumPy"
      )
    endif()
  endif()

  xtbloom_add_cxx_test(xtbloom_parameters_header_test
    TEST_NAME xtbloom.parameters.header
    SOURCES tests/parameters/gfn2_header_test.cpp
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  )

  xtbloom_add_cxx_test(xtbloom_gfn1_parameters_header_test
    TEST_NAME xtbloom.parameters.gfn1_header
    SOURCES tests/parameters/gfn1_header_test.cpp
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  )

  xtbloom_add_cxx_test(xtbloom_gfn1_d3_parameters_header_test
    TEST_NAME xtbloom.parameters.gfn1_d3_header
    SOURCES tests/parameters/gfn1_d3_header_test.cpp
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  )

  add_test(
    NAME xtbloom.parameters.generated
    COMMAND ${Python3_EXECUTABLE} tools/parameters/generate_gfn2.py --check
  )
  add_test(
    NAME xtbloom.parameters.gfn1_generated
    COMMAND ${Python3_EXECUTABLE} tools/parameters/generate_gfn1.py --check
  )
  add_test(
    NAME xtbloom.parameters.gfn1_d3_generated
    COMMAND ${Python3_EXECUTABLE} tools/parameters/generate_gfn1_d3.py --check
  )
  add_test(
    NAME xtbloom.parameters.python
    COMMAND ${Python3_EXECUTABLE} -m unittest discover
            -s tests/parameters -p "test_*.py" -v
  )
  add_test(
    NAME xtbloom.conformance.manifest
    COMMAND ${Python3_EXECUTABLE} tools/conformance/xtbloom_conformance.py check
  )
  add_test(
    NAME xtbloom.conformance.gfn1_manifest
    COMMAND ${Python3_EXECUTABLE} tools/conformance/gfn1_conformance.py check
  )
  add_test(
    NAME xtbloom.conformance.tmacl_evidence
    COMMAND ${Python3_EXECUTABLE} tools/conformance/tmacl_evidence.py
  )
  add_test(
    NAME xtbloom.conformance.python
    COMMAND ${Python3_EXECUTABLE} -m unittest discover
            -s tests/conformance -p "test_*.py" -v
  )
  if(BUILD_SHARED_LIBS AND XTBLOOM_CPU_LINALG_RUNTIME)
    xtbloom_add_conformance_python_test(xtbloom.conformance.public_cpu LABELS "conformance;public-api"
      ARGS tools/conformance/xtbloom_public_api.py --library $<TARGET_FILE:xtbloom> --backend cpu --memory-mode host --actual-dir ${CMAKE_CURRENT_BINARY_DIR}/conformance/public-api
    )
    xtbloom_add_conformance_python_test(xtbloom.conformance.periodic_public_cpu LABELS "conformance;public-api;periodic"
      ARGS tools/conformance/xtbloom_public_api.py --manifest ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/periodic/manifest.json --library $<TARGET_FILE:xtbloom> --backend cpu --memory-mode host --actual-dir ${CMAKE_CURRENT_BINARY_DIR}/conformance/periodic-public-api
    )
    xtbloom_add_conformance_python_test(xtbloom.conformance.gfn1_public_cpu LABELS "conformance;public-api;gfn1"
      ARGS tools/conformance/xtbloom_public_api.py --manifest ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/gfn1/manifest.json --library $<TARGET_FILE:xtbloom> --backend cpu --memory-mode host --actual-dir ${CMAKE_CURRENT_BINARY_DIR}/conformance/gfn1-public-api
    )
    xtbloom_add_conformance_python_test(xtbloom.conformance.gfn1_spin2_public_cpu LABELS "conformance;public-api;gfn1"
      ARGS tools/conformance/gfn1_public_spin2.py --library $<TARGET_FILE:xtbloom>
    )
    xtbloom_add_conformance_python_test(xtbloom.conformance.invariants_cpu LABELS "conformance;public-api"
      ARGS tools/conformance/xtbloom_invariants.py --library $<TARGET_FILE:xtbloom> --backend cpu --memory-mode host
    )
    xtbloom_add_conformance_python_test(xtbloom.conformance.gfn1_invariants_cpu LABELS "conformance;public-api;gfn1"
      ARGS tools/conformance/xtbloom_invariants.py --manifest ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/gfn1/manifest.json --library $<TARGET_FILE:xtbloom> --backend cpu --memory-mode host
    )
    if(XTBLOOM_HAS_CUDA)
      foreach(memory_mode IN ITEMS host device mixed)
        if(memory_mode STREQUAL "host")
          set(gfn1_cuda_suffix "")
        else()
          set(gfn1_cuda_suffix "_${memory_mode}")
        endif()
        xtbloom_add_conformance_python_test(xtbloom.conformance.gfn1_public_cuda${gfn1_cuda_suffix} SKIP_UNAVAILABLE LABELS "conformance;public-api;gfn1;cuda"
          ARGS tools/conformance/xtbloom_public_api.py --manifest ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/gfn1/manifest.json --library $<TARGET_FILE:xtbloom> --backend cuda --memory-mode ${memory_mode} --actual-dir ${CMAKE_CURRENT_BINARY_DIR}/conformance/gfn1-public-api-cuda-${memory_mode} --skip-backend-unavailable
        )
        xtbloom_add_conformance_python_test(xtbloom.conformance.gfn1_invariants_cuda${gfn1_cuda_suffix} SKIP_UNAVAILABLE LABELS "conformance;public-api;gfn1;cuda"
          ARGS tools/conformance/xtbloom_invariants.py --manifest ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/gfn1/manifest.json --library $<TARGET_FILE:xtbloom> --backend cuda --memory-mode ${memory_mode} --skip-backend-unavailable
        )
        xtbloom_add_conformance_python_test(xtbloom.conformance.gfn1_spin2_public_cuda${gfn1_cuda_suffix} SKIP_UNAVAILABLE LABELS "conformance;public-api;gfn1;cuda"
          ARGS tools/conformance/gfn1_public_spin2.py --library $<TARGET_FILE:xtbloom> --backend cuda --memory-mode ${memory_mode} --skip-backend-unavailable
        )
      endforeach()
      unset(gfn1_cuda_suffix)
      foreach(memory_mode IN ITEMS host device mixed)
        if(memory_mode STREQUAL "host")
          set(periodic_cuda_suffix "")
        else()
          set(periodic_cuda_suffix "_${memory_mode}")
        endif()
        xtbloom_add_conformance_python_test(xtbloom.conformance.periodic_public_cuda${periodic_cuda_suffix} SKIP_UNAVAILABLE LABELS "conformance;public-api;periodic;cuda"
          ARGS tools/conformance/xtbloom_public_api.py --manifest ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/periodic/manifest.json --library $<TARGET_FILE:xtbloom> --backend cuda --memory-mode ${memory_mode} --actual-dir ${CMAKE_CURRENT_BINARY_DIR}/conformance/periodic-public-api-cuda-${memory_mode} --skip-backend-unavailable
        )
      endforeach()
      unset(periodic_cuda_suffix)
      xtbloom_add_conformance_python_test(xtbloom.conformance.public_cuda SKIP_UNAVAILABLE LABELS "conformance;public-api"
        ARGS tools/conformance/xtbloom_public_api.py --library $<TARGET_FILE:xtbloom> --backend cuda --memory-mode host --actual-dir ${CMAKE_CURRENT_BINARY_DIR}/conformance/public-api --skip-backend-unavailable
      )
      xtbloom_add_conformance_python_test(xtbloom.conformance.invariants_cuda SKIP_UNAVAILABLE LABELS "conformance;public-api"
        ARGS tools/conformance/xtbloom_invariants.py --library $<TARGET_FILE:xtbloom> --backend cuda --memory-mode host --skip-backend-unavailable
      )
      foreach(memory_mode IN ITEMS device mixed)
        xtbloom_add_conformance_python_test(xtbloom.conformance.public_cuda_${memory_mode} SKIP_UNAVAILABLE LABELS "conformance;public-api"
          ARGS tools/conformance/xtbloom_public_api.py --library $<TARGET_FILE:xtbloom> --backend cuda --memory-mode ${memory_mode} --actual-dir ${CMAKE_CURRENT_BINARY_DIR}/conformance/public-api --skip-backend-unavailable
        )
        xtbloom_add_conformance_python_test(xtbloom.conformance.invariants_cuda_${memory_mode} SKIP_UNAVAILABLE LABELS "conformance;public-api"
          ARGS tools/conformance/xtbloom_invariants.py --library $<TARGET_FILE:xtbloom> --backend cuda --memory-mode ${memory_mode} --skip-backend-unavailable
        )
      endforeach()
    endif()
  endif()
  add_test(
    NAME xtbloom.licensing
    COMMAND ${Python3_EXECUTABLE} tools/licensing/check_licenses.py
            --source-root ${CMAKE_CURRENT_SOURCE_DIR}
  )
  add_test(
    NAME xtbloom.licensing_unit
    COMMAND ${Python3_EXECUTABLE} -m unittest discover
            -s tests/licensing -p "test_*.py" -v
  )
  add_test(
    NAME xtbloom.oracle.tblite_observer_patch
    COMMAND ${Python3_EXECUTABLE} -m unittest discover
            -s tests/oracle -p "test_*.py" -v
  )
  add_test(
    NAME xtbloom.oracle.scc_corpus
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/oracle/tblite_scc_trace/generate_scc_corpus.py
            --source-root ${CMAKE_CURRENT_SOURCE_DIR}
            --corpus-dir ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces
            --check
  )
  set_tests_properties(xtbloom.oracle.scc_corpus PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    LABELS "conformance;oracle"
  )
  add_test(
    NAME xtbloom.oracle.scc_corpus_v2
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/oracle/tblite_scc_trace/generate_unrestricted_scc_corpus.py
            --source-root ${CMAKE_CURRENT_SOURCE_DIR}
            --corpus-dir ${CMAKE_CURRENT_SOURCE_DIR}/data/conformance/scc-traces
            --check
  )
  set_tests_properties(xtbloom.oracle.scc_corpus_v2 PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    LABELS "conformance;oracle"
  )
  set_tests_properties(
    xtbloom.parameters.generated
    xtbloom.parameters.gfn1_generated
    xtbloom.parameters.gfn1_d3_generated
    xtbloom.parameters.python
    xtbloom.licensing
    xtbloom.licensing_unit
    xtbloom.conformance.manifest
    xtbloom.conformance.gfn1_manifest
    xtbloom.conformance.tmacl_evidence
    xtbloom.conformance.python
    xtbloom.oracle.tblite_observer_patch
    PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  )
