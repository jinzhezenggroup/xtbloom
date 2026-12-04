# PyTorch integration extension (LibTorch Stable ABI) build and stubbing.
# Included from the root CMakeLists.txt.

# ----------------------------------------------------------------------------#
# PyTorch integration extension (LibTorch Stable ABI).
#
# src/bindings/torch/xtbloom_torch_ext.cpp binds torch tensors directly to
# the public xtbloom C ABI.  It is compiled against the vendored stable-ABI
# headers (cmake/3rdparty/torch-stable, see its README) and linked against a
# build-time-only platform stub, so building the extension never downloads or
# depends on a torch install.
#
# The stub has the real runtime identity (ELF SONAME, Mach-O install name, or
# PE DLL/import-library name) and defines exactly the stable symbols the
# extension references.  The shipped binary therefore binds to the Torch
# runtime the Python layer imports first; the stub is never installed.  Each
# platform retains strict undefined-symbol linking so header/version drift
# that introduces an unstubbed symbol fails the build.
set(XTBLOOM_HAS_TORCH_EXT OFF)
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" XTBLOOM_SYSTEM_PROCESSOR_LOWER)
set(XTBLOOM_TORCH_PLATFORM_SUPPORTED OFF)
set(XTBLOOM_TORCH_RUNTIME_NAME "")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(XTBLOOM_TORCH_PLATFORM_SUPPORTED ON)
  set(XTBLOOM_TORCH_RUNTIME_NAME "libtorch_cpu.so")
elseif(APPLE AND XTBLOOM_SYSTEM_PROCESSOR_LOWER MATCHES "^(arm64|aarch64)$")
  # PyTorch 2.10+ publishes supported macOS wheels only for Apple Silicon.
  set(XTBLOOM_TORCH_PLATFORM_SUPPORTED ON)
  set(XTBLOOM_TORCH_RUNTIME_NAME "@rpath/libtorch_cpu.dylib")
elseif(WIN32 AND XTBLOOM_SYSTEM_PROCESSOR_LOWER MATCHES "^(amd64|x86_64|x64)$")
  # PyTorch 2.10+ publishes supported Windows wheels only for AMD64.
  set(XTBLOOM_TORCH_PLATFORM_SUPPORTED ON)
  set(XTBLOOM_TORCH_RUNTIME_NAME "torch_cpu.dll")
endif()

if(XTBLOOM_ENABLE_TORCH_EXT)
  if(NOT XTBLOOM_TORCH_PLATFORM_SUPPORTED)
    message(STATUS
      "xtbloom PyTorch extension disabled: no supported Torch >=2.10 runtime "
      "is published for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}")
  else()
    set(XTBLOOM_TORCH_STABLE_DIR
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/3rdparty/torch-stable")
    set(XTBLOOM_TORCH_STABLE_INCLUDE "${XTBLOOM_TORCH_STABLE_DIR}/include")
    if(NOT EXISTS "${XTBLOOM_TORCH_STABLE_INCLUDE}/torch/csrc/stable/library.h")
      message(FATAL_ERROR
        "vendored torch stable headers missing; regenerate with "
        "tools/torch_stable_vendor.py")
    endif()
    if(NOT EXISTS "${XTBLOOM_TORCH_STABLE_DIR}/aoti_symbols.txt")
      message(FATAL_ERROR
        "missing ${XTBLOOM_TORCH_STABLE_DIR}/aoti_symbols.txt")
    endif()

    # Generate the build-time stub source: one C-linkage abort() per required
    # symbol.  Signatures are irrelevant because the stub is only consumed by
    # the linker (name-based C linkage); the real libtorch_cpu.so provides the
    # actual ABI at runtime.
    set(XTBLOOM_TORCH_STUB_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/torch_stub")
    file(MAKE_DIRECTORY "${XTBLOOM_TORCH_STUB_DIR}")
    set(XTBLOOM_TORCH_STUB_C "${XTBLOOM_TORCH_STUB_DIR}/torch_cpu_stub.c")
    file(WRITE "${XTBLOOM_TORCH_STUB_C}"
      "/* Build-time-only stub for the LibTorch Stable ABI.\n"
      " * Provides the exact aoti_torch_* / torch_* stable symbols the\n"
      " * extension references so xtbloom_torch_ext can link without a torch\n"
      " * install. Never installed; the shipped extension binds to the real\n"
      " * ${XTBLOOM_TORCH_RUNTIME_NAME} at runtime. Generated from\n"
      " * cmake/3rdparty/torch-stable/aoti_symbols.txt.\n"
      " */\n"
      "#include <stdlib.h>\n"
    )
    file(STRINGS "${XTBLOOM_TORCH_STABLE_DIR}/aoti_symbols.txt"
      XTBLOOM_TORCH_SYMBOLS)
    foreach(_xtbloom_torch_symbol IN LISTS XTBLOOM_TORCH_SYMBOLS)
      string(STRIP "${_xtbloom_torch_symbol}" _xtbloom_torch_symbol)
      if(_xtbloom_torch_symbol STREQUAL "")
        continue()
      endif()
      file(APPEND "${XTBLOOM_TORCH_STUB_C}"
        "void ${_xtbloom_torch_symbol}(void) { abort(); }\n")
    endforeach()

    add_library(xtbloom_torch_stub SHARED "${XTBLOOM_TORCH_STUB_C}")
    set_target_properties(xtbloom_torch_stub PROPERTIES
      OUTPUT_NAME torch_cpu
      C_STANDARD 11
      ARCHIVE_OUTPUT_DIRECTORY "${XTBLOOM_TORCH_STUB_DIR}"
      LIBRARY_OUTPUT_DIRECTORY "${XTBLOOM_TORCH_STUB_DIR}"
      RUNTIME_OUTPUT_DIRECTORY "${XTBLOOM_TORCH_STUB_DIR}"
    )
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      set_target_properties(xtbloom_torch_stub PROPERTIES
        # Same SONAME as the real Torch library.
        LINK_FLAGS "-Wl,-soname,libtorch_cpu.so"
      )
    elseif(APPLE)
      set_target_properties(xtbloom_torch_stub PROPERTIES
        # Match the official wheel's LC_ID_DYLIB exactly.  The extension has
        # no LC_RPATH of its own and reuses Torch's already-loaded image.
        INSTALL_NAME_DIR "@rpath"
        BUILD_WITH_INSTALL_NAME_DIR TRUE
        MACOSX_RPATH TRUE
      )
    elseif(WIN32)
      # Generate torch_cpu.dll plus its architecture-correct torch_cpu.lib.
      # Only the import library participates in the extension link; neither
      # artifact is installed or copied into a distribution.
      set_target_properties(xtbloom_torch_stub PROPERTIES
        PREFIX ""
        WINDOWS_EXPORT_ALL_SYMBOLS TRUE
      )
    endif()

    add_library(xtbloom_torch_ext SHARED
      "${CMAKE_CURRENT_SOURCE_DIR}/src/bindings/torch/xtbloom_torch_ext.cpp"
    )
    set_target_properties(xtbloom_torch_ext PROPERTIES
      OUTPUT_NAME xtbloom_torch_ext
      CXX_VISIBILITY_PRESET hidden
      VISIBILITY_INLINES_HIDDEN YES
      # The stub lives next to the built extension in the build tree; never let
      # RPATH/RUNPATH discover it at runtime.
      SKIP_BUILD_RPATH TRUE
      INSTALL_RPATH ""
    )
    if(WIN32)
      # A Windows SHARED target needs one exported symbol; the existing anchor
      # is the only external definition and is also used to find the DLL's own
      # directory at runtime.
      set_target_properties(xtbloom_torch_ext PROPERTIES
        PREFIX ""
        WINDOWS_EXPORT_ALL_SYMBOLS TRUE
      )
    endif()
    target_include_directories(xtbloom_torch_ext PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${XTBLOOM_TORCH_STABLE_INCLUDE}"
    )
    target_link_libraries(xtbloom_torch_ext PRIVATE
      xtbloom_torch_stub
      ${CMAKE_DL_LIBS}
      Threads::Threads
    )
    target_compile_features(xtbloom_torch_ext PRIVATE cxx_std_17)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      target_link_options(xtbloom_torch_ext PRIVATE "-Wl,-z,defs")
    elseif(APPLE)
      target_link_options(xtbloom_torch_ext PRIVATE "-Wl,-undefined,error")
    endif()
    install(TARGETS xtbloom_torch_ext
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    set(XTBLOOM_HAS_TORCH_EXT ON)
    message(STATUS
      "xtbloom PyTorch stable-ABI extension: enabled for "
      "${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR} "
      "(vendored headers + build-only ${XTBLOOM_TORCH_RUNTIME_NAME} stub)")
  endif()
else()
  message(STATUS "xtbloom PyTorch extension disabled: XTBLOOM_ENABLE_TORCH_EXT=OFF")
endif()
