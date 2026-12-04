"""Low-level :mod:`ctypes` binding to the xTBloom public C ABI.

Structure layouts and public ABI constants are imported from
:mod:`xtbloom._abi_types` (the single source of truth shared with repository
conformance and ABI verification tools) while keeping the shipped wheel
self-contained. This module knows nothing about molecules or batches; it
re-exports the C structure mirrors and owns shared-library discovery, symbol
signatures, and the thin checked wrappers used by :mod:`xtbloom.interface`.

Units follow the C ABI: positions in bohr, energies in Hartree, forces in
Hartree/bohr, charges and external point-charge values in elementary-charge
units. Electronic temperatures in the ``xtbloom_compute_options_t`` are
``k_B * T`` in Hartree.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import os
import sys
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ._abi_types import (
    API_VERSION,
    BACKEND_AUTO,
    BACKEND_CPU,
    BACKEND_CUDA,
    BACKEND_ROCM,
    COMPUTE_ATOMIC_CHARGES,
    COMPUTE_DIPOLE_MOMENTS,
    COMPUTE_ENERGY,
    COMPUTE_FORCES,
    COMPUTE_POINT_CHARGE_FORCES,
    COMPUTE_STRAIN_DERIVATIVES,
    DEFAULT_ELECTRONIC_TEMPERATURE,
    DEFAULT_SCC_MIXER_DAMPING,
    DEFAULT_SCC_MIXER_HISTORY,
    DETERMINISM_DEFAULT,
    DETERMINISM_REPRODUCIBLE,
    DLPACK_DEVICE_CPU,
    DLPACK_DEVICE_CUDA,
    DLPACK_DTYPE_BFLOAT,
    DLPACK_DTYPE_BOOL,
    DLPACK_DTYPE_FLOAT,
    DLPACK_DTYPE_INT,
    DLPACK_DTYPE_UINT,
    DLPACK_MAX_NDIM,
    GFN2_SCC_STATE_SCHEMA_REDUCED_V1,
    INTERACTION_ALPB_SOLVATION,
    INTERACTION_ATOMIC_POTENTIAL_GRID,
    INTERACTION_D3_DISPERSION,
    INTERACTION_D4_VARIANT_DISPERSION,
    INTERACTION_DDX_SOLVATION,
    INTERACTION_ELECTRIC_FIELD,
    INTERACTION_ELECTRIC_FIELD_GRADIENT,
    INTERACTION_GB_SOLVATION,
    INTERACTION_GBE_SOLVATION,
    INTERACTION_GBSA_SOLVATION,
    INTERACTION_HALOGEN_BOND,
    INTERACTION_NONE,
    INTERACTION_POINT_CHARGES_MULTIPOLE,
    KELVIN_TO_HARTREE,
    MAX_SCC_MIXER_HISTORY,
    MEMORY_CUDA_DEVICE,
    MEMORY_HOST,
    MEMORY_ROCM_DEVICE,
    MODEL_GFN1_XTB,
    MODEL_GFN2_XTB,
    PERIODIC_AXES_NONE,
    PERIODIC_AXES_XYZ,
    PERIODIC_AXIS_X,
    PERIODIC_AXIS_Y,
    PERIODIC_AXIS_Z,
    REQUEST_COMPLETE,
    REQUEST_IDLE,
    REQUEST_PENDING,
    RESULT_DIPOLE_MOMENTS,
    RESULT_FORCES_EXCLUDE_EXTERNAL_OPERATOR_DERIVATIVES,
    RESULT_STRAIN_DERIVATIVES,
    SCC_MIXER_MODIFIED_BROYDEN,
    SCC_START_FRESH,
    SCC_START_WARM,
    STATUS_ALLOCATION_FAILED,
    STATUS_BACKEND_UNAVAILABLE,
    STATUS_EIGENSOLVER_FAILED,
    STATUS_INTERNAL_ERROR,
    STATUS_INVALID_ARGUMENT,
    STATUS_NOT_IMPLEMENTED,
    STATUS_NOT_SUPPORTED,
    STATUS_SCC_NOT_CONVERGED,
    STATUS_SUCCESS,
    Batch,
    BatchResult,
    Buffer,
    ComputeOptions,
    ConstBuffer,
    ContextOptions,
    DlpackView,
    Gfn2SccObservation,
    Gfn2SccStateExport,
    Gfn2SccStateInfo,
    Gfn2SccStateView,
    Interaction,
    RequestInfo,
    ResultOwnerOptions,
    WorkspaceQuery,
)
from .exceptions import XTBloomRuntimeError

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence
    from types import ModuleType

_cuda_driver_handle: ctypes.CDLL | None = None


# --- Shared-library discovery -------------------------------------------------


def _installed_package_library() -> Path | None:
    """Locate ``libxtbloom`` installed next to the Python package inside a wheel.

    With ``wheel.install-dir = "xtbloom"`` the CMake install step drops the
    versioned shared object plus symlinks into ``xtbloom/lib``. We glob so a
    wheel that flattened the SONAME symlink still resolves, and we accept the
    platform-specific file naming (ELF ``libxtbloom.so*``, macOS
    ``libxtbloom.dylib``, Windows ``xtbloom.dll``).
    """
    package_dir = Path(__file__).resolve().parent
    candidates: list[Path] = []
    # CMake installs runtime DLLs into ``bin`` on Windows and shared libraries
    # into ``lib`` on POSIX platforms.  Search both locations so the binding
    # follows the platform's standard install layout.
    for runtime_dir in (
        package_dir / "lib",
        package_dir / "lib64",
        package_dir / "bin",
    ):
        candidates.extend(sorted(runtime_dir.glob("libxtbloom.so*")))
        candidates.extend(sorted(runtime_dir.glob("libxtbloom.dylib*")))
        candidates.extend(sorted(runtime_dir.glob("xtbloom.dll")))
    return candidates[0] if candidates else None


def library_path() -> str | Path:
    """Return the path to the xTBloom shared library.

    Resolution order:

    1. ``XTBLOOM_LIBRARY`` environment variable (explicit override).
    2. The ``lib`` directory shipped inside the installed package/wheel.
    3. A ``ctypes`` platform lookup of ``xtbloom`` (system installation).

    Raises
    ------
    XTBloomRuntimeError
        when no shared library can be found.
    """
    explicit = os.environ.get("XTBLOOM_LIBRARY")
    candidates: list[str | Path] = []
    if explicit:
        candidates.append(explicit)
    bundled = _installed_package_library()
    if bundled is not None:
        candidates.append(bundled)
    for candidate in candidates:
        path = Path(candidate)
        if path.is_file():
            return path.resolve()

    # ``find_library`` normally returns a loader name such as
    # ``libxtbloom.so.0``, not an absolute filesystem path.  Passing that name
    # directly to ctypes preserves the documented system-install fallback.
    system_library = ctypes.util.find_library("xtbloom")
    if system_library:
        return system_library

    raise XTBloomRuntimeError(
        "cannot locate the xTBloom shared library; set XTBLOOM_LIBRARY or build "
        "the package with scikit-build-core so libxtbloom is bundled"
    )


def _configure_pyodide_openblas_paths(path: str | Path) -> None:
    """Publish exact private WebAssembly provider paths to the native loader.

    Emscripten has neither ``dladdr``-based sibling discovery nor isolated
    dynamic-linker namespaces. The repaired wheel layout is authoritative: one
    adapter lives beside ``libxtbloom`` and one content-qualified provider
    lives in auditwheel's top-level ``xtbloom.libs`` directory. These internal
    environment values are overwritten from installed paths on every first
    load, so user-supplied generic OpenBLAS names cannot become a fallback.
    """
    if sys.platform != "emscripten":
        return
    library = Path(path)
    if not library.is_absolute() or not library.is_file():
        raise XTBloomRuntimeError(
            "Pyodide requires the bundled xTBloom library at an absolute path"
        )
    adapter = library.parent / "libxtbloom_pyodide_lapacke.so"
    provider_dir = Path(__file__).resolve().parent.parent / "xtbloom.libs"
    providers = sorted(provider_dir.glob("libxtbloom_openblas-*.so"))
    if not adapter.is_file():
        raise XTBloomRuntimeError(
            f"private Pyodide LAPACKE adapter is missing: {adapter}"
        )
    if len(providers) != 1 or not providers[0].is_file():
        raise XTBloomRuntimeError(
            f"private Pyodide OpenBLAS provider is missing or ambiguous: {providers}"
        )
    os.environ["XTBLOOM_PYODIDE_LAPACKE_SHIM"] = str(adapter.resolve())
    os.environ["XTBLOOM_PYODIDE_OPENBLAS"] = str(providers[0].resolve())


def _configure_library(library: ctypes.CDLL) -> None:
    """Declare every C symbol signature the Python package calls."""
    library.xtbloom_get_last_error.argtypes = []
    library.xtbloom_get_last_error.restype = ctypes.c_char_p
    library.xtbloom_version_string.argtypes = []
    library.xtbloom_version_string.restype = ctypes.c_char_p
    library.xtbloom_status_string.argtypes = [ctypes.c_int32]
    library.xtbloom_status_string.restype = ctypes.c_char_p
    library.xtbloom_context_options_init.argtypes = [
        ctypes.POINTER(ContextOptions),
        ctypes.c_size_t,
    ]
    library.xtbloom_context_options_init.restype = ctypes.c_int32
    library.xtbloom_batch_init.argtypes = [ctypes.POINTER(Batch), ctypes.c_size_t]
    library.xtbloom_batch_init.restype = ctypes.c_int32
    library.xtbloom_compute_options_init.argtypes = [
        ctypes.POINTER(ComputeOptions),
        ctypes.c_size_t,
    ]
    library.xtbloom_compute_options_init.restype = ctypes.c_int32
    library.xtbloom_batch_result_init.argtypes = [
        ctypes.POINTER(BatchResult),
        ctypes.c_size_t,
    ]
    library.xtbloom_batch_result_init.restype = ctypes.c_int32
    library.xtbloom_workspace_query_init.argtypes = [
        ctypes.POINTER(WorkspaceQuery),
        ctypes.c_size_t,
    ]
    library.xtbloom_workspace_query_init.restype = ctypes.c_int32
    library.xtbloom_result_owner_options_init.argtypes = [
        ctypes.POINTER(ResultOwnerOptions),
        ctypes.c_size_t,
    ]
    library.xtbloom_result_owner_options_init.restype = ctypes.c_int32
    library.xtbloom_result_owner_create.argtypes = [
        ctypes.POINTER(ResultOwnerOptions),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.xtbloom_result_owner_create.restype = ctypes.c_int32
    library.xtbloom_result_owner_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Buffer),
    ]
    library.xtbloom_result_owner_buffer.restype = ctypes.c_int32
    library.xtbloom_result_owner_retain.argtypes = [ctypes.c_void_p]
    library.xtbloom_result_owner_retain.restype = None
    library.xtbloom_result_owner_release.argtypes = [ctypes.c_void_p]
    library.xtbloom_result_owner_release.restype = None
    library.xtbloom_result_owner_export_dltensor.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(DlpackView),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.xtbloom_result_owner_export_dltensor.restype = ctypes.c_int32
    library.xtbloom_plan_create.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Batch),
        ctypes.POINTER(ComputeOptions),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.xtbloom_plan_create.restype = ctypes.c_int32
    library.xtbloom_plan_destroy.argtypes = [ctypes.c_void_p]
    library.xtbloom_plan_destroy.restype = None
    library.xtbloom_plan_query_workspace.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(WorkspaceQuery),
    ]
    library.xtbloom_plan_query_workspace.restype = ctypes.c_int32
    library.xtbloom_plan_compute.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Batch),
        ctypes.POINTER(ComputeOptions),
        ctypes.POINTER(BatchResult),
    ]
    library.xtbloom_plan_compute.restype = ctypes.c_int32
    library.xtbloom_context_create.argtypes = [
        ctypes.POINTER(ContextOptions),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.xtbloom_context_create.restype = ctypes.c_int32
    library.xtbloom_context_destroy.argtypes = [ctypes.c_void_p]
    library.xtbloom_context_destroy.restype = None
    library.xtbloom_context_get_backend.argtypes = [ctypes.c_void_p]
    library.xtbloom_context_get_backend.restype = ctypes.c_int32
    library.xtbloom_context_get_device_id.argtypes = [ctypes.c_void_p]
    library.xtbloom_context_get_device_id.restype = ctypes.c_int32
    library.xtbloom_compute.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Batch),
        ctypes.POINTER(ComputeOptions),
        ctypes.POINTER(BatchResult),
    ]
    library.xtbloom_compute.restype = ctypes.c_int32
    _configure_request_api(library)
    _configure_gfn2_scc_api(library)


_REQUEST_API_SYMBOLS = (
    "xtbloom_request_info_init",
    "xtbloom_request_create",
    "xtbloom_compute_enqueue",
    "xtbloom_plan_compute_enqueue",
    "xtbloom_request_query",
    "xtbloom_request_wait",
    "xtbloom_request_get_error",
    "xtbloom_request_destroy",
)
_REQUEST_API_AVAILABILITY: weakref.WeakKeyDictionary[object, bool] = (
    weakref.WeakKeyDictionary()
)
_COMPUTE_OPTIONS_V3_AVAILABILITY: weakref.WeakKeyDictionary[object, bool] = (
    weakref.WeakKeyDictionary()
)


def _probe_compute_options_v3(library: ctypes.CDLL) -> bool:
    """Detect whether the selected core initializes the complete ABI-v3 suffix.

    Future-larger structures are accepted by older cores, so a successful init
    does not itself prove support. A sentinel-filled suffix distinguishes an
    older 56-byte initializer from the frozen V3 defaults without requiring a
    new public symbol.
    """
    options = ComputeOptions()
    ctypes.memset(ctypes.byref(options), 0xA5, ctypes.sizeof(options))
    status = library.xtbloom_compute_options_init(
        ctypes.byref(options), ctypes.sizeof(options)
    )
    if status != STATUS_SUCCESS:
        raise XTBloomRuntimeError(
            "xtbloom_compute_options_init failed while probing ABI-v3 support",
            status,
        )
    available = (
        options.scc_mixer == SCC_MIXER_MODIFIED_BROYDEN
        and options.scc_mixer_history == DEFAULT_SCC_MIXER_HISTORY
        and options.scc_mixer_damping == DEFAULT_SCC_MIXER_DAMPING
        and options.determinism == DETERMINISM_DEFAULT
        and options.reserved_v3 == 0
    )
    _COMPUTE_OPTIONS_V3_AVAILABILITY[library] = available
    return available


def compute_options_v3_available(library: ctypes.CDLL | None = None) -> bool:
    """Return whether the resolved core supports the complete options V3 suffix."""
    handle = load_library() if library is None else library
    return _COMPUTE_OPTIONS_V3_AVAILABILITY.get(handle, False)


def require_compute_options_v3(
    scc_mixer: int,
    scc_mixer_history: int,
    scc_mixer_damping: float,
    determinism: int,
    library: ctypes.CDLL | None = None,
) -> None:
    """Fail closed when an older core would ignore a nondefault V3 policy."""
    if (
        scc_mixer == SCC_MIXER_MODIFIED_BROYDEN
        and scc_mixer_history == DEFAULT_SCC_MIXER_HISTORY
        and scc_mixer_damping == DEFAULT_SCC_MIXER_DAMPING
        and determinism == DETERMINISM_DEFAULT
    ):
        return
    handle = load_library() if library is None else library
    if not compute_options_v3_available(handle):
        raise XTBloomRuntimeError(
            "the loaded xTBloom core does not support compute-options ABI v3; "
            "nondefault scc_mixer_history, scc_mixer_damping, or determinism "
            "would be ignored"
        )


def _configure_request_api(library: ctypes.CDLL) -> bool:
    """Configure the additive request ABI when the loaded library provides it.

    ``XTBLOOM_LIBRARY`` may intentionally select an older ABI-compatible core
    library. Such a library remains usable through the synchronous API when it
    exports none of the additive request symbols. A partial symbol group,
    however, identifies an incompatible or damaged installation and is rejected
    before any request operation can observe mismatched semantics.
    """
    missing = [name for name in _REQUEST_API_SYMBOLS if not hasattr(library, name)]

    if len(missing) == len(_REQUEST_API_SYMBOLS):
        _REQUEST_API_AVAILABILITY[library] = False
        return False
    if missing:
        missing_list = ", ".join(missing)
        raise XTBloomRuntimeError(
            "incompatible xtbloom shared library: the request ABI symbol group "
            f"is incomplete; missing {missing_list}"
        )

    symbols: dict[str, Any] = {
        name: getattr(library, name) for name in _REQUEST_API_SYMBOLS
    }
    symbols["xtbloom_request_info_init"].argtypes = [
        ctypes.POINTER(RequestInfo),
        ctypes.c_size_t,
    ]
    symbols["xtbloom_request_info_init"].restype = ctypes.c_int32
    symbols["xtbloom_request_create"].argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    symbols["xtbloom_request_create"].restype = ctypes.c_int32
    for name in ("xtbloom_compute_enqueue", "xtbloom_plan_compute_enqueue"):
        symbols[name].argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(Batch),
            ctypes.POINTER(ComputeOptions),
            ctypes.POINTER(BatchResult),
            ctypes.c_void_p,
        ]
        symbols[name].restype = ctypes.c_int32
    for name in ("xtbloom_request_query", "xtbloom_request_wait"):
        symbols[name].argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(RequestInfo),
        ]
        symbols[name].restype = ctypes.c_int32
    symbols["xtbloom_request_get_error"].argtypes = [ctypes.c_void_p]
    symbols["xtbloom_request_get_error"].restype = ctypes.c_char_p
    symbols["xtbloom_request_destroy"].argtypes = [ctypes.c_void_p]
    symbols["xtbloom_request_destroy"].restype = None
    _REQUEST_API_AVAILABILITY[library] = True
    return True


def request_api_available(library: ctypes.CDLL | None = None) -> bool:
    """Return whether the resolved native library has the complete request ABI."""
    handle = load_library() if library is None else library
    return _REQUEST_API_AVAILABILITY.get(handle, False)


_GFN2_SCC_API_SYMBOLS = (
    "xtbloom_gfn2_scc_state_info_init",
    "xtbloom_gfn2_scc_state_view_init",
    "xtbloom_gfn2_scc_state_export_init",
    "xtbloom_gfn2_scc_observation_init",
    "xtbloom_gfn2_scc_query_state_info",
    "xtbloom_compute_gfn2_scc",
)
_GFN2_SCC_API_AVAILABILITY: weakref.WeakKeyDictionary[object, bool] = (
    weakref.WeakKeyDictionary()
)


def _configure_gfn2_scc_api(library: ctypes.CDLL) -> bool:
    """Configure the additive GFN2 SCC initial-state ABI when available.

    Older ABI-compatible core libraries loaded through ``XTBLOOM_LIBRARY``
    remain usable for synchronous ``xtbloom_compute`` when the entire additive
    group is absent, whereas partial symbol availability fails closed.
    """
    missing = [name for name in _GFN2_SCC_API_SYMBOLS if not hasattr(library, name)]
    if len(missing) == len(_GFN2_SCC_API_SYMBOLS):
        _GFN2_SCC_API_AVAILABILITY[library] = False
        return False
    if missing:
        missing_list = ", ".join(missing)
        raise XTBloomRuntimeError(
            "incompatible xtbloom shared library: the GFN2 SCC state ABI symbol "
            f"group is incomplete; missing {missing_list}"
        )

    symbols: dict[str, Any] = {
        name: getattr(library, name) for name in _GFN2_SCC_API_SYMBOLS
    }
    symbols["xtbloom_gfn2_scc_state_info_init"].argtypes = [
        ctypes.POINTER(Gfn2SccStateInfo),
        ctypes.c_size_t,
    ]
    symbols["xtbloom_gfn2_scc_state_info_init"].restype = ctypes.c_int32
    symbols["xtbloom_gfn2_scc_state_view_init"].argtypes = [
        ctypes.POINTER(Gfn2SccStateView),
        ctypes.c_size_t,
    ]
    symbols["xtbloom_gfn2_scc_state_view_init"].restype = ctypes.c_int32
    symbols["xtbloom_gfn2_scc_state_export_init"].argtypes = [
        ctypes.POINTER(Gfn2SccStateExport),
        ctypes.c_size_t,
    ]
    symbols["xtbloom_gfn2_scc_state_export_init"].restype = ctypes.c_int32
    symbols["xtbloom_gfn2_scc_observation_init"].argtypes = [
        ctypes.POINTER(Gfn2SccObservation),
        ctypes.c_size_t,
    ]
    symbols["xtbloom_gfn2_scc_observation_init"].restype = ctypes.c_int32
    symbols["xtbloom_gfn2_scc_query_state_info"].argtypes = [
        ctypes.POINTER(Batch),
        ctypes.POINTER(ComputeOptions),
        ctypes.POINTER(Gfn2SccStateInfo),
        Buffer,
        Buffer,
        Buffer,
    ]
    symbols["xtbloom_gfn2_scc_query_state_info"].restype = ctypes.c_int32
    symbols["xtbloom_compute_gfn2_scc"].argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Batch),
        ctypes.POINTER(ComputeOptions),
        ctypes.POINTER(Gfn2SccStateView),
        ctypes.POINTER(BatchResult),
        ctypes.POINTER(Gfn2SccStateExport),
        ctypes.POINTER(Gfn2SccObservation),
    ]
    symbols["xtbloom_compute_gfn2_scc"].restype = ctypes.c_int32
    _GFN2_SCC_API_AVAILABILITY[library] = True
    return True


def gfn2_scc_api_available(library: ctypes.CDLL | None = None) -> bool:
    """Return whether the resolved library exposes the GFN2 SCC state ABI."""
    handle = load_library() if library is None else library
    return _GFN2_SCC_API_AVAILABILITY.get(handle, False)


def require_gfn2_scc_api(library: ctypes.CDLL | None = None) -> ctypes.CDLL:
    """Return the library handle or fail closed if GFN2 SCC symbols are absent."""
    handle = load_library() if library is None else library
    if not gfn2_scc_api_available(handle):
        raise XTBloomRuntimeError(
            "the loaded xTBloom core does not support GFN2 SCC initial-state "
            "transactions",
            STATUS_NOT_SUPPORTED,
        )
    return handle


_lib: ctypes.CDLL | None = None
_dll_directory_handles: list = []


def _runtime_search_dirs() -> list[Path]:
    """Return directories that may contain xTBloom's optional host runtimes.

    The CUDA host-API shims and CPU eigensolver resolve their providers by
    SONAME. Those providers live in optional ``mkl``/``nvidia-*`` packages, an
    installed CUDA toolkit. Linux wheels carry their CPU OpenBLAS provider in a
    private auditwheel-managed dependency closure, while native installs let
    the C++ runtime discover a compatible system OpenBLAS directly. Collecting
    the remaining provider locations lets the package register their SONAMEs
    before libxtbloom is loaded without forcing users to set ``LD_LIBRARY_PATH``
    (or ``PATH`` on Windows).
    """
    dirs: list[Path] = []

    site_module: ModuleType | None = None
    try:
        import site

        site_module = site
    except Exception:  # noqa: BLE001 - defensive: probe environments where
        # `site` is unavailable without aborting library discovery
        site_module = None  # pragma: no cover - defensive
    site_packages = (
        getattr(site_module, "getsitepackages", lambda: [])()
        if site_module is not None
        else []
    )
    user_site = (
        getattr(site_module, "getusersitepackages", lambda: None)()
        if site_module is not None
        else None
    )
    if user_site and (
        bool(getattr(site_module, "ENABLE_USER_SITE", False))
        or str(user_site) in sys.path
    ):
        site_packages = [*site_packages, user_site]

    for sp in dict.fromkeys(site_packages):
        base = Path(sp)
        mkl_lib = base / "mkl" / "lib"
        if mkl_lib.is_dir():
            dirs.append(mkl_lib)
        # The PyPI `mkl` package installs its libraries into the interpreter
        # prefix root's lib/ (site-packages/../../libmkl_rt.so.3 in a venv or
        # conda env), so add that location as well.
        dirs.extend(
            prefix_lib
            for prefix_lib in (base.parent.parent, base.parent.parent.parent)
            if prefix_lib.name == "lib" and prefix_lib.is_dir()
        )
        nvidia_root = base / "nvidia"
        if nvidia_root.is_dir():
            dirs.extend(
                entry / "lib"
                for entry in nvidia_root.iterdir()
                if (entry / "lib").is_dir()
            )

    for candidate in (
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/x86_64-linux/lib",
        "/usr/local/lib",
        "/usr/lib/x86_64-linux-gnu",
    ):
        path = Path(candidate)
        if path.is_dir():
            dirs.append(path)

    return dirs


def _load_cuda_driver() -> ctypes.CDLL | None:
    """Load the process-global NVIDIA driver used to scope DLPack export.

    The driver API is independent of the CUDA runtime major used by an array
    producer.  Keeping this handle alive avoids mixing xTBloom's CUDA-12
    runtime cohort with a producer such as a CUDA-13 PyTorch build merely to
    select the producer's current device.
    """
    global _cuda_driver_handle
    if _cuda_driver_handle is not None:
        return _cuda_driver_handle
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    _cuda_driver_handle = driver
    return driver


@contextlib.contextmanager
def _cuda_device_scope(device_id: int) -> Generator[None, None, None]:
    """Push one CUDA primary context temporarily and restore the caller state.

    Some conforming DLPack producers, notably PyTorch, require their array's
    device to be current while ``__dlpack__`` exports the capsule.  The driver
    context stack is runtime-major-neutral and thread-local; using it avoids
    importing an array backend or calling one CUDA runtime's ``cudaSetDevice``
    inside a producer built against another runtime major.  The scope performs
    no synchronization.  A CUDA-less process is a no-op so protocol fakes
    remain testable without a driver.
    """
    driver = _load_cuda_driver()
    if driver is None:
        yield
        return

    try:
        cu_init = driver.cuInit
        cu_device_get = driver.cuDeviceGet
        cu_primary_retain = driver.cuDevicePrimaryCtxRetain
        cu_primary_release = driver.cuDevicePrimaryCtxRelease
        cu_context_push = driver.cuCtxPushCurrent_v2
        cu_context_pop = driver.cuCtxPopCurrent_v2
    except AttributeError:
        yield
        return
    cu_init.argtypes = [ctypes.c_uint]
    cu_init.restype = ctypes.c_int
    cu_device_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cu_device_get.restype = ctypes.c_int
    cu_primary_retain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    cu_primary_retain.restype = ctypes.c_int
    cu_primary_release.argtypes = [ctypes.c_int]
    cu_primary_release.restype = ctypes.c_int
    cu_context_push.argtypes = [ctypes.c_void_p]
    cu_context_push.restype = ctypes.c_int
    cu_context_pop.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cu_context_pop.restype = ctypes.c_int

    init_status = int(cu_init(0))
    if init_status != 0:
        # A loader stub or CUDA-less host cannot establish a meaningful
        # context stack.  Let the producer provide its normal diagnostic.
        yield
        return

    target = int(device_id)
    device = ctypes.c_int()
    device_status = int(cu_device_get(ctypes.byref(device), target))
    if device_status != 0:
        raise XTBloomRuntimeError(
            f"could not resolve CUDA device {target} for DLPack export "
            f"(cuDeviceGet status {device_status})"
        )
    context = ctypes.c_void_p()
    retain_status = int(cu_primary_retain(ctypes.byref(context), device.value))
    if retain_status != 0:
        raise XTBloomRuntimeError(
            f"could not retain CUDA device {target}'s primary context for "
            f"DLPack export (cuDevicePrimaryCtxRetain status {retain_status})"
        )
    push_status = int(cu_context_push(context))
    if push_status != 0:
        release_status = int(cu_primary_release(device.value))
        suffix = (
            f"; primary-context release status {release_status}"
            if release_status != 0
            else ""
        )
        raise XTBloomRuntimeError(
            f"could not make CUDA device {target} current for DLPack export "
            f"(cuCtxPushCurrent status {push_status}{suffix})"
        )

    try:
        yield
    except BaseException as export_error:
        popped = ctypes.c_void_p()
        restore_status = int(cu_context_pop(ctypes.byref(popped)))
        release_status = (
            int(cu_primary_release(device.value)) if restore_status == 0 else None
        )
        if restore_status != 0 or release_status != 0:
            release_diagnostic = (
                str(release_status)
                if release_status is not None
                else "not attempted after pop failure"
            )
            raise XTBloomRuntimeError(
                f"DLPack export failed ({export_error}); additionally could "
                "not restore the caller's CUDA context after DLPack export "
                f"(cuCtxPopCurrent status {restore_status}, "
                f"cuDevicePrimaryCtxRelease status {release_diagnostic})"
            ) from export_error
        raise
    else:
        popped = ctypes.c_void_p()
        restore_status = int(cu_context_pop(ctypes.byref(popped)))
        release_status = (
            int(cu_primary_release(device.value)) if restore_status == 0 else None
        )
        if restore_status != 0 or release_status != 0:
            release_diagnostic = (
                str(release_status)
                if release_status is not None
                else "not attempted after pop failure"
            )
            raise XTBloomRuntimeError(
                "could not restore the caller's CUDA context after DLPack export "
                f"(cuCtxPopCurrent status {restore_status}, "
                f"cuDevicePrimaryCtxRelease status {release_diagnostic})"
            )


# Exact dependency groups in load order.  Prefix-scanning every NVIDIA package
# can load unused CUDA stacks (and even conflicting major versions), inflating
# startup time and RSS.  ``libcuda`` is deliberately absent: the NVIDIA kernel
# driver must always come from the system loader, never a toolkit stub.
_RUNTIME_LIBRARY_GROUPS = (
    ("libnvJitLink.so.12",),
    ("libcudart.so.12",),
    ("libcublasLt.so.12",),
    ("libcublas.so.12",),
    ("libcusparse.so.12",),
    ("libcusolver.so.11",),
    # MKL changes its SONAME between releases; load exactly one runtime.
    ("libmkl_rt.so.4", "libmkl_rt.so.3", "libmkl_rt.so.2", "libmkl_rt.so"),
)


def _preload_runtime_libraries() -> list[str]:
    """Preload optional host runtimes so users need no environment setup.

    On POSIX, loading the dependency by absolute path registers it under its
    SONAME, so the CUDA host-API shims and the CPU eigensolver's later
    by-name ``dlopen`` reuse the already-loaded object. On Windows the
    discovered directories are registered as DLL search locations instead.
    """
    search_dirs = _runtime_search_dirs()
    if os.name == "nt":
        # os.add_dll_directory exists only on Windows; this branch proves its
        # presence at runtime, but a type checker resolving for a generic
        # platform cannot see the member, hence the targeted suppression.
        add_dll_directory = os.add_dll_directory  # type: ignore[unresolved-attribute]
        for directory in search_dirs:
            # The returned object removes the directory when it is closed;
            # keep it alive for as long as the native library may be used.
            with contextlib.suppress(OSError):
                _dll_directory_handles.append(add_dll_directory(str(directory)))
        return []

    loaded: list[str] = []
    for alternatives in _RUNTIME_LIBRARY_GROUPS:
        group_loaded = False
        for name in alternatives:
            for directory in search_dirs:
                candidate = directory / name
                if not candidate.is_file():
                    continue
                try:
                    ctypes.CDLL(str(candidate))
                    loaded.append(name)
                    group_loaded = True
                    break
                except OSError:
                    # Try the same SONAME in the next known runtime directory.
                    continue
            if group_loaded:
                break
    return loaded


def load_library() -> ctypes.CDLL:
    """Load (once) and configure the xTBloom shared library."""
    global _lib
    if _lib is None:
        path = library_path()
        _configure_pyodide_openblas_paths(path)
        _preload_runtime_libraries()
        try:
            library = ctypes.CDLL(str(path))
        except OSError as exc:
            raise XTBloomRuntimeError(
                f"cannot load xTBloom shared library {path}: {exc}"
            ) from exc
        _configure_library(library)
        _probe_compute_options_v3(library)
        _lib = library
    return _lib


def get_library() -> ctypes.CDLL:
    """Return the configured :mod:`ctypes` shared-library handle."""
    return load_library()


# --- Thin checked wrappers ------------------------------------------------------


def _decode(value: bytes | str | None) -> str:
    if value is None:
        return "<null>"
    return (
        value.decode("utf-8", errors="replace")
        if isinstance(value, bytes)
        else str(value)
    )


def get_version() -> str:
    """Return the C library version string (``xtbloom_version_string``)."""
    return _decode(load_library().xtbloom_version_string())


def status_string(status: int) -> str:
    """Return the human-readable name for a C status value."""
    return _decode(load_library().xtbloom_status_string(status))


def get_last_error() -> str:
    """Return the thread-local diagnostic of the most recent failing C call."""
    return _decode(load_library().xtbloom_get_last_error())


def _check_init(operation: str, status: int) -> None:
    if status != STATUS_SUCCESS:
        raise XTBloomRuntimeError(
            f"{operation} failed with {status_string(status)}: {get_last_error()}",
            status,
        )


def device_memory_info(device_id: int = 0) -> tuple[int, int] | None:
    """Return ``(free_bytes, total_bytes)`` for one CUDA device, or ``None``.

    Used by the auto-batch-size controller to budget a batch slice from actual
    device memory instead of only a hard-coded atom limit. The query binds the
    exact CUDA-12 runtime cohort used by xTBloom, never an arbitrary system CUDA
    major. A CUDA-less host, a loader stub without a real driver, a failed
    query, or a failed device restoration returns ``None``. The function
    attempts to restore the caller's current CUDA device on every changed-device
    exit, including query failure.
    """
    try:
        cudart = ctypes.CDLL("libcudart.so.12")
    except OSError:
        for directory in _runtime_search_dirs():
            candidate = directory / "libcudart.so.12"
            if not candidate.is_file():
                continue
            try:
                cudart = ctypes.CDLL(str(candidate))
                break
            except OSError:
                continue
        else:
            return None

    try:
        cuda_get_device = cudart.cudaGetDevice
        cuda_set_device = cudart.cudaSetDevice
        cuda_mem_get_info = cudart.cudaMemGetInfo
    except AttributeError:
        return None

    cuda_get_device.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cuda_get_device.restype = ctypes.c_int
    cuda_set_device.argtypes = [ctypes.c_int]
    cuda_set_device.restype = ctypes.c_int
    cuda_mem_get_info.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    cuda_mem_get_info.restype = ctypes.c_int

    current = ctypes.c_int()
    if cuda_get_device(ctypes.byref(current)) != 0:
        return None
    changed_device = current.value != int(device_id)
    if changed_device and cuda_set_device(int(device_id)) != 0:
        return None

    free_bytes = ctypes.c_size_t()
    total_bytes = ctypes.c_size_t()
    query_ok = False
    try:
        try:
            query_ok = (
                cuda_mem_get_info(ctypes.byref(free_bytes), ctypes.byref(total_bytes))
                == 0
            )
        except (OSError, ValueError, ctypes.ArgumentError):
            query_ok = False
    finally:
        restored = not changed_device or cuda_set_device(int(current.value)) == 0

    if not query_ok or not restored:
        return None
    free = int(free_bytes.value)
    total = int(total_bytes.value)
    if total <= 0 or free < 0 or free > total:
        return None
    return free, total


def compute_checked(
    context: ctypes.c_void_p | Plan | object,
    batch: Batch,
    options: ComputeOptions,
    result: BatchResult,
) -> None:
    """Call ``xtbloom_compute`` (or ``xtbloom_plan_compute``) and raise on failure.

    ``context`` may be a raw ``xtbloom_context_t*`` handle, a :class:`Plan`, or
    an internal plan-slot wrapper exposing ``_execute_checked``. Routing both
    context and cached-plan execution through this single choke point preserves
    test hooks that inspect per-call ``ComputeOptions`` (such as ``scc_start_mode``).

    Per-system SCC or eigensolver failures are data-level results, not global
    failures: the C call returns SUCCESS and records them in
    ``per_system_status``. Those are surfaced by the caller inspecting the
    result diagnostics. Any other return value is a global failure.
    """
    execute_slot = getattr(context, "_execute_checked", None)
    if execute_slot is not None:
        execute_slot(batch, options, result)
        return
    if isinstance(context, Plan):
        context.compute(batch, options, result)
        return
    library = load_library()
    status = library.xtbloom_compute(
        context,
        ctypes.byref(batch),
        ctypes.byref(options),
        ctypes.byref(result),
    )
    if status != STATUS_SUCCESS:
        raise XTBloomRuntimeError(
            f"xtbloom_compute failed with {status_string(status)}: {get_last_error()}",
            status,
        )


class Plan:
    """`ctypes` ownership wrapper around a ``xtbloom_plan_t``.

    A fixed-topology plan is created from one validated batch descriptor and
    keeps its topology and backend workspace reserved so repeated
    ``plan_compute`` calls (changing geometry only) perform zero steady-state
    allocations. The plan must be destroyed before the context it was created
    from.
    """

    def __init__(
        self,
        context: ctypes.c_void_p,
        batch: Batch,
        options: ComputeOptions,
        context_owner: object | None = None,
    ) -> None:
        library = load_library()
        handle = ctypes.c_void_p()
        status = library.xtbloom_plan_create(
            context, ctypes.byref(batch), ctypes.byref(options), ctypes.byref(handle)
        )
        if status != STATUS_SUCCESS:
            raise XTBloomRuntimeError(
                "xtbloom_plan_create failed with "
                f"{status_string(status)}: {get_last_error()}",
                status,
            )
        self._handle = handle
        self._library = library
        self._closed = False
        # The native plan borrows the context lifetime. Retaining the Python
        # owner prevents garbage collection from invalidating a live plan.
        self._context_owner = context_owner

    @property
    def handle(self) -> ctypes.c_void_p:
        """:return: the opaque native handle (kept for ctypes consumers)."""
        return self._handle

    def query_workspace(self, compute_flags: int) -> WorkspaceQuery:
        """Query reserved host/device workspace for the requested properties."""
        self._ensure_open()
        query = WorkspaceQuery()
        self._check_init(query, "xtbloom_workspace_query_init")
        query.compute_flags = int(compute_flags)
        status = self._library.xtbloom_plan_query_workspace(
            self._handle, ctypes.byref(query)
        )
        if status != STATUS_SUCCESS:
            raise XTBloomRuntimeError(
                "xtbloom_plan_query_workspace failed with "
                f"{status_string(status)}: {get_last_error()}",
                status,
            )
        return query

    def compute(
        self,
        batch: Batch,
        options: ComputeOptions,
        result: BatchResult,
    ) -> None:
        """Run one fixed-topology inference; raises on a non-success status."""
        self._ensure_open()
        status = self._library.xtbloom_plan_compute(
            self._handle,
            ctypes.byref(batch),
            ctypes.byref(options),
            ctypes.byref(result),
        )
        if status != STATUS_SUCCESS:
            raise XTBloomRuntimeError(
                f"xtbloom_plan_compute failed with {status_string(status)}: "
                f"{get_last_error()}",
                status,
            )

    def destroy(self) -> None:
        """Release the native plan handle (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._library.xtbloom_plan_destroy(self._handle)
        self._handle = ctypes.c_void_p()
        self._context_owner = None

    def __del__(self) -> None:
        """Best-effort native cleanup when the wrapper is garbage-collected."""
        with contextlib.suppress(Exception):
            self.destroy()

    @staticmethod
    def _check_init(query: WorkspaceQuery, operation: str) -> None:
        status = load_library().xtbloom_workspace_query_init(
            ctypes.byref(query), ctypes.sizeof(query)
        )
        if status != STATUS_SUCCESS:
            raise XTBloomRuntimeError(
                f"{operation} failed with {status_string(status)}: {get_last_error()}",
                status,
            )

    def _ensure_open(self) -> None:
        if self._closed:
            raise XTBloomRuntimeError(
                "fixed-topology plan is closed", STATUS_INVALID_ARGUMENT
            )


# --- Host descriptor helpers ----------------------------------------------------


def host_const(
    values: Sequence[int | float | bool] | None,
    ctype: type[ctypes._SimpleCData],
    dtype: npt.DTypeLike,
) -> tuple[ConstBuffer, np.ndarray]:
    """Build a host ``xtbloom_const_buffer_t`` from a numpy-compatible sequence.

    The returned buffer aliases the contiguous numpy array, so the caller must
    keep that array alive (the *owner*, returned as the second element) until
    the compute call completes. Empty input yields a null buffer descriptor
    with a zero-sized owner.
    """
    if values is None:
        owner = np.empty(0, dtype=dtype)
        return ConstBuffer(None, 0, MEMORY_HOST, 0), owner
    owner = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    if owner.size == 0:
        return ConstBuffer(None, 0, MEMORY_HOST, 0), owner
    return (
        ConstBuffer(
            ctypes.cast(owner.ctypes.data, ctypes.c_void_p),
            owner.nbytes,
            MEMORY_HOST,
            0,
        ),
        owner,
    )


def empty_result_shape(
    shape: int | tuple[int, ...],
    ctype: type[ctypes._SimpleCData],
    dtype: npt.DTypeLike,
) -> tuple[Buffer, np.ndarray]:
    """Allocate a host output buffer and return its descriptor plus owner."""
    owner = np.empty(shape, dtype=dtype)
    return (
        Buffer(
            ctypes.cast(owner.ctypes.data, ctypes.c_void_p),
            owner.nbytes,
            MEMORY_HOST,
            0,
        ),
        owner,
    )


__all__ = [
    "API_VERSION",
    "BACKEND_AUTO",
    "BACKEND_CPU",
    "BACKEND_CUDA",
    "BACKEND_ROCM",
    "COMPUTE_ATOMIC_CHARGES",
    "COMPUTE_DIPOLE_MOMENTS",
    "COMPUTE_ENERGY",
    "COMPUTE_FORCES",
    "COMPUTE_POINT_CHARGE_FORCES",
    "COMPUTE_STRAIN_DERIVATIVES",
    "DEFAULT_ELECTRONIC_TEMPERATURE",
    "DEFAULT_SCC_MIXER_DAMPING",
    "DEFAULT_SCC_MIXER_HISTORY",
    "DETERMINISM_DEFAULT",
    "DETERMINISM_REPRODUCIBLE",
    "DLPACK_DEVICE_CPU",
    "DLPACK_DEVICE_CUDA",
    "DLPACK_DTYPE_BFLOAT",
    "DLPACK_DTYPE_BOOL",
    "DLPACK_DTYPE_FLOAT",
    "DLPACK_DTYPE_INT",
    "DLPACK_DTYPE_UINT",
    "DLPACK_MAX_NDIM",
    "GFN2_SCC_STATE_SCHEMA_REDUCED_V1",
    "INTERACTION_ALPB_SOLVATION",
    "INTERACTION_ATOMIC_POTENTIAL_GRID",
    "INTERACTION_D3_DISPERSION",
    "INTERACTION_D4_VARIANT_DISPERSION",
    "INTERACTION_DDX_SOLVATION",
    "INTERACTION_ELECTRIC_FIELD",
    "INTERACTION_ELECTRIC_FIELD_GRADIENT",
    "INTERACTION_GBE_SOLVATION",
    "INTERACTION_GBSA_SOLVATION",
    "INTERACTION_GB_SOLVATION",
    "INTERACTION_HALOGEN_BOND",
    "INTERACTION_NONE",
    "INTERACTION_POINT_CHARGES_MULTIPOLE",
    "KELVIN_TO_HARTREE",
    "MAX_SCC_MIXER_HISTORY",
    "MEMORY_CUDA_DEVICE",
    "MEMORY_HOST",
    "MEMORY_ROCM_DEVICE",
    "MODEL_GFN1_XTB",
    "MODEL_GFN2_XTB",
    "PERIODIC_AXES_NONE",
    "PERIODIC_AXES_XYZ",
    "PERIODIC_AXIS_X",
    "PERIODIC_AXIS_Y",
    "PERIODIC_AXIS_Z",
    "REQUEST_COMPLETE",
    "REQUEST_IDLE",
    "REQUEST_PENDING",
    "RESULT_DIPOLE_MOMENTS",
    "RESULT_FORCES_EXCLUDE_EXTERNAL_OPERATOR_DERIVATIVES",
    "RESULT_STRAIN_DERIVATIVES",
    "SCC_MIXER_MODIFIED_BROYDEN",
    "SCC_START_FRESH",
    "SCC_START_WARM",
    "STATUS_ALLOCATION_FAILED",
    "STATUS_BACKEND_UNAVAILABLE",
    "STATUS_EIGENSOLVER_FAILED",
    "STATUS_INTERNAL_ERROR",
    "STATUS_INVALID_ARGUMENT",
    "STATUS_NOT_IMPLEMENTED",
    "STATUS_NOT_SUPPORTED",
    "STATUS_SCC_NOT_CONVERGED",
    "STATUS_SUCCESS",
    "Batch",
    "BatchResult",
    "Buffer",
    "ComputeOptions",
    "ConstBuffer",
    "ContextOptions",
    "DlpackView",
    "Gfn2SccObservation",
    "Gfn2SccStateExport",
    "Gfn2SccStateInfo",
    "Gfn2SccStateView",
    "Interaction",
    "Plan",
    "RequestInfo",
    "ResultOwnerOptions",
    "WorkspaceQuery",
    "compute_checked",
    "compute_options_v3_available",
    "device_memory_info",
    "empty_result_shape",
    "get_last_error",
    "get_library",
    "get_version",
    "gfn2_scc_api_available",
    "host_const",
    "library_path",
    "load_library",
    "require_compute_options_v3",
    "require_gfn2_scc_api",
    "status_string",
]
