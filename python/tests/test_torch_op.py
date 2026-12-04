"""Tests for the PyTorch autograd op :func:`xtbloom.xtbloom_torch`.

The op runs packed inference on PyTorch tensors through the compiled stable-ABI
extension and
exposes a single analytic gradient, ``dE/dR = -F``.  These tests verify the
host (CPU) path, the exact gradient identity against the returned forces, the
ragged-batch gradient slicing, a finite-difference cross-check of the energy
gradient, and the hard errors for every unsupported autograd direction.
CUDA coverage is gated on a real GPU plus a torch CUDA build, mirroring
``test_array_batch_cuda.py``.
"""

from __future__ import annotations

import gc
import importlib
import inspect
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from _legacy_core import build_legacy_core
from xtbloom import Calculator, xtbloom_torch
from xtbloom.exceptions import (
    XTBloomNotSupportedError,
    XTBloomRuntimeError,
    XTBloomValueError,
)
from xtbloom.torch import _resolve_scc_policy

_TORCH = importlib.util.find_spec("torch")


def test_torch_public_signature_hides_execution_details() -> None:
    """Users select Torch execution context without raw stream/async controls."""
    import xtbloom
    import xtbloom.torch as torch_module

    parameters = inspect.signature(xtbloom_torch).parameters
    assert tuple(parameters) == (
        "positions",
        "atomic_numbers",
        "atom_offsets",
        "molecular_charges",
        "unpaired_electrons",
        "spin_channels",
        "method",
        "backend",
        "device_id",
        "cpu_threads",
        "max_scc_iterations",
        "charge_tolerance",
        "energy_tolerance",
        "electronic_temperature",
        "scc_mixer",
        "scc_mixer_history",
        "scc_mixer_damping",
        "determinism",
    )
    assert not hasattr(torch_module, "_xtbloom_torch_async")
    for internal_name in (
        "XTBloomTorchFuture",
        "XTBloomTorchRequest",
        "XTBloomTorchEngine",
        "xtbloom_torch_wait",
    ):
        assert not hasattr(xtbloom, internal_name)


def test_torch_scc_policy_resolver_does_not_require_torch() -> None:
    """Validate aliases and exact tags before importing the optional runtime."""
    assert _resolve_scc_policy("modified_broyden", 16, 0.25, "reproducible") == (
        1,
        16,
        0.25,
        1,
    )
    assert _resolve_scc_policy(1, 8, 0.4, 0) == (1, 8, 0.4, 0)
    with pytest.raises(XTBloomValueError, match="scc_mixer"):
        _resolve_scc_policy("linear", 8, 0.4, "default")
    with pytest.raises(XTBloomValueError, match="scc_mixer_history"):
        _resolve_scc_policy("modified_broyden", 65, 0.4, "default")
    with pytest.raises(XTBloomValueError, match="scc_mixer_damping"):
        _resolve_scc_policy("modified_broyden", 8, float("nan"), "default")
    with pytest.raises(XTBloomValueError, match="determinism"):
        _resolve_scc_policy("modified_broyden", 8, 0.4, "portable")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((True, 8, 0.4, "default"), "scc_mixer"),
        ((1.5, 8, 0.4, "default"), "scc_mixer"),
        ((2, 8, 0.4, "default"), "scc_mixer"),
        (("modified_broyden", 8, 0.4, 2), "determinism"),
    ],
)
def test_torch_scc_policy_resolver_rejects_nonexact_or_unknown_tags(
    args: tuple[object, object, object, object], message: str
) -> None:
    """Reject booleans, fractional values, and unknown numeric policy tags."""
    with pytest.raises(XTBloomValueError, match=message):
        _resolve_scc_policy(*args)  # type: ignore[arg-type]


def test_torch_policy_resolver_fails_closed_on_legacy_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The high-level Torch path rejects nondefault V3 policy before dispatch."""
    import xtbloom.library as library_module

    monkeypatch.setattr(
        library_module, "compute_options_v3_available", lambda _lib=None: False
    )
    assert _resolve_scc_policy("modified_broyden", 8, 0.4, "default") == (
        1,
        8,
        0.4,
        0,
    )
    with pytest.raises(XTBloomRuntimeError, match="ABI v3"):
        _resolve_scc_policy("modified_broyden", 16, 0.25, "reproducible")


def test_private_torch_op_fails_closed_with_legacy_core_override(
    tmp_path: Path,
) -> None:
    """Direct dispatcher calls cannot bypass the native V3 capability gate."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    if not sys.platform.startswith("linux"):
        pytest.skip("the legacy shared-library fixture currently targets ELF")
    from xtbloom import torch as torch_module

    extension = torch_module._torch_extension_path()
    assert extension is not None, "compiled Torch extension is missing"
    legacy = build_legacy_core(tmp_path)
    script = r"""
import sys
import torch

torch.ops.load_library(sys.argv[1])
positions = torch.zeros((1, 3), dtype=torch.float64)
atomic_numbers = torch.ones(1, dtype=torch.int32)
atom_offsets = torch.tensor([0, 1], dtype=torch.int64)
molecular_charges = torch.zeros(1, dtype=torch.float64)
unpaired_electrons = torch.zeros(1, dtype=torch.int32)
spin_channels = torch.ones(1, dtype=torch.int32)
args = (
    positions, atomic_numbers, atom_offsets, molecular_charges,
    unpaired_electrons, spin_channels, atomic_numbers, atom_offsets,
    molecular_charges, unpaired_electrons, spin_channels,
    0, 0, 0, 0, 0,
    torch.empty(1, dtype=torch.float64),
    torch.empty((1, 3), dtype=torch.float64),
    2, 1, -1, 1, 0, 50, 1.0e-6, 1.0e-8, 300.0,
)
torch.ops.xtbloom._xtbloom_torch_forward(*args, 1, 8, 0.4, 0)
try:
    torch.ops.xtbloom._xtbloom_torch_forward(*args, 1, 16, 0.25, 1)
except RuntimeError as exc:
    assert "ABI v3" in str(exc)
else:
    raise AssertionError("private Torch op silently accepted legacy-core V3 policy")
"""
    env = os.environ.copy()
    env["XTBLOOM_LIBRARY"] = str(legacy)
    completed = subprocess.run(
        [sys.executable, "-c", script, str(extension)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr


def test_torch_cpu_reuses_cached_plan_and_omits_atomic_charges(
    tmp_path: Path,
) -> None:
    """CPU forward reuses one context+plan per topology and skips charge buffers."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    if not sys.platform.startswith("linux"):
        pytest.skip("the spy shared-library fixture currently targets ELF")
    import shutil as _shutil

    from xtbloom import torch as torch_module

    compiler = _shutil.which(os.environ.get("CC", "cc"))
    if compiler is None:
        pytest.skip("C compiler unavailable for spy shared library")
    extension = torch_module._torch_extension_path()
    assert extension is not None, "compiled Torch extension is missing"
    spy_c = tmp_path / "spy_xtbloom.c"
    spy_so = tmp_path / "libxtbloom_spy.so"
    repo_include = Path(__file__).resolve().parents[2] / "include"
    stub_inc = tmp_path / "inc" / "xtbloom"
    stub_inc.mkdir(parents=True, exist_ok=True)
    (stub_inc / "version.h").write_text(
        '#define XTBLOOM_VERSION_STRING "0.2.3"\n', encoding="utf-8"
    )
    spy_c.write_text(
        r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "xtbloom/xtbloom.h"

static int g_context_creates = 0;
static int g_plan_creates = 0;
static int g_plan_computes = 0;
static int g_raw_computes = 0;
static uint32_t g_last_flags = 0xFFFFFFFFu;
static int g_charges_bound = -1;

int spy_context_creates(void) { return g_context_creates; }
int spy_plan_creates(void) { return g_plan_creates; }
int spy_plan_computes(void) { return g_plan_computes; }
int spy_raw_computes(void) { return g_raw_computes; }
uint32_t spy_last_flags(void) { return g_last_flags; }
int spy_charges_bound(void) { return g_charges_bound; }

static xtbloom_status_t init_zero(void *p, size_t n) {
  memset(p, 0, n);
  ((uint32_t *)p)[0] = (uint32_t)n;
  ((uint32_t *)p)[1] = 1u;
  return XTBLOOM_STATUS_SUCCESS;
}

const char *xtbloom_get_last_error(void) { return ""; }
const char *xtbloom_version_string(void) { return "0.2.3"; }
const char *xtbloom_status_string(xtbloom_status_t s) { (void)s; return "success"; }

xtbloom_status_t xtbloom_context_options_init(xtbloom_context_options_t *o, size_t n) {
  return init_zero(o, n);
}
xtbloom_status_t xtbloom_batch_init(xtbloom_batch_t *b, size_t n) {
  return init_zero(b, n);
}
xtbloom_status_t xtbloom_compute_options_init(xtbloom_compute_options_t *o, size_t n) {
  init_zero(o, n);
  o->scc_mixer = XTBLOOM_SCC_MIXER_MODIFIED_BROYDEN;
  o->scc_mixer_history = 8;
  o->scc_mixer_damping = 0.4;
  o->determinism = XTBLOOM_DETERMINISM_DEFAULT;
  return XTBLOOM_STATUS_SUCCESS;
}
xtbloom_status_t xtbloom_batch_result_init(xtbloom_batch_result_t *r, size_t n) {
  return init_zero(r, n);
}
xtbloom_status_t xtbloom_context_create(
    const xtbloom_context_options_t *o, xtbloom_context_t **c) {
  (void)o;
  ++g_context_creates;
  *c = (xtbloom_context_t *)(uintptr_t)0x100u;
  return XTBLOOM_STATUS_SUCCESS;
}
void xtbloom_context_destroy(xtbloom_context_t *c) { (void)c; }
xtbloom_backend_t xtbloom_context_get_backend(const xtbloom_context_t *c) {
  (void)c;
  return XTBLOOM_BACKEND_CPU;
}
int32_t xtbloom_context_get_device_id(const xtbloom_context_t *c) {
  (void)c;
  return -1;
}
xtbloom_status_t xtbloom_plan_create(
    xtbloom_context_t *c, const xtbloom_batch_t *b,
    const xtbloom_compute_options_t *o, xtbloom_plan_t **p) {
  (void)c; (void)b;
  ++g_plan_creates;
  g_last_flags = o->flags;
  *p = (xtbloom_plan_t *)(uintptr_t)0x200u;
  return XTBLOOM_STATUS_SUCCESS;
}
void xtbloom_plan_destroy(xtbloom_plan_t *p) { (void)p; }
static void fill_outputs(const xtbloom_batch_t *b, const xtbloom_compute_options_t *o,
                         xtbloom_batch_result_t *r) {
  g_last_flags = o->flags;
  g_charges_bound = (r->atomic_charges.data != NULL) ? 1 : 0;
  double *e = (double *)r->energies.data;
  double *f = (double *)r->forces.data;
  int32_t *it = (int32_t *)r->scc_iterations.data;
  uint8_t *cv = (uint8_t *)r->scc_converged.data;
  int32_t *st = (int32_t *)r->per_system_status.data;
  for (int64_t i = 0; i < b->batch_size; ++i) {
    e[i] = -1.25;
    it[i] = 4;
    cv[i] = 1u;
    st[i] = 0;
  }
  for (int64_t i = 0; i < b->total_atoms * 3; ++i) f[i] = 0.5;
}
xtbloom_status_t xtbloom_plan_compute(
    xtbloom_plan_t *p, const xtbloom_batch_t *b,
    const xtbloom_compute_options_t *o, xtbloom_batch_result_t *r) {
  (void)p;
  ++g_plan_computes;
  fill_outputs(b, o, r);
  return XTBLOOM_STATUS_SUCCESS;
}
xtbloom_status_t xtbloom_compute(
    xtbloom_context_t *c, const xtbloom_batch_t *b,
    const xtbloom_compute_options_t *o, xtbloom_batch_result_t *r) {
  (void)c;
  ++g_raw_computes;
  fill_outputs(b, o, r);
  return XTBLOOM_STATUS_SUCCESS;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            compiler,
            "-shared",
            "-fPIC",
            f"-I{stub_inc.parent}",
            f"-I{repo_include}",
            str(spy_c),
            "-o",
            str(spy_so),
        ],
        check=True,
    )
    script = r"""
import ctypes
import sys
import torch

spy = ctypes.CDLL(sys.argv[2], mode=ctypes.RTLD_GLOBAL)
torch.ops.load_library(sys.argv[1])

atomic_numbers = torch.tensor([8, 1, 1], dtype=torch.int32)
atom_offsets = torch.tensor([0, 3], dtype=torch.int64)
molecular_charges = torch.zeros(1, dtype=torch.float64)
unpaired_electrons = torch.zeros(1, dtype=torch.int32)
spin_channels = torch.ones(1, dtype=torch.int32)

for step in range(4):
    positions = torch.full((3, 3), 0.1 * step, dtype=torch.float64)
    out_e = torch.empty(1, dtype=torch.float64)
    out_f = torch.empty((3, 3), dtype=torch.float64)
    torch.ops.xtbloom._xtbloom_torch_forward(
        positions, atomic_numbers, atom_offsets, molecular_charges,
        unpaired_electrons, spin_channels, atomic_numbers, atom_offsets,
        molecular_charges, unpaired_electrons, spin_channels,
        0, 0, 0, 0, 0,
        out_e, out_f,
        2, 1, -1, 1, 0, 50, 1.0e-6, 1.0e-8, 300.0, 1, 8, 0.4, 0,
    )

assert spy.spy_context_creates() == 1, spy.spy_context_creates()
assert spy.spy_plan_creates() == 1, spy.spy_plan_creates()
assert spy.spy_plan_computes() == 4, spy.spy_plan_computes()
assert spy.spy_raw_computes() == 0, spy.spy_raw_computes()
assert spy.spy_last_flags() == 0x3, hex(spy.spy_last_flags())
assert spy.spy_charges_bound() == 0, spy.spy_charges_bound()
"""
    env = os.environ.copy()
    env["XTBLOOM_LIBRARY"] = str(spy_so)
    completed = subprocess.run(
        [sys.executable, "-c", script, str(extension), str(spy_so)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"scc_mixer": "linear"}, "scc_mixer"),
        ({"scc_mixer_history": 0}, "scc_mixer_history"),
        ({"scc_mixer_history": 65}, "scc_mixer_history"),
        ({"scc_mixer_damping": 0.0}, "scc_mixer_damping"),
        ({"determinism": "portable"}, "determinism"),
    ],
)
def test_torch_rejects_invalid_scc_policy(
    kwargs: dict[str, object], message: str
) -> None:
    """Validate policy scalars before the compiled operator is loaded."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    with pytest.raises(XTBloomValueError, match=message):
        xtbloom_torch(
            arrays["positions"],
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cpu",
            **kwargs,
        )


def test_output_allocation_is_failure_safe() -> None:
    """Caller-visible outputs start as NaN until native publication succeeds."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch
    from xtbloom import torch as torch_module

    energies, forces = torch_module._allocate_outputs(torch, "cpu", 2, 3)
    assert torch.isnan(energies).all()
    assert torch.isnan(forces).all()


def test_fork_rejection_precedes_input_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A forked child must fail before DLPack import or CUDA allocation."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch
    import xtbloom.torch as torch_module

    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    monkeypatch.setattr(torch_module, "_CUDA_PROCESS_ID", os.getpid() + 1)

    def reject_normalization(value: object) -> object:
        del value
        raise AssertionError("normalization touched inherited producer state")

    monkeypatch.setattr(torch_module, "_normalize_layout", reject_normalization)
    with pytest.raises(XTBloomNotSupportedError, match="inherited by fork"):
        xtbloom_torch(
            arrays["positions"],
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cpu",
        )


def test_compiled_schema_marks_outputs_mutable() -> None:
    """The dispatcher must know that native execution writes both outputs."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch
    from xtbloom import torch as torch_module

    schema = str(torch_module._xtbloom_torch_op().default._schema)
    assert schema.startswith("xtbloom::_xtbloom_torch_forward(")
    assert "Tensor atomic_numbers_owner" in schema
    assert "Tensor(a!) out_energies" in schema
    assert "Tensor(b!) out_forces" in schema
    assert "int model" in schema
    assert "int scc_mixer" in schema
    assert "int scc_mixer_history" in schema
    assert "float scc_mixer_damping" in schema
    assert "int determinism" in schema
    assert "-> (Tensor(a!), Tensor(b!), int)" in schema
    assert str(torch.ops.xtbloom._xtbloom_torch_wait.default._schema).endswith(
        "(int submission_id) -> ()"
    )


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        ((2, 8, 0.4, 0), "scc_mixer"),
        ((1, 65, 0.4, 0), "scc_mixer_history"),
        ((1, 8, 0.0, 0), "scc_mixer_damping"),
        ((1, 8, 0.4, 2), "determinism"),
    ],
)
def test_private_torch_op_validates_policy_before_narrowing(
    policy: tuple[int, int, float, int], message: str
) -> None:
    """Direct dispatcher calls cannot wrap int64 policy values into the C ABI."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch
    from xtbloom import torch as torch_module

    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    positions = arrays["positions"]
    atomic_numbers = arrays["atomic_numbers"]
    atom_offsets = arrays["atom_offsets"]
    molecular_charges = arrays["molecular_charges"]
    unpaired_electrons = arrays["unpaired_electrons"]
    spin_channels = arrays["spin_channels"]
    with pytest.raises(RuntimeError, match=message):
        torch_module._xtbloom_torch_op()(
            positions,
            atomic_numbers,
            atom_offsets,
            molecular_charges,
            unpaired_electrons,
            spin_channels,
            atomic_numbers,
            atom_offsets,
            molecular_charges,
            unpaired_electrons,
            spin_channels,
            0,
            0,
            0,
            0,
            0,
            torch.empty(1, dtype=torch.float64),
            torch.empty((3, 3), dtype=torch.float64),
            2,
            1,
            -1,
            1,
            0,
            250,
            1.0e-6,
            1.0e-8,
            300.0,
            *policy,
        )


class _DLPackOnly:
    """Expose a tensor through DLPack while forbidding NumPy conversion."""

    def __init__(self, tensor: object) -> None:
        self._tensor = tensor
        self.shape = tensor.shape

    def __dlpack__(self, *args: object, **kwargs: object) -> object:
        """Delegate DLPack export to the wrapped tensor."""
        return self._tensor.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        """Delegate DLPack device discovery to the wrapped tensor."""
        return self._tensor.__dlpack_device__()

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        """Reject the implicit host conversion used by the original bug."""
        del dtype, copy
        raise AssertionError("DLPack-only input must not be converted by NumPy")


def _interleaved_strided_view(tensor: object, torch: object) -> object:
    """Copy a 1-D tensor into a non-contiguous view with the same values."""
    storage = torch.empty(
        tensor.numel() * 2,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    view = storage[::2]
    view.copy_(tensor)
    assert not view.is_contiguous()
    return view


def _skip_reason() -> str | None:
    """Return a skip reason when the torch tests cannot run."""
    return None if _TORCH is not None else "torch is not installed"


def _library_has_cuda() -> bool:
    """Check whether a CUDA context can actually be created on this host."""
    from xtbloom.exceptions import XTBloomRuntimeError
    from xtbloom.interface import Context

    try:
        with Context("cuda"):
            pass
        return True
    except XTBloomRuntimeError:
        return False


WATER_NUMBERS = np.array([8, 1, 1], dtype=np.int32)
WATER_POSITIONS = np.array(
    [
        [0.0000000000, 0.0000000000, -0.7357858611],
        [1.4418315287, 0.0000000000, 0.3678929305],
        [-1.4418315287, 0.0000000000, 0.3678929305],
    ],
    dtype=np.float64,
)

# Carbon at the origin, four tetrahedral hydrogens at ~2.06 bohr.
_METHANE_D = 2.06 / np.sqrt(3.0)
METHANE_NUMBERS = np.array([6, 1, 1, 1, 1], dtype=np.int32)
METHANE_POSITIONS = np.array(
    [
        [0.0, 0.0, 0.0],
        [_METHANE_D, _METHANE_D, _METHANE_D],
        [_METHANE_D, -_METHANE_D, -_METHANE_D],
        [-_METHANE_D, _METHANE_D, -_METHANE_D],
        [-_METHANE_D, -_METHANE_D, _METHANE_D],
    ],
    dtype=np.float64,
)


def _packed(
    numbers: list[np.ndarray], positions: list[np.ndarray], torch: object
) -> dict[str, object]:
    """Pack a ragged batch into descriptor arrays as torch tensors."""
    offsets = [0]
    all_numbers: list[int] = []
    all_positions: list[float] = []
    for numbers_i, positions_i in zip(numbers, positions, strict=True):
        all_numbers.extend(int(value) for value in numbers_i)
        all_positions.extend(float(value) for value in positions_i.ravel())
        offsets.append(len(all_numbers))
    nsystems = len(numbers)
    arrays = {
        "atom_offsets": np.asarray(offsets, dtype=np.int64),
        "atomic_numbers": np.asarray(all_numbers, dtype=np.int32),
        "positions": np.asarray(all_positions, dtype=np.float64).reshape(-1, 3),
        "molecular_charges": np.zeros(nsystems, dtype=np.float64),
        "unpaired_electrons": np.zeros(nsystems, dtype=np.int32),
        "spin_channels": np.ones(nsystems, dtype=np.int32),
    }
    return {
        name: torch.tensor(
            value.tolist(),
            dtype=torch.int64
            if value.dtype == np.int64
            else (torch.int32 if value.dtype == np.int32 else torch.float64),
        )
        for name, value in arrays.items()
    }


def test_forward_matches_calculator_host() -> None:
    """The op's energies and forces must reproduce ``Calculator`` exactly."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    positions = torch.tensor(WATER_POSITIONS.tolist(), dtype=torch.float64)
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    energies, forces = xtbloom_torch(
        positions,
        arrays["atomic_numbers"],
        arrays["atom_offsets"],
        arrays["molecular_charges"],
        arrays["unpaired_electrons"],
        arrays["spin_channels"],
        backend="cpu",
    )
    assert energies.shape == (1,)
    assert forces.shape == (3, 3)
    ref = Calculator("GFN2-xTB", WATER_NUMBERS, WATER_POSITIONS).singlepoint()
    assert torch.allclose(
        energies,
        torch.tensor([ref.energy], dtype=torch.float64),
        atol=1.0e-12,
        rtol=1.0e-12,
    )
    assert torch.allclose(
        forces,
        torch.from_numpy(np.ascontiguousarray(ref.forces)),
        atol=1.0e-12,
        rtol=1.0e-12,
    )


def test_default_spin_channels_follow_open_shell() -> None:
    """Omitted Torch spin channels resolve open shells to two channels."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    positions = torch.zeros((1, 3), dtype=torch.float64)
    atomic_numbers = torch.tensor([1], dtype=torch.int32)
    atom_offsets = torch.tensor([0, 1], dtype=torch.int64)
    molecular_charges = torch.zeros(1, dtype=torch.float64)
    unpaired_electrons = torch.ones(1, dtype=torch.int32)
    explicit_spin = torch.tensor([2], dtype=torch.int32)

    automatic, _ = xtbloom_torch(
        positions,
        atomic_numbers,
        atom_offsets,
        molecular_charges,
        unpaired_electrons,
        backend="cpu",
    )
    explicit, _ = xtbloom_torch(
        positions,
        atomic_numbers,
        atom_offsets,
        molecular_charges,
        unpaired_electrons,
        explicit_spin,
        backend="cpu",
    )
    assert torch.allclose(automatic, explicit, atol=0.0, rtol=0.0)


def test_backward_grad_equals_neg_forces() -> None:
    """The analytic gradient of the summed energy must be exactly ``-F``."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, requires_grad=True
    )
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    energies, forces = xtbloom_torch(
        positions,
        arrays["atomic_numbers"],
        arrays["atom_offsets"],
        arrays["molecular_charges"],
        arrays["unpaired_electrons"],
        arrays["spin_channels"],
        backend="cpu",
    )
    energies.sum().backward()
    assert positions.grad is not None
    assert torch.allclose(positions.grad, -forces, atol=0.0, rtol=0.0)


def test_backward_settles_its_private_forward_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deferred native failure is raised before backward consumes forces."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch
    import xtbloom.torch as torch_module

    positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, requires_grad=True
    )
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)

    def fake_native_forward(**kwargs: object) -> tuple[object, object, int]:
        energies = kwargs["out_energies"]
        forces = kwargs["out_forces"]
        energies.fill_(0.0)
        forces.fill_(1.0)
        return energies, forces, 73

    settled: list[int] = []

    def fail_wait(submission_id: int) -> None:
        settled.append(submission_id)
        raise RuntimeError("injected deferred CUDA failure")

    monkeypatch.setattr(torch_module, "_native_forward", fake_native_forward)
    monkeypatch.setattr(torch_module, "_native_wait", fail_wait)
    energies, _ = xtbloom_torch(
        positions,
        arrays["atomic_numbers"],
        arrays["atom_offsets"],
        arrays["molecular_charges"],
        arrays["unpaired_electrons"],
        arrays["spin_channels"],
        backend="cpu",
    )
    with pytest.raises(RuntimeError, match="injected deferred CUDA failure"):
        energies.sum().backward()
    assert settled == [73]
    assert positions.grad is None


def test_torch_forwards_normalized_scc_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass frozen tag values to the native op after validating aliases."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch
    import xtbloom.torch as torch_module

    captured: dict[str, object] = {}

    def fake_native_forward(**kwargs: object) -> tuple[object, object, int]:
        captured.update(kwargs)
        return kwargs["out_energies"], kwargs["out_forces"], 0

    monkeypatch.setattr(torch_module, "_native_forward", fake_native_forward)
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    xtbloom_torch(
        arrays["positions"],
        arrays["atomic_numbers"],
        arrays["atom_offsets"],
        arrays["molecular_charges"],
        arrays["unpaired_electrons"],
        arrays["spin_channels"],
        backend="cpu",
        scc_mixer="modified_broyden",
        scc_mixer_history=16,
        scc_mixer_damping=0.25,
        determinism="reproducible",
    )
    assert captured["scc_mixer"] == 1
    assert captured["scc_mixer_history"] == 16
    assert captured["scc_mixer_damping"] == 0.25
    assert captured["determinism"] == 1


def test_energy_backward_does_not_scan_unused_force_grad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An energy-only loss must not materialize and scan a zero force grad."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, requires_grad=True
    )
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    energies, _ = xtbloom_torch(
        positions,
        arrays["atomic_numbers"],
        arrays["atom_offsets"],
        arrays["molecular_charges"],
        arrays["unpaired_electrons"],
        arrays["spin_channels"],
        backend="cpu",
    )

    def reject_any(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("energy backward must not scan an unused force grad")

    monkeypatch.setattr(torch.Tensor, "any", reject_any)
    energies.sum().backward()
    assert positions.grad is not None


def test_backward_without_an_energy_gradient_is_a_noop() -> None:
    """Return no input gradients when autograd supplies neither output gradient."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch
    import xtbloom.torch as torch_module

    with torch.no_grad():
        assert torch_module._function().backward(object(), None, None) == (None,) * 18


def test_numpy_auxiliary_arrays_dispatch_as_tensors() -> None:
    """Every documented NumPy auxiliary reaches the compiled Tensor schema."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, requires_grad=True
    )
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    auxiliary = {
        name: value.detach().cpu().numpy()
        for name, value in arrays.items()
        if name != "positions"
    }
    energies, forces = xtbloom_torch(
        positions,
        auxiliary["atomic_numbers"],
        auxiliary["atom_offsets"],
        auxiliary["molecular_charges"],
        auxiliary["unpaired_electrons"],
        auxiliary["spin_channels"],
        backend="cpu",
    )
    energies.sum().backward()
    assert positions.grad is not None
    assert torch.allclose(positions.grad, -forces, atol=0.0, rtol=0.0)


def test_dlpack_only_auxiliaries_survive_backward() -> None:
    """Strided non-Torch DLPack auxiliaries are packed before dispatch."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    arrays = _packed(
        [WATER_NUMBERS, WATER_NUMBERS],
        [WATER_POSITIONS, WATER_POSITIONS],
        torch,
    )
    positions = arrays["positions"].requires_grad_(True)
    auxiliary = {
        name: _interleaved_strided_view(value, torch)
        for name, value in arrays.items()
        if name != "positions"
    }
    energies, forces = xtbloom_torch(
        positions,
        _DLPackOnly(auxiliary["atomic_numbers"]),
        _DLPackOnly(auxiliary["atom_offsets"]),
        _DLPackOnly(auxiliary["molecular_charges"]),
        _DLPackOnly(auxiliary["unpaired_electrons"]),
        _DLPackOnly(auxiliary["spin_channels"]),
        backend="cpu",
    )
    energies.sum().backward()
    assert positions.grad is not None
    assert torch.allclose(positions.grad, -forces, atol=0.0, rtol=0.0)


def test_native_loader_honors_xtbloom_library_override() -> None:
    """The extension must not replace an explicit native runtime with its neighbor."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)

    import torch
    from xtbloom import torch as torch_module

    extension = torch_module._torch_extension_path()
    assert extension is not None, "compiled Torch extension is missing"
    torch_cpu_name = {
        "darwin": "libtorch_cpu.dylib",
        "win32": "torch_cpu.dll",
    }.get(sys.platform, "libtorch_cpu.so")
    torch_cpu = Path(torch.__file__).resolve().parent / "lib" / torch_cpu_name
    if not torch_cpu.is_file():
        pytest.skip(f"installed torch does not expose {torch_cpu_name}")

    # Load the extension directly in a fresh process so both its once-only API
    # table and torch's operator registry start clean. libtorch_cpu is a valid
    # DSO but not a xtbloom ABI implementation: honoring the override must fail
    # closed instead of silently opening the extension-adjacent libxtbloom.
    script = """
import sys
import torch

torch.ops.load_library(sys.argv[1])
positions = torch.zeros((1, 3), dtype=torch.float64)
atomic_numbers = torch.ones(1, dtype=torch.int32)
atom_offsets = torch.tensor([0, 1], dtype=torch.int64)
molecular_charges = torch.zeros(1, dtype=torch.float64)
unpaired_electrons = torch.zeros(1, dtype=torch.int32)
spin_channels = torch.ones(1, dtype=torch.int32)
try:
    torch.ops.xtbloom._xtbloom_torch_forward(
        positions,
        atomic_numbers,
        atom_offsets,
        molecular_charges,
        unpaired_electrons,
        spin_channels,
        atomic_numbers,
        atom_offsets,
        molecular_charges,
        unpaired_electrons,
        spin_channels,
        0, 0, 0, 0, 0,
        torch.empty(1, dtype=torch.float64),
        torch.empty((1, 3), dtype=torch.float64),
        2, 1, -1, 0, 0, 50, 1.0e-6, 1.0e-8, 300.0, 1, 8, 0.4, 0,
    )
except RuntimeError as exc:
    if "cannot load libxtbloom" not in str(exc):
        raise
else:
    raise AssertionError("XTBLOOM_LIBRARY was ignored by the torch extension")
"""
    env = os.environ.copy()
    env["XTBLOOM_LIBRARY"] = str(torch_cpu)
    completed = subprocess.run(
        [sys.executable, "-c", script, str(extension)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr


def test_torch_entrypoint_preloads_native_runtime_providers() -> None:
    """A fresh process may call xtbloom_torch before any ctypes-backed API."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)

    script = """
import numpy as np
import torch
from xtbloom import xtbloom_torch

positions = torch.tensor(
    [[0.0, 0.0, -0.73578586109551],
     [1.44183152868459, 0.0, 0.36789293054775],
     [-1.44183152868459, 0.0, 0.36789293054775]],
    dtype=torch.float64,
)
energies, forces = xtbloom_torch(
    positions,
    np.array([8, 1, 1], dtype=np.int32),
    np.array([0, 3], dtype=np.int64),
    np.zeros(1, dtype=np.float64),
    np.zeros(1, dtype=np.int32),
    np.ones(1, dtype=np.int32),
    backend="cpu",
)
assert torch.isfinite(energies).all()
assert torch.isfinite(forces).all()
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    assert completed.returncode == 0, completed.stderr


def test_energy_gradient_finite_difference() -> None:
    """A central-difference dE/dR must match the op's analytic gradient."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    h = 1.0e-3
    positions = torch.tensor(WATER_POSITIONS.tolist(), dtype=torch.float64)
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)

    def energy_at(p: torch.Tensor) -> torch.Tensor:
        values, _ = xtbloom_torch(
            p,
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cpu",
            charge_tolerance=1.0e-8,
            energy_tolerance=1.0e-12,
        )
        return values[0]

    analytic_positions = positions.detach().clone().requires_grad_(True)
    analytic = torch.autograd.grad(energy_at(analytic_positions), analytic_positions)[0]
    numerical = torch.empty_like(positions)
    for index in itertools.product(range(positions.shape[0]), range(3)):
        plus = positions.clone()
        minus = positions.clone()
        plus[index] += h
        minus[index] -= h
        numerical[index] = (energy_at(plus) - energy_at(minus)) / (2.0 * h)
    assert torch.allclose(numerical, analytic, atol=2.0e-3, rtol=1.0e-2)


def test_batch_gradient_selects_its_system() -> None:
    """Backprop through one system's energy must not move the other system."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    positions = torch.tensor(
        np.concatenate([WATER_POSITIONS, METHANE_POSITIONS], axis=0).tolist(),
        dtype=torch.float64,
        requires_grad=True,
    )
    arrays = _packed(
        [WATER_NUMBERS, METHANE_NUMBERS],
        [WATER_POSITIONS, METHANE_POSITIONS],
        torch,
    )
    energies, _ = xtbloom_torch(
        positions,
        arrays["atomic_numbers"],
        arrays["atom_offsets"],
        arrays["molecular_charges"],
        arrays["unpaired_electrons"],
        arrays["spin_channels"],
        backend="cpu",
    )
    energies[0].backward()
    assert positions.grad is not None
    assert torch.allclose(positions.grad[3:], torch.zeros_like(positions.grad[3:]))
    assert not torch.allclose(positions.grad[:3], torch.zeros_like(positions.grad[:3]))


def test_nonposition_requires_grad_raises() -> None:
    """Autograd on any non-positions input must fail eagerly."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    positions = torch.tensor(WATER_POSITIONS.tolist(), dtype=torch.float64)
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    arrays["molecular_charges"] = torch.zeros(
        1, dtype=torch.float64, requires_grad=True
    )
    with pytest.raises(XTBloomNotSupportedError, match="molecular_charges"):
        xtbloom_torch(
            positions,
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cpu",
        )


def test_grad_through_forces_raises() -> None:
    """A loss depending on the forces output needs the Hessian and must fail."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, requires_grad=True
    )
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    _, forces = xtbloom_torch(
        positions,
        arrays["atomic_numbers"],
        arrays["atom_offsets"],
        arrays["molecular_charges"],
        arrays["unpaired_electrons"],
        arrays["spin_channels"],
        backend="cpu",
    )
    with pytest.raises(XTBloomNotSupportedError, match="forces"):
        (forces**2).sum().backward()


def test_zero_grad_through_forces_raises() -> None:
    """A real force-output gradient is rejected even when its value is zero."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, requires_grad=True
    )
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    _, forces = xtbloom_torch(
        positions,
        arrays["atomic_numbers"],
        arrays["atom_offsets"],
        arrays["molecular_charges"],
        arrays["unpaired_electrons"],
        arrays["spin_channels"],
        backend="cpu",
    )
    with pytest.raises(XTBloomNotSupportedError, match="forces"):
        forces.backward(torch.zeros_like(forces))


def test_higher_order_gradient_raises() -> None:
    """Hessian requests fail instead of silently returning zero curvature."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    positions = torch.tensor(WATER_POSITIONS.tolist(), dtype=torch.float64)
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)

    def total_energy(values: torch.Tensor) -> torch.Tensor:
        energies, _ = xtbloom_torch(
            values,
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cpu",
        )
        return energies.sum()

    direct_positions = positions.clone().requires_grad_(True)
    with pytest.raises(XTBloomNotSupportedError, match="higher-order"):
        torch.autograd.grad(
            total_energy(direct_positions), direct_positions, create_graph=True
        )
    with pytest.raises(XTBloomNotSupportedError, match="higher-order"):
        torch.autograd.functional.hessian(total_energy, positions)


def test_noncontiguous_positions_copied() -> None:
    """A non-contiguous view of positions is packed, not read wrongly."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    water = torch.tensor(WATER_POSITIONS.tolist(), dtype=torch.float64)
    noncontiguous = water.t()
    assert not noncontiguous.is_contiguous()
    positions = noncontiguous.requires_grad_(True)
    transposed_geometry = noncontiguous.detach().numpy()
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    energies, forces = xtbloom_torch(
        positions,
        arrays["atomic_numbers"],
        arrays["atom_offsets"],
        arrays["molecular_charges"],
        arrays["unpaired_electrons"],
        arrays["spin_channels"],
        backend="cpu",
    )
    ref = Calculator("GFN2-xTB", WATER_NUMBERS, transposed_geometry).singlepoint()
    assert torch.allclose(
        energies,
        torch.tensor([ref.energy], dtype=torch.float64),
        atol=1.0e-12,
        rtol=1.0e-12,
    )
    energies.sum().backward()
    assert positions.grad is not None
    assert torch.allclose(positions.grad, -forces, atol=1.0e-10, rtol=1.0e-10)


def test_positions_must_be_float64() -> None:
    """Non-float64 or non-tensor positions are rejected up front."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    positions32 = torch.tensor(WATER_POSITIONS.tolist(), dtype=torch.float32)
    with pytest.raises(XTBloomValueError, match="float64"):
        xtbloom_torch(
            positions32,
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cpu",
        )


def test_torch_compile_graph_breaks_for_eager_op() -> None:
    """torch.compile around the op graph-breaks and stays correct (no error).

    xtbloom_torch is eager-only: it drives the native library through a compiled
    stable-ABI custom op, which Dynamo cannot trace, so the op is marked opaque
    and ``torch.compile`` inserts a graph break. There is no compilation
    speedup for the xtbloom call, but compilation must never fail at trace time.
    """
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, requires_grad=True
    )
    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)

    def loss(p: torch.Tensor) -> torch.Tensor:
        energies, _ = xtbloom_torch(
            p,
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cpu",
        )
        return energies.sum() + (p * 1e-9).sum()

    eager = loss(positions)
    eager_grad = torch.autograd.grad(eager, positions)[0]
    compiled = torch.compile(loss)
    out = compiled(positions)
    assert torch.allclose(out, eager, atol=1.0e-12, rtol=1.0e-12)
    compiled(positions).sum().backward()
    assert positions.grad is not None
    assert torch.allclose(positions.grad, eager_grad, atol=1.0e-12, rtol=1.0e-12)
    assert torch.allclose(compiled(positions), eager, atol=1.0e-12, rtol=1.0e-12)


@pytest.mark.cuda
def test_torch_auto_all_host_passes_current_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUTO forwards the active Torch stream even when every tensor is host."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch
    import xtbloom.torch as torch_module

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")

    recorded: list[int] = []

    def fake_native_forward(**kwargs: object) -> tuple[object, object, int]:
        recorded.append(int(kwargs["stream"]))
        return kwargs["out_energies"], kwargs["out_forces"], 0

    monkeypatch.setattr(torch_module, "_native_forward", fake_native_forward)
    host_arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        xtbloom_torch(
            torch.tensor(WATER_POSITIONS.tolist(), dtype=torch.float64),
            host_arrays["atomic_numbers"],
            host_arrays["atom_offsets"],
            host_arrays["molecular_charges"],
            host_arrays["unpaired_electrons"],
            host_arrays["spin_channels"],
            backend="auto",
        )
    assert recorded == [int(stream.cuda_stream)]


@pytest.mark.cuda
def test_torch_auto_all_host_keeps_cpu_only_fallback() -> None:
    """A candidate Torch stream does not disable native AUTO-to-CPU fallback."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")
    if _library_has_cuda():
        pytest.skip("requires a CPU-only xtbloom build")

    host_arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        energies, forces = xtbloom_torch(
            torch.tensor(WATER_POSITIONS.tolist(), dtype=torch.float64),
            host_arrays["atomic_numbers"],
            host_arrays["atom_offsets"],
            host_arrays["molecular_charges"],
            host_arrays["unpaired_electrons"],
            host_arrays["spin_channels"],
            backend="auto",
        )
    assert torch.isfinite(energies).all()
    assert torch.isfinite(forces).all()


@pytest.mark.cuda
def test_torch_cuda_matches_host() -> None:
    """CUDA tensors through the op give the same energies, forces, and dR."""
    reason = _skip_reason() if _library_has_cuda() else "CUDA backend unavailable"
    if reason:
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")

    host_positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, requires_grad=True
    )
    host_arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    host_energies, host_forces = xtbloom_torch(
        host_positions,
        host_arrays["atomic_numbers"],
        host_arrays["atom_offsets"],
        host_arrays["molecular_charges"],
        host_arrays["unpaired_electrons"],
        host_arrays["spin_channels"],
        backend="cpu",
    )

    cuda_positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, device="cuda", requires_grad=True
    )
    cuda_arrays = {
        name: value.to("cuda")
        for name, value in _packed([WATER_NUMBERS], [WATER_POSITIONS], torch).items()
    }
    cuda_energies, cuda_forces = xtbloom_torch(
        cuda_positions,
        cuda_arrays["atomic_numbers"],
        cuda_arrays["atom_offsets"],
        cuda_arrays["molecular_charges"],
        cuda_arrays["unpaired_electrons"],
        cuda_arrays["spin_channels"],
        backend="cuda",
    )
    cuda_energies.sum().backward()
    assert cuda_positions.grad is not None
    assert cuda_positions.grad.device.type == "cuda"
    assert torch.allclose(cuda_energies.cpu(), host_energies, atol=1.0e-9, rtol=1.0e-9)
    assert torch.allclose(cuda_forces.cpu(), host_forces, atol=1.0e-9, rtol=1.0e-9)
    assert torch.allclose(cuda_positions.grad, -cuda_forces, atol=0.0, rtol=0.0)


@pytest.mark.cuda
def test_torch_cuda_accepts_host_auxiliary_descriptors() -> None:
    """CUDA positions may retain topology and charge tensors on the host."""
    reason = _skip_reason() if _library_has_cuda() else "CUDA backend unavailable"
    if reason:
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")

    host_positions = torch.tensor(WATER_POSITIONS.tolist(), dtype=torch.float64)
    host_arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    host_energies, host_forces = xtbloom_torch(
        host_positions,
        host_arrays["atomic_numbers"],
        host_arrays["atom_offsets"],
        host_arrays["molecular_charges"],
        host_arrays["unpaired_electrons"],
        host_arrays["spin_channels"],
        backend="cpu",
    )

    mixed_positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, device="cuda", requires_grad=True
    )
    mixed_energies, mixed_forces = xtbloom_torch(
        mixed_positions,
        host_arrays["atomic_numbers"],
        host_arrays["atom_offsets"],
        host_arrays["molecular_charges"],
        host_arrays["unpaired_electrons"],
        host_arrays["spin_channels"],
        backend="cuda",
    )
    mixed_energies.sum().backward()
    assert mixed_positions.grad is not None
    assert torch.allclose(mixed_energies.cpu(), host_energies, atol=1.0e-9, rtol=1.0e-9)
    assert torch.allclose(mixed_forces.cpu(), host_forces, atol=1.0e-9, rtol=1.0e-9)
    assert torch.allclose(mixed_positions.grad, -mixed_forces, atol=0.0, rtol=0.0)


@pytest.mark.cuda
def test_torch_cuda_rejects_explicit_device_mismatch() -> None:
    """The pooled path preserves the synchronous context device contract."""
    reason = _skip_reason() if _library_has_cuda() else "CUDA backend unavailable"
    if reason:
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")

    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    positions = torch.tensor(WATER_POSITIONS, dtype=torch.float64, device="cuda:0")
    with pytest.raises(RuntimeError, match="does not match requested context device"):
        xtbloom_torch(
            positions,
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cuda",
            device_id=1,
        )


@pytest.mark.cuda
def test_torch_cuda_uses_current_stream() -> None:
    """Raw tensor pointers remain ordered on Torch's active custom stream."""
    reason = _skip_reason() if _library_has_cuda() else "CUDA backend unavailable"
    if reason:
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")
    cuda_sleep = getattr(torch.cuda, "_sleep", None)
    if cuda_sleep is None:
        pytest.skip("torch CUDA sleep primitive is unavailable")

    host_arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    geometry_b = WATER_POSITIONS * 1.15
    reference_energies, _ = xtbloom_torch(
        torch.tensor(geometry_b.tolist(), dtype=torch.float64),
        host_arrays["atomic_numbers"],
        host_arrays["atom_offsets"],
        host_arrays["molecular_charges"],
        host_arrays["unpaired_electrons"],
        host_arrays["spin_channels"],
        backend="cpu",
    )

    positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, device="cuda"
    )
    geometry_b_device = torch.tensor(
        geometry_b.tolist(), dtype=torch.float64, device="cuda"
    )
    torch.cuda.synchronize()
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        cuda_sleep(100_000_000)
        positions.copy_(geometry_b_device)
        energies, _ = xtbloom_torch(
            positions,
            host_arrays["atomic_numbers"],
            host_arrays["atom_offsets"],
            host_arrays["molecular_charges"],
            host_arrays["unpaired_electrons"],
            host_arrays["spin_channels"],
            backend="cuda",
        )
    producer.synchronize()
    assert torch.allclose(
        energies.cpu(),
        reference_energies,
        atol=1.0e-9,
        rtol=1.0e-9,
    )


@pytest.mark.cuda
def test_torch_cuda_returns_before_blocked_stream_completes() -> None:
    """A warm persistent slot returns while earlier current-stream work is pending."""
    reason = _skip_reason() if _library_has_cuda() else "CUDA backend unavailable"
    if reason:
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")
    cuda_sleep = getattr(torch.cuda, "_sleep", None)
    if cuda_sleep is None:
        pytest.skip("torch CUDA sleep primitive is unavailable")

    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    stream = torch.cuda.Stream()
    positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, device="cuda", requires_grad=True
    )

    # Create and settle one slot before blocking the stream. This isolates the
    # steady-state enqueue contract from first-use plan construction.
    with torch.cuda.stream(stream):
        warm_energies, _ = xtbloom_torch(
            positions,
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cuda",
        )
        warm_energies.sum().backward()

    sleep_cycles = 500_000_000
    started = time.monotonic()
    with torch.cuda.stream(stream):
        cuda_sleep(sleep_cycles)
    stream.synchronize()
    blocked_seconds = time.monotonic() - started
    if blocked_seconds < 0.05:
        pytest.skip(
            "CUDA sleep interval is too short for a reliable host-blocking check"
        )

    started = time.monotonic()
    with torch.cuda.stream(stream):
        cuda_sleep(sleep_cycles)
        energies, forces = xtbloom_torch(
            positions.detach(),
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cuda",
        )
    returned_seconds = time.monotonic() - started
    assert returned_seconds < blocked_seconds * 0.5
    stream.synchronize()
    assert torch.isfinite(energies).all()
    assert torch.isfinite(forces).all()


@pytest.mark.cuda
def test_torch_cuda_keeps_two_same_stream_submissions_in_flight() -> None:
    """Two healthy plan/request slots persist across repeated bounded bursts."""
    reason = _skip_reason() if _library_has_cuda() else "CUDA backend unavailable"
    if reason:
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")
    cuda_sleep = getattr(torch.cuda, "_sleep", None)
    if cuda_sleep is None:
        pytest.skip("torch CUDA sleep primitive is unavailable")

    host_arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    geometries = [WATER_POSITIONS * scale for scale in (0.95, 1.05)]
    references = [
        Calculator("GFN2-xTB", WATER_NUMBERS, geometry).singlepoint()
        for geometry in geometries
    ]
    stream = torch.cuda.Stream()
    device_geometries = [
        torch.tensor(
            geometry,
            dtype=torch.float64,
            device="cuda",
            requires_grad=True,
        )
        for geometry in geometries
    ]
    torch.cuda.synchronize()

    # Create one slot before the blocked priming burst. The second priming call
    # may wait while its plan is constructed, but afterward exact backward has
    # settled both slots and the measured burst must allocate neither again.
    with torch.cuda.stream(stream):
        first_warm, _ = xtbloom_torch(
            device_geometries[0],
            host_arrays["atomic_numbers"],
            host_arrays["atom_offsets"],
            host_arrays["molecular_charges"],
            host_arrays["unpaired_electrons"],
            host_arrays["spin_channels"],
            backend="cuda",
        )
        first_warm.sum().backward()

        cuda_sleep(250_000_000)
        priming = [
            xtbloom_torch(
                positions,
                host_arrays["atomic_numbers"],
                host_arrays["atom_offsets"],
                host_arrays["molecular_charges"],
                host_arrays["unpaired_electrons"],
                host_arrays["spin_channels"],
                backend="cuda",
            )
            for positions in device_geometries
        ]
        for energies, _ in priming:
            energies.sum().backward()

    sleep_cycles = 500_000_000
    started = time.monotonic()
    with torch.cuda.stream(stream):
        cuda_sleep(sleep_cycles)
    stream.synchronize()
    blocked_seconds = time.monotonic() - started
    if blocked_seconds < 0.05:
        pytest.skip(
            "CUDA sleep interval is too short for a reliable persistent-slot check"
        )

    started = time.monotonic()
    with torch.cuda.stream(stream):
        cuda_sleep(sleep_cycles)
        submissions = [
            xtbloom_torch(
                positions.detach(),
                host_arrays["atomic_numbers"],
                host_arrays["atom_offsets"],
                host_arrays["molecular_charges"],
                host_arrays["unpaired_electrons"],
                host_arrays["spin_channels"],
                backend="cuda",
            )
            for positions in device_geometries
        ]
    returned_seconds = time.monotonic() - started
    assert returned_seconds < blocked_seconds * 0.5
    stream.synchronize()

    for (energies, forces), reference in zip(submissions, references, strict=True):
        assert torch.allclose(
            energies.cpu(),
            torch.tensor([reference.energy], dtype=torch.float64),
            atol=1.0e-9,
            rtol=1.0e-9,
        )
        assert torch.allclose(
            forces.cpu(),
            torch.from_numpy(np.ascontiguousarray(reference.forces)),
            atol=1.0e-9,
            rtol=1.0e-9,
        )


@pytest.mark.cuda
def test_torch_cuda_streams_complete_independently() -> None:
    """Waiting in one private stream reaper must not block another stream."""
    reason = _skip_reason() if _library_has_cuda() else "CUDA backend unavailable"
    if reason:
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")
    cuda_sleep = getattr(torch.cuda, "_sleep", None)
    if cuda_sleep is None:
        pytest.skip("torch CUDA sleep primitive is unavailable")

    arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()

    # Warm both per-stream contexts so the measured section isolates request
    # completion from first-use context and plan construction.
    for stream in (stream_a, stream_b):
        with torch.cuda.stream(stream):
            warm_energies, _ = xtbloom_torch(
                torch.tensor(WATER_POSITIONS, dtype=torch.float64, device="cuda"),
                arrays["atomic_numbers"],
                arrays["atom_offsets"],
                arrays["molecular_charges"],
                arrays["unpaired_electrons"],
                arrays["spin_channels"],
                backend="cuda",
            )
        stream.synchronize()
        assert torch.isfinite(warm_energies).all()

    delayed_positions = torch.tensor(
        WATER_POSITIONS, dtype=torch.float64, device="cuda"
    )
    independent_positions = torch.tensor(
        WATER_POSITIONS * 1.05, dtype=torch.float64, device="cuda"
    )
    torch.cuda.synchronize()
    with torch.cuda.stream(stream_a):
        cuda_sleep(750_000_000)
        delayed_energies, _ = xtbloom_torch(
            delayed_positions,
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cuda",
        )
    with torch.cuda.stream(stream_b):
        independent_energies, _ = xtbloom_torch(
            independent_positions,
            arrays["atomic_numbers"],
            arrays["atom_offsets"],
            arrays["molecular_charges"],
            arrays["unpaired_electrons"],
            arrays["spin_channels"],
            backend="cuda",
        )

    stream_b.synchronize()
    assert torch.isfinite(independent_energies).all()
    assert not stream_a.query(), (
        "the blocked stream completed before independence was observed"
    )
    stream_a.synchronize()
    assert torch.isfinite(delayed_energies).all()


@pytest.mark.cuda
def test_torch_cuda_retains_dlpack_inputs_until_completion() -> None:
    """Dropping DLPack owners cannot let the allocator recycle pending inputs."""
    reason = _skip_reason() if _library_has_cuda() else "CUDA backend unavailable"
    if reason:
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")
    cuda_sleep = getattr(torch.cuda, "_sleep", None)
    if cuda_sleep is None:
        pytest.skip("torch CUDA sleep primitive is unavailable")

    reference = Calculator("GFN2-xTB", WATER_NUMBERS, WATER_POSITIONS).singlepoint()
    owners = {
        name: tensor.to("cuda")
        for name, tensor in _packed([WATER_NUMBERS], [WATER_POSITIONS], torch).items()
    }
    owners["atomic_numbers"] = _interleaved_strided_view(
        owners["atomic_numbers"], torch
    )
    wrappers = {name: _DLPackOnly(tensor) for name, tensor in owners.items()}
    stream = torch.cuda.Stream()

    # Warm the exact pointer-keyed topology before blocking the stream.
    with torch.cuda.stream(stream):
        warm_energies, _ = xtbloom_torch(
            torch.tensor(WATER_POSITIONS, dtype=torch.float64, device="cuda"),
            wrappers["atomic_numbers"],
            wrappers["atom_offsets"],
            wrappers["molecular_charges"],
            wrappers["unpaired_electrons"],
            wrappers["spin_channels"],
            backend="cuda",
        )
    stream.synchronize()
    assert torch.isfinite(warm_energies).all()

    positions = torch.tensor(WATER_POSITIONS, dtype=torch.float64, device="cuda")
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        cuda_sleep(250_000_000)
        energies, forces = xtbloom_torch(
            positions,
            wrappers["atomic_numbers"],
            wrappers["atom_offsets"],
            wrappers["molecular_charges"],
            wrappers["unpaired_electrons"],
            wrappers["spin_channels"],
            backend="cuda",
        )

    del positions, wrappers, owners
    gc.collect()
    churn = [
        torch.empty((3, 3), dtype=torch.float64, device="cuda") for _ in range(128)
    ]
    del churn
    stream.synchronize()
    assert torch.allclose(
        energies.cpu(),
        torch.tensor([reference.energy], dtype=torch.float64),
        atol=1.0e-9,
        rtol=1.0e-9,
    )
    assert torch.allclose(
        forces.cpu(),
        torch.from_numpy(np.ascontiguousarray(reference.forces)),
        atol=1.0e-9,
        rtol=1.0e-9,
    )


@pytest.mark.cuda
def test_torch_cuda_rebuilds_after_dlpack_topology_mismatch() -> None:
    """A deferred external-topology mismatch retires its stale plan group."""
    reason = _skip_reason() if _library_has_cuda() else "CUDA backend unavailable"
    if reason:
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")

    host_arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    owners = {name: tensor.to("cuda") for name, tensor in host_arrays.items()}
    wrappers = {name: _DLPackOnly(tensor) for name, tensor in owners.items()}
    positions = torch.tensor(
        WATER_POSITIONS,
        dtype=torch.float64,
        device="cuda",
        requires_grad=True,
    )
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        initial_energies, _ = xtbloom_torch(
            positions,
            wrappers["atomic_numbers"],
            wrappers["atom_offsets"],
            wrappers["molecular_charges"],
            wrappers["unpaired_electrons"],
            wrappers["spin_channels"],
            backend="cuda",
        )
        initial_energies.sum().backward()

    # A fresh from_dlpack tensor has its own version counter even though it
    # aliases the same external allocation. Mutating the owner therefore keeps
    # the extension's pointer/version key unchanged and exercises the native
    # stream-ordered fixed-topology comparison rather than Python cache lookup.
    changed_numbers = np.array([1, 8, 1], dtype=np.int32)
    reference = Calculator("GFN2-xTB", changed_numbers, WATER_POSITIONS).singlepoint()
    with torch.cuda.stream(stream):
        owners["atomic_numbers"].copy_(
            torch.tensor(changed_numbers, dtype=torch.int32, device="cuda")
        )
        failed_positions = positions.detach().requires_grad_(True)
        failed_energies, _ = xtbloom_torch(
            failed_positions,
            wrappers["atomic_numbers"],
            wrappers["atom_offsets"],
            wrappers["molecular_charges"],
            wrappers["unpaired_electrons"],
            wrappers["spin_channels"],
            backend="cuda",
        )
        with pytest.raises(RuntimeError, match="fixed CUDA plan topology"):
            failed_energies.sum().backward()

        energies, forces = xtbloom_torch(
            positions.detach(),
            wrappers["atomic_numbers"],
            wrappers["atom_offsets"],
            wrappers["molecular_charges"],
            wrappers["unpaired_electrons"],
            wrappers["spin_channels"],
            backend="cuda",
        )

    stream.synchronize()
    assert torch.allclose(
        energies.cpu(),
        torch.tensor([reference.energy], dtype=torch.float64),
        atol=1.0e-9,
        rtol=1.0e-9,
    )
    assert torch.allclose(
        forces.cpu(),
        torch.from_numpy(np.ascontiguousarray(reference.forces)),
        atol=1.0e-9,
        rtol=1.0e-9,
    )


@pytest.mark.cuda
def test_torch_cuda_rebuilds_in_place_changed_device_topology() -> None:
    """Native topology validation rebuilds a pointer-keyed plan exactly once."""
    reason = _skip_reason() if _library_has_cuda() else "CUDA backend unavailable"
    if reason:
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch has no usable CUDA device")

    stream = torch.cuda.Stream()
    host_arrays = _packed([WATER_NUMBERS], [WATER_POSITIONS], torch)
    positions = torch.tensor(
        WATER_POSITIONS.tolist(), dtype=torch.float64, device="cuda", requires_grad=True
    )
    device_arrays = {name: value.to("cuda") for name, value in host_arrays.items()}
    atomic_numbers = device_arrays["atomic_numbers"]

    with torch.cuda.stream(stream):
        first_energies, _ = xtbloom_torch(
            positions,
            atomic_numbers,
            device_arrays["atom_offsets"],
            device_arrays["molecular_charges"],
            device_arrays["unpaired_electrons"],
            device_arrays["spin_channels"],
            backend="cuda",
        )
        # Backward settles the hidden token for this exact first submission,
        # proving that its pointer-keyed slot is idle before the topology bytes
        # are mutated in place.
        first_energies.sum().backward()
    assert torch.isfinite(first_energies).all()

    changed_numbers = np.array([1, 8, 1], dtype=np.int32)
    reference = Calculator("GFN2-xTB", changed_numbers, WATER_POSITIONS).singlepoint()
    with torch.cuda.stream(stream):
        atomic_numbers.copy_(torch.tensor(changed_numbers, device="cuda"))
        energies, forces = xtbloom_torch(
            positions.detach(),
            atomic_numbers,
            device_arrays["atom_offsets"],
            device_arrays["molecular_charges"],
            device_arrays["unpaired_electrons"],
            device_arrays["spin_channels"],
            backend="cuda",
        )
    stream.synchronize()
    assert torch.allclose(
        energies.cpu(),
        torch.tensor([reference.energy], dtype=torch.float64),
        atol=1.0e-9,
        rtol=1.0e-9,
    )
    assert torch.allclose(
        forces.cpu(),
        torch.from_numpy(np.ascontiguousarray(reference.forces)),
        atol=1.0e-9,
        rtol=1.0e-9,
    )
