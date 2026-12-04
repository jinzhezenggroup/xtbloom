"""Packed Array API / DLPack ragged-batch inference for :mod:`xtbloom.interface`."""

from __future__ import annotations

import contextlib
import ctypes
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from . import _array as _array_adapter
from . import _dlpack, library
from .exceptions import XTBloomNotSupportedError, XTBloomRuntimeError, XTBloomValueError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import TracebackType

    from .interface import Context


def _probe_shape(array: object) -> tuple[int, ...]:
    """Read the logical shape from an eager Array API array.

    Only the metadata is touched; nothing is evaluated or copied.  The shape
    is used to derive the ragged-batch extents so the full request can be
    validated before any DLPack capsule is consumed.
    """
    if _array_adapter.is_lazy(array):
        raise XTBloomNotSupportedError(
            f"{_array_adapter.backend_name(array)} tracer/lazy objects cannot be "
            "used with xTBloom; pass a concrete eager array"
        )
    shape = getattr(array, "shape", None)
    if shape is None:
        raise XTBloomValueError(
            f"{_array_adapter.backend_name(array)} does not expose .shape; "
            "xTBloom requires eager Array API arrays"
        )
    return tuple(int(value) for value in shape)


# Optional descriptor groups that must be supplied all-or-nothing, matching the
# C ABI's single batch-wide descriptor sets.
_POINT_CHARGE_FIELDS = (
    "point_charge_offsets",
    "point_charge_positions",
    "point_charge_values",
    "point_charge_gammas",
)
_CHARGE_RESPONSE_FIELDS = (
    "atomic_potential_shifts",
    "charge_response_offsets",
    "charge_response_matrix",
)
_PERIODIC_FIELDS = ("cell_matrices", "periodic_axes")
_PERIODIC_INPUT_DTYPES = {
    "cell_matrices": np.dtype(np.float64),
    "periodic_axes": np.dtype(np.int32),
}
_EXPECTED_OUTPUT_DTYPES = {
    **_dlpack.EXPECTED_OUTPUT_DTYPES,
    "strain_derivatives": np.dtype(np.float64),
}


class ArrayBatch:
    """Packed GFN1/GFN2 ragged-batch inference over Array API/DLPack arrays.

    ``method`` accepts the same model names and aliases as :class:`Calculator`
    and :class:`BatchCalculator`. GFN2-xTB remains the default for backward
    compatibility, and the selected public model tag is passed unchanged to
    the native compute request.

    This is the zero-copy entry point of the Python interface: every
    positional descriptor takes a dense, single-device array implementing the
    Array API ``__dlpack__``/``__dlpack_device__`` producer protocols (NumPy,
    CuPy, JAX eager arrays, and PyTorch tensors).  xTBloom never imports those
    libraries; the caller's arrays are consumed through DLPack and their
    buffers are bound directly to the C ABI descriptors:

    * Host (CPU) arrays become ``XTBLOOM_MEMORY_HOST`` descriptors.
    * CUDA device arrays become ``XTBLOOM_MEMORY_CUDA_DEVICE`` descriptors and
      are executed by the CUDA backend without a host round trip.

    ``copy=False`` (the default) requires exact dtype, shape, and compact
    C-contiguous layout; anything else raises instead of silently copying.
    Set ``copy=True`` to ask the producer for a contiguous copy.  CUDA-managed
    memory, ROCm, and other device kinds are rejected with a precise error.
    Lazy/tracer objects (``jit``/``grad``/``vmap`` inputs, ``torch.compile``
    graphs) are rejected with a precise error.  :mod:`xtbloom.torch` is the
    only autograd entry point: it consumes eager tensors through this same
    DLPack path and deliberately supports only the positions gradient
    (``dE/dR = -F``).

    The existing :class:`Structure`/:class:`Calculator` host-numpy path is
    unchanged and remains the compatibility default.

    Parameters
    ----------
    atom_offsets : (nsystems + 1,) int64
        Ragged atom offsets; ``offsets[-1]`` is the total atom count.
    atomic_numbers : (natoms,) int32
        Concatenated atomic numbers.
    positions : (natoms, 3) float64
        Concatenated Cartesian positions in bohr.
    molecular_charges : (nsystems,) float64
        Total molecular charge of each system.
    unpaired_electrons : (nsystems,) int32
        Number of unpaired electrons of each system.
    spin_channels : (nsystems,) int32, optional
        Orbital channels (0 automatic / 1 restricted / 2 unrestricted).
        Automatic mode selects one channel when ``unpaired_electrons`` is zero
        and two otherwise; omitting this argument uses automatic mode.
    point_charge_offsets, point_charge_positions, point_charge_values,
    point_charge_gammas : optional
        External point-charge group; must be supplied together.  Offsets are
        ``(nsystems + 1,)`` int64, positions ``(npoints, 3)`` float64, values
        and gammas ``(npoints,)`` float64.
    atomic_potential_shifts, charge_response_offsets, charge_response_matrix : optional
        Periodic charge-response ``b + A q`` group; must be supplied together.
        Shifts are ``(natoms,)`` float64, offsets ``(nsystems + 1,)`` int64,
        and the matrix packs all per-system ``A`` blocks row-major.
    cell_matrices, periodic_axes : optional
        Native-cell group; must be supplied together.  ``cell_matrices`` is a
        contiguous ``(nsystems, 3, 3)`` or ``(nsystems, 9)`` float64 array of
        row-major direct cells in bohr.  ``periodic_axes`` is an int32 array of
        length ``nsystems`` containing ``PERIODIC_AXES_NONE`` or
        ``PERIODIC_AXES_XYZ``.  Partial masks remain unsupported.
    method : str
        GFN model name: ``"GFN1-xTB"``/``"GFN1"`` or
        ``"GFN2-xTB"``/``"GFN2"``. Defaults to ``"GFN2-xTB"``.
    copy : bool
        Allow a producer-side copy to pack a non-contiguous input. Dtypes must
        still match the C ABI exactly.
    backend, device_id, cpu_threads : optional
        Same context selection as :class:`Calculator`.
    stream : int, optional
        Raw ``CUstream`` handle the native context should use.  ``None`` uses
        the CUDA legacy default stream; CUDA producers receive DLPack stream
        value ``1`` in that case and the raw handle otherwise.
    """

    def __init__(
        self,
        atom_offsets: object,
        atomic_numbers: object,
        positions: object,
        molecular_charges: object,
        unpaired_electrons: object,
        spin_channels: object | None = None,
        point_charge_offsets: object | None = None,
        point_charge_positions: object | None = None,
        point_charge_values: object | None = None,
        point_charge_gammas: object | None = None,
        atomic_potential_shifts: object | None = None,
        charge_response_offsets: object | None = None,
        charge_response_matrix: object | None = None,
        cell_matrices: object | None = None,
        periodic_axes: object | None = None,
        *,
        method: str = "GFN2-xTB",
        copy: bool = False,
        backend: str | int = "auto",
        device_id: int | None = None,
        cpu_threads: int = 1,
        stream: int | None = None,
    ) -> None:
        from . import interface as _interface

        if not (
            all(
                hasattr(array, "__dlpack__") and hasattr(array, "__dlpack_device__")
                for array in (
                    atom_offsets,
                    atomic_numbers,
                    positions,
                    molecular_charges,
                    unpaired_electrons,
                )
            )
        ):
            raise XTBloomValueError(
                "ArrayBatch requires arrays implementing the DLPack producer "
                "protocol (__dlpack__ and __dlpack_device__)"
            )
        _require_all_or_none("point charge", _POINT_CHARGE_FIELDS, locals())
        _require_all_or_none("charge response", _CHARGE_RESPONSE_FIELDS, locals())
        _require_all_or_none("periodic", _PERIODIC_FIELDS, locals())
        self._model = _interface._resolve_method(method)
        self._method = method
        self._arrays: dict[str, object | None] = {
            "atom_offsets": atom_offsets,
            "atomic_numbers": atomic_numbers,
            "positions": positions,
            "molecular_charges": molecular_charges,
            "unpaired_electrons": unpaired_electrons,
            "spin_channels": spin_channels,
            "point_charge_offsets": point_charge_offsets,
            "point_charge_positions": point_charge_positions,
            "point_charge_values": point_charge_values,
            "point_charge_gammas": point_charge_gammas,
            "atomic_potential_shifts": atomic_potential_shifts,
            "charge_response_offsets": charge_response_offsets,
            "charge_response_matrix": charge_response_matrix,
            "cell_matrices": cell_matrices,
            "periodic_axes": periodic_axes,
        }
        self._copy = bool(copy)
        self._context = _interface.Context(
            _interface._backend_for_model(self._model, backend, device_id),
            device_id,
            cpu_threads,
            stream,
        )

    @property
    def backend(self) -> int:
        """The resolved execution backend of this batch."""
        return self._context.backend

    @property
    def context(self) -> Context:
        """The native context this batch computes with."""
        return self._context

    @property
    def method(self) -> str:
        """Return the configured GFN method name."""
        return self._method

    def compute(
        self,
        *,
        max_scc_iterations: int = 250,
        charge_tolerance: float = 1.0e-6,
        energy_tolerance: float = 1.0e-8,
        electronic_temperature: float = 300.0,
        scc_mixer: str | int = "modified_broyden",
        scc_mixer_history: int = library.DEFAULT_SCC_MIXER_HISTORY,
        scc_mixer_damping: float = library.DEFAULT_SCC_MIXER_DAMPING,
        determinism: str | int = "default",
        compute_energy: bool = True,
        compute_forces: bool = True,
        compute_charges: bool = True,
        compute_point_charge_forces: bool | None = None,
        compute_strain: bool = False,
        out: object | None = None,
        result_memory: str = "host",
    ) -> ArrayBatchResult:
        """Run one synchronous inference and return an :class:`ArrayBatchResult`."""
        self._context._create()
        return _compute_array_batch(
            self,
            max_scc_iterations=max_scc_iterations,
            charge_tolerance=charge_tolerance,
            energy_tolerance=energy_tolerance,
            electronic_temperature=electronic_temperature,
            scc_mixer=scc_mixer,
            scc_mixer_history=scc_mixer_history,
            scc_mixer_damping=scc_mixer_damping,
            determinism=determinism,
            compute_energy=compute_energy,
            compute_forces=compute_forces,
            compute_charges=compute_charges,
            compute_point_charge_forces=compute_point_charge_forces,
            compute_strain=compute_strain,
            out=out,
            result_memory=result_memory,
        )

    def close(self) -> None:
        """Release this batch's native context."""
        self._context.close()

    def __enter__(self) -> ArrayBatch:  # noqa: PYI034 - Python 3.10 lacks typing.Self
        """Return this batch for use in a ``with`` block."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release native resources when leaving a ``with`` block."""
        self.close()


def _require_all_or_none(
    group_name: str, fields: Sequence[str], namespace: dict[str, object]
) -> None:
    """Require every field of an optional descriptor group or none of them."""
    provided = [field for field in fields if namespace.get(field) is not None]
    if provided and len(provided) != len(fields):
        missing = [field for field in fields if field not in provided]
        raise XTBloomValueError(
            f"{group_name} descriptors must be supplied together; missing "
            + ", ".join(missing)
        )


def _array_shape(array: object) -> tuple[int, ...]:
    """Return the validated logical shape of one eager Array API array."""
    return _probe_shape(array)


def _validate_array_devices_before_export(
    arrays: Sequence[object], context: Context
) -> None:
    """Reject CUDA arrays on a foreign device before exporting any capsule."""
    resolved_backend = int(context.backend)
    resolved_device = int(context.device_id)
    for array in arrays:
        device_type, device_id = _dlpack.dlpack_device(array)
        memory_space = _dlpack.memory_space_for_device(device_type)
        if memory_space is None:
            raise XTBloomNotSupportedError(
                f"DLPack device type {device_type} is not supported by xTBloom "
                "(only CPU, CPU-pinned host memory, and CUDA device memory are "
                "usable)"
            )
        if memory_space != library.MEMORY_CUDA_DEVICE:
            continue
        if resolved_backend != library.BACKEND_CUDA:
            raise XTBloomNotSupportedError(
                "CUDA device arrays require the CUDA backend"
            )
        if not _same_device(device_id, resolved_device):
            raise XTBloomNotSupportedError(
                f"CUDA array on device {device_id} does not match the "
                f"context's resolved device {resolved_device}"
            )


def _compute_array_batch(
    batch: ArrayBatch,
    *,
    max_scc_iterations: int,
    charge_tolerance: float,
    energy_tolerance: float,
    electronic_temperature: float,
    scc_mixer: str | int,
    scc_mixer_history: int,
    scc_mixer_damping: float,
    determinism: str | int,
    compute_energy: bool,
    compute_forces: bool,
    compute_charges: bool,
    compute_point_charge_forces: bool | None,
    compute_strain: bool,
    out: object | None,
    result_memory: str = "host",
) -> ArrayBatchResult:
    """Consume all DLPack views and run one synchronous compute call."""
    if result_memory not in ("host", "cuda"):
        raise XTBloomValueError(
            f"result_memory must be 'host' or 'cuda', got {result_memory!r}"
        )
    if result_memory == "cuda" and int(batch.backend) != library.BACKEND_CUDA:
        raise XTBloomNotSupportedError(
            "result_memory='cuda' requires the resolved CUDA backend; "
            "run a CUDA ArrayBatch or use result_memory='host'"
        )
    arrays = batch._arrays
    context = batch._context
    context._create()

    counts = _derive_batch_counts(arrays)
    nsystems, natoms, npoints, response_elements = counts

    out_spec = _normalize_out_spec(out)

    requested_arrays = [array for array in arrays.values() if array is not None]
    requested_arrays.extend(out_spec.values())
    _validate_array_devices_before_export(requested_arrays, context)

    views: list[_dlpack.DLPackView] = []
    keepalive: list[object] = []
    output_owners: dict[str, object] = {}
    arenas: list[_dlpack._ResultArena] = []
    xtbloom_owned: list[_dlpack.DLPackResultBuffer] = []
    committed_result: ArrayBatchResult | None = None
    try:
        batch_descriptor = library.Batch()
        library._check_init(
            "xtbloom_batch_init",
            library.load_library().xtbloom_batch_init(
                ctypes.byref(batch_descriptor), ctypes.sizeof(batch_descriptor)
            ),
        )
        batch_descriptor.batch_size = nsystems
        batch_descriptor.total_atoms = natoms
        batch_descriptor.total_point_charges = npoints
        batch_descriptor.total_charge_response_elements = response_elements

        def consume_input(name: str, shape: tuple[int, ...]) -> _dlpack.DLPackView:
            array = arrays.get(name)
            if array is None:
                expected_dtype = _dlpack.EXPECTED_INPUT_DTYPES.get(name)
                if expected_dtype is None:
                    expected_dtype = _PERIODIC_INPUT_DTYPES[name]
                values = np.empty(0, dtype=expected_dtype)
                keepalive.append(values)
                array = values
                shape = (0,)
            expected_dtype = _dlpack.EXPECTED_INPUT_DTYPES.get(name)
            if expected_dtype is None:
                expected_dtype = _PERIODIC_INPUT_DTYPES[name]
            view = _dlpack.consume_from_dlpack(
                array,
                expected_dtype=expected_dtype,
                expected_shape=shape,
                stream=context.stream,
                expected_cuda_device=context.device_id,
                copy=batch._copy,
            )
            views.append(view)
            setattr(batch_descriptor, name, view.descriptor)
            return view

        consume_input("molecular_charges", (nsystems,))
        consume_input("atom_offsets", (nsystems + 1,))
        consume_input("atomic_numbers", (natoms,))
        consume_input("positions", (natoms, 3))
        consume_input("unpaired_electrons", (nsystems,))
        if arrays.get("spin_channels") is None:
            default_spin = np.zeros(nsystems, dtype=np.int32)
            keepalive.append(default_spin)
            arrays["spin_channels"] = default_spin
        consume_input("spin_channels", (nsystems,))
        if arrays.get("point_charge_offsets") is not None:
            consume_input("point_charge_offsets", (nsystems + 1,))
            consume_input("point_charge_positions", (npoints, 3))
            consume_input("point_charge_values", (npoints,))
            consume_input("point_charge_gammas", (npoints,))
        if arrays.get("charge_response_matrix") is not None:
            consume_input("atomic_potential_shifts", (natoms,))
            consume_input("charge_response_offsets", (nsystems + 1,))
            consume_input("charge_response_matrix", (response_elements,))
        if arrays.get("cell_matrices") is not None:
            cell_shape = _array_shape(arrays["cell_matrices"])
            consume_input("cell_matrices", cell_shape)
            consume_input("periodic_axes", (nsystems,))

        _validate_device_consistency(views, context)
        options = _build_compute_options(
            nsystems,
            npoints,
            model=batch._model,
            max_scc_iterations=max_scc_iterations,
            charge_tolerance=charge_tolerance,
            energy_tolerance=energy_tolerance,
            electronic_temperature=electronic_temperature,
            scc_mixer=scc_mixer,
            scc_mixer_history=scc_mixer_history,
            scc_mixer_damping=scc_mixer_damping,
            determinism=determinism,
            compute_energy=compute_energy,
            compute_forces=compute_forces,
            compute_charges=compute_charges,
            compute_point_charge_forces=compute_point_charge_forces,
            compute_strain=compute_strain,
        )
        _validate_requested_outputs(out_spec, options.flags, npoints)
        result = library.BatchResult()
        library._check_init(
            "xtbloom_batch_result_init",
            library.load_library().xtbloom_batch_result_init(
                ctypes.byref(result), ctypes.sizeof(result)
            ),
        )
        _bind_outputs(
            result,
            out_spec,
            views,
            keepalive,
            output_owners,
            context.stream,
            context.device_id,
            nsystems,
            natoms,
            npoints,
            flags=options.flags,
            result_memory=result_memory,
            context=context,
            arenas=arenas,
            xtbloom_owned=xtbloom_owned,
        )
        _validate_device_consistency(views, context)
        library.compute_checked(context._create(), batch_descriptor, options, result)
        array_result = ArrayBatchResult(output_owners, result_flags=int(result.flags))
        array_result._attach_producers(arenas, xtbloom_owned)
        committed_result = array_result
        return array_result
    finally:
        _dlpack.release_all(views)
        if committed_result is None:
            for producer in xtbloom_owned:
                producer.close()
            for arena in arenas:
                arena.close()


def _derive_batch_counts(
    arrays: dict[str, object | None],
) -> tuple[int, int, int, int]:
    """Derive the ragged-batch extents from the input array shapes."""
    molecular_shape = _array_shape(arrays["molecular_charges"])
    if len(molecular_shape) != 1:
        raise XTBloomValueError(
            f"molecular_charges must be one-dimensional, got {molecular_shape}"
        )
    nsystems = molecular_shape[0]
    if nsystems < 1:
        raise XTBloomValueError("a batch needs at least one system")
    atom_offsets_shape = _array_shape(arrays["atom_offsets"])
    if atom_offsets_shape != (nsystems + 1,):
        raise XTBloomValueError(
            f"atom_offsets must have shape ({nsystems + 1},), got {atom_offsets_shape}"
        )
    atomic_numbers_shape = _array_shape(arrays["atomic_numbers"])
    if len(atomic_numbers_shape) != 1:
        raise XTBloomValueError(
            f"atomic_numbers must be one-dimensional, got {atomic_numbers_shape}"
        )
    natoms = atomic_numbers_shape[0]
    if _array_shape(arrays["positions"]) != (natoms, 3):
        raise XTBloomValueError(
            f"positions must have shape ({natoms}, 3), got "
            f"{_array_shape(arrays['positions'])}"
        )
    npoints = 0
    if arrays["point_charge_offsets"] is not None:
        offsets_shape = _array_shape(arrays["point_charge_offsets"])
        if offsets_shape != (nsystems + 1,):
            raise XTBloomValueError(
                f"point_charge_offsets must have shape ({nsystems + 1},), "
                f"got {offsets_shape}"
            )
        point_positions_shape = _array_shape(arrays["point_charge_positions"])
        if len(point_positions_shape) != 2 or point_positions_shape[1] != 3:
            raise XTBloomValueError(
                "point_charge_positions must have shape (npoints, 3), got "
                f"{point_positions_shape}"
            )
        npoints = point_positions_shape[0]
        if _array_shape(arrays["point_charge_values"]) != (npoints,):
            raise XTBloomValueError("point charge values must match the position count")
        if _array_shape(arrays["point_charge_gammas"]) != (npoints,):
            raise XTBloomValueError("point charge gammas must match the position count")
    response_elements = 0
    if arrays["charge_response_matrix"] is not None:
        response_matrix_shape = _array_shape(arrays["charge_response_matrix"])
        if len(response_matrix_shape) != 1:
            raise XTBloomValueError(
                "charge_response_matrix must be one-dimensional, got "
                f"{response_matrix_shape}"
            )
        response_elements = response_matrix_shape[0]
        if _array_shape(arrays["charge_response_offsets"]) != (nsystems + 1,):
            raise XTBloomValueError(
                f"charge_response_offsets must have shape ({nsystems + 1},)"
            )
        if _array_shape(arrays["atomic_potential_shifts"]) != (natoms,):
            raise XTBloomValueError(
                f"atomic_potential_shifts must have shape ({natoms},)"
            )
    if arrays["cell_matrices"] is not None:
        cell_shape = _array_shape(arrays["cell_matrices"])
        if cell_shape not in ((nsystems, 9), (nsystems, 3, 3)):
            raise XTBloomValueError(
                "cell_matrices must have shape "
                f"({nsystems}, 9) or ({nsystems}, 3, 3), got {cell_shape}"
            )
        if _array_shape(arrays["periodic_axes"]) != (nsystems,):
            raise XTBloomValueError(f"periodic_axes must have shape ({nsystems},)")
    return nsystems, natoms, npoints, response_elements


def _validate_device_consistency(
    views: Sequence[_dlpack.DLPackView], context: Context
) -> None:
    """Require all CUDA views to belong to the context's resolved device."""
    cuda_views = [v for v in views if v.memory_space == library.MEMORY_CUDA_DEVICE]
    if not cuda_views:
        return
    if int(context.backend) != library.BACKEND_CUDA:
        raise XTBloomNotSupportedError("CUDA device arrays require the CUDA backend")
    resolved = int(context.device_id)
    for view in cuda_views:
        if not _same_device(view.device_id, resolved):
            raise XTBloomNotSupportedError(
                f"CUDA array on device {view.device_id} does not match the "
                f"context's resolved device {resolved}"
            )


def _same_device(device_id: int, resolved_device: int) -> bool:
    """Return whether one reported CUDA ordinal matches the context device."""
    return int(device_id) == int(resolved_device)


def _build_compute_options(
    nsystems: int,
    npoints: int,
    *,
    model: int,
    max_scc_iterations: int,
    charge_tolerance: float,
    energy_tolerance: float,
    electronic_temperature: float,
    scc_mixer: str | int,
    scc_mixer_history: int,
    scc_mixer_damping: float,
    determinism: str | int,
    compute_energy: bool,
    compute_forces: bool,
    compute_charges: bool,
    compute_point_charge_forces: bool | None,
    compute_strain: bool,
) -> library.ComputeOptions:
    """Validate settings and build the ``xtbloom_compute_options_t`` mirror."""
    from . import interface as _interface

    del nsystems
    options = library.ComputeOptions()
    library._check_init(
        "xtbloom_compute_options_init",
        library.load_library().xtbloom_compute_options_init(
            ctypes.byref(options), ctypes.sizeof(options)
        ),
    )
    options.scc_start_mode = library.SCC_START_FRESH
    options.model = model
    flags = 0
    if compute_energy:
        flags |= library.COMPUTE_ENERGY
    if compute_forces:
        flags |= library.COMPUTE_FORCES
    if compute_charges:
        flags |= library.COMPUTE_ATOMIC_CHARGES
    if npoints and compute_point_charge_forces is not False:
        flags |= library.COMPUTE_POINT_CHARGE_FORCES
    if compute_strain:
        flags |= library.COMPUTE_STRAIN_DERIVATIVES
    options.flags = flags
    options.max_scc_iterations = _interface._as_integer(
        "max_scc_iterations", max_scc_iterations
    )
    options.charge_tolerance = float(charge_tolerance)
    options.energy_tolerance = float(energy_tolerance)
    options.electronic_temperature = (
        float(electronic_temperature) * library.KELVIN_TO_HARTREE
    )
    options.scc_mixer = int(
        _interface._validated_compute_setting("scc_mixer", scc_mixer)
    )
    options.scc_mixer_history = int(
        _interface._validated_compute_setting("scc_mixer_history", scc_mixer_history)
    )
    options.scc_mixer_damping = float(
        _interface._validated_compute_setting("scc_mixer_damping", scc_mixer_damping)
    )
    options.determinism = int(
        _interface._validated_compute_setting("determinism", determinism)
    )
    library.require_compute_options_v3(
        options.scc_mixer,
        options.scc_mixer_history,
        options.scc_mixer_damping,
        options.determinism,
    )
    return options


def _normalize_out_spec(out: object | None) -> dict[str, object]:
    """Validate and normalize the ``out=`` output-policy mapping."""
    if out is None:
        return {}
    if not isinstance(out, dict):
        raise XTBloomValueError("out must be a mapping of output names to arrays")
    aliases = {"atomic_charges": "charges"}
    normalized: dict[str, object] = {}
    for name, array in out.items():
        canonical = aliases.get(name, name)
        if canonical not in _EXPECTED_OUTPUT_DTYPES:
            raise XTBloomValueError(f"unknown output name {name!r}")
        if array is None:
            continue
        if canonical in normalized:
            raise XTBloomValueError(f"output {name!r} was supplied more than once")
        if _array_adapter.is_lazy(array):
            raise XTBloomNotSupportedError(
                f"lazy/tracer objects cannot be used as {name} output buffers"
            )
        if _array_adapter.is_writable(array) is False:
            raise BufferError(
                f"output array {name!r} from {_array_adapter.backend_name(array)} "
                "is not writable; xTBloom never mutates read-only or JAX arrays"
            )
        normalized[canonical] = array
    return normalized


def _validate_requested_outputs(
    out_spec: dict[str, object], flags: int, npoints: int
) -> None:
    """Reject output buffers that the selected compute policy would ignore."""
    requested = {
        "energies": bool(flags & library.COMPUTE_ENERGY),
        "forces": bool(flags & library.COMPUTE_FORCES),
        "charges": bool(flags & library.COMPUTE_ATOMIC_CHARGES),
        "point_charge_forces": bool(
            npoints and flags & library.COMPUTE_POINT_CHARGE_FORCES
        ),
        "strain_derivatives": bool(flags & library.COMPUTE_STRAIN_DERIVATIVES),
        "scc_iterations": True,
        "scc_converged": True,
        "per_system_status": True,
    }
    ignored = [name for name in out_spec if not requested[name]]
    if ignored:
        raise XTBloomValueError(
            "out contains buffers for properties that were not requested: "
            + ", ".join(ignored)
        )


def _bind_outputs(
    result: library.BatchResult,
    out_spec: dict[str, object],
    views: list[_dlpack.DLPackView],
    keepalive: list[object],
    output_owners: dict[str, object],
    stream: int | None,
    expected_cuda_device: int,
    nsystems: int,
    natoms: int,
    npoints: int,
    *,
    flags: int,
    result_memory: str = "host",
    context: Context | None = None,
    arenas: list[_dlpack._ResultArena] | None = None,
    xtbloom_owned: list[_dlpack.DLPackResultBuffer] | None = None,
) -> None:
    """Bind every requested output buffer, honoring the ``out=`` policy."""
    specs = (
        ("energies", "energies", (nsystems,), np.float64),
        ("forces", "forces", (natoms, 3), np.float64),
        ("charges", "atomic_charges", (natoms,), np.float64),
        ("point_charge_forces", "point_charge_forces", (npoints, 3), np.float64),
        ("strain_derivatives", "strain_derivatives", (nsystems, 9), np.float64),
        ("scc_iterations", "scc_iterations", (nsystems,), np.int32),
        ("scc_converged", "scc_converged", (nsystems,), np.uint8),
        ("per_system_status", "per_system_status", (nsystems,), np.int32),
    )
    requested = _requested_output_mask(flags, npoints)
    if result_memory == "cuda":
        assert context is not None
        cuda_owned: list[tuple[str, str, tuple[int, ...], npt.DTypeLike]] = [
            (public_name, field_name, shape, dtype)
            for public_name, field_name, shape, dtype in specs
            if requested[public_name]
            and public_name not in out_spec
            and _dlpack._dlpack_bytes(shape, 1) != 0
        ]
        if cuda_owned:
            arena, offsets = _allocate_result_arena(context, cuda_owned)
            if arenas is not None:
                arenas.append(arena)
            base_pointer = arena.base_pointer()
            for public_name, field_name, shape, dtype in cuda_owned:
                resolved_dtype = np.dtype(dtype)
                view = _dlpack.DLPackResultBuffer(
                    arena=arena,
                    byte_offset=offsets[public_name],
                    size_bytes=_dlpack._dlpack_bytes(shape, resolved_dtype.itemsize),
                    shape=shape,
                    dtype=resolved_dtype,
                    memory_space=library.MEMORY_CUDA_DEVICE,
                    device_id=context.device_id,
                    stream=stream,
                )
                if xtbloom_owned is not None:
                    xtbloom_owned.append(view)
                setattr(
                    result,
                    field_name,
                    library.Buffer(
                        ctypes.c_void_p(base_pointer + offsets[public_name]),
                        view.size_bytes,
                        library.MEMORY_CUDA_DEVICE,
                        0,
                    ),
                )
                output_owners[public_name] = view
    for public_name, field_name, shape, dtype in specs:
        if not requested[public_name]:
            setattr(result, field_name, library.Buffer(None, 0, library.MEMORY_HOST, 0))
            continue
        if result_memory == "cuda" and public_name not in out_spec:
            continue
        owner = _bind_one_output(
            result,
            field_name,
            out_spec.get(public_name),
            shape,
            dtype,
            views,
            keepalive,
            stream,
            expected_cuda_device,
        )
        if owner is not None:
            output_owners[public_name] = owner


def _requested_output_mask(flags: int, npoints: int) -> dict[str, bool]:
    """Return the requested-output mask for one compute flag set."""
    return {
        "energies": bool(flags & library.COMPUTE_ENERGY),
        "forces": bool(flags & library.COMPUTE_FORCES),
        "charges": bool(flags & library.COMPUTE_ATOMIC_CHARGES),
        "point_charge_forces": bool(
            npoints and flags & library.COMPUTE_POINT_CHARGE_FORCES
        ),
        "strain_derivatives": bool(flags & library.COMPUTE_STRAIN_DERIVATIVES),
        "scc_iterations": True,
        "scc_converged": True,
        "per_system_status": True,
    }


def _allocate_result_arena(
    context: Context,
    outputs: list[tuple[str, str, tuple[int, ...], npt.DTypeLike]],
) -> tuple[_dlpack._ResultArena, dict[str, int]]:
    """Allocate one packed, alignment-checked device arena for ``outputs``."""
    alignment = 64
    offset = 0
    offsets: dict[str, int] = {}
    for public_name, _, shape, dtype in outputs:
        resolved_dtype = np.dtype(dtype)
        byte_count = _dlpack._dlpack_bytes(shape, resolved_dtype.itemsize)
        if byte_count == 0:
            offsets[public_name] = 0
            continue
        if byte_count > _dlpack._POINTER_MAX:
            raise XTBloomRuntimeError(
                f"output {public_name} requires {byte_count} bytes, which "
                "exceeds the addressable arena extent"
            )
        offset = -(-offset // alignment) * alignment
        offsets[public_name] = offset
        offset += byte_count
    if offset == 0 or offset > _dlpack._POINTER_MAX:
        raise XTBloomValueError(
            "result_memory='cuda' requires at least one nonempty requested output "
            "within the addressable arena extent"
        )
    options = library.ResultOwnerOptions()
    library._check_init(
        "xtbloom_result_owner_options_init",
        library.load_library().xtbloom_result_owner_options_init(
            ctypes.byref(options), ctypes.sizeof(options)
        ),
    )
    options.memory_space = library.MEMORY_CUDA_DEVICE
    options.device_id = int(context.device_id)
    options.size_bytes = offset
    options.reserved = 0
    handle = ctypes.c_void_p()
    status = library.load_library().xtbloom_result_owner_create(
        ctypes.byref(options), ctypes.byref(handle)
    )
    if status != library.STATUS_SUCCESS:
        raise XTBloomRuntimeError(
            "xtbloom_result_owner_create failed with "
            f"{library.status_string(status)}: {library.get_last_error()}",
            status,
        )
    return _dlpack._ResultArena(handle), offsets


def _bind_one_output(
    result: library.BatchResult,
    field_name: str,
    array: object | None,
    shape: tuple[int, ...],
    dtype: npt.DTypeLike,
    views: list[_dlpack.DLPackView],
    keepalive: list[object],
    stream: int | None,
    expected_cuda_device: int,
) -> object | None:
    """Bind one output descriptor and return the array the result must expose."""
    resolved_dtype = np.dtype(dtype)
    if array is not None:
        actual = _array_shape(array)
        if actual != shape:
            raise XTBloomValueError(
                f"output array must have shape {shape}, got {actual}"
            )
        view = _dlpack.consume_from_dlpack(
            array,
            expected_dtype=resolved_dtype,
            expected_shape=shape,
            stream=stream,
            expected_cuda_device=expected_cuda_device,
            copy=False,
            writable_required=True,
            writable_hint=_array_adapter.is_writable(array),
        )
        views.append(view)
        setattr(result, field_name, view.as_output_buffer())
        return array
    if not shape:
        setattr(result, field_name, library.Buffer(None, 0, library.MEMORY_HOST, 0))
        return None
    owner = np.empty(shape, dtype=resolved_dtype)
    keepalive.append(owner)
    setattr(
        result,
        field_name,
        library.Buffer(
            ctypes.cast(owner.ctypes.data, ctypes.c_void_p),
            owner.nbytes,
            library.MEMORY_HOST,
            0,
        ),
    )
    return owner


class ArrayBatchResult:
    """Packed batch results whose arrays follow the caller's output policy."""

    def __init__(self, data: dict[str, object], result_flags: int) -> None:
        self._data = dict(data)
        self.result_flags = int(result_flags)
        self._arenas: list[_dlpack._ResultArena] = []
        self._producers: list[object] = []

    def _attach_producers(
        self,
        arenas: Sequence[_dlpack._ResultArena],
        producers: Sequence[object],
    ) -> None:
        """Keep xTBloom-owned arenas and DLPack producers alive with this result."""
        self._arenas.extend(arenas)
        self._producers.extend(producers)

    def _require(self, name: str) -> object:
        if name not in self._data:
            raise XTBloomValueError(f"{name} was not requested or has no storage")
        return self._data[name]

    @property
    def energies(self) -> object:
        """Per-system energies in Hartree, shape ``(nsystems,)``."""
        return self._require("energies")

    @property
    def forces(self) -> object:
        """Per-atom forces in Hartree/bohr, shape ``(natoms, 3)``."""
        return self._require("forces")

    @property
    def charges(self) -> object:
        """Per-atom partial charges, shape ``(natoms,)``."""
        return self._require("charges")

    @property
    def point_charge_forces(self) -> object:
        """Per-point-charge forces, or ``None`` when no points were present."""
        return self._data.get("point_charge_forces")

    @property
    def strain_derivatives(self) -> object:
        """Per-system row-major ``dE/d(strain)`` values in Hartree."""
        return self._data.get("strain_derivatives")

    @property
    def scc_iterations(self) -> object:
        """Per-system SCC iteration counts, shape ``(nsystems,)``."""
        return self._require("scc_iterations")

    @property
    def scc_converged(self) -> object:
        """Per-system SCC convergence flags, shape ``(nsystems,)``."""
        return self._require("scc_converged")

    @property
    def per_system_status(self) -> object:
        """Per-system native status codes, shape ``(nsystems,)``."""
        return self._require("per_system_status")

    @property
    def failed_indices(self) -> object:
        """Indices whose SCC/eigensolver status is not successful."""
        status = self._require("per_system_status")
        converged = self._require("scc_converged")
        if not isinstance(status, np.ndarray) or not isinstance(converged, np.ndarray):
            raise XTBloomNotSupportedError(
                "failed_indices requires host numpy status arrays; provide "
                "per_system_status/scc_converged without out= or keep them on the host"
            )
        return np.flatnonzero((status != library.STATUS_SUCCESS) | (converged != 1))

    def get(self, name: str) -> object:
        """Return one packed result array by name."""
        if name == "point_charge_forces":
            return self.point_charge_forces
        if name not in {
            "energies",
            "forces",
            "charges",
            "strain_derivatives",
            "scc_iterations",
            "scc_converged",
            "per_system_status",
        }:
            raise XTBloomValueError(f"attribute {name!r} is not available")
        return self._require(name)

    def close(self) -> None:
        """Release the xTBloom-owned arena producer references (idempotent)."""
        arenas, self._arenas = self._arenas, []
        for arena in arenas:
            arena.close()

    def __del__(self) -> None:
        """Release any xTBloom-owned arena if the result is not closed explicitly."""
        with contextlib.suppress(Exception):
            self.close()

    def __enter__(self) -> ArrayBatchResult:  # noqa: PYI034 - 3.10 lacks Self
        """Use as a context manager so xTBloom-owned storage is released."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release xTBloom-owned storage when leaving a ``with`` block."""
        self.close()


def compute_arrays(
    atom_offsets: object,
    atomic_numbers: object,
    positions: object,
    molecular_charges: object,
    unpaired_electrons: object,
    spin_channels: object | None = None,
    point_charge_offsets: object | None = None,
    point_charge_positions: object | None = None,
    point_charge_values: object | None = None,
    point_charge_gammas: object | None = None,
    atomic_potential_shifts: object | None = None,
    charge_response_offsets: object | None = None,
    charge_response_matrix: object | None = None,
    cell_matrices: object | None = None,
    periodic_axes: object | None = None,
    *,
    method: str = "GFN2-xTB",
    copy: bool = False,
    backend: str | int = "auto",
    device_id: int | None = None,
    cpu_threads: int = 1,
    stream: int | None = None,
    max_scc_iterations: int = 250,
    charge_tolerance: float = 1.0e-6,
    energy_tolerance: float = 1.0e-8,
    electronic_temperature: float = 300.0,
    scc_mixer: str | int = "modified_broyden",
    scc_mixer_history: int = library.DEFAULT_SCC_MIXER_HISTORY,
    scc_mixer_damping: float = library.DEFAULT_SCC_MIXER_DAMPING,
    determinism: str | int = "default",
    compute_strain: bool = False,
    out: object | None = None,
    result_memory: str = "host",
) -> ArrayBatchResult:
    """One-shot packed inference; a convenience alias of :class:`ArrayBatch`."""
    batch = ArrayBatch(
        atom_offsets,
        atomic_numbers,
        positions,
        molecular_charges,
        unpaired_electrons,
        spin_channels=spin_channels,
        point_charge_offsets=point_charge_offsets,
        point_charge_positions=point_charge_positions,
        point_charge_values=point_charge_values,
        point_charge_gammas=point_charge_gammas,
        atomic_potential_shifts=atomic_potential_shifts,
        charge_response_offsets=charge_response_offsets,
        charge_response_matrix=charge_response_matrix,
        cell_matrices=cell_matrices,
        periodic_axes=periodic_axes,
        method=method,
        copy=copy,
        backend=backend,
        device_id=device_id,
        cpu_threads=cpu_threads,
        stream=stream,
    )
    with batch:
        return batch.compute(
            max_scc_iterations=max_scc_iterations,
            charge_tolerance=charge_tolerance,
            energy_tolerance=energy_tolerance,
            electronic_temperature=electronic_temperature,
            scc_mixer=scc_mixer,
            scc_mixer_history=scc_mixer_history,
            scc_mixer_damping=scc_mixer_damping,
            determinism=determinism,
            compute_strain=compute_strain,
            out=out,
            result_memory=result_memory,
        )
