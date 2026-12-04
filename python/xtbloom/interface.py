"""High-level Python interface to the xTBloom public C ABI.

The class layout intentionally mirrors ``tblite.interface`` (``Structure``,
``Calculator``, ``Result``) so that the package feels familiar to users of
``tblite``/``xtb-python``, while also exposing the native ragged-batch model of
the C API through :class:`BatchCalculator`, :class:`ArrayBatch`, and
:class:`BatchResult`.

Atomic units: positions are in bohr, energies in Hartree, forces in
Hartree/bohr, and charges in elementary-charge units. The electronic
temperature is given in kelvin and converted internally.

Charge and spin semantics are implemented directly on top of the C ABI:

* ``charge`` maps to ``molecular_charges``.
* ``uhf`` (number of unpaired electrons, ``multiplicity - 1``) maps to
  ``unpaired_electrons``.
* ``spin_channels`` selects restricted (1) or unrestricted (2) orbitals. This
  high-level interface defaults open-shell systems to unrestricted and submits
  that explicit choice to either CPU or CUDA.
"""

from __future__ import annotations

import ctypes
import math
import operator
import struct
import typing
import weakref
from dataclasses import dataclass, replace
from typing import (
    TYPE_CHECKING,
    ClassVar,
    SupportsFloat,
    SupportsIndex,
)

import numpy as np
import numpy.typing as npt

from . import batching, library
from ._array_batch import (
    ArrayBatch,
    ArrayBatchResult,
    compute_arrays,
)
from ._array_batch import (
    _compute_array_batch as _compute_array_batch,
)
from ._array_batch import (
    _validate_array_devices_before_export as _validate_array_devices_before_export,
)
from ._batch_plan import BatchExecutionPlan, atom_bounded_batches
from ._hessian import (
    _compute_numerical_hessians,
)
from ._hessian import (
    _hessian_displacement_chunks as _hessian_displacement_chunks,
)
from ._hessian import (
    _validated_hessian_step as _validated_hessian_step,
)
from .exceptions import XTBloomNotSupportedError, XTBloomRuntimeError, XTBloomValueError

if TYPE_CHECKING:
    import builtins
    from collections.abc import Callable, Sequence
    from types import TracebackType

# --- periodic-table helpers (mirrors tblite.interface) ---------------------------


ELEMENT_SYMBOLS = [
    *["H", "He"],
    *["Li", "Be", "B", "C", "N", "O", "F", "Ne"],
    *["Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar"],
    *["K", "Ca"],
    *["Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"],
    *["Ga", "Ge", "As", "Se", "Br", "Kr"],
    *["Rb", "Sr"],
    *["Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd"],
    *["In", "Sn", "Sb", "Te", "I", "Xe"],
    *["Cs", "Ba"],
    *[
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Pm",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
    ],
    *["Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"],
    *["Tl", "Pb", "Bi", "Po", "At", "Rn"],
    *["Fr", "Ra"],
    *[
        "Ac",
        "Th",
        "Pa",
        "U",
        "Np",
        "Pu",
        "Am",
        "Cm",
        "Bk",
        "Cf",
        "Es",
        "Fm",
        "Md",
        "No",
    ],
    *["Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn"],
    *["Nh", "Fl", "Mc", "Lv", "Ts", "Og"],
]

SYMBOL_TO_NUMBER = {symbol: number + 1 for number, symbol in enumerate(ELEMENT_SYMBOLS)}

_SCC_MIXER_ALIASES = {
    "modified_broyden": library.SCC_MIXER_MODIFIED_BROYDEN,
}
_DETERMINISM_ALIASES = {
    "default": library.DETERMINISM_DEFAULT,
    "reproducible": library.DETERMINISM_REPRODUCIBLE,
}


def _as_integer(name: str, value: object) -> int:
    """Return an exact integer without silently truncating floats."""
    if isinstance(value, bool | np.bool_):
        raise XTBloomValueError(f"{name} must be an integer")
    try:
        # The runtime contract is validated below: only objects with a truthy
        # ``__index__`` succeed, and anything else raises XTBloomValueError.
        return int(operator.index(typing.cast("SupportsIndex", value)))
    except TypeError:
        raise XTBloomValueError(f"{name} must be an integer") from None


def symbols_to_numbers(symbols: Sequence[str]) -> list[int]:
    """Convert a list of atomic symbols to atomic numbers."""
    return [SYMBOL_TO_NUMBER[symbol] for symbol in symbols]


def numbers_to_symbols(numbers: Sequence[int]) -> list[str]:
    """Convert a list of atomic numbers to atomic symbols."""
    symbols = []
    for value in numbers:
        number = _as_integer("atomic number", value)
        if number < 1 or number > len(ELEMENT_SYMBOLS):
            raise XTBloomValueError("atomic numbers must lie between 1 and 118")
        symbols.append(ELEMENT_SYMBOLS[number - 1])
    return symbols


# --- supported methods -------------------------------------------------------------

_SUPPORTED_METHODS = {
    "GFN1-xTB": library.MODEL_GFN1_XTB,
    "GFN1": library.MODEL_GFN1_XTB,
    "GFN2-xTB": library.MODEL_GFN2_XTB,
    "GFN2": library.MODEL_GFN2_XTB,
}

_BACKENDS = {
    "auto": library.BACKEND_AUTO,
    "cpu": library.BACKEND_CPU,
    "cuda": library.BACKEND_CUDA,
}


def _default_spin_channels(uhf: int) -> int:
    """Pick the tblite-compatible spin-polarization default for a spin state."""
    return 2 if uhf != 0 else 1


def _resolve_uhf(uhf: int | None, multiplicity: int | None) -> int:
    """Resolve the number of unpaired electrons from ``uhf`` and/or ``multiplicity``."""
    if multiplicity is not None:
        multiplicity = _as_integer("multiplicity", multiplicity)
        if multiplicity < 1:
            raise XTBloomValueError("multiplicity must be a positive integer")
        unpaired = multiplicity - 1
        if uhf is not None and _as_integer("uhf", uhf) != unpaired:
            raise XTBloomValueError(
                f"uhf={uhf} is inconsistent with multiplicity={multiplicity}"
            )
        return unpaired
    unpaired = _as_integer("uhf", uhf) if uhf is not None else 0
    if unpaired < 0:
        raise XTBloomValueError("uhf must be nonnegative")
    return unpaired


# --- point charges ------------------------------------------------------------------


@dataclass(frozen=True)
class PointCharge:
    """An external point charge participating in every SCC iteration.

    Parameters
    ----------
    positions : (n, 3) array, bohr
        Cartesian positions of the point charges.
    charges : (n,) array, elementary-charge units
        Point-charge values.
    gammas : (n,) array, Hartree
        Explicit point-site screening (softened Coulomb parameter). This is a
        model parameter, not an optimizable degree of freedom; the C ABI
        requires it whenever point charges are present.
    """

    positions: np.ndarray
    charges: np.ndarray
    gammas: np.ndarray

    def __post_init__(self) -> None:
        """Validate and normalize point-charge arrays."""
        positions = np.asarray(self.positions, dtype=float)
        charges = np.asarray(self.charges, dtype=float)
        gammas = np.asarray(self.gammas, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise XTBloomValueError("point charge positions must have shape (n, 3)")
        if charges.shape != (len(positions),):
            raise XTBloomValueError("point charge values must match the position count")
        if gammas.shape != (len(positions),):
            raise XTBloomValueError("point charge gammas must match the position count")
        if len(positions) == 0:
            raise XTBloomValueError("point charges must be nonempty")
        if not (
            np.isfinite(positions).all()
            and np.isfinite(charges).all()
            and np.isfinite(gammas).all()
        ):
            raise XTBloomValueError("point charge inputs must be finite")
        object.__setattr__(self, "positions", np.ascontiguousarray(positions))
        object.__setattr__(self, "charges", np.ascontiguousarray(charges))
        object.__setattr__(self, "gammas", np.ascontiguousarray(gammas))


@dataclass(frozen=True)
class ChargeResponse:
    """A periodic per-atom SCC shift ``b`` and symmetric response matrix ``A``.

    For each molecule the periodic QM/MM coupling contributes an SCC shift
    ``b + A q`` on the atomic-charge channel and a variational energy
    ``q^T b + 0.5 q^T A q``, where ``q`` is the atomic charge vector. ``b`` is
    a per-atom potential shift (length ``n``) and ``A`` is the row-major
    symmetric response matrix with shape ``(n, n)``.  Both are treated as
    constant operators: derivatives of ``b`` and ``A`` with respect to
    coordinates are outside xTBloom and are not included in the forces.

    Parameters
    ----------
    shifts : (n,) array, Hartree/e
        Per-atom SCC potential shift ``b``.
    matrix : (n, n) array, Hartree/e^2
        Symmetric charge-response matrix ``A`` (validated for exact symmetry
        by the native compute call).
    """

    shifts: np.ndarray
    matrix: np.ndarray

    def __post_init__(self) -> None:
        """Validate and normalize the response operator arrays."""
        shifts = np.asarray(self.shifts, dtype=float)
        matrix = np.asarray(self.matrix, dtype=float)
        if shifts.ndim != 1:
            raise XTBloomValueError("charge response shifts must be one-dimensional")
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise XTBloomValueError("charge response matrix must be square")
        if matrix.shape[0] != shifts.size:
            raise XTBloomValueError("charge response matrix must match the shift count")
        if not (np.isfinite(shifts).all() and np.isfinite(matrix).all()):
            raise XTBloomValueError("charge response inputs must be finite")
        object.__setattr__(self, "shifts", np.ascontiguousarray(shifts))
        object.__setattr__(self, "matrix", np.ascontiguousarray(matrix))


# --- structures --------------------------------------------------------------------


def _normalize_efield(efield: np.ndarray | list[float] | None) -> np.ndarray | None:
    """Validate and freeze a uniform external electric field vector.

    The field is a length-three vector in Hartree per elementary charge per
    bohr (atomic units). ``None`` leaves the structure field-free.
    """
    if efield is None:
        return None
    value = np.asarray(efield, dtype=float)
    if value.ndim != 1 or value.shape[0] != 3:
        raise XTBloomValueError("efield must be a vector of length 3")
    if not np.isfinite(value).all():
        raise XTBloomValueError("efield must be finite")
    if np.any(value != 0.0):
        return np.ascontiguousarray(value)
    return None


def _normalize_pbc(pbc: object) -> bool:
    """Normalize the released periodicity contract to full 3D or molecular.

    The native ABI reserves one- and two-dimensional masks, but this Python
    surface deliberately does not turn a partial mask into an XYZ request.
    Integer ``0``/``1`` vectors are accepted as a convenience for data-model
    adapters; arbitrary numeric truthiness is rejected so malformed metadata
    cannot silently change the topology.
    """
    if isinstance(pbc, bool | np.bool_):
        values = np.full(3, bool(pbc), dtype=bool)
    else:
        values = np.asarray(pbc)
        if values.ndim != 1 or values.shape != (3,):
            raise XTBloomValueError("pbc must be a boolean or a length-three sequence")
        if values.dtype.kind == "b" or (
            values.dtype.kind in "iu" and np.all((values == 0) | (values == 1))
        ):
            values = np.asarray(values, dtype=bool)
        else:
            raise XTBloomValueError("pbc must contain only boolean or exact 0/1 values")
    if np.any(values) and not np.all(values):
        raise XTBloomNotSupportedError(
            "only full XYZ periodicity is supported; one- and two-dimensional "
            "periodic axes are reserved but not implemented"
        )
    return bool(np.all(values))


def _valid_lattice_cell_3d(cell: np.ndarray) -> bool:
    """Mirror the native scale-aware binary64 3D cell predicate.

    Scaling each row before evaluating the orientation avoids accepting a cell
    solely because a large physical scale overflowed an unscaled determinant.
    The threshold matches the native ``64 * DBL_EPSILON`` condition, while the
    native layer remains the final authority for descriptor validation.
    """
    normalized = np.empty((3, 3), dtype=np.float64)
    for row_index in range(3):
        row = cell[row_index]
        maximum = float(np.max(np.abs(row)))
        if not math.isfinite(maximum) or not maximum > 0.0:
            return False
        scaled = row / maximum
        norm = float(np.sqrt(np.dot(scaled, scaled)))
        if not math.isfinite(norm) or not norm > 0.0:
            return False
        normalized[row_index] = scaled / norm
    determinant = float(np.dot(normalized[0], np.cross(normalized[1], normalized[2])))
    return math.isfinite(determinant) and determinant > 2.0**-46


def _normalize_periodic(
    cell: np.ndarray | Sequence[float] | None, pbc: object
) -> tuple[np.ndarray | None, int]:
    """Validate and freeze one optional native 3D direct cell.

    ``cell`` uses row-major direct lattice vectors in bohr.  Molecular inputs
    intentionally normalize to ``(None, PERIODIC_AXES_NONE)`` even when an
    upstream data model carries an unused cell, because the native ABI requires
    an all-zero cell for a ``NONE`` item.  A periodic request, by contrast,
    requires an explicit finite, right-handed, nonsingular cell and never
    guesses a unit cell for missing metadata.
    """
    periodic = _normalize_pbc(pbc)
    if not periodic:
        return None, library.PERIODIC_AXES_NONE
    if cell is None:
        raise XTBloomValueError("a periodic structure requires a 3x3 cell matrix")
    try:
        matrix = np.asarray(cell, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise XTBloomValueError("cell must be a 3x3 finite matrix in bohr") from None
    if matrix.shape != (3, 3):
        raise XTBloomValueError("cell must have shape (3, 3)")
    if not np.isfinite(matrix).all():
        raise XTBloomValueError("cell must be finite")
    matrix = np.ascontiguousarray(matrix, dtype=np.float64)
    if not _valid_lattice_cell_3d(matrix):
        raise XTBloomValueError("cell must be finite, right-handed, and nonsingular")
    return matrix, library.PERIODIC_AXES_XYZ


_UNSET = object()


class Structure:
    """A molecular or full-3D-periodic structure with fixed atom topology.

    Coordinates (bohr), total charge, number of unpaired electrons, and spin
    channels can be updated through :meth:`update` without rebuilding the
    object.  A periodic cell is a row-major direct lattice in bohr.  Only
    ``pbc=False`` (molecular) and full ``pbc=True``/``[True, True, True]`` are
    released; partial periodicity is rejected explicitly.
    """

    def __init__(
        self,
        numbers: np.ndarray | list[int] | Sequence[str],
        positions: np.ndarray,
        charge: float = 0.0,
        uhf: int | None = None,
        multiplicity: int | None = None,
        spin_channels: int | None = None,
        point_charges: PointCharge | None = None,
        charge_response: ChargeResponse | None = None,
        efield: np.ndarray | list[float] | None = None,
        cell: np.ndarray | Sequence[float] | None = None,
        pbc: object = False,
    ) -> None:
        object_numbers = np.asarray(numbers, dtype=object)
        raw_numbers = np.asarray(numbers)
        if raw_numbers.ndim != 1 or raw_numbers.size == 0:
            raise XTBloomValueError("expected a nonempty one-dimensional numbers array")

        object_symbols = raw_numbers.dtype.kind == "O" and all(
            isinstance(value, str) for value in raw_numbers
        )
        if raw_numbers.dtype.kind in "US" or object_symbols:
            numbers = np.asarray(
                symbols_to_numbers([str(value) for value in raw_numbers]),
                dtype=np.int64,
            )
        else:
            if raw_numbers.dtype.kind in "bc" or (
                any(isinstance(value, bool | np.bool_) for value in object_numbers.flat)
            ):
                raise XTBloomValueError("atomic numbers must be exact integers")
            try:
                numeric_numbers = np.asarray(raw_numbers, dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                raise XTBloomValueError(
                    "atomic numbers must be exact integers"
                ) from None
            if (
                not np.isfinite(numeric_numbers).all()
                or not np.equal(numeric_numbers, np.floor(numeric_numbers)).all()
            ):
                raise XTBloomValueError("atomic numbers must be exact integers")
            if (numeric_numbers < 1).any() or (numeric_numbers > 118).any():
                raise XTBloomValueError("atomic numbers must lie between 1 and 118")
            numbers = np.asarray(numeric_numbers, dtype=np.int64)
        positions = np.asarray(positions, dtype=float)

        if (numbers < 1).any() or (numbers > 118).any():
            raise XTBloomValueError("atomic numbers must lie between 1 and 118")
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise XTBloomValueError("positions must have shape (n, 3)")
        if positions.shape[0] != numbers.size:
            raise XTBloomValueError("dimension mismatch between numbers and positions")
        if not np.isfinite(positions).all():
            raise XTBloomValueError("positions must be finite")

        unpaired = _resolve_uhf(uhf, multiplicity)
        if not math.isfinite(float(charge)):
            raise XTBloomValueError("charge must be finite")
        resolved_spin = (
            _default_spin_channels(unpaired)
            if spin_channels is None
            else _as_integer("spin_channels", spin_channels)
        )
        if resolved_spin not in (1, 2):
            raise XTBloomValueError(
                "spin_channels must be 1 (restricted) or 2 (unrestricted)"
            )
        normalized_cell, periodic_axes = _normalize_periodic(cell, pbc)

        self._numbers = np.ascontiguousarray(numbers, dtype=np.int32)
        self._positions = np.ascontiguousarray(positions, dtype=np.float64)
        self._charge = float(charge)
        self._uhf = unpaired
        self._spin_channels = resolved_spin
        self._point_charges = point_charges
        self._charge_response = charge_response
        self._efield = _normalize_efield(efield)
        self._cell = normalized_cell
        self._periodic_axes = periodic_axes

    def __len__(self) -> int:
        """Return the fixed atom count."""
        return int(self._numbers.size)

    @property
    def numbers(self) -> np.ndarray:
        """Atomic numbers (int32, length ``n``)."""
        return self._numbers

    @property
    def positions(self) -> np.ndarray:
        """Cartesian coordinates in bohr (float64, shape ``(n, 3)``)."""
        return self._positions

    @property
    def charge(self) -> float:
        """Total molecular charge in elementary-charge units."""
        return self._charge

    @property
    def uhf(self) -> int:
        """Number of unpaired electrons (``multiplicity - 1``)."""
        return self._uhf

    @property
    def multiplicity(self) -> int:
        """Total spin multiplicity."""
        return self._uhf + 1

    @property
    def spin_channels(self) -> int:
        """Orbital channels: 1 restricted or 2 unrestricted."""
        return self._spin_channels

    @property
    def point_charges(self) -> PointCharge | None:
        """External point charges attached to this structure, if any."""
        return self._point_charges

    @property
    def charge_response(self) -> ChargeResponse | None:
        """Periodic SCC shift ``b`` and response matrix ``A``, if any."""
        return self._charge_response

    @property
    def efield(self) -> np.ndarray | None:
        """Uniform external electric field in atomic units, if any.

        The field vector is a length-three float64 array (Hartree per
        elementary charge per bohr). ``None`` means no field attachment.
        """
        return self._efield

    @property
    def cell(self) -> np.ndarray | None:
        """Direct 3x3 lattice matrix in bohr, or ``None`` for molecules."""
        return self._cell

    @property
    def pbc(self) -> bool:
        """Whether this structure uses the released full XYZ periodicity."""
        return self._periodic_axes == library.PERIODIC_AXES_XYZ

    @property
    def periodic_axes(self) -> int:
        """Native periodicity mask (``NONE`` or released ``XYZ``)."""
        return self._periodic_axes

    def update(
        self,
        positions: np.ndarray | None = None,
        charge: float | None = None,
        uhf: int | None = None,
        multiplicity: int | None = None,
        spin_channels: int | None = None,
        cell: np.ndarray | Sequence[float] | object | None = _UNSET,
        pbc: object = _UNSET,
    ) -> None:
        """Update coordinates and electronic/spin state in place.

        Parameters
        ----------
        positions : optional, (n, 3) bohr
            Cartesian coordinates to replace the current ones.
        charge : optional, float
            Total molecular charge.
        uhf : optional, int
            Number of unpaired electrons.
        multiplicity : optional, int
            Total spin multiplicity (alternative to ``uhf``).
        spin_channels : optional, int
            Orbital channels (1 restricted / 2 unrestricted).
        cell : optional, (3, 3) bohr
            Direct lattice matrix.  When omitted, the existing cell is kept;
            when ``pbc=False`` the normalized molecular state has no cell.
        pbc : optional, bool or length-three boolean sequence
            Periodicity to use with ``cell``.  Only full XYZ periodicity is
            supported.
        """
        # Validate every candidate before mutating the object.  This keeps a
        # failed multi-field update transactional instead of leaving, for
        # example, new coordinates paired with an invalid spin request.
        next_positions = self._positions
        next_charge = self._charge
        next_uhf = self._uhf
        next_spin_channels = self._spin_channels
        next_cell = self._cell
        next_periodic_axes = self._periodic_axes

        if positions is not None:
            candidate_positions = np.asarray(positions, dtype=float)
            if candidate_positions.shape != self._positions.shape:
                raise XTBloomValueError(
                    "updated positions must keep the original shape"
                )
            if not np.isfinite(candidate_positions).all():
                raise XTBloomValueError("positions must be finite")
            next_positions = np.ascontiguousarray(candidate_positions, dtype=np.float64)
        if charge is not None:
            if not math.isfinite(float(charge)):
                raise XTBloomValueError("charge must be finite")
            next_charge = float(charge)
        if uhf is not None or multiplicity is not None:
            next_uhf = _resolve_uhf(uhf, multiplicity)
            if spin_channels is None:
                next_spin_channels = _default_spin_channels(next_uhf)
        if spin_channels is not None:
            next_spin_channels = _as_integer("spin_channels", spin_channels)
            if next_spin_channels not in (1, 2):
                raise XTBloomValueError(
                    "spin_channels must be 1 (restricted) or 2 (unrestricted)"
                )
        if cell is not _UNSET or pbc is not _UNSET:
            candidate_cell = self._cell if cell is _UNSET else cell
            candidate_pbc = self.pbc if pbc is _UNSET else pbc
            next_cell, next_periodic_axes = _normalize_periodic(
                typing.cast("np.ndarray | Sequence[float] | None", candidate_cell),
                candidate_pbc,
            )

        self._positions = next_positions
        self._charge = next_charge
        self._uhf = next_uhf
        self._spin_channels = next_spin_channels
        self._cell = next_cell
        self._periodic_axes = next_periodic_axes


# --- contexts ----------------------------------------------------------------------


def _destroy_native_context(
    library_instance: ctypes.CDLL, handle: ctypes.c_void_p
) -> None:
    """Destroy one native context; used by explicit close and finalization."""
    library_instance.xtbloom_context_destroy(handle)


class _CachedPlanSlot:
    """Lazy fixed-topology :class:`library.Plan` owner bound to a :class:`Context`.

    Routing high-level ``Calculator`` and single-chunk ``BatchCalculator`` calls
    through this wrapper avoids re-creating/re-validating topology on steady-state
    geometry updates while still dispatching through :func:`library.compute_checked`
    so per-call ``ComputeOptions`` hooks continue to observe ``scc_start_mode``.
    """

    def __init__(self, context: Context, key: tuple[object, ...]) -> None:
        self.context = context
        self.key = key
        self.plan: library.Plan | None = None
        self._unsupported = False

    def close(self) -> None:
        if self.plan is not None:
            self.plan.destroy()
            self.plan = None

    def _execute_checked(
        self,
        batch: library.Batch,
        options: library.ComputeOptions,
        result: library.BatchResult,
    ) -> None:
        context_handle = self.context._create()
        if self._unsupported:
            library.compute_checked(context_handle, batch, options, result)
            return
        if self.plan is None:
            try:
                self.plan = self.context.create_plan(batch, options)
            except XTBloomRuntimeError as error:
                if error.status in (
                    library.STATUS_NOT_SUPPORTED,
                    library.STATUS_NOT_IMPLEMENTED,
                ):
                    self._unsupported = True
                    library.compute_checked(context_handle, batch, options, result)
                    return
                raise
        self.plan.compute(batch, options, result)


class Context:
    """Ownership wrapper around a ``xtbloom_context_t``.

    The C context keeps its worker pools and numerical caches for the lifetime
    of the object, so a single context should be reused across geometry
    updates and steady-state calls. Creates and destroys the native context on
    enter/exit.
    """

    def __init__(
        self,
        backend: str | int = "auto",
        device_id: int | None = None,
        cpu_threads: int = 1,
        stream: int | None = None,
    ) -> None:
        if isinstance(backend, str):
            try:
                self._requested = _BACKENDS[backend]
            except KeyError:
                raise XTBloomValueError(f"unknown backend {backend!r}") from None
        else:
            if int(backend) not in (
                library.BACKEND_AUTO,
                library.BACKEND_CPU,
                library.BACKEND_CUDA,
            ):
                raise XTBloomValueError(f"unknown backend {backend!r}")
            self._requested = int(backend)
        self._device_id = -1 if device_id is None else int(device_id)
        self._cpu_threads = int(cpu_threads)
        if self._cpu_threads < 0:
            raise XTBloomValueError("cpu_threads must be nonnegative")
        if stream is not None:
            stream = int(stream)
            if stream <= 0:
                raise XTBloomValueError("stream must be a positive CUstream handle")
            if self._requested == library.BACKEND_CPU:
                raise XTBloomValueError(
                    "a native GPU stream cannot be attached to the CPU backend"
                )
        self._stream = stream
        self._handle = None
        self._backend: int | None = None
        self._finalizer: weakref.finalize | None = None
        self._plans: weakref.WeakSet[library.Plan] = weakref.WeakSet()
        self._cached_plan_slot: _CachedPlanSlot | None = None
        # Tracks whether the native context holds a whole-batch converged
        # checkpoint that a later strict WARM request on the same context may
        # consume. Mirrors the native readiness gate: set only when every
        # system of the previous high-level call fully converged, cleared on
        # close (the native checkpoint dies with the context).
        self._warm_ready = False
        self._context_warm_ready = False

    def _create(self) -> ctypes.c_void_p:
        if self._handle is not None:
            return self._handle
        library_instance = library.load_library()
        options = library.ContextOptions()
        library._check_init(
            "xtbloom_context_options_init",
            library_instance.xtbloom_context_options_init(
                ctypes.byref(options), ctypes.sizeof(options)
            ),
        )
        options.backend = self._requested
        options.device_id = self._device_id
        options.cpu_threads = self._cpu_threads
        options.stream = ctypes.c_void_p(self._stream or 0)
        handle = ctypes.c_void_p()
        status = library_instance.xtbloom_context_create(
            ctypes.byref(options), ctypes.byref(handle)
        )
        if status == library.STATUS_BACKEND_UNAVAILABLE:
            raise XTBloomRuntimeError(
                f"backend unavailable: {library.get_last_error()}", status
            )
        if status != library.STATUS_SUCCESS:
            raise XTBloomRuntimeError(
                f"xtbloom_context_create failed with {library.status_string(status)}: "
                f"{library.get_last_error()}",
                status,
            )
        self._handle = handle
        self._backend = library_instance.xtbloom_context_get_backend(handle)
        # Keep both the CDLL and the native handle alive in the finalizer so
        # contexts are reclaimed even when users follow the concise examples
        # and do not call close() explicitly.
        self._finalizer = weakref.finalize(
            self, _destroy_native_context, library_instance, handle
        )
        return self._handle

    @property
    def backend(self) -> int:
        """The resolved backend (CPU or CUDA)."""
        self._create()
        assert self._backend is not None  # _create() always resolves the backend
        return self._backend

    @property
    def device_id(self) -> int:
        """The backend device id (``-1`` for CPU)."""
        handle = self._create()
        return int(library.load_library().xtbloom_context_get_device_id(handle))

    @property
    def stream(self) -> int | None:
        """The native ``CUstream`` handle attached to this context, if any.

        ``None`` means the context uses the CUDA legacy default stream; the
        DLPack consumer in :class:`ArrayBatch` translates that to the DLPack
        stream value ``1``.
        """
        return self._stream

    def close(self) -> None:
        """Release the native context and its persistent resources."""
        if self._cached_plan_slot is not None:
            self._cached_plan_slot.close()
            self._cached_plan_slot = None
        if self._handle is not None:
            for plan in list(self._plans):
                plan.destroy()
            if self._finalizer is not None and self._finalizer.alive:
                self._finalizer()
            self._handle = None
            self._backend = None
            self._finalizer = None
            # A new native context created later starts without a checkpoint.
            self._warm_ready = False
            self._context_warm_ready = False

    def _select_cached_plan_slot(
        self, key: tuple[object, ...], *, preserve_existing_for_warm: bool
    ) -> _CachedPlanSlot:
        slot = self._cached_plan_slot
        if slot is not None and slot.key == key:
            return slot
        if preserve_existing_for_warm and slot is not None and slot.plan is not None:
            return slot
        return self._reset_cached_plan_slot(key)

    def _reset_cached_plan_slot(self, key: tuple[object, ...]) -> _CachedPlanSlot:
        if self._cached_plan_slot is not None:
            self._cached_plan_slot.close()
        slot = _CachedPlanSlot(self, key)
        self._cached_plan_slot = slot
        return slot

    def create_plan(
        self, batch: library.Batch, options: library.ComputeOptions
    ) -> library.Plan:
        """Create a fixed-topology plan bound to this context.

        The low-level ``batch`` descriptor fixes the immutable topology; the
        returned plan reuses topology and workspace across repeated
        ``plan.compute`` calls (geometry may change). The plan must be
        destroyed before the context.
        """
        handle = self._create()
        plan = library.Plan(handle, batch, options, self)
        self._plans.add(plan)
        return plan

    def __enter__(self) -> Context:  # noqa: PYI034 - Python 3.10 lacks typing.Self
        """Create the native context and return this owner."""
        self._create()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the native context when leaving a ``with`` block."""
        self.close()


# --- low-level batch execution ----------------------------------------------------


@dataclass
class _ComputedBatch:
    """Raw native results and diagnostics for one ragged batch."""

    energies: np.ndarray
    forces: np.ndarray
    charges: np.ndarray
    point_charge_forces: np.ndarray | None
    dipole_moments: np.ndarray | None
    strain_derivatives: np.ndarray | None
    scc_iterations: np.ndarray
    scc_converged: np.ndarray
    per_system_status: np.ndarray
    result_flags: int
    atom_offsets: np.ndarray
    point_offsets: np.ndarray | None
    keepalive: list[np.ndarray]


def _pack_charge_responses(
    structures: Sequence[Structure],
) -> tuple[list[int], np.ndarray, np.ndarray] | None:
    """Pack optional per-system response operators without penalizing common batches.

    Most callers do not provide periodic charge-response operators. Detect
    that case before constructing dense square matrices so ordinary inference
    remains linear in the input size. When any system has a response, systems
    without one receive explicit zero operators because the public C ABI uses
    one batch-wide descriptor set.
    """
    responses = [structure.charge_response for structure in structures]
    if not any(response is not None for response in responses):
        return None

    offsets = [0]
    shift_parts: list[np.ndarray] = []
    matrix_parts: list[np.ndarray] = []
    for structure, response in zip(structures, responses, strict=True):
        atom_count = len(structure)
        if response is None:
            shift_parts.append(np.zeros(atom_count, dtype=np.float64))
            matrix_parts.append(np.zeros(atom_count * atom_count, dtype=np.float64))
        else:
            if response.shifts.size != atom_count:
                raise XTBloomValueError(
                    "charge response shifts must match the atom count"
                )
            shift_parts.append(np.asarray(response.shifts, dtype=np.float64).ravel())
            matrix_parts.append(np.asarray(response.matrix, dtype=np.float64).ravel())
        offsets.append(offsets[-1] + int(matrix_parts[-1].size))
    shifts = (
        np.concatenate(shift_parts) if shift_parts else np.empty(0, dtype=np.float64)
    )
    matrices = (
        np.concatenate(matrix_parts) if matrix_parts else np.empty(0, dtype=np.float64)
    )
    return offsets, shifts, matrices


def _pack_periodic_descriptors(
    structures: Sequence[Structure],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Pack one batch-wide native cell/periodicity descriptor pair.

    The ABI requires a descriptor for every system when any batch member is
    periodic.  Molecular peers therefore receive an all-zero cell and the
    ``NONE`` mask, while periodic peers retain their validated row-major cell
    in bohr.  A wholly molecular batch omits the ABI-v4 suffix to preserve the
    historical request shape and plan identity.
    """
    if not any(structure.pbc for structure in structures):
        return None
    nsystems = len(structures)
    cells = np.zeros((nsystems, 9), dtype=np.float64)
    axes = np.full(nsystems, library.PERIODIC_AXES_NONE, dtype=np.int32)
    for index, structure in enumerate(structures):
        if structure.pbc:
            assert structure.cell is not None
            cells[index] = np.asarray(structure.cell, dtype=np.float64).ravel()
            axes[index] = structure.periodic_axes
    return cells.ravel(), axes


# --- auto batch sizing --------------------------------------------------------

# Automatic sizing is deliberately conservative because CUDA workspace cost
# also depends on basis, spin, embedding, and per-system matrix extents. The
# estimate chooses an initial chunk size; allocation-failure retry below is the
# correctness backstop when a workload costs more than this atom proxy predicts.
_AUTO_BATCH_MEMORY_FRACTION = 0.5
_AUTO_BATCH_RESERVE_BYTES = 1_000_000_000
_AUTO_BATCH_BYTES_PER_ATOM = 400_000
_AUTO_BATCH_MAX_ATOMS = 65_536
_AUTO_BATCH_FALLBACK_MAX_ATOMS = 4_096


def _slice_by_total_atoms(
    structures: Sequence[Structure], max_total_atoms: int
) -> list[list[Structure]]:
    """Split *structures* into contiguous chunks of at most ``max_total_atoms``.

    A single system larger than the limit forms its own oversized chunk because
    systems are indivisible at the public C ABI. Thus the limit bounds grouped
    systems, while an oversized individual system is still attempted once.
    """
    if max_total_atoms < 1:
        raise XTBloomValueError("auto batch size must be a positive atom count")
    chunks: list[list[Structure]] = []
    current: list[Structure] = []
    current_atoms = 0
    for structure in structures:
        atoms = len(structure)
        if atoms > max_total_atoms:
            if current:
                chunks.append(current)
                current = []
                current_atoms = 0
            chunks.append([structure])
            continue
        if current and current_atoms + atoms > max_total_atoms:
            chunks.append(current)
            current = []
            current_atoms = 0
        current.append(structure)
        current_atoms += atoms
    if current:
        chunks.append(current)
    return chunks


def _merge_computed(
    computed_batches: Sequence[_ComputedBatch],
    structures: Sequence[Structure],
) -> _ComputedBatch:
    """Concatenate per-chunk results and rebase offsets into one public batch.

    Each chunk returns offsets relative to that chunk; the merged result must
    expose offsets relative to the complete structure list so ``BatchResult``
    slicing and indexing work uniformly.
    """
    point_batches = [
        batch.point_charge_forces
        for batch in computed_batches
        if batch.point_charge_forces is not None
    ]
    atom_offsets = [0]
    point_offsets = [0]
    for structure in structures:
        atom_offsets.append(atom_offsets[-1] + len(structure))
        point_offsets.append(
            point_offsets[-1] + len(structure.point_charges.charges)
            if structure.point_charges is not None
            else point_offsets[-1]
        )
    keepalive: list[np.ndarray] = []
    for batch in computed_batches:
        keepalive.extend(batch.keepalive)
    return _ComputedBatch(
        energies=np.concatenate([batch.energies for batch in computed_batches]),
        forces=np.concatenate([batch.forces for batch in computed_batches], axis=0),
        charges=np.concatenate([batch.charges for batch in computed_batches], axis=0),
        point_charge_forces=(
            np.concatenate(point_batches, axis=0) if point_batches else None
        ),
        dipole_moments=(
            np.concatenate([batch.dipole_moments for batch in computed_batches], axis=0)
            if any(batch.dipole_moments is not None for batch in computed_batches)
            else None
        ),
        strain_derivatives=(
            np.concatenate(
                [
                    batch.strain_derivatives
                    if batch.strain_derivatives is not None
                    else np.full((len(batch.energies), 9), np.nan, dtype=np.float64)
                    for batch in computed_batches
                ],
                axis=0,
            )
            if any(batch.strain_derivatives is not None for batch in computed_batches)
            else None
        ),
        scc_iterations=np.concatenate(
            [batch.scc_iterations for batch in computed_batches]
        ),
        scc_converged=np.concatenate(
            [batch.scc_converged for batch in computed_batches]
        ),
        per_system_status=np.concatenate(
            [batch.per_system_status for batch in computed_batches]
        ),
        result_flags=_merged_result_flags(computed_batches),
        atom_offsets=np.asarray(atom_offsets, dtype=np.int64),
        point_offsets=np.asarray(point_offsets, dtype=np.int64)
        if any(batch.point_offsets is not None for batch in computed_batches)
        else None,
        keepalive=keepalive,
    )


def _merged_result_flags(computed_batches: Sequence[_ComputedBatch]) -> int:
    """Preserve every batch-wide result qualifier produced by any chunk."""
    flags = 0
    for batch in computed_batches:
        flags |= batch.result_flags
    return flags


def _restore_computed_order(
    computed: _ComputedBatch,
    plan: BatchExecutionPlan,
    structures: Sequence[Structure],
) -> _ComputedBatch:
    """Scatter complete system slices, including failed NaNs, by input ordinal.

    Atom and point-charge offsets belong to the execution order until this
    boundary. Rebase both independently; a zero-point system still owns its
    canonical system diagnostics and any dipole/strain row.
    """
    inverse = np.asarray(plan.inverse_indices, dtype=np.int64)

    def restore_ragged(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [values[offsets[index] : offsets[index + 1]] for index in inverse],
            axis=0,
        )

    atom_offsets = np.cumsum([0, *(len(structure) for structure in structures)])
    point_offsets = (
        np.cumsum(
            [
                0,
                *(
                    len(structure.point_charges.charges)
                    if structure.point_charges is not None
                    else 0
                    for structure in structures
                ),
            ]
        )
        if computed.point_offsets is not None
        else None
    )
    return _ComputedBatch(
        energies=computed.energies[inverse],
        forces=restore_ragged(computed.forces, computed.atom_offsets),
        charges=restore_ragged(computed.charges, computed.atom_offsets),
        point_charge_forces=(
            restore_ragged(computed.point_charge_forces, computed.point_offsets)
            if computed.point_charge_forces is not None
            and computed.point_offsets is not None
            else None
        ),
        dipole_moments=(
            computed.dipole_moments[inverse]
            if computed.dipole_moments is not None
            else None
        ),
        strain_derivatives=(
            computed.strain_derivatives[inverse]
            if computed.strain_derivatives is not None
            else None
        ),
        scc_iterations=computed.scc_iterations[inverse],
        scc_converged=computed.scc_converged[inverse],
        per_system_status=computed.per_system_status[inverse],
        result_flags=computed.result_flags,
        atom_offsets=np.asarray(atom_offsets, dtype=np.int64),
        point_offsets=(
            np.asarray(point_offsets, dtype=np.int64)
            if point_offsets is not None
            else None
        ),
        keepalive=computed.keepalive,
    )


def _split_chunk_near_half(
    structures: Sequence[Structure],
) -> tuple[Sequence[Structure], Sequence[Structure]]:
    """Split a multi-system chunk near half its total atoms, preserving order."""
    if len(structures) < 2:
        raise XTBloomValueError("cannot split an indivisible batch chunk")
    target = sum(len(structure) for structure in structures) / 2
    cumulative = 0
    split = 1
    for index, structure in enumerate(structures[:-1], start=1):
        cumulative += len(structure)
        split = index
        if cumulative >= target:
            break
    return structures[:split], structures[split:]


def _resolve_auto_batch_limit(
    context: Context,
    structures: Sequence[Structure],
) -> int:
    """Choose a fresh, bounded atom proxy for one automatic compute chunk.

    Free memory is queried for every CUDA call so another process or an earlier
    xTBloom context cannot leave a stale cached limit. The estimate intentionally
    reserves half the reported free memory plus a fixed safety allowance. It is
    only an initial grouping heuristic: workload-specific allocation failures
    are handled by splitting multi-system chunks in :meth:`BatchCalculator.compute`.
    """
    total_atoms = sum(len(structure) for structure in structures)
    return _resolve_auto_batch_limit_for_total_atoms(context, total_atoms)


def _resolve_auto_batch_limit_for_total_atoms(
    context: Context,
    total_atoms: int,
) -> int:
    """Choose an automatic atom limit without materializing input structures.

    Hessian displacements all have the same atom count. Accepting their total
    atom count directly lets that path decide a safe chunk size before it
    creates any of the ``6 * natoms`` temporary geometries.
    """
    if int(context.backend) != library.BACKEND_CUDA:
        return min(total_atoms, _AUTO_BATCH_FALLBACK_MAX_ATOMS)

    memory = library.device_memory_info(int(context.device_id))
    if memory is None:
        return min(total_atoms, _AUTO_BATCH_FALLBACK_MAX_ATOMS)

    free_bytes, _ = memory
    budget = max(
        0,
        int(free_bytes * _AUTO_BATCH_MEMORY_FRACTION) - _AUTO_BATCH_RESERVE_BYTES,
    )
    estimated_limit = max(1, budget // _AUTO_BATCH_BYTES_PER_ATOM)
    return min(total_atoms, estimated_limit, _AUTO_BATCH_MAX_ATOMS)


def _validated_auto_batch_size(
    auto_batch_size: bool | int | None,
) -> bool | int | None:
    """Validate and normalize one public automatic batch-size request."""
    if auto_batch_size is None or auto_batch_size is False:
        return auto_batch_size
    if auto_batch_size is True:
        return True
    limit = _as_integer("auto_batch_size", auto_batch_size)
    if limit <= 0:
        raise XTBloomValueError("auto_batch_size must be a positive integer")
    return limit


def _compute_batch(
    context: Context,
    structures: Sequence[Structure],
    *,
    model: int,
    max_scc_iterations: int,
    charge_tolerance: float,
    energy_tolerance: float,
    electronic_temperature: float,
    scc_mixer: int,
    scc_mixer_history: int,
    scc_mixer_damping: float,
    determinism: int,
    flags: int,
    warm_start: bool = False,
    allow_plan_cache: bool = False,
) -> _ComputedBatch:
    """Populate descriptors and run one synchronous batch or fixed-plan compute.

    ``warm_start`` seeds SCC from the previous fully converged compatible
    electronic state retained on ``context`` (native ABI-v2 ``SCC_START_WARM``).
    The first call on a context, or any call whose topology or compute policy
    does not match the predecessor, falls back to an independent FRESH solve so
    automatic warm start stays transparent to the caller.
    """
    context._create()

    # --- assemble the ragged inputs (vectorized NumPy concatenation) ----------
    nsystems = len(structures)
    atom_offsets_arr = np.empty(nsystems + 1, dtype=np.int64)
    atom_offsets_arr[0] = 0
    molecular_charges_arr = np.empty(nsystems, dtype=np.float64)
    unpaired_electrons_arr = np.empty(nsystems, dtype=np.int32)
    spin_channels_arr = np.empty(nsystems, dtype=np.int32)
    number_parts: list[np.ndarray] = []
    position_parts: list[np.ndarray] = []
    point_offsets_list = [0]
    point_position_parts: list[np.ndarray] = []
    point_value_parts: list[np.ndarray] = []
    point_gamma_parts: list[np.ndarray] = []
    packed_responses = _pack_charge_responses(structures)
    packed_periodic = _pack_periodic_descriptors(structures)
    keepalive: list = []
    field_payload = bytearray()
    field_descriptors: list[library.Interaction] = []

    running_atoms = 0
    running_points = 0
    for system_index, structure in enumerate(structures):
        numbers_i = np.asarray(structure.numbers, dtype=np.int32)
        number_parts.append(numbers_i)
        position_parts.append(np.asarray(structure.positions, dtype=np.float64).ravel())
        running_atoms += int(numbers_i.size)
        atom_offsets_arr[system_index + 1] = running_atoms
        molecular_charges_arr[system_index] = structure.charge
        unpaired_electrons_arr[system_index] = structure.uhf
        spin_channels_arr[system_index] = structure.spin_channels
        if structure.point_charges is not None:
            points = structure.point_charges
            values_i = np.asarray(points.charges, dtype=np.float64)
            point_position_parts.append(
                np.asarray(points.positions, dtype=np.float64).ravel()
            )
            point_value_parts.append(values_i)
            point_gamma_parts.append(np.asarray(points.gammas, dtype=np.float64))
            running_points += int(values_i.size)
        point_offsets_list.append(running_points)
        if structure.efield is not None:
            descriptor = library.Interaction()
            descriptor.type = library.INTERACTION_ELECTRIC_FIELD
            descriptor.flags = 0
            descriptor.system_index = system_index
            descriptor.payload_offset = len(field_payload)
            descriptor.payload_size = 32
            field_descriptors.append(descriptor)
            field_payload.extend(struct.pack("<ii3d", 1, 0, *structure.efield))

    total_atoms = running_atoms
    total_points = running_points
    atomic_numbers_arr = (
        np.concatenate(number_parts)
        if len(number_parts) > 1
        else (
            np.ascontiguousarray(number_parts[0])
            if number_parts
            else np.empty(0, dtype=np.int32)
        )
    )
    positions_arr = (
        np.concatenate(position_parts)
        if len(position_parts) > 1
        else (
            np.ascontiguousarray(position_parts[0])
            if position_parts
            else np.empty(0, dtype=np.float64)
        )
    )

    # --- bind descriptors ------------------------------------------------------
    library_instance = library.load_library()
    batch = library.Batch()
    library._check_init(
        "xtbloom_batch_init",
        library_instance.xtbloom_batch_init(ctypes.byref(batch), ctypes.sizeof(batch)),
    )
    batch.batch_size = nsystems
    batch.total_atoms = total_atoms
    batch.total_point_charges = total_points
    batch.total_charge_response_elements = (
        int(packed_responses[2].size) if packed_responses is not None else 0
    )

    def bind_array(
        descriptor_name: str,
        values: np.ndarray | Sequence[int | float],
        dtype: npt.DTypeLike,
    ) -> np.ndarray:
        owner = np.ascontiguousarray(values, dtype=dtype)
        if owner.size == 0:
            setattr(
                batch,
                descriptor_name,
                library.ConstBuffer(None, 0, library.MEMORY_HOST, 0),
            )
            return owner
        keepalive.append(owner)
        setattr(
            batch,
            descriptor_name,
            library.ConstBuffer(
                ctypes.cast(owner.ctypes.data, ctypes.c_void_p),
                owner.nbytes,
                library.MEMORY_HOST,
                0,
            ),
        )
        return owner

    bind_array("atom_offsets", atom_offsets_arr, np.int64)
    bind_array("atomic_numbers", atomic_numbers_arr, np.int32)
    bind_array("positions", positions_arr, np.float64)
    bind_array("molecular_charges", molecular_charges_arr, np.float64)
    bind_array("unpaired_electrons", unpaired_electrons_arr, np.int32)
    bind_array("spin_channels", spin_channels_arr, np.int32)

    point_offsets_arr: np.ndarray | None = None
    point_gammas_bytes = b""
    if total_points:
        point_offsets_arr = bind_array(
            "point_charge_offsets", point_offsets_list, np.int64
        )
        bind_array(
            "point_charge_positions", np.concatenate(point_position_parts), np.float64
        )
        bind_array("point_charge_values", np.concatenate(point_value_parts), np.float64)
        point_gammas_arr = bind_array(
            "point_charge_gammas", np.concatenate(point_gamma_parts), np.float64
        )
        point_gammas_bytes = point_gammas_arr.tobytes()

    response_offsets_bytes = b""
    if packed_responses is not None:
        response_offsets, response_shifts, response_matrix = packed_responses
        bind_array("atomic_potential_shifts", response_shifts, np.float64)
        response_offsets_arr = bind_array(
            "charge_response_offsets", response_offsets, np.int64
        )
        bind_array("charge_response_matrix", response_matrix, np.float64)
        response_offsets_bytes = response_offsets_arr.tobytes()

    periodic_key: tuple[bytes, bytes] | None = None
    if packed_periodic is not None:
        cell_matrices, periodic_axes = packed_periodic
        cell_arr = bind_array("cell_matrices", cell_matrices, np.float64)
        axes_arr = bind_array("periodic_axes", periodic_axes, np.int32)
        periodic_key = (cell_arr.tobytes(), axes_arr.tobytes())

    interaction_key: tuple[bytes, bytes] | None = None
    if field_descriptors:
        batch.total_interactions = len(field_descriptors)
        descriptor_owner = (library.Interaction * len(field_descriptors))(
            *field_descriptors
        )
        keepalive.append(descriptor_owner)
        batch.interaction_descriptors = library.ConstBuffer(
            ctypes.cast(descriptor_owner, ctypes.c_void_p),
            ctypes.sizeof(descriptor_owner),
            library.MEMORY_HOST,
            0,
        )
        payload_bytes = bytes(field_payload)
        payload_owner = np.frombuffer(payload_bytes, dtype=np.uint8)
        keepalive.append(payload_owner)
        batch.interaction_payload = library.ConstBuffer(
            ctypes.cast(payload_owner.ctypes.data, ctypes.c_void_p),
            payload_owner.nbytes,
            library.MEMORY_HOST,
            0,
        )
        interaction_key = (bytes(descriptor_owner), payload_bytes)

    # --- compute options -------------------------------------------------------
    options = library.ComputeOptions()
    library._check_init(
        "xtbloom_compute_options_init",
        library_instance.xtbloom_compute_options_init(
            ctypes.byref(options), ctypes.sizeof(options)
        ),
    )
    options.scc_start_mode = (
        library.SCC_START_WARM
        if warm_start and context._warm_ready
        else library.SCC_START_FRESH
    )
    options.model = model
    options.flags = flags
    options.max_scc_iterations = int(max_scc_iterations)
    options.charge_tolerance = float(charge_tolerance)
    options.energy_tolerance = float(energy_tolerance)
    options.electronic_temperature = (
        float(electronic_temperature) * library.KELVIN_TO_HARTREE
    )
    options.scc_mixer = int(scc_mixer)
    options.scc_mixer_history = int(scc_mixer_history)
    options.scc_mixer_damping = float(scc_mixer_damping)
    options.determinism = int(determinism)
    library.require_compute_options_v3(
        options.scc_mixer,
        options.scc_mixer_history,
        options.scc_mixer_damping,
        options.determinism,
        library_instance,
    )

    # --- result buffers --------------------------------------------------------
    result = library.BatchResult()
    library._check_init(
        "xtbloom_batch_result_init",
        library_instance.xtbloom_batch_result_init(
            ctypes.byref(result), ctypes.sizeof(result)
        ),
    )

    energies = np.empty(nsystems, dtype=np.float64)
    forces = np.empty((total_atoms, 3), dtype=np.float64)
    charges = np.empty(total_atoms, dtype=np.float64)
    point_charge_forces = (
        np.empty((total_points, 3), dtype=np.float64) if total_points else None
    )
    dipole_moments = (
        np.empty((nsystems, 3), dtype=np.float64)
        if bool(flags & library.COMPUTE_DIPOLE_MOMENTS)
        else None
    )
    strain_derivatives = (
        np.empty((nsystems, 9), dtype=np.float64)
        if bool(flags & library.COMPUTE_STRAIN_DERIVATIVES)
        else None
    )
    scc_iterations = np.empty(nsystems, dtype=np.int32)
    scc_converged = np.empty(nsystems, dtype=np.uint8)
    per_system_status = np.empty(nsystems, dtype=np.int32)

    def bind_output(
        buffer_field: str, owner: np.ndarray | None, requested: bool
    ) -> None:
        if not requested or owner is None:
            setattr(
                result, buffer_field, library.Buffer(None, 0, library.MEMORY_HOST, 0)
            )
            return
        keepalive.append(owner)
        setattr(
            result,
            buffer_field,
            library.Buffer(
                ctypes.cast(owner.ctypes.data, ctypes.c_void_p),
                owner.nbytes,
                library.MEMORY_HOST,
                0,
            ),
        )

    bind_output("energies", energies, bool(flags & library.COMPUTE_ENERGY))
    bind_output("forces", forces, bool(flags & library.COMPUTE_FORCES))
    bind_output("atomic_charges", charges, bool(flags & library.COMPUTE_ATOMIC_CHARGES))
    bind_output(
        "point_charge_forces",
        point_charge_forces,
        bool(flags & library.COMPUTE_POINT_CHARGE_FORCES),
    )
    bind_output(
        "dipole_moments",
        dipole_moments,
        bool(flags & library.COMPUTE_DIPOLE_MOMENTS),
    )
    bind_output(
        "strain_derivatives",
        strain_derivatives,
        bool(flags & library.COMPUTE_STRAIN_DERIVATIVES),
    )
    bind_output("scc_iterations", scc_iterations, True)
    bind_output("scc_converged", scc_converged, True)
    bind_output("per_system_status", per_system_status, True)

    plan_key: tuple[object, ...] | None = None
    execution_target: ctypes.c_void_p | _CachedPlanSlot
    if allow_plan_cache:
        plan_key = (
            int(options.model),
            int(options.flags),
            int(options.max_scc_iterations),
            float(options.charge_tolerance),
            float(options.energy_tolerance),
            float(options.electronic_temperature),
            int(options.scc_mixer),
            int(options.scc_mixer_history),
            float(options.scc_mixer_damping),
            int(options.determinism),
            atom_offsets_arr.tobytes(),
            atomic_numbers_arr.tobytes(),
            molecular_charges_arr.tobytes(),
            unpaired_electrons_arr.tobytes(),
            spin_channels_arr.tobytes(),
            point_offsets_arr.tobytes() if point_offsets_arr is not None else b"",
            point_gammas_bytes,
            response_offsets_bytes,
            periodic_key,
            interaction_key,
        )
        execution_target = context._select_cached_plan_slot(
            plan_key,
            preserve_existing_for_warm=(
                options.scc_start_mode == library.SCC_START_WARM
            ),
        )
    else:
        execution_target = context._create()

    try:
        library.compute_checked(execution_target, batch, options, result)
    except XTBloomRuntimeError as error:
        if (
            options.scc_start_mode != library.SCC_START_WARM
            or error.status != library.STATUS_INVALID_ARGUMENT
        ):
            raise
        options.scc_start_mode = library.SCC_START_FRESH
        if plan_key is not None:
            execution_target = context._reset_cached_plan_slot(plan_key)
        else:
            execution_target = context._create()
        library.compute_checked(execution_target, batch, options, result)

    # Mirror the native whole-batch readiness gate: only a call in which every
    # system fully converged leaves a consumable warm checkpoint on the context.
    all_ok = bool(
        np.all(per_system_status == library.STATUS_SUCCESS)
        and np.all(scc_converged == 1)
    )
    context._warm_ready = all_ok
    context._context_warm_ready = False if allow_plan_cache else all_ok

    return _ComputedBatch(
        energies=energies,
        forces=forces,
        charges=charges,
        point_charge_forces=point_charge_forces,
        dipole_moments=dipole_moments,
        strain_derivatives=strain_derivatives,
        scc_iterations=scc_iterations,
        scc_converged=scc_converged,
        per_system_status=per_system_status,
        result_flags=int(result.flags),
        atom_offsets=atom_offsets_arr,
        point_offsets=point_offsets_arr,
        keepalive=keepalive,
    )


def _raise_on_failure(computed: _ComputedBatch) -> None:
    """Raise when any system failed SCC or the eigensolver.

    The C ABI fills failed systems' floating-point results with NaNs, so a
    partially failed batch is treated as an error by the high-level interface.
    """
    failed = []
    for index, (status, converged) in enumerate(
        zip(computed.per_system_status, computed.scc_converged, strict=True)
    ):
        if int(status) != library.STATUS_SUCCESS or int(converged) != 1:
            failed.append(
                f"system {index}: {library.status_string(int(status))}, "
                f"scc_converged={int(converged)}, "
                f"iterations={int(computed.scc_iterations[index])}"
            )
    if failed:
        raise XTBloomRuntimeError(
            "xTBloom batch inference produced failed systems: " + "; ".join(failed)
        )


# --- results ----------------------------------------------------------------------


class Result:
    """Single-system results container, similar to ``tblite.interface.Result``."""

    _getter: ClassVar[builtins.dict[str, Callable[[Result], object]]] = {
        "energy": lambda self: self.energy,
        "energies": lambda self: np.asarray([self.energy]),
        "forces": lambda self: self.forces,
        # The public C ABI returns force = -dE/dR, whereas tblite-style
        # ``gradient`` means +dE/dR.
        "gradient": lambda self: -self.forces,
        "charges": lambda self: self.charges,
        "point_charge_forces": lambda self: self.point_charge_forces,
        "dipole_moments": lambda self: self.dipole_moments,
        "strain_derivatives": lambda self: self.strain_derivatives,
        "scc_iterations": lambda self: self.scc_iterations,
        "scc_converged": lambda self: self.scc_converged,
        "scc_status": lambda self: self.scc_status,
        "natoms": lambda self: self.natoms,
    }

    def __init__(self, computed: _ComputedBatch, index: int = 0) -> None:
        begin = int(computed.atom_offsets[index])
        end = int(computed.atom_offsets[index + 1])
        self._natoms = end - begin
        self.energy = float(computed.energies[index])
        self.forces = np.array(computed.forces[begin:end], copy=True)
        self.charges = np.array(computed.charges[begin:end], copy=True)
        self.point_charge_forces = None
        if computed.point_charge_forces is not None:
            if computed.point_offsets is not None:
                point_begin = int(computed.point_offsets[index])
                point_end = int(computed.point_offsets[index + 1])
            else:
                point_begin, point_end = 0, len(computed.point_charge_forces)
            self.point_charge_forces = np.array(
                computed.point_charge_forces[point_begin:point_end], copy=True
            )
        self.dipole_moments = (
            np.array(computed.dipole_moments[index], copy=True)
            if computed.dipole_moments is not None
            else None
        )
        self.strain_derivatives = (
            np.array(computed.strain_derivatives[index], copy=True)
            if computed.strain_derivatives is not None
            else None
        )
        self.scc_iterations = int(computed.scc_iterations[index])
        self.scc_converged = bool(computed.scc_converged[index])
        self.scc_status = int(computed.per_system_status[index])

    @property
    def natoms(self) -> int:
        """Return the number of atoms represented by this result."""
        return self._natoms

    def get(self, attribute: str) -> object:
        """Return a requested quantity by name.

        Available keys: ``energy``, ``energies``, ``forces``, ``gradient``
        (the negative of forces), ``charges``, ``point_charge_forces``,
        ``dipole_moments``, ``strain_derivatives``, ``scc_iterations``,
        ``scc_converged``, ``scc_status``, and ``natoms``.
        """
        if attribute not in self._getter:
            raise XTBloomValueError(
                f"attribute {attribute!r} is not available in this result"
            )
        return self._getter[attribute](self)

    def __getitem__(self, key: str) -> object:
        """Return a requested result quantity by key."""
        return self.get(key)

    def dict(self) -> builtins.dict[str, object]:
        """Return all available quantities in a new mapping."""
        return {key: self.get(key) for key in self._getter}


class BatchResult:
    """Multi-system results container for :class:`BatchCalculator`."""

    def __init__(
        self,
        computed: _ComputedBatch,
        structures: Sequence[Structure],
        *,
        execution_plan: BatchExecutionPlan | None = None,
    ) -> None:
        self.execution_plan = execution_plan
        self.energies = np.array(computed.energies, copy=True)
        self.forces = np.array(computed.forces, copy=True)
        self.charges = np.array(computed.charges, copy=True)
        self.point_charge_forces = (
            np.array(computed.point_charge_forces, copy=True)
            if computed.point_charge_forces is not None
            else None
        )
        self.dipole_moments = (
            np.array(computed.dipole_moments, copy=True)
            if computed.dipole_moments is not None
            else None
        )
        self.strain_derivatives = (
            np.array(computed.strain_derivatives, copy=True)
            if computed.strain_derivatives is not None
            else None
        )
        self.scc_iterations = np.array(computed.scc_iterations, copy=True)
        self.scc_converged = np.array(computed.scc_converged, copy=True)
        self.per_system_status = np.array(computed.per_system_status, copy=True)
        self._structures = list(structures)
        self._atom_offsets = np.array(computed.atom_offsets, copy=True)
        self._point_offsets = (
            np.array(computed.point_offsets, copy=True)
            if computed.point_offsets is not None
            else None
        )

    def __len__(self) -> int:
        """Return the number of systems in this batch result."""
        return len(self._structures)

    def __getitem__(self, index: int) -> Result:
        """Return a detached single-system result by index."""
        try:
            index = operator.index(index)
        except TypeError:
            raise TypeError("batch result indices must be integers") from None
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("batch result index out of range")
        return Result(
            _ComputedBatch(
                energies=self.energies,
                forces=self.forces,
                charges=self.charges,
                point_charge_forces=self.point_charge_forces,
                dipole_moments=self.dipole_moments,
                strain_derivatives=self.strain_derivatives,
                scc_iterations=self.scc_iterations,
                scc_converged=self.scc_converged,
                per_system_status=self.per_system_status,
                result_flags=0,
                atom_offsets=self._atom_offsets,
                point_offsets=self._point_offsets,
                keepalive=[],
            ),
            index=index,
        )

    @property
    def failed_indices(self) -> np.ndarray:
        """Indices whose SCC/eigensolver status is not successful."""
        return np.flatnonzero(
            (self.per_system_status != library.STATUS_SUCCESS)
            | (self.scc_converged != 1)
        )

    def raise_for_status(self) -> None:
        """Raise a combined exception while retaining peer-local results."""
        failed = [
            f"system {int(index)}: "
            f"{library.status_string(int(self.per_system_status[index]))}, "
            f"scc_converged={int(self.scc_converged[index])}, "
            f"iterations={int(self.scc_iterations[index])}"
            for index in self.failed_indices
        ]
        if failed:
            raise XTBloomRuntimeError(
                "xTBloom batch inference produced failed systems: " + "; ".join(failed)
            )

    def get(self, attribute: str) -> object:
        """Return a batch array by name, including optional periodic outputs."""
        names = {
            "energies": self.energies,
            "forces": self.forces,
            "charges": self.charges,
            "point_charge_forces": self.point_charge_forces,
            "dipole_moments": self.dipole_moments,
            "strain_derivatives": self.strain_derivatives,
            "scc_iterations": self.scc_iterations,
            "scc_converged": self.scc_converged,
            "per_system_status": self.per_system_status,
        }
        if attribute not in names:
            raise XTBloomValueError(
                f"attribute {attribute!r} is not available in this result"
            )
        return names[attribute]


# --- GFN2 SCC initial-state transactions -------------------------------------------


@dataclass(frozen=True)
class Gfn2SccStateInfo:
    """Canonical GFN2 reduced SCC state extents and representation hash."""

    schema_version: int
    model: int
    batch_size: int
    total_atoms: int
    total_shells: int
    total_orbitals: int
    total_spin_shells: int
    total_spin_atoms: int
    total_hamiltonian_elements: int
    representation_hash: int
    shell_offsets: np.ndarray
    orbital_offsets: np.ndarray
    valence_electrons: np.ndarray


@dataclass(frozen=True)
class Gfn2SccState:
    """Caller-owned GFN2 reduced SCC electronic state for one molecular batch.

    All arrays use atomic units in tblite's charge/magnetization spin
    representation: ``shell_charges`` has shape ``(total_spin_shells,)`` in
    ``e``, ``atomic_dipoles`` has shape ``(total_spin_atoms, 3)`` in
    ``bohr * e`` (``[x, y, z]``), and ``atomic_quadrupoles`` has shape
    ``(total_spin_atoms, 6)`` in ``bohr^2 * e``
    (``[xx, xy, yy, xz, yz, zz]``).
    """

    schema_version: int
    model: int
    batch_size: int
    total_atoms: int
    total_shells: int
    total_orbitals: int
    total_spin_shells: int
    total_spin_atoms: int
    representation_hash: int
    shell_charges: np.ndarray
    atomic_dipoles: np.ndarray
    atomic_quadrupoles: np.ndarray
    shell_offsets: np.ndarray | None = None
    orbital_offsets: np.ndarray | None = None
    valence_electrons: np.ndarray | None = None
    valid: bool = True

    @classmethod
    def from_info(
        cls,
        info: Gfn2SccStateInfo,
        *,
        shell_charges: np.ndarray,
        atomic_dipoles: np.ndarray,
        atomic_quadrupoles: np.ndarray,
        include_offsets: bool = True,
    ) -> Gfn2SccState:
        """Construct a caller-owned state bound to a queried ``Gfn2SccStateInfo``."""
        qsh = np.ascontiguousarray(shell_charges, dtype=np.float64)
        dip = np.ascontiguousarray(atomic_dipoles, dtype=np.float64)
        quad = np.ascontiguousarray(atomic_quadrupoles, dtype=np.float64)
        if qsh.ndim != 1 or qsh.shape != (info.total_spin_shells,):
            raise XTBloomValueError(
                "shell_charges must have shape "
                f"({info.total_spin_shells},), got {qsh.shape}"
            )
        if dip.ndim != 2 or dip.shape != (info.total_spin_atoms, 3):
            raise XTBloomValueError(
                "atomic_dipoles must have shape "
                f"({info.total_spin_atoms}, 3), got {dip.shape}"
            )
        if quad.ndim != 2 or quad.shape != (info.total_spin_atoms, 6):
            raise XTBloomValueError(
                "atomic_quadrupoles must have shape "
                f"({info.total_spin_atoms}, 6), got {quad.shape}"
            )
        return cls(
            schema_version=info.schema_version,
            model=info.model,
            batch_size=info.batch_size,
            total_atoms=info.total_atoms,
            total_shells=info.total_shells,
            total_orbitals=info.total_orbitals,
            total_spin_shells=info.total_spin_shells,
            total_spin_atoms=info.total_spin_atoms,
            representation_hash=info.representation_hash,
            shell_charges=qsh,
            atomic_dipoles=dip,
            atomic_quadrupoles=quad,
            shell_offsets=(
                np.array(info.shell_offsets, copy=True) if include_offsets else None
            ),
            orbital_offsets=(
                np.array(info.orbital_offsets, copy=True) if include_offsets else None
            ),
            valence_electrons=(
                np.array(info.valence_electrons, copy=True) if include_offsets else None
            ),
            valid=True,
        )


@dataclass(frozen=True)
class Gfn2SccObservation:
    """Read-only iteration-1 SCC diagnostic snapshot."""

    consumed_shell_charges: np.ndarray
    consumed_atomic_charges: np.ndarray
    consumed_atomic_dipoles: np.ndarray
    consumed_atomic_quadrupoles: np.ndarray
    first_hamiltonian: np.ndarray
    first_residual_rms: np.ndarray
    first_residual_max: np.ndarray


@dataclass(frozen=True)
class Gfn2SccTransactionResult:
    """Combined result, optional exported state, and optional iteration-1 observer."""

    result: Result | BatchResult
    exported_state: Gfn2SccState | None = None
    observation: Gfn2SccObservation | None = None


def _raise_gfn2_scc_status(operation: str, status: int) -> typing.NoReturn:
    message = (
        f"{operation} failed with {library.status_string(status)}: "
        f"{library.get_last_error()}"
    )
    if status == library.STATUS_INVALID_ARGUMENT:
        raise XTBloomValueError(message)
    if status in (library.STATUS_NOT_SUPPORTED, library.STATUS_NOT_IMPLEMENTED):
        raise XTBloomNotSupportedError(message)
    raise XTBloomRuntimeError(message, status)


def _marshal_host_batch_and_options(
    structures: Sequence[Structure],
    settings: _ComputeSettings,
    flags: int,
    scc_start_mode: int,
    library_instance: ctypes.CDLL,
) -> tuple[
    library.Batch,
    library.ComputeOptions,
    np.ndarray,
    np.ndarray | None,
    int,
    int,
    list[object],
]:
    nsystems = len(structures)
    atom_offsets_arr = np.empty(nsystems + 1, dtype=np.int64)
    atom_offsets_arr[0] = 0
    molecular_charges_arr = np.empty(nsystems, dtype=np.float64)
    unpaired_electrons_arr = np.empty(nsystems, dtype=np.int32)
    spin_channels_arr = np.empty(nsystems, dtype=np.int32)
    number_parts: list[np.ndarray] = []
    position_parts: list[np.ndarray] = []
    point_offsets_list = [0]
    point_position_parts: list[np.ndarray] = []
    point_value_parts: list[np.ndarray] = []
    point_gamma_parts: list[np.ndarray] = []
    packed_responses = _pack_charge_responses(structures)
    packed_periodic = _pack_periodic_descriptors(structures)
    keepalive: list[object] = []
    field_payload = bytearray()
    field_descriptors: list[library.Interaction] = []

    running_atoms = 0
    running_points = 0
    for system_index, structure in enumerate(structures):
        numbers_i = np.asarray(structure.numbers, dtype=np.int32)
        number_parts.append(numbers_i)
        position_parts.append(np.asarray(structure.positions, dtype=np.float64).ravel())
        running_atoms += int(numbers_i.size)
        atom_offsets_arr[system_index + 1] = running_atoms
        molecular_charges_arr[system_index] = structure.charge
        unpaired_electrons_arr[system_index] = structure.uhf
        spin_channels_arr[system_index] = structure.spin_channels
        if structure.point_charges is not None:
            points = structure.point_charges
            values_i = np.asarray(points.charges, dtype=np.float64)
            point_position_parts.append(
                np.asarray(points.positions, dtype=np.float64).ravel()
            )
            point_value_parts.append(values_i)
            point_gamma_parts.append(np.asarray(points.gammas, dtype=np.float64))
            running_points += int(values_i.size)
        point_offsets_list.append(running_points)
        if structure.efield is not None:
            descriptor = library.Interaction()
            descriptor.type = library.INTERACTION_ELECTRIC_FIELD
            descriptor.flags = 0
            descriptor.system_index = system_index
            descriptor.payload_offset = len(field_payload)
            descriptor.payload_size = 32
            field_descriptors.append(descriptor)
            field_payload.extend(struct.pack("<ii3d", 1, 0, *structure.efield))

    atomic_numbers_arr = (
        np.concatenate(number_parts)
        if len(number_parts) > 1
        else (
            np.ascontiguousarray(number_parts[0])
            if number_parts
            else np.empty(0, dtype=np.int32)
        )
    )
    positions_arr = (
        np.concatenate(position_parts)
        if len(position_parts) > 1
        else (
            np.ascontiguousarray(position_parts[0])
            if position_parts
            else np.empty(0, dtype=np.float64)
        )
    )

    batch = library.Batch()
    library._check_init(
        "xtbloom_batch_init",
        library_instance.xtbloom_batch_init(ctypes.byref(batch), ctypes.sizeof(batch)),
    )
    batch.batch_size = nsystems
    batch.total_atoms = running_atoms
    batch.total_point_charges = running_points
    batch.total_charge_response_elements = (
        int(packed_responses[2].size) if packed_responses is not None else 0
    )

    def bind_input(
        field_name: str,
        values: np.ndarray | Sequence[int | float],
        dtype: npt.DTypeLike,
    ) -> np.ndarray:
        owner = np.ascontiguousarray(values, dtype=dtype)
        if owner.size == 0:
            setattr(
                batch,
                field_name,
                library.ConstBuffer(None, 0, library.MEMORY_HOST, 0),
            )
            return owner
        keepalive.append(owner)
        setattr(
            batch,
            field_name,
            library.ConstBuffer(
                ctypes.cast(owner.ctypes.data, ctypes.c_void_p),
                owner.nbytes,
                library.MEMORY_HOST,
                0,
            ),
        )
        return owner

    bind_input("atom_offsets", atom_offsets_arr, np.int64)
    bind_input("atomic_numbers", atomic_numbers_arr, np.int32)
    bind_input("positions", positions_arr, np.float64)
    bind_input("molecular_charges", molecular_charges_arr, np.float64)
    bind_input("unpaired_electrons", unpaired_electrons_arr, np.int32)
    bind_input("spin_channels", spin_channels_arr, np.int32)

    point_offsets_arr: np.ndarray | None = None
    if running_points:
        point_offsets_arr = bind_input(
            "point_charge_offsets", point_offsets_list, np.int64
        )
        bind_input(
            "point_charge_positions", np.concatenate(point_position_parts), np.float64
        )
        bind_input("point_charge_values", np.concatenate(point_value_parts), np.float64)
        bind_input("point_charge_gammas", np.concatenate(point_gamma_parts), np.float64)

    if packed_responses is not None:
        response_offsets, response_shifts, response_matrix = packed_responses
        bind_input("atomic_potential_shifts", response_shifts, np.float64)
        bind_input("charge_response_offsets", response_offsets, np.int64)
        bind_input("charge_response_matrix", response_matrix, np.float64)

    if packed_periodic is not None:
        cell_matrices, periodic_axes = packed_periodic
        bind_input("cell_matrices", cell_matrices, np.float64)
        bind_input("periodic_axes", periodic_axes, np.int32)

    if field_descriptors:
        batch.total_interactions = len(field_descriptors)
        descriptor_owner = (library.Interaction * len(field_descriptors))(
            *field_descriptors
        )
        keepalive.append(descriptor_owner)
        batch.interaction_descriptors = library.ConstBuffer(
            ctypes.cast(descriptor_owner, ctypes.c_void_p),
            ctypes.sizeof(descriptor_owner),
            library.MEMORY_HOST,
            0,
        )
        payload_bytes = bytes(field_payload)
        payload_owner = np.frombuffer(payload_bytes, dtype=np.uint8)
        keepalive.append(payload_owner)
        batch.interaction_payload = library.ConstBuffer(
            ctypes.cast(payload_owner.ctypes.data, ctypes.c_void_p),
            payload_owner.nbytes,
            library.MEMORY_HOST,
            0,
        )

    options = library.ComputeOptions()
    library._check_init(
        "xtbloom_compute_options_init",
        library_instance.xtbloom_compute_options_init(
            ctypes.byref(options), ctypes.sizeof(options)
        ),
    )
    options.scc_start_mode = int(scc_start_mode)
    options.model = settings.model
    options.flags = int(flags)
    options.max_scc_iterations = int(settings.max_scc_iterations)
    options.charge_tolerance = float(settings.charge_tolerance)
    options.energy_tolerance = float(settings.energy_tolerance)
    options.electronic_temperature = (
        float(settings.electronic_temperature) * library.KELVIN_TO_HARTREE
    )
    options.scc_mixer = int(settings.scc_mixer)
    options.scc_mixer_history = int(settings.scc_mixer_history)
    options.scc_mixer_damping = float(settings.scc_mixer_damping)
    options.determinism = int(settings.determinism)
    library.require_compute_options_v3(
        options.scc_mixer,
        options.scc_mixer_history,
        options.scc_mixer_damping,
        options.determinism,
        library_instance,
    )
    return (
        batch,
        options,
        atom_offsets_arr,
        point_offsets_arr,
        running_atoms,
        running_points,
        keepalive,
    )


def _query_gfn2_scc_state_info(
    structures: Sequence[Structure], settings: _ComputeSettings
) -> Gfn2SccStateInfo:
    library_instance = library.require_gfn2_scc_api()
    flags = (
        library.COMPUTE_ENERGY | library.COMPUTE_FORCES | library.COMPUTE_ATOMIC_CHARGES
    )
    if any(structure.point_charges is not None for structure in structures):
        flags |= library.COMPUTE_POINT_CHARGE_FORCES
    if any(structure.efield is not None for structure in structures):
        flags |= library.COMPUTE_DIPOLE_MOMENTS
    batch, options, _, _, _, _, _keepalive = _marshal_host_batch_and_options(
        structures,
        settings,
        flags,
        library.SCC_START_FRESH,
        library_instance,
    )
    nsystems = len(structures)
    info = library.Gfn2SccStateInfo()
    library._check_init(
        "xtbloom_gfn2_scc_state_info_init",
        library_instance.xtbloom_gfn2_scc_state_info_init(
            ctypes.byref(info), ctypes.sizeof(info)
        ),
    )
    shell_buf, shell_offsets = library.empty_result_shape(
        nsystems + 1, ctypes.c_int64, np.int64
    )
    orb_buf, orbital_offsets = library.empty_result_shape(
        nsystems + 1, ctypes.c_int64, np.int64
    )
    nel_buf, valence_electrons = library.empty_result_shape(
        nsystems, ctypes.c_double, np.float64
    )
    status = library_instance.xtbloom_gfn2_scc_query_state_info(
        ctypes.byref(batch),
        ctypes.byref(options),
        ctypes.byref(info),
        shell_buf,
        orb_buf,
        nel_buf,
    )
    if status != library.STATUS_SUCCESS:
        _raise_gfn2_scc_status("xtbloom_gfn2_scc_query_state_info", status)
    return Gfn2SccStateInfo(
        schema_version=int(info.schema_version),
        model=int(info.model),
        batch_size=int(info.batch_size),
        total_atoms=int(info.total_atoms),
        total_shells=int(info.total_shells),
        total_orbitals=int(info.total_orbitals),
        total_spin_shells=int(info.total_spin_shells),
        total_spin_atoms=int(info.total_spin_atoms),
        total_hamiltonian_elements=int(info.total_hamiltonian_elements),
        representation_hash=int(info.representation_hash),
        shell_offsets=shell_offsets,
        orbital_offsets=orbital_offsets,
        valence_electrons=valence_electrons,
    )


def _execute_gfn2_scc_transaction(
    context: Context,
    structures: Sequence[Structure],
    settings: _ComputeSettings,
    *,
    warm_start: bool,
    initial_state: Gfn2SccState | None,
    export_state: bool,
    observe_first_step: bool,
) -> tuple[_ComputedBatch, Gfn2SccState | None, Gfn2SccObservation | None]:
    library_instance = library.require_gfn2_scc_api()
    flags = (
        library.COMPUTE_ENERGY | library.COMPUTE_FORCES | library.COMPUTE_ATOMIC_CHARGES
    )
    if any(structure.point_charges is not None for structure in structures):
        flags |= library.COMPUTE_POINT_CHARGE_FORCES
    if any(structure.efield is not None for structure in structures):
        flags |= library.COMPUTE_DIPOLE_MOMENTS

    if (warm_start and initial_state is not None) or (
        warm_start and context._context_warm_ready
    ):
        scc_start_mode = library.SCC_START_WARM
    else:
        scc_start_mode = library.SCC_START_FRESH

    (
        batch,
        options,
        atom_offsets_arr,
        point_offsets_arr,
        total_atoms,
        total_points,
        keepalive,
    ) = _marshal_host_batch_and_options(
        structures,
        settings,
        flags,
        scc_start_mode,
        library_instance,
    )
    nsystems = len(structures)

    # Probe extents whenever export or observation buffers must be sized.
    queried_info: Gfn2SccStateInfo | None = None
    if export_state or observe_first_step:
        queried_info = _query_gfn2_scc_state_info(structures, settings)

    view_struct: library.Gfn2SccStateView | None = None
    if initial_state is not None:
        if not initial_state.valid:
            raise XTBloomValueError(
                "initial_state.valid is False; non-converged states cannot be imported"
            )
        view_struct = library.Gfn2SccStateView()
        library._check_init(
            "xtbloom_gfn2_scc_state_view_init",
            library_instance.xtbloom_gfn2_scc_state_view_init(
                ctypes.byref(view_struct), ctypes.sizeof(view_struct)
            ),
        )
        view_struct.schema_version = int(initial_state.schema_version)
        view_struct.model = int(initial_state.model)
        view_struct.batch_size = int(initial_state.batch_size)
        view_struct.total_atoms = int(initial_state.total_atoms)
        view_struct.total_shells = int(initial_state.total_shells)
        view_struct.total_orbitals = int(initial_state.total_orbitals)
        view_struct.total_spin_shells = int(initial_state.total_spin_shells)
        view_struct.total_spin_atoms = int(initial_state.total_spin_atoms)
        view_struct.representation_hash = int(initial_state.representation_hash)

        def bind_view_const(
            attr_name: str,
            arr: np.ndarray | None,
            dtype: npt.DTypeLike,
            expected_shape: tuple[int, ...],
            *,
            require_integer: bool = False,
        ) -> None:
            if arr is None:
                return
            raw = np.asarray(arr)
            if require_integer and raw.dtype.kind not in "iu":
                raise XTBloomValueError(
                    f"initial_state.{attr_name} must have an integer dtype"
                )
            if raw.shape != expected_shape:
                raise XTBloomValueError(
                    f"initial_state.{attr_name} must have shape {expected_shape}, "
                    f"got {raw.shape}"
                )
            owner = np.ascontiguousarray(raw, dtype=dtype)
            keepalive.append(owner)
            setattr(
                view_struct,
                attr_name,
                library.ConstBuffer(
                    ctypes.cast(owner.ctypes.data, ctypes.c_void_p),
                    owner.nbytes,
                    library.MEMORY_HOST,
                    0,
                ),
            )

        bind_view_const(
            "shell_offsets",
            initial_state.shell_offsets,
            np.int64,
            (int(initial_state.batch_size) + 1,),
            require_integer=True,
        )
        bind_view_const(
            "orbital_offsets",
            initial_state.orbital_offsets,
            np.int64,
            (int(initial_state.batch_size) + 1,),
            require_integer=True,
        )
        bind_view_const(
            "valence_electrons",
            initial_state.valence_electrons,
            np.float64,
            (int(initial_state.batch_size),),
        )
        bind_view_const(
            "shell_charges",
            initial_state.shell_charges,
            np.float64,
            (int(initial_state.total_spin_shells),),
        )
        bind_view_const(
            "atomic_dipoles",
            initial_state.atomic_dipoles,
            np.float64,
            (int(initial_state.total_spin_atoms), 3),
        )
        bind_view_const(
            "atomic_quadrupoles",
            initial_state.atomic_quadrupoles,
            np.float64,
            (int(initial_state.total_spin_atoms), 6),
        )

    export_struct: library.Gfn2SccStateExport | None = None
    exp_shell_offsets: np.ndarray | None = None
    exp_orbital_offsets: np.ndarray | None = None
    exp_valence_electrons: np.ndarray | None = None
    exp_qsh: np.ndarray | None = None
    exp_dip: np.ndarray | None = None
    exp_quad: np.ndarray | None = None
    if export_state:
        assert queried_info is not None
        export_struct = library.Gfn2SccStateExport()
        library._check_init(
            "xtbloom_gfn2_scc_state_export_init",
            library_instance.xtbloom_gfn2_scc_state_export_init(
                ctypes.byref(export_struct), ctypes.sizeof(export_struct)
            ),
        )
        export_struct.shell_offsets, exp_shell_offsets = library.empty_result_shape(
            nsystems + 1, ctypes.c_int64, np.int64
        )
        export_struct.orbital_offsets, exp_orbital_offsets = library.empty_result_shape(
            nsystems + 1, ctypes.c_int64, np.int64
        )
        export_struct.valence_electrons, exp_valence_electrons = (
            library.empty_result_shape(nsystems, ctypes.c_double, np.float64)
        )
        export_struct.shell_charges, exp_qsh = library.empty_result_shape(
            queried_info.total_spin_shells, ctypes.c_double, np.float64
        )
        export_struct.atomic_dipoles, exp_dip = library.empty_result_shape(
            (queried_info.total_spin_atoms, 3), ctypes.c_double, np.float64
        )
        export_struct.atomic_quadrupoles, exp_quad = library.empty_result_shape(
            (queried_info.total_spin_atoms, 6), ctypes.c_double, np.float64
        )
        keepalive.extend(
            [
                exp_shell_offsets,
                exp_orbital_offsets,
                exp_valence_electrons,
                exp_qsh,
                exp_dip,
                exp_quad,
            ]
        )

    obs_struct: library.Gfn2SccObservation | None = None
    obs_qsh: np.ndarray | None = None
    obs_qat: np.ndarray | None = None
    obs_dip: np.ndarray | None = None
    obs_quad: np.ndarray | None = None
    obs_h1: np.ndarray | None = None
    obs_rms: np.ndarray | None = None
    obs_max: np.ndarray | None = None
    if observe_first_step:
        assert queried_info is not None
        obs_struct = library.Gfn2SccObservation()
        library._check_init(
            "xtbloom_gfn2_scc_observation_init",
            library_instance.xtbloom_gfn2_scc_observation_init(
                ctypes.byref(obs_struct), ctypes.sizeof(obs_struct)
            ),
        )
        obs_struct.consumed_shell_charges, obs_qsh = library.empty_result_shape(
            queried_info.total_spin_shells, ctypes.c_double, np.float64
        )
        obs_struct.consumed_atomic_charges, obs_qat = library.empty_result_shape(
            queried_info.total_spin_atoms, ctypes.c_double, np.float64
        )
        obs_struct.consumed_atomic_dipoles, obs_dip = library.empty_result_shape(
            (queried_info.total_spin_atoms, 3), ctypes.c_double, np.float64
        )
        obs_struct.consumed_atomic_quadrupoles, obs_quad = library.empty_result_shape(
            (queried_info.total_spin_atoms, 6), ctypes.c_double, np.float64
        )
        obs_struct.first_hamiltonian, obs_h1 = library.empty_result_shape(
            queried_info.total_hamiltonian_elements, ctypes.c_double, np.float64
        )
        obs_struct.first_residual_rms, obs_rms = library.empty_result_shape(
            nsystems, ctypes.c_double, np.float64
        )
        obs_struct.first_residual_max, obs_max = library.empty_result_shape(
            nsystems, ctypes.c_double, np.float64
        )
        keepalive.extend(
            [obs_qsh, obs_qat, obs_dip, obs_quad, obs_h1, obs_rms, obs_max]
        )

    result = library.BatchResult()
    library._check_init(
        "xtbloom_batch_result_init",
        library_instance.xtbloom_batch_result_init(
            ctypes.byref(result), ctypes.sizeof(result)
        ),
    )
    energies = np.empty(nsystems, dtype=np.float64)
    forces = np.empty((total_atoms, 3), dtype=np.float64)
    charges = np.empty(total_atoms, dtype=np.float64)
    point_charge_forces = (
        np.empty((total_points, 3), dtype=np.float64) if total_points else None
    )
    dipole_moments = (
        np.empty((nsystems, 3), dtype=np.float64)
        if bool(flags & library.COMPUTE_DIPOLE_MOMENTS)
        else None
    )
    scc_iterations = np.empty(nsystems, dtype=np.int32)
    scc_converged = np.empty(nsystems, dtype=np.uint8)
    per_system_status = np.empty(nsystems, dtype=np.int32)

    def bind_result_out(
        field_name: str, owner: np.ndarray | None, requested: bool
    ) -> None:
        if not requested or owner is None:
            setattr(result, field_name, library.Buffer(None, 0, library.MEMORY_HOST, 0))
            return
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

    bind_result_out("energies", energies, True)
    bind_result_out("forces", forces, True)
    bind_result_out("atomic_charges", charges, True)
    bind_result_out(
        "point_charge_forces",
        point_charge_forces,
        bool(flags & library.COMPUTE_POINT_CHARGE_FORCES),
    )
    bind_result_out(
        "dipole_moments",
        dipole_moments,
        bool(flags & library.COMPUTE_DIPOLE_MOMENTS),
    )
    bind_result_out("scc_iterations", scc_iterations, True)
    bind_result_out("scc_converged", scc_converged, True)
    bind_result_out("per_system_status", per_system_status, True)

    context_handle = context._create()
    status = library_instance.xtbloom_compute_gfn2_scc(
        context_handle,
        ctypes.byref(batch),
        ctypes.byref(options),
        ctypes.byref(view_struct) if view_struct is not None else None,
        ctypes.byref(result),
        ctypes.byref(export_struct) if export_struct is not None else None,
        ctypes.byref(obs_struct) if obs_struct is not None else None,
    )
    if (
        status == library.STATUS_INVALID_ARGUMENT
        and options.scc_start_mode == library.SCC_START_WARM
        and initial_state is None
    ):
        options.scc_start_mode = library.SCC_START_FRESH
        status = library_instance.xtbloom_compute_gfn2_scc(
            context_handle,
            ctypes.byref(batch),
            ctypes.byref(options),
            None,
            ctypes.byref(result),
            ctypes.byref(export_struct) if export_struct is not None else None,
            ctypes.byref(obs_struct) if obs_struct is not None else None,
        )
    if status != library.STATUS_SUCCESS:
        _raise_gfn2_scc_status("xtbloom_compute_gfn2_scc", status)

    if context._cached_plan_slot is not None:
        context._cached_plan_slot.close()
        context._cached_plan_slot = None
    context._warm_ready = False
    context._context_warm_ready = bool(
        np.all(per_system_status == library.STATUS_SUCCESS)
        and np.all(scc_converged == 1)
    )

    computed = _ComputedBatch(
        energies=energies,
        forces=forces,
        charges=charges,
        point_charge_forces=point_charge_forces,
        dipole_moments=dipole_moments,
        strain_derivatives=None,
        scc_iterations=scc_iterations,
        scc_converged=scc_converged,
        per_system_status=per_system_status,
        result_flags=int(result.flags),
        atom_offsets=atom_offsets_arr,
        point_offsets=point_offsets_arr,
        keepalive=[],
    )

    exported_out: Gfn2SccState | None = None
    if export_struct is not None:
        assert exp_qsh is not None
        assert exp_dip is not None
        assert exp_quad is not None
        exported_out = Gfn2SccState(
            schema_version=int(export_struct.schema_version),
            model=int(export_struct.model),
            batch_size=int(export_struct.batch_size),
            total_atoms=int(export_struct.total_atoms),
            total_shells=int(export_struct.total_shells),
            total_orbitals=int(export_struct.total_orbitals),
            total_spin_shells=int(export_struct.total_spin_shells),
            total_spin_atoms=int(export_struct.total_spin_atoms),
            representation_hash=int(export_struct.representation_hash),
            shell_charges=exp_qsh,
            atomic_dipoles=exp_dip,
            atomic_quadrupoles=exp_quad,
            shell_offsets=exp_shell_offsets,
            orbital_offsets=exp_orbital_offsets,
            valence_electrons=exp_valence_electrons,
            valid=bool(export_struct.valid == 1),
        )

    observation_out: Gfn2SccObservation | None = None
    if obs_struct is not None:
        assert obs_qsh is not None
        assert obs_qat is not None
        assert obs_dip is not None
        assert obs_quad is not None
        assert obs_h1 is not None
        assert obs_rms is not None
        assert obs_max is not None
        observation_out = Gfn2SccObservation(
            consumed_shell_charges=obs_qsh,
            consumed_atomic_charges=obs_qat,
            consumed_atomic_dipoles=obs_dip,
            consumed_atomic_quadrupoles=obs_quad,
            first_hamiltonian=obs_h1,
            first_residual_rms=obs_rms,
            first_residual_max=obs_max,
        )

    return computed, exported_out, observation_out


# --- calculators -------------------------------------------------------------------


def _validated_compute_setting(attribute: str, value: object) -> int | float:
    """Validate one compute setting and return its normalized scalar value."""
    if attribute == "max_scc_iterations":
        candidate = _as_integer(attribute, value)
        if candidate <= 0:
            raise XTBloomValueError("max_scc_iterations must be positive")
        return candidate
    if attribute in ("charge_tolerance", "energy_tolerance"):
        candidate = float(typing.cast("SupportsFloat | SupportsIndex", value))
        if not math.isfinite(candidate) or candidate <= 0.0:
            raise XTBloomValueError(f"{attribute} must be finite and positive")
        return candidate
    if attribute == "electronic_temperature":
        candidate = float(typing.cast("SupportsFloat | SupportsIndex", value))
        if not math.isfinite(candidate) or candidate < 0.0:
            raise XTBloomValueError(
                "electronic_temperature must be finite and nonnegative"
            )
        return candidate
    if attribute == "scc_mixer":
        if isinstance(value, str):
            try:
                candidate = _SCC_MIXER_ALIASES[value]
            except KeyError:
                raise XTBloomValueError(
                    "scc_mixer must be 'modified_broyden' or SCC_MIXER_MODIFIED_BROYDEN"
                ) from None
        else:
            candidate = _as_integer(attribute, value)
        if candidate != library.SCC_MIXER_MODIFIED_BROYDEN:
            raise XTBloomValueError(
                "scc_mixer must be 'modified_broyden' or SCC_MIXER_MODIFIED_BROYDEN"
            )
        return candidate
    if attribute == "scc_mixer_history":
        candidate = _as_integer(attribute, value)
        if not 1 <= candidate <= library.MAX_SCC_MIXER_HISTORY:
            raise XTBloomValueError(
                f"scc_mixer_history must lie between 1 and "
                f"{library.MAX_SCC_MIXER_HISTORY}"
            )
        return candidate
    if attribute == "scc_mixer_damping":
        candidate = float(typing.cast("SupportsFloat | SupportsIndex", value))
        if not math.isfinite(candidate) or not 0.0 < candidate <= 1.0:
            raise XTBloomValueError(
                "scc_mixer_damping must be finite and lie in (0, 1]"
            )
        return candidate
    if attribute == "determinism":
        if isinstance(value, str):
            try:
                candidate = _DETERMINISM_ALIASES[value]
            except KeyError:
                raise XTBloomValueError(
                    "determinism must be 'default', 'reproducible', "
                    "DETERMINISM_DEFAULT, or DETERMINISM_REPRODUCIBLE"
                ) from None
        else:
            candidate = _as_integer(attribute, value)
        if candidate not in (
            library.DETERMINISM_DEFAULT,
            library.DETERMINISM_REPRODUCIBLE,
        ):
            raise XTBloomValueError(
                "determinism must be 'default', 'reproducible', "
                "DETERMINISM_DEFAULT, or DETERMINISM_REPRODUCIBLE"
            )
        return candidate
    raise XTBloomValueError(f"unsupported calculator setting {attribute!r}")


class _ComputeSettings:
    __slots__ = (
        "charge_tolerance",
        "determinism",
        "electronic_temperature",
        "energy_tolerance",
        "max_scc_iterations",
        "model",
        "scc_mixer",
        "scc_mixer_damping",
        "scc_mixer_history",
    )

    model: int
    max_scc_iterations: int
    charge_tolerance: float
    energy_tolerance: float
    electronic_temperature: float
    scc_mixer: int
    scc_mixer_history: int
    scc_mixer_damping: float
    determinism: int

    def __init__(
        self,
        model: int,
        max_scc_iterations: int,
        charge_tolerance: float,
        energy_tolerance: float,
        electronic_temperature: float,
        scc_mixer: str | int,
        scc_mixer_history: int,
        scc_mixer_damping: float,
        determinism: str | int,
    ) -> None:
        self.model = model
        self.set("max_scc_iterations", max_scc_iterations)
        self.set("charge_tolerance", charge_tolerance)
        self.set("energy_tolerance", energy_tolerance)
        self.set("electronic_temperature", electronic_temperature)
        self.set("scc_mixer", scc_mixer)
        self.set("scc_mixer_history", scc_mixer_history)
        self.set("scc_mixer_damping", scc_mixer_damping)
        self.set("determinism", determinism)

    def set(self, attribute: str, value: object) -> None:
        """Validate and transactionally update one public compute option."""
        normalized = _validated_compute_setting(attribute, value)
        policy_names = {
            "scc_mixer",
            "scc_mixer_history",
            "scc_mixer_damping",
            "determinism",
        }
        if attribute in policy_names and all(
            hasattr(self, name) or name == attribute for name in policy_names
        ):
            policy = {
                name: normalized if name == attribute else getattr(self, name)
                for name in policy_names
            }
            library.require_compute_options_v3(
                int(policy["scc_mixer"]),
                int(policy["scc_mixer_history"]),
                float(policy["scc_mixer_damping"]),
                int(policy["determinism"]),
            )
        setattr(self, attribute, normalized)


def _resolve_method(method: str) -> int:
    if not method:
        raise XTBloomValueError(
            "a method must be provided (GFN1-xTB and GFN2-xTB are supported)"
        )
    try:
        return _SUPPORTED_METHODS[method]
    except KeyError:
        raise XTBloomValueError(f"unknown method {method!r}") from None


def _backend_for_model(
    model: int, backend: str | int, device_id: int | None
) -> str | int:
    """Preserve the requested backend for either published xTB model.

    Native AUTO applies the same CPU/CUDA availability policy to GFN1 and
    GFN2. Keeping this helper centralizes model-specific routing if a future
    model has a narrower backend surface without silently substituting one
    model for another.
    """
    del model, device_id
    return backend


def _reject_unsupported_model_features(
    model: int, structures: Sequence[Structure]
) -> None:
    """Reject properties that have no published executor for one model."""
    if model == library.MODEL_GFN1_XTB and any(
        structure.efield is not None for structure in structures
    ):
        raise XTBloomNotSupportedError(
            "GFN1-xTB does not support uniform electric-field attachments or "
            "molecular dipole publication"
        )


class Calculator(Structure):
    """Single-point GFN1/GFN2-xTB calculator (tblite-like API).

    Example
    -------
    >>> import numpy as np
    >>> from xtbloom.interface import Calculator
    >>> calc = Calculator(
    ...     "GFN2-xTB",
    ...     numbers=np.array([8, 1, 1]),
    ...     positions=np.array([
    ...         [+0.00000000000000, +0.00000000000000, -0.73578586109551],
    ...         [+1.44183152868459, +0.00000000000000, +0.36789293054775],
    ...         [-1.44183152868459, +0.00000000000000, +0.36789293054775],
    ...     ]),
    ... )
    >>> res = calc.singlepoint()
    >>> res.get("energy")  # Hartree

    ``warm_start=True`` seeds each SCC solve from the previous fully converged
    compatible electronic state retained on the same context (native ABI-v2
    ``SCC_START_WARM``). Geometry is not part of the native identity, so a
    dynamics or optimization loop reusing one ``Calculator`` reconverges from
    the previous step's state; the first call and any identity change fall back
    to an independent FRESH solve. Results converge to the same electronic
    state within SCC tolerance but may differ in the last converged digits.
    """

    def __init__(
        self,
        method: str,
        numbers: np.ndarray | list[int] | Sequence[str],
        positions: np.ndarray,
        charge: float = 0.0,
        uhf: int | None = None,
        multiplicity: int | None = None,
        spin_channels: int | None = None,
        point_charges: PointCharge | None = None,
        charge_response: ChargeResponse | None = None,
        efield: np.ndarray | list[float] | None = None,
        cell: np.ndarray | Sequence[float] | None = None,
        pbc: object = False,
        *,
        backend: str | int = "auto",
        device_id: int | None = None,
        cpu_threads: int = 1,
        max_scc_iterations: int = 250,
        charge_tolerance: float = 1.0e-6,
        energy_tolerance: float = 1.0e-8,
        electronic_temperature: float = 300.0,
        scc_mixer: str | int = "modified_broyden",
        scc_mixer_history: int = library.DEFAULT_SCC_MIXER_HISTORY,
        scc_mixer_damping: float = library.DEFAULT_SCC_MIXER_DAMPING,
        determinism: str | int = "default",
        warm_start: bool = False,
    ) -> None:
        Structure.__init__(
            self,
            numbers,
            positions,
            charge,
            uhf=uhf,
            multiplicity=multiplicity,
            spin_channels=spin_channels,
            point_charges=point_charges,
            charge_response=charge_response,
            efield=efield,
            cell=cell,
            pbc=pbc,
        )
        self._model = _resolve_method(method)
        _reject_unsupported_model_features(self._model, [self])
        self._settings = _ComputeSettings(
            self._model,
            max_scc_iterations,
            charge_tolerance,
            energy_tolerance,
            electronic_temperature,
            scc_mixer,
            scc_mixer_history,
            scc_mixer_damping,
            determinism,
        )
        self._context = Context(
            _backend_for_model(self._model, backend, device_id),
            device_id,
            cpu_threads,
        )
        self._method = method
        self._warm_start = bool(warm_start)

    @property
    def backend(self) -> int:
        """The resolved execution backend of this calculator."""
        return self._context.backend

    @property
    def method(self) -> str:
        """Return the configured tight-binding method name."""
        return self._method

    def update(
        self,
        positions: np.ndarray | None = None,
        charge: float | None = None,
        uhf: int | None = None,
        multiplicity: int | None = None,
        spin_channels: int | None = None,
        cell: np.ndarray | Sequence[float] | object | None = _UNSET,
        pbc: object = _UNSET,
    ) -> None:
        """Update geometry, electronic state, or the optional native cell."""
        Structure.update(
            self,
            positions=positions,
            charge=charge,
            uhf=uhf,
            multiplicity=multiplicity,
            spin_channels=spin_channels,
            cell=cell,
            pbc=pbc,
        )

    def set(self, attribute: str, value: object) -> None:
        """Update a compute setting by name.

        Supported settings are ``max_scc_iterations``, ``charge_tolerance``,
        ``energy_tolerance``, ``electronic_temperature`` (kelvin),
        ``scc_mixer``, ``scc_mixer_history``, ``scc_mixer_damping``, and
        ``determinism``.
        """
        self._settings.set(attribute, value)

    def singlepoint(self, *, compute_strain: bool = False) -> Result:
        """Perform a single-point calculation and return a :class:`Result`.

        Set ``compute_strain=True`` for a native-periodic GFN2 request to
        publish the nine row-major ``dE/d(strain)`` values in
        :attr:`Result.strain_derivatives`.  CPU executes this path directly;
        CUDA currently reaches the same validated periodic evaluator through
        its host bridge.  The native contract rejects that optional output for
        molecular, GFN1, and mixed-periodicity requests.
        """
        flags = (
            library.COMPUTE_ENERGY
            | library.COMPUTE_FORCES
            | library.COMPUTE_ATOMIC_CHARGES
        )
        if self.point_charges is not None:
            flags |= library.COMPUTE_POINT_CHARGE_FORCES
        if self.efield is not None:
            flags |= library.COMPUTE_DIPOLE_MOMENTS
        if compute_strain:
            flags |= library.COMPUTE_STRAIN_DERIVATIVES
        computed_kwargs: dict[str, bool] = {}
        if _compute_batch is _DEFAULT_COMPUTE_BATCH:
            computed_kwargs["allow_plan_cache"] = True
        computed = _compute_batch(
            self._context,
            [self],
            model=self._settings.model,
            max_scc_iterations=self._settings.max_scc_iterations,
            charge_tolerance=self._settings.charge_tolerance,
            energy_tolerance=self._settings.energy_tolerance,
            electronic_temperature=self._settings.electronic_temperature,
            scc_mixer=self._settings.scc_mixer,
            scc_mixer_history=self._settings.scc_mixer_history,
            scc_mixer_damping=self._settings.scc_mixer_damping,
            determinism=self._settings.determinism,
            flags=flags,
            warm_start=self._warm_start,
            **computed_kwargs,
        )
        _raise_on_failure(computed)
        return Result(computed, index=0)

    def query_gfn2_scc_state_info(self) -> Gfn2SccStateInfo:
        """Query canonical GFN2 reduced SCC state extents and representation hash."""
        return _query_gfn2_scc_state_info([self], self._settings)

    def singlepoint_gfn2_scc(
        self,
        *,
        initial_state: Gfn2SccState | None = None,
        export_state: bool = False,
        observe_first_step: bool = False,
    ) -> Gfn2SccTransactionResult:
        """Run a CPU FP64 GFN2 single-point with optional SCC state import/export."""
        computed, exported, observation = _execute_gfn2_scc_transaction(
            self._context,
            [self],
            self._settings,
            warm_start=self._warm_start,
            initial_state=initial_state,
            export_state=export_state,
            observe_first_step=observe_first_step,
        )
        _raise_on_failure(computed)
        return Gfn2SccTransactionResult(
            result=Result(computed, index=0),
            exported_state=exported,
            observation=observation,
        )

    def hessian(
        self,
        step: float = 5.0e-3,
        *,
        symmetrize: bool = False,
        auto_batch_size: bool | int | None = True,
    ) -> np.ndarray:
        """Return the numerical QM-coordinate energy Hessian.

        The Hessian is a central finite difference of xTBloom's analytic QM
        forces,

        ``H[:, j] = -(F(R + step * e_j) - F(R - step * e_j)) / (2 * step)``.

        The ``6 * natoms`` displaced geometries are submitted through native
        ragged batches. ``auto_batch_size`` has the same atom-count chunking
        semantics as :meth:`BatchCalculator.compute`; displacement structures
        are created lazily per chunk so its default bounds both native and
        Python-side working memory.

        Parameters
        ----------
        step : float, optional
            Positive Cartesian displacement in bohr. The default is 0.005
            bohr, matching the mature xTB numerical-Hessian convention.
        symmetrize : bool, optional
            Return ``0.5 * (H + H.T)``. The default returns the raw finite-
            difference matrix so its antisymmetric numerical residual remains
            available as a convergence diagnostic.
        auto_batch_size : bool | int | None, optional
            ``True`` chooses a conservative chunk atom count, a positive
            integer supplies that count explicitly, and ``False`` or ``None``
            submits the complete displacement set in one native call.

        Returns
        -------
        numpy.ndarray
            Float64 array with shape ``(3 * natoms, 3 * natoms)`` and units
            Hartree/bohr\N{SUPERSCRIPT TWO}.

        Notes
        -----
        Only QM atoms are displaced. Explicit point-charge coordinates and
        values, the uniform electric field, and caller-supplied periodic
        ``b/A`` operators remain fixed. The result is therefore the QM--QM
        block at that fixed external environment; it does not contain
        QM--point-charge or point-charge--point-charge blocks. As for analytic
        forces, derivatives of caller-owned ``b/A`` operators are excluded.

        A separate temporary context evaluates the displacement batches, so
        this method neither changes :attr:`positions` nor consumes or replaces
        a warm-start checkpoint held by this calculator. Every displacement
        uses an independent fresh SCC solve. Any SCC or eigensolver failure
        aborts the complete Hessian and identifies its atom, axis, and sign.
        """
        return _compute_numerical_hessians(
            [self],
            owner_context=self._context,
            settings=self._settings,
            step=step,
            symmetrize=symmetrize,
            auto_batch_size=auto_batch_size,
            compute_batch_fn=_compute_batch,
        )[0]

    def close(self) -> None:
        """Release this calculator's native context."""
        self._context.close()

    def __enter__(self) -> Calculator:  # noqa: PYI034 - Python 3.10 lacks typing.Self
        """Return this calculator for use in a ``with`` block."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release native resources when leaving a ``with`` block."""
        self.close()


class BatchCalculator:
    """Batched GFN1/GFN2-xTB calculator over many structures in one C call.

    The C API describes a ragged batch with flat arrays and offsets, so all
    systems are solved together while keeping per-system convergence state.
    ``warm_start=True`` reuses the previous fully converged state only when
    each logical batch remains one native call; it cannot be combined with
    ``auto_batch_size`` because a context retains just its latest whole-batch
    checkpoint rather than one checkpoint per chunk.
    """

    def __init__(
        self,
        structures: Sequence[Structure],
        method: str = "GFN2-xTB",
        *,
        backend: str | int = "auto",
        device_id: int | None = None,
        cpu_threads: int = 1,
        max_scc_iterations: int = 250,
        charge_tolerance: float = 1.0e-6,
        energy_tolerance: float = 1.0e-8,
        electronic_temperature: float = 300.0,
        scc_mixer: str | int = "modified_broyden",
        scc_mixer_history: int = library.DEFAULT_SCC_MIXER_HISTORY,
        scc_mixer_damping: float = library.DEFAULT_SCC_MIXER_DAMPING,
        determinism: str | int = "default",
        warm_start: bool = False,
    ) -> None:
        if not structures:
            raise XTBloomValueError("a batch needs at least one structure")
        self._structures = list(structures)
        model = _resolve_method(method)
        _reject_unsupported_model_features(model, self._structures)
        self._settings = _ComputeSettings(
            model,
            max_scc_iterations,
            charge_tolerance,
            energy_tolerance,
            electronic_temperature,
            scc_mixer,
            scc_mixer_history,
            scc_mixer_damping,
            determinism,
        )
        self._context = Context(
            _backend_for_model(model, backend, device_id), device_id, cpu_threads
        )
        self._warm_start = bool(warm_start)
        self._last_batch_plan: BatchExecutionPlan | None = None

    def __len__(self) -> int:
        """Return the number of structures in this calculator."""
        return len(self._structures)

    @property
    def backend(self) -> int:
        """Return the resolved execution backend."""
        return self._context.backend

    def set(self, attribute: str, value: object) -> None:
        """Validate and update a compute setting by name."""
        self._settings.set(attribute, value)

    @property
    def last_batch_plan(self) -> BatchExecutionPlan | None:
        """Latest completed finite-queue plan; no native contexts are retained by it."""
        return self._last_batch_plan

    def compute(
        self,
        *,
        raise_on_failure: bool = False,
        auto_batch_size: bool | int | None = None,
        batch_ordering: str = "auto",
        compute_strain: bool = False,
    ) -> BatchResult:
        """Run the batch while preserving successful peers.

        By default the result is returned even when individual systems fail;
        their floating-point slices contain NaNs and diagnostics identify the
        failed peers.  Set ``raise_on_failure=True`` or call
        :meth:`BatchResult.raise_for_status` for strict behavior.

        ``auto_batch_size`` controls automatic slicing of one large batch into
        several ``xtbloom_compute`` calls. ``None`` or ``False`` preserves the
        historical single-call behavior. An integer is a target maximum total
        atom count per chunk (``1`` forces one system per call). ``True`` picks
        a conservative target from the CUDA device's current free memory, or a
        fixed fallback when memory cannot be queried, and retries native
        allocation failures by splitting multi-system chunks. A system larger
        than the target remains indivisible and is attempted by itself.

        ``batch_ordering="auto"`` uses stable exact-AO grouping before slicing
        GFN2 CUDA host/FRESH queues when equal-AO systems cross original chunk
        boundaries. ``"original"`` (or ``"off"``) disables regrouping;
        ``"exact-ao"`` requests it explicitly and rejects unsupported paths.
        Singleton, homogeneous-AO and no-reuse queues keep their original
        schedule. CPU, GFN1, WARM and unsliced calls retain their contracts.
        The immutable ``result.execution_plan`` records the resolved policy,
        reason, inverse mapping, initial/actual chunks, budget and plan hash.

        Slicing restores original system order and peer-local failures. CPU results are
        bit-identical to an unsliced run. CUDA chunking can change eigensolver
        bucket composition, so CUDA results should be compared with the same
        tolerances used for ordinary backend conformance.

        ``auto_batch_size`` cannot be combined with ``warm_start=True``. The
        native context owns one whole-batch checkpoint, so sharing it across
        chunks could seed a system from a different chunk rather than from the
        corresponding system in the preceding logical batch.

        ``compute_strain=True`` requests the native-periodic GFN2
        ``dE/d(strain)`` suffix for every system.  CPU executes this path
        directly and CUDA uses its validated host bridge.  The native contract
        requires every member to be full XYZ periodic for this output;
        molecular, GFN1, and mixed-periodicity requests are rejected before
        output publication.
        """
        if self._warm_start and auto_batch_size not in (None, False):
            raise XTBloomValueError(
                "warm_start=True cannot be combined with auto_batch_size; "
                "use one native batch or disable warm start"
            )
        auto_batch_size = _validated_auto_batch_size(auto_batch_size)
        if not isinstance(batch_ordering, str) or batch_ordering not in {
            "auto",
            "original",
            "off",
            "exact-ao",
        }:
            raise XTBloomValueError(
                f"unknown batch ordering policy: {batch_ordering!r}"
            )
        atom_counts = tuple(len(structure) for structure in self._structures)
        if auto_batch_size is None or auto_batch_size is False:
            limit = None
        elif auto_batch_size is True:
            limit = _resolve_auto_batch_limit(self._context, self._structures)
        else:
            limit = auto_batch_size
        original_indices = tuple(range(len(self._structures)))
        original_batches = atom_bounded_batches(atom_counts, original_indices, limit)
        if self._warm_start:
            ineligible_reason = "warm_start"
        elif limit is None:
            ineligible_reason = "single_native_call"
        elif self._settings.model != library.MODEL_GFN2_XTB:
            ineligible_reason = "unsupported_model"
        elif int(self.backend) != library.BACKEND_CUDA:
            ineligible_reason = "non_cuda_backend"
        elif compute_strain:
            ineligible_reason = "strain_host_bridge"
        else:
            ineligible_reason = None
        ao_counts: tuple[int, ...] = ()
        basis_sha256 = None
        if ineligible_reason is None and batch_ordering not in ("original", "off"):
            from ._gfn2_basis import BASIS_SHA256, GFN2_AO_COUNTS

            try:
                ao_counts = tuple(
                    batching.count_gfn2_aos(structure.numbers.tolist(), GFN2_AO_COUNTS)
                    for structure in self._structures
                )
            except batching.AOGroupingError as error:
                raise XTBloomValueError(str(error)) from error
            basis_sha256 = BASIS_SHA256
        try:
            resolved_policy, reason = batching.resolve_policy(
                batch_ordering,
                ineligible_reason=ineligible_reason,
                ao_counts=ao_counts or None,
                original_batches=original_batches,
            )
        except batching.AOGroupingError as error:
            raise XTBloomValueError(str(error)) from error
        planned_batches = original_batches
        grouping_hash = None
        if resolved_policy == "exact-ao":
            case_ids = tuple(str(index) for index in original_indices)
            grouping_plan = batching.make_plan(
                case_ids,
                len(case_ids),
                "exact-ao",
                dict(zip(case_ids, ao_counts, strict=True)),
                basis_sha256,
            )
            grouping_hash = grouping_plan.plan_sha256
            planned_batches = tuple(
                chunk
                for batch in grouping_plan.batches
                for chunk in atom_bounded_batches(
                    atom_counts, batch.canonical_indices, limit
                )
            )
        plan = BatchExecutionPlan(
            requested_policy=batch_ordering,
            resolved_policy=resolved_policy,
            reason=reason,
            max_total_atoms=limit,
            atom_counts=atom_counts,
            ao_counts=ao_counts,
            basis_sha256=basis_sha256,
            grouping_plan_sha256=grouping_hash,
            planned_batches=planned_batches,
            batches=planned_batches,
        )

        base_flags = (
            library.COMPUTE_ENERGY
            | library.COMPUTE_FORCES
            | library.COMPUTE_ATOMIC_CHARGES
        )
        if any(structure.efield is not None for structure in self._structures):
            # Request a uniform result shape for every auto-sized chunk. A
            # logical mixed field/plain batch must not produce some chunks
            # with dipoles and others without them.
            base_flags |= library.COMPUTE_DIPOLE_MOMENTS
        if compute_strain:
            base_flags |= library.COMPUTE_STRAIN_DERIVATIVES

        use_plan_cache = len(planned_batches) == 1 and auto_batch_size in (
            None,
            False,
        )

        def run_once(structures: Sequence[Structure]) -> _ComputedBatch:
            # Output descriptors are batch-local. In particular, requesting a
            # point-charge output for a zero-point chunk is inconsistent with
            # the native CUDA publication plan even when another chunk has
            # point charges.
            flags = base_flags
            if any(structure.point_charges is not None for structure in structures):
                flags |= library.COMPUTE_POINT_CHARGE_FORCES
            extra_kwargs: dict[str, bool] = {}
            if use_plan_cache and _compute_batch is _DEFAULT_COMPUTE_BATCH:
                extra_kwargs["allow_plan_cache"] = True
            return _compute_batch(
                self._context,
                structures,
                model=self._settings.model,
                max_scc_iterations=self._settings.max_scc_iterations,
                charge_tolerance=self._settings.charge_tolerance,
                energy_tolerance=self._settings.energy_tolerance,
                electronic_temperature=self._settings.electronic_temperature,
                scc_mixer=self._settings.scc_mixer,
                scc_mixer_history=self._settings.scc_mixer_history,
                scc_mixer_damping=self._settings.scc_mixer_damping,
                determinism=self._settings.determinism,
                flags=flags,
                warm_start=self._warm_start,
                **extra_kwargs,
            )

        actual_batches: list[tuple[int, ...]] = []
        allocation_retries: list[tuple[int, ...]] = []

        def run_auto_chunk(indices: tuple[int, ...]) -> list[_ComputedBatch]:
            """Retry only recoverable native allocation failures at smaller sizes."""
            chunk = (
                self._structures
                if indices == original_indices
                else [self._structures[index] for index in indices]
            )
            try:
                computed = run_once(chunk)
            except XTBloomRuntimeError as error:
                if (
                    auto_batch_size is not True
                    or error.status != library.STATUS_ALLOCATION_FAILED
                    or len(chunk) == 1
                ):
                    if indices != tuple(range(len(indices))):
                        raise XTBloomRuntimeError(
                            f"{error.message} (native chunk local indices map to "
                            f"canonical ordinals {indices})",
                            error.status,
                        ) from error
                    raise
                allocation_retries.append(indices)
                left, _ = _split_chunk_near_half(chunk)
                return [
                    *run_auto_chunk(indices[: len(left)]),
                    *run_auto_chunk(indices[len(left) :]),
                ]
            actual_batches.append(indices)
            return [computed]

        computed_batches = [
            computed
            for indices in planned_batches
            for computed in run_auto_chunk(indices)
        ]
        plan = replace(
            plan,
            batches=tuple(actual_batches),
            allocation_retries=tuple(allocation_retries),
        )
        ordered_indices = plan.canonical_indices
        reordered = ordered_indices != original_indices
        ordered_structures = (
            [self._structures[index] for index in ordered_indices]
            if reordered
            else self._structures
        )
        computed = (
            computed_batches[0]
            if len(computed_batches) == 1
            else _merge_computed(computed_batches, ordered_structures)
        )
        if reordered:
            computed = _restore_computed_order(computed, plan, self._structures)
        self._last_batch_plan = plan
        batch_result = BatchResult(computed, self._structures, execution_plan=plan)
        if raise_on_failure:
            batch_result.raise_for_status()
        return batch_result

    def query_gfn2_scc_state_info(self) -> Gfn2SccStateInfo:
        """Query canonical GFN2 reduced SCC state extents and representation hash."""
        return _query_gfn2_scc_state_info(self._structures, self._settings)

    def compute_gfn2_scc(
        self,
        *,
        initial_state: Gfn2SccState | None = None,
        export_state: bool = False,
        observe_first_step: bool = False,
        raise_on_failure: bool = False,
    ) -> Gfn2SccTransactionResult:
        """Run the batch through ``xtbloom_compute_gfn2_scc`` in input order."""
        computed, exported, observation = _execute_gfn2_scc_transaction(
            self._context,
            self._structures,
            self._settings,
            warm_start=self._warm_start,
            initial_state=initial_state,
            export_state=export_state,
            observe_first_step=observe_first_step,
        )
        batch_result = BatchResult(computed, self._structures)
        if raise_on_failure:
            batch_result.raise_for_status()
        return Gfn2SccTransactionResult(
            result=batch_result,
            exported_state=exported,
            observation=observation,
        )

    def hessian(
        self,
        step: float = 5.0e-3,
        *,
        symmetrize: bool = False,
        auto_batch_size: bool | int | None = True,
    ) -> list[np.ndarray]:
        """Return one numerical QM-coordinate Hessian per batch member.

        Every Hessian is a central finite difference of analytic forces. Tasks
        from all members share native ragged force calls under this
        calculator's one backend, device, and ``cpu_threads`` budget; batch size
        never changes that resource budget. The result list preserves input
        order and supports ragged atom counts.

        ``auto_batch_size`` is an independent atom-count limit for internal
        displacement chunks. ``True`` applies the same conservative automatic
        policy for a one-Hessian or many-Hessian call; a positive integer sets
        the limit explicitly, and ``False`` or ``None`` submits every
        displacement task in one native call.

        The calculations use independent fresh SCC states in a temporary
        context, leaving input geometries and any compatible warm checkpoint on
        this calculator unchanged. A failed displacement aborts the complete
        call and identifies its batch member, atom, Cartesian axis, and sign.
        """
        return _compute_numerical_hessians(
            self._structures,
            owner_context=self._context,
            settings=self._settings,
            step=step,
            symmetrize=symmetrize,
            auto_batch_size=auto_batch_size,
            compute_batch_fn=_compute_batch,
        )

    def close(self) -> None:
        """Release this batch calculator's native context."""
        self._context.close()

    def __enter__(self) -> BatchCalculator:  # noqa: PYI034 - Python 3.10 lacks typing.Self
        """Return this calculator for use in a ``with`` block."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release native resources when leaving a ``with`` block."""
        self.close()


_DEFAULT_COMPUTE_BATCH = _compute_batch

__all__ = [
    "ELEMENT_SYMBOLS",
    "SYMBOL_TO_NUMBER",
    "ArrayBatch",
    "ArrayBatchResult",
    "BatchCalculator",
    "BatchResult",
    "Calculator",
    "ChargeResponse",
    "Context",
    "Gfn2SccObservation",
    "Gfn2SccState",
    "Gfn2SccStateInfo",
    "Gfn2SccTransactionResult",
    "PointCharge",
    "Result",
    "Structure",
    "compute_arrays",
    "numbers_to_symbols",
    "symbols_to_numbers",
]
