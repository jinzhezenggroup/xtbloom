"""Numerical QM-coordinate Hessian helpers for :mod:`xtbloom.interface`."""

from __future__ import annotations

import math
import typing
from typing import TYPE_CHECKING, SupportsFloat, SupportsIndex

import numpy as np

from . import library
from .exceptions import XTBloomRuntimeError, XTBloomValueError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .interface import Context, Structure, _ComputedBatch, _ComputeSettings


def _hessian_displacement_chunks(
    context: Context,
    structures: Sequence[Structure],
    auto_batch_size: bool | int | None,
) -> list[list[tuple[int, int]]]:
    """Return lazy task chunks for one or more numerical Hessians.

    Each task identifies ``(system_index, displacement_index)``. The atom-count
    limit has the same meaning as :meth:`BatchCalculator.compute`, so the same
    chunking policy applies whether the caller requests one Hessian or a true
    batch of independent Hessians. Only task identifiers are retained here;
    displaced :class:`Structure` objects are materialized immediately before
    their native call.
    """
    from . import interface as _interface

    auto_batch_size = _interface._validated_auto_batch_size(auto_batch_size)
    total_displaced_atoms = sum(6 * len(structure) ** 2 for structure in structures)
    if auto_batch_size is None or auto_batch_size is False:
        limit = total_displaced_atoms
    elif auto_batch_size is True:
        limit = _interface._resolve_auto_batch_limit_for_total_atoms(
            context, total_displaced_atoms
        )
    else:
        limit = auto_batch_size

    chunks: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    current_atoms = 0
    max_displacement_count = max(6 * len(structure) for structure in structures)
    # Interleave by displacement so a homogeneous complete-Hessian batch sends
    # the same coordinate/sign task from many independent systems together.
    # This preserves ragged members by skipping coordinates they do not own.
    for displacement_index in range(max_displacement_count):
        for system_index, structure in enumerate(structures):
            atom_count = len(structure)
            if displacement_index >= 6 * atom_count:
                continue
            if current and current_atoms + atom_count > limit:
                chunks.append(current)
                current = []
                current_atoms = 0
            current.append((system_index, displacement_index))
            current_atoms += atom_count
    if current:
        chunks.append(current)
    return chunks


def _validated_hessian_step(step: object) -> float:
    """Return one finite positive Cartesian displacement in bohr."""
    if isinstance(step, bool | np.bool_):
        raise XTBloomValueError("Hessian step must be a finite positive number")
    try:
        displacement = float(typing.cast("SupportsFloat | SupportsIndex", step))
    except (TypeError, ValueError, OverflowError):
        raise XTBloomValueError(
            "Hessian step must be a finite positive number"
        ) from None
    if not math.isfinite(displacement) or displacement <= 0.0:
        raise XTBloomValueError("Hessian step must be a finite positive number")
    return displacement


def _compute_numerical_hessians(
    structures: Sequence[Structure],
    *,
    owner_context: Context,
    settings: _ComputeSettings,
    step: object,
    symmetrize: bool,
    auto_batch_size: bool | int | None,
    compute_batch_fn: Callable[..., _ComputedBatch] | None = None,
) -> list[np.ndarray]:
    """Evaluate independent fresh-SCC Cartesian Hessians for *structures*.

    A separate temporary context owns all displacement work. This preserves the
    caller's geometry and any warm checkpoint while allowing displacement tasks
    from different Hessians to share native ragged force calls under one fixed
    CPU-thread or CUDA-device budget.
    """
    from . import interface as _interface

    displacement = _validated_hessian_step(step)
    resolved_auto_batch_size = _interface._validated_auto_batch_size(auto_batch_size)
    batch_runner = (
        compute_batch_fn if compute_batch_fn is not None else _interface._compute_batch
    )

    resolved_backend = owner_context.backend
    device_id = (
        owner_context.device_id if resolved_backend == library.BACKEND_CUDA else None
    )
    references = [np.array(structure.positions, copy=True) for structure in structures]
    hessians = [
        np.zeros((reference.size, reference.size), dtype=np.float64)
        for reference in references
    ]

    def make_displaced_structures(
        tasks: Sequence[tuple[int, int]],
    ) -> list[Structure]:
        """Materialize only the displacement geometries for one native call."""
        displaced = []
        for system_index, displacement_index in tasks:
            source = structures[system_index]
            positions = references[system_index].copy().reshape(-1)
            coordinate, direction_index = divmod(displacement_index, 2)
            positions[coordinate] += (
                displacement if direction_index == 0 else -displacement
            )
            displaced.append(
                _interface.Structure(
                    source.numbers,
                    positions.reshape(references[system_index].shape),
                    charge=source.charge,
                    uhf=source.uhf,
                    spin_channels=source.spin_channels,
                    point_charges=source.point_charges,
                    charge_response=source.charge_response,
                    efield=source.efield,
                )
            )
        return displaced

    def publish_forces(
        computed: _ComputedBatch,
        tasks: Sequence[tuple[int, int]],
    ) -> None:
        """Validate one chunk and accumulate force rows into Hessian columns."""
        axes = ("x", "y", "z")
        failed = []
        first_local: int | None = None
        for local_index, (system_index, displacement_index) in enumerate(tasks):
            status = int(computed.per_system_status[local_index])
            converged = int(computed.scc_converged[local_index])
            if status == library.STATUS_SUCCESS and converged == 1:
                continue
            if first_local is None:
                first_local = local_index
            coordinate = displacement_index // 2
            atom, axis = divmod(coordinate, 3)
            sign = "+" if displacement_index % 2 == 0 else "-"
            failed.append(
                f"system {system_index}, atom {atom}, axis {axes[axis]}, "
                f"displacement {sign}step: {library.status_string(status)}, "
                f"scc_converged={converged}, "
                f"iterations={int(computed.scc_iterations[local_index])}"
            )
        if first_local is not None:
            raise XTBloomRuntimeError(
                "xTBloom Hessian displacement calculations failed: "
                + "; ".join(failed),
                int(computed.per_system_status[first_local]),
            )

        scale = 1.0 / (2.0 * displacement)
        for local_index, (system_index, displacement_index) in enumerate(tasks):
            begin = int(computed.atom_offsets[local_index])
            end = int(computed.atom_offsets[local_index + 1])
            force_row = computed.forces[begin:end].reshape(-1)
            coordinate, direction_index = divmod(displacement_index, 2)
            # H[:, j] = (F(R-h e_j) - F(R+h e_j)) / (2h).
            sign = -scale if direction_index == 0 else scale
            hessians[system_index][:, coordinate] += sign * force_row

    with _interface.Context(
        resolved_backend,
        device_id=device_id,
        cpu_threads=owner_context._cpu_threads,
    ) as context:
        chunks = _hessian_displacement_chunks(
            context, structures, resolved_auto_batch_size
        )

        def run_chunk(tasks: Sequence[tuple[int, int]]) -> None:
            """Evaluate one task chunk, bisecting automatic allocation failures."""
            displaced = make_displaced_structures(tasks)
            try:
                flags = library.COMPUTE_FORCES
                if any(structure.point_charges is not None for structure in displaced):
                    # Point-charge forces are an auxiliary output required by
                    # the native embedded-force plan, not a Hessian coordinate.
                    flags |= library.COMPUTE_POINT_CHARGE_FORCES
                computed = batch_runner(
                    context,
                    displaced,
                    model=settings.model,
                    max_scc_iterations=settings.max_scc_iterations,
                    charge_tolerance=settings.charge_tolerance,
                    energy_tolerance=settings.energy_tolerance,
                    electronic_temperature=settings.electronic_temperature,
                    scc_mixer=settings.scc_mixer,
                    scc_mixer_history=settings.scc_mixer_history,
                    scc_mixer_damping=settings.scc_mixer_damping,
                    determinism=settings.determinism,
                    flags=flags,
                    warm_start=False,
                )
            except XTBloomRuntimeError as error:
                if (
                    resolved_auto_batch_size is not True
                    or error.status != library.STATUS_ALLOCATION_FAILED
                    or len(tasks) == 1
                ):
                    raise
            else:
                publish_forces(computed, tasks)
                return

            # Leave the exception handler and release the failed displaced
            # structures before recursively rebuilding smaller halves.
            del displaced
            midpoint = len(tasks) // 2
            run_chunk(tasks[:midpoint])
            run_chunk(tasks[midpoint:])

        for chunk in chunks:
            run_chunk(chunk)

    results = [np.ascontiguousarray(hessian) for hessian in hessians]
    if symmetrize:
        results = [
            np.ascontiguousarray(0.5 * (hessian + hessian.T)) for hessian in results
        ]
    return results
