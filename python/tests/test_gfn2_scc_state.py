"""Tests for caller-owned GFN2 SCC initial-state transactions."""

from __future__ import annotations

import numpy as np
import pytest
from xtbloom import (
    BatchCalculator,
    Calculator,
    ChargeResponse,
    Gfn2SccState,
    PointCharge,
    Structure,
    XTBloomNotSupportedError,
    XTBloomValueError,
    library,
)


def _water_structure() -> Structure:
    return Structure(
        numbers=np.array([8, 1, 1], dtype=np.int32),
        positions=np.array(
            [
                [0.0000000000, 0.0000000000, -0.7357858611],
                [1.4418315287, 0.0000000000, +0.3678929305],
                [-1.4418315287, 0.0000000000, +0.3678929305],
            ],
            dtype=np.float64,
        ),
        point_charges=PointCharge(
            positions=np.array([[0.0, 0.0, 4.5]], dtype=np.float64),
            charges=np.array([-0.2], dtype=np.float64),
            gammas=np.array([0.35], dtype=np.float64),
        ),
    )


def _methyl_radical() -> Structure:
    return Structure(
        numbers=np.array([6, 1, 1, 1], dtype=np.int32),
        positions=np.array(
            [
                [0.0000000000, 0.0000000000, 0.0],
                [2.0400000000, 0.0000000000, 0.0],
                [-1.0200000000, 1.7666918237, 0.0],
                [-1.0200000000, -1.7666918237, 0.0],
            ],
            dtype=np.float64,
        ),
        uhf=1,
        efield=np.array([0.001, -0.0005, 0.0], dtype=np.float64),
    )


def test_query_import_export_and_fresh_context_replay() -> None:
    """Verify first-step import, read-only observation, and cross-context replay."""
    structures = [_water_structure(), _methyl_radical()]
    with BatchCalculator(
        structures,
        method="GFN2-xTB",
        backend="cpu",
        charge_tolerance=1.0e-12,
        energy_tolerance=1.0e-13,
    ) as calc_a:
        info = calc_a.query_gfn2_scc_state_info()
        assert info.schema_version == library.GFN2_SCC_STATE_SCHEMA_REDUCED_V1
        assert info.model == library.MODEL_GFN2_XTB
        assert info.batch_size == 2
        assert info.total_atoms == 7
        assert info.total_shells == 9
        assert info.total_orbitals == 13
        assert info.total_spin_shells == 4 + 5 * 2
        assert info.total_spin_atoms == 3 + 4 * 2
        assert info.total_hamiltonian_elements == 6 * 6 + 7 * 7 * 2
        assert np.array_equal(info.shell_offsets, [0, 4, 9])
        assert np.array_equal(info.orbital_offsets, [0, 6, 13])
        assert np.allclose(info.valence_electrons, [8.0, 7.0])

        tx_sad = calc_a.compute_gfn2_scc(export_state=True, observe_first_step=True)
        assert tx_sad.exported_state is not None
        assert tx_sad.exported_state.valid
        assert tx_sad.observation is not None
        assert np.all(tx_sad.result.scc_iterations >= 5)

    # Observer non-perturbation on an independent fresh context.
    with BatchCalculator(
        structures,
        method="GFN2-xTB",
        backend="cpu",
        charge_tolerance=1.0e-12,
        energy_tolerance=1.0e-13,
    ) as calc_no_obs:
        tx_no_obs = calc_no_obs.compute_gfn2_scc(
            export_state=True, observe_first_step=False
        )
        assert tx_no_obs.observation is None
        assert tx_no_obs.exported_state is not None
        assert np.array_equal(tx_no_obs.result.energies, tx_sad.result.energies)
        assert np.array_equal(tx_no_obs.result.forces, tx_sad.result.forces)
        assert np.array_equal(
            tx_no_obs.exported_state.shell_charges,
            tx_sad.exported_state.shell_charges,
        )

    # Replay exported state in a brand-new context.
    with BatchCalculator(
        structures,
        method="GFN2-xTB",
        backend="cpu",
        charge_tolerance=1.0e-12,
        energy_tolerance=1.0e-13,
    ) as calc_b:
        tx_replay = calc_b.compute_gfn2_scc(
            initial_state=tx_sad.exported_state,
            export_state=True,
            observe_first_step=True,
            raise_on_failure=True,
        )
        assert tx_replay.observation is not None
        assert tx_replay.exported_state is not None
        assert np.array_equal(
            tx_replay.observation.consumed_shell_charges,
            tx_sad.exported_state.shell_charges,
        )
        assert np.array_equal(
            tx_replay.observation.consumed_atomic_dipoles,
            tx_sad.exported_state.atomic_dipoles,
        )
        assert np.array_equal(
            tx_replay.observation.consumed_atomic_quadrupoles,
            tx_sad.exported_state.atomic_quadrupoles,
        )
        assert (
            np.max(
                np.abs(
                    tx_replay.observation.first_hamiltonian
                    - tx_sad.observation.first_hamiltonian
                )
            )
            > 1.0e-2
        )
        assert np.all(tx_replay.observation.first_residual_rms < 1.0e-12)
        assert np.all(tx_replay.observation.first_residual_max < 1.0e-11)
        assert np.array_equal(tx_replay.result.scc_iterations, [2, 2])
        assert np.allclose(
            tx_replay.result.energies, tx_sad.result.energies, atol=1.0e-12, rtol=0.0
        )
        assert np.allclose(
            tx_replay.result.forces, tx_sad.result.forces, atol=1.0e-10, rtol=0.0
        )
        assert np.allclose(
            tx_replay.result.charges, tx_sad.result.charges, atol=1.0e-10, rtol=0.0
        )


def test_singlepoint_custom_state_and_fail_closed_validation() -> None:
    """Verify Calculator.singlepoint_gfn2_scc and fail-closed validation paths."""
    water = _water_structure()
    with Calculator(
        "GFN2-xTB",
        water.numbers,
        water.positions,
        point_charges=water.point_charges,
        backend="cpu",
    ) as calc:
        info = calc.query_gfn2_scc_state_info()
        custom = Gfn2SccState.from_info(
            info,
            shell_charges=np.array([-0.25, -0.15, 0.20, 0.20], dtype=np.float64),
            atomic_dipoles=np.array(
                [[0.0, 0.0, 0.12], [0.01, 0.0, -0.02], [-0.01, 0.0, -0.02]],
                dtype=np.float64,
            ),
            atomic_quadrupoles=np.zeros((3, 6), dtype=np.float64),
        )
        tx = calc.singlepoint_gfn2_scc(initial_state=custom, observe_first_step=True)
        assert tx.observation is not None
        assert np.allclose(tx.observation.consumed_atomic_charges, [-0.40, 0.20, 0.20])
        ref = calc.singlepoint()
        assert tx.result.energy == pytest.approx(ref.energy, abs=1.0e-10)

        # Wrong representation_hash fails closed with XTBloomValueError.
        bad_hash = Gfn2SccState.from_info(
            info,
            shell_charges=custom.shell_charges,
            atomic_dipoles=custom.atomic_dipoles,
            atomic_quadrupoles=custom.atomic_quadrupoles,
        )
        object.__setattr__(
            bad_hash, "representation_hash", info.representation_hash ^ 1
        )
        with pytest.raises(XTBloomValueError, match="representation_hash"):
            calc.singlepoint_gfn2_scc(initial_state=bad_hash)

        # Non-finite shell charge fails closed with XTBloomValueError.
        nan_state = Gfn2SccState.from_info(
            info,
            shell_charges=np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float64),
            atomic_dipoles=custom.atomic_dipoles,
            atomic_quadrupoles=custom.atomic_quadrupoles,
        )
        with pytest.raises(XTBloomValueError, match="NaN or infinity"):
            calc.singlepoint_gfn2_scc(initial_state=nan_state)

        # Truncated or transposed buffers fail closed with XTBloomValueError.
        with pytest.raises(XTBloomValueError, match="shell_charges must have shape"):
            Gfn2SccState.from_info(
                info,
                shell_charges=np.zeros(3, dtype=np.float64),
                atomic_dipoles=custom.atomic_dipoles,
                atomic_quadrupoles=custom.atomic_quadrupoles,
            )
        with pytest.raises(XTBloomValueError, match="atomic_dipoles must have shape"):
            Gfn2SccState.from_info(
                info,
                shell_charges=custom.shell_charges,
                atomic_dipoles=np.zeros((3, 3), dtype=np.float64)[:2].T,
                atomic_quadrupoles=custom.atomic_quadrupoles,
            )

        # Direct Gfn2SccState with transposed/empty/float-offset arrays is rejected.
        transposed_dip = Gfn2SccState(
            schema_version=info.schema_version,
            model=info.model,
            batch_size=info.batch_size,
            total_atoms=info.total_atoms,
            total_shells=info.total_shells,
            total_orbitals=info.total_orbitals,
            total_spin_shells=info.total_spin_shells,
            total_spin_atoms=info.total_spin_atoms,
            representation_hash=info.representation_hash,
            shell_charges=custom.shell_charges,
            atomic_dipoles=np.zeros((3, 4), dtype=np.float64)[:, :3],
            atomic_quadrupoles=custom.atomic_quadrupoles,
            shell_offsets=np.empty(0, dtype=np.int64),
        )
        with pytest.raises(XTBloomValueError, match="shell_offsets must have shape"):
            calc.singlepoint_gfn2_scc(initial_state=transposed_dip)

        float_offsets = Gfn2SccState(
            schema_version=info.schema_version,
            model=info.model,
            batch_size=info.batch_size,
            total_atoms=info.total_atoms,
            total_shells=info.total_shells,
            total_orbitals=info.total_orbitals,
            total_spin_shells=info.total_spin_shells,
            total_spin_atoms=info.total_spin_atoms,
            representation_hash=info.representation_hash,
            shell_charges=custom.shell_charges,
            atomic_dipoles=custom.atomic_dipoles,
            atomic_quadrupoles=custom.atomic_quadrupoles,
            shell_offsets=np.array([0.0, 4.0], dtype=np.float64),
        )
        with pytest.raises(XTBloomValueError, match="integer dtype"):
            calc.singlepoint_gfn2_scc(initial_state=float_offsets)

    # warm_start=True + initial_state fails closed; initial_state=None interleaves
    # cleanly with singlepoint() and falls back to FRESH on charge/policy changes.
    with Calculator(
        "GFN2-xTB", water.numbers, water.positions, backend="cpu", warm_start=True
    ) as warm_calc:
        w_info = warm_calc.query_gfn2_scc_state_info()
        zero_state = Gfn2SccState.from_info(
            w_info,
            shell_charges=np.zeros(w_info.total_spin_shells, dtype=np.float64),
            atomic_dipoles=np.zeros((w_info.total_spin_atoms, 3), dtype=np.float64),
            atomic_quadrupoles=np.zeros((w_info.total_spin_atoms, 6), dtype=np.float64),
        )
        with pytest.raises(XTBloomValueError, match="SCC_START_FRESH"):
            warm_calc.singlepoint_gfn2_scc(initial_state=zero_state)

        r0 = warm_calc.singlepoint()
        r1 = warm_calc.singlepoint_gfn2_scc()
        assert r1.result.energy == pytest.approx(r0.energy, abs=1.0e-10)
        warm_calc.update(positions=water.positions + 0.002)
        r2 = warm_calc.singlepoint_gfn2_scc()
        assert r2.result.scc_converged
        warm_calc.update(charge=1.0, uhf=1)
        r3 = warm_calc.singlepoint_gfn2_scc()
        assert r3.result.scc_converged

    # GFN1-xTB and periodic charge response fail closed with XTBloomNotSupportedError.
    with Calculator("GFN1-xTB", water.numbers, water.positions, backend="cpu") as gfn1:
        with pytest.raises(XTBloomNotSupportedError):
            gfn1.query_gfn2_scc_state_info()
        with pytest.raises(XTBloomNotSupportedError):
            gfn1.singlepoint_gfn2_scc()

    with (
        Calculator(
            "GFN2-xTB",
            water.numbers,
            water.positions,
            charge_response=ChargeResponse(
                shifts=np.zeros(3, dtype=np.float64),
                matrix=np.zeros((3, 3), dtype=np.float64),
            ),
            backend="cpu",
        ) as qmmm,
        pytest.raises(XTBloomNotSupportedError),
    ):
        qmmm.query_gfn2_scc_state_info()
