"""Pure-stdlib :mod:`ctypes` mirrors of ``include/xtbloom/xtbloom.h``.

Keeping the public C ABI constants and structure layouts in a dependency-free
module lets both the shipped Python package (:mod:`xtbloom.library`) and
standalone repository/CI tools (such as ``tools/conformance/xtbloom_public_api.py``
and ``tests/abi/check_abi_mirrors.py``) share a single authoritative definition
without requiring third-party packages like NumPy in minimal test environments.
"""

from __future__ import annotations

import ctypes

# --- ABI constants (verified against include/xtbloom/xtbloom.h in CI) --------

API_VERSION = 1

STATUS_SUCCESS = 0
STATUS_INVALID_ARGUMENT = 1
STATUS_BACKEND_UNAVAILABLE = 2
STATUS_NOT_SUPPORTED = 3
STATUS_ALLOCATION_FAILED = 4
STATUS_NOT_IMPLEMENTED = 5
STATUS_INTERNAL_ERROR = 6
STATUS_SCC_NOT_CONVERGED = 7
STATUS_EIGENSOLVER_FAILED = 8

REQUEST_IDLE = 0
REQUEST_PENDING = 1
REQUEST_COMPLETE = 2

BACKEND_AUTO = 0
BACKEND_CPU = 1
BACKEND_CUDA = 2
BACKEND_ROCM = 3

MEMORY_HOST = 0
MEMORY_CUDA_DEVICE = 1
MEMORY_ROCM_DEVICE = 2

MODEL_GFN1_XTB = 1
MODEL_GFN2_XTB = 2

SCC_START_FRESH = 1
SCC_START_WARM = 2

SCC_MIXER_MODIFIED_BROYDEN = 1

DETERMINISM_DEFAULT = 0
DETERMINISM_REPRODUCIBLE = 1

GFN2_SCC_STATE_SCHEMA_REDUCED_V1 = 1

DEFAULT_SCC_MIXER_HISTORY = 8
DEFAULT_SCC_MIXER_DAMPING = 0.4
MAX_SCC_MIXER_HISTORY = 64

COMPUTE_ENERGY = 1 << 0
COMPUTE_FORCES = 1 << 1
COMPUTE_ATOMIC_CHARGES = 1 << 2
COMPUTE_POINT_CHARGE_FORCES = 1 << 3
COMPUTE_DIPOLE_MOMENTS = 1 << 4
COMPUTE_STRAIN_DERIVATIVES = 1 << 5

RESULT_FORCES_EXCLUDE_EXTERNAL_OPERATOR_DERIVATIVES = 1 << 0
RESULT_DIPOLE_MOMENTS = 1 << 4
RESULT_STRAIN_DERIVATIVES = 1 << 5

# Interaction-type tags (mirror of xtbloom_interaction_type_t). Both released
# backends execute the uniform electric field; the remaining values stay
# reserved and return NOT_IMPLEMENTED so future interactions never renumber an
# existing tag.
INTERACTION_NONE = 0
INTERACTION_ELECTRIC_FIELD = 0x0101
INTERACTION_ELECTRIC_FIELD_GRADIENT = 0x0102
INTERACTION_POINT_CHARGES_MULTIPOLE = 0x0103
INTERACTION_ATOMIC_POTENTIAL_GRID = 0x0104
INTERACTION_ALPB_SOLVATION = 0x0201
INTERACTION_GBSA_SOLVATION = 0x0202
INTERACTION_GB_SOLVATION = 0x0203
INTERACTION_GBE_SOLVATION = 0x0204
INTERACTION_DDX_SOLVATION = 0x0205
INTERACTION_D3_DISPERSION = 0x0301
INTERACTION_D4_VARIANT_DISPERSION = 0x0302
INTERACTION_HALOGEN_BOND = 0x0401

PERIODIC_AXES_NONE = 0
PERIODIC_AXIS_X = 1 << 0
PERIODIC_AXIS_Y = 1 << 1
PERIODIC_AXIS_Z = 1 << 2
PERIODIC_AXES_XYZ = PERIODIC_AXIS_X | PERIODIC_AXIS_Y | PERIODIC_AXIS_Z

# DLPack device/dtype codes used by the xTBloom-owned result producer
# (mirrors DLPack 1.0; see xtbloom._dlpack for the consumer-side constants).
DLPACK_DEVICE_CPU = 1
DLPACK_DEVICE_CUDA = 2
DLPACK_DTYPE_INT = 0
DLPACK_DTYPE_UINT = 1
DLPACK_DTYPE_FLOAT = 2
DLPACK_DTYPE_BFLOAT = 4
DLPACK_DTYPE_BOOL = 6
DLPACK_MAX_NDIM = 8

KELVIN_TO_HARTREE = 3.166808578545117e-6
DEFAULT_ELECTRONIC_TEMPERATURE = 300.0 * KELVIN_TO_HARTREE

# --- ctypes mirrors of the public ABI structures -----------------------------


class ContextOptions(ctypes.Structure):
    """ctypes mirror of ``xtbloom_context_options_t`` ABI version 1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("backend", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("cpu_threads", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("stream", ctypes.c_void_p),
    ]


class ConstBuffer(ctypes.Structure):
    """ctypes mirror of ``xtbloom_const_buffer_t`` (caller-owned input view)."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("size_bytes", ctypes.c_size_t),
        ("memory_space", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


class Buffer(ctypes.Structure):
    """ctypes mirror of ``xtbloom_buffer_t`` (caller-owned output view)."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("size_bytes", ctypes.c_size_t),
        ("memory_space", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


class Batch(ctypes.Structure):
    """ctypes mirror of ``xtbloom_batch_t`` through the ABI-v4 lattice suffix."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("batch_size", ctypes.c_int64),
        ("total_atoms", ctypes.c_int64),
        ("total_point_charges", ctypes.c_int64),
        ("total_charge_response_elements", ctypes.c_int64),
        ("atom_offsets", ConstBuffer),
        ("atomic_numbers", ConstBuffer),
        ("positions", ConstBuffer),
        ("molecular_charges", ConstBuffer),
        ("unpaired_electrons", ConstBuffer),
        ("point_charge_offsets", ConstBuffer),
        ("point_charge_positions", ConstBuffer),
        ("point_charge_values", ConstBuffer),
        ("point_charge_gammas", ConstBuffer),
        ("atomic_potential_shifts", ConstBuffer),
        ("charge_response_offsets", ConstBuffer),
        ("charge_response_matrix", ConstBuffer),
        ("spin_channels", ConstBuffer),
        ("total_interactions", ctypes.c_int64),
        ("interaction_descriptors", ConstBuffer),
        ("interaction_payload", ConstBuffer),
        ("cell_matrices", ConstBuffer),
        ("periodic_axes", ConstBuffer),
    ]


class Interaction(ctypes.Structure):
    """ctypes mirror of ``xtbloom_interaction_t`` (one attachment entry)."""

    _fields_ = [
        ("type", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("system_index", ctypes.c_int64),
        ("payload_offset", ctypes.c_uint64),
        ("payload_size", ctypes.c_uint64),
    ]


class ComputeOptions(ctypes.Structure):
    """ctypes mirror of ``xtbloom_compute_options_t`` through ABI version 3."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("model", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("max_scc_iterations", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("charge_tolerance", ctypes.c_double),
        ("energy_tolerance", ctypes.c_double),
        ("electronic_temperature", ctypes.c_double),
        ("scc_start_mode", ctypes.c_int32),
        ("reserved_v2", ctypes.c_uint32),
        ("scc_mixer", ctypes.c_int32),
        ("scc_mixer_history", ctypes.c_int32),
        ("scc_mixer_damping", ctypes.c_double),
        ("determinism", ctypes.c_int32),
        ("reserved_v3", ctypes.c_uint32),
    ]


class BatchResult(ctypes.Structure):
    """ctypes mirror of ``xtbloom_batch_result_t`` through the ABI-v3 suffix."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("energies", Buffer),
        ("forces", Buffer),
        ("atomic_charges", Buffer),
        ("point_charge_forces", Buffer),
        ("scc_iterations", Buffer),
        ("scc_converged", Buffer),
        ("per_system_status", Buffer),
        ("dipole_moments", Buffer),
        ("quadrupole_moments", Buffer),
        ("wiberg_orders", Buffer),
        ("spin_populations", Buffer),
        ("strain_derivatives", Buffer),
    ]


class WorkspaceQuery(ctypes.Structure):
    """ctypes mirror of ``xtbloom_workspace_query_t`` ABI version 1.

    ``compute_flags`` is an input; the four sizing fields are filled by
    ``xtbloom_plan_query_workspace``.
    """

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("compute_flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("host_required_bytes", ctypes.c_uint64),
        ("host_required_alignment", ctypes.c_uint32),
        ("device_required_bytes", ctypes.c_uint64),
        ("device_required_alignment", ctypes.c_uint32),
        ("reserved_v2", ctypes.c_uint32),
    ]


class RequestInfo(ctypes.Structure):
    """ctypes mirror of ``xtbloom_request_info_t`` ABI version 1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("state", ctypes.c_int32),
        ("completion_status", ctypes.c_int32),
        ("result_flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class ResultOwnerOptions(ctypes.Structure):
    """ctypes mirror of ``xtbloom_result_owner_options_t`` ABI version 1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("memory_space", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("size_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint32),
    ]


class DlpackView(ctypes.Structure):
    """ctypes mirror of ``xtbloom_dlpack_view_t`` ABI version 1.

    ``shape`` is a caller-owned pointer to ``ndim`` ``int64`` extents that is
    copied by xTBloom during the export call.
    """

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("byte_offset", ctypes.c_uint64),
        ("dtype_code", ctypes.c_int32),
        ("dtype_bits", ctypes.c_int32),
        ("dtype_lanes", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
    ]


class Gfn2SccStateInfo(ctypes.Structure):
    """ctypes mirror of ``xtbloom_gfn2_scc_state_info_t`` ABI version 1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("schema_version", ctypes.c_int32),
        ("model", ctypes.c_int32),
        ("batch_size", ctypes.c_int64),
        ("total_atoms", ctypes.c_int64),
        ("total_shells", ctypes.c_int64),
        ("total_orbitals", ctypes.c_int64),
        ("total_spin_shells", ctypes.c_int64),
        ("total_spin_atoms", ctypes.c_int64),
        ("total_hamiltonian_elements", ctypes.c_int64),
        ("representation_hash", ctypes.c_uint64),
    ]


class Gfn2SccStateView(ctypes.Structure):
    """ctypes mirror of ``xtbloom_gfn2_scc_state_view_t`` ABI version 1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("schema_version", ctypes.c_int32),
        ("model", ctypes.c_int32),
        ("batch_size", ctypes.c_int64),
        ("total_atoms", ctypes.c_int64),
        ("total_shells", ctypes.c_int64),
        ("total_orbitals", ctypes.c_int64),
        ("total_spin_shells", ctypes.c_int64),
        ("total_spin_atoms", ctypes.c_int64),
        ("representation_hash", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("shell_offsets", ConstBuffer),
        ("orbital_offsets", ConstBuffer),
        ("valence_electrons", ConstBuffer),
        ("shell_charges", ConstBuffer),
        ("atomic_dipoles", ConstBuffer),
        ("atomic_quadrupoles", ConstBuffer),
    ]


class Gfn2SccStateExport(ctypes.Structure):
    """ctypes mirror of ``xtbloom_gfn2_scc_state_export_t`` ABI version 1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("schema_version", ctypes.c_int32),
        ("model", ctypes.c_int32),
        ("batch_size", ctypes.c_int64),
        ("total_atoms", ctypes.c_int64),
        ("total_shells", ctypes.c_int64),
        ("total_orbitals", ctypes.c_int64),
        ("total_spin_shells", ctypes.c_int64),
        ("total_spin_atoms", ctypes.c_int64),
        ("representation_hash", ctypes.c_uint64),
        ("valid", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("shell_offsets", Buffer),
        ("orbital_offsets", Buffer),
        ("valence_electrons", Buffer),
        ("shell_charges", Buffer),
        ("atomic_dipoles", Buffer),
        ("atomic_quadrupoles", Buffer),
    ]


class Gfn2SccObservation(ctypes.Structure):
    """ctypes mirror of ``xtbloom_gfn2_scc_observation_t`` ABI version 1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("consumed_shell_charges", Buffer),
        ("consumed_atomic_charges", Buffer),
        ("consumed_atomic_dipoles", Buffer),
        ("consumed_atomic_quadrupoles", Buffer),
        ("first_hamiltonian", Buffer),
        ("first_residual_rms", Buffer),
        ("first_residual_max", Buffer),
    ]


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
    "RequestInfo",
    "ResultOwnerOptions",
    "WorkspaceQuery",
]
