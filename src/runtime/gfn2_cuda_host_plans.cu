#include "runtime/gfn2_cuda_host_plans.cuh"
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "backends/cuda/gfn1_classical_corrections.cuh"
#include "backends/cuda/gfn2_geometry.cuh"
#include "data/parameters/d4.hpp"
#include "data/parameters/gfn1.hpp"
#include "data/parameters/gfn1_d3.hpp"
#include "runtime/gfn2_cuda_periodic_bridge.cuh"

namespace xtbloom::detail::cuda_exec {

using namespace xtbloom::detail::cuda;
using namespace xtbloom::detail::gfn2;

Gfn2CudaSccStartMode public_scc_start_mode(const xtbloom_compute_options_t& options) noexcept {
  return options.struct_size >= XTBLOOM_COMPUTE_OPTIONS_V2_SIZE &&
                 options.scc_start_mode == XTBLOOM_SCC_START_WARM
             ? Gfn2CudaSccStartMode::kWarm
             : Gfn2CudaSccStartMode::kFresh;
}

bool has_compute_options_v3(const xtbloom_compute_options_t& options) noexcept {
  return options.struct_size >= XTBLOOM_COMPUTE_OPTIONS_V3_SIZE;
}

xtbloom_scc_mixer_t public_scc_mixer(const xtbloom_compute_options_t& options) noexcept {
  return has_compute_options_v3(options) ? options.scc_mixer : XTBLOOM_SCC_MIXER_MODIFIED_BROYDEN;
}

std::int32_t public_scc_mixer_history(const xtbloom_compute_options_t& options) noexcept {
  return has_compute_options_v3(options) ? options.scc_mixer_history : kDefaultMixerHistory;
}

double public_scc_mixer_damping(const xtbloom_compute_options_t& options) noexcept {
  return has_compute_options_v3(options) ? options.scc_mixer_damping : kDefaultMixerDamping;
}

xtbloom_determinism_t public_determinism(const xtbloom_compute_options_t& options) noexcept {
  return has_compute_options_v3(options) ? options.determinism : XTBLOOM_DETERMINISM_DEFAULT;
}

xtbloom_status_t validate_public_execution_policy(const xtbloom_compute_options_t& options,
                                                  std::string& error) {
  if (!has_compute_options_v3(options)) return XTBLOOM_STATUS_SUCCESS;
  if (options.scc_mixer != XTBLOOM_SCC_MIXER_MODIFIED_BROYDEN) {
    error = "CUDA GFN2 setup supports only modified-Broyden SCC mixing";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (options.scc_mixer_history < 1 || options.scc_mixer_history > 64) {
    error = "CUDA GFN2 SCC mixer history must be between 1 and 64";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (!std::isfinite(options.scc_mixer_damping) || options.scc_mixer_damping <= 0.0 ||
      options.scc_mixer_damping > 1.0) {
    error = "CUDA GFN2 SCC mixer damping must be finite and in (0, 1]";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (options.determinism != XTBLOOM_DETERMINISM_DEFAULT &&
      options.determinism != XTBLOOM_DETERMINISM_REPRODUCIBLE) {
    error = "CUDA GFN2 determinism policy is unknown";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (options.reserved_v3 != 0u) {
    error = "CUDA GFN2 compute-options reserved_v3 field must be zero";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t configured_integral_task_schedule(const Gfn2IntegralTaskAccounting& accounting,
                                                   bool& compact, std::string& error) {
  const char* configured = std::getenv("XTBLOOM_CUDA_SHELL_PAIR_SCHEDULE");
  if (configured == nullptr) {
    compact = prefer_gfn2_compact_integral_tasks(accounting);
    return XTBLOOM_STATUS_SUCCESS;
  }
  if (std::strcmp(configured, "compact") == 0) {
    compact = true;
    return XTBLOOM_STATUS_SUCCESS;
  }
  if (std::strcmp(configured, "legacy") == 0) {
    compact = false;
    return XTBLOOM_STATUS_SUCCESS;
  }
  error = "XTBLOOM_CUDA_SHELL_PAIR_SCHEDULE must be exactly compact or legacy";
  return XTBLOOM_STATUS_INVALID_ARGUMENT;
}

xtbloom_status_t validate_nonblocking_interaction_staging(const xtbloom_batch_t& batch,
                                                          std::string& error) {
  if (batch.struct_size < XTBLOOM_BATCH_V3_SIZE || batch.total_interactions == 0 ||
      batch.interaction_descriptors.memory_space != XTBLOOM_MEMORY_CUDA_DEVICE ||
      batch.interaction_payload.memory_space != XTBLOOM_MEMORY_HOST) {
    return XTBLOOM_STATUS_SUCCESS;
  }

  std::size_t released_payload_capacity = 0u;
  if (!checked_bytes(batch.batch_size, 32u, released_payload_capacity)) {
    error = "CUDA released interaction payload capacity overflows size_t";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  constexpr std::size_t kPayloadAlignmentSlack = alignof(double) - 1u;
  if (released_payload_capacity >
          std::numeric_limits<std::size_t>::max() - kPayloadAlignmentSlack ||
      batch.interaction_payload.size_bytes > released_payload_capacity + kPayloadAlignmentSlack) {
    error =
        "asynchronous CUDA interaction staging requires a device descriptor/host payload view "
        "to fit the fixed released payload capacity";
    return XTBLOOM_STATUS_NOT_SUPPORTED;
  }
  return XTBLOOM_STATUS_SUCCESS;
}

std::uint64_t TopologyKey::fingerprint() const noexcept {
  std::uint64_t hash = 0x4750555854424b59ULL;
  hash_append(hash, static_cast<std::uint32_t>(model));
  hash_append_vector(hash, atom_offsets);
  hash_append_vector(hash, atomic_numbers);
  hash_append_vector(hash, molecular_charges);
  hash_append_vector(hash, unpaired_electrons);
  hash_append_vector(hash, spin_channels);
  hash_append_vector(hash, point_offsets);
  hash_append_vector(hash, response_offsets);
  hash_append(hash, flags);
  hash_append(hash, static_cast<std::uint32_t>(maximum_iterations));
  hash_append(hash, double_bits(charge_tolerance));
  hash_append(hash, double_bits(energy_tolerance));
  hash_append(hash, double_bits(electronic_temperature));
  hash_append(hash, static_cast<std::uint32_t>(scc_mixer));
  hash_append(hash, static_cast<std::uint32_t>(scc_mixer_history));
  hash_append(hash, double_bits(scc_mixer_damping));
  hash_append(hash, static_cast<std::uint32_t>(determinism));
  hash_append(hash, periodic_enabled ? 1u : 0u);
  hash_append(hash, native_lattice_enabled ? 1u : 0u);
  hash_append_vector(hash, cell_matrices);
  hash_append_vector(hash, periodic_axes);
  return hash == 0u ? 1u : hash;
}

xtbloom_status_t validate_offsets(const char* name, const std::vector<std::int64_t>& offsets,
                                  std::int64_t batch_size, std::int64_t total,
                                  bool require_nonempty, std::string& error) {
  if (offsets.size() != static_cast<std::size_t>(batch_size + 1) || offsets.front() != 0 ||
      offsets.back() != total) {
    error = std::string(name) + " does not delimit the declared ragged batch";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  for (std::int64_t system = 0; system < batch_size; ++system) {
    const std::int64_t begin = offsets[static_cast<std::size_t>(system)];
    const std::int64_t end = offsets[static_cast<std::size_t>(system + 1)];
    if (end < begin || (require_nonempty && end == begin)) {
      error = std::string(name) + " is not monotone or contains an empty molecule";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
  }
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t populate_host_native_lattice_key(const xtbloom_batch_t& batch, TopologyKey& key,
                                                  std::string& error) {
  std::int64_t cell_elements = 0;
  if (!checked_elements(batch.batch_size, 9, cell_elements) || batch.batch_size <= 0) {
    error = "native lattice extent overflows int64_t";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  key.cell_matrices.assign(static_cast<std::size_t>(cell_elements), 0.0);
  key.periodic_axes.assign(static_cast<std::size_t>(batch.batch_size), XTBLOOM_PERIODIC_AXES_NONE);
  key.native_lattice_enabled = false;
  if (!native_lattice_active(batch)) return XTBLOOM_STATUS_SUCCESS;

  xtbloom_status_t status = copy_host_buffer("cell_matrices", batch.cell_matrices, cell_elements,
                                             key.cell_matrices, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = copy_host_buffer("periodic_axes", batch.periodic_axes, batch.batch_size,
                            key.periodic_axes, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  for (std::int64_t system = 0; system < batch.batch_size; ++system) {
    const std::size_t cell_offset = static_cast<std::size_t>(system) * 9u;
    const std::int32_t mask = key.periodic_axes[static_cast<std::size_t>(system)];
    double* const cell = key.cell_matrices.data() + cell_offset;
    if (mask == XTBLOOM_PERIODIC_AXES_NONE) {
      for (int element = 0; element < 9; ++element) {
        if (cell[element] != 0.0) {
          error = "a nonperiodic batch item must use an all-zero cell matrix";
          return XTBLOOM_STATUS_INVALID_ARGUMENT;
        }
        cell[element] = 0.0;
      }
      continue;
    }
    if ((mask & ~XTBLOOM_PERIODIC_AXES_XYZ) != 0) {
      error = "periodic_axes contains unknown mask bits";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    if (mask != XTBLOOM_PERIODIC_AXES_XYZ) {
      error = "one- and two-dimensional periodic axes are reserved but not supported";
      return XTBLOOM_STATUS_NOT_SUPPORTED;
    }
    if (!gfn2::valid_lattice_cell_3d_binary64(cell)) {
      error = "a periodic cell must be finite, right-handed, and nonsingular";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    for (int element = 0; element < 9; ++element) {
      if (cell[element] == 0.0) cell[element] = 0.0;
    }
    key.native_lattice_enabled = true;
  }
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t make_topology_key(const xtbloom_batch_t& batch,
                                   const xtbloom_compute_options_t& options, TopologyKey& key,
                                   std::vector<double>& positions,
                                   std::vector<double>& point_positions,
                                   std::vector<double>& point_values,
                                   std::vector<double>& point_gammas,
                                   std::vector<double>& periodic_shifts,
                                   std::vector<double>& periodic_response, std::string& error) {
  if (batch.batch_size <= 0 || batch.total_atoms <= 0 || batch.total_point_charges < 0 ||
      batch.total_charge_response_elements < 0 ||
      (options.model != XTBLOOM_MODEL_GFN1_XTB && options.model != XTBLOOM_MODEL_GFN2_XTB) ||
      options.max_scc_iterations <= 0 || !std::isfinite(options.charge_tolerance) ||
      options.charge_tolerance <= 0.0 || !std::isfinite(options.energy_tolerance) ||
      options.energy_tolerance <= 0.0 || !std::isfinite(options.electronic_temperature) ||
      options.electronic_temperature < 0.0) {
    error = "invalid CUDA xTB setup dimensions or compute policy";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }

  xtbloom_status_t status = validate_public_execution_policy(options, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  key.model = options.model;
  status = copy_host_buffer("atom_offsets", batch.atom_offsets, batch.batch_size + 1,
                            key.atom_offsets, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = validate_offsets("atom_offsets", key.atom_offsets, batch.batch_size, batch.total_atoms,
                            true, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = copy_host_buffer("atomic_numbers", batch.atomic_numbers, batch.total_atoms,
                            key.atomic_numbers, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = copy_host_buffer("positions", batch.positions, batch.total_atoms * 3, positions, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = copy_host_buffer("molecular_charges", batch.molecular_charges, batch.batch_size,
                            key.molecular_charges, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = copy_host_buffer("unpaired_electrons", batch.unpaired_electrons, batch.batch_size,
                            key.unpaired_electrons, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  const bool spin_channels_present =
      batch.struct_size >= XTBLOOM_BATCH_V2_SIZE &&
      (batch.spin_channels.data != nullptr || batch.spin_channels.size_bytes != 0u);
  if (spin_channels_present) {
    status = copy_host_buffer("spin_channels", batch.spin_channels, batch.batch_size,
                              key.spin_channels, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  } else {
    key.spin_channels.assign(static_cast<std::size_t>(batch.batch_size), 1);
  }

  for (std::int64_t atom = 0; atom < batch.total_atoms; ++atom) {
    const std::int32_t atomic_number = key.atomic_numbers[static_cast<std::size_t>(atom)];
    if (atomic_number <= 0 || atomic_number > 118) {
      error = "atomic_numbers contains an unsupported element";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
  }
  for (std::int64_t system = 0; system < batch.batch_size; ++system) {
    if (!std::isfinite(key.molecular_charges[static_cast<std::size_t>(system)])) {
      error = "molecular_charges contains a nonfinite value";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    std::int32_t& channels = key.spin_channels[static_cast<std::size_t>(system)];
    if (channels == 0) {
      channels = key.unpaired_electrons[static_cast<std::size_t>(system)] == 0 ? 1 : 2;
    }
    if (channels != 1 && channels != 2) {
      error = "spin_channels values must be zero (auto), one, or two";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
  }
  for (const double coordinate : positions) {
    if (!std::isfinite(coordinate)) {
      error = "positions contains a nonfinite value";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
  }

  if (batch.total_point_charges != 0 || batch.point_charge_offsets.data != nullptr) {
    status = copy_host_buffer("point_charge_offsets", batch.point_charge_offsets,
                              batch.batch_size + 1, key.point_offsets, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = validate_offsets("point_charge_offsets", key.point_offsets, batch.batch_size,
                              batch.total_point_charges, false, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  } else {
    key.point_offsets.assign(static_cast<std::size_t>(batch.batch_size + 1), 0);
  }
  status = copy_host_buffer("point_charge_positions", batch.point_charge_positions,
                            batch.total_point_charges * 3, point_positions, error, true);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = copy_host_buffer("point_charge_values", batch.point_charge_values,
                            batch.total_point_charges, point_values, error, true);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = copy_host_buffer("point_charge_gammas", batch.point_charge_gammas,
                            batch.total_point_charges, point_gammas, error, true);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  for (const double value : point_positions) {
    if (!std::isfinite(value)) {
      error = "point_charge_positions contains a nonfinite value";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
  }
  for (std::size_t point = 0; point < point_values.size(); ++point) {
    if (!std::isfinite(point_values[point]) || !std::isfinite(point_gammas[point]) ||
        point_gammas[point] <= 0.0) {
      error = "point charge values must be finite and gammas must be finite and positive";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
  }

  key.periodic_enabled =
      batch.atomic_potential_shifts.data != nullptr || batch.total_charge_response_elements != 0 ||
      batch.charge_response_offsets.data != nullptr || batch.charge_response_matrix.data != nullptr;
  if (batch.atomic_potential_shifts.data != nullptr) {
    status = copy_host_buffer("atomic_potential_shifts", batch.atomic_potential_shifts,
                              batch.total_atoms, periodic_shifts, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  } else {
    periodic_shifts.assign(static_cast<std::size_t>(batch.total_atoms), 0.0);
  }

  std::vector<std::int64_t> expected_response_offsets(
      static_cast<std::size_t>(batch.batch_size + 1), 0);
  for (std::int64_t system = 0; system < batch.batch_size; ++system) {
    const std::int64_t atoms = key.atom_offsets[static_cast<std::size_t>(system + 1)] -
                               key.atom_offsets[static_cast<std::size_t>(system)];
    if (atoms > 0 && atoms > std::numeric_limits<std::int64_t>::max() / atoms) {
      error = "periodic response extent overflows int64_t";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    const std::int64_t elements = atoms * atoms;
    const std::int64_t previous = expected_response_offsets[static_cast<std::size_t>(system)];
    if (elements > std::numeric_limits<std::int64_t>::max() - previous) {
      error = "periodic response prefix sum overflows int64_t";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    expected_response_offsets[static_cast<std::size_t>(system + 1)] = previous + elements;
  }
  if (batch.total_charge_response_elements != 0 || batch.charge_response_offsets.data != nullptr ||
      batch.charge_response_matrix.data != nullptr) {
    status = copy_host_buffer("charge_response_offsets", batch.charge_response_offsets,
                              batch.batch_size + 1, key.response_offsets, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    if (key.response_offsets != expected_response_offsets ||
        batch.total_charge_response_elements != expected_response_offsets.back()) {
      error = "charge_response_offsets does not match the dense per-system atom layout";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    status = copy_host_buffer("charge_response_matrix", batch.charge_response_matrix,
                              batch.total_charge_response_elements, periodic_response, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  } else {
    key.response_offsets = expected_response_offsets;
    periodic_response.assign(static_cast<std::size_t>(expected_response_offsets.back()), 0.0);
  }
  for (const double value : periodic_shifts) {
    if (!std::isfinite(value)) {
      error = "atomic_potential_shifts contains a nonfinite value";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
  }
  for (const double value : periodic_response) {
    if (!std::isfinite(value)) {
      error = "charge_response_matrix contains a nonfinite value";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
  }

  status = populate_host_native_lattice_key(batch, key, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  key.flags = options.flags;
  key.maximum_iterations = options.max_scc_iterations;
  key.charge_tolerance = options.charge_tolerance;
  key.energy_tolerance = options.energy_tolerance;
  key.electronic_temperature = options.electronic_temperature;
  key.scc_mixer = public_scc_mixer(options);
  key.scc_mixer_history = public_scc_mixer_history(options);
  key.scc_mixer_damping = public_scc_mixer_damping(options);
  key.determinism = public_determinism(options);
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t make_topology_only_seed(
    const Gfn2CudaTopologyHostSnapshot& snapshot, const xtbloom_compute_options_t& options,
    TopologyKey& key, std::vector<double>& positions, std::vector<double>& point_positions,
    std::vector<double>& point_values, std::vector<double>& point_gammas,
    std::vector<double>& periodic_shifts, std::vector<double>& periodic_response,
    std::string& error) {
  if (snapshot.batch_size <= 0 || snapshot.total_atoms < snapshot.batch_size ||
      snapshot.total_point_charges < 0 ||
      snapshot.atom_offsets.size() != static_cast<std::size_t>(snapshot.batch_size + 1) ||
      snapshot.atomic_numbers.size() != static_cast<std::size_t>(snapshot.total_atoms) ||
      snapshot.molecular_charges.size() != static_cast<std::size_t>(snapshot.batch_size) ||
      snapshot.unpaired_electrons.size() != static_cast<std::size_t>(snapshot.batch_size) ||
      snapshot.spin_channels.size() != static_cast<std::size_t>(snapshot.batch_size) ||
      snapshot.point_charge_offsets.size() != static_cast<std::size_t>(snapshot.batch_size + 1) ||
      snapshot.charge_response_offsets.size() !=
          static_cast<std::size_t>(snapshot.batch_size + 1)) {
    error = "CUDA topology staging returned an inconsistent host snapshot";
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }

  xtbloom_status_t status = validate_public_execution_policy(options, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  key.model = options.model;
  key.atom_offsets = snapshot.atom_offsets;
  key.atomic_numbers = snapshot.atomic_numbers;
  key.molecular_charges = snapshot.molecular_charges;
  key.unpaired_electrons = snapshot.unpaired_electrons;
  key.spin_channels = snapshot.spin_channels;
  key.point_offsets = snapshot.point_charge_offsets;
  key.response_offsets = snapshot.charge_response_offsets;
  key.flags = options.flags;
  key.maximum_iterations = options.max_scc_iterations;
  key.charge_tolerance = options.charge_tolerance;
  key.energy_tolerance = options.energy_tolerance;
  key.electronic_temperature = options.electronic_temperature;
  key.scc_mixer = public_scc_mixer(options);
  key.scc_mixer_history = public_scc_mixer_history(options);
  key.scc_mixer_damping = public_scc_mixer_damping(options);
  key.determinism = public_determinism(options);
  key.periodic_enabled = snapshot.periodic_enabled;
  key.native_lattice_enabled = snapshot.native_lattice_enabled;
  key.cell_matrices = snapshot.cell_matrices;
  key.periodic_axes = snapshot.periodic_axes;

  std::int64_t coordinate_elements = 0;
  std::int64_t point_coordinate_elements = 0;
  if (!checked_elements(snapshot.total_atoms, 3, coordinate_elements) ||
      !checked_elements(snapshot.total_point_charges, 3, point_coordinate_elements) ||
      snapshot.total_charge_response_elements < 0) {
    error = "CUDA topology-only seed extent overflows int64_t";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  }
  try {
    positions.assign(static_cast<std::size_t>(coordinate_elements), 0.0);
    for (std::int64_t system = 0; system < snapshot.batch_size; ++system) {
      const std::int64_t begin = snapshot.atom_offsets[static_cast<std::size_t>(system)];
      const std::int64_t end = snapshot.atom_offsets[static_cast<std::size_t>(system + 1)];
      const std::int64_t atom_count = end - begin;
      const bool periodic =
          snapshot.native_lattice_enabled &&
          snapshot.periodic_axes[static_cast<std::size_t>(system)] == XTBLOOM_PERIODIC_AXES_XYZ;
      for (std::int64_t atom = begin; atom < end; ++atom) {
        const std::int64_t local = atom - begin;
        if (!periodic) {
          positions[static_cast<std::size_t>(3 * atom)] = 8.0 * static_cast<double>(local);
          continue;
        }
        const double fraction =
            (static_cast<double>(local) + 1.0) / (static_cast<double>(atom_count) + 1.0);
        const std::size_t cell_offset = static_cast<std::size_t>(system) * 9u;
        positions[static_cast<std::size_t>(3 * atom)] =
            fraction * snapshot.cell_matrices[cell_offset + 0u];
        positions[static_cast<std::size_t>(3 * atom) + 1u] =
            fraction * snapshot.cell_matrices[cell_offset + 1u];
        positions[static_cast<std::size_t>(3 * atom) + 2u] =
            fraction * snapshot.cell_matrices[cell_offset + 2u];
      }
    }
    point_positions.assign(static_cast<std::size_t>(point_coordinate_elements), 0.0);
    point_values.assign(static_cast<std::size_t>(snapshot.total_point_charges), 0.0);
    point_gammas.assign(static_cast<std::size_t>(snapshot.total_point_charges), 1.0);
    periodic_shifts.assign(static_cast<std::size_t>(snapshot.total_atoms), 0.0);
    periodic_response.assign(static_cast<std::size_t>(snapshot.total_charge_response_elements),
                             0.0);
  } catch (const std::bad_alloc&) {
    error = "failed to allocate CUDA topology-only numerical seed";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  }
  return XTBLOOM_STATUS_SUCCESS;
}

bool topology_snapshot_matches(const Gfn2CudaTopologyHostSnapshot& snapshot,
                               const xtbloom_compute_options_t& options,
                               const TopologyKey& key) noexcept {
  return options.model == key.model && snapshot.atom_offsets == key.atom_offsets &&
         snapshot.atomic_numbers == key.atomic_numbers &&
         snapshot.molecular_charges == key.molecular_charges &&
         snapshot.unpaired_electrons == key.unpaired_electrons &&
         snapshot.spin_channels == key.spin_channels &&
         snapshot.point_charge_offsets == key.point_offsets &&
         snapshot.charge_response_offsets == key.response_offsets &&
         snapshot.periodic_enabled == key.periodic_enabled && options.flags == key.flags &&
         snapshot.native_lattice_enabled == key.native_lattice_enabled &&
         snapshot.cell_matrices == key.cell_matrices &&
         snapshot.periodic_axes == key.periodic_axes &&
         options.max_scc_iterations == key.maximum_iterations &&
         options.charge_tolerance == key.charge_tolerance &&
         options.energy_tolerance == key.energy_tolerance &&
         options.electronic_temperature == key.electronic_temperature &&
         public_scc_mixer(options) == key.scc_mixer &&
         public_scc_mixer_history(options) == key.scc_mixer_history &&
         public_scc_mixer_damping(options) == key.scc_mixer_damping &&
         public_determinism(options) == key.determinism;
}

HostPlanByteBreakdown HostPlans::retained_host_byte_breakdown() const noexcept {
  const std::size_t common_plan_vectors =
      vector_bytes(key.atom_offsets) + vector_bytes(key.atomic_numbers) +
      vector_bytes(key.molecular_charges) + vector_bytes(key.unpaired_electrons) +
      vector_bytes(key.spin_channels) + vector_bytes(key.point_offsets) +
      vector_bytes(key.response_offsets) + vector_bytes(key.cell_matrices) +
      vector_bytes(key.periodic_axes) + common::basis_plan_resident_bytes(basis) +
      vector_bytes(integrals.matrix_offsets) + vector_bytes(coordination.atom_offsets) +
      vector_bytes(coordination.covalent_radius) + vector_bytes(repulsion.atom_offsets) +
      vector_bytes(repulsion.sqrt_alpha) + vector_bytes(repulsion.effective_charge) +
      vector_bytes(repulsion.light_element) + vector_bytes(h0.atom_offsets) +
      vector_bytes(h0.batch_shell_offsets) + vector_bytes(h0.batch_orbital_offsets) +
      vector_bytes(h0.matrix_offsets) + vector_bytes(h0.shell_pair_offsets) +
      vector_bytes(h0.atomic_radii) + vector_bytes(h0.shell_levels) +
      vector_bytes(h0.shell_coordination_scale) + vector_bytes(h0.shell_polynomial) +
      vector_bytes(h0.shell_pair_scale) + vector_bytes(integral_task_domains.forward_generic) +
      vector_bytes(integral_task_domains.forward_ss) +
      vector_bytes(integral_task_domains.h0_generic) + vector_bytes(integral_task_domains.h0_ss) +
      vector_bytes(integral_task_domains.force_generic) +
      vector_bytes(integral_task_domains.force_ss) +
      vector_bytes(integral_task_domains.accounting.primitive_signatures) +
      vector_bytes(es3.batch_shell_offsets) + vector_bytes(es3.shell_gamma3) +
      vector_bytes(external.atom_offsets) + vector_bytes(external.batch_shell_offsets) +
      vector_bytes(external.point_charge_offsets) + vector_bytes(external.shell_to_atom) +
      vector_bytes(external.shell_hardness) + vector_bytes(wavefunction_layout.atom_offsets) +
      vector_bytes(wavefunction_layout.batch_shell_offsets) +
      vector_bytes(wavefunction_layout.batch_orbital_offsets) +
      vector_bytes(wavefunction_layout.atomic_numbers) +
      vector_bytes(wavefunction_layout.molecular_charges) +
      vector_bytes(wavefunction_layout.unpaired_electrons) +
      vector_bytes(wavefunction_layout.spin_channels) +
      vector_bytes(wavefunction_layout.reference_atom_occupations) +
      vector_bytes(wavefunction_layout.reference_shell_occupations) +
      vector_bytes(wavefunction_layout.electron_counts) +
      vector_bytes(wavefunction_layout.alpha_electron_counts) +
      vector_bytes(wavefunction_layout.beta_electron_counts) +
      vector_bytes(wavefunction_layout.coefficients.system_offsets) +
      vector_bytes(wavefunction_layout.eigenvalues.system_offsets) +
      vector_bytes(wavefunction_layout.occupations.system_offsets) +
      vector_bytes(wavefunction_layout.density.system_offsets) +
      vector_bytes(wavefunction_layout.qsh.system_offsets) +
      vector_bytes(wavefunction_layout.qat.system_offsets) +
      vector_bytes(wavefunction_layout.dipole.system_offsets) +
      vector_bytes(wavefunction_layout.quadrupole.system_offsets) +
      vector_bytes(wavefunction_layout.energy_weighted_density.system_offsets);
  const std::size_t gfn1_plan_vectors =
      vector_bytes(gfn1_h0.atom_offsets) + vector_bytes(gfn1_h0.batch_shell_offsets) +
      vector_bytes(gfn1_h0.batch_orbital_offsets) + vector_bytes(gfn1_h0.matrix_offsets) +
      vector_bytes(gfn1_h0.shell_pair_offsets) + vector_bytes(gfn1_h0.atomic_radii) +
      vector_bytes(gfn1_h0.shell_levels) + vector_bytes(gfn1_h0.shell_coordination_scale) +
      vector_bytes(gfn1_h0.shell_polynomial) + vector_bytes(gfn1_h0.shell_pair_scale) +
      vector_bytes(gfn1_wavefunction_layout.atom_offsets) +
      vector_bytes(gfn1_wavefunction_layout.batch_shell_offsets) +
      vector_bytes(gfn1_wavefunction_layout.batch_orbital_offsets) +
      vector_bytes(gfn1_wavefunction_layout.atomic_numbers) +
      vector_bytes(gfn1_wavefunction_layout.molecular_charges) +
      vector_bytes(gfn1_wavefunction_layout.unpaired_electrons) +
      vector_bytes(gfn1_wavefunction_layout.spin_channels) +
      vector_bytes(gfn1_wavefunction_layout.reference_atom_occupations) +
      vector_bytes(gfn1_wavefunction_layout.reference_shell_occupations) +
      vector_bytes(gfn1_wavefunction_layout.electron_counts) +
      vector_bytes(gfn1_wavefunction_layout.alpha_electron_counts) +
      vector_bytes(gfn1_wavefunction_layout.beta_electron_counts) +
      vector_bytes(gfn1_wavefunction_layout.coefficients.system_offsets) +
      vector_bytes(gfn1_wavefunction_layout.eigenvalues.system_offsets) +
      vector_bytes(gfn1_wavefunction_layout.occupations.system_offsets) +
      vector_bytes(gfn1_wavefunction_layout.density.system_offsets) +
      vector_bytes(gfn1_wavefunction_layout.qsh.system_offsets) +
      vector_bytes(gfn1_wavefunction_layout.qat.system_offsets) +
      vector_bytes(gfn1_wavefunction_layout.energy_weighted_density.system_offsets) +
      vector_bytes(gfn1_es3.atom_offsets) + vector_bytes(gfn1_es3.atom_gamma3) +
      vector_bytes(gfn1_spin_layout.system_offsets) + vector_bytes(gfn1_spin_layout.spin_channels) +
      vector_bytes(gfn1_spin.atom_offsets) + vector_bytes(gfn1_spin.batch_shell_offsets) +
      vector_bytes(gfn1_spin.atom_shell_offsets) +
      vector_bytes(gfn1_spin.shell_population_offsets) + vector_bytes(gfn1_spin.spin_channels) +
      vector_bytes(gfn1_spin.coupling_offsets) + vector_bytes(gfn1_spin.coupling_matrices) +
      vector_bytes(gfn1_external.atom_offsets) + vector_bytes(gfn1_external.batch_shell_offsets) +
      vector_bytes(gfn1_external.atom_shell_offsets) +
      vector_bytes(gfn1_external.point_charge_offsets) + vector_bytes(gfn1_external.atom_to_batch) +
      vector_bytes(gfn1_external.point_to_batch) + vector_bytes(gfn1_external.shell_to_atom) +
      vector_bytes(gfn1_external.shell_hardness) + vector_bytes(gfn1_repulsion.atom_offsets) +
      vector_bytes(gfn1_repulsion.sqrt_alpha) + vector_bytes(gfn1_repulsion.effective_charge);
  const std::size_t common_model_plan_storage =
      es2.resident_bytes() + aes2.resident_bytes() + mulliken.resident_bytes() +
      eigensolver.resident_bytes() + mixer.resident_bytes() + d4.resident_bytes() +
      periodic.resident_bytes() + driver.resident_bytes();
  const std::size_t gfn1_model_plan_storage =
      gfn1_mulliken.resident_bytes() + gfn1_mixer.resident_bytes() + gfn1_driver.resident_bytes() +
      gfn1_d3.resident_bytes() + gfn1_halogen.resident_bytes();
  const std::size_t numerical_vectors =
      vector_bytes(positions) + vector_bytes(point_positions) + vector_bytes(point_values) +
      vector_bytes(point_gammas) + vector_bytes(periodic_shifts) + vector_bytes(periodic_response) +
      vector_bytes(coordination_numbers) + vector_bytes(overlap) + vector_bytes(dipole_integrals) +
      vector_bytes(quadrupole_integrals) + vector_bytes(core_hamiltonian) +
      vector_bytes(geometry_pair_data) + vector_bytes(geometry_generations) +
      vector_bytes(es2_matrix) + vector_bytes(aes2_pairs) + vector_bytes(d4_elements) +
      vector_bytes(d4_references) + vector_bytes(d4_coordination) +
      vector_bytes(explicit_point_shell_potential);
  const std::size_t gfn1_expanded_parameter_vectors =
      vector_bytes(gfn1_d3_reference_counts) + vector_bytes(gfn1_d3_reference_cn) +
      vector_bytes(gfn1_halogen_scaled_radii) + vector_bytes(gfn1_halogen_bond_strength) +
      vector_bytes(gfn1_halogen_donor) + vector_bytes(gfn1_halogen_acceptor);
  return {common_plan_vectors,
          gfn1_plan_vectors,
          common_model_plan_storage,
          gfn1_model_plan_storage,
          numerical_vectors,
          gfn1_expanded_parameter_vectors,
          wavefunction_storage.bytes(),
          gfn1_wavefunction_storage.bytes()};
}

void HostPlans::release_transient_setup_buffers() noexcept {
  std::vector<double>{}.swap(coordination_numbers);
  std::vector<double>{}.swap(overlap);
  std::vector<double>{}.swap(dipole_integrals);
  std::vector<double>{}.swap(quadrupole_integrals);
  std::vector<double>{}.swap(core_hamiltonian);
  std::vector<double>{}.swap(geometry_pair_data);
  std::vector<std::uint64_t>{}.swap(geometry_generations);
  std::vector<double>{}.swap(es2_matrix);
  std::vector<double>{}.swap(aes2_pairs);
  std::vector<Gfn2D4DeviceElementData>{}.swap(d4_elements);
  std::vector<Gfn2D4DeviceReferenceData>{}.swap(d4_references);
  std::vector<double>{}.swap(d4_coordination);
  std::vector<double>{}.swap(explicit_point_shell_potential);
}

xtbloom_status_t HostPlans::build(TopologyKey&& new_key, std::vector<double>&& new_positions,
                                  std::vector<double>&& new_point_positions,
                                  std::vector<double>&& new_point_values,
                                  std::vector<double>&& new_point_gammas,
                                  std::vector<double>&& new_periodic_shifts,
                                  std::vector<double>&& new_periodic_response, std::uint64_t token,
                                  std::string& error) {
  if (new_key.model == XTBLOOM_MODEL_GFN1_XTB) {
    return build_gfn1(std::move(new_key), std::move(new_positions), std::move(new_point_positions),
                      std::move(new_point_values), std::move(new_point_gammas),
                      std::move(new_periodic_shifts), std::move(new_periodic_response), token,
                      error);
  }
  return build_gfn2(std::move(new_key), std::move(new_positions), std::move(new_point_positions),
                    std::move(new_point_values), std::move(new_point_gammas),
                    std::move(new_periodic_shifts), std::move(new_periodic_response), token, error);
}

xtbloom_status_t HostPlans::build_gfn2(TopologyKey&& new_key, std::vector<double>&& new_positions,
                                       std::vector<double>&& new_point_positions,
                                       std::vector<double>&& new_point_values,
                                       std::vector<double>&& new_point_gammas,
                                       std::vector<double>&& new_periodic_shifts,
                                       std::vector<double>&& new_periodic_response,
                                       std::uint64_t token, std::string& error) {
  key = std::move(new_key);
  positions = std::move(new_positions);
  point_positions = std::move(new_point_positions);
  point_values = std::move(new_point_values);
  point_gammas = std::move(new_point_gammas);
  periodic_shifts = std::move(new_periodic_shifts);
  periodic_response = std::move(new_periodic_response);
  fingerprint = key.fingerprint();
  plan_token = token;
  gfn1_enabled = false;

  const std::int64_t batch = static_cast<std::int64_t>(key.molecular_charges.size());
  const std::int64_t atoms = static_cast<std::int64_t>(key.atomic_numbers.size());
  const std::int64_t points = static_cast<std::int64_t>(point_values.size());
  xtbloom_status_t status = make_basis_plan(batch, atoms, key.atom_offsets.data(),
                                            key.atomic_numbers.data(), basis, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_integral_plan(basis, integrals, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_coordination_plan(batch, atoms, key.atom_offsets.data(), key.atomic_numbers.data(),
                                  coordination, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_repulsion_plan(batch, atoms, key.atom_offsets.data(), key.atomic_numbers.data(),
                               repulsion, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_h0_plan(basis, integrals, key.atomic_numbers.data(), h0, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status =
      make_gfn2_integral_task_domains(basis, h0.shell_pair_offsets, integral_task_domains, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = configured_integral_task_schedule(integral_task_domains.accounting,
                                             compact_integral_tasks, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_wavefunction_layout(basis, key.atomic_numbers.data(), key.molecular_charges.data(),
                                    key.unpaired_electrons.data(), key.spin_channels.data(),
                                    wavefunction_layout, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_es2_plan(basis, key.atomic_numbers.data(), es2, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_es3_plan(basis, key.atomic_numbers.data(), es3, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_aes2_plan(basis, key.atomic_numbers.data(), aes2, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_mulliken_plan(basis, integrals, wavefunction_layout, mulliken, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_eigensolver_plan(wavefunction_layout, eigensolver, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_scc_mixer_plan(wavefunction_layout, key.scc_mixer_history, key.scc_mixer_damping,
                               key.charge_tolerance, key.charge_tolerance, mixer, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  d4_enabled = key.native_lattice_enabled;
  for (std::int64_t system = 0; system < batch; ++system) {
    d4_enabled = d4_enabled || key.atom_offsets[static_cast<std::size_t>(system + 1)] -
                                       key.atom_offsets[static_cast<std::size_t>(system)] >
                                   1;
  }
  if (d4_enabled) {
    status =
        make_d4_plan(batch, atoms, key.atom_offsets.data(), key.atomic_numbers.data(), d4, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  status = make_external_point_charge_plan(basis, key.atomic_numbers.data(), points,
                                           points == 0 ? nullptr : key.point_offsets.data(),
                                           external, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  periodic_enabled = key.periodic_enabled;
  if (periodic_enabled) {
    status = make_periodic_embedding_plan(batch, atoms, key.atom_offsets.data(), periodic, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  if (key.native_lattice_enabled) {
    status = make_periodic_short_range_plan(batch, atoms, key.atom_offsets.data(),
                                            key.cell_matrices.data(), native_periodic, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status =
        make_periodic_integral_plan(basis, integrals, native_periodic, native_integrals, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  status = make_scc_driver_plan(wavefunction_layout, mulliken, es2, es3, aes2, eigensolver, mixer,
                                d4_enabled ? &d4 : nullptr, periodic_enabled ? &periodic : nullptr,
                                key.native_lattice_enabled ? &native_periodic : nullptr,
                                static_cast<std::uint64_t>(key.maximum_iterations),
                                key.electronic_temperature, key.energy_tolerance, driver, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  const std::size_t atom_count = static_cast<std::size_t>(atoms);
  const std::size_t shells = static_cast<std::size_t>(basis.total_shells);
  const std::size_t matrices = static_cast<std::size_t>(integrals.total_matrix_elements);
  const std::size_t integral_doubles =
      (integrals.workspace_size_bytes + sizeof(double) - 1u) / sizeof(double);
  coordination_numbers.resize(atom_count);
  overlap.resize(matrices);
  dipole_integrals.resize(3u * matrices);
  quadrupole_integrals.resize(6u * matrices);
  core_hamiltonian.resize(matrices);
  {
    std::vector<double> integral_workspace(std::max<std::size_t>(integral_doubles, 1u));
    status = evaluate_coordination_cpu(coordination, positions.data(), coordination_numbers.data(),
                                       error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = evaluate_overlap_cpu(basis, integrals, positions.data(), overlap.data(),
                                  integral_workspace.data(),
                                  integral_workspace.size() * sizeof(double), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = evaluate_multipole_cpu(basis, integrals, positions.data(), dipole_integrals.data(),
                                    quadrupole_integrals.data(), integral_workspace.data(),
                                    integral_workspace.size() * sizeof(double), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  status = evaluate_h0_cpu(basis, integrals, h0, positions.data(), coordination_numbers.data(),
                           overlap.data(), core_hamiltonian.data(), error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  geometry_pair_data.assign(static_cast<std::size_t>(aes2.total_pairs()) *
                                static_cast<std::size_t>(kGfn2GeometryPairDataElements),
                            0.0);
  geometry_generations.assign(static_cast<std::size_t>(batch), geometry_generation);

  es2_matrix.resize(static_cast<std::size_t>(es2.total_matrix_elements()));
  {
    std::vector<double> es2_matrix_scratch(es2_matrix.size());
    std::vector<double> es2_shell_scratch(shells);
    std::vector<double> es2_batch_scratch(static_cast<std::size_t>(batch));
    std::vector<double> es2_gradient_scratch(3u * atom_count);
    ES2Workspace es2_workspace{es2_matrix_scratch.data(),   es2.total_matrix_elements(),
                               es2_shell_scratch.data(),    es2.total_shells(),
                               es2_batch_scratch.data(),    batch,
                               es2_gradient_scratch.data(), atoms * 3};
    ES2GeometryCache es2_cache{};
    status =
        update_es2_geometry_cache_cpu(es2, positions.data(), geometry_generation, es2_matrix.data(),
                                      es2_matrix.size(), es2_workspace, es2_cache, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }

  aes2_pairs.resize(static_cast<std::size_t>(aes2.pair_data_elements()));
  {
    std::vector<double> aes2_pair_scratch(aes2_pairs.size());
    std::vector<double> aes2_potential_scratch(
        static_cast<std::size_t>(aes2.potential_scratch_elements()));
    std::vector<double> aes2_batch_scratch(static_cast<std::size_t>(batch));
    std::vector<double> aes2_gradient_scratch(3u * atom_count);
    std::vector<double> aes2_coordination_scratch(atom_count);
    AES2Workspace aes2_workspace{
        aes2_pair_scratch.data(),         aes2.pair_data_elements(),
        aes2_potential_scratch.data(),    aes2.potential_scratch_elements(),
        aes2_batch_scratch.data(),        batch,
        aes2_gradient_scratch.data(),     atoms * 3,
        aes2_coordination_scratch.data(), atoms};
    AES2GeometryCache aes2_cache{};
    status = update_aes2_geometry_cache_cpu(aes2, positions.data(), coordination_numbers.data(),
                                            geometry_generation, aes2_pairs.data(),
                                            aes2_pairs.size(), aes2_workspace, aes2_cache, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }

  if (d4_enabled) {
    d4_coordination.assign(atom_count, 0.0);
    d4_elements.clear();
    d4_elements.reserve(parameters::d4::kElements.size());
    for (const auto& element : parameters::d4::kElements) {
      d4_elements.push_back({element.reference_offset, element.reference_count,
                             element.covalent_radius, element.electronegativity,
                             element.effective_charge, element.hardness, element.r4r2});
    }
    d4_references.clear();
    d4_references.reserve(parameters::d4::kReferences.size());
    for (const auto& reference : parameters::d4::kReferences) {
      d4_references.push_back(
          {reference.coordination_number, reference.charge, reference.gaussian_count});
    }
  }

  explicit_point_shell_potential.resize(shells);
  status = evaluate_external_point_charge_potential_cpu(
      external, positions.data(), point_positions.empty() ? nullptr : point_positions.data(),
      point_values.empty() ? nullptr : point_values.data(),
      point_gammas.empty() ? nullptr : point_gammas.data(), explicit_point_shell_potential.data(),
      error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  if (wavefunction_storage.allocate(wavefunction_layout.workspace_size_bytes) != cudaSuccess) {
    error = "failed to allocate pinned host wavefunction initialization storage";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  }
  status = bind_wavefunction_view(wavefunction_layout, wavefunction_storage.get(),
                                  wavefunction_storage.bytes(), wavefunction, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = initialize_sad_multipole_state(wavefunction_layout, wavefunction, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t HostPlans::build_gfn1(TopologyKey&& new_key, std::vector<double>&& new_positions,
                                       std::vector<double>&& new_point_positions,
                                       std::vector<double>&& new_point_values,
                                       std::vector<double>&& new_point_gammas,
                                       std::vector<double>&& new_periodic_shifts,
                                       std::vector<double>&& new_periodic_response,
                                       std::uint64_t token, std::string& error) {
  key = std::move(new_key);
  positions = std::move(new_positions);
  point_positions = std::move(new_point_positions);
  point_values = std::move(new_point_values);
  point_gammas = std::move(new_point_gammas);
  periodic_shifts = std::move(new_periodic_shifts);
  periodic_response = std::move(new_periodic_response);
  fingerprint = key.fingerprint();
  plan_token = token;
  gfn1_enabled = true;
  d4_enabled = false;

  const std::int64_t batch = static_cast<std::int64_t>(key.molecular_charges.size());
  const std::int64_t atoms = static_cast<std::int64_t>(key.atomic_numbers.size());
  const std::int64_t points = static_cast<std::int64_t>(point_values.size());

  xtbloom_status_t status = gfn1::make_basis_plan(batch, atoms, key.atom_offsets.data(),
                                                  key.atomic_numbers.data(), basis, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = gfn1::make_integral_plan(basis, integrals, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  gfn1::CoordinationPlan gfn1_coordination;
  status = gfn1::make_coordination_plan(batch, atoms, key.atom_offsets.data(),
                                        key.atomic_numbers.data(), gfn1_coordination, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  coordination.batch_size = gfn1_coordination.batch_size;
  coordination.total_atoms = gfn1_coordination.total_atoms;
  coordination.atom_offsets = gfn1_coordination.atom_offsets;
  coordination.covalent_radius = gfn1_coordination.covalent_radius;

  status = gfn1::make_repulsion_plan(batch, atoms, key.atom_offsets.data(),
                                     key.atomic_numbers.data(), gfn1_repulsion, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  repulsion = {};
  repulsion.batch_size = gfn1_repulsion.batch_size;
  repulsion.total_atoms = gfn1_repulsion.total_atoms;
  repulsion.atom_offsets = gfn1_repulsion.atom_offsets;
  repulsion.sqrt_alpha = gfn1_repulsion.sqrt_alpha;
  repulsion.effective_charge = gfn1_repulsion.effective_charge;
  repulsion.light_element.assign(static_cast<std::size_t>(atoms), 0u);

  status = gfn1::make_h0_plan(basis, integrals, key.atomic_numbers.data(), gfn1_h0, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  h0 = {};
  h0.batch_size = gfn1_h0.batch_size;
  h0.total_atoms = gfn1_h0.total_atoms;
  h0.total_shells = gfn1_h0.total_shells;
  h0.total_orbitals = gfn1_h0.total_orbitals;
  h0.total_matrix_elements = gfn1_h0.total_matrix_elements;
  h0.atom_offsets = gfn1_h0.atom_offsets;
  h0.batch_shell_offsets = gfn1_h0.batch_shell_offsets;
  h0.batch_orbital_offsets = gfn1_h0.batch_orbital_offsets;
  h0.matrix_offsets = gfn1_h0.matrix_offsets;
  h0.shell_pair_offsets = gfn1_h0.shell_pair_offsets;
  h0.atomic_radii = gfn1_h0.atomic_radii;
  h0.shell_levels = gfn1_h0.shell_levels;
  h0.shell_coordination_scale = gfn1_h0.shell_coordination_scale;
  h0.shell_polynomial = gfn1_h0.shell_polynomial;
  h0.shell_pair_scale = gfn1_h0.shell_pair_scale;
  status =
      make_gfn2_integral_task_domains(basis, h0.shell_pair_offsets, integral_task_domains, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = configured_integral_task_schedule(integral_task_domains.accounting,
                                             compact_integral_tasks, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  status = gfn1::make_wavefunction_layout(
      basis, key.atomic_numbers.data(), key.molecular_charges.data(), key.unpaired_electrons.data(),
      key.spin_channels.data(), gfn1_wavefunction_layout, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = gfn1::make_es2_plan(basis, key.atomic_numbers.data(), es2, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = gfn1::make_es3_plan(basis, key.atomic_numbers.data(), gfn1_es3, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  es3 = {};
  es3.batch_size = batch;
  es3.total_shells = basis.total_shells;
  es3.batch_shell_offsets = basis.batch_shell_offsets;
  es3.shell_gamma3.resize(static_cast<std::size_t>(basis.total_shells));
  for (std::int64_t shell = 0; shell < basis.total_shells; ++shell) {
    const std::int64_t atom = basis.shell_to_atom[static_cast<std::size_t>(shell)];
    es3.shell_gamma3[static_cast<std::size_t>(shell)] =
        gfn1_es3.atom_gamma3[static_cast<std::size_t>(atom)];
  }
  aes2 = {};

  status =
      gfn1::make_spin_population_layout(basis, key.spin_channels.data(), gfn1_spin_layout, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = gfn1::make_spin_polarization_plan(basis, key.atomic_numbers.data(), gfn1_spin_layout,
                                             gfn1_spin, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status =
      gfn1::make_mulliken_plan(basis, integrals, gfn1_wavefunction_layout, gfn1_mulliken, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = gfn2::make_eigensolver_plan(
      gfn1::make_eigensolver_wavefunction_layout(gfn1_wavefunction_layout), eigensolver, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = gfn1::make_scc_mixer_plan(gfn1_wavefunction_layout, key.scc_mixer_history,
                                     key.scc_mixer_damping, key.charge_tolerance,
                                     key.charge_tolerance, gfn1_mixer, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = gfn1::make_d3_plan(batch, atoms, key.atom_offsets.data(), key.atomic_numbers.data(),
                              gfn1_d3, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = gfn1::make_halogen_plan(batch, atoms, key.atom_offsets.data(), key.atomic_numbers.data(),
                                   gfn1_halogen, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  gfn1_d3_reference_counts.assign(static_cast<std::size_t>(atoms), 0u);
  gfn1_d3_reference_cn.assign(static_cast<std::size_t>(atoms) * kGfn1D3MaximumReferences, 0.0);
  gfn1_halogen_scaled_radii.resize(static_cast<std::size_t>(atoms));
  gfn1_halogen_bond_strength.resize(static_cast<std::size_t>(atoms));
  gfn1_halogen_donor.resize(static_cast<std::size_t>(atoms));
  gfn1_halogen_acceptor.resize(static_cast<std::size_t>(atoms));
  for (std::int64_t atom = 0; atom < atoms; ++atom) {
    const std::uint32_t z =
        static_cast<std::uint32_t>(key.atomic_numbers[static_cast<std::size_t>(atom)]);
    const auto& d3_element = parameters::gfn1_d3::kElements[z - 1u];
    gfn1_d3_reference_counts[static_cast<std::size_t>(atom)] = d3_element.reference_count;
    const std::size_t ref_offset = static_cast<std::size_t>(atom) * kGfn1D3MaximumReferences;
    for (std::uint32_t ref = 0; ref < d3_element.reference_count; ++ref) {
      gfn1_d3_reference_cn[ref_offset + ref] = parameters::gfn1_d3::reference_cn(z, ref);
    }
    const auto* element = parameters::gfn1::find_element(z);
    if (element == nullptr) {
      error = "GFN1 CUDA correction setup found an unsupported atomic number";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    gfn1_halogen_scaled_radii[static_cast<std::size_t>(atom)] =
        parameters::gfn1::kGlobal.halogen_radius_scale * element->atomic_radius_bohr;
    gfn1_halogen_bond_strength[static_cast<std::size_t>(atom)] = element->xbond;
    gfn1_halogen_donor[static_cast<std::size_t>(atom)] =
        static_cast<std::uint8_t>(z == 17u || z == 35u || z == 53u || z == 85u);
    gfn1_halogen_acceptor[static_cast<std::size_t>(atom)] =
        static_cast<std::uint8_t>(z == 7u || z == 8u || z == 15u || z == 16u);
  }

  status = gfn1::make_external_point_charge_plan(
      basis, es2, points, points == 0 ? nullptr : key.point_offsets.data(), gfn1_external, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  external = {};
  external.batch_size = gfn1_external.batch_size;
  external.total_atoms = gfn1_external.total_atoms;
  external.total_shells = gfn1_external.total_shells;
  external.total_point_charges = gfn1_external.total_point_charges;
  external.atom_offsets = gfn1_external.atom_offsets;
  external.batch_shell_offsets = gfn1_external.batch_shell_offsets;
  external.point_charge_offsets = gfn1_external.point_charge_offsets;
  external.shell_to_atom = gfn1_external.shell_to_atom;
  external.shell_hardness = gfn1_external.shell_hardness;

  periodic_enabled = key.periodic_enabled;
  if (periodic_enabled) {
    status = make_periodic_embedding_plan(batch, atoms, key.atom_offsets.data(), periodic, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }

  status = gfn1::make_scc_driver_plan(
      gfn1_wavefunction_layout, gfn1_mulliken, es2, gfn1_es3, gfn1_spin, eigensolver, gfn1_mixer,
      periodic_enabled ? &periodic : nullptr, static_cast<std::uint64_t>(key.maximum_iterations),
      key.electronic_temperature, key.energy_tolerance, gfn1_driver, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  driver = {};

  const std::size_t atom_count = static_cast<std::size_t>(atoms);
  const std::size_t shell_count = static_cast<std::size_t>(basis.total_shells);
  const std::size_t matrix_count = static_cast<std::size_t>(integrals.total_matrix_elements);
  const std::size_t integral_doubles =
      (integrals.workspace_size_bytes + sizeof(double) - 1u) / sizeof(double);
  coordination_numbers.resize(atom_count);
  overlap.resize(matrix_count);
  dipole_integrals.clear();
  quadrupole_integrals.clear();
  core_hamiltonian.resize(matrix_count);
  {
    std::vector<double> integral_workspace(std::max<std::size_t>(integral_doubles, 1u));
    status = gfn1::evaluate_coordination_cpu(gfn1_coordination, positions.data(),
                                             coordination_numbers.data(), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = gfn1::evaluate_overlap_cpu(basis, integrals, positions.data(), overlap.data(),
                                        integral_workspace.data(),
                                        integral_workspace.size() * sizeof(double), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  status = gfn1::evaluate_h0_cpu(basis, integrals, gfn1_h0, positions.data(),
                                 coordination_numbers.data(), overlap.data(),
                                 core_hamiltonian.data(), error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  geometry_pair_data.assign(static_cast<std::size_t>(gfn1_d3.total_pairs()) *
                                static_cast<std::size_t>(kGfn2GeometryPairDataElements),
                            0.0);
  geometry_generations.assign(static_cast<std::size_t>(batch), geometry_generation);

  es2_matrix.resize(static_cast<std::size_t>(es2.total_matrix_elements()));
  {
    std::vector<double> es2_matrix_scratch(es2_matrix.size());
    std::vector<double> es2_shell_scratch(shell_count);
    std::vector<double> es2_batch_scratch(static_cast<std::size_t>(batch));
    std::vector<double> es2_gradient_scratch(3u * atom_count);
    ES2Workspace es2_workspace{es2_matrix_scratch.data(),   es2.total_matrix_elements(),
                               es2_shell_scratch.data(),    es2.total_shells(),
                               es2_batch_scratch.data(),    batch,
                               es2_gradient_scratch.data(), atoms * 3};
    ES2GeometryCache es2_cache{};
    status = gfn1::update_es2_geometry_cache_cpu(es2, positions.data(), geometry_generation,
                                                 es2_matrix.data(), es2_matrix.size(),
                                                 es2_workspace, es2_cache, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }

  aes2_pairs.clear();
  d4_elements.clear();
  d4_references.clear();
  d4_coordination.clear();

  explicit_point_shell_potential.resize(shell_count);
  status = gfn1::evaluate_external_point_charge_potential_cpu(
      gfn1_external, positions.data(), point_positions.empty() ? nullptr : point_positions.data(),
      point_values.empty() ? nullptr : point_values.data(),
      point_gammas.empty() ? nullptr : point_gammas.data(), explicit_point_shell_potential.data(),
      error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  if (gfn1_wavefunction_storage.allocate(gfn1_wavefunction_layout.workspace_size_bytes) !=
      cudaSuccess) {
    error = "failed to allocate pinned host GFN1 wavefunction initialization storage";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  }
  status =
      gfn1::bind_wavefunction_view(gfn1_wavefunction_layout, gfn1_wavefunction_storage.get(),
                                   gfn1_wavefunction_storage.bytes(), gfn1_wavefunction, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = gfn1::initialize_sad_multipole_state(gfn1_wavefunction_layout, gfn1_wavefunction, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  return XTBLOOM_STATUS_SUCCESS;
}

Gfn2SccSetupInputSources HostPlans::input_sources() const noexcept {
  Gfn2SccSetupInputSources sources{};
  sources.basis = &basis;
  sources.integrals = &integrals;
  sources.h0_plan = &h0;
  sources.wavefunction = &wavefunction_layout;
  sources.es2 = &es2;
  sources.es3 = &es3;
  sources.aes2 = &aes2;
  sources.mulliken = &mulliken;
  sources.mixer = &mixer;
  sources.driver = &driver;
  sources.eigensolver_options.deterministic_debug =
      key.determinism == XTBLOOM_DETERMINISM_REPRODUCIBLE;
  sources.geometry_generation = geometry_generation;
  sources.atomic_numbers = setup_array(key.atomic_numbers);
  sources.positions = setup_array(positions);
  sources.covalent_radii = setup_array(coordination.covalent_radius);
  sources.h0 = setup_array(core_hamiltonian);
  sources.overlap = setup_array(overlap);
  sources.dipole_integrals = setup_array(dipole_integrals);
  sources.quadrupole_integrals = setup_array(quadrupole_integrals);
  sources.geometry_cache.pair_data = setup_array(geometry_pair_data);
  sources.geometry_cache.coordination_numbers = setup_array(coordination_numbers);
  sources.geometry_cache.system_generations = setup_array(geometry_generations);
  sources.es2_cache.coulomb_matrix = setup_array(es2_matrix);
  sources.aes2_cache.pair_data = setup_array(aes2_pairs);
  if (d4_enabled) {
    sources.d4.plan = &d4;
    sources.d4.elements = setup_array(d4_elements);
    sources.d4.references = setup_array(d4_references);
    sources.d4.reference_c6 = {parameters::d4::kReferenceC6.data(),
                               static_cast<std::int64_t>(parameters::d4::kReferenceC6.size())};
    sources.d4.coordination_numbers = setup_array(d4_coordination);
  }
  if (!point_values.empty()) {
    sources.point_charges.plan = &external;
    sources.point_charges.positions = setup_array(point_positions);
    sources.point_charges.charges = setup_array(point_values);
    sources.point_charges.hardnesses = setup_array(point_gammas);
    sources.point_charges.shell_potential_cache = setup_array(explicit_point_shell_potential);
  }
  if (periodic_enabled) {
    sources.periodic.plan = &periodic;
    sources.periodic.shifts = setup_array(periodic_shifts);
    sources.periodic.response_matrices = setup_array(periodic_response);
  }
  if (key.native_lattice_enabled) {
    sources.native_periodic.topology = &native_periodic;
    sources.native_periodic.integrals = &native_integrals;
    sources.native_periodic.ewald = driver.native_ewald_plan();
    sources.native_periodic.multipole = driver.native_multipole_plan();
  }
  return sources;
}

Gfn1SccSetupInputSources HostPlans::gfn1_input_sources() const noexcept {
  Gfn1SccSetupInputSources sources{};
  sources.basis = &basis;
  sources.integrals = &integrals;
  sources.h0_plan = &gfn1_h0;
  sources.wavefunction = &gfn1_wavefunction_layout;
  sources.es2 = &es2;
  sources.es3 = &gfn1_es3;
  sources.spin = &gfn1_spin;
  sources.mulliken = &gfn1_mulliken;
  sources.mixer = &gfn1_mixer;
  sources.driver = &gfn1_driver;
  sources.eigensolver_options.deterministic_debug =
      key.determinism == XTBLOOM_DETERMINISM_REPRODUCIBLE;
  sources.geometry_generation = geometry_generation;
  sources.atomic_numbers = setup_array(key.atomic_numbers);
  sources.positions = setup_array(positions);
  sources.covalent_radii = setup_array(coordination.covalent_radius);
  sources.h0 = setup_array(core_hamiltonian);
  sources.overlap = setup_array(overlap);
  sources.geometry_cache.pair_data = setup_array(geometry_pair_data);
  sources.geometry_cache.coordination_numbers = setup_array(coordination_numbers);
  sources.geometry_cache.system_generations = setup_array(geometry_generations);
  sources.es2_cache.coulomb_matrix = setup_array(es2_matrix);
  if (!point_values.empty()) {
    sources.point_charges.plan = &gfn1_external;
    sources.point_charges.positions = setup_array(point_positions);
    sources.point_charges.charges = setup_array(point_values);
    sources.point_charges.hardnesses = setup_array(point_gammas);
    sources.point_charges.shell_potential_cache = setup_array(explicit_point_shell_potential);
  }
  if (periodic_enabled) {
    sources.periodic.plan = &periodic;
    sources.periodic.shifts = setup_array(periodic_shifts);
    sources.periodic.response_matrices = setup_array(periodic_response);
  }
  return sources;
}

Gfn2SccIterationHostInitialization HostPlans::initialization() const noexcept {
  Gfn2SccIterationHostInitialization host{};
  host.mode = Gfn2SccIterationInitializationMode::kFresh;
  host.plan_token = plan_token;
  host.initialization_generation = kInitialStateGeneration;
  if (gfn1_enabled) {
    host.topology = {initialization_array(key.atom_offsets.data(),
                                          static_cast<std::int64_t>(key.atom_offsets.size())),
                     initialization_array(gfn1_wavefunction_layout.batch_shell_offsets.data(),
                                          static_cast<std::int64_t>(
                                              gfn1_wavefunction_layout.batch_shell_offsets.size())),
                     plan_token};
    host.wavefunction.plan_token = plan_token;
    host.wavefunction.population = {
        initialization_array(gfn1_wavefunction.qsh, gfn1_wavefunction_layout.qsh.element_count),
        initialization_array(gfn1_wavefunction.qat, gfn1_wavefunction_layout.qat.element_count),
        {},
        {},
        plan_token};
    return host;
  }
  host.topology = {initialization_array(key.atom_offsets.data(),
                                        static_cast<std::int64_t>(key.atom_offsets.size())),
                   initialization_array(
                       wavefunction_layout.batch_shell_offsets.data(),
                       static_cast<std::int64_t>(wavefunction_layout.batch_shell_offsets.size())),
                   plan_token};
  host.wavefunction.plan_token = plan_token;
  host.wavefunction.population = {
      initialization_array(wavefunction.qsh, wavefunction_layout.qsh.element_count),
      initialization_array(wavefunction.qat, wavefunction_layout.qat.element_count),
      initialization_array(wavefunction.dipole, wavefunction_layout.dipole.element_count),
      initialization_array(wavefunction.quadrupole, wavefunction_layout.quadrupole.element_count),
      plan_token};
  return host;
}

}  // namespace xtbloom::detail::cuda_exec
