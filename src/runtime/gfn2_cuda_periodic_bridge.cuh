#ifndef XTBLOOM_RUNTIME_GFN2_CUDA_PERIODIC_BRIDGE_CUH
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#define XTBLOOM_RUNTIME_GFN2_CUDA_PERIODIC_BRIDGE_CUH

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "model/gfn2/lattice.hpp"
#include "runtime/gfn2_cuda_memory_primitives.cuh"
#include "xtbloom/xtbloom.h"

namespace xtbloom::detail::cuda_exec {

inline bool native_lattice_active(const xtbloom_batch_t& batch) noexcept {
  return batch.struct_size >= XTBLOOM_BATCH_V4_SIZE &&
         (batch.cell_matrices.data != nullptr || batch.cell_matrices.size_bytes != 0u ||
          batch.periodic_axes.data != nullptr || batch.periodic_axes.size_bytes != 0u);
}

inline xtbloom_status_t validate_host_native_lattice_request(const xtbloom_batch_t& batch,
                                                             std::string& error,
                                                             bool allow_native_periodic = false,
                                                             bool strain_requested = false) {
  if (!native_lattice_active(batch)) {
    if (strain_requested) {
      error = "native-periodic strain derivatives require native XYZ periodic descriptors";
      return XTBLOOM_STATUS_NOT_IMPLEMENTED;
    }
    return XTBLOOM_STATUS_SUCCESS;
  }

  std::int64_t cell_elements = 0;
  std::size_t cell_bytes = 0u;
  std::size_t axes_bytes = 0u;
  if (batch.batch_size <= 0 || !checked_elements(batch.batch_size, 9, cell_elements) ||
      !checked_bytes(cell_elements, sizeof(double), cell_bytes) ||
      !checked_bytes(batch.batch_size, sizeof(std::int32_t), axes_bytes)) {
    error = "CUDA native-cell extent overflows the host address space";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (batch.cell_matrices.memory_space != XTBLOOM_MEMORY_HOST ||
      batch.periodic_axes.memory_space != XTBLOOM_MEMORY_HOST ||
      batch.cell_matrices.data == nullptr || batch.periodic_axes.data == nullptr ||
      batch.cell_matrices.size_bytes < cell_bytes || batch.periodic_axes.size_bytes < axes_bytes) {
    error = "CUDA native-cell semantic validation requires complete HOST staging buffers";
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }

  bool periodic = false;
  bool all_xyz = true;
  const auto* const axes_ptr = static_cast<const std::int32_t*>(batch.periodic_axes.data);
  const auto* const cells_ptr = static_cast<const std::array<double, 9>*>(batch.cell_matrices.data);
  for (std::int64_t system = 0; system < batch.batch_size; ++system) {
    std::int32_t mask = 0;
    std::array<double, 9> cell{};
    std::memcpy(&mask, axes_ptr + static_cast<std::size_t>(system), sizeof(mask));
    std::memcpy(cell.data(), cells_ptr + static_cast<std::size_t>(system), sizeof(cell));

    if (mask == XTBLOOM_PERIODIC_AXES_NONE) {
      all_xyz = false;
      if (!std::all_of(cell.begin(), cell.end(), [](double value) { return value == 0.0; })) {
        error = "a nonperiodic batch item must use an all-zero cell matrix";
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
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
    if (!gfn2::valid_lattice_cell_3d(cell.data())) {
      error = "a periodic cell must be finite, right-handed, and nonsingular";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    periodic = true;
  }
  if (periodic) {
    if (batch.total_point_charges != 0) {
      error = "native periodic PBC cannot be combined with explicit point charges";
      return XTBLOOM_STATUS_NOT_SUPPORTED;
    }
    if (batch.atomic_potential_shifts.data != nullptr ||
        batch.atomic_potential_shifts.size_bytes != 0u) {
      error = "native periodic PBC cannot be combined with atomic_potential_shifts";
      return XTBLOOM_STATUS_NOT_SUPPORTED;
    }
    if (batch.total_charge_response_elements != 0 ||
        batch.charge_response_offsets.data != nullptr ||
        batch.charge_response_offsets.size_bytes != 0u ||
        batch.charge_response_matrix.data != nullptr ||
        batch.charge_response_matrix.size_bytes != 0u) {
      error = "native periodic PBC cannot be combined with charge_response_matrix or b+Aq";
      return XTBLOOM_STATUS_NOT_SUPPORTED;
    }
    if (batch.struct_size >= XTBLOOM_BATCH_V3_SIZE && batch.total_interactions != 0) {
      error = "native periodic PBC cannot be combined with interaction attachments";
      return XTBLOOM_STATUS_NOT_SUPPORTED;
    }
    if (!allow_native_periodic) {
      error =
          "native lattice/PBC descriptors are valid but native periodic execution is not "
          "implemented yet";
      return XTBLOOM_STATUS_NOT_IMPLEMENTED;
    }
  }
  if (strain_requested && !all_xyz) {
    error = periodic ? "native-periodic strain derivatives require every batch item to use "
                       "native XYZ periodicity"
                     : "native-periodic strain derivatives require native XYZ periodic "
                       "descriptors";
    return periodic ? XTBLOOM_STATUS_NOT_SUPPORTED : XTBLOOM_STATUS_NOT_IMPLEMENTED;
  }
  error.clear();
  return XTBLOOM_STATUS_SUCCESS;
}

template <typename T>
xtbloom_status_t copy_host_buffer(const char* name, const xtbloom_const_buffer_t& buffer,
                                  std::int64_t elements, std::vector<T>& output, std::string& error,
                                  bool allow_absent = false) {
  std::size_t required = 0u;
  if (!checked_bytes(elements, sizeof(T), required)) {
    error = std::string(name) + " extent overflows size_t";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (elements == 0 && buffer.data == nullptr && allow_absent) {
    output.clear();
    return XTBLOOM_STATUS_SUCCESS;
  }
  if (buffer.memory_space != XTBLOOM_MEMORY_HOST || buffer.reserved != 0u ||
      (required != 0u && buffer.data == nullptr) || buffer.size_bytes < required) {
    error = std::string(name) + " is not a sufficiently large host buffer";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  output.resize(static_cast<std::size_t>(elements));
  if (required != 0u) {
    std::memcpy(output.data(), buffer.data, required);
  }
  return XTBLOOM_STATUS_SUCCESS;
}

template <typename T>
xtbloom_status_t copy_cuda_or_host_buffer(const char* name, const xtbloom_const_buffer_t& buffer,
                                          std::int64_t elements, cudaStream_t stream,
                                          std::vector<T>& output, std::string& error,
                                          bool allow_absent = false) {
  std::size_t required = 0u;
  if (!checked_bytes(elements, sizeof(T), required)) {
    error = std::string(name) + " extent overflows size_t";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (elements == 0 && buffer.data == nullptr && allow_absent) {
    output.clear();
    return XTBLOOM_STATUS_SUCCESS;
  }
  if (buffer.reserved != 0u || buffer.size_bytes < required ||
      (required != 0u && buffer.data == nullptr) ||
      (buffer.memory_space != XTBLOOM_MEMORY_HOST &&
       buffer.memory_space != XTBLOOM_MEMORY_CUDA_DEVICE)) {
    error = std::string(name) + " is not a sufficiently sized host or CUDA buffer";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  output.resize(static_cast<std::size_t>(elements));
  if (required == 0u) return XTBLOOM_STATUS_SUCCESS;
  if (buffer.memory_space == XTBLOOM_MEMORY_HOST) {
    std::memcpy(output.data(), buffer.data, required);
    return XTBLOOM_STATUS_SUCCESS;
  }
  const cudaError_t status =
      cudaMemcpy(output.data(), buffer.data, required, cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) {
    error = cuda_error_message(std::string("CUDA ") + name + " download", status);
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }
  (void)stream;
  return XTBLOOM_STATUS_SUCCESS;
}

template <typename T>
xtbloom_status_t copy_host_result_buffer(const char* name, const std::vector<T>& source,
                                         xtbloom_buffer_t& destination, cudaStream_t stream,
                                         std::string& error) {
  const std::size_t bytes = source.size() * sizeof(T);
  if (bytes == 0u) return XTBLOOM_STATUS_SUCCESS;
  if (destination.data == nullptr || destination.size_bytes < bytes || destination.reserved != 0u) {
    error = std::string(name) + " output is not a sufficiently sized buffer";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (destination.memory_space == XTBLOOM_MEMORY_HOST) {
    std::memcpy(destination.data, source.data(), bytes);
    return XTBLOOM_STATUS_SUCCESS;
  }
  if (destination.memory_space != XTBLOOM_MEMORY_CUDA_DEVICE) {
    error = std::string(name) + " output has an unknown memory space";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  const cudaError_t status =
      cudaMemcpyAsync(destination.data, source.data(), bytes, cudaMemcpyHostToDevice, stream);
  if (status != cudaSuccess) {
    error = cuda_error_message(std::string("CUDA ") + name + " upload", status);
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }
  return XTBLOOM_STATUS_SUCCESS;
}

template <typename T>
xtbloom_const_buffer_t host_const_buffer(const std::vector<T>& values) noexcept {
  return {values.empty() ? nullptr : values.data(), values.size() * sizeof(T), XTBLOOM_MEMORY_HOST,
          0u};
}

template <typename T>
xtbloom_buffer_t host_result_buffer(std::vector<T>& values) noexcept {
  return {values.empty() ? nullptr : values.data(), values.size() * sizeof(T), XTBLOOM_MEMORY_HOST,
          0u};
}

struct NativePeriodicHostBridgeStorage {
  std::vector<std::int64_t> atom_offsets;
  std::vector<std::int32_t> atomic_numbers;
  std::vector<double> positions;
  std::vector<double> molecular_charges;
  std::vector<std::int32_t> unpaired_electrons;
  std::vector<std::int32_t> spin_channels;
  std::vector<std::int64_t> point_offsets;
  std::vector<double> point_positions;
  std::vector<double> point_values;
  std::vector<double> point_gammas;
  std::vector<double> potential_shifts;
  std::vector<std::int64_t> response_offsets;
  std::vector<double> response_matrix;
  std::vector<std::uint8_t> interaction_descriptors;
  std::vector<std::uint8_t> interaction_payload;
  std::vector<double> cell_matrices;
  std::vector<std::int32_t> periodic_axes;

  std::vector<double> energies;
  std::vector<double> forces;
  std::vector<double> atomic_charges;
  std::vector<double> point_forces;
  std::vector<std::int32_t> iterations;
  std::vector<std::uint8_t> converged;
  std::vector<xtbloom_status_t> system_statuses;
  std::vector<double> dipole_moments;
  std::vector<double> strain_derivatives;

  xtbloom_batch_t batch{};
  xtbloom_batch_result_t result{};

  xtbloom_status_t stage_batch(const xtbloom_batch_t& source, cudaStream_t stream,
                               std::string& error) {
    std::int64_t coordinates = 0;
    std::int64_t point_coordinates = 0;
    std::int64_t descriptor_bytes = 0;
    if (!checked_elements(source.total_atoms, 3, coordinates) ||
        !checked_elements(source.total_point_charges, 3, point_coordinates) ||
        (source.struct_size >= XTBLOOM_BATCH_V3_SIZE && source.total_interactions < 0) ||
        (source.struct_size >= XTBLOOM_BATCH_V3_SIZE &&
         !checked_elements(source.total_interactions,
                           static_cast<std::int64_t>(sizeof(xtbloom_interaction_t)),
                           descriptor_bytes))) {
      error = "native periodic CUDA bridge input extent overflows int64_t";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }

    xtbloom_status_t status = copy_cuda_or_host_buffer(
        "atom_offsets", source.atom_offsets, source.batch_size + 1, stream, atom_offsets, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = copy_cuda_or_host_buffer("atomic_numbers", source.atomic_numbers, source.total_atoms,
                                      stream, atomic_numbers, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = copy_cuda_or_host_buffer("positions", source.positions, coordinates, stream, positions,
                                      error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = copy_cuda_or_host_buffer("molecular_charges", source.molecular_charges,
                                      source.batch_size, stream, molecular_charges, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = copy_cuda_or_host_buffer("unpaired_electrons", source.unpaired_electrons,
                                      source.batch_size, stream, unpaired_electrons, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    const bool spin_present =
        source.struct_size >= XTBLOOM_BATCH_V2_SIZE &&
        (source.spin_channels.data != nullptr || source.spin_channels.size_bytes != 0u);
    if (spin_present) {
      status = copy_cuda_or_host_buffer("spin_channels", source.spin_channels, source.batch_size,
                                        stream, spin_channels, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    } else {
      spin_channels.assign(static_cast<std::size_t>(source.batch_size), 1);
    }

    if (source.total_point_charges != 0 || source.point_charge_offsets.data != nullptr ||
        source.point_charge_offsets.size_bytes != 0u) {
      status = copy_cuda_or_host_buffer("point_charge_offsets", source.point_charge_offsets,
                                        source.batch_size + 1, stream, point_offsets, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    } else {
      point_offsets.assign(static_cast<std::size_t>(source.batch_size + 1), 0);
    }
    status = copy_cuda_or_host_buffer("point_charge_positions", source.point_charge_positions,
                                      point_coordinates, stream, point_positions, error, true);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status =
        copy_cuda_or_host_buffer("point_charge_values", source.point_charge_values,
                                 source.total_point_charges, stream, point_values, error, true);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status =
        copy_cuda_or_host_buffer("point_charge_gammas", source.point_charge_gammas,
                                 source.total_point_charges, stream, point_gammas, error, true);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;

    const bool shifts_present = source.atomic_potential_shifts.data != nullptr ||
                                source.atomic_potential_shifts.size_bytes != 0u;
    if (shifts_present) {
      status = copy_cuda_or_host_buffer("atomic_potential_shifts", source.atomic_potential_shifts,
                                        source.total_atoms, stream, potential_shifts, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    }
    const bool response_present = source.total_charge_response_elements != 0 ||
                                  source.charge_response_offsets.data != nullptr ||
                                  source.charge_response_offsets.size_bytes != 0u ||
                                  source.charge_response_matrix.data != nullptr ||
                                  source.charge_response_matrix.size_bytes != 0u;
    if (response_present) {
      status = copy_cuda_or_host_buffer("charge_response_offsets", source.charge_response_offsets,
                                        source.batch_size + 1, stream, response_offsets, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = copy_cuda_or_host_buffer("charge_response_matrix", source.charge_response_matrix,
                                        source.total_charge_response_elements, stream,
                                        response_matrix, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    }

    if (source.struct_size >= XTBLOOM_BATCH_V3_SIZE && source.total_interactions != 0) {
      status = copy_cuda_or_host_buffer("interaction_descriptors", source.interaction_descriptors,
                                        descriptor_bytes, stream, interaction_descriptors, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status =
          copy_cuda_or_host_buffer("interaction_payload", source.interaction_payload,
                                   static_cast<std::int64_t>(source.interaction_payload.size_bytes),
                                   stream, interaction_payload, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    }

    const bool lattice_present =
        source.struct_size >= XTBLOOM_BATCH_V4_SIZE &&
        (source.cell_matrices.data != nullptr || source.cell_matrices.size_bytes != 0u ||
         source.periodic_axes.data != nullptr || source.periodic_axes.size_bytes != 0u);
    if (lattice_present) {
      status = copy_cuda_or_host_buffer("cell_matrices", source.cell_matrices,
                                        source.batch_size * 9, stream, cell_matrices, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = copy_cuda_or_host_buffer("periodic_axes", source.periodic_axes, source.batch_size,
                                        stream, periodic_axes, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    }

    std::memcpy(&batch, &source, std::min<std::size_t>(source.struct_size, sizeof(batch)));
    batch.atom_offsets = host_const_buffer(atom_offsets);
    batch.atomic_numbers = host_const_buffer(atomic_numbers);
    batch.positions = host_const_buffer(positions);
    batch.molecular_charges = host_const_buffer(molecular_charges);
    batch.unpaired_electrons = host_const_buffer(unpaired_electrons);
    if (source.struct_size >= XTBLOOM_BATCH_V2_SIZE) {
      batch.spin_channels = host_const_buffer(spin_channels);
    }
    batch.point_charge_offsets = host_const_buffer(point_offsets);
    batch.point_charge_positions = host_const_buffer(point_positions);
    batch.point_charge_values = host_const_buffer(point_values);
    batch.point_charge_gammas = host_const_buffer(point_gammas);
    batch.atomic_potential_shifts = host_const_buffer(potential_shifts);
    batch.charge_response_offsets = host_const_buffer(response_offsets);
    batch.charge_response_matrix = host_const_buffer(response_matrix);
    if (source.struct_size >= XTBLOOM_BATCH_V3_SIZE) {
      batch.interaction_descriptors = host_const_buffer(interaction_descriptors);
      batch.interaction_payload = host_const_buffer(interaction_payload);
    }
    if (source.struct_size >= XTBLOOM_BATCH_V4_SIZE) {
      batch.cell_matrices = host_const_buffer(cell_matrices);
      batch.periodic_axes = host_const_buffer(periodic_axes);
    }
    return XTBLOOM_STATUS_SUCCESS;
  }

  void bind_result(const xtbloom_batch_result_t& source, const xtbloom_compute_options_t& options) {
    result = {};
    result.struct_size = source.struct_size;
    result.api_version = source.api_version;
    result.reserved = source.reserved;
    const std::size_t batch_size = static_cast<std::size_t>(batch.batch_size);
    const std::size_t atoms = static_cast<std::size_t>(batch.total_atoms);
    const std::size_t points = static_cast<std::size_t>(batch.total_point_charges);
    const auto has = [&](std::uint32_t flag) { return (options.flags & flag) != 0u; };
    if (has(XTBLOOM_COMPUTE_ENERGY)) energies.resize(batch_size);
    if (has(XTBLOOM_COMPUTE_FORCES)) forces.resize(atoms * 3u);
    if (has(XTBLOOM_COMPUTE_ATOMIC_CHARGES)) atomic_charges.resize(atoms);
    if (has(XTBLOOM_COMPUTE_POINT_CHARGE_FORCES)) point_forces.resize(points * 3u);
    iterations.resize(batch_size);
    converged.resize(batch_size);
    system_statuses.resize(batch_size);
    if (has(XTBLOOM_COMPUTE_DIPOLE_MOMENTS) && source.struct_size >= XTBLOOM_BATCH_RESULT_V2_SIZE) {
      dipole_moments.resize(batch_size * 3u);
    }
    if (has(XTBLOOM_COMPUTE_STRAIN_DERIVATIVES) &&
        source.struct_size >= XTBLOOM_BATCH_RESULT_V3_SIZE) {
      strain_derivatives.resize(batch_size * 9u);
    }
    result.energies = host_result_buffer(energies);
    result.forces = host_result_buffer(forces);
    result.atomic_charges = host_result_buffer(atomic_charges);
    result.point_charge_forces = host_result_buffer(point_forces);
    result.scc_iterations = host_result_buffer(iterations);
    result.scc_converged = host_result_buffer(converged);
    result.per_system_status = host_result_buffer(system_statuses);
    if (source.struct_size >= XTBLOOM_BATCH_RESULT_V2_SIZE) {
      result.dipole_moments = host_result_buffer(dipole_moments);
    }
    if (source.struct_size >= XTBLOOM_BATCH_RESULT_V3_SIZE) {
      result.strain_derivatives = host_result_buffer(strain_derivatives);
    }
  }

  xtbloom_status_t publish_result(xtbloom_batch_result_t& destination, cudaStream_t stream,
                                  std::string& error) {
    xtbloom_status_t status =
        copy_host_result_buffer("energies", energies, destination.energies, stream, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = copy_host_result_buffer("forces", forces, destination.forces, stream, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = copy_host_result_buffer("atomic_charges", atomic_charges, destination.atomic_charges,
                                     stream, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = copy_host_result_buffer("point_charge_forces", point_forces,
                                     destination.point_charge_forces, stream, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = copy_host_result_buffer("scc_iterations", iterations, destination.scc_iterations,
                                     stream, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = copy_host_result_buffer("scc_converged", converged, destination.scc_converged, stream,
                                     error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = copy_host_result_buffer("per_system_status", system_statuses,
                                     destination.per_system_status, stream, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    if (result.struct_size >= XTBLOOM_BATCH_RESULT_V2_SIZE) {
      status = copy_host_result_buffer("dipole_moments", dipole_moments, destination.dipole_moments,
                                       stream, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    }
    if (result.struct_size >= XTBLOOM_BATCH_RESULT_V3_SIZE) {
      status = copy_host_result_buffer("strain_derivatives", strain_derivatives,
                                       destination.strain_derivatives, stream, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    }
    return cudaStreamSynchronize(stream) == cudaSuccess ? XTBLOOM_STATUS_SUCCESS
                                                        : XTBLOOM_STATUS_INTERNAL_ERROR;
  }
};

}  // namespace xtbloom::detail::cuda_exec

#endif  // XTBLOOM_RUNTIME_GFN2_CUDA_PERIODIC_BRIDGE_CUH
