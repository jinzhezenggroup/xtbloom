// SPDX-License-Identifier: GPL-3.0-or-later
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#include "runtime/model_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#include "runtime/backend.hpp"
#include "runtime/gfn1_cpu_execution.hpp"
#include "runtime/gfn2_cpu_execution.hpp"
#include "runtime/request.hpp"
#include "runtime/validation.hpp"
#if defined(XTBLOOM_HAS_CUDA)
#include "runtime/gfn2_cuda_execution.hpp"
#endif

namespace xtbloom::detail {
namespace {

constexpr std::size_t kHostWorkspaceAlignment = 64u;
#if defined(XTBLOOM_HAS_CUDA)
constexpr std::size_t kDeviceWorkspaceAlignment = 256u;
#endif

template <typename T>
void copy_host_elements(const void* source, std::size_t count, std::vector<T>& destination) {
  destination.resize(count);
  if (count != 0u) {
    std::memcpy(destination.data(), source, count * sizeof(T));
  }
}

bool has_lattice_suffix_buffers(const xtbloom_batch_t& batch) noexcept {
  return batch.struct_size >= XTBLOOM_BATCH_V4_SIZE &&
         (batch.cell_matrices.data != nullptr || batch.cell_matrices.size_bytes != 0u ||
          batch.periodic_axes.data != nullptr || batch.periodic_axes.size_bytes != 0u);
}

bool is_all_none_molecular_lattice(const std::vector<std::int32_t>& axes,
                                   const std::vector<double>& cells) noexcept {
  const bool all_none = std::all_of(axes.begin(), axes.end(), [](std::int32_t mask) {
    return mask == XTBLOOM_PERIODIC_AXES_NONE;
  });
  const bool all_zero =
      std::all_of(cells.begin(), cells.end(), [](double entry) { return entry == 0.0; });
  return all_none && all_zero;
}

/*
 * Canonical CPU fixed-topology snapshot.
 *
 * Includes ABI-v4 native-lattice periodicity masks and direct-cell matrices so
 * CPU xtbloom_plan_compute enforces the exact same fixed-cell / periodicity
 * contract as CUDA plans instead of silently reallocating per-system plans.
 * An explicit all-NONE zero-cell V4 suffix is molecular and matches an absent
 * V1-V3 suffix, preserving short-structure equivalence.
 */
struct FixedTopology {
  std::int64_t batch_size = 0;
  std::int64_t total_atoms = 0;
  std::int64_t total_point_charges = 0;
  std::int64_t total_charge_response_elements = 0;
  std::vector<std::int64_t> atom_offsets;
  std::vector<std::int32_t> atomic_numbers;
  std::vector<double> molecular_charges;
  std::vector<std::int32_t> unpaired_electrons;
  std::vector<std::int32_t> spin_channels;
  std::vector<std::int64_t> point_charge_offsets;
  std::vector<std::int64_t> charge_response_offsets;
  std::vector<std::int32_t> periodic_axes;
  std::vector<double> cell_matrices;
  bool point_offsets_present = false;
  bool response_offsets_present = false;
  bool potential_shifts_present = false;
  bool response_matrix_present = false;
  bool native_periodic_present = false;

  [[nodiscard]] std::size_t retained_host_bytes() const noexcept {
    const auto vector_bytes = [](const auto& values) noexcept {
      return values.capacity() * sizeof(values[0]);
    };
    return vector_bytes(atom_offsets) + vector_bytes(atomic_numbers) +
           vector_bytes(molecular_charges) + vector_bytes(unpaired_electrons) +
           vector_bytes(spin_channels) + vector_bytes(point_charge_offsets) +
           vector_bytes(charge_response_offsets) + vector_bytes(periodic_axes) +
           vector_bytes(cell_matrices);
  }

  void capture(const xtbloom_batch_t& batch) {
    batch_size = batch.batch_size;
    total_atoms = batch.total_atoms;
    total_point_charges = batch.total_point_charges;
    total_charge_response_elements = batch.total_charge_response_elements;
    copy_host_elements(batch.atom_offsets.data, static_cast<std::size_t>(batch_size + 1),
                       atom_offsets);
    copy_host_elements(batch.atomic_numbers.data, static_cast<std::size_t>(total_atoms),
                       atomic_numbers);
    copy_host_elements(batch.molecular_charges.data, static_cast<std::size_t>(batch_size),
                       molecular_charges);
    copy_host_elements(batch.unpaired_electrons.data, static_cast<std::size_t>(batch_size),
                       unpaired_electrons);
    const bool spin_present = batch.struct_size >= XTBLOOM_BATCH_V2_SIZE &&
                              batch.spin_channels.data != nullptr &&
                              batch.spin_channels.size_bytes != 0u;
    if (spin_present) {
      copy_host_elements(batch.spin_channels.data, static_cast<std::size_t>(batch_size),
                         spin_channels);
      for (std::size_t system = 0; system < spin_channels.size(); ++system) {
        if (spin_channels[system] == 0) {
          spin_channels[system] = unpaired_electrons[system] == 0 ? 1 : 2;
        }
      }
    } else {
      spin_channels.assign(static_cast<std::size_t>(batch_size), 1);
    }
    point_offsets_present = batch.point_charge_offsets.data != nullptr;
    if (point_offsets_present) {
      copy_host_elements(batch.point_charge_offsets.data, static_cast<std::size_t>(batch_size + 1),
                         point_charge_offsets);
    } else {
      point_charge_offsets.clear();
    }
    response_offsets_present = batch.charge_response_offsets.data != nullptr;
    if (response_offsets_present) {
      copy_host_elements(batch.charge_response_offsets.data,
                         static_cast<std::size_t>(batch_size + 1), charge_response_offsets);
    } else {
      charge_response_offsets.clear();
    }
    potential_shifts_present = batch.atomic_potential_shifts.data != nullptr;
    response_matrix_present = batch.charge_response_matrix.data != nullptr;

    if (has_lattice_suffix_buffers(batch) && batch_size > 0) {
      copy_host_elements(batch.periodic_axes.data, static_cast<std::size_t>(batch_size),
                         periodic_axes);
      copy_host_elements(batch.cell_matrices.data, static_cast<std::size_t>(batch_size) * 9u,
                         cell_matrices);
      if (is_all_none_molecular_lattice(periodic_axes, cell_matrices)) {
        native_periodic_present = false;
        periodic_axes.clear();
        cell_matrices.clear();
      } else {
        native_periodic_present = true;
      }
    } else {
      native_periodic_present = false;
      periodic_axes.clear();
      cell_matrices.clear();
    }
  }

  [[nodiscard]] bool matches(const xtbloom_batch_t& batch) const noexcept {
    if (batch.batch_size != batch_size || batch.total_atoms != total_atoms ||
        batch.total_point_charges != total_point_charges ||
        batch.total_charge_response_elements != total_charge_response_elements ||
        (batch.point_charge_offsets.data != nullptr) != point_offsets_present ||
        (batch.charge_response_offsets.data != nullptr) != response_offsets_present ||
        (batch.atomic_potential_shifts.data != nullptr) != potential_shifts_present ||
        (batch.charge_response_matrix.data != nullptr) != response_matrix_present) {
      return false;
    }
    const auto bytes_equal = [](const void* data, const auto& expected) {
      return expected.empty() ||
             std::memcmp(data, expected.data(), expected.size() * sizeof(expected[0])) == 0;
    };
    if (!bytes_equal(batch.atom_offsets.data, atom_offsets) ||
        !bytes_equal(batch.atomic_numbers.data, atomic_numbers) ||
        !bytes_equal(batch.molecular_charges.data, molecular_charges) ||
        !bytes_equal(batch.unpaired_electrons.data, unpaired_electrons) ||
        (point_offsets_present &&
         !bytes_equal(batch.point_charge_offsets.data, point_charge_offsets)) ||
        (response_offsets_present &&
         !bytes_equal(batch.charge_response_offsets.data, charge_response_offsets))) {
      return false;
    }

    if (batch_size > 0) {
      const bool batch_has_lattice = has_lattice_suffix_buffers(batch);
      if (native_periodic_present) {
        if (!batch_has_lattice || !bytes_equal(batch.periodic_axes.data, periodic_axes) ||
            !bytes_equal(batch.cell_matrices.data, cell_matrices)) {
          return false;
        }
      } else if (batch_has_lattice) {
        /* An explicit all-NONE zero-cell V4 suffix remains equivalent to an
         * absent molecular suffix; any active periodic axis or nonzero cell
         * violates the molecular plan topology. */
        const auto* axes_bytes = static_cast<const std::byte*>(batch.periodic_axes.data);
        const auto* cell_bytes = static_cast<const std::byte*>(batch.cell_matrices.data);
        for (std::int64_t system = 0; system < batch_size; ++system) {
          std::int32_t mask = 0;
          std::memcpy(&mask, axes_bytes + static_cast<std::size_t>(system) * sizeof(std::int32_t),
                      sizeof(mask));
          if (mask != XTBLOOM_PERIODIC_AXES_NONE) {
            return false;
          }
        }
        for (std::int64_t entry = 0; entry < batch_size * 9; ++entry) {
          double value = 0.0;
          std::memcpy(&value, cell_bytes + static_cast<std::size_t>(entry) * sizeof(double),
                      sizeof(value));
          if (value != 0.0) {
            return false;
          }
        }
      }
    }

    const bool spin_present = batch.struct_size >= XTBLOOM_BATCH_V2_SIZE &&
                              batch.spin_channels.data != nullptr &&
                              batch.spin_channels.size_bytes != 0u;
    if (spin_present) {
      const auto* current = static_cast<const std::byte*>(batch.spin_channels.data);
      for (std::size_t system = 0; system < spin_channels.size(); ++system) {
        std::int32_t channels = 0;
        std::memcpy(&channels, current + system * sizeof(channels), sizeof(channels));
        if (channels == 0) {
          channels = unpaired_electrons[system] == 0 ? 1 : 2;
        }
        if (channels != spin_channels[system]) return false;
      }
      return true;
    }
    return std::all_of(spin_channels.begin(), spin_channels.end(),
                       [](std::int32_t channels) { return channels == 1; });
  }
};

xtbloom_compute_options_t normalize_plan_policy(const xtbloom_compute_options_t& options) noexcept {
  xtbloom_compute_options_t policy{};
  policy.struct_size = XTBLOOM_COMPUTE_OPTIONS_V3_SIZE;
  policy.api_version = XTBLOOM_API_VERSION;
  policy.model = options.model;
  policy.flags = options.flags;
  policy.max_scc_iterations = options.max_scc_iterations;
  policy.reserved = 0u;
  policy.charge_tolerance = options.charge_tolerance;
  policy.energy_tolerance = options.energy_tolerance;
  policy.electronic_temperature = options.electronic_temperature;
  policy.scc_start_mode = XTBLOOM_SCC_START_FRESH;
  policy.reserved_v2 = 0u;
  policy.scc_mixer = XTBLOOM_SCC_MIXER_MODIFIED_BROYDEN;
  policy.scc_mixer_history = 8;
  policy.scc_mixer_damping = 0.4;
  policy.determinism = XTBLOOM_DETERMINISM_DEFAULT;
  policy.reserved_v3 = 0u;
  if (options.struct_size >= XTBLOOM_COMPUTE_OPTIONS_V3_SIZE) {
    policy.scc_mixer = options.scc_mixer;
    policy.scc_mixer_history = options.scc_mixer_history;
    policy.scc_mixer_damping = options.scc_mixer_damping;
    policy.determinism = options.determinism;
  }
  return policy;
}

bool plan_policy_matches(const xtbloom_compute_options_t& policy,
                         const xtbloom_compute_options_t& options) noexcept {
  const bool has_v3 = options.struct_size >= XTBLOOM_COMPUTE_OPTIONS_V3_SIZE;
  const xtbloom_scc_mixer_t scc_mixer =
      has_v3 ? options.scc_mixer : XTBLOOM_SCC_MIXER_MODIFIED_BROYDEN;
  const std::int32_t mixer_history = has_v3 ? options.scc_mixer_history : 8;
  const double mixer_damping = has_v3 ? options.scc_mixer_damping : 0.4;
  const xtbloom_determinism_t determinism =
      has_v3 ? options.determinism : XTBLOOM_DETERMINISM_DEFAULT;
  return options.model == policy.model && options.flags == policy.flags &&
         options.max_scc_iterations == policy.max_scc_iterations &&
         options.charge_tolerance == policy.charge_tolerance &&
         options.energy_tolerance == policy.energy_tolerance &&
         options.electronic_temperature == policy.electronic_temperature &&
         scc_mixer == policy.scc_mixer && mixer_history == policy.scc_mixer_history &&
         mixer_damping == policy.scc_mixer_damping && determinism == policy.determinism;
}

bool host_resident(xtbloom_memory_space_t memory_space) noexcept {
  return memory_space == XTBLOOM_MEMORY_HOST;
}

bool topology_host_resident(const xtbloom_batch_t& batch) noexcept {
  const bool spin_present = batch.struct_size >= XTBLOOM_BATCH_V2_SIZE &&
                            batch.spin_channels.data != nullptr &&
                            batch.spin_channels.size_bytes != 0u;
  const bool point_present =
      batch.point_charge_offsets.data != nullptr && batch.point_charge_offsets.size_bytes != 0u;
  const bool response_present = batch.charge_response_offsets.data != nullptr &&
                                batch.charge_response_offsets.size_bytes != 0u;
  const bool lattice_present = has_lattice_suffix_buffers(batch);
  return host_resident(static_cast<xtbloom_memory_space_t>(batch.atom_offsets.memory_space)) &&
         host_resident(static_cast<xtbloom_memory_space_t>(batch.atomic_numbers.memory_space)) &&
         host_resident(static_cast<xtbloom_memory_space_t>(batch.molecular_charges.memory_space)) &&
         host_resident(
             static_cast<xtbloom_memory_space_t>(batch.unpaired_electrons.memory_space)) &&
         (!spin_present ||
          host_resident(static_cast<xtbloom_memory_space_t>(batch.spin_channels.memory_space))) &&
         (!point_present || host_resident(static_cast<xtbloom_memory_space_t>(
                                batch.point_charge_offsets.memory_space))) &&
         (!response_present || host_resident(static_cast<xtbloom_memory_space_t>(
                                   batch.charge_response_offsets.memory_space))) &&
         (!lattice_present ||
          (host_resident(static_cast<xtbloom_memory_space_t>(batch.cell_matrices.memory_space)) &&
           host_resident(static_cast<xtbloom_memory_space_t>(batch.periodic_axes.memory_space))));
}

xtbloom_status_t missing_executor(ModelBackendRoute route, std::string& error) {
  error = route == ModelBackendRoute::kGfn1
              ? "the registered GFN1 plan route has no linked executor"
              : "the registered model plan route is unavailable";
  return XTBLOOM_STATUS_INTERNAL_ERROR;
}

}  // namespace

struct ModelPlan::Impl {
  xtbloom_backend_t backend = XTBLOOM_BACKEND_CPU;
  ModelBackendRoute route = ModelBackendRoute::kUnavailable;
  Context* context = nullptr;
  xtbloom_compute_options_t policy{};
  FixedTopology topology;
  xtbloom_external_energy_callback_t expected_external_callback = nullptr;
  void* expected_external_opaque = nullptr;
  std::shared_ptr<Gfn2CpuExecutionCache> cpu_cache;
  std::shared_ptr<Gfn1CpuExecutionCache> gfn1_cpu_cache;
#if defined(XTBLOOM_HAS_CUDA)
  std::shared_ptr<Gfn2CudaExecutionCache> cuda_cache;
#endif
  std::size_t cpu_persistent_bytes = 0u;
  std::uint64_t cuda_host_workspace_bytes = 0u;
  std::uint64_t cuda_device_workspace_bytes = 0u;
};

ModelPlan::ModelPlan() : impl_(std::make_unique<Impl>()) {}
ModelPlan::~ModelPlan() = default;

bool ModelPlan::valid() const noexcept {
  return impl_ != nullptr && impl_->context != nullptr &&
         impl_->route != ModelBackendRoute::kUnavailable;
}

Context* ModelPlan::context() const noexcept { return impl_ == nullptr ? nullptr : impl_->context; }

void ModelPlan::destroy() noexcept {
  if (impl_ == nullptr) {
    return;
  }
  impl_->context = nullptr;
  impl_->cpu_cache.reset();
  impl_->gfn1_cpu_cache.reset();
#if defined(XTBLOOM_HAS_CUDA)
  impl_->cuda_cache.reset();
#endif
  impl_->policy = {};
  impl_->route = ModelBackendRoute::kUnavailable;
  impl_->topology = {};
  impl_->expected_external_callback = nullptr;
  impl_->expected_external_opaque = nullptr;
  impl_->cpu_persistent_bytes = 0u;
  impl_->cuda_host_workspace_bytes = 0u;
  impl_->cuda_device_workspace_bytes = 0u;
}

xtbloom_status_t ModelPlan::create(Context& context, const xtbloom_batch_t& batch,
                                   const xtbloom_compute_options_t& options, std::string& error) {
  if (impl_->context != nullptr) {
    error = "plan has already been created";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  const bool host_staged_external_energy_callback =
      context.external_energy_callback != nullptr &&
#if defined(XTBLOOM_HAS_CUDA)
      !(context.gfn2_cuda_execution_cache != nullptr &&
        context.gfn2_cuda_execution_cache->external_energy_device_model_enabled());
#else
      true;
#endif
  if (context.backend == XTBLOOM_BACKEND_CUDA && host_staged_external_energy_callback) {
    error =
        "CUDA plans are not supported with the host-staged external-energy callback; "
        "use synchronous xtbloom_compute";
    return XTBLOOM_STATUS_NOT_SUPPORTED;
  }
  std::unique_lock<std::mutex> cpu_transaction;
  if (context.backend == XTBLOOM_BACKEND_CPU) {
    cpu_transaction = std::unique_lock<std::mutex>(context.cpu_transaction_mutex);
  }
  if (context.backend == XTBLOOM_BACKEND_AUTO || context.backend > XTBLOOM_BACKEND_ROCM) {
    error = "plan creation requires a resolved CPU or CUDA context backend";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (context.backend == XTBLOOM_BACKEND_ROCM) {
    error = "the ROCm backend is reserved but not implemented";
    return XTBLOOM_STATUS_NOT_SUPPORTED;
  }

  /* Single canonical pre-dispatch descriptor & topology check (avoids the old
   * double validation across ModelPlan and Gfn2Plan). */
  DescriptorValidationResult validation =
      validate_plan_descriptor_structure_for_dispatch(context.backend, &batch, &options);
  if (!validation.ok()) {
    error = std::move(validation.error);
    return validation.status;
  }
  ModelBackendRoute selected = ModelBackendRoute::kUnavailable;
  const xtbloom_status_t route_status =
      validate_model_dispatch(options.model, context.backend, error, &selected);
  if (route_status != XTBLOOM_STATUS_SUCCESS) {
    return route_status;
  }
  if (selected != ModelBackendRoute::kGfn1 && selected != ModelBackendRoute::kGfn2) {
    return missing_executor(selected, error);
  }
  if (context.backend == XTBLOOM_BACKEND_CPU && context.external_energy_callback != nullptr &&
      options.model != XTBLOOM_MODEL_GFN2_XTB) {
    error = "the external energy callback is available only for GFN2 requests";
    return XTBLOOM_STATUS_NOT_SUPPORTED;
  }

  DescriptorValidationResult availability =
      validate_compute_execution_availability(context.backend, batch, options);
  if (!availability.ok()) {
    error = std::move(availability.error);
    return availability.status;
  }
  if (context.backend == XTBLOOM_BACKEND_CPU) {
    DescriptorValidationResult lattice_availability =
        validate_host_lattice_execution_availability(batch, options.model);
    if (!lattice_availability.ok()) {
      error = std::move(lattice_availability.error);
      return lattice_availability.status;
    }
    if (!topology_host_resident(batch)) {
      error =
          "CPU plan identity requires host-resident topology buffers (offsets, element numbers, "
          "charges, spin channels, and periodic lattice)";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    const xtbloom_status_t pool_status = ensure_cpu_worker_pool(context, error);
    if (pool_status != XTBLOOM_STATUS_SUCCESS) {
      return pool_status;
    }

    impl_->backend = context.backend;
    impl_->route = selected;
    impl_->context = &context;
    impl_->policy = normalize_plan_policy(options);
    impl_->expected_external_callback = context.external_energy_callback;
    impl_->expected_external_opaque = context.external_energy_opaque;
    impl_->topology.capture(batch);

    bool reused = false;
    xtbloom_status_t status = XTBLOOM_STATUS_INTERNAL_ERROR;
    if (selected == ModelBackendRoute::kGfn1) {
      impl_->gfn1_cpu_cache = std::make_shared<Gfn1CpuExecutionCache>(context.cpu_worker_pool);
      status = prepare_gfn1_cpu(*impl_->gfn1_cpu_cache, batch, impl_->policy, reused, error);
    } else {
      impl_->cpu_cache = std::make_shared<Gfn2CpuExecutionCache>(
          context.cpu_worker_pool, context.cpu_isa, context.cpu_precision);
      if (context.cpu_external_energy_trampoline != nullptr) {
        impl_->cpu_cache->set_external_energy_callback(
            context.cpu_external_energy_trampoline, context.cpu_external_energy_trampoline_opaque);
      }
      status = prepare_restricted_gfn2_cpu(*impl_->cpu_cache, batch, impl_->policy, reused, error);
    }
    if (status != XTBLOOM_STATUS_SUCCESS) {
      destroy();
      return status;
    }
    impl_->cpu_persistent_bytes =
        impl_->topology.retained_host_bytes() +
        (selected == ModelBackendRoute::kGfn1
             ? persistent_workspace_bytes_gfn1_cpu(*impl_->gfn1_cpu_cache)
             : persistent_workspace_bytes_restricted_gfn2_cpu(*impl_->cpu_cache));
    error.clear();
    return XTBLOOM_STATUS_SUCCESS;
  }

#if defined(XTBLOOM_HAS_CUDA)
  impl_->backend = context.backend;
  impl_->route = selected;
  impl_->context = &context;
  impl_->policy = normalize_plan_policy(options);
  impl_->cuda_cache = std::make_shared<Gfn2CudaExecutionCache>(context.device_id, context.stream);
  {
    const xtbloom_status_t status =
        impl_->cuda_cache->prepare_topology_only(batch, impl_->policy, error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      destroy();
      return status;
    }
    const Gfn2CudaExecutionIdentity identity = impl_->cuda_cache->identity();
    impl_->cuda_host_workspace_bytes = identity.retained_host_workspace_bytes;
    impl_->cuda_device_workspace_bytes = identity.retained_device_workspace_bytes;
    error.clear();
    return XTBLOOM_STATUS_SUCCESS;
  }
#else
  error = "the xtbloom library was built without CUDA support";
  return XTBLOOM_STATUS_BACKEND_UNAVAILABLE;
#endif
}

xtbloom_status_t ModelPlan::query_workspace(std::uint32_t compute_flags,
                                            xtbloom_workspace_query_t& query, std::string& error) {
  if (!valid()) {
    error = "plan is not created or has been destroyed";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  constexpr std::uint32_t kKnownComputeFlags =
      XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_FORCES | XTBLOOM_COMPUTE_ATOMIC_CHARGES |
      XTBLOOM_COMPUTE_POINT_CHARGE_FORCES | XTBLOOM_COMPUTE_DIPOLE_MOMENTS |
      XTBLOOM_COMPUTE_STRAIN_DERIVATIVES;
  if (query.reserved != 0u || query.reserved_v2 != 0u || compute_flags == 0u ||
      (compute_flags & ~kKnownComputeFlags) != 0u) {
    error = "workspace query contains unknown flags or nonzero reserved fields";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (compute_flags != impl_->policy.flags) {
    error = "workspace query flags do not match the plan compute policy";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (impl_->backend == XTBLOOM_BACKEND_CPU) {
    query.host_required_bytes = static_cast<std::uint64_t>(impl_->cpu_persistent_bytes);
    query.host_required_alignment = static_cast<std::uint32_t>(kHostWorkspaceAlignment);
    query.device_required_bytes = 0u;
    query.device_required_alignment = 1u;
    error.clear();
    return XTBLOOM_STATUS_SUCCESS;
  }
#if defined(XTBLOOM_HAS_CUDA)
  if (impl_->cuda_cache == nullptr) {
    error = "plan does not own a CUDA execution cache";
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }
  query.host_required_bytes = impl_->cuda_host_workspace_bytes;
  query.host_required_alignment = static_cast<std::uint32_t>(kHostWorkspaceAlignment);
  query.device_required_bytes = impl_->cuda_device_workspace_bytes;
  query.device_required_alignment = static_cast<std::uint32_t>(kDeviceWorkspaceAlignment);
  error.clear();
  return XTBLOOM_STATUS_SUCCESS;
#else
  error = "the xtbloom library was built without CUDA support";
  return XTBLOOM_STATUS_BACKEND_UNAVAILABLE;
#endif
}

xtbloom_status_t ModelPlan::compute(const xtbloom_batch_t& batch,
                                    const xtbloom_compute_options_t& options,
                                    xtbloom_batch_result_t& result, std::string& error) {
  if (!valid()) {
    error = "plan is not created or has been destroyed";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  std::unique_lock<std::mutex> cpu_transaction;
  if (impl_->context->backend == XTBLOOM_BACKEND_CPU) {
    cpu_transaction = std::unique_lock<std::mutex>(impl_->context->cpu_transaction_mutex);
  }

  try {
    DescriptorValidationResult validation =
        impl_->backend == XTBLOOM_BACKEND_CUDA
            ? validate_compute_descriptor_structure(impl_->backend, &batch, &options, &result)
            : validate_compute_descriptors(impl_->backend, &batch, &options, &result);
    if (!validation.ok()) {
      error = std::move(validation.error);
      return validation.status;
    }
  } catch (const std::bad_alloc&) {
    error = "failed to allocate temporary storage while validating a plan compute request";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  } catch (const std::exception& exception) {
    error = exception.what();
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  } catch (...) {
    error = "unknown exception while validating a plan compute request";
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }

  if (!plan_policy_matches(impl_->policy, options)) {
    error = "the compute options do not match the fixed plan policy";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }

  if (impl_->backend == XTBLOOM_BACKEND_CPU) {
    if (impl_->context->external_energy_callback != impl_->expected_external_callback ||
        impl_->context->external_energy_opaque != impl_->expected_external_opaque) {
      error = "the context external-energy callback changed after plan creation";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    if (!topology_host_resident(batch)) {
      error =
          "CPU plan compute requires host-resident topology buffers (offsets, element numbers, "
          "charges, spin channels, and periodic lattice)";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    if (!impl_->topology.matches(batch)) {
      error = "the batch topology does not match the fixed plan topology";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    if (impl_->route == ModelBackendRoute::kGfn1) {
      if (impl_->gfn1_cpu_cache == nullptr) {
        error = "plan does not own a CPU GFN1 execution cache";
        return XTBLOOM_STATUS_INTERNAL_ERROR;
      }
      return execute_gfn1_cpu(*impl_->gfn1_cpu_cache, batch, options, result, error);
    }
    if (impl_->route == ModelBackendRoute::kGfn2 && impl_->cpu_cache != nullptr) {
      return execute_restricted_gfn2_cpu(*impl_->cpu_cache, batch, options, result, error);
    }
    return missing_executor(impl_->route, error);
  }

#if defined(XTBLOOM_HAS_CUDA)
  if (impl_->cuda_cache == nullptr) {
    error = "plan does not own a CUDA execution cache";
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }
  return execute_restricted_gfn2_cuda_plan(*impl_->cuda_cache, batch, options, result, error);
#else
  error = "the xtbloom library was built without CUDA support";
  return XTBLOOM_STATUS_BACKEND_UNAVAILABLE;
#endif
}

xtbloom_status_t ModelPlan::enqueue(const xtbloom_batch_t& batch,
                                    const xtbloom_compute_options_t& options,
                                    const xtbloom_batch_result_t& result,
                                    RequestSubmission& submission, std::string& error) {
  if (!valid()) {
    error = "plan is not created or has been destroyed";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (impl_->backend == XTBLOOM_BACKEND_CPU) {
    error = "asynchronous plan enqueue is not supported by the CPU backend";
    return XTBLOOM_STATUS_NOT_SUPPORTED;
  }

  try {
    const DescriptorValidationResult validation =
        validate_compute_descriptor_structure(impl_->backend, &batch, &options, &result);
    if (!validation.ok()) {
      error = validation.error;
      return validation.status;
    }
  } catch (const std::bad_alloc&) {
    error = "failed to allocate temporary storage while validating a plan enqueue request";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  } catch (const std::exception& exception) {
    error = exception.what();
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  } catch (...) {
    error = "unknown exception while validating a plan enqueue request";
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }

  if (!plan_policy_matches(impl_->policy, options)) {
    error = "the compute options do not match the fixed plan policy";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
#if defined(XTBLOOM_HAS_CUDA)
  if (impl_->cuda_cache == nullptr) {
    error = "plan does not own a CUDA execution cache";
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }
  return enqueue_restricted_gfn2_cuda_plan(impl_->cuda_cache, batch, options, result, submission,
                                           error);
#else
  error = "the xtbloom library was built without CUDA support";
  return XTBLOOM_STATUS_BACKEND_UNAVAILABLE;
#endif
}

}  // namespace xtbloom::detail
