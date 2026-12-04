#include "runtime/gfn2_cpu_execution.hpp"
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#if defined(XTBLOOM_PUBLIC_SCC_SNAPSHOT_TESTING)
#include "runtime/gfn2_cpu_scc_snapshot.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "model/common/projection_basis.hpp"
#include "model/gfn2/aes2.hpp"
#include "model/gfn2/basis.hpp"
#include "model/gfn2/coordination.hpp"
#include "model/gfn2/d4.hpp"
#include "model/gfn2/eigensolver.hpp"
#include "model/gfn2/es2.hpp"
#include "model/gfn2/es3.hpp"
#include "model/gfn2/external_point_charges.hpp"
#include "model/gfn2/force.hpp"
#include "model/gfn2/h0.hpp"
#include "model/gfn2/integrals.hpp"
#include "model/gfn2/mulliken.hpp"
#include "model/gfn2/periodic_embedding.hpp"
#include "model/gfn2/periodic_integrals.hpp"
#include "model/gfn2/periodic_topology.hpp"
#include "model/gfn2/repulsion.hpp"
#include "model/gfn2/scc_driver.hpp"
#include "model/gfn2/scc_mixer.hpp"
#include "model/gfn2/spin.hpp"
#include "model/gfn2/wavefunction.hpp"
#include "runtime/backend.hpp"
#include "runtime/cpu_worker_pool.hpp"

namespace xtbloom::detail {
namespace {

#if defined(XTBLOOM_CPU_WORKER_TEARDOWN_TESTING)
std::atomic<Gfn2CpuWorkerTssHook> g_test_background_tss_hook{nullptr};
std::atomic<std::size_t> g_test_background_eigensolver_runs{0u};
std::atomic<std::size_t> g_test_background_thread_cleanups{0u};
std::atomic<bool> g_test_provider_requires_thread_cleanup{false};
#endif

using namespace xtbloom::detail::gfn2;
using AlignedBuffer = CpuAlignedBuffer;

constexpr std::int32_t kDefaultMixerHistory = 8;
constexpr double kDefaultMixerDamping = 0.4;
constexpr std::uint64_t kMaximumAdaptiveFloat32Iterations = 4u;
constexpr std::uint64_t kMinimumAdaptiveFloat64Iterations = 4u;
constexpr std::uint64_t kMinimumAdaptiveIterationBudget =
    kMaximumAdaptiveFloat32Iterations + kMinimumAdaptiveFloat64Iterations;
constexpr double kAdaptiveResidualFloor = 1.0e-5;
constexpr double kAdaptiveFrontierGapThreshold = 1.0e-4;

xtbloom_status_t allocate(AlignedBuffer& buffer, std::size_t bytes, const char* purpose,
                          std::string& error) {
  if (buffer.allocate(bytes)) {
    return XTBLOOM_STATUS_SUCCESS;
  }
  error = std::string("failed to allocate CPU GFN2 ") + purpose;
  return XTBLOOM_STATUS_ALLOCATION_FAILED;
}

template <typename T>
void copy_from_c_buffer(const xtbloom_const_buffer_t& source, std::size_t count,
                        std::vector<T>& destination) {
  destination.resize(count);
  if (count != 0u) {
    std::memcpy(destination.data(), source.data, count * sizeof(T));
  }
}

template <typename T>
void publish_to_c_buffer(const std::vector<T>& source, xtbloom_buffer_t& destination) {
  if (!source.empty()) {
    std::memcpy(destination.data, source.data(), source.size() * sizeof(T));
  }
}

struct HostRequest {
  std::int64_t batch_size = 0;
  std::int64_t total_atoms = 0;
  std::int64_t total_point_charges = 0;
  std::vector<std::int64_t> atom_offsets;
  std::vector<std::int32_t> atomic_numbers;
  std::vector<double> positions;
  std::vector<double> molecular_charges;
  std::vector<std::int32_t> unpaired_electrons;
  std::vector<std::int32_t> spin_channels;
  std::vector<std::int64_t> point_offsets;
  std::vector<double> point_positions;
  std::vector<double> point_charges;
  std::vector<double> point_hardnesses;
  std::vector<double> periodic_shifts;
  std::vector<std::int64_t> response_offsets;
  std::vector<double> response_matrices;
  /* ABI-v4 native cells are distinct from the caller-owned b + A*q operator.
   * Keep both staged representations so a request can carry native PBC and
   * an external charge-response attachment without conflating their warm
   * identities. */
  std::vector<double> cell_matrices;
  std::vector<std::int32_t> periodic_axes;
  /* Per-system uniform electric field in atomic units (Hartree per elementary
   * charge per bohr), plus a distinct attachment-presence bit. The ABI permits
   * an explicit zero-valued field, which is physically a no-op but remains a
   * different WARM interaction identity from no attachment. */
  std::vector<std::array<double, 3>> field_by_system;
  std::vector<std::uint8_t> field_attached_by_system;
  bool shifts_enabled = false;
  bool response_enabled = false;
};

void stage_electric_fields(const xtbloom_batch_t& batch, HostRequest& request);

void stage_request(const xtbloom_batch_t& batch, HostRequest& request) {
  request.batch_size = batch.batch_size;
  request.total_atoms = batch.total_atoms;
  request.total_point_charges = batch.total_point_charges;
  copy_from_c_buffer(batch.atom_offsets, static_cast<std::size_t>(batch.batch_size) + 1u,
                     request.atom_offsets);
  copy_from_c_buffer(batch.atomic_numbers, static_cast<std::size_t>(batch.total_atoms),
                     request.atomic_numbers);
  copy_from_c_buffer(batch.positions, 3u * static_cast<std::size_t>(batch.total_atoms),
                     request.positions);
  copy_from_c_buffer(batch.molecular_charges, static_cast<std::size_t>(batch.batch_size),
                     request.molecular_charges);
  copy_from_c_buffer(batch.unpaired_electrons, static_cast<std::size_t>(batch.batch_size),
                     request.unpaired_electrons);
  const bool spin_channels_present =
      batch.struct_size >= XTBLOOM_BATCH_V2_SIZE && batch.spin_channels.data != nullptr;
  if (spin_channels_present) {
    copy_from_c_buffer(batch.spin_channels, static_cast<std::size_t>(batch.batch_size),
                       request.spin_channels);
  } else {
    request.spin_channels.assign(static_cast<std::size_t>(batch.batch_size), 1);
  }
  for (std::size_t system = 0; system < request.spin_channels.size(); ++system) {
    if (request.spin_channels[system] == 0) {
      request.spin_channels[system] = request.unpaired_electrons[system] == 0 ? 1 : 2;
    }
  }

  if (batch.total_point_charges != 0) {
    copy_from_c_buffer(batch.point_charge_offsets, static_cast<std::size_t>(batch.batch_size) + 1u,
                       request.point_offsets);
    copy_from_c_buffer(batch.point_charge_positions,
                       3u * static_cast<std::size_t>(batch.total_point_charges),
                       request.point_positions);
    copy_from_c_buffer(batch.point_charge_values,
                       static_cast<std::size_t>(batch.total_point_charges), request.point_charges);
    copy_from_c_buffer(batch.point_charge_gammas,
                       static_cast<std::size_t>(batch.total_point_charges),
                       request.point_hardnesses);
  } else {
    request.point_offsets.assign(static_cast<std::size_t>(batch.batch_size) + 1u, 0);
    request.point_positions.clear();
    request.point_charges.clear();
    request.point_hardnesses.clear();
  }

  request.shifts_enabled = batch.atomic_potential_shifts.data != nullptr &&
                           batch.atomic_potential_shifts.size_bytes != 0u;
  if (request.shifts_enabled) {
    copy_from_c_buffer(batch.atomic_potential_shifts, static_cast<std::size_t>(batch.total_atoms),
                       request.periodic_shifts);
  } else {
    request.periodic_shifts.clear();
  }
  request.response_enabled = batch.total_charge_response_elements != 0;
  if (request.response_enabled) {
    copy_from_c_buffer(batch.charge_response_offsets,
                       static_cast<std::size_t>(batch.batch_size) + 1u, request.response_offsets);
    copy_from_c_buffer(batch.charge_response_matrix,
                       static_cast<std::size_t>(batch.total_charge_response_elements),
                       request.response_matrices);
  } else {
    request.response_offsets.clear();
    request.response_matrices.clear();
  }

  if (batch.struct_size >= XTBLOOM_BATCH_V4_SIZE && batch.cell_matrices.data != nullptr &&
      batch.periodic_axes.data != nullptr) {
    copy_from_c_buffer(batch.cell_matrices, 9u * static_cast<std::size_t>(batch.batch_size),
                       request.cell_matrices);
    copy_from_c_buffer(batch.periodic_axes, static_cast<std::size_t>(batch.batch_size),
                       request.periodic_axes);
  } else {
    request.cell_matrices.assign(9u * static_cast<std::size_t>(batch.batch_size), 0.0);
    request.periodic_axes.assign(static_cast<std::size_t>(batch.batch_size),
                                 XTBLOOM_PERIODIC_AXES_NONE);
  }

  request.field_by_system.assign(static_cast<std::size_t>(batch.batch_size),
                                 std::array<double, 3>{0.0, 0.0, 0.0});
  request.field_attached_by_system.assign(static_cast<std::size_t>(batch.batch_size), 0u);
  if (batch.struct_size >= XTBLOOM_BATCH_V3_SIZE && batch.total_interactions != 0) {
    stage_electric_fields(batch, request);
  }
}

/*
 * Stage ABI-v3 electric-field attachments into the per-system field vectors.
 *
 * The structural host semantics have already validated the descriptor and
 * payload bytes (matching block versions, alignment, finite values, duplicate
 * rejection), so this pass only relocates the released 32-byte payload block
 * into the per-system field vector. Only the electric-field tag is released;
 * every other tag is refused before execution by the validation layer.
 */
void stage_electric_fields(const xtbloom_batch_t& batch, HostRequest& request) {
  const unsigned char* descriptors =
      static_cast<const unsigned char*>(batch.interaction_descriptors.data);
  const unsigned char* payload = static_cast<const unsigned char*>(batch.interaction_payload.data);
  for (std::int64_t index = 0; index < batch.total_interactions; ++index) {
    const unsigned char* descriptor =
        descriptors + static_cast<std::size_t>(index) * sizeof(xtbloom_interaction_t);
    std::int32_t type = 0;
    std::int64_t system_index = 0;
    std::uint64_t payload_offset = 0u;
    std::memcpy(&type, descriptor + offsetof(xtbloom_interaction_t, type), sizeof(type));
    std::memcpy(&system_index, descriptor + offsetof(xtbloom_interaction_t, system_index),
                sizeof(system_index));
    std::memcpy(&payload_offset, descriptor + offsetof(xtbloom_interaction_t, payload_offset),
                sizeof(payload_offset));
    if (type != XTBLOOM_INTERACTION_ELECTRIC_FIELD) {
      /* Validation refuses every other tag before execution; keep this branch
       * defensive and unreachable. */
      continue;
    }
    double field[3] = {0.0, 0.0, 0.0};
    std::memcpy(field,
                payload + static_cast<std::size_t>(payload_offset) + 2u * sizeof(std::int32_t),
                sizeof(field));
    request.field_by_system[static_cast<std::size_t>(system_index)] = {field[0], field[1],
                                                                       field[2]};
    request.field_attached_by_system[static_cast<std::size_t>(system_index)] = 1u;
  }
}

bool all_finite(const std::vector<double>& values) {
  return std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); });
}

xtbloom_status_t validate_host_numerics(const HostRequest& request, std::string& error) {
  if (!all_finite(request.positions)) {
    error = "positions contain NaN or infinity";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (!all_finite(request.molecular_charges)) {
    error = "molecular_charges contain NaN or infinity";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (!all_finite(request.point_positions) || !all_finite(request.point_charges)) {
    error = "external point-charge positions or values contain NaN or infinity";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (!std::all_of(request.point_hardnesses.begin(), request.point_hardnesses.end(),
                   [](double value) { return std::isfinite(value) && value > 0.0; })) {
    error = "point_charge_gammas must be finite and positive";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (!all_finite(request.periodic_shifts) || !all_finite(request.response_matrices)) {
    error = "periodic b/A inputs contain NaN or infinity";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (!all_finite(request.cell_matrices)) {
    error = "native periodic cell matrices contain NaN or infinity";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (request.response_enabled) {
    for (std::int64_t system = 0; system < request.batch_size; ++system) {
      const std::size_t index = static_cast<std::size_t>(system);
      const std::int64_t atoms = request.atom_offsets[index + 1u] - request.atom_offsets[index];
      const std::int64_t begin = request.response_offsets[index];
      for (std::int64_t row = 0; row < atoms; ++row) {
        for (std::int64_t column = row + 1; column < atoms; ++column) {
          const double upper =
              request.response_matrices[static_cast<std::size_t>(begin + row * atoms + column)];
          const double lower =
              request.response_matrices[static_cast<std::size_t>(begin + column * atoms + row)];
          if (upper != lower) {
            error = "charge_response_matrix must be exactly symmetric per system";
            return XTBLOOM_STATUS_INVALID_ARGUMENT;
          }
        }
      }
    }
  }
  return XTBLOOM_STATUS_SUCCESS;
}

struct SystemKey {
  std::vector<std::int32_t> atomic_numbers;
  double molecular_charge = 0.0;
  std::int32_t unpaired_electrons = 0;
  std::int32_t spin_channels = 1;
  std::int64_t point_count = 0;
  bool periodic_enabled = false;
  bool native_periodic = false;
  std::array<double, 9> cell{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  /* Uniform external electric field in atomic units. Presence is recorded
   * separately because an explicit zero field remains part of the interaction
   * set and therefore differs from no attachment for strict WARM identity. */
  bool field_attached = false;
  std::array<double, 3> field{0.0, 0.0, 0.0};
  std::uint32_t compute_flags = 0u;
  std::int32_t maximum_iterations = 0;
  double charge_tolerance = 0.0;
  double energy_tolerance = 0.0;
  double electronic_temperature = 0.0;
  xtbloom_scc_mixer_t scc_mixer = XTBLOOM_SCC_MIXER_MODIFIED_BROYDEN;
  std::int32_t scc_mixer_history = kDefaultMixerHistory;
  double scc_mixer_damping = kDefaultMixerDamping;
  xtbloom_determinism_t determinism = XTBLOOM_DETERMINISM_DEFAULT;

  friend bool operator==(const SystemKey& lhs, const SystemKey& rhs) {
    return lhs.atomic_numbers == rhs.atomic_numbers &&
           lhs.molecular_charge == rhs.molecular_charge &&
           lhs.unpaired_electrons == rhs.unpaired_electrons &&
           lhs.spin_channels == rhs.spin_channels && lhs.point_count == rhs.point_count &&
           lhs.periodic_enabled == rhs.periodic_enabled &&
           lhs.native_periodic == rhs.native_periodic && lhs.cell == rhs.cell &&
           lhs.field_attached == rhs.field_attached && lhs.field == rhs.field &&
           lhs.compute_flags == rhs.compute_flags &&
           lhs.maximum_iterations == rhs.maximum_iterations &&
           lhs.charge_tolerance == rhs.charge_tolerance &&
           lhs.energy_tolerance == rhs.energy_tolerance &&
           lhs.electronic_temperature == rhs.electronic_temperature &&
           lhs.scc_mixer == rhs.scc_mixer && lhs.scc_mixer_history == rhs.scc_mixer_history &&
           lhs.scc_mixer_damping == rhs.scc_mixer_damping && lhs.determinism == rhs.determinism;
  }
};

struct NormalizedExecutionPolicy {
  xtbloom_scc_mixer_t scc_mixer = XTBLOOM_SCC_MIXER_MODIFIED_BROYDEN;
  std::int32_t scc_mixer_history = kDefaultMixerHistory;
  double scc_mixer_damping = kDefaultMixerDamping;
  xtbloom_determinism_t determinism = XTBLOOM_DETERMINISM_DEFAULT;
};

NormalizedExecutionPolicy normalize_execution_policy(
    const xtbloom_compute_options_t& options) noexcept {
  NormalizedExecutionPolicy policy;
  /* V1, V2, and incomplete V3 callers do not own the new suffix. Preserve
   * the historical production policy without reading beyond struct_size. */
  if (options.struct_size >= XTBLOOM_COMPUTE_OPTIONS_V3_SIZE) {
    policy.scc_mixer = options.scc_mixer;
    policy.scc_mixer_history = options.scc_mixer_history;
    policy.scc_mixer_damping = options.scc_mixer_damping;
    policy.determinism = options.determinism;
  }
  return policy;
}

void make_system_keys(const HostRequest& request, const xtbloom_compute_options_t& options,
                      std::vector<SystemKey>& keys) {
  keys.resize(static_cast<std::size_t>(request.batch_size));
  const bool periodic_enabled = request.shifts_enabled || request.response_enabled;
  const NormalizedExecutionPolicy policy = normalize_execution_policy(options);
  for (std::int64_t system = 0; system < request.batch_size; ++system) {
    const std::size_t index = static_cast<std::size_t>(system);
    const std::int64_t atom_begin = request.atom_offsets[index];
    const std::int64_t atom_end = request.atom_offsets[index + 1u];
    const std::int64_t point_begin = request.point_offsets[index];
    const std::int64_t point_end = request.point_offsets[index + 1u];
    SystemKey& key = keys[index];
    key.atomic_numbers.assign(request.atomic_numbers.begin() + atom_begin,
                              request.atomic_numbers.begin() + atom_end);
    key.molecular_charge = request.molecular_charges[index];
    key.unpaired_electrons = request.unpaired_electrons[index];
    key.spin_channels = request.spin_channels[index];
    key.point_count = point_end - point_begin;
    key.periodic_enabled = periodic_enabled;
    key.native_periodic = request.periodic_axes[index] == XTBLOOM_PERIODIC_AXES_XYZ;
    std::copy_n(request.cell_matrices.data() + 9u * index, 9u, key.cell.data());
    key.field_attached = request.field_attached_by_system[index] != 0u;
    key.field = request.field_by_system[index];
    key.compute_flags = options.flags;
    key.maximum_iterations = options.max_scc_iterations;
    key.charge_tolerance = options.charge_tolerance;
    key.energy_tolerance = options.energy_tolerance;
    key.electronic_temperature = options.electronic_temperature;
    key.scc_mixer = policy.scc_mixer;
    key.scc_mixer_history = policy.scc_mixer_history;
    key.scc_mixer_damping = policy.scc_mixer_damping;
    key.determinism = policy.determinism;
  }
}

/* Field presence and values change only numerical inputs. Every CPU system
 * preallocates field_vat/field_vdp for its full atom count, so these members
 * are excluded from the identity that decides whether rebuilding would be
 * necessary. The exact SystemKey equality above remains the strict WARM gate. */
bool same_prepared_layout(const SystemKey& lhs, const SystemKey& rhs) {
  return lhs.atomic_numbers == rhs.atomic_numbers && lhs.molecular_charge == rhs.molecular_charge &&
         lhs.unpaired_electrons == rhs.unpaired_electrons &&
         lhs.spin_channels == rhs.spin_channels && lhs.point_count == rhs.point_count &&
         lhs.periodic_enabled == rhs.periodic_enabled && lhs.compute_flags == rhs.compute_flags &&
         lhs.native_periodic == rhs.native_periodic && lhs.cell == rhs.cell &&
         lhs.maximum_iterations == rhs.maximum_iterations &&
         lhs.charge_tolerance == rhs.charge_tolerance &&
         lhs.energy_tolerance == rhs.energy_tolerance &&
         lhs.electronic_temperature == rhs.electronic_temperature &&
         lhs.scc_mixer == rhs.scc_mixer && lhs.scc_mixer_history == rhs.scc_mixer_history &&
         lhs.scc_mixer_damping == rhs.scc_mixer_damping && lhs.determinism == rhs.determinism;
}

struct SystemOutput {
  xtbloom_status_t status = XTBLOOM_STATUS_EIGENSOLVER_FAILED;
  std::int32_t iterations = 0;
  std::uint8_t converged = 0u;
  double energy = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> forces;
  std::vector<double> atomic_charges;
  std::vector<double> point_forces;
  /* Per-system molecular dipole moment (three doubles, atomic units),
   * published when XTBLOOM_COMPUTE_DIPOLE_MOMENTS is requested. */
  std::array<double, 3> dipole_moments{0.0, 0.0, 0.0};
  /* Native-periodic dE/d(strain), row-major over the direct-cell rows. */
  std::array<double, 9> strain_derivatives{};

  void reset() noexcept {
    status = XTBLOOM_STATUS_EIGENSOLVER_FAILED;
    iterations = 0;
    converged = 0u;
    energy = std::numeric_limits<double>::quiet_NaN();
    /* clear retains the topology-sized capacity for steady-state calls. */
    forces.clear();
    atomic_charges.clear();
    point_forces.clear();
    dipole_moments = {0.0, 0.0, 0.0};
    strain_derivatives.fill(std::numeric_limits<double>::quiet_NaN());
  }
};

struct SystemInitialSccStateSlice {
  const double* qsh = nullptr;
  const double* dipole = nullptr;
  const double* quadrupole = nullptr;
};

struct SystemFirstStepObservation {
  std::vector<double> consumed_qsh;
  std::vector<double> consumed_qat;
  std::vector<double> consumed_dipole;
  std::vector<double> consumed_quadrupole;
  std::vector<double> first_hamiltonian;
  double first_residual_rms = std::numeric_limits<double>::quiet_NaN();
  double first_residual_max = std::numeric_limits<double>::quiet_NaN();
};

struct SystemExecution {
  explicit SystemExecution(SystemKey value, const MullikenKernelTable& kernels,
                           CpuPrecisionPolicy selected_precision)
      : key(std::move(value)), precision_policy(selected_precision), mulliken_kernels(kernels) {}

  SystemKey key;
  const CpuPrecisionPolicy precision_policy;
  std::vector<std::int64_t> atom_offsets{0, 0};
  std::vector<std::int64_t> point_offsets{0, 0};
  std::vector<double> molecular_charges;
  std::vector<std::int32_t> unpaired_electrons;
  std::vector<std::int32_t> spin_channels;

  BasisPlan basis;
  /* Auxiliary projection basis. It is constructed during topology setup and
   * its numerical cross overlaps are materialized only when an external-energy
   * callback is active. */
  BasisPlan projection_basis;
  IntegralPlan integrals;
  CoordinationPlan coordination;
  RepulsionPlan repulsion;
  H0Plan h0;
  WavefunctionLayout wavefunction_layout;
  ES2Plan es2;
  ES3Plan es3;
  AES2Plan aes2;
  MullikenKernelTable mulliken_kernels;
  MullikenPlan mulliken;
  EigensolverPlan eigensolver;
  SccMixerPlan mixer;
  SpinPolarizationPlan spin;
  D4Plan d4;
  bool d4_enabled = false;
  ExternalPointChargePlan external;
  PeriodicEmbeddingPlan periodic;
  /* Native ABI-v4 image plans are separate from the caller-owned b + A*q
   * embedding plan above. */
  PeriodicShortRangePlan native_topology;
  PeriodicIntegralPlan native_integrals;
  bool native_periodic = false;
  std::array<double, 9> native_cell{};
  AlignedBuffer native_topology_workspace_storage;
  PeriodicShortRangeWorkspace native_topology_workspace;
  PeriodicShortRangeGeometry native_topology_geometry;
  AlignedBuffer native_integral_workspace_storage;
  SccDriverPlan driver;

  /* Optional intra-system parallel dispatch for a single-system batch. Set by
   * the execution cache only when batch_size == 1, so the calling thread is
   * the sole pool user and the idle background workers can safely execute the
   * per-iteration chunked phases without reentrant pool use. A null executor
   * keeps the serial path exactly. */
  SccParallelExecutor parallel_executor;

  std::vector<double> positions;
  /* Full [atom, xyz, AO, AO] overlap derivative used by the local external energy
   * projection-force callback. Stock xTBloom only needs overlap itself and
   * therefore pays no extra cost when the callback is disabled. */
  std::vector<double> overlap_gradients;
  std::vector<double> projection_overlap;
  std::vector<double> projection_overlap_gradients;
  std::vector<double> point_positions;
  std::vector<double> point_charges;
  std::vector<double> point_hardnesses;
  std::vector<double> periodic_shifts;
  std::vector<double> periodic_response;

  std::vector<double> coordination_numbers;
  std::vector<double> overlap;
  std::vector<double> dipole_integrals;
  std::vector<double> quadrupole_integrals;
  std::vector<double> core_hamiltonian;
  AlignedBuffer integral_workspace;

  std::vector<double> es2_matrix;
  std::vector<double> es2_matrix_scratch;
  std::vector<double> es2_shell_scratch;
  std::vector<double> es2_batch_scratch;
  std::vector<double> es2_gradient_scratch;
  ES2Workspace es2_workspace;
  ES2GeometryCache es2_cache;

  std::vector<double> aes2_pairs;
  std::vector<double> aes2_pair_scratch;
  std::vector<double> aes2_potential_scratch;
  std::vector<double> aes2_batch_scratch;
  std::vector<double> aes2_gradient_scratch;
  std::vector<double> aes2_coordination_scratch;
  AES2Workspace aes2_workspace;
  AES2GeometryCache aes2_cache;

  AlignedBuffer d4_workspace_storage;
  D4Workspace d4_workspace;
  std::vector<double> d4_pairs;
  std::vector<double> d4_coordination;
  D4GeometryCache d4_cache;

  std::vector<double> explicit_point_shell_potential;

  AlignedBuffer wavefunction_storage;
  WavefunctionView wavefunction;
  AlignedBuffer overlap_cache_storage;
  EigensolverOverlapCache overlap_cache;
  AlignedBuffer eigensolver_workspace_storage;
  EigensolverWorkspace eigensolver_workspace;
  AlignedBuffer mixer_state_storage;
  SccMixerState mixer_state;
  AlignedBuffer driver_state_storage;
  SccDriverState driver_state;
  AlignedBuffer driver_workspace_storage;
  SccDriverWorkspace driver_workspace;
  SccDriverGeometryView geometry;

  /* The SCC geometry view is rebuilt for every inference. Keep the private
   * callback separately so refresh_geometry() can zero/rebind the view
   * without accidentally dropping the installed external energy evaluator. */
  ExternalEnergyCallback external_energy_callback = nullptr;
  void* external_energy_opaque = nullptr;

  /* An adaptive FP32 iteration is speculative until every SCC stage commits.
   * These context-owned buffers allow a post-eigensolver numerical failure to
   * restore the complete lane transaction and retry from the same state in
   * FP64 without a steady-state allocation. Default FP64 systems allocate no
   * retry storage. */
  AlignedBuffer adaptive_retry_wavefunction_storage;
  AlignedBuffer adaptive_retry_mixer_state_storage;
  AlignedBuffer adaptive_retry_driver_state_storage;

  std::vector<double> component_shell_potential;
  std::vector<double> scalar_shell_potential;
  std::vector<double> atomic_potential;
  std::vector<double> d4_atomic_potential;
  std::vector<double> periodic_atomic_potential;
  std::vector<double> dipole_potential;
  std::vector<double> quadrupole_potential;
  std::vector<double> periodic_energy;
  std::vector<xtbloom_status_t> periodic_status;

  /* Reusable numerical outputs for the native periodic SCC operators. These
   * buffers live beside the geometry cache rather than in the SCC driver's
   * generic workspace because the standalone Ewald/q-d-Q primitives also
   * publish fixed-density Cartesian/strain derivatives consumed by the force
   * boundary after SCC converges. */
  std::vector<double> native_ewald_matrix;
  std::vector<double> native_ewald_shell_potentials;
  std::vector<double> native_ewald_energies;
  std::vector<double> native_ewald_gradients;
  std::vector<double> native_ewald_strain_derivatives;
  std::vector<double> native_multipole_charge_dipole;
  std::vector<double> native_multipole_dipole_dipole;
  std::vector<double> native_multipole_charge_quadrupole;
  std::vector<double> native_multipole_charge_potentials;
  std::vector<double> native_multipole_dipole_potentials;
  std::vector<double> native_multipole_quadrupole_potentials;
  std::vector<double> native_multipole_energies;
  std::vector<double> native_multipole_gradients;
  std::vector<double> native_multipole_strain_derivatives;
  std::vector<double> native_multipole_coordination_adjoint;
  /* The stationary force composer needs a reusable atom-energy sink for the
   * periodic repulsion/ATM partitions and a cell-derivative scratch buffer.
   * These are separate from the published primitive outputs: repulsion and
   * ATM reuse the sink sequentially, while Ewald/multipole derivatives remain
   * intact until the force composition has consumed them. */
  std::vector<double> native_periodic_atom_energy_scratch;
  std::vector<double> native_periodic_strain_scratch;

  /* Uniform external electric field in atomic units. Presence is distinct from
   * the three values so an explicit zero block remains visible to WARM policy.
   * field_vat holds the per-atom scalar potential -E . r and field_vdp the
   * per-atom dipolar potential -E, both recomputed when positions change. */
  bool field_attached = false;
  std::array<double, 3> field{0.0, 0.0, 0.0};
  std::vector<double> field_vat;
  std::vector<double> field_vdp;

  std::vector<double> energy_scratch;
  std::vector<double> component_energy_scratch;
  std::vector<double> total_gradient;
  std::vector<double> component_gradient;
  std::vector<double> force_scratch;
  std::vector<double> point_force_scratch;
  std::vector<double> overlap_adjoint;
  std::vector<double> dipole_adjoint;
  std::vector<double> quadrupole_adjoint;
  std::vector<double> coordination_adjoint;
  std::vector<double> stationary_density;
  std::vector<double> stationary_energy_weighted_density;
  std::vector<double> stationary_spin_density;
  std::vector<double> packed_spin_shell_potential;
  std::vector<double> stationary_spin_shell_potential;
  std::vector<double> spin_energy_scratch;
  RestrictedGfn2ForceWorkspace force_workspace;

  std::uint64_t geometry_generation = 0u;

  /* Strict warm-start checkpoint. A clone of the fully converged wavefunction
   * (coefficients, eigenvalues, occupations, densities, and the qsh/qat/dipole/
   * quadrupole multipoles) taken after a successful inference so the next WARM
   * call can seed SCC from the converged electronic state instead of the SAD
   * guess. The clone is independent of the live wavefunction buffer, which the
   * next FRESH call rewrites with the SAD state. Warm consumption is gated by
   * the whole-batch identity check in the execution cache, so the flag only
   * fails closed against a stale or partial state within the same identity. */
  AlignedBuffer warm_checkpoint_wavefunction_storage;
  bool warm_checkpoint_valid = false;

  xtbloom_status_t build(std::string& error);
  xtbloom_status_t infer(const CpuLinearAlgebraBackend& backend, const double* input_positions,
                         const double* input_point_positions, const double* input_point_charges,
                         const double* input_point_hardnesses, const double* input_shifts,
                         const double* input_response, std::uint32_t compute_flags, bool warm_start,
                         SystemOutput& output, std::string& error,
                         const SystemInitialSccStateSlice* caller_initial_state = nullptr,
                         SystemFirstStepObservation* first_step_observation = nullptr);

  /* Steady-state host reservation: every persistent buffer this system owns.
   * Capacities are reported because repeated inference reuses them; the value
   * is topology- and spin-dependent but independent of the requested property
   * flags (all scratch is preallocated up front). */
  std::size_t resident_bytes() const noexcept;

  /* Update only numerical field state. This is noexcept and allocation-free,
   * which lets a fixed plan accept FRESH field changes without rebuilding its
   * topology-sized SystemExecution. */
  void set_field(bool attached, const std::array<double, 3>& value) noexcept {
    key.field_attached = attached;
    key.field = value;
    field_attached = attached;
    field = value;
  }

  void set_external_energy_callback(ExternalEnergyCallback callback, void* opaque) noexcept {
    external_energy_callback = callback;
    external_energy_opaque = opaque;
    geometry.external_energy_callback = callback;
    geometry.external_energy_opaque = opaque;
  }

 private:
  xtbloom_status_t refresh_geometry(
      const CpuLinearAlgebraBackend& backend, bool warm_start, bool need_force_derivatives,
      std::string& error, const SystemInitialSccStateSlice* caller_initial_state = nullptr);
  xtbloom_status_t run_scc(const CpuLinearAlgebraBackend& backend, bool warm_start,
                           std::string& error, bool caller_seeded = false,
                           SystemFirstStepObservation* first_step_observation = nullptr);
  xtbloom_status_t restore_caller_initial_state(const SystemInitialSccStateSlice& state,
                                                std::string& error);
  xtbloom_status_t restore_warm_checkpoint(std::string& error);
  xtbloom_status_t refresh_stationary_potentials(std::string& error);
};

xtbloom_status_t SystemExecution::build(std::string& error) {
  const std::int64_t atoms = static_cast<std::int64_t>(key.atomic_numbers.size());
  if (atoms <= 0) {
    error = "restricted CPU GFN2 system has no atoms";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  atom_offsets[1] = atoms;
  /* Molecular one-atom systems have no pair or ATM contribution, so their D4
   * plan can remain absent.  A native periodic one-atom cell is different:
   * translated self images are physical D4 pairs and contribute to both the
   * SCC potential and the cell derivative.  Keep the molecular zero-length
   * binding optimization while retaining the periodic self-image path. */
  d4_enabled = key.native_periodic || atoms > 1;
  point_offsets[1] = key.point_count;
  molecular_charges = {key.molecular_charge};
  unpaired_electrons = {key.unpaired_electrons};
  spin_channels = {key.spin_channels};

  xtbloom_status_t status =
      make_basis_plan(1, atoms, atom_offsets.data(), key.atomic_numbers.data(), basis, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  /* Stock GFN2 requests never consult the 108-AO/atom auxiliary projection
   * basis; build it eagerly only when an external-energy callback is already
   * installed (including plan setup), and lazily in refresh_geometry if a
   * callback is attached later to a dynamic context. */
  if (external_energy_callback != nullptr) {
    status = make_external_projection_basis(atoms, projection_basis, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  status = make_integral_plan(basis, integrals, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_coordination_plan(1, atoms, atom_offsets.data(), key.atomic_numbers.data(),
                                  coordination, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_repulsion_plan(1, atoms, atom_offsets.data(), key.atomic_numbers.data(), repulsion,
                               error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_h0_plan(basis, integrals, key.atomic_numbers.data(), h0, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_wavefunction_layout(basis, key.atomic_numbers.data(), molecular_charges.data(),
                                    unpaired_electrons.data(), spin_channels.data(),
                                    wavefunction_layout, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_es2_plan(basis, key.atomic_numbers.data(), es2, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_es3_plan(basis, key.atomic_numbers.data(), es3, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_aes2_plan(basis, key.atomic_numbers.data(), aes2, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status =
      make_mulliken_plan(basis, integrals, wavefunction_layout, mulliken_kernels, mulliken, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  const bool adaptive_workspace =
      precision_policy == CpuPrecisionPolicy::kAdaptive &&
      static_cast<std::uint64_t>(key.maximum_iterations) >= kMinimumAdaptiveIterationBudget;
  status =
      make_eigensolver_plan(wavefunction_layout, eigensolver, error, 1.0e-12, adaptive_workspace);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_scc_mixer_plan(wavefunction_layout, key.scc_mixer_history, key.scc_mixer_damping,
                               key.charge_tolerance, key.charge_tolerance, mixer, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = make_spin_polarization_plan(basis, wavefunction_layout, spin, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  if (d4_enabled) {
    status = make_d4_plan(1, atoms, atom_offsets.data(), key.atomic_numbers.data(), d4, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  status = make_external_point_charge_plan(basis, key.atomic_numbers.data(), key.point_count,
                                           key.point_count == 0 ? nullptr : point_offsets.data(),
                                           external, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  if (key.periodic_enabled) {
    status = make_periodic_embedding_plan(1, atoms, atom_offsets.data(), periodic, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  native_periodic = key.native_periodic;
  native_cell = key.cell;
  if (native_periodic) {
    status = make_periodic_short_range_plan(1, atoms, atom_offsets.data(), native_cell.data(),
                                            native_topology, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status =
        make_periodic_integral_plan(basis, integrals, native_topology, native_integrals, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  status = make_scc_driver_plan(
      wavefunction_layout, mulliken, es2, es3, aes2, eigensolver, mixer, d4_enabled ? &d4 : nullptr,
      key.periodic_enabled ? &periodic : nullptr, native_periodic ? &native_topology : nullptr,
      static_cast<std::uint64_t>(key.maximum_iterations), key.electronic_temperature,
      key.energy_tolerance, driver, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  const std::size_t atom_count = static_cast<std::size_t>(atoms);
  const std::size_t point_count = static_cast<std::size_t>(key.point_count);
  const std::size_t shells = static_cast<std::size_t>(basis.total_shells);
  const std::size_t matrix = static_cast<std::size_t>(integrals.total_matrix_elements);
  positions.resize(3u * atom_count);
  point_positions.resize(3u * point_count);
  point_charges.resize(point_count);
  point_hardnesses.resize(point_count);
  periodic_shifts.assign(atom_count, 0.0);
  periodic_response.assign(atom_count * atom_count, 0.0);
  coordination_numbers.resize(atom_count);
  overlap.resize(matrix);
  /* The full AO-overlap derivative is a private external energy export. Allocate it
   * lazily in refresh_geometry only while a callback is installed so stock
   * xTBloom requests retain their original memory and arithmetic footprint. */
  overlap_gradients.clear();
  /* Projection matrices are sized lazily in refresh_geometry once a callback
   * is known to be active; stock xTBloom pays no O(nao*nproj) allocation. */
  dipole_integrals.resize(3u * matrix);
  quadrupole_integrals.resize(6u * matrix);
  core_hamiltonian.resize(matrix);
  field_attached = key.field_attached;
  field = key.field;
  field_vat.resize(atom_count);
  field_vdp.resize(3u * atom_count);
  status =
      allocate(integral_workspace, integrals.workspace_size_bytes, "integral workspace", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  if (native_periodic) {
    status = allocate(native_topology_workspace_storage, native_topology.workspace_size_bytes(),
                      "periodic topology workspace", error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = bind_periodic_short_range_workspace(
        native_topology, native_topology_workspace_storage.data(),
        native_topology_workspace_storage.size(), native_topology_workspace, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = allocate(native_integral_workspace_storage, native_integrals.workspace_size_bytes(),
                      "periodic integral workspace", error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }

  es2_matrix.resize(static_cast<std::size_t>(es2.total_matrix_elements()));
  es2_matrix_scratch.resize(es2_matrix.size());
  es2_shell_scratch.resize(shells);
  es2_batch_scratch.resize(1u);
  es2_gradient_scratch.resize(3u * atom_count);
  es2_workspace = {es2_matrix_scratch.data(),   es2.total_matrix_elements(),
                   es2_shell_scratch.data(),    es2.total_shells(),
                   es2_batch_scratch.data(),    1,
                   es2_gradient_scratch.data(), atoms * 3};

  aes2_pairs.resize(static_cast<std::size_t>(aes2.pair_data_elements()));
  aes2_pair_scratch.resize(aes2_pairs.size());
  aes2_potential_scratch.resize(static_cast<std::size_t>(aes2.potential_scratch_elements()));
  aes2_batch_scratch.resize(1u);
  aes2_gradient_scratch.resize(3u * atom_count);
  aes2_coordination_scratch.resize(atom_count);
  aes2_workspace = {aes2_pair_scratch.data(),         aes2.pair_data_elements(),
                    aes2_potential_scratch.data(),    aes2.potential_scratch_elements(),
                    aes2_batch_scratch.data(),        1,
                    aes2_gradient_scratch.data(),     atoms * 3,
                    aes2_coordination_scratch.data(), atoms};

  if (d4_enabled) {
    status = allocate(d4_workspace_storage, d4.workspace_size_bytes(), "D4 workspace", error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = bind_d4_workspace(d4, d4_workspace_storage.data(), d4_workspace_storage.size(),
                               d4_workspace, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    d4_pairs.resize(static_cast<std::size_t>(d4.total_pairs()) * kD4PairDataElements);
    d4_coordination.resize(atom_count);
  }
  explicit_point_shell_potential.resize(shells);

  status = allocate(wavefunction_storage, wavefunction_layout.workspace_size_bytes,
                    "wavefunction state", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = allocate(warm_checkpoint_wavefunction_storage, wavefunction_layout.workspace_size_bytes,
                    "warm-start wavefunction checkpoint", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = allocate(overlap_cache_storage, eigensolver.overlap_cache_size_bytes(), "overlap cache",
                    error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = allocate(eigensolver_workspace_storage, eigensolver.workspace_size_bytes(),
                    "eigensolver workspace", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = allocate(mixer_state_storage, mixer.state_size_bytes(), "SCC mixer state", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = allocate(driver_state_storage, driver.state_size_bytes(), "SCC driver state", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = allocate(driver_workspace_storage, driver.workspace_size_bytes(), "SCC driver workspace",
                    error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  if (adaptive_workspace) {
    status = allocate(adaptive_retry_wavefunction_storage, wavefunction_layout.workspace_size_bytes,
                      "adaptive retry wavefunction checkpoint", error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = allocate(adaptive_retry_mixer_state_storage, mixer.state_size_bytes(),
                      "adaptive retry mixer checkpoint", error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = allocate(adaptive_retry_driver_state_storage, driver.state_size_bytes(),
                      "adaptive retry driver checkpoint", error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }

  status = bind_wavefunction_view(wavefunction_layout, wavefunction_storage.data(),
                                  wavefunction_storage.size(), wavefunction, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = bind_eigensolver_overlap_cache(eigensolver, overlap_cache_storage.data(),
                                          overlap_cache_storage.size(), overlap_cache, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = bind_eigensolver_workspace(eigensolver, eigensolver_workspace_storage.data(),
                                      eigensolver_workspace_storage.size(), eigensolver_workspace,
                                      error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = bind_scc_mixer_state(mixer, mixer_state_storage.data(), mixer_state_storage.size(),
                                mixer_state, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = bind_scc_driver_state(driver, driver_state_storage.data(), driver_state_storage.size(),
                                 driver_state, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = bind_scc_driver_workspace(driver, driver_workspace_storage.data(),
                                     driver_workspace_storage.size(), driver_workspace, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  component_shell_potential.resize(shells);
  scalar_shell_potential.resize(shells);
  atomic_potential.resize(atom_count);
  d4_atomic_potential.resize(atom_count);
  periodic_atomic_potential.resize(atom_count);
  dipole_potential.resize(3u * atom_count);
  quadrupole_potential.resize(6u * atom_count);
  periodic_energy.resize(1u);
  periodic_status.resize(1u);
  if (native_periodic) {
    const std::size_t atom_pair_count = atom_count * atom_count;
    /* Periodic Ewald is shell-resolved, unlike the AO-sized one-electron
     * integral plan used by the H0/overlap path.  Hydrogen happens to have
     * one AO per shell, so using `matrix` here hid the mismatch until a
     * multi-shell atom such as He reached the native validation gate. */
    const auto* native_ewald = driver.native_ewald_plan();
    if (native_ewald == nullptr) {
      error = "native periodic Ewald plan was not created for a native cell";
      return XTBLOOM_STATUS_INTERNAL_ERROR;
    }
    native_ewald_matrix.resize(static_cast<std::size_t>(native_ewald->total_matrix_elements()));
    native_ewald_shell_potentials.resize(shells);
    native_ewald_energies.resize(1u);
    native_ewald_gradients.resize(3u * atom_count);
    native_ewald_strain_derivatives.resize(9u);
    native_multipole_charge_dipole.resize(3u * atom_pair_count);
    native_multipole_dipole_dipole.resize(9u * atom_pair_count);
    native_multipole_charge_quadrupole.resize(6u * atom_pair_count);
    native_multipole_charge_potentials.resize(atom_count);
    native_multipole_dipole_potentials.resize(3u * atom_count);
    native_multipole_quadrupole_potentials.resize(6u * atom_count);
    native_multipole_energies.resize(1u);
    native_multipole_gradients.resize(3u * atom_count);
    native_multipole_strain_derivatives.resize(9u);
    native_multipole_coordination_adjoint.resize(atom_count);
    native_periodic_atom_energy_scratch.resize(atom_count);
    native_periodic_strain_scratch.resize(9u);
  }

  energy_scratch.resize(1u);
  component_energy_scratch.resize(1u);
  total_gradient.resize(3u * atom_count);
  component_gradient.resize(3u * atom_count);
  force_scratch.resize(3u * atom_count);
  point_force_scratch.resize(3u * point_count);
  overlap_adjoint.resize(matrix);
  dipole_adjoint.resize(3u * matrix);
  quadrupole_adjoint.resize(6u * matrix);
  coordination_adjoint.resize(atom_count);
  stationary_density.resize(matrix);
  stationary_energy_weighted_density.resize(matrix);
  stationary_spin_density.resize(key.spin_channels == 2 ? matrix : 0u);
  packed_spin_shell_potential.resize(
      key.spin_channels == 2 ? static_cast<std::size_t>(wavefunction_layout.qsh.element_count)
                             : 0u);
  stationary_spin_shell_potential.resize(key.spin_channels == 2 ? shells : 0u);
  spin_energy_scratch.resize(key.spin_channels == 2 ? 1u : 0u);
  force_workspace = {
      energy_scratch.data(),
      component_energy_scratch.data(),
      1,
      total_gradient.data(),
      component_gradient.data(),
      force_scratch.data(),
      atoms * 3,
      overlap_adjoint.data(),
      static_cast<std::int64_t>(overlap_adjoint.size()),
      dipole_adjoint.data(),
      static_cast<std::int64_t>(dipole_adjoint.size()),
      quadrupole_adjoint.data(),
      static_cast<std::int64_t>(quadrupole_adjoint.size()),
      coordination_adjoint.data(),
      atoms,
      point_force_scratch.empty() ? nullptr : point_force_scratch.data(),
      static_cast<std::int64_t>(point_force_scratch.size()),
      integral_workspace.data(),
      integral_workspace.size(),
      es2_workspace,
      aes2_workspace,
      d4_workspace,
  };
  force_workspace.periodic_atom_energy_scratch =
      native_periodic ? native_periodic_atom_energy_scratch.data() : nullptr;
  force_workspace.periodic_atom_energy_elements =
      native_periodic ? static_cast<std::int64_t>(native_periodic_atom_energy_scratch.size()) : 0;
  force_workspace.periodic_strain_scratch =
      native_periodic ? native_periodic_strain_scratch.data() : nullptr;
  force_workspace.periodic_strain_elements =
      native_periodic ? static_cast<std::int64_t>(native_periodic_strain_scratch.size()) : 0;
  error.clear();
  return XTBLOOM_STATUS_SUCCESS;
}

namespace {

template <typename T>
std::size_t vector_bytes(const std::vector<T>& values) noexcept {
  return values.capacity() * sizeof(T);
}

std::size_t sum_double_vectors(std::initializer_list<const std::vector<double>*> vectors) noexcept {
  std::size_t total = 0u;
  for (const std::vector<double>* vector : vectors) {
    total += vector_bytes(*vector);
  }
  return total;
}

}  // namespace

std::size_t SystemExecution::resident_bytes() const noexcept {
  const std::size_t small_vectors = vector_bytes(key.atomic_numbers) + vector_bytes(atom_offsets) +
                                    vector_bytes(point_offsets) + vector_bytes(molecular_charges) +
                                    vector_bytes(unpaired_electrons) + vector_bytes(spin_channels) +
                                    vector_bytes(periodic_status);
  const std::size_t basis_plan_vectors = common::basis_plan_resident_bytes(basis) +
                                         common::basis_plan_resident_bytes(projection_basis);
  const std::size_t direct_plan_vectors =
      basis_plan_vectors + vector_bytes(integrals.matrix_offsets) +
      vector_bytes(coordination.atom_offsets) + vector_bytes(coordination.covalent_radius) +
      vector_bytes(repulsion.atom_offsets) + vector_bytes(repulsion.sqrt_alpha) +
      vector_bytes(repulsion.effective_charge) + vector_bytes(repulsion.light_element) +
      vector_bytes(h0.atom_offsets) + vector_bytes(h0.batch_shell_offsets) +
      vector_bytes(h0.batch_orbital_offsets) + vector_bytes(h0.matrix_offsets) +
      vector_bytes(h0.shell_pair_offsets) + vector_bytes(h0.atomic_radii) +
      vector_bytes(h0.shell_levels) + vector_bytes(h0.shell_coordination_scale) +
      vector_bytes(h0.shell_polynomial) + vector_bytes(h0.shell_pair_scale) +
      vector_bytes(es3.batch_shell_offsets) + vector_bytes(es3.shell_gamma3) +
      vector_bytes(spin.atom_offsets) + vector_bytes(spin.batch_shell_offsets) +
      vector_bytes(spin.atom_shell_offsets) + vector_bytes(spin.shell_population_offsets) +
      vector_bytes(spin.spin_channels) + vector_bytes(spin.coupling_offsets) +
      vector_bytes(spin.coupling_matrices) + vector_bytes(external.atom_offsets) +
      vector_bytes(external.batch_shell_offsets) + vector_bytes(external.point_charge_offsets) +
      vector_bytes(external.shell_to_atom) + vector_bytes(external.shell_hardness);
  const std::size_t wavefunction_plan_vectors =
      vector_bytes(wavefunction_layout.atom_offsets) +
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
  const std::size_t opaque_plan_storage = es2.resident_bytes() + aes2.resident_bytes() +
                                          mulliken.resident_bytes() + eigensolver.resident_bytes() +
                                          mixer.resident_bytes() + d4.resident_bytes() +
                                          periodic.resident_bytes() + driver.resident_bytes();
  const std::size_t planar_vectors = sum_double_vectors({
      &positions,
      &point_positions,
      &point_charges,
      &point_hardnesses,
      &periodic_shifts,
      &periodic_response,
      &coordination_numbers,
      &overlap,
      &overlap_gradients,
      &projection_overlap,
      &projection_overlap_gradients,
      &dipole_integrals,
      &quadrupole_integrals,
      &core_hamiltonian,
      &field_vat,
      &field_vdp,
      &es2_matrix,
      &es2_matrix_scratch,
      &es2_shell_scratch,
      &es2_batch_scratch,
      &es2_gradient_scratch,
      &aes2_pairs,
      &aes2_pair_scratch,
      &aes2_potential_scratch,
      &aes2_batch_scratch,
      &aes2_gradient_scratch,
      &aes2_coordination_scratch,
      &d4_pairs,
      &d4_coordination,
      &explicit_point_shell_potential,
      &component_shell_potential,
      &scalar_shell_potential,
      &atomic_potential,
      &d4_atomic_potential,
      &periodic_atomic_potential,
      &dipole_potential,
      &quadrupole_potential,
      &periodic_energy,
      &energy_scratch,
      &component_energy_scratch,
      &native_ewald_matrix,
      &native_ewald_shell_potentials,
      &native_ewald_energies,
      &native_ewald_gradients,
      &native_ewald_strain_derivatives,
      &native_multipole_charge_dipole,
      &native_multipole_dipole_dipole,
      &native_multipole_charge_quadrupole,
      &native_multipole_charge_potentials,
      &native_multipole_dipole_potentials,
      &native_multipole_quadrupole_potentials,
      &native_multipole_energies,
      &native_multipole_gradients,
      &native_multipole_strain_derivatives,
      &native_multipole_coordination_adjoint,
      &native_periodic_atom_energy_scratch,
      &native_periodic_strain_scratch,
      &total_gradient,
      &component_gradient,
      &force_scratch,
      &point_force_scratch,
      &overlap_adjoint,
      &dipole_adjoint,
      &quadrupole_adjoint,
      &coordination_adjoint,
      &stationary_density,
      &stationary_energy_weighted_density,
      &stationary_spin_density,
      &packed_spin_shell_potential,
      &stationary_spin_shell_potential,
      &spin_energy_scratch,
  });
  const std::size_t aligned_buffers =
      integral_workspace.size() + d4_workspace_storage.size() + wavefunction_storage.size() +
      warm_checkpoint_wavefunction_storage.size() + overlap_cache_storage.size() +
      eigensolver_workspace_storage.size() + mixer_state_storage.size() +
      driver_state_storage.size() + driver_workspace_storage.size() +
      native_topology_workspace_storage.size() + native_integral_workspace_storage.size() +
      adaptive_retry_wavefunction_storage.size() + adaptive_retry_mixer_state_storage.size() +
      adaptive_retry_driver_state_storage.size();
  return small_vectors + direct_plan_vectors + wavefunction_plan_vectors + opaque_plan_storage +
         planar_vectors + aligned_buffers;
}

xtbloom_status_t SystemExecution::refresh_geometry(
    const CpuLinearAlgebraBackend& backend, bool warm_start, bool need_force_derivatives,
    std::string& error, const SystemInitialSccStateSlice* caller_initial_state) {
  ++geometry_generation;
  if (geometry_generation == 0u) {
    geometry_generation = 1u;
  }
  xtbloom_status_t status = XTBLOOM_STATUS_SUCCESS;
  if (native_periodic) {
    status = update_periodic_short_range_geometry_cpu(
        native_topology, positions.data(), geometry_generation, native_topology_workspace,
        native_topology_geometry, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    /* Native XYZ systems use the image-complete coordination topology for
     * both periodic H0 and AES2.  The molecular coordination cache omits
     * translated neighbours and would therefore make periodic SCC depend on
     * the arbitrary central-cell representation. */
    status = evaluate_periodic_coordination_cpu(
        coordination, native_topology, native_topology_geometry, coordination_numbers.data(),
        native_topology_workspace, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    if (d4_enabled) {
      /* D4 has its own coordination cutoff and reference response.  Keep its
       * CN vector separate from the H0/AES2 vector because the two kernels do
       * not share a cutoff or element weighting convention. */
      status = evaluate_periodic_d4_coordination_cpu(d4, native_topology, native_topology_geometry,
                                                     d4_coordination.data(),
                                                     native_topology_workspace, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    }
    status = evaluate_periodic_integrals_h0_cpu(
        basis, integrals, h0, native_integrals, native_topology, native_topology_geometry,
        native_topology_workspace, coordination_numbers.data(), overlap.data(),
        dipole_integrals.data(), quadrupole_integrals.data(), core_hamiltonian.data(),
        native_integral_workspace_storage.data(), native_integral_workspace_storage.size(), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  } else {
    /* Molecular SCC and the stationary force composer both consume the
     * geometry-dependent coordination numbers.  Native periodic requests
     * obtain them from the image topology above; the molecular path must
     * refresh the ordinary finite-system cache on every geometry change. */
    status = evaluate_coordination_cpu(coordination, positions.data(), coordination_numbers.data(),
                                       error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = evaluate_overlap_cpu(basis, integrals, positions.data(), overlap.data(),
                                  integral_workspace.data(), integral_workspace.size(), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = evaluate_multipole_cpu(basis, integrals, positions.data(), dipole_integrals.data(),
                                    quadrupole_integrals.data(), integral_workspace.data(),
                                    integral_workspace.size(), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    status = evaluate_h0_cpu(basis, integrals, h0, positions.data(), coordination_numbers.data(),
                             overlap.data(), core_hamiltonian.data(), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  /* Projection data are independent of whether the baseline integrals were
   * assembled by the molecular or native-periodic path above. */
  if (external_energy_callback != nullptr) {
    if (projection_basis.total_atoms != basis.total_atoms) {
      status = make_external_projection_basis(basis.total_atoms, projection_basis, error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    }
    const std::size_t atom_count = static_cast<std::size_t>(basis.total_atoms);
    const std::size_t native_orbitals = static_cast<std::size_t>(basis.total_orbitals);
    const std::size_t projection_orbitals =
        static_cast<std::size_t>(projection_basis.total_orbitals);
    if (native_orbitals > std::numeric_limits<std::size_t>::max() / projection_orbitals) {
      error = "external energy projection-overlap dimensions exceed host limits";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    const std::size_t projection_matrix = native_orbitals * projection_orbitals;
    try {
      projection_overlap.resize(projection_matrix);
    } catch (const std::bad_alloc&) {
      error = "failed to allocate external energy projection overlap storage";
      return XTBLOOM_STATUS_ALLOCATION_FAILED;
    } catch (const std::length_error&) {
      error = "external energy projection overlap storage exceeds host container limits";
      return XTBLOOM_STATUS_ALLOCATION_FAILED;
    }
    status = evaluate_cross_overlap_system_cpu(
        basis, projection_basis, positions.data(), positions.data(), projection_overlap.data(),
        integral_workspace.data(), integral_workspace.size(), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;

    if (need_force_derivatives) {
      const std::size_t matrix_elements = static_cast<std::size_t>(integrals.total_matrix_elements);
      if (atom_count > std::numeric_limits<std::size_t>::max() / 3u ||
          matrix_elements > std::numeric_limits<std::size_t>::max() / (3u * atom_count) ||
          projection_matrix > std::numeric_limits<std::size_t>::max() / (3u * atom_count)) {
        error = "external energy overlap-gradient dimensions exceed host limits";
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
      try {
        overlap_gradients.resize(3u * atom_count * matrix_elements);
        projection_overlap_gradients.resize(3u * atom_count * projection_matrix);
      } catch (const std::bad_alloc&) {
        error = "failed to allocate external energy overlap derivative storage";
        return XTBLOOM_STATUS_ALLOCATION_FAILED;
      } catch (const std::length_error&) {
        error = "external energy overlap derivative storage exceeds host container limits";
        return XTBLOOM_STATUS_ALLOCATION_FAILED;
      }
      status = evaluate_overlap_gradient_system_cpu(
          basis, integrals, positions.data(), overlap_gradients.data(), integral_workspace.data(),
          integral_workspace.size(), error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = evaluate_cross_overlap_gradient_system_cpu(
          basis, projection_basis, positions.data(), positions.data(),
          projection_overlap_gradients.data(), integral_workspace.data(), integral_workspace.size(),
          error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    } else {
      /* Do not expose derivatives from a previous force request. clear()
       * preserves capacity for a later force call while keeping this refresh
       * allocation-free and its callback view explicitly empty. */
      overlap_gradients.clear();
      projection_overlap_gradients.clear();
    }
  } else {
    /* Keep any previously reserved capacity but expose empty callback data
     * when the evaluator is disabled. */
    overlap_gradients.clear();
    projection_overlap_gradients.clear();
    projection_overlap.clear();
  }
  status =
      update_es2_geometry_cache_cpu(es2, positions.data(), geometry_generation, es2_matrix.data(),
                                    es2_matrix.size(), es2_workspace, es2_cache, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = update_aes2_geometry_cache_cpu(aes2, positions.data(), coordination_numbers.data(),
                                          geometry_generation, aes2_pairs.data(), aes2_pairs.size(),
                                          aes2_workspace, aes2_cache, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  if (d4_enabled && !native_periodic) {
    status = update_d4_geometry_cache_cpu(d4, positions.data(), geometry_generation,
                                          d4_pairs.data(), d4_pairs.size(), d4_coordination.data(),
                                          d4_coordination.size(), d4_workspace, d4_cache, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  status = evaluate_external_point_charge_potential_cpu(
      external, positions.data(), point_positions.empty() ? nullptr : point_positions.data(),
      point_charges.empty() ? nullptr : point_charges.data(),
      point_hardnesses.empty() ? nullptr : point_hardnesses.data(),
      explicit_point_shell_potential.data(), error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = factor_overlap_cpu(eigensolver, overlap.data(), geometry_generation, backend,
                              eigensolver_workspace, overlap_cache, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  if (caller_initial_state != nullptr) {
    status = restore_caller_initial_state(*caller_initial_state, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  } else if (warm_start) {
    status = restore_warm_checkpoint(error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  } else {
    status = initialize_sad_multipole_state(wavefunction_layout, wavefunction, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  status = initialize_scc_driver_state_cpu(driver, wavefunction, mixer_state, driver_state, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  geometry = {};
  geometry.h0 = core_hamiltonian.data();
  geometry.h0_elements = integrals.total_matrix_elements;
  geometry.integrals = {overlap.data(), dipole_integrals.data(), quadrupole_integrals.data(),
                        integrals.total_matrix_elements, mulliken.identity()};
  geometry.positions = positions.data();
  geometry.positions_elements = static_cast<std::int64_t>(positions.size());
  geometry.external_energy_force_derivatives =
      external_energy_callback != nullptr && need_force_derivatives;
  if (external_energy_callback != nullptr) {
    /* The auxiliary basis and cross-overlap feed every callback phase;
     * only their coordinate Jacobian is force-specific. */
    geometry.projection_basis = &projection_basis;
    geometry.projection_overlap = projection_overlap.data();
    geometry.projection_overlap_elements = static_cast<std::int64_t>(projection_overlap.size());
  }
  if (geometry.external_energy_force_derivatives) {
    geometry.overlap_gradient = overlap_gradients.data();
    geometry.overlap_gradient_elements = static_cast<std::int64_t>(overlap_gradients.size());
    geometry.projection_overlap_gradient = projection_overlap_gradients.data();
    geometry.projection_overlap_gradient_elements =
        static_cast<std::int64_t>(projection_overlap_gradients.size());
  }
  geometry.external_energy_callback = external_energy_callback;
  geometry.external_energy_opaque = external_energy_opaque;
  geometry.es2_cache = es2_cache;
  geometry.aes2_cache = aes2_cache;
  if (d4_enabled) {
    geometry.d4_cache = d4_cache;
  }
  geometry.geometry_generation = geometry_generation;
  if (key.point_count != 0) {
    geometry.explicit_point_charge_shell_potential = explicit_point_shell_potential.data();
    geometry.explicit_point_charge_shell_elements = wavefunction_layout.total_shells;
  }
  if (key.periodic_enabled) {
    geometry.periodic_shifts = periodic_shifts.data();
    geometry.periodic_shift_elements = static_cast<std::int64_t>(periodic_shifts.size());
    geometry.periodic_response_matrices = periodic_response.data();
    geometry.periodic_response_elements = static_cast<std::int64_t>(periodic_response.size());
    geometry.periodic_embedding_generation = geometry_generation;
    geometry.periodic_plan_identity = periodic.identity();
  }
  if (native_periodic) {
    geometry.native_positions = positions.data();
    geometry.native_position_elements = static_cast<std::int64_t>(positions.size());
    geometry.native_coordination_numbers = coordination_numbers.data();
    geometry.native_coordination_elements = static_cast<std::int64_t>(coordination_numbers.size());
    geometry.native_topology_identity = native_topology.identity();
    geometry.native_topology_geometry = &native_topology_geometry;
    geometry.native_topology_workspace = &native_topology_workspace;
    geometry.native_ewald_matrix = native_ewald_matrix.data();
    geometry.native_ewald_matrix_elements = static_cast<std::int64_t>(native_ewald_matrix.size());
    geometry.native_ewald_shell_potentials = native_ewald_shell_potentials.data();
    geometry.native_ewald_shell_elements =
        static_cast<std::int64_t>(native_ewald_shell_potentials.size());
    geometry.native_ewald_energies = native_ewald_energies.data();
    geometry.native_ewald_energy_elements = static_cast<std::int64_t>(native_ewald_energies.size());
    geometry.native_ewald_gradients = native_ewald_gradients.data();
    geometry.native_ewald_gradient_elements =
        static_cast<std::int64_t>(native_ewald_gradients.size());
    geometry.native_ewald_strain_derivatives = native_ewald_strain_derivatives.data();
    geometry.native_ewald_strain_elements =
        static_cast<std::int64_t>(native_ewald_strain_derivatives.size());
    geometry.native_multipole_charge_dipole = native_multipole_charge_dipole.data();
    geometry.native_multipole_charge_dipole_elements =
        static_cast<std::int64_t>(native_multipole_charge_dipole.size());
    geometry.native_multipole_dipole_dipole = native_multipole_dipole_dipole.data();
    geometry.native_multipole_dipole_dipole_elements =
        static_cast<std::int64_t>(native_multipole_dipole_dipole.size());
    geometry.native_multipole_charge_quadrupole = native_multipole_charge_quadrupole.data();
    geometry.native_multipole_charge_quadrupole_elements =
        static_cast<std::int64_t>(native_multipole_charge_quadrupole.size());
    geometry.native_multipole_charge_potentials = native_multipole_charge_potentials.data();
    geometry.native_multipole_charge_potential_elements =
        static_cast<std::int64_t>(native_multipole_charge_potentials.size());
    geometry.native_multipole_dipole_potentials = native_multipole_dipole_potentials.data();
    geometry.native_multipole_dipole_potential_elements =
        static_cast<std::int64_t>(native_multipole_dipole_potentials.size());
    geometry.native_multipole_quadrupole_potentials = native_multipole_quadrupole_potentials.data();
    geometry.native_multipole_quadrupole_potential_elements =
        static_cast<std::int64_t>(native_multipole_quadrupole_potentials.size());
    geometry.native_multipole_energies = native_multipole_energies.data();
    geometry.native_multipole_energy_elements =
        static_cast<std::int64_t>(native_multipole_energies.size());
    geometry.native_multipole_gradients = native_multipole_gradients.data();
    geometry.native_multipole_gradient_elements =
        static_cast<std::int64_t>(native_multipole_gradients.size());
    geometry.native_multipole_strain_derivatives = native_multipole_strain_derivatives.data();
    geometry.native_multipole_strain_elements =
        static_cast<std::int64_t>(native_multipole_strain_derivatives.size());
    geometry.native_multipole_coordination_adjoint = native_multipole_coordination_adjoint.data();
    geometry.native_multipole_coordination_elements =
        static_cast<std::int64_t>(native_multipole_coordination_adjoint.size());
    if (d4_enabled) {
      geometry.native_d4_coordination_numbers = d4_coordination.data();
      geometry.native_d4_coordination_elements = static_cast<std::int64_t>(d4_coordination.size());
      geometry.native_d4_geometry_generation = geometry_generation;
    }
  }
  if (field_attached) {
    /* vat_i = -E . r_i and vdp_alpha = -E_alpha, matching the released
     * electric-field block contract and the tblite field potential. The field
     * is uniform, so the dipolar potential is identical on every atom. */
    for (std::size_t atom = 0; atom < field_vat.size(); ++atom) {
      const double* r = positions.data() + 3u * atom;
      field_vat[atom] = -(field[0] * r[0] + field[1] * r[1] + field[2] * r[2]);
      field_vdp[3u * atom + 0u] = -field[0];
      field_vdp[3u * atom + 1u] = -field[1];
      field_vdp[3u * atom + 2u] = -field[2];
    }
    geometry.field_atomic_potential = field_vat.data();
    geometry.field_atomic_potential_elements = static_cast<std::int64_t>(field_vat.size());
    geometry.field_dipole_potential = field_vdp.data();
    geometry.field_dipole_potential_elements = static_cast<std::int64_t>(field_vdp.size());
  }
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t SystemExecution::restore_caller_initial_state(
    const SystemInitialSccStateSlice& state, std::string& error) {
  if (state.qsh == nullptr || state.dipole == nullptr || state.quadrupole == nullptr) {
    error = "caller GFN2 SCC initial-state slice pointers must not be NULL";
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }
  std::memset(wavefunction_storage.data(), 0, wavefunction_storage.size());
  const std::size_t qsh_elements = static_cast<std::size_t>(wavefunction_layout.qsh.element_count);
  const std::size_t qat_elements = static_cast<std::size_t>(wavefunction_layout.qat.element_count);
  const std::size_t dipole_elements =
      static_cast<std::size_t>(wavefunction_layout.dipole.element_count);
  const std::size_t quadrupole_elements =
      static_cast<std::size_t>(wavefunction_layout.quadrupole.element_count);
  std::copy_n(state.qsh, qsh_elements, wavefunction.qsh);
  std::copy_n(state.dipole, dipole_elements, wavefunction.dipole);
  std::copy_n(state.quadrupole, quadrupole_elements, wavefunction.quadrupole);
  std::fill_n(wavefunction.qat, qat_elements, 0.0);

  const std::size_t atoms = static_cast<std::size_t>(wavefunction_layout.total_atoms);
  const std::size_t shells = static_cast<std::size_t>(wavefunction_layout.total_shells);
  const std::int32_t channels = wavefunction_layout.spin_channels[0];
  for (std::int32_t channel = 0; channel < channels; ++channel) {
    for (std::size_t shell = 0u; shell < shells; ++shell) {
      const std::size_t atom = static_cast<std::size_t>(basis.shell_to_atom[shell]);
      const double qsh_val = wavefunction.qsh[static_cast<std::size_t>(channel) * shells + shell];
      double& qat_val = wavefunction.qat[static_cast<std::size_t>(channel) * atoms + atom];
      qat_val += qsh_val;
      if (!std::isfinite(qat_val)) {
        error = "caller GFN2 SCC initial shell-charge reduction overflowed";
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
    }
  }
  error.clear();
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t SystemExecution::restore_warm_checkpoint(std::string& error) {
  /* The whole-batch identity gate in the execution cache runs before this
   * system is dispatched, so a missing checkpoint here is an internal
   * inconsistency rather than a caller policy error. Fail closed. */
  if (!warm_checkpoint_valid || warm_checkpoint_wavefunction_storage.data() == nullptr) {
    error = "CPU WARM SCC start found no compatible converged checkpoint in the retained system";
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }
  std::memcpy(wavefunction_storage.data(), warm_checkpoint_wavefunction_storage.data(),
              wavefunction_storage.size());
  error.clear();
  return XTBLOOM_STATUS_SUCCESS;
}

bool small_frontier_gap(const WavefunctionLayout& layout,
                        const WavefunctionView& wavefunction) noexcept {
  const std::size_t orbitals = static_cast<std::size_t>(layout.total_orbitals);
  if (layout.batch_size != 1 || orbitals < 2u) {
    return false;
  }
  const std::int32_t spin_channels = layout.spin_channels[0];
  const double electron_counts[2]{layout.alpha_electron_counts[0], layout.beta_electron_counts[0]};
  for (std::int32_t spin = 0; spin < 2; ++spin) {
    const double electrons = electron_counts[spin];
    if (!(electrons > 0.0) || !(electrons < static_cast<double>(orbitals))) {
      continue;
    }
    const std::size_t upper = std::min(
        orbitals - 1u, std::max<std::size_t>(1u, static_cast<std::size_t>(std::ceil(electrons))));
    const std::size_t eigenvalue_spin = spin_channels == 1 ? 0u : static_cast<std::size_t>(spin);
    const double* eigenvalues = wavefunction.eigenvalues + eigenvalue_spin * orbitals;
    const double gap = eigenvalues[upper] - eigenvalues[upper - 1u];
    if (!std::isfinite(gap) || gap <= kAdaptiveFrontierGapThreshold) {
      return true;
    }
  }
  return false;
}

bool retryable_adaptive_iteration_failure(xtbloom_status_t status) noexcept {
  return status == XTBLOOM_STATUS_EIGENSOLVER_FAILED || status == XTBLOOM_STATUS_INTERNAL_ERROR;
}

xtbloom_status_t SystemExecution::run_scc(const CpuLinearAlgebraBackend& backend, bool warm_start,
                                          std::string& error, bool caller_seeded,
                                          SystemFirstStepObservation* first_step_observation) {
#if defined(XTBLOOM_CPU_WORKER_TEARDOWN_TESTING)
  Gfn2CpuWorkerTssHook test_tss_hook = nullptr;
  if (CpuWorkerPool::is_background_worker() && backend.production()) {
    test_tss_hook = g_test_background_tss_hook.load(std::memory_order_acquire);
  }
#endif
  /* Reserve enough budget for the longest allowed FP32 prefix and the full
   * mandatory FP64 cleanup. A smaller user limit stays entirely FP64 instead
   * of consuming a variable prefix that can leave too few cleanup iterations
   * and turn an otherwise converged lane into forced nonconvergence.
   * Caller-seeded SCC transactions always run strictly in FP64. */
  bool use_float32 =
      precision_policy == CpuPrecisionPolicy::kAdaptive && !warm_start && !caller_seeded &&
      static_cast<std::uint64_t>(key.maximum_iterations) >= kMinimumAdaptiveIterationBudget;
  std::uint64_t float32_iterations = 0u;
  std::uint64_t float64_iterations = use_float32 ? 0u : kMinimumAdaptiveFloat64Iterations;
  double previous_residual = std::numeric_limits<double>::infinity();
  std::uint32_t stalled_reductions = 0u;
  const double switch_residual = std::max(kAdaptiveResidualFloor, 10.0 * key.charge_tolerance);
  bool recorded_first_step = false;

  while (driver_state.converged[0] == 0u &&
         driver_state.system_statuses[0] == XTBLOOM_STATUS_SUCCESS) {
    const bool is_first_step = !recorded_first_step;
    if (is_first_step && first_step_observation != nullptr) {
      first_step_observation->consumed_qsh.assign(
          wavefunction.qsh, wavefunction.qsh + wavefunction_layout.qsh.element_count);
      first_step_observation->consumed_qat.assign(
          wavefunction.qat, wavefunction.qat + wavefunction_layout.qat.element_count);
      first_step_observation->consumed_dipole.assign(
          wavefunction.dipole, wavefunction.dipole + wavefunction_layout.dipole.element_count);
      first_step_observation->consumed_quadrupole.assign(
          wavefunction.quadrupole,
          wavefunction.quadrupole + wavefunction_layout.quadrupole.element_count);
      first_step_observation->first_hamiltonian.assign(
          static_cast<std::size_t>(wavefunction_layout.density.element_count),
          std::numeric_limits<double>::quiet_NaN());
      first_step_observation->first_residual_rms = std::numeric_limits<double>::quiet_NaN();
      first_step_observation->first_residual_max = std::numeric_limits<double>::quiet_NaN();
    }
    if (use_float32) {
      std::memcpy(adaptive_retry_wavefunction_storage.data(), wavefunction_storage.data(),
                  wavefunction_storage.size());
      std::memcpy(adaptive_retry_mixer_state_storage.data(), mixer_state_storage.data(),
                  mixer_state_storage.size());
      std::memcpy(adaptive_retry_driver_state_storage.data(), driver_state_storage.data(),
                  driver_state_storage.size());
    }
    bool used_float64_fallback = false;
    SccCpuIterationOptions iteration_options;
    iteration_options.eigensolver_precision =
        use_float32 ? CpuEigensolverPrecision::kFloat32 : CpuEigensolverPrecision::kFloat64;
    iteration_options.allow_convergence =
        !use_float32 && float64_iterations + 1u >= kMinimumAdaptiveFloat64Iterations;
    iteration_options.used_float64_fallback = &used_float64_fallback;
#if defined(XTBLOOM_CPU_WORKER_TEARDOWN_TESTING)
    if (test_tss_hook != nullptr) {
      test_tss_hook(false);
    }
#endif
    const xtbloom_status_t status = iterate_scc_driver_batch_cpu(
        driver, geometry, backend, overlap_cache, wavefunction, mixer_state, driver_state,
        driver_workspace, error,
        scc_parallel_enabled(parallel_executor) ? &parallel_executor : nullptr, &iteration_options);
    if (is_first_step) {
      recorded_first_step = true;
      if (first_step_observation != nullptr) {
        const std::size_t h_elements =
            static_cast<std::size_t>(wavefunction_layout.density.element_count);
        if (driver_workspace.hamiltonian != nullptr && driver_workspace.active_systems[0] != 7u) {
          std::copy_n(driver_workspace.hamiltonian, h_elements,
                      first_step_observation->first_hamiltonian.data());
        }
        if (driver_workspace.active_systems[0] == 4u &&
            mixer_state.system_statuses[0] == XTBLOOM_STATUS_SUCCESS &&
            mixer_state.iterations[0] >= 1u) {
          first_step_observation->first_residual_rms = mixer_state.residual_rms[0];
          first_step_observation->first_residual_max = mixer_state.residual_maximum[0];
        }
      }
    }
#if defined(XTBLOOM_CPU_WORKER_TEARDOWN_TESTING)
    if (test_tss_hook != nullptr) {
      test_tss_hook(true);
    }
#endif
    if (status != XTBLOOM_STATUS_SUCCESS) {
      if (use_float32 && retryable_adaptive_iteration_failure(status)) {
        /* Later FP32-derived stages can fail even when the eigensolver itself
         * returned finite values. Roll back the whole unpublished lane, clear
         * its FP32-contaminated Broyden history, and retry from the same state
         * in FP64. */
        std::memcpy(wavefunction_storage.data(), adaptive_retry_wavefunction_storage.data(),
                    wavefunction_storage.size());
        std::memcpy(mixer_state_storage.data(), adaptive_retry_mixer_state_storage.data(),
                    mixer_state_storage.size());
        std::memcpy(driver_state_storage.data(), adaptive_retry_driver_state_storage.data(),
                    driver_state_storage.size());
        const xtbloom_status_t restart_status =
            restart_scc_mixer_system_cpu(mixer, 0, wavefunction, mixer_state, error);
        if (restart_status != XTBLOOM_STATUS_SUCCESS) {
          return restart_status;
        }
        use_float32 = false;
        float64_iterations = 0u;
        error.clear();
        continue;
      }
      return status;
    }
    if (!use_float32) {
      ++float64_iterations;
      continue;
    }

    ++float32_iterations;
    const double residual = mixer_state.residual_rms[0];
    const bool residual_rose =
        std::isfinite(previous_residual) && residual > 1.1 * previous_residual;
    if (std::isfinite(previous_residual) && residual >= 0.9 * previous_residual) {
      ++stalled_reductions;
    } else {
      stalled_reductions = 0u;
    }
    const bool switch_to_float64 = used_float64_fallback || !std::isfinite(residual) ||
                                   residual <= switch_residual || residual_rose ||
                                   stalled_reductions >= 2u ||
                                   float32_iterations >= kMaximumAdaptiveFloat32Iterations ||
                                   small_frontier_gap(wavefunction_layout, wavefunction);
    previous_residual = residual;
    if (switch_to_float64) {
      /* Modified-Broyden history contains FP32 residual noise even though the
       * public wavefunction is binary64. Restart only this system from its
       * current raw multipoles, retain the driver's total iteration/energy
       * trace, and never return to FP32 during this inference. */
      const xtbloom_status_t restart_status =
          restart_scc_mixer_system_cpu(mixer, 0, wavefunction, mixer_state, error);
      if (restart_status != XTBLOOM_STATUS_SUCCESS) {
        return restart_status;
      }
      use_float32 = false;
      float64_iterations = 0u;
    }
  }
  return driver_state.converged[0] != 0u ? XTBLOOM_STATUS_SUCCESS : driver_state.system_statuses[0];
}

xtbloom_status_t SystemExecution::refresh_stationary_potentials(std::string& error) {
  const std::size_t atom_count = static_cast<std::size_t>(wavefunction_layout.total_atoms);
  const std::size_t shell_count = static_cast<std::size_t>(wavefunction_layout.total_shells);
  const std::size_t matrix_count = static_cast<std::size_t>(integrals.total_matrix_elements);
  if (native_periodic) {
    /* The native operators use the converged, density-derived charge channel.
     * Rebuild the compact atom/shell views here rather than relying on the
     * scratch left by the last SCC iteration; this keeps stationary force and
     * energy requests correct after a WARM/FRESH transition. */
    for (std::size_t shell = 0u; shell < shell_count; ++shell) {
      driver_workspace.shell_charges[shell] = wavefunction.qsh[shell];
    }
    for (std::size_t atom = 0u; atom < atom_count; ++atom) {
      driver_workspace.atomic_charges[atom] = wavefunction.qat[atom];
      std::copy_n(wavefunction.dipole + atom * 3u, 3u, driver_workspace.atomic_dipoles + atom * 3u);
      std::copy_n(wavefunction.quadrupole + atom * 6u, 6u,
                  driver_workspace.atomic_quadrupoles + atom * 6u);
    }
  }

  xtbloom_status_t status = XTBLOOM_STATUS_SUCCESS;
  if (native_periodic) {
    status = evaluate_periodic_ewald_cpu(
        *driver.native_ewald_plan(), *driver.native_periodic_plan(), positions.data(),
        driver_workspace.shell_charges, native_ewald_matrix.data(),
        native_ewald_shell_potentials.data(), native_ewald_energies.data(),
        native_ewald_gradients.data(), native_ewald_strain_derivatives.data(), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    std::copy_n(native_ewald_shell_potentials.data(), shell_count, scalar_shell_potential.data());
  } else {
    status = evaluate_es2_potential_cpu(es2, es2_cache, wavefunction.qsh,
                                        component_shell_potential.data(), es2_workspace, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    scalar_shell_potential = component_shell_potential;
  }
  status = evaluate_es3_potential_cpu(make_es3_view(es3), wavefunction.qsh,
                                      component_shell_potential.data(), error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  for (std::size_t shell = 0; shell < scalar_shell_potential.size(); ++shell) {
    scalar_shell_potential[shell] += component_shell_potential[shell];
    if (key.point_count != 0) {
      scalar_shell_potential[shell] += explicit_point_shell_potential[shell];
    }
  }

  if (key.spin_channels == 2) {
    xtbloom_status_t spin_status = evaluate_spin_polarization_cpu(
        make_spin_polarization_view(spin), wavefunction.qsh, spin_energy_scratch.data(),
        packed_spin_shell_potential.data(), error);
    if (spin_status != XTBLOOM_STATUS_SUCCESS) return spin_status;
    const std::size_t shell_count = scalar_shell_potential.size();
    std::copy_n(packed_spin_shell_potential.data() + shell_count, shell_count,
                stationary_spin_shell_potential.data());
  }

  if (native_periodic) {
    status = evaluate_periodic_multipole_cpu(
        *driver.native_multipole_plan(), positions.data(), coordination_numbers.data(),
        driver_workspace.atomic_charges, driver_workspace.atomic_dipoles,
        driver_workspace.atomic_quadrupoles, native_multipole_charge_dipole.data(),
        native_multipole_dipole_dipole.data(), native_multipole_charge_quadrupole.data(),
        native_multipole_charge_potentials.data(), native_multipole_dipole_potentials.data(),
        native_multipole_quadrupole_potentials.data(), native_multipole_energies.data(),
        native_multipole_gradients.data(), native_multipole_strain_derivatives.data(),
        native_multipole_coordination_adjoint.data(), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    std::copy_n(native_multipole_charge_potentials.data(), atom_count, atomic_potential.data());
    std::copy_n(native_multipole_dipole_potentials.data(), atom_count * 3u,
                dipole_potential.data());
    std::copy_n(native_multipole_quadrupole_potentials.data(), atom_count * 6u,
                quadrupole_potential.data());
  } else {
    status = evaluate_aes2_potential_cpu(aes2, aes2_cache, wavefunction.qat, wavefunction.dipole,
                                         wavefunction.quadrupole, atomic_potential.data(),
                                         dipole_potential.data(), quadrupole_potential.data(),
                                         aes2_workspace, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  }
  if (d4_enabled) {
    if (native_periodic) {
      /* Native periodic D4 uses the image topology and its separate CN
       * response.  The molecular D4 cache is intentionally not populated for
       * native cells, so routing this through evaluate_d4_two_body_cpu would
       * either reject the call or silently omit image contributions. */
      status = evaluate_periodic_d4_two_body_cpu(
          d4, native_topology, native_topology_geometry, d4_coordination.data(),
          driver_workspace.atomic_charges, driver_workspace.native_d4_atom_energies,
          d4_atomic_potential.data(), d4_workspace, native_topology_workspace, error);
    } else {
      status = evaluate_d4_two_body_cpu(d4, d4_cache, wavefunction.qat, energy_scratch.data(),
                                        d4_atomic_potential.data(), d4_workspace, error);
    }
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  } else {
    std::fill(d4_atomic_potential.begin(), d4_atomic_potential.end(), 0.0);
  }

  if (key.periodic_enabled) {
    const PeriodicEmbeddingView view{
        periodic_shifts.data(),
        static_cast<std::int64_t>(periodic_shifts.size()),
        periodic_response.data(),
        static_cast<std::int64_t>(periodic_response.size()),
        wavefunction.qat,
        wavefunction_layout.total_atoms,
        periodic_atomic_potential.data(),
        wavefunction_layout.total_atoms,
        periodic_energy.data(),
        1,
        periodic_status.data(),
        1,
        periodic.identity(),
    };
    status = evaluate_periodic_embedding_batch_cpu(
        periodic, view, driver_workspace.periodic_embedding_workspace, error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
  } else {
    std::fill(periodic_atomic_potential.begin(), periodic_atomic_potential.end(), 0.0);
  }

  for (std::size_t atom = 0; atom < atomic_potential.size(); ++atom) {
    atomic_potential[atom] += d4_atomic_potential[atom] + periodic_atomic_potential[atom];
  }
  if (field_attached) {
    /* Mirror the SCC driver injection: the field's scalar potential -E . r
     * contributes on the charge-channel atom potential (mapped onto shells by
     * the loop below) and its dipolar potential -E on the charge-channel
     * dipole potential, so the stationary integral adjoints retain the field's
     * density-response terms. The remaining explicit coordinate derivative,
     * +q_i E in the public force convention, is added at the force boundary. */
    for (std::size_t atom = 0; atom < atomic_potential.size(); ++atom) {
      atomic_potential[atom] += field_vat[atom];
    }
    for (std::size_t component = 0; component < dipole_potential.size(); ++component) {
      dipole_potential[component] += field_vdp[component];
    }
  }
  for (std::size_t shell = 0; shell < scalar_shell_potential.size(); ++shell) {
    const std::size_t atom = static_cast<std::size_t>(basis.shell_to_atom[shell]);
    scalar_shell_potential[shell] += atomic_potential[atom];
  }
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t SystemExecution::infer(
    const CpuLinearAlgebraBackend& backend, const double* input_positions,
    const double* input_point_positions, const double* input_point_charges,
    const double* input_point_hardnesses, const double* input_shifts, const double* input_response,
    std::uint32_t compute_flags, bool warm_start, SystemOutput& output, std::string& error,
    const SystemInitialSccStateSlice* caller_initial_state,
    SystemFirstStepObservation* first_step_observation) {
  std::copy_n(input_positions, positions.size(), positions.data());
  if (!point_positions.empty()) {
    std::copy_n(input_point_positions, point_positions.size(), point_positions.data());
    std::copy_n(input_point_charges, point_charges.size(), point_charges.data());
    std::copy_n(input_point_hardnesses, point_hardnesses.size(), point_hardnesses.data());
  }
  if (key.periodic_enabled) {
    if (input_shifts == nullptr) {
      std::fill(periodic_shifts.begin(), periodic_shifts.end(), 0.0);
    } else {
      std::copy_n(input_shifts, periodic_shifts.size(), periodic_shifts.data());
    }
    if (input_response == nullptr) {
      std::fill(periodic_response.begin(), periodic_response.end(), 0.0);
    } else {
      std::copy_n(input_response, periodic_response.size(), periodic_response.data());
    }
  }

  const bool need_force_derivatives = (compute_flags & XTBLOOM_COMPUTE_FORCES) != 0u;
  xtbloom_status_t status =
      refresh_geometry(backend, warm_start, need_force_derivatives, error, caller_initial_state);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status =
      run_scc(backend, warm_start, error, caller_initial_state != nullptr, first_step_observation);
  output.iterations = static_cast<std::int32_t>(std::min<std::uint64_t>(
      driver_state.iterations[0],
      static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())));
  if (status != XTBLOOM_STATUS_SUCCESS) {
    /* A failed or non-converged SCC run leaves the live wavefunction in a
     * partial mixed state; revoke any retained checkpoint so a later strict
     * WARM request cannot consume it. */
    warm_checkpoint_valid = false;
    output.status = status;
    return status;
  }

  /* The converged electronic state is the warm checkpoint for the next WARM
   * call (consumed regardless of the next geometry, but only within the same
   * topology/options identity enforced by the execution cache). */
  std::memcpy(warm_checkpoint_wavefunction_storage.data(), wavefunction_storage.data(),
              wavefunction_storage.size());
  warm_checkpoint_valid = true;

  output.status = XTBLOOM_STATUS_SUCCESS;
  output.converged = 1u;
  output.atomic_charges.assign(wavefunction.qat,
                               wavefunction.qat + wavefunction_layout.total_atoms);

  if ((compute_flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u) {
    /* Molecular dipole moment in the tblite molmom convention:
     * sum_i (r_i * q_i + d_i) over the charge-channel SCC multipoles. The
     * dipole population field stores [channel, atom, 3]; channel zero is the
     * charge channel in both restricted and unrestricted layouts. */
    const std::int64_t dipole_stride = 3 * wavefunction_layout.total_atoms;
    std::array<double, 3> moment{0.0, 0.0, 0.0};
    for (std::int64_t atom = 0; atom < wavefunction_layout.total_atoms; ++atom) {
      const double charge = wavefunction.qat[atom];
      for (std::int64_t component = 0; component < 3; ++component) {
        moment[static_cast<std::size_t>(component)] +=
            positions[static_cast<std::size_t>(3 * atom + component)] * charge +
            wavefunction.dipole[static_cast<std::size_t>(atom * 3 + component)];
      }
    }
    output.dipole_moments = moment;
  }

  const bool need_energy_or_force =
      (compute_flags &
       (XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_FORCES | XTBLOOM_COMPUTE_POINT_CHARGE_FORCES |
        XTBLOOM_COMPUTE_STRAIN_DERIVATIVES)) != 0u;
  if (!need_energy_or_force) {
    return XTBLOOM_STATUS_SUCCESS;
  }

  status = refresh_stationary_potentials(error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  const std::size_t matrix_elements = stationary_density.size();
  if (key.spin_channels == 1) {
    std::copy_n(wavefunction.density, matrix_elements, stationary_density.data());
    std::copy_n(wavefunction.energy_weighted_density, matrix_elements,
                stationary_energy_weighted_density.data());
  } else {
    const double* alpha_density = wavefunction.density;
    const double* beta_density = wavefunction.density + matrix_elements;
    const double* alpha_weighted = wavefunction.energy_weighted_density;
    const double* beta_weighted = wavefunction.energy_weighted_density + matrix_elements;
    for (std::size_t element = 0u; element < matrix_elements; ++element) {
      const double total_density = alpha_density[element] + beta_density[element];
      const double spin_density = alpha_density[element] - beta_density[element];
      const double total_weighted = alpha_weighted[element] + beta_weighted[element];
      if (!std::isfinite(total_density) || !std::isfinite(spin_density) ||
          !std::isfinite(total_weighted)) {
        error = "unrestricted stationary density reduction overflowed";
        return XTBLOOM_STATUS_INTERNAL_ERROR;
      }
      stationary_density[element] = total_density;
      stationary_spin_density[element] = spin_density;
      stationary_energy_weighted_density[element] = total_weighted;
    }
  }

  const bool need_strain_derivatives = (compute_flags & XTBLOOM_COMPUTE_STRAIN_DERIVATIVES) != 0u;
  const bool need_qm_forces =
      (compute_flags & XTBLOOM_COMPUTE_FORCES) != 0u || need_strain_derivatives;
  const bool need_point_forces =
      (compute_flags & XTBLOOM_COMPUTE_POINT_CHARGE_FORCES) != 0u && key.point_count != 0;
  const bool compose_qm_forces = need_qm_forces || need_point_forces;
  /* The stationary composer validates a QM-force sink whenever any force is
   * requested. Point-only public calls therefore use an unpublished QM sink. */
  output.forces.assign(compose_qm_forces ? positions.size() : 0u, 0.0);
  output.point_forces.assign(need_point_forces ? point_positions.size() : 0u, 0.0);
  const RestrictedGfn2StationaryInput input{
      positions.data(),
      coordination_numbers.data(),
      geometry_generation,
      overlap.data(),
      stationary_density.data(),
      stationary_energy_weighted_density.data(),
      wavefunction.qsh,
      wavefunction.qat,
      wavefunction.dipole,
      wavefunction.quadrupole,
      scalar_shell_potential.data(),
      dipole_potential.data(),
      quadrupole_potential.data(),
      driver_state.free_energies,
      point_positions.empty() ? nullptr : point_positions.data(),
      point_charges.empty() ? nullptr : point_charges.data(),
      point_hardnesses.empty() ? nullptr : point_hardnesses.data(),
      key.spin_channels == 2 ? stationary_spin_density.data() : nullptr,
      key.spin_channels == 2 ? stationary_spin_shell_potential.data() : nullptr,
  };
  RestrictedGfn2ForceWorkspace composer_workspace = force_workspace;
  if (!d4_enabled) {
    composer_workspace.component_energy_scratch = nullptr;
    composer_workspace.d4_workspace = {};
  }
  RestrictedGfn2PeriodicForceInput periodic_force;
  if (native_periodic) {
    periodic_force.integral_plan = &native_integrals;
    periodic_force.topology_plan = &native_topology;
    periodic_force.topology_geometry = &native_topology_geometry;
    periodic_force.topology_workspace = &native_topology_workspace;
    periodic_force.ewald_plan = driver.native_ewald_plan();
    periodic_force.multipole_plan = driver.native_multipole_plan();
    periodic_force.ewald_gradients = native_ewald_gradients.data();
    periodic_force.ewald_strain_derivatives = native_ewald_strain_derivatives.data();
    periodic_force.multipole_gradients = native_multipole_gradients.data();
    periodic_force.multipole_strain_derivatives = native_multipole_strain_derivatives.data();
    periodic_force.multipole_coordination_adjoint = native_multipole_coordination_adjoint.data();
    periodic_force.d4_coordination_numbers = d4_enabled ? d4_coordination.data() : nullptr;
    periodic_force.integral_workspace = native_integral_workspace_storage.data();
    periodic_force.integral_workspace_size = native_integral_workspace_storage.size();
  }
  status = evaluate_restricted_gfn2_energy_forces_cpu(
      basis, integrals, coordination, repulsion, h0, mulliken, es2, es2_cache, aes2, aes2_cache,
      d4_enabled ? &d4 : nullptr, d4_enabled ? &d4_cache : nullptr,
      key.point_count == 0 ? nullptr : &external, input, &output.energy,
      compose_qm_forces ? output.forces.data() : nullptr,
      need_point_forces ? output.point_forces.data() : nullptr, {}, composer_workspace, error,
      periodic_force);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  if (need_strain_derivatives) {
    if (!native_periodic || native_periodic_strain_scratch.size() != 9u ||
        !std::all_of(native_periodic_strain_scratch.begin(), native_periodic_strain_scratch.end(),
                     [](double value) { return std::isfinite(value); })) {
      error = "native periodic strain derivatives were not produced";
      return XTBLOOM_STATUS_INTERNAL_ERROR;
    }
    /* The public cell response is the symmetric infinitesimal-strain tensor.
     * Individual real/reciprocal terms accumulate the two transposed shear
     * components in different orders, so retain their raw values internally
     * but average each pair at the publication boundary. This removes a
     * summation-order skew without changing any diagonal response or force
     * composition and matches the six symmetric affine modes used by the
     * independent periodic oracle. */
    for (std::size_t row = 0u; row < 3u; ++row) {
      output.strain_derivatives[3u * row + row] = native_periodic_strain_scratch[3u * row + row];
      for (std::size_t column = row + 1u; column < 3u; ++column) {
        const double symmetric = 0.5 * (native_periodic_strain_scratch[3u * row + column] +
                                        native_periodic_strain_scratch[3u * column + row]);
        output.strain_derivatives[3u * row + column] = symmetric;
        output.strain_derivatives[3u * column + row] = symmetric;
      }
    }
  }
  if (need_qm_forces && geometry.external_energy_callback != nullptr) {
    /* The callback writes only the additive external force. Keep the native
     * stationary force intact in output.forces and compose the contribution
     * through the preallocated scratch vector. */
    std::fill(force_scratch.begin(), force_scratch.end(), 0.0);
    status = invoke_external_energy_force_callback(
        wavefunction_layout, mulliken, geometry, wavefunction, 0, force_scratch.data(),
        static_cast<std::int64_t>(force_scratch.size()), error);
    if (status != XTBLOOM_STATUS_SUCCESS) return status;
    for (std::size_t element = 0; element < output.forces.size(); ++element) {
      output.forces[element] += force_scratch[element];
    }
  }
  if (compose_qm_forces && field_attached) {
    /* The stationary composer already carries the response of the converged
     * density and atomic multipoles through the injected field potentials.
     * The remaining explicit derivative of -sum_i q_i E.r_i is +q_i E in the
     * public F=-dE/dR convention. */
    for (std::size_t atom = 0; atom < field_vat.size(); ++atom) {
      const double charge = wavefunction.qat[atom];
      output.forces[3u * atom + 0u] = std::fma(charge, field[0], output.forces[3u * atom + 0u]);
      output.forces[3u * atom + 1u] = std::fma(charge, field[1], output.forces[3u * atom + 1u]);
      output.forces[3u * atom + 2u] = std::fma(charge, field[2], output.forces[3u * atom + 2u]);
    }
  }
  return XTBLOOM_STATUS_SUCCESS;
}

}  // namespace

struct Gfn2CpuExecutionCache::Impl {
  enum class TaskFailure : std::uint8_t { kNone, kAllocation, kException, kUnknown };

  explicit Impl(std::int32_t requested_threads, CpuIsa cpu_isa,
                CpuPrecisionPolicy selected_precision)
      : precision_policy(selected_precision),
        mulliken_kernels(mulliken_kernels_for_cpu_isa(cpu_isa)),
        owns_workers(true),
        workers(std::make_shared<CpuWorkerPool>(resolve_cpu_threads(requested_threads))) {}

  explicit Impl(std::shared_ptr<CpuWorkerPool> shared_workers, CpuIsa cpu_isa,
                CpuPrecisionPolicy selected_precision)
      : precision_policy(selected_precision),
        mulliken_kernels(mulliken_kernels_for_cpu_isa(cpu_isa)),
        owns_workers(shared_workers == nullptr),
        workers(shared_workers != nullptr ? std::move(shared_workers)
                                          : std::make_shared<CpuWorkerPool>(1u)) {}

  ~Impl() {
    /* backend_self_test and serial/batch participation may initialize MKL
     * state on the context owner thread. Release that state while the
     * provider namespace and worker pool are both still alive; each worker
     * performs the matching cleanup in worker_loop immediately before its
     * pthread exits. */
    backend.release_thread_resources();
  }

  std::mutex mutex;
  CpuLinearAlgebraBackend backend;
  bool backend_initialized = false;
  const CpuPrecisionPolicy precision_policy;
  std::vector<SystemKey> keys;
  std::vector<std::unique_ptr<SystemExecution>> systems;
  /* True only when the most recent executed batch had every member converge.
   * The strict WARM gate in execute_restricted_gfn2_cpu refuses to start from a
   * checkpoint unless this identity already produced a fully converged result. */
  bool systems_ready_for_warm = false;

  /* The remaining members are context-owned transaction staging. Their
   * capacities survive repeated calls with the same or smaller topology. */
  HostRequest request;
  std::vector<SystemKey> requested_keys;
  std::vector<SystemOutput> outputs;
  std::vector<std::string> system_errors;
  std::vector<xtbloom_status_t> inference_statuses;
  std::vector<TaskFailure> task_failures;
  std::vector<double> energies;
  std::vector<double> forces;
  std::vector<double> atomic_charges;
  std::vector<double> point_forces;
  std::vector<double> dipole_moments;
  std::vector<double> strain_derivatives;
  std::vector<std::int32_t> iterations;
  std::vector<std::uint8_t> converged;
  std::vector<std::int32_t> system_statuses;

  /* Callback state is copied into newly-built SystemExecution objects and
   * propagated to already-built ones by the cache setter. */
  ExternalEnergyCallback external_energy_callback = nullptr;
  void* external_energy_opaque = nullptr;

  const MullikenKernelTable mulliken_kernels;
  const bool owns_workers = false;
  std::shared_ptr<CpuWorkerPool> workers;

  /* Adapter from the SCC driver's chunked executor to this context's fixed
   * worker pool. Used only for batch==1, when the pool is idle. */
  static void dispatch_scc_chunks(void* pool_context, std::size_t chunk_count,
                                  void (*body)(void*, std::size_t) noexcept,
                                  void* body_context) noexcept {
    static_cast<CpuWorkerPool*>(pool_context)->parallel_for(chunk_count, body_context, body);
  }

  static void record_background_thread_cleanup() noexcept {
#if defined(XTBLOOM_CPU_WORKER_TEARDOWN_TESTING)
    g_test_background_thread_cleanups.fetch_add(1u, std::memory_order_relaxed);
#endif
  }

  xtbloom_status_t ensure_backend(std::string& error) {
    if (backend_initialized) {
      return XTBLOOM_STATUS_SUCCESS;
    }
    const xtbloom_status_t status = make_mkl_rt_lp64_backend(backend, error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }
    if (status == XTBLOOM_STATUS_SUCCESS) {
      if (backend.production_mkl_isolated()) {
        workers->register_thread_cleanup(backend, &record_background_thread_cleanup);
      }
#if defined(XTBLOOM_CPU_WORKER_TEARDOWN_TESTING)
      g_test_provider_requires_thread_cleanup.store(backend.production_mkl_isolated(),
                                                    std::memory_order_relaxed);
#endif
    }
    if (precision_policy == CpuPrecisionPolicy::kAdaptive && !backend.single_precision_ready()) {
      error =
          "XTBLOOM_CPU_PRECISION=adaptive requires LAPACKE_ssyevd_work, cblas_strsm, and "
          "cblas_sgemm from the verified LP64 CPU provider";
      return XTBLOOM_STATUS_BACKEND_UNAVAILABLE;
    }
    backend_initialized = true;
    return XTBLOOM_STATUS_SUCCESS;
  }

  xtbloom_status_t ensure_systems(const std::vector<SystemKey>& requested, std::string& error) {
    if (requested == keys) {
      return XTBLOOM_STATUS_SUCCESS;
    }
    const bool reusable_layout = requested.size() == keys.size() &&
                                 requested.size() == systems.size() &&
                                 std::equal(requested.begin(), requested.end(), keys.begin(),
                                            [](const SystemKey& next, const SystemKey& current) {
                                              return same_prepared_layout(next, current);
                                            });
    if (reusable_layout) {
      /* Only field presence/value changed. Invalidate any prior WARM checkpoint
       * before updating numerical storage and keys in place. */
      systems_ready_for_warm = false;
      for (std::size_t index = 0u; index < requested.size(); ++index) {
        systems[index]->set_field(requested[index].field_attached, requested[index].field);
        keys[index].field_attached = requested[index].field_attached;
        keys[index].field = requested[index].field;
      }
      return XTBLOOM_STATUS_SUCCESS;
    }
    std::vector<std::unique_ptr<SystemExecution>> candidate;
    candidate.reserve(requested.size());
    std::vector<SystemKey> next_keys = requested;
    /* Intra-system phase parallelism is valid only when a single system runs
     * in this batch: the outer parallel_for then short-circuits to the calling
     * thread and the pool is idle, so dispatching per-iteration chunks to it is
     * not reentrant. For larger batches the pool is already executing the outer
     * per-system tasks and must not be re-entered from inside them. A pool that
     * ended up with a single worker (including cpu_threads=1 and truncated
     * thread creation) gets no executor, preserving the exact serial path. */
    const bool intra_system_parallel =
        requested.size() == 1u && workers->concurrency() > 1u &&
        requested.front().determinism != XTBLOOM_DETERMINISM_REPRODUCIBLE;
    for (const SystemKey& key : requested) {
      auto system = std::make_unique<SystemExecution>(key, mulliken_kernels, precision_policy);
      if (intra_system_parallel) {
        system->parallel_executor.pool_context = workers.get();
        system->parallel_executor.worker_count = workers->concurrency();
        system->parallel_executor.dispatch_chunks = &dispatch_scc_chunks;
      }
      const xtbloom_status_t status = system->build(error);
      if (status != XTBLOOM_STATUS_SUCCESS) {
        return status;
      }
      system->set_external_energy_callback(external_energy_callback, external_energy_opaque);
      candidate.push_back(std::move(system));
    }
    systems_ready_for_warm = false;
    systems = std::move(candidate);
    keys = std::move(next_keys);
    return XTBLOOM_STATUS_SUCCESS;
  }

  void prepare_staging(std::uint32_t flags) {
    const std::size_t batch_size = static_cast<std::size_t>(request.batch_size);
    const std::size_t atom_count = static_cast<std::size_t>(request.total_atoms);
    const std::size_t point_count = static_cast<std::size_t>(request.total_point_charges);
    const double nan = std::numeric_limits<double>::quiet_NaN();

    outputs.resize(batch_size);
    /* Plan creation calls prepare_staging before the first inference. Reserve
     * the per-system publication vectors here so the first plan call has the
     * same allocation-free behavior as later calls. */
    for (std::size_t index = 0u; index < batch_size; ++index) {
      const std::int64_t atom_begin = request.atom_offsets[index];
      const std::int64_t atom_end = request.atom_offsets[index + 1u];
      const std::int64_t point_begin = request.point_offsets[index];
      const std::int64_t point_end = request.point_offsets[index + 1u];
      const std::size_t atoms = static_cast<std::size_t>(atom_end - atom_begin);
      const std::size_t points = static_cast<std::size_t>(point_end - point_begin);
      outputs[index].forces.reserve(3u * atoms);
      outputs[index].atomic_charges.reserve(atoms);
      outputs[index].point_forces.reserve(3u * points);
    }
    system_errors.resize(batch_size);
    inference_statuses.assign(batch_size, XTBLOOM_STATUS_INTERNAL_ERROR);
    task_failures.assign(batch_size, TaskFailure::kNone);
    iterations.assign(batch_size, 0);
    converged.assign(batch_size, 0u);
    system_statuses.assign(batch_size, XTBLOOM_STATUS_EIGENSOLVER_FAILED);

    if ((flags & XTBLOOM_COMPUTE_ENERGY) != 0u) {
      energies.assign(batch_size, nan);
    } else {
      energies.clear();
    }
    if ((flags & XTBLOOM_COMPUTE_FORCES) != 0u) {
      forces.assign(3u * atom_count, nan);
    } else {
      forces.clear();
    }
    if ((flags & XTBLOOM_COMPUTE_ATOMIC_CHARGES) != 0u) {
      atomic_charges.assign(atom_count, nan);
    } else {
      atomic_charges.clear();
    }
    if ((flags & XTBLOOM_COMPUTE_POINT_CHARGE_FORCES) != 0u) {
      point_forces.assign(3u * point_count, nan);
    } else {
      point_forces.clear();
    }
    if ((flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u) {
      dipole_moments.assign(3u * batch_size, nan);
    } else {
      dipole_moments.clear();
    }
    if ((flags & XTBLOOM_COMPUTE_STRAIN_DERIVATIVES) != 0u) {
      strain_derivatives.assign(9u * batch_size, nan);
    } else {
      strain_derivatives.clear();
    }
  }

  struct InferenceJob {
    Impl& owner;
    const xtbloom_compute_options_t& options;
    const std::vector<SystemInitialSccStateSlice>* initial_state_slices = nullptr;
    std::vector<SystemFirstStepObservation>* observations = nullptr;
  };

  static void infer_system(void* opaque_job, std::size_t index) noexcept {
    InferenceJob& job = *static_cast<InferenceJob*>(opaque_job);
    Impl& owner = job.owner;
    const HostRequest& request = owner.request;
    SystemOutput& output = owner.outputs[index];
    std::string& system_error = owner.system_errors[index];
    output.reset();
    system_error.clear();

    const std::int64_t atom_begin = request.atom_offsets[index];
    const std::int64_t point_begin = request.point_offsets[index];
    const std::int64_t point_end = request.point_offsets[index + 1u];
    const std::int64_t points = point_end - point_begin;
    const double* shifts =
        request.shifts_enabled ? request.periodic_shifts.data() + atom_begin : nullptr;
    const double* response = request.response_enabled ? request.response_matrices.data() +
                                                            request.response_offsets[index]
                                                      : nullptr;

    try {
      const bool warm_start = job.options.struct_size >= XTBLOOM_COMPUTE_OPTIONS_V2_SIZE &&
                              job.options.scc_start_mode == XTBLOOM_SCC_START_WARM;
      const SystemInitialSccStateSlice* caller_state =
          job.initial_state_slices != nullptr ? &(*job.initial_state_slices)[index] : nullptr;
      SystemFirstStepObservation* system_observation =
          job.observations != nullptr ? &(*job.observations)[index] : nullptr;
      owner.inference_statuses[index] = owner.systems[index]->infer(
          owner.backend, request.positions.data() + 3 * atom_begin,
          points == 0 ? nullptr : request.point_positions.data() + 3 * point_begin,
          points == 0 ? nullptr : request.point_charges.data() + point_begin,
          points == 0 ? nullptr : request.point_hardnesses.data() + point_begin, shifts, response,
          job.options.flags, warm_start, output, system_error, caller_state, system_observation);
#if defined(XTBLOOM_CPU_WORKER_TEARDOWN_TESTING)
      /* Every valid SystemExecution::infer reaches the production generalized
       * eigensolver before returning success or a data-level SCC terminal. */
      if (CpuWorkerPool::is_background_worker() && owner.backend.production()) {
        g_test_background_eigensolver_runs.fetch_add(1u, std::memory_order_relaxed);
      }
#endif
    } catch (const std::bad_alloc&) {
      owner.inference_statuses[index] = XTBLOOM_STATUS_ALLOCATION_FAILED;
      owner.task_failures[index] = TaskFailure::kAllocation;
      system_error.clear();
    } catch (const std::exception& exception) {
      owner.inference_statuses[index] = XTBLOOM_STATUS_INTERNAL_ERROR;
      owner.task_failures[index] = TaskFailure::kException;
      try {
        system_error = exception.what();
      } catch (...) {
        system_error.clear();
      }
    } catch (...) {
      owner.inference_statuses[index] = XTBLOOM_STATUS_INTERNAL_ERROR;
      owner.task_failures[index] = TaskFailure::kUnknown;
      system_error.clear();
    }
  }
};

xtbloom_status_t snapshot_restricted_gfn2_periodic_state(Gfn2CpuExecutionCache& cache,
                                                         Gfn2CpuPeriodicSnapshot& snapshot,
                                                         std::string& error) {
  try {
    std::lock_guard<std::mutex> lock(cache.impl_->mutex);
    const auto& implementation = *cache.impl_;
    if (implementation.systems.empty() ||
        implementation.systems.size() != implementation.system_statuses.size()) {
      error = "CPU periodic snapshot has no completed system state";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }

    std::vector<Gfn2CpuPeriodicSystemSnapshot> captured;
    captured.resize(implementation.systems.size());
    for (std::size_t index = 0u; index < implementation.systems.size(); ++index) {
      const SystemExecution& system = *implementation.systems[index];
      Gfn2CpuPeriodicSystemSnapshot& output = captured[index];
      output.native_periodic = system.native_periodic;
      output.status = implementation.system_statuses[index];
      if (!system.native_periodic) continue;

      const std::size_t atoms = static_cast<std::size_t>(system.wavefunction_layout.total_atoms);
      const std::size_t shells = static_cast<std::size_t>(system.wavefunction_layout.total_shells);
      const std::size_t matrices = static_cast<std::size_t>(system.native_ewald_matrix.size());
      const auto copy = [](auto& destination, const auto* source, std::size_t count) {
        destination.assign(source, source + count);
      };
      copy(output.shell_charges, system.driver_workspace.shell_charges, shells);
      copy(output.coordination_numbers, system.coordination_numbers.data(), atoms);
      copy(output.atomic_charges, system.driver_workspace.atomic_charges, atoms);
      copy(output.atomic_dipoles, system.driver_workspace.atomic_dipoles, atoms * 3u);
      copy(output.atomic_quadrupoles, system.driver_workspace.atomic_quadrupoles, atoms * 6u);

      copy(output.ewald_matrix, system.native_ewald_matrix.data(), matrices);
      copy(output.ewald_shell_potentials, system.native_ewald_shell_potentials.data(), shells);
      copy(output.ewald_energies, system.native_ewald_energies.data(), 1u);
      copy(output.ewald_gradients, system.native_ewald_gradients.data(), atoms * 3u);
      copy(output.ewald_strain, system.native_ewald_strain_derivatives.data(), 9u);

      copy(output.multipole_charge_dipole, system.native_multipole_charge_dipole.data(),
           atoms * atoms * 3u);
      copy(output.multipole_dipole_dipole, system.native_multipole_dipole_dipole.data(),
           atoms * atoms * 9u);
      copy(output.multipole_charge_quadrupole, system.native_multipole_charge_quadrupole.data(),
           atoms * atoms * 6u);
      copy(output.multipole_charge_potentials, system.native_multipole_charge_potentials.data(),
           atoms);
      copy(output.multipole_dipole_potentials, system.native_multipole_dipole_potentials.data(),
           atoms * 3u);
      copy(output.multipole_quadrupole_potentials,
           system.native_multipole_quadrupole_potentials.data(), atoms * 6u);
      copy(output.multipole_energies, system.native_multipole_energies.data(), 1u);
      copy(output.multipole_gradients, system.native_multipole_gradients.data(), atoms * 3u);
      copy(output.multipole_strain, system.native_multipole_strain_derivatives.data(), 9u);
      copy(output.multipole_coordination_adjoint,
           system.native_multipole_coordination_adjoint.data(), atoms);
    }
    snapshot.systems = std::move(captured);
    error.clear();
    return XTBLOOM_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    error = "failed to allocate the CPU periodic state snapshot";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  } catch (const std::exception& exception) {
    error = exception.what();
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  } catch (...) {
    error = "unknown failure while capturing the CPU periodic state snapshot";
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }
}

#if defined(XTBLOOM_PUBLIC_SCC_SNAPSHOT_TESTING)
xtbloom_status_t snapshot_gfn2_cpu_scc_for_testing(Gfn2CpuExecutionCache& cache,
                                                   Gfn2CpuSccSnapshot& snapshot,
                                                   std::string& error) {
  try {
    std::lock_guard<std::mutex> lock(cache.impl_->mutex);
    const auto& implementation = *cache.impl_;
    const std::size_t system_count = implementation.systems.size();
    const auto reject = [&error](const char* message, xtbloom_status_t status) {
      error = message;
      return status;
    };
    if (system_count == 0u || implementation.request.batch_size <= 0 ||
        static_cast<std::uint64_t>(implementation.request.batch_size) !=
            static_cast<std::uint64_t>(system_count)) {
      return reject("CPU SCC snapshot has no completed system state",
                    XTBLOOM_STATUS_INVALID_ARGUMENT);
    }
    if (implementation.keys.size() != system_count ||
        implementation.outputs.size() != system_count ||
        implementation.inference_statuses.size() != system_count ||
        implementation.task_failures.size() != system_count ||
        implementation.system_statuses.size() != system_count ||
        implementation.iterations.size() != system_count ||
        implementation.converged.size() != system_count ||
        implementation.request.atom_offsets.size() != system_count + 1u ||
        implementation.request.total_atoms <= 0) {
      return reject("CPU SCC snapshot system and output counts do not match",
                    XTBLOOM_STATUS_INTERNAL_ERROR);
    }

    const std::uint64_t total_atoms_u64 =
        static_cast<std::uint64_t>(implementation.request.total_atoms);
    if (total_atoms_u64 >
        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / 3u)) {
      return reject("CPU SCC snapshot atom count exceeds host addressable storage",
                    XTBLOOM_STATUS_INTERNAL_ERROR);
    }
    const std::size_t total_atoms = static_cast<std::size_t>(total_atoms_u64);
    const std::size_t total_force_elements = 3u * total_atoms;
    if (implementation.request.atom_offsets.front() != 0 ||
        implementation.request.atom_offsets.back() != implementation.request.total_atoms ||
        !std::is_sorted(implementation.request.atom_offsets.begin(),
                        implementation.request.atom_offsets.end()) ||
        implementation.energies.size() != system_count ||
        implementation.forces.size() != total_force_elements ||
        implementation.atomic_charges.size() != total_atoms) {
      return reject("CPU SCC snapshot is missing a complete public energy/force/charge result",
                    XTBLOOM_STATUS_INVALID_ARGUMENT);
    }

    const auto copy_field = [](std::vector<double>& destination, const double* source,
                               std::int64_t element_count) {
      if (element_count <= 0 || source == nullptr ||
          static_cast<std::uint64_t>(element_count) >
              static_cast<std::uint64_t>(destination.max_size())) {
        return false;
      }
      const std::size_t count = static_cast<std::size_t>(element_count);
      destination.assign(source, source + count);
      return true;
    };
    const auto copy_sized_vector = [](std::vector<double>& destination,
                                      const std::vector<double>& source, std::size_t expected) {
      if (source.size() != expected) return false;
      destination.assign(source.begin(), source.end());
      return true;
    };

    std::vector<Gfn2CpuSccSystemSnapshot> captured(system_count);
    for (std::size_t index = 0u; index < system_count; ++index) {
      if (implementation.systems[index] == nullptr) {
        return reject("CPU SCC snapshot contains an absent system execution",
                      XTBLOOM_STATUS_INTERNAL_ERROR);
      }
      const SystemExecution& system = *implementation.systems[index];
      const SystemOutput& actual_output = implementation.outputs[index];
      if (implementation.system_statuses[index] != XTBLOOM_STATUS_SUCCESS ||
          implementation.inference_statuses[index] != XTBLOOM_STATUS_SUCCESS ||
          implementation.task_failures[index] != Gfn2CpuExecutionCache::Impl::TaskFailure::kNone ||
          implementation.converged[index] == 0u ||
          implementation.iterations[index] != actual_output.iterations ||
          actual_output.status != XTBLOOM_STATUS_SUCCESS || actual_output.converged == 0u) {
        return reject("CPU SCC snapshot requires every system to have a successful terminal result",
                      XTBLOOM_STATUS_INVALID_ARGUMENT);
      }

      const gfn2::WavefunctionLayout& layout = system.wavefunction_layout;
      const std::int64_t atom_count_i64 = layout.total_atoms;
      const std::int64_t shell_count_i64 = layout.total_shells;
      const std::int64_t orbital_count_i64 = layout.total_orbitals;
      const std::int64_t matrix_count_i64 = system.integrals.total_matrix_elements;
      if (layout.batch_size != 1 || atom_count_i64 <= 0 || shell_count_i64 <= 0 ||
          orbital_count_i64 <= 0 || matrix_count_i64 <= 0 || system.geometry_generation == 0u ||
          system.geometry.geometry_generation != system.geometry_generation) {
        return reject("CPU SCC snapshot contains an incomplete terminal layout or geometry",
                      XTBLOOM_STATUS_INTERNAL_ERROR);
      }
      const std::uint64_t atom_count_u64 = static_cast<std::uint64_t>(atom_count_i64);
      const std::uint64_t shell_count_u64 = static_cast<std::uint64_t>(shell_count_i64);
      const std::uint64_t orbital_count_u64 = static_cast<std::uint64_t>(orbital_count_i64);
      const std::uint64_t matrix_count_u64 = static_cast<std::uint64_t>(matrix_count_i64);
      const std::size_t maximum_size = std::numeric_limits<std::size_t>::max();
      if (atom_count_u64 > static_cast<std::uint64_t>(maximum_size / 3u) ||
          atom_count_u64 > static_cast<std::uint64_t>(maximum_size - 1u) ||
          shell_count_u64 > static_cast<std::uint64_t>(maximum_size - 1u) ||
          orbital_count_u64 > static_cast<std::uint64_t>(maximum_size) ||
          matrix_count_u64 > static_cast<std::uint64_t>(maximum_size)) {
        return reject("CPU SCC snapshot layout exceeds host addressable storage",
                      XTBLOOM_STATUS_INTERNAL_ERROR);
      }
      const std::size_t atom_count = static_cast<std::size_t>(atom_count_u64);
      const std::size_t shell_count = static_cast<std::size_t>(shell_count_u64);
      const std::size_t orbital_count = static_cast<std::size_t>(orbital_count_u64);
      const std::size_t matrix_count = static_cast<std::size_t>(matrix_count_u64);
      const std::int64_t atom_begin_i64 = implementation.request.atom_offsets[index];
      const std::int64_t atom_end_i64 = implementation.request.atom_offsets[index + 1u];
      if (atom_begin_i64 < 0 || atom_end_i64 < atom_begin_i64 ||
          atom_end_i64 - atom_begin_i64 != atom_count_i64 ||
          system.basis.atom_shell_offsets.size() != atom_count + 1u ||
          system.basis.shell_orbital_offsets.size() != shell_count + 1u ||
          system.basis.atom_shell_offsets.front() != 0 ||
          system.basis.atom_shell_offsets.back() != shell_count_i64 ||
          system.basis.shell_orbital_offsets.front() != 0 ||
          system.basis.shell_orbital_offsets.back() != orbital_count_i64 ||
          !std::is_sorted(system.basis.atom_shell_offsets.begin(),
                          system.basis.atom_shell_offsets.end()) ||
          !std::is_sorted(system.basis.shell_orbital_offsets.begin(),
                          system.basis.shell_orbital_offsets.end()) ||
          system.overlap.size() != matrix_count || system.core_hamiltonian.size() != matrix_count) {
        return reject("CPU SCC snapshot basis mapping or AO matrices do not match its layout",
                      XTBLOOM_STATUS_INTERNAL_ERROR);
      }

      const auto& driver_state = system.driver_state;
      const auto& mixer_state = system.mixer_state;
      if (!system.driver.sealed() || system.driver.batch_size() != 1 ||
          driver_state.plan_identity != system.driver.identity() ||
          driver_state.iterations == nullptr || driver_state.system_statuses == nullptr ||
          driver_state.initialized == nullptr || driver_state.converged == nullptr ||
          driver_state.free_energies == nullptr || driver_state.free_energy_changes == nullptr ||
          driver_state.initialized[0] == 0u || driver_state.converged[0] == 0u ||
          driver_state.system_statuses[0] != XTBLOOM_STATUS_SUCCESS || !system.mixer.sealed() ||
          system.mixer.batch_size() != 1 || system.mixer.total_vector_elements() <= 0 ||
          mixer_state.plan_identity != system.mixer.identity() ||
          mixer_state.current_inputs == nullptr || mixer_state.previous_inputs == nullptr ||
          mixer_state.previous_residuals == nullptr || mixer_state.residual_rms == nullptr ||
          mixer_state.residual_maximum == nullptr || mixer_state.iterations == nullptr ||
          mixer_state.system_statuses == nullptr || mixer_state.initialized == nullptr ||
          mixer_state.converged == nullptr || mixer_state.initialized[0] == 0u ||
          mixer_state.converged[0] == 0u ||
          mixer_state.system_statuses[0] != XTBLOOM_STATUS_SUCCESS ||
          driver_state.iterations[0] == 0u ||
          mixer_state.iterations[0] != driver_state.iterations[0] ||
          implementation.iterations[index] !=
              static_cast<std::int32_t>(std::min<std::uint64_t>(
                  driver_state.iterations[0],
                  static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))) ||
          !std::isfinite(driver_state.free_energies[0]) ||
          !std::isfinite(driver_state.free_energy_changes[0]) ||
          !std::isfinite(mixer_state.residual_rms[0]) ||
          !std::isfinite(mixer_state.residual_maximum[0])) {
        return reject("CPU SCC snapshot requires converged driver and mixer state",
                      XTBLOOM_STATUS_INVALID_ARGUMENT);
      }

      const std::size_t force_offset = static_cast<std::size_t>(atom_begin_i64) * 3u;
      const std::size_t force_elements = atom_count * 3u;
      if (!std::isfinite(implementation.energies[index]) || !std::isfinite(actual_output.energy) ||
          actual_output.energy != implementation.energies[index] ||
          actual_output.forces.size() != force_elements ||
          actual_output.atomic_charges.size() != atom_count ||
          !std::equal(actual_output.forces.begin(), actual_output.forces.end(),
                      implementation.forces.begin() + static_cast<std::ptrdiff_t>(force_offset)) ||
          !std::equal(actual_output.atomic_charges.begin(), actual_output.atomic_charges.end(),
                      implementation.atomic_charges.begin() +
                          static_cast<std::ptrdiff_t>(atom_begin_i64)) ||
          !std::all_of(actual_output.forces.begin(), actual_output.forces.end(),
                       [](double value) { return std::isfinite(value); }) ||
          !std::all_of(actual_output.atomic_charges.begin(), actual_output.atomic_charges.end(),
                       [](double value) { return std::isfinite(value); })) {
        return reject("CPU SCC snapshot public energy, force, or charge output is incomplete",
                      XTBLOOM_STATUS_INVALID_ARGUMENT);
      }

      Gfn2CpuSccSystemSnapshot& output = captured[index];
      output.layout = layout;
      output.atom_shell_offsets = system.basis.atom_shell_offsets;
      output.shell_orbital_offsets = system.basis.shell_orbital_offsets;
      output.geometry_generation = system.geometry_generation;
      output.status = static_cast<xtbloom_status_t>(implementation.system_statuses[index]);
      output.iterations = implementation.iterations[index];
      output.public_energy = implementation.energies[index];
      output.public_forces.assign(
          implementation.forces.begin() + static_cast<std::ptrdiff_t>(force_offset),
          implementation.forces.begin() +
              static_cast<std::ptrdiff_t>(force_offset + force_elements));
      output.public_atomic_charges.assign(
          implementation.atomic_charges.begin() + static_cast<std::ptrdiff_t>(atom_begin_i64),
          implementation.atomic_charges.begin() +
              static_cast<std::ptrdiff_t>(atom_begin_i64 + atom_count));
      if (!copy_sized_vector(output.overlap, system.overlap, matrix_count) ||
          !copy_sized_vector(output.core_hamiltonian, system.core_hamiltonian, matrix_count) ||
          !copy_field(output.coefficients, system.wavefunction.coefficients,
                      layout.coefficients.element_count) ||
          !copy_field(output.eigenvalues, system.wavefunction.eigenvalues,
                      layout.eigenvalues.element_count) ||
          !copy_field(output.occupations, system.wavefunction.occupations,
                      layout.occupations.element_count) ||
          !copy_field(output.density, system.wavefunction.density, layout.density.element_count) ||
          !copy_field(output.energy_weighted_density, system.wavefunction.energy_weighted_density,
                      layout.energy_weighted_density.element_count) ||
          !copy_field(output.qsh, system.wavefunction.qsh, layout.qsh.element_count) ||
          !copy_field(output.qat, system.wavefunction.qat, layout.qat.element_count) ||
          !copy_field(output.dipoles, system.wavefunction.dipole, layout.dipole.element_count) ||
          !copy_field(output.quadrupoles, system.wavefunction.quadrupole,
                      layout.quadrupole.element_count)) {
        return reject("CPU SCC snapshot wavefunction or AO storage is incomplete",
                      XTBLOOM_STATUS_INTERNAL_ERROR);
      }

      const std::int64_t mixer_elements = system.mixer.total_vector_elements();
      if (mixer_elements <= 0 ||
          !copy_field(output.mixer_current_inputs, mixer_state.current_inputs, mixer_elements) ||
          !copy_field(output.mixer_previous_inputs, mixer_state.previous_inputs, mixer_elements) ||
          !copy_field(output.mixer_previous_residuals, mixer_state.previous_residuals,
                      mixer_elements)) {
        return reject("CPU SCC snapshot mixer storage is incomplete",
                      XTBLOOM_STATUS_INTERNAL_ERROR);
      }

      /* These are the terminal mixer buffers as stored: previous_residuals is
       * retained history, not a newly evaluated fixed-point map or proof. */
      output.mixer_residual_rms = mixer_state.residual_rms[0];
      output.mixer_residual_maximum = mixer_state.residual_maximum[0];
      output.mixer_iterations = mixer_state.iterations[0];
      output.scc_free_energy = driver_state.free_energies[0];
      output.scc_free_energy_change = driver_state.free_energy_changes[0];
    }

    snapshot.systems = std::move(captured);
    error.clear();
    return XTBLOOM_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    error = "failed to allocate the CPU SCC state snapshot";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  } catch (const std::exception& exception) {
    error = exception.what();
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  } catch (...) {
    error = "unknown failure while capturing the CPU SCC state snapshot";
    return XTBLOOM_STATUS_INTERNAL_ERROR;
  }
}
#endif

Gfn2CpuExecutionCache::Gfn2CpuExecutionCache(std::int32_t cpu_threads, CpuIsa cpu_isa)
    : Gfn2CpuExecutionCache(cpu_threads, cpu_isa, CpuPrecisionPolicy::kFloat64) {}

Gfn2CpuExecutionCache::Gfn2CpuExecutionCache(std::int32_t cpu_threads, CpuIsa cpu_isa,
                                             CpuPrecisionPolicy precision_policy)
    : impl_(std::make_unique<Impl>(cpu_threads, cpu_isa, precision_policy)) {}

Gfn2CpuExecutionCache::Gfn2CpuExecutionCache(std::shared_ptr<CpuWorkerPool> worker_pool,
                                             CpuIsa cpu_isa, CpuPrecisionPolicy precision_policy)
    : impl_(std::make_unique<Impl>(std::move(worker_pool), cpu_isa, precision_policy)) {}

Gfn2CpuExecutionCache::~Gfn2CpuExecutionCache() = default;

void Gfn2CpuExecutionCache::set_external_energy_callback(ExternalEnergyCallback callback,
                                                         void* opaque) noexcept {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->external_energy_callback = callback;
  impl_->external_energy_opaque = opaque;
  for (const std::unique_ptr<SystemExecution>& system : impl_->systems) {
    system->set_external_energy_callback(callback, opaque);
  }
}

xtbloom_status_t execute_restricted_gfn2_cpu(Gfn2CpuExecutionCache& cache,
                                             const xtbloom_batch_t& batch,
                                             const xtbloom_compute_options_t& options,
                                             xtbloom_batch_result_t& result, std::string& error) {
  try {
    std::lock_guard<std::mutex> lock(cache.impl_->mutex);
    Gfn2CpuExecutionCache::Impl& implementation = *cache.impl_;
    stage_request(batch, implementation.request);
    xtbloom_status_t status = validate_host_numerics(implementation.request, error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }
    make_system_keys(implementation.request, options, implementation.requested_keys);

    const bool warm_requested = options.struct_size >= XTBLOOM_COMPUTE_OPTIONS_V2_SIZE &&
                                options.scc_start_mode == XTBLOOM_SCC_START_WARM;
    if (warm_requested) {
      /* Strict WARM: refuse without changing any caller output when this
       * context has no fully converged compatible identity to consume. The
       * identity covers the complete SystemKey set (topology plus compute
       * policy, tolerances, and electronic temperature), exactly matching the
       * CUDA warm-start contract. */
      if (implementation.requested_keys != implementation.keys ||
          !implementation.systems_ready_for_warm) {
        error =
            "CPU WARM SCC start requires a previous fully converged call with identical "
            "topology and compute options";
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
    }
    status = implementation.ensure_backend(error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }

    /* Keep the currently published checkpoint consumable until every
     * pre-execution staging/setup step succeeds. prepare_staging only mutates
     * transaction scratch, while ensure_systems builds a different identity
     * into a local candidate before replacing the retained systems. A failure
     * in either step therefore leaves both the old systems and their
     * whole-batch readiness token intact for a later compatible WARM call. */
    implementation.prepare_staging(options.flags);
    status = implementation.ensure_systems(implementation.requested_keys, error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }

    /* Numerical execution is the predecessor attempt for strict WARM
     * semantics. From this point onward, a failed or non-converged call must
     * not expose the older checkpoint as though the attempt never occurred. */
    implementation.systems_ready_for_warm = false;
    Gfn2CpuExecutionCache::Impl::InferenceJob job{implementation, options};
    implementation.workers->parallel_for(
        static_cast<std::size_t>(implementation.request.batch_size), &job,
        &Gfn2CpuExecutionCache::Impl::infer_system);

    const HostRequest& request = implementation.request;
    bool all_converged = true;
    for (std::int64_t system = 0; system < request.batch_size; ++system) {
      const std::size_t index = static_cast<std::size_t>(system);
      const std::int64_t atom_begin = request.atom_offsets[index];
      const std::int64_t point_begin = request.point_offsets[index];
      const std::int64_t point_end = request.point_offsets[index + 1u];
      const std::int64_t points = point_end - point_begin;
      SystemOutput& output = implementation.outputs[index];
      status = implementation.inference_statuses[index];
      implementation.iterations[index] = output.iterations;
      if (status != XTBLOOM_STATUS_SUCCESS) {
        if (status == XTBLOOM_STATUS_SCC_NOT_CONVERGED ||
            status == XTBLOOM_STATUS_EIGENSOLVER_FAILED) {
          implementation.system_statuses[index] = status;
          all_converged = false;
          continue;
        }
        if (!implementation.system_errors[index].empty()) {
          error = implementation.system_errors[index];
        } else if (implementation.task_failures[index] ==
                   Gfn2CpuExecutionCache::Impl::TaskFailure::kAllocation) {
          error = "failed to allocate CPU GFN2 per-system inference state";
        } else if (implementation.task_failures[index] ==
                   Gfn2CpuExecutionCache::Impl::TaskFailure::kUnknown) {
          error = "unknown exception while executing a CPU GFN2 batch member";
        } else {
          error = "CPU GFN2 batch member failed without a diagnostic";
        }
        return status;
      }

      implementation.system_statuses[index] = XTBLOOM_STATUS_SUCCESS;
      implementation.converged[index] = 1u;
      if ((options.flags & XTBLOOM_COMPUTE_ENERGY) != 0u) {
        implementation.energies[index] = output.energy;
      }
      if ((options.flags & XTBLOOM_COMPUTE_FORCES) != 0u) {
        std::copy(output.forces.begin(), output.forces.end(),
                  implementation.forces.begin() + 3 * atom_begin);
      }
      if ((options.flags & XTBLOOM_COMPUTE_ATOMIC_CHARGES) != 0u) {
        std::copy(output.atomic_charges.begin(), output.atomic_charges.end(),
                  implementation.atomic_charges.begin() + atom_begin);
      }
      if ((options.flags & XTBLOOM_COMPUTE_POINT_CHARGE_FORCES) != 0u && points != 0) {
        std::copy(output.point_forces.begin(), output.point_forces.end(),
                  implementation.point_forces.begin() + 3 * point_begin);
      }
      if ((options.flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u) {
        std::copy_n(output.dipole_moments.begin(), 3,
                    implementation.dipole_moments.begin() + 3 * index);
      }
      if ((options.flags & XTBLOOM_COMPUTE_STRAIN_DERIVATIVES) != 0u) {
        std::copy_n(output.strain_derivatives.begin(), 9,
                    implementation.strain_derivatives.begin() + 9 * index);
      }
    }

    if ((options.flags & XTBLOOM_COMPUTE_ENERGY) != 0u) {
      publish_to_c_buffer(implementation.energies, result.energies);
    }
    if ((options.flags & XTBLOOM_COMPUTE_FORCES) != 0u) {
      publish_to_c_buffer(implementation.forces, result.forces);
    }
    if ((options.flags & XTBLOOM_COMPUTE_ATOMIC_CHARGES) != 0u) {
      publish_to_c_buffer(implementation.atomic_charges, result.atomic_charges);
    }
    if ((options.flags & XTBLOOM_COMPUTE_POINT_CHARGE_FORCES) != 0u) {
      publish_to_c_buffer(implementation.point_forces, result.point_charge_forces);
    }
    if ((options.flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u) {
      publish_to_c_buffer(implementation.dipole_moments, result.dipole_moments);
    }
    if ((options.flags & XTBLOOM_COMPUTE_STRAIN_DERIVATIVES) != 0u) {
      publish_to_c_buffer(implementation.strain_derivatives, result.strain_derivatives);
    }
    publish_to_c_buffer(implementation.iterations, result.scc_iterations);
    publish_to_c_buffer(implementation.converged, result.scc_converged);
    publish_to_c_buffer(implementation.system_statuses, result.per_system_status);
    result.flags =
        static_cast<std::uint32_t>((request.shifts_enabled || request.response_enabled)
                                       ? XTBLOOM_RESULT_FORCES_EXCLUDE_EXTERNAL_OPERATOR_DERIVATIVES
                                       : 0u) |
        static_cast<std::uint32_t>((options.flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u
                                       ? XTBLOOM_RESULT_DIPOLE_MOMENTS
                                       : 0u) |
        static_cast<std::uint32_t>((options.flags & XTBLOOM_COMPUTE_STRAIN_DERIVATIVES) != 0u
                                       ? XTBLOOM_RESULT_STRAIN_DERIVATIVES
                                       : 0u);
    implementation.systems_ready_for_warm = all_converged;
    error.clear();
    return XTBLOOM_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    error = "failed to allocate CPU GFN2 execution staging";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  }
}

xtbloom_status_t prepare_restricted_gfn2_cpu(Gfn2CpuExecutionCache& cache,
                                             const xtbloom_batch_t& batch,
                                             const xtbloom_compute_options_t& options, bool& reused,
                                             std::string& error) {
  reused = false;
  try {
    std::lock_guard<std::mutex> lock(cache.impl_->mutex);
    Gfn2CpuExecutionCache::Impl& implementation = *cache.impl_;
    stage_request(batch, implementation.request);
    xtbloom_status_t status = validate_host_numerics(implementation.request, error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }
    make_system_keys(implementation.request, options, implementation.requested_keys);
    reused = implementation.requested_keys == implementation.keys;
    status = implementation.ensure_backend(error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }
    /* Plan setup is the allocation-permitted path: build every per-system
     * execution object now so a subsequent xtbloom_plan_compute performs no
     * steady-state allocation. Only a rebuild invalidates a retained warm
     * checkpoint; a reused identity keeps its checkpoint consumable. */
    if (!reused) {
      implementation.systems_ready_for_warm = false;
    }
    status = implementation.ensure_systems(implementation.requested_keys, error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }
    implementation.prepare_staging(options.flags);
    error.clear();
    return XTBLOOM_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    error = "failed to allocate CPU GFN2 plan setup state";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  }
}

std::size_t persistent_workspace_bytes_restricted_gfn2_cpu(Gfn2CpuExecutionCache& cache) noexcept {
  std::lock_guard<std::mutex> lock(cache.impl_->mutex);
  const Gfn2CpuExecutionCache::Impl& implementation = *cache.impl_;
  /* Count every retained allocation owned by the plan cache. The object sizes
   * cover inline metadata; vector capacities cover their heap reservations. */
  std::size_t total =
      sizeof(Gfn2CpuExecutionCache::Impl) +
      (implementation.owns_workers ? implementation.workers->resident_bytes() : 0u) +
      vector_bytes(implementation.systems);
  for (const std::unique_ptr<SystemExecution>& system : implementation.systems) {
    total += sizeof(SystemExecution) + system->resident_bytes();
  }

  const auto key_vector_bytes = [](const std::vector<SystemKey>& keys) noexcept {
    std::size_t bytes = vector_bytes(keys);
    for (const SystemKey& key : keys) bytes += vector_bytes(key.atomic_numbers);
    return bytes;
  };
  const auto output_vector_bytes = [](const std::vector<SystemOutput>& outputs) noexcept {
    std::size_t bytes = vector_bytes(outputs);
    for (const SystemOutput& output : outputs) {
      bytes += vector_bytes(output.forces) + vector_bytes(output.atomic_charges) +
               vector_bytes(output.point_forces);
    }
    return bytes;
  };
  const auto string_vector_bytes = [](const std::vector<std::string>& strings) noexcept {
    std::size_t bytes = vector_bytes(strings);
    /* capacity()+1 is a conservative reservation for implementations whose
     * empty diagnostic uses small-string storage inside the vector element. */
    for (const std::string& value : strings) bytes += value.capacity() + 1u;
    return bytes;
  };

  /* Batch-level topology/policy keys and transaction staging all survive
   * steady-state calls and must be represented by the workspace query. */
  total += key_vector_bytes(implementation.keys) + key_vector_bytes(implementation.requested_keys) +
           output_vector_bytes(implementation.outputs) +
           string_vector_bytes(implementation.system_errors) +
           vector_bytes(implementation.inference_statuses) +
           vector_bytes(implementation.task_failures) + vector_bytes(implementation.energies) +
           vector_bytes(implementation.forces) + vector_bytes(implementation.atomic_charges) +
           vector_bytes(implementation.point_forces) + vector_bytes(implementation.dipole_moments) +
           vector_bytes(implementation.strain_derivatives) +
           vector_bytes(implementation.iterations) + vector_bytes(implementation.converged) +
           vector_bytes(implementation.system_statuses);

  const HostRequest& request = implementation.request;
  total += vector_bytes(request.atom_offsets) + vector_bytes(request.atomic_numbers) +
           vector_bytes(request.positions) + vector_bytes(request.molecular_charges) +
           vector_bytes(request.unpaired_electrons) + vector_bytes(request.spin_channels) +
           vector_bytes(request.point_offsets) + vector_bytes(request.point_positions) +
           vector_bytes(request.point_charges) + vector_bytes(request.point_hardnesses) +
           vector_bytes(request.periodic_shifts) + vector_bytes(request.response_offsets) +
           vector_bytes(request.response_matrices) + vector_bytes(request.cell_matrices) +
           vector_bytes(request.periodic_axes) + vector_bytes(request.field_by_system) +
           vector_bytes(request.field_attached_by_system);
  return total;
}

void invalidate_warm_restricted_gfn2_cpu(Gfn2CpuExecutionCache& cache) noexcept {
  std::lock_guard<std::mutex> lock(cache.impl_->mutex);
  cache.impl_->systems_ready_for_warm = false;
}

bool has_warm_checkpoint_restricted_gfn2_cpu(Gfn2CpuExecutionCache& cache) noexcept {
  std::lock_guard<std::mutex> lock(cache.impl_->mutex);
  return cache.impl_->systems_ready_for_warm;
}

namespace {

struct CanonicalSccStateMetadata {
  xtbloom_gfn2_scc_state_info_t info{};
  std::vector<std::int64_t> shell_offsets;
  std::vector<std::int64_t> orbital_offsets;
  std::vector<std::int64_t> qsh_offsets;
  std::vector<std::int64_t> qat_offsets;
  std::vector<std::int64_t> dipole_offsets;
  std::vector<std::int64_t> quadrupole_offsets;
  std::vector<std::int64_t> hamiltonian_offsets;
  std::vector<std::int64_t> shell_to_atom;
  std::vector<std::int32_t> spin_channels;
  std::vector<double> valence_electrons;
};

void fnv1a_update(std::uint64_t& hash, const void* bytes, std::size_t length) noexcept {
  const auto* ptr = static_cast<const unsigned char*>(bytes);
  for (std::size_t i = 0u; i < length; ++i) {
    hash ^= static_cast<std::uint64_t>(ptr[i]);
    hash *= UINT64_C(1099511628211);
  }
}

template <typename T>
void fnv1a_pod(std::uint64_t& hash, const T& value) noexcept {
  fnv1a_update(hash, &value, sizeof(T));
}

std::uint64_t canonical_double_bits(double value) noexcept {
  if (value == 0.0) {
    value = 0.0; /* Normalize IEEE -0.0 to +0.0 before hashing. */
  }
  std::uint64_t bits = 0u;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

bool buffer_is_active(const xtbloom_const_buffer_t& buf) noexcept {
  return buf.data != nullptr || buf.size_bytes != 0u;
}

bool buffer_is_active(const xtbloom_buffer_t& buf) noexcept {
  return buf.data != nullptr || buf.size_bytes != 0u;
}

struct ByteRange {
  std::uintptr_t begin = 0u;
  std::uintptr_t end = 0u;
  bool writable = false;
};

bool append_byte_range(const void* data, std::size_t size_bytes, bool writable,
                       std::vector<ByteRange>& ranges, std::string& error) {
  if (data == nullptr || size_bytes == 0u) {
    return true;
  }
  const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(data);
  if (begin > std::numeric_limits<std::uintptr_t>::max() - size_bytes) {
    error = "caller buffer address range overflows uintptr_t";
    return false;
  }
  ranges.push_back({begin, begin + size_bytes, writable});
  return true;
}

xtbloom_status_t validate_host_scc_buffer_common(const void* data, std::size_t size_bytes,
                                                 const xtbloom_memory_space_t& memory_space,
                                                 std::uint32_t reserved, const char* name,
                                                 std::string& error) {
  if (reserved != 0u) {
    error = std::string(name) + ".reserved must be zero";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  std::uint32_t raw_space = 0u;
  std::memcpy(&raw_space, &memory_space, sizeof(raw_space));
  if (raw_space != static_cast<std::uint32_t>(XTBLOOM_MEMORY_HOST) &&
      raw_space != static_cast<std::uint32_t>(XTBLOOM_MEMORY_CUDA_DEVICE) &&
      raw_space != static_cast<std::uint32_t>(XTBLOOM_MEMORY_ROCM_DEVICE)) {
    error = std::string(name) + " has an unknown memory_space value";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (data == nullptr && size_bytes != 0u) {
    error = std::string(name) + " has nonzero size_bytes with a NULL data pointer";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (data == nullptr && size_bytes == 0u) {
    return XTBLOOM_STATUS_SUCCESS;
  }
  if (raw_space == static_cast<std::uint32_t>(XTBLOOM_MEMORY_ROCM_DEVICE)) {
    error = std::string(name) + " uses reserved ROCm device memory";
    return XTBLOOM_STATUS_NOT_SUPPORTED;
  }
  if (raw_space != static_cast<std::uint32_t>(XTBLOOM_MEMORY_HOST)) {
    error = std::string(name) + " must reside in XTBLOOM_MEMORY_HOST for CPU GFN2 SCC transactions";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t validate_host_scc_buffer_header(const xtbloom_const_buffer_t& buf,
                                                 const char* name, std::string& error) {
  return validate_host_scc_buffer_common(buf.data, buf.size_bytes, buf.memory_space, buf.reserved,
                                         name, error);
}

xtbloom_status_t validate_host_scc_buffer_header(const xtbloom_buffer_t& buf, const char* name,
                                                 std::string& error) {
  return validate_host_scc_buffer_common(buf.data, buf.size_bytes, buf.memory_space, buf.reserved,
                                         name, error);
}

xtbloom_status_t validate_sized_host_buffer(const xtbloom_const_buffer_t& buf, bool required,
                                            std::size_t expected_bytes, const char* name,
                                            std::string& error) {
  const xtbloom_status_t status = validate_host_scc_buffer_common(
      buf.data, buf.size_bytes, buf.memory_space, buf.reserved, name, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  if (expected_bytes == 0u) {
    if (buf.size_bytes != 0u) {
      error = std::string(name) + " must be empty when its logical extent is zero";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    return XTBLOOM_STATUS_SUCCESS;
  }
  if (!buffer_is_active(buf)) {
    if (required) {
      error = std::string(name) + " is required for non-empty GFN2 SCC state";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    return XTBLOOM_STATUS_SUCCESS;
  }
  if (buf.data == nullptr || buf.size_bytes != expected_bytes) {
    error = std::string(name) + " byte size does not match the canonical GFN2 SCC state shape";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t validate_sized_host_buffer(const xtbloom_buffer_t& buf, bool required,
                                            std::size_t expected_bytes, const char* name,
                                            std::string& error) {
  const xtbloom_status_t status = validate_host_scc_buffer_common(
      buf.data, buf.size_bytes, buf.memory_space, buf.reserved, name, error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  if (expected_bytes == 0u) {
    if (buf.size_bytes != 0u) {
      error = std::string(name) + " must be empty when its logical extent is zero";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    return XTBLOOM_STATUS_SUCCESS;
  }
  if (!buffer_is_active(buf)) {
    if (required) {
      error = std::string(name) + " is required for non-empty GFN2 SCC state export";
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }
    return XTBLOOM_STATUS_SUCCESS;
  }
  if (buf.data == nullptr || buf.size_bytes != expected_bytes) {
    error = std::string(name) + " byte size does not match the canonical GFN2 SCC state shape";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t build_canonical_scc_state_metadata(const HostRequest& request,
                                                    CanonicalSccStateMetadata& out,
                                                    std::string& error) {
  if (request.shifts_enabled || request.response_enabled) {
    error = "GFN2 SCC initial-state transactions support nonperiodic molecular batches only";
    return XTBLOOM_STATUS_NOT_SUPPORTED;
  }
  for (std::int32_t axes : request.periodic_axes) {
    if (axes != XTBLOOM_PERIODIC_AXES_NONE) {
      error = "GFN2 SCC initial-state transactions support nonperiodic molecular batches only";
      return XTBLOOM_STATUS_NOT_SUPPORTED;
    }
  }
  for (double entry : request.cell_matrices) {
    if (entry != 0.0) {
      error = "GFN2 SCC initial-state transactions reject nonzero periodic cell_matrices";
      return XTBLOOM_STATUS_NOT_SUPPORTED;
    }
  }

  out = {};
  out.info.struct_size = XTBLOOM_GFN2_SCC_STATE_INFO_V1_SIZE;
  out.info.api_version = XTBLOOM_API_VERSION;
  out.info.schema_version = XTBLOOM_GFN2_SCC_STATE_SCHEMA_REDUCED_V1;
  out.info.model = XTBLOOM_MODEL_GFN2_XTB;
  out.info.batch_size = request.batch_size;
  out.info.total_atoms = request.total_atoms;

  std::uint64_t hash = UINT64_C(14695981039346656037);
  static constexpr char kDomain[] = "xtbloom.gfn2.scc_state.reduced_v1";
  fnv1a_update(hash, kDomain, sizeof(kDomain));
  const std::int32_t schema_v1 = XTBLOOM_GFN2_SCC_STATE_SCHEMA_REDUCED_V1;
  const std::int32_t model_gfn2 = XTBLOOM_MODEL_GFN2_XTB;
  fnv1a_pod(hash, schema_v1);
  fnv1a_pod(hash, model_gfn2);

  BasisPlan basis;
  xtbloom_status_t status =
      make_basis_plan(request.batch_size, request.total_atoms, request.atom_offsets.data(),
                      request.atomic_numbers.data(), basis, error);
  if (status != XTBLOOM_STATUS_SUCCESS) {
    return status;
  }
  WavefunctionLayout layout;
  status = make_wavefunction_layout(
      basis, request.atomic_numbers.data(), request.molecular_charges.data(),
      request.unpaired_electrons.data(), request.spin_channels.data(), layout, error);
  if (status != XTBLOOM_STATUS_SUCCESS) {
    return status;
  }

  out.info.total_shells = layout.total_shells;
  out.info.total_orbitals = layout.total_orbitals;
  out.info.total_spin_shells = layout.qsh.element_count;
  out.info.total_spin_atoms = layout.qat.element_count;
  out.info.total_hamiltonian_elements = layout.density.element_count;
  out.shell_offsets = layout.batch_shell_offsets;
  out.orbital_offsets = layout.batch_orbital_offsets;
  out.qsh_offsets = layout.qsh.system_offsets;
  out.qat_offsets = layout.qat.system_offsets;
  out.dipole_offsets = layout.dipole.system_offsets;
  out.quadrupole_offsets = layout.quadrupole.system_offsets;
  out.hamiltonian_offsets = layout.density.system_offsets;
  out.shell_to_atom = basis.shell_to_atom;
  out.spin_channels = layout.spin_channels;
  out.valence_electrons = layout.electron_counts;

  fnv1a_pod(hash, out.info.batch_size);
  fnv1a_pod(hash, out.info.total_atoms);
  fnv1a_pod(hash, out.info.total_shells);
  fnv1a_pod(hash, out.info.total_orbitals);
  fnv1a_pod(hash, out.info.total_spin_shells);
  fnv1a_pod(hash, out.info.total_spin_atoms);
  fnv1a_pod(hash, out.info.total_hamiltonian_elements);
  fnv1a_update(hash, request.atom_offsets.data(),
               request.atom_offsets.size() * sizeof(std::int64_t));
  fnv1a_update(hash, out.shell_offsets.data(), out.shell_offsets.size() * sizeof(std::int64_t));
  fnv1a_update(hash, out.orbital_offsets.data(), out.orbital_offsets.size() * sizeof(std::int64_t));
  fnv1a_update(hash, request.atomic_numbers.data(),
               request.atomic_numbers.size() * sizeof(std::int32_t));
  fnv1a_update(hash, basis.principal_quantum_numbers.data(),
               basis.principal_quantum_numbers.size() * sizeof(std::uint8_t));
  fnv1a_update(hash, basis.angular_momenta.data(),
               basis.angular_momenta.size() * sizeof(std::uint8_t));
  for (std::size_t sys = 0u; sys < static_cast<std::size_t>(request.batch_size); ++sys) {
    fnv1a_pod(hash, canonical_double_bits(request.molecular_charges[sys]));
    fnv1a_pod(hash, request.unpaired_electrons[sys]);
    fnv1a_pod(hash, layout.spin_channels[sys]);
    fnv1a_pod(hash, canonical_double_bits(layout.electron_counts[sys]));
  }
  out.info.representation_hash = hash;
  return XTBLOOM_STATUS_SUCCESS;
}

bool append_batch_and_result_ranges(const xtbloom_batch_t& batch,
                                    const xtbloom_compute_options_t& options,
                                    const xtbloom_batch_result_t* result,
                                    std::vector<ByteRange>& ranges, std::string& error) {
  if (!append_byte_range(&batch, std::min<std::size_t>(batch.struct_size, sizeof(xtbloom_batch_t)),
                         false, ranges, error) ||
      !append_byte_range(
          &options, std::min<std::size_t>(options.struct_size, sizeof(xtbloom_compute_options_t)),
          false, ranges, error)) {
    return false;
  }
  const xtbloom_const_buffer_t inputs[] = {
      batch.atom_offsets,
      batch.atomic_numbers,
      batch.positions,
      batch.molecular_charges,
      batch.unpaired_electrons,
      batch.point_charge_offsets,
      batch.point_charge_positions,
      batch.point_charge_values,
      batch.point_charge_gammas,
      batch.atomic_potential_shifts,
      batch.charge_response_offsets,
      batch.charge_response_matrix,
  };
  for (const auto& buf : inputs) {
    if (!append_byte_range(buf.data, buf.size_bytes, false, ranges, error)) return false;
  }
  if (batch.struct_size >= XTBLOOM_BATCH_V2_SIZE &&
      !append_byte_range(batch.spin_channels.data, batch.spin_channels.size_bytes, false, ranges,
                         error)) {
    return false;
  }
  if (batch.struct_size >= XTBLOOM_BATCH_V3_SIZE) {
    if (!append_byte_range(batch.interaction_descriptors.data,
                           batch.interaction_descriptors.size_bytes, false, ranges, error) ||
        !append_byte_range(batch.interaction_payload.data, batch.interaction_payload.size_bytes,
                           false, ranges, error)) {
      return false;
    }
  }
  if (batch.struct_size >= XTBLOOM_BATCH_V4_SIZE) {
    if (!append_byte_range(batch.cell_matrices.data, batch.cell_matrices.size_bytes, false, ranges,
                           error) ||
        !append_byte_range(batch.periodic_axes.data, batch.periodic_axes.size_bytes, false, ranges,
                           error)) {
      return false;
    }
  }
  if (result != nullptr) {
    if (!append_byte_range(
            result, std::min<std::size_t>(result->struct_size, sizeof(xtbloom_batch_result_t)),
            true, ranges, error)) {
      return false;
    }
    const std::size_t nsys = static_cast<std::size_t>(batch.batch_size);
    const std::size_t natoms = static_cast<std::size_t>(batch.total_atoms);
    const std::size_t npoints = static_cast<std::size_t>(batch.total_point_charges);
    if ((options.flags & XTBLOOM_COMPUTE_ENERGY) != 0u &&
        !append_byte_range(result->energies.data, nsys * sizeof(double), true, ranges, error)) {
      return false;
    }
    if ((options.flags & XTBLOOM_COMPUTE_FORCES) != 0u &&
        !append_byte_range(result->forces.data, natoms * 3u * sizeof(double), true, ranges,
                           error)) {
      return false;
    }
    if ((options.flags & XTBLOOM_COMPUTE_ATOMIC_CHARGES) != 0u &&
        !append_byte_range(result->atomic_charges.data, natoms * sizeof(double), true, ranges,
                           error)) {
      return false;
    }
    if ((options.flags & XTBLOOM_COMPUTE_POINT_CHARGE_FORCES) != 0u && npoints > 0u &&
        !append_byte_range(result->point_charge_forces.data, npoints * 3u * sizeof(double), true,
                           ranges, error)) {
      return false;
    }
    if ((options.flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u &&
        result->struct_size >= XTBLOOM_BATCH_RESULT_V2_SIZE &&
        !append_byte_range(result->dipole_moments.data, nsys * 3u * sizeof(double), true, ranges,
                           error)) {
      return false;
    }
    if (!append_byte_range(result->scc_iterations.data, nsys * sizeof(std::int32_t), true, ranges,
                           error) ||
        !append_byte_range(result->scc_converged.data, nsys * sizeof(std::uint8_t), true, ranges,
                           error) ||
        !append_byte_range(result->per_system_status.data, nsys * sizeof(xtbloom_status_t), true,
                           ranges, error)) {
      return false;
    }
  }
  return true;
}

bool check_transaction_disjointness(const std::vector<ByteRange>& existing,
                                    const std::vector<ByteRange>& added, std::string& error) {
  for (std::size_t i = 0u; i < added.size(); ++i) {
    for (std::size_t j = i + 1u; j < added.size(); ++j) {
      if ((added[i].writable || added[j].writable) && added[i].begin < added[j].end &&
          added[j].begin < added[i].end) {
        error = "GFN2 SCC transaction buffers overlap a writable output buffer";
        return false;
      }
    }
    for (const ByteRange& other : existing) {
      if ((added[i].writable || other.writable) && added[i].begin < other.end &&
          other.begin < added[i].end) {
        error = "GFN2 SCC transaction buffer aliases a batch or result buffer";
        return false;
      }
    }
  }
  return true;
}

}  // namespace

xtbloom_status_t query_gfn2_cpu_scc_state_info(
    const xtbloom_batch_t& batch, const xtbloom_compute_options_t& options,
    xtbloom_gfn2_scc_state_info_t& info, xtbloom_buffer_t shell_offsets,
    xtbloom_buffer_t orbital_offsets, xtbloom_buffer_t valence_electrons, std::string& error) {
  xtbloom_status_t status = validate_host_scc_buffer_header(shell_offsets, "shell_offsets", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = validate_host_scc_buffer_header(orbital_offsets, "orbital_offsets", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = validate_host_scc_buffer_header(valence_electrons, "valence_electrons", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  HostRequest request;
  stage_request(batch, request);
  status = validate_host_numerics(request, error);
  if (status != XTBLOOM_STATUS_SUCCESS) {
    return status;
  }
  CanonicalSccStateMetadata canonical;
  status = build_canonical_scc_state_metadata(request, canonical, error);
  if (status != XTBLOOM_STATUS_SUCCESS) {
    return status;
  }

  const std::size_t offset_bytes =
      (static_cast<std::size_t>(request.batch_size) + 1u) * sizeof(std::int64_t);
  const std::size_t batch_f64_bytes = static_cast<std::size_t>(request.batch_size) * sizeof(double);
  status = validate_sized_host_buffer(shell_offsets, false, offset_bytes, "shell_offsets", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status =
      validate_sized_host_buffer(orbital_offsets, false, offset_bytes, "orbital_offsets", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;
  status = validate_sized_host_buffer(valence_electrons, false, batch_f64_bytes,
                                      "valence_electrons", error);
  if (status != XTBLOOM_STATUS_SUCCESS) return status;

  std::vector<ByteRange> batch_ranges;
  std::vector<ByteRange> query_ranges;
  if (!append_batch_and_result_ranges(batch, options, nullptr, batch_ranges, error) ||
      !append_byte_range(&info, sizeof(xtbloom_gfn2_scc_state_info_t), true, query_ranges, error) ||
      !append_byte_range(shell_offsets.data, shell_offsets.size_bytes, true, query_ranges, error) ||
      !append_byte_range(orbital_offsets.data, orbital_offsets.size_bytes, true, query_ranges,
                         error) ||
      !append_byte_range(valence_electrons.data, valence_electrons.size_bytes, true, query_ranges,
                         error) ||
      !check_transaction_disjointness(batch_ranges, query_ranges, error)) {
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }

  const std::uint32_t caller_size = info.struct_size;
  info = canonical.info;
  info.struct_size = caller_size;
  if (buffer_is_active(shell_offsets)) {
    publish_to_c_buffer(canonical.shell_offsets, shell_offsets);
  }
  if (buffer_is_active(orbital_offsets)) {
    publish_to_c_buffer(canonical.orbital_offsets, orbital_offsets);
  }
  if (buffer_is_active(valence_electrons)) {
    publish_to_c_buffer(canonical.valence_electrons, valence_electrons);
  }
  error.clear();
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t execute_gfn2_cpu_scc_transaction(
    Gfn2CpuExecutionCache& cache, const xtbloom_batch_t& batch,
    const xtbloom_compute_options_t& options, const xtbloom_gfn2_scc_state_view_t* initial_state,
    xtbloom_batch_result_t& result, xtbloom_gfn2_scc_state_export_t* exported_state,
    xtbloom_gfn2_scc_observation_t* observation, std::string& error) {
  try {
    std::lock_guard<std::mutex> lock(cache.impl_->mutex);
    Gfn2CpuExecutionCache::Impl& implementation = *cache.impl_;
    const bool warm_requested = options.struct_size >= XTBLOOM_COMPUTE_OPTIONS_V2_SIZE &&
                                options.scc_start_mode == XTBLOOM_SCC_START_WARM;
    xtbloom_status_t status = XTBLOOM_STATUS_SUCCESS;

    if (initial_state != nullptr) {
      if (warm_requested) {
        error =
            "caller-owned GFN2 SCC initial_state requires XTBLOOM_SCC_START_FRESH and cannot be "
            "combined with XTBLOOM_SCC_START_WARM";
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
      if (initial_state->flags != 0u || initial_state->reserved != 0u) {
        error = "initial_state flags and reserved fields must be zero";
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
      if (initial_state->schema_version != XTBLOOM_GFN2_SCC_STATE_SCHEMA_REDUCED_V1 ||
          initial_state->model != XTBLOOM_MODEL_GFN2_XTB) {
        error = "initial_state schema_version or model is unsupported";
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
      status = validate_host_scc_buffer_header(initial_state->shell_offsets,
                                               "initial_state.shell_offsets", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(initial_state->orbital_offsets,
                                               "initial_state.orbital_offsets", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(initial_state->valence_electrons,
                                               "initial_state.valence_electrons", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(initial_state->shell_charges,
                                               "initial_state.shell_charges", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(initial_state->atomic_dipoles,
                                               "initial_state.atomic_dipoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(initial_state->atomic_quadrupoles,
                                               "initial_state.atomic_quadrupoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    }
    if (exported_state != nullptr) {
      if (exported_state->reserved != 0u) {
        error = "exported_state.reserved must be zero";
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
      status = validate_host_scc_buffer_header(exported_state->shell_offsets,
                                               "exported_state.shell_offsets", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(exported_state->orbital_offsets,
                                               "exported_state.orbital_offsets", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(exported_state->valence_electrons,
                                               "exported_state.valence_electrons", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(exported_state->shell_charges,
                                               "exported_state.shell_charges", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(exported_state->atomic_dipoles,
                                               "exported_state.atomic_dipoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(exported_state->atomic_quadrupoles,
                                               "exported_state.atomic_quadrupoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    }
    if (observation != nullptr) {
      if (observation->flags != 0u || observation->reserved != 0u) {
        error = "observation flags and reserved fields must be zero";
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
      status = validate_host_scc_buffer_header(observation->consumed_shell_charges,
                                               "observation.consumed_shell_charges", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(observation->consumed_atomic_charges,
                                               "observation.consumed_atomic_charges", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(observation->consumed_atomic_dipoles,
                                               "observation.consumed_atomic_dipoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(observation->consumed_atomic_quadrupoles,
                                               "observation.consumed_atomic_quadrupoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(observation->first_hamiltonian,
                                               "observation.first_hamiltonian", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(observation->first_residual_rms,
                                               "observation.first_residual_rms", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_host_scc_buffer_header(observation->first_residual_max,
                                               "observation.first_residual_max", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
    }

    stage_request(batch, implementation.request);
    status = validate_host_numerics(implementation.request, error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }

    if (implementation.precision_policy != CpuPrecisionPolicy::kFloat64) {
      error = "GFN2 SCC initial-state transactions require the FP64 CPU precision policy";
      return XTBLOOM_STATUS_NOT_SUPPORTED;
    }

    CanonicalSccStateMetadata canonical;
    status = build_canonical_scc_state_metadata(implementation.request, canonical, error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }

    const std::size_t offset_bytes =
        (static_cast<std::size_t>(canonical.info.batch_size) + 1u) * sizeof(std::int64_t);
    const std::size_t batch_f64_bytes =
        static_cast<std::size_t>(canonical.info.batch_size) * sizeof(double);
    const std::size_t qsh_bytes =
        static_cast<std::size_t>(canonical.info.total_spin_shells) * sizeof(double);
    const std::size_t qat_bytes =
        static_cast<std::size_t>(canonical.info.total_spin_atoms) * sizeof(double);
    const std::size_t dipole_bytes =
        static_cast<std::size_t>(canonical.info.total_spin_atoms) * 3u * sizeof(double);
    const std::size_t quadrupole_bytes =
        static_cast<std::size_t>(canonical.info.total_spin_atoms) * 6u * sizeof(double);
    const std::size_t hamiltonian_bytes =
        static_cast<std::size_t>(canonical.info.total_hamiltonian_elements) * sizeof(double);

    std::vector<ByteRange> base_ranges;
    std::vector<ByteRange> tx_ranges;
    if (!append_batch_and_result_ranges(batch, options, &result, base_ranges, error)) {
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }

    std::vector<double> staged_qsh;
    std::vector<double> staged_dipole;
    std::vector<double> staged_quadrupole;
    std::vector<SystemInitialSccStateSlice> initial_slices;

    if (initial_state != nullptr) {
      if (initial_state->batch_size != canonical.info.batch_size ||
          initial_state->total_atoms != canonical.info.total_atoms ||
          initial_state->total_shells != canonical.info.total_shells ||
          initial_state->total_orbitals != canonical.info.total_orbitals ||
          initial_state->total_spin_shells != canonical.info.total_spin_shells ||
          initial_state->total_spin_atoms != canonical.info.total_spin_atoms ||
          initial_state->representation_hash != canonical.info.representation_hash) {
        error =
            "initial_state topology, basis, charge/spin counts, or representation_hash does not "
            "match the target GFN2 batch";
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
      status = validate_sized_host_buffer(initial_state->shell_offsets, false, offset_bytes,
                                          "initial_state.shell_offsets", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(initial_state->orbital_offsets, false, offset_bytes,
                                          "initial_state.orbital_offsets", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(initial_state->valence_electrons, false, batch_f64_bytes,
                                          "initial_state.valence_electrons", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(initial_state->shell_charges, true, qsh_bytes,
                                          "initial_state.shell_charges", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(initial_state->atomic_dipoles, true, dipole_bytes,
                                          "initial_state.atomic_dipoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(initial_state->atomic_quadrupoles, true, quadrupole_bytes,
                                          "initial_state.atomic_quadrupoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;

      if (!append_byte_range(initial_state, sizeof(xtbloom_gfn2_scc_state_view_t), false, tx_ranges,
                             error) ||
          !append_byte_range(initial_state->shell_offsets.data,
                             initial_state->shell_offsets.size_bytes, false, tx_ranges, error) ||
          !append_byte_range(initial_state->orbital_offsets.data,
                             initial_state->orbital_offsets.size_bytes, false, tx_ranges, error) ||
          !append_byte_range(initial_state->valence_electrons.data,
                             initial_state->valence_electrons.size_bytes, false, tx_ranges,
                             error) ||
          !append_byte_range(initial_state->shell_charges.data,
                             initial_state->shell_charges.size_bytes, false, tx_ranges, error) ||
          !append_byte_range(initial_state->atomic_dipoles.data,
                             initial_state->atomic_dipoles.size_bytes, false, tx_ranges, error) ||
          !append_byte_range(initial_state->atomic_quadrupoles.data,
                             initial_state->atomic_quadrupoles.size_bytes, false, tx_ranges,
                             error)) {
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }

      if (buffer_is_active(initial_state->shell_offsets)) {
        std::vector<std::int64_t> check_offsets;
        copy_from_c_buffer(initial_state->shell_offsets, canonical.shell_offsets.size(),
                           check_offsets);
        if (check_offsets != canonical.shell_offsets) {
          error = "initial_state.shell_offsets does not match the batch GFN2 shell partition";
          return XTBLOOM_STATUS_INVALID_ARGUMENT;
        }
      }
      if (buffer_is_active(initial_state->orbital_offsets)) {
        std::vector<std::int64_t> check_offsets;
        copy_from_c_buffer(initial_state->orbital_offsets, canonical.orbital_offsets.size(),
                           check_offsets);
        if (check_offsets != canonical.orbital_offsets) {
          error = "initial_state.orbital_offsets does not match the batch GFN2 AO partition";
          return XTBLOOM_STATUS_INVALID_ARGUMENT;
        }
      }
      if (buffer_is_active(initial_state->valence_electrons)) {
        std::vector<double> check_electrons;
        copy_from_c_buffer(initial_state->valence_electrons, canonical.valence_electrons.size(),
                           check_electrons);
        for (std::size_t sys = 0u; sys < check_electrons.size(); ++sys) {
          if (!std::isfinite(check_electrons[sys]) ||
              std::abs(check_electrons[sys] - canonical.valence_electrons[sys]) > 1e-12) {
            error = "initial_state.valence_electrons disagrees with batch valence electron count";
            return XTBLOOM_STATUS_INVALID_ARGUMENT;
          }
        }
      }

      copy_from_c_buffer(initial_state->shell_charges,
                         static_cast<std::size_t>(canonical.info.total_spin_shells), staged_qsh);
      copy_from_c_buffer(initial_state->atomic_dipoles,
                         static_cast<std::size_t>(canonical.info.total_spin_atoms) * 3u,
                         staged_dipole);
      copy_from_c_buffer(initial_state->atomic_quadrupoles,
                         static_cast<std::size_t>(canonical.info.total_spin_atoms) * 6u,
                         staged_quadrupole);
      for (double v : staged_qsh) {
        if (!std::isfinite(v)) {
          error = "initial_state.shell_charges contains NaN or infinity";
          return XTBLOOM_STATUS_INVALID_ARGUMENT;
        }
      }
      for (double v : staged_dipole) {
        if (!std::isfinite(v)) {
          error = "initial_state.atomic_dipoles contains NaN or infinity";
          return XTBLOOM_STATUS_INVALID_ARGUMENT;
        }
      }
      for (double v : staged_quadrupole) {
        if (!std::isfinite(v)) {
          error = "initial_state.atomic_quadrupoles contains NaN or infinity";
          return XTBLOOM_STATUS_INVALID_ARGUMENT;
        }
      }
      for (std::size_t sys = 0u; sys < static_cast<std::size_t>(canonical.info.batch_size); ++sys) {
        const std::int64_t atom_begin = implementation.request.atom_offsets[sys];
        const std::int64_t atoms = implementation.request.atom_offsets[sys + 1u] - atom_begin;
        const std::int64_t shell_begin = canonical.shell_offsets[sys];
        const std::int64_t shells = canonical.shell_offsets[sys + 1u] - shell_begin;
        const std::int64_t qsh_base = canonical.qsh_offsets[sys];
        const std::int32_t channels = canonical.spin_channels[sys];
        std::vector<double> atom_sums(static_cast<std::size_t>(channels * atoms), 0.0);
        for (std::int32_t ch = 0; ch < channels; ++ch) {
          for (std::int64_t ls = 0; ls < shells; ++ls) {
            const std::int64_t la =
                canonical.shell_to_atom[static_cast<std::size_t>(shell_begin + ls)] - atom_begin;
            double& target = atom_sums[static_cast<std::size_t>(ch * atoms + la)];
            target += staged_qsh[static_cast<std::size_t>(qsh_base + ch * shells + ls)];
            if (!std::isfinite(target)) {
              error = "initial_state shell-charge sum per atom overflowed floating-point range";
              return XTBLOOM_STATUS_INVALID_ARGUMENT;
            }
          }
        }
      }

      initial_slices.resize(static_cast<std::size_t>(canonical.info.batch_size));
      for (std::size_t sys = 0u; sys < initial_slices.size(); ++sys) {
        initial_slices[sys].qsh = staged_qsh.data() + canonical.qsh_offsets[sys];
        initial_slices[sys].dipole = staged_dipole.data() + canonical.dipole_offsets[sys];
        initial_slices[sys].quadrupole =
            staged_quadrupole.data() + canonical.quadrupole_offsets[sys];
      }
    }

    if (exported_state != nullptr) {
      status = validate_sized_host_buffer(exported_state->shell_offsets, false, offset_bytes,
                                          "exported_state.shell_offsets", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(exported_state->orbital_offsets, false, offset_bytes,
                                          "exported_state.orbital_offsets", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(exported_state->valence_electrons, false, batch_f64_bytes,
                                          "exported_state.valence_electrons", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(exported_state->shell_charges, true, qsh_bytes,
                                          "exported_state.shell_charges", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(exported_state->atomic_dipoles, true, dipole_bytes,
                                          "exported_state.atomic_dipoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status =
          validate_sized_host_buffer(exported_state->atomic_quadrupoles, true, quadrupole_bytes,
                                     "exported_state.atomic_quadrupoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;

      if (!append_byte_range(exported_state, sizeof(xtbloom_gfn2_scc_state_export_t), true,
                             tx_ranges, error) ||
          !append_byte_range(exported_state->shell_offsets.data,
                             exported_state->shell_offsets.size_bytes, true, tx_ranges, error) ||
          !append_byte_range(exported_state->orbital_offsets.data,
                             exported_state->orbital_offsets.size_bytes, true, tx_ranges, error) ||
          !append_byte_range(exported_state->valence_electrons.data,
                             exported_state->valence_electrons.size_bytes, true, tx_ranges,
                             error) ||
          !append_byte_range(exported_state->shell_charges.data,
                             exported_state->shell_charges.size_bytes, true, tx_ranges, error) ||
          !append_byte_range(exported_state->atomic_dipoles.data,
                             exported_state->atomic_dipoles.size_bytes, true, tx_ranges, error) ||
          !append_byte_range(exported_state->atomic_quadrupoles.data,
                             exported_state->atomic_quadrupoles.size_bytes, true, tx_ranges,
                             error)) {
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
    }

    if (observation != nullptr) {
      status = validate_sized_host_buffer(observation->consumed_shell_charges, false, qsh_bytes,
                                          "observation.consumed_shell_charges", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(observation->consumed_atomic_charges, false, qat_bytes,
                                          "observation.consumed_atomic_charges", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(observation->consumed_atomic_dipoles, false, dipole_bytes,
                                          "observation.consumed_atomic_dipoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(observation->consumed_atomic_quadrupoles, false,
                                          quadrupole_bytes,
                                          "observation.consumed_atomic_quadrupoles", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(observation->first_hamiltonian, false, hamiltonian_bytes,
                                          "observation.first_hamiltonian", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(observation->first_residual_rms, false, batch_f64_bytes,
                                          "observation.first_residual_rms", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;
      status = validate_sized_host_buffer(observation->first_residual_max, false, batch_f64_bytes,
                                          "observation.first_residual_max", error);
      if (status != XTBLOOM_STATUS_SUCCESS) return status;

      if (!append_byte_range(observation, sizeof(xtbloom_gfn2_scc_observation_t), false, tx_ranges,
                             error) ||
          !append_byte_range(observation->consumed_shell_charges.data,
                             observation->consumed_shell_charges.size_bytes, true, tx_ranges,
                             error) ||
          !append_byte_range(observation->consumed_atomic_charges.data,
                             observation->consumed_atomic_charges.size_bytes, true, tx_ranges,
                             error) ||
          !append_byte_range(observation->consumed_atomic_dipoles.data,
                             observation->consumed_atomic_dipoles.size_bytes, true, tx_ranges,
                             error) ||
          !append_byte_range(observation->consumed_atomic_quadrupoles.data,
                             observation->consumed_atomic_quadrupoles.size_bytes, true, tx_ranges,
                             error) ||
          !append_byte_range(observation->first_hamiltonian.data,
                             observation->first_hamiltonian.size_bytes, true, tx_ranges, error) ||
          !append_byte_range(observation->first_residual_rms.data,
                             observation->first_residual_rms.size_bytes, true, tx_ranges, error) ||
          !append_byte_range(observation->first_residual_max.data,
                             observation->first_residual_max.size_bytes, true, tx_ranges, error)) {
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
    }

    if (!check_transaction_disjointness(base_ranges, tx_ranges, error)) {
      return XTBLOOM_STATUS_INVALID_ARGUMENT;
    }

    make_system_keys(implementation.request, options, implementation.requested_keys);
    if (warm_requested) {
      if (implementation.requested_keys != implementation.keys ||
          !implementation.systems_ready_for_warm) {
        error =
            "CPU WARM SCC start requires a previous fully converged call with identical "
            "topology and compute options";
        return XTBLOOM_STATUS_INVALID_ARGUMENT;
      }
    }
    status = implementation.ensure_backend(error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<SystemFirstStepObservation> system_observations;
    std::vector<double> exported_qsh;
    std::vector<double> exported_dipole;
    std::vector<double> exported_quadrupole;
    std::vector<double> obs_qsh;
    std::vector<double> obs_qat;
    std::vector<double> obs_dipole;
    std::vector<double> obs_quadrupole;
    std::vector<double> obs_hamiltonian;
    std::vector<double> obs_rms;
    std::vector<double> obs_max;

    if (exported_state != nullptr) {
      exported_qsh.assign(static_cast<std::size_t>(canonical.info.total_spin_shells), nan);
      exported_dipole.assign(static_cast<std::size_t>(canonical.info.total_spin_atoms) * 3u, nan);
      exported_quadrupole.assign(static_cast<std::size_t>(canonical.info.total_spin_atoms) * 6u,
                                 nan);
    }
    if (observation != nullptr) {
      system_observations.resize(static_cast<std::size_t>(implementation.request.batch_size));
      if (buffer_is_active(observation->consumed_shell_charges)) {
        obs_qsh.assign(static_cast<std::size_t>(canonical.info.total_spin_shells), nan);
      }
      if (buffer_is_active(observation->consumed_atomic_charges)) {
        obs_qat.assign(static_cast<std::size_t>(canonical.info.total_spin_atoms), nan);
      }
      if (buffer_is_active(observation->consumed_atomic_dipoles)) {
        obs_dipole.assign(static_cast<std::size_t>(canonical.info.total_spin_atoms) * 3u, nan);
      }
      if (buffer_is_active(observation->consumed_atomic_quadrupoles)) {
        obs_quadrupole.assign(static_cast<std::size_t>(canonical.info.total_spin_atoms) * 6u, nan);
      }
      if (buffer_is_active(observation->first_hamiltonian)) {
        obs_hamiltonian.assign(static_cast<std::size_t>(canonical.info.total_hamiltonian_elements),
                               nan);
      }
      if (buffer_is_active(observation->first_residual_rms)) {
        obs_rms.assign(static_cast<std::size_t>(canonical.info.batch_size), nan);
      }
      if (buffer_is_active(observation->first_residual_max)) {
        obs_max.assign(static_cast<std::size_t>(canonical.info.batch_size), nan);
      }
    }

    implementation.prepare_staging(options.flags);
    status = implementation.ensure_systems(implementation.requested_keys, error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }

    implementation.systems_ready_for_warm = false;
    Gfn2CpuExecutionCache::Impl::InferenceJob job{
        implementation, options, initial_state != nullptr ? &initial_slices : nullptr,
        observation != nullptr ? &system_observations : nullptr};
    implementation.workers->parallel_for(
        static_cast<std::size_t>(implementation.request.batch_size), &job,
        &Gfn2CpuExecutionCache::Impl::infer_system);

    const HostRequest& request = implementation.request;
    bool all_converged = true;
    for (std::int64_t system = 0; system < request.batch_size; ++system) {
      const std::size_t index = static_cast<std::size_t>(system);
      const std::int64_t atom_begin = request.atom_offsets[index];
      const std::int64_t point_begin = request.point_offsets[index];
      const std::int64_t point_end = request.point_offsets[index + 1u];
      const std::int64_t points = point_end - point_begin;
      SystemOutput& output = implementation.outputs[index];
      status = implementation.inference_statuses[index];
      implementation.iterations[index] = output.iterations;
      if (status != XTBLOOM_STATUS_SUCCESS) {
        if (status == XTBLOOM_STATUS_SCC_NOT_CONVERGED ||
            status == XTBLOOM_STATUS_EIGENSOLVER_FAILED) {
          implementation.system_statuses[index] = status;
          all_converged = false;
          continue;
        }
        if (!implementation.system_errors[index].empty()) {
          error = implementation.system_errors[index];
        } else if (implementation.task_failures[index] ==
                   Gfn2CpuExecutionCache::Impl::TaskFailure::kAllocation) {
          error = "failed to allocate CPU GFN2 per-system inference state";
        } else if (implementation.task_failures[index] ==
                   Gfn2CpuExecutionCache::Impl::TaskFailure::kUnknown) {
          error = "unknown exception while executing a CPU GFN2 batch member";
        } else {
          error = "CPU GFN2 batch member failed without a diagnostic";
        }
        return status;
      }

      implementation.system_statuses[index] = XTBLOOM_STATUS_SUCCESS;
      implementation.converged[index] = 1u;
      if ((options.flags & XTBLOOM_COMPUTE_ENERGY) != 0u) {
        implementation.energies[index] = output.energy;
      }
      if ((options.flags & XTBLOOM_COMPUTE_FORCES) != 0u) {
        std::copy(output.forces.begin(), output.forces.end(),
                  implementation.forces.begin() + 3 * atom_begin);
      }
      if ((options.flags & XTBLOOM_COMPUTE_ATOMIC_CHARGES) != 0u) {
        std::copy(output.atomic_charges.begin(), output.atomic_charges.end(),
                  implementation.atomic_charges.begin() + atom_begin);
      }
      if ((options.flags & XTBLOOM_COMPUTE_POINT_CHARGE_FORCES) != 0u && points != 0) {
        std::copy(output.point_forces.begin(), output.point_forces.end(),
                  implementation.point_forces.begin() + 3 * point_begin);
      }
      if ((options.flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u) {
        std::copy_n(output.dipole_moments.begin(), 3,
                    implementation.dipole_moments.begin() + 3 * index);
      }
    }

    if (exported_state != nullptr) {
      for (std::size_t sys = 0u; sys < static_cast<std::size_t>(canonical.info.batch_size); ++sys) {
        if (implementation.converged[sys] == 0u) continue;
        const SystemExecution& system = *implementation.systems[sys];
        std::copy_n(system.wavefunction.qsh,
                    static_cast<std::size_t>(system.wavefunction_layout.qsh.element_count),
                    exported_qsh.data() + canonical.qsh_offsets[sys]);
        std::copy_n(system.wavefunction.dipole,
                    static_cast<std::size_t>(system.wavefunction_layout.dipole.element_count),
                    exported_dipole.data() + canonical.dipole_offsets[sys]);
        std::copy_n(system.wavefunction.quadrupole,
                    static_cast<std::size_t>(system.wavefunction_layout.quadrupole.element_count),
                    exported_quadrupole.data() + canonical.quadrupole_offsets[sys]);
      }
    }

    if (observation != nullptr) {
      for (std::size_t sys = 0u; sys < system_observations.size(); ++sys) {
        const SystemFirstStepObservation& so = system_observations[sys];
        if (!obs_qsh.empty()) {
          std::copy(so.consumed_qsh.begin(), so.consumed_qsh.end(),
                    obs_qsh.begin() + canonical.qsh_offsets[sys]);
        }
        if (!obs_qat.empty()) {
          std::copy(so.consumed_qat.begin(), so.consumed_qat.end(),
                    obs_qat.begin() + canonical.qat_offsets[sys]);
        }
        if (!obs_dipole.empty()) {
          std::copy(so.consumed_dipole.begin(), so.consumed_dipole.end(),
                    obs_dipole.begin() + canonical.dipole_offsets[sys]);
        }
        if (!obs_quadrupole.empty()) {
          std::copy(so.consumed_quadrupole.begin(), so.consumed_quadrupole.end(),
                    obs_quadrupole.begin() + canonical.quadrupole_offsets[sys]);
        }
        if (!obs_hamiltonian.empty()) {
          std::copy(so.first_hamiltonian.begin(), so.first_hamiltonian.end(),
                    obs_hamiltonian.begin() + canonical.hamiltonian_offsets[sys]);
        }
        if (!obs_rms.empty()) obs_rms[sys] = so.first_residual_rms;
        if (!obs_max.empty()) obs_max[sys] = so.first_residual_max;
      }
    }

    if ((options.flags & XTBLOOM_COMPUTE_ENERGY) != 0u) {
      publish_to_c_buffer(implementation.energies, result.energies);
    }
    if ((options.flags & XTBLOOM_COMPUTE_FORCES) != 0u) {
      publish_to_c_buffer(implementation.forces, result.forces);
    }
    if ((options.flags & XTBLOOM_COMPUTE_ATOMIC_CHARGES) != 0u) {
      publish_to_c_buffer(implementation.atomic_charges, result.atomic_charges);
    }
    if ((options.flags & XTBLOOM_COMPUTE_POINT_CHARGE_FORCES) != 0u) {
      publish_to_c_buffer(implementation.point_forces, result.point_charge_forces);
    }
    if ((options.flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u) {
      publish_to_c_buffer(implementation.dipole_moments, result.dipole_moments);
    }
    publish_to_c_buffer(implementation.iterations, result.scc_iterations);
    publish_to_c_buffer(implementation.converged, result.scc_converged);
    publish_to_c_buffer(implementation.system_statuses, result.per_system_status);
    result.flags = static_cast<std::uint32_t>((options.flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u
                                                  ? XTBLOOM_RESULT_DIPOLE_MOMENTS
                                                  : 0u);

    if (exported_state != nullptr) {
      exported_state->schema_version = XTBLOOM_GFN2_SCC_STATE_SCHEMA_REDUCED_V1;
      exported_state->model = XTBLOOM_MODEL_GFN2_XTB;
      exported_state->batch_size = canonical.info.batch_size;
      exported_state->total_atoms = canonical.info.total_atoms;
      exported_state->total_shells = canonical.info.total_shells;
      exported_state->total_orbitals = canonical.info.total_orbitals;
      exported_state->total_spin_shells = canonical.info.total_spin_shells;
      exported_state->total_spin_atoms = canonical.info.total_spin_atoms;
      exported_state->representation_hash = canonical.info.representation_hash;
      exported_state->valid = all_converged ? 1u : 0u;
      if (buffer_is_active(exported_state->shell_offsets)) {
        publish_to_c_buffer(canonical.shell_offsets, exported_state->shell_offsets);
      }
      if (buffer_is_active(exported_state->orbital_offsets)) {
        publish_to_c_buffer(canonical.orbital_offsets, exported_state->orbital_offsets);
      }
      if (buffer_is_active(exported_state->valence_electrons)) {
        publish_to_c_buffer(canonical.valence_electrons, exported_state->valence_electrons);
      }
      publish_to_c_buffer(exported_qsh, exported_state->shell_charges);
      publish_to_c_buffer(exported_dipole, exported_state->atomic_dipoles);
      publish_to_c_buffer(exported_quadrupole, exported_state->atomic_quadrupoles);
    }

    if (observation != nullptr) {
      if (buffer_is_active(observation->consumed_shell_charges)) {
        publish_to_c_buffer(obs_qsh, observation->consumed_shell_charges);
      }
      if (buffer_is_active(observation->consumed_atomic_charges)) {
        publish_to_c_buffer(obs_qat, observation->consumed_atomic_charges);
      }
      if (buffer_is_active(observation->consumed_atomic_dipoles)) {
        publish_to_c_buffer(obs_dipole, observation->consumed_atomic_dipoles);
      }
      if (buffer_is_active(observation->consumed_atomic_quadrupoles)) {
        publish_to_c_buffer(obs_quadrupole, observation->consumed_atomic_quadrupoles);
      }
      if (buffer_is_active(observation->first_hamiltonian)) {
        publish_to_c_buffer(obs_hamiltonian, observation->first_hamiltonian);
      }
      if (buffer_is_active(observation->first_residual_rms)) {
        publish_to_c_buffer(obs_rms, observation->first_residual_rms);
      }
      if (buffer_is_active(observation->first_residual_max)) {
        publish_to_c_buffer(obs_max, observation->first_residual_max);
      }
    }

    implementation.systems_ready_for_warm = all_converged;
    error.clear();
    return XTBLOOM_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    error = "failed to allocate CPU GFN2 SCC transaction staging";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  }
}

#if defined(XTBLOOM_CPU_WORKER_TEARDOWN_TESTING)
void set_gfn2_cpu_worker_tss_hook(Gfn2CpuWorkerTssHook hook) noexcept {
  g_test_background_tss_hook.store(hook, std::memory_order_release);
}

void reset_gfn2_cpu_worker_teardown_test_counters() noexcept {
  g_test_background_eigensolver_runs.store(0u, std::memory_order_relaxed);
  g_test_background_thread_cleanups.store(0u, std::memory_order_relaxed);
  g_test_provider_requires_thread_cleanup.store(false, std::memory_order_relaxed);
}

std::size_t gfn2_cpu_test_background_eigensolver_runs() noexcept {
  return g_test_background_eigensolver_runs.load(std::memory_order_relaxed);
}

std::size_t gfn2_cpu_test_background_thread_cleanups() noexcept {
  return g_test_background_thread_cleanups.load(std::memory_order_relaxed);
}

bool gfn2_cpu_test_provider_requires_thread_cleanup() noexcept {
  return g_test_provider_requires_thread_cleanup.load(std::memory_order_relaxed);
}
#endif

}  // namespace xtbloom::detail
