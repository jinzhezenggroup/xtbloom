#ifndef XTBLOOM_RUNTIME_GFN2_CUDA_HOST_PLANS_CUH
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#define XTBLOOM_RUNTIME_GFN2_CUDA_HOST_PLANS_CUH

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "backends/cuda/gfn2_d4.cuh"
#include "backends/cuda/gfn2_integral_tasks.hpp"
#include "backends/cuda/gfn2_scc_iteration_initialize.cuh"
#include "backends/cuda/gfn2_scc_setup_inputs.cuh"
#include "model/gfn1/basis.hpp"
#include "model/gfn1/coordination.hpp"
#include "model/gfn1/d3.hpp"
#include "model/gfn1/es2.hpp"
#include "model/gfn1/es3.hpp"
#include "model/gfn1/external_point_charges.hpp"
#include "model/gfn1/h0.hpp"
#include "model/gfn1/halogen.hpp"
#include "model/gfn1/integrals.hpp"
#include "model/gfn1/mulliken.hpp"
#include "model/gfn1/repulsion.hpp"
#include "model/gfn1/scc_driver.hpp"
#include "model/gfn1/scc_mixer.hpp"
#include "model/gfn1/spin.hpp"
#include "model/gfn1/wavefunction.hpp"
#include "model/gfn2/aes2.hpp"
#include "model/gfn2/basis.hpp"
#include "model/gfn2/coordination.hpp"
#include "model/gfn2/d4.hpp"
#include "model/gfn2/eigensolver.hpp"
#include "model/gfn2/es2.hpp"
#include "model/gfn2/es3.hpp"
#include "model/gfn2/external_point_charges.hpp"
#include "model/gfn2/h0.hpp"
#include "model/gfn2/integrals.hpp"
#include "model/gfn2/lattice.hpp"
#include "model/gfn2/mulliken.hpp"
#include "model/gfn2/periodic_embedding.hpp"
#include "model/gfn2/repulsion.hpp"
#include "model/gfn2/scc_driver.hpp"
#include "model/gfn2/scc_mixer.hpp"
#include "model/gfn2/wavefunction.hpp"
#include "runtime/gfn2_cuda_execution.hpp"
#include "runtime/gfn2_cuda_memory_primitives.cuh"
#include "runtime/gfn2_cuda_topology_staging.hpp"

namespace xtbloom::detail::cuda_exec {

Gfn2CudaSccStartMode public_scc_start_mode(const xtbloom_compute_options_t& options) noexcept;
bool has_compute_options_v3(const xtbloom_compute_options_t& options) noexcept;
xtbloom_scc_mixer_t public_scc_mixer(const xtbloom_compute_options_t& options) noexcept;
std::int32_t public_scc_mixer_history(const xtbloom_compute_options_t& options) noexcept;
double public_scc_mixer_damping(const xtbloom_compute_options_t& options) noexcept;
xtbloom_determinism_t public_determinism(const xtbloom_compute_options_t& options) noexcept;

xtbloom_status_t validate_public_execution_policy(const xtbloom_compute_options_t& options,
                                                  std::string& error);
xtbloom_status_t configured_integral_task_schedule(
    const cuda::Gfn2IntegralTaskAccounting& accounting, bool& compact, std::string& error);
xtbloom_status_t validate_nonblocking_interaction_staging(const xtbloom_batch_t& batch,
                                                          std::string& error);

struct TopologyKey {
  xtbloom_model_t model = XTBLOOM_MODEL_GFN2_XTB;
  std::vector<std::int64_t> atom_offsets;
  std::vector<std::int32_t> atomic_numbers;
  std::vector<double> molecular_charges;
  std::vector<std::int32_t> unpaired_electrons;
  std::vector<std::int32_t> spin_channels;
  std::vector<std::int64_t> point_offsets;
  std::vector<std::int64_t> response_offsets;
  std::uint32_t flags = 0u;
  std::int32_t maximum_iterations = 0;
  double charge_tolerance = 0.0;
  double energy_tolerance = 0.0;
  double electronic_temperature = 0.0;
  xtbloom_scc_mixer_t scc_mixer = XTBLOOM_SCC_MIXER_MODIFIED_BROYDEN;
  std::int32_t scc_mixer_history = kDefaultMixerHistory;
  double scc_mixer_damping = kDefaultMixerDamping;
  xtbloom_determinism_t determinism = XTBLOOM_DETERMINISM_DEFAULT;
  bool periodic_enabled = false;
  bool native_lattice_enabled = false;
  std::vector<double> cell_matrices;
  std::vector<std::int32_t> periodic_axes;

  [[nodiscard]] std::uint64_t fingerprint() const noexcept;
};

xtbloom_status_t validate_offsets(const char* name, const std::vector<std::int64_t>& offsets,
                                  std::int64_t batch_size, std::int64_t total,
                                  bool require_nonempty, std::string& error);

xtbloom_status_t populate_host_native_lattice_key(const xtbloom_batch_t& batch, TopologyKey& key,
                                                  std::string& error);

xtbloom_status_t make_topology_key(const xtbloom_batch_t& batch,
                                   const xtbloom_compute_options_t& options, TopologyKey& key,
                                   std::vector<double>& positions,
                                   std::vector<double>& point_positions,
                                   std::vector<double>& point_values,
                                   std::vector<double>& point_gammas,
                                   std::vector<double>& periodic_shifts,
                                   std::vector<double>& periodic_response, std::string& error);

xtbloom_status_t make_topology_only_seed(
    const Gfn2CudaTopologyHostSnapshot& snapshot, const xtbloom_compute_options_t& options,
    TopologyKey& key, std::vector<double>& positions, std::vector<double>& point_positions,
    std::vector<double>& point_values, std::vector<double>& point_gammas,
    std::vector<double>& periodic_shifts, std::vector<double>& periodic_response,
    std::string& error);

bool topology_snapshot_matches(const Gfn2CudaTopologyHostSnapshot& snapshot,
                               const xtbloom_compute_options_t& options,
                               const TopologyKey& key) noexcept;

struct HostPlanByteBreakdown {
  std::size_t common_plan_vectors = 0u;
  std::size_t gfn1_plan_vectors = 0u;
  std::size_t common_model_plans = 0u;
  std::size_t gfn1_model_plans = 0u;
  std::size_t numerical_vectors = 0u;
  std::size_t gfn1_expanded_parameters = 0u;
  std::size_t gfn2_wavefunction_arena = 0u;
  std::size_t gfn1_wavefunction_arena = 0u;

  [[nodiscard]] std::size_t total() const noexcept {
    return common_plan_vectors + gfn1_plan_vectors + common_model_plans + gfn1_model_plans +
           numerical_vectors + gfn1_expanded_parameters + gfn2_wavefunction_arena +
           gfn1_wavefunction_arena;
  }
};

struct HostPlans {
  TopologyKey key;
  std::uint64_t fingerprint = 0u;
  std::uint64_t plan_token = 0u;
  std::uint64_t geometry_generation = kInitialGeometryGeneration;

  gfn2::BasisPlan basis;
  gfn2::IntegralPlan integrals;
  gfn2::CoordinationPlan coordination;
  gfn2::RepulsionPlan repulsion;
  gfn2::H0Plan h0;
  cuda::Gfn2IntegralHostTaskDomains integral_task_domains;
  gfn2::WavefunctionLayout wavefunction_layout;
  gfn2::ES2Plan es2;
  gfn2::ES3Plan es3;
  gfn2::AES2Plan aes2;
  gfn2::MullikenPlan mulliken;
  gfn2::EigensolverPlan eigensolver;
  gfn2::SccMixerPlan mixer;
  gfn2::D4Plan d4;
  gfn2::ExternalPointChargePlan external;
  gfn2::PeriodicEmbeddingPlan periodic;
  gfn2::PeriodicShortRangePlan native_periodic;
  gfn2::PeriodicIntegralPlan native_integrals;
  gfn2::SccDriverPlan driver;

  gfn1::H0Plan gfn1_h0;
  gfn1::WavefunctionLayout gfn1_wavefunction_layout;
  gfn1::ES3Plan gfn1_es3;
  gfn1::SpinPopulationLayout gfn1_spin_layout;
  gfn1::SpinPolarizationPlan gfn1_spin;
  gfn1::MullikenPlan gfn1_mulliken;
  gfn1::SccMixerPlan gfn1_mixer;
  gfn1::ExternalPointChargePlan gfn1_external;
  gfn1::SccDriverPlan gfn1_driver;
  gfn1::RepulsionPlan gfn1_repulsion;
  gfn1::D3Plan gfn1_d3;
  gfn1::HalogenPlan gfn1_halogen;
  std::vector<std::uint8_t> gfn1_d3_reference_counts;
  std::vector<double> gfn1_d3_reference_cn;
  std::vector<double> gfn1_halogen_scaled_radii;
  std::vector<double> gfn1_halogen_bond_strength;
  std::vector<std::uint8_t> gfn1_halogen_donor;
  std::vector<std::uint8_t> gfn1_halogen_acceptor;
  PinnedArena gfn1_wavefunction_storage;
  gfn1::WavefunctionView gfn1_wavefunction{};

  bool d4_enabled = false;
  bool periodic_enabled = false;
  bool gfn1_enabled = false;
  bool compact_integral_tasks = true;

  std::vector<double> positions;
  std::vector<double> point_positions;
  std::vector<double> point_values;
  std::vector<double> point_gammas;
  std::vector<double> periodic_shifts;
  std::vector<double> periodic_response;

  /* Setup-only dense matrices and caches. Released immediately after GPU setup
   * and candidate validation complete so cached plans retain only compact
   * topology/coordinate vectors. */
  std::vector<double> coordination_numbers;
  std::vector<double> overlap;
  std::vector<double> dipole_integrals;
  std::vector<double> quadrupole_integrals;
  std::vector<double> core_hamiltonian;
  std::vector<double> geometry_pair_data;
  std::vector<std::uint64_t> geometry_generations;
  std::vector<double> es2_matrix;
  std::vector<double> aes2_pairs;

  std::vector<cuda::Gfn2D4DeviceElementData> d4_elements;
  std::vector<cuda::Gfn2D4DeviceReferenceData> d4_references;
  std::vector<double> d4_coordination;

  std::vector<double> explicit_point_shell_potential;
  PinnedArena wavefunction_storage;
  gfn2::WavefunctionView wavefunction{};

  [[nodiscard]] HostPlanByteBreakdown retained_host_byte_breakdown() const noexcept;
  [[nodiscard]] std::size_t retained_host_bytes() const noexcept {
    return retained_host_byte_breakdown().total();
  }

  /* Free O(N_ao^2) and O(N_at^2) dense host setup arrays once device arenas
   * have finished copying and validating the initial seed. */
  void release_transient_setup_buffers() noexcept;

  xtbloom_status_t build(TopologyKey&& new_key, std::vector<double>&& new_positions,
                         std::vector<double>&& new_point_positions,
                         std::vector<double>&& new_point_values,
                         std::vector<double>&& new_point_gammas,
                         std::vector<double>&& new_periodic_shifts,
                         std::vector<double>&& new_periodic_response, std::uint64_t token,
                         std::string& error);

  xtbloom_status_t build_gfn1(TopologyKey&& new_key, std::vector<double>&& new_positions,
                              std::vector<double>&& new_point_positions,
                              std::vector<double>&& new_point_values,
                              std::vector<double>&& new_point_gammas,
                              std::vector<double>&& new_periodic_shifts,
                              std::vector<double>&& new_periodic_response, std::uint64_t token,
                              std::string& error);

  xtbloom_status_t build_gfn2(TopologyKey&& new_key, std::vector<double>&& new_positions,
                              std::vector<double>&& new_point_positions,
                              std::vector<double>&& new_point_values,
                              std::vector<double>&& new_point_gammas,
                              std::vector<double>&& new_periodic_shifts,
                              std::vector<double>&& new_periodic_response, std::uint64_t token,
                              std::string& error);

  [[nodiscard]] cuda::Gfn2SccSetupInputSources input_sources() const noexcept;
  [[nodiscard]] cuda::Gfn1SccSetupInputSources gfn1_input_sources() const noexcept;
  [[nodiscard]] cuda::Gfn2SccIterationHostInitialization initialization() const noexcept;
};

}  // namespace xtbloom::detail::cuda_exec

#endif  // XTBLOOM_RUNTIME_GFN2_CUDA_HOST_PLANS_CUH
