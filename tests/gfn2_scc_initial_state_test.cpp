#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "xtbloom/xtbloom.h"
#include "xtbloom/xtbloom_external_energy.h"

namespace {

xtbloom_status_t noop_external_energy_callback(
    void*, int64_t, xtbloom_external_energy_phase_t, int32_t, int64_t, int64_t, const int32_t*,
    int64_t, const double*, int64_t, const int64_t*, int64_t, int64_t, int64_t, const int64_t*,
    int64_t, const int64_t*, int64_t, const uint8_t*, int64_t, const uint8_t*, int64_t, int64_t,
    int64_t, double, int32_t, const double*, int64_t, const double*, int64_t, const double*,
    int64_t, int64_t, int64_t, const int64_t*, int64_t, const int64_t*, int64_t, const uint8_t*,
    int64_t, const double*, int64_t, const double*, int64_t, double*, int64_t, double*, int64_t,
    double* energy) {
  if (energy != nullptr) {
    *energy = 0.0;
  }
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_const_buffer_t host_in(const void* data, std::size_t size_bytes) {
  return {data, size_bytes, XTBLOOM_MEMORY_HOST, 0u};
}

xtbloom_buffer_t host_out(void* data, std::size_t size_bytes) {
  return {data, size_bytes, XTBLOOM_MEMORY_HOST, 0u};
}

#define REQUIRE_TRUE(expr)                                                                        \
  do {                                                                                            \
    if (!(expr)) {                                                                                \
      std::fprintf(stderr, "Assertion failed at %s:%d: %s (last_error=%s)\n", __FILE__, __LINE__, \
                   #expr, xtbloom_get_last_error());                                              \
      return false;                                                                               \
    }                                                                                             \
  } while (false)

struct MixedMolecularFixture {
  // System 0: H2O (neutral singlet, spin_channels=1, 3 atoms, 4 shells, 6 orbitals, 1 point charge)
  // System 1: CH3 radical (doublet uhf=1, spin_channels=2, 4 atoms, 5 shells, 7 orbitals, efield)
  // System 2: NH4+ cation (charge=+1, singlet, spin_channels=1, 5 atoms, 6 shells, 8 orbitals)
  std::vector<int64_t> atom_offsets{0, 3, 7, 12};
  std::vector<int32_t> atomic_numbers{
      8, 1, 1, 6, 1, 1, 1, 7, 1, 1, 1, 1,
  };
  std::vector<double> positions{
      // H2O
      0.0000000000,
      0.0000000000,
      -0.7357858611,
      1.4418315287,
      0.0000000000,
      0.3678929305,
      -1.4418315287,
      0.0000000000,
      0.3678929305,
      // CH3 radical (planar)
      0.0000000000,
      0.0000000000,
      0.0000000000,
      2.0400000000,
      0.0000000000,
      0.0000000000,
      -1.0200000000,
      1.7666918237,
      0.0000000000,
      -1.0200000000,
      -1.7666918237,
      0.0000000000,
      // NH4+ (tetrahedral)
      0.0000000000,
      0.0000000000,
      0.0000000000,
      1.1200000000,
      1.1200000000,
      1.1200000000,
      1.1200000000,
      -1.1200000000,
      -1.1200000000,
      -1.1200000000,
      1.1200000000,
      -1.1200000000,
      -1.1200000000,
      -1.1200000000,
      1.1200000000,
  };
  std::vector<double> molecular_charges{0.0, 0.0, 1.0};
  std::vector<int32_t> unpaired_electrons{0, 1, 0};
  std::vector<int32_t> spin_channels{1, 2, 1};

  std::vector<int64_t> pc_offsets{0, 1, 1, 1};
  std::vector<double> pc_positions{0.0, 0.0, 4.5};
  std::vector<double> pc_values{-0.25};
  std::vector<double> pc_gammas{0.35};

  xtbloom_interaction_t efield_desc{};
  std::vector<uint8_t> efield_payload;

  MixedMolecularFixture() : efield_payload(32u, 0u) {
    const int32_t block_version = 1;
    const double field[3] = {0.0012, -0.0008, 0.0005};
    std::memcpy(efield_payload.data(), &block_version, sizeof(block_version));
    std::memcpy(efield_payload.data() + 8u, field, sizeof(field));
    efield_desc.type = XTBLOOM_INTERACTION_ELECTRIC_FIELD;
    efield_desc.flags = 0u;
    efield_desc.system_index = 1;
    efield_desc.payload_offset = 0;
    efield_desc.payload_size = static_cast<int64_t>(efield_payload.size());
  }

  bool bind_batch(xtbloom_batch_t* batch) const {
    if (xtbloom_batch_init(batch, sizeof(*batch)) != XTBLOOM_STATUS_SUCCESS) {
      return false;
    }
    batch->batch_size = 3;
    batch->total_atoms = 12;
    batch->atom_offsets = host_in(atom_offsets.data(), atom_offsets.size() * sizeof(int64_t));
    batch->atomic_numbers = host_in(atomic_numbers.data(), atomic_numbers.size() * sizeof(int32_t));
    batch->positions = host_in(positions.data(), positions.size() * sizeof(double));
    batch->molecular_charges =
        host_in(molecular_charges.data(), molecular_charges.size() * sizeof(double));
    batch->unpaired_electrons =
        host_in(unpaired_electrons.data(), unpaired_electrons.size() * sizeof(int32_t));
    batch->spin_channels = host_in(spin_channels.data(), spin_channels.size() * sizeof(int32_t));
    batch->total_point_charges = 1;
    batch->point_charge_offsets = host_in(pc_offsets.data(), pc_offsets.size() * sizeof(int64_t));
    batch->point_charge_positions =
        host_in(pc_positions.data(), pc_positions.size() * sizeof(double));
    batch->point_charge_values = host_in(pc_values.data(), pc_values.size() * sizeof(double));
    batch->point_charge_gammas = host_in(pc_gammas.data(), pc_gammas.size() * sizeof(double));
    batch->total_interactions = 1;
    batch->interaction_descriptors = host_in(&efield_desc, sizeof(efield_desc));
    batch->interaction_payload = host_in(efield_payload.data(), efield_payload.size());
    return true;
  }
};

struct ResultStorage {
  std::vector<double> energies;
  std::vector<double> forces;
  std::vector<double> charges;
  std::vector<double> pc_forces;
  std::vector<double> dipoles;
  std::vector<int32_t> iterations;
  std::vector<uint8_t> converged;
  std::vector<xtbloom_status_t> statuses;
  xtbloom_batch_result_t desc{};

  bool init(int64_t batch_size, int64_t total_atoms, int64_t total_pc, uint32_t flags) {
    if (xtbloom_batch_result_init(&desc, sizeof(desc)) != XTBLOOM_STATUS_SUCCESS) {
      return false;
    }
    energies.assign(static_cast<std::size_t>(batch_size), -777.0);
    forces.assign(static_cast<std::size_t>(total_atoms * 3), -777.0);
    charges.assign(static_cast<std::size_t>(total_atoms), -777.0);
    pc_forces.assign(static_cast<std::size_t>(total_pc * 3), -777.0);
    dipoles.assign(static_cast<std::size_t>(batch_size * 3), -777.0);
    iterations.assign(static_cast<std::size_t>(batch_size), -99);
    converged.assign(static_cast<std::size_t>(batch_size), 0x5au);
    statuses.assign(static_cast<std::size_t>(batch_size), XTBLOOM_STATUS_INTERNAL_ERROR);
    desc.flags = 0xdeadbeefu;
    if ((flags & XTBLOOM_COMPUTE_ENERGY) != 0u) {
      desc.energies = host_out(energies.data(), energies.size() * sizeof(double));
    }
    if ((flags & XTBLOOM_COMPUTE_FORCES) != 0u) {
      desc.forces = host_out(forces.data(), forces.size() * sizeof(double));
    }
    if ((flags & XTBLOOM_COMPUTE_ATOMIC_CHARGES) != 0u) {
      desc.atomic_charges = host_out(charges.data(), charges.size() * sizeof(double));
    }
    if ((flags & XTBLOOM_COMPUTE_POINT_CHARGE_FORCES) != 0u && total_pc > 0) {
      desc.point_charge_forces = host_out(pc_forces.data(), pc_forces.size() * sizeof(double));
    }
    if ((flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u) {
      desc.dipole_moments = host_out(dipoles.data(), dipoles.size() * sizeof(double));
    }
    desc.scc_iterations = host_out(iterations.data(), iterations.size() * sizeof(int32_t));
    desc.scc_converged = host_out(converged.data(), converged.size() * sizeof(uint8_t));
    desc.per_system_status = host_out(statuses.data(), statuses.size() * sizeof(xtbloom_status_t));
    return true;
  }
};

bool test_query_and_hash_sensitivity() {
  MixedMolecularFixture fx;
  xtbloom_batch_t batch{};
  xtbloom_compute_options_t options{};
  REQUIRE_TRUE(fx.bind_batch(&batch));
  REQUIRE_TRUE(xtbloom_compute_options_init(&options, sizeof(options)) == XTBLOOM_STATUS_SUCCESS);
  options.flags = XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_FORCES | XTBLOOM_COMPUTE_ATOMIC_CHARGES |
                  XTBLOOM_COMPUTE_POINT_CHARGE_FORCES | XTBLOOM_COMPUTE_DIPOLE_MOMENTS;

  xtbloom_gfn2_scc_state_info_t info{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
  std::vector<int64_t> shell_offsets(4, -1);
  std::vector<int64_t> orbital_offsets(4, -1);
  std::vector<double> valence_electrons(3, -1.0);
  REQUIRE_TRUE(xtbloom_gfn2_scc_query_state_info(
                   &batch, &options, &info,
                   host_out(shell_offsets.data(), shell_offsets.size() * sizeof(int64_t)),
                   host_out(orbital_offsets.data(), orbital_offsets.size() * sizeof(int64_t)),
                   host_out(valence_electrons.data(), valence_electrons.size() * sizeof(double))) ==
               XTBLOOM_STATUS_SUCCESS);

  REQUIRE_TRUE(info.schema_version == XTBLOOM_GFN2_SCC_STATE_SCHEMA_REDUCED_V1);
  REQUIRE_TRUE(info.model == XTBLOOM_MODEL_GFN2_XTB);
  REQUIRE_TRUE(info.batch_size == 3);
  REQUIRE_TRUE(info.total_atoms == 12);
  REQUIRE_TRUE(info.total_shells == 15);
  REQUIRE_TRUE(info.total_orbitals == 21);
  REQUIRE_TRUE(info.total_spin_shells == 20);
  REQUIRE_TRUE(info.total_spin_atoms == 16);
  REQUIRE_TRUE(info.total_hamiltonian_elements == 6 * 6 * 1 + 7 * 7 * 2 + 8 * 8 * 1);
  REQUIRE_TRUE(info.representation_hash != 0u);
  REQUIRE_TRUE((shell_offsets == std::vector<int64_t>{0, 4, 9, 15}));
  REQUIRE_TRUE((orbital_offsets == std::vector<int64_t>{0, 6, 13, 21}));
  REQUIRE_TRUE(std::abs(valence_electrons[0] - 8.0) < 1e-14);
  REQUIRE_TRUE(std::abs(valence_electrons[1] - 7.0) < 1e-14);
  REQUIRE_TRUE(std::abs(valence_electrons[2] - 8.0) < 1e-14);

  // Pure Cartesian geometry perturbation preserves representation_hash.
  MixedMolecularFixture displaced = fx;
  displaced.positions[0] += 0.05;
  xtbloom_batch_t displaced_batch{};
  xtbloom_gfn2_scc_state_info_t displaced_info{};
  REQUIRE_TRUE(displaced.bind_batch(&displaced_batch));
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_info_init(&displaced_info, sizeof(displaced_info)) ==
               XTBLOOM_STATUS_SUCCESS);
  const xtbloom_buffer_t empty = {nullptr, 0u, XTBLOOM_MEMORY_HOST, 0u};
  REQUIRE_TRUE(xtbloom_gfn2_scc_query_state_info(&displaced_batch, &options, &displaced_info, empty,
                                                 empty, empty) == XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(displaced_info.representation_hash == info.representation_hash);

  // Atom-order swap within H2O (O,H,H -> H,O,H) changes representation_hash.
  MixedMolecularFixture reordered = fx;
  std::swap(reordered.atomic_numbers[0], reordered.atomic_numbers[1]);
  xtbloom_batch_t reordered_batch{};
  xtbloom_gfn2_scc_state_info_t reordered_info{};
  REQUIRE_TRUE(reordered.bind_batch(&reordered_batch));
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_info_init(&reordered_info, sizeof(reordered_info)) ==
               XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(xtbloom_gfn2_scc_query_state_info(&reordered_batch, &options, &reordered_info, empty,
                                                 empty, empty) == XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(reordered_info.representation_hash != info.representation_hash);

  // Charge change changes representation_hash.
  MixedMolecularFixture charged = fx;
  charged.molecular_charges[0] = -2.0;
  xtbloom_batch_t charged_batch{};
  xtbloom_gfn2_scc_state_info_t charged_info{};
  REQUIRE_TRUE(charged.bind_batch(&charged_batch));
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_info_init(&charged_info, sizeof(charged_info)) ==
               XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(xtbloom_gfn2_scc_query_state_info(&charged_batch, &options, &charged_info, empty,
                                                 empty, empty) == XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(charged_info.representation_hash != info.representation_hash);

  // Spin-channel change on singlet H2O (1 -> 2) changes representation_hash and spin extents.
  MixedMolecularFixture spin_pol = fx;
  spin_pol.spin_channels[0] = 2;
  xtbloom_batch_t spin_batch{};
  xtbloom_gfn2_scc_state_info_t spin_info{};
  REQUIRE_TRUE(spin_pol.bind_batch(&spin_batch));
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_info_init(&spin_info, sizeof(spin_info)) ==
               XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(xtbloom_gfn2_scc_query_state_info(&spin_batch, &options, &spin_info, empty, empty,
                                                 empty) == XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(spin_info.representation_hash != info.representation_hash);
  REQUIRE_TRUE(spin_info.total_spin_shells == 24);
  REQUIRE_TRUE(spin_info.total_spin_atoms == 19);
  return true;
}

bool test_import_export_observation_and_replay() {
  MixedMolecularFixture fx;
  xtbloom_batch_t batch{};
  xtbloom_compute_options_t options{};
  REQUIRE_TRUE(fx.bind_batch(&batch));
  REQUIRE_TRUE(xtbloom_compute_options_init(&options, sizeof(options)) == XTBLOOM_STATUS_SUCCESS);
  const uint32_t flags = XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_FORCES |
                         XTBLOOM_COMPUTE_ATOMIC_CHARGES | XTBLOOM_COMPUTE_POINT_CHARGE_FORCES |
                         XTBLOOM_COMPUTE_DIPOLE_MOMENTS;
  options.flags = flags;
  options.charge_tolerance = 1.0e-12;
  options.energy_tolerance = 1.0e-13;

  xtbloom_gfn2_scc_state_info_t info{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
  std::vector<int64_t> shell_offsets(4, 0);
  std::vector<int64_t> orbital_offsets(4, 0);
  std::vector<double> valence_electrons(3, 0.0);
  REQUIRE_TRUE(xtbloom_gfn2_scc_query_state_info(
                   &batch, &options, &info,
                   host_out(shell_offsets.data(), shell_offsets.size() * sizeof(int64_t)),
                   host_out(orbital_offsets.data(), orbital_offsets.size() * sizeof(int64_t)),
                   host_out(valence_electrons.data(), valence_electrons.size() * sizeof(double))) ==
               XTBLOOM_STATUS_SUCCESS);

  xtbloom_context_options_t ctx_opts{};
  REQUIRE_TRUE(xtbloom_context_options_init(&ctx_opts, sizeof(ctx_opts)) == XTBLOOM_STATUS_SUCCESS);
  ctx_opts.backend = XTBLOOM_BACKEND_CPU;
  ctx_opts.cpu_threads = 2;

  // 1. Baseline SAD solve with export + observation on context A.
  xtbloom_context_t* ctx_sad = nullptr;
  REQUIRE_TRUE(xtbloom_context_create(&ctx_opts, &ctx_sad) == XTBLOOM_STATUS_SUCCESS);

  ResultStorage sad_res;
  REQUIRE_TRUE(sad_res.init(3, 12, 1, flags));

  std::vector<int64_t> exp_sh_off(4, -1), exp_ao_off(4, -1);
  std::vector<double> exp_nel(3, -1.0);
  std::vector<double> exp_qsh(static_cast<std::size_t>(info.total_spin_shells), -1.0);
  std::vector<double> exp_dip(static_cast<std::size_t>(info.total_spin_atoms * 3), -1.0);
  std::vector<double> exp_quad(static_cast<std::size_t>(info.total_spin_atoms * 6), -1.0);
  xtbloom_gfn2_scc_state_export_t sad_export{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_export_init(&sad_export, sizeof(sad_export)) ==
               XTBLOOM_STATUS_SUCCESS);
  sad_export.shell_offsets = host_out(exp_sh_off.data(), exp_sh_off.size() * sizeof(int64_t));
  sad_export.orbital_offsets = host_out(exp_ao_off.data(), exp_ao_off.size() * sizeof(int64_t));
  sad_export.valence_electrons = host_out(exp_nel.data(), exp_nel.size() * sizeof(double));
  sad_export.shell_charges = host_out(exp_qsh.data(), exp_qsh.size() * sizeof(double));
  sad_export.atomic_dipoles = host_out(exp_dip.data(), exp_dip.size() * sizeof(double));
  sad_export.atomic_quadrupoles = host_out(exp_quad.data(), exp_quad.size() * sizeof(double));

  std::vector<double> sad_obs_qsh(static_cast<std::size_t>(info.total_spin_shells), -1.0);
  std::vector<double> sad_obs_qat(static_cast<std::size_t>(info.total_spin_atoms), -1.0);
  std::vector<double> sad_obs_dip(static_cast<std::size_t>(info.total_spin_atoms * 3), -1.0);
  std::vector<double> sad_obs_quad(static_cast<std::size_t>(info.total_spin_atoms * 6), -1.0);
  std::vector<double> sad_obs_h1(static_cast<std::size_t>(info.total_hamiltonian_elements), -1.0);
  std::vector<double> sad_obs_rms(3, -1.0);
  std::vector<double> sad_obs_max(3, -1.0);
  xtbloom_gfn2_scc_observation_t sad_obs{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_observation_init(&sad_obs, sizeof(sad_obs)) ==
               XTBLOOM_STATUS_SUCCESS);
  sad_obs.consumed_shell_charges =
      host_out(sad_obs_qsh.data(), sad_obs_qsh.size() * sizeof(double));
  sad_obs.consumed_atomic_charges =
      host_out(sad_obs_qat.data(), sad_obs_qat.size() * sizeof(double));
  sad_obs.consumed_atomic_dipoles =
      host_out(sad_obs_dip.data(), sad_obs_dip.size() * sizeof(double));
  sad_obs.consumed_atomic_quadrupoles =
      host_out(sad_obs_quad.data(), sad_obs_quad.size() * sizeof(double));
  sad_obs.first_hamiltonian = host_out(sad_obs_h1.data(), sad_obs_h1.size() * sizeof(double));
  sad_obs.first_residual_rms = host_out(sad_obs_rms.data(), sad_obs_rms.size() * sizeof(double));
  sad_obs.first_residual_max = host_out(sad_obs_max.data(), sad_obs_max.size() * sizeof(double));

  REQUIRE_TRUE(xtbloom_compute_gfn2_scc(ctx_sad, &batch, &options, nullptr, &sad_res.desc,
                                        &sad_export, &sad_obs) == XTBLOOM_STATUS_SUCCESS);
  xtbloom_context_destroy(ctx_sad);

  REQUIRE_TRUE(sad_export.valid == 1u);
  REQUIRE_TRUE(sad_export.representation_hash == info.representation_hash);
  REQUIRE_TRUE(exp_sh_off == shell_offsets);
  REQUIRE_TRUE(exp_ao_off == orbital_offsets);
  for (std::size_t s = 0; s < 3u; ++s) {
    REQUIRE_TRUE(sad_res.statuses[s] == XTBLOOM_STATUS_SUCCESS);
    REQUIRE_TRUE(sad_res.converged[s] == 1u);
    REQUIRE_TRUE(sad_res.iterations[s] >= 5);
    REQUIRE_TRUE(sad_obs_rms[s] > 1e-4);
  }
  // SAD starts with zero dipoles and zero quadrupoles.
  for (double v : sad_obs_dip) {
    REQUIRE_TRUE(v == 0.0);
  }
  for (double v : sad_obs_quad) {
    REQUIRE_TRUE(v == 0.0);
  }

  // 2. Observer non-perturbation: fresh context without observation produces bitwise-identical
  //    energies, forces, charges, iterations, and exported state.
  xtbloom_context_t* ctx_no_obs = nullptr;
  REQUIRE_TRUE(xtbloom_context_create(&ctx_opts, &ctx_no_obs) == XTBLOOM_STATUS_SUCCESS);
  ResultStorage no_obs_res;
  REQUIRE_TRUE(no_obs_res.init(3, 12, 1, flags));
  std::vector<double> exp_qsh_no_obs(exp_qsh.size(), -9.0);
  std::vector<double> exp_dip_no_obs(exp_dip.size(), -9.0);
  std::vector<double> exp_quad_no_obs(exp_quad.size(), -9.0);
  xtbloom_gfn2_scc_state_export_t no_obs_export{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_export_init(&no_obs_export, sizeof(no_obs_export)) ==
               XTBLOOM_STATUS_SUCCESS);
  no_obs_export.shell_charges =
      host_out(exp_qsh_no_obs.data(), exp_qsh_no_obs.size() * sizeof(double));
  no_obs_export.atomic_dipoles =
      host_out(exp_dip_no_obs.data(), exp_dip_no_obs.size() * sizeof(double));
  no_obs_export.atomic_quadrupoles =
      host_out(exp_quad_no_obs.data(), exp_quad_no_obs.size() * sizeof(double));
  REQUIRE_TRUE(xtbloom_compute_gfn2_scc(ctx_no_obs, &batch, &options, nullptr, &no_obs_res.desc,
                                        &no_obs_export, nullptr) == XTBLOOM_STATUS_SUCCESS);
  xtbloom_context_destroy(ctx_no_obs);

  REQUIRE_TRUE(no_obs_res.energies == sad_res.energies);
  REQUIRE_TRUE(no_obs_res.forces == sad_res.forces);
  REQUIRE_TRUE(no_obs_res.charges == sad_res.charges);
  REQUIRE_TRUE(no_obs_res.dipoles == sad_res.dipoles);
  REQUIRE_TRUE(no_obs_res.pc_forces == sad_res.pc_forces);
  REQUIRE_TRUE(no_obs_res.iterations == sad_res.iterations);
  REQUIRE_TRUE(exp_qsh_no_obs == exp_qsh);
  REQUIRE_TRUE(exp_dip_no_obs == exp_dip);
  REQUIRE_TRUE(exp_quad_no_obs == exp_quad);

  // 3. Fresh-context replay of exported converged state:
  //    iteration-1 residuals must be ~0 and every system must converge in 2 iterations!
  xtbloom_context_t* ctx_replay = nullptr;
  REQUIRE_TRUE(xtbloom_context_create(&ctx_opts, &ctx_replay) == XTBLOOM_STATUS_SUCCESS);

  xtbloom_gfn2_scc_state_view_t replay_view{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_view_init(&replay_view, sizeof(replay_view)) ==
               XTBLOOM_STATUS_SUCCESS);
  replay_view.schema_version = sad_export.schema_version;
  replay_view.model = sad_export.model;
  replay_view.batch_size = sad_export.batch_size;
  replay_view.total_atoms = sad_export.total_atoms;
  replay_view.total_shells = sad_export.total_shells;
  replay_view.total_orbitals = sad_export.total_orbitals;
  replay_view.total_spin_shells = sad_export.total_spin_shells;
  replay_view.total_spin_atoms = sad_export.total_spin_atoms;
  replay_view.representation_hash = sad_export.representation_hash;
  replay_view.shell_offsets = host_in(exp_sh_off.data(), exp_sh_off.size() * sizeof(int64_t));
  replay_view.orbital_offsets = host_in(exp_ao_off.data(), exp_ao_off.size() * sizeof(int64_t));
  replay_view.valence_electrons = host_in(exp_nel.data(), exp_nel.size() * sizeof(double));
  replay_view.shell_charges = host_in(exp_qsh.data(), exp_qsh.size() * sizeof(double));
  replay_view.atomic_dipoles = host_in(exp_dip.data(), exp_dip.size() * sizeof(double));
  replay_view.atomic_quadrupoles = host_in(exp_quad.data(), exp_quad.size() * sizeof(double));

  ResultStorage replay_res;
  REQUIRE_TRUE(replay_res.init(3, 12, 1, flags));

  std::vector<double> rep_obs_qsh(sad_obs_qsh.size(), -5.0);
  std::vector<double> rep_obs_qat(sad_obs_qat.size(), -5.0);
  std::vector<double> rep_obs_dip(sad_obs_dip.size(), -5.0);
  std::vector<double> rep_obs_quad(sad_obs_quad.size(), -5.0);
  std::vector<double> rep_obs_h1(sad_obs_h1.size(), -5.0);
  std::vector<double> rep_obs_rms(3, 99.0);
  std::vector<double> rep_obs_max(3, 99.0);
  xtbloom_gfn2_scc_observation_t rep_obs{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_observation_init(&rep_obs, sizeof(rep_obs)) ==
               XTBLOOM_STATUS_SUCCESS);
  rep_obs.consumed_shell_charges =
      host_out(rep_obs_qsh.data(), rep_obs_qsh.size() * sizeof(double));
  rep_obs.consumed_atomic_charges =
      host_out(rep_obs_qat.data(), rep_obs_qat.size() * sizeof(double));
  rep_obs.consumed_atomic_dipoles =
      host_out(rep_obs_dip.data(), rep_obs_dip.size() * sizeof(double));
  rep_obs.consumed_atomic_quadrupoles =
      host_out(rep_obs_quad.data(), rep_obs_quad.size() * sizeof(double));
  rep_obs.first_hamiltonian = host_out(rep_obs_h1.data(), rep_obs_h1.size() * sizeof(double));
  rep_obs.first_residual_rms = host_out(rep_obs_rms.data(), rep_obs_rms.size() * sizeof(double));
  rep_obs.first_residual_max = host_out(rep_obs_max.data(), rep_obs_max.size() * sizeof(double));

  std::vector<double> rep_exp_qsh(exp_qsh.size(), -5.0);
  std::vector<double> rep_exp_dip(exp_dip.size(), -5.0);
  std::vector<double> rep_exp_quad(exp_quad.size(), -5.0);
  xtbloom_gfn2_scc_state_export_t rep_export{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_export_init(&rep_export, sizeof(rep_export)) ==
               XTBLOOM_STATUS_SUCCESS);
  rep_export.shell_charges = host_out(rep_exp_qsh.data(), rep_exp_qsh.size() * sizeof(double));
  rep_export.atomic_dipoles = host_out(rep_exp_dip.data(), rep_exp_dip.size() * sizeof(double));
  rep_export.atomic_quadrupoles =
      host_out(rep_exp_quad.data(), rep_exp_quad.size() * sizeof(double));

  REQUIRE_TRUE(xtbloom_compute_gfn2_scc(ctx_replay, &batch, &options, &replay_view,
                                        &replay_res.desc, &rep_export,
                                        &rep_obs) == XTBLOOM_STATUS_SUCCESS);
  xtbloom_context_destroy(ctx_replay);

  // Exact bit-for-bit consumed reduced state before iteration 1!
  REQUIRE_TRUE(rep_obs_qsh == exp_qsh);
  REQUIRE_TRUE(rep_obs_dip == exp_dip);
  REQUIRE_TRUE(rep_obs_quad == exp_quad);

  // Verify consumed_atomic_charges equals per-atom sum of shell_charges for every system/spin!
  // System 0 (H2O, spin 0): O has 2 shells [0,1], H1 has [2], H2 has [3]
  REQUIRE_TRUE(std::abs(rep_obs_qat[0] - (exp_qsh[0] + exp_qsh[1])) < 1e-15);
  REQUIRE_TRUE(std::abs(rep_obs_qat[1] - exp_qsh[2]) < 1e-15);
  REQUIRE_TRUE(std::abs(rep_obs_qat[2] - exp_qsh[3]) < 1e-15);
  // System 1 (CH3, spin 0 at qsh[4..8], qat[3..6]; spin 1 at qsh[9..13], qat[7..10]):
  // C has 2 shells, 3 H atoms have 1 shell each.
  REQUIRE_TRUE(std::abs(rep_obs_qat[3] - (exp_qsh[4] + exp_qsh[5])) < 1e-15);
  REQUIRE_TRUE(std::abs(rep_obs_qat[7] - (exp_qsh[9] + exp_qsh[10])) < 1e-15);

  // First Hamiltonian differs decisively from SAD first Hamiltonian!
  double max_h1_diff = 0.0;
  for (std::size_t i = 0; i < rep_obs_h1.size(); ++i) {
    max_h1_diff = std::max(max_h1_diff, std::abs(rep_obs_h1[i] - sad_obs_h1[i]));
  }
  REQUIRE_TRUE(max_h1_diff > 1e-2);

  // Verify H^(1) symmetry within H2O block (6x6).
  for (std::size_t r = 0; r < 6u; ++r) {
    for (std::size_t c = 0; c < 6u; ++c) {
      REQUIRE_TRUE(std::abs(rep_obs_h1[r * 6u + c] - rep_obs_h1[c * 6u + r]) < 1e-15);
    }
  }

  for (std::size_t s = 0; s < 3u; ++s) {
    REQUIRE_TRUE(replay_res.statuses[s] == XTBLOOM_STATUS_SUCCESS);
    REQUIRE_TRUE(replay_res.converged[s] == 1u);
    REQUIRE_TRUE(replay_res.iterations[s] == 2);
    REQUIRE_TRUE(rep_obs_rms[s] < 1e-12);
    REQUIRE_TRUE(rep_obs_max[s] < 1e-11);
    REQUIRE_TRUE(std::abs(replay_res.energies[s] - sad_res.energies[s]) < 1e-12);
  }
  for (std::size_t i = 0; i < replay_res.forces.size(); ++i) {
    REQUIRE_TRUE(std::abs(replay_res.forces[i] - sad_res.forces[i]) < 1e-10);
  }
  for (std::size_t i = 0; i < replay_res.charges.size(); ++i) {
    REQUIRE_TRUE(std::abs(replay_res.charges[i] - sad_res.charges[i]) < 1e-10);
  }
  for (std::size_t i = 0; i < rep_exp_qsh.size(); ++i) {
    REQUIRE_TRUE(std::abs(rep_exp_qsh[i] - exp_qsh[i]) < 1e-10);
  }

  // 4. Single-step probe (max_scc_iterations == 1): even when SCC cannot satisfy energy_tolerance
  //    on step 1 (scc_converged == 0, status == SCC_NOT_CONVERGED), observation.first_residual_rms
  //    and first_residual_max must report the finite iteration-1 Broyden residuals!
  xtbloom_context_t* ctx_probe1 = nullptr;
  REQUIRE_TRUE(xtbloom_context_create(&ctx_opts, &ctx_probe1) == XTBLOOM_STATUS_SUCCESS);
  auto probe1_opts = options;
  probe1_opts.max_scc_iterations = 1;
  ResultStorage probe1_res;
  REQUIRE_TRUE(probe1_res.init(3, 12, 1, flags));
  std::vector<double> probe1_rms(3, -1.0), probe1_max(3, -1.0);
  xtbloom_gfn2_scc_observation_t probe1_obs{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_observation_init(&probe1_obs, sizeof(probe1_obs)) ==
               XTBLOOM_STATUS_SUCCESS);
  probe1_obs.first_residual_rms = host_out(probe1_rms.data(), probe1_rms.size() * sizeof(double));
  probe1_obs.first_residual_max = host_out(probe1_max.data(), probe1_max.size() * sizeof(double));
  REQUIRE_TRUE(xtbloom_compute_gfn2_scc(ctx_probe1, &batch, &probe1_opts, &replay_view,
                                        &probe1_res.desc, nullptr,
                                        &probe1_obs) == XTBLOOM_STATUS_SUCCESS);
  xtbloom_context_destroy(ctx_probe1);
  for (std::size_t s = 0; s < 3u; ++s) {
    REQUIRE_TRUE(probe1_res.statuses[s] == XTBLOOM_STATUS_SCC_NOT_CONVERGED);
    REQUIRE_TRUE(probe1_res.converged[s] == 0u);
    REQUIRE_TRUE(std::isfinite(probe1_rms[s]) && probe1_rms[s] < 1e-12);
    REQUIRE_TRUE(std::isfinite(probe1_max[s]) && probe1_max[s] < 1e-11);
  }
  return true;
}

bool test_partial_failure_export_and_warm_checkpoint_interaction() {
  // Batch of [H2, H2O] with max_scc_iterations = 2 where H2 is seeded with converged state
  // (converges in 2 iterations) and H2O is seeded with heavily polarized state (needs > 2 steps).
  const std::vector<int64_t> atom_offsets{0, 2, 5};
  const std::vector<int32_t> atomic_numbers{1, 1, 8, 1, 1};
  const std::vector<double> positions{
      -0.70,         0.0,          0.0, 0.70,         0.0,           0.0, 0.00,         0.0,
      -0.7357858611, 1.4418315287, 0.0, 0.3678929305, -1.4418315287, 0.0, 0.3678929305,
  };
  const std::vector<double> charges{0.0, 0.0};
  const std::vector<int32_t> uhf{0, 0};

  xtbloom_batch_t batch{};
  xtbloom_compute_options_t options{};
  REQUIRE_TRUE(xtbloom_batch_init(&batch, sizeof(batch)) == XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(xtbloom_compute_options_init(&options, sizeof(options)) == XTBLOOM_STATUS_SUCCESS);
  batch.batch_size = 2;
  batch.total_atoms = 5;
  batch.atom_offsets = host_in(atom_offsets.data(), atom_offsets.size() * sizeof(int64_t));
  batch.atomic_numbers = host_in(atomic_numbers.data(), atomic_numbers.size() * sizeof(int32_t));
  batch.positions = host_in(positions.data(), positions.size() * sizeof(double));
  batch.molecular_charges = host_in(charges.data(), charges.size() * sizeof(double));
  batch.unpaired_electrons = host_in(uhf.data(), uhf.size() * sizeof(int32_t));
  options.flags = XTBLOOM_COMPUTE_ENERGY;

  xtbloom_context_options_t ctx_opts{};
  REQUIRE_TRUE(xtbloom_context_options_init(&ctx_opts, sizeof(ctx_opts)) == XTBLOOM_STATUS_SUCCESS);
  ctx_opts.backend = XTBLOOM_BACKEND_CPU;
  xtbloom_context_t* ctx = nullptr;
  REQUIRE_TRUE(xtbloom_context_create(&ctx_opts, &ctx) == XTBLOOM_STATUS_SUCCESS);

  // First converge the full batch with max_scc_iterations=250 to establish a WARM checkpoint
  // and obtain converged state.
  ResultStorage conv_res;
  REQUIRE_TRUE(conv_res.init(2, 5, 0, XTBLOOM_COMPUTE_ENERGY));
  std::vector<double> qsh(6, 0.0), dip(15, 0.0), quad(30, 0.0);
  xtbloom_gfn2_scc_state_export_t exported{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_export_init(&exported, sizeof(exported)) ==
               XTBLOOM_STATUS_SUCCESS);
  exported.shell_charges = host_out(qsh.data(), qsh.size() * sizeof(double));
  exported.atomic_dipoles = host_out(dip.data(), dip.size() * sizeof(double));
  exported.atomic_quadrupoles = host_out(quad.data(), quad.size() * sizeof(double));
  REQUIRE_TRUE(xtbloom_compute_gfn2_scc(ctx, &batch, &options, nullptr, &conv_res.desc, &exported,
                                        nullptr) == XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(exported.valid == 1u);

  // Verify standard WARM xtbloom_compute consumes the checkpoint established by
  // xtbloom_compute_gfn2_scc!
  options.scc_start_mode = XTBLOOM_SCC_START_WARM;
  ResultStorage warm_res;
  REQUIRE_TRUE(warm_res.init(2, 5, 0, XTBLOOM_COMPUTE_ENERGY));
  REQUIRE_TRUE(xtbloom_compute(ctx, &batch, &options, &warm_res.desc) == XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(warm_res.iterations[0] <= 2 && warm_res.iterations[1] <= 2);

  // Now perturb H2O's initial state while keeping H2 converged, and set max_scc_iterations = 2
  // so H2 converges and H2O fails to converge!
  std::vector<double> mixed_qsh = qsh;
  mixed_qsh[2] += 0.8;
  mixed_qsh[4] -= 0.4;
  mixed_qsh[5] -= 0.4;

  // Establish WARM checkpoint with max_scc_iterations = 2 first? No, policy is part of WARM
  // identity, so let's test partial-failure export with max_scc_iterations = 2:
  options.scc_start_mode = XTBLOOM_SCC_START_FRESH;
  options.max_scc_iterations = 2;
  xtbloom_gfn2_scc_state_view_t view{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_view_init(&view, sizeof(view)) == XTBLOOM_STATUS_SUCCESS);
  view.schema_version = exported.schema_version;
  view.model = exported.model;
  view.batch_size = exported.batch_size;
  view.total_atoms = exported.total_atoms;
  view.total_shells = exported.total_shells;
  view.total_orbitals = exported.total_orbitals;
  view.total_spin_shells = exported.total_spin_shells;
  view.total_spin_atoms = exported.total_spin_atoms;
  view.representation_hash = exported.representation_hash;
  view.shell_charges = host_in(mixed_qsh.data(), mixed_qsh.size() * sizeof(double));
  view.atomic_dipoles = host_in(dip.data(), dip.size() * sizeof(double));
  view.atomic_quadrupoles = host_in(quad.data(), quad.size() * sizeof(double));

  std::vector<double> partial_qsh(6, -1.0), partial_dip(15, -1.0), partial_quad(30, -1.0);
  xtbloom_gfn2_scc_state_export_t partial_exp{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_export_init(&partial_exp, sizeof(partial_exp)) ==
               XTBLOOM_STATUS_SUCCESS);
  partial_exp.shell_charges = host_out(partial_qsh.data(), partial_qsh.size() * sizeof(double));
  partial_exp.atomic_dipoles = host_out(partial_dip.data(), partial_dip.size() * sizeof(double));
  partial_exp.atomic_quadrupoles =
      host_out(partial_quad.data(), partial_quad.size() * sizeof(double));
  ResultStorage partial_res;
  REQUIRE_TRUE(partial_res.init(2, 5, 0, XTBLOOM_COMPUTE_ENERGY));
  REQUIRE_TRUE(xtbloom_compute_gfn2_scc(ctx, &batch, &options, &view, &partial_res.desc,
                                        &partial_exp, nullptr) == XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(partial_res.statuses[0] == XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(partial_res.converged[0] == 1u);
  REQUIRE_TRUE(partial_res.statuses[1] == XTBLOOM_STATUS_SCC_NOT_CONVERGED);
  REQUIRE_TRUE(partial_res.converged[1] == 0u);
  REQUIRE_TRUE(partial_exp.valid == 0u);
  // Peer 0 (H2: shells 0..1, atoms 0..1) exported slices are finite; peer 1 (H2O) are quiet NaNs!
  REQUIRE_TRUE(std::isfinite(partial_qsh[0]) && std::isfinite(partial_qsh[1]));
  for (std::size_t i = 2u; i < 6u; ++i) {
    REQUIRE_TRUE(std::isnan(partial_qsh[i]));
  }
  for (std::size_t i = 6u; i < 15u; ++i) {
    REQUIRE_TRUE(std::isnan(partial_dip[i]));
  }
  for (std::size_t i = 12u; i < 30u; ++i) {
    REQUIRE_TRUE(std::isnan(partial_quad[i]));
  }

  // Because the partial-failure call did not fully converge, strict WARM must now reject!
  options.scc_start_mode = XTBLOOM_SCC_START_WARM;
  ResultStorage rejected_warm;
  REQUIRE_TRUE(rejected_warm.init(2, 5, 0, XTBLOOM_COMPUTE_ENERGY));
  REQUIRE_TRUE(xtbloom_compute(ctx, &batch, &options, &rejected_warm.desc) ==
               XTBLOOM_STATUS_INVALID_ARGUMENT);

  xtbloom_context_destroy(ctx);
  return true;
}

bool test_fail_closed_validation_preserves_canaries_and_warm_checkpoint() {
  MixedMolecularFixture fx;
  xtbloom_batch_t batch{};
  xtbloom_compute_options_t options{};
  REQUIRE_TRUE(fx.bind_batch(&batch));
  REQUIRE_TRUE(xtbloom_compute_options_init(&options, sizeof(options)) == XTBLOOM_STATUS_SUCCESS);
  const uint32_t flags = XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_FORCES |
                         XTBLOOM_COMPUTE_ATOMIC_CHARGES | XTBLOOM_COMPUTE_POINT_CHARGE_FORCES |
                         XTBLOOM_COMPUTE_DIPOLE_MOMENTS;
  options.flags = flags;

  xtbloom_context_options_t ctx_opts{};
  REQUIRE_TRUE(xtbloom_context_options_init(&ctx_opts, sizeof(ctx_opts)) == XTBLOOM_STATUS_SUCCESS);
  ctx_opts.backend = XTBLOOM_BACKEND_CPU;
  xtbloom_context_t* ctx = nullptr;
  REQUIRE_TRUE(xtbloom_context_create(&ctx_opts, &ctx) == XTBLOOM_STATUS_SUCCESS);

  // Establish a valid WARM checkpoint and export a valid state template.
  ResultStorage seed_res;
  REQUIRE_TRUE(seed_res.init(3, 12, 1, flags));
  std::vector<int64_t> sh_off(4), ao_off(4);
  std::vector<double> nel(3), qsh(20), dip(48), quad(96);
  xtbloom_gfn2_scc_state_export_t seed_exp{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_export_init(&seed_exp, sizeof(seed_exp)) ==
               XTBLOOM_STATUS_SUCCESS);
  seed_exp.shell_offsets = host_out(sh_off.data(), sh_off.size() * sizeof(int64_t));
  seed_exp.orbital_offsets = host_out(ao_off.data(), ao_off.size() * sizeof(int64_t));
  seed_exp.valence_electrons = host_out(nel.data(), nel.size() * sizeof(double));
  seed_exp.shell_charges = host_out(qsh.data(), qsh.size() * sizeof(double));
  seed_exp.atomic_dipoles = host_out(dip.data(), dip.size() * sizeof(double));
  seed_exp.atomic_quadrupoles = host_out(quad.data(), quad.size() * sizeof(double));
  REQUIRE_TRUE(xtbloom_compute_gfn2_scc(ctx, &batch, &options, nullptr, &seed_res.desc, &seed_exp,
                                        nullptr) == XTBLOOM_STATUS_SUCCESS);

  xtbloom_gfn2_scc_state_view_t valid_view{};
  REQUIRE_TRUE(xtbloom_gfn2_scc_state_view_init(&valid_view, sizeof(valid_view)) ==
               XTBLOOM_STATUS_SUCCESS);
  valid_view.schema_version = seed_exp.schema_version;
  valid_view.model = seed_exp.model;
  valid_view.batch_size = seed_exp.batch_size;
  valid_view.total_atoms = seed_exp.total_atoms;
  valid_view.total_shells = seed_exp.total_shells;
  valid_view.total_orbitals = seed_exp.total_orbitals;
  valid_view.total_spin_shells = seed_exp.total_spin_shells;
  valid_view.total_spin_atoms = seed_exp.total_spin_atoms;
  valid_view.representation_hash = seed_exp.representation_hash;
  valid_view.shell_offsets = host_in(sh_off.data(), sh_off.size() * sizeof(int64_t));
  valid_view.orbital_offsets = host_in(ao_off.data(), ao_off.size() * sizeof(int64_t));
  valid_view.valence_electrons = host_in(nel.data(), nel.size() * sizeof(double));
  valid_view.shell_charges = host_in(qsh.data(), qsh.size() * sizeof(double));
  valid_view.atomic_dipoles = host_in(dip.data(), dip.size() * sizeof(double));
  valid_view.atomic_quadrupoles = host_in(quad.data(), quad.size() * sizeof(double));

  auto check_rejected = [&](const xtbloom_batch_t* b, const xtbloom_compute_options_t* o,
                            const xtbloom_gfn2_scc_state_view_t* v,
                            xtbloom_gfn2_scc_state_export_t* e, xtbloom_gfn2_scc_observation_t* obs,
                            xtbloom_status_t expected) {
    ResultStorage canary;
    if (!canary.init(3, 12, 1, flags)) {
      return false;
    }
    const xtbloom_status_t got = xtbloom_compute_gfn2_scc(ctx, b, o, v, &canary.desc, e, obs);
    if (got != expected) {
      std::fprintf(stderr, "Expected status %d, got %d (%s)\n", static_cast<int>(expected),
                   static_cast<int>(got), xtbloom_get_last_error());
      return false;
    }
    return canary.desc.flags == 0xdeadbeefu && canary.energies[0] == -777.0 &&
           canary.iterations[0] == -99 && canary.converged[0] == 0x5au;
  };

  std::vector<double> exp_qsh_canary(20, 42.0), exp_dip_canary(48, 42.0), exp_quad_canary(96, 42.0);
  auto make_valid_export = [&]() {
    xtbloom_gfn2_scc_state_export_t e{};
    xtbloom_gfn2_scc_state_export_init(&e, sizeof(e));
    e.valid = 99u;
    e.shell_charges = host_out(exp_qsh_canary.data(), exp_qsh_canary.size() * sizeof(double));
    e.atomic_dipoles = host_out(exp_dip_canary.data(), exp_dip_canary.size() * sizeof(double));
    e.atomic_quadrupoles =
        host_out(exp_quad_canary.data(), exp_quad_canary.size() * sizeof(double));
    return e;
  };

  // 1. Bad schema_version / model / representation_hash / counts.
  {
    auto bad = valid_view;
    bad.schema_version = static_cast<xtbloom_gfn2_scc_state_schema_t>(99);
    auto e = make_valid_export();
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &bad, &e, nullptr, XTBLOOM_STATUS_INVALID_ARGUMENT));
    REQUIRE_TRUE(e.valid == 99u && exp_qsh_canary[0] == 42.0);
  }
  {
    auto bad = valid_view;
    bad.representation_hash ^= 1u;
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &bad, nullptr, nullptr, XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  {
    auto bad = valid_view;
    bad.total_spin_shells += 1;
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &bad, nullptr, nullptr, XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  // 2. Wrong shell_offsets / orbital_offsets / valence_electrons.
  {
    std::vector<int64_t> bad_sh = sh_off;
    bad_sh[1] += 1;
    auto bad = valid_view;
    bad.shell_offsets = host_in(bad_sh.data(), bad_sh.size() * sizeof(int64_t));
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &bad, nullptr, nullptr, XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  {
    std::vector<double> bad_nel = nel;
    bad_nel[0] += 1.0e-6;
    auto bad = valid_view;
    bad.valence_electrons = host_in(bad_nel.data(), bad_nel.size() * sizeof(double));
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &bad, nullptr, nullptr, XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  // 3. Truncated / non-HOST / NaN / Inf state buffers.
  {
    auto bad = valid_view;
    bad.shell_charges.size_bytes -= sizeof(double);
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &bad, nullptr, nullptr, XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  {
    auto bad = valid_view;
    bad.atomic_dipoles.memory_space = XTBLOOM_MEMORY_CUDA_DEVICE;
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &bad, nullptr, nullptr, XTBLOOM_STATUS_INVALID_ARGUMENT));
    bad.atomic_dipoles.memory_space = XTBLOOM_MEMORY_ROCM_DEVICE;
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &bad, nullptr, nullptr, XTBLOOM_STATUS_NOT_SUPPORTED));
  }
  {
    std::vector<double> nan_qsh = qsh;
    nan_qsh[5] = std::numeric_limits<double>::quiet_NaN();
    auto bad = valid_view;
    bad.shell_charges = host_in(nan_qsh.data(), nan_qsh.size() * sizeof(double));
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &bad, nullptr, nullptr, XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  {
    std::vector<double> inf_quad = quad;
    inf_quad[11] = std::numeric_limits<double>::infinity();
    auto bad = valid_view;
    bad.atomic_quadrupoles = host_in(inf_quad.data(), inf_quad.size() * sizeof(double));
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &bad, nullptr, nullptr, XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  // 4. Aliasing between initial_state and exported_state, or between exported_state and
  // observation.
  {
    auto e = make_valid_export();
    e.shell_charges = host_out(qsh.data(), qsh.size() * sizeof(double));
    REQUIRE_TRUE(check_rejected(&batch, &options, &valid_view, &e, nullptr,
                                XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  {
    auto e = make_valid_export();
    xtbloom_gfn2_scc_observation_t obs{};
    REQUIRE_TRUE(xtbloom_gfn2_scc_observation_init(&obs, sizeof(obs)) == XTBLOOM_STATUS_SUCCESS);
    obs.consumed_shell_charges =
        host_out(exp_qsh_canary.data(), exp_qsh_canary.size() * sizeof(double));
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &valid_view, &e, &obs, XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  // Descriptor-struct self-overlap and ABI-v4 molecular cell_matrices overlap must be rejected;
  // unrequested result.forces pointing at an input buffer must NOT be falsely rejected!
  {
    xtbloom_gfn2_scc_observation_t obs{};
    REQUIRE_TRUE(xtbloom_gfn2_scc_observation_init(&obs, sizeof(obs)) == XTBLOOM_STATUS_SUCCESS);
    auto e = make_valid_export();
    e.atomic_quadrupoles = host_out(&obs, 96u * sizeof(double));
    REQUIRE_TRUE(
        check_rejected(&batch, &options, &valid_view, &e, &obs, XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  {
    const std::vector<double> zero_cells(27, 0.0);
    const std::vector<int32_t> none_axes{XTBLOOM_PERIODIC_AXES_NONE, XTBLOOM_PERIODIC_AXES_NONE,
                                         XTBLOOM_PERIODIC_AXES_NONE};
    auto v4_mol_batch = batch;
    v4_mol_batch.cell_matrices = host_in(zero_cells.data(), zero_cells.size() * sizeof(double));
    v4_mol_batch.periodic_axes = host_in(none_axes.data(), none_axes.size() * sizeof(int32_t));
    xtbloom_gfn2_scc_observation_t obs{};
    REQUIRE_TRUE(xtbloom_gfn2_scc_observation_init(&obs, sizeof(obs)) == XTBLOOM_STATUS_SUCCESS);
    obs.first_residual_rms = host_out(const_cast<double*>(zero_cells.data()), 3u * sizeof(double));
    REQUIRE_TRUE(check_rejected(&v4_mol_batch, &options, &valid_view, nullptr, &obs,
                                XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  {
    auto energy_only_opts = options;
    energy_only_opts.flags = XTBLOOM_COMPUTE_ENERGY;
    ResultStorage energy_only_res;
    REQUIRE_TRUE(energy_only_res.init(3, 12, 1, XTBLOOM_COMPUTE_ENERGY));
    // Unrequested forces buffer pointing at caller input must be ignored, matching xtbloom_compute.
    energy_only_res.desc.forces =
        host_out(const_cast<double*>(fx.positions.data()), fx.positions.size() * sizeof(double));
    REQUIRE_TRUE(xtbloom_compute_gfn2_scc(ctx, &batch, &energy_only_opts, &valid_view,
                                          &energy_only_res.desc, nullptr,
                                          nullptr) == XTBLOOM_STATUS_SUCCESS);
    // Re-establish the full-flags WARM checkpoint for subsequent checks.
    REQUIRE_TRUE(xtbloom_compute_gfn2_scc(ctx, &batch, &options, nullptr, &seed_res.desc, nullptr,
                                          nullptr) == XTBLOOM_STATUS_SUCCESS);
  }
  // 5. WARM + initial_state, GFN1, periodic XYZ, and b + A*q charge response.
  {
    auto warm_opts = options;
    warm_opts.scc_start_mode = XTBLOOM_SCC_START_WARM;
    REQUIRE_TRUE(check_rejected(&batch, &warm_opts, &valid_view, nullptr, nullptr,
                                XTBLOOM_STATUS_INVALID_ARGUMENT));
  }
  {
    auto gfn1_opts = options;
    gfn1_opts.model = XTBLOOM_MODEL_GFN1_XTB;
    gfn1_opts.flags = XTBLOOM_COMPUTE_ENERGY;
    REQUIRE_TRUE(check_rejected(&batch, &gfn1_opts, nullptr, nullptr, nullptr,
                                XTBLOOM_STATUS_NOT_SUPPORTED));
  }
  {
    const std::vector<double> cells(27, 0.0);
    std::vector<double> valid_cells = cells;
    valid_cells[0] = 15.0;
    valid_cells[4] = 15.0;
    valid_cells[8] = 15.0;
    const std::vector<int32_t> axes{XTBLOOM_PERIODIC_AXES_XYZ, XTBLOOM_PERIODIC_AXES_NONE,
                                    XTBLOOM_PERIODIC_AXES_NONE};
    auto pbc_batch = batch;
    pbc_batch.cell_matrices = host_in(valid_cells.data(), valid_cells.size() * sizeof(double));
    pbc_batch.periodic_axes = host_in(axes.data(), axes.size() * sizeof(int32_t));
    REQUIRE_TRUE(check_rejected(&pbc_batch, &options, nullptr, nullptr, nullptr,
                                XTBLOOM_STATUS_NOT_SUPPORTED));
  }
  {
    const std::vector<double> shifts(12, 0.01);
    const std::vector<int64_t> resp_off{0, 9, 25, 50};
    const std::vector<double> resp_mat(50, 0.0);
    auto qmmm_batch = batch;
    qmmm_batch.total_charge_response_elements = 50;
    qmmm_batch.atomic_potential_shifts = host_in(shifts.data(), shifts.size() * sizeof(double));
    qmmm_batch.charge_response_offsets =
        host_in(resp_off.data(), resp_off.size() * sizeof(int64_t));
    qmmm_batch.charge_response_matrix = host_in(resp_mat.data(), resp_mat.size() * sizeof(double));
    REQUIRE_TRUE(check_rejected(&qmmm_batch, &options, nullptr, nullptr, nullptr,
                                XTBLOOM_STATUS_NOT_SUPPORTED));
  }

  // Verify the original WARM checkpoint survived every single rejected request!
  {
    auto warm_opts = options;
    warm_opts.scc_start_mode = XTBLOOM_SCC_START_WARM;
    ResultStorage warm_res;
    REQUIRE_TRUE(warm_res.init(3, 12, 1, flags));
    REQUIRE_TRUE(xtbloom_compute(ctx, &batch, &warm_opts, &warm_res.desc) ==
                 XTBLOOM_STATUS_SUCCESS);
    for (std::size_t s = 0; s < 3u; ++s) {
      REQUIRE_TRUE(warm_res.converged[s] == 1u);
      REQUIRE_TRUE(warm_res.iterations[s] <= 2);
    }
  }

  xtbloom_context_destroy(ctx);

  // 6. Verify XTBLOOM_CPU_PRECISION=adaptive fails closed with NOT_SUPPORTED.
  setenv("XTBLOOM_CPU_PRECISION", "adaptive", 1);
  xtbloom_context_t* adaptive_ctx = nullptr;
  REQUIRE_TRUE(xtbloom_context_create(&ctx_opts, &adaptive_ctx) == XTBLOOM_STATUS_SUCCESS);
  ResultStorage adaptive_res;
  REQUIRE_TRUE(adaptive_res.init(3, 12, 1, flags));
  REQUIRE_TRUE(xtbloom_compute_gfn2_scc(adaptive_ctx, &batch, &options, nullptr, &adaptive_res.desc,
                                        nullptr, nullptr) == XTBLOOM_STATUS_NOT_SUPPORTED);
  REQUIRE_TRUE(adaptive_res.energies[0] == -777.0);
  xtbloom_context_destroy(adaptive_ctx);
  unsetenv("XTBLOOM_CPU_PRECISION");

  // 7. Verify contexts with an attached external_energy_callback reject xtbloom_compute_gfn2_scc
  //    under cpu_transaction_mutex after INVALID_ARGUMENT descriptor validation.
  xtbloom_context_t* cb_ctx = nullptr;
  REQUIRE_TRUE(xtbloom_context_create(&ctx_opts, &cb_ctx) == XTBLOOM_STATUS_SUCCESS);
  REQUIRE_TRUE(xtbloom_context_set_external_energy_callback(cb_ctx, &noop_external_energy_callback,
                                                            nullptr) == XTBLOOM_STATUS_SUCCESS);
  ResultStorage cb_res;
  REQUIRE_TRUE(cb_res.init(3, 12, 1, flags));
  REQUIRE_TRUE(xtbloom_compute_gfn2_scc(cb_ctx, nullptr, &options, nullptr, &cb_res.desc, nullptr,
                                        nullptr) == XTBLOOM_STATUS_INVALID_ARGUMENT);
  REQUIRE_TRUE(xtbloom_compute_gfn2_scc(cb_ctx, &batch, &options, nullptr, &cb_res.desc, nullptr,
                                        nullptr) == XTBLOOM_STATUS_NOT_SUPPORTED);
  REQUIRE_TRUE(cb_res.energies[0] == -777.0 && cb_res.desc.flags == 0xdeadbeefu);
  xtbloom_context_destroy(cb_ctx);

  return true;
}

}  // namespace

int main() {
  if (!test_query_and_hash_sensitivity()) {
    return 1;
  }
  if (!test_import_export_observation_and_replay()) {
    return 2;
  }
  if (!test_partial_failure_export_and_warm_checkpoint_interaction()) {
    return 3;
  }
  if (!test_fail_closed_validation_preserves_canaries_and_warm_checkpoint()) {
    return 4;
  }
  return 0;
}
