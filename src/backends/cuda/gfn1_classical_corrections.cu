#include "backends/cuda/gfn1_classical_corrections.cuh"
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace xtbloom::detail::cuda {
namespace {

constexpr unsigned int kWarpThreads = 32u;
constexpr std::uint32_t kFullWarpMask = 0xffffffffu;
constexpr double kD3WeightFactor = 4.0;
constexpr double kD3Cutoff = 50.0;
constexpr double kD3SwitchWidth = 0.05;
constexpr double kD3S6 = 1.0;
constexpr double kD3S8 = 2.4;
constexpr double kCoordinationSteepness = 16.0;
constexpr double kCoordinationCutoff = 25.0;
constexpr double kCoordinationMinimumSquared = 1.0e-12;
constexpr double kD3MinimumSquared = 2.2204460492503131e-16;
constexpr double kHalogenCutoff = 20.0;
constexpr double kHalogenDamping = 0.44;
constexpr double kMaximumFinite = 0x1.fffffffffffffp+1023;
constexpr std::int64_t kInt64Maximum = 9223372036854775807LL;

struct AddressRange {
  std::uintptr_t begin = 0u;
  std::uintptr_t end = 0u;
  bool empty = true;
};

template <typename T>
bool make_range(const T* pointer, std::int64_t elements, AddressRange* range) noexcept {
  if (range == nullptr || elements < 0) return false;
  if (elements == 0) {
    *range = {};
    return pointer == nullptr;
  }
  if (pointer == nullptr || reinterpret_cast<std::uintptr_t>(pointer) % alignof(T) != 0u ||
      static_cast<std::uint64_t>(elements) >
          static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(T))) {
    return false;
  }
  const std::size_t bytes = static_cast<std::size_t>(elements) * sizeof(T);
  const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(pointer);
  if (begin > std::numeric_limits<std::uintptr_t>::max() - bytes) return false;
  *range = {begin, begin + bytes, false};
  return true;
}

bool overlaps(const AddressRange& first, const AddressRange& second) noexcept {
  return !first.empty && !second.empty && first.begin < second.end && second.begin < first.end;
}

template <std::size_t N, typename T>
bool append_range(std::array<AddressRange, N>& ranges, std::size_t* count, const T* pointer,
                  std::int64_t elements) noexcept {
  if (count == nullptr || *count >= N || !make_range(pointer, elements, &ranges[*count])) {
    return false;
  }
  ++*count;
  return true;
}

template <std::size_t N>
bool ranges_are_disjoint(const std::array<AddressRange, N>& ranges, std::size_t count) noexcept {
  if (count > N) return false;
  for (std::size_t first = 0; first < count; ++first) {
    for (std::size_t second = first + 1; second < count; ++second) {
      if (overlaps(ranges[first], ranges[second])) return false;
    }
  }
  return true;
}

__device__ void record_system_error(std::uint32_t* errors, std::int64_t system,
                                    Gfn1ClassicalCorrectionDeviceError error) {
  atomicCAS(errors + system,
            static_cast<std::uint32_t>(Gfn1ClassicalCorrectionDeviceError::kSuccess),
            static_cast<std::uint32_t>(error));
}

__device__ double smooth_cutoff(double distance, double* derivative) {
  const double inner = kD3Cutoff - kD3SwitchWidth;
  if (distance <= inner) {
    *derivative = 0.0;
    return 1.0;
  }
  if (distance >= kD3Cutoff) {
    *derivative = 0.0;
    return 0.0;
  }
  const double x = (kD3Cutoff - distance) / kD3SwitchWidth;
  *derivative = -30.0 * x * x * (1.0 - x) * (1.0 - x) / kD3SwitchWidth;
  return x * x * x * (10.0 + x * (-15.0 + 6.0 * x));
}

__device__ bool finite3(const double* values) {
  return isfinite(values[0]) && isfinite(values[1]) && isfinite(values[2]);
}

__device__ double distance_between(const double* positions, std::int64_t first, std::int64_t second,
                                   double delta[3]) {
  double r2 = 0.0;
  for (int axis = 0; axis < 3; ++axis) {
    delta[axis] = positions[3 * second + axis] - positions[3 * first + axis];
    r2 += delta[axis] * delta[axis];
  }
  return sqrt(r2);
}

__device__ double warp_reduce_sum(double value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(kFullWarpMask, value, offset);
  }
  return value;
}

__device__ bool prepare_atom_d3_weights(const Gfn1ClassicalCorrectionDevicePlan& plan,
                                        std::int64_t atom, double atom_coordination,
                                        const Gfn1ClassicalCorrectionDeviceWorkspace& workspace) {
  const std::uint8_t count = plan.reference_counts[atom];
  const std::int64_t offset = atom * kGfn1D3MaximumReferences;
  double norm = 0.0;
  double derivative_norm = 0.0;
  double maximum_cn = -kMaximumFinite;
  for (std::int64_t ref = 0; ref < kGfn1D3MaximumReferences; ++ref) {
    workspace.weights[offset + ref] = 0.0;
    workspace.weight_cn_derivatives[offset + ref] = 0.0;
    if (ref >= count) continue;
    const double ref_cn = plan.reference_cn[offset + ref];
    if (!isfinite(ref_cn)) return false;
    maximum_cn = fmax(maximum_cn, ref_cn);
    const double delta = ref_cn - atom_coordination;
    const double u = exp(-kD3WeightFactor * delta * delta);
    workspace.weights[offset + ref] = u;
    norm += u;
    derivative_norm += 2.0 * kD3WeightFactor * delta * u;
  }
  const double inverse_norm = 1.0 / norm;
  for (std::int64_t ref = 0; ref < count; ++ref) {
    const double ref_cn = plan.reference_cn[offset + ref];
    const double delta = ref_cn - atom_coordination;
    const double u = workspace.weights[offset + ref];
    double weight = u * inverse_norm;
    if (!isfinite(weight)) weight = ref_cn == maximum_cn ? 1.0 : 0.0;
    double derivative = 2.0 * kD3WeightFactor * delta * u * inverse_norm -
                        u * derivative_norm * inverse_norm * inverse_norm;
    if (!isfinite(derivative)) derivative = 0.0;
    workspace.weights[offset + ref] = weight;
    workspace.weight_cn_derivatives[offset + ref] = derivative;
  }
  return true;
}

__device__ bool resolve_d3_pair(const Gfn1ClassicalCorrectionDevicePlan& plan, std::int64_t system,
                                std::int64_t begin, std::int64_t atom, std::int64_t other,
                                const Gfn1ClassicalCorrectionDeviceWorkspace& workspace, double* c6,
                                double* atom_cn_derivative, double* damping_radius, double* rrij) {
  *c6 = 0.0;
  *atom_cn_derivative = 0.0;
  double other_cn_derivative = 0.0;
  const std::int64_t atom_offset = atom * kGfn1D3MaximumReferences;
  const std::int64_t other_offset = other * kGfn1D3MaximumReferences;
  const std::int64_t atom_count = plan.reference_counts[atom];
  const std::int64_t other_count = plan.reference_counts[other];

  if (plan.d3_table.elements != nullptr) {
    const std::uint32_t z_atom = static_cast<std::uint32_t>(plan.atomic_numbers[atom]);
    const std::uint32_t z_other = static_cast<std::uint32_t>(plan.atomic_numbers[other]);
    const double rr = 3.0 * plan.d3_table.r4r2[z_atom - 1u] * plan.d3_table.r4r2[z_other - 1u];
    const double rd = plan.d3_table.dispersion_a1 * sqrt(rr) + plan.d3_table.dispersion_a2;
    if (!(rd > 0.0) || !(rr > 0.0) || !isfinite(rd) || !isfinite(rr)) return false;
    *rrij = rr;
    *damping_radius = rd;

    const std::uint32_t low_z = z_atom <= z_other ? z_atom : z_other;
    const std::uint32_t high_z = z_atom <= z_other ? z_other : z_atom;
    const std::size_t elem_pair_idx = static_cast<std::size_t>(low_z - 1u) +
                                      static_cast<std::size_t>(high_z) * (high_z - 1u) / 2u;
    const auto pair_meta = plan.d3_table.pairs[elem_pair_idx];
    const std::uint32_t stride = pair_meta.first_reference_count;

    for (std::int64_t i = 0; i < atom_count; ++i) {
      const double wi = workspace.weights[atom_offset + i];
      const double di = workspace.weight_cn_derivatives[atom_offset + i];
      for (std::int64_t j = 0; j < other_count; ++j) {
        const std::uint32_t low_ref =
            z_atom <= z_other ? static_cast<std::uint32_t>(i) : static_cast<std::uint32_t>(j);
        const std::uint32_t high_ref =
            z_atom <= z_other ? static_cast<std::uint32_t>(j) : static_cast<std::uint32_t>(i);
        const double ref =
            plan.d3_table.reference_c6[pair_meta.c6_offset + high_ref * stride + low_ref];
        const double wj = workspace.weights[other_offset + j];
        const double dj = workspace.weight_cn_derivatives[other_offset + j];
        if (!isfinite(ref) || !isfinite(wi) || !isfinite(wj) || !isfinite(di) || !isfinite(dj)) {
          return false;
        }
        *c6 += wi * wj * ref;
        *atom_cn_derivative += di * wj * ref;
        other_cn_derivative += wi * dj * ref;
        if (!isfinite(*c6) || !isfinite(*atom_cn_derivative) || !isfinite(other_cn_derivative)) {
          return false;
        }
      }
    }
    return true;
  }

  const std::int64_t first = atom < other ? atom : other;
  const std::int64_t second = atom < other ? other : atom;
  const std::int64_t local_first = first - begin;
  const std::int64_t local_second = second - begin;
  const std::int64_t packed =
      plan.pair_offsets[system] + local_second * (local_second - 1) / 2 + local_first;
  const double rd = plan.pair_damping_radii[packed];
  const double rr = plan.pair_rrij[packed];
  if (!(rd > 0.0) || !(rr > 0.0) || !isfinite(rd) || !isfinite(rr)) return false;
  *damping_radius = rd;
  *rrij = rr;
  const std::int64_t c6_offset = packed * kGfn1D3ReferencePairStride;
  for (std::int64_t i = 0; i < atom_count; ++i) {
    const double wi = workspace.weights[atom_offset + i];
    const double di = workspace.weight_cn_derivatives[atom_offset + i];
    for (std::int64_t j = 0; j < other_count; ++j) {
      const std::int64_t first_ref = atom < other ? i : j;
      const std::int64_t second_ref = atom < other ? j : i;
      const double ref =
          plan.reference_c6[c6_offset + first_ref * kGfn1D3MaximumReferences + second_ref];
      const double wj = workspace.weights[other_offset + j];
      const double dj = workspace.weight_cn_derivatives[other_offset + j];
      if (!isfinite(ref) || !isfinite(wi) || !isfinite(wj) || !isfinite(di) || !isfinite(dj)) {
        return false;
      }
      *c6 += wi * wj * ref;
      *atom_cn_derivative += di * wj * ref;
      other_cn_derivative += wi * dj * ref;
      if (!isfinite(*c6) || !isfinite(*atom_cn_derivative) || !isfinite(other_cn_derivative)) {
        return false;
      }
    }
  }
  return true;
}

__global__ void topology_preflight_kernel(Gfn1ClassicalCorrectionDevicePlan plan,
                                          std::uint32_t* plan_error) {
  if (blockIdx.x != 0 || *plan_error != 0u) return;
  if (threadIdx.x == 0 &&
      (plan.atom_offsets[0] != 0 || plan.atom_offsets[plan.batch_size] != plan.total_atoms ||
       plan.pair_offsets[0] != 0 || plan.pair_offsets[plan.batch_size] != plan.total_pairs)) {
    atomicCAS(plan_error, 0u,
              static_cast<std::uint32_t>(Gfn1ClassicalCorrectionDeviceError::kInvalidTopology));
  }
  for (std::int64_t system = threadIdx.x; system < plan.batch_size; system += blockDim.x) {
    const std::int64_t atom_begin = plan.atom_offsets[system];
    const std::int64_t atom_end = plan.atom_offsets[system + 1];
    const std::int64_t pair_begin = plan.pair_offsets[system];
    const std::int64_t pair_end = plan.pair_offsets[system + 1];
    const std::int64_t atoms = atom_end - atom_begin;
    const bool product_safe = atoms >= 0 && atoms <= 1 + kInt64Maximum / 2 &&
                              (atoms < 2 || atoms <= kInt64Maximum / (atoms - 1));
    const std::int64_t expected_pairs = product_safe ? atoms * (atoms - 1) / 2 : -1;
    if (atom_begin < 0 || atom_begin >= atom_end || atom_end > plan.total_atoms || pair_begin < 0 ||
        pair_begin > pair_end || pair_end > plan.total_pairs || !product_safe ||
        pair_end - pair_begin != expected_pairs) {
      atomicCAS(plan_error, 0u,
                static_cast<std::uint32_t>(Gfn1ClassicalCorrectionDeviceError::kInvalidTopology));
    }
  }
}

/* Stage 1: per-system preflight, candidate staging, and per-atom D3 Gaussian
 * reference weights across one 32-lane warp per system. */
__global__ void preflight_and_weights_kernel(Gfn1ClassicalCorrectionDevicePlan plan,
                                             const double* positions, const double* coordination,
                                             const std::uint8_t* active_mask,
                                             const double* energies, const double* gradients,
                                             Gfn1ClassicalCorrectionDeviceWorkspace workspace,
                                             std::uint32_t* system_errors,
                                             const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  if (system >= plan.batch_size || *plan_error != 0u || system_errors[system] != 0u) return;
  const std::uint8_t active = active_mask == nullptr ? 1u : active_mask[system];
  if (active == 0u) return;
  if (active != 1u) {
    if (threadIdx.x == 0) {
      record_system_error(system_errors, system,
                          Gfn1ClassicalCorrectionDeviceError::kInvalidActiveMask);
    }
    return;
  }
  const std::int64_t begin = plan.atom_offsets[system];
  const std::int64_t end = plan.atom_offsets[system + 1];
  if (begin < 0 || begin >= end || end > plan.total_atoms) {
    if (threadIdx.x == 0) {
      record_system_error(system_errors, system,
                          Gfn1ClassicalCorrectionDeviceError::kInvalidTopology);
    }
    return;
  }

  bool input_bad = false;
  if (energies != nullptr && threadIdx.x == 0) {
    const double initial_energy = energies[system];
    workspace.batch_scratch[system] = initial_energy;
    if (!isfinite(initial_energy)) input_bad = true;
  }
  if (gradients != nullptr) {
    for (std::int64_t coordinate = 3 * begin + threadIdx.x; coordinate < 3 * end;
         coordinate += blockDim.x) {
      const double initial_gradient = gradients[coordinate];
      workspace.gradient_scratch[coordinate] = initial_gradient;
      if (!isfinite(initial_gradient)) input_bad = true;
    }
  }

  const bool compact_d3 = plan.d3_table.elements != nullptr;
  if (!compact_d3) {
    const std::int64_t pair_begin = plan.pair_offsets[system];
    const std::int64_t pair_end = plan.pair_offsets[system + 1];
    for (std::int64_t pair = pair_begin + threadIdx.x; pair < pair_end; pair += blockDim.x) {
      if (!(plan.pair_rrij[pair] > 0.0) || !isfinite(plan.pair_rrij[pair]) ||
          !(plan.pair_damping_radii[pair] > 0.0) || !isfinite(plan.pair_damping_radii[pair])) {
        input_bad = true;
        continue;
      }
      const std::int64_t reference_offset = pair * kGfn1D3ReferencePairStride;
      for (std::int64_t reference = 0; reference < kGfn1D3ReferencePairStride; ++reference) {
        if (!isfinite(plan.reference_c6[reference_offset + reference])) {
          input_bad = true;
          break;
        }
      }
    }
  }

  for (std::int64_t atom = begin + threadIdx.x; atom < end; atom += blockDim.x) {
    const std::uint8_t references = plan.reference_counts[atom];
    bool atom_valid = finite3(positions + 3 * atom) && isfinite(coordination[atom]) &&
                      (plan.covalent_radii[atom] > 0.0) && isfinite(plan.covalent_radii[atom]) &&
                      (plan.halogen_scaled_radii[atom] > 0.0) &&
                      isfinite(plan.halogen_scaled_radii[atom]) &&
                      isfinite(plan.halogen_bond_strength[atom]) && references > 0u &&
                      references <= kGfn1D3MaximumReferences && plan.halogen_donor[atom] <= 1u &&
                      plan.halogen_acceptor[atom] <= 1u;
    if (atom_valid && compact_d3) {
      const std::int32_t z = plan.atomic_numbers[atom];
      atom_valid = z >= 1 && z <= plan.d3_table.element_count &&
                   references == plan.d3_table.elements[z - 1].reference_count;
    }
    if (!atom_valid || !prepare_atom_d3_weights(plan, atom, coordination[atom], workspace)) {
      input_bad = true;
    }
  }

  if (__ballot_sync(kFullWarpMask, input_bad) != 0u) {
    if (threadIdx.x == 0) {
      record_system_error(system_errors, system,
                          Gfn1ClassicalCorrectionDeviceError::kNonfiniteInput);
    }
  }
}

/* Stage 2: atom-centric D3(BJ) pair energy, direct coordinate gradient, CN
 * adjoints, and halogen donor axis-neighbor discovery. */
__global__ void d3_pairs_and_halogen_axes_kernel(Gfn1ClassicalCorrectionDevicePlan plan,
                                                 const double* positions,
                                                 const std::uint8_t* active_mask,
                                                 bool compute_energy, bool compute_gradient,
                                                 Gfn1ClassicalCorrectionDeviceWorkspace workspace,
                                                 std::uint32_t* system_errors,
                                                 const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  if (system >= plan.batch_size || *plan_error != 0u || system_errors[system] != 0u) return;
  const std::uint8_t active = active_mask == nullptr ? 1u : active_mask[system];
  if (active != 1u) return;

  const std::int64_t begin = plan.atom_offsets[system];
  const std::int64_t end = plan.atom_offsets[system + 1];
  double lane_energy = 0.0;
  bool arith_bad = false;

  for (std::int64_t atom = begin + threadIdx.x; atom < end; atom += blockDim.x) {
    double adj_atom = 0.0;
    double gx = 0.0;
    double gy = 0.0;
    double gz = 0.0;
    const double ax = positions[3 * atom];
    const double ay = positions[3 * atom + 1];
    const double az = positions[3 * atom + 2];

    for (std::int64_t other = begin; other < end; ++other) {
      if (other == atom) continue;
      const double dx = ax - positions[3 * other];
      const double dy = ay - positions[3 * other + 1];
      const double dz = az - positions[3 * other + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (!isfinite(r2)) {
        arith_bad = true;
        break;
      }
      if (r2 < kD3MinimumSquared || r2 > kD3Cutoff * kD3Cutoff) continue;
      double c6 = 0.0;
      double d_atom = 0.0;
      double rd = 0.0;
      double rr = 0.0;
      if (!resolve_d3_pair(plan, system, begin, atom, other, workspace, &c6, &d_atom, &rd, &rr)) {
        arith_bad = true;
        break;
      }
      const double r = sqrt(r2);
      const double rd2 = rd * rd;
      const double rd4 = rd2 * rd2;
      const double rd6 = rd4 * rd2;
      const double rd8 = rd4 * rd4;
      const double r4 = r2 * r2;
      const double t6 = 1.0 / (r4 * r2 + rd6);
      const double t8 = 1.0 / (r4 * r4 + rd8);
      const double phi = kD3S6 * t6 + kD3S8 * rr * t8;
      const double derivative_over_distance =
          kD3S6 * (-6.0 * r4 * t6 * t6) + kD3S8 * rr * (-8.0 * r4 * r2 * t8 * t8);
      double cutoff_derivative = 0.0;
      const double cutoff = smooth_cutoff(r, &cutoff_derivative);
      const double damping = cutoff * phi;
      const double e = -c6 * damping;
      if (!isfinite(e)) {
        arith_bad = true;
        break;
      }
      if (other < atom && compute_energy) {
        lane_energy += e;
      }
      adj_atom += -d_atom * damping;
      if (compute_gradient) {
        const double scale =
            -c6 * (cutoff * derivative_over_distance + cutoff_derivative * phi / r);
        gx += scale * dx;
        gy += scale * dy;
        gz += scale * dz;
      }
    }

    workspace.coordination_adjoints[atom] = adj_atom;
    if (compute_gradient) {
      workspace.gradient_scratch[3 * atom] += gx;
      workspace.gradient_scratch[3 * atom + 1] += gy;
      workspace.gradient_scratch[3 * atom + 2] += gz;
    }

    workspace.axis_neighbors[atom] = -1;
    if (!arith_bad && plan.halogen_donor[atom] != 0u) {
      bool donor_active = false;
      for (std::int64_t acceptor = begin; acceptor < end; ++acceptor) {
        if (plan.halogen_acceptor[acceptor] == 0u) continue;
        double delta[3];
        const double distance = distance_between(positions, atom, acceptor, delta);
        if (!isfinite(distance)) {
          arith_bad = true;
          break;
        }
        if (distance <= kHalogenCutoff) {
          if (!(distance > 0.0)) {
            arith_bad = true;
            break;
          }
          donor_active = true;
        }
      }
      if (!arith_bad && donor_active) {
        double nearest = kMaximumFinite;
        for (std::int64_t other = begin; other < end; ++other) {
          if (other == atom) continue;
          double delta[3];
          const double r = distance_between(positions, atom, other, delta);
          if (!isfinite(r)) {
            arith_bad = true;
            break;
          }
          if (r > 0.0 && r < nearest) {
            nearest = r;
            workspace.axis_neighbors[atom] = other;
          }
        }
        if (!arith_bad && workspace.axis_neighbors[atom] < 0) {
          arith_bad = true;
        }
      }
    }
  }

  if (__ballot_sync(kFullWarpMask, arith_bad) != 0u) {
    if (threadIdx.x == 0) {
      record_system_error(system_errors, system,
                          Gfn1ClassicalCorrectionDeviceError::kNonfiniteArithmetic);
    }
    return;
  }

  if (compute_energy) {
    const double d3_energy = warp_reduce_sum(lane_energy);
    if (threadIdx.x == 0) {
      const double updated = workspace.batch_scratch[system] + d3_energy;
      workspace.batch_scratch[system] = updated;
      if (!isfinite(d3_energy) || !isfinite(updated)) {
        record_system_error(system_errors, system,
                            Gfn1ClassicalCorrectionDeviceError::kNonfiniteArithmetic);
      }
    }
  }
}

/* Stage 3 (gradients only): atom-centric GFN1 coordination-number VJP. */
__global__ void d3_cn_vjp_kernel(Gfn1ClassicalCorrectionDevicePlan plan, const double* positions,
                                 const std::uint8_t* active_mask,
                                 Gfn1ClassicalCorrectionDeviceWorkspace workspace,
                                 std::uint32_t* system_errors, const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  if (system >= plan.batch_size || *plan_error != 0u || system_errors[system] != 0u) return;
  const std::uint8_t active = active_mask == nullptr ? 1u : active_mask[system];
  if (active != 1u) return;

  const std::int64_t begin = plan.atom_offsets[system];
  const std::int64_t end = plan.atom_offsets[system + 1];
  bool arith_bad = false;

  for (std::int64_t atom = begin + threadIdx.x; atom < end; atom += blockDim.x) {
    double gx = 0.0;
    double gy = 0.0;
    double gz = 0.0;
    const double ax = positions[3 * atom];
    const double ay = positions[3 * atom + 1];
    const double az = positions[3 * atom + 2];
    const double rcov_atom = plan.covalent_radii[atom];
    const double adj_atom = workspace.coordination_adjoints[atom];

    for (std::int64_t other = begin; other < end; ++other) {
      if (other == atom) continue;
      const double dx = ax - positions[3 * other];
      const double dy = ay - positions[3 * other + 1];
      const double dz = az - positions[3 * other + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < kCoordinationMinimumSquared || r2 > kCoordinationCutoff * kCoordinationCutoff) {
        continue;
      }
      const double r = sqrt(r2);
      const double radius = rcov_atom + plan.covalent_radii[other];
      if (!(radius > 0.0) || !isfinite(radius)) {
        arith_bad = true;
        break;
      }
      const double argument = kCoordinationSteepness * (radius / r - 1.0);
      double logistic_derivative = 0.0;
      if (argument >= 0.0) {
        const double ex = exp(-argument);
        const double den = 1.0 + ex;
        logistic_derivative = ex / (den * den);
      } else {
        const double ex = exp(argument);
        const double den = 1.0 + ex;
        logistic_derivative = ex / (den * den);
      }
      const double derivative = -kCoordinationSteepness * radius / (r * r) * logistic_derivative;
      const double adj = adj_atom + workspace.coordination_adjoints[other];
      const double scale = adj * derivative / r;
      gx += scale * dx;
      gy += scale * dy;
      gz += scale * dz;
    }

    workspace.gradient_scratch[3 * atom] += gx;
    workspace.gradient_scratch[3 * atom + 1] += gy;
    workspace.gradient_scratch[3 * atom + 2] += gz;
  }

  if (__ballot_sync(kFullWarpMask, arith_bad) != 0u && threadIdx.x == 0) {
    record_system_error(system_errors, system,
                        Gfn1ClassicalCorrectionDeviceError::kNonfiniteArithmetic);
  }
}

/* Stage 4: halogen triple evaluation (when any active donor exists) + final
 * finiteness check and transactional output publication. */
__global__ void halogen_and_publish_kernel(Gfn1ClassicalCorrectionDevicePlan plan,
                                           const double* positions, const std::uint8_t* active_mask,
                                           double* energies, double* gradients,
                                           Gfn1ClassicalCorrectionDeviceWorkspace workspace,
                                           std::uint32_t* system_errors,
                                           const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  if (system >= plan.batch_size || *plan_error != 0u || system_errors[system] != 0u) return;
  const std::uint8_t active = active_mask == nullptr ? 1u : active_mask[system];
  if (active != 1u) return;

  const std::int64_t begin = plan.atom_offsets[system];
  const std::int64_t end = plan.atom_offsets[system + 1];

  bool lane_has_donor = false;
  for (std::int64_t atom = begin + threadIdx.x; atom < end; atom += blockDim.x) {
    if (workspace.axis_neighbors[atom] >= 0) {
      lane_has_donor = true;
      break;
    }
  }

  bool arith_bad = false;
  if (__ballot_sync(kFullWarpMask, lane_has_donor) != 0u) {
    if (gradients == nullptr) {
      double lane_halogen_energy = 0.0;
      for (std::int64_t donor = begin + threadIdx.x; donor < end; donor += blockDim.x) {
        const std::int64_t neighbor = workspace.axis_neighbors[donor];
        if (neighbor < 0) continue;
        for (std::int64_t acceptor = begin; acceptor < end; ++acceptor) {
          if (plan.halogen_acceptor[acceptor] == 0u || acceptor == neighbor) continue;
          double da[3], dn[3];
          const double ra = distance_between(positions, donor, acceptor, da);
          if (!isfinite(ra) || ra > kHalogenCutoff) continue;
          const double rn = distance_between(positions, donor, neighbor, dn);
          if (!(ra > 0.0) || !(rn > 0.0) || !isfinite(rn)) {
            arith_bad = true;
            break;
          }
          double cosine = 0.0;
          for (int axis = 0; axis < 3; ++axis) {
            cosine += (da[axis] / ra) * (dn[axis] / rn);
          }
          const double base = 0.5 * (1.0 - cosine);
          const double b2 = base * base;
          const double angular = b2 * b2 * b2;
          const double r0 = plan.halogen_scaled_radii[donor] + plan.halogen_scaled_radii[acceptor];
          if (!(r0 > 0.0) || !isfinite(r0)) {
            arith_bad = true;
            break;
          }
          const double ratio = ra / r0;
          const double ratio2 = ratio * ratio;
          const double ratio6 = ratio2 * ratio2 * ratio2;
          const double ratio12 = ratio6 * ratio6;
          const double radial = (1.0 - kHalogenDamping * ratio6) / (1.0 + ratio12);
          const double strength = plan.halogen_bond_strength[donor];
          if (!isfinite(strength)) {
            arith_bad = true;
            break;
          }
          const double e = strength * angular * radial;
          if (!isfinite(e)) {
            arith_bad = true;
            break;
          }
          lane_halogen_energy += e;
        }
      }
      const double total_halogen = warp_reduce_sum(lane_halogen_energy);
      if (threadIdx.x == 0 && energies != nullptr) {
        workspace.batch_scratch[system] += total_halogen;
        if (!isfinite(total_halogen)) arith_bad = true;
      }
    } else if (threadIdx.x == 0) {
      for (std::int64_t donor = begin; donor < end && !arith_bad; ++donor) {
        const std::int64_t neighbor = workspace.axis_neighbors[donor];
        if (neighbor < 0) continue;
        for (std::int64_t acceptor = begin; acceptor < end; ++acceptor) {
          if (plan.halogen_acceptor[acceptor] == 0u || acceptor == neighbor) continue;
          double da[3], dn[3];
          const double ra = distance_between(positions, donor, acceptor, da);
          if (!isfinite(ra) || ra > kHalogenCutoff) continue;
          const double rn = distance_between(positions, donor, neighbor, dn);
          if (!(ra > 0.0) || !(rn > 0.0) || !isfinite(rn)) {
            arith_bad = true;
            break;
          }
          double ua[3], un[3];
          double cosine = 0.0;
          for (int axis = 0; axis < 3; ++axis) {
            ua[axis] = da[axis] / ra;
            un[axis] = dn[axis] / rn;
            cosine += ua[axis] * un[axis];
          }
          const double base = 0.5 * (1.0 - cosine);
          const double b2 = base * base;
          const double angular = b2 * b2 * b2;
          const double r0 = plan.halogen_scaled_radii[donor] + plan.halogen_scaled_radii[acceptor];
          if (!(r0 > 0.0) || !isfinite(r0)) {
            arith_bad = true;
            break;
          }
          const double ratio = ra / r0;
          const double ratio2 = ratio * ratio;
          const double ratio6 = ratio2 * ratio2 * ratio2;
          const double ratio12 = ratio6 * ratio6;
          const double den = 1.0 + ratio12;
          const double radial = (1.0 - kHalogenDamping * ratio6) / den;
          const double strength = plan.halogen_bond_strength[donor];
          if (!isfinite(strength)) {
            arith_bad = true;
            break;
          }
          const double e = strength * angular * radial;
          if (!isfinite(e)) {
            arith_bad = true;
            break;
          }
          if (energies != nullptr) workspace.batch_scratch[system] += e;
          const double radial_dr = 6.0 * ratio6 / ra *
                                   (kHalogenDamping * ratio12 - 2.0 * ratio6 - kHalogenDamping) /
                                   (den * den);
          const double angular_dc = -3.0 * b2 * b2 * base;
          for (int axis = 0; axis < 3; ++axis) {
            const double dc_da = (un[axis] - cosine * ua[axis]) / ra;
            const double dc_dn = (ua[axis] - cosine * un[axis]) / rn;
            const double acceptor_gradient =
                strength * (radial * angular_dc * dc_da + angular * radial_dr * ua[axis]);
            const double neighbor_gradient = strength * radial * angular_dc * dc_dn;
            workspace.gradient_scratch[3 * acceptor + axis] += acceptor_gradient;
            workspace.gradient_scratch[3 * neighbor + axis] += neighbor_gradient;
            workspace.gradient_scratch[3 * donor + axis] -= acceptor_gradient + neighbor_gradient;
          }
        }
      }
    }
  }

  /* Ensure lane 0's halogen gradient writes are visible across all warp lanes
   * before checking finiteness and publishing caller outputs. */
  __syncwarp(kFullWarpMask);
  if (energies != nullptr && !isfinite(workspace.batch_scratch[system])) {
    arith_bad = true;
  }
  if (gradients != nullptr) {
    for (std::int64_t coordinate = 3 * begin + threadIdx.x; coordinate < 3 * end;
         coordinate += blockDim.x) {
      if (!isfinite(workspace.gradient_scratch[coordinate])) {
        arith_bad = true;
      }
    }
  }

  if (__ballot_sync(kFullWarpMask, arith_bad) != 0u) {
    if (threadIdx.x == 0) {
      record_system_error(system_errors, system,
                          Gfn1ClassicalCorrectionDeviceError::kNonfiniteArithmetic);
    }
    return;
  }

  if (energies != nullptr && threadIdx.x == 0) {
    energies[system] = workspace.batch_scratch[system];
  }
  if (gradients != nullptr) {
    for (std::int64_t coordinate = 3 * begin + threadIdx.x; coordinate < 3 * end;
         coordinate += blockDim.x) {
      gradients[coordinate] = workspace.gradient_scratch[coordinate];
    }
  }
}

}  // namespace

bool validate_gfn1_classical_correction_binding(
    const Gfn1ClassicalCorrectionDevicePlan& plan, const double* positions,
    const double* coordination_numbers, const std::uint8_t* active_mask, double* energies,
    double* gradients, const Gfn1ClassicalCorrectionDeviceWorkspace& workspace,
    std::uint32_t* system_errors, std::uint32_t* plan_error) noexcept {
  if (plan.batch_size <= 0 || plan.total_atoms <= 0 || plan.total_pairs < 0 ||
      plan.batch_size > static_cast<std::int64_t>(std::numeric_limits<unsigned int>::max()) ||
      plan.total_atoms > kInt64Maximum / 3 ||
      plan.total_atoms > kInt64Maximum / kGfn1D3MaximumReferences) {
    return false;
  }
  const bool compact_d3 = plan.d3_table.elements != nullptr;
  if (!compact_d3 && plan.total_pairs > kInt64Maximum / kGfn1D3ReferencePairStride) {
    return false;
  }

  const std::int64_t weight_elements = plan.total_atoms * kGfn1D3MaximumReferences;
  const std::int64_t coordinate_elements = plan.total_atoms * 3;
  if (plan.model != XtbModelFlavor::kGfn1 || plan.plan_token == 0u ||
      plan.atom_offset_elements != plan.batch_size + 1 ||
      plan.pair_offset_elements != plan.batch_size + 1 ||
      plan.covalent_radius_elements != plan.total_atoms ||
      plan.reference_count_elements != plan.total_atoms ||
      plan.reference_cn_elements != weight_elements ||
      plan.halogen_scaled_radius_elements != plan.total_atoms ||
      plan.halogen_bond_strength_elements != plan.total_atoms ||
      plan.halogen_donor_elements != plan.total_atoms ||
      plan.halogen_acceptor_elements != plan.total_atoms ||
      workspace.plan_token != plan.plan_token || workspace.weight_elements != weight_elements ||
      workspace.weight_cn_derivative_elements != weight_elements ||
      workspace.coordination_adjoint_elements != plan.total_atoms ||
      workspace.axis_neighbor_elements != plan.total_atoms ||
      workspace.batch_scratch_elements != plan.batch_size ||
      workspace.gradient_scratch_elements != coordinate_elements ||
      (energies == nullptr && gradients == nullptr)) {
    return false;
  }

  if (compact_d3) {
    if (plan.reference_c6 != nullptr || plan.reference_c6_elements != 0 ||
        plan.pair_rrij != nullptr || plan.pair_rrij_elements != 0 ||
        plan.pair_damping_radii != nullptr || plan.pair_damping_radius_elements != 0 ||
        plan.atomic_number_elements != plan.total_atoms ||
        plan.d3_table.element_count !=
            static_cast<std::int64_t>(parameters::gfn1_d3::kElementCount) ||
        plan.d3_table.pair_count !=
            static_cast<std::int64_t>(parameters::gfn1_d3::kElementPairCount) ||
        plan.d3_table.reference_c6_count !=
            static_cast<std::int64_t>(parameters::gfn1_d3::kReferenceC6Count) ||
        !std::isfinite(plan.d3_table.dispersion_a1) ||
        !std::isfinite(plan.d3_table.dispersion_a2)) {
      return false;
    }
  } else {
    const std::int64_t reference_c6_elements = plan.total_pairs * kGfn1D3ReferencePairStride;
    if (plan.atomic_numbers != nullptr || plan.atomic_number_elements != 0 ||
        plan.d3_table.pairs != nullptr || plan.d3_table.reference_c6 != nullptr ||
        plan.d3_table.r4r2 != nullptr || plan.d3_table.element_count != 0 ||
        plan.d3_table.pair_count != 0 || plan.d3_table.reference_c6_count != 0 ||
        plan.reference_c6_elements != reference_c6_elements ||
        plan.pair_rrij_elements != plan.total_pairs ||
        plan.pair_damping_radius_elements != plan.total_pairs) {
      return false;
    }
  }

  std::array<AddressRange, 10> writes{};
  std::size_t write_count = 0u;
  if (!append_range(writes, &write_count, energies, energies == nullptr ? 0 : plan.batch_size) ||
      !append_range(writes, &write_count, gradients,
                    gradients == nullptr ? 0 : coordinate_elements) ||
      !append_range(writes, &write_count, workspace.weights, weight_elements) ||
      !append_range(writes, &write_count, workspace.weight_cn_derivatives, weight_elements) ||
      !append_range(writes, &write_count, workspace.coordination_adjoints, plan.total_atoms) ||
      !append_range(writes, &write_count, workspace.axis_neighbors, plan.total_atoms) ||
      !append_range(writes, &write_count, workspace.batch_scratch, plan.batch_size) ||
      !append_range(writes, &write_count, workspace.gradient_scratch, coordinate_elements) ||
      !append_range(writes, &write_count, system_errors, plan.batch_size) ||
      !append_range(writes, &write_count, plan_error, 1) ||
      !ranges_are_disjoint(writes, write_count)) {
    return false;
  }

  std::array<AddressRange, 20> reads{};
  std::size_t read_count = 0u;
  if (!append_range(reads, &read_count, plan.atom_offsets, plan.atom_offset_elements) ||
      !append_range(reads, &read_count, plan.pair_offsets, plan.pair_offset_elements) ||
      !append_range(reads, &read_count, plan.covalent_radii, plan.covalent_radius_elements) ||
      !append_range(reads, &read_count, plan.reference_counts, plan.reference_count_elements) ||
      !append_range(reads, &read_count, plan.reference_cn, plan.reference_cn_elements) ||
      !append_range(reads, &read_count, plan.halogen_scaled_radii,
                    plan.halogen_scaled_radius_elements) ||
      !append_range(reads, &read_count, plan.halogen_bond_strength,
                    plan.halogen_bond_strength_elements) ||
      !append_range(reads, &read_count, plan.halogen_donor, plan.halogen_donor_elements) ||
      !append_range(reads, &read_count, plan.halogen_acceptor, plan.halogen_acceptor_elements) ||
      !append_range(reads, &read_count, positions, coordinate_elements) ||
      !append_range(reads, &read_count, coordination_numbers, plan.total_atoms) ||
      !append_range(reads, &read_count, active_mask,
                    active_mask == nullptr ? 0 : plan.batch_size)) {
    return false;
  }
  if (compact_d3) {
    if (!append_range(reads, &read_count, plan.atomic_numbers, plan.atomic_number_elements) ||
        !append_range(reads, &read_count, plan.d3_table.elements, plan.d3_table.element_count) ||
        !append_range(reads, &read_count, plan.d3_table.pairs, plan.d3_table.pair_count) ||
        !append_range(reads, &read_count, plan.d3_table.reference_c6,
                      plan.d3_table.reference_c6_count) ||
        !append_range(reads, &read_count, plan.d3_table.r4r2, plan.d3_table.element_count)) {
      return false;
    }
  } else {
    if (!append_range(reads, &read_count, plan.reference_c6, plan.reference_c6_elements) ||
        !append_range(reads, &read_count, plan.pair_rrij, plan.pair_rrij_elements) ||
        !append_range(reads, &read_count, plan.pair_damping_radii,
                      plan.pair_damping_radius_elements)) {
      return false;
    }
  }

  for (std::size_t read = 0u; read < read_count; ++read) {
    for (std::size_t write = 0u; write < write_count; ++write) {
      if (overlaps(reads[read], writes[write])) return false;
    }
  }
  return true;
}

cudaError_t add_gfn1_classical_corrections_cuda(
    const Gfn1ClassicalCorrectionDevicePlan& plan, const double* positions,
    const double* coordination_numbers, const std::uint8_t* active_mask, double* energies,
    double* gradients, const Gfn1ClassicalCorrectionDeviceWorkspace& workspace,
    std::uint32_t* system_errors, std::uint32_t* plan_error, cudaStream_t stream) noexcept {
  if (!validate_gfn1_classical_correction_binding(plan, positions, coordination_numbers,
                                                  active_mask, energies, gradients, workspace,
                                                  system_errors, plan_error)) {
    return cudaErrorInvalidValue;
  }
  const unsigned int grid = static_cast<unsigned int>(plan.batch_size);
  topology_preflight_kernel<<<1, 256, 0, stream>>>(plan, plan_error);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;

  preflight_and_weights_kernel<<<grid, kWarpThreads, 0, stream>>>(
      plan, positions, coordination_numbers, active_mask, energies, gradients, workspace,
      system_errors, plan_error);
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;

  d3_pairs_and_halogen_axes_kernel<<<grid, kWarpThreads, 0, stream>>>(
      plan, positions, active_mask, energies != nullptr, gradients != nullptr, workspace,
      system_errors, plan_error);
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;

  if (gradients != nullptr) {
    d3_cn_vjp_kernel<<<grid, kWarpThreads, 0, stream>>>(plan, positions, active_mask, workspace,
                                                        system_errors, plan_error);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }

  halogen_and_publish_kernel<<<grid, kWarpThreads, 0, stream>>>(
      plan, positions, active_mask, energies, gradients, workspace, system_errors, plan_error);
  return cudaGetLastError();
}

}  // namespace xtbloom::detail::cuda
