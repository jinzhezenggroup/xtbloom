// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.
//
// Deterministic seeded property/fuzz tests for versioned public C ABI
// descriptors (`struct_size`, `api_version`, enum tag domains, reserved fields,
// ragged `int64_t` offsets, buffer sizes, and DLPack dimensions/overflows).
// Every invalid descriptor mutation must fail cleanly without crashing or
// modifying caller output sentinels.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>

#include "xtbloom/xtbloom.h"

#define CHECK(condition)                                                                 \
  do {                                                                                   \
    if (!(condition)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition); \
      return EXIT_FAILURE;                                                               \
    }                                                                                    \
  } while (false)

namespace {

constexpr std::uint64_t kFuzzSeed = UINT64_C(0x5854424c4f4f4d31);

int fuzz_initializers_and_context_options(std::mt19937_64& rng) {
  std::uniform_int_distribution<int> kind_dist(0, 5);
  std::uniform_int_distribution<std::int32_t> tag_dist(-64, 256);

  for (int iter = 0; iter < 500; ++iter) {
    xtbloom_context_options_t options{};
    CHECK(xtbloom_context_options_init(&options, sizeof(options)) == XTBLOOM_STATUS_SUCCESS);

    switch (kind_dist(rng)) {
      case 0:
        options.struct_size =
            static_cast<std::uint32_t>(iter % 2 == 0 ? 0u : XTBLOOM_CONTEXT_OPTIONS_V1_SIZE - 1u);
        break;
      case 1:
        options.api_version = iter % 2 == 0 ? 0u : XTBLOOM_API_VERSION + 1u + (iter % 7u);
        break;
      case 2: {
        std::int32_t backend = tag_dist(rng);
        if (backend >= XTBLOOM_BACKEND_AUTO && backend <= XTBLOOM_BACKEND_CUDA) {
          backend = XTBLOOM_BACKEND_ROCM + 1 + (iter % 13);
        }
        options.backend = backend;
        break;
      }
      case 3:
        options.device_id = -2 - (iter % 17);
        break;
      case 4:
        options.cpu_threads = -1 - (iter % 19);
        break;
      case 5:
        options.reserved = 1 + (iter % 31);
        break;
    }

    xtbloom_context_t* out = reinterpret_cast<xtbloom_context_t*>(0x1);
    const xtbloom_status_t status = xtbloom_context_create(&options, &out);
    if (options.struct_size >= XTBLOOM_CONTEXT_OPTIONS_V1_SIZE &&
        options.api_version == XTBLOOM_API_VERSION && options.reserved == 0 &&
        options.device_id >= -1 && options.cpu_threads >= 0 &&
        options.backend == XTBLOOM_BACKEND_ROCM) {
      CHECK(status == XTBLOOM_STATUS_NOT_SUPPORTED);
    } else {
      CHECK(status == XTBLOOM_STATUS_INVALID_ARGUMENT);
    }
    CHECK(out == nullptr);
  }
  return EXIT_SUCCESS;
}

int fuzz_batch_and_compute_descriptors(xtbloom_context_t* cpu_ctx, std::mt19937_64& rng) {
  std::uniform_int_distribution<int> mutation_dist(0, 11);

  for (int iter = 0; iter < 1000; ++iter) {
    std::int64_t atom_offsets[3] = {0, 1, 2};
    std::int32_t atomic_numbers[2] = {1, 8};
    double positions[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 1.8};
    double charges[2] = {0.0, 0.0};
    std::int32_t uhf[2] = {1, 0};

    double sentinel_energies[2] = {101.5, -202.25};
    double sentinel_forces[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    std::int32_t sentinel_iters[2] = {77, 88};
    std::uint8_t sentinel_conv[2] = {9u, 9u};
    xtbloom_status_t sentinel_status[2] = {XTBLOOM_STATUS_INTERNAL_ERROR,
                                           XTBLOOM_STATUS_INTERNAL_ERROR};

    xtbloom_batch_t batch{};
    xtbloom_compute_options_t options{};
    xtbloom_batch_result_t result{};
    CHECK(xtbloom_batch_init(&batch, sizeof(batch)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_compute_options_init(&options, sizeof(options)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_batch_result_init(&result, sizeof(result)) == XTBLOOM_STATUS_SUCCESS);

    batch.batch_size = 2;
    batch.total_atoms = 2;
    batch.atom_offsets = {atom_offsets, sizeof(atom_offsets), XTBLOOM_MEMORY_HOST, 0};
    batch.atomic_numbers = {atomic_numbers, sizeof(atomic_numbers), XTBLOOM_MEMORY_HOST, 0};
    batch.positions = {positions, sizeof(positions), XTBLOOM_MEMORY_HOST, 0};
    batch.molecular_charges = {charges, sizeof(charges), XTBLOOM_MEMORY_HOST, 0};
    batch.unpaired_electrons = {uhf, sizeof(uhf), XTBLOOM_MEMORY_HOST, 0};

    options.flags = XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_FORCES;

    result.flags = 0x55aa55aau;
    result.energies = {sentinel_energies, sizeof(sentinel_energies), XTBLOOM_MEMORY_HOST, 0};
    result.forces = {sentinel_forces, sizeof(sentinel_forces), XTBLOOM_MEMORY_HOST, 0};
    result.scc_iterations = {sentinel_iters, sizeof(sentinel_iters), XTBLOOM_MEMORY_HOST, 0};
    result.scc_converged = {sentinel_conv, sizeof(sentinel_conv), XTBLOOM_MEMORY_HOST, 0};
    result.per_system_status = {sentinel_status, sizeof(sentinel_status), XTBLOOM_MEMORY_HOST, 0};

    switch (mutation_dist(rng)) {
      case 0:
        batch.struct_size = XTBLOOM_BATCH_V1_SIZE - 1u;
        break;
      case 1:
        options.api_version = XTBLOOM_API_VERSION + 9u;
        break;
      case 2:
        result.struct_size = XTBLOOM_BATCH_RESULT_V1_SIZE - 1u;
        break;
      case 3:
        /* Ragged offset overflow / non-monotonicity. */
        atom_offsets[1] = iter % 2 == 0 ? -1 : std::numeric_limits<std::int64_t>::max();
        break;
      case 4:
        /* Terminal offset disagrees with total_atoms. */
        atom_offsets[2] = 3;
        break;
      case 5:
        /* Truncated caller buffer byte size. */
        batch.positions.size_bytes = sizeof(positions) - sizeof(double);
        break;
      case 6:
        /* Non-null size with NULL data pointer. */
        batch.positions.data = nullptr;
        break;
      case 7:
        /* Reserved or unknown memory_space tag. */
        batch.positions.memory_space =
            iter % 2 == 0 ? XTBLOOM_MEMORY_ROCM_DEVICE : static_cast<xtbloom_memory_space_t>(42);
        break;
      case 8:
        /* Unknown model or start-mode tag. */
        options.model = static_cast<xtbloom_model_t>(iter % 2 == 0 ? 0 : 77);
        break;
      case 9:
        /* Non-zero reserved field in buffer or options. */
        if (iter % 2 == 0) {
          batch.positions.reserved = 1u;
        } else {
          options.reserved_v2 = 1;
        }
        break;
      case 10:
        /* Aliasing two distinct output buffers. */
        result.forces.data = result.energies.data;
        result.forces.size_bytes = sizeof(sentinel_forces);
        break;
      case 11:
        /* Invalid spin_channels tag or negative batch count (both caught at the
         * provider-independent descriptor validation boundary). */
        if (iter % 2 == 0) {
          options.scc_start_mode = static_cast<xtbloom_scc_start_mode_t>(iter % 4 == 0 ? 0 : 99);
        } else {
          batch.batch_size = -1;
        }
        break;
    }

    const xtbloom_status_t status = xtbloom_compute(cpu_ctx, &batch, &options, &result);
    CHECK(status == XTBLOOM_STATUS_INVALID_ARGUMENT || status == XTBLOOM_STATUS_NOT_SUPPORTED);
    CHECK(result.flags == 0x55aa55aau);
    CHECK(sentinel_energies[0] == 101.5 && sentinel_energies[1] == -202.25);
    CHECK(sentinel_forces[0] == 1.0 && sentinel_forces[5] == 6.0);
    CHECK(sentinel_iters[0] == 77 && sentinel_iters[1] == 88);
    CHECK(sentinel_conv[0] == 9u && sentinel_conv[1] == 9u);
    CHECK(sentinel_status[0] == XTBLOOM_STATUS_INTERNAL_ERROR &&
          sentinel_status[1] == XTBLOOM_STATUS_INTERNAL_ERROR);
  }
  return EXIT_SUCCESS;
}

int fuzz_dlpack_views(std::mt19937_64& rng) {
  xtbloom_result_owner_options_t owner_options{};
  CHECK(xtbloom_result_owner_options_init(&owner_options, sizeof(owner_options)) ==
        XTBLOOM_STATUS_SUCCESS);
  owner_options.memory_space = XTBLOOM_MEMORY_HOST;
  owner_options.device_id = -1;
  owner_options.size_bytes = 512u;

  xtbloom_result_owner_t* owner = nullptr;
  CHECK(xtbloom_result_owner_create(&owner_options, &owner) == XTBLOOM_STATUS_SUCCESS &&
        owner != nullptr);

  std::uniform_int_distribution<int> mutation_dist(0, 7);
  for (int iter = 0; iter < 500; ++iter) {
    std::int64_t shape[3] = {4, 4, 2};
    xtbloom_dlpack_view_t view{};
    view.struct_size = sizeof(view);
    view.api_version = XTBLOOM_API_VERSION;
    view.byte_offset = 0u;
    view.dtype_code = 2;
    view.dtype_bits = 64;
    view.dtype_lanes = 1;
    view.ndim = 3;
    view.shape = shape;

    switch (mutation_dist(rng)) {
      case 0:
        view.struct_size = XTBLOOM_DLPACK_VIEW_V1_SIZE - 1u;
        break;
      case 1:
        view.api_version = XTBLOOM_API_VERSION + 1u;
        break;
      case 2:
        view.ndim = -1 - (iter % 5);
        break;
      case 3:
        /* Dimension multiplication overflow. */
        shape[0] = std::numeric_limits<std::int64_t>::max() / 2;
        shape[1] = 16;
        break;
      case 4:
        /* Negative dimension after a positive prefix. */
        shape[1] = -3;
        break;
      case 5:
        /* byte_offset overflow or unaligned scalar offset. */
        view.byte_offset = iter % 2 == 0 ? std::numeric_limits<std::size_t>::max() - 4u : 3u;
        break;
      case 6:
        /* Non-scalar lanes or unsupported dtype bits. */
        if (iter % 2 == 0) {
          view.dtype_lanes = 2;
        } else {
          view.dtype_bits = 128;
        }
        break;
      case 7:
        view.reserved = 1;
        break;
    }

    void* managed = reinterpret_cast<void*>(0xdeadbeefULL);
    CHECK(xtbloom_result_owner_export_dltensor(owner, &view, iter % 2, &managed) ==
          XTBLOOM_STATUS_INVALID_ARGUMENT);
    CHECK(managed == nullptr);
  }

  xtbloom_result_owner_release(owner);
  return EXIT_SUCCESS;
}

}  // namespace

int main() {
  std::mt19937_64 rng(kFuzzSeed);
  if (fuzz_initializers_and_context_options(rng) != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }

  xtbloom_context_options_t options{};
  CHECK(xtbloom_context_options_init(&options, sizeof(options)) == XTBLOOM_STATUS_SUCCESS);
  options.backend = XTBLOOM_BACKEND_CPU;
  options.cpu_threads = 1;
  xtbloom_context_t* cpu_ctx = nullptr;
  CHECK(xtbloom_context_create(&options, &cpu_ctx) == XTBLOOM_STATUS_SUCCESS && cpu_ctx != nullptr);

  const int batch_rc = fuzz_batch_and_compute_descriptors(cpu_ctx, rng);
  xtbloom_context_destroy(cpu_ctx);
  if (batch_rc != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }

  if (fuzz_dlpack_views(rng) != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
