// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.
//
// Deterministic fault-injection and internal runtime coverage for public C API
// allocation-failure paths (`src/api.cpp`, `src/runtime/backend.cpp`, and
// `src/runtime/result_owner.cpp`). Compiled as an isolated test binary with
// `XTBLOOM_ALLOCATION_FAULT_INJECTION_TESTING=1` so the production library
// carries zero fault-injection branches or exported test symbols.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "runtime/backend.hpp"
#include "runtime/fault_injection.hpp"
#include "runtime/result_owner.hpp"
#include "xtbloom/xtbloom.h"

#define CHECK(condition)                                                                 \
  do {                                                                                   \
    if (!(condition)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition); \
      return EXIT_FAILURE;                                                               \
    }                                                                                    \
  } while (false)

namespace {

struct FaultGuard {
  explicit FaultGuard(std::size_t skip_count) {
    xtbloom::detail::arm_allocation_failure_after_for_testing(skip_count);
  }
  ~FaultGuard() { xtbloom::detail::disarm_allocation_failure_for_testing(); }
};

int test_internal_result_owner_helpers() {
  std::string error;
  void* ptr = reinterpret_cast<void*>(0x1);
  CHECK(xtbloom::detail::allocate_host_result_arena(64u, nullptr, error) ==
        XTBLOOM_STATUS_INVALID_ARGUMENT);
  CHECK(!error.empty());
  CHECK(xtbloom::detail::allocate_host_result_arena(0u, &ptr, error) ==
        XTBLOOM_STATUS_INVALID_ARGUMENT);
  CHECK(ptr == nullptr);
  xtbloom::detail::free_host_result_arena(nullptr);

  {
    FaultGuard fail_immediately(0u);
    ptr = reinterpret_cast<void*>(0x1);
    CHECK(xtbloom::detail::allocate_host_result_arena(128u, &ptr, error) ==
          XTBLOOM_STATUS_ALLOCATION_FAILED);
    CHECK(ptr == nullptr);
  }

  /* Exercise all DLPack dtype width and device-type branches. */
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackInt, 8) == 1u);
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackUInt, 8) == 1u);
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackFloat, 8) == 0u);
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackInt, 16) == 2u);
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackUInt, 16) == 0u);
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackInt, 32) == 4u);
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackFloat, 32) == 4u);
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackUInt, 32) == 0u);
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackInt, 64) == 8u);
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackFloat, 64) == 8u);
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackUInt, 64) == 0u);
  CHECK(xtbloom::detail::dlpack_dtype_size(xtbloom::detail::kDlpackFloat, 128) == 0u);

  CHECK(xtbloom::detail::dlpack_device_type(XTBLOOM_MEMORY_HOST) == xtbloom::detail::kDlpackCpu);
  CHECK(xtbloom::detail::dlpack_device_type(XTBLOOM_MEMORY_CUDA_DEVICE) ==
        xtbloom::detail::kDlpackCuda);
  CHECK(xtbloom::detail::dlpack_device_type(XTBLOOM_MEMORY_ROCM_DEVICE) == -1);

  /* Defensive non-host ResultOwner destruction branch. */
  auto* defensive_owner =
      new xtbloom::detail::ResultOwner(XTBLOOM_MEMORY_ROCM_DEVICE, 0, 64u, nullptr);
  defensive_owner->retain();
  CHECK(!defensive_owner->release());
  CHECK(defensive_owner->release());
  return EXIT_SUCCESS;
}

int test_internal_backend_cache_allocation_failures() {
  xtbloom_context_options_t options{};
  CHECK(xtbloom_context_options_init(&options, sizeof(options)) == XTBLOOM_STATUS_SUCCESS);
  options.backend = XTBLOOM_BACKEND_CPU;
  options.cpu_threads = 1;

  xtbloom::detail::Context* ctx = nullptr;
  std::string error;
  CHECK(xtbloom::detail::create_context(options, ctx, error) == XTBLOOM_STATUS_SUCCESS);
  CHECK(ctx != nullptr);

  /* Fail worker pool creation, verify context remains clean and retryable. */
  {
    FaultGuard fail_pool(0u);
    CHECK(xtbloom::detail::ensure_cpu_worker_pool(*ctx, error) == XTBLOOM_STATUS_ALLOCATION_FAILED);
    CHECK(ctx->cpu_worker_pool == nullptr);
  }
  {
    FaultGuard fail_gfn1_pool(0u);
    CHECK(xtbloom::detail::ensure_gfn1_cpu_execution_cache(*ctx, error) ==
          XTBLOOM_STATUS_ALLOCATION_FAILED);
    CHECK(ctx->cpu_worker_pool == nullptr);
    CHECK(ctx->gfn1_cpu_execution_cache == nullptr);
  }
  {
    FaultGuard fail_gfn1_cache(1u);
    CHECK(xtbloom::detail::ensure_gfn1_cpu_execution_cache(*ctx, error) ==
          XTBLOOM_STATUS_ALLOCATION_FAILED);
    CHECK(ctx->cpu_worker_pool == nullptr);
    CHECK(ctx->gfn1_cpu_execution_cache == nullptr);
  }
  {
    FaultGuard fail_gfn2_pool(0u);
    CHECK(xtbloom::detail::ensure_gfn2_cpu_execution_cache(*ctx, error) ==
          XTBLOOM_STATUS_ALLOCATION_FAILED);
    CHECK(ctx->cpu_worker_pool == nullptr);
    CHECK(ctx->gfn2_cpu_execution_cache == nullptr);
  }
  {
    FaultGuard fail_gfn2_cache(1u);
    CHECK(xtbloom::detail::ensure_gfn2_cpu_execution_cache(*ctx, error) ==
          XTBLOOM_STATUS_ALLOCATION_FAILED);
    CHECK(ctx->cpu_worker_pool == nullptr);
    CHECK(ctx->gfn2_cpu_execution_cache == nullptr);
  }

  /* Subsequent uninjected calls succeed and reuse the created caches. */
  CHECK(xtbloom::detail::ensure_cpu_worker_pool(*ctx, error) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom::detail::ensure_cpu_worker_pool(*ctx, error) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom::detail::ensure_gfn1_cpu_execution_cache(*ctx, error) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom::detail::ensure_gfn1_cpu_execution_cache(*ctx, error) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom::detail::ensure_gfn2_cpu_execution_cache(*ctx, error) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom::detail::ensure_gfn2_cpu_execution_cache(*ctx, error) == XTBLOOM_STATUS_SUCCESS);

  delete ctx;
  return EXIT_SUCCESS;
}

int test_public_api_allocation_failures() {
  xtbloom_context_options_t options{};
  CHECK(xtbloom_context_options_init(&options, sizeof(options)) == XTBLOOM_STATUS_SUCCESS);
  options.backend = XTBLOOM_BACKEND_CPU;
  options.cpu_threads = 1;

  /* 1. Context implementation and wrapper allocation failures. */
  for (std::size_t skip : {0u, 1u}) {
    FaultGuard guard(skip);
    xtbloom_context_t* failed_ctx = reinterpret_cast<xtbloom_context_t*>(0x1);
    CHECK(xtbloom_context_create(&options, &failed_ctx) == XTBLOOM_STATUS_ALLOCATION_FAILED);
    CHECK(failed_ctx == nullptr);
    CHECK(std::strlen(xtbloom_get_last_error()) > 0u);
  }

  xtbloom_context_t* ctx = nullptr;
  CHECK(xtbloom_context_create(&options, &ctx) == XTBLOOM_STATUS_SUCCESS && ctx != nullptr);

  /* 2. Request implementation and wrapper allocation failures. */
  for (std::size_t skip : {0u, 1u}) {
    FaultGuard guard(skip);
    xtbloom_request_t* req = reinterpret_cast<xtbloom_request_t*>(0x1);
    CHECK(xtbloom_request_create(ctx, &req) == XTBLOOM_STATUS_ALLOCATION_FAILED);
    CHECK(req == nullptr);
  }

  /* 3. Plan implementation, execution-cache, and wrapper allocation failures. */
  const std::int64_t atom_offsets[2] = {0, 2};
  const std::int32_t atomic_numbers[2] = {1, 1};
  const double positions[6] = {-0.7, 0.0, 0.0, 0.7, 0.0, 0.0};
  const double charges[1] = {0.0};
  const std::int32_t uhf[1] = {0};

  xtbloom_batch_t batch{};
  xtbloom_compute_options_t compute_options{};
  CHECK(xtbloom_batch_init(&batch, sizeof(batch)) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_compute_options_init(&compute_options, sizeof(compute_options)) ==
        XTBLOOM_STATUS_SUCCESS);
  batch.batch_size = 1;
  batch.total_atoms = 2;
  batch.atom_offsets = {atom_offsets, sizeof(atom_offsets), XTBLOOM_MEMORY_HOST, 0};
  batch.atomic_numbers = {atomic_numbers, sizeof(atomic_numbers), XTBLOOM_MEMORY_HOST, 0};
  batch.positions = {positions, sizeof(positions), XTBLOOM_MEMORY_HOST, 0};
  batch.molecular_charges = {charges, sizeof(charges), XTBLOOM_MEMORY_HOST, 0};
  batch.unpaired_electrons = {uhf, sizeof(uhf), XTBLOOM_MEMORY_HOST, 0};
  compute_options.flags = XTBLOOM_COMPUTE_ENERGY;

  /* Sites 0 (ModelPlan) and 1 (CpuWorkerPool) run before LP64 provider loading.
   * Site 2 (public xtbloom_plan_t handle wrapper) runs after prepare_plan, so in
   * builds without an LP64 BLAS/LAPACK runtime it returns BACKEND_UNAVAILABLE
   * before reaching the wrapper allocation. */
  for (std::size_t skip : {0u, 1u}) {
    FaultGuard guard(skip);
    xtbloom_plan_t* plan = reinterpret_cast<xtbloom_plan_t*>(0x1);
    CHECK(xtbloom_plan_create(ctx, &batch, &compute_options, &plan) ==
          XTBLOOM_STATUS_ALLOCATION_FAILED);
    CHECK(plan == nullptr);
  }
  {
    FaultGuard guard(2u);
    xtbloom_plan_t* plan = reinterpret_cast<xtbloom_plan_t*>(0x1);
    const xtbloom_status_t plan_status = xtbloom_plan_create(ctx, &batch, &compute_options, &plan);
    CHECK(plan_status == XTBLOOM_STATUS_ALLOCATION_FAILED ||
          plan_status == XTBLOOM_STATUS_BACKEND_UNAVAILABLE);
    CHECK(plan == nullptr);
  }

  /* 4. ResultOwner arena, implementation, wrapper, and DLPack export failures. */
  xtbloom_result_owner_options_t owner_options{};
  CHECK(xtbloom_result_owner_options_init(&owner_options, sizeof(owner_options)) ==
        XTBLOOM_STATUS_SUCCESS);
  owner_options.memory_space = XTBLOOM_MEMORY_HOST;
  owner_options.device_id = -1;
  owner_options.size_bytes = 256u;

  for (std::size_t skip : {0u, 1u, 2u}) {
    FaultGuard guard(skip);
    xtbloom_result_owner_t* owner = reinterpret_cast<xtbloom_result_owner_t*>(0x1);
    CHECK(xtbloom_result_owner_create(&owner_options, &owner) == XTBLOOM_STATUS_ALLOCATION_FAILED);
    CHECK(owner == nullptr);
  }

  xtbloom_result_owner_t* owner = nullptr;
  CHECK(xtbloom_result_owner_create(&owner_options, &owner) == XTBLOOM_STATUS_SUCCESS &&
        owner != nullptr);
  const std::int64_t shape[1] = {4};
  xtbloom_dlpack_view_t view{};
  view.struct_size = sizeof(view);
  view.api_version = XTBLOOM_API_VERSION;
  view.dtype_code = 2;
  view.dtype_bits = 64;
  view.dtype_lanes = 1;
  view.ndim = 1;
  view.shape = shape;
  {
    FaultGuard guard(0u);
    void* managed = reinterpret_cast<void*>(0x1);
    CHECK(xtbloom_result_owner_export_dltensor(owner, &view, 1, &managed) ==
          XTBLOOM_STATUS_ALLOCATION_FAILED);
    CHECK(managed == nullptr);
  }
  xtbloom_result_owner_release(owner);
  xtbloom_context_destroy(ctx);
  return EXIT_SUCCESS;
}

}  // namespace

int main() {
  if (test_internal_result_owner_helpers() != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  if (test_internal_backend_cache_allocation_failures() != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  if (test_public_api_allocation_failures() != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
