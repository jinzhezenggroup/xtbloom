#include "runtime/backend.hpp"
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <utility>

#include "runtime/cpu_worker_pool.hpp"
#include "runtime/fault_injection.hpp"
#include "runtime/gfn1_cpu_execution.hpp"
#include "runtime/gfn2_cpu_execution.hpp"
#if defined(XTBLOOM_HAS_CUDA)
#include "runtime/gfn2_cuda_execution.hpp"
#endif

namespace xtbloom::detail {
namespace {

bool resolve_cuda(std::int32_t requested_device, std::int32_t& resolved_device,
                  std::string& error) {
#if defined(XTBLOOM_HAS_CUDA)
  return resolve_cuda_device(requested_device, resolved_device, error);
#else
  (void)requested_device;
  resolved_device = -1;
  error = "the xtbloom library was built without CUDA support";
  return false;
#endif
}

xtbloom_status_t read_cpu_precision_policy(CpuPrecisionPolicy& policy, std::string& error) {
  const char* value = std::getenv("XTBLOOM_CPU_PRECISION");
  if (value == nullptr || std::strcmp(value, "fp64") == 0) {
    policy = CpuPrecisionPolicy::kFloat64;
    return XTBLOOM_STATUS_SUCCESS;
  }
  if (std::strcmp(value, "adaptive") == 0) {
    policy = CpuPrecisionPolicy::kAdaptive;
    return XTBLOOM_STATUS_SUCCESS;
  }
  error = "XTBLOOM_CPU_PRECISION must be unset or exactly 'fp64' or 'adaptive' for a CPU context";
  return XTBLOOM_STATUS_INVALID_ARGUMENT;
}

}  // namespace

xtbloom_status_t create_context(const xtbloom_context_options_t& options, Context*& context,
                                std::string& error) {
  context = nullptr;

  if (options.device_id < -1) {
    error = "device_id must be -1 (automatic) or a non-negative device index";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (options.cpu_threads < 0) {
    error = "cpu_threads must be zero (automatic) or positive";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }

  xtbloom_backend_t selected = options.backend;
  std::int32_t resolved_device = -1;
  if (selected == XTBLOOM_BACKEND_AUTO) {
    std::string cuda_error;
    if (resolve_cuda(options.device_id, resolved_device, cuda_error)) {
      selected = XTBLOOM_BACKEND_CUDA;
    } else if (options.device_id >= 0 || options.stream != nullptr) {
      error = std::move(cuda_error);
      return XTBLOOM_STATUS_BACKEND_UNAVAILABLE;
    } else {
      selected = XTBLOOM_BACKEND_CPU;
    }
  }

  if (selected == XTBLOOM_BACKEND_CUDA &&
      !resolve_cuda(options.device_id, resolved_device, error)) {
    return XTBLOOM_STATUS_BACKEND_UNAVAILABLE;
  }
#if defined(XTBLOOM_HAS_CUDA)
  if (selected == XTBLOOM_BACKEND_CUDA && !ensure_cuda_gfn2_parameters(resolved_device, error)) {
    return XTBLOOM_STATUS_BACKEND_UNAVAILABLE;
  }
#endif
  if (selected == XTBLOOM_BACKEND_ROCM) {
    error = "the ROCm backend is reserved but not implemented";
    return XTBLOOM_STATUS_NOT_SUPPORTED;
  }
  if (selected != XTBLOOM_BACKEND_CPU && selected != XTBLOOM_BACKEND_CUDA) {
    error = "unknown backend value";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }
  if (selected == XTBLOOM_BACKEND_CPU && options.stream != nullptr) {
    error = "a native GPU stream cannot be attached to the CPU backend";
    return XTBLOOM_STATUS_INVALID_ARGUMENT;
  }

  CpuIsa resolved_cpu_isa = CpuIsa::kBaseline;
  if (selected == XTBLOOM_BACKEND_CPU) {
    const xtbloom_status_t isa_status = resolve_cpu_isa_from_environment(resolved_cpu_isa, error);
    if (isa_status != XTBLOOM_STATUS_SUCCESS) {
      return isa_status;
    }
  }

  CpuPrecisionPolicy cpu_precision = CpuPrecisionPolicy::kFloat64;
  if (selected == XTBLOOM_BACKEND_CPU) {
    const xtbloom_status_t status = read_cpu_precision_policy(cpu_precision, error);
    if (status != XTBLOOM_STATUS_SUCCESS) {
      return status;
    }
  }

  Context* created = should_fail_allocation_for_testing() ? nullptr : new (std::nothrow) Context{};
  if (created == nullptr) {
    error = "failed to allocate a xtbloom context";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  }

  created->backend = selected;
  created->device_id = resolved_device;
  created->cpu_threads = options.cpu_threads;
  created->cpu_isa = resolved_cpu_isa;
  created->stream = options.stream;
  created->cpu_precision = cpu_precision;
#if defined(XTBLOOM_HAS_CUDA)
  if (selected == XTBLOOM_BACKEND_CUDA) {
    try {
      /* The public CUDA transaction owns one context-scoped fixed-topology
       * runtime so repeated calls can reuse stable plans and device arenas. */
      created->gfn2_cuda_execution_cache =
          std::make_shared<Gfn2CudaExecutionCache>(resolved_device, options.stream);
    } catch (const std::bad_alloc&) {
      delete created;
      error = "failed to allocate CUDA GFN2 execution cache";
      return XTBLOOM_STATUS_ALLOCATION_FAILED;
    }
  }
#endif
  context = created;
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t ensure_cpu_worker_pool(Context& context, std::string& error) {
  if (context.cpu_worker_pool != nullptr) {
    error.clear();
    return XTBLOOM_STATUS_SUCCESS;
  }
  try {
    if (should_fail_allocation_for_testing()) {
      throw std::bad_alloc{};
    }
    auto pool = std::make_shared<CpuWorkerPool>(resolve_cpu_threads(context.cpu_threads));
#if defined(XTBLOOM_CPU_WORKER_TEARDOWN_TESTING)
    pool->set_force_background_claim_for_testing(true);
#endif
    context.cpu_worker_pool = std::move(pool);
  } catch (const std::bad_alloc&) {
    error = "failed to allocate the context CPU worker pool";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  }
  error.clear();
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t ensure_gfn1_cpu_execution_cache(Context& context, std::string& error) {
  if (context.gfn1_cpu_execution_cache != nullptr) {
    error.clear();
    return XTBLOOM_STATUS_SUCCESS;
  }
  try {
    /* The caller holds cpu_transaction_mutex, so first use cannot race another
     * model call. Commit the shared worker pool and model cache together so an
     * allocation failure leaves the context untouched and retryable. */
    std::shared_ptr<CpuWorkerPool> pool = context.cpu_worker_pool;
    if (pool == nullptr) {
      if (should_fail_allocation_for_testing()) {
        throw std::bad_alloc{};
      }
      pool = std::make_shared<CpuWorkerPool>(resolve_cpu_threads(context.cpu_threads));
#if defined(XTBLOOM_CPU_WORKER_TEARDOWN_TESTING)
      pool->set_force_background_claim_for_testing(true);
#endif
    }
    if (should_fail_allocation_for_testing()) {
      throw std::bad_alloc{};
    }
    auto cache = std::make_shared<Gfn1CpuExecutionCache>(pool);
    context.cpu_worker_pool = std::move(pool);
    context.gfn1_cpu_execution_cache = std::move(cache);
  } catch (const std::bad_alloc&) {
    error = "failed to allocate the CPU GFN1 execution cache";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  }
  error.clear();
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t ensure_gfn2_cpu_execution_cache(Context& context, std::string& error) {
  if (context.gfn2_cpu_execution_cache != nullptr) {
    error.clear();
    return XTBLOOM_STATUS_SUCCESS;
  }
  try {
    std::shared_ptr<CpuWorkerPool> pool = context.cpu_worker_pool;
    if (pool == nullptr) {
      if (should_fail_allocation_for_testing()) {
        throw std::bad_alloc{};
      }
      pool = std::make_shared<CpuWorkerPool>(resolve_cpu_threads(context.cpu_threads));
#if defined(XTBLOOM_CPU_WORKER_TEARDOWN_TESTING)
      pool->set_force_background_claim_for_testing(true);
#endif
    }
    if (should_fail_allocation_for_testing()) {
      throw std::bad_alloc{};
    }
    auto cache =
        std::make_shared<Gfn2CpuExecutionCache>(pool, context.cpu_isa, context.cpu_precision);
    if (context.cpu_external_energy_trampoline != nullptr) {
      cache->set_external_energy_callback(context.cpu_external_energy_trampoline,
                                          context.cpu_external_energy_trampoline_opaque);
    }
    context.cpu_worker_pool = std::move(pool);
    context.gfn2_cpu_execution_cache = std::move(cache);
  } catch (const std::bad_alloc&) {
    error = "failed to allocate the CPU GFN2 execution cache";
    return XTBLOOM_STATUS_ALLOCATION_FAILED;
  }
  error.clear();
  return XTBLOOM_STATUS_SUCCESS;
}

xtbloom_status_t set_external_energy_callback(Context& context,
                                              gfn2::ExternalEnergyCallback callback, void* opaque,
                                              std::string& error) {
  /* The callback remains the compatibility route for CPU and host-staged
   * evaluation. A separately installed native device model takes precedence
   * on CUDA contexts and bypasses this callback inside the SCC graph. */
  const xtbloom_status_t status = ensure_gfn2_cpu_execution_cache(context, error);
  if (status != XTBLOOM_STATUS_SUCCESS) {
    return status;
  }
  context.cpu_external_energy_trampoline = callback;
  context.cpu_external_energy_trampoline_opaque = opaque;
  context.gfn2_cpu_execution_cache->set_external_energy_callback(callback, opaque);
  error.clear();
  return XTBLOOM_STATUS_SUCCESS;
}

}  // namespace xtbloom::detail
