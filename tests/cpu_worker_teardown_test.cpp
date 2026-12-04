#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#endif

#if defined(__SANITIZE_ADDRESS__)
#define XTBLOOM_TEST_ADDRESS_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define XTBLOOM_TEST_ADDRESS_SANITIZED 1
#endif
#endif

#include "runtime/backend.hpp"
#include "runtime/cpu_worker_pool.hpp"
#include "runtime/gfn2_cpu_execution.hpp"
#include "xtbloom/xtbloom.h"

#define CHECK(condition)                                                     \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::cerr << "CHECK failed at line " << __LINE__ << ": " << #condition \
                << "; last error: " << xtbloom_get_last_error() << '\n';     \
      return __LINE__;                                                       \
    }                                                                        \
  } while (false)

namespace {

#if defined(__linux__)
pthread_key_t g_host_tss_key{};
int g_host_tss_sentinel = 0;
std::atomic<std::size_t> g_worker_tss_pre_checks{0u};
std::atomic<std::size_t> g_worker_tss_post_checks{0u};
std::atomic<std::size_t> g_worker_tss_failures{0u};

void check_worker_host_tss(bool after_scc_iteration) noexcept {
  if (!after_scc_iteration) {
    g_worker_tss_pre_checks.fetch_add(1u, std::memory_order_relaxed);
    /* Install once per worker so later pre-checks cannot hide corruption left
     * by an earlier eigensolver call on the same persistent thread. */
    static thread_local bool sentinel_installed = false;
    bool failed = false;
    if (!sentinel_installed) {
      failed = pthread_setspecific(g_host_tss_key, &g_host_tss_sentinel) != 0;
      sentinel_installed = !failed;
    }
    if (failed || pthread_getspecific(g_host_tss_key) != &g_host_tss_sentinel) {
      g_worker_tss_failures.fetch_add(1u, std::memory_order_relaxed);
    }
    return;
  }

  g_worker_tss_post_checks.fetch_add(1u, std::memory_order_relaxed);
  if (pthread_getspecific(g_host_tss_key) != &g_host_tss_sentinel) {
    g_worker_tss_failures.fetch_add(1u, std::memory_order_relaxed);
  }
}
#endif

template <typename T>
xtbloom_const_buffer_t input_buffer(const std::vector<T>& values) {
  return {values.empty() ? nullptr : values.data(), values.size() * sizeof(T), XTBLOOM_MEMORY_HOST,
          0};
}

template <typename T>
xtbloom_buffer_t output_buffer(std::vector<T>& values) {
  return {values.empty() ? nullptr : values.data(), values.size() * sizeof(T), XTBLOOM_MEMORY_HOST,
          0};
}

struct ContextDeleter {
  void operator()(xtbloom_context_t* context) const noexcept { xtbloom_context_destroy(context); }
};
using ContextHandle = std::unique_ptr<xtbloom_context_t, ContextDeleter>;

ContextHandle make_cpu_context(std::int32_t cpu_threads) {
  xtbloom_context_options_t options{};
  if (xtbloom_context_options_init(&options, sizeof(options)) != XTBLOOM_STATUS_SUCCESS) {
    return {};
  }
  options.backend = XTBLOOM_BACKEND_CPU;
  options.cpu_threads = cpu_threads;
  xtbloom_context_t* raw_context = nullptr;
  if (xtbloom_context_create(&options, &raw_context) != XTBLOOM_STATUS_SUCCESS) {
    return {};
  }
  return ContextHandle(raw_context);
}

int test_context_model_caches_are_lazy_and_independent() {
  xtbloom_context_options_t options{};
  CHECK(xtbloom_context_options_init(&options, sizeof(options)) == XTBLOOM_STATUS_SUCCESS);
  options.backend = XTBLOOM_BACKEND_CPU;
  options.cpu_threads = 4;

  xtbloom::detail::Context* gfn2_context = nullptr;
  std::string error;
  CHECK(xtbloom::detail::create_context(options, gfn2_context, error) == XTBLOOM_STATUS_SUCCESS);
  CHECK(gfn2_context != nullptr);
  CHECK(gfn2_context->gfn1_cpu_execution_cache == nullptr);
  CHECK(gfn2_context->gfn2_cpu_execution_cache == nullptr);
  CHECK(xtbloom::detail::ensure_gfn2_cpu_execution_cache(*gfn2_context, error) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(gfn2_context->gfn2_cpu_execution_cache != nullptr);
  CHECK(gfn2_context->gfn1_cpu_execution_cache == nullptr);
  CHECK(gfn2_context->cpu_worker_pool != nullptr);
  const auto* shared_pool = gfn2_context->cpu_worker_pool.get();
  CHECK(xtbloom::detail::ensure_gfn1_cpu_execution_cache(*gfn2_context, error) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(gfn2_context->gfn1_cpu_execution_cache != nullptr);
  CHECK(gfn2_context->cpu_worker_pool.get() == shared_pool);
  delete gfn2_context;

  xtbloom::detail::Context* gfn1_context = nullptr;
  CHECK(xtbloom::detail::create_context(options, gfn1_context, error) == XTBLOOM_STATUS_SUCCESS);
  CHECK(gfn1_context != nullptr);
  CHECK(gfn1_context->gfn1_cpu_execution_cache == nullptr);
  CHECK(gfn1_context->gfn2_cpu_execution_cache == nullptr);
  CHECK(xtbloom::detail::ensure_gfn1_cpu_execution_cache(*gfn1_context, error) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(gfn1_context->gfn1_cpu_execution_cache != nullptr);
  CHECK(gfn1_context->gfn2_cpu_execution_cache == nullptr);
  delete gfn1_context;
  return 0;
}

struct TwoSystemBatch {
  std::vector<std::int64_t> atom_offsets{0, 2, 4};
  std::vector<std::int32_t> atomic_numbers{1, 1, 1, 1};
  std::vector<double> positions{-0.70, 0.0, 0.0, 0.70, 0.0, 0.0, -0.72, 0.1, 0.0, 0.72, 0.1, 0.0};
  std::vector<double> charges{0.0, 0.0};
  std::vector<std::int32_t> unpaired{0, 0};
  std::vector<double> energies{-1.0, -1.0};
  std::vector<std::int32_t> iterations{-1, -1};
  std::vector<std::uint8_t> converged{0u, 0u};
  std::vector<std::int32_t> statuses{-1, -1};
  xtbloom_batch_t batch{};
  xtbloom_compute_options_t options{};
  xtbloom_batch_result_t result{};

  TwoSystemBatch() {
    xtbloom_batch_init(&batch, sizeof(batch));
    xtbloom_compute_options_init(&options, sizeof(options));
    xtbloom_batch_result_init(&result, sizeof(result));
    batch.batch_size = 2;
    batch.total_atoms = 4;
    batch.atom_offsets = input_buffer(atom_offsets);
    batch.atomic_numbers = input_buffer(atomic_numbers);
    batch.positions = input_buffer(positions);
    batch.molecular_charges = input_buffer(charges);
    batch.unpaired_electrons = input_buffer(unpaired);
    options.flags = XTBLOOM_COMPUTE_ENERGY;
    result.energies = output_buffer(energies);
    result.scc_iterations = output_buffer(iterations);
    result.scc_converged = output_buffer(converged);
    result.per_system_status = output_buffer(statuses);
  }
};

int run_context(std::int32_t cpu_threads, bool expect_background_worker) {
  xtbloom::detail::reset_gfn2_cpu_worker_teardown_test_counters();
#if defined(__linux__)
  g_worker_tss_pre_checks.store(0u, std::memory_order_relaxed);
  g_worker_tss_post_checks.store(0u, std::memory_order_relaxed);
  g_worker_tss_failures.store(0u, std::memory_order_relaxed);
#endif
  TwoSystemBatch request;
  ContextHandle context = make_cpu_context(cpu_threads);
  CHECK(context != nullptr);
  CHECK(xtbloom_compute(context.get(), &request.batch, &request.options, &request.result) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(request.converged == std::vector<std::uint8_t>({1u, 1u}));
  CHECK(request.statuses ==
        std::vector<std::int32_t>({XTBLOOM_STATUS_SUCCESS, XTBLOOM_STATUS_SUCCESS}));

  const bool provider_needs_cleanup =
      xtbloom::detail::gfn2_cpu_test_provider_requires_thread_cleanup();
  const std::size_t background_runs = xtbloom::detail::gfn2_cpu_test_background_eigensolver_runs();
  if (expect_background_worker) {
    /* The testing worker pool hands one system to a persistent worker before
     * the caller may drain work, so this is a deterministic production-path
     * assertion rather than a scheduler-dependent observation. */
    CHECK(background_runs >= 1u);
#if defined(__linux__)
    const std::size_t worker_tss_pre_checks =
        g_worker_tss_pre_checks.load(std::memory_order_relaxed);
    CHECK(worker_tss_pre_checks >= background_runs);
    CHECK(g_worker_tss_post_checks.load(std::memory_order_relaxed) == worker_tss_pre_checks);
    CHECK(g_worker_tss_failures.load(std::memory_order_relaxed) == 0u);
#endif
  } else {
    CHECK(background_runs == 0u);
#if defined(__linux__)
    CHECK(g_worker_tss_pre_checks.load(std::memory_order_relaxed) == 0u);
    CHECK(g_worker_tss_post_checks.load(std::memory_order_relaxed) == 0u);
#endif
  }

  context.reset();
  const std::size_t cleanup_calls = xtbloom::detail::gfn2_cpu_test_background_thread_cleanups();
  CHECK(cleanup_calls == (provider_needs_cleanup && expect_background_worker ? 1u : 0u));
  return 0;
}

int test_context_shares_one_worker_pool_across_models_and_plans() {
  xtbloom::detail::reset_gfn2_cpu_worker_teardown_test_counters();
  ContextHandle context = make_cpu_context(4);
  CHECK(context != nullptr);

  TwoSystemBatch gfn2_batch;
  CHECK(xtbloom_compute(context.get(), &gfn2_batch.batch, &gfn2_batch.options,
                        &gfn2_batch.result) == XTBLOOM_STATUS_SUCCESS);
  TwoSystemBatch gfn1_batch;
  gfn1_batch.options.model = XTBLOOM_MODEL_GFN1_XTB;
  CHECK(xtbloom_compute(context.get(), &gfn1_batch.batch, &gfn1_batch.options,
                        &gfn1_batch.result) == XTBLOOM_STATUS_SUCCESS);

  std::vector<xtbloom_plan_t*> plans;
  for (int index = 0; index < 6; ++index) {
    TwoSystemBatch plan_batch;
    plan_batch.options.model = (index % 2 == 0) ? XTBLOOM_MODEL_GFN2_XTB : XTBLOOM_MODEL_GFN1_XTB;
    xtbloom_plan_t* plan = nullptr;
    CHECK(xtbloom_plan_create(context.get(), &plan_batch.batch, &plan_batch.options, &plan) ==
          XTBLOOM_STATUS_SUCCESS);
    CHECK(plan != nullptr);
    plans.push_back(plan);
    CHECK(xtbloom_plan_compute(plan, &plan_batch.batch, &plan_batch.options, &plan_batch.result) ==
          XTBLOOM_STATUS_SUCCESS);
  }
  for (xtbloom_plan_t* plan : plans) {
    xtbloom_plan_destroy(plan);
  }

  const bool provider_needs_cleanup =
      xtbloom::detail::gfn2_cpu_test_provider_requires_thread_cleanup();
  const std::size_t expected_workers = xtbloom::detail::resolve_cpu_threads(4) - 1u;
  context.reset();
  const std::size_t cleanup_calls = xtbloom::detail::gfn2_cpu_test_background_thread_cleanups();
  /* With one shared context pool, teardown cleans up at most N-1 worker threads
   * once instead of multiplying cleanups and OS threads across 8 caches/plans. */
  if (provider_needs_cleanup) {
    CHECK(cleanup_calls <= expected_workers);
  } else {
    CHECK(cleanup_calls == 0u);
  }
  return 0;
}

}  // namespace

int main() {
#if defined(__linux__)
  /* glibc bug nptl/24776: a second pthread implementation loaded with
   * dlmopen can allocate the same key number as the host while both namespaces
   * write the same THREAD_SELF specific-data slots. Reserve a host TSS key
   * before MKL initialization and prove xTBloom never overwrites it. This is a
   * native analogue of CPython's _Py_tss_tstate / gilstate keys from #381. */
  CHECK(pthread_key_create(&g_host_tss_key, nullptr) == 0);
#if !defined(XTBLOOM_TEST_ADDRESS_SANITIZED)
  CHECK(g_host_tss_key == pthread_key_t{0});
#endif
  CHECK(pthread_setspecific(g_host_tss_key, &g_host_tss_sentinel) == 0);
#endif

  /* Exercise the context-owner thread before creating any background worker.
   * This is the path that can corrupt a CPython caller even when cpu_threads=1. */
  if (const int line = run_context(1, false); line != 0) {
    return line;
  }
#if defined(__linux__)
  CHECK(pthread_getspecific(g_host_tss_key) == &g_host_tss_sentinel);
#endif

  if (const int line = test_context_model_caches_are_lazy_and_independent(); line != 0) {
    return line;
  }
  if (const int line = test_context_shares_one_worker_pool_across_models_and_plans(); line != 0) {
    return line;
  }
#if defined(__linux__)
  /* Bound each production SCC iteration containing the eigensolver on
   * persistent workers so the test observes their slots, not only the
   * context-owner thread's slot. */
  xtbloom::detail::set_gfn2_cpu_worker_tss_hook(&check_worker_host_tss);
#endif
  for (int repetition = 0; repetition < 8; ++repetition) {
    if (const int line = run_context(2, true); line != 0) {
      return line;
    }
#if defined(__linux__)
    CHECK(pthread_getspecific(g_host_tss_key) == &g_host_tss_sentinel);
#endif
  }

#if defined(__linux__)
  xtbloom::detail::set_gfn2_cpu_worker_tss_hook(nullptr);
  CHECK(pthread_key_delete(g_host_tss_key) == 0);
#endif
  return 0;
}
