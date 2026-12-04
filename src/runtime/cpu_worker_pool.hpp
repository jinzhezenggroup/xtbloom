#ifndef XTBLOOM_RUNTIME_CPU_WORKER_POOL_HPP
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#define XTBLOOM_RUNTIME_CPU_WORKER_POOL_HPP

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(_WIN32)
#include <malloc.h>
#endif

#include "model/gfn2/eigensolver.hpp"

namespace xtbloom::detail {

inline constexpr std::size_t kCpuHostAlignment = 64u;
inline constexpr std::size_t kMaximumAutomaticCpuThreads = 64u;

/* ``std::aligned_alloc`` is not provided by MSVC; wrap the platform primitive
 * so CpuAlignedBuffer can allocate and free without per-platform guards. */
inline void* cpu_host_aligned_allocate(std::size_t alignment, std::size_t size) noexcept {
#if defined(_WIN32)
  return _aligned_malloc(size, alignment);
#else
  return std::aligned_alloc(alignment, size);
#endif
}

inline void cpu_host_aligned_free(void* pointer) noexcept {
#if defined(_WIN32)
  _aligned_free(pointer);
#else
  std::free(pointer);
#endif
}

inline std::size_t process_cpu_count() noexcept {
#if defined(__linux__)
  cpu_set_t affinity;
  CPU_ZERO(&affinity);
  if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0) {
    std::size_t count = 0u;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &affinity)) {
        ++count;
      }
    }
    if (count != 0u) {
      return count;
    }
  }
#endif
  const unsigned int hardware = std::thread::hardware_concurrency();
  return hardware == 0u ? 1u : static_cast<std::size_t>(hardware);
}

inline std::size_t resolve_cpu_threads(std::int32_t requested) noexcept {
  const std::size_t available = process_cpu_count();
  if (requested == 0) {
    return std::max<std::size_t>(1u, std::min<std::size_t>(available, kMaximumAutomaticCpuThreads));
  }
  /* A context thread count is a parallelism ceiling, not permission to
   * oversubscribe the process affinity mask. This also bounds hostile but
   * otherwise ABI-valid int32 values without adding a new public failure. */
  return std::max<std::size_t>(
      1u, std::min<std::size_t>(available, static_cast<std::size_t>(requested)));
}

/*
 * Context-shared fixed worker pool for independent systems or single-system
 * inner chunks in one CPU transaction.
 *
 * All CPU compute and plan operations on one xtbloom_context_t serialize on
 * Context::cpu_transaction_mutex, so GFN1 caches, GFN2 caches, and fixed
 * CPU plans share one pool without spawning O(K * T) idle OS threads.
 * Provider thread-cleanup hooks are copied by value and deduplicated so a
 * destroyed plan never leaves a dangling cleanup pointer behind.
 */
class CpuWorkerPool final {
 public:
  using Task = void (*)(void*, std::size_t) noexcept;
  using PostCleanupHook = void (*)() noexcept;

  explicit CpuWorkerPool(std::size_t concurrency)
      : concurrency_(std::max<std::size_t>(1u, concurrency)) {
    workers_.reserve(concurrency_ - 1u);
    for (std::size_t worker = 0u; worker + 1u < concurrency_; ++worker) {
      try {
        workers_.emplace_back([this] { worker_loop(); });
      } catch (const std::system_error&) {
        /* Resource limits can be lower than the affinity mask (for example,
         * a host-wide process/thread limit). Retain the workers already
         * created and continue with the smaller fixed pool instead of making
         * an otherwise valid CPU context unusable. */
        break;
      }
    }
    concurrency_ = workers_.size() + 1u;
  }

  ~CpuWorkerPool() { stop_and_join(); }

  CpuWorkerPool(const CpuWorkerPool&) = delete;
  CpuWorkerPool& operator=(const CpuWorkerPool&) = delete;

  void parallel_for(std::size_t task_count, void* context, Task task) noexcept {
    if (task_count == 0u) {
      return;
    }
    if (workers_.empty() || task_count == 1u) {
      for (std::size_t task_index = 0u; task_index < task_count; ++task_index) {
        task(context, task_index);
      }
      return;
    }

    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = task;
      task_context_ = context;
      task_count_ = task_count;
      next_task_.store(0u, std::memory_order_relaxed);
      completed_workers_ = 0u;
      ++generation_;
    }
    work_available_.notify_all();

    if (force_background_claim_) {
      /* The dedicated teardown regression must not depend on OS scheduling.
       * Wait until a persistent worker has claimed one public batch member
       * before allowing the caller thread to participate. Keeping this flag
       * runtime-configured preserves a single ODR-identical CpuWorkerPool
       * layout across library and test translation units. */
      std::unique_lock<std::mutex> lock(mutex_);
      background_claimed_.wait(lock,
                               [this] { return background_claimed_generation_ == generation_; });
    }

    drain_tasks(task, context, task_count);

    std::unique_lock<std::mutex> lock(mutex_);
    work_complete_.wait(lock, [this] { return completed_workers_ == workers_.size(); });
    task_ = nullptr;
    task_context_ = nullptr;
    task_count_ = 0u;
  }

  [[nodiscard]] std::size_t concurrency() const noexcept { return concurrency_; }
  [[nodiscard]] std::size_t worker_thread_count() const noexcept { return workers_.size(); }

  [[nodiscard]] std::size_t resident_bytes() const noexcept {
    return workers_.capacity() * sizeof(std::thread);
  }

  /* Register a value-copied provider cleanup hook. Deduplicating by cleanup
   * function keeps oneMKL/test thread teardown once-per-worker even when
   * multiple model caches and fixed plans share this context pool. */
  void register_thread_cleanup(const gfn2::CpuLinearAlgebraBackend& backend,
                               PostCleanupHook post_hook = nullptr) {
    if (!backend.has_thread_cleanup() && post_hook == nullptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (CleanupEntry& existing : cleanup_entries_) {
      if (existing.backend.same_thread_cleanup(backend)) {
        if (existing.post_hook == nullptr && post_hook != nullptr) {
          existing.post_hook = post_hook;
        }
        return;
      }
    }
    cleanup_entries_.push_back(CleanupEntry{backend, post_hook});
  }

  void set_force_background_claim_for_testing(bool enabled) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    force_background_claim_ = enabled;
  }

  [[nodiscard]] static bool is_background_worker() noexcept { return tls_background_worker(); }

 private:
  struct CleanupEntry {
    gfn2::CpuLinearAlgebraBackend backend;
    PostCleanupHook post_hook = nullptr;
  };

  static bool& tls_background_worker() noexcept {
    thread_local bool flag = false;
    return flag;
  }

  void drain_tasks(Task task, void* context, std::size_t task_count) noexcept {
    for (;;) {
      const std::size_t task_index = next_task_.fetch_add(1u, std::memory_order_relaxed);
      if (task_index >= task_count) {
        return;
      }
      task(context, task_index);
    }
  }

  void worker_loop() noexcept {
    tls_background_worker() = true;
    std::uint64_t observed_generation = 0u;
    for (;;) {
      Task task = nullptr;
      void* context = nullptr;
      std::size_t task_count = 0u;
      bool force_background_claim = false;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        work_available_.wait(lock, [this, observed_generation] {
          return stopping_ || generation_ != observed_generation;
        });
        if (stopping_) {
          std::vector<CleanupEntry> cleanups = cleanup_entries_;
          lock.unlock();
          for (const CleanupEntry& entry : cleanups) {
            entry.backend.release_thread_resources();
            if (entry.post_hook != nullptr) {
              entry.post_hook();
            }
          }
          return;
        }
        observed_generation = generation_;
        task = task_;
        context = task_context_;
        task_count = task_count_;
        force_background_claim = force_background_claim_;
      }

      if (force_background_claim) {
        const std::size_t claimed_task = next_task_.fetch_add(1u, std::memory_order_relaxed);
        if (claimed_task < task_count) {
          {
            std::lock_guard<std::mutex> lock(mutex_);
            background_claimed_generation_ = observed_generation;
          }
          background_claimed_.notify_one();
          task(context, claimed_task);
        }
      }
      drain_tasks(task, context, task_count);

      {
        std::lock_guard<std::mutex> lock(mutex_);
        ++completed_workers_;
      }
      work_complete_.notify_one();
    }
  }

  void stop_and_join() noexcept {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    work_available_.notify_all();
    for (std::thread& worker : workers_) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

  std::size_t concurrency_ = 1u;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable work_available_;
  std::condition_variable work_complete_;
  std::condition_variable background_claimed_;
  std::atomic<std::size_t> next_task_{0u};
  Task task_ = nullptr;
  void* task_context_ = nullptr;
  std::size_t task_count_ = 0u;
  std::size_t completed_workers_ = 0u;
  std::uint64_t generation_ = 0u;
  std::uint64_t background_claimed_generation_ = 0u;
  bool force_background_claim_ = false;
  bool stopping_ = false;
  std::vector<CleanupEntry> cleanup_entries_;
};

class CpuAlignedBuffer {
 public:
  CpuAlignedBuffer() noexcept = default;
  ~CpuAlignedBuffer() { reset(); }

  CpuAlignedBuffer(const CpuAlignedBuffer&) = delete;
  CpuAlignedBuffer& operator=(const CpuAlignedBuffer&) = delete;

  CpuAlignedBuffer(CpuAlignedBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0u)) {}

  CpuAlignedBuffer& operator=(CpuAlignedBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0u);
    }
    return *this;
  }

  [[nodiscard]] bool allocate(std::size_t requested) noexcept {
    reset();
    if (requested > std::numeric_limits<std::size_t>::max() - (kCpuHostAlignment - 1u)) {
      return false;
    }
    const std::size_t useful = std::max<std::size_t>(requested, 1u);
    size_ = (useful + kCpuHostAlignment - 1u) & ~(kCpuHostAlignment - 1u);
    data_ = cpu_host_aligned_allocate(kCpuHostAlignment, size_);
    if (data_ == nullptr) {
      size_ = 0u;
      return false;
    }
    std::memset(data_, 0, size_);
    return true;
  }

  void reset() noexcept {
    cpu_host_aligned_free(data_);
    data_ = nullptr;
    size_ = 0u;
  }

  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] const void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  void* data_ = nullptr;
  std::size_t size_ = 0u;
};

}  // namespace xtbloom::detail

#endif  // XTBLOOM_RUNTIME_CPU_WORKER_POOL_HPP
