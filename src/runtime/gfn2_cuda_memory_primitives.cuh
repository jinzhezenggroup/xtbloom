#ifndef XTBLOOM_RUNTIME_GFN2_CUDA_MEMORY_PRIMITIVES_CUH
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#define XTBLOOM_RUNTIME_GFN2_CUDA_MEMORY_PRIMITIVES_CUH

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "backends/cuda/gfn2_scc_iteration_initialize.cuh"
#include "backends/cuda/gfn2_scc_setup_inputs.cuh"

namespace xtbloom::detail::cuda_exec {

inline constexpr std::int32_t kDefaultMixerHistory = 8;
inline constexpr double kDefaultMixerDamping = 0.4;
inline constexpr std::uint64_t kInitialGeometryGeneration = 1u;
inline constexpr std::uint64_t kInitialStateGeneration = 1u;
inline constexpr std::size_t kArenaAlignment = 256u;
/* One committed physical superset serves every pair consumer.  D4 two-body
 * reaches 50 bohr; narrower roles re-evaluate positions with their own
 * inclusive 25/30-bohr predicates and never infer physical membership solely
 * from list presence. */
inline constexpr double kD4PairlistBuilderCutoffBohr = 50.0;

inline std::string cuda_error_message(const char* operation, cudaError_t status) {
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorName(status) << " ("
          << cudaGetErrorString(status) << ')';
  return message.str();
}

inline std::string cuda_error_message(const std::string& operation, cudaError_t status) {
  return cuda_error_message(operation.c_str(), status);
}

inline std::uintptr_t opaque_address(const void* pointer) noexcept {
  return reinterpret_cast<std::uintptr_t>(pointer);
}

template <typename T>
cuda::Gfn2SccSetupHostArray<T> setup_array(const std::vector<T>& values) noexcept {
  return {values.empty() ? nullptr : values.data(), static_cast<std::int64_t>(values.size())};
}

template <typename T>
std::size_t vector_bytes(const std::vector<T>& values) noexcept {
  return values.capacity() * sizeof(T);
}

template <typename T>
cuda::Gfn2SccIterationHostArrayView<T> initialization_array(const T* values,
                                                            std::int64_t elements) noexcept {
  return {elements == 0 ? nullptr : values, elements};
}

inline bool checked_bytes(std::int64_t elements, std::size_t element_size,
                          std::size_t& bytes) noexcept {
  if (elements < 0) {
    return false;
  }
  const auto count = static_cast<std::uint64_t>(elements);
  if (count > std::numeric_limits<std::size_t>::max() / element_size) {
    return false;
  }
  bytes = static_cast<std::size_t>(count) * element_size;
  return true;
}

inline bool checked_elements(std::int64_t elements, std::int64_t factor,
                             std::int64_t& product) noexcept {
  if (elements < 0 || factor < 0 ||
      (factor != 0 && elements > std::numeric_limits<std::int64_t>::max() / factor)) {
    return false;
  }
  product = elements * factor;
  return true;
}

inline bool checked_triangle(std::int64_t atoms, std::int64_t& pairs) noexcept {
  if (atoms < 0) {
    return false;
  }
  if (atoms <= 1) {
    pairs = 0;
    return true;
  }
  const std::int64_t lower = atoms - 1;
  if ((atoms & 1) == 0) {
    return checked_elements(atoms / 2, lower, pairs);
  }
  return checked_elements(atoms, lower / 2, pairs);
}

struct AddressRange {
  std::uintptr_t begin = 0u;
  std::uintptr_t end = 0u;
};

inline bool make_address_range(const void* pointer, std::size_t bytes,
                               AddressRange& range) noexcept {
  if (pointer == nullptr || bytes == 0u) return false;
  const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(pointer);
  if (bytes > UINTPTR_MAX - begin) return false;
  range = {begin, begin + bytes};
  return true;
}

inline bool address_ranges_overlap(const AddressRange& first, const AddressRange& second) noexcept {
  return first.begin < second.end && second.begin < first.end;
}

inline bool address_range_contains(const AddressRange& owner, const AddressRange& child) noexcept {
  return owner.begin <= child.begin && child.end <= owner.end;
}

inline std::uint64_t hash_mix(std::uint64_t value) noexcept {
  value ^= value >> 30u;
  value *= 0xbf58476d1ce4e5b9ULL;
  value ^= value >> 27u;
  value *= 0x94d049bb133111ebULL;
  return value ^ (value >> 31u);
}

inline void hash_append(std::uint64_t& hash, std::uint64_t value) noexcept {
  hash ^= hash_mix(value + 0x9e3779b97f4a7c15ULL + (hash << 6u) + (hash >> 2u));
}

inline std::uint64_t double_bits(double value) noexcept {
  std::uint64_t bits = 0u;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

template <typename T>
void hash_append_vector(std::uint64_t& hash, const std::vector<T>& values) noexcept {
  hash_append(hash, values.size());
  for (const T value : values) {
    if constexpr (std::is_same_v<T, double>) {
      hash_append(hash, double_bits(value));
    } else {
      hash_append(hash, static_cast<std::uint64_t>(value));
    }
  }
}

class DeviceArena {
 public:
  DeviceArena() = default;
  ~DeviceArena() { reset(); }
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;
  DeviceArena(DeviceArena&&) = delete;
  DeviceArena& operator=(DeviceArena&&) = delete;

  cudaError_t allocate(std::size_t bytes) noexcept {
    reset();
    bytes_ = bytes;
    return bytes == 0u ? cudaSuccess : cudaMalloc(&pointer_, bytes);
  }

  void reset() noexcept {
    if (pointer_ != nullptr) {
      (void)cudaFree(pointer_);
    }
    pointer_ = nullptr;
    bytes_ = 0u;
  }

  void* get() const noexcept { return pointer_; }
  std::size_t bytes() const noexcept { return bytes_; }

 private:
  void* pointer_ = nullptr;
  std::size_t bytes_ = 0u;
};

class PinnedArena {
 public:
  PinnedArena() = default;
  ~PinnedArena() { reset(); }
  PinnedArena(const PinnedArena&) = delete;
  PinnedArena& operator=(const PinnedArena&) = delete;
  PinnedArena(PinnedArena&&) = delete;
  PinnedArena& operator=(PinnedArena&&) = delete;

  cudaError_t allocate(std::size_t bytes, bool inject_allocation_failure = false) noexcept {
    if (bytes == 0u) {
      reset();
      return cudaSuccess;
    }

    /* Preserve the old image until a complete replacement exists. In
     * particular, a failed growth must not publish a nonzero capacity beside
     * a null pointer, because callers use capacity to decide whether the
     * retained image is reusable. */
    void* replacement = nullptr;
    const cudaError_t status =
        inject_allocation_failure ? cudaErrorMemoryAllocation : cudaMallocHost(&replacement, bytes);
    if (status != cudaSuccess) return status;

    void* const previous = pointer_;
    pointer_ = replacement;
    bytes_ = bytes;
    if (previous != nullptr) (void)cudaFreeHost(previous);
    return cudaSuccess;
  }

  void reset() noexcept {
    if (pointer_ != nullptr) {
      (void)cudaFreeHost(pointer_);
    }
    pointer_ = nullptr;
    bytes_ = 0u;
  }

  void* get() const noexcept { return pointer_; }
  std::size_t bytes() const noexcept { return bytes_; }

  /* Relinquish an image that cannot be proved idle. CUDA may still reference
   * it, so the caller deliberately leaves it allocated instead of risking a
   * use-after-free in a noexcept teardown path. */
  void* release_without_free() noexcept {
    void* const released = pointer_;
    pointer_ = nullptr;
    bytes_ = 0u;
    return released;
  }

 private:
  void* pointer_ = nullptr;
  std::size_t bytes_ = 0u;
};

class CudaEvent {
 public:
  CudaEvent() = default;
  ~CudaEvent() { reset(); }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
  CudaEvent(CudaEvent&&) = delete;
  CudaEvent& operator=(CudaEvent&&) = delete;

  cudaError_t create(unsigned int flags) noexcept {
    reset();
    return cudaEventCreateWithFlags(&event_, flags);
  }

  void reset() noexcept {
    if (event_ != nullptr) {
      (void)cudaEventDestroy(event_);
    }
    event_ = nullptr;
  }

  cudaEvent_t get() const noexcept { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
};

class CudaStream {
 public:
  CudaStream() = default;
  ~CudaStream() { reset(); }
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;
  CudaStream(CudaStream&&) = delete;
  CudaStream& operator=(CudaStream&&) = delete;

  cudaError_t create(unsigned int flags) noexcept {
    reset();
    return cudaStreamCreateWithFlags(&stream_, flags);
  }

  void reset() noexcept {
    if (stream_ != nullptr) {
      (void)cudaStreamDestroy(stream_);
    }
    stream_ = nullptr;
  }

  cudaStream_t get() const noexcept { return stream_; }
  bool valid() const noexcept { return stream_ != nullptr; }

 private:
  cudaStream_t stream_ = nullptr;
};

inline bool align_up(std::size_t value, std::size_t alignment, std::size_t& aligned) noexcept {
  if (alignment == 0u || (alignment & (alignment - 1u)) != 0u) {
    return false;
  }
  const std::size_t mask = alignment - 1u;
  if (value > std::numeric_limits<std::size_t>::max() - mask) {
    return false;
  }
  aligned = (value + mask) & ~mask;
  return true;
}

class ArenaLayout {
 public:
  template <typename T, typename Count>
  std::size_t append(Count elements) {
    static_assert(std::is_integral_v<Count>, "arena element counts must be integral");
    if constexpr (std::is_signed_v<Count>) {
      if (elements < 0) {
        valid_ = false;
        return 0u;
      }
    }
    using UnsignedCount = std::make_unsigned_t<Count>;
    const auto count = static_cast<UnsignedCount>(elements);
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      valid_ = false;
      return 0u;
    }
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(T);
    const std::size_t alignment = std::max<std::size_t>(alignof(T), 8u);
    std::size_t offset = 0u;
    if (!align_up(bytes_, alignment, offset)) {
      valid_ = false;
      return 0u;
    }
    if (offset > std::numeric_limits<std::size_t>::max() - bytes) {
      valid_ = false;
      return 0u;
    }
    bytes_ = offset + bytes;
    return offset;
  }

  bool valid() const noexcept {
    std::size_t ignored = 0u;
    return valid_ && align_up(bytes_, kArenaAlignment, ignored);
  }
  std::size_t bytes() const noexcept {
    std::size_t aligned = 0u;
    return valid_ && align_up(bytes_, kArenaAlignment, aligned) ? aligned : 0u;
  }

 private:
  std::size_t bytes_ = 0u;
  bool valid_ = true;
};

struct InteractionStagingLayout {
  std::size_t descriptor_offset = 0u;
  std::size_t payload_offset = 0u;
  std::size_t descriptor_snapshot_offset = 0u;
  std::size_t descriptor_capacity_bytes = 0u;
  std::size_t payload_capacity_bytes = 0u;
  std::size_t arena_bytes = 0u;
  bool valid = false;
};

inline InteractionStagingLayout make_interaction_staging_layout(
    std::size_t descriptor_capacity_bytes, std::size_t payload_capacity_bytes) noexcept {
  ArenaLayout layout;
  InteractionStagingLayout result{};
  constexpr std::size_t kPayloadAlignmentSlack = alignof(double) - 1u;
  if (payload_capacity_bytes >
      std::numeric_limits<std::size_t>::max() - 2u * kPayloadAlignmentSlack) {
    return result;
  }
  result.descriptor_offset = layout.append<std::byte>(descriptor_capacity_bytes);
  result.payload_offset =
      layout.append<std::byte>(payload_capacity_bytes + 2u * kPayloadAlignmentSlack);
  result.descriptor_snapshot_offset = layout.append<std::byte>(descriptor_capacity_bytes);
  result.descriptor_capacity_bytes = descriptor_capacity_bytes;
  result.payload_capacity_bytes = payload_capacity_bytes;
  result.arena_bytes = layout.bytes();
  result.valid = layout.valid();
  return result;
}

template <typename T>
T* arena_pointer(void* arena, std::size_t offset) noexcept {
  return reinterpret_cast<T*>(static_cast<std::byte*>(arena) + offset);
}

template <typename T>
T* arena_pointer_if(void* arena, std::size_t offset, std::int64_t elements) noexcept {
  return elements == 0 ? nullptr : arena_pointer<T>(arena, offset);
}

}  // namespace xtbloom::detail::cuda_exec

#endif  // XTBLOOM_RUNTIME_GFN2_CUDA_MEMORY_PRIMITIVES_CUH
