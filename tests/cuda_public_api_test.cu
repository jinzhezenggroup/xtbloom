#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "tests/support/gfn2_scc_test_case.hpp"
#include "xtbloom/xtbloom.h"

/* Some minimal CUDA toolkit packages omit cuda_profiler_api.h while retaining
 * the stable cudart entry points. Keep this non-default profiling test usable
 * with those packages without changing the production library surface. */
extern "C" cudaError_t CUDARTAPI cudaProfilerStart(void);
extern "C" cudaError_t CUDARTAPI cudaProfilerStop(void);

/* End-to-end contract test for the public single-flight CUDA transaction. */
namespace {

using xtbloom::test::gfn2::HostSccCase;
using xtbloom::test::gfn2::HostSccCaseOptions;
using xtbloom::test::gfn2::SmallSystemKind;

constexpr std::uint32_t kRequestedProperties =
    XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_FORCES | XTBLOOM_COMPUTE_ATOMIC_CHARGES;
constexpr std::uint32_t kResultFlagsCanary = UINT32_C(0xa55a39c6);
constexpr double kEnergyAbsoluteTolerance = 3.0e-8;
constexpr double kEnergyRelativeTolerance = 3.0e-8;
constexpr double kChargeAbsoluteTolerance = 1.0e-7;
constexpr double kChargeRelativeTolerance = 1.0e-7;
constexpr double kForceAbsoluteTolerance = 3.0e-7;
constexpr double kForceRelativeTolerance = 3.0e-7;
/* A blocked-stream enqueue should return promptly, but Compute Sanitizer can
 * make otherwise cheap host admission substantially slower. Keep one generous
 * watchdog that still releases the gate before joining a regressed submitter. */
constexpr auto kBlockedEnqueueWatchdog = std::chrono::seconds(30);

const char* g_scenario = "uninitialized";

#define CHECK(condition)                                                                        \
  do {                                                                                          \
    if (!(condition)) {                                                                         \
      std::fprintf(stderr, "public CUDA API check failed in %s at %s:%d: %s; %s\n", g_scenario, \
                   __FILE__, __LINE__, #condition, xtbloom_get_last_error());                   \
      return __LINE__;                                                                          \
    }                                                                                           \
  } while (false)

#define CUDA_CHECK(expression)                                                                 \
  do {                                                                                         \
    const cudaError_t cuda_status_ = (expression);                                             \
    if (cuda_status_ != cudaSuccess) {                                                         \
      std::fprintf(stderr, "public CUDA API runtime failure in %s at %s:%d: %s\n", g_scenario, \
                   __FILE__, __LINE__, cudaGetErrorString(cuda_status_));                      \
      return __LINE__;                                                                         \
    }                                                                                          \
  } while (false)

struct ContextDeleter {
  void operator()(xtbloom_context_t* context) const noexcept { xtbloom_context_destroy(context); }
};

using ContextHandle = std::unique_ptr<xtbloom_context_t, ContextDeleter>;

class StreamOwner {
 public:
  StreamOwner() noexcept = default;
  ~StreamOwner() {
    if (stream_ != nullptr) (void)cudaStreamDestroy(stream_);
  }
  StreamOwner(const StreamOwner&) = delete;
  StreamOwner& operator=(const StreamOwner&) = delete;

  cudaError_t create() noexcept {
    if (stream_ != nullptr) return cudaErrorInvalidResourceHandle;
    return cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
  }

  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

class EventOwner {
 public:
  EventOwner() noexcept = default;
  ~EventOwner() {
    if (event_ != nullptr) (void)cudaEventDestroy(event_);
  }
  EventOwner(const EventOwner&) = delete;
  EventOwner& operator=(const EventOwner&) = delete;

  cudaError_t create() noexcept {
    return event_ == nullptr ? cudaEventCreateWithFlags(&event_, cudaEventDisableTiming)
                             : cudaErrorInvalidResourceHandle;
  }
  [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
};

void CUDART_CB hold_stream_until_released(void* user_data) {
  auto* const released = static_cast<std::atomic<bool>*>(user_data);
  while (!released->load(std::memory_order_acquire)) std::this_thread::yield();
}

class BlockingStreamGate {
 public:
  ~BlockingStreamGate() { release(); }
  BlockingStreamGate(const BlockingStreamGate&) = delete;
  BlockingStreamGate& operator=(const BlockingStreamGate&) = delete;
  BlockingStreamGate() = default;

  cudaError_t arm(cudaStream_t blocked_stream) {
    cudaError_t status = gate_stream_.create();
    if (status != cudaSuccess) return status;
    status = gate_event_.create();
    if (status != cudaSuccess) return status;
    status = cudaLaunchHostFunc(gate_stream_.get(), hold_stream_until_released, &released_);
    if (status != cudaSuccess) return status;
    status = cudaEventRecord(gate_event_.get(), gate_stream_.get());
    return status == cudaSuccess ? cudaStreamWaitEvent(blocked_stream, gate_event_.get(), 0u)
                                 : status;
  }

  void release() noexcept { released_.store(true, std::memory_order_release); }

 private:
  std::atomic<bool> released_{false};
  StreamOwner gate_stream_;
  EventOwner gate_event_;
};

/* Restore the test thread even when a CHECK returns early. The public API has
 * its own current-device preservation contract, verified separately below. */
class CurrentDeviceRestore {
 public:
  CurrentDeviceRestore() noexcept { valid_ = cudaGetDevice(&device_) == cudaSuccess; }
  ~CurrentDeviceRestore() {
    if (valid_) (void)cudaSetDevice(device_);
  }
  CurrentDeviceRestore(const CurrentDeviceRestore&) = delete;
  CurrentDeviceRestore& operator=(const CurrentDeviceRestore&) = delete;

 private:
  int device_ = 0;
  bool valid_ = false;
};

template <typename T>
xtbloom_const_buffer_t host_input(const std::vector<T>& values) noexcept {
  return {values.empty() ? nullptr : values.data(), values.size() * sizeof(T), XTBLOOM_MEMORY_HOST,
          0u};
}

struct PublicBatch {
  std::vector<std::int64_t> atom_offsets;
  std::vector<std::int32_t> atomic_numbers;
  std::vector<double> positions;
  std::vector<double> molecular_charges;
  std::vector<std::int32_t> unpaired_electrons;
  std::vector<std::int32_t> spin_channels;
  std::vector<std::int64_t> point_charge_offsets;
  std::vector<double> point_charge_positions;
  std::vector<double> point_charge_values;
  std::vector<double> point_charge_gammas;
  std::vector<double> atomic_potential_shifts;
  std::vector<std::int64_t> charge_response_offsets;
  std::vector<double> charge_response_matrix;
  std::vector<xtbloom_interaction_t> interactions;
  std::vector<std::uint8_t> interaction_payload;
  std::vector<double> cell_matrices;
  std::vector<std::int32_t> periodic_axes;
  xtbloom_batch_t descriptor{};

  void bind() noexcept {
    (void)xtbloom_batch_init(&descriptor, sizeof(descriptor));
    descriptor.batch_size = static_cast<std::int64_t>(molecular_charges.size());
    descriptor.total_atoms = static_cast<std::int64_t>(atomic_numbers.size());
    descriptor.total_point_charges = static_cast<std::int64_t>(point_charge_values.size());
    descriptor.total_charge_response_elements =
        static_cast<std::int64_t>(charge_response_matrix.size());
    descriptor.atom_offsets = host_input(atom_offsets);
    descriptor.atomic_numbers = host_input(atomic_numbers);
    descriptor.positions = host_input(positions);
    descriptor.molecular_charges = host_input(molecular_charges);
    descriptor.unpaired_electrons = host_input(unpaired_electrons);
    if (!spin_channels.empty()) descriptor.spin_channels = host_input(spin_channels);
    if (!point_charge_values.empty()) {
      descriptor.point_charge_offsets = host_input(point_charge_offsets);
      descriptor.point_charge_positions = host_input(point_charge_positions);
      descriptor.point_charge_values = host_input(point_charge_values);
      descriptor.point_charge_gammas = host_input(point_charge_gammas);
    }
    if (!atomic_potential_shifts.empty()) {
      descriptor.atomic_potential_shifts = host_input(atomic_potential_shifts);
    }
    if (!charge_response_matrix.empty()) {
      descriptor.charge_response_offsets = host_input(charge_response_offsets);
      descriptor.charge_response_matrix = host_input(charge_response_matrix);
    }
    if (!interactions.empty()) {
      descriptor.total_interactions = static_cast<std::int64_t>(interactions.size());
      descriptor.interaction_descriptors = host_input(interactions);
      descriptor.interaction_payload = host_input(interaction_payload);
    }
    if (!cell_matrices.empty() || !periodic_axes.empty()) {
      descriptor.cell_matrices = host_input(cell_matrices);
      descriptor.periodic_axes = host_input(periodic_axes);
    }
  }

  /* Materialize one released ABI-v3 block per attached system. Keeping the
   * descriptor offsets explicit lets the CUDA placement tests move descriptor
   * and payload storage independently without assuming compact device input. */
  void set_electric_fields(const std::vector<std::array<double, 3>>& fields) {
    interactions.clear();
    interaction_payload.clear();
    interactions.reserve(fields.size());
    interaction_payload.reserve(32u * fields.size());
    for (std::size_t system = 0u; system < fields.size(); ++system) {
      const std::size_t offset = interaction_payload.size();
      interaction_payload.resize(offset + 32u, 0u);
      const std::int32_t version = 1;
      std::memcpy(interaction_payload.data() + offset, &version, sizeof(version));
      std::memcpy(interaction_payload.data() + offset + 8u, fields[system].data(),
                  sizeof(fields[system]));
      xtbloom_interaction_t interaction{};
      interaction.type = XTBLOOM_INTERACTION_ELECTRIC_FIELD;
      interaction.system_index = static_cast<std::int64_t>(system);
      interaction.payload_offset = offset;
      interaction.payload_size = 32u;
      interactions.push_back(interaction);
    }
    bind();
  }

  static PublicBatch from_fixture(const HostSccCase& fixture) {
    PublicBatch batch;
    batch.atom_offsets = fixture.atom_offsets();
    batch.atomic_numbers = fixture.atomic_numbers();
    batch.positions = fixture.positions();
    batch.molecular_charges = fixture.molecular_charges();
    batch.unpaired_electrons = fixture.unpaired_electrons();
    batch.spin_channels = fixture.spin_channels();
    if (batch.spin_channels.empty()) {
      /* Some restricted fixtures intentionally exercise the ABI-v1 NULL
       * default. PublicBatch materializes that default so direct-device tests
       * can bind and mutate the ABI-v2 topology leaf explicitly. */
      batch.spin_channels.assign(batch.molecular_charges.size(), 1);
    }
    batch.point_charge_offsets = fixture.point_charge_offsets();
    batch.point_charge_positions = fixture.point_charge_positions();
    batch.point_charge_values = fixture.point_charge_charges();
    batch.point_charge_gammas = fixture.point_charge_hardnesses();
    batch.atomic_potential_shifts = fixture.periodic_shifts();
    batch.charge_response_matrix = fixture.periodic_response_matrices();
    if (!batch.charge_response_matrix.empty()) {
      batch.charge_response_offsets.reserve(batch.atom_offsets.size());
      batch.charge_response_offsets.push_back(0);
      for (std::size_t system = 0; system + 1u < batch.atom_offsets.size(); ++system) {
        const std::int64_t atoms = batch.atom_offsets[system + 1u] - batch.atom_offsets[system];
        batch.charge_response_offsets.push_back(batch.charge_response_offsets.back() +
                                                atoms * atoms);
      }
    }
    batch.bind();
    return batch;
  }

  /* Preserve topology while producing distinguishable requests for concurrency tests. */
  void perturb(double scale) noexcept {
    for (std::size_t system = 0; system + 1u < atom_offsets.size(); ++system) {
      const std::int64_t begin = atom_offsets[system];
      const std::int64_t end = atom_offsets[system + 1u];
      positions[3u * static_cast<std::size_t>(begin)] -= scale;
      if (end - begin > 1) {
        positions[3u * static_cast<std::size_t>(end - 1)] += 0.75 * scale;
      } else {
        positions[3u * static_cast<std::size_t>(begin) + 1u] += 0.5 * scale;
      }
    }
    for (std::size_t point = 0; point < point_charge_values.size(); ++point) {
      point_charge_positions[3u * point] += (point % 2u == 0u ? 0.4 : -0.3) * scale;
      point_charge_values[point] += (point % 2u == 0u ? 0.2 : -0.15) * scale;
      point_charge_gammas[point] += 0.1 * scale;
    }
    for (std::size_t atom = 0; atom < atomic_potential_shifts.size(); ++atom) {
      atomic_potential_shifts[atom] += (atom % 2u == 0u ? 0.25 : -0.2) * scale;
    }
    for (std::size_t system = 0; system + 1u < charge_response_offsets.size(); ++system) {
      const std::int64_t atoms = atom_offsets[system + 1u] - atom_offsets[system];
      const std::size_t base = static_cast<std::size_t>(charge_response_offsets[system]);
      for (std::int64_t atom = 0; atom < atoms; ++atom) {
        charge_response_matrix[base + static_cast<std::size_t>(atom * atoms + atom)] +=
            0.05 * scale;
      }
    }
    bind();
  }
};

xtbloom_compute_options_t make_compute_options() noexcept {
  xtbloom_compute_options_t options{};
  (void)xtbloom_compute_options_init(&options, sizeof(options));
  options.model = XTBLOOM_MODEL_GFN2_XTB;
  options.flags = kRequestedProperties;
  options.max_scc_iterations = 64;
  options.charge_tolerance = 1.0e-8;
  options.energy_tolerance = 1.0e-8;
  options.electronic_temperature = 0.0;
  return options;
}

ContextHandle make_context(xtbloom_backend_t backend, std::int32_t device_id, cudaStream_t stream,
                           xtbloom_status_t& status) {
  xtbloom_context_options_t options{};
  status = xtbloom_context_options_init(&options, sizeof(options));
  if (status != XTBLOOM_STATUS_SUCCESS) return {};
  options.backend = backend;
  options.device_id = device_id;
  options.stream = reinterpret_cast<void*>(stream);
  xtbloom_context_t* raw = nullptr;
  status = xtbloom_context_create(&options, &raw);
  return ContextHandle(raw);
}

template <typename T>
struct FieldCanaries;

template <>
struct FieldCanaries<double> {
  static constexpr double kFront = -81001.25;
  static constexpr double kPayload = 82002.5;
  static constexpr double kBack = -83003.75;
};

template <>
struct FieldCanaries<std::int32_t> {
  static constexpr std::int32_t kFront = INT32_C(0x13572468);
  static constexpr std::int32_t kPayload = INT32_C(0x24681357);
  static constexpr std::int32_t kBack = INT32_C(0x31415926);
};

template <>
struct FieldCanaries<std::uint8_t> {
  static constexpr std::uint8_t kFront = UINT8_C(0x5b);
  static constexpr std::uint8_t kPayload = UINT8_C(0xa7);
  static constexpr std::uint8_t kBack = UINT8_C(0xc3);
};

enum class Placement { kHost, kDevice };

enum class InputLayout { kHost, kDevice, kMixed, kMixedReverse };

/* Own one stable direct-device input allocation. upload() preserves the
 * address while the extent is unchanged, which lets the repeated-call test
 * distinguish fixed-topology refresh from an accidental descriptor rebuild. */
template <typename T>
class DeviceInputArray {
 public:
  DeviceInputArray() noexcept = default;
  ~DeviceInputArray() {
    if (data_ != nullptr) (void)cudaFree(data_);
  }
  DeviceInputArray(const DeviceInputArray&) = delete;
  DeviceInputArray& operator=(const DeviceInputArray&) = delete;

  cudaError_t upload(const std::vector<T>& values) noexcept {
    if (values.size() != count_) {
      if (data_ != nullptr) {
        const cudaError_t free_status = cudaFree(data_);
        if (free_status != cudaSuccess) return free_status;
        data_ = nullptr;
      }
      count_ = values.size();
      if (count_ != 0u) {
        const cudaError_t allocation_status =
            cudaMalloc(reinterpret_cast<void**>(&data_), count_ * sizeof(T));
        if (allocation_status != cudaSuccess) return allocation_status;
      }
    }
    return count_ == 0u
               ? cudaSuccess
               : cudaMemcpy(data_, values.data(), count_ * sizeof(T), cudaMemcpyHostToDevice);
  }

  [[nodiscard]] xtbloom_const_buffer_t descriptor() const noexcept {
    return {data_, count_ * sizeof(T), XTBLOOM_MEMORY_CUDA_DEVICE, 0u};
  }

  [[nodiscard]] std::uintptr_t address() const noexcept {
    return reinterpret_cast<std::uintptr_t>(data_);
  }

 private:
  T* data_ = nullptr;
  std::size_t count_ = 0u;
};

/* Mirrors every public input leaf so the end-to-end matrix can exercise all
 * seven topology buffers and every numerical QM/MM buffer without managed
 * memory obscuring the ABI memory-space contract. */
class DeviceBatchInputs {
 public:
  cudaError_t upload_topology(const PublicBatch& batch) noexcept {
    cudaError_t status = atom_offsets_.upload(batch.atom_offsets);
    if (status != cudaSuccess) return status;
    status = atomic_numbers_.upload(batch.atomic_numbers);
    if (status != cudaSuccess) return status;
    status = molecular_charges_.upload(batch.molecular_charges);
    if (status != cudaSuccess) return status;
    status = unpaired_electrons_.upload(batch.unpaired_electrons);
    if (status != cudaSuccess) return status;
    status = spin_channels_.upload(batch.spin_channels);
    if (status != cudaSuccess) return status;
    status = point_charge_offsets_.upload(batch.point_charge_offsets);
    if (status != cudaSuccess) return status;
    return charge_response_offsets_.upload(batch.charge_response_offsets);
  }

  cudaError_t upload_numerical(const PublicBatch& batch) noexcept {
    cudaError_t status = positions_.upload(batch.positions);
    if (status != cudaSuccess) return status;
    status = point_charge_positions_.upload(batch.point_charge_positions);
    if (status != cudaSuccess) return status;
    status = point_charge_values_.upload(batch.point_charge_values);
    if (status != cudaSuccess) return status;
    status = point_charge_gammas_.upload(batch.point_charge_gammas);
    if (status != cudaSuccess) return status;
    status = atomic_potential_shifts_.upload(batch.atomic_potential_shifts);
    if (status != cudaSuccess) return status;
    status = charge_response_matrix_.upload(batch.charge_response_matrix);
    if (status != cudaSuccess) return status;
    status = interactions_.upload(batch.interactions);
    if (status != cudaSuccess) return status;
    return interaction_payload_.upload(batch.interaction_payload);
  }

  cudaError_t upload_all(const PublicBatch& batch) noexcept {
    const cudaError_t status = upload_topology(batch);
    return status == cudaSuccess ? upload_numerical(batch) : status;
  }

  /* Pointer identity for every required or optional public input leaf. */
  [[nodiscard]] std::array<std::uintptr_t, 15> identity() const noexcept {
    return {atom_offsets_.address(),
            atomic_numbers_.address(),
            molecular_charges_.address(),
            unpaired_electrons_.address(),
            spin_channels_.address(),
            point_charge_offsets_.address(),
            charge_response_offsets_.address(),
            positions_.address(),
            point_charge_positions_.address(),
            point_charge_values_.address(),
            point_charge_gammas_.address(),
            atomic_potential_shifts_.address(),
            charge_response_matrix_.address(),
            interactions_.address(),
            interaction_payload_.address()};
  }

  DeviceInputArray<std::int64_t> atom_offsets_;
  DeviceInputArray<std::int32_t> atomic_numbers_;
  DeviceInputArray<double> molecular_charges_;
  DeviceInputArray<std::int32_t> unpaired_electrons_;
  DeviceInputArray<std::int32_t> spin_channels_;
  DeviceInputArray<std::int64_t> point_charge_offsets_;
  DeviceInputArray<std::int64_t> charge_response_offsets_;
  DeviceInputArray<double> positions_;
  DeviceInputArray<double> point_charge_positions_;
  DeviceInputArray<double> point_charge_values_;
  DeviceInputArray<double> point_charge_gammas_;
  DeviceInputArray<double> atomic_potential_shifts_;
  DeviceInputArray<double> charge_response_matrix_;
  DeviceInputArray<xtbloom_interaction_t> interactions_;
  DeviceInputArray<std::uint8_t> interaction_payload_;
};

void bind_inputs(PublicBatch& batch, const DeviceBatchInputs* device, InputLayout layout) noexcept {
  batch.bind();
  if (layout == InputLayout::kHost || device == nullptr) return;

  const bool all_device = layout == InputLayout::kDevice;
  /* Mixed topology: atom offsets, charge/spin metadata, and point offsets are
   * direct-device; atomic numbers and response offsets remain host-backed. */
  batch.descriptor.atom_offsets = device->atom_offsets_.descriptor();
  if (all_device) batch.descriptor.atomic_numbers = device->atomic_numbers_.descriptor();
  batch.descriptor.molecular_charges = device->molecular_charges_.descriptor();
  batch.descriptor.unpaired_electrons = device->unpaired_electrons_.descriptor();
  if (!batch.spin_channels.empty()) {
    batch.descriptor.spin_channels = device->spin_channels_.descriptor();
  }
  if (!batch.point_charge_offsets.empty()) {
    batch.descriptor.point_charge_offsets = device->point_charge_offsets_.descriptor();
  }
  if (all_device && !batch.charge_response_offsets.empty()) {
    batch.descriptor.charge_response_offsets = device->charge_response_offsets_.descriptor();
  }

  /* Mixed numerical leaves intentionally alternate device/host sources. */
  batch.descriptor.positions = device->positions_.descriptor();
  if (!batch.point_charge_positions.empty()) {
    if (all_device) {
      batch.descriptor.point_charge_positions = device->point_charge_positions_.descriptor();
    }
    batch.descriptor.point_charge_values = device->point_charge_values_.descriptor();
    if (all_device)
      batch.descriptor.point_charge_gammas = device->point_charge_gammas_.descriptor();
  }
  if (!batch.atomic_potential_shifts.empty()) {
    batch.descriptor.atomic_potential_shifts = device->atomic_potential_shifts_.descriptor();
  }
  if (all_device && !batch.charge_response_matrix.empty()) {
    batch.descriptor.charge_response_matrix = device->charge_response_matrix_.descriptor();
  }
  if (!batch.interactions.empty()) {
    /* The standard mixed layout deliberately splits the two ABI-v3 leaves:
     * device descriptors with a host payload. Dedicated interaction tests
     * below also exercise the reverse split. */
    batch.descriptor.interaction_descriptors = device->interactions_.descriptor();
    if (all_device) {
      batch.descriptor.interaction_payload = device->interaction_payload_.descriptor();
    }
  }
}

/* Each public slice is surrounded by caller-owned guards. Besides checking
 * transactional preservation, this catches an off-by-one publication kernel
 * that ordinary value comparison would miss. */
template <typename T>
class GuardedOutput {
 public:
  GuardedOutput() noexcept = default;
  ~GuardedOutput() {
    if (device_ != nullptr) (void)cudaFree(device_);
  }
  GuardedOutput(const GuardedOutput&) = delete;
  GuardedOutput& operator=(const GuardedOutput&) = delete;

  cudaError_t initialize(std::size_t count, Placement placement) {
    if (device_ != nullptr) {
      const cudaError_t free_status = cudaFree(device_);
      if (free_status != cudaSuccess) return free_status;
      device_ = nullptr;
    }
    count_ = count;
    placement_ = placement;
    initial_.assign(count_ + 2u, FieldCanaries<T>::kPayload);
    initial_.front() = FieldCanaries<T>::kFront;
    initial_.back() = FieldCanaries<T>::kBack;
    host_ = initial_;
    if (placement_ == Placement::kHost) return cudaSuccess;
    cudaError_t status =
        cudaMalloc(reinterpret_cast<void**>(&device_), initial_.size() * sizeof(T));
    if (status != cudaSuccess) return status;
    status =
        cudaMemcpy(device_, initial_.data(), initial_.size() * sizeof(T), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
      (void)cudaFree(device_);
      device_ = nullptr;
    }
    return status;
  }

  [[nodiscard]] xtbloom_buffer_t descriptor() noexcept {
    void* payload = placement_ == Placement::kHost ? static_cast<void*>(host_.data() + 1u)
                                                   : static_cast<void*>(device_ + 1u);
    return {payload, count_ * sizeof(T),
            placement_ == Placement::kHost ? XTBLOOM_MEMORY_HOST : XTBLOOM_MEMORY_CUDA_DEVICE, 0u};
  }

  cudaError_t read_all(std::vector<T>& values) const {
    values.resize(count_ + 2u);
    if (placement_ == Placement::kHost) {
      values = host_;
      return cudaSuccess;
    }
    return cudaMemcpy(values.data(), device_, values.size() * sizeof(T), cudaMemcpyDeviceToHost);
  }

  cudaError_t read_payload(std::vector<T>& values) const {
    std::vector<T> all;
    const cudaError_t status = read_all(all);
    if (status != cudaSuccess) return status;
    values.assign(all.begin() + 1, all.end() - 1);
    return cudaSuccess;
  }

  cudaError_t guards_intact(bool& intact) const {
    std::vector<T> all;
    const cudaError_t status = read_all(all);
    if (status != cudaSuccess) return status;
    intact = all.front() == FieldCanaries<T>::kFront && all.back() == FieldCanaries<T>::kBack;
    return cudaSuccess;
  }

  cudaError_t unchanged(bool& same) const {
    std::vector<T> all;
    const cudaError_t status = read_all(all);
    if (status != cudaSuccess) return status;
    same = all == initial_;
    return cudaSuccess;
  }

 private:
  std::size_t count_ = 0u;
  Placement placement_ = Placement::kHost;
  std::vector<T> initial_;
  std::vector<T> host_;
  T* device_ = nullptr;
};

enum class ResultLayout {
  kHost,
  kDevice,
  kMixed,
  /* The Torch request path publishes primary tensors on device while keeping
   * atomic charges and convergence diagnostics in request-owned host slots. */
  kTorchRequest,
};

struct MaterializedResult {
  std::vector<double> energies;
  std::vector<double> forces;
  std::vector<double> atomic_charges;
  std::vector<double> point_charge_forces;
  std::vector<double> dipole_moments;
  std::vector<double> strain_derivatives;
  std::vector<std::int32_t> iterations;
  std::vector<std::uint8_t> converged;
  std::vector<std::int32_t> statuses;
  std::uint32_t flags = 0u;
};

class ResultOwner {
 public:
  cudaError_t bind(const PublicBatch& batch, ResultLayout layout,
                   std::uint32_t flags = kRequestedProperties) {
    const std::size_t systems = static_cast<std::size_t>(batch.descriptor.batch_size);
    const std::size_t atoms = static_cast<std::size_t>(batch.descriptor.total_atoms);
    const std::size_t points = static_cast<std::size_t>(batch.descriptor.total_point_charges);
    const Placement all = layout == ResultLayout::kDevice ? Placement::kDevice : Placement::kHost;
    const Placement energies_placement =
        layout == ResultLayout::kDevice || layout == ResultLayout::kTorchRequest
            ? Placement::kDevice
            : Placement::kHost;
    const Placement forces_placement =
        layout == ResultLayout::kHost ? Placement::kHost : Placement::kDevice;
    const Placement iterations_placement =
        layout == ResultLayout::kMixed ? Placement::kDevice : all;
    const Placement statuses_placement = layout == ResultLayout::kMixed ? Placement::kDevice : all;
    const Placement dipoles_placement =
        layout == ResultLayout::kHost ? Placement::kHost : Placement::kDevice;
    const Placement strain_placement =
        layout == ResultLayout::kHost ? Placement::kHost : Placement::kDevice;

    cudaError_t status = energies_.initialize(systems, energies_placement);
    if (status != cudaSuccess) return status;
    status = forces_.initialize(3u * atoms, forces_placement);
    if (status != cudaSuccess) return status;
    status = charges_.initialize(atoms, all);
    if (status != cudaSuccess) return status;
    status = point_forces_.initialize(3u * points, all);
    if (status != cudaSuccess) return status;
    status = dipoles_.initialize(3u * systems, dipoles_placement);
    if (status != cudaSuccess) return status;
    status = strain_derivatives_.initialize(9u * systems, strain_placement);
    if (status != cudaSuccess) return status;
    status = iterations_.initialize(systems, iterations_placement);
    if (status != cudaSuccess) return status;
    status = converged_.initialize(systems, all);
    if (status != cudaSuccess) return status;
    status = statuses_.initialize(systems, statuses_placement);
    if (status != cudaSuccess) return status;

    (void)xtbloom_batch_result_init(&descriptor, sizeof(descriptor));
    descriptor.flags = kResultFlagsCanary;
    descriptor.energies =
        (flags & XTBLOOM_COMPUTE_ENERGY) != 0u ? energies_.descriptor() : xtbloom_buffer_t{};
    descriptor.forces =
        (flags & XTBLOOM_COMPUTE_FORCES) != 0u ? forces_.descriptor() : xtbloom_buffer_t{};
    descriptor.atomic_charges =
        (flags & XTBLOOM_COMPUTE_ATOMIC_CHARGES) != 0u ? charges_.descriptor() : xtbloom_buffer_t{};
    descriptor.point_charge_forces = (flags & XTBLOOM_COMPUTE_POINT_CHARGE_FORCES) != 0u
                                         ? point_forces_.descriptor()
                                         : xtbloom_buffer_t{};
    descriptor.dipole_moments =
        (flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u ? dipoles_.descriptor() : xtbloom_buffer_t{};
    descriptor.strain_derivatives = (flags & XTBLOOM_COMPUTE_STRAIN_DERIVATIVES) != 0u
                                        ? strain_derivatives_.descriptor()
                                        : xtbloom_buffer_t{};
    descriptor.scc_iterations = iterations_.descriptor();
    descriptor.scc_converged = converged_.descriptor();
    descriptor.per_system_status = statuses_.descriptor();
    return cudaSuccess;
  }

  cudaError_t materialize(MaterializedResult& result) const {
    cudaError_t status = energies_.read_payload(result.energies);
    if (status != cudaSuccess) return status;
    status = forces_.read_payload(result.forces);
    if (status != cudaSuccess) return status;
    status = charges_.read_payload(result.atomic_charges);
    if (status != cudaSuccess) return status;
    status = point_forces_.read_payload(result.point_charge_forces);
    if (status != cudaSuccess) return status;
    status = dipoles_.read_payload(result.dipole_moments);
    if (status != cudaSuccess) return status;
    status = strain_derivatives_.read_payload(result.strain_derivatives);
    if (status != cudaSuccess) return status;
    status = iterations_.read_payload(result.iterations);
    if (status != cudaSuccess) return status;
    status = converged_.read_payload(result.converged);
    if (status != cudaSuccess) return status;
    status = statuses_.read_payload(result.statuses);
    result.flags = descriptor.flags;
    return status;
  }

  cudaError_t guards_intact(bool& intact) const {
    intact = true;
    bool field = false;
    cudaError_t status = energies_.guards_intact(field);
    if (status != cudaSuccess) return status;
    intact = intact && field;
    status = forces_.guards_intact(field);
    if (status != cudaSuccess) return status;
    intact = intact && field;
    status = charges_.guards_intact(field);
    if (status != cudaSuccess) return status;
    intact = intact && field;
    status = point_forces_.guards_intact(field);
    if (status != cudaSuccess) return status;
    intact = intact && field;
    status = dipoles_.guards_intact(field);
    if (status != cudaSuccess) return status;
    intact = intact && field;
    status = strain_derivatives_.guards_intact(field);
    if (status != cudaSuccess) return status;
    intact = intact && field;
    status = iterations_.guards_intact(field);
    if (status != cudaSuccess) return status;
    intact = intact && field;
    status = converged_.guards_intact(field);
    if (status != cudaSuccess) return status;
    intact = intact && field;
    status = statuses_.guards_intact(field);
    if (status != cudaSuccess) return status;
    intact = intact && field;
    return cudaSuccess;
  }

  cudaError_t unchanged(bool& same) const {
    same = descriptor.flags == kResultFlagsCanary;
    bool field = false;
    cudaError_t status = energies_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = forces_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = charges_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = point_forces_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = dipoles_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = strain_derivatives_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = iterations_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = converged_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = statuses_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    return cudaSuccess;
  }

  cudaError_t torch_host_diagnostics_unchanged(bool& same) const {
    same = true;
    bool field = false;
    cudaError_t status = charges_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = point_forces_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = dipoles_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = iterations_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = converged_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    status = statuses_.unchanged(field);
    if (status != cudaSuccess) return status;
    same = same && field;
    return cudaSuccess;
  }

  xtbloom_batch_result_t descriptor{};

 private:
  GuardedOutput<double> energies_;
  GuardedOutput<double> forces_;
  GuardedOutput<double> charges_;
  GuardedOutput<double> point_forces_;
  GuardedOutput<double> dipoles_;
  GuardedOutput<double> strain_derivatives_;
  GuardedOutput<std::int32_t> iterations_;
  GuardedOutput<std::uint8_t> converged_;
  GuardedOutput<std::int32_t> statuses_;
};

bool near(double actual, double expected, double absolute_tolerance, double relative_tolerance) {
  return std::abs(actual - expected) <=
         absolute_tolerance + relative_tolerance * std::max(std::abs(actual), std::abs(expected));
}

bool is_quiet_nan(double value) noexcept {
  std::uint64_t bits = 0u;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  constexpr std::uint64_t kExponentMask = UINT64_C(0x7ff0000000000000);
  constexpr std::uint64_t kFractionMask = UINT64_C(0x000fffffffffffff);
  constexpr std::uint64_t kQuietBit = UINT64_C(0x0008000000000000);
  return (bits & kExponentMask) == kExponentMask && (bits & kFractionMask) != 0u &&
         (bits & kQuietBit) != 0u;
}

int compare_values(const char* name, const std::vector<double>& actual,
                   const std::vector<double>& expected, double absolute_tolerance,
                   double relative_tolerance) {
  CHECK(actual.size() == expected.size());
  for (std::size_t index = 0; index < actual.size(); ++index) {
    if (!near(actual[index], expected[index], absolute_tolerance, relative_tolerance)) {
      std::fprintf(stderr, "%s mismatch in %s at %zu: actual=%.17g expected=%.17g\n", name,
                   g_scenario, index, actual[index], expected[index]);
      return __LINE__;
    }
  }
  return 0;
}

int compare_result(const ResultOwner& owner, const MaterializedResult& actual,
                   const MaterializedResult& expected, const xtbloom_compute_options_t& options) {
  bool guards = false;
  CUDA_CHECK(owner.guards_intact(guards));
  CHECK(guards);
  CHECK(actual.flags == expected.flags);
  CHECK(actual.statuses.size() == expected.statuses.size());
  CHECK(actual.converged.size() == expected.converged.size());
  CHECK(actual.iterations.size() == expected.iterations.size());
  for (std::size_t system = 0; system < actual.statuses.size(); ++system) {
    CHECK(actual.statuses[system] == XTBLOOM_STATUS_SUCCESS);
    CHECK(actual.statuses[system] == expected.statuses[system]);
    CHECK(actual.converged[system] == 1u);
    CHECK(actual.converged[system] == expected.converged[system]);
    CHECK(actual.iterations[system] > 0);
    CHECK(actual.iterations[system] <= options.max_scc_iterations);
  }
  int line = compare_values("energy", actual.energies, expected.energies, kEnergyAbsoluteTolerance,
                            kEnergyRelativeTolerance);
  if (line != 0) return line;
  line = compare_values("atomic charge", actual.atomic_charges, expected.atomic_charges,
                        kChargeAbsoluteTolerance, kChargeRelativeTolerance);
  if (line != 0) return line;
  line = compare_values("force", actual.forces, expected.forces, kForceAbsoluteTolerance,
                        kForceRelativeTolerance);
  if (line != 0) return line;
  line =
      compare_values("point-charge force", actual.point_charge_forces, expected.point_charge_forces,
                     kForceAbsoluteTolerance, kForceRelativeTolerance);
  if (line != 0) return line;
  if ((options.flags & XTBLOOM_COMPUTE_DIPOLE_MOMENTS) != 0u) {
    line = compare_values("dipole moment", actual.dipole_moments, expected.dipole_moments,
                          kChargeAbsoluteTolerance, kChargeRelativeTolerance);
    if (line != 0) return line;
  }
  if ((options.flags & XTBLOOM_COMPUTE_STRAIN_DERIVATIVES) != 0u) {
    return compare_values("strain derivative", actual.strain_derivatives,
                          expected.strain_derivatives, kForceAbsoluteTolerance,
                          kForceRelativeTolerance);
  }
  return 0;
}

int make_fixture_batch(std::size_t batch_size, bool enable_qmmm, PublicBatch& batch) {
  HostSccCaseOptions options{};
  constexpr std::array<SmallSystemKind, 4> kSystems = {
      SmallSystemKind::kH2, SmallSystemKind::kHe, SmallSystemKind::kLiH, SmallSystemKind::kCH2};
  options.systems.clear();
  options.systems.reserve(batch_size);
  for (std::size_t system = 0; system < batch_size; ++system) {
    options.systems.push_back(kSystems[system % kSystems.size()]);
  }
  options.enable_periodic_embedding = enable_qmmm;
  options.enable_explicit_point_charges = enable_qmmm;
  options.maximum_iterations = 64u;
  options.residual_tolerance = 1.0e-8;
  options.energy_tolerance = 1.0e-8;
  HostSccCase fixture;
  std::string error;
  const xtbloom_status_t status = HostSccCase::create(options, fixture, error);
  if (status != XTBLOOM_STATUS_SUCCESS) {
    std::fprintf(stderr, "failed to build public CUDA API fixture: %s\n", error.c_str());
    return __LINE__;
  }
  batch = PublicBatch::from_fixture(fixture);
  return 0;
}

int make_fixture_batch(PublicBatch& batch) { return make_fixture_batch(4u, false, batch); }

PublicBatch make_representability_batch() {
  PublicBatch batch;
  batch.atom_offsets = {0, 2, 5};
  batch.atomic_numbers = {1, 1, 1, 1, 1};
  batch.positions = {
      -0.70, 0.0, 0.0, 0.70, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0e20, 0.0, 0.0, 2.0e20, 0.0, 0.0,
  };
  /* The three remote hydrogens are physically independent at this scale, so
   * their one-center eigensystems are bitwise equal while every reciprocal or
   * overlap interaction safely tends to zero. The fractional charge produces
   * nextafter(3, 0) electrons in each restricted spin channel. */
  batch.molecular_charges = {0.0, 3.0 - 2.0 * std::nextafter(3.0, 0.0)};
  batch.unpaired_electrons = {0, 0};
  batch.spin_channels = {1, 1};
  batch.bind();
  return batch;
}

int run_cpu_reference(xtbloom_context_t* cpu_context, PublicBatch& batch,
                      const xtbloom_compute_options_t& options, MaterializedResult& reference) {
  ResultOwner result;
  bind_inputs(batch, nullptr, InputLayout::kHost);
  CUDA_CHECK(result.bind(batch, ResultLayout::kHost, options.flags));
  CHECK(xtbloom_compute(cpu_context, &batch.descriptor, &options, &result.descriptor) ==
        XTBLOOM_STATUS_SUCCESS);
  CUDA_CHECK(result.materialize(reference));
  bool guards = false;
  CUDA_CHECK(result.guards_intact(guards));
  CHECK(guards);
  for (std::size_t system = 0; system < reference.statuses.size(); ++system) {
    CHECK(reference.statuses[system] == XTBLOOM_STATUS_SUCCESS);
    CHECK(reference.converged[system] == 1u);
  }
  return 0;
}

int execute_cuda_and_compare(xtbloom_context_t* cuda_context, PublicBatch& batch,
                             const xtbloom_compute_options_t& options, ResultLayout layout,
                             const MaterializedResult& reference) {
  ResultOwner result;
  CUDA_CHECK(result.bind(batch, layout, options.flags));
  CHECK(xtbloom_compute(cuda_context, &batch.descriptor, &options, &result.descriptor) ==
        XTBLOOM_STATUS_SUCCESS);
  MaterializedResult actual;
  CUDA_CHECK(result.materialize(actual));
  return compare_result(result, actual, reference, options);
}

int test_public_mixer_controls_and_reproducibility(std::int32_t device,
                                                   xtbloom_context_t* cpu_context) {
  PublicBatch batch;
  /* One H2/He/LiH/CH2 cycle covers both restricted and unrestricted SCC. */
  CHECK(make_fixture_batch(4u, false, batch) == 0);
  xtbloom_compute_options_t explicit_defaults = make_compute_options();
  MaterializedResult reference;
  g_scenario = "mixer-controls/CPU-default-reference";
  CHECK(run_cpu_reference(cpu_context, batch, explicit_defaults, reference) == 0);

  const std::array<std::size_t, 3> legacy_sizes{XTBLOOM_COMPUTE_OPTIONS_V1_SIZE,
                                                XTBLOOM_COMPUTE_OPTIONS_V2_SIZE,
                                                XTBLOOM_COMPUTE_OPTIONS_V3_SIZE - 1u};
  const std::array<ResultLayout, 3> legacy_layouts{ResultLayout::kHost, ResultLayout::kDevice,
                                                   ResultLayout::kMixed};
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);
  for (std::size_t index = 0; index < legacy_sizes.size(); ++index) {
    std::string scenario = "mixer-controls/legacy-prefix/" + std::to_string(legacy_sizes[index]);
    g_scenario = scenario.c_str();
    xtbloom_compute_options_t legacy = explicit_defaults;
    legacy.struct_size = static_cast<std::uint32_t>(legacy_sizes[index]);
    CHECK(execute_cuda_and_compare(context.get(), batch, legacy, legacy_layouts[index],
                                   reference) == 0);
  }

  xtbloom_compute_options_t nondefault = explicit_defaults;
  nondefault.scc_mixer_history = 4;
  nondefault.scc_mixer_damping = 0.2;
  MaterializedResult nondefault_reference;
  g_scenario = "mixer-controls/CPU-nondefault-reference";
  CHECK(run_cpu_reference(cpu_context, batch, nondefault, nondefault_reference) == 0);
  for (const auto& [layout, name] :
       {std::pair{ResultLayout::kHost, "host"}, std::pair{ResultLayout::kDevice, "device"},
        std::pair{ResultLayout::kMixed, "mixed"}}) {
    std::string scenario = std::string("mixer-controls/nondefault/") + name;
    g_scenario = scenario.c_str();
    CHECK(execute_cuda_and_compare(context.get(), batch, nondefault, layout,
                                   nondefault_reference) == 0);
  }

  xtbloom_compute_options_t reproducible = explicit_defaults;
  reproducible.determinism = XTBLOOM_DETERMINISM_REPRODUCIBLE;
  ResultOwner replay_owner;
  CUDA_CHECK(replay_owner.bind(batch, ResultLayout::kMixed, reproducible.flags));
  g_scenario = "mixer-controls/reproducible-first";
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &reproducible,
                        &replay_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult first;
  CUDA_CHECK(replay_owner.materialize(first));
  for (int repetition = 0; repetition < 3; ++repetition) {
    g_scenario = "mixer-controls/reproducible-replay";
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &reproducible,
                          &replay_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult replay;
    CUDA_CHECK(replay_owner.materialize(replay));
    CHECK(replay.flags == first.flags);
    CHECK(replay.energies == first.energies);
    CHECK(replay.forces == first.forces);
    CHECK(replay.atomic_charges == first.atomic_charges);
    CHECK(replay.iterations == first.iterations);
    CHECK(replay.converged == first.converged);
    CHECK(replay.statuses == first.statuses);
  }

  /* The exact-replay contract includes the FRESH/WARM sequence. Re-seeding
   * the same cache with an identical FRESH frame must reproduce both that
   * frame and the following perturbed strict-WARM frame byte-for-byte. */
  const std::vector<double> base_positions = batch.positions;
  batch.positions[0] -= 0.002;
  batch.positions[3] += 0.002;
  reproducible.scc_start_mode = XTBLOOM_SCC_START_WARM;
  g_scenario = "mixer-controls/reproducible-warm-first";
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &reproducible,
                        &replay_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult warm_first;
  CUDA_CHECK(replay_owner.materialize(warm_first));

  std::copy(base_positions.begin(), base_positions.end(), batch.positions.begin());
  reproducible.scc_start_mode = XTBLOOM_SCC_START_FRESH;
  g_scenario = "mixer-controls/reproducible-sequence-reset";
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &reproducible,
                        &replay_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult fresh_replay;
  CUDA_CHECK(replay_owner.materialize(fresh_replay));
  CHECK(fresh_replay.flags == first.flags);
  CHECK(fresh_replay.energies == first.energies);
  CHECK(fresh_replay.forces == first.forces);
  CHECK(fresh_replay.atomic_charges == first.atomic_charges);
  CHECK(fresh_replay.iterations == first.iterations);
  CHECK(fresh_replay.converged == first.converged);
  CHECK(fresh_replay.statuses == first.statuses);

  batch.positions[0] -= 0.002;
  batch.positions[3] += 0.002;
  reproducible.scc_start_mode = XTBLOOM_SCC_START_WARM;
  g_scenario = "mixer-controls/reproducible-warm-replay";
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &reproducible,
                        &replay_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult warm_replay;
  CUDA_CHECK(replay_owner.materialize(warm_replay));
  CHECK(warm_replay.flags == warm_first.flags);
  CHECK(warm_replay.energies == warm_first.energies);
  CHECK(warm_replay.forces == warm_first.forces);
  CHECK(warm_replay.atomic_charges == warm_first.atomic_charges);
  CHECK(warm_replay.iterations == warm_first.iterations);
  CHECK(warm_replay.converged == warm_first.converged);
  CHECK(warm_replay.statuses == warm_first.statuses);
  std::copy(base_positions.begin(), base_positions.end(), batch.positions.begin());

  xtbloom_request_t* raw_request = nullptr;
  CHECK(xtbloom_request_create(context.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
  const std::unique_ptr<xtbloom_request_t, void (*)(xtbloom_request_t*)> request(
      raw_request, xtbloom_request_destroy);
  ResultOwner context_async_owner;
  CUDA_CHECK(context_async_owner.bind(batch, ResultLayout::kMixed, nondefault.flags));
  g_scenario = "mixer-controls/context-async";
  CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &nondefault,
                                &context_async_owner.descriptor,
                                request.get()) == XTBLOOM_STATUS_SUCCESS);
  xtbloom_request_info_t info{};
  CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult context_async;
  CUDA_CHECK(context_async_owner.materialize(context_async));
  context_async.flags = info.result_flags;
  CHECK(compare_result(context_async_owner, context_async, nondefault_reference, nondefault) == 0);

  xtbloom_plan_t* raw_plan = nullptr;
  CHECK(xtbloom_plan_create(context.get(), &batch.descriptor, &nondefault, &raw_plan) ==
        XTBLOOM_STATUS_SUCCESS);
  const std::unique_ptr<xtbloom_plan_t, void (*)(xtbloom_plan_t*)> plan(raw_plan,
                                                                        xtbloom_plan_destroy);
  ResultOwner plan_sync_owner;
  CUDA_CHECK(plan_sync_owner.bind(batch, ResultLayout::kHost, nondefault.flags));
  g_scenario = "mixer-controls/plan-sync";
  CHECK(xtbloom_plan_compute(plan.get(), &batch.descriptor, &nondefault,
                             &plan_sync_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult plan_sync;
  CUDA_CHECK(plan_sync_owner.materialize(plan_sync));
  CHECK(compare_result(plan_sync_owner, plan_sync, nondefault_reference, nondefault) == 0);

  ResultOwner plan_async_owner;
  CUDA_CHECK(plan_async_owner.bind(batch, ResultLayout::kDevice, nondefault.flags));
  g_scenario = "mixer-controls/plan-async";
  CHECK(xtbloom_plan_compute_enqueue(plan.get(), &batch.descriptor, &nondefault,
                                     &plan_async_owner.descriptor,
                                     request.get()) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult plan_async;
  CUDA_CHECK(plan_async_owner.materialize(plan_async));
  plan_async.flags = info.result_flags;
  CHECK(compare_result(plan_async_owner, plan_async, nondefault_reference, nondefault) == 0);

  xtbloom_compute_options_t changed_plan_policy = nondefault;
  changed_plan_policy.scc_mixer_history = 8;
  changed_plan_policy.scc_start_mode = XTBLOOM_SCC_START_WARM;
  ResultOwner rejected_plan_owner;
  CUDA_CHECK(rejected_plan_owner.bind(batch, ResultLayout::kMixed, changed_plan_policy.flags));
  CHECK(xtbloom_plan_compute_enqueue(plan.get(), &batch.descriptor, &changed_plan_policy,
                                     &rejected_plan_owner.descriptor,
                                     request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
  bool rejected_unchanged = false;
  CUDA_CHECK(rejected_plan_owner.unchanged(rejected_unchanged));
  CHECK(rejected_unchanged);
  return 0;
}

struct RequestDeleter {
  void operator()(xtbloom_request_t* request) const noexcept { xtbloom_request_destroy(request); }
};

using RequestHandle = std::unique_ptr<xtbloom_request_t, RequestDeleter>;

PublicBatch make_electric_field_water() {
  PublicBatch batch;
  batch.atom_offsets = {0, 3};
  batch.atomic_numbers = {8, 1, 1};
  batch.positions = {0.0,          0.0,           -0.7357858611, 1.4418315287, 0.0,
                     0.3678929305, -1.4418315287, 0.0,           0.3678929305};
  batch.molecular_charges = {0.0};
  batch.unpaired_electrons = {0};
  batch.spin_channels = {1};
  batch.set_electric_fields({{{0.003, -0.004, 0.005}}});
  return batch;
}

PublicBatch make_electric_field_h3_plus() {
  PublicBatch batch;
  batch.atom_offsets = {0, 3};
  batch.atomic_numbers = {1, 1, 1};
  batch.positions = {-0.47073898552969,
                     0.81534384004086,
                     0.0,
                     -0.47073898552969,
                     -0.81534384004086,
                     0.0,
                     0.94147797105939,
                     0.0,
                     0.0};
  batch.molecular_charges = {1.0};
  batch.unpaired_electrons = {0};
  batch.spin_channels = {1};
  batch.set_electric_fields({{{0.003, -0.004, 0.005}}});
  return batch;
}

/* Exercise the released ABI-v3 field from every descriptor/payload placement,
 * including the reverse mixed split, and publish the ABI-v2 dipole outlet to
 * both host and CUDA-device destinations. CPU comparison covers energy,
 * charges, forces, and dipoles; a public CUDA central difference independently
 * gates the sign and q-dependent explicit force in the composed result. */
int test_public_electric_field_execution(std::int32_t device, xtbloom_context_t* cpu_context) {
  PublicBatch batch = make_electric_field_water();
  xtbloom_compute_options_t options = make_compute_options();
  options.flags |= XTBLOOM_COMPUTE_DIPOLE_MOMENTS;
  options.max_scc_iterations = 500;
  options.charge_tolerance = 1.0e-10;
  options.energy_tolerance = 1.0e-12;

  MaterializedResult reference;
  g_scenario = "electric-field/CPU-reference";
  CHECK(run_cpu_reference(cpu_context, batch, options, reference) == 0);
  CHECK((reference.flags & XTBLOOM_RESULT_DIPOLE_MOMENTS) != 0u);
  CHECK(std::all_of(reference.dipole_moments.begin(), reference.dipole_moments.end(),
                    [](double value) { return std::isfinite(value); }));

  DeviceBatchInputs device_inputs;
  CUDA_CHECK(device_inputs.upload_all(batch));
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t custom_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle custom = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), custom_status);
  CHECK(custom_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(custom != nullptr);
  xtbloom_status_t default_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle default_stream =
      make_context(XTBLOOM_BACKEND_CUDA, device, nullptr, default_status);
  CHECK(default_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(default_stream != nullptr);

  struct Coordinate {
    const char* name;
    InputLayout input;
    bool reverse_mixed;
    ResultLayout output;
    xtbloom_context_t* context;
  };
  const Coordinate coordinates[] = {
      {"host-host/custom", InputLayout::kHost, false, ResultLayout::kHost, custom.get()},
      {"device-device/default", InputLayout::kDevice, false, ResultLayout::kDevice,
       default_stream.get()},
      {"descriptor-device-payload-host", InputLayout::kMixed, false, ResultLayout::kMixed,
       custom.get()},
      {"descriptor-host-payload-device", InputLayout::kMixed, true, ResultLayout::kDevice,
       custom.get()},
  };
  for (const Coordinate& coordinate : coordinates) {
    g_scenario = coordinate.name;
    bind_inputs(batch, coordinate.input == InputLayout::kHost ? nullptr : &device_inputs,
                coordinate.input);
    if (coordinate.reverse_mixed) {
      batch.descriptor.interaction_descriptors = host_input(batch.interactions);
      batch.descriptor.interaction_payload = device_inputs.interaction_payload_.descriptor();
    }
    CHECK(execute_cuda_and_compare(coordinate.context, batch, options, coordinate.output,
                                   reference) == 0);
  }

  /* Alignment belongs to the addressed payload block, not the view base.
   * Exercise a HOST base at +4 with a compensating descriptor offset of +4;
   * reverse-mixed staging must preserve that modulo-8 displacement. */
  std::vector<std::uint8_t> compensated_payload(40u, UINT8_C(0x5a));
  std::memcpy(compensated_payload.data() + 8u, batch.interaction_payload.data(), 32u);
  batch.interaction_payload = compensated_payload;
  batch.interactions[0].payload_offset = 4u;
  batch.bind();
  CUDA_CHECK(device_inputs.upload_numerical(batch));
  batch.descriptor.interaction_descriptors = device_inputs.interactions_.descriptor();
  batch.descriptor.interaction_payload.data = batch.interaction_payload.data() + 4u;
  batch.descriptor.interaction_payload.size_bytes = batch.interaction_payload.size() - 4u;
  batch.descriptor.interaction_payload.memory_space = XTBLOOM_MEMORY_HOST;
  g_scenario = "electric-field/descriptor-device-payload-host-compensated-alignment";
  CHECK(execute_cuda_and_compare(custom.get(), batch, options, ResultLayout::kMixed, reference) ==
        0);
  ResultOwner compensated_async_result;
  CUDA_CHECK(compensated_async_result.bind(batch, ResultLayout::kMixed, options.flags));
  xtbloom_request_t* raw_compensated_request = nullptr;
  CHECK(xtbloom_request_create(custom.get(), &raw_compensated_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle compensated_request(raw_compensated_request);
  CHECK(xtbloom_compute_enqueue(custom.get(), &batch.descriptor, &options,
                                &compensated_async_result.descriptor,
                                compensated_request.get()) == XTBLOOM_STATUS_SUCCESS);
  xtbloom_request_info_t compensated_info{};
  CHECK(xtbloom_request_info_init(&compensated_info, sizeof(compensated_info)) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(compensated_request.get(), &compensated_info) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(compensated_info.completion_status == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult compensated_actual;
  CUDA_CHECK(compensated_async_result.materialize(compensated_actual));
  compensated_actual.flags = compensated_info.result_flags;
  CHECK(compare_result(compensated_async_result, compensated_actual, reference, options) == 0);
  batch = make_electric_field_water();
  CUDA_CHECK(device_inputs.upload_numerical(batch));

  /* Only descriptor-referenced released blocks consume CUDA staging.  A
   * field at a legal nonzero offset inside a large host payload view must
   * produce the same result for host and device descriptors. */
  const std::vector<std::uint8_t> compact_payload = batch.interaction_payload;
  constexpr std::size_t kGappedPayloadOffset = 4096u;
  batch.interaction_payload.assign(64u * 1024u, UINT8_C(0x5a));
  std::memcpy(batch.interaction_payload.data() + kGappedPayloadOffset, compact_payload.data(),
              compact_payload.size());
  batch.interactions[0].payload_offset = kGappedPayloadOffset;
  batch.bind();
  g_scenario = "electric-field/oversized-host-payload/host-descriptors";
  CHECK(execute_cuda_and_compare(custom.get(), batch, options, ResultLayout::kHost, reference) ==
        0);
  CUDA_CHECK(device_inputs.upload_numerical(batch));
  bind_inputs(batch, &device_inputs, InputLayout::kMixed);
  g_scenario = "electric-field/oversized-host-payload/device-descriptors";
  CHECK(execute_cuda_and_compare(custom.get(), batch, options, ResultLayout::kMixed, reference) ==
        0);
  batch.interaction_payload = compact_payload;
  batch.interactions[0].payload_offset = 0u;
  batch.bind();
  CUDA_CHECK(device_inputs.upload_numerical(batch));

  /* The asynchronous convenience entry point must retain the same mixed
   * attachment and device-dipole publication contract. */
  g_scenario = "electric-field/context-enqueue-mixed";
  bind_inputs(batch, &device_inputs, InputLayout::kMixed);
  ResultOwner async_result;
  CUDA_CHECK(async_result.bind(batch, ResultLayout::kMixed, options.flags));
  xtbloom_request_t* raw_request = nullptr;
  CHECK(xtbloom_request_create(custom.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle request(raw_request);
  CHECK(xtbloom_compute_enqueue(custom.get(), &batch.descriptor, &options, &async_result.descriptor,
                                request.get()) == XTBLOOM_STATUS_SUCCESS);
  /* Successful enqueue has fully consumed every HOST input byte.  Clobber the
   * oversized-capable payload image before waiting to prove no queued kernel
   * retains the caller-owned host pointer. */
  std::fill(batch.interaction_payload.begin(), batch.interaction_payload.end(), UINT8_C(0xa5));
  xtbloom_request_info_t info{};
  CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult async_actual;
  CUDA_CHECK(async_result.materialize(async_actual));
  async_actual.flags = info.result_flags;
  CHECK(compare_result(async_result, async_actual, reference, options) == 0);
  batch.interaction_payload = compact_payload;
  batch.bind();
  CUDA_CHECK(device_inputs.upload_numerical(batch));

  /* Central differences of the reported CUDA energy are independent of the
   * analytic CUDA force path. Multiple stable steps make a sign error or an
   * accidental +E-per-atom term visible. */
  g_scenario = "electric-field/central-difference";
  bind_inputs(batch, nullptr, InputLayout::kHost);
  ResultOwner analytic_owner;
  CUDA_CHECK(analytic_owner.bind(batch, ResultLayout::kHost, options.flags));
  CHECK(xtbloom_compute(custom.get(), &batch.descriptor, &options, &analytic_owner.descriptor) ==
        XTBLOOM_STATUS_SUCCESS);
  MaterializedResult analytic;
  CUDA_CHECK(analytic_owner.materialize(analytic));
  const std::vector<double> origin = batch.positions;
  xtbloom_compute_options_t energy_only = options;
  energy_only.flags = XTBLOOM_COMPUTE_ENERGY;
  for (const double step : {1.0e-3, 5.0e-4}) {
    for (std::size_t coordinate = 0u; coordinate < origin.size(); ++coordinate) {
      batch.positions = origin;
      batch.positions[coordinate] += step;
      batch.bind();
      ResultOwner plus_owner;
      CUDA_CHECK(plus_owner.bind(batch, ResultLayout::kHost, energy_only.flags));
      CHECK(xtbloom_compute(custom.get(), &batch.descriptor, &energy_only,
                            &plus_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
      MaterializedResult plus;
      CUDA_CHECK(plus_owner.materialize(plus));

      batch.positions = origin;
      batch.positions[coordinate] -= step;
      batch.bind();
      ResultOwner minus_owner;
      CUDA_CHECK(minus_owner.bind(batch, ResultLayout::kHost, energy_only.flags));
      CHECK(xtbloom_compute(custom.get(), &batch.descriptor, &energy_only,
                            &minus_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
      MaterializedResult minus;
      CUDA_CHECK(minus_owner.materialize(minus));
      const double numerical_force = -(plus.energies[0] - minus.energies[0]) / (2.0 * step);
      CHECK(std::abs(numerical_force - analytic.forces[coordinate]) < 1.5e-5);
    }
  }
  batch.positions = origin;
  batch.bind();

  /* Neutral water cannot expose the charged-system origin laws. Exercise the
   * same production public path with H3+ so every descriptor placement proves
   * delta_energy = -Q E dot delta, delta_dipole = Q delta, and sum(F) = Q E.
   * These checks are independent of CPU/CUDA comparison and would catch an
   * otherwise self-consistent pair of backend sign or charge-factor bugs. */
  constexpr std::array<double, 3> kField{{0.003, -0.004, 0.005}};
  constexpr std::array<double, 3> kTranslation{{2.0, -3.0, 5.0}};
  constexpr double kTranslationEnergyTolerance = 1.0e-9;
  constexpr double kTranslationDipoleTolerance = 1.0e-8;
  constexpr double kNetForceTolerance = 1.0e-7;
  PublicBatch charged = make_electric_field_h3_plus();
  DeviceBatchInputs charged_inputs;
  CUDA_CHECK(charged_inputs.upload_all(charged));
  const std::array<std::pair<InputLayout, ResultLayout>, 3> charged_layouts{{
      {InputLayout::kHost, ResultLayout::kHost},
      {InputLayout::kDevice, ResultLayout::kDevice},
      {InputLayout::kMixed, ResultLayout::kMixed},
  }};
  const std::array<const char*, 3> charged_names{{"host", "device", "mixed"}};
  for (std::size_t layout_index = 0u; layout_index < charged_layouts.size(); ++layout_index) {
    const auto [input_layout, result_layout] = charged_layouts[layout_index];
    std::string scenario =
        std::string("electric-field/charged-laws/") + charged_names[layout_index] + "/baseline";
    g_scenario = scenario.c_str();
    bind_inputs(charged, input_layout == InputLayout::kHost ? nullptr : &charged_inputs,
                input_layout);
    ResultOwner baseline_owner;
    CUDA_CHECK(baseline_owner.bind(charged, result_layout, options.flags));
    CHECK(xtbloom_compute(custom.get(), &charged.descriptor, &options,
                          &baseline_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult baseline;
    CUDA_CHECK(baseline_owner.materialize(baseline));
    CHECK(baseline.statuses == std::vector<std::int32_t>{XTBLOOM_STATUS_SUCCESS});
    CHECK(baseline.converged == std::vector<std::uint8_t>{1u});

    for (std::size_t atom = 0u; atom < charged.atomic_numbers.size(); ++atom) {
      for (std::size_t axis = 0u; axis < 3u; ++axis) {
        charged.positions[3u * atom + axis] += kTranslation[axis];
      }
    }
    CUDA_CHECK(charged_inputs.upload_numerical(charged));
    scenario =
        std::string("electric-field/charged-laws/") + charged_names[layout_index] + "/translated";
    g_scenario = scenario.c_str();
    bind_inputs(charged, input_layout == InputLayout::kHost ? nullptr : &charged_inputs,
                input_layout);
    ResultOwner translated_owner;
    CUDA_CHECK(translated_owner.bind(charged, result_layout, options.flags));
    CHECK(xtbloom_compute(custom.get(), &charged.descriptor, &options,
                          &translated_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult translated;
    CUDA_CHECK(translated_owner.materialize(translated));
    CHECK(translated.statuses == std::vector<std::int32_t>{XTBLOOM_STATUS_SUCCESS});
    CHECK(translated.converged == std::vector<std::uint8_t>{1u});

    const double expected_energy_shift =
        -charged.molecular_charges[0] *
        (kField[0] * kTranslation[0] + kField[1] * kTranslation[1] + kField[2] * kTranslation[2]);
    CHECK(std::abs((translated.energies[0] - baseline.energies[0]) - expected_energy_shift) <
          kTranslationEnergyTolerance);
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
      CHECK(std::abs((translated.dipole_moments[axis] - baseline.dipole_moments[axis]) -
                     charged.molecular_charges[0] * kTranslation[axis]) <
            kTranslationDipoleTolerance);
      double net_force = 0.0;
      for (std::size_t atom = 0u; atom < charged.atomic_numbers.size(); ++atom) {
        net_force += translated.forces[3u * atom + axis];
      }
      CHECK(std::abs(net_force - charged.molecular_charges[0] * kField[axis]) < kNetForceTolerance);
    }

    for (std::size_t atom = 0u; atom < charged.atomic_numbers.size(); ++atom) {
      for (std::size_t axis = 0u; axis < 3u; ++axis) {
        charged.positions[3u * atom + axis] -= kTranslation[axis];
      }
    }
    CUDA_CHECK(charged_inputs.upload_numerical(charged));
  }
  return 0;
}

/* Device-staged interaction content is validated before caller-output commit.
 * Cover malformed and reserved content plus pointer provenance/range failures
 * for each new ABI-v3 leaf, retaining every output and result.flags canary. */
int test_public_electric_field_rejection_is_transactional(std::int32_t device) {
  PublicBatch batch = make_electric_field_water();
  xtbloom_compute_options_t options = make_compute_options();
  options.flags |= XTBLOOM_COMPUTE_DIPOLE_MOMENTS;
  DeviceBatchInputs inputs;
  CUDA_CHECK(inputs.upload_all(batch));
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  const std::vector<xtbloom_interaction_t> valid_interactions = batch.interactions;
  const std::vector<std::uint8_t> valid_payload = batch.interaction_payload;

  /* Seed a strict-WARM checkpoint before exercising device-content failures.
   * A request-level rejection must preserve both its host readiness token and
   * the device checkpoint/committed field identity. */
  bind_inputs(batch, &inputs, InputLayout::kDevice);
  ResultOwner seed_result;
  CUDA_CHECK(seed_result.bind(batch, ResultLayout::kMixed, options.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &seed_result.descriptor) ==
        XTBLOOM_STATUS_SUCCESS);

  const auto expect_retained_warm = [&](const char* scenario) -> int {
    g_scenario = scenario;
    batch.interactions = valid_interactions;
    batch.interaction_payload = valid_payload;
    CUDA_CHECK(inputs.interactions_.upload(batch.interactions));
    CUDA_CHECK(inputs.interaction_payload_.upload(batch.interaction_payload));
    bind_inputs(batch, &inputs, InputLayout::kDevice);
    xtbloom_compute_options_t warm = options;
    warm.scc_start_mode = XTBLOOM_SCC_START_WARM;
    ResultOwner result;
    CUDA_CHECK(result.bind(batch, ResultLayout::kMixed, warm.flags));
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &warm, &result.descriptor) ==
          XTBLOOM_STATUS_SUCCESS);
    MaterializedResult actual;
    CUDA_CHECK(result.materialize(actual));
    CHECK(actual.statuses[0] == XTBLOOM_STATUS_SUCCESS);
    CHECK(actual.converged[0] == 1u);
    return 0;
  };

  const auto expect_rejected = [&](const char* scenario, xtbloom_status_t expected) -> int {
    g_scenario = scenario;
    ResultOwner result;
    CUDA_CHECK(result.bind(batch, ResultLayout::kMixed, options.flags));
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &result.descriptor) ==
          expected);
    bool unchanged = false;
    CUDA_CHECK(result.unchanged(unchanged));
    CHECK(unchanged);
    return 0;
  };

  const auto expect_async_rejected = [&](const char* scenario, xtbloom_status_t expected) -> int {
    g_scenario = scenario;
    ResultOwner result;
    CUDA_CHECK(result.bind(batch, ResultLayout::kMixed, options.flags));
    xtbloom_request_t* raw_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle request(raw_request);
    CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &options, &result.descriptor,
                                  request.get()) == XTBLOOM_STATUS_SUCCESS);
    xtbloom_request_info_t info{};
    CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
    CHECK(info.completion_status == expected);
    CHECK(info.result_flags == 0u);
    bool unchanged = false;
    CUDA_CHECK(result.unchanged(unchanged));
    CHECK(unchanged);
    return 0;
  };

  /* A changed field is a strict-WARM semantic rejection, not a failed SCC
   * attempt. The caller image and preceding valid checkpoint both survive. */
  std::array<double, 3> changed_field{{0.003, -0.004, 0.005}};
  changed_field[0] = std::nextafter(changed_field[0], 1.0);
  std::memcpy(batch.interaction_payload.data() + 8u, changed_field.data(), sizeof(changed_field));
  CUDA_CHECK(inputs.interaction_payload_.upload(batch.interaction_payload));
  bind_inputs(batch, &inputs, InputLayout::kDevice);
  xtbloom_compute_options_t changed_warm = options;
  changed_warm.scc_start_mode = XTBLOOM_SCC_START_WARM;
  g_scenario = "electric-field/reject-changed-warm";
  ResultOwner changed_warm_result;
  CUDA_CHECK(changed_warm_result.bind(batch, ResultLayout::kMixed, changed_warm.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &changed_warm,
                        &changed_warm_result.descriptor) == XTBLOOM_STATUS_INVALID_ARGUMENT);
  bool changed_warm_unchanged = false;
  CUDA_CHECK(changed_warm_result.unchanged(changed_warm_unchanged));
  CHECK(changed_warm_unchanged);
  CHECK(expect_retained_warm("electric-field/reject-changed-warm-retains-warm") == 0);

  /* Mislabeled and over-declared views fail the public CUDA pointer gate. */
  bind_inputs(batch, &inputs, InputLayout::kDevice);
  batch.descriptor.interaction_descriptors.memory_space = XTBLOOM_MEMORY_HOST;
  CHECK(expect_rejected("electric-field/reject-descriptor-device-as-host",
                        XTBLOOM_STATUS_INVALID_ARGUMENT) == 0);
  bind_inputs(batch, &inputs, InputLayout::kDevice);
  batch.descriptor.interaction_payload.memory_space = XTBLOOM_MEMORY_HOST;
  CHECK(expect_rejected("electric-field/reject-payload-device-as-host",
                        XTBLOOM_STATUS_INVALID_ARGUMENT) == 0);
  batch.bind();
  batch.descriptor.interaction_descriptors.memory_space = XTBLOOM_MEMORY_CUDA_DEVICE;
  CHECK(expect_rejected("electric-field/reject-descriptor-host-as-device",
                        XTBLOOM_STATUS_INVALID_ARGUMENT) == 0);
  batch.bind();
  batch.descriptor.interaction_payload.memory_space = XTBLOOM_MEMORY_CUDA_DEVICE;
  CHECK(expect_rejected("electric-field/reject-payload-host-as-device",
                        XTBLOOM_STATUS_INVALID_ARGUMENT) == 0);
  bind_inputs(batch, &inputs, InputLayout::kDevice);
  batch.descriptor.interaction_descriptors.size_bytes += 1u;
  CHECK(expect_rejected("electric-field/reject-descriptor-allocation-overrun",
                        XTBLOOM_STATUS_INVALID_ARGUMENT) == 0);
  bind_inputs(batch, &inputs, InputLayout::kDevice);
  batch.descriptor.interaction_payload.size_bytes += 1u;
  CHECK(expect_rejected("electric-field/reject-payload-allocation-overrun",
                        XTBLOOM_STATUS_INVALID_ARGUMENT) == 0);

  /* Alignment applies to the addressed block, not merely its descriptor
   * offset. cudaMalloc returns aligned storage, so exposing base + 4 with an
   * offset of zero must be rejected before any double load or publication. */
  std::vector<std::uint8_t> misaligned_payload(36u, 0u);
  std::memcpy(misaligned_payload.data() + 4u, batch.interaction_payload.data(), 32u);
  CUDA_CHECK(inputs.interaction_payload_.upload(misaligned_payload));
  bind_inputs(batch, &inputs, InputLayout::kDevice);
  batch.descriptor.interaction_payload.data =
      reinterpret_cast<const void*>(inputs.interaction_payload_.address() + 4u);
  batch.descriptor.interaction_payload.size_bytes = 32u;
  CHECK(expect_rejected("electric-field/reject-device-payload-block-misaligned",
                        XTBLOOM_STATUS_INVALID_ARGUMENT) == 0);
  CUDA_CHECK(inputs.interaction_payload_.upload(batch.interaction_payload));

  /* Content errors deliberately reside on device so structural validation
   * cannot inspect them before the stream-ordered request gate. Run every
   * case through both the synchronous facade and enqueue/wait, then restore
   * the exact valid bytes and consume the preceding strict-WARM checkpoint.
   * This proves rejection is atomic for caller outputs and persistent state. */
  using InteractionMutation = void (*)(PublicBatch&);
  struct DeviceContentCase {
    const char* name;
    xtbloom_status_t expected;
    InteractionMutation mutate;
    bool misaligned_payload_base;
  };
  const DeviceContentCase content_cases[] = {
      {"flags", XTBLOOM_STATUS_INVALID_ARGUMENT,
       [](PublicBatch& value) { value.interactions[0].flags = 1u; }, false},
      {"duplicate", XTBLOOM_STATUS_INVALID_ARGUMENT,
       [](PublicBatch& value) {
         xtbloom_interaction_t duplicate = value.interactions[0];
         duplicate.payload_offset = value.interaction_payload.size();
         value.interactions.push_back(duplicate);
         const std::size_t original_size = value.interaction_payload.size();
         value.interaction_payload.resize(2u * original_size);
         std::memcpy(value.interaction_payload.data() + original_size,
                     value.interaction_payload.data(), original_size);
       },
       false},
      {"unknown-tag", XTBLOOM_STATUS_INVALID_ARGUMENT,
       [](PublicBatch& value) { value.interactions[0].type = INT32_C(0x7fffff); }, false},
      {"none-tag", XTBLOOM_STATUS_INVALID_ARGUMENT,
       [](PublicBatch& value) { value.interactions[0].type = XTBLOOM_INTERACTION_NONE; }, false},
      {"system-index", XTBLOOM_STATUS_INVALID_ARGUMENT,
       [](PublicBatch& value) { value.interactions[0].system_index = 1; }, false},
      {"payload-range", XTBLOOM_STATUS_INVALID_ARGUMENT,
       [](PublicBatch& value) { value.interactions[0].payload_offset = 16u; }, false},
      {"payload-size", XTBLOOM_STATUS_INVALID_ARGUMENT,
       [](PublicBatch& value) { value.interactions[0].payload_size = 16u; }, false},
      {"payload-reserved", XTBLOOM_STATUS_INVALID_ARGUMENT,
       [](PublicBatch& value) {
         const std::int32_t reserved = 1;
         std::memcpy(value.interaction_payload.data() + sizeof(std::int32_t), &reserved,
                     sizeof(reserved));
       },
       false},
      {"payload-nonfinite", XTBLOOM_STATUS_INVALID_ARGUMENT,
       [](PublicBatch& value) {
         const double infinity = std::numeric_limits<double>::infinity();
         std::memcpy(value.interaction_payload.data() + 2u * sizeof(std::int32_t), &infinity,
                     sizeof(infinity));
       },
       false},
      {"payload-version", XTBLOOM_STATUS_INVALID_ARGUMENT,
       [](PublicBatch& value) {
         const std::int32_t bad_version = 2;
         std::memcpy(value.interaction_payload.data(), &bad_version, sizeof(bad_version));
       },
       false},
      {"reserved-tag", XTBLOOM_STATUS_NOT_IMPLEMENTED,
       [](PublicBatch& value) { value.interactions[0].type = XTBLOOM_INTERACTION_ALPB_SOLVATION; },
       false},
      {"payload-base-plus-four", XTBLOOM_STATUS_INVALID_ARGUMENT, [](PublicBatch&) {}, true},
  };
  for (const DeviceContentCase& test : content_cases) {
    for (const bool asynchronous : {false, true}) {
      batch.interactions = valid_interactions;
      batch.interaction_payload = valid_payload;
      test.mutate(batch);
      CUDA_CHECK(inputs.interactions_.upload(batch.interactions));
      std::vector<std::uint8_t> padded_payload;
      if (test.misaligned_payload_base) {
        padded_payload.resize(batch.interaction_payload.size() + 4u, 0u);
        std::memcpy(padded_payload.data() + 4u, batch.interaction_payload.data(),
                    batch.interaction_payload.size());
        CUDA_CHECK(inputs.interaction_payload_.upload(padded_payload));
      } else {
        CUDA_CHECK(inputs.interaction_payload_.upload(batch.interaction_payload));
      }
      bind_inputs(batch, &inputs, InputLayout::kDevice);
      if (test.misaligned_payload_base) {
        batch.descriptor.interaction_payload.data =
            reinterpret_cast<const void*>(inputs.interaction_payload_.address() + 4u);
        batch.descriptor.interaction_payload.size_bytes = batch.interaction_payload.size();
      }

      const std::string scenario = std::string("electric-field/reject-device-") + test.name +
                                   (asynchronous ? "-async" : "-sync");
      if (asynchronous) {
        CHECK(expect_async_rejected(scenario.c_str(), test.expected) == 0);
      } else {
        CHECK(expect_rejected(scenario.c_str(), test.expected) == 0);
      }
      const std::string recovery = scenario + "-retains-warm";
      CHECK(expect_retained_warm(recovery.c_str()) == 0);
    }
  }
  return 0;
}

int verify_input_layout(const PublicBatch& batch, InputLayout layout, bool qmmm);

int test_public_representability_matrix(std::int32_t device, xtbloom_context_t* cpu_context,
                                        const xtbloom_compute_options_t& options) {
  PublicBatch batch = make_representability_batch();
  xtbloom_compute_options_t finite_temperature_options = options;
  finite_temperature_options.flags = XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_ATOMIC_CHARGES;
  finite_temperature_options.electronic_temperature = XTBLOOM_DEFAULT_ELECTRONIC_TEMPERATURE;
  CHECK(finite_temperature_options.electronic_temperature > 0.0);
  const double corner_electrons = 3.0 - batch.molecular_charges[1];
  CHECK(0.5 * corner_electrons == std::nextafter(3.0, 0.0));
  MaterializedResult reference;
  g_scenario = "representability/CPU-reference";
  CHECK(run_cpu_reference(cpu_context, batch, finite_temperature_options, reference) == 0);
  CHECK(reference.statuses.size() == 2u);
  CHECK(reference.statuses[0] == XTBLOOM_STATUS_SUCCESS);
  CHECK(reference.statuses[1] == XTBLOOM_STATUS_SUCCESS);
  CHECK(reference.converged[0] == 1u && reference.converged[1] == 1u);
  CHECK(reference.iterations[1] > 0 &&
        reference.iterations[1] <= finite_temperature_options.max_scc_iterations);
  CHECK(near(reference.energies[1], -1.8322400836158348, 2.0e-12, 2.0e-12));
  for (std::size_t atom = 2u; atom < 5u; ++atom) {
    CHECK(reference.atomic_charges[atom] == -1.0);
  }

  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  DeviceBatchInputs device_inputs;
  CUDA_CHECK(device_inputs.upload_all(batch));
  const std::array<std::pair<InputLayout, ResultLayout>, 3> layouts{{
      {InputLayout::kHost, ResultLayout::kHost},
      {InputLayout::kDevice, ResultLayout::kDevice},
      {InputLayout::kMixed, ResultLayout::kMixed},
  }};
  const std::array<const char*, 3> names{{"host", "device", "mixed"}};
  for (std::size_t index = 0u; index < layouts.size(); ++index) {
    std::string scenario = std::string("representability/") + names[index];
    g_scenario = scenario.c_str();
    const auto [input_layout, result_layout] = layouts[index];
    bind_inputs(batch, input_layout == InputLayout::kHost ? nullptr : &device_inputs, input_layout);
    if (input_layout != InputLayout::kHost) {
      CHECK(verify_input_layout(batch, input_layout, false) == 0);
    }
    ResultOwner owner;
    CUDA_CHECK(owner.bind(batch, result_layout, finite_temperature_options.flags));
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &finite_temperature_options,
                          &owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult actual;
    CUDA_CHECK(owner.materialize(actual));
    CHECK(compare_result(owner, actual, reference, finite_temperature_options) == 0);
    CHECK(actual.statuses[0] == XTBLOOM_STATUS_SUCCESS);
    CHECK(actual.statuses[1] == XTBLOOM_STATUS_SUCCESS);
    CHECK(actual.converged[0] == 1u && actual.converged[1] == 1u);
    CHECK(actual.iterations[1] > 0 &&
          actual.iterations[1] <= finite_temperature_options.max_scc_iterations);
    for (std::size_t atom = 2u; atom < 5u; ++atom) {
      CHECK(near(actual.atomic_charges[atom], -1.0, 2.0e-12, 2.0e-12));
    }
  }
  return 0;
}

int expect_strict_warm_rejection(xtbloom_context_t* context, PublicBatch& batch,
                                 const xtbloom_compute_options_t& options, ResultLayout layout) {
  bind_inputs(batch, nullptr, InputLayout::kHost);
  ResultOwner result;
  CUDA_CHECK(result.bind(batch, layout, options.flags));
  CHECK(xtbloom_compute(context, &batch.descriptor, &options, &result.descriptor) ==
        XTBLOOM_STATUS_INVALID_ARGUMENT);
  bool unchanged = false;
  CUDA_CHECK(result.unchanged(unchanged));
  CHECK(unchanged);
  bool guards = false;
  CUDA_CHECK(result.guards_intact(guards));
  CHECK(guards);
  return 0;
}

/* Native XYZ periodic GFN2 currently runs through the validated CPU periodic
 * evaluator bridge.  This end-to-end test proves that the bridge is reachable
 * only after CUDA cell validation, accepts host/device/mixed descriptors and
 * result buffers, preserves the CPU numerical contract, and keeps strict WARM
 * and fixed-plan semantics.  Asynchronous native periodic requests use the
 * same CPU reference bridge on a worker and retain the nonblocking completion
 * contract until CUDA-native Ewald/multipole kernels replace that bridge. */
int test_native_periodic_cuda_bridge(std::int32_t device, xtbloom_context_t* cpu_context) {
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  PublicBatch batch;
  CHECK(make_fixture_batch(2u, false, batch) == 0);
  const std::vector<double> cells{
      8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0, 8.5, 0.0, 0.0, 0.25, 8.25, 0.0, -0.15, 0.2, 8.75,
  };
  const std::vector<std::int32_t> axes{XTBLOOM_PERIODIC_AXES_XYZ, XTBLOOM_PERIODIC_AXES_XYZ};
  batch.cell_matrices = cells;
  batch.periodic_axes = axes;
  batch.bind();
  batch.descriptor.cell_matrices = host_input(cells);
  batch.descriptor.periodic_axes = host_input(axes);
  xtbloom_compute_options_t options = make_compute_options();

  /* A malformed strain outlet must be rejected by the descriptor gate before
   * the CPU bridge runs.  In particular, publication is multi-buffer and a
   * late check in publish_result would otherwise leave earlier energy/force
   * slices modified when the strain copy fails. */
  xtbloom_compute_options_t malformed_strain_options = options;
  malformed_strain_options.flags |= XTBLOOM_COMPUTE_STRAIN_DERIVATIVES;
  ResultOwner malformed_strain_result;
  CUDA_CHECK(
      malformed_strain_result.bind(batch, ResultLayout::kHost, malformed_strain_options.flags));
  malformed_strain_result.descriptor.strain_derivatives = xtbloom_buffer_t{};
  g_scenario = "native-periodic-bridge/malformed-strain-output";
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &malformed_strain_options,
                        &malformed_strain_result.descriptor) == XTBLOOM_STATUS_INVALID_ARGUMENT);
  bool malformed_unchanged = false;
  CUDA_CHECK(malformed_strain_result.unchanged(malformed_unchanged));
  CHECK(malformed_unchanged);
  CHECK(malformed_strain_result.descriptor.flags == kResultFlagsCanary);

  MaterializedResult reference;
  g_scenario = "native-periodic-bridge/CPU-reference-fresh";
  CHECK(run_cpu_reference(cpu_context, batch, options, reference) == 0);

  DeviceBatchInputs device_inputs;
  CUDA_CHECK(device_inputs.upload_all(batch));
  DeviceInputArray<double> device_cells;
  DeviceInputArray<std::int32_t> device_axes;
  CUDA_CHECK(device_cells.upload(cells));
  CUDA_CHECK(device_axes.upload(axes));

  const std::array<std::pair<InputLayout, ResultLayout>, 3> layouts{{
      {InputLayout::kHost, ResultLayout::kHost},
      {InputLayout::kDevice, ResultLayout::kDevice},
      {InputLayout::kMixed, ResultLayout::kMixed},
  }};
  const std::array<const char*, 3> names{{"host", "device", "mixed"}};
  for (std::size_t index = 0u; index < layouts.size(); ++index) {
    const auto [input_layout, result_layout] = layouts[index];
    std::string scenario = std::string("native-periodic-bridge/") + names[index] + "-fresh";
    g_scenario = scenario.c_str();
    bind_inputs(batch, &device_inputs, input_layout);
    if (input_layout == InputLayout::kHost) {
      batch.descriptor.cell_matrices = host_input(cells);
      batch.descriptor.periodic_axes = host_input(axes);
    } else if (input_layout == InputLayout::kDevice) {
      batch.descriptor.cell_matrices = device_cells.descriptor();
      batch.descriptor.periodic_axes = device_axes.descriptor();
    } else {
      batch.descriptor.cell_matrices = device_cells.descriptor();
      batch.descriptor.periodic_axes = host_input(axes);
    }
    ResultOwner result;
    CUDA_CHECK(result.bind(batch, result_layout, options.flags));
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &result.descriptor) ==
          XTBLOOM_STATUS_SUCCESS);
    MaterializedResult actual;
    CUDA_CHECK(result.materialize(actual));
    CHECK(compare_result(result, actual, reference, options) == 0);
  }

  /* The ABI-v3 strain outlet is a native-cell property, not a molecular
   * fallback.  Exercise all three input/result placements against an
   * independent CPU call so a bridge that forgets the size-gated suffix (or
   * publishes only the primary result fields) cannot pass the periodic smoke
   * test. */
  xtbloom_compute_options_t strain_options = options;
  strain_options.flags |= XTBLOOM_COMPUTE_STRAIN_DERIVATIVES;
  bind_inputs(batch, nullptr, InputLayout::kHost);
  batch.descriptor.cell_matrices = host_input(cells);
  batch.descriptor.periodic_axes = host_input(axes);
  MaterializedResult strain_reference;
  g_scenario = "native-periodic-bridge/CPU-reference-strain";
  CHECK(run_cpu_reference(cpu_context, batch, strain_options, strain_reference) == 0);
  CHECK(strain_reference.strain_derivatives.size() == 18u);
  for (std::size_t index = 0u; index < layouts.size(); ++index) {
    const auto [input_layout, result_layout] = layouts[index];
    std::string scenario = std::string("native-periodic-bridge/") + names[index] + "-strain";
    g_scenario = scenario.c_str();
    bind_inputs(batch, &device_inputs, input_layout);
    if (input_layout == InputLayout::kHost) {
      batch.descriptor.cell_matrices = host_input(cells);
      batch.descriptor.periodic_axes = host_input(axes);
    } else if (input_layout == InputLayout::kDevice) {
      batch.descriptor.cell_matrices = device_cells.descriptor();
      batch.descriptor.periodic_axes = device_axes.descriptor();
    } else {
      batch.descriptor.cell_matrices = device_cells.descriptor();
      batch.descriptor.periodic_axes = host_input(axes);
    }
    ResultOwner result;
    CUDA_CHECK(result.bind(batch, result_layout, strain_options.flags));
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &strain_options, &result.descriptor) ==
          XTBLOOM_STATUS_SUCCESS);
    CHECK((result.descriptor.flags & XTBLOOM_RESULT_STRAIN_DERIVATIVES) != 0u);
    MaterializedResult actual;
    CUDA_CHECK(result.materialize(actual));
    CHECK(compare_result(result, actual, strain_reference, strain_options) == 0);
  }

  /* The CPU reference context is shared by the surrounding public tests, and
   * the strain comparison above intentionally uses a different requested-
   * property identity.  Seed the exact non-strain identity immediately before
   * the WARM comparison so strict WARM tests the geometry epoch transition,
   * rather than accidentally exercising the documented identity rejection. */
  MaterializedResult warm_seed;
  g_scenario = "native-periodic-bridge/CPU-reference-warm-seed";
  CHECK(run_cpu_reference(cpu_context, batch, options, warm_seed) == 0);

  /* A plan-created fixed topology uses the same synchronous bridge and must
   * retain the ordinary plan identity/publication contract. */
  g_scenario = "native-periodic-bridge/plan-sync";
  bind_inputs(batch, nullptr, InputLayout::kHost);
  batch.descriptor.cell_matrices = host_input(cells);
  batch.descriptor.periodic_axes = host_input(axes);
  xtbloom_plan_t* raw_plan = nullptr;
  CHECK(xtbloom_plan_create(context.get(), &batch.descriptor, &options, &raw_plan) ==
        XTBLOOM_STATUS_SUCCESS);
  const std::unique_ptr<xtbloom_plan_t, void (*)(xtbloom_plan_t*)> plan(raw_plan,
                                                                        xtbloom_plan_destroy);
  ResultOwner plan_result;
  CUDA_CHECK(plan_result.bind(batch, ResultLayout::kHost, options.flags));
  CHECK(xtbloom_plan_compute(plan.get(), &batch.descriptor, &options, &plan_result.descriptor) ==
        XTBLOOM_STATUS_SUCCESS);
  MaterializedResult plan_actual;
  CUDA_CHECK(plan_result.materialize(plan_actual));
  CHECK(compare_result(plan_result, plan_actual, reference, options) == 0);

  /* Plan-owned native periodic execution must expose the size-gated strain
   * suffix as well; this follows the same CPU bridge but exercises the plan
   * admission path rather than the context convenience cache. */
  g_scenario = "native-periodic-bridge/plan-strain-sync";
  xtbloom_plan_t* raw_strain_plan = nullptr;
  CHECK(xtbloom_plan_create(context.get(), &batch.descriptor, &strain_options, &raw_strain_plan) ==
        XTBLOOM_STATUS_SUCCESS);
  const std::unique_ptr<xtbloom_plan_t, void (*)(xtbloom_plan_t*)> strain_plan(
      raw_strain_plan, xtbloom_plan_destroy);
  ResultOwner strain_plan_result;
  CUDA_CHECK(strain_plan_result.bind(batch, ResultLayout::kMixed, strain_options.flags));
  CHECK(xtbloom_plan_compute(strain_plan.get(), &batch.descriptor, &strain_options,
                             &strain_plan_result.descriptor) == XTBLOOM_STATUS_SUCCESS);
  CHECK((strain_plan_result.descriptor.flags & XTBLOOM_RESULT_STRAIN_DERIVATIVES) != 0u);
  MaterializedResult strain_plan_actual;
  CUDA_CHECK(strain_plan_result.materialize(strain_plan_actual));
  CHECK(compare_result(strain_plan_result, strain_plan_actual, strain_reference, strain_options) ==
        0);

  /* A fixed native-periodic plan also uses the worker bridge, but must retain
   * the plan's immutable cell/topology identity while the request is pending. */
  g_scenario = "native-periodic-bridge/plan-async";
  ResultOwner plan_async_result;
  CUDA_CHECK(plan_async_result.bind(batch, ResultLayout::kHost, options.flags));
  xtbloom_request_t* raw_plan_request = nullptr;
  CHECK(xtbloom_request_create(context.get(), &raw_plan_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle plan_request(raw_plan_request);
  CHECK(xtbloom_plan_compute_enqueue(plan.get(), &batch.descriptor, &options,
                                     &plan_async_result.descriptor,
                                     plan_request.get()) == XTBLOOM_STATUS_SUCCESS);
  xtbloom_request_info_t plan_async_info{};
  CHECK(xtbloom_request_info_init(&plan_async_info, sizeof(plan_async_info)) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(plan_request.get(), &plan_async_info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(plan_async_info.state == XTBLOOM_REQUEST_COMPLETE);
  CHECK(plan_async_info.completion_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(plan_async_info.result_flags == 0u);
  MaterializedResult plan_async_actual;
  CUDA_CHECK(plan_async_result.materialize(plan_async_actual));
  plan_async_actual.flags = plan_async_info.result_flags;
  CHECK(compare_result(plan_async_result, plan_async_actual, reference, options) == 0);
  CHECK(plan_async_result.descriptor.flags == kResultFlagsCanary);

  /* Plan-owned CUDA caches are intentionally independent from the context
   * convenience cache.  Re-seed the context cache with the same property
   * identity before exercising its strict WARM geometry transition; otherwise
   * the preceding strain call would correctly invalidate that identity. */
  g_scenario = "native-periodic-bridge/context-fresh-reseed";
  ResultOwner context_seed_result;
  CUDA_CHECK(context_seed_result.bind(batch, ResultLayout::kHost, options.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options,
                        &context_seed_result.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult context_seed_actual;
  CUDA_CHECK(context_seed_result.materialize(context_seed_actual));
  CHECK(compare_result(context_seed_result, context_seed_actual, reference, options) == 0);

  /* Geometry changes are valid WARM inputs and are compared against an
   * independent CPU WARM call. */
  batch.positions[0] += 0.003;
  batch.positions[3] -= 0.003;
  bind_inputs(batch, nullptr, InputLayout::kHost);
  batch.descriptor.cell_matrices = host_input(cells);
  batch.descriptor.periodic_axes = host_input(axes);
  xtbloom_compute_options_t warm_options = options;
  warm_options.scc_start_mode = XTBLOOM_SCC_START_WARM;
  MaterializedResult warm_reference;
  g_scenario = "native-periodic-bridge/CPU-reference-warm";
  CHECK(run_cpu_reference(cpu_context, batch, warm_options, warm_reference) == 0);
  g_scenario = "native-periodic-bridge/host-warm";
  ResultOwner warm_result;
  CUDA_CHECK(warm_result.bind(batch, ResultLayout::kHost, warm_options.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &warm_options, &warm_result.descriptor) ==
        XTBLOOM_STATUS_SUCCESS);
  MaterializedResult warm_actual;
  CUDA_CHECK(warm_result.materialize(warm_actual));
  CHECK(compare_result(warm_result, warm_actual, warm_reference, warm_options) == 0);

  /* Cell identity is fixed topology. A changed cell must reject strict WARM
   * atomically rather than silently rebuilding or falling back to FRESH. */
  std::vector<double> changed_cells = cells;
  changed_cells[0] += 0.2;
  bind_inputs(batch, nullptr, InputLayout::kHost);
  batch.descriptor.cell_matrices = host_input(changed_cells);
  batch.descriptor.periodic_axes = host_input(axes);
  g_scenario = "native-periodic-bridge/warm-cell-mismatch";
  ResultOwner changed_cell_result;
  CUDA_CHECK(changed_cell_result.bind(batch, ResultLayout::kMixed, warm_options.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &warm_options,
                        &changed_cell_result.descriptor) == XTBLOOM_STATUS_INVALID_ARGUMENT);
  bool unchanged = false;
  CUDA_CHECK(changed_cell_result.unchanged(unchanged));
  CHECK(unchanged);

  /* Context enqueue runs the validated periodic bridge on a worker. Enqueue
   * must not run the CPU evaluator on the caller thread; completion publishes
   * the same result as the independent CPU reference above. */
  bind_inputs(batch, nullptr, InputLayout::kHost);
  batch.descriptor.cell_matrices = host_input(cells);
  batch.descriptor.periodic_axes = host_input(axes);
  MaterializedResult async_reference;
  g_scenario = "native-periodic-bridge/CPU-reference-async";
  CHECK(run_cpu_reference(cpu_context, batch, options, async_reference) == 0);
  g_scenario = "native-periodic-bridge/async-refusal";
  ResultOwner async_result;
  CUDA_CHECK(async_result.bind(batch, ResultLayout::kHost, options.flags));
  xtbloom_request_t* raw_request = nullptr;
  CHECK(xtbloom_request_create(context.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle request(raw_request);
  /* Valid XYZ descriptors are admitted without synchronous CPU evaluation.
   * The request completion carries the bridge status and publishes all
   * requested host outputs before becoming COMPLETE. */
  CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &options,
                                &async_result.descriptor, request.get()) == XTBLOOM_STATUS_SUCCESS);
  xtbloom_request_info_t async_info{};
  CHECK(xtbloom_request_info_init(&async_info, sizeof(async_info)) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(request.get(), &async_info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(async_info.state == XTBLOOM_REQUEST_COMPLETE);
  CHECK(async_info.completion_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(async_info.result_flags == 0u);
  MaterializedResult async_actual;
  CUDA_CHECK(async_result.materialize(async_actual));
  async_actual.flags = async_info.result_flags;
  CHECK(compare_result(async_result, async_actual, async_reference, options) == 0);
  CHECK(async_result.descriptor.flags == kResultFlagsCanary);

  /* Device and mixed result destinations exercise the bridge's final
   * host-to-device publication as well as the host-only route. */
  const std::array<std::pair<ResultLayout, const char*>, 2> async_result_layouts{{
      {ResultLayout::kDevice, "device"},
      {ResultLayout::kMixed, "mixed"},
  }};
  for (const auto [layout, name] : async_result_layouts) {
    std::string scenario = std::string("native-periodic-bridge/async-") + name;
    g_scenario = scenario.c_str();
    ResultOwner layout_result;
    CUDA_CHECK(layout_result.bind(batch, layout, options.flags));
    xtbloom_request_t* raw_layout_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_layout_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle layout_request(raw_layout_request);
    CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &options,
                                  &layout_result.descriptor,
                                  layout_request.get()) == XTBLOOM_STATUS_SUCCESS);
    xtbloom_request_info_t layout_info{};
    CHECK(xtbloom_request_info_init(&layout_info, sizeof(layout_info)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(layout_request.get(), &layout_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(layout_info.state == XTBLOOM_REQUEST_COMPLETE);
    CHECK(layout_info.completion_status == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult layout_actual;
    CUDA_CHECK(layout_result.materialize(layout_actual));
    layout_actual.flags = layout_info.result_flags;
    CHECK(compare_result(layout_result, layout_actual, async_reference, options) == 0);
    CHECK(layout_result.descriptor.flags == kResultFlagsCanary);
  }

  /* Asynchronous publication must carry the same suffix flag as the
   * synchronous bridge.  The request metadata is the only completion channel
   * available before a caller materializes device results, so losing this bit
   * would make a successful strain computation indistinguishable from a
   * legacy result. */
  g_scenario = "native-periodic-bridge/async-strain-flags";
  ResultOwner async_strain_result;
  CUDA_CHECK(async_strain_result.bind(batch, ResultLayout::kHost, strain_options.flags));
  xtbloom_request_t* raw_strain_request = nullptr;
  CHECK(xtbloom_request_create(context.get(), &raw_strain_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle strain_request(raw_strain_request);
  CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &strain_options,
                                &async_strain_result.descriptor,
                                strain_request.get()) == XTBLOOM_STATUS_SUCCESS);
  xtbloom_request_info_t strain_info{};
  CHECK(xtbloom_request_info_init(&strain_info, sizeof(strain_info)) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(strain_request.get(), &strain_info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(strain_info.completion_status == XTBLOOM_STATUS_SUCCESS);
  CHECK((strain_info.result_flags & XTBLOOM_RESULT_STRAIN_DERIVATIVES) != 0u);
  CHECK(async_strain_result.descriptor.flags == kResultFlagsCanary);

  /* Caller-owned HOST input buffers and descriptor structs may be mutated or
   * destroyed immediately after enqueue returns, and nonblocking query probes
   * must not stall or mutate const result descriptors.  Compute the strain
   * reference on the post-displacement geometry currently held in `batch`. */
  bind_inputs(batch, nullptr, InputLayout::kHost);
  batch.descriptor.cell_matrices = host_input(cells);
  batch.descriptor.periodic_axes = host_input(axes);
  MaterializedResult ephemeral_strain_reference;
  g_scenario = "native-periodic-bridge/CPU-reference-ephemeral-strain";
  CHECK(run_cpu_reference(cpu_context, batch, strain_options, ephemeral_strain_reference) == 0);
  g_scenario = "native-periodic-bridge/async-host-snapshot-and-const-result";
  ResultOwner ephemeral_strain_result;
  CUDA_CHECK(ephemeral_strain_result.bind(batch, ResultLayout::kHost, strain_options.flags));
  xtbloom_request_t* raw_ephemeral_request = nullptr;
  CHECK(xtbloom_request_create(context.get(), &raw_ephemeral_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle ephemeral_request(raw_ephemeral_request);
  {
    PublicBatch ephemeral_batch = batch;
    std::vector<double> ephemeral_cells = cells;
    std::vector<std::int32_t> ephemeral_axes = axes;
    bind_inputs(ephemeral_batch, nullptr, InputLayout::kHost);
    ephemeral_batch.descriptor.cell_matrices = host_input(ephemeral_cells);
    ephemeral_batch.descriptor.periodic_axes = host_input(ephemeral_axes);
    const xtbloom_compute_options_t ephemeral_options = strain_options;
    const xtbloom_batch_result_t ephemeral_result_descriptor = ephemeral_strain_result.descriptor;
    CHECK(xtbloom_compute_enqueue(context.get(), &ephemeral_batch.descriptor, &ephemeral_options,
                                  &ephemeral_result_descriptor,
                                  ephemeral_request.get()) == XTBLOOM_STATUS_SUCCESS);
    CHECK(ephemeral_result_descriptor.flags == kResultFlagsCanary);
    std::fill(ephemeral_batch.positions.begin(), ephemeral_batch.positions.end(),
              std::numeric_limits<double>::quiet_NaN());
    std::fill(ephemeral_cells.begin(), ephemeral_cells.end(),
              std::numeric_limits<double>::quiet_NaN());
    std::fill(ephemeral_axes.begin(), ephemeral_axes.end(), -99);
    std::fill(ephemeral_batch.atom_offsets.begin(), ephemeral_batch.atom_offsets.end(), -1);
    std::fill(ephemeral_batch.atomic_numbers.begin(), ephemeral_batch.atomic_numbers.end(), -1);
  }
  for (;;) {
    xtbloom_request_info_t probe_info{};
    CHECK(xtbloom_request_info_init(&probe_info, sizeof(probe_info)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_query(ephemeral_request.get(), &probe_info) == XTBLOOM_STATUS_SUCCESS);
    if (probe_info.state == XTBLOOM_REQUEST_COMPLETE) {
      CHECK(probe_info.completion_status == XTBLOOM_STATUS_SUCCESS);
      CHECK((probe_info.result_flags & XTBLOOM_RESULT_STRAIN_DERIVATIVES) != 0u);
      break;
    }
    CHECK(probe_info.state == XTBLOOM_REQUEST_PENDING);
    std::this_thread::yield();
  }
  xtbloom_request_info_t ephemeral_info{};
  CHECK(xtbloom_request_info_init(&ephemeral_info, sizeof(ephemeral_info)) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(ephemeral_request.get(), &ephemeral_info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(ephemeral_info.state == XTBLOOM_REQUEST_COMPLETE);
  CHECK(ephemeral_info.completion_status == XTBLOOM_STATUS_SUCCESS);
  CHECK((ephemeral_info.result_flags & XTBLOOM_RESULT_STRAIN_DERIVATIVES) != 0u);
  CHECK(ephemeral_strain_result.descriptor.flags == kResultFlagsCanary);
  MaterializedResult ephemeral_actual;
  CUDA_CHECK(ephemeral_strain_result.materialize(ephemeral_actual));
  ephemeral_actual.flags = ephemeral_info.result_flags;
  CHECK(compare_result(ephemeral_strain_result, ephemeral_actual, ephemeral_strain_reference,
                       strain_options) == 0);
  return 0;
}

/* Comprehensive GPU-native periodic GFN2 parity, finite-difference, peer
 * failure, and runtime-semantics suite (issue #478). */
int test_native_periodic_cuda_parity_and_semantics(std::int32_t device,
                                                   xtbloom_context_t* cpu_context,
                                                   bool sanitizer_mode = false) {
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  xtbloom_compute_options_t strain_options = make_compute_options();
  strain_options.flags |= XTBLOOM_COMPUTE_STRAIN_DERIVATIVES;
  strain_options.max_scc_iterations = 60;

  const auto make_periodic_water_singleton = [](const std::vector<double>& cell) {
    PublicBatch b;
    b.atom_offsets = {0, 3};
    b.atomic_numbers = {8, 1, 1};
    b.positions = {2.10, 2.40, 2.70, 3.53233673, 2.45, 3.81003652, 0.66766327, 2.35, 3.81003652};
    b.molecular_charges = {0.0};
    b.unpaired_electrons = {0};
    b.cell_matrices = cell;
    b.periodic_axes = {XTBLOOM_PERIODIC_AXES_XYZ};
    b.bind();
    return b;
  };

  /* 1. Singleton and 2-system homogeneous periodic batches (host/device/mixed). */
  const std::vector<double> skew_cell{
      9.5, 0.25, 0.0, 0.15, 10.0, 0.0, -0.20, 0.30, 10.5,
  };
  {
    PublicBatch singleton = make_periodic_water_singleton(skew_cell);
    MaterializedResult cpu_ref;
    g_scenario = "native-periodic-478/singleton-cpu";
    CHECK(run_cpu_reference(cpu_context, singleton, strain_options, cpu_ref) == 0);
    DeviceBatchInputs d_in;
    CUDA_CHECK(d_in.upload_all(singleton));
    DeviceInputArray<double> d_cell;
    DeviceInputArray<std::int32_t> d_axes;
    CUDA_CHECK(d_cell.upload(singleton.cell_matrices));
    CUDA_CHECK(d_axes.upload(singleton.periodic_axes));
    const std::array<std::pair<InputLayout, ResultLayout>, 3> layouts{{
        {InputLayout::kHost, ResultLayout::kHost},
        {InputLayout::kDevice, ResultLayout::kDevice},
        {InputLayout::kMixed, ResultLayout::kMixed},
    }};
    for (std::size_t idx = sanitizer_mode ? 2u : 0u; idx < layouts.size(); ++idx) {
      g_scenario = "native-periodic-478/singleton-cuda";
      bind_inputs(singleton, &d_in, layouts[idx].first);
      if (layouts[idx].first == InputLayout::kHost) {
        singleton.descriptor.cell_matrices = host_input(singleton.cell_matrices);
        singleton.descriptor.periodic_axes = host_input(singleton.periodic_axes);
      } else if (layouts[idx].first == InputLayout::kDevice) {
        singleton.descriptor.cell_matrices = d_cell.descriptor();
        singleton.descriptor.periodic_axes = d_axes.descriptor();
      } else {
        singleton.descriptor.cell_matrices = d_cell.descriptor();
        singleton.descriptor.periodic_axes = host_input(singleton.periodic_axes);
      }
      ResultOwner res;
      CUDA_CHECK(res.bind(singleton, layouts[idx].second, strain_options.flags));
      CHECK(xtbloom_compute(context.get(), &singleton.descriptor, &strain_options,
                            &res.descriptor) == XTBLOOM_STATUS_SUCCESS);
      CHECK((res.descriptor.flags & XTBLOOM_RESULT_STRAIN_DERIVATIVES) != 0u);
      MaterializedResult actual;
      CUDA_CHECK(res.materialize(actual));
      CHECK(compare_result(res, actual, cpu_ref, strain_options) == 0);
    }
  }
  if (!sanitizer_mode) {
    PublicBatch homogeneous;
    homogeneous.atom_offsets = {0, 3, 6};
    homogeneous.atomic_numbers = {8, 1, 1, 8, 1, 1};
    homogeneous.positions = {
        2.10, 2.40, 2.70, 3.53, 2.45, 3.81, 0.67, 2.35, 3.81,
        2.20, 2.50, 2.60, 3.60, 2.52, 3.74, 0.72, 2.41, 3.78,
    };
    homogeneous.molecular_charges = {0.0, 0.0};
    homogeneous.unpaired_electrons = {0, 0};
    homogeneous.cell_matrices = skew_cell;
    homogeneous.cell_matrices.insert(homogeneous.cell_matrices.end(), skew_cell.begin(),
                                     skew_cell.end());
    homogeneous.periodic_axes = {XTBLOOM_PERIODIC_AXES_XYZ, XTBLOOM_PERIODIC_AXES_XYZ};
    homogeneous.bind();
    MaterializedResult cpu_ref;
    g_scenario = "native-periodic-478/homogeneous-cpu";
    CHECK(run_cpu_reference(cpu_context, homogeneous, strain_options, cpu_ref) == 0);
    ResultOwner res;
    CUDA_CHECK(res.bind(homogeneous, ResultLayout::kMixed, strain_options.flags));
    g_scenario = "native-periodic-478/homogeneous-cuda";
    CHECK(xtbloom_compute(context.get(), &homogeneous.descriptor, &strain_options,
                          &res.descriptor) == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult actual;
    CUDA_CHECK(res.materialize(actual));
    CHECK(compare_result(res, actual, cpu_ref, strain_options) == 0);
  }

  /* 2. Unrestricted (spin_channels=2) periodic OH radical: sync + async. */
  {
    PublicBatch radical;
    radical.atom_offsets = {0, 2};
    radical.atomic_numbers = {8, 1};
    radical.positions = {1.50, 1.80, 2.10, 1.50, 1.80, 3.93};
    radical.molecular_charges = {0.0};
    radical.unpaired_electrons = {1};
    radical.spin_channels = {2};
    radical.cell_matrices = {10.2, 0.0, 0.0, 0.15, 10.6, 0.0, -0.10, 0.20, 11.1};
    radical.periodic_axes = {XTBLOOM_PERIODIC_AXES_XYZ};
    radical.bind();
    MaterializedResult cpu_ref;
    g_scenario = "native-periodic-478/unrestricted-oh-cpu";
    CHECK(run_cpu_reference(cpu_context, radical, strain_options, cpu_ref) == 0);

    DeviceBatchInputs d_in;
    CUDA_CHECK(d_in.upload_all(radical));
    DeviceInputArray<double> d_cell;
    DeviceInputArray<std::int32_t> d_axes;
    CUDA_CHECK(d_cell.upload(radical.cell_matrices));
    CUDA_CHECK(d_axes.upload(radical.periodic_axes));
    const std::array<std::pair<InputLayout, ResultLayout>, 2> modes{{
        {InputLayout::kHost, ResultLayout::kHost},
        {InputLayout::kDevice, ResultLayout::kDevice},
    }};
    for (std::size_t idx = sanitizer_mode ? 1u : 0u; idx < modes.size(); ++idx) {
      const InputLayout in_layout = modes[idx].first;
      const ResultLayout out_layout = modes[idx].second;
      g_scenario = "native-periodic-478/unrestricted-oh-sync";
      bind_inputs(radical, &d_in, in_layout);
      radical.descriptor.cell_matrices =
          in_layout == InputLayout::kHost ? host_input(radical.cell_matrices) : d_cell.descriptor();
      radical.descriptor.periodic_axes =
          in_layout == InputLayout::kHost ? host_input(radical.periodic_axes) : d_axes.descriptor();
      ResultOwner res;
      CUDA_CHECK(res.bind(radical, out_layout, strain_options.flags));
      CHECK(xtbloom_compute(context.get(), &radical.descriptor, &strain_options, &res.descriptor) ==
            XTBLOOM_STATUS_SUCCESS);
      CHECK((res.descriptor.flags & XTBLOOM_RESULT_STRAIN_DERIVATIVES) != 0u);
      MaterializedResult actual;
      CUDA_CHECK(res.materialize(actual));
      CHECK(compare_result(res, actual, cpu_ref, strain_options) == 0);
    }

    g_scenario = "native-periodic-478/unrestricted-oh-async";
    bind_inputs(radical, &d_in, InputLayout::kMixed);
    radical.descriptor.cell_matrices = d_cell.descriptor();
    radical.descriptor.periodic_axes = host_input(radical.periodic_axes);
    ResultOwner async_res;
    CUDA_CHECK(async_res.bind(radical, ResultLayout::kMixed, strain_options.flags));
    xtbloom_request_t* raw_req = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_req) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle req(raw_req);
    CHECK(xtbloom_compute_enqueue(context.get(), &radical.descriptor, &strain_options,
                                  &async_res.descriptor, req.get()) == XTBLOOM_STATUS_SUCCESS);
    xtbloom_request_info_t info{};
    CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(req.get(), &info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
    CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
    CHECK((info.result_flags & XTBLOOM_RESULT_STRAIN_DERIVATIVES) != 0u);
    MaterializedResult async_actual;
    CUDA_CHECK(async_res.materialize(async_actual));
    async_actual.flags = info.result_flags;
    CHECK(compare_result(async_res, async_actual, cpu_ref, strain_options) == 0);
  }

  /* 3. Peer-local SCC failure isolation and complete quiet-NaN publication
   * including all 9 strain_derivatives elements of the failed peer. */
  {
    PublicBatch ragged_fail;
    ragged_fail.atom_offsets = {0, 1, 4};
    ragged_fail.atomic_numbers = {10, 8, 1, 1};
    ragged_fail.positions = {
        1.0, 1.0, 1.0, 2.10, 2.40, 2.70, 3.53233673, 2.45, 3.81003652, 0.66766327, 2.35, 3.81003652,
    };
    ragged_fail.molecular_charges = {0.0, 0.0};
    ragged_fail.unpaired_electrons = {0, 0};
    ragged_fail.cell_matrices = {
        12.0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 12.0,
        10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0,
    };
    ragged_fail.periodic_axes = {XTBLOOM_PERIODIC_AXES_XYZ, XTBLOOM_PERIODIC_AXES_XYZ};
    ragged_fail.bind();

    xtbloom_compute_options_t fail_opts = strain_options;
    fail_opts.max_scc_iterations = 2;
    ResultOwner cpu_fail_owner;
    CUDA_CHECK(cpu_fail_owner.bind(ragged_fail, ResultLayout::kHost, fail_opts.flags));
    g_scenario = "native-periodic-478/peer-failure-cpu";
    CHECK(xtbloom_compute(cpu_context, &ragged_fail.descriptor, &fail_opts,
                          &cpu_fail_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult cpu_fail_ref;
    CUDA_CHECK(cpu_fail_owner.materialize(cpu_fail_ref));
    CHECK(cpu_fail_ref.statuses[0] == XTBLOOM_STATUS_SUCCESS);
    CHECK(cpu_fail_ref.statuses[1] == XTBLOOM_STATUS_SCC_NOT_CONVERGED);

    const std::vector<ResultLayout> fail_layouts =
        sanitizer_mode ? std::vector<ResultLayout>{ResultLayout::kDevice}
                       : std::vector<ResultLayout>{ResultLayout::kHost, ResultLayout::kDevice};
    for (const ResultLayout out_layout : fail_layouts) {
      g_scenario = "native-periodic-478/peer-failure-nan-strain";
      ResultOwner fail_res;
      CUDA_CHECK(fail_res.bind(ragged_fail, out_layout, fail_opts.flags));
      CHECK(xtbloom_compute(context.get(), &ragged_fail.descriptor, &fail_opts,
                            &fail_res.descriptor) == XTBLOOM_STATUS_SUCCESS);
      CHECK((fail_res.descriptor.flags & XTBLOOM_RESULT_STRAIN_DERIVATIVES) != 0u);
      MaterializedResult actual;
      CUDA_CHECK(fail_res.materialize(actual));
      CHECK(actual.statuses[0] == XTBLOOM_STATUS_SUCCESS);
      CHECK(actual.converged[0] == 1u);
      CHECK(actual.statuses[1] == XTBLOOM_STATUS_SCC_NOT_CONVERGED);
      CHECK(actual.converged[1] == 0u);
      CHECK(std::fabs(actual.energies[0] - cpu_fail_ref.energies[0]) <= 1.0e-10);
      for (std::size_t k = 0u; k < 3u; ++k) {
        CHECK(std::fabs(actual.forces[k] - cpu_fail_ref.forces[k]) <= 1.0e-8);
      }
      for (std::size_t k = 0u; k < 9u; ++k) {
        CHECK(std::fabs(actual.strain_derivatives[k] - cpu_fail_ref.strain_derivatives[k]) <=
              1.0e-8);
      }
      /* Failed peer slices must be completely filled with quiet NaNs. */
      CHECK(std::isnan(actual.energies[1]));
      for (std::size_t k = 3u; k < 12u; ++k) CHECK(std::isnan(actual.forces[k]));
      for (std::size_t k = 1u; k < 4u; ++k) CHECK(std::isnan(actual.atomic_charges[k]));
      for (std::size_t k = 9u; k < 18u; ++k) CHECK(std::isnan(actual.strain_derivatives[k]));
    }
  }

  /* 4. Stream-capture rejection and caller CUDA device restoration. */
  {
    PublicBatch cap_batch = make_periodic_water_singleton(skew_cell);
    ResultOwner cap_res;
    CUDA_CHECK(cap_res.bind(cap_batch, ResultLayout::kHost, strain_options.flags));
    g_scenario = "native-periodic-478/stream-capture-rejection";
    CUDA_CHECK(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
    const xtbloom_status_t cap_status =
        xtbloom_compute(context.get(), &cap_batch.descriptor, &strain_options, &cap_res.descriptor);
    cudaGraph_t captured = nullptr;
    (void)cudaStreamEndCapture(stream.get(), &captured);
    if (captured != nullptr) (void)cudaGraphDestroy(captured);
    CHECK(cap_status == XTBLOOM_STATUS_NOT_SUPPORTED);
    bool unchanged = false;
    CUDA_CHECK(cap_res.unchanged(unchanged));
    CHECK(unchanged);
    CHECK(cap_res.descriptor.flags == kResultFlagsCanary);

    int after_device = -1;
    CUDA_CHECK(cudaGetDevice(&after_device));
    CHECK(after_device == device);
  }

  /* 5. Direct GPU Cartesian and all-6 symmetric strain finite differences
   * (independent of the CPU backend). */
  if (!sanitizer_mode) {
    PublicBatch fd_base = make_periodic_water_singleton(skew_cell);
    ResultOwner analytic_res;
    CUDA_CHECK(analytic_res.bind(fd_base, ResultLayout::kHost, strain_options.flags));
    g_scenario = "native-periodic-478/fd-analytic";
    CHECK(xtbloom_compute(context.get(), &fd_base.descriptor, &strain_options,
                          &analytic_res.descriptor) == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult analytic;
    CUDA_CHECK(analytic_res.materialize(analytic));
    CHECK(std::fabs(analytic.strain_derivatives[1] - analytic.strain_derivatives[3]) <= 1.0e-12);
    CHECK(std::fabs(analytic.strain_derivatives[2] - analytic.strain_derivatives[6]) <= 1.0e-12);
    CHECK(std::fabs(analytic.strain_derivatives[5] - analytic.strain_derivatives[7]) <= 1.0e-12);

    xtbloom_compute_options_t energy_opts = strain_options;
    energy_opts.flags = XTBLOOM_COMPUTE_ENERGY;
    energy_opts.charge_tolerance = 1.0e-11;
    energy_opts.energy_tolerance = 1.0e-12;
    auto eval_gpu_energy = [&](const PublicBatch& b, double& energy_out) -> int {
      ResultOwner r;
      CUDA_CHECK(r.bind(b, ResultLayout::kHost, energy_opts.flags));
      CHECK(xtbloom_compute(context.get(), &b.descriptor, &energy_opts, &r.descriptor) ==
            XTBLOOM_STATUS_SUCCESS);
      MaterializedResult m;
      CUDA_CHECK(r.materialize(m));
      CHECK(m.statuses[0] == XTBLOOM_STATUS_SUCCESS && m.converged[0] == 1u);
      energy_out = m.energies[0];
      return 0;
    };

    const double h_pos = 1.0e-4;
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
      g_scenario = "native-periodic-478/fd-cartesian";
      PublicBatch plus = fd_base;
      PublicBatch minus = fd_base;
      plus.positions[axis] += h_pos;
      minus.positions[axis] -= h_pos;
      plus.bind();
      minus.bind();
      double e_plus = 0.0, e_minus = 0.0;
      if (const int line = eval_gpu_energy(plus, e_plus); line != 0) return line;
      if (const int line = eval_gpu_energy(minus, e_minus); line != 0) return line;
      const double fd_force = -(e_plus - e_minus) / (2.0 * h_pos);
      CHECK(std::fabs(fd_force - analytic.forces[axis]) <= 2.0e-6);
    }

    const double h_strain = 1.0e-4;
    const std::array<std::pair<int, int>, 6> modes{{
        {0, 0},
        {1, 1},
        {2, 2},
        {0, 1},
        {0, 2},
        {1, 2},
    }};
    for (const auto& mode : modes) {
      const int row = mode.first;
      const int col = mode.second;
      g_scenario = "native-periodic-478/fd-strain";
      auto deform = [&](double eps) {
        double m[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
        if (row == col) {
          m[row][col] += eps;
        } else {
          m[row][col] += 0.5 * eps;
          m[col][row] += 0.5 * eps;
        }
        PublicBatch out = fd_base;
        for (std::size_t atom = 0u; atom < 3u; ++atom) {
          const double x = fd_base.positions[atom * 3u];
          const double y = fd_base.positions[atom * 3u + 1u];
          const double z = fd_base.positions[atom * 3u + 2u];
          out.positions[atom * 3u] = m[0][0] * x + m[0][1] * y + m[0][2] * z;
          out.positions[atom * 3u + 1u] = m[1][0] * x + m[1][1] * y + m[1][2] * z;
          out.positions[atom * 3u + 2u] = m[2][0] * x + m[2][1] * y + m[2][2] * z;
        }
        for (std::size_t vec = 0u; vec < 3u; ++vec) {
          const double x = fd_base.cell_matrices[vec * 3u];
          const double y = fd_base.cell_matrices[vec * 3u + 1u];
          const double z = fd_base.cell_matrices[vec * 3u + 2u];
          out.cell_matrices[vec * 3u] = m[0][0] * x + m[0][1] * y + m[0][2] * z;
          out.cell_matrices[vec * 3u + 1u] = m[1][0] * x + m[1][1] * y + m[1][2] * z;
          out.cell_matrices[vec * 3u + 2u] = m[2][0] * x + m[2][1] * y + m[2][2] * z;
        }
        out.bind();
        return out;
      };
      double e_plus = 0.0, e_minus = 0.0;
      if (const int line = eval_gpu_energy(deform(h_strain), e_plus); line != 0) return line;
      if (const int line = eval_gpu_energy(deform(-h_strain), e_minus); line != 0) return line;
      const double fd_strain = (e_plus - e_minus) / (2.0 * h_strain);
      CHECK(std::fabs(fd_strain - analytic.strain_derivatives[row * 3 + col]) <= 2.0e-6);
    }
  }
  return 0;
}

int test_native_lattice_refusal_matrix(std::int32_t device) {
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  PublicBatch batch;
  CHECK(make_fixture_batch(2u, false, batch) == 0);
  const std::vector<double> cells{
      4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0, 4.5, 0.0, 0.0, 0.2, 5.5, 0.0, -0.1, 0.3, 6.5,
  };
  const std::vector<std::int32_t> axes(2u, XTBLOOM_PERIODIC_AXES_XYZ);
  DeviceInputArray<double> device_cells;
  DeviceInputArray<std::int32_t> device_axes;
  CUDA_CHECK(device_cells.upload(cells));
  CUDA_CHECK(device_axes.upload(axes));

  xtbloom_compute_options_t options = make_compute_options();
  /* Keep this matrix focused on the released refusal contract. Native GFN2
   * periodic execution is exercised by test_native_periodic_cuda_bridge;
   * GFN1 remains intentionally unavailable for native cells. */
  options.model = XTBLOOM_MODEL_GFN1_XTB;
  const std::array<const char*, 3> names{{"host", "device", "mixed"}};
  for (std::size_t index = 0; index < names.size(); ++index) {
    std::string scenario = std::string("native-lattice-refusal/") + names[index];
    g_scenario = scenario.c_str();
    batch.bind();
    if (index == 0u) {
      batch.descriptor.cell_matrices = host_input(cells);
      batch.descriptor.periodic_axes = host_input(axes);
    } else if (index == 1u) {
      batch.descriptor.cell_matrices = device_cells.descriptor();
      batch.descriptor.periodic_axes = device_axes.descriptor();
    } else {
      batch.descriptor.cell_matrices = device_cells.descriptor();
      batch.descriptor.periodic_axes = host_input(axes);
    }

    ResultOwner result;
    CUDA_CHECK(result.bind(batch, static_cast<ResultLayout>(index), options.flags));
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &result.descriptor) ==
          XTBLOOM_STATUS_NOT_IMPLEMENTED);
    bool unchanged = false;
    CUDA_CHECK(result.unchanged(unchanged));
    CHECK(unchanged);
    bool guards = false;
    CUDA_CHECK(result.guards_intact(guards));
    CHECK(guards);
    CHECK(result.descriptor.flags == kResultFlagsCanary);
  }

  /* The staged CUDA lattice gate is shared by both released models. Keep its
   * public diagnostic model-neutral and preserve GFN1 output transactionality. */
  g_scenario = "native-lattice-refusal/gfn1-host";
  options.model = XTBLOOM_MODEL_GFN1_XTB;
  batch.bind();
  batch.descriptor.cell_matrices = host_input(cells);
  batch.descriptor.periodic_axes = host_input(axes);
  ResultOwner gfn1_result;
  CUDA_CHECK(gfn1_result.bind(batch, ResultLayout::kHost, options.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &gfn1_result.descriptor) ==
        XTBLOOM_STATUS_NOT_IMPLEMENTED);
  CHECK(std::strstr(xtbloom_get_last_error(), "native periodic execution is not implemented") !=
        nullptr);
  bool gfn1_unchanged = false;
  CUDA_CHECK(gfn1_result.unchanged(gfn1_unchanged));
  CHECK(gfn1_unchanged);
  CHECK(gfn1_result.descriptor.flags == kResultFlagsCanary);

  /* Cover the opposite mixed input placement independently: cell rows on the
   * host and periodic-axis masks on the device. */
  g_scenario = "native-lattice-refusal/mixed-reverse";
  batch.bind();
  batch.descriptor.cell_matrices = host_input(cells);
  batch.descriptor.periodic_axes = device_axes.descriptor();
  ResultOwner mixed_reverse_result;
  CUDA_CHECK(mixed_reverse_result.bind(batch, ResultLayout::kMixed, options.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options,
                        &mixed_reverse_result.descriptor) == XTBLOOM_STATUS_NOT_IMPLEMENTED);
  bool unchanged = false;
  CUDA_CHECK(mixed_reverse_result.unchanged(unchanged));
  CHECK(unchanged);
  bool guards = false;
  CUDA_CHECK(mixed_reverse_result.guards_intact(guards));
  CHECK(guards);
  CHECK(mixed_reverse_result.descriptor.flags == kResultFlagsCanary);

  /* DEVICE content must be staged and semantically rejected before the valid
   * but unavailable execution status is reported. */
  g_scenario = "native-lattice-refusal/device-invalid-mask";
  const std::vector<std::int32_t> invalid_axes{XTBLOOM_PERIODIC_AXES_XYZ, 8};
  CUDA_CHECK(device_axes.upload(invalid_axes));
  batch.bind();
  batch.descriptor.cell_matrices = device_cells.descriptor();
  batch.descriptor.periodic_axes = device_axes.descriptor();
  ResultOwner invalid_result;
  CUDA_CHECK(invalid_result.bind(batch, ResultLayout::kDevice, options.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &invalid_result.descriptor) ==
        XTBLOOM_STATUS_INVALID_ARGUMENT);
  CUDA_CHECK(invalid_result.unchanged(unchanged));
  CHECK(unchanged);

  /* Pointer facts precede staging. A device pointer mislabeled as HOST must
   * fail without host dereference or output publication. */
  g_scenario = "native-lattice-refusal/mislabeled-device-cell";
  CUDA_CHECK(device_axes.upload(axes));
  batch.bind();
  batch.descriptor.cell_matrices = device_cells.descriptor();
  batch.descriptor.cell_matrices.memory_space = XTBLOOM_MEMORY_HOST;
  batch.descriptor.periodic_axes = device_axes.descriptor();
  ResultOwner mislabeled_result;
  CUDA_CHECK(mislabeled_result.bind(batch, ResultLayout::kMixed, options.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options,
                        &mislabeled_result.descriptor) == XTBLOOM_STATUS_INVALID_ARGUMENT);
  CUDA_CHECK(mislabeled_result.unchanged(unchanged));
  CHECK(unchanged);

  /* The device predicate must match the host scale-aware validator without
   * overflowing an unscaled determinant or rejecting anisotropic cells. */
  const std::array<std::pair<const char*, std::array<double, 9>>, 2> scaled_cells{{
      {"extreme-uniform", {1.0e100, 0.0, 0.0, 0.0, 1.0e100, 0.0, 0.0, 0.0, 1.0e100}},
      {"extreme-anisotropic", {1.0e5, 0.0, 0.0, 0.0, 1.0e-5, 0.0, 0.0, 0.0, 1.0}},
  }};
  for (const auto& [name, cell] : scaled_cells) {
    std::string scenario = std::string("native-lattice-refusal/device-") + name;
    g_scenario = scenario.c_str();
    std::vector<double> scaled_batch_cells;
    scaled_batch_cells.reserve(18u);
    scaled_batch_cells.insert(scaled_batch_cells.end(), cell.begin(), cell.end());
    scaled_batch_cells.insert(scaled_batch_cells.end(), cell.begin(), cell.end());
    CUDA_CHECK(device_cells.upload(scaled_batch_cells));
    CUDA_CHECK(device_axes.upload(axes));
    batch.bind();
    batch.descriptor.cell_matrices = device_cells.descriptor();
    batch.descriptor.periodic_axes = device_axes.descriptor();
    ResultOwner scaled_result;
    CUDA_CHECK(scaled_result.bind(batch, ResultLayout::kDevice, options.flags));
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &scaled_result.descriptor) ==
          XTBLOOM_STATUS_NOT_IMPLEMENTED);
    CUDA_CHECK(scaled_result.unchanged(unchanged));
    CHECK(unchanged);
    bool scaled_guards = false;
    CUDA_CHECK(scaled_result.guards_intact(scaled_guards));
    CHECK(scaled_guards);
    CHECK(scaled_result.descriptor.flags == kResultFlagsCanary);
  }

  const double maximum = std::numeric_limits<double>::max();
  const std::array<double, 9> maximum_component_cell{
      maximum, maximum, 0.0, -maximum, maximum, 0.0, 0.0, 0.0, maximum,
  };
  std::vector<double> maximum_component_cells;
  maximum_component_cells.reserve(18u);
  maximum_component_cells.insert(maximum_component_cells.end(), maximum_component_cell.begin(),
                                 maximum_component_cell.end());
  maximum_component_cells.insert(maximum_component_cells.end(), maximum_component_cell.begin(),
                                 maximum_component_cell.end());
  for (const InputLayout layout : {InputLayout::kHost, InputLayout::kDevice, InputLayout::kMixed}) {
    g_scenario = "native-lattice-refusal/multi-dbl-max";
    CUDA_CHECK(device_cells.upload(maximum_component_cells));
    CUDA_CHECK(device_axes.upload(axes));
    batch.bind();
    batch.descriptor.cell_matrices = layout == InputLayout::kHost
                                         ? host_input(maximum_component_cells)
                                         : device_cells.descriptor();
    batch.descriptor.periodic_axes =
        layout == InputLayout::kDevice ? device_axes.descriptor() : host_input(axes);
    ResultOwner result;
    CUDA_CHECK(result.bind(batch, ResultLayout::kDevice, options.flags));
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &result.descriptor) ==
          XTBLOOM_STATUS_NOT_IMPLEMENTED);
    CUDA_CHECK(result.unchanged(unchanged));
    CHECK(unchanged);
  }

  maximum_component_cells[8] = -maximum;
  maximum_component_cells[17] = -maximum;
  CUDA_CHECK(device_cells.upload(maximum_component_cells));
  batch.bind();
  batch.descriptor.cell_matrices = device_cells.descriptor();
  batch.descriptor.periodic_axes = device_axes.descriptor();
  ResultOwner mirrored_result;
  CUDA_CHECK(mirrored_result.bind(batch, ResultLayout::kDevice, options.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &mirrored_result.descriptor) ==
        XTBLOOM_STATUS_INVALID_ARGUMENT);
  CUDA_CHECK(mirrored_result.unchanged(unchanged));
  CHECK(unchanged);

  /* The interaction plan below uses the GFN2 route so the rejection remains
   * attributable to the unsupported attachment rather than the GFN1 native
   * lattice gate. */
  options.model = XTBLOOM_MODEL_GFN2_XTB;

  /* Preserve the public byte-storage contract for interaction descriptors.
   * The common validator loads their fields with memcpy, so under-aligned HOST
   * bytes remain valid and must reach the CUDA availability refusal rather
   * than acquiring a backend-only natural-alignment restriction. */
  g_scenario = "native-lattice-refusal/unaligned-interaction-descriptor";
  xtbloom_interaction_t interaction{};
  interaction.type = XTBLOOM_INTERACTION_ELECTRIC_FIELD;
  interaction.system_index = 0;
  interaction.payload_size = 32u;
  std::vector<std::uint8_t> descriptor_bytes(sizeof(interaction) + 1u, 0u);
  std::memcpy(descriptor_bytes.data() + 1u, &interaction, sizeof(interaction));
  std::vector<std::uint8_t> payload(32u, 0u);
  const std::int32_t block_version = 1;
  std::memcpy(payload.data(), &block_version, sizeof(block_version));
  batch.bind();
  batch.descriptor.total_interactions = 1;
  batch.descriptor.interaction_descriptors = {descriptor_bytes.data() + 1u, sizeof(interaction),
                                              XTBLOOM_MEMORY_HOST, 0u};
  batch.descriptor.interaction_payload = host_input(payload);
  batch.descriptor.cell_matrices = host_input(cells);
  batch.descriptor.periodic_axes = host_input(axes);
  xtbloom_plan_t* raw_interaction_plan = nullptr;
  CHECK(xtbloom_plan_create(context.get(), &batch.descriptor, &options, &raw_interaction_plan) ==
        XTBLOOM_STATUS_NOT_SUPPORTED);
  CHECK(raw_interaction_plan == nullptr);
  return 0;
}

int test_public_warm_start_transactions(std::int32_t device) {
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);
  xtbloom_status_t reference_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle fresh_reference =
      make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), reference_status);
  CHECK(reference_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(fresh_reference != nullptr);

  PublicBatch batch_a;
  CHECK(make_fixture_batch(1u, false, batch_a) == 0);
  xtbloom_compute_options_t fresh_options = make_compute_options();
  fresh_options.scc_start_mode = XTBLOOM_SCC_START_FRESH;
  xtbloom_compute_options_t warm_options = fresh_options;
  warm_options.scc_start_mode = XTBLOOM_SCC_START_WARM;

  /* First-call WARM is rejected before any runtime or caller-output commit.
   * Exercise every public output placement because rollback is part of the ABI. */
  std::string scenario;
  for (const auto& [layout, name] :
       {std::pair{ResultLayout::kHost, "host"}, std::pair{ResultLayout::kDevice, "device"},
        std::pair{ResultLayout::kMixed, "mixed"}}) {
    scenario = std::string("warm/first-call-rejection/") + name;
    g_scenario = scenario.c_str();
    CHECK(expect_strict_warm_rejection(context.get(), batch_a, warm_options, layout) == 0);
  }

  /* A successful public call may still contain a data-level SCC failure. It
   * must not advertise a complete batch checkpoint to the next strict WARM
   * call merely because result publication itself succeeded. */
  g_scenario = "warm/reject-after-nonconverged-fresh";
  xtbloom_status_t nonconverged_context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle nonconverged_context =
      make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), nonconverged_context_status);
  CHECK(nonconverged_context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(nonconverged_context != nullptr);
  PublicBatch nonconverged_batch;
  CHECK(make_fixture_batch(1u, false, nonconverged_batch) == 0);
  xtbloom_compute_options_t one_iteration_fresh = fresh_options;
  one_iteration_fresh.max_scc_iterations = 1;
  ResultOwner nonconverged_owner;
  CUDA_CHECK(
      nonconverged_owner.bind(nonconverged_batch, ResultLayout::kHost, one_iteration_fresh.flags));
  CHECK(xtbloom_compute(nonconverged_context.get(), &nonconverged_batch.descriptor,
                        &one_iteration_fresh,
                        &nonconverged_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult nonconverged;
  CUDA_CHECK(nonconverged_owner.materialize(nonconverged));
  CHECK(nonconverged.statuses[0] == XTBLOOM_STATUS_SCC_NOT_CONVERGED);
  CHECK(nonconverged.converged[0] == 0u);
  CHECK(nonconverged.iterations[0] == 1);
  xtbloom_compute_options_t one_iteration_warm = one_iteration_fresh;
  one_iteration_warm.scc_start_mode = XTBLOOM_SCC_START_WARM;
  CHECK(expect_strict_warm_rejection(nonconverged_context.get(), nonconverged_batch,
                                     one_iteration_warm, ResultLayout::kMixed) == 0);

  g_scenario = "warm/fresh-A";
  bind_inputs(batch_a, nullptr, InputLayout::kHost);
  ResultOwner fresh_a_owner;
  CUDA_CHECK(fresh_a_owner.bind(batch_a, ResultLayout::kHost, fresh_options.flags));
  CHECK(xtbloom_compute(context.get(), &batch_a.descriptor, &fresh_options,
                        &fresh_a_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult fresh_a;
  CUDA_CHECK(fresh_a_owner.materialize(fresh_a));
  CHECK(compare_result(fresh_a_owner, fresh_a, fresh_a, fresh_options) == 0);

  g_scenario = "warm/warm-A";
  ResultOwner warm_a_owner;
  CUDA_CHECK(warm_a_owner.bind(batch_a, ResultLayout::kDevice, warm_options.flags));
  CHECK(xtbloom_compute(context.get(), &batch_a.descriptor, &warm_options,
                        &warm_a_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult warm_a;
  CUDA_CHECK(warm_a_owner.materialize(warm_a));
  CHECK(compare_result(warm_a_owner, warm_a, fresh_a, warm_options) == 0);
  for (std::size_t system = 0; system < warm_a.iterations.size(); ++system) {
    CHECK(warm_a.iterations[system] <= fresh_a.iterations[system]);
  }

  /* Isolate the changed-geometry contract from the preceding same-geometry
   * warm probe: publish a fresh A checkpoint, then consume that checkpoint
   * exactly once for B. */
  g_scenario = "warm/reseed-fresh-A-for-B";
  ResultOwner reseeded_a_owner;
  CUDA_CHECK(reseeded_a_owner.bind(batch_a, ResultLayout::kHost, fresh_options.flags));
  CHECK(xtbloom_compute(context.get(), &batch_a.descriptor, &fresh_options,
                        &reseeded_a_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult reseeded_a;
  CUDA_CHECK(reseeded_a_owner.materialize(reseeded_a));
  CHECK(compare_result(reseeded_a_owner, reseeded_a, fresh_a, fresh_options) == 0);

  PublicBatch batch_b = batch_a;
  batch_b.perturb(0.002);
  g_scenario = "warm/independent-fresh-B";
  bind_inputs(batch_b, nullptr, InputLayout::kHost);
  ResultOwner fresh_b_owner;
  CUDA_CHECK(fresh_b_owner.bind(batch_b, ResultLayout::kHost, fresh_options.flags));
  CHECK(xtbloom_compute(fresh_reference.get(), &batch_b.descriptor, &fresh_options,
                        &fresh_b_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult fresh_b;
  CUDA_CHECK(fresh_b_owner.materialize(fresh_b));
  CHECK(compare_result(fresh_b_owner, fresh_b, fresh_b, fresh_options) == 0);

  g_scenario = "warm/warm-B";
  ResultOwner warm_b_owner;
  CUDA_CHECK(warm_b_owner.bind(batch_b, ResultLayout::kMixed, warm_options.flags));
  CHECK(xtbloom_compute(context.get(), &batch_b.descriptor, &warm_options,
                        &warm_b_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult warm_b;
  CUDA_CHECK(warm_b_owner.materialize(warm_b));
  CHECK(compare_result(warm_b_owner, warm_b, fresh_b, warm_options) == 0);
  for (std::size_t system = 0; system < warm_b.iterations.size(); ++system) {
    if (warm_b.iterations[system] > fresh_b.iterations[system]) {
      std::fprintf(stderr,
                   "changed-geometry WARM iteration regression in %s at system %zu: warm=%d "
                   "fresh=%d\n",
                   g_scenario, system, warm_b.iterations[system], fresh_b.iterations[system]);
    }
    CHECK(warm_b.iterations[system] <= fresh_b.iterations[system]);
  }

  /* Strict mode never constructs a replacement runtime. Each rejected request
   * must leave both caller outputs and the B checkpoint untouched. */
  PublicBatch topology_changed;
  CHECK(make_fixture_batch(1u, true, topology_changed) == 0);
  g_scenario = "warm/reject-topology";
  CHECK(expect_strict_warm_rejection(context.get(), topology_changed, warm_options,
                                     ResultLayout::kHost) == 0);

  PublicBatch charge_changed = batch_b;
  charge_changed.molecular_charges[0] += 0.125;
  charge_changed.bind();
  g_scenario = "warm/reject-charge";
  CHECK(expect_strict_warm_rejection(context.get(), charge_changed, warm_options,
                                     ResultLayout::kDevice) == 0);

  PublicBatch unpaired_changed = batch_b;
  unpaired_changed.unpaired_electrons[0] += 1;
  unpaired_changed.bind();
  g_scenario = "warm/reject-unpaired";
  CHECK(expect_strict_warm_rejection(context.get(), unpaired_changed, warm_options,
                                     ResultLayout::kMixed) == 0);

  xtbloom_compute_options_t temperature_changed = warm_options;
  temperature_changed.electronic_temperature = 300.0;
  g_scenario = "warm/reject-temperature";
  CHECK(expect_strict_warm_rejection(context.get(), batch_b, temperature_changed,
                                     ResultLayout::kHost) == 0);

  xtbloom_compute_options_t policy_changed = warm_options;
  policy_changed.max_scc_iterations -= 1;
  g_scenario = "warm/reject-policy";
  CHECK(expect_strict_warm_rejection(context.get(), batch_b, policy_changed,
                                     ResultLayout::kDevice) == 0);

  xtbloom_compute_options_t mixer_history_changed = warm_options;
  mixer_history_changed.scc_mixer_history = 4;
  g_scenario = "warm/reject-mixer-history";
  CHECK(expect_strict_warm_rejection(context.get(), batch_b, mixer_history_changed,
                                     ResultLayout::kHost) == 0);

  xtbloom_compute_options_t mixer_damping_changed = warm_options;
  mixer_damping_changed.scc_mixer_damping = 0.2;
  g_scenario = "warm/reject-mixer-damping";
  CHECK(expect_strict_warm_rejection(context.get(), batch_b, mixer_damping_changed,
                                     ResultLayout::kDevice) == 0);

  xtbloom_compute_options_t determinism_changed = warm_options;
  determinism_changed.determinism = XTBLOOM_DETERMINISM_REPRODUCIBLE;
  g_scenario = "warm/reject-determinism";
  CHECK(expect_strict_warm_rejection(context.get(), batch_b, determinism_changed,
                                     ResultLayout::kMixed) == 0);

  g_scenario = "warm/checkpoint-survives-rejections";
  ResultOwner preserved_owner;
  CUDA_CHECK(preserved_owner.bind(batch_b, ResultLayout::kMixed, warm_options.flags));
  CHECK(xtbloom_compute(context.get(), &batch_b.descriptor, &warm_options,
                        &preserved_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult preserved;
  CUDA_CHECK(preserved_owner.materialize(preserved));
  CHECK(compare_result(preserved_owner, preserved, fresh_b, warm_options) == 0);

  /* Once the caller explicitly requests FRESH, the previously rejected
   * topology may replace the runtime and converge normally. */
  g_scenario = "warm/fresh-recovery-after-rejection";
  bind_inputs(topology_changed, nullptr, InputLayout::kHost);
  ResultOwner recovered_owner;
  CUDA_CHECK(recovered_owner.bind(topology_changed, ResultLayout::kDevice, fresh_options.flags));
  CHECK(xtbloom_compute(context.get(), &topology_changed.descriptor, &fresh_options,
                        &recovered_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult recovered;
  CUDA_CHECK(recovered_owner.materialize(recovered));
  CHECK(compare_result(recovered_owner, recovered, recovered, fresh_options) == 0);
  return 0;
}

int test_host_device_mixed_and_streams(std::int32_t device, PublicBatch& batch,
                                       const xtbloom_compute_options_t& options,
                                       const MaterializedResult& reference) {
  g_scenario = "host-output/default-stream";
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle default_context =
      make_context(XTBLOOM_BACKEND_CUDA, device, nullptr, context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(default_context != nullptr);
  CHECK(execute_cuda_and_compare(default_context.get(), batch, options, ResultLayout::kHost,
                                 reference) == 0);

  g_scenario = "host-output/custom-stream";
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  ContextHandle custom_context =
      make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(custom_context != nullptr);
  CHECK(execute_cuda_and_compare(custom_context.get(), batch, options, ResultLayout::kHost,
                                 reference) == 0);

  g_scenario = "device-output/custom-stream";
  CHECK(execute_cuda_and_compare(custom_context.get(), batch, options, ResultLayout::kDevice,
                                 reference) == 0);

  g_scenario = "mixed-output/custom-stream";
  CHECK(execute_cuda_and_compare(custom_context.get(), batch, options, ResultLayout::kMixed,
                                 reference) == 0);
  return 0;
}

/* A data-level numerical failure belongs to one ragged member, not the whole
 * public call. Use geometries from the pinned H3+ and OH trace corpus, then
 * establish the mixed terminal outcome independently through the public CPU
 * path under the exact public options used below. Exercise the caller-visible
 * transaction for every supported input/output placement: the healthy peer
 * must retain CPU-reference values, while the nonconverged peer publishes its
 * terminal status and complete quiet-NaN floating-point slices. Guard bytes
 * around every caller allocation must remain intact. */
int test_public_peer_failure_isolated(std::int32_t device, xtbloom_context_t* cpu_context,
                                      const xtbloom_compute_options_t& options) {
  xtbloom_compute_options_t failure_options = options;
  const bool molecular_dipoles = options.model == XTBLOOM_MODEL_GFN2_XTB;
  failure_options.max_scc_iterations = 3;
  failure_options.charge_tolerance = 2.0e-5;
  failure_options.energy_tolerance = 1.0e-6;
  failure_options.electronic_temperature = XTBLOOM_DEFAULT_ELECTRONIC_TEMPERATURE;
  if (molecular_dipoles) failure_options.flags |= XTBLOOM_COMPUTE_DIPOLE_MOMENTS;

  PublicBatch healthy;
  healthy.atom_offsets = {0, 3};
  healthy.atomic_numbers = {1, 1, 1};
  healthy.positions = {
      -0.47073898552969,
      0.81534384004086,
      0.0,
      -0.47073898552969,
      -0.81534384004086,
      0.0,
      0.94147797105939,
      0.0,
      0.0,
  };
  healthy.molecular_charges = {1.0};
  healthy.unpaired_electrons = {0};
  healthy.spin_channels = {1};
  if (molecular_dipoles) healthy.set_electric_fields({{{0.0, 0.0, 0.0}}});
  MaterializedResult healthy_reference;
  g_scenario = "peer-failure/CPU-reference";
  CHECK(run_cpu_reference(cpu_context, healthy, failure_options, healthy_reference) == 0);
  CHECK(healthy_reference.statuses[0] == XTBLOOM_STATUS_SUCCESS);
  CHECK(healthy_reference.converged[0] == 1u);
  CHECK(healthy_reference.iterations[0] > 0);
  CHECK(healthy_reference.iterations[0] <= failure_options.max_scc_iterations);

  PublicBatch batch;
  batch.atom_offsets = {0, 3, 5};
  batch.atomic_numbers = {1, 1, 1, 8, 1};
  batch.positions = {
      healthy.positions[0],
      healthy.positions[1],
      healthy.positions[2],
      healthy.positions[3],
      healthy.positions[4],
      healthy.positions[5],
      healthy.positions[6],
      healthy.positions[7],
      healthy.positions[8],
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      1.834,
  };
  batch.molecular_charges = {1.0, 0.0};
  batch.unpaired_electrons = {0, 1};
  batch.spin_channels = {1, 2};
  if (molecular_dipoles) {
    batch.set_electric_fields({{{0.0, 0.0, 0.0}}, {{0.0, 0.0, 0.0}}});
  }

  MaterializedResult failure_reference;
  {
    g_scenario = "peer-failure/CPU-mixed-reference";
    ResultOwner result;
    bind_inputs(batch, nullptr, InputLayout::kHost);
    CUDA_CHECK(result.bind(batch, ResultLayout::kHost, failure_options.flags));
    CHECK(xtbloom_compute(cpu_context, &batch.descriptor, &failure_options, &result.descriptor) ==
          XTBLOOM_STATUS_SUCCESS);
    CUDA_CHECK(result.materialize(failure_reference));
    bool guards = false;
    CUDA_CHECK(result.guards_intact(guards));
    CHECK(guards);
  }
  CHECK(failure_reference.statuses[0] == XTBLOOM_STATUS_SUCCESS);
  CHECK(failure_reference.converged[0] == 1u);
  CHECK(failure_reference.iterations[0] == healthy_reference.iterations[0]);
  CHECK(near(failure_reference.energies[0], healthy_reference.energies[0], kEnergyAbsoluteTolerance,
             kEnergyRelativeTolerance));
  for (std::size_t atom = 0u; atom < 3u; ++atom) {
    CHECK(near(failure_reference.atomic_charges[atom], healthy_reference.atomic_charges[atom],
               kChargeAbsoluteTolerance, kChargeRelativeTolerance));
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
      const std::size_t coordinate = 3u * atom + axis;
      CHECK(near(failure_reference.forces[coordinate], healthy_reference.forces[coordinate],
                 kForceAbsoluteTolerance, kForceRelativeTolerance));
    }
  }
  CHECK(failure_reference.statuses[1] == XTBLOOM_STATUS_SCC_NOT_CONVERGED);
  CHECK(failure_reference.converged[1] == 0u);
  CHECK(failure_reference.iterations[1] == failure_options.max_scc_iterations);
  CHECK(is_quiet_nan(failure_reference.energies[1]));
  if (molecular_dipoles) {
    CHECK(failure_reference.dipole_moments.size() == 6u);
    CHECK(is_quiet_nan(failure_reference.dipole_moments[3]));
    CHECK(is_quiet_nan(failure_reference.dipole_moments[4]));
    CHECK(is_quiet_nan(failure_reference.dipole_moments[5]));
  } else {
    CHECK(failure_reference.dipole_moments.size() == 6u);
    CHECK(std::all_of(failure_reference.dipole_moments.begin(),
                      failure_reference.dipole_moments.end(),
                      [](double value) { return value == FieldCanaries<double>::kPayload; }));
  }
  for (std::size_t atom = 3u; atom < 5u; ++atom) {
    CHECK(is_quiet_nan(failure_reference.atomic_charges[atom]));
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
      CHECK(is_quiet_nan(failure_reference.forces[3u * atom + axis]));
    }
  }

  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  DeviceBatchInputs device_inputs;
  CUDA_CHECK(device_inputs.upload_all(batch));
  const std::array<std::pair<InputLayout, ResultLayout>, 3> layouts{{
      {InputLayout::kHost, ResultLayout::kHost},
      {InputLayout::kDevice, ResultLayout::kDevice},
      {InputLayout::kMixed, ResultLayout::kMixed},
  }};
  const std::array<const char*, 3> names{{"host", "device", "mixed"}};
  std::string scenario;
  for (std::size_t layout_index = 0u; layout_index < layouts.size(); ++layout_index) {
    scenario = std::string("peer-failure/") + names[layout_index];
    g_scenario = scenario.c_str();
    const auto [input_layout, result_layout] = layouts[layout_index];
    bind_inputs(batch, input_layout == InputLayout::kHost ? nullptr : &device_inputs, input_layout);
    if (input_layout != InputLayout::kHost) {
      CHECK(verify_input_layout(batch, input_layout, false) == 0);
    }

    ResultOwner owner;
    CUDA_CHECK(owner.bind(batch, result_layout, failure_options.flags));
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &failure_options, &owner.descriptor) ==
          XTBLOOM_STATUS_SUCCESS);
    MaterializedResult actual;
    CUDA_CHECK(owner.materialize(actual));
    bool guards = false;
    CUDA_CHECK(owner.guards_intact(guards));
    CHECK(guards);

    CHECK(actual.flags == failure_reference.flags);
    CHECK(actual.statuses == failure_reference.statuses);
    CHECK(actual.converged == failure_reference.converged);
    CHECK(actual.iterations == failure_reference.iterations);
    CHECK(near(actual.energies[0], failure_reference.energies[0], kEnergyAbsoluteTolerance,
               kEnergyRelativeTolerance));
    for (std::size_t atom = 0u; atom < 3u; ++atom) {
      CHECK(near(actual.atomic_charges[atom], failure_reference.atomic_charges[atom],
                 kChargeAbsoluteTolerance, kChargeRelativeTolerance));
      for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const std::size_t coordinate = 3u * atom + axis;
        CHECK(near(actual.forces[coordinate], failure_reference.forces[coordinate],
                   kForceAbsoluteTolerance, kForceRelativeTolerance));
      }
    }

    CHECK(is_quiet_nan(actual.energies[1]));
    if (molecular_dipoles) {
      CHECK(is_quiet_nan(actual.dipole_moments[3]));
      CHECK(is_quiet_nan(actual.dipole_moments[4]));
      CHECK(is_quiet_nan(actual.dipole_moments[5]));
    } else {
      CHECK(actual.dipole_moments == failure_reference.dipole_moments);
    }
    for (std::size_t atom = 3u; atom < 5u; ++atom) {
      CHECK(is_quiet_nan(actual.atomic_charges[atom]));
      for (std::size_t axis = 0u; axis < 3u; ++axis) {
        CHECK(is_quiet_nan(actual.forces[3u * atom + axis]));
      }
    }
  }

  /* The context request path preserves the same data-level failure contract:
   * completion succeeds as a call, diagnostics identify the failed peer, and
   * every requested floating-point slice for that peer is a complete qNaN. */
  g_scenario = "peer-failure/context-enqueue-mixed";
  bind_inputs(batch, &device_inputs, InputLayout::kMixed);
  ResultOwner async_owner;
  CUDA_CHECK(async_owner.bind(batch, ResultLayout::kMixed, failure_options.flags));
  xtbloom_request_t* raw_request = nullptr;
  CHECK(xtbloom_request_create(context.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle request(raw_request);
  CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &failure_options,
                                &async_owner.descriptor, request.get()) == XTBLOOM_STATUS_SUCCESS);
  xtbloom_request_info_t info{};
  CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.result_flags == failure_reference.flags);
  MaterializedResult async_actual;
  CUDA_CHECK(async_owner.materialize(async_actual));
  CHECK(async_actual.statuses == failure_reference.statuses);
  CHECK(async_actual.converged == failure_reference.converged);
  CHECK(async_actual.iterations == failure_reference.iterations);
  CHECK(near(async_actual.energies[0], failure_reference.energies[0], kEnergyAbsoluteTolerance,
             kEnergyRelativeTolerance));
  CHECK(is_quiet_nan(async_actual.energies[1]));
  if (molecular_dipoles) {
    CHECK(is_quiet_nan(async_actual.dipole_moments[3]));
    CHECK(is_quiet_nan(async_actual.dipole_moments[4]));
    CHECK(is_quiet_nan(async_actual.dipole_moments[5]));
  } else {
    CHECK(async_actual.dipole_moments == failure_reference.dipole_moments);
  }
  for (std::size_t atom = 3u; atom < 5u; ++atom) {
    CHECK(is_quiet_nan(async_actual.atomic_charges[atom]));
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
      CHECK(is_quiet_nan(async_actual.forces[3u * atom + axis]));
    }
  }
  bool async_guards = false;
  CUDA_CHECK(async_owner.guards_intact(async_guards));
  CHECK(async_guards);
  CHECK(async_owner.descriptor.flags == kResultFlagsCanary);

  /* A call-level successful request with one nonconverged peer cannot publish
   * a complete-batch checkpoint. Reusing the same request for strict WARM
   * therefore rejects at admission, preserves the completed request snapshot,
   * and leaves every new result byte untouched. */
  xtbloom_compute_options_t warm_failure_options = failure_options;
  warm_failure_options.scc_start_mode = XTBLOOM_SCC_START_WARM;
  ResultOwner rejected_warm_owner;
  CUDA_CHECK(rejected_warm_owner.bind(batch, ResultLayout::kDevice, warm_failure_options.flags));
  CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &warm_failure_options,
                                &rejected_warm_owner.descriptor,
                                request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
  CHECK(std::strstr(xtbloom_get_last_error(), "preceding successful public checkpoint") != nullptr);
  xtbloom_request_info_t preserved_info{};
  CHECK(xtbloom_request_info_init(&preserved_info, sizeof(preserved_info)) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_query(request.get(), &preserved_info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(preserved_info.state == XTBLOOM_REQUEST_COMPLETE);
  CHECK(preserved_info.completion_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(preserved_info.result_flags == failure_reference.flags);
  bool rejected_warm_unchanged = false;
  CUDA_CHECK(rejected_warm_owner.unchanged(rejected_warm_unchanged));
  CHECK(rejected_warm_unchanged);
  return 0;
}

bool is_cuda_buffer(const xtbloom_const_buffer_t& buffer) noexcept {
  return buffer.data != nullptr && buffer.memory_space == XTBLOOM_MEMORY_CUDA_DEVICE;
}

bool is_host_buffer(const xtbloom_const_buffer_t& buffer) noexcept {
  return buffer.data != nullptr && buffer.memory_space == XTBLOOM_MEMORY_HOST;
}

struct PlanDeleter {
  void operator()(xtbloom_plan_t* plan) const noexcept { xtbloom_plan_destroy(plan); }
};

using PlanHandle = std::unique_ptr<xtbloom_plan_t, PlanDeleter>;

int run_async_lattice_refusal_case(xtbloom_plan_t* plan, xtbloom_context_t* context,
                                   cudaStream_t stream, PublicBatch& batch,
                                   const xtbloom_compute_options_t& options,
                                   const std::vector<double>& cells,
                                   const std::vector<std::int32_t>& axes, InputLayout layout,
                                   xtbloom_status_t expected_status, const char* name,
                                   bool sanitizer_mode = false) {
  std::string scenario = std::string("plan-async-lattice/") + name;
  g_scenario = scenario.c_str();

  DeviceInputArray<double> device_cells;
  DeviceInputArray<std::int32_t> device_axes;
  CUDA_CHECK(device_cells.upload(cells));
  CUDA_CHECK(device_axes.upload(axes));
  batch.bind();
  if (layout == InputLayout::kHost) {
    batch.descriptor.cell_matrices = host_input(cells);
    batch.descriptor.periodic_axes = host_input(axes);
  } else if (layout == InputLayout::kDevice) {
    batch.descriptor.cell_matrices = device_cells.descriptor();
    batch.descriptor.periodic_axes = device_axes.descriptor();
  } else if (layout == InputLayout::kMixed) {
    batch.descriptor.cell_matrices = device_cells.descriptor();
    batch.descriptor.periodic_axes = host_input(axes);
  } else {
    batch.descriptor.cell_matrices = host_input(cells);
    batch.descriptor.periodic_axes = device_axes.descriptor();
  }

  ResultOwner result;
  CUDA_CHECK(result.bind(batch, ResultLayout::kDevice, options.flags));
  xtbloom_request_t* raw_request = nullptr;
  CHECK(xtbloom_request_create(context, &raw_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle request(raw_request);

  BlockingStreamGate gate;
  xtbloom_status_t enqueue_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  if (sanitizer_mode) {
    /* Instruction-level sanitizer instrumentation does not preserve the
     * blocked-stream watchdog's real-time bound. Keep the production enqueue,
     * staged device validation, request settlement, and publication checks,
     * but leave asynchronous return latency to the ordinary CTest path. */
    enqueue_status = xtbloom_plan_compute_enqueue(plan, &batch.descriptor, &options,
                                                  &result.descriptor, request.get());
  } else {
    CUDA_CHECK(gate.arm(stream));
    bool enqueue_returned = false;
    std::mutex enqueue_mutex;
    std::condition_variable enqueue_changed;
    std::thread submitter([&] {
      enqueue_status = xtbloom_plan_compute_enqueue(plan, &batch.descriptor, &options,
                                                    &result.descriptor, request.get());
      {
        std::lock_guard<std::mutex> lock(enqueue_mutex);
        enqueue_returned = true;
      }
      enqueue_changed.notify_one();
    });
    bool returned_while_blocked = false;
    {
      std::unique_lock<std::mutex> lock(enqueue_mutex);
      returned_while_blocked =
          enqueue_changed.wait_for(lock, kBlockedEnqueueWatchdog, [&] { return enqueue_returned; });
    }
    if (!returned_while_blocked) gate.release();
    submitter.join();
    CHECK(returned_while_blocked);
  }
  CHECK(enqueue_status == XTBLOOM_STATUS_SUCCESS);

  xtbloom_request_info_t info{};
  CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_query(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  if (sanitizer_mode) {
    CHECK(info.state == XTBLOOM_REQUEST_PENDING || info.state == XTBLOOM_REQUEST_COMPLETE);
  } else {
    CHECK(info.state == XTBLOOM_REQUEST_PENDING);
  }
  CHECK(result.descriptor.flags == kResultFlagsCanary);

  if (!sanitizer_mode) gate.release();
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
  CHECK(info.completion_status == expected_status);
  CHECK(info.result_flags == 0u);
  bool unchanged = false;
  CUDA_CHECK(result.unchanged(unchanged));
  CHECK(unchanged);
  bool guards = false;
  CUDA_CHECK(result.guards_intact(guards));
  CHECK(guards);
  CHECK(result.descriptor.flags == kResultFlagsCanary);
  return 0;
}

int test_cuda_plan_lattice_request_gate(std::int32_t device, bool sanitizer_mode = false) {
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  PublicBatch batch;
  CHECK(make_fixture_batch(2u, false, batch) == 0);
  xtbloom_compute_options_t options = make_compute_options();
  const std::vector<double> molecular_cells(18u, 0.0);
  const std::vector<std::int32_t> molecular_axes(2u, XTBLOOM_PERIODIC_AXES_NONE);
  DeviceInputArray<double> device_molecular_cells;
  DeviceInputArray<std::int32_t> device_molecular_axes;
  CUDA_CHECK(device_molecular_cells.upload(molecular_cells));
  CUDA_CHECK(device_molecular_axes.upload(molecular_axes));
  batch.bind();
  batch.descriptor.cell_matrices = device_molecular_cells.descriptor();
  batch.descriptor.periodic_axes = device_molecular_axes.descriptor();
  xtbloom_plan_t* raw_plan = nullptr;
  CHECK(xtbloom_plan_create(context.get(), &batch.descriptor, &options, &raw_plan) ==
        XTBLOOM_STATUS_SUCCESS);
  PlanHandle plan(raw_plan);

  xtbloom_workspace_query_t stable_workspace{};
  CHECK(xtbloom_workspace_query_init(&stable_workspace, sizeof(stable_workspace)) ==
        XTBLOOM_STATUS_SUCCESS);
  stable_workspace.compute_flags = options.flags;
  CHECK(xtbloom_plan_query_workspace(plan.get(), &stable_workspace) == XTBLOOM_STATUS_SUCCESS);
  CHECK(stable_workspace.host_required_bytes > 0u);

  /* Repeated molecular V4 calls remain the ordinary execution path. The
   * plan-owned lattice staging and total reusable workspace stay fixed across
   * both synchronous and asynchronous public entry points. The focused
   * sanitizer mode omits those unrelated SCC Graph launches so synccheck can
   * inspect the lattice admission/refusal path without the owner-dispositioned
   * Blackwell device-Graph signature from issue #279. */
  if (!sanitizer_mode) {
    for (int repeat = 0; repeat < 2; ++repeat) {
      batch.bind();
      batch.descriptor.cell_matrices = device_molecular_cells.descriptor();
      batch.descriptor.periodic_axes = device_molecular_axes.descriptor();
      ResultOwner result;
      CUDA_CHECK(result.bind(batch, ResultLayout::kDevice, options.flags));
      CHECK(xtbloom_plan_compute(plan.get(), &batch.descriptor, &options, &result.descriptor) ==
            XTBLOOM_STATUS_SUCCESS);
      xtbloom_workspace_query_t after{};
      CHECK(xtbloom_workspace_query_init(&after, sizeof(after)) == XTBLOOM_STATUS_SUCCESS);
      after.compute_flags = options.flags;
      CHECK(xtbloom_plan_query_workspace(plan.get(), &after) == XTBLOOM_STATUS_SUCCESS);
      CHECK(after.host_required_bytes == stable_workspace.host_required_bytes);
      CHECK(after.device_required_bytes == stable_workspace.device_required_bytes);
    }
    for (int repeat = 0; repeat < 2; ++repeat) {
      batch.bind();
      batch.descriptor.cell_matrices = device_molecular_cells.descriptor();
      batch.descriptor.periodic_axes = device_molecular_axes.descriptor();
      ResultOwner result;
      CUDA_CHECK(result.bind(batch, ResultLayout::kDevice, options.flags));
      xtbloom_request_t* raw_request = nullptr;
      CHECK(xtbloom_request_create(context.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
      RequestHandle request(raw_request);
      CHECK(xtbloom_plan_compute_enqueue(plan.get(), &batch.descriptor, &options,
                                         &result.descriptor,
                                         request.get()) == XTBLOOM_STATUS_SUCCESS);
      xtbloom_request_info_t info{};
      CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
      CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
      CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
      CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
      xtbloom_workspace_query_t after{};
      CHECK(xtbloom_workspace_query_init(&after, sizeof(after)) == XTBLOOM_STATUS_SUCCESS);
      after.compute_flags = options.flags;
      CHECK(xtbloom_plan_query_workspace(plan.get(), &after) == XTBLOOM_STATUS_SUCCESS);
      CHECK(after.host_required_bytes == stable_workspace.host_required_bytes);
      CHECK(after.device_required_bytes == stable_workspace.device_required_bytes);
    }
  }

  const std::vector<double> valid_cells{
      4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0, 4.5, 0.0, 0.0, 0.2, 5.5, 0.0, -0.1, 0.3, 6.5,
  };
  const std::vector<std::int32_t> xyz_axes(2u, XTBLOOM_PERIODIC_AXES_XYZ);
  CHECK(run_async_lattice_refusal_case(
            plan.get(), context.get(), stream.get(), batch, options, valid_cells, xyz_axes,
            InputLayout::kHost, XTBLOOM_STATUS_NOT_IMPLEMENTED, "host-xyz", sanitizer_mode) == 0);
  CHECK(run_async_lattice_refusal_case(plan.get(), context.get(), stream.get(), batch, options,
                                       valid_cells, xyz_axes, InputLayout::kDevice,
                                       XTBLOOM_STATUS_NOT_IMPLEMENTED, "device-xyz",
                                       sanitizer_mode) == 0);
  CHECK(run_async_lattice_refusal_case(
            plan.get(), context.get(), stream.get(), batch, options, valid_cells, xyz_axes,
            InputLayout::kMixed, XTBLOOM_STATUS_NOT_IMPLEMENTED, "mixed-xyz", sanitizer_mode) == 0);
  CHECK(run_async_lattice_refusal_case(plan.get(), context.get(), stream.get(), batch, options,
                                       valid_cells, xyz_axes, InputLayout::kMixedReverse,
                                       XTBLOOM_STATUS_NOT_IMPLEMENTED, "mixed-reverse-xyz",
                                       sanitizer_mode) == 0);
  const std::array<double, 9> former_divergence_probe{
      1.0, 0.0, 0.0, 1.0, 2.0097183471152322e-14, 0.0, 0.0, 0.0, 1.0,
  };
  std::vector<double> boundary_cells;
  boundary_cells.reserve(18u);
  boundary_cells.insert(boundary_cells.end(), former_divergence_probe.begin(),
                        former_divergence_probe.end());
  boundary_cells.insert(boundary_cells.end(), former_divergence_probe.begin(),
                        former_divergence_probe.end());
  CHECK(run_async_lattice_refusal_case(plan.get(), context.get(), stream.get(), batch, options,
                                       boundary_cells, xyz_axes, InputLayout::kDevice,
                                       XTBLOOM_STATUS_NOT_IMPLEMENTED,
                                       "device-binary64-boundary-probe", sanitizer_mode) == 0);
  const std::array<double, 9> threshold_cell{
      1.0, 0.0, 0.0, 1.0, 0x1p-46, 0.0, 0.0, 0.0, 1.0,
  };
  std::vector<double> threshold_cells;
  threshold_cells.reserve(18u);
  threshold_cells.insert(threshold_cells.end(), threshold_cell.begin(), threshold_cell.end());
  threshold_cells.insert(threshold_cells.end(), threshold_cell.begin(), threshold_cell.end());
  CHECK(run_async_lattice_refusal_case(plan.get(), context.get(), stream.get(), batch, options,
                                       threshold_cells, xyz_axes, InputLayout::kHost,
                                       XTBLOOM_STATUS_INVALID_ARGUMENT,
                                       "host-binary64-threshold-equality", sanitizer_mode) == 0);
  CHECK(run_async_lattice_refusal_case(plan.get(), context.get(), stream.get(), batch, options,
                                       threshold_cells, xyz_axes, InputLayout::kDevice,
                                       XTBLOOM_STATUS_INVALID_ARGUMENT,
                                       "device-binary64-threshold-equality", sanitizer_mode) == 0);
  const double above_threshold = std::nextafter(0x1p-46, std::numeric_limits<double>::infinity());
  threshold_cells[4] = above_threshold;
  threshold_cells[13] = above_threshold;
  CHECK(run_async_lattice_refusal_case(plan.get(), context.get(), stream.get(), batch, options,
                                       threshold_cells, xyz_axes, InputLayout::kHost,
                                       XTBLOOM_STATUS_NOT_IMPLEMENTED,
                                       "host-binary64-threshold-nextafter", sanitizer_mode) == 0);
  CHECK(run_async_lattice_refusal_case(plan.get(), context.get(), stream.get(), batch, options,
                                       threshold_cells, xyz_axes, InputLayout::kDevice,
                                       XTBLOOM_STATUS_NOT_IMPLEMENTED,
                                       "device-binary64-threshold-nextafter", sanitizer_mode) == 0);
  const std::array<std::pair<const char*, std::array<double, 9>>, 2> scaled_cells{{
      {"device-extreme-uniform", {1.0e100, 0.0, 0.0, 0.0, 1.0e100, 0.0, 0.0, 0.0, 1.0e100}},
      {"device-extreme-anisotropic", {1.0e5, 0.0, 0.0, 0.0, 1.0e-5, 0.0, 0.0, 0.0, 1.0}},
  }};
  for (const auto& [name, cell] : scaled_cells) {
    std::vector<double> scaled_batch_cells;
    scaled_batch_cells.reserve(18u);
    scaled_batch_cells.insert(scaled_batch_cells.end(), cell.begin(), cell.end());
    scaled_batch_cells.insert(scaled_batch_cells.end(), cell.begin(), cell.end());
    CHECK(run_async_lattice_refusal_case(
              plan.get(), context.get(), stream.get(), batch, options, scaled_batch_cells, xyz_axes,
              InputLayout::kDevice, XTBLOOM_STATUS_NOT_IMPLEMENTED, name, sanitizer_mode) == 0);
  }

  std::vector<std::int32_t> partial_axes = xyz_axes;
  partial_axes[1] = XTBLOOM_PERIODIC_AXIS_X;
  CHECK(run_async_lattice_refusal_case(plan.get(), context.get(), stream.get(), batch, options,
                                       valid_cells, partial_axes, InputLayout::kDevice,
                                       XTBLOOM_STATUS_NOT_SUPPORTED, "device-partial",
                                       sanitizer_mode) == 0);
  std::vector<std::int32_t> unknown_axes = xyz_axes;
  unknown_axes[1] = 8;
  CHECK(run_async_lattice_refusal_case(plan.get(), context.get(), stream.get(), batch, options,
                                       valid_cells, unknown_axes, InputLayout::kMixed,
                                       XTBLOOM_STATUS_INVALID_ARGUMENT, "mixed-unknown",
                                       sanitizer_mode) == 0);
  std::vector<double> invalid_molecular_cells = molecular_cells;
  invalid_molecular_cells[9] = 1.0;
  CHECK(run_async_lattice_refusal_case(plan.get(), context.get(), stream.get(), batch, options,
                                       invalid_molecular_cells, molecular_axes, InputLayout::kHost,
                                       XTBLOOM_STATUS_INVALID_ARGUMENT, "host-none-nonzero",
                                       sanitizer_mode) == 0);
  return 0;
}

enum class PlanTestMode { kFull, kRequestOnly, kSanitizer, kProfileSteadyState };

/* The context convenience entry point owns the same request/publication
 * protocol as fixed plans, but may build a topology runtime on its first call.
 * Prewarm synchronously so the blocked-stream check isolates steady-state
 * enqueue rather than setup admission. */
int test_cuda_context_enqueue(std::int32_t device, xtbloom_context_t* cpu_context,
                              const xtbloom_compute_options_t& base_options,
                              PlanTestMode mode = PlanTestMode::kFull) {
  g_scenario = "context-enqueue";
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  PublicBatch batch;
  CHECK(make_fixture_batch(4u, true, batch) == 0);
  batch.spin_channels.back() = 2;
  batch.unpaired_electrons.back() = 2;
  /* Exercise the public automatic selector through host-topology context and
   * fixed-plan reuse. Effective channels remain restricted for closed shells
   * and unrestricted for the open-shell tail system. */
  batch.spin_channels.assign(batch.spin_channels.size(), 0);
  batch.bind();
  std::vector<std::array<double, 3>> context_fields(
      static_cast<std::size_t>(batch.descriptor.batch_size),
      std::array<double, 3>{{0.001, -0.0005, 0.00025}});
  batch.set_electric_fields(context_fields);
  xtbloom_compute_options_t options = base_options;
  options.flags |= XTBLOOM_COMPUTE_POINT_CHARGE_FORCES;
  MaterializedResult reference;
  CHECK(run_cpu_reference(cpu_context, batch, options, reference) == 0);

  xtbloom_compute_options_t first_warm_options = options;
  first_warm_options.scc_start_mode = XTBLOOM_SCC_START_WARM;
  g_scenario = "context-enqueue/first-warm-rejection";
  ResultOwner first_warm_result;
  CUDA_CHECK(first_warm_result.bind(batch, ResultLayout::kMixed, first_warm_options.flags));
  xtbloom_request_t* raw_first_warm_request = nullptr;
  CHECK(xtbloom_request_create(context.get(), &raw_first_warm_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle first_warm_request(raw_first_warm_request);
  CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &first_warm_options,
                                &first_warm_result.descriptor,
                                first_warm_request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
  CHECK(std::strstr(xtbloom_get_last_error(), "existing compatible prepared runtime") != nullptr);
  xtbloom_request_info_t first_warm_info{};
  CHECK(xtbloom_request_info_init(&first_warm_info, sizeof(first_warm_info)) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_query(first_warm_request.get(), &first_warm_info) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(first_warm_info.state == XTBLOOM_REQUEST_IDLE);
  bool first_warm_unchanged = false;
  CUDA_CHECK(first_warm_result.unchanged(first_warm_unchanged));
  CHECK(first_warm_unchanged);

  if (mode == PlanTestMode::kProfileSteadyState) {
    DeviceBatchInputs inputs;
    CUDA_CHECK(inputs.upload_all(batch));
    bind_inputs(batch, &inputs, InputLayout::kMixed);
    const auto input_identity = inputs.identity();
    ResultOwner result;
    CUDA_CHECK(result.bind(batch, ResultLayout::kTorchRequest, options.flags));
    xtbloom_request_t* raw_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle request(raw_request);
    xtbloom_request_info_t info{};
    CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);

    /* Prepare the context cache and consume one asynchronous warmup before the
     * profiler range. The measured iterations therefore isolate reusable
     * same-topology admission, request completion, and caller publication. */
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &result.descriptor) ==
          XTBLOOM_STATUS_SUCCESS);
    /* Synchronous compute publishes through the descriptor. Restore the
     * canary before profiling asynchronous calls so this mode specifically
     * proves that enqueue completion uses request_info.result_flags instead. */
    result.descriptor.flags = kResultFlagsCanary;
    xtbloom_compute_options_t warm_options = options;
    warm_options.scc_start_mode = XTBLOOM_SCC_START_WARM;
    CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &warm_options,
                                  &result.descriptor, request.get()) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);

    constexpr int kProfileIterations = 10;
    CUDA_CHECK(cudaProfilerStart());
    for (int iteration = 0; iteration < kProfileIterations; ++iteration) {
      CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &warm_options,
                                    &result.descriptor, request.get()) == XTBLOOM_STATUS_SUCCESS);
      CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
      CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
      CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
      CHECK(info.result_flags == reference.flags);
    }
    CUDA_CHECK(cudaProfilerStop());
    CHECK(inputs.identity() == input_identity);
    MaterializedResult actual;
    CUDA_CHECK(result.materialize(actual));
    actual.flags = info.result_flags;
    CHECK(compare_result(result, actual, reference, warm_options) == 0);
    CHECK(result.descriptor.flags == kResultFlagsCanary);
    std::printf("context_request_profile_iterations=%d\n", kProfileIterations);
    return 0;
  }

  /* A fresh context may allocate and perform bounded setup admission, but the
   * accepted request still owns completion and publishes flags separately. */
  {
    StreamOwner first_stream;
    CUDA_CHECK(first_stream.create());
    xtbloom_status_t first_status = XTBLOOM_STATUS_INTERNAL_ERROR;
    ContextHandle first_context =
        make_context(XTBLOOM_BACKEND_CUDA, device, first_stream.get(), first_status);
    CHECK(first_status == XTBLOOM_STATUS_SUCCESS);
    ResultOwner first_result;
    CUDA_CHECK(first_result.bind(batch, ResultLayout::kHost, options.flags));
    xtbloom_batch_result_t first_submitted_result = first_result.descriptor;
    xtbloom_request_t* raw_first_request = nullptr;
    CHECK(xtbloom_request_create(first_context.get(), &raw_first_request) ==
          XTBLOOM_STATUS_SUCCESS);
    RequestHandle first_request(raw_first_request);
    CHECK(xtbloom_compute_enqueue(first_context.get(), &batch.descriptor, &options,
                                  &first_submitted_result,
                                  first_request.get()) == XTBLOOM_STATUS_SUCCESS);
    xtbloom_request_info_t first_info{};
    CHECK(xtbloom_request_info_init(&first_info, sizeof(first_info)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(first_request.get(), &first_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(first_info.completion_status == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult first_actual;
    CUDA_CHECK(first_result.materialize(first_actual));
    first_actual.flags = first_info.result_flags;
    CHECK(compare_result(first_result, first_actual, reference, options) == 0);
    CHECK(first_submitted_result.flags == kResultFlagsCanary);
  }

  ResultOwner prewarm_result;
  CUDA_CHECK(prewarm_result.bind(batch, ResultLayout::kDevice, options.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &prewarm_result.descriptor) ==
        XTBLOOM_STATUS_SUCCESS);
  xtbloom_compute_options_t warm_options = options;
  warm_options.scc_start_mode = XTBLOOM_SCC_START_WARM;

  if (mode != PlanTestMode::kSanitizer) {
    /* An oversized reverse-mixed payload cannot be compacted without reading
     * device descriptor offsets. Reject it before the same-topology comparison
     * is queued, even when earlier owner-stream work is deliberately blocked. */
    PublicBatch oversized = batch;
    constexpr std::size_t kContextPayloadOffset = 4096u;
    const std::vector<std::uint8_t> compact_payload = oversized.interaction_payload;
    oversized.interaction_payload.assign(64u * 1024u, UINT8_C(0x5a));
    for (std::size_t system = 0; system < oversized.interactions.size(); ++system) {
      const std::size_t compact_offset = system * 32u;
      const std::size_t gapped_offset = kContextPayloadOffset + system * 64u;
      std::memcpy(oversized.interaction_payload.data() + gapped_offset,
                  compact_payload.data() + compact_offset, 32u);
      oversized.interactions[system].payload_offset = gapped_offset;
    }
    oversized.bind();
    DeviceBatchInputs oversized_inputs;
    CUDA_CHECK(oversized_inputs.upload_all(oversized));
    oversized.descriptor.interaction_descriptors = oversized_inputs.interactions_.descriptor();
    ResultOwner oversized_result;
    CUDA_CHECK(oversized_result.bind(oversized, ResultLayout::kDevice, options.flags));
    xtbloom_request_t* raw_oversized_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_oversized_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle oversized_request(raw_oversized_request);
    BlockingStreamGate oversized_gate;
    CUDA_CHECK(oversized_gate.arm(stream.get()));
    xtbloom_status_t oversized_status = XTBLOOM_STATUS_INTERNAL_ERROR;
    bool oversized_returned = false;
    bool oversized_diagnostic_matches = false;
    std::mutex oversized_mutex;
    std::condition_variable oversized_changed;
    std::thread oversized_submitter([&] {
      oversized_status =
          xtbloom_compute_enqueue(context.get(), &oversized.descriptor, &options,
                                  &oversized_result.descriptor, oversized_request.get());
      const char* const diagnostic = xtbloom_get_last_error();
      const bool diagnostic_matches =
          diagnostic != nullptr &&
          std::strstr(diagnostic, "fixed released payload capacity") != nullptr;
      {
        std::lock_guard<std::mutex> lock(oversized_mutex);
        oversized_diagnostic_matches = diagnostic_matches;
        oversized_returned = true;
      }
      oversized_changed.notify_one();
    });
    bool oversized_returned_while_blocked = false;
    {
      std::unique_lock<std::mutex> lock(oversized_mutex);
      oversized_returned_while_blocked = oversized_changed.wait_for(
          lock, kBlockedEnqueueWatchdog, [&] { return oversized_returned; });
    }
    if (!oversized_returned_while_blocked) oversized_gate.release();
    oversized_submitter.join();
    CHECK(oversized_returned_while_blocked);
    CHECK(oversized_status == XTBLOOM_STATUS_NOT_SUPPORTED);
    CHECK(oversized_diagnostic_matches);
    xtbloom_request_info_t oversized_info{};
    CHECK(xtbloom_request_info_init(&oversized_info, sizeof(oversized_info)) ==
          XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_query(oversized_request.get(), &oversized_info) ==
          XTBLOOM_STATUS_SUCCESS);
    CHECK(oversized_info.state == XTBLOOM_REQUEST_IDLE);
    bool oversized_unchanged = false;
    CUDA_CHECK(oversized_result.unchanged(oversized_unchanged));
    CHECK(oversized_unchanged);
    oversized_gate.release();
  }

  for (const auto [layout, name] :
       {std::pair{InputLayout::kHost, "host"}, std::pair{InputLayout::kDevice, "device"},
        std::pair{InputLayout::kMixed, "mixed"}}) {
    std::string scenario = std::string("context-enqueue/") + name;
    g_scenario = scenario.c_str();
    for (int repeat = 0; repeat < 3; ++repeat) {
      PublicBatch placed = batch;
      /* Auto and its explicit 1/2 channels are the same topology and WARM epoch.
       * The third call returns to auto after an explicit-channel checkpoint. */
      if (repeat == 1) {
        for (std::size_t system = 0; system < placed.spin_channels.size(); ++system) {
          placed.spin_channels[system] = placed.unpaired_electrons[system] == 0 ? 1 : 2;
        }
        placed.bind();
      }
      const auto& placed_options = repeat == 0 ? options : warm_options;
      DeviceBatchInputs placed_inputs;
      CUDA_CHECK(placed_inputs.upload_all(placed));
      bind_inputs(placed, &placed_inputs, layout);
      ResultOwner placed_result;
      CUDA_CHECK(placed_result.bind(placed, ResultLayout::kDevice, options.flags));
      xtbloom_request_t* raw_placed_request = nullptr;
      CHECK(xtbloom_request_create(context.get(), &raw_placed_request) == XTBLOOM_STATUS_SUCCESS);
      RequestHandle placed_request(raw_placed_request);
      CHECK(xtbloom_compute_enqueue(context.get(), &placed.descriptor, &placed_options,
                                    &placed_result.descriptor,
                                    placed_request.get()) == XTBLOOM_STATUS_SUCCESS);
      xtbloom_request_info_t placed_info{};
      CHECK(xtbloom_request_info_init(&placed_info, sizeof(placed_info)) == XTBLOOM_STATUS_SUCCESS);
      CHECK(xtbloom_request_wait(placed_request.get(), &placed_info) == XTBLOOM_STATUS_SUCCESS);
      /* A successful wait clears the thread-local error even when the accepted
       * computation fails; retain its request-owned diagnostic before teardown. */
      if (placed_info.completion_status != XTBLOOM_STATUS_SUCCESS) {
        std::fprintf(stderr, "context enqueue completion status %d: %s\n",
                     static_cast<int>(placed_info.completion_status),
                     xtbloom_request_get_error(placed_request.get()));
      }
      CHECK(placed_info.completion_status == XTBLOOM_STATUS_SUCCESS);
      MaterializedResult placed_actual;
      CUDA_CHECK(placed_result.materialize(placed_actual));
      placed_actual.flags = placed_info.result_flags;
      CHECK(compare_result(placed_result, placed_actual, reference, options) == 0);
      CHECK(placed_result.descriptor.flags == kResultFlagsCanary);
    }
  }
  g_scenario = "context-enqueue";

  /* Topology ownership and numerical placement are independent. A changed
   * host topology with device numerical leaves must build a new context
   * runtime instead of being mistaken for an invalid fixed-topology reuse. */
  if (mode != PlanTestMode::kSanitizer) {
    PublicBatch hybrid = batch;
    /* Keep every declared extent and compute-policy field unchanged so the
     * old numerical-placement-sensitive probe would incorrectly select the
     * fixed-topology path instead of rebuilding this legitimate topology. */
    hybrid.molecular_charges.front() += 2.0;
    hybrid.bind();
    xtbloom_compute_options_t hybrid_options = options;
    MaterializedResult hybrid_reference;
    CHECK(run_cpu_reference(cpu_context, hybrid, hybrid_options, hybrid_reference) == 0);
    DeviceBatchInputs hybrid_inputs;
    CUDA_CHECK(hybrid_inputs.upload_all(hybrid));
    bind_inputs(hybrid, &hybrid_inputs, InputLayout::kMixed);
    /* Mixed placement already leaves some numerical fields on host. Force the
     * principal geometry leaf to device while restoring every topology leaf
     * to its host descriptor image. */
    hybrid.descriptor.atom_offsets = host_input(hybrid.atom_offsets);
    hybrid.descriptor.atomic_numbers = host_input(hybrid.atomic_numbers);
    hybrid.descriptor.molecular_charges = host_input(hybrid.molecular_charges);
    hybrid.descriptor.unpaired_electrons = host_input(hybrid.unpaired_electrons);
    hybrid.descriptor.spin_channels = host_input(hybrid.spin_channels);
    hybrid.descriptor.point_charge_offsets = host_input(hybrid.point_charge_offsets);
    hybrid.descriptor.charge_response_offsets = host_input(hybrid.charge_response_offsets);
    ResultOwner hybrid_result;
    CUDA_CHECK(hybrid_result.bind(hybrid, ResultLayout::kMixed, hybrid_options.flags));
    xtbloom_request_t* raw_hybrid_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_hybrid_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle hybrid_request(raw_hybrid_request);
    CHECK(xtbloom_compute_enqueue(context.get(), &hybrid.descriptor, &hybrid_options,
                                  &hybrid_result.descriptor,
                                  hybrid_request.get()) == XTBLOOM_STATUS_SUCCESS);
    xtbloom_request_info_t hybrid_info{};
    CHECK(xtbloom_request_info_init(&hybrid_info, sizeof(hybrid_info)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(hybrid_request.get(), &hybrid_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(hybrid_info.completion_status == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult hybrid_actual;
    CUDA_CHECK(hybrid_result.materialize(hybrid_actual));
    hybrid_actual.flags = hybrid_info.result_flags;
    CHECK(compare_result(hybrid_result, hybrid_actual, hybrid_reference, hybrid_options) == 0);

    /* Restore the original topology for the same-shape device comparison and
     * blocked-stream steady-state cases below. */
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &prewarm_result.descriptor) ==
          XTBLOOM_STATUS_SUCCESS);
  }

  if (mode != PlanTestMode::kSanitizer) {
    /* A device descriptor with a declared response extent that differs from
     * the prepared dense topology must enter bounded staging validation, not
     * the deferred same-shape comparison. Rejection remains pre-admission and
     * preserves the reusable request's public snapshot and every output. */
    PublicBatch response_changed = batch;
    CHECK(response_changed.descriptor.total_charge_response_elements > 1);
    --response_changed.descriptor.total_charge_response_elements;
    response_changed.charge_response_matrix.pop_back();
    response_changed.charge_response_offsets.back() =
        response_changed.descriptor.total_charge_response_elements;
    response_changed.bind();
    DeviceBatchInputs response_inputs;
    CUDA_CHECK(response_inputs.upload_all(response_changed));
    bind_inputs(response_changed, &response_inputs, InputLayout::kDevice);
    ResultOwner response_result;
    CUDA_CHECK(response_result.bind(response_changed, ResultLayout::kDevice, options.flags));
    xtbloom_request_t* raw_response_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_response_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle response_request(raw_response_request);
    CHECK(xtbloom_compute_enqueue(context.get(), &response_changed.descriptor, &options,
                                  &response_result.descriptor,
                                  response_request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
    xtbloom_request_info_t response_info{};
    CHECK(xtbloom_request_info_init(&response_info, sizeof(response_info)) ==
          XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_query(response_request.get(), &response_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(response_info.state == XTBLOOM_REQUEST_IDLE);
    bool response_unchanged = false;
    CUDA_CHECK(response_result.unchanged(response_unchanged));
    CHECK(response_unchanged);
  }

  /* Same-shape device topology is compared on the owner stream. Mutating one
   * immutable field therefore admits successfully and completes with a
   * deferred INVALID_ARGUMENT while every result sentinel remains untouched. */
  {
    PublicBatch mismatch_batch = batch;
    DeviceBatchInputs mismatch_inputs;
    CUDA_CHECK(mismatch_inputs.upload_all(mismatch_batch));
    bind_inputs(mismatch_batch, &mismatch_inputs, InputLayout::kDevice);
    ResultOwner mismatch_result;
    CUDA_CHECK(mismatch_result.bind(mismatch_batch, ResultLayout::kDevice, options.flags));
    xtbloom_request_t* raw_mismatch_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_mismatch_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle mismatch_request(raw_mismatch_request);
    /* Zero is a valid automatic selector, not a topology corruption. */
    CUDA_CHECK(cudaMemsetAsync(const_cast<void*>(mismatch_batch.descriptor.spin_channels.data),
                               0xff, mismatch_batch.descriptor.spin_channels.size_bytes,
                               stream.get()));
    CHECK(xtbloom_compute_enqueue(context.get(), &mismatch_batch.descriptor, &warm_options,
                                  &mismatch_result.descriptor,
                                  mismatch_request.get()) == XTBLOOM_STATUS_SUCCESS);
    xtbloom_request_info_t mismatch_info{};
    CHECK(xtbloom_request_info_init(&mismatch_info, sizeof(mismatch_info)) ==
          XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(mismatch_request.get(), &mismatch_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(mismatch_info.completion_status == XTBLOOM_STATUS_INVALID_ARGUMENT);
    CHECK(std::strstr(xtbloom_request_get_error(mismatch_request.get()),
                      "does not match the fixed CUDA plan topology") != nullptr);
    bool mismatch_unchanged = false;
    CUDA_CHECK(mismatch_result.unchanged(mismatch_unchanged));
    CHECK(mismatch_unchanged);
  }

  batch.perturb(0.003);
  CHECK(run_cpu_reference(cpu_context, batch, options, reference) == 0);
  DeviceBatchInputs blocked_interaction_inputs;
  CUDA_CHECK(blocked_interaction_inputs.upload_numerical(batch));
  /* Keep topology and the field payload on host while borrowing only the
   * interaction descriptors from device memory. The blocked request below
   * therefore covers compact reverse-mixed context enqueue. */
  batch.descriptor.interaction_descriptors = blocked_interaction_inputs.interactions_.descriptor();
  ResultOwner result;
  CUDA_CHECK(result.bind(batch, ResultLayout::kDevice, options.flags));
  xtbloom_batch_result_t submitted_result = result.descriptor;
  /* These owners must outlive the reusable request because an early test
   * return after enqueue is settled by the request destructor. */
  ResultOwner warm_result;
  ResultOwner second_warm_result;
  ResultOwner post_destroy_warm_result;
  xtbloom_batch_result_t submitted_warm_result{};
  xtbloom_request_t* raw_request = nullptr;
  CHECK(xtbloom_request_create(context.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle request(raw_request);

  /* A request is permanently bound to its creating context. Rejection occurs
   * before either request or output state changes. */
  {
    StreamOwner other_stream;
    CUDA_CHECK(other_stream.create());
    xtbloom_status_t other_status = XTBLOOM_STATUS_INTERNAL_ERROR;
    ContextHandle other_context =
        make_context(XTBLOOM_BACKEND_CUDA, device, other_stream.get(), other_status);
    CHECK(other_status == XTBLOOM_STATUS_SUCCESS);
    xtbloom_request_t* raw_other_request = nullptr;
    CHECK(xtbloom_request_create(other_context.get(), &raw_other_request) ==
          XTBLOOM_STATUS_SUCCESS);
    RequestHandle other_request(raw_other_request);
    CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &options, &submitted_result,
                                  other_request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
    xtbloom_request_info_t other_info{};
    CHECK(xtbloom_request_info_init(&other_info, sizeof(other_info)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_query(other_request.get(), &other_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(other_info.state == XTBLOOM_REQUEST_IDLE);
  }

  xtbloom_request_info_t info{};
  CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);

  /* Deferred topology rejection is semantic and preserves the preceding
   * checkpoint. Restore the valid topology, then consume it successfully. */
  g_scenario = "request-lifecycle/topology-rejection-retains-warm";
  ResultOwner retained_warm_result;
  CUDA_CHECK(retained_warm_result.bind(batch, ResultLayout::kDevice, warm_options.flags));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &warm_options,
                        &retained_warm_result.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult retained_warm;
  CUDA_CHECK(retained_warm_result.materialize(retained_warm));
  CHECK(retained_warm.statuses[0] == XTBLOOM_STATUS_SUCCESS);

  /* Exact ABI-v1 storage ensures asynchronous settlement cannot read the
   * optional suffixes after enqueue has returned. */
  alignas(xtbloom_compute_options_t) std::array<unsigned char, XTBLOOM_COMPUTE_OPTIONS_V1_SIZE>
      short_options_storage{};
  std::memcpy(short_options_storage.data(), &options, short_options_storage.size());
  auto* const short_options =
      reinterpret_cast<xtbloom_compute_options_t*>(short_options_storage.data());
  short_options->struct_size = XTBLOOM_COMPUTE_OPTIONS_V1_SIZE;
  alignas(xtbloom_batch_result_t) std::array<unsigned char, XTBLOOM_BATCH_RESULT_V1_SIZE>
      short_result_storage{};
  std::memcpy(short_result_storage.data(), &submitted_result, short_result_storage.size());
  auto* const short_result = reinterpret_cast<xtbloom_batch_result_t*>(short_result_storage.data());
  short_result->struct_size = XTBLOOM_BATCH_RESULT_V1_SIZE;

  BlockingStreamGate gate;
  if (mode != PlanTestMode::kSanitizer) CUDA_CHECK(gate.arm(stream.get()));
  xtbloom_status_t enqueue_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  if (mode == PlanTestMode::kSanitizer) {
    enqueue_status = xtbloom_compute_enqueue(context.get(), &batch.descriptor, short_options,
                                             short_result, request.get());
  } else {
    bool enqueue_returned = false;
    std::mutex enqueue_mutex;
    std::condition_variable enqueue_changed;
    std::thread submitter([&] {
      enqueue_status = xtbloom_compute_enqueue(context.get(), &batch.descriptor, short_options,
                                               short_result, request.get());
      {
        std::lock_guard<std::mutex> lock(enqueue_mutex);
        enqueue_returned = true;
      }
      enqueue_changed.notify_one();
    });
    bool returned_while_blocked = false;
    {
      std::unique_lock<std::mutex> lock(enqueue_mutex);
      returned_while_blocked =
          enqueue_changed.wait_for(lock, kBlockedEnqueueWatchdog, [&] { return enqueue_returned; });
    }
    if (!returned_while_blocked) gate.release();
    submitter.join();
    CHECK(returned_while_blocked);
  }
  CHECK(enqueue_status == XTBLOOM_STATUS_SUCCESS);
  short_options->flags = 0u;
  short_result->energies.data = nullptr;
  CHECK(xtbloom_request_query(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  if (mode == PlanTestMode::kSanitizer) {
    CHECK(info.state == XTBLOOM_REQUEST_PENDING || info.state == XTBLOOM_REQUEST_COMPLETE);
  } else {
    CHECK(info.state == XTBLOOM_REQUEST_PENDING);
  }
  CHECK(short_result->flags == kResultFlagsCanary);

  if (mode != PlanTestMode::kSanitizer) {
    ResultOwner busy_result;
    CUDA_CHECK(busy_result.bind(batch, ResultLayout::kHost, options.flags));
    /* Static request validation precedes reservation. Even while this request
     * is pending, malformed descriptors retain their own diagnostics instead
     * of being masked by the busy state. A valid WARM reaches request/cache
     * single-flight admission and reports the pending operation. */
    PublicBatch pending_invalid = batch;
    pending_invalid.bind();
    pending_invalid.descriptor.atom_offsets.size_bytes = 0u;
    ResultOwner pending_invalid_result;
    CUDA_CHECK(pending_invalid_result.bind(pending_invalid, ResultLayout::kHost, options.flags));
    CHECK(xtbloom_compute_enqueue(context.get(), &pending_invalid.descriptor, &options,
                                  &pending_invalid_result.descriptor,
                                  request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
    CHECK(std::strstr(xtbloom_get_last_error(), "atom_offsets") != nullptr);
    bool pending_invalid_unchanged = false;
    CUDA_CHECK(pending_invalid_result.unchanged(pending_invalid_unchanged));
    CHECK(pending_invalid_unchanged);
    CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &warm_options,
                                  &busy_result.descriptor,
                                  request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
    CHECK(std::strstr(xtbloom_get_last_error(), "pending or submitting") != nullptr);
    bool pending_warm_unchanged = false;
    CUDA_CHECK(busy_result.unchanged(pending_warm_unchanged));
    CHECK(pending_warm_unchanged);
    CHECK(xtbloom_request_query(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.state == XTBLOOM_REQUEST_PENDING);

    xtbloom_request_t* raw_busy_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_busy_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle busy_request(raw_busy_request);
    CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &options,
                                  &busy_result.descriptor,
                                  busy_request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
    xtbloom_request_info_t busy_info{};
    CHECK(xtbloom_request_info_init(&busy_info, sizeof(busy_info)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_query(busy_request.get(), &busy_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(busy_info.state == XTBLOOM_REQUEST_IDLE);
    CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &busy_result.descriptor) ==
          XTBLOOM_STATUS_INVALID_ARGUMENT);
    bool busy_unchanged = false;
    CUDA_CHECK(busy_result.unchanged(busy_unchanged));
    CHECK(busy_unchanged);
  }

  if (mode != PlanTestMode::kSanitizer) gate.release();
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
  CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.result_flags == reference.flags);
  MaterializedResult actual;
  CUDA_CHECK(result.materialize(actual));
  actual.flags = info.result_flags;
  CHECK(compare_result(result, actual, reference, options) == 0);
  CHECK(short_result->flags == kResultFlagsCanary);

  /* A successful async FRESH publishes one strict token. Consume it on the
   * blocked owner stream at changed geometry, prove nonblocking admission and
   * request-only flag publication, then compare to an independent FRESH/CPU
   * result. */
  batch.perturb(0.0015);
  CHECK(run_cpu_reference(cpu_context, batch, options, reference) == 0);
  StreamOwner independent_stream;
  CUDA_CHECK(independent_stream.create());
  xtbloom_status_t independent_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle independent_context =
      make_context(XTBLOOM_BACKEND_CUDA, device, independent_stream.get(), independent_status);
  CHECK(independent_status == XTBLOOM_STATUS_SUCCESS);
  ResultOwner independent_fresh_result;
  CUDA_CHECK(independent_fresh_result.bind(batch, ResultLayout::kMixed, options.flags));
  CHECK(xtbloom_compute(independent_context.get(), &batch.descriptor, &options,
                        &independent_fresh_result.descriptor) == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult independent_fresh;
  CUDA_CHECK(independent_fresh_result.materialize(independent_fresh));
  CHECK(compare_result(independent_fresh_result, independent_fresh, reference, options) == 0);
  CUDA_CHECK(warm_result.bind(batch, ResultLayout::kTorchRequest, warm_options.flags));
  submitted_warm_result = warm_result.descriptor;
  BlockingStreamGate warm_gate;
  if (mode != PlanTestMode::kSanitizer) CUDA_CHECK(warm_gate.arm(stream.get()));
  CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &warm_options,
                                &submitted_warm_result, request.get()) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_query(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  if (mode == PlanTestMode::kSanitizer) {
    CHECK(info.state == XTBLOOM_REQUEST_PENDING || info.state == XTBLOOM_REQUEST_COMPLETE);
  } else {
    CHECK(info.state == XTBLOOM_REQUEST_PENDING);
    bool warm_host_unchanged = false;
    CUDA_CHECK(warm_result.torch_host_diagnostics_unchanged(warm_host_unchanged));
    CHECK(warm_host_unchanged);
    warm_gate.release();
  }
  CHECK(submitted_warm_result.flags == kResultFlagsCanary);
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
  CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.result_flags == reference.flags);
  MaterializedResult warm_actual;
  CUDA_CHECK(warm_result.materialize(warm_actual));
  warm_actual.flags = info.result_flags;
  independent_fresh.flags = info.result_flags;
  CHECK(compare_result(warm_result, warm_actual, independent_fresh, warm_options) == 0);
  for (std::size_t system = 0; system < warm_actual.iterations.size(); ++system) {
    CHECK(warm_actual.iterations[system] <= independent_fresh.iterations[system]);
  }
  CHECK(submitted_warm_result.flags == kResultFlagsCanary);

  /* A successful WARM publishes the next token, so the same request can
   * consume a second changed-geometry checkpoint without a FRESH reseed. */
  batch.perturb(0.0005);
  CHECK(run_cpu_reference(cpu_context, batch, options, reference) == 0);
  CUDA_CHECK(second_warm_result.bind(batch, ResultLayout::kDevice, warm_options.flags));
  CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &warm_options,
                                &second_warm_result.descriptor,
                                request.get()) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult second_warm_actual;
  CUDA_CHECK(second_warm_result.materialize(second_warm_actual));
  second_warm_actual.flags = info.result_flags;
  CHECK(compare_result(second_warm_result, second_warm_actual, reference, warm_options) == 0);

  /* A host-side call-level validation failure rolls the reusable request back
   * to its preceding COMPLETE snapshot and preserves every caller byte. */
  PublicBatch invalid = batch;
  invalid.bind();
  invalid.descriptor.atom_offsets.size_bytes = 0u;
  ResultOwner invalid_result;
  CUDA_CHECK(invalid_result.bind(invalid, ResultLayout::kHost, options.flags));
  CHECK(xtbloom_compute_enqueue(context.get(), &invalid.descriptor, &options,
                                &invalid_result.descriptor,
                                request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
  xtbloom_request_info_t preserved_info{};
  CHECK(xtbloom_request_info_init(&preserved_info, sizeof(preserved_info)) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_query(request.get(), &preserved_info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(preserved_info.state == XTBLOOM_REQUEST_COMPLETE);
  CHECK(preserved_info.completion_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(preserved_info.result_flags == reference.flags);
  bool invalid_unchanged = false;
  CUDA_CHECK(invalid_result.unchanged(invalid_unchanged));
  CHECK(invalid_unchanged);

  /* A host topology change is synchronously canonicalized and replaces the
   * context convenience runtime before the accepted request is published. */
  PublicBatch changed;
  CHECK(make_fixture_batch(2u, false, changed) == 0);
  MaterializedResult changed_reference;
  CHECK(run_cpu_reference(cpu_context, changed, base_options, changed_reference) == 0);
  ResultOwner changed_result;
  CUDA_CHECK(changed_result.bind(changed, ResultLayout::kMixed, base_options.flags));
  {
    /* Keep the request inside the result owner's lifetime so every early
     * return settles native work before the borrowed output storage dies. */
    xtbloom_request_t* raw_changed_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_changed_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle changed_request(raw_changed_request);
    CHECK(xtbloom_compute_enqueue(context.get(), &changed.descriptor, &base_options,
                                  &changed_result.descriptor,
                                  changed_request.get()) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(changed_request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  }
  MaterializedResult changed_actual;
  CUDA_CHECK(changed_result.materialize(changed_actual));
  changed_actual.flags = info.result_flags;
  CHECK(compare_result(changed_result, changed_actual, changed_reference, base_options) == 0);

  if (mode != PlanTestMode::kSanitizer) {
    /* Request destruction is an exact completion boundary for a pending WARM
     * submission. Its successful settlement publishes the next checkpoint,
     * which a different reusable request can consume immediately. */
    xtbloom_compute_options_t changed_warm_options = base_options;
    changed_warm_options.scc_start_mode = XTBLOOM_SCC_START_WARM;
    changed.perturb(0.002);
    CHECK(run_cpu_reference(cpu_context, changed, base_options, changed_reference) == 0);
    ResultOwner destroy_result;
    CUDA_CHECK(destroy_result.bind(changed, ResultLayout::kDevice, changed_warm_options.flags));
    xtbloom_request_t* raw_destroy_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_destroy_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle destroy_request(raw_destroy_request);
    CHECK(xtbloom_compute_enqueue(context.get(), &changed.descriptor, &changed_warm_options,
                                  &destroy_result.descriptor,
                                  destroy_request.get()) == XTBLOOM_STATUS_SUCCESS);
    destroy_request.reset();
    MaterializedResult destroy_actual;
    CUDA_CHECK(destroy_result.materialize(destroy_actual));
    destroy_actual.flags = changed_reference.flags;
    CHECK(compare_result(destroy_result, destroy_actual, changed_reference, changed_warm_options) ==
          0);
    CHECK(destroy_result.descriptor.flags == kResultFlagsCanary);

    changed.perturb(0.0005);
    CHECK(run_cpu_reference(cpu_context, changed, base_options, changed_reference) == 0);
    CUDA_CHECK(
        post_destroy_warm_result.bind(changed, ResultLayout::kMixed, changed_warm_options.flags));
    CHECK(xtbloom_compute_enqueue(context.get(), &changed.descriptor, &changed_warm_options,
                                  &post_destroy_warm_result.descriptor,
                                  request.get()) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult post_destroy_warm_actual;
    CUDA_CHECK(post_destroy_warm_result.materialize(post_destroy_warm_actual));
    post_destroy_warm_actual.flags = info.result_flags;
    CHECK(compare_result(post_destroy_warm_result, post_destroy_warm_actual, changed_reference,
                         changed_warm_options) == 0);
  }
  return 0;
}

/* Fixed-topology CUDA plans reuse the prepared runtime, expose host/device
 * workspace queries that differ by requested properties, and reject topology
 * mismatches before output mutation (matching the CPU plan contract). */
int test_cuda_plan_api(std::int32_t device, xtbloom_context_t* cpu_context,
                       const xtbloom_compute_options_t& base_options,
                       PlanTestMode mode = PlanTestMode::kFull) {
  g_scenario = "plan-api";
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  xtbloom_compute_options_t options = base_options;

  if (mode == PlanTestMode::kFull) {
    PublicBatch batch;
    CHECK(make_fixture_batch(4u, false, batch) == 0);

    MaterializedResult reference;
    CHECK(run_cpu_reference(cpu_context, batch, options, reference) == 0);

    /* Plan identity is canonicalized by the CUDA owner, so a plan accepts the
     * same all-device topology descriptors as xtbloom_compute. */
    DeviceBatchInputs device_inputs;
    CUDA_CHECK(device_inputs.upload_all(batch));
    bind_inputs(batch, &device_inputs, InputLayout::kDevice);
    CHECK(verify_input_layout(batch, InputLayout::kDevice, false) == 0);

    /* CUDA pointer ownership is checked before topology staging reads a buffer.
     * A device pointer tagged as HOST must fail plan creation transactionally. */
    xtbloom_batch_t mislabeled = batch.descriptor;
    mislabeled.atom_offsets.memory_space = XTBLOOM_MEMORY_HOST;
    xtbloom_plan_t* raw_mislabeled_plan = reinterpret_cast<xtbloom_plan_t*>(UINTPTR_MAX);
    CHECK(xtbloom_plan_create(context.get(), &mislabeled, &options, &raw_mislabeled_plan) ==
          XTBLOOM_STATUS_INVALID_ARGUMENT);
    CHECK(raw_mislabeled_plan == nullptr);

    xtbloom_plan_t* raw_plan = nullptr;
    CHECK(xtbloom_plan_create(context.get(), &batch.descriptor, &options, &raw_plan) ==
          XTBLOOM_STATUS_SUCCESS);
    CHECK(raw_plan != nullptr);
    PlanHandle plan(raw_plan);

    /* Host workspace is nonzero and well-aligned; the CUDA runtime reserves
     * device workspace that grows when forces are requested. */
    xtbloom_workspace_query_t query{};
    CHECK(xtbloom_workspace_query_init(&query, sizeof(query)) == XTBLOOM_STATUS_SUCCESS);
    query.compute_flags = options.flags;
    CHECK(xtbloom_plan_query_workspace(plan.get(), &query) == XTBLOOM_STATUS_SUCCESS);
    CHECK(query.host_required_bytes > 0u);
    CHECK(query.host_required_alignment >= 8u);
    CHECK(query.device_required_bytes > 0u);
    CHECK(query.device_required_alignment >= 8u);

    /* Topology-only preparation reserves the released compact field image.
     * Attaching one device-backed field per peer on the first compute must not
     * grow the fixed plan or change either retained workspace query. */
    std::vector<std::array<double, 3>> plan_fields(
        static_cast<std::size_t>(batch.descriptor.batch_size),
        std::array<double, 3>{{0.001, -0.0005, 0.00025}});
    batch.set_electric_fields(plan_fields);
    CHECK(run_cpu_reference(cpu_context, batch, options, reference) == 0);
    CUDA_CHECK(device_inputs.upload_numerical(batch));
    const std::vector<std::uint8_t> compact_plan_payload = batch.interaction_payload;
    constexpr std::size_t kPlanPayloadOffset = 4096u;
    batch.interaction_payload.assign(64u * 1024u, UINT8_C(0x3c));
    for (std::size_t system = 0; system < plan_fields.size(); ++system) {
      const std::size_t compact_offset = system * 32u;
      const std::size_t gapped_offset = kPlanPayloadOffset + system * 64u;
      std::memcpy(batch.interaction_payload.data() + gapped_offset,
                  compact_plan_payload.data() + compact_offset, 32u);
      batch.interactions[system].payload_offset = gapped_offset;
    }
    batch.bind();
    CUDA_CHECK(device_inputs.upload_numerical(batch));
    bind_inputs(batch, &device_inputs, InputLayout::kMixed);
    {
      ResultOwner field_owner;
      CUDA_CHECK(field_owner.bind(batch, ResultLayout::kHost, options.flags));
      CHECK(xtbloom_plan_compute(plan.get(), &batch.descriptor, &options,
                                 &field_owner.descriptor) == XTBLOOM_STATUS_SUCCESS);
      MaterializedResult field_actual;
      CUDA_CHECK(field_owner.materialize(field_actual));
      CHECK(compare_result(field_owner, field_actual, reference, options) == 0);
    }
    xtbloom_workspace_query_t field_query{};
    CHECK(xtbloom_workspace_query_init(&field_query, sizeof(field_query)) ==
          XTBLOOM_STATUS_SUCCESS);
    field_query.compute_flags = options.flags;
    CHECK(xtbloom_plan_query_workspace(plan.get(), &field_query) == XTBLOOM_STATUS_SUCCESS);
    CHECK(field_query.host_required_bytes == query.host_required_bytes);
    CHECK(field_query.host_required_alignment == query.host_required_alignment);
    CHECK(field_query.device_required_bytes == query.device_required_bytes);
    CHECK(field_query.device_required_alignment == query.device_required_alignment);

    xtbloom_compute_options_t energy_options = options;
    energy_options.flags = XTBLOOM_COMPUTE_ENERGY;
    xtbloom_plan_t* raw_energy_plan = nullptr;
    CHECK(xtbloom_plan_create(context.get(), &batch.descriptor, &energy_options,
                              &raw_energy_plan) == XTBLOOM_STATUS_SUCCESS);
    CHECK(raw_energy_plan != nullptr);
    PlanHandle energy_plan(raw_energy_plan);

    xtbloom_workspace_query_t energy_query{};
    CHECK(xtbloom_workspace_query_init(&energy_query, sizeof(energy_query)) ==
          XTBLOOM_STATUS_SUCCESS);
    energy_query.compute_flags = XTBLOOM_COMPUTE_ENERGY;
    CHECK(xtbloom_plan_query_workspace(energy_plan.get(), &energy_query) == XTBLOOM_STATUS_SUCCESS);
    CHECK(energy_query.host_required_bytes > 0u);
    CHECK(query.device_required_bytes >= energy_query.device_required_bytes);

    /* Point-charge forces need the CUDA force arenas even when QM forces are
     * not requested. Compare two plans over the exact same embedded topology so
     * the property flag is the only source of the workspace-size difference. */
    PublicBatch qmmm_batch;
    CHECK(make_fixture_batch(4u, true, qmmm_batch) == 0);
    xtbloom_compute_options_t qmmm_energy_options = options;
    qmmm_energy_options.flags = XTBLOOM_COMPUTE_ENERGY;
    xtbloom_plan_t* raw_qmmm_energy_plan = nullptr;
    CHECK(xtbloom_plan_create(context.get(), &qmmm_batch.descriptor, &qmmm_energy_options,
                              &raw_qmmm_energy_plan) == XTBLOOM_STATUS_SUCCESS);
    CHECK(raw_qmmm_energy_plan != nullptr);
    PlanHandle qmmm_energy_plan(raw_qmmm_energy_plan);

    xtbloom_workspace_query_t qmmm_energy_query{};
    CHECK(xtbloom_workspace_query_init(&qmmm_energy_query, sizeof(qmmm_energy_query)) ==
          XTBLOOM_STATUS_SUCCESS);
    qmmm_energy_query.compute_flags = qmmm_energy_options.flags;
    CHECK(xtbloom_plan_query_workspace(qmmm_energy_plan.get(), &qmmm_energy_query) ==
          XTBLOOM_STATUS_SUCCESS);

    xtbloom_compute_options_t qmmm_point_force_options = options;
    qmmm_point_force_options.flags = XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_POINT_CHARGE_FORCES;
    xtbloom_plan_t* raw_qmmm_point_force_plan = nullptr;
    CHECK(xtbloom_plan_create(context.get(), &qmmm_batch.descriptor, &qmmm_point_force_options,
                              &raw_qmmm_point_force_plan) == XTBLOOM_STATUS_SUCCESS);
    CHECK(raw_qmmm_point_force_plan != nullptr);
    PlanHandle qmmm_point_force_plan(raw_qmmm_point_force_plan);

    xtbloom_workspace_query_t qmmm_point_force_query{};
    CHECK(xtbloom_workspace_query_init(&qmmm_point_force_query, sizeof(qmmm_point_force_query)) ==
          XTBLOOM_STATUS_SUCCESS);
    qmmm_point_force_query.compute_flags = qmmm_point_force_options.flags;
    CHECK(xtbloom_plan_query_workspace(qmmm_point_force_plan.get(), &qmmm_point_force_query) ==
          XTBLOOM_STATUS_SUCCESS);
    CHECK(qmmm_point_force_query.device_required_bytes > qmmm_energy_query.device_required_bytes);

    /* Plan compute equals the CPU reference on the original and a changed
     * geometry, proving fixed-topology reuse. */
    {
      ResultOwner owner;
      CUDA_CHECK(owner.bind(batch, ResultLayout::kHost, options.flags));
      CHECK(xtbloom_plan_compute(plan.get(), &batch.descriptor, &options, &owner.descriptor) ==
            XTBLOOM_STATUS_SUCCESS);
      MaterializedResult actual;
      CUDA_CHECK(owner.materialize(actual));
      CHECK(compare_result(owner, actual, reference, options) == 0);
    }

    batch.perturb(0.003);
    MaterializedResult changed_reference;
    CHECK(run_cpu_reference(cpu_context, batch, options, changed_reference) == 0);
    CUDA_CHECK(device_inputs.upload_numerical(batch));
    bind_inputs(batch, &device_inputs, InputLayout::kDevice);
    {
      ResultOwner owner;
      CUDA_CHECK(owner.bind(batch, ResultLayout::kHost, options.flags));
      CHECK(xtbloom_plan_compute(plan.get(), &batch.descriptor, &options, &owner.descriptor) ==
            XTBLOOM_STATUS_SUCCESS);
      MaterializedResult actual;
      CUDA_CHECK(owner.materialize(actual));
      CHECK(compare_result(owner, actual, changed_reference, options) == 0);
    }

    /* A mislabeled device topology on compute is rejected before output
     * mutation, before host-side identity code could dereference it. */
    {
      ResultOwner owner;
      CUDA_CHECK(owner.bind(batch, ResultLayout::kHost, options.flags));
      xtbloom_batch_t mislabeled_compute = batch.descriptor;
      mislabeled_compute.atomic_numbers.memory_space = XTBLOOM_MEMORY_HOST;
      CHECK(xtbloom_plan_compute(plan.get(), &mislabeled_compute, &options, &owner.descriptor) ==
            XTBLOOM_STATUS_INVALID_ARGUMENT);
      bool unchanged = false;
      CUDA_CHECK(owner.unchanged(unchanged));
      CHECK(unchanged);
    }

    /* A mismatched all-device topology fails before output mutation (corrupted
     * plan) rather than rebuilding the plan-owned prepared runtime. */
    PublicBatch other;
    CHECK(make_fixture_batch(2u, false, other) == 0);
    DeviceBatchInputs other_inputs;
    CUDA_CHECK(other_inputs.upload_all(other));
    bind_inputs(other, &other_inputs, InputLayout::kDevice);
    ResultOwner other_result;
    CUDA_CHECK(other_result.bind(other, ResultLayout::kDevice, options.flags));
    CHECK(xtbloom_plan_compute(plan.get(), &other.descriptor, &options, &other_result.descriptor) ==
          XTBLOOM_STATUS_INVALID_ARGUMENT);
    bool unchanged = false;
    CUDA_CHECK(other_result.unchanged(unchanged));
    CHECK(unchanged);
  }

  if (mode != PlanTestMode::kSanitizer) {
    /* A fixed plan with host topology admits without fencing the owner stream.
     * Numerical HOST leaves are snapshotted, the device-gated commit is queued
     * before enqueue returns, and the request-owned cache survives plan destroy. */
    PublicBatch async_batch;
    CHECK(make_fixture_batch(2u, false, async_batch) == 0);
    bind_inputs(async_batch, nullptr, InputLayout::kHost);
    MaterializedResult async_reference;
    CHECK(run_cpu_reference(cpu_context, async_batch, options, async_reference) == 0);
    xtbloom_plan_t* raw_async_plan = nullptr;
    CHECK(xtbloom_plan_create(context.get(), &async_batch.descriptor, &options, &raw_async_plan) ==
          XTBLOOM_STATUS_SUCCESS);
    PlanHandle async_plan(raw_async_plan);

    /* Caller buffers must outlive every accepted request even when a later test
     * assertion returns early. Declare the result owner before request handles
     * so reverse-order cleanup settles native work first. */
    ResultOwner async_result;
    CUDA_CHECK(async_result.bind(async_batch, ResultLayout::kDevice, options.flags));

    xtbloom_request_t* raw_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle request(raw_request);
    xtbloom_request_t* raw_busy_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_busy_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle busy_request(raw_busy_request);

    xtbloom_batch_result_t enqueue_result = async_result.descriptor;

    /* Plan creation prepares topology but does not publish an electronic
     * checkpoint. A first strict WARM is rejected transactionally. */
    xtbloom_compute_options_t warm_options = options;
    warm_options.scc_start_mode = XTBLOOM_SCC_START_WARM;
    CHECK(xtbloom_plan_compute_enqueue(async_plan.get(), &async_batch.descriptor, &warm_options,
                                       &enqueue_result,
                                       request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
    CHECK(std::strstr(xtbloom_get_last_error(), "preceding successful public checkpoint") !=
          nullptr);
    xtbloom_request_info_t info{};
    CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_query(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.state == XTBLOOM_REQUEST_IDLE);
    CHECK(enqueue_result.flags == kResultFlagsCanary);

    BlockingStreamGate gate;
    CUDA_CHECK(gate.arm(stream.get()));

    /* Exact ABI-v1 storage catches accidental reads of the optional v2
     * suffixes after the public structural validator has accepted them. */
    alignas(xtbloom_compute_options_t) std::array<unsigned char, XTBLOOM_COMPUTE_OPTIONS_V1_SIZE>
        short_options_storage{};
    std::memcpy(short_options_storage.data(), &options, short_options_storage.size());
    auto* const short_options =
        reinterpret_cast<xtbloom_compute_options_t*>(short_options_storage.data());
    short_options->struct_size = XTBLOOM_COMPUTE_OPTIONS_V1_SIZE;
    alignas(xtbloom_batch_result_t) std::array<unsigned char, XTBLOOM_BATCH_RESULT_V1_SIZE>
        short_result_storage{};
    std::memcpy(short_result_storage.data(), &enqueue_result, short_result_storage.size());
    auto* const short_result =
        reinterpret_cast<xtbloom_batch_result_t*>(short_result_storage.data());
    short_result->struct_size = XTBLOOM_BATCH_RESULT_V1_SIZE;
    xtbloom_batch_t enqueue_batch = async_batch.descriptor;
    CHECK(xtbloom_plan_compute_enqueue(async_plan.get(), &enqueue_batch, short_options,
                                       short_result, request.get()) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_query(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.state == XTBLOOM_REQUEST_PENDING);
    CHECK(short_result->flags == kResultFlagsCanary);

    /* Cache and request single-flight gates precede topology staging. Neither a
     * second request nor the synchronous API may wait on the blocked stream. */
    CHECK(xtbloom_plan_compute_enqueue(async_plan.get(), &async_batch.descriptor, &options,
                                       &enqueue_result,
                                       busy_request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
    xtbloom_request_info_t busy_info{};
    CHECK(xtbloom_request_info_init(&busy_info, sizeof(busy_info)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_query(busy_request.get(), &busy_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(busy_info.state == XTBLOOM_REQUEST_IDLE);
    ResultOwner busy_result;
    CUDA_CHECK(busy_result.bind(async_batch, ResultLayout::kHost, options.flags));
    CHECK(xtbloom_plan_compute(async_plan.get(), &async_batch.descriptor, &options,
                               &busy_result.descriptor) == XTBLOOM_STATUS_INVALID_ARGUMENT);
    bool busy_unchanged = false;
    CUDA_CHECK(busy_result.unchanged(busy_unchanged));
    CHECK(busy_unchanged);

    /* Descriptor structs may be reused immediately; host numerical bytes may
     * also be released or changed because enqueue copied them before return. */
    enqueue_batch = {};
    short_options->flags = 0u;
    short_result->energies.data = nullptr;
    async_batch.perturb(0.125);
    async_plan.reset();

    gate.release();
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    MaterializedResult async_actual;
    CUDA_CHECK(async_result.materialize(async_actual));
    CHECK(async_actual.flags == kResultFlagsCanary);
    async_actual.flags = async_reference.flags;
    CHECK(compare_result(async_result, async_actual, async_reference, options) == 0);
    CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
    CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.result_flags == 0u);
    CHECK(std::string(xtbloom_request_get_error(request.get())).empty());
    CHECK(short_result->flags == kResultFlagsCanary);
  }

  if (mode != PlanTestMode::kSanitizer) {
    PublicBatch warm_batch;
    CHECK(make_fixture_batch(4u, true, warm_batch) == 0);
    warm_batch.spin_channels.back() = 2;
    warm_batch.unpaired_electrons.back() = 2;
    warm_batch.bind();
    xtbloom_compute_options_t warm_fresh_options = options;
    warm_fresh_options.flags |= XTBLOOM_COMPUTE_POINT_CHARGE_FORCES;
    xtbloom_compute_options_t warm_options = warm_fresh_options;
    warm_options.scc_start_mode = XTBLOOM_SCC_START_WARM;
    MaterializedResult fresh_reference;
    CHECK(run_cpu_reference(cpu_context, warm_batch, warm_fresh_options, fresh_reference) == 0);

    xtbloom_plan_t* raw_warm_plan = nullptr;
    CHECK(xtbloom_plan_create(context.get(), &warm_batch.descriptor, &warm_fresh_options,
                              &raw_warm_plan) == XTBLOOM_STATUS_SUCCESS);
    PlanHandle warm_plan(raw_warm_plan);
    /* Keep every borrowed result owner alive until after the reusable request
     * has settled any pending submission during unwinding. */
    ResultOwner first_warm_result;
    ResultOwner seed_result;
    ResultOwner changed_fresh_result;
    ResultOwner changed_warm_result;
    ResultOwner next_warm_result;
    xtbloom_request_t* raw_warm_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_warm_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle warm_request(raw_warm_request);
    xtbloom_request_info_t warm_info{};
    CHECK(xtbloom_request_info_init(&warm_info, sizeof(warm_info)) == XTBLOOM_STATUS_SUCCESS);

    CUDA_CHECK(first_warm_result.bind(warm_batch, ResultLayout::kHost, warm_options.flags));
    CHECK(xtbloom_plan_compute_enqueue(warm_plan.get(), &warm_batch.descriptor, &warm_options,
                                       &first_warm_result.descriptor,
                                       warm_request.get()) == XTBLOOM_STATUS_INVALID_ARGUMENT);
    CHECK(std::strstr(xtbloom_get_last_error(), "preceding successful public checkpoint") !=
          nullptr);
    CHECK(xtbloom_request_query(warm_request.get(), &warm_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(warm_info.state == XTBLOOM_REQUEST_IDLE);
    bool first_warm_unchanged = false;
    CUDA_CHECK(first_warm_result.unchanged(first_warm_unchanged));
    CHECK(first_warm_unchanged);

    CUDA_CHECK(seed_result.bind(warm_batch, ResultLayout::kMixed, warm_fresh_options.flags));
    CHECK(xtbloom_plan_compute_enqueue(warm_plan.get(), &warm_batch.descriptor, &warm_fresh_options,
                                       &seed_result.descriptor,
                                       warm_request.get()) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(warm_request.get(), &warm_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(warm_info.completion_status == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult seed_actual;
    CUDA_CHECK(seed_result.materialize(seed_actual));
    seed_actual.flags = warm_info.result_flags;
    CHECK(compare_result(seed_result, seed_actual, fresh_reference, warm_fresh_options) == 0);

    warm_batch.perturb(0.00175);
    MaterializedResult changed_reference;
    CHECK(run_cpu_reference(cpu_context, warm_batch, warm_fresh_options, changed_reference) == 0);
    CUDA_CHECK(
        changed_fresh_result.bind(warm_batch, ResultLayout::kMixed, warm_fresh_options.flags));
    CHECK(xtbloom_compute(context.get(), &warm_batch.descriptor, &warm_fresh_options,
                          &changed_fresh_result.descriptor) == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult changed_fresh_actual;
    CUDA_CHECK(changed_fresh_result.materialize(changed_fresh_actual));
    CHECK(compare_result(changed_fresh_result, changed_fresh_actual, changed_reference,
                         warm_fresh_options) == 0);
    CUDA_CHECK(
        changed_warm_result.bind(warm_batch, ResultLayout::kTorchRequest, warm_options.flags));
    CHECK(xtbloom_plan_compute_enqueue(warm_plan.get(), &warm_batch.descriptor, &warm_options,
                                       &changed_warm_result.descriptor,
                                       warm_request.get()) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(warm_request.get(), &warm_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(warm_info.completion_status == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult changed_warm_actual;
    CUDA_CHECK(changed_warm_result.materialize(changed_warm_actual));
    changed_warm_actual.flags = warm_info.result_flags;
    CHECK(compare_result(changed_warm_result, changed_warm_actual, changed_reference,
                         warm_options) == 0);
    for (std::size_t system = 0; system < changed_warm_actual.iterations.size(); ++system) {
      CHECK(changed_warm_actual.iterations[system] <= changed_fresh_actual.iterations[system]);
    }

    /* The successful WARM result publishes the next one-shot token. */
    warm_batch.perturb(0.00025);
    CHECK(run_cpu_reference(cpu_context, warm_batch, warm_fresh_options, changed_reference) == 0);
    CUDA_CHECK(next_warm_result.bind(warm_batch, ResultLayout::kDevice, warm_options.flags));
    CHECK(xtbloom_plan_compute_enqueue(warm_plan.get(), &warm_batch.descriptor, &warm_options,
                                       &next_warm_result.descriptor,
                                       warm_request.get()) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(warm_request.get(), &warm_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(warm_info.completion_status == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult next_warm_actual;
    CUDA_CHECK(next_warm_result.materialize(next_warm_actual));
    next_warm_actual.flags = warm_info.result_flags;
    CHECK(compare_result(next_warm_result, next_warm_actual, changed_reference, warm_options) == 0);
  }

  /* Device and mixed fixed topology is validated by a comparison kernel on
   * the owner stream. The ordering modes require enqueue to return while
   * preceding work is blocked; sanitizer mode runs the same production path
   * without a gate so instrumentation cost stays bounded. */
  for (const auto [layout, name] :
       {std::pair{InputLayout::kDevice, "device"}, std::pair{InputLayout::kMixed, "mixed"}}) {
    if (mode == PlanTestMode::kSanitizer && layout != InputLayout::kMixed) continue;
    std::string scenario = mode == PlanTestMode::kSanitizer ? "plan-async-sanitizer-topology/"
                                                            : "plan-async-blocked-topology/";
    scenario += name;
    g_scenario = scenario.c_str();

    PublicBatch device_async_batch;
    /* Default CTest retains the established batch-8 matrix. The focused
     * sanitizer/profile entry uses one four-system H2/He/LiH/CH2 cycle so it
     * still covers ragged restricted/unrestricted QM/MM and periodic work
     * without multiplying instruction-level sanitizer time unnecessarily. */
    const std::size_t request_batch_size = mode == PlanTestMode::kFull ? 8u : 4u;
    CHECK(make_fixture_batch(request_batch_size, true, device_async_batch) == 0);
    CHECK(device_async_batch.spin_channels.size() == request_batch_size);
    /* Exercise both explicit ABI-v2 modes in one fixed topology. CH2 has an
     * even electron count, so two unpaired electrons form a valid triplet. */
    device_async_batch.spin_channels.back() = 2;
    device_async_batch.unpaired_electrons.back() = 2;
    if (layout == InputLayout::kMixed) {
      /* The standard mixed binding places interaction descriptors on device
       * and keeps payload bytes on host.  Enqueue must snapshot that compact
       * payload and return while earlier owner-stream work remains blocked;
       * synchronizing to inspect device offsets would deadlock this gate. */
      std::vector<std::array<double, 3>> fields(request_batch_size,
                                                std::array<double, 3>{{0.001, -0.0005, 0.00025}});
      device_async_batch.set_electric_fields(fields);
    }
    device_async_batch.bind();
    xtbloom_compute_options_t device_async_options = options;
    device_async_options.flags |= XTBLOOM_COMPUTE_POINT_CHARGE_FORCES;
    MaterializedResult device_async_reference;
    CHECK(run_cpu_reference(cpu_context, device_async_batch, device_async_options,
                            device_async_reference) == 0);
    DeviceBatchInputs device_async_inputs;
    CUDA_CHECK(device_async_inputs.upload_all(device_async_batch));
    bind_inputs(device_async_batch, &device_async_inputs, layout);

    xtbloom_plan_t* raw_device_async_plan = nullptr;
    CHECK(xtbloom_plan_create(context.get(), &device_async_batch.descriptor, &device_async_options,
                              &raw_device_async_plan) == XTBLOOM_STATUS_SUCCESS);
    PlanHandle device_async_plan(raw_device_async_plan);
    const ResultLayout request_result_layout =
        layout == InputLayout::kMixed ? ResultLayout::kTorchRequest : ResultLayout::kDevice;
    ResultOwner device_async_result;
    CUDA_CHECK(device_async_result.bind(device_async_batch, request_result_layout,
                                        device_async_options.flags));
    xtbloom_request_t* raw_device_async_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_device_async_request) ==
          XTBLOOM_STATUS_SUCCESS);
    RequestHandle device_async_request(raw_device_async_request);

    if (mode != PlanTestMode::kSanitizer && layout == InputLayout::kMixed) {
      /* A sparse reverse-mixed payload larger than the fixed released image
       * cannot be consumed without reading device offsets back to the host.
       * Reject it before fixed-topology comparison is queued; the blocked
       * stream makes accidental readback or failure settlement visible. */
      const std::vector<std::uint8_t> compact_payload = device_async_batch.interaction_payload;
      device_async_batch.interaction_payload.resize(64u * 1024u, UINT8_C(0x5a));
      std::memcpy(device_async_batch.interaction_payload.data(), compact_payload.data(),
                  compact_payload.size());
      device_async_batch.bind();
      bind_inputs(device_async_batch, &device_async_inputs, layout);
      BlockingStreamGate rejected_gate;
      CUDA_CHECK(rejected_gate.arm(stream.get()));
      xtbloom_status_t rejected_status = XTBLOOM_STATUS_INTERNAL_ERROR;
      bool rejected_returned = false;
      bool rejected_diagnostic_matches = false;
      std::mutex rejected_mutex;
      std::condition_variable rejected_changed;
      std::thread rejected_submitter([&] {
        rejected_status = xtbloom_plan_compute_enqueue(
            device_async_plan.get(), &device_async_batch.descriptor, &device_async_options,
            &device_async_result.descriptor, device_async_request.get());
        const char* const diagnostic = xtbloom_get_last_error();
        const bool diagnostic_matches =
            diagnostic != nullptr &&
            std::strstr(diagnostic, "fixed released payload capacity") != nullptr;
        {
          std::lock_guard<std::mutex> lock(rejected_mutex);
          rejected_diagnostic_matches = diagnostic_matches;
          rejected_returned = true;
        }
        rejected_changed.notify_one();
      });
      bool rejected_returned_while_blocked = false;
      {
        std::unique_lock<std::mutex> lock(rejected_mutex);
        rejected_returned_while_blocked = rejected_changed.wait_for(
            lock, kBlockedEnqueueWatchdog, [&] { return rejected_returned; });
      }
      if (!rejected_returned_while_blocked) rejected_gate.release();
      rejected_submitter.join();
      CHECK(rejected_returned_while_blocked);
      CHECK(rejected_status == XTBLOOM_STATUS_NOT_SUPPORTED);
      CHECK(rejected_diagnostic_matches);
      xtbloom_request_info_t rejected_info{};
      CHECK(xtbloom_request_info_init(&rejected_info, sizeof(rejected_info)) ==
            XTBLOOM_STATUS_SUCCESS);
      CHECK(xtbloom_request_query(device_async_request.get(), &rejected_info) ==
            XTBLOOM_STATUS_SUCCESS);
      CHECK(rejected_info.state == XTBLOOM_REQUEST_IDLE);
      bool rejected_unchanged = false;
      CUDA_CHECK(device_async_result.unchanged(rejected_unchanged));
      CHECK(rejected_unchanged);
      rejected_gate.release();
      device_async_batch.interaction_payload = compact_payload;
      device_async_batch.bind();
      bind_inputs(device_async_batch, &device_async_inputs, layout);
    }

    xtbloom_status_t enqueue_status = XTBLOOM_STATUS_INTERNAL_ERROR;
    BlockingStreamGate device_gate;
    if (mode == PlanTestMode::kSanitizer) {
      enqueue_status = xtbloom_plan_compute_enqueue(
          device_async_plan.get(), &device_async_batch.descriptor, &device_async_options,
          &device_async_result.descriptor, device_async_request.get());
    } else {
      CUDA_CHECK(device_gate.arm(stream.get()));
      bool enqueue_returned = false;
      std::mutex enqueue_mutex;
      std::condition_variable enqueue_changed;
      std::thread submitter([&] {
        enqueue_status = xtbloom_plan_compute_enqueue(
            device_async_plan.get(), &device_async_batch.descriptor, &device_async_options,
            &device_async_result.descriptor, device_async_request.get());
        {
          std::lock_guard<std::mutex> lock(enqueue_mutex);
          enqueue_returned = true;
        }
        enqueue_changed.notify_one();
      });
      bool returned_while_blocked = false;
      {
        std::unique_lock<std::mutex> lock(enqueue_mutex);
        returned_while_blocked = enqueue_changed.wait_for(lock, kBlockedEnqueueWatchdog,
                                                          [&] { return enqueue_returned; });
      }
      if (!returned_while_blocked) device_gate.release();
      submitter.join();
      CHECK(returned_while_blocked);
    }
    CHECK(enqueue_status == XTBLOOM_STATUS_SUCCESS);

    xtbloom_request_info_t device_info{};
    CHECK(xtbloom_request_info_init(&device_info, sizeof(device_info)) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_query(device_async_request.get(), &device_info) ==
          XTBLOOM_STATUS_SUCCESS);
    if (mode == PlanTestMode::kSanitizer) {
      CHECK(device_info.state == XTBLOOM_REQUEST_PENDING ||
            device_info.state == XTBLOOM_REQUEST_COMPLETE);
    } else {
      CHECK(device_info.state == XTBLOOM_REQUEST_PENDING);
    }
    /* Do not synchronously copy device sentinels while the owner stream is
     * deliberately blocked: CUDA may serialize that D2H read with the pending
     * stream. The copied descriptor itself must remain untouched, and final
     * correctness below proves publication happens only after release. */
    CHECK(device_async_result.descriptor.flags == kResultFlagsCanary);
    if (request_result_layout == ResultLayout::kTorchRequest &&
        device_info.state == XTBLOOM_REQUEST_PENDING) {
      bool host_diagnostics_unchanged = false;
      CUDA_CHECK(device_async_result.torch_host_diagnostics_unchanged(host_diagnostics_unchanged));
      CHECK(host_diagnostics_unchanged);
    }

    if (mode != PlanTestMode::kSanitizer) device_gate.release();
    CHECK(xtbloom_request_wait(device_async_request.get(), &device_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(device_info.state == XTBLOOM_REQUEST_COMPLETE);
    CHECK(device_info.completion_status == XTBLOOM_STATUS_SUCCESS);
    CHECK(device_info.result_flags == device_async_reference.flags);
    MaterializedResult device_async_actual;
    CUDA_CHECK(device_async_result.materialize(device_async_actual));
    device_async_actual.flags = device_info.result_flags;
    CHECK(compare_result(device_async_result, device_async_actual, device_async_reference,
                         device_async_options) == 0);

    /* Every descriptor-placement coordinate also traverses strict WARM. This
     * includes the focused mixed sanitizer path and leaves a replacement token
     * for the steady-state WARM profiler below. */
    xtbloom_compute_options_t device_warm_options = device_async_options;
    device_warm_options.scc_start_mode = XTBLOOM_SCC_START_WARM;
    CHECK(xtbloom_plan_compute_enqueue(device_async_plan.get(), &device_async_batch.descriptor,
                                       &device_warm_options, &device_async_result.descriptor,
                                       device_async_request.get()) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(device_async_request.get(), &device_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(device_info.completion_status == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult device_warm_actual;
    CUDA_CHECK(device_async_result.materialize(device_warm_actual));
    device_warm_actual.flags = device_info.result_flags;
    CHECK(compare_result(device_async_result, device_warm_actual, device_async_reference,
                         device_warm_options) == 0);
    for (std::size_t system = 0; system < device_warm_actual.iterations.size(); ++system) {
      CHECK(device_warm_actual.iterations[system] <= device_async_actual.iterations[system]);
    }

    if (mode == PlanTestMode::kProfileSteadyState) {
      constexpr int kProfileIterations = 10;
      xtbloom_request_info_t profile_info{};
      CHECK(xtbloom_request_info_init(&profile_info, sizeof(profile_info)) ==
            XTBLOOM_STATUS_SUCCESS);
      CUDA_CHECK(cudaProfilerStart());
      for (int iteration = 0; iteration < kProfileIterations; ++iteration) {
        CHECK(xtbloom_plan_compute_enqueue(device_async_plan.get(), &device_async_batch.descriptor,
                                           &device_warm_options, &device_async_result.descriptor,
                                           device_async_request.get()) == XTBLOOM_STATUS_SUCCESS);
        CHECK(xtbloom_request_wait(device_async_request.get(), &profile_info) ==
              XTBLOOM_STATUS_SUCCESS);
        CHECK(profile_info.state == XTBLOOM_REQUEST_COMPLETE);
        CHECK(profile_info.completion_status == XTBLOOM_STATUS_SUCCESS);
        CHECK(profile_info.result_flags == device_async_reference.flags);
      }
      CUDA_CHECK(cudaProfilerStop());
      MaterializedResult profile_actual;
      CUDA_CHECK(device_async_result.materialize(profile_actual));
      profile_actual.flags = profile_info.result_flags;
      CHECK(compare_result(device_async_result, profile_actual, device_async_reference,
                           device_warm_options) == 0);
      CHECK(device_async_result.descriptor.flags == kResultFlagsCanary);
      std::printf("request_profile_iterations=%d\n", kProfileIterations);
      g_scenario = "plan-api-profile";
      return 0;
    }

    /* A topology mutation ordered before the comparison is a deferred
     * INVALID_ARGUMENT, not a host admission wait. The device commit remains
     * gated, so every caller output keeps its sentinel bytes. */
    ResultOwner mismatch_result;
    CUDA_CHECK(mismatch_result.bind(device_async_batch, request_result_layout,
                                    device_async_options.flags));
    xtbloom_request_t* raw_mismatch_request = nullptr;
    CHECK(xtbloom_request_create(context.get(), &raw_mismatch_request) == XTBLOOM_STATUS_SUCCESS);
    RequestHandle mismatch_request(raw_mismatch_request);
    BlockingStreamGate mismatch_gate;
    if (mode != PlanTestMode::kSanitizer) CUDA_CHECK(mismatch_gate.arm(stream.get()));
    /* spin_channels is device-backed in both layouts. Write invalid -1, not
     * valid automatic zero. A device-side memset is
     * guaranteed to enqueue behind the gate; a pageable host-to-device copy
     * is allowed to block in the CUDA runtime before the request is submitted. */
    CUDA_CHECK(cudaMemsetAsync(const_cast<void*>(device_async_batch.descriptor.spin_channels.data),
                               0xff, device_async_batch.descriptor.spin_channels.size_bytes,
                               stream.get()));
    xtbloom_status_t mismatch_enqueue_status = XTBLOOM_STATUS_INTERNAL_ERROR;
    if (mode == PlanTestMode::kSanitizer) {
      mismatch_enqueue_status = xtbloom_plan_compute_enqueue(
          device_async_plan.get(), &device_async_batch.descriptor, &device_warm_options,
          &mismatch_result.descriptor, mismatch_request.get());
    } else {
      bool mismatch_enqueue_returned = false;
      std::mutex mismatch_enqueue_mutex;
      std::condition_variable mismatch_enqueue_changed;
      std::thread mismatch_submitter([&] {
        mismatch_enqueue_status = xtbloom_plan_compute_enqueue(
            device_async_plan.get(), &device_async_batch.descriptor, &device_warm_options,
            &mismatch_result.descriptor, mismatch_request.get());
        {
          std::lock_guard<std::mutex> lock(mismatch_enqueue_mutex);
          mismatch_enqueue_returned = true;
        }
        mismatch_enqueue_changed.notify_one();
      });
      bool mismatch_returned_while_blocked = false;
      {
        std::unique_lock<std::mutex> lock(mismatch_enqueue_mutex);
        mismatch_returned_while_blocked = mismatch_enqueue_changed.wait_for(
            lock, kBlockedEnqueueWatchdog, [&] { return mismatch_enqueue_returned; });
      }
      if (!mismatch_returned_while_blocked) mismatch_gate.release();
      mismatch_submitter.join();
      CHECK(mismatch_returned_while_blocked);
    }
    CHECK(mismatch_enqueue_status == XTBLOOM_STATUS_SUCCESS);
    xtbloom_request_info_t mismatch_info{};
    CHECK(xtbloom_request_info_init(&mismatch_info, sizeof(mismatch_info)) ==
          XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_query(mismatch_request.get(), &mismatch_info) == XTBLOOM_STATUS_SUCCESS);
    if (mode == PlanTestMode::kSanitizer) {
      CHECK(mismatch_info.state == XTBLOOM_REQUEST_PENDING ||
            mismatch_info.state == XTBLOOM_REQUEST_COMPLETE);
    } else {
      CHECK(mismatch_info.state == XTBLOOM_REQUEST_PENDING);
      mismatch_gate.release();
    }
    CHECK(xtbloom_request_wait(mismatch_request.get(), &mismatch_info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(mismatch_info.state == XTBLOOM_REQUEST_COMPLETE);
    CHECK(mismatch_info.completion_status == XTBLOOM_STATUS_INVALID_ARGUMENT);
    CHECK(std::strstr(xtbloom_request_get_error(mismatch_request.get()),
                      "does not match the fixed CUDA plan topology") != nullptr);
    bool mismatch_unchanged = false;
    CUDA_CHECK(mismatch_result.unchanged(mismatch_unchanged));
    CHECK(mismatch_unchanged);

    /* Restore the borrowed topology bytes and prove the deferred semantic
     * rejection preserved the preceding strict-WARM checkpoint. */
    CUDA_CHECK(device_async_inputs.spin_channels_.upload(device_async_batch.spin_channels));
    ResultOwner stale_warm_result;
    CUDA_CHECK(stale_warm_result.bind(device_async_batch, ResultLayout::kDevice,
                                      device_warm_options.flags));
    CHECK(xtbloom_plan_compute(device_async_plan.get(), &device_async_batch.descriptor,
                               &device_warm_options,
                               &stale_warm_result.descriptor) == XTBLOOM_STATUS_SUCCESS);
    MaterializedResult retained;
    CUDA_CHECK(stale_warm_result.materialize(retained));
    CHECK(retained.statuses[0] == XTBLOOM_STATUS_SUCCESS);
  }

  g_scenario = "plan-api";
  return 0;
}

int verify_input_layout(const PublicBatch& batch, InputLayout layout, bool qmmm) {
  if (layout == InputLayout::kDevice) {
    CHECK(is_cuda_buffer(batch.descriptor.atom_offsets));
    CHECK(is_cuda_buffer(batch.descriptor.atomic_numbers));
    CHECK(is_cuda_buffer(batch.descriptor.molecular_charges));
    CHECK(is_cuda_buffer(batch.descriptor.unpaired_electrons));
    CHECK(is_cuda_buffer(batch.descriptor.spin_channels));
    CHECK(is_cuda_buffer(batch.descriptor.positions));
    if (qmmm) {
      /* The seven topology fields include spin, point, and response partitions. */
      CHECK(is_cuda_buffer(batch.descriptor.point_charge_offsets));
      CHECK(is_cuda_buffer(batch.descriptor.charge_response_offsets));
      CHECK(is_cuda_buffer(batch.descriptor.point_charge_positions));
      CHECK(is_cuda_buffer(batch.descriptor.point_charge_values));
      CHECK(is_cuda_buffer(batch.descriptor.point_charge_gammas));
      CHECK(is_cuda_buffer(batch.descriptor.atomic_potential_shifts));
      CHECK(is_cuda_buffer(batch.descriptor.charge_response_matrix));
    }
    return 0;
  }

  CHECK(layout == InputLayout::kMixed);
  CHECK(is_cuda_buffer(batch.descriptor.atom_offsets));
  CHECK(is_host_buffer(batch.descriptor.atomic_numbers));
  CHECK(is_cuda_buffer(batch.descriptor.molecular_charges));
  CHECK(is_cuda_buffer(batch.descriptor.unpaired_electrons));
  CHECK(is_cuda_buffer(batch.descriptor.spin_channels));
  CHECK(is_cuda_buffer(batch.descriptor.positions));
  if (qmmm) {
    CHECK(is_cuda_buffer(batch.descriptor.point_charge_offsets));
    CHECK(is_host_buffer(batch.descriptor.charge_response_offsets));
    CHECK(is_host_buffer(batch.descriptor.point_charge_positions));
    CHECK(is_cuda_buffer(batch.descriptor.point_charge_values));
    CHECK(is_host_buffer(batch.descriptor.point_charge_gammas));
    CHECK(is_cuda_buffer(batch.descriptor.atomic_potential_shifts));
    CHECK(is_host_buffer(batch.descriptor.charge_response_matrix));
  }
  return 0;
}

/* Exercise public CUDA inference with genuine direct-device inputs across the
 * batch sizes where throughput acceleration matters. Each topology is first
 * checked against the CPU C API, then submitted as all-device and mixed
 * descriptors. A final numerical-only upload reuses every device address and
 * proves the fixed-topology direct path on a changed request. */
int test_input_descriptor_matrix(std::int32_t device, xtbloom_context_t* cpu_context,
                                 const xtbloom_compute_options_t& base_options) {
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  std::string scenario;
  for (bool qmmm : {false, true}) {
    xtbloom_compute_options_t options = base_options;
    if (qmmm) options.flags |= XTBLOOM_COMPUTE_POINT_CHARGE_FORCES;
    for (std::size_t batch_size : {1u, 8u, 32u, 128u}) {
      scenario = std::string(qmmm ? "qmmm" : "base") + "/batch-" + std::to_string(batch_size);
      g_scenario = scenario.c_str();
      PublicBatch batch;
      CHECK(make_fixture_batch(batch_size, qmmm, batch) == 0);

      MaterializedResult reference;
      CHECK(run_cpu_reference(cpu_context, batch, options, reference) == 0);

      DeviceBatchInputs device_inputs;
      CUDA_CHECK(device_inputs.upload_all(batch));
      const auto stable_addresses = device_inputs.identity();

      scenario += "/all-device";
      g_scenario = scenario.c_str();
      bind_inputs(batch, &device_inputs, InputLayout::kDevice);
      CHECK(verify_input_layout(batch, InputLayout::kDevice, qmmm) == 0);
      CHECK(execute_cuda_and_compare(context.get(), batch, options, ResultLayout::kDevice,
                                     reference) == 0);

      scenario.resize(scenario.rfind('/'));
      scenario += "/mixed";
      g_scenario = scenario.c_str();
      bind_inputs(batch, &device_inputs, InputLayout::kMixed);
      CHECK(verify_input_layout(batch, InputLayout::kMixed, qmmm) == 0);
      CHECK(execute_cuda_and_compare(context.get(), batch, options, ResultLayout::kMixed,
                                     reference) == 0);

      scenario.resize(scenario.rfind('/'));
      scenario += "/fixed-topology-repeat";
      g_scenario = scenario.c_str();
      batch.perturb(0.002 + 0.00001 * static_cast<double>(batch_size));
      MaterializedResult changed_reference;
      CHECK(run_cpu_reference(cpu_context, batch, options, changed_reference) == 0);
      CUDA_CHECK(device_inputs.upload_numerical(batch));
      CHECK(device_inputs.identity() == stable_addresses);
      bind_inputs(batch, &device_inputs, InputLayout::kDevice);
      CHECK(verify_input_layout(batch, InputLayout::kDevice, qmmm) == 0);
      CHECK(execute_cuda_and_compare(context.get(), batch, options, ResultLayout::kDevice,
                                     changed_reference) == 0);
    }
  }
  return 0;
}

int test_current_device_restored(int device_count, std::int32_t context_device, PublicBatch& batch,
                                 const xtbloom_compute_options_t& options,
                                 const MaterializedResult& reference) {
  if (device_count < 2) {
    std::puts("cuda_public_api_test: SKIP current-device restoration (requires two devices)");
    return 0;
  }
  g_scenario = "current-device-restoration";
  CurrentDeviceRestore restore;
  CUDA_CHECK(cudaSetDevice(context_device));
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context =
      make_context(XTBLOOM_BACKEND_CUDA, context_device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  const int caller_device = context_device == 0 ? 1 : 0;
  CUDA_CHECK(cudaSetDevice(caller_device));
  int before = -1;
  CUDA_CHECK(cudaGetDevice(&before));
  CHECK(before == caller_device);

  ResultOwner result;
  CUDA_CHECK(result.bind(batch, ResultLayout::kHost));
  CHECK(xtbloom_compute(context.get(), &batch.descriptor, &options, &result.descriptor) ==
        XTBLOOM_STATUS_SUCCESS);
  int after = -1;
  CUDA_CHECK(cudaGetDevice(&after));
  CHECK(after == before);
  MaterializedResult actual;
  CUDA_CHECK(result.materialize(actual));
  CHECK(compare_result(result, actual, reference, options) == 0);

  /* Destroy on its own device so this test isolates compute-call restoration. */
  CUDA_CHECK(cudaSetDevice(context_device));
  context.reset();
  return 0;
}

/* Wrong-device determinism at the public ABI: a live CUDA allocation that
 * belongs to a different physical device than the context must be rejected
 * with XTBLOOM_STATUS_INVALID_ARGUMENT before any caller output byte is
 * touched, and the caller's thread-local current device must be restored.
 * Runs only when at least two GPUs are visible; on a single-GPU host the
 * mislabeled-space half of the contract (host-tagged device pointer and
 * device-tagged host pointer) is exercised by test_public_mislabeled_rejection
 * below, which shares this scenario code path through the same validator. */
int test_public_wrong_device_rejection(int device_count, std::int32_t context_device,
                                       PublicBatch& batch,
                                       const xtbloom_compute_options_t& options) {
  if (device_count < 2) {
    std::puts("cuda_public_api_test: SKIP wrong-device rejection (requires two devices)");
    return 0;
  }
  g_scenario = "wrong-device-rejection";
  CurrentDeviceRestore restore;
  CUDA_CHECK(cudaSetDevice(context_device));
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context =
      make_context(XTBLOOM_BACKEND_CUDA, context_device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  const int foreign_device = context_device == 0 ? 1 : 0;
  /* Allocate the positions buffer on the foreign device so
   * cudaPointerGetAttributes reports a genuine cross-device ownership
   * mismatch instead of an ordinary stale or mislabeled address. */
  CUDA_CHECK(cudaSetDevice(foreign_device));
  double* foreign_positions = nullptr;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&foreign_positions),
                        batch.positions.size() * sizeof(double)));
  CUDA_CHECK(cudaMemcpy(foreign_positions, batch.positions.data(),
                        batch.positions.size() * sizeof(double), cudaMemcpyHostToDevice));

  /* The caller's current device differs from both the context device and the
   * foreign allocation device on one side, exercising isolation on the way in
   * and out. */
  CUDA_CHECK(cudaSetDevice(foreign_device));
  g_scenario = "wrong-device-rejection/xtbloom_compute";
  {
    PublicBatch wrong = batch;
    wrong.bind();
    wrong.descriptor.positions = {foreign_positions, wrong.positions.size() * sizeof(double),
                                  XTBLOOM_MEMORY_CUDA_DEVICE, 0u};
    ResultOwner result;
    CUDA_CHECK(result.bind(wrong, ResultLayout::kHost));
    CHECK(xtbloom_compute(context.get(), &wrong.descriptor, &options, &result.descriptor) ==
          XTBLOOM_STATUS_INVALID_ARGUMENT);
    bool unchanged = false;
    CUDA_CHECK(result.unchanged(unchanged));
    CHECK(unchanged);
    bool guards = false;
    CUDA_CHECK(result.guards_intact(guards));
    CHECK(guards);
    int after = -1;
    CUDA_CHECK(cudaGetDevice(&after));
    CHECK(after == foreign_device);
  }

  g_scenario = "wrong-device-rejection/plan-create";
  {
    PublicBatch wrong = batch;
    wrong.bind();
    wrong.descriptor.positions = {foreign_positions, wrong.positions.size() * sizeof(double),
                                  XTBLOOM_MEMORY_CUDA_DEVICE, 0u};
    xtbloom_plan_t* raw_plan = reinterpret_cast<xtbloom_plan_t*>(UINTPTR_MAX);
    CUDA_CHECK(cudaSetDevice(foreign_device));
    CHECK(xtbloom_plan_create(context.get(), &wrong.descriptor, &options, &raw_plan) ==
          XTBLOOM_STATUS_INVALID_ARGUMENT);
    CHECK(raw_plan == nullptr);
    int after = -1;
    CUDA_CHECK(cudaGetDevice(&after));
    CHECK(after == foreign_device);
  }

  g_scenario = "wrong-device-rejection/plan-compute";
  {
    PublicBatch wrong = batch;
    wrong.bind();
    wrong.descriptor.positions = {foreign_positions, wrong.positions.size() * sizeof(double),
                                  XTBLOOM_MEMORY_CUDA_DEVICE, 0u};
    ResultOwner result;
    CUDA_CHECK(result.bind(wrong, ResultLayout::kHost));
    xtbloom_plan_t* raw_plan = nullptr;
    CUDA_CHECK(cudaSetDevice(foreign_device));
    CHECK(xtbloom_plan_create(context.get(), &batch.descriptor, &options, &raw_plan) ==
          XTBLOOM_STATUS_SUCCESS);
    CHECK(raw_plan != nullptr);
    int after_create = -1;
    CUDA_CHECK(cudaGetDevice(&after_create));
    CHECK(after_create == foreign_device);
    PlanHandle plan(raw_plan);
    CUDA_CHECK(cudaSetDevice(foreign_device));
    CHECK(xtbloom_plan_compute(plan.get(), &wrong.descriptor, &options, &result.descriptor) ==
          XTBLOOM_STATUS_INVALID_ARGUMENT);
    int after_compute = -1;
    CUDA_CHECK(cudaGetDevice(&after_compute));
    CHECK(after_compute == foreign_device);
    bool unchanged = false;
    CUDA_CHECK(result.unchanged(unchanged));
    CHECK(unchanged);
    bool guards = false;
    CUDA_CHECK(result.guards_intact(guards));
    CHECK(guards);
  }

  /* Keep every input valid so validation reaches the writable-buffer path.
   * A requested result slice owned by another GPU must still fail before any
   * host or device output canary, including result.flags, is published. */
  g_scenario = "wrong-device-rejection/foreign-output";
  {
    PublicBatch valid = batch;
    valid.bind();
    ResultOwner result;
    CUDA_CHECK(cudaSetDevice(foreign_device));
    CUDA_CHECK(result.bind(valid, ResultLayout::kDevice));

    CUDA_CHECK(cudaSetDevice(foreign_device));
    CHECK(xtbloom_compute(context.get(), &valid.descriptor, &options, &result.descriptor) ==
          XTBLOOM_STATUS_INVALID_ARGUMENT);
    int after = -1;
    CUDA_CHECK(cudaGetDevice(&after));
    CHECK(after == foreign_device);
    bool unchanged = false;
    CUDA_CHECK(result.unchanged(unchanged));
    CHECK(unchanged);
    CHECK(result.descriptor.flags == kResultFlagsCanary);
    bool guards = false;
    CUDA_CHECK(result.guards_intact(guards));
    CHECK(guards);
  }

  CUDA_CHECK(cudaFree(foreign_positions));
  CUDA_CHECK(cudaSetDevice(context_device));
  context.reset();
  g_scenario = "wrong-device-rejection";
  return 0;
}

/* Mislabeled public descriptors must fail deterministically without output
 * mutation even on a single-GPU host: a device allocation tagged HOST and an
 * ordinary host buffer tagged CUDA_DEVICE cannot reach the physics kernels or
 * the caller-output commit. This directly exercises the same public
 * validate_public_request_pointers path that rejects genuine cross-device
 * pointers, so both halves of the wrong-device acceptance are covered on one
 * visible GPU. */
int test_public_mislabeled_rejection(std::int32_t device, PublicBatch& batch,
                                     const xtbloom_compute_options_t& options,
                                     const MaterializedResult& reference) {
  g_scenario = "mislabeled-rejection/host-tagged-device";
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);
  CHECK(execute_cuda_and_compare(context.get(), batch, options, ResultLayout::kHost, reference) ==
        0);

  /* A real device allocation mislabeled as HOST: the public request validator
   * rejects it before topology staging could dereference it as host memory,
   * and every caller output byte plus the flags canary must stay intact. */
  double* device_positions = nullptr;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_positions),
                        batch.positions.size() * sizeof(double)));
  {
    PublicBatch mislabeled = batch;
    mislabeled.bind();
    mislabeled.descriptor.positions = {
        device_positions, mislabeled.positions.size() * sizeof(double), XTBLOOM_MEMORY_HOST, 0u};
    ResultOwner result;
    CUDA_CHECK(result.bind(mislabeled, ResultLayout::kDevice));
    g_scenario = "mislabeled-rejection/device-as-host";
    CHECK(xtbloom_compute(context.get(), &mislabeled.descriptor, &options, &result.descriptor) ==
          XTBLOOM_STATUS_INVALID_ARGUMENT);
    bool unchanged = false;
    CUDA_CHECK(result.unchanged(unchanged));
    CHECK(unchanged);
    bool guards = false;
    CUDA_CHECK(result.guards_intact(guards));
    CHECK(guards);
  }

  /* An ordinary host buffer mislabeled as CUDA_DEVICE must also fail closed
   * without reaching cudaMemcpy on a bogus address. */
  std::vector<double> host_positions(batch.positions.size(), 0.5);
  {
    PublicBatch mislabeled = batch;
    mislabeled.bind();
    mislabeled.descriptor.positions = {host_positions.data(),
                                       host_positions.size() * sizeof(double),
                                       XTBLOOM_MEMORY_CUDA_DEVICE, 0u};
    ResultOwner result;
    CUDA_CHECK(result.bind(mislabeled, ResultLayout::kHost));
    g_scenario = "mislabeled-rejection/host-as-device";
    CHECK(xtbloom_compute(context.get(), &mislabeled.descriptor, &options, &result.descriptor) ==
          XTBLOOM_STATUS_INVALID_ARGUMENT);
    bool unchanged = false;
    CUDA_CHECK(result.unchanged(unchanged));
    CHECK(unchanged);
    bool guards = false;
    CUDA_CHECK(result.guards_intact(guards));
    CHECK(guards);
  }

  CUDA_CHECK(cudaFree(device_positions));
  g_scenario = "mislabeled-rejection";
  return 0;
}

int test_stream_capture_transactionality(std::int32_t device, PublicBatch& batch,
                                         const xtbloom_compute_options_t& options) {
  g_scenario = "stream-capture-transactionality";
  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);
  ResultOwner result;
  CUDA_CHECK(result.bind(batch, ResultLayout::kHost));
  xtbloom_plan_t* raw_plan = nullptr;
  CHECK(xtbloom_plan_create(context.get(), &batch.descriptor, &options, &raw_plan) ==
        XTBLOOM_STATUS_SUCCESS);
  PlanHandle plan(raw_plan);
  xtbloom_request_t* raw_request = nullptr;
  CHECK(xtbloom_request_create(context.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle request(raw_request);

  CUDA_CHECK(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
  const xtbloom_status_t compute_status =
      xtbloom_compute(context.get(), &batch.descriptor, &options, &result.descriptor);
  const xtbloom_status_t enqueue_status = xtbloom_plan_compute_enqueue(
      plan.get(), &batch.descriptor, &options, &result.descriptor, request.get());
  const xtbloom_status_t context_enqueue_status = xtbloom_compute_enqueue(
      context.get(), &batch.descriptor, &options, &result.descriptor, request.get());
  cudaGraph_t graph = nullptr;
  const cudaError_t end_status = cudaStreamEndCapture(stream.get(), &graph);
  if (graph != nullptr) (void)cudaGraphDestroy(graph);
  CUDA_CHECK(end_status);
  CHECK(compute_status == XTBLOOM_STATUS_NOT_SUPPORTED);
  CHECK(enqueue_status == XTBLOOM_STATUS_NOT_SUPPORTED);
  CHECK(context_enqueue_status == XTBLOOM_STATUS_NOT_SUPPORTED);
  bool unchanged = false;
  CUDA_CHECK(result.unchanged(unchanged));
  CHECK(unchanged);
  xtbloom_request_info_t info{};
  CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_query(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.state == XTBLOOM_REQUEST_IDLE);
  return 0;
}

/* Keep the GFN1 profiler range limited to reusable public work: a fixed plan,
 * one stable mixed-input descriptor, one device-output descriptor, and a
 * reusable request. CPU qualification, FRESH cache seeding, the first strict
 * WARM call, and result downloads all remain outside the measured range. */
int test_gfn1_profile(std::int32_t device, xtbloom_context_t* cpu_context) {
  g_scenario = "GFN1/profile-reference";
  PublicBatch batch;
  CHECK(make_fixture_batch(4u, false, batch) == 0);
  /* One H2/He/LiH/CH2 cycle is physically ragged; the CH2 triplet keeps the
   * unrestricted scalar-SCC route active alongside restricted peers. */
  batch.spin_channels.back() = 2;
  batch.unpaired_electrons.back() = 2;
  batch.bind();

  xtbloom_compute_options_t options = make_compute_options();
  options.model = XTBLOOM_MODEL_GFN1_XTB;
  options.max_scc_iterations = 128;
  MaterializedResult reference;
  CHECK(run_cpu_reference(cpu_context, batch, options, reference) == 0);

  DeviceBatchInputs inputs;
  CUDA_CHECK(inputs.upload_all(batch));
  const auto input_identity = inputs.identity();
  bind_inputs(batch, &inputs, InputLayout::kMixed);

  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);

  xtbloom_plan_t* raw_plan = nullptr;
  CHECK(xtbloom_plan_create(context.get(), &batch.descriptor, &options, &raw_plan) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(raw_plan != nullptr);
  PlanHandle plan(raw_plan);
  ResultOwner result;
  CUDA_CHECK(result.bind(batch, ResultLayout::kDevice, options.flags));
  xtbloom_request_t* raw_request = nullptr;
  CHECK(xtbloom_request_create(context.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle request(raw_request);
  xtbloom_request_info_t info{};
  CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);

  g_scenario = "GFN1/profile-fresh-seed";
  CHECK(xtbloom_plan_compute_enqueue(plan.get(), &batch.descriptor, &options, &result.descriptor,
                                     request.get()) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
  CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.result_flags == reference.flags);
  CHECK(result.descriptor.flags == kResultFlagsCanary);
  MaterializedResult seed_actual;
  CUDA_CHECK(result.materialize(seed_actual));
  seed_actual.flags = info.result_flags;
  CHECK(compare_result(result, seed_actual, reference, options) == 0);

  xtbloom_compute_options_t warm_options = options;
  warm_options.scc_start_mode = XTBLOOM_SCC_START_WARM;
  g_scenario = "GFN1/profile-warmup";
  CHECK(xtbloom_plan_compute_enqueue(plan.get(), &batch.descriptor, &warm_options,
                                     &result.descriptor, request.get()) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
  CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.result_flags == reference.flags);
  CHECK(result.descriptor.flags == kResultFlagsCanary);
  MaterializedResult warmup_actual;
  CUDA_CHECK(result.materialize(warmup_actual));
  warmup_actual.flags = info.result_flags;
  CHECK(compare_result(result, warmup_actual, reference, warm_options) == 0);

  /* Each successful strict-WARM completion publishes the one-shot checkpoint
   * consumed by the next iteration. The range therefore measures exactly ten
   * complete public transactions with no setup or correctness copies. */
  constexpr int kProfileIterations = 10;
  g_scenario = "GFN1/profile-steady-state";
  CUDA_CHECK(cudaProfilerStart());
  for (int iteration = 0; iteration < kProfileIterations; ++iteration) {
    CHECK(xtbloom_plan_compute_enqueue(plan.get(), &batch.descriptor, &warm_options,
                                       &result.descriptor,
                                       request.get()) == XTBLOOM_STATUS_SUCCESS);
    CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
    CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
    CHECK(info.result_flags == reference.flags);
    CHECK(result.descriptor.flags == kResultFlagsCanary);
  }
  CUDA_CHECK(cudaProfilerStop());

  CHECK(inputs.identity() == input_identity);
  MaterializedResult actual;
  CUDA_CHECK(result.materialize(actual));
  actual.flags = info.result_flags;
  CHECK(compare_result(result, actual, reference, warm_options) == 0);
  CHECK(result.descriptor.flags == kResultFlagsCanary);
  std::printf("gfn1_profile_iterations=%d\n", kProfileIterations);
  return 0;
}

/* GFN1 uses the same public transaction surface as GFN2, but its SCC state is
 * scalar and its terminal model is D3/halogen rather than D4/AES2. Exercise
 * the complete route through CPU-qualified ragged references instead of
 * relying on backend-internal buffers that could accidentally retain GFN2
 * defaults. */
int test_gfn1_public_execution(std::int32_t device, xtbloom_context_t* cpu_context,
                               bool sanitizer_mode = false) {
  g_scenario = "GFN1/restricted-LiH-reference";
  HostSccCaseOptions lih_options{};
  lih_options.systems = {SmallSystemKind::kLiH};
  lih_options.maximum_iterations = 128u;
  lih_options.residual_tolerance = 1.0e-8;
  lih_options.energy_tolerance = 1.0e-8;
  HostSccCase lih_fixture;
  std::string lih_error;
  CHECK(HostSccCase::create(lih_options, lih_fixture, lih_error) == XTBLOOM_STATUS_SUCCESS);
  PublicBatch restricted_lih = PublicBatch::from_fixture(lih_fixture);
  restricted_lih.bind();

  xtbloom_compute_options_t options = make_compute_options();
  options.model = XTBLOOM_MODEL_GFN1_XTB;
  options.max_scc_iterations = 128;
  MaterializedResult lih_reference;
  CHECK(run_cpu_reference(cpu_context, restricted_lih, options, lih_reference) == 0);

  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);
  g_scenario = "GFN1/restricted-LiH-CUDA";
  CHECK(execute_cuda_and_compare(context.get(), restricted_lih, options, ResultLayout::kHost,
                                 lih_reference) == 0);

  g_scenario = "GFN1/public-ragged-reference";
  PublicBatch batch;
  CHECK(make_fixture_batch(4u, false, batch) == 0);
  /* Keep an explicit unrestricted peer in the same physical ragged batch. */
  batch.spin_channels.back() = 2;
  batch.unpaired_electrons.back() = 2;
  batch.bind();

  MaterializedResult reference;
  CHECK(run_cpu_reference(cpu_context, batch, options, reference) == 0);

  DeviceBatchInputs device_inputs;
  CUDA_CHECK(device_inputs.upload_all(batch));
  const std::array<std::pair<InputLayout, ResultLayout>, 3> layouts{{
      {InputLayout::kHost, ResultLayout::kHost},
      {InputLayout::kDevice, ResultLayout::kDevice},
      {InputLayout::kMixed, ResultLayout::kMixed},
  }};
  for (const auto& [input_layout, result_layout] : layouts) {
    g_scenario =
        input_layout == InputLayout::kHost
            ? "GFN1/direct-host"
            : (input_layout == InputLayout::kDevice ? "GFN1/direct-device" : "GFN1/direct-mixed");
    bind_inputs(batch, input_layout == InputLayout::kHost ? nullptr : &device_inputs, input_layout);
    CHECK(execute_cuda_and_compare(context.get(), batch, options, result_layout, reference) == 0);
  }

  /* Compute Sanitizer instruments the same production Graph once for a
   * restricted system and once for a heterogeneous ragged batch. The default
   * and --gfn1-only entries retain the broader repeated-call transaction
   * matrix without multiplying instruction-level sanitizer cost. */
  if (sanitizer_mode) {
    return 0;
  }

  g_scenario = "GFN1/direct-default-stream";
  xtbloom_status_t default_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle default_context =
      make_context(XTBLOOM_BACKEND_CUDA, device, nullptr, default_status);
  CHECK(default_status == XTBLOOM_STATUS_SUCCESS);
  bind_inputs(batch, nullptr, InputLayout::kHost);
  CHECK(execute_cuda_and_compare(default_context.get(), batch, options, ResultLayout::kHost,
                                 reference) == 0);

  g_scenario = "GFN1/context-enqueue";
  bind_inputs(batch, &device_inputs, InputLayout::kMixed);
  ResultOwner async_result;
  CUDA_CHECK(async_result.bind(batch, ResultLayout::kMixed, options.flags));
  xtbloom_request_t* raw_request = nullptr;
  CHECK(xtbloom_request_create(context.get(), &raw_request) == XTBLOOM_STATUS_SUCCESS);
  RequestHandle request(raw_request);
  CHECK(xtbloom_compute_enqueue(context.get(), &batch.descriptor, &options,
                                &async_result.descriptor, request.get()) == XTBLOOM_STATUS_SUCCESS);
  xtbloom_request_info_t info{};
  CHECK(xtbloom_request_info_init(&info, sizeof(info)) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.state == XTBLOOM_REQUEST_COMPLETE);
  CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult async_actual;
  CUDA_CHECK(async_result.materialize(async_actual));
  async_actual.flags = info.result_flags;
  CHECK(compare_result(async_result, async_actual, reference, options) == 0);

  g_scenario = "GFN1/plan-first-warm-rejection";
  xtbloom_plan_t* raw_plan = nullptr;
  CHECK(xtbloom_plan_create(context.get(), &batch.descriptor, &options, &raw_plan) ==
        XTBLOOM_STATUS_SUCCESS);
  CHECK(raw_plan != nullptr);
  PlanHandle plan(raw_plan);
  xtbloom_compute_options_t warm_options = options;
  warm_options.scc_start_mode = XTBLOOM_SCC_START_WARM;
  ResultOwner first_warm_result;
  CUDA_CHECK(first_warm_result.bind(batch, ResultLayout::kDevice, warm_options.flags));
  CHECK(xtbloom_plan_compute(plan.get(), &batch.descriptor, &warm_options,
                             &first_warm_result.descriptor) == XTBLOOM_STATUS_INVALID_ARGUMENT);
  bool unchanged = false;
  CUDA_CHECK(first_warm_result.unchanged(unchanged));
  CHECK(unchanged);

  g_scenario = "GFN1/plan-fresh";
  ResultOwner plan_result;
  CUDA_CHECK(plan_result.bind(batch, ResultLayout::kHost, options.flags));
  CHECK(xtbloom_plan_compute(plan.get(), &batch.descriptor, &options, &plan_result.descriptor) ==
        XTBLOOM_STATUS_SUCCESS);
  MaterializedResult plan_actual;
  CUDA_CHECK(plan_result.materialize(plan_actual));
  CHECK(compare_result(plan_result, plan_actual, reference, options) == 0);

  g_scenario = "GFN1/plan-warm-enqueue";
  ResultOwner warm_result;
  CUDA_CHECK(warm_result.bind(batch, ResultLayout::kDevice, warm_options.flags));
  CHECK(xtbloom_plan_compute_enqueue(plan.get(), &batch.descriptor, &warm_options,
                                     &warm_result.descriptor,
                                     request.get()) == XTBLOOM_STATUS_SUCCESS);
  CHECK(xtbloom_request_wait(request.get(), &info) == XTBLOOM_STATUS_SUCCESS);
  CHECK(info.completion_status == XTBLOOM_STATUS_SUCCESS);
  MaterializedResult warm_actual;
  CUDA_CHECK(warm_result.materialize(warm_actual));
  warm_actual.flags = info.result_flags;
  CHECK(compare_result(warm_result, warm_actual, reference, warm_options) == 0);

  g_scenario = "GFN1/plan-changed-geometry";
  batch.perturb(0.006);
  CUDA_CHECK(device_inputs.upload_numerical(batch));
  bind_inputs(batch, &device_inputs, InputLayout::kDevice);
  MaterializedResult changed_reference;
  CHECK(run_cpu_reference(cpu_context, batch, options, changed_reference) == 0);
  bind_inputs(batch, &device_inputs, InputLayout::kDevice);
  ResultOwner changed_result;
  CUDA_CHECK(changed_result.bind(batch, ResultLayout::kMixed, options.flags));
  CHECK(xtbloom_plan_compute(plan.get(), &batch.descriptor, &options, &changed_result.descriptor) ==
        XTBLOOM_STATUS_SUCCESS);
  MaterializedResult changed_actual;
  CUDA_CHECK(changed_result.materialize(changed_actual));
  CHECK(compare_result(changed_result, changed_actual, changed_reference, options) == 0);

  /* The embedded coordinate covers GFN1 point-charge screening, point-force
   * publication, and caller-owned periodic b/A operators in one true ragged
   * public request. */
  g_scenario = "GFN1/point-charge-periodic-mixed";
  PublicBatch embedded;
  CHECK(make_fixture_batch(4u, true, embedded) == 0);
  embedded.spin_channels.back() = 2;
  embedded.unpaired_electrons.back() = 2;
  embedded.bind();
  xtbloom_compute_options_t embedded_options = options;
  embedded_options.flags |= XTBLOOM_COMPUTE_POINT_CHARGE_FORCES;
  MaterializedResult embedded_reference;
  CHECK(run_cpu_reference(cpu_context, embedded, embedded_options, embedded_reference) == 0);
  DeviceBatchInputs embedded_inputs;
  CUDA_CHECK(embedded_inputs.upload_all(embedded));
  bind_inputs(embedded, &embedded_inputs, InputLayout::kMixed);
  CHECK(execute_cuda_and_compare(context.get(), embedded, embedded_options, ResultLayout::kMixed,
                                 embedded_reference) == 0);

  bind_inputs(batch, nullptr, InputLayout::kHost);
  CHECK(test_public_peer_failure_isolated(device, cpu_context, options) == 0);

  bind_inputs(batch, nullptr, InputLayout::kHost);
  CHECK(test_stream_capture_transactionality(device, batch, options) == 0);
  return 0;
}

struct ThreadCall {
  xtbloom_context_t* context = nullptr;
  PublicBatch* batch = nullptr;
  const xtbloom_compute_options_t* options = nullptr;
  ResultOwner* result = nullptr;
  xtbloom_status_t status = XTBLOOM_STATUS_INTERNAL_ERROR;
  std::string error;
};

void run_thread_call(ThreadCall& call, std::atomic<int>& ready, std::atomic<bool>& start) {
  ready.fetch_add(1, std::memory_order_release);
  while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
  call.status = xtbloom_compute(call.context, &call.batch->descriptor, call.options,
                                &call.result->descriptor);
  if (call.status != XTBLOOM_STATUS_SUCCESS) call.error = xtbloom_get_last_error();
}

int verify_thread_call(ThreadCall& call, const MaterializedResult& reference,
                       const xtbloom_compute_options_t& options) {
  if (call.status != XTBLOOM_STATUS_SUCCESS) {
    std::fprintf(stderr, "threaded public CUDA call failed in %s: status=%d error=%s\n", g_scenario,
                 static_cast<int>(call.status), call.error.c_str());
    return __LINE__;
  }
  MaterializedResult actual;
  CUDA_CHECK(call.result->materialize(actual));
  return compare_result(*call.result, actual, reference, options);
}

int test_same_context_serialization(std::int32_t device, xtbloom_context_t* cpu_context,
                                    const PublicBatch& seed,
                                    const xtbloom_compute_options_t& options) {
  g_scenario = "same-context/two-threads";
  PublicBatch first = seed;
  PublicBatch second = seed;
  first.perturb(0.004);
  second.perturb(0.011);
  MaterializedResult first_reference;
  MaterializedResult second_reference;
  CHECK(run_cpu_reference(cpu_context, first, options, first_reference) == 0);
  CHECK(run_cpu_reference(cpu_context, second, options, second_reference) == 0);

  StreamOwner stream;
  CUDA_CHECK(stream.create());
  xtbloom_status_t context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle context = make_context(XTBLOOM_BACKEND_CUDA, device, stream.get(), context_status);
  CHECK(context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(context != nullptr);
  ResultOwner first_result;
  ResultOwner second_result;
  CUDA_CHECK(first_result.bind(first, ResultLayout::kHost));
  CUDA_CHECK(second_result.bind(second, ResultLayout::kHost));

  ThreadCall first_call{
      context.get(), &first, &options, &first_result, XTBLOOM_STATUS_INTERNAL_ERROR, {}};
  ThreadCall second_call{
      context.get(), &second, &options, &second_result, XTBLOOM_STATUS_INTERNAL_ERROR, {}};
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  std::thread first_thread(run_thread_call, std::ref(first_call), std::ref(ready), std::ref(start));
  std::thread second_thread(run_thread_call, std::ref(second_call), std::ref(ready),
                            std::ref(start));
  while (ready.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  start.store(true, std::memory_order_release);
  first_thread.join();
  second_thread.join();
  CHECK(verify_thread_call(first_call, first_reference, options) == 0);
  CHECK(verify_thread_call(second_call, second_reference, options) == 0);
  return 0;
}

int test_independent_contexts(std::int32_t device, xtbloom_context_t* cpu_context,
                              const PublicBatch& seed, const xtbloom_compute_options_t& options) {
  g_scenario = "independent-contexts/two-threads";
  PublicBatch first = seed;
  PublicBatch second = seed;
  first.perturb(0.006);
  second.perturb(0.014);
  MaterializedResult first_reference;
  MaterializedResult second_reference;
  CHECK(run_cpu_reference(cpu_context, first, options, first_reference) == 0);
  CHECK(run_cpu_reference(cpu_context, second, options, second_reference) == 0);

  StreamOwner first_stream;
  StreamOwner second_stream;
  CUDA_CHECK(first_stream.create());
  CUDA_CHECK(second_stream.create());
  xtbloom_status_t first_context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  xtbloom_status_t second_context_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle first_context =
      make_context(XTBLOOM_BACKEND_CUDA, device, first_stream.get(), first_context_status);
  ContextHandle second_context =
      make_context(XTBLOOM_BACKEND_CUDA, device, second_stream.get(), second_context_status);
  CHECK(first_context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(second_context_status == XTBLOOM_STATUS_SUCCESS);
  CHECK(first_context != nullptr);
  CHECK(second_context != nullptr);
  ResultOwner first_result;
  ResultOwner second_result;
  CUDA_CHECK(first_result.bind(first, ResultLayout::kDevice));
  CUDA_CHECK(second_result.bind(second, ResultLayout::kMixed));

  ThreadCall first_call{first_context.get(),           &first, &options, &first_result,
                        XTBLOOM_STATUS_INTERNAL_ERROR, {}};
  ThreadCall second_call{second_context.get(),          &second, &options, &second_result,
                         XTBLOOM_STATUS_INTERNAL_ERROR, {}};
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  std::thread first_thread(run_thread_call, std::ref(first_call), std::ref(ready), std::ref(start));
  std::thread second_thread(run_thread_call, std::ref(second_call), std::ref(ready),
                            std::ref(start));
  while (ready.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  start.store(true, std::memory_order_release);
  first_thread.join();
  second_thread.join();
  CHECK(verify_thread_call(first_call, first_reference, options) == 0);
  CHECK(verify_thread_call(second_call, second_reference, options) == 0);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const bool request_only = argc == 2 && std::strcmp(argv[1], "--request-only") == 0;
  const bool request_sanitizer = argc == 2 && std::strcmp(argv[1], "--request-sanitizer") == 0;
  const bool request_profile = argc == 2 && std::strcmp(argv[1], "--request-profile") == 0;
  const bool context_request_sanitizer =
      argc == 2 && std::strcmp(argv[1], "--context-request-sanitizer") == 0;
  const bool context_request_profile =
      argc == 2 && std::strcmp(argv[1], "--context-request-profile") == 0;
  const bool mixer_sanitizer = argc == 2 && std::strcmp(argv[1], "--mixer-sanitizer") == 0;
  const bool lattice_only = argc == 2 && std::strcmp(argv[1], "--lattice-only") == 0;
  const bool lattice_sanitizer = argc == 2 && std::strcmp(argv[1], "--lattice-sanitizer") == 0;
  const bool periodic_only = argc == 2 && std::strcmp(argv[1], "--periodic-only") == 0;
  const bool periodic_sanitizer = argc == 2 && std::strcmp(argv[1], "--periodic-sanitizer") == 0;
  const bool electric_field_only = argc == 2 && std::strcmp(argv[1], "--electric-field-only") == 0;
  const bool gfn1_only = argc == 2 && std::strcmp(argv[1], "--gfn1-only") == 0;
  const bool gfn1_sanitizer = argc == 2 && std::strcmp(argv[1], "--gfn1-sanitizer") == 0;
  const bool gfn1_profile = argc == 2 && std::strcmp(argv[1], "--gfn1-profile") == 0;
  if (argc != 1 && !request_only && !request_sanitizer && !request_profile &&
      !context_request_sanitizer && !context_request_profile && !mixer_sanitizer && !lattice_only &&
      !lattice_sanitizer && !periodic_only && !periodic_sanitizer && !electric_field_only &&
      !gfn1_only && !gfn1_sanitizer && !gfn1_profile) {
    std::fprintf(stderr,
                 "usage: %s [--request-only|--request-sanitizer|--request-profile|"
                 "--context-request-sanitizer|--context-request-profile|"
                 "--mixer-sanitizer|--lattice-only|--lattice-sanitizer|--periodic-only|"
                 "--periodic-sanitizer|--electric-field-only|--gfn1-only|--gfn1-sanitizer|"
                 "--gfn1-profile]\n",
                 argv[0]);
    return 2;
  }
  int device_count = 0;
  const cudaError_t count_status = cudaGetDeviceCount(&device_count);
  if (count_status == cudaErrorNoDevice || device_count == 0) {
    std::puts("cuda_public_api_test: SKIP (no CUDA device)");
    return 0;
  }
  if (count_status != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceCount failed: %s\n", cudaGetErrorString(count_status));
    return 1;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDevice failed\n");
    return 1;
  }
  if (lattice_only) {
    if (const int line = test_native_lattice_refusal_matrix(device); line != 0) return line;
    return test_cuda_plan_lattice_request_gate(device);
  }
  if (lattice_sanitizer) {
    if (const int line = test_native_lattice_refusal_matrix(device); line != 0) return line;
    return test_cuda_plan_lattice_request_gate(device, true);
  }

  PublicBatch batch;
  g_scenario = "fixture";
  if (const int line = make_fixture_batch(batch); line != 0) return line;
  const xtbloom_compute_options_t options = make_compute_options();
  xtbloom_status_t cpu_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  ContextHandle cpu_context = make_context(XTBLOOM_BACKEND_CPU, -1, nullptr, cpu_status);
  if (cpu_status != XTBLOOM_STATUS_SUCCESS || cpu_context == nullptr) {
    std::fprintf(stderr, "failed to create CPU reference context: %s\n", xtbloom_get_last_error());
    return 1;
  }
  if (gfn1_only) return test_gfn1_public_execution(device, cpu_context.get());
  if (gfn1_sanitizer) return test_gfn1_public_execution(device, cpu_context.get(), true);
  if (gfn1_profile) return test_gfn1_profile(device, cpu_context.get());
  if (periodic_only) {
    if (const int line = test_native_periodic_cuda_bridge(device, cpu_context.get()); line != 0) {
      return line;
    }
    return test_native_periodic_cuda_parity_and_semantics(device, cpu_context.get(), false);
  }
  if (periodic_sanitizer) {
    return test_native_periodic_cuda_parity_and_semantics(device, cpu_context.get(), true);
  }
  MaterializedResult reference;
  g_scenario = "CPU-reference";
  if (const int line = run_cpu_reference(cpu_context.get(), batch, options, reference); line != 0) {
    return line;
  }

  /* Compute Sanitizer can make unrelated public matrices prohibitively slow
   * or invalidate real-time blocked-stream watchdogs through instrumentation
   * overhead. These opt-in entry points preserve default CTest coverage while
   * keeping each production path independently sanitizable. */
  if (request_only) {
    if (const int line = test_cuda_context_enqueue(device, cpu_context.get(), options); line != 0) {
      return line;
    }
    return test_cuda_plan_api(device, cpu_context.get(), options, PlanTestMode::kRequestOnly);
  }
  if (request_sanitizer) {
    return test_cuda_plan_api(device, cpu_context.get(), options, PlanTestMode::kSanitizer);
  }
  if (request_profile) {
    return test_cuda_plan_api(device, cpu_context.get(), options,
                              PlanTestMode::kProfileSteadyState);
  }
  if (context_request_sanitizer) {
    return test_cuda_context_enqueue(device, cpu_context.get(), options, PlanTestMode::kSanitizer);
  }
  if (context_request_profile) {
    return test_cuda_context_enqueue(device, cpu_context.get(), options,
                                     PlanTestMode::kProfileSteadyState);
  }
  if (mixer_sanitizer) {
    return test_public_mixer_controls_and_reproducibility(device, cpu_context.get());
  }
  if (electric_field_only) {
    if (const int line = test_public_electric_field_execution(device, cpu_context.get());
        line != 0) {
      return line;
    }
    return test_public_electric_field_rejection_is_transactional(device);
  }

  if (const int line = test_host_device_mixed_and_streams(device, batch, options, reference);
      line != 0) {
    return line;
  }
  if (const int line = test_public_peer_failure_isolated(device, cpu_context.get(), options);
      line != 0) {
    return line;
  }
  if (const int line = test_cuda_plan_api(device, cpu_context.get(), options); line != 0) {
    return line;
  }
  if (const int line = test_cuda_context_enqueue(device, cpu_context.get(), options); line != 0) {
    return line;
  }
  if (const int line = test_public_representability_matrix(device, cpu_context.get(), options);
      line != 0) {
    return line;
  }
  if (const int line = test_public_mixer_controls_and_reproducibility(device, cpu_context.get());
      line != 0) {
    return line;
  }
  if (const int line = test_native_periodic_cuda_bridge(device, cpu_context.get()); line != 0) {
    return line;
  }
  if (const int line =
          test_native_periodic_cuda_parity_and_semantics(device, cpu_context.get(), false);
      line != 0) {
    return line;
  }
  if (const int line = test_native_lattice_refusal_matrix(device); line != 0) return line;
  if (const int line = test_public_warm_start_transactions(device); line != 0) return line;
  if (const int line = test_public_electric_field_execution(device, cpu_context.get()); line != 0) {
    return line;
  }
  if (const int line = test_public_electric_field_rejection_is_transactional(device); line != 0) {
    return line;
  }
  if (const int line = test_input_descriptor_matrix(device, cpu_context.get(), options);
      line != 0) {
    return line;
  }
  if (const int line =
          test_current_device_restored(device_count, device, batch, options, reference);
      line != 0) {
    return line;
  }
  if (const int line = test_public_wrong_device_rejection(device_count, device, batch, options);
      line != 0) {
    return line;
  }
  if (const int line = test_public_mislabeled_rejection(device, batch, options, reference);
      line != 0) {
    return line;
  }
  if (const int line = test_gfn1_public_execution(device, cpu_context.get()); line != 0) {
    return line;
  }
  if (const int line = test_stream_capture_transactionality(device, batch, options); line != 0) {
    return line;
  }
  if (const int line = test_same_context_serialization(device, cpu_context.get(), batch, options);
      line != 0) {
    return line;
  }
  if (const int line = test_independent_contexts(device, cpu_context.get(), batch, options);
      line != 0) {
    return line;
  }
  return 0;
}
