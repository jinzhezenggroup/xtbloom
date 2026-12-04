#include "backends/cuda/gfn1_d3_parameters.cuh"
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "data/parameters/gfn1.hpp"
#include "data/parameters/gfn1_d3.hpp"

namespace xtbloom::detail::cuda {
namespace {

constexpr std::size_t align_up_256(std::size_t offset) noexcept {
  return (offset + 255u) & ~std::size_t{255u};
}

constexpr std::size_t kReferenceC6Offset = 0u;
constexpr std::size_t kReferenceC6Bytes = parameters::gfn1_d3::kReferenceC6.size() * sizeof(double);
constexpr std::size_t kR4R2Offset = align_up_256(kReferenceC6Offset + kReferenceC6Bytes);
constexpr std::size_t kR4R2Bytes = parameters::gfn1_d3::kR4R2.size() * sizeof(double);
constexpr std::size_t kPairsOffset = align_up_256(kR4R2Offset + kR4R2Bytes);
constexpr std::size_t kPairsBytes =
    parameters::gfn1_d3::kPairs.size() * sizeof(parameters::gfn1_d3::D3PairData);
constexpr std::size_t kElementsOffset = align_up_256(kPairsOffset + kPairsBytes);
constexpr std::size_t kElementsBytes =
    parameters::gfn1_d3::kElements.size() * sizeof(parameters::gfn1_d3::D3ElementData);
constexpr std::size_t kTotalTableArenaBytes = align_up_256(kElementsOffset + kElementsBytes);

struct UploadState {
  std::mutex mutex;
  std::vector<std::uint8_t> ready;
  std::vector<Gfn1D3DeviceTable> tables;
  std::vector<std::uint64_t> upload_count;
};

UploadState& upload_state() {
  static UploadState state;
  return state;
}

bool cuda_success(cudaError_t status, const char* operation, std::string& error) {
  if (status == cudaSuccess) {
    return true;
  }
  error = std::string(operation) + ": " + cudaGetErrorString(status);
  return false;
}

bool restore_device(int previous_device, int selected_device, std::string& error) {
  if (previous_device == selected_device) {
    return true;
  }
  return cuda_success(cudaSetDevice(previous_device), "failed to restore the CUDA device", error);
}

}  // namespace
}  // namespace xtbloom::detail::cuda

namespace xtbloom::detail {

bool ensure_cuda_gfn1_d3_parameters(std::int32_t device_id, cuda::Gfn1D3DeviceTable& table_out,
                                    std::string& error) {
  int device_count = 0;
  if (!cuda::cuda_success(cudaGetDeviceCount(&device_count),
                          "failed to query CUDA devices before GFN1 D3 parameter upload", error)) {
    return false;
  }
  if (device_id < 0 || device_id >= device_count) {
    error = "cannot upload GFN1 D3 parameters to an invalid CUDA device";
    return false;
  }

  cuda::UploadState& state = cuda::upload_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  try {
    state.ready.resize(static_cast<std::size_t>(device_count), 0u);
    state.tables.resize(static_cast<std::size_t>(device_count));
    state.upload_count.resize(static_cast<std::size_t>(device_count), 0u);
  } catch (const std::bad_alloc&) {
    error = "failed to allocate CUDA GFN1 D3 parameter-upload bookkeeping";
    return false;
  }

  const std::size_t index = static_cast<std::size_t>(device_id);
  if (state.ready[index] != 0u) {
    table_out = state.tables[index];
    error.clear();
    return true;
  }

  int previous_device = -1;
  if (!cuda::cuda_success(cudaGetDevice(&previous_device),
                          "failed to query the current CUDA device", error)) {
    return false;
  }
  if (previous_device != device_id &&
      !cuda::cuda_success(cudaSetDevice(device_id),
                          "failed to select the CUDA GFN1 D3 parameter device", error)) {
    return false;
  }

  std::byte* arena = nullptr;
  bool ok =
      cuda::cuda_success(cudaMalloc(reinterpret_cast<void**>(&arena), cuda::kTotalTableArenaBytes),
                         "failed to allocate device GFN1 D3 parameter table", error);
  ok = ok && cuda::cuda_success(cudaMemcpy(arena + cuda::kReferenceC6Offset,
                                           parameters::gfn1_d3::kReferenceC6.data(),
                                           cuda::kReferenceC6Bytes, cudaMemcpyHostToDevice),
                                "failed to upload GFN1 D3 reference C6 parameters", error);
  ok = ok &&
       cuda::cuda_success(cudaMemcpy(arena + cuda::kR4R2Offset, parameters::gfn1_d3::kR4R2.data(),
                                     cuda::kR4R2Bytes, cudaMemcpyHostToDevice),
                          "failed to upload GFN1 D3 r4r2 parameters", error);
  ok = ok &&
       cuda::cuda_success(cudaMemcpy(arena + cuda::kPairsOffset, parameters::gfn1_d3::kPairs.data(),
                                     cuda::kPairsBytes, cudaMemcpyHostToDevice),
                          "failed to upload GFN1 D3 pair metadata", error);
  ok = ok && cuda::cuda_success(
                 cudaMemcpy(arena + cuda::kElementsOffset, parameters::gfn1_d3::kElements.data(),
                            cuda::kElementsBytes, cudaMemcpyHostToDevice),
                 "failed to upload GFN1 D3 element metadata", error);
  if (!ok && arena != nullptr) {
    (void)cudaFree(arena);
    arena = nullptr;
  }

  std::string restore_error;
  const bool restored = cuda::restore_device(previous_device, device_id, restore_error);
  if (!restored) {
    if (arena != nullptr) {
      if (cudaSetDevice(device_id) == cudaSuccess) {
        (void)cudaFree(arena);
        (void)cudaSetDevice(previous_device);
      }
    }
    if (ok) {
      error = std::move(restore_error);
    } else {
      error += "; " + restore_error;
    }
    return false;
  }
  if (!ok) {
    return false;
  }

  cuda::Gfn1D3DeviceTable table{};
  table.reference_c6 = reinterpret_cast<const double*>(arena + cuda::kReferenceC6Offset);
  table.r4r2 = reinterpret_cast<const double*>(arena + cuda::kR4R2Offset);
  table.pairs =
      reinterpret_cast<const parameters::gfn1_d3::D3PairData*>(arena + cuda::kPairsOffset);
  table.elements =
      reinterpret_cast<const parameters::gfn1_d3::D3ElementData*>(arena + cuda::kElementsOffset);
  table.element_count = static_cast<std::int64_t>(parameters::gfn1_d3::kElementCount);
  table.pair_count = static_cast<std::int64_t>(parameters::gfn1_d3::kElementPairCount);
  table.reference_c6_count = static_cast<std::int64_t>(parameters::gfn1_d3::kReferenceC6Count);
  table.dispersion_a1 = parameters::gfn1::kGlobal.dispersion_a1;
  table.dispersion_a2 = parameters::gfn1::kGlobal.dispersion_a2;

  state.tables[index] = table;
  state.ready[index] = 1u;
  ++state.upload_count[index];
  table_out = table;
  error.clear();
  return true;
}

std::uint64_t cuda_gfn1_d3_parameter_upload_count(std::int32_t device_id) {
  cuda::UploadState& state = cuda::upload_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (device_id < 0 || static_cast<std::size_t>(device_id) >= state.upload_count.size()) {
    return 0u;
  }
  return state.upload_count[static_cast<std::size_t>(device_id)];
}

}  // namespace xtbloom::detail
