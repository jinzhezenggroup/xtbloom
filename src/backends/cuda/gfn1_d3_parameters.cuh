#ifndef XTBLOOM_BACKENDS_CUDA_GFN1_D3_PARAMETERS_CUH
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#define XTBLOOM_BACKENDS_CUDA_GFN1_D3_PARAMETERS_CUH

#include <cstdint>
#include <string>
#include <type_traits>

#include "data/parameters/gfn1_d3.hpp"

namespace xtbloom::detail::cuda {

/* Immutable per-device GFN1 D3(BJ) element and pair parameter table (~259 KiB).
 * Uploaded once per CUDA device so GFN1 classical correction plans do not
 * materialize O(N_pairs * 49) expanded C6/damping arrays per topology. */
struct Gfn1D3DeviceTable {
  const parameters::gfn1_d3::D3ElementData* elements = nullptr;
  const parameters::gfn1_d3::D3PairData* pairs = nullptr;
  const double* reference_c6 = nullptr;
  const double* r4r2 = nullptr;
  std::int64_t element_count = 0;
  std::int64_t pair_count = 0;
  std::int64_t reference_c6_count = 0;
  double dispersion_a1 = 0.0;
  double dispersion_a2 = 0.0;
};

static_assert(std::is_trivially_copyable_v<Gfn1D3DeviceTable>);
static_assert(std::is_standard_layout_v<Gfn1D3DeviceTable>);

}  // namespace xtbloom::detail::cuda

namespace xtbloom::detail {

bool ensure_cuda_gfn1_d3_parameters(std::int32_t device_id, cuda::Gfn1D3DeviceTable& table_out,
                                    std::string& error);

std::uint64_t cuda_gfn1_d3_parameter_upload_count(std::int32_t device_id);

}  // namespace xtbloom::detail

#endif  // XTBLOOM_BACKENDS_CUDA_GFN1_D3_PARAMETERS_CUH
