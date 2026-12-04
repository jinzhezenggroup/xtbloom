#ifndef XTBLOOM_RUNTIME_FAULT_INJECTION_HPP
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#define XTBLOOM_RUNTIME_FAULT_INJECTION_HPP

#include <cstddef>

namespace xtbloom::detail {

#if defined(XTBLOOM_ALLOCATION_FAULT_INJECTION_TESTING)
/* Arm a deterministic thread-local allocation failure after `skip_count`
 * checked allocation sites succeed (0 fails the immediate next site). This
 * hook exists only in the standalone fault-injection test target and compiles
 * to a constant `false` in every production library and wheel build. */
void arm_allocation_failure_after_for_testing(std::size_t skip_count) noexcept;
void disarm_allocation_failure_for_testing() noexcept;
bool should_fail_allocation_for_testing() noexcept;
#else
inline constexpr bool should_fail_allocation_for_testing() noexcept { return false; }
#endif

}  // namespace xtbloom::detail

#endif  // XTBLOOM_RUNTIME_FAULT_INJECTION_HPP
