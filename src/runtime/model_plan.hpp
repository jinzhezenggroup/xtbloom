#ifndef XTBLOOM_RUNTIME_MODEL_PLAN_HPP
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#define XTBLOOM_RUNTIME_MODEL_PLAN_HPP

#include <cstdint>
#include <memory>
#include <string>

#include "runtime/model_registry.hpp"
#include "xtbloom/xtbloom.h"

namespace xtbloom::detail {

struct Context;
struct RequestSubmission;

/*
 * Model-dispatched public fixed-topology plan.
 *
 * Binds immutable topology (atom/point/response offsets, atomic numbers,
 * charges, spin channels, and ABI-v4 native-lattice geometry/masks) plus the
 * compute policy for either CPU or CUDA without redundant wrapper layers.
 * CPU plans share their creating context's CpuWorkerPool while keeping
 * per-plan execution caches and WARM checkpoints isolated.
 */
class ModelPlan {
 public:
  ModelPlan();
  ~ModelPlan();

  ModelPlan(const ModelPlan&) = delete;
  ModelPlan& operator=(const ModelPlan&) = delete;

  xtbloom_status_t create(Context& context, const xtbloom_batch_t& batch,
                          const xtbloom_compute_options_t& options, std::string& error);
  xtbloom_status_t query_workspace(std::uint32_t compute_flags, xtbloom_workspace_query_t& query,
                                   std::string& error);
  xtbloom_status_t compute(const xtbloom_batch_t& batch, const xtbloom_compute_options_t& options,
                           xtbloom_batch_result_t& result, std::string& error);
  xtbloom_status_t enqueue(const xtbloom_batch_t& batch, const xtbloom_compute_options_t& options,
                           const xtbloom_batch_result_t& result, RequestSubmission& submission,
                           std::string& error);
  void destroy() noexcept;

  [[nodiscard]] bool valid() const noexcept;
  [[nodiscard]] Context* context() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xtbloom::detail

#endif  // XTBLOOM_RUNTIME_MODEL_PLAN_HPP
