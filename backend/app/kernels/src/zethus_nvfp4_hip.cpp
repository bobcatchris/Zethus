// The NVFP4 decode's dispatch entry and its runner: the code object to load, the symbol to look up,
// the grid to launch, and the shape checks.
#include <cstdint>
#include <limits>

#include "zethus/backend/adapter.hpp"
#include "zethus/hip/dispatch.hpp"
#include "zethus/hip/hip_context.hpp"
#include "zethus/hip/runners.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus_nvfp4_args.h"

namespace zethus::hip {
namespace {

w4a8::LaunchPlan nvfp4_plan(std::uint32_t rows) {
  return w4a8::LaunchPlan{rows, 1u, 1u, nvfp4::kDecodeThreads, 0u};
}

bool nvfp4_supported(std::uint32_t out_features, std::uint32_t in_features) noexcept {
  constexpr std::uint32_t kIntMax = static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
  return out_features != 0 && out_features <= kIntMax && in_features != 0 && in_features <= kIntMax &&
         (in_features % nvfp4::kGroup) == 0;
}

}  // namespace

const DispatchEntry& nvfp4_decode_entry() {
  static const DispatchEntry entry{
      "DEQUANT_NVFP4",
      nvfp4::kDecodeKernel,
      &nvfp4_device_images,
      &nvfp4_plan,
      &nvfp4_supported,
  };
  return entry;
}

Status HipNvfp4Runner::check(const Nvfp4DecodeProblem& p) {
  if (p.packed == nullptr || p.scales == nullptr || p.out == nullptr) {
    return make_error(Errc::InvalidArgument, "NVFP4 decode: a pointer is null");
  }
  if (p.row_begin > p.row_end || p.row_end > p.out_features) {
    return make_error(Errc::InvalidArgument, strf("NVFP4 decode: rows %u..%u are outside a layer of %u rows", p.row_begin,
                                                  p.row_end, p.out_features));
  }
  if (!nvfp4_supported(p.out_features, p.in_features)) {
    return make_error(Errc::Unsupported,
                      strf("NVFP4 decode: a %u x %u layer is not a shape the kernel takes (columns must be a multiple of %u, "
                           "both extents under 2^31)", p.out_features, p.in_features, nvfp4::kGroup));
  }
  return {};
}

Status HipNvfp4Runner::decode(HipContext& base, const Nvfp4DecodeProblem& p) {
  auto status = check(p);
  if (!status.ok()) return status;
  if (p.row_begin == p.row_end) return {};
  const DispatchEntry& entry = nvfp4_decode_entry();
  auto kernel = base.kernel(entry.images(), entry.kernel);
  if (!kernel) return std::move(kernel).take_error();

  int row_begin = static_cast<int>(p.row_begin);
  int row_end = static_cast<int>(p.row_end);
  int in_features = static_cast<int>(p.in_features);
  int out_dtype = 1;  // BF16 default
  if (p.output_dtype == backend::DType::F32) out_dtype = 0;
  else if (p.output_dtype == backend::DType::F16) out_dtype = 2;

  float tensor_scale = p.tensor_scale;
  const auto* packed = static_cast<const std::uint8_t*>(p.packed);
  const auto* scales = static_cast<const std::uint8_t*>(p.scales);
  void* out = p.out;
  void* params[] = {static_cast<void*>(&packed), static_cast<void*>(&scales), static_cast<void*>(&tensor_scale),
                    static_cast<void*>(&out),    static_cast<void*>(&row_begin), static_cast<void*>(&row_end),
                    static_cast<void*>(&in_features), static_cast<void*>(&out_dtype)};
  const w4a8::LaunchPlan plan = entry.plan(p.row_end - p.row_begin);
  return base.launch(kernel.value(), plan.blocks_x, plan.blocks_y, plan.blocks_z, plan.threads, plan.shared_bytes, params);
}

}  // namespace zethus::hip
