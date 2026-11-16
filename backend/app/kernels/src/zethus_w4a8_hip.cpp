// The W4A8 decode's dispatch entry and its runner: the code object to load, the symbol to look up, the grid to
// launch, and the shape checks that happen before any of that.
//
// The launch is one per decode call and asynchronous on the context's stream, as every other runner in this plugin
// does; a failure of the work itself is reported by the next synchronize or download. The row range is the caller's
// split, and rows are independent, so any split gives the same bytes.
#include <cstdint>
#include <limits>

#include "zethus/backend/adapter.hpp"
#include "zethus/hip/dispatch.hpp"
#include "zethus/hip/hip_context.hpp"
#include "zethus/hip/runners.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus_w4a8_args.h"

namespace zethus::hip {
namespace {

// One block per output row; a null range is refused before this is asked.
w4a8::LaunchPlan w4a8_plan(std::uint32_t rows) { return w4a8::decode_plan(rows); }

// The shape the kernel takes: at least one row and one group of columns, the columns a multiple of the 16 that share a
// scale, and both extents inside the kernels' 32-bit launch and index fields.
bool w4a8_supported(std::uint32_t out_features, std::uint32_t in_features) noexcept {
  constexpr std::uint32_t kIntMax = static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
  return out_features != 0 && out_features <= kIntMax && in_features != 0 && in_features <= kIntMax &&
         (in_features % w4a8::kGroup) == 0;
}

}  // namespace

const DispatchEntry& w4a8_decode_entry() {
  static const DispatchEntry entry{
      "DEQUANT_W4A8",
      w4a8::kDecodeKernel,
      &w4a8_device_images,
      &w4a8_plan,
      &w4a8_supported,
  };
  return entry;
}

std::span<const DispatchEntry> hip_dispatch_table() {
  static const DispatchEntry entries[] = {w4a8_decode_entry(), nvfp4_decode_entry()};
  return entries;
}


Status HipW4A8Runner::check(const W4A8DecodeProblem& p) {
  if (p.packed == nullptr || p.scales == nullptr || p.codebook == nullptr || p.out == nullptr) {
    return make_error(Errc::InvalidArgument, "W4A8 decode: a pointer is null");
  }
  if (p.row_begin > p.row_end || p.row_end > p.out_features) {
    return make_error(Errc::InvalidArgument, strf("W4A8 decode: rows %u..%u are outside a layer of %u rows", p.row_begin,
                                                  p.row_end, p.out_features));
  }
  if (!w4a8_supported(p.out_features, p.in_features)) {
    return make_error(Errc::Unsupported,
                      strf("W4A8 decode: a %u x %u layer is not a shape the kernel takes (columns must be a multiple of %u, "
                           "both extents under 2^31)", p.out_features, p.in_features, w4a8::kGroup));
  }
  return {};
}

Status HipW4A8Runner::decode(HipContext& base, const W4A8DecodeProblem& p) {
  auto status = check(p);
  if (!status.ok()) return status;
  if (p.row_begin == p.row_end) return {};  // nothing to decode; no launch, no error
  const DispatchEntry& entry = w4a8_decode_entry();
  auto kernel = base.kernel(entry.images(), entry.kernel);
  if (!kernel) return std::move(kernel).take_error();
  // the kernel takes its scalars by value; the launch API wants the address of each, and a const value is fine
  int row_begin = static_cast<int>(p.row_begin);
  int row_end = static_cast<int>(p.row_end);
  int in_features = static_cast<int>(p.in_features);
  const auto* packed = static_cast<const std::uint8_t*>(p.packed);
  const auto* scales = static_cast<const std::uint8_t*>(p.scales);
  const auto* codebook = static_cast<const float*>(p.codebook);
  auto* out = static_cast<std::int8_t*>(p.out);
  void* params[] = {static_cast<void*>(&packed), static_cast<void*>(&scales), static_cast<void*>(&codebook),
                    static_cast<void*>(&out),      static_cast<void*>(&row_begin), static_cast<void*>(&row_end),
                    static_cast<void*>(&in_features)};
  const w4a8::LaunchPlan plan = entry.plan(p.row_end - p.row_begin);
  return base.launch(kernel.value(), plan.blocks_x, plan.blocks_y, plan.blocks_z, plan.threads, plan.shared_bytes, params);
}

}  // namespace zethus::hip