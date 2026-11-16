// The W4A8 decode's dispatch: the one table that says which code object, which kernel symbol and which launch plan a
// W4A8 decode uses, so a runner reaches zethus_w4a8_decode_rows by name and nothing builds a kernel name out of a
// string in two places that can drift apart.
//
// This is deliberately NOT a new entry in the ABI's ZETHUS_OP_* kinds. The ABI is append-only and a new kind is a
// versioned contract with callers outside this tree (native/abi/check/abi_c_check.c pins every number, the plugin's C ABI
// freezes at a stated version): adding one is a decision for whoever owns the ABI, not a side effect of wiring a kernel.
// What this header does is smaller and complete in itself - it names the kernel, its code object and its plan in ONE
// place, so the runner below and the probe that pins the table read the same three facts.
//
// The three facts a dispatch entry carries, and why each is written here rather than derived at the call site:
//   images   - the code object the kernel was compiled into. W4A8 has its own (zethus_w4a8_<arch>.co), because the
//              decode's rounding is integer arithmetic and it shares no flag with the ops or attention objects.
//   kernel   - the extern "C" symbol, from zethus_w4a8_args.h's kDecodeKernel: one definition, two readers.
//   plan     - the grid, from zethus_w4a8_args.h's decode_plan: one block per output row.
#pragma once

#include <cstdint>
#include <span>

#include "zethus/backend/adapter.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/hip/hip_context.hpp"
#include "zethus/hip/runners.hpp"
#include "zethus_w4a8_args.h"

namespace zethus::hip {

// One dispatch entry, for one operation a runner can reach.
struct DispatchEntry {
  const char* operation;                       // the name this entry answers to, for an error and for the probe
  const char* kernel;                          // the extern "C" symbol in its code object
  std::span<const DeviceImage> (*images)();    // the code object(s) it was compiled into
  w4a8::LaunchPlan (*plan)(std::uint32_t rows);      // the grid for a call decoding `rows` output rows
  bool (*supported)(std::uint32_t out_features, std::uint32_t in_features);  // the shape the kernel can take
};

// The W4A8 decode's entry. Declared here, defined in zethus_w4a8_hip.cpp (the source that also carries the launch), so
// there is exactly one place that names the kernel and the plan together.
const DispatchEntry& w4a8_decode_entry();

// Every entry this plugin's runner dispatches through, in the order it tests them. Today that is one entry; the span is
// the shape a runner iterates and the probe walks, so adding a second operation is a line here and nothing else.
std::span<const DispatchEntry> hip_dispatch_table();

// What a W4A8 decode call needs, checked against the entry before anything launches: a non-null pointer for each
// operand, the row range inside the layer, and a shape the kernel can take. `packed` and `scales` are the layer's
// weights and its E4M3 group scales, `codebook` its 16-entry table, `out` the int8 rows.
struct W4A8DecodeProblem {
  const void* packed{nullptr};
  const void* scales{nullptr};
  const void* codebook{nullptr};
  void* out{nullptr};
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  std::uint32_t row_begin{0};
  std::uint32_t row_end{0};
};

// The runner that reaches the entry: one launch of zethus_w4a8_decode_rows, asynchronously on the context's stream, so
// a failure of the work itself is reported by the next synchronize or download (the plugin's rule for its other
// kernels). It is a plain class, not an OpRunner, because W4A8 has no ABI kind: the caller that adopts it calls decode.
class HipW4A8Runner final {
 public:
  // The validation the launch relies on, named separately so a test can call it without a device.
  static Status check(const W4A8DecodeProblem& problem);

  Status decode(HipContext& ctx, const W4A8DecodeProblem& problem);
};

// The NVFP4 decode's entry.
const DispatchEntry& nvfp4_decode_entry();

struct Nvfp4DecodeProblem {
  const void* packed{nullptr};
  const void* scales{nullptr};
  float tensor_scale{1.0F};
  void* out{nullptr};
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  std::uint32_t row_begin{0};
  std::uint32_t row_end{0};
  DType output_dtype{DType::BF16};
};

class HipNvfp4Runner final {
 public:
  static Status check(const Nvfp4DecodeProblem& problem);

  Status decode(HipContext& ctx, const Nvfp4DecodeProblem& problem);
};

}  // namespace zethus::hip