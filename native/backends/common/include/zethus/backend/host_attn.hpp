// The bf16 round-to-nearest-even host reference of the two attention kernels: the arithmetic the device is held to,
// written so that it can be read, run and compared on a machine with no GPU.
//
// What the reference model is
//   * Storage is the kernels': Q, K, V and O are bf16, the selection is int32. Every sum is taken over the values
//     themselves, in double precision, and rounded once to float32 where the device rounds once (a score, a row
//     sum, an accumulator update). Products of two bf16 values are exact in double, so no product is rounded.
//   * The online softmax is the kernels' operation order: the maximum over the keys of one block, alpha = 2^(m_old -
//     m_new) with a separately rounded subtraction, P = 2^(s - m_new) rounded to bf16 once (the operand of the
//     P V product), the row sum taken from the float32 P before that rounding, the accumulator rescaled by alpha
//     before the block's products are added, the output divided by the row sum (IEEE division) and rounded to bf16.
//   * One block is 32 keys, the block the kernels' selection lists are made of.
//
// What it deliberately is not
//   The hardware does not accumulate in this order. On arbitrary data this reference and the device agree to
//   bf16 resolution but not necessarily to the bit; the kernels' bit identity is judged against the Triton kernel
//   they were proven against (native/tools/h3_veda_golden.py --capture). On the golden's exact cases every value
//   in the whole computation is exactly representable in the type it is stored in, so there the comparison is
//   exact, bit for bit, whatever the accumulation order of the device is.
#pragma once

#include <cstdint>
#include <vector>

#include "zethus/backend/attn.hpp"

namespace zethus::backend {

// What one call needs to have allocated, in elements. Checked by the entry points so a short buffer is reported
// rather than read past.
struct AttnExtents {
  std::uint64_t q{0};
  std::uint64_t k{0};
  std::uint64_t v{0};
  std::uint64_t out{0};
  std::uint64_t index{0};
  std::uint64_t count{0};
  std::uint64_t valid{0};
};

// The extents a geometry implies (the q/k/v/out tensors all hold slots x heads x 128 bf16 elements laid out with
// slot_stride, the selection table heads x tiles x tiles int32).
AttnExtents attn_extents(const AttnGeometry& g);

// Reads every buffer the tensors name and writes O. `out` is bf16 host memory of out_extent elements.
Status host_veda_sparse_attn(const AttnGeometry& g, const AttnTensors& t, const AttnExtents& e);
Status host_flash_attn(const AttnGeometry& g, const AttnTensors& t, const AttnExtents& e);

// The same two operations, judged against the golden file's own reference: the exact cases must agree bit for bit
// and the random ones to bf16 resolution. Used by the tests; no device involved.
struct AttnComparison {
  std::uint64_t elements{0};
  std::uint64_t differing_bits{0};
  double rel_l2{0.0};
  double max_abs{0.0};
  double peak{0.0};  // the reference's largest |value|
};
// `keep`, when not null, is one byte per element; elements with 0 are not read (the padding rows of a tile).
AttnComparison compare_bf16(const std::uint16_t* got, const std::uint16_t* want, const std::uint8_t* keep, std::size_t count);

// The rows a comparison reads: the real rows of every tile (the padding rows of a tile are never an output). The
// mask is attn_extents(g).out bytes long, for the dense layout of one (slots, heads, 128) tensor.
std::vector<std::uint8_t> attn_output_rows(const AttnGeometry& g, const std::int32_t* valid);

}  // namespace zethus::backend
