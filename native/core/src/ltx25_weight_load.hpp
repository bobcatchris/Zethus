// How the LTX 2.5 components bring their weights to the device without holding a cancel up (Z-267, B3): in blocks of a few million elements, with an ask
// of the job's cancel between the blocks. A create path was whole tensors, read to float32, permuted, encoded into the activation type and copied to the card
// one after the other, and the biggest tensor of a family's decoder is 113 million elements (the video VAE's up_blocks.1.conv: 0.8 s of host work in one
// piece, which a cancel that lands in it waits out), so the stretch between two asks of a create was a whole tensor's. A block is `kWeightBlockElements`
// of a tensor's leading-axis rows (whole rows: a row is a convolution's output channel, and it is contiguous in the checkpoint and in the layout the
// operation reads), and what a block costs is the permute (0.4 ns an element once the writes run along the destination rather than across it), the encode
// (about 1 ns) and the copy, so a few milliseconds of host work between two asks.
//
// Everything here is data movement and rounding of single elements: a tensor loaded in blocks is the tensor loaded whole, bit for bit.
//
// Internal to zethus_ltx25; it is not installed and not part of the library's interface.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "ltx25_device.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25::detail {

// Elements in a block of a tensor's rows: 16 MiB of float32, a few milliseconds of host work at each of the three steps.
inline constexpr std::uint64_t kWeightBlockElements = std::uint64_t{1} << 22;

// The block in force: kWeightBlockElements, or the positive whole number in ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS (a diagnostic, read at each call: the tests make
// blocks of a few elements so that a tensor of a few hundred crosses every boundary a real one does, and a run on the card can try another size without a
// build). Anything else in it (empty, zero, a sign, trailing text) is ignored.
inline std::uint64_t weight_block_elements() {
  const char* text = std::getenv("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS");
  if (text == nullptr || *text == '\0') return kWeightBlockElements;
  std::uint64_t value = 0;
  const char* const end = text + std::strlen(text);
  const std::from_chars_result parsed = std::from_chars(text, end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end || value == 0) return kWeightBlockElements;
  return value;
}

// The ask a loader makes: `cancel` (null: nothing to ask) as `site` (host::ask_cancel names the place for the poll gauge). A yes is Errc::Cancelled, which
// the pipeline reports as the job's own cancel; the message names the place.
inline Status ask_weights(const std::function<bool()>* cancel, const char* site) {
  if (host::ask_cancel(cancel, site)) return make_error(Errc::Cancelled, std::string("the job was cancelled ") + site);
  return {};
}

// Z-351b: the cancel a layer's decode asks between its slices. A create asks before each layer it reads (the Z-351 asks), and the layer's own read and decode used to be
// one stretch: the B2c gauge's 1,969.3 ms between two asks is the video head's TimeModulation layer ([9 * dim, dim], about 604 MB as float32), a cold decode of the
// mapped file. The weight source's virtuals take no cancel, so the create names one for the thread, for the span of its layer loop, and the decoders (ltx25_weights.cpp)
// read it here. Nothing in scope (the block streaming of a run, a test) means no ask, and the decode is the one call it always was.
struct DecodeCancel {
  const std::function<bool()>* cancel{nullptr};
  const char* site{""};
};
inline thread_local DecodeCancel current_decode_cancel{};

class ScopedDecodeCancel {
 public:
  ScopedDecodeCancel(const std::function<bool()>* cancel, const char* site) : previous_(current_decode_cancel) { current_decode_cancel = DecodeCancel{cancel, site}; }
  ~ScopedDecodeCancel() { current_decode_cancel = previous_; }
  ScopedDecodeCancel(const ScopedDecodeCancel&) = delete;
  ScopedDecodeCancel& operator=(const ScopedDecodeCancel&) = delete;

 private:
  DecodeCancel previous_;
};

// The ask a decoder makes between two slices: the cancel in scope as the site in scope, or no ask.
inline Status ask_decode() {
  const DecodeCancel& scope = current_decode_cancel;
  if (scope.cancel == nullptr) return {};
  return ask_weights(scope.cancel, scope.site);
}

// `error` with `context` before its message, unless it is a cancel: the job was cancelled, and which tensor it was loading is not what it says.
inline Error with_context(Error error, const std::string& context) {
  if (error.code != Errc::Cancelled) error.message = context + error.message;
  return error;
}

// The rows of `row_elements` that make a block of about `block_elements` (at least one row: a row is never cut).
inline std::uint64_t rows_per_block(std::uint64_t row_elements, std::uint64_t block_elements = kWeightBlockElements) noexcept {
  return std::max<std::uint64_t>(1, block_elements / std::max<std::uint64_t>(row_elements, 1));
}

// dst[r][j][i] = src[r][i][j] for every row r < `rows`, i < `a`, j < `b`: the last two axes of every row swapped. A convolution weight stored
// [out, in, taps...] becomes the [out, taps..., in] the operations read (rows = out, a = in, b = taps); a transposed convolution's [in, out, k]
// becomes [in, k, out] (rows = in, a = out, b = k). The loops run along the destination (the destination is written in order, the source is read across
// a row that fits the cache: the other way round, a row of 1024 channels and 27 taps puts the 27 stores of a step 4 KiB apart, onto one set of the cache,
// and costs ten times as much). `cancel` is asked before each block of rows after the first, as `site`; a yes leaves `dst` part written.
inline Status swap_last_two_axes(std::span<const float> src, std::uint64_t rows, std::uint64_t a, std::uint64_t b, std::span<float> dst,
                                 const std::function<bool()>* cancel, const char* site, std::uint64_t block_elements = weight_block_elements()) {
  const std::uint64_t row_elements = a * b;
  if (src.size() != rows * row_elements || dst.size() != src.size()) {
    return make_error(Errc::InvalidArgument, "a weight permute was given buffers that do not match its shape");
  }
  const std::uint64_t step = rows_per_block(row_elements, block_elements);
  for (std::uint64_t first = 0; first < rows; first += step) {
    if (first != 0) {
      if (Status s = ask_weights(cancel, site); !s.ok()) return s;
    }
    const std::uint64_t last = std::min(rows, first + step);
    for (std::uint64_t r = first; r < last; ++r) {
      const float* from = src.data() + r * row_elements;
      float* to = dst.data() + r * row_elements;
      for (std::uint64_t j = 0; j < b; ++j) {
        for (std::uint64_t i = 0; i < a; ++i) to[j * a + i] = from[i * b + j];
      }
    }
  }
  return {};
}

// `values` in the activation type, in a new device buffer of at least `least_bytes`, copied block by block through one staging block (the copy returns
// when it is done, so the staging block is free again at once). `cancel` is asked before each block after the first, as `site`; a yes frees the buffer.
inline Result<host::Buffer> upload_in_blocks(host::Context& ctx, DType act, std::span<const float> values, std::uint64_t least_bytes,
                                             const std::function<bool()>* cancel, const char* site,
                                             std::uint64_t block_elements = weight_block_elements()) {
  const std::uint64_t element_bytes = dtype_size(act);
  const std::uint64_t block = std::max<std::uint64_t>(block_elements, 1);
  Result<host::Buffer> buffer = ctx.allocate(std::max<std::uint64_t>(values.size() * element_bytes, least_bytes));
  if (!buffer) return std::move(buffer).take_error();
  std::vector<std::byte> staging(static_cast<std::size_t>(std::min<std::uint64_t>(values.size(), block) * element_bytes));
  for (std::uint64_t at = 0; at < values.size(); at += block) {
    if (at != 0) {
      if (Status s = ask_weights(cancel, site); !s.ok()) return std::move(s).take_error();
    }
    const std::uint64_t count = std::min<std::uint64_t>(block, values.size() - at);
    const std::span<std::byte> bytes(staging.data(), static_cast<std::size_t>(count * element_bytes));
    encode_into(act, values.subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(count)), bytes);
    if (Status s = ctx.upload(buffer.value(), at * element_bytes, bytes); !s.ok()) return std::move(s).take_error();
  }
  return buffer;
}

}  // namespace zethus::ltx25::detail
