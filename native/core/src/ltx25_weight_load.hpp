// How the LTX 2.5 components bring their weights to the device without holding a cancel up (Z-267, B3): in blocks of a few million elements, with an ask
// of the job's cancel between the blocks. A create path was whole tensors, read to float32, permuted, encoded into the activation type and copied to the card
// one after the other, and the biggest tensor of a family's decoder is 113 million elements (the video VAE's up_blocks.1.conv: 0.8 s of host work in one
// piece, which a cancel that lands in it waits out), so the stretch between two asks of a create was a whole tensor's. A block is `kWeightBlockElements`
// of a tensor's leading-axis rows (whole rows: a row is a convolution's output channel, and it is contiguous in the checkpoint and in the layout the
// operation reads), and what a block costs is the permute (0.4 ns an element once the writes run along the destination rather than across it), the encode
// (about 1 ns) and the copy, so a few milliseconds of host work between two asks.
//
// Everything here is data movement and rounding of single elements: a tensor loaded in blocks is the tensor loaded whole, bit for bit. A block is
// also cut across the machine's cores (ltx25_parallel.hpp: whole rows or whole runs of elements, each written by exactly one thread, so the bytes do not
// depend on how many there are): a create path's host work was one core's memory bandwidth, and it stood between two stages of a job with the card idle.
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
#include "ltx25_parallel.hpp"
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

// encode_into / decode_into over the machine's cores: the values are cut into consecutive runs, each converted by the code the single thread runs (one
// rounding of one element), so what comes out is what the serial form writes. A piece too small for a second thread (about 2 Mi values) is converted
// where it stands; float32 is a copy and is left to the one thread.
inline void encode_into_split(DType type, std::span<const float> values, std::span<std::byte> out) {
  const unsigned workers = type == DType::F32 ? 1u : worker_count(values.size());
  if (workers <= 1) {
    encode_into(type, values, out);
    return;
  }
  const std::size_t width = dtype_size(type);
  parallel_ranges(values.size(), workers, [&](std::size_t begin, std::size_t end) {
    encode_into(type, values.subspan(begin, end - begin), out.subspan(begin * width, (end - begin) * width));
  });
}

inline void decode_into_split(DType type, std::span<const std::byte> bytes, std::span<float> out) {
  const unsigned workers = type == DType::F32 ? 1u : worker_count(out.size());
  if (workers <= 1) {
    decode_into(type, bytes, out);
    return;
  }
  const std::size_t width = dtype_size(type);
  parallel_ranges(out.size(), workers, [&](std::size_t begin, std::size_t end) {
    decode_into(type, bytes.subspan(begin * width, (end - begin) * width), out.subspan(begin, end - begin));
  });
}

inline std::vector<float> decode_split(DType type, std::span<const std::byte> bytes) {
  std::vector<float> out(bytes.size() / dtype_size(type));
  decode_into_split(type, bytes, out);
  return out;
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
    // The rows of a block are independent: each is written, whole, by one thread.
    parallel_ranges(static_cast<std::size_t>(last - first), worker_count((last - first) * row_elements), [&](std::size_t begin, std::size_t end) {
      for (std::uint64_t r = first + begin; r < first + end; ++r) {
        const float* from = src.data() + r * row_elements;
        float* to = dst.data() + r * row_elements;
        for (std::uint64_t j = 0; j < b; ++j) {
          for (std::uint64_t i = 0; i < a; ++i) to[j * a + i] = from[i * b + j];
        }
      }
    });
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
    encode_into_split(act, values.subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(count)), bytes);
    if (Status s = ctx.upload(buffer.value(), at * element_bytes, bytes); !s.ok()) return std::move(s).take_error();
  }
  return buffer;
}

// One element of a float tensor stored as `T` (float32, bfloat16 or float16), as float32.
template <DType T>
inline float load_stored_element(const std::byte* base, std::size_t index) {
  if constexpr (T == DType::F32) {
    float v;
    std::memcpy(&v, base + index * sizeof(float), sizeof v);
    return v;
  } else {
    std::uint16_t h;
    std::memcpy(&h, base + index * sizeof(std::uint16_t), sizeof h);
    if constexpr (T == DType::BF16) return bf16_to_f32(h);
    else return f16_to_f32(h);
  }
}

// The output channels [first, last) of a weight stored [out, in, taps] as [out, taps, in] in float32, the row `first` written at dst[0]: the permute of
// swap_last_two_axes with the read of the stored type in front of it, made from the bytes as they lie in a mapped file (no float32 copy of the tensor
// between them). The loops run along the destination, for the reason given at swap_last_two_axes.
template <DType T>
inline void permute_stored_rows(const std::byte* src, std::size_t first, std::size_t last, std::size_t in, std::size_t taps, float* dst) {
  for (std::size_t co = first; co < last; ++co) {
    const std::size_t from = co * in * taps;
    float* to = dst + (co - first) * taps * in;
    for (std::size_t k = 0; k < taps; ++k) {
      for (std::size_t ci = 0; ci < in; ++ci) to[k * in + ci] = load_stored_element<T>(src, from + ci * taps + k);
    }
  }
}

inline void permute_stored_rows(DType stored, const std::byte* src, std::size_t first, std::size_t last, std::size_t in, std::size_t taps, float* dst) {
  switch (stored) {
    case DType::F32: permute_stored_rows<DType::F32>(src, first, last, in, taps, dst); break;
    case DType::BF16: permute_stored_rows<DType::BF16>(src, first, last, in, taps, dst); break;
    default: permute_stored_rows<DType::F16>(src, first, last, in, taps, dst); break;  // F16; the callers refuse every other type
  }
}

// The two buffers of upload_permuted_conv: a block's float32 values and the block rounded to the activation type. A loader that uploads many convolutions keeps
// one and the buffers are made once, at the size of the biggest block (they only grow); without one, a call makes a pair of its own.
struct ConvScratch {
  std::vector<float> floats;
  std::vector<std::byte> staging;
};

// A convolution weight stored [out, in, taps] as `stored` (the bytes of a mapped file) on the device as [out, taps, in] in the activation type, a block of
// output channels at a time: the block is permuted out of the stored bytes (across the cores), rounded to `act` (across the cores) and copied into its place
// in the buffer, through two buffers of one block's size. What a tensor-sized read to float32, a tensor-sized permute and an encode of the tensor were, one
// after the other, each into memory that was new to the process (a tensor of 28 million elements: 113 MB of float32, twice, zero-filled, faulted in, and given
// back), is a few milliseconds of work on memory that stays in the cache. The device bytes are the ones those steps made: every element is read, moved and
// rounded once, whatever the block.
//
// `cancel` is asked before each block after the first, as `site`; a yes frees the buffer. The buffer is `least_bytes` at least.
inline Result<host::Buffer> upload_permuted_conv(host::Context& ctx, DType act, DType stored, std::span<const std::byte> bytes, std::uint64_t out,
                                                 std::uint64_t in, std::uint64_t taps, const std::function<bool()>* cancel, const char* site,
                                                 std::uint64_t least_bytes = 1, std::uint64_t block_elements = weight_block_elements(),
                                                 ConvScratch* scratch = nullptr) {
  const std::uint64_t row_elements = in * taps;
  const std::uint64_t total = out * row_elements;
  if (bytes.size() != total * dtype_size(stored)) {
    return make_error(Errc::InvalidArgument, "a convolution weight was given bytes that do not match its shape");
  }
  const std::uint64_t act_bytes = dtype_size(act);
  Result<host::Buffer> buffer = ctx.allocate(std::max<std::uint64_t>(total * act_bytes, least_bytes));
  if (!buffer) return std::move(buffer).take_error();
  const std::uint64_t step = rows_per_block(row_elements, block_elements);
  const std::uint64_t most = std::min(out, step) * row_elements;
  ConvScratch own;
  ConvScratch& use = scratch != nullptr ? *scratch : own;
  if (use.floats.size() < most) use.floats.resize(static_cast<std::size_t>(most));
  if (use.staging.size() < most * act_bytes) use.staging.resize(static_cast<std::size_t>(most * act_bytes));
  std::vector<float>& floats = use.floats;
  std::vector<std::byte>& staging = use.staging;
  for (std::uint64_t first = 0; first < out; first += step) {
    if (first != 0) {
      if (Status s = ask_weights(cancel, site); !s.ok()) return std::move(s).take_error();
    }
    const std::uint64_t last = std::min(out, first + step);
    const std::uint64_t count = (last - first) * row_elements;
    parallel_ranges(static_cast<std::size_t>(last - first), worker_count(count), [&](std::size_t begin, std::size_t end) {
      permute_stored_rows(stored, bytes.data(), static_cast<std::size_t>(first) + begin, static_cast<std::size_t>(first) + end,
                          static_cast<std::size_t>(in), static_cast<std::size_t>(taps), floats.data() + begin * row_elements);
    });
    const std::span<std::byte> encoded(staging.data(), static_cast<std::size_t>(count * act_bytes));
    encode_into_split(act, std::span<const float>(floats.data(), static_cast<std::size_t>(count)), encoded);
    if (Status s = ctx.upload(buffer.value(), first * row_elements * act_bytes, encoded); !s.ok()) return std::move(s).take_error();
  }
  return buffer;
}

}  // namespace zethus::ltx25::detail
