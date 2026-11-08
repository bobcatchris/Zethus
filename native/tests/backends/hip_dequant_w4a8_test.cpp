// HIP port of cuda_dequant_w4a8_test.cpp: the same cases, held to the same definitions, against the HIP plugin. The test drives the plugin
// through the C ABI only, so what changed from the CUDA file is the plugin it loads and the names; nothing was loosened. A failure here is
// the HIP kernel or its launch (gfx1201), not the case.
//
// DEQUANT_W4A8 (ABI 1.20) on the card, held to the host reference bit for bit, and timed at the shapes a Ref2VA block streams.
//
// The operation decodes the 4-bit indices, the E4M3 group scales and the 16-entry codebook of a W4A8 weight into the int8 rows the int8 GEMM reads,
// on the device, so the weight crosses PCIe as about 0.56 bytes per value instead of 1 (int8) or 2 (bf16) and the host does no decode. The host
// reference (formats/w4a8's decode_rows, run through the host op) is the definition the ABI holds every backend to, so the card must return its
// bytes exactly: float32(codebook[index] * scale), round to nearest even, clamp to [-127, 127], NaN to 0, no fused multiply-add.
//
// What is run: deterministic pseudo-random indices, scales and codebooks at ragged and layer-sized shapes; the layers cut from a real file (the
// golden cases) against the Python reference's own bytes; tensors at odd offsets with guard bytes around the result (the kernel stores 16 bytes at
// a time only when the result is aligned for it); a call over a few rows; the types the card does not write, refused as Unsupported at op_check;
// and the cost of decoding the layers of one Ref2VA block, printed as bytes moved per second.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/core/backend_host.hpp"
#include "zethus/formats/base64.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/w4a8.hpp"
#include "zt_test.hpp"

using namespace zethus;
using zethus::host::BufferRef;

namespace {

namespace fs = std::filesystem;

fs::path plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return fs::path(env);
  return fs::path(ZETHUS_BIN_DIR);
}

host::Plugin load_plugin(const char* name) {
  Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(plugin_dir(), name));
  if (!plugin) {
    if (plugin.error().code == Errc::Version) {
      ZT_SKIP(std::string("the ") + name + " plugin in " + plugin_dir().string() + " was built for another ABI revision (" + plugin.error().message + ")");
    }
    zt::fatal(__FILE__, __LINE__, std::string("loading the ") + name + " plugin failed: " + zt::error_text(plugin));
  }
  return std::move(plugin).value();
}

struct Device {
  host::Plugin plugin;
  host::Context ctx;
  Device() : plugin(load_plugin("hip")), ctx(make_context(plugin)) {}
  static host::Context make_context(const host::Plugin& plugin) {
    Result<host::Context> created = plugin.create_context(0);
    ZT_REQUIRE_OK(created);
    return std::move(created).value();
  }
};

Device& device() {
  static Device d;
  return d;
}

host::Buffer empty_buffer(std::uint64_t bytes) {
  Result<host::Buffer> b = device().ctx.allocate(std::max<std::uint64_t>(bytes, 16));
  ZT_REQUIRE_OK(b);
  return std::move(b).value();
}

void upload_bytes(const host::Buffer& buffer, std::uint64_t offset, std::span<const std::byte> bytes) {
  ZT_REQUIRE_OK(device().ctx.upload(buffer, offset, bytes));
}

std::vector<std::byte> download_bytes(const host::Buffer& buffer, std::uint64_t offset, std::size_t count) {
  std::vector<std::byte> out(count);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  ZT_REQUIRE_OK(device().ctx.download(buffer, offset, std::span<std::byte>(out)));
  return out;
}

zethus_op_desc w4a8_desc(std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_DEQUANT_W4A8;
  d.dtype = ZETHUS_DTYPE_I8;
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.rows = rows;
  d.cols = cols;
  return d;
}

struct XorShift {
  std::uint64_t s;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<std::uint32_t>(s >> 16);
  }
};

struct Layer {
  std::int64_t rows{0}, cols{0};
  std::vector<std::uint8_t> packed, scales;
  std::vector<float> codebook;
};

// Deterministic indices and scales (any E4M3 byte but the format's NaN: the bits of a NaN result are the backend's, and for this operation a NaN is
// the integer 0 either way) and a codebook that reaches past the int8 range under the large scales.
Layer make_layer(std::int64_t rows, std::int64_t cols, std::uint32_t seed) {
  Layer layer;
  layer.rows = rows;
  layer.cols = cols;
  XorShift rng{seed * 2654435761ull + 88172645463325252ull};
  layer.packed.resize(static_cast<std::size_t>(rows * (cols / 2)));
  for (std::uint8_t& b : layer.packed) b = static_cast<std::uint8_t>(rng.next());
  layer.scales.resize(static_cast<std::size_t>(rows * (cols / 16)));
  for (std::uint8_t& b : layer.scales) b = static_cast<std::uint8_t>(rng.next());  // the NaN byte is in the mix on purpose
  layer.codebook.resize(w4a8::kCodebookSize);
  for (std::size_t i = 0; i < layer.codebook.size(); ++i) layer.codebook[i] = (static_cast<float>(rng.next() % 4001) - 2000.0f) / 700.0f;
  return layer;
}

// The host reference's bytes for the same layer.
std::vector<std::int8_t> host_result(const Layer& layer) {
  w4a8::Layer view;
  view.out_features = static_cast<std::uint32_t>(layer.rows);
  view.in_features = static_cast<std::uint32_t>(layer.cols);
  view.packed = layer.packed;
  view.scales = layer.scales;
  view.codebook = layer.codebook;
  std::vector<std::int8_t> out(static_cast<std::size_t>(layer.rows * layer.cols));
  ZT_REQUIRE_OK(w4a8::decode_rows(view, 0, view.out_features, out.data()));
  return out;
}

std::vector<std::int8_t> run_card(const Layer& layer, std::uint64_t at_packed = 0, std::uint64_t at_scales = 0, std::uint64_t at_book = 0,
                                  std::uint64_t at_out = 0) {
  constexpr std::uint64_t kGuard = 64;
  const std::uint64_t out_bytes = static_cast<std::uint64_t>(layer.rows * layer.cols);
  host::Buffer codes = empty_buffer(layer.packed.size() + at_packed + 2 * kGuard);
  host::Buffer blocks = empty_buffer(layer.scales.size() + at_scales + 2 * kGuard);
  host::Buffer book = empty_buffer(layer.codebook.size() * 4 + at_book + 2 * kGuard);
  host::Buffer dst = empty_buffer(out_bytes + at_out + 2 * kGuard);
  upload_bytes(codes, 0, std::vector<std::byte>(layer.packed.size() + at_packed + 2 * kGuard, std::byte{0xC3}));
  upload_bytes(blocks, 0, std::vector<std::byte>(layer.scales.size() + at_scales + 2 * kGuard, std::byte{0xC3}));
  upload_bytes(dst, 0, std::vector<std::byte>(out_bytes + at_out + 2 * kGuard, std::byte{0xC3}));
  upload_bytes(codes, kGuard + at_packed, std::as_bytes(std::span<const std::uint8_t>(layer.packed)));
  upload_bytes(blocks, kGuard + at_scales, std::as_bytes(std::span<const std::uint8_t>(layer.scales)));
  upload_bytes(book, kGuard + at_book, std::as_bytes(std::span<const float>(layer.codebook)));
  const BufferRef operands[] = {{&codes, kGuard + at_packed}, {&blocks, kGuard + at_scales}, {&book, kGuard + at_book}, {&dst, kGuard + at_out}};
  ZT_REQUIRE_OK(device().ctx.op(w4a8_desc(layer.rows, layer.cols), operands));
  const std::vector<std::byte> all = download_bytes(dst, 0, static_cast<std::size_t>(out_bytes + at_out + 2 * kGuard));
  std::size_t touched = 0;
  for (std::uint64_t i = 0; i < kGuard + at_out; ++i) touched += all[static_cast<std::size_t>(i)] != std::byte{0xC3} ? 1u : 0u;
  for (std::uint64_t i = 0; i < kGuard; ++i) touched += all[static_cast<std::size_t>(kGuard + at_out + out_bytes + i)] != std::byte{0xC3} ? 1u : 0u;
  ZT_CHECK_EQ(touched, 0u);
  std::vector<std::int8_t> out(static_cast<std::size_t>(out_bytes));
  std::memcpy(out.data(), all.data() + kGuard + at_out, out.size());
  return out;
}

// Compares the card with the host for one layer; names the first differing value.
void check_layer(const char* what, const Layer& layer, std::uint64_t at_packed = 0, std::uint64_t at_scales = 0, std::uint64_t at_book = 0,
                 std::uint64_t at_out = 0) {
  const std::vector<std::int8_t> got = run_card(layer, at_packed, at_scales, at_book, at_out);
  const std::vector<std::int8_t> want = host_result(layer);
  std::size_t first = 0;
  while (first < want.size() && got[first] == want[first]) ++first;
  if (first < want.size()) {
    std::printf("    [hip_dequant_w4a8] %s rows=%lld cols=%lld: first differing value at %zu of %zu (card %d, host %d)\n", what,
                static_cast<long long>(layer.rows), static_cast<long long>(layer.cols), first, want.size(), static_cast<int>(got[first]),
                static_cast<int>(want[first]));
  }
  ZT_CHECK_EQ(first, want.size());
}

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

ZT_TEST(hip_dequant_w4a8, the_card_matches_the_host_reference_to_the_bit) {
  const struct {
    std::int64_t rows, cols;
  } shapes[] = {{1, 16}, {5, 64}, {128, 64}, {129, 80}, {200, 192}, {256, 128}, {3, 1024}, {640, 5376}, {17, 14336}};
  std::uint32_t seed = 9000;
  for (const auto shape : shapes) check_layer("pseudo-random", make_layer(shape.rows, shape.cols, ++seed));
}

ZT_TEST(hip_dequant_w4a8, layers_cut_from_a_real_file_decode_like_the_python_reference) {
  const fs::path path = fs::path(ZETHUS_REPO_ROOT_DIR) / "native/tests/data/w4a8_golden.json";
  const std::string text = read_text(path);
  ZT_REQUIRE(!text.empty());
  Result<json::Value> doc = json::parse(text);
  ZT_REQUIRE_OK(doc);
  const json::Value* cases = doc->find("cases");
  ZT_REQUIRE(cases != nullptr && cases->is_array());
  std::size_t checked = 0;
  for (const json::Value& c : cases->as_array()) {
    Layer layer;
    layer.rows = static_cast<std::int64_t>(c.find("rows")->as_number().u64);
    layer.cols = static_cast<std::int64_t>(c.find("cols")->as_number().u64);
    Result<std::vector<std::uint8_t>> codebook = base64_decode(c.find("codebook_b64")->as_string());
    Result<std::vector<std::uint8_t>> packed = base64_decode(c.find("packed_b64")->as_string());
    Result<std::vector<std::uint8_t>> scales = base64_decode(c.find("scales_b64")->as_string());
    Result<std::vector<std::uint8_t>> want = base64_decode(c.find("int8_b64")->as_string());
    ZT_REQUIRE_OK(codebook);
    ZT_REQUIRE_OK(packed);
    ZT_REQUIRE_OK(scales);
    ZT_REQUIRE_OK(want);
    ZT_REQUIRE_EQ(codebook->size(), w4a8::kCodebookSize * 4u);
    layer.codebook.resize(w4a8::kCodebookSize);
    std::memcpy(layer.codebook.data(), codebook->data(), codebook->size());
    layer.packed = std::move(packed).value();
    layer.scales = std::move(scales).value();
    // The card against the Python reference's own int8 bytes: the strongest statement the golden file allows.
    const std::vector<std::int8_t> got = run_card(layer);
    ZT_REQUIRE_EQ(got.size(), want->size());
    ZT_CHECK(std::memcmp(got.data(), want->data(), got.size()) == 0);
    ++checked;
  }
  ZT_CHECK(checked >= 5u);
}

ZT_TEST(hip_dequant_w4a8, the_ties_the_bounds_and_the_nan_are_the_hosts) {
  // Half-integer codebook entries over scale bytes that make every product a tie or exact, then one that pushes the products past the bound, then
  // the NaN scale byte (S.1111.111, the integer 0).
  Layer layer;
  layer.rows = 5;
  layer.cols = 64;
  layer.codebook.resize(w4a8::kCodebookSize);
  for (int i = 0; i < 16; ++i) layer.codebook[static_cast<std::size_t>(i)] = (static_cast<float>(i) - 8.0f) * 0.5f;
  layer.packed.resize(static_cast<std::size_t>(layer.rows * layer.cols / 2));
  XorShift rng{777};
  for (std::uint8_t& b : layer.packed) b = static_cast<std::uint8_t>(rng.next());
  const std::uint8_t row_scale[5] = {0x38 /* 1.0 */, 0x40 /* 2.0 */, 0x28 /* 0.25 */, 0x7E /* 448 */, 0x7F /* NaN */};
  layer.scales.resize(static_cast<std::size_t>(layer.rows * layer.cols / 16));
  for (std::int64_t r = 0; r < layer.rows; ++r) {
    for (std::int64_t g = 0; g < layer.cols / 16; ++g) layer.scales[static_cast<std::size_t>(r * (layer.cols / 16) + g)] = row_scale[r];
  }
  check_layer("ties and bounds", layer);
  const std::vector<std::int8_t> got = run_card(layer);
  for (std::int64_t c = 0; c < layer.cols; ++c) ZT_CHECK_EQ(static_cast<int>(got[static_cast<std::size_t>(4 * layer.cols + c)]), 0);  // the NaN row
  for (std::int8_t v : got) ZT_CHECK(v >= -127);  // -128 is never written
}

ZT_TEST(hip_dequant_w4a8, odd_offsets_and_guards) {
  // The result at an odd offset takes the byte-store path, an aligned one the 16-byte stores; the guards around it stay as they were.
  const Layer layer = make_layer(130, 80, 4242);
  check_layer("aligned", layer, 0, 0, 0, 0);
  check_layer("odd result", layer, 1, 3, 4, 1);
  check_layer("odd result, other operands aligned", layer, 0, 0, 0, 7);
  check_layer("result at 8", layer, 5, 1, 12, 8);
}

ZT_TEST(hip_dequant_w4a8, a_call_over_a_few_rows_gives_exactly_those_rows) {
  const Layer whole = make_layer(96, 144, 17);
  constexpr std::int64_t kFirst = 21, kCount = 33;
  Layer part;
  part.rows = kCount;
  part.cols = whole.cols;
  part.codebook = whole.codebook;
  part.packed.assign(whole.packed.begin() + kFirst * (whole.cols / 2), whole.packed.begin() + (kFirst + kCount) * (whole.cols / 2));
  part.scales.assign(whole.scales.begin() + kFirst * (whole.cols / 16), whole.scales.begin() + (kFirst + kCount) * (whole.cols / 16));
  const std::vector<std::int8_t> got = run_card(part);
  const std::vector<std::int8_t> all = host_result(whole);
  for (std::size_t i = 0; i < got.size(); ++i) ZT_CHECK_EQ(static_cast<int>(got[i]), static_cast<int>(all[static_cast<std::size_t>(kFirst * whole.cols) + i]));
}

ZT_TEST(hip_dequant_w4a8, the_types_the_card_does_not_write_are_unsupported) {
  // The ABI lets a backend decline a type its kernels do not carry; the card writes int8 from a float32 codebook, which is also all the host defines.
  ZT_CHECK_OK(device().plugin.op_check(w4a8_desc(2, 64)));
  for (const zethus_dtype type : {ZETHUS_DTYPE_F32, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F16}) {
    zethus_op_desc d = w4a8_desc(2, 64);
    d.dtype = type;
    ZT_CHECK_ERR(device().plugin.op_check(d), Errc::Unsupported);
  }
  zethus_op_desc d = w4a8_desc(2, 64);
  d.aux_dtype = ZETHUS_DTYPE_BF16;
  ZT_CHECK_ERR(device().plugin.op_check(d), Errc::Unsupported);
}

ZT_TEST(hip_dequant_w4a8, what_decoding_a_ref2va_layer_costs) {
  // The widest layers of a Ref2VA block (hidden 5376): the qkv projection (21504 x 5376), the feed-forward in (28672 x 5376) and out (5376 x 14336).
  // The bytes moved are the indices, the scales and the codebook in and the int8 matrix out.
  for (const auto& shape : {std::pair<std::int64_t, std::int64_t>{21504, 5376}, {28672, 5376}, {5376, 14336}}) {
    const Layer layer = make_layer(shape.first, shape.second, 99);
    host::Buffer codes = empty_buffer(layer.packed.size());
    host::Buffer blocks = empty_buffer(layer.scales.size());
    host::Buffer book = empty_buffer(layer.codebook.size() * 4);
    host::Buffer dst = empty_buffer(static_cast<std::uint64_t>(shape.first * shape.second));
    upload_bytes(codes, 0, std::as_bytes(std::span<const std::uint8_t>(layer.packed)));
    upload_bytes(blocks, 0, std::as_bytes(std::span<const std::uint8_t>(layer.scales)));
    upload_bytes(book, 0, std::as_bytes(std::span<const float>(layer.codebook)));
    const BufferRef operands[] = {{&codes, 0}, {&blocks, 0}, {&book, 0}, {&dst, 0}};
    const zethus_op_desc d = w4a8_desc(shape.first, shape.second);
    constexpr int kWarmup = 3;
    constexpr int kRuns = 20;
    for (int i = 0; i < kWarmup; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kRuns; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / kRuns;
    const double moved = static_cast<double>(layer.packed.size() + layer.scales.size()) + static_cast<double>(shape.first * shape.second);
    const double gbps = moved / seconds / 1e9;
    std::printf("    [hip_dequant_w4a8] %lld x %lld int8: %.3f ms a decode, %.1f GB/s (indices and scales in + int8 out)\n",
                static_cast<long long>(shape.first), static_cast<long long>(shape.second), seconds * 1e3, gbps);
    ZT_CHECK(gbps > 50.0);  // a sanity floor, not the qualification number
  }
}
