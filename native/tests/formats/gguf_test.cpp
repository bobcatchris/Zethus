// Tests for the GGUF reader and the Q6_K dequantizer (native/formats/gguf).
//
// The dequantizer is held to a per-position oracle written from the block layout (which byte, which
// nibble, which scale each output position reads), not from the production loop's structure, plus
// hand-computed values on crafted blocks. The real-file case runs against the LTX 2.5 uncensored
// Q6_K checkpoint when it is present and skips without it.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "fixtures.hpp"
#include "zethus/formats/gguf.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"
#include "zt_test.hpp"

using namespace zethus;

namespace {

// -------------------------------------------------------------------------------- gguf builder

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void put_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void put_str(std::vector<std::uint8_t>& out, const std::string& s) {
  put_u64(out, s.size());
  out.insert(out.end(), s.begin(), s.end());
}
void put_bytes(std::vector<std::uint8_t>& out, std::span<const std::uint8_t> b) {
  out.insert(out.end(), b.begin(), b.end());
}

struct Meta {
  std::string key;
  std::uint32_t type;
  std::vector<std::uint8_t> value;  // already-encoded value bytes
};

Meta meta_string(const std::string& key, const std::string& value) {
  std::vector<std::uint8_t> v;
  put_str(v, value);
  return {key, 8, v};
}
Meta meta_u32(const std::string& key, std::uint32_t value) {
  std::vector<std::uint8_t> v;
  put_u32(v, value);
  return {key, 4, v};
}
Meta meta_f32(const std::string& key, float value) {
  std::vector<std::uint8_t> v;
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  put_u32(v, bits);
  return {key, 6, v};
}
Meta meta_string_array(const std::string& key, const std::vector<std::string>& values) {
  std::vector<std::uint8_t> v;
  put_u32(v, 8);  // element type: string
  put_u64(v, values.size());
  for (const std::string& s : values) put_str(v, s);
  return {key, 9, v};
}

struct TensorSpec {
  std::string name;
  std::uint32_t type;  // ggml code
  std::vector<std::uint64_t> ne;
  std::vector<std::uint8_t> data;
};

// A complete GGUF v3 file: tensors back to back from the aligned data start.
std::vector<std::uint8_t> build_gguf(const std::vector<Meta>& metas, const std::vector<TensorSpec>& tensors,
                                     std::uint32_t alignment = 32) {
  std::vector<std::uint8_t> out;
  put_bytes(out, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>("GGUF"), 4));
  put_u32(out, 3);
  put_u64(out, tensors.size());
  put_u64(out, metas.size());
  for (const Meta& m : metas) {
    put_str(out, m.key);
    put_u32(out, m.type);
    put_bytes(out, m.value);
  }
  std::uint64_t offset = 0;
  for (const TensorSpec& t : tensors) {
    put_str(out, t.name);
    put_u32(out, static_cast<std::uint32_t>(t.ne.size()));
    for (std::uint64_t d : t.ne) put_u64(out, d);
    put_u32(out, t.type);
    put_u64(out, offset);
    offset += t.data.size();
  }
  while (out.size() % alignment != 0) out.push_back(0);
  for (const TensorSpec& t : tensors) put_bytes(out, t.data);
  return out;
}

Result<GgufIndex> parse(const std::vector<std::uint8_t>& bytes, const GgufLimits& limits = {}) {
  return parse_gguf_header(fixtures::as_bytes(bytes), bytes.size(), limits);
}

// A Q6_K block with a caller-chosen scale word and deterministic pseudo-random payload.
std::array<std::uint8_t, 210> make_block(std::uint16_t d_bits, const std::array<std::int8_t, 16>& scales,
                                         std::uint32_t seed) {
  std::array<std::uint8_t, 210> block{};
  fixtures::XorShift rng{seed};
  for (int i = 0; i < 192; ++i) block[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(rng.next());
  for (int i = 0; i < 16; ++i) block[static_cast<std::size_t>(192 + i)] = static_cast<std::uint8_t>(scales[static_cast<std::size_t>(i)]);
  block[208] = static_cast<std::uint8_t>(d_bits & 0xff);
  block[209] = static_cast<std::uint8_t>(d_bits >> 8);
  return block;
}

// The oracle: for every output position, work out from the layout which byte, nibble and scale it
// reads. Positions 0..127 of a half read ql bytes [0,64) and qh bytes [0,32): four 32-wide sections
// take (low, low, high, high) nibbles of (first, second, first, second) 32-byte ql runs, the qh bit
// pair (0,2,4,6), and scales (base+0, +2, +4, +6) stepping every 16 positions.
float oracle_at(const std::uint8_t* block, int position) {
  const int half = position / 128;
  const int r = position % 128;
  const int section = r / 32;
  const int l = r % 32;
  const std::uint8_t* ql = block + half * 64;
  const std::uint8_t* qh = block + 128 + half * 32;
  const auto* sc = reinterpret_cast<const std::int8_t*>(block + 192 + half * 8);
  const std::uint8_t ql_byte = ql[l + ((section == 1 || section == 3) ? 32 : 0)];
  const int nibble = section >= 2 ? (ql_byte >> 4) : (ql_byte & 0x0f);
  const int high = (qh[l] >> (section * 2)) & 0x03;
  const int q = nibble | (high << 4);
  std::uint16_t d_bits;
  std::memcpy(&d_bits, block + 208, 2);
  const float d = f16_to_f32(d_bits);
  const float scale = static_cast<float>(sc[(l / 16) + section * 2]);
  return (d * scale) * static_cast<float>(q - 32);
}

std::vector<float> oracle(const std::uint8_t* block) {
  std::vector<float> out(256);
  for (int i = 0; i < 256; ++i) out[static_cast<std::size_t>(i)] = oracle_at(block, i);
  return out;
}

}  // namespace

// ----------------------------------------------------------------------------------------- reader

ZT_TEST(gguf, parses_metadata_tensors_and_alignment) {
  std::vector<std::uint8_t> wdata(48 * 4, 0x11);   // F32, ne [4, 3, 4] -> 48 elements
  std::vector<std::uint8_t> qdata(420, 0x22);      // Q6_K, ne [512] -> 2 blocks
  std::vector<std::uint8_t> bdata(8 * 2, 0x33);    // F16, ne [8]
  const auto file = build_gguf(
      {meta_string("general.architecture", "ltxv"), meta_u32("general.alignment", 32),
       meta_string("general.name", "synthetic"), meta_f32("some.float", 2.5f),
       meta_string_array("tokenizer.ggml.tokens", {"a", "bc", "def"})},
      {{"transformer_blocks.0.attn1.to_q.weight", 14, {512}, qdata},
       {"w", 0, {4, 3, 4}, wdata},
       {"h", 1, {8}, bdata}});
  auto idx = parse(file);
  ZT_REQUIRE_OK(idx);
  const GgufIndex& ix = idx.value();
  ZT_CHECK_EQ(ix.version, 3u);
  ZT_CHECK_EQ(ix.tensors.size(), 3u);
  ZT_CHECK_EQ(ix.alignment, 32u);
  ZT_CHECK_EQ(ix.data_offset % 32, 0u);
  ZT_CHECK_EQ(ix.header_end <= ix.data_offset, true);
  ZT_CHECK_EQ(ix.data_offset + ix.data_size, ix.file_size);
  ZT_REQUIRE(ix.metadata_string("general.architecture") == std::string_view("ltxv"));
  ZT_REQUIRE(ix.metadata_u32("general.alignment") == 32u);
  const GgufMetadataValue* arr = ix.find_metadata("tokenizer.ggml.tokens");
  ZT_REQUIRE(arr != nullptr);
  ZT_CHECK_EQ(arr->array_length, 3u);

  const GgufTensorInfo* q = ix.find("transformer_blocks.0.attn1.to_q.weight");
  ZT_REQUIRE(q != nullptr);
  ZT_CHECK(q->type == GgufType::Q6_K);
  ZT_CHECK_EQ(q->element_count, 512u);
  ZT_CHECK_EQ(q->nbytes, 420u);
  const GgufTensorInfo* w = ix.find("w");
  ZT_REQUIRE(w != nullptr);
  ZT_CHECK_EQ(w->element_count, 48u);
  ZT_CHECK_EQ(w->nbytes, 192u);
  // ggml dims [4,3,4] read row-major as [4,3,4] reversed.
  ZT_CHECK_EQ(w->row_major_dim(0), 4u);
  ZT_CHECK_EQ(w->row_major_dim(1), 3u);
  ZT_CHECK_EQ(w->row_major_dim(2), 4u);
  ZT_CHECK(std::memcmp(file.data() + w->file_offset, wdata.data(), wdata.size()) == 0);
  ZT_CHECK(ix.find("missing") == nullptr);
}

ZT_TEST(gguf, default_alignment_is_32_and_offsets_may_have_gaps) {
  std::vector<std::uint8_t> out;
  put_bytes(out, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>("GGUF"), 4));
  put_u32(out, 3);
  put_u64(out, 2);
  put_u64(out, 0);
  put_str(out, "a");
  put_u32(out, 1);
  put_u64(out, 4);
  put_u32(out, 0);   // F32
  put_u64(out, 0);   // offset 0, 16 bytes
  put_str(out, "b");
  put_u32(out, 1);
  put_u64(out, 4);
  put_u32(out, 0);
  put_u64(out, 32);  // offset 32: a 16-byte alignment gap after "a"
  while (out.size() % 32 != 0) out.push_back(0);
  const std::size_t data_start = out.size();
  out.resize(data_start + 48, 0x5a);
  auto idx = parse(out);
  ZT_REQUIRE_OK(idx);
  ZT_CHECK_EQ(idx.value().alignment, 32u);
  ZT_CHECK_EQ(idx.value().find("b")->data_offset, 32u);
}

ZT_TEST(gguf, rejects_bad_magic_version_and_truncation) {
  auto file = build_gguf({}, {{"w", 0, {2}, std::vector<std::uint8_t>(8, 0)}});
  auto bad_magic = file;
  bad_magic[0] = 'X';
  ZT_CHECK_ERR_MSG(parse(bad_magic), Errc::Corrupt, "magic");

  auto bad_version = file;
  bad_version[4] = 9;
  ZT_CHECK_ERR_MSG(parse(bad_version), Errc::Unsupported, "version 9");

  // A prefix ending inside the header is the caller's mistake.
  const auto prefix = std::span<const std::byte>(fixtures::as_bytes(file).data(), 10);
  ZT_CHECK_ERR(parse_gguf_header(prefix, file.size()), Errc::InvalidArgument);

  auto short_file = file;
  short_file.resize(file.size() - 4);  // the tensor now ends beyond the data region
  ZT_CHECK_ERR_MSG(parse(short_file), Errc::Corrupt, "beyond the data region");
}

ZT_TEST(gguf, rejects_duplicate_overlap_and_bad_shapes) {
  const std::vector<std::uint8_t> data(8, 0);
  ZT_CHECK_ERR_MSG(parse(build_gguf({}, {{"w", 0, {2}, data}, {"w", 0, {2}, data}})), Errc::Corrupt, "duplicate");
  ZT_CHECK_ERR_MSG(parse(build_gguf({}, {{"", 0, {2}, data}})), Errc::Corrupt, "empty name");
  // Q6_K needs a whole number of 256-element blocks.
  ZT_CHECK_ERR_MSG(parse(build_gguf({}, {{"q", 14, {100}, std::vector<std::uint8_t>(210, 0)}})), Errc::Corrupt,
                   "Q6_K blocks");
  // Shape overflow.
  ZT_CHECK_ERR_MSG(parse(build_gguf({}, {{"big", 0, {1ull << 40, 1ull << 40}, {}}})), Errc::Corrupt, "overflows");

  // Overlapping offsets: hand-build two tensors claiming the same bytes.
  std::vector<std::uint8_t> out;
  put_bytes(out, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>("GGUF"), 4));
  put_u32(out, 3);
  put_u64(out, 2);
  put_u64(out, 0);
  for (const char* name : {"a", "b"}) {
    put_str(out, name);
    put_u32(out, 1);
    put_u64(out, 4);
    put_u32(out, 0);
    put_u64(out, 0);
  }
  while (out.size() % 32 != 0) out.push_back(0);
  out.resize(out.size() + 16, 0);
  ZT_CHECK_ERR_MSG(parse(out), Errc::Corrupt, "overlaps");
}

ZT_TEST(gguf, unsupported_ggml_types_are_named) {
  const auto r = parse(build_gguf({}, {{"q.weight", 13, {256}, std::vector<std::uint8_t>(512, 0)}}));  // Q5_K
  ZT_CHECK_ERR_MSG(r, Errc::Unsupported, "Q5_K");
  ZT_CHECK_ERR_MSG(r, Errc::Unsupported, "q.weight");
}

ZT_TEST(gguf, q4_k_is_now_a_supported_tensor_type) {
  const auto r = parse(build_gguf({}, {{"q.weight", 12, {256}, std::vector<std::uint8_t>(144, 0)}}));
  ZT_REQUIRE_OK(r);
  ZT_CHECK_EQ(r.value().tensors[0].type, GgufType::Q4_K);
  ZT_CHECK_EQ(r.value().tensors[0].nbytes, std::uint64_t{144});
}

ZT_TEST(gguf, opening_a_file_maps_it_and_checks_foreign_tensors) {
  const auto file = build_gguf({meta_string("general.architecture", "ltxv")},
                               {{"w", 0, {4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}}});
  const auto path = zt::scratch_dir() / "synthetic.gguf";
  zt::write_file(path, file);
  auto opened = GgufFile::open(path);
  ZT_REQUIRE_OK(opened);
  const GgufTensorInfo* w = opened.value().index().find("w");
  ZT_REQUIRE(w != nullptr);
  auto bytes = opened.value().tensor_bytes(*w);
  ZT_REQUIRE_OK(bytes);
  ZT_CHECK_EQ(bytes.value().size(), 16u);
  ZT_CHECK_EQ(static_cast<std::uint8_t>(bytes.value()[15]), 16);

  GgufTensorInfo forged = *w;
  forged.nbytes += 1;
  ZT_CHECK_ERR(opened.value().tensor_bytes(forged), Errc::InvalidArgument);
  ZT_CHECK_ERR(GgufFile::open(zt::scratch_dir() / "does_not_exist.gguf"), Errc::NotFound);

  auto junk_path = zt::scratch_dir() / "junk.gguf";
  zt::write_file(junk_path, std::vector<std::uint8_t>{1, 2, 3});
  auto junk = GgufFile::open(junk_path);
  ZT_CHECK_ERR_MSG(junk, Errc::Corrupt, "junk.gguf");
}

// ---------------------------------------------------------------------------------------- Q6_K

ZT_TEST(q6_k, matches_the_per_position_oracle) {
  std::array<std::int8_t, 16> scales{};
  for (int i = 0; i < 16; ++i) scales[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(i * 3 - 20);
  for (const std::uint32_t seed : {1u, 7u, 12345u}) {
    const auto block = make_block(f32_to_f16(1.5f), scales, seed);
    std::vector<float> out(256, -999.0f);
    const auto bytes = std::span<const std::byte>(reinterpret_cast<const std::byte*>(block.data()), block.size());
    ZT_REQUIRE_OK(dequantize_q6_k(bytes, out));
    const std::vector<float> want = oracle(block.data());
    for (int i = 0; i < 256; ++i) ZT_CHECK_EQ(out[static_cast<std::size_t>(i)], want[static_cast<std::size_t>(i)]);
  }
}

ZT_TEST(q6_k, hand_computed_values) {
  std::array<std::int8_t, 16> scales{};
  scales.fill(1);
  auto block = make_block(f32_to_f16(2.0f), scales, 3);
  block.fill(0);  // every q is 0, every scale is reset below
  for (int i = 0; i < 16; ++i) block[static_cast<std::size_t>(192 + i)] = 1;
  block[208] = 0x00;
  block[209] = 0x40;  // d = 2.0 in fp16
  std::vector<float> out(256);
  const auto bytes = std::span<const std::byte>(reinterpret_cast<const std::byte*>(block.data()), block.size());
  ZT_REQUIRE_OK(dequantize_q6_k(bytes, out));
  for (float v : out) ZT_CHECK_EQ(v, -64.0f);  // (2 * 1) * (0 - 32)

  // One set bit: ql[0] low nibble 5, qh[0] pair 2 -> q = 5 | (2 << 4) = 37 at position 0.
  block[0] = 5;
  block[128] = 2;
  ZT_REQUIRE_OK(dequantize_q6_k(bytes, out));
  ZT_CHECK_EQ(out[0], 10.0f);  // (2 * 1) * (37 - 32)
  ZT_CHECK_EQ(out[1], -64.0f);
}

ZT_TEST(q6_k, bf16_and_f16_outputs_are_the_single_rounding_of_the_f32_result) {
  std::array<std::int8_t, 16> scales{};
  for (int i = 0; i < 16; ++i) scales[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(-i);
  const auto block = make_block(f32_to_f16(0.1f), scales, 99);
  const auto bytes = std::span<const std::byte>(reinterpret_cast<const std::byte*>(block.data()), block.size());
  std::vector<float> f32(256);
  std::vector<std::uint16_t> bf16(256), f16(256);
  ZT_REQUIRE_OK(dequantize_q6_k(bytes, f32));
  ZT_REQUIRE_OK(dequantize_q6_k_bf16(bytes, bf16));
  ZT_REQUIRE_OK(dequantize_q6_k_f16(bytes, f16));
  for (int i = 0; i < 256; ++i) {
    ZT_CHECK_EQ(bf16[static_cast<std::size_t>(i)], f32_to_bf16(f32[static_cast<std::size_t>(i)]));
    ZT_CHECK_EQ(f16[static_cast<std::size_t>(i)], f32_to_f16(f32[static_cast<std::size_t>(i)]));
  }
}

ZT_TEST(q6_k, rejects_misshapen_inputs) {
  std::vector<std::byte> odd(100);
  std::vector<float> out(256);
  ZT_CHECK_ERR(dequantize_q6_k(odd, out), Errc::InvalidArgument);
  std::vector<std::byte> one_block(210);
  std::vector<float> short_out(255);
  ZT_CHECK_ERR(dequantize_q6_k(one_block, short_out), Errc::InvalidArgument);
  std::vector<float> exact(256);
  ZT_CHECK_OK(dequantize_q6_k(one_block, exact));
  ZT_CHECK_OK(dequantize_q6_k(std::span<const std::byte>{}, std::span<float>{}));
}

// ---------------------------------------------------------------------------------------- Q4_K

// A Q4_K block with caller-chosen scale words and a deterministic pseudo-random payload.
std::array<std::uint8_t, 144> make_q4_block(std::uint16_t d_bits, std::uint16_t min_bits,
                                             std::uint32_t seed) {
  std::array<std::uint8_t, 144> block{};
  fixtures::XorShift rng{seed};
  for (int i = 0; i < 144; ++i) block[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(rng.next());
  block[0] = static_cast<std::uint8_t>(d_bits & 0xff);
  block[1] = static_cast<std::uint8_t>(d_bits >> 8);
  block[2] = static_cast<std::uint8_t>(min_bits & 0xff);
  block[3] = static_cast<std::uint8_t>(min_bits >> 8);
  return block;
}

// Independent per-position oracle, written straight from ggml's block_q4_K layout.
float q4_oracle_at(const std::uint8_t* block, int position) {
  std::uint16_t d_bits, min_bits;
  std::memcpy(&d_bits, block, 2);
  std::memcpy(&min_bits, block + 2, 2);
  const float d = f16_to_f32(d_bits);
  const float mn = f16_to_f32(min_bits);
  const std::uint8_t* scales = block + 4;
  const int super_block = position / 64;       // 0..3
  const int l = position % 64;                 // 0..63
  const int sub = (super_block * 2) + (l / 32); // 0..7
  const std::uint8_t s0 = scales[static_cast<std::size_t>(sub)];
  const std::uint8_t s4 = scales[static_cast<std::size_t>(sub + 4)];
  std::uint8_t sc, m;
  if (sub < 4) {
    sc = s0 & 63;
    m = s4 & 63;
  } else {
    sc = (s4 & 0x0f) | ((scales[static_cast<std::size_t>(sub - 4)] >> 6) << 4);
    m = (s4 >> 4) | ((s0 >> 6) << 4);
  }
  const std::uint8_t q_byte = block[16 + static_cast<std::size_t>(super_block) * 32 + static_cast<std::size_t>(l % 32)];
  const std::uint8_t nibble = (l < 32) ? (q_byte & 0x0f) : (q_byte >> 4);
  return (d * static_cast<float>(sc)) * static_cast<float>(nibble) - (mn * static_cast<float>(m));
}

ZT_TEST(q4_k, matches_the_per_position_oracle) {
  for (const std::uint32_t seed : {1u, 7u, 12345u}) {
    const auto block = make_q4_block(f32_to_f16(1.5f), f32_to_f16(0.25f), seed);
    std::vector<float> out(256, -999.0f);
    const auto bytes = std::span<const std::byte>(reinterpret_cast<const std::byte*>(block.data()), block.size());
    ZT_REQUIRE_OK(dequantize_q4_k(bytes, out));
    for (int i = 0; i < 256; ++i) ZT_CHECK_EQ(out[static_cast<std::size_t>(i)], q4_oracle_at(block.data(), i));
  }
}

ZT_TEST(q4_k, hand_computed_values) {
  auto block = make_q4_block(f32_to_f16(2.0f), f32_to_f16(0.5f), 3);
  const std::uint16_t d_bits = f32_to_f16(2.0f), min_bits = f32_to_f16(0.5f);
  block.fill(0);
  block[0] = static_cast<std::uint8_t>(d_bits & 0xff);      // restore d = 2.0 after the fill
  block[1] = static_cast<std::uint8_t>(d_bits >> 8);
  block[2] = static_cast<std::uint8_t>(min_bits & 0xff);    // restore dmin = 0.5
  block[3] = static_cast<std::uint8_t>(min_bits >> 8);
  block[4] = 1;                 // sub-block 0 scale = 1
  block[8] = 2;                 // sub-block 0 min = 2
  block[16] = 0x05;             // nibble 5 at position 0
  std::vector<float> out(256);
  const auto bytes = std::span<const std::byte>(reinterpret_cast<const std::byte*>(block.data()), block.size());
  ZT_REQUIRE_OK(dequantize_q4_k(bytes, out));
  ZT_CHECK_EQ(out[0], 2.0f * 1.0f * 5.0f - 0.5f * 2.0f);  // 9.0
  ZT_CHECK_EQ(out[1], 0.0f - 1.0f);                        // nibble 0 -> -1.0
}

ZT_TEST(q4_k, bf16_and_f16_outputs_are_the_single_rounding_of_the_f32_result) {
  const auto block = make_q4_block(f32_to_f16(0.1f), f32_to_f16(0.01f), 99);
  const auto bytes = std::span<const std::byte>(reinterpret_cast<const std::byte*>(block.data()), block.size());
  std::vector<float> f32(256);
  std::vector<std::uint16_t> bf16(256), f16(256);
  ZT_REQUIRE_OK(dequantize_q4_k(bytes, f32));
  ZT_REQUIRE_OK(dequantize_q4_k_bf16(bytes, bf16));
  ZT_REQUIRE_OK(dequantize_q4_k_f16(bytes, f16));
  for (int i = 0; i < 256; ++i) {
    ZT_CHECK_EQ(bf16[static_cast<std::size_t>(i)], f32_to_bf16(f32[static_cast<std::size_t>(i)]));
    ZT_CHECK_EQ(f16[static_cast<std::size_t>(i)], f32_to_f16(f32[static_cast<std::size_t>(i)]));
  }
}

ZT_TEST(q4_k, rejects_misshapen_inputs) {
  std::vector<std::byte> odd(100);
  std::vector<float> out(256);
  ZT_CHECK_ERR(dequantize_q4_k(odd, out), Errc::InvalidArgument);
  std::vector<std::byte> one_block(144);
  std::vector<float> short_out(255);
  ZT_CHECK_ERR(dequantize_q4_k(one_block, short_out), Errc::InvalidArgument);
  std::vector<float> exact(256);
  ZT_CHECK_OK(dequantize_q4_k(one_block, exact));
  ZT_CHECK_OK(dequantize_q4_k(std::span<const std::byte>{}, std::span<float>{}));
}

// ------------------------------------------------------------------------------------- real file

ZT_TEST(gguf_real, uncensored_checkpoint_parses_and_decodes) {
  std::filesystem::path path;
  if (const char* env = std::getenv("ZETHUS_GGUF_UNCENSORED")) {
    path = env;
  } else {
#ifdef ZETHUS_REPO_ROOT_DIR
    path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/ltx_video/ltx_2_5/ltx25_uncensored_v1.1-Q6_K.gguf";
#else
    path = "ckpts/ltx_video/ltx_2_5/ltx25_uncensored_v1.1-Q6_K.gguf";
#endif
  }
  if (!std::filesystem::exists(path)) ZT_SKIP("the uncensored GGUF is not at " + path_to_utf8(path));

  auto opened = GgufFile::open(path);
  ZT_REQUIRE_OK(opened);
  const GgufIndex& ix = opened.value().index();
  ZT_CHECK_EQ(ix.version, 3u);
  ZT_REQUIRE(ix.metadata_string("general.architecture") == std::string_view("ltxv"));

  std::uint64_t q6k_tensors = 0, f16_tensors = 0, f32_tensors = 0, q6k_elements = 0, total_bytes = 0;
  for (const GgufTensorInfo& t : ix.tensors) {
    total_bytes += t.nbytes;
    switch (t.type) {
      case GgufType::Q6_K:
        ++q6k_tensors;
        q6k_elements += t.element_count;
        break;
      case GgufType::F16: ++f16_tensors; break;
      case GgufType::F32: ++f32_tensors; break;
      case GgufType::BF16: break;
      case GgufType::Q4_K: break;  // this Q6_K file has none; the Qwen3.5 test below covers them
      case GgufType::Invalid: ZT_REQUIRE(false); break;
    }
  }
  std::printf("gguf_real: %zu tensors (Q6_K %llu, F16 %llu, F32 %llu), %llu Q6_K elements, data %llu bytes\n",
              ix.tensors.size(), static_cast<unsigned long long>(q6k_tensors),
              static_cast<unsigned long long>(f16_tensors), static_cast<unsigned long long>(f32_tensors),
              static_cast<unsigned long long>(q6k_elements), static_cast<unsigned long long>(total_bytes));
  ZT_CHECK_EQ(ix.tensors.size(), 4349u);
  ZT_CHECK_EQ(q6k_tensors, 1744u);

  // A known Q6_K weight: decode its first and last blocks against the oracle.
  const GgufTensorInfo* w = ix.find("transformer_blocks.0.attn1.to_q.weight");
  ZT_REQUIRE(w != nullptr);
  ZT_CHECK(w->type == GgufType::Q6_K);
  ZT_REQUIRE(w->nbytes >= 2 * kQ6KBlockBytes);
  auto bytes = opened.value().tensor_bytes(*w);
  ZT_REQUIRE_OK(bytes);
  const std::uint8_t* raw = reinterpret_cast<const std::uint8_t*>(bytes.value().data());
  for (const std::uint64_t block_index : {std::uint64_t{0}, std::uint64_t{w->nbytes / kQ6KBlockBytes - 1}}) {
    const std::uint8_t* block = raw + block_index * kQ6KBlockBytes;
    std::vector<float> out(256);
    const auto span = std::span<const std::byte>(reinterpret_cast<const std::byte*>(block), kQ6KBlockBytes);
    ZT_REQUIRE_OK(dequantize_q6_k(span, out));
    const std::vector<float> want = oracle(block);
    for (int i = 0; i < 256; ++i) {
      ZT_CHECK_EQ(out[static_cast<std::size_t>(i)], want[static_cast<std::size_t>(i)]);
      ZT_CHECK(std::isfinite(out[static_cast<std::size_t>(i)]));
    }
  }
}

ZT_TEST(gguf_real, qwen35_q4_k_m_prompt_enhancer_parses_and_decodes) {
  std::filesystem::path path;
  if (const char* env = std::getenv("ZETHUS_GGUF_QWEN35")) {
    path = env;
  } else {
#ifdef ZETHUS_REPO_ROOT_DIR
    path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) /
           "ckpts/encoders/Qwen3_5_9B_Abliterated/Qwen3.8-9B-Uncensored-Heretic-Q4_K_M.gguf";
#else
    path = "ckpts/encoders/Qwen3_5_9B_Abliterated/Qwen3.8-9B-Uncensored-Heretic-Q4_K_M.gguf";
#endif
  }
  if (!std::filesystem::exists(path)) ZT_SKIP("the Qwen3.5 Q4_K_M GGUF is not at " + path_to_utf8(path));

  auto opened = GgufFile::open(path);
  ZT_REQUIRE_OK(opened);
  const GgufIndex& ix = opened.value().index();
  std::uint64_t q4k = 0, q6k = 0;
  const GgufTensorInfo* first_q4 = nullptr;
  for (const GgufTensorInfo& t : ix.tensors) {
    if (t.type == GgufType::Q4_K) {
      ++q4k;
      if (first_q4 == nullptr) first_q4 = &t;
    } else if (t.type == GgufType::Q6_K) {
      ++q6k;
    }
  }
  std::printf("gguf_qwen35: %zu tensors (Q4_K %llu, Q6_K %llu)\n", ix.tensors.size(),
              static_cast<unsigned long long>(q4k), static_cast<unsigned long long>(q6k));
  ZT_REQUIRE(q4k > 0);
  ZT_REQUIRE(first_q4 != nullptr);
  ZT_REQUIRE(q6k > 0);  // Q4_K_M stores the sensitive tensors as Q6_K; both readers stay live

  auto bytes = opened.value().tensor_bytes(*first_q4);
  ZT_REQUIRE_OK(bytes);
  ZT_REQUIRE(first_q4->nbytes >= kQ4KBlockBytes);
  const auto block_span = std::span<const std::byte>(bytes.value().data(), static_cast<std::size_t>(kQ4KBlockBytes));
  std::vector<float> out(kQ4KBlockElements);
  ZT_REQUIRE_OK(dequantize_q4_k(block_span, out));
  const auto* raw = reinterpret_cast<const std::uint8_t*>(block_span.data());
  for (int i = 0; i < 256; ++i) {
    ZT_CHECK_EQ(out[static_cast<std::size_t>(i)], q4_oracle_at(raw, i));
    ZT_CHECK(std::isfinite(out[static_cast<std::size_t>(i)]));
  }
}
