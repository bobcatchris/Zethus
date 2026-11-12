// The FP8 (W8A16) weight path of the LTX block loader (Z-830): the E4M3/E5M2 decode against an independent
// oracle on every byte, the comfy_quant format parser, a synthetic sulphur-style layer read to float32 and
// stored as F32/BF16/F16 (byte-identical to decode-then-encode), every refusal, and one real sulphur layer
// when the checkpoint is present (skipped without it). Host code only: no HIP, no GPU.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

// -------------------------------------------------------------------------------------- an independent oracle
// The production decode constructs binary32 bits; this one forms the value with ldexp arithmetic, so the two
// agree only if the format is right. Same numbers the engine's Triton W8A16 kernel decodes in registers.
float oracle_e4m3(std::uint8_t v) {
  const int sign = (v >> 7) & 1, e = (v >> 3) & 0xF, m = v & 7;
  if (e == 0xF && m == 7) {
    const float n = std::numeric_limits<float>::quiet_NaN();
    return sign ? -n : n;
  }
  const float mag = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
  return sign ? -mag : mag;
}

float oracle_f16(std::uint16_t h) {
  const int sign = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
  if (e == 0x1F) {
    if (m) {
      const float n = std::numeric_limits<float>::quiet_NaN();
      return sign ? -n : n;
    }
    const float inf = std::numeric_limits<float>::infinity();
    return sign ? -inf : inf;
  }
  const float mag = e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(1.0f + static_cast<float>(m) / 1024.0f, e - 15);
  return sign ? -mag : mag;
}

float oracle_e5m2(std::uint8_t v) { return oracle_f16(static_cast<std::uint16_t>(v) << 8); }

std::uint32_t bits(float f) { return std::bit_cast<std::uint32_t>(f); }

bool same_float(float a, float b) {
  if (std::isnan(a) && std::isnan(b)) return std::signbit(a) == std::signbit(b);
  return bits(a) == bits(b);
}

// -------------------------------------------------------------------------------------- synthetic safetensors
struct Tensor {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

std::size_t elem_bytes(const std::string& dt) {
  if (dt == "F32" || dt == "I32") return 4;
  if (dt == "BF16" || dt == "F16") return 2;
  return 1;
}

Tensor f32_scalar(std::string name, float v) {
  Tensor t{std::move(name), "F32", {}, std::vector<std::uint8_t>(4)};
  std::memcpy(t.bytes.data(), &v, 4);
  return t;
}

Tensor f32_vec(std::string name, const std::vector<float>& vals) {
  Tensor t{std::move(name), "F32", {vals.size()}, std::vector<std::uint8_t>(vals.size() * 4)};
  for (std::size_t i = 0; i < vals.size(); ++i) std::memcpy(t.bytes.data() + 4 * i, &vals[i], 4);
  return t;
}

Tensor u8_json(std::string name, const std::string& s) {
  return Tensor{std::move(name), "U8", {s.size()}, std::vector<std::uint8_t>(s.begin(), s.end())};
}

Tensor fp8_weight(std::string name, const std::string& dt, std::uint64_t out, std::uint64_t in, const std::vector<std::uint8_t>& bytes) {
  return Tensor{std::move(name), dt, {out, in}, bytes};
}

Tensor bf16_vec(std::string name, const std::vector<float>& vals) {
  Tensor t{std::move(name), "BF16", {vals.size()}, std::vector<std::uint8_t>(vals.size() * 2)};
  for (std::size_t i = 0; i < vals.size(); ++i) {
    const std::uint16_t h = f32_to_bf16(vals[i]);
    std::memcpy(t.bytes.data() + 2 * i, &h, 2);
  }
  return t;
}

std::filesystem::path write_st(const std::string& fname, const std::vector<Tensor>& ts) {
  std::string header = "{";
  bool first = true;
  std::uint64_t off = 0;
  for (const Tensor& t : ts) {
    if (!first) header += ",";
    first = false;
    header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (std::size_t i = 0; i < t.shape.size(); ++i) header += (i != 0 ? "," : "") + std::to_string(t.shape[i]);
    header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
    off += t.bytes.size();
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';
  std::vector<std::uint8_t> file;
  const std::uint64_t len = header.size();
  for (int i = 0; i < 8; ++i) file.push_back(static_cast<std::uint8_t>((len >> (8 * i)) & 0xFF));
  file.insert(file.end(), header.begin(), header.end());
  for (const Tensor& t : ts) file.insert(file.end(), t.bytes.begin(), t.bytes.end());
  const std::filesystem::path path = zt::scratch_dir() / fname;
  zt::write_file(path, std::span<const std::uint8_t>(file.data(), file.size()));
  return path;
}

// A weight pattern with every magnitude 0x00..0x7e (no NaN) and alternating sign.
std::vector<std::uint8_t> weight_pattern(std::size_t n) {
  std::vector<std::uint8_t> w(n);
  for (std::size_t i = 0; i < n; ++i) w[i] = static_cast<std::uint8_t>(((i * 7 + 3) % 0x7F) | ((i & 1) ? 0x80 : 0x00));
  return w;
}

}  // namespace

ZT_TEST(fp8_decode, e4m3_all_bytes) {
  for (int v = 0; v < 256; ++v) {
    ZT_CHECK(same_float(e4m3_to_f32(static_cast<std::uint8_t>(v)), oracle_e4m3(static_cast<std::uint8_t>(v))));
  }
  ZT_CHECK_EQ(bits(e4m3_to_f32(0x00)), 0x00000000u);  // +0
  ZT_CHECK_EQ(bits(e4m3_to_f32(0x80)), 0x80000000u);  // -0
  ZT_CHECK_NEAR(e4m3_to_f32(0x01), std::ldexp(1.0f, -9), 0.0);   // smallest subnormal
  ZT_CHECK_NEAR(e4m3_to_f32(0x08), std::ldexp(1.0f, -6), 0.0);   // smallest normal
  ZT_CHECK_NEAR(e4m3_to_f32(0x38), 1.0f, 0.0);                   // exponent 7, mantissa 0
  ZT_CHECK_NEAR(e4m3_to_f32(0x7E), 448.0f, 0.0);                 // largest finite
  ZT_CHECK(std::isnan(e4m3_to_f32(0x7F)));
  ZT_CHECK(std::isnan(e4m3_to_f32(0xFF)));
}

ZT_TEST(fp8_decode, e5m2_all_bytes) {
  for (int v = 0; v < 256; ++v) {
    ZT_CHECK(same_float(e5m2_to_f32(static_cast<std::uint8_t>(v)), oracle_e5m2(static_cast<std::uint8_t>(v))));
  }
  ZT_CHECK_NEAR(e5m2_to_f32(0x3C), 1.0f, 0.0);  // 0x3c00 is binary16 1.0
  ZT_CHECK(std::isinf(e5m2_to_f32(0x7C)));      // 0x7c00 is binary16 infinity
  ZT_CHECK(std::isnan(e5m2_to_f32(0x7E)));      // 0x7e00 is binary16 NaN
}

ZT_TEST(fp8_format, parse) {
  Result<DType> a = parse_fp8_format("{\"format\": \"float8_e4m3fn\"}");
  ZT_REQUIRE_OK(a);
  ZT_CHECK(a.value() == DType::F8E4M3);
  Result<DType> b = parse_fp8_format("{\"format\":\"float8_e5m2\"}");
  ZT_REQUIRE_OK(b);
  ZT_CHECK(b.value() == DType::F8E5M2);
  ZT_CHECK_ERR(parse_fp8_format("{\"format\":\"int8_tensorwise\"}"), Errc::Unsupported);
  ZT_CHECK_ERR(parse_fp8_format("{\"convrot\":true}"), Errc::Corrupt);
  ZT_CHECK_ERR(parse_fp8_format("not json"), Errc::Corrupt);
  ZT_CHECK_ERR(parse_fp8_format("[1,2]"), Errc::Corrupt);
  ZT_CHECK_ERR(parse_fp8_format("{\"format\":5}"), Errc::Corrupt);
}

ZT_TEST(fp8_load, e4m3_plain) {
  const std::uint64_t rows = 4, cols = 8;
  const float scale = 0.0013078962f;  // the scale the real sulphur to_k layer carries
  const std::vector<std::uint8_t> w = weight_pattern(rows * cols);
  const auto path = write_st("fp8_e4m3_plain.safetensors",
                             {fp8_weight("layer.weight", "F8_E4M3", rows, cols, w), f32_scalar("layer.weight_scale", scale),
                              u8_json("layer.comfy_quant", "{\"format\": \"float8_e4m3fn\"}"),
                              bf16_vec("layer.bias", {1.0f, 2.0f, 3.0f, 4.0f})});
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  Result<LinearWeights> lw = read_linear(file.value(), "layer");
  ZT_REQUIRE_OK(lw);
  ZT_CHECK_EQ(lw.value().out_features, rows);
  ZT_CHECK_EQ(lw.value().in_features, cols);
  ZT_CHECK_EQ(lw.value().rotation_group, 0u);
  ZT_REQUIRE_EQ(lw.value().weight.size(), w.size());
  for (std::size_t i = 0; i < w.size(); ++i) ZT_CHECK(same_float(lw.value().weight[i], oracle_e4m3(w[i]) * scale));
  ZT_REQUIRE_EQ(lw.value().bias.size(), rows);
  for (std::size_t r = 0; r < rows; ++r) ZT_CHECK_NEAR(lw.value().bias[r], static_cast<float>(r + 1), 1e-6);
}

ZT_TEST(fp8_load, e5m2_plain) {
  const std::uint64_t rows = 3, cols = 6;
  const float scale = 0.25f;
  const std::vector<std::uint8_t> w = weight_pattern(rows * cols);
  const auto path = write_st("fp8_e5m2_plain.safetensors",
                             {fp8_weight("layer.weight", "F8_E5M2", rows, cols, w), f32_scalar("layer.weight_scale", scale),
                              u8_json("layer.comfy_quant", "{\"format\":\"float8_e5m2\"}")});
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  Result<LinearWeights> lw = read_linear(file.value(), "layer");
  ZT_REQUIRE_OK(lw);
  ZT_CHECK_EQ(lw.value().rotation_group, 0u);
  ZT_REQUIRE_EQ(lw.value().weight.size(), w.size());
  for (std::size_t i = 0; i < w.size(); ++i) ZT_CHECK(same_float(lw.value().weight[i], oracle_e5m2(w[i]) * scale));
}

ZT_TEST(fp8_load, encoded_matches_plain_encode) {
  const std::uint64_t rows = 4, cols = 8;
  const float scale = 0.0013078962f;
  const std::vector<std::uint8_t> w = weight_pattern(rows * cols);
  const auto path = write_st("fp8_e4m3_enc.safetensors",
                             {fp8_weight("layer.weight", "F8_E4M3", rows, cols, w), f32_scalar("layer.weight_scale", scale),
                              u8_json("layer.comfy_quant", "{\"format\": \"float8_e4m3fn\"}")});
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  Result<LinearWeights> plain = read_linear(file.value(), "layer");
  ZT_REQUIRE_OK(plain);
  for (DType st : {DType::F32, DType::BF16, DType::F16}) {
    Result<EncodedLinear> enc = read_linear_encoded(file.value(), "layer", st);
    ZT_REQUIRE_OK(enc);
    Result<EncodedLinear> ref = encode_linear_weights(plain.value(), st);
    ZT_REQUIRE_OK(ref);
    ZT_CHECK(enc.value().storage == st);
    ZT_CHECK_EQ(enc.value().rotation_group, 0u);
    ZT_CHECK_EQ(enc.value().weight_bytes, ref.value().weight_bytes);
    const std::span<const std::byte> a = enc.value().weight_data();
    const std::span<const std::byte> b = ref.value().weight_data();
    ZT_REQUIRE_EQ(a.size(), b.size());
    ZT_CHECK(std::memcmp(a.data(), b.data(), a.size()) == 0);
  }
}

ZT_TEST(fp8_load, refusals) {
  const std::vector<std::uint8_t> w = {0x08, 0x10, 0x18, 0x20};
  const std::string cq = "{\"format\":\"float8_e4m3fn\"}";

  const auto no_scale = write_st("fp8_no_scale.safetensors", {fp8_weight("l.weight", "F8_E4M3", 2, 2, w), u8_json("l.comfy_quant", cq)});
  Result<SafetensorsFile> f1 = SafetensorsFile::open(no_scale);
  ZT_REQUIRE_OK(f1);
  ZT_CHECK_ERR(read_linear(f1.value(), "l"), Errc::Corrupt);

  const auto row_scale = write_st("fp8_row_scale.safetensors",
                                  {fp8_weight("l.weight", "F8_E4M3", 2, 2, w), f32_vec("l.weight_scale", {0.5f, 0.25f}), u8_json("l.comfy_quant", cq)});
  Result<SafetensorsFile> f2 = SafetensorsFile::open(row_scale);
  ZT_REQUIRE_OK(f2);
  ZT_CHECK_ERR(read_linear(f2.value(), "l"), Errc::InvalidArgument);

  const auto no_record = write_st("fp8_no_record.safetensors", {fp8_weight("l.weight", "F8_E4M3", 2, 2, w), f32_scalar("l.weight_scale", 0.5f)});
  Result<SafetensorsFile> f3 = SafetensorsFile::open(no_record);
  ZT_REQUIRE_OK(f3);
  ZT_CHECK_ERR(read_linear(f3.value(), "l"), Errc::Unsupported);

  const auto mismatch = write_st("fp8_mismatch.safetensors",
                                 {fp8_weight("l.weight", "F8_E4M3", 2, 2, w), f32_scalar("l.weight_scale", 0.5f),
                                  u8_json("l.comfy_quant", "{\"format\":\"float8_e5m2\"}")});
  Result<SafetensorsFile> f4 = SafetensorsFile::open(mismatch);
  ZT_REQUIRE_OK(f4);
  ZT_CHECK_ERR(read_linear(f4.value(), "l"), Errc::InvalidArgument);

  const auto bad_json = write_st("fp8_bad_json.safetensors",
                                 {fp8_weight("l.weight", "F8_E4M3", 2, 2, w), f32_scalar("l.weight_scale", 0.5f), u8_json("l.comfy_quant", "{not json")});
  Result<SafetensorsFile> f5 = SafetensorsFile::open(bad_json);
  ZT_REQUIRE_OK(f5);
  ZT_CHECK_ERR(read_linear(f5.value(), "l"), Errc::Corrupt);

  const auto good = write_st("fp8_good.safetensors", {fp8_weight("l.weight", "F8_E4M3", 2, 2, w), f32_scalar("l.weight_scale", 0.5f), u8_json("l.comfy_quant", cq)});
  Result<SafetensorsFile> f6 = SafetensorsFile::open(good);
  ZT_REQUIRE_OK(f6);
  ZT_CHECK_ERR(read_linear_quantized(f6.value(), "l"), Errc::Unsupported);  // FP8 has no device-decode view
}

ZT_TEST(fp8_load, real_sulphur) {
  std::filesystem::path path;
  if (const char* env = std::getenv("ZETHUS_SULPHUR_FP8")) {
    path = env;
  } else {
#ifdef ZETHUS_REPO_ROOT_DIR
    path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/sulphur/sulphur_dev_fp8mixed.safetensors";
#else
    path = "ckpts/sulphur/sulphur_dev_fp8mixed.safetensors";
#endif
  }
  if (!std::filesystem::exists(path)) ZT_SKIP("the sulphur fp8 checkpoint is not at " + path.string());
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  const std::string stem = "model.diffusion_model.transformer_blocks.10.attn1.to_k";
  const TensorInfo* wi = file.value().index().find(stem + ".weight");
  ZT_REQUIRE(wi != nullptr);
  ZT_CHECK(wi->dtype == DType::F8E4M3);
  const TensorInfo* si = file.value().index().find(stem + ".weight_scale");
  ZT_REQUIRE(si != nullptr);
  Result<std::span<const std::byte>> sb = file.value().tensor_bytes(*si);
  ZT_REQUIRE_OK(sb);
  ZT_REQUIRE_EQ(sb.value().size(), sizeof(float));
  float scale = 0.0f;
  std::memcpy(&scale, sb.value().data(), sizeof scale);
  Result<std::span<const std::byte>> wb = file.value().tensor_bytes(*wi);
  ZT_REQUIRE_OK(wb);
  const auto* raw = reinterpret_cast<const std::uint8_t*>(wb.value().data());

  Result<LinearWeights> lw = read_linear(file.value(), stem);
  ZT_REQUIRE_OK(lw);
  ZT_CHECK_EQ(lw.value().rotation_group, 0u);
  ZT_REQUIRE_EQ(lw.value().weight.size(), static_cast<std::size_t>(wi->element_count));
  std::size_t mismatches = 0;
  bool all_finite = true;
  for (std::size_t i = 0; i < lw.value().weight.size(); ++i) {
    if (!same_float(lw.value().weight[i], oracle_e4m3(raw[i]) * scale)) ++mismatches;
    if (!std::isfinite(lw.value().weight[i])) all_finite = false;
  }
  ZT_CHECK_EQ(mismatches, 0u);
  ZT_CHECK(all_finite);
}