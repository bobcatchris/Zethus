// The LoRA fixture emitter (Z-173's probes, Z-174's math): it prints one JSON document to stdout that a host-side probe
// can read, so the Python side never re-derives the adapter arithmetic — the numbers in the fixture are this library's
// own outputs for inputs it also prints, and the probe's job is to check its own arithmetic against them.
//
// What it carries:
//   schema  the adapter descriptor a job carries (path, rank, alpha, strength), its limits, and the capability block a
//           family's manifest sidecar declares (Z-175's lora_compatible, supported_ranks, strength range, stack limit)
//   math    four cases - bf16, int8 per row, fp8 E4M3 and an int8 base written back as int8 - with the base, the
//           adapter's two factors, the factor, and what this library computes for them, plus the quantization it chose
//
// Regenerate with:  lora_fixture.exe > native/tests/data/lora_fixture.json
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "zethus/core/lora_adapter.hpp"
#include "zethus/models/adapters.hpp"

namespace {

using zethus::lora::Adapter;
using zethus::lora::Matrix;
using zethus::lora::Storage;

std::string quote(const std::string& text) { return "\"" + text + "\""; }

// %.17g round-trips every float32 exactly and keeps the file readable, which is what a probe needs: the value it parses
// is the value this program computed, not a decimal approximation of it.
std::string number(double value) {
  char buffer[40];
  std::snprintf(buffer, sizeof buffer, "%.17g", value);
  return buffer;
}

std::string floats(const std::vector<float>& values) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out += ",";
    out += number(values[i]);
  }
  return out + "]";
}

std::string ints(const std::vector<int>& values) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out += ",";
    out += std::to_string(values[i]);
  }
  return out + "]";
}

std::string uints(const std::vector<unsigned>& values) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out += ",";
    out += std::to_string(values[i]);
  }
  return out + "]";
}

std::string hex_bytes(const std::vector<std::uint8_t>& values) {
  static const char* digits = "0123456789abcdef";
  std::string out;
  for (const std::uint8_t value : values) {
    out += digits[value >> 4];
    out += digits[value & 0x0f];
  }
  return out;
}

const char* storage_name(Storage storage) {
  switch (storage) {
    case Storage::F32:
      return "f32";
    case Storage::Bf16:
      return "bf16";
    case Storage::Int8:
      return "int8";
    case Storage::Fp8E4M3:
      return "fp8_e4m3";
  }
  return "?";
}

// A deterministic stream: the fixture is the same document on every run and on every machine, because a probe that
// pins its own expectations cannot also tolerate a fixture that moves.
struct Rng {
  std::uint64_t state;
  explicit Rng(std::uint64_t seed) : state(seed * 6364136223846793005ull + 1442695040888963407ull) {}
  std::uint32_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<std::uint32_t>(state >> 32);
  }
  float symmetric() { return static_cast<float>(static_cast<std::int32_t>(next() % 20001u) - 10000) / 10000.0f; }
};

Matrix make_matrix(std::int64_t rows, std::int64_t cols, Rng& rng, float spread) {
  Matrix m;
  m.rows = rows;
  m.cols = cols;
  m.values.resize(static_cast<std::size_t>(rows * cols));
  for (float& value : m.values) value = rng.symmetric() * spread;
  return m;
}

Adapter make_adapter(std::int64_t out, std::int64_t in, std::int64_t rank, double alpha, double strength, Rng& rng) {
  Adapter adapter;
  adapter.rank = rank;
  adapter.alpha = alpha;
  adapter.strength = strength;
  adapter.a = make_matrix(rank, in, rng, 0.2f);
  adapter.b = make_matrix(out, rank, rng, 0.2f);
  return adapter;
}

struct Case {
  std::string name;
  Storage storage;
  std::int64_t rows{4};
  std::int64_t cols{6};
  std::int64_t rank{2};
  double alpha{4.0};
  double strength{1.0};
};

int emit_case(std::string& out, const Case& c, std::uint64_t seed, bool int8_write_back) {
  Rng rng(seed);
  Matrix target = make_matrix(c.rows, c.cols, rng, 1.5f);  // mutable: the bf16 case rewrites it to its own decode
  const Adapter adapter = make_adapter(c.rows, c.cols, c.rank, c.alpha, c.strength, rng);
  auto factor = zethus::lora::peft_factor(adapter);
  if (!factor) return 1;

  // The base in its storage, and the values it decodes to.
  std::vector<std::uint8_t> storage;
  std::vector<float> row_scales;
  float tensor_scale = 1.0f;
  std::vector<int> quantized;  // int8 cases, as integers
  std::vector<unsigned> fp8;   // fp8 cases, as byte values
  std::vector<unsigned> bf16;  // bf16 cases, as the 16-bit patterns
  if (c.storage == Storage::Bf16) {
    for (float& value : target.values) {
      // keep the base exactly representable in bf16, so the fixture's base and its decode agree bit for bit
      const std::uint16_t bits = zethus::lora::f32_to_bf16(value);
      bf16.push_back(bits);
      value = zethus::lora::bf16_to_f32(bits);
    }
    storage.resize(bf16.size() * 2);
    for (std::size_t i = 0; i < bf16.size(); ++i) {
      storage[i * 2] = static_cast<std::uint8_t>(bf16[i] & 0xff);
      storage[i * 2 + 1] = static_cast<std::uint8_t>(bf16[i] >> 8);
    }
  } else if (c.storage == Storage::Int8) {
    std::vector<std::int8_t> encoded;
    auto encoded_result = zethus::lora::encode_int8(target, row_scales);
    if (!encoded_result) return 1;
    encoded = encoded_result.value();
    for (const std::int8_t value : encoded) quantized.push_back(value);
    storage.assign(reinterpret_cast<const std::uint8_t*>(encoded.data()),
                   reinterpret_cast<const std::uint8_t*>(encoded.data()) + encoded.size());
  } else if (c.storage == Storage::Fp8E4M3) {
    float peak = 0.0f;
    for (const float value : target.values) peak = std::max(peak, std::fabs(value));
    tensor_scale = peak > 0.0f ? peak / 448.0f : 1.0f;
    for (const float value : target.values) fp8.push_back(zethus::lora::f32_to_e4m3(value / tensor_scale));
    storage.resize(fp8.size());
    for (std::size_t i = 0; i < fp8.size(); ++i) storage[i] = static_cast<std::uint8_t>(fp8[i]);
  } else {
    storage.resize(target.values.size() * sizeof(float));
    std::memcpy(storage.data(), target.values.data(), storage.size());
  }

  auto base = zethus::lora::decode(storage.data(), c.rows, c.cols, c.storage, row_scales, tensor_scale);
  if (!base) return 1;
  auto patched = zethus::lora::apply(base.value(), adapter);
  if (!patched) return 1;

  out += "{";
  out += "\"name\":" + quote(c.name);
  out += ",\"storage\":" + quote(storage_name(c.storage));
  out += ",\"rows\":" + std::to_string(c.rows) + ",\"cols\":" + std::to_string(c.cols);
  out += ",\"rank\":" + std::to_string(c.rank);
  out += ",\"alpha\":" + number(c.alpha) + ",\"strength\":" + number(c.strength);
  out += ",\"factor\":" + number(factor.value());
  out += ",\"base_storage_hex\":" + quote(hex_bytes(storage));
  if (!row_scales.empty()) out += ",\"base_row_scales\":" + floats(row_scales);
  if (c.storage == Storage::Fp8E4M3) out += ",\"base_tensor_scale\":" + number(tensor_scale);
  if (!quantized.empty()) out += ",\"base_int8\":" + ints(quantized);
  if (!fp8.empty()) out += ",\"base_fp8_e4m3\":" + uints(fp8);
  if (!bf16.empty()) out += ",\"base_bf16_bits\":" + uints(bf16);
  out += ",\"base_decoded\":" + floats(base.value().values);
  out += ",\"adapter_a\":" + floats(adapter.a.values);
  out += ",\"adapter_b\":" + floats(adapter.b.values);
  out += ",\"expected\":" + floats(patched.value().values);
  if (int8_write_back) {
    std::vector<float> scales;
    auto encoded = zethus::lora::encode_int8(patched.value(), scales);
    if (!encoded) return 1;
    std::vector<int> as_ints;
    for (const std::int8_t value : encoded.value()) as_ints.push_back(value);
    out += ",\"written_int8\":" + ints(as_ints);
    out += ",\"written_row_scales\":" + floats(scales);
  } else {
    auto encoded = zethus::lora::encode_bf16(patched.value());
    if (!encoded) return 1;
    std::vector<unsigned> bits;
    for (const std::uint16_t value : encoded.value()) bits.push_back(value);
    out += ",\"written_bf16_bits\":" + uints(bits);
  }
  out += "}";
  return 0;
}

}  // namespace

int main() {
  std::string out = "{\n";

  // The descriptor a job carries, its limits, and the capability block a family's manifest sidecar declares.
  // The numbers come from zethus/models/adapters.hpp, which is where the core judges a descriptor: printing them by hand
  // here would make the fixture a second place the limits are written down (Cursor's Z-175 note (c)).
  const std::uint32_t rank_max = zethus::models::kAdapterRankMax;
  const double alpha_max = zethus::models::kAdapterAlphaMax;
  const double strength_min = zethus::models::kGatewayAdapterStrengthMin;
  const double strength_max = zethus::models::kGatewayAdapterStrengthMax;
  const std::uint32_t max_stack = zethus::models::kGatewayMaxAdapters;
  out += "  \"schema\": {\n";
  out += "    \"adapter\": {\"path\": \"string\", \"rank\": \"int (1.." + std::to_string(rank_max) +
         ")\", \"alpha\": \"float (0.." + number(alpha_max) + ")\", \"strength\": \"float (" +
         number(strength_min) + ".." + number(strength_max) + ")\"},\n";
  out += "    \"family_capability\": {\"lora_compatible\": \"bool\", \"supported_ranks\": \"array<int>\", "
         "\"strength_range\": \"[min, max]\", \"max_stack\": \"int\"},\n";
  // The descriptor's fallbacks (Argon's 2026-10-31 ruling, item 2): a zero means "take the adapter file's own value".
  out += "    \"descriptor_fallbacks\": {\"rank\": \"0 takes the adapter file's rank\", "
         "\"alpha\": \"0 takes the adapter file's alpha, or 1.0 when the file states none\"},\n";
  out += "    \"strength_range\": [" + number(strength_min) + ", " + number(strength_max) + "],\n";
  out += "    \"max_stack\": " + std::to_string(max_stack) + ",\n";
  out += "    \"rank_range\": [1, " + std::to_string(rank_max) + "]\n";
  out += "  },\n";

  out += "  \"math\": [\n";
  const Case cases[] = {
      {"bf16 base, strength 1", Storage::Bf16, 4, 6, 2, 4.0, 1.0},
      {"int8 base with a scale per row, strength 0.75", Storage::Int8, 4, 6, 2, 8.0, 0.75},
      {"fp8 E4M3 base with a tensor scale, strength -0.5", Storage::Fp8E4M3, 4, 6, 3, 16.0, -0.5},
      {"int8 base written back as int8, strength 1.25", Storage::Int8, 4, 6, 2, 4.0, 1.25},
  };
  const bool write_back_int8[] = {false, false, false, true};
  for (std::size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    if (i != 0) out += ",\n";
    out += "    ";
    const std::uint64_t seed = 100 + i;
    if (emit_case(out, cases[i], seed, write_back_int8[i]) != 0) {
      std::fprintf(stderr, "lora_fixture: case %zu could not be computed\n", i);
      return 1;
    }
  }
  out += "\n  ]\n}\n";
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}
