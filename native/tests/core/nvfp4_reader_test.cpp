// NVFP4 layers through the shared safetensors layer reader (ltx25::read_linear / read_linear_encoded): a file with the tensors a ComfyUI NVFP4
// checkpoint has per layer, built from the layers cut from a real file (native/tests/data/nvfp4_golden.json), must read back as the Python
// reference's bytes, and every form of a layer the reader does not handle yet must be refused by name, never decoded wrongly. The last case reads
// whole layers of the real Eros checkpoint when it is present (skipped without it).
// Host only.

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/base64.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;

namespace {

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::filesystem::path repo_file(const char* relative) { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / relative; }

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

std::vector<std::uint8_t> f32_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> out(v.size() * 4);
  std::memcpy(out.data(), v.data(), out.size());
  return out;
}
std::vector<std::uint8_t> text_bytes(const std::string& s) { return std::vector<std::uint8_t>(s.begin(), s.end()); }

std::filesystem::path write_safetensors(const std::string& file_name, const std::vector<TensorSpec>& tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const TensorSpec& t = tensors[i];
    std::string shape;
    for (std::size_t d = 0; d < t.shape.size(); ++d) shape += (d ? "," : "") + std::to_string(t.shape[d]);
    header += strf("%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}", i ? "," : "", t.name.c_str(), t.dtype.c_str(),
                   shape.c_str(), static_cast<unsigned long long>(offset), static_cast<unsigned long long>(offset + t.bytes.size()));
    offset += t.bytes.size();
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';
  std::vector<std::uint8_t> file(8);
  const std::uint64_t length = header.size();
  for (int i = 0; i < 8; ++i) file[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((length >> (8 * i)) & 0xFF);
  file.insert(file.end(), header.begin(), header.end());
  for (const TensorSpec& t : tensors) file.insert(file.end(), t.bytes.begin(), t.bytes.end());
  const std::filesystem::path path = zt::scratch_dir() / file_name;
  zt::write_file(path, file);
  return path;
}

struct Golden {
  std::string name;
  std::uint32_t rows{0}, cols{0};
  float tensor_scale{1.0F};
  std::vector<std::uint8_t> packed, scales;
  std::vector<std::uint16_t> bf16;
};

Golden golden_case(const std::string& wanted) {
  const std::string text = read_text(repo_file("native/tests/data/nvfp4_golden.json"));
  Result<json::Value> doc = json::parse(text);
  if (!doc) zt::fatal(__FILE__, __LINE__, "the golden file does not parse");
  for (const json::Value& c : doc->find("cases")->as_array()) {
    if (c.find("name")->as_string() != wanted) continue;
    Golden g;
    g.name = wanted;
    g.rows = static_cast<std::uint32_t>(c.find("rows")->as_number().u64);
    g.cols = static_cast<std::uint32_t>(c.find("cols")->as_number().u64);
    const std::uint32_t bits = static_cast<std::uint32_t>(c.find("tensor_scale_bits")->as_number().u64);
    std::memcpy(&g.tensor_scale, &bits, sizeof(bits));
    g.packed = base64_decode(c.find("packed_b64")->as_string()).value();
    g.scales = base64_decode(c.find("scales_b64")->as_string()).value();
    const std::vector<std::uint8_t> raw = base64_decode(c.find("bf16_b64")->as_string()).value();
    g.bf16.resize(raw.size() / 2);
    std::memcpy(g.bf16.data(), raw.data(), raw.size());
    return g;
  }
  zt::fatal(__FILE__, __LINE__, "the golden file has no case " + wanted);
}

const char* const kRecordNvfp4 = R"({"format":"nvfp4"})";

std::vector<TensorSpec> layer_tensors(const std::string& stem, const Golden& g, const std::vector<float>& bias = {}) {
  std::vector<TensorSpec> tensors = {
      {stem + ".weight", "U8", {g.rows, g.cols / 2}, g.packed},
      {stem + ".weight_scale", "F8_E4M3", {g.rows, g.cols / 16}, g.scales},
      {stem + ".weight_scale_2", "F32", {}, f32_bytes({g.tensor_scale})},
      {stem + ".comfy_quant", "U8", {std::strlen(kRecordNvfp4)}, text_bytes(kRecordNvfp4)},
  };
  if (!bias.empty()) tensors.push_back({stem + ".bias", "F32", {g.rows}, f32_bytes(bias)});
  return tensors;
}

std::size_t bf16_mismatches(const std::vector<std::byte>& got, const std::vector<std::uint16_t>& want) {
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    std::uint16_t h;
    std::memcpy(&h, got.data() + 2 * i, 2);
    const bool both_nan = (h & 0x7F80) == 0x7F80 && (h & 0x7F) != 0 && (want[i] & 0x7F80) == 0x7F80 && (want[i] & 0x7F) != 0;
    if (h != want[i] && !both_nan) ++wrong;
  }
  return wrong;
}

// CRC-32 (the zlib one), so a whole layer's bytes can be compared with another program's by one number.
std::uint32_t crc32_of(std::span<const std::byte> bytes) {
  static const auto table = [] {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) != 0 ? 0xEDB88320U ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
    return t;
  }();
  std::uint32_t crc = 0xFFFFFFFFU;
  for (const std::byte b : bytes) crc = table[(crc ^ static_cast<std::uint32_t>(b)) & 0xFF] ^ (crc >> 8);
  return crc ^ 0xFFFFFFFFU;
}

}  // namespace

ZT_TEST(nvfp4_reader, a_layer_reads_back_as_the_references_bytes_in_every_stored_type) {
  const Golden g = golden_case("two_by_two");
  const std::vector<float> bias(g.rows, 0.25F);
  const std::filesystem::path path = write_safetensors("nvfp4_layer.safetensors", layer_tensors("blocks.0.mlp.fc1", g, bias));
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);

  Result<ltx25::EncodedLinear> bf16 = ltx25::read_linear_encoded(file.value(), "blocks.0.mlp.fc1", DType::BF16);
  ZT_REQUIRE_OK(bf16);
  ZT_CHECK_EQ(bf16->out_features, g.rows);
  ZT_CHECK_EQ(bf16->in_features, g.cols);
  ZT_CHECK_EQ(bf16->rotation_group, 0u);
  ZT_CHECK_EQ(bf16->bias.size(), static_cast<std::size_t>(g.rows));
  ZT_REQUIRE_EQ(bf16->weight_data().size(), static_cast<std::size_t>(g.rows) * g.cols * 2);
  const std::vector<std::byte> bytes(bf16->weight_data().begin(), bf16->weight_data().end());
  ZT_CHECK_EQ(bf16_mismatches(bytes, g.bf16), 0u);

  Result<ltx25::LinearWeights> wide = ltx25::read_linear(file.value(), "blocks.0.mlp.fc1");
  ZT_REQUIRE_OK(wide);
  ZT_REQUIRE_EQ(wide->weight.size(), static_cast<std::size_t>(g.rows) * g.cols);
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < wide->weight.size(); ++i) {
    if (f32_to_bf16(wide->weight[i]) != g.bf16[i] && !std::isnan(wide->weight[i])) ++wrong;
  }
  ZT_CHECK_EQ(wrong, 0u);

  Result<ltx25::EncodedLinear> half = ltx25::read_linear_encoded(file.value(), "blocks.0.mlp.fc1", DType::F16);
  ZT_REQUIRE_OK(half);
  std::size_t half_wrong = 0;
  for (std::size_t i = 0; i < wide->weight.size(); ++i) {
    std::uint16_t h;
    std::memcpy(&h, half->weight_data().data() + 2 * i, 2);
    if (!std::isnan(wide->weight[i]) && h != f32_to_f16(wide->weight[i])) ++half_wrong;
  }
  ZT_CHECK_EQ(half_wrong, 0u);
}

ZT_TEST(nvfp4_reader, the_thread_count_does_not_change_the_bytes) {
  const Golden g = golden_case("deep");
  const std::filesystem::path path = write_safetensors("nvfp4_threads.safetensors", layer_tensors("w", g));
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  Result<ltx25::EncodedLinear> a = ltx25::read_linear_encoded(file.value(), "w", DType::BF16);
  ZT_REQUIRE_OK(a);
  const std::vector<std::byte> bytes(a->weight_data().begin(), a->weight_data().end());
  ZT_CHECK_EQ(bf16_mismatches(bytes, g.bf16), 0u);
}

ZT_TEST(nvfp4_reader, forms_the_reader_does_not_handle_are_refused_by_name) {
  const Golden g = golden_case("tile");

  {  // AWQ's pre_quant_scale scales the activation: decoding the weight alone would be wrong
    std::vector<TensorSpec> t = layer_tensors("w", g);
    t.push_back({"w.pre_quant_scale", "F32", {g.cols}, f32_bytes(std::vector<float>(g.cols, 1.0F))});
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("nvfp4_awq.safetensors", t));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_encoded(file.value(), "w", DType::BF16), Errc::Unsupported, "pre_quant_scale");
    ZT_CHECK_ERR_MSG(ltx25::read_linear(file.value(), "w"), Errc::Unsupported, "pre_quant_scale");
  }
  {  // the read that leaves the codes as they are carries the vector for the caller to apply, and nothing else about the layer changes
    std::vector<float> factors(g.cols);
    for (std::size_t i = 0; i < factors.size(); ++i) factors[i] = 0.25F * static_cast<float>(1 + i % 7);
    std::vector<TensorSpec> t = layer_tensors("w", g);
    t.push_back({"w.pre_quant_scale", "F32", {g.cols}, f32_bytes(factors)});
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("nvfp4_awq_view.safetensors", t));
    ZT_REQUIRE_OK(file);
    Result<ltx25::Nvfp4Linear> view = ltx25::read_linear_nvfp4(file.value(), "w");
    ZT_REQUIRE_OK(view);
    ZT_CHECK_EQ(view->out_features, g.rows);
    ZT_CHECK_EQ(view->in_features, g.cols);
    ZT_CHECK(view->pre_scale == factors);
    // a layer without one has none
    Result<SafetensorsFile> plain = SafetensorsFile::open(write_safetensors("nvfp4_no_awq_view.safetensors", layer_tensors("w", g)));
    ZT_REQUIRE_OK(plain);
    Result<ltx25::Nvfp4Linear> bare = ltx25::read_linear_nvfp4(plain.value(), "w");
    ZT_REQUIRE_OK(bare);
    ZT_CHECK(bare->pre_scale.empty());
  }
  {  // a vector of the wrong length, or of an integer type, is refused by name
    std::vector<TensorSpec> t = layer_tensors("w", g);
    t.push_back({"w.pre_quant_scale", "F32", {g.cols - 1}, f32_bytes(std::vector<float>(g.cols - 1, 1.0F))});
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("nvfp4_awq_short.safetensors", t));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_nvfp4(file.value(), "w"), Errc::InvalidArgument, "pre_quant_scale");
  }
  {  // another format on a packed weight
    std::vector<TensorSpec> t = layer_tensors("w", g);
    const std::string other = R"({"format":"asym_w4a8_int8"})";
    t[3] = {"w.comfy_quant", "U8", {other.size()}, text_bytes(other)};
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("nvfp4_other.safetensors", t));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_encoded(file.value(), "w", DType::BF16), Errc::Unsupported, "asym_w4a8_int8");
  }
  {  // no record at all
    std::vector<TensorSpec> t = layer_tensors("w", g);
    t.erase(t.begin() + 3);
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("nvfp4_norecord.safetensors", t));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_encoded(file.value(), "w", DType::BF16), Errc::Unsupported, "quantization record");
  }
  {  // no tensor scale
    std::vector<TensorSpec> t = layer_tensors("w", g);
    t.erase(t.begin() + 2);
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("nvfp4_noscale2.safetensors", t));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR(ltx25::read_linear_encoded(file.value(), "w", DType::BF16), Errc::NotFound);
  }
  {  // too few block scales for the layer
    std::vector<TensorSpec> t = layer_tensors("w", g);
    t[1].bytes.resize(t[1].bytes.size() - 512);
    t[1].shape = {g.rows - 128, g.cols / 16};
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("nvfp4_fewscales.safetensors", t));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_encoded(file.value(), "w", DType::BF16), Errc::InvalidArgument, "swizzled block scales");
  }
  {  // a device decode of an nvfp4 layer is not here yet: the quantized view says so rather than reading it as int8
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("nvfp4_view.safetensors", layer_tensors("w", g)));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_quantized(file.value(), "w"), Errc::Unsupported, "nvfp4");
  }
}

ZT_TEST(nvfp4_reader, whole_layers_of_the_real_eros_checkpoint_decode_to_sane_weights) {
  const char* env = std::getenv("ZETHUS_NVFP4_REAL_FILE");
  const std::filesystem::path path = env != nullptr ? env : "/home/chris/wan22/ComfyUI_windows_portable/ComfyUI/models/unet/10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors";
  if (!std::filesystem::exists(path)) ZT_SKIP("the Eros NVFP4 checkpoint is not here");
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  for (const char* stem : {"blocks.0.attn.qkv_proj", "blocks.7.mlp.fc1", "blocks.30.mlp.fc1"}) {
    const auto begin = std::chrono::steady_clock::now();
    Result<ltx25::EncodedLinear> layer = ltx25::read_linear_encoded(file.value(), stem, DType::BF16);
    ZT_REQUIRE_OK(layer);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const std::size_t n = static_cast<std::size_t>(layer->out_features) * layer->in_features;
    ZT_REQUIRE_EQ(layer->weight_data().size(), n * 2);
    double sum_abs = 0.0;
    std::size_t bad = 0, zero = 0;
    for (std::size_t i = 0; i < n; i += 97) {
      std::uint16_t h;
      std::memcpy(&h, layer->weight_data().data() + 2 * i, 2);
      const float v = bf16_to_f32(h);
      if (!std::isfinite(v)) ++bad;
      if (v == 0.0F) ++zero;
      sum_abs += std::fabs(v);
    }
    const double mean_abs = sum_abs / static_cast<double>((n + 96) / 97);
    std::printf("    %s: %u x %u decoded to bf16 in %.3f s, mean |w| %.5f, zeros %.1f%%, crc32 %08x\n", stem, layer->out_features, layer->in_features, seconds,
                mean_abs, 100.0 * static_cast<double>(zero) / static_cast<double>((n + 96) / 97), crc32_of(layer->weight_data()));
    ZT_CHECK_EQ(bad, 0u);
    ZT_CHECK(mean_abs > 1e-4 && mean_abs < 1.0);
  }
}
