// W4A8 layers through the shared safetensors layer reader (ltx25::read_linear_w4a8 / read_linear_encoded / read_linear): a file with the tensors a ComfyUI
// W4A8 checkpoint has per layer, built from the layers cut from a real file (native/tests/data/w4a8_golden.json), must read back as the Python reference's
// int8 rows in every form (the indices left as they are for a device, the rows as a ConvRot layer's weight in float32, bfloat16 and float16), and every form
// of a layer the reader does not handle must be refused by name, never decoded wrongly. The last cases read whole layers of the real Ref2VA checkpoint when it
// is present (skipped without it).
// Host only.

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
#include "zethus/formats/w4a8.hpp"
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

std::string json_escaped(const std::string& s) {
  std::string out;
  for (const char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out;
}

std::filesystem::path write_safetensors(const std::string& file_name, const std::vector<TensorSpec>& tensors,
                                        const std::vector<std::pair<std::string, std::string>>& metadata = {}) {
  std::string header = "{";
  if (!metadata.empty()) {
    header += "\"__metadata__\":{";
    for (std::size_t i = 0; i < metadata.size(); ++i) {
      header += strf("%s\"%s\":\"%s\"", i ? "," : "", metadata[i].first.c_str(), json_escaped(metadata[i].second).c_str());
    }
    header += "}";
  }
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const TensorSpec& t = tensors[i];
    std::string shape;
    for (std::size_t d = 0; d < t.shape.size(); ++d) shape += (d ? "," : "") + std::to_string(t.shape[d]);
    header += strf("%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}", (i || !metadata.empty()) ? "," : "", t.name.c_str(), t.dtype.c_str(),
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
  std::vector<float> codebook;
  std::vector<std::uint8_t> packed, scales;
  std::vector<std::int8_t> rows_int8;  // the Python reference's decode
};

Golden golden_case(const std::string& wanted) {
  const std::string text = read_text(repo_file("native/tests/data/w4a8_golden.json"));
  Result<json::Value> doc = json::parse(text);
  if (!doc) zt::fatal(__FILE__, __LINE__, "the golden file does not parse");
  for (const json::Value& c : doc->find("cases")->as_array()) {
    if (c.find("name")->as_string() != wanted) continue;
    Golden g;
    g.name = wanted;
    g.rows = static_cast<std::uint32_t>(c.find("rows")->as_number().u64);
    g.cols = static_cast<std::uint32_t>(c.find("cols")->as_number().u64);
    const std::vector<std::uint8_t> book = base64_decode(c.find("codebook_b64")->as_string()).value();
    g.codebook.resize(book.size() / 4);
    std::memcpy(g.codebook.data(), book.data(), book.size());
    g.packed = base64_decode(c.find("packed_b64")->as_string()).value();
    g.scales = base64_decode(c.find("scales_b64")->as_string()).value();
    const std::vector<std::uint8_t> raw = base64_decode(c.find("int8_b64")->as_string()).value();
    g.rows_int8.resize(raw.size());
    std::memcpy(g.rows_int8.data(), raw.data(), raw.size());
    return g;
  }
  zt::fatal(__FILE__, __LINE__, "the golden file has no case " + wanted);
}

std::uint32_t rotation_of(const Golden& g) { return g.cols % 256 == 0 ? 256u : 64u; }

std::string record_for(const Golden& g) {
  return strf(R"({"format": "asym_w4a8_int8", "group_size": 16, "convrot": true, "convrot_groupsize": %u})", rotation_of(g));
}

std::vector<float> channel_scales(std::uint32_t rows) {
  std::vector<float> s(rows);
  for (std::uint32_t r = 0; r < rows; ++r) s[r] = 0.0015F * static_cast<float>(1 + r % 9);
  return s;
}

std::vector<TensorSpec> layer_tensors(const std::string& stem, const Golden& g, const std::vector<float>& bias = {}) {
  const std::string record = record_for(g);
  std::vector<TensorSpec> tensors = {
      {stem + ".weight", "I8", {g.rows, g.cols / 2}, g.packed},
      {stem + ".weight_codebook", "F32", {16}, f32_bytes(g.codebook)},
      {stem + ".weight_s_rel", "F8_E4M3", {g.rows, g.cols / 16}, g.scales},
      {stem + ".weight_s_channel", "F32", {g.rows}, f32_bytes(channel_scales(g.rows))},
      {stem + ".comfy_quant", "U8", {record.size()}, text_bytes(record)},
  };
  if (!bias.empty()) tensors.push_back({stem + ".bias", "F32", {g.rows}, f32_bytes(bias)});
  return tensors;
}

// float32(q) * float32(channel scale), the weight an int8 ConvRot layer is.
float weight_of(const Golden& g, std::size_t index) {
  const std::vector<float> s = channel_scales(g.rows);
  return static_cast<float>(g.rows_int8[index]) * s[index / g.cols];
}

}  // namespace

ZT_TEST(w4a8_reader, a_layer_reads_back_with_its_indices_left_as_they_are) {
  for (const char* name : {"qkv_cut", "fc2_cut", "ties", "saturation", "random"}) {
    const Golden g = golden_case(name);
    const std::vector<float> bias(g.rows, 0.25F);
    const std::filesystem::path path = write_safetensors("w4a8_view.safetensors", layer_tensors("blocks.0.attn.qkv_proj", g, bias));
    Result<SafetensorsFile> file = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(file);
    Result<ltx25::W4a8Linear> view = ltx25::read_linear_w4a8(file.value(), "blocks.0.attn.qkv_proj");
    ZT_REQUIRE_OK(view);
    ZT_CHECK_EQ(view->out_features, g.rows);
    ZT_CHECK_EQ(view->in_features, g.cols);
    ZT_CHECK_EQ(view->rotation_group, rotation_of(g));
    ZT_REQUIRE_EQ(view->packed.size(), g.packed.size());
    ZT_CHECK(std::memcmp(view->packed.data(), g.packed.data(), g.packed.size()) == 0);
    ZT_REQUIRE_EQ(view->scales.size(), g.scales.size());
    ZT_CHECK(std::memcmp(view->scales.data(), g.scales.data(), g.scales.size()) == 0);
    ZT_CHECK(view->codebook == g.codebook);
    ZT_CHECK(view->channel_scale == channel_scales(g.rows));
    ZT_CHECK(view->bias == bias);
    // and the host's decode of exactly those views is the Python reference's rows
    w4a8::Layer layer;
    layer.out_features = view->out_features;
    layer.in_features = view->in_features;
    layer.packed = view->packed;
    layer.scales = view->scales;
    layer.codebook = view->codebook;
    std::vector<std::int8_t> rows(static_cast<std::size_t>(g.rows) * g.cols);
    ZT_REQUIRE_OK(w4a8::decode_rows(layer, 0, g.rows, rows.data()));
    ZT_CHECK(rows == g.rows_int8);
  }
}

ZT_TEST(w4a8_reader, a_layer_reads_back_as_a_convrot_weight_in_every_stored_type) {
  for (const char* name : {"qkv_cut", "ties", "saturation"}) {
    const Golden g = golden_case(name);
    const std::vector<float> bias(g.rows, 0.5F);
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("w4a8_forms.safetensors", layer_tensors("w", g, bias)));
    ZT_REQUIRE_OK(file);
    const std::size_t n = static_cast<std::size_t>(g.rows) * g.cols;

    Result<ltx25::LinearWeights> wide = ltx25::read_linear(file.value(), "w");
    ZT_REQUIRE_OK(wide);
    ZT_CHECK_EQ(wide->out_features, g.rows);
    ZT_CHECK_EQ(wide->in_features, g.cols);
    ZT_CHECK_EQ(wide->rotation_group, rotation_of(g));
    ZT_CHECK(wide->bias == bias);
    ZT_REQUIRE_EQ(wide->weight.size(), n);
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (wide->weight[i] != weight_of(g, i)) ++wrong;
    }
    ZT_CHECK_EQ(wrong, 0u);

    Result<ltx25::EncodedLinear> bf16 = ltx25::read_linear_encoded(file.value(), "w", DType::BF16);
    ZT_REQUIRE_OK(bf16);
    ZT_CHECK_EQ(bf16->rotation_group, rotation_of(g));
    ZT_REQUIRE_EQ(bf16->weight_data().size(), n * 2);
    std::size_t bf16_wrong = 0;
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t h;
      std::memcpy(&h, bf16->weight_data().data() + 2 * i, 2);
      if (h != f32_to_bf16(weight_of(g, i))) ++bf16_wrong;
    }
    ZT_CHECK_EQ(bf16_wrong, 0u);

    Result<ltx25::EncodedLinear> half = ltx25::read_linear_encoded(file.value(), "w", DType::F16);
    ZT_REQUIRE_OK(half);
    std::size_t half_wrong = 0;
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t h;
      std::memcpy(&h, half->weight_data().data() + 2 * i, 2);
      if (h != f32_to_f16(weight_of(g, i))) ++half_wrong;
    }
    ZT_CHECK_EQ(half_wrong, 0u);
  }
}

ZT_TEST(w4a8_reader, forms_the_reader_does_not_handle_are_refused_by_name) {
  const Golden g = golden_case("ties");  // 24 x 128, a ConvRot group of 64
  const auto record_with = [&](const std::string& text) {
    std::vector<TensorSpec> t = layer_tensors("w", g);
    t[4] = {"w.comfy_quant", "U8", {text.size()}, text_bytes(text)};
    return t;
  };

  {  // a correction term the product would need: not applied anywhere, so the layer is not read
    std::vector<TensorSpec> t = layer_tensors("w", g);
    t.push_back({"w.weight_correction", "F32", {g.cols / 16, g.rows}, f32_bytes(std::vector<float>(static_cast<std::size_t>(g.cols / 16) * g.rows, 0.0F))});
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("w4a8_correction.safetensors", t));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(file.value(), "w"), Errc::Unsupported, "weight_correction");
    ZT_CHECK_ERR_MSG(ltx25::read_linear_encoded(file.value(), "w", DType::BF16), Errc::Unsupported, "weight_correction");
    ZT_CHECK_ERR_MSG(ltx25::read_linear(file.value(), "w"), Errc::Unsupported, "weight_correction");
  }
  {  // a group of another size
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors(
        "w4a8_group32.safetensors", record_with(R"({"format": "asym_w4a8_int8", "group_size": 32, "convrot": true, "convrot_groupsize": 64})")));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(file.value(), "w"), Errc::Unsupported, "group");
  }
  {  // explicit convrot: false is refused; absent convrot is accepted with the ConvRot default group (256)
    Result<SafetensorsFile> file =
        SafetensorsFile::open(write_safetensors("w4a8_norot.safetensors", record_with(R"({"format": "asym_w4a8_int8", "group_size": 16, "convrot": false})")));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(file.value(), "w"), Errc::Unsupported, "ConvRot");
    Result<SafetensorsFile> absent = SafetensorsFile::open(write_safetensors("w4a8_norot2.safetensors", record_with(R"({"format": "asym_w4a8_int8"})")));
    ZT_REQUIRE_OK(absent);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(absent.value(), "w"), Errc::InvalidArgument, "256");
    Result<SafetensorsFile> implicit64 =
        SafetensorsFile::open(write_safetensors("w4a8_implicit64.safetensors", record_with(R"({"format": "asym_w4a8_int8", "convrot_groupsize": 64})")));
    ZT_REQUIRE_OK(implicit64);
    ZT_REQUIRE_OK(ltx25::read_linear_w4a8(implicit64.value(), "w"));
  }
  {  // a rotation group the layer's width does not divide (128 columns, group 256)
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors(
        "w4a8_group256.safetensors", record_with(R"({"format": "asym_w4a8_int8", "group_size": 16, "convrot": true, "convrot_groupsize": 256})")));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(file.value(), "w"), Errc::InvalidArgument, "multiple");
  }
  {  // the tensors the layer is made of
    for (std::size_t drop : {1u, 2u, 3u}) {
      std::vector<TensorSpec> t = layer_tensors("w", g);
      t.erase(t.begin() + static_cast<std::ptrdiff_t>(drop));
      Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("w4a8_missing.safetensors", t));
      ZT_REQUIRE_OK(file);
      ZT_CHECK_ERR(ltx25::read_linear_w4a8(file.value(), "w"), Errc::NotFound);
      ZT_CHECK_ERR(ltx25::read_linear_encoded(file.value(), "w", DType::BF16), Errc::NotFound);
    }
    std::vector<TensorSpec> book = layer_tensors("w", g);
    book[1] = {"w.weight_codebook", "F32", {15}, f32_bytes(std::vector<float>(15, 1.0F))};
    Result<SafetensorsFile> short_book = SafetensorsFile::open(write_safetensors("w4a8_book15.safetensors", book));
    ZT_REQUIRE_OK(short_book);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(short_book.value(), "w"), Errc::InvalidArgument, "weight_codebook");

    std::vector<TensorSpec> shape = layer_tensors("w", g);
    shape[2].shape = {g.rows, g.cols / 16 + 1};
    shape[2].bytes.resize(static_cast<std::size_t>(g.rows) * (g.cols / 16 + 1));
    Result<SafetensorsFile> wide_scales = SafetensorsFile::open(write_safetensors("w4a8_widescales.safetensors", shape));
    ZT_REQUIRE_OK(wide_scales);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(wide_scales.value(), "w"), Errc::InvalidArgument, "weight_s_rel");

    std::vector<TensorSpec> kind = layer_tensors("w", g);
    kind[2].dtype = "U8";
    Result<SafetensorsFile> wrong_type = SafetensorsFile::open(write_safetensors("w4a8_u8scales.safetensors", kind));
    ZT_REQUIRE_OK(wrong_type);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(wrong_type.value(), "w"), Errc::InvalidArgument, "F8_E4M3");

    std::vector<TensorSpec> channel = layer_tensors("w", g);
    channel[3] = {"w.weight_s_channel", "F32", {g.rows - 1}, f32_bytes(std::vector<float>(g.rows - 1, 1.0F))};
    Result<SafetensorsFile> short_channel = SafetensorsFile::open(write_safetensors("w4a8_channel.safetensors", channel));
    ZT_REQUIRE_OK(short_channel);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(short_channel.value(), "w"), Errc::InvalidArgument, "weight_s_channel");
  }
  {  // the other readers name what the layer is instead of reading it as int8
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("w4a8_other_readers.safetensors", layer_tensors("w", g)));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_quantized(file.value(), "w"), Errc::Unsupported, "W4A8");
    ZT_CHECK_ERR_MSG(ltx25::read_linear_nvfp4(file.value(), "w"), Errc::Unsupported, "packed nvfp4");
  }
  {  // an int8 ConvRot layer is not a W4A8 one
    const std::string record = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 64})";
    std::vector<std::uint8_t> rows(static_cast<std::size_t>(g.rows) * g.cols, 1);
    std::vector<TensorSpec> t = {
        {"w.weight", "I8", {g.rows, g.cols}, rows},
        {"w.weight_scale", "F32", {g.rows, 1}, f32_bytes(std::vector<float>(g.rows, 0.01F))},
        {"w.comfy_quant", "U8", {record.size()}, text_bytes(record)},
    };
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("w4a8_int8_layer.safetensors", t));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(file.value(), "w"), Errc::Unsupported, "not a W4A8 layer");
    ZT_REQUIRE_OK(ltx25::read_linear_quantized(file.value(), "w"));
  }
  {  // a bf16 layer is not a W4A8 one either
    std::vector<TensorSpec> t = {{"w.weight", "BF16", {g.rows, g.cols}, std::vector<std::uint8_t>(static_cast<std::size_t>(g.rows) * g.cols * 2, 0)}};
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("w4a8_bf16_layer.safetensors", t));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(file.value(), "w"), Errc::Unsupported, "not a W4A8 layer");
  }
}

ZT_TEST(w4a8_reader, a_layer_with_no_record_of_its_own_is_named_by_the_files_quantization_metadata) {
  const Golden g = golden_case("random");
  // the FL2VA export: the layers have no comfy_quant tensor, the header says what each is
  std::vector<TensorSpec> tensors = layer_tensors("w", g);
  tensors.pop_back();  // the layer's own record
  const std::string metadata = strf(R"({"layers": {"other": {"format": "int8_tensorwise", "convrot": true}, "w": {"format": "asym_w4a8_int8", "group_size": 16, "convrot": true, "convrot_groupsize": %u}}})",
                                    rotation_of(g));
  Result<SafetensorsFile> named = SafetensorsFile::open(write_safetensors("w4a8_metadata.safetensors", tensors, {{"_quantization_metadata", metadata}}));
  ZT_REQUIRE_OK(named);
  Result<ltx25::W4a8Linear> view = ltx25::read_linear_w4a8(named.value(), "w");
  ZT_REQUIRE_OK(view);
  ZT_CHECK_EQ(view->out_features, g.rows);
  ZT_CHECK_EQ(view->in_features, g.cols);
  ZT_CHECK_EQ(view->rotation_group, rotation_of(g));
  // and the other forms of the layer read it too: the same weights as the file with the layer's own record
  Result<SafetensorsFile> own = SafetensorsFile::open(write_safetensors("w4a8_own_record.safetensors", layer_tensors("w", g)));
  ZT_REQUIRE_OK(own);
  Result<ltx25::LinearWeights> from_metadata = ltx25::read_linear(named.value(), "w");
  Result<ltx25::LinearWeights> from_record = ltx25::read_linear(own.value(), "w");
  ZT_REQUIRE_OK(from_metadata);
  ZT_REQUIRE_OK(from_record);
  ZT_CHECK(from_metadata->weight == from_record->weight);
  ZT_CHECK_EQ(from_metadata->rotation_group, from_record->rotation_group);
  ZT_CHECK_ERR_MSG(ltx25::read_linear_quantized(named.value(), "w"), Errc::Unsupported, "W4A8");

  {  // the metadata names another layer, or another format for this one: not a W4A8 layer
    const std::string others = R"({"layers": {"other": {"format": "asym_w4a8_int8", "convrot": true}, "w": {"format": "int8_tensorwise", "convrot": true}}})";
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("w4a8_metadata_other.safetensors", tensors, {{"_quantization_metadata", others}}));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(file.value(), "w"), Errc::Unsupported, "not a W4A8 layer");
  }
  {  // no metadata at all
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("w4a8_metadata_none.safetensors", tensors));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(file.value(), "w"), Errc::Unsupported, "not a W4A8 layer");
  }
  {  // an entry that is not rotated is refused by the entry's name
    const std::string unrotated = R"({"layers": {"w": {"format": "asym_w4a8_int8", "group_size": 16, "convrot": false}}})";
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("w4a8_metadata_unrotated.safetensors", tensors, {{"_quantization_metadata", unrotated}}));
    ZT_REQUIRE_OK(file);
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(file.value(), "w"), Errc::Unsupported, "_quantization_metadata");
    ZT_CHECK_ERR_MSG(ltx25::read_linear_w4a8(file.value(), "w"), Errc::Unsupported, "ConvRot");
  }
  {  // a record of the layer's own wins over the metadata
    const std::string unrotated = R"({"layers": {"w": {"format": "asym_w4a8_int8", "group_size": 16, "convrot": false}}})";
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("w4a8_both.safetensors", layer_tensors("w", g), {{"_quantization_metadata", unrotated}}));
    ZT_REQUIRE_OK(file);
    ZT_REQUIRE_OK(ltx25::read_linear_w4a8(file.value(), "w"));
  }
}

// The 200 layers of a real W4A8 export (50 blocks of qkv, out, fc1, fc2) read, and a sample of them decoded and held to the host decode. `refiner_int8`: the token refiner's layers are
// int8 ConvRot ones (the Ref2VA file); otherwise they are bfloat16 (the FL2VA file).
void check_real_w4a8_file(const std::filesystem::path& path, bool refiner_int8) {
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);

  // no layer of the file carries a correction term (the reader refuses one by name, so this is what lets it read all of them)
  std::size_t layers = 0;
  for (std::uint32_t block = 0; block < 50; ++block) {
    for (const char* name : {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"}) {
      const std::string stem = strf("blocks.%u.%s", block, name);
      ZT_CHECK(file->index().find(stem + ".weight_correction") == nullptr);
      ZT_CHECK(file->index().find(stem + ".weight_codebook") != nullptr);
      ++layers;
    }
  }
  ZT_CHECK_EQ(layers, 200u);

  struct Shape {
    const char* stem;
    std::uint32_t out, in;
  };
  for (const Shape& shape : {Shape{"blocks.0.attn.qkv_proj", 21504, 5376}, Shape{"blocks.0.attn.out_proj", 5376, 7168}, Shape{"blocks.7.mlp.fc1", 28672, 5376},
                             Shape{"blocks.49.mlp.fc2", 5376, 14336}}) {
    const auto begin = std::chrono::steady_clock::now();
    Result<ltx25::W4a8Linear> view = ltx25::read_linear_w4a8(file.value(), shape.stem);
    ZT_REQUIRE_OK(view);
    const double read_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    ZT_CHECK_EQ(view->out_features, shape.out);
    ZT_CHECK_EQ(view->in_features, shape.in);
    ZT_CHECK_EQ(view->rotation_group, 256u);
    ZT_CHECK_EQ(view->packed.size(), static_cast<std::size_t>(shape.out) * shape.in / 2);
    ZT_CHECK_EQ(view->scales.size(), static_cast<std::size_t>(shape.out) * shape.in / 16);
    ZT_CHECK_EQ(view->codebook.size(), 16u);
    ZT_CHECK_EQ(view->channel_scale.size(), static_cast<std::size_t>(shape.out));

    const auto decode_begin = std::chrono::steady_clock::now();
    Result<ltx25::EncodedLinear> layer = ltx25::read_linear_encoded(file.value(), shape.stem, DType::BF16);
    ZT_REQUIRE_OK(layer);
    const double decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_begin).count();
    const std::size_t n = static_cast<std::size_t>(shape.out) * shape.in;
    ZT_REQUIRE_EQ(layer->weight_data().size(), n * 2);
    // the same rows from the view, decoded here, times the row scales and rounded once to bfloat16, for a sample of the layer
    w4a8::Layer decoded;
    decoded.out_features = view->out_features;
    decoded.in_features = view->in_features;
    decoded.packed = view->packed;
    decoded.scales = view->scales;
    decoded.codebook = view->codebook;
    const std::uint32_t sample_rows = 16;
    std::vector<std::int8_t> rows(static_cast<std::size_t>(sample_rows) * shape.in);
    ZT_REQUIRE_OK(w4a8::decode_rows(decoded, shape.out - sample_rows, shape.out, rows.data()));
    std::size_t wrong = 0;
    double sum_abs = 0.0;
    for (std::uint32_t r = 0; r < sample_rows; ++r) {
      for (std::uint32_t c = 0; c < shape.in; ++c) {
        const std::size_t at = static_cast<std::size_t>(shape.out - sample_rows + r) * shape.in + c;
        std::uint16_t h;
        std::memcpy(&h, layer->weight_data().data() + 2 * at, 2);
        const float want = static_cast<float>(rows[static_cast<std::size_t>(r) * shape.in + c]) * view->channel_scale[shape.out - sample_rows + r];
        if (h != f32_to_bf16(want)) ++wrong;
        sum_abs += std::fabs(bf16_to_f32(h));
      }
    }
    const double mean_abs = sum_abs / (static_cast<double>(sample_rows) * shape.in);
    std::printf("    %s: %u x %u read in %.3f s, decoded to bf16 on the host in %.3f s, mean |w| %.5f\n", shape.stem, shape.out, shape.in, read_seconds, decode_seconds,
                mean_abs);
    ZT_CHECK_EQ(wrong, 0u);
    ZT_CHECK(mean_abs > 1e-5 && mean_abs < 1.0);
  }

  // the rest of the file reads with the readers that were there: the token refiner's layers are int8 ConvRot (or bfloat16), the AdaLN projections are F16 vectors
  if (refiner_int8) {
    ZT_REQUIRE_OK(ltx25::read_linear_quantized(file.value(), "token_refiner.blocks.0.attn.qkv_proj"));
  } else {
    ZT_REQUIRE_OK(ltx25::read_linear_encoded(file.value(), "token_refiner.blocks.0.attn.out_proj", DType::BF16));
  }
  ZT_REQUIRE_OK(ltx25::read_vector(file.value(), "blocks.0.adaln_proj.linear.bias"));
}

constexpr const char* kUnetDir = "/home/chris/wan22/ComfyUI_windows_portable/ComfyUI/models/unet/";

ZT_TEST(w4a8_reader, whole_layers_of_the_real_ref2va_checkpoint_read_and_decode_to_sane_weights) {
  const char* env = std::getenv("ZETHUS_W4A8_REAL_FILE");
  const std::filesystem::path path = env != nullptr ? std::filesystem::path(env) : std::filesystem::path(kUnetDir) / "minimax_h3_ref2va_pruned_w4a8_mixed.safetensors";
  if (!std::filesystem::exists(path)) ZT_SKIP("the Ref2VA W4A8 checkpoint is not here");
  check_real_w4a8_file(path, /*refiner_int8=*/true);
}

// The FL2VA export names its layers in the header's _quantization_metadata (no comfy_quant tensor in the file), and keeps its token refiner in bfloat16.
ZT_TEST(w4a8_reader, whole_layers_of_the_real_fl2va_checkpoint_read_and_decode_to_sane_weights) {
  const char* env = std::getenv("ZETHUS_W4A8_FL2VA_FILE");
  const std::filesystem::path path = env != nullptr ? std::filesystem::path(env) : std::filesystem::path(kUnetDir) / "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors";
  if (!std::filesystem::exists(path)) ZT_SKIP("the FL2VA W4A8 checkpoint is not here");
  check_real_w4a8_file(path, /*refiner_int8=*/false);
}

// The FastH3 Omni export (the AMD line's W4A8 family): the same reader, the token refiner in bfloat16.
ZT_TEST(w4a8_reader, whole_layers_of_the_real_fasth3_omni_w4a8_checkpoint_read_and_decode_to_sane_weights) {
  const char* env = std::getenv("ZETHUS_W4A8_FASTH3_FILE");
  const std::filesystem::path path = env != nullptr ? std::filesystem::path(env) : std::filesystem::path(kUnetDir) / "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors";
  if (!std::filesystem::exists(path)) ZT_SKIP("the FastH3 Omni W4A8 checkpoint is not here");
  check_real_w4a8_file(path, /*refiner_int8=*/false);
}
