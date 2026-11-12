// The Wan 2.2 quanto int8 weight loader (Z-832, task: weight loader): a linear dequantizes to the exact
// float32 product  data[o,i] * scale[o]  (rounded once to the storage type), the bias is read after, the
// rows go in blocks that ask a cancel between them, a broken pair or a foreign layout is refused by name,
// and the inventory classifies every tensor and pairs the linear stems. Synthetic tensors with known
// values, on the host; the real checkpoints are judged by models_real_test.cpp.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../formats/fixtures.hpp"
#include "zethus/models/wan22_weights.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::models;
using fixtures::Tensor;

namespace {

Tensor bytes_tensor(std::string name, DType dtype, std::vector<std::uint64_t> shape, std::vector<std::uint8_t> data) {
  Tensor t;
  t.name = std::move(name);
  t.dtype = dtype;
  t.shape = std::move(shape);
  t.data = std::move(data);
  return t;
}

std::vector<std::uint8_t> i8_bytes(std::initializer_list<int> vals) {
  std::vector<std::uint8_t> out;
  for (int v : vals) out.push_back(static_cast<std::uint8_t>(static_cast<std::int8_t>(v)));
  return out;
}

std::vector<std::uint8_t> bf16_bytes(std::initializer_list<float> vals) {
  std::vector<std::uint8_t> out;
  for (float v : vals) {
    const std::uint16_t h = f32_to_bf16(v);
    out.push_back(static_cast<std::uint8_t>(h & 0xffu));
    out.push_back(static_cast<std::uint8_t>(h >> 8));
  }
  return out;
}

std::vector<std::uint8_t> f32_bytes(std::initializer_list<float> vals) {
  std::vector<std::uint8_t> out;
  for (float v : vals) {
    std::uint8_t b[4];
    std::memcpy(b, &v, 4);
    out.insert(out.end(), b, b + 4);
  }
  return out;
}

std::filesystem::path write_set(std::string_view tag, const std::vector<Tensor>& tensors) {
  const std::filesystem::path path = zt::scratch_dir() / ("wan22_weights_" + std::string(tag) + ".safetensors");
  zt::write_file(path, fixtures::build_file(tensors));
  return path;
}

// A cancel that says no, and says yes at one ask (1 is the first; 0 is never), counting how often it was asked.
struct Asker {
  std::uint32_t asked{0};
  std::uint32_t yes_at{0};
  std::function<bool()> predicate() {
    return [this] {
      ++asked;
      return yes_at != 0 && asked == yes_at;
    };
  }
};

std::vector<float> decode_weight(const wan22::QuantoLinear& w) {
  const std::size_t n = static_cast<std::size_t>(w.out_features) * w.in_features;
  std::vector<float> out(n);
  if (w.storage == DType::F32) {
    std::memcpy(out.data(), w.weight.data(), n * sizeof(float));
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t h;
      std::memcpy(&h, w.weight.data() + 2 * i, sizeof h);
      out[i] = w.storage == DType::BF16 ? bf16_to_f32(h) : f16_to_f32(h);
    }
  }
  return out;
}

// A deterministic out x in quanto linear: int8 data and one power-of-two BF16 scale per row (exact in
// BF16, so the product is exact and the F32 and BF16 forms agree). The bias, when asked for, is exact too.
std::vector<Tensor> quanto_set(std::string_view stem, std::uint32_t out, std::uint32_t in, bool with_bias) {
  std::vector<std::uint8_t> data;
  for (std::uint32_t o = 0; o < out; ++o) {
    for (std::uint32_t i = 0; i < in; ++i) {
      const int v = static_cast<int>((static_cast<std::uint32_t>(o) * in + i) * 37u % 251u) - 125;
      data.push_back(static_cast<std::uint8_t>(static_cast<std::int8_t>(v)));
    }
  }
  std::vector<std::uint8_t> scale;
  std::vector<std::uint8_t> bias;
  for (std::uint32_t o = 0; o < out; ++o) {
    const float s = std::ldexp(1.0F, static_cast<int>(o % 5) - 2);  // 0.25, 0.5, 1, 2, 4
    const std::uint16_t h = f32_to_bf16(s);
    scale.push_back(static_cast<std::uint8_t>(h & 0xffu));
    scale.push_back(static_cast<std::uint8_t>(h >> 8));
    const float b = static_cast<float>(o) - 1.0F;
    const std::uint16_t hb = f32_to_bf16(b);
    bias.push_back(static_cast<std::uint8_t>(hb & 0xffu));
    bias.push_back(static_cast<std::uint8_t>(hb >> 8));
  }
  const std::string s(stem);
  std::vector<Tensor> tensors = {
      bytes_tensor(s + ".weight._data", DType::I8, {out, in}, std::move(data)),
      bytes_tensor(s + ".weight._scale", DType::BF16, {out, 1}, std::move(scale)),
  };
  if (with_bias) tensors.push_back(bytes_tensor(s + ".bias", DType::BF16, {out}, std::move(bias)));
  return tensors;
}

float expected_product(std::uint32_t o, std::uint32_t i, std::uint32_t in) {
  const int v = static_cast<int>((static_cast<std::uint32_t>(o) * in + i) * 37u % 251u) - 125;
  const float s = std::ldexp(1.0F, static_cast<int>(o % 5) - 2);
  return static_cast<float>(v) * s;
}

}  // namespace

// ------------------------------------------------------------------------------------ names and kinds

ZT_TEST(wan22_weights, names_classify_by_their_suffix) {
  using wan22::classify_tensor;
  using wan22::linear_stem_of;
  using wan22::TensorKind;
  ZT_CHECK(classify_tensor("blocks.0.self_attn.q.weight._data") == TensorKind::LinearData);
  ZT_CHECK(classify_tensor("blocks.0.self_attn.q.weight._scale") == TensorKind::LinearScale);
  ZT_CHECK(classify_tensor("blocks.0.self_attn.q.bias") == TensorKind::Bias);
  ZT_CHECK(classify_tensor("blocks.0.modulation") == TensorKind::Modulation);
  ZT_CHECK(classify_tensor("blocks.0.norm3.weight") == TensorKind::Norm);
  ZT_CHECK(classify_tensor("encoder.block.0.layer.0.layer_norm.weight") == TensorKind::Norm);
  ZT_CHECK(classify_tensor("patch_embedding.weight") == TensorKind::Plain);
  ZT_CHECK(classify_tensor("head.head.weight") == TensorKind::Plain);
  ZT_CHECK(classify_tensor("shared.weight") == TensorKind::Plain);
  ZT_CHECK(classify_tensor("") == TensorKind::Plain);

  ZT_CHECK_EQ(std::string(linear_stem_of("blocks.0.self_attn.q.weight._data")), std::string("blocks.0.self_attn.q"));
  ZT_CHECK_EQ(std::string(linear_stem_of("blocks.0.self_attn.q.weight._scale")), std::string("blocks.0.self_attn.q"));
  ZT_CHECK(linear_stem_of("blocks.0.norm3.weight").empty());
  ZT_CHECK(linear_stem_of("patch_embedding.weight").empty());

  // every kind names itself, and the name is stable
  for (TensorKind k : {TensorKind::LinearData, TensorKind::LinearScale, TensorKind::Bias, TensorKind::Modulation, TensorKind::Norm, TensorKind::Plain}) {
    ZT_CHECK(std::string_view(wan22::tensor_kind_name(k)).size() > 0);
  }
}

// ------------------------------------------------------------------------------------ dequant correctness

ZT_TEST(wan22_weights, a_quanto_linear_dequantizes_to_the_exact_product) {
  // a hand-computed 3x4 matrix: power-of-two scales, so every product is exact
  const std::vector<Tensor> tensors = {
      bytes_tensor("l.weight._data", DType::I8, {3, 4}, i8_bytes({1, -2, 3, -4, 0, 127, -128, 5, -1, 2, -3, 4})),
      bytes_tensor("l.weight._scale", DType::BF16, {3, 1}, bf16_bytes({0.5F, 2.0F, -0.25F})),
      bytes_tensor("l.bias", DType::BF16, {3}, bf16_bytes({1.0F, -2.0F, 0.5F})),
  };
  const std::filesystem::path path = write_set("exact", tensors);
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(opened);
  SafetensorsFile file = std::move(opened).value();

  Result<wan22::QuantoLinear> w = wan22::load_quanto_linear(file, "l", DType::F32);
  ZT_REQUIRE_OK(w);
  ZT_CHECK_EQ(w->out_features, 3u);
  ZT_CHECK_EQ(w->in_features, 4u);
  ZT_CHECK(w->storage == DType::F32);
  ZT_REQUIRE_EQ(w->weight.size(), 3u * 4u * sizeof(float));
  const std::vector<float> got = decode_weight(*w);
  const float want[12] = {0.5F, -1.0F, 1.5F, -2.0F, 0.0F, 254.0F, -256.0F, 10.0F, 0.25F, -0.5F, 0.75F, -1.0F};
  for (std::size_t i = 0; i < 12; ++i) ZT_CHECK_EQ(got[i], want[i]);

  // the bias is read after, decoded to float32, one per output row
  ZT_REQUIRE_EQ(w->bias.size(), 3u);
  ZT_CHECK_EQ(w->bias[0], 1.0F);
  ZT_CHECK_EQ(w->bias[1], -2.0F);
  ZT_CHECK_EQ(w->bias[2], 0.5F);
}

ZT_TEST(wan22_weights, the_default_storage_is_bf16_rounded_once) {
  // the generated matrix: every product is exact in BF16, so the default form equals the float32 product
  const std::uint32_t out = 6, in = 5;
  const std::filesystem::path path = write_set("bf16", quanto_set("m", out, in, true));
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(opened);
  SafetensorsFile file = std::move(opened).value();

  Result<wan22::QuantoLinear> w = wan22::load_quanto_linear(file, "m");  // default storage
  ZT_REQUIRE_OK(w);
  ZT_CHECK(w->storage == DType::BF16);
  ZT_REQUIRE_EQ(w->weight.size(), static_cast<std::size_t>(out) * in * 2);
  const std::vector<float> got = decode_weight(*w);
  for (std::uint32_t o = 0; o < out; ++o) {
    for (std::uint32_t i = 0; i < in; ++i) ZT_CHECK_EQ(got[o * in + i], expected_product(o, i, in));
  }

  // a product that is NOT exact in BF16 rounds once, ties to even: 1 * 1.00390625 = 1 + 2^-8 is halfway
  // between 1.0 and 1.0078125, so it rounds to 1.0. The scale is F32 here so the product is exact going in.
  const std::vector<Tensor> half = {
      bytes_tensor("h.weight._data", DType::I8, {1, 1}, i8_bytes({1})),
      bytes_tensor("h.weight._scale", DType::F32, {1, 1}, f32_bytes({1.00390625F})),
  };
  const std::filesystem::path hpath = write_set("half", half);
  Result<SafetensorsFile> hopened = SafetensorsFile::open(hpath);
  ZT_REQUIRE_OK(hopened);
  SafetensorsFile hfile = std::move(hopened).value();
  Result<wan22::QuantoLinear> hb = wan22::load_quanto_linear(hfile, "h", DType::BF16);
  ZT_REQUIRE_OK(hb);
  ZT_CHECK_EQ(decode_weight(*hb)[0], 1.0F);  // rounded to nearest even
  Result<wan22::QuantoLinear> hf = wan22::load_quanto_linear(hfile, "h", DType::F32);
  ZT_REQUIRE_OK(hf);
  ZT_CHECK_EQ(decode_weight(*hf)[0], 1.00390625F);  // float32 keeps the product
}

ZT_TEST(wan22_weights, a_missing_bias_is_empty) {
  const std::filesystem::path path = write_set("nobias", quanto_set("n", 4, 4, false));
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(opened);
  SafetensorsFile file = std::move(opened).value();
  Result<wan22::QuantoLinear> w = wan22::load_quanto_linear(file, "n");
  ZT_REQUIRE_OK(w);
  ZT_CHECK(w->bias.empty());
  ZT_CHECK_EQ(w->out_features, 4u);
}

// ------------------------------------------------------------------------------------ blocks and cancel

ZT_TEST(wan22_weights, blocks_ask_the_cancel_and_a_yes_keeps_nothing) {
  const std::uint32_t out = 8, in = 6;
  const std::filesystem::path path = write_set("blocks", quanto_set("b", out, in, false));
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(opened);
  SafetensorsFile file = std::move(opened).value();

  // whole: one block, no ask
  Result<wan22::QuantoLinear> whole = wan22::load_quanto_linear(file, "b", DType::BF16);
  ZT_REQUIRE_OK(whole);

  // 12 elements a block over rows of 6 is 2 rows a block: 4 blocks, so 3 asks, and the bytes are the whole's
  Asker never;
  const std::function<bool()> says_no = never.predicate();
  Result<wan22::QuantoLinear> blocked = wan22::load_quanto_linear(file, "b", DType::BF16, &says_no, 12);
  ZT_REQUIRE_OK(blocked);
  ZT_CHECK_EQ(never.asked, 3u);
  ZT_CHECK(blocked->weight == whole->weight);

  // a yes at the second ask stops there: nothing is asked after it, and the load is a cancel
  for (std::uint32_t k = 1; k <= 3; ++k) {
    Asker yes;
    yes.yes_at = k;
    const std::function<bool()> says_yes = yes.predicate();
    Result<wan22::QuantoLinear> stopped = wan22::load_quanto_linear(file, "b", DType::BF16, &says_yes, 12);
    ZT_CHECK_ERR_MSG(stopped, Errc::Cancelled, "while loading 'b'");
    ZT_CHECK_EQ(yes.asked, k);
  }

  // a block never cuts a row: 1 element a block over rows of 6 is still one row a block, 8 blocks, 7 asks
  Asker tiny;
  const std::function<bool()> tiny_no = tiny.predicate();
  Result<wan22::QuantoLinear> one_row = wan22::load_quanto_linear(file, "b", DType::BF16, &tiny_no, 1);
  ZT_REQUIRE_OK(one_row);
  ZT_CHECK_EQ(tiny.asked, 7u);
  ZT_CHECK(one_row->weight == whole->weight);
}

// ------------------------------------------------------------------------------------ refusals

ZT_TEST(wan22_weights, a_broken_pair_or_foreign_layout_is_refused) {
  // no _data at all
  {
    const std::filesystem::path path = write_set("nodata", {bytes_tensor("l.weight._scale", DType::BF16, {2, 1}, bf16_bytes({1.0F, 1.0F}))});
    Result<SafetensorsFile> opened = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(opened);
    SafetensorsFile file = std::move(opened).value();
    ZT_CHECK_ERR_MSG(wan22::load_quanto_linear(file, "l"), Errc::NotFound, "'l.weight._data'");
  }
  // _data with no _scale
  {
    const std::filesystem::path path = write_set("noscale", {bytes_tensor("l.weight._data", DType::I8, {2, 2}, i8_bytes({1, 2, 3, 4}))});
    Result<SafetensorsFile> opened = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(opened);
    SafetensorsFile file = std::move(opened).value();
    ZT_CHECK_ERR_MSG(wan22::load_quanto_linear(file, "l"), Errc::Corrupt, "'l.weight._scale'");
  }
  // a foreign weight dtype, a wrong rank, a scale that is not one per row, a bias of the wrong length
  {
    const std::filesystem::path path = write_set("foreign", {
        bytes_tensor("f.weight._data", DType::F32, {2, 2}, f32_bytes({1, 2, 3, 4})),
        bytes_tensor("f.weight._scale", DType::BF16, {2, 1}, bf16_bytes({1.0F, 1.0F})),
        bytes_tensor("r.weight._data", DType::I8, {4}, i8_bytes({1, 2, 3, 4})),
        bytes_tensor("r.weight._scale", DType::BF16, {4, 1}, bf16_bytes({1, 1, 1, 1})),
        bytes_tensor("s.weight._data", DType::I8, {2, 2}, i8_bytes({1, 2, 3, 4})),
        bytes_tensor("s.weight._scale", DType::BF16, {3, 1}, bf16_bytes({1, 1, 1})),
        bytes_tensor("t.weight._data", DType::I8, {2, 2}, i8_bytes({1, 2, 3, 4})),
        bytes_tensor("t.weight._scale", DType::BF16, {2, 1}, bf16_bytes({1, 1})),
        bytes_tensor("t.bias", DType::BF16, {3}, bf16_bytes({1, 1, 1})),
    });
    Result<SafetensorsFile> opened = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(opened);
    SafetensorsFile file = std::move(opened).value();
    ZT_CHECK_ERR_MSG(wan22::load_quanto_linear(file, "f"), Errc::InvalidArgument, "a quanto weight is I8");
    ZT_CHECK_ERR_MSG(wan22::load_quanto_linear(file, "r"), Errc::InvalidArgument, "expected a matrix");
    ZT_CHECK_ERR_MSG(wan22::load_quanto_linear(file, "s"), Errc::InvalidArgument, "one scale per output row");
    ZT_CHECK_ERR_MSG(wan22::load_quanto_linear(file, "t"), Errc::InvalidArgument, "one bias per output row");
    ZT_CHECK_ERR_MSG(wan22::load_quanto_linear(file, "f", DType::I8), Errc::Unsupported, "stored as F32, BF16 or F16");
  }
}

// ------------------------------------------------------------------------------------ inventory

ZT_TEST(wan22_weights, the_inventory_pairs_the_linear_stems) {
  using wan22::TensorKind;
  const std::vector<Tensor> tensors = {
      fixtures::make_tensor("blocks.0.self_attn.q.weight._data", DType::I8, {4, 4}, 1),
      fixtures::make_tensor("blocks.0.self_attn.q.weight._scale", DType::BF16, {4, 1}, 2),
      fixtures::make_tensor("blocks.0.self_attn.q.bias", DType::BF16, {4}, 3),
      fixtures::make_tensor("blocks.0.ffn.0.weight._data", DType::I8, {4, 4}, 4),
      fixtures::make_tensor("blocks.0.ffn.0.weight._scale", DType::BF16, {4, 1}, 5),
      fixtures::make_tensor("blocks.0.norm3.weight", DType::BF16, {4}, 6),
      fixtures::make_tensor("blocks.0.modulation", DType::BF16, {1, 6, 4}, 7),
      fixtures::make_tensor("patch_embedding.weight", DType::F32, {2, 2}, 8),
      fixtures::make_tensor("head.head.weight", DType::BF16, {2, 2}, 9),
  };
  const std::filesystem::path path = write_set("inv", tensors);
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(opened);
  SafetensorsFile file = std::move(opened).value();

  Result<wan22::TensorInventory> inv = wan22::inventory(file);
  ZT_REQUIRE_OK(inv);
  ZT_REQUIRE_EQ(inv->entries.size(), tensors.size());
  ZT_REQUIRE_EQ(inv->linear_stems.size(), 2u);
  ZT_CHECK_EQ(inv->linear_stems[0], std::string("blocks.0.ffn.0"));
  ZT_CHECK_EQ(inv->linear_stems[1], std::string("blocks.0.self_attn.q"));
  // entries are in file order and carry the right kind
  ZT_CHECK(inv->entries[0].second == TensorKind::LinearData);
  ZT_CHECK(inv->entries[1].second == TensorKind::LinearScale);
  ZT_CHECK(inv->entries[2].second == TensorKind::Bias);
  ZT_CHECK(inv->entries[5].second == TensorKind::Norm);
  ZT_CHECK(inv->entries[6].second == TensorKind::Modulation);
  ZT_CHECK(inv->entries[7].second == TensorKind::Plain);
  ZT_CHECK_EQ(inv->entries[7].first, std::string("patch_embedding.weight"));

  // a _data with no _scale is a corrupt checkpoint, named
  {
    std::vector<Tensor> orphan = tensors;
    orphan.erase(orphan.begin() + 4);  // drop blocks.0.ffn.0.weight._scale
    const std::filesystem::path p = write_set("orphan_data", orphan);
    Result<SafetensorsFile> o = SafetensorsFile::open(p);
    ZT_REQUIRE_OK(o);
    SafetensorsFile of = std::move(o).value();
    Result<wan22::TensorInventory> r = wan22::inventory(of);
    ZT_CHECK_ERR_MSG(r, Errc::Corrupt, "blocks.0.ffn.0");
    ZT_CHECK_ERR_MSG(r, Errc::Corrupt, ".weight._data has no");
  }
  // a _scale with no _data is corrupt too
  {
    std::vector<Tensor> orphan = tensors;
    orphan.erase(orphan.begin() + 3);  // drop blocks.0.ffn.0.weight._data
    const std::filesystem::path p = write_set("orphan_scale", orphan);
    Result<SafetensorsFile> o = SafetensorsFile::open(p);
    ZT_REQUIRE_OK(o);
    SafetensorsFile of = std::move(o).value();
    Result<wan22::TensorInventory> r = wan22::inventory(of);
    ZT_CHECK_ERR_MSG(r, Errc::Corrupt, "blocks.0.ffn.0");
    ZT_CHECK_ERR_MSG(r, Errc::Corrupt, ".weight._scale has no");
  }
}