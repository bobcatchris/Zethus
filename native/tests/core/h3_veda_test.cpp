// The Veda sparse attention of the MiniMax H3 transformer (Z-126) on the mock backend plugin, with a small synthetic predictor bundle. No
// checkpoint, no GPU.
//
//   the bundle     a "zethus-h3-veda-v1" file opens, every head's projections are found and checked before the first job, the projections decode
//                  as DEQUANT_INT8 does (int8 * the row's scale, one bf16 rounding), and each way a bundle can be wrong is refused by name;
//   the layer      one layer of the attention against a float64 oracle built from the module's host half (layout, pooling, predictor,
//                  selection) and an attention written again in double over the tiles the selection kept: with every tile kept the result is
//                  dense attention; with a budget it attends to the kept tiles only, the heads of a group need not sit next to each other,
//                  and a chunk of one head, the host reference of the scores and a second job give the same bits as the plain run;
//   the refusals   a sequence of more tiles than the kernel runs, activations that are not bfloat16, a layer that does not fit the bundle,
//                  an output buffer without its spare row, a call outside a job.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_veda.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus/veda/layout.hpp"
#include "zethus/veda/plan.hpp"
#include "zethus/veda/pool.hpp"
#include "zethus/veda/predictor.hpp"
#include "zethus/veda/selection.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;

constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kFeat = 3 * kDim;
constexpr std::int64_t kTileRowsForTest = 128;  // the oracle counts slots with its own number: a tile is 128 rows
static_assert(veda::kTile == kTileRowsForTest, "a Veda tile is 128 rows");

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

struct Rng {
  std::uint64_t state;
  explicit Rng(std::uint64_t seed) : state(seed * 2654435761ULL + 88172645463325252ULL) {}
  std::uint32_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<std::uint32_t>(state >> 16);
  }
  // [-1, 1)
  float symmetric() { return static_cast<float>(static_cast<std::int32_t>(next() % 20001U) - 10000) / 10000.0F; }
};

std::filesystem::path fresh_dir(const std::string& name) {
  const std::filesystem::path dir = zt::scratch_dir() / name;
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  std::filesystem::create_directories(dir);
  return dir;
}

// ------------------------------------------------------------------------------------------------------------------ the bundle

// One plan over the target grid the tests use: three shapes, two layers of four heads whose shapes alternate (layer 0: heads 0 and 2 share
// a shape and are not neighbours), so that a group is two runs of heads in one layer and one run in the next.
const char* const kPlans =
    R"({"unit":{"geometry":"unit_t4","grid":[4,16,16],"shapes":["2x8x8","4x4x8","8x4x4"],"head_shape":[[0,1,0,2],[1,1,2,0]],"provenance":{}}})";

struct BundleOptions {
  std::uint32_t layers{2};
  std::uint32_t heads{4};
  std::string plans{kPlans};
  std::string format{"zethus-h3-veda-v1"};
  std::string head_dim{"128"};
  std::string keep_ratio{"0.4"};
  std::vector<std::pair<std::string, std::string>> extra;  // more metadata (or a replacement of the above by key)
  std::string dropped_tensor;                              // a tensor to leave out
  std::string quantization{R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 64})"};
  std::uint64_t seed{11};
};

struct SyntheticBundle {
  std::filesystem::path path;
  std::uint32_t layers{0};
  std::uint32_t heads{0};
  std::vector<std::int8_t> w[2];  // [q|k][(layer * heads + head) * 128 * 384 + ...]
  std::vector<float> s[2];        // [q|k][(layer * heads + head) * 128 + row]

  std::size_t slot(std::uint32_t layer, std::uint32_t head) const { return static_cast<std::size_t>(layer) * heads + head; }
  const std::int8_t* weights(bool key, std::uint32_t layer, std::uint32_t head) const { return w[key ? 1 : 0].data() + slot(layer, head) * kDim * kFeat; }
  const float* scales(bool key, std::uint32_t layer, std::uint32_t head) const { return s[key ? 1 : 0].data() + slot(layer, head) * kDim; }
};

void put_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFF));
}

SyntheticBundle write_bundle(const std::string& name, const BundleOptions& o = {}) {
  SyntheticBundle b;
  b.path = fresh_dir(name) / "predictor.safetensors";
  b.layers = o.layers;
  b.heads = o.heads;
  Rng rng(o.seed);
  for (int side = 0; side < 2; ++side) {
    b.w[side].resize(static_cast<std::size_t>(o.layers) * o.heads * kDim * kFeat);
    b.s[side].resize(static_cast<std::size_t>(o.layers) * o.heads * kDim);
    for (std::int8_t& v : b.w[side]) v = static_cast<std::int8_t>(static_cast<int>(rng.next() % 61U) - 30);
    for (float& v : b.s[side]) v = 0.002F + 0.004F * (static_cast<float>(rng.next() % 1000U) / 1000.0F);
  }

  struct Item {
    std::string name, dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> bytes;
  };
  std::vector<Item> items;
  for (std::uint32_t layer = 0; layer < o.layers; ++layer) {
    for (std::uint32_t head = 0; head < o.heads; ++head) {
      for (const bool key : {false, true}) {
        const std::string base = strf("blocks.%u.attn.veda.heads.%u.proj_%c", layer, head, key ? 'k' : 'q');
        Item weight{base + ".weight", "I8", {kDim, kFeat}, std::vector<std::uint8_t>(kDim * kFeat)};
        std::memcpy(weight.bytes.data(), b.weights(key, layer, head), weight.bytes.size());
        Item scale{base + ".weight_scale", "F32", {kDim, 1}, std::vector<std::uint8_t>(kDim * sizeof(float))};
        std::memcpy(scale.bytes.data(), b.scales(key, layer, head), scale.bytes.size());
        Item record{base + ".comfy_quant", "U8", {o.quantization.size()}, std::vector<std::uint8_t>(o.quantization.begin(), o.quantization.end())};
        for (Item* item : {&weight, &scale, &record}) {
          if (item->name != o.dropped_tensor) items.push_back(std::move(*item));
        }
      }
    }
  }

  std::vector<std::pair<std::string, std::string>> metadata = {
      {"format", o.format},     {"num_layers", std::to_string(o.layers)}, {"num_heads", std::to_string(o.heads)}, {"head_dim", o.head_dim},
      {"keep_ratio", o.keep_ratio}, {"plans", o.plans},                   {"quantization_format", "int8_convrot"}};
  for (const auto& [key, value] : o.extra) {
    const auto found = std::find_if(metadata.begin(), metadata.end(), [&](const auto& m) { return m.first == key; });
    if (found != metadata.end()) {
      found->second = value;
    } else {
      metadata.emplace_back(key, value);
    }
  }
  std::string header = "{\"__metadata__\":{";
  for (std::size_t i = 0; i < metadata.size(); ++i) {
    if (i != 0) header += ",";
    header += "\"" + metadata[i].first + "\":\"" + json::escape(metadata[i].second) + "\"";
  }
  header += "}";
  std::uint64_t offset = 0;
  for (const Item& item : items) {
    header += ",\"" + item.name + "\":{\"dtype\":\"" + item.dtype + "\",\"shape\":[";
    for (std::size_t d = 0; d < item.shape.size(); ++d) header += (d != 0 ? "," : "") + std::to_string(item.shape[d]);
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + item.bytes.size()) + "]}";
    offset += item.bytes.size();
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';
  std::vector<std::uint8_t> file;
  put_u64(file, header.size());
  file.insert(file.end(), header.begin(), header.end());
  for (const Item& item : items) file.insert(file.end(), item.bytes.begin(), item.bytes.end());
  zt::write_file(b.path, file);
  return b;
}

std::shared_ptr<const VedaPredictor> open_bundle(const SyntheticBundle& b) {
  Result<std::shared_ptr<const VedaPredictor>> opened = VedaPredictor::open(b.path);
  ZT_REQUIRE_OK(opened);
  return std::move(opened).value();
}

// ---------------------------------------------------------------------------------------------------------------------- the job

// One job: a packed sequence of text, two keyframes, audio and the target video, and the query, key and value of every layer in it.
struct Case {
  LayoutSpec spec;
  PackedLayout packed;
  VedaLayout veda;
  std::uint32_t heads{0};
  std::uint32_t layers{0};
  std::vector<std::vector<std::uint16_t>> q, k, v;  // [layer][tokens * heads * 128] bf16
};

Case make_case(std::uint32_t heads, std::uint32_t layers, std::uint32_t frames, std::uint64_t seed, std::uint32_t side = 32,
               bool with_data = true) {
  Case c;
  c.heads = heads;
  c.layers = layers;
  c.spec.text_tags.assign(20, static_cast<std::uint8_t>(kModalityText));
  c.spec.latent_frames = frames;
  c.spec.latent_height = side;
  c.spec.latent_width = side;
  c.spec.audio_latents = 6;
  Keyframe first;
  first.anchor = Anchor::First;
  Keyframe last;
  last.anchor = Anchor::Last;
  c.spec.keyframes = {first, last};
  Result<PackedLayout> packed = build_packed_layout(c.spec);
  ZT_REQUIRE_OK(packed);
  c.packed = std::move(packed).value();
  c.veda = build_veda_layout(c.spec, c.packed);

  Rng rng(seed);
  const std::size_t n = static_cast<std::size_t>(c.packed.tokens) * heads * kDim;
  for (std::uint32_t layer = 0; with_data && layer < layers; ++layer) {
    for (auto* set : {&c.q, &c.k, &c.v}) {
      std::vector<std::uint16_t> bits(n);
      for (std::uint16_t& x : bits) x = f32_to_bf16(rng.symmetric() * 1.5F);
      set->push_back(std::move(bits));
    }
  }
  return c;
}

host::Buffer buffer_of(host::Context& ctx, std::span<const std::byte> bytes, std::uint64_t reserve = 0) {
  Result<host::Buffer> b = ctx.allocate(std::max<std::uint64_t>({bytes.size(), reserve, 16}));
  ZT_REQUIRE_OK(b);
  if (!bytes.empty()) ZT_REQUIRE_OK(ctx.upload(b.value(), 0, bytes));
  return std::move(b).value();
}

template <class T>
std::span<const std::byte> as_bytes(const std::vector<T>& v) {
  return {reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(T)};
}

struct Outcome {
  std::vector<float> out;  // [tokens, heads * 128]
  Status status;
};

// One layer through the module's attend: query, key and value uploaded, an output buffer one row longer than the sequence and full of NaN, so
// that a row nothing wrote cannot pass for a result.
Outcome attend_layer(host::Context& ctx, H3VedaAttention& module, const Case& c, std::uint32_t layer, DType activation = DType::BF16,
                     bool spare_row = true) {
  host::Buffer q = buffer_of(ctx, as_bytes(c.q[layer]));
  host::Buffer k = buffer_of(ctx, as_bytes(c.k[layer]));
  host::Buffer v = buffer_of(ctx, as_bytes(c.v[layer]));
  const std::size_t row = static_cast<std::size_t>(c.heads) * kDim;
  const std::size_t rows = c.packed.tokens + (spare_row ? 1 : 0);
  const std::vector<std::uint16_t> nan(rows * row, 0x7FC0);
  host::Buffer out = buffer_of(ctx, as_bytes(nan));

  AttentionCall call;
  call.context = &ctx;
  call.layer = layer;
  call.tokens = c.packed.tokens;
  call.heads = c.heads;
  call.head_dim = kDim;
  call.activation = activation;
  call.q = &q;
  call.k = &k;
  call.v = &v;
  call.out = &out;
  Outcome o;
  o.status = module.attend(call);
  if (!o.status.ok()) return o;
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<std::uint16_t> bits(rows * row);
  ZT_REQUIRE_OK(ctx.download(out, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(bits.data()), bits.size() * 2)));
  o.out.resize(static_cast<std::size_t>(c.packed.tokens) * row);
  for (std::size_t i = 0; i < o.out.size(); ++i) o.out[i] = bf16_to_f32(bits[i]);
  return o;
}

bool all_finite(const std::vector<float>& v) {
  return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

double rel_l2(const std::vector<float>& got, const std::vector<double>& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = static_cast<double>(got[i]) - want[i];
    diff += e * e;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

// --------------------------------------------------------------------------------------------------------------------- the oracle

struct Budgets {
  double generated{0.4};
  double reference{0.4};
};

struct Oracle {
  std::vector<double> out;          // [tokens, heads * 128]
  std::uint64_t kept_tiles{0};
  std::uint64_t dense_tiles{0};
};

// The attention of one layer written again: for every group of heads of the layer's plan row, the tile layout of the sequence (spans taken
// from the packed layout's own numbers), the tiled copies, the pooled features, the predictor over the INT8 weights, the selection (the
// module's host half, held to the engine by its own goldens), and then attention in double over the rows of the kept tiles. Nothing here
// shares code with the provider's glue: the head runs, the chunks, the scatter and the spare row are all its own.
Oracle oracle_layer(const Case& c, const SyntheticBundle& bundle, std::uint32_t layer, const std::vector<std::vector<std::int32_t>>& head_shape,
                    const std::vector<veda::TileShape>& shapes, const Budgets& budgets) {
  Oracle result;
  const std::size_t tokens = c.packed.tokens;
  const std::size_t row = static_cast<std::size_t>(c.heads) * kDim;
  result.out.assign(tokens * row, 0.0);
  const veda::Budget generated = veda::Budget::of_ratio(budgets.generated);
  const veda::Budget reference = veda::Budget::of_ratio(budgets.reference);

  // The distinct shapes of the layer, with the heads that use each.
  std::vector<std::pair<std::int32_t, std::vector<std::uint32_t>>> groups;
  for (std::uint32_t h = 0; h < c.heads; ++h) {
    const std::int32_t s = head_shape[layer][h];
    auto it = std::find_if(groups.begin(), groups.end(), [&](const auto& g) { return g.first == s; });
    if (it == groups.end()) {
      groups.push_back({s, {h}});
    } else {
      it->second.push_back(h);
    }
  }

  const std::uint32_t th = c.spec.latent_height / kPatchHeight, tw = c.spec.latent_width / kPatchWidth;
  for (const auto& [shape_index, heads] : groups) {
    std::vector<veda::Span> spans;
    if (!reference.keeps_all()) {
      std::int64_t start = c.packed.condition_video_start;
      for (std::size_t i = 0; i < c.spec.keyframes.size(); ++i) {
        veda::Span span;
        span.start = start;
        span.t = c.spec.keyframes[i].latent_frames;
        span.h = th;
        span.w = tw;
        const std::int64_t grid[3] = {span.t, span.h, span.w};
        span.shape = veda::least_padding_shape(grid);
        start += span.rows();
        spans.push_back(span);
      }
    }
    veda::Span target;
    target.start = static_cast<std::int64_t>(tokens) - static_cast<std::int64_t>(c.spec.latent_frames) * th * tw;
    target.t = c.spec.latent_frames;
    target.h = th;
    target.w = tw;
    target.shape = shapes[static_cast<std::size_t>(shape_index)];
    spans.push_back(target);
    Result<veda::Layout> built = veda::build_layout(spans, static_cast<std::int64_t>(tokens));
    ZT_REQUIRE_OK(built);
    const veda::Layout& layout = built.value();
    const std::int64_t T = layout.n_tiles(), V = layout.n_video_tiles, G = static_cast<std::int64_t>(heads.size());

    // The tiled copies of the group's heads, [tiles * 128, G * 128] bf16, padding zero.
    const auto gather = [&](const std::vector<std::uint16_t>& packed) {
      std::vector<std::uint16_t> tiled(static_cast<std::size_t>(T) * kTileRowsForTest * static_cast<std::size_t>(G) * kDim, 0);
      for (std::int64_t slot = 0; slot < T * kTileRowsForTest; ++slot) {
        const std::int64_t p = layout.perm[static_cast<std::size_t>(slot)];
        if (p < 0) continue;
        for (std::int64_t j = 0; j < G; ++j) {
          std::memcpy(&tiled[(static_cast<std::size_t>(slot) * static_cast<std::size_t>(G) + static_cast<std::size_t>(j)) * kDim],
                      &packed[static_cast<std::size_t>(p) * row + heads[static_cast<std::size_t>(j)] * kDim],
                      kDim * sizeof(std::uint16_t));
        }
      }
      return tiled;
    };
    const std::vector<std::uint16_t> tq = gather(c.q[layer]), tk = gather(c.k[layer]);
    Result<veda::Features> fq = veda::pool_features(tq.data(), G, T, layout.valid_count.data(), V);
    Result<veda::Features> fk = veda::pool_features(tk.data(), G, T, layout.valid_count.data(), V);
    ZT_REQUIRE_OK(fq);
    ZT_REQUIRE_OK(fk);

    std::vector<std::int8_t> wq, wk;
    std::vector<float> sq, sk;
    for (const std::uint32_t h : heads) {
      wq.insert(wq.end(), bundle.weights(false, layer, h), bundle.weights(false, layer, h) + kDim * kFeat);
      wk.insert(wk.end(), bundle.weights(true, layer, h), bundle.weights(true, layer, h) + kDim * kFeat);
      sq.insert(sq.end(), bundle.scales(false, layer, h), bundle.scales(false, layer, h) + kDim);
      sk.insert(sk.end(), bundle.scales(true, layer, h), bundle.scales(true, layer, h) + kDim);
    }
    const veda::PredictorWeights weights{G, wq.data(), sq.data(), wk.data(), sk.data()};
    Result<veda::Prediction> predicted = veda::predict_scores(weights, fq->data.data(), fk->data.data(), G, V);
    ZT_REQUIRE_OK(predicted);
    const std::vector<veda::ColumnBlock> blocks = veda::column_blocks(layout, generated, reference);
    Result<veda::Selection> selected = veda::select(predicted->scores.data(), G, layout, blocks);
    ZT_REQUIRE_OK(selected);
    const veda::Selection& sel = selected.value();
    for (const std::int32_t n : sel.count) result.kept_tiles += static_cast<std::uint64_t>(n);
    result.dense_tiles += static_cast<std::uint64_t>(G * T * T);

    // Attention in double over the real rows of the kept tiles.
    const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
    std::vector<std::int64_t> keys;
    std::vector<double> p;
    for (std::int64_t j = 0; j < G; ++j) {
      const std::size_t h = heads[static_cast<std::size_t>(j)];
      for (std::int64_t t = 0; t < T; ++t) {
        keys.clear();
        const std::int32_t kept = sel.count[static_cast<std::size_t>(j * T + t)];
        for (std::int32_t e = 0; e < kept; ++e) {
          const std::int32_t kt = sel.index[static_cast<std::size_t>((j * T + t) * T + e)];
          for (std::int32_t r = 0; r < layout.valid_count[static_cast<std::size_t>(kt)]; ++r) {
            keys.push_back(layout.perm[static_cast<std::size_t>(kt * kTileRowsForTest + r)]);
          }
        }
        for (std::int32_t r = 0; r < layout.valid_count[static_cast<std::size_t>(t)]; ++r) {
          const std::int64_t query = layout.perm[static_cast<std::size_t>(t * kTileRowsForTest + r)];
          p.assign(keys.size(), 0.0);
          double peak = -std::numeric_limits<double>::infinity();
          for (std::size_t i = 0; i < keys.size(); ++i) {
            double dot = 0.0;
            for (std::uint32_t d = 0; d < kDim; ++d) {
              dot += static_cast<double>(bf16_to_f32(c.q[layer][static_cast<std::size_t>(query) * row + h * kDim + d])) *
                     static_cast<double>(bf16_to_f32(c.k[layer][static_cast<std::size_t>(keys[i]) * row + h * kDim + d]));
            }
            p[i] = dot * scale;
            peak = std::max(peak, p[i]);
          }
          double sum = 0.0;
          for (double& e : p) sum += (e = std::exp(e - peak));
          for (std::uint32_t d = 0; d < kDim; ++d) {
            double acc = 0.0;
            for (std::size_t i = 0; i < keys.size(); ++i) {
              acc += p[i] * static_cast<double>(bf16_to_f32(c.v[layer][static_cast<std::size_t>(keys[i]) * row + h * kDim + d]));
            }
            result.out[static_cast<std::size_t>(query) * row + h * kDim + d] = acc / sum;
          }
        }
      }
    }
  }
  return result;
}

// Dense attention over the whole packed sequence, in double: what attending to every row is, with no tiles in it.
[[maybe_unused]] std::vector<double> dense_attention(const Case& c, std::uint32_t layer) {
  const std::size_t tokens = c.packed.tokens;
  const std::size_t row = static_cast<std::size_t>(c.heads) * kDim;
  std::vector<double> out(tokens * row, 0.0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
  std::vector<double> p(tokens);
  for (std::size_t h = 0; h < c.heads; ++h) {
    for (std::size_t i = 0; i < tokens; ++i) {
      double peak = -std::numeric_limits<double>::infinity();
      for (std::size_t j = 0; j < tokens; ++j) {
        double dot = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          dot += static_cast<double>(bf16_to_f32(c.q[layer][i * row + h * kDim + d])) * static_cast<double>(bf16_to_f32(c.k[layer][j * row + h * kDim + d]));
        }
        p[j] = dot * scale;
        peak = std::max(peak, p[j]);
      }
      double sum = 0.0;
      for (double& e : p) sum += (e = std::exp(e - peak));
      for (std::uint32_t d = 0; d < kDim; ++d) {
        double acc = 0.0;
        for (std::size_t j = 0; j < tokens; ++j) acc += p[j] * static_cast<double>(bf16_to_f32(c.v[layer][j * row + h * kDim + d]));
        out[i * row + h * kDim + d] = acc / sum;
      }
    }
  }
  return out;
}

// A whole job on a fresh module: the job begun, one step, every layer of the case attended, the job ended.
struct Run {
  std::vector<std::vector<float>> layers;
  VedaStats stats;
  std::string report;  // the module's own account for the receipt, read before the job ended
};

Run run_job(host::Context& ctx, const std::shared_ptr<const VedaPredictor>& predictor, const Case& c, VedaOptions options = {}) {
  Result<std::unique_ptr<H3VedaAttention>> made = H3VedaAttention::create(ctx, predictor, options);
  ZT_REQUIRE_OK(made);
  H3VedaAttention& module = *made.value();
  ZT_REQUIRE_OK(module.begin_job(c.packed, c.veda));
  ZT_REQUIRE_OK(module.begin_step(0, 1, 1.0));
  Run run;
  for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
    Outcome o = attend_layer(ctx, module, c, layer);
    ZT_REQUIRE_OK(o.status);
    run.layers.push_back(std::move(o.out));
  }
  run.stats = module.stats();
  run.report = module.report();
  module.end_job();
  return run;
}

// The receipt's object, held to the numbers the module counted.
[[maybe_unused]] void check_report(const Run& run, const char* plan) {
  Result<json::Value> parsed = json::parse(run.report);
  ZT_REQUIRE_OK(parsed);
  ZT_REQUIRE(parsed->is_object());
  const auto text = [&](const char* key) -> std::string {
    const json::Value* v = parsed->find(key);
    return v != nullptr && v->is_string() ? v->as_string() : std::string("<missing>");
  };
  const auto count = [&](const char* key) -> std::uint64_t {
    const json::Value* v = parsed->find(key);
    return v != nullptr && v->is_number() && v->as_number().fits_u64 ? v->as_number().u64 : ~std::uint64_t{0};
  };
  const json::Value* device = parsed->find("device_scores");
  const json::Value* density = parsed->find("density");
  ZT_CHECK_EQ(text("plan"), std::string(plan));
  ZT_CHECK_EQ(count("layouts"), std::uint64_t{run.stats.layouts});
  ZT_CHECK_EQ(count("tiles"), static_cast<std::uint64_t>(run.stats.tiles));
  ZT_CHECK_EQ(count("layers"), run.stats.layers);
  ZT_CHECK_EQ(count("chunks"), run.stats.chunks);
  ZT_CHECK_EQ(count("kept_tiles"), run.stats.kept_tiles);
  ZT_CHECK_EQ(count("dense_tiles"), run.stats.dense_tiles);
  ZT_REQUIRE(device != nullptr && device->is_bool());
  ZT_CHECK_EQ(device->as_bool(), run.stats.device_scores);
  ZT_REQUIRE(density != nullptr && density->is_number());
  ZT_CHECK_NEAR(density->as_number().f64, run.stats.density(), 1e-6);
}

}  // namespace

#ifndef ZETHUS_H3_VEDA_HIP  // the card's cases are at the end of this file; this binary is built a second time with the define set

// ============================================================================================================== the bundle

ZT_TEST(h3_veda, a_bundle_opens_and_its_projections_decode_as_dequant_int8_does) {
  const SyntheticBundle b = write_bundle("h3_veda_bundle");
  Result<std::shared_ptr<const VedaPredictor>> opened = VedaPredictor::open(b.path);
  ZT_REQUIRE_OK(opened);
  const VedaPredictor& p = *opened.value();
  ZT_CHECK_EQ(p.layers(), 2U);
  ZT_CHECK_EQ(p.heads(), 4U);
  ZT_CHECK(p.rotated());
  ZT_CHECK(!p.generated_budget().by_tiles);
  ZT_CHECK_NEAR(p.generated_budget().ratio, 0.4, 1e-12);
  ZT_CHECK_NEAR(p.reference_budget().ratio, 0.4, 1e-12);
  ZT_REQUIRE_EQ(p.plans().plans().size(), std::size_t{1});
  ZT_CHECK_EQ(p.plans().plans()[0].name, std::string("unit_t4"));

  // The projections of two heads of a layer, asked for out of order: each decoded exactly as DEQUANT_INT8 does (one float32 product, one
  // rounding to bf16), q and k apart, the heads in the order given.
  const std::int32_t heads[] = {3, 1};
  Result<VedaPredictor::Projections> projections = p.projections(1, heads);
  ZT_REQUIRE_OK(projections);
  ZT_REQUIRE_EQ(projections->wq.size(), std::size_t{2} * kDim * kFeat);
  ZT_REQUIRE_EQ(projections->wk.size(), std::size_t{2} * kDim * kFeat);
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < 2; ++i) {
    for (const bool key : {false, true}) {
      const std::int8_t* w = b.weights(key, 1, static_cast<std::uint32_t>(heads[i]));
      const float* s = b.scales(key, 1, static_cast<std::uint32_t>(heads[i]));
      const std::vector<std::uint16_t>& got = key ? projections->wk : projections->wq;
      for (std::size_t r = 0; r < kDim; ++r) {
        for (std::size_t col = 0; col < kFeat; ++col) {
          if (got[(i * kDim + r) * kFeat + col] != f32_to_bf16(static_cast<float>(w[r * kFeat + col]) * s[r])) ++wrong;
        }
      }
    }
  }
  ZT_CHECK_EQ(wrong, std::size_t{0});

  const std::int32_t unknown_head[] = {4};
  ZT_CHECK_ERR(p.projections(2, heads), Errc::InvalidArgument);
  ZT_CHECK_ERR(p.projections(0, unknown_head), Errc::InvalidArgument);
}

ZT_TEST(h3_veda, the_budgets_come_from_the_bundle_the_way_the_engine_reads_them) {
  {
    BundleOptions o;
    o.keep_ratio = "0.25";
    o.extra = {{"ref_budget_kind", "tiles"}, {"ref_budget_value", "3"}};
    const SyntheticBundle b = write_bundle("h3_veda_budgets_a", o);
    const std::shared_ptr<const VedaPredictor> p = open_bundle(b);
    ZT_CHECK(!p->generated_budget().by_tiles);
    ZT_CHECK_NEAR(p->generated_budget().ratio, 0.25, 1e-12);
    ZT_CHECK(p->reference_budget().by_tiles);
    ZT_CHECK_NEAR(p->reference_budget().tiles, 3.0, 1e-12);
  }
  {
    BundleOptions o;
    o.extra = {{"target_budget_value", "0.7"}, {"ref_budget_value", "1.0"}};
    const SyntheticBundle b = write_bundle("h3_veda_budgets_b", o);
    const std::shared_ptr<const VedaPredictor> p = open_bundle(b);
    ZT_CHECK_NEAR(p->generated_budget().ratio, 0.7, 1e-12);
    ZT_CHECK(p->reference_budget().keeps_all());
  }
  {
    BundleOptions o;
    o.extra = {{"target_budget_kind", "fraction"}};
    const SyntheticBundle b = write_bundle("h3_veda_budgets_c", o);
    ZT_CHECK_ERR_MSG(VedaPredictor::open(b.path), Errc::Unsupported, "'fraction'");
  }
  {
    BundleOptions o;
    o.keep_ratio = "lots";
    const SyntheticBundle b = write_bundle("h3_veda_budgets_d", o);
    ZT_CHECK_ERR_MSG(VedaPredictor::open(b.path), Errc::Corrupt, "'lots'");
  }
}

ZT_TEST(h3_veda, a_bundle_that_is_not_the_models_predictor_is_refused_by_name) {
  {
    BundleOptions o;
    o.format = "miowtion-veda-predictor-v1";
    ZT_CHECK_ERR_MSG(VedaPredictor::open(write_bundle("h3_veda_bad_format", o).path), Errc::InvalidArgument, "not a Veda predictor bundle");
  }
  {
    BundleOptions o;
    o.head_dim = "64";
    ZT_CHECK_ERR_MSG(VedaPredictor::open(write_bundle("h3_veda_bad_dim", o).path), Errc::Unsupported, "heads of 64 channels");
  }
  {
    BundleOptions o;
    o.dropped_tensor = "blocks.1.attn.veda.heads.2.proj_k.weight_scale";
    ZT_CHECK_ERR_MSG(VedaPredictor::open(write_bundle("h3_veda_missing_tensor", o).path), Errc::NotFound,
                     "blocks.1.attn.veda.heads.2.proj_k.weight_scale");
  }
  {
    BundleOptions o;
    o.plans = R"({"unit":{"geometry":"unit_t4","grid":[4,16,16],"shapes":["2x8x8"],"head_shape":[[0,0,0,0]],"provenance":{}}})";  // one layer of two
    ZT_CHECK_ERR_MSG(VedaPredictor::open(write_bundle("h3_veda_bad_plan", o).path), Errc::Corrupt, "2 layers of 4 heads");
  }
  {
    BundleOptions o;
    o.quantization = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 32})";
    ZT_CHECK_ERR_MSG(VedaPredictor::open(write_bundle("h3_veda_bad_group", o).path), Errc::Unsupported, "not 64");
  }
  {
    BundleOptions o;
    o.quantization = R"({"format": "int8_tensorwise", "convrot": false})";
    const std::shared_ptr<const VedaPredictor> unrotated = open_bundle(write_bundle("h3_veda_unrotated", o));
    ZT_CHECK(!unrotated->rotated());
  }
  ZT_CHECK_ERR_MSG(VedaPredictor::open(zt::scratch_dir() / "h3_veda_no_such_bundle.safetensors"), Errc::NotFound, "h3_veda_no_such_bundle");
}

// ================================================================================================================ the layer

// Every tile kept (a keep ratio of 1 for the generated and the reference block): the references are not tiled at all and every query tile
// keeps every key tile, so the sparse attention is attention over the whole sequence, whatever the plan did with the heads.
ZT_TEST(h3_veda, with_every_tile_kept_the_sparse_attention_is_dense_attention) {
  BundleOptions o;
  o.keep_ratio = "1.0";
  const SyntheticBundle b = write_bundle("h3_veda_dense", o);
  const std::shared_ptr<const VedaPredictor> predictor = open_bundle(b);
  host::Context ctx = mock_context();
  const Case c = make_case(4, 2, 2, 5);
  const Run run = run_job(ctx, predictor, c);
  ZT_CHECK_EQ(run.stats.plan, std::string("unit_t4"));
  ZT_CHECK(run.stats.device_scores);
  ZT_CHECK_EQ(run.stats.layers, std::uint64_t{2});
  for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
    ZT_REQUIRE(all_finite(run.layers[layer]));
    const double error = rel_l2(run.layers[layer], dense_attention(c, layer));
    std::printf("    [veda] dense: layer %u against attention over all %u rows: rel L2 %.3e\n", layer, c.packed.tokens, error);
    ZT_CHECK(error <= 1.5e-2);
  }
  // With nothing left out, the table is full: what was kept is what dense attention over these tiles reads.
  ZT_CHECK(run.stats.density() > 0.95);
  check_report(run, "unit_t4");
}

// A budget: each query tile keeps a few key tiles, chosen from the predictor's scores. The oracle makes the same choice from the module's
// host half and attends over exactly those tiles in double; the heads of a group are two runs in layer 0 and one in layer 1.
static void sparse_layer_matches_the_oracle(const char* name, const Budgets& budgets,
                                            const std::vector<std::pair<std::string, std::string>>& extra, const std::string& keep_ratio) {
  BundleOptions o;
  o.keep_ratio = keep_ratio;
  o.extra = extra;
  const SyntheticBundle b = write_bundle(name, o);
  const std::shared_ptr<const VedaPredictor> predictor = open_bundle(b);
  host::Context ctx = mock_context();
  const Case c = make_case(4, 2, 4, 9);
  const Run run = run_job(ctx, predictor, c);
  ZT_CHECK_EQ(run.stats.plan, std::string("unit_t4"));
  const veda::TilePlan& plan = predictor->plans().plans()[0];

  std::uint64_t kept = 0, dense = 0;
  for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
    ZT_REQUIRE(all_finite(run.layers[layer]));
    const Oracle oracle = oracle_layer(c, b, layer, plan.head_shape, plan.shapes, budgets);
    kept += oracle.kept_tiles;
    dense += oracle.dense_tiles;
    const double error = rel_l2(run.layers[layer], oracle.out);
    std::printf("    [veda] %s: layer %u, %u rows: rel L2 %.3e against the kept tiles in double (oracle kept %llu of %llu tile pairs)\n", name, layer,
                c.packed.tokens, error, static_cast<unsigned long long>(oracle.kept_tiles), static_cast<unsigned long long>(oracle.dense_tiles));
    ZT_CHECK(error <= 1.5e-2);
  }
  // The same tables: what the module kept is what the oracle's selection kept, and the budget did leave tiles out.
  ZT_CHECK_EQ(run.stats.kept_tiles, kept);
  ZT_CHECK_EQ(run.stats.dense_tiles, dense);
  ZT_CHECK(run.stats.density() < 0.85);
  ZT_CHECK(run.stats.density() > 0.05);
}

ZT_TEST(h3_veda, a_budget_attends_to_the_kept_tiles_only) {
  sparse_layer_matches_the_oracle("h3_veda_sparse", Budgets{0.4, 0.4}, {}, "0.4");
}

ZT_TEST(h3_veda, references_that_keep_everything_stay_global_rows_and_the_target_is_still_sparse) {
  sparse_layer_matches_the_oracle("h3_veda_sparse_dense_refs", Budgets{0.4, 1.0}, {{"ref_budget_value", "1.0"}}, "0.4");
}

// The decisions that must not change the numbers: how many heads go in one launch, where the scores are made, which job it is.
ZT_TEST(h3_veda, the_chunking_the_score_route_and_the_job_do_not_change_a_bit) {
  const SyntheticBundle b = write_bundle("h3_veda_bits");
  const std::shared_ptr<const VedaPredictor> predictor = open_bundle(b);
  host::Context ctx = mock_context();
  const Case c = make_case(4, 2, 4, 21);

  const Run plain = run_job(ctx, predictor, c);
  ZT_CHECK(plain.stats.device_scores);
  const auto same_bits = [&](const Run& other, const char* what) {
    for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
      ZT_REQUIRE_EQ(other.layers[layer].size(), plain.layers[layer].size());
      const bool equal = std::memcmp(other.layers[layer].data(), plain.layers[layer].data(), plain.layers[layer].size() * sizeof(float)) == 0;
      if (!equal) zt::record_failure(__FILE__, __LINE__, std::string(what) + ": layer " + std::to_string(layer) + " differs from the plain run");
    }
    ZT_CHECK_EQ(other.stats.kept_tiles, plain.stats.kept_tiles);
  };

  VedaOptions one_head_per_launch;
  one_head_per_launch.tiled_bytes = 1;  // fewer bytes than a single head's tiled copy: every chunk is one head
  const Run chunked = run_job(ctx, predictor, c, one_head_per_launch);
  ZT_CHECK(chunked.stats.chunks > plain.stats.chunks);
  same_bits(chunked, "one head per launch");

  VedaOptions host_scores;
  host_scores.host_scores = true;
  const Run on_host = run_job(ctx, predictor, c, host_scores);
  ZT_CHECK(!on_host.stats.device_scores);
  same_bits(on_host, "the scores on the host");

  same_bits(run_job(ctx, predictor, c), "a second job");

  // One module, two jobs, the state of the first gone: the same module begun again gives the same layers and counts afresh.
  Result<std::unique_ptr<H3VedaAttention>> made = H3VedaAttention::create(ctx, predictor);
  ZT_REQUIRE_OK(made);
  for (int round = 0; round < 2; ++round) {
    ZT_REQUIRE_OK(made.value()->begin_job(c.packed, c.veda));
    Outcome o = attend_layer(ctx, *made.value(), c, 1);
    ZT_REQUIRE_OK(o.status);
    ZT_CHECK(std::memcmp(o.out.data(), plain.layers[1].data(), o.out.size() * sizeof(float)) == 0);
    ZT_CHECK_EQ(made.value()->stats().layers, std::uint64_t{1});
    made.value()->end_job();
  }
}

// The two diagnostics: a forced keep ratio is the bundle with that ratio, and the audit measures the sparse layer against the dense one.
ZT_TEST(h3_veda, the_keep_ratio_override_and_the_audit_measure_the_module_against_dense_attention) {
  BundleOptions full_options;
  full_options.keep_ratio = "1.0";
  const std::shared_ptr<const VedaPredictor> full = open_bundle(write_bundle("h3_veda_override_full", full_options));
  const std::shared_ptr<const VedaPredictor> sparse = open_bundle(write_bundle("h3_veda_override_sparse"));  // keep ratio 0.4
  host::Context ctx = mock_context();
  const Case c = make_case(4, 2, 4, 55);

  // The override replaces both budgets: the 0.4 bundle at ratio 1 runs the bits of the bundle that says 1.
  const Run native_full = run_job(ctx, full, c);
  VedaOptions forced;
  forced.keep_ratio = 1.0;
  const Run overridden = run_job(ctx, sparse, c, forced);
  for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
    ZT_CHECK(std::memcmp(overridden.layers[layer].data(), native_full.layers[layer].data(), native_full.layers[layer].size() * sizeof(float)) == 0);
  }
  ZT_CHECK_EQ(overridden.stats.kept_tiles, native_full.stats.kept_tiles);
  ZT_CHECK(overridden.report.find("\"keep_ratio_override\":1.0") != std::string::npos);
  ZT_CHECK(native_full.report.find("keep_ratio_override") == std::string::npos);

  // The audit: every layer, once (the one step is the first and the last). With every tile kept the sparse layer is dense attention.
  VedaOptions audited = forced;
  audited.audit_all = true;
  const Run dense_like = run_job(ctx, sparse, c, audited);
  ZT_REQUIRE_EQ(dense_like.stats.audit.size(), std::size_t{2});
  for (const VedaAudit& a : dense_like.stats.audit) {
    std::printf("    [veda] audit at keep ratio 1: layer %u rel L2 %.3e (target rows %.3e, other rows %.3e), cosine %.6f\n", a.layer, a.rel_l2,
                a.rel_l2_target, a.rel_l2_other, a.cosine);
    ZT_CHECK(a.rel_l2 <= 1e-2);
    ZT_CHECK(a.cosine >= 0.9999);
  }
  // At a budget it is not: the layer differs from dense attention, and the report carries the figures.
  VedaOptions sparse_audit;
  sparse_audit.audit_layers = {1};  // one layer of the two
  const Run measured = run_job(ctx, sparse, c, sparse_audit);
  ZT_REQUIRE_EQ(measured.stats.audit.size(), std::size_t{1});
  ZT_CHECK_EQ(measured.stats.audit[0].layer, 1U);
  std::printf("    [veda] audit at keep ratio 0.4: layer 1 rel L2 %.3e, cosine %.6f\n", measured.stats.audit[0].rel_l2, measured.stats.audit[0].cosine);
  ZT_CHECK(measured.stats.audit[0].rel_l2 > 1e-2);
  ZT_CHECK(measured.stats.audit[0].cosine < 0.9999);
  Result<json::Value> report = json::parse(measured.report);
  ZT_REQUIRE_OK(report);
  const json::Value* audit = report->find("audit");
  ZT_REQUIRE(audit != nullptr && audit->is_array() && audit->as_array().size() == 1);
  const json::Value* rel = audit->as_array()[0].find("rel_l2");
  ZT_REQUIRE(rel != nullptr && rel->is_number());
  ZT_CHECK_NEAR(rel->as_number().f64, measured.stats.audit[0].rel_l2, 1e-4);
}

// The diagnostics that tell a lossy budget from a wrong selection: the weight the selection keeps, the selection made by that weight itself
// (the oracle), the stand-in scores, the per-head audit and the budget the receipt names.
ZT_TEST(h3_veda, the_kept_weight_the_oracle_and_the_stand_in_scores_measure_the_selection) {
  const std::shared_ptr<const VedaPredictor> predictor = open_bundle(write_bundle("h3_veda_selection"));  // keep ratio 0.4
  host::Context ctx = mock_context();
  const Case c = make_case(4, 2, 4, 61);

  VedaOptions measured;
  measured.audit_all = true;
  measured.measure_mass = true;
  const Run predicted = run_job(ctx, predictor, c, measured);
  ZT_REQUIRE_EQ(predicted.stats.audit.size(), std::size_t{2});
  for (const VedaAudit& a : predicted.stats.audit) {
    std::printf("    [veda] the predictor's selection at keep ratio 0.4: layer %u keeps %.3f of the dense weight (target rel L2 %.3f)\n", a.layer, a.mass_kept,
                a.rel_l2_target);
    ZT_CHECK(a.mass_kept > 0.0 && a.mass_kept < 1.0);
    ZT_REQUIRE_EQ(a.head_rel_l2.size(), std::size_t{c.heads});
    for (const double head : a.head_rel_l2) ZT_CHECK(std::isfinite(head) && head >= 0.0);
  }
  ZT_CHECK(predicted.report.find("\"mass_kept\"") != std::string::npos);

  // Every tile kept keeps all of the weight; no measurement asked, none reported.
  VedaOptions everything = measured;
  everything.keep_ratio = 1.0;
  const Run all_kept = run_job(ctx, predictor, c, everything);
  for (const VedaAudit& a : all_kept.stats.audit) ZT_CHECK_NEAR(a.mass_kept, 1.0, 1e-3);
  VedaOptions audit_only;
  audit_only.audit_all = true;
  const Run unmeasured = run_job(ctx, predictor, c, audit_only);
  for (const VedaAudit& a : unmeasured.stats.audit) ZT_CHECK(a.mass_kept < 0.0);
  ZT_CHECK(unmeasured.report.find("mass_kept") == std::string::npos);

  // The oracle chooses the tiles by the weight itself, from the same candidates in the same numbers: it keeps at least what the predictor kept.
  VedaOptions oracle = measured;
  oracle.oracle_scores = true;
  const Run best = run_job(ctx, predictor, c, oracle);
  ZT_REQUIRE_EQ(best.stats.audit.size(), predicted.stats.audit.size());
  for (std::size_t i = 0; i < best.stats.audit.size(); ++i) {
    std::printf("    [veda] the oracle's selection: layer %u keeps %.3f (the predictor's %.3f)\n", best.stats.audit[i].layer, best.stats.audit[i].mass_kept,
                predicted.stats.audit[i].mass_kept);
    ZT_CHECK(best.stats.audit[i].mass_kept >= predicted.stats.audit[i].mass_kept - 1e-6);
  }
  ZT_CHECK_EQ(best.stats.kept_tiles, predicted.stats.kept_tiles);  // the same budget, only the choice differs
  ZT_CHECK(best.report.find("\"scores_override\":\"oracle\"") != std::string::npos);

  // The stand-in scores replace the predictor's on the host: a run of its own, finite, and named in the receipt.
  VedaOptions stand_in;
  stand_in.residual_scores = true;
  const Run residual = run_job(ctx, predictor, c, stand_in);
  ZT_CHECK(!residual.stats.device_scores);
  ZT_CHECK_EQ(residual.stats.kept_tiles, predicted.stats.kept_tiles);
  for (const std::vector<float>& layer : residual.layers) ZT_CHECK(all_finite(layer));
  ZT_CHECK(residual.report.find("\"scores_override\":\"residual\"") != std::string::npos);

  // The budget the receipt names is the ratio of the equal-cost budget: twice the ratio, twice the tiles a query tile keeps.
  VedaOptions fifth;
  fifth.keep_ratio = 0.2;
  VedaOptions two_fifths;
  two_fifths.keep_ratio = 0.4;
  const Run lean = run_job(ctx, predictor, c, fifth);
  const Run rich = run_job(ctx, predictor, c, two_fifths);
  ZT_CHECK(lean.stats.budget_tiles > 0.0);
  ZT_CHECK_NEAR(rich.stats.budget_tiles, 2.0 * lean.stats.budget_tiles, 1e-9);
  ZT_CHECK(lean.stats.video_tiles > 0);
  Result<json::Value> report = json::parse(rich.report);
  ZT_REQUIRE_OK(report);
  const json::Value* named = report->find("budget_tiles_per_query_tile");
  ZT_REQUIRE(named != nullptr && named->is_number());
  ZT_CHECK_NEAR(named->as_number().f64, rich.stats.budget_tiles, 1e-3);
  const json::Value* video_tiles = report->find("video_tiles");
  ZT_REQUIRE(video_tiles != nullptr && video_tiles->is_number());
  ZT_CHECK_EQ(static_cast<std::int64_t>(video_tiles->as_number().f64), rich.stats.video_tiles);
}

// What `auto` asks of the clip: the tile plan on the host, the key tiles the budget gives a video query tile, and the reason when it is too few.
ZT_TEST(h3_veda, the_advice_for_auto_reads_the_budget_of_the_clips_own_tiles) {
  const std::shared_ptr<const VedaPredictor> predictor = open_bundle(write_bundle("h3_veda_advice"));  // keep ratio 0.4
  host::Context ctx = mock_context();
  const Case c = make_case(4, 2, 4, 71, 32, /*with_data=*/false);

  VedaOptions every_job;
  every_job.auto_min_budget_tiles = 0.0;
  Result<std::unique_ptr<H3VedaAttention>> open = H3VedaAttention::create(ctx, predictor, every_job);
  ZT_REQUIRE_OK(open);
  const SparseAdvice serves = open.value()->advise(c.packed, c.veda);
  ZT_CHECK(serves.serves);
  ZT_CHECK(serves.reason.empty());
  ZT_CHECK(serves.budget_tiles > 0.0);
  std::printf("    [veda] advice: the 0.4 bundle gives a video query tile %.2f key tiles on this clip\n", serves.budget_tiles);
  ZT_CHECK_EQ(open.value()->stats().layers, std::uint64_t{0});  // the advice begins nothing: no device state, no stats

  // The number is the one a job that begins reports: one function made both.
  ZT_REQUIRE_OK(open.value()->begin_job(c.packed, c.veda));
  ZT_CHECK_NEAR(open.value()->stats().budget_tiles, serves.budget_tiles, 1e-12);
  open.value()->end_job();

  // A minimum above the budget declines with the numbers in the reason; one at the budget serves.
  VedaOptions strict;
  strict.auto_min_budget_tiles = serves.budget_tiles + 1.0;
  Result<std::unique_ptr<H3VedaAttention>> demanding = H3VedaAttention::create(ctx, predictor, strict);
  ZT_REQUIRE_OK(demanding);
  const SparseAdvice declined = demanding.value()->advise(c.packed, c.veda);
  ZT_CHECK(!declined.serves);
  ZT_CHECK_NEAR(declined.budget_tiles, serves.budget_tiles, 1e-12);
  ZT_CHECK(declined.reason.find("key tiles per video query tile") != std::string::npos);
  ZT_CHECK(declined.reason.find("'veda' by name") != std::string::npos);
  VedaOptions exact;
  exact.auto_min_budget_tiles = serves.budget_tiles;
  Result<std::unique_ptr<H3VedaAttention>> just_enough = H3VedaAttention::create(ctx, predictor, exact);
  ZT_REQUIRE_OK(just_enough);
  ZT_CHECK(just_enough.value()->advise(c.packed, c.veda).serves);

  // A budget that keeps every tile needs no minimum: the sparse attention is dense attention then.
  const std::shared_ptr<const VedaPredictor> everything = open_bundle(write_bundle("h3_veda_advice_full", [] {
    BundleOptions o;
    o.keep_ratio = "1.0";
    return o;
  }()));
  Result<std::unique_ptr<H3VedaAttention>> full = H3VedaAttention::create(ctx, everything, strict);
  ZT_REQUIRE_OK(full);
  ZT_CHECK(full.value()->advise(c.packed, c.veda).serves);

  // A job the plan cannot cover is declined with the module's own reason, where a named 'veda' would fail with it.
  VedaLayout skewed = c.veda;
  skewed.sequence_length += 1;
  const SparseAdvice refused = open.value()->advise(c.packed, skewed);
  ZT_CHECK(!refused.serves);
  ZT_CHECK(refused.reason.find("tokens") != std::string::npos);
  ZT_CHECK_ERR_MSG(open.value()->begin_job(c.packed, skewed), Errc::InvalidArgument, "tokens");
}

// The default is the Lead's ruling of 2026-10-29: `auto` runs dense flash at every length until a visual-quality gate approves the sparse
// attention, so no job is served and the receipt says why, with the budget it did compute. A minimum set on purpose (the diagnostic
// ZETHUS_VEDA_AUTO_MIN_TILES) works as before, and an explicit `veda` was never asked.
ZT_TEST(h3_veda, auto_is_dense_flash_by_default_and_says_so) {
  ZT_CHECK(std::isinf(VedaOptions{}.auto_min_budget_tiles) && VedaOptions{}.auto_min_budget_tiles > 0.0);
  host::Context ctx = mock_context();
  const Case c = make_case(4, 2, 4, 71, 32, /*with_data=*/false);

  const auto advice_of = [&](const char* name, const BundleOptions& bundle_options, VedaOptions options) {
    const std::shared_ptr<const VedaPredictor> predictor = open_bundle(write_bundle(name, bundle_options));
    Result<std::unique_ptr<H3VedaAttention>> made = H3VedaAttention::create(ctx, predictor, options);
    ZT_REQUIRE_OK(made);
    return made.value()->advise(c.packed, c.veda);
  };

  BundleOptions lean;  // the bundle's own budgets
  const SparseAdvice by_default = advice_of("h3_veda_auto_default", lean, VedaOptions{});
  ZT_CHECK(!by_default.serves);
  ZT_CHECK(by_default.budget_tiles > 0.0);  // the number is still the receipt's
  ZT_CHECK(by_default.reason.find("dense flash") != std::string::npos);
  ZT_CHECK(by_default.reason.find("key tiles per video query tile") != std::string::npos);
  ZT_CHECK(by_default.reason.find("'veda' by name") != std::string::npos);

  // a budget that keeps every tile is declined too: `auto` means dense flash, not "the sparse path when it happens to be harmless"
  BundleOptions all;
  all.keep_ratio = "1.0";
  ZT_CHECK(!advice_of("h3_veda_auto_default_full", all, VedaOptions{}).serves);

  // a minimum that was set serves what clears it, as the diagnostic always did
  VedaOptions every_job;
  every_job.auto_min_budget_tiles = 0.0;
  const SparseAdvice measured = advice_of("h3_veda_auto_default_zero", lean, every_job);
  ZT_CHECK(measured.serves);
  ZT_CHECK(measured.reason.empty());
  ZT_CHECK_NEAR(measured.budget_tiles, by_default.budget_tiles, 1e-12);
}

// ============================================================================================================== the refusals

ZT_TEST(h3_veda, what_the_module_cannot_run_is_refused_by_name) {
  const SyntheticBundle b = write_bundle("h3_veda_refusals");
  const std::shared_ptr<const VedaPredictor> predictor = open_bundle(b);
  host::Context ctx = mock_context();
  const Case c = make_case(4, 2, 4, 3);
  Result<std::unique_ptr<H3VedaAttention>> made = H3VedaAttention::create(ctx, predictor);
  ZT_REQUIRE_OK(made);
  H3VedaAttention& module = *made.value();

  // Outside a job there is nothing to attend with.
  ZT_CHECK_ERR_MSG(attend_layer(ctx, module, c, 0).status, Errc::Internal, "outside a job");

  ZT_REQUIRE_OK(module.begin_job(c.packed, c.veda));
  ZT_CHECK_ERR_MSG(attend_layer(ctx, module, c, 0, DType::F32).status, Errc::Unsupported, "bfloat16");
  ZT_CHECK_ERR_MSG(attend_layer(ctx, module, c, 0, DType::BF16, /*spare_row=*/false).status, Errc::InvalidArgument, "spare row");
  {
    const Case three_layers = make_case(4, 3, 4, 3);  // the bundle has two
    ZT_CHECK_ERR_MSG(attend_layer(ctx, module, three_layers, 2).status, Errc::InvalidArgument, "layer 2");
  }
  {
    Case fewer_heads = make_case(2, 1, 4, 3);  // the bundle's heads are four
    ZT_CHECK_ERR_MSG(attend_layer(ctx, module, fewer_heads, 0).status, Errc::Unsupported, "predictor 4 heads");
  }
  {
    Case shorter = c;
    shorter.packed.tokens -= 1;  // the layer's sequence is not the job's
    ZT_CHECK_ERR_MSG(attend_layer(ctx, module, shorter, 0).status, Errc::InvalidArgument, "the job's packed sequence");
  }
  module.end_job();

  // The spans must be the packed sequence's: the target is its last rows.
  VedaLayout wrong = c.veda;
  wrong.target.first -= 1;
  ZT_CHECK_ERR_MSG(module.begin_job(c.packed, wrong), Errc::InvalidArgument, "last rows");
  VedaLayout other_length = c.veda;
  other_length.sequence_length += 1;
  ZT_CHECK_ERR_MSG(module.begin_job(c.packed, other_length), Errc::InvalidArgument, "spans describe");
  module.end_job();

  // A sequence of more tiles than the kernel runs (256): the largest job is a few tiles over.
  const Case huge = make_case(4, 1, 8, 3, 128, /*with_data=*/false);
  ZT_CHECK_ERR_MSG(module.begin_job(huge.packed, huge.veda), Errc::Unsupported, "attention 'flash'");
  module.end_job();
  ZT_CHECK_ERR(H3VedaAttention::create(ctx, nullptr), Errc::InvalidArgument);
}

// ============================================================================================================== the factory

ZT_TEST(h3_veda, the_factory_opens_the_bundle_once_and_names_one_that_is_missing) {
  host::Context ctx = mock_context();
  {
    const SparseAttentionFactory missing = make_veda_factory(zt::scratch_dir() / "h3_veda_nothing_here.safetensors");
    ZT_CHECK_ERR_MSG(missing(ctx), Errc::NotFound, "h3_veda_nothing_here");
    ZT_CHECK_ERR_MSG(missing(ctx), Errc::NotFound, "h3_veda_nothing_here");  // and again: a failed open is not remembered as an open one
  }
  const SyntheticBundle b = write_bundle("h3_veda_factory");
  const SparseAttentionFactory factory = make_veda_factory(b.path);
  const Case c = make_case(4, 2, 4, 33);
  std::vector<std::vector<float>> first;
  for (int job = 0; job < 2; ++job) {
    Result<std::unique_ptr<SparseAttention>> made = factory(ctx);
    ZT_REQUIRE_OK(made);
    SparseAttention& module = *made.value();
    ZT_CHECK_EQ(module.kernel(), std::string("veda"));
    ZT_REQUIRE_OK(module.begin_job(c.packed, c.veda));
    ZT_REQUIRE_OK(module.begin_step(0, 1, 1.0));
    std::vector<std::vector<float>> layers;
    for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
      // the factory hands back the interface; its attend is the module's
      AttentionCall call;
      host::Buffer q = buffer_of(ctx, as_bytes(c.q[layer]));
      host::Buffer k = buffer_of(ctx, as_bytes(c.k[layer]));
      host::Buffer v = buffer_of(ctx, as_bytes(c.v[layer]));
      const std::size_t row = static_cast<std::size_t>(c.heads) * kDim;
      host::Buffer out = buffer_of(ctx, {}, (static_cast<std::uint64_t>(c.packed.tokens) + 1) * row * 2);
      call.context = &ctx;
      call.layer = layer;
      call.tokens = c.packed.tokens;
      call.heads = c.heads;
      call.head_dim = kDim;
      call.activation = DType::BF16;
      call.q = &q;
      call.k = &k;
      call.v = &v;
      call.out = &out;
      ZT_REQUIRE_OK(module.attend(call));
      ZT_REQUIRE_OK(ctx.synchronize());
      std::vector<std::uint16_t> bits(c.packed.tokens * row);
      ZT_REQUIRE_OK(ctx.download(out, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(bits.data()), bits.size() * 2)));
      std::vector<float> values(bits.size());
      for (std::size_t i = 0; i < bits.size(); ++i) values[i] = bf16_to_f32(bits[i]);
      layers.push_back(std::move(values));
    }
    module.end_job();
    if (job == 0) {
      first = std::move(layers);
    } else {
      for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        ZT_CHECK(std::memcmp(layers[layer].data(), first[layer].data(), layers[layer].size() * sizeof(float)) == 0);
      }
    }
  }
}

#else  // ZETHUS_H3_VEDA_HIP

// ======================================================================================================= the card (lease-gated)
//
// The same layer on the AMD plugin (h3_veda_hip_test) and, with ZETHUS_H3_VEDA_CUDA set as well, on the NVIDIA one (h3_veda_cuda_test): the
// plugin's TILE_SCORES, GATHER_TILES, TRIP_POOL, VEDA_SPARSE_ATTN and SCATTER_TILES in the order the glue issues them, with a run of heads that
// does not start at the first (the partial head range of the gather and the scatter), held to the host reference's answer to the same job and to
// the float64 oracle. The bundle is synthetic and small; the real predictor is the gateway session's business.

#ifdef ZETHUS_H3_VEDA_CUDA
#define ZETHUS_VEDA_CARD_TEST(name) ZT_TEST(h3_veda_cuda, name)
#else
#define ZETHUS_VEDA_CARD_TEST(name) ZT_TEST(h3_veda_hip, name)
#endif

namespace {

#ifdef ZETHUS_H3_VEDA_CUDA
constexpr const char* kCardPlugin = "cuda";
#else
constexpr const char* kCardPlugin = "hip";
#endif

host::Context card_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, kCardPlugin));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

double seconds_since(const std::chrono::steady_clock::time_point& begun) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count();
}

std::vector<double> widened(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }

}  // namespace

ZETHUS_VEDA_CARD_TEST(the_card_runs_the_attention_the_host_reference_runs) {
  const SyntheticBundle b = write_bundle("h3_veda_hip_layer");
  const std::shared_ptr<const VedaPredictor> predictor = open_bundle(b);
  host::Context card = card_context();
  host::Context host_ctx = mock_context();
  const Case c = make_case(4, 2, 4, 9);

  const auto card_begun = std::chrono::steady_clock::now();
  const Run on_card = run_job(card, predictor, c);
  const double card_s = seconds_since(card_begun);
  const auto host_begun = std::chrono::steady_clock::now();
  const Run on_host = run_job(host_ctx, predictor, c);
  const double host_s = seconds_since(host_begun);
  std::printf("    [veda %s] 2 layers, %u rows: card %.3f s, host reference %.3f s; device scores %s\n", kCardPlugin, c.packed.tokens, card_s, host_s,
              on_card.stats.device_scores ? "yes" : "no (host reference)");
  ZT_CHECK(on_card.stats.device_scores);  // the plugin answers TILE_SCORES (ABI 1.7)

  const veda::TilePlan& plan = predictor->plans().plans()[0];
  for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
    ZT_REQUIRE(all_finite(on_card.layers[layer]));
    const double to_host = rel_l2(on_card.layers[layer], widened(on_host.layers[layer]));
    const Oracle oracle = oracle_layer(c, b, layer, plan.head_shape, plan.shapes, Budgets{0.4, 0.4});
    const double to_oracle = rel_l2(on_card.layers[layer], oracle.out);
    std::printf("    [veda %s] layer %u: rel L2 %.3e to the host reference's layer, %.3e to the float64 oracle\n", kCardPlugin, layer, to_host, to_oracle);
    ZT_CHECK(to_host <= 8e-3);
    ZT_CHECK(to_oracle <= 1.5e-2);
  }
  // The selections keep what the host's keep, give or take the boundary ties the device scores' last bits can flip.
  const double kept_card = static_cast<double>(on_card.stats.kept_tiles), kept_host = static_cast<double>(on_host.stats.kept_tiles);
  ZT_CHECK(std::fabs(kept_card - kept_host) <= 0.002 * kept_host);
  ZT_CHECK_EQ(on_card.stats.dense_tiles, on_host.stats.dense_tiles);
  ZT_CHECK_EQ(on_card.stats.plan, on_host.stats.plan);
}

ZETHUS_VEDA_CARD_TEST(one_head_per_launch_and_the_scores_on_the_host_leave_the_answer_where_it_was) {
  const SyntheticBundle b = write_bundle("h3_veda_hip_chunks");
  const std::shared_ptr<const VedaPredictor> predictor = open_bundle(b);
  host::Context card = card_context();
  const Case c = make_case(4, 2, 4, 21);
  const Run plain = run_job(card, predictor, c);

  // A chunk of one head runs each head alone: the same kernels over the same rows, so the same bits.
  VedaOptions single;
  single.tiled_bytes = 1;
  const Run chunked = run_job(card, predictor, c, single);
  ZT_CHECK(chunked.stats.chunks > plain.stats.chunks);
  for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
    ZT_CHECK(std::memcmp(chunked.layers[layer].data(), plain.layers[layer].data(), plain.layers[layer].size() * sizeof(float)) == 0);
  }

  // The scores made on the host differ from the card's in their last bits; the tables they select may flip a boundary entry or two.
  VedaOptions on_host;
  on_host.host_scores = true;
  const Run host_scored = run_job(card, predictor, c, on_host);
  ZT_CHECK(!host_scored.stats.device_scores);
  for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
    const double error = rel_l2(host_scored.layers[layer], widened(plain.layers[layer]));
    std::printf("    [veda %s] layer %u: host-scored selection against the card-scored one: rel L2 %.3e\n", kCardPlugin, layer, error);
    ZT_CHECK(error <= 8e-3);
  }

  // A second job on the same context after the first ended: the buffers the first job left are not read.
  const Run again = run_job(card, predictor, c);
  for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
    ZT_CHECK(std::memcmp(again.layers[layer].data(), plain.layers[layer].data(), plain.layers[layer].size() * sizeof(float)) == 0);
  }
}

#endif  // ZETHUS_H3_VEDA_HIP
