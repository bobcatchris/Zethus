// FastH3's VSA attention (Z-148) held to the engine's own, on the inputs the engine ran it with.
//
// The Python engine's probe (native/tools/h3_legacy_probe.py, retired with that engine on 2026-12-20) ran the legacy pipeline's first model call on the baseline job (832 x 480, 175 frames, 30 text tokens: 20,904
// packed rows, 214 tiles of 128, 21 kept per video query tile) and records, for layers 0 and 24, what the engine's VSA policy was handed (the
// query, key, value and gate, [tokens, 56, 128] bfloat16, after the norms and the rotation) and what it returned, and, for more layers, the tile
// ids its top-k chose. This test reads that file (Temp/golden/h3_fasth3_step0_legacy.safetensors) and asks three things of it:
//
//   1. selection: the pooled means, the scores and the host selection (select_vsa_tiles), computed here from the engine's own query and key, pick
//      the engine's tiles, up to the ties that float32 cannot decide;
//   2. definition: the engine's own output is the definition in h3_vsa.hpp (fine attention over the prefix and the kept tiles, plus the gated
//      coarse branch), applied in float64 to the engine's own kept tiles, to the noise of the engine's bfloat16 kernel;
//   3. card: the provider, on the HIP plugin, reproduces the engine's output on the same inputs (GPU lease; skipped without one).
//
// Skipped without the probe's file. The float64 reference runs on a few heads and a stride of the video's query tiles (the whole layer would
// take a TFLOP in double); the provider is compared on every head and every row.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_vsa.hpp"
#include "zethus/core/vsa_layout.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

namespace fs = std::filesystem;
using zethus::vsa::TileLayout;

constexpr std::uint32_t kHeads = 56;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kTile = 128;
constexpr std::uint32_t kRow = kHeads * kDim;
constexpr std::uint32_t kLayers[] = {0, 24};  // the layers the probe records whole
// The engine splits the 56 heads into the chunks that bound its tiled copies at 256 MiB: 38 heads, then 18.
constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 2> kChunks{{{0, 38}, {38, 18}}};
// The baseline job (tools/baselines/h3_fasth3_omni_short.json).
constexpr std::uint32_t kTextTokens = 30;
constexpr std::uint32_t kLatentFrames = 52;
constexpr std::uint32_t kLatentHeight = 30;
constexpr std::uint32_t kLatentWidth = 52;
constexpr std::uint32_t kAudioLatents = 297;
constexpr std::uint32_t kSampleHeads[] = {0, 13, 37, 38, 55};
constexpr std::uint32_t kVideoTileStride = 17;

fs::path golden_file() {
  const char* env = std::getenv("ZETHUS_GOLDEN_DIR");
  const fs::path dir = env != nullptr && *env != '\0' ? fs::path(env) : fs::path(ZETHUS_REPO_ROOT_DIR) / "Temp" / "golden";
  return dir / "h3_fasth3_step0_legacy.safetensors";
}

fs::path plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return fs::path(env);
  return fs::path(ZETHUS_BIN_DIR);
}

zethus::host::Plugin load_plugin(const char* name) {
  zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(plugin_dir(), name));
  if (!plugin) {
    if (plugin.error().code == zethus::Errc::Version) {
      ZT_SKIP(std::string("the ") + name + " plugin in " + plugin_dir().string() + " was built for another ABI revision (" + plugin.error().message + ")");
    }
    zt::fatal(__FILE__, __LINE__, std::string("loading the ") + name + " plugin failed: " + zt::error_text(plugin));
  }
  return std::move(plugin).value();
}

// ----------------------------------------------------------------------------------------------------------------------------- the fixture

struct Fixture {
  std::optional<zethus::SafetensorsFile> file;
  zethus::h3::PackedLayout packed;
  TileLayout layout;
  std::uint32_t tokens{0};
  std::vector<std::uint32_t> tile_of_row;
  std::vector<std::vector<std::uint32_t>> rows_of_tile;
};

const Fixture& fixture() {
  static const Fixture loaded = [] {
    Fixture f;
    const fs::path path = golden_file();
    if (!fs::is_regular_file(path)) {
      ZT_SKIP("the legacy probe's tensors " + path.string() + " are absent (the Python engine that wrote them is deleted; an existing dump is the only source)");
    }
    zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(path);
    ZT_REQUIRE_OK(opened);
    f.file.emplace(std::move(opened).value());

    zethus::h3::LayoutSpec spec;
    spec.text_tags.assign(kTextTokens, static_cast<std::uint8_t>(zethus::h3::kModalityText));
    spec.latent_frames = kLatentFrames;
    spec.latent_height = kLatentHeight;
    spec.latent_width = kLatentWidth;
    spec.audio_latents = kAudioLatents;
    zethus::Result<zethus::h3::PackedLayout> packed = zethus::h3::build_packed_layout(spec);
    ZT_REQUIRE_OK(packed);
    f.packed = std::move(packed).value();
    const zethus::h3::VedaLayout veda = zethus::h3::build_veda_layout(spec, f.packed);
    const zethus::vsa::JobSpans spans = zethus::vsa::job_spans(f.packed, veda);
    zethus::Result<TileLayout> layout = zethus::vsa::build_tile_layout(f.packed.tokens, spans.dense, spans.regions, kTile, 0.9, 0.1);
    ZT_REQUIRE_OK(layout);
    f.layout = std::move(layout).value();
    f.tokens = f.packed.tokens;

    f.tile_of_row.assign(f.tokens, 0);
    f.rows_of_tile.assign(f.layout.n_tiles(), {});
    for (std::size_t slot = 0; slot < f.layout.perm.size(); ++slot) {
      const std::int32_t row = f.layout.perm[slot];
      if (row < 0) continue;
      f.tile_of_row[static_cast<std::size_t>(row)] = static_cast<std::uint32_t>(slot / kTile);
      f.rows_of_tile[slot / kTile].push_back(static_cast<std::uint32_t>(row));
    }
    return f;
  }();
  return loaded;
}

const zethus::TensorInfo& tensor_info(const Fixture& f, const std::string& name) {
  const zethus::TensorInfo* info = f.file->index().find(name);
  if (info == nullptr) ZT_SKIP("the legacy file has no '" + name + "' (it holds only the layers the Python engine's probe recorded, and that probe is retired)");
  return *info;
}

std::span<const std::byte> tensor_bytes(const Fixture& f, const zethus::TensorInfo& info) {
  zethus::Result<std::span<const std::byte>> bytes = f.file->tensor_bytes(info);
  ZT_REQUIRE_OK(bytes);
  return bytes.value();
}

const std::uint16_t* bf16_tensor(const Fixture& f, const std::string& name, std::uint64_t elements) {
  const zethus::TensorInfo& info = tensor_info(f, name);
  if (info.dtype != zethus::DType::BF16 || info.element_count != elements) {
    zt::fatal(__FILE__, __LINE__, "'" + name + "' is not the bfloat16 tensor of " + std::to_string(elements) + " elements this test reads");
  }
  return reinterpret_cast<const std::uint16_t*>(tensor_bytes(f, info).data());
}

// ---------------------------------------------------------------------------------------------------------------------------- one layer

struct Layer {
  std::uint32_t index{0};
  const std::uint16_t* q{nullptr};
  const std::uint16_t* k{nullptr};
  const std::uint16_t* v{nullptr};
  const std::uint16_t* gate{nullptr};
  const std::uint16_t* out{nullptr};
  std::vector<float> qm, km, vm;       // the means of the tiles' real rows, [heads][tiles][128]
  std::vector<float> scores;           // alpha * qm . km^T, [heads][tiles][tiles]
  std::vector<std::int16_t> engine;    // the engine's kept tiles, [heads][video tiles][keep], each row ascending
};

// The mean of the real rows of every tile of x ([tokens, heads, 128] bfloat16), accumulated in float64.
std::vector<float> pooled_means(const Fixture& f, const std::uint16_t* x) {
  const std::uint32_t tiles = f.layout.n_tiles();
  std::vector<double> sum(static_cast<std::size_t>(kHeads) * tiles * kDim, 0.0);
  for (std::size_t slot = 0; slot < f.layout.perm.size(); ++slot) {
    const std::int32_t row = f.layout.perm[slot];
    if (row < 0) continue;
    const std::size_t tile = slot / kTile;
    const std::uint16_t* r = x + static_cast<std::size_t>(row) * kRow;
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      double* s = &sum[(static_cast<std::size_t>(h) * tiles + tile) * kDim];
      for (std::uint32_t d = 0; d < kDim; ++d) s[d] += static_cast<double>(zethus::bf16_to_f32(r[h * kDim + d]));
    }
  }
  std::vector<float> mean(sum.size());
  for (std::uint32_t h = 0; h < kHeads; ++h) {
    for (std::uint32_t t = 0; t < tiles; ++t) {
      const double count = f.layout.valid_count[t];
      for (std::uint32_t d = 0; d < kDim; ++d) {
        const std::size_t at = (static_cast<std::size_t>(h) * tiles + t) * kDim + d;
        mean[at] = static_cast<float>(sum[at] / count);
      }
    }
  }
  return mean;
}

std::vector<float> tile_scores(const Fixture& f, const std::vector<float>& qm, const std::vector<float>& km) {
  const std::uint32_t tiles = f.layout.n_tiles();
  const double alpha = std::pow(static_cast<double>(kDim), -0.5);
  std::vector<float> scores(static_cast<std::size_t>(kHeads) * tiles * tiles);
  for (std::uint32_t h = 0; h < kHeads; ++h) {
    for (std::uint32_t a = 0; a < tiles; ++a) {
      const float* qa = &qm[(static_cast<std::size_t>(h) * tiles + a) * kDim];
      for (std::uint32_t b = 0; b < tiles; ++b) {
        const float* kb = &km[(static_cast<std::size_t>(h) * tiles + b) * kDim];
        double dot = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d) dot += static_cast<double>(qa[d]) * static_cast<double>(kb[d]);
        scores[(static_cast<std::size_t>(h) * tiles + a) * tiles + b] = static_cast<float>(dot * alpha);
      }
    }
  }
  return scores;
}

// The engine's own kept tile ids of a layer (the probe recorded the policy's top-k, which leaves a row in score order), sorted ascending.
std::vector<std::int16_t> engine_kept(const Fixture& f, std::uint32_t layer) {
  const std::uint32_t video = f.layout.n_video_tiles(), keep = f.layout.keep_total();
  std::vector<std::int16_t> all(static_cast<std::size_t>(kHeads) * video * keep);
  for (const auto& [first, count] : kChunks) {
    // The name is a variable of its own: tensor_info returns a reference, and GCC (-Wdangling-reference) will not take that
    // for granted when the argument is a temporary.
    const std::string name = "vsa_top." + std::to_string(layer) + "." + std::to_string(first);
    const zethus::TensorInfo& info = tensor_info(f, name);
    const std::uint64_t want = static_cast<std::uint64_t>(count) * video * keep;
    if (info.dtype != zethus::DType::I16 || info.element_count != want) {
      zt::fatal(__FILE__, __LINE__, "the engine's kept tiles of layer " + std::to_string(layer) + " heads " + std::to_string(first) + ".. are not " +
                                        std::to_string(count) + " x " + std::to_string(video) + " x " + std::to_string(keep) + " int16");
    }
    std::memcpy(&all[static_cast<std::size_t>(first) * video * keep], tensor_bytes(f, info).data(), want * sizeof(std::int16_t));
  }
  for (std::size_t row = 0; row < static_cast<std::size_t>(kHeads) * video; ++row) {
    const auto begin = all.begin() + static_cast<std::ptrdiff_t>(row * keep);
    std::sort(begin, begin + static_cast<std::ptrdiff_t>(keep));
  }
  return all;
}

Layer load_layer(const Fixture& f, std::uint32_t layer) {
  Layer l;
  l.index = layer;
  const std::uint64_t elements = static_cast<std::uint64_t>(f.tokens) * kRow;
  const std::string stem = "vsa_io." + std::to_string(layer) + ".0.";
  l.q = bf16_tensor(f, stem + "q", elements);
  l.k = bf16_tensor(f, stem + "k", elements);
  l.v = bf16_tensor(f, stem + "v", elements);
  l.gate = bf16_tensor(f, stem + "gate", elements);
  l.out = bf16_tensor(f, stem + "out", elements);
  l.qm = pooled_means(f, l.q);
  l.km = pooled_means(f, l.k);
  l.vm = pooled_means(f, l.v);
  l.scores = tile_scores(f, l.qm, l.km);
  l.engine = engine_kept(f, layer);
  return l;
}

// --------------------------------------------------------------------------------------------------------------------------- measuring

struct Error {
  double num{0.0}, den{0.0};
  void add(double got, double want) {
    num += (got - want) * (got - want);
    den += want * want;
  }
  double rel() const { return den > 0.0 ? std::sqrt(num / den) : 0.0; }
};

// text rows, audio rows, video rows
struct Regions {
  Error text, audio, video;
  Error& of(const Fixture& f, std::uint32_t row) { return row < f.packed.audio_start ? text : (row < f.packed.video_start ? audio : video); }
};

std::string regions_text(const Regions& r) {
  return zethus::strf("text %.2e audio %.2e video %.2e", r.text.rel(), r.audio.rel(), r.video.rel());
}

// One head's attention rows by the definition, in float64, with `kept` the key tiles of every video query tile of this head ([video tiles][keep]).
std::vector<double> oracle_rows(const Fixture& f, const Layer& l, std::uint32_t head, std::span<const std::uint32_t> rows, const std::int16_t* kept) {
  const TileLayout& L = f.layout;
  const std::uint32_t tiles = L.n_tiles(), prefix = L.n_prefix_tiles, keep = L.keep_total();
  const double scale = std::pow(static_cast<double>(kDim), -0.5);
  std::vector<double> kd(static_cast<std::size_t>(f.tokens) * kDim), vd(kd.size());
  for (std::uint32_t r = 0; r < f.tokens; ++r) {
    for (std::uint32_t d = 0; d < kDim; ++d) {
      kd[static_cast<std::size_t>(r) * kDim + d] = static_cast<double>(zethus::bf16_to_f32(l.k[static_cast<std::size_t>(r) * kRow + head * kDim + d]));
      vd[static_cast<std::size_t>(r) * kDim + d] = static_cast<double>(zethus::bf16_to_f32(l.v[static_cast<std::size_t>(r) * kRow + head * kDim + d]));
    }
  }
  std::vector<double> out(rows.size() * kDim);
  std::vector<std::uint32_t> keys;
  std::vector<double> logits, weights(tiles);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const std::uint32_t r = rows[i];
    const std::uint32_t tq = f.tile_of_row[r];
    keys.clear();
    if (tq < prefix) {
      keys.resize(f.tokens);
      std::iota(keys.begin(), keys.end(), 0U);
    } else {
      for (std::uint32_t t = 0; t < prefix; ++t) keys.insert(keys.end(), f.rows_of_tile[t].begin(), f.rows_of_tile[t].end());
      for (std::uint32_t n = 0; n < keep; ++n) {
        const std::uint32_t t = static_cast<std::uint32_t>(kept[static_cast<std::size_t>(tq - prefix) * keep + n]);
        keys.insert(keys.end(), f.rows_of_tile[t].begin(), f.rows_of_tile[t].end());
      }
    }
    std::array<double, kDim> query{};
    for (std::uint32_t d = 0; d < kDim; ++d) query[d] = static_cast<double>(zethus::bf16_to_f32(l.q[static_cast<std::size_t>(r) * kRow + head * kDim + d]));
    logits.resize(keys.size());
    double top = -std::numeric_limits<double>::infinity();
    for (std::size_t c = 0; c < keys.size(); ++c) {
      const double* key = &kd[static_cast<std::size_t>(keys[c]) * kDim];
      double dot = 0.0;
      for (std::uint32_t d = 0; d < kDim; ++d) dot += query[d] * key[d];
      logits[c] = dot * scale;
      top = std::max(top, logits[c]);
    }
    double denominator = 0.0;
    for (double& x : logits) {
      x = std::exp(x - top);
      denominator += x;
    }
    std::array<double, kDim> fine{};
    for (std::size_t c = 0; c < keys.size(); ++c) {
      const double p = logits[c] / denominator;
      const double* value = &vd[static_cast<std::size_t>(keys[c]) * kDim];
      for (std::uint32_t d = 0; d < kDim; ++d) fine[d] += p * value[d];
    }
    // the coarse branch: the softmax of the tile's score row over every tile, against the tiles' mean values
    const float* score_row = &l.scores[(static_cast<std::size_t>(head) * tiles + tq) * tiles];
    double high = -std::numeric_limits<double>::infinity();
    for (std::uint32_t t = 0; t < tiles; ++t) high = std::max(high, static_cast<double>(score_row[t]));
    double total = 0.0;
    for (std::uint32_t t = 0; t < tiles; ++t) {
      weights[t] = std::exp(static_cast<double>(score_row[t]) - high);
      total += weights[t];
    }
    std::array<double, kDim> coarse{};
    for (std::uint32_t t = 0; t < tiles; ++t) {
      const double w = weights[t] / total;
      const float* mean = &l.vm[(static_cast<std::size_t>(head) * tiles + t) * kDim];
      for (std::uint32_t d = 0; d < kDim; ++d) coarse[d] += w * static_cast<double>(mean[d]);
    }
    for (std::uint32_t d = 0; d < kDim; ++d) {
      const double gate = static_cast<double>(zethus::bf16_to_f32(l.gate[static_cast<std::size_t>(r) * kRow + head * kDim + d]));
      out[i * kDim + d] = fine[d] + coarse[d] * gate;
    }
  }
  return out;
}

// The rows the float64 reference runs on: the text and the audio (every key), and a stride of the video's query tiles (every row of each).
std::vector<std::uint32_t> sample_rows(const Fixture& f) {
  std::vector<std::uint32_t> rows(f.packed.video_start);
  std::iota(rows.begin(), rows.end(), 0U);
  const std::uint32_t tiles = f.layout.n_tiles();
  std::vector<std::uint32_t> chosen;
  for (std::uint32_t t = f.layout.n_prefix_tiles; t < tiles; t += kVideoTileStride) chosen.push_back(t);
  if (chosen.back() != tiles - 1) chosen.push_back(tiles - 1);
  for (const std::uint32_t t : chosen) rows.insert(rows.end(), f.rows_of_tile[t].begin(), f.rows_of_tile[t].end());
  return rows;
}

// What the host selection picks from a layer's own scores, in the layout of Layer::engine.
std::vector<std::int16_t> host_kept(const Fixture& f, const Layer& l) {
  const TileLayout& L = f.layout;
  const std::uint32_t tiles = L.n_tiles(), prefix = L.n_prefix_tiles, video = L.n_video_tiles(), keep = L.keep_total();
  zethus::h3::VsaTables tables;
  zethus::h3::prepare_vsa_tables(L, kHeads, tables);
  ZT_REQUIRE_OK(zethus::h3::select_vsa_tiles(L, l.scores, kHeads, tables));
  std::vector<std::int16_t> mine(static_cast<std::size_t>(kHeads) * video * keep);
  for (std::uint32_t h = 0; h < kHeads; ++h) {
    for (std::uint32_t t = 0; t < video; ++t) {
      const std::int32_t* row = &tables.index[(static_cast<std::size_t>(h) * tiles + prefix + t) * tiles + prefix];
      for (std::uint32_t n = 0; n < keep; ++n) mine[(static_cast<std::size_t>(h) * video + t) * keep + n] = static_cast<std::int16_t>(row[n]);
    }
  }
  return mine;
}

double quantile(std::vector<double> values, double q) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  return values[static_cast<std::size_t>(q * static_cast<double>(values.size() - 1))];
}

}  // namespace

// --------------------------------------------------------------------------------------------------------------------------------- tests

ZT_TEST(h3_vsa_legacy, the_layout_is_the_engines_and_the_host_selection_picks_its_tiles) {
  const Fixture& f = fixture();
  const std::uint32_t tiles = f.layout.n_tiles(), prefix = f.layout.n_prefix_tiles, video = f.layout.n_video_tiles(), keep = f.layout.keep_total();
  std::printf("    [vsa legacy] the baseline job: %u rows, %u tiles (%u prefix, %u video), %u kept per video query tile, %zu regions\n", f.tokens, tiles,
              prefix, video, keep, f.layout.regions.size());
  ZT_CHECK_EQ(f.tokens, 20904U);
  ZT_CHECK_EQ(tiles, 214U);
  ZT_CHECK_EQ(prefix, 6U);
  ZT_CHECK_EQ(keep, 21U);

  for (const std::uint32_t layer : kLayers) {
    const Layer l = load_layer(f, layer);
    const std::vector<std::int16_t> mine = host_kept(f, l);
    std::size_t identical = 0, rows = 0, ids_in_common = 0;
    std::vector<double> shortfall;  // by the host's scores, how far the engine's set is below the best set: min kept - max dropped (<= 0 when different)
    std::vector<double> relative;   // the same in units of the score row's spread
    std::array<std::size_t, 2> differing_by_chunk{};
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      for (std::uint32_t t = 0; t < video; ++t) {
        ++rows;
        const std::int16_t* a = &l.engine[(static_cast<std::size_t>(h) * video + t) * keep];
        const std::int16_t* b = &mine[(static_cast<std::size_t>(h) * video + t) * keep];
        std::size_t common = 0;
        for (std::uint32_t i = 0, j = 0; i < keep && j < keep;) {
          if (a[i] == b[j]) { ++common; ++i; ++j; }
          else if (a[i] < b[j]) ++i;
          else ++j;
        }
        ids_in_common += common;
        if (common == keep) { ++identical; continue; }
        ++differing_by_chunk[h < kChunks[1].first ? 0 : 1];
        const float* score_row = &l.scores[(static_cast<std::size_t>(h) * tiles + prefix + t) * tiles];
        std::vector<bool> in_engine(tiles, false);
        for (std::uint32_t i = 0; i < keep; ++i) in_engine[static_cast<std::size_t>(a[i])] = true;
        double lowest_kept = std::numeric_limits<double>::infinity(), highest_dropped = -std::numeric_limits<double>::infinity();
        double mean = 0.0, square = 0.0;
        for (std::uint32_t c = prefix; c < tiles; ++c) {
          const double s = score_row[c];
          mean += s;
          square += s * s;
          if (in_engine[c]) lowest_kept = std::min(lowest_kept, s); else highest_dropped = std::max(highest_dropped, s);
        }
        mean /= video;
        const double spread = std::sqrt(std::max(0.0, square / video - mean * mean));
        shortfall.push_back(lowest_kept - highest_dropped);
        relative.push_back(spread > 0.0 ? (lowest_kept - highest_dropped) / spread : 0.0);
      }
    }
    std::printf("    [vsa legacy] layer %u selection: %zu of %zu (head, query tile) rows pick exactly the engine's %u tiles (%.4f%%), %.5f%% of the ids agree; "
                "the %zu that differ (%zu in heads 0-37, %zu in heads 38-55): the engine's set sits %.3e (median) / %.3e (worst) below the best set, "
                "%.3e / %.3e of the row's spread\n",
                layer, identical, rows, keep, 100.0 * static_cast<double>(identical) / static_cast<double>(rows),
                100.0 * static_cast<double>(ids_in_common) / static_cast<double>(rows * keep), rows - identical, differing_by_chunk[0], differing_by_chunk[1],
                -quantile(shortfall, 0.5), -quantile(shortfall, 0.0), -quantile(relative, 0.5), -quantile(relative, 0.0));
    ZT_CHECK(identical * 1000 >= rows * 999);  // ties and float32 noise may move a few; a different rule moves far more
  }
}

ZT_TEST(h3_vsa_legacy, the_engines_output_is_the_definition_applied_to_its_own_kept_tiles) {
  const Fixture& f = fixture();
  const std::vector<std::uint32_t> rows = sample_rows(f);
  for (const std::uint32_t layer : kLayers) {
    const Layer l = load_layer(f, layer);
    const std::uint32_t video = f.layout.n_video_tiles(), keep = f.layout.keep_total();
    std::vector<std::vector<double>> results(std::size(kSampleHeads));
    std::vector<std::thread> workers;
    for (std::size_t i = 0; i < std::size(kSampleHeads); ++i) {
      workers.emplace_back([&, i] { results[i] = oracle_rows(f, l, kSampleHeads[i], rows, &l.engine[static_cast<std::size_t>(kSampleHeads[i]) * video * keep]); });
    }
    for (std::thread& t : workers) t.join();
    Regions all;
    for (std::size_t i = 0; i < std::size(kSampleHeads); ++i) {
      Regions per_head;
      for (std::size_t n = 0; n < rows.size(); ++n) {
        for (std::uint32_t d = 0; d < kDim; ++d) {
          const double want = static_cast<double>(zethus::bf16_to_f32(l.out[static_cast<std::size_t>(rows[n]) * kRow + kSampleHeads[i] * kDim + d]));
          per_head.of(f, rows[n]).add(results[i][n * kDim + d], want);
          all.of(f, rows[n]).add(results[i][n * kDim + d], want);
        }
      }
      std::printf("    [vsa legacy] layer %u head %2u: the definition on the engine's tiles against the engine's output: %s\n", layer, kSampleHeads[i],
                  regions_text(per_head).c_str());
    }
    std::printf("    [vsa legacy] layer %u, %zu heads x %zu rows: %s\n", layer, std::size(kSampleHeads), rows.size(), regions_text(all).c_str());
    ZT_CHECK(all.text.rel() <= 2e-2);
    ZT_CHECK(all.audio.rel() <= 2e-2);
    ZT_CHECK(all.video.rel() <= 2e-2);
  }
}

ZT_TEST(h3_vsa_legacy, the_provider_on_the_card_reproduces_the_engines_layer) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const Fixture& f = fixture();
  const std::vector<std::uint32_t> rows = sample_rows(f);
  const std::uint32_t video = f.layout.n_video_tiles(), keep = f.layout.keep_total();

  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context& ctx = created.value();

  zethus::h3::LayoutSpec spec;
  spec.text_tags.assign(kTextTokens, static_cast<std::uint8_t>(zethus::h3::kModalityText));
  spec.latent_frames = kLatentFrames;
  spec.latent_height = kLatentHeight;
  spec.latent_width = kLatentWidth;
  spec.audio_latents = kAudioLatents;
  const zethus::h3::VedaLayout veda = zethus::h3::build_veda_layout(spec, f.packed);

  zethus::h3::VsaOptions options;  // the checkpoint's contract: tiles of 128, sparsity 0.9, reference keep rate 0.1, 256 MiB of tiled copies
  zethus::Result<std::unique_ptr<zethus::h3::H3VsaAttention>> made = zethus::h3::H3VsaAttention::create(ctx, options);
  ZT_REQUIRE_OK(made);
  zethus::h3::H3VsaAttention& module = *made.value();
  ZT_REQUIRE_OK(module.begin_job(f.packed, veda));
  ZT_REQUIRE_OK(module.begin_step(0, 8, 0.0));

  const std::uint64_t bytes = static_cast<std::uint64_t>(f.tokens) * kRow * 2;
  const auto allocate = [&ctx](std::uint64_t n) {
    zethus::Result<zethus::host::Buffer> buffer = ctx.allocate(n);
    ZT_REQUIRE_OK(buffer);
    return std::move(buffer).value();
  };
  const auto upload = [&](const std::uint16_t* host) {
    zethus::host::Buffer buffer = allocate(bytes);
    ZT_REQUIRE_OK(ctx.upload(buffer, 0, std::span<const std::byte>(reinterpret_cast<const std::byte*>(host), bytes)));
    return buffer;
  };

  for (const std::uint32_t layer : kLayers) {
    const Layer l = load_layer(f, layer);
    zethus::host::Buffer dev_q = upload(l.q), dev_k = upload(l.k), dev_v = upload(l.v), dev_gate = upload(l.gate);
    zethus::host::Buffer dev_out = allocate(bytes + kRow * 2);  // the spare row the scatter parks the padding slots in
    zethus::h3::AttentionCall call;
    call.context = &ctx;
    call.layer = layer;
    call.tokens = f.tokens;
    call.heads = kHeads;
    call.head_dim = kDim;
    call.activation = zethus::DType::BF16;
    call.q = &dev_q;
    call.k = &dev_k;
    call.v = &dev_v;
    call.out = &dev_out;
    call.gate = &dev_gate;
    const auto started = std::chrono::steady_clock::now();
    ZT_REQUIRE_OK(module.attend(call));
    ZT_REQUIRE_OK(ctx.synchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    std::vector<std::uint16_t> got(static_cast<std::size_t>(f.tokens) * kRow);
    ZT_REQUIRE_OK(ctx.download(dev_out, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(got.data()), bytes)));

    // every head, every row, against the engine's output; the first chunk of heads and the second apart
    Regions everything;
    std::array<Regions, 2> by_chunk;
    for (std::uint32_t r = 0; r < f.tokens; ++r) {
      for (std::uint32_t c = 0; c < kRow; ++c) {
        const double g = static_cast<double>(zethus::bf16_to_f32(got[static_cast<std::size_t>(r) * kRow + c]));
        const double w = static_cast<double>(zethus::bf16_to_f32(l.out[static_cast<std::size_t>(r) * kRow + c]));
        everything.of(f, r).add(g, w);
        by_chunk[c / kDim < kChunks[1].first ? 0 : 1].of(f, r).add(g, w);
      }
    }
    std::printf("    [vsa legacy] layer %u on the card (%.0f ms, %llu chunks): against the engine's output, every head and row: %s; heads 0-37: %s; heads 38-55: %s\n",
                layer, ms, static_cast<unsigned long long>(module.stats().chunks), regions_text(everything).c_str(), regions_text(by_chunk[0]).c_str(),
                regions_text(by_chunk[1]).c_str());

    // the card against the definition on the host's own selection and on the engine's, on the sampled heads: what is the selection, what is the math
    const std::vector<std::int16_t> mine = host_kept(f, l);
    Regions on_host_tiles, on_engine_tiles, engine_on_host_tiles;
    for (const std::uint32_t head : kSampleHeads) {
      const std::vector<double> by_host = oracle_rows(f, l, head, rows, &mine[static_cast<std::size_t>(head) * video * keep]);
      const std::vector<double> by_engine = oracle_rows(f, l, head, rows, &l.engine[static_cast<std::size_t>(head) * video * keep]);
      for (std::size_t n = 0; n < rows.size(); ++n) {
        for (std::uint32_t d = 0; d < kDim; ++d) {
          const std::size_t at = static_cast<std::size_t>(rows[n]) * kRow + head * kDim + d;
          const double g = static_cast<double>(zethus::bf16_to_f32(got[at]));
          const double w = static_cast<double>(zethus::bf16_to_f32(l.out[at]));
          on_host_tiles.of(f, rows[n]).add(g, by_host[n * kDim + d]);
          on_engine_tiles.of(f, rows[n]).add(g, by_engine[n * kDim + d]);
          engine_on_host_tiles.of(f, rows[n]).add(w, by_host[n * kDim + d]);
        }
      }
    }
    std::printf("    [vsa legacy] layer %u, sampled heads: card against the definition on the host's tiles: %s; on the engine's tiles: %s; "
                "(the engine's output against the definition on the host's tiles: %s)\n",
                layer, regions_text(on_host_tiles).c_str(), regions_text(on_engine_tiles).c_str(), regions_text(engine_on_host_tiles).c_str());
    ZT_CHECK(on_host_tiles.text.rel() <= 1e-2);
    ZT_CHECK(on_host_tiles.audio.rel() <= 1e-2);
    ZT_CHECK(on_host_tiles.video.rel() <= 1e-2);
    ZT_CHECK(everything.video.rel() <= 2e-2);
    ZT_CHECK(everything.audio.rel() <= 2e-2);
    ZT_CHECK(everything.text.rel() <= 2e-2);
  }
  module.end_job();
}
