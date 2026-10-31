// The Veda sparse attention of the MiniMax H3 transformer: see h3_veda.hpp for what one layer does and why.

#include "zethus/core/h3_veda.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <numbers>
#include <optional>
#include <set>
#include <utility>

#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus/veda/layout.hpp"
#include "zethus/veda/plan.hpp"
#include "zethus/veda/predictor.hpp"
#include "zethus/veda/selection.hpp"

namespace zethus::h3 {

namespace {

constexpr std::int64_t kTileRows = veda::kTile;
constexpr std::size_t kTileRowsU = static_cast<std::size_t>(veda::kTile);
// An extent or an index held as int64_t (the op descriptor's type) as the size_t that sizes and indexes a container: the conversion the
// compiler made implicitly, written out so that a product of signed and unsigned operands reads the same under every -Wsign-conversion.
constexpr std::size_t uz(std::int64_t value) noexcept { return static_cast<std::size_t>(value); }
// The sparse kernel's limit: a sequence of at most 256 tiles of 128 rows (ABI 1.4, VEDA_SPARSE_ATTN).
constexpr std::int64_t kMaxTiles = 256;
constexpr std::uint64_t kBf16Bytes = 2;
constexpr std::uint64_t kF32Bytes = 4;
constexpr std::uint64_t kI32Bytes = 4;
constexpr std::uint64_t kMinBufferBytes = 16;

Error with_context(Error error, const std::string& prefix) {
  error.message = prefix + ": " + error.message;
  return error;
}

template <class T>
std::span<const std::byte> bytes_of(const std::vector<T>& v) {
  return {reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(T)};
}

template <class T>
std::span<std::byte> writable_bytes_of(std::vector<T>& v) {
  return {reinterpret_cast<std::byte*>(v.data()), v.size() * sizeof(T)};
}

Result<host::Buffer> allocate(host::Context& ctx, std::uint64_t bytes) { return ctx.allocate(std::max(bytes, kMinBufferBytes)); }

// ------------------------------------------------------------------------------------------------------------ the metadata

const std::string* metadata(const SafetensorsIndex& index, std::string_view key) { return index.find_metadata(key); }

Result<std::uint32_t> metadata_count(const SafetensorsIndex& index, std::string_view key, const std::string& where) {
  const std::string* text = metadata(index, key);
  if (text == nullptr) return make_error(Errc::Corrupt, strf("%s has no '%s' metadata", where.c_str(), std::string(key).c_str()));
  char* end = nullptr;
  const unsigned long long value = std::strtoull(text->c_str(), &end, 10);
  if (text->empty() || end != text->c_str() + text->size() || value == 0 || value > 100000ULL) {
    return make_error(Errc::Corrupt, strf("%s: metadata '%s' is '%s', a count was expected", where.c_str(), std::string(key).c_str(), text->c_str()));
  }
  return static_cast<std::uint32_t>(value);
}

// The keep budget of one column block: `<prefix>_budget_kind` ("ratio", or "tiles") and `<prefix>_budget_value`, the value falling back to
// the bundle's keep_ratio (0.1), as the engine's _budget reads them.
Result<veda::Budget> read_budget(const SafetensorsIndex& index, const char* prefix, const std::string& where) {
  std::string kind = "ratio";
  if (const std::string* k = metadata(index, strf("%s_budget_kind", prefix))) kind = *k;
  std::string text = "0.1";
  if (const std::string* v = metadata(index, strf("%s_budget_value", prefix))) {
    text = *v;
  } else if (const std::string* r = metadata(index, "keep_ratio")) {
    text = *r;
  }
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(value) || value <= 0.0) {
    return make_error(Errc::Corrupt, strf("%s: the %s budget value '%s' is not a positive number", where.c_str(), prefix, text.c_str()));
  }
  if (kind == "ratio") return veda::Budget::of_ratio(value);
  if (kind == "tiles") return veda::Budget::of_tiles(value);
  return make_error(Errc::Unsupported, strf("%s: the %s budget kind '%s' is not 'ratio' or 'tiles'", where.c_str(), prefix, kind.c_str()));
}

std::string weight_name(std::uint32_t layer, std::uint32_t head, char which, const char* leaf) {
  return strf("blocks.%u.attn.veda.heads.%u.proj_%c.%s", layer, head, which, leaf);
}

}  // namespace

// ------------------------------------------------------------------------------------------------------ the predictor checkpoint

struct VedaPredictor::Impl {
  Impl(SafetensorsFile f) : file(std::move(f)) {}
  SafetensorsFile file;
  std::filesystem::path path;
  std::uint32_t layers{0};
  std::uint32_t heads{0};
  bool rotated{false};
  veda::PlanTable plans;
  veda::Budget generated;
  veda::Budget reference;
  // The tensors of every (layer, head, q|k): the weight's and the scale's index into the file's tensor table.
  struct Pair {
    std::uint32_t weight{0};
    std::uint32_t scale{0};
  };
  std::vector<Pair> pairs;  // [layer][head][q, k]

  const Pair& pair(std::uint32_t layer, std::uint32_t head, bool key) const { return pairs[(static_cast<std::size_t>(layer) * heads + head) * 2 + (key ? 1 : 0)]; }
};

VedaPredictor::VedaPredictor(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VedaPredictor::VedaPredictor(VedaPredictor&&) noexcept = default;
VedaPredictor& VedaPredictor::operator=(VedaPredictor&&) noexcept = default;
VedaPredictor::~VedaPredictor() = default;

const std::filesystem::path& VedaPredictor::path() const noexcept { return impl_->path; }
std::uint32_t VedaPredictor::layers() const noexcept { return impl_->layers; }
std::uint32_t VedaPredictor::heads() const noexcept { return impl_->heads; }
bool VedaPredictor::rotated() const noexcept { return impl_->rotated; }
const veda::PlanTable& VedaPredictor::plans() const noexcept { return impl_->plans; }
const veda::Budget& VedaPredictor::generated_budget() const noexcept { return impl_->generated; }
const veda::Budget& VedaPredictor::reference_budget() const noexcept { return impl_->reference; }

Result<std::shared_ptr<const VedaPredictor>> VedaPredictor::open(const std::filesystem::path& path) {
  const std::string where = strf("Veda predictor '%s'", path.string().c_str());
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  if (!opened) return with_context(std::move(opened).take_error(), where);
  auto impl = std::make_unique<Impl>(std::move(opened).value());
  impl->path = path;
  const SafetensorsIndex& index = impl->file.index();

  const std::string* format = metadata(index, "format");
  if (format == nullptr || *format != kVedaPredictorFormat) {
    return make_error(Errc::InvalidArgument, strf("%s is not a Veda predictor bundle: its format is '%s', not '%s'", where.c_str(),
                                                  format == nullptr ? "(none)" : format->c_str(), std::string(kVedaPredictorFormat).c_str()));
  }
  Result<std::uint32_t> layers = metadata_count(index, "num_layers", where);
  if (!layers) return std::move(layers).take_error();
  Result<std::uint32_t> heads = metadata_count(index, "num_heads", where);
  if (!heads) return std::move(heads).take_error();
  Result<std::uint32_t> head_dim = metadata_count(index, "head_dim", where);
  if (!head_dim) return std::move(head_dim).take_error();
  if (*head_dim != kVedaHeadDim) {
    return make_error(Errc::Unsupported, strf("%s has heads of %u channels; the Veda attention runs heads of %u", where.c_str(), *head_dim, kVedaHeadDim));
  }
  impl->layers = *layers;
  impl->heads = *heads;

  const std::string* plans = metadata(index, "plans");
  if (plans == nullptr) return make_error(Errc::Corrupt, where + " has no 'plans' metadata");
  Result<veda::PlanTable> table = veda::PlanTable::parse(*plans);
  if (!table) return with_context(std::move(table).take_error(), where + " plans");
  impl->plans = std::move(table).value();
  if (impl->plans.plans().empty()) return make_error(Errc::Corrupt, where + " carries no tile plan");
  for (const veda::TilePlan& plan : impl->plans.plans()) {
    bool shaped = plan.head_shape.size() == impl->layers && !plan.shapes.empty();
    for (const std::vector<std::int32_t>& row : plan.head_shape) {
      shaped = shaped && row.size() == impl->heads;
      for (const std::int32_t entry : row) shaped = shaped && entry >= 0 && static_cast<std::size_t>(entry) < plan.shapes.size();
    }
    for (const veda::TileShape& shape : plan.shapes) shaped = shaped && shape.valid();
    if (!shaped) {
      return make_error(Errc::Corrupt, strf("%s: plan '%s' is not %u layers of %u heads over its own shapes", where.c_str(), plan.name.c_str(),
                                            impl->layers, impl->heads));
    }
  }

  Result<veda::Budget> generated = read_budget(index, "target", where);
  if (!generated) return std::move(generated).take_error();
  Result<veda::Budget> reference = read_budget(index, "ref", where);
  if (!reference) return std::move(reference).take_error();
  impl->generated = *generated;
  impl->reference = *reference;

  // Every tensor the attention will read, before the first job: INT8 [128, 384] weights and FP32 [128] scales.
  impl->pairs.resize(static_cast<std::size_t>(impl->layers) * impl->heads * 2);
  for (std::uint32_t layer = 0; layer < impl->layers; ++layer) {
    for (std::uint32_t head = 0; head < impl->heads; ++head) {
      for (const bool key : {false, true}) {
        const char which = key ? 'k' : 'q';
        const std::string weight_key = weight_name(layer, head, which, "weight");
        const std::string scale_key = weight_name(layer, head, which, "weight_scale");
        const auto w = index.by_name.find(weight_key);
        const auto s = index.by_name.find(scale_key);
        if (w == index.by_name.end()) return make_error(Errc::NotFound, strf("%s has no tensor '%s'", where.c_str(), weight_key.c_str()));
        if (s == index.by_name.end()) return make_error(Errc::NotFound, strf("%s has no tensor '%s'", where.c_str(), scale_key.c_str()));
        const TensorInfo& weight = index.tensors[w->second];
        const TensorInfo& scale = index.tensors[s->second];
        if (weight.dtype != DType::I8 || weight.rank != 2 || weight.dims[0] != kVedaHeadDim || weight.dims[1] != kVedaFeatures) {
          return make_error(Errc::Corrupt, strf("%s: '%s' must be int8 [%u, %u]", where.c_str(), weight_key.c_str(), kVedaHeadDim, kVedaFeatures));
        }
        if (scale.dtype != DType::F32 || scale.element_count != kVedaHeadDim) {
          return make_error(Errc::Corrupt, strf("%s: '%s' must be %u float32 scales (one per output row)", where.c_str(), scale_key.c_str(), kVedaHeadDim));
        }
        impl->pairs[(static_cast<std::size_t>(layer) * impl->heads + head) * 2 + (key ? 1 : 0)] = {w->second, s->second};
      }
    }
  }

  // The rotation of the features: the checkpoint's ConvRot, which the quantization record of every weight says (int8_tensorwise, convrot,
  // a group of 64). Read from the first weight's record; the metadata's quantization format is the fallback when a bundle carries none.
  bool rotated = false;
  if (const std::string* quantization = metadata(index, "quantization_format")) rotated = *quantization == "int8_convrot";
  if (const auto record = index.by_name.find(weight_name(0, 0, 'q', "comfy_quant")); record != index.by_name.end()) {
    Result<std::span<const std::byte>> raw = impl->file.tensor_bytes(index.tensors[record->second]);
    if (!raw) return with_context(std::move(raw).take_error(), where);
    Result<json::Value> parsed = json::parse(std::string_view(reinterpret_cast<const char*>(raw->data()), raw->size()));
    if (!parsed || !parsed->is_object()) return make_error(Errc::Corrupt, where + ": the quantization record of the first weight is not a JSON object");
    const json::Value* fmt = parsed->find("format");
    if (fmt == nullptr || !fmt->is_string() || fmt->as_string() != "int8_tensorwise") {
      return make_error(Errc::Unsupported, where + ": the weights are not 'int8_tensorwise'");
    }
    const json::Value* convrot = parsed->find("convrot");
    rotated = convrot != nullptr && convrot->is_bool() && convrot->as_bool();
    if (rotated) {
      const json::Value* group = parsed->find("convrot_groupsize");
      if (group == nullptr || !group->is_number() || !group->as_number().fits_u64 || group->as_number().u64 != 64) {
        return make_error(Errc::Unsupported, where + ": the ConvRot group of the weights is not 64, the one the kernels are written for");
      }
    }
  }
  impl->rotated = rotated;
  return std::shared_ptr<const VedaPredictor>(new VedaPredictor(std::move(impl)));
}

Result<VedaPredictor::Projections> VedaPredictor::projections(std::uint32_t layer, std::span<const std::int32_t> heads_wanted) const {
  if (layer >= impl_->layers) {
    return make_error(Errc::InvalidArgument, strf("the Veda predictor has %u layers, not a layer %u", impl_->layers, layer));
  }
  constexpr std::size_t kRows = kVedaHeadDim;
  constexpr std::size_t kCols = kVedaFeatures;
  Projections out;
  out.wq.resize(heads_wanted.size() * kRows * kCols);
  out.wk.resize(heads_wanted.size() * kRows * kCols);
  for (std::size_t i = 0; i < heads_wanted.size(); ++i) {
    const std::int32_t head = heads_wanted[i];
    if (head < 0 || static_cast<std::uint32_t>(head) >= impl_->heads) {
      return make_error(Errc::InvalidArgument, strf("the Veda predictor has %u heads, not a head %d", impl_->heads, head));
    }
    for (const bool key : {false, true}) {
      const Impl::Pair& pair = impl_->pair(layer, static_cast<std::uint32_t>(head), key);
      const SafetensorsIndex& index = impl_->file.index();
      Result<std::span<const std::byte>> weights = impl_->file.tensor_bytes(index.tensors[pair.weight]);
      if (!weights) return std::move(weights).take_error();
      Result<std::span<const std::byte>> scales = impl_->file.tensor_bytes(index.tensors[pair.scale]);
      if (!scales) return std::move(scales).take_error();
      if (weights->size() != kRows * kCols || scales->size() != kRows * sizeof(float)) {
        return make_error(Errc::Corrupt, strf("layer %u head %d: the projection tensors have the wrong sizes", layer, head));
      }
      std::uint16_t* dst = (key ? out.wk : out.wq).data() + i * kRows * kCols;
      const auto* w = reinterpret_cast<const std::int8_t*>(weights->data());
      for (std::size_t r = 0; r < kRows; ++r) {
        float scale = 0.0F;
        std::memcpy(&scale, scales->data() + r * sizeof(float), sizeof(float));  // the scale table need not be aligned
        for (std::size_t c = 0; c < kCols; ++c) {
          // The decode DEQUANT_INT8 holds to the bit: one float32 product, rounded once to bf16.
          dst[r * kCols + c] = f32_to_bf16(static_cast<float>(w[r * kCols + c]) * scale);
        }
      }
    }
  }
  return out;
}

// -------------------------------------------------------------------------------------------------------------- the attention

namespace {

// A tile layout of the job: one per distinct tile shape of the plan, with the selection's column blocks and the device copies of the
// two tables the tile-order operations read.
struct ShapeLayout {
  veda::TileShape shape;
  veda::Layout layout;
  std::vector<veda::ColumnBlock> blocks;
  std::int64_t slots{0};  // rows of the tiled side
  std::int64_t tiles{0};  // all tiles, video and global
  std::int64_t video{0};  // the leading tiles the predictor scores
  std::uint32_t max_chunk{1};  // heads per launch
  std::optional<host::Buffer> perm;   // I32 [slots]
  std::optional<host::Buffer> valid;  // I32 [tiles]
};

struct GroupState {
  veda::HeadGroup group;
  const ShapeLayout* layout{nullptr};
  std::uint32_t weight_first{0};  // the group's first head in the layer's weight buffers
};

struct LayerState {
  std::vector<GroupState> groups;
  std::optional<host::Buffer> wq;  // bf16 [heads in group order, 128, 384], device
  std::optional<host::Buffer> wk;
};

// A run of heads that sit next to each other in the packed tensor.
struct Run {
  std::int32_t packed_first{0};
  std::uint32_t length{0};
  std::uint32_t local{0};  // the run's first head among the chunk's heads
};

std::vector<Run> runs_of(std::span<const std::int32_t> ids) {
  std::vector<Run> runs;
  for (std::uint32_t i = 0; i < ids.size(); ++i) {
    if (!runs.empty() && ids[i] == runs.back().packed_first + static_cast<std::int32_t>(runs.back().length)) {
      ++runs.back().length;
    } else {
      runs.push_back({ids[i], 1, i});
    }
  }
  return runs;
}

Status issue(host::Context& ctx, const zethus_op_desc& desc, std::initializer_list<host::BufferRef> refs) {
  std::array<host::BufferRef, ZETHUS_OP_MAX_BUFFERS> list{};
  std::size_t n = 0;
  for (const host::BufferRef& ref : refs) list[n++] = ref;
  return ctx.op(desc, std::span<const host::BufferRef>(list.data(), n));
}

// The tile-order operations' common descriptor: bf16 over I32 tables, heads of 128, N slots.
zethus_op_desc tile_desc(zethus_op_kind kind, std::int64_t packed_rows, std::int64_t heads, std::int64_t slots) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_I32;
  d.rows = packed_rows;
  d.heads = heads;
  d.head_dim = kVedaHeadDim;
  d.veda_tile_slots = slots;
  return d;
}

zethus_op_desc scores_desc(std::int64_t heads, std::int64_t video_tiles, bool rotated) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_TILE_SCORES;
  d.dtype = ZETHUS_DTYPE_F32;
  d.cols = kVedaFeatures;
  d.heads = heads;
  d.head_dim = kVedaHeadDim;
  d.scalar = rotated ? 64.0 : 0.0;
  d.veda_video_tiles = video_tiles;
  return d;
}

// The attention the layer's queries give each tile of keys, the quantity the predictor's scores stand for: for every video query tile, the
// softmax probability dense attention puts on each tile of keys (video and global alike), averaged over a sample of the tile's real rows.
// q and k are the chunk's tile-order rows, bf16 [slots, heads * 128]; the result is float32 [heads, video, tiles]. About ten billion
// multiply-adds a layer: a measurement for the audited layers, not a route.
std::vector<float> oracle_mass(const std::vector<std::uint16_t>& q, const std::vector<std::uint16_t>& k, std::int64_t stride, std::uint32_t heads,
                               const std::vector<std::int32_t>& valid, std::int64_t video, std::int64_t tiles) {
  constexpr std::int32_t kSample = 16;  // query rows per tile
  const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kVedaHeadDim)));
  std::vector<float> mass(static_cast<std::size_t>(heads) * uz(video) * uz(tiles), 0.0F);
  std::int64_t keys = 0;
  for (std::int64_t t = 0; t < tiles; ++t) keys += valid[static_cast<std::size_t>(t)];
  std::vector<float> key_rows(static_cast<std::size_t>(keys) * kVedaHeadDim), logits(static_cast<std::size_t>(keys));
  std::vector<std::int32_t> key_tile(static_cast<std::size_t>(keys));
  std::vector<float> query(kVedaHeadDim);
  std::vector<double> acc(static_cast<std::size_t>(tiles));
  for (std::uint32_t h = 0; h < heads; ++h) {
    std::int64_t j = 0;
    for (std::int64_t t = 0; t < tiles; ++t) {
      for (std::int32_t r = 0; r < valid[static_cast<std::size_t>(t)]; ++r, ++j) {
        const std::size_t slot = static_cast<std::size_t>(t) * kTileRowsU + static_cast<std::size_t>(r);
        for (std::uint32_t c = 0; c < kVedaHeadDim; ++c) {
          key_rows[static_cast<std::size_t>(j) * kVedaHeadDim + c] = bf16_to_f32(k[slot * static_cast<std::size_t>(stride) + h * kVedaHeadDim + c]);
        }
        key_tile[static_cast<std::size_t>(j)] = static_cast<std::int32_t>(t);
      }
    }
    for (std::int64_t qt = 0; qt < video; ++qt) {
      const std::int32_t real = valid[static_cast<std::size_t>(qt)];
      const std::int32_t n = std::min(real, kSample);
      if (n == 0) continue;
      std::fill(acc.begin(), acc.end(), 0.0);
      for (std::int32_t i = 0; i < n; ++i) {
        const std::size_t slot = static_cast<std::size_t>(qt) * kTileRowsU + static_cast<std::size_t>((static_cast<std::int64_t>(i) * real) / n);
        for (std::uint32_t c = 0; c < kVedaHeadDim; ++c) query[c] = bf16_to_f32(q[slot * static_cast<std::size_t>(stride) + h * kVedaHeadDim + c]);
        float peak = -std::numeric_limits<float>::infinity();
        for (std::int64_t key = 0; key < keys; ++key) {
          const float* row = key_rows.data() + static_cast<std::size_t>(key) * kVedaHeadDim;
          float dot = 0.0F;
          for (std::uint32_t c = 0; c < kVedaHeadDim; ++c) dot += query[c] * row[c];
          logits[static_cast<std::size_t>(key)] = dot * scale;
          peak = std::max(peak, logits[static_cast<std::size_t>(key)]);
        }
        double total = 0.0;
        for (std::int64_t key = 0; key < keys; ++key) {
          const float e = std::exp(logits[static_cast<std::size_t>(key)] - peak);
          logits[static_cast<std::size_t>(key)] = e;
          total += e;
        }
        for (std::int64_t key = 0; key < keys; ++key) acc[static_cast<std::size_t>(key_tile[static_cast<std::size_t>(key)])] += logits[static_cast<std::size_t>(key)] / total;
      }
      for (std::int64_t kt = 0; kt < tiles; ++kt) {
        mass[(static_cast<std::size_t>(h) * uz(video) + uz(qt)) * uz(tiles) + uz(kt)] = static_cast<float>(acc[static_cast<std::size_t>(kt)] / n);
      }
    }
  }
  return mass;
}

// A job's plan on the host: the tile plan of its grid, one tile layout per distinct shape of the plan with the column blocks the budgets
// split it in, and the key tiles a video query tile keeps. Nothing is on the device yet: begin_job puts the layouts there, and the advice
// for `auto` only reads the budget.
struct JobPlan {
  veda::PlanChoice choice;
  veda::Budget generated, reference;  // the bundle's budgets, or VedaOptions::keep_ratio for both
  std::vector<std::unique_ptr<ShapeLayout>> shapes;
  double budget_tiles{0.0};  // the generated block's per-row budget, averaged over the shapes
};

Result<JobPlan> plan_job(const VedaPredictor& predictor, const VedaOptions& options, const PackedLayout& packed, const VedaLayout& vl) {
  if (vl.sequence_length != packed.tokens) {
    return make_error(Errc::InvalidArgument, strf("Veda: the packed layout has %u tokens, the spans describe %u", packed.tokens, vl.sequence_length));
  }
  if (vl.target.rows() == 0 || vl.target.first + vl.target.rows() != vl.sequence_length) {
    return make_error(Errc::InvalidArgument, "Veda: the target span must be the last rows of the packed sequence");
  }

  // The plan: the shape of every (layer, head) on this target grid.
  const std::int64_t grid[3] = {vl.target.frames, vl.target.height, vl.target.width};
  Result<veda::PlanChoice> selected = predictor.plans().select(grid);
  if (!selected) return with_context(std::move(selected).take_error(), "Veda plan");
  JobPlan plan;
  plan.choice = std::move(selected).value();

  // One tile layout per distinct shape of the plan, as the engine builds them in begin_forward: the keyframes are tiled spans of their own
  // unless the reference budget keeps everything, in which case their rows stay global (dense); the target is the last span.
  plan.generated = predictor.generated_budget();
  plan.reference = predictor.reference_budget();
  if (options.keep_ratio > 0.0) plan.generated = plan.reference = veda::Budget::of_ratio(options.keep_ratio);  // the diagnostic's budgets
  const bool tile_references = !plan.reference.keeps_all();
  std::vector<veda::TileShape> shapes;
  for (const veda::TileShape& shape : plan.choice.plan.shapes) {
    const bool seen = std::any_of(shapes.begin(), shapes.end(), [&](const veda::TileShape& s) { return s.t == shape.t && s.h == shape.h && s.w == shape.w; });
    if (!seen) shapes.push_back(shape);
  }
  double budget_sum = 0.0;
  for (const veda::TileShape& shape : shapes) {
    std::vector<veda::Span> spans;
    if (tile_references) {
      for (const VideoSpan& ref : vl.references) {
        const std::int64_t ref_grid[3] = {ref.frames, ref.height, ref.width};
        veda::Span span;
        span.start = ref.first;
        span.t = ref.frames;
        span.h = ref.height;
        span.w = ref.width;
        span.shape = veda::least_padding_shape(ref_grid);
        spans.push_back(span);
      }
    }
    veda::Span target;
    target.start = vl.target.first;
    target.t = vl.target.frames;
    target.h = vl.target.height;
    target.w = vl.target.width;
    target.shape = shape;
    spans.push_back(target);
    Result<veda::Layout> built = veda::build_layout(spans, vl.sequence_length);
    if (!built) return with_context(std::move(built).take_error(), strf("Veda tile layout %lldx%lldx%lld", static_cast<long long>(shape.t), static_cast<long long>(shape.h), static_cast<long long>(shape.w)));

    auto entry = std::make_unique<ShapeLayout>();
    entry->shape = shape;
    entry->layout = std::move(built).value();
    entry->slots = entry->layout.num_slots();
    entry->tiles = entry->layout.n_tiles();
    entry->video = entry->layout.n_video_tiles;
    if (entry->video < 1) return make_error(Errc::InvalidArgument, "Veda: the target has no video tile");
    if (entry->tiles > kMaxTiles) {
      return make_error(Errc::Unsupported,
                        strf("Veda: this job's sequence of %u tokens takes %lld tiles of %lld rows in a %lldx%lldx%lld layout; the sparse kernel runs "
                             "at most %lld (ask for attention 'flash' or a smaller job)",
                             vl.sequence_length, static_cast<long long>(entry->tiles), static_cast<long long>(kTileRows), static_cast<long long>(shape.t),
                             static_cast<long long>(shape.h), static_cast<long long>(shape.w), static_cast<long long>(kMaxTiles)));
    }
    entry->blocks = veda::column_blocks(entry->layout, plan.generated, plan.reference);
    if (!entry->blocks.empty()) {  // the last block is the generated one: what a target query tile keeps of the target's tiles
      const veda::ColumnBlock& block = entry->blocks.back();
      budget_sum += block.budget.per_row(block.real_tokens, std::max<std::int64_t>(1, block.stop - block.start));
    }
    const std::uint64_t per_head = static_cast<std::uint64_t>(entry->slots) * kVedaHeadDim * kBf16Bytes;
    entry->max_chunk = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(options.tiled_bytes / per_head, 1, predictor.heads()));
    plan.shapes.push_back(std::move(entry));
  }
  if (plan.shapes.empty()) return make_error(Errc::Internal, "Veda: the tile plan has no shape");
  plan.budget_tiles = budget_sum / static_cast<double>(plan.shapes.size());
  return plan;
}

}  // namespace

struct H3VedaAttention::Impl {
  Impl(host::Context& context, std::shared_ptr<const VedaPredictor> p, VedaOptions o) : ctx(&context), predictor(std::move(p)), options(o) {}

  host::Context* ctx;
  std::shared_ptr<const VedaPredictor> predictor;
  VedaOptions options;
  VedaStats stats;

  // ---- the job
  bool active{false};
  std::uint32_t tokens{0};
  std::uint32_t current_step{0};
  std::uint32_t current_steps{0};
  std::int64_t target_first{0};  // the first row of the target video: the rows before it are text, audio and conditions
  double mass_sum{0.0};          // the measurement's running sum and count: the attention the kept tiles hold, per (head, video query tile)
  std::uint64_t mass_n{0};
  veda::Budget generated, reference;  // the job's budgets: the bundle's, or VedaOptions::keep_ratio for both
  veda::PlanChoice choice;
  std::vector<std::unique_ptr<ShapeLayout>> layouts;
  bool device_scores{false};
  std::vector<std::optional<LayerState>> layer_states;
  struct Scratch {
    std::optional<host::Buffer> q, k, v, out, vt;     // the tiled side of one chunk, [slots, heads * 128] bf16, and V^T
    std::optional<host::Buffer> features_q, features_k, scores, index, count;
    std::optional<host::Buffer> audit_out, audit_vt;  // the dense attention of the audit and its V^T
  } scratch;

  void release() noexcept {
    if (ctx != nullptr && active) (void)ctx->synchronize();  // queued work may still read what is about to go
    layer_states.clear();
    layouts.clear();
    scratch = {};
    active = false;
  }

  const ShapeLayout* find_layout(const veda::TileShape& shape) const {
    for (const auto& l : layouts) {
      if (l->shape.t == shape.t && l->shape.h == shape.h && l->shape.w == shape.w) return l.get();
    }
    return nullptr;
  }

  bool audit_wanted(std::uint32_t layer) const {
    if (!options.audit_all && std::find(options.audit_layers.begin(), options.audit_layers.end(), layer) == options.audit_layers.end()) return false;
    return current_step == 0 || current_step + 1 == current_steps;  // the first step and the last
  }
  Status audit_layer(const AttentionCall& call);

  Status begin_job(const PackedLayout& packed, const VedaLayout& vl);
  Status probe_scores();
  Status allocate_scratch();
  Result<LayerState*> ensure_layer(std::uint32_t layer);
  Status run_chunk(const AttentionCall& call, std::uint32_t layer, const LayerState& state, const GroupState& group, std::uint32_t first,
                   std::uint32_t count);
};

Status H3VedaAttention::Impl::probe_scores() {
  // Does this backend have TILE_SCORES? One head over one tile, on zeros: a backend that does not know the operation says Unsupported
  // (the host reference scores the tiles then), anything else wrong is the job's failure.
  const zethus_op_desc d = scores_desc(1, 1, predictor->rotated());
  const std::vector<std::uint8_t> zeros(kVedaHeadDim * kVedaFeatures * kBf16Bytes, 0);
  std::array<std::optional<host::Buffer>, 5> buffers;
  const std::uint64_t sizes[5] = {kVedaFeatures * kF32Bytes, kVedaFeatures * kF32Bytes, kVedaHeadDim * kVedaFeatures * kBf16Bytes,
                                  kVedaHeadDim * kVedaFeatures * kBf16Bytes, kF32Bytes};
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    Result<host::Buffer> b = allocate(*ctx, sizes[i]);
    if (!b) return std::move(b).take_error();
    buffers[i].emplace(std::move(b).value());
    if (i < 4) {
      if (Status s = ctx->upload(*buffers[i], 0, std::span<const std::byte>(reinterpret_cast<const std::byte*>(zeros.data()), sizes[i])); !s.ok()) return s;
    }
  }
  Status s = issue(*ctx, d, {{&*buffers[0], 0}, {&*buffers[1], 0}, {&*buffers[2], 0}, {&*buffers[3], 0}, {&*buffers[4], 0}});
  if (s.ok()) {
    device_scores = true;
    return ctx->synchronize();
  }
  if (s.error().code == Errc::Unsupported) {
    device_scores = false;
    return {};
  }
  return s;
}

Status H3VedaAttention::Impl::allocate_scratch() {
  std::uint64_t tiled = 0, features = 0, scores = 0, index = 0, count = 0;
  for (const auto& l : layouts) {
    const std::uint64_t slots = static_cast<std::uint64_t>(l->slots), video = static_cast<std::uint64_t>(l->video);
    const std::uint64_t tiles = static_cast<std::uint64_t>(l->tiles), heads = l->max_chunk;
    tiled = std::max(tiled, heads * slots * kVedaHeadDim * kBf16Bytes);
    features = std::max(features, heads * video * kVedaFeatures * kF32Bytes);
    scores = std::max(scores, heads * video * video * kF32Bytes);
    index = std::max(index, heads * tiles * tiles * kI32Bytes);
    count = std::max(count, heads * tiles * kI32Bytes);
  }
  const std::uint64_t sizes[] = {tiled, tiled, tiled, tiled, tiled, features, features, scores, index, count};
  std::optional<host::Buffer>* const slots[] = {&scratch.q,          &scratch.k,          &scratch.v,     &scratch.out,   &scratch.vt,
                                                &scratch.features_q, &scratch.features_k, &scratch.scores, &scratch.index, &scratch.count};
  for (std::size_t i = 0; i < std::size(sizes); ++i) {
    Result<host::Buffer> b = allocate(*ctx, sizes[i]);
    if (!b) return std::move(b).take_error();
    slots[i]->emplace(std::move(b).value());
  }
  return {};
}

Status H3VedaAttention::Impl::begin_job(const PackedLayout& packed, const VedaLayout& vl) {
  release();
  stats = {};
  current_step = 0;
  Result<JobPlan> planned = plan_job(*predictor, options, packed, vl);
  if (!planned) return std::move(planned).take_error();
  JobPlan& plan = *planned;
  tokens = packed.tokens;
  choice = std::move(plan.choice);
  generated = plan.generated;
  reference = plan.reference;
  target_first = vl.target.first;
  stats.plan = choice.plan.name;
  stats.plan_exact = choice.exact;

  for (std::unique_ptr<ShapeLayout>& entry : plan.shapes) {
    // The two tables of the layout the operations read, on the device for the whole job.
    std::vector<std::int32_t> perm(entry->layout.perm.size());
    for (std::size_t i = 0; i < perm.size(); ++i) perm[i] = static_cast<std::int32_t>(entry->layout.perm[i]);
    Result<host::Buffer> perm_buffer = allocate(*ctx, perm.size() * kI32Bytes);
    if (!perm_buffer) return std::move(perm_buffer).take_error();
    entry->perm.emplace(std::move(perm_buffer).value());
    if (Status s = ctx->upload(*entry->perm, 0, bytes_of(perm)); !s.ok()) return s;
    Result<host::Buffer> valid_buffer = allocate(*ctx, entry->layout.valid_count.size() * kI32Bytes);
    if (!valid_buffer) return std::move(valid_buffer).take_error();
    entry->valid.emplace(std::move(valid_buffer).value());
    if (Status s = ctx->upload(*entry->valid, 0, bytes_of(entry->layout.valid_count)); !s.ok()) return s;
    layouts.push_back(std::move(entry));
  }
  active = true;  // from here a failure leaves job state behind, and release() clears it
  stats.layouts = static_cast<std::uint32_t>(layouts.size());
  stats.tiles = layouts.front()->tiles;
  stats.video_tiles = layouts.front()->video;
  stats.budget_tiles = plan.budget_tiles;
  layer_states.clear();
  layer_states.resize(predictor->layers());

  device_scores = false;
  if (!options.host_scores && !options.residual_scores) {
    if (Status s = probe_scores(); !s.ok()) return s;
  }
  stats.device_scores = device_scores;
  return allocate_scratch();
}

Result<LayerState*> H3VedaAttention::Impl::ensure_layer(std::uint32_t layer) {
  if (layer >= layer_states.size()) {
    return make_error(Errc::InvalidArgument, strf("Veda: the model has a layer %u, the predictor %u layers", layer, predictor->layers()));
  }
  if (layer_states[layer]) return &*layer_states[layer];

  Result<std::vector<veda::HeadGroup>> groups = veda::head_groups(choice.plan, layer);
  if (!groups) return with_context(std::move(groups).take_error(), strf("Veda layer %u heads", layer));
  LayerState state;
  std::vector<std::int32_t> order;  // the heads in the order the weight buffers hold them: group by group
  for (const veda::HeadGroup& g : *groups) {
    GroupState gs;
    gs.group = g;
    gs.layout = find_layout(g.shape);
    if (gs.layout == nullptr) return make_error(Errc::Internal, strf("Veda layer %u: no tile layout was built for a shape of its plan", layer));
    gs.weight_first = static_cast<std::uint32_t>(order.size());
    order.insert(order.end(), g.heads.begin(), g.heads.end());
    state.groups.push_back(std::move(gs));
  }
  if (device_scores) {
    // The projections of the layer, decoded on the host as DEQUANT_INT8 would and uploaded once; the host mode decodes a chunk's own on use.
    Result<VedaPredictor::Projections> projections = predictor->projections(layer, order);
    if (!projections) return with_context(std::move(projections).take_error(), strf("Veda layer %u predictor", layer));
    Result<host::Buffer> wq = allocate(*ctx, projections->wq.size() * kBf16Bytes);
    if (!wq) return std::move(wq).take_error();
    Result<host::Buffer> wk = allocate(*ctx, projections->wk.size() * kBf16Bytes);
    if (!wk) return std::move(wk).take_error();
    state.wq.emplace(std::move(wq).value());
    state.wk.emplace(std::move(wk).value());
    if (Status s = ctx->upload(*state.wq, 0, bytes_of(projections->wq)); !s.ok()) return std::move(s).take_error();
    if (Status s = ctx->upload(*state.wk, 0, bytes_of(projections->wk)); !s.ok()) return std::move(s).take_error();
  }
  layer_states[layer].emplace(std::move(state));
  return &*layer_states[layer];
}

Status H3VedaAttention::Impl::run_chunk(const AttentionCall& call, std::uint32_t layer, const LayerState& state, const GroupState& group,
                                        std::uint32_t first, std::uint32_t count) {
  const ShapeLayout& shape = *group.layout;
  const std::int64_t slots = shape.slots, tiles = shape.tiles, video = shape.video;
  const std::int64_t packed_stride = static_cast<std::int64_t>(call.heads) * kVedaHeadDim;
  const std::int64_t tiled_stride = static_cast<std::int64_t>(count) * kVedaHeadDim;
  const std::span<const std::int32_t> ids(group.group.heads.data() + first, count);
  const std::vector<Run> runs = runs_of(ids);
  const auto stage = [&](const char* what, Status s) -> Status {
    if (s.ok()) return s;
    return with_context(std::move(s).take_error(), strf("Veda layer %u, %lldx%lldx%lld heads %d..%d, %s", layer, static_cast<long long>(shape.shape.t),
                                                       static_cast<long long>(shape.shape.h), static_cast<long long>(shape.shape.w), ids.front(), ids.back(), what));
  };

  // GATHER_TILES: the query, key and value rows of this chunk's heads into tile order.
  const host::Buffer* packed[3] = {call.q, call.k, call.v};
  const host::Buffer* tiled[3] = {&*scratch.q, &*scratch.k, &*scratch.v};
  for (int t = 0; t < 3; ++t) {
    for (const Run& run : runs) {
      zethus_op_desc d = tile_desc(ZETHUS_OP_GATHER_TILES, tokens, run.length, slots);
      d.veda_head_first = run.packed_first;
      d.veda_row_stride = packed_stride;
      d.veda_out_stride = tiled_stride;
      const std::uint64_t offset = static_cast<std::uint64_t>(run.local) * kVedaHeadDim * kBf16Bytes;
      if (Status s = stage("gather", issue(*ctx, d, {{&*shape.perm, 0}, {packed[t], 0}, {tiled[t], offset}})); !s.ok()) return s;
    }
  }

  // TRIP_POOL: the pooled features of the video tiles, for the queries and for the keys.
  const host::Buffer* feature_buffers[2] = {&*scratch.features_q, &*scratch.features_k};
  for (int side = 0; side < 2; ++side) {
    zethus_op_desc d = tile_desc(ZETHUS_OP_TRIP_POOL, 0, count, slots);
    d.veda_video_tiles = video;
    d.veda_out_stride = tiled_stride;
    if (Status s = stage("pool", issue(*ctx, d, {{tiled[side], 0}, {&*shape.valid, 0}, {feature_buffers[side], 0}})); !s.ok()) return s;
  }

  // The scores of every pair of video tiles, [count, video, video] float32: the device operation, or the host reference of it.
  std::vector<float> scores(static_cast<std::size_t>(count) * uz(video) * uz(video));
  // The measurement of the audited layers: the attention dense attention gives each tile (the oracle), to stand in for the scores
  // (VedaOptions::oracle_scores) and to say how much of it the selection that is used keeps.
  std::vector<float> mass;
  const bool measuring = (options.oracle_scores || options.measure_mass) && audit_wanted(layer);
  if (measuring) {
    std::vector<std::uint16_t> query_rows(static_cast<std::size_t>(slots) * static_cast<std::size_t>(tiled_stride)), key_rows(query_rows.size());
    if (Status s = stage("oracle download", ctx->download(*scratch.q, 0, writable_bytes_of(query_rows))); !s.ok()) return s;
    if (Status s = stage("oracle download", ctx->download(*scratch.k, 0, writable_bytes_of(key_rows))); !s.ok()) return s;
    mass = oracle_mass(query_rows, key_rows, tiled_stride, count, shape.layout.valid_count, video, tiles);
  }
  if (measuring && options.oracle_scores) {
    for (std::uint32_t h = 0; h < count; ++h) {
      for (std::int64_t i = 0; i < video; ++i) {
        for (std::int64_t j = 0; j < video; ++j) {
          scores[(static_cast<std::size_t>(h) * uz(video) + uz(i)) * uz(video) + uz(j)] =
              mass[(static_cast<std::size_t>(h) * uz(video) + uz(i)) * uz(tiles) + uz(j)];
        }
      }
    }
  } else if (device_scores) {
    const std::uint64_t offset = static_cast<std::uint64_t>(group.weight_first + first) * kVedaHeadDim * kVedaFeatures * kBf16Bytes;
    const zethus_op_desc d = scores_desc(count, video, predictor->rotated());
    if (Status s = stage("scores", issue(*ctx, d, {{&*scratch.features_q, 0}, {&*scratch.features_k, 0}, {&*state.wq, offset}, {&*state.wk, offset}, {&*scratch.scores, 0}}));
        !s.ok()) {
      return s;
    }
    if (Status s = stage("scores download", ctx->download(*scratch.scores, 0, writable_bytes_of(scores))); !s.ok()) return s;
  } else {
    std::vector<float> fq(static_cast<std::size_t>(count) * uz(video) * kVedaFeatures), fk(fq.size());
    if (Status s = stage("features download", ctx->download(*scratch.features_q, 0, writable_bytes_of(fq))); !s.ok()) return s;
    if (Status s = stage("features download", ctx->download(*scratch.features_k, 0, writable_bytes_of(fk))); !s.ok()) return s;
    if (options.residual_scores) {
      // The stand-in: the residual path alone, mean of the query tile against mean of the key tile (the first 128 of the 384 features).
      const float inv_sqrt_dim = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kVedaHeadDim)));
      for (std::uint32_t h = 0; h < count; ++h) {
        const float* q = fq.data() + static_cast<std::size_t>(h) * uz(video) * kVedaFeatures;
        const float* k = fk.data() + static_cast<std::size_t>(h) * uz(video) * kVedaFeatures;
        float* out = scores.data() + static_cast<std::size_t>(h) * uz(video) * uz(video);
        for (std::int64_t i = 0; i < video; ++i) {
          for (std::int64_t j = 0; j < video; ++j) {
            float acc = 0.0F;
            for (std::uint32_t c = 0; c < kVedaHeadDim; ++c) acc += q[i * kVedaFeatures + c] * k[j * kVedaFeatures + c];
            out[i * video + j] = acc * inv_sqrt_dim;
          }
        }
      }
    } else {
      Result<VedaPredictor::Projections> projections = predictor->projections(layer, ids);
      if (!projections) return with_context(std::move(projections).take_error(), strf("Veda layer %u predictor", layer));
      Result<veda::Prediction> predicted =
          veda::predict_scores_bf16(projections->wq.data(), projections->wk.data(), fq.data(), fk.data(), count, video, predictor->rotated());
      if (!predicted) return with_context(std::move(predicted).take_error(), strf("Veda layer %u host scores", layer));
      scores = std::move(predicted->scores);
    }
  }

  // The selection, on the host: the key tiles each query tile keeps, and the two tables that carry it up.
  Result<veda::Selection> selected = veda::select(scores.data(), count, shape.layout, shape.blocks);
  if (!selected) return with_context(std::move(selected).take_error(), strf("Veda layer %u selection", layer));
  const veda::Selection& selection = *selected;
  if (selection.index.size() != static_cast<std::size_t>(count) * uz(tiles) * uz(tiles) || selection.count.size() != static_cast<std::size_t>(count) * uz(tiles)) {
    return make_error(Errc::Internal, strf("Veda layer %u: the selection has the wrong extent for %u heads of %lld tiles", layer, count, static_cast<long long>(tiles)));
  }
  if (Status s = stage("tables upload", ctx->upload(*scratch.index, 0, bytes_of(selection.index))); !s.ok()) return s;
  if (Status s = stage("tables upload", ctx->upload(*scratch.count, 0, bytes_of(selection.count))); !s.ok()) return s;
  for (const std::int32_t kept : selection.count) stats.kept_tiles += static_cast<std::uint64_t>(std::max(kept, 0));
  stats.dense_tiles += static_cast<std::uint64_t>(count) * uz(tiles) * uz(tiles);
  ++stats.chunks;
  if (measuring) {
    // What the kept tiles hold of the attention each video query tile gives (global key tiles included, they are always kept).
    for (std::uint32_t h = 0; h < count; ++h) {
      for (std::int64_t qt = 0; qt < video; ++qt) {
        if (shape.layout.valid_count[static_cast<std::size_t>(qt)] == 0) continue;
        const std::size_t row = static_cast<std::size_t>(h) * uz(tiles) + uz(qt);
        const std::int32_t kept = selection.count[row];
        double held = 0.0;
        for (std::int32_t i = 0; i < kept; ++i) {
          const std::int32_t tile = selection.index[row * uz(tiles) + static_cast<std::size_t>(i)];
          held += mass[(static_cast<std::size_t>(h) * uz(video) + uz(qt)) * uz(tiles) + static_cast<std::size_t>(tile)];
        }
        mass_sum += held;
        ++mass_n;
      }
    }
  }

  // VEDA_SPARSE_ATTN over the kept tiles of every head of the chunk.
  {
    zethus_op_desc d = host::make_op_desc();
    d.kind = ZETHUS_OP_VEDA_SPARSE_ATTN;
    d.dtype = ZETHUS_DTYPE_BF16;
    d.aux_dtype = ZETHUS_DTYPE_I32;
    d.rows = slots;
    d.heads = count;
    d.head_dim = kVedaHeadDim;
    // exp2 instead of exp: the scale carries log2(e); the ABI rounds the double to float32 once, as FLASH_ATTN's does.
    d.scalar = std::numbers::log2e / std::sqrt(static_cast<double>(kVedaHeadDim));
    d.attn_row_stride = tiled_stride;
    if (Status s = stage("sparse attention",
                         issue(*ctx, d, {{&*scratch.q, 0}, {&*scratch.k, 0}, {&*scratch.v, 0}, {&*scratch.out, 0}, {&*scratch.vt, 0}, {&*scratch.index, 0},
                                         {&*scratch.count, 0}, {&*shape.valid, 0}}));
        !s.ok()) {
      return s;
    }
  }

  // SCATTER_TILES: the result back to the packed order, into the block's output buffer (whose spare row takes the padding slots).
  for (const Run& run : runs) {
    zethus_op_desc d = tile_desc(ZETHUS_OP_SCATTER_TILES, tokens, run.length, slots);
    d.veda_head_first = run.packed_first;
    d.veda_row_stride = packed_stride;
    d.veda_out_stride = tiled_stride;
    const std::uint64_t offset = static_cast<std::uint64_t>(run.local) * kVedaHeadDim * kBf16Bytes;
    if (Status s = stage("scatter", issue(*ctx, d, {{&*shape.perm, 0}, {&*scratch.out, offset}, {call.out, 0}})); !s.ok()) return s;
  }
  return {};
}

// The audit: the dense fused attention over the same query, key and value, and how far the sparse result is from it. Runs after the layer's
// sparse attention, reads both results back and compares them on the host, so it costs a great deal and is for measuring only.
Status H3VedaAttention::Impl::audit_layer(const AttentionCall& call) {
  const std::uint64_t rows = call.tokens, heads = call.heads;
  const std::uint64_t row_values = heads * kVedaHeadDim;
  if (!scratch.audit_out) {
    Result<host::Buffer> out = allocate(*ctx, (rows + 1) * row_values * kBf16Bytes);
    if (!out) return std::move(out).take_error();
    Result<host::Buffer> vt = allocate(*ctx, heads * kVedaHeadDim * ((rows + 63) / 64 * 64) * kBf16Bytes);  // V^T [heads, 128, keys up to 64]
    if (!vt) return std::move(vt).take_error();
    scratch.audit_out.emplace(std::move(out).value());
    scratch.audit_vt.emplace(std::move(vt).value());
  }
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_FLASH_ATTN;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.rows = static_cast<std::int64_t>(rows);
  d.heads = static_cast<std::int64_t>(heads);
  d.head_dim = kVedaHeadDim;
  d.scalar = std::numbers::log2e / std::sqrt(static_cast<double>(kVedaHeadDim));
  d.attn_batch = 1;
  d.attn_key_rows = static_cast<std::int64_t>(rows);
  if (Status s = issue(*ctx, d, {{call.q, 0}, {call.k, 0}, {call.v, 0}, {&*scratch.audit_out, 0}, {&*scratch.audit_vt, 0}}); !s.ok()) {
    return with_context(std::move(s).take_error(), strf("Veda audit of layer %u: dense attention", call.layer));
  }
  std::vector<std::uint16_t> sparse(rows * row_values), dense(rows * row_values);
  if (Status s = ctx->download(*call.out, 0, writable_bytes_of(sparse)); !s.ok()) return s;
  if (Status s = ctx->download(*scratch.audit_out, 0, writable_bytes_of(dense)); !s.ok()) return s;

  const std::uint64_t split = static_cast<std::uint64_t>(std::clamp<std::int64_t>(target_first, 0, static_cast<std::int64_t>(rows)));
  double diff[2] = {0.0, 0.0}, norm[2] = {0.0, 0.0}, dot = 0.0, a2 = 0.0, b2 = 0.0;  // [other rows, target rows]
  std::vector<double> head_diff(heads, 0.0), head_norm(heads, 0.0);
  for (std::uint64_t r = 0; r < rows; ++r) {
    const int part = r >= split ? 1 : 0;
    for (std::uint64_t c = 0; c < row_values; ++c) {
      const double x = bf16_to_f32(sparse[r * row_values + c]), y = bf16_to_f32(dense[r * row_values + c]);
      diff[part] += (x - y) * (x - y);
      norm[part] += y * y;
      dot += x * y;
      a2 += x * x;
      b2 += y * y;
      if (part == 1) {
        head_diff[c / kVedaHeadDim] += (x - y) * (x - y);
        head_norm[c / kVedaHeadDim] += y * y;
      }
    }
  }
  const auto ratio = [](double d2, double n2) { return n2 > 0.0 ? std::sqrt(d2 / n2) : std::sqrt(d2); };
  VedaAudit entry;
  entry.step = current_step;
  entry.layer = call.layer;
  entry.rel_l2 = ratio(diff[0] + diff[1], norm[0] + norm[1]);
  entry.rel_l2_other = ratio(diff[0], norm[0]);
  entry.rel_l2_target = ratio(diff[1], norm[1]);
  entry.cosine = a2 > 0.0 && b2 > 0.0 ? dot / std::sqrt(a2 * b2) : 0.0;
  for (std::uint64_t h = 0; h < heads; ++h) entry.head_rel_l2.push_back(ratio(head_diff[h], head_norm[h]));
  if (mass_n > 0) entry.mass_kept = mass_sum / static_cast<double>(mass_n);
  mass_sum = 0.0;
  mass_n = 0;
  stats.audit.push_back(entry);
  return {};
}

// ------------------------------------------------------------------------------------------------------------- the public class

H3VedaAttention::H3VedaAttention(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
H3VedaAttention::~H3VedaAttention() {
  if (impl_) impl_->release();
}

Result<std::unique_ptr<H3VedaAttention>> H3VedaAttention::create(host::Context& context, std::shared_ptr<const VedaPredictor> predictor,
                                                                 VedaOptions options) {
  if (!predictor) return make_error(Errc::InvalidArgument, "the Veda attention needs a predictor");
  return std::unique_ptr<H3VedaAttention>(new H3VedaAttention(std::make_unique<Impl>(context, std::move(predictor), options)));
}

Status H3VedaAttention::begin_job(const PackedLayout& layout, const VedaLayout& veda) { return impl_->begin_job(layout, veda); }

Status H3VedaAttention::begin_step(std::uint32_t step, std::uint32_t steps, double /*tau*/) {
  // tau is the Sol-Attn schedule's; the Veda selection takes its budgets from the predictor bundle.
  impl_->current_step = step;
  impl_->current_steps = steps;
  return {};
}

void H3VedaAttention::end_job() noexcept { impl_->release(); }

SparseAdvice H3VedaAttention::advise(const PackedLayout& layout, const VedaLayout& veda) const {
  const Impl& m = *impl_;
  SparseAdvice advice;
  Result<JobPlan> planned = plan_job(*m.predictor, m.options, layout, veda);
  if (!planned) {  // a job the plan cannot cover: `auto` runs flash for it, where an explicit `veda` would fail by this reason
    advice.serves = false;
    advice.reason = planned.error().message;
    return advice;
  }
  advice.budget_tiles = planned->budget_tiles;
  if (std::isinf(m.options.auto_min_budget_tiles) && m.options.auto_min_budget_tiles > 0.0) {
    // the default: `auto` is dense flash until a visual-quality gate approves the sparse attention (VedaOptions::auto_min_budget_tiles)
    advice.serves = false;
    advice.reason = strf("'auto' runs dense flash until a visual-quality gate approves the sparse attention at product length (its budget keeps "
                         "%.1f key tiles per video query tile on this clip, which has %lld video tiles); a job that asks for 'veda' by name runs it",
                         planned->budget_tiles, static_cast<long long>(planned->shapes.front()->video));
  } else if (!planned->generated.keeps_all() && planned->budget_tiles < m.options.auto_min_budget_tiles) {
    advice.serves = false;
    advice.reason = strf("the sparse attention's budget keeps %.1f key tiles per video query tile (this clip has %lld video tiles); under %.1f it "
                         "keeps too little of what the dense attention attends to, and a job that asks for 'veda' by name runs it anyway",
                         planned->budget_tiles, static_cast<long long>(planned->shapes.front()->video), m.options.auto_min_budget_tiles);
  }
  return advice;
}

const VedaStats& H3VedaAttention::stats() const noexcept { return impl_->stats; }

std::string H3VedaAttention::report() const {
  const VedaStats& s = impl_->stats;
  json::Writer w(false);
  w.begin_object();
  w.key("plan").value(s.plan);
  w.key("plan_exact").value(s.plan_exact);
  w.key("layouts").value(s.layouts);
  w.key("tiles").value(s.tiles);
  w.key("video_tiles").value(s.video_tiles);
  w.key("budget_tiles_per_query_tile").raw(strf("%.3f", s.budget_tiles));
  w.key("device_scores").value(s.device_scores);
  w.key("layers").value(s.layers);
  w.key("chunks").value(s.chunks);
  w.key("kept_tiles").value(s.kept_tiles);
  w.key("dense_tiles").value(s.dense_tiles);
  w.key("density").raw(strf("%.6f", s.density()));
  if (impl_->options.keep_ratio > 0.0) w.key("keep_ratio_override").raw(strf("%.6f", impl_->options.keep_ratio));
  if (impl_->options.residual_scores) w.key("scores_override").value("residual");
  if (impl_->options.oracle_scores) w.key("scores_override").value("oracle");
  if (!s.audit.empty()) {
    // sparse against dense attention over the same query, key and value, layer by layer (a diagnostic; VedaOptions::audit)
    w.key("audit").begin_array();
    for (const VedaAudit& a : s.audit) {
      w.begin_object();
      w.key("step").value(a.step);
      w.key("layer").value(a.layer);
      w.key("rel_l2").raw(strf("%.5f", a.rel_l2));
      w.key("rel_l2_target").raw(strf("%.5f", a.rel_l2_target));
      w.key("rel_l2_other").raw(strf("%.5f", a.rel_l2_other));
      w.key("cosine").raw(strf("%.5f", a.cosine));
      if (a.mass_kept >= 0.0) w.key("mass_kept").raw(strf("%.4f", a.mass_kept));
      w.key("heads").begin_array();
      for (const double h : a.head_rel_l2) w.raw(strf("%.3f", h));
      w.end_array();
      w.end_object();
    }
    w.end_array();
  }
  w.end_object();
  return w.str();
}

Status H3VedaAttention::attend(const AttentionCall& call) {
  Impl& m = *impl_;
  if (!m.active) return make_error(Errc::Internal, "Veda: attend was called outside a job");
  if (call.context != m.ctx) return make_error(Errc::Internal, "Veda: the block runs on another context than the module was made on");
  if (call.activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("Veda: the sparse attention runs on bfloat16 activations, not %s", dtype_name(call.activation)));
  }
  if (call.head_dim != kVedaHeadDim || call.heads != m.predictor->heads()) {
    return make_error(Errc::Unsupported, strf("Veda: the layer has %u heads of %u channels, the predictor %u heads of %u", call.heads, call.head_dim,
                                              m.predictor->heads(), kVedaHeadDim));
  }
  if (call.tokens != m.tokens) {
    return make_error(Errc::InvalidArgument, strf("Veda: the layer has %u tokens, the job's packed sequence %u", call.tokens, m.tokens));
  }
  if (call.q == nullptr || call.k == nullptr || call.v == nullptr || call.out == nullptr) {
    return make_error(Errc::InvalidArgument, "Veda: the attention call has no query, key, value or output buffer");
  }
  const std::uint64_t row_bytes = static_cast<std::uint64_t>(call.heads) * kVedaHeadDim * kBf16Bytes;
  for (const host::Buffer* b : {call.q, call.k, call.v}) {
    if (b->size_bytes() < static_cast<std::uint64_t>(call.tokens) * row_bytes) {
      return make_error(Errc::InvalidArgument, "Veda: a query, key or value buffer is smaller than the packed sequence");
    }
  }
  if (call.out->size_bytes() < (static_cast<std::uint64_t>(call.tokens) + 1) * row_bytes) {
    return make_error(Errc::InvalidArgument, "Veda: the output buffer has no spare row after the packed sequence (the scatter needs one)");
  }

  ++m.stats.layers;
  Result<LayerState*> state = m.ensure_layer(call.layer);
  if (!state) return std::move(state).take_error();
  for (const GroupState& group : (*state)->groups) {
    const std::uint32_t heads = static_cast<std::uint32_t>(group.group.heads.size());
    const std::uint32_t chunk = group.layout->max_chunk;
    for (std::uint32_t first = 0; first < heads; first += chunk) {
      if (Status s = m.run_chunk(call, call.layer, **state, group, first, std::min(chunk, heads - first)); !s.ok()) return s;
    }
  }
  if (m.audit_wanted(call.layer)) return m.audit_layer(call);
  return {};
}

// ------------------------------------------------------------------------------------------------------------------- the factory

SparseAttentionFactory make_veda_factory(std::filesystem::path predictor, VedaOptions options) {
  struct Shared {
    std::filesystem::path path;
    VedaOptions options;
    std::mutex lock;
    std::shared_ptr<const VedaPredictor> opened;
  };
  auto shared = std::make_shared<Shared>();
  shared->path = std::move(predictor);
  shared->options = options;
  return [shared](host::Context& context) -> Result<std::unique_ptr<SparseAttention>> {
    std::shared_ptr<const VedaPredictor> model;  // not `predictor`: that is the factory's own parameter, which this lambda does not capture
    {
      const std::lock_guard<std::mutex> guard(shared->lock);
      if (!shared->opened) {
        Result<std::shared_ptr<const VedaPredictor>> opened = VedaPredictor::open(shared->path);
        if (!opened) return std::move(opened).take_error();
        shared->opened = std::move(opened).value();
      }
      model = shared->opened;
    }
    Result<std::unique_ptr<H3VedaAttention>> made = H3VedaAttention::create(context, std::move(model), shared->options);
    if (!made) return std::move(made).take_error();
    return std::unique_ptr<SparseAttention>(std::move(made).value());
  };
}

}  // namespace zethus::h3
