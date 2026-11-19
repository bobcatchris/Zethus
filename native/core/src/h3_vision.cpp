#include "zethus/core/h3_vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <utility>

#include "ltx25_device.hpp"
#include "ltx25_stage_ops.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::h3::vision {
namespace {

using ltx25::BlockOptions;
using ltx25::BlockStage;
using ltx25::LinearWeights;
using ltx25::detail::code;
using ltx25::detail::decode;
using ltx25::detail::encode;
using ltx25::detail::kAux;
using ltx25::detail::kAuxBytes;
using ltx25::detail::LinearDevice;

#define ZT_TRY_STAGE(stage, expr)                                                          \
  do {                                                                                     \
    ::zethus::Status zt_status = (expr);                                                   \
    if (!zt_status.ok()) return stage_error((stage), std::move(zt_status).take_error());   \
  } while (false)

constexpr const char* kLabel = "H3 vision tower";

// The most patches a picture may have (the engine's own ceiling on a picture, 16777216 samples, is 65536 of them).
constexpr std::uint32_t kMaxPatches = 65536;

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// ------------------------------------------------------------------------------------------------------------------ the configuration

Status read_u32(const json::Value& object, const char* key, std::uint32_t& out) {
  const json::Value* value = object.find(key);
  if (value == nullptr || value->is_null()) return make_error(Errc::Corrupt, strf("the Qwen3-VL vision configuration has no '%s'", key));
  if (!value->is_number() || !value->as_number().fits_u64 || value->as_number().u64 > 0xFFFFFFFFull) {
    return make_error(Errc::Corrupt, strf("the Qwen3-VL vision configuration's '%s' is not an unsigned integer", key));
  }
  out = static_cast<std::uint32_t>(value->as_number().u64);
  return {};
}

// A setting the port fixes: absent is the released value, present must be it.
Status check_fixed(const json::Value& object, const char* key, std::uint32_t wanted) {
  const json::Value* value = object.find(key);
  if (value == nullptr || value->is_null()) return {};
  std::uint32_t have = 0;
  if (Status s = read_u32(object, key, have); !s.ok()) return s;
  if (have != wanted) {
    return make_error(Errc::Unsupported, strf("the Qwen3-VL vision configuration's '%s' is %u; the port implements %u", key, have, wanted));
  }
  return {};
}

Status check_dims(const VisionDims& d) {
  if (d.depth == 0 || d.hidden == 0 || d.heads == 0 || d.ffn == 0 || d.out_hidden == 0 || d.positions == 0) {
    return make_error(Errc::InvalidArgument, strf("%s: every dimension must be non-zero", kLabel));
  }
  if (d.hidden % d.heads != 0) return make_error(Errc::InvalidArgument, strf("%s: the width %u is not a multiple of %u heads", kLabel, d.hidden, d.heads));
  if (d.head_dim() % 4 != 0) {
    return make_error(Errc::InvalidArgument, strf("%s: the head width %u must be a multiple of 4 (the rotary pairs split into a row half and a column half)", kLabel, d.head_dim()));
  }
  const std::uint32_t side = d.grid_side();
  if (side * side != d.positions) {
    return make_error(Errc::InvalidArgument, strf("%s: %u position embeddings are not a square grid", kLabel, d.positions));
  }
  if (!(d.norm_eps >= 0.0F) || !std::isfinite(d.norm_eps)) {
    return make_error(Errc::InvalidArgument, strf("%s: the norm epsilon must be finite and not negative", kLabel));
  }
  std::uint32_t previous = 0;
  bool first = true;
  for (std::uint32_t index : d.deepstack) {
    if (index >= d.depth) return make_error(Errc::InvalidArgument, strf("%s: the deep-stack block %u is not one of the %u blocks", kLabel, index, d.depth));
    if (!first && index <= previous) return make_error(Errc::InvalidArgument, strf("%s: the deep-stack blocks must be strictly increasing", kLabel));
    previous = index;
    first = false;
  }
  return {};
}

Status check_activation(DType activation) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("%s: activations of type %s are not supported (F32 or BF16)", kLabel, dtype_name(activation)));
  }
  return {};
}

std::string block_key(std::uint32_t block, const char* name) { return "visual.blocks." + std::to_string(block) + "." + name; }

// bfloat16 rounding of a float32 value, as a function of the activation type (the identity for float32).
float round_to(DType type, float v) { return type == DType::BF16 ? bf16_to_f32(f32_to_bf16(v)) : v; }

}  // namespace

std::uint32_t VisionDims::grid_side() const noexcept {
  const auto side = static_cast<std::uint32_t>(std::lround(std::sqrt(static_cast<double>(positions))));
  return side;
}

Result<VisionDims> parse_vision_config(std::string_view config_json) {
  Result<json::Value> parsed = json::parse(config_json);
  if (!parsed) {
    Error e = std::move(parsed).take_error();
    e.message = "Qwen3-VL config: " + e.message;
    return e;
  }
  const json::Value& root = parsed.value();
  if (!root.is_object()) return make_error(Errc::Corrupt, "the Qwen3-VL config is not a JSON object");
  const json::Value* vision_config = root.find("vision_config");
  const json::Value& vision = vision_config != nullptr ? *vision_config : root;
  if (!vision.is_object()) return make_error(Errc::Corrupt, "the Qwen3-VL config's vision_config is not an object");

  VisionDims d;
  const std::pair<const char*, std::uint32_t*> required[] = {{"depth", &d.depth},
                                                             {"hidden_size", &d.hidden},
                                                             {"intermediate_size", &d.ffn},
                                                             {"num_heads", &d.heads},
                                                             {"num_position_embeddings", &d.positions}};
  for (const auto& [key, field] : required) {
    if (Status s = read_u32(vision, key, *field); !s.ok()) return std::move(s).take_error();
  }
  // the language model's width: the engine's load_h3_qwen_config sets vision_config.out_hidden_size to it
  const json::Value* text = root.find("text_config");
  if (text != nullptr && text->is_object() && text->find("hidden_size") != nullptr) {
    if (Status s = read_u32(*text, "hidden_size", d.out_hidden); !s.ok()) return std::move(s).take_error();
  } else if (Status s = read_u32(vision, "out_hidden_size", d.out_hidden); !s.ok()) {
    return std::move(s).take_error();
  }
  const std::pair<const char*, std::uint32_t> fixed[] = {{"patch_size", kPatchSize}, {"temporal_patch_size", kTemporalPatch}, {"spatial_merge_size", kMergeSize}, {"in_channels", kChannels}};
  for (const auto& [key, wanted] : fixed) {
    if (Status s = check_fixed(vision, key, wanted); !s.ok()) return std::move(s).take_error();
  }
  if (const json::Value* act = vision.find("hidden_act"); act != nullptr && act->is_string() && act->as_string() != "gelu_pytorch_tanh") {
    return make_error(Errc::Unsupported, strf("the Qwen3-VL vision configuration's hidden_act is '%s'; the port implements gelu_pytorch_tanh", act->as_string().c_str()));
  }
  if (const json::Value* indexes = vision.find("deepstack_visual_indexes"); indexes != nullptr) {
    if (!indexes->is_array()) return make_error(Errc::Corrupt, "the Qwen3-VL vision configuration's 'deepstack_visual_indexes' is not an array");
    d.deepstack.clear();
    for (const json::Value& e : indexes->as_array()) {
      if (!e.is_number() || !e.as_number().fits_u64 || e.as_number().u64 > 0xFFFFFFFFull) {
        return make_error(Errc::Corrupt, "the Qwen3-VL vision configuration's 'deepstack_visual_indexes' holds a value that is not an unsigned integer");
      }
      d.deepstack.push_back(static_cast<std::uint32_t>(e.as_number().u64));
    }
  }
  if (Status s = check_dims(d); !s.ok()) return std::move(s).take_error();
  return d;
}

Result<VisionDims> read_vision_dims(const std::filesystem::path& config_json, const SafetensorsFile& file) {
  std::ifstream in(config_json, std::ios::binary);
  if (!in) return make_error(Errc::NotFound, strf("cannot open the Qwen3-VL config '%s'", path_to_utf8(config_json).c_str()));
  std::ostringstream text;
  text << in.rdbuf();
  Result<VisionDims> dims = parse_vision_config(text.str());
  if (!dims) return dims;
  std::uint32_t present = 0;
  while (present < dims.value().depth && file.index().find(block_key(present, "norm1.weight")) != nullptr) ++present;
  if (present == 0) return make_error(Errc::NotFound, strf("the checkpoint has no tensor '%s'", block_key(0, "norm1.weight").c_str()));
  dims.value().depth = present;
  if (Status s = check_dims(dims.value()); !s.ok()) return std::move(s).take_error();
  return dims;
}

// ========================================================================================================================== the picture

Result<PictureGrid> picture_grid(std::uint32_t height, std::uint32_t width) {
  if (height == 0 || width == 0) return make_error(Errc::InvalidArgument, "a picture has no size");
  const std::uint64_t samples = static_cast<std::uint64_t>(height) * width;
  if (samples > 0xFFFFFFFFull) return make_error(Errc::InvalidArgument, strf("a picture of %u x %u is more than %llu samples", height, width, 0xFFFFFFFFull));
  const double factor = static_cast<double>(kSizeFactor);
  // Python's round(): the nearest integer, halves to the even one (std::nearbyint in the default rounding mode).
  const auto nearest_multiple = [&](std::uint32_t side) {
    const auto n = static_cast<std::int64_t>(std::nearbyint(static_cast<double>(side) / factor));
    return std::max<std::int64_t>(kSizeFactor, n * kSizeFactor);
  };
  std::int64_t th = nearest_multiple(height), tw = nearest_multiple(width);
  if (static_cast<std::uint64_t>(th) * static_cast<std::uint64_t>(tw) > kMaxPictureSamples) {
    const double scale = std::sqrt(static_cast<double>(samples) / static_cast<double>(kMaxPictureSamples));
    th = std::max<std::int64_t>(kSizeFactor, static_cast<std::int64_t>(std::floor(static_cast<double>(height) / scale / factor)) * kSizeFactor);
    tw = std::max<std::int64_t>(kSizeFactor, static_cast<std::int64_t>(std::floor(static_cast<double>(width) / scale / factor)) * kSizeFactor);
  } else if (static_cast<std::uint64_t>(th) * static_cast<std::uint64_t>(tw) < kMinPictureSamples) {
    const double scale = std::sqrt(static_cast<double>(kMinPictureSamples) / static_cast<double>(samples));
    th = static_cast<std::int64_t>(std::ceil(static_cast<double>(height) * scale / factor)) * kSizeFactor;
    tw = static_cast<std::int64_t>(std::ceil(static_cast<double>(width) * scale / factor)) * kSizeFactor;
  }
  if (th <= 0 || tw <= 0 || th > 0xFFFFFFFFll || tw > 0xFFFFFFFFll) return make_error(Errc::InvalidArgument, strf("a picture of %u x %u has no valid size", height, width));
  PictureGrid g;
  g.height = height;
  g.width = width;
  g.target_h = static_cast<std::uint32_t>(th);
  g.target_w = static_cast<std::uint32_t>(tw);
  g.grid_h = g.target_h / kPatchSize;
  g.grid_w = g.target_w / kPatchSize;
  if (static_cast<std::uint64_t>(g.grid_h) * g.grid_w > kMaxPatches) {
    return make_error(Errc::LimitExceeded, strf("a picture of %u x %u has %llu patches, more than the %u the tower takes", height, width,
                                                static_cast<unsigned long long>(static_cast<std::uint64_t>(g.grid_h) * g.grid_w), kMaxPatches));
  }
  return g;
}

namespace {

// ---- torch's antialiased bicubic (aten/src/ATen/native/cpu/UpSampleKernel.cpp, HelperInterpCubic with `antialias`), in float32 as for a float tensor. The comments
// name where the arithmetic mixes types, because that is where the last bit of a weight comes from.
float aa_cubic(float x) {
  constexpr float a = -0.5F;
  x = std::fabs(x);
  if (x < 1.0) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2.0) return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
  return 0.0F;
}

struct AaWeights {
  std::vector<std::int64_t> xmin;   // per output
  std::vector<std::int64_t> xsize;  // per output
  std::vector<float> weights;       // [outputs, stride]
  std::int64_t stride{0};
};

AaWeights aa_weights(std::int64_t in_size, std::int64_t out_size) {
  AaWeights w;
  const float scale = static_cast<float>(in_size) / static_cast<float>(out_size);
  const float support = static_cast<float>((scale >= 1.0F) ? (4 * 0.5) * static_cast<double>(scale) : 4 * 0.5);
  w.stride = static_cast<std::int64_t>(std::ceil(support)) * 2 + 1;
  w.xmin.assign(static_cast<std::size_t>(out_size), 0);
  w.xsize.assign(static_cast<std::size_t>(out_size), 0);
  w.weights.assign(static_cast<std::size_t>(out_size * w.stride), 0.0F);
  for (std::int64_t i = 0; i < out_size; ++i) {
    const float center = static_cast<float>(static_cast<double>(scale) * (static_cast<double>(i) + 0.5 - 0.0));
    const float invscale = static_cast<float>(scale >= 1.0F ? 1.0 / static_cast<double>(scale) : 1.0);
    const std::int64_t lo = std::max<std::int64_t>(static_cast<std::int64_t>(static_cast<double>(center - support) + 0.5 + 0.0), 0);
    std::int64_t size = std::min<std::int64_t>(static_cast<std::int64_t>(static_cast<double>(center + support) + 0.5 + 0.0), in_size) - lo;
    size = std::clamp<std::int64_t>(size, 0, w.stride);
    float* row = w.weights.data() + static_cast<std::size_t>(i * w.stride);
    float total = 0.0F;
    for (std::int64_t j = 0; j < size; ++j) {
      const float rel = static_cast<float>(j + lo) - center;  // int64 - float: the integer goes to float first
      const float arg = static_cast<float>((static_cast<double>(rel) + 0.5 - 0.0) * static_cast<double>(invscale));
      const float v = aa_cubic(arg);
      row[j] = v;
      total += v;
    }
    if (total != 0.0F) {
      for (std::int64_t j = 0; j < size; ++j) row[j] /= total;
    }
    w.xmin[static_cast<std::size_t>(i)] = lo;
    w.xsize[static_cast<std::size_t>(i)] = size;
  }
  return w;
}

}  // namespace

std::vector<float> resize_bicubic_aa(std::span<const float> plane, std::uint32_t in_h, std::uint32_t in_w, std::uint32_t out_h, std::uint32_t out_w) {
  // the width first, then the height (the order of the generic separable kernel); a side that does not change is not passed over
  std::vector<float> current(plane.begin(), plane.end());
  std::uint32_t h = in_h, w = in_w;
  if (out_w != in_w) {
    const AaWeights weights = aa_weights(in_w, out_w);
    std::vector<float> next(static_cast<std::size_t>(h) * out_w);
    for (std::uint32_t y = 0; y < h; ++y) {
      const float* row = current.data() + static_cast<std::size_t>(y) * w;
      float* out = next.data() + static_cast<std::size_t>(y) * out_w;
      for (std::uint32_t x = 0; x < out_w; ++x) {
        const std::int64_t lo = weights.xmin[x], size = weights.xsize[x];
        const float* wt = weights.weights.data() + static_cast<std::size_t>(x) * static_cast<std::size_t>(weights.stride);
        float acc = row[lo] * wt[0];
        for (std::int64_t j = 1; j < size; ++j) acc += row[lo + j] * wt[j];
        out[x] = acc;
      }
    }
    current = std::move(next);
    w = out_w;
  }
  if (out_h != in_h) {
    const AaWeights weights = aa_weights(in_h, out_h);
    std::vector<float> next(static_cast<std::size_t>(out_h) * w);
    for (std::uint32_t y = 0; y < out_h; ++y) {
      const std::int64_t lo = weights.xmin[y], size = weights.xsize[y];
      const float* wt = weights.weights.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(weights.stride);
      float* out = next.data() + static_cast<std::size_t>(y) * w;
      for (std::uint32_t x = 0; x < w; ++x) {
        float acc = current[static_cast<std::size_t>(lo) * w + x] * wt[0];
        for (std::int64_t j = 1; j < size; ++j) acc += current[static_cast<std::size_t>(lo + j) * w + x] * wt[j];
        out[x] = acc;
      }
    }
    current = std::move(next);
    h = out_h;
  }
  (void)h;
  return current;
}

std::vector<float> patchify_planes(std::span<const float> planes01, std::uint32_t grid_h, std::uint32_t grid_w) {
  const std::uint32_t height = grid_h * kPatchSize, width = grid_w * kPatchSize;
  const std::size_t plane = static_cast<std::size_t>(height) * width;
  const std::uint32_t block_rows = grid_h / kMergeSize, block_cols = grid_w / kMergeSize;
  std::vector<float> out(static_cast<std::size_t>(grid_h) * grid_w * kPatchValues);
  for (std::uint32_t bh = 0; bh < block_rows; ++bh) {
    for (std::uint32_t bw = 0; bw < block_cols; ++bw) {
      for (std::uint32_t ih = 0; ih < kMergeSize; ++ih) {
        for (std::uint32_t iw = 0; iw < kMergeSize; ++iw) {
          const std::size_t row = ((static_cast<std::size_t>(bh) * block_cols + bw) * kMergeSize + ih) * kMergeSize + iw;
          float* patch = out.data() + row * kPatchValues;
          for (std::uint32_t c = 0; c < kChannels; ++c) {
            for (std::uint32_t py = 0; py < kPatchSize; ++py) {
              const std::size_t y = static_cast<std::size_t>(bh * kMergeSize + ih) * kPatchSize + py;
              for (std::uint32_t px = 0; px < kPatchSize; ++px) {
                const std::size_t x = static_cast<std::size_t>(bw * kMergeSize + iw) * kPatchSize + px;
                // the engine scales with two operations (mul by 2.0, then sub 1.0)
                const float scaled = planes01[c * plane + y * width + x] * 2.0F;
                const float v = scaled - 1.0F;
                for (std::uint32_t t = 0; t < kTemporalPatch; ++t) patch[((c * kTemporalPatch + t) * kPatchSize + py) * kPatchSize + px] = v;
              }
            }
          }
        }
      }
    }
  }
  return out;
}

Result<std::vector<float>> picture_patches(std::span<const std::uint8_t> rgb8, std::uint32_t height, std::uint32_t width, PictureGrid* grid_out) {
  Result<PictureGrid> grid = picture_grid(height, width);
  if (!grid) return std::move(grid).take_error();
  const std::size_t samples = static_cast<std::size_t>(height) * width;
  if (rgb8.size() != samples * kChannels) {
    return make_error(Errc::InvalidArgument, strf("a picture of %u x %u is %zu bytes of RGB, not %zu", height, width, samples * kChannels, rgb8.size()));
  }
  // the presentation: v / 127.5 - 1 (`_image_tensor`), then (x + 1) * 0.5 clamped to [0, 1] (`_qwen_frames`), one plane per channel
  std::vector<std::vector<float>> planes(kChannels, std::vector<float>(samples));
  for (std::size_t i = 0; i < samples; ++i) {
    for (std::uint32_t c = 0; c < kChannels; ++c) {
      const float unit = static_cast<float>(rgb8[i * kChannels + c]) / 127.5F - 1.0F;
      const float half = (unit + 1.0F) * 0.5F;
      planes[c][i] = std::clamp(half, 0.0F, 1.0F);
    }
  }
  const PictureGrid& g = grid.value();
  std::vector<float> resized(static_cast<std::size_t>(g.target_h) * g.target_w * kChannels);
  for (std::uint32_t c = 0; c < kChannels; ++c) {
    const std::size_t plane = static_cast<std::size_t>(g.target_h) * g.target_w;
    if (g.target_h == height && g.target_w == width) {
      std::copy(planes[c].begin(), planes[c].end(), resized.begin() + static_cast<std::ptrdiff_t>(c * plane));
    } else {
      const std::vector<float> one = resize_bicubic_aa(planes[c], height, width, g.target_h, g.target_w);
      std::copy(one.begin(), one.end(), resized.begin() + static_cast<std::ptrdiff_t>(c * plane));
    }
  }
  if (grid_out != nullptr) *grid_out = g;
  return patchify_planes(resized, g.grid_h, g.grid_w);
}

std::vector<float> interpolate_position_embeddings(std::span<const float> table, std::uint32_t side, std::uint32_t hidden, std::uint32_t grid_h, std::uint32_t grid_w,
                                                   DType activation) {
  // torch.linspace(0, side - 1, steps) in float32: the first half counts up from the start, the second half down from the end
  const auto linspace = [&](std::uint32_t steps) {
    std::vector<float> out(steps, 0.0F);
    if (steps == 1) return out;
    const float end = static_cast<float>(side - 1);
    const float step = end / static_cast<float>(steps - 1);
    const std::int64_t halfway = steps / 2;
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(steps); ++i) {
      out[static_cast<std::size_t>(i)] = i < halfway ? 0.0F + step * static_cast<float>(i) : end - step * static_cast<float>(static_cast<std::int64_t>(steps) - i - 1);
    }
    return out;
  };
  struct Axis {
    std::vector<std::uint32_t> floor_index, ceil_index;
    std::vector<float> delta;
  };
  const auto axis_of = [&](std::uint32_t steps) {
    Axis a;
    const std::vector<float> positions = linspace(steps);
    for (float p : positions) {
      const auto fl = static_cast<std::int32_t>(p);  // .int(): truncation
      a.floor_index.push_back(static_cast<std::uint32_t>(fl));
      a.ceil_index.push_back(static_cast<std::uint32_t>(std::min<std::int32_t>(fl + 1, static_cast<std::int32_t>(side) - 1)));
      a.delta.push_back(p - static_cast<float>(fl));
    }
    return a;
  };
  const Axis rows = axis_of(grid_h), cols = axis_of(grid_w);
  const std::size_t patches = static_cast<std::size_t>(grid_h) * grid_w;
  // raster order first, the way the engine forms the four corners
  std::vector<float> raster(patches * hidden);
  for (std::uint32_t y = 0; y < grid_h; ++y) {
    for (std::uint32_t x = 0; x < grid_w; ++x) {
      const float dh = rows.delta[y], dw = cols.delta[x];
      const float weights[4] = {(1.0F - dh) * (1.0F - dw), (1.0F - dh) * dw, dh * (1.0F - dw), dh * dw};
      const std::uint32_t base_floor = rows.floor_index[y] * side, base_ceil = rows.ceil_index[y] * side;
      const std::uint32_t index[4] = {base_floor + cols.floor_index[x], base_floor + cols.ceil_index[x], base_ceil + cols.floor_index[x], base_ceil + cols.ceil_index[x]};
      float* out = raster.data() + (static_cast<std::size_t>(y) * grid_w + x) * hidden;
      float w[4];
      for (int k = 0; k < 4; ++k) w[k] = round_to(activation, weights[k]);  // the weights go to the table's type
      for (std::uint32_t c = 0; c < hidden; ++c) {
        float p[4];
        for (int k = 0; k < 4; ++k) p[k] = round_to(activation, table[static_cast<std::size_t>(index[k]) * hidden + c] * w[k]);  // pos_embeds.mul_(weights)
        float acc = p[0];
        for (int k = 1; k < 4; ++k) acc = round_to(activation, acc + p[k]);  // .add_(p1).add_(p2).add_(p3)
        out[c] = acc;
      }
    }
  }
  // then in merge-block order
  std::vector<float> out(patches * hidden);
  const std::uint32_t block_rows = grid_h / kMergeSize, block_cols = grid_w / kMergeSize;
  for (std::uint32_t bh = 0; bh < block_rows; ++bh) {
    for (std::uint32_t bw = 0; bw < block_cols; ++bw) {
      for (std::uint32_t ih = 0; ih < kMergeSize; ++ih) {
        for (std::uint32_t iw = 0; iw < kMergeSize; ++iw) {
          const std::size_t to = ((static_cast<std::size_t>(bh) * block_cols + bw) * kMergeSize + ih) * kMergeSize + iw;
          const std::size_t from = static_cast<std::size_t>(bh * kMergeSize + ih) * grid_w + (bw * kMergeSize + iw);
          std::copy_n(raster.data() + from * hidden, hidden, out.data() + to * hidden);
        }
      }
    }
  }
  return out;
}

VisionRotary vision_rotary(std::uint32_t grid_h, std::uint32_t grid_w, std::uint32_t head_dim) {
  const std::uint32_t pairs = head_dim / 2;   // the engine's rotary embedding has dim = head_dim / 2 and uses its even indices
  const std::uint32_t axis_pairs = pairs / 2;  // so each axis turns half of the pairs
  std::vector<float> inverse(axis_pairs);
  for (std::uint32_t p = 0; p < axis_pairs; ++p) {
    const float exponent = static_cast<float>(2 * p) / static_cast<float>(pairs);
    inverse[p] = 1.0F / std::pow(10000.0F, exponent);
  }
  VisionRotary out;
  const std::size_t patches = static_cast<std::size_t>(grid_h) * grid_w;
  out.cos.resize(patches * pairs);
  out.sin.resize(patches * pairs);
  const std::uint32_t block_rows = grid_h / kMergeSize, block_cols = grid_w / kMergeSize;
  for (std::uint32_t bh = 0; bh < block_rows; ++bh) {
    for (std::uint32_t bw = 0; bw < block_cols; ++bw) {
      for (std::uint32_t ih = 0; ih < kMergeSize; ++ih) {
        for (std::uint32_t iw = 0; iw < kMergeSize; ++iw) {
          const std::size_t token = ((static_cast<std::size_t>(bh) * block_cols + bw) * kMergeSize + ih) * kMergeSize + iw;
          const float row = static_cast<float>(bh * kMergeSize + ih), col = static_cast<float>(bw * kMergeSize + iw);
          for (std::uint32_t p = 0; p < axis_pairs; ++p) {
            const float row_angle = row * inverse[p], col_angle = col * inverse[p];
            out.cos[token * pairs + p] = std::cos(row_angle);
            out.sin[token * pairs + p] = std::sin(row_angle);
            out.cos[token * pairs + axis_pairs + p] = std::cos(col_angle);
            out.sin[token * pairs + axis_pairs + p] = std::sin(col_angle);
          }
        }
      }
    }
  }
  return out;
}

// ========================================================================================================================== the prompt around it

std::array<std::vector<std::int64_t>, 3> mrope_positions(std::span<const VisualSpan> visuals, std::uint32_t seq_len) {
  std::array<std::vector<std::int64_t>, 3> positions;
  for (auto& axis : positions) axis.assign(seq_len, 0);
  std::int64_t cursor = 0, offset = 0;
  const auto fill_text = [&](std::int64_t from, std::int64_t to) {
    for (std::int64_t i = from; i < to; ++i) {
      for (auto& axis : positions) axis[static_cast<std::size_t>(i)] = i + offset;
    }
  };
  for (const VisualSpan& v : visuals) {
    const std::int64_t start = v.start, size = v.tokens();
    if (cursor < start) fill_text(cursor, start);
    const std::int64_t end = start + size;
    // the engine's grid.max() // 2 is over (1, 2 * rows, 2 * cols)
    const std::int64_t max_grid = std::max<std::int64_t>({1, 2 * static_cast<std::int64_t>(v.rows), 2 * static_cast<std::int64_t>(v.cols)}) / 2;
    for (std::int64_t i = start; i < end && i < static_cast<std::int64_t>(seq_len); ++i) {
      const std::int64_t at = i - start;
      positions[0][static_cast<std::size_t>(i)] = start + offset;
      positions[1][static_cast<std::size_t>(i)] = start + offset + at / v.cols;
      positions[2][static_cast<std::size_t>(i)] = start + offset + at % v.cols;
    }
    offset += max_grid - size;
    cursor = end;
  }
  if (cursor < static_cast<std::int64_t>(seq_len)) fill_text(cursor, seq_len);
  return positions;
}

std::vector<std::uint8_t> token_tags(std::span<const VisualSpan> visuals, std::uint32_t seq_len) {
  std::vector<std::uint8_t> tags(seq_len, 1);
  for (const VisualSpan& v : visuals) {
    const std::int64_t from = std::max<std::int64_t>(0, static_cast<std::int64_t>(v.start) - 1);
    const std::int64_t to = std::min<std::int64_t>(seq_len, static_cast<std::int64_t>(v.start) + v.tokens() + 1);
    for (std::int64_t i = from; i < to; ++i) tags[static_cast<std::size_t>(i)] = 0;
  }
  return tags;
}

// ========================================================================================================================== the tower

namespace {

// LayerNorm over the rows of x, [rows, width]: (x - mean) / sqrt(var + eps) * weight + bias, the sums in double, rounded to float32 once.
void layer_norm_rows(std::span<const float> x, std::size_t rows, std::size_t width, std::span<const float> weight, std::span<const float> bias, double eps,
                     std::vector<float>& out) {
  out.resize(rows * width);
  for (std::size_t r = 0; r < rows; ++r) {
    const float* in = x.data() + r * width;
    double mean = 0.0;
    for (std::size_t i = 0; i < width; ++i) mean += static_cast<double>(in[i]);
    mean /= static_cast<double>(width);
    double var = 0.0;
    for (std::size_t i = 0; i < width; ++i) {
      const double d = static_cast<double>(in[i]) - mean;
      var += d * d;
    }
    var /= static_cast<double>(width);
    const double inv = 1.0 / std::sqrt(var + eps);
    float* dst = out.data() + r * width;
    for (std::size_t i = 0; i < width; ++i) {
      dst[i] = static_cast<float>((static_cast<double>(in[i]) - mean) * inv * static_cast<double>(weight[i]) + static_cast<double>(bias[i]));
    }
  }
}

LinearWeights slice_rows(const LinearWeights& w, std::uint32_t row0, std::uint32_t rows) {
  LinearWeights out;
  out.out_features = rows;
  out.in_features = w.in_features;
  out.rotation_group = 0;
  out.weight.assign(w.weight.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row0) * w.in_features),
                    w.weight.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(row0 + rows) * w.in_features));
  if (!w.bias.empty()) out.bias.assign(w.bias.begin() + row0, w.bias.begin() + row0 + rows);
  return out;
}

Error with_context(Error error, const std::string& prefix) {
  error.message = prefix + ": " + error.message;
  return error;
}

}  // namespace

struct VisionEncoder::Impl : ltx25::detail::StageOps {
  VisionDims dims;
  const SafetensorsFile* file{nullptr};
  bool loaded{false};

  struct Norm {
    std::vector<float> weight, bias;
  };
  struct Block {
    LinearDevice q, k, v, out, fc1, fc2;
    Norm norm1, norm2;
  };
  struct Merger {
    Norm norm;
    LinearDevice fc1, fc2;
  };
  std::optional<LinearDevice> patch_embed;
  std::vector<float> pos_table;  // [positions, hidden] float32 (the checkpoint's values)
  std::vector<Block> blocks;
  std::optional<Merger> merger;
  std::vector<Merger> deep;

  struct Scratch {
    std::uint32_t patches{0};
    bool made{false};
    std::optional<host::Buffer> in;                      // [N, 1536]
    std::optional<host::Buffer> x, n, attn, f;           // [N, hidden]
    std::optional<host::Buffer> h;                       // [N, ffn]
    std::optional<host::Buffer> cos, sin;                // float32 [heads, N, pairs]
    std::optional<host::Buffer> merge_in, merge_h, merge_out;  // [M, 4 * hidden], [M, 4 * hidden], [M, out_hidden]
    AttentionScratch att;
  } scratch;

  Impl(host::Context& context, const VisionDims& d, DType activation, BlockOptions block_options)
      : StageOps(context, activation, std::move(block_options), d.heads, d.head_dim(), d.norm_eps, kLabel), dims(d) {}

  // ---------------------------------------------------------------------------------------------------------------------------- weights

  Result<std::vector<float>> vector_of(const std::string& key, std::uint64_t want) {
    Result<std::vector<float>> values = ltx25::read_vector(*file, key);
    if (!values) return with_context(std::move(values).take_error(), key);
    if (values.value().size() != want) {
      return make_error(Errc::InvalidArgument, strf("'%s' has %zu values, expected %llu", key.c_str(), values.value().size(), static_cast<unsigned long long>(want)));
    }
    return values;
  }

  Result<LinearWeights> linear_of(const std::string& stem, std::uint32_t out, std::uint32_t in) {
    Result<LinearWeights> w = ltx25::read_linear(*file, stem);
    if (!w) return with_context(std::move(w).take_error(), stem);
    if (w.value().out_features != out || w.value().in_features != in) {
      return make_error(Errc::InvalidArgument, strf("'%s' is [%u, %u], expected [%u, %u]", stem.c_str(), w.value().out_features, w.value().in_features, out, in));
    }
    if (w.value().bias.size() != out) return make_error(Errc::InvalidArgument, strf("'%s' has no bias of %u values", stem.c_str(), out));
    return w;
  }

  Result<LinearDevice> upload(const std::string& stem, const LinearWeights& w, std::uint32_t out, std::uint32_t in) { return upload_layer(stem, w, out, in); }

  Result<Norm> norm_of(const std::string& stem, std::uint32_t width) {
    Norm n;
    Result<std::vector<float>> w = vector_of(stem + ".weight", width);
    if (!w) return std::move(w).take_error();
    Result<std::vector<float>> b = vector_of(stem + ".bias", width);
    if (!b) return std::move(b).take_error();
    n.weight = std::move(w).value();
    n.bias = std::move(b).value();
    return n;
  }

  Result<LinearDevice> layer_of(const std::string& stem, std::uint32_t out, std::uint32_t in) {
    Result<LinearWeights> w = linear_of(stem, out, in);
    if (!w) return std::move(w).take_error();
    return upload(stem, w.value(), out, in);
  }

  Result<Merger> merger_of(const std::string& stem, std::uint32_t norm_width) {
    Result<Norm> n = norm_of(stem + ".norm", norm_width);
    if (!n) return std::move(n).take_error();
    Result<LinearDevice> fc1 = layer_of(stem + ".linear_fc1", dims.merged_width(), dims.merged_width());
    if (!fc1) return std::move(fc1).take_error();
    Result<LinearDevice> fc2 = layer_of(stem + ".linear_fc2", dims.out_hidden, dims.merged_width());
    if (!fc2) return std::move(fc2).take_error();
    return Merger{std::move(n).value(), std::move(fc1).value(), std::move(fc2).value()};
  }

  Status load() {
    // the patch embedding: a Conv3d [hidden, 3, 2, 16, 16] whose stride is its kernel, which is a [hidden, 1536] linear over a patch's values
    {
      Result<std::vector<float>> weight = vector_of("visual.patch_embed.proj.weight", static_cast<std::uint64_t>(dims.hidden) * kPatchValues);
      if (!weight) return weight.error();
      Result<std::vector<float>> bias = vector_of("visual.patch_embed.proj.bias", dims.hidden);
      if (!bias) return bias.error();
      LinearWeights w;
      w.out_features = dims.hidden;
      w.in_features = kPatchValues;
      w.weight = std::move(weight).value();
      w.bias = std::move(bias).value();
      Result<LinearDevice> layer = upload("patch embedding", w, dims.hidden, kPatchValues);
      if (!layer) return layer.error();
      patch_embed.emplace(std::move(layer).value());
    }
    {
      Result<std::vector<float>> table = vector_of("visual.pos_embed.weight", static_cast<std::uint64_t>(dims.positions) * dims.hidden);
      if (!table) return table.error();
      pos_table = std::move(table).value();
    }
    blocks.clear();
    blocks.reserve(dims.depth);
    for (std::uint32_t i = 0; i < dims.depth; ++i) {
      const std::string stem = block_key(i, "attn.qkv");
      Result<LinearWeights> qkv = linear_of(stem, 3 * dims.hidden, dims.hidden);
      if (!qkv) return qkv.error();
      std::vector<LinearDevice> parts;  // the fused rows are the queries, then the keys, then the values
      parts.reserve(3);
      const char* const part_names[3] = {"q", "k", "v"};
      for (std::uint32_t p = 0; p < 3; ++p) {
        const LinearWeights piece = slice_rows(qkv.value(), p * dims.hidden, dims.hidden);
        Result<LinearDevice> layer = upload(strf("%s.%s", stem.c_str(), part_names[p]), piece, dims.hidden, dims.hidden);
        if (!layer) return layer.error();
        parts.push_back(std::move(layer).value());
      }
      Result<LinearDevice> out = layer_of(block_key(i, "attn.proj"), dims.hidden, dims.hidden);
      if (!out) return out.error();
      Result<LinearDevice> fc1 = layer_of(block_key(i, "mlp.linear_fc1"), dims.ffn, dims.hidden);
      if (!fc1) return fc1.error();
      Result<LinearDevice> fc2 = layer_of(block_key(i, "mlp.linear_fc2"), dims.hidden, dims.ffn);
      if (!fc2) return fc2.error();
      Result<Norm> n1 = norm_of(block_key(i, "norm1"), dims.hidden);
      if (!n1) return n1.error();
      Result<Norm> n2 = norm_of(block_key(i, "norm2"), dims.hidden);
      if (!n2) return n2.error();
      blocks.push_back(Block{std::move(parts[0]), std::move(parts[1]), std::move(parts[2]), std::move(out).value(), std::move(fc1).value(), std::move(fc2).value(),
                             std::move(n1).value(), std::move(n2).value()});
    }
    {
      Result<Merger> m = merger_of("visual.merger", dims.hidden);
      if (!m) return m.error();
      merger.emplace(std::move(m).value());
    }
    deep.clear();
    for (std::size_t k = 0; k < dims.deepstack.size(); ++k) {
      Result<Merger> m = merger_of("visual.deepstack_merger_list." + std::to_string(k), dims.merged_width());
      if (!m) return m.error();
      deep.push_back(std::move(m).value());
    }
    loaded = true;
    return {};
  }

  // ---------------------------------------------------------------------------------------------------------------------------- scratch

  Result<host::Buffer> make(std::uint64_t bytes) { return ctx->allocate(std::max<std::uint64_t>(bytes, 16)); }

  Status ensure_scratch(std::uint32_t patches) {
    if (scratch.made && scratch.patches == patches) return {};
    rotation.valid = false;
    if (Status s = ctx->synchronize(); !s.ok()) return s;
    Scratch fresh;
    fresh.patches = patches;
    const std::uint64_t a = act_bytes();
    const std::uint64_t N = patches, M = patches / (kMergeSize * kMergeSize), H = dims.hidden, F = dims.ffn;
    const std::uint64_t pairs = dims.head_dim() / 2;
    struct Item {
      std::optional<host::Buffer>* slot;
      std::uint64_t bytes;
    };
    const Item items[] = {
        {&fresh.in, N * kPatchValues * a},
        {&fresh.x, N * H * a},
        {&fresh.n, N * H * a},
        {&fresh.attn, N * H * a},
        {&fresh.f, N * H * a},
        {&fresh.h, N * F * a},
        {&fresh.cos, static_cast<std::uint64_t>(dims.heads) * N * pairs * kAuxBytes},
        {&fresh.sin, static_cast<std::uint64_t>(dims.heads) * N * pairs * kAuxBytes},
        {&fresh.merge_in, M * dims.merged_width() * a},
        {&fresh.merge_h, M * dims.merged_width() * a},
        {&fresh.merge_out, M * dims.out_hidden * a},
    };
    for (const Item& item : items) {
      Result<host::Buffer> buffer = make(item.bytes);
      if (!buffer) return std::move(buffer).take_error();
      item.slot->emplace(std::move(buffer).value());
    }
    if (Status s = ensure_attention(fresh.att, N, N); !s.ok()) return s;
    // this tower runs the dense form whatever the stage's fused-attention choice is (its heads are 72 wide): the score buffers must be there
    if (Status s = ensure_dense_scores(fresh.att); !s.ok()) return s;
    fresh.made = true;
    scratch = std::move(fresh);
    return {};
  }

  // ---------------------------------------------------------------------------------------------------------------------------- operations

  Status add_into(const host::Buffer& x, const host::Buffer& a, std::uint64_t rows, std::uint64_t cols) {
    rotation.valid = false;
    return run_op(op_desc(ZETHUS_OP_ADD, act, rows, cols), {{&x, 0}, {&a, 0}, {&x, 0}});
  }

  Status merge_heads(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens) {
    rotation.valid = false;
    zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_MERGE, act, tokens, 0);
    d.heads = heads;
    d.head_dim = head_dim;
    return run_op(d, {{&x, 0}, {&y, 0}});
  }

  // The stream (or any [rows, cols] buffer of the activation type) on the host as float32.
  Result<std::vector<float>> fetch(const host::Buffer& buffer, std::uint64_t elements) {
    if (Status s = ctx->synchronize(); !s.ok()) return std::move(s).take_error();
    std::vector<std::byte> bytes(static_cast<std::size_t>(elements * act_bytes()));
    if (Status s = ctx->download(buffer, 0, bytes); !s.ok()) return std::move(s).take_error();
    return decode(act, bytes);
  }

  // dst = LayerNorm(src) over `rows` rows of `cols`, formed on the host in float32 and rounded once to the activation type.
  Status host_layer_norm(const host::Buffer& src, const host::Buffer& dst, std::uint64_t rows, std::uint64_t cols, const Norm& norm, double& host_seconds) {
    Result<std::vector<float>> in = fetch(src, rows * cols);
    if (!in) return std::move(in).take_error();
    const auto started = std::chrono::steady_clock::now();
    std::vector<float> out;
    layer_norm_rows(in.value(), static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), norm.weight, norm.bias, static_cast<double>(dims.norm_eps), out);
    host_seconds += seconds_since(started);
    return upload_into(dst, act, out);
  }

  // The exact GELU (erf) of a merger, in place on the host: the stream down, 0.5 x (1 + erf(x / sqrt 2)) in float32, one rounding on the way back up.
  Status host_gelu(const host::Buffer& buffer, std::uint64_t elements, double& host_seconds) {
    Result<std::vector<float>> in = fetch(buffer, elements);
    if (!in) return std::move(in).take_error();
    const auto started = std::chrono::steady_clock::now();
    std::vector<float> out(in.value().size());
    for (std::size_t i = 0; i < out.size(); ++i) {
      const float v = in.value()[i];
      out[i] = v * 0.5F * (1.0F + std::erf(v * 0.70710678118654752440F));
    }
    host_seconds += seconds_since(started);
    return upload_into(buffer, act, out);
  }

  // The rows of the stream `merged_in` ([tokens, 4 * hidden], the rows of a 2 x 2 block joined) through a merger's two linears; the product is left in merge_out.
  Status merge_mlp(const Merger& m, std::uint64_t tokens, double& host_seconds) {
    Scratch& s = scratch;
    ZT_TRY_STAGE("merger fc1", linear(m.fc1, *s.merge_in, tokens, *s.merge_h, act));
    ZT_TRY_STAGE("merger activation", host_gelu(*s.merge_h, tokens * dims.merged_width(), host_seconds));
    ZT_TRY_STAGE("merger fc2", linear(m.fc2, *s.merge_h, tokens, *s.merge_out, act));
    return {};
  }

  // The dense attention of one block over all the picture's tokens, no mask: the scores are float32, the probabilities in the activation type, a piece of query rows
  // at a time (the same arithmetic as the LTX stage's dense form, whose private function this is a copy of).
  Status dense_attention(std::uint64_t T) {
    AttentionScratch& s = scratch.att;
    const std::uint64_t H = heads, d = head_dim;
    const std::uint64_t a = act_bytes();
    const bool narrow = act != DType::F32;
    const host::Buffer& probability_buffer = narrow ? *s.probs : *s.scores;
    const std::uint64_t rows_per_piece = score_rows(T, T);
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    for (std::uint64_t q0 = 0; q0 < T; q0 += rows_per_piece) {
      const std::uint64_t rows = std::min(rows_per_piece, T - q0);
      GemmShape scores;
      scores.m = static_cast<std::int64_t>(rows);
      scores.n = static_cast<std::int64_t>(T);
      scores.k = static_cast<std::int64_t>(d);
      scores.batch = static_cast<std::int64_t>(H);
      scores.trans_b = true;
      scores.a = scores.b = act;
      scores.c = DType::F32;
      scores.lda = scores.ldb = static_cast<std::int64_t>(d);
      scores.ldc = static_cast<std::int64_t>(T);
      scores.stride_a = static_cast<std::int64_t>(T * d);
      scores.stride_b = static_cast<std::int64_t>(T * d);
      scores.stride_c = static_cast<std::int64_t>(rows * T);
      scores.alpha = scale;
      ZT_TRY_STAGE("attention scores", gemm(scores, {&*s.qh, q0 * d * a}, {&*s.kh, 0}, {&*s.scores, 0}));
      zethus_op_desc softmax = op_desc(ZETHUS_OP_SOFTMAX_ROWS, DType::F32, H * rows, T);
      if (narrow) {
        softmax.flags = ZETHUS_SOFTMAX_OUTPUT_AUX;
        softmax.aux_dtype = code(act);
        ZT_TRY_STAGE("attention softmax", run_op(softmax, {{&*s.scores, 0}, {&probability_buffer, 0}}));
      } else {
        ZT_TRY_STAGE("attention softmax", run_op(softmax, {{&*s.scores, 0}, {&*s.scores, 0}}));
      }
      GemmShape values;
      values.m = static_cast<std::int64_t>(rows);
      values.n = static_cast<std::int64_t>(d);
      values.k = static_cast<std::int64_t>(T);
      values.batch = static_cast<std::int64_t>(H);
      values.a = values.b = values.c = act;
      values.lda = static_cast<std::int64_t>(T);
      values.ldb = static_cast<std::int64_t>(d);
      values.ldc = static_cast<std::int64_t>(d);
      values.stride_a = static_cast<std::int64_t>(rows * T);
      values.stride_b = static_cast<std::int64_t>(T * d);
      values.stride_c = static_cast<std::int64_t>(T * d);
      ZT_TRY_STAGE("attention values", gemm(values, {&probability_buffer, 0}, {&*s.vh, 0}, {&*s.ctxh, q0 * d * a}));
    }
    return {};
  }

  Status run_block(std::uint32_t index, std::uint64_t N, double& host_seconds) {
    Scratch& s = scratch;
    const Block& b = blocks[index];
    const std::uint64_t H = dims.hidden;
    AttentionScratch& at = s.att;

    ZT_TRY_STAGE("attention norm", host_layer_norm(*s.x, *s.n, N, H, b.norm1, host_seconds));
    ZT_TRY_STAGE("query projection", linear(b.q, *s.n, N, *at.qlin, act));
    ZT_TRY_STAGE("key projection", linear(b.k, *s.n, N, *at.klin, act));
    ZT_TRY_STAGE("value projection", linear(b.v, *s.n, N, *at.vlin, act));
    ZT_TRY_STAGE("query heads", heads_split(*at.qlin, *at.qh, N, &*s.cos, &*s.sin));
    ZT_TRY_STAGE("key heads", heads_split(*at.klin, *at.kh, N, &*s.cos, &*s.sin));
    ZT_TRY_STAGE("value heads", heads_split(*at.vlin, *at.vh, N, nullptr, nullptr));
    ZT_TRY_STAGE("attention", dense_attention(N));
    ZT_TRY_STAGE("heads merge", merge_heads(*at.ctxh, *at.core, N));
    ZT_TRY_STAGE("output projection", linear(b.out, *at.core, N, *s.attn, act));
    ZT_TRY_STAGE("attention residual", add_into(*s.x, *s.attn, N, H));

    ZT_TRY_STAGE("feed-forward norm", host_layer_norm(*s.x, *s.n, N, H, b.norm2, host_seconds));
    ZT_TRY_STAGE("fc1", linear(b.fc1, *s.n, N, *s.h, act));
    ZT_TRY_STAGE("feed-forward activation", gelu(*s.h, N, dims.ffn));
    ZT_TRY_STAGE("fc2", linear(b.fc2, *s.h, N, *s.f, act));
    ZT_TRY_STAGE("feed-forward residual", add_into(*s.x, *s.f, N, H));
    return {};
  }

  // ---------------------------------------------------------------------------------------------------------------------------- run

  Result<VisionResult> run(std::span<const float> patches, std::uint32_t grid_h, std::uint32_t grid_w, const std::function<bool()>& cancelled, bool capture) {
    const auto started = std::chrono::steady_clock::now();
    if (!loaded) return make_error(Errc::InvalidHandle, strf("%s: the tower is not loaded (it was released)", kLabel));
    if (grid_h == 0 || grid_w == 0 || grid_h % kMergeSize != 0 || grid_w % kMergeSize != 0) {
      return make_error(Errc::InvalidArgument, strf("%s: a grid of %u x %u patches is not a whole number of 2 x 2 blocks", kLabel, grid_h, grid_w));
    }
    const std::uint64_t N = static_cast<std::uint64_t>(grid_h) * grid_w;
    if (N > kMaxPatches) return make_error(Errc::LimitExceeded, strf("%s: %llu patches, the tower takes at most %u", kLabel, static_cast<unsigned long long>(N), kMaxPatches));
    if (patches.size() != N * kPatchValues) {
      return make_error(Errc::InvalidArgument, strf("%s: %zu values for %llu patches of %u", kLabel, patches.size(), static_cast<unsigned long long>(N), kPatchValues));
    }
    const std::uint64_t M = N / (kMergeSize * kMergeSize);
    const std::uint64_t H = dims.hidden;
    VisionResult result;
    result.tokens = static_cast<std::uint32_t>(M);
    double host_seconds = 0.0;
    if (Status s = ensure_scratch(static_cast<std::uint32_t>(N)); !s.ok()) return stage_error("scratch", std::move(s).take_error());
    Scratch& s = scratch;

    // the tables of this grid
    {
      const auto host_started = std::chrono::steady_clock::now();
      const std::vector<float> pos = interpolate_position_embeddings(pos_table, dims.grid_side(), dims.hidden, grid_h, grid_w, act);
      const VisionRotary rotary = vision_rotary(grid_h, grid_w, dims.head_dim());
      const std::uint64_t pairs = dims.head_dim() / 2;
      std::vector<float> cos_all(static_cast<std::size_t>(dims.heads) * rotary.cos.size()), sin_all(cos_all.size());
      for (std::uint32_t h = 0; h < dims.heads; ++h) {
        std::copy(rotary.cos.begin(), rotary.cos.end(), cos_all.begin() + static_cast<std::ptrdiff_t>(h * rotary.cos.size()));
        std::copy(rotary.sin.begin(), rotary.sin.end(), sin_all.begin() + static_cast<std::ptrdiff_t>(h * rotary.sin.size()));
      }
      (void)pairs;
      host_seconds += seconds_since(host_started);
      ZT_TRY_STAGE("rotary tables", upload_into(*s.cos, kAux, cos_all));
      ZT_TRY_STAGE("rotary tables", upload_into(*s.sin, kAux, sin_all));
      // the patch embedding, then the position embedding added to it
      ZT_TRY_STAGE("patches", upload_into(*s.in, act, patches));
      ZT_TRY_STAGE("patch embedding", linear(*patch_embed, *s.in, N, *s.x, act));
      ZT_TRY_STAGE("position embedding", upload_into(*s.n, act, pos));
      ZT_TRY_STAGE("position embedding", add_into(*s.x, *s.n, N, H));
    }
    if (capture) {
      Result<std::vector<float>> v = fetch(*s.x, N * H);
      if (!v) return stage_error("capture embed", std::move(v).take_error());
      result.stages.push_back({"embed", std::move(v).value()});
    }

    for (std::uint32_t i = 0; i < dims.depth; ++i) {
      if (cancelled && cancelled()) return make_error(Errc::Cancelled, strf("%s: stopped before block %u", kLabel, i));
      if (Status st = run_block(i, N, host_seconds); !st.ok()) {
        Error e = std::move(st).take_error();
        e.message = strf("block %u: ", i) + e.message;
        return e;
      }
      if (capture && (i == 0 || i + 1 == dims.depth)) {
        Result<std::vector<float>> v = fetch(*s.x, N * H);
        if (!v) return stage_error("capture block", std::move(v).take_error());
        result.stages.push_back({strf("block%u", i), std::move(v).value()});
      }
      // a deep-stack merger over this block's stream: the rows of a 2 x 2 block joined, LayerNorm over them, the two products
      const auto at = std::find(dims.deepstack.begin(), dims.deepstack.end(), i);
      if (at != dims.deepstack.end()) {
        const std::size_t k = static_cast<std::size_t>(at - dims.deepstack.begin());
        const Merger& m = deep[k];
        ZT_TRY_STAGE("deep-stack norm", host_layer_norm(*s.x, *s.merge_in, M, dims.merged_width(), m.norm, host_seconds));
        if (Status st = merge_mlp(m, M, host_seconds); !st.ok()) return with_context(std::move(st).take_error(), strf("deep-stack merger %zu", k));
        Result<std::vector<float>> feature = fetch(*s.merge_out, M * dims.out_hidden);
        if (!feature) return stage_error("deep-stack features", std::move(feature).take_error());
        if (capture) result.stages.push_back({strf("deepstack%zu", k), feature.value()});
        result.deepstack.push_back(std::move(feature).value());
      }
    }

    // the main merger: LayerNorm over each patch (the width of the tower), then the rows of a 2 x 2 block joined
    ZT_TRY_STAGE("merger norm", host_layer_norm(*s.x, *s.merge_in, N, H, merger->norm, host_seconds));
    if (Status st = merge_mlp(*merger, M, host_seconds); !st.ok()) return with_context(std::move(st).take_error(), "merger");
    Result<std::vector<float>> merged = fetch(*s.merge_out, M * dims.out_hidden);
    if (!merged) return stage_error("merged tokens", std::move(merged).take_error());
    if (capture) result.stages.push_back({"merged", merged.value()});
    result.merged = std::move(merged).value();
    result.seconds = seconds_since(started);
    result.host_seconds = host_seconds;
    return result;
  }

  Status release() {
    if (Status s = ctx->synchronize(); !s.ok()) return s;
    scratch = Scratch{};
    blocks.clear();
    deep.clear();
    merger.reset();
    patch_embed.reset();
    pos_table.clear();
    pos_table.shrink_to_fit();
    loaded = false;
    release_activation_scratch();
    return {};
  }
};

Result<VisionEncoder> VisionEncoder::create(host::Context& context, const VisionDims& dims, DType activation, const SafetensorsFile& weights, ltx25::BlockOptions options) {
  if (Status s = check_activation(activation); !s.ok()) return std::move(s).take_error();
  if (Status s = check_dims(dims); !s.ok()) return std::move(s).take_error();
  auto impl = std::make_unique<Impl>(context, dims, activation, std::move(options));
  impl->file = &weights;
  if (Status s = impl->load(); !s.ok()) return std::move(s).take_error();
  return VisionEncoder(std::move(impl));
}

VisionEncoder::VisionEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VisionEncoder::VisionEncoder(VisionEncoder&&) noexcept = default;
VisionEncoder& VisionEncoder::operator=(VisionEncoder&&) noexcept = default;
VisionEncoder::~VisionEncoder() = default;

const VisionDims& VisionEncoder::dims() const noexcept { return impl_->dims; }
DType VisionEncoder::activation() const noexcept { return impl_->act; }

Result<VisionResult> VisionEncoder::run(std::span<const float> patches, std::uint32_t grid_h, std::uint32_t grid_w, const std::function<bool()>& cancelled, bool capture) {
  return impl_->run(patches, grid_h, grid_w, cancelled, capture);
}

Status VisionEncoder::release() { return impl_->release(); }

}  // namespace zethus::h3::vision
