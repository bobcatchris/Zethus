// The VSA attention of FastH3 Omni: see h3_vsa.hpp for what one layer does and why.

#include "zethus/core/h3_vsa.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "zethus/core/poll_site.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::h3 {

namespace {

constexpr std::uint64_t kBf16Bytes = 2;
constexpr std::uint64_t kF32Bytes = 4;
constexpr std::uint64_t kI32Bytes = 4;
constexpr std::uint64_t kMinBufferBytes = 16;
constexpr std::uint32_t kFeatures = 3 * kVsaHeadDim;  // a pooled tile (TRIP_POOL): mean | maximum | minimum of 128 channels
constexpr std::uint32_t kMaxSelectionThreads = 16;

Error with_context(Error error, const std::string& prefix) {
  error.message = prefix + ": " + error.message;
  return error;
}

template <class T>
std::span<const std::byte> bytes_of(const T* data, std::size_t count) {
  return {reinterpret_cast<const std::byte*>(data), count * sizeof(T)};
}

template <class T>
std::span<const std::byte> bytes_of(const std::vector<T>& v) {
  return bytes_of(v.data(), v.size());
}

Result<host::Buffer> allocate(host::Context& ctx, std::uint64_t bytes) { return ctx.allocate(std::max(bytes, kMinBufferBytes)); }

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
  d.head_dim = kVsaHeadDim;
  d.veda_tile_slots = slots;
  return d;
}

// A float32 batched product on the device, row-major: C[m, n] = alpha * op(A)[m, k] . op(B)[k, n] per batch member.
struct Product {
  std::int64_t m{0}, n{0}, k{0}, batch{0};
  bool transpose_b{false};
  std::int64_t lda{0}, ldb{0}, ldc{0};
  std::int64_t stride_a{0}, stride_b{0}, stride_c{0};
  double alpha{1.0};
};

Status product(host::Context& ctx, const Product& p, const host::Buffer& a, const host::Buffer& b, const host::Buffer& c) {
  zethus_gemm_desc d = host::make_gemm_desc();
  d.m = p.m;
  d.n = p.n;
  d.k = p.k;
  d.batch = p.batch;
  d.trans_a = ZETHUS_TRANS_NONE;
  d.trans_b = p.transpose_b ? ZETHUS_TRANS_TRANSPOSE : ZETHUS_TRANS_NONE;
  d.a_type = d.b_type = d.c_type = d.compute_type = ZETHUS_DTYPE_F32;
  d.lda = p.lda;
  d.ldb = p.ldb;
  d.ldc = p.ldc;
  d.stride_a = p.stride_a;
  d.stride_b = p.stride_b;
  d.stride_c = p.stride_c;
  d.alpha = p.alpha;
  d.beta = 0.0;
  Result<host::GemmRunReport> ran = ctx.gemm(d, {&a, 0}, {&b, 0}, {&c, 0});
  if (!ran) return std::move(ran).take_error();
  return {};
}

double milliseconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// The job's tile layout on the host: the packed layout's dense segments and its target video, tiled as the engine tiles them, and what the
// kernel and the tables can take of it. Shared by the advice for `auto` and by begin_job, so that the two say the same.
Result<vsa::TileLayout> plan_layout(const VsaOptions& options, const PackedLayout& packed, const VedaLayout& vl) {
  if (options.tile != kVsaTile) {
    return make_error(Errc::Unsupported, strf("VSA: tiles of %u rows were asked for; the device kernels run tiles of %u", options.tile, kVsaTile));
  }
  if (vl.sequence_length != packed.tokens) {
    return make_error(Errc::InvalidArgument, strf("VSA: the packed layout has %u tokens, the spans describe %u", packed.tokens, vl.sequence_length));
  }
  if (vl.target.rows() == 0 || vl.target.first + vl.target.rows() != vl.sequence_length) {
    return make_error(Errc::InvalidArgument, "VSA: the target span must be the last rows of the packed sequence");
  }
  const vsa::JobSpans spans = vsa::job_spans(packed, vl);
  Result<vsa::TileLayout> built = vsa::build_tile_layout(packed.tokens, spans.dense, spans.regions, options.tile, options.sparsity, options.ref_keep_rate);
  if (!built) return with_context(std::move(built).take_error(), "VSA tile layout");
  vsa::TileLayout layout = std::move(built).value();
  if (layout.n_tiles() > kVsaMaxTiles) {
    return make_error(Errc::Unsupported,
                      strf("VSA: this job's sequence of %u tokens takes %u tiles of %u rows; the sparse kernel runs at most %u (ask for attention "
                           "'flash' or a smaller job)",
                           packed.tokens, layout.n_tiles(), layout.tile, kVsaMaxTiles));
  }
  for (std::uint32_t t = 0; t < layout.n_tiles(); ++t) {
    if (layout.valid_count[t] < 1) {  // the table never lists a tile with no real row, so a layout that has one cannot be run
      return make_error(Errc::Internal, strf("VSA: tile %u of the layout has no real row", t));
    }
  }
  return layout;
}

}  // namespace

// ------------------------------------------------------------------------------------------------------- the selection, on the host

void prepare_vsa_tables(const vsa::TileLayout& layout, std::uint32_t heads, VsaTables& tables) {
  const std::uint32_t tiles = layout.n_tiles();
  const std::uint32_t prefix = layout.n_prefix_tiles;
  const std::uint32_t keep_total = layout.keep_total();
  tables.heads = heads;
  tables.tiles = tiles;
  tables.index.assign(static_cast<std::size_t>(heads) * tiles * tiles, 0);
  tables.count.assign(static_cast<std::size_t>(heads) * tiles, 0);
  for (std::uint32_t h = 0; h < heads; ++h) {
    for (std::uint32_t t = 0; t < tiles; ++t) {
      std::int32_t* row = tables.index.data() + (static_cast<std::size_t>(h) * tiles + t) * tiles;
      const bool is_prefix = t < prefix;
      const std::uint32_t fill = is_prefix ? tiles : prefix;  // a prefix query attends every tile; a video query the prefix and what it keeps
      for (std::uint32_t i = 0; i < fill; ++i) row[i] = static_cast<std::int32_t>(i);
      tables.count[static_cast<std::size_t>(h) * tiles + t] = static_cast<std::int32_t>(is_prefix ? tiles : prefix + keep_total);
    }
  }
}

namespace {

// Runs work(begin, end) over [0, total) on up to `threads` threads, the first range on the caller's. A thread that cannot be started leaves
// its range to the caller.
template <class Work>
void parallel_ranges(std::size_t total, std::size_t threads, const Work& work) {
  if (total == 0) return;
  threads = std::clamp<std::size_t>(threads, 1, total);
  if (threads == 1) {
    work(std::size_t{0}, total);
    return;
  }
  const std::size_t per = (total + threads - 1) / threads;
  std::vector<std::thread> pool;
  std::vector<std::pair<std::size_t, std::size_t>> inline_ranges;
  pool.reserve(threads - 1);
  for (std::size_t i = 1; i < threads; ++i) {
    const std::size_t begin = std::min(total, i * per);
    const std::size_t end = std::min(total, begin + per);
    if (begin >= end) break;
    try {
      pool.emplace_back([&work, begin, end] { work(begin, end); });
    } catch (...) {
      inline_ranges.emplace_back(begin, end);
    }
  }
  work(std::size_t{0}, std::min(total, per));
  for (const auto& [begin, end] : inline_ranges) work(begin, end);
  for (std::thread& t : pool) t.join();
}

// The regions of a layout as both selections (the host's, and VSA_SELECT on the device) take them: each inside the video tiles and keeping at
// least one tile, and the budgets adding up to the layout's keep_total.
Status check_selection_layout(const vsa::TileLayout& layout) {
  const std::uint32_t tiles = layout.n_tiles();
  const std::uint32_t prefix = layout.n_prefix_tiles;
  const std::uint32_t keep_total = layout.keep_total();
  std::uint32_t covered = 0;
  for (const vsa::Region& region : layout.regions) {
    if (region.start < prefix || region.stop > tiles || region.start >= region.stop || region.keep < 1) {
      return make_error(Errc::InvalidArgument, "VSA selection: a region of the layout lies outside its video tiles or keeps nothing");
    }
    covered += std::min(region.keep, region.stop - region.start);
  }
  if (covered != keep_total || prefix + keep_total > tiles) {
    return make_error(Errc::InvalidArgument, "VSA selection: the layout's keep budgets do not add up to its keep_total");
  }
  return {};
}

}  // namespace

Status select_vsa_tiles(const vsa::TileLayout& layout, std::span<const float> scores, std::uint32_t heads, VsaTables& tables, std::uint32_t threads) {
  const std::uint32_t tiles = layout.n_tiles();
  const std::uint32_t prefix = layout.n_prefix_tiles;
  const std::uint32_t video = layout.n_video_tiles();
  const std::uint32_t keep_total = layout.keep_total();
  if (tables.tiles != tiles || tables.heads < heads || tables.index.size() < static_cast<std::size_t>(heads) * tiles * tiles ||
      tables.count.size() < static_cast<std::size_t>(heads) * tiles) {
    return make_error(Errc::InvalidArgument,
                      strf("VSA selection: the tables are for %u heads of %u tiles, the selection is of %u heads of %u tiles", tables.heads, tables.tiles, heads, tiles));
  }
  if (scores.size() != static_cast<std::size_t>(heads) * tiles * tiles) {
    return make_error(Errc::InvalidArgument, strf("VSA selection: %u heads of %u tiles take %llu scores, not %llu", heads, tiles,
                                                  static_cast<unsigned long long>(static_cast<std::size_t>(heads) * tiles * tiles),
                                                  static_cast<unsigned long long>(scores.size())));
  }
  if (Status s = check_selection_layout(layout); !s.ok()) return s;
  if (video == 0 || heads == 0) return {};
  if (tables.count[prefix] != static_cast<std::int32_t>(prefix + keep_total)) {
    return make_error(Errc::InvalidArgument, "VSA selection: the tables were not prepared for this layout (prepare_vsa_tables)");
  }

  const std::size_t rows = static_cast<std::size_t>(heads) * video;
  const float lowest = -std::numeric_limits<float>::infinity();
  const auto work = [&](std::size_t begin, std::size_t end) {
    std::vector<std::uint32_t> ids;
    for (std::size_t r = begin; r < end; ++r) {
      const std::size_t h = r / video;
      const std::size_t query = prefix + r % video;
      const float* row_scores = scores.data() + (h * tiles + query) * tiles;
      std::int32_t* out = tables.index.data() + (h * tiles + query) * tiles + prefix;
      const auto key = [&](std::uint32_t tile) {
        const float s = row_scores[tile];
        return std::isnan(s) ? lowest : s;
      };
      const auto better = [&](std::uint32_t a, std::uint32_t b) {
        const float sa = key(a), sb = key(b);
        return sa > sb || (sa == sb && a < b);  // a total order: equal scores go to the lower tile
      };
      for (const vsa::Region& region : layout.regions) {
        const std::uint32_t n = region.stop - region.start;
        if (region.keep >= n) {
          for (std::uint32_t i = 0; i < n; ++i) *out++ = static_cast<std::int32_t>(region.start + i);
          continue;
        }
        ids.resize(n);
        std::iota(ids.begin(), ids.end(), region.start);
        std::nth_element(ids.begin(), ids.begin() + region.keep, ids.end(), better);
        std::sort(ids.begin(), ids.begin() + region.keep);
        for (std::uint32_t i = 0; i < region.keep; ++i) *out++ = static_cast<std::int32_t>(ids[i]);
      }
    }
  };

  std::size_t use = threads != 0 ? threads : std::min<std::size_t>(std::max(1U, std::thread::hardware_concurrency()), kMaxSelectionThreads);
  const std::size_t visits = rows * (tiles - prefix);  // about this many scores are looked at: a thread is worth it from a few tens of thousands
  use = std::min<std::size_t>(use, std::max<std::size_t>(1, visits / 32768));
  parallel_ranges(rows, use, work);
  return {};
}

// ------------------------------------------------------------------------------------------------------------------- the attention

struct H3VsaAttention::Impl {
  Impl(host::Context& context, VsaOptions o) : ctx(&context), options(o) {}

  host::Context* ctx;
  VsaOptions options;
  VsaStats stats;

  // ---- the job
  bool active{false};
  std::uint32_t tokens{0};
  std::optional<vsa::TileLayout> layout;
  std::optional<host::Buffer> perm;   // I32 [slots]
  std::optional<host::Buffer> valid;  // I32 [tiles]

  // ---- the scratch of one chunk, sized at the first layer (the head count is the layer's)
  struct Scratch {
    std::optional<host::Buffer> q, k, v, out, vt;  // the tiled side, [slots, heads * 128] bf16, and V^T
    std::optional<host::Buffer> feature_q, feature_k, feature_v;  // F32 [heads, tiles, 384]
    std::optional<host::Buffer> scores;  // F32 [heads, tiles, tiles]
    std::optional<host::Buffer> coarse;  // F32 [heads, tiles, 128]
    std::optional<host::Buffer> index, count;
  } scratch;
  std::uint32_t scratch_heads{0};
  std::uint32_t max_chunk{0};
  std::vector<float> scores_host;
  VsaTables tables;

  // ---- where the selection runs (VsaOptions::device_select)
  // The option, else the environment, read at begin_job; and whether the job's backend takes VSA_SELECT for this layout: unknown until the first
  // chunk that can use it queues the operation (an operation a backend refuses is refused when it is queued, before anything of it runs).
  VsaOptions::DeviceSelect select_mode{VsaOptions::DeviceSelect::Auto};
  enum class Support : std::uint8_t { Unknown, Yes, No };
  Support device_support{Support::Unknown};
  std::optional<host::Buffer> regions;  // I32 [8, 3]: the layout's regions as VSA_SELECT takes them, (start, stop, keep) a row, the rest zero

  // ---- the selection tap, a diagnostic that is inert without its variable: ZETHUS_VSA_TAP_DIR names a directory and ZETHUS_VSA_TAP_LAYERS
  // (default 0,1,2,8,16,24,32,49: the layers the engine's step-0 probe records) the layers; the first model call's scores and tables of those
  // layers are written there, a set of files for each layer and chunk, so that the tiles the core chose can be set beside the engine's.
  std::filesystem::path tap_dir;
  std::vector<std::uint32_t> tap_layers;
  std::uint32_t step{0};  // the model call the module is in (begin_step); the tap writes step 0's

  void read_tap_environment() {
    tap_dir.clear();
    tap_layers.clear();
    const char* dir = std::getenv("ZETHUS_VSA_TAP_DIR");
    if (dir == nullptr || *dir == '\0') return;
    tap_dir = path_from_utf8(dir);
    std::string text = "0,1,2,8,16,24,32,49";
    if (const char* given = std::getenv("ZETHUS_VSA_TAP_LAYERS"); given != nullptr && *given != '\0') text = given;
    std::uint64_t value = 0;
    bool digits = false;
    for (std::size_t i = 0; i <= text.size(); ++i) {
      if (i < text.size() && text[i] >= '0' && text[i] <= '9') {
        value = value * 10 + static_cast<std::uint64_t>(text[i] - '0');
        digits = true;
      } else if (digits) {
        tap_layers.push_back(static_cast<std::uint32_t>(value));
        value = 0;
        digits = false;
      }
    }
  }
  bool tapping(std::uint32_t layer) const {
    return !tap_dir.empty() && step == 0 && std::find(tap_layers.begin(), tap_layers.end(), layer) != tap_layers.end();
  }
  Status tap_selection(const AttentionCall& call, std::uint32_t first, std::uint32_t count, std::size_t score_count) const;

  void release() noexcept {
    if (ctx != nullptr && active) (void)ctx->synchronize();  // queued work may still read what is about to go
    scratch = {};
    scratch_heads = 0;
    max_chunk = 0;
    scores_host = {};
    tables = {};
    perm.reset();
    valid.reset();
    regions.reset();
    select_mode = VsaOptions::DeviceSelect::Auto;
    device_support = Support::Unknown;
    layout.reset();
    active = false;
    step = 0;
  }

  // Whether a chunk of this layer may be selected on the device: the job has not found its backend refusing the operation, and the tap (which reads
  // the scores and the tables on the host) is not on for the layer.
  bool device_selection_wanted(std::uint32_t layer) const {
    return select_mode != VsaOptions::DeviceSelect::Off && device_support != Support::No && !tapping(layer);
  }

  Status begin_job(const PackedLayout& packed, const VedaLayout& vl);
  Status prepare_device_selection();
  Status ensure_scratch(std::uint32_t heads);
  Status run_chunk(const AttentionCall& call, std::uint32_t first, std::uint32_t count);
};

// The tap's files for one chunk of one layer, in `<dir>/vsa.<layer>.<first head>`: `.scores.f32` (float32 [heads, tiles, tiles], the tile scores
// the selection read), `.index.i32` (int32 [heads, tiles, tiles], a row's tiles from the prefix on: the tiles each region kept, ascending, after
// the prefix), `.count.i32` (int32 [heads, tiles]) and `.json` (the layout's numbers), all little-endian as the host holds them.
Status H3VsaAttention::Impl::tap_selection(const AttentionCall& call, std::uint32_t first, std::uint32_t count, std::size_t score_count) const {
  const vsa::TileLayout& l = *layout;
  std::error_code made;
  std::filesystem::create_directories(tap_dir, made);
  if (made) return make_error(Errc::Io, strf("VSA tap: cannot create '%s': %s", tap_dir.string().c_str(), made.message().c_str()));
  const std::string stem = strf("vsa.%u.%u", call.layer, first);
  const auto put = [&](const char* suffix, const void* data, std::size_t bytes) -> Status {
    const std::filesystem::path file = tap_dir / (stem + suffix);
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    if (bytes != 0) out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!out) return make_error(Errc::Io, strf("VSA tap: cannot write '%s'", file.string().c_str()));
    return {};
  };
  const std::size_t tiles = l.n_tiles();
  if (Status s = put(".scores.f32", scores_host.data(), score_count * kF32Bytes); !s.ok()) return s;
  if (Status s = put(".index.i32", tables.index.data(), score_count * kI32Bytes); !s.ok()) return s;
  if (Status s = put(".count.i32", tables.count.data(), static_cast<std::size_t>(count) * tiles * kI32Bytes); !s.ok()) return s;
  json::Writer w(false);
  w.begin_object();
  w.key("layer").value(call.layer);
  w.key("first_head").value(first);
  w.key("heads").value(count);
  w.key("tiles").value(l.n_tiles());
  w.key("prefix_tiles").value(l.n_prefix_tiles);
  w.key("video_tiles").value(l.n_video_tiles());
  w.key("keep_total").value(l.keep_total());
  w.key("regions").begin_array();
  for (const vsa::Region& r : l.regions) {
    w.begin_object();
    w.key("start").value(r.start);
    w.key("stop").value(r.stop);
    w.key("keep").value(r.keep);
    w.end_object();
  }
  w.end_array();
  w.end_object();
  const std::string meta = w.str();
  return put(".json", meta.data(), meta.size());
}

Status H3VsaAttention::Impl::begin_job(const PackedLayout& packed, const VedaLayout& vl) {
  release();
  stats = {};
  read_tap_environment();
  Result<vsa::TileLayout> planned = plan_layout(options, packed, vl);
  if (!planned) return std::move(planned).take_error();
  layout.emplace(std::move(planned).value());
  tokens = packed.tokens;
  active = true;  // from here a failure leaves job state behind, and release() clears it

  const vsa::TileLayout& l = *layout;
  Result<host::Buffer> perm_buffer = allocate(*ctx, l.perm.size() * kI32Bytes);
  if (!perm_buffer) return std::move(perm_buffer).take_error();
  perm.emplace(std::move(perm_buffer).value());
  if (Status s = ctx->upload(*perm, 0, bytes_of(l.perm)); !s.ok()) return s;
  Result<host::Buffer> valid_buffer = allocate(*ctx, l.valid_count.size() * kI32Bytes);
  if (!valid_buffer) return std::move(valid_buffer).take_error();
  valid.emplace(std::move(valid_buffer).value());
  if (Status s = ctx->upload(*valid, 0, bytes_of(l.valid_count)); !s.ok()) return s;

  stats.tile = l.tile;
  stats.tiles = l.n_tiles();
  stats.prefix_tiles = l.n_prefix_tiles;
  stats.video_tiles = l.n_video_tiles();
  stats.regions = l.regions;
  stats.keep_per_query_tile = l.keep_total();

  // Where the keys are chosen: the option, else the diagnostic environment variable, else the device where the backend has the operation.
  select_mode = options.device_select;
  if (select_mode == VsaOptions::DeviceSelect::Auto) {
    if (const char* text = std::getenv("ZETHUS_H3_VSA_SELECT"); text != nullptr) {
      const std::string_view named(text);
      if (named == "off") select_mode = VsaOptions::DeviceSelect::Off;
      if (named == "on") select_mode = VsaOptions::DeviceSelect::On;
    }
  }
  if (select_mode != VsaOptions::DeviceSelect::Off) return prepare_device_selection();
  return {};
}

// The regions table VSA_SELECT reads, on the device for the job. A layout the operation cannot take (more regions than its table has rows) leaves
// the job on the host's selection, with the reason on the receipt, unless the device was insisted on.
Status H3VsaAttention::Impl::prepare_device_selection() {
  const vsa::TileLayout& l = *layout;
  static_assert(kVsaMaxTiles <= ZETHUS_VSA_SELECT_MAX_TILES, "the operation takes every layout the sparse kernel runs");
  if (Status s = check_selection_layout(l); !s.ok()) return s;
  if (l.regions.size() > ZETHUS_VSA_SELECT_MAX_REGIONS) {
    device_support = Support::No;
    stats.select_refused = strf("the layout has %zu video regions; VSA_SELECT takes at most %u", l.regions.size(),
                                static_cast<unsigned>(ZETHUS_VSA_SELECT_MAX_REGIONS));
    if (select_mode == VsaOptions::DeviceSelect::On) return make_error(Errc::Unsupported, "VSA: the selection was asked for on the device, and " + stats.select_refused);
    return {};
  }
  std::array<std::int32_t, 3 * ZETHUS_VSA_SELECT_MAX_REGIONS> table{};  // a row of zeros is a region that selects nothing
  for (std::size_t i = 0; i < l.regions.size(); ++i) {
    table[3 * i + 0] = static_cast<std::int32_t>(l.regions[i].start);
    table[3 * i + 1] = static_cast<std::int32_t>(l.regions[i].stop);
    table[3 * i + 2] = static_cast<std::int32_t>(l.regions[i].keep);
  }
  Result<host::Buffer> buffer = allocate(*ctx, table.size() * kI32Bytes);
  if (!buffer) return std::move(buffer).take_error();
  regions.emplace(std::move(buffer).value());
  return ctx->upload(*regions, 0, bytes_of(table.data(), table.size()));
}

Status H3VsaAttention::Impl::ensure_scratch(std::uint32_t heads) {
  if (scratch_heads == heads) return {};
  if (scratch_heads != 0) {
    return make_error(Errc::InvalidArgument, strf("VSA: a layer has %u heads, the job's earlier layers had %u", heads, scratch_heads));
  }
  const vsa::TileLayout& l = *layout;
  const std::uint64_t slots = l.num_slots();
  const std::uint64_t tiles = l.n_tiles();
  const std::uint64_t per_head = slots * kVsaHeadDim * kBf16Bytes;
  const std::uint32_t chunk = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(options.tiled_bytes / per_head, 1, heads));

  scratch = {};
  const std::uint64_t tiled = chunk * per_head;
  const std::uint64_t feature = static_cast<std::uint64_t>(chunk) * tiles * kFeatures * kF32Bytes;
  const std::uint64_t sizes[] = {tiled,
                                 tiled,
                                 tiled,
                                 tiled,
                                 tiled,
                                 feature,
                                 feature,
                                 feature,
                                 chunk * tiles * tiles * kF32Bytes,
                                 chunk * tiles * kVsaHeadDim * kF32Bytes,
                                 chunk * tiles * tiles * kI32Bytes,
                                 chunk * tiles * kI32Bytes};
  std::optional<host::Buffer>* const targets[] = {&scratch.q,         &scratch.k,         &scratch.v,      &scratch.out,   &scratch.vt,    &scratch.feature_q,
                                                  &scratch.feature_k, &scratch.feature_v, &scratch.scores, &scratch.coarse, &scratch.index, &scratch.count};
  for (std::size_t i = 0; i < std::size(sizes); ++i) {
    Result<host::Buffer> b = allocate(*ctx, sizes[i]);
    if (!b) {
      scratch = {};
      return std::move(b).take_error();
    }
    targets[i]->emplace(std::move(b).value());
  }
  prepare_vsa_tables(l, chunk, tables);
  // What the scores do not decide goes up now, once: the device selection writes the kept entries over it and nothing else, so every row's
  // prefix tiles, a prefix row's whole list and the counts stay as they are for the job's every chunk. (The host's selection uploads the whole
  // table each chunk, the same entries again.)
  if (select_mode != VsaOptions::DeviceSelect::Off && device_support != Support::No) {
    Status uploaded = ctx->upload(*scratch.index, 0, bytes_of(tables.index));
    if (uploaded.ok()) uploaded = ctx->upload(*scratch.count, 0, bytes_of(tables.count));
    if (!uploaded.ok()) {
      scratch = {};
      return uploaded;
    }
  }
  scores_host.assign(static_cast<std::size_t>(chunk) * tiles * tiles, 0.0F);
  max_chunk = chunk;
  scratch_heads = heads;
  stats.heads = heads;
  stats.chunk_heads = chunk;
  return {};
}

Status H3VsaAttention::Impl::run_chunk(const AttentionCall& call, std::uint32_t first, std::uint32_t count) {
  const vsa::TileLayout& l = *layout;
  const std::int64_t slots = static_cast<std::int64_t>(l.num_slots());
  const std::int64_t tiles = l.n_tiles();
  const std::int64_t packed_stride = static_cast<std::int64_t>(call.heads) * kVsaHeadDim;
  const std::int64_t tiled_stride = static_cast<std::int64_t>(count) * kVsaHeadDim;
  host::trace_mark("vsa_begin", call.layer, first);
  const auto stage = [&](const char* what, Status s) -> Status {
    if (s.ok()) return s;
    return with_context(std::move(s).take_error(), strf("VSA layer %u heads %u..%u, %s", call.layer, first, first + count - 1, what));
  };
  // The host's time inside the backend's calls that queue an operation: what the plugin costs per launch, apart from the device's own work
  // (a plugin that waits for each launch shows it here, and the scores' wait then has nothing left of the queue to wait for).
  const auto queued = [&](auto&& submit) -> Status {
    const auto started = std::chrono::steady_clock::now();
    Status s = submit();
    stats.issue_ms += milliseconds_since(started);
    ++stats.ops;
    return s;
  };

  // GATHER_TILES: the query, key and value rows of this chunk's heads into tile order.
  const host::Buffer* packed[3] = {call.q, call.k, call.v};
  const host::Buffer* tiled[3] = {&*scratch.q, &*scratch.k, &*scratch.v};
  const host::Buffer* features[3] = {&*scratch.feature_q, &*scratch.feature_k, &*scratch.feature_v};
  static constexpr const char* kGather[3] = {"gather query", "gather key", "gather value"};
  static constexpr const char* kPool[3] = {"pool query", "pool key", "pool value"};
  for (int t = 0; t < 3; ++t) {
    zethus_op_desc d = tile_desc(ZETHUS_OP_GATHER_TILES, tokens, count, slots);
    d.veda_head_first = first;
    d.veda_row_stride = packed_stride;
    d.veda_out_stride = tiled_stride;
    if (Status s = stage(kGather[t], queued([&] { return issue(*ctx, d, {{&*perm, 0}, {packed[t], 0}, {tiled[t], 0}}); })); !s.ok()) return s;
  }

  // TRIP_POOL: the mean (and the maximum and minimum, which nothing here reads) of every tile of the three, float32 [heads, tiles, 384].
  for (int t = 0; t < 3; ++t) {
    zethus_op_desc d = tile_desc(ZETHUS_OP_TRIP_POOL, 0, count, slots);
    d.veda_video_tiles = tiles;
    d.veda_out_stride = tiled_stride;
    if (Status s = stage(kPool[t], queued([&] { return issue(*ctx, d, {{tiled[t], 0}, {&*valid, 0}, {features[t], 0}}); })); !s.ok()) return s;
  }

  // The tile scores: the means of the queries against the means of the keys, scaled, one product per head. The mean is the first 128 of the
  // 384 features of a row, so both operands are read at that row stride.
  {
    Product p;
    p.m = tiles;
    p.n = tiles;
    p.k = kVsaHeadDim;
    p.batch = count;
    p.transpose_b = true;
    p.lda = p.ldb = kFeatures;
    p.ldc = tiles;
    p.stride_a = p.stride_b = tiles * kFeatures;
    p.stride_c = tiles * tiles;
    p.alpha = std::pow(static_cast<double>(kVsaHeadDim), -0.5);
    if (Status s = stage("tile scores", queued([&] { return product(*ctx, p, *features[0], *features[1], *scratch.scores); })); !s.ok()) return s;
  }

  // The selection on the device (ABI 1.13), queued behind the scores and ahead of the softmax below, which overwrites them in place: the kept
  // tiles of every video query tile are written over the index table, which already holds the rest. Nothing comes to the host, so the layer does
  // not wait for the device, and no cancel is asked here (the block asks where it has the device catch up). A job finds out whether its backend
  // takes the operation by queueing it: a refusal comes back before anything of it is queued, and leaves the job on the host's selection.
  const std::size_t score_count = static_cast<std::size_t>(count) * static_cast<std::size_t>(tiles) * static_cast<std::size_t>(tiles);
  bool selected_on_device = false;
  if (device_selection_wanted(call.layer)) {
    zethus_op_desc d = host::make_op_desc();
    d.kind = ZETHUS_OP_VSA_SELECT;
    d.dtype = ZETHUS_DTYPE_F32;
    d.aux_dtype = ZETHUS_DTYPE_I32;
    d.heads = count;
    d.cols = tiles;
    d.veda_video_tiles = l.n_video_tiles();
    const Status issued = queued([&] { return issue(*ctx, d, {{&*scratch.scores, 0}, {&*regions, 0}, {&*scratch.index, 0}}); });
    if (issued.ok()) {
      device_support = Support::Yes;
      selected_on_device = true;
      ++stats.device_selected_chunks;
      host::trace_mark("vsa_select_issued", call.layer, first);
    } else if (device_support == Support::Unknown && select_mode != VsaOptions::DeviceSelect::On) {
      --stats.ops;  // refused: nothing was queued
      device_support = Support::No;
      stats.select_refused = issued.error().message;
    } else {
      return stage("device selection", issued);
    }
  }

  if (!selected_on_device) {
    // The scores come to the host: the one place the layer waits for the device.
    {
      const auto started = std::chrono::steady_clock::now();
      const Status downloaded = ctx->download(*scratch.scores, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(scores_host.data()), score_count * kF32Bytes));
      stats.wait_ms += milliseconds_since(started);
      if (Status s = stage("scores download", downloaded); !s.ok()) return s;
    }
    host::trace_mark("vsa_scores", call.layer, first);
    // The device has just caught up with everything queued before the scores (the block's projections and this chunk's pooling): the one
    // point of the layer where a cancel costs no queue to wait for, and the host's selection and the attention after it are still to come.
    if (ask_cancel(call.cancel, "with the scores on the host")) {
      return make_error(Errc::Cancelled, strf("VSA layer %u heads %u..%u: cancelled with the scores on the host", call.layer, first, first + count - 1));
    }
  }

  // The coarse branch, queued now (on the host's selection, so that it runs on the device while the host selects): softmax over every tile of
  // each score row (in place; the selection has read them, or the host has its copy) and the product with the pooled values, [heads, tiles, 128]
  // float32.
  {
    zethus_op_desc d = host::make_op_desc();
    d.kind = ZETHUS_OP_SOFTMAX_ROWS;
    d.dtype = ZETHUS_DTYPE_F32;
    d.rows = static_cast<std::int64_t>(count) * tiles;
    d.cols = tiles;
    if (Status s = stage("softmax", queued([&] { return issue(*ctx, d, {{&*scratch.scores, 0}, {&*scratch.scores, 0}}); })); !s.ok()) return s;
    Product p;
    p.m = tiles;
    p.n = kVsaHeadDim;
    p.k = tiles;
    p.batch = count;
    p.lda = tiles;
    p.ldb = kFeatures;
    p.ldc = kVsaHeadDim;
    p.stride_a = tiles * tiles;
    p.stride_b = tiles * kFeatures;
    p.stride_c = tiles * kVsaHeadDim;
    if (Status s = stage("coarse branch", queued([&] { return product(*ctx, p, *scratch.scores, *features[2], *scratch.coarse); })); !s.ok()) return s;
  }

  if (!selected_on_device) {
    // The selection, on the host: the key tiles every query tile attends, and the two tables that carry it up.
    {
      const auto started = std::chrono::steady_clock::now();
      const Status selected = select_vsa_tiles(l, std::span<const float>(scores_host.data(), score_count), count, tables, options.selection_threads);
      stats.select_ms += milliseconds_since(started);
      if (Status s = stage("selection", selected); !s.ok()) return s;
    }
    host::trace_mark("vsa_selected", call.layer, first);
    if (tapping(call.layer)) {
      if (Status s = stage("selection tap", tap_selection(call, first, count, score_count)); !s.ok()) return s;
    }
    {
      const auto started = std::chrono::steady_clock::now();
      Status uploaded = ctx->upload(*scratch.index, 0, bytes_of(tables.index.data(), score_count));
      if (uploaded.ok()) uploaded = ctx->upload(*scratch.count, 0, bytes_of(tables.count.data(), static_cast<std::size_t>(count) * static_cast<std::size_t>(tiles)));
      stats.upload_ms += milliseconds_since(started);
      if (Status s = stage("tables upload", uploaded); !s.ok()) return s;
    }
    host::trace_mark("vsa_tables", call.layer, first);
    ++stats.host_selected_chunks;
  }
  const std::uint64_t prefix = l.n_prefix_tiles, video = l.n_video_tiles();
  stats.kept_tiles += static_cast<std::uint64_t>(count) * (prefix * static_cast<std::uint64_t>(tiles) + video * (prefix + l.keep_total()));
  stats.dense_tiles += static_cast<std::uint64_t>(count) * static_cast<std::uint64_t>(tiles) * static_cast<std::uint64_t>(tiles);
  ++stats.chunks;

  // VEDA_SPARSE_ATTN over the listed tiles of every head of the chunk.
  {
    zethus_op_desc d = host::make_op_desc();
    d.kind = ZETHUS_OP_VEDA_SPARSE_ATTN;
    d.dtype = ZETHUS_DTYPE_BF16;
    d.aux_dtype = ZETHUS_DTYPE_I32;
    d.rows = slots;
    d.heads = count;
    d.head_dim = kVsaHeadDim;
    // exp2 instead of exp: the scale carries log2(e); the ABI rounds the double to float32 once, as FLASH_ATTN's does.
    d.scalar = std::numbers::log2e / std::sqrt(static_cast<double>(kVsaHeadDim));
    d.attn_row_stride = tiled_stride;
    if (Status s = stage("sparse attention", queued([&] {
                           return issue(*ctx, d, {{&*scratch.q, 0}, {&*scratch.k, 0}, {&*scratch.v, 0}, {&*scratch.out, 0}, {&*scratch.vt, 0},
                                                  {&*scratch.index, 0}, {&*scratch.count, 0}, {&*valid, 0}});
                         }));
        !s.ok()) {
      return s;
    }
  }

  // SCATTER_GATED: the fine rows back to the packed order with each tile's coarse row times the row's gate added, one rounding, into the
  // block's output buffer (whose spare row takes the padding slots).
  {
    zethus_op_desc d = tile_desc(ZETHUS_OP_SCATTER_GATED, tokens, count, slots);
    d.veda_head_first = first;
    d.veda_row_stride = packed_stride;
    d.veda_out_stride = tiled_stride;
    if (Status s = stage("gated scatter", queued([&] { return issue(*ctx, d, {{&*perm, 0}, {&*scratch.out, 0}, {&*scratch.coarse, 0}, {call.gate, 0}, {call.out, 0}}); }));
        !s.ok()) {
      return s;
    }
  }
  host::trace_mark("vsa_end", call.layer, first);
  return {};
}

// ------------------------------------------------------------------------------------------------------------- the public class

H3VsaAttention::H3VsaAttention(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
H3VsaAttention::~H3VsaAttention() {
  if (impl_) impl_->release();
}

Result<std::unique_ptr<H3VsaAttention>> H3VsaAttention::create(host::Context& context, VsaOptions options) {
  if (options.tile != kVsaTile) {
    return make_error(Errc::Unsupported, strf("VSA: tiles of %u rows were asked for; the device kernels run tiles of %u", options.tile, kVsaTile));
  }
  if (!std::isfinite(options.sparsity) || options.sparsity < 0.0 || options.sparsity > 1.0) {
    return make_error(Errc::InvalidArgument, strf("VSA: the sparsity %g is not in [0, 1]", options.sparsity));
  }
  if (!std::isfinite(options.ref_keep_rate) || options.ref_keep_rate <= 0.0 || options.ref_keep_rate > 1.0) {
    return make_error(Errc::InvalidArgument, strf("VSA: the reference keep rate %g is not in (0, 1]", options.ref_keep_rate));
  }
  if (options.tiled_bytes == 0) return make_error(Errc::InvalidArgument, "VSA: the tiled byte bound is zero");
  return std::unique_ptr<H3VsaAttention>(new H3VsaAttention(std::make_unique<Impl>(context, options)));
}

Status H3VsaAttention::begin_job(const PackedLayout& layout, const VedaLayout& veda) { return impl_->begin_job(layout, veda); }

Status H3VsaAttention::begin_step(std::uint32_t step, std::uint32_t /*steps*/, double /*tau*/) {
  impl_->step = step;
  return {};
}

void H3VsaAttention::end_job() noexcept { impl_->release(); }

SparseAdvice H3VsaAttention::advise(const PackedLayout& layout, const VedaLayout& veda) const {
  SparseAdvice advice;
  Result<vsa::TileLayout> planned = plan_layout(impl_->options, layout, veda);
  if (!planned) {
    advice.serves = false;
    advice.reason = planned.error().message;
    return advice;
  }
  advice.budget_tiles = static_cast<double>(planned->keep_total());
  if (!impl_->options.auto_serves) {
    advice.serves = false;
    advice.reason = strf("'auto' runs dense flash until a visual-quality gate approves the sparse attention at product length (VSA keeps %u of its %u "
                         "video tiles for every video query tile on this clip); a job that asks for 'vsa' by name runs it",
                         planned->keep_total(), planned->n_video_tiles());
  }
  return advice;
}

const VsaStats& H3VsaAttention::stats() const noexcept { return impl_->stats; }

std::string H3VsaAttention::report() const {
  const VsaStats& s = impl_->stats;
  json::Writer w(false);
  w.begin_object();
  w.key("tile").value(s.tile);
  w.key("tiles").value(s.tiles);
  w.key("prefix_tiles").value(s.prefix_tiles);
  w.key("video_tiles").value(s.video_tiles);
  w.key("regions").begin_array();
  for (const vsa::Region& r : s.regions) {
    w.begin_object();
    w.key("first_tile").value(r.start);
    w.key("tiles").value(r.stop - r.start);
    w.key("keep").value(r.keep);
    w.end_object();
  }
  w.end_array();
  w.key("keep_per_query_tile").value(s.keep_per_query_tile);
  w.key("heads").value(s.heads);
  w.key("chunk_heads").value(s.chunk_heads);
  w.key("layers").value(s.layers);
  w.key("chunks").value(s.chunks);
  w.key("kept_tiles").value(s.kept_tiles);
  w.key("dense_tiles").value(s.dense_tiles);
  w.key("density").raw(strf("%.6f", s.density()));
  w.key("selected_chunks").begin_object();
  w.key("device").value(s.device_selected_chunks);
  w.key("host").value(s.host_selected_chunks);
  w.end_object();
  if (!s.select_refused.empty()) w.key("device_select_refused").value(s.select_refused);
  w.key("host_ms").begin_object();
  w.key("scores_wait").raw(strf("%.1f", s.wait_ms));
  w.key("selection").raw(strf("%.1f", s.select_ms));
  w.key("tables_upload").raw(strf("%.1f", s.upload_ms));
  w.key("queueing").raw(strf("%.1f", s.issue_ms));
  w.end_object();
  w.key("queued_ops").value(s.ops);
  w.end_object();
  return w.str();
}

Status H3VsaAttention::attend(const AttentionCall& call) {
  Impl& m = *impl_;
  if (!m.active) return make_error(Errc::Internal, "VSA: attend was called outside a job");
  if (call.context != m.ctx) return make_error(Errc::Internal, "VSA: the block runs on another context than the module was made on");
  if (call.activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("VSA: the sparse attention runs on bfloat16 activations, not %s", dtype_name(call.activation)));
  }
  if (call.head_dim != kVsaHeadDim || call.heads == 0) {
    return make_error(Errc::Unsupported, strf("VSA: the layer has %u heads of %u channels; the VSA attention runs heads of %u", call.heads, call.head_dim, kVsaHeadDim));
  }
  if (call.tokens != m.tokens) {
    return make_error(Errc::InvalidArgument, strf("VSA: the layer has %u tokens, the job's packed sequence %u", call.tokens, m.tokens));
  }
  if (call.q == nullptr || call.k == nullptr || call.v == nullptr || call.out == nullptr) {
    return make_error(Errc::InvalidArgument, "VSA: the attention call has no query, key, value or output buffer");
  }
  if (call.gate == nullptr) {
    return make_error(Errc::InvalidArgument, "VSA: the attention call has no gate (the block's attn.gate_proj product): the coarse branch is scaled by it");
  }
  const std::uint64_t row_bytes = static_cast<std::uint64_t>(call.heads) * kVsaHeadDim * kBf16Bytes;
  for (const host::Buffer* b : {call.q, call.k, call.v, call.gate}) {
    if (b->size_bytes() < static_cast<std::uint64_t>(call.tokens) * row_bytes) {
      return make_error(Errc::InvalidArgument, "VSA: a query, key, value or gate buffer is smaller than the packed sequence");
    }
  }
  if (call.out->size_bytes() < (static_cast<std::uint64_t>(call.tokens) + 1) * row_bytes) {
    return make_error(Errc::InvalidArgument, "VSA: the output buffer has no spare row after the packed sequence (the scatter needs one)");
  }

  if (Status s = m.ensure_scratch(call.heads); !s.ok()) return s;
  ++m.stats.layers;
  for (std::uint32_t first = 0; first < call.heads; first += m.max_chunk) {
    if (Status s = m.run_chunk(call, first, std::min(m.max_chunk, call.heads - first)); !s.ok()) return s;
  }
  return {};
}

// ------------------------------------------------------------------------------------------------------------------- the factory

SparseAttentionFactory make_vsa_factory(VsaOptions options) {
  return [options](host::Context& context) -> Result<std::unique_ptr<SparseAttention>> {
    Result<std::unique_ptr<H3VsaAttention>> made = H3VsaAttention::create(context, options);
    if (!made) return std::move(made).take_error();
    return std::unique_ptr<SparseAttention>(std::move(made).value());
  };
}

}  // namespace zethus::h3
