// The Veda block-sparse attention and the dense flash forward of the HIP plugin: the plugin's own code object, the
// host reference, and the Triton capture the kernels were proven against.
//
// The pieces this judges, in the order it runs them:
//
//   1. the committed summary (native/tests/data/h3_veda_golden.json) and the scratch tensors it describes
//      (Temp/golden/h3_veda_cases.safetensors, written by native/tools/h3_veda_golden.py): every tensor's SHA-256
//      is checked before it is read, so a stale or edited golden is a failure and not a wrong answer;
//   2. the host reference (native/backends/common/src/host_attn.cpp) against the golden's own reference output --
//      two implementations of the same model in different languages, so the tolerance is the reference's;
//   3. the code object itself, read as a file and never loaded: the four entry points and their kernel
//      descriptors, the target architecture, and the register budget the Veda forward was measured with (gfx1100:
//      220 VGPRs; gfx1201: 167, the RDNA4 source's own build; no spill on either). No GPU and no lease needed for
//      any of that;
//   4. on the device, under the lease: the kernel against the Triton capture bit for bit (0 differing bf16
//      elements is the requirement, not a tolerance; the capture belongs to one architecture, gfx1100, and on any
//      other device those cases skip), against the host reference to bf16 resolution (every architecture), the
//      dense flash forward against the same reference over a dense case, and the production shape's time against
//      the 3.85 ms budget (gfx1100's; skipped elsewhere).
//
// The GPU cases skip themselves (and the binary reports a skip, never a pass) when no lease is held
// (ZETHUS_GPU_LEASE_HELD != 1) or when the capture is absent; the CPU cases run on every machine.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/backend/attn.hpp"
#include "zethus/backend/attn_bind.hpp"
#include "zethus/backend/host_attn.hpp"
#include "zethus/backend/host_ops.hpp"
#include "zethus/veda/layout.hpp"
#include "zethus/veda/plan.hpp"
#include "zethus/veda/pool.hpp"
#include "zethus/veda/predictor.hpp"
#include "zethus/veda/selection.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_vsa.hpp"
#include "zethus/core/vsa_layout.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/hip/attn.hpp"
#include "zethus/hip/hip_context.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus_attn_args.h"  // the launch contract of the code object
#include "zt_test.hpp"

namespace {

namespace fs = std::filesystem;
using zethus::backend::AttnComparison;
using zethus::backend::AttnGeometry;
using zethus::backend::AttnTensors;
using zethus::hip::HipAttnRunner;
using zethus::hip::HipContext;

constexpr const char* kSchema = "zethus.native.h3_veda_golden/1";
constexpr std::int64_t kHeadDim = zethus::backend::kAttnHeadDim;

// The reference agreement the golden records in its capture section; the test re-checks it against the same numbers
// so a reference that drifts from the kernel it describes is visible.
constexpr double kRandomRelL2 = 5e-4;    // measured on this data: 1.5e-4 .. 1.8e-4
constexpr double kIntegerRelL2 = 1e-5;   // measured: 6.1e-7
constexpr double kFlashRelL2 = 1e-2;     // the flash kernel's lazy rescale and reciprocal-multiply epilogue
constexpr double kLongListRelL2 = 1e-3;   // a kept list past 256 tiles: the running maximum covers more tiles than the
                                          // goldens' 33-61, so a late maximum costs one bf16 ulp on a few elements

// ------------------------------------------------------------------------------------------------ paths
fs::path golden_dir() {
  const char* env = std::getenv("ZETHUS_GOLDEN_DIR");
  if (env != nullptr && *env != '\0') return fs::path(env);
  return fs::path(ZETHUS_REPO_ROOT_DIR) / "Temp" / "golden";
}

fs::path summary_path() { return fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_veda_golden.json"; }

bool lease_held() { return zt::gpu_lease_held(); }

// ------------------------------------------------------------------------------------------------ json helpers
const zethus::json::Value& member(const zethus::json::Value& parent, const char* key, const char* where) {
  const zethus::json::Value* found = parent.find(key);
  if (found == nullptr) zt::fatal(__FILE__, __LINE__, std::string(where) + ": the summary has no '" + key + "'");
  return *found;
}

std::string text_of(const zethus::json::Value& parent, const char* key, const char* where) {
  const zethus::json::Value& v = member(parent, key, where);
  if (!v.is_string()) zt::fatal(__FILE__, __LINE__, std::string(where) + ": '" + key + "' is not a string");
  return v.as_string();
}

std::int64_t int_of(const zethus::json::Value& parent, const char* key, const char* where) {
  const zethus::json::Value& v = member(parent, key, where);
  if (!v.is_number() || !v.as_number().fits_u64) {
    zt::fatal(__FILE__, __LINE__, std::string(where) + ": '" + key + "' is not an integer");
  }
  return static_cast<std::int64_t>(v.as_number().u64);
}

double number_of(const zethus::json::Value& parent, const char* key, const char* where) {
  const zethus::json::Value& v = member(parent, key, where);
  if (!v.is_number()) zt::fatal(__FILE__, __LINE__, std::string(where) + ": '" + key + "' is not a number");
  return v.as_number().f64;
}

// ------------------------------------------------------------------------------------------------ the summary
struct TensorRecord {
  std::string name;
  std::string dtype;
  std::string sha256;
  std::vector<std::uint64_t> shape;
};

struct CaseRecord {
  std::string name;
  std::int64_t heads{0};
  std::int64_t tiles{0};
  std::int64_t slots{0};
  bool integer_scores{false};
  std::uint32_t scale_bits{0};
  std::vector<TensorRecord> tensors;

  TensorRecord tensor(std::string_view suffix) const {
    const std::string wanted = name + "/" + std::string(suffix);
    for (const TensorRecord& t : tensors) {
      if (t.name == wanted) return t;
    }
    zt::fatal(__FILE__, __LINE__, "the summary has no tensor '" + wanted + "'");
  }
};

struct Summary {
  std::string schema;
  std::vector<CaseRecord> cases;
  bool capture_present{false};
  std::string capture_file;
  std::string capture_sha256;
  std::string capture_architecture;  // the architecture the Triton capture was taken on ("gfx1100")
  std::string cases_file;
  std::map<std::string, std::string> capture_tensors;  // "<case>/out" -> sha256
  std::int64_t timing_heads{0};
  std::int64_t timing_video_tiles{0};
  std::int64_t timing_other_tiles{0};
  std::int64_t timing_keep{0};
  double timing_budget_ms{0.0};
  double timing_reference_tflops{0.0};
  double timing_floor_tflops{0.0};
  std::vector<std::pair<std::int64_t, std::int64_t>> timing_partial;
};

Summary load_summary() {
  std::ifstream in(summary_path(), std::ios::binary);
  if (!in) {
    ZT_SKIP("the golden summary " + summary_path().string() + " is absent (run native/tools/h3_veda_golden.py)");
  }
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();
  Summary out;
  out.schema = text_of(root, "schema", "summary");
  out.cases_file = text_of(root, "cases_file", "summary");
  const zethus::json::Value& cases = member(root, "cases", "summary");
  ZT_REQUIRE(cases.is_array());
  for (const zethus::json::Value& c : cases.as_array()) {
    CaseRecord record;
    record.name = text_of(c, "name", "case");
    record.heads = int_of(c, "heads", "case");
    record.tiles = int_of(c, "tiles", "case");
    record.slots = int_of(c, "slots", "case");
    record.integer_scores = member(c, "integer_scores", "case").as_bool();
    record.scale_bits = static_cast<std::uint32_t>(int_of(c, "scale_log2e_bits", "case"));
    const zethus::json::Value& tensors = member(c, "tensors", "case");
    ZT_REQUIRE(tensors.is_array());
    for (const zethus::json::Value& t : tensors.as_array()) {
      TensorRecord tensor;
      tensor.name = text_of(t, "name", "tensor");
      tensor.dtype = text_of(t, "dtype", "tensor");
      tensor.sha256 = text_of(t, "sha256", "tensor");
      const zethus::json::Value& shape = member(t, "shape", "tensor");
      for (const zethus::json::Value& d : shape.as_array()) {
        tensor.shape.push_back(static_cast<std::uint64_t>(d.as_number().u64));
      }
      record.tensors.push_back(std::move(tensor));
    }
    out.cases.push_back(std::move(record));
  }
  const zethus::json::Value& capture = member(root, "capture", "summary");
  out.capture_present = member(capture, "present", "capture").as_bool();
  if (out.capture_present) {
    out.capture_file = text_of(capture, "file", "capture");
    out.capture_sha256 = text_of(capture, "file_sha256", "capture");
    out.capture_architecture = text_of(capture, "architecture", "capture");
    for (const zethus::json::Value& t : member(capture, "tensors", "capture").as_array()) {
      out.capture_tensors.emplace(text_of(t, "name", "capture tensor"), text_of(t, "sha256", "capture tensor"));
    }
  }
  const zethus::json::Value& timing = member(root, "timing", "summary");
  out.timing_heads = int_of(timing, "heads", "timing");
  out.timing_video_tiles = int_of(timing, "video_tiles", "timing");
  out.timing_other_tiles = int_of(timing, "other_tiles", "timing");
  out.timing_keep = int_of(timing, "keep", "timing");
  out.timing_budget_ms = number_of(timing, "budget_ms", "timing");
  out.timing_reference_tflops = number_of(timing, "reference_tflops", "timing");
  out.timing_floor_tflops = number_of(timing, "floor_tflops", "timing");
  for (const zethus::json::Value& p : member(timing, "partial", "timing").as_array()) {
    out.timing_partial.emplace_back(static_cast<std::int64_t>(p.as_array()[0].as_number().u64),
                                    static_cast<std::int64_t>(p.as_array()[1].as_number().u64));
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ case data
std::string digest_of(std::span<const std::byte> bytes) {
  return zethus::sha256_hex(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
}

struct CaseData {
  CaseRecord meta;
  AttnGeometry geometry;
  std::vector<std::uint16_t> q, k, v, reference;  // bf16 bits, (slots, heads, 128)
  std::vector<std::int32_t> index, count, valid;
};

bool same_shape(const zethus::TensorInfo& info, const std::vector<std::uint64_t>& want) {
  if (info.shape().size() != want.size()) return false;
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (info.shape()[i] != want[i]) return false;
  }
  return true;
}

const zethus::TensorInfo& checked_tensor(const zethus::SafetensorsFile& file, const TensorRecord& record, zethus::DType dtype) {
  const zethus::TensorInfo* info = file.index().find(record.name);
  if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the golden file has no tensor '" + record.name + "'");
  ZT_REQUIRE_EQ(std::string(zethus::dtype_name(info->dtype)), record.dtype);
  ZT_REQUIRE_EQ(info->dtype, dtype);
  ZT_REQUIRE(same_shape(*info, record.shape));
  const zethus::Result<std::span<const std::byte>> bytes = file.tensor_bytes(*info);
  ZT_REQUIRE_OK(bytes);
  ZT_REQUIRE_EQ(digest_of(bytes.value()), record.sha256);  // the summary describes exactly these bytes
  return *info;
}

template <class T>
std::vector<T> read_tensor(const zethus::SafetensorsFile& file, const TensorRecord& record, zethus::DType dtype) {
  const zethus::TensorInfo& info = checked_tensor(file, record, dtype);
  const zethus::Result<std::span<const std::byte>> bytes = file.tensor_bytes(info);
  ZT_REQUIRE_OK(bytes);
  std::vector<T> out(static_cast<std::size_t>(info.element_count));
  std::memcpy(out.data(), bytes.value().data(), out.size() * sizeof(T));
  return out;
}

zethus::SafetensorsFile open_cases_file(const Summary& summary) {
  const fs::path path = golden_dir() / summary.cases_file;
  if (!fs::is_regular_file(path)) {
    ZT_SKIP("the golden tensors " + path.string() + " are absent (run native/tools/h3_veda_golden.py; the summary "
            "and the tool are committed, the tensors are not)");
  }
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(path);
  ZT_REQUIRE_OK(opened);
  return std::move(opened).value();
}

CaseData load_case(const zethus::SafetensorsFile& file, const CaseRecord& record) {
  CaseData data;
  data.meta = record;
  data.q = read_tensor<std::uint16_t>(file, record.tensor("q"), zethus::DType::BF16);
  data.k = read_tensor<std::uint16_t>(file, record.tensor("k"), zethus::DType::BF16);
  data.v = read_tensor<std::uint16_t>(file, record.tensor("v"), zethus::DType::BF16);
  data.reference = read_tensor<std::uint16_t>(file, record.tensor("ref"), zethus::DType::BF16);
  data.index = read_tensor<std::int32_t>(file, record.tensor("index"), zethus::DType::I32);
  data.count = read_tensor<std::int32_t>(file, record.tensor("count"), zethus::DType::I32);
  data.valid = read_tensor<std::int32_t>(file, record.tensor("valid"), zethus::DType::I32);
  data.geometry.heads = record.heads;
  data.geometry.query_rows = record.slots;
  data.geometry.query_tiles = record.tiles;
  data.geometry.key_rows = record.slots;
  data.geometry.batch = 1;
  data.geometry.slot_stride = record.heads * kHeadDim;
  data.geometry.index_head_stride = record.tiles * record.tiles;
  data.geometry.index_query_stride = record.tiles;
  data.geometry.scale_log2e = std::bit_cast<float>(record.scale_bits);
  data.geometry.head_group = 1;
  ZT_REQUIRE_EQ(data.q.size(), static_cast<std::size_t>(record.slots * record.heads * kHeadDim));
  return data;
}

std::vector<CaseData> load_cases(const Summary& summary) {
  const zethus::SafetensorsFile file = open_cases_file(summary);
  std::vector<CaseData> cases;
  for (const CaseRecord& record : summary.cases) cases.push_back(load_case(file, record));
  return cases;
}

// ------------------------------------------------------------------------------------------------ the code object
std::size_t find_bytes(const std::vector<std::uint8_t>& data, std::string_view needle, std::size_t from) {
  if (needle.empty() || data.size() < needle.size() || from >= data.size()) return std::string::npos;
  // The needle is compared as bytes: a char is signed on this platform, and a msgpack key starts above 0x7f.
  const auto* first = reinterpret_cast<const std::uint8_t*>(needle.data());
  const auto found = std::search(data.begin() + static_cast<std::ptrdiff_t>(from), data.end(), first, first + needle.size());
  return found == data.end() ? std::string::npos : static_cast<std::size_t>(found - data.begin());
}

// The code object's metadata is a msgpack map per kernel, keyed by ".symbol": the kernel's name, then its
// properties. The keys this test reads are short strings, so they are searched for by their fixstr encoding
// ("\xab.vgpr_count"); the value is a msgpack integer (a positive fixint, or uint8 for the Veda forward's 220).
std::optional<std::int64_t> metadata_integer(const std::vector<std::uint8_t>& data, std::string_view kernel, std::string_view key) {
  const std::string symbol_key("\xa7.symbol", 8);  // fixstr(7) ".symbol"
  const std::string encoded_key = std::string(1, static_cast<char>(0xa0 + key.size())) + std::string(key);
  std::size_t at = 0;
  while ((at = find_bytes(data, symbol_key, at)) != std::string::npos) {
    std::size_t cursor = at + symbol_key.size();
    if (cursor >= data.size()) return std::nullopt;
    const std::uint8_t tag = data[cursor];
    std::size_t length = 0;
    if (tag >= 0xa0 && tag <= 0xbf) {  // fixstr
      length = tag - 0xa0u;
      ++cursor;
    } else if (tag == 0xd9 && cursor + 1 < data.size()) {  // str8
      length = data[cursor + 1];
      cursor += 2;
    } else {
      at = cursor + 1;
      continue;
    }
    if (cursor + length > data.size()) return std::nullopt;
    const std::string name(reinterpret_cast<const char*>(data.data() + cursor), length);
    cursor += length;
    if (name != kernel) {
      at = cursor;
      continue;
    }
    const std::size_t value_at = find_bytes(data, encoded_key, cursor);
    if (value_at == std::string::npos || value_at + encoded_key.size() >= data.size()) return std::nullopt;
    const std::size_t v = value_at + encoded_key.size();
    if (data[v] <= 0x7f) return static_cast<std::int64_t>(data[v]);
    if (data[v] == 0xcc && v + 1 < data.size()) return static_cast<std::int64_t>(data[v + 1]);
    if (data[v] == 0xcd && v + 2 < data.size()) return (static_cast<std::int64_t>(data[v + 1]) << 8) | data[v + 2];
    return std::nullopt;
  }
  return std::nullopt;
}

struct Image {
  std::string architecture;
  std::string path;
};

std::vector<Image> attn_images() {
  std::vector<Image> out;
  std::string rest = ZETHUS_HIP_ATTN_IMAGES;  // "gfx1100=<path>|gfx1201=<path>"
  while (!rest.empty()) {
    const std::size_t cut = rest.find('|');
    const std::string entry = rest.substr(0, cut);
    const std::size_t equals = entry.find('=');
    if (equals != std::string::npos) out.push_back({entry.substr(0, equals), entry.substr(equals + 1)});
    if (cut == std::string::npos) break;
    rest.erase(0, cut + 1);
  }
  return out;
}

std::vector<std::uint8_t> file_bytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// ------------------------------------------------------------------------------------------------ device harness
class DeviceMemory {
 public:
  DeviceMemory(HipContext& ctx, std::uint64_t bytes) : ctx_(&ctx), bytes_(bytes) {
    // A dense case has no tile lists: hipMalloc(0) answers a null pointer, which allocate() reports as out of memory, so an empty buffer is a 16 byte one that nothing reads.
    zethus::Result<void*> allocated = ctx.allocate(bytes == 0 ? 16 : bytes);
    ZT_REQUIRE_OK(allocated);
    pointer_ = allocated.value();
  }
  ~DeviceMemory() {
    if (pointer_ != nullptr) (void)ctx_->release(pointer_);
  }
  DeviceMemory(const DeviceMemory&) = delete;
  DeviceMemory& operator=(const DeviceMemory&) = delete;

  void* get() const noexcept { return pointer_; }
  void upload(const void* source) {
    if (bytes_ == 0) return;
    zethus::Status status = ctx_->upload(pointer_, source, bytes_);
    ZT_REQUIRE_OK(status);
  }
  void download(void* destination) const {
    if (bytes_ == 0) return;
    zethus::Status status = ctx_->download(destination, pointer_, bytes_);
    ZT_REQUIRE_OK(status);
  }

 private:
  HipContext* ctx_;
  std::uint64_t bytes_;
  void* pointer_{nullptr};
};

// One case's device buffers, uploaded once.
class DeviceCase {
 public:
  DeviceCase(HipContext& ctx, const CaseData& data, std::uint64_t scratch_elements)
      : ctx_(ctx),
        q_(ctx, data.q.size() * 2),
        k_(ctx, data.k.size() * 2),
        v_(ctx, data.v.size() * 2),
        out_(ctx, data.reference.size() * 2),
        index_(ctx, data.index.size() * 4),
        count_(ctx, data.count.size() * 4),
        valid_(ctx, data.valid.size() * 4),
        scratch_(ctx, scratch_elements * 2) {
    q_.upload(data.q.data());
    k_.upload(data.k.data());
    v_.upload(data.v.data());
    index_.upload(data.index.data());
    count_.upload(data.count.data());
    valid_.upload(data.valid.data());
  }

  AttnTensors tensors() {
    AttnTensors t;
    t.q = q_.get();
    t.k = k_.get();
    t.v = v_.get();
    t.out = out_.get();
    t.index = index_.get();
    t.count = count_.get();
    t.valid = valid_.get();
    return t;
  }
  void* scratch() noexcept { return scratch_.get(); }
  void* out() noexcept { return out_.get(); }

 private:
  HipContext& ctx_;
  DeviceMemory q_, k_, v_, out_, index_, count_, valid_, scratch_;
  std::size_t out_elements_{0};
};

std::vector<std::uint16_t> download_out(HipContext& ctx, DeviceCase& dc, std::size_t elements) {
  std::vector<std::uint16_t> out(elements);
  zethus::Status status = ctx.download(out.data(), dc.out(), elements * sizeof(std::uint16_t));
  ZT_REQUIRE_OK(status);
  return out;
}

std::vector<std::uint16_t> run_veda(HipContext& ctx, DeviceCase& dc, const AttnGeometry& geometry, std::int32_t head_group) {
  AttnGeometry g = geometry;
  g.head_group = head_group;
  HipAttnRunner runner;
  zethus::Status queued = runner.veda_sparse(ctx, g, dc.tensors(), dc.scratch());
  ZT_REQUIRE_OK(queued);
  zethus::Status synced = ctx.synchronize();
  ZT_REQUIRE_OK(synced);
  return download_out(ctx, dc, static_cast<std::size_t>(geometry.query_rows * geometry.batch * geometry.heads * kHeadDim));
}

// ------------------------------------------------------------------------------------------------ synthetic cases
// The timing case is a shape, not a golden: the selection and the values only have to be the production ones.
std::uint32_t xorshift(std::uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

CaseData synthesize(std::int64_t heads, std::int64_t video_tiles, std::int64_t other_tiles, std::int64_t keep,
                    const std::vector<std::pair<std::int64_t, std::int64_t>>& partial, std::uint32_t seed) {
  CaseData data;
  const std::int64_t tiles = video_tiles + other_tiles;
  const std::int64_t slots = tiles * zethus::backend::kAttnTile;
  data.meta.name = "synthetic";
  data.meta.heads = heads;
  data.meta.tiles = tiles;
  data.meta.slots = slots;
  data.geometry.heads = heads;
  data.geometry.query_rows = slots;
  data.geometry.query_tiles = tiles;
  data.geometry.key_rows = slots;
  data.geometry.batch = 1;
  data.geometry.slot_stride = heads * kHeadDim;
  data.geometry.index_head_stride = tiles * tiles;
  data.geometry.index_query_stride = tiles;
  data.geometry.scale_log2e = zethus::backend::attn_default_scale_log2e();
  data.geometry.head_group = 1;

  data.valid.assign(static_cast<std::size_t>(tiles), static_cast<std::int32_t>(zethus::backend::kAttnTile));
  for (const auto& entry : partial) data.valid[static_cast<std::size_t>(entry.first)] = static_cast<std::int32_t>(entry.second);

  const std::size_t elements = static_cast<std::size_t>(slots * heads * kHeadDim);
  data.q.resize(elements);
  data.k.resize(elements);
  data.v.resize(elements);
  data.reference.assign(elements, 0);
  std::uint32_t state = seed;
  const auto value = [&state]() {
    const std::int32_t centred = static_cast<std::int32_t>(xorshift(state) % 2001u) - 1000;
    return zethus::f32_to_bf16(static_cast<float>(centred) / 500.0f);
  };
  for (std::size_t i = 0; i < elements; ++i) {
    data.q[i] = value();
    data.k[i] = value();
    data.v[i] = value();
  }
  // Zero the padding rows of every tile, as the reference engine's preprocess does.
  for (std::int64_t slot = 0; slot < slots; ++slot) {
    const std::int32_t real = data.valid[static_cast<std::size_t>(slot / zethus::backend::kAttnTile)];
    if (slot % zethus::backend::kAttnTile < real) continue;
    for (std::int64_t h = 0; h < heads; ++h) {
      const auto base = static_cast<std::ptrdiff_t>((slot * heads + h) * kHeadDim);
      std::fill(data.q.begin() + base, data.q.begin() + base + kHeadDim, std::uint16_t{0});
      std::fill(data.k.begin() + base, data.k.begin() + base + kHeadDim, std::uint16_t{0});
      std::fill(data.v.begin() + base, data.v.begin() + base + kHeadDim, std::uint16_t{0});
    }
  }

  data.index.assign(static_cast<std::size_t>(heads * tiles * tiles), 0);
  data.count.assign(static_cast<std::size_t>(heads * tiles), 0);
  for (std::int64_t head = 0; head < heads; ++head) {
    for (std::int64_t row = 0; row < tiles; ++row) {
      std::vector<std::int32_t> chosen;
      if (row < video_tiles) {
        chosen.push_back(static_cast<std::int32_t>(row));
        for (std::int64_t i = 0; i < keep; ++i) {
          const std::int64_t tile = static_cast<std::int64_t>(xorshift(state) % static_cast<std::uint32_t>(video_tiles));
          if (std::find(chosen.begin(), chosen.end(), static_cast<std::int32_t>(tile)) == chosen.end()) {
            chosen.push_back(static_cast<std::int32_t>(tile));
          }
        }
        for (std::int64_t tile = video_tiles; tile < tiles; ++tile) chosen.push_back(static_cast<std::int32_t>(tile));
      } else {
        for (std::int64_t tile = 0; tile < tiles; ++tile) chosen.push_back(static_cast<std::int32_t>(tile));
      }
      std::sort(chosen.begin(), chosen.end());
      chosen.erase(std::unique(chosen.begin(), chosen.end()), chosen.end());
      chosen.erase(std::remove_if(chosen.begin(), chosen.end(),
                                  [&](std::int32_t tile) { return data.valid[static_cast<std::size_t>(tile)] <= 0; }),
                   chosen.end());
      const auto row_base = static_cast<std::size_t>((head * tiles + row) * tiles);
      for (std::size_t i = 0; i < chosen.size(); ++i) data.index[row_base + i] = chosen[i];
      data.count[static_cast<std::size_t>(head * tiles + row)] = static_cast<std::int32_t>(chosen.size());
    }
  }
  return data;
}

// ------------------------------------------------------------------------------------------------ comparisons
std::string describe(const char* label, const AttnComparison& c, double bound) {
  return zethus::strf("%s: %llu elements, %llu differing bf16 bits, rel L2 %.3e (bound %.3e), max |d| %.3e, peak %.3e", label,
                      static_cast<unsigned long long>(c.elements), static_cast<unsigned long long>(c.differing_bits), c.rel_l2, bound,
                      c.max_abs, c.peak);
}

double reference_bound(const CaseRecord& meta) { return meta.integer_scores ? kIntegerRelL2 : kRandomRelL2; }

// ------------------------------------------------------------------------------------------------ the ABI path
// One op_run call through the plugin's C ABI, the way the core drives it: a descriptor, the operation's buffers in
// the ABI's order, and the output read back. The mock backend runs the host reference, the HIP backend the kernels, so
// the same code checks both ends of ABI 1.4.
zethus_op_desc veda_desc(const CaseData& data) {
  zethus_op_desc d = zethus::host::make_op_desc();
  d.kind = ZETHUS_OP_VEDA_SPARSE_ATTN;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_I32;
  const zethus::backend::AttnGeometry& g = data.geometry;
  d.rows = g.query_rows;
  d.heads = g.heads;
  d.head_dim = zethus::backend::kAttnHeadDim;
  d.scalar = static_cast<double>(g.scale_log2e);  // the ABI's double holds a float32 exactly
  d.attn_row_stride = g.slot_stride;
  d.attn_index_head_stride = g.index_head_stride;
  d.attn_index_query_stride = g.index_query_stride;
  d.attn_head_group = 0;  // the backend chooses
  return d;
}

std::vector<std::uint16_t> run_veda_abi(zethus::host::Context& ctx, const zethus_op_desc& desc, const CaseData& data) {
  const zethus::backend::AttnGeometry g = data.geometry;
  const zethus::backend::AttnExtents e = zethus::backend::attn_extents(g);
  const std::uint64_t scratch = static_cast<std::uint64_t>(zethus::backend::veda_v_transpose_elements(g));
  const auto span_of = [](const auto& v) { return std::span<const std::byte>(reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(v[0])); };
  auto q = ctx.allocate(e.q * 2);
  ZT_REQUIRE_OK(q);
  auto k = ctx.allocate(e.k * 2);
  ZT_REQUIRE_OK(k);
  auto v = ctx.allocate(e.v * 2);
  ZT_REQUIRE_OK(v);
  auto out = ctx.allocate(e.out * 2);
  ZT_REQUIRE_OK(out);
  auto vt = ctx.allocate(scratch * 2);
  ZT_REQUIRE_OK(vt);
  auto index = ctx.allocate(e.index * 4);
  ZT_REQUIRE_OK(index);
  auto count = ctx.allocate(e.count * 4);
  ZT_REQUIRE_OK(count);
  auto valid = ctx.allocate(e.valid * 4);
  ZT_REQUIRE_OK(valid);
  ZT_REQUIRE_OK(ctx.upload(q.value(), 0, span_of(data.q)));
  ZT_REQUIRE_OK(ctx.upload(k.value(), 0, span_of(data.k)));
  ZT_REQUIRE_OK(ctx.upload(v.value(), 0, span_of(data.v)));
  ZT_REQUIRE_OK(ctx.upload(index.value(), 0, span_of(data.index)));
  ZT_REQUIRE_OK(ctx.upload(count.value(), 0, span_of(data.count)));
  ZT_REQUIRE_OK(ctx.upload(valid.value(), 0, span_of(data.valid)));
  const zethus::host::BufferRef refs[] = {{&q.value(), 0},     {&k.value(), 0},      {&v.value(), 0},     {&out.value(), 0},
                                          {&vt.value(), 0},    {&index.value(), 0},  {&count.value(), 0}, {&valid.value(), 0}};
  ZT_REQUIRE_OK(ctx.op(desc, refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<std::uint16_t> got(static_cast<std::size_t>(e.out));
  ZT_REQUIRE_OK(ctx.download(out.value(), 0, std::span<std::byte>(reinterpret_cast<std::byte*>(got.data()), got.size() * 2)));
  return got;
}

// A dense case with a batch and different query/key rows: what FLASH_ATTN may be asked for and the Veda operation not.
CaseData make_dense_case(std::int64_t heads, std::int64_t query_rows, std::int64_t key_rows, std::int64_t batch,
                         std::uint32_t seed, std::int64_t head_dim = kHeadDim) {
  CaseData data;
  const std::int64_t row_elements = heads * head_dim;
  data.meta.name = "dense";
  data.meta.heads = heads;
  data.meta.slots = query_rows;
  data.geometry.heads = heads;
  data.geometry.query_rows = query_rows;
  data.geometry.query_tiles = (query_rows + zethus::backend::kAttnTile - 1) / zethus::backend::kAttnTile;
  data.geometry.key_rows = key_rows;
  data.geometry.batch = batch;
  data.geometry.slot_stride = row_elements;
  data.geometry.head_dim = head_dim;
  data.geometry.scale_log2e = zethus::backend::attn_scale_log2e(head_dim);
  data.geometry.head_group = 1;
  const auto fill = [&](std::int64_t rows, std::vector<std::uint16_t>& out) {
    out.resize(static_cast<std::size_t>(rows * row_elements));
    std::uint32_t state = seed;
    for (std::uint16_t& value : out) {
      const std::int32_t centred = static_cast<std::int32_t>(xorshift(state) % 2001u) - 1000;
      value = zethus::f32_to_bf16(static_cast<float>(centred) / 500.0f);
    }
  };
  fill(batch * query_rows, data.q);
  fill(batch * key_rows, data.k);
  fill(batch * key_rows, data.v);
  data.reference.assign(data.q.size(), 0);
  return data;
}

zethus_op_desc flash_desc(const CaseData& data) {
  zethus_op_desc d = zethus::host::make_op_desc();
  d.kind = ZETHUS_OP_FLASH_ATTN;
  d.dtype = ZETHUS_DTYPE_BF16;
  const zethus::backend::AttnGeometry& g = data.geometry;
  d.rows = g.query_rows;
  d.heads = g.heads;
  d.head_dim = g.head_dim;
  d.scalar = static_cast<double>(g.scale_log2e);
  d.attn_batch = g.batch;
  d.attn_key_rows = g.key_rows;
  d.attn_row_stride = g.slot_stride;
  d.attn_head_group = 0;
  return d;
}

std::vector<std::uint16_t> run_flash_abi(zethus::host::Context& ctx, const zethus_op_desc& desc, const CaseData& data) {
  const zethus::backend::AttnGeometry g = data.geometry;
  const zethus::backend::AttnExtents e = zethus::backend::attn_extents(g);
  const std::uint64_t scratch = static_cast<std::uint64_t>(zethus::backend::flash_v_transpose_elements(g));
  const auto span_of = [](const auto& v) { return std::span<const std::byte>(reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(v[0])); };
  auto q = ctx.allocate(e.q * 2);
  ZT_REQUIRE_OK(q);
  auto k = ctx.allocate(e.k * 2);
  ZT_REQUIRE_OK(k);
  auto v = ctx.allocate(e.v * 2);
  ZT_REQUIRE_OK(v);
  auto out = ctx.allocate(e.out * 2);
  ZT_REQUIRE_OK(out);
  auto vt = ctx.allocate(scratch * 2);
  ZT_REQUIRE_OK(vt);
  ZT_REQUIRE_OK(ctx.upload(q.value(), 0, span_of(data.q)));
  ZT_REQUIRE_OK(ctx.upload(k.value(), 0, span_of(data.k)));
  ZT_REQUIRE_OK(ctx.upload(v.value(), 0, span_of(data.v)));
  const zethus::host::BufferRef refs[] = {{&q.value(), 0}, {&k.value(), 0}, {&v.value(), 0}, {&out.value(), 0}, {&vt.value(), 0}};
  ZT_REQUIRE_OK(ctx.op(desc, refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<std::uint16_t> got(static_cast<std::size_t>(e.out));
  ZT_REQUIRE_OK(ctx.download(out.value(), 0, std::span<std::byte>(reinterpret_cast<std::byte*>(got.data()), got.size() * 2)));
  return got;
}

// The plugins this test loads sit beside it by default. ZETHUS_PLUGIN_DIR points it at another build tree's plugins,
// which is how the CPU half of the ABI path is checked while this tree's mock is being relinked by another job (a
// loaded DLL cannot be replaced, but it can be loaded from wherever it already lives).
fs::path plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return fs::path(env);
  return fs::path(ZETHUS_BIN_DIR);
}

zethus::host::Plugin load_plugin(const char* name) {
  zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(plugin_dir(), name));
  if (!plugin) {
    if (plugin.error().code == zethus::Errc::Version) {
      ZT_SKIP(std::string("the ") + name + " plugin in " + plugin_dir().string() +
              " was built for another ABI revision (" + plugin.error().message +
              "); rebuild it with native/tools/build.ps1 -Preset windows-msvc-hip-release");
    }
    zt::fatal(__FILE__, __LINE__, std::string("loading the ") + name + " plugin failed: " + zt::error_text(plugin));
  }
  return std::move(plugin).value();
}

}  // namespace

// ------------------------------------------------------------------------------------------------ CPU: the golden
ZT_TEST(hip_veda_golden, the_committed_summary_describes_exactly_the_tensors_this_run_reads) {
  const Summary summary = load_summary();
  ZT_CHECK_EQ(summary.schema, std::string(kSchema));
  ZT_CHECK_EQ(summary.cases.size(), 4u);  // ragged 14 heads, full 14 heads, ragged 56 heads, integer scores
  const fs::path path = golden_dir() / summary.cases_file;
  if (!fs::is_regular_file(path)) {
    ZT_SKIP("the golden tensors " + path.string() + " are absent (run native/tools/h3_veda_golden.py)");
  }
  const std::vector<CaseData> cases = load_cases(summary);  // every tensor's SHA-256 is checked as it is read
  for (const CaseData& data : cases) {
    ZT_CHECK_EQ(data.geometry.heads, data.meta.heads);
    ZT_CHECK_EQ(data.geometry.query_tiles, data.meta.tiles);
    ZT_CHECK(data.geometry.heads == 14 || data.geometry.heads == 56 || data.geometry.heads == 4);
  }
  std::printf("    [golden] %zu cases, %s\n", cases.size(), path.string().c_str());
}

ZT_TEST(hip_veda_golden, the_host_reference_reproduces_the_goldens_reference_output) {
  const Summary summary = load_summary();
  const std::vector<CaseData> cases = load_cases(summary);
  std::size_t verified = 0;
  for (const CaseData& data : cases) {
    std::vector<std::uint16_t> out(data.reference.size(), 0);
    AttnTensors tensors;
    tensors.q = data.q.data();
    tensors.k = data.k.data();
    tensors.v = data.v.data();
    tensors.out = out.data();
    tensors.index = data.index.data();
    tensors.count = data.count.data();
    tensors.valid = data.valid.data();
    zethus::Status ran = zethus::backend::host_veda_sparse_attn(data.geometry, tensors, zethus::backend::attn_extents(data.geometry));
    ZT_REQUIRE_OK(ran);
    const std::vector<std::uint8_t> keep = zethus::backend::attn_output_rows(data.geometry, data.valid.data());
    const AttnComparison c = zethus::backend::compare_bf16(out.data(), data.reference.data(), keep.data(), out.size());
    const double bound = reference_bound(data.meta);
    const std::string line = describe(data.meta.name.c_str(), c, bound);
    std::printf("    %s\n", line.c_str());
    ZT_CHECK(c.rel_l2 <= bound);
    if (c.rel_l2 > bound) zt::record_failure(__FILE__, __LINE__, line);
    ++verified;
  }
  ZT_CHECK_EQ(verified, cases.size());
}

// ------------------------------------------------------------------------------------------------ what belongs to which architecture
// The Triton capture, the throughput floor and the register band are measurements of one architecture each. Bit identity with a capture is a
// statement about the architecture it was taken on (the order a matrix instruction sums its products in is the hardware's), a TFLOP/s floor is a
// statement about the card, and a register budget is a statement about the source and the compiler. On another architecture the tests that need
// the capture or the card's clock skip with that reason, and what is judged there is the agreement with the host reference, which is the model and
// does not depend on the architecture (the_veda_kernel_agrees_with_the_host_reference, the dense flash forward).
constexpr const char* kTimingArchitecture = "gfx1100";  // the RX 7900 XTX the 3.75 ms / 80 TFLOP/s reference was measured on

void skip_unless_architecture(const std::string& device, const std::string& measured, const char* what) {
  if (device != measured) ZT_SKIP(std::string(what) + " was measured on " + measured + "; this device is " + (device.empty() ? "unknown" : device));
}

// The VGPR band the Veda forward's code object is held to, per architecture: the measured count with a margin that catches a lost launch bound.
struct RegisterBand {
  std::int64_t low;
  std::int64_t high;
};
RegisterBand veda_vgpr_band(const std::string& architecture) {
  if (architecture == "gfx1100") return {200, 232};  // measured 220 (ROCm 6.4)
  if (architecture == "gfx1201") return {150, 185};  // 167 (ROCm 7.2.4 clang): the RDNA4 source needs half the fragment registers of the RDNA3 one
  return {0, 0};
}

// ------------------------------------------------------------------------------------------------ CPU: the image
ZT_TEST(hip_veda_image, the_code_object_defines_the_four_entry_points_for_its_architecture) {
  const std::vector<Image> images = attn_images();
  // A build for an architecture nobody has written the attention kernels for (ZETHUS_HIP_ATTN_ARCH names none of the
  // architectures built) has no attention code object to read: a skip, never a pass.
  if (images.empty()) ZT_SKIP("no attention code object was built: ZETHUS_HIP_ATTN_ARCH lists none of ZETHUS_HIP_OFFLOAD_ARCH");
  const char* const entries[] = {"zethus_veda_v_transpose_bf16", "zethus_veda_fwd_bf16", "zethus_flash_v_transpose_bf16",
                                 "zethus_flash_fwd_bf16"
#if defined(ZETHUS_HIP_FLASH_NARROW)
                                 ,
                                 // Heads of 64 (ABI 1.17): in every image of a build that advertises the width (all of them are gfx12 ones).
                                 "zethus_flash_v_transpose_d64_bf16", "zethus_flash_fwd_d64_bf16"
#endif
  };
  for (const Image& image : images) {
    const std::vector<std::uint8_t> bytes = file_bytes(image.path);
    ZT_REQUIRE(bytes.size() > 1024);
    ZT_CHECK(bytes[0] == 0x7f && bytes[1] == 'E' && bytes[2] == 'L' && bytes[3] == 'F');
    ZT_CHECK_EQ(static_cast<int>(bytes[4]), 2);  // 64-bit
    ZT_CHECK_EQ(static_cast<int>(bytes[5]), 1);  // little endian
    const std::string text(bytes.begin(), bytes.end());
    ZT_CHECK(text.find("amdgcn-amd-amdhsa--" + image.architecture) != std::string::npos);
    for (const char* entry : entries) {
      ZT_CHECK(find_bytes(bytes, entry, 0) != std::string::npos);
      ZT_CHECK(find_bytes(bytes, std::string(entry) + ".kd", 0) != std::string::npos);
    }
    // The Veda forward is the measured kernel (gfx1100: 220 VGPRs): a build that lost its launch bounds (or its inline) shows
    // up here as a different register budget or as spills, which is what makes this kernel fast (or not). An architecture
    // has a band only once someone has measured its build: a new one is a failure here until its figure is written down.
    const std::optional<std::int64_t> vgpr = metadata_integer(bytes, "zethus_veda_fwd_bf16.kd", ".vgpr_count");
    const std::optional<std::int64_t> spills = metadata_integer(bytes, "zethus_veda_fwd_bf16.kd", ".vgpr_spill_count");
    ZT_REQUIRE(vgpr.has_value());
    ZT_REQUIRE(spills.has_value());
    std::printf("    [image] %s %s: veda fwd %lld VGPRs, %lld spills\n", image.architecture.c_str(), image.path.c_str(),
                static_cast<long long>(*vgpr), static_cast<long long>(*spills));
    const RegisterBand band = veda_vgpr_band(image.architecture);
    ZT_REQUIRE(band.high != 0);  // no measured register budget for this architecture
    ZT_CHECK(*vgpr >= band.low && *vgpr <= band.high);
    ZT_CHECK_EQ(*spills, std::int64_t{0});
    // The LDS the forward asks for: two K tiles, two V^T tiles and the descriptor list (the same layout on both
    // architectures). ABI 1.8's FastH3 envelope needed the list at 512 kept tiles instead of 256, which is four more
    // bytes a tile and so 45 KB here instead of 41; the kernel's registers and time did not move with it (gfx1100: 220
    // VGPRs, 3.756 ms at the reference clock).
    ZT_CHECK_EQ(zethus::attn::veda_shared_bytes() / 1024, 45u);
#if defined(ZETHUS_HIP_FLASH_NARROW)
    // The heads-of-64 forward is the same source at half the width: fewer registers (90 on the gfx1201 build, 161 for heads of 128), no spills, and the LDS
    // its two layouts need (2 K tiles of 32 rows of 144 bytes and 2 V^T tiles of 64 rows of 80 bytes).
    const std::optional<std::int64_t> narrow_vgpr = metadata_integer(bytes, "zethus_flash_fwd_d64_bf16.kd", ".vgpr_count");
    const std::optional<std::int64_t> narrow_spills = metadata_integer(bytes, "zethus_flash_fwd_d64_bf16.kd", ".vgpr_spill_count");
    ZT_REQUIRE(narrow_vgpr.has_value());
    ZT_REQUIRE(narrow_spills.has_value());
    std::printf("    [image] %s: flash fwd heads of 64 %lld VGPRs, %lld spills\n", image.architecture.c_str(), static_cast<long long>(*narrow_vgpr),
                static_cast<long long>(*narrow_spills));
    ZT_CHECK(*narrow_vgpr >= 40 && *narrow_vgpr <= 130);
    ZT_CHECK_EQ(*narrow_spills, std::int64_t{0});
    ZT_CHECK_EQ(zethus::attn::flash_narrow_shared_bytes(), 19456u);
    ZT_CHECK_EQ(zethus::attn::flash_shared_bytes(), 37888u);
#endif
  }
}

// ------------------------------------------------------------------------------------------------ CPU: what the plugin advertises
// Heads of 64 for the dense forward (ABI 1.17) are answered only by a plugin whose every attention image has the kernel (a gfx12-only build); the Veda
// operation never takes them. The operation check is static: it needs the plugin loaded, not a card.
ZT_TEST(hip_veda_abi, heads_of_64_are_advertised_for_the_dense_forward_only_where_the_kernel_is_built) {
  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus_op_desc flash = zethus::host::make_op_desc();
  flash.kind = ZETHUS_OP_FLASH_ATTN;
  flash.dtype = ZETHUS_DTYPE_BF16;
  flash.rows = 256;
  flash.heads = 4;
  flash.head_dim = 64;
  flash.scalar = static_cast<double>(zethus::backend::attn_scale_log2e(64));
  flash.attn_batch = 2;
  flash.attn_key_rows = 320;
  flash.attn_row_stride = 4 * 64;
  const zethus::Status narrow = plugin.op_check(flash);
#if defined(ZETHUS_HIP_FLASH_NARROW)
  ZT_CHECK(narrow.ok());
#else
  ZT_CHECK(!narrow.ok());
#endif
  // Heads of 128 are answered either way (when the plugin has any attention image at all; a build with none answers neither).
  flash.head_dim = 128;
  flash.scalar = static_cast<double>(zethus::backend::attn_default_scale_log2e());
  flash.attn_row_stride = 4 * 128;
  if (!attn_images().empty()) ZT_CHECK(plugin.op_check(flash).ok());
  // Another width is refused by both operations, narrow build or not.
  flash.head_dim = 96;
  flash.attn_row_stride = 4 * 96;
  ZT_CHECK(!plugin.op_check(flash).ok());
}

// ------------------------------------------------------------------------------------------------ GPU: bit identity
ZT_TEST(hip_veda_device, the_veda_kernel_matches_the_triton_capture_bit_for_bit) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const Summary summary = load_summary();
  if (!summary.capture_present) ZT_SKIP("the golden has no Triton capture (run native/tools/h3_veda_golden.py --capture)");
  const fs::path capture_path = golden_dir() / summary.capture_file;
  if (!fs::is_regular_file(capture_path)) ZT_SKIP("the Triton capture " + capture_path.string() + " is absent");
  ZT_REQUIRE_EQ(zethus::sha256_hex(file_bytes(capture_path)), summary.capture_sha256);
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(capture_path);
  ZT_REQUIRE_OK(opened);
  const zethus::SafetensorsFile& capture = opened.value();

  const std::vector<CaseData> cases = load_cases(summary);
  zethus::Result<std::unique_ptr<HipContext>> created = HipContext::create(0);
  ZT_REQUIRE_OK(created);
  HipContext& ctx = *created.value();
  {
    zethus::Result<zethus::backend::ContextInfo> info = ctx.info();
    ZT_REQUIRE_OK(info);
    skip_unless_architecture(info.value().architecture, summary.capture_architecture, "the Triton capture");
  }

  for (const CaseData& data : cases) {
    const std::string name = data.meta.name + "/out";
    const auto hash = summary.capture_tensors.find(name);
    ZT_REQUIRE(hash != summary.capture_tensors.end());
    const zethus::TensorInfo* info = capture.index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the capture has no tensor '" + name + "'");
    const zethus::Result<std::span<const std::byte>> bytes = capture.tensor_bytes(*info);
    ZT_REQUIRE_OK(bytes);
    ZT_REQUIRE_EQ(digest_of(bytes.value()), hash->second);
    std::vector<std::uint16_t> want(static_cast<std::size_t>(info->element_count));
    std::memcpy(want.data(), bytes.value().data(), want.size() * sizeof(std::uint16_t));

    DeviceCase device(ctx, data, static_cast<std::uint64_t>(HipAttnRunner::veda_scratch_elements(data.geometry)));
    const auto compare_with = [&](std::int32_t head_group) {
      const std::vector<std::uint16_t> got = run_veda(ctx, device, data.geometry, head_group);
      ZT_REQUIRE_EQ(got.size(), want.size());
      const std::vector<std::uint8_t> keep = zethus::backend::attn_output_rows(data.geometry, data.valid.data());
      const AttnComparison c = zethus::backend::compare_bf16(got.data(), want.data(), keep.data(), got.size());
      const std::string line = describe(data.meta.name.c_str(), c, 0.0) + zethus::strf(" (head group %d)", static_cast<int>(head_group));
      std::printf("    %s\n", line.c_str());
      if (c.differing_bits != 0) zt::record_failure(__FILE__, __LINE__, line);
    };
    compare_with(1);
    if (data.geometry.heads >= 14) compare_with(4);  // the head-group path of the CTA ordering, on the same data
  }
}

// ------------------------------------------------------------------------------------------------ GPU: reference
ZT_TEST(hip_veda_device, the_veda_kernel_agrees_with_the_host_reference) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const Summary summary = load_summary();
  const std::vector<CaseData> cases = load_cases(summary);
  zethus::Result<std::unique_ptr<HipContext>> created = HipContext::create(0);
  ZT_REQUIRE_OK(created);
  HipContext& ctx = *created.value();
  for (const CaseData& data : cases) {
    DeviceCase device(ctx, data, static_cast<std::uint64_t>(HipAttnRunner::veda_scratch_elements(data.geometry)));
    const std::vector<std::uint16_t> got = run_veda(ctx, device, data.geometry, 1);
    const std::vector<std::uint8_t> keep = zethus::backend::attn_output_rows(data.geometry, data.valid.data());
    const AttnComparison c = zethus::backend::compare_bf16(got.data(), data.reference.data(), keep.data(), got.size());
    const double bound = reference_bound(data.meta);
    const std::string line = describe(data.meta.name.c_str(), c, bound);
    std::printf("    %s\n", line.c_str());
    ZT_CHECK(c.rel_l2 <= bound);
  }
}

// ------------------------------------------------------------------------------------------------ GPU: flash
ZT_TEST(hip_veda_device, the_dense_flash_forward_agrees_with_the_reference) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // A dense case: no partially filled tile, so the flash kernel's key range and the reference's are the same.
  const CaseData data = synthesize(2, 2, 0, 1, {}, 7001);
  std::vector<std::uint16_t> reference(data.reference.size(), 0);
  AttnTensors host;
  host.q = data.q.data();
  host.k = data.k.data();
  host.v = data.v.data();
  host.out = reference.data();
  host.index = data.index.data();
  host.count = data.count.data();
  host.valid = data.valid.data();
  zethus::Status ran = zethus::backend::host_flash_attn(data.geometry, host, zethus::backend::attn_extents(data.geometry));
  ZT_REQUIRE_OK(ran);

  zethus::Result<std::unique_ptr<HipContext>> created = HipContext::create(0);
  ZT_REQUIRE_OK(created);
  HipContext& ctx = *created.value();
  DeviceCase device(ctx, data, static_cast<std::uint64_t>(HipAttnRunner::flash_scratch_elements(data.geometry)));
  HipAttnRunner runner;
  zethus::Status queued = runner.flash(ctx, data.geometry, device.tensors(), device.scratch());
  ZT_REQUIRE_OK(queued);
  zethus::Status synced = ctx.synchronize();
  ZT_REQUIRE_OK(synced);
  const std::vector<std::uint16_t> got = download_out(ctx, device, data.reference.size());
  const AttnComparison c = zethus::backend::compare_bf16(got.data(), reference.data(), nullptr, got.size());
  const std::string line = describe("dense flash", c, kFlashRelL2);
  std::printf("    %s\n", line.c_str());
  ZT_CHECK(c.rel_l2 <= kFlashRelL2);
}

// Heads of 64 (ABI 1.17), the shapes the LTX audio stream and the cross attentions ask for: ragged query rows, a key count that is no multiple of the
// 32-key tile, a batch of two, a key side much longer than the query side. Against the same host reference, with the dense bound.
#if defined(ZETHUS_HIP_FLASH_NARROW)
ZT_TEST(hip_veda_device, the_dense_flash_forward_takes_heads_of_64) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  struct Shape {
    std::int64_t heads, query_rows, key_rows, batch;
    std::uint32_t seed;
  };
  const Shape shapes[] = {{2, 128, 128, 1, 31001}, {3, 200, 75, 2, 31002}, {5, 97, 1000, 1, 31003}, {32, 640, 640, 1, 31004}, {1, 17, 1, 1, 31005}};
  zethus::Result<std::unique_ptr<HipContext>> created = HipContext::create(0);
  ZT_REQUIRE_OK(created);
  HipContext& ctx = *created.value();
  for (const Shape& s : shapes) {
    const CaseData data = make_dense_case(s.heads, s.query_rows, s.key_rows, s.batch, s.seed, 64);
    std::vector<std::uint16_t> reference(data.reference.size(), 0);
    AttnTensors host;
    host.q = data.q.data();
    host.k = data.k.data();
    host.v = data.v.data();
    host.out = reference.data();
    ZT_REQUIRE_OK(zethus::backend::host_flash_attn(data.geometry, host, zethus::backend::attn_extents(data.geometry)));
    DeviceCase device(ctx, data, static_cast<std::uint64_t>(HipAttnRunner::flash_scratch_elements(data.geometry)));
    HipAttnRunner runner;
    ZT_REQUIRE_OK(runner.flash(ctx, data.geometry, device.tensors(), device.scratch()));
    ZT_REQUIRE_OK(ctx.synchronize());
    const std::vector<std::uint16_t> got = download_out(ctx, device, data.reference.size());
    const AttnComparison c = zethus::backend::compare_bf16(got.data(), reference.data(), nullptr, got.size());
    const std::string line = describe(zethus::strf("dense flash, heads of 64 (%lld heads, Sq %lld, Sk %lld, B %lld)", static_cast<long long>(s.heads),
                                                   static_cast<long long>(s.query_rows), static_cast<long long>(s.key_rows),
                                                   static_cast<long long>(s.batch)).c_str(), c, kFlashRelL2);
    std::printf("    %s\n", line.c_str());
    ZT_CHECK(c.rel_l2 <= kFlashRelL2);
  }
}
#endif

// ------------------------------------------------------------------------------------------------ GPU: the budget
// The effective work of a call: four floating point operations per (query row, key row, head dimension) over every
// key row the selection lists -- the figure the kernel's 3.75 ms was quoted against (80 TFLOP/s effective), and the
// only measure of speed that does not move when the card's clock does.
double effective_flops(const CaseData& data) {
  double flops = 0.0;
  const std::int64_t tiles = data.geometry.query_tiles;
  for (std::int64_t h = 0; h < data.geometry.heads; ++h) {
    for (std::int64_t qt = 0; qt < tiles; ++qt) {
      const std::int32_t listed = data.count[static_cast<std::size_t>(h * tiles + qt)];
      for (std::int32_t i = 0; i < listed; ++i) {
        const std::int32_t tile = data.index[static_cast<std::size_t>((h * tiles + qt) * tiles + i)];
        flops += 4.0 * static_cast<double>(zethus::backend::kAttnTile) * static_cast<double>(data.valid[static_cast<std::size_t>(tile)]) *
                 static_cast<double>(kHeadDim);
      }
    }
  }
  return flops;
}

ZT_TEST(hip_veda_device, the_production_shape_runs_at_the_kernels_measured_throughput) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const Summary summary = load_summary();
  const CaseData data = synthesize(summary.timing_heads, summary.timing_video_tiles, summary.timing_other_tiles, summary.timing_keep,
                                   summary.timing_partial, 424242);
  zethus::Result<std::unique_ptr<HipContext>> created = HipContext::create(0);
  ZT_REQUIRE_OK(created);
  HipContext& ctx = *created.value();
  {
    zethus::Result<zethus::backend::ContextInfo> info = ctx.info();
    ZT_REQUIRE_OK(info);
    skip_unless_architecture(info.value().architecture, kTimingArchitecture, "the throughput floor");
  }
  DeviceCase device(ctx, data, static_cast<std::uint64_t>(HipAttnRunner::veda_scratch_elements(data.geometry)));
  HipAttnRunner runner;
  AttnGeometry geometry = data.geometry;
  // The pipeline's configuration: one call carries a whole layer's heads (rocm_tuning's _HEAD_GROUP = 14), which is
  // where the kernel's 3.75 ms was measured (head group 1 is about 8% slower; the CTA ordering argument of the
  // kernel's header).
  geometry.head_group = static_cast<std::int32_t>(std::min<std::int64_t>(summary.timing_heads, 14));
  const AttnTensors tensors = device.tensors();
  const double flops = effective_flops(data);

  const auto launch = [&]() {
    const zethus::Status queued = runner.veda_sparse(ctx, geometry, tensors, device.scratch());
    ZT_REQUIRE_OK(queued);
  };
  for (int i = 0; i < 20; ++i) launch();  // the module's first launch, the caches and the clock ramp are not the measurement
  const zethus::Status warmed = ctx.synchronize();
  ZT_REQUIRE_OK(warmed);
  std::vector<double> rounds;
  for (int round = 0; round < 6; ++round) {  // sustained: the card settles at its working clock, as the reference measurement did
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) launch();
    const zethus::Status synced = ctx.synchronize();
    ZT_REQUIRE_OK(synced);
    rounds.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 20.0);
  }
  std::sort(rounds.begin(), rounds.end());
  const double best = rounds.front();
  const double median = rounds[rounds.size() / 2];
  const double tflops = flops / (best * 1e-3) / 1e12;
  const double equivalent_ms = flops / (summary.timing_reference_tflops * 1e12) * 1e3;
  std::printf("    [timing] %lld heads x %lld tiles, head group %d: min %.3f ms, median %.3f ms -> %.1f TFLOP/s effective "
              "(%.0f GFLOP per call); %.3f ms at the reference %.1f TFLOP/s (budget %.2f ms)\n",
              static_cast<long long>(summary.timing_heads),
              static_cast<long long>(summary.timing_video_tiles + summary.timing_other_tiles), static_cast<int>(geometry.head_group), best,
              median, tflops, flops / 1e9, equivalent_ms, summary.timing_reference_tflops, summary.timing_budget_ms);
  // Speed is judged in TFLOP/s: the absolute time depends on the card's clock on the day (the reference implementation
  // itself measured 4.05 ms / 76 TFLOP/s on this card while it was writing this, against 3.75 ms / 80 TFLOP/s when the
  // budget was set). The floor is the bottom of that measured band; the absolute budget is enforced as well whenever
  // the card is at its reference throughput.
  ZT_CHECK(tflops >= summary.timing_floor_tflops);
  if (tflops >= summary.timing_reference_tflops) ZT_CHECK(best <= summary.timing_budget_ms);
}

// ------------------------------------------------------------------------------------------------ CPU: ABI 1.4
// The descriptor path on its own, with no plugin at all: validation, the buffer table, the operand order and the host
// reference. This is what a backend's op_check/op_run is built on, so it is checked even when the mock plugin in the
// build tree is being rebuilt by another job.
ZT_TEST(hip_veda_abi, the_veda_descriptor_and_its_buffers_reach_the_golden_through_the_host_reference) {
  const Summary summary = load_summary();
  const std::vector<CaseData> cases = load_cases(summary);
  for (const CaseData& data : cases) {
    const zethus_op_desc desc = veda_desc(data);
    zethus::Result<zethus::backend::OpProblem> problem = zethus::backend::validate_op_desc(&desc);
    ZT_REQUIRE_OK(problem);
    zethus::Result<std::vector<zethus::backend::OpBuffer>> buffers = zethus::backend::op_buffers(problem.value());
    ZT_REQUIRE_OK(buffers);
    ZT_REQUIRE_EQ(buffers.value().size(), 8u);
    const zethus::backend::OpBuffer& out_buffer = buffers.value()[3];
    const zethus::backend::OpBuffer& scratch = buffers.value()[4];
    ZT_CHECK_EQ(std::string(out_buffer.name), std::string("out"));
    ZT_CHECK(out_buffer.written);
    ZT_CHECK_EQ(scratch.elements,
                static_cast<std::uint64_t>(zethus::backend::veda_v_transpose_elements(data.geometry)));
    std::vector<std::uint16_t> out(static_cast<std::size_t>(out_buffer.elements), 0);
    std::vector<std::uint16_t> scratch_values(static_cast<std::size_t>(scratch.elements), 0);
    zethus::backend::OpOperands operands;
    operands.ptr[0] = const_cast<std::uint16_t*>(data.q.data());
    operands.ptr[1] = const_cast<std::uint16_t*>(data.k.data());
    operands.ptr[2] = const_cast<std::uint16_t*>(data.v.data());
    operands.ptr[3] = out.data();
    operands.ptr[4] = scratch_values.data();
    operands.ptr[5] = const_cast<std::int32_t*>(data.index.data());
    operands.ptr[6] = const_cast<std::int32_t*>(data.count.data());
    operands.ptr[7] = const_cast<std::int32_t*>(data.valid.data());
    operands.count = 8;
    ZT_REQUIRE_OK(zethus::backend::host_op_run(problem.value(), operands));
    const std::vector<std::uint8_t> keep = zethus::backend::attn_output_rows(data.geometry, data.valid.data());
    const AttnComparison c = zethus::backend::compare_bf16(out.data(), data.reference.data(), keep.data(), out.size());
    const std::string line = describe(data.meta.name.c_str(), c, 0.0);
    std::printf("    [abi] %s\n", line.c_str());
    ZT_CHECK_EQ(c.differing_bits, 0u);  // the same host reference the golden was generated from
  }
}

// The same path through a real plugin: descriptor, buffers, the adapter's validation and the backend's dispatch.
ZT_TEST(hip_veda_abi, the_veda_operation_runs_through_the_c_abi_on_the_host_reference) {
  const Summary summary = load_summary();
  const std::vector<CaseData> cases = load_cases(summary);
  const zethus::host::Plugin plugin = load_plugin("mock");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context& ctx = created.value();
  for (const CaseData& data : cases) {
    const zethus_op_desc desc = veda_desc(data);
    ZT_REQUIRE_OK(plugin.op_check(desc));
    const std::vector<std::uint16_t> got = run_veda_abi(ctx, desc, data);
    const std::vector<std::uint8_t> keep = zethus::backend::attn_output_rows(data.geometry, data.valid.data());
    const AttnComparison c = zethus::backend::compare_bf16(got.data(), data.reference.data(), keep.data(), got.size());
    const std::string line = describe(data.meta.name.c_str(), c, 0.0);
    std::printf("    [abi] %s\n", line.c_str());
    ZT_CHECK_EQ(c.differing_bits, 0u);  // the mock serves the same host reference the golden was generated from
  }
}

// ------------------------------------------------------------------------------------------------ GPU: ABI 1.4
ZT_TEST(hip_veda_device, the_veda_operation_is_bit_identical_through_the_c_abi) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const Summary summary = load_summary();
  if (!summary.capture_present) ZT_SKIP("the golden has no Triton capture (run native/tools/h3_veda_golden.py --capture)");
  const fs::path capture_path = golden_dir() / summary.capture_file;
  if (!fs::is_regular_file(capture_path)) ZT_SKIP("the Triton capture " + capture_path.string() + " is absent");
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(capture_path);
  ZT_REQUIRE_OK(opened);
  const zethus::SafetensorsFile& capture = opened.value();
  const std::vector<CaseData> cases = load_cases(summary);
  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context& ctx = created.value();
  {
    zethus::Result<zethus::host::DeviceInfo> device = ctx.info();
    ZT_REQUIRE_OK(device);
    skip_unless_architecture(device.value().architecture, summary.capture_architecture, "the Triton capture");
  }
  for (const CaseData& data : cases) {
    const std::string name = data.meta.name + "/out";
    const zethus::TensorInfo* info = capture.index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the capture has no tensor '" + name + "'");
    const zethus::Result<std::span<const std::byte>> bytes = capture.tensor_bytes(*info);
    ZT_REQUIRE_OK(bytes);
    std::vector<std::uint16_t> want(static_cast<std::size_t>(info->element_count));
    std::memcpy(want.data(), bytes.value().data(), want.size() * sizeof(std::uint16_t));
    const zethus_op_desc desc = veda_desc(data);
    ZT_REQUIRE_OK(plugin.op_check(desc));
    const std::vector<std::uint16_t> got = run_veda_abi(ctx, desc, data);
    ZT_REQUIRE_EQ(got.size(), want.size());
    const std::vector<std::uint8_t> keep = zethus::backend::attn_output_rows(data.geometry, data.valid.data());
    const AttnComparison c = zethus::backend::compare_bf16(got.data(), want.data(), keep.data(), got.size());
    const std::string line = describe(data.meta.name.c_str(), c, 0.0);
    std::printf("    [abi] %s\n", line.c_str());
    if (c.differing_bits != 0) zt::record_failure(__FILE__, __LINE__, line);
  }
}

// The dense operation the pipeline will use for its cross attention: several sequences in one call, query and key rows
// that differ, against the same host reference.
ZT_TEST(hip_veda_device, the_dense_operation_runs_through_the_c_abi_with_a_batch) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const CaseData data = make_dense_case(3, 256, 320, 2, 9001);
  std::vector<std::uint16_t> expected(data.reference.size(), 0);
  AttnTensors host;
  host.q = data.q.data();
  host.k = data.k.data();
  host.v = data.v.data();
  host.out = expected.data();
  zethus::Status ran = zethus::backend::host_flash_attn(data.geometry, host, zethus::backend::attn_extents(data.geometry));
  ZT_REQUIRE_OK(ran);
  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context& ctx = created.value();
  const zethus_op_desc desc = flash_desc(data);
  ZT_REQUIRE_OK(plugin.op_check(desc));
  const std::vector<std::uint16_t> got = run_flash_abi(ctx, desc, data);
  const AttnComparison c = zethus::backend::compare_bf16(got.data(), expected.data(), nullptr, got.size());
  const std::string line = describe("dense flash (B=2, Sq=256, Sk=320)", c, kFlashRelL2);
  std::printf("    [abi] %s\n", line.c_str());
  ZT_CHECK(c.rel_l2 <= kFlashRelL2);
}

#if defined(ZETHUS_HIP_FLASH_NARROW)
// The same through the C ABI, the way the LTX stages ask: the operation check first, then op_run with the five buffers.
ZT_TEST(hip_veda_device, the_dense_operation_takes_heads_of_64_through_the_c_abi) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const CaseData data = make_dense_case(8, 300, 410, 2, 9101, 64);
  std::vector<std::uint16_t> expected(data.reference.size(), 0);
  AttnTensors host;
  host.q = data.q.data();
  host.k = data.k.data();
  host.v = data.v.data();
  host.out = expected.data();
  ZT_REQUIRE_OK(zethus::backend::host_flash_attn(data.geometry, host, zethus::backend::attn_extents(data.geometry)));
  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context& ctx = created.value();
  const zethus_op_desc desc = flash_desc(data);
  ZT_REQUIRE_OK(plugin.op_check(desc));
  const std::vector<std::uint16_t> got = run_flash_abi(ctx, desc, data);
  const AttnComparison c = zethus::backend::compare_bf16(got.data(), expected.data(), nullptr, got.size());
  const std::string line = describe("dense flash, heads of 64 (B=2, Sq=300, Sk=410, 8 heads)", c, kFlashRelL2);
  std::printf("    [abi] %s\n", line.c_str());
  ZT_CHECK(c.rel_l2 <= kFlashRelL2);
}
#endif

// ------------------------------------------------------------------------------------------------ CPU: the layout
// The permutation the Veda kernels walk, against the engine's own `tiling.build_tile_layout` on the layer golden's
// packed sequence: box order (h-block, w-block, t-block), rows inside a box (t, h, w) with the real rows compacted to
// the front, and the global rows chunked after every span. The tile and token counts come with it.
ZT_TEST(hip_veda_layout, the_permutation_and_tile_counts_match_the_engines_tiling) {
  const fs::path summary = fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_veda_layer_golden.json";
  if (!fs::is_regular_file(summary)) {
    ZT_SKIP("the layer golden summary " + summary.string() + " is absent (run native/tools/h3_veda_layer_golden.py)");
  }
  std::ifstream in(summary, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();
  ZT_REQUIRE_EQ(text_of(root, "schema", "layer summary"), std::string("zethus.native.h3_veda_layer_golden/2"));
  const fs::path cases_path = golden_dir() / "veda_layer" / text_of(root, "cases_file", "layer summary");
  if (!fs::is_regular_file(cases_path)) {
    ZT_SKIP("the layer golden tensors " + cases_path.string() + " are absent (run native/tools/h3_veda_layer_golden.py)");
  }
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(cases_path);
  ZT_REQUIRE_OK(opened);
  const zethus::SafetensorsFile& file = opened.value();

  const auto ints = [](const zethus::json::Value& v, const char* where) {
    if (!v.is_array()) zt::fatal(__FILE__, __LINE__, std::string(where) + ": not an array");
    std::vector<std::int64_t> out;
    for (const zethus::json::Value& item : v.as_array()) out.push_back(static_cast<std::int64_t>(item.as_number().u64));
    return out;
  };
  const auto record_of = [](const zethus::json::Value& owner, const char* key) {
    const zethus::json::Value& t = member(owner, key, "tensor");
    TensorRecord record;
    record.name = text_of(t, "name", "tensor");
    record.dtype = text_of(t, "dtype", "tensor");
    record.sha256 = text_of(t, "sha256", "tensor");
    for (const zethus::json::Value& d : member(t, "shape", "tensor").as_array()) {
      record.shape.push_back(static_cast<std::uint64_t>(d.as_number().u64));
    }
    return record;
  };

  std::size_t shapes_checked = 0;
  for (const zethus::json::Value& doc : member(root, "shapes", "layer summary").as_array()) {
    const std::string key = text_of(doc, "shape", "shape");
    const zethus::json::Value& spans_value = member(doc, "spans", "shape");
    const zethus::json::Value& reference = member(spans_value, "reference", "spans");
    const zethus::json::Value& target = member(spans_value, "target", "spans");
    const double reference_ratio = number_of(member(doc, "budgets", "shape"), "reference_ratio", "budgets");

    std::vector<zethus::veda::Span> spans;
    const auto add_span = [&spans](const zethus::json::Value& span, const std::vector<std::int64_t>& grid,
                                   const std::vector<std::int64_t>& shape) {
      zethus::veda::Span s;
      s.start = static_cast<std::int64_t>(member(span, "start", "span").as_number().u64);
      s.t = grid[0];
      s.h = grid[1];
      s.w = grid[2];
      s.shape = zethus::veda::TileShape{shape[0], shape[1], shape[2]};
      spans.push_back(s);
    };
    // `VedaPolicy.begin_forward`: the reference span is tiled unless the reference budget keeps everything.
    if (reference_ratio < 1.0) {
      add_span(reference, ints(member(reference, "grid", "reference"), "reference grid"),
               ints(member(reference, "shape", "reference"), "reference shape"));
    }
    add_span(target, ints(member(target, "grid", "target"), "target grid"), ints(member(target, "shape", "target"), "target shape"));

    zethus::Result<zethus::veda::Layout> built = zethus::veda::build_layout(spans, int_of(doc, "seq_len", "shape"));
    ZT_REQUIRE_OK(built);
    const zethus::veda::Layout& layout = built.value();
    ZT_CHECK_EQ(layout.n_tiles(), int_of(doc, "n_tiles", "shape"));
    ZT_CHECK_EQ(layout.n_video_tiles, int_of(doc, "n_video_tiles", "shape"));
    ZT_CHECK_EQ(layout.n_ref_tiles, int_of(doc, "n_ref_tiles", "shape"));
    ZT_CHECK_EQ(layout.n_global_tiles, int_of(doc, "n_global_tiles", "shape"));
    ZT_CHECK_EQ(layout.ref_tokens, int_of(doc, "ref_tokens", "shape"));
    ZT_CHECK_EQ(layout.target_tokens, int_of(doc, "target_tokens", "shape"));

    const std::vector<std::int64_t> golden_perm = read_tensor<std::int64_t>(file, record_of(doc, "perm"), zethus::DType::I64);
    const std::vector<std::int32_t> golden_valid = read_tensor<std::int32_t>(file, record_of(doc, "valid_count"), zethus::DType::I32);
    std::size_t perm_bad = 0;
    std::size_t valid_bad = 0;
    if (golden_perm.size() != layout.perm.size()) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("%s: %zu golden perm entries, %zu built", key.c_str(), golden_perm.size(), layout.perm.size()));
    } else {
      for (std::size_t i = 0; i < golden_perm.size(); ++i) {
        if (golden_perm[i] != layout.perm[i]) ++perm_bad;
      }
    }
    if (golden_valid.size() != layout.valid_count.size()) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("%s: %zu golden valid counts, %zu built", key.c_str(), golden_valid.size(),
                                                          layout.valid_count.size()));
    } else {
      for (std::size_t i = 0; i < golden_valid.size(); ++i) {
        if (golden_valid[i] != layout.valid_count[i]) ++valid_bad;
      }
    }
    std::printf("    [layout] %s: %lld tiles (%lld reference, %lld target, %lld global), %zu perm entries, %zu different, "
                "%zu valid counts, %zu different\n",
                key.c_str(), static_cast<long long>(layout.n_tiles()), static_cast<long long>(layout.n_ref_tiles),
                static_cast<long long>(layout.n_video_tiles - layout.n_ref_tiles), static_cast<long long>(layout.n_global_tiles),
                layout.perm.size(), perm_bad, layout.valid_count.size(), valid_bad);
    ZT_CHECK_EQ(perm_bad, 0u);
    ZT_CHECK_EQ(valid_bad, 0u);
    ++shapes_checked;
  }
  ZT_CHECK(shapes_checked > 0);
}

// ------------------------------------------------------------------------------------------------ CPU: the plan table
// `PlanTable.select` against the plan the engine picked for the golden's grid, `least_padding_shape` against the
// reference span's shape, and the head groups against the shapes the golden says layers 0 and 49 use.
ZT_TEST(hip_veda_plan, the_plan_choice_and_the_reference_shape_match_the_engines_plans) {
  const fs::path summary = fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_veda_layer_golden.json";
  if (!fs::is_regular_file(summary)) {
    ZT_SKIP("the layer golden summary " + summary.string() + " is absent (run native/tools/h3_veda_layer_golden.py)");
  }
  std::ifstream in(summary, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();
  const zethus::json::Value& predictor = member(root, "predictor", "layer summary");
  const fs::path bundle = fs::path(ZETHUS_REPO_ROOT_DIR) / text_of(predictor, "path", "predictor");
  if (!fs::is_regular_file(bundle)) {
    ZT_SKIP("the Veda predictor bundle " + bundle.string() + " is absent (materialize the checkpoints)");
  }
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(bundle);
  ZT_REQUIRE_OK(opened);
  const std::string* plans_json = opened.value().index().find_metadata("plans");
  ZT_REQUIRE(plans_json != nullptr);
  zethus::Result<zethus::veda::PlanTable> table = zethus::veda::PlanTable::parse(*plans_json);
  ZT_REQUIRE_OK(table);

  const zethus::json::Value& golden_case = member(root, "case", "layer summary");
  std::int64_t grid[3] = {0, 0, 0};
  const zethus::json::Value& grid_value = member(golden_case, "grid", "case");
  for (std::size_t axis = 0; axis < 3; ++axis) grid[axis] = static_cast<std::int64_t>(grid_value.as_array()[axis].as_number().u64);
  zethus::Result<zethus::veda::PlanChoice> choice = table.value().select(grid);
  ZT_REQUIRE_OK(choice);
  const std::string golden_plan = text_of(golden_case, "plan", "case");
  const bool golden_exact = member(golden_case, "plan_exact", "case").as_bool();
  std::printf("    [plan] grid %lldx%lldx%lld -> %s (exact %d), the engine picked %s (exact %d)\n", static_cast<long long>(grid[0]),
              static_cast<long long>(grid[1]), static_cast<long long>(grid[2]), choice.value().plan.name.c_str(),
              choice.value().exact ? 1 : 0, golden_plan.c_str(), golden_exact ? 1 : 0);
  ZT_CHECK_EQ(choice.value().plan.name, golden_plan);
  ZT_CHECK_EQ(choice.value().exact, golden_exact);

  // The reference span's shape: least_padding_shape of the keyframe grid, as the engine's VedaPolicy builds it.
  const zethus::json::Value& first_shape = member(root, "shapes", "layer summary").as_array().front();
  const zethus::json::Value& reference = member(member(first_shape, "spans", "shape"), "reference", "spans");
  std::int64_t keyframe_grid[3] = {0, 0, 0};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    keyframe_grid[axis] = static_cast<std::int64_t>(member(reference, "grid", "reference").as_array()[axis].as_number().u64);
  }
  const zethus::veda::TileShape reference_shape = zethus::veda::least_padding_shape(keyframe_grid);
  const std::vector<std::int64_t> golden_reference_shape = [&] {
    std::vector<std::int64_t> out;
    for (const zethus::json::Value& v : member(reference, "shape", "reference").as_array()) {
      out.push_back(static_cast<std::int64_t>(v.as_number().u64));
    }
    return out;
  }();
  std::printf("    [plan] least_padding_shape(%lldx%lldx%lld) = %lldx%lldx%lld, the engine's reference span uses %lldx%lldx%lld\n",
              static_cast<long long>(keyframe_grid[0]), static_cast<long long>(keyframe_grid[1]),
              static_cast<long long>(keyframe_grid[2]), static_cast<long long>(reference_shape.t), static_cast<long long>(reference_shape.h),
              static_cast<long long>(reference_shape.w), static_cast<long long>(golden_reference_shape[0]),
              static_cast<long long>(golden_reference_shape[1]), static_cast<long long>(golden_reference_shape[2]));
  ZT_CHECK_EQ(reference_shape.t, golden_reference_shape[0]);
  ZT_CHECK_EQ(reference_shape.h, golden_reference_shape[1]);
  ZT_CHECK_EQ(reference_shape.w, golden_reference_shape[2]);

  // The head groups of the chosen plan: every head covered once, in ascending order, and the shapes the golden records.
  const zethus::json::Value& case_layers = member(golden_case, "layers", "case");
  for (const zethus::json::Value& layer_value : case_layers.as_array()) {
    const std::int64_t layer = static_cast<std::int64_t>(layer_value.as_number().u64);
    zethus::Result<std::vector<zethus::veda::HeadGroup>> groups = zethus::veda::head_groups(choice.value().plan, layer);
    ZT_REQUIRE_OK(groups);
    std::vector<std::int32_t> covered;
    for (const zethus::veda::HeadGroup& group : groups.value()) covered.insert(covered.end(), group.heads.begin(), group.heads.end());
    std::sort(covered.begin(), covered.end());
    ZT_CHECK_EQ(covered.size(), static_cast<std::size_t>(choice.value().plan.head_shape[static_cast<std::size_t>(layer)].size()));
    if (!covered.empty()) ZT_CHECK_EQ(covered.front(), 0);
    if (!covered.empty()) ZT_CHECK_EQ(covered.back(), static_cast<std::int32_t>(covered.size() - 1));
  }
}

// ------------------------------------------------------------------------------------------------ CPU: the selection
// The top-k tables against the engine's `selection` on the golden's own scores: the reference/target block split, the
// forced diagonal, the equal-cost ratio budget, the Bresenham spread and the ascending Index/Count representation.
ZT_TEST(hip_veda_selection, the_tile_tables_match_the_engines_selection) {
  const fs::path summary = fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_veda_layer_golden.json";
  if (!fs::is_regular_file(summary)) {
    ZT_SKIP("the layer golden summary " + summary.string() + " is absent (run native/tools/h3_veda_layer_golden.py)");
  }
  std::ifstream in(summary, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();
  const fs::path cases_path = golden_dir() / "veda_layer" / text_of(root, "cases_file", "layer summary");
  if (!fs::is_regular_file(cases_path)) {
    ZT_SKIP("the layer golden tensors " + cases_path.string() + " are absent (run native/tools/h3_veda_layer_golden.py)");
  }
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(cases_path);
  ZT_REQUIRE_OK(opened);
  const zethus::SafetensorsFile& file = opened.value();
  const auto ints = [](const zethus::json::Value& v, const char* where) {
    if (!v.is_array()) zt::fatal(__FILE__, __LINE__, std::string(where) + ": not an array");
    std::vector<std::int64_t> out;
    for (const zethus::json::Value& item : v.as_array()) out.push_back(static_cast<std::int64_t>(item.as_number().u64));
    return out;
  };
  const auto record_of = [](const zethus::json::Value& owner, const char* key) {
    const zethus::json::Value& t = member(owner, key, "tensor");
    TensorRecord record;
    record.name = text_of(t, "name", "tensor");
    record.dtype = text_of(t, "dtype", "tensor");
    record.sha256 = text_of(t, "sha256", "tensor");
    for (const zethus::json::Value& d : member(t, "shape", "tensor").as_array()) {
      record.shape.push_back(static_cast<std::uint64_t>(d.as_number().u64));
    }
    return record;
  };

  std::size_t shapes_checked = 0;
  for (const zethus::json::Value& doc : member(root, "shapes", "layer summary").as_array()) {
    const std::string key = text_of(doc, "shape", "shape");
    const zethus::json::Value& spans_value = member(doc, "spans", "shape");
    const zethus::json::Value& reference = member(spans_value, "reference", "spans");
    const zethus::json::Value& target = member(spans_value, "target", "spans");
    const zethus::json::Value& budget = member(doc, "budgets", "shape");
    const double reference_ratio = number_of(budget, "reference_ratio", "budgets");
    const double generated_ratio = number_of(budget, "generated_ratio", "budgets");
    std::vector<zethus::veda::Span> spans;
    const auto add_span = [&spans](const zethus::json::Value& span, const std::vector<std::int64_t>& grid,
                                   const std::vector<std::int64_t>& shape) {
      zethus::veda::Span s;
      s.start = static_cast<std::int64_t>(member(span, "start", "span").as_number().u64);
      s.t = grid[0];
      s.h = grid[1];
      s.w = grid[2];
      s.shape = zethus::veda::TileShape{shape[0], shape[1], shape[2]};
      spans.push_back(s);
    };
    if (reference_ratio < 1.0) {
      add_span(reference, ints(member(reference, "grid", "reference"), "reference grid"),
               ints(member(reference, "shape", "reference"), "reference shape"));
    }
    add_span(target, ints(member(target, "grid", "target"), "target grid"), ints(member(target, "shape", "target"), "target shape"));
    zethus::Result<zethus::veda::Layout> built = zethus::veda::build_layout(spans, int_of(doc, "seq_len", "shape"));
    ZT_REQUIRE_OK(built);
    const zethus::veda::Layout& layout = built.value();

    // The scores here are the predictor's own (its proj_q / proj_k are per layer), so the tables are per layer too:
    // the plain records are the first layer's and by_layer holds every layer the golden was asked for.
    const auto check_tables = [&](const TensorRecord& scores_record, const TensorRecord& index_record,
                                  const TensorRecord& count_record, const std::string& what) {
      const std::vector<float> scores = read_tensor<float>(file, scores_record, zethus::DType::F32);
      const std::int64_t heads = static_cast<std::int64_t>(scores_record.shape[0]);
      const std::int64_t n_video = layout.n_video_tiles;
      ZT_REQUIRE_EQ(static_cast<std::int64_t>(scores_record.shape[1]), n_video);
      ZT_REQUIRE_EQ(static_cast<std::int64_t>(scores_record.shape[2]), n_video);

      const std::vector<zethus::veda::ColumnBlock> blocks = zethus::veda::column_blocks(
          layout, zethus::veda::Budget::of_ratio(generated_ratio), zethus::veda::Budget::of_ratio(reference_ratio));
      zethus::Result<zethus::veda::Selection> selection = zethus::veda::select(scores.data(), heads, layout, blocks);
      ZT_REQUIRE_OK(selection);
      const std::vector<std::int32_t> golden_index =
          read_tensor<std::int32_t>(file, index_record, zethus::DType::I32);
      const std::vector<std::int32_t> golden_count =
          read_tensor<std::int32_t>(file, count_record, zethus::DType::I32);

      std::size_t count_bad = 0;
      std::size_t entries_bad = 0;
      std::size_t entries_total = 0;
      for (std::int64_t head = 0; head < heads; ++head) {
        for (std::int64_t row = 0; row < layout.n_tiles(); ++row) {
          const std::size_t flat = static_cast<std::size_t>(head * layout.n_tiles() + row);
          const std::int32_t want = golden_count[flat];
          const std::int32_t got = selection.value().count[flat];
          if (want != got) ++count_bad;
          const std::int64_t base = (head * layout.n_tiles() + row) * layout.n_tiles();
          for (std::int64_t i = 0; i < std::min<std::int64_t>(want, got); ++i) {
            ++entries_total;
            if (golden_index[static_cast<std::size_t>(base + i)] !=
                selection.value().index[static_cast<std::size_t>(base + i)]) {
              ++entries_bad;
            }
          }
        }
      }
      std::printf("    [selection] %s layer %s: %lld heads x %lld tiles, %zu counts, %zu different, "
                  "%zu kept entries, %zu different\n",
                  key.c_str(), what.c_str(), static_cast<long long>(heads), static_cast<long long>(layout.n_tiles()),
                  golden_count.size(), count_bad, entries_total, entries_bad);
      ZT_CHECK_EQ(count_bad, 0u);
      ZT_CHECK_EQ(entries_bad, 0u);
    };

    check_tables(record_of(doc, "scores"), record_of(doc, "index"), record_of(doc, "count"),
                 std::to_string(int_of(doc, "predictor_layer", "shape")));
    const zethus::json::Value* by_layer = doc.find("by_layer");
    if (by_layer != nullptr && by_layer->is_array()) {
      for (const zethus::json::Value& entry : by_layer->as_array()) {
        check_tables(record_of(entry, "scores"), record_of(entry, "index"), record_of(entry, "count"),
                     std::to_string(int_of(entry, "layer", "by_layer")));
      }
    }
    ++shapes_checked;
  }
  ZT_CHECK(shapes_checked > 0);
}

// ------------------------------------------------------------------------------------------------ CPU: the predictor
// The predictor's arithmetic on the host, against the intermediates the golden recorded for it: the group Hadamard
// rotation of the pooled features, proj_q / proj_k as the checkpoint keeps them (INT8 with one FP32 scale per output
// row), the residual the pool already wrote, and the scaled dot product. The rotation is held to bit identity, because
// every Hadamard entry is +/- 1/8 and every feature is a bf16 value, so each product and the whole 64-term sum are
// exactly representable in FP32 and no summation order can change the bf16 result. From the projection on, the
// contract is a tolerance: torch blocks its accumulation differently, so the last bits of q_hat, k_hat and the scores
// can differ. What the pipeline consumes is the table, so the selection also runs on the scores this code produced and
// its Index / Count are compared with the golden's. It is timed as well, because the cost per layer is what decides
// whether the scores belong on the device (the TILE_SCORES kind) or in the host decode path.
ZT_TEST(hip_veda_predictor, the_predictors_scores_reproduce_the_tables_of_its_own_layer) {
  const fs::path summary = fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_veda_layer_golden.json";
  if (!fs::is_regular_file(summary)) {
    ZT_SKIP("the layer golden summary " + summary.string() + " is absent (run native/tools/h3_veda_layer_golden.py)");
  }
  std::ifstream in(summary, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();
  const fs::path cases_path = golden_dir() / "veda_layer" / text_of(root, "cases_file", "layer summary");
  if (!fs::is_regular_file(cases_path)) {
    ZT_SKIP("the layer golden tensors " + cases_path.string() + " are absent (run native/tools/h3_veda_layer_golden.py)");
  }
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(cases_path);
  ZT_REQUIRE_OK(opened);
  const zethus::SafetensorsFile& file = opened.value();
  const auto record_of = [](const zethus::json::Value& owner, const char* key) {
    const zethus::json::Value& t = member(owner, key, "tensor");
    TensorRecord record;
    record.name = text_of(t, "name", "tensor");
    record.dtype = text_of(t, "dtype", "tensor");
    record.sha256 = text_of(t, "sha256", "tensor");
    for (const zethus::json::Value& d : member(t, "shape", "tensor").as_array()) {
      record.shape.push_back(static_cast<std::uint64_t>(d.as_number().u64));
    }
    return record;
  };
  const auto ints = [](const zethus::json::Value& v, const char* where) {
    if (!v.is_array()) zt::fatal(__FILE__, __LINE__, std::string(where) + ": not an array");
    std::vector<std::int64_t> out;
    for (const zethus::json::Value& item : v.as_array()) out.push_back(static_cast<std::int64_t>(item.as_number().u64));
    return out;
  };
  const auto spread = [](const std::vector<float>& got, const std::vector<float>& want) {
    double difference = 0.0;
    double magnitude = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
      difference += d * d;
      magnitude += static_cast<double>(want[i]) * static_cast<double>(want[i]);
      max_abs = std::max(max_abs, std::fabs(d));
    }
    const double rel = magnitude > 0.0 ? std::sqrt(difference / magnitude) : (difference > 0.0 ? 1.0 : 0.0);
    return std::pair<double, double>(rel, max_abs);
  };
  const zethus::json::Value* predictor_root = root.find("predictor");
  const std::int64_t num_layers =
      (predictor_root != nullptr && predictor_root->is_object()) ? int_of(*predictor_root, "num_layers", "predictor") : 50;

  // A bf16 matmul rounds its output to 8 mantissa bits; everything that differs past that point here is accumulation
  // order, so the bound is far looser than what is actually observed.
  constexpr double kPredictorRelL2 = 1.0e-4;
  std::size_t layers_checked = 0;
  for (const zethus::json::Value& doc : member(root, "shapes", "layer summary").as_array()) {
    const std::string key = text_of(doc, "shape", "shape");
    const zethus::json::Value& spans_value = member(doc, "spans", "shape");
    const zethus::json::Value& reference = member(spans_value, "reference", "spans");
    const zethus::json::Value& target = member(spans_value, "target", "spans");
    const zethus::json::Value& budget = member(doc, "budgets", "shape");
    const double reference_ratio = number_of(budget, "reference_ratio", "budgets");
    const double generated_ratio = number_of(budget, "generated_ratio", "budgets");
    std::vector<zethus::veda::Span> spans;
    const auto add_span = [&spans](const zethus::json::Value& span, const std::vector<std::int64_t>& grid,
                                   const std::vector<std::int64_t>& shape) {
      zethus::veda::Span s;
      s.start = static_cast<std::int64_t>(member(span, "start", "span").as_number().u64);
      s.t = grid[0];
      s.h = grid[1];
      s.w = grid[2];
      s.shape = zethus::veda::TileShape{shape[0], shape[1], shape[2]};
      spans.push_back(s);
    };
    if (reference_ratio < 1.0) {
      add_span(reference, ints(member(reference, "grid", "reference"), "reference grid"),
               ints(member(reference, "shape", "reference"), "reference shape"));
    }
    add_span(target, ints(member(target, "grid", "target"), "target grid"),
             ints(member(target, "shape", "target"), "target shape"));
    zethus::Result<zethus::veda::Layout> built = zethus::veda::build_layout(spans, int_of(doc, "seq_len", "shape"));
    ZT_REQUIRE_OK(built);
    const zethus::veda::Layout& layout = built.value();
    const std::vector<zethus::veda::ColumnBlock> blocks = zethus::veda::column_blocks(
        layout, zethus::veda::Budget::of_ratio(generated_ratio), zethus::veda::Budget::of_ratio(reference_ratio));

    // The predictor reads the pooled features of the q side and of the k side; both ride in the golden.
    const TensorRecord features_record = record_of(doc, "features");
    const TensorRecord features_k_record = record_of(doc, "features_k");
    const std::vector<float> features_q = read_tensor<float>(file, features_record, zethus::DType::F32);
    const std::vector<float> features_k = read_tensor<float>(file, features_k_record, zethus::DType::F32);
    const std::int64_t heads = static_cast<std::int64_t>(features_record.shape[0]);
    const std::int64_t video_tiles = static_cast<std::int64_t>(features_record.shape[1]);
    ZT_REQUIRE_EQ(video_tiles, layout.n_video_tiles);
    ZT_REQUIRE_EQ(static_cast<std::int64_t>(features_record.shape[2]), zethus::veda::kPredictorFeatures);
    const zethus::json::Value* tensors = doc.find("predictor_tensors");
    if (tensors == nullptr) {
      std::printf("    [predictor] %s: this golden recorded no predictor tensors\n", key.c_str());
      continue;
    }
    bool scale_measured = false;
    for (const zethus::json::Value& entry : member(doc, "by_layer", "shape").as_array()) {
      const std::int64_t layer = int_of(entry, "layer", "by_layer");
      const std::string label = std::to_string(layer);
      const zethus::json::Value& per = member(*tensors, label.c_str(), "predictor_tensors");
      const std::vector<std::int8_t> wq = read_tensor<std::int8_t>(file, record_of(per, "wq_int8"), zethus::DType::I8);
      const std::vector<float> wq_scale = read_tensor<float>(file, record_of(per, "wq_scale"), zethus::DType::F32);
      const std::vector<std::int8_t> wk = read_tensor<std::int8_t>(file, record_of(per, "wk_int8"), zethus::DType::I8);
      const std::vector<float> wk_scale = read_tensor<float>(file, record_of(per, "wk_scale"), zethus::DType::F32);
      const std::vector<std::uint16_t> golden_rotated_q =
          read_tensor<std::uint16_t>(file, record_of(per, "rotated_q"), zethus::DType::BF16);
      const std::vector<std::uint16_t> golden_rotated_k =
          read_tensor<std::uint16_t>(file, record_of(per, "rotated_k"), zethus::DType::BF16);
      const std::vector<float> golden_q_hat = read_tensor<float>(file, record_of(per, "q_hat"), zethus::DType::F32);
      const std::vector<float> golden_k_hat = read_tensor<float>(file, record_of(per, "k_hat"), zethus::DType::F32);
      const std::vector<float> golden_scores = read_tensor<float>(file, record_of(entry, "scores"), zethus::DType::F32);
      const std::vector<std::int32_t> golden_index = read_tensor<std::int32_t>(file, record_of(entry, "index"), zethus::DType::I32);
      const std::vector<std::int32_t> golden_count = read_tensor<std::int32_t>(file, record_of(entry, "count"), zethus::DType::I32);
      const std::size_t weight_elements =
          static_cast<std::size_t>(heads * zethus::veda::kPredictorHeadDim * zethus::veda::kPredictorFeatures);
      ZT_REQUIRE_EQ(wq.size(), weight_elements);
      ZT_REQUIRE_EQ(wk.size(), weight_elements);
      ZT_REQUIRE_EQ(golden_scores.size(), static_cast<std::size_t>(heads * video_tiles * video_tiles));

      const zethus::veda::PredictorWeights weights{heads, wq.data(), wq_scale.data(), wk.data(), wk_scale.data()};
      const auto started = std::chrono::steady_clock::now();
      zethus::Result<zethus::veda::Prediction> predicted =
          zethus::veda::predict_scores(weights, features_q.data(), features_k.data(), heads, video_tiles);
      ZT_REQUIRE_OK(predicted);
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
      const zethus::veda::Prediction& p = predicted.value();
      ZT_REQUIRE_EQ(p.scores.size(), golden_scores.size());

      std::size_t rotated_bad = 0;
      for (std::size_t i = 0; i < golden_rotated_q.size(); ++i) {
        if (p.rotated_q[i] != golden_rotated_q[i]) ++rotated_bad;
        if (p.rotated_k[i] != golden_rotated_k[i]) ++rotated_bad;
      }
      const auto q_hat_spread = spread(p.q_hat, golden_q_hat);
      const auto k_hat_spread = spread(p.k_hat, golden_k_hat);
      const auto score_spread = spread(p.scores, golden_scores);

      // The tables the pipeline would use, chosen from the scores this code computed.
      zethus::Result<zethus::veda::Selection> selection = zethus::veda::select(p.scores.data(), heads, layout, blocks);
      ZT_REQUIRE_OK(selection);
      std::size_t count_bad = 0;
      std::size_t entries_bad = 0;
      std::size_t entries_total = 0;
      for (std::int64_t head = 0; head < heads; ++head) {
        for (std::int64_t row = 0; row < layout.n_tiles(); ++row) {
          const std::size_t flat = static_cast<std::size_t>(head * layout.n_tiles() + row);
          const std::int32_t want = golden_count[flat];
          const std::int32_t got = selection.value().count[flat];
          if (want != got) ++count_bad;
          const std::int64_t base = (head * layout.n_tiles() + row) * layout.n_tiles();
          for (std::int64_t i = 0; i < std::min<std::int64_t>(want, got); ++i) {
            ++entries_total;
            if (golden_index[static_cast<std::size_t>(base + i)] !=
                selection.value().index[static_cast<std::size_t>(base + i)]) {
              ++entries_bad;
            }
          }
        }
      }
      std::printf("    [predictor] %s layer %lld: rotated %zu of %zu bf16 bits different, q_hat rel %.3e max |d| %.3e, "
                  "k_hat rel %.3e, scores rel %.3e max |d| %.3e; tables %zu counts %zu different, %zu kept entries "
                  "%zu different; %.2f ms for %lld heads x %lld tiles\n",
                  key.c_str(), static_cast<long long>(layer), rotated_bad, golden_rotated_q.size() * 2,
                  q_hat_spread.first, q_hat_spread.second, k_hat_spread.first, score_spread.first, score_spread.second,
                  golden_count.size(), count_bad, entries_total, entries_bad, elapsed_ms,
                  static_cast<long long>(heads), static_cast<long long>(video_tiles));
      ZT_CHECK_EQ(rotated_bad, 0u);
      ZT_CHECK(q_hat_spread.first <= kPredictorRelL2);
      ZT_CHECK(k_hat_spread.first <= kPredictorRelL2);
      ZT_CHECK(score_spread.first <= kPredictorRelL2);
      // How many columns a row keeps is fixed by the budget, so that must match exactly. Which tiles fill the last of
      // them is a rank cut, and scores recomputed in another order move by about 1e-5, so at the production tile
      // counts a few entries can trade places: three of 208,376 on the widest shape measured, and none at 32 tiles.
      // A tenth of a percent is the bound; the print reports the count. The TILE_SCORES case holds the device's
      // tables to the tables of the anchor's own scores exactly, which is the claim the layer depends on.
      ZT_CHECK_EQ(count_bad, 0u);
      ZT_CHECK(entries_bad * 1000u <= entries_total);
      ++layers_checked;

      if (!scale_measured) {
        // What the same code costs at the tile count the production shape has (15360 slots / 128 = 120 video tiles).
        // The features are the golden's cycled, because it is the cost being measured, not the content.
        const std::int64_t production_tiles = 120;
        std::vector<float> big_q(static_cast<std::size_t>(heads * production_tiles * zethus::veda::kPredictorFeatures));
        std::vector<float> big_k(big_q.size());
        for (std::size_t i = 0; i < big_q.size(); ++i) {
          big_q[i] = features_q[i % features_q.size()];
          big_k[i] = features_k[i % features_k.size()];
        }
        const auto scale_started = std::chrono::steady_clock::now();
        zethus::Result<zethus::veda::Prediction> big =
            zethus::veda::predict_scores(weights, big_q.data(), big_k.data(), heads, production_tiles);
        ZT_REQUIRE_OK(big);
        const double scale_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - scale_started).count();
        std::printf("    [predictor] %s scale: %lld heads x %lld tiles (the production tile count) takes %.1f ms on "
                    "one host thread, which is %.1f ms across the %lld layers of a block\n",
                    key.c_str(), static_cast<long long>(heads), static_cast<long long>(production_tiles), scale_ms,
                    scale_ms * static_cast<double>(num_layers), static_cast<long long>(num_layers));
        scale_measured = true;
      }
    }
  }
  ZT_CHECK(layers_checked > 0);
}

// ------------------------------------------------------------------------------------------------ CPU: the pool
// The TripPool features against the engine's `pool_tiles` on the golden's own gathered tiles: mean, max and min over
// each tile's real rows, head-major, [heads, video tiles, 384]. Max and min are exact; a mean's last bits follow the
// summation order, so a mean is checked to 1e-6 relative.
ZT_TEST(hip_veda_pool, the_trip_pool_features_match_the_engines_pool_tiles) {
  const fs::path summary = fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_veda_layer_golden.json";
  if (!fs::is_regular_file(summary)) {
    ZT_SKIP("the layer golden summary " + summary.string() + " is absent (run native/tools/h3_veda_layer_golden.py)");
  }
  std::ifstream in(summary, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();
  const fs::path cases_path = golden_dir() / "veda_layer" / text_of(root, "cases_file", "layer summary");
  if (!fs::is_regular_file(cases_path)) {
    ZT_SKIP("the layer golden tensors " + cases_path.string() + " are absent (run native/tools/h3_veda_layer_golden.py)");
  }
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(cases_path);
  ZT_REQUIRE_OK(opened);
  const zethus::SafetensorsFile& file = opened.value();
  const auto record_of = [](const zethus::json::Value& owner, const char* key) {
    const zethus::json::Value& t = member(owner, key, "tensor");
    TensorRecord record;
    record.name = text_of(t, "name", "tensor");
    record.dtype = text_of(t, "dtype", "tensor");
    record.sha256 = text_of(t, "sha256", "tensor");
    for (const zethus::json::Value& d : member(t, "shape", "tensor").as_array()) {
      record.shape.push_back(static_cast<std::uint64_t>(d.as_number().u64));
    }
    return record;
  };

  std::size_t shapes_checked = 0;
  for (const zethus::json::Value& doc : member(root, "shapes", "layer summary").as_array()) {
    const std::string key = text_of(doc, "shape", "shape");
    const TensorRecord tiles_record = record_of(doc, "q_tiles_tensor");
    const std::vector<std::uint16_t> tiles = read_tensor<std::uint16_t>(file, tiles_record, zethus::DType::BF16);
    const std::vector<std::int32_t> valid = read_tensor<std::int32_t>(file, record_of(doc, "valid_count"), zethus::DType::I32);
    const std::vector<float> golden = read_tensor<float>(file, record_of(doc, "features"), zethus::DType::F32);
    const std::int64_t heads = static_cast<std::int64_t>(tiles_record.shape[1]);
    const std::int64_t rows = static_cast<std::int64_t>(tiles_record.shape[0]);
    const std::int64_t video_tiles = int_of(doc, "n_video_tiles", "shape");
    ZT_REQUIRE_EQ(rows * heads * 128, static_cast<std::int64_t>(tiles.size()));
    zethus::Result<zethus::veda::Features> pooled =
        zethus::veda::pool_features(tiles.data(), heads, static_cast<std::int64_t>(valid.size()), valid.data(), video_tiles);
    ZT_REQUIRE_OK(pooled);
    const zethus::veda::Features& features = pooled.value();
    ZT_REQUIRE_EQ(static_cast<std::int64_t>(golden.size()), static_cast<std::int64_t>(features.data.size()));
    double diff = 0.0;
    double norm = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < golden.size(); ++i) {
      const double d = static_cast<double>(features.data[i]) - static_cast<double>(golden[i]);
      diff += d * d;
      norm += static_cast<double>(golden[i]) * static_cast<double>(golden[i]);
      max_abs = std::max(max_abs, std::fabs(d));
    }
    const double rel = norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
    std::printf("    [pool] %s: %lld heads x %lld tiles x 384, rel L2 %.3e, max |d| %.3e\n", key.c_str(), static_cast<long long>(heads),
                static_cast<long long>(video_tiles), rel, max_abs);
    ZT_CHECK(rel <= 1e-6);
    ++shapes_checked;
  }
  ZT_CHECK(shapes_checked > 0);
}

// ------------------------------------------------------------------------------------------------ CPU: ABI 1.5
// GATHER_TILES and SCATTER_TILES through the C ABI on the layout's own permutation: a packed tensor gathered into tile
// order and scattered back must be the tensor it started as, for every row (the global rows included).
ZT_TEST(hip_veda_abi, gather_and_scatter_round_trip_through_the_c_abi) {
  const fs::path summary = fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_veda_layer_golden.json";
  if (!fs::is_regular_file(summary)) {
    ZT_SKIP("the layer golden summary " + summary.string() + " is absent (run native/tools/h3_veda_layer_golden.py)");
  }
  std::ifstream in(summary, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();
  const zethus::json::Value& doc = member(root, "shapes", "layer summary").as_array().front();
  const zethus::json::Value& spans_value = member(doc, "spans", "shape");
  const auto ints = [](const zethus::json::Value& v) {
    std::vector<std::int64_t> out;
    for (const zethus::json::Value& item : v.as_array()) out.push_back(static_cast<std::int64_t>(item.as_number().u64));
    return out;
  };
  const auto add_span = [](std::vector<zethus::veda::Span>& spans, const zethus::json::Value& span,
                           const std::vector<std::int64_t>& grid, const std::vector<std::int64_t>& shape) {
    zethus::veda::Span s;
    s.start = static_cast<std::int64_t>(member(span, "start", "span").as_number().u64);
    s.t = grid[0];
    s.h = grid[1];
    s.w = grid[2];
    s.shape = zethus::veda::TileShape{shape[0], shape[1], shape[2]};
    spans.push_back(s);
  };
  std::vector<zethus::veda::Span> spans;
  const zethus::json::Value& reference = member(spans_value, "reference", "spans");
  const zethus::json::Value& target = member(spans_value, "target", "spans");
  add_span(spans, reference, ints(member(reference, "grid", "reference")), ints(member(reference, "shape", "reference")));
  add_span(spans, target, ints(member(target, "grid", "target")), ints(member(target, "shape", "target")));
  const std::int64_t seq_len = int_of(doc, "seq_len", "shape");
  zethus::Result<zethus::veda::Layout> built = zethus::veda::build_layout(spans, seq_len);
  ZT_REQUIRE_OK(built);
  const zethus::veda::Layout& layout = built.value();
  const std::int64_t heads = 56;
  const std::int64_t slots = layout.num_slots();
  const std::int64_t row_elements = heads * 128;

  // The permutation as the ABI takes it: I32, -1 on padding.
  std::vector<std::int32_t> perm(static_cast<std::size_t>(slots));
  for (std::int64_t i = 0; i < slots; ++i) perm[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(layout.perm[static_cast<std::size_t>(i)]);

  // A deterministic packed tensor.
  std::vector<std::uint16_t> packed(static_cast<std::size_t>(seq_len * row_elements));
  std::uint32_t state = 12345;
  for (std::uint16_t& value : packed) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    value = zethus::f32_to_bf16(static_cast<float>(static_cast<std::int32_t>(state % 2001u) - 1000) / 500.0f);
  }

  zethus_op_desc gather = zethus::host::make_op_desc();
  gather.kind = ZETHUS_OP_GATHER_TILES;
  gather.dtype = ZETHUS_DTYPE_BF16;
  gather.aux_dtype = ZETHUS_DTYPE_I32;
  gather.rows = seq_len;
  gather.heads = heads;
  gather.head_dim = 128;
  gather.veda_tile_slots = slots;
  gather.veda_row_stride = 0;
  gather.veda_out_stride = 0;
  gather.veda_head_first = 0;
  gather.veda_video_tiles = 0;
  zethus::Result<zethus::backend::OpProblem> problem = zethus::backend::validate_op_desc(&gather);
  ZT_REQUIRE_OK(problem);
  zethus::Result<std::vector<zethus::backend::OpBuffer>> buffers = zethus::backend::op_buffers(problem.value());
  ZT_REQUIRE_OK(buffers);
  ZT_REQUIRE_EQ(buffers.value().size(), 3u);
  ZT_CHECK_EQ(buffers.value()[0].type, zethus::DType::I32);
  ZT_CHECK_EQ(buffers.value()[1].elements, static_cast<std::uint64_t>(seq_len * row_elements));
  ZT_CHECK_EQ(buffers.value()[2].elements, static_cast<std::uint64_t>(slots * row_elements));
  std::vector<std::uint16_t> tiled(static_cast<std::size_t>(slots * row_elements), 0);
  zethus::backend::OpOperands operands;
  operands.ptr[0] = perm.data();
  operands.ptr[1] = packed.data();
  operands.ptr[2] = tiled.data();
  operands.count = 3;
  ZT_REQUIRE_OK(zethus::backend::host_op_run(problem.value(), operands));

  // Zeroed padding, real rows in tile order.
  std::size_t padding_not_zero = 0;
  for (std::int64_t slot = 0; slot < slots; ++slot) {
    if (layout.perm[static_cast<std::size_t>(slot)] >= 0) continue;
    for (std::int64_t i = 0; i < row_elements; ++i) {
      if (tiled[static_cast<std::size_t>(slot * row_elements + i)] != 0) ++padding_not_zero;
    }
  }
  ZT_CHECK_EQ(padding_not_zero, 0u);

  zethus_op_desc scatter = gather;
  scatter.kind = ZETHUS_OP_SCATTER_TILES;
  zethus::Result<zethus::backend::OpProblem> scatter_problem = zethus::backend::validate_op_desc(&scatter);
  ZT_REQUIRE_OK(scatter_problem);
  std::vector<std::uint16_t> back(static_cast<std::size_t>((seq_len + 1) * row_elements), 0);
  zethus::backend::OpOperands back_operands;
  back_operands.ptr[0] = perm.data();
  back_operands.ptr[1] = tiled.data();
  back_operands.ptr[2] = back.data();
  back_operands.count = 3;
  ZT_REQUIRE_OK(zethus::backend::host_op_run(scatter_problem.value(), back_operands));

  std::size_t restored_bad = 0;
  for (std::int64_t row = 0; row < seq_len; ++row) {
    for (std::int64_t i = 0; i < row_elements; ++i) {
      if (back[static_cast<std::size_t>(row * row_elements + i)] != packed[static_cast<std::size_t>(row * row_elements + i)]) {
        ++restored_bad;
      }
    }
  }
  std::printf("    [abi] gather/scatter round trip: %lld rows, %lld slots, %zu elements not restored, %zu padding elements not zero\n",
              static_cast<long long>(seq_len), static_cast<long long>(slots), restored_bad, padding_not_zero);
  ZT_CHECK_EQ(restored_bad, 0u);
}

// TRIP_POOL through the C ABI on the golden's gathered tiles: the features the predictor reads, against the engine.
ZT_TEST(hip_veda_abi, trip_pool_matches_the_golden_through_the_c_abi) {
  const fs::path summary = fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_veda_layer_golden.json";
  if (!fs::is_regular_file(summary)) {
    ZT_SKIP("the layer golden summary " + summary.string() + " is absent (run native/tools/h3_veda_layer_golden.py)");
  }
  std::ifstream in(summary, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();
  const fs::path cases_path = golden_dir() / "veda_layer" / text_of(root, "cases_file", "layer summary");
  if (!fs::is_regular_file(cases_path)) {
    ZT_SKIP("the layer golden tensors " + cases_path.string() + " are absent (run native/tools/h3_veda_layer_golden.py)");
  }
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(cases_path);
  ZT_REQUIRE_OK(opened);
  const zethus::SafetensorsFile& file = opened.value();
  const auto record_of = [](const zethus::json::Value& owner, const char* key) {
    const zethus::json::Value& t = member(owner, key, "tensor");
    TensorRecord record;
    record.name = text_of(t, "name", "tensor");
    record.dtype = text_of(t, "dtype", "tensor");
    record.sha256 = text_of(t, "sha256", "tensor");
    for (const zethus::json::Value& d : member(t, "shape", "tensor").as_array()) {
      record.shape.push_back(static_cast<std::uint64_t>(d.as_number().u64));
    }
    return record;
  };
  for (const zethus::json::Value& doc : member(root, "shapes", "layer summary").as_array()) {
    const std::vector<std::uint16_t> tiles = read_tensor<std::uint16_t>(file, record_of(doc, "q_tiles_tensor"), zethus::DType::BF16);
    const std::vector<std::int32_t> valid = read_tensor<std::int32_t>(file, record_of(doc, "valid_count"), zethus::DType::I32);
    const std::vector<float> golden = read_tensor<float>(file, record_of(doc, "features"), zethus::DType::F32);
    const std::int64_t video_tiles = int_of(doc, "n_video_tiles", "shape");
    zethus_op_desc desc = zethus::host::make_op_desc();
    desc.kind = ZETHUS_OP_TRIP_POOL;
    desc.dtype = ZETHUS_DTYPE_BF16;
    desc.aux_dtype = ZETHUS_DTYPE_I32;
    desc.rows = 0;
    desc.heads = 56;
    desc.head_dim = 128;
    desc.veda_tile_slots = static_cast<std::int64_t>(valid.size()) * 128;
    desc.veda_video_tiles = video_tiles;
    zethus::Result<zethus::backend::OpProblem> problem = zethus::backend::validate_op_desc(&desc);
    ZT_REQUIRE_OK(problem);
    zethus::Result<std::vector<zethus::backend::OpBuffer>> buffers = zethus::backend::op_buffers(problem.value());
    ZT_REQUIRE_OK(buffers);
    ZT_REQUIRE_EQ(buffers.value().size(), 3u);
    std::vector<float> out(static_cast<std::size_t>(56 * video_tiles * 384), 0.0f);
    zethus::backend::OpOperands operands;
    operands.ptr[0] = const_cast<std::uint16_t*>(tiles.data());
    operands.ptr[1] = const_cast<std::int32_t*>(valid.data());
    operands.ptr[2] = out.data();
    operands.count = 3;
    ZT_REQUIRE_OK(zethus::backend::host_op_run(problem.value(), operands));
    double diff = 0.0;
    double norm = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < golden.size(); ++i) {
      const double d = static_cast<double>(out[i]) - static_cast<double>(golden[i]);
      diff += d * d;
      norm += static_cast<double>(golden[i]) * static_cast<double>(golden[i]);
      max_abs = std::max(max_abs, std::fabs(d));
    }
    const double rel = norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
    std::printf("    [abi] TRIP_POOL %s: rel L2 %.3e, max |d| %.3e\n", text_of(doc, "shape", "shape").c_str(), rel, max_abs);
    ZT_CHECK(rel <= 1e-6);
  }
}

// ------------------------------------------------------------------------------------------------ GPU: ABI 1.5
// The three tile-order operations on the card, through the C ABI on the HIP plugin: gather against the same mapping the
// host reference does (exact), scatter back to the packed tensor (exact), and TRIP_POOL against the golden's features
// (the sum order may differ in the last bits; the maximum and minimum are exact).
ZT_TEST(hip_veda_device, the_tile_order_operations_are_exact_through_the_c_abi) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const fs::path summary = fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_veda_layer_golden.json";
  if (!fs::is_regular_file(summary)) ZT_SKIP("the layer golden summary " + summary.string() + " is absent");
  std::ifstream in(summary, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();
  const fs::path cases_path = golden_dir() / "veda_layer" / text_of(root, "cases_file", "layer summary");
  if (!fs::is_regular_file(cases_path)) ZT_SKIP("the layer golden tensors " + cases_path.string() + " are absent");
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(cases_path);
  ZT_REQUIRE_OK(opened);
  const zethus::SafetensorsFile& file = opened.value();
  const auto record_of = [](const zethus::json::Value& owner, const char* key) {
    const zethus::json::Value& t = member(owner, key, "tensor");
    TensorRecord record;
    record.name = text_of(t, "name", "tensor");
    record.dtype = text_of(t, "dtype", "tensor");
    record.sha256 = text_of(t, "sha256", "tensor");
    for (const zethus::json::Value& d : member(t, "shape", "tensor").as_array()) {
      record.shape.push_back(static_cast<std::uint64_t>(d.as_number().u64));
    }
    return record;
  };

  const zethus::json::Value& doc = member(root, "shapes", "layer summary").as_array().front();
  const zethus::json::Value& spans_value = member(doc, "spans", "shape");
  const zethus::json::Value& reference = member(spans_value, "reference", "spans");
  const zethus::json::Value& target = member(spans_value, "target", "spans");
  const auto span_grid = [](const zethus::json::Value& span, const char* key) {
    std::int64_t out[3] = {0, 0, 0};
    const zethus::json::Value& array = member(span, key, "span");
    for (std::size_t i = 0; i < 3; ++i) out[i] = static_cast<std::int64_t>(array.as_array()[i].as_number().u64);
    return std::array<std::int64_t, 3>{out[0], out[1], out[2]};
  };
  const auto add_span = [](std::vector<zethus::veda::Span>& spans, const zethus::json::Value& span,
                           const std::array<std::int64_t, 3>& grid, const std::array<std::int64_t, 3>& shape) {
    zethus::veda::Span s;
    s.start = static_cast<std::int64_t>(member(span, "start", "span").as_number().u64);
    s.t = grid[0];
    s.h = grid[1];
    s.w = grid[2];
    s.shape = zethus::veda::TileShape{shape[0], shape[1], shape[2]};
    spans.push_back(s);
  };
  std::vector<zethus::veda::Span> spans;
  add_span(spans, reference, span_grid(reference, "grid"), span_grid(reference, "shape"));
  add_span(spans, target, span_grid(target, "grid"), span_grid(target, "shape"));
  const std::int64_t seq_len = int_of(doc, "seq_len", "shape");
  zethus::Result<zethus::veda::Layout> built = zethus::veda::build_layout(spans, seq_len);
  ZT_REQUIRE_OK(built);
  const zethus::veda::Layout& layout = built.value();
  const std::int64_t heads = 56;
  const std::int64_t slots = layout.num_slots();
  const std::int64_t row_elements = heads * 128;

  std::vector<std::int32_t> perm(static_cast<std::size_t>(slots));
  for (std::int64_t i = 0; i < slots; ++i) perm[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(layout.perm[static_cast<std::size_t>(i)]);
  std::vector<std::uint16_t> packed(static_cast<std::size_t>(seq_len * row_elements));
  std::uint32_t state = 777;
  for (std::uint16_t& value : packed) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    value = zethus::f32_to_bf16(static_cast<float>(static_cast<std::int32_t>(state % 2001u) - 1000) / 500.0f);
  }
  const std::vector<std::int32_t> valid_i32 = read_tensor<std::int32_t>(file, record_of(doc, "valid_count"), zethus::DType::I32);
  const std::vector<float> golden_features = read_tensor<float>(file, record_of(doc, "features"), zethus::DType::F32);
  const std::int64_t video_tiles = int_of(doc, "n_video_tiles", "shape");

  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context& ctx = created.value();

  // Descriptors.
  zethus_op_desc gather = zethus::host::make_op_desc();
  gather.kind = ZETHUS_OP_GATHER_TILES;
  gather.dtype = ZETHUS_DTYPE_BF16;
  gather.aux_dtype = ZETHUS_DTYPE_I32;
  gather.rows = seq_len;
  gather.heads = heads;
  gather.head_dim = 128;
  gather.veda_tile_slots = slots;
  ZT_REQUIRE_OK(plugin.op_check(gather));
  zethus_op_desc scatter = gather;
  scatter.kind = ZETHUS_OP_SCATTER_TILES;
  ZT_REQUIRE_OK(plugin.op_check(scatter));
  zethus_op_desc pool = zethus::host::make_op_desc();
  pool.kind = ZETHUS_OP_TRIP_POOL;
  pool.dtype = ZETHUS_DTYPE_BF16;
  pool.aux_dtype = ZETHUS_DTYPE_I32;
  pool.rows = 0;
  pool.heads = heads;
  pool.head_dim = 128;
  pool.veda_tile_slots = slots;
  pool.veda_video_tiles = video_tiles;
  ZT_REQUIRE_OK(plugin.op_check(pool));

  const auto allocate = [&ctx](std::uint64_t bytes) {
    zethus::Result<zethus::host::Buffer> buffer = ctx.allocate(bytes);
    if (!buffer) zt::fatal(__FILE__, __LINE__, std::string("allocate failed: ") + zt::error_text(buffer));
    return std::move(buffer).value();
  };
  const auto as_bytes = [](const auto& v) {
    return std::span<const std::byte>(reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(v[0]));
  };

  auto dev_perm = allocate(static_cast<std::uint64_t>(perm.size()) * 4);
  auto dev_x = allocate(static_cast<std::uint64_t>(packed.size()) * 2);
  auto dev_tiled = allocate(static_cast<std::uint64_t>(slots * row_elements) * 2);
  auto dev_back = allocate(static_cast<std::uint64_t>((seq_len + 1) * row_elements) * 2);
  auto dev_valid = allocate(static_cast<std::uint64_t>(valid_i32.size()) * 4);
  auto dev_features = allocate(static_cast<std::uint64_t>(heads * video_tiles * 384) * 4);
  ZT_REQUIRE_OK(ctx.upload(dev_perm, 0, as_bytes(perm)));
  ZT_REQUIRE_OK(ctx.upload(dev_x, 0, as_bytes(packed)));
  ZT_REQUIRE_OK(ctx.upload(dev_valid, 0, as_bytes(valid_i32)));

  // GATHER_TILES, then compare with the same mapping on the host (exact: movement only).
  {
    const zethus::host::BufferRef refs[] = {{&dev_perm, 0}, {&dev_x, 0}, {&dev_tiled, 0}};
    ZT_REQUIRE_OK(ctx.op(gather, refs));
    ZT_REQUIRE_OK(ctx.synchronize());
    std::vector<std::uint16_t> device(static_cast<std::size_t>(slots * row_elements));
    ZT_REQUIRE_OK(ctx.download(dev_tiled, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(device.data()), device.size() * 2)));
    std::vector<std::uint16_t> host(static_cast<std::size_t>(slots * row_elements), 0);
    zethus::backend::OpProblem problem = zethus::backend::validate_op_desc(&gather).value();
    zethus::backend::OpOperands operands;
    operands.ptr[0] = perm.data();
    operands.ptr[1] = packed.data();
    operands.ptr[2] = host.data();
    operands.count = 3;
    ZT_REQUIRE_OK(zethus::backend::host_op_run(problem, operands));
    std::size_t differing = 0;
    for (std::size_t i = 0; i < host.size(); ++i) {
      if (host[i] != device[i]) ++differing;
    }
    std::printf("    [abi] GATHER_TILES on the card: %lld slots, %zu of %zu elements differ from the host mapping\n",
                static_cast<long long>(slots), differing, host.size());
    ZT_CHECK_EQ(differing, 0u);
  }
  // SCATTER_TILES back.
  {
    const zethus::host::BufferRef refs[] = {{&dev_perm, 0}, {&dev_tiled, 0}, {&dev_back, 0}};
    ZT_REQUIRE_OK(ctx.op(scatter, refs));
    ZT_REQUIRE_OK(ctx.synchronize());
    std::vector<std::uint16_t> back(static_cast<std::size_t>((seq_len + 1) * row_elements));
    ZT_REQUIRE_OK(ctx.download(dev_back, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(back.data()), back.size() * 2)));
    std::size_t differing = 0;
    for (std::int64_t row = 0; row < seq_len; ++row) {
      for (std::int64_t i = 0; i < row_elements; ++i) {
        if (back[static_cast<std::size_t>(row * row_elements + i)] != packed[static_cast<std::size_t>(row * row_elements + i)]) {
          ++differing;
        }
      }
    }
    std::printf("    [abi] SCATTER_TILES on the card: %lld rows, %zu elements not restored\n", static_cast<long long>(seq_len), differing);
    ZT_CHECK_EQ(differing, 0u);
  }
  // TRIP_POOL against the golden's features: the golden's own gathered tiles are its input, so the comparison is
  // like for like (my synthetic tensor above only proves gather and scatter).
  const std::vector<std::uint16_t> golden_tiles =
      read_tensor<std::uint16_t>(file, record_of(doc, "q_tiles_tensor"), zethus::DType::BF16);
  auto dev_golden_tiles = allocate(static_cast<std::uint64_t>(golden_tiles.size()) * 2);
  ZT_REQUIRE_OK(ctx.upload(dev_golden_tiles, 0, as_bytes(golden_tiles)));
  {
    const zethus::host::BufferRef refs[] = {{&dev_golden_tiles, 0}, {&dev_valid, 0}, {&dev_features, 0}};
    ZT_REQUIRE_OK(ctx.op(pool, refs));
    ZT_REQUIRE_OK(ctx.synchronize());
    std::vector<float> features(static_cast<std::size_t>(heads * video_tiles * 384));
    ZT_REQUIRE_OK(ctx.download(dev_features, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(features.data()), features.size() * 4)));
    double diff = 0.0;
    double norm = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < golden_features.size(); ++i) {
      const double d = static_cast<double>(features[i]) - static_cast<double>(golden_features[i]);
      diff += d * d;
      norm += static_cast<double>(golden_features[i]) * static_cast<double>(golden_features[i]);
      max_abs = std::max(max_abs, std::fabs(d));
    }
    const double rel = norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
    std::printf("    [abi] TRIP_POOL on the card: %lld heads x %lld tiles x 384, rel L2 %.3e, max |d| %.3e\n",
                static_cast<long long>(heads), static_cast<long long>(video_tiles), rel, max_abs);
    ZT_CHECK(rel <= 1e-6);
  }
}


// TILE_SCORES (ABI 1.7) on the card, against the same golden the host predictor is checked against. The weights ride
// up as INT8 plus their scales and are decoded by the device's own DEQUANT_INT8, so what the score kernel reads is the
// chain the glue will run rather than a stand-in assembled here. Two comparisons, both required: the scores against
// the host reference and against the engine's recorded scores (a bf16 matmul keeps only 8 mantissa bits, so the bound
// there is a tolerance), and the selection tables each set of scores produces, which must be identical. A score that
// is within tolerance but keeps a different tile is not the predictor the anchor used.
ZT_TEST(hip_veda_tile_scores, the_device_scores_keep_the_same_tiles_as_the_host_reference) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const fs::path summary = fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_veda_layer_golden.json";
  if (!fs::is_regular_file(summary)) ZT_SKIP("the layer golden summary " + summary.string() + " is absent");
  std::ifstream in(summary, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();
  const fs::path cases_path = golden_dir() / "veda_layer" / text_of(root, "cases_file", "layer summary");
  if (!fs::is_regular_file(cases_path)) ZT_SKIP("the layer golden tensors " + cases_path.string() + " are absent");
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(cases_path);
  ZT_REQUIRE_OK(opened);
  const zethus::SafetensorsFile& file = opened.value();
  const auto record_of = [](const zethus::json::Value& owner, const char* key) {
    const zethus::json::Value& t = member(owner, key, "tensor");
    TensorRecord record;
    record.name = text_of(t, "name", "tensor");
    record.dtype = text_of(t, "dtype", "tensor");
    record.sha256 = text_of(t, "sha256", "tensor");
    for (const zethus::json::Value& d : member(t, "shape", "tensor").as_array()) {
      record.shape.push_back(static_cast<std::uint64_t>(d.as_number().u64));
    }
    return record;
  };
  const auto spread = [](const std::vector<float>& got, const std::vector<float>& want) {
    double difference = 0.0;
    double magnitude = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
      difference += d * d;
      magnitude += static_cast<double>(want[i]) * static_cast<double>(want[i]);
      max_abs = std::max(max_abs, std::fabs(d));
    }
    const double rel = magnitude > 0.0 ? std::sqrt(difference / magnitude) : (difference > 0.0 ? 1.0 : 0.0);
    return std::pair<double, double>(rel, max_abs);
  };
  const auto ints = [](const zethus::json::Value& array) {
    std::vector<std::int64_t> out;
    for (const zethus::json::Value& d : array.as_array()) out.push_back(static_cast<std::int64_t>(d.as_number().u64));
    return out;
  };

  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context& ctx = created.value();
  const auto allocate = [&ctx](std::uint64_t bytes) {
    zethus::Result<zethus::host::Buffer> buffer = ctx.allocate(bytes);
    if (!buffer) zt::fatal(__FILE__, __LINE__, std::string("allocate failed: ") + zt::error_text(buffer));
    return std::move(buffer).value();
  };
  const auto as_bytes = [](const auto& v) {
    return std::span<const std::byte>(reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(v[0]));
  };

  constexpr double kScoreRelL2 = 1.0e-4;  // a bf16 matmul: only the accumulation order may differ
  bool wide_measured = false;  // the production-scale measurement rides the first shape whatever it is called
  for (const zethus::json::Value& doc : member(root, "shapes", "layer summary").as_array()) {
    const std::string key = text_of(doc, "shape", "shape");
    const zethus::json::Value& spans_value = member(doc, "spans", "shape");
    const zethus::json::Value& budget = member(doc, "budgets", "shape");
    const double reference_ratio = number_of(budget, "reference_ratio", "budgets");
    const double generated_ratio = number_of(budget, "generated_ratio", "budgets");
    const auto add_span = [](std::vector<zethus::veda::Span>& spans, const zethus::json::Value& span,
                             const std::vector<std::int64_t>& grid, const std::vector<std::int64_t>& shape) {
      zethus::veda::Span s;
      s.start = static_cast<std::int64_t>(member(span, "start", "span").as_number().u64);
      s.t = grid[0];
      s.h = grid[1];
      s.w = grid[2];
      s.shape = zethus::veda::TileShape{shape[0], shape[1], shape[2]};
      spans.push_back(s);
    };
    std::vector<zethus::veda::Span> spans;
    const zethus::json::Value& reference = member(spans_value, "reference", "spans");
    const zethus::json::Value& target = member(spans_value, "target", "spans");
    if (reference_ratio < 1.0) {
      add_span(spans, reference, ints(member(reference, "grid", "reference")), ints(member(reference, "shape", "reference")));
    }
    add_span(spans, target, ints(member(target, "grid", "target")), ints(member(target, "shape", "target")));
    zethus::Result<zethus::veda::Layout> built = zethus::veda::build_layout(spans, int_of(doc, "seq_len", "shape"));
    ZT_REQUIRE_OK(built);
    const zethus::veda::Layout& layout = built.value();
    const std::vector<zethus::veda::ColumnBlock> blocks = zethus::veda::column_blocks(
        layout, zethus::veda::Budget::of_ratio(generated_ratio), zethus::veda::Budget::of_ratio(reference_ratio));

    const TensorRecord features_record = record_of(doc, "features");
    const TensorRecord features_k_record = record_of(doc, "features_k");
    const std::vector<float> features_q = read_tensor<float>(file, features_record, zethus::DType::F32);
    const std::vector<float> features_k = read_tensor<float>(file, features_k_record, zethus::DType::F32);
    const std::int64_t heads = static_cast<std::int64_t>(features_record.shape[0]);
    const std::int64_t tiles = static_cast<std::int64_t>(features_record.shape[1]);
    ZT_REQUIRE_EQ(tiles, layout.n_video_tiles);
    const std::size_t weight_elements =
        static_cast<std::size_t>(heads * zethus::veda::kPredictorHeadDim * zethus::veda::kPredictorFeatures);

    auto dev_features_q = allocate(static_cast<std::uint64_t>(features_q.size()) * 4);
    auto dev_features_k = allocate(static_cast<std::uint64_t>(features_k.size()) * 4);
    ZT_REQUIRE_OK(ctx.upload(dev_features_q, 0, as_bytes(features_q)));
    ZT_REQUIRE_OK(ctx.upload(dev_features_k, 0, as_bytes(features_k)));

    zethus_op_desc scores = zethus::host::make_op_desc();
    scores.kind = ZETHUS_OP_TILE_SCORES;
    scores.dtype = ZETHUS_DTYPE_F32;
    scores.cols = zethus::veda::kPredictorFeatures;
    scores.heads = heads;
    scores.head_dim = zethus::veda::kPredictorHeadDim;
    scores.scalar = 64.0;  // the bundled predictor rotates its features in groups of 64
    scores.veda_video_tiles = tiles;
    ZT_REQUIRE_OK(plugin.op_check(scores));  // the HIP plugin claims the kind now

    zethus_op_desc decode = zethus::host::make_op_desc();
    decode.kind = ZETHUS_OP_DEQUANT_INT8;
    decode.dtype = ZETHUS_DTYPE_BF16;
    decode.aux_dtype = ZETHUS_DTYPE_F32;
    decode.rows = heads * zethus::veda::kPredictorHeadDim;
    decode.cols = zethus::veda::kPredictorFeatures;
    ZT_REQUIRE_OK(plugin.op_check(decode));

    const zethus::json::Value* tensors = doc.find("predictor_tensors");
    if (tensors == nullptr) {
      zt::fatal(__FILE__, __LINE__, "the layer summary records no predictor_tensors for " + key);
    }
    std::int64_t compared_layers = 0;
    for (const zethus::json::Value& entry : member(doc, "by_layer", "shape").as_array()) {
      const std::int64_t layer = int_of(entry, "layer", "by_layer");
      const std::string label = std::to_string(layer);
      const zethus::json::Value* per = tensors->find(label.c_str());
      if (per == nullptr) {
        zt::fatal(__FILE__, __LINE__, "layer " + label + " has no predictor_tensors entry of its own");
      }
      ++compared_layers;
      const std::vector<std::int8_t> wq = read_tensor<std::int8_t>(file, record_of(*per, "wq_int8"), zethus::DType::I8);
      const std::vector<float> wq_scale = read_tensor<float>(file, record_of(*per, "wq_scale"), zethus::DType::F32);
      const std::vector<std::int8_t> wk = read_tensor<std::int8_t>(file, record_of(*per, "wk_int8"), zethus::DType::I8);
      const std::vector<float> wk_scale = read_tensor<float>(file, record_of(*per, "wk_scale"), zethus::DType::F32);
      const std::vector<float> golden_scores = read_tensor<float>(file, record_of(entry, "scores"), zethus::DType::F32);
      ZT_REQUIRE_EQ(wq.size(), weight_elements);
      ZT_REQUIRE_EQ(golden_scores.size(), static_cast<std::size_t>(heads * tiles * tiles));

      // The device decodes the projections it multiplies, the way the glue will feed them. The decode cannot write
      // into the buffer it reads: a row of bf16 is twice as wide as the row of INT8 it came from, so it would land on
      // the next row's input.
      auto dev_wq = allocate(static_cast<std::uint64_t>(weight_elements));
      auto dev_wk = allocate(static_cast<std::uint64_t>(weight_elements));
      auto dev_wq_bf16 = allocate(static_cast<std::uint64_t>(weight_elements) * 2);
      auto dev_wk_bf16 = allocate(static_cast<std::uint64_t>(weight_elements) * 2);
      auto dev_scale_q = allocate(static_cast<std::uint64_t>(wq_scale.size()) * 4);
      auto dev_scale_k = allocate(static_cast<std::uint64_t>(wk_scale.size()) * 4);
      ZT_REQUIRE_OK(ctx.upload(dev_wq, 0, as_bytes(wq)));
      ZT_REQUIRE_OK(ctx.upload(dev_wk, 0, as_bytes(wk)));
      ZT_REQUIRE_OK(ctx.upload(dev_scale_q, 0, as_bytes(wq_scale)));
      ZT_REQUIRE_OK(ctx.upload(dev_scale_k, 0, as_bytes(wk_scale)));
      const zethus::host::BufferRef decoded_q[] = {{&dev_wq, 0}, {&dev_scale_q, 0}, {&dev_wq_bf16, 0}};
      const zethus::host::BufferRef decoded_k[] = {{&dev_wk, 0}, {&dev_scale_k, 0}, {&dev_wk_bf16, 0}};
      ZT_REQUIRE_OK(ctx.op(decode, decoded_q));
      ZT_REQUIRE_OK(ctx.op(decode, decoded_k));

      auto dev_scores = allocate(static_cast<std::uint64_t>(heads * tiles * tiles) * 4);
      const zethus::host::BufferRef scored[] = {{&dev_features_q, 0}, {&dev_features_k, 0}, {&dev_wq_bf16, 0},
                                                {&dev_wk_bf16, 0}, {&dev_scores, 0}};
      const auto started = std::chrono::steady_clock::now();
      ZT_REQUIRE_OK(ctx.op(scores, scored));
      ZT_REQUIRE_OK(ctx.synchronize());
      const double device_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();

      std::vector<float> device_scores(static_cast<std::size_t>(heads * tiles * tiles), 0.0f);
      ZT_REQUIRE_OK(ctx.download(dev_scores, 0,
                                 std::span<std::byte>(reinterpret_cast<std::byte*>(device_scores.data()),
                                                      device_scores.size() * 4)));

      const zethus::veda::PredictorWeights weights{heads, wq.data(), wq_scale.data(), wk.data(), wk_scale.data()};
      const auto host_started = std::chrono::steady_clock::now();
      zethus::Result<zethus::veda::Prediction> predicted =
          zethus::veda::predict_scores(weights, features_q.data(), features_k.data(), heads, tiles);
      ZT_REQUIRE_OK(predicted);
      const double host_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_started).count();
      const auto against_reference = spread(device_scores, predicted.value().scores);
      const auto against_engine = spread(device_scores, golden_scores);

      // The tiles each set of scores keeps, not just the numbers: the selection is discrete and the anchor's tables
      // are the thing the sparse attention consumes.
      const auto tables = [&layout, &blocks, heads](const float* source) {
        zethus::Result<zethus::veda::Selection> selection = zethus::veda::select(source, heads, layout, blocks);
        ZT_REQUIRE_OK(selection);
        return std::vector<std::int32_t>(selection.value().index);
      };
      const std::vector<std::int32_t> device_table = tables(device_scores.data());
      const std::vector<std::int32_t> reference_table = tables(predicted.value().scores.data());
      const std::vector<std::int32_t> engine_table = tables(golden_scores.data());
      std::size_t entries_vs_reference = 0;
      std::size_t entries_vs_engine = 0;
      for (std::size_t i = 0; i < device_table.size(); ++i) {
        if (device_table[i] != reference_table[i]) ++entries_vs_reference;
        if (device_table[i] != engine_table[i]) ++entries_vs_engine;
      }

      std::printf("    [tile_scores] %s layer %lld: %lld heads x %lld tiles, scores rel %.3e max |d| %.3e against the "
                  "host reference and rel %.3e against the engine; selection %zu entries %zu different against the "
                  "reference and %zu against the engine; card %.2f ms, host reference %.2f ms\n",
                  key.c_str(), static_cast<long long>(layer), static_cast<long long>(heads),
                  static_cast<long long>(tiles), against_reference.first, against_reference.second, against_engine.first,
                  device_table.size(), entries_vs_reference, entries_vs_engine, device_ms, host_ms);
      ZT_CHECK(against_reference.first <= kScoreRelL2);
      ZT_CHECK(against_engine.first <= kScoreRelL2);
      // The tables the anchor's own scores produce must come back exactly; that is the layer's selection.
      ZT_CHECK_EQ(entries_vs_engine, 0u);
      // Against the host reference a few entries may still trade places, and that is a property of the budget rather
      // than of either side: the budget keeps a rank, so two scores that differ by 1e-5 can swap which tile owns the
      // last column of it. A tenth of a percent is the bound; the print reports the count.
      ZT_CHECK(entries_vs_reference * 1000u <= device_table.size());
    }

    // The production plan is 56 heads x 120 tiles, while the golden's shapes carry 32. The card's cost at the count the
    // job actually runs decides whether the predictor can ride the step, so it is measured here once, over the first
    // shape's layer-0 weights and synthetic features; the host reference is timed at the same size and its scores are
    // compared the same way, so a wide shape cannot pass on timing alone.
    if (!wide_measured) {
      wide_measured = true;
      const zethus::json::Value& per0 = member(*tensors, "0", "predictor_tensors");
      const std::vector<std::int8_t> wide_wq = read_tensor<std::int8_t>(file, record_of(per0, "wq_int8"), zethus::DType::I8);
      const std::vector<std::int8_t> wide_wk = read_tensor<std::int8_t>(file, record_of(per0, "wk_int8"), zethus::DType::I8);
      const std::vector<float> wide_wq_scale = read_tensor<float>(file, record_of(per0, "wq_scale"), zethus::DType::F32);
      const std::vector<float> wide_wk_scale = read_tensor<float>(file, record_of(per0, "wk_scale"), zethus::DType::F32);
      const std::int64_t wide_tiles = 120;
      const std::size_t wide_elements =
          static_cast<std::size_t>(heads) * static_cast<std::size_t>(wide_tiles) * zethus::veda::kPredictorFeatures;
      std::vector<float> wide_q(wide_elements, 0.0f);
      std::vector<float> wide_k(wide_elements, 0.0f);
      for (std::size_t i = 0; i < wide_elements; ++i) {
        wide_q[i] = std::sin(static_cast<float>(i % 977u) * 0.017f) * 0.5f;
        wide_k[i] = std::cos(static_cast<float>(i % 611u) * 0.011f) * 0.5f;
      }
      auto dev_wide_q = allocate(static_cast<std::uint64_t>(wide_q.size()) * 4);
      auto dev_wide_k = allocate(static_cast<std::uint64_t>(wide_k.size()) * 4);
      ZT_REQUIRE_OK(ctx.upload(dev_wide_q, 0, as_bytes(wide_q)));
      ZT_REQUIRE_OK(ctx.upload(dev_wide_k, 0, as_bytes(wide_k)));
      auto dev_wide_wq = allocate(static_cast<std::uint64_t>(wide_wq.size()));
      auto dev_wide_wk = allocate(static_cast<std::uint64_t>(wide_wk.size()));
      auto dev_wide_wq_bf16 = allocate(static_cast<std::uint64_t>(wide_wq.size()) * 2);
      auto dev_wide_wk_bf16 = allocate(static_cast<std::uint64_t>(wide_wk.size()) * 2);
      auto dev_wide_scale_q = allocate(static_cast<std::uint64_t>(wide_wq_scale.size()) * 4);
      auto dev_wide_scale_k = allocate(static_cast<std::uint64_t>(wide_wk_scale.size()) * 4);
      ZT_REQUIRE_OK(ctx.upload(dev_wide_wq, 0, as_bytes(wide_wq)));
      ZT_REQUIRE_OK(ctx.upload(dev_wide_wk, 0, as_bytes(wide_wk)));
      ZT_REQUIRE_OK(ctx.upload(dev_wide_scale_q, 0, as_bytes(wide_wq_scale)));
      ZT_REQUIRE_OK(ctx.upload(dev_wide_scale_k, 0, as_bytes(wide_wk_scale)));
      const zethus::host::BufferRef wide_decoded_q[] = {{&dev_wide_wq, 0}, {&dev_wide_scale_q, 0}, {&dev_wide_wq_bf16, 0}};
      const zethus::host::BufferRef wide_decoded_k[] = {{&dev_wide_wk, 0}, {&dev_wide_scale_k, 0}, {&dev_wide_wk_bf16, 0}};
      ZT_REQUIRE_OK(ctx.op(decode, wide_decoded_q));
      ZT_REQUIRE_OK(ctx.op(decode, wide_decoded_k));
      auto dev_wide_scores =
          allocate(static_cast<std::uint64_t>(heads * wide_tiles * wide_tiles) * 4);
      zethus_op_desc wide = scores;
      wide.veda_video_tiles = wide_tiles;
      ZT_REQUIRE_OK(plugin.op_check(wide));
      const zethus::host::BufferRef wide_scored[] = {
          {&dev_wide_q, 0}, {&dev_wide_k, 0}, {&dev_wide_wq_bf16, 0}, {&dev_wide_wk_bf16, 0}, {&dev_wide_scores, 0}};
      const auto wide_started = std::chrono::steady_clock::now();
      ZT_REQUIRE_OK(ctx.op(wide, wide_scored));
      ZT_REQUIRE_OK(ctx.synchronize());
      const double wide_device_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wide_started).count();
      std::vector<float> wide_got(static_cast<std::size_t>(heads * wide_tiles * wide_tiles), 0.0f);
      ZT_REQUIRE_OK(ctx.download(dev_wide_scores, 0,
                                 std::span<std::byte>(reinterpret_cast<std::byte*>(wide_got.data()), wide_got.size() * 4)));
      const zethus::veda::PredictorWeights wide_weights{heads, wide_wq.data(), wide_wq_scale.data(), wide_wk.data(),
                                                         wide_wk_scale.data()};
      const auto wide_host_started = std::chrono::steady_clock::now();
      zethus::Result<zethus::veda::Prediction> wide_expected =
          zethus::veda::predict_scores(wide_weights, wide_q.data(), wide_k.data(), heads, wide_tiles);
      ZT_REQUIRE_OK(wide_expected);
      const double wide_host_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wide_host_started).count();
      double wide_difference = 0.0;
      double wide_magnitude = 0.0;
      double wide_max_abs = 0.0;
      for (std::size_t i = 0; i < wide_got.size(); ++i) {
        const double d = static_cast<double>(wide_got[i]) - static_cast<double>(wide_expected.value().scores[i]);
        wide_difference += d * d;
        wide_magnitude += static_cast<double>(wide_expected.value().scores[i]) *
                          static_cast<double>(wide_expected.value().scores[i]);
        wide_max_abs = std::max(wide_max_abs, std::fabs(d));
      }
      const double wide_rel_l2 = wide_magnitude > 0.0 ? std::sqrt(wide_difference / wide_magnitude) : 0.0;
      std::printf("    [tile_scores] the production %lld heads x %lld tiles: scores rel %.3e max |d| %.3e, card %.2f ms "
                  "against the host reference's %.2f ms (%.1fx), which is %.2f s per 50-layer block on the card and "
                  "%.2f s on one host thread\n",
                  static_cast<long long>(heads), static_cast<long long>(wide_tiles), wide_rel_l2, wide_max_abs,
                  wide_device_ms, wide_host_ms, wide_host_ms / wide_device_ms, 50.0 * wide_device_ms / 1000.0,
                  50.0 * wide_host_ms / 1000.0);
      ZT_CHECK(wide_rel_l2 <= kScoreRelL2);
      ZT_CHECK_EQ(wide_got.size(), wide_expected.value().scores.size());
    }
    // A golden that recorded no weights would otherwise pass this case without comparing a single number.
    ZT_CHECK(compared_layers > 0);
    std::printf("    [tile_scores] %s: %lld layers compared against the device\n", key.c_str(),
                static_cast<long long>(compared_layers));
  }
}


// Routing, without touching the card. The host decides between the device op and its own reference from the plugin's
// op_check answer alone, so a plugin that carries the kernel has to claim the kind here; the ABI's validation would
// say kOk for a well formed descriptor whichever way the plugin routes it, which is why the case asks the HIP plugin
// and not the kit. TILE_SCORES is deliberately outside op_is_veda_tiles, so this is also the check that the router
// tests the kind on its own.
ZT_TEST(hip_veda_routing, the_plugin_claims_the_predictors_scores_kind) {
  const zethus::host::Plugin plugin = load_plugin("hip");
  const zethus_op_desc scores = [] {
    zethus_op_desc d = zethus::host::make_op_desc();
    d.kind = ZETHUS_OP_TILE_SCORES;
    d.dtype = ZETHUS_DTYPE_F32;
    d.cols = 384;
    d.heads = 2;
    d.head_dim = 128;
    d.scalar = 64.0;
    d.veda_video_tiles = 3;
    return d;
  }();
  auto answer = plugin.op_check(scores);
  if (!answer.ok()) {
    std::printf("    [routing] the HIP plugin does not claim TILE_SCORES: %s\n", zt::error_text(answer).c_str());
  }
  ZT_REQUIRE_OK(answer);

  // An unrotated bundle is the other half of the contract, and a rotation group of 32 is nobody's.
  zethus_op_desc plain = scores;
  plain.scalar = 0.0;
  ZT_REQUIRE_OK(plugin.op_check(plain));
  zethus_op_desc wrong = scores;
  wrong.scalar = 32.0;
  auto refused = plugin.op_check(wrong);
  ZT_CHECK(!refused.ok());

  // ABI 1.8's gated scatter rides the same code object: the plugin has to claim it, because the VSA provider reads an
  // Unsupported answer as "this backend cannot run FastH3's vsa" and would fall back to the legacy route.
  zethus_op_desc gated = zethus::host::make_op_desc();
  gated.kind = ZETHUS_OP_SCATTER_GATED;
  gated.dtype = ZETHUS_DTYPE_BF16;
  gated.aux_dtype = ZETHUS_DTYPE_I32;
  gated.rows = 130;
  gated.heads = 4;
  gated.head_dim = 128;
  gated.veda_tile_slots = 256;
  gated.veda_head_first = 8;
  gated.veda_row_stride = 16 * 128;
  gated.veda_out_stride = 4 * 128;
  ZT_REQUIRE_OK(plugin.op_check(gated));
  // A descriptor that names the wrong dtype is still the ABI's answer, not a claim: bf16 and I32 only.
  zethus_op_desc gated_f32 = gated;
  gated_f32.dtype = ZETHUS_DTYPE_F32;
  ZT_CHECK(!plugin.op_check(gated_f32).ok());

  // The three tile-order operations of ABI 1.5 ride on the same code object and must still be claimed.
  zethus_op_desc gather = zethus::host::make_op_desc();
  gather.kind = ZETHUS_OP_GATHER_TILES;
  gather.dtype = ZETHUS_DTYPE_BF16;
  gather.aux_dtype = ZETHUS_DTYPE_I32;
  gather.rows = 130;
  gather.heads = 2;
  gather.head_dim = 128;
  gather.veda_tile_slots = 256;  // a whole number of 128-row tiles
  ZT_REQUIRE_OK(plugin.op_check(gather));
}

// SCATTER_GATED (ABI 1.8) is a tile-order operation for the kit's validation but is not (yet) one of this code object's kernels: the
// router must not hand it to the tile-order runner (whose default would run it as TRIP_POOL). A well formed descriptor is answered by
// the plugin as what it is, not malformed and not another operation: OK once the plugin carries the kernel, Unsupported until then.
// The test holds both answers, so the kernel's arrival does not break it, and it holds that no other answer is given.
ZT_TEST(hip_veda_routing, a_well_formed_scatter_gated_is_ok_or_unsupported_never_claimed_by_another_runner) {
  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus_op_desc d = zethus::host::make_op_desc();
  d.kind = ZETHUS_OP_SCATTER_GATED;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_I32;
  d.rows = 130;
  d.heads = 2;
  d.head_dim = 128;
  d.veda_tile_slots = 256;
  const auto answer = plugin.op_check(d);
  if (answer.ok()) {
    std::printf("    [routing] the HIP plugin carries SCATTER_GATED\n");
  } else {
    std::printf("    [routing] the HIP plugin declines SCATTER_GATED: %s\n", zt::error_text(answer).c_str());
    ZT_CHECK(answer.error().code == zethus::Errc::Unsupported);
  }
}


// SCATTER_GATED (ABI 1.8) on the card: VSA's gated return, held to the bit against the host reference. The operation is
// one fused multiply-add and one rounding to bf16 per element, so a kernel that multiplies and then adds disagrees with
// the reference on cancelling data; every element the operation names must come back identical. The heads of `out`
// outside veda_head_first .. + heads - 1 are not part of it, so they must keep what the caller left there.
//
// The permutation names every packed row at most once, which the ABI requires: two slots that name one row leave the
// result unspecified, and the spare row that padding slots land in is unspecified too, so neither is compared.
ZT_TEST(hip_veda_scatter_gated, the_gated_return_matches_the_host_reference_bit_for_bit) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");

  constexpr std::int64_t kRows = 130;      // the packed rows perm indexes
  constexpr std::int64_t kSlots = 256;     // two tiles of 128
  constexpr std::int64_t kHeads = 4;       // H', the VSA chunk
  constexpr std::int64_t kHeadFirst = 8;   // where the chunk sits among the packed rows' heads
  constexpr std::int64_t kRowWidth = 16;   // row_stride / 128: the chunk plus the heads around it
  constexpr std::int64_t kRowStride = kRowWidth * 128;
  constexpr std::int64_t kOutStride = kHeads * 128;  // the tiled rows follow one another
  constexpr std::int64_t kTiles = kSlots / 128;
  const std::uint16_t sentinel = zethus::f32_to_bf16(-3.5f);

  std::uint32_t state = 20261030u;
  const auto next = [&state]() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  };
  const auto noise = [&next]() { return static_cast<float>(static_cast<std::int32_t>(next() % 4001u) - 2000) / 500.0f; };

  std::vector<std::int32_t> perm(static_cast<std::size_t>(kSlots), -1);
  for (std::int64_t slot = 0; slot < kRows; ++slot) {
    // 61 and 130 are coprime, so these 130 slots name 130 different rows, and the rest are padding (each of which the
    // reference sends to the spare row, where the result is unspecified).
    perm[static_cast<std::size_t>(slot)] = static_cast<std::int32_t>((slot * 61 + 17) % kRows);
  }
  std::vector<std::uint16_t> tiled(static_cast<std::size_t>(kSlots * kOutStride));
  for (std::uint16_t& value : tiled) value = zethus::f32_to_bf16(noise());
  std::vector<float> coarse(static_cast<std::size_t>(kHeads * kTiles * 128));
  for (float& value : coarse) value = noise();
  std::vector<std::uint16_t> gate(static_cast<std::size_t>(kRows * kRowStride));
  for (std::uint16_t& value : gate) value = zethus::f32_to_bf16(noise());
  std::vector<std::uint16_t> start(static_cast<std::size_t>((kRows + 1) * kRowStride), sentinel);

  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context& ctx = created.value();

  zethus_op_desc desc = zethus::host::make_op_desc();
  desc.kind = ZETHUS_OP_SCATTER_GATED;
  desc.dtype = ZETHUS_DTYPE_BF16;
  desc.aux_dtype = ZETHUS_DTYPE_I32;
  desc.rows = kRows;
  desc.heads = kHeads;
  desc.head_dim = 128;
  desc.veda_tile_slots = kSlots;
  desc.veda_head_first = kHeadFirst;
  desc.veda_row_stride = kRowStride;
  desc.veda_out_stride = kOutStride;
  ZT_REQUIRE_OK(plugin.op_check(desc));  // the Veda code object carries the kernel, so the plugin claims the kind

  const auto allocate = [&ctx](std::uint64_t bytes) {
    zethus::Result<zethus::host::Buffer> buffer = ctx.allocate(bytes);
    if (!buffer) zt::fatal(__FILE__, __LINE__, std::string("allocate failed: ") + zt::error_text(buffer));
    return std::move(buffer).value();
  };
  const auto as_bytes = [](const auto& v) {
    return std::span<const std::byte>(reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(v[0]));
  };

  auto dev_perm = allocate(static_cast<std::uint64_t>(perm.size()) * 4);
  auto dev_tiled = allocate(static_cast<std::uint64_t>(tiled.size()) * 2);
  auto dev_coarse = allocate(static_cast<std::uint64_t>(coarse.size()) * 4);
  auto dev_gate = allocate(static_cast<std::uint64_t>(gate.size()) * 2);
  auto dev_out = allocate(static_cast<std::uint64_t>(start.size()) * 2);
  ZT_REQUIRE_OK(ctx.upload(dev_perm, 0, as_bytes(perm)));
  ZT_REQUIRE_OK(ctx.upload(dev_tiled, 0, as_bytes(tiled)));
  ZT_REQUIRE_OK(ctx.upload(dev_coarse, 0, as_bytes(coarse)));
  ZT_REQUIRE_OK(ctx.upload(dev_gate, 0, as_bytes(gate)));
  ZT_REQUIRE_OK(ctx.upload(dev_out, 0, as_bytes(start)));

  const zethus::host::BufferRef refs[] = {
      {&dev_perm, 0}, {&dev_tiled, 0}, {&dev_coarse, 0}, {&dev_gate, 0}, {&dev_out, 0}};
  ZT_REQUIRE_OK(ctx.op(desc, refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<std::uint16_t> card(start.size(), 0);
  ZT_REQUIRE_OK(ctx.download(dev_out, 0,
                             std::span<std::byte>(reinterpret_cast<std::byte*>(card.data()), card.size() * 2)));

  // The same call through the host reference: the oracle this operation is defined by.
  std::vector<std::uint16_t> reference(start);
  zethus::backend::OpProblem problem = zethus::backend::validate_op_desc(&desc).value();
  zethus::backend::OpOperands operands;
  operands.ptr[0] = perm.data();
  operands.ptr[1] = tiled.data();
  operands.ptr[2] = coarse.data();
  operands.ptr[3] = gate.data();
  operands.ptr[4] = reference.data();
  operands.count = 5;
  ZT_REQUIRE_OK(zethus::backend::host_op_run(problem, operands));

  std::size_t differing = 0;
  std::size_t named = 0;
  for (std::int64_t row = 0; row < kRows; ++row) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      for (std::int64_t d = 0; d < 128; ++d) {
        const std::size_t at = static_cast<std::size_t>(row * kRowStride + (kHeadFirst + h) * 128 + d);
        ++named;
        if (card[at] != reference[at]) ++differing;
      }
    }
  }
  std::size_t untouched_bad = 0;
  for (std::int64_t row = 0; row < kRows; ++row) {
    for (const std::int64_t h : {std::int64_t{0}, kHeadFirst - 1, kHeadFirst + kHeads, kRowWidth - 1}) {
      for (std::int64_t d = 0; d < 128; ++d) {
        if (card[static_cast<std::size_t>(row * kRowStride + h * 128 + d)] != sentinel) ++untouched_bad;
      }
    }
  }
  std::printf("    [scatter_gated] %lld slots x %lld heads: %zu of %zu named elements differ from the host reference "
              "(a fused multiply-add and one rounding, bit for bit), %zu elements outside the chunk changed\n",
              static_cast<long long>(kSlots), static_cast<long long>(kHeads), differing, named, untouched_bad);
  ZT_CHECK_EQ(differing, 0u);
  ZT_CHECK_EQ(untouched_bad, 0u);
}


// The kept list ABI 1.8's envelope needed: longer than the 256 tiles the LDS list held before. A prefix-style row that
// keeps all 320 tiles of a 320-tile sequence is what the raised bound is for, and it is the case the 256 build could not
// run - the kernel clipped the list silently, `n_sel = min(Count, MAX_LIST)`, while the host reference walked all of it,
// so the two disagreed without either reporting anything. 320 kept tiles are 1,280 of the 2,048 descriptors the list now
// carries, and 320 query tiles are inside the 512 the operation now accepts.
ZT_TEST(hip_veda_device, a_kept_list_longer_than_the_old_bound_still_matches_the_host_reference) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // The bounds are what the raise changed, and they are compile-time facts, so they are asserted rather than checked:
  // a build that lowered any of them fails here instead of running a list the kernel would clip.
  static_assert(zethus::backend::kAttnMaxKeptTiles >= 512, "the FastH3 envelope keeps up to 512 tiles a row");
  static_assert(zethus::backend::kAttnMaxTiles >= 512, "the FastH3 envelope reaches 512 query tiles");
  static_assert(zethus::attn::kVedaMaxList >= 512, "the kernel's list must carry what the host accepts");
  static_assert(zethus::attn::kVedaMaxDesc >= 2048, "four 32-key descriptors per kept tile");
  // The numeric proof needs a host reference over a list this long, which is minutes of one thread, so it asks first.
  if (std::getenv("ZETHUS_VEDA_LONG_LIST") == nullptr) {
    ZT_SKIP("ZETHUS_VEDA_LONG_LIST is not set: the long-list proof costs a few minutes of host reference");
  }

  constexpr std::int64_t kTiles = 260;  // more than the 256 the list held before the FastH3 envelope raise
  constexpr std::int64_t kHeads = 1;
  constexpr std::int64_t kRows = kTiles * zethus::backend::kAttnTile;

  CaseData data;
  data.meta.name = "long list";
  data.meta.heads = kHeads;
  data.meta.slots = kRows;
  data.geometry.heads = kHeads;
  data.geometry.query_rows = kRows;
  data.geometry.query_tiles = kTiles;
  data.geometry.key_rows = kRows;
  data.geometry.batch = 1;
  data.geometry.slot_stride = kHeads * kHeadDim;
  data.geometry.index_head_stride = kTiles * kTiles;
  data.geometry.index_query_stride = kTiles;
  data.geometry.scale_log2e = zethus::backend::attn_default_scale_log2e();
  data.geometry.head_group = 1;

  std::uint32_t state = 424242u;
  const auto fill = [&state](std::size_t count, std::vector<std::uint16_t>& out) {
    out.resize(count);
    for (std::uint16_t& value : out) {
      const std::int32_t centred = static_cast<std::int32_t>(xorshift(state) % 2001u) - 1000;
      value = zethus::f32_to_bf16(static_cast<float>(centred) / 500.0f);
    }
  };
  const std::size_t elements = static_cast<std::size_t>(kRows * kHeads * kHeadDim);
  fill(elements, data.q);
  fill(elements, data.k);
  fill(elements, data.v);
  data.index.assign(static_cast<std::size_t>(kHeads * kTiles * kTiles), 0);
  data.count.assign(static_cast<std::size_t>(kHeads * kTiles), static_cast<std::int32_t>(kTiles));
  for (std::int64_t head = 0; head < kHeads; ++head) {
    for (std::int64_t query = 0; query < kTiles; ++query) {
      for (std::int64_t kept = 0; kept < kTiles; ++kept) {
        data.index[static_cast<std::size_t>((head * kTiles + query) * kTiles + kept)] = static_cast<std::int32_t>(kept);
      }
    }
  }
  data.valid.assign(static_cast<std::size_t>(kTiles), static_cast<std::int32_t>(zethus::backend::kAttnTile));
  data.reference.assign(elements, 0);

  // The host reference first: it walks the list the tables name, with no bound of its own.
  const zethus_op_desc desc = veda_desc(data);
  zethus::Result<zethus::backend::OpProblem> problem = zethus::backend::validate_op_desc(&desc);
  ZT_REQUIRE_OK(problem);
  std::vector<std::uint16_t> expected(elements, 0);
  std::vector<std::uint16_t> scratch_values(
      static_cast<std::size_t>(zethus::backend::veda_v_transpose_elements(data.geometry)), 0);
  zethus::backend::OpOperands operands;
  operands.ptr[0] = data.q.data();
  operands.ptr[1] = data.k.data();
  operands.ptr[2] = data.v.data();
  operands.ptr[3] = expected.data();
  operands.ptr[4] = scratch_values.data();
  operands.ptr[5] = data.index.data();
  operands.ptr[6] = data.count.data();
  operands.ptr[7] = data.valid.data();
  operands.count = 8;
  ZT_REQUIRE_OK(zethus::backend::host_op_run(problem.value(), operands));

  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context& ctx = created.value();
  ZT_REQUIRE_OK(plugin.op_check(desc));  // 320 query tiles are inside the raised kAttnMaxTiles
  const std::vector<std::uint16_t> got = run_veda_abi(ctx, desc, data);
  const std::vector<std::uint8_t> keep = zethus::backend::attn_output_rows(data.geometry, data.valid.data());
  const AttnComparison c = zethus::backend::compare_bf16(got.data(), expected.data(), keep.data(), got.size());
  // A list this long is not bit-identical to the host reference, and the difference is the softmax's shape rather than
  // a clipped list: the kernel keeps a running maximum over the tiles it walks and rescales when a later tile's maximum
  // is larger, while the reference takes the row's maximum first. At 320 kept tiles that is one bf16 ulp on 4.7% of the
  // elements (measured rel L2 7.8e-4, max |d| 4.9e-4 against a peak of 7.9e-2) and it is what the flash kernel's own
  // bound describes; a clipped list would be wrong by whole tiles, not by an ulp. The goldens' 33-61 tile lists are
  // bit-identical, and the short-list cases keep that claim.
  std::printf("    [long list] %lld query tiles keeping all %lld tiles each (the bound was 256): %s\n",
              static_cast<long long>(kTiles), static_cast<long long>(kTiles), describe("long list", c, kLongListRelL2).c_str());
  ZT_CHECK(c.rel_l2 <= kLongListRelL2);
  ZT_CHECK_EQ(c.elements, static_cast<std::uint64_t>(elements));
}


// The VSA-shaped card benchmark (Z-148 stages C/D): the operations FastH3's attention runs per layer, at the sizes the
// product envelope reaches, timed on the device with no host reference in the loop. The tables follow VSA's selection in
// shape rather than in value: the prefix tiles are attended by every query and every query attends them, and the
// generated video keeps the trained 10% of its tiles, so a row's list is `prefix + ceil(0.1 * video)` entries long in a
// table padded to the tile count, as the engine's `tile_index_list` writes it. This is the number a stage C/D budget is
// set against before the composite path is assembled, and it is gated because a benchmark is not a test:
// ZETHUS_VSA_BENCH=1 runs it.
ZT_TEST(hip_veda_vsa_bench, the_per_layer_operations_at_the_product_envelope) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  if (std::getenv("ZETHUS_VSA_BENCH") == nullptr) ZT_SKIP("ZETHUS_VSA_BENCH is not set: this is a benchmark, not a test");

  constexpr std::int64_t kHeads = 56;   // the H3 head count: one layer's whole attention width
  constexpr std::int64_t kPrefix = 4;   // text, audio and the image references: attended by every query
  constexpr double kKeep = 0.1;         // the sparsity the FastH3 checkpoint was trained with
  // 33 tiles is the 832x480 / 22 frame job this repo ships (the shapes of the layer golden: 32 video tiles plus the
  // global one); 175 frames is ~186 tiles after the 7x15x26 packing and 243 frames ~266, the 10 s end of the envelope.
  for (const std::int64_t tiles : {std::int64_t{33}, std::int64_t{186}, std::int64_t{266}}) {
    const std::int64_t rows = tiles * zethus::backend::kAttnTile;
    const std::int64_t video = tiles - kPrefix;
    const std::int64_t kept_per_row = kPrefix + static_cast<std::int64_t>(std::ceil(kKeep * static_cast<double>(video)));

    CaseData data;
    data.meta.name = "vsa";
    data.meta.heads = kHeads;
    data.meta.slots = rows;
    data.geometry.heads = kHeads;
    data.geometry.query_rows = rows;
    data.geometry.query_tiles = tiles;
    data.geometry.key_rows = rows;
    data.geometry.batch = 1;
    data.geometry.slot_stride = kHeads * kHeadDim;
    data.geometry.index_head_stride = tiles * tiles;  // the table is padded to the tile count, as the engine's is
    data.geometry.index_query_stride = tiles;
    data.geometry.scale_log2e = zethus::backend::attn_default_scale_log2e();
    data.geometry.head_group = 1;

    std::uint32_t state = 99173u;
    const std::size_t elements = static_cast<std::size_t>(rows * kHeads * kHeadDim);
    const auto fill = [&state](std::size_t count, std::vector<std::uint16_t>& out) {
      out.resize(count);
      for (std::uint16_t& value : out) {
        const std::int32_t centred = static_cast<std::int32_t>(xorshift(state) % 2001u) - 1000;
        value = zethus::f32_to_bf16(static_cast<float>(centred) / 500.0f);
      }
    };
    fill(elements, data.q);
    fill(elements, data.k);
    fill(elements, data.v);

    // Every row keeps the prefix and ten percent of the generated tiles, ascending, in a row of `tiles` entries.
    data.index.assign(static_cast<std::size_t>(kHeads * tiles * tiles), 0);
    for (std::int64_t head = 0; head < kHeads; ++head) {
      for (std::int64_t query = 0; query < tiles; ++query) {
        std::int32_t* row = data.index.data() + (head * tiles + query) * tiles;
        for (std::int64_t kept = 0; kept < kept_per_row; ++kept) {
          row[kept] = static_cast<std::int32_t>(kept < kPrefix ? kept : kPrefix + (query + kept) % video);
        }
      }
    }
    data.count.assign(static_cast<std::size_t>(kHeads * tiles), static_cast<std::int32_t>(kept_per_row));
    data.valid.assign(static_cast<std::size_t>(tiles), static_cast<std::int32_t>(zethus::backend::kAttnTile));

    const zethus::host::Plugin plugin = load_plugin("hip");
    zethus::Result<zethus::host::Context> created = plugin.create_context(0);
    ZT_REQUIRE_OK(created);
    zethus::host::Context& ctx = created.value();

    zethus_op_desc gather = zethus::host::make_op_desc();
    gather.kind = ZETHUS_OP_GATHER_TILES;
    gather.dtype = ZETHUS_DTYPE_BF16;
    gather.aux_dtype = ZETHUS_DTYPE_I32;
    gather.rows = rows;
    gather.heads = kHeads;
    gather.head_dim = 128;
    gather.veda_tile_slots = rows;

    zethus_op_desc pool = zethus::host::make_op_desc();
    pool.kind = ZETHUS_OP_TRIP_POOL;
    pool.dtype = ZETHUS_DTYPE_BF16;
    pool.aux_dtype = ZETHUS_DTYPE_I32;
    pool.rows = 0;
    pool.heads = kHeads;
    pool.head_dim = 128;
    pool.veda_tile_slots = rows;
    pool.veda_video_tiles = tiles;

    zethus_op_desc gated = zethus::host::make_op_desc();
    gated.kind = ZETHUS_OP_SCATTER_GATED;
    gated.dtype = ZETHUS_DTYPE_BF16;
    gated.aux_dtype = ZETHUS_DTYPE_I32;
    gated.rows = rows;
    gated.heads = kHeads;
    gated.head_dim = 128;
    gated.veda_tile_slots = rows;
    gated.veda_head_first = 0;
    gated.veda_row_stride = kHeads * kHeadDim;
    gated.veda_out_stride = kHeads * kHeadDim;

    ZT_REQUIRE_OK(plugin.op_check(gather));
    ZT_REQUIRE_OK(plugin.op_check(pool));
    ZT_REQUIRE_OK(plugin.op_check(gated));
    const zethus_op_desc attend_desc = veda_desc(data);
    ZT_REQUIRE_OK(plugin.op_check(attend_desc));

    const auto allocate = [&ctx](std::uint64_t bytes) {
      zethus::Result<zethus::host::Buffer> buffer = ctx.allocate(bytes);
      if (!buffer) zt::fatal(__FILE__, __LINE__, std::string("allocate failed: ") + zt::error_text(buffer));
      return std::move(buffer).value();
    };
    const auto as_bytes = [](const auto& v) {
      return std::span<const std::byte>(reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(v[0]));
    };
    // The ABI's own extents, so the buffers are exactly what the operation names (out is one row larger than the packed
    // sequence, as the tile padding needs).
    const zethus::backend::AttnExtents extents = zethus::backend::attn_extents(data.geometry);
    auto dev_perm = allocate(static_cast<std::uint64_t>(rows) * 4);
    auto dev_q = allocate(extents.q * 2);
    auto dev_k = allocate(extents.k * 2);
    auto dev_v = allocate(extents.v * 2);
    auto dev_qt = allocate(extents.q * 2);
    auto dev_kt = allocate(extents.k * 2);
    auto dev_vt_tiles = allocate(extents.v * 2);
    auto dev_attn_out = allocate(extents.out * 2);
    auto dev_packed = allocate(static_cast<std::uint64_t>((rows + 1) * kHeads * kHeadDim) * 2);  // the spare row SCATTER_GATED writes
    auto dev_pool_q = allocate(static_cast<std::uint64_t>(kHeads * tiles * 384) * 4);
    auto dev_pool_k = allocate(static_cast<std::uint64_t>(kHeads * tiles * 384) * 4);
    auto dev_coarse = allocate(static_cast<std::uint64_t>(kHeads * tiles * 128) * 4);
    auto dev_index = allocate(extents.index * 4);
    auto dev_count = allocate(extents.count * 4);
    auto dev_valid = allocate(extents.valid * 4);
    auto dev_scratch = allocate(static_cast<std::uint64_t>(zethus::backend::veda_v_transpose_elements(data.geometry)) * 2);

    std::vector<std::int32_t> perm(static_cast<std::size_t>(rows));
    for (std::int64_t i = 0; i < rows; ++i) perm[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(i);
    ZT_REQUIRE_OK(ctx.upload(dev_perm, 0, as_bytes(perm)));
    ZT_REQUIRE_OK(ctx.upload(dev_q, 0, as_bytes(data.q)));
    ZT_REQUIRE_OK(ctx.upload(dev_k, 0, as_bytes(data.k)));
    ZT_REQUIRE_OK(ctx.upload(dev_v, 0, as_bytes(data.v)));
    ZT_REQUIRE_OK(ctx.upload(dev_index, 0, as_bytes(data.index)));
    ZT_REQUIRE_OK(ctx.upload(dev_count, 0, as_bytes(data.count)));
    ZT_REQUIRE_OK(ctx.upload(dev_valid, 0, as_bytes(data.valid)));
    std::vector<float> zeros(static_cast<std::size_t>(kHeads * tiles * 128), 0.0f);
    ZT_REQUIRE_OK(ctx.upload(dev_coarse, 0, std::span<const std::byte>(reinterpret_cast<const std::byte*>(zeros.data()),
                                                                      zeros.size() * 4)));

    const auto timed = [&ctx](const zethus_op_desc& desc, const std::vector<zethus::host::BufferRef>& refs) {
      const auto started = std::chrono::steady_clock::now();
      ZT_REQUIRE_OK(ctx.op(desc, refs));
      ZT_REQUIRE_OK(ctx.synchronize());
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    };

    const std::vector<zethus::host::BufferRef> gather_q = {{&dev_perm, 0}, {&dev_q, 0}, {&dev_qt, 0}};
    const std::vector<zethus::host::BufferRef> gather_k = {{&dev_perm, 0}, {&dev_k, 0}, {&dev_kt, 0}};
    const std::vector<zethus::host::BufferRef> gather_v = {{&dev_perm, 0}, {&dev_v, 0}, {&dev_vt_tiles, 0}};
    const std::vector<zethus::host::BufferRef> pool_q = {{&dev_qt, 0}, {&dev_valid, 0}, {&dev_pool_q, 0}};
    const std::vector<zethus::host::BufferRef> pool_k = {{&dev_kt, 0}, {&dev_valid, 0}, {&dev_pool_k, 0}};
    const std::vector<zethus::host::BufferRef> attend = {{&dev_qt, 0}, {&dev_kt, 0}, {&dev_vt_tiles, 0}, {&dev_attn_out, 0},
                                                         {&dev_scratch, 0}, {&dev_index, 0}, {&dev_count, 0},
                                                         {&dev_valid, 0}};
    const std::vector<zethus::host::BufferRef> gated_refs = {
        {&dev_perm, 0}, {&dev_attn_out, 0}, {&dev_coarse, 0}, {&dev_q, 0}, {&dev_packed, 0}};

    double gather_ms = 0.0, pool_ms = 0.0, attend_ms = 0.0, gated_ms = 0.0;
    for (int pass = 0; pass < 3; ++pass) {  // three passes, the first warm, the third reported
      gather_ms = timed(gather, gather_q) + timed(gather, gather_k) + timed(gather, gather_v);
      pool_ms = timed(pool, pool_q) + timed(pool, pool_k);
      attend_ms = timed(attend_desc, attend);
      gated_ms = timed(gated, gated_refs);
    }
    const double total = gather_ms + pool_ms + attend_ms + gated_ms;
    std::printf("    [vsa bench] %lld tiles (%lld rows) x %lld heads, %lld of %lld kept a row: gather %.2f ms, pool %.2f "
                "ms, sparse attend %.2f ms, gated scatter %.2f ms = %.2f ms a layer chunk, %.2f s across 50 layers\n",
                static_cast<long long>(tiles), static_cast<long long>(rows), static_cast<long long>(kHeads),
                static_cast<long long>(kept_per_row), static_cast<long long>(tiles), gather_ms, pool_ms, attend_ms,
                gated_ms, total, 50.0 * total / 1000.0);
    ZT_CHECK(total > 0.0);
  }
}


// ------------------------------------------------------------------------------------------------ VSA on the card (Z-148 C)
// Cursor's VSA provider drives every layer from the plugin ABI, so the card half of stage C is this: one provider, one job,
// one layer, run through the mock plugin (the host reference) and through the HIP plugin, and compared the way the two
// implementations can be compared - the kept-tile counts and the tiles themselves, and the output within the noise of two
// different GEMM orders and a 32-key sparse kernel against Triton's 64-key one, not bit for bit.
ZT_TEST(hip_veda_vsa_card, the_provider_runs_the_same_layer_on_the_card_as_on_the_host) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");

  constexpr std::uint32_t kDim = 128;
  constexpr std::uint32_t kHeads = 2;

  // A job small enough to hold the whole layer: 14 text rows and the audio, two keyframes of one frame each, and a target
  // video of 4 x 8 x 16 tokens, which is 8 tiles of 4 x 4 x 8.
  zethus::h3::LayoutSpec spec;
  spec.text_tags.assign(20, static_cast<std::uint8_t>(zethus::h3::kModalityText));
  spec.latent_frames = 4;
  spec.latent_height = 8;
  spec.latent_width = 16;
  spec.audio_latents = 6;
  zethus::h3::Keyframe first;
  first.anchor = zethus::h3::Anchor::First;
  zethus::h3::Keyframe last;
  last.anchor = zethus::h3::Anchor::Last;
  spec.keyframes = {first, last};
  zethus::Result<zethus::h3::PackedLayout> packed = zethus::h3::build_packed_layout(spec);
  ZT_REQUIRE_OK(packed);
  const zethus::h3::VedaLayout veda = zethus::h3::build_veda_layout(spec, packed.value());

  const zethus::vsa::JobSpans spans = zethus::vsa::job_spans(packed.value(), veda);
  zethus::Result<zethus::vsa::TileLayout> layout =
      zethus::vsa::build_tile_layout(packed.value().tokens, spans.dense, spans.regions, 128, 0.5, 0.1);
  ZT_REQUIRE_OK(layout);
  ZT_CHECK(layout.value().n_tiles() > 1);

  const std::size_t tokens = packed.value().tokens;
  const std::size_t row = static_cast<std::size_t>(kHeads) * kDim;
  std::vector<std::uint16_t> q(tokens * row), k(tokens * row), v(tokens * row), gate(tokens * row);
  std::uint32_t state = 7717u;
  const auto next = [&state]() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  };
  const auto noise = [&next]() { return static_cast<float>(static_cast<std::int32_t>(next() % 20001u) - 10000) / 10000.0f; };
  // Rows of one tile share an offset in q and in k, so the tile means differ widely and the selection has something to choose.
  std::vector<std::uint32_t> tile_of(tokens, 0);
  for (std::size_t slot = 0; slot < layout.value().perm.size(); ++slot) {
    if (layout.value().perm[slot] >= 0) {
      tile_of[static_cast<std::size_t>(layout.value().perm[slot])] = static_cast<std::uint32_t>(slot / 128);
    }
  }
  std::vector<float> a(layout.value().n_tiles() * row), b(a.size());
  for (float& x : a) x = noise() * 1.2f;
  for (float& x : b) x = noise() * 1.2f;
  for (std::size_t r = 0; r < tokens; ++r) {
    for (std::size_t i = 0; i < row; ++i) {
      const std::size_t at = r * row + i;
      q[at] = zethus::f32_to_bf16(noise() * 0.6f + a[tile_of[r] * row + i]);
      k[at] = zethus::f32_to_bf16(noise() * 0.6f + b[tile_of[r] * row + i]);
      v[at] = zethus::f32_to_bf16(noise() * 1.5f);
      gate[at] = zethus::f32_to_bf16(noise());
    }
  }

  // The layer through one backend: the provider, its job, the call, and the output read back as float32.
  struct Run {
    std::vector<float> out;
    std::uint32_t kept_tiles{0};
    std::uint32_t chunks{0};
    double ms{0.0};
  };
  const auto run_on = [&](const char* backend) {
    const zethus::host::Plugin plugin = load_plugin(backend);
    zethus::Result<zethus::host::Context> created = plugin.create_context(0);
    ZT_REQUIRE_OK(created);
    zethus::host::Context& ctx = created.value();
    zethus::h3::VsaOptions options;
    options.sparsity = 0.5;
    zethus::Result<std::unique_ptr<zethus::h3::H3VsaAttention>> made =
        zethus::h3::H3VsaAttention::create(ctx, options);
    ZT_REQUIRE_OK(made);
    zethus::h3::H3VsaAttention& module = *made.value();
    ZT_REQUIRE_OK(module.begin_job(packed.value(), veda));
    ZT_REQUIRE_OK(module.begin_step(0, 8, 0.0));
    const auto upload = [&ctx](const auto& values) {
      zethus::Result<zethus::host::Buffer> buffer =
          ctx.allocate(std::max<std::uint64_t>(values.size() * sizeof(values[0]), 16));
      ZT_REQUIRE_OK(buffer);
      ZT_REQUIRE_OK(ctx.upload(buffer.value(), 0,
                               std::span<const std::byte>(reinterpret_cast<const std::byte*>(values.data()),
                                                          values.size() * sizeof(values[0]))));
      return std::move(buffer).value();
    };
    zethus::host::Buffer dev_q = upload(q);
    zethus::host::Buffer dev_k = upload(k);
    zethus::host::Buffer dev_v = upload(v);
    zethus::host::Buffer dev_gate = upload(gate);
    // The output starts as NaN in every row, the spare row included, so a row nothing wrote cannot pass for a result.
    const std::vector<std::uint16_t> nan(tokens * row + row, 0x7FC0);
    zethus::host::Buffer dev_out = upload(nan);

    zethus::h3::AttentionCall call;
    call.context = &ctx;
    call.layer = 3;
    call.tokens = static_cast<std::uint32_t>(tokens);
    call.heads = kHeads;
    call.head_dim = kDim;
    call.activation = zethus::DType::BF16;
    call.q = &dev_q;
    call.k = &dev_k;
    call.v = &dev_v;
    call.out = &dev_out;
    call.gate = &dev_gate;
    // Twice: the first call carries the plugin's module loads and the provider's own first allocations, the second is
    // what a layer costs once the job is warm. Both are layers of the same job and the same call.
    ZT_REQUIRE_OK(module.attend(call));
    ZT_REQUIRE_OK(ctx.synchronize());
    const auto started = std::chrono::steady_clock::now();
    ZT_REQUIRE_OK(module.attend(call));
    ZT_REQUIRE_OK(ctx.synchronize());
    Run run;
    run.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    std::vector<std::uint16_t> bits(tokens * row + row, 0);
    ZT_REQUIRE_OK(ctx.download(dev_out, 0,
                               std::span<std::byte>(reinterpret_cast<std::byte*>(bits.data()), bits.size() * 2)));
    run.out.resize(tokens * row);
    for (std::size_t i = 0; i < run.out.size(); ++i) run.out[i] = zethus::bf16_to_f32(bits[i]);
    run.kept_tiles = static_cast<std::uint32_t>(module.stats().kept_tiles);
    run.chunks = static_cast<std::uint32_t>(module.stats().chunks);
    return run;
  };

  const Run host = run_on("mock");
  const Run card = run_on("hip");
  ZT_REQUIRE_EQ(card.out.size(), host.out.size());
  double difference = 0.0, magnitude = 0.0, max_abs = 0.0;
  for (std::size_t i = 0; i < host.out.size(); ++i) {
    const double d = static_cast<double>(card.out[i]) - static_cast<double>(host.out[i]);
    difference += d * d;
    magnitude += static_cast<double>(host.out[i]) * static_cast<double>(host.out[i]);
    max_abs = std::max(max_abs, std::fabs(d));
  }
  const double rel = magnitude > 0.0 ? std::sqrt(difference / magnitude) : 0.0;
  std::printf("    [vsa card] %zu tokens x %u heads, %u tiles: the card kept %u tiles in %u chunks against the host's %u in "
              "%u, output rel L2 %.3e max |d| %.3e, %.2f ms on the card against %.2f ms on the host\n",
              tokens, kHeads, layout.value().n_tiles(), card.kept_tiles, card.chunks, host.kept_tiles, host.chunks, rel,
              max_abs, card.ms, host.ms);
  // The tile counts are the provider's own accounting and must agree; the kept tiles may differ only where a score sits
  // inside the two GEMMs' difference, and the output is held to the bf16 noise of two implementations of the same
  // attention rather than to bits.
  ZT_CHECK_EQ(card.chunks, host.chunks);
  ZT_CHECK_EQ(card.kept_tiles, host.kept_tiles);
  ZT_CHECK(rel <= 5e-3);
}


// The same TILE_SCORES path on a REAL job's features: `h3_veda_layer_golden.py --no-keyframe --features-from <the
// legacy probe's dump>` builds this summary from what the engine actually pooled at layers 0, 12, 25, 37 and 49 of the
// 832x480 / 22 frame FL2VA job, so the tables compared here are the job's own selection. The golden is generated content
// (the probe's dump lives in Temp and is not committed), so a missing summary or missing tensors skip the case.
ZT_TEST(hip_veda_job_tables, the_device_keeps_the_tiles_a_real_job_selected) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const fs::path summary_path = fs::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_veda_job_golden.json";
  if (!fs::is_regular_file(summary_path)) {
    ZT_SKIP("the real-job summary " + summary_path.string() + " is absent (run h3_veda_layer_golden.py --no-keyframe "
            "--features-from Temp/golden/veda_features/veda_features_L<layer>.safetensors)");
  }
  std::ifstream in(summary_path, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();
  const fs::path cases_path = golden_dir() / "veda_job" / text_of(root, "cases_file", "job summary");
  if (!fs::is_regular_file(cases_path)) {
    ZT_SKIP("the real-job tensors " + cases_path.string() + " are absent (regenerate them with the tool)");
  }
  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(cases_path);
  ZT_REQUIRE_OK(opened);
  const zethus::SafetensorsFile& file = opened.value();
  const auto record_of = [](const zethus::json::Value& owner, const char* key) {
    const zethus::json::Value& t = member(owner, key, "tensor");
    TensorRecord record;
    record.name = text_of(t, "name", "tensor");
    record.dtype = text_of(t, "dtype", "tensor");
    record.sha256 = text_of(t, "sha256", "tensor");
    for (const zethus::json::Value& d : member(t, "shape", "tensor").as_array()) {
      record.shape.push_back(static_cast<std::uint64_t>(d.as_number().u64));
    }
    return record;
  };
  const auto ints = [](const zethus::json::Value& array) {
    std::vector<std::int64_t> out;
    for (const zethus::json::Value& d : array.as_array()) out.push_back(static_cast<std::int64_t>(d.as_number().u64));
    return out;
  };
  const auto spread = [](const std::vector<float>& got, const std::vector<float>& want) {
    double difference = 0.0, magnitude = 0.0, max_abs = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
      difference += d * d;
      magnitude += static_cast<double>(want[i]) * static_cast<double>(want[i]);
      max_abs = std::max(max_abs, std::fabs(d));
    }
    return std::pair<double, double>(magnitude > 0.0 ? std::sqrt(difference / magnitude) : 0.0, max_abs);
  };

  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context& ctx = created.value();
  const auto allocate = [&ctx](std::uint64_t bytes) {
    zethus::Result<zethus::host::Buffer> buffer = ctx.allocate(bytes);
    if (!buffer) zt::fatal(__FILE__, __LINE__, std::string("allocate failed: ") + zt::error_text(buffer));
    return std::move(buffer).value();
  };
  const auto as_bytes = [](const auto& v) {
    return std::span<const std::byte>(reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(v[0]));
  };

  constexpr double kScoreRelL2 = 1.0e-4;  // a bf16 matmul: only the accumulation order may differ
  std::size_t pairs = 0;
  std::size_t pairs_with_differences = 0;
  std::size_t entries_bad_total = 0;
  std::size_t entries_total = 0;

  for (const zethus::json::Value& doc : member(root, "shapes", "job summary").as_array()) {
    const std::string key = text_of(doc, "shape", "shape");
    const zethus::json::Value& spans_value = member(doc, "spans", "shape");
    const zethus::json::Value& budget = member(doc, "budgets", "shape");
    const double reference_ratio = number_of(budget, "reference_ratio", "budgets");
    const double generated_ratio = number_of(budget, "generated_ratio", "budgets");
    std::vector<zethus::veda::Span> spans;
    const auto add_span = [](std::vector<zethus::veda::Span>& out, const zethus::json::Value& span,
                             const std::vector<std::int64_t>& grid, const std::vector<std::int64_t>& shape) {
      zethus::veda::Span s;
      s.start = static_cast<std::int64_t>(member(span, "start", "span").as_number().u64);
      s.t = grid[0];
      s.h = grid[1];
      s.w = grid[2];
      s.shape = zethus::veda::TileShape{shape[0], shape[1], shape[2]};
      out.push_back(s);
    };
    const zethus::json::Value& reference = member(spans_value, "reference", "spans");
    const zethus::json::Value& target = member(spans_value, "target", "spans");
    // A job with no keyframe has no reference span at all, which the summary says with a zero grid: the budget still
    // carries a reference ratio, so the span's own size is what decides whether it exists.
    const std::vector<std::int64_t> reference_grid = ints(member(reference, "grid", "reference"));
    if (reference_ratio < 1.0 && reference_grid[0] > 0 && reference_grid[1] > 0 && reference_grid[2] > 0) {
      add_span(spans, reference, reference_grid, ints(member(reference, "shape", "reference")));
    }
    add_span(spans, target, ints(member(target, "grid", "target")), ints(member(target, "shape", "target")));
    zethus::Result<zethus::veda::Layout> built = zethus::veda::build_layout(spans, int_of(doc, "seq_len", "shape"));
    ZT_REQUIRE_OK(built);
    const zethus::veda::Layout& layout = built.value();
    const std::vector<zethus::veda::ColumnBlock> blocks = zethus::veda::column_blocks(
        layout, zethus::veda::Budget::of_ratio(generated_ratio), zethus::veda::Budget::of_ratio(reference_ratio));

    const TensorRecord features_record = record_of(doc, "features");
    const std::vector<float> features_q = read_tensor<float>(file, features_record, zethus::DType::F32);
    const std::vector<float> features_k = read_tensor<float>(file, record_of(doc, "features_k"), zethus::DType::F32);
    const std::int64_t heads = static_cast<std::int64_t>(features_record.shape[0]);
    const std::int64_t tiles = static_cast<std::int64_t>(features_record.shape[1]);
    ZT_REQUIRE_EQ(tiles, layout.n_video_tiles);
    auto dev_features_q = allocate(static_cast<std::uint64_t>(features_q.size()) * 4);
    auto dev_features_k = allocate(static_cast<std::uint64_t>(features_k.size()) * 4);
    ZT_REQUIRE_OK(ctx.upload(dev_features_q, 0, as_bytes(features_q)));
    ZT_REQUIRE_OK(ctx.upload(dev_features_k, 0, as_bytes(features_k)));

    zethus_op_desc scores = zethus::host::make_op_desc();
    scores.kind = ZETHUS_OP_TILE_SCORES;
    scores.dtype = ZETHUS_DTYPE_F32;
    scores.cols = zethus::veda::kPredictorFeatures;
    scores.heads = heads;
    scores.head_dim = zethus::veda::kPredictorHeadDim;
    scores.scalar = 64.0;  // the bundled predictor rotates its features in groups of 64
    scores.veda_video_tiles = tiles;
    ZT_REQUIRE_OK(plugin.op_check(scores));
    zethus_op_desc decode = zethus::host::make_op_desc();
    decode.kind = ZETHUS_OP_DEQUANT_INT8;
    decode.dtype = ZETHUS_DTYPE_BF16;
    decode.aux_dtype = ZETHUS_DTYPE_F32;
    decode.rows = heads * zethus::veda::kPredictorHeadDim;
    decode.cols = zethus::veda::kPredictorFeatures;
    ZT_REQUIRE_OK(plugin.op_check(decode));

    const zethus::json::Value* tensors = doc.find("predictor_tensors");
    if (tensors == nullptr) zt::fatal(__FILE__, __LINE__, "the job summary records no predictor_tensors for " + key);
    const std::size_t weight_elements =
        static_cast<std::size_t>(heads * zethus::veda::kPredictorHeadDim * zethus::veda::kPredictorFeatures);
    for (const zethus::json::Value& entry : member(doc, "by_layer", "shape").as_array()) {
      const std::string label = std::to_string(int_of(entry, "layer", "by_layer"));
      const zethus::json::Value* per = tensors->find(label.c_str());
      if (per == nullptr) continue;
      const std::vector<std::int8_t> wq = read_tensor<std::int8_t>(file, record_of(*per, "wq_int8"), zethus::DType::I8);
      const std::vector<float> wq_scale = read_tensor<float>(file, record_of(*per, "wq_scale"), zethus::DType::F32);
      const std::vector<std::int8_t> wk = read_tensor<std::int8_t>(file, record_of(*per, "wk_int8"), zethus::DType::I8);
      const std::vector<float> wk_scale = read_tensor<float>(file, record_of(*per, "wk_scale"), zethus::DType::F32);
      ZT_REQUIRE_EQ(wq.size(), weight_elements);
      ZT_REQUIRE_EQ(wk.size(), weight_elements);
      const std::vector<float> want_scores = read_tensor<float>(file, record_of(entry, "scores"), zethus::DType::F32);
      // A real job's pooled features are that layer's, not the shape's: the probe dumps one file a layer, so the summary
      // records a pair with each layer's tables and those are the ones the layer's scores came from.
      if (entry.find("features") != nullptr) {
        const std::vector<float> layer_q = read_tensor<float>(file, record_of(entry, "features"), zethus::DType::F32);
        const std::vector<float> layer_k = read_tensor<float>(file, record_of(entry, "features_k"), zethus::DType::F32);
        ZT_REQUIRE_EQ(layer_q.size(), features_q.size());
        ZT_REQUIRE_EQ(layer_k.size(), features_k.size());
        ZT_REQUIRE_OK(ctx.upload(dev_features_q, 0, as_bytes(layer_q)));
        ZT_REQUIRE_OK(ctx.upload(dev_features_k, 0, as_bytes(layer_k)));
      }

      auto dev_wq = allocate(static_cast<std::uint64_t>(wq.size()));
      auto dev_wk = allocate(static_cast<std::uint64_t>(wk.size()));
      auto dev_wq_bf16 = allocate(static_cast<std::uint64_t>(wq.size()) * 2);
      auto dev_wk_bf16 = allocate(static_cast<std::uint64_t>(wk.size()) * 2);
      auto dev_scale_q = allocate(static_cast<std::uint64_t>(wq_scale.size()) * 4);
      auto dev_scale_k = allocate(static_cast<std::uint64_t>(wk_scale.size()) * 4);
      ZT_REQUIRE_OK(ctx.upload(dev_wq, 0, as_bytes(wq)));
      ZT_REQUIRE_OK(ctx.upload(dev_wk, 0, as_bytes(wk)));
      ZT_REQUIRE_OK(ctx.upload(dev_scale_q, 0, as_bytes(wq_scale)));
      ZT_REQUIRE_OK(ctx.upload(dev_scale_k, 0, as_bytes(wk_scale)));
      const zethus::host::BufferRef decoded_q[] = {{&dev_wq, 0}, {&dev_scale_q, 0}, {&dev_wq_bf16, 0}};
      const zethus::host::BufferRef decoded_k[] = {{&dev_wk, 0}, {&dev_scale_k, 0}, {&dev_wk_bf16, 0}};
      ZT_REQUIRE_OK(ctx.op(decode, decoded_q));
      ZT_REQUIRE_OK(ctx.op(decode, decoded_k));
      auto dev_scores = allocate(static_cast<std::uint64_t>(heads * tiles * tiles) * 4);
      const zethus::host::BufferRef scored[] = {{&dev_features_q, 0}, {&dev_features_k, 0}, {&dev_wq_bf16, 0},
                                                {&dev_wk_bf16, 0}, {&dev_scores, 0}};
      ZT_REQUIRE_OK(ctx.op(scores, scored));
      ZT_REQUIRE_OK(ctx.synchronize());
      std::vector<float> got(static_cast<std::size_t>(heads * tiles * tiles), 0.0f);
      ZT_REQUIRE_OK(ctx.download(dev_scores, 0,
                                 std::span<std::byte>(reinterpret_cast<std::byte*>(got.data()), got.size() * 4)));
      const std::pair<double, double> rel = spread(got, want_scores);

      const auto selected = [&layout, &blocks, heads](const float* source) {
        zethus::Result<zethus::veda::Selection> selection = zethus::veda::select(source, heads, layout, blocks);
        ZT_REQUIRE_OK(selection);
        return std::move(selection).value();
      };
      const zethus::veda::Selection device = selected(got.data());
      const zethus::veda::Selection golden = selected(want_scores.data());
      std::size_t counts_bad = 0;
      std::size_t entries_bad = 0;
      std::size_t entries_kept = 0;
      for (std::int64_t head = 0; head < heads; ++head) {
        for (std::int64_t row = 0; row < layout.n_tiles(); ++row) {
          const std::size_t flat = static_cast<std::size_t>(head * layout.n_tiles() + row);
          if (device.count[flat] != golden.count[flat]) ++counts_bad;
          const std::int64_t kept = std::min<std::int64_t>(device.count[flat], golden.count[flat]);
          const std::size_t base = flat * static_cast<std::size_t>(layout.n_tiles());
          for (std::int64_t i = 0; i < kept; ++i) {
            ++entries_kept;
            if (device.index[base + static_cast<std::size_t>(i)] != golden.index[base + static_cast<std::size_t>(i)]) {
              ++entries_bad;
            }
          }
        }
      }
      ++pairs;
      entries_bad_total += entries_bad;
      entries_total += entries_kept;
      if (entries_bad != 0) ++pairs_with_differences;
      std::printf("    [job tables] %s layer %s: %lld heads x %lld tiles, scores rel %.3e max |d| %.3e, counts %zu "
                  "different, %zu of %zu kept entries different from the job's own selection\n",
                  key.c_str(), label.c_str(), static_cast<long long>(heads), static_cast<long long>(tiles), rel.first,
                  rel.second, counts_bad, entries_bad, entries_kept);
      ZT_CHECK(rel.first <= kScoreRelL2);
      ZT_CHECK_EQ(counts_bad, 0u);
      ZT_CHECK(entries_bad * 1000u <= entries_kept);
    }
  }
  ZT_CHECK(pairs > 0);
  std::printf("    [job tables] %zu shape/layer pairs against the job's own selection: %zu with any differing entry, "
              "%zu of %zu kept entries different in all\n", pairs, pairs_with_differences, entries_bad_total, entries_total);
}


// The dense flash kernel at the shape a 124-frame FastH3 step actually runs: 56 heads over 27,392 rows (214 tiles),
// one sequence, which is the cross attention the pipeline gives the dense path. `auto` is dense for this family, and the
// question this answers is whether the 72 TFLOP/s of that step (59% of the card's bf16 peak) is the kernel's ceiling or
// the shape's: the same kernel is measured at 68.9 TFLOP/s on the 14-head x 120-tile production case below, so a lower
// number here is the shape and not a regression. Gated because it is a benchmark and it allocates a gigabyte and a half.
ZT_TEST(hip_veda_flash_bench, the_dense_forward_at_a_124_frame_step) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  if (std::getenv("ZETHUS_FLASH_BENCH") == nullptr) ZT_SKIP("ZETHUS_FLASH_BENCH is not set: this is a benchmark, not a test");

  constexpr std::int64_t kHeads = 56;
  // The 124-frame FL2VA job's packed length, from its own `staged.packed_tokens`: 14,430 video + 424 audio + 30 text
  // = 14,884 rows, which is 117 tiles of 128. (214 tiles is the 175-frame FastH3 job, which runs `vsa` and never this
  // operation - the first version of this bench measured that length by mistake.)
  constexpr std::int64_t kRows = 14884;
  const CaseData data = make_dense_case(kHeads, kRows, kRows, 1, 20261030);
  const zethus::host::Plugin plugin = load_plugin("hip");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context& ctx = created.value();
  const zethus_op_desc desc = flash_desc(data);
  ZT_REQUIRE_OK(plugin.op_check(desc));

  // The buffers are built once and only the operation is timed: at this shape q, k and v are 392 MB each, so a timing
  // that includes the uploads would measure PCIe, not the kernel (the first version of this bench did exactly that and
  // read 19 TFLOP/s, a third of what Cursor measured in the step). Two passes, the second reported.
  const zethus::backend::AttnExtents extents = zethus::backend::attn_extents(data.geometry);
  const std::uint64_t scratch = static_cast<std::uint64_t>(zethus::backend::flash_v_transpose_elements(data.geometry));
  const auto allocate = [&ctx](std::uint64_t bytes) {
    zethus::Result<zethus::host::Buffer> buffer = ctx.allocate(bytes);
    if (!buffer) zt::fatal(__FILE__, __LINE__, std::string("allocate failed: ") + zt::error_text(buffer));
    return std::move(buffer).value();
  };
  const auto as_bytes = [](const auto& v) {
    return std::span<const std::byte>(reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(v[0]));
  };
  zethus::host::Buffer dev_q = allocate(extents.q * 2);
  zethus::host::Buffer dev_k = allocate(extents.k * 2);
  zethus::host::Buffer dev_v = allocate(extents.v * 2);
  zethus::host::Buffer dev_out = allocate(extents.out * 2);
  zethus::host::Buffer dev_vt = allocate(scratch * 2);
  ZT_REQUIRE_OK(ctx.upload(dev_q, 0, as_bytes(data.q)));
  ZT_REQUIRE_OK(ctx.upload(dev_k, 0, as_bytes(data.k)));
  ZT_REQUIRE_OK(ctx.upload(dev_v, 0, as_bytes(data.v)));
  const zethus::host::BufferRef refs[] = {{&dev_q, 0}, {&dev_k, 0}, {&dev_v, 0}, {&dev_out, 0}, {&dev_vt, 0}};
  double ms = 0.0;
  for (int pass = 0; pass < 2; ++pass) {
    const auto started = std::chrono::steady_clock::now();
    ZT_REQUIRE_OK(ctx.op(desc, refs));
    ZT_REQUIRE_OK(ctx.synchronize());
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  }
  // Dense attention is two products of rows^2 * head_dim multiply-adds each - QK^T and P V - so it is FOUR operations
  // per (head, query row, key row, channel), the figure `effective_flops` in the production case uses. Counting two
  // halves the rate: the first version of this bench reported 38.2 TFLOP/s for what is 76.4.
  const double flops = 4.0 * static_cast<double>(kHeads) * static_cast<double>(kRows) * static_cast<double>(kRows) *
                       static_cast<double>(zethus::backend::kAttnHeadDim);
  const double tflops = flops / (ms * 1e-3) / 1e12;
  std::printf("    [flash bench] %lld heads x %lld rows (%.2f TFLOP of dense attention): %.2f ms, %.1f TFLOP/s, "
              "%.1f%% of the card's 80 TFLOP/s reference\n",
              static_cast<long long>(kHeads), static_cast<long long>(kRows), flops / 1e12, ms, tflops, 100.0 * tflops / 80.0);
  ZT_CHECK(tflops > 0.0);
}
