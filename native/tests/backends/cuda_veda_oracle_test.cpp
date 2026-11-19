// VEDA_SPARSE_ATTN (ABI 1.4) of the CUDA plugin against the kernel the engine defines it by, bit for bit.
//
// What is held. The ABI defines the operation by backend/engine/models/minimax_h3/veda/sparse_bf16.py: "a DEVICE backend answers with that reference's
// own bits on the same matrix hardware, or answers Unsupported: it is never approximated on a device". On an NVIDIA card those bits are the bits of
// the code Triton emits for the card, so this test runs that code. native/tools/h3_veda_oracle_sm120.py compiles the reference kernel for sm_120
// on the CPU (no GPU, no torch) and writes the module, <golden dir>/veda_sparse_bf16_sm120.cubin, with a .meta file naming the kernel, its launch
// shape and the Triton, ptxas and source it came from. This test loads that cubin through the driver API, launches it on the card next to the
// plugin's own zethus_veda_fwd_bf16 on identical random inputs, and compares EVERY byte of the two outputs, including the padding rows of a tile
// (which the operation leaves undefined, but which both kernels compute from zero rows the same way) and the gap a wider row stride leaves.
//
// What a pass means, and does not: the plugin is bit-identical to the Triton 3.9.0 / ptxas 12.9 sm_120a compile of the reference kernel on the card
// that ran it (the build's exact cell is in the receipt), for the tables and shapes below. Triton's lowering is version dependent (3.9 fuses the
// running row sum's multiply-add by default, 3.10 will not: the .meta file says which this was), so it is the claim for that cubin, not for every
// Triton. It says nothing about speed, about other cards, or about the engine's INT8 Veda kernel, which is a different arithmetic.
//
// The device cases skip themselves (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1, and skip when the cubin has not been
// generated (python native/tools/h3_veda_oracle_sm120.py). The throughput case also needs ZETHUS_VEDA_BENCH=1.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "veda_case.hpp"
#include "zethus/backend/host_attn.hpp"
#include "zethus/cuda/vendor.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using veda_case::Case;
using veda_case::Data;
using veda_case::Rows;
using veda_case::Table;

constexpr std::int64_t kHeadDim = backend::kAttnHeadDim;
// The oracle itself is held to the host reference, so that a mis-launched oracle (wrong parameter order, wrong strides) cannot make two wrong answers agree.
constexpr double kOracleVsHostRelL2 = 2e-3;   // the host reference rounds the probabilities to bf16 the same way
constexpr double kOracleVsExactRelL2 = 4e-3;  // exact double-precision softmax: the rounding of the probabilities is the whole difference (the dense kernel's bound)
constexpr unsigned kDefaultStaticShared = 48u * 1024u;

host::Plugin cuda_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

bool lease_held() { return zt::gpu_lease_held(); }

std::filesystem::path golden_dir() {
  const char* env = std::getenv("ZETHUS_GOLDEN_DIR");
  if (env != nullptr && *env != '\0') return std::filesystem::path(env);
  return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "Temp" / "golden";
}

// ----------------------------------------------------------------------------------------------------------------- the vendor stack

[[noreturn]] void fail(const std::string& message) { zt::fatal(__FILE__, __LINE__, message); }

const cuda::CudaRuntime& runtime() {
  const Result<const cuda::CudaRuntime*> loaded = cuda::load_cuda_runtime();
  if (!loaded) fail(std::string("the CUDA runtime did not load: ") + zt::error_text(loaded));
  return *loaded.value();
}

const cuda::CudaDriver& driver() {
  const Result<const cuda::CudaDriver*> loaded = cuda::load_cuda_driver();
  if (!loaded) fail(std::string("the CUDA driver entry points did not load: ") + zt::error_text(loaded));
  return *loaded.value();
}

void check(cudaError_t code, const char* what) {
  if (code == cudaSuccess) return;
  const cuda::CudaRuntime& rt = runtime();
  fail(std::string(what) + ": " + rt.get_error_name(code) + " (" + rt.get_error_string(code) + ")");
}

void check(CUresult code, const char* what) {
  if (code == CUDA_SUCCESS) return;
  const char* name = nullptr;
  const char* text = nullptr;
  const cuda::CudaDriver& drv = driver();
  if (drv.get_error_name != nullptr) drv.get_error_name(code, &name);
  if (drv.get_error_string != nullptr) drv.get_error_string(code, &text);
  fail(std::string(what) + ": " + (name != nullptr ? name : "CUDA driver error") + " (" + (text != nullptr ? text : "?") + ")");
}

// Device memory the oracle's launches use; freed with the object. (The plugin's buffers are opaque handles: the oracle cannot read them, so it gets a
// copy of the same bytes in memory of its own.)
class DeviceBytes {
 public:
  explicit DeviceBytes(std::size_t bytes) : bytes_(bytes) {
    check(runtime().malloc(&ptr_, std::max<std::size_t>(bytes, 16)), "cudaMalloc");
  }
  DeviceBytes(const DeviceBytes&) = delete;
  DeviceBytes& operator=(const DeviceBytes&) = delete;
  ~DeviceBytes() {
    if (ptr_ != nullptr) runtime().free(ptr_);
  }
  void* get() const { return ptr_; }
  void upload(const void* host, std::size_t bytes) {
    check(runtime().memcpy_async(ptr_, host, bytes, cudaMemcpyHostToDevice, nullptr), "cudaMemcpy (host to device)");
    check(runtime().stream_synchronize(nullptr), "cudaStreamSynchronize");
  }
  void download(void* host, std::size_t bytes) const {
    check(runtime().memcpy_async(host, ptr_, bytes, cudaMemcpyDeviceToHost, nullptr), "cudaMemcpy (device to host)");
    check(runtime().stream_synchronize(nullptr), "cudaStreamSynchronize");
  }
  template <class T>
  void upload(const std::vector<T>& v) {
    upload(v.data(), v.size() * sizeof(T));
  }
  template <class T>
  std::vector<T> fetch(std::size_t count) const {
    std::vector<T> out(count);
    download(out.data(), count * sizeof(T));
    return out;
  }

 private:
  void* ptr_{nullptr};
  std::size_t bytes_{0};
};

// ----------------------------------------------------------------------------------------------------------------- the oracle

struct Oracle {
  CUmodule module{nullptr};
  CUfunction function{nullptr};
  unsigned threads{0};
  unsigned shared{0};
  unsigned parameters{0};
  std::map<std::string, std::string> meta;
  std::string description;
  std::filesystem::path cubin_path;

  std::string value(const std::string& key) const {
    const auto found = meta.find(key);
    return found == meta.end() ? std::string("?") : found->second;
  }
};

std::map<std::string, std::string> read_meta(const std::filesystem::path& path) {
  std::map<std::string, std::string> out;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    const std::size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    out[line.substr(0, eq)] = line.substr(eq + 1);
  }
  return out;
}

// The oracle module, loaded once per process (a skip of the calling case when the cubin has not been generated).
const Oracle& oracle() {
  static std::unique_ptr<Oracle> loaded;
  if (loaded) return *loaded;
  const std::filesystem::path dir = golden_dir();
  const std::filesystem::path cubin = dir / "veda_sparse_bf16_sm120.cubin";
  const std::filesystem::path meta = dir / "veda_sparse_bf16_sm120.meta";
  if (!std::filesystem::is_regular_file(cubin) || !std::filesystem::is_regular_file(meta)) {
    ZT_SKIP("the oracle " + path_to_utf8(cubin) + " is absent (run python native/tools/h3_veda_oracle_sm120.py)");
  }
  auto o = std::make_unique<Oracle>();
  o->cubin_path = cubin;
  o->meta = read_meta(meta);
  o->threads = static_cast<unsigned>(std::strtoul(o->value("threads").c_str(), nullptr, 10));
  o->shared = static_cast<unsigned>(std::strtoul(o->value("shared_bytes").c_str(), nullptr, 10));
  o->parameters = static_cast<unsigned>(std::strtoul(o->value("parameters").c_str(), nullptr, 10));
  ZT_REQUIRE(o->threads > 0 && o->threads <= 1024);
  ZT_REQUIRE_EQ(o->parameters, 15u);  // seven pointers, five int32, one float32 and Triton's two scratch pointers
  const std::vector<std::uint8_t> bytes = zt::read_file(cubin);
  ZT_REQUIRE(!bytes.empty());
  // The module needs a current context: the runtime's first call makes the device's primary one current (the plugin uses the same one).
  check(runtime().set_device(0), "cudaSetDevice");
  check(runtime().free(nullptr), "cudaFree(0)");
  check(driver().module_load_data(&o->module, bytes.data()), "cuModuleLoadData (the oracle cubin)");
  check(driver().module_get_function(&o->function, o->module, o->value("entry").c_str()), "cuModuleGetFunction (the oracle's entry point)");
  if (o->shared > kDefaultStaticShared) {
    check(driver().func_set_attribute(o->function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(o->shared)),
          "cuFuncSetAttribute (dynamic shared memory)");
  }
  o->description = strf("Triton %s, ptxas %s, fp fusion %s, %u threads, %u bytes of dynamic shared memory, source sha256 %.12s, cubin sha256 %.12s",
                        o->value("triton").c_str(), o->value("ptxas").c_str(), o->value("fp_fusion").c_str(), o->threads, o->shared,
                        o->value("source_sha256").c_str(), o->value("cubin_sha256").c_str());
  loaded = std::move(o);
  return *loaded;
}

// The oracle's device arrays: a copy of the inputs, and its own output.
struct OracleRun {
  DeviceBytes q, k, v, out, index, count, valid;
  OracleRun(const Data& d, const std::vector<std::uint16_t>& sentinel)
      : q(d.q.size() * 2), k(d.k.size() * 2), v(d.v.size() * 2), out(sentinel.size() * 2), index(d.index.size() * 4), count(d.count.size() * 4),
        valid(d.valid.size() * 4) {
    q.upload(d.q);
    k.upload(d.k);
    v.upload(d.v);
    out.upload(sentinel);
    index.upload(d.index);
    count.upload(d.count);
    valid.upload(d.valid);
  }
};

void launch_oracle(const Oracle& o, const Data& d, OracleRun& r) {
  void* q = r.q.get();
  void* k = r.k.get();
  void* v = r.v.get();
  void* index = r.index.get();
  void* count = r.count.get();
  void* valid = r.valid.get();
  void* out = r.out.get();
  std::int32_t stride_n = static_cast<std::int32_t>(d.g.slot_stride);
  std::int32_t stride_h = static_cast<std::int32_t>(kHeadDim);
  std::int32_t stride_ih = static_cast<std::int32_t>(d.index_head_stride);
  std::int32_t stride_iq = static_cast<std::int32_t>(d.index_query_stride);
  std::int32_t n_tiles = static_cast<std::int32_t>(d.g.query_tiles);
  float qk_scale = d.g.scale_log2e;
  void* global_scratch = nullptr;
  void* profile_scratch = nullptr;
  void* params[] = {&q, &k, &v, &index, &count, &valid, &out, &stride_n, &stride_h, &stride_ih, &stride_iq, &n_tiles, &qk_scale, &global_scratch,
                    &profile_scratch};
  check(driver().launch_kernel(o.function, static_cast<unsigned>(d.g.query_tiles), static_cast<unsigned>(d.g.heads), 1, o.threads, 1, 1, o.shared, nullptr,
                               params, nullptr),
        "cuLaunchKernel (the oracle)");
}

// ----------------------------------------------------------------------------------------------------------------- the plugin

struct Placed {
  host::Buffer buffer;
};

Placed place(host::Context& ctx, const void* data, std::size_t size) {
  Result<host::Buffer> buffer = ctx.allocate(size + 64);
  if (!buffer) fail(std::string("allocate failed: ") + zt::error_text(buffer));
  Placed placed{std::move(buffer).value()};
  std::vector<std::byte> staged(size + 64, std::byte{0xA5});
  if (size > 0) std::memcpy(staged.data(), data, size);
  ZT_REQUIRE_OK(ctx.upload(placed.buffer, 0, std::span<const std::byte>(staged)));
  return placed;
}

template <class T>
Placed place(host::Context& ctx, const std::vector<T>& v) {
  return place(ctx, v.data(), v.size() * sizeof(T));
}

host::BufferRef ref(Placed& placed) { return host::BufferRef{&placed.buffer, 0}; }

// One plugin call through the ABI (the V^T scratch the ABI asks the caller for holds a NaN pattern: the kernel must not read it). `calls` back-to-back
// calls are made when timing; the output is read back after the last.
struct PluginRun {
  Placed q, k, v, out, vt, index, count, valid;
  zethus_op_desc desc;
  PluginRun(host::Context& ctx, const host::Plugin& plugin, const Data& d, const std::vector<std::uint16_t>& sentinel)
      : q(place(ctx, d.q)),
        k(place(ctx, d.k)),
        v(place(ctx, d.v)),
        out(place(ctx, sentinel)),
        vt(place(ctx, std::vector<std::uint16_t>(static_cast<std::size_t>(backend::veda_v_transpose_elements(d.g)), 0x7FC0u))),
        index(place(ctx, d.index)),
        count(place(ctx, d.count)),
        valid(place(ctx, d.valid)),
        desc(veda_case::descriptor(d)) {
    ZT_REQUIRE_OK(plugin.op_check(desc));
  }
  void run(host::Context& ctx) {
    const host::BufferRef refs[] = {ref(q), ref(k), ref(v), ref(out), ref(vt), ref(index), ref(count), ref(valid)};
    ZT_REQUIRE_OK(ctx.op(desc, refs));
  }
  std::vector<std::uint16_t> read(host::Context& ctx, std::size_t elements) {
    ZT_REQUIRE_OK(ctx.synchronize());
    std::vector<std::uint16_t> result(elements);
    ZT_REQUIRE_OK(ctx.download(out.buffer, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(result.data()), elements * sizeof(std::uint16_t))));
    return result;
  }
};

// ----------------------------------------------------------------------------------------------------------------- the comparison

struct Difference {
  std::size_t elements{0};
  std::size_t differing{0};
  std::size_t differing_rows{0};
  std::uint32_t max_ulp{0};  // the distance between two bf16 patterns of the same sign, in steps
  std::size_t gap_disturbed_oracle{0};  // elements past the heads of a row (a wider stride's gap) that did not keep the sentinel the buffer held
  std::size_t gap_disturbed_plugin{0};
  std::vector<std::string> first;
};

// The distance between two bf16 values in representable steps (a value and its neighbour are 1 apart); signs apart count as far.
std::uint32_t bf16_steps(std::uint16_t a, std::uint16_t b) {
  const auto ordered = [](std::uint16_t x) -> std::int32_t { return (x & 0x8000u) != 0 ? -static_cast<std::int32_t>(x & 0x7FFFu) : static_cast<std::int32_t>(x); };
  const std::int32_t d = ordered(a) - ordered(b);
  return static_cast<std::uint32_t>(d < 0 ? -d : d);
}

Difference compare_all(const Data& d, const std::vector<std::uint16_t>& oracle_out, const std::vector<std::uint16_t>& plugin_out) {
  Difference diff;
  diff.elements = oracle_out.size();
  ZT_REQUIRE_EQ(oracle_out.size(), plugin_out.size());
  const std::int64_t stride = d.g.slot_stride;
  const std::int64_t rows = d.g.query_rows;
  for (std::int64_t r = 0; r < rows; ++r) {
    bool row_differs = false;
    for (std::int64_t col = 0; col < stride; ++col) {
      const std::size_t at = static_cast<std::size_t>(r * stride + col);
      if (at >= oracle_out.size()) break;
      if (col >= d.g.heads * kHeadDim) {
        if (oracle_out[at] != 0xA5A5u) ++diff.gap_disturbed_oracle;
        if (plugin_out[at] != 0xA5A5u) ++diff.gap_disturbed_plugin;
        continue;
      }
      if (oracle_out[at] == plugin_out[at]) continue;
      row_differs = true;
      ++diff.differing;
      diff.max_ulp = std::max(diff.max_ulp, bf16_steps(oracle_out[at], plugin_out[at]));
      if (diff.first.size() < 8) {
        const std::int64_t tile = r / backend::kAttnTile;
        diff.first.push_back(strf("row %lld (tile %lld, row %lld of %d real) head %lld channel %lld: oracle 0x%04x (%.9g), plugin 0x%04x (%.9g)",
                                  static_cast<long long>(r), static_cast<long long>(tile), static_cast<long long>(r % backend::kAttnTile),
                                  d.valid[static_cast<std::size_t>(tile)], static_cast<long long>(col / kHeadDim), static_cast<long long>(col % kHeadDim),
                                  oracle_out[at], static_cast<double>(bf16_to_f32(oracle_out[at])), plugin_out[at],
                                  static_cast<double>(bf16_to_f32(plugin_out[at]))));
      }
    }
    if (row_differs) ++diff.differing_rows;
  }
  return diff;
}

// The oracle and the host reference over the real rows: the oracle must be a plausible attention at all, or two wrong answers could agree.
double oracle_vs_host(const Data& d, const std::vector<std::uint16_t>& oracle_out) {
  const backend::AttnExtents e = backend::attn_extents(d.g);
  std::vector<std::uint16_t> host_out(static_cast<std::size_t>(e.out), 0xA5A5u);
  backend::AttnTensors tensors;
  tensors.q = d.q.data();
  tensors.k = d.k.data();
  tensors.v = d.v.data();
  tensors.out = host_out.data();
  tensors.index = d.index.data();
  tensors.count = d.count.data();
  tensors.valid = d.valid.data();
  ZT_REQUIRE_OK(backend::host_veda_sparse_attn(d.g, tensors, e));
  const std::vector<std::uint8_t> keep = backend::attn_output_rows(d.g, d.valid.data());
  double diff = 0.0;
  double norm = 0.0;
  for (std::size_t at = 0; at < host_out.size() && at < oracle_out.size(); ++at) {
    if (at < keep.size() && keep[at] == 0) continue;
    const std::int64_t col = static_cast<std::int64_t>(at) % d.g.slot_stride;
    if (col >= d.g.heads * kHeadDim) continue;
    const double want = static_cast<double>(bf16_to_f32(host_out[at]));
    const double got = static_cast<double>(bf16_to_f32(oracle_out[at]));
    diff += (got - want) * (got - want);
    norm += want * want;
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : (diff > 0.0 ? 1.0 : 0.0);
}

// The oracle against exact double-precision attention on rows sampled across the output (the host reference is a CPU loop that is hours at full size):
// the first and last row of a tile, a row in the middle of one and the last real row, for a head at each end and one in the middle.
double oracle_vs_exact_rows(const Data& d, const std::vector<std::uint16_t>& oracle_out) {
  double diff = 0.0;
  double norm = 0.0;
  std::vector<double> want(static_cast<std::size_t>(kHeadDim));
  const std::int64_t tiles = d.g.query_tiles;
  const std::int64_t heads[] = {0, d.g.heads / 2, d.g.heads - 1};
  const std::int64_t tile_ids[] = {0, tiles / 3, tiles / 2, tiles - 1};
  for (const std::int64_t head : heads) {
    for (const std::int64_t tile : tile_ids) {
      const std::int32_t real = d.valid[static_cast<std::size_t>(tile)];
      const std::int64_t offsets[] = {0, real / 2, real - 1};
      for (const std::int64_t offset : offsets) {
        if (offset < 0 || offset >= real) continue;
        const std::int64_t row = tile * backend::kAttnTile + offset;
        veda_case::exact_row(d, head, row, want.data());
        for (std::int64_t c = 0; c < kHeadDim; ++c) {
          const double got = static_cast<double>(bf16_to_f32(oracle_out[static_cast<std::size_t>(row * d.g.slot_stride + head * kHeadDim + c)]));
          diff += (got - want[static_cast<std::size_t>(c)]) * (got - want[static_cast<std::size_t>(c)]);
          norm += want[static_cast<std::size_t>(c)] * want[static_cast<std::size_t>(c)];
        }
      }
    }
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : (diff > 0.0 ? 1.0 : 0.0);
}

// `host_reference` is whether the oracle is also held to the host reference (too slow on the full-size case: it is a CPU double-precision loop).
void expect_bit_identical(host::Context& ctx, const host::Plugin& plugin, const Case& c, bool host_reference = true) {
  const Oracle& o = oracle();
  const Data d = veda_case::make(c);
  const backend::AttnExtents e = backend::attn_extents(d.g);
  const std::vector<std::uint16_t> sentinel(static_cast<std::size_t>(e.out), 0xA5A5u);

  OracleRun reference(d, sentinel);
  launch_oracle(o, d, reference);
  check(runtime().stream_synchronize(nullptr), "the oracle's launch");
  const std::vector<std::uint16_t> oracle_out = reference.out.fetch<std::uint16_t>(sentinel.size());

  PluginRun device(ctx, plugin, d, sentinel);
  device.run(ctx);
  const std::vector<std::uint16_t> plugin_out = device.read(ctx, sentinel.size());

  const Difference diff = compare_all(d, oracle_out, plugin_out);
  const double plausible = host_reference ? oracle_vs_host(d, oracle_out) : oracle_vs_exact_rows(d, oracle_out);
  std::printf("    [veda %-44s] %lld head(s) x %lld tile(s), stride +%lld, kept %lld of %lld tile pairs: %zu outputs, %zu differ in %zu row(s) (max %u bf16 steps); "
              "oracle vs %s rel L2 %.2e, gap disturbed: oracle %zu, plugin %zu\n",
              c.name, static_cast<long long>(c.heads), static_cast<long long>(c.tiles), static_cast<long long>(c.row_pad),
              static_cast<long long>(d.kept_pairs), static_cast<long long>(d.possible_pairs), diff.elements, diff.differing, diff.differing_rows,
              diff.max_ulp, host_reference ? "host" : "exact (sampled rows)", plausible, diff.gap_disturbed_oracle, diff.gap_disturbed_plugin);
  for (const std::string& line : diff.first) std::printf("        %s\n", line.c_str());
  ZT_CHECK(plausible <= (host_reference ? kOracleVsHostRelL2 : kOracleVsExactRelL2));
  ZT_CHECK_EQ(diff.differing, 0u);
  ZT_CHECK_EQ(diff.gap_disturbed_oracle, 0u);
  ZT_CHECK_EQ(diff.gap_disturbed_plugin, 0u);
}

host::Context make_context(const host::Plugin& plugin) {
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  return std::move(created).value();
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------- on the device

ZT_TEST(cuda_veda_oracle, the_oracle_is_the_reference_kernel_compiled_for_the_card_and_says_what_it_is) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const Oracle& o = oracle();
  std::printf("    [veda oracle] %s: %s\n", path_to_utf8(o.cubin_path).c_str(), o.description.c_str());
  ZT_CHECK_EQ(o.value("entry"), std::string("_sparse_attention_kernel"));
  ZT_CHECK_EQ(o.value("capability"), std::string("120"));
  ZT_CHECK_EQ(o.value("source"), std::string("backend/engine/models/minimax_h3/veda/sparse_bf16.py"));
  // The source the cubin came from is the one in this tree: a stale oracle must not vouch for an edited reference.
  const std::filesystem::path source = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "backend" / "engine" / "models" / "minimax_h3" / "veda" / "sparse_bf16.py";
  const std::vector<std::uint8_t> bytes = zt::read_file(source);
  ZT_REQUIRE(!bytes.empty());
  ZT_CHECK_EQ(sha256_hex(bytes), o.value("source_sha256"));
}

ZT_TEST(cuda_veda_oracle, whole_tiles_over_dense_and_interleaved_tables_are_bit_identical_to_the_reference_kernel) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  host::Context ctx = make_context(plugin);
  const Case cases[] = {
      {"one head, one tile", 1, 1, 0, 1.0f, 101},
      {"two heads, one tile", 2, 1, 0, 1.0f, 102},
      {"one head, four tiles, every tile kept", 1, 4, 0, 1.0f, 103, Table::Dense, Rows::Whole, 100},
      {"three heads, six tiles, 35% kept", 3, 6, 0, 1.0f, 104},
      {"interleaved [T, H, T] table, 3 heads, 7 tiles", 3, 7, 0, 1.0f, 105, Table::Interleaved},
      {"four heads, 24 tiles, 25% kept", 4, 24, 0, 1.0f, 106, Table::Dense, Rows::Whole, 25},
  };
  for (const Case& c : cases) expect_bit_identical(ctx, plugin, c);
}

ZT_TEST(cuda_veda_oracle, ragged_tiles_and_lists_that_are_empty_are_bit_identical_to_the_reference_kernel) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  host::Context ctx = make_context(plugin);
  // Tiles of 1, 31, 32, 33, 64, 127, 100 and 0 real rows (the key blocks that are cut at every place a block of 32 can be), a random mix, and rows
  // whose list is empty (the guard against a divide by zero).
  const Case cases[] = {
      {"ragged: 1, 31, 32, 33, 64, 127, 100, 0 rows", 2, 9, 0, 1.0f, 111, Table::Dense, Rows::Ragged, 60},
      {"ragged, interleaved table", 3, 10, 0, 1.0f, 112, Table::Interleaved, Rows::Ragged, 50},
      {"random rows per tile, 3 heads", 3, 8, 0, 1.0f, 113, Table::Dense, Rows::Random, 50},
      {"random rows per tile, empty lists", 3, 8, 0, 1.0f, 114, Table::Dense, Rows::Random, 50, true},
      {"whole tiles, empty lists", 2, 6, 0, 1.0f, 115, Table::Dense, Rows::Whole, 40, true},
  };
  for (const Case& c : cases) expect_bit_identical(ctx, plugin, c);
}

ZT_TEST(cuda_veda_oracle, a_peaked_or_a_flat_softmax_is_bit_identical_to_the_reference_kernel) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  host::Context ctx = make_context(plugin);
  // Amplitude 4 and 6 spread the scaled scores over tens of units: one key outweighs the rest and a later block overturns the running maximum (the
  // accumulator and the row sum are rescaled by alpha). Amplitude 0.02 makes every probability almost 1: the sums are long and the bf16 rounding of
  // the probabilities decides the answer.
  const Case cases[] = {
      {"amplitude 4, 2 heads, 8 tiles", 2, 8, 0, 4.0f, 121, Table::Dense, Rows::Whole, 60},
      {"amplitude 6, ragged, 2 heads, 9 tiles", 2, 9, 0, 6.0f, 122, Table::Dense, Rows::Ragged, 60},
      {"amplitude 0.02, 2 heads, 8 tiles", 2, 8, 0, 0.02f, 123, Table::Dense, Rows::Whole, 60},
  };
  for (const Case& c : cases) expect_bit_identical(ctx, plugin, c);
}

ZT_TEST(cuda_veda_oracle, a_row_wider_than_its_heads_and_implicit_table_strides_are_bit_identical_to_the_reference_kernel) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  host::Context ctx = make_context(plugin);
  // The oracle is told the row stride is a multiple of 16 (as production's tensors are), so the gap is a multiple of 16 elements; the plugin's own
  // requirement is a multiple of 8. The gap holds 0xA5A5 in both outputs and must keep it.
  const Case cases[] = {
      {"stride + 16, 2 heads, 5 tiles", 2, 5, 16, 1.0f, 131, Table::Dense, Rows::Whole, 50},
      {"stride + 128, ragged, interleaved table", 2, 6, 128, 1.0f, 132, Table::Interleaved, Rows::Ragged, 50},
      {"stride + 2048, 1 head, 3 tiles", 1, 3, 2048, 1.0f, 133, Table::Dense, Rows::Whole, 70},
  };
  for (const Case& c : cases) expect_bit_identical(ctx, plugin, c);
}

ZT_TEST(cuda_veda_oracle, the_fl2va_step_shape_is_bit_identical_to_the_reference_kernel_at_full_size) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  host::Context ctx = make_context(plugin);
  // The shape a 124-frame 832x480 clip has in a FL2VA step: 56 heads and 14,884 rows, 116 whole tiles and one of 36 real rows, 12% of the tile pairs
  // kept: 107 million outputs. One float32 step in the running sum moves a bf16 output in about one of a million (the mutations that changed the
  // sum's order, its fused multiply-add or the division each moved between 4 and 135 of the 5.5 million outputs of the cases above), so this is
  // where a rounding that is almost right stops being invisible. The host reference is not computed here (hours of double precision on a CPU).
  const Case full{"FL2VA step: 56 heads, 117 tiles (116 + 36 rows)", 56, 117, 0, 1.0f, 151, Table::Dense, Rows::Tail, 12};
  expect_bit_identical(ctx, plugin, full, false);
}

ZT_TEST(cuda_veda_oracle, throughput_of_both_kernels_at_the_fl2va_step_shape_is_reported) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const char* enabled = std::getenv("ZETHUS_VEDA_BENCH");
  if (enabled == nullptr || std::string(enabled) != "1") ZT_SKIP("set ZETHUS_VEDA_BENCH=1 to time the kernels");
  const Oracle& o = oracle();
  const host::Plugin plugin = cuda_plugin();
  host::Context ctx = make_context(plugin);

  // 56 heads x 120 tiles (15,360 rows: a 124-frame clip at 832x480 is 14,884 real rows in 117 tiles of 128, so this is the neighbouring whole-tile
  // size), at three keep rates. The flops counted are the sparse ones: for every kept pair of tiles, 128 query rows x (up to) 128 key rows x 128
  // channels x 2 for QK^T and again for PV.
  const int keep_rates[] = {10, 25, 100};
  for (const int keep : keep_rates) {
    Case c{"fl2va step shape", 56, 120, 0, 1.0f, 141, Table::Dense, Rows::Whole, keep};
    const Data d = veda_case::make(c);
    const backend::AttnExtents e = backend::attn_extents(d.g);
    const std::vector<std::uint16_t> sentinel(static_cast<std::size_t>(e.out), 0xA5A5u);
    OracleRun reference(d, sentinel);
    PluginRun device(ctx, plugin, d, sentinel);
    constexpr int kCalls = 5;
    launch_oracle(o, d, reference);  // warm up: the module's first launch and the clocks
    check(runtime().stream_synchronize(nullptr), "the oracle's warm-up");
    device.run(ctx);
    ZT_REQUIRE_OK(ctx.synchronize());

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kCalls; ++i) launch_oracle(o, d, reference);
    check(runtime().stream_synchronize(nullptr), "the oracle's timed launches");
    const double oracle_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kCalls;

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kCalls; ++i) device.run(ctx);
    ZT_REQUIRE_OK(ctx.synchronize());
    const double plugin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kCalls;

    const double flops = static_cast<double>(d.kept_pairs) * 128.0 * 128.0 * 128.0 * 4.0;
    std::printf("    [veda bench] 56 heads x 120 tiles, %d%% kept (%lld pairs, %.1f GFLOP): Triton oracle %.2f ms (%.1f TFLOP/s), plugin %.2f ms (%.1f TFLOP/s), "
                "plugin / oracle %.2fx\n",
                keep, static_cast<long long>(d.kept_pairs), flops * 1e-9, oracle_ms, flops / (oracle_ms * 1e9), plugin_ms, flops / (plugin_ms * 1e9),
                plugin_ms / oracle_ms);
  }
}
