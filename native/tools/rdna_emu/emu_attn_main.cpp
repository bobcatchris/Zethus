// Runs the HIP plugin's two attention code objects (backend/app/kernels/src/zethus_attn_entry.hip: dense flash and Veda block-sparse) on the host through
// rdna_emu and compares the result with the project's host reference (native/backends/common/src/host_attn.cpp), the oracle hip_veda_test holds the
// device to. run_attn_emu.py builds this file once per architecture (-DEMU_GFX=11 with the RDNA3 sources, 12 with the RDNA4 ones), writes the case
// directory it reads, and reads the verdict this prints.
//
// What is mirrored from the plugin and what is not
//   The launches are the ones zethus_attn_hip.cpp makes: the same plans (zethus_attn_args.h), the same entry points, the same argument order. The
//   device buffers are host buffers. Nothing here opens a GPU, links a HIP runtime or needs a device.
//
// A case directory holds meta.txt (key=value lines) and raw little-endian files: q.bin k.bin v.bin (bf16), and for Veda index.bin count.bin valid.bin
// (int32). The reference output goes to ref.bin and the emulated kernels' output to out.bin.
#include <sys/stat.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "hip/hip_runtime.h"   // the emulator's, found first on the include path

// The kernel sources, as run_attn_emu.py adapted them (asm pins removed, the dynamic shared array bound to the emulator's).
#include "zethus_attn_entry.hip"

#include "zethus/backend/host_attn.hpp"
#include "zethus_attn_args.h"

namespace {

namespace zb = zethus::backend;
namespace za = zethus::attn;

using Meta = std::map<std::string, std::string>;

[[noreturn]] void die(const std::string& what) {
  std::fprintf(stderr, "emu_attn: %s\n", what.c_str());
  std::exit(2);
}

Meta read_meta(const std::string& dir) {
  std::ifstream in(dir + "/meta.txt");
  if (!in) die("cannot read " + dir + "/meta.txt");
  Meta m;
  std::string line;
  while (std::getline(in, line)) {
    const auto eq = line.find('=');
    if (eq == std::string::npos) continue;
    m[line.substr(0, eq)] = line.substr(eq + 1);
  }
  return m;
}

long long meta_int(const Meta& m, const char* key, long long fallback, bool required = false) {
  const auto it = m.find(key);
  if (it == m.end()) {
    if (required) die(std::string("meta.txt has no ") + key);
    return fallback;
  }
  return std::stoll(it->second);
}

// 64-byte aligned, zero filled: the kernels load 16 bytes at a time
template <class T>
struct Buffer {
  T* p{nullptr};
  std::size_t n{0};
  Buffer() = default;
  explicit Buffer(std::size_t count) { alloc(count); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { std::free(p); }
  void alloc(std::size_t count) {
    std::free(p);
    n = count;
    const std::size_t bytes = ((count * sizeof(T) + 63) / 64 + 1) * 64;
    p = static_cast<T*>(std::aligned_alloc(64, bytes));
    std::memset(p, 0, bytes);
  }
  T* data() { return p; }
  const T* data() const { return p; }
};

template <class T>
void read_file(const std::string& path, Buffer<T>& into, std::size_t expect_count) {
  std::ifstream in(path, std::ios::binary);
  if (!in) die("cannot read " + path);
  into.alloc(expect_count);
  in.read(reinterpret_cast<char*>(into.p), static_cast<std::streamsize>(expect_count * sizeof(T)));
  if (static_cast<std::size_t>(in.gcount()) != expect_count * sizeof(T)) die(path + " is shorter than the geometry says");
}

template <class T>
void write_file(const std::string& path, const T* data, std::size_t count) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
}

std::set<long long> parse_list(const std::string& s) {
  std::set<long long> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) out.insert(std::stoll(tok));
  }
  return out;
}

struct Options {
  std::string op, dir;
  std::set<long long> heads, qtiles;   // restrict the emulated CTAs (empty = all)
  double bound{1e-4};
  bool poison_check{true};
};

void print_verdict(const char* label, const zb::AttnComparison& c, double bound, double seconds) {
  const bool ok = c.elements > 0 && c.rel_l2 <= bound;
  const auto& st = rdna_emu::state().stats;
  std::printf("RESULT %s elements=%llu rel_l2=%.3e bound=%.1e differing_bits=%llu max_abs=%.3e peak=%.3e blocks=%llu wmma=%llu collectives=%llu barriers=%llu "
              "seconds=%.1f %s\n",
              label, static_cast<unsigned long long>(c.elements), c.rel_l2, bound, static_cast<unsigned long long>(c.differing_bits), c.max_abs, c.peak,
              static_cast<unsigned long long>(st.blocks), static_cast<unsigned long long>(st.wmma), static_cast<unsigned long long>(st.wave_collectives),
              static_cast<unsigned long long>(st.barriers), seconds, ok ? "PASS" : "FAIL");
  std::fflush(stdout);
}

// ------------------------------------------------------------------------------------------------------------------------------------- Veda
int run_veda(const Options& opt, const Meta& meta) {
  zb::AttnGeometry g;
  g.heads = meta_int(meta, "heads", 0, true);
  g.query_rows = meta_int(meta, "query_rows", 0, true);
  g.query_tiles = meta_int(meta, "query_tiles", 0, true);
  g.slot_stride = meta_int(meta, "slot_stride", g.heads * 128);
  g.index_head_stride = meta_int(meta, "index_head_stride", 0, true);
  g.index_query_stride = meta_int(meta, "index_query_stride", 0, true);
  g.head_group = static_cast<std::int32_t>(meta_int(meta, "head_group", 1));
  const std::uint32_t scale_bits = static_cast<std::uint32_t>(meta_int(meta, "scale_bits", 0, true));
  std::memcpy(&g.scale_log2e, &scale_bits, 4);
  if (zethus::Status s = zb::attn_geometry_check(g); !s.ok()) die("the geometry is refused: " + s.error().message);

  const zb::AttnExtents e = zb::attn_extents(g);
  Buffer<std::uint16_t> q, k, v, out(e.out), ref(e.out);
  Buffer<std::int32_t> index, count, valid;
  read_file(opt.dir + "/q.bin", q, e.q);
  read_file(opt.dir + "/k.bin", k, e.k);
  read_file(opt.dir + "/v.bin", v, e.v);
  read_file(opt.dir + "/index.bin", index, e.index);
  read_file(opt.dir + "/count.bin", count, e.count);
  read_file(opt.dir + "/valid.bin", valid, e.valid);

  zb::AttnTensors t;
  t.q = q.data();
  t.k = k.data();
  t.v = v.data();
  t.out = ref.data();
  t.index = index.data();
  t.count = count.data();
  t.valid = valid.data();
  if (zethus::Status s = zb::host_veda_sparse_attn(g, t, e); !s.ok()) die("the host reference failed: " + s.error().message);

  Buffer<std::uint16_t> scratch(static_cast<std::size_t>(zb::veda_v_transpose_elements(g)));
  const int heads = static_cast<int>(g.heads), tiles = static_cast<int>(g.query_tiles), rows = static_cast<int>(g.query_rows);
  const int head_group = g.head_group;
  const auto transpose_plan = za::veda_transpose_plan(g.query_rows, g.heads);
  const auto forward_plan = za::veda_forward_plan(g.query_tiles, g.heads);

  const auto start = std::chrono::steady_clock::now();
  rdna_emu::launch("zethus_veda_v_transpose_bf16", dim3(transpose_plan.blocks_x, transpose_plan.blocks_y), dim3(transpose_plan.threads), transpose_plan.shared_bytes,
                   [&] {
                     za::veda_source::zethus_veda_v_transpose_bf16(v.data(), scratch.data(), heads, rows, rows, g.slot_stride, 128);
                   });
  // the kernel's own CTA order (grid_x = tiles * heads; groups of head_group heads sweep the query tiles together, last tile first), decoded to filter
  const auto selected = [&](const dim3& b) {
    if (opt.heads.empty() && opt.qtiles.empty()) return true;
    const long long hg_total = head_group < 1 ? 1 : head_group;
    const long long grp = b.x / (tiles * hg_total);
    const long long rem = b.x - grp * (tiles * hg_total);
    const long long hg = std::min<long long>(hg_total, heads - grp * hg_total);
    const long long qrev = rem / hg;
    const long long qtile = tiles - 1 - qrev;
    const long long h = grp * hg_total + (rem - qrev * hg);
    return (opt.heads.empty() || opt.heads.count(h) != 0) && (opt.qtiles.empty() || opt.qtiles.count(qtile) != 0);
  };
  rdna_emu::launch(
      "zethus_veda_fwd_bf16", dim3(forward_plan.blocks_x), dim3(forward_plan.threads), forward_plan.shared_bytes,
      [&] {
        za::veda_source::zethus_veda_fwd_bf16(q.data(), k.data(), scratch.data(), out.data(), index.data(), count.data(), valid.data(), heads, tiles, rows,
                                              head_group, g.slot_stride, g.index_head_stride, g.index_query_stride, g.scale_log2e);
      },
      selected);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

  // the rows the comparison reads: real rows of every tile, restricted to the heads and tiles that were emulated
  std::vector<std::uint8_t> keep = zb::attn_output_rows(g, valid.data());
  if (!opt.heads.empty() || !opt.qtiles.empty()) {
    for (std::int64_t row = 0; row < g.query_rows; ++row) {
      const bool tile_in = opt.qtiles.empty() || opt.qtiles.count(row / 128) != 0;
      for (std::int64_t h = 0; h < g.heads; ++h) {
        const bool in = tile_in && (opt.heads.empty() || opt.heads.count(h) != 0);
        if (!in) std::memset(keep.data() + row * g.slot_stride + h * 128, 0, 128);
      }
    }
  }
  write_file(opt.dir + "/out.bin", out.data(), e.out);
  write_file(opt.dir + "/ref.bin", ref.data(), e.out);
  print_verdict("veda", zb::compare_bf16(out.data(), ref.data(), keep.data(), e.out), opt.bound, seconds);
  return 0;
}

// ------------------------------------------------------------------------------------------------------------------------------------- dense flash
int run_flash(const Options& opt, const Meta& meta) {
  zb::AttnGeometry g;
  g.heads = meta_int(meta, "heads", 0, true);
  g.query_rows = meta_int(meta, "query_rows", 0, true);
  g.key_rows = meta_int(meta, "key_rows", 0);
  g.batch = meta_int(meta, "batch", 1);
  g.query_tiles = (g.query_rows + 127) / 128;
  // Heads of 128, or of 64 for the dense forward (ABI 1.17; flash_rdna4.hip only, so a gfx11 build has no such entry point and refuses the case).
  g.head_dim = meta_int(meta, "head_dim", zb::kAttnHeadDim);
  const std::int64_t head_dim = g.head_dim;
  g.slot_stride = meta_int(meta, "slot_stride", g.heads * head_dim);
  g.head_group = static_cast<std::int32_t>(meta_int(meta, "head_group", 1));
  const std::uint32_t scale_bits = static_cast<std::uint32_t>(meta_int(meta, "scale_bits", 0, true));
  std::memcpy(&g.scale_log2e, &scale_bits, 4);
  const bool narrow = head_dim == zb::kAttnFlashNarrowHeadDim;
#if !defined(ZETHUS_ATTN_FLASH_NARROW)
  if (narrow) die("this image has no kernel for heads of 64 (flash_rdna4.hip only)");
#endif
  if (zethus::Status s = zb::attn_geometry_check(g, true); !s.ok()) die("the geometry is refused: " + s.error().message);

  const zb::AttnExtents e = zb::attn_extents(g);
  Buffer<std::uint16_t> q, k, v, out(e.out), ref(e.out);
  read_file(opt.dir + "/q.bin", q, e.q);
  read_file(opt.dir + "/k.bin", k, e.k);
  read_file(opt.dir + "/v.bin", v, e.v);
  zb::AttnTensors t;
  t.q = q.data();
  t.k = k.data();
  t.v = v.data();
  t.out = ref.data();
  if (zethus::Status s = zb::host_flash_attn(g, t, e); !s.ok()) die("the host reference failed: " + s.error().message);

  Buffer<std::uint16_t> scratch(static_cast<std::size_t>(zb::flash_v_transpose_elements(g)));
  const std::int64_t query_rows = g.query_rows, key_rows = zb::attn_key_rows(g);
  const int heads = static_cast<int>(g.heads);
  const int query_rows_i = static_cast<int>(query_rows), key_rows_i = static_cast<int>(key_rows);
  const int key_rows_pad = static_cast<int>((key_rows + 63) / 64 * 64);
  const int head_group = g.head_group;
  const std::int64_t row_stride = g.slot_stride, head_stride = head_dim;
  const std::int64_t query_batch_stride = query_rows * row_stride, key_batch_stride = key_rows * row_stride;
  const auto transpose_plan = za::flash_transpose_plan(key_rows, g.heads, g.batch);
  const auto forward_plan = za::flash_forward_plan(g.query_tiles, g.heads, g.batch, head_dim);

  const auto start = std::chrono::steady_clock::now();
  rdna_emu::launch(narrow ? "zethus_flash_v_transpose_d64_bf16" : "zethus_flash_v_transpose_bf16",
                   dim3(transpose_plan.blocks_x, transpose_plan.blocks_y), dim3(transpose_plan.threads), transpose_plan.shared_bytes, [&] {
#if defined(ZETHUS_ATTN_FLASH_NARROW)
                     if (narrow) {
                       zethus_flash_v_transpose_d64_bf16(v.data(), scratch.data(), heads, key_rows_i, key_rows_pad, key_batch_stride, row_stride,
                                                         head_stride);
                       return;
                     }
#endif
                     zethus_flash_v_transpose_bf16(v.data(), scratch.data(), heads, key_rows_i, key_rows_pad, key_batch_stride, row_stride, head_stride);
                   });
  // grid x = query tiles * heads in groups of head_group heads; y = batch
  const int nqt = static_cast<int>(g.query_tiles);
  const auto selected = [&](const dim3& b) {
    if (opt.heads.empty() && opt.qtiles.empty()) return true;
    const long long hg_total = head_group < 1 ? 1 : head_group;
    const long long grp = b.x / (nqt * hg_total);
    const long long rem = b.x - grp * (nqt * hg_total);
    const long long hg = std::min<long long>(hg_total, heads - grp * hg_total);
    const long long qtile = rem / hg;
    const long long h = grp * hg_total + (rem - qtile * hg);
    return (opt.heads.empty() || opt.heads.count(h) != 0) && (opt.qtiles.empty() || opt.qtiles.count(qtile) != 0);
  };
  rdna_emu::launch(
      narrow ? "zethus_flash_fwd_d64_bf16" : "zethus_flash_fwd_bf16", dim3(forward_plan.blocks_x, forward_plan.blocks_y), dim3(forward_plan.threads),
      forward_plan.shared_bytes,
      [&] {
#if defined(ZETHUS_ATTN_FLASH_NARROW)
        if (narrow) {
          zethus_flash_fwd_d64_bf16(q.data(), k.data(), scratch.data(), out.data(), heads, query_rows_i, key_rows_i, key_rows_pad, head_group,
                                    query_batch_stride, row_stride, head_stride, key_batch_stride, row_stride, head_stride, query_batch_stride,
                                    row_stride, head_stride, g.scale_log2e);
          return;
        }
#endif
        zethus_flash_fwd_bf16(q.data(), k.data(), scratch.data(), out.data(), heads, query_rows_i, key_rows_i, key_rows_pad, head_group, query_batch_stride,
                              row_stride, head_stride, key_batch_stride, row_stride, head_stride, query_batch_stride, row_stride, head_stride,
                              g.scale_log2e);
      },
      selected);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

  std::vector<std::uint8_t> keep = zb::attn_output_rows(g, nullptr);
  if (!opt.heads.empty() || !opt.qtiles.empty()) {
    for (std::int64_t row = 0; row < g.batch * g.query_rows; ++row) {
      const bool tile_in = opt.qtiles.empty() || opt.qtiles.count((row % g.query_rows) / 128) != 0;
      for (std::int64_t h = 0; h < g.heads; ++h) {
        const bool in = tile_in && (opt.heads.empty() || opt.heads.count(h) != 0);
        if (!in) std::memset(keep.data() + row * g.slot_stride + h * head_dim, 0, static_cast<std::size_t>(head_dim));
      }
    }
  }
  write_file(opt.dir + "/out.bin", out.data(), e.out);
  write_file(opt.dir + "/ref.bin", ref.data(), e.out);
  print_verdict("flash", zb::compare_bf16(out.data(), ref.data(), keep.data(), e.out), opt.bound, seconds);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) die("missing value after " + a);
      return argv[++i];
    };
    if (a == "--op") opt.op = next();
    else if (a == "--dir") opt.dir = next();
    else if (a == "--heads") opt.heads = parse_list(next());
    else if (a == "--qtiles") opt.qtiles = parse_list(next());
    else if (a == "--bound") opt.bound = std::stod(next());
    else die("unknown argument " + a);
  }
  if (opt.dir.empty() || (opt.op != "veda" && opt.op != "flash")) die("usage: emu_attn --op veda|flash --dir <case dir> [--heads a,b] [--qtiles a,b] [--bound x]");
  const Meta meta = read_meta(opt.dir);
  return opt.op == "veda" ? run_veda(opt, meta) : run_flash(opt, meta);
}
