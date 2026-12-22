// ABI 1.26 fused Prompt+ stage kinds (QWEN_GDN_CONV, QWEN_GDN_HEADS, QWEN_ATTN_PREP, QWEN_ATTN_CORE)
// on the card, held to the host references in backends/common (the same math the host stage of
// qwen9b_text.cpp runs, position by position). These four kernels are the 94.5% of the enhance job the
// GEMVs never touched: the whole per-layer scan and attention, submitted once per layer per forward.
//
// The two sides do not agree bit for bit by design (the host accumulates in double); the bound is
// relative to the reference's own range, tight enough that a wrong head, a wrong tiled index, or a
// missed RoPE pair cannot pass.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <thread>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zt_test.hpp"

using namespace zethus;
using zethus::host::BufferRef;

namespace {

namespace fs = std::filesystem;

fs::path plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return fs::path(env);
  return fs::path(ZETHUS_BIN_DIR);
}

host::Plugin load_plugin(const char* name) {
  Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(plugin_dir(), name));
  if (!plugin) {
    if (plugin.error().code == Errc::Version) {
      ZT_SKIP(std::string("the ") + name + " plugin in " + plugin_dir().string() + " was built for another ABI revision (" + plugin.error().message + ")");
    }
    zt::fatal(__FILE__, __LINE__, std::string("loading the ") + name + " plugin failed: " + zt::error_text(plugin));
  }
  return std::move(plugin).value();
}

struct Device {
  host::Plugin plugin;
  host::Context ctx;
  Device() : plugin(load_plugin("hip")), ctx(make_context(plugin)) {}
  static host::Context make_context(const host::Plugin& plugin) {
    Result<host::Context> created = plugin.create_context(0);
    ZT_REQUIRE_OK(created);
    return std::move(created).value();
  }
};

Device& device() {
  static Device d;
  return d;
}

struct XorShift {
  std::uint64_t s;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<std::uint32_t>(s >> 16);
  }
};

// One arena holding every operand, uploaded once; each tensor sits on a 64-byte island. The device
// buffer is allocated at upload time, when the host side knows its final size.
struct Arena {
  std::vector<std::byte> host;
  std::vector<std::uint64_t> off;
  host::Buffer buf;
  Arena() : buf(alloc(16)) {}
  std::size_t add(std::uint64_t bytes) {  // returns the tensor's index; BufferRef wants off[idx]
    const std::uint64_t at = ((host.size() + 63) / 64) * 64;
    off.push_back(at);
    host.resize(at + bytes, std::byte{0x5A});
    return off.size() - 1;
  }
  static host::Buffer alloc(std::uint64_t bytes) {
    Result<host::Buffer> b = device().ctx.allocate(bytes);
    ZT_REQUIRE_OK(b);
    return std::move(b).value();
  }
  void fill(std::size_t idx, std::span<const float> values) {
    std::memcpy(host.data() + off[idx], values.data(), values.size() * sizeof(float));
  }
  void upload_all() {
    buf = alloc(host.size());
    ZT_REQUIRE_OK(device().ctx.upload(buf, 0, std::span<std::byte>(host.data(), host.size())));
    ZT_REQUIRE_OK(device().ctx.synchronize());
  }
  std::vector<float> read(std::size_t idx, std::size_t floats) {
    std::vector<std::byte> raw(floats * sizeof(float));
    ZT_REQUIRE_OK(device().ctx.download(buf, off[idx], std::span<std::byte>(raw)));
    std::vector<float> out(floats);
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
  }
};

zethus_op_desc qwen_desc(std::int32_t kind, std::int64_t rows, std::int64_t cols, std::int64_t heads,
                         std::int64_t head_dim, double eps, double scalar = 0.0) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = static_cast<zethus_dtype>(DType::F32);
  d.rows = rows;
  d.cols = cols;
  d.heads = heads;
  d.head_dim = head_dim;
  d.eps = eps;
  d.scalar = 0.0;  // ABI 1.27: the attention kinds take the position in a buffer, and scalar is unused
  (void)scalar;
  return d;
}

double worst_rel(const std::vector<float>& got, const std::vector<float>& want) {
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i)
    worst = std::max(worst, std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i])) /
                                std::max(1.0, std::abs(static_cast<double>(want[i]))));
  return worst;
}

void host_run(const zethus_op_desc& d, std::vector<void*> ptrs) {
  const auto p = backend::validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  backend::OpOperands ops;
  ops.count = static_cast<std::uint32_t>(ptrs.size());
  for (std::size_t i = 0; i < ptrs.size(); ++i) ops.ptr[i] = ptrs[i];
  ZT_REQUIRE_OK(backend::host_op_run(p.value(), ops));
}

// The GDN geometry of the checkpoint, as the fused kinds carry it in the descriptor.
constexpr std::int64_t kT = 3, kHeads = 32, kDim = 128, kChannels = 8192;

}  // namespace

ZT_TEST(hip_qwen_stage, gdn_conv_matches_the_host) {
  XorShift rng{4242};
  const std::size_t nq = static_cast<std::size_t>(kT * kChannels);
  std::vector<float> qkv(nq), conv_w(static_cast<std::size_t>(kChannels * 4)), hist(static_cast<std::size_t>(kChannels * 3));
  for (auto& v : qkv) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (auto& v : conv_w) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 1000.0f;
  for (auto& v : hist) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 1000.0f;
  std::vector<float> qkv_h = qkv, hist_h = hist;
  const auto d = qwen_desc(ZETHUS_OP_QWEN_GDN_CONV, kT, kChannels, 0, kDim, 1e-6);
  std::printf("    [probe] desc built\n"); std::fflush(stdout);
  host_run(d, {qkv_h.data(), conv_w.data(), hist_h.data()});
  std::printf("    [probe] host run ok\n"); std::fflush(stdout);

  Arena ar;
  std::printf("    [probe] arena made\n"); std::fflush(stdout);
  ar.fill(ar.add(nq * 4), qkv);
  const std::size_t i_qkv = ar.off.size() - 1;
  ar.fill(ar.add(conv_w.size() * 4), conv_w);
  const std::size_t i_w = ar.off.size() - 1;
  ar.fill(ar.add(hist.size() * 4), hist);
  const std::size_t i_h = ar.off.size() - 1;
  ar.upload_all();
  const BufferRef ops[] = {{&ar.buf, ar.off[i_qkv]}, {&ar.buf, ar.off[i_w]}, {&ar.buf, ar.off[i_h]}};
  ZT_REQUIRE_OK(device().ctx.op(d, ops));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto got = ar.read(i_qkv, nq);
  const auto got_h = ar.read(i_h, hist.size());
  const double miss = worst_rel(got, qkv_h);
  for (std::size_t i = 0; i < 8; ++i) std::printf("      [%zu] in %.4f host %.6f card %.6f\n", i, qkv[i], qkv_h[i], got[i]);
  for (std::size_t i = 2048; i < 2052; ++i) std::printf("      [%zu] in %.4f host %.6f card %.6f\n", i, qkv[i], qkv_h[i], got[i]);
  std::printf("    [hip_qwen_stage] GDN_CONV T=%lld: worst relative miss %.3e\n", static_cast<long long>(kT), miss);
  ZT_CHECK(miss < 2.0e-3);
  ZT_CHECK(worst_rel(got_h, hist_h) < 2.0e-3);
}

ZT_TEST(hip_qwen_stage, gdn_heads_matches_the_host) {
  XorShift rng{991};
  const std::size_t qkv_n = static_cast<std::size_t>(kT * kChannels), zz = static_cast<std::size_t>(kT * kHeads * kDim);
  std::vector<float> qkv(qkv_n), z(zz), ab(static_cast<std::size_t>(kT * kHeads * 2)), a(static_cast<std::size_t>(kT * kHeads)), b(a.size()), ssm(kHeads * 2), ssn(kDim);
  std::vector<float> rec(static_cast<std::size_t>(kHeads * kDim * kDim));
  for (auto& v : qkv) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 1000.0f;
  for (auto& v : z) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (std::size_t i = 0; i < ab.size(); ++i) { ab[i] = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f; }
  for (std::int64_t t = 0; t < kT; ++t)
    for (std::int64_t h = 0; h < kHeads; ++h) { a[static_cast<std::size_t>(t * kHeads + h)] = ab[static_cast<std::size_t>(t * kHeads * 2 + h)]; b[static_cast<std::size_t>(t * kHeads + h)] = ab[static_cast<std::size_t>(t * kHeads * 2 + kHeads + h)]; }
  for (auto& v : ssm) v = (static_cast<float>(rng.next() % 4001u) - 3600.0f) / 1000.0f;  // ssm_a is negative-ish
  for (auto& v : ssn) v = (static_cast<float>(rng.next() % 601u) + 700.0f) / 500.0f;      // final scales ~1
  for (auto& v : rec) v = (static_cast<float>(rng.next() % 201u) - 100.0f) / 500.0f;
  const auto d = qwen_desc(ZETHUS_OP_QWEN_GDN_HEADS, kT, 0, kHeads, kDim, 1e-5);
  std::vector<float> out_h(zz), rec_h = rec, qkv_c = qkv;
  host_run(d, {qkv_c.data(), z.data(), a.data(), b.data(), ssm.data(), ssn.data(), rec_h.data(), out_h.data()});

  Arena ar;
  ar.fill(ar.add(qkv_n * 4), qkv);
  const std::size_t i_qkv = ar.off.size() - 1;
  ar.fill(ar.add(zz * 4), z);
  const std::size_t i_z = ar.off.size() - 1;
  ar.fill(ar.add(a.size() * 4), a);
  const std::size_t i_ab = ar.off.size() - 1;
  ar.fill(ar.add(b.size() * 4), b);
  const std::size_t i_b = ar.off.size() - 1;
  ar.fill(ar.add(ssm.size() * 4), ssm);
  const std::size_t i_ssm = ar.off.size() - 1;
  ar.fill(ar.add(ssn.size() * 4), ssn);
  const std::size_t i_ssn = ar.off.size() - 1;
  ar.fill(ar.add(rec.size() * 4), rec);
  const std::size_t i_rec = ar.off.size() - 1;
  ar.add(zz * 4);
  const std::size_t i_out = ar.off.size() - 1;
  ar.upload_all();
  const BufferRef ops[] = {{&ar.buf, ar.off[i_qkv]}, {&ar.buf, ar.off[i_z]},  {&ar.buf, ar.off[i_ab]}, {&ar.buf, ar.off[i_b]},
                           {&ar.buf, ar.off[i_ssm]}, {&ar.buf, ar.off[i_ssn]}, {&ar.buf, ar.off[i_rec]}, {&ar.buf, ar.off[i_out]}};
  ZT_REQUIRE_OK(device().ctx.op(d, ops));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto got = ar.read(i_out, zz);
  const auto got_rec = ar.read(i_rec, rec.size());
  const double miss = worst_rel(got, out_h);
  std::printf("    [hip_qwen_stage] GDN_HEADS T=%lld heads=%lld: worst relative miss %.3e, state miss %.3e\n",
              static_cast<long long>(kT), static_cast<long long>(kHeads), miss, worst_rel(got_rec, rec_h));
  ZT_CHECK(miss < 2.0e-3);
  ZT_CHECK(worst_rel(got_rec, rec_h) < 2.0e-3);
}

ZT_TEST(hip_qwen_stage, attn_prep_and_core_match_the_host) {
  XorShift rng{1234};
  const std::int64_t qheads = 16, dim = 256, cap = 64;
  const std::int64_t T = 3, p0 = 5;
  const std::size_t qg_n = static_cast<std::size_t>(T * qheads * dim * 2), kv_n = static_cast<std::size_t>(T * (qheads / 4) * dim);
  std::vector<float> qg(qg_n), k(kv_n), v(kv_n), qk_w(dim * 2);
  std::vector<float> kc(static_cast<std::size_t>(cap * (qheads / 4) * dim), 0.0f), vc = kc;
  for (auto& x : qg) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (auto& x : k) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (auto& x : v) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (auto& x : qk_w) x = (static_cast<float>(rng.next() % 201u) - 100.0f) / 500.0f;
  // seed some arena history before p0 so the causal scan sees non-zero rows
  for (auto& x : kc) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (auto& x : vc) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  const auto dprep = qwen_desc(ZETHUS_OP_QWEN_ATTN_PREP, T, cap, qheads, dim, 1e-6, static_cast<double>(p0));
  const auto dcore = qwen_desc(ZETHUS_OP_QWEN_ATTN_CORE, T, cap, qheads, dim, 0.0, static_cast<double>(p0));
  std::vector<float> qg_h = qg, k_h = k, kc_h = kc, vc_h = vc;
  std::vector<float> attn_h(static_cast<std::size_t>(T * qheads * dim));
  std::vector<float> posv_h = {5.0f, 0.0f};
  host_run(dprep, {qg_h.data(), k_h.data(), v.data(), qk_w.data(), kc_h.data(), vc_h.data(), posv_h.data()});
  host_run(dcore, {qg_h.data(), kc_h.data(), vc_h.data(), attn_h.data(), posv_h.data()});

  Arena ar;
  ar.fill(ar.add(qg_n * 4), qg);
  const std::size_t i_qg = ar.off.size() - 1;
  ar.fill(ar.add(kv_n * 4), k);
  const std::size_t i_k = ar.off.size() - 1;
  ar.fill(ar.add(kv_n * 4), v);
  const std::size_t i_v = ar.off.size() - 1;
  ar.fill(ar.add(qk_w.size() * 4), qk_w);
  const std::size_t i_w = ar.off.size() - 1;
  ar.fill(ar.add(kc.size() * 4), kc);
  const std::size_t i_kc = ar.off.size() - 1;
  ar.fill(ar.add(vc.size() * 4), vc);
  const std::size_t i_vc = ar.off.size() - 1;
  ar.add(attn_h.size() * 4);
  const std::size_t i_at = ar.off.size() - 1;
  ar.add(8);
  const std::size_t i_pos = ar.off.size() - 1;
  { const std::vector<float> posv = {5.0f, 0.0f}; ar.fill(i_pos, posv); }
  ar.upload_all();
  const BufferRef ops_prep[] = {{&ar.buf, ar.off[i_qg]}, {&ar.buf, ar.off[i_k]},   {&ar.buf, ar.off[i_v]},
                                {&ar.buf, ar.off[i_w]},  {&ar.buf, ar.off[i_kc]},  {&ar.buf, ar.off[i_vc]}, {&ar.buf, ar.off[i_pos]}};
  ZT_REQUIRE_OK(device().ctx.op(dprep, ops_prep));
  const BufferRef ops_core[] = {{&ar.buf, ar.off[i_qg]}, {&ar.buf, ar.off[i_kc]}, {&ar.buf, ar.off[i_vc]}, {&ar.buf, ar.off[i_at]}, {&ar.buf, ar.off[i_pos]}};
  ZT_REQUIRE_OK(device().ctx.op(dcore, ops_core));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto got_at = ar.read(i_at, attn_h.size());
  const auto got_kc = ar.read(i_kc, kc.size());
  std::printf("    [hip_qwen_stage] ATTN T=%lld p0=%lld: output miss %.3e, kcache miss %.3e, vcache miss %.3e\n", static_cast<long long>(T),
              static_cast<long long>(p0), worst_rel(got_at, attn_h), worst_rel(got_kc, kc_h), worst_rel(ar.read(i_vc, vc.size()), vc_h));
  ZT_CHECK(worst_rel(got_at, attn_h) < 2.0e-3);
  ZT_CHECK(worst_rel(got_kc, kc_h) < 2.0e-3);
}

// ABI 1.29: QWEN_ATTN_PREP with ZETHUS_QWEN_ATTN_MROPE on the device matches the host reference - per-row (t, h, w)
// rope positions after the first KV row (row 0 text-like, rows 1-2 image-style triples), KV rows still p0 + t.
ZT_TEST(hip_qwen_stage, attn_prep_mrope_matches_the_host) {
  XorShift rng{4321};
  const std::int64_t qheads = 16, dim = 256, cap = 64;
  const std::int64_t T = 3, p0 = 5;
  const std::size_t qg_n = static_cast<std::size_t>(T * qheads * dim * 2), kv_n = static_cast<std::size_t>(T * (qheads / 4) * dim);
  std::vector<float> qg(qg_n), k(kv_n), v(kv_n), qk_w(dim * 2);
  std::vector<float> kc(static_cast<std::size_t>(cap * (qheads / 4) * dim), 0.0f), vc = kc;
  for (auto& x : qg) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (auto& x : k) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (auto& x : v) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (auto& x : qk_w) x = (static_cast<float>(rng.next() % 201u) - 100.0f) / 500.0f;
  for (auto& x : kc) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  for (auto& x : vc) x = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;
  const std::vector<float> posv = {5.0f, 0.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 6.0f, 5.0f, 6.0f, 5.0f};
  auto dprep = qwen_desc(ZETHUS_OP_QWEN_ATTN_PREP, T, cap, qheads, dim, 1e-6);
  dprep.flags = ZETHUS_QWEN_ATTN_MROPE;
  ZT_CHECK_OK(device().plugin.op_check(dprep));

  std::vector<float> qg_h = qg, k_h = k, kc_h = kc, vc_h = vc;
  std::vector<float> posv_h(posv);
  host_run(dprep, {qg_h.data(), k_h.data(), v.data(), qk_w.data(), kc_h.data(), vc_h.data(), posv_h.data()});

  Arena ar;
  ar.fill(ar.add(qg_n * 4), qg);
  const std::size_t i_qg = ar.off.size() - 1;
  ar.fill(ar.add(kv_n * 4), k);
  const std::size_t i_k = ar.off.size() - 1;
  ar.fill(ar.add(kv_n * 4), v);
  const std::size_t i_v = ar.off.size() - 1;
  ar.fill(ar.add(qk_w.size() * 4), qk_w);
  const std::size_t i_w = ar.off.size() - 1;
  ar.fill(ar.add(kc.size() * 4), kc);
  const std::size_t i_kc = ar.off.size() - 1;
  ar.fill(ar.add(vc.size() * 4), vc);
  const std::size_t i_vc = ar.off.size() - 1;
  ar.fill(ar.add(posv.size() * 4), posv);
  const std::size_t i_pos = ar.off.size() - 1;
  ar.upload_all();
  const BufferRef ops_prep[] = {{&ar.buf, ar.off[i_qg]}, {&ar.buf, ar.off[i_k]},   {&ar.buf, ar.off[i_v]},
                                {&ar.buf, ar.off[i_w]},  {&ar.buf, ar.off[i_kc]},  {&ar.buf, ar.off[i_vc]}, {&ar.buf, ar.off[i_pos]}};
  ZT_REQUIRE_OK(device().ctx.op(dprep, ops_prep));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto got_qg = ar.read(i_qg, qg_n);
  const auto got_kc = ar.read(i_kc, kc.size());
  std::printf("    [hip_qwen_stage] ATTN_PREP MROPE T=%lld p0=%lld: qg miss %.3e, kcache miss %.3e\n", static_cast<long long>(T),
              static_cast<long long>(p0), worst_rel(got_qg, qg_h), worst_rel(got_kc, kc_h));
  ZT_CHECK(worst_rel(got_qg, qg_h) < 2.0e-3);
  ZT_CHECK(worst_rel(got_kc, kc_h) < 2.0e-3);
}

ZT_TEST(hip_qwen_stage, the_fused_kinds_refuse_malformed_arena_math) {
  {  // a call of more positions than the arenas hold is malformed; scalar is unused since 1.27
    ZT_CHECK_ERR(device().plugin.op_check(qwen_desc(ZETHUS_OP_QWEN_ATTN_PREP, 5, 4, 16, 256, 1e-6, 3.0)), Errc::InvalidArgument);
  }
  {  // heads not grouped four to one is malformed
    ZT_CHECK_ERR(device().plugin.op_check(qwen_desc(ZETHUS_OP_QWEN_ATTN_PREP, 3, 64, 14, 256, 1e-6, 0.0)), Errc::InvalidArgument);
  }
  {  // GDN heads must pair
    ZT_CHECK_ERR(device().plugin.op_check(qwen_desc(ZETHUS_OP_QWEN_GDN_HEADS, 3, 0, 31, 128, 1e-5)), Errc::InvalidArgument);
  }
  {  // a non-F32 stage is not the kernels'
    zethus_op_desc d = qwen_desc(ZETHUS_OP_QWEN_GDN_CONV, 3, 8192, 0, 128, 1e-6);
    d.dtype = static_cast<zethus_dtype>(DType::BF16);
    ZT_CHECK_ERR(device().plugin.op_check(d), Errc::Unsupported);
  }
  ZT_CHECK_OK(device().plugin.op_check(qwen_desc(ZETHUS_OP_QWEN_ATTN_CORE, 1, 64, 16, 256, 0.0, 0.0)));
}

ZT_TEST(hip_qwen_stage, what_one_layer_costs) {
  // The claim: one 82-position prefill layer (conv, scan, prep, core) in four submissions. Measure the
  // scan and the core at their real shapes; the enhance multiplies this by 32 layers x 130 positions.
  XorShift rng{7};
  const std::int64_t T = 82, heads = 32, dim = 128;
  Arena ar;
  ar.add(T * 8192 * 4);
  const std::size_t i_qkv = ar.off.size() - 1;
  ar.add(T * heads * dim * 4);
  const std::size_t i_z = ar.off.size() - 1;
  ar.add(T * heads * 4);  // a
  const std::size_t i_a = ar.off.size() - 1;
  ar.add(T * heads * 4);  // b
  const std::size_t i_b = ar.off.size() - 1;
  ar.add(heads * 2 * 4);
  ar.add(dim * 4);
  ar.add(heads * dim * dim * 4);
  const std::size_t i_rec = ar.off.size() - 1;
  ar.add(T * heads * dim * 4);
  const std::size_t i_out = ar.off.size() - 1;
  std::vector<std::byte> fill(ar.host.size(), std::byte{0x3C});
  for (std::size_t i = 0; i < ar.host.size(); ++i) ar.host[i] = static_cast<std::byte>((rng.next() >> 13) & 0x3C);
  ar.upload_all();
  const BufferRef ops[] = {{&ar.buf, ar.off[i_qkv]}, {&ar.buf, ar.off[i_z]}, {&ar.buf, ar.off[i_a]}, {&ar.buf, ar.off[i_b]},
                           {&ar.buf, 0},             {&ar.buf, 0},           {&ar.buf, ar.off[i_rec]}, {&ar.buf, ar.off[i_out]}};
  const auto d = qwen_desc(ZETHUS_OP_QWEN_GDN_HEADS, T, 0, heads, dim, 1e-5);
  for (int i = 0; i < 2; ++i) ZT_REQUIRE_OK(device().ctx.op(d, ops));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < 10; ++i) ZT_REQUIRE_OK(device().ctx.op(d, ops));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 10.0;
  std::printf("    [hip_qwen_stage] GDN_HEADS T=%lld on device: %.3f ms (the host stage costs ~seconds per position)\n",
              static_cast<long long>(T), ms);
  ZT_CHECK(ms < 200.0);
}

ZT_TEST(hip_qwen_stage, what_the_split_matvec_costs) {
  // Steady-state cost of the warp-per-row split matvec at the Prompt+ decode shapes: many launches,
  // one synchronize. The step graph replays them back-to-back, so this is the number the token budget
  // actually spends; a per-call-sync profile inflates every op with idle-clock gaps.
  struct Shape { std::int32_t kind; std::int64_t rows, cols; const char* name; };
  const Shape shapes[] = {
      {ZETHUS_OP_Q4_K_GEMV_SPLIT, 12288, 4096, "q4 gate/up"},
      {ZETHUS_OP_Q4_K_GEMV_SPLIT, 4096, 12288, "q4 ffn_down"},
      {ZETHUS_OP_Q6_K_GEMV_SPLIT, 4096, 12288, "q6 ffn_down"},
      {ZETHUS_OP_Q6_K_GEMV_SPLIT, 8192, 4096, "q6 qkv"},
      {ZETHUS_OP_Q6_K_GEMV_SPLIT, 248320, 4096, "q6 head"},
  };
  for (const auto& s : shapes) {
    const std::size_t block = s.kind == ZETHUS_OP_Q4_K_GEMV_SPLIT ? 144u : 210u;
    const std::size_t wbytes = static_cast<std::size_t>(s.rows) * static_cast<std::size_t>(s.cols / 256) * block;
    Arena ar;
    ar.add(wbytes);
    const std::size_t i_w = ar.off.size() - 1;
    ar.add(static_cast<std::size_t>(s.cols) * 4);
    const std::size_t i_x = ar.off.size() - 1;
    ar.add(static_cast<std::size_t>(s.rows) * 4);
    const std::size_t i_o = ar.off.size() - 1;
    std::fill(ar.host.begin(), ar.host.end(), std::byte{0x3C});  // valid f16 scales, benign nibbles
    ar.upload_all();
    zethus_op_desc d = host::make_op_desc();
    d.kind = s.kind;
    d.dtype = static_cast<zethus_dtype>(DType::F32);
    d.rows = s.rows;
    d.cols = s.cols;
    const BufferRef ops[] = {{&ar.buf, ar.off[i_w]}, {&ar.buf, ar.off[i_x]}, {&ar.buf, ar.off[i_o]}};
    for (int i = 0; i < 20; ++i) ZT_REQUIRE_OK(device().ctx.op(d, ops));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const auto start = std::chrono::steady_clock::now();
    const int iters = 300;
    for (int i = 0; i < iters; ++i) ZT_REQUIRE_OK(device().ctx.op(d, ops));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / iters;
    const double gbs = static_cast<double>(wbytes + static_cast<std::size_t>(s.cols + s.rows) * 4) / (ms * 1.0e-3) / 1.0e9;
    std::printf("    [hip_qwen_stage] %s %lldx%lld: %.3f ms/launch, %.0f GB/s effective\n", s.name,
                static_cast<long long>(s.rows), static_cast<long long>(s.cols), ms, gbs);
    ZT_CHECK(ms < 50.0);
  }
}

ZT_TEST(hip_qwen_stage, what_the_split_matvec_costs_vram_cold) {
  // The live step streams every weight once per token, so nothing stays in the 96 MB infinity
  // cache. Cycle K weight copies totalling >= 256 MB so each launch reads VRAM, not L2 - the
  // number the token budget actually spends on the body shapes.
  struct Shape { std::int32_t kind; std::int64_t rows, cols; const char* name; };
  const Shape shapes[] = {
      {ZETHUS_OP_Q4_K_GEMV_SPLIT, 12288, 4096, "q4 gate/up"},
      {ZETHUS_OP_Q4_K_GEMV_SPLIT, 4096, 4096, "q4 o/attn"},
      {ZETHUS_OP_Q4_K_GEMV_SPLIT, 4096, 12288, "q4 ffn_down"},
      {ZETHUS_OP_Q6_K_GEMV_SPLIT, 4096, 12288, "q6 ffn_down"},
      {ZETHUS_OP_Q6_K_GEMV_SPLIT, 8192, 4096, "q6 qkv"},
      {ZETHUS_OP_Q6_K_GEMV_SPLIT, 248320, 4096, "q6 head"},
  };
  for (const auto& s : shapes) {
    const std::size_t block = s.kind == ZETHUS_OP_Q4_K_GEMV_SPLIT ? 144u : 210u;
    const std::size_t wbytes = static_cast<std::size_t>(s.rows) * static_cast<std::size_t>(s.cols / 256) * block;
    const int copies = static_cast<int>(std::max<std::size_t>(1, (256u * 1024u * 1024u + wbytes - 1) / wbytes));
    Arena ar;
    std::vector<std::size_t> i_w;
    for (int k = 0; k < copies; ++k) i_w.push_back(ar.add(wbytes));
    const std::size_t i_x = ar.add(static_cast<std::size_t>(s.cols) * 4);
    const std::size_t i_o = ar.add(static_cast<std::size_t>(s.rows) * 4);
    std::fill(ar.host.begin(), ar.host.end(), std::byte{0x3C});
    ar.upload_all();
    zethus_op_desc d = host::make_op_desc();
    d.kind = s.kind;
    d.dtype = static_cast<zethus_dtype>(DType::F32);
    d.rows = s.rows;
    d.cols = s.cols;
    for (int k = 0; k < copies; ++k) {
      const BufferRef ops[] = {{&ar.buf, ar.off[i_w[k]]}, {&ar.buf, ar.off[i_x]}, {&ar.buf, ar.off[i_o]}};
      ZT_REQUIRE_OK(device().ctx.op(d, ops));
    }
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const auto start = std::chrono::steady_clock::now();
    const int iters = copies * (s.rows > 100000 ? 3 : 30);
    for (int i = 0; i < iters; ++i) {
      const BufferRef ops[] = {{&ar.buf, ar.off[i_w[i % copies]]}, {&ar.buf, ar.off[i_x]}, {&ar.buf, ar.off[i_o]}};
      ZT_REQUIRE_OK(device().ctx.op(d, ops));
    }
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / iters;
    const double gbs = static_cast<double>(wbytes) / (ms * 1.0e-3) / 1.0e9;
    // serialized form: sync every launch, the way the step graph's linear dependency chain runs
    const auto sstart = std::chrono::steady_clock::now();
    const int siters = copies * (s.rows > 100000 ? 2 : 10);
    for (int i = 0; i < siters; ++i) {
      const BufferRef ops[] = {{&ar.buf, ar.off[i_w[i % copies]]}, {&ar.buf, ar.off[i_x]}, {&ar.buf, ar.off[i_o]}};
      ZT_REQUIRE_OK(device().ctx.op(d, ops));
      ZT_REQUIRE_OK(device().ctx.synchronize());
    }
    const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sstart).count() / siters;
    std::printf("    [hip_qwen_stage] cold %s %lldx%lld (x%d copies): %.3f ms/launch, %.0f GB/s VRAM; serialized %.3f ms\n", s.name,
                static_cast<long long>(s.rows), static_cast<long long>(s.cols), copies, ms, gbs, sms);
    ZT_CHECK(ms < 50.0);
  }
}

ZT_TEST(hip_qwen_stage, the_dense_gemm_matches_the_host) {
  // F32_GEMM carries the ssm_alpha/ssm_beta projections (32 x hidden); at decode batch=1 the
  // kernel must still agree with the host's double accumulation.
  const struct { std::int64_t rows, cols, batch; } cases[] = {{32, 4096, 1}, {32, 1024, 3}, {64, 256, 1}, {7, 512, 1}};
  XorShift rng{777};
  for (const auto& c : cases) {
    const std::size_t nw = static_cast<std::size_t>(c.rows * c.cols), nx = static_cast<std::size_t>(c.cols * c.batch),
                      ny = static_cast<std::size_t>(c.rows * c.batch);
    std::vector<float> w(nw), x(nx), want(ny);
    for (auto& v : w) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 1000.0f;
    for (auto& v : x) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 1000.0f;
    const auto d = qwen_desc(ZETHUS_OP_F32_GEMM, c.rows, c.cols, c.batch, 0, 0.0);
    host_run(d, {w.data(), x.data(), want.data()});
    Arena ar;
    ar.fill(ar.add(nw * 4), w);
    const std::size_t i_w = ar.off.size() - 1;
    ar.fill(ar.add(nx * 4), x);
    const std::size_t i_x = ar.off.size() - 1;
    const std::size_t i_y = ar.add(ny * 4);
    ar.upload_all();
    const BufferRef ops[] = {{&ar.buf, ar.off[i_w]}, {&ar.buf, ar.off[i_x]}, {&ar.buf, ar.off[i_y]}};
    ZT_REQUIRE_OK(device().ctx.op(d, ops));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const double miss = worst_rel(ar.read(i_y, ny), want);
    std::printf("    [hip_qwen_stage] dense %lldx%lld batch %lld: worst relative miss %.3e\n",
                static_cast<long long>(c.rows), static_cast<long long>(c.cols), static_cast<long long>(c.batch), miss);
    ZT_CHECK(miss < 1.0e-4);
  }
}

ZT_TEST(hip_qwen_stage, what_the_dense_gemv_costs) {
  // the decode-shape ssm projection: 32 x 4096 F32, batch 1, 48 calls per token
  const std::int64_t rows = 32, cols = 4096;
  const std::size_t nw = static_cast<std::size_t>(rows * cols);
  std::vector<float> w(nw, 0.001f), x(static_cast<std::size_t>(cols), 0.25f);
  Arena ar;
  ar.fill(ar.add(nw * 4), w);
  const std::size_t i_w = ar.off.size() - 1;
  ar.fill(ar.add(x.size() * 4), x);
  const std::size_t i_x = ar.off.size() - 1;
  const std::size_t i_y = ar.add(static_cast<std::size_t>(rows) * 4);
  ar.upload_all();
  const auto d = qwen_desc(ZETHUS_OP_F32_GEMM, rows, cols, 1, 0, 0.0);
  const BufferRef ops[] = {{&ar.buf, ar.off[i_w]}, {&ar.buf, ar.off[i_x]}, {&ar.buf, ar.off[i_y]}};
  for (int i = 0; i < 20; ++i) ZT_REQUIRE_OK(device().ctx.op(d, ops));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 300; ++i) ZT_REQUIRE_OK(device().ctx.op(d, ops));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 300.0;
  std::printf("    [hip_qwen_stage] dense gemv 32x4096 batch1: %.4f ms/launch (48/token = %.2f ms)\n", ms, ms * 48.0);
  ZT_CHECK(ms < 50.0);
}

ZT_TEST(hip_qwen_stage, what_a_graph_node_costs) {
  // 200 trivial adds (4096 floats each): direct submission vs one captured graph replayed. The decode
  // step is ~470 such nodes; if a replayed node costs tens of microseconds, node count - not kernel
  // time - is the token budget, and fusion is the lever.
  Arena ar;
  ar.add(4096 * 4);
  const std::size_t i_a = ar.off.size() - 1;
  ar.add(4096 * 4);
  const std::size_t i_b = ar.off.size() - 1;
  std::fill(ar.host.begin(), ar.host.end(), std::byte{0x3C});
  ar.upload_all();
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_ADD;
  d.dtype = static_cast<zethus_dtype>(DType::F32);
  d.rows = 1;
  d.cols = 4096;
  const BufferRef ops[] = {{&ar.buf, ar.off[i_a]}, {&ar.buf, ar.off[i_b]}, {&ar.buf, ar.off[i_a]}};
  const int nodes = 200;
  for (int i = 0; i < 20; ++i) ZT_REQUIRE_OK(device().ctx.op(d, ops));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  auto start = std::chrono::steady_clock::now();
  const int rounds = 50;
  for (int k = 0; k < rounds; ++k)
    for (int i = 0; i < nodes; ++i) ZT_REQUIRE_OK(device().ctx.op(d, ops));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const double direct_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / (rounds * nodes);
  std::uint64_t g = 0;
  bool have_graph = device().ctx.graph_begin().ok();
  double graph_us = 0.0;
  if (have_graph) {
    for (int i = 0; i < nodes; ++i) ZT_REQUIRE_OK(device().ctx.op(d, ops));
    ZT_REQUIRE_OK(device().ctx.graph_end(&g));
    ZT_REQUIRE_OK(device().ctx.graph_play(g));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    start = std::chrono::steady_clock::now();
    for (int k = 0; k < rounds; ++k) ZT_REQUIRE_OK(device().ctx.graph_play(g));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    graph_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / (rounds * nodes);
    ZT_REQUIRE_OK(device().ctx.graph_destroy(g));
  }
  std::printf("    [hip_qwen_stage] 200x ADD(4096): direct %.1f us/node, graph %.1f us/node\n", direct_us, graph_us);
  ZT_CHECK(direct_us < 500.0);
}

ZT_TEST(hip_qwen_stage, what_the_fused_stages_cost_at_decode) {
  // T=1 steady-state cost of the four fused stages and the small elementwise ops, at the decode
  // shapes: the GDN state read/write does not shrink with T, so these 24+24+8+8 calls per token
  // carry the same arena traffic as prefill. Many launches, one synchronize.
  XorShift rng{11};
  const std::int64_t heads = 32, dim = 128, qheads = 16, hdim = 256, cap = 4096;
  Arena ar;
  ar.add(8192 * 4);              // qkv
  const std::size_t i_qkv = ar.off.size() - 1;
  ar.add(heads * dim * 4);       // z
  const std::size_t i_z = ar.off.size() - 1;
  ar.add(heads * 4);             // a
  const std::size_t i_a = ar.off.size() - 1;
  ar.add(heads * 4);             // b
  const std::size_t i_b = ar.off.size() - 1;
  ar.add(heads * 2 * 4);         // ssm params
  const std::size_t i_ssm = ar.off.size() - 1;
  ar.add(dim * 4);               // ssn w
  const std::size_t i_ssn = ar.off.size() - 1;
  ar.add(heads * dim * dim * 4); // rec
  const std::size_t i_rec = ar.off.size() - 1;
  ar.add(heads * dim * 4);       // gout
  const std::size_t i_gout = ar.off.size() - 1;
  ar.add(8192 * 4 * 4);          // conv w (channels x kernel-4 taps)
  const std::size_t i_cw = ar.off.size() - 1;
  ar.add(8192 * 3 * 4);          // conv hist
  const std::size_t i_ch = ar.off.size() - 1;
  ar.add(qheads * hdim * 2 * 4); // qg
  const std::size_t i_qg = ar.off.size() - 1;
  ar.add((qheads / 4) * hdim * 4);  // k
  const std::size_t i_k = ar.off.size() - 1;
  ar.add((qheads / 4) * hdim * 4);  // v
  const std::size_t i_v = ar.off.size() - 1;
  ar.add(hdim * 2 * 4);          // qk w
  const std::size_t i_qkw = ar.off.size() - 1;
  ar.add(static_cast<std::size_t>(cap) * (qheads / 4) * hdim * 4);  // kcache
  const std::size_t i_kc = ar.off.size() - 1;
  ar.add(static_cast<std::size_t>(cap) * (qheads / 4) * hdim * 4);  // vcache
  const std::size_t i_vc = ar.off.size() - 1;
  ar.add(qheads * hdim * 4);     // attn out
  const std::size_t i_at = ar.off.size() - 1;
  ar.add(4096 * 4);              // x / norm row
  const std::size_t i_x = ar.off.size() - 1;
  ar.add(4096 * 4);              // y
  const std::size_t i_y = ar.off.size() - 1;
  ar.add(12288 * 4);             // silu a
  const std::size_t i_sa = ar.off.size() - 1;
  ar.add(12288 * 4);             // silu b
  const std::size_t i_sb = ar.off.size() - 1;
  ar.add(8);
  const std::size_t i_pos = ar.off.size() - 1;
  for (auto& x : ar.host) x = static_cast<std::byte>((rng.next() >> 13) & 0x3C);
  { const std::vector<float> posv = {100.0f, 0.0f}; ar.fill(i_pos, posv); }
  ar.upload_all();
  struct Stage { const char* name; zethus_op_desc d; std::vector<BufferRef> ops; int per_token; };
  auto desc = [](std::int32_t kind, std::int64_t rows, std::int64_t cols, std::int64_t h, std::int64_t hd, double eps) {
    zethus_op_desc d = host::make_op_desc();
    d.kind = kind;
    d.dtype = static_cast<zethus_dtype>(DType::F32);
    d.rows = rows; d.cols = cols; d.heads = h; d.head_dim = hd; d.eps = eps;
    return d;
  };
  auto norm = desc(ZETHUS_OP_ROW_NORM, 1, 4096, 0, 0, 1e-6);
  norm.aux_dtype = static_cast<zethus_dtype>(DType::F32);
  norm.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT;
  const Stage stages[] = {
      {"gdn_conv ", desc(ZETHUS_OP_QWEN_GDN_CONV, 1, 8192, 0, dim, 1e-6),
       {{&ar.buf, ar.off[i_qkv]}, {&ar.buf, ar.off[i_cw]}, {&ar.buf, ar.off[i_ch]}}, 24},
      {"gdn_heads", desc(ZETHUS_OP_QWEN_GDN_HEADS, 1, 0, heads, dim, 1e-5),
       {{&ar.buf, ar.off[i_qkv]}, {&ar.buf, ar.off[i_z]}, {&ar.buf, ar.off[i_a]}, {&ar.buf, ar.off[i_b]},
        {&ar.buf, ar.off[i_ssm]}, {&ar.buf, ar.off[i_ssn]}, {&ar.buf, ar.off[i_rec]}, {&ar.buf, ar.off[i_gout]}}, 24},
      {"attn_prep", desc(ZETHUS_OP_QWEN_ATTN_PREP, 1, cap, qheads, hdim, 1e-6),
       {{&ar.buf, ar.off[i_qg]}, {&ar.buf, ar.off[i_k]}, {&ar.buf, ar.off[i_v]}, {&ar.buf, ar.off[i_qkw]},
        {&ar.buf, ar.off[i_kc]}, {&ar.buf, ar.off[i_vc]}, {&ar.buf, ar.off[i_pos]}}, 8},
      {"attn_core", desc(ZETHUS_OP_QWEN_ATTN_CORE, 1, cap, qheads, hdim, 0.0),
       {{&ar.buf, ar.off[i_qg]}, {&ar.buf, ar.off[i_kc]}, {&ar.buf, ar.off[i_vc]}, {&ar.buf, ar.off[i_at]},
        {&ar.buf, ar.off[i_pos]}}, 8},
      {"row_norm ", norm, {{&ar.buf, ar.off[i_x]}, {&ar.buf, ar.off[i_y]}, {&ar.buf, ar.off[i_ssn]}}, 65},
      {"add      ", desc(ZETHUS_OP_ADD, 1, 4096, 0, 0, 0.0),
       {{&ar.buf, ar.off[i_x]}, {&ar.buf, ar.off[i_y]}, {&ar.buf, ar.off[i_x]}}, 64},
      {"silu_mul ", desc(ZETHUS_OP_SILU_MUL, 1, 12288, 0, 0, 0.0),
       {{&ar.buf, ar.off[i_sa]}, {&ar.buf, ar.off[i_sb]}, {&ar.buf, ar.off[i_sa]}}, 32},
  };
  double token_ms = 0.0;
  for (const auto& s : stages) {
    for (int i = 0; i < 20; ++i) ZT_REQUIRE_OK(device().ctx.op(s.d, s.ops));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const auto start = std::chrono::steady_clock::now();
    const int iters = 300;
    for (int i = 0; i < iters; ++i) ZT_REQUIRE_OK(device().ctx.op(s.d, s.ops));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / iters;
    // isolated latency: sync every call, the way the step graph's dependency chain runs them
    const auto sstart = std::chrono::steady_clock::now();
    const int siters = 100;
    for (int i = 0; i < siters; ++i) {
      ZT_REQUIRE_OK(device().ctx.op(s.d, s.ops));
      ZT_REQUIRE_OK(device().ctx.synchronize());
    }
    const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sstart).count() / siters;
    token_ms += ms * s.per_token;
    std::printf("    [hip_qwen_stage] %s T=1: %.4f ms x %d/token = %.2f ms/token; isolated %.4f ms (x%d = %.2f)\n", s.name, ms,
                s.per_token, ms * s.per_token, sms, s.per_token, sms * s.per_token);
    ZT_CHECK(ms < 50.0);
  }
  std::printf("    [hip_qwen_stage] fused+elementwise subtotal: %.2f ms/token\n", token_ms);
  // the same sequence as ONE captured graph, replayed tight-loop: the dependency chain pays each
  // kernel's full latency (no overlap between calls), which is what the live step graph does
  std::uint64_t fg = 0;
  if (device().ctx.graph_begin().ok()) {
    for (const auto& s : stages)
      for (int i = 0; i < s.per_token; ++i) ZT_REQUIRE_OK(device().ctx.op(s.d, s.ops));
    ZT_REQUIRE_OK(device().ctx.graph_end(&fg));
    ZT_REQUIRE_OK(device().ctx.graph_play(fg));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const auto gstart = std::chrono::steady_clock::now();
    const int greps = 50;
    for (int i = 0; i < greps; ++i) ZT_REQUIRE_OK(device().ctx.graph_play(fg));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    std::printf("    [hip_qwen_stage] fused chain graphed (2x real counts): %.2f ms/replay -> %.2f ms/token at real counts\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gstart).count() / greps,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gstart).count() / greps / 2.0);
    ZT_REQUIRE_OK(device().ctx.graph_destroy(fg));
  }
}

ZT_TEST(hip_qwen_stage, what_a_realistic_step_graph_costs) {
  // Reproduce the decode step's GEMV stream at the REAL per-token counts (the captured graph's kind
  // tally: 474 ops, ~5 GB of weights). Every call reads its OWN weight copy, nothing L2-resident,
  // with a small-op stand-in after each, as one linear chain.
  struct G { std::int32_t kind; std::int64_t rows, cols, count; };
  const G groups[] = {{ZETHUS_OP_Q4_K_GEMV_SPLIT, 12288, 4096, 64}, {ZETHUS_OP_Q4_K_GEMV_SPLIT, 4096, 4096, 56},
                      {ZETHUS_OP_Q4_K_GEMV_SPLIT, 32, 4096, 48},    {ZETHUS_OP_Q4_K_GEMV_SPLIT, 4096, 12288, 16},
                      {ZETHUS_OP_Q6_K_GEMV_SPLIT, 4096, 12288, 16}, {ZETHUS_OP_Q4_K_GEMV_SPLIT, 8192, 4096, 20},
                      {ZETHUS_OP_Q6_K_GEMV_SPLIT, 8192, 4096, 12},  {ZETHUS_OP_Q4_K_GEMV_SPLIT, 1024, 4096, 12},
                      {ZETHUS_OP_Q6_K_GEMV_SPLIT, 1024, 4096, 4},   {ZETHUS_OP_Q6_K_GEMV_SPLIT, 248320, 4096, 1}};
  constexpr int kGroups = 10;
  constexpr int kGemv = 64 + 56 + 48 + 16 + 16 + 20 + 12 + 12 + 4 + 1;
  // Z845_SEPARATE_BUFFERS: each weight copy in its own device allocation, like the live engine's
  // per-tensor hipMallocs, instead of islands in arenas (page/TLB locality hypothesis).
  const bool separate = std::getenv("Z845_SEPARATE_BUFFERS") != nullptr;
  std::vector<Arena> ars;
  ars.reserve(kGroups);
  std::vector<Arena> wsep;
  wsep.reserve(kGemv);
  std::vector<std::vector<std::size_t>> iw(kGroups);
  std::vector<std::size_t> ix(kGroups), io(kGroups);
  for (int g = 0; g < kGroups; ++g) {
    const std::size_t block = groups[g].kind == ZETHUS_OP_Q4_K_GEMV_SPLIT ? 144u : 210u;
    const std::size_t wbytes = static_cast<std::size_t>(groups[g].rows) * static_cast<std::size_t>(groups[g].cols / 256) * block;
    ars.emplace_back();
    Arena& ar = ars.back();
    for (int k = 0; k < groups[g].count; ++k) {
      if (separate) {
        wsep.emplace_back();
        iw[g].push_back(wsep.back().add(wbytes));
      } else {
        iw[g].push_back(ar.add(wbytes));
      }
    }
    ix[g] = ar.add(static_cast<std::size_t>(groups[g].cols) * 4);
    io[g] = ar.add(static_cast<std::size_t>(groups[g].rows) * 4);
    std::fill(ar.host.begin(), ar.host.end(), std::byte{0x3C});
    if (std::getenv("Z845_RANDOM_FILL") != nullptr) {
      XorShift rng{static_cast<std::uint64_t>(g) * 7919u + 13u};
      for (auto& b : ar.host) b = static_cast<std::byte>(rng.next() >> 13);
    }
    ar.upload_all();
  }
  if (separate) {
    for (auto& w : wsep) {
      std::fill(w.host.begin(), w.host.end(), std::byte{0x3C});
      w.upload_all();
    }
  }
  auto wref = [&](int g, int k) -> BufferRef {
    if (separate) {
      std::size_t n = 0;
      for (int j = 0; j < g; ++j) n += static_cast<std::size_t>(groups[j].count);
      return {&wsep[n + static_cast<std::size_t>(k)].buf, wsep[n + static_cast<std::size_t>(k)].off[0]};
    }
    return {&ars[g].buf, ars[g].off[iw[g][static_cast<std::size_t>(k)]]};
  };
  Arena small;
  small.add(4096 * 4);
  const std::size_t i_a = small.off.size() - 1;
  small.add(4096 * 4);
  const std::size_t i_b = small.off.size() - 1;
  std::fill(small.host.begin(), small.host.end(), std::byte{0x3C});
  small.upload_all();
  zethus_op_desc add_d = host::make_op_desc();
  add_d.kind = ZETHUS_OP_ADD;
  add_d.dtype = static_cast<zethus_dtype>(DType::F32);
  add_d.rows = 1;
  add_d.cols = 4096;
  const BufferRef add_ops[] = {{&small.buf, small.off[i_a]}, {&small.buf, small.off[i_b]}, {&small.buf, small.off[i_a]}};
  // Z845_INTERLEAVE: replace the ADD stand-ins with the REAL fused stages (GDN conv/heads, attention
  // prep/core, row_norm, add, silu) at their per-token counts - the live graph interleaves these
  // between the GEMVs, and each boundary drains a big kernel into a low-occupancy one.
  const bool interleave = std::getenv("Z845_INTERLEAVE") != nullptr;
  std::vector<std::pair<zethus_op_desc, std::vector<BufferRef>>> fused;
  Arena far;  // outlives the block: the fused BufferRefs point into its device buffer
  if (interleave) {
    XorShift rng{11};
    const std::int64_t heads = 32, dim = 128, qheads = 16, hdim = 256, cap = 4096;
    far.add(8192 * 4);
    const std::size_t i_qkv = far.off.size() - 1;
    far.add(heads * dim * 4);
    const std::size_t i_z = far.off.size() - 1;
    far.add(heads * 4);
    const std::size_t i_ga = far.off.size() - 1;
    far.add(heads * 4);
    const std::size_t i_gb = far.off.size() - 1;
    far.add(heads * 2 * 4);
    const std::size_t i_ssm = far.off.size() - 1;
    far.add(dim * 4);
    const std::size_t i_ssn = far.off.size() - 1;
    far.add(heads * dim * dim * 4);
    const std::size_t i_rec = far.off.size() - 1;
    far.add(heads * dim * 4);
    const std::size_t i_gout = far.off.size() - 1;
    far.add(8192 * 4 * 4);
    const std::size_t i_cw = far.off.size() - 1;
    far.add(8192 * 3 * 4);
    const std::size_t i_ch = far.off.size() - 1;
    far.add(qheads * hdim * 2 * 4);
    const std::size_t i_qg = far.off.size() - 1;
    far.add((qheads / 4) * hdim * 4);
    const std::size_t i_k = far.off.size() - 1;
    far.add((qheads / 4) * hdim * 4);
    const std::size_t i_v = far.off.size() - 1;
    far.add(hdim * 2 * 4);
    const std::size_t i_qkw = far.off.size() - 1;
    far.add(static_cast<std::size_t>(cap) * (qheads / 4) * hdim * 4);
    const std::size_t i_kc = far.off.size() - 1;
    far.add(static_cast<std::size_t>(cap) * (qheads / 4) * hdim * 4);
    const std::size_t i_vc = far.off.size() - 1;
    far.add(qheads * hdim * 4);
    const std::size_t i_at = far.off.size() - 1;
    far.add(4096 * 4);
    const std::size_t i_x = far.off.size() - 1;
    far.add(4096 * 4);
    const std::size_t i_y = far.off.size() - 1;
    far.add(12288 * 4);
    const std::size_t i_sa = far.off.size() - 1;
    far.add(12288 * 4);
    const std::size_t i_sb = far.off.size() - 1;
    far.add(8);
    const std::size_t i_pos = far.off.size() - 1;
    for (auto& x : far.host) x = static_cast<std::byte>((rng.next() >> 13) & 0x3C);
    { const std::vector<float> posv = {100.0f, 0.0f}; far.fill(i_pos, posv); }
    far.upload_all();
    auto fdesc = [](std::int32_t kind, std::int64_t rows, std::int64_t cols, std::int64_t h, std::int64_t hd, double eps) {
      zethus_op_desc d = host::make_op_desc();
      d.kind = kind;
      d.dtype = static_cast<zethus_dtype>(DType::F32);
      d.rows = rows; d.cols = cols; d.heads = h; d.head_dim = hd; d.eps = eps;
      return d;
    };
    auto push = [&](zethus_op_desc d, std::vector<BufferRef> ops, int count) {
      for (int i = 0; i < count; ++i) fused.emplace_back(d, ops);
    };
    push(fdesc(ZETHUS_OP_QWEN_GDN_CONV, 1, 8192, 0, dim, 1e-6),
         {{&far.buf, far.off[i_qkv]}, {&far.buf, far.off[i_cw]}, {&far.buf, far.off[i_ch]}}, 12);
    push(fdesc(ZETHUS_OP_QWEN_GDN_HEADS, 1, 0, heads, dim, 1e-5),
         {{&far.buf, far.off[i_qkv]}, {&far.buf, far.off[i_z]}, {&far.buf, far.off[i_ga]}, {&far.buf, far.off[i_gb]},
          {&far.buf, far.off[i_ssm]}, {&far.buf, far.off[i_ssn]}, {&far.buf, far.off[i_rec]}, {&far.buf, far.off[i_gout]}}, 12);
    push(fdesc(ZETHUS_OP_QWEN_ATTN_PREP, 1, cap, qheads, hdim, 1e-6),
         {{&far.buf, far.off[i_qg]}, {&far.buf, far.off[i_k]}, {&far.buf, far.off[i_v]}, {&far.buf, far.off[i_qkw]},
          {&far.buf, far.off[i_kc]}, {&far.buf, far.off[i_vc]}, {&far.buf, far.off[i_pos]}}, 4);
    push(fdesc(ZETHUS_OP_QWEN_ATTN_CORE, 1, cap, qheads, hdim, 0.0),
         {{&far.buf, far.off[i_qg]}, {&far.buf, far.off[i_kc]}, {&far.buf, far.off[i_vc]}, {&far.buf, far.off[i_at]},
          {&far.buf, far.off[i_pos]}}, 4);
    zethus_op_desc norm = fdesc(ZETHUS_OP_ROW_NORM, 1, 4096, 0, 0, 1e-6);
    norm.aux_dtype = static_cast<zethus_dtype>(DType::F32);
    norm.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT;
    push(norm, {{&far.buf, far.off[i_x]}, {&far.buf, far.off[i_y]}, {&far.buf, far.off[i_ssn]}}, 32);
    push(fdesc(ZETHUS_OP_ADD, 1, 4096, 0, 0, 0.0),
         {{&far.buf, far.off[i_x]}, {&far.buf, far.off[i_y]}, {&far.buf, far.off[i_x]}}, 32);
    push(fdesc(ZETHUS_OP_SILU_MUL, 1, 12288, 0, 0, 0.0),
         {{&far.buf, far.off[i_sa]}, {&far.buf, far.off[i_sb]}, {&far.buf, far.off[i_sa]}}, 16);
  }
  std::vector<zethus_op_desc> descs;
  for (int g = 0; g < kGroups; ++g) {
    zethus_op_desc d = host::make_op_desc();
    d.kind = groups[g].kind;
    d.dtype = static_cast<zethus_dtype>(DType::F32);
    d.rows = groups[g].rows;
    d.cols = groups[g].cols;
    for (int k = 0; k < groups[g].count; ++k) descs.push_back(d);
  }
  auto submit = [&](bool with_adds) {
    std::size_t n = 0;
    for (int g = 0; g < kGroups; ++g)
      for (int k = 0; k < groups[g].count; ++k, ++n) {
        const BufferRef ops[] = {wref(g, k), {&ars[g].buf, ars[g].off[ix[g]]},
                                 {&ars[g].buf, ars[g].off[io[g]]}};
        ZT_REQUIRE_OK(device().ctx.op(descs[n], ops));
        if (with_adds) {
          if (interleave && !fused.empty()) {
            const auto& f = fused[n % fused.size()];
            ZT_REQUIRE_OK(device().ctx.op(f.first, f.second));
          } else {
            ZT_REQUIRE_OK(device().ctx.op(add_d, add_ops));
          }
        }
      }
  };
  submit(true);  // warm every weight page once
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const int rounds = 10;
  auto start = std::chrono::steady_clock::now();
  for (int k = 0; k < rounds; ++k) submit(true);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const double direct_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / rounds;
  std::uint64_t g = 0;
  double graph_ms = 0.0, serial_ms = 0.0;
  if (device().ctx.graph_begin().ok()) {
    submit(true);
    ZT_REQUIRE_OK(device().ctx.graph_end(&g));
    ZT_REQUIRE_OK(device().ctx.graph_play(g));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    start = std::chrono::steady_clock::now();
    for (int k = 0; k < rounds; ++k) ZT_REQUIRE_OK(device().ctx.graph_play(g));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    graph_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / rounds;
    start = std::chrono::steady_clock::now();
    for (int k = 0; k < rounds; ++k) {
      ZT_REQUIRE_OK(device().ctx.graph_play(g));
      ZT_REQUIRE_OK(device().ctx.synchronize());
    }
    serial_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / rounds;
    // the live token has ~2 ms of host work + upload between replays; does the idle gap downclock?
    for (const double gap : {0.5, 2.0}) {
      double play_ms = 0.0, sync_ms = 0.0;
      start = std::chrono::steady_clock::now();
      for (int k = 0; k < rounds; ++k) {
        const auto p0 = std::chrono::steady_clock::now();
        ZT_REQUIRE_OK(device().ctx.graph_play(g));
        const auto p1 = std::chrono::steady_clock::now();
        ZT_REQUIRE_OK(device().ctx.synchronize());
        const auto p2 = std::chrono::steady_clock::now();
        play_ms += std::chrono::duration<double, std::milli>(p1 - p0).count();
        sync_ms += std::chrono::duration<double, std::milli>(p2 - p1).count();
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(gap));
      }
      const double work = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / rounds - gap;
      std::printf("    [hip_qwen_stage] step stream with %.2f ms SLEEP gap: %.2f ms work (play %.2f, sync %.2f)\n", gap, work,
                  play_ms / rounds, sync_ms / rounds);
    }
    for (const double gap : {2.0, 5.0, 8.0, 12.0, 50.0}) {
      double sync_ms = 0.0;
      const int gr = gap >= 50.0 ? 50 : rounds;  // sustained intermittent load, like the token loop
      start = std::chrono::steady_clock::now();
      for (int k = 0; k < gr; ++k) {
        ZT_REQUIRE_OK(device().ctx.graph_play(g));
        const auto s0 = std::chrono::steady_clock::now();
        ZT_REQUIRE_OK(device().ctx.synchronize());
        sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
        const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double, std::milli>(gap);
        while (std::chrono::steady_clock::now() < until) {}  // busy-wait: sleep_for rounds up to the 15 ms timer
      }
      const double work = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / gr - gap;
      std::printf("    [hip_qwen_stage] step stream with %.2f ms idle gap: %.2f ms work (sync %.2f, n=%d)\n", gap, work, sync_ms / gr, gr);
    }
  }
  // The real token loop uploads the embedding row (16 KB) + position (8 B) on the SAME stream right
  // before each replay. Does that upload-before-play inflate the replay's sync?
  if (g != 0) {
    Arena up;
    up.add(4096 * 4);
    up.add(8);
    std::fill(up.host.begin(), up.host.end(), std::byte{0x3C});
    up.upload_all();
    double sync_ms = 0.0;
    const auto ustart = std::chrono::steady_clock::now();
    for (int k = 0; k < rounds; ++k) {
      ZT_REQUIRE_OK(device().ctx.upload(up.buf, up.off[0], std::span<const std::byte>(up.host.data(), 4096 * 4)));
      ZT_REQUIRE_OK(device().ctx.upload(up.buf, up.off[1], std::span<const std::byte>(up.host.data(), 8)));
      ZT_REQUIRE_OK(device().ctx.graph_play(g));
      const auto s0 = std::chrono::steady_clock::now();
      ZT_REQUIRE_OK(device().ctx.synchronize());
      sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
    }
    std::printf("    [hip_qwen_stage] upload(16KB+8B)+play+sync: sync %.2f ms (total %.2f)\n", sync_ms / rounds,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ustart).count() / rounds);
    ZT_REQUIRE_OK(device().ctx.graph_destroy(g));
  }
  std::printf("    [hip_qwen_stage] step stream (%d gemv + %d %s, ~5 GB, %s): direct %.2f ms, graph %.2f ms, graph+sync %.2f ms\n",
              kGemv, kGemv, interleave ? "fused" : "add", separate ? "separate bufs" : "arenas", direct_ms, graph_ms, serial_ms);
  ZT_CHECK(direct_ms < 100.0);
}

ZT_TEST(hip_qwen_stage, probe_one_value_through_gdn_conv) {
  // the real channel width (8192), T=1, all ones: acc = 3, silu(3) = 2.8577; q rows normalize to the
  // scale, k rows to the norm, v rows stay. One number per region says where the kernel is writing.
  const std::int64_t T = 1, ch = 8192, dim = 128;
  std::vector<float> qkv(static_cast<std::size_t>(T * ch), 0.0f);
  std::vector<float> conv_w(static_cast<std::size_t>(ch * 4), 1.0f);
  std::vector<float> hist(static_cast<std::size_t>(ch * 3), 1.0f);
  std::vector<float> qkv_h = qkv, hist_h = hist;
  const auto d = qwen_desc(ZETHUS_OP_QWEN_GDN_CONV, T, ch, 0, dim, 1e-6);
  host_run(d, {qkv_h.data(), conv_w.data(), hist_h.data()});
  Arena ar;
  const std::size_t i_qkv = ar.add(qkv.size() * 4); ar.fill(i_qkv, qkv);
  const std::size_t i_w = ar.add(conv_w.size() * 4); ar.fill(i_w, conv_w);
  const std::size_t i_h = ar.add(hist.size() * 4); ar.fill(i_h, hist);
  ar.upload_all();
  const BufferRef ops[] = {{&ar.buf, ar.off[i_qkv]}, {&ar.buf, ar.off[i_w]}, {&ar.buf, ar.off[i_h]}};
  ZT_REQUIRE_OK(device().ctx.op(d, ops));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto got = ar.read(i_qkv, qkv.size());
  std::printf("    [probe] host[0]=%.6f host[200]=%.6f | card[0]=%.6f card[200]=%.6f | hist host %.4f card %.4f\n",
              qkv_h[0], qkv_h[200], got[0], got[200], hist_h[0], ar.read(i_h, 1)[0]);
}

ZT_TEST(hip_qwen_stage, probe_gdn_heads_state_only) {
  // T=1, k all zero: the delta term vanishes into v only through S rows... simpler: q also zero, so
  // the head's state ends g * S0 exactly, and the out row is zero. rec[h]/S0 reads the g each side used.
  const std::int64_t T = 1;
  XorShift rng{31};
  std::vector<float> qkv(static_cast<std::size_t>(T * kChannels), 0.0f);
  for (std::size_t c = 2048; c < 4096; ++c) qkv[c] = 0.25f;   // k rows nonzero so delta and mem are exercised
  for (std::size_t c = 4096; c < 8192; ++c) qkv[c] = 0.5f;    // v rows nonzero
  std::vector<float> z(static_cast<std::size_t>(T * kHeads * kDim));
  std::vector<float> ab(static_cast<std::size_t>(T * kHeads * 2)), a(static_cast<std::size_t>(T * kHeads)), b(a.size()), ssm(kHeads * 2), ssn(kDim);
  std::fill(a.begin(), a.end(), 0.1f);
  std::fill(b.begin(), b.end(), 0.1f);
  std::vector<float> rec(static_cast<std::size_t>(kHeads * kDim * kDim), 0.5f);
  for (auto& x : z) x = 1.0f;
  for (auto& x : ab) x = 0.1f;
  for (auto& x : ssm) x = -0.5f;
  for (auto& x : ssn) x = 1.0f;
  std::vector<float> out_h(static_cast<std::size_t>(T * kHeads * kDim)), rec_h = rec;
  const auto d = qwen_desc(ZETHUS_OP_QWEN_GDN_HEADS, T, 0, kHeads, kDim, 1e-5);
  host_run(d, {qkv.data(), z.data(), a.data(), b.data(), ssm.data(), ssn.data(), rec_h.data(), out_h.data()});
  std::vector<float> out_h2(static_cast<std::size_t>(T * kHeads * kDim)), rec_h2 = rec;
  host_run(d, {qkv.data(), z.data(), a.data(), b.data(), ssm.data(), ssn.data(), rec_h2.data(), out_h2.data()});
  const float sp = 0.1f + (-0.5f);
  const float g = std::exp(-0.5f * std::log1p(std::exp(sp)));
  {  // head 0: S ends g*S0 + k*beta*(v - dim*g*S0*k), all constants: -1.1723
    const double mem = static_cast<double>(kDim) * g * 0.5 * 0.25;
    const double want = g * 0.5 + 0.25 * (1.0 / (1.0 + std::exp(-0.1))) * (0.5 - mem);
    ZT_CHECK(std::abs(rec_h[0] - static_cast<float>(want)) < 1e-4);
  }
  Arena ar;
  const std::size_t a1 = ar.add(qkv.size() * 4); ar.fill(a1, qkv);
  const std::size_t a2 = ar.add(z.size() * 4); ar.fill(a2, z);
  const std::size_t a3 = ar.add(ab.size() * 4); ar.fill(a3, ab);  // (kept: a3 unused for heads; a/b go below)
  const std::size_t a3b = ar.add(a.size() * 4); ar.fill(a3b, a);
  const std::size_t a3c = ar.add(b.size() * 4); ar.fill(a3c, b);
  const std::size_t a4 = ar.add(ssm.size() * 4); ar.fill(a4, ssm);
  const std::size_t a5 = ar.add(ssn.size() * 4); ar.fill(a5, ssn);
  const std::size_t a6 = ar.add(rec.size() * 4); ar.fill(a6, rec);
  const std::size_t a7 = ar.add(out_h.size() * 4);
  ar.upload_all();
  const BufferRef ops[] = {{&ar.buf, ar.off[a1]}, {&ar.buf, ar.off[a2]}, {&ar.buf, ar.off[a3b]}, {&ar.buf, ar.off[a3c]},
                           {&ar.buf, ar.off[a4]}, {&ar.buf, ar.off[a5]}, {&ar.buf, ar.off[a6]}, {&ar.buf, ar.off[a7]}};
  ZT_REQUIRE_OK(device().ctx.op(d, ops));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto got_rec = ar.read(a6, rec.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < rec_h.size(); ++i) worst = std::max(worst, static_cast<double>(std::abs(got_rec[i] - rec_h[i])));
  std::printf("      card rec[0]=%.6f rec[1]=%.6f rec[16384]=%.6f worst abs diff %.3e\n", got_rec[0], got_rec[1],
              got_rec[16384], worst);
  std::printf("      host h17 r0..7: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f | card r16: %.4f\\n", rec_h[17*16384], rec_h[17*16384+128], rec_h[17*16384+256],
              rec_h[17*16384+384], rec_h[17*16384+512], rec_h[17*16384+640], rec_h[17*16384+768], rec_h[17*16384+896], got_rec[17*16384+16*128]);
  ZT_CHECK(worst < 1e-5);
}

ZT_TEST(hip_qwen_stage, probe_attn_core_deterministic) {
  // q all 1 for dim, k rows t' all (t'+1)/100, v rows t' all constant (t'+1)/10, gate 0: the softmax
  // of linearly increasing scores and the value mix are hand-computable for row (t=0, h=0).
  const std::int64_t qheads = 16, dim = 256, cap = 8, T = 1, p0 = 3;
  const std::int64_t kv = qheads / 4;
  std::vector<float> qg(static_cast<std::size_t>(T * qheads * dim * 2), 0.0f);
  for (std::size_t i = 0; i < qg.size(); ++i) qg[i] = std::sin(0.01f * static_cast<float>(i));
  for (std::int64_t tt = 0; tt < T; ++tt)     // gate halves constant 0.5-sigmoid: outputs ARE the probabilities
    for (std::int64_t hh = 0; hh < qheads; ++hh)
      for (std::int64_t dd = 0; dd < dim; ++dd) qg[(tt * qheads + hh) * dim * 2 + dim + dd] = 0.0f;
  std::vector<float> kc(static_cast<std::size_t>(cap * kv * dim)), vc = kc;
  std::vector<float> attn_h(static_cast<std::size_t>(T * qheads * dim));
  for (std::size_t i = 0; i < kc.size(); ++i) kc[i] = std::cos(0.013f * static_cast<float>(i));
  for (std::size_t i = 0; i < vc.size(); ++i) vc[i] = std::sin(0.011f * static_cast<float>(i));
  const auto dcore = qwen_desc(ZETHUS_OP_QWEN_ATTN_CORE, T, cap, qheads, dim, 0.0, static_cast<double>(p0));
  std::vector<float> posv = {static_cast<float>(p0), 0.0f};
  host_run(dcore, {qg.data(), kc.data(), vc.data(), attn_h.data(), posv.data()});
  Arena ar;
  const std::size_t b1 = ar.add(qg.size() * 4); ar.fill(b1, qg);
  const std::size_t b2 = ar.add(kc.size() * 4); ar.fill(b2, kc);
  const std::size_t b3 = ar.add(vc.size() * 4); ar.fill(b3, vc);
  const std::size_t b4 = ar.add(attn_h.size() * 4);
  const std::size_t b5 = ar.add(8); ar.fill(b5, posv);
  ar.upload_all();
  const BufferRef o[] = {{&ar.buf, ar.off[b1]}, {&ar.buf, ar.off[b2]}, {&ar.buf, ar.off[b3]}, {&ar.buf, ar.off[b4]}, {&ar.buf, ar.off[b5]}};
  ZT_REQUIRE_OK(device().ctx.op(dcore, o));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto got = ar.read(b4, attn_h.size());
  std::printf("      core probe (T=3, p0=5, sinusoidal): host %.6f card %.6f\n", attn_h[0], got[0]);
  {  // one-hot v probe: row j = 1 everywhere else 0: the cell exposes the softmax weight p_j directly
    for (int j = 0; j <= static_cast<int>(p0) + static_cast<int>(T) - 1; ++j) {
      std::vector<float> vcj(static_cast<std::size_t>(cap * kv * dim), 0.0f);
      for (std::int64_t d = 0; d < dim; ++d) vcj[(static_cast<std::size_t>(j) * kv) * dim + d] = 1.0f;
      std::vector<float> attn_j(static_cast<std::size_t>(T * qheads * dim));
      host_run(dcore, {qg.data(), kc.data(), vcj.data(), attn_j.data(), posv.data()});
      Arena arj;
      const std::size_t c1 = arj.add(qg.size() * 4); arj.fill(c1, qg);
      const std::size_t c2 = arj.add(kc.size() * 4); arj.fill(c2, kc);
      const std::size_t c3 = arj.add(vcj.size() * 4); arj.fill(c3, vcj);
      const std::size_t c4 = arj.add(attn_j.size() * 4);
      const std::size_t c5 = arj.add(8); arj.fill(c5, posv);
      arj.upload_all();
      const BufferRef oj[] = {{&arj.buf, arj.off[c1]}, {&arj.buf, arj.off[c2]}, {&arj.buf, arj.off[c3]}, {&arj.buf, arj.off[c4]},
                              {&arj.buf, arj.off[c5]}};
      ZT_REQUIRE_OK(device().ctx.op(dcore, oj));
      ZT_REQUIRE_OK(device().ctx.synchronize());
      const auto gj = arj.read(c4, attn_j.size());
      std::printf("      p_%d: host %.6f card %.6f | d1 h %.6f c %.6f | d2 h %.6f c %.6f\n", j, attn_j[0], gj[0], attn_j[1], gj[1], attn_j[2], gj[2]);
    }
  }
  double w = 0;
  for (std::size_t i = 0; i < attn_h.size(); ++i) w = std::max(w, static_cast<double>(std::abs(attn_h[i] - got[i])));
  std::printf("      core probe worst abs %.3e\n", w);
  for (std::int64_t tt = 0; tt < T; ++tt)
    for (std::int64_t hh = 0; hh < qheads; ++hh) {
      double e = 0;
      for (std::int64_t dd = 0; dd < dim; ++dd)
        e = std::max(e, static_cast<double>(std::abs(attn_h[(tt * qheads + hh) * dim + dd] - got[(tt * qheads + hh) * dim + dd])));
      if (e > 2e-3) std::printf("      (t=%lld,h=%lld) err %.3e ", static_cast<long long>(tt), static_cast<long long>(hh), e);
    }
  std::printf("\n");
  ZT_CHECK(w < 2e-3);
}
