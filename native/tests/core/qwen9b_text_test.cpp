// Z-839 Step 1a: the native Qwen 9B text encoder and prompt enhancer refuse honestly until real inference lands.
// load / encode_ids / encode_text / enhance_prompt must return Errc::Unsupported, never PRNG embeddings,
// hash-bucket tokens or canned prompt text. The gateway's Prompt+ stage runs in Python (prompt_plus.rewrite),
// so this native path is unused there and must not fabricate. format_instructions stays a real public helper.
// Host code only: zethus_qwen9b links backend_host + formats + runtime, no checkpoint, no card, no plugin.
#include "zt_test.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "zethus/core/qwen35_vision.hpp"
#include "zethus/core/qwen9b_text.hpp"
#include "zethus/tokenizers/tokenizer.hpp"

using namespace zethus;

ZT_TEST(qwen9b_text, load_refuses_with_unsupported_until_weights_are_real) {
  const Result<std::shared_ptr<core::qwen9b::Qwen9bEngine>> engine =
      core::qwen9b::Qwen9bEngine::load("outputs/no_such_qwen9b_checkpoint");
  ZT_CHECK_ERR(engine, Errc::Unsupported);
}

ZT_TEST(qwen9b_text, encode_text_and_encode_ids_refuse_rather_than_emit_noise) {
  core::qwen9b::Qwen9bEngine engine(core::qwen9b::Qwen9bConfig{}, "outputs/no_such_qwen9b_checkpoint", nullptr);

  ZT_CHECK_ERR(engine.encode_text("a courier stops in the rain"), Errc::Unsupported);

  const std::vector<std::int64_t> ids{1, 2, 3};
  ZT_CHECK_ERR(engine.encode_ids(ids), Errc::Unsupported);
}

ZT_TEST(qwen9b_text, enhance_prompt_refuses_rather_than_append_canned_text) {
  core::qwen9b::Qwen9bEngine engine(core::qwen9b::Qwen9bConfig{}, "outputs/no_such_qwen9b_checkpoint", nullptr);
  ZT_CHECK_ERR(engine.enhance_prompt("a courier stops in the rain", "enhance", "wan22", "video"), Errc::Unsupported);
}

ZT_TEST(qwen9b_text, a_cancel_before_work_is_honored) {
  core::qwen9b::Qwen9bEngine engine(core::qwen9b::Qwen9bConfig{}, "outputs/no_such_qwen9b_checkpoint", nullptr);
  ZT_CHECK_ERR(engine.encode_text("a courier", 512, [] { return true; }), Errc::Cancelled);
}

ZT_TEST(qwen9b_text, format_instructions_is_still_a_real_public_helper) {
  const std::string h3 = core::qwen9b::format_instructions("h3_fl2va", "video");
  ZT_CHECK(!h3.empty());
  const std::string still = core::qwen9b::format_instructions("krea2_turbo", "image");
  ZT_CHECK(!still.empty());
  ZT_CHECK(h3 != still);
}

ZT_TEST(qwen9b_text, real_q4_k_gguf_loads_and_embeds_real_tokens) {
  std::filesystem::path dir;
  if (const char* env = std::getenv("ZETHUS_QWEN9B_DIR")) {
    dir = env;
  } else {
#ifdef ZETHUS_REPO_ROOT_DIR
    dir = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/encoders/Qwen3_5_9B_Abliterated";
#else
    dir = "ckpts/encoders/Qwen3_5_9B_Abliterated";
#endif
  }
  if (!std::filesystem::is_directory(dir)) ZT_SKIP("the Qwen3.5 Prompt+ checkpoint is not at " + dir.string());

  auto loaded = core::qwen9b::Qwen9bEngine::load(dir);
  ZT_REQUIRE_OK(loaded);
  auto engine = std::move(loaded).value();
  ZT_CHECK(engine->config().hidden_size == 4096u);
  ZT_CHECK(engine->config().vocab_size == 248320u);

  // Two different token ids must give two different, finite embedding rows.
  const std::vector<std::int64_t> ids{151644, 872};
  auto emb = engine->encode_ids(ids);
  ZT_REQUIRE_OK(emb);
  ZT_CHECK_EQ(emb.value().tokens, std::uint32_t{2});
  ZT_CHECK_EQ(emb.value().hidden_size, std::uint32_t{4096});
  ZT_REQUIRE_EQ(emb.value().values.size(), std::size_t{8192});
  bool all_finite = true, any_nonzero = false;
  for (float v : emb.value().values) {
    all_finite = all_finite && std::isfinite(v);
    any_nonzero = any_nonzero || (v != 0.0f);
  }
  ZT_CHECK(all_finite);
  ZT_CHECK(any_nonzero);
  bool different = false;
  for (std::size_t d = 0; d < 4096; ++d) {
    if (emb.value().values[d] != emb.value().values[4096 + d]) { different = true; break; }
  }
  ZT_CHECK(different);

  // Text encoding goes through the real native tokenizer.
  auto text = engine->encode_text("a courier stops in the rain");
  ZT_REQUIRE_OK(text);
  ZT_CHECK(text.value().tokens > 0);
  ZT_CHECK_EQ(text.value().values.size(), static_cast<std::size_t>(text.value().tokens) * 4096u);
}
ZT_TEST(qwen9b_text, real_decoder_runs_the_hybrid_layers_not_a_prng) {
  std::filesystem::path dir;
  if (const char* env = std::getenv("ZETHUS_QWEN9B_DIR")) {
    dir = env;
  } else {
#ifdef ZETHUS_REPO_ROOT_DIR
    dir = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/encoders/Qwen3_5_9B_Abliterated";
#else
    dir = "ckpts/encoders/Qwen3_5_9B_Abliterated";
#endif
  }
  if (!std::filesystem::is_directory(dir)) ZT_SKIP("the Qwen3.5 Prompt+ checkpoint is not at " + dir.string());

  auto loaded = core::qwen9b::Qwen9bEngine::load(dir);
  ZT_REQUIRE_OK(loaded);
  auto engine = std::move(loaded).value();

  // A cancel that fires after a few forward steps proves the real decoder is executing:
  // a PRNG stub would never call the cancel function inside the layer loop.
  int calls = 0;
  auto cancel = [&calls] { return ++calls > 4; };
  auto result = engine->enhance_prompt("a courier stops in the rain", "enhance", "wan22", "video", 42, {}, cancel);
  ZT_CHECK_ERR(result, Errc::Cancelled);
  ZT_CHECK(calls > 4);
}

ZT_TEST(qwen9b_text, GENERATE_check_short_output) {
  if (std::getenv("ZETHUS_QWEN9B_GENERATE_CHECK") == nullptr) {
    ZT_SKIP("set ZETHUS_QWEN9B_GENERATE_CHECK=1 and ZETHUS_QWEN9B_MAX_TOKENS to run");
  }
  std::filesystem::path dir;
  if (const char* env = std::getenv("ZETHUS_QWEN9B_DIR")) dir = env;
  else dir = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/encoders/Qwen3_5_9B_Abliterated";
  auto loaded = core::qwen9b::Qwen9bEngine::load(dir);
  ZT_REQUIRE_OK(loaded);
  auto engine = std::move(loaded).value();
  auto out = engine->enhance_prompt("a blue ceramic mug on a wooden table", "enhance", "qwen21_turbo", "image");
  ZT_REQUIRE_OK(out);
  std::printf("qwen9b native output (%u tokens, %.1fs): %s\n", out.value().tokens_generated,
              out.value().duration_seconds, out.value().text.c_str());
  ZT_CHECK(!out.value().text.empty());
}

ZT_TEST(qwen9b_text, DUMP_first_logits) {
  if (std::getenv("ZETHUS_QWEN9B_DUMP_LOGITS") == nullptr) {
    ZT_SKIP("set ZETHUS_QWEN9B_DUMP_LOGITS=1 to dump first-token logits");
  }
  std::filesystem::path dir = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/encoders/Qwen3_5_9B_Abliterated";
  auto loaded = core::qwen9b::Qwen9bEngine::load(dir);
  ZT_REQUIRE_OK(loaded);
  auto engine = std::move(loaded).value();
  // One token only: encode_ids through a single forward is done by enhance_prompt prefill with
  // a cancel after the first token, so instead dump via the generation check's first output.
  auto out = engine->enhance_prompt("a blue ceramic mug on a wooden table", "enhance", "qwen21_turbo", "image");
  ZT_REQUIRE_OK(out);
  std::printf("qwen9b DUMP text=%s\n", out.value().text.c_str());
}

ZT_TEST(qwen9b_text, DUMP_tokens_only) {
  if (std::getenv("ZETHUS_QWEN9B_DUMP_TOKENS_ONLY") == nullptr) {
    ZT_SKIP("set ZETHUS_QWEN9B_DUMP_TOKENS_ONLY=1");
  }
  std::filesystem::path dir = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/encoders/Qwen3_5_9B_Abliterated";
  auto loaded = core::qwen9b::Qwen9bEngine::load(dir);
  ZT_REQUIRE_OK(loaded);
  auto engine = std::move(loaded).value();
  // Cancel immediately after the token dump inside enhance_prompt: the dump happens before
  // the prefill loop, so the first cancel check returns Cancelled right away.
  bool first = true;
  auto cancel = [&first] { bool c = first; first = false; return c; };
  (void)engine->enhance_prompt("a blue ceramic mug on a wooden table", "enhance", "qwen21_turbo", "image",
                               42, {}, cancel);
}

ZT_TEST(qwen9b_text, DUMP_layers_fast) {
  if (std::getenv("ZETHUS_QWEN9B_DUMP_LAYERS") == nullptr) ZT_SKIP("set ZETHUS_QWEN9B_DUMP_LAYERS=1");
  std::filesystem::path dir = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/encoders/Qwen3_5_9B_Abliterated";
  auto loaded = core::qwen9b::Qwen9bEngine::load(dir);
  ZT_REQUIRE_OK(loaded);
  auto engine = std::move(loaded).value();
  int n = 0;
  auto cancel = [&n] { return ++n > 40; };
  (void)engine->enhance_prompt("a blue ceramic mug on a wooden table", "enhance", "qwen21_turbo", "image",
                               42, {}, cancel);
}

namespace {
void set_env_for_oracle(const char* name, const std::string& value) {
#ifdef _WIN32
  _putenv_s(name, value.c_str());
#else
  setenv(name, value.c_str(), 1);
#endif
}

std::vector<float> read_f32(const std::filesystem::path& path, std::size_t expected) {
  std::FILE* f = std::fopen(path.string().c_str(), "rb");
  if (f == nullptr) return {};
  std::vector<float> out(expected);
  const std::size_t got = std::fread(out.data(), sizeof(float), expected, f);
  std::fclose(f);
  if (got != expected) return {};
  return out;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

std::vector<std::pair<float, std::uint32_t>> top_k(const std::vector<float>& v, std::uint32_t k) {
  std::vector<std::pair<float, std::uint32_t>> ranked(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) ranked[i] = {v[i], static_cast<std::uint32_t>(i)};
  std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
  ranked.resize(k);
  return ranked;
}
}  // namespace

// Z-845 item 5, the parity gate: the native prefill must reproduce the REAL Python engine's
// capture (Temp/prompt_enhancer_oracle.npz, taken at compute_logits on the llm.step path) on the
// identical 27-token id sequence. Red light until the native decoder is numerically right.
// Setup: python tools/ops/compare_prompt_enhancer_oracle.py --extract   (writes the ref bins)
// Run:    ZETHUS_QWEN9B_ORACLE=1 ctest -R qwen9b   (host scalar: ~1-2 min per prefill token)
ZT_TEST(qwen9b_text, ORACLE_prefill_matches_the_real_engine) {
  if (std::getenv("ZETHUS_QWEN9B_ORACLE") == nullptr) {
    ZT_SKIP("set ZETHUS_QWEN9B_ORACLE=1 (needs the checkpoint and the extracted oracle refs)");
  }
  std::filesystem::path root;
#ifdef ZETHUS_REPO_ROOT_DIR
  root = std::filesystem::path(ZETHUS_REPO_ROOT_DIR);
#else
  root = std::filesystem::current_path();
#endif
  std::filesystem::path dir;
  if (const char* env = std::getenv("ZETHUS_QWEN9B_DIR")) dir = env;
  else dir = root / "ckpts/encoders/Qwen3_5_9B_Abliterated";
  const std::filesystem::path ids_path = root / "Temp/q9b_oracle_ids.txt";
  const std::filesystem::path hidden_ref_path = root / "Temp/q9b_oracle_hidden_ref.f32";
  const std::filesystem::path logits_ref_path = root / "Temp/q9b_oracle_logits_ref.f32";
  if (!std::filesystem::is_directory(dir)) ZT_SKIP("the Qwen3.5 Prompt+ checkpoint is not at " + dir.string());
  if (!std::filesystem::is_regular_file(ids_path) || !std::filesystem::is_regular_file(hidden_ref_path)
      || !std::filesystem::is_regular_file(logits_ref_path)) {
    ZT_SKIP("no extracted oracle refs; run: python tools/ops/compare_prompt_enhancer_oracle.py --extract");
  }

  std::int64_t ids_count = 0;
  {
    std::FILE* f = std::fopen(ids_path.string().c_str(), "r");
    ZT_REQUIRE(f != nullptr);
    long long id = 0;
    while (std::fscanf(f, "%lld", &id) == 1) ++ids_count;
    std::fclose(f);
  }
  ZT_REQUIRE(ids_count > 0);
  const auto ref_hidden = read_f32(hidden_ref_path, 4096);
  const auto ref_logits = read_f32(logits_ref_path, 248320);
  ZT_REQUIRE(!ref_hidden.empty());
  ZT_REQUIRE(!ref_logits.empty());

  auto loaded = core::qwen9b::Qwen9bEngine::load(dir);
  ZT_REQUIRE_OK(loaded);
  auto engine = std::move(loaded).value();

  set_env_for_oracle("ZETHUS_QWEN9B_RAW_IDS", ids_path.string());
  set_env_for_oracle("ZETHUS_QWEN9B_DUMP_PREFILL_AT", std::to_string(ids_count));
  set_env_for_oracle("ZETHUS_QWEN9B_MAX_TOKENS", "0");
  const auto started = std::chrono::steady_clock::now();
  auto out = engine->enhance_prompt("oracle prefill", "enhance", "wan22", "video");
  ZT_REQUIRE_OK(out);
  const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

  const auto hidden = read_f32(root / "Temp/q9b_prefill_hidden.bin", 4096);
  const auto logits = read_f32(root / "Temp/q9b_prefill_logits.bin", 248320);
  ZT_REQUIRE(!hidden.empty());
  ZT_REQUIRE(!logits.empty());

  const double cos_hidden = cosine(hidden, ref_hidden);
  const double cos_logits = cosine(logits, ref_logits);
  const auto ref_top = top_k(ref_logits, 5);
  const auto nat_top = top_k(logits, 5);
  std::printf("oracle prefill (%lld tokens, %.0fs host scalar): hidden cos=%.6f logits cos=%.6f\n",
              static_cast<long long>(ids_count), elapsed, cos_hidden, cos_logits);
  std::printf("  ref  top5:");
  for (auto& [v, i] : ref_top) std::printf(" %u:%.2f", i, v);
  std::printf("\n  native top5:");
  for (auto& [v, i] : nat_top) std::printf(" %u:%.2f", i, v);
  std::printf("\n");

  // Green light: near-unity hidden correlation (the real engine runs bf16 on the card, the
  // native prefill is fp32 host dequant of the same GGUF, so ~0.99+ is the honest bar) and the
  // same next-token decision.
  ZT_CHECK(cos_hidden > 0.99);
  ZT_CHECK(nat_top.front().second == ref_top.front().second);
}

// Z-845 green-light guard: the fast nucleus sampler (partial sort of the top-p prefix) must pick the
// exact same token as a reference full-sort sampler for the same logits, temperature, top-p and RNG
// stream. The optimization removed a ~57 ms full-vocab std::sort that idled and downclocked the GPU
// between decode steps; this asserts it changed only speed, never the sampled support or choice.
ZT_TEST(qwen9b_text, fast_nucleus_matches_full_sort_reference) {
  const auto reference = [](std::span<const float> logits, float temp, float top_p,
                            std::mt19937_64& rng) -> std::size_t {
    const std::size_t n = logits.size();
    std::vector<std::pair<float, std::size_t>> ranked(n);
    float mx = -INFINITY;
    for (std::size_t i = 0; i < n; ++i) {
      const float v = logits[i] / temp;
      ranked[i] = {v, i};
      if (v > mx) mx = v;
    }
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) total += std::exp(static_cast<double>(ranked[i].first) - mx);
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    double mass = 0.0;
    std::size_t cut = n;
    for (std::size_t i = 0; i < n; ++i) {
      mass += std::exp(static_cast<double>(ranked[i].first) - mx);
      if (mass / total >= top_p) { cut = i + 1; break; }
    }
    if (cut < 1) cut = 1;
    std::uniform_real_distribution<double> pick(0.0, mass);
    double r = pick(rng), acc = 0.0;
    std::size_t chosen = ranked.front().second;
    for (std::size_t i = 0; i < cut; ++i) {
      acc += std::exp(static_cast<double>(ranked[i].first) - mx);
      if (r <= acc) { chosen = ranked[i].second; break; }
    }
    return chosen;
  };

  std::mt19937_64 gen(0x9E3779B97F4A7C15ULL);
  std::vector<std::pair<float, std::size_t>> scratch;
  int cases = 0;

  // Peaked logits (a real LM next-token distribution): the nucleus is a tiny prefix well under k=4096,
  // so the fast path orders only that prefix. Sweep vocabulary size, temperature and top-p.
  for (const std::size_t n : {std::size_t{64}, std::size_t{5000}, std::size_t{248320}}) {
    std::vector<float> logits(n);
    std::normal_distribution<float> noise(0.0F, 2.0F);
    for (auto& v : logits) v = noise(gen);
    const std::size_t peak = gen() % n;
    logits[peak] += 18.0F;  // a dominant token, as after a real forward step
    for (const float temp : {0.85F, 1.0F, 1.3F}) {
      for (const float top_p : {0.5F, 0.9F, 0.99F}) {
        const std::uint64_t seed = gen();
        std::mt19937_64 fast_rng(seed), ref_rng(seed);
        const std::size_t fast = core::qwen9b::detail::nucleus_pick(logits, temp, top_p, fast_rng, scratch);
        const std::size_t ref = reference(logits, temp, top_p, ref_rng);
        ZT_REQUIRE_EQ(fast, ref);
        ++cases;
      }
    }
  }

  // Flat distribution whose nucleus exceeds k=4096: forces the full-sort fallback branch. With every
  // logit equal the prefix order is index order in both samplers, so mass, the draw and the choice agree.
  {
    const std::size_t n = 248320;
    std::vector<float> logits(n, 0.0F);
    const std::uint64_t seed = gen();
    std::mt19937_64 fast_rng(seed), ref_rng(seed);
    const std::size_t fast = core::qwen9b::detail::nucleus_pick(logits, 1.0F, 0.9F, fast_rng, scratch);
    const std::size_t ref = reference(logits, 1.0F, 0.9F, ref_rng);
    ZT_REQUIRE_EQ(fast, ref);
    ++cases;
  }

  std::printf("fast nucleus == full-sort reference across %d cases\n", cases);
  ZT_CHECK(cases == 28);
}

// -- Qwen3.5 vision tower (native Prompt+ image path) -----------------------------------------------------------

ZT_TEST(qwen35_vision, smart_resize_matches_transformers_table) {
  using namespace zethus::core::qwen35_vision;
  auto sz = [](std::uint32_t h, std::uint32_t w) {
    const SmartSize s = smart_resize(h, w);
    ZT_CHECK_EQ(s.height % 32u, 0u);
    ZT_CHECK_EQ(s.width % 32u, 0u);
    return s;
  };
  // Already-aligned sizes pass through.
  ZT_CHECK_EQ(sz(512, 512).height, 512u);
  ZT_CHECK_EQ(sz(512, 512).width, 512u);
  // Rounding to the nearest multiple of 32 (banker's rounding in std::round is half-away; the
  // reference uses Python round() - values off the .5 boundary agree either way).
  ZT_CHECK_EQ(sz(500, 700).height, 512u);
  ZT_CHECK_EQ(sz(500, 700).width, 704u);
  // Small images grow into the min_pixels band, keeping aspect as close as possible.
  const SmartSize small = sz(16, 16);
  ZT_CHECK(small.height * small.width >= 56u * 56u);
  // Huge images shrink into max_pixels.
  const SmartSize huge = sz(4096, 4096);
  ZT_CHECK(static_cast<double>(huge.height) * static_cast<double>(huge.width) <= 14.0 * 14.0 * 4.0 * 1280.0 + 1.0);
}

ZT_TEST(qwen35_vision, rotary_table_follows_the_reference_layout) {
  using namespace zethus::core::qwen35_vision;
  // The reference's rot_pos_emb + forward: per patch, pos_ids = (row, col) over the patch grid; the
  // axis table has 18 frequencies (inv_freq = 1 / 10000^(2i / 36)); rotary_pos_emb per patch is
  // [row(18) | col(18)] (36) and emb = cat((rot, rot)) gives 72 as [row(18) | col(18) | row(18) | col(18)].
  // Paired by rotate_half (i with i + 36): dim i and dim i + 36 hold the same row (or col) angle.
  const std::uint32_t gh = 4, gw = 4;
  const VisionRotaryTable t = vision_rotary_table(gh, gw);
  ZT_CHECK_EQ(t.cos.size(), std::size_t(gh * gw * 72));
  ZT_CHECK_EQ(t.sin.size(), std::size_t(gh * gw * 72));
  const std::uint32_t mw = gw / 2;
  bool ok = true;
  for (std::uint32_t r = 0; r < gh; ++r) {
    for (std::uint32_t c = 0; c < gw; ++c) {
      const std::size_t tok = ((r / 2) * mw + (c / 2)) * 4 + (r % 2) * 2 + (c % 2);  // merged-block order
      for (std::uint32_t i = 0; i < 18; ++i) {
        const double inv = 1.0 / std::pow(10000.0, static_cast<double>(2 * i) / 36.0);
        const double fr = static_cast<double>(r) * inv, fc = static_cast<double>(c) * inv;
        const float* oc = &t.cos[tok * 72];
        const float* os = &t.sin[tok * 72];
        auto near = [](float a, double b) { return std::fabs(static_cast<double>(a) - b) <= 1e-5; };
        if (!near(oc[i], std::cos(fr)) || !near(oc[36 + i], std::cos(fr))) ok = false;
        if (!near(oc[18 + i], std::cos(fc)) || !near(oc[54 + i], std::cos(fc))) ok = false;
        if (!near(os[i], std::sin(fr)) || !near(os[36 + i], std::sin(fr))) ok = false;
        if (!near(os[18 + i], std::sin(fc)) || !near(os[54 + i], std::sin(fc))) ok = false;
      }
    }
  }
  ZT_CHECK(ok);
}

namespace {
host::Context vision_mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}
std::filesystem::path vision_checkpoint_dir() {
#ifdef ZETHUS_REPO_ROOT_DIR
  return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/encoders/Qwen3_5_9B_Abliterated";
#else
  return "ckpts/encoders/Qwen3_5_9B_Abliterated";
#endif
}
}  // namespace

ZT_TEST(qwen35_vision, tower_refuses_a_missing_checkpoint_by_name) {
  host::Context ctx = vision_mock_context();
  Result<core::qwen35_vision::VisionTower> tower =
      core::qwen35_vision::VisionTower::create(ctx, "outputs/no_such_vision_checkpoint");
  ZT_CHECK(!tower);
  ZT_CHECK(tower.error().message.find("Qwen3.5-9B-vision_bf16") != std::string::npos);
}

ZT_TEST(qwen35_vision, encodes_a_gradient_to_finite_merged_features) {
  const std::filesystem::path dir = vision_checkpoint_dir();
  if (!std::filesystem::is_regular_file(dir / "Qwen3.5-9B-vision_bf16.safetensors")) {
    ZT_SKIP("the Qwen3.5 vision checkpoint is not at " + dir.string());
  }
#ifdef _WIN32
  (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", "6144");
#else
  (void)setenv("ZETHUS_MOCK_MEMORY_MB", "6144", 1);
#endif
  host::Context ctx = vision_mock_context();
  Result<core::qwen35_vision::VisionTower> tower = core::qwen35_vision::VisionTower::create(ctx, dir);
  ZT_REQUIRE_OK(tower);

  // 64x64 horizontal gradient in [-1, 1]: patch grid 4x4, merged grid 2x2 => 4 feature rows.
  core::qwen35_vision::VisionInput img;
  img.height = 64;
  img.width = 64;
  img.rgb.resize(static_cast<std::size_t>(64) * 64 * 3);
  for (std::uint32_t y = 0; y < 64; ++y) {
    for (std::uint32_t x = 0; x < 64; ++x) {
      const float v = static_cast<float>(x) / 63.0F * 2.0F - 1.0F;
      for (std::size_t c = 0; c < 3; ++c) {
        img.rgb[(static_cast<std::size_t>(y) * 64 + x) * 3 + c] = v;
      }
    }
  }
  Result<std::vector<float>> feats = tower.value().encode(img);
  ZT_REQUIRE_OK(feats);
  ZT_CHECK_EQ(feats.value().size(), std::size_t(4 * 4096));
  bool finite = true;
  double norm = 0.0;
  for (const float v : feats.value()) {
    if (!std::isfinite(v)) finite = false;
    norm += static_cast<double>(v) * v;
  }
  ZT_CHECK(finite);
  ZT_CHECK(norm > 0.0);

  // A vertical gradient must not produce the horizontal one's features: the tower reads
  // position, so transposing the picture transposes the features.
  core::qwen35_vision::VisionInput img2;
  img2.height = 64;
  img2.width = 64;
  img2.rgb.resize(static_cast<std::size_t>(64) * 64 * 3);
  for (std::uint32_t y = 0; y < 64; ++y) {
    for (std::uint32_t x = 0; x < 64; ++x) {
      const float v = static_cast<float>(y) / 63.0F * 2.0F - 1.0F;
      for (std::size_t c = 0; c < 3; ++c) {
        img2.rgb[(static_cast<std::size_t>(y) * 64 + x) * 3 + c] = v;
      }
    }
  }
  Result<std::vector<float>> feats2 = tower.value().encode(img2);
  ZT_REQUIRE_OK(feats2);
  double diff = 0.0;
  for (std::size_t i = 0; i < feats.value().size(); ++i) {
    const double d = feats.value()[i] - feats2.value()[i];
    diff += d * d;
  }
  ZT_CHECK(diff > 1.0);
}

// The tower against the vendored reference (modeling_qwen3_5.Qwen3_5VisionModel, float32 on CPU) on the same
// 64x64 gradient: tools/ops/gen_qwen35_vision_golden.py wrote the golden (native/tests/data/qwen35_vision_64x64_golden.f32).
// A wrong rotary layout (the tower's own 2D angles) or any other step drift shows up here at once.
ZT_TEST(qwen35_vision, the_tower_matches_the_reference_features_on_a_gradient) {
  using namespace zethus::core::qwen35_vision;
  const std::filesystem::path dir = vision_checkpoint_dir();
  if (!std::filesystem::is_regular_file(dir / "Qwen3.5-9B-vision_bf16.safetensors")) {
    ZT_SKIP("the Qwen3.5 vision checkpoint is not at " + dir.string());
  }
  std::filesystem::path root;
#ifdef ZETHUS_REPO_ROOT_DIR
  root = std::filesystem::path(ZETHUS_REPO_ROOT_DIR);
#else
  root = std::filesystem::current_path();
#endif
  const auto gold = read_f32(root / "native/tests/data/qwen35_vision_64x64_golden.f32", 4 * 4096);
  ZT_REQUIRE(!gold.empty());
#ifdef _WIN32
  (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", "6144");
#else
  (void)setenv("ZETHUS_MOCK_MEMORY_MB", "6144", 1);
#endif
  host::Context ctx = vision_mock_context();
  Result<core::qwen35_vision::VisionTower> tower = core::qwen35_vision::VisionTower::create(ctx, dir);
  ZT_REQUIRE_OK(tower);
  // The golden's image (tools/ops/gen_qwen35_vision_golden.py): u8 = round(x * 255 / 63), v = u8 / 127.5 - 1 in every channel.
  core::qwen35_vision::VisionInput img;
  img.height = 64;
  img.width = 64;
  img.rgb.resize(static_cast<std::size_t>(64) * 64 * 3);
  for (std::uint32_t x = 0; x < 64; ++x) {
    const int u8 = static_cast<int>(std::lround(static_cast<double>(x) * 255.0 / 63.0));
    const float v = static_cast<float>(u8) / 127.5F - 1.0F;
    for (std::uint32_t y = 0; y < 64; ++y) {
      for (std::size_t c = 0; c < 3; ++c) img.rgb[(static_cast<std::size_t>(y) * 64 + x) * 3 + c] = v;
    }
  }
  Result<std::vector<float>> feats = tower.value().encode(img);
  ZT_REQUIRE_OK(feats);
  ZT_CHECK_EQ(feats.value().size(), std::size_t(4 * 4096));
  double worst_cos = 1.0, worst_rms = 0.0;
  for (std::size_t tok = 0; tok < 4; ++tok) {
    std::vector<float> a(feats.value().begin() + static_cast<std::ptrdiff_t>(tok * 4096),
                         feats.value().begin() + static_cast<std::ptrdiff_t>((tok + 1) * 4096));
    std::vector<float> b(gold.begin() + static_cast<std::ptrdiff_t>(tok * 4096),
                         gold.begin() + static_cast<std::ptrdiff_t>((tok + 1) * 4096));
    const double cs = cosine(a, b);
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < 4096; ++i) {
      num += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
      den += static_cast<double>(b[i]) * b[i];
    }
    const double rms = std::sqrt(num / (den + 1e-30));
    std::printf("  vision golden token %zu: cosine %.6f  rel rms %.4f\n", tok, cs, rms);
    worst_cos = std::min(worst_cos, cs);
    worst_rms = std::max(worst_rms, rms);
  }
  ZT_CHECK(worst_cos > 0.999);
  ZT_CHECK(worst_rms < 0.05);
}

// The image prompt's rope positions against Qwen3_5Model.get_rope_index / get_vision_position_ids
// (mrope_section [11, 11, 10]): text rows linear; image rows (t = the image's first position, h = t + row,
// w = t + col over the merged grid); text after the image continues at t + max(merge_h, merge_w).
// (Numbers pinned from the reference method on a toy sequence: 5 text rows, grid 1x4x6 -> 2x3 merged, 4 text rows.)
ZT_TEST(qwen9b_text, the_image_prefill_plan_follows_the_reference_mrope_positions) {
  std::uint32_t next = 0;
  const auto plan = core::qwen9b::vision_rope_plan(5 + 6 + 4, 5, 6, 2, 3, &next);
  ZT_REQUIRE_EQ(plan.size(), std::size_t(15));
  const std::uint32_t expect[15][3] = {
      {0, 0, 0},  {1, 1, 1},  {2, 2, 2},  {3, 3, 3},  {4, 4, 4},
      {5, 5, 5},  {5, 5, 6},  {5, 5, 7},  {5, 6, 5},  {5, 6, 6},  {5, 6, 7},
      {8, 8, 8},  {9, 9, 9},  {10, 10, 10}, {11, 11, 11}};
  for (std::size_t i = 0; i < 15; ++i) {
    ZT_CHECK_EQ(plan[i].t, expect[i][0]);
    ZT_CHECK_EQ(plan[i].h, expect[i][1]);
    ZT_CHECK_EQ(plan[i].w, expect[i][2]);
  }
  ZT_CHECK_EQ(next, 12u);  // one past the largest position (11): the first decode token
  for (std::uint32_t i = 0; i < 32; ++i) {
    ZT_CHECK_EQ(core::qwen9b::mrope_axis(i), i % 3 == 1 ? 1u : (i % 3 == 2 ? 2u : 0u));
  }
  // A taller grid (merged 3 x 2): rows and columns swap roles with merge_h / merge_w.
  const auto p2 = core::qwen9b::vision_rope_plan(5 + 6 + 4, 5, 6, 3, 2, &next);
  ZT_REQUIRE_EQ(p2.size(), std::size_t(15));
  ZT_CHECK_EQ(p2[6].t, 5u);  ZT_CHECK_EQ(p2[6].h, 5u);  ZT_CHECK_EQ(p2[6].w, 6u);
  ZT_CHECK_EQ(p2[7].t, 5u);  ZT_CHECK_EQ(p2[7].h, 6u);  ZT_CHECK_EQ(p2[7].w, 5u);
  ZT_CHECK_EQ(p2[10].t, 5u); ZT_CHECK_EQ(p2[10].h, 7u); ZT_CHECK_EQ(p2[10].w, 6u);
  ZT_CHECK_EQ(p2[11].t, 8u); ZT_CHECK_EQ(p2[11].h, 8u); ZT_CHECK_EQ(p2[11].w, 8u);
  ZT_CHECK_EQ(next, 12u);
  // A grid that disagrees with the token count, or a span outside the rows, has no plan.
  ZT_CHECK(core::qwen9b::vision_rope_plan(15, 5, 6, 2, 2, &next).empty());
  ZT_CHECK(core::qwen9b::vision_rope_plan(10, 5, 6, 2, 3, &next).empty());
  ZT_CHECK(core::qwen9b::vision_rope_plan(15, 5, 6, 0, 3, &next).empty());
  ZT_CHECK(core::qwen9b::vision_rope_plan(15, 5, 6, 2, 0, &next).empty());
}

// -- Prompt+ rewrite hygiene: the think trace never reaches the image model, and each family's
// instructions carry that model's structure and its optimal length target. -----------------------

ZT_TEST(qwen9b_text, a_think_block_never_reaches_the_enhanced_prompt) {
  using core::qwen9b::strip_thinking;
  // No think block: the text passes through, trimmed.
  ZT_CHECK_EQ(strip_thinking("  A quiet street at dawn.  "), std::string("A quiet street at dawn."));
  // A whole <think>...</think> block of the model's own: dropped, the answer kept.
  ZT_CHECK_EQ(strip_thinking("<think>\nThe user wants...\n</think>\n\nA woman in a red jacket."),
              std::string("A woman in a red jacket."));
  // The H3 image families generate their thinking inside the prompt's open <think>, so the answer
  // simply follows the closing tag.
  ZT_CHECK_EQ(strip_thinking("Let me plan the shot.</think>A woman walks home."),
              std::string("A woman walks home."));
  // Unclosed (or answer-less) think: the budget ran out mid-reasoning -> empty, so the caller
  // falls back to the user's prompt instead of leaking the trace.
  ZT_CHECK_EQ(strip_thinking("<think>The user wants a street. I should describe the light"), std::string());
  ZT_CHECK_EQ(strip_thinking("reasoning cut off</think>   "), std::string());
  // A <think> block after a first close tag is dropped too.
  ZT_CHECK_EQ(strip_thinking("plan</think>answer<think>more</think> done"), std::string("answer done"));
}

ZT_TEST(qwen9b_text, format_instructions_carry_each_models_structure_and_length_target) {
  using core::qwen9b::format_instructions;
  // MiniMax H3 FL2VA: the three-field structure with the dialogue and cut grammar the H3 video
  // model parses (the native template was missing <scenetrans>/<cutoff> and the Picture variants).
  const std::string h3 = format_instructions("h3_fl2va", "video");
  for (const char* field : {"integrated_multimodal_description:", "overall_soundscape:", "non_diegetic_music:"}) {
    ZT_CHECK(h3.find(field) != std::string::npos);
  }
  ZT_CHECK(h3.find("<d>[English]") != std::string::npos);
  ZT_CHECK(h3.find("<scenetrans>") != std::string::npos);
  ZT_CHECK(h3.find("<cutoff>") != std::string::npos);
  // H3 still image: one paragraph, 60-120 words.
  ZT_CHECK(format_instructions("ph3_image", "image").find("60 to 120 words") != std::string::npos);
  // LTX 2.5: 60-100 words; the image-to-video variant carries the motion rules.
  ZT_CHECK(format_instructions("ltx25_distilled", "video").find("60 to 100 words") != std::string::npos);
  const std::string ltxi = format_instructions("ltx25_distilled", "video", true);
  ZT_CHECK(ltxi.find("60 to 100 words") != std::string::npos);
  ZT_CHECK(ltxi.find("Describe motion and change") != std::string::npos);
  // Wan 2.2: 150 words, the cinematic structure.
  const std::string wan = format_instructions("wan22", "video");
  ZT_CHECK(wan.find("150 words") != std::string::npos);
  ZT_CHECK(wan.find("cinematographer") != std::string::npos);
  // Qwen Image 2.1: the definition's own rewrite rules (100-250 words; 40-150 for an edit).
  const std::string q = format_instructions("qwen21_turbo", "image");
  ZT_CHECK(q.find("100-250 words") != std::string::npos);
  const std::string qe = format_instructions("qwen21_turbo", "image", false, true);
  ZT_CHECK(qe.find("40-150 words") != std::string::npos);
  // Krea 2: the official prompting guide's band (120-200 words), natural sentences, no negative
  // phrasing and no empty quality tags.
  const std::string k = format_instructions("krea2_turbo", "image");
  ZT_CHECK(k.find("120 to 200 words") != std::string::npos);
  ZT_CHECK(k.find("negative phrasing") != std::string::npos);
  ZT_CHECK(k.find("quality tags") != std::string::npos);
  const std::string ke = format_instructions("krea2_turbo", "image", false, true);
  ZT_CHECK(ke.find("60 to 150 words") != std::string::npos);
  // The uncensored rule rides every still-image family (the model softened/refused without it).
  for (const std::string& s : {q, qe, k, ke, format_instructions("ph3_image", "image")}) {
    ZT_CHECK(s.find("Never refuse") != std::string::npos);
  }
  // And the per-family answer budgets sit within a tight range of their word targets.
  using core::qwen9b::answer_token_budget;
  ZT_CHECK(answer_token_budget("ltx25_distilled") < answer_token_budget("krea2_turbo"));
  ZT_CHECK(answer_token_budget("krea2_turbo") < answer_token_budget("qwen21_turbo"));
  ZT_CHECK(answer_token_budget("wan22") < answer_token_budget("h3_fl2va"));
}

ZT_TEST(qwen9b_text, h3_dialogue_grammar_is_repaired_without_changing_the_scene) {
  using core::qwen9b::normalize_h3_prompt;
  // The double-close garble seen live: `<d>English</d> Made it.</d>` -> `<d>[English] Made it.</d>`,
  // and the three field headers land on their own lines.
  const std::string garbled =
      "integrated_multimodal_description: [Shot 1] A courier stops and says (S1) <d>English</d> Made it.</d> The shot holds. "
      "overall_soundscape: Rain on the awning. non_diegetic_music: N/A";
  const std::string fixed = normalize_h3_prompt(garbled);
  ZT_CHECK(fixed.find("<d>[English] Made it.</d>") != std::string::npos);
  ZT_CHECK(fixed.find("<d>English</d>") == std::string::npos);
  ZT_CHECK(fixed.find("The shot holds.") != std::string::npos);
  ZT_CHECK(fixed.find("\noverall_soundscape: Rain on the awning.") != std::string::npos);
  ZT_CHECK(fixed.find("\nnon_diegetic_music: N/A") != std::string::npos);

  // Unclosed dialogue after the language word (also seen live).
  const std::string unclosed =
      "integrated_multimodal_description: [Shot 1] A courier stops and says (S1) <d>English</d> Made it. "
      "overall_soundscape: Rain on the awning and wet footsteps. non_diegetic_music: N/A";
  const std::string ufixed = normalize_h3_prompt(unclosed);
  ZT_CHECK(ufixed.find("<d>[English] Made it.</d>") != std::string::npos);
  ZT_CHECK(ufixed.find("\noverall_soundscape: Rain on the awning and wet footsteps.") != std::string::npos);

  // A correct three-field answer passes through unchanged.
  const std::string clean =
      "integrated_multimodal_description: [Shot 1] A courier stops and says (S1) <d>[English] Made it.</d>\n"
      "overall_soundscape: Rain on the awning.\n"
      "non_diegetic_music: N/A";
  ZT_CHECK_EQ(normalize_h3_prompt(clean), clean);

  // Blank lines between the fields are collapsed: the H3 grammar has none inside the window.
  const std::string spaced =
      "integrated_multimodal_description: [Shot 1] A courier stops and says (S1) <d>[English] Made it.</d>\n\n"
      "overall_soundscape: Rain on the awning.\n\nnon_diegetic_music: N/A";
  ZT_CHECK_EQ(normalize_h3_prompt(spaced), clean);

  // Missing music field closes with N/A; a missing </d> closes after the first sentence.
  const std::string partial =
      "integrated_multimodal_description: [Shot 1] A courier says (S1) <d>[English] Made it. The shot holds.\n"
      "overall_soundscape: Rain on the awning.";
  const std::string pfixed = normalize_h3_prompt(partial);
  ZT_CHECK(pfixed.find("<d>[English] Made it.</d>") != std::string::npos);
  ZT_CHECK(pfixed.find("The shot holds.") != std::string::npos);
  ZT_CHECK(pfixed.find("\nnon_diegetic_music: N/A") != std::string::npos);
}

// ---- the rewrite's allowances and token state (handoff Section 5) --------------------------------------------------

// Every family's allowances are named: the three H3 still families keep the 128 thinking tokens they had, now a cap of their own, and
// answer in 384; every other family runs as it did, without thinking, within answer_token_budget. The Krea 2 routes' target is Brief
// thinking, 64 tokens, and it is not their default yet: a default is promoted on a device receipt, never on a mock.
ZT_TEST(qwen9b_text, each_familys_allowances_are_named_and_the_h3_stills_think_under_a_cap) {
  using core::qwen9b::RewriteBudget;
  const auto budget = [](const char* family) {
    RewriteBudget b = core::qwen9b::rewrite_budget_for(family);
    return b;
  };
  for (const char* still : {"ph3_image", "minimax_h3_image", "minimax_h3_image_hybrid", "PH3_IMAGE"}) {
    const RewriteBudget b = budget(still);
    ZT_CHECK_EQ(b.thinking, std::uint32_t{128});
    ZT_CHECK_EQ(b.answer, std::uint32_t{384});
  }
  struct Other {
    const char* family;
    std::uint32_t answer;
  };
  for (const Other& other : {Other{"h3_fl2va", 360u}, Other{"ltx25_distilled", 180u}, Other{"wan22", 240u}, Other{"krea2_turbo", 300u},
                             Other{"krea2_raw", 300u}, Other{"krea_noct", 300u}, Other{"qwen21_turbo", 360u}, Other{"nobody", 300u}}) {
    const RewriteBudget b = budget(other.family);
    ZT_CHECK_EQ(b.thinking, std::uint32_t{0});
    ZT_CHECK_EQ(b.answer, other.answer);
  }
  // the two turns a rewrite can open: a family that does not think keeps the closed block it always ran with, and one that
  // thinks opens the reasoning block
  ZT_CHECK_EQ(std::string(core::qwen9b::assistant_turn_open(RewriteBudget{0, 384})),
              std::string("<|im_start|>assistant\n<think>\n\n</think>\n"));
  ZT_CHECK_EQ(std::string(core::qwen9b::assistant_turn_open(budget("ph3_image"))),
              std::string("<|im_start|>assistant\n<think>\n"));
  ZT_CHECK_EQ(std::string(core::qwen9b::assistant_turn_open(budget("krea2_turbo"))),
              std::string("<|im_start|>assistant\n<think>\n\n</think>\n"));
  ZT_CHECK_EQ(std::string(core::qwen9b::assistant_turn_open(RewriteBudget{64, 300})),
              std::string("<|im_start|>assistant\n<think>\n"));
  ZT_CHECK_EQ(core::qwen9b::kBriefThinkingTokens, std::uint32_t{64});
  static_assert(core::qwen9b::kMaxThinkingTokens >= core::qwen9b::kBriefThinkingTokens, "brief fits in what a core takes");
  ZT_CHECK_EQ(std::string(core::qwen9b::thinking_end_name(core::qwen9b::ThinkingEnd::Capped)), std::string("capped"));
}

// The token state on its own: what it keeps, when it closes the reasoning block, and when it stops.
ZT_TEST(qwen9b_text, the_token_state_closes_answers_and_stops) {
  using core::qwen9b::RewriteBudget;
  using RewriteState = core::qwen9b::detail::RewriteState;
  using RewriteStep = core::qwen9b::detail::RewriteStep;
  using core::qwen9b::RewriteTokens;
  using core::qwen9b::ThinkingEnd;
  const RewriteTokens tokens;
  {  // no thinking: the prompt closed the block, and the state is in the answer from its first token
    RewriteState s(RewriteBudget{0, 2}, tokens);
    ZT_CHECK(s.next() == RewriteStep::Sample);
    ZT_CHECK(s.take(100).keep);
    ZT_CHECK(s.take(101).keep);
    ZT_CHECK(s.next() == RewriteStep::Stop);  // the answer's allowance is used
    ZT_CHECK_EQ(s.thought(), std::uint32_t{0});
    ZT_CHECK_EQ(s.answered(), std::uint32_t{2});
    ZT_CHECK(s.thinking_end() == ThinkingEnd::None);
  }
  {  // a natural close: the model's own </think> ends the block and is not kept
    RewriteState s(RewriteBudget{64, 4}, tokens);
    s.take(7);
    s.take(8);
    const auto close = s.take(tokens.think_close);
    ZT_CHECK(!close.keep && !close.stop);
    ZT_CHECK(s.thinking_end() == ThinkingEnd::Natural);
    ZT_CHECK_EQ(s.thought(), std::uint32_t{3});
    ZT_CHECK(s.next() == RewriteStep::Sample);
    ZT_CHECK(s.take(9).keep);
    ZT_CHECK_EQ(s.answered(), std::uint32_t{1});
  }
  {  // no close: the allowance's last slot is the closing token's, so the loop closes the block and the answer stays whole
    RewriteState s(RewriteBudget{64, 4}, tokens);
    for (std::uint32_t i = 0; i < 63; ++i) {
      if (s.next() != RewriteStep::Sample) {
        zt::record_failure(__FILE__, __LINE__, "the state stopped sampling thoughts before the close's slot");
        break;
      }
      s.take(1000 + i);
    }
    ZT_CHECK_EQ(s.thought(), std::uint32_t{63});
    ZT_CHECK(s.next() == RewriteStep::Close);
    s.closed_by_cap();
    ZT_CHECK(s.next() == RewriteStep::Sample);
    ZT_CHECK(s.thinking_end() == ThinkingEnd::Capped);
    ZT_CHECK_EQ(s.thought(), std::uint32_t{64});  // the cap holds with the close counted in it
    for (std::uint32_t i = 0; i < 4; ++i) s.take(2000 + i);
    ZT_CHECK(s.next() == RewriteStep::Stop);
    ZT_CHECK_EQ(s.answered(), std::uint32_t{4});  // the thinking took nothing from the answer's allowance
  }
  {  // a turn that ends inside the reasoning block: no answer follows
    RewriteState s(RewriteBudget{64, 4}, tokens);
    s.take(7);
    const auto ended = s.take(tokens.im_end);
    ZT_CHECK(!ended.keep && ended.stop);
    ZT_CHECK(s.thinking_end() == ThinkingEnd::EarlyStop);
    ZT_CHECK(s.next() == RewriteStep::Stop);
    ZT_CHECK_EQ(s.answered(), std::uint32_t{0});
  }
  {  // an empty answer: the close is the first token and an end token the next
    RewriteState s(RewriteBudget{8, 4}, tokens);
    s.take(tokens.think_close);
    const auto ended = s.take(tokens.end_of_text);
    ZT_CHECK(!ended.keep && ended.stop);
    ZT_CHECK_EQ(s.answered(), std::uint32_t{0});
    ZT_CHECK(s.next() == RewriteStep::Stop);
  }
  {  // a </think> printed inside an answer is answer text: the decode strips such a block afterwards, as it always did
    RewriteState s(RewriteBudget{0, 4}, tokens);
    ZT_CHECK(s.take(tokens.think_close).keep);
  }
  {  // an allowance of one thinking token is the closing token alone, and nothing allowed samples nothing
    RewriteState one(RewriteBudget{1, 2}, tokens);
    ZT_CHECK(one.next() == RewriteStep::Close);
    RewriteState none(RewriteBudget{0, 0}, tokens);
    ZT_CHECK(none.next() == RewriteStep::Stop);
  }
}

// The decode loop over a scripted model: what the model would write is known before the run, and every token the loop feeds through
// the state is counted. The loop is the engine's own; only the forward is the test's.
ZT_TEST(qwen9b_text, the_decode_loop_thinks_then_answers_and_keeps_only_the_answer) {
  using core::qwen9b::RewriteBudget;
  using core::qwen9b::RewriteTokens;
  using core::qwen9b::ThinkingEnd;
  using core::qwen9b::detail::RewriteTrace;
  const RewriteTokens tokens;
  constexpr std::size_t vocab = 248320;
  const auto one_hot = [&](std::int64_t id) {
    std::vector<float> logits(vocab, -1.0e30F);
    logits[static_cast<std::size_t>(id)] = 1.0F;
    return logits;
  };
  struct Run {
    bool ok{false};
    std::string error;
    RewriteTrace trace;
    std::vector<std::int64_t> fed;  // what went through the state, in order
    int progress_calls{0};
    std::uint32_t progress_total{0};
  };
  // `script` is what the model writes: its first entry is sampled from the prefill's last logits, and every later one is the answer
  // to the token before it being fed. Past its end the model ends the turn.
  const auto run = [&](const RewriteBudget& budget, const std::vector<std::int64_t>& script, int cancel_after = -1) {
    Run out;
    std::size_t next = 1;
    const core::qwen9b::detail::RewriteForward forward = [&](std::int64_t token) -> Result<std::vector<float>> {
      out.fed.push_back(token);
      return one_hot(next < script.size() ? script[next++] : tokens.end_of_text);
    };
    int asks = 0;
    const core::qwen9b::CancelFn cancel = [&] { return cancel_after >= 0 && ++asks > cancel_after; };
    std::mt19937_64 rng(1);
    const auto progress = [&](std::uint32_t, std::uint32_t total, std::string_view) {
      ++out.progress_calls;
      out.progress_total = total;
    };
    ZT_REQUIRE(!script.empty());
    Result<RewriteTrace> trace = core::qwen9b::detail::decode_rewrite(budget, tokens, one_hot(script[0]), 1.0F, 0.9F, rng, forward,
                                                                      cancel, progress);
    if (!trace) {
      out.error = trace.error().message;
      return out;
    }
    out.ok = true;
    out.trace = std::move(trace).value();
    return out;
  };
  const auto count = [](const std::vector<std::int64_t>& fed, std::int64_t token) {
    return static_cast<std::size_t>(std::count(fed.begin(), fed.end(), token));
  };

  // zero: the closed-think prompt; the answer is all there is
  {
    const Run r = run(RewriteBudget{0, 8}, {10, 11, 12, tokens.im_end});
    ZT_REQUIRE(r.ok);
    ZT_CHECK(r.trace.answer == (std::vector<std::int64_t>{10, 11, 12}));
    ZT_CHECK(r.fed == (std::vector<std::int64_t>{10, 11, 12}));
    ZT_CHECK_EQ(r.trace.thought, std::uint32_t{0});
    ZT_CHECK(r.trace.end == ThinkingEnd::None);
    ZT_CHECK_EQ(r.progress_total, std::uint32_t{8});
    ZT_CHECK_EQ(r.progress_calls, 3);
  }
  // a natural close: three thought tokens, the model's own </think>, then the answer; no thought token is kept
  {
    const Run r = run(RewriteBudget{64, 8}, {1, 2, 3, tokens.think_close, 10, 11, tokens.im_end});
    ZT_REQUIRE(r.ok);
    ZT_CHECK(r.trace.answer == (std::vector<std::int64_t>{10, 11}));
    ZT_CHECK(r.fed == (std::vector<std::int64_t>{1, 2, 3, tokens.think_close, 10, 11}));
    ZT_CHECK_EQ(r.trace.thought, std::uint32_t{4});
    ZT_CHECK(r.trace.end == ThinkingEnd::Natural);
    ZT_CHECK_EQ(r.trace.answered, std::uint32_t{2});
  }
  // forced close at 64: a model that never closes itself thinks 63 tokens (the 64th slot is the close's), the loop feeds </think>
  // through the state exactly once, and the answer that follows is whole
  {
    std::vector<std::int64_t> script;
    for (std::int64_t i = 0; i < 63; ++i) script.push_back(1000 + i);
    script.push_back(9999);  // what this model would have written after its 63rd thought: never sampled
    script.push_back(10);
    script.push_back(11);
    script.push_back(tokens.im_end);
    const Run r = run(RewriteBudget{64, 8}, script);
    ZT_REQUIRE(r.ok);
    std::vector<std::int64_t> want;
    for (std::int64_t i = 0; i < 63; ++i) want.push_back(1000 + i);
    want.push_back(tokens.think_close);
    want.push_back(10);
    want.push_back(11);
    ZT_CHECK(r.fed == want);
    ZT_CHECK(r.trace.answer == (std::vector<std::int64_t>{10, 11}));
    ZT_CHECK_EQ(r.trace.thought, std::uint32_t{64});
    ZT_CHECK(r.trace.end == ThinkingEnd::Capped);
    ZT_CHECK_EQ(count(r.fed, tokens.think_close), std::size_t{1});
    ZT_CHECK_EQ(count(r.fed, 9999), std::size_t{0});
  }
  // an early end: the turn ends inside the reasoning block and there is no answer
  {
    const Run r = run(RewriteBudget{64, 8}, {1, 2, tokens.end_of_text, 10});
    ZT_REQUIRE(r.ok);
    ZT_CHECK(r.trace.answer.empty());
    ZT_CHECK(r.trace.end == ThinkingEnd::EarlyStop);
    ZT_CHECK_EQ(r.trace.thought, std::uint32_t{2});
    ZT_CHECK(r.fed == (std::vector<std::int64_t>{1, 2}));
  }
  // an empty answer: the block closes and the turn ends at once
  {
    const Run r = run(RewriteBudget{64, 8}, {tokens.think_close, tokens.im_end, 10});
    ZT_REQUIRE(r.ok);
    ZT_CHECK(r.trace.answer.empty());
    ZT_CHECK(r.trace.end == ThinkingEnd::Natural);
    ZT_CHECK(r.fed == (std::vector<std::int64_t>{tokens.think_close}));
  }
  // the answer's own allowance ends it
  {
    const Run r = run(RewriteBudget{0, 2}, {10, 11, 12, 13});
    ZT_REQUIRE(r.ok);
    ZT_CHECK(r.trace.answer == (std::vector<std::int64_t>{10, 11}));
    ZT_CHECK(r.fed == (std::vector<std::int64_t>{10, 11}));
  }
  // cancellation while decoding: asked before every step, honoured at once, and nothing is fed after it
  {
    const Run r = run(RewriteBudget{0, 8}, {10, 11, 12, 13, 14}, /*cancel_after=*/2);
    ZT_CHECK(!r.ok);
    ZT_CHECK(r.error.find("cancelled") != std::string::npos);
    ZT_CHECK(r.fed.size() <= 2);
    ZT_CHECK(r.fed == (std::vector<std::int64_t>{10, 11}));
  }
}

// The device stage's context is a fixed arena: whether it takes a job is judged on the rows the prefill prepared (the prompt's
// tokens and the picture's vision rows) and on both allowances.
ZT_TEST(qwen9b_text, the_device_context_is_judged_on_the_prepared_rows_and_both_allowances) {
  using core::qwen9b::RewriteBudget;
  const std::size_t capacity = core::qwen9b::detail::device_context_capacity();
  ZT_REQUIRE(capacity > 1024);
  const RewriteBudget brief{64, 384};
  ZT_CHECK(core::qwen9b::detail::device_context_takes(capacity - brief.thinking - brief.answer - 2, brief));
  ZT_CHECK(!core::qwen9b::detail::device_context_takes(capacity - brief.thinking - brief.answer - 1, brief));
  // a ceiling can change which decode runs: without thinking the same context has the thinking's rows to spare
  const RewriteBudget plain{0, 384};
  ZT_CHECK(core::qwen9b::detail::device_context_takes(capacity - plain.answer - 2, plain));
  ZT_CHECK(!core::qwen9b::detail::device_context_takes(capacity - plain.answer - 1, plain));
  ZT_CHECK(core::qwen9b::detail::device_context_takes(0, RewriteBudget{0, 0}));
}

// The delimiter ids the rewrite closes with are the installed tokenizer's own: the token state feeds </think> through the model by id.
// Needs the checkpoint's tokenizer.json (the model's weights are not read).
ZT_TEST(qwen9b_text, the_delimiters_are_what_the_installed_tokenizer_spells) {
  std::filesystem::path dir;
  if (const char* env = std::getenv("ZETHUS_QWEN9B_DIR")) {
    dir = env;
  } else {
#ifdef ZETHUS_REPO_ROOT_DIR
    dir = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/encoders/Qwen3_5_9B_Abliterated";
#else
    dir = "ckpts/encoders/Qwen3_5_9B_Abliterated";
#endif
  }
  const std::filesystem::path file = dir / "tokenizer.json";
  if (!std::filesystem::is_regular_file(file)) ZT_SKIP("the Qwen3.5 Prompt+ tokenizer is not at " + file.string());
  auto tokenizer = tokenizers::Tokenizer::from_file(file);
  ZT_REQUIRE_OK(tokenizer);
  const core::qwen9b::RewriteTokens tokens;
  const auto spelled_as = [&](const char* text) {
    auto encoding = tokenizer.value().encode(text, true);
    ZT_REQUIRE_OK(encoding);
    return std::move(encoding).value().ids;
  };
  ZT_CHECK(spelled_as("</think>") == (std::vector<std::int64_t>{tokens.think_close}));
  ZT_CHECK(spelled_as("<|im_end|>") == (std::vector<std::int64_t>{tokens.im_end}));
  ZT_CHECK(spelled_as("<|endoftext|>") == (std::vector<std::int64_t>{tokens.end_of_text}));
  // the two turns a rewrite can open: one ends inside the reasoning block, the other after an empty one
  const std::vector<std::int64_t> open = spelled_as("<|im_start|>assistant\n<think>\n");
  const std::vector<std::int64_t> closed = spelled_as("<|im_start|>assistant\n<think>\n\n</think>\n");
  ZT_REQUIRE(!open.empty() && !closed.empty());
  ZT_CHECK(std::find(open.begin(), open.end(), tokens.think_close) == open.end());
  ZT_CHECK(std::find(closed.begin(), closed.end(), tokens.think_close) != closed.end());
}
