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
