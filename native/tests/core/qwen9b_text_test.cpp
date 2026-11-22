// Z-839 Step 1a: the native Qwen 9B text encoder and prompt enhancer refuse honestly until real inference lands.
// load / encode_ids / encode_text / enhance_prompt must return Errc::Unsupported, never PRNG embeddings,
// hash-bucket tokens or canned prompt text. The gateway's Prompt+ stage runs in Python (prompt_plus.rewrite),
// so this native path is unused there and must not fabricate. format_instructions stays a real public helper.
// Host code only: zethus_qwen9b links backend_host + formats + runtime, no checkpoint, no card, no plugin.
#include "zt_test.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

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
