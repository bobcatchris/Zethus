// Z-839 Step 1a: the native Qwen 9B text encoder and prompt enhancer refuse honestly until real inference lands.
// load / encode_ids / encode_text / enhance_prompt must return Errc::Unsupported, never PRNG embeddings,
// hash-bucket tokens or canned prompt text. The gateway's Prompt+ stage runs in Python (prompt_plus.rewrite),
// so this native path is unused there and must not fabricate. format_instructions stays a real public helper.
// Host code only: zethus_qwen9b links backend_host + formats + runtime, no checkpoint, no card, no plugin.
#include "zt_test.hpp"

#include <cstdint>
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