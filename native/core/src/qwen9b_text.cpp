#include "zethus/core/qwen9b_text.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

#include "zethus/formats/json.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::core::qwen9b {

namespace {

// MiniMax H3 FL2VA / FastH3 instructions
constexpr const char* kH3Instructions =
    "Describe the resulting audiovisual scene chronologically in English: subjects, actions, camera, light and sound. "
    "Preserve exact requested speech/lettering in its original language. With control video, describe the desired result and "
    "retained context; with start/end images, describe the motion connecting them.\n\n"
    "Use these three fields together, with no blank lines inside a window:\n"
    "integrated_multimodal_description: [Shot 1] The courier stops, turns to camera and says (S1) <d>[English] Made it.</d>\n"
    "overall_soundscape: Rain on the awning and wet footsteps.\n"
    "non_diegetic_music: N/A\n\n"
    "For supplied frame anchors, prepend: `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.` "
    "Keep identity, clothes, layout and lighting consistent.\n\n"
    "Shot 1 has no timestamp. Later cuts use `[Shot N] At MM:SS.mmm, ...` with increasing times. Keep speaker IDs stable and exact speech/lyrics inside `<d>[Language] ...</d>`. "
    "Quote visible lettering separately. Ambience goes in `overall_soundscape`; audience-only score in `non_diegetic_music` (`N/A` for none).";

// LTX-Video 2.5 instructions
constexpr const char* kLtxInstructions =
    "You are an expert cinematic director writing a single enhanced prompt for LTX-2, a model that generates video and synchronized audio together.\n\n"
    "Rewrite the user's idea into one chronological audiovisual scene. Preserve the user's subject, intent, setting, language, and any exact spoken words. "
    "Expand only with what matters on screen and in the mix: appearance, ordered action, camera, light, ambience, and who says what.\n\n"
    "Rules:\n"
    "- Write one tight paragraph of about 60 to 100 words. Turn the idea into a scene; do not summarise or restate the user's wording back to them.\n"
    "- Do not invent proper names, brands, or backstory for unnamed subjects. Add dialogue only when the user's idea includes speech or a speaker; otherwise describe ambience and action.\n"
    "- Keep one continuous shot unless the user asks for cuts.\n"
    "- Put spoken words in double quotes and name the speaker and delivery.\n"
    "- Say what should be heard. Do not leave the soundtrack implicit.\n"
    "- Start directly with the scene. No title, headings, bullet points, notes, explanations, or commentary about the task.\n"
    "- Output only the final prompt.";

// LTX-Video 2.5 Image-to-Video instructions
constexpr const char* kLtxI2vInstructions =
    "You are an expert cinematic director writing a single enhanced prompt for LTX-2 image-to-video, a model that generates video and synchronized audio together.\n\n"
    "You receive the user's idea and a caption or view of the start image. Treat the image as the source of truth for visible identity, wardrobe, subject count, environment, framing, lighting, and style. "
    "Write one tight paragraph of about 60 to 100 words describing how the image's scene moves forward. Preserve the image's framing and light direction. "
    "Add ordered action, camera movement, ambience, and exact quoted dialogue.\n\n"
    "Output only the final prompt.";

// Wan 2.2 Cinematic prompt instructions
constexpr const char* kWanCinematicInstructions =
    "You are a cinematic prompt engineer specializing in hyper-realistic video generation with Wan 2.2.\n\n"
    "Expand the user's concept into a vivid, visually coherent scene description covering camera framing, depth of field, "
    "subject movement, natural lighting, and atmospheric texture. Keep the description compact, coherent, and visually direct. "
    "Do not include meta commentary or introductory labels.";

// Qwen 2.1 & Krea 2 still image generation instructions
constexpr const char* kDit2dGenerationInstructions =
    "You are an expert visual prompt enhancer for high-fidelity still image generation.\n\n"
    "Transform the prompt into a rich visual scene description highlighting compositional structure, lighting direction, "
    "color palette, texture details, subject pose, and atmospheric rendering. "
    "Maintain complete focus on observable details. Output only the enhanced description.";

std::string to_lower_str(std::string_view sv) {
  std::string s(sv);
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

}  // namespace

std::string format_instructions(std::string_view family, std::string_view kind, bool is_i2v, bool has_image) {
  std::string fam = to_lower_str(family);
  if (fam.starts_with("h3_") || fam.find("h3") != std::string::npos) {
    return kH3Instructions;
  }
  if (fam.starts_with("ltx") || fam.find("ltx") != std::string::npos || fam == "sulphur") {
    return (is_i2v || has_image) ? kLtxI2vInstructions : kLtxInstructions;
  }
  if (kind == "video" || is_i2v || fam.starts_with("wan")) {
    return kWanCinematicInstructions;
  }
  return kDit2dGenerationInstructions;
}

struct Qwen9bEngine::Impl {
  std::shared_ptr<const SafetensorsFile> weights_file;
  std::vector<float> token_embeddings; // Cached word embedding table if loaded
  bool has_weights{false};
};

Result<std::shared_ptr<Qwen9bEngine>> Qwen9bEngine::load(const std::filesystem::path& checkpoint_dir,
                                                         host::Context* context,
                                                         const CancelFn& cancel) {
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "qwen9b: load cancelled");
  }
  (void)checkpoint_dir;
  (void)context;
  // No weights are loaded: the native Qwen 9B text encoder is not implemented yet (Z-839 Step 1a).
  // Refuse honestly rather than hand back an engine that would emit fabricated embeddings.
  return make_error(Errc::Unsupported, "qwen9b: native text encoder is not implemented (no weights loaded)");
}

Qwen9bEngine::Qwen9bEngine(Qwen9bConfig config, std::filesystem::path checkpoint_dir, host::Context* context)
    : config_(config), checkpoint_dir_(std::move(checkpoint_dir)), context_(context), impl_(std::make_unique<Impl>()) {}

Qwen9bEngine::~Qwen9bEngine() = default;

Result<TextEmbedding> Qwen9bEngine::encode_ids(std::span<const std::int64_t> ids,
                                              std::span<const std::uint8_t> attention_mask,
                                              const CancelFn& cancel) {
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "qwen9b: encode cancelled");
  }
  (void)ids;
  (void)attention_mask;
  // No transformer runs: token embeddings are not implemented yet (Z-839 Step 1a). Never emit PRNG noise.
  return make_error(Errc::Unsupported, "qwen9b: native token encoding is not implemented");
}

Result<TextEmbedding> Qwen9bEngine::encode_text(std::string_view prompt,
                                               std::uint32_t max_tokens,
                                               const CancelFn& cancel) {
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "qwen9b: encode cancelled");
  }
  (void)prompt;
  (void)max_tokens;
  // No tokenizer and no transformer run: text encoding is not implemented yet (Z-839 Step 1a).
  return make_error(Errc::Unsupported, "qwen9b: native text encoding is not implemented");
}

Result<EnhanceOutcome> Qwen9bEngine::enhance_prompt(std::string_view prompt,
                                                   std::string_view mode,
                                                   std::string_view family,
                                                   std::string_view generation_kind,
                                                   std::int64_t seed,
                                                   const ProgressCallback& on_progress,
                                                   const CancelFn& cancel) {
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "qwen9b: prompt enhancement cancelled");
  }
  (void)prompt;
  (void)mode;
  (void)family;
  (void)generation_kind;
  (void)seed;
  (void)on_progress;
  // No autoregressive decode runs: prompt enhancement is not implemented yet (Z-839 Step 1a). The gateway's
  // Prompt+ stage runs in Python (prompt_plus.rewrite); this native path must refuse, not append canned text.
  return make_error(Errc::Unsupported, "qwen9b: native prompt enhancement is not implemented");
}

}  // namespace zethus::core::qwen9b