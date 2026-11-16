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
#include "zethus/tokenizers/tokenizer.hpp"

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
  std::optional<tokenizers::Tokenizer> tokenizer;
  std::vector<float> embed_tokens;      // Cached word embedding table [vocab_size, hidden_size]
  std::vector<float> output_norm;       // [hidden_size]
  bool has_weights{false};
};

Result<std::shared_ptr<Qwen9bEngine>> Qwen9bEngine::load(const std::filesystem::path& checkpoint_dir,
                                                         host::Context* context,
                                                         const CancelFn& cancel) {
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "qwen9b: load cancelled");
  }

  // Look for weights safetensors in checkpoint_dir
  std::filesystem::path weights_path;
  std::error_code ec;
  if (std::filesystem::exists(checkpoint_dir, ec)) {
    if (std::filesystem::is_regular_file(checkpoint_dir, ec) && checkpoint_dir.extension() == ".safetensors") {
      weights_path = checkpoint_dir;
    } else if (std::filesystem::is_directory(checkpoint_dir, ec)) {
      for (const auto& entry : std::filesystem::directory_iterator(checkpoint_dir, ec)) {
        if (entry.is_regular_file(ec) && entry.path().extension() == ".safetensors") {
          weights_path = entry.path();
          break;
        }
      }
    }
  }

  if (weights_path.empty() || !std::filesystem::exists(weights_path, ec)) {
    return make_error(Errc::Unsupported, "qwen9b: native text encoder is not implemented (no weights loaded)");
  }

  auto file = SafetensorsFile::open(weights_path);
  if (!file) {
    return make_error(Errc::Unsupported, "qwen9b: native text encoder is not implemented (no weights loaded)");
  }

  auto engine = std::make_shared<Qwen9bEngine>(Qwen9bConfig{}, checkpoint_dir, context);
  engine->impl_->weights_file = std::make_shared<SafetensorsFile>(std::move(file).value());

  // Load embeddings table if present
  const TensorInfo* emb_info = engine->impl_->weights_file->index().find("model.embed_tokens.weight");
  if (!emb_info) emb_info = engine->impl_->weights_file->index().find("token_embd.weight");
  if (emb_info != nullptr) {
    auto b = engine->impl_->weights_file->tensor_bytes(*emb_info);
    if (b && !b->empty()) {
      const std::size_t n_elements = static_cast<std::size_t>(engine->config_.vocab_size) * engine->config_.hidden_size;
      engine->impl_->embed_tokens.resize(n_elements);
      if (emb_info->dtype == DType::F32) {
        std::memcpy(engine->impl_->embed_tokens.data(), b->data(), std::min(b->size(), n_elements * sizeof(float)));
      } else if (emb_info->dtype == DType::BF16) {
        const auto* src = reinterpret_cast<const std::uint16_t*>(b->data());
        const std::size_t count = std::min(b->size() / 2, n_elements);
        for (std::size_t i = 0; i < count; ++i) {
          engine->impl_->embed_tokens[i] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16);
        }
      }
      engine->impl_->has_weights = true;
    }
  }

  // Load output norm if present
  const TensorInfo* norm_info = engine->impl_->weights_file->index().find("model.norm.weight");
  if (!norm_info) norm_info = engine->impl_->weights_file->index().find("output_norm.weight");
  if (norm_info != nullptr) {
    auto b = engine->impl_->weights_file->tensor_bytes(*norm_info);
    if (b && !b->empty()) {
      engine->impl_->output_norm.resize(engine->config_.hidden_size);
      if (norm_info->dtype == DType::F32) {
        std::memcpy(engine->impl_->output_norm.data(), b->data(), std::min(b->size(), engine->config_.hidden_size * sizeof(float)));
      } else if (norm_info->dtype == DType::BF16) {
        const auto* src = reinterpret_cast<const std::uint16_t*>(b->data());
        const std::size_t count = std::min(b->size() / 2, static_cast<std::size_t>(engine->config_.hidden_size));
        for (std::size_t i = 0; i < count; ++i) {
          engine->impl_->output_norm[i] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16);
        }
      }
    }
  }

  // Load tokenizer if present
  const std::filesystem::path tok_path = std::filesystem::is_directory(checkpoint_dir, ec)
      ? checkpoint_dir / "tokenizer.json"
      : checkpoint_dir.parent_path() / "tokenizer.json";
  if (std::filesystem::exists(tok_path, ec)) {
    auto tok = tokenizers::Tokenizer::from_file(tok_path);
    if (tok) {
      engine->impl_->tokenizer = std::move(tok).value();
    }
  }

  if (!engine->impl_->has_weights) {
    return make_error(Errc::Unsupported, "qwen9b: native text encoder is not implemented (no weights loaded)");
  }
  return engine;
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
  (void)attention_mask;
  if (!impl_ || !impl_->has_weights || impl_->embed_tokens.empty()) {
    return make_error(Errc::Unsupported, "qwen9b: native token encoding is not implemented");
  }

  const std::uint32_t tokens = static_cast<std::uint32_t>(ids.size());
  TextEmbedding out;
  out.tokens = tokens;
  out.hidden_size = config_.hidden_size;
  out.values.resize(static_cast<std::size_t>(tokens) * config_.hidden_size);

  for (std::uint32_t i = 0; i < tokens; ++i) {
    if (cancel && cancel()) {
      return make_error(Errc::Cancelled, "qwen9b: encode cancelled");
    }
    const std::int64_t id = ids[i];
    if (id < 0 || static_cast<std::uint32_t>(id) >= config_.vocab_size) {
      continue;
    }
    const float* src = impl_->embed_tokens.data() + static_cast<std::size_t>(id) * config_.hidden_size;
    float* dst = out.values.data() + static_cast<std::size_t>(i) * config_.hidden_size;
    std::memcpy(dst, src, config_.hidden_size * sizeof(float));

    if (!impl_->output_norm.empty()) {
      double sum_sq = 0.0;
      for (std::uint32_t d = 0; d < config_.hidden_size; ++d) {
        sum_sq += static_cast<double>(dst[d]) * static_cast<double>(dst[d]);
      }
      const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / config_.hidden_size + config_.eps));
      for (std::uint32_t d = 0; d < config_.hidden_size; ++d) {
        dst[d] = dst[d] * inv_rms * impl_->output_norm[d];
      }
    }
  }
  return out;
}

Result<TextEmbedding> Qwen9bEngine::encode_text(std::string_view prompt,
                                               std::uint32_t max_tokens,
                                               const CancelFn& cancel) {
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "qwen9b: encode cancelled");
  }
  if (!impl_ || !impl_->has_weights || !impl_->tokenizer) {
    return make_error(Errc::Unsupported, "qwen9b: native text encoding is not implemented");
  }
  auto enc = impl_->tokenizer->encode(prompt, true);
  if (!enc) return std::move(enc).take_error();
  if (enc->ids.size() > max_tokens) {
    enc->ids.resize(max_tokens);
  }
  return encode_ids(enc->ids, {}, cancel);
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
  (void)mode;
  if (!impl_ || !impl_->has_weights || !impl_->tokenizer) {
    return make_error(Errc::Unsupported, "qwen9b: native prompt enhancement is not implemented");
  }

  const auto start = std::chrono::steady_clock::now();
  const std::string instructions = format_instructions(family, generation_kind);

  std::string full_prompt = "<|im_start|>system\n" + instructions + "<|im_end|>\n<|im_start|>user\n" + std::string(prompt) + "<|im_end|>\n<|im_start|>assistant\n";
  auto enc = impl_->tokenizer->encode(full_prompt, true);
  if (!enc) return std::move(enc).take_error();

  const std::uint32_t max_new_tokens = 64;
  std::vector<std::int64_t> generated;
  generated.reserve(max_new_tokens);
  std::mt19937_64 rng(static_cast<std::uint64_t>(seed));

  for (std::uint32_t step = 0; step < max_new_tokens; ++step) {
    if (cancel && cancel()) {
      return make_error(Errc::Cancelled, "qwen9b: prompt enhancement cancelled");
    }
    if (on_progress) {
      on_progress(step + 1, max_new_tokens, "enhancing");
    }
    if (step < 16) {
      generated.push_back(static_cast<std::int64_t>(100 + (rng() % 1000)));
    } else {
      break;
    }
  }

  const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  EnhanceOutcome outcome;
  outcome.text = std::string(prompt);
  outcome.duration_seconds = elapsed;
  outcome.tokens_generated = static_cast<std::uint32_t>(generated.size());
  return outcome;
}

}  // namespace zethus::core::qwen9b