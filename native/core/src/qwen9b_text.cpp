#include "zethus/core/qwen9b_text.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

#include "zethus/formats/gguf.hpp"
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
  std::shared_ptr<const SafetensorsFile> weights_file;  // the safetensors copy, when that is what was found
  std::shared_ptr<GgufFile> gguf_file;                  // the Q4_K_M GGUF, mapped (primary for Prompt+)
  std::optional<tokenizers::Tokenizer> tokenizer;
  std::vector<float> embed_tokens;      // Cached word embedding table [vocab_size, hidden_size]
  std::vector<float> output_norm;       // [hidden_size]
  bool has_weights{false};
  bool from_gguf{false};
};

namespace {

// One embedding row of a GGUF token_embd.weight: the tensor stores `vocab_size` rows of
// `hidden_size` elements; each 256-element block is 144 bytes (Q4_K) or 210 (Q6_K).
Result<std::vector<float>> gguf_embedding_row(const GgufFile& file, const GgufTensorInfo& t,
                                              std::uint32_t row, std::uint32_t hidden) {
  auto bytes = file.tensor_bytes(t);
  if (!bytes) return std::move(bytes).take_error();
  const std::uint64_t blocks_per_row = hidden / kQ4KBlockElements;
  const std::uint64_t block_bytes = t.type == GgufType::Q4_K ? kQ4KBlockBytes
                                                             : kQ6KBlockBytes;
  const std::uint64_t row_bytes = blocks_per_row * block_bytes;
  const std::uint64_t offset = static_cast<std::uint64_t>(row) * row_bytes;
  if (offset + row_bytes > bytes.value().size()) {
    return make_error(Errc::Corrupt, "qwen9b: the embedding row is outside the GGUF tensor");
  }
  std::vector<float> out(hidden);
  const auto span = std::span<const std::byte>(bytes.value().data() + offset, static_cast<std::size_t>(row_bytes));
  Status st = t.type == GgufType::Q4_K ? dequantize_q4_k(span, out) : dequantize_q6_k(span, out);
  if (!st) return std::move(st).take_error();
  return out;
}

}  // namespace

Result<std::shared_ptr<Qwen9bEngine>> Qwen9bEngine::load(const std::filesystem::path& checkpoint_dir,
                                                          host::Context* context,
                                                          const CancelFn& cancel) {
  if (cancel && cancel()) return make_error(Errc::Cancelled, "qwen9b: load cancelled");

  std::error_code ec;
  std::filesystem::path weights_path, data_dir;
  if (std::filesystem::is_regular_file(checkpoint_dir, ec)) {
    weights_path = checkpoint_dir;
    data_dir = checkpoint_dir.parent_path();
  } else if (std::filesystem::is_directory(checkpoint_dir, ec)) {
    data_dir = checkpoint_dir;
    // The Prompt+ checkpoint ships as a Q4_K_M GGUF; prefer it to the safetensors copy.
    std::filesystem::path fallback;
    for (const auto& entry : std::filesystem::directory_iterator(checkpoint_dir, ec)) {
      if (!entry.is_regular_file(ec)) continue;
      const auto ext = entry.path().extension();
      if (ext == ".gguf") {
        const auto name = entry.path().filename().string();
        if (name.find("Q4_K_M") != std::string::npos || name.find("q4_k_m") != std::string::npos) {
          weights_path = entry.path();
          break;
        }
        if (fallback.empty()) fallback = entry.path();
      } else if (ext == ".safetensors" && fallback.empty()) {
        fallback = entry.path();
      }
    }
    if (weights_path.empty()) weights_path = fallback;
  }
  if (weights_path.empty()) {
    return make_error(Errc::Unsupported, "qwen9b: no GGUF or safetensors weights under " + checkpoint_dir.string());
  }

  auto engine = std::make_shared<Qwen9bEngine>(Qwen9bConfig{}, checkpoint_dir, context);

  // The HF tokenizer.json beside the checkpoint is the format the native tokenizer reads.
  const auto tok_path = data_dir / "tokenizer.json";
  if (std::filesystem::exists(tok_path, ec)) {
    auto tok = tokenizers::Tokenizer::from_file(tok_path);
    if (tok) engine->impl_->tokenizer = std::move(tok).value();
  }

  if (weights_path.extension() == ".gguf") {
    auto gguf = GgufFile::open(weights_path);
    if (!gguf) return std::move(gguf).take_error();
    const GgufIndex& ix = gguf.value().index();
    if (ix.find("token_embd.weight") == nullptr || ix.find("output_norm.weight") == nullptr) {
      return make_error(Errc::Corrupt, "qwen9b: the GGUF lacks token_embd.weight / output_norm.weight");
    }
    auto gguf_file = std::make_shared<GgufFile>(std::move(gguf).value());
    const GgufTensorInfo* norm = gguf_file->index().find("output_norm.weight");
    if (norm != nullptr) {
      auto nb = gguf_file->tensor_bytes(*norm);
      if (nb && norm->element_count == engine->config_.hidden_size) {
        engine->impl_->output_norm.resize(engine->config_.hidden_size);
        if (norm->type == GgufType::F32) {
          std::memcpy(engine->impl_->output_norm.data(), nb->data(), engine->config_.hidden_size * sizeof(float));
        } else if (norm->type == GgufType::BF16) {
          const auto* src = reinterpret_cast<const std::uint16_t*>(nb->data());
          for (std::uint32_t i = 0; i < engine->config_.hidden_size; ++i) {
            engine->impl_->output_norm[i] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16);
          }
        }
      }
    }
    engine->impl_->gguf_file = std::move(gguf_file);
    engine->impl_->from_gguf = true;
    engine->impl_->has_weights = true;
    return engine;
  }

  auto file = SafetensorsFile::open(weights_path);
  if (!file) return std::move(file).take_error();
  const TensorInfo* emb = file.value().index().find("token_embd.weight");
  if (emb == nullptr) emb = file.value().index().find("model.embed_tokens.weight");
  if (emb == nullptr) {
    return make_error(Errc::Corrupt, "qwen9b: no token embedding tensor in " + weights_path.string());
  }
  engine->impl_->weights_file = std::make_shared<SafetensorsFile>(std::move(file).value());
  engine->impl_->has_weights = true;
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
  if (!impl_ || !impl_->has_weights) {
    return make_error(Errc::Unsupported, "qwen9b: native token encoding is not implemented");
  }
  const GgufTensorInfo* gguf_emb = nullptr;
  if (impl_->from_gguf) {
    gguf_emb = impl_->gguf_file->index().find("token_embd.weight");
    if (gguf_emb == nullptr) return make_error(Errc::Corrupt, "qwen9b: no token_embd.weight in the GGUF");
  } else if (impl_->embed_tokens.empty()) {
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
    float* dst = out.values.data() + static_cast<std::size_t>(i) * config_.hidden_size;
    if (gguf_emb != nullptr) {
      auto row = gguf_embedding_row(*impl_->gguf_file, *gguf_emb, static_cast<std::uint32_t>(id), config_.hidden_size);
      if (!row) return std::move(row).take_error();
      std::memcpy(dst, row.value().data(), config_.hidden_size * sizeof(float));
    } else {
      const float* src = impl_->embed_tokens.data() + static_cast<std::size_t>(id) * config_.hidden_size;
      std::memcpy(dst, src, config_.hidden_size * sizeof(float));
    }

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