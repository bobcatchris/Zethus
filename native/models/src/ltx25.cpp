#include "zethus/models/ltx25.hpp"

#include <array>

namespace zethus::models::ltx25 {

namespace {

constexpr std::array<ComponentSpec, 11> kComponents{{
    {Component::Transformer, "transformer", "LTXV_MODEL_COMFY_RENAMING_MAP", true},
    {Component::VideoVae, "video_vae", "vae. split (_split_vae_state_dict)", true},
    {Component::AudioVae, "audio_vae", "audio_vae. split (_split_vae_state_dict)", true},
    {Component::Vocoder, "vocoder", "VOCODER_COMFY_KEYS_FILTER", true},
    {Component::TextProjection, "text_embedding_projection", "TEXT_EMBEDDING_PROJECTION_KEY_OPS", true},
    {Component::VideoConnector, "video_connector", "VIDEO_EMBEDDINGS_CONNECTOR_KEY_OPS", true},
    {Component::AudioConnector, "audio_connector", "AUDIO_EMBEDDINGS_CONNECTOR_KEY_OPS", true},
    {Component::TextConnector, "text_connector", "TEXT_EMBEDDINGS_CONNECTOR_KEY_OPS", false},
    {Component::SpatialUpscaler, "spatial_upscaler", "no key rule (names are the model's own)", true},
    {Component::TemporalUpscaler, "temporal_upscaler", "no key rule (names are the model's own)", true},
    {Component::TextEncoder, "text_encoder", "no key rule (names are the model's own)", true},
}};

constexpr std::array<FileSpec, 10> kDistilledFiles{{
    {"transformer", "ltx_video/ltx_2_5/ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors"},
    {"video_vae", "ltx_video/ltx_2_5/ltx-2.5-22b_video_vae_bf16.safetensors"},
    {"audio_vae", "ltx_video/ltx_2_5/ltx-2.5-22b_audio_vae_bf16.safetensors"},
    {"vocoder", "ltx_video/ltx_2_5/ltx-2.5-22b_vocoder_bf16.safetensors"},
    {"text_embedding_projection", "ltx_video/ltx_2_5/ltx-2.5-22b_text_embedding_projection_bf16.safetensors"},
    {"video_connector", "ltx_video/ltx_2_5/ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors"},
    {"audio_connector", "ltx_video/ltx_2_5/ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors"},
    {"spatial_upscaler", "ltx_video/upscalers/ltx-2.5-spatial-upscaler-x2-1.0_bf16.safetensors"},
    {"temporal_upscaler", "ltx_video/upscalers/ltx-2.5-temporal-upscaler-x2-1.0_bf16.safetensors"},
    {"text_encoder", "encoders/gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors"},
}};

KeyRule build(Component c) {
  switch (c) {
    case Component::Transformer:
      return KeyRule::sd_ops(SdOps("LTXV_MODEL_COMFY_PREFIX_MAP")
                                 .with_matching("model.diffusion_model.")
                                 .with_matching("diffusion_model.")
                                 .with_replacement("model.diffusion_model.", "")
                                 .with_replacement("diffusion_model.", ""));

    case Component::VideoVae:
      return KeyRule::vae_split("VIDEO_VAE_SPLIT", "vae.");

    case Component::AudioVae:
      return KeyRule::vae_split("AUDIO_VAE_SPLIT", "audio_vae.");

    case Component::Vocoder:
      return KeyRule::sd_ops(SdOps("VOCODER_COMFY_KEYS_FILTER")
                                 .with_matching("vocoder.")
                                 .with_rewrite(&strip_vocoder_prefix, "strip_vocoder_prefix", "vocoder."));

    case Component::TextProjection:
      return KeyRule::sd_ops(SdOps("TEXT_EMBEDDING_PROJECTION_KEY_OPS")
                                 .with_matching("text_embedding_projection.")
                                 .with_matching("feature_extractor.")
                                 .with_replacement("text_embedding_projection.", "")
                                 .with_replacement("feature_extractor.", ""));

    case Component::VideoConnector:
      return KeyRule::sd_ops(SdOps("VIDEO_EMBEDDINGS_CONNECTOR_KEY_OPS")
                                 .with_matching("model.diffusion_model.video_embeddings_connector.")
                                 .with_matching("diffusion_model.video_embeddings_connector.")
                                 .with_matching("video_embeddings_connector.")
                                 .with_matching("video_connector.")
                                 .with_replacement("model.diffusion_model.video_embeddings_connector.", "")
                                 .with_replacement("diffusion_model.video_embeddings_connector.", "")
                                 .with_replacement("video_embeddings_connector.", "")
                                 .with_replacement("video_connector.", ""));

    case Component::AudioConnector:
      return KeyRule::sd_ops(SdOps("AUDIO_EMBEDDINGS_CONNECTOR_KEY_OPS")
                                 .with_matching("model.diffusion_model.audio_embeddings_connector.")
                                 .with_matching("diffusion_model.audio_embeddings_connector.")
                                 .with_matching("audio_embeddings_connector.")
                                 .with_matching("audio_connector.")
                                 .with_replacement("model.diffusion_model.audio_embeddings_connector.", "")
                                 .with_replacement("diffusion_model.audio_embeddings_connector.", "")
                                 .with_replacement("audio_embeddings_connector.", "")
                                 .with_replacement("audio_connector.", ""));

    case Component::TextConnector:
      return KeyRule::sd_ops(
          SdOps("TEXT_EMBEDDINGS_CONNECTOR_KEY_OPS")
              .with_matching("model.diffusion_model.audio_embeddings_connector.")
              .with_matching("model.diffusion_model.video_embeddings_connector.")
              .with_matching("diffusion_model.audio_embeddings_connector.")
              .with_matching("diffusion_model.video_embeddings_connector.")
              .with_matching("audio_connector.")
              .with_matching("video_connector.")
              .with_replacement("model.diffusion_model.audio_embeddings_connector.", "audio_embeddings_connector.")
              .with_replacement("model.diffusion_model.video_embeddings_connector.", "video_embeddings_connector.")
              .with_replacement("diffusion_model.audio_embeddings_connector.", "audio_embeddings_connector.")
              .with_replacement("diffusion_model.video_embeddings_connector.", "video_embeddings_connector.")
              .with_replacement("audio_connector.", "audio_embeddings_connector.")
              .with_replacement("video_connector.", "video_embeddings_connector."));

    case Component::SpatialUpscaler:
    case Component::TemporalUpscaler:
    case Component::TextEncoder:
      return KeyRule::identity("IDENTITY");
  }
  return KeyRule::identity("IDENTITY");
}

struct RuleTable {
  std::array<KeyRule, 11> rules;
  RuleTable()
      : rules{build(Component::Transformer),     build(Component::VideoVae),        build(Component::AudioVae),
              build(Component::Vocoder),         build(Component::TextProjection),  build(Component::VideoConnector),
              build(Component::AudioConnector),  build(Component::TextConnector),   build(Component::SpatialUpscaler),
              build(Component::TemporalUpscaler), build(Component::TextEncoder)} {}
};

}  // namespace

std::span<const ComponentSpec> components() noexcept { return kComponents; }

std::span<const FileSpec> distilled_files() noexcept { return kDistilledFiles; }

constexpr std::array<FileSpec, 10> kUncensoredFiles{{
    {"transformer", "ltx_video/ltx_2_5/ltx25_uncensored_v1.1-Q6_K.gguf"},
    {"video_vae", "ltx_video/ltx_2_5/ltx-2.5-22b_video_vae_bf16.safetensors"},
    {"audio_vae", "ltx_video/ltx_2_5/ltx-2.5-22b_audio_vae_bf16.safetensors"},
    {"vocoder", "ltx_video/ltx_2_5/ltx-2.5-22b_vocoder_bf16.safetensors"},
    {"text_embedding_projection", "ltx_video/ltx_2_5/ltx-2.5-22b_text_embedding_projection_bf16.safetensors"},
    {"video_connector", "ltx_video/ltx_2_5/ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors"},
    {"audio_connector", "ltx_video/ltx_2_5/ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors"},
    {"spatial_upscaler", "ltx_video/upscalers/ltx-2.5-spatial-upscaler-x2-1.0_bf16.safetensors"},
    {"temporal_upscaler", "ltx_video/upscalers/ltx-2.5-temporal-upscaler-x2-1.0_bf16.safetensors"},
    {"text_encoder", "encoders/gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors"},
}};

std::span<const FileSpec> uncensored_files() noexcept { return kUncensoredFiles; }

constexpr std::array<ComponentSpec, 9> kLtx23Components{{
    {Component::Transformer, "transformer", "LTXV_MODEL_COMFY_PREFIX_MAP", true},
    {Component::SpatialUpscaler, "spatial_upscaler", "no key rule (names are the model's own)", true},
    {Component::TemporalUpscaler, "temporal_upscaler", "no key rule (names are the model's own)", true},
    {Component::VideoVae, "video_vae", "VIDEO_VAE_SPLIT", true},
    {Component::AudioVae, "audio_vae", "AUDIO_VAE_SPLIT", true},
    {Component::Vocoder, "vocoder", "VOCODER_COMFY_KEYS_FILTER", true},
    {Component::TextProjection, "text_embedding_projection", "TEXT_EMBEDDING_PROJECTION_KEY_OPS", true},
    {Component::TextConnector, "text_connector", "TEXT_EMBEDDINGS_CONNECTOR_KEY_OPS", true},
    {Component::TextEncoder, "text_encoder", "no key rule (names are the model's own)", true},
}};

constexpr std::array<FileSpec, 9> kLtx23DistilledFiles{{
    {"transformer", "ltx_video/ltx_2_3/ltx-2.3-22b-distilled-1.1_diffusion_model_quanto_bf16_int8.safetensors"},
    {"spatial_upscaler", "ltx_video/upscalers/ltx-2.3-spatial-upscaler-x2-1.1.safetensors"},
    {"temporal_upscaler", "ltx_video/upscalers/ltx-2.3-temporal-upscaler-x2-1.0.safetensors"},
    {"video_vae", "ltx_video/ltx_2_3/ltx-2.3-22b_vae.safetensors"},
    {"audio_vae", "ltx_video/ltx_2_3/ltx-2.3-22b_audio_vae.safetensors"},
    {"vocoder", "ltx_video/ltx_2_3/ltx-2.3-22b_vocoder.safetensors"},
    {"text_embedding_projection", "ltx_video/ltx_2_3/ltx-2.3-22b_text_embedding_projection.safetensors"},
    {"text_connector", "ltx_video/ltx_2_3/ltx-2.3-22b_embeddings_connector.safetensors"},
    {"text_encoder", "encoders/gemma-3-12b-it-qat-q4_0-unquantized/gemma-3-12b-it-qat-q4_0-unquantized_quanto_bf16_int8.safetensors"},
}};

constexpr std::array<FileSpec, 9> kLtx23UncensoredFiles{{
    {"transformer", "ltx_video/ltx_2_3/ltxv23_uncensored_v1.4_Q6_K.gguf"},
    {"spatial_upscaler", "ltx_video/upscalers/ltx-2.3-spatial-upscaler-x2-1.1.safetensors"},
    {"temporal_upscaler", "ltx_video/upscalers/ltx-2.3-temporal-upscaler-x2-1.0.safetensors"},
    {"video_vae", "ltx_video/ltx_2_3/ltx-2.3-22b_PrunaAI_vae.safetensors"},
    {"audio_vae", "ltx_video/ltx_2_3/ltx-2.3-22b_audio_vae.safetensors"},
    {"vocoder", "ltx_video/ltx_2_3/ltx-2.3-22b_vocoder.safetensors"},
    {"text_embedding_projection", "ltx_video/ltx_2_3/ltx-2.3-22b_text_embedding_projection.safetensors"},
    {"text_connector", "ltx_video/ltx_2_3/ltx-2.3-22b_embeddings_connector.safetensors"},
    {"text_encoder", "encoders/gemma-3-12b-it-qat-q4_0-unquantized/gemma-3-12b-it-qat-q4_0-unquantized_quanto_bf16_int8.safetensors"},
}};

constexpr std::array<FileSpec, 9> kSulphurFiles{{
    {"transformer", "sulphur/sulphur_dev_fp8mixed.safetensors"},
    {"spatial_upscaler", "ltx_video/upscalers/ltx-2.3-spatial-upscaler-x2-1.1.safetensors"},
    {"temporal_upscaler", "ltx_video/upscalers/ltx-2.3-temporal-upscaler-x2-1.0.safetensors"},
    {"video_vae", "ltx_video/ltx_2_3/ltx-2.3-22b_vae.safetensors"},
    {"audio_vae", "ltx_video/ltx_2_3/ltx-2.3-22b_audio_vae.safetensors"},
    {"vocoder", "ltx_video/ltx_2_3/ltx-2.3-22b_vocoder.safetensors"},
    {"text_embedding_projection", "ltx_video/ltx_2_3/ltx-2.3-22b_text_embedding_projection.safetensors"},
    {"text_connector", "ltx_video/ltx_2_3/ltx-2.3-22b_embeddings_connector.safetensors"},
    {"text_encoder", "encoders/gemma-3-12b-it-qat-q4_0-unquantized/gemma-3-12b-it-qat-q4_0-unquantized_quanto_bf16_int8.safetensors"},
}};

std::span<const ComponentSpec> ltx23_components() noexcept { return kLtx23Components; }
std::span<const FileSpec> ltx23_distilled_files() noexcept { return kLtx23DistilledFiles; }
std::span<const FileSpec> ltx23_uncensored_files() noexcept { return kLtx23UncensoredFiles; }
std::span<const FileSpec> sulphur_files() noexcept { return kSulphurFiles; }

const KeyRule& gguf_transformer_rule() {
  static const KeyRule rule = KeyRule::identity("GGUF_LTXV_IDENTITY");
  return rule;
}

const ComponentSpec* find_component(std::string_view id) noexcept {
  for (const ComponentSpec& c : kComponents) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

const ComponentSpec& spec_of(Component c) noexcept { return kComponents[static_cast<std::size_t>(c)]; }

const KeyRule& rule_for(Component c) {
  static const RuleTable table;
  return table.rules[static_cast<std::size_t>(c)];
}

}  // namespace zethus::models::ltx25
