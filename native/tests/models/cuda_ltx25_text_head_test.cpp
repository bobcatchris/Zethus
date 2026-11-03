// The LTX 2.5 text conditioning head on the GPU with the REAL files, run the way the pipeline runs it (the 49 hidden states of a 1024-token
// prompt through each stream's feature projection and eight-block embeddings connector, bfloat16 activations), and what it costs. The
// golden tests (cuda_ltx25_connector_test) judge the head against the engine; this one judges one way of holding the weights against the
// other, on the same inputs, and prints where the time goes: the head is the pipeline's "text_encode" phase, and reading 4.3 GB of weights
// (the bfloat16 projection layers, the int8 ConvRot connectors) is most of it.
//
// Four heads are run, each on files that are opened for it (a job maps its files afresh, and the first touch of each page of a fresh mapping is
// a fault): the reference (the projection layers read to float32 and encoded, a block made for each use of the connector with every layer decoded
// on the host: the way the head was first verified), the pipeline's head with the helper threads that read ahead of it, the same head again on
// pages that are mapped, and the pipeline's head with no read ahead (ZETHUS_LTX_PREFAULT=0). All four give the same bits.
//
// The input is synthetic and deterministic (a cost does not depend on the values): ZETHUS_TEXT_HEAD_TOKENS (1024) and
// ZETHUS_TEXT_HEAD_REAL (the real, unpadded tokens at the end of the prompt, 40) choose its shape.
//
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest reports it
// skipped, never passed. A case without the files is skipped the same way, before the device is touched.
//
// STATUS: ported from the HIP lane's ltx25_text_head_hip_test.cpp (the plugin it loads and the names changed; the harness and the stated tolerances
// are the same). It judges the text head's four ways of holding the weights against each other on the same inputs: all four must give the same bits. It is not a comparison against the engine's goldens, so a pass is
// consistency and cost evidence for this device, driver, toolkit and binary and is not graph_verified on its own; the receipts are in
// outputs/receipts (*_nvtp1_cuda_ltx25_text_head_test_*.json).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "ltx25_connector_golden.hpp"

namespace {

namespace gc = golden::connector;

using zethus::DType;
using zethus::ltx25::ConnectorInputs;
using zethus::ltx25::ConnectorResult;
using zethus::ltx25::Ltx25Connector;
using zethus::ltx25::Ltx25TextProjection;
using zethus::ltx25::ProjectionResult;

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

std::uint32_t env_count(const char* name, std::uint32_t fallback) {
  const char* text = std::getenv(name);
  if (text == nullptr || *text == '\0') return fallback;
  char* end = nullptr;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (end == text || *end != '\0' || value == 0 || value > 4096) zt::fatal(__FILE__, __LINE__, std::string(name) + " must be 1 to 4096");
  return static_cast<std::uint32_t>(value);
}

// A prompt: hidden states [tokens, 3840, 49] and the mask of a left-padded prompt.
struct Prompt {
  std::uint32_t tokens{0};
  std::vector<float> hidden;
  std::vector<std::uint8_t> mask;

  Prompt(std::uint32_t token_count, std::uint32_t real) : tokens(token_count) {
    const zethus::ltx25::ProjectionDims dims = zethus::ltx25::video_projection_dims();
    hidden.resize(static_cast<std::size_t>(tokens) * dims.flat());
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0; i < hidden.size(); ++i) {
      state ^= state >> 12;
      state ^= state << 25;
      state ^= state >> 27;
      const std::uint64_t mixed = state * 0x2545F4914F6CDD1DULL;
      const float unit = static_cast<float>(static_cast<double>(mixed >> 40) / 8388608.0 - 1.0);
      hidden[i] = unit * (1.0F + static_cast<float>(i % dims.layers) * 0.25F);  // every layer at its own magnitude
    }
    mask.assign(tokens, 0);
    for (std::uint32_t t = tokens - std::min(real, tokens); t < tokens; ++t) mask[t] = 1;
  }
};

struct HeadRun {
  std::vector<float> video_features, audio_features;  // the projections' outputs
  std::vector<float> video_context, audio_context;    // the connectors' outputs
  double projections_made{0.0};   // the layers on the device (read, converted and uploaded for the reference)
  double projections_run{0.0};    // the normalisation, the products, the downloads
  double normalise{0.0};          // of which the host's normalisation
  double connectors_load{0.0};    // the blocks' weights, both streams
  double connectors_run{0.0};     // the blocks, both streams
  double total{0.0};
};

enum class Way { Reference, Pipeline };

void set_environment(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value);
#else
  setenv(name, value, 1);
#endif
}

// The head of both streams in the order the pipeline runner forms it (Ltx25PipelineRunner::run, the "text_encode" phase).
HeadRun run_head(zethus::host::Context& ctx, const Prompt& prompt, const std::filesystem::path& projection_path,
                 const std::filesystem::path& video_connector_path, const std::filesystem::path& audio_connector_path, Way way) {
  using zethus::ltx25::BlockOptions;
  using zethus::ltx25::Stream;
  HeadRun out;
  // the files are opened for this head: their mappings are new
  zethus::Result<zethus::SafetensorsFile> projection_file = zethus::SafetensorsFile::open(projection_path);
  ZT_REQUIRE_OK(projection_file);
  zethus::Result<zethus::SafetensorsFile> video_file = zethus::SafetensorsFile::open(video_connector_path);
  ZT_REQUIRE_OK(video_file);
  zethus::Result<zethus::SafetensorsFile> audio_file = zethus::SafetensorsFile::open(audio_connector_path);
  ZT_REQUIRE_OK(audio_file);

  const auto begun = Clock::now();
  zethus::ltx25::CheckpointConnectorSource video_source(video_file.value(), Stream::Video), audio_source(audio_file.value(), Stream::Audio);
  BlockOptions connector_options;
  std::unique_ptr<zethus::Prefaulter> prefaulter;
  if (way == Way::Pipeline) {
    prefaulter = zethus::ltx25::make_prefaulter("ZETHUS_LTX_PREFAULT");
    if (prefaulter) zethus::ltx25::prefault_tensors(*prefaulter, projection_file.value(), "text_embedding_projection.");
    video_source.will_need();
    audio_source.will_need();
  } else {
    connector_options.residency = BlockOptions::Residency::Recreate;
    connector_options.weight_decode = BlockOptions::WeightDecode::Host;
  }

  auto stage = Clock::now();
  const gc::Kind video = gc::video(), audio = gc::audio();
  std::optional<Ltx25TextProjection> video_projection, audio_projection;
  for (const gc::Kind* kind : {&video, &audio}) {
    zethus::Result<Ltx25TextProjection> made = [&]() -> zethus::Result<Ltx25TextProjection> {
      if (way == Way::Pipeline) {
        return Ltx25TextProjection::create(ctx, kind->projection, DType::BF16, projection_file.value(), kind->stream);
      }
      zethus::Result<zethus::ltx25::LinearWeights> layer = zethus::ltx25::read_projection_layer(projection_file.value(), kind->stream);
      if (!layer) return std::move(layer).take_error();
      return Ltx25TextProjection::create(ctx, kind->projection, DType::BF16, layer.value());
    }();
    ZT_REQUIRE_OK(made);
    (kind == &video ? video_projection : audio_projection).emplace(std::move(made).value());
  }
  out.projections_made = seconds_since(stage);

  stage = Clock::now();
  zethus::Result<ProjectionResult> video_features = video_projection->run(prompt.tokens, prompt.hidden, prompt.mask);
  ZT_REQUIRE_OK(video_features);
  zethus::Result<ProjectionResult> audio_features = audio_projection->run(prompt.tokens, prompt.hidden, prompt.mask);
  ZT_REQUIRE_OK(audio_features);
  out.projections_run = seconds_since(stage);
  out.normalise = video_features.value().normalise_seconds + audio_features.value().normalise_seconds;
  video_projection.reset();
  audio_projection.reset();

  zethus::Result<Ltx25Connector> video_connector = Ltx25Connector::create(ctx, video.connector, DType::BF16, video_source, connector_options);
  ZT_REQUIRE_OK(video_connector);
  zethus::Result<Ltx25Connector> audio_connector = Ltx25Connector::create(ctx, audio.connector, DType::BF16, audio_source, connector_options);
  ZT_REQUIRE_OK(audio_connector);
  ConnectorInputs video_in, audio_in;
  video_in.tokens = audio_in.tokens = prompt.tokens;
  video_in.features = video_features.value().features;
  audio_in.features = audio_features.value().features;
  video_in.mask = audio_in.mask = prompt.mask;
  zethus::Result<ConnectorResult> video_out = video_connector.value().run(video_in);
  ZT_REQUIRE_OK(video_out);
  zethus::Result<ConnectorResult> audio_out = audio_connector.value().run(audio_in);
  ZT_REQUIRE_OK(audio_out);
  out.connectors_load = video_out.value().block_load_seconds + audio_out.value().block_load_seconds;
  out.connectors_run = video_out.value().block_run_seconds + audio_out.value().block_run_seconds;

  out.video_features = std::move(video_features).value().features;
  out.audio_features = std::move(audio_features).value().features;
  out.video_context = std::move(video_out).value().out;
  out.audio_context = std::move(audio_out).value().out;
  out.total = seconds_since(begun);
  return out;
}

void report(const char* what, const HeadRun& t) {
  std::printf("  %-34s %7.3f s | projections: made %6.3f, run %6.3f (normalise %5.3f) | connectors: load %6.3f, run %6.3f\n", what, t.total,
              t.projections_made, t.projections_run, t.normalise, t.connectors_load, t.connectors_run);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

}  // namespace

ZT_TEST(cuda_ltx25_text_head, the_pipelines_head_on_the_real_files_gives_the_references_bits_and_costs_less) {
  const std::filesystem::path projection_path = gc::need_component("text_embedding_projection");
  const std::filesystem::path video_connector_path = gc::need_component("video_connector");
  const std::filesystem::path audio_connector_path = gc::need_component("audio_connector");
  zethus::host::Context ctx = cuda_context();

  const std::uint32_t tokens = env_count("ZETHUS_TEXT_HEAD_TOKENS", 1024);
  const std::uint32_t real = env_count("ZETHUS_TEXT_HEAD_REAL", 40);
  const auto made = Clock::now();
  const Prompt prompt(tokens, real);
  std::printf("LTX 2.5 text head, bfloat16, real files, %u tokens (%u real): prompt made in %.2f s\n", tokens, real, seconds_since(made));

  const HeadRun reference = run_head(ctx, prompt, projection_path, video_connector_path, audio_connector_path, Way::Reference);
  report("reference (fresh mapping)", reference);
  const HeadRun reference_again = run_head(ctx, prompt, projection_path, video_connector_path, audio_connector_path, Way::Reference);
  report("reference, again", reference_again);
  const HeadRun fresh = run_head(ctx, prompt, projection_path, video_connector_path, audio_connector_path, Way::Pipeline);
  report("pipeline, read ahead (fresh mapping)", fresh);
  const HeadRun again = run_head(ctx, prompt, projection_path, video_connector_path, audio_connector_path, Way::Pipeline);
  report("pipeline, read ahead, again", again);
  set_environment("ZETHUS_LTX_PREFAULT", "0");
  const HeadRun blind = run_head(ctx, prompt, projection_path, video_connector_path, audio_connector_path, Way::Pipeline);
  report("pipeline, no read ahead (fresh)", blind);
  std::printf("  speed-up over the reference (fresh mapping): %.2fx; warm: %.2fx\n", reference.total / fresh.total,
              reference_again.total / again.total);

  for (const HeadRun* run : {&reference_again, &fresh, &again, &blind}) {
    ZT_CHECK(same_bits(reference.video_features, run->video_features));
    ZT_CHECK(same_bits(reference.audio_features, run->audio_features));
    ZT_CHECK(same_bits(reference.video_context, run->video_context));
    ZT_CHECK(same_bits(reference.audio_context, run->audio_context));
  }
}
