// The joint forward of LTX 2.5 on the GPU with the REAL checkpoint and the library's official adapters (Z-179 item 4, the device arm), run the way
// the pipeline runs it: all 48 blocks of both streams and the cross attention between them, the two output heads, bfloat16 activations, each
// layer's low-rank branch y = W x + factor * B (A x) riding beside it. The per-layer arithmetic is ltx25_adapter_real_test's (the block against
// the reference branch); what is judged here is what only a whole forward on a device can show: that the factors of the block that is running, and
// of no other, are on the card in whichever way the model holds its blocks, whatever the copy stream is doing at the time.
//
//   reference    BlockOptions::Residency::Recreate (ZETHUS_LTX_STREAM=recreate): every block is made when it is needed with its adapters' factors
//                uploaded beside its layers, the base weights decoded on the host, the block freed after its run.
//   resident     one block kept by the model, each later block's weights and factors written into its buffers (ZETHUS_LTX_PIPELINE=off).
//   streamed     the default: the next block's weights and factors go up on the copy stream into a standby set while this block computes, and the
//                two sets are swapped at the activation.
//   host-fed     streamed again with every layer decoded on the host (ZETHUS_WEIGHT_DECODE=host).
//
// The weights, and the factors, a block runs with are the same bytes whichever way they got to the device, so the velocities must be the same bits.
// Held besides: an adapter at strength 0 gives the velocities of the model with no adapter at all; the adapters do change the velocities (a branch
// that was never applied would leave them as they were) and leave them finite; the model with no adapter, in the same process, is untouched by the
// adapters having been loaded. At most one model is alive at a time, so the peak the lease runner samples is one model's.
//
// The inputs are synthetic and deterministic (a fixed generator): the comparison is of one path against another on the same inputs.
// ZETHUS_LTX_STREAM_CASES="<video tokens>:<audio tokens>:<context tokens>" picks the size (the default is stage one of the 640x384, 17-frame proof).
//
// This binary creates a HIP context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest reports it skipped,
// never passed. Run it through native/tools/run_gpu_gemm_check.ps1 -Test ltx25_adapter_stream_hip_test (-Filter picks one case, which is one
// process and so one peak of device memory). A case without the checkpoint or an adapter file is skipped the same way, before the device is touched.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "adapter_store.hpp"
#include "ltx25_golden.hpp"
#include "zethus/core/ipc/adapters.hpp"
#include "zethus/core/ltx25_adapters.hpp"
#include "zethus/core/ltx25_joint.hpp"
#include "zethus/runtime/paths.hpp"

namespace {

using zethus::ltx25::AdaptedJointSource;
using zethus::ltx25::BlockOptions;
using zethus::ltx25::CheckpointJointSource;
using zethus::ltx25::JointDims;
using zethus::ltx25::JointInputs;
using zethus::ltx25::JointResult;
using zethus::ltx25::Ltx25JointModel;
using zethus::ltx25::WeightDecodeCounts;

constexpr const char* kFamily = "ltx25_distilled";

zethus::host::Context hip_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// An environment variable for the length of a scope (an empty value removes it).
class EnvVariable {
 public:
  EnvVariable(const char* name, const std::string& value) : name_(name) { set(value); }
  ~EnvVariable() { set(""); }
  EnvVariable(const EnvVariable&) = delete;
  EnvVariable& operator=(const EnvVariable&) = delete;

 private:
  void set(const std::string& value) {
#if defined(_WIN32)
    (void)_putenv_s(name_, value.c_str());
#else
    if (value.empty()) {
      (void)unsetenv(name_);
    } else {
      (void)setenv(name_, value.c_str(), 1);
    }
#endif
  }
  const char* name_;
};

// xorshift64*: values in [-1, 1), the same on every platform.
class Generator {
 public:
  explicit Generator(std::uint64_t seed) : state_(seed) {}
  float next() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    const std::uint64_t mixed = state_ * 0x2545F4914F6CDD1DULL;
    return static_cast<float>(static_cast<double>(mixed >> 40) / 8388608.0 - 1.0);
  }
  std::vector<float> values(std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& v : out) v = next() * scale;
    return out;
  }

 private:
  std::uint64_t state_;
};

struct Case {
  std::uint32_t video_tokens{180};
  std::uint32_t audio_tokens{25};
  std::uint32_t context_tokens{1024};
};

Case the_case() {
  const char* text = std::getenv("ZETHUS_LTX_STREAM_CASES");
  if (text == nullptr || *text == '\0') return Case{};
  Case c;
  unsigned v = 0, a = 0, s = 0;
  if (std::sscanf(text, "%u:%u:%u", &v, &a, &s) != 3 || v == 0 || a == 0 || s == 0) {
    zt::fatal(__FILE__, __LINE__, "ZETHUS_LTX_STREAM_CASES is <video tokens>:<audio tokens>:<context tokens>");
  }
  c.video_tokens = v;
  c.audio_tokens = a;
  c.context_tokens = s;
  return c;
}

// What a forward is given: both streams' latents, positions and text context at the sizes of the case.
struct Inputs {
  std::vector<float> video_latent, video_positions, video_context;
  std::vector<float> audio_latent, audio_positions, audio_context;

  explicit Inputs(const Case& c) {
    Generator gen(0x5DEECE66DULL + c.video_tokens * 131ULL + c.audio_tokens * 17ULL + c.context_tokens);
    video_latent = gen.values(static_cast<std::size_t>(c.video_tokens) * 128, 1.0F);
    audio_latent = gen.values(static_cast<std::size_t>(c.audio_tokens) * 128, 1.0F);
    video_context = gen.values(static_cast<std::size_t>(c.context_tokens) * 4096, 0.5F);
    audio_context = gen.values(static_cast<std::size_t>(c.context_tokens) * 2048, 0.5F);
    // Patch bounds, lower then upper, along time, height and width (the video), time alone (the audio): a grid of the tokens.
    video_positions.resize(static_cast<std::size_t>(c.video_tokens) * 3 * 2);
    for (std::uint32_t axis = 0; axis < 3; ++axis) {
      for (std::uint32_t t = 0; t < c.video_tokens; ++t) {
        const std::uint32_t coordinate = axis == 0 ? t / 60 : (axis == 1 ? (t / 10) % 6 : t % 10);
        const float scale = axis == 0 ? 0.333F : 32.0F;
        const std::size_t at = (static_cast<std::size_t>(axis) * c.video_tokens + t) * 2;
        video_positions[at] = static_cast<float>(coordinate) * scale;
        video_positions[at + 1] = static_cast<float>(coordinate + 1) * scale;
      }
    }
    audio_positions.resize(static_cast<std::size_t>(c.audio_tokens) * 2);
    for (std::uint32_t t = 0; t < c.audio_tokens; ++t) {
      audio_positions[static_cast<std::size_t>(t) * 2] = static_cast<float>(t) * 0.04F;
      audio_positions[static_cast<std::size_t>(t) * 2 + 1] = static_cast<float>(t + 1) * 0.04F;
    }
  }

  JointInputs joint(const Case& c) const {
    JointInputs in;
    in.video.tokens = c.video_tokens;
    in.video.context_tokens = c.context_tokens;
    in.video.sigma = 0.85F;
    in.video.latent = video_latent;
    in.video.positions = video_positions;
    in.video.context = video_context;
    in.audio.tokens = c.audio_tokens;
    in.audio.context_tokens = c.context_tokens;
    in.audio.sigma = 0.85F;
    in.audio.latent = audio_latent;
    in.audio.positions = audio_positions;
    in.audio.context = audio_context;
    return in;
  }
};

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// The largest difference between two velocities, for the message of a failure (zero when the bits agree).
double largest_difference(const std::vector<float>& a, const std::vector<float>& b) {
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (!(d <= worst)) worst = d;
  }
  return worst;
}

double relative_l2(const std::vector<float>& got, const std::vector<float>& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    diff += e * e;
    norm += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

bool all_finite(const std::vector<float>& values) {
  for (const float v : values) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

struct Timed {
  JointResult result;
  double wall{0.0};
};

Timed forward(Ltx25JointModel& model, const JointInputs& inputs) {
  const auto started = std::chrono::steady_clock::now();
  zethus::Result<JointResult> ran = model.run(inputs);
  ZT_REQUIRE_OK(ran);
  Timed out;
  out.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  out.result = std::move(ran).value();
  return out;
}

void report(const char* what, const Case& c, const Timed& t, const WeightDecodeCounts& decoded) {
  std::printf("  %-26s video %5u audio %4u text %4u: %7.3f s  (blocks: load %7.3f s, run %7.3f s)  layers decoded on the device %llu, on the host %llu\n",
              what, c.video_tokens, c.audio_tokens, c.context_tokens, t.wall, t.result.block_load_seconds, t.result.block_run_seconds,
              static_cast<unsigned long long>(decoded.device_layers), static_cast<unsigned long long>(decoded.host_layers));
}

void expect_same(const char* what, const JointResult& want, const JointResult& got) {
  if (!same_bits(want.video_velocity, got.video_velocity)) {
    zt::record_failure(__FILE__, __LINE__, zethus::strf("%s: the video velocity differs from the reference (largest difference %.3g)", what,
                                                         largest_difference(want.video_velocity, got.video_velocity)));
  }
  if (!same_bits(want.audio_velocity, got.audio_velocity)) {
    zt::record_failure(__FILE__, __LINE__, zethus::strf("%s: the audio velocity differs from the reference (largest difference %.3g)", what,
                                                         largest_difference(want.audio_velocity, got.audio_velocity)));
  }
}

// The adapters of a job, opened the way the engine opens them, from files of the library's store (a skip, before the device is touched, when one is
// absent).
struct Job {
  const char* file;
  double strength;
};

std::unique_ptr<zethus::ipc::StackAdapterProvider> open_stack(const std::vector<Job>& jobs) {
  std::vector<zethus::ipc::LoraSpec> loras;
  for (const Job& job : jobs) {
    zethus::ipc::LoraSpec spec;
    const std::filesystem::path file = zt::adapters::need(job.file);
    spec.name = zethus::path_to_utf8(file.stem());
    spec.strength = job.strength;
    spec.path = zethus::path_to_utf8(file);
    loras.push_back(std::move(spec));
  }
  zethus::Result<std::unique_ptr<zethus::ipc::StackAdapterProvider>> opened =
      zethus::ipc::open_job_adapters(kFamily, zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR), loras, nullptr);
  ZT_REQUIRE_OK(opened);
  return std::move(opened).value();
}

// The model over `source` in bfloat16, the way the pipeline makes it.
Ltx25JointModel make_model(zethus::host::Context& ctx, zethus::ltx25::JointModelWeightSource& source) {
  zethus::Result<Ltx25JointModel> made = Ltx25JointModel::create(ctx, JointDims{}, zethus::DType::BF16, source);
  ZT_REQUIRE_OK(made);
  return std::move(made).value();
}

// Runs a model over the ways it holds its blocks and returns the reference (every block made anew) after judging the others against it. Used for
// both stacks of adapters below.
struct Ways {
  Timed reference;
  Timed streamed;  // the second streamed forward: what a step costs
};

Ways run_every_way(Ltx25JointModel& model, const Case& c, const JointInputs& joint, const JointDims& dims, const char* label) {
  Ways ways;
  std::printf("%s\n", label);
  {
    const EnvVariable recreate("ZETHUS_LTX_STREAM", "recreate");
    ways.reference = forward(model, joint);
    report("reference (recreate)", c, ways.reference, model.weight_decode_counts());
  }
  {
    const EnvVariable reload("ZETHUS_LTX_PIPELINE", "off");
    const Timed first = forward(model, joint);
    report("resident, first", c, first, model.weight_decode_counts());
    const Timed second = forward(model, joint);
    report("resident, second", c, second, model.weight_decode_counts());
    expect_same("resident, first forward", ways.reference.result, first.result);
    expect_same("resident, second forward", ways.reference.result, second.result);
    ZT_CHECK_EQ(second.result.blocks_streamed_ahead, std::uint32_t{0});
  }
  // the default: the next block's weights and factors on the copy stream while this block computes
  const Timed first = forward(model, joint);
  report("streamed ahead, first", c, first, model.weight_decode_counts());
  ways.streamed = forward(model, joint);
  report("streamed ahead, again", c, ways.streamed, model.weight_decode_counts());
  const Timed third = forward(model, joint);
  report("streamed ahead, third", c, third, model.weight_decode_counts());
  expect_same("streamed ahead, first forward", ways.reference.result, first.result);
  expect_same("streamed ahead, again", ways.reference.result, ways.streamed.result);
  expect_same("streamed ahead, third forward", ways.reference.result, third.result);
  ZT_CHECK_EQ(ways.streamed.result.blocks_streamed_ahead, dims.video.layers);
  return ways;
}

}  // namespace

ZT_TEST(ltx25_adapter_stream_hip, the_distilled_adapter_rides_every_way_the_model_holds_its_blocks_and_gives_the_same_bits) {
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  const std::unique_ptr<zethus::ipc::StackAdapterProvider> adapter = open_stack({{zt::adapters::kLtxDistilledLora, 1.0}});
  const std::unique_ptr<zethus::ipc::StackAdapterProvider> at_zero = open_stack({{zt::adapters::kLtxDistilledLora, 0.0}});
  ZT_CHECK(at_zero->stack().outcomes().size() == 1 && at_zero->stack().outcomes()[0].zero_strength);

  zethus::host::Context ctx = hip_context();
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  CheckpointJointSource plain_source(checkpoint.value());
  AdaptedJointSource zero_source(plain_source, *at_zero);
  AdaptedJointSource adapted_source(plain_source, *adapter);
  const JointDims dims;  // the 22B model's, 48 blocks of both streams
  const Case c = the_case();
  const Inputs inputs(c);
  const JointInputs joint = inputs.joint(c);
  std::printf("LTX 2.5 joint forward, bfloat16, real weights and the official distilled adapter, %u blocks:\n", dims.video.layers);

  // The model with no adapter: what the others are measured against and what the adapters must leave alone.
  JointResult plain;
  double plain_step = 0.0;
  {
    Ltx25JointModel model = make_model(ctx, plain_source);
    {
      const EnvVariable recreate("ZETHUS_LTX_STREAM", "recreate");
      const Timed made = forward(model, joint);
      report("no adapter, recreate", c, made, model.weight_decode_counts());
      plain = made.result;
    }
    (void)forward(model, joint);  // makes the resident block
    const Timed step = forward(model, joint);
    report("no adapter, streamed", c, step, model.weight_decode_counts());
    expect_same("no adapter, streamed", plain, step.result);
    plain_step = step.wall;
  }

  // An adapter at strength 0 is opened, checked, bound and handed to no layer: the velocities are the plain model's, whatever way the blocks are held.
  {
    Ltx25JointModel model = make_model(ctx, zero_source);
    (void)forward(model, joint);
    const Timed step = forward(model, joint);
    report("strength 0, streamed", c, step, model.weight_decode_counts());
    expect_same("strength 0, streamed", plain, step.result);
  }

  Ltx25JointModel model = make_model(ctx, adapted_source);
  const Ways ways = run_every_way(model, c, joint, dims, "with the distilled adapter at strength 1:");

  // The bytes the device decode has to reproduce, with the factors riding along: the same path with the host decoding every base layer.
  {
    const EnvVariable host("ZETHUS_WEIGHT_DECODE", "host");
    const Timed fed = forward(model, joint);
    report("streamed, host decode", c, fed, model.weight_decode_counts());
    expect_same("streamed ahead, host-decoded layers", ways.reference.result, fed.result);
  }

  // The adapter changes the velocities, a good deal and not into garbage; the forward back on the model with none is unmoved by it.
  ZT_CHECK(all_finite(ways.reference.result.video_velocity));
  ZT_CHECK(all_finite(ways.reference.result.audio_velocity));
  const double video_effect = relative_l2(ways.reference.result.video_velocity, plain.video_velocity);
  const double audio_effect = relative_l2(ways.reference.result.audio_velocity, plain.audio_velocity);
  std::printf("  what the adapter does to the velocities: video %.3e, audio %.3e (relative to the plain model's)\n", video_effect, audio_effect);
  ZT_CHECK(video_effect > 1e-3);
  ZT_CHECK(audio_effect > 1e-3);
  std::printf("  a streamed step: %.3f s with the adapter, %.3f s without (%.3f s for the adapter's factors and branches)\n", ways.streamed.wall, plain_step,
              ways.streamed.wall - plain_step);
}

ZT_TEST(ltx25_adapter_stream_hip, a_stack_of_the_two_official_adapters_rides_every_way_the_model_holds_its_blocks) {
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  const std::unique_ptr<zethus::ipc::StackAdapterProvider> stack =
      open_stack({{zt::adapters::kLtxDistilledLora, 1.0}, {zt::adapters::kLtxControlLora, 0.5}});

  zethus::host::Context ctx = hip_context();
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  CheckpointJointSource plain_source(checkpoint.value());
  AdaptedJointSource adapted_source(plain_source, *stack);
  const JointDims dims;
  const Case c = the_case();
  const Inputs inputs(c);
  const JointInputs joint = inputs.joint(c);
  std::printf("LTX 2.5 joint forward, bfloat16, real weights, the distilled adapter at 1 and the control adapter at 0.5, %u blocks:\n", dims.video.layers);

  Ltx25JointModel model = make_model(ctx, adapted_source);
  const Ways ways = run_every_way(model, c, joint, dims, "with both adapters:");
  ZT_CHECK(all_finite(ways.reference.result.video_velocity));
  ZT_CHECK(all_finite(ways.reference.result.audio_velocity));
  std::printf("  a streamed step with both adapters: %.3f s\n", ways.streamed.wall);
}

// The resident block bank with the distilled adapter (Z-188): the factors ride in each block's slot beside its rows, so a slot is larger and the budget
// holds fewer of them (the plan's sizing: about 26 blocks of a bare model at 10,500 MB, about 19 with the adapter), a block the bank holds is formed from
// the card with its factors and no copy at all, and the velocities are the streamed forward's bits. The bank over the plain model is made first for the
// bare slot's size. At most one model is alive at a time.
ZT_TEST(ltx25_adapter_stream_hip, the_distilled_adapters_factors_ride_in_the_banks_slots_and_the_velocities_are_the_streamed_ones) {
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  const std::unique_ptr<zethus::ipc::StackAdapterProvider> adapter = open_stack({{zt::adapters::kLtxDistilledLora, 1.0}});
  zethus::host::Context ctx = hip_context();
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  CheckpointJointSource plain_source(checkpoint.value());
  AdaptedJointSource adapted_source(plain_source, *adapter);
  const JointDims dims;
  const Case c = the_case();
  const Inputs inputs(c);
  const JointInputs joint = inputs.joint(c);
  std::uint32_t budget_mb = 10500;
  if (const char* text = std::getenv("ZETHUS_BANK_BUDGET_MB"); text != nullptr && *text != '\0') budget_mb = static_cast<std::uint32_t>(std::strtoul(text, nullptr, 10));
  BlockOptions options;
  options.resident_bank_bytes = static_cast<std::uint64_t>(budget_mb) << 20;
  std::printf("LTX 2.5 joint forward with a resident bank of %u MB and the official distilled adapter, bfloat16, real weights, %u blocks:\n", budget_mb,
              dims.video.layers);
  const auto megabytes = [](std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };

  // a bank over the plain model: the size of a bare slot, and the velocities the adapter is to move
  std::uint32_t bare_held = 0;
  std::uint64_t bare_bytes = 0;
  JointResult plain;
  {
    zethus::Result<Ltx25JointModel> made = Ltx25JointModel::create(ctx, dims, zethus::DType::BF16, plain_source, options);
    ZT_REQUIRE_OK(made);
    Ltx25JointModel model = std::move(made).value();
    (void)forward(model, joint);  // fills the bank (and reads the checkpoint off the disk)
    bare_held = model.bank_blocks();
    bare_bytes = model.bank_bytes();
    plain = forward(model, joint).result;
  }
  ZT_CHECK(bare_held > 0);
  std::printf("  no adapter: the bank holds %u blocks, %.1f MB (%.1f MB a slot)\n", bare_held, megabytes(bare_bytes),
              bare_held == 0 ? 0.0 : megabytes(bare_bytes) / bare_held);

  // the adapted model streamed, with no bank: the velocities to be reproduced
  JointResult want;
  Timed streamed;
  {
    Ltx25JointModel model = make_model(ctx, adapted_source);
    (void)forward(model, joint);
    want = forward(model, joint).result;
    streamed = forward(model, joint);
    report("adapter, streamed", c, streamed, model.weight_decode_counts());
    expect_same("adapter, streamed, third forward", want, streamed.result);
  }
  ZT_CHECK(all_finite(want.video_velocity));
  ZT_CHECK(all_finite(want.audio_velocity));
  std::printf("  what the adapter does to the velocities: video %.3e, audio %.3e (relative to the plain model's)\n", relative_l2(want.video_velocity, plain.video_velocity),
              relative_l2(want.audio_velocity, plain.audio_velocity));
  ZT_CHECK(relative_l2(want.video_velocity, plain.video_velocity) > 1e-6);

  // the adapted model with a bank
  zethus::Result<Ltx25JointModel> made = Ltx25JointModel::create(ctx, dims, zethus::DType::BF16, adapted_source, options);
  ZT_REQUIRE_OK(made);
  Ltx25JointModel model = std::move(made).value();
  const Timed fill = forward(model, joint);
  report("adapter, bank, the filling pass", c, fill, model.weight_decode_counts());
  expect_same("adapter, bank, the filling pass", want, fill.result);
  const std::uint32_t held = model.bank_blocks();
  const std::uint64_t bytes = model.bank_bytes();
  std::printf("  with the adapter: the bank holds %u blocks, %.1f MB (%.1f MB a slot, %.1f MB of it factors)\n", held, megabytes(bytes),
              held == 0 ? 0.0 : megabytes(bytes) / held, held == 0 ? 0.0 : megabytes(bytes) / held - megabytes(bare_bytes) / std::max<std::uint32_t>(bare_held, 1));
  ZT_CHECK(held > 0);
  ZT_CHECK(held < bare_held);                                  // the factors take room: fewer blocks for the same budget
  ZT_CHECK(bytes / held > bare_bytes / std::max<std::uint32_t>(bare_held, 1));  // and each slot is the larger by them
  Timed served[3];
  for (Timed& pass : served) {
    pass = forward(model, joint);
    expect_same("adapter, bank, a served pass", want, pass.result);
    ZT_CHECK_EQ(pass.result.blocks_from_bank, held);
    ZT_CHECK_EQ(pass.result.blocks_streamed_ahead, dims.video.layers - held);
  }
  report("adapter, bank, served", c, served[0], model.weight_decode_counts());
  const double best = std::min({served[0].wall, served[1].wall, served[2].wall});
  std::printf("  a step with the adapter: %.3f s streamed, %.3f s with %u blocks from the bank (%.3f s saved); the filling pass cost %.3f s over a streamed one\n",
              streamed.wall, best, held, streamed.wall - best, fill.wall - streamed.wall);
}
