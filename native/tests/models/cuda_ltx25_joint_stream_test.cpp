// The joint forward of LTX 2.5 on the GPU with the REAL checkpoint, run the way the pipeline runs it (all 48 blocks of both streams and the
// cross attention between them, the two output heads, bfloat16 activations) in the two ways the model can hold its blocks, and judged against
// itself rather than against the engine (the golden tests do that): the weights a block runs with are the same bytes whichever way they got to
// the device, so the velocities must be the same bits.
//
//   reference   BlockOptions::Residency::Recreate (ZETHUS_LTX_STREAM=recreate): every block is made when it is needed, every layer decoded on the
//               host, the block freed after its run. This is how the first native route was verified. Run twice: the first forward of a process
//               also reads the checkpoint off the disk, the second is what a step costs.
//   resident    the default: one block kept by the model, each later block's weights written into its buffers, the int8 layers decoded on the
//               device (ABI 1.6's DEQUANT_INT8) from the rows as the checkpoint stores them.
//   host-fed    resident again, with every layer decoded on the host (ZETHUS_WEIGHT_DECODE=host): the bytes the device decode has to reproduce.
//
// The inputs are synthetic and deterministic (a fixed generator): a forward's cost does not depend on the values, and the comparison is of one
// path against another on the same inputs. What the test prints is the cost of a forward in each way: the whole, the part that loads the blocks'
// weights and the part that runs them. ZETHUS_LTX_STREAM_CASES="<video tokens>:<audio tokens>:<context tokens>,..." picks the sizes (the default
// is stage one of the 640x384, 17-frame proof: 180 video tokens, 1024 text tokens, and a stand-in audio length).
//
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest reports it
// skipped, never passed. Run it through native/tools/run_gpu_check.py --test cuda_ltx25_joint_stream_test. A case without the checkpoint
// is skipped the same way, before the device is touched.
//
// STATUS: ported from the HIP lane's ltx25_joint_stream_hip_test.cpp (the plugin it loads and the names changed; the harness and the stated tolerances
// are the same). It judges the joint forward of the real checkpoint in each way the model can hold its blocks against the others, on the same inputs: the velocities must be the same bits. It is not a comparison against the engine's goldens, so a pass is
// consistency and cost evidence for this device, driver, toolkit and binary and is not graph_verified on its own; the receipts are in
// outputs/receipts (*_nvtp1_cuda_ltx25_joint_stream_test_*.json).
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

#include "ltx25_golden.hpp"
#include "zethus/core/ltx25_joint.hpp"

namespace {

using zethus::ltx25::BlockOptions;
using zethus::ltx25::JointDims;
using zethus::ltx25::JointInputs;
using zethus::ltx25::JointResult;
using zethus::ltx25::Ltx25JointModel;
using zethus::ltx25::WeightDecodeCounts;

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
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

std::vector<Case> cases() {
  std::vector<Case> out;
  const char* text = std::getenv("ZETHUS_LTX_STREAM_CASES");
  if (text == nullptr || *text == '\0') return {Case{}};
  std::string rest(text);
  while (!rest.empty()) {
    const std::size_t comma = rest.find(',');
    const std::string item = rest.substr(0, comma);
    rest = comma == std::string::npos ? std::string() : rest.substr(comma + 1);
    Case c;
    unsigned v = 0, a = 0, s = 0;
    if (std::sscanf(item.c_str(), "%u:%u:%u", &v, &a, &s) != 3 || v == 0 || a == 0 || s == 0) {
      zt::fatal(__FILE__, __LINE__, "ZETHUS_LTX_STREAM_CASES entries are <video tokens>:<audio tokens>:<context tokens>");
    }
    c.video_tokens = v;
    c.audio_tokens = a;
    c.context_tokens = s;
    out.push_back(c);
  }
  return out;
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
  std::printf("  %-22s video %5u audio %4u text %4u: %7.3f s  (blocks: load %7.3f s, run %7.3f s)  layers decoded on the device %llu, on the host %llu\n",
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

}  // namespace

ZT_TEST(cuda_ltx25_joint_stream, resident_block_gives_the_reference_velocities_bit_for_bit) {
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  zethus::host::Context ctx = cuda_context();
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  zethus::ltx25::CheckpointJointSource source(checkpoint.value());
  const JointDims dims;  // the 22B model's, 48 blocks of both streams

  for (const Case& c : cases()) {
    const Inputs inputs(c);
    const JointInputs joint = inputs.joint(c);
    std::printf("LTX 2.5 joint forward, bfloat16, real weights, %u blocks:\n", dims.video.layers);

    zethus::Result<Ltx25JointModel> made = Ltx25JointModel::create(ctx, dims, zethus::DType::BF16, source);
    ZT_REQUIRE_OK(made);
    Ltx25JointModel model = std::move(made).value();

    // The first forward of a process also pays for reading the checkpoint off the disk, which no step after the first does: the reference
    // is the second one.
    Timed reference;
    {
      const EnvVariable recreate("ZETHUS_LTX_STREAM", "recreate");
      const Timed cold = forward(model, joint);
      report("reference, first", c, cold, model.weight_decode_counts());
      reference = forward(model, joint);
      report("reference, again", c, reference, model.weight_decode_counts());
      expect_same("reference, again", cold.result, reference.result);
    }

    // The resident path twice, each block's weights written into the block before it runs (ZETHUS_LTX_PIPELINE=off): the first forward makes
    // the block, the second only reloads it (what every step cost before the blocks streamed ahead).
    Timed first, second;
    {
      const EnvVariable reload("ZETHUS_LTX_PIPELINE", "off");
      first = forward(model, joint);
      report("resident, first", c, first, model.weight_decode_counts());
      // With ZETHUS_OP_PROFILE=<file> this forward alone is measured, every call followed by a synchronize (its times are longer than the
      // forward's own; the table says where they go).
      if (zethus::host::op_profile_enabled()) zethus::host::op_profile_reset();
      second = forward(model, joint);
      if (zethus::host::op_profile_enabled()) zethus::host::op_profile_flush();
      report("resident, second", c, second, model.weight_decode_counts());
      expect_same("resident, first forward", reference.result, first.result);
      expect_same("resident, second forward", reference.result, second.result);
      ZT_CHECK_EQ(second.result.blocks_streamed_ahead, std::uint32_t{0});
    }

    // Every int8 layer of a block went up as the checkpoint stores it and was decoded on the device: only the layers that are not int8 (a
    // gate's logits) are decoded on the host.
    const WeightDecodeCounts decoded = model.weight_decode_counts();
    ZT_CHECK(decoded.device_layers > 0);
    ZT_CHECK(decoded.device_layers > decoded.host_layers);

    // The default: the next block's weights go up on the copy stream while the block before computes, and the streams stay on the device between
    // the blocks. The first forward of it finds the model's block made (by the forwards above) and streams all 48; the weights are the same
    // bytes, so the velocities are the same bits.
    const Timed streamed_first = forward(model, joint);
    report("streamed ahead, first", c, streamed_first, model.weight_decode_counts());
    const Timed streamed = forward(model, joint);
    report("streamed ahead, again", c, streamed, model.weight_decode_counts());
    const Timed streamed_third = forward(model, joint);
    report("streamed ahead, third", c, streamed_third, model.weight_decode_counts());
    expect_same("streamed ahead, first forward", reference.result, streamed_first.result);
    expect_same("streamed ahead, again", reference.result, streamed.result);
    expect_same("streamed ahead, third forward", reference.result, streamed_third.result);
    ZT_CHECK_EQ(streamed.result.blocks_streamed_ahead, dims.video.layers);

    // The bytes the device decode has to reproduce: the same paths with the host decoding every layer.
    {
      const EnvVariable host("ZETHUS_WEIGHT_DECODE", "host");
      const Timed fed = forward(model, joint);
      expect_same("streamed ahead, host-decoded layers", reference.result, fed.result);
      report("streamed, host decode", c, fed, model.weight_decode_counts());
      const EnvVariable reload("ZETHUS_LTX_PIPELINE", "off");
      const Timed reloaded = forward(model, joint);
      expect_same("resident, host-decoded layers", reference.result, reloaded.result);
      report("resident, host decode", c, reloaded, model.weight_decode_counts());
    }
    std::printf("  speed-up over the reference: resident %.2fx, streamed ahead %.2fx (and %.2fx over resident)\n", reference.wall / second.wall,
                reference.wall / streamed.wall, second.wall / streamed.wall);
  }
}

// A job maps the checkpoint afresh. The system's file cache may hold every page of it, and the new mapping still has none: the first touch of
// each 4 KiB page is a fault the reading thread waits out, and a block is 0.4 GB. This is the first forward of a job, with the checkpoint's
// pages in the cache and not in the new mapping, against the forward after it: what the pages cost, and (with the prefault hints) what the
// helper threads take off the reader. The velocities must be the same bits in both.
ZT_TEST(cuda_ltx25_joint_stream, the_first_forward_on_a_fresh_mapping_gives_the_velocities_of_a_mapped_one) {
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  zethus::host::Context ctx = cuda_context();
  const JointDims dims;

  for (const Case& c : cases()) {
    const Inputs inputs(c);
    const JointInputs joint = inputs.joint(c);
    std::printf("LTX 2.5 joint forward on a fresh mapping, bfloat16, real weights, %u blocks:\n", dims.video.layers);

    JointResult warmed;
    {
      // Reads the file into the system's cache (and into this process' pages); the mapping is dropped at the end of the scope.
      zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
      ZT_REQUIRE_OK(checkpoint);
      zethus::ltx25::CheckpointJointSource source(checkpoint.value());
      zethus::Result<Ltx25JointModel> made = Ltx25JointModel::create(ctx, dims, zethus::DType::BF16, source);
      ZT_REQUIRE_OK(made);
      Ltx25JointModel model = std::move(made).value();
      const Timed first = forward(model, joint);
      report("cache warming", c, first, model.weight_decode_counts());
      warmed = first.result;
    }

    zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
    ZT_REQUIRE_OK(checkpoint);
    zethus::ltx25::CheckpointJointSource source(checkpoint.value());
    zethus::Result<Ltx25JointModel> made = Ltx25JointModel::create(ctx, dims, zethus::DType::BF16, source);
    ZT_REQUIRE_OK(made);
    Ltx25JointModel model = std::move(made).value();
    const Timed fresh = forward(model, joint);
    report("fresh mapping", c, fresh, model.weight_decode_counts());
    const Timed mapped = forward(model, joint);
    report("mapped, again", c, mapped, model.weight_decode_counts());
    expect_same("fresh mapping", warmed, fresh.result);
    expect_same("mapped, again", warmed, mapped.result);
    std::printf("  what the fresh mapping cost the first forward: %.3f s\n", fresh.wall - mapped.wall);
  }
}

// A cancel that arrives while a forward streams its blocks ahead: the job's cancel predicate is polled at every block and between the phases of
// each, so the forward comes back within a block or two. The job's `job_cancelled` also waits for what comes after: the model giving back its
// block, its standby weights and its scratch, and the checkpoint's mapping going away. The test times each and bounds the first.
ZT_TEST(cuda_ltx25_joint_stream, a_cancel_during_a_streamed_forward_comes_back_within_a_block) {
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  zethus::host::Context ctx = cuda_context();
  const JointDims dims;
  const Case c = cases().front();
  const Inputs inputs(c);
  const JointInputs joint = inputs.joint(c);
  using Clock = std::chrono::steady_clock;
  const auto ms_since = [](Clock::time_point from) { return std::chrono::duration<double, std::milli>(Clock::now() - from).count(); };

  zethus::Result<zethus::SafetensorsFile> opened = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(opened);
  auto checkpoint = std::make_unique<zethus::SafetensorsFile>(std::move(opened).value());
  auto source = std::make_unique<zethus::ltx25::CheckpointJointSource>(*checkpoint);
  zethus::Result<Ltx25JointModel> made = Ltx25JointModel::create(ctx, dims, zethus::DType::BF16, *source);
  ZT_REQUIRE_OK(made);
  auto model = std::make_unique<Ltx25JointModel>(std::move(made).value());
  (void)forward(*model, joint);  // makes the block and maps the pages
  const Timed warm = forward(*model, joint);
  report("streamed, warm", c, warm, model->weight_decode_counts());

  // how many times a forward asks whether to stop
  std::uint64_t polls = 0;
  {
    const zethus::ltx25::JointCancelFn count = [&] {
      ++polls;
      return false;
    };
    zethus::Result<JointResult> counted = model->run(joint, false, &count);
    ZT_REQUIRE_OK(counted);
  }
  ZT_REQUIRE(polls > 2ULL * dims.video.layers);
  std::printf("  a forward polls the cancel predicate %llu times\n", static_cast<unsigned long long>(polls));

  // stopped in the middle of the forward (a block's compute may be running, the next block's weights on their way)
  Clock::time_point flagged{};
  std::uint64_t asked = 0;
  const std::uint64_t stop_at = polls / 2;
  const zethus::ltx25::JointCancelFn stop = [&] {
    if (++asked != stop_at) return asked > stop_at;
    flagged = Clock::now();
    return true;
  };
  const Clock::time_point begun = Clock::now();
  zethus::Result<JointResult> stopped = model->run(joint, false, &stop);
  const double back_ms = ms_since(flagged);
  const double forward_ms = ms_since(begun);
  ZT_CHECK_ERR(stopped, zethus::Errc::Cancelled);
  std::printf("  cancelled at poll %llu of %llu: the forward came back %.1f ms after the flag (%.1f ms into it)\n",
              static_cast<unsigned long long>(stop_at), static_cast<unsigned long long>(polls), back_ms, forward_ms);
  ZT_CHECK(back_ms < 250.0);

  // what a job waits for after it: the model's buffers, the source (with its helper threads), the mapping
  const Clock::time_point freeing = Clock::now();
  model.reset();
  const double model_ms = ms_since(freeing);
  const Clock::time_point freeing_source = Clock::now();
  source.reset();
  const double source_ms = ms_since(freeing_source);
  const Clock::time_point freeing_mapping = Clock::now();
  checkpoint.reset();
  const double mapping_ms = ms_since(freeing_mapping);
  std::printf("  freed after the cancel: the model %.1f ms, its source %.1f ms, the mapping %.1f ms\n", model_ms, source_ms, mapping_ms);
}

// ====================================================================================================== the resident block bank (Z-188)

// The bank's budget for the tests below, in megabytes: ZETHUS_BANK_BUDGET_MB, or the engine's default (10,500).
std::uint32_t bank_budget_mb() {
  const char* text = std::getenv("ZETHUS_BANK_BUDGET_MB");
  if (text == nullptr || *text == '\0') return 10500;
  return static_cast<std::uint32_t>(std::strtoul(text, nullptr, 10));
}

double free_mb(zethus::host::Context& ctx) {
  zethus::Result<zethus::host::DeviceInfo> info = ctx.info();
  ZT_REQUIRE_OK(info);
  return static_cast<double>(info.value().free_memory_bytes) / (1024.0 * 1024.0);
}

// The joint forward with the real weights and a resident bank: the blocks the bank holds are formed from the card, with no source read and no copy over
// the link, and the velocities are the same bits as the streamed forward's (the bank's slots are filled by the stream's own prefetch). The test prints
// what the bank costs in the pass that fills it and what it saves in every pass after, and the card's free memory with the bank standing: the headroom the
// engine's guard needs (8 GiB, the rest of the job's room) must be left. The model that runs without a bank goes first and is gone before the bank
// model is made: one model's memory is on the card at a time.
ZT_TEST(cuda_ltx25_joint_stream, a_resident_bank_gives_the_streamed_velocities_bit_for_bit_and_the_blocks_it_holds_cost_no_link) {
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  zethus::host::Context ctx = cuda_context();
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  zethus::ltx25::CheckpointJointSource source(checkpoint.value());
  const JointDims dims;  // the 22B model's, 48 blocks of both streams
  const std::uint32_t budget_mb = bank_budget_mb();

  for (const Case& c : cases()) {
    const Inputs inputs(c);
    const JointInputs joint = inputs.joint(c);
    std::printf("LTX 2.5 joint forward with a resident bank of %u MB, bfloat16, real weights, %u blocks:\n", budget_mb, dims.video.layers);
    const double free_before = free_mb(ctx);

    // the streamed forward, with no bank: the first forward of the process also reads the checkpoint off the disk, the next ones are what a step costs
    JointResult want;
    Timed streamed;
    {
      zethus::Result<Ltx25JointModel> made = Ltx25JointModel::create(ctx, dims, zethus::DType::BF16, source);
      ZT_REQUIRE_OK(made);
      Ltx25JointModel model = std::move(made).value();
      const Timed cold = forward(model, joint);
      report("streamed, first", c, cold, model.weight_decode_counts());
      const Timed second = forward(model, joint);
      streamed = forward(model, joint);
      report("streamed, again", c, streamed, model.weight_decode_counts());
      want = second.result;
      expect_same("streamed, first forward", want, cold.result);
      expect_same("streamed, third forward", want, streamed.result);
      ZT_CHECK_EQ(streamed.result.bank_blocks, std::uint32_t{0});
    }

    BlockOptions options;
    options.resident_bank_bytes = static_cast<std::uint64_t>(budget_mb) << 20;
    zethus::Result<Ltx25JointModel> made = Ltx25JointModel::create(ctx, dims, zethus::DType::BF16, source, options);
    ZT_REQUIRE_OK(made);
    Ltx25JointModel model = std::move(made).value();
    const Timed fill = forward(model, joint);  // block 0 makes the model's block; every block this pass streams is kept
    report("bank, the filling pass", c, fill, model.weight_decode_counts());
    expect_same("bank, the filling pass", want, fill.result);
    const std::uint32_t held = model.bank_blocks();
    const std::uint64_t bytes = model.bank_bytes();
    const double free_with = free_mb(ctx);
    const double slot_mb = held == 0 ? 0.0 : static_cast<double>(bytes) / held / (1024.0 * 1024.0);
    std::printf("  the bank holds %u blocks, %.1f MB (%.1f MB a slot); %.1f MB are free on the card with it standing (%.1f MB without)\n", held,
                static_cast<double>(bytes) / (1024.0 * 1024.0), slot_mb, free_with, free_before);
    ZT_CHECK_EQ(fill.result.bank_blocks, held);
    ZT_CHECK_EQ(fill.result.blocks_from_bank, std::uint32_t{0});
    if (budget_mb >= 1024) {
      ZT_CHECK(held > 0);
      ZT_CHECK(static_cast<double>(bytes) <= static_cast<double>(budget_mb) * 1024.0 * 1024.0);
      // the bank leaves the headroom the guard asks for (a slot's grace: the last block it took may have left a little less than the headroom)
      ZT_CHECK(free_with + slot_mb >= 8.0 * 1024.0);
    }

    Timed served[3];
    for (Timed& pass : served) {
      pass = forward(model, joint);
      expect_same("bank, a served pass", want, pass.result);
      ZT_CHECK_EQ(pass.result.bank_blocks, held);
      ZT_CHECK_EQ(pass.result.blocks_from_bank, held);
      ZT_CHECK_EQ(pass.result.blocks_streamed_ahead, dims.video.layers - held);
    }
    report("bank, served", c, served[0], model.weight_decode_counts());
    report("bank, served again", c, served[1], model.weight_decode_counts());
    report("bank, served, third", c, served[2], model.weight_decode_counts());
    const double best = std::min({served[0].wall, served[1].wall, served[2].wall});
    std::printf("  a step: %.3f s streamed, %.3f s with %u blocks from the bank (%.3f s saved: %.1f ms a block); the filling pass cost %.3f s over a streamed one\n",
                streamed.wall, best, held, streamed.wall - best, held == 0 ? 0.0 : (streamed.wall - best) * 1000.0 / held, fill.wall - streamed.wall);

    // given back: the card's memory returns, and the forwards after it stream as they did
    model.release_bank();
    const double free_after = free_mb(ctx);
    std::printf("  released: %.1f MB free (%.1f MB returned)\n", free_after, free_after - free_with);
    ZT_CHECK(free_after >= free_with + static_cast<double>(bytes) / (1024.0 * 1024.0) * 0.99);
    const Timed after = forward(model, joint);
    expect_same("after the bank is released", want, after.result);
    ZT_CHECK_EQ(after.result.bank_blocks, std::uint32_t{0});
    ZT_CHECK_EQ(after.result.blocks_streamed_ahead, dims.video.layers);
  }
}

// What a bank slot costs to allocate on this runtime: the buffers of one block's standby set (the int8 rows of the 28 rotated layers, their scales, the
// biases, the six gates, the norm vectors, and with the distilled adapter the factors' two small matrices per layer) are made one by one, as the
// stream's prefetch makes them the first time it sees a block; the bank makes them for every block it keeps, in the filling pass only. The same bytes
// in one buffer (the arena the plan's section 5.4 drew) are the comparison. Nothing here reads the checkpoint: sizes only.
ZT_TEST(cuda_ltx25_joint_stream, allocating_the_buffers_of_a_bank_slot_costs_little_beside_the_copy_that_fills_them) {
  zethus::host::Context ctx = cuda_context();
  struct Layer {
    std::uint64_t out, in;
  };
  // The 28 layers of a block that rotate (the six gates are small), as the 22B model shapes them: video 4096 wide with a 16384 feed-forward, audio
  // 2048 wide with an 8192 one, and the two cross directions' query, key, value and output (inner width 2048). Int8 rows are out x in bytes with one
  // float32 scale and one bias a row; about 0.37 GB in all.
  std::vector<Layer> layers;
  for (int i = 0; i < 8; ++i) layers.push_back({4096, 4096});
  layers.push_back({16384, 4096});
  layers.push_back({4096, 16384});
  for (int i = 0; i < 8; ++i) layers.push_back({2048, 2048});
  layers.push_back({8192, 2048});
  layers.push_back({2048, 8192});
  for (const Layer l : {Layer{2048, 4096}, Layer{2048, 2048}, Layer{2048, 2048}, Layer{4096, 2048}, Layer{2048, 2048}, Layer{2048, 4096}, Layer{2048, 4096},
                        Layer{2048, 2048}}) {
    layers.push_back(l);
  }
  std::vector<std::uint64_t> slot;  // the buffers of a slot: rows, scales and biases of each layer, six gates, eight norm vectors
  std::uint64_t slot_bytes = 0;
  for (const Layer& l : layers) {
    for (const std::uint64_t bytes : {l.out * l.in, l.out * 4, l.out * 4}) {
      slot.push_back(bytes);
      slot_bytes += bytes;
    }
  }
  for (int i = 0; i < 6; ++i) slot.push_back(32ULL * 4096 * 4);
  for (int i = 0; i < 8; ++i) slot.push_back(4096ULL * 4);
  std::vector<std::uint64_t> factors;  // the distilled adapter: a (rank x in) and b (out x rank) bf16 matrices for each layer, rank 384
  std::uint64_t factor_bytes = 0;
  for (const Layer& l : layers) {
    for (const std::uint64_t bytes : {384ULL * l.in * 2, l.out * 384ULL * 2}) {
      factors.push_back(bytes);
      factor_bytes += bytes;
    }
  }
  std::printf("a slot's buffers: %zu in all, %.1f MB of rows; the adapter's factors: %zu buffers, %.1f MB\n", slot.size(),
              static_cast<double>(slot_bytes) / (1024.0 * 1024.0), factors.size(), static_cast<double>(factor_bytes) / (1024.0 * 1024.0));

  using Clock = std::chrono::steady_clock;
  const auto seconds_since = [](Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); };
  constexpr int kRepeats = 12;
  const auto measure = [&](const char* what, const std::vector<std::uint64_t>& sizes) {
    double alloc_best = 1e9, free_best = 1e9, alloc_total = 0.0;
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
      std::vector<zethus::host::Buffer> held;
      held.reserve(sizes.size());
      const Clock::time_point started = Clock::now();
      for (const std::uint64_t size : sizes) {
        zethus::Result<zethus::host::Buffer> buffer = ctx.allocate(size);
        ZT_REQUIRE_OK(buffer);
        held.push_back(std::move(buffer).value());
      }
      const double alloc_s = seconds_since(started);
      const Clock::time_point freeing = Clock::now();
      held.clear();
      const double free_s = seconds_since(freeing);
      alloc_best = std::min(alloc_best, alloc_s);
      free_best = std::min(free_best, free_s);
      alloc_total += alloc_s;
    }
    std::printf("  %-34s %4zu buffers: allocated in %7.2f ms (best), %7.2f ms (mean); freed in %7.2f ms\n", what, sizes.size(), alloc_best * 1000.0,
                alloc_total * 1000.0 / kRepeats, free_best * 1000.0);
    return alloc_best;
  };

  const double one_by_one = measure("a slot's buffers, one by one", slot);
  std::vector<std::uint64_t> with_factors = slot;
  with_factors.insert(with_factors.end(), factors.begin(), factors.end());
  const double with_adapter = measure("a slot with the adapter's factors", with_factors);
  const double arena = measure("the same bytes in one arena", std::vector<std::uint64_t>{slot_bytes});
  // the copy that fills a slot: the stream's own rate over the link is about 20 GB/s
  const double copy_s = static_cast<double>(slot_bytes) / 20e9;
  std::printf("  a slot's copy over the link at 20 GB/s: %.2f ms; allocating its buffers one by one is %.1f%% of it, with the factors %.1f%% of theirs, an arena %.2f ms\n",
              copy_s * 1000.0, one_by_one / copy_s * 100.0, with_adapter / (static_cast<double>(slot_bytes + factor_bytes) / 20e9) * 100.0, arena * 1000.0);
  // the filling pass makes a slot for each block it keeps (about 26 at 10.5 GB); its cost must stay far below what one served pass saves (about 0.5 s)
  ZT_CHECK(one_by_one * 26.0 < 0.5);
  ZT_CHECK(with_adapter * 19.0 < 0.5);
}
