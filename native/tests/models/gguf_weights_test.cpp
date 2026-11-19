// The GGUF block source (ltx25_weights.hpp's GgufBlockSource) against a synthetic GGUF the test writes: a Q6_K layer in
// its three forms (decoded, encoded, and the blocks as the file stores them for DEQUANT_Q6_K), a float layer, the bias,
// the vectors, the audio stream's prefix, and the refusals. The Q6_K values are held to formats/gguf's dequantizer, which
// gguf_test holds to a per-position oracle. No checkpoint, no GPU.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "../../core/src/ltx25_weight_load.hpp"
#include "ltx25_vae_test_util.hpp"
#include "zethus/core/ltx25_joint.hpp"
#include "zethus/core/ltx25_model.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/gguf.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void put_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void put_str(std::vector<std::uint8_t>& out, const std::string& s) {
  put_u64(out, s.size());
  out.insert(out.end(), s.begin(), s.end());
}

struct TensorSpec {
  std::string name;
  std::uint32_t type;  // ggml code
  std::vector<std::uint64_t> ne;
  std::vector<std::uint8_t> data;
};

std::vector<std::uint8_t> build_gguf(const std::vector<TensorSpec>& tensors) {
  std::vector<std::uint8_t> out;
  out.insert(out.end(), {'G', 'G', 'U', 'F'});
  put_u32(out, 3);
  put_u64(out, tensors.size());
  put_u64(out, 1);
  put_str(out, "general.architecture");
  put_u32(out, 8);  // string
  put_str(out, "ltxv");
  std::uint64_t offset = 0;
  for (const TensorSpec& t : tensors) {
    put_str(out, t.name);
    put_u32(out, static_cast<std::uint32_t>(t.ne.size()));
    for (std::uint64_t d : t.ne) put_u64(out, d);
    put_u32(out, t.type);
    put_u64(out, offset);
    offset += t.data.size();
  }
  while (out.size() % 32 != 0) out.push_back(0);
  for (const TensorSpec& t : tensors) out.insert(out.end(), t.data.begin(), t.data.end());
  return out;
}

struct XorShift {
  std::uint64_t s;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<std::uint32_t>(s >> 16);
  }
};

// blocks for a [out, in] Q6_K layer (in a multiple of 256), deterministic.
std::vector<std::uint8_t> q6k_data(std::uint32_t out_features, std::uint32_t in_features, std::uint32_t seed) {
  std::vector<std::uint8_t> data(static_cast<std::size_t>(out_features) * (in_features / 256) * 210);
  XorShift rng{seed};
  for (std::size_t i = 0; i < data.size(); i += 210) {
    for (std::size_t k = 0; k < 192; ++k) data[i + k] = static_cast<std::uint8_t>(rng.next());
    for (int k = 0; k < 16; ++k) data[i + 192 + static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(static_cast<std::int8_t>(k * 3 - 20));
    const std::uint16_t d = f32_to_f16(0.5f);
    data[i + 208] = static_cast<std::uint8_t>(d & 0xff);
    data[i + 209] = static_cast<std::uint8_t>(d >> 8);
  }
  return data;
}

std::vector<std::uint8_t> f32_data(const std::vector<float>& values) {
  std::vector<std::uint8_t> data(values.size() * 4);
  std::memcpy(data.data(), values.data(), data.size());
  return data;
}

std::vector<std::uint8_t> f16_data(const std::vector<float>& values) {
  std::vector<std::uint8_t> data(values.size() * 2);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint16_t h = f32_to_f16(values[i]);
    data[2 * i] = static_cast<std::uint8_t>(h & 0xff);
    data[2 * i + 1] = static_cast<std::uint8_t>(h >> 8);
  }
  return data;
}

// The synthetic block: attn1.to_q Q6_K [4, 512] with a bias, ff.net.2 F16 [2, 256], a scale_shift_table, and the audio
// stream's ff.net.2 F32 [3, 256].
std::vector<std::uint8_t> synthetic_file() {
  std::vector<float> ff_values(512, 0.0f);
  ff_values[0] = 0.5f;
  ff_values[1] = -1.5f;
  ff_values[2] = 2.0f;
  std::vector<float> audio_values(768, 0.0f);
  audio_values[0] = 9.0f;
  audio_values[1] = 8.0f;
  audio_values[2] = 7.0f;
  return build_gguf({
      {"transformer_blocks.0.attn1.to_q.weight", 14, {512, 4}, q6k_data(4, 512, 11)},
      {"transformer_blocks.0.attn1.to_q.bias", 0, {4}, f32_data({1.0f, -2.0f, 3.5f, 0.25f})},
      {"transformer_blocks.0.ff.net.2.weight", 1, {256, 2}, f16_data(ff_values)},
      {"transformer_blocks.0.scale_shift_table", 1, {8}, f16_data({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f})},
      {"transformer_blocks.0.audio_ff.net.2.weight", 0, {256, 3}, f32_data(audio_values)},
  });
}

GgufFile open_synthetic() {
  const auto path = zt::scratch_dir() / "synthetic_block.gguf";
  zt::write_file(path, synthetic_file());
  auto opened = GgufFile::open(path);
  ZT_REQUIRE_OK(opened);
  return std::move(opened).value();
}

}  // namespace

ZT_TEST(gguf_weights, a_q6_k_layer_in_its_three_forms) {
  GgufFile file = open_synthetic();
  GgufBlockSource source(file, 0);
  ZT_CHECK_EQ(source.key_prefix(), "transformer_blocks.0.");

  const GgufTensorInfo* info = file.index().find("transformer_blocks.0.attn1.to_q.weight");
  ZT_REQUIRE(info != nullptr);
  auto raw = file.tensor_bytes(*info);
  ZT_REQUIRE_OK(raw);

  // Decoded: the ggml product, exactly what formats/gguf's dequantizer gives.
  auto plain = source.linear(LinearSlot::Attn1Q);
  ZT_REQUIRE_OK(plain);
  ZT_CHECK_EQ(plain.value().out_features, 4u);
  ZT_CHECK_EQ(plain.value().in_features, 512u);
  ZT_CHECK_EQ(plain.value().rotation_group, 0u);
  std::vector<float> want(4 * 512);
  ZT_REQUIRE_OK(dequantize_q6_k(raw.value(), want));
  ZT_CHECK(plain.value().weight == want);
  ZT_REQUIRE_EQ(plain.value().bias.size(), 4u);
  ZT_CHECK_EQ(plain.value().bias[2], 3.5f);

  // Encoded to bf16: the same values, the one rounding.
  auto encoded = source.linear_encoded(LinearSlot::Attn1Q, DType::BF16);
  ZT_REQUIRE_OK(encoded);
  ZT_CHECK(encoded.value().storage == DType::BF16);
  std::vector<std::uint16_t> want_bf16(4 * 512);
  ZT_REQUIRE_OK(dequantize_q6_k_bf16(raw.value(), want_bf16));
  const auto bytes = encoded.value().weight_data();
  ZT_REQUIRE_EQ(bytes.size(), want_bf16.size() * 2);
  ZT_CHECK(std::memcmp(bytes.data(), want_bf16.data(), bytes.size()) == 0);
  ZT_CHECK(encoded.value().bias == plain.value().bias);

  // As stored: the blocks themselves, a view into the mapping, plus the bias.
  auto stored = source.linear_blockquant(LinearSlot::Attn1Q);
  ZT_REQUIRE_OK(stored);
  ZT_CHECK_EQ(stored.value().out_features, 4u);
  ZT_CHECK_EQ(stored.value().in_features, 512u);
  ZT_REQUIRE_EQ(stored.value().blocks.size(), raw.value().size());
  ZT_CHECK(std::memcmp(stored.value().blocks.data(), raw.value().data(), raw.value().size()) == 0);
  ZT_CHECK(stored.value().bias == plain.value().bias);
}

ZT_TEST(gguf_weights, float_layers_vectors_and_the_audio_prefix) {
  GgufFile file = open_synthetic();
  GgufBlockSource source(file, 0);

  auto ff = source.linear(LinearSlot::FfOut);
  ZT_REQUIRE_OK(ff);
  ZT_CHECK_EQ(ff.value().out_features, 2u);
  ZT_CHECK_EQ(ff.value().in_features, 256u);
  ZT_REQUIRE_EQ(ff.value().weight.size(), 512u);
  ZT_CHECK_EQ(ff.value().weight[0], 0.5f);
  ZT_CHECK_EQ(ff.value().weight[1], -1.5f);
  ZT_CHECK_EQ(ff.value().weight[2], 2.0f);
  ZT_CHECK(ff.value().bias.empty());  // the video feed-forward of this model has none

  // A float layer has no Q6_K blocks to hand a device.
  ZT_CHECK_ERR(source.linear_blockquant(LinearSlot::FfOut), Errc::Unsupported);

  auto table = source.vector(VectorSlot::ScaleShiftTable);
  ZT_REQUIRE_OK(table);
  ZT_REQUIRE_EQ(table.value().size(), 8u);
  ZT_CHECK_EQ(table.value()[7], 8.0f);

  GgufBlockSource audio(file, 0, Stream::Audio);
  auto audio_ff = audio.linear(LinearSlot::FfOut);
  ZT_REQUIRE_OK(audio_ff);
  ZT_CHECK_EQ(audio_ff.value().out_features, 3u);
  ZT_CHECK_EQ(audio_ff.value().weight[0], 9.0f);
}

ZT_TEST(gguf_weights, cross_and_model_sources_read_the_same_file) {
  std::vector<float> patchify(512, 0.0f);
  patchify[0] = 4.0f;
  std::vector<float> cross_head(1024, 0.0f);
  cross_head[0] = 5.0f;
  const auto path = zt::scratch_dir() / "synthetic_joint.gguf";
  zt::write_file(path, build_gguf({
                           {"transformer_blocks.0.audio_to_video_attn.to_q.weight", 14, {512, 4}, q6k_data(4, 512, 21)},
                           {"transformer_blocks.0.audio_to_video_attn.q_norm.weight", 0, {16}, f32_data(std::vector<float>(16, 1.0f))},
                           {"transformer_blocks.0.scale_shift_table_a2v_ca_video", 1, {8}, f16_data({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f})},
                           {"patchify_proj.weight", 1, {128, 4}, f16_data(patchify)},
                           {"scale_shift_table", 0, {8}, f32_data({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f})},
                           {"av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1.weight", 0, {256, 4}, f32_data(cross_head)},
                       }));
  auto opened = GgufFile::open(path);
  ZT_REQUIRE_OK(opened);
  GgufFile& file = opened.value();

  GgufCrossSource cross(file, 0);
  auto q = cross.linear(CrossDirection::AudioToVideo, CrossLinearSlot::Query);
  ZT_REQUIRE_OK(q);
  ZT_CHECK_EQ(q.value().out_features, 4u);
  ZT_CHECK_EQ(q.value().in_features, 512u);
  auto stored = cross.linear_blockquant(CrossDirection::AudioToVideo, CrossLinearSlot::Query);
  ZT_REQUIRE_OK(stored);
  ZT_CHECK_EQ(stored.value().blocks.size(), 4u * 2u * 210u);
  auto norm = cross.vector(CrossDirection::AudioToVideo, CrossVectorSlot::QueryNorm);
  ZT_REQUIRE_OK(norm);
  ZT_CHECK_EQ(norm.value().size(), 16u);
  auto table = cross.table(Stream::Video);
  ZT_REQUIRE_OK(table);
  ZT_CHECK_EQ(table.value()[3], 4.0f);

  GgufJointSource joint(file);
  auto head = joint.cross_head_linear(Stream::Video, CrossHeadLinear::ScaleShiftEmbed1);
  ZT_REQUIRE_OK(head);
  ZT_CHECK_EQ(head.value().out_features, 4u);
  ZT_CHECK_EQ(head.value().weight[0], 5.0f);
  auto cross_block = joint.cross_block(0);
  ZT_REQUIRE_OK(cross_block);
  auto patchify_layer = joint.stream(Stream::Video).head_linear(HeadLinear::Patchify);
  ZT_REQUIRE_OK(patchify_layer);
  ZT_CHECK_EQ(patchify_layer.value().out_features, 4u);
  ZT_CHECK_EQ(patchify_layer.value().in_features, 128u);
  ZT_CHECK_EQ(patchify_layer.value().weight[0], 4.0f);
  auto output_table = joint.stream(Stream::Video).output_table();
  ZT_REQUIRE_OK(output_table);
  ZT_CHECK_EQ(output_table.value()[7], 8.0f);
  auto block = joint.stream(Stream::Video).block(0);
  ZT_REQUIRE_OK(block);
}

ZT_TEST(gguf_weights_real, the_uncensored_file_through_the_sources) {
  std::filesystem::path path;
  if (const char* env = std::getenv("ZETHUS_GGUF_UNCENSORED")) {
    path = env;
  } else {
#ifdef ZETHUS_REPO_ROOT_DIR
    path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts/ltx_video/ltx_2_5/ltx25_uncensored_v1.1-Q6_K.gguf";
#else
    path = "ckpts/ltx_video/ltx_2_5/ltx25_uncensored_v1.1-Q6_K.gguf";
#endif
  }
  if (!std::filesystem::exists(path)) ZT_SKIP("the uncensored GGUF is not at " + path_to_utf8(path));
  auto opened = GgufFile::open(path);
  ZT_REQUIRE_OK(opened);
  GgufFile& file = opened.value();

  // The last block's self-attention projection, as blocks for the device: 4096 x 4096 of Q6_K.
  GgufBlockSource last(file, 47);
  auto stored = last.linear_blockquant(LinearSlot::Attn1Q);
  ZT_REQUIRE_OK(stored);
  ZT_CHECK_EQ(stored.value().out_features, 4096u);
  ZT_CHECK_EQ(stored.value().in_features, 4096u);
  ZT_CHECK_EQ(stored.value().blocks.size(), 4096ull * 16ull * 210ull);

  GgufJointSource joint(file);
  auto cross_block = joint.cross_block(0);
  ZT_REQUIRE_OK(cross_block);
  auto cross_q = cross_block.value()->linear_blockquant(CrossDirection::AudioToVideo, CrossLinearSlot::Query);
  ZT_REQUIRE_OK(cross_q);
  ZT_CHECK_EQ(cross_q.value().out_features, 2048u);   // the cross inner width
  ZT_CHECK_EQ(cross_q.value().in_features, 4096u);    // the query side of a2v is the video stream

  auto patchify = joint.stream(Stream::Video).head_linear(HeadLinear::Patchify);
  ZT_REQUIRE_OK(patchify);
  ZT_CHECK_EQ(patchify.value().out_features, 4096u);
  ZT_CHECK_EQ(patchify.value().in_features, 128u);
}

ZT_TEST(gguf_weights, refusals_name_the_tensor) {
  GgufFile file = open_synthetic();
  GgufBlockSource missing(file, 7);
  ZT_CHECK_ERR_MSG(missing.linear(LinearSlot::Attn1Q), Errc::NotFound, "transformer_blocks.7.attn1.to_q.weight");
  ZT_CHECK_ERR_MSG(missing.vector(VectorSlot::ScaleShiftTable), Errc::NotFound, "scale_shift_table");
  GgufBlockSource source(file, 0);
  ZT_CHECK_ERR(source.linear_encoded(LinearSlot::Attn1Q, DType::I8), Errc::Unsupported);
}

// Z-351b: a layer's decode asks the cancel named to the thread (ltx25_weight_load.hpp's ScopedDecodeCancel) between slices of `weight_block_elements()` weights, in all three
// forms of a Q6_K layer, and the bytes out are those of the one call. [8, 1024] is 32 blocks; at a slice of 512 weights that is 16 slices and 15 asks (none before the first).
ZT_TEST(gguf_weights, a_q6_k_layers_decode_asks_the_cancel_between_slices_and_gives_the_bytes_of_the_one_call) {
  using zethus::ltx25::vae_test::ScopedEnv;
  const auto path = zt::scratch_dir() / "z351b_layer.gguf";
  zt::write_file(path, build_gguf({{"layer.weight", 14, {1024, 8}, q6k_data(8, 1024, 5)}}));
  auto opened = GgufFile::open(path);
  ZT_REQUIRE_OK(opened);
  GgufFile file = std::move(opened).value();
  const ScopedEnv slice("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS", "512");

  // nothing in scope: the one call, no ask
  auto whole_plain = read_linear_gguf(file, "layer");
  auto whole_bf16 = read_linear_encoded_gguf(file, "layer", DType::BF16);
  auto whole_f16 = read_linear_encoded_gguf(file, "layer", DType::F16);
  auto whole_f32 = read_linear_encoded_gguf(file, "layer", DType::F32);
  ZT_REQUIRE_OK(whole_plain);
  ZT_REQUIRE_OK(whole_bf16);
  ZT_REQUIRE_OK(whole_f16);
  ZT_REQUIRE_OK(whole_f32);

  int asks = 0;
  std::string site_seen;
  int yes_at = 0;  // the ask that says yes (0: never)
  const std::function<bool()> cancel = [&] {
    ++asks;
    site_seen = host::current_poll_site;
    return yes_at > 0 && asks >= yes_at;
  };
  {
    const detail::ScopedDecodeCancel scope(&cancel, "while the test's layer decodes");
    auto plain = read_linear_gguf(file, "layer");
    ZT_REQUIRE_OK(plain);
    ZT_CHECK(plain.value().weight == whole_plain.value().weight);
    ZT_CHECK_EQ(asks, 15);
    ZT_CHECK_EQ(site_seen, std::string("while the test's layer decodes"));

    asks = 0;
    auto bf16 = read_linear_encoded_gguf(file, "layer", DType::BF16);
    ZT_REQUIRE_OK(bf16);
    ZT_CHECK_EQ(bf16.value().weight_bytes, whole_bf16.value().weight_bytes);
    ZT_CHECK(std::memcmp(bf16.value().weight.get(), whole_bf16.value().weight.get(), static_cast<std::size_t>(bf16.value().weight_bytes)) == 0);
    ZT_CHECK_EQ(asks, 15);

    asks = 0;
    auto f16 = read_linear_encoded_gguf(file, "layer", DType::F16);
    ZT_REQUIRE_OK(f16);
    ZT_CHECK(std::memcmp(f16.value().weight.get(), whole_f16.value().weight.get(), static_cast<std::size_t>(f16.value().weight_bytes)) == 0);
    ZT_CHECK_EQ(asks, 15);

    asks = 0;
    auto f32 = read_linear_encoded_gguf(file, "layer", DType::F32);
    ZT_REQUIRE_OK(f32);
    ZT_CHECK(std::memcmp(f32.value().weight.get(), whole_f32.value().weight.get(), static_cast<std::size_t>(f32.value().weight_bytes)) == 0);
    ZT_CHECK_EQ(asks, 15);

    // a yes at the third ask ends the read there, as the job's cancel, with nothing returned
    asks = 0;
    yes_at = 3;
    auto stopped = read_linear_gguf(file, "layer");
    ZT_REQUIRE(!stopped.ok());
    ZT_CHECK(stopped.error().code == Errc::Cancelled);
    ZT_CHECK_EQ(asks, 3);
  }
  // the scope is given back: nothing in scope again, no ask
  asks = 0;
  auto again = read_linear_gguf(file, "layer");
  ZT_REQUIRE_OK(again);
  ZT_CHECK(again.value().weight == whole_plain.value().weight);
  ZT_CHECK_EQ(asks, 0);
}