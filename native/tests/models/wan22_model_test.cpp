#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "wan22_model_golden.hpp"
#include "zethus/models/wan22_model.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace wan = zethus::models::wan22;

namespace {

constexpr std::uint32_t kDim = 256, kFfn = 512;

std::vector<float> gen(std::size_t size, std::int64_t offset) {
  std::vector<float> values(size);
  for (std::size_t i = 0; i < size; ++i)
    values[i] = static_cast<float>((static_cast<std::int64_t>(i) * 37 + offset * 101) % 200 - 100) / 1000.0f;
  return values;
}

std::vector<float> norm_weight(std::int64_t offset) {
  auto values = gen(kDim, offset);
  for (float& value : values) value += 1.0f;
  return values;
}

wan::LinearWeights lin(std::uint32_t out, std::uint32_t in, std::int64_t woff, std::int64_t boff) {
  wan::LinearWeights weights;
  weights.out = out;
  weights.in = in;
  weights.weight = gen(static_cast<std::size_t>(out) * in, woff);
  weights.bias = gen(out, boff);
  return weights;
}

wan::BlockWeights block_weights() {
  wan::BlockWeights weights;
  weights.self_q = lin(kDim, kDim, 1, 2);
  weights.self_k = lin(kDim, kDim, 3, 4);
  weights.self_v = lin(kDim, kDim, 5, 6);
  weights.self_o = lin(kDim, kDim, 7, 8);
  weights.self_norm_q.weight = norm_weight(9);
  weights.self_norm_k.weight = norm_weight(10);
  weights.norm3.weight = norm_weight(11);
  weights.norm3.bias = gen(kDim, 12);
  weights.cross_q = lin(kDim, kDim, 13, 14);
  weights.cross_k = lin(kDim, kDim, 15, 16);
  weights.cross_v = lin(kDim, kDim, 17, 18);
  weights.cross_o = lin(kDim, kDim, 19, 20);
  weights.cross_norm_q.weight = norm_weight(21);
  weights.cross_norm_k.weight = norm_weight(22);
  weights.ffn_up = lin(kFfn, kDim, 23, 24);
  weights.ffn_down = lin(kDim, kFfn, 25, 26);
  weights.modulation = gen(kDim * 6, 27);
  return weights;
}

wan::ModelWeights model_weights() {
  wan::ModelWeights weights;
  weights.patch = lin(kDim, 144, 31, 32);
  weights.time_in = lin(kDim, 8, 33, 34);
  weights.time_out = lin(kDim, kDim, 35, 36);
  weights.time_projection = lin(kDim * 6, kDim, 37, 38);
  weights.text_in = lin(kDim, 8, 39, 40);
  weights.text_out = lin(kDim, kDim, 41, 42);
  weights.head = lin(64, kDim, 43, 44);
  weights.head_modulation = gen(kDim * 2, 45);
  return weights;
}

wan::ModelConfig config() {
  wan::ModelConfig cfg;
  cfg.block.dim = kDim;
  cfg.block.ffn_dim = kFfn;
  cfg.block.num_heads = 2;
  cfg.frequency_dim = 8;
  cfg.text_dim = 8;
  cfg.text_tokens = 5;
  cfg.blocks = 2;
  return cfg;
}

double relative_l2(std::span<const float> actual, std::span<const float> expected) {
  if (actual.size() != expected.size()) return std::numeric_limits<double>::infinity();
  double squared_error = 0, squared_reference = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double difference = static_cast<double>(actual[i]) - expected[i];
    squared_error += difference * difference;
    squared_reference += static_cast<double>(expected[i]) * expected[i];
  }
  return std::sqrt(squared_error / squared_reference);
}

wan::ModelBlockFn identity_block() {
  return [](std::uint32_t, const auto&, auto hidden, auto, auto, auto output) -> Status {
    std::copy(hidden.begin(), hidden.end(), output.begin());
    return {};
  };
}

}  // namespace

ZT_TEST(wan22_model, full_conditioning_blocks_and_head_match_independent_cpu_torch) {
  const auto cfg = config();
  const auto weights = model_weights();
  const auto transformer = block_weights();
  for (const auto& golden : wan22_model_golden::cases) {
    const wan::ModelGrid grid{golden.grid[0], golden.grid[1], golden.grid[2]};
    const auto input = gen(static_cast<std::size_t>(36) * grid.frames * grid.height * grid.width, 47);
    const auto text = gen(24, 48);
    const auto sinusoid = wan::timestep_embedding(cfg.frequency_dim, golden.timestep);
    ZT_REQUIRE_OK(sinusoid);
    for (std::size_t i = 0; i < sinusoid->size(); ++i) ZT_CHECK_NEAR((*sinusoid)[i], golden.sinusoid[i], 1e-6);
    std::uint32_t calls = 0;
    wan::ModelBlockFn block = [&](std::uint32_t index, const auto& patches, auto hidden, auto modulation, auto context, auto output) -> Status {
      ZT_CHECK_EQ(index, calls++);
      ZT_CHECK_EQ(patches.frames, grid.frames);
      ZT_CHECK_EQ(patches.height, grid.height / 2);
      ZT_CHECK_EQ(patches.width, grid.width / 2);
      ZT_CHECK_EQ(modulation.size(), kDim * 6);
      ZT_CHECK_EQ(context.size(), kDim * cfg.text_tokens);
      ZT_CHECK(relative_l2(modulation, golden.modulation) < 1e-5);
      ZT_CHECK(relative_l2(context, golden.context) < 1e-5);
      ZT_CHECK(std::any_of(context.begin() + 3 * kDim, context.end(), [](float v) { return v != 0; }));
      return wan::block_forward(transformer, cfg.block, hidden.data(), modulation.data(), context.data(),
                                cfg.text_tokens, patches.frames, patches.height, patches.width, output.data());
    };
    const auto output = wan::model_forward(cfg, weights, grid, golden.timestep, input, text, block);
    ZT_REQUIRE_OK(output);
    ZT_CHECK_EQ(calls, cfg.blocks);
    const double error = relative_l2(*output, golden.output);
    ZT_CHECK_NEAR(error, 0.0, 1e-4);
  }
}

ZT_TEST(wan22_model, conditioning_is_channel_major_noisy_then_four_masks_then_image) {
  const wan::ModelGrid grid{2, 2, 2};
  const std::vector<float> noisy(16 * 8, 1), mask(4 * 8, 2), image(16 * 8, 3);
  const auto input = wan::i2v_input(grid, noisy, mask, image);
  ZT_REQUIRE_OK(input);
  ZT_REQUIRE_EQ(input->size(), 36 * 8);
  ZT_CHECK(std::equal(noisy.begin(), noisy.end(), input->begin()));
  ZT_CHECK(std::equal(mask.begin(), mask.end(), input->begin() + noisy.size()));
  ZT_CHECK(std::equal(image.begin(), image.end(), input->begin() + noisy.size() + mask.size()));
  ZT_CHECK_ERR(wan::i2v_input(grid, noisy, noisy, image), Errc::InvalidArgument);
}

ZT_TEST(wan22_model, patch_input_is_channel_first_and_output_is_patch_first_channel_fastest) {
  const wan::ModelGrid grid{2, 2, 4};
  std::vector<float> input(36 * 16);
  for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<float>(i);
  wan::LinearWeights patch;
  patch.in = 144;
  patch.out = 144;
  patch.weight.assign(144 * 144, 0);
  patch.bias.assign(144, 0);
  for (std::size_t i = 0; i < 144; ++i) patch.weight[i * 144 + i] = 1;
  const auto packed = wan::patch_embedding(grid, patch, input);
  ZT_REQUIRE_OK(packed);
  std::vector<float> head(4 * 64);
  for (std::uint32_t frame = 0; frame < 2; ++frame) {
    for (std::uint32_t x = 0; x < 2; ++x) {
      const auto row = frame * 2 + x;
      for (std::uint32_t channel = 0; channel < 36; ++channel) {
        for (std::uint32_t dy = 0; dy < 2; ++dy) {
          for (std::uint32_t dx = 0; dx < 2; ++dx) {
            const auto source = ((channel * 2 + frame) * 2 + dy) * 4 + x * 2 + dx;
            ZT_CHECK_EQ((*packed)[row * 144 + channel * 4 + dy * 2 + dx], input[source]);
            if (channel < 16) head[row * 64 + (dy * 2 + dx) * 16 + channel] = input[source];
          }
        }
      }
    }
  }
  const auto unpacked = wan::unpatchify(grid, head);
  ZT_REQUIRE_OK(unpacked);
  ZT_CHECK(std::equal(unpacked->begin(), unpacked->end(), input.begin()));
}

ZT_TEST(wan22_model, cancellation_at_every_boundary_returns_no_output_and_keeps_inputs) {
  const auto cfg = config();
  const auto weights = model_weights();
  const wan::ModelGrid grid{1, 2, 2};
  const auto input = gen(144, 47), text = gen(24, 48);
  for (std::uint32_t boundary = 1; boundary <= 5; ++boundary) {
    std::uint32_t polls = 0, calls = 0;
    wan::ModelBlockFn block = [&](std::uint32_t, const auto&, auto hidden, auto, auto, auto output) -> Status {
      ++calls;
      std::copy(hidden.begin(), hidden.end(), output.begin());
      return {};
    };
    const auto result = wan::model_forward(cfg, weights, grid, 900, input, text, block, [&]() { return ++polls == boundary; });
    ZT_CHECK_ERR(result, Errc::Cancelled);
    ZT_CHECK_EQ(calls, std::min(boundary > 1 ? boundary - 2 : 0u, cfg.blocks));
    ZT_CHECK(input == gen(144, 47));
  }
  ZT_REQUIRE_OK(wan::model_forward(cfg, weights, grid, 900, input, text, identity_block()));
}

ZT_TEST(wan22_model, block_failures_and_nonfinite_answers_propagate_without_a_latent) {
  const auto cfg = config();
  const auto weights = model_weights();
  const wan::ModelGrid grid{1, 2, 2};
  const auto input = gen(144, 47), text = gen(24, 48);
  wan::ModelBlockFn failure = [](std::uint32_t, const auto&, auto, auto, auto, auto) -> Status {
    return make_error(Errc::Device, "streamed block failed");
  };
  ZT_CHECK_ERR_MSG(wan::model_forward(cfg, weights, grid, 900, input, text, failure), Errc::Device, "streamed block failed");
  failure = [](std::uint32_t, const auto&, auto, auto, auto, auto output) -> Status {
    std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
    return {};
  };
  ZT_CHECK_ERR(wan::model_forward(cfg, weights, grid, 900, input, text, failure), Errc::Corrupt);
}

ZT_TEST(wan22_model, invalid_geometry_timestep_text_and_global_weights_are_refused) {
  auto cfg = config();
  auto weights = model_weights();
  const wan::ModelGrid grid{1, 2, 2};
  const auto input = gen(144, 47), text = gen(24, 48);
  auto block = identity_block();
  for (const auto& bad_grid : std::vector<wan::ModelGrid>{{0, 2, 2}, {1, 3, 2}, {1, 2, 1}, {0xffffffffu, 0xfffffffeu, 0xfffffffeu}})
    ZT_CHECK_ERR(wan::model_forward(cfg, weights, bad_grid, 900, input, text, block), Errc::InvalidArgument);
  for (std::int64_t timestep : {-1, 1001})
    ZT_CHECK_ERR(wan::model_forward(cfg, weights, grid, timestep, input, text, block), Errc::InvalidArgument);
  ZT_CHECK_ERR(wan::model_forward(cfg, weights, grid, 900, input, gen(41, 48), block), Errc::InvalidArgument);
  ZT_CHECK_ERR(wan::model_forward(cfg, weights, grid, 900, input, gen(7, 48), block), Errc::InvalidArgument);
  ZT_CHECK_ERR(wan::model_forward(cfg, weights, grid, 900, text, text, block), Errc::InvalidArgument);
  ZT_CHECK_ERR(wan::model_forward(cfg, weights, grid, 900, input, text, {}), Errc::InvalidArgument);
  cfg.frequency_dim = 7;
  ZT_CHECK_ERR(wan::model_forward(cfg, weights, grid, 900, input, text, block), Errc::InvalidArgument);
  cfg = config();
  weights.head.bias.clear();
  ZT_CHECK_ERR(wan::model_forward(cfg, weights, grid, 900, input, text, block), Errc::InvalidArgument);
  weights = model_weights();
  weights.head_modulation[0] = std::numeric_limits<float>::infinity();
  ZT_CHECK_ERR(wan::model_forward(cfg, weights, grid, 900, input, text, block), Errc::InvalidArgument);
}
