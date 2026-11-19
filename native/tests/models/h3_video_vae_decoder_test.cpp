// The MiniMax H3 video VAE's decode on the core (native/core/h3_video_vae_decoder) on the mock backend, against a float64 definition of the decoder
// that is written in this file and shares with the code under test only the Hadamard matrix of a ConvRot group (the LTX weight reader's, which has its
// own tests) and the two host modules that have their own golden tests against the engine: the tile layout and stitching, and the clip's windows and
// cross-fade (h3_video_vae_plan_test). The checkpoint is synthetic with the real one's names and layout (h3_video_vae_synthetic.hpp), at 128 wide.
//
// What is checked:
//   * a window of latents becomes the pixels the definition says, with float32 and with bfloat16 activations (and the fused attention);
//   * a window wider than a tile is decoded tile by tile and stitched; every tile pass is the definition's, and the stitch is the plan module's;
//   * a clip is its windows decoded and cross-faded, and how many windows share a sweep of the blocks changes nothing, bit for bit;
//   * the 8-bit conversion follows the engine's two roundings (the monotone map, the clamps, the one place where the two disagree);
//   * every refusal, and a cancel at the first poll and in the middle leave the decoder able to decode again.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <numbers>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "h3_reference.hpp"
#include "h3_video_vae_synthetic.hpp"
#include "zethus/core/h3_video_vae_decoder.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;
using namespace zethus::h3::vae;
using namespace zethus::h3::vae::synth;
using ref::Vec;

constexpr Style kStyle = Style::Gentle;

// Heads of 64 (the RoPE rotates 48 channels of each, 24 pairs, as the real decoder's does), two of them, a feed-forward of twice the width, two blocks.
VaeDims decoder_dims() {
  VaeDims d;
  d.hidden = 128;
  d.heads = 2;
  d.head_dim = 64;
  d.ffn = 256;
  d.layers = 2;
  d.rope_pairs = 24;
  return d;
}

std::vector<TensorSpec> checkpoint(const VaeDims& d, std::uint32_t layers) {
  std::vector<TensorSpec> all = edge_tensors(d, kStyle);
  for (std::uint32_t i = 0; i < layers; ++i) {
    std::vector<TensorSpec> block = block_tensors(d, i, 3U * d.heads * d.head_dim, kStyle);
    all.insert(all.end(), block.begin(), block.end());
  }
  return all;
}

// Latents that differ per cell and channel.
std::vector<float> make_cells(std::uint32_t frames, std::uint32_t rows, std::uint32_t cols, double phase = 0.0) {
  std::vector<float> v(static_cast<std::size_t>(frames) * rows * cols * kLatentChannels);
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<float>(1.2 * std::sin(0.61 * static_cast<double>(i) + 0.17 + phase) + 0.3 * std::cos(0.013 * static_cast<double>(i * i % 997)));
  return v;
}

// ------------------------------------------------------------------------------------------------------------- the float64 definition

ltx25::LinearWeights ck_layer(int seed, std::size_t rows, std::size_t cols) {
  ltx25::LinearWeights w;
  w.out_features = static_cast<std::uint32_t>(rows);
  w.in_features = static_cast<std::uint32_t>(cols);
  w.rotation_group = 16;
  w.weight.resize(rows * cols);
  w.bias.resize(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) w.weight[r * cols + c] = static_cast<float>(q_at(seed, r, c, kStyle)) * scale_at(seed, r, kStyle);
    w.bias[r] = bias_at(seed, r, kStyle);
  }
  return w;
}

Vec rms_rows(const Vec& x, std::size_t rows, std::size_t cols, const std::vector<float>& weight, double eps) {
  Vec out(x.size());
  for (std::size_t r = 0; r < rows; ++r) {
    double ms = 0.0;
    for (std::size_t i = 0; i < cols; ++i) ms += x[r * cols + i] * x[r * cols + i];
    const double inv = 1.0 / std::sqrt(ms / static_cast<double>(cols) + eps);
    for (std::size_t i = 0; i < cols; ++i) out[r * cols + i] = x[r * cols + i] * inv * (weight.empty() ? 1.0 : static_cast<double>(weight[i]));
  }
  return out;
}

// The decoder's tokens for one pass over a tile of F x R x C latent cells: [F * R * C, 3072] float64.
Vec definition_tokens(const VaeDims& d, const std::vector<float>& cells, std::uint32_t F, std::uint32_t R, std::uint32_t C, std::map<std::string, Vec>* stages = nullptr, Vec* x_in = nullptr) {
  const std::size_t D = d.hidden, H = d.heads, hd = d.head_dim, in = H * hd, FF = d.ffn, P = d.rope_pairs;
  const std::size_t V = static_cast<std::size_t>(F) * R * C, T = V + kExtraTokens;
  const double eps = static_cast<double>(d.norm_eps);

  // the embedder: denormalize, post_quant_conv, x_embedder, one after another
  const std::vector<float> ew = embed_weight_of(d, kStyle), pw = post_weight_of(kStyle), mean = latents_mean_of(), stdev = latents_std_of(), eb = ramp(D, 0.2F, 0.05F),
                           pb = ramp(24, -0.5F, 0.0625F), registers = registers_of(d, kStyle);
  Vec x(T * D, 0.0);
  for (std::size_t v = 0; v < V; ++v) {
    std::array<double, 24> denorm{}, conv{};
    for (std::size_t k = 0; k < 24; ++k) denorm[k] = static_cast<double>(cells[v * 24 + k]) * static_cast<double>(stdev[k]) + static_cast<double>(mean[k]);
    for (std::size_t j = 0; j < 24; ++j) {
      conv[j] = static_cast<double>(pb[j]);
      for (std::size_t k = 0; k < 24; ++k) conv[j] += static_cast<double>(pw[j * 24 + k]) * denorm[k];
    }
    for (std::size_t o = 0; o < D; ++o) {
      double acc = static_cast<double>(eb[o]);
      for (std::size_t j = 0; j < 24; ++j) acc += static_cast<double>(ew[o * 24 + j]) * conv[j];
      x[v * D + o] = acc;
    }
  }
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t o = 0; o < D; ++o) x[(V + i) * D + o] = static_cast<double>(registers[i * D + o]);
  }  // the last row is the zero token

  if (x_in != nullptr) *x_in = x;
  // the angles: three axes of eight bands, the five extra tokens at position 0
  Vec cosv(T * P, 1.0), sinv(T * P, 0.0);
  for (std::uint32_t f = 0; f < F; ++f) {
    for (std::uint32_t r = 0; r < R; ++r) {
      for (std::uint32_t c = 0; c < C; ++c) {
        const std::size_t v = (static_cast<std::size_t>(f) * R + r) * C + c;
        const std::array<double, 3> pos{2.0 * ((f + 0.5) / F) - 1.0, 2.0 * ((r + 0.5) / R) - 1.0, 2.0 * ((c + 0.5) / C) - 1.0};
        for (std::size_t axis = 0; axis < 3; ++axis) {
          for (std::size_t band = 0; band < 8; ++band) {
            const double angle = 2.0 * std::numbers::pi * pos[axis] * std::pow(100.0, -static_cast<double>(band) / 8.0);
            cosv[v * P + axis * 8 + band] = std::cos(angle);
            sinv[v * P + axis * 8 + band] = std::sin(angle);
          }
        }
      }
    }
  }

  for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
    const int base = 10 * static_cast<int>(layer);
    const Vec n1 = rms_rows(x, T, D, norm1_of(d), eps);
    if (stages != nullptr && layer == 0) (*stages)["n1"] = n1;
    const Vec qkv = ref::linear_ref(ck_layer(base + 1, 3 * in, D), n1, T);  // the checkpoint's rows: head, q/k/v, channel
    Vec q(T * in), k(T * in), v(T * in);
    for (std::size_t t = 0; t < T; ++t) {
      for (std::size_t h = 0; h < H; ++h) {
        for (std::size_t i = 0; i < hd; ++i) {
          q[t * in + h * hd + i] = qkv[t * 3 * in + (h * 3 + 0) * hd + i];
          k[t * in + h * hd + i] = qkv[t * 3 * in + (h * 3 + 1) * hd + i];
          v[t * in + h * hd + i] = qkv[t * 3 * in + (h * 3 + 2) * hd + i];
        }
      }
    }
    if (stages != nullptr && layer == 0) {
      Vec joined(T * 3 * in);
      for (std::size_t t = 0; t < T; ++t) {
        std::copy_n(q.data() + t * in, in, joined.data() + t * 3 * in);
        std::copy_n(k.data() + t * in, in, joined.data() + t * 3 * in + in);
        std::copy_n(v.data() + t * in, in, joined.data() + t * 3 * in + 2 * in);
      }
      (*stages)["qkv"] = joined;
    }
    for (Vec* m : {&q, &k}) {  // the per-head RMS norm, no weight
      for (std::size_t t = 0; t < T; ++t) {
        for (std::size_t h = 0; h < H; ++h) {
          double* row = m->data() + t * in + h * hd;
          double ms = 0.0;
          for (std::size_t i = 0; i < hd; ++i) ms += row[i] * row[i];
          const double inv = 1.0 / std::sqrt(ms / static_cast<double>(hd) + eps);
          for (std::size_t i = 0; i < hd; ++i) row[i] *= inv;
        }
      }
    }
    if (stages != nullptr && layer == 0) {
      (*stages)["qn"] = q;
      (*stages)["kn"] = k;
    }
    for (Vec* m : {&q, &k}) {  // RoPE over the first 2 * P channels of a head: channel i against channel i + P
      for (std::size_t t = 0; t < T; ++t) {
        for (std::size_t h = 0; h < H; ++h) {
          double* row = m->data() + t * in + h * hd;
          for (std::size_t i = 0; i < P; ++i) {
            const double a = row[i], b = row[i + P], cs = cosv[t * P + i], sn = sinv[t * P + i];
            row[i] = a * cs - b * sn;
            row[i + P] = b * cs + a * sn;
          }
        }
      }
    }
    if (stages != nullptr && layer == 0) {
      (*stages)["qr"] = q;
      (*stages)["kr"] = k;
    }
    Vec core(T * in, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    for (std::size_t h = 0; h < H; ++h) {
      for (std::size_t tq = 0; tq < T; ++tq) {
        Vec p(T);
        double peak = -1e300;
        for (std::size_t tk = 0; tk < T; ++tk) {
          double acc = 0.0;
          for (std::size_t i = 0; i < hd; ++i) acc += q[tq * in + h * hd + i] * k[tk * in + h * hd + i];
          p[tk] = acc * scale;
          peak = std::max(peak, p[tk]);
        }
        double sum = 0.0;
        for (std::size_t tk = 0; tk < T; ++tk) sum += (p[tk] = std::exp(p[tk] - peak));
        for (std::size_t i = 0; i < hd; ++i) {
          double acc = 0.0;
          for (std::size_t tk = 0; tk < T; ++tk) acc += p[tk] / sum * v[tk * in + h * hd + i];
          core[tq * in + h * hd + i] = acc;
        }
      }
    }
    const Vec attn = ref::linear_ref(ck_layer(base + 2, D, in), core, T);
    const std::vector<float> s1 = scale1_of(d, layer, kStyle), s2 = scale2_of(d, layer, kStyle);
    for (std::size_t t = 0; t < T; ++t) {
      for (std::size_t i = 0; i < D; ++i) x[t * D + i] += attn[t * D + i] * static_cast<double>(s1[i]);
    }
    const Vec n2 = rms_rows(x, T, D, norm2_of(d), eps);
    const Vec fc1 = ref::linear_ref(ck_layer(base + 3, 2 * FF, D), n2, T);
    if (stages != nullptr && layer == 0) {
      (*stages)["core"] = core;
      (*stages)["attn_out"] = attn;
      (*stages)["x1"] = x;
      (*stages)["n2"] = n2;
      (*stages)["fc1"] = fc1;
    }
    Vec act(T * FF);
    for (std::size_t t = 0; t < T; ++t) {
      for (std::size_t j = 0; j < FF; ++j) act[t * FF + j] = ref::silu_of(fc1[t * 2 * FF + j]) * fc1[t * 2 * FF + FF + j];
    }
    const Vec mlp = ref::linear_ref(ck_layer(base + 4, D, FF), act, T);
    for (std::size_t t = 0; t < T; ++t) {
      for (std::size_t i = 0; i < D; ++i) x[t * D + i] += mlp[t * D + i] * static_cast<double>(s2[i]);
    }
    if (stages != nullptr && layer == 0) {
      (*stages)["act"] = act;
      (*stages)["mlp_out"] = mlp;
      (*stages)["out"] = x;
    }
  }

  // the final LayerNorm over the voxels and the head
  const std::vector<float> nw = ramp(D, 0.9F, 0.01F), nb = ramp(D, -0.05F, 0.004F), hw = proj_weight_of(d, kStyle), hb = ramp(d.patch_values(), 0.0F, 0.001F);
  Vec tokens(V * d.patch_values());
  for (std::size_t t = 0; t < V; ++t) {
    double mu = 0.0;
    for (std::size_t i = 0; i < D; ++i) mu += x[t * D + i];
    mu /= static_cast<double>(D);
    double var = 0.0;
    for (std::size_t i = 0; i < D; ++i) var += (x[t * D + i] - mu) * (x[t * D + i] - mu);
    var /= static_cast<double>(D);
    Vec normed(D);
    for (std::size_t i = 0; i < D; ++i) normed[i] = (x[t * D + i] - mu) / std::sqrt(var + eps) * static_cast<double>(nw[i]) + static_cast<double>(nb[i]);
    for (std::size_t o = 0; o < d.patch_values(); ++o) {
      double acc = static_cast<double>(hb[o]);
      for (std::size_t i = 0; i < D; ++i) acc += normed[i] * static_cast<double>(hw[o * D + i]);
      tokens[t * d.patch_values() + o] = acc;
    }
  }
  return tokens;
}

// Tokens to pixels: token (f, h, w) value ((c * 4 + pt) * 16 + ph) * 16 + pw is channel c of pixel (4 f + pt, 16 h + ph, 16 w + pw).
Pixels definition_pixels(const Vec& tokens, std::uint32_t F, std::uint32_t R, std::uint32_t C) {
  Pixels out;
  out.frames = F * 4;
  out.height = R * 16;
  out.width = C * 16;
  out.data.assign(static_cast<std::size_t>(out.frames) * out.frame_floats(), 0.0F);
  for (std::uint32_t f = 0; f < F; ++f) {
    for (std::uint32_t r = 0; r < R; ++r) {
      for (std::uint32_t c = 0; c < C; ++c) {
        const std::size_t token = (static_cast<std::size_t>(f) * R + r) * C + c;
        for (std::uint32_t ch = 0; ch < 3; ++ch) {
          for (std::uint32_t pt = 0; pt < 4; ++pt) {
            for (std::uint32_t ph = 0; ph < 16; ++ph) {
              for (std::uint32_t pw = 0; pw < 16; ++pw) {
                const std::size_t value = ((static_cast<std::size_t>(ch) * 4 + pt) * 16 + ph) * 16 + pw;
                out.data[out.index(f * 4 + pt, r * 16 + ph, c * 16 + pw) + ch] = static_cast<float>(tokens[token * 3072 + value]);
              }
            }
          }
        }
      }
    }
  }
  return out;
}

// A window of F x R x C cells the way the decoder is meant to decode it: the tiles of the plan module's layout, each its own pass, then stitched.
Pixels definition_window(const VaeDims& d, const std::vector<float>& cells, std::uint32_t F, std::uint32_t R, std::uint32_t C) {
  Result<TileSplit> rows = split_tiles(R * 16, kTileEdge, kTileMinOverlap);
  Result<TileSplit> cols = split_tiles(C * 16, kTileEdge, kTileMinOverlap);
  ZT_REQUIRE_OK(rows);
  ZT_REQUIRE_OK(cols);
  std::vector<Pixels> tiles;
  for (std::size_t tr = 0; tr < rows.value().starts.size(); ++tr) {
    for (std::size_t tc = 0; tc < cols.value().starts.size(); ++tc) {
      const std::uint32_t r0 = rows.value().starts[tr] / 16, c0 = cols.value().starts[tc] / 16, tr_cells = rows.value().sizes[tr] / 16, tc_cells = cols.value().sizes[tc] / 16;
      std::vector<float> sub;
      for (std::uint32_t f = 0; f < F; ++f) {
        for (std::uint32_t r = 0; r < tr_cells; ++r) {
          for (std::uint32_t c = 0; c < tc_cells; ++c) {
            const std::size_t cell = (static_cast<std::size_t>(f) * R + r0 + r) * C + c0 + c;
            sub.insert(sub.end(), cells.begin() + static_cast<std::ptrdiff_t>(cell * 24), cells.begin() + static_cast<std::ptrdiff_t>(cell * 24 + 24));
          }
        }
      }
      tiles.push_back(definition_pixels(definition_tokens(d, sub, F, tr_cells, tc_cells), F, tr_cells, tc_cells));
    }
  }
  Result<Pixels> stitched = stitch_tiles(tiles, rows.value(), cols.value());
  ZT_REQUIRE_OK(stitched);
  return std::move(stitched).value();
}

double rel_l2_of(const Pixels& got, const Pixels& want) {
  ZT_REQUIRE_EQ(got.frames, want.frames);
  ZT_REQUIRE_EQ(got.height, want.height);
  ZT_REQUIRE_EQ(got.width, want.width);
  return ref::rel_l2(got.data, ref::to_double(want.data));
}

struct Rig {
  VaeDims dims{decoder_dims()};
  SafetensorsFile file;
  host::Context ctx;
  Rig(const std::string& name, std::uint32_t layers) : file(open_file(name, checkpoint(decoder_dims(), layers))), ctx(ref::mock_context()) { dims.layers = layers; }
};

VideoVaeDecoder make_decoder(Rig& rig, DType act, DecoderOptions options = {}) {
  Result<VideoVaeDecoder> decoder = VideoVaeDecoder::create(rig.ctx, rig.dims, act, rig.file, std::move(options));
  ZT_REQUIRE_OK(decoder);
  return std::move(decoder).value();
}

// ---------------------------------------------------------------------------------------------------------------------------- tests

ZT_TEST(h3_video_vae_decoder, a_window_is_the_float64_decode_with_float32_activations) {
  Rig rig("vae_dec_a.safetensors", 2);
  DecoderOptions options;
  options.attention = DecoderOptions::AttentionMode::Dense;
  VideoVaeDecoder decoder = make_decoder(rig, DType::F32, options);
  const std::vector<float> cells = make_cells(2, 2, 3);
  Result<Pixels> got = decoder.decode_window(cells, 2, 2, 3);
  ZT_REQUIRE_OK(got);
  const Pixels want = definition_window(rig.dims, cells, 2, 2, 3);
  ZT_CHECK_EQ(got.value().frames, 8U);
  ZT_CHECK_EQ(got.value().height, 32U);
  ZT_CHECK_EQ(got.value().width, 48U);
  const double err = rel_l2_of(got.value(), want);
  std::printf("  float32 window rel_l2 %.3e\n", err);
  ZT_CHECK(err < 1e-4);
  // the pixels are not a constant or a ramp: the definition itself varies across the window
  float lo = want.data[0], hi = want.data[0];
  for (const float v : want.data) {
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  ZT_CHECK(hi - lo > 1.0F);
  ZT_CHECK_EQ(decoder.timings().passes, 1U);
  ZT_CHECK_EQ(decoder.timings().windows, 1U);
}

ZT_TEST(h3_video_vae_decoder, a_window_is_the_float64_decode_with_bfloat16_activations) {
  Rig rig("vae_dec_b.safetensors", 2);
  const std::vector<float> cells = make_cells(2, 2, 3, 0.4);
  const Pixels want = definition_window(rig.dims, cells, 2, 2, 3);
  // Auto is the fused attention on heads of 64 channels where the backend has it (ABI 1.17: the mock does), the dense one elsewhere; both hold the bound
  std::optional<Pixels> by_mode[3];
  int at = 0;
  for (const DecoderOptions::AttentionMode mode :
       {DecoderOptions::AttentionMode::Dense, DecoderOptions::AttentionMode::Flash, DecoderOptions::AttentionMode::Auto}) {
    DecoderOptions options;
    options.attention = mode;
    VideoVaeDecoder decoder = make_decoder(rig, DType::BF16, options);
    // what the decoder says it runs: Auto resolved to the fused attention (the mock has it), the others as asked, never Auto itself
    ZT_CHECK(decoder.effective().attention == (mode == DecoderOptions::AttentionMode::Dense ? DecoderOptions::AttentionMode::Dense : DecoderOptions::AttentionMode::Flash));
    ZT_CHECK(decoder.effective().activation == DType::BF16);
    ZT_CHECK(decoder.effective().linear == DecoderOptions::Linear::W8A16);
    Result<Pixels> got = decoder.decode_window(cells, 2, 2, 3);
    ZT_REQUIRE_OK(got);
    const double err = rel_l2_of(got.value(), want);
    std::printf("  bfloat16 window (%s) rel_l2 %.3e\n",
                mode == DecoderOptions::AttentionMode::Dense ? "dense" : (mode == DecoderOptions::AttentionMode::Flash ? "flash" : "auto"), err);
    ZT_CHECK(err < 1.5e-2);
    by_mode[at++] = std::move(got).value();
  }
  // Auto took the fused operation (the same bytes as asking for it), which is not the dense chain's bytes: its probabilities are rounded where the chain's are
  ZT_CHECK_EQ(rel_l2_of(*by_mode[2], *by_mode[1]), 0.0);
  ZT_CHECK(rel_l2_of(*by_mode[0], *by_mode[1]) > 0.0);
}

// The fused operation is a bfloat16 one: a decoder of float32 activations takes the dense attention under Auto and refuses Flash by name.
ZT_TEST(h3_video_vae_decoder, a_float32_decoder_runs_dense_attention_and_refuses_the_fused_one_by_name) {
  Rig rig("vae_dec_f32_flash.safetensors", 2);
  const std::vector<float> cells = make_cells(2, 2, 3, 0.4);
  const Pixels want = definition_window(rig.dims, cells, 2, 2, 3);
  {
    DecoderOptions options;  // Auto
    VideoVaeDecoder decoder = make_decoder(rig, DType::F32, options);
    ZT_CHECK(decoder.effective().attention == DecoderOptions::AttentionMode::Dense);  // Auto, resolved: the fused operation is a bfloat16 one
    ZT_CHECK(decoder.effective().activation == DType::F32);
    Result<Pixels> got = decoder.decode_window(cells, 2, 2, 3);
    ZT_REQUIRE_OK(got);
    ZT_CHECK(rel_l2_of(got.value(), want) < 1e-4);
  }
  DecoderOptions fused;
  fused.attention = DecoderOptions::AttentionMode::Flash;
  VideoVaeDecoder decoder = make_decoder(rig, DType::F32, fused);
  ZT_CHECK_ERR_MSG(decoder.decode_window(cells, 2, 2, 3), Errc::Unsupported, "bfloat16");
}

// With an epsilon far above the variances every norm sees, a norm that does not read it (or reads another) is far from the definition.
ZT_TEST(h3_video_vae_decoder, the_norm_epsilon_is_the_dims_everywhere) {
  Rig rig("vae_dec_eps.safetensors", 2);
  rig.dims.norm_eps = 25.0F;
  DecoderOptions options;
  options.attention = DecoderOptions::AttentionMode::Dense;
  VideoVaeDecoder decoder = make_decoder(rig, DType::F32, options);
  const std::vector<float> cells = make_cells(2, 1, 2, 3.1);
  Result<Pixels> got = decoder.decode_window(cells, 2, 1, 2);
  ZT_REQUIRE_OK(got);
  const double err = rel_l2_of(got.value(), definition_window(rig.dims, cells, 2, 1, 2));
  std::printf("  large-epsilon window rel_l2 %.3e\n", err);
  ZT_CHECK(err < 1e-4);
}

ZT_TEST(h3_video_vae_decoder, a_window_wider_than_a_tile_is_decoded_tile_by_tile_and_stitched) {
  Rig rig("vae_dec_c.safetensors", 2);
  DecoderOptions options;
  options.attention = DecoderOptions::AttentionMode::Dense;
  VideoVaeDecoder decoder = make_decoder(rig, DType::F32, options);
  // 17 cells = 272 pixels: two tiles of 256 overlapping by 240
  const std::vector<float> cells = make_cells(1, 17, 1, 1.1);
  Result<Pixels> got = decoder.decode_window(cells, 1, 17, 1);
  ZT_REQUIRE_OK(got);
  ZT_CHECK_EQ(got.value().frames, 4U);
  ZT_CHECK_EQ(got.value().height, 272U);
  ZT_CHECK_EQ(got.value().width, 16U);
  const Pixels want = definition_window(rig.dims, cells, 1, 17, 1);
  const double err = rel_l2_of(got.value(), want);
  std::printf("  stitched window rel_l2 %.3e\n", err);
  ZT_CHECK(err < 1e-4);
  ZT_CHECK_EQ(decoder.timings().passes, 2U);
  ZT_CHECK_EQ(decoder.timings().windows, 1U);
  // the stitch matters: the first tile alone is not the canvas
  const std::vector<float> top(cells.begin(), cells.begin() + 16 * 24);
  const Pixels first_tile = definition_pixels(definition_tokens(rig.dims, top, 1, 16, 1), 1, 16, 1);
  double differs = 0.0;
  for (std::size_t i = 0; i < first_tile.data.size(); ++i) differs = std::max(differs, std::fabs(static_cast<double>(first_tile.data[i]) - static_cast<double>(got.value().data[i])));
  ZT_CHECK(differs > 1e-3);
}

// A clip: the decoder's output through its sink, the blocks of frames concatenated.
std::vector<float> run_clip(VideoVaeDecoder& decoder, const std::vector<float>& cells, std::uint32_t frames, std::uint32_t rows, std::uint32_t cols, std::uint32_t* total_frames) {
  std::vector<float> out;
  std::uint32_t seen = 0;
  const Status s = decoder.decode(cells, frames, rows, cols, [&](const Pixels& block) -> Status {
    out.insert(out.end(), block.data.begin(), block.data.end());
    seen += block.frames;
    return {};
  });
  ZT_REQUIRE_OK(s);
  *total_frames = seen;
  return out;
}

ZT_TEST(h3_video_vae_decoder, a_clip_is_its_windows_cross_faded_however_the_windows_share_a_sweep) {
  Rig rig("vae_dec_d.safetensors", 2);
  const std::uint32_t frames = 8, rows = 1, cols = 2;
  const std::vector<float> cells = make_cells(frames, rows, cols, 2.3);
  Result<TemporalPlan> plan = make_temporal_plan(frames);
  ZT_REQUIRE_OK(plan);
  ZT_REQUIRE(plan.value().windows.size() >= 2);

  // the definition: each window of the plan decoded (a window past the last latent repeats it), cross-faded by the plan module's assembler
  std::vector<float> want;
  std::uint32_t want_frames = 0;
  {
    TemporalAssembler assembler(plan.value(), kTemporalRatio, [&](const Pixels& block) -> Status {
      want.insert(want.end(), block.data.begin(), block.data.end());
      want_frames += block.frames;
      return {};
    });
    for (std::size_t w = 0; w < plan.value().windows.size(); ++w) {
      const TemporalPlan::Window& window = plan.value().windows[w];
      std::vector<float> sub;
      for (std::uint32_t f = 0; f < window.count; ++f) {
        const std::uint32_t source = std::min(window.first + f, frames - 1);
        sub.insert(sub.end(), cells.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(source) * rows * cols * 24),
                   cells.begin() + static_cast<std::ptrdiff_t>((static_cast<std::size_t>(source) + 1) * rows * cols * 24));
      }
      ZT_REQUIRE_OK(assembler.push(static_cast<std::uint32_t>(w), definition_window(rig.dims, sub, window.count, rows, cols)));
    }
    ZT_REQUIRE_OK(assembler.finish());
  }
  ZT_CHECK_EQ(want_frames, plan.value().output_frames);

  std::vector<float> together, one_by_one;
  std::uint32_t together_frames = 0, single_frames = 0;
  {
    DecoderOptions options;  // every window in one sweep
    options.attention = DecoderOptions::AttentionMode::Dense;
    VideoVaeDecoder decoder = make_decoder(rig, DType::F32, options);
    together = run_clip(decoder, cells, frames, rows, cols, &together_frames);
    ZT_CHECK_EQ(decoder.timings().windows, plan.value().windows.size());
    ZT_CHECK_EQ(decoder.timings().sweeps, 1U);
  }
  {
    DecoderOptions options;  // a byte of budget: one window per sweep
    options.attention = DecoderOptions::AttentionMode::Dense;
    options.resident_budget_bytes = 1;
    VideoVaeDecoder decoder = make_decoder(rig, DType::F32, options);
    one_by_one = run_clip(decoder, cells, frames, rows, cols, &single_frames);
    ZT_CHECK_EQ(decoder.timings().windows, plan.value().windows.size());
    ZT_CHECK_EQ(decoder.timings().sweeps, plan.value().windows.size());
  }
  std::vector<float> short_sweeps;
  std::uint32_t short_frames = 0;
  {
    DecoderOptions options;  // a pass per sweep (a window here is one pass): the helper post-processes a window while the card has the next one
    options.attention = DecoderOptions::AttentionMode::Dense;
    options.max_passes_per_sweep = 1;
    VideoVaeDecoder decoder = make_decoder(rig, DType::F32, options);
    short_sweeps = run_clip(decoder, cells, frames, rows, cols, &short_frames);
    ZT_CHECK_EQ(decoder.timings().windows, plan.value().windows.size());
    ZT_CHECK_EQ(decoder.timings().passes, plan.value().windows.size());
    ZT_CHECK_EQ(decoder.timings().sweeps, plan.value().windows.size());
  }
  ZT_CHECK_EQ(together_frames, want_frames);
  ZT_CHECK_EQ(single_frames, want_frames);
  ZT_CHECK_EQ(short_frames, want_frames);
  ZT_CHECK(short_sweeps == together);
  ZT_CHECK(together == one_by_one);  // the passes are independent: batching them does not change one bit
  ZT_REQUIRE_EQ(together.size(), want.size());
  const double err = ref::rel_l2(together, ref::to_double(want));
  std::printf("  clip of %u latents (%zu windows, %u frames) rel_l2 %.3e\n", frames, plan.value().windows.size(), want_frames, err);
  ZT_CHECK(err < 1e-4);
}

ZT_TEST(h3_video_vae_decoder, a_single_latent_frame_is_repeated_into_a_clip) {
  Rig rig("vae_dec_e.safetensors", 1);
  DecoderOptions options;
  options.attention = DecoderOptions::AttentionMode::Dense;
  VideoVaeDecoder decoder = make_decoder(rig, DType::F32, options);
  const std::vector<float> cells = make_cells(1, 1, 1, 0.9);
  Result<TemporalPlan> plan = make_temporal_plan(1);
  ZT_REQUIRE_OK(plan);
  std::uint32_t frames = 0;
  const std::vector<float> got = run_clip(decoder, cells, 1, 1, 1, &frames);
  ZT_CHECK_EQ(frames, plan.value().output_frames);
  ZT_CHECK_EQ(got.size(), static_cast<std::size_t>(frames) * 16 * 16 * 3);
}

// What the sink sees of the helper thread it runs on.
struct SinkProbe {
  std::thread::id caller;
  std::atomic<int> inside{0};
  std::atomic<int> overlaps{0};  // calls that began while another was running
  std::atomic<int> calls{0};
  std::atomic<int> late{0};      // calls that began after decode() had returned
  std::atomic<bool> returned{false};
  std::atomic<bool> off_thread{false};
  std::atomic<std::uint32_t> frames{0};
  std::vector<float> out;        // written by the helper only, read after decode() returned
  int fail_on_call{0};           // the call (1-based) that answers with an error; 0 for none
  int slow_ms{0};

  Status operator()(const Pixels& block) {
    if (returned) ++late;
    if (inside.fetch_add(1) != 0) ++overlaps;
    if (std::this_thread::get_id() != caller) off_thread = true;
    if (slow_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(slow_ms));  // slower than a window: the queue fills and the card waits for it
    const int call = ++calls;
    inside.fetch_sub(1);
    if (call == fail_on_call) return make_error(Errc::Io, "the sink is full");
    out.insert(out.end(), block.data.begin(), block.data.end());
    frames += block.frames;
    return {};
  }
};

ZT_TEST(h3_video_vae_decoder, the_sink_runs_on_the_helper_one_call_at_a_time_in_order_and_never_after_the_decode_returns) {
  Rig rig("vae_dec_g.safetensors", 2);
  DecoderOptions options;
  options.attention = DecoderOptions::AttentionMode::Dense;
  options.max_passes_per_sweep = 1;  // a sweep per window
  VideoVaeDecoder decoder = make_decoder(rig, DType::F32, options);
  const std::uint32_t frames = 30;
  const std::vector<float> cells = make_cells(frames, 1, 1, 0.4);
  Result<TemporalPlan> plan = make_temporal_plan(frames);
  ZT_REQUIRE_OK(plan);
  ZT_REQUIRE(plan.value().windows.size() >= 4);

  // the clip's bytes, from a decoder whose sink is quick
  std::uint32_t quick_frames = 0;
  const std::vector<float> baseline = run_clip(decoder, cells, frames, 1, 1, &quick_frames);
  ZT_CHECK_EQ(quick_frames, plan.value().output_frames);

  // a slow sink: every window waits behind the one before it, the queue is full and the card waits, the answer is the same bytes
  {
    SinkProbe probe;
    probe.caller = std::this_thread::get_id();
    probe.slow_ms = 12;
    decoder.reset_timings();
    ZT_REQUIRE_OK(decoder.decode(cells, frames, 1, 1, [&](const Pixels& block) { return probe(block); }));
    probe.returned = true;
    ZT_CHECK(probe.off_thread);
    ZT_CHECK_EQ(probe.overlaps.load(), 0);
    ZT_CHECK_EQ(probe.late.load(), 0);
    ZT_CHECK_EQ(probe.frames.load(), plan.value().output_frames);
    ZT_CHECK(probe.out == baseline);
    ZT_CHECK_EQ(decoder.timings().windows, plan.value().windows.size());
    ZT_CHECK(decoder.timings().stitch_ms >= 12.0 * probe.calls.load() * 0.9);  // the helper's busy time holds the sink's
  }
  // a sink that fails on its second call: decode() returns that error, the sink is not called again after it has, and the card is not kept busy with the rest
  // of a long clip (the queue holds two windows, so the driving thread is at most a few windows ahead of the helper that met the error)
  {
    const std::uint32_t long_frames = 100;
    const std::vector<float> long_cells = make_cells(long_frames, 1, 1, 0.8);
    Result<TemporalPlan> long_plan = make_temporal_plan(long_frames);
    ZT_REQUIRE_OK(long_plan);
    ZT_REQUIRE(long_plan.value().windows.size() >= 16);
    SinkProbe probe;
    probe.caller = std::this_thread::get_id();
    probe.fail_on_call = 2;
    probe.slow_ms = 3;
    decoder.reset_timings();
    const Status refused = decoder.decode(long_cells, long_frames, 1, 1, [&](const Pixels& block) { return probe(block); });
    probe.returned = true;
    ZT_CHECK_ERR(refused, Errc::Io);
    ZT_CHECK(zt::error_text(refused).find("the sink is full") != std::string::npos);
    const int calls_at_return = probe.calls.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    ZT_CHECK_EQ(probe.calls.load(), calls_at_return);
    ZT_CHECK_EQ(probe.late.load(), 0);
    ZT_CHECK_EQ(probe.calls.load(), 2);
    ZT_CHECK(decoder.timings().windows < long_plan.value().windows.size() / 2);
  }
  // a cancel in the middle of the clip: the same, and the decoder decodes the clip again to the same bytes. The polls of a whole clip are counted first, so the
  // cancels land at its start, in its middle, near its end and at its very last poll.
  int total_polls = 0;
  {
    const std::function<bool()> count = [&] { ++total_polls; return false; };
    std::uint32_t sink_frames = 0;
    ZT_REQUIRE_OK(decoder.decode(cells, frames, 1, 1, [&](const Pixels& block) -> Status { sink_frames += block.frames; return {}; }, &count));
    ZT_CHECK_EQ(sink_frames, plan.value().output_frames);
    ZT_REQUIRE(total_polls >= 20);
  }
  for (const int cancel_at : {1, total_polls / 3, (2 * total_polls) / 3, total_polls - 2, total_polls}) {
    SinkProbe probe;
    probe.caller = std::this_thread::get_id();
    probe.slow_ms = 2;
    int polls = 0;
    const std::function<bool()> cancel = [&] { return ++polls >= cancel_at; };
    const Status cancelled = decoder.decode(cells, frames, 1, 1, [&](const Pixels& block) { return probe(block); }, &cancel);
    probe.returned = true;
    ZT_CHECK_ERR(cancelled, Errc::Cancelled);
    const int calls_at_return = probe.calls.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    ZT_CHECK_EQ(probe.calls.load(), calls_at_return);
    ZT_CHECK_EQ(probe.late.load(), 0);
    std::uint32_t again_frames = 0;
    ZT_CHECK(run_clip(decoder, cells, frames, 1, 1, &again_frames) == baseline);
  }
}

ZT_TEST(h3_video_vae_decoder, the_eight_bit_conversion_follows_the_engines_two_roundings) {
  // x -> clamp(x * std + mean, 0, 1) * 2 - 1 -> (that + 1) * 127.5, rounded (to even) or cut (through float16), per channel
  constexpr std::array<double, 3> mean{0.485, 0.456, 0.406}, stdev{0.229, 0.224, 0.225};
  std::vector<float> pixels;
  for (int i = 0; i < 3 * 2001; ++i) pixels.push_back(static_cast<float>(-3.0 + 6.0 * static_cast<double>(i / 3) / 2000.0));
  std::vector<std::uint8_t> rounded(pixels.size()), cut(pixels.size());
  ZT_REQUIRE_OK(to_rgb8(pixels, rounded, Rounding::Round));
  ZT_REQUIRE_OK(to_rgb8(pixels, cut, Rounding::Truncate));
  std::size_t exact_round = 0, exact_cut = 0, cut_below = 0;
  for (std::size_t i = 0; i < pixels.size(); ++i) {
    const std::size_t c = i % 3;
    const double v = std::min(std::max(static_cast<double>(pixels[i]) * stdev[c] + mean[c], 0.0), 1.0);
    const double want_round = std::nearbyint(v * 255.0), want_cut = std::floor(v * 255.0);
    ZT_CHECK(std::fabs(static_cast<double>(rounded[i]) - want_round) <= 1.0);
    ZT_CHECK(std::fabs(static_cast<double>(cut[i]) - want_cut) <= 1.0);
    exact_round += static_cast<double>(rounded[i]) == want_round ? 1U : 0U;
    exact_cut += static_cast<double>(cut[i]) == want_cut ? 1U : 0U;
    cut_below += cut[i] <= rounded[i] ? 1U : 0U;
  }
  // the float32 and float16 arithmetic differ from the double one only where a value sits next to a rounding boundary
  ZT_CHECK(exact_round * 100 >= pixels.size() * 98);
  ZT_CHECK(exact_cut * 100 >= pixels.size() * 80);
  ZT_CHECK(cut_below * 100 >= pixels.size() * 90);
  // the ends: far below black and far above white
  const std::vector<float> ends{-9.0F, -9.0F, -9.0F, 9.0F, 9.0F, 9.0F};
  std::vector<std::uint8_t> out(ends.size());
  for (const Rounding mode : {Rounding::Round, Rounding::Truncate}) {
    ZT_REQUIRE_OK(to_rgb8(ends, out, mode));
    for (int i = 0; i < 3; ++i) ZT_CHECK_EQ(static_cast<int>(out[static_cast<std::size_t>(i)]), 0);
    for (int i = 3; i < 6; ++i) ZT_CHECK_EQ(static_cast<int>(out[static_cast<std::size_t>(i)]), 255);
  }
  // mid-grey: a value that makes (v * 2 - 1 + 1) * 127.5 land on 127.5 is cut to 127 and rounded (to even) to 128
  std::vector<float> grey(3);
  for (std::size_t c = 0; c < 3; ++c) grey[c] = static_cast<float>((0.5 - mean[c]) / stdev[c]);
  std::vector<std::uint8_t> grey_out(3);
  ZT_REQUIRE_OK(to_rgb8(grey, grey_out, Rounding::Truncate));
  for (const std::uint8_t g : grey_out) ZT_CHECK_EQ(static_cast<int>(g), 127);
  // refusals: not whole pixels, an output of another size
  std::vector<float> four(4), six(6);
  std::vector<std::uint8_t> four_out(4), three_out(3);
  ZT_CHECK_ERR(to_rgb8(four, four_out, Rounding::Round), Errc::InvalidArgument);
  ZT_CHECK_ERR(to_rgb8(six, three_out, Rounding::Round), Errc::InvalidArgument);
}

ZT_TEST(h3_video_vae_decoder, what_the_decoder_cannot_run_is_refused_and_a_cancel_leaves_it_able_to_decode) {
  Rig rig("vae_dec_f.safetensors", 2);
  DecoderOptions dense;
  dense.attention = DecoderOptions::AttentionMode::Dense;
  // an activation type the block does not run
  ZT_CHECK_ERR(VideoVaeDecoder::create(rig.ctx, rig.dims, DType::F16, rig.file, dense), Errc::InvalidArgument);
  // a checkpoint that lacks a tensor the decoder reads
  {
    std::vector<TensorSpec> tensors = checkpoint(rig.dims, 2);
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(), [](const TensorSpec& t) { return t.name == "decoder.norm_out.bias"; }), tensors.end());
    SafetensorsFile bare = open_file("vae_dec_f_bare.safetensors", tensors);
    ZT_CHECK(!VideoVaeDecoder::create(rig.ctx, rig.dims, DType::F32, bare, dense).ok());
  }
  // a checkpoint with fewer blocks than the dims say: the first window runs until the missing block and names it
  {
    SafetensorsFile short_file = open_file("vae_dec_f_short.safetensors", checkpoint(rig.dims, 1));
    Result<VideoVaeDecoder> made = VideoVaeDecoder::create(rig.ctx, rig.dims, DType::F32, short_file, dense);
    ZT_REQUIRE_OK(made);
    const std::vector<float> cells = make_cells(1, 1, 1);
    Result<Pixels> got = made.value().decode_window(cells, 1, 1, 1);
    ZT_CHECK(!got.ok());
    ZT_CHECK(zt::error_text(got).find("transformer_blocks.1.") != std::string::npos);
  }

  VideoVaeDecoder decoder = make_decoder(rig, DType::F32, dense);
  const std::vector<float> cells = make_cells(1, 1, 2);
  ZT_CHECK_ERR(decoder.decode_window(std::vector<float>(10), 1, 1, 2), Errc::InvalidArgument);  // not frames x rows x cols x 24 values
  ZT_CHECK_ERR(decoder.decode_window(cells, 0, 1, 2), Errc::InvalidArgument);
  ZT_CHECK_ERR(decoder.decode_window(cells, 1, 0, 2), Errc::InvalidArgument);
  ZT_CHECK_ERR(decoder.decode(std::vector<float>(10), 1, 1, 2, [](const Pixels&) -> Status { return {}; }), Errc::InvalidArgument);

  Result<Pixels> baseline = decoder.decode_window(cells, 1, 1, 2);
  ZT_REQUIRE_OK(baseline);
  // a cancel at the first poll, and one in the middle of the blocks
  for (const int cancel_at : {1, 5}) {
    int polls = 0;
    const std::function<bool()> cancel = [&] { return ++polls >= cancel_at; };
    ZT_CHECK_ERR(decoder.decode_window(cells, 1, 1, 2, &cancel), Errc::Cancelled);
    ZT_CHECK(polls >= cancel_at);
    Result<Pixels> again = decoder.decode_window(cells, 1, 1, 2);
    ZT_REQUIRE_OK(again);
    ZT_CHECK(again.value().data == baseline.value().data);
  }
  // a sink that refuses ends the clip with its error
  const std::vector<float> clip = make_cells(8, 1, 1);
  const Status refused = decoder.decode(clip, 8, 1, 1, [](const Pixels&) -> Status { return make_error(Errc::Io, "the sink is full"); });
  ZT_CHECK(!refused.ok());
  ZT_CHECK(zt::error_text(refused).find("the sink is full") != std::string::npos);
}

// The first block on its own, every stage against the definition: what localizes a mismatch of a whole decode, and holds what a block of biased
// layers needs (the qkv and fc1 products are separate GEMMs per row block, and a bias that is dropped there shows at once in "qkv").
void check_block_stages(DType act, double tolerance) {
  Rig rig("vae_dec_stages.safetensors", 2);
  const std::uint32_t F = 2, R = 2, C = 3;
  const std::vector<float> cells = make_cells(F, R, C);
  std::map<std::string, Vec> want;
  Vec x_in;
  (void)definition_tokens(rig.dims, cells, F, R, C, &want, &x_in);
  const std::size_t T = static_cast<std::size_t>(F) * R * C + kExtraTokens;
  VaeBlockSource source(rig.file, 0, rig.dims);
  Result<H3Block> block = H3Block::create(rig.ctx, rig.dims.block_dims(), act, source, {}, false);
  ZT_REQUIRE_OK(block);
  Result<RopeAngles> angles = rope_angles(F, R, C);
  ZT_REQUIRE_OK(angles);
  Result<RopeTables> rope = RopeTables::create(rig.ctx, rig.dims.block_dims(), act, angles.value().tokens, angles.value().cos, angles.value().sin);
  ZT_REQUIRE_OK(rope);
  Result<std::vector<float>> modulation = source.modulation();
  ZT_REQUIRE_OK(modulation);
  std::vector<float> x;
  x.reserve(x_in.size());
  for (double v : x_in) x.push_back(static_cast<float>(v));
  const std::array<Segment, 1> segments{Segment{0, static_cast<std::uint32_t>(T), 0}};
  BlockInputs inputs;
  inputs.tokens = static_cast<std::uint32_t>(T);
  inputs.x = x;
  inputs.modulation = modulation.value();
  inputs.segments = segments;
  inputs.rope = &rope.value();
  inputs.attention = Attention::Dense;
  Result<BlockResult> ran = block.value().run(inputs, true);
  ZT_REQUIRE_OK(ran);
  std::size_t compared = 0;
  for (const BlockStage& stage : ran.value().stages) {
    const auto it = want.find(stage.name);
    if (it == want.end()) continue;  // the AdaLN rows and the probabilities have no counterpart here
    ZT_REQUIRE_EQ(stage.values.size(), it->second.size());
    const double err = ref::rel_l2(stage.values, it->second);
    if (!(err < tolerance)) std::printf("  stage %s: rel_l2 %.3e (limit %.1e)\n", stage.name.c_str(), err, tolerance);
    ZT_CHECK(err < tolerance);
    ++compared;
  }
  ZT_CHECK_EQ(compared, 14U);
}

ZT_TEST(h3_video_vae_decoder, a_block_of_biased_layers_is_the_definition_stage_by_stage_in_float32) { check_block_stages(DType::F32, 2e-6); }

// bfloat16: the bias is 5 to 15 percent of what the qkv and fc1 products hold, so a dropped one is far outside this.
ZT_TEST(h3_video_vae_decoder, a_block_of_biased_layers_is_the_definition_stage_by_stage_in_bfloat16) { check_block_stages(DType::BF16, 3e-2); }

}  // namespace
