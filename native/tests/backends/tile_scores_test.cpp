// TILE_SCORES (ABI 1.7) on the host: the descriptor rules, the buffer list, and the arithmetic the host reference defines. None of it
// touches a plugin, a device or a vendor library, so every build runs it.
//
// The operation is the Veda predictor's scores over the pooled features of the video tiles and the layer's bf16 projection weights
// (backend.h has the definition). Three things are held here:
//   * the descriptor says what the operation is, and a request that is not what the kernels compute is Unsupported, not malformed;
//   * the host reference is the predictor the Veda golden holds to the engine, reached over the weights DEQUANT_INT8 decodes: the
//     route a device takes (decode a layer's int8 weights to bf16, then score) gives the same bits as the predictor with the decode
//     inside it;
//   * the definition, written again from its text (the rotation as the Kronecker product the header names, double sums), agrees
//     with the host reference, so a mistake shared by the reference and its golden cannot hide behind them.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/veda/predictor.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 7u, "TILE_SCORES is an ABI 1.7 operation");

namespace {

constexpr std::int64_t kFeatures = 384;  // mean | maximum | minimum of 128 channels
constexpr std::int64_t kHeadDim = 128;

// A well formed 1.7 descriptor: `heads` heads over `tiles` tiles, the features rotated in groups of `group` (64, or 0 for none).
zethus_op_desc scores_desc(std::int64_t heads, std::int64_t tiles, double group = 64.0) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_TILE_SCORES;
  d.dtype = ZETHUS_DTYPE_F32;
  d.cols = kFeatures;
  d.heads = heads;
  d.head_dim = kHeadDim;
  d.scalar = group;
  d.veda_video_tiles = tiles;
  return d;
}

// xorshift64*: the same numbers on every platform and compiler.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) : state_(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  std::uint64_t next() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return state_ * 0x2545F4914F6CDD1Dull;
  }
  // Uniform in [-1, 1).
  float unit() { return static_cast<float>(static_cast<double>(next() >> 11) / 4503599627370496.0 - 1.0); }

 private:
  std::uint64_t state_;
};

struct Inputs {
  std::int64_t heads{0};
  std::int64_t tiles{0};
  std::vector<float> features_q;       // [heads, tiles, 384]
  std::vector<float> features_k;
  std::vector<std::int8_t> wq;         // [heads, 128, 384], as a checkpoint stores them
  std::vector<std::int8_t> wk;
  std::vector<float> scale_q;          // [heads, 128]
  std::vector<float> scale_k;
};

// Features shaped like what TRIP_POOL writes (a mean, a maximum above it, a minimum below it) and INT8 weights with a row scale.
Inputs make_inputs(std::int64_t heads, std::int64_t tiles, std::uint64_t seed) {
  Inputs in;
  in.heads = heads;
  in.tiles = tiles;
  Rng rng(seed);
  const auto features = [&](std::vector<float>& out) {
    out.assign(static_cast<std::size_t>(heads * tiles * kFeatures), 0.0f);
    for (std::int64_t row = 0; row < heads * tiles; ++row) {
      float* x = out.data() + static_cast<std::size_t>(row * kFeatures);
      for (std::int64_t c = 0; c < kHeadDim; ++c) {
        const float mean = rng.unit();
        x[c] = mean;
        x[kHeadDim + c] = mean + std::fabs(rng.unit());
        x[2 * kHeadDim + c] = mean - std::fabs(rng.unit());
      }
    }
  };
  const auto weights = [&](std::vector<std::int8_t>& w, std::vector<float>& scale) {
    w.resize(static_cast<std::size_t>(heads * kHeadDim * kFeatures));
    for (std::int8_t& v : w) v = static_cast<std::int8_t>(static_cast<int>(rng.unit() * 127.0f));
    scale.resize(static_cast<std::size_t>(heads * kHeadDim));
    for (float& s : scale) s = 0.002f + 0.01f * std::fabs(rng.unit());
  };
  features(in.features_q);
  features(in.features_k);
  weights(in.wq, in.scale_q);
  weights(in.wk, in.scale_k);
  return in;
}

// Validates the descriptor, checks the operand count against its buffer list, and runs the host reference.
Status run_host(const zethus_op_desc& d, const std::vector<void*>& pointers) {
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  const auto buffers = op_buffers(p.value());
  ZT_REQUIRE_OK(buffers);
  ZT_REQUIRE_EQ(buffers.value().size(), pointers.size());
  OpOperands operands;
  operands.count = pointers.size();
  for (std::size_t i = 0; i < pointers.size(); ++i) operands.ptr[i] = pointers[i];
  return host_op_run(p.value(), operands);
}

// DEQUANT_INT8 with a BF16 result through the host reference: `rows` rows of 384 INT8 values and their scales, as the device route
// decodes a layer's predictor weights.
std::vector<std::uint16_t> dequant_bf16(const std::int8_t* q, const float* scale, std::int64_t rows) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_DEQUANT_INT8;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.rows = rows;
  d.cols = kFeatures;
  std::vector<std::uint16_t> out(static_cast<std::size_t>(rows * kFeatures));
  ZT_REQUIRE_OK(run_host(d, {const_cast<std::int8_t*>(q), const_cast<float*>(scale), out.data()}));
  return out;
}

struct Decoded {
  std::vector<std::uint16_t> wq;
  std::vector<std::uint16_t> wk;
};

Decoded decode_weights(const Inputs& in) {
  return {dequant_bf16(in.wq.data(), in.scale_q.data(), in.heads * kHeadDim),
          dequant_bf16(in.wk.data(), in.scale_k.data(), in.heads * kHeadDim)};
}

// TILE_SCORES through the host reference.
std::vector<float> host_scores(const Inputs& in, const Decoded& w, double group) {
  std::vector<float> scores(static_cast<std::size_t>(in.heads * in.tiles * in.tiles), -12345.0f);
  ZT_REQUIRE_OK(run_host(scores_desc(in.heads, in.tiles, group),
                         {const_cast<float*>(in.features_q.data()), const_cast<float*>(in.features_k.data()),
                          const_cast<std::uint16_t*>(w.wq.data()), const_cast<std::uint16_t*>(w.wk.data()), scores.data()}));
  return scores;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    diff += d * d;
    norm += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  return norm == 0.0 ? std::sqrt(diff) : std::sqrt(diff / norm);
}

// The 64 x 64 group rotation as the header writes it: kron(kron(h4, h4), h4) / 8 with Zethus's h4, built from the Kronecker
// product's own index rule (an entry of kron(A, B) is A[i / n][j / n] * B[i % n][j % n]) and not from the predictor's construction.
std::vector<double> rotation_matrix() {
  static constexpr int h4[4][4] = {{1, 1, 1, -1}, {1, 1, -1, 1}, {1, -1, 1, 1}, {-1, 1, 1, 1}};
  std::vector<double> r(64 * 64);
  for (int i = 0; i < 64; ++i) {
    for (int j = 0; j < 64; ++j) {
      const int inner = h4[i % 4][j % 4];                    // the last factor
      const int middle = h4[(i / 4) % 4][(j / 4) % 4];       // the one before it
      const int outer = h4[i / 16][j / 16];                  // the first
      r[static_cast<std::size_t>(i * 64 + j)] = static_cast<double>(outer * middle * inner) / 8.0;
    }
  }
  return r;
}

// One feature row to the matmul's operand, from the definition: bf16, then (scalar 64) the group rotation in double (exact for these
// values) rounded to bf16 once.
std::vector<float> operand_of(const float* x, bool rotate, const std::vector<double>& r) {
  std::vector<float> x16(static_cast<std::size_t>(kFeatures));
  for (std::int64_t c = 0; c < kFeatures; ++c) x16[static_cast<std::size_t>(c)] = bf16_to_f32(f32_to_bf16(x[c]));
  if (!rotate) return x16;
  std::vector<float> out(static_cast<std::size_t>(kFeatures));
  for (std::int64_t g = 0; g < kFeatures / 64; ++g) {
    for (std::int64_t j = 0; j < 64; ++j) {
      double acc = 0.0;
      for (std::int64_t i = 0; i < 64; ++i) acc += static_cast<double>(x16[static_cast<std::size_t>(g * 64 + i)]) * r[static_cast<std::size_t>(i * 64 + j)];
      out[static_cast<std::size_t>(g * 64 + j)] = bf16_to_f32(f32_to_bf16(static_cast<float>(acc)));
    }
  }
  return out;
}

// hat = float32(bf16(sum over c of operand[c] * w[o][c])) + x[o], from the definition, summed in double.
std::vector<float> hat_of(const std::vector<float>& operand, const float* x, const std::uint16_t* w) {
  std::vector<float> hat(static_cast<std::size_t>(kHeadDim));
  for (std::int64_t o = 0; o < kHeadDim; ++o) {
    double acc = 0.0;
    for (std::int64_t c = 0; c < kFeatures; ++c) acc += static_cast<double>(operand[static_cast<std::size_t>(c)]) * static_cast<double>(bf16_to_f32(w[o * kFeatures + c]));
    hat[static_cast<std::size_t>(o)] = bf16_to_f32(f32_to_bf16(static_cast<float>(acc))) + x[o];
  }
  return hat;
}

// The whole definition, written again.
std::vector<float> independent_scores(const Inputs& in, const Decoded& w, bool rotate) {
  const std::vector<double> r = rotation_matrix();
  std::vector<float> scores(static_cast<std::size_t>(in.heads * in.tiles * in.tiles));
  for (std::int64_t h = 0; h < in.heads; ++h) {
    std::vector<std::vector<float>> q_hat, k_hat;
    for (std::int64_t t = 0; t < in.tiles; ++t) {
      const std::size_t row = static_cast<std::size_t>((h * in.tiles + t) * kFeatures);
      q_hat.push_back(hat_of(operand_of(in.features_q.data() + row, rotate, r), in.features_q.data() + row,
                             w.wq.data() + static_cast<std::size_t>(h * kHeadDim * kFeatures)));
      k_hat.push_back(hat_of(operand_of(in.features_k.data() + row, rotate, r), in.features_k.data() + row,
                             w.wk.data() + static_cast<std::size_t>(h * kHeadDim * kFeatures)));
    }
    for (std::int64_t i = 0; i < in.tiles; ++i) {
      for (std::int64_t j = 0; j < in.tiles; ++j) {
        double acc = 0.0;
        for (std::int64_t d = 0; d < kHeadDim; ++d) acc += static_cast<double>(q_hat[static_cast<std::size_t>(i)][static_cast<std::size_t>(d)]) * static_cast<double>(k_hat[static_cast<std::size_t>(j)][static_cast<std::size_t>(d)]);
        scores[static_cast<std::size_t>((h * in.tiles + i) * in.tiles + j)] = static_cast<float>(acc / std::sqrt(128.0));
      }
    }
  }
  return scores;
}

}  // namespace

// ------------------------------------------------------------------------------------------ the descriptor

ZT_TEST(tile_scores, a_good_descriptor_becomes_a_problem_with_five_buffers) {
  const zethus_op_desc d = scores_desc(3, 5);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK(p.value().kind == OpKind::TileScores);
  ZT_CHECK(p.value().dtype == DType::F32);
  ZT_CHECK(p.value().aux_dtype == DType::Invalid);
  ZT_CHECK_EQ(p.value().heads, 3);
  ZT_CHECK_EQ(p.value().head_dim, 128);
  ZT_CHECK_EQ(p.value().cols, 384);
  ZT_CHECK_EQ(p.value().rows, 0);
  ZT_CHECK_EQ(p.value().tiles.video_tiles, 5);
  ZT_CHECK(p.value().scalar == 64.0f);
  ZT_CHECK(!op_uses_aux(OpKind::TileScores, 0));
  ZT_CHECK_EQ(std::string(op_kind_name(OpKind::TileScores)), std::string("TILE_SCORES"));

  const auto b = op_buffers(p.value());
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 5u);
  const char* names[] = {"features_q", "features_k", "wq", "wk", "scores"};
  for (std::size_t i = 0; i < 5; ++i) ZT_CHECK_EQ(std::string(b.value()[i].name), std::string(names[i]));
  for (std::size_t i = 0; i < 2; ++i) {
    ZT_CHECK(b.value()[i].type == DType::F32);
    ZT_CHECK_EQ(b.value()[i].elements, 3u * 5u * 384u);
    ZT_CHECK_EQ(b.value()[i].bytes, 3u * 5u * 384u * 4u);
  }
  for (std::size_t i = 2; i < 4; ++i) {
    ZT_CHECK(b.value()[i].type == DType::BF16);
    ZT_CHECK_EQ(b.value()[i].elements, 3u * 128u * 384u);
    ZT_CHECK_EQ(b.value()[i].bytes, 3u * 128u * 384u * 2u);
  }
  ZT_CHECK(b.value()[4].type == DType::F32);
  ZT_CHECK_EQ(b.value()[4].elements, 3u * 5u * 5u);
  for (std::size_t i = 0; i < 4; ++i) ZT_CHECK(!b.value()[i].written);
  ZT_CHECK(b.value()[4].written);
  for (const OpBuffer& buffer : b.value()) ZT_CHECK_EQ(buffer.in_place_with, -1);

  const std::string text = describe_op(p.value());
  ZT_CHECK(text.find("TILE_SCORES") != std::string::npos);
  ZT_CHECK(text.find("heads=3") != std::string::npos);
  ZT_CHECK(text.find("tiles=5") != std::string::npos);
  ZT_CHECK(text.find("rotation=64") != std::string::npos);
}

ZT_TEST(tile_scores, the_rotation_group_is_64_or_none) {
  const zethus_op_desc rotated = scores_desc(2, 4, 64.0);
  ZT_CHECK_OK(validate_op_desc(&rotated));
  const zethus_op_desc none = scores_desc(2, 4, 0.0);
  const auto p = validate_op_desc(&none);
  ZT_REQUIRE_OK(p);
  ZT_CHECK(p.value().scalar == 0.0f);
  for (const double group : {32.0, 128.0, 1.0, -64.0, 63.5}) {
    const zethus_op_desc d = scores_desc(2, 4, group);
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "scalar");
  }
  const zethus_op_desc nan = scores_desc(2, 4, std::numeric_limits<double>::quiet_NaN());
  ZT_CHECK_ERR_MSG(validate_op_desc(&nan), Errc::InvalidArgument, "scalar");
  const zethus_op_desc inf = scores_desc(2, 4, std::numeric_limits<double>::infinity());
  ZT_CHECK_ERR_MSG(validate_op_desc(&inf), Errc::InvalidArgument, "scalar");
}

ZT_TEST(tile_scores, what_the_kernels_do_not_compute_is_unsupported_not_malformed) {
  for (const zethus_dtype type : {ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F64}) {
    zethus_op_desc d = scores_desc(2, 4);
    d.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "TILE_SCORES");
  }
  zethus_op_desc narrow = scores_desc(2, 4);
  narrow.head_dim = 64;
  ZT_CHECK_ERR_MSG(validate_op_desc(&narrow), Errc::Unsupported, "head_dim");
  zethus_op_desc wide = scores_desc(2, 4);
  wide.cols = 256;
  ZT_CHECK_ERR_MSG(validate_op_desc(&wide), Errc::Unsupported, "cols");
  wide.cols = 512;
  ZT_CHECK_ERR_MSG(validate_op_desc(&wide), Errc::Unsupported, "cols");
}

ZT_TEST(tile_scores, a_malformed_descriptor_is_invalid_and_names_the_field) {
  const auto bad = [](const char* what, const char* mentions, auto edit) {
    zethus_op_desc d = scores_desc(2, 4);
    edit(d);
    const auto p = validate_op_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument || p.error().message.find(mentions) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string(what) + ": expected InvalidArgument mentioning '" + mentions + "', got " + zt::error_text(p));
    }
  };
  bad("rows set", "rows", [](zethus_op_desc& d) { d.rows = 1; });
  bad("a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad("an aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_BF16; });
  bad("eps set", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad("zero heads", "heads", [](zethus_op_desc& d) { d.heads = 0; });
  bad("negative heads", "heads", [](zethus_op_desc& d) { d.heads = -2; });
  bad("zero head_dim", "head_dim", [](zethus_op_desc& d) { d.head_dim = 0; });
  bad("zero cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad("negative cols", "cols", [](zethus_op_desc& d) { d.cols = -384; });
  bad("no tiles", "veda_video_tiles", [](zethus_op_desc& d) { d.veda_video_tiles = 0; });
  bad("negative tiles", "veda_video_tiles", [](zethus_op_desc& d) { d.veda_video_tiles = -3; });
  bad("veda_head_first set", "Veda", [](zethus_op_desc& d) { d.veda_head_first = 1; });
  bad("veda_tile_slots set", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 512; });
  bad("veda_row_stride set", "Veda", [](zethus_op_desc& d) { d.veda_row_stride = 256; });
  bad("veda_out_stride set", "Veda", [](zethus_op_desc& d) { d.veda_out_stride = 256; });
  bad("an attention field", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad("a 1.2 geometry field", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad("a descriptor that ends before the 1.5 fields", "1.5", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_4; });
  bad("a 1.1 sized descriptor", "1.5", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_1; });
  bad("a reserved field", "reserved", [](zethus_op_desc& d) { d.reserved = 1; });

  // Well formed, but too large to size: the extents are checked for overflow when the buffers are listed.
  const zethus_op_desc huge = scores_desc(std::int64_t{1} << 30, std::int64_t{1} << 30);
  const auto p = validate_op_desc(&huge);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_ERR_MSG(op_buffers(p.value()), Errc::InvalidArgument, "overflows");
}

ZT_TEST(tile_scores, the_other_operations_leave_veda_video_tiles_alone) {
  // TRIP_POOL uses it; every operation that does not reads 0 there, TILE_SCORES' arrival changed none of that.
  zethus_op_desc gelu;
  std::memset(&gelu, 0, sizeof gelu);
  gelu.struct_size = sizeof gelu;
  gelu.kind = ZETHUS_OP_GELU_TANH;
  gelu.dtype = ZETHUS_DTYPE_F32;
  gelu.rows = 2;
  gelu.cols = 8;
  ZT_CHECK_OK(validate_op_desc(&gelu));
  gelu.veda_video_tiles = 3;
  ZT_CHECK_ERR_MSG(validate_op_desc(&gelu), Errc::InvalidArgument, "Veda");
  // The kind between TRIP_POOL and DEQUANT_INT8 is TILE_SCORES now; the first kind nothing owns is 40 (1.9 took 25 and 26, 1.11 took 27, 1.12
  // took 28, 1.13 took 29, 1.14 took 30, 1.15 took 31 for DEQUANT_Q6_K, 1.18-1.20 took 32-35 for the NVFP4/W4A8 series, 1.22 took 36
  // and 37 for DIV_ROWS and FINITE_ROWS, 1.24 took 38 for Q4_K_GEMV, and 1.25 took 39 for Q6_K_GEMV).
  ZT_CHECK_EQ(static_cast<int>(OpKind::TileScores), static_cast<int>(ZETHUS_OP_TRIP_POOL) + 1);
  ZT_CHECK_EQ(static_cast<int>(OpKind::TileScores) + 1, static_cast<int>(ZETHUS_OP_DEQUANT_INT8));
  gelu.veda_video_tiles = 0;
  gelu.kind = ZETHUS_OP_Q6_K_GEMV_SPLIT + 1;
  ZT_CHECK_ERR_MSG(validate_op_desc(&gelu), Errc::Unsupported, "kind");
}

// ---------------------------------------------------------------------------------------- the arithmetic

ZT_TEST(tile_scores, the_op_over_decoded_weights_is_the_predictor_over_the_int8_ones_bit_for_bit) {
  const Inputs in = make_inputs(3, 5, 17);
  const Decoded w = decode_weights(in);

  // The rotated path. predict_scores decodes the int8 rows inside itself (the product, one rounding to bf16); DEQUANT_INT8 with a
  // BF16 result does the same arithmetic on its own, so the two routes must leave the same bytes.
  const veda::PredictorWeights weights{in.heads, in.wq.data(), in.scale_q.data(), in.wk.data(), in.scale_k.data()};
  const auto predictor = veda::predict_scores(weights, in.features_q.data(), in.features_k.data(), in.heads, in.tiles);
  ZT_REQUIRE_OK(predictor);
  const std::vector<float> scores = host_scores(in, w, 64.0);
  ZT_CHECK(same_bits(scores, predictor.value().scores));

  // The same weights as bf16 operands straight into the predictor's own bf16 entry point.
  const auto direct = veda::predict_scores_bf16(w.wq.data(), w.wk.data(), in.features_q.data(), in.features_k.data(), in.heads, in.tiles, true);
  ZT_REQUIRE_OK(direct);
  ZT_CHECK(same_bits(scores, direct.value().scores));

  // The unrotated path is the same computation with the rotation left out, and it is not the rotated one.
  const std::vector<float> plain = host_scores(in, w, 0.0);
  const auto plain_direct =
      veda::predict_scores_bf16(w.wq.data(), w.wk.data(), in.features_q.data(), in.features_k.data(), in.heads, in.tiles, false);
  ZT_REQUIRE_OK(plain_direct);
  ZT_CHECK(same_bits(plain, plain_direct.value().scores));
  ZT_CHECK(!same_bits(plain, scores));

  // Every score was written (the buffer started as -12345) and none is a NaN or an infinity.
  for (const float s : scores) ZT_CHECK(std::isfinite(s) && s != -12345.0f);
}

ZT_TEST(tile_scores, the_definition_written_again_agrees_with_the_host_reference) {
  const Inputs in = make_inputs(2, 4, 29);
  const Decoded w = decode_weights(in);

  // The rotation is exact however it is summed, so the bf16 operands must be the very bits the definition gives: the rotation built
  // as the Kronecker product the header names, double sums, one rounding to bf16.
  const std::vector<double> r = rotation_matrix();
  const auto rotated = veda::rotate_features(in.features_q.data(), in.heads * in.tiles);
  ZT_REQUIRE_OK(rotated);
  std::size_t operand_mismatches = 0;
  for (std::int64_t row = 0; row < in.heads * in.tiles; ++row) {
    const std::vector<float> want = operand_of(in.features_q.data() + static_cast<std::size_t>(row * kFeatures), true, r);
    for (std::int64_t c = 0; c < kFeatures; ++c) {
      if (rotated.value()[static_cast<std::size_t>(row * kFeatures + c)] != f32_to_bf16(want[static_cast<std::size_t>(c)])) ++operand_mismatches;
    }
  }
  ZT_CHECK_EQ(operand_mismatches, 0u);

  // The scores, for both rotation settings: the sums differ in order (float, in index order, against double), so a last bit may, and
  // a bf16 rounding that lands on a boundary may move one projected channel by one bf16 step; 2e-3 of the scores' own norm is
  // far above that and far below anything a wrong constant, order of the factors or rounding point would leave.
  for (const bool rotate : {true, false}) {
    const std::vector<float> got = host_scores(in, w, rotate ? 64.0 : 0.0);
    const std::vector<float> want = independent_scores(in, w, rotate);
    ZT_CHECK_NEAR(rel_l2(got, want), 0.0, 2e-3);
  }
}

ZT_TEST(tile_scores, a_tile_without_real_rows_scores_zero_in_its_row_and_its_column) {
  Inputs in = make_inputs(3, 5, 41);
  const std::int64_t empty = 2;
  for (std::int64_t h = 0; h < in.heads; ++h) {
    for (std::vector<float>* features : {&in.features_q, &in.features_k}) {
      std::fill_n(features->begin() + static_cast<std::ptrdiff_t>((h * in.tiles + empty) * kFeatures), kFeatures, 0.0f);
    }
  }
  const Decoded w = decode_weights(in);
  for (const double group : {64.0, 0.0}) {
    const std::vector<float> scores = host_scores(in, w, group);
    for (std::int64_t h = 0; h < in.heads; ++h) {
      for (std::int64_t t = 0; t < in.tiles; ++t) {
        ZT_CHECK_EQ(scores[static_cast<std::size_t>((h * in.tiles + empty) * in.tiles + t)], 0.0f);
        ZT_CHECK_EQ(scores[static_cast<std::size_t>((h * in.tiles + t) * in.tiles + empty)], 0.0f);
      }
      // ...and the other tiles still score something.
      ZT_CHECK(scores[static_cast<std::size_t>((h * in.tiles + 0) * in.tiles + 1)] != 0.0f);
    }
  }
}

ZT_TEST(tile_scores, a_head_scores_the_same_alone_or_with_others) {
  // The glue calls the operation once per group of heads, whatever the plan puts together: a head must not depend on its neighbours.
  const Inputs in = make_inputs(3, 4, 53);
  const Decoded w = decode_weights(in);
  const std::vector<float> together = host_scores(in, w, 64.0);
  for (std::int64_t h = 0; h < in.heads; ++h) {
    Inputs alone;
    alone.heads = 1;
    alone.tiles = in.tiles;
    const auto q_first = in.features_q.begin() + static_cast<std::ptrdiff_t>(h * in.tiles * kFeatures);
    const auto k_first = in.features_k.begin() + static_cast<std::ptrdiff_t>(h * in.tiles * kFeatures);
    alone.features_q.assign(q_first, q_first + static_cast<std::ptrdiff_t>(in.tiles * kFeatures));
    alone.features_k.assign(k_first, k_first + static_cast<std::ptrdiff_t>(in.tiles * kFeatures));
    Decoded slice;
    slice.wq.assign(w.wq.begin() + static_cast<std::ptrdiff_t>(h * kHeadDim * kFeatures), w.wq.begin() + static_cast<std::ptrdiff_t>((h + 1) * kHeadDim * kFeatures));
    slice.wk.assign(w.wk.begin() + static_cast<std::ptrdiff_t>(h * kHeadDim * kFeatures), w.wk.begin() + static_cast<std::ptrdiff_t>((h + 1) * kHeadDim * kFeatures));
    const std::vector<float> one = host_scores(alone, slice, 64.0);
    const std::vector<float> from_group(together.begin() + static_cast<std::ptrdiff_t>(h * in.tiles * in.tiles),
                                        together.begin() + static_cast<std::ptrdiff_t>((h + 1) * in.tiles * in.tiles));
    ZT_CHECK(same_bits(one, from_group));
  }
}
