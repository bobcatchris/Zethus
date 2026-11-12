// The host reference math of a Wan 2.2 transformer block (Z-832, task: transformer block, math seam).
// Each kernel is checked against an independent value: hand-computed float64 constants for the tiny
// cases, and a numpy-generated rotary table for the real [44,42,42] head_dim-128 split. The full block
// forward is checked end to end against the NumPy float64 reference in native/tools/wan22_block_golden.py:
// the weights come from an exact integer formula shared with that script, so only the 1024-float output
// is baked here, and the float32 host path must land within rel L2 1e-4 of it.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "wan22_block_golden.hpp"
#include "zethus/models/wan22_block.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::models;

namespace {

// The end-to-end block config: dim 256, 2 heads, head_dim 128 (the real rope split), ffn 512, grid
// (1,2,2) = 4 tokens, 3 context tokens. Small enough to bake, real enough to exercise every kernel.
constexpr std::uint32_t DIM = 256, HEADS = 2, FFN = 512;
constexpr float EPS = 1e-6f;
constexpr std::uint32_t kGridF = 1, kGridH = 2, kGridW = 2, kTokens = kGridF * kGridH * kGridW, SC = 3;

// gen(i, off) = (((i*37 + off*101) % 200) - 100) / 1000, in [-0.1, 0.099]. Exact integer arithmetic,
// identical to the numpy reference, so the weights need no baking - only the block output does.
float gen_value(std::int64_t i, std::int64_t off) {
  const std::int64_t m = (i * 37 + off * 101) % 200;
  return static_cast<float>(m - 100) / 1000.0f;
}
std::vector<float> gen(std::size_t n, std::int64_t off) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = gen_value(static_cast<std::int64_t>(i), off);
  return v;
}
std::vector<float> norm_w(std::int64_t off) {  // a norm weight near 1, as a real RMSNorm/LayerNorm weight
  std::vector<float> w = gen(DIM, off);
  for (float& v : w) v += 1.0f;
  return w;
}
wan22::LinearWeights lin(std::uint32_t out, std::uint32_t in, std::int64_t woff, std::int64_t boff) {
  wan22::LinearWeights lw;
  lw.out = out;
  lw.in = in;
  lw.weight = gen(static_cast<std::size_t>(out) * in, woff);
  lw.bias = gen(out, boff);
  return lw;
}

// The block weights, each tensor at the distinct offset the numpy reference uses (model.py:818).
wan22::BlockWeights make_block_weights() {
  wan22::BlockWeights w;
  w.self_q = lin(DIM, DIM, 1, 2);
  w.self_k = lin(DIM, DIM, 3, 4);
  w.self_v = lin(DIM, DIM, 5, 6);
  w.self_o = lin(DIM, DIM, 7, 8);
  w.self_norm_q.weight = norm_w(9);
  w.self_norm_k.weight = norm_w(10);
  w.norm3.weight = norm_w(11);
  w.norm3.bias = gen(DIM, 12);
  w.cross_q = lin(DIM, DIM, 13, 14);
  w.cross_k = lin(DIM, DIM, 15, 16);
  w.cross_v = lin(DIM, DIM, 17, 18);
  w.cross_o = lin(DIM, DIM, 19, 20);
  w.cross_norm_q.weight = norm_w(21);
  w.cross_norm_k.weight = norm_w(22);
  w.ffn_up = lin(FFN, DIM, 23, 24);
  w.ffn_down = lin(DIM, FFN, 25, 26);
  w.modulation = gen(6 * DIM, 27);
  return w;
}
wan22::BlockConfig make_cfg() {
  wan22::BlockConfig c;
  c.dim = DIM;
  c.ffn_dim = FFN;
  c.num_heads = HEADS;
  c.eps = EPS;
  return c;
}

// The independent NumPy float64 block output, rounded to float32. 4 tokens x 256 dim.
constexpr std::array<float, 1024> kGolden = {
    -8.316312570e-01f, 5.775279964e-01f, 6.989951348e-02f, -7.993491687e-02f, 3.732190084e-01f, -4.256737271e-01f, 7.402917493e-02f, 6.354534807e-01f,
    -7.287179394e-01f, -1.114641068e-01f, 4.768503511e-01f, -1.100261970e+00f, 4.451827459e-01f, 3.094427203e-01f, -3.418498304e-01f, 3.713932368e-01f,
    -3.634518592e-02f, -6.025467105e-01f, 5.659718337e-01f, -7.884026119e-01f, -1.577904658e-01f, 7.597791671e-01f, -8.174757698e-01f, 2.571403107e-02f,
    3.877929084e-01f, -8.330372509e-01f, 3.717615010e-01f, 2.029125828e-01f, -3.631376922e-01f, 2.064286613e-01f, -5.540508467e-01f, -2.188069704e-01f,
    5.404623300e-01f, -8.541204851e-01f, 1.126182207e-01f, 5.906264304e-01f, -4.308292395e-01f, 2.542296259e-01f, 5.117201093e-01f, -3.078016659e-01f,
    1.093570290e-01f, -7.512135507e-02f, -3.380714212e-01f, 3.296951886e-01f, 1.782191772e-01f, 6.391445276e-02f, 8.638954402e-01f, -1.715176899e-01f,
    1.710476382e-01f, 6.373132959e-01f, -4.311873154e-01f, -2.220499443e-02f, 2.464953381e-01f, -2.108701004e-01f, 2.246383143e-01f, 5.568051209e-02f,
    -2.464277878e-01f, 6.568711793e-01f, -2.216858802e-01f, 1.235005483e-01f, 9.955551464e-01f, -5.771734830e-01f, -1.305234941e-01f, 7.568794229e-02f,
    -2.843218969e-01f, 3.232082121e-02f, -5.318077027e-02f, -2.553961319e-01f, 3.922553054e-01f, -8.932141918e-02f, 7.521937136e-02f, 1.172942678e+00f,
    -3.595268931e-01f, 1.277812454e-01f, -3.988420253e-02f, -5.312092862e-01f, -2.370914442e-01f, 1.304864441e-01f, -2.460025086e-01f, 3.392198124e-01f,
    -9.009660751e-02f, -8.904860515e-02f, 5.322446314e-01f, -5.728019098e-01f, 3.457828759e-01f, 1.582742719e-01f, -9.371177266e-01f, -3.446213853e-01f,
    2.979653313e-01f, -4.538421279e-01f, 4.346294446e-01f, 5.563702190e-02f, 1.227915734e-02f, 6.040484787e-01f, -5.378620155e-01f, 1.867532280e-01f,
    4.596628941e-01f, -7.583360964e-01f, 1.647820070e-01f, 2.779543529e-01f, -8.198312570e-01f, 5.641279964e-01f, 2.666995135e-01f, -9.613491687e-02f,
    3.822190084e-01f, -4.224737271e-01f, 7.462917493e-02f, 6.308534807e-01f, -7.389179394e-01f, -9.646410685e-02f, 4.770503511e-01f, -1.085661970e+00f,
    4.345827459e-01f, 3.062427203e-01f, -3.408498304e-01f, 3.775932368e-01f, -2.774518592e-02f, -6.191467105e-01f, 5.641718337e-01f, -8.014026119e-01f,
    -1.455904658e-01f, 5.629791671e-01f, -8.200757698e-01f, 1.791403107e-02f, 3.845929084e-01f, -8.348372509e-01f, 3.751615010e-01f, 2.143125828e-01f,
    -3.769376922e-01f, 4.074286613e-01f, -5.698508467e-01f, -2.094069704e-01f, 5.436623300e-01f, -8.539204851e-01f, 1.076182207e-01f, 5.808264304e-01f,
    -4.154292395e-01f, 2.548296259e-01f, 5.259201093e-01f, -3.188016659e-01f, 1.061570290e-01f, -7.372135507e-02f, -3.314714212e-01f, 3.328951886e-01f,
    -1.039864764e+00f, 6.171445276e-02f, 8.512954402e-01f, -1.589176899e-01f, -2.575236179e-02f, 6.343132959e-01f, -4.393873154e-01f, -2.540499443e-02f,
    2.450953381e-01f, -2.070701004e-01f, 2.356383143e-01f, 4.148051209e-02f, -4.582778779e-02f, 6.414711793e-01f, -2.118858802e-01f, 1.267005483e-01f,
    9.953551464e-01f, -5.825734830e-01f, -1.399234941e-01f, 9.148794229e-02f, -2.833218969e-01f, 4.612082121e-02f, -6.458077027e-02f, -5.859613192e-02f,
    3.940553054e-01f, -8.232141918e-02f, 7.841937136e-02f, 1.175542678e+00f, -3.621268931e-01f, 1.155812454e-01f, -2.688420253e-02f, -7.280092862e-01f,
    -2.145714899e-01f, 1.218864441e-01f, -2.492025086e-01f, 3.382198124e-01f, -8.589660751e-02f, -7.844860515e-02f, 5.176446314e-01f, -3.726019098e-01f,
    3.307828759e-01f, 1.684742719e-01f, -9.339177266e-01f, -3.452213853e-01f, 2.921653313e-01f, -4.628421279e-01f, 4.508294446e-01f, 5.703702190e-02f,
    2.567915734e-02f, 5.922484787e-01f, -3.410620155e-01f, 1.889532280e-01f, 4.670628941e-01f, -7.551360964e-01f, 1.669820070e-01f, 2.749543529e-01f,
    -8.316312570e-01f, 5.775279964e-01f, 6.989951348e-02f, -7.993491687e-02f, 3.732190084e-01f, -4.256737271e-01f, 7.402917493e-02f, 6.354534807e-01f,
    -7.287179394e-01f, -1.114641068e-01f, 4.768503511e-01f, -1.100261970e+00f, 4.451827459e-01f, 3.094427203e-01f, -3.418498304e-01f, 3.713932368e-01f,
    -3.634518592e-02f, -6.025467105e-01f, 5.659718337e-01f, -7.884026119e-01f, -1.577904658e-01f, 7.597791671e-01f, -8.174757698e-01f, 2.571403107e-02f,
    3.877929084e-01f, -8.330372509e-01f, 3.717615010e-01f, 2.029125828e-01f, -3.631376922e-01f, 2.064286613e-01f, -5.540508467e-01f, -2.188069704e-01f,
    5.404623300e-01f, -8.541204851e-01f, 1.126182207e-01f, 5.906264304e-01f, -4.308292395e-01f, 2.542296259e-01f, 5.117201093e-01f, -3.078016659e-01f,
    1.093570290e-01f, -7.512135507e-02f, -3.380714212e-01f, 3.296951886e-01f, 1.782191772e-01f, 6.391445276e-02f, 8.638954402e-01f, -1.715176899e-01f,
    1.710476382e-01f, 6.373132959e-01f, -4.311873154e-01f, -2.220499443e-02f, 2.464953381e-01f, -2.108701004e-01f, 2.246383143e-01f, 5.568051209e-02f,
    -4.202942984e-01f, -7.762996889e-02f, -1.315430108e-01f, -5.243566819e-01f, 6.307933693e-01f, -1.539527062e-01f, -8.505338029e-01f, 3.884958548e-01f,
    -3.985908200e-02f, 2.389661371e-01f, 4.158779233e-01f, -2.972254773e-01f, 3.009029182e-01f, -1.416714456e-01f, -2.053858288e-01f, 4.932263019e-01f,
    -1.676972732e-01f, -4.844911909e-01f, 7.974360563e-01f, -6.138549915e-02f, 2.887795629e-02f, 4.203944029e-01f, -1.106573841e-01f, 2.669017926e-01f,
    5.032133732e-02f, 7.841677894e-02f, 3.701218084e-01f, -4.157674378e-01f, -6.926591272e-01f, 7.000006548e-01f, -3.226930216e-01f, -1.310951355e-01f,
    5.967024172e-01f, 1.533667223e-01f, -8.205333765e-02f, 1.497285701e-01f, -4.375118467e-01f, 4.738652418e-01f, -4.162173862e-01f, -9.194554881e-01f,
    4.863142739e-01f, -5.943865841e-01f, -3.466224384e-01f, 1.068344067e+00f, -3.414664646e-01f, -3.135357511e-01f, 3.502137836e-01f, -3.608214376e-01f,
    3.018633441e-01f, -1.821862924e-01f, -8.059994218e-01f, 4.296735856e-01f, -2.391767156e-01f, -4.453583121e-01f, 9.542079404e-01f, 2.081279247e-01f,
    -4.606768604e-01f, 8.163089797e-01f, -2.115654563e-01f, -2.162728124e-01f, -2.603274594e-02f, -4.472830569e-01f, 2.530275654e-01f, 1.782204357e-01f,
    -5.259328049e-01f, 4.644022459e-01f, 2.903652709e-01f, -5.905536858e-01f, 1.379100922e+00f, -6.010614276e-02f, -4.663494585e-01f, 2.972808397e-01f,
    -3.551198497e-01f, -5.177510440e-02f, 5.685764153e-01f, -3.129468601e-01f, 3.869533844e-01f, -5.371858387e-02f, -5.854574970e-01f, 1.187405716e+00f,
    2.219876092e-01f, -6.052585853e-01f, 1.820892924e-01f, -2.233122692e-01f, -3.390922872e-01f, 4.772272766e-01f, -2.706542671e-01f, 1.167452368e-01f,
    -7.632550492e-02f, -5.254101218e-01f, 3.013383299e-01f, 2.617339989e-01f, -8.494849333e-01f, 5.283280459e-01f, -1.597458210e-01f, -6.606189329e-01f,
    2.945750221e-01f, -1.602182619e-01f, -6.391904072e-01f, 2.134488763e-01f, -2.084942984e-01f, 1.089700311e-01f, 6.525698917e-02f, -7.405566819e-01f,
    4.397933693e-01f, -1.507527062e-01f, -6.499338029e-01f, 5.838958548e-01f, -5.005908200e-02f, 5.396613714e-02f, 2.160779233e-01f, -8.262547731e-02f,
    4.903029182e-01f, -1.448714456e-01f, -4.043858288e-01f, 2.994263019e-01f, -1.590972732e-01f, -3.010911909e-01f, 9.956360563e-01f, -2.743854991e-01f,
    -1.589220437e-01f, 2.235944029e-01f, 8.674261586e-02f, 4.591017926e-01f, 4.712133732e-02f, -1.233832211e-01f, 1.735218084e-01f, -2.043674378e-01f,
    -5.064591272e-01f, 9.010006548e-01f, -5.384930216e-01f, -3.216951355e-01f, 5.999024172e-01f, 3.535667223e-01f, 1.129466624e-01f, 1.399285701e-01f,
    -6.221118467e-01f, 2.744652418e-01f, -2.020173862e-01f, -7.304554881e-01f, 4.831142739e-01f, -7.929865841e-01f, -5.400224384e-01f, 1.071544067e+00f,
    -6.466180816e-03f, -1.157357511e-01f, 1.376137836e-01f, -5.482214376e-01f, 1.050633441e-01f, 1.481370760e-02f, -6.141994218e-01f, 4.264735856e-01f,
    -4.405767156e-01f, -6.415583121e-01f, 9.652079404e-01f, 3.939279247e-01f, -2.600768604e-01f, 6.009089797e-01f, -4.017654563e-01f, -2.130728124e-01f,
    1.737672541e-01f, -2.526830569e-01f, 2.436275654e-01f, -5.979564277e-03f, -7.249328049e-01f, 6.782022459e-01f, 4.789652709e-01f, -3.937536858e-01f,
    1.180900922e+00f, -2.531061428e-01f, -4.631494585e-01f, 4.998808397e-01f, -1.577198497e-01f, -2.639751044e-01f, 3.815764153e-01f, -5.097468601e-01f,
    6.908253629e-01f, 1.376814161e-01f, -5.886574970e-01f, 9.864057165e-01f, 2.618760923e-02f, -5.946585853e-01f, 3.674892924e-01f, -2.311226917e-02f,
    -5.540922872e-01f, 2.874272766e-01f, -2.674542671e-01f, 3.161452368e-01f, 1.178744951e-01f, -5.344101218e-01f, 1.175383299e-01f, 6.313399886e-02f,
    -6.360849333e-01f, 7.165280459e-01f, 3.705417905e-02f, -8.584189329e-01f, 1.019750221e-01f, -1.570182619e-01f, -4.369904072e-01f, 4.104488763e-01f,
    -4.202942984e-01f, -7.762996889e-02f, -1.315430108e-01f, -5.243566819e-01f, 6.307933693e-01f, -1.539527062e-01f, -8.505338029e-01f, 3.884958548e-01f,
    -3.985908200e-02f, 2.389661371e-01f, 4.158779233e-01f, -2.972254773e-01f, 3.009029182e-01f, -1.416714456e-01f, -2.053858288e-01f, 4.932263019e-01f,
    -1.676972732e-01f, -4.844911909e-01f, 7.974360563e-01f, -6.138549915e-02f, 2.887795629e-02f, 4.203944029e-01f, -1.106573841e-01f, 2.669017926e-01f,
    5.032133732e-02f, 7.841677894e-02f, 3.701218084e-01f, -4.157674378e-01f, -6.926591272e-01f, 7.000006548e-01f, -3.226930216e-01f, -1.310951355e-01f,
    5.967024172e-01f, 1.533667223e-01f, -8.205333765e-02f, 1.497285701e-01f, -4.375118467e-01f, 4.738652418e-01f, -4.162173862e-01f, -9.194554881e-01f,
    4.863142739e-01f, -5.943865841e-01f, -3.466224384e-01f, 1.068344067e+00f, -3.414664646e-01f, -3.135357511e-01f, 3.502137836e-01f, -3.608214376e-01f,
    3.018633441e-01f, -1.821862924e-01f, -8.059994218e-01f, 4.296735856e-01f, -2.391767156e-01f, -4.453583121e-01f, 9.542079404e-01f, 2.081279247e-01f,
    -8.417567006e-01f, 3.312914723e-01f, -1.251840791e-02f, -6.831933975e-01f, 8.128213016e-01f, -1.027779899e-01f, -4.303672850e-01f, 6.418184770e-01f,
    -8.249213230e-02f, -3.803954295e-01f, 3.214783018e-01f, -6.647851893e-01f, -1.328824947e-01f, 2.907710741e-02f, -7.990001220e-01f, 5.851356599e-01f,
    8.399905106e-02f, -3.168885707e-01f, 9.197207303e-01f, 1.296783754e-01f, -4.140278543e-01f, 3.310884936e-01f, -3.564782940e-01f, -2.698357221e-01f,
    2.572018015e-01f, -8.475546242e-01f, 3.566878382e-01f, -7.746990802e-02f, -2.472260558e-01f, 7.750681272e-01f, 4.926543786e-01f, -4.930272746e-01f,
    2.905253678e-01f, -1.836898393e-01f, -1.742966300e-01f, 2.189094624e-01f, -8.809609246e-02f, 2.303479875e-01f, -7.367137386e-02f, -2.315376892e-01f,
    5.209193271e-01f, 4.019631913e-01f, -4.162076713e-01f, 6.722339590e-01f, -5.936912422e-01f, -3.003849965e-01f, 1.143677288e-01f, -1.494738819e-01f,
    1.343057987e-01f, 1.050483303e-01f, -2.518417953e-01f, 3.938842041e-01f, 1.950965855e-01f, -4.013485030e-01f, 5.223149528e-01f, -6.690427270e-01f,
    -3.954043453e-01f, 3.506322585e-01f, -1.260265832e-01f, -1.813978304e-01f, 4.686670916e-02f, -2.035257914e-01f, 5.997784698e-01f, -1.946259301e-01f,
    -5.039279090e-01f, 2.417029943e-01f, -4.063719751e-01f, -4.973267719e-01f, 9.313289550e-01f, -3.645680363e-01f, -3.971421387e-01f, -2.638887480e-01f,
    -1.832639962e-01f, 5.498473195e-01f, 1.348721031e-01f, -4.465992479e-01f, 2.319141906e-01f, -1.539669078e-01f, -5.428709502e-01f, 7.447545652e-01f,
    -2.910103584e-01f, -5.127814160e-01f, 7.949115863e-01f, -1.018593578e-01f, 2.229009692e-01f, 4.192471413e-01f, -5.325554904e-01f, 7.418970200e-01f,
    -7.737441133e-02f, -7.693181288e-01f, 6.505519928e-01f, -6.078646201e-02f, -7.934458725e-01f, 9.690075016e-01f, -1.164448304e-01f, -2.135126726e-01f,
    5.518092585e-01f, -4.278541104e-01f, 7.047010539e-01f, 2.000369523e-01f, -6.299567006e-01f, 3.178914723e-01f, -1.571840791e-02f, -8.993933975e-01f,
    8.218213016e-01f, 1.004220101e-01f, -2.297672850e-01f, 6.372184770e-01f, -2.926921323e-01f, -3.653954295e-01f, 3.216783018e-01f, -4.501851893e-01f,
    -1.434824947e-01f, -1.741228926e-01f, -9.980001220e-01f, 5.913356599e-01f, 2.925990511e-01f, -3.334885707e-01f, 9.179207303e-01f, -8.332162457e-02f,
    -4.018278543e-01f, 3.342884936e-01f, -1.590782940e-01f, -2.776357221e-01f, 5.400180145e-02f, -1.049354624e+00f, 3.600878382e-01f, 1.339300920e-01f,
    -2.610260558e-01f, 7.760681272e-01f, 2.768543786e-01f, -4.836272746e-01f, 4.937253678e-01f, 1.651016074e-02f, -1.792966300e-01f, 9.109462395e-03f,
    -7.269609246e-02f, 2.309479875e-01f, 1.405286261e-01f, -2.425376892e-01f, 3.177193271e-01f, 2.033631913e-01f, -4.096076713e-01f, 8.754339590e-01f,
    1.741250560e-01f, -3.025849965e-01f, -9.823227121e-02f, -1.368738819e-01f, 1.375057987e-01f, 3.020483303e-01f, -2.600417953e-01f, 1.906842041e-01f,
    -6.303414479e-03f, -3.975485030e-01f, 7.333149528e-01f, -6.832427270e-01f, -3.948043453e-01f, 1.352322585e-01f, -1.162265832e-01f, 2.180216960e-02f,
    2.466667092e-01f, -2.089257914e-01f, 3.903784698e-01f, -1.788259301e-01f, -5.029279090e-01f, 4.555029943e-01f, -4.177719751e-01f, -5.005267719e-01f,
    7.331289550e-01f, -3.575680363e-01f, -1.939421387e-01f, -2.612887480e-01f, -1.858639962e-01f, 3.376473195e-01f, 1.478721031e-01f, -4.433992479e-01f,
    4.326805700e-01f, -1.625669078e-01f, -7.460709502e-01f, 5.437545652e-01f, -2.868103584e-01f, -3.021814160e-01f, 7.803115863e-01f, -1.016593578e-01f,
    7.900969167e-03f, 4.294471413e-01f, -3.293554904e-01f, 9.412970200e-01f, -8.317441133e-02f, -9.783181288e-01f, 6.667519928e-01f, -5.938646201e-02f,
    -5.800458725e-01f, 9.572075016e-01f, -1.196448304e-01f, -4.113126726e-01f, 5.592092585e-01f, -2.246541104e-01f, 9.069010539e-01f, 1.970369523e-01f,
    -8.417567006e-01f, 3.312914723e-01f, -1.251840791e-02f, -6.831933975e-01f, 8.128213016e-01f, -1.027779899e-01f, -4.303672850e-01f, 6.418184770e-01f,
    -8.249213230e-02f, -3.803954295e-01f, 3.214783018e-01f, -6.647851893e-01f, -1.328824947e-01f, 2.907710741e-02f, -7.990001220e-01f, 5.851356599e-01f,
    8.399905106e-02f, -3.168885707e-01f, 9.197207303e-01f, 1.296783754e-01f, -4.140278543e-01f, 3.310884936e-01f, -3.564782940e-01f, -2.698357221e-01f,
    2.572018015e-01f, -8.475546242e-01f, 3.566878382e-01f, -7.746990802e-02f, -2.472260558e-01f, 7.750681272e-01f, 4.926543786e-01f, -4.930272746e-01f,
    2.905253678e-01f, -1.836898393e-01f, -1.742966300e-01f, 2.189094624e-01f, -8.809609246e-02f, 2.303479875e-01f, -7.367137386e-02f, -2.315376892e-01f,
    5.209193271e-01f, 4.019631913e-01f, -4.162076713e-01f, 6.722339590e-01f, -5.936912422e-01f, -3.003849965e-01f, 1.143677288e-01f, -1.494738819e-01f,
    1.343057987e-01f, 1.050483303e-01f, -2.518417953e-01f, 3.938842041e-01f, 1.950965855e-01f, -4.013485030e-01f, 5.223149528e-01f, -6.690427270e-01f,
    -1.739702352e-01f, 6.573177786e-01f, -3.837400740e-01f, -9.710294146e-02f, 7.178162704e-01f, -5.306989750e-01f, -2.411340415e-01f, 9.500213094e-01f,
    -5.070403129e-01f, -4.870959736e-01f, 3.288281900e-01f, -3.637270308e-01f, 3.963990054e-01f, -1.124868351e-01f, -1.596290989e-02f, 5.244009421e-01f,
    -4.896087079e-01f, -7.661356995e-01f, 1.018005492e+00f, -6.435934431e-01f, -4.776095789e-01f, 6.525804183e-01f, -4.777676014e-01f, -7.529034718e-02f,
    1.634443377e-01f, -3.202484489e-02f, 4.812591789e-01f, -2.255814095e-01f, -6.014210832e-01f, 5.783702836e-01f, -7.966145655e-01f, -3.956340294e-01f,
    1.108544359e+00f, -5.885615601e-01f, -5.786260501e-01f, 4.663706494e-01f, 3.088839338e-02f, 1.593780184e-01f, 3.455051943e-02f, -2.458802703e-01f,
    2.838719850e-01f, -5.305567196e-01f, -5.036610105e-01f, 1.063132329e+00f, 3.470199615e-01f, -5.564502048e-01f, 8.040042369e-01f, -9.254994751e-02f,
    -1.100006692e-01f, 3.972294983e-01f, -3.349991175e-02f, 1.170005792e-01f, -1.725330914e-01f, -3.754483693e-01f, 6.239242969e-01f, 2.257322060e-01f,
    -4.803544042e-01f, 1.278467409e+00f, -1.296667538e-01f, -4.833561265e-01f, 8.413851055e-01f, -2.238500813e-01f, -2.714429685e-01f, -2.357615442e-01f,
    -1.213558631e-01f, 2.283430279e-01f, -4.586413570e-01f, -4.229863215e-01f, 1.197121746e+00f, 7.148215996e-02f, -4.456908308e-01f, 1.202703664e+00f,
    -3.814918693e-01f, -3.333109912e-01f, -7.584879277e-02f, -3.535073485e-03f, -8.060234321e-02f, -3.482987385e-01f, -3.368756554e-01f, 7.482828815e-01f,
    -5.758338451e-02f, -3.800747790e-01f, 9.932982593e-01f, -4.159535333e-01f, -3.766862029e-01f, -1.351426940e-02f, -2.921885561e-01f, -4.538699669e-01f,
    -2.687241896e-01f, -1.898314559e-01f, 5.661298992e-01f, -3.737250324e-01f, -1.573116324e-01f, 1.174678656e+00f, -3.850556416e-01f, -3.609500072e-01f,
    3.051565997e-01f, -4.812337912e-01f, -5.547684585e-01f, -5.220222753e-02f, -1.621702352e-01f, 6.439177786e-01f, -1.869400740e-01f, -1.133029415e-01f,
    7.268162704e-01f, -5.274989750e-01f, -2.405340415e-01f, 1.145421309e+00f, -5.172403129e-01f, -4.720959736e-01f, 1.290281900e-01f, -3.491270308e-01f,
    3.857990054e-01f, -1.156868351e-01f, -1.496290989e-02f, 3.306009421e-01f, -4.810087079e-01f, -7.827356995e-01f, 1.216205492e+00f, -6.565934431e-01f,
    -4.654095789e-01f, 4.557804183e-01f, -4.803676014e-01f, -8.309034718e-02f, 1.602443377e-01f, -3.382484489e-02f, 2.846591789e-01f, -2.141814095e-01f,
    -6.152210832e-01f, 7.793702836e-01f, -8.124145655e-01f, -3.862340294e-01f, 1.111744359e+00f, -5.883615601e-01f, -3.836260501e-01f, 4.565706494e-01f,
    4.628839338e-02f, -4.002198156e-02f, 4.875051943e-02f, -2.568802703e-01f, 2.806719850e-01f, -5.291567196e-01f, -4.970610105e-01f, 1.066332329e+00f,
    -9.365522659e-01f, -3.586502048e-01f, 7.914042369e-01f, -7.994994751e-02f, -3.068006692e-01f, 3.942294983e-01f, -4.169991175e-02f, 1.138005792e-01f,
    -1.739330914e-01f, -5.716483693e-01f, 6.349242969e-01f, 2.115322060e-01f, -2.797544042e-01f, 1.263067409e+00f, -1.198667538e-01f, -4.801561265e-01f,
    8.411851055e-01f, -2.925008134e-02f, -2.808429685e-01f, -2.199615442e-01f, -3.203558631e-01f, 2.421430279e-01f, -4.700413570e-01f, -2.261863215e-01f,
    1.198921746e+00f, 7.848215996e-02f, -4.424908308e-01f, 1.205303664e+00f, -1.840918693e-01f, -3.455109912e-01f, -6.284879277e-02f, -2.003350735e-01f,
    -4.565802050e-02f, -3.568987385e-01f, -3.400756554e-01f, 7.472828815e-01f, -2.533833845e-01f, -3.694747790e-01f, 9.786982593e-01f, -2.157535333e-01f,
    -3.916862029e-01f, -3.314269400e-03f, -2.889885561e-01f, -4.544699669e-01f, -7.452418964e-02f, -1.988314559e-01f, 5.823298992e-01f, -5.723250324e-01f,
    -1.439116324e-01f, 1.162878656e+00f, -1.882556416e-01f, -3.587500072e-01f, 3.125565997e-01f, -4.780337912e-01f, -5.525684585e-01f, 1.447977725e-01f,
    -1.739702352e-01f, 6.573177786e-01f, -3.837400740e-01f, -9.710294146e-02f, 7.178162704e-01f, -5.306989750e-01f, -2.411340415e-01f, 9.500213094e-01f,
    -5.070403129e-01f, -4.870959736e-01f, 3.288281900e-01f, -3.637270308e-01f, 3.963990054e-01f, -1.124868351e-01f, -1.596290989e-02f, 5.244009421e-01f,
    -4.896087079e-01f, -7.661356995e-01f, 1.018005492e+00f, -6.435934431e-01f, -4.776095789e-01f, 6.525804183e-01f, -4.777676014e-01f, -7.529034718e-02f,
    1.634443377e-01f, -3.202484489e-02f, 4.812591789e-01f, -2.255814095e-01f, -6.014210832e-01f, 5.783702836e-01f, -7.966145655e-01f, -3.956340294e-01f,
    1.108544359e+00f, -5.885615601e-01f, -5.786260501e-01f, 4.663706494e-01f, 3.088839338e-02f, 1.593780184e-01f, 3.455051943e-02f, -2.458802703e-01f,
    2.838719850e-01f, -5.305567196e-01f, -5.036610105e-01f, 1.063132329e+00f, 3.470199615e-01f, -5.564502048e-01f, 8.040042369e-01f, -9.254994751e-02f,
    -1.100006692e-01f, 3.972294983e-01f, -3.349991175e-02f, 1.170005792e-01f, -1.725330914e-01f, -3.754483693e-01f, 6.239242969e-01f, 2.257322060e-01f,
};

// The width-section rotary values of token (t=0,y=0,x=1) for the real split, computed independently in
// numpy (posemb_layers.get_rotary_pos_embed math): 21 frequency pairs, freqs[j] = 10000^(-2j/42).
constexpr std::array<double, 21> kWidthCos = {
    0.5403023058681398, 0.7991318234488384, 0.914730365398956,  0.9642310107383797, 0.9850694158908927,
    0.9937804723778123, 0.9974113802573314, 0.9989229760406304, 0.9995519582099323, 0.9998136261034769,
    0.9999224752127112, 0.9999677528394595, 0.9999865865510105, 0.9999944205852258, 0.9999976792064809,
    0.9999990346512909, 0.9999995984571658, 0.9999998329757555, 0.9999999305252261, 0.9999999711015357,
    0.9999999879795041};
constexpr std::array<double, 21> kWidthSin = {
    0.8414709848078965,  0.6011558273454018,  0.4040647950726373,  0.26506330928750343, 0.1721576192806334,
    0.11135696080861825, 0.07190645682527372, 0.04639922346473128, 0.02993130198788343, 0.019305777835066436,
    0.012451649066890157, 0.008030770897091899, 0.005179451521004037, 0.00334047877086051, 0.0021544330233656045,
    0.0013894950472572148, 0.0008961503819989976, 0.0005779692562370364, 0.0003727593633990364, 0.00024040991603517138,
    0.0001550515773619969};

}  // namespace

ZT_TEST(wan22_block, rms_norm_matches_the_reference) {
  // x=[3,4]: mean(x^2)=12.5, rsqrt=0.28284271247461906. weight=[1,1] then [2,0.5].
  const float x[2] = {3.0f, 4.0f};
  const float ones[2] = {1.0f, 1.0f};
  float out[2];
  wan22::rms_norm(x, ones, 0.0f, 1, 2, out);
  ZT_CHECK_NEAR(out[0], 0.848528137423857, 1e-6);
  ZT_CHECK_NEAR(out[1], 1.131370849898476, 1e-6);

  const float w[2] = {2.0f, 0.5f};
  wan22::rms_norm(x, w, 0.0f, 1, 2, out);
  ZT_CHECK_NEAR(out[0], 1.697056274847714, 1e-6);
  ZT_CHECK_NEAR(out[1], 0.565685424949238, 1e-6);

  // Two rows normalize independently: row 1 is [3,4] again, row 0 is [0,0] (rsqrt(eps) finite, out 0).
  const float xr[4] = {0.0f, 0.0f, 3.0f, 4.0f};
  float orow[4];
  wan22::rms_norm(xr, ones, 1e-6f, 2, 2, orow);
  ZT_CHECK_NEAR(orow[0], 0.0, 1e-6);
  ZT_CHECK_NEAR(orow[1], 0.0, 1e-6);
  ZT_CHECK_NEAR(orow[2], 0.848528137423857, 1e-5);
  ZT_CHECK_NEAR(orow[3], 1.131370849898476, 1e-5);
}

ZT_TEST(wan22_block, layer_norm_no_affine_and_affine) {
  // x=[1,2,3,4]: mean 2.5, var 1.25, rsqrt 0.8944271909999159.
  const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  float out[4];
  wan22::layer_norm(x, nullptr, nullptr, 0.0f, 1, 4, out);
  ZT_CHECK_NEAR(out[0], -1.3416407864998738, 1e-6);
  ZT_CHECK_NEAR(out[1], -0.4472135954999579, 1e-6);
  ZT_CHECK_NEAR(out[2], 0.4472135954999579, 1e-6);
  ZT_CHECK_NEAR(out[3], 1.3416407864998738, 1e-6);

  // Affine: weight 1, bias 10 shifts every element by 10.
  const float w[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  const float b[4] = {10.0f, 10.0f, 10.0f, 10.0f};
  wan22::layer_norm(x, w, b, 0.0f, 1, 4, out);
  ZT_CHECK_NEAR(out[0], 8.658359213500126, 1e-6);
  ZT_CHECK_NEAR(out[3], 11.341640786499874, 1e-6);
}

ZT_TEST(wan22_block, gelu_tanh_matches_the_reference) {
  ZT_CHECK_NEAR(wan22::gelu_tanh(0.0f), 0.0, 1e-7);
  ZT_CHECK_NEAR(wan22::gelu_tanh(1.0f), 0.8411919906082768, 1e-6);
  ZT_CHECK_NEAR(wan22::gelu_tanh(-1.0f), -0.1588080093917233, 1e-6);
  ZT_CHECK_NEAR(wan22::gelu_tanh(2.0f), 1.954597694087775, 1e-6);
}

ZT_TEST(wan22_block, rope_tiny_split_rotates_only_the_position_axis) {
  // Split [2,2,2], head_dim 6, grid (1,1,2): token 0 at (0,0,0) is identity; token 1 at (0,0,1) rotates
  // only the width pair (cols 4,5) by angle 1 (freq 10000^0 = 1). cos(1)=0.5403023, sin(1)=0.8414710.
  const std::uint32_t dims[3] = {2, 2, 2};
  const wan22::RopeTables t = wan22::rope_tables(1, 1, 2, dims, 6);
  ZT_REQUIRE_EQ(t.tokens, 2u);
  ZT_REQUIRE_EQ(t.head_dim, 6u);
  // token 1 table: cols 0..3 identity, cols 4,5 the rotation.
  ZT_CHECK_NEAR(t.cos[6 + 4], 0.5403023058681398, 1e-6);
  ZT_CHECK_NEAR(t.cos[6 + 5], 0.5403023058681398, 1e-6);
  ZT_CHECK_NEAR(t.sin[6 + 4], 0.8414709848078965, 1e-6);
  ZT_CHECK_NEAR(t.cos[6 + 0], 1.0, 1e-7);
  ZT_CHECK_NEAR(t.sin[6 + 0], 0.0, 1e-7);

  // x at token 1, one head: [1,0, 0,1, 1,1]. Only the last pair moves.
  float x[12] = {1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1};  // token0 then token1, identical
  wan22::apply_rope(x, 2, 1, 6, t);
  // token 0 unchanged.
  ZT_CHECK_NEAR(x[0], 1.0, 1e-7);
  ZT_CHECK_NEAR(x[4], 1.0, 1e-7);
  // token 1: cols 0..3 unchanged, cols 4,5 rotated: (1*cos - 1*sin, 1*cos + 1*sin).
  ZT_CHECK_NEAR(x[6 + 0], 1.0, 1e-7);
  ZT_CHECK_NEAR(x[6 + 3], 1.0, 1e-7);
  ZT_CHECK_NEAR(x[6 + 4], 0.5403023058681398 - 0.8414709848078965, 1e-6);
  ZT_CHECK_NEAR(x[6 + 5], 0.5403023058681398 + 0.8414709848078965, 1e-6);
}

ZT_TEST(wan22_block, rope_real_split_matches_the_numpy_table) {
  // The real [44,42,42] split, head_dim 128, grid (1,1,2). Token 1 (t=0,y=0,x=1): the time (44) and
  // height (42) sections sit at coordinate 0, so cols 0..85 are cos=1/sin=0; the width section (cols
  // 86..127) rotates by freqs[j]=10000^(-2j/42). This pins the section order, the dims and the freq formula.
  const wan22::RopeTables t = wan22::rope_tables(1, 1, 2, wan22::kRopeDims, 128);
  ZT_REQUIRE_EQ(t.tokens, 2u);
  ZT_REQUIRE_EQ(t.head_dim, 128u);
  ZT_REQUIRE_EQ(t.cos.size(), 256u);
  for (std::uint32_t c = 0; c < 86; ++c) {
    ZT_CHECK_NEAR(t.cos[128 + c], 1.0, 1e-7);
    ZT_CHECK_NEAR(t.sin[128 + c], 0.0, 1e-7);
  }
  for (std::uint32_t j = 0; j < 21; ++j) {
    ZT_CHECK_NEAR(t.cos[128 + 86 + 2 * j], kWidthCos[j], 1e-6);
    ZT_CHECK_NEAR(t.cos[128 + 86 + 2 * j + 1], kWidthCos[j], 1e-6);
    ZT_CHECK_NEAR(t.sin[128 + 86 + 2 * j], kWidthSin[j], 1e-6);
    ZT_CHECK_NEAR(t.sin[128 + 86 + 2 * j + 1], kWidthSin[j], 1e-6);
  }
  // The split sums to head_dim 128.
  ZT_CHECK_EQ(wan22::kRopeDims[0] + wan22::kRopeDims[1] + wan22::kRopeDims[2], 128u);
}

ZT_TEST(wan22_block, rope_token_zero_is_identity_across_heads) {
  // Grid (1,1,1): the single token sits at (0,0,0), every angle 0, so RoPE leaves q unchanged for all heads.
  const wan22::RopeTables t = wan22::rope_tables(1, 1, 1, wan22::kRopeDims, 128);
  ZT_REQUIRE_EQ(t.tokens, 1u);
  std::vector<float> x(2 * 128);  // 2 heads
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(i % 7) - 3.0f;
  const std::vector<float> before = x;
  wan22::apply_rope(x.data(), 1, 2, 128, t);
  for (std::size_t i = 0; i < x.size(); ++i) ZT_CHECK_NEAR(x[i], before[i], 1e-6);
}

ZT_TEST(wan22_block, sdpa_matches_the_reference) {
  // heads 1, head_dim 2, Sq 1, Sk 2. q=[1,0], k=[[1,0],[0,1]], v=[[1,2],[3,4]], scale 1/sqrt(2).
  const float q[2] = {1.0f, 0.0f};
  const float k[4] = {1.0f, 0.0f, 0.0f, 1.0f};
  const float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  float out[2];
  wan22::sdpa(q, k, v, 1, 2, 1, 2, out);
  ZT_CHECK_NEAR(out[0], 1.6604769013466862, 1e-6);
  ZT_CHECK_NEAR(out[1], 2.6604769013466862, 1e-6);

  // A zero query gives uniform weights: the output is the mean of the values.
  const float zq[2] = {0.0f, 0.0f};
  wan22::sdpa(zq, k, v, 1, 2, 1, 2, out);
  ZT_CHECK_NEAR(out[0], 2.0, 1e-6);
  ZT_CHECK_NEAR(out[1], 3.0, 1e-6);
}

ZT_TEST(wan22_block, linear_matmul_and_bias) {
  // x=[1,2], W=[[1,0],[0,1],[1,1]] ([out=3,in=2]), bias=[10,20,30]. y = x.W^T + bias = [11,22,33].
  const float x[2] = {1.0f, 2.0f};
  const float W[6] = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
  const float b[3] = {10.0f, 20.0f, 30.0f};
  float y[3];
  wan22::linear(x, W, b, 1, 2, 3, y);
  ZT_CHECK_NEAR(y[0], 11.0, 1e-6);
  ZT_CHECK_NEAR(y[1], 22.0, 1e-6);
  ZT_CHECK_NEAR(y[2], 33.0, 1e-6);
  // No bias: [1,2,3].
  wan22::linear(x, W, nullptr, 1, 2, 3, y);
  ZT_CHECK_NEAR(y[0], 1.0, 1e-6);
  ZT_CHECK_NEAR(y[1], 2.0, 1e-6);
  ZT_CHECK_NEAR(y[2], 3.0, 1e-6);
}

ZT_TEST(wan22_block, block_forward_matches_the_numpy_golden) {
  // The whole block (self-attn + 3D RoPE, cross-attn, FFN, modulation) against the independent numpy
  // float64 reference. Weights regenerate from the shared integer formula; only the output is baked.
  const wan22::BlockWeights w = make_block_weights();
  const wan22::BlockConfig cfg = make_cfg();
  const std::vector<float> e = gen(6 * DIM, 28);
  const std::vector<float> x_in = gen(kTokens * DIM, 29);
  const std::vector<float> context = gen(SC * DIM, 30);
  const std::vector<float> x_copy = x_in;
  std::vector<float> out(kTokens * DIM, 0.0f);

  const Status st = wan22::block_forward(w, cfg, x_in.data(), e.data(), context.data(), SC, kGridF, kGridH, kGridW, out.data());
  ZT_REQUIRE_OK(st);
  ZT_REQUIRE_EQ(out.size(), kGolden.size());

  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < out.size(); ++i) {
    const double d = static_cast<double>(out[i]) - static_cast<double>(kGolden[i]);
    num += d * d;
    den += static_cast<double>(kGolden[i]) * static_cast<double>(kGolden[i]);
  }
  const double rel_l2 = std::sqrt(num) / std::sqrt(den);
  ZT_CHECK_NEAR(rel_l2, 0.0, 1e-4);  // prints the actual rel L2 if it ever drifts past the gate

  // The residual stream is a copy: x_in must come back untouched.
  for (std::size_t i = 0; i < x_in.size(); ++i) ZT_CHECK_EQ(x_in[i], x_copy[i]);
}

ZT_TEST(wan22_block, temporal_rope_and_shared_time_match_multiframe_goldens) {
  const auto weights = make_block_weights();
  const auto cfg = make_cfg();
  const auto e = gen(6 * DIM, 28);
  const auto context = gen(SC * DIM, 30);
  for (const auto& golden : wan22_block_golden::cases) {
    const auto [frames, height, width] = golden.grid;
    const auto input = gen(static_cast<std::size_t>(frames) * height * width * DIM, 29);
    std::vector<float> output(input.size());
    ZT_REQUIRE_OK(wan22::block_forward(weights, cfg, input.data(), e.data(), context.data(), SC,
                                      frames, height, width, output.data()));
    ZT_REQUIRE_EQ(output.size(), golden.output.size());
    double error = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < output.size(); ++i) {
      const double difference = static_cast<double>(output[i]) - golden.output[i];
      error += difference * difference;
      norm += static_cast<double>(golden.output[i]) * golden.output[i];
    }
    ZT_CHECK_NEAR(std::sqrt(error / norm), 0.0, 1e-4);
  }
}

ZT_TEST(wan22_block, block_forward_cancel_before_start_leaves_output_untouched) {
  const wan22::BlockWeights w = make_block_weights();
  const wan22::BlockConfig cfg = make_cfg();
  const std::vector<float> e = gen(6 * DIM, 28);
  const std::vector<float> x_in = gen(kTokens * DIM, 29);
  const std::vector<float> context = gen(SC * DIM, 30);
  std::vector<float> out(kTokens * DIM, 123.0f);  // sentinel: a cancelled block must not write it
  const std::function<bool()> always = []() { return true; };
  const Status st =
      wan22::block_forward(w, cfg, x_in.data(), e.data(), context.data(), SC, kGridF, kGridH, kGridW, out.data(), &always);
  ZT_CHECK_ERR(st, Errc::Cancelled);
  for (float v : out) ZT_CHECK_EQ(v, 123.0f);
}

ZT_TEST(wan22_block, block_forward_cancel_between_stages_stops_promptly) {
  // The block asks the cancel before self-attn (call 1) and before cross-attn (call 2). A predicate
  // that turns true on the second ask must stop there: two asks, Errc::Cancelled, output untouched.
  const wan22::BlockWeights w = make_block_weights();
  const wan22::BlockConfig cfg = make_cfg();
  const std::vector<float> e = gen(6 * DIM, 28);
  const std::vector<float> x_in = gen(kTokens * DIM, 29);
  const std::vector<float> context = gen(SC * DIM, 30);
  std::vector<float> out(kTokens * DIM, 123.0f);
  int calls = 0;
  const std::function<bool()> after_self = [&]() { return ++calls >= 2; };
  const Status st =
      wan22::block_forward(w, cfg, x_in.data(), e.data(), context.data(), SC, kGridF, kGridH, kGridW, out.data(), &after_self);
  ZT_CHECK_ERR(st, Errc::Cancelled);
  ZT_CHECK_EQ(calls, 2);
  for (float v : out) ZT_CHECK_EQ(v, 123.0f);
}