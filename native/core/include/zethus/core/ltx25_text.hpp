// The LTX 2.5 text conditioning head: what the engine runs between the text encoder's hidden states and the two text contexts of the
// transformer (text_encoders/gemma: feature_extractor.py, embeddings_connector.py, base_encoder.postprocess_text_embeddings). The text
// encoder itself is outside: its 49 hidden states per token are the input of this head, and the head returns one context for the video
// stream (4096 wide) and one for the audio stream (2048 wide). Two parts, each a class of its own so that a test or a caller can run
// one without the other:
//
//   Ltx25TextProjection   the feature projection of one stream (the 22B "dual" form, one Linear per stream)
//   Ltx25Connector        the embeddings connector of one stream (eight pre-norm blocks over the projected prompt, with registers)
//
// The projection. The states of a prompt of T tokens arrive as [T, 3840, 49] (the engine stacks the layers on the last axis: the
// embedding output and the 48 transformer layers). Every (token, layer) row of 3840 values is scaled by rsqrt(mean(x^2) + 1e-6); the
// result is flattened to 188160 values per token with the layer index running fastest (index = hidden * 49 + layer), the rows of the
// padded tokens are set to zero, and the vector is multiplied by sqrt(out / 3840) before a Linear layer with a bias maps it to the
// stream's width (4096 for the video stream, 2048 for the audio stream; the two layers are separate weights, the normalisation is shared).
// The normalisation runs on the host in float32 (the sums of squares in double), the Linear layer as one GEMM on the backend in the
// activation type. The layer is the biggest of the model's weights outside the transformer: 4096 x 188160 values (1.5 GB in bfloat16).
//
// The connector. Its input is the projection's output [T, dim] and the prompt's mask (the padded prompt is left padded: zeros, then
// ones). The sequence the blocks start from keeps the real rows, in order, at the front and fills every later row with the learned
// registers (128 rows, tiled over the length: row i takes registers[i mod 128]; T must be a multiple of 128). Nothing is masked after
// that: every position, registers included, is context. Each block, in the engine's order:
//
//   n  = rms_norm(x)                                  no weight, epsilon 1e-6
//   a  = Attention(n)                                 q, k, v projections; q and k normalised over all heads with a learned weight and
//                                                     rotated by the split RoPE of the position index; softmax(q k^T / sqrt(head_dim)) v,
//                                                     each head scaled by 2 * sigmoid(gate logit); the output projection
//   x  = x + a
//   f  = Linear(gelu_tanh(Linear(rms_norm(x))))       the feed-forward, both layers with a bias
//   x  = x + f
//
// and after the last block one more rms_norm(x) is the connector's output. The RoPE tables follow the engine's call: one position axis,
// the position of row i is i, divided by 4096 (the extent), the frequency grid theta^linspace(0, 1, dim / 2) * pi / 2 formed in float64
// and rounded once, the angles in float32 (ltx25_conditioning.hpp: split_rope_tables).
//
// The layers are the files' own: the connectors of the family are int8 ConvRot (read and rotated by the block's rules,
// ltx25_weights.hpp), the projection is bfloat16. Blocks are read from the weight source one at a time during run() and freed before
// the next, as the transformer's blocks are. Everything that is not a table lookup or a host-side vector operation goes through the
// plugin: the products as GEMM calls and the rest as ABI 1.1 operations, so the same graph runs on the host reference backend and on a
// device. Not thread safe. The context and the weight source must outlive what is made from them.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// ------------------------------------------------------------------------------------------------------- the feature projection

struct ProjectionDims {
  std::uint32_t source_dim{3840};  // width of one hidden state
  std::uint32_t layers{49};        // hidden states per token: the embedding output and 48 transformer layers
  std::uint32_t out_dim{4096};     // the stream's width: 4096 (video), 2048 (audio)
  float eps{1e-6F};

  // Width of the flattened, normalised vector of one token.
  std::uint32_t flat() const noexcept { return source_dim * layers; }
};

inline ProjectionDims video_projection_dims() noexcept { return ProjectionDims{}; }
inline ProjectionDims audio_projection_dims() noexcept {
  ProjectionDims d;
  d.out_dim = 2048;
  return d;
}

// The normalised, flattened rows of the projection's input, before the rescale by sqrt(out / source): [tokens, flat], float32, and the
// per-(token, layer) scale factors rsqrt(mean(x^2) + eps) that made them, [tokens, layers] (they are formed for every token, padded ones
// included; the rows of the padded tokens are zero).
struct NormalisedStates {
  std::vector<float> rows;
  std::vector<float> inv_rms;
};

// `hidden` is [tokens, source_dim, layers]; `mask` [tokens], a token whose entry is zero is padded. The sums of squares are accumulated in
// double, the scale factor is rounded once to float32, and every value is one float32 product, as the engine's.
Result<NormalisedStates> normalise_hidden_states(const ProjectionDims& dims, std::uint32_t tokens, std::span<const float> hidden,
                                                 std::span<const std::uint8_t> mask);

// The projection layer of a stream in the projection file: "text_embedding_projection.video_aggregate_embed" (video) or
// "text_embedding_projection.audio_aggregate_embed" (audio), a [out, 188160] matrix with a bias, decoded to float32. The decoded layer
// is large (3 GB for the video stream's); the caller drops it as soon as Ltx25TextProjection::create has uploaded it.
Result<LinearWeights> read_projection_layer(const SafetensorsFile& file, Stream stream);

struct ProjectionResult {
  std::vector<float> features;  // [tokens, out_dim]
  double normalise_seconds{0.0};
  double seconds{0.0};          // wall time of the run: the normalisation, the upload, the product and the download
};

class Ltx25TextProjection {
 public:
  // Uploads the layer (checked against `dims`) in the activation type, F32 or BF16.
  static Result<Ltx25TextProjection> create(host::Context& context, const ProjectionDims& dims, DType activation, const LinearWeights& layer,
                                            BlockOptions options = {});
  // The same, reading the stream's layer from the projection file as it is stored: a layer stored in the activation type (the production case,
  // bfloat16 in a bfloat16 file) goes to the card from the memory-mapped file with no float32 copy of its 1.5 GB in between, which is the same
  // bytes the other overload uploads after decoding and encoding them again. Any other combination decodes and encodes as read_projection_layer
  // and the other overload do. `file` need only outlive the call.
  static Result<Ltx25TextProjection> create(host::Context& context, const ProjectionDims& dims, DType activation, const SafetensorsFile& file,
                                            Stream stream, BlockOptions options = {});

  Ltx25TextProjection(Ltx25TextProjection&&) noexcept;
  Ltx25TextProjection& operator=(Ltx25TextProjection&&) noexcept;
  Ltx25TextProjection(const Ltx25TextProjection&) = delete;
  Ltx25TextProjection& operator=(const Ltx25TextProjection&) = delete;
  ~Ltx25TextProjection();

  const ProjectionDims& dims() const noexcept;
  DType activation() const noexcept;

  // The projection of a prompt: `hidden` [tokens, source_dim, layers] and `mask` [tokens] as for normalise_hidden_states.
  Result<ProjectionResult> run(std::uint32_t tokens, std::span<const float> hidden, std::span<const std::uint8_t> mask);

 private:
  struct Impl;
  explicit Ltx25TextProjection(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// -------------------------------------------------------------------------------------------------------------- the connector

struct ConnectorDims {
  std::uint32_t dim{4096};  // the stream's width
  std::uint32_t heads{32};
  std::uint32_t head_dim{128};
  std::uint32_t ff_dim{16384};  // width of the feed-forward's hidden layer: four times dim
  std::uint32_t layers{8};
  std::uint32_t registers{128};  // learned rows that stand in for the padding
  float norm_eps{1e-6F};
  double rope_theta{10000.0};
  std::uint32_t rope_max_pos{4096};  // the extent of the position axis

  std::uint32_t inner() const noexcept { return heads * head_dim; }
};

// The family's two connectors: the video stream's (width 4096, 32 heads of 128) and the audio stream's (width 2048, 32 heads of 64).
inline ConnectorDims video_connector_dims() noexcept { return ConnectorDims{}; }
inline ConnectorDims audio_connector_dims() noexcept {
  ConnectorDims d;
  d.dim = 2048;
  d.heads = 32;
  d.head_dim = 64;
  d.ff_dim = 8192;
  return d;
}

enum class ConnectorLinear : std::uint8_t { Q, K, V, Out, Gate, FfIn, FfOut };
inline constexpr std::size_t kConnectorLinearCount = 7;
enum class ConnectorVector : std::uint8_t { QNorm, KNorm };
inline constexpr std::size_t kConnectorVectorCount = 2;

// The layer's key stem inside a block ("attn1.to_q", "attn1.to_out.0", "attn1.to_gate_logits", "ff.net.0.proj", ...) and the vector's
// key ("attn1.q_norm.weight", ...).
const char* connector_linear_name(ConnectorLinear slot) noexcept;
const char* connector_vector_name(ConnectorVector slot) noexcept;

class ConnectorWeightSource {
 public:
  virtual ~ConnectorWeightSource() = default;
  virtual Result<LinearWeights> linear(std::uint32_t block, ConnectorLinear slot) = 0;
  // The layer stored as `storage` (what the connector uploads). The default reads linear() and encodes it; the checkpoint source decodes straight
  // into `storage` on every core, with the same bytes.
  virtual Result<EncodedLinear> linear_encoded(std::uint32_t block, ConnectorLinear slot, DType storage);
  // The layer as the checkpoint stores it, for a device that decodes int8 for itself (ABI 1.6's DEQUANT_INT8, see Ltx25Block::reload). The default
  // is Errc::Unsupported (a source of decoded values has no int8 rows), as is a layer that is not an int8 one.
  virtual Result<QuantizedLinear> linear_quantized(std::uint32_t block, ConnectorLinear slot);
  virtual Result<std::vector<float>> vector(std::uint32_t block, ConnectorVector slot) = 0;
  // The learned registers, [registers, dim] row-major.
  virtual Result<std::vector<float>> registers() = 0;
  // A hint: every block's layers will be read soon, in order. A source over a memory-mapped checkpoint has helper threads read its pages
  // (zethus::Prefaulter) so that the reader does not wait out a fault for each 4 KiB of them; any other source does nothing. It never fails and
  // never changes what the reads return.
  virtual void will_need() {}
};

// Reads a connector from its checkpoint file ("model.diffusion_model.<video|audio>_embeddings_connector.transformer_1d_blocks.<i>.<stem>",
// "...learnable_registers"). The int8 ConvRot layers are decoded by the block's rules, float layers are read as they are, anything else is
// refused by name. `file` must outlive the source.
class CheckpointConnectorSource final : public ConnectorWeightSource {
 public:
  CheckpointConnectorSource(const SafetensorsFile& file, Stream stream);

  Result<LinearWeights> linear(std::uint32_t block, ConnectorLinear slot) override;
  Result<EncodedLinear> linear_encoded(std::uint32_t block, ConnectorLinear slot, DType storage) override;
  Result<QuantizedLinear> linear_quantized(std::uint32_t block, ConnectorLinear slot) override;
  Result<std::vector<float>> vector(std::uint32_t block, ConnectorVector slot) override;
  Result<std::vector<float>> registers() override;
  // Queues the connector's tensors on the source's helper threads (ZETHUS_LTX_PREFAULT: "0" has no hints, a number names the threads). The
  // threads are made with the first hint and joined with the source.
  void will_need() override;

 private:
  const SafetensorsFile& file_;
  std::string prefix_;
  std::unique_ptr<Prefaulter> prefaulter_;
  bool prefaulter_made_{false};
};

// The number of padded rows at the front of a prompt's mask: the mask must be zeros followed by ones (a left-padded prompt, which is
// what the pipeline feeds the connector); anything else is refused, because the engine's register replacement is only defined for it.
Result<std::uint32_t> left_padding_length(std::span<const std::uint8_t> mask);

// The sequence the connector's blocks start from: the real rows of `features` ([tokens, dim], padded rows first) moved to the front in
// order, and every later row i taken from registers[i mod R] (`registers` is [R, dim]; tokens must be a multiple of R). Data movement
// only: every value is a value of the inputs.
Result<std::vector<float>> replace_padding_with_registers(std::uint32_t tokens, std::uint32_t dim, std::span<const float> features,
                                                          std::span<const std::uint8_t> mask, std::span<const float> registers);

struct ConnectorInputs {
  std::uint32_t tokens{0};                  // T: the padded prompt length, a multiple of ConnectorDims::registers
  std::span<const float> features;          // [T, dim]: the projection's output
  std::span<const std::uint8_t> mask;       // [T]: 0 for a padded token, 1 for a real one; left padded
  // Teacher forcing, for a test that judges every block by itself: when set, block i starts from (*forced_inputs)[i] ([T, dim]) instead
  // of the previous block's output, and there must be one entry per block. Null: every block takes its predecessor's output.
  const std::vector<std::vector<float>>* forced_inputs{nullptr};
};

struct ConnectorResult {
  std::vector<float> out;           // [T, dim]: the connector's output
  // With capture: "registered" (the sequence the blocks start from), for each block i "b<i>.attn" (the attention's output after its
  // output projection), "b<i>.mid" (the stream after the attention's residual), "b<i>.ff" (the feed-forward's output) and "b<i>.out"
  // (the stream after the block), then "final" (the output) and the RoPE tables "cos" and "sin" ([heads, T, head_dim / 2]).
  std::vector<BlockStage> stages;
  std::uint32_t real_tokens{0};     // rows of the sequence that come from the prompt, the others are registers
  double seconds{0.0};              // wall time of the run: the blocks (loading included)
  double block_load_seconds{0.0};   // of which: reading and uploading the blocks' weights
  double block_run_seconds{0.0};    // of which: running the blocks
};

class Ltx25Connector {
 public:
  // Reads the registers and checks the dimensions; the blocks are read by run(). `activation` is F32 or BF16.
  static Result<Ltx25Connector> create(host::Context& context, const ConnectorDims& dims, DType activation, ConnectorWeightSource& weights,
                                       BlockOptions options = {});

  Ltx25Connector(Ltx25Connector&&) noexcept;
  Ltx25Connector& operator=(Ltx25Connector&&) noexcept;
  Ltx25Connector(const Ltx25Connector&) = delete;
  Ltx25Connector& operator=(const Ltx25Connector&) = delete;
  ~Ltx25Connector();

  const ConnectorDims& dims() const noexcept;
  DType activation() const noexcept;

  // Where the layers of the resident block's reloads were decoded (zero while the connector has no resident block).
  WeightDecodeCounts weight_decode_counts() const noexcept;

  // The blocks' weights are read as they are needed: by default into the one block the connector keeps (made from the first block, then written
  // over by each later one, int8 layers decoded on the device), or, with BlockOptions::Residency::Recreate (ZETHUS_LTX_STREAM=recreate), into a
  // block made for the purpose and freed after it has run. The output is the same bits either way.
  Result<ConnectorResult> run(const ConnectorInputs& inputs, bool capture_stages = false);

 private:
  struct Impl;
  explicit Ltx25Connector(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
