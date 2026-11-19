// The LTX 2.5 text encoder: the Gemma 4 language model that turns a prompt's tokens into the 49 hidden states per token the text head
// (ltx25_text.hpp) projects. Until this module the states were made outside the core, by the gateway's text encoder (the engine's
// Gemma4UnifiedTextModel, in the worker), staged to disk and read back; with it the core makes them itself from the token ids and the
// checkpoint's own file, and an LTX job needs nothing of the reference engine at all. (backend/engine/models/ltx2/ltx_core/text_encoders/
// gemma: gemma4_unified.py, encoders/base_encoder.py, tokenizer.py.)
//
// The model. 48 decoder layers of width 3840. Every layer is
//
//   a  = Attention(rms_norm(x) * w_input)                    q, k, v projections (int8 ConvRot, no bias); q and k normalised per head with a
//                                                            learned weight, v with none; RoPE on q and k; softmax(q k^T) v with scale 1.0
//                                                            (the norms carry the scale); grouped-query attention; the output projection
//   x  = x + rms_norm(a) * w_post_attention
//   f  = Down(gelu_tanh(Gate(rms_norm(x) * w_pre_feedforward)) * Up(rms_norm(x) * w_pre_feedforward))
//   x  = x + rms_norm(f) * w_post_feedforward
//   x  = x * layer_scalar                                    one number per layer
//
// RMS norms are float32 over the width with epsilon 1e-6 and a weight that multiplies directly (not 1 + w), rounded once to the activation
// type. Every sixth layer (indices 5, 11, ...) is a full-attention layer, the others slide: the sliding layers have 16 query heads of 256
// channels over 8 key/value heads, the full layers 16 heads of 512 over ONE key/value head and no value projection at all (the keys' projection,
// before the key norm and RoPE, is the values' too: attention_k_eq_v). The sliding layers see the last `sliding_window` positions (1024: the
// prompt window, so every key of a prompt is visible), the full layers all earlier ones; both are causal. RoPE is the split-half form over the
// whole head: the sliding layers rotate every pair with theta 10000, the full layers a quarter of the pairs ("proportional": theta 1e6, the
// frequencies of the first head_dim / 8 pairs are 1 / theta^(2i / head_dim) and the others are zero, so those pairs do not turn).
//
// The 49 states are the embedding output (the rows of the token table scaled by sqrt(3840) rounded to the activation type), the outputs of
// layers 1..47, and the final norm of layer 48's output. They are returned in the layout the text head reads, [tokens, 3840, 49] float32 (the
// layer index running fastest).
//
// What runs where. The token rows come from the checkpoint's table on the host (a few dozen rows of 7.5 KiB), everything else on the device through
// the plugin: the projections are the ConvRot linear of the LTX block (rotate the input by the group Hadamard in the activation type, a GEMM against
// the weight formed on the device from the int8 rows and their scales, StageOps::linear), the norms, the residual adds, the activation and the
// products are ABI operations, the attention is the dense form (scores and probabilities in float32 and the activation type, a causal / sliding mask
// added to the scores) because the fused kernel does not take heads of 256 or 512 channels. The grouped-query attention is one product per
// key/value head over the rows of all the query heads that share it (they are adjacent in the head-major layout, so that is one matrix).
//
// The prompt. Only its real tokens run: the engine pads a prompt on the left to a fixed window (1024) and masks the padding, a padded row is
// never read downstream (the head masks it, the connector replaces it with registers), and RoPE only sees differences of positions, so the real
// rows come out the same when they run alone at the positions they have in the padded window (window - n .. window - 1). `window` is the caller's
// to say; the tool that makes the goldens (native/tools/gemma_text_golden.py) records that the two forms agree.
//
// The layers' weights are read from the source one layer at a time and streamed through two resident sets of device buffers, one for each kind of
// layer (the shapes differ), exactly as the connector's block is: an int8 layer goes up as the checkpoint stores it and one DEQUANT_INT8 forms the
// weight in the set's buffers (the host decode is the fallback of a backend without it). Not thread safe. The context and the source must outlive
// what is made from them.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/prefault.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// The prompt window the engine pads to, and so the most tokens a prompt can have (LTXVGemmaTokenizer(tokenizer_path, 1024)).
inline constexpr std::uint32_t kGemmaMaxTokens = 1024;

struct GemmaDims {
  std::uint32_t vocab{262144};
  std::uint32_t hidden{3840};
  std::uint32_t ffn{15360};
  std::uint32_t layers{48};
  std::uint32_t heads{16};              // query heads, every layer
  std::uint32_t head_dim{256};          // sliding layers
  std::uint32_t kv_heads{8};            // sliding layers
  std::uint32_t global_head_dim{512};   // full layers
  std::uint32_t global_kv_heads{1};     // full layers
  bool keys_are_values{true};           // full layers have no value projection (attention_k_eq_v)
  std::uint32_t sliding_window{1024};
  float norm_eps{1e-6F};
  double sliding_theta{10000.0};
  double full_theta{1000000.0};
  double full_rotary_fraction{0.25};    // the share of a full layer's head the "proportional" RoPE turns
  std::vector<std::uint8_t> full;       // by layer: 1 for a full-attention layer

  bool is_full(std::uint32_t layer) const noexcept { return layer < full.size() && full[layer] != 0; }
  std::uint32_t layer_head_dim(std::uint32_t layer) const noexcept { return is_full(layer) ? global_head_dim : head_dim; }
  std::uint32_t layer_kv_heads(std::uint32_t layer) const noexcept { return is_full(layer) ? global_kv_heads : kv_heads; }
  bool layer_has_values(std::uint32_t layer) const noexcept { return !(is_full(layer) && keys_are_values); }
  // The states a prompt yields per token: the embedding output and one per layer.
  std::uint32_t states() const noexcept { return layers + 1; }
};

// The text model's configuration as the checkpoint carries it, in the file's metadata "gemma_config" (the Hugging Face config of the whole model;
// its "text_config" is read). Everything the port implements is read from it; a setting that would change the architecture and that this port does
// not implement (a bidirectional prompt, per-layer inputs, shared key/value layers, a mixture of experts, a double-wide feed-forward, biases, an
// activation other than gelu_pytorch_tanh) is Errc::Unsupported, named; a field that is missing or of the wrong type is Errc::Corrupt.
Result<GemmaDims> parse_gemma_config(std::string_view gemma_config_json);
Result<GemmaDims> read_gemma_dims(const SafetensorsFile& file);

enum class GemmaLinear : std::uint8_t { Q, K, V, Out, Gate, Up, Down };
inline constexpr std::size_t kGemmaLinearCount = 7;
enum class GemmaVector : std::uint8_t { InputNorm, PostAttentionNorm, PreFeedForwardNorm, PostFeedForwardNorm, QNorm, KNorm };
inline constexpr std::size_t kGemmaVectorCount = 6;

// The layer's key stem inside a layer ("self_attn.q_proj", "mlp.gate_proj", ...) and the vector's key ("input_layernorm.weight", ...).
const char* gemma_linear_name(GemmaLinear slot) noexcept;
const char* gemma_vector_name(GemmaVector slot) noexcept;

class GemmaWeightSource {
 public:
  virtual ~GemmaWeightSource() = default;
  // The layer stored as `storage` (what the encoder uploads): an int8 ConvRot layer decoded into it, anything else refused by name.
  virtual Result<EncodedLinear> linear_encoded(std::uint32_t layer, GemmaLinear slot, DType storage) = 0;
  // The layer as the checkpoint stores it, for a device that decodes int8 for itself (ABI 1.6's DEQUANT_INT8). The default is Errc::Unsupported (a
  // source of decoded values has no int8 rows).
  virtual Result<QuantizedLinear> linear_quantized(std::uint32_t layer, GemmaLinear slot);
  // A layer's norm vector as float32: [hidden] for the four layer norms, [head_dim] for the q and k norms of that layer.
  virtual Result<std::vector<float>> vector(std::uint32_t layer, GemmaVector slot) = 0;
  virtual Result<float> layer_scalar(std::uint32_t layer) = 0;
  // The final norm's weight, [hidden].
  virtual Result<std::vector<float>> final_norm() = 0;
  // The rows of the token table for `ids`, [ids.size(), hidden] float32 (the table is bfloat16: the values are bfloat16's, exactly).
  virtual Result<std::vector<float>> embedding_rows(std::span<const std::int32_t> ids) = 0;
  // A hint: every layer will be read soon, in order (see CheckpointConnectorSource::will_need). Never fails and never changes what a read returns.
  virtual void will_need() {}
};

// Reads the encoder from its checkpoint file ("model.layers.<i>.<stem>", "model.embed_tokens.weight", "model.norm.weight"). `file` must outlive the source.
class CheckpointGemmaSource final : public GemmaWeightSource {
 public:
  explicit CheckpointGemmaSource(const SafetensorsFile& file);

  Result<EncodedLinear> linear_encoded(std::uint32_t layer, GemmaLinear slot, DType storage) override;
  Result<QuantizedLinear> linear_quantized(std::uint32_t layer, GemmaLinear slot) override;
  Result<std::vector<float>> vector(std::uint32_t layer, GemmaVector slot) override;
  Result<float> layer_scalar(std::uint32_t layer) override;
  Result<std::vector<float>> final_norm() override;
  Result<std::vector<float>> embedding_rows(std::span<const std::int32_t> ids) override;
  // Queues the layers' tensors on helper threads (ZETHUS_LTX_PREFAULT: "0" has no hints, a number names the threads), as the connector's source does.
  void will_need() override;

 private:
  const SafetensorsFile& file_;
  std::unique_ptr<Prefaulter> prefaulter_;
  bool prefaulter_made_{false};
};

struct GemmaInputs {
  std::span<const std::int32_t> ids;  // the prompt's real tokens, in order (no padding), 1 to kGemmaMaxTokens of them
  // The padded length the engine tokenises to: token i sits at position window - ids.size() + i. At least ids.size().
  std::uint32_t window{kGemmaMaxTokens};
  // Asked before every layer (and so about every 40 ms of a real prompt): true stops the run with Errc::Cancelled, which is how a job's cancel
  // reaches the encoder. Nothing is kept but the device memory, which release() gives back.
  std::function<bool()> cancelled{};
};

struct GemmaResult {
  // [tokens, hidden, states]: the staged layout of the text head's input (float32; the values are the activation type's).
  std::vector<float> states;
  // With capture: "embed" (the embedding output), and for the layers asked for: "L<i>.q_proj" and "L<i>.k_proj" (the projections), "L<i>.attn" (the attention's output after its output
  // projection), "L<i>.attn_n" (after the post-attention norm), "L<i>.mlp" (the feed-forward's output), "L<i>.mlp_n" (after the post-feed-forward
  // norm) and "L<i>.out" (the layer's output), each [tokens, width] float32, in the order the layer makes them.
  std::vector<BlockStage> stages;
  std::uint32_t tokens{0};
  double seconds{0.0};            // wall time of the run: layers' weights, compute and downloads
  double layer_load_seconds{0.0}; // of which: reading and uploading the layers' weights
  double layer_run_seconds{0.0};  // of which: running the layers (the downloads of the states included)
};

class Ltx25Gemma {
 public:
  // Checks the dimensions and the activation (F32 or BF16); the layers are read by run().
  static Result<Ltx25Gemma> create(host::Context& context, const GemmaDims& dims, DType activation, GemmaWeightSource& weights,
                                   BlockOptions options = {});

  Ltx25Gemma(Ltx25Gemma&&) noexcept;
  Ltx25Gemma& operator=(Ltx25Gemma&&) noexcept;
  Ltx25Gemma(const Ltx25Gemma&) = delete;
  Ltx25Gemma& operator=(const Ltx25Gemma&) = delete;
  ~Ltx25Gemma();

  const GemmaDims& dims() const noexcept;
  DType activation() const noexcept;
  // Where the layers' weights were decoded over the encoder's life.
  WeightDecodeCounts weight_decode_counts() const noexcept;

  // `capture_layers`: with capture, the layers whose stages come back (empty with capture = every layer).
  Result<GemmaResult> run(const GemmaInputs& inputs, bool capture_stages = false, std::span<const std::uint32_t> capture_layers = {});

  // Gives the device memory the encoder holds between runs back (the resident layer sets, the scratch): the next run makes them again.
  Status release();

 private:
  struct Impl;
  explicit Ltx25Gemma(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
