// The MiniMax H3 text encoder in the core: the Qwen3-VL language model (text only), cut after its 50th decoder layer and left without the final norm, that turns a
// prompt's token ids into the [tokens, hidden] states the transformer's condition projection starts from. Until this module the states came from the worker's
// Python encoder (backend/engine/models/minimax_h3/text_encoder.py, MiniMaxH3TextEncoder.encode) and were staged to disk for the core to read
// (h3_pipeline.hpp, StagedFiles::text_hidden_states); with it the core makes them itself from the token ids and the checkpoint's own file.
//
// The model. 50 decoder layers of width 5120. Every layer is
//
//   a  = Attention(rms_norm(x) * w_input)          q, k and v projections (no bias); q and k normalised per head with a learned weight ([head_dim], RMS, eps 1e-6);
//                                                  RoPE on q and k (the split-half form over the whole head, theta 5e6); grouped-query attention, 64 query heads of
//                                                  128 channels over 8 key/value heads, causal, scores scaled by 1 / sqrt(128); the output projection
//   x  = x + a
//   f  = Down(silu(Gate(rms_norm(x) * w_post_attention)) * Up(rms_norm(x) * w_post_attention))
//   x  = x + f
//
// and the states are the last layer's x: the engine replaces the model's final norm by the identity (_RawHiddenState). The text-only prompt has the three
// position axes of Qwen3-VL's interleaved mrope equal, which is the plain RoPE of one axis. A prompt that shows the encoder pictures has the pictures' rows replaced
// by what the vision tower made of them (h3_vision.hpp: TextVisual), the three axes of mrope differ over those rows (the pair index decides the axis: the temporal axis
// for pairs 0, 3, 6, ... and from pair 60 on, the row for 1, 4, ... 58, the column for 2, 5, ... 59, as `apply_interleaved_mrope` interleaves them) and the tower's
// deep-stack maps are added to those rows' states after layers 0, 1 and 2.
//
// The checkpoint (qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors, ComfyUI's `comfy_quant` format): every projection is NVFP4 (packed E2M1 codes, swizzled E4M3 block
// scales, one tensor scale: Nvfp4Linear), and the two projections whose input does not come straight from a norm, the attention's output projection and the
// feed-forward's down projection, carry AWQ's `pre_quant_scale` (one bfloat16 factor per input feature): the input is multiplied by it, column by column and in
// the activation type, before the product. The token table is int8 with one float32 scale per row; a row is bf16(int8) * bf16(scale), rounded to bfloat16, as the
// engine's Int8TensorwiseEmbedding forms it.
//
// What runs where. The token rows come from the checkpoint's table on the host (a few dozen rows of 10 KiB); everything else is on the device through the plugin,
// one layer at a time: the layer's codes and block scales go up and are either decoded to the activation type (ABI 1.18's DEQUANT_NVFP4, then the GEMM of the
// activation type: exact weights against 16-bit activations, the default here, since a prompt's few rows make the product a read of the weights and the 4-bit
// units would only round the activations) or, with BlockOptions::nvfp4_compute Fp4, left as codes for the 4-bit product (ABI 1.19). The layers stream through one
// resident set of buffers; nothing is kept in the resident weight cache (a prompt reads each layer once, and the transformer's cache must not find the card full).
// The attention is the dense form, one product per key/value head over the rows of the 8 query heads that share it. Not thread safe. The context and the source
// must outlive what is made from them.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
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

namespace zethus::h3 {

// The most tokens a prompt can have: the dense attention holds the scores of one key/value group (8 query heads) at a time, 8 * T * T floats.
inline constexpr std::uint32_t kTextMaxTokens = 2048;

struct TextDims {
  std::uint32_t vocab{151936};
  std::uint32_t hidden{5120};
  std::uint32_t ffn{25600};
  std::uint32_t layers{50};     // the engine cuts the 64-layer model after the 50th (load_h3_qwen_config); the file holds those
  std::uint32_t heads{64};      // query heads
  std::uint32_t kv_heads{8};
  std::uint32_t head_dim{128};
  float norm_eps{1e-6F};
  double rope_theta{5.0e6};
  // The interleaved mrope's sections (rope_scaling.mrope_section: temporal, height, width): the height axis takes the pairs 1, 4, 7, ... below 3 * height, the width axis
  // 2, 5, 8, ... below 3 * width, the temporal axis every other pair. Only a prompt with pictures has axes that differ.
  std::array<std::uint32_t, 3> mrope_section{24, 20, 20};
  // The id of the <|image_pad|> placeholder a picture's rows hold in the prompt (the config's `image_token_id`).
  std::int32_t image_token{151655};

  std::uint32_t group() const noexcept { return kv_heads == 0 ? 0 : heads / kv_heads; }  // query heads per key/value head
  std::uint32_t q_width() const noexcept { return heads * head_dim; }
  std::uint32_t kv_width() const noexcept { return kv_heads * head_dim; }
};

// The Qwen3-VL config.json (its "text_config" is read). Everything the port implements is read from it; a setting that would change the architecture and that
// this port does not implement (a bias on the projections, an activation other than silu, an mrope that is not interleaved over three axes, a rope type other than
// "default", an unequal head count) is Errc::Unsupported, named; a field that is missing or of the wrong type is Errc::Corrupt. `layers` is the config's count; the
// caller cuts it (read_text_dims does, to what the file holds).
Result<TextDims> parse_text_config(std::string_view config_json);
// The config file's dimensions with `layers` cut to the layers the checkpoint holds ("model.layers.<i>." for i = 0 .. layers - 1, none missing).
Result<TextDims> read_text_dims(const std::filesystem::path& config_json, const SafetensorsFile& file);

enum class TextLinear : std::uint8_t { Q, K, V, Out, Gate, Up, Down };
inline constexpr std::size_t kTextLinearCount = 7;
enum class TextVector : std::uint8_t { InputNorm, PostAttentionNorm, QNorm, KNorm };
inline constexpr std::size_t kTextVectorCount = 4;

// The layer's key stem inside a layer ("self_attn.q_proj", "mlp.gate_proj", ...) and the vector's key ("input_layernorm.weight", ...).
const char* text_linear_name(TextLinear slot) noexcept;
const char* text_vector_name(TextVector slot) noexcept;

// A layer's weights as its source holds them, one of four kinds:
// * Fp4 - the NVFP4 codes of the H3 export (views into the mapped file; the AWQ vector in Nvfp4Linear::pre_scale);
// * DenseBf16 - a plain export's bf16 rows, as the file's bytes [out, in] (uploaded as they are when the run is bfloat16);
// * DenseInt8 - a quanto export's int8 rows as a view and its bfloat16 row scales decoded to float32 (DEQUANT_INT8 forms
//   the weight on the device, the same bytes the host decode would have uploaded);
// * Dense - a plain export's float32 rows [out, in] (an f32 file, or a bf16 one under an f32 run).
struct TextLinearWeights {
  enum class Kind : std::uint8_t { Fp4, Dense, DenseBf16, DenseInt8 };
  Kind kind{Kind::Fp4};
  std::uint32_t out_features{0};           // every kind but Fp4 (which carries its own)
  std::uint32_t in_features{0};
  ltx25::Nvfp4Linear fp4;                 // Fp4
  std::span<const std::byte> dense_bf16;  // DenseBf16: [out * in] bf16 values, the file's bytes
  ltx25::QuantizedLinear quanto;          // DenseInt8: the rows and their scales
  std::vector<float> dense;               // Dense
};

class TextWeightSource {
 public:
  virtual ~TextWeightSource() = default;
  // The layer as the checkpoint stores it, in the kind the source holds it in.
  virtual Result<TextLinearWeights> linear(std::uint32_t layer, TextLinear slot) = 0;
  // A layer's norm vector as float32: [hidden] for the two layer norms, [head_dim] for the q and k norms.
  virtual Result<std::vector<float>> vector(std::uint32_t layer, TextVector slot) = 0;
  // The rows of the token table for `ids`, [ids.size(), hidden] float32 (the values are bfloat16's, exactly).
  virtual Result<std::vector<float>> embedding_rows(std::span<const std::int32_t> ids) = 0;
  // A hint: every layer will be read soon, in order. Never fails and never changes what a read returns.
  virtual void will_need() {}
};

// Reads the encoder from its checkpoint file. Two export kinds, told apart by the weights' dtype:
// * the H3 NVFP4 export - "<prefix>.layers.<i>.<stem>.weight" packed U8 codes with ".weight_scale", read as views;
// * a plain HF-style export - "<prefix>.layers.<i>.<stem>.weight" in bf16/f32, or quanto int8 "<stem>.weight._data" + "<stem>.weight._scale",
//   decoded on the host to dense float32 (the values the product takes, exactly the file's).
// `<prefix>` is "model" or "language_model", picked by what the file holds. `file` must outlive the source.
class CheckpointTextSource final : public TextWeightSource {
 public:
  explicit CheckpointTextSource(const SafetensorsFile& file);

  Result<TextLinearWeights> linear(std::uint32_t layer, TextLinear slot) override;
  Result<std::vector<float>> vector(std::uint32_t layer, TextVector slot) override;
  Result<std::vector<float>> embedding_rows(std::span<const std::int32_t> ids) override;
  // Queues the layers' tensors on helper threads (ZETHUS_H3_TEXT_PREFAULT: "0" has no hints, a number names the threads).
  void will_need() override;

 private:
  // The dense float32 copy of a plain f32/bf16 layer (".weight"), as read_linear forms it.
  Result<std::vector<float>> dense_linear(const std::string& stem, std::uint32_t want_out, std::uint32_t want_in);
  // The rows of a quanto int8 token table ("<prefix>.embed_tokens.weight._data" + "._scale"): float32(int8) * float32(scale), rounded once to bfloat16
  // exactly as the reference's quanto dequantization does.
  Result<std::vector<float>> embedding_rows_quanto(const TensorInfo& data, const TensorInfo& scales, std::span<const std::int32_t> ids);

  const SafetensorsFile& file_;
  std::string prefix_;                     // "model" or "language_model", picked at construction
  std::unique_ptr<Prefaulter> prefaulter_;
  bool prefaulter_made_{false};
};

// A picture in the prompt: where its placeholder rows are (the expanded prompt holds one <|image_pad|> id per row of the picture's merged grid, between the vision
// start and end markers) and what the vision tower made of it. The spans are read during run() only.
struct TextVisual {
  std::uint32_t start{0};                          // the first placeholder's row in the prompt
  std::uint32_t rows{0}, cols{0};                  // the merged grid (rows * cols placeholders)
  std::span<const float> merged;                   // [rows * cols, hidden]: replaces the placeholders' embedding rows (the activation type's values)
  std::vector<std::span<const float>> deepstack;   // [rows * cols, hidden] each: added to the visual rows after layer 0, 1, ... (every picture gives as many as the first)
};

struct TextInputs {
  std::span<const std::int32_t> ids;  // the prompt's tokens, in order, 1 to kTextMaxTokens of them
  // Asked before every layer: true stops the run with Errc::Cancelled. Nothing is kept but the device memory, which release() gives back.
  std::function<bool()> cancelled{};
  // The pictures shown with the prompt, in order of their rows, none overlapping; every row of one holds the <|image_pad|> id in `ids`. Empty: a text-only prompt.
  std::span<const TextVisual> visuals{};
};

struct TextResult {
  // [tokens, hidden] float32; the values are the activation type's (bfloat16 in a real run), the last layer's output.
  std::vector<float> states;
  // With capture: "embed" (the embedding output) and, for the layers asked for: "L<i>.q_proj" and "L<i>.k_proj" (the projections), "L<i>.attn" (the attention's
  // output after its output projection), "L<i>.x1" (after the attention's residual), "L<i>.mlp" (the feed-forward's output) and "L<i>.out" (the layer's output),
  // each [tokens, width] float32, in the order the layer makes them.
  std::vector<ltx25::BlockStage> stages;
  // [tokens]: 1 for a text token, 0 for a picture's placeholders and the markers around them (the engine's `tags`). Empty with no picture: every token is text.
  std::vector<std::uint8_t> tags;
  std::uint32_t tokens{0};
  double seconds{0.0};             // wall time of the run: layers' weights, compute and downloads
  double layer_load_seconds{0.0};  // of which: reading and uploading the layers' weights
  double layer_run_seconds{0.0};   // of which: running the layers
};

class H3TextEncoder {
 public:
  // Checks the dimensions and the activation (F32 or BF16); the layers are read by run().
  static Result<H3TextEncoder> create(host::Context& context, const TextDims& dims, DType activation, TextWeightSource& weights, ltx25::BlockOptions options = {});

  H3TextEncoder(H3TextEncoder&&) noexcept;
  H3TextEncoder& operator=(H3TextEncoder&&) noexcept;
  H3TextEncoder(const H3TextEncoder&) = delete;
  H3TextEncoder& operator=(const H3TextEncoder&) = delete;
  ~H3TextEncoder();

  const TextDims& dims() const noexcept;
  DType activation() const noexcept;
  // Where the layers were multiplied over the encoder's life: device_layers counts the layers decoded on the device, fp4_layers the ones left as codes.
  ltx25::WeightDecodeCounts weight_decode_counts() const noexcept;

  // `capture_layers`: with capture, the layers whose stages come back (empty with capture = every layer).
  Result<TextResult> run(const TextInputs& inputs, bool capture_stages = false, std::span<const std::uint32_t> capture_layers = {});

  // Gives the device memory the encoder holds between runs back (the resident layer set, the scratch): the next run makes them again.
  Status release();

 private:
  struct Impl;
  explicit H3TextEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// The whole stage for a job (the IPC route's seam, as ltx25::encode_text_from_ids is for the LTX families): opens the checkpoint file, reads the dimensions from the
// config.json beside it (read_text_dims; the 8B folder ships it as config_legacy.json, read as the fallback), runs the prompt's token ids through every layer the file
// holds in the activation type the engine encodes in (bfloat16) and gives the device memory back on every way out, so that the transformer that follows finds the card
// as it was. `cancelled` is asked before every layer; a stop is Errc::Cancelled. `options` is how the layers are multiplied (nvfp4_compute: the decoded weights by
// default, ZETHUS_H3_TEXT_COMPUTE can ask for the 4-bit product; a plain dense export is always multiplied as the decoded weight).
//
// `capture_layers`: the 0-indexed layers whose post-block hidden states come back beside the final ones (Krea 2's mid-layer stack), as TextResult::stages entries
// named "L<i>.out" in the order asked for, [tokens, hidden] each, before any final norm (there is none here: the states are the last layer's output as-is).
struct EncodedPrompt {
  TextResult run;                          // the states [tokens, hidden] float32 (bfloat16 values) and the run's own times
  ltx25::WeightDecodeCounts decoded;       // where the layers' weights were decoded and whether they were multiplied as codes
  double seconds{0.0};                     // the stage's wall time: the file opened, the run, the memory given back
};
Result<EncodedPrompt> encode_text_from_ids(host::Context& context, const std::filesystem::path& checkpoint, std::span<const std::int32_t> ids,
                                           const std::function<bool()>& cancelled = {}, ltx25::BlockOptions options = {},
                                           std::span<const std::uint32_t> capture_layers = {},
                                           std::span<const TextVisual> visuals = {});

}  // namespace zethus::h3
