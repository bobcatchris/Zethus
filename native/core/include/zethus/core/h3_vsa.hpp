// The VSA attention of FastH3 Omni (Z-148), run natively: the glue between the transformer's attention seam (h3_block.hpp's
// AttentionProvider, h3_pipeline.hpp's SparseAttention) and the device operations of ABI 1.4 to 1.8 and 1.13, with the selection on the device
// where the backend has VSA_SELECT and on the host where it has not.
//
// What one layer's attention is, as backend/engine/models/minimax_h3/vsa/attention.py (VSAAttention._heads) defines it. The packed rows are
// cut into tiles of 128 (vsa_layout.hpp: the dense segments first, each chunked on its own, then the video's boxes), and
//
//   scores   = (mean of the tile's query rows) . (mean of the tile's key rows) / sqrt(128)      [heads, tiles, tiles], float32
//   kept     = every video query tile keeps, of each video region, the `keep` key tiles with the highest score (itself included, nothing
//              forced); the prefix tiles (text, keyframes, audio) are attended by every query, and attend to every tile
//   fine     = attention over the kept tiles' rows only, bf16 operands with float32 accumulation
//   coarse   = softmax(scores) . (mean of the tile's value rows)                                 [heads, tiles, 128], float32
//   out[row] = bf16(fma(coarse[tile of row], gate[row], fine[row]))
//
// gate is the layer's trained projection of the block's normalised input ("attn.gate_proj"): the block makes it for a provider that
// wants_gate() and hands it over in AttentionCall::gate.
//
// What carries each part out, for a chunk of heads (the heads of the layer go in chunks that bound the tiled copies, 256 MiB each as the
// engine does):
//
//   GATHER_TILES      the query, key and value rows move into tile order (padding zeroed)                           device
//   TRIP_POOL         the mean, maximum and minimum of every tile of each of the three, float32 [heads, tiles, 384]  device
//   GEMM (F32)        scores = alpha * Qmean . Kmean^T, one batched product over the heads, alpha = 128 ** -0.5      device
//   VSA_SELECT        the selection: the index table's kept entries (the key tiles of every video query tile, ascending),  device
//                     read from the scores before the softmax below overwrites them (ABI 1.13)
//   SOFTMAX_ROWS, GEMM (F32)  coarse = softmax(scores) . Vmean, in place over the scores                              device
//   VEDA_SPARSE_ATTN  the fine attention over the kept tiles, defined by the reference's bits                       device
//   SCATTER_GATED     the fine rows go back to the packed order with the gated coarse branch added, one rounding     device
//
// Nothing of that comes to the host, so a layer queues without waiting; the index table's other entries (every row's prefix tiles, and a
// prefix row's whole list) and the counts are written once, when the first chunk of the job makes its scratch, and the operation writes only
// the kept ones. The same layer with the selection on the host (VsaOptions::device_select, a backend that refuses VSA_SELECT, a layer the
// selection tap reads) runs, after the scores,
//
//   (download)        the scores come to the host: the one place the layer waits for the device, and where a cancel is asked
//   SOFTMAX_ROWS, GEMM (F32)  as above, queued behind the download so that it runs while the host selects             device
//   (host)            the selection: the index table (the key tiles of every query tile, ascending) and its counts   host
//   (upload)          the two tables go up
//
// and the tables are the same bits (VSA_SELECT is defined as the host's selection, and the backends' tests hold the two to the word).
//
// Not bit-identical to the engine and not meant to be: the engine runs its own Triton kernel for the fine part (64-row blocks, an online
// softmax over 64 keys), the operation here is the 32-key sparse kernel the backend defines, so the two differ by the bf16 rounding of the
// probabilities (one ulp where the running maximum differs); the tile means divide where the engine multiplies by the reciprocal (the
// same bits for a full tile, one ulp apart for a partial one); and the scores come from a float32 GEMM in the backend's own order. What
// has to agree is the table: the same tile counts, and the same kept tiles wherever the scores are not within the GEMM's rounding of a
// tie. The selection breaks exact ties toward the lower tile, which the engine leaves to torch.topk.
//
// Refused, each by name, never answered with another attention's output: more tiles than the sparse kernel runs (512), a tile of other
// than 128 rows, activations that are not bfloat16, heads of other than 128 channels, a call without the gate, a layer that does not
// fit the job, an output buffer without its spare row, a call outside a job.
//
// Not thread safe; one job at a time, on the context it was created with.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/h3_pipeline.hpp"
#include "zethus/core/vsa_layout.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3 {

inline constexpr std::uint32_t kVsaHeadDim = 128;
inline constexpr std::uint32_t kVsaTile = 128;
// The sparse kernel's limit on the sequence (ABI 1.4 VEDA_SPARSE_ATTN, tables raised to 512 tiles on the device kernels).
inline constexpr std::uint32_t kVsaMaxTiles = 512;

// ------------------------------------------------------------------------------------------------------- the selection, on the host

// The sparse kernel's two tables for `heads` heads: row (h, t) of `index` lists, ascending, the key tiles query tile t of head h attends,
// `count` of its entries used. Every row is T = tiles entries long (the dense [heads, T, T] layout: attn_index_head_stride = 0 and
// attn_index_query_stride = 0 in the descriptor).
struct VsaTables {
  std::uint32_t heads{0};
  std::uint32_t tiles{0};
  std::vector<std::int32_t> index;  // [heads, T, T]
  std::vector<std::int32_t> count;  // [heads, T]
};

// Sizes `tables` for `heads` heads of `layout` and writes everything the scores do not decide: a prefix query tile attends every tile (its
// row is 0 .. T-1, count T), and a video query tile attends the prefix tiles first (0 .. P-1) and then the tiles select_tiles puts after
// them (count P + keep_total). The entries select_tiles will write are zero until it does.
void prepare_vsa_tables(const vsa::TileLayout& layout, std::uint32_t heads, VsaTables& tables);

// Writes the kept tiles of the first `heads` heads of `tables` (prepared for at least that many) from `scores`, float32 [heads, T, T] head
// major, then the query tile, then the key tile: for every video query tile and every region of the layout, the region's `keep` key tiles
// of the highest score (a score that is not a number counts as -infinity; equal scores go to the lower tile), written ascending after the
// prefix entries; a region whose budget covers all its tiles keeps them all. Rows are independent and are spread over `threads` threads
// (0: the machine's, at most 16; a small problem runs on the caller's thread). Refused: scores of the wrong extent, tables of another
// layout, more heads than the tables hold.
Status select_vsa_tiles(const vsa::TileLayout& layout, std::span<const float> scores, std::uint32_t heads, VsaTables& tables,
                        std::uint32_t threads = 0);

// ------------------------------------------------------------------------------------------------------------------- the attention

struct VsaOptions {
  // The checkpoint's contract (FastH3 Omni's fasth3_inference metadata): the tile size, the generated video's sparsity and the reference
  // videos' keep rate. The device kernels take tiles of 128 only.
  std::uint32_t tile{kVsaTile};
  double sparsity{0.9};
  double ref_keep_rate{0.1};
  // The most bytes one tiled tensor (the query, key, value or output of a launch) may take: the heads of a layer go in chunks that fit, at
  // least one head each. The engine bounds the same copies at 256 MiB.
  std::uint64_t tiled_bytes{256ULL << 20};
  // Threads of the host selection; 0 is the machine's (select_vsa_tiles).
  std::uint32_t selection_threads{0};
  // Where the key tiles are chosen; the tables are the same bits on both. Auto: on the device where the backend has VSA_SELECT, which a job
  // finds out by queueing the operation for its first chunk (a backend that refuses it leaves the job on the host, and the receipt says why);
  // a layer the selection tap reads is selected on the host, which has the scores. Off: on the host, always. On: on the device, and a job
  // whose backend refuses the operation fails. While this is Auto the environment variable ZETHUS_H3_VSA_SELECT ("off" or "on") decides: a
  // diagnostic knob and not a setting.
  enum class DeviceSelect : std::uint8_t { Auto, Off, On };
  DeviceSelect device_select{DeviceSelect::Auto};
  // What `auto` asks of the module (SparseAttention::advise). False, the default, is the Lead's ruling of 2026-10-29 (MAILBOX 23:05): `auto`
  // runs dense flash at every length until a visual-quality gate approves the sparse attention at product length, and says so on the receipt;
  // a job that asks for 'vsa' by name runs it. True serves every job the layout can tile (a diagnostic the core sets from the environment,
  // ZETHUS_VSA_AUTO=serve, as it does for Veda: a way to measure the module, not a setting of it).
  bool auto_serves{false};
};

// What a job's attention did, for the receipt and for the tests.
struct VsaStats {
  std::uint32_t tile{0};
  std::uint32_t tiles{0};          // all tiles: the prefix and the regions
  std::uint32_t prefix_tiles{0};
  std::uint32_t video_tiles{0};
  std::vector<vsa::Region> regions;
  std::uint32_t keep_per_query_tile{0};  // key tiles a video query tile keeps of the regions, the prefix not counted
  std::uint32_t heads{0};                // heads of the layers (from the first layer on)
  std::uint32_t chunk_heads{0};          // heads per launch
  std::uint64_t layers{0};               // layer calls
  std::uint64_t chunks{0};               // launches of the sparse attention (one per chunk of heads)
  std::uint64_t kept_tiles{0};           // key tiles the tables listed, summed over every query tile of every head
  std::uint64_t dense_tiles{0};          // what dense attention over the same tiles lists: tiles * tiles per head
  // Where the selection ran, in chunks: on the device (VSA_SELECT) or on the host (the scores downloaded, the tables uploaded). When a job that
  // could have chosen the device did not because the backend or the layout refused the operation, the refusal as the job heard it.
  std::uint64_t device_selected_chunks{0};
  std::uint64_t host_selected_chunks{0};
  std::string select_refused;
  // Where the host time went, summed over the job's chunks: waiting for the device through the scores' download (everything queued before
  // it: the layer's projections, the gathers, the pooling and the scores), the selection itself, the tables' upload, and inside the backend's
  // calls that queue an operation (`ops` of them: a plugin whose launches wait shows its cost here, per launch, apart from the device's work).
  // The first three are the host selection's: a chunk selected on the device has none of them.
  double wait_ms{0.0};
  double select_ms{0.0};
  double upload_ms{0.0};
  double issue_ms{0.0};
  std::uint64_t ops{0};
  double density() const noexcept { return dense_tiles == 0 ? 0.0 : static_cast<double>(kept_tiles) / static_cast<double>(dense_tiles); }
};

class H3VsaAttention final : public SparseAttention {
 public:
  static Result<std::unique_ptr<H3VsaAttention>> create(host::Context& context, VsaOptions options = {});
  ~H3VsaAttention() override;

  bool wants_gate() const override { return true; }
  // `call.out` must have one row more than the sequence: the scatter parks the padding slots in it (the block allocates it so).
  Status attend(const AttentionCall& call) override;
  // Builds the job's tile layout from the packed layout's spans and puts its permutation and tile counts on the device; refused: a job the
  // layout cannot tile, more tiles than the kernel runs, a tile of other than 128 rows.
  Status begin_job(const PackedLayout& layout, const VedaLayout& veda) override;
  // tau is the Sol-Attn schedule's, not VSA's: the sparsity is the checkpoint's.
  Status begin_step(std::uint32_t step, std::uint32_t steps, double tau) override;
  void end_job() noexcept override;
  // The tile layout of the job on the host, nothing on the device: with VsaOptions::auto_serves, serves a job the layout can tile within the
  // kernel's limit; otherwise (the default) serves nothing and says why. A job the layout cannot tile is declined with the layout's own
  // reason either way (`auto` then runs flash for it, where an explicit `vsa` would fail by that reason). budget_tiles is the key tiles a
  // video query tile keeps.
  SparseAdvice advise(const PackedLayout& layout, const VedaLayout& veda) const override;
  std::string kernel() const override { return "vsa"; }
  // The job's VsaStats as the receipt's JSON object.
  std::string report() const override;

  // The job so far (valid after begin_job, until the next one).
  const VsaStats& stats() const noexcept;

 private:
  struct Impl;
  explicit H3VsaAttention(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// The factory the pipeline and the engine take: every job gets a fresh module on the job's context.
SparseAttentionFactory make_vsa_factory(VsaOptions options = {});

}  // namespace zethus::h3
