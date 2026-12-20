// The Veda sparse attention of the MiniMax H3 transformer (Z-126), run natively: the glue between the transformer's attention seam
// (h3_block.hpp's AttentionProvider, h3_pipeline.hpp's SparseAttention) and the Veda module the backend kit carries (zethus/veda/*: the
// tile layout, the plan table, the predictor and the selection, on the host) and the device operations of ABI 1.4 to 1.7.
//
// What one layer's attention is, as backend/engine/models/minimax_h3/veda/attention.py (VedaAttention.forward) defines it and the
// operations below carry out. The heads of the layer are grouped by the tile shape the job's plan gives them; for each group, in
// chunks of heads that bound the tiled copies:
//
//   GATHER_TILES    the query, key and value rows move into tile order (128 rows of one 3D box per tile, padding zeroed)
//   TRIP_POOL       the mean, maximum and minimum of every video tile of the query and of the key, float32, [heads, tiles, 384]
//   TILE_SCORES     the predictor of the layer scores every pair of video tiles from those features (ABI 1.7), or, on a backend that has
//                   no such operation, the host reference computes the same scores (zethus/veda/predictor.hpp)
//   (host)          the selection: seven rules turn the scores into the key tiles each query tile keeps (zethus/veda/selection.hpp),
//                   and the two tables go up to the device
//   VEDA_SPARSE_ATTN  attention over the kept tiles only, bf16 operands with float32 accumulation, defined by the reference's bits
//   SCATTER_TILES   the result goes back to the packed row order, into the block's output buffer
//
// The heads of a group are not always next to each other in the packed tensor, and the gather and the scatter move a run of
// neighbouring heads per call, so a group is a handful of runs; the tiled side holds a chunk's heads in the group's order.
//
// What the job fixes: the plan (which tile shape each (layer, head) uses) is chosen for the target's latent grid by the predictor bundle's
// plan table; one tile layout per distinct shape of the plan is built from the packed sequence's spans (the keyframes, when the
// reference budget is below 1, and the target) and kept on the device for the whole job. What a layer fixes: its predictor weights, decoded
// to bf16 on the host exactly as DEQUANT_INT8 would (the int8 value times its row's float32 scale, rounded once) and kept on the device
// from the layer's first use on.
//
// The predictor is the checkpoint "zethus-h3-veda-v1" (minimax_h3_t2va_veda_predictor_int8_convrot.safetensors): 50 layers of 56 heads,
// each with a proj_q and a proj_k of INT8 [128, 384] and one FP32 scale per output row, the tile plans as JSON metadata, and the budgets of
// the selection (the keep ratio of the generated and of the reference block). tau, the Sol-Attn schedule, is not Veda's: begin_step takes
// it and ignores it.
//
// Refused, each by name, never answered with another attention's output: a bundle that is not a Veda predictor or whose dimensions are not
// the model's, a sequence of more than 256 tiles (the sparse kernel's limit), activations that are not bfloat16, heads of other than 128
// channels.
//
// Not thread safe; one job at a time, on the context it was created with.
#pragma once

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/h3_pipeline.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::veda {
class PlanTable;
struct Budget;
}  // namespace zethus::veda

namespace zethus::h3 {

// ------------------------------------------------------------------------------------------------------ the predictor checkpoint

inline constexpr std::string_view kVedaPredictorFormat = "zethus-h3-veda-v1";
inline constexpr std::uint32_t kVedaHeadDim = 128;
inline constexpr std::uint32_t kVedaFeatures = 3 * kVedaHeadDim;  // a pooled tile: mean | maximum | minimum of 128 channels

// An opened predictor bundle: every tensor the Veda attention reads has been found and checked (name, type, shape) before the first job,
// so a job never meets a missing head half way. The file stays mapped; the decoded projections of a layer are made on demand.
class VedaPredictor {
 public:
  static Result<std::shared_ptr<const VedaPredictor>> open(const std::filesystem::path& path);

  VedaPredictor(VedaPredictor&&) noexcept;
  VedaPredictor& operator=(VedaPredictor&&) noexcept;
  VedaPredictor(const VedaPredictor&) = delete;
  VedaPredictor& operator=(const VedaPredictor&) = delete;
  ~VedaPredictor();

  const std::filesystem::path& path() const noexcept;
  std::uint32_t layers() const noexcept;
  std::uint32_t heads() const noexcept;
  // The features are rotated in groups of 64 before the projection (the checkpoint's ConvRot); false: only rounded to bf16.
  bool rotated() const noexcept;
  const veda::PlanTable& plans() const noexcept;
  // The keep budgets of the selection: the generated (target) block and the reference block.
  const veda::Budget& generated_budget() const noexcept;
  const veda::Budget& reference_budget() const noexcept;

  // The projections of the listed heads of one layer as the matmul's operands: bf16 bits of (int8 * the row's float32 scale), the
  // product rounded once to float32 and once to bf16 (what DEQUANT_INT8 writes), each [heads.size(), 128, 384] row-major, the heads in
  // the order given. Refused: a layer or a head the bundle has not.
  struct Projections {
    std::vector<std::uint16_t> wq;
    std::vector<std::uint16_t> wk;
  };
  Result<Projections> projections(std::uint32_t layer, std::span<const std::int32_t> heads) const;

 private:
  struct Impl;
  explicit VedaPredictor(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// ------------------------------------------------------------------------------------------------------------- the attention

struct VedaOptions {
  // The most bytes one tiled tensor (the query, key, value or output of a launch) may take: a group's heads go in chunks that fit, at
  // least one head each. The engine bounds the same copies at 64 MiB.
  std::uint64_t tiled_bytes{128ULL << 20};
  // Score the tiles with the host reference even on a backend that has TILE_SCORES: a diagnostic, and how a test holds the two routes
  // to each other. The selection is the same either way (the scores agree to the operation's tolerance).
  bool host_scores{false};

  // Diagnostics, set from the environment by the core (ZETHUS_VEDA_KEEP_RATIO, ZETHUS_VEDA_AUDIT) the way ZETHUS_H3_ACTIVATION is: a way to
  // measure the module, not settings of it.
  //
  // keep_ratio in (0, 1] replaces both budgets of the bundle; 1 keeps every tile, so the sparse attention is dense attention in tile
  // order, and the job's output must agree with the dense run's to bf16 noise. 0 is the bundle's own budgets.
  double keep_ratio{0.0};
  // audit: after the sparse attention of the listed layers (every layer when audit_all), at the job's first and last step, the dense fused
  // attention runs on the same query, key and value and the two results are compared; the figures ride in VedaStats::audit and the report.
  bool audit_all{false};
  std::vector<std::uint32_t> audit_layers;
  // residual_scores: the tile scores are the residual path alone (the mean of the query tile against the mean of the key tile, over
  // sqrt(128)), the predictor's weights unused. A stand-in to measure what the predictor adds; on the host, like host_scores.
  bool residual_scores{false};
  // measure_mass: at the audited layers, the attention dense attention gives each tile is computed (on the host, from a sample of the rows
  // of every tile: slow) and the audit reports how much of it the kept tiles hold. oracle_scores selects by that attention instead of by the
  // predictor's scores: what the budget can reach with ideal scores.
  bool measure_mass{false};
  bool oracle_scores{false};

  // What `auto` asks of the clip (SparseAttention::advise): the key tiles the budget gives a video query tile, at least this many, or the
  // job runs flash. A budget is a share of the clip's own tiles (the bundle's 10% of a 28-tile 1 s clip is 1.7 tiles per query tile), and
  // a query keeps what the dense attention gave it only when its tiles are enough to hold the neighbours it attends to. 0 serves every
  // job (ZETHUS_VEDA_AUTO_MIN_TILES sets it for a measurement); an explicit `veda` is never asked.
  //
  // The default is infinity: `auto` runs dense flash at every length, until a visual-quality gate approves the sparse attention at product
  // length (the Lead's ruling of 2026-10-29, MAILBOX 23:05). At 124 frames the sparse path is 0.61 cosine from the dense path the engine
  // ran and saves a tenth of a step, and at 4.0 `auto` chose it from a 4-tile budget up, which a 124-frame clip has.
  double auto_min_budget_tiles{std::numeric_limits<double>::infinity()};
};

// How far one layer's sparse attention is from the dense attention over the same query, key and value (VedaOptions::audit).
struct VedaAudit {
  std::uint32_t step{0};
  std::uint32_t layer{0};
  double rel_l2{0.0};         // over every row
  double rel_l2_target{0.0};  // over the target video rows (the rows the tiles cover)
  double rel_l2_other{0.0};   // over the text, audio and condition rows (the global tiles)
  double cosine{0.0};         // over every row
  std::vector<double> head_rel_l2;  // per head, over the target video rows
  double mass_kept{-1.0};           // the share of dense attention's weight the kept tiles hold (VedaOptions::measure_mass); -1: not measured
};

// What a job's attention did, for the receipt and for the tests.
struct VedaStats {
  std::string plan;                  // the tile plan the job used ("1x1_t37")
  bool plan_exact{false};            // the plan was searched on this grid's size, not only the nearest one
  std::uint32_t layouts{0};          // distinct tile shapes built for the job
  std::int64_t tiles{0};             // the sequence's tiles, in the first layout (shapes pad differently)
  std::int64_t video_tiles{0};       // the target's tiles, in the first layout: the columns the sparse budget is spread over
  double budget_tiles{0.0};          // key tiles a target query tile keeps (itself included, the global tiles not): the generated block's
                                     // budget, averaged over the plan's shapes. Under about 3 the sparse attention keeps little of the
                                     // dense attention's weight and the clip is better run dense (a 7-latent-frame clip has 1.7)
  bool device_scores{false};         // the backend's TILE_SCORES scored the tiles (otherwise the host reference)
  std::uint64_t layers{0};           // layer calls
  std::uint64_t chunks{0};           // launches of the sparse attention (one per chunk of heads of a group)
  std::uint64_t kept_tiles{0};       // key tiles the selections kept, summed over every query tile of every head
  std::uint64_t dense_tiles{0};      // what dense attention over the same tiles would have kept (tiles * tiles per head)
  std::vector<VedaAudit> audit;      // VedaOptions::audit, in the order the layers ran
  double density() const noexcept { return dense_tiles == 0 ? 0.0 : static_cast<double>(kept_tiles) / static_cast<double>(dense_tiles); }
};

class H3VedaAttention final : public SparseAttention {
 public:
  // `predictor` must outlive the job; the context is the one the transformer runs on (the calls it makes are ordered on its stream
  // between the block's projections and its output projection).
  static Result<std::unique_ptr<H3VedaAttention>> create(host::Context& context, std::shared_ptr<const VedaPredictor> predictor,
                                                         VedaOptions options = {});
  ~H3VedaAttention() override;

  // `call.out` must have one row more than the sequence: the scatter parks the padding slots in it (the block allocates it so).
  Status attend(const AttentionCall& call) override;
  Status begin_job(const PackedLayout& layout, const VedaLayout& veda) override;
  Status begin_step(std::uint32_t step, std::uint32_t steps, double tau) override;
  void end_job() noexcept override;
  // The tile plan of the job on the host, nothing on the device: serves when the budget gives a video query tile
  // VedaOptions::auto_min_budget_tiles key tiles or more (or keeps every tile), and says why when it does not. With the default minimum
  // (infinity) it serves no job: `auto` is dense flash, and the budget is still reported. A job the plan cannot cover (a sequence of more
  // tiles than the kernel runs) is declined with the module's own reason.
  SparseAdvice advise(const PackedLayout& layout, const VedaLayout& veda) const override;
  std::string kernel() const override { return "veda"; }
  // The job's VedaStats as the receipt's JSON object: {"plan", "plan_exact", "layouts", "tiles", "device_scores", "layers", "chunks",
  // "kept_tiles", "dense_tiles", "density"}.
  std::string report() const override;

  // The job so far (valid after begin_job, until the next one).
  const VedaStats& stats() const noexcept;

 private:
  struct Impl;
  explicit H3VedaAttention(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// The factory the pipeline and the engine take: every job gets a module over the same opened predictor (the bundle is opened on the first
// job and kept; a bundle that cannot be opened fails that job with the reason).
SparseAttentionFactory make_veda_factory(std::filesystem::path predictor, VedaOptions options = {});

}  // namespace zethus::h3
