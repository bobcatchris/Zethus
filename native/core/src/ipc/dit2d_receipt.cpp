#include "zethus/core/ipc/dit2d_receipt.hpp"

#include "zethus/core/ipc/copy_receipt.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace zethus::ipc {

namespace {

using StageRoute = core::dit2d::PipelineOutcome::StageRoute;

// A stage the record speaks for: one that ran in the core. Unused and staged stages are listed, never counted.
bool ran(const StageRoute& stage) { return stage.route == "native" || stage.route == "host"; }

std::uint64_t milliseconds(double seconds) {
  return seconds > 0.0 ? static_cast<std::uint64_t>(seconds * 1000.0 + 0.5) : 0;
}

}  // namespace

std::string_view write_dit2d_stage_receipt(json::Writer& w, const core::dit2d::PipelineOutcome& outcome) {
  bool recorded = false;
  bool staged = false;
  for (const StageRoute& stage : outcome.stages) {
    recorded = recorded || ran(stage);
    staged = staged || stage.route == "staged";
  }
  const std::string_view mode = !recorded ? "unrecorded" : staged ? "staged" : "native";
  w.key("execution_mode").value(mode);
  // A record with nothing that ran has nothing to vouch for: no route and no kernel id is written for it.
  if (!recorded) return mode;

  w.key("component_routes").begin_object();
  for (const StageRoute& stage : outcome.stages) w.key(stage.component).value(stage.route);
  w.end_object();

  // An unused or staged stage has no kernels, whatever it was handed: only a stage that ran in the core publishes them.
  w.key("kernel_ids").begin_array();
  std::vector<std::string> published;
  for (const StageRoute& stage : outcome.stages) {
    if (stage.route != "native") continue;
    for (const std::string& kernel : stage.kernels) {
      if (std::find(published.begin(), published.end(), kernel) == published.end()) {
        published.push_back(kernel);
        w.value(kernel);
      }
    }
  }
  w.end_array();

  w.key("stage_kernels").begin_object();
  for (const StageRoute& stage : outcome.stages) {
    w.key(stage.component).begin_array();
    if (stage.route == "native") {
      for (const std::string& kernel : stage.kernels) w.value(kernel);
    }
    w.end_array();
  }
  w.end_object();

  // What each stage that ran submitted: its wall time, its transfers (calls and bytes, each way) and its GEMM and
  // operation counts, from the host layer's own ledger.
  w.key("stage_work").begin_object();
  for (const StageRoute& stage : outcome.stages) {
    if (!ran(stage)) continue;
    w.key(stage.component).begin_object();
    w.key("ms").value(milliseconds(stage.seconds));
    w.key("uploads").value(stage.uploads);
    w.key("upload_bytes").value(stage.upload_bytes);
    w.key("downloads").value(stage.downloads);
    w.key("download_bytes").value(stage.download_bytes);
    w.key("gemms").value(stage.gemms);
    w.key("ops").value(stage.ops);
    if (stage.copy_counted) {
      // The same stage's copies by the plugin's own count: what the driver was handed (submissions, where the ledger's uploads are
      // requests) and where the host stood waiting. A backend that does not count writes no copy key: zeros are never how it says so.
      w.key("copy").begin_object();
      write_copy_stats(w, stage.copy);
      w.key("contexts_lost").value(static_cast<unsigned>(stage.copy_contexts_lost));
      w.end_object();
    }
    if (stage.vector_counted && stage.vector_uploads.uploads > 0) {
      // What the Krea DiT's blocks spent uploading their four norm vectors in the stage, by the block's own count (H3Block::VectorStats): the
      // source read, the staging and the upload call, to read beside the plugin's copy record. A stage that counted and uploaded none, or a
      // job with no Krea DiT, writes no key: no row of zeros.
      w.key("vector_uploads").begin_object();
      write_vector_stats(w, stage.vector_uploads);
      write_vector_packed(w, stage.vector_uploads);
      w.end_object();
    }
    w.end_object();
  }
  w.end_object();

  write_op_profile(w);

  w.key("phases").begin_array();
  for (const StageRoute& stage : outcome.stages) {
    if (ran(stage)) w.value(stage.phase);
  }
  w.end_array();
  w.key("phase_ms").begin_object();
  for (const StageRoute& stage : outcome.stages) {
    if (ran(stage)) w.key(stage.phase).value(milliseconds(stage.seconds));
  }
  w.key("end_to_end").value(static_cast<std::uint64_t>(outcome.duration_ms + 0.5));
  w.end_object();
  return mode;
}

void write_dit2d_result_identity(json::Writer& w, std::string_view family) {
  w.key("engine").value("zethus-core");
  w.key("family").value(family);
}

}  // namespace zethus::ipc
