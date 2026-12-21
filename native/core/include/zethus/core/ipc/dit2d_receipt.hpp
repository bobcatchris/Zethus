#pragma once

#include <string_view>

#include "zethus/core/dit2d_pipeline.hpp"
#include "zethus/formats/json.hpp"

namespace zethus::ipc {

// The dit2d result's provenance, written from the pipeline's own stage record (PipelineOutcome::stages): every stage
// the pipeline can run says where it ran, the stages a job of this shape did not need say "unused", and the kernels
// are the ones the stages that ran submitted to the host layer - never a stamp the route put on the job.
//
// Writes into the open result object: `execution_mode`, and - when the record speaks for work that ran -
// `component_routes`, `kernel_ids`, `stage_kernels`, `stage_work`, `phases` and `phase_ms`. Returns the execution mode
// written: "native" when every stage the job had ran in the core (its own backend, or its CPU for the export), "staged"
// when the gateway supplied a stage's output (the IPC route never does; a direct caller can), and "unrecorded" when the
// outcome carries no stage record - then no route and no kernel id is written either, so an audit that requires them
// fails by name instead of passing on a stamp.
std::string_view write_dit2d_stage_receipt(json::Writer& w, const core::dit2d::PipelineOutcome& outcome);

// The result's identity, as the video lanes write it: the engine that ran the job and the family it ran. The native receipt judge
// (tools/ops/native_receipt_judge.py) reads both before it rules on a receipt.
void write_dit2d_result_identity(json::Writer& w, std::string_view family);

}  // namespace zethus::ipc
