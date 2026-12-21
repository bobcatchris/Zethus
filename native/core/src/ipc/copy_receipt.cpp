#include "zethus/core/ipc/copy_receipt.hpp"

namespace zethus::ipc {

void write_copy_stats(json::Writer& w, const host::CopyStats& c) {
  w.key("calls").value(c.calls);
  w.key("bytes").value(c.bytes);
  w.key("submits").value(c.submits);
  w.key("submit_bytes").value(c.submit_bytes);
  w.key("sync_uploads").value(c.sync_uploads);
  w.key("sync_upload_bytes").value(c.sync_upload_bytes);
  w.key("pad_bytes").value(c.pad_bytes);
  w.key("graph_copies").value(c.graph_copies);
  w.key("graph_plays").value(c.graph_plays);
  w.key("downloads").value(c.downloads);
  w.key("download_bytes").value(c.download_bytes);
  w.key("memcpy_ns").value(c.memcpy_ns);
  w.key("ring_wait_ns").value(c.ring_wait_ns);
  w.key("ring_waits").value(c.ring_waits);
  w.key("sync_ns").value(c.sync_ns);
  w.key("syncs").value(c.syncs);
  w.key("download_ns").value(c.download_ns);
  w.key("sync_upload_ns").value(c.sync_upload_ns);
  w.key("mark_enqueue_ns").value(c.mark_enqueue_ns);
  w.key("mark_stall_ns").value(c.mark_stall_ns);
  w.key("mark_stalls").value(c.mark_stalls);
  w.key("dma_ns").value(c.dma_ns);
  w.key("dma_slots").value(c.dma_slots);
  w.key("dma_dropped").value(c.dma_dropped);
  w.key("stall_dropped").value(c.stall_dropped);
  w.key("slot_opens").value(c.slot_opens);
  w.key("slots_in_flight_peak").value(static_cast<unsigned>(c.slots_in_flight_peak));
}

void write_vector_stats(json::Writer& w, const h3::H3Block::VectorStats& v) {
  w.key("uploads").value(v.uploads);
  w.key("payload_bytes").value(v.payload_bytes);
  w.key("pad_bytes").value(v.pad_bytes);
  w.key("source_ns").value(v.source_ns);
  w.key("pack_ns").value(v.pack_ns);
  w.key("upload_ns").value(v.upload_ns);
  w.key("staging_allocations").value(v.staging_allocations);
  w.key("pack_buffer_bytes").value(v.pack_buffer_bytes);
}

void write_vector_packed(json::Writer& w, const h3::H3Block::VectorStats& v) { w.key("packed").value(v.pack_buffer_bytes > 0); }

void write_op_profile(json::Writer& w) { w.key("op_profile").value(host::op_profile_enabled()); }

}  // namespace zethus::ipc
