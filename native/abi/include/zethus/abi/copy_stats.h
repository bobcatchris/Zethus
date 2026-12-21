/* The layout of a side-channel export, not a function of the frozen table in backend.h: zethus_backend_copy_stats. A host resolves the
 * export by name (native/core/backend_host.cpp); a plugin that does not have it has nothing to answer, and the host says Unsupported
 * rather than reading zeros. The table's revision numbers do not move for it, as they did not for zethus_backend_w4a8_decode.
 *
 * What a context's copies cost, by the plugin's own bookkeeping: read where the work is handed to the driver and never from a vendor
 * query. Cumulative since the context was created; a caller that wants one job's share reads the counters before and after the job,
 * which is how the core reports them for a context that lives across jobs.
 *
 * A caller sets struct_size to at least ZETHUS_CONTEXT_COPY_STATS_SIZE_1; a later version may append fields, and a callee writes only
 * the ones it knows. Whatever the status, struct_size is the caller's and stays; on any status but ZETHUS_OK nothing else of *out is
 * touched. A null out or a struct_size below the size above is ZETHUS_ERROR_INVALID_ARGUMENT, a stale or foreign context
 * ZETHUS_ERROR_INVALID_HANDLE.
 *
 * The time fields are nanoseconds. The ones whose comment says host are on the host's steady clock; the ones that say device are
 * elapsed device time between two GPU events.
 */
#ifndef ZETHUS_ABI_COPY_STATS_H
#define ZETHUS_ABI_COPY_STATS_H

#include <stdint.h>

#define ZETHUS_CONTEXT_COPY_STATS_SIZE_1 224u

typedef struct zethus_context_copy_stats {
  uint32_t struct_size;
  uint32_t reserved;             /* written 0 */
  uint64_t calls;                /* buffer_upload_async calls that succeeded: logical requests, not submissions */
  uint64_t bytes;                /* the bytes those calls asked for */
  uint64_t submits;              /* host to device submissions the runtime accepted, one per copy call at the enqueue: a split copy is several, and
                                    a copy a step graph recorded is one more at every play of the graph */
  uint64_t submit_bytes;         /* the bytes those submissions carry */
  uint64_t sync_uploads;         /* buffer_upload calls that succeeded (the synchronous uploads: a resident set's create and reload are among them) */
  uint64_t sync_upload_bytes;    /* the bytes those calls asked for */
  uint64_t pad_bytes;            /* staging room the alignment of the next copy took and no submission carried */
  uint64_t graph_copies;         /* copies recorded into step graphs, counted once here at the recording (their plays are in submits) */
  uint64_t graph_plays;          /* step graphs played */
  uint64_t downloads;            /* device to host copies that succeeded */
  uint64_t download_bytes;       /* the bytes those carried */
  uint64_t memcpy_ns;            /* host: the memcpy into the staging ring */
  uint64_t ring_wait_ns;         /* host: stood waiting for a staging slot the DMA engine was still reading */
  uint64_t ring_waits;           /* the times it did */
  uint64_t sync_ns;              /* host: stood inside context_synchronize */
  uint64_t syncs;                /* the times it did */
  uint64_t download_ns;          /* host: stood inside buffer_download */
  uint64_t sync_upload_ns;       /* host: stood inside buffer_upload: on a backend whose synchronous upload waits for the stream, that wait; on one that stages
                                    it through a ring, the staging and any wait for a slot */
  uint64_t mark_enqueue_ns;      /* host: the cost of queueing the wait behind a mark. A CPU enqueue time and not a stall: the stall is mark_stall_ns */
  uint64_t mark_stall_ns;        /* device: the copy stream stood waiting for a mark, from two timing events in the staging slot that carries the wait */
  uint64_t mark_stalls;          /* the waits so timed */
  uint64_t dma_ns;               /* device: the DMA of the staging slots, between two timing events on the copy stream */
  uint64_t dma_slots;            /* the slots so timed */
  uint64_t dma_dropped;          /* spans the runtime would not time: an unmeasured span, never a zero */
  uint64_t stall_dropped;        /* mark waits the runtime would not time, the same way */
  uint64_t slot_opens;           /* staging slots opened (a copy opens one when the open one is full, and a mark wait always gets one of its own) */
  uint32_t slots_in_flight_peak; /* the most staging slots the DMA engine held at once */
  uint32_t reserved2;            /* written 0 */
} zethus_context_copy_stats;

/* Not measured, and said here so nobody reads a zero as one: the compute stream's own wait at a fence (context_fence_uploads), which no
 * host clock sees. What a host can observe of it is where the host itself stands: sync_ns, download_ns and ring_wait_ns.
 *
 * A device-timed field is read together with its count, never alone: mark_stall_ns stands for mark_stalls waits and dma_ns for dma_slots
 * slots, and a count of zero says that nothing was timed (a backend without the events, or a context that made no such copy), which is not
 * a measured zero. What was not timed because the runtime refused is counted in stall_dropped and dma_dropped, never added as zero.
 */

#endif /* ZETHUS_ABI_COPY_STATS_H */
