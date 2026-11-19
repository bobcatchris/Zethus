"""Gateway <-> native-core IPC (plan sections 3 and 4).

The bridge between the FastAPI gateway and the C++20 ``zethus-core`` process:
a versioned envelope protocol over length-prefixed frames on Windows named
pipes / unix-domain sockets, one control channel (commands; cancel is never
queued behind bulk traffic) and one event channel (the preserved worker event
stream), with large payloads named by shared-memory descriptors.

* ``protocol``    constants: version, kinds, reject codes, endpoints
* ``wire``        dependency-free protobuf wire-format codec
* ``messages``    the message registry (mirror of ``proto/zethus_ipc.proto``)
* ``framing``     length-prefixed frames with pre-allocation size guards
* ``transport``   named-pipe / UDS client and (mock-only) server
* ``native_client`` ``ZethusCoreClient``: handshake, commands, event relay
* ``mock_core``   a conformance mock of the core (tests + the v1.0 reference)
* ``routing``     qualification manifest -> native or legacy, with reasons

Everything here is torch-free and ROCm-free; the gateway may import it all.
"""
from . import framing, messages, mock_core, native_client, protocol, routing, transport, wire
from .native_client import (JobCancelled, JobFailed, JobRejected, RegionOutOfRange,
                            ZethusCoreClient, read_shared_region)
from .protocol import NativeCoreUnavailable, ProtocolError
from .routing import (RouteDecision, capability_cell, connected_core_capabilities,
                     force_route, h3_tokens, job_inputs, production_route_for, route_for, stage2_tokens)

__all__ = [
    "framing", "messages", "mock_core", "native_client", "protocol", "routing", "transport", "wire",
    "JobCancelled", "JobFailed", "JobRejected", "RegionOutOfRange", "ZethusCoreClient",
    "read_shared_region", "NativeCoreUnavailable", "ProtocolError",
    "RouteDecision", "capability_cell", "route_for",
    "force_route", "production_route_for", "connected_core_capabilities", "stage2_tokens", "h3_tokens", "job_inputs",
]
