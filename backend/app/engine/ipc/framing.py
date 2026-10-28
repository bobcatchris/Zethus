"""Length-prefixed frame transport (plan section 4.1).

A frame is a 4-byte little-endian unsigned length followed by exactly that
many bytes of one serialized Envelope. Both channel kinds (control and
events) carry the same framing. A frame whose declared length exceeds the
configured maximum is refused *before* its bytes are read or allocated.
"""
from __future__ import annotations

import struct

from . import protocol as P

_LEN = struct.Struct("<I")


class FrameTooLarge(P.ProtocolError):
    pass


class ConnectionClosed(P.ProtocolError):
    pass


def write_frame(write_all, data: bytes, max_frame: int | None = None) -> None:
    """Send one frame through ``write_all(data)``. ``write_all`` must loop
    until every byte is out (pipes and sockets may accept partial writes)."""
    limit = P.max_frame_bytes() if max_frame is None else max_frame
    if len(data) > limit:
        raise FrameTooLarge(f"outgoing frame is {len(data)} bytes, above the {limit} byte limit")
    write_all(_LEN.pack(len(data)) + data)


def read_exact(read_some, count: int) -> bytes:
    """Accumulate exactly ``count`` bytes from ``read_some`` (which returns
    b'' at end of stream)."""
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        chunk = read_some(remaining)
        if not chunk:
            raise ConnectionClosed("peer closed the channel mid-frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(read_some, max_frame: int | None = None) -> bytes:
    """Read one complete frame. The length prefix is checked against the limit
    before a single payload byte is buffered."""
    limit = P.max_frame_bytes() if max_frame is None else max_frame
    (length,) = _LEN.unpack(read_exact(read_some, 4))
    if length > limit:
        raise FrameTooLarge(f"peer announced a {length} byte frame, above the {limit} byte limit")
    if length == 0:
        raise P.ProtocolError("zero-length frames are not valid envelopes")
    return read_exact(read_some, length)
