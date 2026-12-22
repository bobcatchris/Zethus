"""Minimal protobuf wire-format codec (encoder + decoder), stdlib only.

The native core encodes its side of the protocol with generated protobuf code
(``ipc/proto/zethus_ipc.proto``). The gateway side must stay dependency-light
(the studio's interpreter is not guaranteed to carry the protobuf runtime), so
this module speaks the protobuf wire format directly:

* tag = (field_number << 3) | wire_type, varint-encoded
* wire type 0 varint (uint32/uint64/enum/bool/int64), 1 fixed64 (double),
  2 length-delimited (string/bytes/message), 5 fixed32
* proto3 semantics: default-valued scalars (0, 0.0, "", b"", False) are not
  serialized; a decoded absent field reads as its default
* signed int64 (the generate seed) encodes as a 10-byte two's-complement
  varint when negative, exactly like protobuf
* unknown fields are skipped, so a peer may add fields this build does not know

Messages are declared in ``messages.py`` as a registry of field tables,
``{type_name: {field_number: (name, kind)}}``. ``kind`` is one of ``v`` (uint
varint), ``i`` (signed int64), ``d`` (double), ``s`` (string), ``b`` (bytes),
``m:TypeName`` (nested message) — each optionally prefixed ``*`` for a
repeated field. encode/decode work on plain dicts.
"""
from __future__ import annotations

import struct

_WT_VARINT, _WT_FIXED64, _WT_LEN, _WT_FIXED32 = 0, 1, 2, 5

_MAX_FIELD_NUMBER = (1 << 29) - 1          # protobuf field numbers fit 29 bits
_U64 = (1 << 64) - 1


def encode_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("use an INT64 field for negative values")
    if value > _U64:
        raise OverflowError(f"varint out of range: {value}")
    out = bytearray()
    while True:
        bits = value & 0x7F
        value >>= 7
        if value:
            out.append(bits | 0x80)
        else:
            out.append(bits)
            return bytes(out)


def decode_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    """(value, next_pos); raises ValueError on truncation or > 10 bytes."""
    result = 0
    shift = 0
    start = pos
    while True:
        if pos >= len(buf):
            raise ValueError("truncated varint")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
        if pos - start > 10:
            raise ValueError("varint too long")


def _parse_kind(kind: str) -> tuple[bool, str]:
    repeated = kind.startswith("*")
    return repeated, kind[1:] if repeated else kind


# the wire type each scalar kind rides; a nested message (m:...) is length-delimited
# like "s"/"b" and is checked separately
_KIND_WIRE_TYPE = {"v": _WT_VARINT, "i": _WT_VARINT, "I": _WT_VARINT, "B": _WT_VARINT,
                   "d": _WT_FIXED64, "D": _WT_FIXED64,
                   "s": _WT_LEN, "b": _WT_LEN}


def encode_message(registry: dict, type_name: str, values: dict) -> bytes:
    fields = registry[type_name]
    out = bytearray()
    for number in sorted(fields):
        name, kind = fields[number]
        if values.get(name) is None:
            continue
        repeated, base = _parse_kind(kind)
        items = values[name] if repeated else (values[name],)
        for item in items:
            _encode_field(out, registry, number, base, item)
    return bytes(out)


def _encode_field(out: bytearray, registry: dict, number: int, base: str, value) -> None:
    if base == "v":
        ivalue = int(value)
        if ivalue:
            out += _tag(number, _WT_VARINT) + encode_varint(ivalue)
    elif base == "i":
        ivalue = int(value)
        if ivalue:
            out += _tag(number, _WT_VARINT) + encode_varint(ivalue & _U64)
    elif base == "I":
        # explicit presence (proto3 `optional`), the integer twin of "D": 0 is a meaningful value (a thinking
        # allowance of 0 is "no thinking", not "unspecified") and must reach the wire
        out += _tag(number, _WT_VARINT) + encode_varint(int(value) & _U64)
    elif base == "d":
        fvalue = float(value)
        if fvalue != 0.0:
            out += _tag(number, _WT_FIXED64) + struct.pack("<d", fvalue)
    elif base == "D":
        # explicit presence (proto3 `optional`): 0.0 is a meaningful measurement
        # (the shared-memory spill is judged at 0.0) and must reach the wire
        out += _tag(number, _WT_FIXED64) + struct.pack("<d", float(value))
    elif base == "B":
        if value:
            out += _tag(number, _WT_VARINT) + encode_varint(1)
    elif base == "s":
        raw = str(value).encode("utf-8")
        if raw:
            out += _tag(number, _WT_LEN) + encode_varint(len(raw)) + raw
    elif base == "b":
        raw = bytes(value)
        if raw:
            out += _tag(number, _WT_LEN) + encode_varint(len(raw)) + raw
    elif base.startswith("m:"):
        nested = encode_message(registry, base[2:], value)
        out += _tag(number, _WT_LEN) + encode_varint(len(nested)) + nested
    else:
        raise ValueError(f"unknown schema kind {base!r}")


def _tag(field_number: int, wire_type: int) -> bytes:
    return encode_varint((field_number << 3) | wire_type)


def decode_message(registry: dict, type_name: str, buf: bytes | memoryview) -> dict:
    """Parse one message into a dict keyed by field name; absent fields stay
    absent (proto3: callers treat them as defaults). Raises ValueError on any
    truncation, bad tag, unsupported wire type, or a wire type that contradicts
    the field's declared kind — a malformed frame must be refused before its
    contents are trusted (plan section 4.1), matching the core's decoder."""
    fields = registry[type_name]
    view = memoryview(bytes(buf))
    pos = 0
    out: dict = {}
    end = len(view)
    while pos < end:
        tag, pos = decode_varint(view, pos)
        number, wire_type = tag >> 3, tag & 7
        if number == 0 or number > _MAX_FIELD_NUMBER:
            raise ValueError(f"invalid field number {number}")
        if wire_type == _WT_VARINT:
            value, pos = decode_varint(view, pos)
        elif wire_type == _WT_FIXED64:
            if pos + 8 > end:
                raise ValueError("truncated fixed64")
            value = struct.unpack_from("<d", view, pos)[0]
            pos += 8
        elif wire_type == _WT_FIXED32:
            if pos + 4 > end:
                raise ValueError("truncated fixed32")
            value = struct.unpack_from("<f", view, pos)[0]
            pos += 4
        elif wire_type == _WT_LEN:
            size, pos = decode_varint(view, pos)
            if pos + size > end:
                raise ValueError("truncated length-delimited field")
            value = bytes(view[pos:pos + size])
            pos += size
        else:
            raise ValueError(f"unsupported wire type {wire_type}")
        entry = fields.get(number)
        if entry is None:
            continue                              # forward compatibility: skip unknown field
        name, kind = entry
        repeated, base = _parse_kind(kind)
        expected = _WT_LEN if base.startswith("m:") else _KIND_WIRE_TYPE.get(base)
        if expected is not None and wire_type != expected:
            # a length-delimited payload under a varint tag used to decode as raw
            # bytes; the core's decoder refuses the mismatch, so the mirror does too
            raise ValueError(f"field {number} ({name}): kind {base!r} expects wire "
                             f"type {expected}, frame carries {wire_type}")
        if base == "v":
            decoded = value
        elif base == "i" or base == "I":
            decoded = value - (1 << 64) if value >= (1 << 63) else value
        elif base == "d" or base == "D":
            decoded = value
        elif base == "B":
            decoded = bool(value)
        elif base == "s":
            decoded = value.decode("utf-8")
        elif base == "b":
            decoded = value
        elif base.startswith("m:"):
            decoded = decode_message(registry, base[2:], value)
        else:
            raise ValueError(f"unknown schema kind {base!r}")
        if repeated:
            out.setdefault(name, []).append(decoded)
        else:
            out[name] = decoded
    return out
