"""Read scalar W&B history from offline transaction logs without importing the SDK."""
from __future__ import annotations

import json
import struct
from pathlib import Path


def _varint(data, pos):
    value = 0
    for shift in range(0, 70, 7):
        if pos >= len(data):
            raise ValueError("Truncated protobuf varint")
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError("Invalid protobuf varint")


def _fields(data):
    pos = 0
    while pos < len(data):
        tag, pos = _varint(data, pos)
        number, wire = tag >> 3, tag & 7
        if not number:
            raise ValueError("Invalid protobuf field")
        if wire == 0:
            value, pos = _varint(data, pos)
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value = data[pos:pos + size]
            pos += size
        elif wire == 2:
            size, pos = _varint(data, pos)
            value = data[pos:pos + size]
            pos += size
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        if pos > len(data):
            raise ValueError("Truncated protobuf field")
        yield number, wire, value


def _records(path: Path):
    # W&B uses a 7-byte file header and LevelDB-style 32 KiB blocks.
    with path.open("rb") as f:
        header = f.read(7)
        if len(header) != 7 or struct.unpack("<4sHB", header) != (b":W&B", 0xBEE1, 0):
            raise ValueError("Unrecognized W&B transaction header")
        parts = None
        while True:
            remaining = 32768 - f.tell() % 32768
            if remaining < 7:
                padding = f.read(remaining)
                if not padding and parts is None:
                    break
                if len(padding) != remaining or any(padding):
                    raise ValueError("Invalid W&B block padding")
                continue
            header = f.read(7)
            if not header:
                if parts is not None:
                    raise ValueError("Incomplete fragmented record")
                break
            if len(header) != 7:
                raise ValueError("Truncated record header")
            _, size, kind = struct.unpack("<IHB", header)
            if size > remaining - 7 or kind not in (1, 2, 3, 4):
                raise ValueError("Invalid W&B record framing")
            data = f.read(size)
            if len(data) != size:
                raise ValueError("Truncated W&B record")
            if kind == 1:
                if parts is not None:
                    raise ValueError("Unexpected full record")
                yield data
            elif kind == 2:
                if parts is not None:
                    raise ValueError("Unexpected first fragment")
                parts = [data]
            elif kind == 3:
                if parts is None:
                    raise ValueError("Unexpected middle fragment")
                parts.append(data)
            else:
                if parts is None:
                    raise ValueError("Unexpected last fragment")
                parts.append(data)
                yield b"".join(parts)
                parts = None


def _item(data):
    key, nested, value, fallback = "", [], None, None
    for number, wire, raw in _fields(data):
        if number == 1 and wire == 2:
            key = raw.decode("utf-8")
        elif number == 2 and wire == 2:
            nested.append(raw.decode("utf-8"))
        elif number == 3 and wire == 0:
            value = None
        elif number == 4 and wire == 0:
            value = bool(raw)
        elif number == 5 and wire == 0:
            value = (raw >> 1) ^ -(raw & 1)
        elif number == 6 and wire == 1:
            value = struct.unpack("<d", raw)[0]
        elif number == 7 and wire == 2:
            value = raw.decode("utf-8")
        elif number == 8 and wire == 2:
            value = json.loads(raw)
        elif number == 16 and wire == 2:
            fallback = raw.decode("utf-8")
    if value is None and fallback is not None:
        value = json.loads(fallback)
    return key or "/".join(nested), value


def history(path: Path):
    """Yield history mappings, preserving W&B step when supplied."""
    for record in _records(path):
        for number, wire, raw in _fields(record):
            if number != 2 or wire != 2:
                continue
            row = {}
            for field, kind, data in _fields(raw):
                if field == 1 and kind == 2:
                    key, value = _item(data)
                    if key:
                        row[key] = value
                elif field == 2 and kind == 2:
                    for n, w, v in _fields(data):
                        if n == 1 and w == 0:
                            row.setdefault("_step", v)
            yield row
