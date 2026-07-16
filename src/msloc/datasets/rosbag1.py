"""Minimal ROS1 bag reader for offline dataset conversion.

This module intentionally implements only the subset needed by the Hilti 2021
bags used in the thesis experiments: bz2/none chunks, connection records, and
raw message iteration by topic.
"""

from __future__ import annotations

import bz2
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class BagConnection:
    conn_id: int
    topic: str
    msg_type: str


@dataclass(frozen=True)
class BagMessage:
    topic: str
    msg_type: str
    data: bytes


def parse_ros1_header(raw: bytes) -> dict[str, bytes]:
    """Parse a ROS1 bag record header into raw key/value fields."""
    fields: dict[str, bytes] = {}
    offset = 0
    while offset < len(raw):
        if offset + 4 > len(raw):
            raise ValueError("truncated ROS1 header field length")
        field_len = struct.unpack_from("<I", raw, offset)[0]
        offset += 4
        field = raw[offset : offset + field_len]
        offset += field_len
        key, sep, value = field.partition(b"=")
        if not sep:
            raise ValueError("ROS1 header field does not contain '='")
        fields[key.decode("utf-8", "replace")] = value
    return fields


def _read_record(stream) -> tuple[dict[str, bytes], bytes] | None:
    length_raw = stream.read(4)
    if len(length_raw) < 4:
        return None
    header_len = struct.unpack("<I", length_raw)[0]
    header = parse_ros1_header(stream.read(header_len))
    data_len_raw = stream.read(4)
    if len(data_len_raw) < 4:
        return None
    data_len = struct.unpack("<I", data_len_raw)[0]
    return header, stream.read(data_len)


def _iter_chunk_records(raw: bytes) -> Iterable[tuple[dict[str, bytes], bytes]]:
    offset = 0
    while offset < len(raw):
        if offset + 4 > len(raw):
            break
        header_len = struct.unpack_from("<I", raw, offset)[0]
        offset += 4
        header = parse_ros1_header(raw[offset : offset + header_len])
        offset += header_len
        if offset + 4 > len(raw):
            break
        data_len = struct.unpack_from("<I", raw, offset)[0]
        offset += 4
        data = raw[offset : offset + data_len]
        offset += data_len
        yield header, data


def _u32(raw: bytes) -> int:
    return struct.unpack("<I", raw)[0]


def read_connections(path: Path | str) -> dict[int, BagConnection]:
    """Return connection metadata keyed by connection id."""
    bag_path = Path(path)
    conns: dict[int, BagConnection] = {}
    with bag_path.open("rb") as stream:
        magic = stream.readline()
        if magic.rstrip() != b"#ROSBAG V2.0":
            raise ValueError(f"unsupported bag magic: {magic!r}")
        while True:
            rec = _read_record(stream)
            if rec is None:
                break
            header, data = rec
            op = header.get("op", b"")
            if op[:1] != b"\x07":
                continue
            conn_id = _u32(header["conn"])
            topic = header["topic"].decode("utf-8", "replace")
            details = parse_ros1_header(data)
            msg_type = details.get("type", b"").decode("utf-8", "replace")
            conns[conn_id] = BagConnection(conn_id, topic, msg_type)
    return conns


def iter_messages(path: Path | str, *, topics: set[str] | None = None) -> Iterable[BagMessage]:
    """Yield raw messages from selected topics in storage order."""
    bag_path = Path(path)
    connections = read_connections(bag_path)
    wanted_conn_ids = {
        conn_id
        for conn_id, conn in connections.items()
        if topics is None or conn.topic in topics
    }
    with bag_path.open("rb") as stream:
        magic = stream.readline()
        if magic.rstrip() != b"#ROSBAG V2.0":
            raise ValueError(f"unsupported bag magic: {magic!r}")
        while True:
            rec = _read_record(stream)
            if rec is None:
                break
            header, data = rec
            if header.get("op", b"")[:1] != b"\x05":
                continue
            compression = header.get("compression", b"none").decode("utf-8", "replace")
            if compression == "bz2":
                chunk = bz2.decompress(data)
            elif compression == "none":
                chunk = data
            else:
                raise ValueError(f"unsupported bag compression: {compression}")
            for msg_header, msg_data in _iter_chunk_records(chunk):
                if msg_header.get("op", b"")[:1] != b"\x02":
                    continue
                conn_id = _u32(msg_header["conn"])
                if conn_id not in wanted_conn_ids:
                    continue
                conn = connections[conn_id]
                yield BagMessage(conn.topic, conn.msg_type, msg_data)
