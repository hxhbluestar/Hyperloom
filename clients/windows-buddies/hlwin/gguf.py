# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Validate local GGUF v2/v3 shard headers and tensor ranges without reading tensor data."""

from __future__ import annotations

import math
import os
import re
import stat
import struct
from pathlib import Path
from typing import BinaryIO

_SHARD = re.compile(r"(.+)-([0-9]+)(-of-([0-9]+)\.gguf)", re.I)
_MAX_PARTS = 1024
_MAX_HEADER = 256 * 1024**2
_MAX_TABLE = 500_000
_MAX_NAME = 65_536
_MAX_ALIGNMENT = 65_536
_ARCH = "general.architecture"
_ALIGNMENT = "general.alignment"
_PART = "split.no"
_COUNT = "split.count"
_TOTAL = "split.tensors.count"
_SPLIT_FIELDS = {_PART, _COUNT, _TOTAL}
_LAYERS = ".block_count"
_CONTEXT = ".context_length"
_FIELDS = {_ARCH, _ALIGNMENT, *_SPLIT_FIELDS}
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
_DEFAULT_ALIGNMENT = 32
_PACKED_16_WITH_SCALE = 18

# ggml type ID to encoded bytes, grouped by elements per storage block.
_BLOCKS = {
    kind: (elements, size)
    for elements, sizes in {
        1: {
            kind: struct.calcsize("<" + fmt)
            for kind, fmt in {0: "f", 1: "e", 24: "b", 25: "h", 26: "i", 27: "q", 28: "d", 30: "H", 43: "B"}.items()
        },
        32: {2: _PACKED_16_WITH_SCALE, 3: 20, 6: 22, 7: 24, 8: 34, 9: 36, 20: _PACKED_16_WITH_SCALE, 39: 17},
        64: {40: 36, 42: _PACKED_16_WITH_SCALE},
        128: {41: _PACKED_16_WITH_SCALE},
        256: {
            10: 84,
            11: 110,
            12: 144,
            13: 176,
            14: 210,
            15: 292,
            16: 66,
            17: 74,
            18: 98,
            19: 50,
            21: 110,
            22: 82,
            23: 136,
            29: 56,
            34: 54,
            35: 66,
        },
    }.items()
    for kind, size in sizes.items()
}


def _ordinary(path: Path) -> os.stat_result:
    try:
        info = path.lstat()
    except OSError as exc:
        raise ValueError(f"Missing or inaccessible model path: {path}") from exc
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"Linked model path: {path}")
    return info


def parts(first: Path) -> list[Path]:
    """Resolve a single GGUF or every sibling of a standard 00001-of-NNNNN first shard."""
    first = Path(first).expanduser()
    if (
        ".." in first.parts
        or str(first).startswith(("//", "\\\\"))
        or first.suffix.lower() != ".gguf"
        or ":" in str(first)[len(first.drive) :]
        or (first.drive and not first.is_absolute())
    ):
        raise ValueError("Expected a local GGUF file without parent traversal")
    first = first.absolute()
    for directory in reversed(first.parents):
        _ordinary(directory)
    paths = [first]
    match = _SHARD.fullmatch(first.name)
    if match:
        prefix, number, tail, count = match.groups()
        if number != "00001" or len(count) != 5 or not 1 <= int(count) <= _MAX_PARTS:
            raise ValueError(f"Use the first shard of at most {_MAX_PARTS} files")
        paths = [first.with_name(f"{prefix}-{index:05d}{tail}") for index in range(1, int(count) + 1)]
    for path in paths:
        if not stat.S_ISREG(_ordinary(path).st_mode):
            raise ValueError(f"Expected a regular GGUF file: {path.name}")
    return paths


class _Header:
    def __init__(self, stream: BinaryIO, size: int):
        self.stream = stream
        self.limit = min(size, _MAX_HEADER)

    def read(self, n: int) -> bytes:
        if self.stream.tell() + n > self.limit:
            raise ValueError("Truncated or oversized GGUF header")
        data = self.stream.read(n)
        if len(data) != n:
            raise ValueError("Truncated field")
        return data

    def scalar(self, fmt: str):
        layout = struct.Struct("<" + fmt)
        return layout.unpack(self.read(layout.size))[0]

    def string(self) -> str:
        n = self.scalar("Q")
        if not 0 < n <= _MAX_NAME:
            raise ValueError("Invalid GGUF name length")
        text = self.read(n).decode("utf-8")
        if "\0" in text:
            raise ValueError("NUL in GGUF name")
        return text

    def skip(self, n: int):
        end = self.stream.tell() + n
        if end > self.limit:
            raise ValueError("Truncated or oversized GGUF field")
        self.stream.seek(end)

    def skip_array(self):
        kind, count = self.scalar("I"), self.scalar("Q")
        if kind in _SCALARS:
            self.skip(struct.calcsize("<" + _SCALARS[kind]) * count)
        elif kind == _STRING and count <= 4_000_000:
            for _ in range(count):
                self.skip(self.scalar("Q"))
        else:
            raise ValueError("Unsupported GGUF array type or length")

    def metadata(self, count: int) -> dict:
        info = {}
        seen = set()
        for _ in range(count):
            key = self.string()
            if key in seen:
                raise ValueError(f"Duplicate metadata key: {key}")
            seen.add(key)
            kind = self.scalar("I")
            keep = key in _FIELDS or key.endswith((_CONTEXT, _LAYERS))
            if kind in _SCALARS:
                value = self.scalar(_SCALARS[kind])
                if keep:
                    if type(value) is not int or value < (0 if key == _PART else 1):
                        raise ValueError(f"Invalid numeric metadata: {key}")
                    info[key] = value
            elif kind == _STRING and key == _ARCH:
                info[key] = self.string()
            elif kind == _STRING and not keep:
                self.skip(self.scalar("Q"))
            elif kind == _ARRAY and not keep:
                self.skip_array()
            else:
                raise ValueError(f"Invalid metadata type {kind} for {key}")
        return info

    def span(self, align: int) -> tuple[int, int]:
        dims = self.scalar("I")
        if not 1 <= dims <= 4:
            raise ValueError("Invalid tensor dimension count")
        shape = [self.scalar("Q") for _ in range(dims)]
        kind, offset = self.scalar("I"), self.scalar("Q")
        if kind not in _BLOCKS:
            raise ValueError(f"Unknown ggml type: {kind}")
        elements, size = _BLOCKS[kind]
        if not all(shape) or shape[0] % elements or offset % align:
            raise ValueError("Invalid tensor shape or offset")
        return offset, offset + math.prod(shape) // elements * size

    def parse(self, size: int, names: set[str]) -> dict:
        if self.read(len(b"GGUF")) != b"GGUF" or self.scalar("I") not in (2, 3):
            raise ValueError("Expected a little-endian GGUF v2 or v3 header")
        tensors, metadata = self.scalar("Q"), self.scalar("Q")
        if max(tensors + len(names), metadata) > _MAX_TABLE:
            raise ValueError("GGUF table exceeds the inspection limit")
        info = self.metadata(metadata)
        align = info.get(_ALIGNMENT, _DEFAULT_ALIGNMENT)
        if align > _MAX_ALIGNMENT or align & (align - 1):
            raise ValueError("Invalid GGUF alignment")
        spans = []
        for _ in range(tensors):
            name = self.string()
            if name in names:
                raise ValueError(f"Duplicate tensor: {name}")
            names.add(name)
            spans.append(self.span(align))
        start = (self.stream.tell() + align - 1) // align * align
        previous = 0
        for offset, end in sorted(spans):
            if offset < previous or start + end > size:
                raise ValueError("Overlapping or truncated tensor data")
            previous = end
        return info


def _inspect(path: Path, names: set[str]) -> dict:
    before = _ordinary(path)
    with path.open("rb") as stream:
        current = os.fstat(stream.fileno())
        if not os.path.samestat(before, current) or not stat.S_ISREG(current.st_mode):
            raise ValueError("GGUF file changed during inspection")
        try:
            return _Header(stream, current.st_size).parse(current.st_size, names)
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc


def inspect_files(paths: list[Path]) -> dict:
    """Check shard order, metadata and unique weights. Only the first shard may be metadata-only."""
    if not paths or len(paths) > _MAX_PARTS or any(".." in Path(p).parts for p in paths):
        raise ValueError("Invalid GGUF shard list")
    expected = parts(paths[0])
    if expected != [Path(path).expanduser().absolute() for path in paths]:
        raise ValueError("Expected every GGUF shard in order in one directory")
    names = set()
    metadata = []
    for i, path in enumerate(expected):
        before = len(names)
        info = _inspect(path, names)
        if i and before == len(names):
            raise ValueError("Empty weight shard")
        if len(paths) > 1 or _SPLIT_FIELDS.intersection(info):
            if info.get(_PART) != i or info.get(_COUNT) != len(paths):
                raise ValueError(f"GGUF shard index or count mismatch: {path.name}")
        metadata.append(info)
    return _summary(metadata, len(names))


def _summary(metadata: list[dict], tensor_count: int) -> dict:
    if not tensor_count:
        raise ValueError("No tensors in model")
    first = metadata[0]
    arch = first.get(_ARCH)
    if not isinstance(arch, str) or not arch.strip():
        raise ValueError("Missing architecture in first GGUF shard")
    if len(metadata) > 1 and _TOTAL not in first:
        raise ValueError("Missing split tensor count")
    fields = (_ARCH, arch + _LAYERS, arch + _CONTEXT)
    for info in metadata:
        if info.get(_TOTAL, tensor_count) != tensor_count or any(
            info.get(k, first.get(k)) != first.get(k) for k in fields
        ):
            raise ValueError("Inconsistent GGUF shard metadata")
    return {
        "architecture": arch,
        "tensors": tensor_count,
        "layers": first.get(arch + _LAYERS),
        "context_train": first.get(arch + _CONTEXT),
    }
