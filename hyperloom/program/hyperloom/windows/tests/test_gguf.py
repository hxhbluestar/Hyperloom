# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Small, synthetic GGUFs exercising the public model inspection API."""

import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from hyperloom.windows import gguf


def _text(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _architecture(name="llama"):
    return _text("general.architecture") + struct.pack("<I", 8) + _text(name)


def _number(name, value):
    return _text(name) + struct.pack("<II", 4, value)


def _split(index, count=2, total=1):
    return (
        _text("split.no") + struct.pack("<IH", 2, index),
        _text("split.count") + struct.pack("<IH", 2, count),
        _text("split.tensors.count") + struct.pack("<Ii", 5, total),
    )


def _tensor(name="weight", shape=(32,), kind=0, offset=0):
    layout = "<I" + "Q" * len(shape) + "IQ"
    return _text(name) + struct.pack(layout, len(shape), *shape, kind, offset)


def _model(fields, tensors, size=128, version=3):
    data = struct.pack("<4sIQQ", b"GGUF", version, len(tensors), len(fields))
    data += b"".join(fields) + b"".join(tensors)
    return data + bytes((-len(data)) % 32 + size)


class TestGGUF(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.single = self.root / "sample.gguf"
        self.first = self.root / "sample-00001-of-00002.gguf"
        self.second = self.root / "sample-00002-of-00002.gguf"

    def test_single_gguf_and_skipped_arrays(self):
        fields = [
            _architecture(),
            _number("llama.block_count", 2),
            _number("llama.context_length", 2048),
            _text("tokens") + struct.pack("<IIQ", 9, 8, 2) + _text("") + _text("test"),
            _text("scores") + struct.pack("<IIQff", 9, 6, 2, 0, 1),
            _text("description") + struct.pack("<I", 8) + _text(""),
        ]
        self.single.write_bytes(_model(fields, [_tensor()], version=2))
        result = gguf.inspect_files(gguf.parts(self.single))
        self.assertEqual(
            json.loads(json.dumps(result)), {"architecture": "llama", "layers": 2, "context_train": 2048, "tensors": 1}
        )

    def test_metadata_only_first_and_mxfp4_second(self):
        self.first.write_bytes(_model([_architecture(), *_split(0)], [], size=0))
        self.second.write_bytes(_model(_split(1), [_tensor(kind=39)], size=17))
        paths = gguf.parts(self.first)
        self.assertEqual(paths, [self.first, self.second])
        self.assertEqual(gguf.inspect_files(paths)["tensors"], 1)
        self.second.write_bytes(self.second.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            gguf.inspect_files(paths)

    def test_shard_names_counts_and_missing_sibling(self):
        self.first.touch()
        with self.assertRaises(ValueError):
            gguf.parts(self.first)
        for name in (self.second.name, "a-1-of-2.gguf", "a-00001-of-01025.gguf", "a-00001-of-00000.gguf", "a.bin"):
            path = self.root / name
            path.touch()
            with self.subTest(name=name), self.assertRaises(ValueError):
                gguf.parts(path)
        with self.assertRaises(ValueError):
            gguf.parts(self.root / ".." / self.root.name / self.first.name)

    def test_only_expected_local_siblings(self):
        self.first.write_bytes(_model([_architecture(), *_split(0)], [], size=0))
        self.second.write_bytes(_model(_split(1), [_tensor()]))
        other = self.root / "other"
        other.mkdir()
        copy = other / self.second.name
        copy.write_bytes(self.second.read_bytes())
        for paths in (
            [],
            [self.first],
            [self.second, self.first],
            [self.first, copy],
            [self.first, other / ".." / self.second.name],
        ):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                gguf.inspect_files(paths)

    def test_linked_part_or_ancestor(self):
        self.first.touch()
        self.single.touch()
        alias = self.root / "link"
        try:
            self.second.symlink_to(self.single)
            alias.symlink_to(self.root, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Cannot create symlinks on this host: {exc}")
        for path in (self.first, alias / self.single.name):
            with self.subTest(path=path), self.assertRaises(ValueError):
                gguf.parts(path)

    def test_split_metadata_must_agree(self):
        self.first.write_bytes(_model([_architecture(), *_split(0)], [], size=0))
        for fields in ([], _split(0), _split(1, count=3), _split(1, total=2), [_architecture("other"), *_split(1)]):
            self.second.write_bytes(_model(fields, [_tensor()]))
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                gguf.inspect_files([self.first, self.second])

    def test_weight_shards_are_nonempty_and_disjoint(self):
        self.first.write_bytes(_model([_architecture(), *_split(0, total=2)], [_tensor()]))
        self.second.write_bytes(_model(_split(1, total=2), [_tensor()]))
        with self.assertRaisesRegex(ValueError, "Duplicate tensor"):
            gguf.inspect_files([self.first, self.second])
        self.second.write_bytes(_model(_split(1, total=2), [_tensor("second")]))
        self.assertEqual(gguf.inspect_files([self.first, self.second])["tensors"], 2)
        self.second.write_bytes(_model(_split(1, total=2), []))
        with self.assertRaisesRegex(ValueError, "Empty weight shard"):
            gguf.inspect_files([self.first, self.second])

    def test_invalid_headers(self):
        for data in (
            b"GGUF",
            b"\0" * 32,
            _model([_architecture()], [_tensor()], version=1),
            struct.pack("<4sIQQ", b"GGUF", 3, 500001, 0),
            struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, 2**63),
            _model([], [_tensor()]),
            _model([_architecture()], []),
            _model([_architecture(), _architecture()], [_tensor()]),
            _model([_architecture(), _number("general.alignment", 3)], [_tensor()]),
        ):
            self.single.write_bytes(data)
            with self.subTest(data=data[:32]), self.assertRaises(ValueError):
                gguf.inspect_files([self.single])

    def test_invalid_layouts(self):
        for tensors in (
            [_tensor(shape=())],
            [_tensor(shape=(0,))],
            [_tensor(shape=(31,), kind=39)],
            [_tensor(kind=999)],
            [_tensor(offset=1)],
            [_tensor(offset=128)],
            [_tensor(), _tensor("overlap", offset=32)],
        ):
            self.single.write_bytes(_model([_architecture()], tensors, size=160))
            with self.subTest(tensors=tensors), self.assertRaises(ValueError):
                gguf.inspect_files([self.single])
