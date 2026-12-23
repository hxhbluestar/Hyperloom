# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Regression tests for UMA memory accounting and multi-part model identity."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hyperloom.windows import host, plan


class PreflightTests(unittest.TestCase):
    def test_8065s_device_lists_without_gfx(self):
        for backend, name in (("hip", "ROCm0"), ("vulkan", "Vulkan0")):
            row = f"Available devices:\n  {name}: AMD Radeon(TM) 8065S Graphics (179878 MiB, 170884 MiB free)"
            device = plan.identity({"model_family": "495"}, row, backend)
            self.assertEqual(device["id"], name)
            self.assertFalse(device["gfx1151_reported"])

    def test_shard_changes_invalidate_plan(self):
        with TemporaryDirectory() as temp:
            paths = [Path(temp) / f"weights-{i:05d}-of-00004.gguf" for i in range(1, 5)]
            for path in paths:
                path.write_bytes(b"GGUF")
            before = plan.fingerprint(paths[0])
            self.assertEqual(before["size"], 16)
            paths[-1].write_bytes(b"GGUFmore")
            self.assertNotEqual(plan.fingerprint(paths[0]), before)
            paths[1].unlink()
            with self.assertRaises(ValueError):
                plan.fingerprint(paths[0])

    def test_unreadable_memory_is_not_headroom(self):
        counters = {"available_bytes": 8 << 30, "total_bytes": 16 << 30, "commit_available_bytes": 1 << 30}
        for broken in ({}, {**counters, "total_bytes": 1}, {**counters, "commit_available_bytes": None}):
            with self.assertRaisesRegex(RuntimeError, "memory counters"):
                host.check_memory(broken)

    def test_host_pressure_despite_large_device_inventory(self):
        memory = {"available_bytes": 40 << 30, "total_bytes": 64 << 30, "commit_available_bytes": 50 << 30}
        for key in ("commit_available_bytes", "available_bytes"):
            with self.assertRaisesRegex(RuntimeError, "Low Windows memory"):
                host.check_memory({**memory, key: 512 << 20})
        with TemporaryDirectory() as temp:
            path = Path(temp) / "weights.gguf"
            path.write_bytes(b"GGUF")
            device = {"backend": "vulkan", "id": "Vulkan0", "name": "Radeon 8065S (179878 MiB, 170884 MiB free)"}
            probe = {"ready": True, "platform": memory, "device": device, "server": sys.executable}
            with (
                patch.object(plan, "setup", return_value=probe),
                patch.object(plan.gguf, "inspect_files", return_value={}),
                patch.object(plan, "fingerprint", return_value={"size": 111_334_654_778}),
                self.assertRaisesRegex(ValueError, "Vulkan full offload"),
            ):
                plan.build(path)
