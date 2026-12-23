# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Validate devices and workloads without loading a model."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from hyperloom.windows import plan, host


class Devices(unittest.TestCase):
    def test_supported(self):
        for cpu, gpu in (("395", "8060S"), ("495", "8065S")):
            for dev, kind in (("ROCm0", "hip"), ("Vulkan0", "vulkan")):
                found = plan.identity({"model_family": cpu}, f"  {dev}: AMD Radeon(TM) {gpu} Graphics, gfx1151", "auto")
                self.assertEqual(found["backend"], kind)
                self.assertEqual(found["gpu"], gpu)
                self.assertTrue(found["gfx1151_reported"])

    def test_wrong_device(self):
        for names in (
            "ROCm0: AMD Radeon 8060S gfx1151",
            "Vulkan0: AMD Radeon 8065S",
            "ROCm0: AMD Radeon 8065S gfx1100\nROCm1: AMD Radeon 8060S gfx1151",
            "ROCm0: AMD Radeon 8065S\nROCm1: AMD Radeon 8065S",
        ):
            with self.assertRaises(ValueError):
                plan.identity({"model_family": "495"}, names, "hip")

    def test_bad_preset(self):
        for value in [None, "1:10:foo", "123:456:auto", "9999:123:on", "123:123:auto --port 5555"]:
            with self.assertRaises(ValueError):
                plan.preset(value)

    def test_non_gguf_and_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.gguf"
            p.write_bytes(b"bad!")
            with self.assertRaisesRegex(ValueError, "header"):
                plan.local_model(p)
            for kwargs in (
                {"max_hours": 0},
                {"max_hours": float("nan")},
                {"conc": 5},
                {"osl": 1},
                {"isl": 0},
                {"trials": 7},
            ):
                with self.assertRaises(ValueError):
                    plan.build(p, **kwargs)

    def test_dual_backend_persists_choice(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(plan, "CONFIG", Path(folder) / "config"),
            patch.object(host, "probe", return_value={"model_family": "495"}),
            patch.object(host, "find_server", return_value=Path(folder) / "llama-server.exe"),
            patch.object(host, "devices", return_value="gfx1151\nROCm0: Radeon 8065S\nVulkan0: Radeon 8065S"),
        ):
            self.assertFalse(plan.setup()["ready"])
            saved = plan.setup(backend="hip")
            self.assertTrue(saved["device"]["gfx1151_reported"])
            plan.save(saved)
            self.assertEqual(plan.setup()["device"]["id"], "ROCm0")
            self.assertEqual(plan.setup(backend="vulkan")["device"]["id"], "Vulkan0")
            self.assertEqual(plan.configured(None, "auto"), (saved["server"], "hip"))
