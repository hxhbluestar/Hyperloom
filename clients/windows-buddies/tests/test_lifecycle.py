"""Windows backend selection, process lifetime and stale state fixtures."""

import datetime as dt
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from hlwin import cli, engine, host, mcp, plan


class Devices(unittest.TestCase):
    def test_dual_backend_persistence(self):
        info = {"model_family": "495"}
        devices = "gfx1151\nROCm0: Radeon 8065S\nVulkan0: Radeon 8065S"
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(plan, "CONFIG", Path(folder) / "config"),
            patch.object(host, "probe", return_value=info),
            patch.object(host, "find_server", return_value=Path(folder) / "llama-server.exe"),
            patch.object(host, "devices", return_value=devices),
        ):
            self.assertFalse(plan.setup()["ready"])
            saved = cli.execute("setup", {"save": True, "backend": "hip"})
            self.assertTrue(saved["device"]["gfx1151_reported"])
            self.assertEqual(mcp.call("hyperloom_probe", {})["device"]["id"], "ROCm0")
            self.assertEqual(mcp.call("hyperloom_probe", {"backend": "vulkan"})["device"]["id"], "Vulkan0")
            self.assertEqual(plan.configured(None, "auto"), (saved["server"], "hip"))
            plan.CONFIG.write_text("legacy.exe", encoding="utf-8")
            self.assertEqual(plan.configured(None, "auto"), ("legacy.exe", "auto"))

    def test_wrong_arch_is_blocked(self):
        with self.assertRaisesRegex(ValueError, "gfx"):
            plan.identity({"model_family": "495"}, "gfx1151\nROCm0: AMD 8065S gfx1201", "hip")


@unittest.skipUnless(os.name == "nt", "Windows worker identity and Job Objects")
class Lifetime(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_pid_reuse_and_cancel(self):
        with patch.object(engine, "DATA", self.root), patch.object(plan, "DATA", self.root):
            folder = engine.reserve()
            owner = host.owner_identity()
            live = {"session_id": folder.name, "phase": "base-1", **owner}
            path = folder / "status.json"
            engine.write(path, live)
            self.assertEqual(cli.existing(folder.name), live)
            engine.write(path, {**live, "created_at_100ns": 0})
            self.assertEqual(cli.existing(folder.name, True)["status"], "interrupted")
            self.assertEqual(cli.sessions()[0]["status"], "interrupted")
            engine.write(path, {**live, "pid": 0})
            self.assertEqual(cli.existing(folder.name)["status"], "interrupted")
            past = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=2)
            engine.write(path, {"phase": "QUEUED", "updated": past.isoformat()})
            self.assertEqual(cli.existing(folder.name, True)["status"], "interrupted")
            self.assertFalse((folder / "cancel.request").exists())

    def test_watchdog_reaps_while_starting(self):
        log = self.root / "log"
        cancel = self.root / "cancel"
        timer = threading.Timer(0.25, cancel.touch)
        timer.start()
        self.addCleanup(timer.join)
        with patch.object(host, "_server", return_value=Path(sys.executable)):
            with (
                self.assertRaises(InterruptedError),
                host.launch(
                    Path(sys.executable),
                    ["-c", "import time; time.sleep(30)"],
                    log,
                    time.monotonic() + 5,
                    cancel_path=cancel,
                ),
            ):
                self.fail("never ready")

    def test_watchdog_reaps_while_serving(self):
        log = self.root / "log"
        cancel = self.root / "cancel"
        with (
            patch.object(host, "_server", return_value=Path(sys.executable)),
            patch.object(host, "_listens", return_value=True),
            patch.object(host, "_ready", return_value=True),
        ):
            for stop in (False, True):
                with self.subTest(cancel=stop), self.assertRaises(InterruptedError if stop else TimeoutError):
                    with host.launch(
                        Path(sys.executable),
                        ["-c", "import time; time.sleep(30)"],
                        log.with_suffix(f".{stop}"),
                        time.monotonic() + (5 if stop else 0.35),
                        cancel_path=cancel,
                    ):
                        if stop:
                            cancel.touch()
                        time.sleep(0.55)
                        raise ConnectionResetError("simulated closed peer")
