# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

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

from hyperloom.windows import cli, engine, host, plan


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
