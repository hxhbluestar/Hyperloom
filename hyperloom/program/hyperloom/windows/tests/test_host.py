# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Use a Python HTTP fixture only. No llama.cpp or GPU is required."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from hyperloom.windows import host


FAKE_SERVER = """
import http.server, os, sys
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == '/health'
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

assert sys.argv[1:4] == ['--host', '127.0.0.1', '--port']
assert not any(k.startswith('LLAMA_ARG_') for k in os.environ)
print(os.getpid(), flush=True)
http.server.HTTPServer(('127.0.0.1', int(sys.argv[4])), Handler).serve_forever()
"""


@unittest.skipUnless(os.name == "nt", "requires Windows Job Objects")
class HostTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.log = Path(self.folder.name) / "test log.txt"
        # The Windows venv redirector spawns a different PID from the one holding the port.
        self.exe = Path(sys._base_executable)

    def test_probe_serializable(self):
        result = json.loads(json.dumps(host.probe()))
        self.assertIn(result["model_family"], ("395", "495", "unknown"))
        self.assertIsInstance(result["gpus"], list)
        self.assertIsInstance(result["cpu"], str)
        self.assertIn("available_bytes", result)

    def test_reject_wrong_executable(self):
        for filename in ("llama-server.cmd", "llama-server.exe"):
            path = self.log.parent / filename
            path.write_text("not a binary", encoding="ascii")
            with self.assertRaises(RuntimeError):
                host.find_server(str(path))
        with self.assertRaises(RuntimeError):
            host.find_server(str(self.exe))

    def test_port_owner(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            port = sock.getsockname()[1]
            self.assertTrue(host._listens(os.getpid(), port))
            with self.assertRaises(RuntimeError):
                host._listens(0, port)
            self.assertTrue(host._listens(os.getpid(), port))

    def test_only_health_ok(self):
        with patch.object(host.http.client, "HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            for status, payload, expected in (
                (503, b'{"status":"ok"}', False),
                (200, b'{"status":"loading"}', False),
                (200, b"<html>", False),
                (200, b'{"status":"ok"}', True),
            ):
                response.status = status
                response.read.return_value = payload
                self.assertIs(host._ready(1234, 0.1), expected)

    def fixture(self, code=FAKE_SERVER, seconds=8):
        return host.launch(self.exe, ["-I", "-c", code], self.log, time.monotonic() + seconds)

    def test_start_and_cleanup_after_exception(self):
        with (
            patch.object(host, "_server", return_value=self.exe),
            # Restoring os.environ in place drops empty Git config values on Windows.
            patch.object(os, "environ", {**os.environ, "LLAMA_ARG_HOST": "0.0.0.0", "LLAMA_ARG_PORT": "1234"}),
        ):
            with self.assertRaisesRegex(ValueError, "cancel"):
                with self.fixture() as url:
                    self.assertTrue(url.startswith("http://127.0.0.1:"))
                    port = int(url.rsplit(":", 1)[1])
                    pid = int(self.log.read_bytes().splitlines()[0])
                    self.assertTrue(host._listens(pid, port))
                    raise ValueError("cancel")
            self.assertFalse(host._listens(pid, port))

    def test_stop_owned_job_on_memory_pressure(self):
        good = {"total_bytes": 16 << 30, "available_bytes": 8 << 30, "commit_available_bytes": 4 << 30}
        for low in ("available_bytes", "commit_available_bytes"):
            self.log = self.log.with_name(low + ".log")
            with (
                self.subTest(low=low),
                patch.object(host, "_server", return_value=self.exe),
                patch.object(host, "memory_status", side_effect=[good, {**good, low: 0}]),
                self.assertRaisesRegex(RuntimeError, "Low Windows memory"),
                self.fixture("import time; time.sleep(15)", 3),
            ):
                self.fail("memory pressure must stop loading")

    def test_timeout_and_early_exit(self):
        with patch.object(host, "_server", return_value=self.exe):
            with self.assertRaises(TimeoutError), self.fixture(seconds=-1):
                self.fail("expired deadline")
            self.assertFalse(self.log.exists())
            with self.assertRaises(TimeoutError), self.fixture("import time; time.sleep(15)", 0.35):
                self.fail("unresponsive server")
            self.log = self.log.with_name("exit.log")
            with self.assertRaisesRegex(RuntimeError, "exited"), self.fixture("raise SystemExit(7)"):
                self.fail("dead server")

    def test_refuse_address_override(self):
        with patch.object(host, "_server", return_value=self.exe):
            for arg in ("--host=0.0.0.0", "--port", "--"):
                with self.assertRaises(RuntimeError), host.launch(self.exe, [arg], self.log, time.monotonic() + 5):
                    self.fail("address override")
            self.assertFalse(self.log.exists())

    def test_abrupt_parent_exit(self):
        # Even a failed assertion cannot leave a permanent fixture behind.
        code = "import os, threading; threading.Timer(15, os._exit, (9,)).start()\n" + FAKE_SERVER
        parent = f"""
from pathlib import Path
import os, sys, time
sys.path.insert(0, {str(Path(host.__file__).resolve().parents[2])!r})
from hyperloom.windows import host
host._server = lambda path: path
with host.launch(Path(sys.executable), ['-I', '-c', {code!r}], Path(sys.argv[1]), time.monotonic()+8) as url:
    print(url, flush=True)
    os._exit(17)
"""
        result = subprocess.run(
            [str(self.exe), "-IB", "-c", parent, str(self.log)],
            timeout=12,
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.assertEqual(result.returncode, 17, result.stderr)
        pid = int(self.log.read_bytes().splitlines()[0])
        port = int(result.stdout.strip().rsplit(b":", 1)[1])
        until = time.monotonic() + 3
        while host._listens(pid, port) and time.monotonic() < until:
            time.sleep(0.05)
        self.assertFalse(host._listens(pid, port))


if __name__ == "__main__":
    unittest.main()
