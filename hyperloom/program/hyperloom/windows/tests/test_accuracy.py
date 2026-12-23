# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Regression tests using synthetic llama.cpp startup logs and a slow loopback fixture."""

import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext, suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from hyperloom.windows import engine, evidence, measure, plan

LOG = """Found devices: ROCm0 and ROCm1
llama_model_load_from_file_impl: using device ROCm0 (AMD Radeon 8065S)
load_tensors: offloaded 25/25 layers to GPU
load_tensors: CPU_Mapped model buffer size = 400.00 MiB
load_tensors: ROCm0 model buffer size = 4096.00 MiB
llama_context: n_seq_max = 1
llama_context: n_ctx = 1024
llama_context: n_ctx_seq = 1024
llama_context: n_batch = 1024
llama_context: n_ubatch = 512
llama_context: flash_attn = auto
llama_kv_cache: ROCm0 KV buffer size = 24.00 MiB
llama_kv_cache: size = 24.00 MiB (512 cells), K (f16): 12.00 MiB, V (f16): 12.00 MiB
sched_reserve: Flash Attention was auto, set to enabled
"""
SETTINGS = {"device": {"id": "ROCm0", "gpu": "8065S"}, "context_total": 1024, "conc": 1, "kv_type": "f16"}
BASE = plan.preset("2048:512:auto")


class EvidenceTests(unittest.TestCase):
    def test_timestamped_hip_and_incomplete_vulkan(self):
        hip = LOG.replace("CPU_Mapped", "CPU").replace("25/25", "49/49")
        hip += "load_tensors: ROCm_Host model buffer size = 12.00 MiB\n"
        hip = "\n".join("0.02.384.653 I " + line for line in hip.splitlines())
        result = evidence.loaded(hip, SETTINGS, BASE)
        self.assertEqual(result["model_buffers"], ["cpu", "rocm0", "rocm_host"])
        self.assertEqual(result["layers"], ["49", "49"])
        vulkan = {**SETTINGS, "device": {"id": "Vulkan0", "gpu": "8065S"}}
        aborted = hip.split("llama_context:")[0].replace("ROCm0", "Vulkan0")
        with self.assertRaisesRegex(RuntimeError, "KV"):
            evidence.loaded(aborted, vulkan, BASE)
        with self.assertRaisesRegex(RuntimeError, "offload"):
            evidence.loaded(hip.replace("49/49", "8/49").replace("ROCm0", "Vulkan0"), vulkan, BASE)

    def test_resolve_auto_and_clamp(self):
        auto = evidence.loaded(LOG, SETTINGS, BASE)
        self.assertEqual(auto["flash_attn"], "on")
        self.assertEqual(auto["n_batch"], 1024)
        explicit = LOG.split("sched_reserve:")[0].replace("= auto", "= enabled")
        self.assertEqual(evidence.loaded(explicit, SETTINGS, plan.preset("1024:512:on")), auto)
        vulkan = {**SETTINGS, "device": {"id": "Vulkan0", "gpu": "8065S"}}
        self.assertEqual(evidence.loaded(LOG.replace("ROCm0", "Vulkan0"), vulkan, BASE)["device"], "Vulkan0")

    def test_inventory_is_not_load_evidence(self):
        for old, new in (
            ("using device ROCm0", "using device ROCm1"),
            ("AMD Radeon 8065S", "AMD Radeon 8060S"),
            ("25/25", "24/25"),
            ("25/25", "0/0"),
            ("ROCm0 model", "ROCm1 model"),
            ("ROCm0 KV", "CPU KV"),
            ("ROCm0 KV", "ROCm1 KV"),
            ("K (f16)", "K (q8_0)"),
            ("V (f16)", "V (q4_0)"),
            ("n_seq_max = 1", "n_seq_max = 2"),
            ("n_ctx = 1024", "n_ctx = 512"),
            ("n_ctx_seq = 1024", "n_ctx_seq = 256"),
            ("n_batch = 1024", "n_batch = 512"),
            ("n_ubatch = 512", "n_ubatch = 128"),
            ("set to enabled", "unknown"),
        ):
            with self.subTest(old=old, new=new), self.assertRaises(RuntimeError):
                evidence.loaded(LOG.replace(old, new), SETTINGS, BASE)
        with self.assertRaises(RuntimeError):
            evidence.loaded(LOG + "llama_kv_cache: ROCm1 KV buffer size = 1.00 MiB\n", SETTINGS, BASE)
        with self.assertRaises(RuntimeError):
            evidence.loaded(LOG, SETTINGS, plan.preset("2048:512:off"))


def _round(speed):
    return {
        "metrics": {"output_throughput": speed, "completed": 1},
        "attempted": 1,
        "requests": [{"digest": "consistent"}],
    }


class SessionTests(unittest.TestCase):
    def simulate(self, recipe, logs, rounds):
        def launch(_exe, _args, trace, _deadline, *, cancel_path):
            self.assertEqual(cancel_path, trace.parent.parent / "cancel.request")
            trace.write_text(next(logs), encoding="utf-8")
            return nullcontext("unused")

        settings = {
            **SETTINGS,
            "model": sys.executable,
            "server": sys.executable,
            "server_stat": plan.fingerprint(sys.executable),
            "model_stat": plan.fingerprint(sys.executable),
            "isl": 768,
            "osl": 128,
            "scope": "test",
            "objective": "output_throughput",
            "presets": [BASE, plan.preset(recipe)],
            "max_hours": 0.25,
        }
        owner = {"pid": os.getpid(), "created_at_100ns": 123}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(engine, "DATA", Path(tmp)),
            patch.object(engine.host, "owner_identity", return_value=owner),
            patch.object(engine.host, "launch", side_effect=launch),
            patch.object(engine, "exclusive", return_value=nullcontext()),
            patch.object(measure, "prompts", return_value=[[1]]),
            patch.object(measure, "request"),
            patch.object(measure, "batch", side_effect=rounds),
        ):
            folder = engine.reserve()
            report = engine.run(settings, folder)
            self.assertEqual(engine.read(folder / "status.json")["created_at_100ns"], 123)
            return report

    def test_same_effective_config_skips_measurement(self):
        explicit = LOG.split("sched_reserve:")[0].replace("= auto", "= enabled")
        report = self.simulate("1024:512:on", iter([LOG] * 3 + [explicit]), [_round(100) for _ in range(3)])
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["decisions"][0]["duplicate_of"], "base-1")
        self.assertEqual(len(report["rounds"]), 3)
        self.assertIsNone(report["chosen"])

    def test_repeat_configuration_drift(self):
        changed = LOG.replace("set to enabled", "set to disabled")
        report = self.simulate("1024:256:auto", iter([LOG, changed]), [_round(100)])
        self.assertEqual(report["status"], "failed")
        self.assertIn("changed on repeat", report["error"])
        self.assertIsNone(report["chosen"])

    def test_no_gain_when_confirmed_output_differs(self):
        candidate = LOG.replace("n_ubatch = 512", "n_ubatch = 256")
        rounds = [_round(n) for n in (100, 100, 100, 126, 128)]
        rounds[-1]["requests"][0]["digest"] = "mismatch"
        report = self.simulate("1024:256:auto", iter([LOG] * 3 + [candidate] * 2), rounds)
        self.assertEqual(report["status"], "completed")
        self.assertFalse(report["decisions"][0]["identical_outputs"])
        self.assertIsNone(report["chosen"])

    def test_no_selection_on_failed_final(self):
        candidate = LOG.replace("n_ubatch = 512", "n_ubatch = 256")
        for speed, digest in ((100, "consistent"), (145, "wrong")):
            with self.subTest(speed=speed):
                rounds = [_round(n) for n in (100, 100, 100, 140, 140, speed)]
                rounds[-1]["requests"][0]["digest"] = digest
                report = self.simulate("1024:256:auto", iter([LOG] * 3 + [candidate] * 3), rounds)
                self.assertEqual(report["status"], "completed")
                self.assertIsNone(report["chosen"])

    def test_abort_status(self):
        for exception, status in ((TimeoutError, "timeout"), (InterruptedError, "cancelled")):
            with self.subTest(status=status):
                report = self.simulate("1024:256:auto", iter([LOG]), [exception("abort")])
                self.assertEqual(report["status"], status)
                self.assertIsNone(report["chosen"])


class _DripHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        return

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        if self.path == "/normal":
            self.wfile.write(b'data: {"content":"ok","tokens":[1,2]}\n\ndata: {"stop":true,"tokens":null}\n\n')
            return
        # Keep the socket active without completing a JSON body or SSE line.
        with suppress(OSError):
            for _ in range(120):
                self.wfile.write(b" ")
                time.sleep(0.02)


class DeadlineTests(unittest.TestCase):
    def test_normal_stream_finishes_without_waiting_for_timer(self):
        with HTTPServer(("127.0.0.1", 0), _DripHandler) as server:
            server.timeout = 1
            worker = threading.Thread(target=server.handle_request, daemon=True)
            worker.start()
            response = measure.post(f"http://127.0.0.1:{server.server_port}", "/normal", {}, time.monotonic() + 3)
            worker.join(1)
            self.assertEqual(response.output, "ok")
            self.assertEqual(response.ids, [1, 2])
            self.assertFalse(worker.is_alive())

    def test_drip_feed_cannot_exceed_budget(self):
        for path in ("/tokenize", "/completion"):
            with self.subTest(path=path), HTTPServer(("127.0.0.1", 0), _DripHandler) as server:
                server.timeout = 1
                worker = threading.Thread(target=server.handle_request, daemon=True)
                worker.start()
                start = time.monotonic()
                try:
                    with self.assertRaises(TimeoutError):
                        measure.post(f"http://127.0.0.1:{server.server_port}", path, {}, start + 0.15)
                    self.assertLess(time.monotonic() - start, 1.5)
                finally:
                    worker.join(3)
                self.assertFalse(worker.is_alive())

    def test_batch_preserves_abort_type(self):
        for error in (TimeoutError, InterruptedError):
            with (
                self.subTest(error=error),
                patch.object(measure, "request", side_effect=error("abort")),
                self.assertRaises(error),
            ):
                measure.batch("ignored", [[1]], 2, time.monotonic() + 2)
