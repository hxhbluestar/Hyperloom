# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Offline API, device, native metrics, correctness, failure and MCP tests."""

from contextlib import nullcontext
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from hyperloom.windows import plan, engine, measure
from hyperloom.rulegate import inferencex as ix


class Streaming(unittest.TestCase):
    def fake(self, seq):
        class Response(io.BytesIO):
            status = 200

        with patch("http.client.HTTPConnection") as client:
            client.return_value.getresponse.return_value = Response(
                b"".join(b"data: " + json.dumps(i).encode() + b"\n\n" for i in seq)
            )
            return measure.request("http://127.0.0.1:1234", [3, 4, 5], 2, time.monotonic() + 2)

    def test_stream(self):
        stream = [dict(content="3", tokens=[11]), dict(content="4", tokens=[12])]
        info = dict(prompt_n=3, predicted_n=2, prompt_ms=1, prompt_per_second=3000, predicted_per_second=40)
        end = dict(stop=True, timings=info)
        row = self.fake(stream + [end])
        self.assertEqual((row["output"], row["prefill_tps"], row["decode_tps"]), ("34", 3000, 40))
        changed_text = self.fake([dict(content="5", tokens=[11]), stream[1], end])
        changed_ids = self.fake([dict(content="3", tokens=[15]), stream[1], end])
        self.assertNotEqual(row["digest"], changed_text["digest"])
        self.assertNotEqual(row["digest"], changed_ids["digest"])
        for bad in (
            stream,
            stream + [dict(stop=True, timings=info, truncated=True)],
            [dict(content="34"), end],
            [dict(content="34", tokens=[3]), end],
            stream + [dict(stop=True, timings=info, stop_type="eos")],
            stream + [dict(stop=True, timings=dict(info, prompt_n=1))],
            stream + [dict(stop=True, timings=dict(info, predicted_n=0))],
            stream + [dict(stop=True, timings=dict(info, prompt_per_second=float("nan")))],
            [dict(error="out of memory")],
        ):
            with self.assertRaises(RuntimeError):
                self.fake(bad)

    def test_failed_request_count(self):
        good = dict(
            digest="yes", prompt_n=128, predicted_n=2, ttft_ms=32, tpot_ms=4, e2e_ms=36, prefill_tps=664, decode_tps=250
        )
        with patch.object(measure, "request", side_effect=[good, RuntimeError("expected")]):
            result = measure.batch("ignored", [[1], [2]], 2, time.monotonic() + 5)
        stats = result["metrics"]
        self.assertEqual((result["attempted"], stats["completed"]), (2, 1))
        self.assertAlmostEqual(stats["mean_tpot_ms"], 4)
        self.assertEqual(stats["mean_prefill_tps"], 664)
        self.assertAlmostEqual(stats["output_throughput"] * result["elapsed_s"], 2)


class Rules(unittest.TestCase):
    def test_failure_and_selection(self):
        rule, parent = engine.gate([{"metrics": {"output_throughput": n}} for n in (100, 100, 100)])
        self.assertAlmostEqual(rule.bar_pct, 0.6)
        first = ix.compare(ix.InferenceXReading(104, 1), rule, parent, "A")
        self.assertIs(first.verdict, ix.Verdict.NEEDS_CONFIRM)
        for tps, match, dropped, expected in (
            (103, 1, 0, True),
            (99, 1, 0, False),
            (110, 0, 0, False),
            (110, 1, 1, False),
        ):
            judge = ix.confirm(first, ix.InferenceXReading(tps, match, dropped), rule, parent, "B")
            self.assertEqual(judge.verdict is ix.Verdict.IMPROVED, expected)

    def test_complete_and_cancel(self):
        def fake(exe, args, trace, deadline, *, cancel_path):
            self.assertEqual(cancel_path, trace.parent.parent / "cancel.request")
            trace.write_text("synthetic")
            return nullcontext("unused")

        def effective(text, settings, recipe):
            return {"layers": ["25", "25"], "n_ubatch": recipe["ubatch"]}

        def round_(speed):
            return dict(metrics=dict(output_throughput=speed, completed=1), attempted=1, requests=[dict(digest="abc")])

        with tempfile.TemporaryDirectory() as tmp, patch.object(engine, "DATA", Path(tmp)):
            model = Path(tmp) / "model.gguf"
            model.write_bytes(b"GGUF")
            setup = dict(
                platform=dict(available_bytes=9000000000, total_bytes=64 << 30, commit_available_bytes=6 << 30),
                device=dict(id="ROCm0", gpu="8065S", name="AMD Radeon 8065S Graphics", backend="hip"),
                ready=True,
                server=sys.executable,
            )
            with (
                patch.object(plan, "setup", return_value=setup),
                patch.object(plan.gguf, "inspect_files", return_value={}),
            ):
                settings = plan.build(model, trials=1)
            with (
                patch.object(engine.host, "launch", side_effect=fake),
                patch.object(engine.evidence, "loaded", side_effect=effective),
                patch.object(engine, "exclusive", return_value=nullcontext()),
                patch.object(engine.host, "owner_identity", return_value={"pid": 1, "created_at_100ns": 2}),
                patch.object(measure, "request"),
                patch.object(measure, "prompts", return_value=[[1]]),
                patch.object(measure, "batch", side_effect=[round_(v) for v in (100, 100, 100, 140, 140, 101)]),
            ):
                job = engine.reserve()
                report = engine.run(settings, job)
                self.assertEqual(report["status"], "completed", report)
                self.assertAlmostEqual(report["chosen"]["gain_pct"], 1)
                self.assertAlmostEqual(report["chosen"]["search_gain_pct"], 40)
                self.assertEqual(engine.inspect(job)["chosen"]["preset"]["batch"], 1024)
                job2 = engine.reserve()
                (job2 / "cancel.request").touch()
                self.assertEqual(engine.run(settings, job2)["status"], "cancelled")
