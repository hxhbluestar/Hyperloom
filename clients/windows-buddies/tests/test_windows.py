"""Offline API, device, native metrics, correctness, failure and MCP tests."""

from contextlib import nullcontext
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from hlwin import plan, engine, mcp, measure
from hyperloom.rulegate import inferencex as ix
import connect
import verify_buddies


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


class Mcp(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows PowerShell 5.1")
    def test_windows_powershell_skill_install(self):
        with tempfile.TemporaryDirectory(prefix="skill \u00e9 test ") as temp:
            home = Path(temp)
            script = connect.ROOT / "integrations" / "Install-HyperloomSkill.ps1"
            base = ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script), "-UserRoot", str(home)]
            subprocess.run(base, check=True, timeout=30, stdout=subprocess.DEVNULL)
            connect.update(home, connect.CLIENTS)
            for client in connect.CLIENTS:
                self.assertEqual(verify_buddies.installed(home, client)[0], sys.executable)
            subprocess.run([*base, "-Uninstall"], check=True, timeout=30, stdout=subprocess.DEVNULL)
            self.assertFalse(list(home.rglob("SKILL.md")))

    def test_codebuddy_normalizes_transport(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            directory = home / ".codebuddy"
            skill = directory / "skills" / connect.KEY / "SKILL.md"
            skill.parent.mkdir(parents=True)
            template = (connect.ROOT / "integrations" / connect.KEY / "SKILL.md").read_text(encoding="utf-8")
            launcher = str(connect.ROOT / "hyperloom.ps1").replace("'", "''")
            skill.write_text(template.replace("__HYPERLOOM_PS1__", launcher), encoding="utf-8")
            path = directory / "mcp.json"
            canonical = dict(connect.spec(), type="stdio")
            text = json.dumps({"mcpServers": {connect.KEY: canonical}})
            path.write_text(text, encoding="utf-8")
            connect.update(home, ["codebuddy"])
            self.assertEqual(path.read_text(encoding="utf-8"), text)
            self.assertEqual(verify_buddies.installed(home, "codebuddy"), [sys.executable, *canonical["args"]])
            connect.update(home, ["codebuddy"], remove=True)
            self.assertEqual(engine.read(path), {"mcpServers": {}})
            for change in (dict(type="http"), dict(command="other.exe"), dict(args=[]), dict(env={"X": "1"})):
                path.write_text(json.dumps({"mcpServers": {connect.KEY: canonical | change}}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    connect.update(home, ["codebuddy"], remove=True)
                with patch("subprocess.run") as run, self.assertRaises(ValueError):
                    verify_buddies.check(home, "codebuddy")
                run.assert_not_called()

    def test_check_never_sends_write_calls(self):
        def fake(command, **kwargs):
            frames = [json.loads(line) for line in kwargs["input"].splitlines()]
            response = []
            calls = []
            for frame in frames:
                if "id" not in frame:
                    continue
                method = frame["method"]
                if method == "tools/call":
                    name = frame["params"]["name"]
                    calls.append(name)
                    data = {
                        "hyperloom_probe": dict(ready=True, device=dict(gpu="8065S", backend="hip")),
                        "hyperloom_plan": dict(plan_id="abc"),
                        "hyperloom_list": dict(sessions=[]),
                        "hyperloom_inspect": dict(session_id="my-id", status="completed"),
                    }[name]
                    result = dict(content=[dict(text=json.dumps(data))], isError=False)
                else:
                    result = mcp.dispatch(method, frame["params"])
                response.append(json.dumps(dict(jsonrpc="2.0", id=frame["id"], result=result)))
            self.assertEqual(calls, ["hyperloom_probe", "hyperloom_list", "hyperloom_plan", "hyperloom_inspect"])
            return type("Result", (), {"stdout": "\n".join(response)})()

        with (
            patch.object(verify_buddies, "installed", return_value=["unused"]),
            patch("subprocess.run", side_effect=fake),
        ):
            res = verify_buddies.check(Path.cwd(), "workbuddy", "model.gguf", "my-id")
        self.assertEqual((res["device"], res["session"], res["status"]), ("8065S", "my-id", "completed"))

    def test_no_arbitrary_process_or_session(self):
        for name, values in [
            ("hyperloom_plan", {"model": "foo.gguf", "server": "untrusted.exe"}),
            ("hyperloom_start", {"model": "foo.gguf"}),
            ("hyperloom_cancel", {"session_id": "../not-a-session"}),
        ]:
            self.assertTrue(mcp.dispatch("tools/call", dict(name=name, arguments=values))["isError"])
        with (
            patch.object(plan, "build", return_value={}),
            patch.object(mcp, "key", return_value="id"),
            patch.object(engine, "reserve") as reserve,
        ):
            for args in (dict(plan_id="id", execute=False), dict(plan_id="different", execute=True)):
                with self.assertRaises(ValueError):
                    mcp.call("hyperloom_start", dict(model=str(Path.cwd() / "a.gguf"), **args))
            reserve.assert_not_called()

    def test_merge_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            path = home / ".workbuddy" / "mcp.json"
            path.parent.mkdir()
            original = {"other": 42, "mcpServers": {"another": {"command": "exists"}}}
            path.write_text(json.dumps(original))
            connect.update(home, connect.CLIENTS)
            connect.update(home, connect.CLIENTS)
            self.assertIn(connect.KEY, engine.read(path)["mcpServers"])
            connect.update(home, connect.CLIENTS, remove=True)
            self.assertEqual(engine.read(path), original)
            path.write_text('{"mcpServers":{"hyperloom-windows":{}}}')
            with self.assertRaises(ValueError):
                connect.update(home, connect.CLIENTS)
            self.assertEqual(engine.read(path)["mcpServers"][connect.KEY], {})
