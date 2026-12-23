# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Bounded one-GPU optimization using official Hyperloom decision rules."""

import contextlib
import datetime as dt
from http.client import HTTPException
import io
import json
import os
from pathlib import Path
import re
import secrets
import statistics
import time

from hyperloom.common.launch_info import LaunchInfo, emit_launch_info
from hyperloom.rulegate import inferencex as ix
from hyperloom.scheduling.budget import SessionBudget
from hyperloom.windows import evidence, host, measure
from hyperloom.windows.plan import DATA, flags, fingerprint


_ENCODING = "utf-8"
STATUS_FILE = "status.json"
_REPORT_DIR = "MB-reports"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding=_ENCODING)
    for attempt in range(8):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.03)


def read(path):
    return json.loads(path.read_text(encoding=_ENCODING))


def locate(sid):
    if not re.fullmatch(r"MB-\d{8}T\d{6}Z-[0-9a-f]{8}", sid):
        raise ValueError("Invalid session ID")
    folder = (DATA / sid).resolve(strict=True)
    if folder.parent != DATA.resolve():
        raise ValueError("Unexpected session directory")
    return folder


def reserve():
    sid = dt.datetime.now(dt.timezone.utc).strftime("MB-%Y%m%dT%H%M%SZ-") + secrets.token_hex(4)
    path = DATA / sid
    (path / "MB-logs").mkdir(parents=True)
    (path / _REPORT_DIR).mkdir()
    write(path / STATUS_FILE, {"session_id": sid, "phase": "QUEUED", "updated": now()})
    return path


@contextlib.contextmanager
def exclusive():
    # File locks are released on crash. A shared per-user path also covers copies.
    import msvcrt

    path = Path(os.environ["LOCALAPPDATA"]) / "HyperloomWindows"
    path.mkdir(exist_ok=True)
    with (path / "device.lock").open("a+b") as fp:
        fp.seek(0)
        try:
            msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("This Windows account already has a Hyperloom run") from exc
        try:
            yield
        finally:
            fp.seek(0)
            msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)


def gate(batches):
    values = tuple(b["metrics"]["output_throughput"] for b in batches)
    dispersion = ix.DispersionThreshold(values)
    return ix.InferenceXBaseline(dispersion.threshold_pct, 1.0), {ix.GRADED_OUTPUT: statistics.fmean(dispersion.kept)}


def reading(result):
    return ix.InferenceXReading(result["metrics"]["output_throughput"], result["match_fraction"])


def match(result, reference):
    return sum(row["digest"] == want for row, want in zip(result["requests"], reference)) / len(reference)


def describe(report):
    lines = [
        "# Hyperloom Windows · llama.cpp",
        "",
        "Session " + report["session_id"],
        "",
        "Status " + report["status"],
        "",
        "Synthetic output consistency only. No semantic accuracy test.",
        "",
        "| Round | Success | TTFT ms | TPOT ms | Prefill tok/s | Decode tok/s | req/s | Batch output tok/s | Match |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["rounds"]:
        m = row["metrics"]
        values = [
            m.get(k)
            for k in (
                "mean_ttft_ms",
                "mean_tpot_ms",
                "mean_prefill_tps",
                "mean_decode_tps",
                "request_throughput",
                "output_throughput",
            )
        ] + [row.get("match_fraction")]
        lines.append(
            f"| {row['tag']} | {m['completed']}/{row['attempted']} | "
            + " | ".join("-" if n is None else f"{n:.3f}" for n in values)
            + " |"
        )
    for decision in report["decisions"]:
        if "duplicate_of" in decision:
            lines.append(f"\nSkipped {decision['preset']} because it resolved to {decision['duplicate_of']}.")
    lines += [
        "",
        "Selection (gain_pct from FINAL, search_gain_pct from the candidate and its confirmation)",
        "",
        "~~~json",
        json.dumps(report.get("chosen"), indent=2, ensure_ascii=False),
        "~~~",
        "",
    ]
    if report.get("error"):
        lines += ["Error", "", report["error"]]
    return "\n".join(lines)


def inspect(folder):
    status = read(folder / STATUS_FILE)
    output = folder / _REPORT_DIR / "MB-report.json"
    if output.is_file():
        return read(output)
    return status


class _Session:
    def __init__(self, plan, folder):
        self.plan = plan
        self.folder = folder
        self.cancel = folder / "cancel.request"
        self.logs = folder / "MB-logs"
        self.log = self.logs / "MB-scheduler.log"
        self.reports = folder / _REPORT_DIR
        self.budget = SessionBudget.from_hours(plan["max_hours"], time.monotonic())
        self.report = {
            "session_id": folder.name,
            "session_dir": str(folder),
            "status": "running",
            "started": now(),
            "rounds": [],
            "decisions": [],
            "chosen": None,
            "metric": plan["objective"],
            "scope": plan["scope"],
        }
        self.golden = []
        self.tokens = []
        self.seen = {}

    def phase(self, label):
        state = dict(
            session_id=self.folder.name,
            phase=label,
            updated=now(),
            rounds_finished=len(self.report["rounds"]),
            **host.owner_identity(),
        )
        write(self.folder / STATUS_FILE, state)
        with self.log.open("a", encoding=_ENCODING) as out:
            print(state["updated"], label, file=out, flush=True)

    def check(self):
        if self.cancel.exists():
            raise InterruptedError("Cancelled by operator")
        measure.left(self.budget.deadline)
        for key in ("model", "server"):
            if fingerprint(self.plan[key]) != self.plan[key + "_stat"]:
                raise ValueError(key + " changed after preflight")

    def workload(self, url):
        deadline = self.budget.deadline
        if not self.tokens:
            self.tokens = measure.prompts(url, self.plan["isl"], self.plan["conc"], deadline)
            write(self.folder / "synthetic-inputs.json", self.tokens)
        warm = measure.prompts(url, 16, 1, deadline)[0]
        measure.request(url, warm, 4, deadline)
        self.check()
        return measure.batch(url, self.tokens, self.plan["osl"], deadline)

    def record(self, result):
        completed = result["metrics"]["completed"]
        if completed == self.plan["conc"]:
            if not self.golden:
                self.golden = [row["digest"] for row in result["requests"]]
            result["match_fraction"] = match(result, self.golden)
        write(self.logs / (result["tag"] + ".json"), result)
        meta = {k: v for k, v in result.items() if k != "requests"}
        self.report["rounds"].append(meta)
        if completed != self.plan["conc"]:
            raise RuntimeError(next((r["error"] for r in result["requests"] if "error" in r), "Incomplete batch"))
        return meta

    def trial(self, tag, recipe, *, expected=None):
        self.check()
        self.phase(tag)
        trace = self.logs / (tag + ".log")
        with host.launch(
            Path(self.plan["server"]), flags(self.plan, recipe), trace, self.budget.deadline, cancel_path=self.cancel
        ) as url:
            self.check()
            effective = evidence.loaded(trace.read_text(encoding=_ENCODING, errors="replace"), self.plan, recipe)
            if expected is not None and effective != expected:
                raise RuntimeError(f"Effective configuration changed on repeat: {tag}")
            if self.seen and effective["layers"] != self.seen["base-1"]["layers"]:
                raise RuntimeError("Offloaded layer count changed between trials")
            if expected is None and effective in self.seen.values():
                duplicate = next(key for key, value in self.seen.items() if value == effective)
                skipped = {
                    "tag": tag,
                    "preset": recipe,
                    "verdict": "skipped_duplicate",
                    "effective": effective,
                    "duplicate_of": duplicate,
                }
                self.report["decisions"].append(skipped)
                write(self.logs / (tag + ".json"), skipped)
                return None
            self.seen[tag] = effective
            result = self.workload(url)
            result.update(tag=tag, preset=recipe, layers=effective["layers"], effective=effective)
            meta = self.record(result)
        self.check()
        return meta

    def evaluate(self, index, preset, rule, parent):
        one = self.trial(f"candidate-{index}", preset)
        if one is None:
            return None
        j = ix.compare(reading(one), rule, parent, one["tag"])
        confirmed = j.verdict is ix.Verdict.NEEDS_CONFIRM
        matches = one["match_fraction"] == 1
        if confirmed:
            two = self.trial(f"confirm-{index}", preset, expected=one["effective"])
            j = ix.confirm(j, reading(two), rule, parent, two["tag"])
            matches = matches and two["match_fraction"] == 1
        decision = {
            "preset": preset,
            "effective": one["effective"],
            "verdict": j.verdict.value,
            "gain_pct": j.gain_pct,
            "confirmed": confirmed,
            "identical_outputs": matches,
        }
        self.report["decisions"].append(decision)
        if matches and j.verdict is ix.Verdict.IMPROVED:
            return decision
        return None

    def verify(self, winner, rule, parent):
        fresh = self.trial("final", winner["preset"], expected=winner["effective"])
        throughput = fresh["metrics"]["output_throughput"]
        baseline = parent[ix.GRADED_OUTPUT]
        gain = (throughput / baseline - 1) * 100
        self.report["final_gain_pct"] = gain
        if fresh["match_fraction"] == 1 and throughput > baseline * (1 + rule.bar_pct / 100):
            self.report["chosen"] = {
                **winner,
                "search_gain_pct": winner["gain_pct"],
                "gain_pct": gain,
                "argv": [self.plan["server"], *flags(self.plan, winner["preset"])],
            }

    def optimize(self):
        base, *candidates = self.plan["presets"]
        roots = [self.trial("base-1", base)]
        for i in range(2, ix.BASELINE_TESTS + 1):
            roots.append(self.trial(f"base-{i}", base, expected=roots[0]["effective"]))
        if any(r["match_fraction"] != 1 for r in roots):
            raise RuntimeError("Inconsistent baseline outputs, cannot rank changes")
        rule, parent = gate(roots)
        self.report["baseline_tps"] = parent[ix.GRADED_OUTPUT]
        self.report["threshold_pct"] = rule.bar_pct
        winners = []
        self.phase("EXPLORE")
        for i, preset in enumerate(candidates, 1):
            decision = self.evaluate(i, preset, rule, parent)
            if decision:
                winners.append(decision)
        self.phase("FINAL")
        if winners:
            self.verify(max(winners, key=lambda item: item["gain_pct"]), rule, parent)
        self.check()

    def start(self):
        self.phase("PRELUDE")
        self.check()
        write(self.folder / "MB-manifest.json", self.plan)
        info = LaunchInfo(
            os.getpid(),
            self.folder,
            self.folder.name,
            str(self.log),
            self.folder / "MB-manifest.json",
            self.plan["device"]["gpu"],
            "llama.cpp",
            self.plan["model"],
        )
        with contextlib.redirect_stdout(io.StringIO()):
            emit_launch_info(info, launch_info_file=self.folder / "launch-info.json")
        with exclusive():
            self.optimize()
        self.report["status"] = "completed"

    def failure(self, exc):
        if isinstance(exc, (InterruptedError, KeyboardInterrupt)) or self.cancel.exists():
            status = "cancelled"
        elif isinstance(exc, TimeoutError) or time.monotonic() >= self.budget.deadline:
            status = "timeout"
        else:
            status = "failed"
        self.report.update(status=status, chosen=None, error=f"{type(exc).__name__}: {exc}"[:1400])
        traces = sorted(self.logs.glob("*.log"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for trace in traces:
            if trace == self.log:
                continue
            errors = [
                line[:300]
                for line in trace.read_text(encoding=_ENCODING, errors="replace").splitlines()
                if re.search(
                    "missing tensor|error loading|unknown argument|out of memory|failed to allocate|invalid argument",
                    line,
                    re.I,
                )
            ]
            if errors:
                self.report["server_error"] = errors[0]
            break

    def finish(self):
        self.report.update(finished=now(), wall_s=time.monotonic() - self.budget.started_at)
        (self.reports / "MB-report.md").write_text(describe(self.report), encoding=_ENCODING)
        write(self.reports / "MB-report.json", self.report)
        self.phase("CLOSE/" + self.report["status"])
        return self.report


def run(plan, folder):
    session = _Session(plan, folder)
    try:
        session.start()
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        LookupError,
        ArithmeticError,
        HTTPException,
        KeyboardInterrupt,
    ) as exc:
        session.failure(exc)
    return session.finish()
