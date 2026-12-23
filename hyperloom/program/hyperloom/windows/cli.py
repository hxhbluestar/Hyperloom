# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Run and inspect local, single-GPU Windows llama.cpp sessions."""

import argparse
import datetime as dt
import json
from pathlib import Path
import sys

from hyperloom.windows import engine, host, plan


SETUP = "setup"
CHECK = "check"
RUN = "run"
INSPECT = "inspect"
REVIEW = "review"
CANCEL = "cancel"
STORE_TRUE = "store_true"


def argparser():
    root = argparse.ArgumentParser(
        prog="hyperloom windows", description="Hyperloom Windows / Ryzen AI Max+ / llama.cpp"
    )
    commands = root.add_subparsers(dest="command", required=True)
    for name, desc in (
        (SETUP, "Check hardware and the local llama-server; no download or secrets"),
        (CHECK, "Validate a GGUF and plan a synthetic workload"),
        (RUN, "Measure and optimize local parameters, or preview with --dry-run"),
        (INSPECT, "Read a running or completed session"),
        (REVIEW, "Read the recorded result without modifying a session"),
        (CANCEL, "Request cancellation of an active local session"),
        ("list", "List Windows sessions"),
    ):
        p = commands.add_parser(name, help=desc)
        p.add_argument("--json", action=STORE_TRUE, help="Output one compact JSON object")
        if name in (INSPECT, REVIEW, CANCEL):
            p.add_argument("session_dir", help="Session ID or directory from this installation")
        if name in (SETUP, CHECK, RUN):
            p.add_argument("--server", help="Trusted Windows llama-server.exe path")
            p.add_argument("--backend", choices=("auto", "hip", "vulkan"), default="auto")
        if name == SETUP:
            p.add_argument("--save", action=STORE_TRUE, help="Remember the verified local server and backend")
        if name in (CHECK, RUN):
            if name == CHECK:
                p.add_argument("model")
            else:
                p.add_argument("--model", required=True)
                p.add_argument("--dry-run", action=STORE_TRUE)
            p.add_argument("--conc", type=int, default=1, help="Simultaneous requests, 1 to 4")
            p.add_argument("--isl", type=int, default=512, help="Exact input token count")
            p.add_argument("--osl", type=int, default=128, help="Exact output token count, >= 2")
            p.add_argument("--max-hours", type=float, default=0.25, help="Positive session budget")
            group = p.add_mutually_exclusive_group()
            group.add_argument("--trials", type=int, default=2, help="Number of candidates, 1 to 4")
            group.add_argument(
                "--candidate", dest="candidates", action="append", help="BATCH:UBATCH:on|off|auto (repeatable)"
            )
    return root


def _live(state):
    if "status" in state or state.get("phase", "").startswith("CLOSE/"):
        return state
    if state.get("phase") == "QUEUED" and not state.get("pid"):
        queued = dt.datetime.fromisoformat(state["updated"])
        if (dt.datetime.now(dt.timezone.utc) - queued).total_seconds() < 60:
            return state
    status = host.owner_state(state.get("pid"), state.get("created_at_100ns"))
    if status == "running":
        return state
    if status == "unknown":
        return {**state, "status": "unverified", "error": "Cannot verify this worker's identity"}
    return {**state, "status": "interrupted", "error": "Worker exited without completing the report"}


def sessions():
    return [
        _live(engine.read(p))
        for p in sorted(plan.DATA.glob("MB-*/status.json"), reverse=True)[:30]
        if p.parent.resolve().parent == plan.DATA.resolve()
    ]


def existing(sid, cancel=False):
    folder = engine.locate(Path(sid).name)
    if sid != folder.name and Path(sid).resolve() != folder:
        raise ValueError("Session outside this installation")
    result = _live(engine.inspect(folder))
    if cancel and "status" not in result:
        (folder / "cancel.request").touch()
        return {"cancel_requested": folder.name}
    return result


def execute(cmd, args):
    if cmd == SETUP:
        save = args.pop("save", False)
        info = plan.setup(**args)
        if save and info["ready"]:
            plan.save(info)
        return info
    if cmd == "list":
        return {"sessions": sessions()}
    if cmd in (INSPECT, REVIEW, CANCEL):
        return existing(args["session_dir"], cmd == CANCEL)
    dry = args.pop("dry_run", False)
    schedule = plan.build(**args)
    if cmd == CHECK or dry:
        return schedule
    path = engine.reserve()
    print(f"Session: {path}", file=sys.stderr, flush=True)
    return engine.run(schedule, path)


def main(argv: list[str] | None = None) -> int:
    args = vars(argparser().parse_args(argv))
    cmd = args.pop("command")
    if sys.platform != "win32":
        argparser().error("native Windows is required to probe the local server")
    compact = args.pop("json")
    try:
        result = execute(cmd, args)
        rc = 0 if result.get("ready", True) and result.get("status", "completed") == "completed" else 1
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        result = {"error": str(exc), "kind": type(exc).__name__}
        rc = 1
    print(json.dumps(result, indent=None if compact else 2, ensure_ascii=False, allow_nan=False))
    return rc
