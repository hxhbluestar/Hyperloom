# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Probe a local Windows server and check the planned workload."""

import argparse
import json
import sys

from hyperloom.windows import plan


SETUP = "setup"


def argparser():
    root = argparse.ArgumentParser(
        prog="hyperloom windows", description="Hyperloom Windows / Ryzen AI Max+ / llama.cpp"
    )
    commands = root.add_subparsers(dest="command", required=True)
    for name, desc in (
        (SETUP, "Check hardware and the local llama-server; no download or secrets"),
        ("check", "Validate a GGUF and plan a synthetic workload"),
    ):
        p = commands.add_parser(name, help=desc)
        p.add_argument("--json", action="store_true", help="Output one compact JSON object")
        p.add_argument("--server", help="Trusted Windows llama-server.exe path")
        p.add_argument("--backend", choices=("auto", "hip", "vulkan"), default="auto")
        if name == SETUP:
            p.add_argument("--save", action="store_true", help="Remember the verified local server and backend")
        if name == "check":
            p.add_argument("model")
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


def execute(cmd, args):
    if cmd == SETUP:
        save = args.pop("save", False)
        info = plan.setup(**args)
        if save and info["ready"]:
            plan.save(info)
        return info
    return plan.build(**args)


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
