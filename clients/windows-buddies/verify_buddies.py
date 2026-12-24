"""Check installed skills and exercise local MCP without starting an experiment."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from connect import CLIENTS, KEY, ROOT, client_path, matches, skill_bytes, unique

EXPECTED = {"hyperloom_" + verb for verb in ("probe", "plan", "start", "list", "inspect", "cancel")}


def installed(home, client):
    skill = client_path(home, client, skill=True)
    if skill.read_text(encoding="utf-8-sig") != skill_bytes(ROOT / "hyperloom.ps1").decode("utf-8"):
        raise ValueError("Skill does not match this installation")
    data = json.loads(client_path(home, client).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    entry = data["mcpServers"][KEY]
    # Never run another configuration's command, arguments or environment.
    if not matches(entry):
        raise ValueError("Unexpected MCP entry. Check the Python version and installation path.")
    if entry.get("disabled", False):
        raise ValueError(f"{KEY} is disabled in {client}. Enable it in the client before verification.")
    return [entry["command"], *entry["args"]]


def _frames(model, session):
    frames = []

    def request(method, **params):
        frames.append({"jsonrpc": "2.0", "method": method, "id": len(frames) + 1, "params": params})

    request(
        "initialize",
        protocolVersion="2025-06-18",
        capabilities={},
        clientInfo={"name": "hyperloom-check", "version": "1"},
    )
    frames.append({"jsonrpc": "2.0", "method": "notifications/initialized"})
    request("tools/list")
    calls = {"probe": {}, "list": {}}
    if model:
        calls["plan"] = {"model": model, "isl": 128, "osl": 16, "conc": 1}
    if session:
        calls["inspect"] = {"session_id": session}
    for name, args in calls.items():
        request("tools/call", name="hyperloom_" + name, arguments=args)
    return frames, calls


def _exchange(command, home, frames):
    # The server supports pipelined newline-delimited messages. EOF closes it.
    wire = "".join(json.dumps(f) + "\n" for f in frames)
    result = subprocess.run(
        command, cwd=home, input=wire, text=True, encoding="utf-8", capture_output=True, check=True, timeout=90
    )
    replies = [json.loads(line) for line in result.stdout.split("\n") if line]
    if [r.get("id") for r in replies] != [f["id"] for f in frames if "id" in f]:
        raise ValueError("Unexpected MCP response IDs")
    if any(r.get("jsonrpc") != "2.0" or "result" not in r for r in replies):
        raise ValueError("MCP protocol error")
    server, catalog, *data = [r["result"] for r in replies]
    names = [t["name"] for t in catalog["tools"]]
    if server["serverInfo"]["name"] != KEY or len(names) != len(EXPECTED) or set(names) != EXPECTED:
        raise ValueError("Unexpected server or tool catalog")
    return names, data


def _results(calls, data):
    values = {}
    for name, reply in zip(calls, data, strict=True):
        values[name] = json.loads(reply["content"][0]["text"])
        if reply.get("isError"):
            raise ValueError(f"{name}: " + str(values[name].get("reason") or values[name].get("error") or "failed"))
    return values


def check(home, client, model=None, session=None):
    command = installed(home, client)
    frames, calls = _frames(model, session)
    names, data = _exchange(command, home, frames)
    values = _results(calls, data)
    probe = values["probe"]
    if not probe["ready"]:
        raise ValueError("Device unavailable")
    summary = {
        "client": client,
        "skill_matches": True,
        "tools": names,
        "device": probe["device"]["gpu"],
        "backend": probe["device"]["backend"],
        "sessions": len(values["list"]["sessions"]),
    }
    if model:
        summary["plan_id"] = values["plan"]["plan_id"]
        if not summary["plan_id"]:
            raise ValueError("Missing plan ID")
    if session:
        report = values["inspect"]
        if report["session_id"] != session:
            raise ValueError("Unexpected session")
        summary.update(
            session=session,
            status=report.get("status") or report.get("phase"),
            completed=sum(r["metrics"]["completed"] for r in report.get("rounds", [])),
            attempted=sum(r["attempted"] for r in report.get("rounds", [])),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", choices=[*CLIENTS, "both"], default="both")
    parser.add_argument("--session", help="Also inspect an existing local session ID")
    parser.add_argument("--model", help="Also preview an absolute local GGUF path")
    args = parser.parse_args()
    failed = False
    for client in CLIENTS if args.client == "both" else [args.client]:
        try:
            print(json.dumps(check(Path.home(), client, args.model, args.session)))
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            subprocess.SubprocessError,
        ) as exc:
            print(f"{client}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
