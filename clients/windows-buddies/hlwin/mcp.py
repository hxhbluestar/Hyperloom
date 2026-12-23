"""Offline stdio integration for WorkBuddy and CodeBuddy. No shell tool."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from hyperloom import ROOT
from hlwin import engine, plan, VERSION

FAMILY = "hyperloom-windows"
PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
WORK = {
    "model": {"type": "string", "description": "Existing absolute local .gguf path"},
    "backend": {"type": "string", "enum": ["auto", "hip", "vulkan"]},
    "conc": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1},
    "isl": {"type": "integer", "minimum": 1, "maximum": 262144, "default": 512},
    "osl": {"type": "integer", "minimum": 2, "maximum": 8192, "default": 128},
    "trials": {"type": "integer", "minimum": 1, "maximum": 4, "default": 2},
    "max_hours": {"type": "number", "exclusiveMinimum": 0, "maximum": 24, "default": 0.25},
}
SESSION = {"session_id": {"type": "string", "description": "MB-... returned by start/list"}}
TOOLS = {}


def tool(name, desc, props, required=(), readonly=True):
    TOOLS[name] = {
        "name": name,
        "description": desc,
        "inputSchema": {
            "type": "object",
            "properties": props,
            "required": list(required),
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": readonly, "destructiveHint": False, "openWorldHint": False},
    }


tool(
    "hyperloom_probe",
    "Check Ryzen GPU and configured llama.cpp backend. Does not load weights.",
    {"backend": WORK["backend"]},
)
tool("hyperloom_plan", "Validate model, preview workload and return a matching plan_id. No inference.", WORK, ["model"])
tool(
    "hyperloom_start",
    "Launch local GPU testing ONLY after user authorizes model, GPU and time. Pass same arguments as plan plus its plan_id and execute=true.",
    dict(WORK, plan_id={"type": "string"}, execute={"type": "boolean"}),
    ["model", "plan_id", "execute"],
    False,
)
tool("hyperloom_list", "List recent session IDs, status and progress for this installation.", {})
tool(
    "hyperloom_inspect",
    "Read status or report. A null chosen means no candidate was selected.",
    SESSION,
    ["session_id"],
)
tool(
    "hyperloom_cancel", "Request a cooperative stop of this installation's own session.", SESSION, ["session_id"], False
)


def key(p):
    keep = (
        "server",
        "server_stat",
        "model",
        "model_stat",
        "presets",
        "conc",
        "isl",
        "osl",
        "max_hours",
        "version",
        "context_total",
        "kv_type",
    )
    frozen = {k: p[k] for k in keep}
    frozen["gpu"] = [p["device"][k] for k in ("id", "gpu", "backend")]
    return hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()


def call(name, args):
    from hlwin.cli import sessions, existing

    if name not in TOOLS or not isinstance(args, dict):
        raise ValueError("Unknown tool or invalid input")
    schema = TOOLS[name]["inputSchema"]
    if set(args) - set(schema["properties"]) or set(schema["required"]) - set(args):
        raise ValueError("Unexpected or missing parameters")
    if name == "hyperloom_list":
        return {"sessions": sessions()}
    if name == "hyperloom_probe":
        return plan.setup(**args)
    if name in ("hyperloom_inspect", "hyperloom_cancel"):
        return existing(args["session_id"], name == "hyperloom_cancel")
    if not Path(args["model"]).is_absolute():
        raise ValueError("Expected an absolute local GGUF path")
    workload = {k: v for k, v in args.items() if k in WORK}
    prepared = plan.build(**workload)
    identifier = key(prepared)
    if name == "hyperloom_plan":
        return {"plan_id": identifier, "plan": prepared}
    if args["execute"] is not True or args["plan_id"] != identifier:
        raise ValueError("Execution requires explicit consent and an unchanged plan_id")
    folder = engine.reserve()
    try:
        # No client-supplied command, Python module, interpreter or server path.
        cmd = [
            sys.executable,
            "-I",
            "-B",
            "-X",
            "utf8",
            str(ROOT / "worker.py"),
            folder.name,
            identifier,
            json.dumps(workload),
        ]
        with (folder / "worker.log").open("xb") as stdout:
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        return {"session_id": folder.name, "session_dir": str(folder), "pid": proc.pid}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        engine.write(folder / "status.json", {"status": "failed", "error": str(exc), "session_id": folder.name})
        raise


def dispatch(method, params):
    if method == "initialize":
        v = params.get("protocolVersion")
        return {
            "protocolVersion": v if v in PROTOCOLS else PROTOCOLS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": FAMILY, "version": VERSION},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": list(TOOLS.values())}
    if method == "tools/call":
        try:
            result = call(params["name"], params.get("arguments", {}))
            bad = result.get("ready") is False or result.get("status") in (
                "failed",
                "timeout",
                "interrupted",
                "unverified",
            )
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            result, bad = {"error": str(exc)[:800]}, True
        return {
            "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, allow_nan=False)}],
            "isError": bad,
        }
    raise KeyError("Unknown method")


def serve():
    # MCP newline-delimited frames. Never put diagnostics on stdout.
    for raw in sys.stdin.buffer:
        reply = {"jsonrpc": "2.0", "id": None}
        try:
            msg = json.loads(raw)
            if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
                raise TypeError("Invalid request")
            if "id" not in msg:
                continue
            reply["id"] = msg["id"]
            reply["result"] = dispatch(msg["method"], msg.get("params") or {})
        except json.JSONDecodeError:
            reply["error"] = {"code": -32700, "message": "Parse error"}
        except KeyError:
            reply["error"] = {"code": -32601, "message": "Method not found"}
        except (ValueError, TypeError, AttributeError):
            reply["error"] = {"code": -32600, "message": "Invalid request"}
        sys.stdout.buffer.write(json.dumps(reply, ensure_ascii=False).encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()
    return 0
