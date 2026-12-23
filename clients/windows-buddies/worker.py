"""MCP job worker. Verify inputs again in this process before taking the GPU."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hlwin import engine, host, mcp, plan


def main(sid, expected, raw):
    path = engine.locate(sid)
    if engine.read(path / "status.json").get("phase") != "QUEUED":
        raise ValueError("Session already started")
    try:
        engine.write(
            path / "status.json",
            {"session_id": sid, "phase": "QUEUED", "updated": engine.now(), **host.owner_identity()},
        )
        options = json.loads(raw)
        if set(options) - set(mcp.WORK):
            raise ValueError("Unexpected setting")
        prepared = plan.build(**options)
        if mcp.key(prepared) != expected:
            raise ValueError("Model, parameters or device changed after plan")
        return 0 if engine.run(prepared, path)["status"] == "completed" else 1
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        engine.write(
            path / "status.json", {"session_id": sid, "status": "failed", "error": str(exc), "updated": engine.now()}
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
