# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Exercise the public dispatcher without starting a GPU server."""

import json
import types

import pytest

from hyperloom.cli.main import main
from hyperloom.windows import cli, engine, host, plan


def test_windows_help(capsys):
    with pytest.raises(SystemExit) as error:
        main(["windows", "setup", "--help"])
    assert error.value.code == 0
    assert "--backend" in capsys.readouterr().out


def test_operator_settings_round_trip(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "sys", types.SimpleNamespace(platform="win32"))
    server = tmp_path / "llama-server.exe"
    server.write_bytes(b"fixture")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setattr(plan.gguf, "inspect_files", lambda paths: {"architecture": "fixture"})
    monkeypatch.setattr(plan, "CONFIG", tmp_path / "server.json")
    monkeypatch.setattr(
        host,
        "probe",
        lambda: {
            "model_family": "495",
            "available_bytes": 8 << 30,
            "total_bytes": 64 << 30,
            "commit_available_bytes": 6 << 30,
        },
    )
    monkeypatch.setattr(host, "find_server", lambda path: server if path == str(server) else pytest.fail(path))
    monkeypatch.setattr(host, "devices", lambda exe: "ROCm0: AMD Radeon 8065S gfx1151\nVulkan0: AMD Radeon 8065S")
    assert main(["windows", "setup", "--server", str(server), "--backend", "hip", "--save", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ready"]
    assert main(["windows", "check", str(model), "--conc", "2", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["device"]["id"] == "ROCm0"
    argv = result["commands"][0]
    assert argv[argv.index("--parallel") + 1] == "2"
    assert argv[argv.index("--model") + 1] == str(model)
    monkeypatch.setattr(engine, "DATA", tmp_path / "sessions")
    monkeypatch.setattr(plan, "DATA", tmp_path / "sessions")
    assert main(["windows", "run", "--model", str(model), "--conc", "2", "--dry-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["commands"] == result["commands"]
    assert main(["windows", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"sessions": []}
    assert not (tmp_path / "sessions").exists()


def test_refuse_non_windows(monkeypatch):
    monkeypatch.setattr(cli, "sys", types.SimpleNamespace(platform="linux"))
    with pytest.raises(SystemExit) as error:
        main(["windows", "setup"])
    assert error.value.code == 2
