"""Install matching local MCP entries and skills as one reversible operation."""

import argparse
import ctypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import secrets
import stat
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
KEY = "hyperloom-windows"
CLIENTS = ("workbuddy", "codebuddy")


def spec():
    return {"command": sys.executable, "args": ["-I", "-B", "-X", "utf8", str(ROOT / "start.py"), "mcp"]}


def matches(entry):
    """Identify this installation independently of the client's on/off switch."""
    if not isinstance(entry, dict):
        return False
    candidate = entry.copy()
    if not isinstance(candidate.pop("disabled", False), bool):
        return False
    expected = spec()
    return candidate == expected or candidate == {**expected, "type": "stdio"}


def unique(items):
    out = {}
    for k, v in items:
        if k in out:
            raise ValueError("Duplicate key in MCP file. Original file unchanged.")
        out[k] = v
    return out


def _local(path):
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected an absolute local path: {path}")
    if os.name == "nt":
        if len(path.drive) != 2 or ":" in str(path)[2:] or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 4:
            raise ValueError(f"Expected a local Windows drive: {path}")
    return path


def _guard(path):
    """Check each component, including broken links, before touching the file."""
    for item in (*reversed(_local(path).parents), path):
        try:
            st = item.lstat()
        except FileNotFoundError:
            break
        attrs = getattr(st, "st_file_attributes", 0)
        if stat.S_ISLNK(st.st_mode) or attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Refusing linked path: {item}")
        if item == path:
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                raise ValueError(f"Expected a regular unlinked file: {item}")
        elif not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"Expected a directory: {item}")


def client_path(home, client, *, skill=False):
    if client not in CLIENTS:
        raise ValueError("Unknown client")
    directory = _local(home) / ("." + client)
    path = directory / "skills" / KEY / "SKILL.md" if skill else directory / "mcp.json"
    _guard(path)
    return path


def skill_bytes(launcher, *, remove=False):
    launcher = _local(launcher)
    _guard(launcher)
    if launcher.suffix.lower() != ".ps1" or any(ord(c) < 32 or ord(c) == 96 for c in str(launcher)):
        raise ValueError("Expected a local .ps1 launcher without control characters or backticks")
    if not remove and not launcher.is_file():
        raise ValueError(f"Launcher not found: {launcher}")
    template = (ROOT / "integrations" / KEY / "SKILL.md").read_text(encoding="utf-8")
    if "__HYPERLOOM_PS1__" not in template:
        raise ValueError("Missing skill template placeholder")
    return template.replace("__HYPERLOOM_PS1__", str(launcher).replace("'", "''")).encode("utf-8")


@dataclass
class Change:
    path: Path
    before: bytes | None = field(repr=False)
    after: bytes | None = field(repr=False)
    backup: Path | None = None


def _read(path):
    _guard(path)
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _config(path, remove):
    before = _read(path)
    try:
        cfg = json.loads(before.decode("utf-8-sig"), object_pairs_hook=unique) if before is not None else {}
    except ValueError:
        raise ValueError(f"Invalid JSON or duplicate keys. Original unchanged: {path}") from None
    if not isinstance(cfg, dict) or not isinstance(cfg.get("mcpServers", {}), dict):
        raise ValueError(f"Unexpected config. Original unchanged: {path}")
    servers = cfg.setdefault("mcpServers", {})
    if KEY in servers and not matches(servers[KEY]):
        raise ValueError(f"Different {KEY} entry already exists. Original unchanged: {path}")
    if (KEY in servers) != remove:
        return None
    if remove:
        del servers[KEY]
    else:
        servers[KEY] = spec()
    data = json.dumps(cfg, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return Change(path, before, data.encode("utf-8"))


def _skill(path, content, remove):
    before = _read(path)
    if before is not None and before != content:
        raise ValueError(f"Different or edited skill, leaving it untouched: {path}")
    if (before is not None) != remove:
        return None
    if not remove and path.parent.exists() and any(path.parent.iterdir()):
        raise ValueError(f"Skill folder already in use: {path.parent}")
    return Change(path, before, None if remove else content)


def _replace_config(change, staged):
    """Keep the original file and its DACL together as the backup."""
    path = change.path
    backup = path.with_name("mcp.before-hl-" + secrets.token_hex(12) + ".bak")
    if os.name == "nt":
        # No IGNORE_ACL_ERRORS. ReplaceFileW transfers the old DACL to the
        # incoming file and moves the original, including its ACL, to backup.
        replace = ctypes.WinDLL("kernel32", use_last_error=True).ReplaceFileW
        if not replace(str(path), str(staged), str(backup), 0, None, None):
            error = ctypes.get_last_error()
            if error == 1177 and not path.exists():  # Original moved but replacement failed.
                backup.rename(path)
            raise ctypes.WinError(error)
    else:
        os.link(path, backup)
        try:
            staged.replace(path)
        finally:
            if staged.exists():
                backup.unlink()
    change.backup = backup


def _restrict_staging(directory):
    # Older CPython versions do not apply a private ACL for mkdir(0o700).
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    descriptor = ctypes.c_void_p()
    if not security.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        "D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)", 1, ctypes.byref(descriptor), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not security.SetFileSecurityW(str(directory), 0x80000004, descriptor):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        ctypes.windll.kernel32.LocalFree(descriptor)


def _apply(change):
    path = change.path
    if change.after is None:
        if _read(path) != change.before:
            raise RuntimeError(f"Skill changed during removal: {path}")
        path.unlink()
        return
    _guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _guard(path)
    # mkdtemp uses 0700. Python 3.12.4+ applies its restricted ACL on Windows.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".hyperloom-") as private:
        if os.name == "nt" and sys.version_info < (3, 12, 4):
            _restrict_staging(private)
        staged = Path(private) / "pending"
        with staged.open("xb") as stream:
            stream.write(change.after)
        if _read(path) != change.before:
            raise RuntimeError(f"File changed during installation: {path}")
        if change.before is not None:
            _replace_config(change, staged)
        elif os.name == "nt":
            staged.rename(path)  # No overwrite if another installer won the race.
        else:
            os.link(staged, path)


def _undo(change):
    if _read(change.path) != change.after:
        raise RuntimeError(f"Concurrent edit, refusing to overwrite: {change.path}")
    if change.backup:
        if _read(change.backup) != change.before:
            raise RuntimeError(f"Original backup changed: {change.backup}")
        change.backup.replace(change.path)
    else:
        _apply(Change(change.path, change.after, change.before))


def _commit(pending):
    applied = []
    success = False
    try:
        for change in pending:
            _apply(change)
            applied.append(change)
        success = True
    finally:
        if not success:
            issues = []
            for change in reversed(applied):
                try:
                    _undo(change)
                except (OSError, ValueError, RuntimeError) as exc:
                    issues.append(str(exc))
            if issues:
                raise RuntimeError("Incomplete rollback. Check these paths: " + "; ".join(issues))


def _prepare(home, clients, remove, mode, launcher):
    if mode not in ("config", "skills", "both"):
        raise ValueError("Unknown registration mode")
    template = skill_bytes(launcher or ROOT / "hyperloom.ps1", remove=remove) if mode != "config" else None
    changes = []
    for client in dict.fromkeys(clients):
        if mode != "skills":
            changes.append(_config(client_path(home, client), remove))
        if template is not None:
            changes.append(_skill(client_path(home, client, skill=True), template, remove))
    return [c for c in changes if c]


def update(home, clients, remove=False, preview=False, *, mode="config", launcher=None):
    pending = _prepare(home, clients, remove, mode, launcher)
    if not pending:
        print("No changes required")
        return
    if preview:
        for change in pending:
            print("Would update", change.path)
        return
    _commit(pending)
    for change in pending:
        if change.backup:
            print("Backup", change.backup)
        if change.after is None:
            _remove_empty_folder(change.path)
        print("Updated", change.path)


def _remove_empty_folder(path):
    try:
        _guard(path)
        path.parent.rmdir()
    except (OSError, ValueError):
        # Another file can legitimately coexist with an uninstalled skill.
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", choices=[*CLIENTS, "both"], default="both")
    parser.add_argument("--uninstall", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--mode", choices=("config", "skills", "both"), default="config")
    parser.add_argument("--user-root", type=Path, default=Path.home())
    parser.add_argument("--launcher", type=Path)
    args = parser.parse_args()
    clients = CLIENTS if args.client == "both" else (args.client,)
    try:
        update(args.user_root, clients, args.uninstall, args.preview, mode=args.mode, launcher=args.launcher)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Registration failed: {exc}\n")


if __name__ == "__main__":
    main()
