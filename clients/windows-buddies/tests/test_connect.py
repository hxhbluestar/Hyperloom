"""Registration tests use disposable client roots and never start a real MCP server."""

from contextlib import redirect_stdout
import ctypes
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import connect
import verify_buddies


def dacl(path):
    import ctypes as ct

    security = ct.WinDLL("advapi32", use_last_error=True)
    size = ct.c_ulong()
    security.GetFileSecurityW(str(path), 4, None, 0, ct.byref(size))
    descriptor = ct.create_string_buffer(size.value)
    if not security.GetFileSecurityW(str(path), 4, descriptor, size, ct.byref(size)):
        raise ct.WinError(ct.get_last_error())
    text = ct.c_wchar_p()
    if not security.ConvertSecurityDescriptorToStringSecurityDescriptorW(descriptor, 1, 4, ct.byref(text), None):
        raise ct.WinError(ct.get_last_error())
    try:
        return text.value
    finally:
        ct.windll.kernel32.LocalFree(text)


def restrict(path):
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    descriptor = ctypes.c_void_p()
    if not security.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        "D:P(A;;FA;;;OW)(A;;FA;;;SY)", 1, ctypes.byref(descriptor), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not security.SetFileSecurityW(str(path), 0x80000004, descriptor):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        ctypes.windll.kernel32.LocalFree(descriptor)


class Registration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="Hyperloom local ")
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.stdout = io.StringIO()
        self.enterContext(redirect_stdout(self.stdout))

    def targets(self, client):
        root = self.home / ("." + client)
        return root / "mcp.json", root / "skills" / connect.KEY / "SKILL.md"

    def update(self, **kwargs):
        connect.update(self.home, connect.CLIENTS, mode="both", **kwargs)

    def fixtures(self):
        for client in connect.CLIENTS:
            config, _ = self.targets(client)
            config.parent.mkdir()
            config.write_bytes(b'\xef\xbb\xbf{"existing":"mock-private-data"}\r\n')

    def snapshot(self):
        return {str(p.relative_to(self.home)): p.read_bytes() for p in self.home.rglob("*") if p.is_file()}

    def test_preview_preflights_both_clients_without_changes(self):
        self.fixtures()
        snapshot = self.snapshot()
        self.update(preview=True)
        self.assertEqual(self.snapshot(), snapshot)
        _, other = self.targets("codebuddy")
        other.parent.mkdir(parents=True)
        other.write_text("Manual edit", encoding="utf-8")
        snapshot = self.snapshot()
        with self.assertRaisesRegex(ValueError, "edited skill"):
            self.update()
        self.assertEqual(self.snapshot(), snapshot)

    def test_install_uninstall_preserves_unrelated_entries(self):
        self.fixtures()
        self.update()
        after = self.snapshot()
        self.update()
        self.assertEqual(self.snapshot(), after)
        for client in connect.CLIENTS:
            self.assertEqual(verify_buddies.installed(self.home, client)[0], connect.spec()["command"])
        self.update(remove=True)
        self.assertNotIn("mock-private-data", self.stdout.getvalue())
        for client in connect.CLIENTS:
            config, skill = self.targets(client)
            self.assertFalse(skill.parent.exists())
            self.assertEqual(json.loads(config.read_bytes()), {"existing": "mock-private-data", "mcpServers": {}})
            backups = list(config.parent.glob("mcp.before-hl-*.bak"))
            self.assertEqual(len(backups), 2)
            self.assertIn(b'\xef\xbb\xbf{"existing":"mock-private-data"}\r\n', [p.read_bytes() for p in backups])

    def test_client_toggle_preserves_choice_and_allows_owned_removal(self):
        other = {"unrelated": {"command": "keep-me"}}
        for disabled in (True, False):
            self.update()
            for client in connect.CLIENTS:
                config, _ = self.targets(client)
                entry = {**connect.spec(), "disabled": disabled}
                if client == "workbuddy":
                    entry["type"] = "stdio"
                config.write_text(json.dumps({"mcpServers": {**other, connect.KEY: entry}}), encoding="utf-8")
            before = self.snapshot()
            self.update()
            self.update(remove=True, preview=True)
            self.assertEqual(self.snapshot(), before)
            for client in connect.CLIENTS:
                if disabled:
                    with patch("subprocess.run") as run, self.assertRaisesRegex(ValueError, "disabled"):
                        verify_buddies.check(self.home, client)
                    run.assert_not_called()
                else:
                    self.assertEqual(verify_buddies.installed(self.home, client)[1:], connect.spec()["args"])
            self.update(remove=True)
            for client in connect.CLIENTS:
                config, skill = self.targets(client)
                self.assertEqual(json.loads(config.read_bytes()), {"mcpServers": other})
                self.assertFalse(skill.exists())

    def test_toggle_does_not_grant_ownership_of_a_different_entry(self):
        self.update()
        config, _ = self.targets("codebuddy")
        for changes in (
            {"disabled": 0}, {"disabled": 1}, {"disabled": "false"}, {"disabled": None},
            {"disabled": True, "env": {"EXTRA": "1"}}, {"disabled": False, "args": []},
            {"disabled": True, "command": "different.exe"}, {"disabled": False, "type": "http"},
        ):
            config.write_text(json.dumps({"mcpServers": {connect.KEY: connect.spec() | changes}}), encoding="utf-8")
            before = self.snapshot()
            for remove in (True, False):
                with self.assertRaisesRegex(ValueError, "Different"):
                    self.update(remove=remove)
            self.assertEqual(self.snapshot(), before)

    def test_rollback_second_client_on_both_install_and_removal(self):
        self.fixtures()
        original = connect._replace_config

        def fail_second(change, staged):
            if change.path == self.targets("codebuddy")[0]:
                raise PermissionError("second client locked")
            original(change, staged)

        for remove in (False, True):
            if remove:
                self.update()
            old = self.snapshot()
            with patch.object(connect, "_replace_config", side_effect=fail_second):
                with self.assertRaisesRegex(PermissionError, "second client locked"):
                    self.update(remove=remove)
            self.assertEqual(old, self.snapshot())
            self.assertFalse(list(self.home.rglob(".hyperloom-*")))

    def test_rollback_removes_only_own_new_files(self):
        original = connect._apply

        def fail_last(change):
            if change.path == self.targets("codebuddy")[1]:
                raise PermissionError("cannot publish second skill")
            original(change)

        with patch.object(connect, "_apply", side_effect=fail_last):
            with self.assertRaises(PermissionError):
                self.update()
        self.assertEqual(self.snapshot(), {})

    def test_rollback_preserves_concurrent_edits(self):
        self.fixtures()
        original = connect._replace_config
        work, skill = self.targets("workbuddy")

        def edit_and_fail(change, staged):
            if change.path == self.targets("codebuddy")[0]:
                work.write_bytes(b'{"manual":true}')
                raise PermissionError("other client locked")
            original(change, staged)

        with patch.object(connect, "_replace_config", side_effect=edit_and_fail):
            with self.assertRaisesRegex(RuntimeError, "Incomplete rollback"):
                self.update()
        self.assertEqual(work.read_bytes(), b'{"manual":true}')
        self.assertFalse(skill.exists())
        self.assertEqual(len(list(work.parent.glob("mcp.before-hl-*.bak"))), 1)
        self.assertFalse(list(self.home.rglob(".hyperloom-*")))

    def test_reject_unknown_client_hardlink_and_duplicate_keys(self):
        with self.assertRaisesRegex(ValueError, "Unknown client"):
            connect.update(self.home, ["../other"])
        config, _ = self.targets("workbuddy")
        config.parent.mkdir()
        other = self.home / "other.json"
        other.write_bytes(b"{}")
        os.link(other, config)
        with self.assertRaisesRegex(ValueError, "unlinked"):
            self.update()
        self.assertEqual(other.read_bytes(), b"{}")
        config.unlink()
        config.write_bytes(b'{"mcpServers":{}, "mcpServers":{}}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.update()
        with self.assertRaises(ValueError):
            connect.update(self.home, ["workbuddy"], mode="skills", launcher=self.home / ".." / "invalid.ps1")
        self.assertFalse(self.targets("codebuddy")[0].exists())

    @unittest.skipUnless(os.name == "nt", "Windows ACLs")
    def test_existing_private_acl_preserved_on_replacement_and_backup(self):
        self.fixtures()
        config, _ = self.targets("workbuddy")
        restrict(config)
        before = dacl(config)
        self.update()
        (backup,) = config.parent.glob("mcp.before-hl-*.bak")
        self.assertEqual(dacl(backup), before)
        # ReplaceFileW may set the automatic-inheritance control flag.
        self.assertEqual(dacl(config).replace("D:PAI(", "D:P("), before)

    @unittest.skipUnless(os.name == "nt", "Windows ACLs")
    def test_private_directory_fallback(self):
        private = self.home / "staging"
        private.mkdir()
        connect._restrict_staging(private)
        file = private / "unpublished"
        file.touch()
        self.assertIn(";;;OW)", dacl(file))
        self.assertNotIn(";;;WD)", dacl(file))
        self.assertNotIn(";;;BU)", dacl(file))

    @unittest.skipUnless(os.name == "nt", "Windows junctions")
    def test_reject_junction_before_writing_first_client(self):
        import _winapi

        alternate = self.home / "alternate"
        alternate.mkdir()
        _winapi.CreateJunction(str(alternate), str(self.home / ".codebuddy"))
        with self.assertRaisesRegex(ValueError, "linked"):
            self.update()
        self.assertEqual(list(alternate.iterdir()), [])
        self.assertFalse((self.home / ".workbuddy").exists())

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell")
    def test_combined_installer_only_in_temporary_home(self):
        env = {
            **os.environ,
            "USERPROFILE": str(self.home),
            "HL_TEST_ROOT": str(self.home),
            "HL_TEST_SCRIPT": str(connect.ROOT / "Connect-Buddies.ps1"),
        }

        def invoke(flag):
            ps = "if($HOME -ne $env:HL_TEST_ROOT){throw 'wrong home'}; & $env:HL_TEST_SCRIPT " + flag
            subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
                timeout=30,
            )

        invoke("-Preview")
        self.assertFalse((self.home / ".workbuddy").exists())
        invoke("")
        for client in connect.CLIENTS:
            config, skill = self.targets(client)
            self.assertTrue(skill.is_file())
            self.assertIn(connect.KEY, json.loads(config.read_bytes())["mcpServers"])
        invoke("-Uninstall")
        for client in connect.CLIENTS:
            config, skill = self.targets(client)
            self.assertFalse(skill.exists())
            self.assertNotIn(connect.KEY, json.loads(config.read_bytes())["mcpServers"])

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell")
    def test_skill_only_whatif_and_custom_launcher(self):
        launcher = self.home / "test's launcher.ps1"
        launcher.touch()
        ps = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(connect.ROOT / "integrations" / "Install-HyperloomSkill.ps1"),
            "-UserRoot",
            str(self.home),
            "-Client",
            "WorkBuddy",
            "-Launcher",
            str(launcher),
        ]
        config, skill = self.targets("workbuddy")
        subprocess.run([*ps, "-WhatIf"], check=True, stdout=subprocess.DEVNULL, timeout=30)
        self.assertFalse(skill.exists())
        subprocess.run(ps, check=True, stdout=subprocess.DEVNULL, timeout=30)
        self.assertIn("test''s launcher.ps1", skill.read_text(encoding="utf-8"))
        self.assertFalse(config.exists())
        subprocess.run([*ps, "-Uninstall"], check=True, stdout=subprocess.DEVNULL, timeout=30)
        self.assertFalse(skill.exists())
