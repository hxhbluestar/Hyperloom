"""Read-only Windows inventory and a private, parent-bound llama-server."""

from __future__ import annotations

import ctypes as ct
import http.client
import json
import os
from pathlib import Path
import platform
import re
import socket
import struct
import subprocess
import tempfile
import threading
import time
from contextlib import closing, contextmanager

if os.name == "nt":
    import _winapi
    import msvcrt
    import winreg
    from ctypes.wintypes import DWORD, HANDLE, WORD

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = HANDLE
    kernel.OpenProcess.restype = HANDLE
    tcp_table = ct.WinDLL("iphlpapi").GetExtendedTcpTable

    class _Limits(ct.Structure):
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, including IO_COUNTERS
        _fields_ = [
            ("times", ct.c_int64 * 2),
            ("flags", DWORD),
            ("working_set", ct.c_size_t * 2),
            ("active", DWORD),
            ("affinity", ct.c_size_t),
            ("priority", DWORD),
            ("scheduling", DWORD),
            ("io", ct.c_uint64 * 6),
            ("memory", ct.c_size_t * 4),
        ]

    class _Startup(ct.Structure):
        # STARTUPINFOEXW
        _fields_ = [
            ("cb", DWORD),
            ("reserved", HANDLE),
            ("desktop", HANDLE),
            ("title", HANDLE),
            ("window", DWORD * 7),
            ("flags", DWORD),
            ("show", WORD),
            ("size", WORD),
            ("data", HANDLE),
            ("stdin", HANDLE),
            ("stdout", HANDLE),
            ("stderr", HANDLE),
            ("attrs", HANDLE),
        ]

    class _Process(ct.Structure):
        _fields_ = [("handle", HANDLE), ("thread", HANDLE), ("pid", DWORD), ("tid", DWORD)]


def _windows():
    if os.name != "nt":
        raise RuntimeError("This runner requires native Windows.")


_GIB = 1 << 30


def memory_status():
    # MEMORYSTATUSEX has two DWORDs followed by seven DWORDLONGs. The
    # available page file field reports remaining commit, not free disk.
    memory = (ct.c_uint64 * 8)(64)
    _check(kernel.GlobalMemoryStatusEx(ct.byref(memory)))
    return {"total_bytes": memory[1], "available_bytes": memory[2], "commit_available_bytes": memory[4]}


def check_memory(memory):
    # On a UMA system the free device heaps may overlap host memory.
    keys = ("total_bytes", "available_bytes", "commit_available_bytes")
    if not isinstance(memory, dict) or any(type(memory.get(k)) is not int or memory[k] < 0 for k in keys):
        raise RuntimeError("Invalid Windows memory counters")
    if not memory["total_bytes"] or memory["available_bytes"] > memory["total_bytes"]:
        raise RuntimeError("Inconsistent Windows memory counters")
    floor = min(3 * _GIB, memory["total_bytes"] // 16)
    if memory["available_bytes"] < floor or memory["commit_available_bytes"] < _GIB:
        raise RuntimeError("Low Windows memory: insufficient available physical memory or commit headroom")


def probe() -> dict:
    _windows()
    cpu = ""
    gpus = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        pass
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\VIDEO") as key:
            for i in range(winreg.QueryInfoKey(key)[1]):
                name, path, _ = winreg.EnumValue(key, i)
                if not re.fullmatch(r"\\Device\\Video\d+", name, re.I) or not isinstance(path, str):
                    continue
                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path.split("\\", 3)[-1]) as card:
                        gpu = {
                            "name": winreg.QueryValueEx(card, "DriverDesc")[0],
                            "driver": winreg.QueryValueEx(card, "DriverVersion")[0],
                        }
                    if gpu not in gpus:
                        gpus.append(gpu)
                except OSError:
                    continue
    except OSError:
        pass
    memory = memory_status()
    family = re.search(r"\bMAX\s*\+\s*(?:PRO\s*)?(395|495)\b", cpu, re.I)
    return {
        "cpu": cpu,
        "gpus": gpus,
        "model_family": family[1] if family else "unknown",
        **memory,
        "os": platform.platform(),
    }


def remote_drive(path: Path) -> bool:
    if path.drive.startswith("\\\\"):
        return True
    return os.name == "nt" and kernel.GetDriveTypeW(path.anchor) == 4


def _server(path: Path) -> Path:
    if path.name.lower() != "llama-server.exe" or path.drive.startswith("\\\\"):
        raise RuntimeError("Expected a local llama-server.exe.")
    try:
        path = path.resolve(strict=True)
        if (
            path.name.lower() != "llama-server.exe"
            or path.drive.startswith("\\\\")
            or not path.is_file()
            or remote_drive(path)
        ):
            raise RuntimeError("Expected a local llama-server.exe.")
        with path.open("rb") as stream:
            head = stream.read(64)
            if len(head) == 64 and head[:2] == b"MZ":
                stream.seek(struct.unpack_from("<I", head, 60)[0])
                if stream.read(6) == b"PE\0\0\x64\x86":
                    return path
    except (OSError, ValueError, RuntimeError):
        pass
    raise RuntimeError(f"Missing or invalid x64 llama-server.exe: {path}")


def find_server(value: str | None, backend: str = "auto") -> Path:
    """Trust an explicitly provided installation or an absolute system PATH entry."""
    _windows()
    if backend not in ("auto", "hip", "vulkan"):
        raise RuntimeError("Unknown llama-server backend.")
    if value and value.lower() not in ("llama-server", "llama-server.exe"):
        return _server(Path(value).expanduser())
    dirs = [Path(p.strip('"')) for p in os.get_exec_path() if p]
    candidates = [d / "llama-server.exe" for d in dirs if d.is_absolute()]
    candidates.extend(sorted(Path("C:/rocm").glob("llama-*/llama-server.exe"), reverse=True))
    valid = []
    for path in candidates:
        try:
            path = _server(path)
        except RuntimeError:
            continue
        if backend == "auto" or (path.parent / f"ggml-{backend}.dll").is_file():
            return path
        valid.append(path)
    if valid:  # Statically linked builds need a runtime device check.
        return valid[0]
    raise RuntimeError("Set --server to a trusted local x64 llama-server.exe.")


def _env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(("LLAMA_ARG_", "LLAMA_API_KEY", "GGML_BACKEND_PATH"))
        and not k.upper().endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD"))
    }


def _check(success):
    if not success:
        raise ct.WinError(ct.get_last_error())
    return success


def _started(handle):
    times = [ct.c_uint64() for _ in range(4)]
    _check(kernel.GetProcessTimes(HANDLE(handle), *(ct.byref(t) for t in times)))
    return times[0].value


def owner_identity():
    """A PID alone can point to an unrelated process after a restart."""
    _windows()
    return {"pid": os.getpid(), "created_at_100ns": _started(_winapi.GetCurrentProcess())}


def owner_state(pid, created):
    """Never signal a process while inspecting an on-disk session."""
    _windows()
    if type(pid) is not int or not 0 < pid < 2**32:
        return "missing"
    # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
    handle = kernel.OpenProcess(0x101000, False, DWORD(pid))
    if not handle:
        return "missing" if ct.get_last_error() == 87 else "unknown"
    try:
        if _winapi.WaitForSingleObject(handle, 0) != _winapi.WAIT_TIMEOUT:
            return "missing"
        if created is None:
            return "unknown"
        return "running" if _started(handle) == created else "missing"
    finally:
        _winapi.CloseHandle(handle)


def _spawn(exe: Path, args: list[str], output, job: int):
    # Attach atomically at creation. The server never runs outside its job.
    size = ct.c_size_t()
    kernel.InitializeProcThreadAttributeList(None, 2, 0, ct.byref(size))
    buf = ct.create_string_buffer(size.value)
    _check(kernel.InitializeProcThreadAttributeList(buf, 2, 0, ct.byref(size)))
    try:
        with open(os.devnull, "rb") as stdin:
            handles = (HANDLE * 2)(msvcrt.get_osfhandle(stdin.fileno()), msvcrt.get_osfhandle(output.fileno()))
            jobs = (HANDLE * 1)(job)
            for attr, data in [(0x20002, handles), (0x2000D, jobs)]:  # HANDLE_LIST, JOB_LIST
                _check(kernel.UpdateProcThreadAttribute(buf, 0, attr, data, ct.sizeof(data), None, None))
            si = _Startup(
                cb=ct.sizeof(_Startup),
                flags=subprocess.STARTF_USESTDHANDLES,
                stdin=handles[0],
                stdout=handles[1],
                stderr=handles[1],
                attrs=ct.addressof(buf),
            )
            pi = _Process()
            cmd = ct.create_unicode_buffer(subprocess.list2cmdline([str(exe), *args]))
            env = ct.create_unicode_buffer("".join(f"{k}={v}\0" for k, v in sorted(_env().items())))
            flags = subprocess.CREATE_NO_WINDOW | 0x80000 | 0x400  # EXTENDED_STARTUPINFO_PRESENT, UNICODE_ENVIRONMENT
            try:
                for h in handles:
                    os.set_handle_inheritable(h, True)
                _check(
                    kernel.CreateProcessW(
                        str(exe), cmd, None, None, True, flags, env, str(exe.parent), ct.byref(si), ct.byref(pi)
                    )
                )
            finally:
                for h in handles:
                    os.set_handle_inheritable(h, False)
            _winapi.CloseHandle(pi.thread)
            return pi
    finally:
        kernel.DeleteProcThreadAttributeList(buf)


@contextmanager
def _watch_job(job, deadline, cancel_path):
    """Interrupt even a blocked read, without ever acting on an external PID."""
    stopped = threading.Event()
    errors = []

    def watch():
        while not stopped.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                errors.append(TimeoutError("Session deadline reached"))
            elif cancel_path is not None and cancel_path.is_file():
                errors.append(InterruptedError("Session cancelled"))
            else:
                try:
                    check_memory(memory_status())
                except (OSError, RuntimeError) as exc:
                    errors.append(exc)
            if errors:
                if not kernel.TerminateJobObject(HANDLE(job), 1):
                    errors.append(ct.WinError(ct.get_last_error()))
                return
            stopped.wait(min(0.1, remaining))

    thread = threading.Thread(target=watch, name="llama-job-watch", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()
        if errors:
            raise errors[-1]


@contextmanager
def _owned(exe, args, output, deadline=None, cancel_path=None):
    job = _check(kernel.CreateJobObjectW(None, None))
    proc = None
    try:
        limits = _Limits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        _check(kernel.SetInformationJobObject(HANDLE(job), 9, ct.byref(limits), ct.sizeof(limits)))
        if deadline is not None:
            check_memory(memory_status())
        proc = _spawn(exe, args, output, job)
        if deadline is None:
            yield proc
        else:
            with _watch_job(job, deadline, cancel_path):
                yield proc
    finally:
        _winapi.CloseHandle(job)
        if proc:
            try:
                if _winapi.WaitForSingleObject(proc.handle, 45000) == _winapi.WAIT_TIMEOUT:
                    raise RuntimeError("Owned llama-server did not exit within 45 seconds.")
            finally:
                _winapi.CloseHandle(proc.handle)


def devices(exe: Path) -> str:
    _windows()
    with tempfile.TemporaryFile() as f:
        with _owned(_server(exe), ["--list-devices"], f) as proc:
            if _winapi.WaitForSingleObject(proc.handle, 30000) == _winapi.WAIT_TIMEOUT:
                raise TimeoutError("llama-server --list-devices timed out.")
            code = _winapi.GetExitCodeProcess(proc.handle)
            if code:
                raise RuntimeError(f"llama-server --list-devices failed ({code:#x}).")
        f.seek(0)
        return f.read(65536).decode("utf-8", errors="replace").strip()


def _listens(pid: int, port: int) -> bool:
    # GetExtendedTcpTable with TCP_TABLE_OWNER_PID_LISTENER (IPv4 only).
    size = DWORD(4096)
    for _ in range(4):
        buf = ct.create_string_buffer(size.value)
        status = tcp_table(buf, ct.byref(size), False, socket.AF_INET, 3, 0)
        if status == 122:  # ERROR_INSUFFICIENT_BUFFER
            continue
        if status:
            raise ct.WinError(status)
        for i in range(struct.unpack_from("<I", buf)[0]):
            _, address, raw_port, _, _, owner = struct.unpack_from("<6I", buf, 4 + i * 24)
            if socket.ntohs(raw_port & 65535) == port and address in (0x0100007F, 0):
                if owner != pid or not address:
                    raise RuntimeError("The local port is not exclusive to this llama-server.")
                return True
        return False
    raise RuntimeError("Could not verify the owner of the listening port.")


def _ready(port: int, timeout: float) -> bool:
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as conn:
        try:
            conn.request("GET", "/health")
            response = conn.getresponse()
            if response.status != 200:
                return False
            body = json.loads(response.read(4096))
            return isinstance(body, dict) and body.get("status") == "ok"
        except (OSError, http.client.HTTPException, ValueError):
            return False


@contextmanager
def launch(exe: Path, args: list[str], log: Path, deadline: float, *, cancel_path: Path | None = None):
    _windows()
    exe = _server(exe)
    if any(a.partition("=")[0] in {"--host", "--port", "--listen", "--"} for a in args):
        raise RuntimeError("This runner owns --host and --port.")
    if time.monotonic() >= deadline:
        raise TimeoutError("No time left to start llama-server.")
    if cancel_path is not None and cancel_path.is_file():
        raise InterruptedError("Session cancelled")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    argv = [*args, "--host", "127.0.0.1", "--port", str(port)]
    with log.open("xb") as f, _owned(exe, argv, f, deadline, cancel_path) as proc:
        while (remaining := deadline - time.monotonic()) > 0:
            if _winapi.WaitForSingleObject(proc.handle, 0) == _winapi.WAIT_OBJECT_0:
                code = _winapi.GetExitCodeProcess(proc.handle)
                raise RuntimeError(f"llama-server exited ({code:#x}). See {log}")
            if (
                _listens(proc.pid, port)
                and _ready(port, min(1.0, remaining))
                and _listens(proc.pid, port)
                and time.monotonic() < deadline
            ):
                yield f"http://127.0.0.1:{port}"
                return
            time.sleep(min(0.2, remaining))
        raise TimeoutError(f"llama-server did not become ready. See {log}")
