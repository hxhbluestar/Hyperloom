"""Hardware checks and immutable local llama.cpp workload definitions."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile

from hyperloom import ROOT, SHA
from hlwin import VERSION, gguf, host

DATA = ROOT / "sessions"
CONFIG = ROOT / "server-path.txt"
BASE = "2048:512:auto"
DEFAULTS = ("1024:256:auto", "2048:512:on", "4096:1024:on", "512:128:off")


def _architectures(devices, label, device, expected):
    arch = r"\bgfx[0-9a-f]{3,}\b"
    lines = [label]
    # HIP prints the architecture before the list on some builds.
    index = re.search(r"\d+$", device)[0]
    for line in devices.splitlines():
        if re.search(rf"\bDevice\s+{index}\s*:", line, re.I) and expected.lower() in line.lower():
            lines.append(line)
    found = set(re.findall(arch, "\n".join(lines).lower()))
    all_arches = set(re.findall(arch, devices.lower()))
    if (
        not found
        and len(all_arches) == 1
        and len(re.findall(r"(?im)^\s*(?:ROCm|HIP)\d+:", devices)) == 1
        and len(re.findall(r"(?im)^\s*Device\s+\d+:", devices)) <= 1
    ):
        found = all_arches
    return found


def identity(info, devices, backend):
    rows = re.findall(r"^\s*((?:ROCm|HIP|Vulkan)\d+):\s*(.+)$", devices, re.M | re.I)
    family = info["model_family"]
    if family not in ("395", "495"):
        raise ValueError("Expected Ryzen AI Max+ 395 or 495 (including PRO)")
    expected = {"395": "8060S", "495": "8065S"}[family]
    matches = []
    for dev, label in rows:
        kind = "vulkan" if dev.lower().startswith("vulkan") else "hip"
        if backend not in ("auto", kind):
            continue
        if re.search(r"\b" + expected + r"\b", label, re.I):
            matches.append((dev, kind, label))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {expected} in --list-devices for {backend}. Use a matching HIP or Vulkan build."
        )
    device, kind, label = matches[0]
    arches = _architectures(devices, label, device, expected)
    if kind == "hip" and (arches - {"gfx1151"} or (not arches and re.search(r"\bgfx[0-9a-f]{3,}\b", devices, re.I))):
        raise ValueError("Unexpected gfx target. Check this build and the actual GPU.")
    return {"id": device, "backend": kind, "name": label, "gpu": expected, "gfx1151_reported": "gfx1151" in arches}


def configured(server, backend):
    if server or not CONFIG.exists():
        return server, backend
    raw = CONFIG.read_text(encoding="utf-8-sig").strip()
    if not raw.startswith("{"):
        return raw or None, backend
    config = json.loads(raw)
    if not isinstance(config.get("server"), str) or config.get("backend") not in ("hip", "vulkan"):
        raise ValueError("Invalid saved server settings. Repeat setup --server ... --save.")
    return config["server"], config["backend"] if backend == "auto" else backend


def save(info):
    config = {"server": info["server"], "backend": info["device"]["backend"]}
    stream = NamedTemporaryFile(mode="w", dir=CONFIG.parent, delete=False, encoding="utf-8")
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(config, stream, ensure_ascii=False)
        temp.replace(CONFIG)
    finally:
        temp.unlink(missing_ok=True)


def setup(server=None, backend="auto"):
    info = host.probe()
    result = {
        "version": VERSION,
        "wheel_sha256": SHA,
        "platform": info,
        "ready": False,
        "framework": "llama.cpp",
        "external_llm": False,
    }
    try:
        server, backend = configured(server, backend)
        exe = host.find_server(server, backend)
        result["server"] = str(exe)
        devices = host.devices(exe)
        result["devices"] = devices[:4096]
        result["device"] = identity(info, devices, backend)
        result["ready"] = True
    except (OSError, RuntimeError, ValueError) as exc:
        result["reason"] = str(exc)
    return result


def local_model(value):
    p = Path(value).expanduser()
    if str(p).startswith(("//", "\\\\")) or p.suffix.lower() != ".gguf":
        raise ValueError("Specify one local .gguf file")
    if host.remote_drive(p.absolute()):
        raise ValueError("Specify a local GGUF file")
    p = gguf.parts(p)[0]
    with p.open("rb") as fp:
        if fp.read(4) != b"GGUF":
            raise ValueError("Invalid GGUF header")
    return p


def preset(value):
    if not isinstance(value, str):
        raise ValueError("Expected BATCH:UBATCH:FLASH string")
    b, u, fa = value.split(":")
    b, u = int(b), int(u)
    if not 32 <= u <= b <= 8192 or fa not in ("auto", "on", "off"):
        raise ValueError("Candidate must be BATCH:UBATCH:auto|on|off with 32 <= UBATCH <= BATCH <= 8192")
    return {"batch": b, "ubatch": u, "flash": fa}


def fingerprint(path):
    first = Path(path)
    if first.suffix.lower() == ".gguf":
        files = gguf.parts(first)
        if len(files) > 1:
            stats = [_stat(item) for item in files]
            return {"size": sum(part["size"] for part in stats), "parts": stats}
    return _stat(first)


def _stat(path):
    st = Path(path).stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


@dataclass(frozen=True)
class Workload:
    """Input limits are checked before any backend process starts."""

    backend: str = "auto"
    conc: int = 1
    isl: int = 512
    osl: int = 128
    max_hours: float = 0.25
    trials: int = 2
    candidates: list[str] | None = None


def _workload(options: Workload):
    if options.backend not in ("auto", "hip", "vulkan"):
        raise ValueError("Bad backend")
    for name, limit in (("conc", 4), ("isl", 262144), ("osl", 8192), ("trials", 4)):
        n = getattr(options, name)
        if type(n) is not int or not 1 <= n <= limit or (name == "osl" and n < 2):
            raise ValueError(f"Invalid {name} (max {limit}, min {'2' if name == 'osl' else '1'})")
    if type(options.max_hours) not in (float, int) or not 0 < options.max_hours <= 24:
        raise ValueError("max_hours must be positive and <= 24")
    candidates = options.candidates
    if candidates is not None and (not isinstance(candidates, list) or not 1 <= len(candidates) <= 4):
        raise ValueError("Specify one to four candidate configurations")
    presets = [preset(x) for x in [BASE, *(candidates or DEFAULTS[: options.trials])]]
    if any(p in presets[:i] for i, p in enumerate(presets)):
        raise ValueError("Duplicate configuration")
    return presets


def build(model, *, server=None, **options):
    work = Workload(**options)
    presets = _workload(work)
    p = local_model(model)
    fp = fingerprint(p)
    metadata = gguf.inspect_files(gguf.parts(p))
    if fp != fingerprint(p):
        raise ValueError("GGUF files changed during inspection")
    result = setup(server, work.backend)
    if not result["ready"]:
        raise ValueError(result["reason"])
    host.check_memory(result["platform"])
    free = result["platform"]["available_bytes"]
    # VGM can reserve separate physical pages. This is deliberately conservative.
    if free is None or free <= 4 * 1024**3:
        raise ValueError("Not enough free host RAM (4 GiB reserve), or memory probe unavailable")
    if shutil.disk_usage(ROOT).free < 100 * 1024**2:
        raise ValueError("Need at least 100 MiB free for session files")
    vram = re.search(r"([\d.]+) MiB free", result["device"]["name"])
    if vram and fp["size"] > float(vram[1]) * 1024**2:
        raise ValueError("Weights alone exceed the reported free GPU memory")
    # Vulkan may report device-local and shared heaps together. This runner
    # has no hybrid offload or child working-set cap, so be conservative.
    if result["device"]["backend"] == "vulkan" and fp["size"] > free - 4 * 1024**3:
        raise ValueError("Vulkan full offload exceeds the conservative host memory budget. Try HIP or a smaller GGUF.")
    # The same physical pages can appear in two counters. Never add the pools.
    result.update(
        model=str(p),
        model_stat=fp,
        gguf=metadata,
        server_stat=fingerprint(result["server"]),
        sessions=str(DATA),
        conc=work.conc,
        isl=work.isl,
        osl=work.osl,
        max_hours=work.max_hours,
        context_total=work.conc * max(512, math.ceil((work.isl + work.osl + 8) / 256) * 256),
        presets=presets,
        scope="Local synthetic completion, output consistency only. Memory fit pending runtime.",
        full_gpu_required=True,
        objective="output_throughput",
        accuracy_metric="exact_output_match",
        kv_type="f16",
        seed=42,
        cache_prompt=False,
    )
    result["commands"] = [[result["server"], *flags(result, x)] for x in presets]
    return result


def flags(plan, preset):
    return [
        "--model",
        plan["model"],
        "--device",
        plan["device"]["id"],
        "--gpu-layers",
        "999",
        "--parallel",
        str(plan["conc"]),
        "--ctx-size",
        str(plan["context_total"]),
        "--batch-size",
        str(preset["batch"]),
        "--ubatch-size",
        str(preset["ubatch"]),
        "--flash-attn",
        preset["flash"],
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--fit",
        "off",
        "--verbosity",
        "4",
        "--no-context-shift",
        "--no-webui",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
    ]
