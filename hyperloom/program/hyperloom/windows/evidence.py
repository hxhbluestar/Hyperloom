# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Validate what llama.cpp loaded, including clamped and auto-resolved settings."""

import re


_OFF = "off"


def _buffers(text, kind):
    pattern = rf"^\s*\w+:\s+(\S+)\s+{kind} buffer size\s*=\s*([\d.]+)\s+MiB"
    return {name.lower() for name, size in re.findall(pattern, text, re.I | re.M) if float(size) > 0}


def _check_device(text, device, kv_type):
    selected = re.findall(r"^\s*\w+:\s+using device (\S+)(.*)$", text, re.I | re.M)
    wanted = {device["id"].lower()}
    if {name.lower() for name, _ in selected} != wanted:
        raise RuntimeError("Cannot verify the selected model device")
    if any(not re.search(r"\b" + re.escape(device["gpu"]) + r"\b", label, re.I) for _, label in selected):
        raise RuntimeError("Loaded GPU model does not match the detected GPU")
    # A fully offloaded llama.cpp model can retain CPU-mapped token embeddings.
    allowed_host = {"cpu_mapped", "cpu"}
    if device["id"].lower().startswith(("rocm", "hip")):
        allowed_host.update({"rocm_host", "hip_host"})
    if _buffers(text, "model") - allowed_host != wanted:
        raise RuntimeError("Model buffers do not match the selected GPU")
    if _buffers(text, "KV") != wanted:
        raise RuntimeError("KV buffers do not match the selected GPU")
    for component in ("K", "V"):
        formats = re.findall(rf"^\s*llama_kv_cache\w*:.*?\b{component}\s*\((\w+)\)", text, re.I | re.M)
        if {value.lower() for value in formats} != {kv_type}:
            raise RuntimeError(f"Unverified or unexpected {component} cache type")


def _flash(text, reported, requested):
    values = {"on": "on", "enabled": "on", "1": "on", _OFF: _OFF, "disabled": _OFF, "0": _OFF}
    if reported == "auto":
        resolved = re.findall(r"Flash Attention was auto, set to (\w+)", text, re.I)
        if len(set(resolved)) != 1:
            raise RuntimeError("Could not resolve automatic Flash Attention")
        reported = resolved[0].lower()
    actual = values.get(reported)
    if not actual or requested not in ("auto", actual):
        raise RuntimeError("Unexpected Flash Attention configuration")
    return actual


def _setting(text, name):
    values = re.findall(rf"^\s*llama_context:\s+{name}\s*=\s*(\S+)", text, re.I | re.M)
    if len(set(values)) != 1:
        raise RuntimeError(f"Missing or inconsistent effective {name}")
    return values[0].lower()


def _context(text, plan, recipe):
    # llama.cpp limits the logical batch to the context and the physical batch to that logical batch.
    context = plan["context_total"]
    batch = min(recipe["batch"], context)
    expected = {
        "n_ctx": context,
        "n_seq_max": plan["conc"],
        "n_ctx_seq": context // plan["conc"],
        "n_batch": batch,
        "n_ubatch": min(recipe["ubatch"], batch),
    }
    for name, value in expected.items():
        if _setting(text, name) != str(value):
            raise RuntimeError(f"Unexpected effective {name}, expected {value}")
    expected["flash_attn"] = _flash(text, _setting(text, "flash_attn"), recipe["flash"])
    return expected


def loaded(text, plan, recipe):
    """Return only resolved runtime settings so two equivalent recipes compare equal."""
    # b13642 prepends a clock and severity even when logging to a file.
    text = re.sub(r"(?m)^[ \t]*\d+\.\d{2}\.\d{3}\.\d{3} [DIWE] +", "", text)
    layers = re.findall(r"^\s*load_tensors:\s+offloaded\s+(\d+)/(\d+)\s+layers to GPU", text, re.I | re.M)
    if len(set(layers)) != 1 or int(layers[0][0]) <= 0 or layers[0][0] != layers[0][1]:
        raise RuntimeError("Full GPU layer offload not confirmed")
    device = plan["device"]["id"]
    _check_device(text, plan["device"], plan["kv_type"])
    return {
        "model_buffers": sorted(_buffers(text, "model")),
        **_context(text, plan, recipe),
        "device": device,
        "layers": list(layers[0]),
        "kv_type": plan["kv_type"],
    }
