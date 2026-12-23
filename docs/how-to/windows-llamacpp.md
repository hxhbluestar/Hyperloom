---
myst:
    html_meta:
        "description": "Check a local Windows llama.cpp build and GGUF workload for an experimental Ryzen AI Max single-GPU session."
        "keywords": "Hyperloom, Windows, GGUF, llama.cpp, Ryzen AI Max"
---

<!--
SPDX-FileCopyrightText: 2026 Hyperloom contributors
SPDX-License-Identifier: MIT
-->

# Check a prebuilt llama.cpp server on Windows

The experimental `hyperloom windows` command targets one local GPU on a Ryzen AI Max+ 395
or 495, including PRO variants. It checks the reported CPU and GPU together. The expected
pairs are 395 with Radeon 8060S and 495 with Radeon 8065S. Hardware detection alone does
not establish model or driver compatibility. The integrated 495 path has fixture coverage and awaits
hardware validation.

Use a 64-bit Python installation and a trusted Windows x64 llama.cpp build with its matching
runtime libraries. These commands use the source checkout and a local GGUF.
They do not install a driver or fetch a model. Open PowerShell at the repository root.

```powershell
$env:PYTHONPATH = 'hyperloom/program;hyperloom/libs;hyperloom/tools/bench-config-mgr'
$server = 'D:\llama.cpp\llama-server.exe'
$model = 'D:\models\example.gguf'
py -3.12 -m hyperloom windows setup --server $server --backend hip --save
py -3.12 -m hyperloom windows check $model --conc 1 --isl 128 --osl 16 --json
```

Setup runs the specified executable with `--list-devices`. Only pass a server and libraries
you trust. Use `--backend hip` or `--backend vulkan` to disambiguate a multi-backend build.
A successful `--save` records the executable and selected backend under
`~/.hyperloom/windows/server.json`. Omit `--save` and supply `--server` on each command to
avoid persisting that choice. Check the reported device and the planned server arguments.
Checking the file header and memory limits cannot prove the model will load.

## Preview and run a bounded search

```powershell
$work = @('--model', $model, '--conc', '1', '--isl', '128', '--osl', '16', '--trials', '1', '--max-hours', '0.10')
py -3.12 -m hyperloom windows run @work --dry-run
```

Check the commands and device before starting. Only on an idle GPU reserved for this
workload, remove `--dry-run` to allow inference. A session launches local servers on
loopback and writes under `~/.hyperloom/windows/sessions`. Use a second PowerShell window
with the same import path to inspect a session or request cancellation.

```powershell
py -3.12 -m hyperloom windows list --json
$id = Read-Host 'Session ID'
py -3.12 -m hyperloom windows inspect $id
# To stop this session while it is running
py -3.12 -m hyperloom windows cancel $id
```

The search varies batch size, microbatch size and Flash Attention. It requires full layer
offload and checks the effective settings and exact synthetic output. Identical effective
settings are skipped. Inspect `MB-reports/MB-report.json` for trial details. Only a completed
session with a non-null `chosen` reports a confirmed improvement on this workload.
Synthetic agreement cannot establish task quality. No Linux sandbox or model-editing agent
is involved.

## Check sharded models and memory

For standard GGUF v2/v3 shards, pass the first file, for example
`D:\models\model-00001-of-00004.gguf`. Keep all shards in one local directory without
links. The first part can contain only metadata. Preflight checks the shard indices,
architecture, tensor counts, names, layout and byte ranges. It totals all file sizes and
checks each size and last-write time again during a session. This detects common changes.
Use independent checksums when establishing the provenance of model weights.

On integrated graphics, reported free device memory may include shared memory.
The Windows runner checks physical and commit headroom separately. It reserves 4 GiB of
available host memory at preflight. For Vulkan it also requires the weights to fit in
the remaining host budget, as this path requires full layer offload. Loading can still
fail due to cache, scratch buffers or driver allocations. During execution the runner
stops its own job if available physical memory falls below the smaller of 3 GiB or
one sixteenth of visible RAM, or remaining commit falls below 1 GiB. Cleanup may take
up to 45 seconds after termination is requested.

Full layer offload can coexist with CPU, mapped or pinned model buffers. The runner
reports the buffer locations and requires the target device for both weights and KV.
A separate Radeon 8065S prototype completed a short HIP test with four shards and a
metadata-only first part. Its Vulkan full-offload attempt failed despite a large free
memory reading. Hybrid Vulkan offload with a hard working-set cap is outside this runner.
The prototype results do not establish performance or compatibility of the integrated
command. Repeat validation on the target machine.
