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
not establish model or driver compatibility. The 495 path has fixture coverage and awaits
hardware validation.

Use a 64-bit Python installation and a trusted Windows x64 llama.cpp build with its matching
runtime libraries. These commands use the source checkout and a local single-file GGUF.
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
