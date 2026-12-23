---
name: hyperloom-windows
description: Inspect local GGUF models, plan or run llama.cpp parameter tuning on a Windows AMD GPU, and compare baseline and candidate results with Hyperloom Windows. Use for local GGUF inference with HIP or Vulkan.
---

# Local tuning with Hyperloom Windows

Prefer the `hyperloom-windows` MCP server. Use `hyperloom_probe` to inspect the environment and `hyperloom_plan` to preview a workload. Once the user has authorized the model, GPU and budget, call `hyperloom_start` once with the same workload, returned `plan_id` and `execute=true`. Pass its `session_id` to `hyperloom_inspect` for progress and results. Use `hyperloom_list` to find past runs. Only call `hyperloom_cancel` when the user requests cancellation of a specific session.

Use the PowerShell fallback below when MCP is unavailable. Check for an existing session before retrying a launch. Set the launcher variable in each new terminal. If the file is missing, check the installation location instead of invoking a different executable.

```powershell
$hl = '__HYPERLOOM_PS1__'
& $hl setup --json
```

## Check and preview

1. For an environment check, report the device, backend, server path and missing prerequisites. Stop there.
2. Use the absolute local GGUF path selected by the user, or ask for it if unknown. For sharded models, use the first shard. Use the requested workload and budget. Quote paths as PowerShell string literals, doubling embedded single quotes. Avoid executing assembled command strings.

```powershell
$model = 'D:\Models\example.gguf'
& $hl check $model --json
& $hl run --model $model --backend auto --conc 1 --isl 512 --osl 128 --max-hours 0.25 --dry-run
```

3. Check the exit code after each command. Report errors before proceeding. An explicit trusted server can be selected with `--server 'D:\llama.cpp\llama-server.exe'`. Choose `auto`, `hip` or `vulkan` and record the resolved backend.
4. Explain the model, device, concurrency, token counts, budget and output directory. This example uses one request at a time, 512 input tokens, 128 output tokens and 15 minutes. A preview provides no performance evidence.

## Run and review

Once the user has authorized the local run, remove `--dry-run` from the approved command. Reuse existing authorization within scope. The run starts a private llama-server and uses GPU resources. Preserve other processes and shared services. Never upload models or print secrets.

Use the session ID from the launch or an existing session.

```powershell
$session = 'MB-20260101T000000Z-01234567' # Replace with the actual ID
& $hl inspect $session --json
```

Report measured results, baseline, candidates, successful requests, failures and the report path. Distinguish time to first token, decode rate and complete-batch throughput. Identify any truncation, workload drift, fallback or unverified quality. Keep the existing configuration when evidence is inconclusive.
