# Hyperloom Windows for WorkBuddy and CodeBuddy

This experimental client tunes llama.cpp batch size, microbatch size and Flash Attention for a local GGUF on a single AMD GPU. It uses Hyperloom 1.3.0 budget and decision rules with local request metrics. Its CLI and MCP server are specific to Windows. The upstream Linux CLI, multi-agent search, containers and kernel optimizers remain separate.

This client lives on a separate fork branch. To check out only the client files in PowerShell, run the following commands from a new directory.

```powershell
git clone --branch clients/windows-buddies --single-branch --sparse https://github.com/hxhbluestar/Hyperloom.git Hyperloom-Buddies
if ($LASTEXITCODE) { throw 'Clone failed' }
Set-Location -LiteralPath .\Hyperloom-Buddies
git sparse-checkout set clients/windows-buddies
if ($LASTEXITCODE) { throw 'Sparse checkout failed' }
Set-Location -LiteralPath .\clients\windows-buddies
```

If you already have a client registered from another directory, use its original installer to preview removal before switching. Preserve your session history. Never overwrite a locally modified skill.

## Prepare the client

Use Windows x64, Python 3.12 x64 with the `py` launcher, an AMD driver, a trusted x64 Windows llama.cpp distribution with matching HIP or Vulkan DLLs and a local GGUF model. Open PowerShell in `clients/windows-buddies`. Run all commands from this directory so Python selects the client entry point.

This source tree excludes the wheel. Download it once, or copy the exact file to `vendor` from a trusted offline source. Always verify the SHA-256 before use.

```powershell
py -3.12 -m pip download --no-deps --only-binary=:all: --dest vendor hyperloom-inference-optimizer==1.3.0
if ($LASTEXITCODE -ne 0) { throw 'Wheel download failed' }
$wheel = '.\vendor\hyperloom_inference_optimizer-1.3.0-py3-none-any.whl'
$expected = 'fe1f0d703126f20e9f679793b57635ab0486e8c6fba46a302ced20e637c05b15'
if ((Get-FileHash -LiteralPath $wheel -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expected) { throw 'Wheel SHA256 mismatch' }
py -3.12 -m hyperloom --help
py -3.12 -m hyperloom setup --server 'D:\llama.cpp\llama-server.exe' --save
```

The client reads the wheel directly. Local testing uses synthetic input and requires no model API key. Keep downloaded binaries, models, `server-path.txt`, backups and `sessions` out of commits.

Replace the example paths. Check `ready` and `device`. The client pairs Ryzen AI Max+ 395 with Radeon 8060S and 495 with 8065S, including PRO variants. Validate each machine separately. Setup enumerates devices and saves the executable and selected backend in `server-path.txt` on success with `--save`. Older path-only settings still work. If multiple devices match, select `--backend hip` or `--backend vulkan`. On failure, check `reason` and run `& 'D:\llama.cpp\llama-server.exe' --list-devices`.

## Preview and run

Use a single GGUF or the first shard, such as `model-00001-of-00004.gguf`, with all shards in the same directory. The first shard can contain metadata only. Preflight checks GGUF v2/v3 fields, shard order, tensor names and byte ranges. It totals shard sizes and rechecks size and modification times during the run. Verify each shard's SHA-256 separately for content integrity.

Full GPU layer offload is required. Vulkan can report shared RAM as available GPU memory. Preflight reserves 4 GiB of host RAM and requires Vulkan weights to fit the remaining budget. The watchdog stops the job when free physical RAM falls below the smaller of 3 GiB and one sixteenth of visible RAM, or commit headroom falls below 1 GiB. Check HIP library dependencies and KV cache headroom. Only an actual run confirms model fit.

```powershell
$model = 'D:\Models\example.gguf'
py -3.12 -m hyperloom check $model --json
$workload = @('--model', $model, '--conc', '1', '--isl', '512', '--osl', '128', '--max-hours', '0.25')
py -3.12 -m hyperloom run @workload --dry-run
```

This example uses one concurrent request, 512 input tokens, 128 output tokens and a 15-minute budget. Once the GPU is idle and allocated, start the foreground run. Each trial starts a private loopback server. If memory runs short, reduce input length or concurrency or use a smaller model and preview again.

```powershell
py -3.12 -m hyperloom run @workload
```

From another terminal in this directory, run `py -3.12 -m hyperloom list`. Substitute the returned ID into `py -3.12 -m hyperloom inspect SESSION_ID` or `py -3.12 -m hyperloom cancel SESSION_ID`. Cancellation can interrupt stalled requests. Driver cleanup can take up to 45 seconds.

## Connect the desktop clients

For one client, append `-Client WorkBuddy` or `-Client CodeBuddy` to both commands. Review the preview before applying. The installer writes the skill and stdio MCP entry in the current user's `.workbuddy` and `.codebuddy` directories and backs up changed MCP configurations.

```powershell
.\Connect-Buddies.ps1 -Preview
.\Connect-Buddies.ps1
```

Reinstalling preserves the client's on/off setting. Enable the server in the client before verification. You can uninstall a matching entry in either state. If the command, arguments or environment differ, the installer leaves the entry untouched.

1. In WorkBuddy, enable `hyperloom-windows` under installed skills. In custom connectors, review the Python executable and `start.py mcp` path, approve the initial connection and verify all six tools. Reopen the client if the list has not refreshed.
2. In CodeBuddy Code, run `codebuddy mcp get hyperloom-windows` and look for `Connected`. In the IDE, inspect MCP settings. See the [CLI guide](https://www.codebuddy.cn/docs/cli/mcp) and [IDE guide](https://www.codebuddy.cn/docs/ide/User-guide/MCP).
3. Run the check below. Optionally select `--client workbuddy` or `--client codebuddy`, use `--model $model` to preview a plan, or pass `--session SESSION_ID` to inspect a report. This starts a separate local MCP process to verify the skill, tool catalog, device and session list. It does not run inference or confirm client approval.

```powershell
py -3.12 -I -B -X utf8 .\verify_buddies.py
```

Try this in a fresh conversation.

> Use hyperloom-windows to call hyperloom_probe and then hyperloom_plan for D:\Models\example.gguf. Use concurrency 1, 512 input tokens, 128 output tokens and a 15-minute budget. Preview only.

After reviewing the plan, request execution with the same settings. Use `hyperloom_inspect` with the returned session ID. Before moving or upgrading, run `.\Connect-Buddies.ps1 -Uninstall` from the original directory. See the [skill-only guide](integrations/README.md).

## Review results

Open `sessions\SESSION_ID\MB-reports\MB-report.md` or its JSON counterpart. Per-round logs live in `MB-logs`. Check completion and successful request counts before comparing TTFT, TPOT, server prefill and decode. Request throughput and output throughput use the whole batch's elapsed time.

By default, the client measures three baselines and two candidates. It ranks output tokens per second, checks consistency and retests the leading configuration. A null `chosen` means no candidate qualified. Synthetic checks only compare output with the baseline. Evaluate application quality and long contexts separately.

To run offline fixture tests after verifying the wheel, use `py -3.12 -B -m unittest discover -s tests -v`.
