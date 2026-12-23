# Local skills for WorkBuddy and CodeBuddy

Prepare Python 3.12 and the `py` launcher, and keep `connect.py` beside `hyperloom.ps1`. Open Windows PowerShell 5.1 or PowerShell 7 in the client directory. This installer only writes a skill with the absolute path of the local launcher. It leaves MCP settings unchanged and never starts inference or reads API keys.

```powershell
& .\integrations\Install-HyperloomSkill.ps1 -WhatIf
& .\integrations\Install-HyperloomSkill.ps1 -Verbose
```

| Client | Default path | Activate |
| --- | --- | --- |
| WorkBuddy | `~\.workbuddy\skills\hyperloom-windows\SKILL.md` | Check installed skills, enable the skill and start a new chat. |
| CodeBuddy Code | `~\.codebuddy\skills\hyperloom-windows\SKILL.md` | Use `/hyperloom-windows` or name the skill in a new chat. |

Try asking the client to run only setup, list available backends and report missing prerequisites. For a preview, ask it to check `D:\Models\example.gguf` with concurrency 1, 512 input tokens, 128 output tokens and a 15-minute budget using only a dry run. Replace the model path. Verify client loading separately from installation.

## Custom paths and removal

- Use `-Client WorkBuddy` or `-Client CodeBuddy` for one client. The default is `Both`.
- Set `-UserRoot` to the parent of `.workbuddy` or `.codebuddy`. For a project skill, use the CodeBuddy IDE project root. Keep generated files with local paths out of shared repositories.
- Set `-Launcher` to a trusted `hyperloom.ps1`. The default is the launcher above the installer directory. The template needs its placeholder replaced by the installer.
- Repeated installs skip matching files and preserve conflicting edits. Before upgrading or moving, use the original installer and arguments with `-Uninstall`. Removal preserves unrelated files and removes the dedicated directory only when empty.

```powershell
# Install in a single CodeBuddy workspace
& .\integrations\Install-HyperloomSkill.ps1 -Client CodeBuddy -UserRoot 'D:\MyProject' -Launcher 'C:\Hyperloom-Windows\hyperloom.ps1'

# Remove both default user-level skills
& .\integrations\Install-HyperloomSkill.ps1 -Uninstall
```

Consult the [CodeBuddy Code skills guide](https://www.codebuddy.cn/docs/cli/skills), [CodeBuddy IDE guide](https://www.codebuddy.ai/docs/ide/Features/Skills) and [WorkBuddy skills guide](https://wb.tencentbuddy.com/docs/workbuddy/From-Beginner-to-Expert-Guide/Function-Description/Skills-Market).
