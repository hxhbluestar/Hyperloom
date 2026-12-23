[CmdletBinding()]
param(
    [ValidateSet('Both','WorkBuddy','CodeBuddy')] [string]$Client = 'Both',
    [switch]$Uninstall,
    [switch]$Preview
)
$ErrorActionPreference = 'Stop'
$opts = @('--mode', 'both', '--client', $Client.ToLowerInvariant(), '--user-root', $HOME)
if ($Uninstall) { $opts += '--uninstall' }
if ($Preview) { $opts += '--preview' }
$entry = Join-Path $PSScriptRoot 'connect.py'
if (Get-Command py.exe -ErrorAction SilentlyContinue) {
    & py.exe -3.12 -B -I -X utf8 $entry @opts
} else {
    & python.exe -B -I -X utf8 $entry @opts
}
if ($LASTEXITCODE -ne 0) { throw 'MCP and skill registration failed. Check output above.' }
