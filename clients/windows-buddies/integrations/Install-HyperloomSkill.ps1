#requires -Version 5.1
<#
.SYNOPSIS
Install or remove only the matching local hyperloom-windows skill.
.DESCRIPTION
UserRoot is a home directory or project root, not a skills directory.
Re-run with the original parameters and -Uninstall to remove the exact copy.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [ValidateSet('Both', 'WorkBuddy', 'CodeBuddy')]
    [string] $Client = 'Both',
    [ValidateNotNullOrEmpty()]
    [string] $UserRoot = $HOME,
    [ValidateNotNullOrEmpty()]
    [string] $Launcher,
    [switch] $Uninstall
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not $PSBoundParameters.ContainsKey('Launcher')) {
    $Launcher = Join-Path $PSScriptRoot '..\hyperloom.ps1'
}

function Resolve-HyperloomLocalPath([string] $Path) {
    $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
    if ($full -notmatch '^[A-Za-z]:[\\/]' -or $full.Substring(2).Contains(':')) {
        throw "A local Windows path is required: $Path"
    }
    return [IO.Path]::GetFullPath($full)
}
$root = Resolve-HyperloomLocalPath $UserRoot
$opts = @('--mode', 'skills', '--client', $Client.ToLowerInvariant(),
          '--user-root', $root, '--launcher', (Resolve-HyperloomLocalPath $Launcher))
$action = 'Install matching Hyperloom skill'
if ($Uninstall) {
    $opts += '--uninstall'
    $action = 'Remove matching Hyperloom skill'
}
if (-not $PSCmdlet.ShouldProcess("$root ($Client)", $action)) {
    if (-not $WhatIfPreference) { return }
    $opts += '--preview'
}
$entry = Join-Path $PSScriptRoot '..\connect.py'
if (Get-Command py.exe -ErrorAction SilentlyContinue) {
    & py.exe -3.12 -B -I -X utf8 $entry @opts
} else {
    & python.exe -B -I -X utf8 $entry @opts
}
if ($LASTEXITCODE -ne 0) { throw 'Skill installation failed. Check output above.' }
