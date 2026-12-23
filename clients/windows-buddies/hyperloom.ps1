$ErrorActionPreference = 'Stop'
$entry = Join-Path $PSScriptRoot 'start.py'
if (Get-Command py.exe -ErrorAction SilentlyContinue) {
    & py.exe -3.12 -I -B -X utf8 $entry @args
} else {
    & python.exe -I -B -X utf8 $entry @args
}
exit $LASTEXITCODE
