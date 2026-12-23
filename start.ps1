# SPDX-License-Identifier: MIT
# 1-command Windows PowerShell launcher for APEX-FMM (0% Docker: status|verify|bench|ablation).
param(
  [Parameter(Position = 0)]
  [string]$Command = "verify",
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]]$Rest
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path "$Root\.venv")) {
  uv venv --python 3.12 "$Root\.venv"
  uv pip install --python "$Root\.venv\Scripts\python.exe" maturin numpy torch sympy pytest
  $env:VIRTUAL_ENV = "$Root\.venv"
  & "$Root\.venv\Scripts\maturin.exe" develop --release
}

& "$Root\.venv\Scripts\apex-fmm.exe" $Command @Rest
exit $LASTEXITCODE
