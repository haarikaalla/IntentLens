# One-command reproduction (Windows PowerShell). Run from paper/springer:  ./reproduce.ps1
# Requires Python >= 3.10 on PATH (or set $env:PYTHON) and, for the PDF, tectonic on PATH or ../../../tools.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
& $py -m pip install -q -e "$here/../../software/askwhen[test]" matplotlib
& $py -m pytest -q "$here/../../software/askwhen/tests" | Tee-Object "$here/analysis/logs/pytest.log"
Push-Location "$here/analysis"
& $py run_analysis.py *> logs/run_analysis.log
Pop-Location
$tect = (Get-Command tectonic -ErrorAction SilentlyContinue).Source
if (-not $tect) { $tect = Join-Path $here "../../../tools/tectonic.exe" }
if (Test-Path $tect) { Push-Location $here; & $tect intentlens_springer.tex *> analysis/logs/latex.log; Pop-Location }
Write-Host "Done: figures/, tables/, results/numbers.tex, results/analysis_results.json, intentlens_springer.pdf"
