param([string]$ModelZip = "$HOME\Downloads\best_model.zip")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python install_r05_weights.py $ModelZip
if ($LASTEXITCODE -ne 0) { throw "R05 weights installation failed" }
python -m pip install -r requirements-inference.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
python -u refresh_r05.py
if ($LASTEXITCODE -ne 0) { throw "R05 refresh failed" }
python -m streamlit run opinion_monitor/app.py
