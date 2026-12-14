param(
    [switch]$Demo,
    [string]$PythonExe = "",
    [int]$RealFrames = 20,
    [int]$CompareFrames = 100,
    [int]$Workers = 2,
    [switch]$Rx4,
    [int]$NoiseWindows = 50000
)
$ErrorActionPreference = 'Stop'
if (-not $PythonExe) {
    $framework = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\selected-framework'
    if (Test-Path -LiteralPath $framework) {
        $candidate = Join-Path (Get-Content -LiteralPath $framework -TotalCount 1) 'dependencies\python\python.exe'
        if (Test-Path -LiteralPath $candidate) { $PythonExe = $candidate }
    }
    if (-not $PythonExe) { $PythonExe = (Get-Command python -CommandType Application | Select-Object -First 1).Source }
}
function Invoke-AisPython {
    & $PythonExe @args
    if ($LASTEXITCODE -ne 0) { throw "Python failed (exit code $LASTEXITCODE)" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Demo) {
        Invoke-AisPython main_ais.py --demo
        Invoke-AisPython main_experiment.py --demo
        Invoke-AisPython make_trellis_demo.py runs
        Write-Output "Demo files: $PSScriptRoot\runs"
        return
    }
    Invoke-AisPython -m unittest discover -s tests -v
    if ($Rx4) {
        Invoke-AisPython main_rx4.py --frames $CompareFrames --noise $NoiseWindows --workers $Workers --out runs/rx4
        Invoke-AisPython main_ais.py --frames $RealFrames --seed 67301 --workers $Workers --out runs/rx4
        Invoke-AisPython bench_rx4.py runs/rx4
        Invoke-AisPython make_rx4_report.py runs/rx4
        Write-Output "Report: $PSScriptRoot\runs\rx4\report.html"
        return
    }
    Invoke-AisPython main_ais.py --frames $RealFrames --workers $Workers
    Invoke-AisPython main_experiment.py --frames $CompareFrames --workers $Workers
    Invoke-AisPython make_report.py runs
    Write-Output "Report: $PSScriptRoot\runs\report.html"
} finally {
    Pop-Location
}
