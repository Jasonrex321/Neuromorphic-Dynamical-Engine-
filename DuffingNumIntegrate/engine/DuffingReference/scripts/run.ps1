param(
    [ValidateSet('setup', 'test', 'qualify', 'import-cache', 'pilot', 'all', 'export')]
    [string]$Command = 'test',
    [string]$JuliaPath,
    [string]$ConfigPath,
    [string]$OutputPath,
    [string]$CaseId,
    [string]$CachePath,
    [string]$FromPath,
    [string]$ResumePath,
    [string]$DepotPath
)
$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
if (-not $JuliaPath) {
    $onPath = Get-Command julia -ErrorAction SilentlyContinue
    if ($onPath) { $JuliaPath = $onPath.Source }
    else {
        $juliaupRoot = Join-Path $env:USERPROFILE '.julia\juliaup'
        $runtimeCandidate = Get-ChildItem -LiteralPath $juliaupRoot -Directory -Filter 'julia-1.12.*' -ErrorAction SilentlyContinue |
            Sort-Object { [version](($_.Name -split '\+')[0] -replace '^julia-', '') } -Descending |
            Select-Object -First 1
        if ($runtimeCandidate) { $JuliaPath = Join-Path $runtimeCandidate.FullName 'bin\julia.exe' }
    }
}
if (-not $JuliaPath -or -not (Test-Path -LiteralPath $JuliaPath)) {
    throw 'Julia 1.12.x was not found. Supply -JuliaPath with its executable path.'
}
if (-not $DepotPath) {
    $workspaceRoot = Split-Path -Parent (Split-Path -Parent $projectRoot)
    $DepotPath = Join-Path $workspaceRoot 'tmp\duffing-julia-depot'
}
$env:JULIA_DEPOT_PATH = [System.IO.Path]::GetFullPath($DepotPath)
$env:JULIA_PKG_PRECOMPILE_AUTO = '0'
$env:JULIA_NUM_PRECOMPILE_TASKS = '2'
$juliaArguments = @('--startup-file=no', '--compiled-modules=existing', '--threads=1',
    '--math-mode=ieee', '--check-bounds=yes', "--project=$projectRoot")
if ($Command -eq 'setup') {
    $juliaArguments += @('-e', 'using Pkg; Pkg.instantiate()')
}
else {
    $juliaArguments += @((Join-Path $PSScriptRoot 'duffing.jl'), $Command)
    if ($ConfigPath) { $juliaArguments += @('--config', [System.IO.Path]::GetFullPath($ConfigPath)) }
    if ($OutputPath) { $juliaArguments += @('--output', [System.IO.Path]::GetFullPath($OutputPath)) }
    if ($CaseId) { $juliaArguments += @('--case', $CaseId) }
    if ($CachePath) { $juliaArguments += @('--cache', [System.IO.Path]::GetFullPath($CachePath)) }
    if ($FromPath) { $juliaArguments += @('--from', [System.IO.Path]::GetFullPath($FromPath)) }
    if ($ResumePath) { $juliaArguments += @('--resume', [System.IO.Path]::GetFullPath($ResumePath)) }
}
& $JuliaPath @juliaArguments
exit $LASTEXITCODE
