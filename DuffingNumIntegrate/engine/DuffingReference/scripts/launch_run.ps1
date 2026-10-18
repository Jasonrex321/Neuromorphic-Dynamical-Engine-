param(
    [ValidateSet('all','export')][string]$Command = 'all',
    [Parameter(Mandatory=$true)][string]$JobPath,
    [string]$CachePath,
    [string]$FromPath,
    [string]$ResumePath,
    [Parameter(Mandatory=$true)][string]$JuliaPath,
    [Parameter(Mandatory=$true)][string]$PythonPath
)
$ErrorActionPreference = 'Stop'
$projectPath = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$workspacePath = Split-Path -Parent (Split-Path -Parent $projectPath)
$jobDirectory = [IO.Path]::GetFullPath($JobPath)
if (Test-Path -LiteralPath $jobDirectory) { throw 'Job directory already exists' }
if (-not (Test-Path -LiteralPath $JuliaPath) -or -not (Test-Path -LiteralPath $PythonPath)) { throw 'Explicit runtime not found' }
New-Item -ItemType Directory -Path $jobDirectory | Out-Null
$env:JULIA_DEPOT_PATH = Join-Path $workspacePath 'tmp\duffing-julia-depot'
$env:JULIA_PKG_PRECOMPILE_AUTO = '0'
$env:JULIA_NUM_PRECOMPILE_TASKS = '2'
$env:DUFFING_PYTHON = $PythonPath
$arguments = @('--startup-file=no','--compiled-modules=existing','--threads=1',
    '--math-mode=ieee','--check-bounds=yes', ('--project="' + $projectPath + '"'),
    ('"' + (Join-Path $PSScriptRoot 'duffing.jl') + '"'),$Command,
    '--config',('"' + (Join-Path $projectPath 'config\training-pilot.toml') + '"'),
    '--output',('"' + $jobDirectory + '"'))
if ($CachePath) { $arguments += @('--cache',('"' + [IO.Path]::GetFullPath($CachePath) + '"')) }
if ($FromPath) { $arguments += @('--from',('"' + [IO.Path]::GetFullPath($FromPath) + '"')) }
if ($ResumePath) { $arguments += @('--resume',('"' + [IO.Path]::GetFullPath($ResumePath) + '"')) }
$stdoutPath = Join-Path $jobDirectory 'stdout.log'
$stderrPath = Join-Path $jobDirectory 'stderr.log'
$process = Start-Process -FilePath $JuliaPath -ArgumentList $arguments -WorkingDirectory (Split-Path -Parent $projectPath) `
    -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru
$record = [ordered]@{ pid=$process.Id; started_at=$process.StartTime.ToUniversalTime().ToString('o');
    command=$Command; julia=$JuliaPath; python=$PythonPath; arguments=$arguments;
    stdout=$stdoutPath; stderr=$stderrPath; policy='Confirm the PID/start time or terminal artifacts; a stale job file is not proof of a live job.' }
$record | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $jobDirectory 'job.json') -Encoding utf8
$record | ConvertTo-Json -Depth 4
