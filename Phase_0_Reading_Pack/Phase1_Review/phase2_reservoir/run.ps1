
param(
    [Parameter(Mandatory)]
    [ValidateSet('reference', 'archive-check', 'generate', 'verify', 'fit', 'score')]
    [string]$Stage,
    [string]$Run = (Join-Path $PSScriptRoot 'runs\primary'),
    [ValidateSet('0.30', '0.35')][string]$Amplitude = '0.30',
    [string]$TrainingRun,
    [string]$JuliaPath,
    [string]$ReferenceMkl,
    [string]$WolframKernel
)
$ErrorActionPreference = 'Stop'
$Run = [IO.Path]::GetFullPath($Run)
if ($Stage -eq 'verify') {
    if (!$WolframKernel) {
        $WolframKernel = Join-Path $env:ProgramFiles 'Wolfram Research\Wolfram\15.0\WolframKernel.exe'
    }
    if (!(Test-Path -LiteralPath (Join-Path $Run 'dataset.json'))) {
        throw "Generate the dataset first."
    }
    & $WolframKernel -script (Join-Path $PSScriptRoot 'verify.wl') $Run
    if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath (Join-Path $Run 'verification.json'))) {
        throw "Mathematica verification did not produce its certificate."
    }
    exit 0
}
if (!$JuliaPath) {
    $JuliaPath = Get-ChildItem -LiteralPath "$env:USERPROFILE\.julia\juliaup" -Directory -Filter 'julia-1.12.6*' |
        ForEach-Object { Join-Path $_.FullName 'bin\julia.exe' } |
        Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (!$JuliaPath) { throw 'Supply the Julia 1.12.6 executable with -JuliaPath.' }
if (!$env:JULIA_DEPOT_PATH) { $env:JULIA_DEPOT_PATH = Join-Path $PSScriptRoot '.depot' }
$env:OPENBLAS_NUM_THREADS = '1'
if ($Stage -eq 'reference') {
    if (!$ReferenceMkl) { $ReferenceMkl = $env:DUFFING_REFERENCE_MKL }
    if (!$ReferenceMkl) {
        $ReferenceMkl = Join-Path $env:USERPROFILE 'anaconda3\Library\bin\mkl_rt.2.dll'
    }
    if (!(Test-Path -LiteralPath $ReferenceMkl -PathType Leaf)) {
        throw 'Supply the MKL runtime used for reference capture with -ReferenceMkl.'
    }
    $env:DUFFING_REFERENCE_MKL = [IO.Path]::GetFullPath($ReferenceMkl)
    $env:Path = (Split-Path -Parent $env:DUFFING_REFERENCE_MKL) + ';' + $env:Path
    $env:MKL_NUM_THREADS = '1'
}
$flags = @('--startup-file=no', '--threads=1', '--math-mode=ieee', '--compiled-modules=existing')
if ($Stage -eq 'generate') {
    $solver = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..\DuffingNumIntegrate\engine\DuffingReference'))
    & $JuliaPath @flags "--project=$solver" (Join-Path $PSScriptRoot 'data.jl') $Run $Amplitude
} else {
    $arguments = @($Stage, $Run)
    if ($TrainingRun) { $arguments += [IO.Path]::GetFullPath($TrainingRun) }
    & $JuliaPath @flags "--project=$PSScriptRoot" (Join-Path $PSScriptRoot 'benchmark.jl') @arguments
}
exit $LASTEXITCODE

