param([switch]$CheckOnly,[switch]$SetupPython,[switch]$SetupJulia)
$ErrorActionPreference='Stop'
$appRoot=[IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$configurationPath=Join-Path $appRoot 'settings.local.json'
$configuration=if(Test-Path -LiteralPath $configurationPath){Get-Content -LiteralPath $configurationPath -Raw | ConvertFrom-Json}else{$null}
$candidates=@()
if($configuration -and $configuration.python){$candidates+= $configuration.python}
$candidates+=@((Join-Path $env:USERPROFILE 'anaconda3\python.exe'),(Join-Path $env:USERPROFILE 'miniconda3\python.exe'))
$pythonCommand=Get-Command python.exe -ErrorAction SilentlyContinue
if($pythonCommand){$candidates+=$pythonCommand.Source}
$localPython=Join-Path $env:LOCALAPPDATA 'Programs\Python'
if(Test-Path -LiteralPath $localPython){$candidates+=@(Get-ChildItem -LiteralPath $localPython -Filter python.exe -Recurse | Select-Object -ExpandProperty FullName)}
$pythonPath=$null
foreach($candidate in ($candidates | Select-Object -Unique)){
    if(-not $candidate -or -not (Test-Path -LiteralPath $candidate)){continue}
    if($candidate -like '*\WindowsApps\*'){continue}
    & $candidate -c 'import sys,tkinter; assert sys.version_info >= (3,11)' 2>$null
    if($LASTEXITCODE -eq 0){$pythonPath=$candidate;break}
}
if(-not $pythonPath){
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show('Python 3.11 or newer with Tk was not found. Open READ ME FIRST.html and follow the Setup section. No Julia installation is needed to use existing data.','Python setup needed') | Out-Null
    exit 1
}
if($CheckOnly){
    & $pythonPath (Join-Path $appRoot 'app\desktop.py') --check
    exit $LASTEXITCODE
}
if($SetupPython){
    & $pythonPath -m pip install -r (Join-Path $appRoot 'engine\DuffingReference\requirements-readback.txt')
    exit $LASTEXITCODE
}
if($SetupJulia){
    $juliaPath=$null
    if($configuration -and $configuration.julia -and (Test-Path -LiteralPath $configuration.julia)){$juliaPath=$configuration.julia}
    $juliaDirectory=Join-Path $env:USERPROFILE '.julia\juliaup'
    if(-not $juliaPath -and (Test-Path -LiteralPath $juliaDirectory)){
        $juliaPath=Get-ChildItem -LiteralPath $juliaDirectory -Filter 'julia-1.12.6*' -Directory | ForEach-Object {Join-Path $_.FullName 'bin\julia.exe'} | Where-Object {Test-Path -LiteralPath $_} | Select-Object -First 1
    }
    if(-not $juliaPath){throw 'Julia 1.12.6 is required only for regeneration. See the beginner guide.'}
    $env:JULIA_DEPOT_PATH=Join-Path $appRoot 'cache\julia-packages'
    $env:JULIA_PKG_PRECOMPILE_AUTO='0'
    $env:JULIA_NUM_PRECOMPILE_TASKS='2'
    & $juliaPath --startup-file=no (('--project=' + (Join-Path $appRoot 'engine\DuffingReference'))) -e 'using Pkg; Pkg.instantiate()'
    exit $LASTEXITCODE
}
$pythonWindowless=Join-Path (Split-Path -Parent $pythonPath) 'pythonw.exe'
if(-not (Test-Path -LiteralPath $pythonWindowless)){$pythonWindowless=$pythonPath}
$arguments=@(('"'+(Join-Path $appRoot 'app\desktop.py')+'"'))
Start-Process -FilePath $pythonWindowless -ArgumentList $arguments -WorkingDirectory $appRoot -WindowStyle Hidden | Out-Null
