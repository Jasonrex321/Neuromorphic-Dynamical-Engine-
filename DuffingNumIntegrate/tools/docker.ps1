param([ValidateSet('data','solver','stop','check')][string]$Mode='data',[switch]$NoBrowser)
$ErrorActionPreference='Stop'
$appRoot=[IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
Set-Location -LiteralPath $appRoot
if(-not (Get-Command docker -ErrorAction SilentlyContinue)){throw 'Docker Desktop was not found. Install and open it, or use tools/START LOCAL APP.cmd with Python.'}
docker info --format '{{.OSType}}' | Out-Null
if($LASTEXITCODE -ne 0){throw 'Open Docker Desktop and wait until its Linux engine is running, then try again.'}
if($Mode -eq 'stop'){
    docker compose --profile solver stop
    exit $LASTEXITCODE
}
if($Mode -eq 'check'){
    docker compose exec -T app python app/cli.py --check
    exit $LASTEXITCODE
}
if($Mode -eq 'solver'){
    Write-Host 'Preparing the solver edition. The first build downloads Julia and its pinned packages and can take a while.'
    docker compose --profile solver up -d --build --wait solver
    $address='http://localhost:8766'
}else{
    Write-Host 'Preparing the data app. The first build downloads its Python dependencies; later starts reuse the image.'
    docker compose up -d --build --wait app
    $address='http://localhost:8765'
}
if($LASTEXITCODE -ne 0){throw 'Docker did not finish starting the app. Read the build output above and the guide troubleshooting section.'}
Write-Host "Ready: $address"
Write-Host 'Your generated files are saved in this project''s outputs folder.'
if(-not $NoBrowser){Start-Process $address}
