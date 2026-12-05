[CmdletBinding()]
param(
    [string]$PythonPath,
    [ValidateRange(1024,65535)][int]$BackendPort = 8000,
    [ValidateRange(1024,65535)][int]$FrontendPort = 5173
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$frontend = Join-Path $root 'kid-drawing-coach'
$previousPython = Join-Path $env:USERPROFILE 'kct\Scripts\python.exe'
$python = if ($PythonPath) { $PythonPath }
    elseif ($env:VIRTUAL_ENV) { Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe' }
    elseif (Test-Path -LiteralPath $previousPython) { $previousPython }
    else { (Get-Command python.exe -ErrorAction SilentlyContinue).Source }
$vite = Join-Path $frontend 'node_modules\vite\bin\vite.js'
$api = $null
$web = $null

function Test-LocalPort([int]$Port) {
    $client = [Net.Sockets.TcpClient]::new()
    try { return $client.ConnectAsync('127.0.0.1', $Port).Wait(350) -and $client.Connected }
    catch { return $false }
    finally { $client.Dispose() }
}

function Find-Port([int]$Preferred, [int]$Reserved = 0) {
    foreach ($port in $Preferred..([Math]::Min(65535, $Preferred + 20))) {
        if ($port -ne $Reserved -and -not (Test-LocalPort $port)) { return $port }
    }
    throw "No available port starting at $Preferred. Choose another port."
}

function Wait-Http([string]$Url, [Diagnostics.Process]$Process, [string]$Log) {
    $deadline = (Get-Date).AddSeconds(45)
    do {
        if ($Process.HasExited) { throw "Process exited before $Url responded. See $Log." }
        try { return Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 2 }
        catch { Start-Sleep -Milliseconds 350 }
    } while ((Get-Date) -lt $deadline)
    throw "Timed out waiting for $Url. See $Log."
}

$originalApiBase = $env:VITE_API_BASE
$originalDatabase = $env:KIDS_COACH_DATABASE_URL
Push-Location $root
try {
    if (-not $python -or -not (Test-Path -LiteralPath $python)) { throw 'Pass -PythonPath with the path to your installed Python virtual environment.' }
    $node = Get-Command node.exe -ErrorAction SilentlyContinue
    if (-not $node) { throw 'Node.js is missing from PATH. Install a supported Node.js 22 release.' }
    if (-not (Test-Path -LiteralPath $vite)) {
        throw 'Vite is missing. Restore the frontend dependencies with npm.cmd ci in kid-drawing-coach.'
    }
    & $node.Source -e "if(+process.versions.node.split('.')[0]<22) process.exit(1)"
    if ($LASTEXITCODE -ne 0) { throw 'Use Node.js 22 or newer.' }
    & $python -c "import fastapi, uvicorn, sqlalchemy, torch, numpy, PIL"
    if ($LASTEXITCODE -ne 0) { throw 'Essential Python imports failed in the selected environment. Inspect the import error above and req.txt.' }

    $sqlite = Join-Path $root 'artifacts\smoke\kidcoach.db'
    if (-not $env:KIDS_COACH_DATABASE_URL -and -not (Test-LocalPort 3306) -and (Test-Path -LiteralPath $sqlite)) {
        $env:KIDS_COACH_DATABASE_URL = 'sqlite:///./artifacts/smoke/kidcoach.db'
        Write-Host 'MySQL is offline. Using the existing local SQLite file at artifacts/smoke/kidcoach.db.'
    }
    & $python -c "import os, sys; from sqlalchemy import create_engine, text; sys.excepthook=lambda kind,value,tb: print('Database preflight failed: '+kind.__name__, file=sys.stderr); url=os.environ.get('KIDS_COACH_DATABASE_URL') or 'mysql+mysqlconnector://root:@localhost:3306/kidcoach'; engine=create_engine(url); connection=engine.connect(); connection.execute(text('SELECT 1')); connection.close()"
    if ($LASTEXITCODE -ne 0) { throw 'Database connection failed. Check KIDS_COACH_DATABASE_URL, database permissions, and whether MySQL is running.' }

    $apiPort = Find-Port $BackendPort
    $webPort = Find-Port $FrontendPort $apiPort
    $apiUrl = "http://127.0.0.1:$apiPort"
    $webUrl = "http://127.0.0.1:$webPort"
    $logs = Join-Path ([IO.Path]::GetTempPath()) ('neurotrace-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $logs | Out-Null
    $apiError = Join-Path $logs 'api.err.log'
    $webError = Join-Path $logs 'web.err.log'
    $api = Start-Process -WindowStyle Hidden -FilePath $python -WorkingDirectory $root `
        -ArgumentList '-m','uvicorn','main:app','--host','127.0.0.1','--port',$apiPort `
        -RedirectStandardOutput (Join-Path $logs 'api.out.log') -RedirectStandardError $apiError -PassThru
    Wait-Http "$apiUrl/api/features" $api $apiError | Out-Null
    $model = (Wait-Http "$apiUrl/api/model/status" $api $apiError).Content | ConvertFrom-Json
    if ($model.loaded) {
        Write-Host "CNN available. Architecture v$($model.model_version), preprocessing v$($model.preprocessing_version), report match: $($model.evaluation_artifacts_available)."
    } else {
        Write-Warning "$($model.initialization_error) Drawing and geometry remain available. See COLAB_TRAINING.md for activation."
    }
    if ($apiPort -ne $BackendPort) {
        Write-Warning "Backend port $BackendPort is occupied. Use the frontend URL printed below so requests reach this backend."
    }

    $env:VITE_API_BASE = $apiUrl
    $web = Start-Process -WindowStyle Hidden -FilePath $node.Source -WorkingDirectory $frontend `
        -ArgumentList 'node_modules/vite/bin/vite.js','--host','127.0.0.1','--strictPort','--port',$webPort `
        -RedirectStandardOutput (Join-Path $logs 'web.out.log') -RedirectStandardError $webError -PassThru
    Wait-Http "$webUrl/" $web $webError | Out-Null
    Write-Host "Frontend   $webUrl   (PID $($web.Id))"
    Write-Host "Backend    $apiUrl/docs   (PID $($api.Id))"
    Write-Host "Logs       $logs"
} catch {
    foreach ($process in @($web, $api)) {
        if ($process -and -not $process.HasExited) { Stop-Process -Id $process.Id -ErrorAction SilentlyContinue }
    }
    throw
} finally {
    $env:VITE_API_BASE = $originalApiBase
    $env:KIDS_COACH_DATABASE_URL = $originalDatabase
    Pop-Location
}
