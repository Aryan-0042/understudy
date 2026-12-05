<#
Understudy: set up and start with one command (Windows).

    powershell -ExecutionPolicy Bypass -File run.ps1

Needs nothing installed beforehand, only an internet connection the first time: if uv is not installed, the official
uv build is downloaded into .tools\ (nothing system-wide, no admin rights), and uv fetches Python 3.12 if this computer
has no suitable Python. If that download is not possible, an installed Python 3.11+ is used with pip instead.
The web console and the two simulated devices' models come prebuilt, so no Node.js and no training wait.
Use another port with:  $env:PORT = 8080; powershell -ExecutionPolicy Bypass -File run.ps1
Use your phone as a live sensor (same Wi-Fi; also serves https on port 8443):
    powershell -ExecutionPolicy Bypass -File run.ps1 -Phone
#>
param([switch]$Phone)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$Port = 8000
if ($env:PORT) { $Port = [int]$env:PORT }
$Py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

function Have($name) { [bool](Get-Command $name -ErrorAction SilentlyContinue) }
function Step($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "`n$msg" -ForegroundColor Red; exit 1 }

function Find-Python {
    # The py launcher at the versions known to have every package (python.org installs it even when "Add python.exe to
    # PATH" is left unticked), then its newest Python, then PATH, then the default install folders of python.org and of
    # the Python install manager. The Microsoft Store placeholder "python" only prints an error, so the version check
    # skips it.
    $cands = @(@('py', '-3.13'), @('py', '-3.12'), @('py', '-3.11'), @('py', '-3'), @('python'), @('python3'))
    $dirs = @(Get-ChildItem -ErrorAction SilentlyContinue -Path "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe",
              "$env:ProgramFiles\Python3*\python.exe", "$env:LOCALAPPDATA\Python\pythoncore-3*\python.exe")
    $found = @($dirs | ForEach-Object {
        $v = 0
        if ($_.FullName -match '(?:Python3|pythoncore-3\.)(\d+)') { $v = [int]$Matches[1] }
        [pscustomobject]@{ Path = $_.FullName; Minor = $v } })
    # newest of 3.11-3.13 first (every package has wheels for these), then anything newer
    $known = @($found | Where-Object { $_.Minor -ge 11 -and $_.Minor -le 13 } | Sort-Object Minor -Descending)
    $newer = @($found | Where-Object { $_.Minor -gt 13 } | Sort-Object Minor -Descending)
    foreach ($f in $known + $newer) { $cands += , @($f.Path) }
    foreach ($c in $cands) {
        if (-not (Have $c[0])) { continue }
        $rest = @($c | Select-Object -Skip 1)
        try { $ok = & $c[0] @rest -c "import sys; print(int(sys.version_info >= (3, 11)))" 2>$null } catch { continue }
        if ("$ok".Trim() -eq '1') { return , $c }
    }
    return $null
}

function Get-Uv {
    # uv on PATH, a copy fetched by an earlier run, or where uv's own installer puts it; otherwise download the
    # official release into .tools\ (about 20 MB, once). Returns $null if that is not possible (offline, proxy).
    if (Have 'uv') { return 'uv' }
    $tools = Join-Path $PSScriptRoot '.tools'
    foreach ($p in @((Join-Path $tools 'uv.exe'), (Join-Path $env:USERPROFILE '.local\bin\uv.exe'))) {
        if (Test-Path $p) { return $p }
    }
    $arch = 'x86_64'
    if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { $arch = 'aarch64' }
    $url = "https://github.com/astral-sh/uv/releases/latest/download/uv-$arch-pc-windows-msvc.zip"
    Write-Host '  uv not found: downloading it into .tools\ (about 20 MB, once; nothing is installed system-wide)'
    $zip = Join-Path $env:TEMP "understudy-uv-$PID.zip"
    $progress = $ProgressPreference
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        $ProgressPreference = 'SilentlyContinue'      # Windows PowerShell's progress bar slows downloads to a crawl
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing -TimeoutSec 180
        Expand-Archive -Path $zip -DestinationPath $tools -Force
    } catch {
        Write-Host "  could not download uv ($($_.Exception.Message)); using an installed Python with pip instead" -ForegroundColor Yellow
        return $null
    } finally {
        $ProgressPreference = $progress
        Remove-Item $zip -Force -ErrorAction SilentlyContinue
    }
    $exe = Get-ChildItem -Path $tools -Recurse -Filter 'uv.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($exe) { return $exe.FullName }
    return $null
}

# ---- 1. Python environment ---------------------------------------------------------------------------------
Step 'Python environment'
$Uv = Get-Uv
if ($Uv) {
    Write-Host '  using uv (first time: about a minute, including Python 3.12 if this computer has none)'
    & $Uv sync --no-dev
    if ($LASTEXITCODE) { Fail 'uv sync failed (see above).' }
} else {
    # a half-made .venv (e.g. from a failed first run) is rebuilt
    if (Test-Path '.venv') {
        $pipOk = $false
        try { & $Py -m pip --version *> $null; $pipOk = ($LASTEXITCODE -eq 0) } catch { }
        if (-not $pipOk) { Remove-Item -Recurse -Force '.venv' }
    }
    if (-not (Test-Path $Py)) {
        $base = Find-Python
        if (-not $base) { Fail 'uv could not be downloaded and no Python 3.11+ was found. Install Python 3.12 from https://www.python.org/downloads/ (the default options are fine), then run this again.' }
        $rest = @($base | Select-Object -Skip 1)
        Write-Host "  creating .venv with $($base -join ' ')"
        & $base[0] @rest -m venv .venv
        if ($LASTEXITCODE) { Fail 'Could not create the virtual environment.' }
    }
    Write-Host '  installing dependencies with pip (first time: a few minutes)'
    & $Py -m pip install --quiet --upgrade pip
    & $Py -m pip install --quiet -e .
    if ($LASTEXITCODE) { Fail 'pip install failed (see above).' }
}
$lgbOk = $false
try { & $Py -c "import lightgbm" *> $null; $lgbOk = ($LASTEXITCODE -eq 0) } catch { }
if (-not $lgbOk) {
    Fail 'LightGBM could not load. On Windows it needs the Microsoft Visual C++ Redistributable: https://aka.ms/vs/17/release/vc_redist.x64.exe'
}

# ---- 2. Models ------------------------------------------------------------------------------------------------
Step 'Models'
$jobs = @()
foreach ($d in @('pump-motor-twin', 'ar-glasses-twin')) {
    if (Test-Path "artifacts\$d\bundle.pkl") { Write-Host "  ${d}: ready" ; continue }
    Write-Host "  ${d}: training (about 3 minutes, log in artifacts\$d.train.log)"
    $jobs += Start-Process -FilePath $Py -ArgumentList @('-W', 'ignore', '-m', 'understudy.train', "profiles/$d.yaml", "artifacts/$d") `
        -NoNewWindow -PassThru -RedirectStandardOutput "artifacts\$d.train.log" -RedirectStandardError "artifacts\$d.train.err.log"
}
foreach ($j in $jobs) { $j.WaitForExit(); if ($j.ExitCode) { Fail "Training failed; see the logs in artifacts\." } }

# ---- 3. Web console -------------------------------------------------------------------------------------------
Step 'Web console'
if (Test-Path 'web\dist\index.html') {
    Write-Host '  prebuilt console found'
} elseif (Have 'npm') {
    Push-Location web; npm ci; npm run build; $code = $LASTEXITCODE; Pop-Location
    if ($code) { Fail 'Building the console failed (see above).' }
} else {
    Fail 'web\dist is missing and Node.js is not installed. Use the repository as cloned (it includes web\dist), or install Node 20+.'
}

# ---- 4. Start -------------------------------------------------------------------------------------------------
$busy = $false
try { $l = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port); $l.Start(); $l.Stop() } catch { $busy = $true }
if ($busy) { Fail "Port $Port is in use. Pick another:  `$env:PORT = 8080; powershell -ExecutionPolicy Bypass -File run.ps1" }

$url = "http://localhost:$Port"
Step "Starting Understudy on $url  (Ctrl+C to stop)"
Write-Host @"
  Optional extras (not needed for the demo):
    - Real recordings (SKAB):     .venv\Scripts\python scripts\get_skab.py ; .venv\Scripts\python -m understudy.onboard skab
    - Ask the engine (AI):        paste a free Gemini key in the Ask panel (aistudio.google.com/apikey),
                                  or for a local model: install Ollama (https://ollama.com), then: ollama pull qwen3:4b
    - Your phone as a sensor:     stop this, then: powershell -ExecutionPolicy Bypass -File run.ps1 -Phone
"@
if ($Phone) { Write-Host '  Phone mode: in the console open "Your phone, live", press Pair a phone and scan the QR code (same Wi-Fi).' -ForegroundColor Green }
# opens the browser once the server answers (polls 127.0.0.1: "localhost" may try IPv6 first, which is slow to refuse)
Start-Job -ArgumentList $url, $Port -ScriptBlock {
    param($u, $p)
    for ($i = 0; $i -lt 90; $i++) {
        try { Invoke-WebRequest "http://127.0.0.1:$p/v1/healthz" -UseBasicParsing -TimeoutSec 5 | Out-Null; Start-Process $u; break } catch { Start-Sleep 1 }
    }
} | Out-Null
if ($Phone) {
    # http on this computer as usual, plus https on the local network for the phone (self-signed certificate)
    $env:PORT = "$Port"
    & $Py scripts\serve_live.py
} else {
    & $Py -m uvicorn server.app:app --host 127.0.0.1 --port $Port
}
