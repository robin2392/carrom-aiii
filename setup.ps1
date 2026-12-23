<#
.SYNOPSIS
    Configures an isolated Python 3.12 virtual environment (.venv) for Carrom AI Agent on Windows.
.DESCRIPTION
    Verifies Python 3.12 availability, creates .venv if missing, upgrades pip, installs verified local
    dependencies from requirements.txt, checks optional cloud/test flags, validates critical imports,
    checks ADB and scrcpy availability, and reports any missing optional components.
#>
[CmdletBinding()]
param(
    [switch]$WithDaytona,
    [switch]$WithModal,
    [switch]$WithVisionTrain,
    [switch]$WithTests,
    [switch]$AllOptional,
    [switch]$ForceRecreate
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $ProjectRoot

function Write-Step([string]$Msg) {
    Write-Host "`n==> $Msg" -ForegroundColor Cyan
}

function Write-Ok([string]$Msg) {
    Write-Host "  [OK] $Msg" -ForegroundColor Green
}

function Write-Warn([string]$Msg) {
    Write-Host "  [WARN] $Msg" -ForegroundColor Yellow
}

function Find-CompatiblePython {
    # Prefer Python 3.12 explicitly via py launcher, then 3.10, then standard paths/PATH.
    $candidates = New-Object System.Collections.Generic.List[object]

    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($verTag in @("-3.12", "-3.10")) {
            try {
                $exe = (& py $verTag -c "import sys; print(sys.executable)" 2>$null) | Select-Object -First 1
                if ($LASTEXITCODE -eq 0 -and $exe -and (Test-Path $exe.Trim())) {
                    $candidates.Add($exe.Trim())
                }
            } catch {}
        }
    }

    $staticPaths = @(
        "$env:LocalAppData\Programs\Python\Python312\python.exe",
        "$env:LocalAppData\Programs\Python\Python310\python.exe",
        "C:\Python312\python.exe",
        "C:\Python310\python.exe"
    )
    foreach ($p in $staticPaths) {
        if (Test-Path $p) {
            $candidates.Add($p)
        }
    }

    foreach ($cmdName in @("python3.12", "python")) {
        $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -and ($cmd.Source -notlike "*\WindowsApps\python.exe")) {
            $candidates.Add($cmd.Source)
        }
    }

    $seen = @{}
    foreach ($exe in $candidates) {
        if ($seen.ContainsKey($exe)) { continue }
        $seen[$exe] = $true
        try {
            $info = & $exe -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $info) {
                $v = [version]($info.Trim())
                if ($v.Major -eq 3 -and ($v.Minor -eq 12 -or $v.Minor -eq 10 -or $v.Minor -eq 11)) {
                    return @{ Exe = $exe; Version = $v.ToString() }
                }
            }
        } catch {}
    }
    return $null
}

try {
    Write-Step "1/7 Checking Python availability and version"
    $pyInfo = Find-CompatiblePython
    if (-not $pyInfo) {
        Write-Host "  [ERROR] Compatible Python (3.12 recommended; 3.10-3.12 supported) was not found." -ForegroundColor Red
        Write-Host "  Note: Python 3.15+ is NOT compatible with several project dependencies (torch, onnxruntime, modal)." -ForegroundColor Yellow
        Write-Host "  Install Python 3.12.10 (64-bit) from https://www.python.org/downloads/windows/ and re-run setup.ps1." -ForegroundColor Yellow
        exit 1
    }
    $BasePython = $pyInfo.Exe
    Write-Ok "Selected Python $($pyInfo.Version) at $BasePython"

    Write-Step "2/7 Checking / creating isolated virtual environment (.venv)"
    $VenvDir = Join-Path $ProjectRoot ".venv"
    $VenvPython = Join-Path $VenvDir "Scripts\python.exe"
    if ($ForceRecreate -and (Test-Path $VenvDir)) {
        Write-Warn "Removing existing .venv due to -ForceRecreate..."
        Remove-Item -Recurse -Force $VenvDir
    }
    if (-not (Test-Path $VenvPython)) {
        & $BasePython -m venv $VenvDir
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
            throw "Failed to create virtual environment at $VenvDir"
        }
        Write-Ok "Created .venv with Python $($pyInfo.Version)"
    } else {
        $venvVer = (& $VenvPython -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')" 2>$null).Trim()
        Write-Ok "Using existing .venv (Python $venvVer)"
    }

    Write-Step "3/7 Upgrading pip inside .venv"
    & $VenvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
    Write-Ok "pip upgraded"

    Write-Step "4/7 Installing verified local dependencies (requirements.txt)"
    $ReqFile = Join-Path $ProjectRoot "requirements.txt"
    if (-not (Test-Path $ReqFile)) {
        throw "requirements.txt not found at $ReqFile"
    }
    & $VenvPython -m pip install -r $ReqFile
    if ($LASTEXITCODE -ne 0) { throw "Failed to install dependencies from requirements.txt" }
    Write-Ok "Core, PyTorch (CPU), and Frida dependencies installed"

    if ($AllOptional) {
        $WithDaytona = $true
        $WithModal = $true
        $WithVisionTrain = $true
        $WithTests = $true
    }

    if ($WithDaytona -or $WithModal -or $WithVisionTrain -or $WithTests) {
        Write-Step "4b/7 Installing explicitly requested optional packages"
        $optPkgs = New-Object System.Collections.Generic.List[string]
        if ($WithDaytona) { $optPkgs.Add("daytona==2.12.0") }
        if ($WithModal) { $optPkgs.Add("modal==1.3.0") }
        if ($WithVisionTrain) { $optPkgs.Add("onnx==1.23.2") }
        if ($WithTests) { $optPkgs.Add("pytest>=8.0.0,<10.0.0") }
        & $VenvPython -m pip install @optPkgs
        if ($LASTEXITCODE -ne 0) { throw "Failed to install optional packages: $($optPkgs -join ', ')" }
        Write-Ok "Installed optional packages: $($optPkgs -join ', ')"
    } else {
        Write-Host "  [INFO] Cloud/optional packages (daytona, modal, onnx, pytest) skipped by default." -ForegroundColor DarkGray
    }

    Write-Step "5/7 Verifying critical imports inside .venv"
    $verifyScript = @'
import importlib, sys
print(f"Python: {sys.version.split()[0]} ({sys.executable})")
required = ["numpy", "scipy", "cv2", "onnxruntime", "torch", "torchvision", "frida"]
failed = []
for name in required:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "unknown")
        print(f"  [OK] {name}: {ver}")
    except Exception as exc:
        print(f"  [FAIL] {name}: {exc}")
        failed.append(name)

# Quick safe project package import check (no device/game connection)
for proj_mod in ["carrom_rl.config", "carrom_rl.game_physics", "carrom_rl.planner", "carrom_rl.vision", "carrom_rl.vision2"]:
    try:
        importlib.import_module(proj_mod)
        print(f"  [OK] {proj_mod}")
    except Exception as exc:
        print(f"  [FAIL] {proj_mod}: {exc}")
        failed.append(proj_mod)

if failed:
    sys.exit(1)
'@
    $verifyScript | & $VenvPython -
    if ($LASTEXITCODE -ne 0) { throw "Critical import verification failed" }

    Write-Step "6/7 Checking Android tools (ADB & scrcpy)"
    $adbCmd = Get-Command adb -ErrorAction SilentlyContinue
    if ($adbCmd) {
        $adbVerLine = (& adb version 2>&1 | Select-Object -First 2) -join " | "
        Write-Ok "ADB found at $($adbCmd.Source) ($adbVerLine)"
    } else {
        $sdkAdb = Join-Path $env:LocalAppData "Android\Sdk\platform-tools\adb.exe"
        if (Test-Path $sdkAdb) {
            Write-Ok "ADB found at fallback path $sdkAdb"
        } else {
            Write-Warn "ADB not found in PATH or $sdkAdb. Install Android Platform Tools or scrcpy."
        }
    }

    $scrcpyExe = $null
    $scrcpyCmd = Get-Command scrcpy -ErrorAction SilentlyContinue
    if ($scrcpyCmd) {
        $scrcpyExe = $scrcpyCmd.Source
    } else {
        $dlScrcpy = Get-ChildItem (Join-Path $env:UserProfile "Downloads") -Recurse -Filter "scrcpy.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($dlScrcpy) { $scrcpyExe = $dlScrcpy.FullName }
    }
    if ($scrcpyExe) {
        $scrcpyVerLine = (& $scrcpyExe --version 2>&1 | Select-Object -First 1)
        Write-Ok "scrcpy found at $scrcpyExe ($scrcpyVerLine)"
        if ($scrcpyVerLine -notmatch "scrcpy 3\.") {
            Write-Host "  [INFO] scrcpy_control.py (optional touch_backend='scrcpy') expects v3.x in Downloads; default ADB swipes work normally." -ForegroundColor DarkGray
        }
    } else {
        Write-Warn "scrcpy not found in PATH or Downloads. Phone mode will fall back to slower ADB screencap and cannot record shot clips."
    }

    Write-Step "7/7 Checking model files and missing optional components"
    foreach ($mf in @("vision.onnx", "models\vision_v2.onnx", "models\shotnet.npz", "models\shotnet.pt", "models\physics.json")) {
        $fp = Join-Path $ProjectRoot $mf
        if (Test-Path $fp) {
            $mb = [math]::Round((Get-Item $fp).Length / 1MB, 2)
            Write-Ok "Model present: $mf ($mb MB)"
        } else {
            Write-Warn "Model missing: $mf"
        }
    }

    $optCheck = @'
import importlib, json, os, pathlib
for pkg, purpose in [
    ("daytona", "Daytona cloud learning / A/B / RL (carrom_rl/cloud_daytona.py)"),
    ("modal", "Modal cloud training / vision / video (carrom_rl/cloud*.py)"),
    ("onnx", "ONNX export during Vision v2 training (carrom_rl/cloud_vision.py)"),
    ("pytest", "Optional pytest test runner"),
]:
    try:
        mod = importlib.import_module(pkg)
        print(f"  [PRESENT] {pkg} ({getattr(mod, '__version__', 'installed')}) - {purpose}")
    except ImportError:
        print(f"  [MISSING OPTIONAL] {pkg} - {purpose}")

settings_path = pathlib.Path("settings.json")
if not settings_path.exists():
    settings_path = pathlib.Path("data/settings.json")
if settings_path.exists():
    s = json.loads(settings_path.read_text(encoding="utf-8"))
    has_key = bool(os.environ.get("DAYTONA_API_KEY") or s.get("daytona_api_key"))
    local_mode = str(s.get("learn_mode", "local")).lower() != "cloud"
    if local_mode or s.get("play_only", False):
        print("  [INFO] DAYTONA_API_KEY not needed (local learning or play_only=true)")
    elif not has_key:
        print("  [MISSING OPTIONAL] DAYTONA_API_KEY not set (needed only if play_only=false and cloud_backend='daytona')")
'@
    $optCheck | & $VenvPython -

    Write-Host "`nSetup complete!" -ForegroundColor Green
    Write-Host "Launch with:" -ForegroundColor White
    Write-Host "  .\play.bat --check          # Phone mode dry-run check (no swipe)"
    Write-Host "  .\play.bat --phone          # Live phone mode"
    Write-Host "  .\play.bat --emulator       # LDPlayer emulator mode (requires rooted LDPlayer + frida-server)"
} finally {
    Pop-Location
}
