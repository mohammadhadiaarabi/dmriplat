# Build the Windows installer: dist\dmriplat-<version>-Windows-setup.exe
#
# Runs on Windows (64-bit) with:
#   - Python 3.12 (only to download packages; the installer brings its own Python)
#   - Inno Setup 6 (https://jrsoftware.org/isinfo.php; winget install JRSoftware.InnoSetup)
#
#   powershell -ExecutionPolicy Bypass -File installer\windows\build.ps1
#
# The installer contains a private, self-contained Python (python.org's "embeddable package")
# with dmriplat and every library it needs, so it does not depend on, or change, any Python
# already on the computer. Models and atlases are downloaded when it is installed.

param(
    [string]$PythonVersion = "3.12.10",   # last 3.12 with an embeddable package on python.org
    [string]$HostPython = "",             # a Python 3.12 to run pip; default: py -3.12, else python
    [string]$Iscc = ""                    # ISCC.exe; default: the usual Inno Setup 6 locations
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is very slow with the progress bar
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = (Resolve-Path "$here\..\..").Path
$build = Join-Path $here "build"
$dist = Join-Path $here "dist"
$app = Join-Path $build "app"
$py = Join-Path $app "python"
$site = Join-Path $py "Lib\site-packages"

function Say($m) { Write-Host "`n== $m" -ForegroundColor Cyan }
function Run($exe, [string[]]$a) {
    & $exe @a
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $exe $($a -join ' ')" }
}

$version = (Select-String -Path "$repo\pyproject.toml" -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
Say "dmriplat $version, Python $PythonVersion"
Remove-Item -Recurse -Force $build, $dist -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $build, $dist, $app | Out-Null

# --- a Python 3.12 to run pip with (its own packages are not used)
if (-not $HostPython) {
    if (Get-Command py -ErrorAction SilentlyContinue) { $HostPython = "py"; $hostArgs = @("-3.12") }
    else { $HostPython = "python"; $hostArgs = @() }
} else { $hostArgs = @() }
$hv = & $HostPython @hostArgs -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
$want = ($PythonVersion -split '\.')[0..1] -join '.'
if ($hv -ne $want) { throw "need Python $want to build (found $hv): pass -HostPython" }

# --- 1. the private Python
Say "1/5  Python $PythonVersion (embeddable package from python.org)"
$zip = Join-Path $build "python-embed.zip"
Invoke-WebRequest "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip" -OutFile $zip
Expand-Archive $zip $py
# its ._pth file decides the import path: add site-packages and turn on "import site"
$pth = Get-ChildItem "$py\python3*._pth" | Select-Object -First 1
$stdzip = (Get-ChildItem "$py\python3*.zip" | Select-Object -First 1).Name
Set-Content -Path $pth.FullName -Encoding ascii -Value @($stdzip, ".", "Lib\site-packages", "import site")
New-Item -ItemType Directory -Force $site | Out-Null

# --- 2. dmriplat and its libraries (Windows 64-bit wheels for Python 3.12 only)
Say "2/5  dmriplat and its libraries"
Run $HostPython ($hostArgs + @("-m", "pip", "wheel", "--no-deps", "-w", "$build\wheel", $repo))
$wheel = (Get-ChildItem "$build\wheel\dmriplat-*.whl" | Select-Object -First 1).FullName
Run $HostPython ($hostArgs + @("-m", "pip", "install", "--target", $site, "--only-binary=:all:",
    "--platform", "win_amd64", "--python-version", $want, "--implementation", "cp",
    "dmriplat[tractseg,synb0,fastreg] @ $((New-Object System.Uri $wheel).AbsoluteUri)", "brainchop>=1.1", "pip"))
Remove-Item -Recurse -Force "$site\bin" -ErrorAction SilentlyContinue   # console scripts: not used

# --- 3. check the private Python works on its own
Say "3/5  self-test of the bundled Python"
$env:PYTHONUTF8 = $null
Run "$py\python.exe" @("-c", "import dmriplat, numpy, scipy, nibabel, onnxruntime, fastwarp, dmriplat.gui.server, dmriplat.gui.launch; print('dmriplat', dmriplat.__version__, '| numpy', numpy.__version__, '| onnxruntime', onnxruntime.__version__)")
Run "$py\python.exe" @("-m", "dmriplat.synb0.models", "status")
& "$py\python.exe" -m compileall -q -j 0 $site | Out-Null   # faster first start; a few test files of libraries do not compile: harmless

# --- 4. files next to the Python
Say "4/5  icon and licence"
Copy-Item "$here\dmriplat.ico" $app
Copy-Item "$repo\LICENSE.md", "$repo\THIRD_PARTY.md" $app

# --- 5. the installer
Say "5/5  Inno Setup"
if (-not $Iscc) {
    $Iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
              "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $Iscc) { throw "Inno Setup 6 not found: winget install JRSoftware.InnoSetup, or pass -Iscc" }
Run $Iscc @("/Q", "/DAppVersion=$version", "/DSourceDir=$app", "/DOutDir=$dist", "$here\dmriplat.iss")
$exe = Get-ChildItem "$dist\*.exe" | Select-Object -First 1
Say ("built {0} ({1:N0} MB)" -f $exe.FullName, ($exe.Length / 1MB))
