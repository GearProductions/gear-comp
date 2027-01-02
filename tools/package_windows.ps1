# Windows packages of Gear Comp, from what tools\setup_dev.ps1 -Build made:
#
#   powershell -ExecutionPolicy Bypass -File tools\package_windows.ps1 -Out <folder> [-Python <folder>] [-Installer]
#
#   GearComp-<version>-windows-x86_64\      the portable folder: gear-comp.exe runs from anywhere
#   GearComp-<version>-windows-x86_64.zip   the same, to download
#   GearComp-Setup.exe                      with -Installer (Inno Setup 6): the same files, installed per user
#
#   -Python   the Python made by tools\package_python.py, shipped as runtime\python. Without it, USD,
#             the Caustics bake and scripts need GEAR_COMP_PYTHON on the target machine.
param(
    [Parameter(Mandatory)][string]$Out,
    [string]$Python = "",
    [switch]$Installer,
    [string]$Deps = "C:\adam-deps",
    [string]$Target = $(if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { "C:\adam-target" })
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot
$rel = Join-Path $Target "release"
$version = [regex]::Match((Get-Content -Raw (Join-Path $Root "Cargo.toml")), '(?m)^version = "([^"]+)"').Groups[1].Value
$name = "GearComp-$version-windows-x86_64"

function Step($m) { Write-Host "== $m" -ForegroundColor Cyan }

# everything is looked for before anything is written
$needed = @("gear-comp.exe", "gear-comp-ofx-host.exe", "gear_raw.dll", "addons\gear.ai-models\addon.toml", "runtime\lavapipe\vulkan_lvp.dll", "data\ocio\config.ocio", "data\cameras.xml", "data\caustics", "python\gear_comp\__init__.py")
$missing = @($needed | Where-Object { -not (Test-Path (Join-Path $rel $_)) })
if ($missing) { throw "missing in ${rel}: $($missing -join ', '). Run tools\setup_dev.ps1 -Build" }
if ($Python -and -not (Test-Path (Join-Path $Python "python.exe"))) { throw "no python.exe in $Python" }
$ffmpeg = Get-ChildItem $Deps -Directory -Filter "ffmpeg-*-shared-*" | Where-Object { Test-Path "$($_.FullName)\bin\avutil-*.dll" } | Select-Object -First 1
if (-not $ffmpeg) { throw "no FFmpeg in ${Deps}: run tools\setup_dev.ps1" }
# the build the licence notes name as FFmpeg's source, not another one kept for development
$pinned = [regex]::Match((Get-Content -Raw (Join-Path $PSScriptRoot "setup_dev.ps1")), '(?m)^\$FfmpegVersion = "([^"]+)"').Groups[1].Value
$built = & "$($ffmpeg.FullName)\bin\ffmpeg.exe" -version | Select-Object -First 1
if (-not $pinned -or $built -notlike "ffmpeg version $pinned*") { throw "$($ffmpeg.FullName) is '$built', the packages ship ${pinned}: delete it and run tools\setup_dev.ps1" }
# only an LGPL build is shipped (the licence notes assume it): avutil holds the licence it was made with
$avutil = Get-Item "$($ffmpeg.FullName)\bin\avutil-*.dll"
$licence = [regex]::Match([Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($avutil.FullName)), "[A-Za-z]*GPL version [0-9.]+ or later|nonfree and unredistributable").Value
if ($licence -notlike "LGPL*") { throw "$avutil is licensed '$licence': Gear Comp ships only an LGPL FFmpeg" }
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$crt = Get-ChildItem "$vs\VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT" -Directory | Sort-Object { [version]$_.Parent.Parent.Name } | Select-Object -Last 1
if (-not $crt) { throw "the redistributable C++ runtime was not found under $vs" }
$iscc = $null
if ($Installer) {
    $iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe", "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $iscc) { throw "Inno Setup 6 is not installed (https://jrsoftware.org/isdl.php)" }
}

New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$pkg = Join-Path $Out $name
if (Test-Path $pkg) { throw "$pkg exists already: remove it first" }

Step "Folder $pkg"
$part = "$pkg.part"
if (Test-Path $part) { Remove-Item -Recurse -Force $part }
New-Item -ItemType Directory -Force "$part\data\ocio", "$part\runtime\lavapipe", "$part\python\gear_comp", "$part\licenses\gear-comp", "$part\licenses\gear-raw" | Out-Null
Copy-Item "$rel\gear-comp.exe", "$rel\gear-comp-ofx-host.exe", "$rel\gear_raw.dll" $part
# symbols: crash reports name the functions
if (Test-Path "$rel\gear_comp.pdb") { Copy-Item "$rel\gear_comp.pdb" $part }
# (FFmpeg without its filters and capture devices, which nothing here asks for)
"avcodec", "avformat", "avutil", "swresample", "swscale" | ForEach-Object { Copy-Item "$($ffmpeg.FullName)\bin\$_-*.dll" $part }
# the C++ runtime, which a new Windows lacks: beside each program that asks for it
$runtime = "msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll" | ForEach-Object { Join-Path $crt.FullName $_ }
Copy-Item $runtime $part
Copy-Item -Recurse "$rel\addons" $part
Copy-Item "$rel\runtime\lavapipe\vulkan_lvp.dll" "$part\runtime\lavapipe"
Copy-Item "$rel\data\ocio\config.ocio" "$part\data\ocio"
Copy-Item "$rel\data\cameras.xml" "$part\data"
Copy-Item -Recurse (Join-Path $Root "data\caustics") "$part\data"
Copy-Item "$Root\python\gear_comp\*.py", "$Root\python\gear_comp\*.pyi" "$part\python\gear_comp"
if ($Python) {
    Copy-Item -Recurse $Python "$part\runtime\python"
    Copy-Item -Force $runtime "$part\runtime\python"
}
Copy-Item "$Root\THIRD-PARTY-NOTICES.html" $part
Copy-Item "$Root\LICENSE", "$Root\NOTICE" "$part\licenses\gear-comp"
Copy-Item "$Root\crates\gear-raw\LICENSE", "$Root\crates\gear-raw\NOTICE" "$part\licenses\gear-raw"
Get-ChildItem -Recurse -Directory -Filter "__pycache__" "$part\data", "$part\python" | Remove-Item -Recurse -Force
Move-Item $part $pkg

Step "Archive $pkg.zip"
# (Windows' own tar writes zip files, much faster than Compress-Archive)
& "$env:SystemRoot\System32\tar.exe" -a -c -f "$pkg.part.zip" -C $Out $name
if ($LASTEXITCODE -ne 0) { throw "tar failed" }
Move-Item -Force "$pkg.part.zip" "$pkg.zip"

if ($Installer) {
    Step "Installer $Out\GearComp-Setup.exe"
    & $iscc /Qp "/DAppVersion=$version" "/DSrc=$pkg" "/O$Out" "$Root\installer\adam.iss"
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed" }
}
Get-ChildItem $Out -File | ForEach-Object { "{0}  {1:N0} MB" -f $_.Name, ($_.Length / 1MB) }
