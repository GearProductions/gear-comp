# Development setup of Gear Comp on a Windows machine (see BUILDING.md at the repository root).
#
#   powershell -ExecutionPolicy Bypass -File tools\setup_dev.ps1 [-Build] [-BuildProfile release] [-FfmpegZip <file.zip>]
#
# 1. Third-party pieces the build needs, in C:\adam-deps (the paths of .cargo\config.toml):
#    FFmpeg 9 LGPL shared (headers, import libraries, DLLs) and libclang (bindings generation).
#    FFmpeg is pinned to the build the packages ship ($FfmpegVersion): every machine decodes
#    with the same DLLs. -FfmpegZip takes a local copy of the same archive instead of the download.
# 2. -Build: build Gear Comp and its OpenFX host, then the masks and tracking add-on separately.
# 3. Files the exe needs at run time, next to it in C:\adam-target\<profile> (CARGO_TARGET_DIR if set): the FFmpeg DLLs
#    (without them gear-comp.exe does not start), data\ocio\config.ocio (ACES 2.0 CG config),
#    data\caustics, data\cameras.xml (the crop of each camera's RAW files), and runtime\lavapipe\vulkan_lvp.dll:
#    Mesa's Vulkan driver on the processor, for renders without a graphics card (--gpu cpu),
#    from mesa-dist-win at the pinned $MesaVersion (checked by its SHA-256).
# Each step is skipped when its result is already there; run it again after a cargo clean.
param(
    [switch]$Build,
    [string]$BuildProfile = "release",
    [string]$Deps = "C:\adam-deps",
    [string]$FfmpegZip = "",
    [string]$Target = $(if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { "C:\adam-target" })
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$Root = Split-Path -Parent $PSScriptRoot
# folder name expected by .cargo\config.toml (FFMPEG_DIR)
$FfmpegName = "ffmpeg-n9.0-latest-win64-lgpl-shared-9.0"
# the pinned build, the one the packages ship: change it on purpose only, after checking video
# playback, with setup_dev.sh and the notices. The last 9.0 build of October 2026: a month's last
# build is kept about two years, the others two weeks. The project builds 9.1 now: there is no
# "latest 9.0" to fall back on.
$FfmpegVersion = "n9.0.2-39-g7adfbe40dc"
$FfmpegUrl = "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-10-31-12-59/ffmpeg-$FfmpegVersion-win64-lgpl-shared-9.0.zip"
$FfmpegSha256 = "e907b01fa4783913151237e37df2a10fa97d99a1598a021bf59d4ae62ffed4c0"
# the camera list of RawSpeed (CC-BY-SA 3.0), shipped as it is
$CamerasUrl = "https://raw.githubusercontent.com/darktable-org/rawspeed/ced1660218465317a51b8acf6eaf9d61ca248271/data/cameras.xml"
$CamerasSha256 = "2cc21aeea1aee111b26f78c3384c6eec80a7e444fac1146726ae62d18b39dbf7"
$OcioUrl = "https://github.com/AcademySoftwareFoundation/OpenColorIO-Config-ACES/releases/download/v3.0.0/cg-config-v3.0.0_aces-v2.0_ocio-v2.4.ocio"
$OcioSha256 = "5b9f77f01a1126c229272bb12ec859107b1fb41f060e246ac8862ff0999e1172"
# lavapipe (Mesa's Vulkan driver on the processor): mesa-dist-win's MSVC build, of which only
# x64\vulkan_lvp.dll is used (self-contained: LLVM inside, system DLLs only); change it on
# purpose only, after a render with --gpu cpu compared with the card
$MesaVersion = "26.2.5"
$MesaUrl = "https://github.com/pal1000/mesa-dist-win/releases/download/$MesaVersion/mesa3d-$MesaVersion-release-msvc.7z"
$MesaSha256 = "997123ef4ce8896204ab912d5b54f19372c487ff9835bcefafa2fca23b8953c2"

function Step($m) { Write-Host "== $m" -ForegroundColor Cyan }

# Download to <dest>.part, then rename: never a half file under the final name.
function Fetch($url, $dest) {
    $part = "$dest.part"
    Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing
    if ((Get-Item $part).Length -eq 0) { throw "empty download: $url" }
    Move-Item -Force $part $dest
}

# Removes the file and stops when it is another one than expected.
function Assert-Sha256($file, $sha256) {
    $got = (Get-FileHash -Algorithm SHA256 $file).Hash.ToLower()
    if ($got -ne $sha256) { Remove-Item $file; throw "${file}: SHA-256 $got instead of $sha256" }
}

# ------------------------------------------------------------------ pre-flight --
Step "Tools"
$missing = @()
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { $missing += "cargo" }
# MSVC (C++ build tools): the linker, and the C code of a few crates
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere) -or -not (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)) {
    $missing += "Visual Studio C++ build tools (workload 'Desktop development with C++')"
}
# a real Python for pip (not the 0-byte Microsoft Store alias)
$python = $null
foreach ($c in @("py -3", "python")) {
    $exe, $arg = $c.Split(" ", 2)
    $cmd = Get-Command $exe -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notlike "*\WindowsApps\*") {
        try {
            $v = if ($arg) { & $exe $arg -c "import sys; print(sys.executable)" } else { & $exe -c "import sys; print(sys.executable)" }
            if ($LASTEXITCODE -eq 0 -and $v) { $python = $v.Trim(); break }
        } catch {}
    }
}
$libclang = Join-Path $Deps "libclang\clang\native\libclang.dll"
if (-not $python -and -not (Test-Path $libclang)) { $missing += "Python 3 (for pip install libclang)" }
if ($missing) {
    Write-Host "Missing: $($missing -join ', ')" -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------- dependencies --
New-Item -ItemType Directory -Force $Deps | Out-Null

Step "FFmpeg 9 shared ($Deps\$FfmpegName)"
$ffmpeg = Join-Path $Deps $FfmpegName
# version of an extracted build, from ffmpeg.exe -version ("ffmpeg version n9.0.2-39-g7adfbe40dc-20261031 ...")
function FfmpegVersionOf($dir) {
    $exe = Join-Path $dir "bin\ffmpeg.exe"
    if (-not (Test-Path $exe)) { return "" }
    $line = (& $exe -version 2>$null | Select-Object -First 1)
    if ($line -match "ffmpeg version (\S+)") { return $Matches[1] } else { return "" }
}
if (Test-Path "$ffmpeg\include\libavcodec\avcodec.h") {
    $have = FfmpegVersionOf $ffmpeg
    if ($have -like "$FfmpegVersion*") {
        Write-Host "present ($have)"
    } else {
        Write-Host "present, but version '$have' instead of ${FfmpegVersion} (the one the packages ship): fine for development; for the pinned build, delete $ffmpeg and run again" -ForegroundColor Yellow
    }
} else {
    if ($FfmpegZip) {
        $zip = $FfmpegZip
    } else {
        $zip = Join-Path $Deps "ffmpeg-$FfmpegVersion.zip"
        try { Fetch $FfmpegUrl $zip } catch { throw "FFmpeg $FfmpegVersion could not be downloaded: pass a copy of the archive with -FfmpegZip. $_" }
        Assert-Sha256 $zip $FfmpegSha256
    }
    $tmp = Join-Path $Deps "ffmpeg-extract"
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    Expand-Archive -Force $zip $tmp
    $inner = Get-ChildItem $tmp -Directory | Select-Object -First 1
    if (-not $inner -or -not (Test-Path "$($inner.FullName)\bin\avcodec-63.dll")) { throw "FFmpeg archive without bin\avcodec-63.dll: not an FFmpeg 9 shared build, see BUILDING.md" }
    $got = FfmpegVersionOf $inner.FullName
    if ($got -notlike "$FfmpegVersion*") { throw "FFmpeg archive is '$got', expected $FfmpegVersion" }
    Move-Item $inner.FullName $ffmpeg
    Remove-Item -Recurse -Force $tmp
    if (-not $FfmpegZip) { Remove-Item $zip }
}

Step "libclang ($Deps\libclang)"
if (Test-Path $libclang) {
    Write-Host "present"
} else {
    & $python -m pip install --disable-pip-version-check -q --target (Join-Path $Deps "libclang") libclang==18.1.1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $libclang)) { throw "pip install libclang failed" }
}

Step "ACES 2.0 CG OCIO config ($Deps\ocio\config.ocio)"
$ocio = Join-Path $Deps "ocio\config.ocio"
if (Test-Path $ocio) {
    Write-Host "present"
} else {
    New-Item -ItemType Directory -Force (Split-Path $ocio) | Out-Null
    Fetch $OcioUrl "$ocio.new"
    Assert-Sha256 "$ocio.new" $OcioSha256
    Move-Item "$ocio.new" $ocio
}

Step "Camera list ($Deps\cameras.xml)"
$cameras = Join-Path $Deps "cameras.xml"
if (Test-Path $cameras) {
    Write-Host "present"
} else {
    Fetch $CamerasUrl "$cameras.new"
    Assert-Sha256 "$cameras.new" $CamerasSha256
    Move-Item "$cameras.new" $cameras
}

Step "lavapipe, Mesa $MesaVersion ($Deps\mesa-$MesaVersion)"
$lavapipe = Join-Path $Deps "mesa-$MesaVersion\vulkan_lvp.dll"
if (Test-Path $lavapipe) {
    Write-Host "present"
} else {
    $archive = Join-Path $Deps "mesa3d-$MesaVersion-release-msvc.7z"
    Fetch $MesaUrl $archive
    Assert-Sha256 $archive $MesaSha256
    $tmp = Join-Path $Deps "mesa-extract"
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    New-Item -ItemType Directory -Force $tmp | Out-Null
    # Windows' tar (libarchive) reads 7z; 7-Zip when it is an older tar, whose error line is an
    # exception here (Windows PowerShell, "Stop")
    try { & tar.exe -xf $archive -C $tmp x64/vulkan_lvp.dll 2>$null } catch { }
    if (-not (Test-Path "$tmp\x64\vulkan_lvp.dll")) {
        $7z = "$env:ProgramFiles\7-Zip\7z.exe"
        if (-not (Test-Path $7z)) { throw "cannot unpack ${archive}: this Windows' tar does not read 7z and 7-Zip is not installed" }
        & $7z x -y "-o$tmp" $archive x64\vulkan_lvp.dll | Out-Null
    }
    if (-not (Test-Path "$tmp\x64\vulkan_lvp.dll")) { throw "x64\vulkan_lvp.dll not found in $archive" }
    New-Item -ItemType Directory -Force (Split-Path $lavapipe) | Out-Null
    Move-Item "$tmp\x64\vulkan_lvp.dll" $lavapipe
    Remove-Item -Recurse -Force $tmp
    Remove-Item $archive
}

# ----------------------------------------------------------------------- build --
# variables of the same name override .cargo\config.toml: point them at what is here
$env:FFMPEG_DIR = $ffmpeg
$env:LIBCLANG_PATH = Split-Path $libclang
$out = Join-Path $Target $BuildProfile
if ($Build) {
    Step "cargo build --profile $BuildProfile -p gear-comp -p adam-ofx"
    Push-Location $Root
    try {
        cargo build --profile $BuildProfile -p gear-comp -p adam-ofx
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
        if ($python) {
            Step "Build the masks and tracking add-on"
            & $python addons\ai-models\pack.py --into "$out\addons"
            if ($LASTEXITCODE -ne 0) { throw "gear.ai-models build failed" }
        } else {
            Write-Host "Skipping gear.ai-models: Python 3 is not installed." -ForegroundColor Yellow
        }
    } finally { Pop-Location }
}

# -------------------------------------------------------------- run-time files --
Step "Run-time files next to the exe ($out)"
New-Item -ItemType Directory -Force "$out\data\ocio" | Out-Null
Copy-Item -Force "$ffmpeg\bin\*.dll" $out
Copy-Item -Force $ocio "$out\data\ocio\config.ocio"
Copy-Item -Force $cameras "$out\data\cameras.xml"
Copy-Item -Recurse -Force (Join-Path $Root "data\caustics") "$out\data"
# renders on the processor (adam_engine::soft_gpu): the install folder carries the same file
New-Item -ItemType Directory -Force "$out\runtime\lavapipe" | Out-Null
Copy-Item -Force $lavapipe "$out\runtime\lavapipe\vulkan_lvp.dll"
# the script host's Python package (python\gear_comp), laid out as shipped
New-Item -ItemType Directory -Force "$out\python\gear_comp" | Out-Null
Copy-Item -Force (Join-Path $Root "python\gear_comp\*.py") "$out\python\gear_comp"
Copy-Item -Force (Join-Path $Root "python\gear_comp\*.pyi") "$out\python\gear_comp"
if (Test-Path "$out\gear-comp.exe") {
    Write-Host "ready: $out\gear-comp.exe" -ForegroundColor Green
} else {
    Write-Host "files in place; gear-comp.exe not built yet (run again with -Build)" -ForegroundColor Yellow
}
