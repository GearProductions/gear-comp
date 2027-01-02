# Turns the unsigned Windows portable folder into the signed files of a release, around a signing
# tool that is not here: each step writes the list of files to sign, and the next one goes on when
# they are signed. The Packages workflow runs the steps in this order:
#
#   powershell -File tools\sign_windows.ps1 -Step programs    -Out <folder>   lists the folder's unsigned programs
#   powershell -File tools\sign_windows.ps1 -Step uninstaller -Out <folder>   makes the uninstaller, for its signature
#   powershell -File tools\sign_windows.ps1 -Step installer   -Out <folder>   makes the archive and the installer
#   powershell -File tools\sign_windows.ps1 -Step check       -Out <folder>   stops unless everything is signed
#
#   <folder>\GearComp-<version>-windows-x86_64\   the portable folder, unpacked there beforehand
#   <folder>\to-sign.txt                          the files to sign, one path a line, relative to <folder>
#
# A rehearsal signs the listed files with a certificate made on the spot, which nobody else trusts:
#
#   powershell -File tools\sign_windows.ps1 -Step rehearse    -Out <folder>   on a throwaway machine, as administrator
param(
    [Parameter(Mandatory)][ValidateSet("programs", "uninstaller", "installer", "check", "rehearse")][string]$Step,
    [Parameter(Mandatory)][string]$Out
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Out = (Resolve-Path $Out).Path
$list = Join-Path $Out "to-sign.txt"
$setup = Join-Path $Out "GearComp-Setup.exe"
$signedUninstaller = Join-Path $Out "uninstaller"
$rehearsal = "CN=Gear Comp signing rehearsal"
$timestamps = "http://timestamp.acs.microsoft.com"

$folder = @(Get-ChildItem $Out -Directory -Filter "GearComp-*-windows-x86_64")
if ($folder.Count -ne 1) { throw "expected one portable folder in ${Out}, found $($folder.Count)" }
$pkg = $folder[0].FullName
$version = [regex]::Match($folder[0].Name, '^GearComp-(.+)-windows-x86_64$').Groups[1].Value

# the programs and libraries, known by how they begin and not by their name
function Get-Programs {
    Get-ChildItem $pkg -Recurse -File | Where-Object {
        $s = [IO.File]::OpenRead($_.FullName)
        try { $s.ReadByte() -eq 0x4D -and $s.ReadByte() -eq 0x5A } finally { $s.Dispose() }
    } | ForEach-Object FullName
}

function Write-List($files) {
    $files = @($files)
    $files | ForEach-Object { $_.Substring($Out.Length + 1) } | Set-Content -Encoding ascii $list
    Write-Host "== $($files.Count) files to sign"
}

function Invoke-Inno {
    $iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe", "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $iscc) { throw "Inno Setup 6 is not installed (https://jrsoftware.org/isdl.php)" }
    # (what it says goes to the log, and its refusal is the caller's to judge)
    $ErrorActionPreference = "Continue"
    & $iscc /Qp "/DAppVersion=$version" "/DSrc=$pkg" "/DSignedUninstallerDir=$signedUninstaller" "/O$Out" "$Root\installer\adam.iss" 2>&1 | ForEach-Object { Write-Host $_ }
    $script:inno = $LASTEXITCODE
}

switch ($Step) {
    "programs" {
        # a library its maker signed keeps that signature
        $unsigned = @(Get-Programs | Where-Object { (Get-AuthenticodeSignature $_).Status -eq "NotSigned" })
        if ("$pkg\gear-comp.exe" -notin $unsigned) { throw "gear-comp.exe is missing, or signed already" }
        Write-List $unsigned
    }
    "uninstaller" {
        # Inno Setup stops on purpose the first time: it leaves the uninstaller there to be signed,
        # and takes it back signed at the next run
        New-Item -ItemType Directory -Force $signedUninstaller | Out-Null
        Invoke-Inno
        $made = @(Get-ChildItem $signedUninstaller -File)
        if ($script:inno -eq 0 -or $made.Count -ne 1) { throw "expected one uninstaller to sign, found $($made.Count) (ISCC said $script:inno)" }
        Write-List $made[0].FullName
    }
    "installer" {
        & "$env:SystemRoot\System32\tar.exe" -a -c -f "$pkg.part.zip" -C $Out $folder[0].Name
        if ($LASTEXITCODE) { throw "tar failed" }
        Move-Item -Force "$pkg.part.zip" "$pkg.zip"
        Invoke-Inno
        if ($script:inno) { throw "ISCC failed" }
        Write-List $setup
    }
    "check" {
        $signatures = @(@(Get-Programs) + $setup | ForEach-Object { Get-AuthenticodeSignature $_ })
        $program = ($signatures | Where-Object Path -eq "$pkg\gear-comp.exe").SignerCertificate
        $installer = ($signatures | Where-Object Path -eq $setup).SignerCertificate
        if (-not $program -or -not $installer) { throw "gear-comp.exe or the installer has no signature" }
        # without a time stamp, a signature ends with its certificate (a maker's own may lack one)
        $bad = @($signatures | Where-Object { $_.Status -ne "Valid" -or ($_.SignerCertificate.Subject -eq $program.Subject -and -not $_.TimeStamperCertificate) })
        $bad | ForEach-Object { Write-Host "$($_.Status), time stamp $([bool]$_.TimeStamperCertificate): $($_.Path)" }
        if ($bad) { throw "$($bad.Count) files are not signed as they should be" }
        # the update from inside the program compares these two, to the byte
        if ([Convert]::ToBase64String($installer.SubjectName.RawData) -ne [Convert]::ToBase64String($program.SubjectName.RawData)) { throw "the installer and gear-comp.exe have different signers" }
        $ours = @($signatures | Where-Object { $_.SignerCertificate.Subject -eq $program.Subject }).Count
        Write-Host "== $ours files signed by $($program.Subject), $($signatures.Count - $ours) by their makers"
    }
    "rehearse" {
        if ($env:GITHUB_ACTIONS -ne "true") { throw "this trusts a certificate machine-wide: on GitHub's throwaway machines only" }
        $cert = Get-ChildItem Cert:\LocalMachine\My | Where-Object Subject -eq $rehearsal | Select-Object -First 1
        if (-not $cert) {
            $cert = New-SelfSignedCertificate -Type CodeSigningCert -Subject $rehearsal -CertStoreLocation Cert:\LocalMachine\My -NotAfter (Get-Date).AddDays(1)
            $file = Join-Path $env:RUNNER_TEMP "rehearsal.cer"
            Export-Certificate -Cert $cert -FilePath $file | Out-Null
            Import-Certificate -FilePath $file -CertStoreLocation Cert:\LocalMachine\Root | Out-Null
        }
        $signtool = Get-Item "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" | Sort-Object { [version]$_.Directory.Parent.Name } | Select-Object -Last 1
        if (-not $signtool) { throw "no signtool" }
        $files = @(Get-Content $list | ForEach-Object { Join-Path $Out $_ })
        for ($i = 0; $i -lt $files.Count; $i += 30) {
            & $signtool.FullName sign /q /sm /sha1 $cert.Thumbprint /fd SHA256 /tr $timestamps /td SHA256 $files[$i..([Math]::Min($i + 29, $files.Count - 1))]
            if ($LASTEXITCODE) { throw "signtool failed" }
        }
    }
}
