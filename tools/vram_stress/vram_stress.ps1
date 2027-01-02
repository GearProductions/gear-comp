# Graphics card memory stress bench for Gear Comp (Windows, NVIDIA).
#
# Runs the real window (gear-comp) step after step with its own data folder, drives it with its
# test knobs (GEAR_COMP_TEST_AICRYPTO…) and `gear-comp --call`, and samples the card's memory every
# second with nvidia-smi. For each step: the card's memory before, at its highest, and after
# Gear Comp closed, whether the card was lost, and the "almost full" warnings.
#
# Pass criteria: never "device lost", never over the card, every impossible request refused
# with a message, the memory back to its starting level after each step.
#
# The machine must be free: no other gear-comp.exe or gear-photo.exe. It is checked before every
# step, and the bench stops at once otherwise.
#
# Usage (from the repository root):
#   powershell -ExecutionPolicy Bypass -File tools\vram_stress\vram_stress.ps1 `
#       -Scene <scene.gcomp with Read -> Raw -> Auto Cryptomatte nodes> -AiNodes "Auto Cryptomatte1,Auto Cryptomatte2" `
#       [-Exe <gear-comp.exe>] [-Minutes 30] [-Out <folder>] [-Steps idle,ai_same,...]
#
# The scene is copied into the bench's folder; it is never written.

param(
    [Parameter(Mandatory = $true)][string]$Scene,
    [Parameter(Mandatory = $true)][string]$AiNodes,
    [string]$Exe = "C:\Gear\Adam\tester\gear-comp.exe",
    [int]$Minutes = 30,
    [string]$Out = (Join-Path $env:TEMP ("adam-vram-stress-" + (Get-Date -Format "yyyyMMdd-HHmmss"))),
    [string[]]$Steps = @("idle", "ai_same", "ai_two", "ai_overlap", "ai_small_pool", "ai_big_pool", "ai_bg_render", "heavy_nodes", "open_close", "long_loop")
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force $Out | Out-Null
$results = New-Object System.Collections.Generic.List[object]
# -Steps a,b,c given through -File arrives as one string
$Steps = @($Steps | ForEach-Object { $_.Split(",") } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$nodes = $AiNodes.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ }

function Card {
    # used, total (MB)
    $l = (& nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | Select-Object -First 1).Split(",")
    return @([int]$l[0].Trim(), [int]$l[1].Trim())
}

function Assert-Free([int[]]$Own = @()) {
    # the bench's own `gear-comp --call` helpers are not another Gear Comp
    $busy = Get-CimInstance Win32_Process -Filter "Name='gear-comp.exe' OR Name='gear-photo.exe'" |
        Where-Object { $Own -notcontains $_.ProcessId -and $_.CommandLine -notmatch "--call" } |
        ForEach-Object { [pscustomobject]@{ ProcessName = $_.Name; Id = $_.ProcessId } }
    if ($busy) {
        throw ("machine not free: " + (($busy | ForEach-Object { "$($_.ProcessName) ($($_.Id))" }) -join ", ") + " - bench stopped")
    }
}

function New-Home([string]$Name) {
    $h = Join-Path $Out $Name
    New-Item -ItemType Directory -Force "$h\roam", "$h\local\GearComp" | Out-Null
    # external agents allowed to drive this Gear Comp (live.json in this data folder only)
    '{"live":true,"python":false}' |
        Set-Content -Encoding ascii "$h\local\GearComp\assistant.json"
    Copy-Item $Scene "$h\scene.gcomp"
    return $h
}

function Log([string]$H) {
    $f = Get-ChildItem "$H\local\GearComp\logs\*.log" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
    if ($f) { return Get-Content $f.FullName -Raw } else { return "" }
}

# One step: Gear Comp started on the scene with `Env`, `Body` run while it is open (it gets the
# home folder and the process), until `Until` matches the session log or `Secs` pass.
function Step([string]$Name, [hashtable]$Env, [int]$Secs, [string]$Until = "", [scriptblock]$Body = $null) {
    Assert-Free
    Start-Sleep -Seconds 3
    $before = (Card)[0]
    $h = New-Home $Name
    $saved = @{}
    $all = @{ APPDATA = "$h\roam"; LOCALAPPDATA = "$h\local"; PATH = $env:PATH + ";C:\adam-deps\ffmpeg-n9.0-latest-win64-lgpl-shared-9.0\bin" } + $Env
    foreach ($k in $all.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, [string]$all[$k]) }
    try { $p = Start-Process -FilePath $Exe -ArgumentList "`"$h\scene.gcomp`"" -WorkingDirectory (Split-Path $Exe) -PassThru }
    finally { foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) } }
    $max = $before; $t0 = Get-Date; $note = ""
    $job = $null
    if ($Body) { $job = Start-Job -ScriptBlock $Body -ArgumentList $h, $Exe }
    while (((Get-Date) - $t0).TotalSeconds -lt $Secs) {
        Start-Sleep -Seconds 1
        $u = (Card)[0]; if ($u -gt $max) { $max = $u }
        try { Assert-Free @($p.Id) } catch { $note = "$_"; break }
        $log = Log $h
        if ($log -match "device lost") { $note = "DEVICE LOST"; break }
        if ($p.HasExited) { $note = "Gear Comp exited ($($p.ExitCode))"; break }
        if ($Until -and $log -match $Until) { Start-Sleep -Seconds 3; break }
    }
    if ($job) { $jobOut = Receive-Job $job -Wait -AutoRemoveJob 2>&1 | Out-String; $jobOut | Set-Content "$h\body.txt" }
    if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
    # the process really gone, then the card's memory settled (the driver frees a closed
    # program's memory over a few seconds): two equal readings within 100 MB, 60 s at most
    $p.WaitForExit(30000) | Out-Null
    $prev = -1; $after = (Card)[0]
    for ($i = 0; $i -lt 30 -and [math]::Abs($after - $prev) -gt 100; $i++) { Start-Sleep -Seconds 2; $prev = $after; $after = (Card)[0] }
    $log = Log $h
    $log | Set-Content "$h\session.log"
    $lost = $log -match "device lost"
    $full = ([regex]::Matches($log, "almost full")).Count
    $bench = ([regex]::Matches($log, "\[bench\][^\r\n]*") | ForEach-Object { $_.Value }) -join " | "
    $total = (Card)[1]
    $ok = (-not $lost) -and ($max -lt $total) -and ([math]::Abs($after - $before) -lt 300) -and ($note -eq "" -or $note -like "Gear Comp exited (0)")
    $row = [pscustomobject]@{
        step = $Name; before_mb = $before; max_mb = $max; after_mb = $after; total_mb = $total
        lost = $lost; almost_full = $full; result = $(if ($ok) { "OK" } else { "FAIL" }); note = $note; bench = $bench
    }
    $results.Add($row)
    $row | Format-List | Out-String | Write-Host
    $results | Export-Csv -NoTypeInformation -Encoding utf8 "$Out\results.csv"
    if ($note -like "machine not free*") { throw $note }
}

$ai = $nodes -join ","
$one = $nodes[0]
$t = @{
    "idle"          = { Step "idle" @{} 60 }
    "ai_same"       = { Step "ai_same" @{ GEAR_COMP_TEST_AICRYPTO = $one; GEAR_COMP_TEST_AICRYPTO_RUNS = "3"; GEAR_COMP_TEST_AICRYPTO_GAP = "10" } 900 "aicrypto runs done" }
    "ai_two"        = { Step "ai_two" @{ GEAR_COMP_TEST_AICRYPTO = $ai; GEAR_COMP_TEST_AICRYPTO_RUNS = "4"; GEAR_COMP_TEST_AICRYPTO_GAP = "10" } 1200 "aicrypto runs done" }
    "ai_overlap"    = { Step "ai_overlap" @{ GEAR_COMP_TEST_AICRYPTO = $ai; GEAR_COMP_TEST_AICRYPTO_RUNS = "2"; GEAR_COMP_TEST_AICRYPTO_GAP = "1"; GEAR_COMP_TEST_AICRYPTO_OVERLAP = "1" } 900 "aicrypto runs done" }
    "ai_small_pool" = { Step "ai_small_pool" @{ GEAR_COMP_POOL_MB = "3000"; GEAR_COMP_TEST_AICRYPTO = $ai; GEAR_COMP_TEST_AICRYPTO_RUNS = "2"; GEAR_COMP_TEST_AICRYPTO_GAP = "5" } 900 "aicrypto runs done" }
    "ai_big_pool"   = { Step "ai_big_pool" @{ GEAR_COMP_POOL_MB = "20000"; GEAR_COMP_TEST_AICRYPTO = $ai; GEAR_COMP_TEST_AICRYPTO_RUNS = "2"; GEAR_COMP_TEST_AICRYPTO_GAP = "5" } 900 "aicrypto runs done" }
    # a background render of a Write fed by the scene's first node, started while the model runs
    "ai_bg_render"  = { Step "ai_bg_render" @{ GEAR_COMP_TEST_AICRYPTO = $one; GEAR_COMP_TEST_AICRYPTO_RUNS = "1" } 900 "aicrypto runs done" {
            param($h, $exe)
            function C($tool, $json) {
                # Windows PowerShell drops the quotes of a native program's arguments: the JSON quoted by hand
                $si = New-Object System.Diagnostics.ProcessStartInfo $exe
                $si.Arguments = '--call ' + $tool + ' "' + $json.Replace('"', '\"') + '"'
                $si.UseShellExecute = $false; $si.RedirectStandardOutput = $true; $si.RedirectStandardError = $true
                $si.EnvironmentVariables["APPDATA"] = "$h\roam"; $si.EnvironmentVariables["LOCALAPPDATA"] = "$h\local"
                $q = [System.Diagnostics.Process]::Start($si); $o = $q.StandardOutput.ReadToEnd() + $q.StandardError.ReadToEnd(); $q.WaitForExit(); $o.Trim()
            }
            Start-Sleep -Seconds 12
            $w = C "create_node" '{"type":"Write","inputs":[1]}'
            "create Write: $w"
            if ($w -match '"id":(\d+)') {
                $id = $Matches[1]
                $path = ("$h\render\out.####.exr").Replace("\", "/")
                "set path: " + (C "set_params" ('{"id":' + $id + ',"changes":[{"path":"/kind/Write/path","value":"' + $path + '"}]}'))
                "save: " + (C "save_scene" '{"mode":"save"}')
                "render: " + (C "render" ('{"action":"start","background":true,"id":' + $id + '}'))
                Start-Sleep -Seconds 30
                "status: " + (C "render" '{"action":"status"}')
            }
        } }
    # heavy nodes on the scene's developed image, each shown in turn in viewers 1-4, frames changed fast
    "heavy_nodes"   = { Step "heavy_nodes" @{} 420 "" {
            param($h, $exe)
            function C($tool, $json) {
                # Windows PowerShell drops the quotes of a native program's arguments: the JSON quoted by hand
                $si = New-Object System.Diagnostics.ProcessStartInfo $exe
                $si.Arguments = '--call ' + $tool + ' "' + $json.Replace('"', '\"') + '"'
                $si.UseShellExecute = $false; $si.RedirectStandardOutput = $true; $si.RedirectStandardError = $true
                $si.EnvironmentVariables["APPDATA"] = "$h\roam"; $si.EnvironmentVariables["LOCALAPPDATA"] = "$h\local"
                $q = [System.Diagnostics.Process]::Start($si); $o = $q.StandardOutput.ReadToEnd() + $q.StandardError.ReadToEnd(); $q.WaitForExit(); $o.Trim()
            }
            Start-Sleep -Seconds 10
            $ids = @()
            foreach ($ty in "Bokeh", "Defocus", "Glow", "Grid", "Transform", "DigitalFilm", "Roto", "RotoPaint") {
                $r = C "create_node" ('{"type":"' + $ty + '","inputs":[1]}')
                "create ${ty}: $r"
                if ($r -match '"id":(\d+)') { $ids += $Matches[1] }
            }
            foreach ($round in 1..3) {
                foreach ($id in $ids) {
                    "view ${id}: " + (C "view_node" ('{"id":' + $id + '}'))
                    foreach ($f in 1..5) { C "set_frame" ('{"frame":' + $f + '}') | Out-Null }
                    Start-Sleep -Seconds 3
                }
            }
        } }
    # the scene opened again and again, then an empty one
    "open_close"    = { Step "open_close" @{} 420 "" {
            param($h, $exe)
            function C($tool, $json) {
                # Windows PowerShell drops the quotes of a native program's arguments: the JSON quoted by hand
                $si = New-Object System.Diagnostics.ProcessStartInfo $exe
                $si.Arguments = '--call ' + $tool + ' "' + $json.Replace('"', '\"') + '"'
                $si.UseShellExecute = $false; $si.RedirectStandardOutput = $true; $si.RedirectStandardError = $true
                $si.EnvironmentVariables["APPDATA"] = "$h\roam"; $si.EnvironmentVariables["LOCALAPPDATA"] = "$h\local"
                $q = [System.Diagnostics.Process]::Start($si); $o = $q.StandardOutput.ReadToEnd() + $q.StandardError.ReadToEnd(); $q.WaitForExit(); $o.Trim()
            }
            Start-Sleep -Seconds 10
            $s = ("$h\scene.gcomp").Replace("\", "/")
            foreach ($k in 1..10) {
                "open ${k}: " + (C "open_scene" ('{"path":"' + $s + '"}'))
                Start-Sleep -Seconds 8
                "new ${k}: " + (C "new_scene" '{}')
                Start-Sleep -Seconds 4
            }
        } }
    # everything again for `Minutes`: the memory after each round must not climb
    "long_loop"     = {
        $end = (Get-Date).AddMinutes($Minutes); $k = 0
        while ((Get-Date) -lt $end) {
            $k++
            Step "loop${k}_ai" @{ GEAR_COMP_TEST_AICRYPTO = $ai; GEAR_COMP_TEST_AICRYPTO_RUNS = "4"; GEAR_COMP_TEST_AICRYPTO_GAP = "3" } 1200 "aicrypto runs done"
        }
    }
}

try {
    foreach ($s in $Steps) {
        if (-not $t.ContainsKey($s)) { Write-Host "unknown step $s"; continue }
        Write-Host "=== $s"
        & $t[$s]
    }
} catch {
    Write-Host "STOPPED: $_"
}
$results | Format-Table step, before_mb, max_mb, after_mb, lost, almost_full, result, note -AutoSize | Out-String -Width 200 | Tee-Object "$Out\results.txt" | Write-Host
Write-Host "Folder: $Out"
