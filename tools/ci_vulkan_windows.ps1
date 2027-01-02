# For GitHub's machines, which have no graphics driver: installs the Vulkan loader every driver brings, and
# registers the portable folder's own software driver, which the render on the processor needs.
#
#   powershell -ExecutionPolicy Bypass -File tools\ci_vulkan_windows.ps1 -Folder <portable folder>
param([Parameter(Mandatory)][string]$Folder)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
if ($env:GITHUB_ACTIONS -ne "true") { throw "this changes the system's graphics drivers: on GitHub's throwaway machines only" }
$v = "1.4.370.0"
Invoke-WebRequest "https://sdk.lunarg.com/sdk/download/$v/windows/VulkanRT-X64-$v-Components.zip" -OutFile "$env:RUNNER_TEMP\vulkan.zip" -UseBasicParsing
if ((Get-FileHash "$env:RUNNER_TEMP\vulkan.zip").Hash -ne "C6DA9E9A9CD77302E93FA4D1C5E1BBE7587ABAD80108D5DBEBEBE0D9EE9DD82F") { throw "not the Vulkan runtime expected" }
Expand-Archive "$env:RUNNER_TEMP\vulkan.zip" "$env:RUNNER_TEMP\vulkan"
Copy-Item "$env:RUNNER_TEMP\vulkan\*\x64\vulkan-1.dll" "$env:SystemRoot\System32"
# the jobs run as administrator, for whom the loader only takes the drivers of the registry
$dll = (Get-Item "$Folder\runtime\lavapipe\vulkan_lvp.dll").FullName
$json = "$env:RUNNER_TEMP\lavapipe.json"
# (without the mark Windows PowerShell puts at the start of a UTF-8 file)
[IO.File]::WriteAllText($json, (@{ file_format_version = "1.0.1"; ICD = @{ library_path = $dll; api_version = "1.4.0" } } | ConvertTo-Json))
New-Item -Force HKLM:\SOFTWARE\Khronos\Vulkan\Drivers | Out-Null
New-ItemProperty -Force HKLM:\SOFTWARE\Khronos\Vulkan\Drivers -Name $json -PropertyType DWord -Value 0 | Out-Null
& (Get-Item "$env:RUNNER_TEMP\vulkan\*\x64\vulkaninfo.exe").FullName --summary
if ($LASTEXITCODE) { exit $LASTEXITCODE }
