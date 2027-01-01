@echo off
rem Starts Gear Comp on Windows (the counterpart of run.sh): rebuilds when the code changed, then
rem opens Gear Comp. Double-click it, or drop a scene or an image on it: run.bat [file]
rem First time on a machine: powershell -ExecutionPolicy Bypass -File tools\setup_dev.ps1 -Build
setlocal
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
rem where cargo builds: CARGO_TARGET_DIR when it is set, else the folder of .cargo\config.toml
set "TARGET=%CARGO_TARGET_DIR%"
if "%TARGET%"=="" set "TARGET=C:\adam-target"
set "SRC=%~1"
tasklist /fi "imagename eq gear-comp.exe" | find /i "gear-comp.exe" >nul && (
  echo Gear Comp is already open: close it first ^(Ctrl+S saves the graph^).
  pause
  exit /b 1
)
pushd "%~dp0"
echo Updating Gear Comp...
rem a quiet build: only errors are shown
cargo build -q --release -p gear-comp 2> "%TEMP%\adam_build.log"
if errorlevel 1 (
  type "%TEMP%\adam_build.log"
  echo The build failed.
  popd
  pause
  exit /b 1
)
popd
if not exist "%TARGET%\release\gear-comp.exe" (
  echo No gear-comp.exe in %TARGET%\release: set CARGO_TARGET_DIR to the folder cargo builds in.
  pause
  exit /b 1
)
rem with no file, Gear Comp opens empty
if "%SRC%"=="" (
  start "" "%TARGET%\release\gear-comp.exe"
) else (
  start "" "%TARGET%\release\gear-comp.exe" "%SRC%"
)
