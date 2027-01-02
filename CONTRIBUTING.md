# Contributing

## No network addresses, machines or people

Never write in the code, tests, docs or commit messages:

- an IP address of a local network (`192.168.…`, `10.…`, `172.16–31.…`);
- a machine's or a share's name (a network path to a named machine, a mount point named after a server);
- a person's e-mail, user name or home folder;
- a client's project or shot names.

This repository is public. A studio's real addresses and paths are read from the
Settings or from an environment variable (given at run time, or when building), never written
in the source. In tests use neutral ones: `\\server\share`, `/mnt/share`, `192.0.2.1`,
`someone@example.com`, `DEMO`, `cam_SHA01`.

The **No network addresses** check runs on every pull request and comments when it finds one.

## Rules of the house

- Never commit a camera SDK (Blackmagic RAW, RED), test clips, footage, executables or installers. The `.gitignore` enforces most of it; the rest is on you.
- Third-party licences are listed in `THIRD-PARTY-NOTICES.html`, generated from `Cargo.lock` by `tools/notices` (the add-on's: `addons/ai-models/THIRD-PARTY-NOTICES.html`, with `--ai-models`). Any new shipped component goes in it.
- Interface and engine texts are written in English; the other languages come only through the i18n dictionaries.

## Repository layout

```
Cargo.toml             Rust workspace (target dir outside the repo)
run.bat, run.sh        builds when the code changed, then starts the application (Windows; Linux and macOS)
crates/adam-core       tiles, hashes, colour primitives
crates/adam-exr        lazy multi-part EXR reader and writer
crates/adam-ocio       OpenColorIO configs, views and LUT files, on gear-media's gear-ocio
crates/adam-engine     the graph engine, every node, 3D, agent tools
crates/adam-render     command-line renderer and Write formats
crates/adam-ai-helper  gear-comp-masks, the helper for the Windows add-on in addons/ai-models
crates/adam-video      FFmpeg reader
crates/adam-collab     Corpo: real-time multi-user scenes
crates/adam-ofx        OpenFX plug-ins: the scan, and gear-comp-ofx-host, the processes they are described and rendered in
crates/gear-comp       the program (window and command line)
crates/adam-view       the window (egui / eframe on wgpu)
python/gear_comp            the Python package: Gear Comp's tools for scripts, the script host
examples/              scenes to open after a build; they read no file, and a test renders them
data/                  shipped data kept here: the Caustics node's scripts (BUILDING.md lists the rest)
vendor/                patched egui-wgpu; crates shared with other Gear applications (format plugin interface, add-ons)
tools/notices          third-party notice generation (cargo-about)
tools/setup_dev.ps1    development setup on Windows: dependencies, build, run-time files
tools/setup_dev.sh     the same on Linux and macOS
tools/package_*         the packages for Windows, Linux and macOS, and the Python they ship
tools/linux/           Ubuntu container used to build and test on Linux
installer/             Inno Setup script, per-user install, .gcomp association
```

On Windows, run `powershell -ExecutionPolicy Bypass -File tools\setup_dev.ps1 -Build`. On Linux and macOS run `tools/setup_dev.sh --system --build`. [BUILDING.md](BUILDING.md) covers prerequisites and packaging.

Build Gear Comp and the helper in **two separate Cargo commands**. Cargo combines features within a command, which would link ONNX Runtime into Gear Comp.

## Licence of contributions

Gear Comp is under the Apache License 2.0. What you contribute is under the same licence
(its section 5): by opening a pull request you say you have the right to give it so. Do not
paste code from elsewhere without its licence allowing it, and name its origin in the pull
request.
