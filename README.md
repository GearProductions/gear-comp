<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
  <img src="docs/images/logo-light.svg" alt="" width="72">
</picture>

# Gear Comp

Part of [Production Gears](https://productiongears.com)

**The GPU-native node compositor for VFX that your agents can drive.**<br>
Ask for the shot. Edit every node by hand.

<img src="docs/images/one-sentence.webp" alt="A request typed in the Assistant panel. The agent puts three plates on cards in 3D, connects the film's camera and renders the shot. Then a hand picks the whales' card, pulls it towards the camera, and the render follows." width="100%">

<sub>One request, three plates, one 3D shot. The agent's 40 seconds are sped up; the last move is by hand.</sub>

[![CI](https://github.com/GearProductions/gear-comp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GearProductions/gear-comp/actions/workflows/ci.yml)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache%202.0-2fcaa7)](LICENSE)
![Status: beta](https://img.shields.io/badge/status-beta-c89b3c)
![Windows, Linux, macOS](https://img.shields.io/badge/Windows%20%C2%B7%20Linux%20%C2%B7%20macOS-3b3732)

[Build it](#build-it) · [Connect your agent](#connect-your-agent) · [Features](docs/features.md) · [Contribute](CONTRIBUTING.md)

</div>

## Ask. Then take over.

The agent uses the same nodes you do, so what it builds is an ordinary comp.

- **One undo takes back its whole answer.** A saved scene is also copied before its first change.
- **The model never sees your images.** The Assistant sends it text and measurements.
- **Your choice of model.** Claude, an OpenAI-compatible service, or a local one.

## Missing a node? Ask for one.

<img src="docs/images/ask-a-node.webp" alt="Typed in the Assistant panel: make me a node that lets snow fall in front of this shot, with knobs for amount, size and wind. The agent writes it, snow appears in the picture and the three knobs in Properties. Then a hand turns up the amount." width="100%">

<sub>47 seconds from the request to the answer, sped up. Then a hand turns up the snow.</sub>

The agent writes it as GPU code, tests it and puts it in your scene while Gear Comp stays open. No build, no restart.

## Built for real shots

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/images/shot-3d.webp" alt="A finished shot in the 3D view: clouds on a card, two whales and their flock, and the film's camera.">
<br><b>3D inside the comp</b><br>
Cameras and geometry from USD, cards, projections, lights, motion blur and depth.
</td>
<td width="50%" valign="top">
<img src="docs/images/kernel.webp" alt="A lens written as a Kernel node: its WGSL code, and the knobs it declares.">
<br><b>Edit the node yourself</b><br>
Its code is a page of WGSL in the panel, and each parameter becomes a knob. Change a line and the picture follows.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/images/plates.webp" alt="A weather station rendered in CG over a ridge, and the node graph that puts them together.">
<br><b>Made for CG</b><br>
Multi-part EXR, Cryptomatte and AOVs, in scene-linear ACEScg through OpenColorIO. Relight from the passes.
</td>
<td width="50%" valign="top">
<img src="docs/images/optics.webp" alt="The finished whale shot, with the settings of its glow.">
<br><b>Film and optics</b><br>
Film stocks, grain, glow, physically based flares and depth-driven lens blur.
</td>
</tr>
</table>

Also in the box: roto and paint, keying, tracking, optical-flow retiming, OpenFX plug-ins and Python. [See them all](docs/features.md).

## Build it

There is no installer yet. You need Rust, a C++ toolchain and a GPU with Vulkan, DX12 or Metal; the setup script fetches the rest.

**Windows**

```powershell
powershell -ExecutionPolicy Bypass -File tools\setup_dev.ps1 -Build
C:\adam-target\release\gear-comp.exe examples\Gears.gcomp
```

**Linux and macOS**

```sh
tools/setup_dev.sh --system --build
./run.sh examples/Gears.gcomp
```

<img src="docs/images/gears.webp" alt="Three meshed gears turning above evening clouds, and three more far behind them." width="100%">

That opens `examples/Gears.gcomp`: clouds, gears and mist made by code, on cards in 3D, with a moving camera. It needs no other file.

USD files and Python scripts also need a Python with `usd-core`. [BUILDING.md](BUILDING.md) has the details.

## Connect your agent

Your own agent can work in the open scene too. Tick **Assistant > Let external agents drive the scene**, then:

```sh
claude mcp add gear-comp -- <path to gear-comp> --mcp    # Claude Code
codex mcp add gear-comp -- <path to gear-comp> --mcp     # Codex
gear-comp --call scene_overview                          # or any script
```

Only programs on your computer can connect.

## Render anywhere

The same program renders without its window.

```sh
# on a farm
gear-comp --scene shot.gcomp --frames 1001-1100

# without a graphics card (Windows and Linux)
gear-comp --scene examples/Gears.gcomp --gpu cpu

# a new version of the plate
gear-comp --scene shot.gcomp --set Read1.path=plates/v02.####.exr --save shot_v02.gcomp --render
```

Scenes are readable text files, and a [render queue](docs/render-queue.md) shares the work between machines.

## Where it stands

Gear Comp is a beta and moves fast. Expect sharp edges, and please [open an issue](https://github.com/GearProductions/gear-comp/issues) when you hit one. Security reports go through [SECURITY.md](SECURITY.md). In the code you will meet its first name, *Adam*.

## Licence

Gear Comp is under the [Apache License 2.0](LICENSE). Copyright 2026 Gear Productions.

- Whoever passes the program or its source on, changed or not, keeps the copyright notices and
  the [NOTICE](NOTICE) file with it: that is how the credit to Gear Productions travels.
- The names "Gear Comp" and "Gear" and the logos are not covered: a changed version takes
  another name.
- `crates/gear-raw` is under the LGPL-2.1-or-later, with its own licence file. Third-party
  components keep their licences (`THIRD-PARTY-NOTICES.html`).
- Add-ons are separate works with their own licences; closed ones exist.
