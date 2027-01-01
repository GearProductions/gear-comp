# Gear Comp

**A GPU-native node compositor for VFX, built in Rust.**

Gear Comp (code name *Adam*) is the compositing application of Gear Productions. It is written from scratch in Rust, runs its whole image pipeline on the GPU through wgpu, and is designed around the way a modern CG and VFX pipeline actually works: scene-linear ACEScg, multi-part EXR renders with AOVs and Cryptomatte, cameras and geometry in USD, and a review loop that mixes human artists, remote AI models and local agents.

It is not a port of an existing tool. Every node is rewritten natively, with the conventions compositors already know and the direct, visual editing they expect from a modern image editor.

> Status: early and moving fast. The workspace is at version 0.3.0-beta.6, a beta; Linux (x86_64, aarch64) and macOS builds come from the same code. Expect sharp edges.

---

## Why another compositor

- **GPU first, everything tiled.** The engine pulls 256² tiles through a resolution pyramid, keyed by node hash and cached in VRAM, RAM and on disk. An 8K, 34-part EXR opens and scrubs without a pre-render step.
- **Made for CG renders.** Multi-part EXR is read lazily, part by part. Cryptomatte manifests, `worldToNDC` matrices and P / N passes are first-class citizens: you can select by object name, relight from the normals, project a decal on a mesh picked in the viewer, or rebuild a per-lobe recomposition tree in one keystroke.
- **Colour managed by default.** OpenColorIO 2.6 with the ACES 2.0 CG config shipped in the box. The viewer applies the display transform on the GPU, exports go through the exact CPU processor.
- **Reads what the set gives you.** EXR, PNG, JPEG, TIFF, DPX, image sequences, ProRes / DNx / H.264 / H.265 through FFmpeg, camera RAW photos from sixteen manufacturers, cameras and meshes in USD. A new Read converts an EXR's colour layers to ACEScg by the colour space its header tells (its name, else its chromaticities; an EXR of Gear Comp's own is ACEScg), and says which it took; scenes made before keep their pixels as they were. Other formats come through format plugins (libraries loaded at run time, delivered as add-ons). Gear Comp itself carries no reader for camera clip formats such as Blackmagic RAW and RED R3D, and Gear publishes no add-on for them at this time.
- **Learned models help, they never decide.** Subject mattes and object removal run in the background, on this computer or on a server you choose, and come back as ordinary images you can inspect, grade and discard. An assistant panel lets the language model of your choice drive the graph with typed tools, but it only ever sees text and numbers: no image leaves the workstation.

---

## The toolset

All nodes live in one searchable catalogue (Tab in the graph), with user favourites and per-node creation hotkeys.

**Colour**
Grade (lift / gamma / gain, as sliders or colour wheels), ColorCorrect (every section below in one node, and Volumes: the relief of the light at two scales, the colour kept; Highlight Rolloff: bright light rounded towards white, never cut), Exposure, Tone, Contrast, White Balance, Color Mixer, Vibrance, Color Grading, Color Balance, HDR Balance, HueShift, Saturation, Invert, Clamp. One shared implementation per operation, so the same exposure or saturation behaves identically wherever it appears.
A PNG written through the Rec.709 gamma 2.4 display says so in its header (`gAMA` and `cHRM`), except with an ICC profile or Keep Source, whose metadata is left as it was. A Read recognises it, unless an ICC profile, sRGB or cICP says otherwise or the space is set by hand, and shows it as a player does: under an ACES view it is read as "Output - ACES - Rec.709".

OpenColorIO 2.6 in the graph. Set `OCIO` to a config file, a `.ocioz` archive or a built-in name such as `ocio://studio-config-latest`. OCIOColorSpace accepts colour spaces and named transforms. OCIOFileTransform reads LUT and CDL files, OCIOCDLTransform takes animatable values, and OCIODisplay applies a display and view with its looks. The graph uses matrices, curves and 3D LUTs baked by the CPU processor. Write applies the selected output transform directly on the CPU.

**Look, film and optics**
Digital Film (film emulation with Film / Print / Retouch / Effects tabs, a library of 87 stocks in 10 families and 59 presets), Grain, Glow, Flare (physically based lens flare), Chromatic (chromatic aberration), Bokeh (depth-driven lens blur), Caustics.

**Filters and procedural**
Blur, Sharpen (unsharp mask), Median (or its isolated bright pixels alone, the grain untouched), Erode, VectorBlur, Noise (33 procedural types), Expression (per-pixel language with C syntax and GLSL functions).

**Keying, roto and paint**

The Windows installer includes `gear.ai-models`. Its helper runs the Matte and Auto Cryptomatte models, the subjects’ edge model and the trackers’ guide. Without it, scenes load and save unchanged. Stored mattes, Cryptomatte files and tracks still render. Trackers use correlation. Choose *Manage add-ons…* in the node panel to check the add-on.

Matte (click an object in the viewer, its matte follows it through the shot: SAM 2.1 run on the graphics card, mattes kept beside the scene; without a window agents click and track with `matte_click` and `matte_track`, and `gear-comp --track-mattes` computes the mattes a render lacks), ChromaKeyer (clean plate, inside and garbage inputs), Keyer (luminance, channel, saturation, screen keys with a soft range), Roto (Bézier with feather), RotoPaint (brush, clone, eraser), Mask (magic wand, marquee, lasso, pen, brush), Cryptomatte (selection by manifest name, coloured preview, brush touch-ups), DataMask (sphere or cube in P / N space), Ramp, Ramp_P.

**Merge and channels**
Merge with 31 compositing modes, Z Merge (two images laid over each other by their depth, pixel by pixel, the sky counted as infinitely far), Dissolve, Switch, Shuffle, HardShuffle (wire-style channel mapping), Copy, Premult, Unpremult (rgba or every layer), Remove, Dot.

Long chains of RGBA Merge nodes can stay editable. The viewer and renderer walk their A, B and default mask inputs on an explicit stack, preserving blend order and cached tiles. The tile pool still limits how much of the image can be processed at once.

**Transform and warp**
Transform (with four-corner free transform), Reformat, Crop, Crop Factor, CornerPin, GridWarp, LensDistortion (Brown-Conrady, Kannala-Brandt fisheye, division models), STMap. Eleven resampling filters from Impulse to Lanczos6. Stacked Transform, CornerPin, Reformat and Tracker nodes concatenate (the image is filtered once), and they have 2D motion blur over the shutter. Scenes made before concatenation, with several of these nodes in a row, render slightly sharper than they used to, and an image pushed out of frame by one node and brought back by the next is no longer cropped; `ADAM_NO_CONCAT=1` gives the previous result.

**Tracking and time**
Tracker (match-move or stabilise), PlanarTracker (homography, exports a keyed CornerPin), Measure (one value per frame from a point or a region of the image, at full resolution, keyed by an analysis for any setting's expression to read, e.g. `Measure1.value.g`), VectorGenerator (optical-flow vectors), Retime (flow-based speed change), TemporalSmooth (calms what flickers from one frame to the next, render noise in rough glass or frost: each frame averaged with up to six others on each side, brought onto it along the motion and left out where they do not show the same thing, with a view of the frames used), TimeOffset, FrameHold, FrameRange. Both trackers can follow a learned guide (TAPNext++ by Google DeepMind, run on the graphics card, downloaded on demand): it keeps them through occlusions and fast motion and finds a detail again when it comes back, and each position is still refined by correlation on the full-resolution plate. Nodes that run a learned model carry an "AI" tag in the graph.

**3D**
Camera (settings, USD or .chan), Card, Axis, Scene, Project, ReadGeo (USD meshes, UV or projected textures, per-mesh disk cache), Light (directional, point, spot), Scatter Points (dust or particles in a box, each point sized in scene units, drifting and wrapping over the shot), Render3D (lighting, shadows, motion blur, depth / P / N / forward passes). Tab over the viewer switches to an orbit camera or looks through any Camera node.

**CG and AOV tools**
Relight (a light added from the N and P passes, or used to give the image relief: brighter where it faces the light, darker where it turns away, edges and folds, seen from the render's own camera), Decal, Texture, Light (lobe), Lobe ×, Recompose.

**Generators and I/O**
Constant, Grid, Text (slates and burn-ins: frame, timecode, scene and date tokens, background box), Read, Raw (camera RAW development), Write (EXR 16 / 32 with a choice of compression and metadata passed through, PNG 8 / 16, TIFF 16 with ICC profiles, DPX 10, TGA 8, JPEG 8, and video clips through FFmpeg: QuickTime ProRes 422 / HQ / 4444 with alpha, DNxHR in MOV or MXF, H.264 MP4 for review; path tags, sequence, still or a custom frame range, skipping of the frames already on disk, optional display transform, and a Read back button that opens the output beside the Write). Readers and writers are modular: formats are added as productions need them.

---

## Working in it

- **Viewer**: four inputs on keys 1 to 4, channel and layer pickers, exposure, pixel info in float, 8-bit or stops, composition guides, proxy at 1/2, 1/4 or 1/8, histogram with crushed and clipped indicators, on-viewer handles for every spatial node; display gamma, zebras and false colour; A/B compare (wipe, side by side, difference, blend; Shift+W); safe areas and aspect masks; Scopes panel with waveform, RGB parade and vectorscope.
- **Timeline**: timecode, in / out points, J K L transport, cache bar, automatic resolution drop during playback and background cache fill while paused.
- **Review**: pencil and text annotations per frame, saved with the scene and never exported.
- **Graph**: node thumbnails, dots, wire cutting, snapping, sticky notes and backdrops, error and warning badges on every node that fails (a missing file or frame, code that does not compile, a failing expression, an output folder to make…) with the reason under the mouse and at the top of Properties, labels (free text under a node's name), Ctrl+F finds a node by name, label or type, animation on any numeric knob with a curve editor, expressions linking knobs (`Transform1.translate.x * 2`, `frame / 24`, right-click on a knob), toolsets (node groups saved by the user, shared by the studio through `ADAM_TOOLSETS` or given by an add-on, inserted from the Node menu or the Tab search).
- **Workspace**: dockable and detachable panels (Viewer, Node Graph, Properties, Histogram, Animation, Assistant), saved layouts, interface in English, French, Spanish, Simplified and Traditional Chinese and Japanese, F1 for the shortcut list.
- **Safety**: 300-step undo on whole-scene snapshots, a backup next to the scene a few seconds after each change (restore offered at the next start when a session did not end properly), readable text scene files (`.gcomp`, RON; scenes saved as `.adam` by earlier versions open too, and stay where they are), a session log per day (Help > Open log folder), atomic saves, File > Save new version (Ctrl+Alt+S), scenes with a format version that a newer build's unknown nodes survive.
- **Pipeline**: file paths take `$VAR` / `%VAR%`, paths relative to the scene, and a share remapping table (`X:/` ↔ `/mnt/share/`, Settings > Paths or `ADAM_PATH_MAP`) so one scene opens on Windows and Linux; sequences written `####`, `%04d`, `$F4` or `@@@@`; Read missing-frame rule (hold, nearest, black, error), frame range, before / after and offset; Write output colourspace (exact OCIO) besides the display transform; a PNG / TIFF Write can keep its source file's samples bit for bit wherever a change mask is 0 (keep source where mask is 0). A studio that sets `ADAM_STUDIO_ROOT` to its projects share gets its Write presets (COMPO, EXCHANGE) and the `{proj}` / `{cam}` folder tags; without it a new Write goes to `renders/out` beside the scene.
- **Background renders**: Render > "Render … in the background" renders a Write (or every Write) in its own `gear-comp` process while you keep working; the Renders panel queues them one after another with progress, time left, Cancel and Open folder, and a render survives the interface closing or crashing.
- **DiskCache node**: placed below a heavy part of the tree, it keeps the image computed there on disk, frame by frame and bit for bit, and everything below it reads it back instead of computing that part again (about 8 times faster on a deep 4K tree). Each frame is named by a hash of everything upstream, so a change anywhere above gives a new frame and nothing is ever purged by hand; frames are stored as they are viewed, and Precache fills a range in the background (`gear-comp --precache`). Renders read it too. Folder and size limit in Settings (the least recently read frames go first), Clear in Settings or on the node.

---

## Assistant and automation

- **Edges by an add-on**: *Refine edges* of the Matte node and the high-quality subjects of an Auto Cryptomatte give an object's matte and the shot to an add-on's task (*ComfyUI* has one) and put the edges it draws back in the node. Erasing what a mask covers is a task of the same add-on, run by an Add-on Task node.
- **Assistant** panel that works with the assistant of your choice. Four providers today: Claude through a Claude account, Claude through an API key, any OpenAI-compatible service, or Ollama on a local server. New providers are added as they appear; the tools and the safety rules stay the same whichever model answers. The model works through typed tools (scene overview, node edits, keys, measurements, pixel picking, image comparison, highlighting) and can guide a user through the interface with spotlights and real clicks. A signed backup is written before its first edit and one undo reverts a whole answer.
- **External control**: when enabled by the user, Gear Comp exposes the same tools to outside agents through an MCP server (`gear-comp --mcp`), a command line (`gear-comp --call <tool> '{json}'`) and a headless agent mode. The commands add-ons bring are among them (`addon_commands` lists them, `addon_command` runs one), whether the add-on's panel is open or not; `panel` opens a panel or closes it.
- **Kernel node**: per-pixel GPU code (WGSL) written in the panel, loaded from a file or by an agent: inputs and settings are declared in the code and the panel builds its knobs from them; errors come back with line and column before anything runs; an Expression node converts to a Kernel in one click.
- **Add-on Task node**: runs a task of an add-on over a clip and serves the frames that come back; it goes by the name of the task chosen. The add-on *ComfyUI* (`gear.comfyui`, *Add-ons > Manage add-ons…*) runs ComfyUI workflows on the studio's server or on one it installs on this machine; its tasks (video upscaling, deblurring, restoration, a subject's matte…) decide the node's inputs and settings. The result is cached by the task, its settings, the range and the frames that went in. Until a run the node passes its first input through; on the farm `gear-comp` runs it first. Agents start and follow a run with `run_workflow` and `workflow_status`. Collect next to scene (`collect_workflow_result`) copies a result into `task_results/` beside the saved scene and reads it from there, so the scene opens it offline and after it moves.
- **Python scripting**: the `adam` package gives every agent tool to Python (`adam.tools`, `adam.Scene`, numpy pixels), in the Script Editor, from a terminal, in startup scripts, Scripts menu entries, script panels and event handlers, and on the farm (`gear-comp --script`). Agents run Python only when the user allows it (*Assistant > Let agents run Python scripts*).
- **GPU resilience**: a graphics card reset no longer ends the session silently: the scene is saved and Gear Comp offers to restart on it; a farm frame that hits a GPU failure is rendered again on a new device.

- **Farm rendering**: `gear-comp --scene shot.gcomp [--write NAME] [--frames 1001-1100x2 | 1001,1005,1010-1020] [--chunk A-B] [--skip-existing] [--gpu N | cpu] [--frame-timeout S]` renders a scene's Writes without the interface (over a Write's own range when `--frames` is not given), prints `Progress: NN%` and `Rendered: <file>` lines for Deadline / OpenCue (or `--json`), and exits with 0 (done), 1 (render error), 2 (bad arguments) or 3 (missing input file or frame, or 3D models that cannot be read); a missing or failing OpenFX plug-in is a render error (`--no-strict` renders anyway in both cases). `gear-comp --help` lists every option. `--set NODE.knob=value` and `--apply steps.json` (the agent tools as a list of steps, a Read included) change the scene first, each change told with its old and new value; `--save new.gcomp` writes the result, the scene given staying as it is unless it is the file named. A farm node without a graphics card renders on the processor (`--gpu cpu`, Mesa's lavapipe, almost every node computed in Rust): the same images, about twice a high-end card's time on a 20-core processor. Use `gear-comp --scene shot.gcomp --dry-run --paths-only --json` to list fixed destinations before allocating a device or staging plates. It needs explicit Write modes and ranges and skips input checks.
  With `--json`, timed `rendered` and `encoded` events include `prepare_s`, the wall time spent preparing full-frame inputs, Glow and flare reductions across the frame’s views. It is included in `seconds`. The separate `gpu_s` on image files covers evaluation of the output bands.
  Run `gear-comp --build-info` alone to record the tool name, version, commit and modification status as JSON. The last two are `"unknown"` unless the program was built with `GEAR_PACKAGE_BUILD=1`, in a Git checkout.
- **Independent image sequences** can opt in to `--overlap-output` to colour, encode and write one completed frame while the GPU evaluates the next. Budget host memory for one more image and its conversion buffers. Low reported memory switches the frame back to serial output. Keep the default serial mode if any frame reads a previous output. A JSON `frame` event may arrive before the preceding `frame_done`. Publications, skips and completions stay in order. A failure prevents later frames from publishing. Movies, multi-file frames, dry runs, hooks, timeouts, stop files and dispatch logging keep their serial path.
- **Render queue**: `gear-comp --worker <folder>` makes a render machine watch a queue folder on shared storage, with nobody at it ([docs/render-queue.md](docs/render-queue.md), the format Gear Render shares). A workstation, an agent or a script drops one job file there (Render > Send to farm…, or the `farm_submit` tool; `farm_status` lists the jobs, their progress and the workers with their cards' free memory); a worker takes it by an atomic rename, starts it on the first card with enough free memory (or the card asked for), keeps its status up to date frame by frame and moves it to done/ or failed/. Dropping `cancel/<id>` stops a job between frames; a job whose worker went silent for 5 minutes is taken over by another, the frames already written skipped. Security: a job's `args` may carry only flags that shape the render (`--views`, `--step`, `--chunk`, `--strict`, `--no-strict`, `--skip-existing`, `--frame-timeout`, `--ocio`, `--pool`); `--script` and any other flag are refused, so a file dropped in the queue cannot make a render machine run code or reach another machine, and a scene or OCIO config on a network machine the worker does not trust is refused as well.

---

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
python/adam            the Python package: Gear Comp's tools for scripts, the script host
data/                  shipped data: ACES OCIO config, film library, PSFs, camera database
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

---

## Rules of the house

- Never commit a camera SDK (Blackmagic RAW, RED), test clips, footage, executables or installers. The `.gitignore` enforces most of it; the rest is on you.
- Third-party licences are listed in `THIRD-PARTY-NOTICES.html`, generated from `Cargo.lock` by `tools/notices` (the add-on's: `addons/ai-models/THIRD-PARTY-NOTICES.html`, with `--ai-models`). Any new shipped component goes in it.
- Interface and engine texts are written in English; the other languages come only through the i18n dictionaries.

## Licence

Gear Comp is under the [Apache License 2.0](LICENSE). Copyright 2026 Gear Productions.

- Whoever passes the program or its source on, changed or not, keeps the copyright notices and
  the [NOTICE](NOTICE) file with it: that is how the credit to Gear Productions travels.
- The names "Gear Comp" and "Gear" and the logos are not covered: a changed version takes
  another name.
- `crates/gear-raw` is under the LGPL-2.1-or-later, with its own licence file. Third-party
  components keep their licences (`THIRD-PARTY-NOTICES.html`).
- Add-ons are separate works with their own licences; closed ones exist.
