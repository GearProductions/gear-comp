# Building Gear Comp

Gear Comp builds and runs on Windows 10 / 11 x64, Linux (x86_64 and aarch64) and macOS
(Apple silicon and Intel). The Windows steps were checked on a machine that had never built Gear Comp; Linux and macOS
are in [Linux and macOS](#linux-and-macos) below.

## Short version (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File tools\setup_dev.ps1 -Build
C:\adam-target\release\gear-comp.exe
```

`setup_dev.ps1 -Build` fetches dependencies into `C:\adam-deps`, builds Gear Comp and its
OpenFX host, then builds and stages [the AI models add-on](#the-ai-models-as-an-add-on)
under `release\addons`. Repeat after `cargo clean`. Without Python, setup skips the add-on
and needs libclang already installed.

After that, `cargo build --release -p gear-comp` from the repository root or `run.bat` (builds,
then opens Gear Comp) are enough.

`gear-comp` opens the window with no arguments or a single file. Use `gear-comp --scene shot.gcomp`
to render without opening the window. `gear-comp --help` lists both sets of options.
For a render machine, `cargo build --release -p gear-comp --no-default-features` leaves out the
window and its libraries. The program keeps the same name. To include shared sessions in the
desktop build, use `cargo build --release -p gear-comp --features corpo`.

## What you need installed

| Tool | Why | Check |
|---|---|---|
| Rust 1.99, MSVC toolchain (rustup installs it from `rust-toolchain.toml`) | everything | `cargo --version` |
| Visual Studio 2022 C++ build tools | the linker, and the C code of a few crates | workload *Desktop development with C++* |
| Python 3 | install libclang and package the add-on | `py -3 --version` |

A GPU with Vulkan or DX12. `WGPU_BACKEND=dx12` / `vulkan` forces one.

## Where things live

| Path | What | Set by |
|---|---|---|
| `C:\adam-target` | cargo's target dir (sources can sit on a slow share) | `.cargo\config.toml` `[build] target-dir` |
| `C:\adam-deps\ffmpeg-n9.0-latest-win64-lgpl-shared-9.0` | FFmpeg 9 LGPL shared build (the FFmpeg-Builds project), pinned to `n9.0.2-39-g7adfbe40dc` (the DLLs the packages ship): headers, import libs, DLLs | `config.toml` `FFMPEG_DIR` |
| `C:\adam-deps\libclang\clang\native` | `libclang.dll` (pip package `libclang`, installed with `--target`) for `ffmpeg-sys-next`'s bindgen | `config.toml` `LIBCLANG_PATH` |
| `C:\adam-deps\cameras.xml` | the camera list of RawSpeed (CC-BY-SA 3.0) | copied next to the exe as `data\cameras.xml` |
| `C:\adam-deps\ocio\config.ocio` | ACES 2.0 CG config for OCIO 2.4 (ASWF `cg-config-v3.0.0_aces-v2.0_ocio-v2.4`) | copied next to the exe as `data\ocio\config.ocio` |

An environment variable of the same name overrides the `[env]` values of `config.toml`.
Caution: when `LIBCLANG_PATH` is set, clang-sys looks **only** there, so a wrong value fails
the build even when libclang is installed elsewhere.

## Run-time files next to the exe

`gear-comp.exe` looks for shipped files in, in order: its own folder, `GEAR_COMP_INSTALL`, then an
`Adam-install` folder beside one of its parent folders.

| File | Without it |
|---|---|
| `avcodec-63.dll`, `avformat-63.dll`, `avutil-61.dll`, `swscale-10.dll` (+ the other FFmpeg DLLs) | **gear-comp.exe does not start at all** (no window, no message): they are linked at load time |
| `data\ocio\config.ocio` | starts; colour management off, with a message |
| `data\caustics\` (from the repository's `data\caustics`) | Caustics node unavailable |
| `data\psf_lib\` (or `GEAR_COMP_PSF_LIB`) | Flare without its PSF library |
| `data\cameras.xml` (or `GEAR_COMP_CAMERAS_XML`) | camera RAW: each camera's crop from the camera database (without it, the decoding library's crop) |
| `runtime\python\python.exe` (or `GEAR_COMP_PYTHON`: a Python with `usd-core` and numpy) | no USD cameras / geometry, no Caustics bake |
| `runtime\lavapipe\vulkan_lvp.dll` (or `GEAR_COMP_LAVAPIPE`: its folder) | no rendering on the processor on Windows (see "Rendering without a graphics card") |

`setup_dev` puts the camera list beside the exe. `python tools/package_python.py <folder>` makes the
bundled Python: `GEAR_COMP_PYTHON=<folder>\python.exe` (`<folder>/bin/python3`) lends it to a development build. The PSF library
is not in the repository and not in the packages: on a machine whose Gear Comp has it, `GEAR_COMP_PSF_LIB` names its folder.

## Scripting: Python and kernels

Scripts run in a separate Python process (the script host), never inside Gear Comp: a crash or an
endless loop in a script cannot take Gear Comp down (Stop restarts the host).

| What | Where |
|---|---|
| The Python that runs scripts | `GEAR_COMP_PYTHON`, otherwise the bundled `runtime\python` |
| The `gear_comp` package | `GEAR_COMP_PYTHON_PACKAGE`, otherwise `python\gear_comp` next to the exe (staged by `setup_dev`), otherwise the source tree's `python` |
| User scripts | `%APPDATA%\GearComp\scripts` (`~/.config/gear-comp/scripts`): `startup.py`, `menu\…\Name.py` |
| Studio scripts | each folder of `GEAR_COMP_SCRIPTS` (a PATH-style list): `startup.py`, `menu\`, `farm.py` |
| Script Editor state, panels | `%LOCALAPPDATA%\GearComp\script_editor.json`, `script_panels.json` |
| Images exchanged with scripts | `<cache>\exchange\` (`.npy`) |

`gear_comp.pixels` and `gear_comp.show` need numpy (the bundled Python has it). A development machine
without the bundled Python can set `GEAR_COMP_PYTHON` to any Python 3.9+; without numpy only the
pixel functions are missing.

After a change to the agent tools (`agent::tool_specs`), regenerate the Python wrappers from
the repository root: `GEAR_COMP_BLESS=1 cargo test -p adam-engine python_api`. The package's own tests:
`python -m unittest discover -s python/tests` (standard library only, no Gear Comp needed).

Kernels are checked without a GPU: `gear-comp --check-kernel file.wgsl [--json]`.

GPU failures: `GEAR_COMP_GPU_TIMEOUT=<seconds>` (default 60) bounds every wait on the GPU. For tests,
`GEAR_COMP_TEST_DEVICE_LOSS` simulates a lost device (`after:<s>` / `mark:<s>` in the window,
`once` / `always` on the farm). After a loss Gear Comp writes the scene's backup and its restart
reopens it (`GEAR_COMP_RECOVER`, set by Gear Comp). The farm renders the failed frame again once on a new
device, with the graph as it was (changes made by `--script` hooks kept), not the scene file.

## Rendering without a graphics card

Every node runs as a compute shader through wgpu, so Gear Comp renders on any Vulkan device,
including **lavapipe**, Mesa's Vulkan driver that computes on the processor. The images are the
same as on a card (mean difference 1e-6 on a 1080p comp). lavapipe alone is slow: 1.1 to 1.3 s a
frame on a 20-core i7-14700K against 0.14 s on an RTX 5090 for a grade, blur, glow, transform,
sharpen and merge at 1080p, and its first frame compiles every kernel it meets (2.5 s there).
So on the processor the kernels are computed in Rust instead
(`adam_engine::native_cpu`: 72 of the 76, every node but Flare, Noise, Decal and the 3D render's
meshes), in the tile pool's own memory, with the same images (a half's last bit; the transform's
1/64-pixel positions, the 3D render's sample coverage at the edges and a few hue and arcsine
corner cases here and there, as between two cards). Each one is 1.2 to 17 times faster than
through lavapipe; that comp takes 0.28 s a frame, twice the card, the first frame 0.5 s. Much more
when other programs keep the processor busy (8.6 s a frame was measured through lavapipe on the
same machine under load). On a graphics card none of this runs: the pool and the kernels are the
same as before (a test makes sure). `GEAR_COMP_NATIVE=0` sends every kernel through lavapipe,
`GEAR_COMP_NATIVE_SKIP=k_blur,k_warp` only those (to find which Rust kernel a difference comes from);
`GEAR_COMP_DISPATCH_LOG=sync` prints the time of each kernel.

The Rust kernels follow the WGSL ones line by line (`native_cpu/mod.rs` says how to add one).
When the WGSL of one of them changes, `cargo test -p adam-engine native_cpu` fails until its Rust
follows (no GPU needed). `cargo test -p adam-render --test native_cpu` compares them with
lavapipe: the most used ones by default (a few seconds), `GEAR_COMP_TEST_NATIVE=quick` every kernel
(about 40 s, the Linux CI job runs it), `full` every mode and filter, `bench` the time of each
kernel per tile against lavapipe; `GEAR_COMP_TEST_NATIVE_CASES=Bokeh,Merge` keeps some cases only.

```powershell
gear-comp --scene shot.gcomp --gpu cpu        # or GEAR_COMP_GPU=cpu
gear-comp --list-gpus                         # the last line, cpu:, is the processor device
```

In the window: Settings > Memory > *Run on the processor instead of the graphics card* (from the
next start). A machine with no card at all opens and renders on the processor by itself.

On Windows the shipped processor driver can fail at the first window presentation
(`vkQueuePresentKHR` returns `ERROR_MEMORY_MAP_FAILED`) even when it renders a Write successfully.
Gear Comp shows its 8-bit window frames through Windows GDI. Each window renders to a texture,
reads it back on the processor and reuses the buffer until the window size changes. A screen
capture reads the same frame. The extra copy costs time and memory on this driver. Graphics
cards, WARP and renders without a window keep their existing paths.

To check the window on a Windows desktop, set `GEAR_COMP_GPU=cpu` in a fresh shell. Open a copy with
`gear-comp --background --home test-home --open shot.gcomp --capture test-window --frames 1-3 --exit`.
Use new output folders and a scene that has those three frames. Expect exit code 0,
`complete: true` and all three frame numbers in `test-window/capture.json`. Inspect the PNGs.
Repeat with `GEAR_COMP_GPU=0` and fresh folders for the graphics card.

Where lavapipe comes from:

| System | lavapipe |
|---|---|
| Windows | shipped: `runtime\lavapipe\vulkan_lvp.dll` (mesa-dist-win's build, pinned and checked in `setup_dev.ps1`, staged beside the exe). The Vulkan loader (`vulkan-1.dll`) comes with any graphics driver; a machine with none (a CPU-only cloud instance) needs the [Vulkan Runtime](https://vulkan.lunarg.com/sdk/home#windows) of LunarG. Run as a normal user: in a program run as administrator the loader only takes the drivers listed in the registry (`HKLM\SOFTWARE\Khronos\Vulkan\Drivers`), not the one shipped |
| Linux | the distribution's Mesa Vulkan drivers: `mesa-vulkan-drivers` (Debian, Ubuntu, Fedora), `vulkan-swrast` (Arch); `setup_dev.sh --system` installs them |
| macOS | none |

On the processor the wait for one frame's work is 600 s instead of 60 (`GEAR_COMP_GPU_TIMEOUT`
decides), and the tile pool lives in the machine's memory: a quarter of it by default, never more
than half, whatever `--pool` asks. Microsoft's own software device (WARP, "Microsoft Basic Render
Driver") is used only when lavapipe is missing: Gear Comp's shaders did not finish a 1080p frame there
in half an hour.

## Format plugins

A format plugin is a dynamic library that opens clips Gear Comp does not read itself, and hands
their frames over as a camera mosaic (developed by Gear Comp) or as RGB half floats. The
interface is the viewer's, so one library serves both applications: `vendor/iris-plugin`
is a copy of the viewer's crate (`vendor/GEAR_VIEW_REV` says of which revision), and its
`src/lib.rs` (module `abi`) is the reference for a plugin written in another language.

- Gear Comp carries no reader for camera clip formats such as Blackmagic RAW and RED R3D, and
  builds against no camera SDK: a plugin reads them. With no plugin for one of these two, the
  Read says that a format add-on is needed and where its library goes. Gear publishes no add-on
  for these formats at this time.
- A library reaches Gear Comp in two ways. The quick way, for a library you build or are
  handed: put it in a `plugins` folder beside `gear-comp`, or anywhere, listed
  (files or folders, separated like `PATH`) in `GEAR_COMP_PLUGINS`. The packaged way, for a library
  that is installed, updated and removed like a program: an add-on (see [Add-ons](#add-ons)),
  which says who publishes it and serves every Gear application that has the interface from
  one install. The `plugins` folder is read first, then `GEAR_COMP_PLUGINS`, then the add-ons.
- Libraries are loaded the first time a clip or the list of readable extensions is needed.
  Libraries built for interface 3 and for interface 2 both load. One that cannot be used (not
  a plugin, another interface version) is skipped, with a line on stderr.
  `format_plugins::status()` gives the places searched, the libraries in use (each with its
  add-on, if it came from one) and the skipped ones with their reasons. *Add-ons > Manage add-ons…*
  shows them in the window, `gear-comp --list-addons` and the `format_plugins` example print
  them.
- Proxies and playback at reduced size: a clip whose plugin reads reduced sizes itself
  (interface 3) is asked for them; otherwise a mosaic is reduced from its samples without the
  demosaic, and an RGB clip is read in full and reduced. A clip's details say how many reduced
  sizes its plugin reads.
- A file whose extension a plugin lists is a clip: the timeline takes its frames, the picture
  comes in linear ACEScg, and there is no input space to choose. It is converted from the space
  the plugin declares: a linear one (ACES2065-1, ACEScg, Rec.709, P3-D65, Rec.2020, ARRI Wide
  Gamut 4) or, for RGB frames, an encoded space the Read already decodes (sRGB, Rec.709 video,
  ARRI LogC3 and LogC4, Sony S-Log3 with S-Gamut3 or S-Gamut3.Cine). A clip in any other space
  is refused, with the space's name. Gear Comp's own picture readers (EXR, PNG, JPEG, TIFF, DPX, PSD, camera
  RAW photos) come first; for an extension the movie decoders also read, the plugins are asked
  first and a file none of them takes goes to the decoders.
- A numbered pattern (`shot.####.ari`) of files a plugin reads is one clip: the interface knows
  no pattern, a clip is opened from one file, and a plugin for a format of one file per frame
  opens the whole series from any of them. The Read keeps the first file there is. A plugin
  that gives one frame per file shows that frame only.
- Of what else a clip declares: its bound on reads at once is kept, by the read-ahead too
  (which starts its frames in order); pixels that are not square are said in the clip's details
  and the picture is shown as stored (a Read has no pixel aspect setting); the lines a plugin
  sends for one frame, its camera looks and its read statistics are not shown. The comment at
  the top of `format_plugins.rs` says why, field by field.
- A plugin runs inside Gear Comp: only install libraries you trust.
- The code is `crates/adam-engine/src/format_plugins.rs` (loading, calls, colour) and
  `format_plugins/develop.rs` (mosaic development, the viewer's pass). `crates/adam-format-testplugin`
  is a small plugin with known values, built and loaded by the tests
  (`cargo test -p adam-engine --test format_plugins`, `cargo test -p adam-render --test
  format_plugin_read`: no graphics card). `cargo run --release -p adam-engine --example
  format_plugins -- <file> --frame N [--level L] [--npy out.npy]` says what the plugins make of a
  file, times a read at full or reduced size and writes the frame for comparison.

## Add-ons

An add-on is a folder with a manifest (`addon.toml`) that says what it is, who publishes it and
what it gives to which Gear application. It travels as one `.gearaddon` file. The format, the
folders add-ons are found in and the checks made on a package are the same for every Gear
application: they come from the crates `gear-addon` and `gear-addon-live`, copied into `vendor/`
(`vendor/GEAR_ADDONS_REV`). Their guides: [making an add-on](vendor/gear-addon/docs/ADDONS.md) and
[jobs](vendor/gear-addon-live/docs/JOBS.md).

- Gear Comp's own part is `crates/adam-engine/src/addons.rs`. It uses these kinds of entry:
  - `format`: the library joins the [format plugins](#format-plugins);
  - `ofx`: the bundle's folder joins the folders searched for OpenFX plug-ins, after
    `OFX_PLUGIN_PATH` and the system's folder;
  - `scripts`: the folder joins the script folders, after yours and those of `GEAR_COMP_SCRIPTS`
    (its `startup.py`, `menu/` and `farm.py` count as theirs do);
  - `helper`, for the slots `matte.model`, `crypto.model`, `edges.model` and `tracker.guide`:
    the program runs the AI models in its own process ([The AI models as an add-on](#the-ai-models-as-an-add-on));
  - `program`: the nodes, panels and commands of a program that runs beside Gear Comp;
  - `data`: folders of plain files. For the slot `gear-comp.toolset`, toolsets (`.gcomptoolset`);
    for `gear-comp.gizmo`, gizmos (`.gcompgizmo`). They show in the Node menu and the Tab search
    beside yours and the studio's, with the add-on's name.

  The kind `models` and any other slot are listed and not used yet.
- Add-ons are looked for in the folders of `GEAR_ADDONS` (for development), in an `addons`
  folder beside the program (what ships with it), and in the per-user folder shared by all
  Gear applications, where installs go: `%LOCALAPPDATA%\Gear\addons`,
  `~/Library/Application Support/Gear/addons`, `~/.local/share/gear/addons`.
- They are read once, when the program starts: a library in use cannot be swapped under a
  running program. What is installed, removed or switched off afterwards takes effect at the
  next start. `GEAR_COMP_NO_ADDONS=1` leaves add-ons out.
- *Add-ons > Manage add-ons…* lists them: version, publisher, what each gives Gear Comp, where it came
  from, whether it names its source code ("binary only" when it does not), whether it is in
  use and why not. It installs a package file after showing what the package is, switches an
  add-on off and removes one. It also lists the format libraries found outside add-ons and
  every library that was skipped, with its reason.
- With `GEAR_ADDON_INDEX` set to the address of an index of published add-ons, the same window
  lists what is published there for this Gear Comp on this system and installs from it. No
  address is built in: without the variable nothing is fetched.
- `gear-comp --list-addons [--json]` prints the add-ons and the format libraries without a
  window or a graphics card: the check of an install on a render node.
- An add-on's library or program runs with your rights, inside Gear Comp for a format library.
  Every add-on is delivered as it is, without warranty, Gear's own included. Install only what
  you trust.

Making an add-on from a format library takes a folder and a manifest:

```
my-reader/
  addon.toml
  bin/my_reader.dll
```

```toml
manifest = 1

[addon]
id = "acme.my-reader"
category = "formats"
name = "My reader"
version = "1.0.0"
publisher = "Acme"
license = "Proprietary"

[[provides]]
kind = "format"
apps = ["gear-comp", "gear-view"]
[provides.files]
windows-x86_64 = "bin/my_reader.dll"
linux-x86_64 = "bin/libmy_reader.so"
```

Sharing toolsets and gizmos takes no code: save them in Gear Comp (*Node > Toolsets > Save selection
as toolset…*, *Save as gizmo* in a group's panel), copy the files from the settings folder
(`toolsets`, `gizmos`) into the add-on's, and name the folders:

```toml
manifest = 1

[addon]
id = "acme.looks"
category = "presets"
name = "Acme looks"
version = "1.0.0"
publisher = "Acme"
license = "MIT"

[[provides]]
kind = "data"
apps = ["gear-comp"]
slot = "gear-comp.toolset"
path = "toolsets"

[[provides]]
kind = "data"
apps = ["gear-comp"]
slot = "gear-comp.gizmo"
path = "gizmos"
```

While you work on an add-on, `GEAR_ADDONS` set to its folder (or to a folder that holds several) is
enough: no packing, no install. To hand it over, make it one file (written beside the folder unless a
second argument says where):

```powershell
cargo run --release -p adam-ai-helper --no-default-features --example pack_addon -- D:\work\my-reader
# writes D:\work\acme.my-reader-1.0.0-windows-x86_64.gearaddon, makes the checks an install makes, prints its sha256
```

The package is installed from *Add-ons > Manage add-ons… > Install from a file…*.

Tests: `cargo test -p adam-engine --lib addons` (each kind, switched off, a later version, an
install: temporary folders) and `cargo test -p adam-engine --test addons` (an add-on around the
test format plugin, found through `GEAR_ADDONS`, reads a clip). A build's test programs never
read the computer's add-ons; `GEAR_COMP_NO_ADDONS=0` brings them back for a test that is about
them.

## The AI models as an add-on

On Windows the installer bundles `gear.ai-models`. Its helper `gear-comp-masks` runs the
Matte and Auto Cryptomatte models, the subjects' edge model and the trackers' guide.
Only the helper links ONNX Runtime and uses DirectML. Gear Comp starts one process per model.

Without the add-on, scenes load and save unchanged. Stored mattes, Cryptomatte files and tracks
still render, other add-ons can draw edges, and trackers use correlation. The panels offer
*Manage add-ons…*. Headless `--track-mattes` and `matte_track` need the add-on and model
files to compute new mattes.

The window checks availability in `addons_ai.rs`. Standalone builds of `adam-matte` and
`adam-track` keep their `onnx` feature; each `net` there prefers a registered helper, else the
built-in model when the crate has it. For real-model `adam-render` examples and tests, set
`GEAR_ADDONS` to the add-ons folder or `GEAR_COMP_AI_HELPER` to the helper executable.

- The helper answers model calls (`matte.load`, `matte.encode`, `matte.attend`,
  `matte.decode`, `matte.remember`, `matte.restore`, `matte.ptr_pos`; `crypto.load`, `crypto.encode`,
  `crypto.decode`, `crypto.encode_clic`, `crypto.decode_clic`, `crypto.matte`; `edges.load`,
  `edges.run`; `guide.load`, `guide.step`; and a `release` for each group) over the shared
  add-on crate's helper protocol. It reads and writes one JSON document per line,
  with an offset, type and shape for each array. Both sides keep one file open in the session
  folder. Each call writes its inputs together, then the helper reuses the space for the
  answer. Use matching builds of Gear Comp and the helper.
- Matte keeps the encoded frame, fused features, memory tokens and position encodings in the
  helper under numbers. The helper adds the first key's no-memory embedding itself. For a follow,
  Gear Comp names each memory and its temporal position in order. The helper consumes the
  fused features in the decoder. A memory's tokens (1 MiB) come back once for recovery, and
  the base position encoding comes back only with the first memory. After a restart Gear Comp
  restores just the memories needed and their positions on first use.
- Auto Cryptomatte's tensors and last click features and the guide's recurrent state also stay
  in the helper. Dropping a value in Gear Comp releases its number at the next call.
- One process per loaded model: it starts when the model loads and ends when the model is
  dropped, so the graphics card's memory is given back when it is today. A helper that dies
  while it answers, hangs (5 minutes of silence for a load, 3 for a frame, 15 for the edge model
  on the processor) or writes something that is not an answer is an error in the node's panel,
  as a model that fails; the next call starts it again once and loads the model again. A helper
  that ended between two frames is started again the same way with no error: a Matte follow
  goes on with the same mattes, since Gear Comp keeps what it follows by and a frame's features
  are made and used within that frame.
- Who knows what: `adam-engine/src/addons.rs` lists the programs add-ons give for the four slots
  (`helpers`), without knowing the models; `adam-view/src/addons_ai.rs` hands each one to the
  model crates (`adam_matte::helper::set_helper`), which do not know what an add-on is.
- The model files stay where they are looked for today (`models\matte`, `models\aicrypto`,
  `models\birefnet`, `models\track`, beside Gear Comp or in its data folder): Gear Comp finds
  the folder and tells the helper.
- A model that is not there is downloaded from its node's panel (Download), into the data
  folder: the Matte node's two models, the Auto Cryptomatte's with its HD edges, the subjects'
  edge model and the trackers' two guides. They come from the `models` folder of Gear's model
  repository on Hugging Face, each with the licence files kept beside it there; the address,
  the models and their files are in `crates\adam-view\src\model_files.rs` and nowhere else.
  `GEAR_COMP_MODELS_URL` replaces the address (a studio's own copy of that folder). The repository is
  public: no account is needed. Without the add-on, Gear Comp downloads no models.

Two build commands, never one. Cargo gives the crates of a single build command the union of
the features asked for, so building the helper together with Gear Comp would put ONNX Runtime
in the window and the engine in the helper.

```powershell
cargo build --release -p gear-comp
cargo build --release -p adam-ai-helper

# the proofs (ort is a Windows-only dependency: name the target)
cargo tree --target x86_64-pc-windows-msvc -e normal -p gear-comp -i ort        # no such package
cargo tree --target x86_64-pc-windows-msvc -e normal -p adam-ai-helper -i ort   # ort, through adam-matte and adam-track
cargo tree --target x86_64-pc-windows-msvc -e normal -p adam-ai-helper -i adam-engine  # no such package
```

`pack.py` builds the helper separately and stages its manifest, executable, DirectML.dll and
licences. Use `--no-build` to reuse a release build. With `--into`, point to the `addons`
folder beside Gear Comp. Archive builds require the `gear-addon` CLI described above.
Install an archive from *Add-ons > Manage add-ons…*.

```powershell
python addons\ai-models\pack.py --into "C:\adam-target\release\addons"
python addons\ai-models\pack.py  # <target dir>\addons\gear.ai-models-<version>-windows-x86_64.gearaddon
```

Tests need no model and no graphics card. `gear-comp-masks --stand-in` (or `GEAR_COMP_AI_STAND_IN=1`
in its environment) answers with small arithmetic that has the models' shapes
(`adam_matte::serve::standin`, `adam_track::serve::standin`):

```powershell
cargo test --release -p adam-ai-helper --no-default-features -- --skip aiserver::server
cargo build --release -p adam-ai-helper --no-default-features --bins --example transport
cargo run --release -p adam-ai-helper --no-default-features --example transport
```

- `tests/transport.rs`: each function of the four `net` modules through the helper, compared to
  the bit with the same arithmetic done in the test; what the helper keeps is let go; a helper
  that dies, hangs or writes something else gives an error, then works again.
  A 30-frame follow matches the in-process stand-in with and without a restart, and the number
  of arrays kept stays bounded.
- `tests/addon.rs` registers the stand-in and runs a Matte click and follow, an Auto Cryptomatte
  analysis, a subject's edges and a tracking run. It also checks the "not installed" answers
  before registration.
- `examples/transport.rs` reports median call and frame times after subtracting the stand-in's
  arithmetic, plus array bytes in both directions. It uses 41 followed frames, both guide
  resolutions, a four-prompt analysis and a 2048-square edge picture. Startup is excluded.
- To see the plumbing in the window with no model: `python addons\ai-models\pack.py --stand-in --into test-addons`,
  then start Gear Comp with `GEAR_COMP_AI_STAND_IN=1` and `test-addons` in `GEAR_ADDONS`.
  The panels come back; anything that would compute answers with the stand-in's arithmetic, so
  do not judge a picture by it. Never ship that package.

With the real models (they run on the graphics card: only on a machine whose card may be used,
and never in CI), two checks, each asked for by name:

```powershell
# each function of the Matte model and of the guide, in this process and through the helper
$env:GEAR_COMP_AI_MODELS = "C:\models"   # holds matte\<name> and track\<name>
cargo test --release -p adam-ai-helper --test real -- --nocapture

# whole passes on a synthetic shot, written to a folder; then two folders compared
cargo run --release -p adam-ai-helper --example real_pass -- C:\models out\local 40
cargo run --release -p adam-ai-helper --no-default-features --example real_pass -- C:\models out\helper 40 --lifecycle
cargo run --release -p adam-ai-helper --example real_pass -- --compare out\local out\helper
```

The second `real_pass` has no ONNX Runtime: it finds the add-on's program through `GEAR_ADDONS`
as Gear Comp does (or takes the one `GEAR_COMP_AI_HELPER` names), and `--lifecycle` also kills the
programs to see them start again. With seven memories and sixteen pointers, a followed frame
moves about 2.4 MB of arrays besides the 12.6 MB picture. In one Windows release run of the stand-in,
median transport took 19.1 ms per followed frame, including 11.0 ms for encode. Excluding
encode, the median was 8.0 ms. Guide steps took 0.3 ms at 256 and 2.3 ms at 512. These
figures depend on the machine and exclude model execution. Use the real passes above to
measure performance on a graphics card.

## The Add-on Task node

It runs a task of an add-on (`workflow/` in `adam-engine`): the server, the models and the
workflows are the add-on's business (`gear.comfyui`, its own repository). Its tests use a
small add-on of their own, `crates/adam-render/examples/task_addon.rs`.

## Reports and the update notice

Help > Send a report… and the notice of a newer release are in `adam-view/src/beta.rs` and
`beta/open.rs`. The program posts nothing and needs no account:

- **Reports.** The user writes the report, sees the facts that go with it (version, system, GPU,
  RAM, scene name if ticked), then copies it or opens the project's new-issue page with title
  and text filled in. The log is never part of it: *Save the log…* writes it to a file to read
  first.
- **Update notice.** The repository's releases, read from the public API without a token, once
  per launch. A private repository or no network: nothing is shown.

The repository it talks to is `GearProductions/gear-comp`. Another one (a fork) is named at compile time, with no source change:

```powershell
$env:GEAR_COMP_REPO = "owner/name"; cargo build --release -p gear-comp
$env:GEAR_COMP_REPO = "";           cargo build --release -p gear-comp   # no update check, no issue page
```

`GEAR_COMP_SHOW_BETA=report,form,update` shows the report window, a filled form and the update notice
without any network, for screenshots (`update-now`, `update-running`, `update-ready` and
`update-failed` show the notice's other states; none of them can install anything).

### Updating from the program

The notice of a newer release always has the link to the release's page. On Windows it also
has *Update now* when the running copy can vouch for what it would run. The code is
`adam-view/src/update/` (no window: the release's files, the download, the checks, running the
installer; written to move to a crate shared with the other Gear applications) and
`adam-view/src/update_ui.rs` (the notice).

What happens on *Update now*:

1. The installer is downloaded into `%LOCALAPPDATA%\GearComp\cache\update`, 8 MB at a time. The
   notice shows the progress and a Cancel button; a connection that drops, a cancel or Gear
   Comp closed half-way keep what was received, and the next try goes on from there.
2. The file is checked, in this order: its size, its SHA-256 when the release gives one, that
   Windows accepts its signature, and that its signer has the same certificate subject as the
   signer of the running `gear-comp.exe`. A file that fails is removed and never run; the
   notice says which check failed.
3. *Install and restart* asks what quitting asks (unsaved changes, renders), starts the
   installer and closes Gear Comp. The installer runs with `/SILENT /NORESTART
   /CLOSEAPPLICATIONS`: its progress window only, the choices of the first install kept. Gear
   Comp starts again when the installer has succeeded.

There is no *Update now*, only the link (its hover text says why), when:

- the running program is not signed, or Windows does not accept its signature: there is no
  publisher to compare an installer with. Nothing switches this off: no setting, no variable,
  no file. A build from the sources is in this case;
- the running copy is not the one the installer put in place (a portable folder, a build): the
  installer would update another copy. This is read from Windows' list of installed programs
  (`InstallLocation` of the installer's `AppId`);
- the release has no installer (next list);
- the system is Linux or macOS.

*Settings > Check for updates at startup* (on by default) switches the check off: no request is
made at all. Agents cannot click *Update now*, *Try again* or *Install and restart*
(`click_ui` refuses: user only).

**What a release must carry for *Update now* to appear and work:**

- a file named exactly `GearComp-Setup.exe` among the release's files, once, fully uploaded
  (a draft is ignored; the newest release that is not a draft is the one offered, pre-releases
  included);
- that installer signed (Authenticode, with a timestamp) by the same publisher as the
  `gear-comp.exe` already installed on the user's machine: the same certificate subject, to
  the byte. A renewed certificate with the same subject is the same publisher; a subject that
  changes (another legal name, another address in it) is another one, and the users of the
  older version get the link instead of *Update now* for that one update;
- `gear-comp.exe` itself signed, inside the installer: it is what the next update is compared
  with;
- the installer's `AppId`, per-user install and `InstallLocation` as they are in
  `installer\adam.iss` today.

The SHA-256 is read from the release's list (`digest`), which the site fills in by itself.

Two things in `installer\adam.iss` that the update relies on or works around:

- its `[Run]` entry starts Gear Comp from the wizard's last page only (`skipifsilent`), and
  `RestartApplications=no`: a silent install does not start the program again. So the update
  runs the installer through a one-line command that starts `gear-comp.exe` after an installer
  that ended with success (`update/install.rs`, `command_line`). An installer that started the
  program itself after a silent update would let that command go.
- `AppPublisher=Gear Productions` is what Windows shows in its list of installed programs; the
  name on the signature is what the security prompts show.

## Things that look broken but are not

- **First launch of a fresh build: about 20 s with no window and "Not responding"** (seen with
  a release build on an RTX machine). Wait; the window appears.
- **No window on the screen you are looking at.** With several monitors, check the others.
- **`warning: assets/splash.png missing`.** The splash image is not in the repository
  (`*.png` is git-ignored). The build embeds it when present; otherwise the splash screen is
  a plain background.
- **`warning: unused import: anyhow`** in two examples. Harmless.

## Things that are broken, and the fix

| Symptom | Cause | Fix |
|---|---|---|
| bindgen panics in `ffmpeg-sys-next`'s build script: unable to find libclang | `LIBCLANG_PATH` points where there is no `libclang.dll` | `setup_dev.ps1`, or set `LIBCLANG_PATH` to a folder with it |
| `ffmpeg-sys-next` fails, missing `libavcodec/avcodec.h` | FFmpeg not at `FFMPEG_DIR` | `setup_dev.ps1` |
| Link errors on `av*` symbols, or the exe exits on start with a DLL error | FFmpeg of another major version | It must be the **n9.0** build (`avcodec-63.dll`), the one pinned in `setup_dev.ps1` |
| `setup_dev`: FFmpeg could not be downloaded | No network, or the pinned 9.0 build gone (the FFmpeg-Builds project keeps a month's last build about two years: expected late in 2028) | `setup_dev.ps1 -FfmpegZip <copy of the archive>`; on Linux, a copy of the `.tar.xz` in the dependencies folder. Past that date the pin has to move: FFmpeg 9.1 needs `ffmpeg-next` 9.1.0 and `ffmpeg-sys-next` 9.1.1 (the 9.0 bindings do not build against its headers); that pair also builds against 9.0.2 |
| `setup_dev.ps1`: FFmpeg "present, but version ..." | an older or newer FFmpeg in `C:\adam-deps` | delete that folder and run the script again, so the build uses the DLLs the packages ship |
| `LINK : fatal error LNK1104: cannot open file ...gear-comp.exe` | Gear Comp is running, Windows locks the exe | Close Gear Comp, or build elsewhere: `$env:CARGO_TARGET_DIR="C:\adam-target2"` then `setup_dev.ps1 -Build` |
| Double-clicking the exe does nothing | FFmpeg DLLs not next to it | `setup_dev.ps1` (no `-Build` needed) |

**Session log.** Gear Comp keeps a log per day in `logs\gear-comp-YYYY-MM-DD.log` of the data folder
(`%LOCALAPPDATA%\GearComp`, `~/.local/share/gear-comp`, `~/Library/Application Support/GearComp`; *Help > Open
log folder*): version, system, GPU and OCIO config at startup, every status-bar message, file read
errors, renders with their timings, and the path of crash and out-of-memory reports (`crash.txt`).
The last 14 days are kept. Attach the day's file when reporting a problem.

## Tests

`cargo test -p adam-engine`, `-p adam-view`, `-p adam-render`, `-p gear-comp`, `-p adam-collab` from
the repository root (with `GEAR_COMP_PYTHON` set, the script-host and farm-hook tests run too; without a Python
they say so and skip). Tests marked `#[ignore]` need the network, a studio server or a user account; their
doc comments say how to run them. `crates\adam-render\examples\*_check.rs` are visual and
numeric checks run by hand (`cargo run --release -p adam-render --example <name>`).

`cargo test -p adam-ofx` builds the test OpenFX plug-ins (`crates\adam-ofx-testplugin`), lays
them out as a bundle, scans it and renders through the real `gear-comp-ofx-host` (pixels, parameters,
a crash and a hang during a render; no GPU); `cargo test -p adam-render --test ofx` renders them
through the engine (skipped without a graphics card). adam-ofx compiles a small C file (the
suites' variadic functions) with the system's C compiler (MSVC, gcc or clang). OpenFX plug-ins are
looked for in `OFX_PLUGIN_PATH` and the system's folder (`C:\Program Files\Common Files\OFX\Plugins`,
`/usr/OFX/Plugins`, `/Library/OFX/Plugins`), described by `gear-comp-ofx-host`, which must sit beside
`gear-comp` (`-p adam-ofx` builds it), and cached in `ofx_plugins.json` of the data folder;
`GEAR_COMP_NO_OFX=1` leaves them out. Each plug-in binary renders in a `gear-comp-ofx-host --serve`
process of its own, started on first use; `GEAR_COMP_OFX_TIMEOUT` (seconds, default 120) is how long
a frame may take before that process is stopped, `GEAR_COMP_OFX_HOST` names another host program, and
`GEAR_COMP_PROF=1` prints each OFX frame's timings. `cargo run --release -p adam-ofx --example
transport_bench` and `--example render_bench <adam_ofx_testplugin binary>` (after `cargo build
--release -p adam-ofx --bins` and `-p adam-ofx-testplugin`) measure what a frame costs to go
through the plug-ins' process.

`GEAR_COMP_SCREENSHOT=<file.png>` makes Gear Comp capture its own window after `GEAR_COMP_SCREENSHOT_AT`
seconds (default 12), which is handy to check the interface from a script. With
`GEAR_COMP_SCREENSHOT_EVERY=<seconds>` it keeps capturing into `<file>_001.png`, `<file>_002.png`…,
so a script can drive the window through `--call` (e.g. `select_nodes`, `view_node`,
`viewer_settings`, `click_ui`) and look at each state. Run such a test copy of Gear Comp with its own
`APPDATA` / `LOCALAPPDATA` (or `HOME`) so the user's settings and live link stay untouched.
`GEAR_COMP_TRACE=<file>` logs the startup stages with timings.

To inspect one frame in the interactive window, run
`gear-comp --open shot.gcomp --frame 1042`. The playhead moves once the timeline is ready and
stays paused. A signed frame outside the timeline selects its nearest end. In and Out points
stay unchanged. A still with no timeline opens normally. Supply one file and leave out
`--play` and `--capture`. Use `--frames` with `--capture` for a recorded range.

For a making-of, `gear-comp --home <dir> --open <scene.gcomp> --capture <out> [--fps 25]
[--frames 1001-1100] [--capture-frame-timeout 1800] [--exit]` plays the range one media frame at
a time and captures the whole window once each frame is complete (no proxy standing in, nothing
still computing). The output folder contains
`<out>/capture.<frame>.png` (at least 4 digits, signed when negative: `capture.-0003.png`) and
`<out>/capture.json` (rate as an exact fraction, window size and scale factor, range, frames
written, app version and commit). Real time is not kept, so no frame is skipped or doubled.
A minimised or covered window pauses the capture; a scene that cannot be opened, or a wait that
runs out, stops it (`--exit` then quits with code 1).

If the rendering device is lost, the window tries to save an emergency copy of the scene
before stopping the capture. Even during startup, a fresh output folder gets a `capture.json`
with `complete: false`, the device error and only the frames already written. An earlier capture
is left intact. With `--exit` the process exits with code 1 without waiting for a timeout or
asking whether to restart. Interactive sessions keep their recovery options.

The session log records the selected device. If the window lost its software renderer and a
graphics card is available, set `GEAR_COMP_GPU=0` for the next launch of `gear-comp`. This restores
normal adapter selection for that process even if **Run on the processor** is enabled in
Settings. The number here does not select a specific card. For a scene with Write nodes,
`gear-comp --scene shot.gcomp --gpu cpu` renders those outputs without opening a window.
It does not capture the interface. An unexpected driver error alone cannot identify its cause.

Each frame has 600 seconds of visible time by default, including the wait for its screenshot.
For slow processor renders, `--capture-frame-timeout 1800` allows 30 minutes per frame. The option
requires `--capture` and accepts 1 to 86400 whole seconds. Each frame must still be complete.
The limits for opening the scene, settling the window, staying hidden and waiting for the
graphics device are unchanged.

`--home <dir>` runs an isolated session: settings, data and caches under `<dir>/config`,
`<dir>/data` and `<dir>/cache` (`GEAR_COMP_HOME`), the user's own folders untouched. Capture suspends
routine backups and leaves the scene file as it was. `gear-comp --help` lists the options.

`--background`, or `GEAR_BACKGROUND=1` in the environment, opens Gear Comp behind the other windows, not
maximised, without taking the keyboard, so a script or an agent does not disturb the person at the machine.
The first click on one of its windows makes them ordinary windows again. It opens on the standard window
layout and leaves the user's saved one as it is (with `--home`, the session has its own).

## Linux and macOS

```bash
tools/setup_dev.sh --system --build      # once per machine (packages need sudo)
source ~/.local/share/adam-deps/env.sh         # in every new shell, before cargo
./run.sh                                       # rebuilds when needed, then opens Gear Comp
```

`setup_dev.sh` is the counterpart of `setup_dev.ps1`:

- `--system` installs the compiler, clang/libclang, pkg-config and the X11, Wayland and
  Vulkan files with apt, dnf, pacman or Homebrew.
  Without administrator rights, set `LIBCLANG_PATH` to the folder of a libclang of your own (the pip
  package `libclang` has one): the script uses it.
- On Linux it fetches the same FFmpeg 9 build as Windows (the FFmpeg-Builds project, `linux64` or
  `linuxarm64`) into `~/.local/share/adam-deps/ffmpeg`. Distributions ship other FFmpeg
  versions, which the bindings do not accept. That project has no macOS build: there the script builds the
  same commit from source, once (a few minutes), as an LGPL library that uses the system's own
  libraries only. Homebrew's `ffmpeg` is GPL and of another version: it is not used.
- It writes `env.sh`: `FFMPEG_DIR`, `LIBCLANG_PATH`, `CARGO_TARGET_DIR` (default
  `~/.cache/adam-target`).

**Why `env.sh` is needed:** `.cargo/config.toml` holds the Windows paths (`C:/adam-target`,
`C:/adam-deps/...`). Variables of the same name override them. Without `env.sh`, cargo builds
into a folder literally named `C:/adam-target` at the repository root and the FFmpeg bindings fail.

**Where things live:**

| | Linux | macOS |
|---|---|---|
| Settings, layouts (`preferences.ron`, `layout.ron`) | `~/.config/gear-comp` | `~/Library/Application Support/GearComp` |
| Backups, crash reports, `live.json` for external agents | `~/.local/share/gear-comp` | `~/Library/Application Support/GearComp` |
| Disk caches (tiles, sequences, USD) | `~/.cache/gear-comp` | `~/Library/Caches/GearComp` |

The `XDG_*` variables are honoured. On Windows: `%APPDATA%\GearComp`, `%LOCALAPPDATA%\GearComp`, and
`%LOCALAPPDATA%\GearComp\cache` for the caches (until November 2026 they were in `C:\adam-cache`,
which settings saved before then still name).

**Run-time files.** The exe finds the FFmpeg libraries through its rpath (`lib/` beside it, then
`LD_LIBRARY_PATH`; on macOS also the application's `Frameworks` folder). `setup_dev.sh` copies them to `<target>/release/lib`, with `data/ocio` and
`data/caustics`. Test binaries are not next to that folder: `env.sh` adds the FFmpeg libraries to
the library path for them.

The packages for both systems: [Packages](#packages).

**Container:** `tools/linux/Containerfile` is an Ubuntu 24.04 image with everything
installed. CI uses the same steps.

```bash
podman build -t adam-linux -f tools/linux/Containerfile tools
podman run --rm -v "$PWD:/src" -v adam-target:/target adam-linux \
    bash -c "cd /src && cargo test --release -p adam-engine -p adam-view"
```

Inside the container, the GPU tests run on Mesa's software Vulkan (lavapipe), bit-exact with the
CPU references. The window opens under `Xvfb` (`GEAR_COMP_SCREENSHOT` works there too).

**Linux specifics:**

- **Wayland:** Gear Comp runs under X11 (XWayland on a Wayland desktop), because Wayland gives
  windows no dropped files, no pointer warping (the virtual sliders) and no window placement
  (detached panels). `GEAR_COMP_WAYLAND=1` runs natively on Wayland, without those three.
- **Dialogs:** file dialogs go through the XDG desktop portal, or `zenity` when there is none.
  Message boxes (crash, out of memory) use `zenity`.
- **GPU:** needs Vulkan. `WGPU_BACKEND=vulkan` forces it; a machine without a GPU runs on
  lavapipe (`mesa-vulkan-drivers`), slowly. On macOS the backend is Metal.
- **Fonts:** the interface uses Segoe UI where it exists; otherwise the first of Inter, Noto
  Sans, Ubuntu, Cantarell or DejaVu Sans. Graph note fonts fall back to fonts with the same
  metrics (Liberation, Carlito) when installed (`fonts-liberation`, `fonts-crosextra-carlito`).
- **Not ported:**
  - The guide's real clicks in detached windows (`click_ui` outside the main window) are
    Windows-only.

**Cross-building for aarch64 Linux** from an x86_64 machine or container:

1. Install `gcc-aarch64-linux-gnu` and `g++-aarch64-linux-gnu`, then `rustup target add aarch64-unknown-linux-gnu`.
2. Download the `linuxarm64` FFmpeg build of the FFmpeg-Builds project (`n9.0.2-39-g7adfbe40dc`, release `autobuild-2026-10-31-12-59`) and set `FFMPEG_DIR` to it.
3. Set:
   - `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc`
   - `CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc`
   - `CXX_aarch64_unknown_linux_gnu=aarch64-linux-gnu-g++`
   - `BINDGEN_EXTRA_CLANG_ARGS_aarch64_unknown_linux_gnu=--sysroot=/usr/aarch64-linux-gnu`
4. `cargo build --release --target aarch64-unknown-linux-gnu -p gear-comp`.

To run the tests of the aarch64 build on an x86_64 machine, install `qemu-user` and set
`CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu -E LD_LIBRARY_PATH=<arm64 ffmpeg>/lib"`.

## Continuous integration

`.github/workflows/ci.yml` builds and tests Gear Comp on Windows and Linux (x86_64 and aarch64), for
every pull request and every push to `main`, on GitHub's own machines. The GPU tests run there on
each system's software GPU; a GPU parity check follows on pushes to `main` and manual runs. The
Linux jobs upload a package, without Python. macOS is built by the [packages](#packages) only.

Never attach a self-hosted runner to a public repository: a pull request from anyone could run code
on it.

## Packages

`.github/workflows/packages.yml` makes them all on GitHub's own machines: by hand (*Actions > Packages
> Run workflow*), for a version tag (`v…`), and for a pull request that changes how they are made. They
are the files of that run, kept 14 days: take them only when all its jobs are green, for each package is
unpacked and tried there. The workflow publishes nothing: making a release and attaching files to it
stays a person's decision. A pull request's run makes and tries the same packages without keeping them.

| File | For |
|---|---|
| `GearComp-<version>-windows-x86_64.zip` | Windows 10 / 11: unpack, run `gear-comp.exe` |
| `GearComp-Setup.exe` | the same files, installed per user in `%LOCALAPPDATA%\Programs\GearComp`, with shortcuts and the `.gcomp` file type |
| `GearComp-<version>-linux-x86_64.tar.gz`, `…-linux-aarch64.tar.gz` | Linux with glibc 2.34 or newer (Enterprise Linux 9, Ubuntu 22.04, Debian 12): unpack, run `gear-comp`, or `install.sh` for a menu entry and the file type |
| `GearComp-<version>-macos-aarch64.zip`, `…-macos-x86_64.zip` | macOS 12 or newer, Apple silicon and Intel: `Gear Comp.app` |

A portable copy needs no installation, but keeps its settings and caches where an installed one does
(`%APPDATA%\GearComp`, `~/.config/gear-comp`…).

On your own machine, after `setup_dev` with its build option and `cargo build --release -p gear-raw`:

```bash
python tools/package_python.py <folder>/python       # Python with USD and NumPy (all systems)
powershell -ExecutionPolicy Bypass -File tools\package_windows.ps1 -Out <folder> -Python <folder>\python -Installer
tools/package_linux.sh --python <folder>/python --out <folder>
tools/package_macos.sh --python <folder>/python --out <folder>
python tools/check_package.py <unpacked gear-comp>   # starts it, renders, runs a hook, loads the RAW library
```

What to know:

- **Each script stops rather than ship a wrong package**: an FFmpeg that is not an LGPL build, a missing
  piece; on Linux, a library the package lacks; on macOS, one that would come from the build machine or
  that needs a newer system than the application announces.
- **Give away the workflow's packages, not your own**: a program built on your machine holds the path of its
  cargo folder, so the name of your account.
- **Linux** takes the glibc of the machine that builds: the workflow builds in an Enterprise Linux 9
  container. The target machine needs what every Vulkan desktop application needs: `libvulkan1` with a
  Vulkan driver, `libxkbcommon-x11-0` (the window does not open without it), and `zenity` or an XDG
  desktop portal for the dialogs.
- **macOS**: the application is not signed by a known developer nor notarised, so its first opening is
  refused, and *System Settings > Privacy & Security > Open Anyway* lets it through once.
  A double-click on a scene opens Gear Comp without the scene: use *File > Open*.
- **Windows**: a package that is not signed makes Windows warn before the first start, and has no
  *Update now* ([Updating from the program](#updating-from-the-program)). The next section signs them.
- **Not in the packages**: the PSF library (Flare without it), and the model files of Matte, Auto Cryptomatte, HD
  edges and the trackers' guide, which their panels download into the user's data folder. A
  `models\matte` folder put in the portable folder (`small`, `base_plus`, made by
  `tools\matte\export_onnx.py`) works there, and goes into an installer made again from that folder
  (`ISCC /DAppVersion=<version> /DSrc=<portable folder> /O<output folder> installer\adam.iss`).
- The AI models' add-on is in the Windows packages only
  ([The AI models as an add-on](#the-ai-models-as-an-add-on)).
- `installer\adam.iss` (Inno Setup 6) is given the portable folder by `package_windows.ps1`.

### Signing the Windows packages

The *Packages* workflow signs them for a version tag, and for a run by hand on `main` with *Sign the Windows
packages* ticked, once the repository has a signing account. Without one it makes them unsigned, as before.

1. `windows` builds and tries the packages, and hands on an archive named `unsigned-…`.
2. `windows-signed` waits for an approval, then signs every program and library no maker signed, the
   uninstaller and the installer (`tools\sign_windows.ps1`), and stops unless Windows accepts all of them,
   with a time stamp. It compiles and starts nothing of Gear Comp.
3. `windows-signed-try` installs and runs the signed files on another machine. Take the files only when
   this job is green too.

The certificate stays with [Azure Artifact Signing](https://learn.microsoft.com/azure/artifact-signing/overview):
GitHub vouches for the job and the service signs, so no key and no password is stored here. The repository
needs:

- an environment named `signing`, with required reviewers, for the branch `main` and the tags `v*` only;
- an application in Microsoft Entra whose federated credential names this repository and that environment,
  with the role *Artifact Signing Certificate Profile Signer* on the certificate profile and nothing else;
- the variables (none is a secret) `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`,
  `SIGNING_ENDPOINT`, `SIGNING_ACCOUNT` and `SIGNING_PROFILE`. `SIGNING_ACCOUNT` switches the signing on.

A pull request that changes how the packages are made rehearses all of it with a certificate made on the spot,
without an approval and without reaching the service. A new publisher starts without a reputation, so Windows
can still warn about the first downloads of signed files.
