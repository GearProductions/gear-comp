//! Farm render (`gear-comp --scene shot.gcomp …`): what a render manager (Deadline, OpenCue,
//! Tractor…) runs on each task, with frame lists and chunks, lines it can parse
//! (`Progress: NN%`, `Rendered: <path>`) and exit codes it can act on.

mod outputs;
mod overlap;

use crate::{headless_engine_on, load_scene, output_files, write_is_seq, write_nodes, write_output_template, OutputSink, RenderTask};
use adam_engine::script_host::{FromHost, RunResult, Session};
use adam_engine::{Engine, NodeKind};
use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Every frame written (or skipped because it exists).
pub const EXIT_OK: i32 = 0;
/// Render, GPU or file error.
pub const EXIT_RENDER: i32 = 1;
/// Bad arguments, or nothing to render.
pub const EXIT_USAGE: i32 = 2;
/// An input file or sequence frame is missing (strict mode).
pub const EXIT_MISSING: i32 = 3;
/// Stopped between frames because a `--stop-file` appeared (a cancelled queue job).
pub const EXIT_STOPPED: i32 = 4;

/// More frames than this in one run is a typing mistake (1-100000000).
const MAX_FRAMES: usize = 1_000_000;

pub const USAGE: &str = "\
Render the Write nodes of a Gear Comp scene without a window (farm, command line).

usage:
  gear-comp --scene shot.gcomp [options]
  gear-comp shot.gcomp <render options>
  gear-comp --build-info   (run alone to print the version, commit and modification status as JSON)
  gear-comp --check-kernel kernel.wgsl [--json]   (checks a Kernel node's WGSL code, no GPU: exit 0 ok, 1 errors)
  gear-comp --scene shot.gcomp --set Constant1.width=2048 --save new.gcomp   (changes a copy of a scene, see --set)
  gear-comp <source.exr> <graph.ron> [--write NAME] [--frames LIST] [--ocio config.ocio]   (older form)
  gear-comp --worker QUEUE [--machine NAME] [--gpus 0,1] [--once]   (renders the jobs of a render queue folder)

options:
  --scene FILE         scene to render (.gcomp)
  --write NAME         render this Write only (repeat for several); default: every enabled Write
  --frames LIST        frames: 1001-1100, 1001-1100x2 (every 2nd), 1001,1005,1010-1020, -10--1;
                       default: the Write's own range when it has one (its 'Custom range' setting),
                       else the scene's in / out, else the range of the sequences the Write reads
  --chunk A-B          only the frames of LIST between A and B (a farm task); without --frames: A to B
  --step N             every N-th frame of the ranges that give no step of their own
  --views LIST         views to render of a scene with views (left,right…; comma-separated, any case);
                       default: every view. A path with %V (the view's name) or %v (its first letter)
                       writes a file per view; an EXR without them holds every view (stereo EXR); any
                       other format gets _<view> after its name. A video writes the first view only
  --apply FILE         change the scene first: a JSON list of steps {\"tool\": name, \"args\": {...}, \"label\": optional},
                       the agent tools (create_node, set_params, connect…; node_types lists the types, a Read
                       included). \"$label.id\" in args is that value of an earlier step's result. Repeat for several.
                       Without --scene the steps start from an empty scene. The script tools (run_python, save) are refused
  --set NODE.knob=VALUE  change one setting, after --apply: the node by its name, the setting as an expression
                       names it (Transform1.translate.x=10, Read1.path=plates/a.####.exr, Blur1.params[0]=4), a
                       list as 0.2,0.4,1; nothing after = empties a text (Write1.display= writes linear). Repeat for
                       several. Each change prints a `Changed:` line with the old and
                       the new value (--json: a \"changed\" event {node, id, knob, path, old, new}). The first step or
                       setting that fails stops everything: exit code 2, nothing saved, nothing rendered
  --save FILE          write the scene, changed, to FILE (.gcomp), replacing it if it exists. The scene given with --scene is only
                       written when FILE names it. Relative paths are kept as written: they are then read
                       from FILE's folder. Nothing is rendered unless --render, --write, --frames, --chunk,
                       --precache or --track-mattes asks for it. The Matte nodes' files are not copied to
                       another folder (--track-mattes computes them beside FILE)
  --render             with --save: render too
  --skip-existing      leave frames whose file already exists (a Write whose 'Skip frames already on
                       disk' box is ticked does so on its own)
  --overlap-output     independent frames only: write one image while computing the next in the same
                       sequence. Holds one extra frame in RAM. A frame event may precede the previous
                       frame_done. Movies, hooks, timeouts, stop files and multiple outputs stay serial.
                       Falls back to serial when reported host memory is low.
  --scene-name FILE    render a copy of this scene under its name: {vers} and the metadata come from
                       FILE; the copy must sit beside it, as relative paths resolve from the copy's folder
  --strict             a missing input file or sequence frame, or 3D models that cannot be read,
                       stops the render, exit code 3, and so does an OpenFX plug-in or an add-on
                       that is missing or fails, exit code 1 (default)
                       Reads still apply their before/after rules. For a sequence still being rendered,
                       set the Read's first and last to the expected file range to catch missing ends.
  --no-strict          render missing inputs as black / the last frame found, scenes without the
                       models that cannot be read, and the nodes of failed plug-ins without their
                       effect, with a warning
  --gpu INDEX|NAME|cpu graphics card: its number in --list-gpus or part of its name; cpu renders on the
                       processor (lavapipe: same images, many times slower), for machines without a card
  --ocio FILE          OCIO config for graph nodes and Writes (default: $OCIO, then the shipped one)
  --pool MB            tile memory in MiB (default 8000). On a Windows graphics card the default
                       uses at most half the available physical and commit space, down to 512 MiB.
                       The processor defaults to a quarter of RAM, capped at 8000 MiB, and uses
                       at most half of RAM when set explicitly.
  --list-writes        print the scene's Writes (format, output, range) and stop
  --list-gpus          print the graphics cards and stop
  --list-addons        print the add-ons found (version, publisher, where each came from, what it
                       gives, whether it is in use and why not), then the format libraries in
                       use and the ones skipped, and stop
  --dry-run            print the files that would be written, render nothing
  --paths-only         with --dry-run, plan fixed Write paths without opening media or a graphics device
                       (no Read checks or edits). Set an explicit Write mode and frame range. No {proj} or {cam}
  --json               progress as one JSON object per line instead of text
  --script FILE        Python hooks (repeat for several), run before rendering with Gear Comp's `gear_comp`
                       package; their gear_comp.on handlers get render_started {scene, writes, frames},
                       render_frame_done {frame, write, path} and render_finished {ok, exit_code},
                       and can call the tools that need no window. farm.py of each GEAR_COMP_SCRIPTS
                       folder runs too. A failing hook is a warning, never a lost frame
  --script-timeout S   seconds the end of the render waits for hook handlers still running (default 60)
  --frame-timeout S    seconds one frame may take, computing and writing included: past them the render
                       stops with a `Stalled:` line and exit code 1 instead of sitting on the farm for
                       hours (default 0: no limit)
  --track-mattes       the Matte nodes the Writes compute are tracked first where, on the frames they are
                       computed at (their own frames: a TimeOffset between a Matte node and a Write shifts
                       them), their files have no matte, or one computed from other clicks than the scene's:
                       the segmentation model follows each such object from its clicks (from its first key
                       frame to those frames), a Matte node after those it reads, printing `Matte: <node>:
                       frame <n>`, and writes the mattes beside the scene (the scene file is left as it is).
                       Objects whose files hold every frame from their clicks are not tracked again. Without
                       it the mattes are only read from their files (no model). The model's files are looked
                       for beside the program and in the user's data folder, never downloaded. The masks add-on
                       runs the model. Tracking stops the render (exit code 1) if the add-on or model
                       is missing. A part of a render (--chunk, or --frames short of a Write's range)
                       never tracks, and stops (exit code 1) while a matte is
                       missing: when the frames are split across tasks or machines, run --track-mattes once
                       over the whole range first (or matte_track), then split the render. A Matte node
                       behind a time node with animated settings is not tracked here: incomplete, it stops
                       the render too (track it with matte_track first).
  --written-list FILE  leave the frames whose files are all listed in FILE (one path per line) and on disk: what a
                       queue worker gives a job it resumes; files another render left are rendered again
  --stop-file FILE     stop before the next frame once FILE exists (repeat for several), exit code 4: what a
                       queue worker uses for a cancelled job; the frames written stay, a video clip is removed
  --precache NAME      fill DiskCache node NAME's folder instead of rendering Writes: each frame of --frames
                       (default: the in / out points, else the range of what feeds the node) computed exactly
                       at full resolution and written there, the frames already there left (`Skipped:`)
  --help               this text

video Writes (mov_prores…, mov_dnxhr…, mxf_dnxhr…, mp4_h264) write one clip for all their frames, in order:
they cannot be split with --chunk (render the whole range in one task); `Rendered:` comes once, at the end.

output lines: `Progress: NN%`, `Rendered: <file>`, `Skipped: <file>`, `Missing input: <file>`, `Kernel error: <node>: <line>:<col>: <message>`,
`Stalled: <write> frame <n> after <S> s` (--frame-timeout, exit code 1), `Stopped: <file> exists` (--stop-file, exit code 4).
A Kernel node whose code does not compile stops the render (exit code 1) with its diagnostics.
An OpenFX plug-in that this computer lacks, or that fails, stops it too (exit code 1; --no-strict: a warning).
An Add-on Task node whose result is not in the cache is run by its add-on before the render and waited for, however
long the run takes (no time limit); its progress is printed as `Add-on Task: <node>: <step>`. Without the add-on such
a node stops the render (exit code 1). The result is made only into a cache on shared storage (GEAR_COMP_CACHE set on the
render nodes): every chunk then sees the one result, the first makes it and the others wait for it; on the local
cache the render stops instead.
exit codes: 0 done, 1 render or file error, 2 bad arguments or nothing to render, 3 missing input (strict), 4 stopped (--stop-file).

render queue (docs/render-queue.md): --worker QUEUE watches the folder QUEUE on shared storage, takes its jobs
one at a time (todo/ -> running/<machine>/), renders each with this program on the card it chose (the first with
the job's min_free_mb free, or its device), keeps status/<id>.json and workers/<machine>.json up to date and moves
the job to done/ or failed/. A job's args may hold only --views, --step, --chunk, --strict, --no-strict,
--skip-existing, --frame-timeout, --ocio and --pool: a job file cannot make this machine run code.
  --machine NAME       the name this worker goes by in the queue (default: the computer's name)
  --gpus LIST          the cards it may use, by --list-gpus number (default: all of them)
  --once               render one job (or wait for one) and stop
Ctrl+C stops it after the frame in progress; the job goes back to todo/. A second Ctrl+C stops at once: the
job stays in running/ and is resumed (frames on disk skipped) by the next worker to start or take it over.
environment: GEAR_COMP_STUDIO_ROOT (root of the studio paths), WGPU_BACKEND (vulkan, dx12, metal), GEAR_COMP_GPU=cpu (as --gpu cpu),
GEAR_COMP_GPU_TIMEOUT (longest wait for the card in seconds: 60, 600 on the processor), GEAR_COMP_NATIVE=0 (on the processor,
every kernel through lavapipe), GEAR_COMP_DISPATCH_LOG=1|sync (each frame's kernels on stderr, sync: timed one by one),
GEAR_COMP_SCRIPTS (folders whose farm.py hooks every render), GEAR_COMP_PYTHON (the Python for the hooks),
GEAR_ADDONS (development folders of add-ons), GEAR_COMP_NO_ADDONS=1 (no add-on), GEAR_COMP_PLUGINS (format libraries),
GEAR_COMP_NODE_CACHE / GEAR_COMP_NODE_CACHE_GB (the DiskCache nodes' folder, \"off\" for none, and its size limit).";

/// Options of a farm render.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub scene: Option<PathBuf>,
    /// The scene the render is named after when `scene` is a copy of it, beside it (`--scene-name`).
    pub scene_name: Option<PathBuf>,
    pub writes: Vec<String>,
    pub frames: Option<String>,
    pub chunk: Option<(i32, i32)>,
    pub step: i32,
    /// `--views`: the views of a scene with views to render (None: all of them).
    pub views: Option<Vec<String>>,
    pub skip_existing: bool,
    /// Write one still while evaluating the next independent frame of the sequence.
    pub overlap_output: bool,
    pub strict: bool,
    pub gpu: Option<String>,
    pub ocio: Option<String>,
    /// `--pool`; None: the default (`DEFAULT_POOL_MB`, less on the processor).
    pub pool_mb: Option<u64>,
    pub list_writes: bool,
    pub list_gpus: bool,
    pub list_addons: bool,
    pub dry_run: bool,
    pub paths_only: bool,
    pub json: bool,
    pub help: bool,
    /// Python hook scripts (`--script`), and how long the end waits for their handlers.
    pub scripts: Vec<PathBuf>,
    pub script_timeout: f64,
    /// Seconds one frame may take before the render stops as stalled (0: no limit).
    pub frame_timeout: f64,
    /// DiskCache node whose frames are computed into its folder instead of rendering Writes.
    pub precache: Option<String>,
    /// `--track-mattes`: the Matte nodes' missing mattes computed by the model before rendering.
    pub track_mattes: bool,
    /// Changes made to the scene once open: files of agent tool calls (`--apply`), then settings
    /// written `NODE.knob=value` (`--set`).
    pub apply: Vec<PathBuf>,
    pub sets: Vec<String>,
    /// Where the changed scene is written (`--save`), and whether it is rendered as well.
    pub save: Option<PathBuf>,
    pub render: bool,
    /// `--written-list`: a file listing the images an earlier run of this job wrote; their frames are
    /// left as they are, any other file on disk is rendered again.
    pub written_list: Option<PathBuf>,
    /// `--stop-file`: files whose appearance stops the render before the next frame.
    pub stop_files: Vec<PathBuf>,
}

impl Options {
    /// Does this run change the scene, or write it?
    fn edits(&self) -> bool {
        !self.apply.is_empty() || !self.sets.is_empty() || self.save.is_some()
    }

    /// `--save` alone writes the scene and stops there.
    fn renders(&self) -> bool {
        self.save.is_none() || self.render || self.frames.is_some() || self.chunk.is_some() || self.precache.is_some() || self.track_mattes || self.list_writes || !self.writes.is_empty()
    }
}

impl Default for Options {
    fn default() -> Self {
        Options {
            scene: None,
            scene_name: None,
            writes: Vec::new(),
            frames: None,
            chunk: None,
            step: 1,
            views: None,
            skip_existing: false,
            overlap_output: false,
            strict: true,
            gpu: None,
            ocio: None,
            pool_mb: None,
            list_writes: false,
            list_gpus: false,
            list_addons: false,
            dry_run: false,
            paths_only: false,
            json: false,
            help: false,
            scripts: Vec::new(),
            script_timeout: 60.0,
            frame_timeout: 0.0,
            precache: None,
            track_mattes: false,
            apply: Vec::new(),
            sets: Vec::new(),
            save: None,
            render: false,
            written_list: None,
            stop_files: Vec::new(),
        }
    }
}

/// Is this command line the scene form (as opposed to the older `<source> <graph.ron>` one)?
pub fn is_scene_form(args: &[String]) -> bool {
    let first = args.first().map(String::as_str).unwrap_or("");
    let positional = |a: &str| !a.starts_with("--") || a == "--recompose";
    args.is_empty()
        || first.starts_with("--")
        || first == "-h"
        || args.iter().any(|a| a == "--scene" || a.starts_with("--scene="))
        || (adam_core::scene::is_scene(Path::new(first)) && !args.get(1).is_some_and(|a| positional(a)))
}

/// Integer at the start of `s` (optional sign), and the rest.
fn take_int(s: &str) -> Result<(i32, &str), String> {
    let digits_from = usize::from(s.starts_with(['-', '+']));
    let end = s[digits_from..].find(|c: char| !c.is_ascii_digit()).map_or(s.len(), |i| i + digits_from);
    if end == digits_from {
        return Err(format!("\"{s}\": a frame number is expected"));
    }
    s[..end].parse::<i32>().map(|v| (v, &s[end..])).map_err(|_| format!("\"{}\": frame number out of range", &s[..end]))
}

/// One range `A-B` (or `A:B`, or a single frame), without step.
pub fn parse_range(s: &str) -> Result<(i32, i32), String> {
    let s = s.trim();
    let (a, rest) = take_int(s)?;
    let rest = rest.trim();
    if rest.is_empty() {
        return Ok((a, a));
    }
    let rest = rest.strip_prefix(['-', ':']).ok_or_else(|| format!("\"{s}\": expected A-B"))?;
    let (b, tail) = take_int(rest.trim())?;
    if !tail.trim().is_empty() {
        return Err(format!("\"{s}\": unexpected \"{tail}\""));
    }
    Ok((a, b))
}

/// Frames of a list: items separated by commas or spaces, each a frame (`-5`), a range
/// (`1001-1100`, `-10--1`, `10-1` backwards) or a range with a step (`1001-1100x2`). Ranges
/// without a step use `default_step`. Duplicates are dropped, the order kept.
pub fn parse_frames(spec: &str, default_step: i32) -> Result<Vec<i32>, String> {
    if default_step < 1 {
        return Err(format!("step {default_step}: must be 1 or more"));
    }
    let mut out: Vec<i32> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for item in spec.split([',', ' ', ';']).map(str::trim).filter(|s| !s.is_empty()) {
        let (range, step) = match item.split_once(['x', 'X']) {
            Some((r, s)) => {
                let st: i32 = s.trim().parse().map_err(|_| format!("\"{item}\": step \"{s}\" is not a number"))?;
                if st < 1 {
                    return Err(format!("\"{item}\": the step must be 1 or more"));
                }
                (r, st)
            }
            None => (item, default_step),
        };
        let (a, b) = parse_range(range)?;
        let count = (a as i64 - b as i64).unsigned_abs() as usize / step as usize + 1;
        if out.len() + count > MAX_FRAMES {
            return Err(format!("\"{item}\": more than {MAX_FRAMES} frames"));
        }
        let frames: Box<dyn Iterator<Item = i32>> = if a <= b { Box::new((a..=b).step_by(step as usize)) } else { Box::new((b..=a).rev().step_by(step as usize)) };
        for f in frames {
            if seen.insert(f) {
                out.push(f);
            }
        }
    }
    if out.is_empty() {
        return Err(format!("\"{spec}\": no frame"));
    }
    Ok(out)
}

/// Command-line options (without the program name).
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut o = Options::default();
    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        // --name=value or --name value
        let (name, inline) = match raw.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n, Some(v.to_string())),
            _ => (raw, None),
        };
        let mut value = |what: &str| -> Result<String, String> {
            if let Some(v) = &inline {
                return Ok(v.clone());
            }
            i += 1;
            args.get(i).cloned().ok_or_else(|| format!("{name}: {what} expected"))
        };
        match name {
            "--scene" => o.scene = Some(PathBuf::from(value("a scene file")?)),
            "--scene-name" => o.scene_name = Some(PathBuf::from(value("a scene file")?)),
            "--write" => o.writes.push(value("a Write name")?),
            "--frames" => {
                let v = value("a frame list")?;
                parse_frames(&v, 1)?;
                o.frames = Some(v);
            }
            "--chunk" => o.chunk = Some(parse_range(&value("A-B")?)?),
            "--step" => {
                let v = value("a number")?;
                o.step = v.trim().parse().ok().filter(|s: &i32| *s >= 1).ok_or_else(|| format!("--step {v}: a whole number of 1 or more is expected"))?;
            }
            "--views" => {
                let v = value("a list of views")?;
                let list: Vec<String> = v.split([',', ' ', ';']).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
                if list.is_empty() {
                    return Err(format!("--views {v}: at least one view name is expected"));
                }
                o.views = Some(list);
            }
            "--skip-existing" => o.skip_existing = true,
            "--overlap-output" => o.overlap_output = true,
            "--strict" => o.strict = true,
            "--no-strict" => o.strict = false,
            "--gpu" => o.gpu = Some(value("a graphics card number or name")?),
            "--ocio" => o.ocio = Some(value("an OCIO config file")?),
            "--pool" => {
                let v = value("a size in MB")?;
                o.pool_mb = Some(v.trim().parse().ok().filter(|m: &u64| *m >= 64).ok_or_else(|| format!("--pool {v}: a size in MB (64 or more) is expected"))?);
            }
            "--list-writes" => o.list_writes = true,
            "--list-gpus" => o.list_gpus = true,
            "--list-addons" => o.list_addons = true,
            "--dry-run" => o.dry_run = true,
            "--paths-only" => o.paths_only = true,
            "--json" => o.json = true,
            "--script" => o.scripts.push(PathBuf::from(value("a Python script")?)),
            "--script-timeout" => {
                let v = value("a number of seconds")?;
                o.script_timeout = v.trim().parse().ok().filter(|s: &f64| s.is_finite() && *s >= 0.0).ok_or_else(|| format!("--script-timeout {v}: a number of seconds (0 or more) is expected"))?;
            }
            "--frame-timeout" => {
                let v = value("a number of seconds")?;
                o.frame_timeout = v
                    .trim()
                    .parse()
                    .ok()
                    .filter(|s: &f64| s.is_finite() && *s >= 0.0)
                    .ok_or_else(|| format!("--frame-timeout {v}: a number of seconds (0 or more) is expected"))?;
            }
            "--precache" => o.precache = Some(value("a DiskCache node name")?),
            "--track-mattes" => o.track_mattes = true,
            "--apply" => o.apply.push(PathBuf::from(value("a JSON file of steps")?)),
            "--set" => {
                let v = value("NODE.knob=value")?;
                if !v.split_once('=').is_some_and(|(k, _)| k.contains('.')) {
                    return Err(format!("--set {v}: NODE.knob=value is expected"));
                }
                o.sets.push(v);
            }
            "--save" => {
                let p = adam_core::scene::with_default_extension(PathBuf::from(value("a scene file")?));
                if !adam_core::scene::is_scene(&p) {
                    return Err(format!("--save {}: a .gcomp file is expected", p.display()));
                }
                let new = adam_core::scene::renewed(&p);
                if new != p && !p.is_file() {
                    return Err(format!("--save {}: a new scene is saved as {}", p.display(), new.display()));
                }
                o.save = Some(p);
            }
            "--render" => o.render = true,
            "--written-list" => o.written_list = Some(PathBuf::from(value("a file")?)),
            "--stop-file" => o.stop_files.push(PathBuf::from(value("a file")?)),
            "--help" | "-h" => o.help = true,
            a if a.starts_with('-') && take_int(a).is_err() => return Err(format!("unknown option {a}")),
            a if o.scene.is_none() => o.scene = Some(PathBuf::from(a)),
            a => return Err(format!("unexpected argument {a}")),
        }
        i += 1;
    }
    Ok(o)
}

/// Every report line is printed under this lock: the frame watchdog takes it to end the process,
/// so the main thread is never cut in the middle of a line.
static PRINT: Mutex<()> = Mutex::new(());

/// Lines for the render manager: text (`Progress: NN%`…) or one JSON object per line.
struct Report {
    json: bool,
    last_percent: Option<u32>,
}

/// A line on stdout. `println!` panics when the pipe is gone: a render started by Gear Comp
/// goes on when the interface that reads its lines has closed or crashed.
fn out_line(text: &str) {
    use std::io::Write;
    let mut o = std::io::stdout().lock();
    let _ = writeln!(o, "{text}");
}

/// A line on stderr (same tolerance as `out_line`).
fn err_line(text: &str) {
    use std::io::Write;
    let mut e = std::io::stderr().lock();
    let _ = writeln!(e, "{text}");
}

impl Report {
    fn completed(&self, job: &Job, done: usize, total: usize) {
        self.data("frame_done", serde_json::json!({ "write": job.name, "frame": job.frame, "done": done, "total": total }));
    }

    fn rendered(&self, job: &Job, st: &crate::RenderStats, prepare_s: f64) {
        let path = st.path.to_string_lossy();
        self.emit(
            "rendered",
            format!("Rendered: {path}"),
            serde_json::json!({ "write": job.name, "frame": job.frame, "path": path, "seconds": st.total_s, "prepare_s": prepare_s, "gpu_s": st.eval_s, "readback_s": st.readback_s, "ocio_s": st.ocio_s, "write_s": st.write_s }),
        );
    }

    fn emit(&self, event: &str, text: String, fields: serde_json::Value) {
        let _held = PRINT.lock().unwrap_or_else(PoisonError::into_inner);
        if self.json {
            let mut v = serde_json::json!({ "event": event });
            if let (Some(o), serde_json::Value::Object(f)) = (v.as_object_mut(), fields) {
                o.extend(f);
            }
            out_line(&v.to_string());
        } else {
            out_line(&text);
        }
    }

    /// A line for programs only (`--json`; nothing in the text form people read).
    fn data(&self, event: &str, fields: serde_json::Value) {
        if self.json {
            self.emit(event, String::new(), fields);
        }
    }

    fn info(&self, msg: &str) {
        self.emit("info", msg.to_string(), serde_json::json!({ "message": msg }));
    }

    fn warn(&self, msg: &str) {
        if self.json {
            self.emit("warning", String::new(), serde_json::json!({ "message": msg }));
        } else {
            let _held = PRINT.lock().unwrap_or_else(PoisonError::into_inner);
            err_line(&format!("Warning: {msg}"));
        }
    }

    fn error(&self, msg: &str, code: i32) -> i32 {
        if self.json {
            self.emit("error", String::new(), serde_json::json!({ "message": msg, "exit_code": code }));
        } else {
            let _held = PRINT.lock().unwrap_or_else(PoisonError::into_inner);
            err_line(&format!("Error: {msg}"));
        }
        code
    }

    fn progress(&mut self, fraction: f64) {
        let p = (fraction.clamp(0.0, 1.0) * 100.0).floor() as u32;
        if self.last_percent != Some(p) {
            self.last_percent = Some(p);
            self.emit("progress", format!("Progress: {p}%"), serde_json::json!({ "percent": p }));
        }
    }

    /// A GPU failure in a frame that is rendered again on a new device: an `Error:` line (an
    /// `error` event with `retrying`, no exit code: the render goes on).
    fn gpu_retry(&self, msg: &str) {
        if self.json {
            self.emit("error", String::new(), serde_json::json!({ "message": msg, "retrying": true }));
        } else {
            err_line(&format!("Error: {msg}; rendering the frame again on a new GPU device"));
        }
    }

    fn missing(&self, write: &str, frame: i32, files: &[String]) {
        for f in files {
            // a Read with no file at all has no name to give
            let shown = if f.is_empty() { "(a Read with no file)" } else { f.as_str() };
            self.emit("missing", format!("Missing input: {shown}"), serde_json::json!({ "write": write, "frame": frame, "file": f }));
        }
    }
}

/// Watchdog of `--frame-timeout`: the main thread posts a deadline (ms since `start`, 0 = no
/// frame in progress) when a frame's work begins, again at each attempt of it (a frame rendered
/// again on a new device), and clears it once the file is written, before the frame's hooks run.
/// A thread checks it; past the deadline, the render ends with a `Stalled:` line and exit code 1
/// instead of a task that sits on the farm for hours without a frame.
struct Watchdog {
    deadline: Arc<AtomicI64>,
    /// The frame in progress (Write name, frame), for the line.
    current: Arc<Mutex<(String, i32)>>,
    start: Instant,
    timeout: f64,
}

impl Watchdog {
    /// None without a limit (0) or when the thread cannot start.
    fn start(timeout: f64, json: bool) -> Option<Watchdog> {
        if !(timeout > 0.0) {
            return None;
        }
        let start = Instant::now();
        let deadline = Arc::new(AtomicI64::new(0));
        let current = Arc::new(Mutex::new((String::new(), 0)));
        let (d, c) = (Arc::clone(&deadline), Arc::clone(&current));
        std::thread::Builder::new()
            .name("frame watchdog".into())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_millis(200));
                if !stalled(start.elapsed().as_millis() as i64, d.load(Ordering::Relaxed)) {
                    continue;
                }
                let (write, frame) = c.lock().unwrap_or_else(PoisonError::into_inner).clone();
                let rep = Report { json, last_percent: None };
                rep.emit(
                    "stalled",
                    format!("Stalled: {write} frame {frame} after {timeout} s"),
                    serde_json::json!({ "write": write, "frame": frame, "seconds": timeout }),
                );
                rep.error(&format!("{write} frame {frame}: no frame finished in {timeout} s (--frame-timeout)"), EXIT_RENDER);
                // the main thread may be printing: wait for its line, then end
                let _held = PRINT.lock().unwrap_or_else(PoisonError::into_inner);
                let _ = std::io::stdout().flush();
                std::process::exit(EXIT_RENDER);
            })
            .ok()?;
        Some(Watchdog { deadline, current, start, timeout })
    }

    /// The work of `frame` of Write `write` begins now.
    fn frame_begins(&self, write: &str, frame: i32) {
        *self.current.lock().unwrap_or_else(PoisonError::into_inner) = (write.to_string(), frame);
        self.deadline.store(deadline_ms(self.start.elapsed().as_millis() as i64, self.timeout), Ordering::Relaxed);
    }

    /// The frame is written (or the render is over): nothing to watch.
    fn frame_done(&self) {
        self.deadline.store(0, Ordering::Relaxed);
    }
}

/// Is the frame in progress past its deadline? `deadline_ms` 0: no frame in progress.
fn stalled(now_ms: i64, deadline_ms: i64) -> bool {
    deadline_ms > 0 && now_ms > deadline_ms
}

/// When a frame begun at `elapsed_ms` counts as stalled, `timeout_s` later: never 0 (which means
/// no frame in progress), and a huge timeout saturates instead of wrapping into the past.
fn deadline_ms(elapsed_ms: i64, timeout_s: f64) -> i64 {
    let wait = (timeout_s * 1000.0).ceil().clamp(0.0, i64::MAX as f64) as i64;
    elapsed_ms.saturating_add(wait).max(1)
}

#[cfg(test)]
mod watchdog_tests {
    use super::*;

    /// A frame is stalled once past its deadline; a very large timeout never makes one.
    #[test]
    fn deadlines_never_wrap() {
        assert!(!stalled(10, 0), "no frame in progress");
        assert!(!stalled(10, 20));
        assert!(stalled(21, 20));
        assert_eq!(deadline_ms(5_000, 2.5), 7_500);
        assert_eq!(deadline_ms(0, 0.0), 1, "an immediate deadline still means a frame in progress");
        let far = deadline_ms(5_000, 1e19);
        assert_eq!(far, i64::MAX);
        assert!(!stalled(i64::MAX - 1, far));
        assert_eq!(deadline_ms(i64::MAX - 10, 60.0), i64::MAX);
    }
}

/// Frame range a Write renders by default: the scene's in / out points, else the range of
/// the sequences and clips it reads, else of the whole scene, else the animation range.
pub fn default_range(engine: &mut Engine, write: usize) -> Option<(i32, i32)> {
    if let Some(r) = engine.graph.in_out {
        return Some(r);
    }
    if let Some(r) = engine.frame_range_of(write).or_else(|| engine.frame_range()) {
        return Some(r);
    }
    engine.graph.has_anim().then(|| engine.graph.anim_range.unwrap_or((1, 100)))
}

/// The Write's own frame range (its "Custom range" setting), first frame first; None when it
/// follows the scene (auto, sequence or still).
pub fn custom_range(kind: &NodeKind) -> Option<(i32, i32)> {
    match kind {
        NodeKind::Write { range: 3, custom_first, custom_last, .. } => Some((*custom_first.min(custom_last), *custom_first.max(custom_last))),
        _ => None,
    }
}

/// Does the Write ask for the frames already on disk to be left as they are?
pub fn skips_existing(kind: &NodeKind) -> bool {
    matches!(kind, NodeKind::Write { skip_existing: true, .. })
}

/// Frame range a Write renders without `--frames`: its own range when it has one, else
/// `default_range`.
pub fn write_range(engine: &mut Engine, write: usize) -> Option<(i32, i32)> {
    match engine.graph.get(write).and_then(|n| custom_range(&n.kind)) {
        Some(r) => Some(r),
        None => default_range(engine, write),
    }
}

/// Frames to render for one Write, from the options (see `USAGE`). A still Write renders one
/// frame: the first one asked for, else the start of its range.
pub fn frames_for(o: &Options, range: Option<(i32, i32)>, sequence: bool) -> Result<Vec<i32>, String> {
    let mut frames = match (&o.frames, o.chunk) {
        (Some(spec), _) => parse_frames(spec, o.step)?,
        (None, Some((a, b))) => parse_frames(&format!("{a}-{b}"), o.step)?,
        (None, None) => match range {
            Some((a, b)) => parse_frames(&format!("{a}-{b}"), o.step)?,
            None => vec![1],
        },
    };
    if let (Some(_), Some((a, b))) = (&o.frames, o.chunk) {
        let (lo, hi) = (a.min(b), a.max(b));
        frames.retain(|f| (lo..=hi).contains(f));
    }
    if !sequence {
        frames.truncate(1);
    }
    Ok(frames)
}

/// One frame of one Write to render.
struct Job {
    write: usize,
    name: String,
    frame: i32,
    /// Frame of a video clip (appended to the Write's sink, not a file of its own).
    video: bool,
    /// The Write's own "Skip frames already on disk" setting (`--skip-existing` for this Write).
    skip_existing: bool,
}

/// Number of log lines of each source (to find the files that failed to decode during a render).
fn log_marks(e: &Engine) -> Vec<usize> {
    e.sources.iter().map(|s| s.log.lock().map(|l| l.len()).unwrap_or(0)).collect()
}

/// A warning for each node shown at another frame whose size there differs from its size at the
/// frame rendered (a sequence whose frames differ in size, under a TimeOffset, FrameHold, FrameRange
/// or Retime): the frame keeps the size of the frame rendered, the other frame's picture is cut to
/// it or does not fill it (it was written so without a word).
fn size_changes(rep: &Report, engine: &Engine, write: &str, frame: i32) {
    for s in engine.size_changes() {
        rep.warn(&format!("{write} frame {frame}: {s}"));
    }
}

/// Files that could not be decoded since `marks` (a corrupt or truncated frame).
fn unreadable_since(e: &Engine, marks: &[usize]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, s) in e.sources.iter().enumerate() {
        let Ok(log) = s.log.lock() else { continue };
        let from = marks.get(i).copied().unwrap_or(0).min(log.len());
        if log[from..].iter().any(|l| l.starts_with("cannot read")) {
            out.push(s.name.clone());
        }
    }
    out
}

/// A new engine on a new device after a GPU failure, with the graph as it is now: the failed
/// engine's graph is CPU state and still valid, and it holds what the hooks changed since the
/// scene was read (a render_started handler's set_params), which the file does not. Opened as
/// `load_scene` opens a scene.
fn fresh_engine(o: &Options, old: &Engine) -> Result<(Engine, wgpu::Device), String> {
    let g = adam_engine::Graph::from_ron_str(&old.graph.to_ron_string()).map_err(|e| format!("the scene's graph could not be copied: {e}"))?;
    let (mut engine, device, _) = headless_engine_on(o.pool_mb, o.gpu.as_deref()).map_err(|e| e.to_string())?;
    engine.prepare_batch_pool();
    engine.scene_name = old.scene_name.clone();
    engine.scene_session = old.scene_session;
    crate::open_graph(&mut engine, g);
    Ok((engine, device))
}

/// `gear-comp` with these arguments (without the program name); returns the exit code.
pub fn run(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "--paths-only" || a.starts_with("--paths-only="))
        && (!is_scene_form(args) || args.iter().any(|a| a == "--worker" || a.starts_with("--worker=") || a == "--check-kernel"))
    {
        eprintln!("--paths-only needs a scene and --dry-run");
        return EXIT_USAGE;
    }
    if args.iter().any(|a| a == "--worker" || a.starts_with("--worker=")) {
        return crate::queue::run_worker(args);
    }
    if args.iter().any(|a| a == "--check-kernel") {
        return check_kernel(args);
    }
    if !is_scene_form(args) {
        return run_legacy(args);
    }
    let o = match parse_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{USAGE}\n");
            eprintln!("Error: {e}");
            return EXIT_USAGE;
        }
    };
    run_scene(&o)
}

/// The steps of the `--apply` files, one list after the other.
fn read_steps(files: &[PathBuf]) -> Result<Vec<serde_json::Value>, String> {
    let mut steps = Vec::new();
    for f in files {
        let text = std::fs::read_to_string(f).map_err(|e| format!("--apply {}: {e}", f.display()))?;
        // (a file written by a Windows shell may start with a byte order mark)
        let list: Vec<serde_json::Value> = serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| format!("--apply {}: a JSON list of steps is expected: {e}", f.display()))?;
        steps.extend(list);
    }
    Ok(steps)
}

/// Are the Writes and the views asked for in the scene?
fn check_asked(o: &Options, g: &adam_engine::Graph) -> Result<(), String> {
    outputs::selected(o, g)?;
    if o.edits() {
        check_edited(o, g)?;
    }
    if let Some(bad) = o.views.iter().flatten().find(|w| adam_engine::views::view_index(&g.views, w).is_none()) {
        let has = if g.views.is_empty() { "the scene has no views".to_string() } else { format!("views: {}", g.views.join(", ")) };
        return Err(format!("no view named \"{bad}\" ({has})"));
    }
    Ok(())
}

/// What a render would refuse later on, asked of a scene that was changed before it is written: a
/// scene rendered as it is hears it where it always did, in the same words.
fn check_edited(o: &Options, g: &adam_engine::Graph) -> Result<(), String> {
    let nodes = || g.ids().filter_map(|i| g.get(i));
    if let Some(want) = &o.precache {
        let names: Vec<String> = nodes().filter(|n| matches!(n.kind, NodeKind::DiskCache(_))).map(|n| n.name.clone()).collect();
        if !names.contains(want) {
            return Err(format!("no DiskCache node named \"{want}\" (DiskCache nodes: {})", if names.is_empty() { "none".into() } else { names.join(", ") }));
        }
    } else if o.renders() && o.writes.is_empty() && !o.list_writes && !nodes().any(|n| matches!(n.kind, NodeKind::Write { .. }) && !n.disabled) {
        return Err("nothing to render (no enabled Write in the scene, or no frame in the chunk)".into());
    }
    Ok(())
}

/// The changes asked for on the open scene, each told as it is made: the `--apply` steps, then
/// the `--set` settings, then the scene written to `--save`, which it is from then on (its
/// folder, its version). The first failure ends it before anything is written. Returns the Reads
/// not found, or the error and its exit code.
fn edit_scene(o: &Options, rep: &Report, e: &mut Engine, steps: &[serde_json::Value], blank: &[usize]) -> Result<Vec<String>, (String, i32)> {
    use adam_engine::scene_edit::{run_steps, set_by_name, Change};
    let usage = |m: String| (m, EXIT_USAGE);
    let tell = |c: &Change| {
        let (event, fields) = c.to_json();
        rep.emit(event, c.to_string(), fields);
    };
    let path_of = |e: &Engine, id: usize| match e.graph.get(id).map(|n| &n.kind) {
        Some(NodeKind::Read { path, .. }) => path.clone(),
        _ => String::new(),
    };
    let filled: Vec<String> = blank.iter().map(|&id| path_of(e, id)).collect();
    let catalog = crate::catalog::with_reads(crate::catalog::builtin(e));
    let mut own = |_: &mut Engine, tool: &str, _: &serde_json::Value| match tool {
        "save" => Some(Err("the scene is written by --save FILE, once every step is done".to_string())),
        "run_python" => Some(Err("not a step of --apply: Python runs through --script".to_string())),
        _ => None,
    };
    let mut report = |d: adam_engine::scene_edit::Done| {
        d.changes.iter().for_each(tell);
        if let Ok(r) = d.result {
            rep.emit("step", format!("Step {}: {} {r}", d.index, d.tool), serde_json::json!({ "step": d.index, "tool": d.tool, "result": r }));
        }
    };
    run_steps(e, &catalog, steps, true, &mut own, &mut report).map_err(|m| usage(format!("--apply: {m}")))?;
    for s in &o.sets {
        set_by_name(e, &catalog, s).map_err(|m| usage(format!("--set {m}")))?.iter().for_each(tell);
    }
    check_asked(o, &e.graph).map_err(usage)?;
    if let Some(out) = &o.save {
        crate::name_scene(e, out);
        // (the machine of the scene opened stays trusted: its plates are still read)
        let opened: Vec<String> = o.scene.iter().chain([out]).map(|p| std::path::absolute(p).unwrap_or_else(|_| p.clone()).to_string_lossy().to_string()).collect();
        adam_engine::paths::set_scene_files(&opened);
        if o.dry_run {
            rep.emit("would_save", format!("Would save: {}", out.display()), serde_json::json!({ "path": out }));
        } else {
            // a Read the scene has without a file is written so, not with the one it was opened on
            let mut g = e.graph.clone();
            for (&id, opened) in blank.iter().zip(&filled) {
                if let Some(NodeKind::Read { path, .. }) = g.get_mut(id).map(|n| &mut n.kind).filter(|k| matches!(k, NodeKind::Read { path, .. } if path == opened)) {
                    path.clear();
                }
            }
            g.save(out).map_err(|m| (format!("cannot save {}: {m}", out.display()), EXIT_RENDER))?;
            rep.emit("saved", format!("Saved: {}", out.display()), serde_json::json!({ "path": out }));
        }
    }
    // the files as they are found from the scene's folder, which may be another one now
    let frame = e.graph.frame;
    let not_found = e.resolve_reads();
    e.set_frame(frame);
    e.graph.rehash(&e.sources);
    Ok(not_found)
}

/// Farm render of a scene with parsed options; returns the exit code.
pub fn run_scene(o: &Options) -> i32 {
    // the Matte model for every way this run calls the engine's tools (--track-mattes, the
    // hooks' matte_track), before anything else: no entry point left without it
    crate::matte_model::install();
    let mut rep = Report { json: o.json, last_percent: None };
    if o.help {
        println!("{USAGE}");
        return EXIT_OK;
    }
    if o.paths_only
        && (!o.dry_run
            || o.edits()
            || o.precache.is_some()
            || o.track_mattes
            || o.render
            || !o.scripts.is_empty()
            || o.list_writes
            || o.list_addons
            || o.list_gpus)
    {
        return rep.error("--paths-only needs --dry-run on a saved scene without edits, hooks or other actions", EXIT_USAGE);
    }
    if o.list_gpus {
        for (i, g) in crate::list_gpus().iter().enumerate() {
            rep.emit("gpu", format!("{i}: {g}"), serde_json::json!({ "index": i, "name": g }));
        }
        // the processor, which --gpu cpu takes (the shipped lavapipe on Windows)
        match crate::cpu_gpu() {
            Some(g) => rep.emit("gpu", format!("cpu: {g}"), serde_json::json!({ "index": "cpu", "name": g })),
            None => rep.emit("gpu", format!("cpu: none ({})", adam_engine::soft_gpu::missing_text()), serde_json::json!({ "index": "cpu", "name": null })),
        }
        return EXIT_OK;
    }
    if o.list_addons {
        list_addons(&rep);
        return EXIT_OK;
    }
    // a scene made from nothing: the steps start from an empty one, named after the file it becomes
    let made = o.scene.is_none() && !o.apply.is_empty();
    let unnamed = Path::new("untitled").with_extension(adam_core::scene::EXT);
    let Some(scene) = o.scene.as_ref().or(if made { o.save.as_ref().or(Some(&unnamed)) } else { None }) else {
        eprintln!("{USAGE}\n");
        return rep.error("no scene given (--scene shot.gcomp)", EXIT_USAGE);
    };
    if !made && !scene.is_file() {
        return rep.error(&format!("scene not found: {}", scene.display()), EXIT_USAGE);
    }
    let steps = match read_steps(&o.apply) {
        Ok(v) => v,
        Err(e) => return rep.error(&e, EXIT_USAGE),
    };
    // the Writes and views asked for, checked before starting the graphics card (of a scene that is
    // changed first: once it is)
    if !made {
        match adam_engine::Graph::load(scene) {
            Ok(g) if !o.edits() => {
                if let Err(e) = check_asked(o, &g) {
                    return rep.error(&e, EXIT_USAGE);
                }
                if o.paths_only {
                    return match outputs::preview(o, &rep, &g, scene) {
                        Ok(()) => EXIT_OK,
                        Err(e) => rep.error(&e, EXIT_USAGE),
                    };
                }
            }
            Ok(_) => {}
            Err(e) => return rep.error(&format!("cannot open {}: {e}", scene.display()), EXIT_RENDER),
        }
    }
    let t0 = Instant::now();
    let (mut engine, mut device, gpu) = match headless_engine_on(o.pool_mb, o.gpu.as_deref()) {
        Ok(e) => e,
        Err(e) if o.gpu.is_some() && e.to_string().starts_with("no graphics card matches") => return rep.error(&e.to_string(), EXIT_USAGE),
        Err(e) if e.to_string().starts_with("no processor renderer") => return rep.error(&e.to_string(), EXIT_RENDER),
        Err(e) => return rep.error(&format!("graphics card: {e}"), EXIT_RENDER),
    };
    if o.renders() && !o.list_writes && !o.dry_run {
        engine.prepare_batch_pool();
    }
    let mut not_found = Vec::new();
    if made {
        crate::name_scene(&mut engine, scene);
        engine.new_scene_session();
    } else {
        match load_scene(&mut engine, scene) {
            Ok(v) => not_found = v,
            Err(e) => return rep.error(&format!("cannot open {}: {e}", scene.display()), EXIT_RENDER),
        }
    }
    rep.info(&format!("GPU {gpu}; scene {} opened in {:.2} s", scene.display(), t0.elapsed().as_secs_f64()));
    // Add-on Task nodes: no window serves their runs here, so a run blocks until it ends
    engine.workflow_blocking = true;
    if o.edits() {
        // the Reads the file has without a path (opening the scene fills them in)
        let blank: Vec<usize> = match adam_engine::Graph::load(scene) {
            Ok(g) if !made => g.ids().filter(|&i| matches!(g.get(i).map(|n| &n.kind), Some(NodeKind::Read { path, .. }) if path.is_empty())).collect(),
            _ => Vec::new(),
        };
        match edit_scene(o, &rep, &mut engine, &steps, &blank) {
            Ok(v) => not_found = v,
            Err((e, code)) => return rep.error(&e, code),
        }
    }
    // a copy of a scene rendered under the original's name ({vers}, metadata); the Reads were
    // resolved from the copy's folder, which is the original's when the copy sits beside it
    if let Some(name) = &o.scene_name {
        engine.scene_name = std::path::absolute(name).unwrap_or_else(|_| name.clone()).to_string_lossy().to_string();
    }
    for m in &not_found {
        rep.warn(&format!("Read not found: {m}"));
    }
    if !o.renders() {
        return EXIT_OK;
    }
    if let Some(name) = &o.precache {
        return precache(o, &mut rep, &mut engine, name, t0);
    }

    // --- Writes
    let writes = match outputs::selected(o, &engine.graph) {
        Ok(v) => v,
        Err(e) => return rep.error(&e, EXIT_USAGE),
    };
    let name_of = |e: &Engine, id: usize| e.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
    let mut plan = outputs::Plan::default();
    for &id in &writes {
        let seq = write_is_seq(&engine, id);
        let range = write_range(&mut engine, id);
        if let Err(e) = plan.add(o, id, engine.graph.get(id).unwrap(), seq, range) {
            return rep.error(&e, EXIT_USAGE);
        }
        if o.list_writes {
            let name = name_of(&engine, id);
            let (format, input) = match engine.graph.get(id) {
                Some(n) => (if let NodeKind::Write { format, .. } = &n.kind { format.clone() } else { String::new() }, n.inputs.first().copied().flatten()),
                None => (String::new(), None),
            };
            let out = write_output_template(&engine, id).unwrap_or_default();
            let r = range.map(|(a, b)| format!("{a}-{b}")).unwrap_or_else(|| "-".into());
            let disabled = engine.graph.get(id).is_some_and(|n| n.disabled);
            let views = crate::write_views(&engine, o.views.as_deref());
            let shown_views = if views.is_empty() { String::new() } else { format!("\tviews {}", views.join(",")) };
            rep.emit(
                "write",
                format!("{name}\t{format}\t{}\t{r}\t{out}{shown_views}{}{}", if seq { "sequence" } else { "still" }, if input.is_none() { "\t(input not connected)" } else { "" }, if disabled { "\t(disabled)" } else { "" }),
                serde_json::json!({ "name": name, "format": format, "sequence": seq, "range": range.map(|(a, b)| [a, b]), "output": out, "views": views, "connected": input.is_some(), "disabled": disabled }),
            );
        }
    }
    if o.list_writes {
        return EXIT_OK;
    }
    let outputs::Plan { jobs, part } = plan;
    if jobs.is_empty() {
        return rep.error("nothing to render (no enabled Write in the scene, or no frame in the chunk)", EXIT_USAGE);
    }

    // --- Matte nodes whose files lack frames to render: tracked by the model (--track-mattes,
    // given at the start), before the Add-on Task nodes: one fed by a matte must get its frames
    // with the matte
    if o.track_mattes && !o.dry_run {
        if let Err(e) = track_mattes(&rep, &mut engine, &writes, &jobs, part) {
            return rep.error(&format!("Matte: {e}"), EXIT_RENDER);
        }
    }
    // --- Add-on Task nodes whose result is not in the cache: run on the AI server, and waited for
    if !o.dry_run {
        for &id in &writes {
            let r = engine.workflow_prepare_upstream(id, &mut |name, s| rep.info(&format!("Add-on Task: {name}: {}", s.label)));
            match r {
                Ok(ran) => {
                    for n in ran {
                        rep.info(&format!("Add-on Task: {}: result ready", name_of(&engine, n)));
                    }
                }
                Err(e) => return rep.error(&format!("Add-on Task: {e}"), EXIT_RENDER),
            }
        }
    }
    // --- hooks (Python), then the render
    let mut hooks = if o.dry_run { None } else { Hooks::start(o, &rep, &mut engine, scene) };
    if let Some(h) = &mut hooks {
        let mut frames: Vec<i32> = jobs.iter().map(|j| j.frame).collect();
        frames.sort_unstable();
        frames.dedup();
        let mut names: Vec<String> = jobs.iter().map(|j| j.name.clone()).collect();
        names.dedup();
        h.emit("render_started", serde_json::json!({"scene": scene, "writes": names, "frames": frames}), &mut engine, &rep);
    }
    // a frame that outlasts --frame-timeout ends the render (nothing to watch on a dry run)
    let watchdog = if o.dry_run { None } else { Watchdog::start(o.frame_timeout, o.json) };
    let code = render_jobs(o, &mut rep, &mut engine, &mut device, &jobs, &mut hooks, watchdog.as_ref(), t0);
    if let Some(w) = &watchdog {
        w.frame_done();
    }
    if let Some(h) = &mut hooks {
        h.emit("render_finished", serde_json::json!({"ok": code == EXIT_OK, "exit_code": code}), &mut engine, &rep);
        h.finish(&mut engine, &rep);
    }
    code
}

/// `--track-mattes`: each Matte node the Writes compute, tracked by the model where it has no
/// matte, or one computed from other clicks, on the frames it is computed at for this render:
/// its own frames (`Engine::matte_needs`: through the inputs the render uses and the time nodes
/// between it and the Writes; a TimeOffset shifts them), not the Writes'. Object by object (one
/// whose file has every frame from its clicks is left as it is), from its first key frame to
/// those frames, as the Track all button does; a Matte node after those it reads. Behind a time
/// node with animated settings, a Matte node must be complete over its whole shot, else the
/// render stops. In a part of the render (`part`: `--chunk`, or `--frames` short of a Write's
/// range) a missing matte is refused: every task would track on its own and write the same
/// files.
fn track_mattes(rep: &Report, engine: &mut Engine, writes: &[usize], jobs: &[Job], part: bool) -> Result<(), String> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut nodes: BTreeMap<usize, BTreeSet<i32>> = BTreeMap::new();
    let mut unknown: BTreeMap<usize, String> = BTreeMap::new();
    for &w in writes {
        let frames: Vec<i32> = jobs.iter().filter(|j| j.write == w).map(|j| j.frame).collect();
        if frames.is_empty() {
            continue;
        }
        let needs = engine.matte_needs(w, &frames);
        for (id, f) in needs.frames {
            nodes.entry(id).or_default().extend(f);
        }
        unknown.extend(needs.unknown);
    }
    // behind an animated time node: complete over the whole shot, or refused
    for (id, by) in unknown {
        let name = engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
        let Some((a, b)) = engine.frame_range_of(id) else {
            return Err(format!("{by} changes time with animated settings and {name} has no shot range: track {name} with matte_track (or in the window) first"));
        };
        let shot: Vec<i32> = (a..=b).collect();
        if !engine.matte_missing_objects(id, &shot).is_empty() {
            return Err(format!(
                "{by} changes time with animated settings: the frames of {name} it reads are not known before the render, and {name} lacks mattes on its shot ({a}-{b}). Track {name} with matte_track (or in the window) first"
            ));
        }
        nodes.remove(&id);
    }
    for id in engine.matte_order(nodes.keys().copied().collect::<Vec<_>>()) {
        let frames: Vec<i32> = nodes[&id].iter().copied().collect();
        let name = engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
        let first_keys: std::collections::HashMap<u32, i32> = match engine.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Matte(mp)) => mp.objects.iter().filter_map(|o| o.keys.keys().next().map(|&k| (o.id, k))).collect(),
            _ => Default::default(),
        };
        if first_keys.is_empty() {
            rep.warn(&format!("Matte: {name}: no click to track from (its matte stays empty)"));
            continue;
        }
        let missing = engine.matte_missing_objects(id, &frames);
        if missing.is_empty() {
            continue;
        }
        if part {
            let n = missing.iter().flat_map(|(_, f)| f).collect::<BTreeSet<_>>().len();
            return Err(format!(
                "{name}: {n} frame(s) of this render have no matte, or one computed from other clicks. --track-mattes does not track in a part of a render (--chunk, or --frames short of a Write's range): each task would track on its own and write the same matte files. Run gear-comp --track-mattes once over the whole range first (no --chunk, no --frames), then split the render"
            ));
        }
        for (object, miss) in missing {
            let k0 = first_keys.get(&object).copied().unwrap_or(miss[0]);
            let (first, last) = (miss[0].min(k0), miss[miss.len() - 1].max(k0));
            rep.info(&format!("Matte: {name}: object {object}: {} frame(s) without a matte from its clicks, tracking {first}-{last}", miss.len()));
            let req = adam_engine::matte_track::TrackRequest { object: Some(object), first: Some(first), last: Some(last), ..Default::default() };
            let r = engine
                .matte_track(id, &req, &mut |done, total, f| rep.emit("matte", format!("Matte: {name}: frame {f} ({done}/{total})"), serde_json::json!({ "node": name, "object": object, "frame": f, "done": done, "total": total })))
                .map_err(|e| format!("{name}: {e}"))?;
            rep.info(&format!("Matte: {name}: object {object}: {} frame(s) computed in {} s", r["frames"].as_array().map_or(0, Vec::len), r["seconds"]));
        }
    }
    Ok(())
}

/// The frames of the jobs, in order; the hooks served between steps. A GPU failure replaces
/// `engine` (and its `device`) with a new one holding the same graph. The watchdog is told
/// where each frame's work begins and ends. Returns the exit code.
#[allow(clippy::too_many_arguments)]
fn render_jobs(
    o: &Options,
    rep: &mut Report,
    engine: &mut Engine,
    device: &mut wgpu::Device,
    jobs: &[Job],
    hooks: &mut Option<Hooks>,
    watchdog: Option<&Watchdog>,
    t0: Instant,
) -> i32 {
    let total = jobs.len();
    rep.info(&format!("{total} frame(s) to render"));
    if !o.dry_run {
        rep.progress(0.0);
    }
    let mut files = match outputs::Files::new(o) {
        Ok(v) => v,
        Err(e) => return rep.error(&e, EXIT_USAGE),
    };
    let code = std::thread::scope(|scope| {
        let mut writer = overlap::Writer::new(scope);
        let status = render_sequence(o, rep, engine, device, jobs, hooks, watchdog, &mut files, &mut writer);
        // A missing input, a failed GPU retry or another early return can still have
        // a valid previous frame to account for. A write failure must reach the caller.
        writer.finish(jobs, rep).err().unwrap_or(status)
    });
    if code == EXIT_OK && !o.dry_run {
        rep.info(&format!("done: {total} frame(s) in {:.2} s", t0.elapsed().as_secs_f64()));
    }
    code
}

#[allow(clippy::too_many_arguments)]
fn render_sequence(
    o: &Options,
    rep: &mut Report,
    engine: &mut Engine,
    device: &mut wgpu::Device,
    jobs: &[Job],
    hooks: &mut Option<Hooks>,
    watchdog: Option<&Watchdog>,
    files: &mut outputs::Files,
    writer: &mut overlap::Writer<'_, '_>,
) -> i32 {
    let total = jobs.len();
    // Each video Write keeps its sink between frames and discards an unfinished clip on error.
    let mut sinks: HashMap<usize, OutputSink> = HashMap::new();
    let overlap = overlap::allowed(o, hooks.is_some(), watchdog.is_some());
    for (k, job) in jobs.iter().enumerate() {
        let last_of_write = jobs.get(k + 1).is_none_or(|n| n.write != job.write);
        // a cancelled queue job: the frames written stay, the next one is not begun
        if let Some(f) = o.stop_files.iter().find(|f| f.exists()).filter(|_| !o.dry_run) {
            let f = f.to_string_lossy().to_string();
            rep.emit("stopped", format!("Stopped: {f} exists ({k} of {total} frame(s) done)"), serde_json::json!({ "file": f, "done": k, "total": total }));
            return EXIT_STOPPED;
        }
        if !o.dry_run {
            rep.data("frame", serde_json::json!({ "write": job.name, "frame": job.frame, "index": k, "total": total }));
        }
        engine.forget_missing_frames();
        engine.set_frame(job.frame);
        engine.graph.rehash(&engine.sources);
        // (a scene with views: a file per view, or one stereo EXR)
        let outs = match output_files(engine, job.write, job.frame, o.views.as_deref()) {
            Ok(v) => v,
            Err(e) => return writer.error(jobs, rep, &format!("{}: {e}", job.name)),
        };
        if writer.barrier(&outs) {
            if let Err(code) = writer.finish(jobs, rep) {
                return code;
            }
        }
        // a video clip exists as a whole or not at all: skipped as a whole; a frame of several
        // views when every view's file is there
        let open = sinks.get(&job.write).is_some_and(|s| s.is_open());
        let skip = files.skip(o, job, &outs, open);
        if skip || o.dry_run {
            if let Err(code) = writer.finish(jobs, rep) {
                return code;
            }
            files.report(rep, job, &outs, skip);
            if !o.dry_run {
                rep.progress((k + 1) as f64 / total as f64);
                rep.completed(job, k + 1, total);
            }
            continue;
        }
        // the frame's work, from its inputs to its file, is timed by --frame-timeout
        if let Some(w) = watchdog {
            w.frame_begins(&job.name, job.frame);
        }
        // inputs the frame needs that are missing: before computing (Reads, sequence frames)…
        let missing = engine.missing_inputs(job.write);
        if !missing.is_empty() {
            if let Err(code) = writer.finish(jobs, rep) {
                return code;
            }
            rep.missing(&job.name, job.frame, &missing);
            if o.strict {
                return rep.error(&format!("{} frame {}: {} missing input(s); --no-strict renders them anyway", job.name, job.frame, missing.len()), EXIT_MISSING);
            }
            rep.warn(&format!("{} frame {}: rendered with {} missing input(s)", job.name, job.frame, missing.len()));
        }
        // Kernel nodes whose code does not compile: the frame would show their input instead
        if let Some(code) = kernel_failures(rep, engine, job, writer, jobs) {
            return code;
        }
        let mut marks = log_marks(engine);
        // a GPU failure (lost device, GPU error, timeout): the frame again once on a new engine
        let mut retried = false;
        let task = loop {
            // every attempt gets the whole budget: the frame rendered again on a new device is progress
            if let Some(w) = watchdog {
                w.frame_begins(&job.name, job.frame);
            }
            let gpu_mark = engine.gpu_mark();
            let mut task = match RenderTask::with_views(engine, job.write, job.frame, o.views.as_deref()) {
                Ok(t) => t,
                Err(e) => return writer.error(jobs, rep, &format!("{} frame {}: {e}", job.name, job.frame)),
            };
            let mut failed = None;
            while !task.eval_done() {
                if let Err(e) = task.step(engine, Some(Duration::from_millis(500))) {
                    failed = Some(e);
                    break;
                }
                let (done, tiles) = task.progress();
                if !writer.active() {
                    rep.progress((k as f64 + 0.95 * done as f64 / tiles.max(1) as f64) / total as f64);
                }
                // hook handlers' tool calls, between steps
                if let Some(h) = hooks.as_mut() {
                    h.pump(engine, rep);
                }
            }
            let gpu = engine.gpu_failure_since(gpu_mark);
            if gpu.is_some() || failed.is_some() {
                if let Err(code) = writer.finish(jobs, rep) {
                    return code;
                }
            }
            match (gpu, failed) {
                (None, None) => break task,
                (None, Some(e)) => {
                    size_changes(rep, engine, &job.name, job.frame);
                    return rep.error(&format!("{} frame {}: {e}", job.name, job.frame), EXIT_RENDER);
                }
                (Some(gpu), _) if retried => return rep.error(&format!("{} frame {}: {gpu} (again on a new GPU device)", job.name, job.frame), EXIT_RENDER),
                (Some(gpu), _) => {
                    rep.gpu_retry(&format!("{} frame {}: {gpu}", job.name, job.frame));
                    retried = true;
                    drop(task);
                    // the hooks call the engine they are handed at each call: they follow
                    match fresh_engine(o, engine) {
                        Ok((e, d)) => {
                            *engine = e;
                            *device = d;
                        }
                        Err(e) => return rep.error(&format!("{} frame {}: a new GPU device could not be made: {e}", job.name, job.frame), EXIT_RENDER),
                    }
                    engine.forget_missing_frames();
                    engine.set_frame(job.frame);
                    engine.graph.rehash(&engine.sources);
                    marks = log_marks(engine);
                }
            }
        };
        // A later failure must not overtake an earlier publication.
        if let Err(code) = writer.finish(jobs, rep) {
            return code;
        }
        // the graphics driver's own refusals, met while computing
        if let Some(code) = kernel_failures(rep, engine, job, writer, jobs) {
            return code;
        }
        if let Some(code) = plugin_failures(rep, engine, o.strict, &job.name, job.frame, job.write) {
            return code;
        }
        size_changes(rep, engine, &job.name, job.frame);
        // … and found while computing (frames seen through a TimeOffset / Retime, files that
        // failed to decode): the frame is not written in strict mode
        let mut late: Vec<String> = engine.missing_inputs(job.write).into_iter().filter(|m| !missing.contains(m)).collect();
        late.extend(unreadable_since(engine, &marks));
        late.sort();
        late.dedup();
        if !late.is_empty() {
            rep.missing(&job.name, job.frame, &late);
            if o.strict {
                return rep.error(&format!("{} frame {}: {} input(s) missing or unreadable; --no-strict renders them anyway", job.name, job.frame, late.len()), EXIT_MISSING);
            }
            rep.warn(&format!("{} frame {}: rendered with {} missing or unreadable input(s)", job.name, job.frame, late.len()));
        }
        if overlap && !last_of_write && !job.video && !task.is_video() && outs.len() == 1 && overlap::fits(&task) {
            if let Err(e) = writer.submit(k, &outs[0], task, o.ocio.clone()) {
                return rep.error(&format!("{} frame {}: starting output worker: {e}", job.name, job.frame), EXIT_RENDER);
            }
            continue;
        }
        let sink = sinks.entry(job.write).or_default();
        let was_open = sink.is_open();
        let prepare_s = task.prepare_s;
        match task.finish_into(engine, o.ocio.as_deref(), sink) {
            Ok(st) if job.video => {
                let path = st.path.to_string_lossy().to_string();
                if !was_open {
                    let enc = sink.encoder().unwrap_or("").to_string();
                    rep.info(&format!("{}: writing {path} (encoder {enc})", job.name));
                }
                rep.emit("encoded", format!("Encoded frame {}: {path}", job.frame), serde_json::json!({ "write": job.name, "frame": job.frame, "path": path, "seconds": st.total_s, "prepare_s": prepare_s }));
                rep.progress((k + 1) as f64 / total as f64);
                // the frame is done before its hooks run: they have their own --script-timeout
                if let Some(w) = watchdog {
                    w.frame_done();
                }
                if let Some(h) = hooks.as_mut() {
                    h.emit("render_frame_done", serde_json::json!({"frame": job.frame, "write": job.name, "path": path}), engine, rep);
                }
            }
            Ok(st) => {
                let path = st.path.to_string_lossy().to_string();
                // the other views' files of the frame (the last line carries the frame's timings)
                for more in &st.more {
                    let m = more.to_string_lossy().to_string();
                    rep.emit("rendered", format!("Rendered: {m}"), serde_json::json!({ "write": job.name, "frame": job.frame, "path": m }));
                    if let Some(h) = hooks.as_mut() {
                        h.emit("render_frame_done", serde_json::json!({"frame": job.frame, "write": job.name, "path": m}), engine, rep);
                    }
                }
                if adam_engine::dispatch_log::on() {
                    let log = adam_engine::dispatch_log::take();
                    let mut by: std::collections::BTreeMap<&str, (usize, usize)> = Default::default();
                    for (k, n) in &log {
                        let e = by.entry(k).or_default();
                        e.0 += 1;
                        e.1 += n;
                    }
                    let small = log.iter().filter(|(_, n)| *n <= 2).count();
                    eprintln!("dispatches {} (tiles {}, {} with 1-2 tiles): {:?}", log.len(), log.iter().map(|x| x.1).sum::<usize>(), small, by);
                    let timed = adam_engine::dispatch_log::take_timed();
                    if !timed.is_empty() {
                        let mut by: std::collections::BTreeMap<&str, (usize, usize, f64)> = Default::default();
                        for (k, n, t) in &timed {
                            let e = by.entry(k).or_default();
                            e.0 += 1;
                            e.1 += n;
                            e.2 += t;
                        }
                        let mut v: Vec<_> = by.into_iter().collect();
                        v.sort_by(|a, b| b.1 .2.total_cmp(&a.1 .2));
                        let total: f64 = timed.iter().map(|x| x.2).sum();
                        eprintln!("timed dispatches: {:.2} s in {}", total, timed.len());
                        for (k, (d, n, t)) in v {
                            eprintln!("  {k:20} {d:3} dispatches {n:5} tiles {t:7.3} s  {:6.2} ms/tile", 1000.0 * t / n.max(1) as f64);
                        }
                    }
                }
                rep.rendered(job, &st, prepare_s);
                rep.progress((k + 1) as f64 / total as f64);
                if let Some(w) = watchdog {
                    w.frame_done();
                }
                if let Some(h) = hooks.as_mut() {
                    h.emit("render_frame_done", serde_json::json!({"frame": job.frame, "write": job.name, "path": path}), engine, rep);
                }
            }
            Err(e) => return rep.error(&format!("{} frame {}: {e:#}", job.name, job.frame), EXIT_RENDER),
        }
        // the Write's last frame: its clip is closed and takes its final name (timed like a frame)
        if job.video && last_of_write {
            if let Some(w) = watchdog {
                w.frame_begins(&job.name, job.frame);
            }
            match sinks.get_mut(&job.write).map(|s| s.finish()) {
                Some(Ok(Some(done))) => {
                    let path = done.path.to_string_lossy().to_string();
                    rep.emit(
                        "rendered",
                        format!("Rendered: {path}"),
                        serde_json::json!({ "write": job.name, "path": path, "frames": done.frames, "encoder": done.encoder }),
                    );
                }
                Some(Err(e)) => return rep.error(&format!("{}: {e:#}", job.name), EXIT_RENDER),
                _ => {}
            }
            if let Some(w) = watchdog {
                w.frame_done();
            }
        }
        // for a program following the render (a queue worker): the frame and those before are done
        rep.completed(job, k + 1, total);
    }
    EXIT_OK
}

/// `--precache NAME`: the frames of DiskCache node `name` computed exactly at full resolution
/// and written to its folder (`adam_engine::node_cache`); the frames already there are skipped.
/// One `rendered` (or `skipped`) line per frame, its path the folder.
fn precache(o: &Options, rep: &mut Report, engine: &mut Engine, name: &str, t0: Instant) -> i32 {
    let found = engine.graph.ids().find(|&i| engine.graph.get(i).is_some_and(|n| n.name == name && matches!(n.kind, NodeKind::DiskCache(_))));
    let Some(id) = found else {
        let names: Vec<String> = engine.graph.ids().filter_map(|i| engine.graph.get(i)).filter(|n| matches!(n.kind, NodeKind::DiskCache(_))).map(|n| n.name.clone()).collect();
        return rep.error(&format!("no DiskCache node named \"{name}\" (DiskCache nodes: {})", if names.is_empty() { "none".into() } else { names.join(", ") }), EXIT_USAGE);
    };
    let Some(dir) = adam_engine::node_cache::dir() else { return rep.error("the DiskCache folder is off (GEAR_COMP_NODE_CACHE=off)", EXIT_USAGE) };
    let dir_s = dir.to_string_lossy().to_string();
    let range = match engine.graph.in_out {
        Some(r) => Some(r),
        None => engine.frame_range_of(id).or_else(|| engine.graph.has_anim().then(|| engine.graph.anim_range.unwrap_or((1, 100)))),
    };
    let frames = match frames_for(o, range, true) {
        Ok(f) => f,
        Err(e) => return rep.error(&e, EXIT_USAGE),
    };
    if o.dry_run {
        for f in &frames {
            rep.emit("would_render", format!("Would cache: {name} frame {f}"), serde_json::json!({ "write": name, "frame": f, "path": dir_s }));
        }
        return EXIT_OK;
    }
    // Add-on Task nodes upstream whose result is not in their cache: run first, as for a Write
    if let Err(e) = engine.workflow_prepare_upstream(id, &mut |n, s| rep.info(&format!("Add-on Task: {n}: {}", s.label))) {
        return rep.error(&format!("Add-on Task: {e}"), EXIT_RENDER);
    }
    let total = frames.len();
    rep.info(&format!("{total} frame(s) to cache into {dir_s}"));
    rep.progress(0.0);
    for (k, &frame) in frames.iter().enumerate() {
        engine.forget_missing_frames();
        engine.set_frame(frame);
        engine.graph.rehash(&engine.sources);
        let missing = engine.missing_inputs(id);
        if !missing.is_empty() {
            rep.missing(name, frame, &missing);
            if o.strict {
                return rep.error(&format!("{name} frame {frame}: {} missing input(s); --no-strict caches them anyway", missing.len()), EXIT_MISSING);
            }
        }
        let t = Instant::now();
        let filled = engine.node_cache_fill(id);
        // … and those found while computing, at the other frames the image shows
        let late: Vec<String> = engine.missing_inputs(id).into_iter().filter(|m| !missing.contains(m)).collect();
        if !late.is_empty() {
            rep.missing(name, frame, &late);
            if o.strict {
                return rep.error(&format!("{name} frame {frame}: {} missing input(s); --no-strict caches them anyway", late.len()), EXIT_MISSING);
            }
        }
        match filled {
            Ok(true) => rep.emit(
                "rendered",
                format!("Cached: {name} frame {frame} in {:.2} s", t.elapsed().as_secs_f64()),
                serde_json::json!({ "write": name, "frame": frame, "path": dir_s, "seconds": t.elapsed().as_secs_f64() }),
            ),
            Ok(false) => rep.emit("skipped", format!("Skipped: {name} frame {frame} (already cached)"), serde_json::json!({ "write": name, "frame": frame, "path": dir_s })),
            Err(e) => return rep.error(&format!("{name} frame {frame}: {e}"), EXIT_RENDER),
        }
        rep.progress((k + 1) as f64 / total as f64);
    }
    engine.node_cache_flush();
    rep.info(&format!("done: {total} frame(s) in {:.2} s", t0.elapsed().as_secs_f64()));
    EXIT_OK
}

/// Kernel nodes feeding `write` whose code fails (naga's diagnostics, or the driver's once
/// compiled): each one reported, and the render's exit code (None: all compile).
fn kernel_failures(rep: &mut Report, engine: &Engine, job: &Job, writer: &mut overlap::Writer<'_, '_>, jobs: &[Job]) -> Option<i32> {
    let errs = engine.kernel_errors_upstream(job.write);
    if errs.is_empty() {
        return None;
    }
    if let Err(code) = writer.finish(jobs, rep) {
        return Some(code);
    }
    let (write, frame) = (&job.name, job.frame);
    for (node, d) in &errs {
        let name = engine.graph.get(*node).map(|n| n.name.clone()).unwrap_or_default();
        rep.emit(
            "kernel_error",
            format!("Kernel error: {name}: {}", d.short()),
            serde_json::json!({ "write": write, "frame": frame, "node": name, "line": d.line, "col": d.col, "message": d.message, "snippet": d.snippet }),
        );
    }
    let names: std::collections::BTreeSet<String> = errs.iter().filter_map(|(n, _)| engine.graph.get(*n).map(|x| x.name.clone())).collect();
    let names: Vec<String> = names.into_iter().collect();
    Some(rep.error(
        &format!(
            "{write} frame {frame}: Kernel node(s) {} do not compile ({}); fix the code (gear-comp --check-kernel) or disable the node",
            names.join(", "),
            errs[0].1.short()
        ),
        EXIT_RENDER,
    ))
}

/// OpenFX and add-on nodes feeding `write` whose plug-in is missing or failed: the frame shows their input
/// instead of their effect. The render's exit code in strict mode, else a warning.
fn plugin_failures(rep: &Report, engine: &Engine, strict: bool, write: &str, frame: i32, id: usize) -> Option<i32> {
    let errs = engine.ofx_errors_upstream(id);
    if errs.is_empty() {
        return None;
    }
    let list: Vec<String> = errs.iter().map(|(n, why)| format!("{}: {why}", engine.graph.get(*n).map_or("", |x| x.name.as_str()))).collect();
    let list = list.join("; ");
    if strict {
        return Some(rep.error(&format!("{write} frame {frame}: plug-in node(s) without their effect ({list}); install the plug-in or the add-on, or disable the node; --no-strict renders anyway"), EXIT_RENDER));
    }
    rep.warn(&format!("{write} frame {frame}: rendered without the effect of plug-in node(s) ({list})"));
    None
}

/// `gear-comp --list-addons [--json]`: the add-ons found, then the format libraries. No
/// graphics card and no scene: this is the check of an install that needs no window.
fn list_addons(rep: &Report) {
    use adam_engine::addons;
    let report = addons::report();
    if report.rows.is_empty() && report.skipped.is_empty() {
        rep.emit("addons", "no add-on found".into(), serde_json::json!({ "count": 0 }));
    }
    for row in &report.rows {
        let a = &row.addon;
        let m = &a.manifest.addon;
        let kinds: Vec<String> = row.kinds.iter().map(|k| k.to_string()).collect();
        let hosted: Vec<String> = row.kinds.iter().filter(|k| addons::uses(k, &row.slots)).map(|k| k.to_string()).collect();
        let (origin, origin_text) = addons::origin_english(&a.origin);
        let mut problems: Vec<String> = a.problems.iter().map(|p| p.to_string()).collect();
        // a library of this add-on that could not be loaded
        for (path, why) in adam_engine::format_plugins::status().skipped.iter().filter(|(p, _)| p.starts_with(&a.dir)) {
            problems.push(format!("its library {} could not be used: {why}", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()));
        }
        let mut text = format!("add-on {} {} ({}): {}", m.id, m.version, m.publisher, row.state.english());
        text += &format!("\n  name: {}", m.name);
        text += &format!("\n  gives Gear Comp: {}", if kinds.is_empty() { "nothing".to_string() } else { kinds.join(", ") });
        let (files, runs): (Vec<String>, Vec<String>) = row.slots.iter().cloned().partition(|s| addons::is_data_slot(s));
        if !runs.is_empty() {
            text += &format!("\n  its helper program runs: {}", runs.join(", "));
        }
        if !files.is_empty() {
            text += &format!("\n  its files: {}", files.join(", "));
        }
        text += &format!("\n  from: {origin_text}");
        let binary_only = addons::binary_only(&a.manifest);
        text += &match m.source.as_str() {
            "" if binary_only => "\n  binary only: it names no source code".to_string(),
            "" => "\n  source: only plain files, nothing compiled".to_string(),
            s => format!("\n  source: {s}"),
        };
        text += &format!("\n  folder: {}", a.dir.display());
        for p in &problems {
            text += &format!("\n  problem: {p}");
        }
        for w in &a.manifest.warnings {
            text += &format!("\n  note: {w}");
        }
        rep.emit(
            "addon",
            text,
            serde_json::json!({
                "id": m.id, "name": m.name, "version": m.version.to_string(), "publisher": m.publisher, "license": m.license,
                "origin": origin, "official": a.origin.official(), "binary_only": binary_only, "source": m.source,
                "kinds": kinds, "hosted_kinds": hosted, "helper_slots": runs, "data_slots": files, "state": row.state.key(), "state_text": row.state.english(),
                "enabled": a.enabled, "removable": row.removable, "folder": a.dir.display().to_string(), "problems": problems,
            }),
        );
    }
    for (dir, why) in &report.skipped {
        rep.emit("addon_skipped", format!("skipped {}: {why}", dir.display()), serde_json::json!({ "folder": dir.display().to_string(), "reason": why }));
    }
    let st = adam_engine::format_plugins::status();
    for p in st.loaded {
        let whose = p.addon.as_ref().map(|id| format!(" [add-on {id}]")).unwrap_or_default();
        rep.emit(
            "format_library",
            format!("format library {} {}, interface {}: {} ({}){whose}", p.name, p.version, p.interface, p.extensions.join(", "), p.path.display()),
            serde_json::json!({ "name": p.name, "version": p.version, "interface": p.interface, "extensions": p.extensions, "path": p.path.display().to_string(), "addon": p.addon }),
        );
    }
    for (path, why) in st.skipped {
        let owner = addons::owner(path).map(|a| a.id().to_string());
        let whose = owner.as_ref().map(|id| format!(" [add-on {id}]")).unwrap_or_default();
        rep.emit(
            "format_library_skipped",
            format!("skipped library {}: {why}{whose}", path.display()),
            serde_json::json!({ "path": path.display().to_string(), "reason": why, "addon": owner }),
        );
    }
    if st.loaded.is_empty() && st.skipped.is_empty() {
        let places: Vec<String> = st.places.iter().map(|p| p.display().to_string()).collect();
        rep.emit("format_libraries", format!("no format library (looked in: {}, and in the add-ons)", places.join(", ")), serde_json::json!({ "count": 0, "places": places }));
    }
}

/// `gear-comp --check-kernel FILE.wgsl [--json]`: a Kernel node's code checked with naga alone
/// (no graphics card). Exit 0 when it compiles, 1 with its errors (rustc style, or one JSON
/// object), 2 when the file cannot be read.
pub fn check_kernel(args: &[String]) -> i32 {
    let json = args.iter().any(|a| a == "--json");
    let files: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let [file] = files.as_slice() else {
        eprintln!("usage: gear-comp --check-kernel kernel.wgsl [--json]");
        return EXIT_USAGE;
    };
    let source = match std::fs::read_to_string(file) {
        Ok(s) => s,
        Err(e) => {
            if json {
                println!("{}", serde_json::json!({ "ok": false, "file": file, "error": format!("cannot read {file}: {e}") }));
            } else {
                eprintln!("error: cannot read {file}: {e}");
            }
            return EXIT_USAGE;
        }
    };
    let r = adam_engine::kernel::check(&source);
    let meta = match &r {
        Ok(m) => m.clone(),
        Err(_) => adam_engine::kernel::parse_annotations(&source).0,
    };
    let errors = r.as_ref().err().cloned().unwrap_or_default();
    if json {
        println!(
            "{}",
            serde_json::json!({ "ok": errors.is_empty(), "file": file, "inputs": meta.input_names(), "params": meta.params_json(), "probes": meta.probes_json(), "uses_frame": meta.uses_frame, "errors": errors, "warnings": meta.warnings })
        );
    } else if errors.is_empty() {
        for d in &meta.warnings {
            eprintln!("{}", d.render_warning(file));
        }
        let inputs = if meta.inputs == 0 { "none".to_string() } else { meta.input_names().join(", ") };
        let params: Vec<String> = meta.params.iter().map(|p| format!("{} ({})", p.name, p.ty.name())).collect();
        let probes: Vec<&str> = meta.probes.iter().map(|p| p.name.as_str()).collect();
        let probes = if probes.is_empty() { String::new() } else { format!("; probes {}", probes.join(", ")) };
        println!("ok: {file}: inputs {inputs}; parameters {}{probes}{}", if params.is_empty() { "none".into() } else { params.join(", ") }, if meta.uses_frame { "; reads G.frame" } else { "" });
    } else {
        for d in &errors {
            eprintln!("{}", d.render(file));
        }
        eprintln!("error: {} error(s) in {file}", errors.len());
    }
    if errors.is_empty() { EXIT_OK } else { EXIT_RENDER }
}

/// Python hooks of a farm render: the scripts run first, their handlers get the render's
/// events and call tools on this render's engine (a private bridge, served between steps). A
/// hook never stops or changes the render's outcome: its failures are warnings.
struct Hooks {
    session: Session,
    /// Events the scripts subscribed to, messages still unanswered.
    events: Vec<String>,
    pending: Vec<u64>,
    timeout: Duration,
}

/// The tools a hook may call: the engine's, without a node catalog (no node creation on the farm).
fn hook_tool(engine: &mut Engine, name: &str, args: &serde_json::Value) -> Result<serde_json::Value, String> {
    adam_engine::agent::call(engine, &Vec::new(), name, args)
}

impl Hooks {
    /// The hook scripts of the options and of GEAR_COMP_SCRIPTS, run (each waited for); None when
    /// there is none or Python cannot start (a warning).
    fn start(o: &Options, rep: &Report, engine: &mut Engine, scene: &Path) -> Option<Hooks> {
        let mut files: Vec<PathBuf> = o.scripts.clone();
        files.extend(adam_engine::script_host::farm_scripts());
        if files.is_empty() {
            return None;
        }
        let session = match Session::start() {
            Ok(s) => s,
            Err(e) => {
                rep.warn(&format!("Python hooks not run: {e}"));
                return None;
            }
        };
        let timeout = Duration::from_secs_f64(o.script_timeout.max(0.0));
        let mut h = Hooks { session, events: Vec::new(), pending: Vec::new(), timeout };
        for f in files {
            if !f.is_file() {
                rep.warn(&format!("hook script not found: {}", f.display()));
                continue;
            }
            let id = h.session.host.run_file(&f, serde_json::json!({"scene": scene}));
            let r = h.session.wait(id, h.timeout.max(Duration::from_secs(10)), &mut |n: &str, a: &serde_json::Value| hook_tool(engine, n, a));
            h.notes(rep);
            if r.ok {
                rep.info(&format!("hook script {} ready", f.display()));
            } else {
                warn_failure(rep, &format!("hook script {}", f.display()), &r);
            }
        }
        Some(h)
    }

    /// Sends an event if a hook subscribed to it (answered later; see `pump`).
    fn emit(&mut self, name: &str, data: serde_json::Value, engine: &mut Engine, rep: &Report) {
        self.pump(engine, rep);
        if self.events.iter().any(|e| e == name) && self.session.exited().is_none() {
            let id = self.session.host.send("event", serde_json::json!({"name": name, "data": data}));
            self.pending.push(id);
        }
    }

    /// Serves the hooks' tool calls and reports the handlers that ended.
    fn pump(&mut self, engine: &mut Engine, rep: &Report) {
        self.session.pump(&mut |n: &str, a: &serde_json::Value| hook_tool(engine, n, a));
        self.notes(rep);
        let mut done = Vec::new();
        for &id in &self.pending {
            if let Some(r) = self.session.take_result(id) {
                done.push(id);
                if !r.ok {
                    warn_failure(rep, "hook", &r);
                }
            }
        }
        self.pending.retain(|i| !done.contains(i));
    }

    /// At the end: the handlers still running are waited for, up to the time limit.
    fn finish(&mut self, engine: &mut Engine, rep: &Report) {
        self.pump(engine, rep);
        if self.pending.is_empty() {
            return;
        }
        let ids = std::mem::take(&mut self.pending);
        let results = self.session.wait_all(&ids, self.timeout, &mut |n: &str, a: &serde_json::Value| hook_tool(engine, n, a));
        self.notes(rep);
        for r in results.iter().filter(|r| !r.ok) {
            warn_failure(rep, "hook", r);
        }
    }

    /// What the host said besides answers: registrations, logs, output, its end.
    fn notes(&mut self, rep: &Report) {
        for n in self.session.take_notes() {
            match n {
                FromHost::Register(reg) => {
                    for e in &reg.errors {
                        rep.warn(&format!("hook: {e}"));
                    }
                    self.events = reg.events;
                }
                FromHost::Log { level, text } if level == "warning" || level == "error" => rep.warn(&format!("hook: {text}")),
                FromHost::Log { text, .. } => rep.info(&format!("hook: {text}")),
                FromHost::Output { text, .. } => {
                    for l in text.lines().filter(|l| !l.trim().is_empty()) {
                        rep.info(&format!("hook: {l}"));
                    }
                }
                FromHost::Stderr(l) if !l.trim().is_empty() => rep.info(&format!("hook (python): {l}")),
                FromHost::Exited(how) => rep.warn(&format!("the hooks' Python {how}")),
                FromHost::Invalid(l) => rep.warn(&format!("hook: unreadable line: {l}")),
                _ => {}
            }
        }
    }
}

/// A hook's failure as a warning: the error and, on the following lines, its traceback.
fn warn_failure(rep: &Report, what: &str, r: &RunResult) {
    let mut msg = format!("{what} failed: {}", r.error.as_deref().unwrap_or("error"));
    if let Some(tb) = &r.traceback {
        msg.push('\n');
        msg.push_str(tb);
    }
    rep.warn(&msg);
}

/// The older form: `gear-comp <source> <graph.ron> [--write NAME] [--frames LIST] [--ocio
/// config.ocio] [--pool MB] [--save-graph FILE] [--no-strict]`, or `<source> --recompose <out.exr>
/// [--keep-denoise]` (the sum of the passes; with `--keep-denoise`, a render with `beauty_noisy`
/// gives its denoised beauty plus what the tree changes, as Alt+A's tree does by default).
pub fn run_legacy(args: &[String]) -> i32 {
    match legacy(args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("Error: {e:#}");
            EXIT_RENDER
        }
    }
}

fn legacy(args: &[String]) -> anyhow::Result<i32> {
    use adam_engine::{DiskCache, Graph, Source};
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    if args.len() < 2 {
        eprintln!("{USAGE}");
        return Ok(EXIT_USAGE);
    }
    let frames = match arg("--frames").map(|v| parse_frames(&v, 1)) {
        Some(Err(e)) => {
            eprintln!("Error: {e}");
            return Ok(EXIT_USAGE);
        }
        Some(Ok(f)) => Some(f),
        None => None,
    };
    let strict = !args.iter().any(|a| a == "--no-strict");
    let t0 = Instant::now();
    let pool: u64 = arg("--pool").and_then(|v| v.parse().ok()).unwrap_or(8000);
    let src_path = PathBuf::from(&args[0]);
    if !src_path.is_file() {
        println!("Missing input: {}", src_path.display());
        return Ok(EXIT_MISSING);
    }
    let (mut engine, _device, gpu) = crate::headless_engine(pool)?;
    engine.prepare_batch_pool();
    let source = if adam_engine::image_io::is_image_path(&src_path) { Source::open_image(&src_path, None)? } else { Source::open_exr(&src_path, DiskCache::from_env())? };
    engine.sources.push(source);
    if args[1] == "--recompose" {
        // gear-comp <source.exr> --recompose <out.exr>: tree by lobes + linear float EXR Write
        let Some(out) = args.get(2) else {
            eprintln!("Error: --recompose <out.exr> expected");
            return Ok(EXIT_USAGE);
        };
        let read = engine.graph.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let layers = engine.graph.layers(read, &engine.sources);
        let crypto = engine.sources.first().map(|s| s.crypto.clone()).unwrap_or_default();
        let (fin, lobes, extras) = engine.graph.build_recompose_with(read, &layers, &crypto).ok_or_else(|| anyhow::anyhow!("no lobe"))?;
        println!("recompose: lobes {:?} + {:?}, {} nodes", lobes, extras, engine.graph.ids().count());
        // the sum of the passes, to compare with the render, unless asked otherwise
        let keep = args.iter().any(|a| a == "--keep-denoise");
        for id in engine.graph.ids().collect::<Vec<_>>() {
            if let Some(NodeKind::Switch(sp)) = engine.graph.get_mut(id).filter(|n| n.name.starts_with("keep_denoise")).map(|n| &mut n.kind) {
                sp.which = if keep { 1.0 } else { 0.0 };
                println!("recompose: {}", if keep { "the denoised beauty kept (keep_denoise 1)" } else { "the sum of the passes (keep_denoise 0; --keep-denoise for the denoised beauty)" });
            }
        }
        let pos = engine.graph.get(fin).map(|n| [n.pos[0], n.pos[1] + 200.0]).unwrap_or_default();
        let kind = NodeKind::Write {
            path: out.clone(),
            format: "exr32".into(),
            display: String::new(),
            view: String::new(),
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            range: 0,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: 0,
            custom_last: 0,
            skip_existing: false,
            keep_source: false,
        };
        engine.graph.add("WriteRecompose", kind, vec![Some(fin)], pos);
    } else {
        engine.graph = Graph::load(Path::new(&args[1]))?;
        engine.scene_name = args[1].clone();
        adam_engine::paths::set_scene_files(&[args[1].as_str()]);
        let errors = engine.resolve_reads();
        for e in &errors {
            eprintln!("Read not found: {e}");
        }
        if strict && !errors.is_empty() {
            eprintln!("Error: {} Read(s) not found; --no-strict renders them as black", errors.len());
            return Ok(EXIT_MISSING);
        }
    }
    if let Some(save) = arg("--save-graph") {
        let save = adam_core::scene::destination(Path::new(&save)).map_err(|p| anyhow::anyhow!("--save-graph: {} already exists", p.display()))?;
        engine.graph.save(&save)?;
        println!("graph saved: {}", save.display());
    }
    let only = arg("--write");
    let ocio = arg("--ocio");
    println!("GPU {gpu}, initialisation {:.2} s", t0.elapsed().as_secs_f64());
    let mut done = 0;
    for id in write_nodes(&engine) {
        let name = engine.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
        if only.as_ref().is_some_and(|o| *o != name) {
            continue;
        }
        // --frames LIST: frames of a sequence; otherwise the current frame (a video Write: one clip)
        let mut sink = OutputSink::new();
        for &f in frames.as_deref().unwrap_or(&[engine.graph.frame.max(1)]) {
            engine.forget_missing_frames();
            engine.set_frame(f);
            let stops = |engine: &Engine| {
                let missing = if strict { engine.missing_inputs(id) } else { Vec::new() };
                for m in &missing {
                    println!("Missing input: {m}");
                }
                !missing.is_empty()
            };
            if stops(&engine) {
                return Ok(EXIT_MISSING);
            }
            let mut task = RenderTask::new(&mut engine, id, f)?;
            while !task.eval_done() {
                task.step(&mut engine, None)?;
            }
            // … and the files found missing while computing, before the frame is written
            if stops(&engine) {
                return Ok(EXIT_MISSING);
            }
            let st = task.finish_into(&mut engine, ocio.as_deref(), &mut sink)?;
            println!("{name} [{f}] : {st}");
            if !sink.is_open() {
                println!("Rendered: {}", st.path.display());
            }
        }
        if let Some(v) = sink.finish()? {
            println!("{name}: {} frames, encoder {}", v.frames, v.encoder);
            println!("Rendered: {}", v.path.display());
        }
        done += 1;
    }
    if done == 0 {
        eprintln!("Error: no Write rendered");
        return Ok(EXIT_USAGE);
    }
    println!("total {:.2} s", t0.elapsed().as_secs_f64());
    Ok(EXIT_OK)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn frame_lists() {
        assert_eq!(parse_frames("1001-1005", 1).unwrap(), vec![1001, 1002, 1003, 1004, 1005]);
        assert_eq!(parse_frames("1001-1010x3", 1).unwrap(), vec![1001, 1004, 1007, 1010]);
        assert_eq!(parse_frames("1-10X4", 1).unwrap(), vec![1, 5, 9]);
        assert_eq!(parse_frames("1001,1005,1010-1012", 1).unwrap(), vec![1001, 1005, 1010, 1011, 1012]);
        assert_eq!(parse_frames("1 3 5", 1).unwrap(), vec![1, 3, 5]);
        // negative frames: a single one, ranges across 0, entirely below 0, backwards
        assert_eq!(parse_frames("-5", 1).unwrap(), vec![-5]);
        assert_eq!(parse_frames("-2-2", 1).unwrap(), vec![-2, -1, 0, 1, 2]);
        assert_eq!(parse_frames("-5--3", 1).unwrap(), vec![-5, -4, -3]);
        assert_eq!(parse_frames("-3:-1", 1).unwrap(), vec![-3, -2, -1]);
        assert_eq!(parse_frames("5-1", 1).unwrap(), vec![5, 4, 3, 2, 1]);
        assert_eq!(parse_frames("10-1x4", 1).unwrap(), vec![10, 6, 2]);
        // default step for ranges without their own, duplicates dropped in order
        assert_eq!(parse_frames("1-9,2", 4).unwrap(), vec![1, 5, 9, 2]);
        assert_eq!(parse_frames("3,1-4", 1).unwrap(), vec![3, 1, 2, 4]);
        // mistakes
        for bad in ["", "a-b", "1-", "1-2-3", "1-10x0", "1-10x-2", "1-10xa", "--5", "1..5", "99999999999", "1-100000000"] {
            assert!(parse_frames(bad, 1).is_err(), "{bad:?} accepted");
        }
        assert!(parse_frames("1-5", 0).is_err());
        assert_eq!(parse_range(" -10 - 20 ").unwrap(), (-10, 20));
        assert_eq!(parse_range("7").unwrap(), (7, 7));
    }

    #[test]
    fn options() {
        let o = parse_args(&s(&["--scene", "a/shot.adam", "--write", "W1", "--write=W2", "--frames", "1-10x2", "--chunk", "3-7", "--step", "2", "--skip-existing", "--no-strict", "--gpu", "1", "--json"])).unwrap();
        assert_eq!(o.scene, Some(PathBuf::from("a/shot.adam")));
        assert_eq!(o.writes, s(&["W1", "W2"]));
        assert_eq!((o.frames.as_deref(), o.chunk, o.step), (Some("1-10x2"), Some((3, 7)), 2));
        assert!(o.skip_existing && !o.strict && o.json);
        assert_eq!(o.gpu.as_deref(), Some("1"));
        // the scene as the first argument; negative frame lists are values, not options
        // the views to render: a list, any separator
        let o = parse_args(&s(&["shot.adam", "--views", "left, RIGHT"])).unwrap();
        assert_eq!(o.views, Some(vec!["left".to_string(), "RIGHT".to_string()]));
        assert!(parse_args(&s(&["shot.adam", "--views", " , "])).is_err());
        assert_eq!(parse_args(&s(&["shot.adam"])).unwrap().views, None);
        let o = parse_args(&s(&["shot.adam", "--frames", "-5--1"])).unwrap();
        assert_eq!((o.scene, o.frames.as_deref(), o.strict), (Some(PathBuf::from("shot.adam")), Some("-5--1"), true));
        let o = parse_args(&s(&["shot.adam", "--script", "a.py", "--script=b.py", "--script-timeout", "5"])).unwrap();
        assert_eq!((o.scripts, o.script_timeout), (vec![PathBuf::from("a.py"), PathBuf::from("b.py")], 5.0));
        let o = parse_args(&s(&["--scene", "shot.render-1.adam", "--scene-name", "shot.adam"])).unwrap();
        assert_eq!((o.scene, o.scene_name), (Some(PathBuf::from("shot.render-1.adam")), Some(PathBuf::from("shot.adam"))));
        for bad in [&["--frames"][..], &["--frames", "x"], &["--step", "0"], &["--chunk", "a"], &["--bogus"], &["a.adam", "b.adam"], &["--pool", "12"], &["--script"], &["--script-timeout", "-1"]] {
            assert!(parse_args(&s(bad)).is_err(), "{bad:?} accepted");
        }
        // the frame watchdog: seconds, 0 or more (default 0: off)
        assert_eq!(parse_args(&s(&["shot.adam", "--frame-timeout", "30"])).unwrap().frame_timeout, 30.0);
        assert_eq!(parse_args(&s(&["shot.adam", "--frame-timeout=2.5"])).unwrap().frame_timeout, 2.5);
        assert_eq!(parse_args(&s(&["shot.adam"])).unwrap().frame_timeout, 0.0);
        for bad in [
            &["--frame-timeout", "-1"][..],
            &["--frame-timeout", "x"],
            &["--frame-timeout", "NaN"],
            &["--frame-timeout", "inf"],
            &["--frame-timeout"],
        ] {
            assert!(parse_args(&s(bad)).is_err(), "{bad:?} accepted");
        }
        // which form: scene or the older <source> <graph>
        assert!(is_scene_form(&s(&["--scene", "a.adam"])));
        assert!(is_scene_form(&s(&["shot.adam"])));
        assert!(is_scene_form(&s(&["shot.GcOmP"])));
        for (given, expected) in [("out", "out.gcomp"), ("out.gcomp", "out.gcomp")] {
            let o = parse_args(&s(&["shot.adam", "--save", given])).unwrap();
            assert_eq!(o.save.as_deref(), Some(Path::new(expected)));
        }
        for bad in ["out.txt", "new.adam", "new.gearcomp"] {
            assert!(parse_args(&s(&["shot.gcomp", "--save", bad])).is_err(), "{bad}");
        }
        assert!(is_scene_form(&s(&["shot.ADAM", "--frames", "1-2"])));
        assert!(is_scene_form(&s(&["--help"])));
        assert!(!is_scene_form(&s(&["plate.exr", "graph.ron"])));
        assert!(!is_scene_form(&s(&["plate.exr", "--recompose", "out.exr"])));
        assert!(!is_scene_form(&s(&["plate.adam", "graph.adam"])));
    }

    /// The watchdog's decision: no frame in progress (deadline 0) never stalls; a frame stalls
    /// once past its deadline, not on it. The deadline a frame gets is its start plus the limit.
    #[test]
    fn stall_decision() {
        assert!(!stalled(5_000, 0) && !stalled(i64::MAX, 0));
        assert!(!stalled(4_999, 5_000) && !stalled(5_000, 5_000));
        assert!(stalled(5_001, 5_000));
        let w = Watchdog {
            deadline: Arc::new(AtomicI64::new(0)),
            current: Arc::new(Mutex::new((String::new(), 0))),
            start: Instant::now(),
            timeout: 30.0,
        };
        w.frame_begins("Write1", 1012);
        let d = w.deadline.load(Ordering::Relaxed);
        assert!((30_000..31_000).contains(&d), "{d}");
        assert!(!stalled(d - 1, d) && stalled(d + 1, d));
        assert_eq!(*w.current.lock().unwrap(), ("Write1".to_string(), 1012));
        w.frame_done();
        assert!(!stalled(i64::MAX, w.deadline.load(Ordering::Relaxed)));
    }

    #[test]
    fn frames_of_a_write() {
        let o = |frames: Option<&str>, chunk: Option<(i32, i32)>, step: i32| Options { frames: frames.map(str::to_string), chunk, step, ..Default::default() };
        // default range, stepped
        assert_eq!(frames_for(&o(None, None, 1), Some((1001, 1004)), true).unwrap(), vec![1001, 1002, 1003, 1004]);
        assert_eq!(frames_for(&o(None, None, 2), Some((1001, 1005)), true).unwrap(), vec![1001, 1003, 1005]);
        // a chunk alone is the range; with a list, a filter of it
        assert_eq!(frames_for(&o(None, Some((5, 7)), 1), Some((1, 100)), true).unwrap(), vec![5, 6, 7]);
        assert_eq!(frames_for(&o(Some("1-20x5"), Some((5, 12)), 1), None, true).unwrap(), vec![6, 11]);
        assert!(frames_for(&o(Some("1-3"), Some((5, 12)), 1), None, true).unwrap().is_empty());
        // still image: one frame, the first asked for, else the start of the range
        assert_eq!(frames_for(&o(Some("7-9"), None, 1), Some((1, 5)), false).unwrap(), vec![7]);
        assert_eq!(frames_for(&o(None, None, 1), Some((3, 5)), false).unwrap(), vec![3]);
        assert_eq!(frames_for(&o(None, None, 1), None, true).unwrap(), vec![1]);
    }

    /// A Write of its own range: the range comes from the node without `--frames` (`--frames`
    /// and `--chunk` still win), the frames are numbered whatever it reads; its "Skip frames
    /// already on disk" box counts as `--skip-existing`.
    #[test]
    fn write_own_range_and_skip() {
        let write = |range: u8, first: i32, last: i32, skip: bool| NodeKind::Write {
            path: "out/comp".into(),
            format: "exr16".into(),
            display: String::new(),
            view: String::new(),
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            range,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: first,
            custom_last: last,
            skip_existing: skip,
            keep_source: false,
        };
        assert_eq!(custom_range(&write(3, 1001, 1010, false)), Some((1001, 1010)));
        assert_eq!(custom_range(&write(3, 1010, 1001, false)), Some((1001, 1010)), "first and last swapped by the user");
        assert_eq!(custom_range(&write(0, 1001, 1010, false)), None, "auto: the range stays the scene's");
        assert_eq!(custom_range(&write(1, 1001, 1010, false)), None);
        assert!(skips_existing(&write(0, 0, 0, true)) && !skips_existing(&write(3, 1, 2, false)));
        // the farm's frames of such a Write: its range, unless the task names frames
        let o = |frames: Option<&str>, chunk: Option<(i32, i32)>| Options { frames: frames.map(str::to_string), chunk, ..Default::default() };
        let own = custom_range(&write(3, 5, 7, false));
        assert_eq!(frames_for(&o(None, None), own, true).unwrap(), vec![5, 6, 7]);
        assert_eq!(frames_for(&o(None, Some((6, 9))), own, true).unwrap(), vec![6, 7, 8, 9]);
        assert_eq!(frames_for(&o(Some("1-2"), None), own, true).unwrap(), vec![1, 2]);
        // the settings survive a save and a load; a scene from before them reads back with the defaults
        let mut g = adam_engine::Graph::default();
        g.add("Out", write(3, 1001, 1010, true), vec![None], [0.0, 0.0]);
        let back = adam_engine::Graph::from_ron_str(&g.to_ron_string()).unwrap();
        let kind = &back.get(0).unwrap().kind;
        assert_eq!((custom_range(kind), skips_existing(kind)), (Some((1001, 1010)), true));
        let mut g = adam_engine::Graph::default();
        g.add("Out", write(0, 0, 0, false), vec![None], [0.0, 0.0]);
        let old = g.to_ron_string();
        assert!(!old.contains("custom_first") && !old.contains("custom_last") && !old.contains("skip_existing"), "defaults written: {old}");
        let kind = adam_engine::Graph::from_ron_str(&old).unwrap().get(0).unwrap().kind.clone();
        assert_eq!((custom_range(&kind), skips_existing(&kind)), (None, false));

        // on the GPU: a Constant (no sequence read) → Write 2-3 renders frames 2 and 3 without
        // --frames; ticked, the Write's skip box leaves them on a second run; --scene-name gives {vers}
        let Ok((_e, _, _)) = crate::headless_engine(64) else { return };
        let dir = std::env::temp_dir().join(format!("adam_farm_own_range_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fwd = |p: &Path| p.to_string_lossy().replace('\\', "/");
        let scene = |skip: bool| {
            let mut g = adam_engine::Graph::default();
            let c = g.add(
                "Constant",
                NodeKind::Constant(Box::new(adam_engine::ConstantParams { width: 32, height: 16, ..Default::default() })),
                vec![],
                [0.0, 0.0],
            );
            let mut w = write(3, 2, 3, skip);
            if let NodeKind::Write { path, .. } = &mut w {
                *path = format!("{}/{{vers}}/own", fwd(&dir));
            }
            g.add("Out", w, vec![Some(c)], [0.0, 100.0]);
            let p = dir.join("shot_v03.render-1.adam");
            g.save(&p).unwrap();
            fwd(&p)
        };
        let out = |f: i32| dir.join(format!("v03/own.{f:04}.exr"));
        let name = fwd(&dir.join("shot_v03.adam"));
        assert_eq!(run(&s(&["--scene", &scene(false), "--scene-name", &name, "--pool", "64", "--json"])), EXIT_OK);
        assert!(!out(1).exists() && out(2).exists() && out(3).exists() && !out(4).exists(), "frames 2 and 3 expected");
        let before = std::fs::metadata(out(2)).unwrap().modified().unwrap();
        assert_eq!(run(&s(&["--scene", &scene(true), "--scene-name", &name, "--pool", "64"])), EXIT_OK);
        assert_eq!(std::fs::metadata(out(2)).unwrap().modified().unwrap(), before, "the Write's skip box left the frame");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// End to end on the GPU (skipped without one): a scene reads a 3-frame EXR sequence whose
    /// middle frame is missing; strict render stops with code 3 without writing that frame,
    /// --no-strict renders all three, --skip-existing leaves them, {vers} comes from the scene name.
    #[test]
    fn scene_render_end_to_end() {
        let Ok((mut e, _, _)) = crate::headless_engine(256) else { return };
        let dir = std::env::temp_dir().join(format!("adam_farm_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fwd = |p: &Path| p.to_string_lossy().replace('\\', "/");
        // source sequence: a constant rendered as frames 1 to 3
        let c = e.graph.add("Constant", NodeKind::Constant(Box::new(adam_engine::ConstantParams { width: 64, height: 48, ..Default::default() })), vec![], [0.0, 0.0]);
        let src_pattern = format!("{}/plate.####", fwd(&dir));
        let w = e.graph.add(
            "Write",
            NodeKind::Write {
                path: src_pattern.clone(),
                format: "exr16".into(),
                display: String::new(),
                view: String::new(),
                extra: String::new(),
                proj_id: 0,
                cam_id: 2,
                follow_viewer: false,
                range: 1,
                exr_compression: String::new(),
                out_space: String::new(),
                custom_first: 0,
                custom_last: 0,
                skip_existing: false,
                keep_source: false,
            },
            vec![Some(c)],
            [0.0, 0.0],
        );
        for f in 1..=3 {
            e.set_frame(f);
            crate::render_write(&mut e, w, None, f).unwrap();
        }
        assert!(!crate::temp_path(&dir.join("plate.0001.exr")).exists(), "temporary file left");
        std::fs::remove_file(dir.join("plate.0002.exr")).unwrap();
        // the scene: Read of the sequence → Write in {vers}
        let mut g = adam_engine::Graph::default();
        let rd = g.add("Read1", NodeKind::read(0, format!("{src_pattern}.exr")), vec![], [0.0, 0.0]);
        g.add(
            "Comp",
            NodeKind::Write {
                path: format!("{}/out/{{vers}}/comp", fwd(&dir)),
                format: "exr16".into(),
                display: String::new(),
                view: String::new(),
                extra: String::new(),
                proj_id: 0,
                cam_id: 2,
                follow_viewer: false,
                range: 0,
                exr_compression: "piz".into(),
                out_space: String::new(),
                custom_first: 0,
                custom_last: 0,
                skip_existing: false,
                keep_source: false,
            },
            vec![Some(rd)],
            [0.0, 100.0],
        );
        let scene = dir.join("shot_v07.adam");
        g.save(&scene).unwrap();
        let sc = fwd(&scene);
        let out = |f: i32| dir.join(format!("out/v07/comp.{f:04}.exr"));
        let farm = |extra: &[&str]| {
            let mut a = s(&["--scene", &sc, "--pool", "256"]);
            a.extend(s(extra));
            run(&a)
        };
        assert_eq!(farm(&["--list-writes"]), EXIT_OK);
        assert_eq!(farm(&["--write", "Nope"]), EXIT_USAGE);
        assert_eq!(farm(&["--frames", "5-9", "--chunk", "1-2"]), EXIT_USAGE, "empty chunk: nothing to render");
        assert_eq!(farm(&["--dry-run", "--json"]), EXIT_OK);
        assert!(!out(1).exists(), "dry run wrote a file");
        // strict (default): frame 1 written, frame 2 missing → code 3, nothing under its name
        assert_eq!(farm(&[]), EXIT_MISSING);
        assert!(out(1).exists() && !out(2).exists() && !out(3).exists());
        // frames that exist only
        assert_eq!(farm(&["--frames", "1,3"]), EXIT_OK);
        assert!(out(3).exists());
        // the file carries the scene, the frame and its compression
        let info = adam_exr::info(&out(3)).unwrap();
        let attr = |k: &str| info.parts[0].text_attributes.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(attr("gear-comp/frame").as_deref(), Some("3"));
        assert!(attr("gear-comp/scene").is_some_and(|s| s.ends_with("shot_v07.adam")));
        assert_eq!(info.parts[0].compression, "PIZ");
        // not strict: the missing frame is rendered (the last frame found), the run succeeds
        assert_eq!(farm(&["--no-strict", "--frames", "2"]), EXIT_OK);
        assert!(out(2).exists());
        // skip existing: nothing rendered again
        let before = std::fs::metadata(out(1)).unwrap().modified().unwrap();
        assert_eq!(farm(&["--skip-existing"]), EXIT_OK);
        assert_eq!(std::fs::metadata(out(1)).unwrap().modified().unwrap(), before);
        let leftovers: Vec<_> = std::fs::read_dir(dir.join("out/v07")).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().contains(".tmp-")).collect();
        assert!(leftovers.is_empty(), "temporary files left: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A Read with no file, whose source number comes from the session that saved the scene:
    /// a missing input in strict mode, black otherwise, never a crash on a source number past
    /// the sources.
    #[test]
    fn read_without_file_renders_black() {
        if crate::headless_engine(64).is_err() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("adam_farm_empty_read_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fwd = |p: &Path| p.to_string_lossy().replace('\\', "/");
        let mut g = adam_engine::Graph::default();
        let rd = g.add("Read1", NodeKind::read(5, ""), vec![], [0.0, 0.0]);
        g.add(
            "Out",
            NodeKind::Write {
                path: format!("{}/out.####", fwd(&dir)),
                format: "exr16".into(),
                display: String::new(),
                view: String::new(),
                extra: String::new(),
                proj_id: 0,
                cam_id: 2,
                follow_viewer: false,
                range: 0,
                exr_compression: String::new(),
                out_space: String::new(),
                custom_first: 0,
                custom_last: 0,
                skip_existing: false,
                keep_source: false,
            },
            vec![Some(rd)],
            [0.0, 100.0],
        );
        let scene = dir.join("empty_read.adam");
        g.save(&scene).unwrap();
        // strict (default): a Read with nothing to read is a missing input; otherwise black
        assert_eq!(run(&s(&["--scene", &fwd(&scene), "--pool", "64", "--frames", "1"])), EXIT_MISSING);
        assert_eq!(run(&s(&["--scene", &fwd(&scene), "--pool", "64", "--frames", "1", "--no-strict"])), EXIT_OK);
        assert!(dir.join("out.0001.exr").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// End to end on the GPU (skipped without one or without FFmpeg): a Constant → Write
    /// mov_prores422 over frames 1-10 makes one 10-frame clip with no frame number in its name
    /// (even with #### typed); a chunk that splits the range is refused; --skip-existing leaves
    /// the clip; --dry-run names it once.
    #[test]
    fn video_write_end_to_end() {
        if !adam_video::available() {
            return;
        }
        let Ok((_e, _, _)) = crate::headless_engine(256) else { return };
        let dir = std::env::temp_dir().join(format!("adam_farm_video_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fwd = |p: &Path| p.to_string_lossy().replace('\\', "/");
        let mut g = adam_engine::Graph::default();
        let color = [0.18, 0.05, 0.4, 1.0];
        let c = g.add("Constant", NodeKind::Constant(Box::new(adam_engine::ConstantParams { width: 256, height: 144, color })), vec![], [0.0, 0.0]);
        g.add(
            "Dailies",
            NodeKind::Write {
                path: format!("{}/out/{{vers}}/dailies.####", fwd(&dir)),
                format: "mov_prores422".into(),
                display: crate::icc::SRGB_TEXTURE.into(),
                view: String::new(),
                extra: String::new(),
                proj_id: 0,
                cam_id: 2,
                follow_viewer: false,
                range: 1,
                exr_compression: String::new(),
                out_space: String::new(),
                custom_first: 0,
                custom_last: 0,
                skip_existing: false,
                keep_source: false,
            },
            vec![Some(c)],
            [0.0, 100.0],
        );
        g.fps = 25.0;
        g.in_out = Some((1, 10));
        let scene = dir.join("shot_v02.adam");
        g.save(&scene).unwrap();
        let sc = fwd(&scene);
        let farm = |extra: &[&str]| {
            let mut a = s(&["--scene", &sc, "--pool", "256"]);
            a.extend(s(extra));
            run(&a)
        };
        let clip = dir.join("out/v02/dailies.mov");
        assert_eq!(farm(&["--chunk", "1-5"]), EXIT_USAGE, "a chunk of part of the range is refused");
        assert_eq!(farm(&["--dry-run"]), EXIT_OK);
        assert!(!clip.exists());
        assert_eq!(farm(&["--chunk", "1-10"]), EXIT_OK, "a chunk holding the whole range is fine");
        // (own readers, closed after use: the shared cache would keep the file open and stale)
        let mut rd = adam_video::Reader::open(&clip).unwrap();
        let info = rd.info().clone();
        assert_eq!((info.frames, info.width, info.height, info.fps, info.codec.as_str()), (10, 256, 144, 25.0, "prores"));
        assert_eq!(info.profile, "Standard");
        assert_eq!((info.transfer.as_str(), info.primaries.as_str()), ("IEC61966_2_1", "BT709"));
        // no EXR upstream: time code from the first frame number
        assert_eq!(info.timecode.as_deref(), Some("00:00:00:01"));
        // the colour of the Constant, through the sRGB encoding
        let mut want = color;
        crate::icc::apply(crate::icc::SRGB_TEXTURE, &mut want);
        let px = rd.frame(10).unwrap().to_rgba();
        drop(rd);
        for c in 0..3 {
            assert!((px[c] - want[c]).abs() < 0.01, "channel {c}: {} / {}", px[c], want[c]);
        }
        let files: Vec<String> = std::fs::read_dir(dir.join("out/v02")).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
        assert_eq!(files, vec!["dailies.mov".to_string()], "one file, no temporary left");
        let before = std::fs::metadata(&clip).unwrap().modified().unwrap();
        assert_eq!(farm(&["--skip-existing"]), EXIT_OK);
        assert_eq!(std::fs::metadata(&clip).unwrap().modified().unwrap(), before);
        // frames 3 to 7 only: a 5-frame clip
        assert_eq!(farm(&["--frames", "3-7"]), EXIT_OK);
        assert_eq!(adam_video::Reader::open(&clip).unwrap().info().frames, 5);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// --list-addons is an option of its own, with or without --json, and needs no scene.
    #[test]
    fn list_addons_is_an_option() {
        let o = parse_args(&s(&["--list-addons", "--json"])).unwrap();
        assert!(o.list_addons && o.json && o.scene.is_none());
        assert!(!parse_args(&s(&["--scene", "a.adam"])).unwrap().list_addons);
        // a test program is given no add-on: the list is empty, and that is not an error
        assert_eq!(run(&s(&["--list-addons"])), EXIT_OK);
        assert_eq!(run(&s(&["--list-addons", "--json"])), EXIT_OK);
    }

    /// --check-kernel (no GPU): 0 for good code, 1 with errors (text or JSON), 2 without a file.
    /// Then on the GPU: a scene with a Kernel node renders; a broken kernel stops the render
    /// with code 1 and writes nothing.
    #[test]
    fn kernel_check_and_render() {
        let dir = std::env::temp_dir().join(format!("adam_farm_kernel_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fwd = |p: &Path| p.to_string_lossy().replace('\\', "/");
        let good = dir.join("good.wgsl");
        let bad = dir.join("bad.wgsl");
        std::fs::write(&good, adam_engine::kernel::TEMPLATES[1].1).unwrap();
        std::fs::write(&bad, "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p) * nope;\n}\n").unwrap();
        assert_eq!(run(&s(&["--check-kernel", &fwd(&good)])), EXIT_OK);
        assert_eq!(run(&s(&["--check-kernel", &fwd(&good), "--json"])), EXIT_OK);
        assert_eq!(run(&s(&["--check-kernel", &fwd(&bad)])), EXIT_RENDER);
        assert_eq!(run(&s(&["--check-kernel", &fwd(&bad), "--json"])), EXIT_RENDER);
        assert_eq!(run(&s(&["--check-kernel", &fwd(&dir.join("none.wgsl"))])), EXIT_USAGE);
        assert_eq!(run(&s(&["--check-kernel"])), EXIT_USAGE);
        if crate::headless_engine(64).is_err() {
            return;
        }
        let scene = |name: &str, source: &str| {
            let mut g = adam_engine::Graph::default();
            let mut kp = adam_engine::KernelParams::with_source(source);
            (kp.width, kp.height) = (64, 48);
            let k = g.add("Kernel1", NodeKind::Kernel(Box::new(kp)), vec![None], [0.0, 0.0]);
            g.add(
                "Out",
                NodeKind::Write {
                    path: format!("{}/{name}.####", fwd(&dir)),
                    format: "exr16".into(),
                    display: String::new(),
                    view: String::new(),
                    extra: String::new(),
                    proj_id: 0,
                    cam_id: 2,
                    follow_viewer: false,
                    range: 0,
                    exr_compression: String::new(),
                    out_space: String::new(),
                    custom_first: 0,
                    custom_last: 0,
                    skip_existing: false,
                    keep_source: false,
                },
                vec![Some(k)],
                [0.0, 100.0],
            );
            let path = dir.join(format!("{name}.adam"));
            g.save(&path).unwrap();
            fwd(&path)
        };
        let ok = scene("gradient", adam_engine::kernel::TEMPLATES[5].1);
        assert_eq!(run(&s(&["--scene", &ok, "--pool", "64", "--frames", "1", "--json"])), EXIT_OK);
        assert!(std::fs::metadata(dir.join("gradient.0001.exr")).is_ok_and(|m| m.len() > 0));
        let broken = scene("broken", "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(nope);\n}\n");
        assert_eq!(run(&s(&["--scene", &broken, "--pool", "64", "--frames", "1"])), EXIT_RENDER);
        assert_eq!(run(&s(&["--scene", &broken, "--pool", "64", "--frames", "1", "--json"])), EXIT_RENDER);
        assert!(!dir.join("broken.0001.exr").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Python hooks end to end (skipped without a GPU or a Python: set GEAR_COMP_PYTHON): a hook
    /// records the render's events and calls a tool on the farm's engine for each frame; a
    /// failing handler and a broken script are warnings, every frame is written, exit code 0.
    #[test]
    fn python_hooks_end_to_end() {
        if adam_engine::script_host::python().is_err() {
            eprintln!("skipped: no Python (GEAR_COMP_PYTHON)");
            return;
        }
        if crate::headless_engine(64).is_err() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("adam_farm_hooks_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fwd = |p: &Path| p.to_string_lossy().replace('\\', "/");
        let mut g = adam_engine::Graph::default();
        let c = g.add("Constant", NodeKind::Constant(Box::new(adam_engine::ConstantParams { width: 32, height: 16, ..Default::default() })), vec![], [0.0, 0.0]);
        g.add(
            "Out",
            NodeKind::Write {
                path: format!("{}/out.####", fwd(&dir)),
                format: "exr16".into(),
                display: String::new(),
                view: String::new(),
                extra: String::new(),
                proj_id: 0,
                cam_id: 2,
                follow_viewer: false,
                range: 1,
                exr_compression: String::new(),
                out_space: String::new(),
                custom_first: 0,
                custom_last: 0,
                skip_existing: false,
                keep_source: false,
            },
            vec![Some(c)],
            [0.0, 100.0],
        );
        g.in_out = Some((1, 2));
        let scene = dir.join("hooks.adam");
        g.save(&scene).unwrap();
        let hooks = dir.join("hooks.py");
        std::fs::write(
            &hooks,
            r#"import json, os
import gear_comp

log = os.path.join(os.path.dirname(args["scene"]), "events.jsonl")

def note(e):
    with open(log, "a") as f:
        f.write(json.dumps(e) + "\n")

gear_comp.on("render_started", note)
gear_comp.on("render_finished", note)

@gear_comp.on("render_frame_done")
def done(e):
    e["engine_frame"] = gear_comp.tools.scene_overview()["frame"]
    e["exists"] = os.path.isfile(e["path"])
    note(e)
"#,
        )
        .unwrap();
        let bad = dir.join("bad.py");
        std::fs::write(&bad, "import gear_comp\ngear_comp.on('render_frame_done', lambda e: 1 / 0)\n").unwrap();
        let broken = dir.join("broken.py");
        std::fs::write(&broken, "def (:\n").unwrap();
        let a = s(&["--scene", &fwd(&scene), "--pool", "64", "--script", &fwd(&hooks), "--script", &fwd(&bad), "--script", &fwd(&broken), "--script", &fwd(&dir.join("missing.py"))]);
        assert_eq!(run(&a), EXIT_OK);
        assert!(dir.join("out.0001.exr").exists() && dir.join("out.0002.exr").exists());
        let text = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        let ev: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(ev.len(), 4, "{text}");
        assert_eq!(ev[0]["event"], "render_started");
        assert_eq!(ev[0]["frames"], serde_json::json!([1, 2]));
        assert_eq!(ev[0]["writes"], serde_json::json!(["Out"]));
        for (k, e) in ev[1..3].iter().enumerate() {
            assert_eq!(e["event"], "render_frame_done");
            assert_eq!(e["frame"], k as i64 + 1);
            // the tool ran on the farm's engine (handlers run beside the render: at this frame or a later one)
            assert!(e["engine_frame"].as_i64().is_some_and(|f| f > k as i64 && f <= 2), "{e}");
            assert_eq!(e["write"], "Out");
            assert_eq!(e["exists"], true);
        }
        assert_eq!(ev[3]["event"], "render_finished");
        assert_eq!((ev[3]["ok"].clone(), ev[3]["exit_code"].clone()), (serde_json::json!(true), serde_json::json!(0)));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
