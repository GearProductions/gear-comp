//! gear-comp: execution of Write nodes (full-frame render at level 0).
//!
//! Pipeline: evaluation by bands of tiles on the GPU → batched readback →
//! RGBA f32 image in RAM → exact OCIO transform (CPU, parallel) if a
//! display/view is requested → EXR write (ZIP 1 line, like Karma),
//! 16-bit PNG or 16-bit TIFF… or, for the video formats (ProRes, DNxHR, H.264), one frame
//! appended to the clip an `OutputSink` keeps open across the range.

pub mod catalog;
pub mod farm;
pub mod icc;
pub mod keep_source;
pub mod matte_model;
mod png_tag;
pub mod queue;
use adam_core::{tile_grid, TileCoord, TILE};
use adam_engine::{soft_gpu, Engine, NodeKind, RGBA};
use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Debug, Default)]
pub struct RenderStats {
    pub path: PathBuf,
    /// The other files written for the same frame: one per other view of a multi-view scene.
    pub more: Vec<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub eval_s: f64,
    pub readback_s: f64,
    pub ocio_s: f64,
    pub write_s: f64,
    pub total_s: f64,
}

impl std::fmt::Display for RenderStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} ({}x{}) in {:.2} s: GPU {:.2} s, readback {:.2} s, OCIO {:.2} s, writing {:.2} s",
            self.path.display(),
            self.width,
            self.height,
            self.total_s,
            self.eval_s,
            self.readback_s,
            self.ocio_s,
            self.write_s
        )?;
        if !self.more.is_empty() {
            write!(f, " (+{} view(s))", self.more.len())?;
        }
        Ok(())
    }
}

/// Root of a studio's projects share: the environment variable `GEAR_COMP_STUDIO_ROOT` as it is when
/// the program runs, else as it was when the program was built (a studio's own build). Nothing
/// when neither names one: the program itself knows no studio's paths.
pub fn studio_root() -> Option<String> {
    let run = std::env::var("GEAR_COMP_STUDIO_ROOT").ok();
    studio_root_from(run.as_deref()).or_else(|| studio_root_from(option_env!("GEAR_COMP_STUDIO_ROOT")))
}

/// The root from a value of `GEAR_COMP_STUDIO_ROOT` (None or empty: none), with forward slashes and
/// no slash at the end.
pub fn studio_root_from(var: Option<&str>) -> Option<String> {
    let root = var.map(str::trim).filter(|v| !v.is_empty())?.replace('\\', "/");
    let trimmed = root.trim_end_matches('/');
    Some(if trimmed.is_empty() { "/".to_string() } else { trimmed.to_string() })
}

/// Studio Write paths (tags replaced at render time), under the studio root; none without a
/// studio root. No extension: it comes from the Write's format.
pub fn studio_compo() -> Option<String> {
    studio_root().map(|root| studio_compo_under(&root))
}

pub fn studio_exchange() -> Option<String> {
    studio_root().map(|root| studio_exchange_under(&root))
}

fn studio_compo_under(root: &str) -> String {
    format!("{root}/{{proj}}/03_OUTPUT/{{cam}}/COMPO/{{vers}}{{extra}}/{{cam}}")
}

fn studio_exchange_under(root: &str) -> String {
    format!("{root}/{{proj}}/03_OUTPUT/{{cam}}/EXCHANGE/{{vers}}{{extra}}/{{cam}}_id1_{{vers}}.####")
}

/// The path of a new Write: the studio's COMPO path when a studio root is set, else
/// `renders/out` beside the scene.
pub fn new_write_path() -> String {
    studio_compo().unwrap_or_else(|| "renders/out".to_string())
}

/// Write formats: images (one file per frame), then videos (one file for the whole range, see
/// `adam_video::PRESETS`). tga8: uncompressed, tga8rle: run-length compressed; jpeg8: quality 95.
pub const FORMATS: [&str; 26] = [
    "exr16",
    "exr32",
    "png8",
    "png16",
    "tiff16",
    "dpx10",
    "tga8",
    "tga8rle",
    "jpeg8",
    "mov_prores_proxy",
    "mov_prores_lt",
    "mov_prores422",
    "mov_prores422hq",
    "mov_prores4444",
    "mov_prores4444xq",
    "mov_dnxhr_lb",
    "mov_dnxhr_sq",
    "mov_dnxhr_hq",
    "mov_dnxhr_hqx",
    "mov_dnxhr_444",
    "mxf_dnxhr_lb",
    "mxf_dnxhr_sq",
    "mxf_dnxhr_hq",
    "mxf_dnxhr_hqx",
    "mxf_dnxhr_444",
    "mp4_h264",
];

/// Is this Write format a video (one clip for the whole range) rather than an image per frame?
pub fn is_video_format(format: &str) -> bool {
    adam_video::preset(format).is_some()
}

/// What the format list shows for a format: the video presets by name, the image formats as they are.
pub fn format_label(format: &str) -> &str {
    adam_video::preset(format).map(|p| p.label).unwrap_or(format)
}

/// EXR compressions a Write can choose (the `exr` crate writes all of them). Empty: zip1.
pub const EXR_COMPRESSIONS: [&str; 10] = ["none", "rle", "zip1", "zip16", "piz", "pxr24", "b44", "b44a", "dwaa", "dwab"];

/// The `exr` crate compression of a Write's setting (unknown or empty: ZIP 1 line, as before).
pub fn exr_compression(name: &str) -> exr::compression::Compression {
    use exr::compression::Compression as C;
    match name.trim().to_ascii_lowercase().as_str() {
        "none" | "uncompressed" => C::Uncompressed,
        "rle" => C::RLE,
        "zip16" | "zips16" | "zip" => C::ZIP16,
        "piz" => C::PIZ,
        "pxr24" => C::PXR24,
        "b44" => C::B44,
        "b44a" => C::B44A,
        "dwaa" => C::DWAA(None),
        "dwab" => C::DWAB(None),
        _ => C::ZIP1,
    }
}

/// Does the format store straight (not premultiplied) alpha? Those get unpremultiplied
/// colours; formats without alpha (DPX RGB, JPEG, videos but ProRes 4444) keep the image over
/// black, EXR stays premultiplied.
pub fn straight_alpha(format: &str) -> bool {
    format.starts_with("png") || format.starts_with("tif") || format.starts_with("tga") || adam_video::preset(format).is_some_and(|p| p.has_alpha())
}

/// Version of a scene, like the studio Write (now in `adam_engine::paths`).
pub use adam_engine::paths::scene_version;

/// Byte index of the first occurrence of `needle` in `hay`, ASCII letters compared without
/// case; always a valid index into `hay` (non-ASCII text before it is left as it is).
fn find_ignore_case(hay: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.char_indices().map(|(i, _)| i).find(|&i| hay.as_bytes()[i..].get(..needle.len()).is_some_and(|b| b.eq_ignore_ascii_case(needle.as_bytes())))
}

/// Studio Write tags: {proj} and {cam} = folders of the render path after the last folder of
/// the studio root (after "SHOWS/" for a root X:/SHOWS) at the given ranks, nothing without a
/// studio root; {vers} = scene version, {extra} = "/folder" or nothing.
pub fn expand_tokens(template: &str, read_file: Option<&str>, scene: &str, extra: &str, proj_id: u32, cam_id: u32) -> String {
    expand_tokens_under(studio_root().as_deref().unwrap_or(""), template, read_file, scene, extra, proj_id, cam_id)
}

/// `expand_tokens` with the studio root given.
pub fn expand_tokens_under(root: &str, template: &str, read_file: Option<&str>, scene: &str, extra: &str, proj_id: u32, cam_id: u32) -> String {
    let rf = read_file.unwrap_or("").replace('\\', "/");
    // no root, or one without a folder name ("/"): no folder to count from, {proj} and {cam} are empty
    let marker = root.trim_end_matches('/').rsplit('/').next().filter(|m| !m.is_empty()).map(|m| format!("{m}/"));
    let after = marker.and_then(|m| find_ignore_case(&rf, &m).map(|i| rf[i + m.len()..].to_string())).unwrap_or_default();
    let parts: Vec<&str> = after.split('/').collect();
    let get = |k: u32| parts.get(k as usize).copied().unwrap_or("").to_string();
    let extra = if extra.trim().is_empty() { String::new() } else { format!("/{}", extra.trim().trim_matches('/')) };
    template.replace("{proj}", &get(proj_id)).replace("{cam}", &get(cam_id)).replace("{vers}", &scene_version(scene)).replace("{extra}", &extra)
}

/// A fixed mode gives the same answer even before the inputs are available.
fn sequence_setting(range: u8) -> Option<bool> {
    match range {
        1 | 3 => Some(true),
        2 => Some(false),
        _ => None,
    }
}

/// Does Write `node` render a sequence? Write setting (sequence, or its own range), or (auto)
/// like the upstream Read.
pub fn write_is_seq(engine: &Engine, node: usize) -> bool {
    match engine.graph.get(node).map(|n| &n.kind) {
        Some(NodeKind::Write { range, .. }) => sequence_setting(*range).unwrap_or_else(|| engine.upstream_is_seq(node)),
        _ => false,
    }
}

/// Extension of a Write format.
pub fn format_ext(format: &str) -> &'static str {
    if let Some(p) = adam_video::preset(format) {
        p.container.ext()
    } else if format.starts_with("png") {
        "png"
    } else if format.starts_with("tif") {
        "tiff"
    } else if format.starts_with("dpx") {
        "dpx"
    } else if format.starts_with("tga") {
        "tga"
    } else if format.starts_with("jp") {
        "jpg"
    } else {
        "exr"
    }
}

/// The name without its output extension (.exr, .png, .tif, .tiff, .jpg, .jpeg, .dpx, .tga,
/// and the videos' .mov, .mxf, .mp4), if it has one; also returns the removed extension.
pub fn strip_image_ext(path: &str) -> (&str, Option<&str>) {
    let slash = path.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
    if let Some(d) = path[slash..].rfind('.') {
        let ext = &path[slash + d + 1..];
        if ["exr", "png", "tif", "tiff", "jpg", "jpeg", "dpx", "tga", "mov", "mxf", "mp4"].iter().any(|e| ext.eq_ignore_ascii_case(e)) {
            return (&path[..slash + d], Some(ext));
        }
    }
    (path, None)
}

/// The format matching a typed extension, keeping the current depth if it fits.
pub fn format_for_ext(ext: &str, current: &str) -> String {
    let want = match ext.to_ascii_lowercase().as_str() {
        "png" => "png",
        "tif" | "tiff" => "tiff",
        "dpx" => "dpx",
        "tga" => "tga",
        "jpg" | "jpeg" => "jpg",
        "mov" => "mov",
        "mxf" => "mxf",
        "mp4" => "mp4",
        _ => "exr",
    };
    if format_ext(current) == want {
        return current.to_string();
    }
    match want {
        "png" => "png8",
        "tiff" => "tiff16",
        "dpx" => "dpx10",
        "tga" => "tga8",
        "jpg" => "jpeg8",
        "mov" => "mov_prores422hq",
        "mxf" => "mxf_dnxhr_hq",
        "mp4" => "mp4_h264",
        _ => "exr16",
    }
    .to_string()
}

/// The path with the format's extension (any extension typed in the name is replaced).
pub fn with_format_ext(path: &str, format: &str) -> String {
    format!("{}.{}", strip_image_ext(path).0, format_ext(format))
}

/// The path without its frame-number token (`####`, `%04d`, `$F4`, `@@@@`) and the separator
/// before it (`shot.####.mov` → `shot.mov`, `shot_####_v2.mov` → `shot_v2.mov`): a video is one
/// file for the whole range.
pub fn strip_frame_token(path: &str) -> String {
    let Some(t) = adam_engine::seq::frame_token(path) else { return path.to_string() };
    let mut before = &path[..t.start];
    if before.ends_with(['.', '_', '-']) {
        before = &before[..before.len() - 1];
    }
    let joined = format!("{before}{}", &path[t.end..]);
    // the token was the whole file name: "video"
    let slash = joined.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
    if joined[slash..].is_empty() || joined[slash..].starts_with('.') {
        format!("{}video{}", &joined[..slash], &joined[slash..])
    } else {
        joined
    }
}

/// Full output path of a Write: tags, format extension, sequence number (none for a video: one
/// file for the whole range); then made a path of this workstation (`adam_engine::paths::resolve`:
/// variables, share table, relative to the scene's folder).
#[allow(clippy::too_many_arguments)]
pub fn write_output_path(path: &str, format: &str, read_file: Option<&str>, scene: &str, extra: &str, proj_id: u32, cam_id: u32, seq: bool) -> String {
    let named = with_format_ext(&expand_tokens(path, read_file, scene, extra, proj_id, cam_id), format);
    let p = if is_video_format(format) { strip_frame_token(&named) } else { seq_path(&named, seq) };
    let dir = std::path::Path::new(scene).parent().filter(|d| !d.as_os_str().is_empty());
    adam_engine::paths::resolve(&p, dir)
}

/// Sequence without a number in the path: `.####` is added before the extension.
pub fn seq_path(path: &str, seq: bool) -> String {
    if !seq || adam_engine::seq::is_pattern(path) {
        return path.to_string();
    }
    let slash = path.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
    match path[slash..].rfind('.') {
        Some(d) => format!("{}.####{}", &path[..slash + d], &path[slash + d..]),
        None => format!("{path}.####"),
    }
}

/// Does output path `path` (as `write_output_template` makes it) name no file: nothing before its
/// extension, or only the frame number `seq_path` adds (".exr", ".####.exr")? A frame number the
/// path gives as the whole name (`####.exr`) is a name.
pub fn names_no_file(path: &str) -> bool {
    let file = &path[path.rfind(['/', '\\']).map_or(0, |i| i + 1)..];
    let stem = strip_image_ext(file).0;
    stem.trim().is_empty() || stem.strip_prefix('.').is_some_and(|s| adam_engine::seq::frame_token(s).is_some_and(|t| t.start == 0 && t.end == s.len()))
}

/// The views a Write renders: the scene's, or those of `only` (the command line's `--views`, any
/// case) the scene has, in the scene's order. Empty for a scene without views.
pub fn write_views(engine: &Engine, only: Option<&[String]>) -> Vec<String> {
    graph_views(&engine.graph, only)
}

fn graph_views(graph: &adam_engine::Graph, only: Option<&[String]>) -> Vec<String> {
    let all = &graph.views;
    match only {
        Some(want) => all.iter().filter(|v| want.iter().any(|w| w.eq_ignore_ascii_case(v))).cloned().collect(),
        None => all.clone(),
    }
}

/// Do the views of a render go into one file (a stereo EXR: one image per view in it)? Several
/// views, an EXR format and no view token in the path.
pub fn views_in_one_file(template: &str, format: &str, n_views: usize) -> bool {
    n_views > 1 && format.starts_with("exr") && !adam_engine::views::has_view_token(template)
}

/// The output path of view `view` of a Write whose path is `template` (as
/// `write_output_template` gives it) when `n_views` views are rendered: `%V` / `%v` replaced; a
/// path without them that is not one file for all views (a PNG, a DPX…) gets `_<view>` after its
/// name, before the frame number (`shot.####.png` → `shot_left.####.png`), so no view writes
/// over another's file.
pub fn view_output_path(template: &str, view: &str, format: &str, n_views: usize) -> String {
    if adam_engine::views::has_view_token(template) {
        return adam_engine::views::substitute(template, view);
    }
    if n_views <= 1 || views_in_one_file(template, format, n_views) || view.is_empty() {
        return template.to_string();
    }
    let slash = template.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
    let (stem, ext) = strip_image_ext(template);
    let ext = ext.map(|e| format!(".{e}")).unwrap_or_default();
    let at = match adam_engine::seq::frame_token(stem) {
        Some(t) if t.start >= slash => {
            let before = &stem[..t.start];
            if before.len() > slash && before.ends_with(['.', '_', '-']) { t.start - 1 } else { t.start }
        }
        _ => stem.len(),
    };
    format!("{}_{view}{}{ext}", &stem[..at], &stem[at..])
}

/// Runs `f` with the engine showing view `view` (the graph rehashed for it), then puts the view
/// shown before back. None, or the view already shown: `f` as it is.
pub fn in_view<R>(engine: &mut Engine, view: Option<&str>, f: impl FnOnce(&mut Engine) -> R) -> R {
    let Some(v) = view.filter(|v| !engine.graph.views.is_empty() && !engine.graph.current_view().eq_ignore_ascii_case(v)) else { return f(engine) };
    let before = engine.graph.view.clone();
    engine.set_view(v);
    engine.graph.rehash(&engine.sources);
    let r = f(engine);
    engine.set_view(&before);
    engine.graph.rehash(&engine.sources);
    r
}

/// The files Write `node` writes at `frame`: one per view rendered (`only`: the command line's
/// `--views`), one for a scene without views or a stereo EXR.
pub fn output_files(engine: &Engine, node: usize, frame: i32, only: Option<&[String]>) -> Result<Vec<PathBuf>> {
    let template = write_output_template(engine, node)?;
    let format = match engine.graph.get(node).map(|n| &n.kind) {
        Some(NodeKind::Write { format, .. }) => format.as_str(),
        _ => "",
    };
    Ok(template_files(&template, format, frame, &write_views(engine, only)))
}

fn template_files(template: &str, format: &str, frame: i32, views: &[String]) -> Vec<PathBuf> {
    if views.is_empty() || views_in_one_file(template, format, views.len()) || is_video_format(format) {
        let first = views.first().map_or(String::new(), |v| view_output_path(template, v, format, 1));
        return vec![resolve_path(if first.is_empty() { template } else { &first }, frame)];
    }
    views.iter().map(|v| resolve_path(&view_output_path(template, v, format, views.len()), frame)).collect()
}

/// Replaces the frame number token (`####`, `%04d`, `$F4`, `@@@@`, see `adam_engine::seq`) with the frame number.
pub fn resolve_path(path: &str, frame: i32) -> PathBuf {
    PathBuf::from(adam_engine::seq::frame_path(path, frame))
}

/// Renders Write node `node`. `ocio_config` is used if the Write requests a display/view.
pub fn render_write(engine: &mut Engine, node: usize, ocio_config: Option<&str>, frame: i32) -> Result<RenderStats> {
    let mut task = RenderTask::new(engine, node, frame)?;
    while !task.eval_done() {
        task.step(engine, None)?;
    }
    task.finish(engine, ocio_config)
}

/// `render_write` for one frame of a range: a video Write appends the frame to the clip `sink`
/// keeps open (frames in order; `sink.finish()` after the last).
pub fn render_write_to(engine: &mut Engine, node: usize, ocio_config: Option<&str>, frame: i32, sink: &mut OutputSink) -> Result<RenderStats> {
    let mut task = RenderTask::new(engine, node, frame)?;
    while !task.eval_done() {
        task.step(engine, None)?;
    }
    task.finish_into(engine, ocio_config, sink)
}

/// One view's image of a multi-view render, kept until the frame is written.
struct ViewImage {
    view: String,
    path: String,
    w: u32,
    h: u32,
    img: Vec<f32>,
    /// The source kept where the mask is 0 (the Write's "keep source"), this view's.
    keep: Option<keep_source::KeepSource>,
}

/// Step-by-step render of a Write (Gear Comp: progress bar between two UI frames):
/// exact export preparation, batches of tiles, then file write. Same result as
/// `render_write` (which simply chains the steps). A scene with views renders each view in turn
/// (the engine shows it during each step, the view shown before is put back after), then writes
/// a file per view, or one stereo EXR.
pub struct RenderTask {
    input: usize,
    /// The views rendered, in order (empty: a scene without views), the one being computed, the
    /// images of those done, the output path with its view tokens, whether all go in one file.
    views: Vec<String>,
    vi: usize,
    done: Vec<ViewImage>,
    template: String,
    one_file: bool,
    name: String,
    w: u32,
    h: u32,
    tiles: Vec<TileCoord>,
    next: usize,
    band: usize,
    img: Vec<f32>,
    eval_s: f64,
    readback_s: f64,
    prepare_s: f64,
    path: String,
    format: String,
    display: String,
    view: String,
    /// Output colour space (OCIO); empty: the display / view.
    out_space: String,
    frame: i32,
    t_all: Instant,
    prepared: bool,
    exr_compression: String,
    meta: OutputMeta,
    /// GPU error record when the render started: a failure after it fails the render.
    gpu_mark: u64,
    /// The Write node rendered.
    node: usize,
    /// "Keep source where mask is 0": the source file and mask of the view being computed, and
    /// where the mask is 0 (one per pixel, filled with the tiles).
    keep: Option<keep_source::KeepPlan>,
    keep_bits: Vec<bool>,
}

/// What a written file says about itself besides its pixels (EXR attributes, DPX header).
#[derive(Clone, Debug, Default)]
pub struct OutputMeta {
    /// Scene file (`gear-comp/scene`).
    pub scene: String,
    /// Frame rendered (`gear-comp/frame`).
    pub frame: i32,
    /// Text attributes passed through from the EXR read upstream (name, raw bytes).
    pub attributes: Vec<(String, Vec<u8>)>,
    pub timecode: Option<exr::meta::attribute::TimeCode>,
    /// Frames per second as a fraction (25/1, 24000/1001…).
    pub fps: Option<(i32, u32)>,
}

/// Frame rate as the fraction EXR stores: the NTSC rates as /1001, whole rates as /1.
/// A scene's playback rate: its own, 25 when unset (0), as `Graph::fps` documents.
pub fn scene_fps(fps: f32) -> f32 {
    if fps > 0.0 { fps } else { 25.0 }
}

pub fn fps_fraction(fps: f32) -> Option<(i32, u32)> {
    if !(fps.is_finite() && fps > 0.0) {
        return None;
    }
    for base in [24.0f32, 30.0, 48.0, 60.0, 120.0] {
        if (fps - base * 1000.0 / 1001.0).abs() < 0.005 {
            return Some(((base * 1000.0) as i32, 1001));
        }
    }
    if (fps - fps.round()).abs() < 1e-4 {
        Some((fps.round() as i32, 1))
    } else {
        Some(((fps * 1000.0).round() as i32, 1000))
    }
}

/// Metadata of the output of Write `node` at the current frame: scene, frame, and what the
/// EXR read upstream (main inputs) carries: its text attributes (Cryptomatte manifests left
/// out: their channels are not written; the name of its colour space too: the pixels written are
/// not in it), time code and frame rate (else the scene's rate).
pub fn output_meta(engine: &Engine, node: usize) -> OutputMeta {
    let mut meta = OutputMeta { scene: engine.scene_name.clone(), frame: engine.graph.frame, ..Default::default() };
    let upstream = engine.upstream_file(node).filter(|f| f.to_ascii_lowercase().ends_with(".exr"));
    if let Some(md) = upstream.and_then(|f| exr::meta::MetaData::read_from_file(&f, false).ok()) {
        if let Some(h) = md.headers.first() {
            for (k, v) in h.shared_attributes.other.iter().chain(h.own_attributes.other.iter()) {
                let key = k.to_string();
                if let exr::meta::attribute::AttributeValue::Text(t) = v {
                    if !key.starts_with("cryptomatte/") && !["gear-comp/", "adam/"].iter().any(|ours| key.starts_with(ours)) && !adam_engine::exr_space::names_a_space(&key) && !meta.attributes.iter().any(|(n, _)| *n == key) {
                        meta.attributes.push((key, t.bytes().to_vec()));
                    }
                }
            }
            meta.attributes.sort();
            meta.timecode = h.shared_attributes.time_code;
            // a rate of 0, below 0 or over 0 frames (a broken attribute): the scene's, below
            meta.fps = h.own_attributes.frames_per_second.filter(|&(n, d)| n > 0 && d > 0);
        }
    }
    if meta.fps.is_none() {
        // a scene's 0 is 25, as its burn-ins and expressions read it (a clip came out at 24 fps,
        // an EXR with no rate)
        meta.fps = fps_fraction(scene_fps(engine.graph.fps));
    }
    meta
}

/// Output path of Write `node` (tags resolved, extension of its format, `####` for a
/// sequence), as the upstream Read is at the current frame.
pub fn write_output_template(engine: &Engine, node: usize) -> Result<String> {
    let n = engine.graph.get(node).ok_or_else(|| anyhow!("node {node} missing"))?;
    let NodeKind::Write { path, format, extra, proj_id, cam_id, .. } = &n.kind else { return Err(anyhow!("{} is not a Write", n.name)) };
    let read_file = engine.upstream_file(node);
    Ok(write_output_path(path, format, read_file.as_deref(), &engine.scene_name, extra, *proj_id, *cam_id, write_is_seq(engine, node)))
}

/// The files of every Read upstream of `node`, through all its inputs (as `missing_inputs` walks).
fn upstream_reads(engine: &Engine, node: usize) -> Vec<String> {
    let (mut out, mut seen, mut stack) = (Vec::new(), std::collections::HashSet::new(), vec![node]);
    while let Some(i) = stack.pop() {
        if !seen.insert(i) {
            continue;
        }
        let Some(n) = engine.graph.get(i) else { continue };
        if matches!(n.kind, NodeKind::Read { .. }) {
            out.extend(engine.upstream_file(i));
        }
        stack.extend(n.inputs.iter().flatten().copied());
    }
    out
}

impl RenderTask {
    /// The render of Write `node` at `frame`, every view of the scene.
    pub fn new(engine: &mut Engine, node: usize, frame: i32) -> Result<RenderTask> {
        Self::with_views(engine, node, frame, None)
    }

    /// `new`, the views limited to `only` (the command line's `--views`; None: every view).
    pub fn with_views(engine: &mut Engine, node: usize, frame: i32, only: Option<&[String]>) -> Result<RenderTask> {
        let mut views = write_views(engine, only);
        if views.is_empty() && !engine.graph.views.is_empty() {
            let asked = only.map(|o| o.join(", ")).unwrap_or_default();
            return Err(anyhow!("none of the views asked for ({asked}) is one of the scene's ({})", engine.graph.views.join(", ")));
        }
        let template = write_output_template(engine, node)?;
        let format = match engine.graph.get(node).map(|n| &n.kind) {
            Some(NodeKind::Write { format, .. }) => format.clone(),
            _ => String::new(),
        };
        // a video is one clip: the first view only
        if is_video_format(&format) {
            views.truncate(1);
        }
        let n = views.len();
        let one_file = views_in_one_file(&template, &format, n);
        let mut task = in_view(engine, views.first().map(String::as_str), |e| Self::new_in_view(e, node, frame, views.first().map(String::as_str), n))?;
        // every view's output, never a file it reads
        for v in views.iter().skip(1) {
            in_view(engine, Some(v), |e| task.check_output(e, &view_output_path(&template, v, &format, n)))?;
        }
        task.views = views;
        task.template = template;
        task.one_file = one_file;
        Ok(task)
    }

    /// Fails when output path `path` (with its frame token) is a file Read upstream reads.
    fn check_output(&self, engine: &Engine, path: &str) -> Result<()> {
        let out = resolve_path(path, self.frame);
        for read in upstream_reads(engine, self.input) {
            if adam_engine::paths::same(&out.to_string_lossy(), &resolve_path(&read, self.frame).to_string_lossy()) {
                return Err(anyhow!("{}: {} is a file it reads: nothing written (give the Write another path)", self.name, out.display()));
            }
        }
        Ok(())
    }

    /// The render in the view the engine shows now (`view`, one of `n_views`; None without views).
    fn new_in_view(engine: &mut Engine, node: usize, frame: i32, view_name: Option<&str>, n_views: usize) -> Result<RenderTask> {
        let t_all = Instant::now();
        let n = engine.graph.get(node).ok_or_else(|| anyhow!("node {node} missing"))?.clone();
        let NodeKind::Write { format, display, view, follow_viewer, exr_compression, out_space, keep_source, .. } = n.kind else { return Err(anyhow!("{} is not a Write", n.name)) };
        // studio tags and "like the viewer" transform
        let template = write_output_template(engine, node)?;
        let path = view_output_path(&template, view_name.unwrap_or(""), &format, n_views);
        // a path naming no file (empty, a folder, a tag that came out empty: {cam} of a plate
        // outside the studio tree) wrote a file named only by its extension (".exr", ".0001.exr")
        if names_no_file(&path) {
            return Err(anyhow!("{}: the output path names no file ({}): give the Write a file name", n.name, path));
        }
        let mut meta = output_meta(engine, node);
        meta.frame = frame;
        let (display, view) = match (&engine.viewer_ocio, follow_viewer) {
            (Some((d, v)), true) => (d.clone(), v.clone()),
            _ => (display, view),
        };
        // (a wire from a node the scene does not have, a scene edited by hand: not connected either)
        let input = n.inputs.first().copied().flatten().filter(|&i| engine.graph.get(i).is_some()).ok_or_else(|| anyhow!("{}: input not connected", n.name))?;
        // Not over a file it reads (a Write given its plate's own path, or a precomp read back
        // further down): the plate was rendered into, then replaced by the result, the original
        // gone. Every Read upstream, through every input (a Merge's A, masks, a Switch's others).
        let out = resolve_path(&path, frame);
        for read in upstream_reads(engine, input) {
            if adam_engine::paths::same(&out.to_string_lossy(), &resolve_path(&read, frame).to_string_lossy()) {
                return Err(anyhow!("{}: {} is a file it reads: nothing written (give the Write another path)", n.name, out.display()));
            }
        }
        let (w, h) = engine.graph.size(input, &engine.sources);
        // the whole image is kept until written: asked of the system first (a damaged file's size, an
        // EXR display window a billion pixels high, asked for 592 GB and the program stopped)
        if adam_core::alloc_probe::fallible(|| Vec::<f32>::new().try_reserve_exact(w as usize * h as usize * 4).is_err()) {
            return Err(anyhow!("{}: an image of {w} x {h} pixels is more memory than there is", n.name));
        }
        // the source kept where the mask is 0: every reason it cannot be, before computing
        let keep = if keep_source { Some(keep_source::plan(engine, node, &format, frame, w, h, &out)?) } else { None };
        if let Some(k) = &keep {
            for read in upstream_reads(engine, k.mask) {
                if adam_engine::paths::same(&out.to_string_lossy(), &resolve_path(&read, frame).to_string_lossy()) {
                    return Err(anyhow!("{}: {} is a file it reads: nothing written (give the Write another path)", n.name, out.display()));
                }
            }
        }
        let keep_bits = if keep.is_some() { vec![false; w as usize * h as usize] } else { Vec::new() };
        let (gx, gy) = tile_grid(w, h);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        Ok(RenderTask {
            input,
            views: Vec::new(),
            vi: 0,
            done: Vec::new(),
            template,
            one_file: false,
            name: n.name.clone(),
            w,
            h,
            tiles,
            next: 0,
            band: 64,
            img: vec![0.0f32; w as usize * h as usize * 4],
            prepare_s: 0.0,
            eval_s: 0.0,
            readback_s: 0.0,
            path,
            format,
            display,
            view,
            out_space,
            frame,
            t_all,
            prepared: false,
            exr_compression,
            meta,
            gpu_mark: engine.gpu_mark(),
            node,
            keep,
            keep_bits,
        })
    }

    /// File written (tags resolved; the view being computed's, for a multi-view render).
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The view being computed (None: a scene without views).
    pub fn current_view(&self) -> Option<&str> {
        self.views.get(self.vi).map(String::as_str)
    }

    /// Tiles computed, out of the total (every view counted).
    pub fn progress(&self) -> (usize, usize) {
        let n = self.views.len().max(1);
        (self.vi.min(n - 1) * self.tiles.len() + self.next, n * self.tiles.len())
    }

    /// The view being computed is computed (only its file, or the next view, remains).
    fn view_done(&self) -> bool {
        self.prepared && self.next >= self.tiles.len()
    }

    /// Preparation done (Glow / veil at full resolution).
    pub fn prepared(&self) -> bool {
        self.prepared
    }

    /// All tiles computed (of every view): only the file write remains.
    pub fn eval_done(&self) -> bool {
        self.view_done() && self.vi + 1 >= self.views.len()
    }

    /// Advances the computation: the preparation, then bands of tiles up to `budget` (None: everything).
    /// Exact export only during the step (the engine goes back to normal mode in between). A
    /// multi-view render computes in the view of the moment, then goes on to the next view.
    pub fn step(&mut self, engine: &mut Engine, budget: Option<std::time::Duration>) -> Result<()> {
        let t_step = Instant::now();
        let view = self.views.get(self.vi).cloned();
        in_view(engine, view.as_deref(), |engine| {
            engine.exact = true;
            let r = self.step_inner(engine, budget, t_step);
            // a GPU error or a lost device: the tiles may be wrong or black, never written as a frame
            let r = match engine.gpu_failure_since(self.gpu_mark) {
                Some(f) => Err(anyhow!("{f}")),
                None => r,
            };
            engine.exact = false;
            // end (or failure) of the export: the prepared tiles become ordinary tiles again
            if r.is_err() || self.view_done() {
                engine.unpin_all();
            }
            r
        })?;
        // this view computed: its image kept, the next view's started
        if self.view_done() && self.vi + 1 < self.views.len() {
            let img = std::mem::take(&mut self.img);
            let keep = self.take_keep();
            self.done.push(ViewImage { view: self.views[self.vi].clone(), path: self.path.clone(), w: self.w, h: self.h, img, keep });
            self.vi += 1;
            let v = self.views[self.vi].clone();
            in_view(engine, Some(&v), |e| self.start_view(e, &v))?;
        }
        Ok(())
    }

    /// The computation of view `view` from its start (the engine showing it): its size, tiles, path.
    fn start_view(&mut self, engine: &mut Engine, view: &str) -> Result<()> {
        let (w, h) = engine.graph.size(self.input, &engine.sources);
        if adam_core::alloc_probe::fallible(|| Vec::<f32>::new().try_reserve_exact(w as usize * h as usize * 4).is_err()) {
            return Err(anyhow!("{}: an image of {w} x {h} pixels is more memory than there is", self.name));
        }
        if self.one_file && (w, h) != (self.w, self.h) {
            return Err(anyhow!("{}: view {view} is {w} x {h}, the others {} x {}: the views of one EXR file must have the same size (write a file per view with %V in the path)", self.name, self.w, self.h));
        }
        let (gx, gy) = tile_grid(w, h);
        self.tiles = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        (self.w, self.h) = (w, h);
        self.img = vec![0.0f32; w as usize * h as usize * 4];
        self.next = 0;
        self.band = 64;
        self.prepared = false;
        self.path = view_output_path(&self.template, view, &self.format, self.views.len());
        // this view's source file (a Read whose path names its view)
        if self.keep.is_some() {
            let out = resolve_path(&self.path, self.frame);
            let k = keep_source::plan(engine, self.node, &self.format, self.frame, w, h, &out)?;
            // nor a file the mask reads, in this view either
            for read in upstream_reads(engine, k.mask) {
                if adam_engine::paths::same(&out.to_string_lossy(), &resolve_path(&read, self.frame).to_string_lossy()) {
                    return Err(anyhow!("{}: {} is a file it reads: nothing written (give the Write another path)", self.name, out.display()));
                }
            }
            self.keep = Some(k);
            self.keep_bits = vec![false; w as usize * h as usize];
        }
        Ok(())
    }

    /// The source kept in the view just computed (its file and where), for its file's write.
    fn take_keep(&mut self) -> Option<keep_source::KeepSource> {
        let k = self.keep.as_ref()?;
        Some(keep_source::KeepSource { file: k.file.clone(), keep: std::mem::take(&mut self.keep_bits) })
    }

    fn step_inner(&mut self, engine: &mut Engine, budget: Option<std::time::Duration>, t_step: Instant) -> Result<()> {
        // --- exact export: Glow / veil at full resolution, prepared for the whole image in batches
        if !self.prepared {
            let start = Instant::now();
            // the image and the mask of "keep source" prepared together: preparing one after
            // the other dropped what the first had kept (a Digital Film's full input freed)
            match &self.keep {
                Some(k) => engine.prepare_exact_roots(&[self.input, k.mask])?,
                None => engine.prepare_exact(self.input)?,
            }
            // Accumulate all views. Exclude the time between calls to step.
            self.prepare_s += start.elapsed().as_secs_f64();
            self.prepared = true;
            if budget.is_some() {
                return Ok(());
            }
        }
        let t = TILE as usize;
        let w = self.w;
        let h = self.h;
        // adaptive bands: a band that does not fit in video memory is discarded (nothing wrong
        // stays in cache) and redone in two halves, down to one tile
        while self.next < self.tiles.len() {
            if budget.is_some_and(|b| t_step.elapsed() >= b) {
                return Ok(());
            }
            let band = &self.tiles[self.next..(self.next + self.band).min(self.tiles.len())];
            let t0 = Instant::now();
            engine.begin_frame();
            let refs = engine.eval(self.input, RGBA, 0, band);
            // the mask of "keep source", on the same tiles (its chosen channel, as any mask's)
            let mask_refs = match &self.keep {
                Some(k) => engine.eval_mask(&k.mask_ch, k.mask, 0, band),
                None => Vec::new(),
            };
            engine.end_frame();
            let missing = refs.iter().any(|r| r[0] == adam_engine::NONE);
            // (a tile outside the mask's own format is no tile, and 0 there, as any mask reads it)
            let mask_missing = match &self.keep {
                Some(k) => {
                    let (mw, mh) = engine.graph.size(k.mask, &engine.sources);
                    let (mx, my) = tile_grid(mw, mh);
                    band.iter().zip(&mask_refs).any(|(tc, r)| r[0] == adam_engine::NONE && tc.tx < mx && tc.ty < my)
                }
                None => false,
            };
            if mask_missing && !missing && engine.stats.out_of_memory == 0 {
                // a mask that gives no image is no mask: the source is never kept on a guess
                let cause = self.keep.as_ref().and_then(|k| engine.graph.empty_image_cause(k.mask, &engine.sources));
                engine.discard_frame();
                return Err(anyhow!("{}: the mask input gives no image{}", self.name, cause.map(|c| format!(" ({c})")).unwrap_or_default()));
            }
            let missing = missing || mask_missing;
            // no tile and no memory refused: no image upstream (a Shuffle to a layer that is not
            // there, a node with nothing connected), named
            if missing && engine.stats.out_of_memory == 0 {
                if let Some(why) = engine.graph.empty_image_cause(self.input, &engine.sources) {
                    engine.discard_frame();
                    return Err(anyhow!("{why}"));
                }
            }
            if missing || engine.stats.out_of_memory > 0 {
                engine.discard_frame();
                if self.band == 1 {
                    return Err(anyhow!("tile {:?}: not enough video memory even alone — export cancelled rather than a wrong image", band[0]));
                }
                self.band = (self.band / 2).max(1);
                continue;
            }
            let n_band = band.len();
            self.eval_s += t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            engine.visit_tiles_half(&refs, |i, words| unpack_half_tile(&mut self.img, w, h, band[i], words));
            if !mask_refs.is_empty() {
                engine.visit_tiles_half(&mask_refs, |i, words| {
                    let tc = band[i];
                    let x0 = tc.tx as usize * t;
                    let y0 = tc.ty as usize * t;
                    let cw = (w as usize - x0).min(t);
                    let ch = (h as usize - y0).min(t);
                    for py in 0..ch {
                        let row = &mut self.keep_bits[(y0 + py) * w as usize + x0..(y0 + py) * w as usize + x0 + cw];
                        for (px, k) in row.iter_mut().enumerate() {
                            // the mask's alpha (its chosen channel there) exactly 0, +0 or -0;
                            // outside the mask's format (no tile), 0
                            *k = words.get((py * t + px) * 2 + 1).is_none_or(|w| (w >> 16) & 0x7fff == 0);
                        }
                    }
                });
            }
            self.readback_s += t1.elapsed().as_secs_f64();
            self.next += n_band;
        }
        Ok(())
    }

    /// Is the output a video (frames appended to one clip by `finish_into`)?
    pub fn is_video(&self) -> bool {
        is_video_format(&self.format)
    }

    /// Writes the file (output colour, format). A video format makes a one-frame clip: to
    /// render a range into one clip, use `finish_into` with the same sink for every frame.
    pub fn finish(self, engine: &mut Engine, ocio_config: Option<&str>) -> Result<RenderStats> {
        let mut sink = OutputSink::new();
        let st = self.finish_into(engine, ocio_config, &mut sink)?;
        sink.finish()?;
        Ok(st)
    }

    /// Writes the frame (output colour, format): its own file for an image format, the next
    /// frame of the clip `sink` keeps open for a video one (opened at the first frame).
    pub fn finish_into(self, _engine: &mut Engine, ocio_config: Option<&str>, sink: &mut OutputSink) -> Result<RenderStats> {
        self.finish_output(ocio_config, sink)
    }

    // The completed task owns the readback and all settings needed to colour and write it.
    fn finish_output(mut self, ocio_config: Option<&str>, sink: &mut OutputSink) -> Result<RenderStats> {
        if !self.done.is_empty() {
            return self.finish_views(ocio_config, sink);
        }
        let keep = self.take_keep();
        // an output colour space replaces the display / view
        let t = Instant::now();
        let display = if self.out_space.is_empty() { self.display } else { apply_output_space(ocio_config, &self.out_space, &mut self.img).map(|_| String::new())? };
        let space_s = t.elapsed().as_secs_f64();
        let opts = WriteOptions { exr_compression: self.exr_compression, meta: self.meta, out_space: self.out_space, keep };
        let mut st = finish_write_to(sink, &self.path, &self.format, &display, &self.view, ocio_config, self.frame, self.w, self.h, self.img, self.eval_s, self.readback_s, self.t_all, &opts)?;
        st.ocio_s += space_s;
        Ok(st)
    }
}

impl RenderTask {
    /// Writes the views of a multi-view render: one stereo EXR (one image per view in it), or a
    /// file per view. The stats are the first file's, the others in `more`.
    fn finish_views(mut self, ocio_config: Option<&str>, sink: &mut OutputSink) -> Result<RenderStats> {
        let keep = self.take_keep();
        let last = ViewImage { view: self.views[self.vi].clone(), path: self.path.clone(), w: self.w, h: self.h, img: std::mem::take(&mut self.img), keep };
        let mut all = std::mem::take(&mut self.done);
        all.push(last);
        // an output colour space replaces the display / view
        let t = Instant::now();
        let display = if self.out_space.is_empty() {
            self.display.clone()
        } else {
            for v in all.iter_mut() {
                apply_output_space(ocio_config, &self.out_space, &mut v.img)?;
            }
            String::new()
        };
        let space_s = t.elapsed().as_secs_f64();
        let opts = WriteOptions { exr_compression: self.exr_compression.clone(), meta: self.meta.clone(), out_space: self.out_space.clone(), keep: None };
        if self.one_file {
            let t2 = Instant::now();
            for v in all.iter_mut() {
                display_transform(&display, &self.view, ocio_config, &mut v.img)?;
            }
            let ocio_s = space_s + t2.elapsed().as_secs_f64();
            let t3 = Instant::now();
            let out = resolve_path(&self.path, self.frame);
            if let Some(dir) = out.parent() {
                std::fs::create_dir_all(dir).ok();
            }
            let float = self.format == "exr32";
            write_atomic(&out, |tmp| write_exr_views(tmp, &all, float, &opts))?;
            let write_s = t3.elapsed().as_secs_f64();
            return Ok(RenderStats { path: out, more: Vec::new(), width: self.w, height: self.h, eval_s: self.eval_s, readback_s: self.readback_s, ocio_s, write_s, total_s: self.t_all.elapsed().as_secs_f64() });
        }
        let mut first: Option<RenderStats> = None;
        for mut v in all {
            // each view's file keeps its own source
            let opts = WriteOptions { keep: v.keep.take(), ..opts.clone() };
            let st = finish_write_to(sink, &v.path, &self.format, &display, &self.view, ocio_config, self.frame, v.w, v.h, v.img, self.eval_s, self.readback_s, self.t_all, &opts)?;
            match &mut first {
                None => first = Some(st),
                Some(f) => f.more.push(st.path),
            }
        }
        let mut st = first.unwrap_or_default();
        st.ocio_s += space_s;
        Ok(st)
    }
}

/// Unpack a tile straight into its part of the output image. Edge tiles still have full
/// source rows, including padding outside the picture.
fn unpack_half_tile(img: &mut [f32], w: u32, h: u32, tc: TileCoord, words: &[u32]) {
    let t = TILE as usize;
    let x = tc.tx as usize * t;
    let y = tc.ty as usize * t;
    let width = (w as usize - x).min(t);
    let height = (h as usize - y).min(t);
    for py in 0..height {
        let start = ((y + py) * w as usize + x) * 4;
        let row = &mut img[start..start + width * 4];
        let source = &words[py * t * 2..][..width * 2];
        // RG and BA are packed low half first. On little-endian hosts this is already
        // interleaved RGBA, so half can convert a row at a time using SIMD where available.
        #[cfg(target_endian = "little")]
        {
            use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
            let bits: &[u16] = bytemuck::cast_slice(source);
            bits.reinterpret_cast::<half::f16>().convert_to_f32_slice(row);
        }
        #[cfg(target_endian = "big")]
        for (pair, &word) in row.chunks_exact_mut(2).zip(source) {
            pair[0] = half::f16::from_bits(word as u16).to_f32();
            pair[1] = half::f16::from_bits((word >> 16) as u16).to_f32();
        }
    }
}

/// The display transform of a Write (in place, alpha untouched): a texture encoding's matrix and
/// curve (its ICC profile returned, to embed), or the OCIO display / view; nothing when `display`
/// is empty (linear).
fn display_transform(display: &str, view: &str, ocio_config: Option<&str>, img: &mut [f32]) -> Result<Option<Vec<u8>>> {
    if icc::is_texture_encoding(display) {
        // "texture" encoding (sRGB, Adobe RGB (1998)): matrix + curve, embedded ICC profile
        icc::apply(display, img);
        return Ok(Some(icc::profile(display)));
    }
    if !display.is_empty() {
        let cfg = adam_ocio::find_config(ocio_config).context("OCIO config not found")?;
        // The interleaved OCIO processor leaves alpha untouched.
        adam_ocio::apply_display_parallel(&cfg, display, view, img)?;
    }
    Ok(None)
}

/// Where the frames of one Write go during a render. Image formats write a file per frame and
/// keep nothing here; a video format opens its clip at the first frame, appends every frame in
/// order and closes it in `finish`. A sink dropped before `finish` (render cancelled or
/// failed) removes the unfinished clip: nothing is left under the final name or a temporary one.
#[derive(Default)]
pub struct OutputSink {
    video: Option<adam_video::VideoWriter>,
}

/// A video clip closed by `OutputSink::finish`.
#[derive(Clone, Debug)]
pub struct VideoDone {
    pub path: PathBuf,
    pub frames: i64,
    /// FFmpeg encoder used ("prores_ks", "dnxhd", "h264_nvenc"…).
    pub encoder: String,
}

impl OutputSink {
    pub fn new() -> OutputSink {
        OutputSink::default()
    }

    /// Is a clip open (a video render under way)?
    pub fn is_open(&self) -> bool {
        self.video.is_some()
    }

    /// FFmpeg encoder of the open clip.
    pub fn encoder(&self) -> Option<&str> {
        self.video.as_ref().map(|v| v.encoder_name())
    }

    /// Final path of the open clip.
    pub fn video_path(&self) -> Option<&Path> {
        self.video.as_ref().map(|v| v.path())
    }

    /// Appends a display-referred frame to the clip of `out`, opened at the first frame.
    #[allow(clippy::too_many_arguments)]
    fn push_video(&mut self, out: &Path, format: &str, display: &str, w: u32, h: u32, img: &[f32], opts: &WriteOptions) -> Result<()> {
        if let Some(v) = &self.video {
            if v.path() != out {
                return Err(anyhow!("the video output changed during the render ({} → {})", v.path().display(), out.display()));
            }
        } else {
            let preset = adam_video::preset(format).ok_or_else(|| anyhow!("unknown video format: {format}"))?;
            let m = &opts.meta;
            let fps = m.fps.filter(|f| f.0 > 0 && f.1 > 0).map(|(n, d)| (n, d as i32)).unwrap_or((24, 1));
            // start time code: the EXR read upstream's at the first frame, else from the frame number
            let timecode = match m.timecode {
                Some(t) => format!("{:02}:{:02}:{:02}{}{:02}", t.hours, t.minutes, t.seconds, if t.drop_frame { ';' } else { ':' }, t.frame),
                None => adam_video::timecode_from_frame(m.frame as i64, fps),
            };
            let version = env!("CARGO_PKG_VERSION");
            let mut metadata = vec![("comment".to_string(), format!("Gear Comp {version}, first frame {}", m.frame))];
            if !m.scene.is_empty() {
                metadata.push(("title".to_string(), Path::new(&m.scene).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()));
            }
            let settings = adam_video::WriterSettings {
                width: w,
                height: h,
                fps,
                timecode: Some(timecode),
                color: video_color_tags(display, &opts.out_space),
                metadata,
                encoder_tag: format!("Gear Comp {version}"),
            };
            self.video = Some(adam_video::VideoWriter::open(out, preset, &settings)?);
        }
        self.video.as_mut().map(|v| v.push_frame(img)).unwrap_or(Ok(()))
    }

    /// Closes the clip (None when the formats were images): it takes its final name.
    pub fn finish(&mut self) -> Result<Option<VideoDone>> {
        let Some(v) = self.video.take() else { return Ok(None) };
        let (frames, encoder) = (v.frames(), v.encoder_name().to_string());
        let path = v.finish()?;
        Ok(Some(VideoDone { path, frames, encoder }))
    }

    /// Gives up the clip being written (its temporary file is removed).
    pub fn abort(&mut self) {
        self.video = None;
    }
}

/// Colour tags of a video from what the Write puts in it: the display (or texture encoding)
/// for display-referred output, the output colour space when one is set; linear (raw ACEScg)
/// declares a linear transfer and no primaries (ACES AP1 has no code in video files).
pub fn video_color_tags(display: &str, out_space: &str) -> adam_video::ColorTags {
    use adam_video::{ColorTags, Matrix, Primaries, Transfer};
    let name = if out_space.is_empty() { display } else { out_space }.to_ascii_lowercase();
    if name.is_empty() {
        return ColorTags { primaries: Primaries::Unspecified, transfer: Transfer::Linear, matrix: Matrix::Bt709, full_range: false };
    }
    let primaries = if name.contains("2020") || name.contains("2100") {
        Primaries::Bt2020
    } else if name.contains("dci") {
        Primaries::P3Dci
    } else if name.contains("p3") {
        Primaries::P3D65
    } else if name.contains("709") || name.contains("srgb") || name.contains("1886") {
        Primaries::Bt709
    } else {
        // ACEScct, ACES2065-1, camera logs, Adobe RGB…: no code for them
        Primaries::Unspecified
    };
    let transfer = if name.contains("pq") || name.contains("2084") {
        Transfer::Pq
    } else if name.contains("hlg") {
        Transfer::Hlg
    } else if name.contains("linear") || name.starts_with("lin_") || name.contains("acescg") || name.contains("aces2065") {
        Transfer::Linear
    } else if name.contains("srgb") || name.contains("display p3") {
        Transfer::Srgb
    } else if name.contains("gamma 2.2") || name.contains("g22") || name.contains("adobe rgb") {
        Transfer::Gamma22
    } else if name.contains("1886") || name.contains("709") {
        Transfer::Bt709
    } else {
        Transfer::Unspecified
    };
    let matrix = if primaries == Primaries::Bt2020 { Matrix::Bt2020 } else { Matrix::Bt709 };
    ColorTags { primaries, transfer, matrix, full_range: false }
}

/// A Write's output colour space: the scene-linear image converted exactly (OCIO's CPU
/// processor, all cores) into `out_space`, colours unpremultiplied around the transform.
pub fn apply_output_space(ocio_config: Option<&str>, out_space: &str, img: &mut [f32]) -> Result<()> {
    let cfg = adam_ocio::find_config(ocio_config).context("OCIO config not found: output colour space unavailable")?;
    adam_ocio::ops::scene_to_space_premult(&cfg, out_space, img)
}

/// Settings of a Write beyond its format and colour.
#[derive(Clone, Debug, Default)]
pub struct WriteOptions {
    pub exr_compression: String,
    pub meta: OutputMeta,
    /// Output colour space the image was converted into (empty: the display / view); a
    /// video declares it in its colour tags.
    pub out_space: String,
    /// The source file's own samples written where its mask is 0 (the Write's "keep source";
    /// PNG 8 / 16 and TIFF 16 only).
    pub keep: Option<keep_source::KeepSource>,
}

/// Premultiplied rgba → straight colour where alpha is above 0 (in place).
pub fn unpremultiply(img: &mut [f32]) {
    use rayon::prelude::*;
    img.par_chunks_mut(4).for_each(|p| {
        if p[3] > 0.0 {
            let a = p[3];
            p[0] /= a;
            p[1] /= a;
            p[2] /= a;
        }
    });
}

/// Writes a rendered image (premultiplied linear ACEScg rgba, rows from the top) as the file
/// of `path` at `frame`: unpremultiplied for straight-alpha formats, display / ICC transform,
/// then the format's writer. A video format makes a one-frame clip (see `finish_write_to`).
#[allow(clippy::too_many_arguments)]
pub fn finish_write(
    path: &str,
    format: &str,
    display: &str,
    view: &str,
    ocio_config: Option<&str>,
    frame: i32,
    w: u32,
    h: u32,
    img: Vec<f32>,
    eval_s: f64,
    readback_s: f64,
    t_all: Instant,
    opts: &WriteOptions,
) -> Result<RenderStats> {
    let mut sink = OutputSink::new();
    let st = finish_write_to(&mut sink, path, format, display, view, ocio_config, frame, w, h, img, eval_s, readback_s, t_all, opts)?;
    sink.finish()?;
    Ok(st)
}

/// `finish_write` for one frame of a render: an image format writes its file, a video format
/// appends the frame to the clip `sink` keeps open (`sink.finish()` closes it after the last).
#[allow(clippy::too_many_arguments)]
pub fn finish_write_to(
    sink: &mut OutputSink,
    path: &str,
    format: &str,
    display: &str,
    view: &str,
    ocio_config: Option<&str>,
    frame: i32,
    w: u32,
    h: u32,
    mut img: Vec<f32>,
    eval_s: f64,
    readback_s: f64,
    t_all: Instant,
    opts: &WriteOptions,
) -> Result<RenderStats> {
    if !FORMATS.contains(&format) {
        return Err(anyhow!("unknown format: {format}"));
    }
    if opts.keep.is_some() && keep_source::keep_depth(format).is_none() {
        return Err(anyhow!("the source can only be kept in PNG 8 / 16-bit or TIFF 16-bit files, not {}", format_label(format)));
    }
    // --- straight alpha (PNG, TIFF, TGA): the display / ICC transform applies to the colour
    // itself, not to colour × alpha (EXR stays premultiplied; DPX RGB and JPEG keep the
    // image over black)
    if straight_alpha(format) {
        unpremultiply(&mut img);
    }
    // --- display transform
    let t2 = Instant::now();
    let icc = display_transform(display, view, ocio_config, &mut img)?;
    let ocio_s = t2.elapsed().as_secs_f64();

    // --- write
    let t3 = Instant::now();
    let out = resolve_path(path, frame);
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    if is_video_format(format) {
        sink.push_video(&out, format, display, w, h, &img, opts)?;
        let write_s = t3.elapsed().as_secs_f64();
        return Ok(RenderStats { path: out, more: Vec::new(), width: w, height: h, eval_s, readback_s, ocio_s, write_s, total_s: t_all.elapsed().as_secs_f64() });
    }
    let icc = icc.as_deref();
    let keep = opts.keep.as_ref();
    write_atomic(&out, |tmp| match format {
        "exr16" | "exr32" => write_exr(tmp, w, h, &img, format == "exr32", opts),
        "png16" | "png8" => {
            let info = png_tag::header(w, h, icc, display, view, ocio_config, opts);
            if format == "png16" {
                write_png16(tmp, info, &img, keep)
            } else {
                write_png8(tmp, info, &img, keep)
            }
        }
        "tiff16" => write_tiff16(tmp, w, h, &img, icc, keep),
        "dpx10" => write_dpx10(tmp, w, h, &img, display, view, opts, &out),
        "tga8" | "tga8rle" => write_tga8(tmp, w, h, &img, format == "tga8rle"),
        "jpeg8" => write_jpeg8(tmp, w, h, &img, icc),
        f => Err(anyhow!("unknown format: {f}")),
    })?;
    let write_s = t3.elapsed().as_secs_f64();
    Ok(RenderStats { path: out, more: Vec::new(), width: w, height: h, eval_s, readback_s, ocio_s, write_s, total_s: t_all.elapsed().as_secs_f64() })
}

/// Temporary name a frame is written under before it takes its final name: same folder,
/// `<name>.tmp-<machine>-<process id>`: two machines writing into one share can have the same
/// process number.
pub fn temp_path(out: &Path) -> PathBuf {
    let host: String = adam_core::platform::host_name().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    let mut name = out.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(format!(".tmp-{host}-{}", std::process::id()));
    out.with_file_name(name)
}

/// Writes `out` through a temporary file in the same folder, renamed over the final name once
/// complete: a render killed or failing midway never leaves a truncated file under the final
/// name (the temporary file is removed on error).
pub fn write_atomic(out: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let tmp = temp_path(out);
    let r = write(&tmp).and_then(|_| adam_core::platform::rename_replacing(&tmp, out).with_context(|| format!("renaming {} to {}", tmp.display(), out.display())));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

/// Buffered file, flushed explicitly by `finish_file` (a write error is then not lost when the buffer is dropped).
fn create_file(path: &Path) -> Result<std::io::BufWriter<std::fs::File>> {
    let file = std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    Ok(std::io::BufWriter::with_capacity(1 << 22, file))
}

fn finish_file(mut f: std::io::BufWriter<std::fs::File>, path: &Path) -> Result<()> {
    use std::io::Write;
    f.flush().with_context(|| format!("writing {}", path.display()))
}

/// Text of an EXR attribute from a Rust string (UTF-8 bytes, as OpenEXR stores them).
fn exr_text(s: &str) -> exr::meta::attribute::Text {
    exr::meta::attribute::Text::from_slice_unchecked(s.as_bytes())
}

fn write_exr(path: &Path, w: u32, h: u32, img: &[f32], float: bool, opts: &WriteOptions) -> Result<()> {
    use exr::meta::attribute::AttributeValue;
    use exr::prelude::*;
    let enc = Encoding { compression: exr_compression(&opts.exr_compression), blocks: Blocks::ScanLines, line_order: LineOrder::Increasing };
    let ww = w as usize;
    let m = &opts.meta;
    let mut layer_attrs = LayerAttributes::default();
    layer_attrs.frames_per_second = m.fps;
    // metadata: what the EXR upstream carries, then Gear Comp's own
    let attributes = |image_attrs: &mut ImageAttributes| {
        // (one the EXR packing refuses, a frame past 29 or hours past 23 read from another file,
        // failed the frame's write: left out, DPX and clips keep it)
        image_attrs.time_code = m.timecode.filter(|t| t.validate(true).is_ok());
        for (k, v) in &m.attributes {
            image_attrs.other.insert(exr_text(k), AttributeValue::Text(Text::from_slice_unchecked(v)));
        }
        image_attrs.other.insert(exr_text("gear-comp/scene"), AttributeValue::Text(exr_text(&m.scene)));
        image_attrs.other.insert(exr_text("gear-comp/version"), AttributeValue::Text(exr_text(env!("CARGO_PKG_VERSION"))));
        image_attrs.other.insert(exr_text("gear-comp/frame"), AttributeValue::Text(exr_text(&m.frame.to_string())));
    };
    let res = if float {
        let ch = SpecificChannels::rgba(|Vec2(x, y): Vec2<usize>| {
            let i = (y * ww + x) * 4;
            (img[i], img[i + 1], img[i + 2], img[i + 3])
        });
        let mut image = Image::from_layer(Layer::new((w as usize, h as usize), layer_attrs, enc, ch));
        attributes(&mut image.attributes);
        image.write().to_file(path)
    } else {
        let ch = SpecificChannels::rgba(|Vec2(x, y): Vec2<usize>| {
            let i = (y * ww + x) * 4;
            (f16::from_f32(img[i]), f16::from_f32(img[i + 1]), f16::from_f32(img[i + 2]), f16::from_f32(img[i + 3]))
        });
        let mut image = Image::from_layer(Layer::new((w as usize, h as usize), layer_attrs, enc, ch));
        attributes(&mut image.attributes);
        image.write().to_file(path)
    };
    res.map_err(|e| anyhow!("writing EXR {}: {e}", path.display()))
}

/// A stereo (multi-view) EXR: one part holding every view, the first view's channels named
/// R, G, B, A, the others' prefixed by their view (`right.R`…), and the views listed in its
/// `multiView` attribute, first the default one, as stereo EXR files are written. Every view must
/// have the same size.
fn write_exr_views(path: &Path, views: &[ViewImage], float: bool, opts: &WriteOptions) -> Result<()> {
    use exr::meta::attribute::AttributeValue;
    use exr::prelude::*;
    let Some(first) = views.first() else { return Err(anyhow!("no view to write")) };
    let (w, h) = (first.w as usize, first.h as usize);
    if let Some(v) = views.iter().find(|v| (v.w as usize, v.h as usize) != (w, h)) {
        return Err(anyhow!("view {} is {} x {}, view {} {w} x {h}: the views of one EXR must have the same size", v.view, v.w, v.h, first.view));
    }
    let enc = Encoding { compression: exr_compression(&opts.exr_compression), blocks: Blocks::ScanLines, line_order: LineOrder::Increasing };
    let mut list = SmallVec::<[AnyChannel<FlatSamples>; 4]>::new();
    for (k, v) in views.iter().enumerate() {
        let prefix = if k == 0 { String::new() } else { format!("{}.", v.view) };
        for (c, name) in ["R", "G", "B", "A"].iter().enumerate() {
            let plane: Vec<f32> = v.img.chunks_exact(4).map(|p| p[c]).collect();
            let samples = if float { FlatSamples::F32(plane) } else { FlatSamples::F16(plane.into_iter().map(f16::from_f32).collect()) };
            list.push(AnyChannel::new(format!("{prefix}{name}").as_str(), samples));
        }
    }
    let mut layer_attrs = LayerAttributes::default();
    layer_attrs.frames_per_second = opts.meta.fps;
    layer_attrs.multi_view_names = Some(views.iter().map(|v| exr_text(&v.view)).collect());
    let mut image = Image::from_layer(Layer::new((w, h), layer_attrs, enc, AnyChannels::sort(list)));
    let m = &opts.meta;
    image.attributes.time_code = m.timecode.filter(|t| t.validate(true).is_ok());
    for (k, v) in &m.attributes {
        image.attributes.other.insert(exr_text(k), AttributeValue::Text(Text::from_slice_unchecked(v)));
    }
    image.attributes.other.insert(exr_text("gear-comp/scene"), AttributeValue::Text(exr_text(&m.scene)));
    image.attributes.other.insert(exr_text("gear-comp/version"), AttributeValue::Text(exr_text(env!("CARGO_PKG_VERSION"))));
    image.attributes.other.insert(exr_text("gear-comp/frame"), AttributeValue::Text(exr_text(&m.frame.to_string())));
    image.write().to_file(path).map_err(|e| anyhow!("writing EXR {}: {e}", path.display()))
}

fn to_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// The image's samples at `depth` bits (16 or 8), the source's own put back where `keep` says
/// (its mask 0).
fn kept_samples(img: &[f32], w: u32, h: u32, depth: u8, keep: &keep_source::KeepSource) -> Result<Vec<u16>> {
    use rayon::prelude::*;
    let mut s: Vec<u16> = if depth == 16 { img.par_iter().map(|v| to_u16(*v)).collect() } else { img.par_iter().map(|v| to_u8(*v) as u16).collect() };
    keep_source::apply(keep, &mut s, w, h, depth)?;
    Ok(s)
}

fn write_png16(path: &Path, mut info: png::Info<'_>, img: &[f32], keep: Option<&keep_source::KeepSource>) -> Result<()> {
    use rayon::prelude::*;
    let kept = keep.map(|k| kept_samples(img, info.width, info.height, 16, k)).transpose()?;
    let mut file = create_file(path)?;
    info.bit_depth = png::BitDepth::Sixteen;
    let mut enc = png::Encoder::with_info(&mut file, info)?;
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header()?;
    let mut bytes = vec![0u8; img.len() * 2];
    match &kept {
        Some(s) => bytes.par_chunks_mut(2).zip(s.par_iter()).for_each(|(b, v)| b.copy_from_slice(&v.to_be_bytes())),
        None => bytes.par_chunks_mut(2).zip(img.par_iter()).for_each(|(b, v)| b.copy_from_slice(&to_u16(*v).to_be_bytes())),
    }
    writer.write_image_data(&bytes)?;
    writer.finish()?;
    finish_file(file, path)
}

fn write_png8(path: &Path, mut info: png::Info<'_>, img: &[f32], keep: Option<&keep_source::KeepSource>) -> Result<()> {
    use rayon::prelude::*;
    let kept = keep.map(|k| kept_samples(img, info.width, info.height, 8, k)).transpose()?;
    let mut file = create_file(path)?;
    info.bit_depth = png::BitDepth::Eight;
    let mut enc = png::Encoder::with_info(&mut file, info)?;
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header()?;
    let bytes: Vec<u8> = match kept {
        Some(s) => s.into_iter().map(|v| v as u8).collect(),
        None => img.par_iter().map(|v| to_u8(*v)).collect(),
    };
    writer.write_image_data(&bytes)?;
    writer.finish()?;
    finish_file(file, path)
}

fn write_tiff16(path: &Path, w: u32, h: u32, img: &[f32], icc: Option<&[u8]>, keep: Option<&keep_source::KeepSource>) -> Result<()> {
    use rayon::prelude::*;
    let data: Vec<u16> = match keep {
        Some(k) => kept_samples(img, w, h, 16, k)?,
        None => img.par_iter().map(|v| to_u16(*v)).collect(),
    };
    let mut file = create_file(path)?;
    {
        let mut enc = tiff::encoder::TiffEncoder::new(&mut file)?;
        // RGB and a fourth sample said to be straight alpha (ExtraSamples 2), which it is: without
        // the tag the fourth sample is not said to be alpha at all, and libtiff's RGBA reading
        // takes it for premultiplied alpha (half-transparent edges then come out too bright)
        let mut image = enc.new_image::<tiff::encoder::colortype::RGB16>(w, h)?;
        image.extra_samples(&[tiff::tags::ExtraSamples::UnassociatedAlpha])?;
        if let Some(b) = icc {
            image.encoder().write_tag(tiff::tags::Tag::IccProfile, b)?;
        }
        image.write_data(&data)?;
    }
    finish_file(file, path)
}

/// DPX transfer characteristic and colorimetry of what a Write puts in the file: linear
/// (raw ACEScg) → linear / user-defined; a Rec.709 or Rec.1886 display → Rec.709; anything
/// else (sRGB, P3, texture encodings) → user-defined, the encoding named in the description.
pub fn dpx_transfer(display: &str, view: &str) -> (u8, u8) {
    use adam_engine::dpx::{TRANSFER_LINEAR, TRANSFER_REC709, TRANSFER_USER};
    let s = format!("{display} {view}").to_ascii_lowercase();
    if display.is_empty() {
        (TRANSFER_LINEAR, TRANSFER_USER)
    } else if s.contains("1886") || (s.contains("709") && !s.contains("srgb")) {
        (TRANSFER_REC709, TRANSFER_REC709)
    } else {
        (TRANSFER_USER, TRANSFER_USER)
    }
}

/// The DPX transfer and colorimetry, and the description, of what a Write puts in the file: an
/// output colour space set (the display is then empty) is read from its name, as a video's tags
/// are (it was written as "ACEScg (linear)" whatever the space).
pub fn dpx_encoding(display: &str, view: &str, out_space: &str) -> (u8, u8, String) {
    use adam_engine::dpx::{TRANSFER_LINEAR, TRANSFER_REC709, TRANSFER_USER};
    if out_space.is_empty() {
        let (t, c) = dpx_transfer(display, view);
        return (t, c, if display.is_empty() { "ACEScg (linear)".to_string() } else { display.to_string() });
    }
    let tags = video_color_tags(display, out_space);
    let (t, c) = match tags.transfer {
        // linear Rec.709 primaries: Rec.709 colorimetry, read back as Linear Rec.709 (else ACEScg)
        adam_video::Transfer::Linear if tags.primaries == adam_video::Primaries::Bt709 => (TRANSFER_LINEAR, TRANSFER_REC709),
        adam_video::Transfer::Linear => (TRANSFER_LINEAR, TRANSFER_USER),
        adam_video::Transfer::Bt709 => (TRANSFER_REC709, TRANSFER_REC709),
        _ => (TRANSFER_USER, TRANSFER_USER),
    };
    (t, c, out_space.to_string())
}

#[allow(clippy::too_many_arguments)]
fn write_dpx10(path: &Path, w: u32, h: u32, img: &[f32], display: &str, view: &str, opts: &WriteOptions, out: &Path) -> Result<()> {
    use adam_engine::dpx;
    let (transfer, colorimetric, description) = dpx_encoding(display, view, &opts.out_space);
    let m = &opts.meta;
    let timecode = m.timecode.map(|t| dpx::bcd_timecode(t.hours, t.minutes, t.seconds, t.frame));
    let info = dpx::WriteInfo {
        transfer,
        colorimetric,
        description,
        timecode,
        fps: m.fps.filter(|f| f.1 > 0).map(|(n, d)| n as f32 / d as f32),
        frame: (m.frame >= 0).then_some(m.frame as u32),
        file_name: out.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
        creator: format!("Gear Comp {}", env!("CARGO_PKG_VERSION")),
        project: Path::new(&m.scene).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
    };
    let bytes = dpx::encode_rgb10(w, h, img, &info)?;
    std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))
}

/// 8-bit TGA, BGRA with straight alpha, top-left origin; `rle`: run-length packets (never
/// across a line, as TGA 2.0 asks).
pub fn encode_tga8(w: u32, h: u32, img: &[f32], rle: bool) -> Result<Vec<u8>> {
    if w > 65535 || h > 65535 {
        return Err(anyhow!("TGA: {w}x{h} is larger than 65535 pixels"));
    }
    let mut out = vec![0u8, 0, if rle { 10 } else { 2 }, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    out.extend_from_slice(&(w as u16).to_le_bytes());
    out.extend_from_slice(&(h as u16).to_le_bytes());
    out.push(32);
    out.push(0x20 | 8); // top-left origin, 8 alpha bits
    let px: Vec<[u8; 4]> = img.chunks_exact(4).map(|p| [to_u8(p[2]), to_u8(p[1]), to_u8(p[0]), to_u8(p[3])]).collect();
    if !rle {
        out.extend(px.iter().flatten());
    } else {
        for line in px.chunks(w.max(1) as usize) {
            let mut i = 0;
            while i < line.len() {
                // run of identical pixels
                let mut run = 1;
                while i + run < line.len() && run < 128 && line[i + run] == line[i] {
                    run += 1;
                }
                if run > 1 {
                    out.push(0x80 | (run as u8 - 1));
                    out.extend_from_slice(&line[i]);
                    i += run;
                    continue;
                }
                // raw packet up to the next run of two
                let mut n = 1;
                while i + n < line.len() && n < 128 && !(i + n + 1 < line.len() && line[i + n] == line[i + n + 1]) {
                    n += 1;
                }
                out.push(n as u8 - 1);
                out.extend(line[i..i + n].iter().flatten());
                i += n;
            }
        }
    }
    // TGA 2.0 footer (no extension area)
    out.extend_from_slice(&[0u8; 8]);
    out.extend_from_slice(b"TRUEVISION-XFILE.\0");
    Ok(out)
}

fn write_tga8(path: &Path, w: u32, h: u32, img: &[f32], rle: bool) -> Result<()> {
    std::fs::write(path, encode_tga8(w, h, img, rle)?).with_context(|| format!("writing {}", path.display()))
}

fn write_jpeg8(path: &Path, w: u32, h: u32, img: &[f32], icc: Option<&[u8]>) -> Result<()> {
    use image::ImageEncoder;
    use rayon::prelude::*;
    if w > 65535 || h > 65535 {
        return Err(anyhow!("JPEG: {w}x{h} is larger than 65535 pixels"));
    }
    let rgb: Vec<u8> = img.par_chunks_exact(4).flat_map_iter(|p| [to_u8(p[0]), to_u8(p[1]), to_u8(p[2])]).collect();
    let mut file = create_file(path)?;
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, 95);
    if let Some(b) = icc {
        enc.set_icc_profile(b.to_vec()).map_err(|e| anyhow!("JPEG ICC profile: {e}"))?;
    }
    enc.write_image(&rgb, w, h, image::ExtendedColorType::Rgb8).map_err(|e| anyhow!("writing JPEG {}: {e}", path.display()))?;
    finish_file(file, path)
}

/// Indices of the graph's Write nodes, in order.
pub fn write_nodes(engine: &Engine) -> Vec<usize> {
    graph_writes(&engine.graph)
}

fn graph_writes(graph: &adam_engine::Graph) -> Vec<usize> {
    graph.ids().filter(|&i| matches!(graph.get(i).map(|n| &n.kind), Some(NodeKind::Write { .. }))).collect()
}

/// A scene opened as the interface does: its files read, then the graph in place, the scene
/// name set (the Writes' {vers}). Returns the files that could not be opened.
pub fn load_scene(e: &mut Engine, scene: &Path) -> Result<Vec<String>> {
    let g = adam_engine::Graph::load(scene)?;
    name_scene(e, scene);
    e.new_scene_session();
    Ok(open_graph(e, g))
}

/// The engine's scene is the file `scene` (opened, or about to be written).
pub(crate) fn name_scene(e: &mut Engine, scene: &Path) {
    // relative paths of the scene are read from its folder
    e.scene_name = std::path::absolute(scene).unwrap_or_else(|_| scene.to_path_buf()).to_string_lossy().to_string();
    // the scene's own machine is trusted for its files (plates, LUTs, kernels), as in the
    // interface, where the recent scenes do it: the farm and --agent have no recent list
    adam_engine::paths::set_scene_files(&[e.scene_name.as_str()]);
}

/// Puts `g` in the engine as a scene is opened (`scene_name` already set): the Reads' files
/// opened, the graph at its frame and hashed. Returns the Reads not found.
pub fn open_graph(e: &mut Engine, g: adam_engine::Graph) -> Vec<String> {
    for id in g.ids().collect::<Vec<_>>() {
        if let Some(NodeKind::Read { path, .. }) = g.get(id).map(|n| &n.kind) {
            if !path.is_empty() && !adam_engine::is_timeline_read(path) {
                let _ = e.source_for_path(Path::new(path));
            }
        }
    }
    let frame = g.frame;
    e.graph = g;
    let errors = e.resolve_reads();
    e.set_frame(frame);
    e.graph.rehash(&e.sources);
    errors
}

// ------------------------------------------------------------ headless --

pub fn block_on<F: std::future::Future>(mut fut: F) -> F::Output {
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
    fn noop(_: *const ()) {}
    fn clone(p: *const ()) -> RawWaker {
        RawWaker::new(p, &VT)
    }
    static VT: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VT)) };
    let mut cx = Context::from_waker(&waker);
    let mut fut = unsafe { std::pin::Pin::new_unchecked(&mut fut) };
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// Default tile pool of a render, in MB (a quarter of the memory at most on the processor).
pub const DEFAULT_POOL_MB: u64 = 8000;

/// Windowless engine (command-line render, farm, tests) on the default graphics card: the
/// fastest one; on a machine without a card, the processor (`adam_engine::soft_gpu`).
pub fn headless_engine(pool_mb: u64) -> Result<(Engine, wgpu::Device, String)> {
    headless_engine_on(Some(pool_mb), None)
}

fn instance(backends: wgpu::Backends) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    wgpu::Instance::new(desc)
}

// With HighPerformance and no surface, wgpu-core 30 enumerates Vulkan
// before DX12 and stably ranks discrete cards first. Opening DX12 as well
// cannot improve a discrete Vulkan result, but can stall every batch.
fn auto_adapter<T, E>(
    windows: bool,
    configured: Option<wgpu::Backends>,
    mut request: impl FnMut(wgpu::Backends) -> Result<T, E>,
    discrete: impl Fn(&T) -> bool,
) -> Result<T, E> {
    use wgpu::Backends as B;
    if let Some(backends) = configured {
        return request(backends);
    }
    if windows {
        if let Some(adapter) = request(B::VULKAN).ok().filter(discrete) {
            return Ok(adapter);
        }
    }
    request(B::VULKAN | B::METAL | B::DX12)
}

#[cfg(test)]
mod auto_adapter_tests {
    use super::auto_adapter;
    use wgpu::{Backends as B, DeviceType as Kind};

    const ALL: B = B::VULKAN.union(B::METAL).union(B::DX12);

    fn run(windows: bool, configured: Option<B>, first: Result<Kind, ()>) -> (Vec<B>, Result<Kind, ()>) {
        let mut calls = Vec::new();
        let result = auto_adapter(
            windows,
            configured,
            |mask| {
                calls.push(mask);
                if calls.len() == 1 { first } else { Ok(Kind::DiscreteGpu) }
            },
            |kind| *kind == Kind::DiscreteGpu,
        );
        (calls, result)
    }

    #[test]
    fn only_a_discrete_card_finishes_the_windows_search_early() {
        let best = Ok(Kind::DiscreteGpu);
        assert_eq!(run(true, None, best), (vec![B::VULKAN], best));
        for other in [Err(()), Ok(Kind::IntegratedGpu), Ok(Kind::VirtualGpu), Ok(Kind::Cpu), Ok(Kind::Other)] {
            assert_eq!(run(true, None, other), (vec![B::VULKAN, ALL], best));
        }
    }

    #[test]
    fn keep_requested_backends_and_non_windows_selection() {
        for mask in [B::VULKAN, B::DX12, B::empty(), ALL] {
            assert_eq!(run(true, Some(mask), Err(())), (vec![mask], Err(())));
        }
        let integrated = Ok(Kind::IntegratedGpu);
        assert_eq!(run(false, None, integrated), (vec![ALL], integrated));
    }
}

/// "name (backend)", and "on the processor" for a device that computes on the CPU.
fn adapter_label(i: &wgpu::AdapterInfo) -> String {
    let cpu = if soft_gpu::is_cpu(i) { ", on the processor" } else { "" };
    format!("{} ({:?}{cpu})", i.name, i.backend)
}

/// Graphics adapters this machine offers (`WGPU_BACKEND` limits the backends): "name (backend)".
/// The numbers `--gpu` takes are their positions here.
pub fn list_gpus() -> Vec<String> {
    gpu_adapters().iter().map(|a| adapter_label(&a.get_info())).collect()
}

/// The processor device `--gpu cpu` renders with, when this machine has one (the shipped
/// lavapipe is made visible for it).
pub fn cpu_gpu() -> Option<String> {
    soft_gpu::register();
    let adapters = gpu_adapters();
    let infos: Vec<wgpu::AdapterInfo> = adapters.iter().map(|a| a.get_info()).collect();
    soft_gpu::pick(&infos).map(|i| adapter_label(&infos[i]))
}

fn gpu_adapters() -> Vec<wgpu::Adapter> {
    let backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
    block_on(instance(backends).enumerate_adapters(backends))
}

/// The processor device among the adapters, the shipped lavapipe made visible first.
fn cpu_adapter() -> Result<wgpu::Adapter> {
    soft_gpu::register();
    let mut backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::VULKAN);
    backends |= wgpu::Backends::VULKAN;
    let adapters = block_on(instance(backends).enumerate_adapters(backends));
    let infos: Vec<wgpu::AdapterInfo> = adapters.iter().map(|a| a.get_info()).collect();
    match soft_gpu::pick(&infos) {
        Some(i) => Ok(adapters.into_iter().nth(i).expect("index of an adapter")),
        None => Err(anyhow!("no processor renderer: {}", soft_gpu::missing_text())),
    }
}

/// Windowless engine on a chosen graphics card: `gpu` is "cpu" (the processor, also
/// `GEAR_COMP_GPU=cpu`), an index in `list_gpus` or a part of the adapter's name (case ignored,
/// "rtx 6000"); None: the default card. `pool_mb` None: `DEFAULT_POOL_MB`, limited on the
/// processor and on a Windows graphics card with little allocation headroom.
pub fn headless_engine_on(pool_mb: Option<u64>, gpu: Option<&str>) -> Result<(Engine, wgpu::Device, String)> {
    if soft_gpu::asked(gpu) {
        return open_engine(&cpu_adapter()?, pool_mb);
    }
    if let Some(want) = gpu.map(str::trim).filter(|g| !g.is_empty()) {
        let adapters = gpu_adapters();
        let names: Vec<String> = adapters.iter().map(|a| adapter_label(&a.get_info())).collect();
        let pick = match want.parse::<usize>() {
            Ok(i) => (i < adapters.len()).then_some(i),
            Err(_) => names.iter().position(|n| n.to_lowercase().contains(&want.to_lowercase())),
        };
        let Some(i) = pick else {
            let list: Vec<String> = names.iter().enumerate().map(|(i, n)| format!("{i}: {n}")).collect();
            return Err(anyhow!("no graphics card matches \"{want}\"; available: {} (or cpu: the processor)", if list.is_empty() { "none".into() } else { list.join(", ") }));
        };
        return open_engine(&adapters[i], pool_mb);
    }
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    };
    let found = auto_adapter(
        cfg!(windows),
        wgpu::Backends::from_env(),
        |backends| block_on(instance(backends).request_adapter(&options)),
        |a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu,
    );
    match found {
        // Microsoft's software device is all there is: the processor through lavapipe instead, WARP
        // itself only without it (small test images get through, a 1080p comp does not)
        Ok(a) if soft_gpu::is_warp(&a.get_info()) => match cpu_adapter() {
            Ok(cpu) => open_engine(&cpu, pool_mb),
            Err(e) => {
                eprintln!("warning: no graphics card, only Microsoft's software renderer (WARP), far too slow for real images; {e}");
                open_engine(&a, pool_mb)
            }
        },
        Ok(a) => open_engine(&a, pool_mb),
        Err(e) => cpu_adapter().and_then(|cpu| open_engine(&cpu, pool_mb)).map_err(|cpu_err| anyhow!("no graphics card ({e}); {cpu_err}")),
    }
}

// On Windows a graphics allocation can also use system commit. A successful
// allocation can leave too little for the graph, readback and output, before
// any of the device's allocation retries would help. Share the remaining
// headroom with those jobs. Keep the same minimum as the processor default.
fn default_card_pool_mb(headroom: Option<u64>) -> u64 {
    match headroom {
        Some(bytes) => DEFAULT_POOL_MB.min((bytes / 2 / (1024 * 1024)).max(512)),
        None => DEFAULT_POOL_MB,
    }
}

#[test]
fn the_default_card_pool_leaves_room_for_the_render() {
    let mib = 1024 * 1024;
    assert_eq!(default_card_pool_mb(None), DEFAULT_POOL_MB);
    assert_eq!(default_card_pool_mb(Some(u64::MAX)), DEFAULT_POOL_MB);
    assert_eq!(default_card_pool_mb(Some(9217 * mib)), 4608);
    assert_eq!(default_card_pool_mb(Some(800 * mib)), 512);
    assert_eq!(default_card_pool_mb(Some(0)), 512);
}

fn open_engine(adapter: &wgpu::Adapter, pool_mb: Option<u64>) -> Result<(Engine, wgpu::Device, String)> {
    let info = adapter.get_info();
    let pool_mb = match pool_mb {
        Some(p) => p,
        None if soft_gpu::is_cpu(&info) => soft_gpu::default_pool_mb(DEFAULT_POOL_MB),
        None if cfg!(windows) => default_card_pool_mb(adam_core::platform::allocation_headroom()),
        None => DEFAULT_POOL_MB,
    };
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("adam headless"),
        required_features: soft_gpu::device_features(adapter),
        required_limits: adapter.limits(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))?;
    let engine = Engine::new(device.clone(), queue, pool_mb * 1024 * 1024);
    Ok((engine, device, adapter_label(&info)))
}

#[cfg(test)]
mod output_space_tests {
    /// Write output colour space: ACEScg → ACEScct exactly (OCIO), alpha kept, colours
    /// unpremultiplied around the transform. Needs the ACES config next to the build (skipped
    /// without it).
    #[test]
    fn acescg_to_acescct() {
        let exe = std::env::current_exe().unwrap();
        let Some(cfg) = exe.ancestors().map(|a| a.join("data/ocio/config.ocio")).find(|p| p.is_file()) else {
            eprintln!("no OCIO config beside the build: skipped");
            return;
        };
        let cfg = cfg.to_string_lossy().to_string();
        let mut img = vec![0.18, 0.18, 0.18, 1.0, 0.09, 0.09, 0.09, 0.5];
        super::apply_output_space(Some(&cfg), "ACEScct", &mut img).unwrap();
        // ACEScct of 0.18: (log2(0.18) + 9.72) / 17.52
        let cct = ((0.18f32).log2() + 9.72) / 17.52;
        assert!((img[0] - cct).abs() < 1e-4, "{img:?}");
        assert!((img[4] - cct * 0.5).abs() < 1e-4 && img[7] == 0.5, "{img:?}");
        assert!(super::apply_output_space(Some(&cfg), "Not A Space", &mut img).is_err());
    }
}

#[cfg(test)]
mod studio_tests {
    use super::*;

    /// A full tile covers every half bit pattern, including signed zeros and subnormals.
    /// The bottom-right tile has odd-width rows and padding on both edges.
    #[test]
    fn unpack_half_rows_matches_individual_samples() {
        let (w, h) = (TILE + 3, TILE + 5);
        let words: Vec<u32> = (0..TILE * TILE * 2).map(|i| i.wrapping_mul(0x9e37_79b1)).collect();
        let untouched = 123456.0f32;
        let mut img = vec![untouched; (w * h * 4) as usize];
        for tc in [TileCoord { tx: 0, ty: 0 }, TileCoord { tx: 1, ty: 1 }] {
            unpack_half_tile(&mut img, w, h, tc, &words);
        }
        for (i, &got) in img.iter().enumerate() {
            let (x, y, c) = (i as u32 / 4 % w, i as u32 / 4 / w, i as u32 % 4);
            let want = if x / TILE == y / TILE {
                let word = words[(((y % TILE) * TILE + x % TILE) * 2 + c / 2) as usize];
                half::f16::from_bits((word >> (16 * (c % 2))) as u16).to_f32()
            } else {
                untouched
            };
            assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()), "({x},{y}) channel {c}: {got} vs {want}");
        }
    }

    #[test]
    fn sequence_sans_numero() {
        assert_eq!(seq_path("X:/a.b/cam.png", true), "X:/a.b/cam.####.png");
        assert_eq!(seq_path("X:/a/cam.####.tiff", true), "X:/a/cam.####.tiff");
        assert_eq!(seq_path("X:/a/cam.png", false), "X:/a/cam.png");
        assert_eq!(seq_path("X:/a.b/cam", true), "X:/a.b/cam.####");
        // a # in a folder's name is not the frame number: frame 12 goes to v#2/comp.0012.png
        assert_eq!(seq_path("X:/out/v#2/comp.png", true), "X:/out/v#2/comp.####.png");
        assert_eq!(resolve_path(&seq_path("X:/out/v#2/comp.png", true), 12), PathBuf::from("X:/out/v#2/comp.0012.png"));
    }

    // the studio presets under a root given here (the tests do not depend on the machine's
    // GEAR_COMP_STUDIO_ROOT)
    const COMPO: &str = "X:/SHOWS/{proj}/03_OUTPUT/{cam}/COMPO/{vers}{extra}/{cam}";
    const EXCHANGE: &str = "X:/SHOWS/{proj}/03_OUTPUT/{cam}/EXCHANGE/{vers}{extra}/{cam}_id1_{vers}.####";

    #[test]
    fn write_du_studio() {
        assert_eq!(scene_version("X:/SHOWS/DEMO/02_SCENE/seq_SHB/seq_SHB_v22.scn"), "v22");
        assert_eq!(scene_version("X:/SHOWS/DEMO/02_SCENE/seq_SHB/seq_SHB_v03.adam.ron"), "v03");
        let read = "X:/SHOWS/DEMO/04_RENDER/cam_SHB01h/v12/masterLayer.0001.exr";
        let exp = |t: &str, extra: &str| expand_tokens_under("X:/SHOWS", t, Some(read), "seq_SHB_v22.adam", extra, 0, 2);
        assert_eq!(exp(COMPO, ""), "X:/SHOWS/DEMO/03_OUTPUT/cam_SHB01h/COMPO/v22/cam_SHB01h");
        assert_eq!(exp(EXCHANGE, "retake"), "X:/SHOWS/DEMO/03_OUTPUT/cam_SHB01h/EXCHANGE/v22/retake/cam_SHB01h_id1_v22.####");
        let p = seq_path(&with_format_ext(&exp(EXCHANGE, ""), "tiff16"), true);
        assert_eq!(p, "X:/SHOWS/DEMO/03_OUTPUT/cam_SHB01h/EXCHANGE/v22/cam_SHB01h_id1_v22.####.tiff");
        let p = seq_path(&with_format_ext(&exp(COMPO, ""), "png8"), true);
        assert_eq!(p, "X:/SHOWS/DEMO/03_OUTPUT/cam_SHB01h/COMPO/v22/cam_SHB01h.####.png");
        // other frame notations are kept; a relative output goes beside the scene
        assert_eq!(seq_path("X:/a/cam.%04d.exr", true), "X:/a/cam.%04d.exr");
        assert_eq!(seq_path("X:/a/cam.$F4.exr", true), "X:/a/cam.$F4.exr");
        assert_eq!(resolve_path("X:/a/cam.$F4.exr", 7), PathBuf::from("X:/a/cam.0007.exr"));
        assert_eq!(resolve_path("X:/a/cam.@@@.exr", 7), PathBuf::from("X:/a/cam.007.exr"));
        // frames before 0 (handles before a shot starting at 0) each name their own file: they were all frame 0
        assert_eq!(resolve_path("X:/a/cam.####.exr", -5), PathBuf::from("X:/a/cam.-005.exr"));
        assert_ne!(resolve_path("X:/a/cam.####.exr", -1), resolve_path("X:/a/cam.####.exr", 0));
        let p = write_output_path("renders/out", "exr16", None, "C:/shots/sh010/sh010_v003.adam", "", 0, 2, true);
        assert_eq!(p, "C:/shots/sh010/renders/out.####.exr");
    }

    /// The studio root: GEAR_COMP_STUDIO_ROOT, and none without it.
    #[test]
    fn studio_root_configurable() {
        assert_eq!(studio_root_from(None), None);
        assert_eq!(studio_root_from(Some("  ")), None);
        assert_eq!(studio_root_from(Some("/")).as_deref(), Some("/"));
        assert_eq!(studio_root_from(Some("/mnt/studio/SHOWS/")).as_deref(), Some("/mnt/studio/SHOWS"));
        assert_eq!(studio_root_from(Some("\\\\srv\\share\\SHOWS")).as_deref(), Some("//srv/share/SHOWS"));
        assert_eq!(studio_compo_under("X:/SHOWS"), COMPO);
        assert_eq!(studio_exchange_under("X:/SHOWS"), EXCHANGE);
        // the presets exist with a root only, and a new Write always has a path
        assert_eq!(studio_compo().is_some(), studio_root().is_some());
        assert_eq!(studio_exchange().is_some(), studio_root().is_some());
        assert!(!new_write_path().is_empty());
        // without a root, or with one that has no folder name, the folder tags are empty
        let read = "X:/SHOWS/DEMO/04_RENDER/cam_B/v1/a.0001.exr";
        assert_eq!(expand_tokens_under("", "{proj}|{cam}|{vers}", Some(read), "s_v3.adam", "", 0, 2), "||v3");
        assert_eq!(expand_tokens_under("/", "{proj}|{cam}", Some(read), "s_v3.adam", "", 0, 2), "|");
        // a Linux render path gives the same tags
        let read = "/mnt/studio/SHOWS/DEMO/04_RENDER/cam_SHB01h/v12/masterLayer.0001.exr";
        let t = "/mnt/studio/SHOWS/{proj}/03_OUTPUT/{cam}/COMPO/{vers}{extra}/{cam}";
        assert_eq!(expand_tokens_under("/mnt/studio/SHOWS", t, Some(read), "seq_SHB_v22.adam", "", 0, 2), "/mnt/studio/SHOWS/DEMO/03_OUTPUT/cam_SHB01h/COMPO/v22/cam_SHB01h");
        // another root name: its last folder is the marker
        let read = "/studio/Jobs/DEMO/04_RENDER/cam_A/v1/a.0001.exr";
        assert_eq!(expand_tokens_under("/studio/JOBS", "{proj}/{cam}", Some(read), "s_v2.adam", "", 0, 2), "DEMO/cam_A");
    }

    /// Non-ASCII text before SHOWS/ (letters whose capital has another byte length) no
    /// longer shifts or breaks the tags.
    #[test]
    fn tags_after_non_ascii() {
        for read in ["/mnt/dıske/SHOWS/DEMO/04_RENDER/cam_B/v1/a.exr", "X:/ﬁlms/Équipe/shows/DEMO/04_RENDER/cam_B/v1/a.exr"] {
            assert_eq!(expand_tokens_under("X:/SHOWS", "{proj}|{cam}", Some(read), "s_v1.adam", "", 0, 2), "DEMO|cam_B", "{read}");
        }
        assert_eq!(find_ignore_case("aßc/Shows/x", "SHOWS/"), Some(5));
        assert_eq!(find_ignore_case("abc", "SHOWS/"), None);
    }

    /// Premultiplied pixels are written unpremultiplied to straight-alpha formats (PNG here),
    /// and stay premultiplied in EXR.
    #[test]
    fn straight_alpha_unpremultiplied() {
        let dir = std::env::temp_dir().join(format!("adam_unpremult_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // half-transparent mid grey, premultiplied: rgb 0.25, alpha 0.5; a transparent pixel
        let img = vec![0.25f32, 0.25, 0.25, 0.5, 0.0, 0.0, 0.0, 0.0];
        let png = dir.join("p.png").to_string_lossy().to_string();
        finish_write(&png, "png8", "", "", None, 1, 2, 1, img.clone(), 0.0, 0.0, Instant::now(), &WriteOptions::default()).unwrap();
        let d = adam_engine::image_io::decode(Path::new(&png)).unwrap();
        assert_eq!((d.rgba[0] * 255.0).round(), 128.0, "rgb unpremultiplied: 0.5");
        assert_eq!((d.rgba[3] * 255.0).round(), 128.0);
        assert_eq!(&d.rgba[4..8], &[0.0, 0.0, 0.0, 0.0]);
        // sRGB texture encoding: the curve applies to the straight colour
        finish_write(&png, "png16", icc::SRGB_TEXTURE, "", None, 1, 2, 1, img.clone(), 0.0, 0.0, Instant::now(), &WriteOptions::default()).unwrap();
        let d = adam_engine::image_io::decode(Path::new(&png)).unwrap();
        let straight = img[0] / img[3];
        let mut want = [straight, straight, straight, 1.0];
        icc::apply(icc::SRGB_TEXTURE, &mut want);
        assert!((d.rgba[0] - want[0]).abs() < 1e-3, "{} / {}", d.rgba[0], want[0]);
        let exr = dir.join("p.exr").to_string_lossy().to_string();
        finish_write(&exr, "exr32", "", "", None, 1, 2, 1, img.clone(), 0.0, 0.0, Instant::now(), &WriteOptions::default()).unwrap();
        let (planes, _) = adam_exr::read_part_channels(Path::new(&exr), 0, &["R", "A"]).unwrap();
        assert_eq!((planes[0].data[0], planes[1].data[0]), (0.25, 0.5), "EXR stays premultiplied");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A 16-bit TIFF says its fourth sample is straight alpha (ExtraSamples 2), as TIFF wants
    /// for an RGB image of 4 samples (there was no ExtraSamples tag), and reads back the same.
    #[test]
    fn tiff16_alpha_declared_straight() {
        let dir = std::env::temp_dir().join(format!("adam_tiff16_alpha_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // premultiplied: grey 0.25 at alpha 0.5, then an opaque red
        let img = vec![0.25f32, 0.25, 0.25, 0.5, 1.0, 0.0, 0.0, 1.0];
        let tif = dir.join("a.tif").to_string_lossy().to_string();
        finish_write(&tif, "tiff16", "", "", None, 1, 2, 1, img, 0.0, 0.0, Instant::now(), &WriteOptions::default()).unwrap();
        let mut dec = tiff::decoder::Decoder::new(std::fs::File::open(&tif).unwrap()).unwrap();
        let tag = |dec: &mut tiff::decoder::Decoder<std::fs::File>, t| dec.find_tag_unsigned_vec::<u16>(t).unwrap();
        assert_eq!(tag(&mut dec, tiff::tags::Tag::SamplesPerPixel), Some(vec![4]));
        assert_eq!(tag(&mut dec, tiff::tags::Tag::BitsPerSample), Some(vec![16; 4]));
        assert_eq!(tag(&mut dec, tiff::tags::Tag::PhotometricInterpretation), Some(vec![2]), "RGB");
        assert_eq!(tag(&mut dec, tiff::tags::Tag::ExtraSamples), Some(vec![2]), "straight alpha");
        let d = adam_engine::image_io::decode(Path::new(&tif)).unwrap();
        assert!(d.has_alpha);
        // the straight colour, as written
        let want = [0.5, 0.5, 0.5, 0.5, 1.0, 0.0, 0.0, 1.0];
        assert!(d.rgba.iter().zip(want).all(|(v, w)| (v - w).abs() < 1e-4), "{:?}", d.rgba);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A failed write leaves neither a temporary file nor a partial file under the final name;
    /// a successful one replaces the old file.
    #[test]
    fn atomic_writes() {
        let dir = std::env::temp_dir().join(format!("adam_atomic_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("f.0001.exr");
        std::fs::write(&out, b"old").unwrap();
        let r = write_atomic(&out, |tmp| {
            std::fs::write(tmp, b"half")?;
            Err(anyhow!("killed"))
        });
        assert!(r.is_err());
        assert_eq!(std::fs::read(&out).unwrap(), b"old");
        assert!(!temp_path(&out).exists());
        write_atomic(&out, |tmp| Ok(std::fs::write(tmp, b"new")?)).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"new");
        assert!(!temp_path(&out).exists());
        // the machine name is part of it, so two machines cannot collide on one share
        let tmp = temp_path(&out).file_name().unwrap().to_string_lossy().to_string();
        assert!(tmp.starts_with("f.0001.exr.tmp-") && tmp.ends_with(&format!("-{}", std::process::id())), "{tmp}");
        let host: String = adam_core::platform::host_name().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        assert!(tmp.contains(&host), "{tmp}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every compression offered is written and read back; metadata reaches the file.
    #[test]
    fn exr_compressions_and_metadata() {
        let dir = std::env::temp_dir().join(format!("adam_exrc_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (w, h) = (40u32, 36u32);
        let img: Vec<f32> = (0..w * h).flat_map(|i| [(i % w) as f32 / w as f32, (i / w) as f32 / h as f32, 0.5, 1.0]).collect();
        let tc = exr::meta::attribute::TimeCode { hours: 1, minutes: 2, seconds: 3, frame: 4, ..Default::default() };
        let meta = OutputMeta { scene: "X:/a/shot_v03.adam".into(), frame: 1001, attributes: vec![("camera/lens".into(), b"35mm".to_vec())], timecode: Some(tc), fps: Some((24000, 1001)) };
        for (k, c) in EXR_COMPRESSIONS.iter().enumerate() {
            for float in [false, true] {
                let p = dir.join(format!("c_{c}_{float}.exr"));
                let opts = WriteOptions { exr_compression: c.to_string(), meta: meta.clone(), ..Default::default() };
                write_exr(&p, w, h, &img, float, &opts).unwrap_or_else(|e| panic!("{c}: {e}"));
                let info = adam_exr::info(&p).unwrap();
                let kind = |s: String| s.split('(').next().unwrap_or("").to_lowercase();
                assert_eq!(kind(info.parts[0].compression.clone()), kind(format!("{:?}", exr_compression(c))), "{c}");
                let (planes, _) = adam_exr::read_part_channels(&p, 0, &["R", "G"]).unwrap();
                let worst = planes[0].data.iter().enumerate().map(|(i, v)| (v - img[i * 4]).abs()).fold(0f32, f32::max);
                // lossless ones exact (to half precision), lossy ones close
                let tol = if k <= 4 { 1e-3 } else { 0.05 };
                assert!(worst <= tol, "{c} float={float}: max error {worst}");
                if k == 0 && !float {
                    let attr = |n: &str| info.parts[0].text_attributes.iter().find(|(a, _)| a == n).map(|(_, v)| v.clone());
                    assert_eq!(attr("gear-comp/scene").as_deref(), Some("X:/a/shot_v03.adam"));
                    assert_eq!(attr("gear-comp/frame").as_deref(), Some("1001"));
                    assert_eq!(attr("gear-comp/version").as_deref(), Some(env!("CARGO_PKG_VERSION")));
                    assert_eq!(attr("camera/lens").as_deref(), Some("35mm"));
                    let md = exr::meta::MetaData::read_from_file(&p, false).unwrap();
                    assert_eq!(md.headers[0].shared_attributes.time_code, Some(tc));
                    assert_eq!(md.headers[0].own_attributes.frames_per_second, Some((24000, 1001)));
                }
            }
        }
        assert_eq!(fps_fraction(25.0), Some((25, 1)));
        assert_eq!(fps_fraction(23.976), Some((24000, 1001)));
        assert_eq!(fps_fraction(29.97), Some((30000, 1001)));
        assert_eq!(fps_fraction(12.5), Some((12500, 1000)));
        assert_eq!(fps_fraction(0.0), None);
        assert_eq!(fps_fraction(scene_fps(0.0)), Some((25, 1)));
        assert_eq!(fps_fraction(scene_fps(23.976)), Some((24000, 1001)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A time code read upstream that the EXR packing refuses (a frame past 29, as a 50 fps
    /// source's can be; hours past 23): the EXR is written without it (the frame failed to
    /// write), a valid one is kept.
    #[test]
    fn exr_with_a_time_code_it_cannot_pack_is_written() {
        let dir = std::env::temp_dir().join(format!("adam_exrtc_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = vec![0.5f32; 4 * 4 * 4];
        let tc = |hours: u8, frame: u8| exr::meta::attribute::TimeCode { hours, frame, ..Default::default() };
        for (k, (t, kept)) in [(tc(1, 35), false), (tc(24, 3), false), (tc(1, 29), true)].into_iter().enumerate() {
            let p = dir.join(format!("t{k}.exr"));
            let opts = WriteOptions { meta: OutputMeta { timecode: Some(t), fps: Some((50, 1)), ..Default::default() }, ..Default::default() };
            write_exr(&p, 4, 4, &img, false, &opts).unwrap_or_else(|e| panic!("{t:?}: {e}"));
            let md = exr::meta::MetaData::read_from_file(&p, false).unwrap();
            assert_eq!(md.headers[0].shared_attributes.time_code, kept.then_some(t));
            assert_eq!(md.headers[0].own_attributes.frames_per_second, Some((50, 1)));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// DPX written then read back by Gear Comp's reader within 10-bit precision, with the colour
    /// space its header declares; TGA (raw and run-length) and JPEG decode to the image.
    #[test]
    fn new_formats_round_trip() {
        let dir = std::env::temp_dir().join(format!("adam_fmt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (w, h) = (61u32, 23u32);
        // flat areas (runs) and a gradient (raw packets); straight colour, alpha 1 then 0.5
        let img: Vec<f32> = (0..w * h).flat_map(|i| {
            let (x, y) = (i % w, i / w);
            let v = if x < 20 { 0.75 } else { x as f32 / w as f32 };
            [v, y as f32 / h as f32, 0.2, if y < 10 { 1.0 } else { 0.5 }]
        })
        .collect();
        let tc = exr::meta::attribute::TimeCode { hours: 10, minutes: 0, seconds: 41, frame: 17, ..Default::default() };
        let opts = WriteOptions { meta: OutputMeta { frame: 1017, timecode: Some(tc), fps: Some((25, 1)), ..Default::default() }, ..Default::default() };
        // DPX, linear: values clamped to 0..1 in 10 bits, declared linear ACEScg
        let p = dir.join("a.dpx");
        write_dpx10(&p, w, h, &img, "", "", &opts, &p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        let hd = adam_engine::dpx::header(&bytes).unwrap();
        assert_eq!((hd.width, hd.height, hd.bits, hd.transfer), (w, h, 10, adam_engine::dpx::TRANSFER_LINEAR));
        assert_eq!(hd.timecode, Some(0x1000_4117));
        assert_eq!(hd.fps, Some(25.0));
        let d = adam_engine::image_io::decode(&p).unwrap();
        assert_eq!(adam_engine::image_io::detect_space(&d), adam_engine::image_io::InputSpace::AcesCg);
        let worst = d.rgba.chunks(4).zip(img.chunks(4)).map(|(a, b)| (0..3).map(|c| (a[c] - b[c]).abs()).fold(0f32, f32::max)).fold(0f32, f32::max);
        assert!(worst <= 0.5 / 1023.0 + 1e-6, "DPX error {worst}");
        assert_eq!(dpx_transfer("Rec.1886 Rec.709 - Display", "ACES 2.0 - SDR 100 nits (Rec.709)"), (6, 6));
        assert_eq!(dpx_transfer("sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)"), (0, 0));
        // an output colour space: its own encoding and name, not "ACEScg (linear)"
        assert_eq!(dpx_encoding("", "", ""), (2, 0, "ACEScg (linear)".to_string()));
        assert_eq!(dpx_encoding("", "", "ACEScct"), (0, 0, "ACEScct".to_string()));
        assert_eq!(dpx_encoding("", "", "ACEScg"), (2, 0, "ACEScg".to_string()));
        assert_eq!(dpx_encoding("", "", "Linear Rec.709 (sRGB)"), (2, 6, "Linear Rec.709 (sRGB)".to_string()));
        assert_eq!(dpx_encoding("", "", "Gamma 2.4 Rec.709 - Texture"), (6, 6, "Gamma 2.4 Rec.709 - Texture".to_string()));
        // TGA: header, then BGRA from the top
        for rle in [false, true] {
            let t = encode_tga8(w, h, &img, rle).unwrap();
            assert_eq!(t[2], if rle { 10 } else { 2 });
            assert_eq!(u16::from_le_bytes([t[12], t[13]]) as u32, w);
            assert_eq!(t[17], 0x28);
            assert!(t.ends_with(b"TRUEVISION-XFILE.\0"));
            let px = decode_tga_test(&t[18..t.len() - 26], (w * h) as usize, rle);
            for (i, p) in px.iter().enumerate() {
                let s = &img[i * 4..i * 4 + 4];
                assert_eq!(*p, [to_u8(s[2]), to_u8(s[1]), to_u8(s[0]), to_u8(s[3])], "pixel {i} rle={rle}");
            }
            if rle {
                assert!(t.len() < 18 + (w * h * 4) as usize, "run-length smaller on flat areas");
            }
        }
        // JPEG: decodes to the image within the codec's error
        let p = dir.join("a.jpg");
        write_jpeg8(&p, w, h, &img, None).unwrap();
        let d = adam_engine::image_io::decode(&p).unwrap();
        assert_eq!((d.width, d.height), (w, h));
        let mean = d.rgba.chunks(4).zip(img.chunks(4)).map(|(a, b)| (a[1] - b[1]).abs()).sum::<f32>() / (w * h) as f32;
        assert!(mean < 0.03, "JPEG mean error {mean}");
        // every image format of the list goes through finish_write with its extension (videos: `video_writes`)
        for f in FORMATS.into_iter().filter(|f| !is_video_format(f)) {
            let p = dir.join(format!("all_{f}")).to_string_lossy().to_string();
            let st = finish_write(&with_format_ext(&p, f), f, "", "", None, 1, w, h, img.clone(), 0.0, 0.0, Instant::now(), &opts).unwrap();
            assert!(st.path.exists(), "{f}");
            assert_eq!(st.path.extension().unwrap().to_string_lossy(), format_ext(f));
            assert_eq!(format_ext(&format_for_ext(format_ext(f), "exr16")), format_ext(f));
            assert_eq!(format_for_ext(format_ext(f), f), f, "a typed extension keeps the format");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Minimal TGA pixel decoder (type 2 or 10, 32 bits) for the tests.
    fn decode_tga_test(mut b: &[u8], n: usize, rle: bool) -> Vec<[u8; 4]> {
        let px = |b: &[u8]| [b[0], b[1], b[2], b[3]];
        if !rle {
            return b.chunks(4).take(n).map(px).collect();
        }
        let mut out = Vec::new();
        while out.len() < n {
            let head = b[0];
            let count = (head & 0x7F) as usize + 1;
            if head & 0x80 != 0 {
                out.extend(std::iter::repeat_n(px(&b[1..5]), count));
                b = &b[5..];
            } else {
                out.extend(b[1..1 + count * 4].chunks(4).map(px));
                b = &b[1 + count * 4..];
            }
        }
        out
    }

    #[test]
    fn extension_du_format() {
        // the extension comes from the format; a typed extension (older scenes) is replaced
        assert_eq!(with_format_ext("X:/a.b/cam", "exr16"), "X:/a.b/cam.exr");
        assert_eq!(with_format_ext("X:/a/cam.png", "exr32"), "X:/a/cam.exr");
        assert_eq!(with_format_ext("X:/a/cam.####.TIF", "png16"), "X:/a/cam.####.png");
        assert_eq!(with_format_ext("X:/a/cam.v2", "tiff16"), "X:/a/cam.v2.tiff");
        assert_eq!(format_for_ext("png", "png16"), "png16");
        assert_eq!(format_for_ext("tif", "exr32"), "tiff16");
        assert_eq!(format_for_ext("exr", "exr32"), "exr32");
    }

    /// Video formats: their extension, a typed .mov / .mxf / .mp4 picks one, and their path has
    /// no frame number (a clip for the whole range), whatever the name or the sequence setting.
    #[test]
    fn video_formats_and_paths() {
        for f in FORMATS.into_iter().filter(|f| is_video_format(f)) {
            assert_eq!(f.split('_').next(), Some(format_ext(f)), "{f}");
            assert_eq!(format_for_ext(format_ext(f), f), f, "a typed extension keeps the format");
            assert_ne!(format_label(f), f);
        }
        assert_eq!(FORMATS.iter().filter(|f| is_video_format(f)).count(), adam_video::PRESETS.len());
        assert_eq!(format_for_ext("mov", "exr16"), "mov_prores422hq");
        assert_eq!(format_for_ext("MXF", "mov_dnxhr_hqx"), "mxf_dnxhr_hq");
        assert_eq!(format_for_ext("mp4", "png8"), "mp4_h264");
        assert_eq!(format_for_ext("exr", "mov_prores422"), "exr16");
        assert_eq!(strip_image_ext("X:/a/cam.MOV"), ("X:/a/cam", Some("MOV")));
        assert_eq!(with_format_ext("X:/a/cam.mov", "exr16"), "X:/a/cam.exr");
        assert!(straight_alpha("mov_prores4444") && straight_alpha("mov_prores4444xq") && !straight_alpha("mov_prores422hq") && !straight_alpha("mp4_h264"));
        assert_eq!(strip_frame_token("X:/a/cam.####.mov"), "X:/a/cam.mov");
        assert_eq!(strip_frame_token("X:/a/cam_%04d_v2.mov"), "X:/a/cam_v2.mov");
        assert_eq!(strip_frame_token("X:/a/cam$F4.mp4"), "X:/a/cam.mp4");
        assert_eq!(strip_frame_token("X:/a/####.mov"), "X:/a/video.mov");
        assert_eq!(strip_frame_token("X:/a/cam.mov"), "X:/a/cam.mov");
        for seq in [false, true] {
            assert_eq!(write_output_path("C:/out/cam.####", "mov_prores422", None, "C:/s/shot_v003.adam", "", 0, 2, seq), "C:/out/cam.mov");
            assert_eq!(write_output_path("C:/out/{vers}/cam", "mxf_dnxhr_hq", None, "C:/s/shot_v003.adam", "", 0, 2, seq), "C:/out/v003/cam.mxf");
        }
        let read = "X:/SHOWS/DEMO/04_RENDER/cam_SHB01h/v12/masterLayer.0001.exr";
        let p = expand_tokens_under("X:/SHOWS", "X:/SHOWS/{proj}/03_OUTPUT/{cam}/EXCHANGE/{vers}{extra}/{cam}_id1_{vers}.####", Some(read), "seq_SHB_v22.adam", "", 0, 2);
        assert_eq!(strip_frame_token(&with_format_ext(&p, "mp4_h264")), "X:/SHOWS/DEMO/03_OUTPUT/cam_SHB01h/EXCHANGE/v22/cam_SHB01h_id1_v22.mp4");
        // colour tags
        use adam_video::{Primaries as P, Transfer as T};
        let tags = |d: &str, o: &str| {
            let c = video_color_tags(d, o);
            (c.primaries, c.transfer)
        };
        assert_eq!(tags("Rec.1886 Rec.709 - Display", ""), (P::Bt709, T::Bt709));
        assert_eq!(tags("sRGB - Display", ""), (P::Bt709, T::Srgb));
        assert_eq!(tags(icc::SRGB_TEXTURE, ""), (P::Bt709, T::Srgb));
        assert_eq!(tags("Rec.2100-PQ - Display", ""), (P::Bt2020, T::Pq));
        assert_eq!(tags("Display P3 - Display", ""), (P::P3D65, T::Srgb));
        assert_eq!(tags("", ""), (P::Unspecified, T::Linear));
        assert_eq!(tags("sRGB - Display", "ACEScct"), (P::Unspecified, T::Unspecified));
        assert_eq!(tags("", "Linear Rec.709 (sRGB)"), (P::Bt709, T::Linear));
        assert_eq!(video_color_tags("Rec.2100-HLG - Display", "").matrix, adam_video::Matrix::Bt2020);
    }

    /// Frames rendered one by one into a sink make one clip: in order, alpha straight in ProRes
    /// 4444, the image over black elsewhere, colour tags of the display, time code from the
    /// upstream EXR; a still frame makes a one-frame clip; a sink given up leaves nothing.
    #[test]
    fn video_writes() {
        if !adam_video::available() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("adam_video_out_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // (DNxHR's smallest image: 256x120)
        let (w, h) = (256u32, 128u32);
        // premultiplied grey 0.4 at alpha 0.5, getting brighter frame after frame
        let frame = |k: u32| -> Vec<f32> { (0..w * h).flat_map(|_| [0.2 + 0.02 * k as f32, 0.2, 0.2, 0.5]).collect() };
        let tc = exr::meta::attribute::TimeCode { hours: 1, minutes: 0, seconds: 0, frame: 12, ..Default::default() };
        let opts = WriteOptions { meta: OutputMeta { frame: 1001, timecode: Some(tc), fps: Some((25, 1)), scene: "C:/s/shot_v003.adam".into(), ..Default::default() }, ..Default::default() };
        for (format, alpha) in [("mov_prores4444", true), ("mov_prores4444xq", true), ("mov_prores422", false), ("mxf_dnxhr_hqx", false)] {
            let path = with_format_ext(&dir.join(format!("clip_{format}")).to_string_lossy(), format);
            let mut sink = OutputSink::new();
            for k in 0..5 {
                let st = finish_write_to(&mut sink, &path, format, icc::SRGB_TEXTURE, "", None, 1001 + k as i32, w, h, frame(k), 0.0, 0.0, Instant::now(), &opts).unwrap();
                assert_eq!(st.path, PathBuf::from(&path));
                assert!(!Path::new(&path).exists(), "the clip takes its name at the end");
            }
            assert_eq!(sink.encoder(), Some(if format.contains("prores") { "prores_ks" } else { "dnxhd" }));
            let done = sink.finish().unwrap().unwrap();
            assert_eq!((done.path.clone(), done.frames), (PathBuf::from(&path), 5));
            let info = adam_video::Reader::open(&done.path).unwrap().info().clone();
            assert_eq!((info.frames, info.width, info.height, info.fps), (5, w, h, 25.0), "{format}");
            // (FFmpeg's MXF writer has no code for the sRGB transfer: left unspecified there)
            let transfer = if format.starts_with("mxf") { "Unspecified" } else { "IEC61966_2_1" };
            assert_eq!((info.transfer.as_str(), info.primaries.as_str()), (transfer, "BT709"), "{format}");
            assert_eq!(info.timecode.as_deref(), Some("01:00:00:12"), "{format}");
            let mut rd = adam_video::Reader::open(&done.path).unwrap();
            for k in [0u32, 4] {
                let px = rd.frame(k as i32 + 1).unwrap().to_rgba();
                let p = &px[(h as usize / 2 * w as usize + w as usize / 2) * 4..][..4];
                // straight: 0.4 + 0.04 k at alpha 0.5; over black: 0.2 + 0.02 k; sRGB-encoded
                let s = if alpha { 2.0 } else { 1.0 };
                let mut want = [(0.2 + 0.02 * k as f32) * s, 0.2 * s, 0.2 * s, 1.0];
                icc::apply(icc::SRGB_TEXTURE, &mut want);
                assert!((p[0] - want[0]).abs() < 0.01, "{format} frame {k}: {} / {}", p[0], want[0]);
                assert!((p[3] - if alpha { 0.5 } else { 1.0 }).abs() < 0.002, "{format} alpha {}", p[3]);
            }
        }
        // a still frame (finish_write): a one-frame clip
        let still = dir.join("still.mp4").to_string_lossy().to_string();
        if adam_video::preset_available(adam_video::preset("mp4_h264").unwrap()).is_ok() {
            finish_write(&still, "mp4_h264", "", "", None, 1, w, h, frame(0), 0.0, 0.0, Instant::now(), &opts).unwrap();
            assert_eq!(adam_video::Reader::open(Path::new(&still)).unwrap().info().frames, 1);
        }
        // given up halfway (cancel, error): no clip, no temporary file
        let path = dir.join("cancelled.mov").to_string_lossy().to_string();
        let mut sink = OutputSink::new();
        finish_write_to(&mut sink, &path, "mov_prores_proxy", "", "", None, 1, w, h, frame(0), 0.0, 0.0, Instant::now(), &opts).unwrap();
        assert!(sink.is_open());
        drop(sink);
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).filter(|n| n.contains("cancelled") || n.contains(".tmp-")).collect();
        assert!(left.is_empty(), "{left:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod view_tests {
    use super::*;

    /// A view token names the view's file; without one, a file per view gets `_<view>` before
    /// its frame number, and an EXR of several views keeps one path (a stereo EXR).
    #[test]
    fn each_view_gets_its_own_path() {
        assert_eq!(view_output_path("X:/out/shot_%V.####.exr", "left", "exr16", 2), "X:/out/shot_left.####.exr");
        assert_eq!(view_output_path("X:/out/shot.%v.####.png", "right", "png8", 2), "X:/out/shot.r.####.png");
        assert_eq!(view_output_path("X:/out/shot.####.png", "left", "png8", 2), "X:/out/shot_left.####.png");
        assert_eq!(view_output_path("X:/out/still.png", "right", "png8", 2), "X:/out/still_right.png");
        assert_eq!(view_output_path("X:/out/shot.####.exr", "right", "exr16", 2), "X:/out/shot.####.exr");
        assert!(views_in_one_file("X:/out/shot.####.exr", "exr32", 2));
        assert!(!views_in_one_file("X:/out/shot_%V.####.exr", "exr32", 2));
        // one view, or none: the path as it is
        assert_eq!(view_output_path("X:/out/shot.####.png", "left", "png8", 1), "X:/out/shot.####.png");
        assert_eq!(view_output_path("X:/out/shot.####.png", "", "png8", 0), "X:/out/shot.####.png");
    }

    /// The stereo EXR holds both views in one part: the first view's channels unprefixed, the
    /// other's prefixed, the views listed; the reader splits them back by view.
    #[test]
    fn a_stereo_exr_holds_every_view() {
        let dir = std::env::temp_dir().join(format!("adam_stereo_exr_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stereo.exr");
        let img = |v: f32| (0..4 * 4 * 3).map(|k| if k % 4 == 3 { 1.0 } else { v }).collect::<Vec<f32>>();
        let views = [ViewImage { view: "left".into(), path: String::new(), w: 4, h: 3, img: img(0.25), keep: None }, ViewImage { view: "right".into(), path: String::new(), w: 4, h: 3, img: img(0.75), keep: None }];
        write_exr_views(&path, &views, true, &WriteOptions::default()).unwrap();
        let info = adam_exr::info(&path).unwrap();
        assert_eq!(adam_engine::views::exr_views(&info), vec!["left".to_string(), "right".to_string()]);
        let names: Vec<String> = info.parts[0].channels.iter().map(|c| c.name.clone()).collect();
        for n in ["R", "G", "B", "A", "right.R", "right.G", "right.B", "right.A"] {
            assert!(names.iter().any(|c| c == n), "{n} in {names:?}");
        }
        let right = adam_engine::views::view_channels(None, &names, &["left".into(), "right".into()], "right");
        assert!(right.iter().any(|(shown, file)| shown == "R" && file == "right.R"), "{right:?}");
        let (planes, _) = adam_exr::read_part_channels(&path, 0, &["right.R"]).unwrap();
        assert!((planes[0].data[0] - 0.75).abs() < 1e-6);
        // views of different sizes cannot share one file
        let odd = [ViewImage { view: "left".into(), path: String::new(), w: 4, h: 3, img: img(0.0), keep: None }, ViewImage { view: "right".into(), path: String::new(), w: 2, h: 3, img: vec![0.0; 24], keep: None }];
        assert!(write_exr_views(&dir.join("odd.exr"), &odd, false, &WriteOptions::default()).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
