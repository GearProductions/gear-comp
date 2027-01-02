//! The matte of a clip's subject made by an add-on, guided by the matte an object already has:
//! the Matte node's "Refine edges" and the Auto Cryptomatte's high-quality subjects. Gear Comp
//! writes the Read's frames and the guide; the add-on's task draws the edges, where the add-on's
//! own panel says; its mattes come back for the object. Any add-on with such a task serves
//! ([`guided`]).

use crate::i18n::{fill, t, t_dyn};
use adam_engine::addon_programs::{self as programs, gear_addon_live};
use adam_engine::workflow::{cache, encode::Img, task::Feed, task_run, TaskParams};
use gear_addon_live::{
    job::{Fault, Kind, Listing, Media, Port, Task},
    runs::{self, Jobs, Options},
};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The input the object's own matte goes into.
const GUIDE: &str = "guide";
/// The part of the progress bar the frames written take.
const EXPORT_PART: f32 = 0.1;

/// Said when nothing can draw the edges.
pub fn no_addon() -> String {
    fill(t("No add-on draws edges: install {} in Add-ons > Manage add-ons…"), &[&crate::workflow_ui::SUGGESTED])
}

/// What to compute.
#[derive(Clone)]
pub struct Spec {
    /// The Read's path (`####` pattern, video or still image).
    pub path: String,
    /// Frames to compute (the file's numbers); a still: (0, 0).
    pub first: i32,
    pub last: i32,
    pub still: bool,
    pub guide: Arc<Guide>,
}

/// One object's mattes, which tell the task which subject of the picture it is about.
pub struct Guide {
    /// Where the object is (matte above one half) per frame of the shot (file frame numbers):
    /// width, height, pixels.
    pub mattes: BTreeMap<i32, (usize, usize, Vec<bool>)>,
    /// Largest side of the results (the plate's own size below it).
    pub long: usize,
    /// The results: frame, width, height, values.
    pub out: Mutex<Vec<(i32, usize, usize, Vec<f32>)>>,
    /// Frames where the task found almost nothing of the object (it takes "the subject": a tree
    /// against the sky often is none): the model's matte stays there.
    pub empty: Mutex<Vec<i32>>,
}

impl Guide {
    pub fn new(mattes: BTreeMap<i32, (usize, usize, Vec<bool>)>, long: usize) -> Guide {
        Guide { mattes, long, out: Default::default(), empty: Default::default() }
    }

    /// The object's matte at a frame: that of the nearest frame where it has none.
    fn at(&self, f: i32) -> Option<Img> {
        let (_, (w, h, m)) = self.mattes.iter().min_by_key(|(k, _)| (**k - f).abs())?;
        Some(Img::new(*w as u32, *h as u32, m.iter().flat_map(|v| [f32::from(*v); 4]).collect()))
    }

    /// A matte that came back: kept at the size the guide asks for, or noted as empty.
    fn keep(&self, f: i32, img: &Img) {
        let (w, h) = (img.w as usize, img.h as usize);
        let m: Vec<f32> = img.rgba.par_chunks_exact(4).map(|p| p[0]).collect();
        if !m.iter().any(|v| *v > 0.0) {
            self.empty.lock().unwrap().push(f);
            return;
        }
        let s = (self.long as f64 / w.max(h) as f64).min(1.0);
        let (ow, oh) = (((w as f64 * s).round() as usize).max(1), ((h as f64 * s).round() as usize).max(1));
        let m = if (ow, oh) == (w, h) { m } else { adam_matte::image::resize(&m, 1, w, h, ow, oh) };
        self.out.lock().unwrap().push((f, ow, oh, m));
    }
}

/// Where the computation is (shared with the interface).
#[derive(Clone, Debug, Default)]
pub struct Status {
    /// The current step, in the user's language.
    pub step: String,
    /// 0..1
    pub frac: f32,
    /// Seconds left (estimate).
    pub left_s: Option<f64>,
    pub done: Option<Result<(), String>>,
}

/// The edges of an object being drawn in the background.
pub struct Job {
    status: Arc<Mutex<Status>>,
    cancel: Arc<AtomicBool>,
}

impl Job {
    pub fn start(spec: Spec) -> Job {
        let status = Arc::new(Mutex::new(Status { step: t("Starting").to_string(), ..Default::default() }));
        let cancel = Arc::new(AtomicBool::new(false));
        let (st, cc) = (status.clone(), cancel.clone());
        programs::set_language(crate::i18n::code());
        std::thread::spawn(move || {
            let r = adam_core::panics::recoverable(|| run(&spec, &st, &cc)).unwrap_or_else(|_| Err(t("The run stopped unexpectedly.").to_string()));
            let mut s = st.lock().unwrap();
            if r.is_ok() {
                s.frac = 1.0;
            }
            s.done = Some(r);
        });
        Job { status, cancel }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    pub fn snapshot(&self) -> Status {
        self.status.lock().unwrap().clone()
    }
}

/// Whether an add-on may have such a task (it is asked when a run starts).
pub fn available() -> bool {
    programs::programs().iter().any(|p| p.has_jobs)
}

/// The task that makes the matte of a clip guided by an object's: a clip is all it needs beside
/// the input [`GUIDE`], and a mask is what it gives.
fn guided(list: &Listing) -> Option<&Task> {
    let clip = |p: &Port| p.kind == Kind::Clip && matches!(p.space.as_str(), "" | "srgb");
    list.tasks.iter().find(|t| {
        t.outputs.first().is_some_and(|o| o.kind == Kind::Mask)
            && t.inputs.iter().any(|p| p.id == GUIDE && p.kind == Kind::Mask)
            && t.inputs.iter().any(|p| !p.optional && clip(p))
            && t.inputs.iter().all(|p| p.optional || p.id == GUIDE || clip(p))
    })
}

/// The first add-on with such a task, its settings at their defaults.
fn find() -> Result<(Jobs, TaskParams), String> {
    let mut why = None;
    for p in programs::programs().iter().filter(|p| p.has_jobs) {
        let Some(jobs) = programs::jobs_of(&p.addon) else { continue };
        match jobs.wait_listing() {
            Ok(list) => {
                if let Some(task) = guided(&list) {
                    return Ok((jobs, TaskParams::new(&p.addon, &list, &task.id)?));
                }
            }
            Err(f) => why = Some(f.to_string()),
        }
    }
    Err(why.unwrap_or_else(no_addon))
}

/// A run's folder, removed when it ends, however it ends.
struct Place(PathBuf);

impl Drop for Place {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(spec: &Spec, st: &Mutex<Status>, cancel: &AtomicBool) -> Result<(), String> {
    static RUNS: AtomicU64 = AtomicU64::new(0);
    let id = format!("edges-{}-{}", std::process::id(), RUNS.fetch_add(1, Ordering::Relaxed));
    let stopped = || t("stopped").to_string();
    let (jobs, params) = find()?;
    let task = params.spec().ok_or_else(no_addon)?;
    let clip = task.inputs.iter().find(|p| !p.optional && p.kind == Kind::Clip).ok_or_else(no_addon)?;
    let out = task.outputs.first().ok_or_else(no_addon)?;
    let mut src = Source::open(&spec.path)?;
    let (rate, probe) = (src.rate(), src.frame(spec.first, spec.still)?);
    if let Some((mw, mh, _)) = spec.guide.mattes.values().next() {
        if (*mw as f64 / *mh as f64 - probe.w as f64 / probe.h as f64).abs() > 0.01 {
            return Err(t("Refine edges: the Matte's image is not its Read's (cropped or reformatted on the way)").to_string());
        }
    }
    drop(src);
    // (nothing is kept of a run: its inputs are named after it)
    let feed = |port: &str| Feed { port: port.into(), fingerprint: id.clone(), rate, pixel_aspect: 1.0 };
    let mut request = params.request(spec.first, spec.last, &[feed(&clip.id), feed(GUIDE)])?;
    if let Some(m) = request.inputs.get_mut(&clip.id) {
        m.space = "srgb".into();
    }
    let place = Place(cache::spool_dir(&id));
    let ports: Vec<Port> = task.inputs.iter().filter(|p| p.id == clip.id || p.id == GUIDE).cloned().collect();
    let options = Options { prepare: Some(prepare(spec.clone(), ports, place.0.join("in"))), ..Default::default() };
    let folder = place.0.join("out");
    let run = jobs.start(request, &folder, options);
    let record = loop {
        if cancel.load(Ordering::SeqCst) {
            run.cancel();
        }
        let s = run.status();
        match s.state {
            runs::State::Running | runs::State::Cancelling => {
                let p = &s.progress;
                let written = if p.total > 0 { p.done as f32 / p.total as f32 } else { 0.0 };
                let mut st = st.lock().unwrap();
                st.frac = p.fraction.map_or(EXPORT_PART * written, |f| EXPORT_PART + (0.98 - EXPORT_PART) * f as f32).max(st.frac);
                st.left_s = p.eta;
                if !p.message.text.is_empty() {
                    st.step = t_dyn(&p.message.text).to_string();
                }
            }
            runs::State::Done(r) => break r,
            runs::State::Cancelled => return Err(stopped()),
            runs::State::Failed(f) => return Err(if cancel.load(Ordering::SeqCst) { stopped() } else { f.to_string() }),
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let media = record.outcome.outputs.get(&out.id).ok_or_else(|| format!("the add-on gave no {}", out.name))?;
    for (f, file) in media.paths() {
        if cancel.load(Ordering::SeqCst) {
            return Err(stopped());
        }
        spec.guide.keep(f, &task_run::read(&folder.join(file), true)?);
    }
    Ok(())
}

/// Writes the clip's frames (as the display shows them) and the object's matte at each.
fn prepare(spec: Spec, ports: Vec<Port>, folder: PathBuf) -> runs::Prepare {
    Arc::new(move |inputs: &mut BTreeMap<String, Media>, step: &runs::Preparing| -> Result<(), Fault> {
        let mut src = Source::open(&spec.path).map_err(Fault::from)?;
        let total = (ports.len() as i64 * (spec.last as i64 - spec.first as i64 + 1)) as u64;
        let mut done = 0;
        for port in &ports {
            let dir = folder.join(&port.id);
            std::fs::create_dir_all(&dir).map_err(|e| Fault::from(format!("{}: {e}", dir.display())))?;
            let pattern = dir.join(format!("f.######.{}", task_run::ending_of(port))).to_string_lossy().replace('\\', "/");
            for f in spec.first..=spec.last {
                step.go()?;
                step.progress(done, total, format!("Exporting input {}, frame {f}", port.name));
                let img = if port.id == GUIDE {
                    spec.guide.at(f).ok_or_else(|| Fault::from("the object has no matte".to_string()))?
                } else {
                    let im = src.frame(f, spec.still).map_err(Fault::from)?;
                    Img::new(
                        im.w as u32,
                        im.h as u32,
                        im.px.par_chunks_exact(3).flat_map_iter(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0, 1.0]).collect(),
                    )
                };
                task_run::write(Path::new(&gear_addon_live::job::frame_path(&pattern, f)), img, port.kind == Kind::Mask).map_err(Fault::from)?;
                done += 1;
            }
            let media = inputs.get_mut(&port.id).ok_or_else(|| Fault::from(format!("the input {} is not in the request", port.id)))?;
            media.path = if media.first.is_some() { pattern } else { gear_addon_live::job::frame_path(&pattern, spec.first) };
        }
        Ok(())
    })
}

// --------------------------------------------------------------------------- frames --

/// The Read's own frames: the matte is about the picture as shot, whatever the nodes below it do.
enum Source {
    Video(adam_video::Reader),
    Kit(adam_engine::KitClip),
    Files(String),
}

struct Rgb8 {
    w: usize,
    h: usize,
    px: Vec<u8>,
}

impl Source {
    fn rate(&self) -> f64 {
        match self {
            Source::Video(r) => r.info().fps.max(1.0),
            Source::Kit(k) => k.fps().max(1.0),
            Source::Files(_) => 24.0,
        }
    }

    fn open(path: &str) -> Result<Source, String> {
        if adam_engine::is_video_path(path) {
            // (a clip of the movie decoders' extensions may be a format plugin's)
            if adam_engine::is_kit_clip(path) {
                return adam_engine::KitClip::open(Path::new(path)).map(Source::Kit).map_err(|e| e.to_string());
            }
            return adam_video::Reader::open(Path::new(path)).map(Source::Video).map_err(|e| e.to_string());
        }
        Ok(Source::Files(path.to_string()))
    }

    fn frame(&mut self, f: i32, still: bool) -> Result<Rgb8, String> {
        match self {
            Source::Video(r) => {
                let raw = r.frame(f).map_err(|e| e.to_string())?;
                let rgba = raw.to_rgba();
                Ok(Rgb8 { w: raw.width as usize, h: raw.height as usize, px: rgba_to_rgb8(&rgba, false) })
            }
            Source::Kit(k) => {
                let (w, h, rgba) = k.frame(f).map_err(|e| e.to_string())?;
                Ok(Rgb8 { w: w as usize, h: h as usize, px: acescg_to_rgb8(rgba.par_chunks_exact(4).map(|p| [p[0], p[1], p[2]])) })
            }
            Source::Files(p) => {
                let file = if still { p.clone() } else { adam_engine::seq::frame_path(p, f) };
                load_file(Path::new(&file))
            }
        }
    }
}

fn rgba_to_rgb8(rgba: &[f32], linear: bool) -> Vec<u8> {
    rgba.par_chunks_exact(4)
        .flat_map_iter(|p| {
            let c = |v: f32| {
                let v = if linear { srgb_oetf(v) } else { v };
                (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
            };
            [c(p[0]), c(p[1]), c(p[2])]
        })
        .collect()
}

/// Linear ACEScg pixels → linear Rec.709, then the sRGB curve, 8 bits.
fn acescg_to_rgb8(px: impl IndexedParallelIterator<Item = [f32; 3]>) -> Vec<u8> {
    const M: [[f32; 3]; 3] = [[1.70505, -0.62179, -0.08326], [-0.13026, 1.14080, -0.01055], [-0.02400, -0.12897, 1.15297]];
    px.flat_map_iter(|[r, g, b]| {
        let o = |k: usize| (srgb_oetf(M[k][0] * r + M[k][1] * g + M[k][2] * b).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        [o(0), o(1), o(2)]
    })
    .collect()
}

fn srgb_oetf(v: f32) -> f32 {
    let v = v.max(0.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn load_file(path: &Path) -> Result<Rgb8, String> {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if ext == "exr" {
        let info = adam_exr::info(path).map_err(|e| e.to_string())?;
        let part = adam_exr::find_beauty_part(&info).ok_or("no R G B channels in the EXR")?;
        let (planes, _) = adam_exr::read_part_channels(path, part, &["R", "G", "B"]).map_err(|e| e.to_string())?;
        let win = planes[0].window;
        let mut w = (win.x1 - win.x0) as usize;
        let mut h = (win.y1 - win.y0) as usize;
        if w * h != planes[0].data.len() {
            w += 1;
            h += 1;
        }
        let px = acescg_to_rgb8((0..w * h).into_par_iter().map(|i| [planes[0].data[i], planes[1].data[i], planes[2].data[i]]));
        return Ok(Rgb8 { w, h, px });
    }
    let d = adam_engine::image_io::decode(path).map_err(|e| e.to_string())?;
    Ok(Rgb8 { w: d.width as usize, h: d.height as usize, px: rgba_to_rgb8(&d.rgba, d.float) })
}

// ------------------------------------------------------------------------ interface --

/// Text of a status: the step and the time left.
pub fn label(st: &Status) -> String {
    let left = st.left_s.map(|l| fill(t(" — about {} min left"), &[&((l / 60.0).ceil().max(1.0) as u32)]));
    format!("{}{}", st.step, left.unwrap_or_default())
}

/// Progress bar of a status.
pub fn bar(ui: &mut eframe::egui::Ui, st: &Status) {
    ui.add(eframe::egui::ProgressBar::new(st.frac).show_percentage().animate(true));
    ui.weak(label(st));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guide(long: usize) -> Guide {
        Guide::new([(10, (2, 1, vec![true, false])), (14, (2, 1, vec![false, true]))].into(), long)
    }

    #[test]
    fn a_frame_without_a_matte_takes_the_nearest() {
        let g = guide(4096);
        let shown = |f| g.at(f).unwrap().rgba.chunks_exact(4).map(|p| p[0]).collect::<Vec<_>>();
        assert_eq!((shown(3), shown(11), shown(13)), (vec![1.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]));
        assert!(Guide::new(BTreeMap::new(), 8).at(1).is_none());
    }

    #[test]
    fn results_keep_the_size_asked_and_empty_ones_are_told() {
        let g = guide(2);
        g.keep(10, &Img::new(4, 2, [0.5; 4 * 8].to_vec()));
        g.keep(11, &Img::new(4, 2, [0.0; 4 * 8].to_vec()));
        assert_eq!(*g.out.lock().unwrap(), vec![(10, 2, 1, vec![0.5, 0.5])]);
        assert_eq!(*g.empty.lock().unwrap(), vec![11]);
    }

    #[test]
    fn only_a_guided_matte_of_a_clip_serves() {
        let port = |kind, id: &str| Port::new(kind, id, id, &["npy"]);
        let mask = || port(Kind::Mask, "matte").over_range();
        let clip = || port(Kind::Clip, "clip").space("srgb");
        let object = || port(Kind::Mask, GUIDE).over_range().optional();
        let list = |tasks: Vec<Task>| Listing { tasks, targets: Vec::new() };
        // no guide; a clip out; an input it needs that nothing gives; another colour space
        let unfit = vec![
            Task::new("plain", "Plain", "1").input(clip()).output(mask()),
            Task::new("clean", "Clean", "1").input(clip()).input(object()).output(port(Kind::Clip, "result")),
            Task::new("words", "Words", "1").input(clip()).input(object()).input(port(Kind::Text, "prompt")).output(mask()),
            Task::new("linear", "Linear", "1").input(port(Kind::Clip, "clip").space("acescg")).input(object()).output(mask()),
        ];
        assert!(guided(&list(unfit.clone())).is_none());
        let all = [unfit, vec![Task::new("matte", "Matte", "1").input(clip()).input(object()).output(mask())]].concat();
        assert_eq!(guided(&list(all)).map(|t| t.id.as_str()), Some("matte"));
    }

    /// The add-on of `GEAR_ADDONS` on a real shot: `GEAR_COMP_EDGES` = its picture sequence, first and
    /// last frame, the folder of the object's mattes (`<frame>.png`) and that of the results,
    /// separated by `|`.
    #[test]
    #[ignore = "needs an add-on that draws edges, and what it runs on"]
    fn an_add_on_draws_the_edges() {
        let set = std::env::var("GEAR_COMP_EDGES").expect("GEAR_COMP_EDGES");
        let [path, first, last, mattes, out] = set.split('|').collect::<Vec<_>>()[..] else { panic!("GEAR_COMP_EDGES: five parts") };
        let (first, last): (i32, i32) = (first.parse().unwrap(), last.parse().unwrap());
        let matte = |f: i32| {
            let d = adam_engine::image_io::decode(&Path::new(mattes).join(format!("{f}.png"))).ok()?;
            Some((f, (d.width as usize, d.height as usize, d.rgba.chunks_exact(4).map(|p| p[0] > 0.5).collect())))
        };
        let guide = Arc::new(Guide::new((first..=last).filter_map(matte).collect(), 4096));
        let job = Job::start(Spec { path: path.into(), first, last, still: false, guide: guide.clone() });
        let mut shown = String::new();
        let done = loop {
            let s = job.snapshot();
            if let Some(d) = s.done {
                break d;
            }
            let line = format!("{:3.0} % {}", s.frac * 100.0, label(&s));
            if line != shown {
                println!("{line}");
                shown = line;
            }
            std::thread::sleep(Duration::from_millis(200));
        };
        done.unwrap();
        std::fs::create_dir_all(out).unwrap();
        for (f, w, h, m) in guide.out.lock().unwrap().iter() {
            let rgba: Vec<f32> = m.iter().flat_map(|v| [*v; 4]).collect();
            adam_exr::write_rgba(&Path::new(out).join(format!("{f}.exr")), *w, *h, &rgba, true).unwrap();
        }
        println!("not seen: {:?}", guide.empty.lock().unwrap());
    }
}
