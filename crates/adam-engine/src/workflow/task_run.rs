//! A run of an add-on's task for an Add-on Task node, on its own thread.
//!
//! The engine renders the input frames, one at a time as for any run; they are written in the
//! colour space the task takes. The add-on's program does the job in the run's own folder. Its
//! first output then becomes a result in the cache, half-float EXR in ACEScg: showing it, reading
//! it back and collecting it know nothing of add-ons.

use super::cache::{self, JobInfo};
use super::encode::{self, Encoding, Img};
use super::job::{ask_frame, ExportRequest, CANCELLED};
use super::status::{State, WorkflowStatus};
use super::task::TaskParams;
use crate::image_io::InputSpace;
use gear_addon_live::job::{Fault, Kind, Media, Port, Record, Request, Stage};
use gear_addon_live::npy::{self, Picture};
use gear_addon_live::runs::{self, Jobs, Options};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// The part of the progress bar the input frames take.
const EXPORT_PART: f64 = 0.15;

/// Everything the run needs, fixed when it starts.
pub(crate) struct TaskSpec {
    pub key: String,
    pub params: TaskParams,
    pub request: Request,
    /// The inputs connected: the port's id, the node's uid.
    pub inputs: Vec<(String, u64)>,
    pub first: i32,
    pub last: i32,
    pub jobs: Jobs,
    pub ocio: Option<String>,
}

/// Runs the task; the text is what the end of the run adds to "Done".
pub(super) fn run(spec: &TaskSpec, st: &Mutex<WorkflowStatus>, cancel: &Arc<AtomicBool>, tx: mpsc::Sender<ExportRequest>) -> Result<String, String> {
    let show = |state: State, label: String, frac: f64, eta: Option<f64>| {
        let mut s = st.lock().unwrap();
        (s.state, s.label, s.frac, s.eta_s) = (state, label, frac.clamp(0.0, 0.999) as f32, eta.map(|e| e as f32));
    };
    let go = || if cancel.load(Ordering::SeqCst) { Err(CANCELLED.to_string()) } else { Ok(()) };
    // one run per result at a time, whichever program asks: another one may be making it now
    let existed = cache::ready(&spec.key).is_some();
    let _lock = loop {
        match cache::try_lock(&spec.key)? {
            Some(l) => break l,
            None => {
                show(State::Queued, "Waiting for another run of this result to end".into(), 0.0, None);
                go()?;
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    };
    if !existed {
        cache::refresh(&spec.key);
        if cache::ready(&spec.key).is_some() {
            return Ok(" (made by another run meanwhile)".into());
        }
    }
    // folders a crash or a closed Gear Comp left behind (not a live run's: untouched for a day)
    static SWEPT: std::sync::Once = std::sync::Once::new();
    SWEPT.call_once(|| cache::sweep(Duration::from_secs(24 * 3600)));
    let t0 = Instant::now();
    let id = format!("{:016x}", super::fnv(&format!("{}{t0:?}{}", spec.key, std::process::id())));
    let place = Place { spool: cache::spool_dir(&id), out: cache::tmp_dir(&spec.key, &id) };
    for d in [&place.spool, &place.out] {
        std::fs::create_dir_all(d).map_err(|e| format!("cannot create {}: {e}", d.display()))?;
    }

    // ---- the job
    let clipped = Arc::new(AtomicUsize::new(0));
    let options = Options { prepare: Some(prepare(spec, &place.spool.join("in"), tx, cancel.clone(), clipped.clone())), ..Default::default() };
    let folder = place.spool.join("out");
    let run = spec.jobs.start(spec.request.clone(), &folder, options);
    let record = loop {
        if cancel.load(Ordering::SeqCst) {
            run.cancel();
        }
        let s = run.status();
        match s.state {
            runs::State::Running => {
                let p = &s.progress;
                let part = |total: u64| if total > 0 { p.done as f64 / total as f64 } else { 0.0 };
                let (state, frac) = match p.stage {
                    Stage::Waiting => (State::Queued, 0.0),
                    // (the engine's own step says its count; the program's is a check before the work)
                    Stage::Preparing if p.fraction.is_none() => (State::Exporting, EXPORT_PART * part(p.total)),
                    Stage::Preparing => (State::Checking, EXPORT_PART),
                    Stage::Sending => (State::Uploading, EXPORT_PART),
                    Stage::Running | Stage::Cancelling => (State::Running { pass: 1, passes: 1 }, EXPORT_PART),
                    Stage::Receiving => (State::Downloading, EXPORT_PART),
                    Stage::Writing => (State::Writing, EXPORT_PART),
                };
                let frac = p.fraction.map_or(frac, |f| EXPORT_PART + (0.97 - EXPORT_PART) * f);
                let label = if p.message.text.is_empty() { "Running".to_string() } else { p.message.text.clone() };
                show(state, label, frac, p.eta);
            }
            runs::State::Cancelling => {}
            runs::State::Done(r) => break r,
            runs::State::Cancelled => return Err(CANCELLED.into()),
            // (a frame refused because of the cancel is not a failure)
            runs::State::Failed(f) => return Err(if cancel.load(Ordering::SeqCst) { CANCELLED.into() } else { f.to_string() }),
        }
        std::thread::sleep(Duration::from_millis(100));
    };

    // ---- its frames, as a result of Gear Comp's
    let port = spec.params.spec().and_then(|t| t.outputs.first()).ok_or("the task gives nothing")?;
    let info = take(spec, port, &record, &folder, &place.out, &id, &|k, n| {
        show(State::Writing, format!("Writing the result, frame {} of {n}", k + 1), 0.97 + 0.03 * k as f64 / n as f64, None);
        go()
    })?;
    go()?;
    cache::publish(&place.out, &info)?;
    let mut note = String::new();
    for w in &record.outcome.warnings {
        note += &format!("; {}", w.text);
    }
    if clipped.load(Ordering::SeqCst) > 0 {
        note += "; highlights above display white were clipped on the way in (an HDR variant keeps them)";
    }
    Ok(note)
}

/// The run's folders, removed when it ends, however it ends.
struct Place {
    spool: PathBuf,
    out: PathBuf,
}

impl Drop for Place {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.spool);
        let _ = std::fs::remove_dir_all(&self.out);
    }
}

/// Writes the inputs, once the job knows it has to run.
fn prepare(spec: &TaskSpec, folder: &Path, tx: mpsc::Sender<ExportRequest>, cancel: Arc<AtomicBool>, clipped: Arc<AtomicUsize>) -> runs::Prepare {
    let ports: Vec<(Port, u64)> = spec.inputs.iter().filter_map(|(id, uid)| Some((spec.params.pictures().find(|p| p.id == *id)?.clone(), *uid))).collect();
    let (first, last, ocio, folder) = (spec.first, spec.last, spec.ocio.clone(), folder.to_path_buf());
    let tx = Mutex::new(tx);
    Arc::new(move |inputs: &mut BTreeMap<String, Media>, step: &runs::Preparing| -> Result<(), Fault> {
        let tx = tx.lock().unwrap_or_else(|p| p.into_inner());
        let frames = |p: &Port| if p.range { first..=last } else { first..=first };
        let total: usize = ports.iter().map(|(p, _)| frames(p).count()).sum();
        let mut done = 0;
        for (port, uid) in &ports {
            let dir = folder.join(&port.id);
            std::fs::create_dir_all(&dir).map_err(|e| Fault::from(format!("{}: {e}", dir.display())))?;
            let ending = ending_of(port);
            for frame in frames(port) {
                step.go()?;
                step.progress(done, total as u64, format!("Exporting input {}, frame {frame}", port.name));
                let mut img = ask_frame(&tx, &cancel, *uid, frame).map_err(Fault::from)?;
                if to_space(&mut img, TaskParams::space_of(port), ocio.as_deref()).map_err(Fault::from)? {
                    clipped.fetch_add(1, Ordering::SeqCst);
                }
                let path = dir.join(frame_name(frame, ending));
                write(&path, img, port.kind == Kind::Mask).map_err(Fault::from)?;
                done += 1;
            }
            let media = inputs.get_mut(&port.id).ok_or_else(|| Fault::from(format!("the input {} is not in the request", port.id)))?;
            media.path = dir.join(if port.range { format!("f.######.{ending}") } else { frame_name(first, ending) }).to_string_lossy().replace('\\', "/");
        }
        Ok(())
    })
}

/// The format an input's frames are written in: one the task takes, the lightest first.
pub fn ending_of(port: &Port) -> &'static str {
    if port.formats.is_empty() || port.formats.iter().any(|f| f == "npy") {
        "npy"
    } else {
        "exr"
    }
}

fn frame_name(frame: i32, ending: &str) -> String {
    gear_addon_live::job::frame_path(&format!("f.######.{ending}"), frame)
}

/// A frame in one of the formats every task takes. The engine works in 16-bit floats: nothing is
/// lost. A mask is its first channel alone: the rest of a picture used as a mask stays here.
pub fn write(path: &Path, mut img: Img, mask: bool) -> Result<(), String> {
    if path.extension().is_some_and(|e| e == "exr") {
        if mask {
            img.rgba.chunks_exact_mut(4).for_each(|p| p.fill(p[0]));
        }
        return encode::write_exr(path, &img);
    }
    let (channels, values) = if mask { (1, img.rgba.chunks_exact(4).map(|p| p[0]).collect()) } else { (4, img.rgba) };
    npy::write_half(path, &Picture { width: img.w as usize, height: img.h as usize, channels, values }).map_err(|e| format!("{}: {e}", path.display()))
}

/// ACEScg to the space a task takes. True when the frame held more light than that space does.
fn to_space(img: &mut Img, space: &str, ocio: Option<&str>) -> Result<bool, String> {
    let over = matches!(space, "srgb" | "rec709") && encode::above_white(img);
    match space {
        "acescg" | "raw" => {}
        "srgb" => encode::encode(img, Encoding::Srgb, ocio)?,
        "rec709" => encode::encode(img, Encoding::Rec709, ocio)?,
        "acescct" => encode::encode(img, Encoding::Acescct, ocio)?,
        "linear-srgb" => matrix(img, &crate::dfilm::color::to_f32(&crate::dfilm::color::inv(&InputSpace::LinearRec709.to_acescg()))),
        name => encode::through_ocio(img, ocio, None, Some(name))?,
    }
    // (a display's values go premultiplied, as the contract says of every picture with an alpha)
    if matches!(space, "srgb" | "rec709") {
        encode::premult(&mut img.rgba);
    }
    Ok(over)
}

/// The space a task gives its pictures in, to ACEScg.
fn from_space(img: &mut Img, space: &str, ocio: Option<&str>) -> Result<(), String> {
    if matches!(space, "srgb" | "rec709") {
        encode::unpremult(&mut img.rgba);
    }
    match space {
        "acescg" | "raw" | "" => Ok(()),
        "srgb" => encode::decode(img, Encoding::Srgb, ocio),
        "rec709" => encode::decode(img, Encoding::Rec709, ocio),
        "acescct" => encode::decode(img, Encoding::Acescct, ocio),
        "linear-srgb" => {
            matrix(img, &crate::dfilm::color::to_f32(&InputSpace::LinearRec709.to_acescg()));
            Ok(())
        }
        name => encode::through_ocio(img, ocio, Some(name), None),
    }
}

fn matrix(img: &mut Img, m: &[[f32; 3]; 3]) {
    for p in img.rgba.chunks_exact_mut(4) {
        let c = crate::dfilm::color::apply_f32(m, [p[0], p[1], p[2]]);
        p[..3].copy_from_slice(&c);
    }
}

/// A file of a result: four channels, what is missing filled in.
pub fn read(path: &Path, mask: bool) -> Result<Img, String> {
    let p = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("npy")) {
        npy::read(path).map_err(|e| format!("{}: {e}", path.display()))?
    } else if mask {
        // its first channel, whatever its name: red where there is one
        let err = |e: String| format!("{}: {e}", path.display());
        let info = adam_exr::info(path).map_err(|e| err(e.to_string()))?;
        let names: Vec<String> = info.parts.first().map(|p| p.channels.iter().map(|c| c.name.clone()).collect()).unwrap_or_default();
        let name = names.iter().find(|n| *n == "R").or(names.first()).ok_or_else(|| err("no channel".into()))?;
        let (planes, _) = adam_exr::read_part_channels(path, 0, &[name.as_str()]).map_err(|e| err(e.to_string()))?;
        let plane = planes.into_iter().next().ok_or_else(|| err("no channel".into()))?;
        Picture { width: plane.width(), height: plane.height(), channels: 1, values: plane.data }
    } else {
        return encode::read_exr(path);
    };
    if p.channels == 0 || p.values.len() != p.width * p.height * p.channels {
        return Err(format!("{}: not a picture", path.display()));
    }
    let mut rgba = Vec::with_capacity(p.width * p.height * 4);
    for v in p.values.chunks_exact(p.channels) {
        rgba.extend(match (mask, v) {
            (true, v) => [v[0].clamp(0.0, 1.0); 4],
            (_, [y]) => [*y, *y, *y, 1.0],
            (_, [y, a]) => [*y, *y, *y, *a],
            (_, [r, g, b]) => [*r, *g, *b, 1.0],
            (_, v) => [v[0], v[1], v[2], v[3]],
        });
    }
    Ok(Img::new(p.width as u32, p.height as u32, rgba))
}

/// The frames of the task's output `port`, written as a result in `out`; what says it.
fn take(spec: &TaskSpec, port: &Port, record: &Record, folder: &Path, out: &Path, id: &str, step: &dyn Fn(usize, usize) -> Result<(), String>) -> Result<JobInfo, String> {
    let media = record.outcome.outputs.get(&port.id).ok_or_else(|| format!("the add-on gave no {}", port.name))?;
    let mask = port.kind == Kind::Mask;
    if !matches!(port.kind, Kind::Picture | Kind::Clip | Kind::Mask) {
        return Err(format!("{} is not a picture: the node cannot show it", port.name));
    }
    let n = media.count().max(1);
    let mut size = None;
    for (k, (_, path)) in media.paths().enumerate() {
        step(k, n)?;
        let mut img = read(&folder.join(path), mask)?;
        if *size.get_or_insert((img.w, img.h)) != (img.w, img.h) {
            return Err("the add-on gave frames of several sizes".into());
        }
        if !mask {
            from_space(&mut img, &media.space, spec.ocio.as_deref())?;
        }
        encode::write_exr(&cache::frame_file(out, k), &img)?;
    }
    let (width, height) = size.ok_or("the add-on gave no frame")?;
    // one picture stands from the range's first frame on
    let first = media.first.unwrap_or(spec.first);
    Ok(JobInfo {
        key: spec.key.clone(),
        job_id: id.into(),
        seed: record.outcome.used.values().find_map(Value::as_i64),
        workflow: format!("{}/{}", record.addon, record.task),
        name: spec.params.spec().map(|t| t.name.clone()).unwrap_or_default(),
        version: record.addon_version.clone(),
        server: record.target.clone(),
        first,
        last: first + n as i32 - 1,
        width,
        height,
        params: json!({"settings": record.settings, "used": record.outcome.used, "range": [spec.first, spec.last], "backend": record.backend, "meta": record.outcome.meta, "times": record.outcome.times}),
        inputs: record.inputs.keys().cloned().collect(),
        started: record.started,
        seconds: record.seconds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &Img, b: &[f32], tolerance: f32) -> bool {
        a.rgba.len() == b.len() && a.rgba.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance)
    }

    #[test]
    fn a_picture_comes_back_from_the_space_it_went_in() {
        let px = [0.18, 0.4, 0.05, 1.0, 0.1, 0.05, 0.02, 0.5];
        for space in ["acescg", "raw", "srgb", "rec709", "linear-srgb"] {
            let mut img = Img::new(2, 1, px.to_vec());
            assert!(!to_space(&mut img, space, None).unwrap());
            assert_eq!(matches!(space, "acescg" | "raw"), img.rgba == px, "{space}");
            from_space(&mut img, space, None).unwrap();
            assert!(close(&img, &px, 2e-3), "{space}: {:?}", img.rgba);
        }
        // light a display does not hold is told
        let mut img = Img::new(1, 1, vec![4.0, 4.0, 4.0, 1.0]);
        assert!(to_space(&mut img, "srgb", None).unwrap());
        assert!(to_space(&mut Img::solid(1, 1, [0.1; 4]), "Studio Log", None).unwrap_err().contains("OCIO"));
    }

    #[test]
    fn a_mask_is_its_first_channel_both_ways() {
        let dir = std::env::temp_dir().join(format!("gc-task-mask-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = || Img::new(2, 1, vec![0.25, 0.9, 0.9, 1.0, 1.0, 0.0, 0.0, 1.0]);
        let npy_file = dir.join("m.npy");
        write(&npy_file, img(), true).unwrap();
        assert_eq!(npy::read(&npy_file).unwrap().values, [0.25, 1.0]);
        let exr = dir.join("m.exr");
        write(&exr, img(), true).unwrap();
        for f in [&npy_file, &exr] {
            assert_eq!(read(f, true).unwrap().rgba, [0.25, 0.25, 0.25, 0.25, 1.0, 1.0, 1.0, 1.0], "{}", f.display());
        }
        assert_eq!(encode::read_exr(&exr).unwrap().rgba, [0.25, 0.25, 0.25, 0.25, 1.0, 1.0, 1.0, 1.0], "nothing else is in the file");
        // a picture of three channels is opaque
        npy::write(&npy_file, &Picture { width: 1, height: 1, channels: 3, values: vec![1.0, 2.0, 3.0] }).unwrap();
        assert_eq!(read(&npy_file, false).unwrap().rgba, [1.0, 2.0, 3.0, 1.0]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
