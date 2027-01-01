//! High-quality subjects of an Auto Cryptomatte node: the objects ticked in its panel get their
//! edges drawn again, by an add-on (edge_task, guided by each object's matte from the analysis, as
//! the Matte node's "Refine edges") or by the edge model of this computer, then are put back
//! into the node's Cryptomatte files (adam_matte::subjects): the analysis says which object, the
//! edges drawn how much. On long hair, a white shoulder against a white wall or strands in the
//! wind, these edges hold where the analysis' own lose them; an add-on takes minutes per object,
//! so it is for the main subjects.
//!
//! In the node's folder, beside `<frame>.exr` (what the node reads):
//! - `<frame>.base.exr`: the analysis as the model made it, kept the first time subjects are put
//!   in, so subjects unticked or drawn again always start from it;
//! - `hq/<subject>.<frame>.exr`: each subject's matte from the add-on, `hq_local/…` from the edge
//!   model of this computer (adam_matte::birefnet, seconds per subject), reused until the frame is
//!   analysed again.

use crate::i18n::{fill, t};
use adam_engine::AICRYPTO_LAYER;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The analysis as the model made it, beside the frame's file.
pub fn base_file(file: &Path) -> PathBuf {
    file.with_extension("base.exr")
}

/// A subject's name as a file name (`/person_1` → `person_1`).
fn safe(subject: &str) -> String {
    subject.trim_start_matches('/').chars().map(|c| if c.is_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect()
}

/// The subjects' mattes drawn by an add-on, by the edge model of this computer: their
/// folders in the node's.
pub const BY_ADDON: &str = "hq";
pub const BY_HERE: &str = "hq_local";

/// A subject's matte for a frame, in the node's folder `dir`, drawn by `by` (`BY_ADDON`,
/// `BY_HERE`).
pub fn hq_file(dir: &Path, by: &str, subject: &str, frame: i32) -> PathBuf {
    dir.join(by).join(format!("{}.{frame}.exr", safe(subject)))
}

/// The files the subjects made for a frame (its base, its subjects' mattes), relative to the
/// node's folder: they travel with the frame's file.
pub fn companions(dir: &Path, frame: i32) -> Vec<String> {
    let mut out = Vec::new();
    if dir.join(format!("{frame}.base.exr")).is_file() {
        out.push(format!("{frame}.base.exr"));
    }
    let tail = format!(".{frame}.exr");
    for by in [BY_ADDON, BY_HERE] {
        if let Ok(rd) = std::fs::read_dir(dir.join(by)) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if n.ends_with(&tail) {
                    out.push(format!("{by}/{n}"));
                }
            }
        }
    }
    out
}

/// The frame analysed again: what the subjects made for it is dropped (it no longer fits).
pub fn forget_frame(file: &Path, frame: i32) {
    if let Some(dir) = file.parent() {
        for rel in companions(dir, frame) {
            let _ = std::fs::remove_file(dir.join(rel));
        }
    }
}

/// What the add-on is asked for.
pub struct Spec {
    /// The Read the node's picture comes from: its path, its frame offset, whether it is a still.
    pub read_path: String,
    pub offset: i32,
    pub still: bool,
    /// The node's folder.
    pub dir: PathBuf,
    /// The frames (timeline numbers, analysed) and the subjects.
    pub frames: Vec<i32>,
    pub subjects: Vec<String>,
    /// Largest side of the mattes drawn (the Cryptomatte's).
    pub long: usize,
}

/// Where the run is (shared with the panel).
#[derive(Clone, Default)]
pub struct Status {
    /// The subject under way: index from 1, count, name.
    pub subject: (usize, usize),
    pub name: String,
    /// The progress on it.
    pub mask: Option<crate::edge_task::Status>,
    /// Things to tell at the end (translated).
    pub notes: Vec<String>,
    /// End: Ok, or the error (stopped included).
    pub done: Option<Result<(), String>>,
}

/// The subjects' edges being drawn by an add-on, one subject after the other, in the background.
pub struct Run {
    pub status: Arc<Mutex<Status>>,
    cancel: Arc<AtomicBool>,
}

impl Run {
    pub fn start(spec: Spec) -> Run {
        let status = Arc::new(Mutex::new(Status::default()));
        let cancel = Arc::new(AtomicBool::new(false));
        let (st, cc) = (status.clone(), cancel.clone());
        std::thread::spawn(move || {
            let r = adam_core::panics::recoverable(|| go(&spec, &st, &cc)).unwrap_or_else(|_| Err(t("The run stopped unexpectedly.").to_string()));
            st.lock().unwrap().done = Some(r);
        });
        Run { status, cancel }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    pub fn snapshot(&self) -> Status {
        self.status.lock().unwrap().clone()
    }
}

/// Each subject's matte at each frame (above one half), from the analysis (its base when kept).
fn guide_mattes(spec: &Spec, subject: &str, frames: &[i32]) -> Result<BTreeMap<i32, (usize, usize, Vec<bool>)>, String> {
    let mut mattes = BTreeMap::new();
    for &f in frames {
        let file = spec.dir.join(format!("{f}.exr"));
        let base = base_file(&file);
        let src = if base.is_file() { base } else { file };
        let (w, h, manifest, planes) = adam_exr::read_cryptomatte(&src, AICRYPTO_LAYER).map_err(|e| format!("{e:#}"))?;
        let ids = adam_matte::subjects::ids_of(&manifest, subject);
        if ids.is_empty() {
            continue;
        }
        let m: Vec<bool> = adam_matte::subjects::coverage(&planes, &ids).into_iter().map(|v| v > 0.5).collect();
        if m.contains(&true) {
            mattes.insert(if spec.still { 0 } else { f - spec.offset }, (w, h, m));
        }
    }
    Ok(mattes)
}

fn go(spec: &Spec, st: &Mutex<Status>, cancel: &AtomicBool) -> Result<(), String> {
    let n = spec.subjects.len();
    let stopped = || Err(t("stopped").to_string());
    for (k, s) in spec.subjects.iter().enumerate() {
        {
            let mut g = st.lock().unwrap();
            g.subject = (k + 1, n);
            g.name = s.clone();
            g.mask = None;
        }
        // its mattes from an earlier run are kept while the frame is not analysed again
        let todo: Vec<i32> = spec.frames.iter().copied().filter(|&f| !hq_file(&spec.dir, BY_ADDON, s, f).is_file()).collect();
        if todo.is_empty() {
            continue;
        }
        let mattes = guide_mattes(spec, s, &todo)?;
        let (Some(&first), Some(&last)) = (mattes.keys().next(), mattes.keys().next_back()) else {
            st.lock().unwrap().notes.push(fill(t("{}: not on the frames analysed"), &[s]));
            continue;
        };
        if cancel.load(Ordering::SeqCst) {
            return stopped();
        }
        let guide = Arc::new(crate::edge_task::Guide::new(mattes, spec.long));
        let job = crate::edge_task::Job::start(crate::edge_task::Spec {
            path: spec.read_path.clone(),
            first,
            last,
            still: spec.still,
            guide: guide.clone(),
        });
        let store = || -> Result<(), String> {
            for (f, w, h, m) in std::mem::take(&mut *guide.out.lock().unwrap()) {
                let tf = if spec.still { spec.frames[0] } else { f + spec.offset };
                let path = hq_file(&spec.dir, BY_ADDON, s, tf);
                if let Some(d) = path.parent() {
                    std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
                }
                let rgba: Vec<f32> = m.iter().flat_map(|v| [*v; 4]).collect();
                adam_exr::write_rgba(&path, w, h, &rgba, true).map_err(|e| format!("{e:#}"))?;
            }
            Ok(())
        };
        loop {
            if cancel.load(Ordering::SeqCst) {
                job.cancel();
            }
            store()?;
            let snap = job.snapshot();
            let done = snap.done.clone();
            st.lock().unwrap().mask = Some(snap);
            match done {
                None => std::thread::sleep(Duration::from_millis(400)),
                Some(Ok(_)) => {
                    store()?;
                    let empty = guide.empty.lock().unwrap().len();
                    if empty > 0 {
                        st.lock()
                            .unwrap()
                            .notes
                            .push(fill(t("{}: the model did not see it on {} frame(s), the analysis' edges stay there"), &[s, &empty]));
                    }
                    break;
                }
                Some(Err(e)) => {
                    store()?;
                    return if cancel.load(Ordering::SeqCst) { stopped() } else { Err(crate::i18n::t_dyn(&e).to_string()) };
                }
            }
        }
    }
    Ok(())
}

/// Puts the ticked subjects' mattes into a frame's Cryptomatte `file` (from its base, kept the
/// first time), the objects' colours in their edges made again from the plate (`lin`: width,
/// height, linear rgb) when it has the Cryptomatte's size. Returns how many subjects went in, and
/// what to tell about the objects their mattes veiled (kept as analysed there). Nothing is
/// written while the frame has neither a base nor a subject's matte.
pub fn merge(file: &Path, frame: i32, by: &str, subjects: &[String], lin: Option<(usize, usize, Vec<f32>)>) -> Result<(usize, Vec<String>), String> {
    let dir = file.parent().ok_or_else(|| format!("{}: no folder", file.display()))?;
    let base = base_file(file);
    let mattes: Vec<(&String, PathBuf)> = subjects.iter().map(|s| (s, hq_file(dir, by, s, frame))).filter(|(_, p)| p.is_file()).collect();
    if !base.is_file() {
        if mattes.is_empty() {
            return Ok((0, Vec::new()));
        }
        std::fs::copy(file, &base).map_err(|e| format!("{}: {e}", base.display()))?;
    }
    let (w, h, manifest, mut planes) = adam_exr::read_cryptomatte(&base, AICRYPTO_LAYER).map_err(|e| format!("{e:#}"))?;
    let mut subs = Vec::new();
    let mut names = Vec::new();
    for (s, p) in mattes {
        let ids = adam_matte::subjects::ids_of(&manifest, s);
        if ids.is_empty() {
            continue;
        }
        let (mut a, _) = adam_exr::read_part_channels(&p, 0, &["A"]).map_err(|e| format!("{e:#}"))?;
        let a = a.pop().ok_or_else(|| format!("{}: no alpha", p.display()))?;
        subs.push((ids, adam_matte::subjects::resize(&a.data, a.window.width(), a.window.height(), w, h)));
        names.push(s.clone());
    }
    let rest = manifest.iter().find(|(n, _)| n == adam_matte::crypto::BACKGROUND).map(|(_, i)| *i);
    let veiled = adam_matte::subjects::replace(&mut planes, w, h, &subs, rest);
    let n = subs.len();
    drop(subs);
    // the objects a subject's matte veiled, kept as analysed: by name, for the panel
    let mut kept = Vec::new();
    for (s, ids) in names.iter().zip(&veiled) {
        let mut objects: Vec<String> = ids.iter().filter_map(|id| manifest.iter().find(|(_, i)| i == id).map(|(n, _)| n.clone())).collect();
        objects.sort();
        objects.dedup();
        if !objects.is_empty() {
            kept.push(fill(t("{} veils {}: kept as analysed there (tick it too for its own edges)"), &[s, &objects.join(", ")]));
        }
    }
    let edges = lin.filter(|(lw, lh, _)| (*lw, *lh) == (w, h)).map(|(_, _, lin)| adam_matte::unmix::edge_deltas(&lin, w, h, &planes));
    adam_exr::write_cryptomatte(file, w, h, AICRYPTO_LAYER, &manifest, planes, edges).map_err(|e| format!("{e:#}"))?;
    Ok((n, kept))
}

/// What putting a frame's subjects in gives: how many went in and what to tell, or the error.
pub type Merged = Result<(usize, Vec<String>), String>;

/// A frame's subjects to draw with the edge model of this computer, then put in.
pub struct DrawJob {
    pub file: PathBuf,
    pub frame: i32,
    pub subjects: Vec<String>,
    /// The plate at its own size: display colours (for the model), linear (for the objects'
    /// colours in their edges).
    pub disp: (usize, usize, Vec<f32>),
    pub lin: Option<(usize, usize, Vec<f32>)>,
    pub reply: std::sync::mpsc::Sender<Merged>,
}

/// The edge model of this computer on its own thread: loaded for a run of frames, let go after
/// `KEEP` without one (its memory then given back).
pub struct EdgesWorker {
    tx: std::sync::mpsc::Sender<DrawJob>,
    unloaded: std::sync::mpsc::Receiver<()>,
}

const KEEP: Duration = Duration::from_secs(20);

impl EdgesWorker {
    pub fn spawn(model: PathBuf) -> EdgesWorker {
        let (tx, jobs) = std::sync::mpsc::channel::<DrawJob>();
        let (gone, unloaded) = std::sync::mpsc::channel();
        let _ = std::thread::Builder::new().name("aicrypto-edges".into()).spawn(move || {
            let mut edges: Option<adam_matte::birefnet::Edges> = None;
            loop {
                let j = match jobs.recv_timeout(KEEP) {
                    Ok(j) => j,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        if edges.take().is_some() {
                            let _ = gone.send(());
                        }
                        match jobs.recv() {
                            Ok(j) => j,
                            Err(_) => break,
                        }
                    }
                    Err(_) => break,
                };
                let r = adam_core::panics::recoverable(|| draw(&mut edges, &model, &j)).unwrap_or_else(|_| {
                    edges = None;
                    let _ = gone.send(());
                    Err(t("The edge model stopped unexpectedly.").to_string())
                });
                let _ = j.reply.send(r);
            }
        });
        EdgesWorker { tx, unloaded }
    }

    pub fn send(&self, j: DrawJob) -> bool {
        self.tx.send(j).is_ok()
    }

    /// The model was let go since the last call (its memory given back).
    pub fn unloaded(&self) -> bool {
        self.unloaded.try_recv().is_ok()
    }
}

/// A frame's subjects drawn (those without a matte yet), then put in (`merge`).
fn draw(edges: &mut Option<adam_matte::birefnet::Edges>, model: &Path, j: &DrawJob) -> Merged {
    let dir = j.file.parent().ok_or_else(|| format!("{}: no folder", j.file.display()))?;
    let todo: Vec<&String> = j.subjects.iter().filter(|s| !hq_file(dir, BY_HERE, s, j.frame).is_file()).collect();
    if !todo.is_empty() {
        let base = base_file(&j.file);
        let src = if base.is_file() { base } else { j.file.clone() };
        let (w, h, manifest, planes) = adam_exr::read_cryptomatte(&src, AICRYPTO_LAYER).map_err(|e| format!("{e:#}"))?;
        let (dw, dh, disp) = &j.disp;
        let resized;
        let disp: &[f32] = if (*dw, *dh) == (w, h) {
            disp
        } else {
            resized = adam_matte::image::resize(disp, 3, *dw, *dh, w, h);
            &resized
        };
        if edges.is_none() {
            *edges = Some(adam_matte::birefnet::Edges::load(model).map_err(|e| format!("{e:#}"))?);
        }
        let net = edges.as_mut().expect("loaded");
        for s in todo {
            let ids = adam_matte::subjects::ids_of(&manifest, s);
            if ids.is_empty() {
                continue;
            }
            let analysis = adam_matte::subjects::coverage(&planes, &ids);
            let Some(m) = net.subject(disp, w, h, &analysis).map_err(|e| format!("{e:#}"))? else { continue };
            let path = hq_file(dir, BY_HERE, s, j.frame);
            if let Some(d) = path.parent() {
                std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
            }
            let rgba: Vec<f32> = m.iter().flat_map(|v| [*v; 4]).collect();
            adam_exr::write_rgba(&path, w, h, &rgba, true).map_err(|e| format!("{e:#}"))?;
        }
    }
    merge(&j.file, j.frame, BY_HERE, &j.subjects, j.lin.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subject_files_sit_beside_the_frame_and_go_with_it() {
        let dir = std::env::temp_dir().join(format!("adam_hq_files_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("hq")).unwrap();
        let file = dir.join("12.exr");
        assert_eq!(base_file(&file), dir.join("12.base.exr"));
        assert_eq!(hq_file(&dir, BY_ADDON, "/person_1", 12), dir.join("hq").join("person_1.12.exr"));
        std::fs::create_dir_all(dir.join(BY_HERE)).unwrap();
        for f in ["12.exr", "12.base.exr", "hq/person_1.12.exr", "hq/person_1.112.exr", "hq/moto_1.2.exr", "hq_local/person_1.12.exr"] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let mut c = companions(&dir, 12);
        c.sort();
        assert_eq!(c, vec!["12.base.exr", "hq/person_1.12.exr", "hq_local/person_1.12.exr"]);
        forget_frame(&file, 12);
        assert!(companions(&dir, 12).is_empty());
        assert!(file.is_file() && dir.join("hq/person_1.112.exr").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A subject's matte put into a frame: the file takes it, its base keeps the analysis; with
    /// no subject ticked any more, the frame goes back to the analysis.
    #[test]
    fn merge_puts_the_subject_in_and_back_out() {
        let dir = std::env::temp_dir().join(format!("adam_hq_merge_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("hq")).unwrap();
        let (w, h) = (4, 1);
        let manifest =
            vec![("/person_1".to_string(), adam_exr::crypto_id("/person_1")), ("background".to_string(), adam_exr::crypto_id("background"))];
        let (p, b) = (f32::from_bits(manifest[0].1), f32::from_bits(manifest[1].1));
        let mut planes: Vec<Vec<f32>> = (0..12).map(|_| vec![0.0; w * h]).collect();
        // person, person, background, background
        planes[0] = vec![p, p, b, b];
        planes[1] = vec![1.0; 4];
        let file = dir.join("3.exr");
        adam_exr::write_cryptomatte(&file, w, h, AICRYPTO_LAYER, &manifest, planes, None).unwrap();
        let subjects = vec!["/person_1".to_string()];
        // nothing to put in yet: untouched, no base
        assert_eq!(merge(&file, 3, BY_ADDON, &subjects, None).unwrap().0, 0);
        assert!(!base_file(&file).is_file());
        // the server's matte: the person reaches the third pixel, half of the second
        let a = [1.0f32, 0.5, 0.75, 0.0];
        adam_exr::write_rgba(&hq_file(&dir, BY_ADDON, "/person_1", 3), w, h, &a.iter().flat_map(|v| [*v; 4]).collect::<Vec<_>>(), true).unwrap();
        merge(&file, 3, BY_ADDON, &subjects, None).unwrap();
        assert!(base_file(&file).is_file());
        let (_, _, _, got) = adam_exr::read_cryptomatte(&file, AICRYPTO_LAYER).unwrap();
        let person = adam_matte::subjects::coverage(&got, &[manifest[0].1]);
        let back = adam_matte::subjects::coverage(&got, &[manifest[1].1]);
        for i in 0..4 {
            assert!((person[i] - a[i]).abs() < 1e-3, "pixel {i}: {}", person[i]);
            assert!((person[i] + back[i] - 1.0).abs() < 1e-3, "pixel {i} not whole");
        }
        // no subject ticked any more: back to the analysis
        merge(&file, 3, BY_ADDON, &[], None).unwrap();
        let (_, _, _, got) = adam_exr::read_cryptomatte(&file, AICRYPTO_LAYER).unwrap();
        assert_eq!(adam_matte::subjects::coverage(&got, &[manifest[0].1]), vec![1.0, 1.0, 0.0, 0.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
