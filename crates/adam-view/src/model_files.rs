//! The AI models' files: where Gear Comp downloads them from, which files make each model, and
//! the downloads themselves (one per model, in a thread, resumed where an earlier attempt
//! stopped), with the row a panel shows for a model that is not there.
//!
//! The models are neither in the installer nor in git. They come from one repository, Gear's
//! on Hugging Face, whose `models` folder is the one Gear Comp reads: `<address>/<folder>/<file>`
//! lands in `<data folder>/models/<folder>/<file>`. Everything that depends on that repository
//! (its address, the version of the Auto Cryptomatte model, the licence files beside a model) is
//! in the constants and the table below, and nowhere else. The models' file names are the
//! crates' own (`adam_matte`, `adam_track`): a test keeps the table and the crates in agreement,
//! and another one (network, run by hand) checks the table against the repository itself.
//!
//! That repository is public: a download needs no account. Should it refuse a file all the same,
//! the model's row takes the Hugging Face token of an account that can read it
//! (`secrets::hf_token`: the one typed there, or `HF_TOKEN`).

use crate::i18n::{fill, t, t_dyn};
use adam_engine::downloads::{download, secrets, Cancel, Event};
use eframe::egui;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// The `models` folder of Gear's model repository: `<this>/<folder>/<file>`.
pub const MODELS_URL: &str = "https://huggingface.co/gear-productions/gear-comp-models/resolve/main/models";
/// The environment variable that replaces [`MODELS_URL`] (a studio's own copy of that folder).
pub const URL_VAR: &str = "GEAR_COMP_MODELS_URL";
/// The version of the Auto Cryptomatte model Gear publishes (its folder under `models/aicrypto`).
pub const CRYPTO_MODEL: &str = "job32_f075_hd";

/// What a model is for, which is also its folder under `models/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The Matte node's model.
    Matte,
    /// The Auto Cryptomatte's model, with its HD edges.
    Crypto,
    /// The subjects' edge model (the Auto Cryptomatte's high-quality subjects on this computer).
    Edges,
    /// The trackers' learned guide.
    Track,
}

impl Kind {
    fn folder(self) -> &'static str {
        match self {
            Kind::Matte => "matte",
            Kind::Crypto => "aicrypto",
            Kind::Edges => "birefnet",
            Kind::Track => "track",
        }
    }

    /// Only download files for models an add-on can run here.
    fn runs_here(self) -> bool {
        cfg!(windows)
            && match self {
                Kind::Matte => crate::addons_ai::masks_missing().is_none(),
                Kind::Crypto => crate::addons_ai::crypto_missing().is_none(),
                Kind::Edges => crate::addons_ai::edges_missing().is_none(),
                Kind::Track => crate::addons_ai::guide_missing().is_none(),
            }
    }
}

/// One model as it is downloaded: a folder and its files.
#[derive(Debug)]
pub struct Set {
    pub kind: Kind,
    /// The model's folder under its kind's (`small` in `models/matte/small`); empty when the
    /// kind's folder holds the files itself.
    pub name: &'static str,
    /// The licence and notice files the repository keeps beside the model: downloaded first, so
    /// that a model on this computer has its licence with it.
    pub notices: &'static [&'static str],
    /// Files the folder is a model without (the Auto Cryptomatte's HD edges): downloaded first.
    pub extra: &'static [&'static str],
    /// The files that make the folder a model: downloaded last, so that a folder counts as a
    /// model only once everything is there.
    pub files: &'static [&'static str],
}

/// The Matte's and the trackers' models: their licence, and whose they are and what was changed.
const NOTICES: &[&str] = &["LICENSE.txt", "NOTICE.txt"];

/// Every model Gear Comp downloads.
pub static SETS: [Set; 6] = [
    Set { kind: Kind::Matte, name: "base_plus", notices: NOTICES, extra: &[], files: &adam_matte::FILES },
    Set { kind: Kind::Matte, name: "small", notices: NOTICES, extra: &[], files: &adam_matte::FILES },
    Set {
        kind: Kind::Crypto,
        name: CRYPTO_MODEL,
        notices: &["LICENSE", "LISEZMOI.txt"],
        extra: &adam_matte::crypto::HD_FILES,
        files: &adam_matte::crypto::FILES,
    },
    Set { kind: Kind::Edges, name: "", notices: &["LICENCE.txt"], extra: &[], files: &[adam_matte::birefnet::FILE] },
    Set { kind: Kind::Track, name: "tapnextpp_512", notices: NOTICES, extra: &[], files: &adam_track::FILES },
    Set { kind: Kind::Track, name: "tapnextpp_256", notices: NOTICES, extra: &[], files: &adam_track::FILES },
];

/// The model `name` of a kind (the edge model has no name), when Gear Comp downloads it.
pub fn set(kind: Kind, name: &str) -> Option<&'static Set> {
    SETS.iter().find(|s| s.kind == kind && s.name == name)
}

impl Set {
    /// The model's folder under `models/`, with `/`: on this computer and in the repository.
    pub fn folder(&self) -> String {
        match self.name {
            "" => self.kind.folder().to_string(),
            name => format!("{}/{name}", self.kind.folder()),
        }
    }

    /// Where a download puts the model.
    fn dir(&self, data_dir: &Path) -> PathBuf {
        self.folder().split('/').fold(data_dir.join("models"), |d, part| d.join(part))
    }

    /// The files in the order they are downloaded.
    fn order(&self) -> impl Iterator<Item = &'static str> {
        self.notices.iter().chain(self.extra).chain(self.files).copied()
    }

    /// Whether the model is there, by its own crate's lookup (beside the program, then the data
    /// folder).
    pub fn installed(&self, data_dir: &Path) -> bool {
        match self.kind {
            Kind::Matte => adam_matte::find_model(self.name, data_dir).is_some(),
            Kind::Crypto => adam_matte::crypto::find_model(self.name, data_dir).is_some(),
            Kind::Edges => adam_matte::birefnet::find(data_dir).is_some(),
            Kind::Track => adam_track::find_model(self.name, data_dir).is_some(),
        }
    }
}

/// The address the models come from: the variable's value when it holds one, else Gear's.
fn base_from(var: Option<&str>) -> String {
    var.map(|s| s.trim().trim_end_matches('/')).filter(|s| !s.is_empty()).unwrap_or(MODELS_URL).to_string()
}

pub fn base_url() -> String {
    base_from(std::env::var(URL_VAR).ok().as_deref())
}

/// A file's address.
fn file_url(base: &str, set: &Set, file: &str) -> String {
    format!("{}/{}/{file}", base.trim_end_matches('/'), set.folder())
}

/// Why a download ended without the model.
#[derive(Clone, Debug, PartialEq)]
pub enum Failure {
    /// Gear's repository refused the file: it is not public yet. `token`: one was sent with
    /// the request (and cannot read the repository).
    Private { token: bool },
    /// Stopped by the user.
    Cancelled,
    /// Anything else, in the download's own words.
    Other(String),
}

/// What the download's error means here. A refusal (401, 403) by Gear's own repository
/// (`gear`: the address is not a studio's copy) is the repository still being private.
fn failure_of(e: &download::Error, gear: bool, token: bool) -> Failure {
    match e {
        download::Error::Cancelled => Failure::Cancelled,
        download::Error::NeedsToken | download::Error::NeedsLicence | download::Error::Http(401 | 403, _) if gear => Failure::Private { token },
        other => Failure::Other(other.to_string()),
    }
}

/// What to do about a repository that is still private. `field`: the row has a field for the
/// token; without it the token comes from the environment.
fn private_text(token: bool, field: bool) -> &'static str {
    match (token, field) {
        (false, true) => t("Gear's model repository is not public yet: until it is, a download needs the Hugging Face token of an account that can read it. Paste it here."),
        (false, false) => t("Gear's model repository is not public yet: until it is, a download needs the Hugging Face token of an account that can read it. Put it in the HF_TOKEN environment variable, then start Gear Comp again."),
        (true, true) => t("Gear's model repository is not public yet, and your Hugging Face token cannot read it. Paste the token of an account that can."),
        (true, false) => t("Gear's model repository is not public yet, and your Hugging Face token cannot read it. Put the token of an account that can in the HF_TOKEN environment variable, then start Gear Comp again."),
    }
}

/// Whether a token typed in a model's row would be used: the system keeps secrets, and
/// `HF_TOKEN`, which goes first, is not set. Looked at once: neither changes while Gear Comp runs.
fn takes_typed_token() -> bool {
    static TAKES: OnceLock<bool> = OnceLock::new();
    *TAKES.get_or_init(|| std::env::var("HF_TOKEN").map_or(true, |v| v.trim().is_empty()) && secrets::keychain_available())
}

/// A failure as the panels show it.
pub fn failure_text(f: &Failure) -> String {
    match f {
        Failure::Private { token } => private_text(*token, takes_typed_token()).to_string(),
        Failure::Cancelled => t("Download cancelled").to_string(),
        Failure::Other(why) => fill(t("Download failed: {}"), &[&t_dyn(why)]),
    }
}

/// What a panel shows about a model.
#[derive(Clone, Debug, PartialEq)]
pub enum State {
    Ready,
    Missing,
    /// Bytes received and the model's size, when the server gave every file's.
    Downloading {
        done: u64,
        total: Option<u64>,
    },
    Failed(Failure),
}

/// What a download's thread tells the window.
enum Msg {
    /// The model's size, every file together.
    Total(Option<u64>),
    /// A file begins: the bytes of the files before it, and where its progress arrives.
    File {
        before: u64,
        events: mpsc::Receiver<Event>,
    },
    End(Result<(), Failure>),
}

struct Run {
    rx: mpsc::Receiver<Msg>,
    cancel: Cancel,
    /// The file being downloaded: the bytes before it and its progress.
    file: Option<(u64, mpsc::Receiver<Event>)>,
    done: u64,
    total: Option<u64>,
}

/// How long a look at the disk stands for a model's presence.
const LOOK_EVERY: Duration = Duration::from_secs(2);

/// The window's downloads: the ones running and the last failure of each model, by folder.
#[derive(Default)]
pub struct Downloads {
    runs: HashMap<String, Run>,
    failed: HashMap<String, Failure>,
    seen: HashMap<String, (Instant, bool)>,
    /// The Hugging Face token being typed in a model's row (kept nowhere until it is saved).
    typed: String,
    /// Whether the system's keychain holds a token, once looked at.
    kept: Option<bool>,
}

impl Downloads {
    /// Whether the model is on the disk (looked at every two seconds at most, and when a
    /// download ends).
    fn installed(&mut self, set: &Set) -> bool {
        let id = set.folder();
        match self.seen.get(&id) {
            Some((at, there)) if at.elapsed() < LOOK_EVERY => *there,
            _ => {
                let there = set.installed(&adam_core::platform::data_dir());
                self.seen.insert(id, (Instant::now(), there));
                there
            }
        }
    }

    pub fn state(&mut self, set: &Set) -> State {
        let id = set.folder();
        if let Some(r) = self.runs.get(&id) {
            return State::Downloading { done: r.done, total: r.total };
        }
        if self.installed(set) {
            return State::Ready;
        }
        match self.failed.get(&id) {
            Some(f) => State::Failed(f.clone()),
            None => State::Missing,
        }
    }

    /// Starts the model's download into the data folder, unless it runs already or nothing in
    /// this build would run the model.
    pub fn start(&mut self, set: &'static Set) {
        let id = set.folder();
        if self.runs.contains_key(&id) || !set.kind.runs_here() {
            return;
        }
        self.failed.remove(&id);
        let (tx, rx) = mpsc::channel();
        let cancel: Cancel = Arc::new(AtomicBool::new(false));
        let (c, base, dir) = (cancel.clone(), base_url(), set.dir(&adam_core::platform::data_dir()));
        let spawned = std::thread::Builder::new().name("model-download".into()).spawn(move || {
            let end = fetch_set(set, &base, &dir, secrets::hf_token(), &tx, &c);
            let _ = tx.send(Msg::End(end));
        });
        match spawned {
            Ok(_) => {
                self.runs.insert(id, Run { rx, cancel, file: None, done: 0, total: None });
            }
            Err(e) => {
                self.failed.insert(id, Failure::Other(e.to_string()));
            }
        }
    }

    /// Keeps the token typed in the row in the system's keychain and tries the download again.
    fn save_token(&mut self, set: &'static Set) {
        match secrets::store_hf_token(&std::mem::take(&mut self.typed)) {
            Ok(()) => {
                self.kept = None;
                self.start(set);
            }
            Err(e) => {
                self.failed.insert(set.folder(), Failure::Other(e));
            }
        }
    }

    pub fn cancel(&mut self, set: &Set) {
        if let Some(r) = self.runs.get(&set.folder()) {
            r.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Reads the downloads' progress; true while one runs (the window keeps repainting).
    pub fn poll(&mut self) -> bool {
        let mut ended = Vec::new();
        for (id, r) in self.runs.iter_mut() {
            loop {
                match r.rx.try_recv() {
                    Ok(Msg::Total(total)) => r.total = total,
                    Ok(Msg::File { before, events }) => {
                        r.done = before;
                        r.file = Some((before, events));
                    }
                    Ok(Msg::End(end)) => {
                        ended.push((id.clone(), end));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    // the thread ended without a word
                    Err(mpsc::TryRecvError::Disconnected) => {
                        ended.push((id.clone(), Err(Failure::Other("the download stopped".into()))));
                        break;
                    }
                }
            }
            if let Some((before, events)) = &r.file {
                while let Ok(ev) = events.try_recv() {
                    if let Event::Progress { done, .. } = ev {
                        r.done = before + done;
                    }
                }
            }
        }
        for (id, end) in ended {
            self.runs.remove(&id);
            self.seen.remove(&id);
            match end {
                // stopped by the user: the row offers the download again, nothing failed
                Ok(()) | Err(Failure::Cancelled) => {}
                Err(f) => {
                    adam_core::session_log::line("models", &format!("{id}: download failed: {f:?}"));
                    self.failed.insert(id, f);
                }
            }
        }
        !self.runs.is_empty()
    }
}

/// One model's download, file after file. Each file goes through `download::fetch`: a `.part`
/// resumed, checked against the checksum Hugging Face gives, then renamed into place.
fn fetch_set(set: &Set, base: &str, dir: &Path, token: Option<String>, tx: &mpsc::Sender<Msg>, cancel: &Cancel) -> Result<(), Failure> {
    let gear = base == MODELS_URL;
    let files: Vec<(&str, String, PathBuf)> = set.order().map(|f| (f, file_url(base, set, f), dir.join(f))).collect();
    // the token goes to Hugging Face and nowhere else
    let token_for = |url: &str| token.as_deref().filter(|_| download::takes_token(url));
    let fail = |e: download::Error, url: &str| failure_of(&e, gear, token_for(url).is_some());
    // every file's size first, for one progress over the whole model. A server that cannot be
    // reached ends it here; one that refuses or lacks a file is left to the download, which
    // says why.
    let mut sizes: Vec<Option<u64>> = Vec::with_capacity(files.len());
    for (_, url, dest) in &files {
        if cancel.load(Ordering::Relaxed) {
            return Err(Failure::Cancelled);
        }
        if let Some(len) = std::fs::metadata(dest).ok().filter(|m| m.is_file()).map(|m| m.len()) {
            sizes.push(Some(len));
            continue;
        }
        match download::head(url, token_for(url)) {
            Ok(h) if h.status < 400 => sizes.push(h.size),
            Ok(_) => break,
            Err(e) => return Err(fail(e, url)),
        }
    }
    let total = if sizes.len() == files.len() { sizes.iter().copied().sum::<Option<u64>>() } else { None };
    let _ = tx.send(Msg::Total(total));
    let mut before = 0u64;
    for (_, url, dest) in &files {
        let (events, rx) = mpsc::channel();
        let _ = tx.send(Msg::File { before, events: rx });
        let opt = download::Options { token: token_for(url), sha256: None, resume: true };
        download::fetch(url, dest, &opt, &events, cancel).map_err(|e| fail(e, url))?;
        before += std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    }
    Ok(())
}

/// The window's downloads (one set for every panel: a model's download is the same whichever
/// node asked for it).
fn shared() -> MutexGuard<'static, Downloads> {
    static SHARED: OnceLock<Mutex<Downloads>> = OnceLock::new();
    SHARED.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// Reads the downloads' progress, once per frame; true while one runs.
pub fn poll() -> bool {
    shared().poll()
}

pub fn state(set: &Set) -> State {
    shared().state(set)
}

/// Whether a panel offers this model's download now: it is not on this computer, and this
/// build would run it.
pub fn offered(set: &Set) -> bool {
    set.kind.runs_here() && state(set) != State::Ready
}

/// Whether this build can run the model, so that its row has something to offer.
pub fn runs_here(set: &Set) -> bool {
    set.kind.runs_here()
}

/// A model's row in its node's panel: nothing while the model is there (or while nothing in
/// this build would run it: the panel says that itself); else `line` (what its absence means)
/// with the Download button, the download's progress with Cancel, or why it failed with Try
/// again. Returns what it showed.
pub fn row(ui: &mut egui::Ui, set: &'static Set, line: &str) -> State {
    if !set.kind.runs_here() {
        return State::Ready;
    }
    let shown = state(set);
    match &shown {
        State::Ready => {}
        State::Missing => {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(ui.visuals().weak_text_color(), line);
                if ui
                    .button(t("Download"))
                    .on_hover_text(t("From Hugging Face into your data folder, once (your Hugging Face token is used if the page asks for one)."))
                    .clicked()
                {
                    shared().start(set);
                }
            });
        }
        State::Downloading { done, total } => {
            ui.horizontal(|ui| {
                let size = adam_engine::downloads::human_size;
                let (frac, text) = match total.filter(|t| *t > 0) {
                    Some(t) => (*done as f32 / t as f32, format!("{} / {}", size(*done), size(t))),
                    None => (0.0, size(*done)),
                };
                ui.add(egui::ProgressBar::new(frac.clamp(0.0, 1.0)).desired_width(200.0).text(text));
                if ui.button(t("Cancel")).clicked() {
                    shared().cancel(set);
                }
            });
        }
        State::Failed(f) => {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(crate::theme::error(), failure_text(f));
                if ui.button(t("Try again")).clicked() {
                    shared().start(set);
                }
            });
            if matches!(f, Failure::Private { .. }) && takes_typed_token() {
                ui.horizontal(|ui| {
                    let mut d = shared();
                    let field = egui::TextEdit::singleline(&mut d.typed).password(true).hint_text(t("Hugging Face token")).desired_width(200.0);
                    let r = ui.add(field).on_hover_text(t("Kept in the system's keychain, sent to Hugging Face only"));
                    let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let some = !d.typed.trim().is_empty();
                    if (ui.add_enabled(some, egui::Button::new(t("Save and try again"))).clicked() || enter) && some {
                        d.save_token(set);
                    }
                });
            }
        }
    }
    shown
}

/// In the Settings: the Hugging Face token kept by a model's row, and the way to forget it.
/// Nothing while there is none.
pub fn token_setting(ui: &mut egui::Ui) {
    let mut d = shared();
    if !*d.kept.get_or_insert_with(secrets::hf_token_kept) {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.label(t("A Hugging Face token for model downloads is kept in the system's keychain."));
        if crate::guide_ui::button(ui, "Forget the token").clicked() {
            if let Err(e) = secrets::forget_hf_token() {
                adam_core::session_log::line("model", &format!("the Hugging Face token was not removed: {e}"));
            }
            // (still shown when the keychain refused)
            d.kept = None;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The address: Gear's repository, or the variable's when it holds one.
    #[test]
    fn the_address_is_gears_unless_the_variable_gives_one() {
        assert_eq!(base_from(None), MODELS_URL);
        assert_eq!(base_from(Some("  ")), MODELS_URL);
        assert_eq!(base_from(Some(" https://models.example.com/gear/ ")), "https://models.example.com/gear");
        assert!(MODELS_URL.starts_with("https://huggingface.co/") && MODELS_URL.ends_with("/resolve/main/models"));
        // the token is sent there, and only over https
        assert!(download::takes_token(&file_url(MODELS_URL, &SETS[0], "x")));
    }

    /// `<address>/<folder>/<file>`, the folder being the one under `models/` on this computer.
    #[test]
    fn a_files_address_follows_the_models_folder() {
        let url = |kind, name, file| file_url(MODELS_URL, set(kind, name).unwrap(), file);
        assert_eq!(url(Kind::Matte, "small", "encoder.onnx"), format!("{MODELS_URL}/matte/small/encoder.onnx"));
        assert_eq!(url(Kind::Crypto, CRYPTO_MODEL, "text.bin"), format!("{MODELS_URL}/aicrypto/{CRYPTO_MODEL}/text.bin"));
        assert_eq!(url(Kind::Edges, "", adam_matte::birefnet::FILE), format!("{MODELS_URL}/birefnet/{}", adam_matte::birefnet::FILE));
        assert_eq!(url(Kind::Track, "tapnextpp_256", "info.json"), format!("{MODELS_URL}/track/tapnextpp_256/info.json"));
        // a studio's copy, with or without the last slash
        assert_eq!(file_url("https://models.example.com/gear/", &SETS[0], "a"), "https://models.example.com/gear/matte/base_plus/a");
        let data = Path::new("/data");
        assert_eq!(set(Kind::Edges, "").unwrap().dir(data), data.join("models").join("birefnet"));
        assert_eq!(set(Kind::Track, "tapnextpp_512").unwrap().dir(data), data.join("models").join("track").join("tapnextpp_512"));
    }

    /// The table names every model the crates know, with the crates' own files.
    #[test]
    fn the_table_and_the_crates_agree() {
        for (name, _) in adam_matte::MODELS {
            assert_eq!(set(Kind::Matte, name).expect(name).files, adam_matte::FILES);
        }
        for (name, _) in adam_track::MODELS {
            assert_eq!(set(Kind::Track, name).expect(name).files, adam_track::FILES);
        }
        let count = |kind| SETS.iter().filter(|s| s.kind == kind).count();
        assert_eq!((count(Kind::Matte), count(Kind::Track)), (adam_matte::MODELS.len(), adam_track::MODELS.len()));
        let crypto = set(Kind::Crypto, CRYPTO_MODEL).unwrap();
        assert_eq!((crypto.files, crypto.extra), (&adam_matte::crypto::FILES[..], &adam_matte::crypto::HD_FILES[..]));
        assert_eq!(set(Kind::Edges, "").unwrap().files, [adam_matte::birefnet::FILE]);
        // one folder each, no file twice, nothing that could leave the folder
        for (i, s) in SETS.iter().enumerate() {
            assert!(SETS[..i].iter().all(|o| o.folder() != s.folder()), "{}", s.folder());
            let files: Vec<&str> = s.order().collect();
            assert!(!s.files.is_empty());
            for (j, f) in files.iter().enumerate() {
                assert!(!files[..j].contains(f) && !f.is_empty() && !f.contains(['/', '\\']) && !f.contains(".."), "{f}");
            }
        }
    }

    /// Against Gear's repository itself (network, no account, as a user without one): every file
    /// of the table is there, and the smallest model downloads whole into a folder that then
    /// counts as that model. To run after the repository or the table changes:
    /// `cargo test -p adam-view model_files::tests::gears_repository -- --ignored`.
    #[test]
    #[ignore = "network: reads Gear's model repository and downloads its smallest model"]
    fn gears_repository_has_every_file_and_a_model_downloads() {
        let mut sizes = Vec::new();
        for s in &SETS {
            let mut sum = 0u64;
            for f in s.order() {
                let url = file_url(MODELS_URL, s, f);
                let h = download::head(&url, None).unwrap_or_else(|e| panic!("{url}: {e}"));
                assert!(h.status < 400, "{url}: the server answered {}", h.status);
                sum += h.size.unwrap_or_else(|| panic!("{url}: no size"));
            }
            sizes.push((sum, s));
        }
        let (size, small) = *sizes.iter().min_by_key(|(sum, _)| *sum).unwrap();
        let data = std::env::temp_dir().join(format!("adam_model_download_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        let (tx, rx) = mpsc::channel();
        let cancel: Cancel = Arc::new(AtomicBool::new(false));
        let end = fetch_set(small, MODELS_URL, &small.dir(&data), None, &tx, &cancel);
        assert_eq!(end, Ok(()), "{}", small.folder());
        assert!(matches!(rx.try_recv(), Ok(Msg::Total(Some(total))) if total == size), "the size told before the download");
        assert!(small.installed(&data), "{} is not a model after its download", small.folder());
        let on_disk: u64 = small.order().map(|f| std::fs::metadata(small.dir(&data).join(f)).map(|m| m.len()).unwrap_or(0)).sum();
        assert_eq!(on_disk, size);
        let _ = std::fs::remove_dir_all(&data);
    }

    /// A folder counts as a model only once the last file downloaded is there.
    #[test]
    fn a_model_is_there_only_after_its_last_file() {
        let data = std::env::temp_dir().join(format!("adam_model_files_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        for s in &SETS {
            let dir = s.dir(&data);
            std::fs::create_dir_all(&dir).unwrap();
            let files: Vec<&str> = s.order().collect();
            for (i, f) in files.iter().enumerate() {
                assert!(!s.installed(&data), "{} before {f}", s.folder());
                // a file still being received does not count
                std::fs::write(download::part_path(&dir.join(f)), b"x").unwrap();
                assert!(!s.installed(&data), "{} with {f}.part", s.folder());
                std::fs::rename(download::part_path(&dir.join(f)), dir.join(f)).unwrap();
                assert_eq!(s.installed(&data), i + 1 == files.len(), "{} after {f}", s.folder());
            }
        }
        let _ = std::fs::remove_dir_all(&data);
    }

    /// A refusal by Gear's repository is the repository still being private; anything else, and
    /// any answer of a studio's copy, is told in the download's words.
    #[test]
    fn a_refusal_by_gears_repository_is_told_as_such() {
        use download::Error;
        let http = |code| Error::Http(code, "x".into());
        for token in [false, true] {
            assert_eq!(failure_of(&Error::NeedsToken, true, token), Failure::Private { token });
            assert_eq!(failure_of(&Error::NeedsLicence, true, token), Failure::Private { token });
            assert_eq!(failure_of(&http(403), true, token), Failure::Private { token });
            // a studio's copy: its own answer
            assert!(matches!(failure_of(&Error::NeedsToken, false, token), Failure::Other(_)));
            // a file that is not there, a server in trouble
            assert!(matches!(failure_of(&http(404), true, token), Failure::Other(_)));
            assert!(matches!(failure_of(&http(500), true, token), Failure::Other(_)));
            assert_eq!(failure_of(&Error::Cancelled, true, token), Failure::Cancelled);
        }
    }

    /// The four lines about the private repository: where the token goes follows whether the row
    /// has a field for it, and a token that was sent is not asked for again.
    #[test]
    fn the_private_repository_line_says_where_the_token_goes() {
        // (in either language: another test switches the interface to French for a moment)
        let names_field = |s: &str| s.contains("Paste") || s.contains("Collez");
        let names_variable = |s: &str| s.contains("HF_TOKEN");
        let mut lines = Vec::new();
        for token in [false, true] {
            let (with, without) = (private_text(token, true), private_text(token, false));
            assert!(names_field(with) && !names_variable(with), "{with}");
            assert!(names_variable(without) && !names_field(without), "{without}");
            lines.extend([with, without]);
        }
        // four different lines
        for (i, l) in lines.iter().enumerate() {
            assert!(!lines[..i].contains(l), "{l}");
        }
    }

    /// A download that is refused ends as a failure, read by the window, and leaves the model
    /// missing: no thread, the messages as the thread sends them.
    #[test]
    fn the_window_reads_a_downloads_end() {
        let set = &SETS[0];
        let id = set.folder();
        let mut d = Downloads::default();
        let (tx, rx) = mpsc::channel();
        d.runs.insert(id.clone(), Run { rx, cancel: Arc::new(AtomicBool::new(false)), file: None, done: 0, total: None });
        d.seen.insert(id.clone(), (Instant::now(), false));
        let (events, erx) = mpsc::channel();
        tx.send(Msg::Total(Some(1000))).unwrap();
        tx.send(Msg::File { before: 300, events: erx }).unwrap();
        events.send(Event::Progress { done: 200, total: Some(700), rate: 0.0 }).unwrap();
        assert!(d.poll());
        assert_eq!(d.state(set), State::Downloading { done: 500, total: Some(1000) });
        tx.send(Msg::End(Err(Failure::Private { token: false }))).unwrap();
        assert!(!d.poll());
        d.seen.insert(id.clone(), (Instant::now(), false));
        assert_eq!(d.state(set), State::Failed(Failure::Private { token: false }));
        // stopped by the user: nothing failed
        let (tx, rx) = mpsc::channel();
        d.failed.clear();
        d.runs.insert(id.clone(), Run { rx, cancel: Arc::new(AtomicBool::new(false)), file: None, done: 0, total: None });
        d.cancel(set);
        assert!(d.runs[&id].cancel.load(Ordering::Relaxed));
        tx.send(Msg::End(Err(Failure::Cancelled))).unwrap();
        assert!(!d.poll());
        d.seen.insert(id, (Instant::now(), false));
        assert_eq!(d.state(set), State::Missing);
    }
}
