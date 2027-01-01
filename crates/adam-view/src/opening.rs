//! Loading screen: opening a scene (menu, recent scenes), loading a large
//! file, preparing a folder tree (Alt+A). One step per frame, with a progress bar
//! and what is in progress (without it, Gear Comp seems frozen while layers decode). For a
//! scene, the graph is only installed once its files are open.

use crate::i18n::{fill, t};
use adam_engine::{Graph, NodeKind};
use eframe::egui;
use std::path::{Path, PathBuf};

pub struct OpenJob {
    /// Screen title ("Opening …", "Loading …").
    title: String,
    /// Scene to install (opening), otherwise plain layer loading.
    scene: Option<(PathBuf, Graph)>,
    /// The scene's graph comes from a backup, not from its file (backup.rs).
    restore: Option<crate::backup::Restore>,
    reads: Vec<String>,
    n_reads: usize,
    preload: Vec<usize>,
    n_preload: usize,
    /// Bytes decoded in advance so far (budget: `preload_fits`).
    preloaded: u64,
    /// Source being decoded and its layers (for progress).
    current: Option<(std::sync::Arc<adam_engine::Source>, Vec<usize>)>,
    loader: Option<std::thread::JoinHandle<()>>,
    step: u8,
    label: String,
    progress: f32,
    errors: Vec<String>,
    /// Message shown at the end.
    done_msg: Option<String>,
    /// Screen background: Gear Comp's interface as it was at the request (capture: nothing
    /// is recomputed during decoding), as it was under the loading card. `shot`:
    /// capture requested; `waited`: frames spent waiting for it.
    backdrop: Option<egui::TextureHandle>,
    shot: bool,
    waited: u32,
    /// When the capture was asked for: waited for a while (a capture of a big window takes some
    /// frames to come back from the card), not a number of frames.
    asked: Option<std::time::Instant>,
    /// Caching after a change of displayed node: the card on the viewer, showing only after a
    /// second.
    compact: bool,
    /// Start of the job: the compact card shows only after a second (a quick caching
    /// leaves the interface as it was, without a flash).
    since: std::time::Instant,
}

/// A capture of the interface requested at the end of the frame that loaded new files, for the
/// loading screen that starts at the next frame (before the interface is drawn again).
static SHOT_AHEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// End of a normal frame that added sources: the interface as it is now is captured, to show
/// behind the loading card of those files (instead of a plain grey background).
pub fn shoot_ahead(ctx: &egui::Context) {
    if !SHOT_AHEAD.swap(true, std::sync::atomic::Ordering::SeqCst) {
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
    }
}

impl OpenJob {
    /// Whether the loading screen can show: the capture of the interface is in hand (taken here
    /// when it arrives), or it was waited for long enough. Until then the interface keeps being
    /// drawn as usual (nothing heavy computes while a job is there, see `caching_pending`): a
    /// capture asked for during a frame is taken at the next one, which must still be the
    /// interface, not the loading screen.
    pub fn backdrop_ready(&mut self, ctx: &egui::Context) -> bool {
        if self.backdrop.is_none() {
            let shot = ctx.input(|i| {
                i.events.iter().find_map(|e| match e {
                    egui::Event::Screenshot { image, .. } => Some(image.clone()),
                    _ => None,
                })
            });
            if let Some(img) = shot {
                crate::diag_line(&format!("loading screen: capture after {:.0} ms", self.asked.map_or(0.0, |a| a.elapsed().as_secs_f64() * 1e3)));
                self.backdrop = Some(ctx.load_texture("adam-open-backdrop", (*img).clone(), egui::TextureOptions::LINEAR));
            }
        }
        if self.backdrop.is_some() || self.compact {
            return true;
        }
        if self.asked.is_some_and(|a| a.elapsed().as_secs_f32() > 2.0) {
            crate::diag_line("loading screen: no capture after 2 s");
            return true;
        }
        ctx.request_repaint();
        false
    }

    /// Interface capture requested at the end of a normal frame (the one of the request).
    pub fn request_backdrop(&mut self, ctx: &egui::Context) {
        if !self.shot {
            self.shot = true;
            self.asked = Some(std::time::Instant::now());
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
        }
    }
}

impl OpenJob {
    /// Opening a scene (`restore`: from its backup; an untitled one shows no file name).
    pub fn new(path: PathBuf, graph: Graph, restore: Option<crate::backup::Restore>) -> OpenJob {
        let mut reads: Vec<String> = graph
            .ids()
            .filter_map(|i| match graph.get(i).map(|n| &n.kind) {
                Some(NodeKind::Read { path, .. }) if !path.is_empty() && !adam_engine::is_timeline_read(path) => Some(path.clone()),
                _ => None,
            })
            .collect();
        reads.sort();
        reads.dedup();
        let n_reads = reads.len();
        let name = match &restore {
            Some(r) if r.untitled => t("Untitled").to_string(),
            _ => path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
        };
        OpenJob {
            title: fill(t("Opening {}"), &[&name]),
            scene: Some((path, graph)),
            restore,
            reads,
            n_reads,
            preload: Vec::new(),
            n_preload: 0,
            preloaded: 0,
            current: None,
            loader: None,
            step: 0,
            label: t("Opening files…").into(),
            progress: 0.02,
            errors: Vec::new(),
            done_msg: None,
            backdrop: None,
            shot: false,
            waited: 0,
            asked: None,
            compact: false,
            since: std::time::Instant::now(),
        }
    }

    /// Decoding of the layers the displayed node needs (it changed): small "Caching" card over
    /// `backdrop`, the interface captured just before.
    pub fn caching(sources: Vec<usize>, backdrop: Option<egui::TextureHandle>) -> OpenJob {
        OpenJob { compact: true, shot: true, backdrop, ..OpenJob::preload(t("Caching…").to_string(), sources, None) }
    }

    /// Decoding of the layers the graph needs in these sources (loaded file, Alt+A).
    pub fn preload(title: String, sources: Vec<usize>, done_msg: Option<String>) -> OpenJob {
        let n = sources.len();
        OpenJob {
            title,
            scene: None,
            restore: None,
            reads: Vec::new(),
            n_reads: 0,
            preload: sources,
            n_preload: n,
            preloaded: 0,
            current: None,
            loader: None,
            step: 2,
            label: t("Loading…").into(),
            progress: 0.0,
            errors: Vec::new(),
            done_msg,
            backdrop: None,
            shot: false,
            waited: 0,
            asked: None,
            compact: false,
            since: std::time::Instant::now(),
        }
    }
}

/// The file names of `resolve_reads`' messages (`<path>: sequence not found`, `<path> : <error>`),
/// each once: the status line names the files, the log keeps the paths.
pub(crate) fn missing_names(errors: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    errors
        .iter()
        .map(|e| {
            let path = e.find(": ").map(|i| e[..i].trim_end()).unwrap_or(e.as_str());
            Path::new(path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| path.to_string())
        })
        .filter(|n| seen.insert(n.clone()))
        .collect()
}

/// What to say of the inputs a scene lost on opening because they closed a loop
/// (`Graph::loops_cut`), and the nodes to select: each node once, in the graph's order. None when
/// there was no loop.
pub(crate) fn loop_notice(g: &adam_engine::Graph, cut: &[(usize, usize)]) -> Option<(String, Vec<usize>)> {
    let mut nodes: Vec<usize> = cut.iter().map(|c| c.0).filter(|&n| g.get(n).is_some()).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let names: Vec<String> = nodes.iter().filter_map(|&n| g.get(n).map(|x| x.name.clone())).collect();
    let text = match (cut.len(), names.as_slice()) {
        (_, []) => return None,
        (1, [name]) => fill(t("Loop in the scene: an input of {} was emptied"), &[name]),
        _ => fill(t("Loops in the scene: inputs of {} were emptied"), &[&names.join(", ")]),
    };
    Some((text, nodes))
}

impl crate::App {
    /// A scene just opened from its file: the inputs emptied because they closed a loop are said
    /// after `msg` and their nodes selected, once (the list is taken from the graph).
    pub(crate) fn loop_notice_taken(&mut self, msg: Option<String>) -> Option<String> {
        let cut = std::mem::take(&mut self.engine.graph.loops_cut);
        let Some((note, nodes)) = loop_notice(&self.engine.graph, &cut) else { return msg };
        adam_core::session_log::line("open", &note);
        self.graph_ui.selected = nodes.first().copied();
        self.graph_ui.selection = nodes.into_iter().collect();
        Some(match msg.filter(|m| !m.is_empty()) {
            Some(m) => format!("{m} {note}"),
            None => note,
        })
    }

    /// One step per frame; nothing else is drawn meanwhile.
    pub fn open_frame(&mut self, root: &mut egui::Ui) {
        let ctx = root.ctx().clone();
        let Some(mut j) = self.opening.take() else { return };
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
        if j.backdrop.is_none() {
            let shot = ctx.input(|i| {
                i.events.iter().find_map(|e| match e {
                    egui::Event::Screenshot { image, .. } => Some(image.clone()),
                    _ => None,
                })
            });
            let asked = *j.asked.get_or_insert_with(std::time::Instant::now);
            if let Some(img) = shot {
                crate::diag_line(&format!("loading screen: capture after {:.0} ms, {} frames", asked.elapsed().as_secs_f64() * 1e3, j.waited));
                j.backdrop = Some(ctx.load_texture("adam-open-backdrop", (*img).clone(), egui::TextureOptions::LINEAR));
            } else if j.shot && asked.elapsed().as_secs_f32() < 2.0 {
                // capture not arrived yet: we wait for it before starting
                j.waited += 1;
                ctx.request_repaint();
            } else if j.waited < 1000 {
                crate::diag_line(&format!("loading screen: no capture (asked {}, {} frames)", j.shot, j.waited));
                j.waited = 1000;
            }
        }
        let waiting = j.backdrop.is_none() && j.shot && j.asked.is_some_and(|a| a.elapsed().as_secs_f32() < 2.0);
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(root, |ui| {
            let r = ui.max_rect();
            let p = ui.painter();
            match &j.backdrop {
                Some(bg) => {
                    // the interface as it was, not darkened (Gear charter)
                    p.image(bg.id(), r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                }
                None => {
                    p.rect_filled(r, 0.0, ui.visuals().panel_fill);
                }
            }
            if waiting {
                return;
            }
            if j.compact && j.since.elapsed().as_secs_f32() < 1.0 {
                return;
            }
            // the Gear loading card (charter, 04/11/2026): 480 × 80, one line of text and a thin
            // bar in the accent colour; in the middle of the screen, or of the viewer when caching
            let centre = if j.compact { self.viewer_rect.unwrap_or(r).center() } else { ui.ctx().content_rect().center() };
            let line = if j.compact {
                format!("{}  {}", j.title, fill(t("{} / {} files"), &[&(j.n_preload - j.preload.len()), &j.n_preload]))
            } else if j.label.is_empty() || j.label == j.title || j.label.contains(&j.title) {
                // the step says nothing more than the title: once
                if j.label.len() > j.title.len() { j.label.clone() } else { j.title.clone() }
            } else {
                format!("{}  {}", j.title, j.label)
            };
            let w = 480.0f32.min(r.width() - 40.0);
            let card = egui::Rect::from_center_size(centre, egui::vec2(w, 80.0));
            p.rect_filled(card.expand(1.0), 8.0, egui::Color32::from_black_alpha(120));
            p.rect_filled(card, 8.0, ui.visuals().panel_fill);
            let inner = card.shrink2(egui::vec2(24.0, 14.0));
            ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
                ui.vertical_centered(|ui| {
                    ui.add(egui::Label::new(egui::RichText::new(line).size(15.0)).truncate());
                    ui.add_space(8.0);
                    ui.add(egui::ProgressBar::new(j.progress).desired_width(inner.width()).desired_height(8.0).fill(crate::theme::accent()));
                });
            });
        });
        if waiting {
            self.opening = Some(j);
            return;
        }
        // share of the bar reserved for layer decoding
        let (p0, p1) = if j.scene.is_some() || j.n_reads > 0 { (0.45, 1.0) } else { (0.0, 1.0) };
        match j.step {
            0 => {
                // relative paths of the scene are read from its folder
                if let Some((path, _)) = &j.scene {
                    self.engine.scene_name = path.to_string_lossy().to_string();
                }
                // the Read files, one per frame
                if let Some(path) = j.reads.pop() {
                    let file = Path::new(&path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    j.label = fill(t("Reading {}"), &[&file]);
                    let _ = self.engine.source_for_path(Path::new(&path));
                    let done = j.n_reads - j.reads.len();
                    j.progress = 0.02 + 0.38 * done as f32 / j.n_reads.max(1) as f32;
                } else {
                    j.step = 1;
                    j.label = t("Reading the sequences…").into();
                }
            }
            1 => {
                // the graph in place (sequences: frame lookup)
                if let Some((path, g)) = j.scene.take() {
                    // the backup of the scene being left has done its job (its changes were saved,
                    // or given up at the save question); the one being restored stays
                    self.backup_leave_for(j.restore.as_ref());
                    self.engine.graph = g;
                    self.engine.new_scene_session();
                    j.errors = self.engine.resolve_reads();
                    let last = self.engine.graph.ids().last();
                    if self.engine.graph.viewed().is_none() {
                        self.engine.graph.set_viewed(last);
                    }
                    self.graph_ui.viewed = self.engine.graph.viewed();
                    self.graph_ui.selected = last;
                    self.graph_ui.selection = last.into_iter().collect();
                    self.graph_ui.frame_all();
                    // (the zoom locked, Alt+Z: the scene opens at the same zoom)
                    self.fit_pending = !self.viewer_zoom.lock;
                    self.graph_path = Some(path.clone());
                    self.reset_history();
                    self.scripts.emit("scene_opened", serde_json::json!({"path": path}));
                    // a converted scene (local copy): not saved yet, offered next to its source
                    let converted = self.import_open.take_if(|(local, _)| *local == path).map(|(_, save)| save);
                    self.import_save_as = converted.clone();
                    if let Some(save) = &converted {
                        self.graph_path = None;
                        self.saved_snapshot.clear();
                        let suggested = save.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                        j.done_msg = Some(fill(t("Scene converted. Save it to keep it (suggested name: {})."), &[&suggested]));
                    } else if let Some(r) = j.restore.take() {
                        // restored from a backup: its changes are in no scene file until the user
                        // saves them (the title shows the scene as modified)
                        if r.untitled {
                            self.graph_path = None;
                        } else {
                            self.prefs.push_recent(&path);
                        }
                        self.saved_snapshot.clear();
                        j.done_msg = Some(fill(t("Scene restored from the backup of {}. Save to keep the changes."), &[&r.stamp]));
                    } else {
                        self.prefs.push_recent(&path);
                        // the status line names the files; their full paths and errors go to the log
                        let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                        for e in &j.errors {
                            adam_core::session_log::line("open", e);
                        }
                        let missing = missing_names(&j.errors);
                        j.done_msg = Some(match missing.len() {
                            0 => fill(t("Opened {}"), &[&name]),
                            1 => fill(t("Opened {}. One file is missing: {}"), &[&name, &missing[0]]),
                            n => fill(t("Opened {}. {} files are missing: {}"), &[&name, &n, &missing.join(", ")]),
                        });
                    }
                    // a loop in the file's wires (emptied on reading): said, those nodes selected
                    j.done_msg = self.loop_notice_taken(j.done_msg.take());
                }
                // layers of still images, decoded in advance (otherwise the first frame freezes Gear Comp)
                let src_count = self.engine.sources.len();
                j.preload = self.preload_order(
                    (0..src_count)
                        .filter(|&i| self.engine.graph.ids().any(|n| matches!(self.engine.graph.get(n).map(|x| &x.kind), Some(NodeKind::Read { source, path, .. }) if *source == i && !adam_engine::is_timeline_read(path))))
                        .collect(),
                );
                j.n_preload = j.preload.len();
                j.progress = p0;
                j.step = 2;
            }
            2 => {
                let done_src = j.n_preload - j.preload.len();
                if j.loader.as_ref().is_some_and(|h| !h.is_finished()) {
                    // progress: layers already decoded from the current source
                    if let Some((src, layers)) = &j.current {
                        let ok = layers.iter().filter(|&&l| src.is_loaded(l)).count();
                        let file = Path::new(&src.name).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                        j.label = fill(t("Loading {} — {} / {} layers"), &[&file, &ok, &layers.len()]);
                        let part = (done_src as f32 - 1.0 + ok as f32 / layers.len().max(1) as f32) / j.n_preload.max(1) as f32;
                        j.progress = p0 + (p1 - p0) * part.clamp(0.0, 1.0);
                    }
                    self.opening = Some(j);
                    return;
                }
                if let Some(h) = j.loader.take() {
                    let _ = h.join();
                }
                j.current = None;
                if let Some(i) = j.preload.pop() {
                    let layers = self.engine.preload_layers(i);
                    if layers.is_empty() || layers.iter().all(|&l| self.engine.sources[i].is_loaded(l)) || !self.preload_fits(i, &layers, &mut j.preloaded, !j.compact) {
                        self.opening = Some(j);
                        return;
                    }
                    // the thread holds the source itself: sources opened or replaced meanwhile
                    // (frames still run) cannot pull it from under the load
                    let src = self.engine.sources[i].clone();
                    let todo = layers.clone();
                    j.loader = Some(std::thread::spawn(move || {
                        src.load_layers(&todo);
                        src.build_pyramids(&todo);
                    }));
                    j.current = Some((self.engine.sources[i].clone(), layers));
                } else {
                    if let Some(m) = j.done_msg.take() {
                        self.message = m;
                    }
                    self.known_sources = self.engine.sources.len();
                    // after caching, the image computation is long too: announced
                    if j.compact {
                        self.slow_view = true;
                    }
                    return; // done: `opening` stays empty
                }
            }
            _ => return,
        }
        self.opening = Some(j);
    }

    /// Newly loaded file (drag-and-drop, Read, import): its layers decoded under
    /// the loading screen rather than during the first display, which froze Gear Comp.
    /// Order of the sources decoded in advance (popped from the end): those of the viewed
    /// branch last, so they come first.
    pub fn preload_order(&self, v: Vec<usize>) -> Vec<usize> {
        let g = &self.engine.graph;
        let mut seen = std::collections::HashSet::new();
        let mut stack: Vec<usize> = g.viewed().into_iter().collect();
        let mut used = std::collections::HashSet::new();
        while let Some(n) = stack.pop() {
            if !seen.insert(n) {
                continue;
            }
            let Some(node) = g.get(n) else { continue };
            if let NodeKind::Read { source, .. } = &node.kind {
                used.insert(*source);
            }
            stack.extend(node.inputs.iter().flatten().copied());
        }
        let (mut rest, mine): (Vec<usize>, Vec<usize>) = v.into_iter().partition(|i| !used.contains(i));
        rest.extend(mine);
        rest
    }

    /// Room to decode these layers of source `i` in advance: what is decoded at opening stays
    /// within the RAM cache budget (Preferences) and leaves the machine twice the margin where
    /// Gear Comp starts freeing layers. Beyond it, layers are read when first needed: a big scene
    /// (dozens of multi-layer EXRs) used to fill all the RAM before the first image.
    pub fn preload_fits(&self, i: usize, layers: &[usize], used: &mut u64, budget_too: bool) -> bool {
        let src = &self.engine.sources[i];
        let px = src.width as u64 * src.height as u64;
        // half: 8 bytes a pixel, float: 16; + 1/3 for the reduced levels
        let need: u64 = layers.iter().filter_map(|&l| src.layers.get(l)).map(|l| px * if l.float { 16 } else { 8 } * 4 / 3).sum();
        // (caching of the displayed branch: those layers are needed anyway, only the margin counts)
        let budget = adam_engine::seq::ram_usage().1;
        if budget_too && *used + need > budget {
            return false;
        }
        if let Some([avail, total, commit, _]) = crate::oom::ram_mb() {
            if avail.min(commit).saturating_sub(need >> 20) < 2 * crate::oom::margin_mb(total) {
                return false;
            }
        }
        *used += need;
        true
    }

    pub fn preload_new_sources(&mut self) {
        // never during an opening or loading in progress: the files it opens
        // replaced the scene opening (graph never installed); it updates the
        // count at the end
        if self.opening.is_some() {
            return;
        }
        let n = self.engine.sources.len();
        if n <= self.known_sources {
            self.known_sources = n;
            return;
        }
        let fresh: Vec<usize> = (self.known_sources..n).filter(|&i| { let l = self.engine.preload_layers(i); !l.is_empty() && !l.iter().all(|&x| self.engine.sources[i].is_loaded(x)) }).collect();
        self.known_sources = n;
        // the interface captured at the end of the previous frame (`shoot_ahead`) arrives now
        let shot = SHOT_AHEAD.swap(false, std::sync::atomic::Ordering::SeqCst);
        if let Some(&first) = fresh.first() {
            let file = Path::new(&self.engine.sources[first].name).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            let mut j = OpenJob::preload(fill(t("Loading {}"), &[&file]), fresh, None);
            j.shot = shot;
            if shot {
                j.asked = Some(std::time::Instant::now());
            }
            self.opening = Some(j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::{Graph, NodeKind};

    #[test]
    fn a_scene_opened_with_a_loop_says_which_nodes_lost_an_input() {
        // Dot1 and Dot2 read each other, Blur1 reads itself: wires only a file edited by hand has
        let mut g = Graph::default();
        let a = g.add("Dot1", NodeKind::Dot, vec![None], [0.0, 0.0]);
        let b = g.add("Dot2", NodeKind::Dot, vec![Some(a)], [0.0, 60.0]);
        let own = g.add("Blur1", NodeKind::Blur, vec![None], [200.0, 0.0]);
        g.get_mut(a).unwrap().inputs[0] = Some(b);
        g.get_mut(own).unwrap().inputs[0] = Some(own);
        let back = Graph::from_ron_str(&g.to_ron_string()).unwrap();
        let (text, nodes) = loop_notice(&back, &back.loops_cut).unwrap();
        assert_eq!(nodes.len(), 2);
        assert!(nodes.contains(&own) && (nodes.contains(&a) || nodes.contains(&b)));
        assert!(text.contains("Blur1") && (text.contains("Dot1") || text.contains("Dot2")), "{text}");
        // one input: the node named alone
        let (one, sel) = loop_notice(&back, &[(own, 0)]).unwrap();
        // the node named alone (in either language: another test switches the language meanwhile)
        assert!(one.contains("Blur1") && !one.contains("Dot1") && !one.contains("Dot2"), "{one}");
        assert_eq!(sel, vec![own]);
        // no loop, or a node since gone: nothing said
        assert!(loop_notice(&back, &[]).is_none());
        assert!(loop_notice(&back, &[(99, 0)]).is_none());
        let plain = Graph::from_ron_str(&back.to_ron_string()).unwrap();
        assert!(plain.loops_cut.is_empty());
    }
}
