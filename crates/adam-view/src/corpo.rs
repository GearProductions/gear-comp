//! Adam Corpo, workstation side: shared session (see adam-collab).
//! - each tick: apply what comes from the others; restore what we may have
//!   changed in a shot locked by someone else (panel greyed out, but a key or a Ctrl+Z
//!   could touch it); detach from its wires a copy placed in someone else's shot;
//!   send our own changes (by uid);
//! - Studio menu (join, leave, release, publish, users), shot requests, exit.

use crate::i18n::{fill, t};
use adam_collab::*;
use adam_engine::{Engine, StickyNote};
use eframe::egui;
use std::collections::HashMap;

#[derive(Default)]
pub struct Corpo {
    pub client: Option<Client>,
    pub me: String,
    pub master: bool,
    pub scene: String,
    synced: HashMap<u64, WireNode>,
    synced_notes: Vec<StickyNote>,
    pub locks: HashMap<u64, Lock>,
    pub users: Vec<User>,
    /// Requests received: (shot, requester).
    pub requests: Vec<(u64, String)>,
    last_sync: f64,
    /// "Join" window: (address, name, session code).
    pub join_dialog: Option<(String, String, String)>,
    pub quit_dialog: bool,
    pub quit_ok: bool,
    /// The scene was replaced (server welcome): selection to clear.
    pub reset: bool,
}

impl Corpo {
    pub fn active(&self) -> bool {
        self.client.is_some()
    }

    pub fn join(&mut self, addr: &str, user: &str, key: &str, engine: &Engine) -> anyhow::Result<()> {
        let seed: Vec<WireNode> = wire_graph(&engine.graph).into_values().collect();
        let c = Client::connect(addr, user, key, Some(seed), engine.graph.notes.clone())?;
        self.me = user.to_string();
        self.client = Some(c);
        Ok(())
    }

    pub fn leave(&mut self) {
        self.client = None;
        self.synced.clear();
        self.locks.clear();
        self.users.clear();
        self.requests.clear();
    }

    pub fn send(&self, m: ClientMsg) {
        if let Some(c) = &self.client {
            c.send(m);
        }
    }

    /// Waits until what was sent is written to the connection (see `Client::flush`).
    pub fn flush(&self, timeout: std::time::Duration) -> bool {
        self.client.as_ref().is_some_and(|c| c.flush(timeout))
    }

    /// My shots (keys of the shot locks I own).
    pub fn my_shots(&self) -> Vec<u64> {
        self.locks.values().filter(|l| l.shot && l.owner == self.me).map(|l| l.key).collect()
    }

    fn index(engine: &Engine) -> HashMap<u64, usize> {
        engine.graph.ids().filter_map(|i| engine.graph.get(i).map(|n| (n.uid, i))).collect()
    }

    /// Applies received changes to the local graph (nodes created, replaced, deleted).
    fn apply(engine: &mut Engine, ops: &[Op]) {
        let mut index = Self::index(engine);
        let mut reads = false;
        for op in ops {
            match op {
                Op::Upsert(w) => {
                    // a node that cannot be built (a number that is not finite) is left out
                    let Ok(node) = node_from_wire(w, &HashMap::new()) else {
                        adam_collab::trace(&format!("node {} ({}) ignored: it holds a number that is not finite", w.uid, w.name));
                        continue;
                    };
                    reads |= w.is_read();
                    match index.get(&w.uid) {
                        Some(&i) => {
                            if let Some(n) = engine.graph.get_mut(i) {
                                // a Read keeps its local source if the path has not changed
                                let keep = match (&n.kind, &node.kind) {
                                    (adam_engine::NodeKind::Read { source, path: a, .. },adam_engine::NodeKind::Read { path: b, .. }) if a == b => Some(*source),
                                    _ => None,
                                };
                                *n = node;
                                if let (Some(s), adam_engine::NodeKind::Read { source, .. }) = (keep, &mut n.kind) {
                                    *source = s;
                                }
                            }
                        }
                        None => {
                            let slot = engine.graph.nodes.iter().position(Option::is_none);
                            let i = match slot {
                                Some(i) => {
                                    engine.graph.nodes[i] = Some(node);
                                    i
                                }
                                None => {
                                    engine.graph.nodes.push(Some(node));
                                    engine.graph.nodes.len() - 1
                                }
                            };
                            index.insert(w.uid, i);
                        }
                    }
                }
                Op::Delete(u) => {
                    if let Some(i) = index.remove(u) {
                        engine.graph.remove(i);
                    }
                }
            }
        }
        // inputs, once all nodes are present
        for op in ops {
            if let Op::Upsert(w) = op {
                if let Some(&i) = index.get(&w.uid) {
                    let ins: Vec<Option<usize>> = w.inputs.iter().map(|u| u.and_then(|u| index.get(&u).copied())).collect();
                    if let Some(n) = engine.graph.get_mut(i) {
                        n.inputs = ins;
                        let want = n.kind.input_names().len();
                        n.inputs.resize(want, None);
                    }
                }
            }
        }
        // a wire received while one of mine, not yet refused by the server, closes a loop with it: one of
        // them waits empty here (the walks up the inputs would never end), the server's answer settles it
        engine.graph.cut_loops();
        if reads {
            engine.resolve_reads();
        }
    }

    /// Local nodes locked by someone else: place → owner.
    pub fn locked(&self, engine: &Engine) -> HashMap<usize, String> {
        if !self.active() {
            return HashMap::new();
        }
        let sh = shots(&self.synced);
        engine
            .graph
            .ids()
            .filter_map(|i| {
                let uid = engine.graph.get(i)?.uid;
                blockers(uid, &self.me, &sh, &self.locks).first().map(|l| (i, l.owner.clone()))
            })
            .collect()
    }

    /// Reads whose shot is taken: place → (owner, mine?).
    pub fn shot_tags(&self, engine: &Engine) -> HashMap<usize, (String, bool)> {
        let index = Self::index(engine);
        self.locks.values().filter(|l| l.shot).filter_map(|l| index.get(&l.key).map(|&i| (i, (l.owner.clone(), l.owner == self.me)))).collect()
    }

    pub fn user_online(&self, name: &str) -> bool {
        self.users.iter().any(|u| u.name == name && u.online)
    }

    /// One tick: messages received, lock guarding, sending changes. Returns the messages to
    /// display.
    pub fn tick(&mut self, engine: &mut Engine, now: f64) -> Vec<String> {
        let mut msgs = Vec::new();
        let Some(incoming) = self.client.as_ref().map(|c| c.poll()) else { return msgs };
        for m in incoming {
            match m {
                ServerMsg::Welcome { you, master, scene, nodes, notes, locks, users } => {
                    adam_collab::trace(&format!("welcome {you}: scene {scene}, {} nodes, {} locks, {} users", nodes.len(), locks.len(), users.len()));
                    self.me = you;
                    self.master = master;
                    self.scene = scene.clone();
                    self.synced = nodes.into_iter().map(|w| (w.uid, w)).collect();
                    self.synced_notes = notes.clone();
                    let mut g = graph_from_wire(&self.synced, &notes);
                    g.frame = engine.graph.frame;
                    engine.graph = g;
                    engine.new_scene_session();
                    engine.resolve_reads();
                    self.locks = locks.into_iter().map(|l| (l.key, l)).collect();
                    self.users = users;
                    self.reset = true;
                    msgs.push(fill(t("Studio: connected to {} ({})"), &[&scene, &if self.master { "master" } else { "" }]));
                }
                ServerMsg::Ops { from, ops } => {
                    adam_collab::trace(&format!("received from {from}: {} change(s)", ops.len()));
                    Self::apply(engine, &ops);
                    for op in &ops {
                        match op {
                            Op::Upsert(w) => {
                                self.synced.insert(w.uid, w.clone());
                            }
                            Op::Delete(u) => {
                                self.synced.remove(u);
                            }
                        }
                    }
                    let _ = from;
                }
                ServerMsg::Notes { notes, .. } => {
                    engine.graph.notes = notes.clone();
                    self.synced_notes = notes;
                }
                ServerMsg::Locks { locks } => self.locks = locks.into_iter().map(|l| (l.key, l)).collect(),
                ServerMsg::Users { users } => self.users = users,
                ServerMsg::Request { key, from } => {
                    if !self.requests.contains(&(key, from.clone())) {
                        self.requests.push((key, from));
                    }
                }
                ServerMsg::Notice { text } => msgs.push(fill(t("Studio: {}"), &[&crate::i18n::t_dyn(&text)])),
            }
        }
        if now - self.last_sync < 0.05 {
            return msgs;
        }
        self.last_sync = now;
        // guard: what is locked by someone else goes back to the shared state
        let sh = shots(&self.synced);
        let mut local = wire_graph(&engine.graph);
        let mut restore = Vec::new();
        for (uid, w) in &self.synced {
            if !blockers(*uid, &self.me, &sh, &self.locks).is_empty() && local.get(uid) != Some(w) {
                restore.push(Op::Upsert(w.clone()));
            }
        }
        if !restore.is_empty() {
            Self::apply(engine, &restore);
            msgs.push(t("Studio: this shot is locked by someone else (copy its nodes or ask for the shot)").into());
        }
        // a copy placed in someone else's shot is detached from it
        let index = Self::index(engine);
        for (uid, w) in &local {
            if self.synced.contains_key(uid) {
                continue;
            }
            for (k, inp) in w.inputs.iter().enumerate() {
                if let Some(src) = inp {
                    if !blockers(*src, &self.me, &sh, &self.locks).is_empty() {
                        if let Some(n) = index.get(uid).and_then(|&i| engine.graph.get_mut(i)) {
                            n.inputs[k] = None;
                        }
                    }
                }
            }
        }
        if !restore.is_empty() || local.values().any(|w| !self.synced.contains_key(&w.uid)) {
            local = wire_graph(&engine.graph);
        }
        // sending my changes
        let mut ops = Vec::new();
        for (uid, w) in &local {
            if self.synced.get(uid) != Some(w) {
                ops.push(Op::Upsert(w.clone()));
            }
        }
        for uid in self.synced.keys() {
            if !local.contains_key(uid) && blockers(*uid, &self.me, &sh, &self.locks).is_empty() {
                ops.push(Op::Delete(*uid));
            }
        }
        if !ops.is_empty() {
            for op in &ops {
                match op {
                    Op::Upsert(w) => {
                        self.synced.insert(w.uid, w.clone());
                    }
                    Op::Delete(u) => {
                        self.synced.remove(u);
                    }
                }
            }
            adam_collab::trace(&format!("sent: {} change(s)", ops.len()));
            self.send(ClientMsg::Ops { ops });
        }
        if engine.graph.notes != self.synced_notes {
            self.synced_notes = engine.graph.notes.clone();
            self.send(ClientMsg::Notes { notes: self.synced_notes.clone() });
        }
        msgs
    }
}

impl crate::App {
    /// Studio menu.
    pub fn corpo_menu(&mut self, ui: &mut egui::Ui) {
        if !self.corpo.active() {
            if crate::guide_ui::button(ui, "Join a session…").clicked() {
                self.corpo.join_dialog = Some((std::env::var("GEAR_COMP_SERVER").unwrap_or_default(), default_user(), std::env::var("GEAR_COMP_SERVER_KEY").unwrap_or_default()));
                ui.close();
            }
            return;
        }
        ui.weak(fill(t("Session: {} — you are {}"), &[&self.corpo.scene, &self.corpo.me]));
        ui.separator();
        for u in &self.corpo.users {
            ui.label(format!("{} {}{}", if u.online { "●" } else { "○" }, u.name, if u.master { " (master)" } else { "" }));
        }
        ui.separator();
        let mine = self.corpo.my_shots();
        if ui.add_enabled(!mine.is_empty(), egui::Button::new(fill(t("Release my shots ({})"), &[&mine.len()]))).clicked() {
            self.corpo.send(ClientMsg::ReleaseAll);
            ui.close();
        }
        if crate::guide_ui::button(ui, "Publish a version").clicked() {
            self.corpo.send(ClientMsg::Publish);
            ui.close();
        }
        if crate::guide_ui::button(ui, "Leave the session").clicked() {
            self.corpo.leave();
            self.message = t("Studio: session left").into();
            ui.close();
        }
    }

    /// Panel banner: node locked by someone else (request, take back, force).
    pub fn corpo_banner(&mut self, ui: &mut egui::Ui, owner: &str) {
        let read_uid = self.graph_ui.selected.and_then(|s| {
            let uid = self.engine.graph.get(s)?.uid;
            let sh = shots(&wire_graph(&self.engine.graph));
            shots_of(uid, &sh).into_iter().find(|r| self.corpo.locks.get(r).is_some_and(|l| l.owner == owner))
        });
        egui::Frame::new().fill(egui::Color32::from_rgb(90, 60, 40)).corner_radius(4.0).inner_margin(6.0).show(ui, |ui| {
            ui.label(egui::RichText::new(fill(t("🔒 Shot of {} — read only (you can copy its nodes)"), &[&owner])).color(egui::Color32::WHITE));
            if let Some(key) = read_uid {
                ui.horizontal(|ui| {
                    let online = self.corpo.user_online(owner);
                    if online && crate::guide_ui::button(ui, "Ask for the shot").clicked() {
                        self.corpo.send(ClientMsg::Request { key });
                    }
                    if !online && ui.button(fill(t("Take it back ({} is offline)"), &[&owner])).clicked() {
                        self.corpo.send(ClientMsg::Take { key });
                    }
                    if self.corpo.master && online && crate::guide_ui::button(ui, "Force (master)").clicked() {
                        self.corpo.send(ClientMsg::Force { key });
                    }
                });
            }
        });
        ui.add_space(4.0);
    }

    /// Windows: join, requests received, exit.
    pub fn corpo_dialogs(&mut self, ctx: &egui::Context) {
        if let Some((mut addr, mut user, mut key)) = self.corpo.join_dialog.take() {
            let mut keep = true;
            let mut go = false;
            egui::Window::new(t("Join a studio session")).collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
                crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("Join a studio session"), ui.max_rect());
                egui::Grid::new("join").show(ui, |ui| {
                    crate::guide_ui::label(ui, "server");
                    ui.add(egui::TextEdit::singleline(&mut addr).hint_text("machine:7878"));
                    ui.end_row();
                    crate::guide_ui::label(ui, "name");
                    ui.text_edit_singleline(&mut user);
                    ui.end_row();
                    crate::guide_ui::label(ui, "session code");
                    ui.add(egui::TextEdit::singleline(&mut key).password(true).hint_text("XXXX-XXXX-XXXX"));
                    ui.end_row();
                });
                ui.weak(t("The session code is shown in the server's window: ask the person who started it. The master code gives the master's rights."));
                ui.weak(t("If the server has no scene yet, yours becomes the shared scene."));
                ui.horizontal(|ui| {
                    if crate::guide_ui::button(ui, "Join").clicked() {
                        go = true;
                    }
                    if crate::guide_ui::button(ui, "Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        keep = false;
                    }
                });
            });
            if go {
                match self.corpo.join(&addr, &user, &key, &self.engine) {
                    Ok(()) => self.message = fill(t("Studio: connecting to {}…"), &[&addr]),
                    Err(e) => self.message = fill(t("Studio: {}"), &[&e]),
                }
            } else if keep {
                self.corpo.join_dialog = Some((addr, user, key));
            }
        }
        if let Some((key, from)) = self.corpo.requests.first().cloned() {
            let name = {
                let idx: Vec<usize> = self.engine.graph.ids().collect();
                idx.into_iter().find_map(|i| self.engine.graph.get(i).filter(|n| n.uid == key).map(|n| n.name.clone())).unwrap_or_default()
            };
            egui::Window::new(t("Shot request")).collapsible(false).resizable(false).anchor(egui::Align2::RIGHT_BOTTOM, [-20.0, -20.0]).show(ctx, |ui| {
                crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("Shot request"), ui.max_rect());
                ui.label(fill(t("{} asks for your shot {}"), &[&from, &name]));
                ui.horizontal(|ui| {
                    if crate::guide_ui::button(ui, "Give it").clicked() {
                        self.corpo.send(ClientMsg::Answer { key, to: from.clone(), accept: true });
                        self.corpo.requests.remove(0);
                    }
                    if crate::guide_ui::button(ui, "Keep it").clicked() {
                        self.corpo.send(ClientMsg::Answer { key, to: from.clone(), accept: false });
                        self.corpo.requests.remove(0);
                    }
                });
            });
        }
        // exit: offer to release one's shots
        if ctx.input(|i| i.viewport().close_requested()) && self.corpo.active() && !self.corpo.my_shots().is_empty() && !self.corpo.quit_ok {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.corpo.quit_dialog = true;
        }
        if self.corpo.quit_dialog {
            egui::Window::new(t("Leave Gear Comp")).collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
                crate::guide_ui::mark(ui.ctx(), ui.layer_id(), t("Leave Gear Comp"), ui.max_rect());
                ui.label(fill(t("You still hold {} shot(s). Release them for the team?"), &[&self.corpo.my_shots().len()]));
                ui.horizontal(|ui| {
                    if crate::guide_ui::button(ui, "Release and quit").clicked() {
                        self.corpo.send(ClientMsg::ReleaseAll);
                        // leave once the message is written (not a fixed pause), without waiting for ever
                        self.corpo.flush(std::time::Duration::from_secs(2));
                        self.corpo.quit_ok = true;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                    if crate::guide_ui::button(ui, "Keep and quit").clicked() {
                        self.corpo.quit_ok = true;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                    if crate::guide_ui::button(ui, "Cancel").clicked() {
                        self.corpo.quit_dialog = false;
                    }
                });
            });
        }
    }
}
