//! What the engine, the tools, the farm and the window ask of a run of an Add-on Task node: started,
//! stopped, followed, served the frames it needs, waited for. `job` holds it, `task_run` does it.

use super::encode::Img;
use super::{farm_cache_check, job, workflow_nodes_upstream, State, WorkflowStatus};
use crate::{Engine, NodeKind, RGBA};
use adam_core::{tile_grid, TileCoord, TILE};
use std::time::{Duration, Instant};

pub(crate) use super::job::JobHandle;

/// Serving the export: at most this long per call of `workflow_service` (the window stays
/// responsive; the farm loops anyway).
const SERVICE_BUDGET: Duration = Duration::from_millis(400);
/// How long `workflow_service` waits for a run's next frame request before looking elsewhere.
const IDLE_WAIT: Duration = Duration::from_millis(30);
/// How long the run of a deleted node goes on, should the deletion be undone.
const UNDO_WAIT: Duration = Duration::from_secs(10);

impl Engine {
    /// Starts the run of Workflow node `id` (a run under way for this node is cancelled first).
    /// With `workflow_blocking` (the farm), waits for it and returns its outcome.
    pub fn workflow_run(&mut self, id: usize) -> Result<(), String> {
        let node = self.graph.get(id).cloned().ok_or("no node with this id")?;
        let NodeKind::Workflow(wp) = &node.kind else { return Err(format!("{} is not an Add-on Task node", node.name)) };
        let t = wp.task.as_deref().ok_or("choose what the node does in its panel first")?.clone();
        let jobs = crate::addon_programs::jobs_of(&t.addon).ok_or_else(|| format!("the add-on {} is not installed, or is switched off", t.addon))?;
        let (first, last) = self.workflow_range(id).ok_or("no frame to run")?;
        // what is missing is said by the request itself
        let feeds = self.task_feeds(id, &t, first, last);
        let request = t.request(first, last, &feeds)?;
        let key = t.key(first, last, &feeds)?;
        let sources = self.workflow_sources(id).ok_or("an input is not connected")?;
        // by uid: the slot may be reused by another node during a long export
        let inputs = sources.into_iter().filter_map(|(port, src)| Some((port, self.graph.get(src)?.uid))).collect();
        let inputs_digest = self.workflow_inputs_digest(id, first, last).ok_or("an input is not connected")?;
        self.workflow_supersede(node.uid);
        let head = job::RunHead { key: key.clone(), uid: node.uid, node: id, session: self.scene_session, name: node.name.clone(), first, last, inputs_digest };
        let spec = super::task_run::TaskSpec { key, params: t, request, inputs, first, last, jobs, ocio: crate::ocio_node::config_path() };
        self.workflow_started(id, JobHandle::start(head, spec))
    }

    /// A run under way for node `uid` is superseded: cancelled and forgotten at once, so that its
    /// late outcome never covers the new run's.
    fn workflow_supersede(&mut self, uid: u64) {
        let session = self.scene_session;
        self.workflow_jobs.retain(|j| {
            if j.is(session, uid) {
                j.cancel();
            }
            !j.is(session, uid)
        });
        self.workflow_done.remove(&(session, uid));
    }

    fn workflow_started(&mut self, id: usize, j: JobHandle) -> Result<(), String> {
        self.workflow_say(format!("Add-on Task {}: run started (frames {} to {}, key {})", j.name, j.first, j.last, j.key));
        self.workflow_jobs.push(j);
        if self.workflow_blocking {
            return self.workflow_wait(id, &mut |_| {});
        }
        Ok(())
    }

    /// Stops the run of node `id`, if any.
    pub fn workflow_cancel(&mut self, id: usize) {
        let Some(uid) = self.graph.get(id).map(|n| n.uid) else { return };
        for j in self.workflow_jobs.iter().filter(|j| j.is(self.scene_session, uid)) {
            j.cancel();
        }
    }

    /// State of node `id`'s run: under way, or the last one finished in this session.
    pub fn workflow_status(&self, id: usize) -> Option<WorkflowStatus> {
        let uid = self.graph.get(id)?.uid;
        if let Some(j) = self.workflow_jobs.iter().find(|j| j.is(self.scene_session, uid)) {
            let mut s = j.snapshot();
            if j.cancelling() && !s.state.is_final() {
                s.label = "Cancelling".into();
            }
            return Some(s);
        }
        self.workflow_done.get(&(self.scene_session, uid)).cloned()
    }

    /// Every run under way in this scene: (node id, status).
    pub fn workflow_statuses(&self) -> Vec<(usize, String, WorkflowStatus)> {
        self.workflow_jobs.iter().filter(|j| j.session == self.scene_session).map(|j| (j.node, j.name.clone(), j.snapshot())).collect()
    }

    /// Whether a run is going on for scene `session`.
    pub fn workflows_of(&self, session: u64) -> bool {
        self.workflow_jobs.iter().any(|j| j.session == session)
    }

    /// A run is going on (the window repaints to follow it).
    pub fn workflows_busy(&self) -> bool {
        !self.workflow_jobs.is_empty()
    }

    fn workflow_say(&mut self, msg: String) {
        adam_core::session_log::line("workflow", &msg);
        self.workflow_log.push(msg);
        if self.workflow_log.len() > 200 {
            self.workflow_log.remove(0);
        }
    }

    /// Serves this scene's runs: renders the frames they ask for (as many as the time budget
    /// allows), reaps the finished ones. Those of the window's other scenes (`open_sessions`) wait
    /// for their scene to be served. Returns whether anything is still running.
    pub fn workflow_service(&mut self) -> bool {
        if self.workflow_jobs.is_empty() {
            return false;
        }
        // runs whose scene is closed (or replaced by New / Open), or whose node is deleted: nobody
        // would see their result, and they may be paid for. A deletion may be undone: a run waits
        // for that a moment.
        let session = self.scene_session;
        let here: std::collections::HashSet<u64> = self.graph.ids().filter_map(|i| self.graph.get(i).map(|n| n.uid)).collect();
        let open = &self.open_sessions;
        let mut dropped = Vec::new();
        self.workflow_jobs.retain_mut(|j| {
            let why = if j.session != session {
                (!open.contains(&j.session)).then_some("its scene was closed")
            } else if here.contains(&j.uid) {
                j.gone = None;
                None
            } else {
                (j.gone.get_or_insert_with(Instant::now).elapsed() >= UNDO_WAIT).then_some("its node was deleted")
            };
            if let Some(why) = why {
                j.cancel();
                dropped.push(format!("Add-on Task {}: run dropped ({why})", j.name));
            }
            why.is_none()
        });
        for msg in dropped {
            self.workflow_say(msg);
        }
        let t0 = Instant::now();
        let n = self.workflow_jobs.len();
        for k in 0..n {
            if self.workflow_jobs[k].session != session {
                continue;
            }
            // a run exporting asks for the next frame within milliseconds of the last answer:
            // waiting a little gives many frames per repaint; a run busy elsewhere (the server,
            // the uploads) asks nothing, and the window must not wait for it
            let mut exporting = matches!(self.workflow_jobs[k].snapshot().state, State::Exporting);
            loop {
                let remaining = SERVICE_BUDGET.saturating_sub(t0.elapsed());
                if remaining.is_zero() {
                    break;
                }
                let got = if exporting {
                    self.workflow_jobs[k].requests.recv_timeout(remaining.min(IDLE_WAIT)).ok()
                } else {
                    self.workflow_jobs[k].requests.try_recv().ok()
                };
                let Some(req) = got else { break };
                // the frames must all come from the state the run started on: an edit upstream
                // or a range moved since stops the run (never a result of two states under one key)
                let (jnode, jfirst, jlast, jdigest) = {
                    let j = &self.workflow_jobs[k];
                    (j.node, j.first, j.last, j.inputs_digest)
                };
                let r = if self.workflow_inputs_digest(jnode, jfirst, jlast) != Some(jdigest) {
                    Err("the input changed while its frames were being exported (a node upstream edited, a plate rendered again, or the range moved): run again".to_string())
                } else {
                    self.workflow_export_uid(req.node, req.frame)
                };
                let _ = req.reply.send(r);
                exporting = true;
            }
        }
        // finished runs: their outcome kept for the node, the graph told
        let mut done = Vec::new();
        for (k, j) in self.workflow_jobs.iter().enumerate() {
            if j.session == session && j.finished() {
                done.push(k);
            }
        }
        for k in done.into_iter().rev() {
            let j = self.workflow_jobs.remove(k);
            let s = j.snapshot();
            let msg = match &s.state {
                State::Done => format!("Add-on Task {}: {} (result {})", j.name, s.label, j.key),
                State::Cancelled => format!("Add-on Task {}: cancelled", j.name),
                State::Failed(e) => format!("Add-on Task {}: failed: {e}", j.name),
                _ => format!("Add-on Task {}: {}", j.name, s.label),
            };
            self.workflow_say(msg);
            let done = s.state == State::Done;
            self.workflow_done.insert((session, j.uid), s);
            if done {
                // frames of a previous result under the same key must not be served any more
                self.workflow_retire_sources(&j.key);
            }
            // the node serves its result from now on
            self.workflow_refresh();
            self.graph.rehash(&self.sources);
        }
        !self.workflow_jobs.is_empty()
    }

    /// The run under way of the node with uid `uid` (the node's issues).
    pub(crate) fn workflow_running(&self, uid: u64) -> Option<WorkflowStatus> {
        self.workflow_jobs.iter().find(|j| j.is(self.scene_session, uid)).map(|j| j.snapshot())
    }

    /// Waits for node `id`'s run, serving it meanwhile (the farm, headless agents); `progress`
    /// is called at each change of step.
    pub fn workflow_wait(&mut self, id: usize, progress: &mut dyn FnMut(&WorkflowStatus)) -> Result<(), String> {
        let uid = self.graph.get(id).map(|n| n.uid).ok_or("no node with this id")?;
        let mut last_label = String::new();
        loop {
            self.workflow_service();
            if let Some(j) = self.workflow_jobs.iter().find(|j| j.is(self.scene_session, uid)) {
                let s = j.snapshot();
                if s.label != last_label {
                    last_label = s.label.clone();
                    progress(&s);
                }
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            return match self.workflow_done.get(&(self.scene_session, uid)).map(|s| s.state.clone()) {
                Some(State::Done) => Ok(()),
                Some(State::Failed(e)) => Err(e),
                Some(State::Cancelled) => Err("cancelled".into()),
                _ => Err("the run ended without a result".into()),
            };
        }
    }

    /// The farm: runs, and waits for, every Workflow node upstream of `root` whose result is
    /// not on disk. Errors name the node. A result is made only into a shared cache
    /// (`farm_cache_check`): on a cache local to the render node, the chunks of one shot would
    /// each run the whole job, with a different seed each, and render results nobody approved.
    pub fn workflow_prepare_upstream(&mut self, root: usize, progress: &mut dyn FnMut(&str, &WorkflowStatus)) -> Result<Vec<usize>, String> {
        // the farthest upstream first: a Workflow feeding another needs its result first
        let order = workflow_nodes_upstream(&self.graph, root);
        let mut ran = Vec::new();
        for id in order {
            self.workflow_refresh();
            if self.graph.workflow_ready.get(&id).is_some_and(|s| s.info.is_some()) {
                continue;
            }
            let name = self.graph.get(id).map(|n| n.name.clone()).unwrap_or_default();
            farm_cache_check(std::env::var("GEAR_COMP_CACHE").ok().as_deref()).map_err(|e| format!("{name}: {e}"))?;
            let was_blocking = self.workflow_blocking;
            self.workflow_blocking = false;
            let r = self.workflow_run(id);
            self.workflow_blocking = was_blocking;
            r.map_err(|e| format!("{name}: {e}"))?;
            self.workflow_wait(id, &mut |s| progress(&name, s)).map_err(|e| format!("{name}: {e}"))?;
            ran.push(id);
        }
        Ok(ran)
    }

    /// `workflow_export` of the node with uid `uid`: an error when it was deleted meanwhile.
    pub fn workflow_export_uid(&mut self, uid: u64, frame: i32) -> Result<Img, String> {
        let n = self.graph.ids().find(|&i| self.graph.get(i).is_some_and(|n| n.uid == uid)).ok_or("the input node was removed")?;
        self.workflow_export(n, frame)
    }

    /// One frame of node `n`, rendered exactly at full resolution (as a Write does), rows from
    /// the top. The current frame and mode are restored after.
    pub fn workflow_export(&mut self, n: usize, frame: i32) -> Result<Img, String> {
        if self.graph.get(n).is_none() {
            return Err("the input node was removed".into());
        }
        let keep_frame = self.graph.frame;
        let keep_exact = self.exact;
        // a setting changed by hand since the last repaint gets its key now (auto-key), before
        // the curves are applied at another frame
        self.graph.apply_anim(keep_frame as f32);
        if frame != keep_frame {
            self.set_frame(frame);
            self.graph.rehash(&self.sources);
        }
        self.exact = true;
        let r = self.prepare_exact(n).map_err(|e| e.to_string()).and_then(|_| self.render_full(n));
        self.unpin_all();
        self.exact = keep_exact;
        if frame != keep_frame {
            self.set_frame(keep_frame);
            self.graph.rehash(&self.sources);
        }
        r
    }

    /// The whole image of node `n` at level 0, in bands of tiles (a band that does not fit in
    /// video memory is redone in halves, down to one tile), as a Write renders it.
    fn render_full(&mut self, n: usize) -> Result<Img, String> {
        let (w, h) = self.graph.size(n, &self.sources);
        if w <= 1 || h <= 1 {
            return Err("empty image (nothing connected?)".into());
        }
        let (gx, gy) = tile_grid(w, h);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let t = TILE as usize;
        let (w, h) = (w as usize, h as usize);
        let mut img = vec![0f32; w * h * 4];
        let mut band = 64;
        let mut next = 0;
        while next < tiles.len() {
            let part = &tiles[next..(next + band).min(tiles.len())];
            self.begin_frame();
            let refs = self.eval(n, RGBA, 0, part);
            self.end_frame();
            let missing = refs.iter().any(|r| r[0] == crate::NONE);
            if missing || self.stats.out_of_memory > 0 {
                self.discard_frame();
                if band == 1 {
                    return Err(format!("tile {:?}: not enough video memory even alone", part[0]));
                }
                band = (band / 2).max(1);
                continue;
            }
            if let Some(f) = self.gpu_failure_since(self.gpu_mark()) {
                return Err(format!("{f}"));
            }
            let data = self.read_tiles_half(&refs);
            for (tc, words) in part.iter().zip(data) {
                if words.is_empty() {
                    continue;
                }
                let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
                for py in 0..(h - y0).min(t) {
                    let row = &mut img[((y0 + py) * w + x0) * 4..((y0 + py) * w + x0 + (w - x0).min(t)) * 4];
                    for (px, p) in row.chunks_exact_mut(4).enumerate() {
                        let i = (py * t + px) * 2;
                        let (rg, ba) = (words[i], words[i + 1]);
                        p[0] = half::f16::from_bits(rg as u16).to_f32();
                        p[1] = half::f16::from_bits((rg >> 16) as u16).to_f32();
                        p[2] = half::f16::from_bits(ba as u16).to_f32();
                        p[3] = half::f16::from_bits((ba >> 16) as u16).to_f32();
                    }
                }
            }
            next += part.len();
        }
        Ok(Img::new(w as u32, h as u32, img))
    }
}

#[cfg(test)]
mod tests {
    use crate::{anim, Graph, NodeKind};

    /// A frame exported at another frame does not lose a setting changed by hand just before:
    /// the auto-key fires first (the sequence `workflow_export` follows).
    #[test]
    fn export_keeps_a_hand_edit_as_a_key() {
        let mut g = Graph::default();
        let c = g.add(
            "Plate",
            NodeKind::Constant(Box::new(crate::ConstantParams { color: [0.2, 0.3, 0.1, 1.0], width: 8, height: 8 })),
            vec![],
            [0.0, 0.0],
        );
        let mut curve = anim::Curve::default();
        curve.set_key(1.0, 0.2);
        curve.set_key(2.0, 0.8);
        g.get_mut(c).unwrap().anim.insert("/kind/Constant/color/0".into(), curve);
        g.frame = 1;
        g.apply_anim(1.0);
        // the user moves the knob at frame 1
        let mut v = anim::node_value(g.get(c).unwrap());
        anim::set_path(&mut v, "/kind/Constant/color/0", 0.4);
        anim::set_node_value(g.get_mut(c).unwrap(), &v);
        // the export: the current frame first (the edit becomes a key), another frame, back
        g.apply_anim(1.0);
        g.apply_anim(2.0);
        g.apply_anim(1.0);
        let red = match &g.get(c).unwrap().kind {
            NodeKind::Constant(cp) => cp.color[0],
            _ => unreachable!(),
        };
        assert!((red - 0.4).abs() < 1e-5, "{red}");
        assert!(g.get(c).unwrap().anim["/kind/Constant/color/0"].keys.iter().any(|k| k.frame == 1.0 && (k.value - 0.4).abs() < 1e-5));
    }
}
