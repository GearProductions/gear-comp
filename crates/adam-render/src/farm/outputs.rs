//! Write selection, frame ranges and output reporting are shared by the farm
//! and the optional path preview. Only the latter knows nothing about an Engine.

use super::{custom_range, frames_for, skips_existing, Job, Options, Report};
use crate::{graph_views, graph_writes, is_video_format, sequence_setting, template_files, write_output_path};
use adam_engine::{Graph, Node, NodeKind};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub(super) fn selected(o: &Options, g: &Graph) -> Result<Vec<usize>, String> {
    let all = graph_writes(g);
    if o.writes.is_empty() {
        return Ok(all.into_iter().filter(|&id| !g.get(id).unwrap().disabled).collect());
    }
    let name = |id| g.get(id).unwrap().name.as_str();
    o.writes
        .iter()
        .map(|want| {
            all.iter().copied().find(|&id| name(id) == want.as_str()).ok_or_else(|| {
                let names: Vec<_> = all.iter().copied().map(name).collect();
                format!("no Write named \"{want}\" (Writes: {})", if names.is_empty() { "none".into() } else { names.join(", ") })
            })
        })
        .collect()
}

#[derive(Default)]
pub(super) struct Plan {
    pub jobs: Vec<Job>,
    pub part: bool,
}

impl Plan {
    pub fn add(&mut self, o: &Options, id: usize, n: &Node, sequence: bool, range: Option<(i32, i32)>) -> Result<(), String> {
        let NodeKind::Write { format, .. } = &n.kind else { return Err(format!("{} is not a Write", n.name)) };
        let frames = frames_for(o, range, sequence)?;
        if o.list_writes {
            return Ok(());
        }
        let video = is_video_format(format);
        let name = &n.name;
        if !o.paths_only && (o.chunk.is_some() || o.frames.is_some()) {
            self.part |= frames_for(&Options { chunk: None, frames: None, ..o.clone() }, range, sequence).is_ok_and(|whole| whole != frames);
        }
        // A clip has one sink. No chunk can take just part of it.
        if video && o.chunk.is_some() {
            let whole = frames_for(&Options { chunk: None, ..o.clone() }, range, sequence).unwrap_or_default();
            if whole != frames {
                return Err(format!(
                    "{name}: a video Write ({format}) writes one clip for all its frames, in order; it cannot be split into chunks. Render its whole range in one task (no --chunk, or one chunk of {} frames)",
                    whole.len()
                ));
            }
        }
        let skip_existing = skips_existing(&n.kind);
        self.jobs.extend(frames.into_iter().map(|frame| Job { write: id, name: name.clone(), frame, video, skip_existing }));
        Ok(())
    }
}

/// A clip is skipped as a whole. A multiview picture needs all its files.
pub(super) struct Files {
    written: HashSet<String>,
    reported: HashSet<usize>,
}

impl Files {
    pub fn new(o: &Options) -> Result<Self, String> {
        let mut written = HashSet::new();
        if let Some(file) = &o.written_list {
            let text = std::fs::read_to_string(file).map_err(|e| format!("--written-list {}: {e}", file.display()))?;
            written.extend(text.lines().map(str::trim).filter(|l| !l.is_empty()).map(adam_core::platform::path_key));
        }
        Ok(Self { written, reported: HashSet::new() })
    }

    pub fn skip(&self, o: &Options, job: &Job, outs: &[PathBuf], open: bool) -> bool {
        let resumed = !self.written.is_empty() && outs.iter().all(|p| self.written.contains(&adam_core::platform::path_key(&p.to_string_lossy())));
        (o.skip_existing || job.skip_existing || resumed) && !open && outs.iter().all(|p| std::fs::metadata(p).is_ok_and(|m| m.len() > 0))
    }

    pub fn report(&mut self, rep: &Report, job: &Job, outs: &[PathBuf], skip: bool) {
        if !job.video || self.reported.insert(job.write) {
            let (event, label) = if skip { ("skipped", "Skipped") } else { ("would_render", "Would render") };
            for out in outs {
                let path = out.to_string_lossy();
                rep.emit(event, format!("{label}: {path}"), serde_json::json!({ "write": job.name, "frame": job.frame, "path": path }));
            }
        }
    }
}

/// The graph has already been read and the requested views and Writes checked.
/// Reject the whole request before emitting any paths if one depends on media.
pub(super) fn preview(o: &Options, rep: &Report, graph: &Graph, scene: &Path) -> Result<(), String> {
    // As when the scene is opened: the machine it is on is trusted, even under another --scene-name.
    adam_engine::paths::set_scene_files(&[std::path::absolute(scene).unwrap_or_else(|_| scene.to_path_buf()).to_string_lossy()]);
    let scene = o.scene_name.as_deref().unwrap_or(scene);
    let absolute = std::path::absolute(scene).unwrap_or_else(|_| scene.to_path_buf());
    let name = absolute.to_string_lossy();
    let mut plan = Plan::default();
    let mut templates = HashMap::new();
    for id in selected(o, graph)? {
        let n = graph.get(id).unwrap();
        let NodeKind::Write { path, format, extra, proj_id, cam_id, range, .. } = &n.kind else { unreachable!() };
        let needs = |what: &str| format!("{}: {what} depends on the opened scene. Omit --paths-only for a full dry run.", n.name);
        if path.contains("{proj}") || path.contains("{cam}") {
            return Err(needs("a project or camera tag"));
        }
        let seq = sequence_setting(*range).ok_or_else(|| needs("automatic sequence detection"))?;
        let span = custom_range(&n.kind).or(graph.in_out);
        if span.is_none() && o.frames.is_none() && (o.chunk.is_none() || is_video_format(format)) {
            return Err(needs("the default frame range"));
        }
        plan.add(o, id, n, seq, span)?;
        let template = write_output_path(path, format, None, &name, extra, *proj_id, *cam_id, seq);
        templates.insert(id, (template, format));
    }
    if plan.jobs.is_empty() {
        return Err("nothing to render (no enabled Write in the scene, or no frame in the chunk)".into());
    }
    let views = graph_views(graph, o.views.as_deref());
    let mut files = Files::new(o)?;
    rep.info("Output paths only. The renderer did not check input media or a graphics device.");
    rep.info(&format!("{} frame(s) to render", plan.jobs.len()));
    for job in &plan.jobs {
        let (template, format) = &templates[&job.write];
        let outs = template_files(template, format, job.frame, &views);
        let skip = files.skip(o, job, &outs, false);
        files.report(rep, job, &outs, skip);
    }
    Ok(())
}
