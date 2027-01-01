//! A single completed still can leave the engine while the next frame is computed.
//! The caller opts in for independent frames. Only the main thread touches the engine,
//! its GPU or the report. The scope also joins the writer if the render unwinds.

use super::{Job, Options, Report, EXIT_RENDER};
use crate::{OutputSink, RenderStats, RenderTask};
use std::path::PathBuf;
use std::thread::{Builder, Scope, ScopedJoinHandle};

struct Pending<'s> {
    index: usize,
    prepare_s: f64,
    key: String,
    handle: ScopedJoinHandle<'s, anyhow::Result<RenderStats>>,
}

pub(super) struct Writer<'s, 'env> {
    scope: &'s Scope<'s, 'env>,
    pending: Option<Pending<'s>>,
}

pub(super) fn allowed(o: &Options, hooks: bool, timed: bool) -> bool {
    o.overlap_output && !o.dry_run && !hooks && !timed && o.stop_files.is_empty() && !adam_engine::dispatch_log::on()
}

// A hint, never a reservation. Leave space for the current colour conversion,
// packed and compressed output, the next float image, input planes and staging.
// If the machine is tight, go through the ordinary serial path for this frame.
fn room(available: Option<u64>, rgba_bytes: u64) -> bool {
    let budget = rgba_bytes.saturating_mul(8).saturating_add(256 << 20);
    available.is_none_or(|a| a >= budget)
}

pub(super) fn fits(task: &RenderTask) -> bool {
    let bytes = u64::from(task.w) * u64::from(task.h);
    let views = task.done.len().max(1) as u64;
    room(adam_core::platform::allocation_headroom(), bytes.saturating_mul(16).saturating_mul(views))
}

impl<'s, 'env> Writer<'s, 'env> {
    pub(super) fn new(scope: &'s Scope<'s, 'env>) -> Self {
        Self { scope, pending: None }
    }

    pub(super) fn active(&self) -> bool {
        self.pending.is_some()
    }

    /// Check the previous publication before another skip/resume decision for the same file.
    pub(super) fn barrier(&self, files: &[PathBuf]) -> bool {
        self.pending.as_ref().is_some_and(|p| p.handle.is_finished() || files.iter().any(|f| adam_core::platform::path_key(&f.to_string_lossy()) == p.key))
    }

    pub(super) fn submit(&mut self, index: usize, file: &std::path::Path, task: RenderTask, config: Option<String>) -> std::io::Result<()> {
        debug_assert!(!self.active() && !task.is_video());
        let prepare_s = task.prepare_s;
        let key = adam_core::platform::path_key(&file.to_string_lossy());
        let handle = Builder::new().name("adam-write".into()).spawn_scoped(self.scope, move || task.finish_output(config.as_deref(), &mut OutputSink::new()))?;
        self.pending = Some(Pending { index, prepare_s, key, handle });
        Ok(())
    }

    pub(super) fn error(&mut self, jobs: &[Job], rep: &mut Report, message: &str) -> i32 {
        self.finish(jobs, rep).err().unwrap_or_else(|| rep.error(message, EXIT_RENDER))
    }

    /// No later frame may publish or report completion until this succeeds.
    pub(super) fn finish(&mut self, jobs: &[Job], rep: &mut Report) -> Result<(), i32> {
        let Some(p) = self.pending.take() else { return Ok(()) };
        let job = &jobs[p.index];
        let stats = p.handle.join().unwrap_or_else(|_| Err(anyhow::anyhow!("output worker panicked"))).map_err(|e| {
            rep.error(&format!("{} frame {}: {e:#}", job.name, job.frame), EXIT_RENDER)
        })?;
        rep.rendered(job, &stats, p.prepare_s);
        rep.progress((p.index + 1) as f64 / jobs.len() as f64);
        rep.completed(job, p.index + 1, jobs.len());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fall_back_to_serial_on_a_busy_host() {
        let image = 4096 * 1716 * 16;
        assert!(room(None, image));
        assert!(room(Some(2 << 30), image));
        assert!(!room(Some(512 << 20), image));
        assert!(!room(Some(1 << 30), u64::MAX));
    }

    #[test]
    fn only_an_independent_untimed_sequence_can_opt_in() {
        let mut o = Options::default();
        assert!(!allowed(&o, false, false));
        o.overlap_output = true;
        assert_eq!(allowed(&o, false, false), !adam_engine::dispatch_log::on());
        assert!(!allowed(&o, true, false));
        assert!(!allowed(&o, false, true));
        o.dry_run = true;
        assert!(!allowed(&o, false, false));
        o.dry_run = false;
        o.stop_files.push("cancel".into());
        assert!(!allowed(&o, false, false));
    }
}
