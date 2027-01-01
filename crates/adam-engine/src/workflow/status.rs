//! What a run of an Add-on Task node tells the engine, the window and the tools: where it is and
//! how far. Plain data: the runs themselves are `job`.

use std::time::Instant;

/// Where a run is.
#[derive(Clone, Debug, PartialEq)]
pub enum State {
    Queued,
    Checking,
    Exporting,
    Uploading,
    Running { pass: usize, passes: usize },
    Downloading,
    Writing,
    Done,
    Failed(String),
    Cancelled,
}

impl State {
    pub fn is_final(&self) -> bool {
        matches!(self, State::Done | State::Failed(_) | State::Cancelled)
    }

    /// One word for the tools and the logs.
    pub fn name(&self) -> &'static str {
        match self {
            State::Queued => "queued",
            State::Checking => "checking",
            State::Exporting => "exporting",
            State::Uploading => "uploading",
            State::Running { .. } => "running",
            State::Downloading => "downloading",
            State::Writing => "writing",
            State::Done => "done",
            State::Failed(_) => "failed",
            State::Cancelled => "cancelled",
        }
    }
}

/// What the interface and the tools see of a run.
#[derive(Clone, Debug)]
pub struct WorkflowStatus {
    pub state: State,
    /// 0..1
    pub frac: f32,
    /// The current step, English, with its values (translated by the window).
    pub label: String,
    pub started: Instant,
    pub eta_s: Option<f32>,
    /// The result key the run writes.
    pub key: String,
    pub finished: Option<Instant>,
}

impl WorkflowStatus {
    pub fn progress_percent(&self) -> u32 {
        (self.frac.clamp(0.0, 1.0) * 100.0) as u32
    }
}
