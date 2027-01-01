//! A run of an Add-on Task node, in its own thread (`task_run` does the work). The frames of the
//! inputs are asked one by one of the engine's thread, since the graphics card belongs to it.

use super::encode::Img;
use super::status::{State, WorkflowStatus};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// One frame of one node, asked of the engine's thread. The node by its uid: an id is a slot,
/// reused by a node added after the input was deleted during a long export.
pub(crate) struct ExportRequest {
    pub node: u64,
    pub frame: i32,
    pub reply: mpsc::Sender<Result<Img, String>>,
}

/// Asks the engine's thread for a frame and waits for it, or for the run to be cancelled.
pub(super) fn ask_frame(tx: &mpsc::Sender<ExportRequest>, cancel: &AtomicBool, node: u64, frame: i32) -> Result<Img, String> {
    let (reply_tx, reply_rx) = mpsc::channel();
    tx.send(ExportRequest { node, frame, reply: reply_tx }).map_err(|_| "Gear Comp stopped serving the export".to_string())?;
    loop {
        match reply_rx.recv_timeout(Duration::from_millis(200)) {
            Ok(r) => return r,
            Err(mpsc::RecvTimeoutError::Timeout) if cancel.load(Ordering::SeqCst) => return Err(CANCELLED.into()),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err("Gear Comp stopped serving the export".into()),
        }
    }
}

/// What a run is known by, whatever it runs.
pub(crate) struct RunHead {
    pub key: String,
    pub uid: u64,
    pub node: usize,
    pub session: u64,
    pub name: String,
    pub first: i32,
    pub last: i32,
    pub inputs_digest: [u8; 32],
}

/// A run under way (or just finished), held by the engine.
pub(crate) struct JobHandle {
    pub uid: u64,
    pub node: usize,
    pub name: String,
    pub key: String,
    /// The scene session the run was started on (`Engine::scene_session`): in another scene its
    /// node ids name other nodes, so it is served with its own scene only.
    pub session: u64,
    /// Since when its node is no longer in the scene.
    pub gone: Option<Instant>,
    pub status: Arc<Mutex<WorkflowStatus>>,
    cancel: Arc<AtomicBool>,
    pub requests: mpsc::Receiver<ExportRequest>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// The range and the clips the run started on (`Engine::workflow_service` compares them at
    /// every frame it exports).
    pub first: i32,
    pub last: i32,
    pub inputs_digest: [u8; 32],
}

/// Error value of a cancelled run (never shown: the state says Cancelled).
pub(super) const CANCELLED: &str = "cancelled";

impl JobHandle {
    /// Starts a run on its own thread, which says how it ends.
    pub fn start(head: RunHead, spec: super::task_run::TaskSpec) -> JobHandle {
        let RunHead { key, uid, node, session, name, first, last, inputs_digest } = head;
        let status = Arc::new(Mutex::new(WorkflowStatus {
            state: State::Queued,
            frac: 0.0,
            label: "Starting".into(),
            started: Instant::now(),
            eta_s: None,
            key: key.clone(),
            finished: None,
        }));
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let (st, cc) = (status.clone(), cancel.clone());
        let thread = std::thread::Builder::new()
            .name(format!("workflow {name}"))
            .spawn(move || {
                let t0 = Instant::now();
                let r = super::task_run::run(&spec, &st, &cc, tx);
                let mut s = st.lock().unwrap();
                match r {
                    Ok(note) => {
                        s.state = State::Done;
                        s.frac = 1.0;
                        s.eta_s = None;
                        s.label = format!("Done in {} s{note}", t0.elapsed().as_secs());
                    }
                    Err(e) if e == CANCELLED => {
                        s.state = State::Cancelled;
                        s.label = "Cancelled".into();
                    }
                    Err(e) => {
                        s.label = format!("Failed: {e}");
                        s.state = State::Failed(e);
                    }
                }
                s.finished = Some(Instant::now());
            })
            .expect("thread");
        JobHandle { uid, node, name, key, session, gone: None, status, cancel, requests: rx, thread: Some(thread), first, last, inputs_digest }
    }

    /// The run of node `uid` of scene `session` (a scene open in two tabs has the same uids).
    pub fn is(&self, session: u64, uid: u64) -> bool {
        (self.session, self.uid) == (session, uid)
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    pub fn cancelling(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    pub fn snapshot(&self) -> WorkflowStatus {
        self.status.lock().unwrap().clone()
    }

    pub fn finished(&self) -> bool {
        self.status.lock().unwrap().state.is_final()
    }
}

impl Drop for JobHandle {
    fn drop(&mut self) {
        // the thread stops at its next step, and the add-on's job with it
        self.cancel.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            if self.finished() {
                let _ = t.join();
            }
        }
    }
}
