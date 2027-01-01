//! Models run by a helper program: the third way a `net` module can run, beside ONNX Runtime
//! in this process (the feature `onnx`) and "not installed".
//!
//! A helper is a program in its own process that has ONNX Runtime and answers the `net`
//! functions one for one (the protocol is `gear_addon::helper`'s: one JSON document per line,
//! the arrays in one file per session). The application says which program serves which
//! model ([`set_helper`]); this crate does not know where the program comes from (an add-on,
//! for Gear Comp).
//!
//! One process per loaded model: it starts when the model loads and ends when the model is
//! dropped, so the graphics card's memory is given back exactly when it is today, a crash loses
//! one model only, and no model waits behind another's call.
//!
//! When the program dies, hangs past a timeout or answers something that is not an answer, the
//! call fails with an error (as a model that fails) and the program is left stopped. The next
//! call starts it again, once, and loads the model again before going on. What the dead process
//! held (a frame's features, a run's points) is gone: a call that names it says so, and the
//! caller computes it again as after any error. Matte memories have a local copy
//! and can be restored transparently between frames.

use anyhow::{anyhow, bail, Result};
use gear_addon::helper::{Buffer, Helper, Options};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

/// The Matte node's model (`net` of the crate's root).
pub const MATTE: &str = "matte.model";
/// The Auto Cryptomatte's model and its HD edges (`crypto::net`).
pub const CRYPTO: &str = "crypto.model";
/// The subjects' edge model (`birefnet::net`).
pub const EDGES: &str = "edges.model";
/// The trackers' learned guide (the `adam-track` crate's `net`).
pub const GUIDE: &str = "tracker.guide";
/// Every model a helper can serve, by the name an application registers it under.
pub const SLOTS: [&str; 4] = [MATTE, CRYPTO, EDGES, GUIDE];

/// How long a helper may stay silent while it loads a model: the first load of a large model
/// on a graphics card takes tens of seconds, a minute on a busy one.
pub const LOAD_TIMEOUT: Duration = Duration::from_secs(300);
/// The same for one call on a frame. The first pass on a card prepares its programs (seconds),
/// and a batch of prompts that fills the card's memory has been seen to take 7 s.
pub const CALL_TIMEOUT: Duration = Duration::from_secs(180);
/// The same for the models that run on the processor (the subjects' edge model: half a minute a
/// subject on a fast machine).
pub const SLOW_CALL_TIMEOUT: Duration = Duration::from_secs(900);

/// A helper program, as the application names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub path: PathBuf,
    /// Arguments for the program (none for a real helper).
    pub args: Vec<String>,
    /// The application's id, told to the helper when it starts.
    pub app: String,
}

impl Program {
    pub fn new(path: impl Into<PathBuf>) -> Program {
        Program { path: path.into(), args: Vec::new(), app: String::new() }
    }
}

fn programs() -> &'static Mutex<HashMap<String, Program>> {
    static PROGRAMS: OnceLock<Mutex<HashMap<String, Program>>> = OnceLock::new();
    PROGRAMS.get_or_init(Default::default)
}

/// The application's door: `program` serves the model `slot` (one of [`SLOTS`]) from now on;
/// None takes it away. A model already loaded keeps the process it has.
pub fn set_helper(slot: &str, program: Option<Program>) {
    let mut all = programs().lock().unwrap_or_else(|p| p.into_inner());
    match program {
        Some(p) => all.insert(slot.to_string(), p),
        None => all.remove(slot),
    };
}

/// The program registered for a model, if any.
pub fn helper(slot: &str) -> Option<Program> {
    programs().lock().unwrap_or_else(|p| p.into_inner()).get(slot).cloned()
}

/// Something the helper keeps for this process (a frame's features, a run's points), named by
/// a number. Dropping it tells the helper to forget it, at the next call (never a call of its
/// own: a drop must not wait behind a long computation).
pub struct Kept {
    epoch: u64,
    handle: u64,
    released: Arc<Mutex<Vec<(u64, u64)>>>,
}

impl Drop for Kept {
    fn drop(&mut self) {
        self.released.lock().unwrap_or_else(|p| p.into_inner()).push((self.epoch, self.handle));
    }
}

/// One scratch file per session. A call and its answer take turns using it.
/// The JSON line hands it over after all writes, so neither end needs a lock.
#[derive(Default)]
pub struct Arrays {
    file: Option<std::fs::File>,
    end: u64,
}

impl Arrays {
    pub(crate) fn begin(&mut self, session: &Path, create: bool) -> Result<()> {
        self.end = 0;
        if self.file.is_none() {
            self.file = Some(std::fs::OpenOptions::new().read(true).write(true).create_new(create).open(session.join("arrays"))?);
        }
        Ok(())
    }

    pub(crate) fn put(&mut self, dtype: &str, shape: &[usize], bytes: &[u8]) -> Result<Value> {
        use std::io::{Seek, SeekFrom, Write};
        let b = Buffer { file: "arrays".into(), dtype: dtype.into(), shape: shape.to_vec() };
        if b.byte_len() != Some(bytes.len()) {
            bail!("unexpected array size in bytes for {dtype} {shape:?}: {}", bytes.len());
        }
        let file = self.file.as_mut().ok_or_else(|| anyhow!("no array file"))?;
        let offset = self.end;
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(bytes)?;
        self.end += bytes.len() as u64;
        Ok(json!({ "offset": offset, "buffer": b }))
    }

    pub(crate) fn take<T: bytemuck::Pod>(&mut self, values: &Value, key: &str, dtype: &str) -> Result<Vec<T>> {
        use std::io::{Read, Seek, SeekFrom};
        let v = &values[key];
        let b: Buffer = serde_json::from_value(v["buffer"].clone()).map_err(|_| anyhow!("no array « {key} »"))?;
        let offset = v["offset"].as_u64().ok_or_else(|| anyhow!("no offset for « {key} »"))?;
        let n = b.byte_len().ok_or_else(|| anyhow!("invalid shape for « {key} »"))?;
        let file = self.file.as_mut().ok_or_else(|| anyhow!("no array file"))?;
        if b.file != "arrays" || b.dtype != dtype || offset.saturating_add(n as u64) > file.metadata()?.len() {
            bail!("invalid array « {key} »");
        }
        let mut data = vec![T::zeroed(); n / size_of::<T>()];
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(bytemuck::cast_slice_mut(&mut data))?;
        Ok(data)
    }
}

static SESSIONS: AtomicU64 = AtomicU64::new(0);

/// One model's helper process, as its `net` sees it.
pub struct Conn {
    program: Program,
    /// "the masks add-on": who to name in an error.
    what: &'static str,
    /// The method that forgets handles (`matte.release`…).
    release: &'static str,
    arrays: Arrays,
    helper: Option<Helper>,
    /// The call that loads the model, made again after a restart.
    load: Option<(String, Value)>,
    /// Counts the processes this model has had: what an older one kept is gone.
    epoch: u64,
    released: Arc<Mutex<Vec<(u64, u64)>>>,
    pub load_timeout: Duration,
    pub call_timeout: Duration,
}

impl Conn {
    /// A connection to `program`; nothing is started before the first call.
    pub fn new(program: Program, what: &'static str, release: &'static str) -> Conn {
        Conn {
            program,
            what,
            release,
            helper: None,
            load: None,
            epoch: 0,
            released: Arc::default(),
            arrays: Arrays::default(),
            load_timeout: LOAD_TIMEOUT,
            call_timeout: CALL_TIMEOUT,
        }
    }

    /// Starts the program and loads the model (`method` with `params`, made again by itself
    /// after a restart). The answer of the load.
    pub fn load(&mut self, method: &str, params: Value) -> Result<Value> {
        self.load = Some((method.to_string(), params));
        self.start()
    }

    fn start(&mut self) -> Result<Value> {
        // the old process, if any, and its session folder go first
        self.arrays = Arrays::default();
        self.helper = None;
        self.epoch += 1;
        self.released.lock().unwrap_or_else(|p| p.into_inner()).clear();
        let session = std::env::temp_dir().join(format!("gear-helper-{}-{}", std::process::id(), SESSIONS.fetch_add(1, Ordering::Relaxed)));
        let options = Options { app: self.program.app.clone(), args: self.program.args.clone(), ..Options::default() };
        let helper = Helper::start_with(&self.program.path, &session, options).map_err(|e| anyhow!("{}: {e}", self.what))?;
        self.arrays.begin(&session, true)?;
        self.helper = Some(helper);
        let Some((method, params)) = self.load.clone() else { return Ok(Value::Null) };
        self.exchange(&method, params, self.load_timeout)
    }

    /// The process's standard error so far (its end), for an error report.
    pub fn stderr(&self) -> String {
        self.helper.as_ref().map(Helper::stderr).unwrap_or_default()
    }

    /// True while the program runs.
    pub fn is_running(&mut self) -> bool {
        self.helper.as_mut().is_some_and(Helper::is_running)
    }

    /// One exchange with the program. After a failure that is not the model's own answer the
    /// program is left stopped.
    fn exchange(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        let Some(helper) = self.helper.as_mut() else { bail!("{}: its program is not running", self.what) };
        match helper.call(method, params, timeout) {
            Ok(v) => Ok(v),
            // the model's own error: the program is still there
            Err(gear_addon::Error::HelperAnswered(why)) => Err(anyhow!("{why}")),
            // dead, stopped after a timeout, or not speaking the protocol: left stopped (its
            // session folder goes with it), the next call starts it again
            Err(e) => {
                self.arrays = Arrays::default();
                self.helper = None;
                Err(anyhow!("{}: {e}", self.what))
            }
        }
    }

    /// One call (`matte.encode`…) with the frame timeout.
    pub fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        self.call_within(method, params, self.call_timeout)
    }

    /// One call; the program is started again first when it is not running (once: a start that
    /// fails is this call's error).
    pub fn call_within(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        if !self.is_running() {
            self.start()?;
        }
        let gone: Vec<u64> = {
            let mut released = self.released.lock().unwrap_or_else(|p| p.into_inner());
            released.drain(..).filter(|(epoch, _)| *epoch == self.epoch).map(|(_, h)| h).collect()
        };
        if !gone.is_empty() {
            self.exchange(self.release, json!({ "handles": gone }), self.call_timeout)?;
        }
        let a = self.exchange(method, params, timeout)?;
        #[cfg(feature = "serve")]
        crate::serve::probe::record(0, Some((method, &a)));
        Ok(a)
    }

    /// Start a new request before writing any arrays into the session file.
    pub fn ready(&mut self) -> Result<()> {
        #[cfg(feature = "serve")]
        crate::serve::probe::begin();
        if !self.is_running() {
            self.start()?;
        }
        self.arrays.end = 0;
        Ok(())
    }

    fn put(&mut self, dtype: &str, shape: &[usize], bytes: &[u8]) -> Result<Value> {
        #[cfg(feature = "serve")]
        crate::serve::probe::record(bytes.len(), None);
        self.arrays.put(dtype, shape, bytes)
    }

    /// An array for the call about to be made, as its description for the params. Call
    /// [`Conn::ready`] first.
    pub fn put_f32(&mut self, shape: &[usize], data: &[f32]) -> Result<Value> {
        self.put("f32", shape, bytemuck::cast_slice(data))
    }

    pub fn put_u8(&mut self, shape: &[usize], data: &[u8]) -> Result<Value> {
        self.put("u8", shape, data)
    }

    pub fn put_u16(&mut self, shape: &[usize], data: &[u16]) -> Result<Value> {
        self.put("u16", shape, bytemuck::cast_slice(data))
    }

    pub fn take_f32(&mut self, answer: &Value, key: &str) -> Result<Vec<f32>> {
        let data = self.arrays.take(answer, key, "f32")?;
        #[cfg(feature = "serve")]
        crate::serve::probe::record(data.len() * 4, None);
        Ok(data)
    }

    pub fn take_u32(&mut self, answer: &Value, key: &str) -> Result<Vec<u32>> {
        let data = self.arrays.take(answer, key, "u32")?;
        #[cfg(feature = "serve")]
        crate::serve::probe::record(data.len() * 4, None);
        Ok(data)
    }

    /// Something the helper says it keeps (`key`: a number in its answer).
    pub fn kept(&self, answer: &Value, key: &str) -> Result<Kept> {
        let handle = answer.get(key).and_then(Value::as_u64).ok_or_else(|| anyhow!("{}: its answer has no « {key} »", self.what))?;
        Ok(Kept { epoch: self.epoch, handle, released: self.released.clone() })
    }

    /// The number to name `kept` by in a call; an error when the process that kept it is gone
    /// (it was started again since).
    pub fn handle(&self, kept: &Kept) -> Result<u64> {
        if kept.epoch != self.epoch || !Arc::ptr_eq(&kept.released, &self.released) {
            bail!("{}: its program was started again, what it kept for this frame is gone", self.what);
        }
        Ok(kept.handle)
    }
}

/// A number that may not be finite, as JSON carries it exactly.
pub fn bits(v: f32) -> Value {
    json!(v.to_bits())
}

/// [`bits`] read back.
pub fn from_bits(v: &Value, what: &str) -> Result<f32> {
    v.as_u64().and_then(|b| u32::try_from(b).ok()).map(f32::from_bits).ok_or_else(|| anyhow!("the helper's answer has no number « {what} »"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_is_registered_and_taken_away() {
        let slot = "test.slot";
        assert_eq!(helper(slot), None);
        set_helper(slot, Some(Program::new("somewhere/helper")));
        assert_eq!(helper(slot).map(|p| p.path), Some(PathBuf::from("somewhere/helper")));
        set_helper(slot, None);
        assert_eq!(helper(slot), None);
    }

    #[test]
    fn a_number_that_is_not_finite_travels() {
        for v in [0.0f32, -1.5, f32::NAN, f32::INFINITY, f32::MIN_POSITIVE] {
            assert_eq!(from_bits(&bits(v), "v").unwrap().to_bits(), v.to_bits());
        }
        assert!(from_bits(&json!("x"), "v").is_err());
    }

    #[test]
    fn what_a_dead_process_kept_is_not_named() {
        let mut c = Conn::new(Program::new("nowhere"), "the test add-on", "x.release");
        c.epoch = 1;
        let k = c.kept(&json!({ "feats": 7 }), "feats").unwrap();
        assert_eq!(c.handle(&k).unwrap(), 7);
        c.epoch = 2;
        assert!(c.handle(&k).is_err());
        // another connection's handle is not this one's either
        let other = Conn::new(Program::new("nowhere"), "the test add-on", "x.release");
        assert!(other.handle(&k).is_err());
        drop(k);
        assert_eq!(c.released.lock().unwrap().as_slice(), &[(1, 7)]);
    }
}
