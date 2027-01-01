//! The helper program's side of the guide (feature `serve`): the calls a `remote` net makes,
//! answered by the model in this process, with ONNX Runtime (feature `onnx`) or with a stand-in
//! for the tests of the transport. Only the helper program (`gear-comp-masks`) builds this.
//!
//! A run's memory (the model's recurrent state, hundreds of megabytes) is made here at the
//! first step of some points and stays here under a number, until the application's `Points`
//! is dropped.

#[cfg(all(windows, feature = "onnx"))]
use crate::Conv;
use crate::Info;
#[cfg(all(windows, feature = "onnx"))]
use crate::Points;
use adam_matte::helper::Arrays;
use adam_matte::serve::released;
use gear_addon::helper::Call;
#[cfg(all(windows, feature = "onnx"))]
use half::f16;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;

type Answer = Result<Value, String>;

/// What the model is replaced by in a stand-in.
pub mod standin {
    /// (tracks [n, 2] as (y, x) in the query space, visible [n]) at the `steps`-th frame after
    /// the first: every point has moved 2 to the right a frame, and down by the frame's mean
    /// value a frame; a point is visible while it is inside the query space.
    pub fn guide_step(queries: &[f32], steps: u32, frame: &[f32], query_space: f32) -> (Vec<f32>, Vec<f32>) {
        let mean = if frame.is_empty() { 0.0 } else { (frame.iter().map(|v| *v as f64).sum::<f64>() / frame.len() as f64) as f32 };
        let tracks: Vec<f32> = queries.chunks_exact(2).flat_map(|q| [q[0] + steps as f32 * mean, q[1] + 2.0 * steps as f32]).collect();
        let visible = tracks.chunks_exact(2).map(|t| if (0.0..query_space).contains(&t[1]) && (0.0..query_space).contains(&t[0]) { 1.0 } else { -1.0 }).collect();
        (tracks, visible)
    }
}

enum Model {
    #[cfg(all(windows, feature = "onnx"))]
    Real(crate::local::Net),
    StandIn,
}

enum Run {
    #[cfg(all(windows, feature = "onnx"))]
    Real(Points),
    StandIn { queries: Vec<f32>, steps: u32 },
}

/// The tracking guide of one helper process.
pub struct Server {
    arrays: Arrays,
    stand_in: bool,
    model: Option<Model>,
    runs: HashMap<u64, (Info, Run)>,
    next: u64,
}

impl Server {
    /// `stand_in`: answer with [`standin`] instead of the model.
    pub fn new(stand_in: bool) -> Server {
        Server { arrays: Arrays::default(), stand_in, model: None, runs: HashMap::new(), next: 0 }
    }

    /// The runs kept right now.
    pub fn kept(&self) -> usize {
        self.runs.len()
    }

    /// Answers a call of the guide; None for any other method.
    pub fn call(&mut self, call: &Call) -> Option<Answer> {
        call.method.starts_with("guide.").then(|| self.guide(call))
    }

    fn guide(&mut self, call: &Call) -> Answer {
        let arrays = &mut self.arrays;
        arrays.request(call)?;
        match call.method {
            "guide.load" => {
                let dir = call.params.get("dir").and_then(Value::as_str).map(PathBuf::from).ok_or("guide.load: no « dir »")?;
                self.runs.clear();
                self.model = None;
                self.model = Some(if self.stand_in {
                    let _ = dir;
                    Model::StandIn
                } else {
                    #[cfg(all(windows, feature = "onnx"))]
                    {
                        Model::Real(crate::local::Net::load(&dir).map_err(|e| format!("{e:#}"))?)
                    }
                    #[cfg(not(all(windows, feature = "onnx")))]
                    return Err("this helper program was built without ONNX Runtime".into());
                });
                Ok(json!({}))
            }
            "guide.release" => {
                for h in released(call) {
                    self.runs.remove(&h);
                }
                Ok(json!({}))
            }
            "guide.step" => {
                let Some(model) = self.model.as_mut() else { return Err("the tracking model is not loaded".into()) };
                let frame = arrays.input(call, "frame")?;
                // the first frame of some points: their memory is made here
                let handle = match call.params.get("points").and_then(Value::as_u64) {
                    Some(h) => h,
                    None => {
                        let info: Info = serde_json::from_value(call.params.get("info").cloned().unwrap_or(Value::Null)).map_err(|e| format!("guide.step: the model's shape: {e}"))?;
                        info.check().map_err(|e| format!("guide.step: {e}"))?;
                        let queries = arrays.input(call, "queries")?;
                        if queries.is_empty() || queries.len() % 2 != 0 {
                            return Err("guide.step: no points".into());
                        }
                        let run = match model {
                            #[cfg(all(windows, feature = "onnx"))]
                            Model::Real(_) => Run::Real(memory(&info, queries)?),
                            Model::StandIn => Run::StandIn { queries, steps: 0 },
                        };
                        self.next += 1;
                        self.runs.insert(self.next, (info, run));
                        self.next
                    }
                };
                let Some((info, run)) = self.runs.get_mut(&handle) else { return Err("these points' memory is gone (released, or made by another process)".into()) };
                if frame.len() != info.resolution * info.resolution * 3 {
                    return Err(format!("guide.step: a frame of {} values, {} expected", frame.len(), info.resolution * info.resolution * 3));
                }
                let (tracks, visible) = match (model, run) {
                    #[cfg(all(windows, feature = "onnx"))]
                    (Model::Real(net), Run::Real(points)) => {
                        let out = net.step(info, points, &frame).map_err(|e| format!("{e:#}"))?;
                        points.first = false;
                        out
                    }
                    (Model::StandIn, Run::StandIn { queries, steps }) => {
                        let out = adam_matte::serve::standin::timed(|| standin::guide_step(queries, *steps, &frame, info.query_space));
                        *steps += 1;
                        out
                    }
                    #[cfg(all(windows, feature = "onnx"))]
                    _ => return Err("these points were made by another model".into()),
                };
                Ok(json!({ "points": handle, "tracks": arrays.output(&tracks)?, "visible": arrays.output(&visible)? }))
            }
            other => Err(format!("unknown method {other}")),
        }
    }
}

/// A run's memory for the model in this process, blank: what `Points::new` makes, from the
/// query positions the application computed.
#[cfg(all(windows, feature = "onnx"))]
fn memory(info: &Info, queries: Vec<f32>) -> Result<Points, String> {
    let slots = queries.len() / 2;
    let n = info.grid * info.grid + slots;
    let size = info.depth.checked_mul(n).and_then(|v| v.checked_mul(info.width)).filter(|v| *v < (1 << 31)).ok_or("guide.step: a model of an unexpected shape")?;
    let conv = if info.conv_f16() { Conv::F16(vec![f16::ZERO; size * 3]) } else { Conv::F32(vec![0.0; size * 3]) };
    Ok(Points { q: queries, real: slots, n, lru: vec![0.0; size], conv, first: true, kept: None })
}

/// The `net` module itself, for the tests of the transport: the model's step through a helper
/// program, whatever this build's features.
pub mod probe {
    use crate::{Info, Points, Program};
    use anyhow::Result;
    use std::path::Path;

    pub struct Guide(crate::remote::Net);

    impl Guide {
        pub fn load(program: Program, dir: &Path) -> Result<Guide> {
            Ok(Guide(crate::remote::Net::load(program, dir)?))
        }
        /// The connection to the helper program, for a test's own calls and timeouts.
        pub fn conn(&mut self) -> &mut adam_matte::helper::Conn {
            &mut self.0.conn
        }
        /// (tracks, visible), as the model gives them.
        pub fn step(&mut self, info: &Info, p: &mut Points, frame: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
            let out = self.0.step(info, p, frame)?;
            p.first = false;
            Ok(out)
        }
    }

    /// The model's step in this process (ONNX Runtime): what a helper program's answers are
    /// compared with on the same frames, when the model is there.
    #[cfg(all(windows, feature = "onnx"))]
    pub struct GuideHere(crate::local::Net);

    #[cfg(all(windows, feature = "onnx"))]
    impl GuideHere {
        pub fn load(dir: &Path) -> Result<GuideHere> {
            Ok(GuideHere(crate::local::Net::load(dir)?))
        }
        /// (tracks, visible), as the model gives them.
        pub fn step(&mut self, info: &Info, p: &mut Points, frame: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
            let out = self.0.step(info, p, frame)?;
            p.first = false;
            Ok(out)
        }
    }

    /// The query positions of some points, as they are sent to the model.
    pub fn queries(p: &Points) -> &[f32] {
        &p.q
    }
}
