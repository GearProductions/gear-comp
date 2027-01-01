//! What the application and `gear-comp-ofx-host --serve` say to each other: one JSON request per
//! line on the host's standard input, one JSON reply per request on its standard output, on a
//! line of its own that starts with `MARK` (anything else a plug-in prints there is log). The
//! images are not in the messages: they are in a file both processes map (`shm`), at the
//! offsets a render request gives.

use serde::{Deserialize, Serialize};

/// The start of a reply line.
pub const MARK: &str = "\u{1e}ADAMOFX ";

/// A request to the host.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum Request {
    /// Makes instance `instance` of plug-in `index` (its position in the binary), in context
    /// `context` (short name: Filter, General, Generator).
    Create {
        instance: u64,
        index: usize,
        context: String,
        project: [f64; 2],
        fps: f64,
        range: [f64; 2],
    },
    Render(RenderRequest),
    Destroy {
        instance: u64,
    },
    Quit,
}

/// A frame to render. The images are RGBA 32-bit floats, `size` pixels, rows bottom to top, in
/// the mapped file `shm`: each connected input at its offset, the output at `output`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderRequest {
    pub instance: u64,
    pub time: f64,
    pub scale: f64,
    pub full: [u32; 2],
    pub size: [u32; 2],
    pub shm: String,
    pub shm_len: u64,
    /// Per input clip of the instance, in its order: the image's offset, None when not
    /// connected.
    pub inputs: Vec<Option<u64>>,
    pub output: u64,
    pub params: Vec<ParamIn>,
}

/// A parameter's value, and its animation when it has one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParamIn {
    pub name: String,
    pub value: ParamValue,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim: Option<AnimIn>,
}

/// Numbers (one, or several for 2D / 3D / colours), a boolean or a text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ParamValue {
    Bool(bool),
    Number(Vec<f64>),
    Text(String),
}

/// A parameter's values on whole frames from `first`, and its keys' frames.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnimIn {
    pub first: f64,
    pub samples: Vec<Vec<f64>>,
    pub keys: Vec<f64>,
}

/// The host's reply.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Reply {
    pub ok: bool,
    pub error: String,
    /// Create: the instance's input clips, in their order.
    pub inputs: Vec<String>,
    /// Render: the input the output copies (IsIdentity), if any.
    pub identity: Option<String>,
    /// Render: the plug-in's messages.
    pub messages: Vec<String>,
    /// Render: the time spent in the plug-in's actions, milliseconds.
    pub ms: f64,
}

impl Reply {
    pub fn error(e: impl Into<String>) -> Reply {
        Reply { ok: false, error: e.into(), ..Default::default() }
    }
}
