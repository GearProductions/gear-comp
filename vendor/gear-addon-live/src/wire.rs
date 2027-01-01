//! The messages. Each is one line of JSON, then, when the JSON has `"blob": n`, n bytes.
//! Numbers in a blob are little-endian. Either side ignores the keys it does not know.

use crate::job::{End, Fault, Listing, Progress, Request};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::io::{self, BufRead, Read, Write};

/// The version of these messages. The two sides must have the same one.
pub const PROTOCOL: u32 = 2;
/// A longer line is not a message.
pub const LINE_MAX: u64 = 16 << 20;
/// A longer blob is refused.
pub const BLOB_MAX: usize = 512 << 20;
/// The size of a vertex in a [`Paint`]'s blob: x, y, u, v (f32), then r, g, b, a (u8, premultiplied).
pub const VERTEX_BYTES: usize = 20;

/// A command of the application or of one of its add-ons.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CommandInfo {
    pub name: String,
    /// What a menu calls it. Empty: for agents and scripts alone.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    pub summary: String,
    /// JSON Schema for the command's arguments object.
    pub schema: Value,
    /// Writes files or changes the document.
    #[serde(default)]
    pub changes: bool,
}

/// A refusal in either direction. The code belongs to the command.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandError {
    pub code: String,
    pub error: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

impl CommandError {
    pub fn new(code: &str, error: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            error: error.into(),
            hint: None,
        }
    }

    pub fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn bad_argument(why: impl Into<String>) -> Self {
        Self::new("bad_argument", why)
    }

    pub fn unknown(name: &str) -> Self {
        Self::new("unknown_command", format!("unknown command \"{name}\""))
    }
}

impl From<String> for CommandError {
    fn from(why: String) -> Self {
        Self::new("failed", why)
    }
}

impl From<&str> for CommandError {
    fn from(why: &str) -> Self {
        Self::new("failed", why)
    }
}

impl std::fmt::Display for CommandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.error)?;
        if let Some(hint) = &self.hint {
            write!(f, " ({hint})")?;
        }
        Ok(())
    }
}

impl std::error::Error for CommandError {}

pub type CommandResult = Result<Value, CommandError>;

#[cfg(any(feature = "program", feature = "host"))]
pub(crate) fn object(value: Value) -> CommandResult {
    if value.is_object() {
        Ok(value)
    } else {
        Err(CommandError::new("bad_answer", "the command must return a JSON object"))
    }
}

/// From the application to the program.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "m", rename_all = "snake_case")]
pub enum ToProgram {
    /// The first message. `frames`: the folder of the mapped frames.
    Hello {
        protocol: u32,
        app: String,
        app_version: String,
        language: String,
        frames: String,
    },
    /// What the application shows now; sent again when it changes.
    State {
        state: Value,
    },
    /// What happened over a panel. The first one for a `view` opens it. Answered by a `Paint`.
    Input {
        view: u32,
        panel: String,
        input: Input,
    },
    /// The application has put this paint on screen: the program may send the next one by itself.
    Shown {
        view: u32,
        seq: u64,
    },
    Close {
        view: u32,
    },
    Render {
        id: u64,
        node: String,
        frame: FrameJob,
    },
    Command {
        id: u64,
        command: String,
        arguments: Value,
    },
    /// The answer to a `Call`; a picture comes in the blob.
    Answer {
        id: u64,
        #[serde(default)]
        result: Value,
        #[serde(default)]
        error: Option<CommandError>,
    },
    /// Asks for the tasks and the targets. Answered by `Tasks`, and again by itself each time they change.
    Tasks,
    /// Hands over a file to make tasks of. Answered by `Imported`.
    Import {
        id: u64,
        path: String,
    },
    /// Runs a task. Answered by any number of `Progress`, then one `Ended`. The program writes
    /// the outputs in the folder `out`, and what it needs meanwhile in `temp`: both are there,
    /// empty and its own. `key` names the result (docs/JOBS.md).
    Start {
        id: u64,
        key: String,
        request: Request,
        out: String,
        temp: String,
    },
    /// Stops a job. It still answers with `Ended`, once it has stopped.
    Cancel {
        id: u64,
    },
    /// The program stops its jobs, wherever they compute, and ends. The end of the input is the
    /// same: no job outlives its application.
    Quit,
}

/// From the program to the application.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "m", rename_all = "snake_case")]
pub enum ToApp {
    Ready {
        protocol: u32,
        name: String,
        version: String,
    },
    Paint {
        paint: Paint,
    },
    Rendered {
        id: u64,
        #[serde(default)]
        error: Option<String>,
        #[serde(default)]
        seconds: f64,
    },
    /// Asks the application something, or asks it to do something.
    Call {
        id: u64,
        method: String,
        #[serde(default)]
        params: Value,
    },
    /// The answer to a command, with the id of the call.
    CommandAnswer {
        id: u64,
        #[serde(default, skip_serializing_if = "Value::is_null")]
        result: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<CommandError>,
    },
    Tasks {
        #[serde(flatten)]
        listing: Listing,
    },
    /// The ids of the tasks a file gave, or why it gave none.
    Imported {
        id: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tasks: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fault: Option<Fault>,
    },
    Progress {
        id: u64,
        progress: Progress,
    },
    Ended {
        id: u64,
        end: End,
    },
}

/// One frame of a node to compute. Its pixels are in the mapped file `file`: each input, then
/// the output, each `width * height` pixels of four f32 (scene-linear, premultiplied), the
/// bottom row first.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FrameJob {
    pub file: String,
    pub width: u32,
    pub height: u32,
    /// Which inputs are connected. One that is not is black.
    pub inputs: Vec<bool>,
    /// The frame's full size, and how much smaller this one is (1, 0.5, 0.25...).
    pub full: [u32; 2],
    pub scale: f64,
    pub time: f64,
    /// The node in the scene.
    pub instance: u64,
    /// The settings at this time.
    pub values: Map<String, Value>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Mods {
    #[serde(default)]
    pub alt: bool,
    #[serde(default)]
    pub ctrl: bool,
    #[serde(default)]
    pub shift: bool,
    /// The system's command key: Ctrl, or Cmd on a Mac.
    #[serde(default)]
    pub command: bool,
}

/// Positions are in points, from the panel's top left corner.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "e", rename_all = "snake_case")]
pub enum Event {
    Move {
        x: f32,
        y: f32,
    },
    /// `button`: 0 left, 1 right, 2 middle.
    Button {
        x: f32,
        y: f32,
        button: u8,
        pressed: bool,
        mods: Mods,
    },
    Gone,
    Wheel {
        dx: f32,
        dy: f32,
        /** `point`, `line` or `page`. */
        unit: String,
        mods: Mods,
    },
    Zoom {
        by: f32,
    },
    /// `key` is the name egui gives it (`A`, `Enter`, `Left`).
    Key {
        key: String,
        pressed: bool,
        repeat: bool,
        mods: Mods,
    },
    Text {
        text: String,
    },
    Copy,
    Cut,
    Paste {
        text: String,
    },
}

/// The application's colours, so that a panel looks at home in it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Theme {
    pub dark: bool,
    /// sRGB, opaque.
    pub panel: [u8; 3],
    pub text: [u8; 3],
    pub weak_text: [u8; 3],
    pub widget: [u8; 3],
    pub widget_hovered: [u8; 3],
    pub accent: [u8; 3],
    pub field: [u8; 3],
    pub text_size: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Input {
    pub seq: u64,
    /// The panel's size in points.
    pub size: [f32; 2],
    pub pixels_per_point: f32,
    pub max_texture_side: usize,
    /// The panel has the keyboard.
    pub focused: bool,
    pub mods: Mods,
    pub theme: Theme,
    pub events: Vec<Event>,
}

/// What a panel looks like now: triangles in points. The blob holds the vertices
/// ([`VERTEX_BYTES`] each), then the indices (u32), then the textures' pixels.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Paint {
    pub view: u32,
    pub seq: u64,
    /// The last [`Input`] it takes into account.
    pub input: u64,
    pub vertices: u32,
    pub indices: u32,
    pub meshes: Vec<PaintMesh>,
    /// Textures to make or change before painting, in this order.
    pub textures: Vec<PaintTexture>,
    /// Textures not used after this paint.
    pub free: Vec<u64>,
    pub cursor: String,
    pub wants_keyboard: bool,
    #[serde(default)]
    pub copy: Option<String>,
    #[serde(default)]
    pub open_url: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PaintMesh {
    /// Left, top, right, bottom.
    pub clip: [f32; 4],
    pub texture: u64,
    /// First vertex and how many; the mesh's indices count from its first vertex.
    pub vertices: [u32; 2],
    pub indices: [u32; 2],
}

/// Pixels of a texture: r, g, b, a (u8, sRGB, premultiplied), the top row first.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PaintTexture {
    pub id: u64,
    pub size: [u32; 2],
    /// Where they go in a texture already made. None: the whole texture, made anew.
    #[serde(default)]
    pub at: Option<[u32; 2]>,
    #[serde(default)]
    pub nearest: bool,
}

/// Writes one message.
pub fn write(w: &mut impl Write, message: &impl Serialize, blob: &[u8]) -> io::Result<()> {
    let mut head = serde_json::to_value(message).map_err(io::Error::other)?;
    if !blob.is_empty() {
        head["blob"] = blob.len().into();
    }
    let mut line = serde_json::to_vec(&head).map_err(io::Error::other)?;
    line.push(b'\n');
    w.write_all(&line)?;
    w.write_all(blob)?;
    w.flush()
}

/// Reads one message; None at the end of the stream.
pub fn read<T: for<'a> Deserialize<'a>>(r: &mut impl BufRead) -> io::Result<Option<(T, Vec<u8>)>> {
    let bad = |why: String| io::Error::new(io::ErrorKind::InvalidData, why);
    let mut line = Vec::new();
    let n = r.by_ref().take(LINE_MAX).read_until(b'\n', &mut line)?;
    if n == 0 {
        return Ok(None);
    }
    if line.last() != Some(&b'\n') {
        return Err(bad("a message was cut short or is too long".into()));
    }
    let say = |e: serde_json::Error| {
        let text: String = String::from_utf8_lossy(&line).chars().take(120).collect();
        bad(format!("not a message ({e}): {}", text.trim_end()))
    };
    let mut head: Value = serde_json::from_slice(&line).map_err(say)?;
    let size = head
        .as_object_mut()
        .and_then(|o| o.remove("blob"))
        .map_or(Some(0), |v| v.as_u64())
        .ok_or_else(|| bad("blob is not a size".into()))?;
    if size as usize > BLOB_MAX {
        return Err(bad(format!("a blob of {size} bytes is too large")));
    }
    let message = serde_json::from_value(head).map_err(say)?;
    let mut blob = vec![0; size as usize];
    r.read_exact(&mut blob)?;
    Ok(Some((message, blob)))
}

impl Paint {
    /// Checks every range against the others and against the blob, before anything indexes with
    /// them: a paint comes from another program.
    pub fn check(&self, blob: &[u8]) -> Result<(), String> {
        let (nv, ni) = (self.vertices as usize, self.indices as usize);
        let mut need = nv * VERTEX_BYTES + ni * 4;
        for t in &self.textures {
            if t.size.contains(&0) || t.size.iter().any(|s| *s > 16384) {
                return Err(format!("a texture of {} x {}", t.size[0], t.size[1]));
            }
            need += t.size[0] as usize * t.size[1] as usize * 4;
        }
        if blob.len() != need {
            return Err(format!("a paint of {need} bytes came with {}", blob.len()));
        }
        for m in &self.meshes {
            let within = |r: [u32; 2], n: usize| r[0] as usize + r[1] as usize <= n;
            if !within(m.vertices, nv) || !within(m.indices, ni) || !m.indices[1].is_multiple_of(3) {
                return Err("a mesh reaches outside its paint".into());
            }
            let at = nv * VERTEX_BYTES + m.indices[0] as usize * 4;
            let indices = blob[at..at + m.indices[1] as usize * 4].as_chunks::<4>().0;
            if indices.iter().any(|i| u32::from_le_bytes(*i) >= m.vertices[1]) {
                return Err("a triangle names a vertex its mesh does not have".into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_message_comes_back_the_same_and_bytes_do_not_spill() {
        let mut out = Vec::new();
        write(
            &mut out,
            &ToApp::Call {
                id: 7,
                method: "picture".into(),
                params: Value::Null,
            },
            b"{\"m\":\n",
        )
        .unwrap();
        write(
            &mut out,
            &ToApp::Rendered {
                id: 8,
                error: None,
                seconds: 0.5,
            },
            &[],
        )
        .unwrap();
        let mut r = io::BufReader::new(&out[..]);
        let (m, blob) = read::<ToApp>(&mut r).unwrap().unwrap();
        assert!(matches!(m, ToApp::Call { id: 7, .. }) && blob == b"{\"m\":\n");
        assert!(matches!(read::<ToApp>(&mut r).unwrap().unwrap().0, ToApp::Rendered { id: 8, .. }));
        assert!(read::<ToApp>(&mut r).unwrap().is_none());
    }

    #[test]
    fn what_is_not_a_message_is_an_error() {
        for text in [
            "Loading model...\n",
            "{\"m\":\"nothing\"}\n",
            "{\"m\":\"paint\"",
            "{\"m\":\"call\",\"id\":1,\"method\":\"x\",\"blob\":99999999999}\n",
        ] {
            assert!(read::<ToApp>(&mut io::BufReader::new(text.as_bytes())).is_err(), "{text}");
        }
    }

    #[test]
    fn a_paint_that_reaches_outside_itself_is_refused() {
        let mut blob = vec![0u8; 3 * VERTEX_BYTES];
        for i in [0u32, 1, 2] {
            blob.extend(i.to_le_bytes());
        }
        let good = Paint {
            vertices: 3,
            indices: 3,
            meshes: vec![PaintMesh {
                vertices: [0, 3],
                indices: [0, 3],
                ..Default::default()
            }],
            ..Default::default()
        };
        good.check(&blob).unwrap();
        for (v, i) in [
            ([0, 4], [0, 3]),
            ([0, 2], [0, 3]),
            ([u32::MAX, 3], [0, 3]),
            ([0, 3], [1, 3]),
            ([0, 3], [0, 2]),
        ] {
            let mut p = good.clone();
            p.meshes[0].vertices = v;
            p.meshes[0].indices = i;
            assert!(p.check(&blob).is_err(), "{v:?} {i:?}");
        }
        assert!(good.check(&blob[1..]).is_err());
        let huge = Paint {
            textures: vec![PaintTexture {
                size: [0, 5],
                ..Default::default()
            }],
            ..Default::default()
        };
        assert!(huge.check(&[]).is_err());
    }
}
