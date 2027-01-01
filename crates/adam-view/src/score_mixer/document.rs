//! Edit channel and instrument controls in a score, without reserializing the rest of the job.
//! In particular an unrelated decimal, the spelling of a path or a missing default must
//! not change when moving a fader. Original byte ranges stay valid over saves and undos.
use super::instrument::Instrument;
use adam_video::ReviewScore;
use anyhow::{ensure, Result};
use serde_json::value::RawValue;
use std::{collections::BTreeMap, fs, ops::Range, path::PathBuf};

pub(super) type Fields<'a> = BTreeMap<String, &'a RawValue>;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Level {
    pub gain: f64,
    pub muted: bool,
}

pub(super) struct Channel {
    pub instrument: Option<Box<Instrument>>,
    pub label: String,
    pub frame: u32,
    pub offset: u32,
    pub level: Level,
    saved: Level,
    initial: Level,
    gain: Option<Range<usize>>,
    mute: Option<Range<usize>>,
    insert: usize,
}

impl Channel {
    fn read(original: &str, object: &str, fields: &Fields<'_>) -> Result<Self> {
        // &RawValue borrows its complete token directly from the input string.
        let position = |s: &str| s.as_ptr() as usize - original.as_ptr() as usize;
        let range = |v: &&RawValue| {
            let at = position(v.get());
            at..at + v.get().len()
        };
        let number = |name| fields.get(name).map(|v| serde_json::from_str(v.get())).transpose();
        let level = Level {
            gain: fields.get("gain_db").map(|v| serde_json::from_str(v.get())).transpose()?.unwrap_or(0.),
            muted: fields.get("muted").map(|v| serde_json::from_str(v.get())).transpose()?.unwrap_or(false),
        };
        ensure!((-180.0..=24.).contains(&level.gain), "gain_db must be in -180..=24");
        let label = match (fields.get("file"), fields.get("hz")) {
            (Some(v), _) => serde_json::from_str(v.get())?,
            (_, Some(v)) => format!("{} Hz", v.get()),
            _ => String::new(),
        };
        Ok(Self {
            instrument: Instrument::read(original, object, fields)?,
            label,
            frame: number("frame")?.unwrap_or(0),
            offset: number("offset")?.unwrap_or(0),
            level,
            saved: level,
            initial: level,
            gain: fields.get("gain_db").map(range),
            mute: fields.get("muted").map(range),
            insert: position(object.trim_start()) + 1,
        })
    }

    fn patches(&self, source: &str, changes: &mut Vec<(Range<usize>, String)>) {
        if let Some(instrument) = &self.instrument {
            instrument.patches(source, changes);
        }
        let mut replace = |key: &str, token: &Option<Range<usize>>, value: String| {
            if let Some(span) = token {
                changes.push((span.clone(), value));
            } else {
                // All channel objects have at least one required key.
                let tail = &source[self.insert..];
                let indent = &tail[..tail.len() - tail.trim_start().len()];
                changes.push((self.insert..self.insert, format!(r#"{indent}"{key}": {value},"#)));
            }
        };
        if self.level.gain != self.initial.gain {
            replace("gain_db", &self.gain, self.level.gain.to_string());
        }
        if self.level.muted != self.initial.muted {
            replace("muted", &self.mute, self.level.muted.to_string());
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Edit {
    Level(usize, Level),
    Instrument(usize, usize, Option<f64>),
}

impl Edit {
    fn target(self) -> (usize, Option<usize>) {
        match self {
            Self::Level(i, _) => (i, None),
            Self::Instrument(i, param, _) => (i, Some(param)),
        }
    }
}

pub(super) struct Document {
    pub path: PathBuf,
    pub frames: u32,
    pub fps: [i32; 2],
    pub output: PathBuf,
    pub channels: Vec<Channel>, // master, then recordings and cues in document order
    source: String,
    saved: String,
    undo: Vec<Edit>,
    redo: Vec<Edit>,
    dragging: Option<Edit>,
}

impl Document {
    pub fn open(path: PathBuf) -> Result<Self> {
        let path = std::path::absolute(path)?;
        let source = fs::read_to_string(&path)?;
        // Use the renderer's strict reader before indexing the editable fields. No audio
        // is opened until the operator explicitly requests a level check or a render.
        let job: ReviewScore = serde_json::from_str(&source)?;
        let root: Fields<'_> = serde_json::from_str(&source)?;
        let mut channels = vec![Channel::read(&source, &source, &root)?];
        for name in ["recordings", "cues"] {
            if let Some(array) = root.get(name) {
                for value in serde_json::from_str::<Vec<&RawValue>>(array.get())? {
                    let fields: Fields<'_> = serde_json::from_str(value.get())?;
                    channels.push(Channel::read(&source, value.get(), &fields)?);
                }
            }
        }
        ensure!(channels.len() > 1, "empty score");
        Ok(Self {
            path,
            frames: job.length,
            fps: job.fps,
            output: job.output,
            channels,
            saved: source.clone(),
            source,
            undo: Vec::new(),
            redo: Vec::new(),
            dragging: None,
        })
    }

    pub fn text(&self) -> String {
        let mut patches = vec![];
        for channel in &self.channels {
            channel.patches(&self.source, &mut patches);
        }
        patches.sort_by_key(|(span, _)| span.start);
        let mut text = String::with_capacity(self.source.len());
        let mut start = 0;
        for (span, value) in patches {
            text.push_str(&self.source[start..span.start]);
            text.push_str(&value);
            start = span.end;
        }
        text.push_str(&self.source[start..]);
        text
    }

    pub fn dirty(&self) -> bool {
        self.channels.iter().any(|c| c.level != c.saved || c.instrument.as_ref().is_some_and(|b| b.params.iter().any(|p| p.value != p.saved)))
    }

    pub fn set(&mut self, i: usize, level: Level, dragging: bool) {
        let old = self.channels[i].level;
        if old == level || !(-180.0..=24.).contains(&level.gain) || (i == 0 && level.muted) {
            return;
        }
        self.edit(Edit::Level(i, level), dragging);
    }

    pub fn set_instrument(&mut self, i: usize, param: usize, value: f64, dragging: bool) {
        let instrument = self.channels[i].instrument.as_ref().unwrap();
        if instrument.params[param].value != Some(value) && instrument.valid(param, value) {
            self.edit(Edit::Instrument(i, param, Some(value)), dragging);
        }
    }

    fn swap(&mut self, edit: Edit) -> Edit {
        match edit {
            Edit::Level(i, level) => Edit::Level(i, std::mem::replace(&mut self.channels[i].level, level)),
            Edit::Instrument(i, param, value) => {
                let p = &mut self.channels[i].instrument.as_mut().unwrap().params[param];
                Edit::Instrument(i, param, std::mem::replace(&mut p.value, value))
            }
        }
    }

    fn edit(&mut self, change: Edit, dragging: bool) {
        let old = self.swap(change);
        if !dragging || self.dragging.map(Edit::target) != Some(change.target()) {
            self.undo.push(old);
        }
        self.redo.clear();
        self.dragging = dragging.then_some(change);
    }

    pub fn end_drag(&mut self) {
        if let Some(edit) = self.dragging.take() {
            if self.undo.last() == Some(&edit) {
                self.undo.pop();
            }
        }
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo(&mut self) {
        self.end_drag();
        if let Some(old) = self.undo.pop() {
            let next = self.swap(old);
            self.redo.push(next);
        }
    }

    pub fn redo(&mut self) {
        self.end_drag();
        if let Some(next) = self.redo.pop() {
            let old = self.swap(next);
            self.undo.push(old);
        }
    }

    pub fn save(&mut self) -> Result<()> {
        self.end_drag();
        let text = self.text();
        let _: ReviewScore = serde_json::from_str(&text)?;
        ensure!(fs::read_to_string(&self.path)? == self.saved, "{}", crate::i18n::t("The score changed on disk. Reopen it before saving."));
        crate::prefs::write_atomic(&self.path, &text)?;
        self.saved = text;
        for c in &mut self.channels {
            c.saved = c.level;
            if let Some(instrument) = &mut c.instrument {
                for p in &mut instrument.params {
                    p.saved = p.value;
                }
            }
        }
        Ok(())
    }
}
