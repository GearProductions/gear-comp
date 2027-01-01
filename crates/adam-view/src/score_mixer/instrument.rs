//! Controls shared by the two string instruments. Preserve unedited numeric tokens, key times,
//! null defaults and even the absence of fields, including across undo and save.
use super::document::Fields;
use crate::{guide_ui, i18n::t};
use anyhow::{ensure, Result};
use eframe::egui;
use serde_json::value::RawValue;
use std::ops::{Range, RangeInclusive};

#[derive(Clone, Copy)]
enum Kind {
    Body,
    Grain,
    Hz,
    Speed,
    Pressure,
    Position,
    PluckHz,
    Pull,
    Width,
    Pickup,
    Stiffness,
    Ring,
    Damping,
}

impl Kind {
    fn field(self) -> &'static str {
        match self {
            Self::Body => "body_scale",
            Self::Grain => "grain",
            Self::Hz | Self::PluckHz => "hz",
            Self::Speed => "speed",
            Self::Pressure => "pressure",
            Self::Position | Self::Pull => "position",
            Self::Width => "width",
            Self::Pickup => "pickup",
            Self::Stiffness => "stiffness",
            Self::Ring => "ring_seconds",
            Self::Damping => "damping",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Body => t("Body scale"),
            Self::Grain => t("Bow grain"),
            Self::Hz | Self::PluckHz => t("Pitch (Hz)"),
            Self::Speed => t("Bow speed"),
            Self::Pressure => t("Bow pressure"),
            Self::Position => t("Bow position"),
            Self::Pull => t("Pluck position"),
            Self::Width => t("Contact width"),
            Self::Pickup => t("Pickup position"),
            Self::Stiffness => t("String stiffness"),
            Self::Ring => t("Ring time (s)"),
            Self::Damping => t("Overtone damping"),
        }
    }

    fn range(self) -> RangeInclusive<f64> {
        match self {
            Self::Body => 0.5..=2.,
            Self::Grain | Self::Pressure => 0.0..=1.,
            Self::Hz => 60.0..=1600.,
            Self::Speed => -1.0..=1.,
            Self::Position => 0.05..=0.4,
            Self::PluckHz => 20.0..=6000.,
            Self::Pull | Self::Pickup => 0.02..=0.98,
            Self::Width | Self::Damping => 0.0..=1.,
            Self::Stiffness => 0.0..=0.01,
            Self::Ring => 0.01..=30.,
        }
    }
}

pub(super) struct Parameter {
    kind: Kind,
    pub value: Option<f64>,
    initial: Option<f64>,
    pub saved: Option<f64>,
    token: Option<Range<usize>>,
    insert: usize,
}

impl Parameter {
    fn read(original: &str, object: &str, fields: &Fields<'_>, kind: Kind) -> Result<Self> {
        let start = |s: &str| s.as_ptr() as usize - original.as_ptr() as usize;
        let raw = fields.get(kind.field()).map(|r| r.get());
        let token = raw.map(|s| start(s)..start(s) + s.len());
        let value = raw.map(serde_json::from_str::<Option<f64>>).transpose()?.flatten();
        ensure!(value.is_none_or(|v| kind.range().contains(&v)), "invalid instrument {}", kind.field());
        Ok(Self { kind, value, initial: value, saved: value, token, insert: start(object) + 1 })
    }
}

enum InstrumentKind {
    Bow(Vec<f64>), // body, grain, then pitch/speed/pressure/position at onset and each key
    Pluck,
}

pub(super) struct Instrument {
    pub params: Vec<Parameter>,
    kind: InstrumentKind,
}

impl Instrument {
    pub fn pitch(&self) -> f64 {
        match self.kind {
            InstrumentKind::Bow(_) => self.effective(2),
            InstrumentKind::Pluck => self.effective(0),
        }
    }

    pub fn label(&self) -> &'static str {
        match self.kind {
            InstrumentKind::Bow(_) => t("Edit bow…"),
            InstrumentKind::Pluck => t("Edit pluck…"),
        }
    }

    pub fn hint(&self) -> &'static str {
        match self.kind {
            InstrumentKind::Bow(_) => t("Select a key on the bow speed curve."),
            InstrumentKind::Pluck => t("Positions and width are fractions of string length."),
        }
    }

    pub fn valid(&self, index: usize, value: f64) -> bool {
        let kind = self.params[index].kind;
        if !kind.range().contains(&value) {
            return false;
        }
        let (position, width) = match kind {
            Kind::Pull => (value, self.effective(2)),
            Kind::Width => (self.effective(1), value),
            _ => return true,
        };
        position - width * 0.5 > 0. && position + width * 0.5 < 1.
    }

    pub fn read(original: &str, cue: &str, fields: &Fields<'_>) -> Result<Option<Box<Self>>> {
        if let Some(raw) = fields.get("pluck").map(|v| v.get()).filter(|s| *s != "null") {
            ensure!(fields.get("bow").is_none_or(|b| b.get() == "null"), "choose either pluck or bow");
            let pluck: Fields<'_> = serde_json::from_str(raw)?;
            let mut params = vec![Parameter::read(original, cue, fields, Kind::PluckHz)?];
            for field in [Kind::Pull, Kind::Width, Kind::Pickup, Kind::Stiffness, Kind::Ring, Kind::Damping] {
                params.push(Parameter::read(original, raw, &pluck, field)?);
            }
            let instrument = Self { params, kind: InstrumentKind::Pluck };
            ensure!(instrument.valid(2, instrument.effective(2)), "pluck width outside string");
            return Ok(Some(Box::new(instrument)));
        }
        let Some(raw) = fields.get("bow").map(|v| v.get()).filter(|s| *s != "null") else { return Ok(None) };
        let bow: Fields<'_> = serde_json::from_str(raw)?;
        let mut params = vec![
            Parameter::read(original, raw, &bow, Kind::Body)?,
            Parameter::read(original, raw, &bow, Kind::Grain)?,
            Parameter::read(original, cue, fields, Kind::Hz)?,
        ];
        for field in [Kind::Speed, Kind::Pressure, Kind::Position] {
            params.push(Parameter::read(original, raw, &bow, field)?);
        }
        let duration_ms = serde_json::from_str::<f64>(fields["duration_ms"].get())?;
        let mut times = vec![0_f64];
        if let Some(keys) = bow.get("keys") {
            let keys = serde_json::from_str::<Vec<&RawValue>>(keys.get())?;
            ensure!(keys.len() <= 65536, "at most 65536 keys in a bow");
            for key in keys {
                let key = key.get();
                let fields: Fields<'_> = serde_json::from_str(key)?;
                let at_ms = serde_json::from_str::<f64>(fields["at_ms"].get())?;
                let sample = (at_ms * 48.).round();
                ensure!(sample > (times.last().unwrap() * 48.).round() && sample <= (duration_ms * 48.).round(), "invalid bow key time");
                times.push(at_ms);
                for field in [Kind::Hz, Kind::Speed, Kind::Pressure, Kind::Position] {
                    params.push(Parameter::read(original, key, &fields, field)?);
                }
            }
        }
        Ok(Some(Box::new(Self { params, kind: InstrumentKind::Bow(times) })))
    }

    pub fn patches(&self, source: &str, changes: &mut Vec<(Range<usize>, String)>) {
        for p in &self.params {
            if p.initial == p.value {
                continue;
            }
            // Only a new numeric value can differ from the original token.
            let value = p.value.unwrap().to_string();
            if let Some(span) = &p.token {
                changes.push((span.clone(), value));
            } else {
                let tail = &source[p.insert..];
                let indent = &tail[..tail.len() - tail.trim_start().len()];
                let key = p.kind.field();
                changes.push((p.insert..p.insert, format!(r#"{indent}"{key}": {value},"#)));
            }
        }
    }

    fn effective(&self, index: usize) -> f64 {
        let p = &self.params[index];
        p.value.unwrap_or_else(|| match p.kind {
            Kind::Body => 1.,
            Kind::Grain => 0.35,
            // A missing contact position at a key follows the onset position.
            Kind::Position => self.params[5].value.unwrap_or(0.13),
            Kind::Width => 0.,
            Kind::Pickup => 0.21,
            Kind::Stiffness => 0.0001,
            Kind::Ring => 3.,
            Kind::Damping => 0.018,
            _ => unreachable!("required parameter"),
        })
    }

    /// The timeline follows the actual time of a key. Click the curve to find
    /// a gesture, then step or type the desired key number for precise edits.
    fn timeline(&self, ui: &mut egui::Ui, key: &mut usize, times: &[f64]) {
        let last = times.len() - 1;
        if last == 0 {
            return;
        }
        let (r, response) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 60.), egui::Sense::click_and_drag());
        let paint = ui.painter_at(r);
        paint.rect_filled(r, 3., ui.visuals().extreme_bg_color);
        let end = times[last].max(1e-6);
        if let Some(at) = response.interact_pointer_pos() {
            let time = ((at.x - r.left()) / r.width()).clamp(0., 1.) as f64 * end;
            *key = times.partition_point(|&v| v < time).min(last);
            if *key > 0 && (times[*key] - time).abs() > (times[*key - 1] - time).abs() {
                *key -= 1;
            }
        }
        let x = |k: usize| r.left() + r.width() * (times[k] / end) as f32;
        paint.hline(r.x_range(), r.center().y, ui.visuals().widgets.noninteractive.bg_stroke);
        let path = (0..=last).map(|k| egui::pos2(x(k), r.center().y - 0.44 * r.height() * self.effective(3 + 4 * k) as f32));
        paint.add(egui::Shape::line(path.collect(), egui::Stroke::new(1.6, ui.visuals().hyperlink_color)));
        paint.vline(x(*key), r.y_range(), egui::Stroke::new(1., ui.visuals().strong_text_color()));
        ui.horizontal(|ui| {
            ui.label(t("Key"));
            ui.add(egui::DragValue::new(key).range(0..=last).speed(0.1).update_while_editing(false));
            ui.monospace(format!("/ {last}   ·   {:.3} ms", times[*key]));
        });
    }

    pub fn controls(&self, ui: &mut egui::Ui, key: &mut usize) -> Option<(usize, f64, bool)> {
        let selection;
        let order: &[usize] = match &self.kind {
            InstrumentKind::Bow(times) => {
                self.timeline(ui, key, times);
                let first = 2 + 4 * *key;
                selection = [first, first + 1, first + 2, first + 3, 0, 1];
                &selection
            }
            InstrumentKind::Pluck => &[0, 1, 2, 3, 4, 5, 6],
        };
        let mut change = None;
        for &i in order {
            if i == 0 && matches!(self.kind, InstrumentKind::Bow(_)) {
                ui.separator();
            }
            let kind = self.params[i].kind;
            let name = kind.label();
            let step = match kind {
                Kind::Hz | Kind::PluckHz => 0.1,
                Kind::Stiffness => 0.00001,
                _ => 0.001,
            };
            let mut value = self.effective(i);
            // The contact cannot reach a pinned end. Stay a single displayed
            // unit inside it, while keeping any finer valid authored value.
            let range = match kind {
                Kind::Width => {
                    let p = self.effective(1);
                    0.0..=(2. * p.min(1. - p) - 0.000001).max(value)
                }
                Kind::Pull => {
                    let edge = (0.5 * self.effective(2) + 0.000001).max(0.02);
                    edge.min(value)..=(1. - edge).max(value)
                }
                _ => kind.range(),
            };
            ui.push_id(i, |ui| {
                ui.horizontal(|ui| {
                    ui.allocate_ui_with_layout(egui::vec2(125., 22.), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.set_min_width(125.);
                        ui.add(egui::Label::new(name).truncate());
                    });
                    ui.spacing_mut().slider_width = (ui.available_width() - 108.).max(60.);
                    // Clamp only edits. Clamping on display would round precise keys
                    // to the widget step and turn absent defaults into new fields.
                    let slider = ui.add(
                        egui::Slider::new(&mut value, range.clone())
                            .clamping(egui::SliderClamping::Edits)
                            .show_value(false)
                            .step_by(step)
                            .max_decimals(6),
                    );
                    guide_ui::mark_response(ui, name, &slider);
                    let number = ui.add_sized(
                        [87., 24.],
                        egui::DragValue::new(&mut value).range(range).speed(step).max_decimals(6).update_while_editing(false),
                    );
                    if slider.changed() || number.changed() {
                        change = Some((i, value, slider.is_pointer_button_down_on() || number.is_pointer_button_down_on()));
                    }
                });
            });
        }
        change
    }
}
