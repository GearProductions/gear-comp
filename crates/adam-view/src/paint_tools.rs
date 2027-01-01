//! RotoPaint's retouching brushes next to the brush, clone and eraser: Dodge / Burn (D cycles
//! them), Blur / Sharpen / Smear (X cycles them), each with its own setting; S cycles the modes
//! of the active tool (outside those groups it picks the clone, as before); the clone's onion
//! skin (the source shown over the image, shifted by the clone offset) and its jack, which
//! moves the source (T shows and hides them).

use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use adam_engine::PaintTool;
use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};

/// Settings of the retouching brushes, and the clone's onion skin.
pub struct PaintExtras {
    /// Dodge / Burn: stops at full coverage.
    pub exposure: f32,
    /// Blur / Sharpen: blur radius, image pixels.
    pub blur: f32,
    /// Smear: how far behind the brush it picks the image up, image pixels (0: the brush radius).
    pub smear: f32,
    /// Clone: onion skin and its jack shown (T).
    pub onion: bool,
    /// Jack drag in progress: the mouse where it started and the offset then.
    jack_drag: Option<(Pos2, [f32; 2])>,
}

impl Default for PaintExtras {
    fn default() -> Self {
        PaintExtras { exposure: 1.0, blur: 6.0, smear: 0.0, onion: false, jack_drag: None }
    }
}

/// The tools a key cycles through, `tool` among them.
pub fn group(tool: PaintTool) -> &'static [PaintTool] {
    match tool {
        PaintTool::Dodge | PaintTool::Burn => &[PaintTool::Dodge, PaintTool::Burn],
        PaintTool::Blur | PaintTool::Sharpen | PaintTool::Smear => &[PaintTool::Blur, PaintTool::Sharpen, PaintTool::Smear],
        PaintTool::Paint => &[PaintTool::Paint],
        PaintTool::Clone => &[PaintTool::Clone],
        PaintTool::Reveal => &[PaintTool::Reveal],
    }
}

/// The next tool of `group` after `current`; its first when `current` is not in it.
pub fn cycle_in(group: &[PaintTool], current: PaintTool) -> PaintTool {
    match group.iter().position(|&g| g == current) {
        Some(k) => group[(k + 1) % group.len()],
        None => group[0],
    }
}

/// Panel label of a tool (with its key).
pub fn label(tool: PaintTool) -> &'static str {
    match tool {
        PaintTool::Paint => "Brush (B)",
        PaintTool::Clone => "Clone (S)",
        PaintTool::Reveal => "Eraser (E)",
        PaintTool::Dodge => "Dodge (D)",
        PaintTool::Burn => "Burn (D)",
        PaintTool::Blur => "Blur (X)",
        PaintTool::Sharpen => "Sharpen (X)",
        PaintTool::Smear => "Smear (X)",
    }
}

/// What a key does to the RotoPaint tool: D the dodge / burn group, X blur / sharpen / smear,
/// S the next mode of a group with several (otherwise the clone, as before).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PaintKeys {
    pub d: bool,
    pub x: bool,
    pub s: bool,
    pub t: bool,
}

/// The tool after the keys of `k` (None: unchanged).
pub fn tool_after(k: PaintKeys, tool: PaintTool) -> Option<PaintTool> {
    if k.d {
        Some(cycle_in(group(PaintTool::Dodge), tool))
    } else if k.x {
        Some(cycle_in(group(PaintTool::Blur), tool))
    } else if k.s {
        let g = group(tool);
        Some(if g.len() > 1 { cycle_in(g, tool) } else { PaintTool::Clone })
    } else {
        None
    }
}

/// RotoPaint keys (no text field focused, a RotoPaint selected). `over_viewer`: D, X and T
/// act only with the mouse over the viewer (over the graph, D disables the node). S keeps
/// working wherever the mouse is. Returns a message for the status bar.
pub fn handle_rotopaint_keys(ctx: &egui::Context, over_viewer: bool, tool: &mut PaintTool, on: &mut bool, extras: &mut PaintExtras) -> Option<String> {
    let k = ctx.input(|i| PaintKeys {
        d: over_viewer && keys::pressed(i, Act::PaintDodgeBurn),
        x: over_viewer && keys::pressed(i, Act::PaintBlurSharpen),
        s: keys::pressed(i, Act::BrushClone),
        t: over_viewer && keys::pressed(i, Act::PaintOnion),
    });
    let mut msg = None;
    if let Some(next) = tool_after(k, *tool) {
        *tool = next;
        *on = true;
        msg = Some(t(label(next)).to_string());
    }
    if k.t && *tool == PaintTool::Clone {
        extras.onion = !extras.onion;
        msg = Some(t(if extras.onion { "Clone: onion skin on — drag its centre to move the source (T: off)" } else { "Clone: onion skin off" }).into());
    }
    msg
}

/// The `effect` of a stroke painted now with `tool` (0: none, or the tool's default).
pub fn effect_for(tool: PaintTool, extras: &PaintExtras) -> f32 {
    match tool {
        PaintTool::Dodge | PaintTool::Burn => extras.exposure.max(0.01),
        PaintTool::Blur | PaintTool::Sharpen => extras.blur.max(0.1),
        PaintTool::Smear => extras.smear.max(0.0),
        _ => 0.0,
    }
}

/// The tool's own setting in the RotoPaint panel.
pub fn settings_ui(ui: &mut egui::Ui, tool: PaintTool, extras: &mut PaintExtras, clone_off: Option<[f32; 2]>) {
    match tool {
        PaintTool::Dodge | PaintTool::Burn => {
            crate::knob(ui, &mut extras.exposure, 0.05..=4.0, t("exposure (stops)"), 1.0);
            ui.weak(t(if tool == PaintTool::Dodge { "dodge brightens the image under the brush" } else { "burn darkens the image under the brush" }));
        }
        PaintTool::Blur | PaintTool::Sharpen => {
            crate::knob(ui, &mut extras.blur, 0.5..=100.0, t("blur size (px)"), 6.0);
        }
        PaintTool::Smear => {
            crate::knob(ui, &mut extras.smear, 0.0..=500.0, t("smear reach (px, 0 = brush radius)"), 0.0);
        }
        PaintTool::Clone => {
            ui.add_enabled_ui(clone_off.is_some(), |ui| {
                crate::guide_ui::checkbox(ui, &mut extras.onion, "Onion skin (T)");
            });
        }
        _ => {}
    }
}

/// Screen radius of the clone jack.
const JACK: f32 = 18.0;

/// The clone's onion skin is shown: the jack at the middle of the viewer `rect`. Dragging it
/// moves the source with the mouse (the offset changes by the opposite of the drag). Returns
/// true while it holds the mouse (no stroke starts then).
pub fn clone_jack(ctx: &egui::Context, resp: &egui::Response, painter: &egui::Painter, rect: egui::Rect, extras: &mut PaintExtras, offset: &mut Option<[f32; 2]>, img_per_screen: f32) -> bool {
    let Some(off) = *offset else {
        extras.jack_drag = None;
        return false;
    };
    let c = rect.center();
    let pos = ctx.input(|i| i.pointer.interact_pos());
    let over = pos.is_some_and(|p| p.distance(c) < JACK + 4.0);
    if resp.hovered() && over && ctx.input(|i| i.pointer.primary_pressed()) {
        extras.jack_drag = pos.map(|p| (p, off));
    }
    let mut held = false;
    if let Some((from, start)) = extras.jack_drag {
        held = true;
        if ctx.input(|i| i.pointer.primary_down()) {
            if let Some(p) = pos {
                let d = p - from;
                *offset = Some([start[0] - d.x * img_per_screen, start[1] - d.y * img_per_screen]);
            }
        } else {
            extras.jack_drag = None;
        }
    }
    let col = if over || held { Color32::from_rgb(255, 210, 60) } else { Color32::WHITE };
    for (w, cc) in [(3.0, Color32::from_black_alpha(150)), (1.2, col)] {
        let st = Stroke::new(w, cc);
        painter.circle_stroke(c, JACK, st);
        painter.line_segment([c - Vec2::new(JACK * 1.6, 0.0), c + Vec2::new(JACK * 1.6, 0.0)], st);
        painter.line_segment([c - Vec2::new(0.0, JACK * 1.6), c + Vec2::new(0.0, JACK * 1.6)], st);
    }
    if over || held {
        ctx.set_cursor_icon(egui::CursorIcon::Move);
        if let Some(o) = *offset {
            let txt = fill(t("Clone: offset {}, {}"), &[&format!("{:.0}", o[0]), &format!("{:.0}", o[1])]);
            painter.text(c + Vec2::new(JACK + 8.0, -JACK - 8.0), egui::Align2::LEFT_BOTTOM, txt, egui::FontId::proportional(12.0), Color32::WHITE);
        }
    }
    held
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d_and_x_cycle_their_groups() {
        let d = PaintKeys { d: true, ..Default::default() };
        let x = PaintKeys { x: true, ..Default::default() };
        assert_eq!(tool_after(d, PaintTool::Paint), Some(PaintTool::Dodge));
        assert_eq!(tool_after(d, PaintTool::Dodge), Some(PaintTool::Burn));
        assert_eq!(tool_after(d, PaintTool::Burn), Some(PaintTool::Dodge));
        assert_eq!(tool_after(x, PaintTool::Clone), Some(PaintTool::Blur));
        assert_eq!(tool_after(x, PaintTool::Blur), Some(PaintTool::Sharpen));
        assert_eq!(tool_after(x, PaintTool::Sharpen), Some(PaintTool::Smear));
        assert_eq!(tool_after(x, PaintTool::Smear), Some(PaintTool::Blur));
        assert_eq!(tool_after(PaintKeys::default(), PaintTool::Smear), None);
    }

    #[test]
    fn s_cycles_modes_and_still_picks_the_clone() {
        let s = PaintKeys { s: true, ..Default::default() };
        // the keys of before: S = clone from the brush or the eraser
        assert_eq!(tool_after(s, PaintTool::Paint), Some(PaintTool::Clone));
        assert_eq!(tool_after(s, PaintTool::Reveal), Some(PaintTool::Clone));
        assert_eq!(tool_after(s, PaintTool::Clone), Some(PaintTool::Clone));
        // a group with several modes: the next one
        assert_eq!(tool_after(s, PaintTool::Dodge), Some(PaintTool::Burn));
        assert_eq!(tool_after(s, PaintTool::Smear), Some(PaintTool::Blur));
    }

    #[test]
    fn every_tool_has_a_label_and_a_group() {
        for tool in PaintTool::ALL {
            assert!(group(tool).contains(&tool));
            assert!(!label(tool).is_empty());
        }
        let ex = PaintExtras::default();
        assert_eq!(effect_for(PaintTool::Paint, &ex), 0.0);
        assert_eq!(effect_for(PaintTool::Burn, &ex), 1.0);
        assert_eq!(effect_for(PaintTool::Sharpen, &ex), 6.0);
    }
}
