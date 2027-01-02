//! Light Mixer: the dockable panel of the Light Mix node (the selected one, or the viewed one),
//! one row per light pass: on / off dot, colour (Gear Comp's picker), exposure in stops, solo.
//! Alt+L (or the node list's "Light Mixer") builds the node under the selected Read; a Light
//! Mix without lights fills itself with its input's passes once connected. Selecting a Light Mix
//! shows the panel.

use crate::gutter::Gutter;
use crate::i18n::{fill, t};
use crate::shortcuts::{self as keys, Act};
use crate::App;
use adam_engine::{LightEntry, LightMixParams, NodeKind};
use eframe::egui;

const EV_RANGE: std::ops::RangeInclusive<f32> = -6.0..=6.0;

thread_local! {
    /// A Light Mix to build at the next frame.
    static PENDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn is_mix(g: &adam_engine::Graph, id: usize) -> bool {
    matches!(g.get(id).map(|n| &n.kind), Some(NodeKind::LightMix(_)))
}

/// The Light Mix the panel shows: the selected node if it is one, otherwise the viewed one.
pub fn target(g: &adam_engine::Graph, selected: Option<usize>) -> Option<usize> {
    selected.filter(|&s| is_mix(g, s)).or_else(|| g.viewed().filter(|&v| is_mix(g, v)))
}

/// The on / off dot of a light.
fn dot(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let (r, resp) = ui.allocate_exact_size(egui::vec2(16.0, 18.0), egui::Sense::click());
    let c = r.center();
    if *on {
        ui.painter().circle_filled(c, 5.0, egui::Color32::from_rgb(120, 220, 110));
    } else {
        ui.painter().circle_stroke(c, 4.5, egui::Stroke::new(1.5, egui::Color32::from_gray(110)));
    }
    if resp.clicked() {
        *on = !*on;
    }
    resp.on_hover_text(t("Light on / off"))
}

/// One light: dot, colour, name, exposure (EV), solo. Right-click on the row: solo.
fn light_row(ui: &mut egui::Ui, uid: u64, k: usize, l: &mut LightEntry, dimmed: bool) {
    ui.horizontal(|ui| {
        dot(ui, &mut l.enabled);
        let mut c = [l.color[0], l.color[1], l.color[2], 1.0];
        let title = format!("{} · {}", t("Colour"), l.layer);
        if crate::color_picker::button(ui, egui::Id::new(("lightmix_colour", uid, k)), &mut c, 1.0, false, &title) {
            l.color = [c[0], c[1], c[2]];
        }
        let name_col = if dimmed || !l.enabled { egui::Color32::from_gray(120) } else { ui.visuals().strong_text_color() };
        let name = ui
            .allocate_ui_with_layout(egui::vec2(132.0, 18.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(egui::RichText::new(&l.layer).color(name_col)).truncate().sense(egui::Sense::click()))
            })
            .inner;
        if name.secondary_clicked() {
            l.solo = !l.solo;
        }
        name.on_hover_text(t("Right-click: solo"));
        // the S button at the far right, the slider takes what is left
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let s = ui.add(egui::Button::new(egui::RichText::new("S").small()).selected(l.solo).min_size(egui::vec2(18.0, 16.0)));
            if s.on_hover_text(t("Solo: only the soloed lights")).clicked() {
                l.solo = !l.solo;
            }
            ui.spacing_mut().slider_width = (ui.available_width() - 56.0).max(50.0);
            let r = ui.add(egui::Slider::new(&mut l.exposure_ev, EV_RANGE).step_by(0.01).fixed_decimals(2).suffix(" EV").clamping(egui::SliderClamping::Never));
            crate::slider_reset(r, ui, &mut l.exposure_ev, 0.0).on_hover_text(t("Exposure in stops (+1: twice the light). Double-click: 0"));
        });
    });
}

/// What the node outputs: rgba only (the passes as they came) or every light pass relit too.
fn output_choice(ui: &mut egui::Ui, lp: &mut LightMixParams) {
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "output");
        let r = ui.selectable_label(!lp.all_passes, t("rgba only"));
        crate::guide_ui::mark_response(ui, t("rgba only"), &r);
        if r.on_hover_text(t("The mix makes rgba; the other layers leave the node as they came.")).clicked() {
            lp.all_passes = false;
        }
        let r = ui.selectable_label(lp.all_passes, t("all passes"));
        crate::guide_ui::mark_response(ui, t("all passes"), &r);
        let tip = t("Each light pass also leaves relit (its colour and exposure; a light left out of the mix is black), and the passes that sum them (diffuse, direct…) are summed again, so a node reading a pass sees the same light as rgba.");
        if r.on_hover_text(tip).clicked() {
            lp.all_passes = true;
        }
    });
}

/// The panel's content for one Light Mix; `layers`: passes of its input (to add the new ones).
/// Some(n) when "Detect passes" was clicked: n passes added.
fn mixer(ui: &mut egui::Ui, lp: &mut LightMixParams, uid: u64, layers: &[String]) -> Option<usize> {
    let mut detected = None;
    output_choice(ui, lp);
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "global exposure");
        let r = ui.add(egui::Slider::new(&mut lp.exposure_ev, EV_RANGE).step_by(0.01).fixed_decimals(2).suffix(" EV").clamping(egui::SliderClamping::Never));
        crate::slider_reset(r, ui, &mut lp.exposure_ev, 0.0);
    });
    ui.separator();
    let solo = lp.lights.iter().any(|l| l.solo);
    egui::ScrollArea::vertical().auto_shrink([false, true]).max_height((ui.available_height() - 40.0).max(60.0)).show_gutter(ui, |ui| {
        for (k, l) in lp.lights.iter_mut().enumerate() {
            light_row(ui, uid, k, l, solo && !l.solo);
        }
        if lp.lights.is_empty() {
            crate::guide_ui::label(ui, "No light pass in the input.");
        }
    });
    ui.separator();
    ui.horizontal(|ui| {
        if crate::guide_ui::button(ui, "Reset all").on_hover_text(t("Every light on, white, 0 EV, no solo")).clicked() {
            lp.reset();
        }
        let r = ui.add(egui::Button::new(t("Compare (\\)")).selected(lp.compare));
        if r.on_hover_text(t("Shows the render as it came out (the input's beauty) instead of the mix. Shortcut: \\ over the viewer or this panel")).clicked() {
            lp.compare = !lp.compare;
        }
        // passes of the input not in the list yet (another render plugged in): added, the
        // lights already there keep their settings
        let missing: Vec<String> = adam_engine::lightmix::detect_lights(layers).into_iter().filter(|n| !lp.lights.iter().any(|l| &l.layer == n)).collect();
        let tip = if missing.is_empty() { t("Adds the light passes of the input not in the list yet; the others keep their settings").to_string() } else { missing.join(", ") };
        if crate::guide_ui::button(ui, "Detect passes").on_hover_text(tip).clicked() {
            detected = Some(lp.detect_new(layers));
        }
    });
    if solo {
        ui.colored_label(crate::theme::warn(), t("Solo: only the soloed lights are shown"));
    }
    if lp.compare {
        ui.colored_label(crate::theme::warn(), t("Compare: the original render is shown"));
    }
    detected
}

/// The Light Mix nodes without lights (but `skip`) take the light passes of their input; the
/// number filled.
fn fill_empty(g: &mut adam_engine::Graph, sources: &[std::sync::Arc<adam_engine::Source>], skip: impl Fn(usize) -> bool) -> usize {
    let empty: Vec<(usize, usize)> = g
        .ids()
        .filter(|&i| !skip(i))
        .filter(|&i| matches!(g.get(i).map(|n| &n.kind), Some(NodeKind::LightMix(lp)) if lp.lights.is_empty()))
        .filter_map(|i| g.passthrough(i).map(|inp| (i, inp)))
        .collect();
    let mut n = 0;
    for (id, inp) in empty {
        let names: Vec<String> = g.layers(inp, sources).into_iter().map(|l| l.name).collect();
        if let Some(NodeKind::LightMix(lp)) = g.get_mut(id).map(|n| &mut n.kind) {
            n += (lp.detect_new(&names) > 0) as usize;
        }
    }
    n
}

/// Settings of the node in the Properties panel: the same lights, with the usual knobs (Alt+click
/// on a label sets an animation key).
pub fn props_panel(ui: &mut egui::Ui, lp: &mut LightMixParams) {
    crate::sections::band(ui, "Global");
    crate::knob(ui, &mut lp.exposure_ev, EV_RANGE, t("global exposure"), 0.0);
    crate::guide_ui::checkbox(ui, &mut lp.compare, "compare with the original render");
    output_choice(ui, lp);
    crate::sections::band(ui, "Lights");
    for l in lp.lights.iter_mut() {
        ui.horizontal(|ui| {
            ui.strong(&l.layer);
            crate::guide_ui::checkbox(ui, &mut l.enabled, "on");
            crate::color_picker::rgb_button(ui, &mut l.color);
            crate::guide_ui::checkbox(ui, &mut l.solo, "solo");
        });
        let label = format!("{} (EV)", l.layer);
        crate::knob(ui, &mut l.exposure_ev, EV_RANGE, &label, 0.0);
    }
    ui.separator();
    crate::guide_ui::label(ui, "Workspace > Light Mixer: the same lights in a panel of their own.");
}

impl App {
    /// The Light Mixer window.
    pub(crate) fn lightmix_tab(&mut self, ui: &mut egui::Ui) {
        let rect = ui.max_rect();
        ui.ctx().data_mut(|d| d.insert_temp(egui::Id::new("lightmix_panel_rect"), rect));
        let Some(id) = target(&self.engine.graph, self.graph_ui.selected) else {
            crate::guide_ui::label(ui, "Select or view a Light Mix node.");
            ui.add_space(6.0);
            crate::guide_ui::label(ui, "To make one: select a Read of a multi-layer render, then Alt+L (or right-click in the graph > Light Mixer).");
            if ui.button(t("Light Mixer under the selected Read (Alt+L)")).clicked() {
                self.request_light_mix();
                ui.ctx().request_repaint();
            }
            return;
        };
        let layers: Vec<String> = self.engine.graph.passthrough(id).map(|i| self.engine.graph.layers(i, &self.engine.sources)).unwrap_or_default().into_iter().map(|l| l.name).collect();
        let Some(node) = self.engine.graph.get_mut(id) else { return };
        let uid = node.uid;
        ui.horizontal(|ui| {
            ui.strong(&node.name);
            if node.disabled {
                ui.colored_label(crate::theme::warn(), t("(disabled)"));
            }
        });
        let NodeKind::LightMix(lp) = &mut node.kind else { return };
        match mixer(ui, lp, uid, &layers) {
            Some(0) => self.message = t("Light Mixer: no new pass").into(),
            Some(n) => self.message = fill(t("Light Mixer: {} new pass(es)"), &[&n]),
            None => {}
        }
    }

    /// Each frame, before the history step: a Light Mix without lights (made from the node
    /// list, or connected afterwards) takes the light passes of its input, in the same step
    /// as the connection.
    pub(crate) fn lightmix_autofill(&mut self) {
        let locked = &self.graph_ui.locked;
        fill_empty(&mut self.engine.graph, &self.engine.sources, |i| locked.contains_key(&i));
    }

    /// Alt+L, menus, buttons: a Light Mix is built at the start of the next frame (the
    /// request can come from inside a window, while the layout is being drawn).
    pub(crate) fn request_light_mix(&mut self) {
        PENDING.with(|p| p.set(true));
    }

    /// The Light Mixer window: below the Properties when it is not open anywhere.
    fn show_light_mixer(&mut self) {
        let open = self.dock.find_tab(&crate::Tab::LightMixer).is_some() || self.detached.iter().any(|d| d.has(crate::Tab::LightMixer));
        if !open {
            if let Some(tp) = self.dock.find_tab(&crate::Tab::Properties) {
                self.dock.split(egui_dock::NodePath { surface: tp.surface, node: tp.node }, egui_dock::Split::Below, 0.45, egui_dock::Node::leaf(crate::Tab::LightMixer));
                return;
            }
        }
        self.show_tab(crate::Tab::LightMixer);
    }

    /// A Light Mix under the selected node (a Read or anything carrying light passes),
    /// otherwise under the last Read; connected, viewed and selected (its settings in the
    /// Properties; the Light Mixer panel is opened from the Workspace menu).
    fn create_light_mix(&mut self) {
        let g = &self.engine.graph;
        let has_lights = |id: usize| !adam_engine::lightmix::detect_lights(&g.layers(id, &self.engine.sources).into_iter().map(|l| l.name).collect::<Vec<_>>()).is_empty();
        let is_read = |id: usize| matches!(g.get(id).map(|n| &n.kind), Some(NodeKind::Read { .. }));
        let target = self.graph_ui.selected.filter(|&s| has_lights(s)).or_else(|| g.ids().filter(|&i| is_read(i) && has_lights(i)).last());
        let Some(src) = target else {
            self.message = t("Light Mixer: select a Read of a render with light passes (diffuse, specular, light groups…)").into();
            return;
        };
        let layers = self.engine.graph.layers(src, &self.engine.sources);
        let Some(mix) = self.engine.graph.add_light_mix(src, &layers) else { return };
        self.engine.graph.set_viewed(Some(mix));
        self.graph_ui.selected = Some(mix);
        self.graph_ui.selection = [mix].into_iter().collect();
        let n = match self.engine.graph.get(mix).map(|n| &n.kind) {
            Some(NodeKind::LightMix(lp)) => lp.lights.len(),
            _ => 0,
        };
        let msg = fill(t("Light Mixer: {} light(s)"), &[&n]);
        // the passes decoded under the loading screen, like the recompose
        match self.engine.graph.source_of(src) {
            Some(s) => {
                let file = std::path::Path::new(&self.engine.sources[s].name).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                self.opening = Some(crate::opening::OpenJob::preload(fill(t("Light Mixer: loading the passes of {}"), &[&file]), vec![s], Some(msg)));
            }
            None => self.message = msg,
        }
    }

    /// Each frame, before the windows: the pending creation and \ (compare).
    pub(crate) fn lightmix_frame(&mut self, ctx: &egui::Context) {
        if PENDING.with(|p| p.replace(false)) {
            self.create_light_mix();
        }
        // GEAR_COMP_SHOW_TAB=LightMixer: the window shown at opening (tests)
        if std::env::var("GEAR_COMP_SHOW_TAB").is_ok_and(|v| v.eq_ignore_ascii_case("lightmixer")) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| self.show_light_mixer());
        }
        self.lightmix_keys(ctx);
    }

    /// \ over the viewer or the Light Mixer: compare with the original render.
    fn lightmix_keys(&mut self, ctx: &egui::Context) {
        if crate::graph_ui::text_field_focused(ctx) {
            return;
        }
        let pressed = ctx.input(|i| keys::pressed(i, Act::LightMixCompare));
        if !pressed {
            return;
        }
        let panel = ctx.data(|d| d.get_temp::<egui::Rect>(egui::Id::new("lightmix_panel_rect")));
        let over = |r: Option<egui::Rect>| ctx.pointer_hover_pos().zip(r).is_some_and(|(p, r)| r.contains(p));
        if !over(self.viewer_rect) && !(over(panel) && self.dock.find_tab(&crate::Tab::LightMixer).is_some()) {
            return;
        }
        let Some(id) = target(&self.engine.graph, self.graph_ui.selected) else { return };
        if let Some(NodeKind::LightMix(lp)) = self.engine.graph.get_mut(id).map(|n| &mut n.kind) {
            lp.compare = !lp.compare;
            self.message = if lp.compare { t("Light Mixer: original render") } else { t("Light Mixer: mix") }.into();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adam_engine::{Graph, LayerDesc, Source};

    fn render(layers: &[&str]) -> Vec<std::sync::Arc<Source>> {
        let mut s = Source::synthetic(64, 64);
        s.layers = layers.iter().map(|n| LayerDesc { name: n.to_string(), channels: ["R", "G", "B", "A"].iter().map(|c| c.to_string()).collect(), float: *n != "rgba" }).collect();
        vec![std::sync::Arc::new(s)]
    }

    /// A Light Mix from the node list fills itself once connected; one already filled keeps
    /// its lights, and "Detect passes" only adds the new ones.
    #[test]
    fn empty_mix_fills_and_detect_keeps_settings() {
        let sources = render(&["rgba", "diffuse_direct", "specular_direct", "N"]);
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let m = g.add("LightMix1", NodeKind::LightMix(Box::default()), vec![None], [0.0, 0.0]);
        let lights = |g: &Graph| match &g.get(m).unwrap().kind {
            NodeKind::LightMix(lp) => lp.lights.clone(),
            _ => unreachable!(),
        };
        // not connected: nothing to detect
        assert_eq!(fill_empty(&mut g, &sources, |_| false), 0);
        g.get_mut(m).unwrap().inputs[0] = Some(r);
        // a node locked by someone else in a session is left alone
        assert_eq!(fill_empty(&mut g, &sources, |i| i == m), 0);
        assert_eq!(fill_empty(&mut g, &sources, |_| false), 1);
        assert_eq!(lights(&g).iter().map(|l| l.layer.as_str()).collect::<Vec<_>>(), ["diffuse_direct", "specular_direct"]);
        // tuned, then another render with one more pass
        if let NodeKind::LightMix(lp) = &mut g.get_mut(m).unwrap().kind {
            lp.lights[0].exposure_ev = -1.5;
            lp.lights[1].color = [1.0, 0.2, 0.1];
            lp.lights[1].solo = true;
        }
        let tuned = lights(&g);
        let sources = render(&["rgba", "diffuse_direct", "specular_direct", "emission"]);
        assert_eq!(fill_empty(&mut g, &sources, |_| false), 0);
        assert_eq!(lights(&g), tuned);
        let names: Vec<String> = g.layers(r, &sources).into_iter().map(|l| l.name).collect();
        if let NodeKind::LightMix(lp) = &mut g.get_mut(m).unwrap().kind {
            assert_eq!(lp.detect_new(&names), 1);
            assert_eq!(lp.detect_new(&names), 0);
        }
        let after = lights(&g);
        assert_eq!(after[..2], tuned[..]);
        assert_eq!(after[2], LightEntry::new("emission"));
    }
}
