//! The scene's views in the window: the view shown in the viewer (`;` previous, `'` next, the
//! viewer bar's menu), the stereo display modes (side by side, anaglyph) and the window that
//! sets the scene's views up.

use crate::compare::BView;
use crate::gpu::Params;
use crate::i18n::t;
use adam_engine::Engine;

/// Display modes: the view shown alone, the two views side by side, or an anaglyph.
pub const SINGLE: u32 = 0;
pub const SIDE_BY_SIDE: u32 = 1;
pub const ANAGLYPH: u32 = 2;
pub const MODES: [&str; 3] = ["one view", "side by side", "anaglyph"];

/// The shader's compare modes for the stereo displays (after the A/B compare's 1 to 4).
pub const SHADER_ANAGLYPH: u32 = 5;
pub const SHADER_SIDE_BY_SIDE: u32 = 6;

pub struct Stereo {
    pub mode: u32,
    /// Anaglyph: how much of each view's colour is kept (0: grey, the least ghosting).
    pub colour: f32,
    /// The scene views window, and the name being typed in it.
    pub setup_open: bool,
    pub new_name: String,
    /// The names being edited in the window (the scene's when no name has the focus).
    names: Vec<String>,
}

impl Default for Stereo {
    fn default() -> Self {
        Stereo { mode: SINGLE, colour: 0.3, setup_open: false, new_name: String::new(), names: Vec::new() }
    }
}

/// What the viewer bar or the window asked for.
#[derive(Clone, Debug, PartialEq)]
pub enum Cmd {
    /// Show this view.
    Show(String),
    /// The scene's views become these (empty: none).
    SetViews(Vec<String>),
}

/// The gap between the two images of the side by side display, in image pixels.
pub fn gap(w: u32) -> f32 {
    (w as f32 * 0.02).round().max(8.0)
}

impl Stereo {
    /// A stereo display is on: a mode other than one view, the scene having two views or more.
    pub fn active(&self, e: &Engine) -> bool {
        self.mode != SINGLE && e.graph.views.len() >= 2
    }

    /// The view shown beside (or with) the current one: the next of the scene's.
    pub fn other_view(e: &Engine) -> Option<String> {
        e.graph.view_step(1).filter(|v| !v.eq_ignore_ascii_case(e.graph.current_view()))
    }

    /// Side by side: where the other view starts, in image pixels from the left of the current
    /// one (the image's width and a gap); 0 otherwise.
    pub fn offset(&self, e: &Engine, w: u32) -> f32 {
        if self.active(e) && self.mode == SIDE_BY_SIDE {
            w as f32 + gap(w)
        } else {
            0.0
        }
    }

    /// The width the viewer fits: both images and their gap side by side, else the image's.
    pub fn fit_width(&self, e: &Engine, w: u32) -> u32 {
        if self.active(e) && self.mode == SIDE_BY_SIDE {
            (2.0 * w as f32 + gap(w)) as u32
        } else {
            w
        }
    }

    /// The other view's tiles of `viewed` over the viewer (between the engine's begin_frame and
    /// end_frame, as the A/B compare's B): the engine shows it during the computation, then
    /// shows the current view again. None when no stereo display is on.
    pub fn eval_other(&self, e: &mut Engine, viewed: usize, layer: &str, level: u32, view: (f32, f32, f32), vp: (f32, f32)) -> Option<BView> {
        if !self.active(e) {
            return None;
        }
        let other = Self::other_view(e)?;
        let (w, _) = e.graph.size(viewed, &e.sources);
        let off = self.offset(e, w);
        let before = e.graph.view.clone();
        e.set_view(&other);
        e.graph.rehash(&e.sources);
        let b = crate::compare::Compare::eval_node(e, viewed, layer, level, (view.0 - off, view.1, view.2), vp);
        e.set_view(&before);
        e.graph.rehash(&e.sources);
        Some(b)
    }

    /// The stereo display's values for the viewer shader (nothing without the other view).
    pub fn fill_params(&self, p: &mut Params, e: &Engine, w: u32, b: Option<&BView>) {
        let Some(b) = b else { return };
        (p.b_level, p.b_img_w, p.b_img_h) = (b.level, b.w, b.h);
        // the current view is the right eye when it comes after the other in the scene's list
        let cur = adam_engine::views::view_index(&e.graph.views, e.graph.current_view()).unwrap_or(0);
        let right = cur % 2 == 1;
        match self.mode {
            SIDE_BY_SIDE => {
                p.compare = SHADER_SIDE_BY_SIDE;
                p.wipe = [self.offset(e, w), 0.0, 0.0, 0.0];
            }
            _ => {
                p.compare = SHADER_ANAGLYPH;
                p.wipe = [if right { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0];
                p.blend = self.colour.clamp(0.0, 1.0);
            }
        }
    }

    /// The viewer bar's Views group: the view shown, the display mode, the anaglyph's colour and
    /// the scene views window. Shown for a scene with views only (and a button to set some up).
    pub fn bar(&mut self, ui: &mut egui::Ui, e: &Engine) -> Option<Cmd> {
        let mut cmd = None;
        if e.graph.views.is_empty() {
            if ui.button(t("Views…")).on_hover_text(t("Set up the scene's views (left and right for stereo, or any list of names)")).clicked() {
                self.setup_open = true;
            }
            return None;
        }
        let cur = e.graph.current_view().to_string();
        let mut pick = cur.clone();
        let col = adam_engine::views::view_colour(&e.graph.views, &cur);
        let r = crate::combo::show(ui, egui::ComboBox::from_id_salt("viewer_view").selected_text(egui::RichText::new(&cur).color(egui::Color32::from_rgb(col[0], col[1], col[2]))), |ui| {
            for v in &e.graph.views {
                crate::combo::value(ui, &mut pick, v.clone(), v.as_str());
            }
            ui.separator();
            if ui.button(t("Set up views…")).clicked() {
                self.setup_open = true;
            }
        });
        r.response.on_hover_text(t("The view shown in the viewer. ; previous view, ' next view (mouse over the viewer)."));
        if pick != cur {
            cmd = Some(Cmd::Show(pick));
        }
        let mk = (self.mode as usize).min(MODES.len() - 1);
        crate::combo::show(ui, egui::ComboBox::from_id_salt("viewer_stereo").selected_text(t(MODES[mk])), |ui| {
            for (k, name) in MODES.iter().enumerate() {
                crate::combo::value(ui, &mut self.mode, k as u32, t(name));
            }
        })
        .response
        .on_hover_text(t("Stereo display: the current view alone, beside the next view, or both as an anaglyph (red: left eye, cyan: right eye)."));
        if self.mode == ANAGLYPH {
            ui.add(egui::Slider::new(&mut self.colour, 0.0..=1.0).show_value(false)).on_hover_text(t("Anaglyph colour: 0 grey (least ghosting), 1 full colour."));
        }
        cmd
    }

    /// The scene views window: the list (rename, remove, order), a name to add, stereo in one click.
    pub fn window(&mut self, ctx: &egui::Context, e: &Engine) -> Option<Cmd> {
        if !self.setup_open {
            return None;
        }
        let mut open = true;
        let mut cmd = None;
        if !crate::graph_ui::text_field_focused(ctx) {
            self.names = e.graph.views.clone();
        }
        let mut views = std::mem::take(&mut self.names);
        let mut changed = false;
        egui::Window::new(t("Scene views")).open(&mut open).resizable(false).collapsible(false).show(ctx, |ui| {
            ui.label(t("Each view is a version of the whole scene (left and right eye for stereo). Reads pick their file with %V (the view's name) or %v (its first letter) in their path, or the views of a stereo EXR; Writes write one file per view."));
            ui.add_space(4.0);
            let mut remove = None;
            let mut up = None;
            for (k, v) in views.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    let col = adam_engine::views::view_colour(&e.graph.views, v);
                    let (sq, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                    ui.painter().rect_filled(sq, 3.0, egui::Color32::from_rgb(col[0], col[1], col[2]));
                    let r = ui.add(egui::TextEdit::singleline(v).desired_width(140.0));
                    if r.lost_focus() {
                        changed = true;
                    }
                    if k > 0 && ui.small_button("⏶").on_hover_text(t("Move up")).clicked() {
                        up = Some(k);
                    }
                    if ui.small_button("✕").on_hover_text(t("Remove this view")).clicked() {
                        remove = Some(k);
                    }
                });
            }
            if let Some(k) = remove {
                views.remove(k);
                changed = true;
            }
            if let Some(k) = up {
                views.swap(k - 1, k);
                changed = true;
            }
            ui.horizontal(|ui| {
                let r = ui.add(egui::TextEdit::singleline(&mut self.new_name).hint_text(t("new view")).desired_width(140.0));
                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (ui.button(t("Add")).clicked() || enter) && !self.new_name.trim().is_empty() {
                    views.push(std::mem::take(&mut self.new_name));
                    changed = true;
                }
            });
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button(t("Stereo (left, right)")).clicked() {
                    views = adam_engine::views::STEREO.iter().map(|s| s.to_string()).collect();
                    changed = true;
                }
                if ui.button(t("No views")).on_hover_text(t("The scene has no views, as before")).clicked() {
                    views.clear();
                    changed = true;
                }
            });
        });
        self.names = views.clone();
        if changed {
            let clean = adam_engine::views::clean_views(&views);
            if clean != e.graph.views {
                cmd = Some(Cmd::SetViews(clean));
            }
        }
        self.setup_open = open;
        cmd
    }
}

/// The previous / next view keys over the viewer (`;` and `'` by default): the scene's previous
/// and next view (none: nothing).
pub fn handle_view_keys(ctx: &egui::Context, e: &Engine, over_viewer: bool) -> Option<Cmd> {
    if !over_viewer || e.graph.views.is_empty() || crate::graph_ui::text_field_focused(ctx) {
        return None;
    }
    let step = ctx.input(|i| {
        if crate::shortcuts::pressed(i, crate::shortcuts::Act::PrevView) {
            -1
        } else if crate::shortcuts::pressed(i, crate::shortcuts::Act::NextView) {
            1
        } else {
            0
        }
    });
    if step == 0 {
        return None;
    }
    e.graph.view_step(step).map(Cmd::Show)
}

/// Carries out a command on the engine: the view shown, or the scene's views (the current view
/// kept when the new list still has it).
pub fn apply(cmd: Cmd, e: &mut Engine) {
    match cmd {
        Cmd::Show(v) => e.set_view(&v),
        Cmd::SetViews(list) => {
            let cur = e.graph.view.clone();
            e.graph.set_views(&list);
            if adam_engine::views::view_index(&e.graph.views, &cur).is_none() {
                e.graph.view.clear();
            }
            let f = e.graph.frame;
            e.set_frame(f);
        }
    }
}

/// The scene's views offered by a view node's menus: the scene's, else left and right.
fn offered(views: &[String]) -> Vec<String> {
    if views.is_empty() {
        adam_engine::views::STEREO.iter().map(|s| s.to_string()).collect()
    } else {
        views.to_vec()
    }
}

/// A view menu (`id`): `cur` becomes the view chosen.
fn view_combo(ui: &mut egui::Ui, id: impl std::hash::Hash + std::fmt::Debug, cur: &mut String, views: &[String]) {
    let shown = if cur.is_empty() { t("(the same view)").to_string() } else { cur.clone() };
    crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(shown), |ui| {
        for v in offered(views) {
            crate::combo::value(ui, cur, v.clone(), v.as_str());
        }
    });
}

/// OneView's settings: the view of its input shown on every view.
pub fn oneview_panel(ui: &mut egui::Ui, op: &mut adam_engine::views::OneViewParams, views: &[String]) {
    ui.horizontal(|ui| {
        crate::sections::label(ui, "view");
        view_combo(ui, "oneview_view", &mut op.view, views);
    });
    ui.weak(t("Every view shows this view of the input."));
}

/// ShuffleViews' settings: for each view of the scene, the view of the input it shows.
pub fn shuffleviews_panel(ui: &mut egui::Ui, sp: &mut adam_engine::views::ShuffleViewsParams, views: &[String]) {
    for v in offered(views) {
        let k = match sp.routes.iter().position(|r| r.out.eq_ignore_ascii_case(&v)) {
            Some(k) => k,
            None => {
                sp.routes.push(adam_engine::views::ViewRoute { out: v.clone(), from: v.clone() });
                sp.routes.len() - 1
            }
        };
        ui.horizontal(|ui| {
            ui.add_sized([80.0, 18.0], egui::Label::new(v.as_str()));
            ui.label("←");
            view_combo(ui, ("shuffleviews", k), &mut sp.routes[k].from, views);
        });
    }
    if ui.button(t("Swap the first two views")).clicked() {
        *sp = adam_engine::views::ShuffleViewsParams::swap(&offered(views));
    }
}

/// JoinViews' settings: one input per view of the scene, in step with them.
pub fn joinviews_panel(ui: &mut egui::Ui, jp: &adam_engine::views::JoinViewsParams) {
    ui.weak(t("One input per view of the scene: each view shows its own input. The inputs follow the scene's views (View > Scene views…)."));
    ui.label(jp.views.join("   ·   "));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gap_grows_with_the_image() {
        assert_eq!(gap(100), 8.0);
        assert_eq!(gap(2048), 41.0);
    }
}
