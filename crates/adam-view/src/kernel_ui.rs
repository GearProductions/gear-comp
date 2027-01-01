//! Kernel node panel, the settings first: the knobs its `@param` annotations declare (they
//! animate and take expressions like any setting), then mix, mask and format. Below them the
//! code's state, checked on every change (naga, about a millisecond; the graphics card compiles
//! it when the image is computed), with its diagnostics (a click opens the code and puts the
//! cursor on the line), always shown. Last, folded: the code (templates, files to load, save or
//! link, the editor with line numbers and colours, the reference).

use crate::i18n::{fill, t, t_dyn};
use adam_engine::kernel::{self, Diag, KernelParams, ParamType, HELP, TEMPLATES};
use eframe::egui;


/// `errors`: what the engine knows of this node's code (naga's diagnostics, the driver's
/// refusal once compiled), see `Engine::kernel_errors`; `has_input`: input A is connected.
pub fn panel(ui: &mut egui::Ui, node: usize, kp: &mut KernelParams, errors: &[Diag], has_input: bool) {
    let goto_id = egui::Id::new(("adam_kernel_goto", node));
    let msg_id = egui::Id::new(("adam_kernel_msg", node));
    // the settings the code declares
    let (meta, _) = kernel::parse_annotations(&kp.source);
    // a node without settings opens on its code (there is nothing else to set)
    let meta_is_empty = meta.params.is_empty();
    if !meta.params.is_empty() {
        crate::sections::band(ui, "Code settings");
        for p in &meta.params {
            let n = p.ty.components();
            let v = kp.values.entry(p.name.clone()).or_insert_with(|| p.default.clone());
            if v.len() < n {
                v.resize(n, 0.0);
            }
            match p.ty {
                ParamType::F32 => {
                    crate::knob(ui, &mut v[0], p.min..=p.max, &p.name, p.default[0]);
                }
                ParamType::Int => {
                    crate::knob_int(ui, &mut v[0], p.min..=p.max, &p.name, p.default[0]);
                }
                ParamType::Bool => {
                    let mut b = v[0] > 0.5;
                    if ui.checkbox(&mut b, &p.name).changed() {
                        v[0] = b as u32 as f32;
                    }
                }
                ParamType::Vec2 | ParamType::Vec3 | ParamType::Vec4 => {
                    for (k, c) in ["x", "y", "z", "w"].iter().enumerate().take(n) {
                        crate::knob(ui, &mut v[k], p.min..=p.max, &format!("{}.{c}", p.name), p.default[k]);
                    }
                }
                ParamType::Color => {
                    ui.horizontal(|ui| {
                        let lw = (ui.available_width() * 0.32).clamp(60.0, 160.0);
                        ui.allocate_ui_with_layout(egui::vec2(lw, 18.0), egui::Layout::right_to_left(egui::Align::Center), |ui| ui.label(&p.name));
                        let mut c = [v[0], v[1], v[2], v[3]];
                        let id = egui::Id::new(("adam_kernel_color", node, &p.name));
                        if crate::color_picker::button_pip(ui, id, &mut c, 1.0, true, &p.name, crate::color_picker::PIP_ANY) {
                            v[..4].copy_from_slice(&c);
                        }
                        crate::numfield::add(ui, egui::DragValue::new(&mut v[3]).range(0.0..=1.0).speed(0.01).max_decimals(2).prefix("α "));
                    });
                }
            }
        }
    }
    crate::sections::band(ui, "Mix");
    crate::knob(ui, &mut kp.mix, 0.0..=1.0, "mix", 1.0);
    crate::guide_ui::checkbox(ui, &mut kp.mask_invert, "invert mask");
    if !has_input {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "format without input A");
            crate::numfield::add(ui, egui::DragValue::new(&mut kp.width).range(0..=16384).suffix(" px"));
            ui.label("×");
            crate::numfield::add(ui, egui::DragValue::new(&mut kp.height).range(0..=16384).suffix(" px"));
        })
        .response
        .on_hover_text(t("0 × 0: the format of the image it is merged with, else the project's (first Read)."));
    }
    // its state
    match kernel::check_cached(&kp.source) {
        Ok(meta) if errors.is_empty() => {
            let inputs = if meta.inputs == 0 { t("no image input").to_string() } else { fill(t("inputs {}"), &[&meta.input_names().join(", ")]) };
            let mut s = format!("{} — {inputs}", t("ok"));
            if !meta.params.is_empty() {
                s += &format!(" — {}", if meta.params.len() == 1 { t("1 setting").to_string() } else { fill(t("{} settings"), &[&meta.params.len()]) });
            }
            if meta.uses_frame {
                s += &format!(" — {}", t("animated"));
            }
            ui.colored_label(crate::theme::ok(), s);
            // the probes: which pixel each one reads (a setting's position at this frame)
            for p in &meta.probes {
                let at = match &p.at {
                    kernel::ProbeAt::Point([x, y]) => format!("({x}, {y})"),
                    kernel::ProbeAt::Param(name) => {
                        let [x, y] = p.point(&meta, &kp.floats(&meta));
                        format!("{name} ({x:.1}, {y:.1})")
                    }
                };
                let letter = meta.input_names().get(p.input).copied().unwrap_or("?");
                ui.label(fill(t("probe P.{}: input {} at {}"), &[&p.name, &letter, &at]))
                    .on_hover_text(t("One pixel of the input, at a position in full-resolution pixels from the bottom left, computed at full resolution before the tiles: the same value for the whole image and at every proxy level."));
            }
            // what runs but probably not as meant
            for d in meta.warnings.iter().take(8) {
                let text = fill(t("warning, line {}:{}: {}"), &[&d.line, &d.col, &t_dyn(&d.message)]);
                let r = ui.add(egui::Label::new(egui::RichText::new(text.clone()).color(crate::theme::warn())).sense(egui::Sense::click()));
                crate::guide_ui::mark_response(ui, &text, &r);
                let r = r.on_hover_text(format!("{}\n\n{}", d.snippet, t("Click: puts the cursor on this line.")));
                if r.clicked() && d.line > 0 {
                    ui.data_mut(|m| m.insert_temp(goto_id, d.line));
                }
            }
        }
        _ => {
            let shown: Vec<Diag> = if errors.is_empty() { kernel::check_cached(&kp.source).err().unwrap_or_default() } else { errors.to_vec() };
            for d in shown.iter().take(8) {
                let text = if d.line > 0 { fill(t("line {}:{}: {}"), &[&d.line, &d.col, &t_dyn(&d.message)]) } else { t_dyn(&d.message) };
                let r = ui.add(egui::Label::new(egui::RichText::new(text.clone()).color(crate::theme::error())).sense(egui::Sense::click()));
                crate::guide_ui::mark_response(ui, &text, &r);
                let r = r.on_hover_text(if d.line > 0 {
                    format!("{}\n\n{}", d.snippet, t("Click: puts the cursor on this line."))
                } else {
                    t("The image passes through unchanged until the code is fixed.").to_string()
                });
                if r.clicked() && d.line > 0 {
                    ui.data_mut(|m| m.insert_temp(goto_id, d.line));
                }
            }
            if shown.len() > 8 {
                ui.colored_label(crate::theme::error(), fill(t("… and {} more"), &[&(shown.len() - 8)]));
            }
            ui.weak(t("The image passes through unchanged until the code is fixed."));
        }
    }
    // the code, folded under its state: templates, files, the editor, the reference. A click on
    // an error opens it (the cursor goes to the line).
    let open = ui.data(|d| d.get_temp::<usize>(goto_id)).is_some().then_some(true);
    egui::CollapsingHeader::new(t("Code")).id_salt(("kernel_code", node)).default_open(meta_is_empty).open(open).show(ui, |ui| {
        let before = kp.source.clone();
        // templates and files
        ui.horizontal_wrapped(|ui| {
            crate::combo::show(ui, egui::ComboBox::from_id_salt(("kernel_templates", node)).selected_text(t("Templates…")).height(300.0), |ui| {
                for (name, src) in TEMPLATES {
                    if crate::combo::label(ui, false, t(name)) {
                        kp.source = src.to_string();
                    }
                }
            });
            if crate::guide_ui::button(ui, "Load from file…").on_hover_text(t("Replaces the code with a .wgsl file's (the scene keeps its own copy).")).clicked() {
                if let Some(p) = rfd::FileDialog::new().add_filter("WGSL", &["wgsl", "txt"]).pick_file() {
                    match std::fs::read_to_string(&p) {
                        Ok(s) => kp.source = s,
                        Err(e) => {
                            ui.data_mut(|d| d.insert_temp(msg_id, fill(t("Cannot read {}: {}"), &[&p.display(), &e])));
                        }
                    }
                }
            }
            if crate::guide_ui::button(ui, "Save to file…").on_hover_text(t("Writes the code to a .wgsl file (to edit it elsewhere, or check it with gear-comp --check-kernel).")).clicked() {
                if let Some(p) = rfd::FileDialog::new().add_filter("WGSL", &["wgsl"]).set_file_name("kernel.wgsl").save_file() {
                    let m = match std::fs::write(&p, &kp.source) {
                        Ok(()) => fill(t("Saved to {}"), &[&p.display()]),
                        Err(e) => fill(t("Cannot write {}: {}"), &[&p.display(), &e]),
                    };
                    ui.data_mut(|d| d.insert_temp(msg_id, m));
                }
            }
            if kp.file.is_empty() {
                if crate::guide_ui::button(ui, "Link to a file…").on_hover_text(t("The code follows a .wgsl file: read again whenever the file changes (edit it in any editor). The scene still keeps a copy, so a render needs no file.")).clicked() {
                    if let Some(p) = rfd::FileDialog::new().add_filter("WGSL", &crate::any_case(&["wgsl"])).pick_file() {
                        // only .wgsl files are followed (the engine reads no other)
                        let f = p.to_string_lossy().to_string();
                        if kernel::linkable(&f) {
                            kp.file = f;
                        } else {
                            ui.data_mut(|d| d.insert_temp(msg_id, fill(t("Only a .wgsl file can be linked (not {}): the code follows that file only."), &[&p.display()])));
                        }
                    }
                }
            } else if crate::guide_ui::button(ui, "Unlink the file").clicked() {
                kp.file.clear();
            }
        });
        if !kp.file.is_empty() {
            let found = kernel::linkable(&kp.file) && std::path::Path::new(&adam_engine::paths::resolve(&kp.file, None)).is_file();
            let text = if !kernel::linkable(&kp.file) {
                fill(t("Not linked: {} is not a .wgsl file (it is never read; the scene's copy is used)"), &[&kp.file])
            } else if found {
                fill(t("Linked to {} (read again when it changes)"), &[&kp.file])
            } else {
                fill(t("Linked file not found: {} (the scene's copy is used)"), &[&kp.file])
            };
            ui.label(egui::RichText::new(text).color(if found { ui.visuals().weak_text_color() } else { crate::theme::error() }));
        }
        if let Some(m) = ui.data(|d| d.get_temp::<String>(msg_id)) {
            ui.weak(m);
        }
        // the editor
        let error_lines: Vec<usize> = errors.iter().filter(|d| d.line > 0).map(|d| d.line).collect();
        let goto = ui.data_mut(|d| d.remove_temp::<usize>(goto_id));
        crate::guide_ui::label(ui, "code (WGSL)");
        crate::code_editor::show(ui, egui::Id::new(("adam_kernel_code", node)), &mut kp.source, crate::code_editor::Lang::Wgsl, &error_lines, goto, 8);
        if kp.source != before {
            // the settings and inputs follow the code at once (the knobs above)
            kp.sync();
            ui.data_mut(|d| d.remove_temp::<String>(msg_id));
        }
        // the reference
        egui::CollapsingHeader::new(t("Kernel reference")).id_salt("kernel_help").show(ui, |ui| {
            ui.label(t(HELP));
            crate::guide_ui::label(ui, "Agents check a kernel with kernel_check and run it on test images with kernel_test; on the command line: gear-comp --check-kernel kernel.wgsl.");
        });
    });
}

/// Kernel nodes linked to a file: their code read again when the file changes (checked twice a
/// second; the window wakes up for it). Returns whether a node changed.
pub fn poll_linked(ctx: &egui::Context, graph: &mut adam_engine::Graph) -> bool {
    use std::sync::Mutex;
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let linked = graph.ids().any(|i| matches!(graph.get(i).map(|n| &n.kind), Some(adam_engine::NodeKind::Kernel(kp)) if !kp.file.is_empty()));
    if !linked {
        return false;
    }
    ctx.request_repaint_after(std::time::Duration::from_millis(500));
    let Ok(mut last) = LAST.lock() else { return false };
    if last.is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(500)) {
        return false;
    }
    *last = Some(std::time::Instant::now());
    !kernel::reload_linked(graph).is_empty()
}
