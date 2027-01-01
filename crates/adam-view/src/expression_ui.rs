//! Expression node panel: the program (multi-line editor), its state (error and
//! line), the readable layers, the language help, then unpremult, mix and mask, and the
//! conversion into a Kernel node (the same program in WGSL).

use crate::i18n::{fill, t};
use adam_engine::expr::{compile, HELP};
use adam_engine::{ExpressionParams, LayerDesc};
use eframe::egui;

/// `layers`: layers of the input (readable as `layer.channel`). Returns the Kernel node that
/// replaces this one when "Convert to Kernel" is clicked.
pub fn panel(ui: &mut egui::Ui, p: &mut ExpressionParams, layers: &[LayerDesc]) -> Option<Box<adam_engine::KernelParams>> {
    crate::sections::band(ui, "Program");
    crate::guide_ui::label(ui, "program");
    let lines = p.program.lines().count().clamp(6, 24);
    ui.add(egui::TextEdit::multiline(&mut p.program).code_editor().desired_rows(lines).desired_width(f32::INFINITY));
    let look = |n: &str| layers.iter().find(|l| l.name == n).map(|l| l.channels.clone());
    match compile(&p.program, &look) {
        Ok(prog) => {
            let mut s = t("ok").to_string();
            if !prog.layers.is_empty() {
                s += &format!(" — {} {}", t("reads"), prog.layers.join(", "));
            }
            if prog.uses_frame {
                s += &format!(" — {}", t("animated"));
            }
            ui.colored_label(crate::theme::ok(), s);
        }
        Err(e) => {
            let msg = if e.line > 0 { fill(t("line {}: {}"), &[&e.line, &crate::i18n::t_dyn(&e.msg)]) } else { crate::i18n::t_dyn(&e.msg) };
            ui.colored_label(crate::theme::error(), msg).on_hover_text(t("The image passes through unchanged until the program is fixed."));
        }
    }
    // input layers: a click appends "layer.channel" to the end of the program
    let other: Vec<&LayerDesc> = layers.iter().filter(|l| l.name != "rgba").collect();
    if !other.is_empty() {
        egui::CollapsingHeader::new(t("layers of the input")).id_salt("expr_layers").show(ui, |ui| {
            for l in other {
                ui.horizontal_wrapped(|ui| {
                    ui.label(format!("{} :", l.name));
                    for c in &l.channels {
                        if ui.small_button(c).on_hover_text(t("Click: adds it at the end of the program.")).clicked() {
                            if !p.program.is_empty() && !p.program.ends_with([' ', '\n', '(']) {
                                p.program.push(' ');
                            }
                            p.program += &format!("{}.{}", l.name, c);
                        }
                    }
                });
            }
        });
    }
    egui::CollapsingHeader::new(t("language help")).id_salt("expr_help").show(ui, |ui| {
        ui.label(t(HELP));
        crate::guide_ui::label(ui, "Example (keeps the reddest pixels):");
        ui.code("o = r + g + b\nr = (a >= 0.25 && r > 0 && r >= g && r >= b && r >= o) ? 1 : 0\ng = 0; b = 0");
    });
    crate::sections::band(ui, "Mix");
    crate::guide_ui::checkbox(ui, &mut p.unpremult, "unpremult").on_hover_text(t("The program sees the colours divided by the alpha; the result is multiplied again by the alpha it gives."));
    crate::knob(ui, &mut p.mix, 0.0..=1.0, "mix", 1.0);
    crate::guide_ui::checkbox(ui, &mut p.mask_invert, "invert mask");
    crate::sections::band(ui, "Kernel");
    let err_id = egui::Id::new("adam_expr_to_kernel_error");
    let mut out = None;
    if crate::guide_ui::button(ui, "Convert to Kernel")
        .on_hover_text(t("Replaces this node by a Kernel node running the same program in WGSL (loops, neighbouring pixels, several inputs become possible). Undo brings the Expression back."))
        .clicked()
    {
        match adam_engine::kernel::from_expression(&p.program, p.unpremult) {
            Ok(src) => {
                let mut kp = adam_engine::KernelParams::with_source(&src);
                kp.mix = p.mix;
                kp.mask_invert = p.mask_invert;
                ui.data_mut(|d| d.remove_temp::<String>(err_id));
                out = Some(Box::new(kp));
            }
            Err(e) => {
                ui.data_mut(|d| d.insert_temp(err_id, e));
            }
        }
    }
    if let Some(e) = ui.data(|d| d.get_temp::<String>(err_id)) {
        ui.colored_label(crate::theme::error(), fill(t("Not converted: {}"), &[&crate::i18n::t_dyn(&e)]));
    }
    out
}
