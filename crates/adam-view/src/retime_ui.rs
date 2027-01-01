//! Panels of VectorGenerator, Retime, TemporalSmooth and TimeOffset.

use crate::i18n::t;
use crate::{knob, knob_int};
use adam_engine::{RetimeParams, TemporalSmoothParams, VectorGenParams};
use eframe::egui;

/// TimeOffset: output frame f shows input frame f − offset.
pub fn timeoffset_panel(ui: &mut egui::Ui, offset: &mut i32, frame: i32) {
    crate::sections::band(ui, "Offset");
    let mut o = *offset as f32;
    if knob_int(ui, &mut o, -10000.0..=10000.0, &t("offset (frames)"), 0.0).on_hover_text(t("Output frame f shows input frame f − offset: −1000 brings frame 1001 to frame 1.")).changed() {
        *offset = o.round() as i32;
    }
    ui.weak(crate::i18n::fill(t("Here: input frame {}"), &[&frame.saturating_sub(*offset).to_string()]));
}

pub fn vectorgen_panel(ui: &mut egui::Ui, vp: &mut VectorGenParams) {
    crate::sections::band(ui, "Analysis");
    let mut d = vp.detail as f32;
    if knob_int(ui, &mut d, 240.0..=2048.0, &t("analysis width"), 960.0).on_hover_text(t("Width of the motion analysis in pixels: more is finer and slower.")).changed() {
        vp.detail = d.round().clamp(64.0, 4096.0) as u32;
    }
    ui.weak(t("Layer “forward”: motion to the next frame (x, y) and to the previous one (z, w), in pixels, Y up — for VectorBlur (standard preset)."));
}

pub fn retime_panel(ui: &mut egui::Ui, rp: &mut RetimeParams, frame: i32) {
    crate::sections::band(ui, "Timing");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "timing");
        for (id, label) in [("speed", "speed"), ("frame", "input frame")] {
            ui.selectable_value(&mut rp.timing, id.to_string(), t(label));
        }
    });
    if rp.timing == "frame" {
        knob(ui, &mut rp.input_frame, -1000.0..=10000.0, &t("input frame"), 1.0).on_hover_text(t("Input frame shown at this frame (animate it for a speed ramp)."));
    } else {
        knob(ui, &mut rp.speed, -4.0..=4.0, &t("speed"), 0.5).on_hover_text(t("0.5: half speed (twice as long), 2: twice as fast, negative: backwards."));
        let mut s = rp.start as f32;
        if knob_int(ui, &mut s, -1000.0..=10000.0, &t("start frame"), 1.0).on_hover_text(t("Frame where output and input coincide.")).changed() {
            rp.start = s.round() as i32;
        }
    }
    crate::sections::band(ui, "Method");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "method");
        for (id, label, tip) in [
            ("motion", "motion", "In-between frames built along the motion (optical flow)."),
            ("blend", "blend", "In-between frames cross-faded."),
            ("nearest", "nearest", "The nearest input frame, repeated."),
        ] {
            ui.selectable_value(&mut rp.method, id.to_string(), t(label)).on_hover_text(t(tip));
        }
    });
    if rp.method != "nearest" {
        crate::geo_ui::filter_combo(ui, "rt_filter", &mut rp.filter);
    }
    if rp.method == "motion" {
        let mut d = rp.detail as f32;
        if knob_int(ui, &mut d, 240.0..=2048.0, &t("analysis width"), 960.0).on_hover_text(t("Width of the motion analysis in pixels: more is finer and slower.")).changed() {
            rp.detail = d.round().clamp(64.0, 4096.0) as u32;
        }
    }
    ui.weak(crate::i18n::fill(t("Here: input time {}"), &[&format!("{:.3}", rp.source_time(frame))]));
}

/// `used`: the frames the image shown was averaged from, and how many a pixel used on average.
pub fn temporal_smooth_panel(ui: &mut egui::Ui, tp: &mut TemporalSmoothParams, used: Option<(usize, f32)>) {
    crate::sections::band(ui, "Frames");
    let mut r = tp.radius() as f32;
    if knob_int(ui, &mut r, 0.0..=adam_engine::temporal_smooth::MAX_RADIUS as f32, &t("frames each side"), 3.0)
        .on_hover_text(t("Frames averaged before and after each frame (3: seven in all; 0: the image as it is). Those before the first or after the last frame are left out."))
        .changed()
    {
        tp.radius = r.round().max(0.0) as u32;
    }
    crate::guide_ui::checkbox(ui, &mut tp.follow_motion, "follow motion")
        .on_hover_text(t("Brings the other frames onto this one along the motion (optical flow) before averaging. Off: averaged in place, for a still camera and subject."));
    if tp.follow_motion {
        let mut d = tp.detail as f32;
        if knob_int(ui, &mut d, 240.0..=4096.0, &t("analysis width"), TemporalSmoothParams::default().detail as f32).on_hover_text(t("Width of the motion analysis in pixels: more is finer and slower.")).changed() {
            tp.detail = d.round().clamp(64.0, 4096.0) as u32;
        }
    }
    crate::sections::band(ui, "Comparison");
    knob(ui, &mut tp.tolerance, 0.0..=0.2, &t("tolerance"), 0.035)
        .on_hover_text(t("How far an area of another frame may differ from this one and still count. Lower: less smoothing, nothing trails; higher: smoother, with a risk of trails behind what moves."));
    knob(ui, &mut tp.softness, 0.0..=20.0, &t("softness"), 3.0)
        .on_hover_text(t("Blur of the difference before it is judged, in pixels: the noise averages out and only real changes count. Larger for coarse noise, smaller to protect fine moving details."));
    crate::guide_ui::checkbox(ui, &mut tp.show_frames, "show frames used")
        .on_hover_text(t("Shows how many frames each pixel is averaged from instead of the image: white, all of them; dark, its own only. Turn it off before rendering."));
    if let Some((frames, average)) = used {
        ui.weak(crate::i18n::fill(t("Here: {} frames, {} used on average"), &[&frames, &format!("{average:.1}")]));
    }
    crate::sections::band(ui, "Mix");
    knob(ui, &mut tp.mix, 0.0..=1.0, &t("mix"), 1.0);
    crate::guide_ui::checkbox(ui, &mut tp.mask_invert, "invert mask");
}
