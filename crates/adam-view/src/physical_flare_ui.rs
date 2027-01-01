//! Physical Flare panel: the lens (library of real prescriptions), its aperture and the sensor,
//! the ghosts (coatings, sources) and the bloom / glare, as in Gear Render's camera.

use crate::i18n::t;
use crate::{knob, knob_int};
use adam_engine::physical_flare::camera::{Coating, SENSOR_PRESETS};
use adam_engine::physical_flare::lens::{LensDesign, LensGroup};
use adam_engine::{PhysicalFlareParams, PhysicalFlareQuality, PhysicalFlareView};
use eframe::egui;

pub fn panel(ui: &mut egui::Ui, lp: &mut PhysicalFlareParams) {
    crate::sections::band(ui, "View");
    let d = PhysicalFlareParams::default();
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "view");
        ui.selectable_value(&mut lp.view, PhysicalFlareView::Result, t("result"));
        ui.selectable_value(&mut lp.view, PhysicalFlareView::Ghosts, t("ghosts only"));
        ui.selectable_value(&mut lp.view, PhysicalFlareView::Bloom, t("bloom only"));
    });
    crate::theme::section(ui, t("Lens"), true, |ui| {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "lens");
            crate::combo::show(ui, egui::ComboBox::from_id_salt("lf_lens").width(260.0).selected_text(lp.flare.lens.label()).height(600.0), |ui| {
                for g in LensGroup::ALL {
                    ui.label(egui::RichText::new(t(g.label())).small().weak());
                    for l in LensDesign::all().filter(|l| l.group() == g) {
                        crate::combo::value(ui, &mut lp.flare.lens, l, l.label());
                    }
                }
            });
        });
        knob(ui, &mut lp.focal_length, 8.0..=300.0, "focal length (mm)", d.focal_length);
        knob(ui, &mut lp.f_stop, 0.95..=22.0, "f-stop", d.f_stop);
        let mut blades = lp.blades as f32;
        knob_int(ui, &mut blades, 0.0..=16.0, "aperture blades", d.blades as f32);
        lp.blades = blades.max(0.0) as u32;
        knob(ui, &mut lp.blade_rotation, 0.0..=180.0, "blade rotation", 0.0);
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "sensor");
            let cur = SENSOR_PRESETS.iter().find(|s| (s.1 - lp.sensor_width).abs() < 0.01).map_or(format!("{:.1} mm", lp.sensor_width), |s| s.0.to_string());
            crate::combo::show(ui, egui::ComboBox::from_id_salt("lf_sensor").selected_text(cur), |ui| {
                for s in SENSOR_PRESETS {
                    crate::combo::value(ui, &mut lp.sensor_width, s.1, s.0);
                }
            });
        });
        knob(ui, &mut lp.sensor_width, 4.0..=70.0, "sensor width (mm)", d.sensor_width);
    });
    crate::theme::section(ui, t("Ghosts"), true, |ui| {
        crate::guide_ui::checkbox(ui, &mut lp.flare.enabled, "ghosts");
        knob(ui, &mut lp.flare.intensity, 0.0..=20.0, "intensity", 1.0);
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "coating");
            crate::combo::show(ui, egui::ComboBox::from_id_salt("lf_coating").selected_text(t(lp.flare.coating.label())), |ui| {
                for c in Coating::ALL {
                    crate::combo::value(ui, &mut lp.flare.coating, c, t(c.label()));
                }
            });
        });
        crate::guide_ui::checkbox(ui, &mut lp.flare.varied_coatings, "varied coatings")
            .on_hover_text(t("Each surface's coating tuned to its own wavelength, as lens makers do: ghosts of different colours"));
        let mut sources = lp.flare.sources as f32;
        knob_int(ui, &mut sources, 1.0..=8.0, "sources", 4.0);
        lp.flare.sources = sources.clamp(1.0, 8.0) as u32;
    });
    crate::theme::section(ui, t("Bloom / glare"), false, |ui| {
        let b = &mut lp.bloom;
        crate::guide_ui::checkbox(ui, &mut b.enabled, "bloom");
        knob(ui, &mut b.intensity, 0.0..=10.0, "intensity", 1.0);
        knob(ui, &mut b.diffraction_scale, 0.1..=20.0, "diffraction scale", 1.0);
        knob(ui, &mut b.scatter, 0.0..=0.5, "scatter (veiling glare)", 0.02);
        knob(ui, &mut b.threshold, 0.0..=20.0, "threshold", 0.0);
        knob(ui, &mut b.knee, 0.0..=1.0, "knee", 0.5);
        let mut streaks = b.streaks as f32;
        knob_int(ui, &mut streaks, 0.0..=16.0, "streaks", 0.0);
        b.streaks = streaks.max(0.0) as u32;
        knob(ui, &mut b.streak_angle, 0.0..=180.0, "streak angle", 0.0);
        knob(ui, &mut b.streak_length, 0.0..=1.0, "streak length", 0.05);
        knob(ui, &mut b.streak_intensity, 0.0..=1.0, "streak intensity", 0.2);
    });
    crate::sections::band(ui, "Quality");
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "quality");
        ui.selectable_value(&mut lp.quality, PhysicalFlareQuality::Preview, t("preview"))
            .on_hover_text(t("Fast: on a large image, the bloom and the ghosts' light are computed smaller"));
        ui.selectable_value(&mut lp.quality, PhysicalFlareQuality::Final, t("final"))
            .on_hover_text(t("Nearly full resolution, slower; renders always use it"));
    });
    knob(ui, &mut lp.mix, 0.0..=1.0, "mix", 1.0);
    crate::guide_ui::checkbox(ui, &mut lp.mask_invert, "invert mask");
    ui.weak(t("Computed on the graphics card (on the processor when the card cannot)."));
}
