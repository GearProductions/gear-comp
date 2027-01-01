//! Digital Film node panel: the four GearFilm tabs (Film, Print, Retouch,
//! Effects), same settings and same ranges; the film stock chosen in its module (the library of
//! presets is gone from the panel: they stay reachable for the assistant and the tests).

use crate::gutter::Gutter;
use crate::i18n::{french, t};
use crate::knob;
use adam_engine::dfilm::{film, grain, post::TONING_STYLES, DigitalFilmParams};
use eframe::egui;

const TABS: [&str; 4] = ["Film", "Print", "Retouch", "Effects"];

/// Film stock categories, in GearFilm order.
const CATEGORIES: [(&str, &str); 10] = [
    ("color_negative", "Color negative"),
    ("color_slide", "Color slide"),
    ("bw", "Black & white"),
    ("infrared_bw", "Infrared B&W"),
    ("instant_color", "Instant color"),
    ("instant_bw", "Instant B&W"),
    ("creative", "Creative processes"),
    ("cinema", "Cinema (color)"),
    ("cinema_bw", "Cinema (B&W)"),
    ("historical", "Historical emulsions"),
];

const MEDIA: [(&str, &str); 9] = [
    ("paper_color", "Glossy color paper (RA-4)"),
    ("cine_kodak", "Cinema print film, 2383 type"),
    ("cine_kodak_premier", "Cinema print film, 2393 type (Premier)"),
    ("cine_fuji", "Cinema print film, 3513DI type"),
    ("cine_fuji_3514", "Cinema print film, 3514DI type"),
    ("paper_bw_neutral", "B&W fiber paper, neutral"),
    ("paper_bw_warm", "B&W paper, warm tone"),
    ("cine_bw", "Cinema B&W print film, 2302 type"),
    ("cineon_log", "Cineon log (flat, to grade)"),
];

const BW_FILTERS: [(&str, &str); 9] = [
    ("none", "None"),
    ("yellow", "Yellow (Wratten 8)"),
    ("yellow_green", "Yellow-green (Wratten 11)"),
    ("deep_yellow", "Deep yellow (Wratten 15)"),
    ("orange", "Orange (Wratten 21)"),
    ("red", "Red (Wratten 25)"),
    ("deep_red", "Deep red (Wratten 29)"),
    ("green", "Green (Wratten 58)"),
    ("blue", "Blue (Wratten 47)"),
];

const HSL_COLORS: [&str; 7] = ["master", "red", "yellow", "green", "cyan", "blue", "magenta"];
const HSL_LABELS: [&str; 7] = ["Master", "Red", "Yellow", "Green", "Cyan", "Blue", "Magenta"];

/// Framed section, enabled by its checkbox (like GearFilm modules).
fn module(ui: &mut egui::Ui, title: &'static str, enabled: Option<&mut bool>, body: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        let on = match enabled {
            Some(e) => {
                ui.checkbox(e, egui::RichText::new(t(title)).strong());
                *e
            }
            None => {
                ui.label(egui::RichText::new(t(title)).strong());
                true
            }
        };
        ui.add_enabled_ui(on, body);
    });
    ui.add_space(4.0);
}

fn stock_label(id: &str) -> String {
    film::stock(id).map(|s| s.name.clone()).unwrap_or_else(|| id.to_string())
}

/// Film stock menu by category; returns the chosen identifier.
fn stock_menu(ui: &mut egui::Ui, current: &str, extra: Option<(&'static str, &'static str)>) -> Option<String> {
    let mut pick = None;
    let label = match extra {
        Some((id, lab)) if id == current => t(lab).to_string(),
        _ => stock_label(current),
    };
    ui.menu_button(label, |ui| {
        if let Some((id, lab)) = extra {
            if ui.button(t(lab)).clicked() {
                pick = Some(id.to_string());
                ui.close();
            }
            ui.separator();
        }
        let all = film::stocks();
        for (cat, cat_label) in CATEGORIES {
            let mut list: Vec<_> = all.values().filter(|s| s.category == cat).collect();
            if list.is_empty() {
                continue;
            }
            list.sort_by(|a, b| a.name.cmp(&b.name));
            ui.menu_button(t(cat_label), |ui| {
                egui::ScrollArea::vertical().max_height(480.0).show_gutter(ui, |ui| {
                    for s in list {
                        if ui.selectable_label(s.id == current, &s.name).on_hover_text(s.notes_in(french())).clicked() {
                            pick = Some(s.id.clone());
                            ui.close();
                        }
                    }
                });
            });
        }
    });
    pick
}

fn combo(ui: &mut egui::Ui, id: &str, label: &'static str, value: &mut String, items: &[(&'static str, &'static str)]) {
    ui.horizontal(|ui| {
        ui.label(t(label));
        let cur = items.iter().find(|(k, _)| *k == value.as_str()).map(|(_, l)| t(l).to_string()).unwrap_or_else(|| value.clone());
        crate::combo::show(ui, egui::ComboBox::from_id_salt(id).selected_text(cur), |ui| {
            for (k, l) in items {
                crate::combo::value(ui, value, k.to_string(), t(l));
            }
        });
    });
}

pub fn dfilm_panel(ui: &mut egui::Ui, dp: &mut DigitalFilmParams) {
    crate::sections::band(ui, "Film");
    // Grain node: only the grain (choice of the film stock whose grain it uses)
    if dp.grain_only {
        let d = DigitalFilmParams::grain_node();
        grain_module(ui, dp, &d, false);
        ui.weak(t("The grain of the chosen film stock; the image stays as the viewer shows it."));
        return;
    }
    let d = DigitalFilmParams::default();
    let tab_id = ui.make_persistent_id("dfilm_tab");
    let mut tab = ui.data(|m| m.get_temp::<usize>(tab_id)).unwrap_or(0);
    ui.horizontal(|ui| {
        for (i, name) in TABS.iter().enumerate() {
            ui.selectable_value(&mut tab, i, t(name));
        }
    });
    ui.data_mut(|m| m.insert_temp(tab_id, tab));
    ui.separator();
    match tab {
        0 => film_tab(ui, dp, &d),
        1 => print_tab(ui, dp, &d),
        2 => retouch_tab(ui, dp, &d),
        _ => effects_tab(ui, dp, &d),
    }
}

fn film_tab(ui: &mut egui::Ui, dp: &mut DigitalFilmParams, d: &DigitalFilmParams) {
    module(ui, "Exposure", None, |ui| {
        // always the display-referred chain (linear mode is only for parity tests)
        dp.display_mode = true;
        knob(ui, &mut dp.exposure, -3.0..=3.0, t("Exposure (stops)"), d.exposure);
    });
    let f = &mut dp.film;
    module(ui, "Film stock", Some(&mut f.enabled), |ui| {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "Stock");
            if let Some(id) = stock_menu(ui, &f.stock, None) {
                f.stock = id;
            }
        });
        if let Some(s) = film::stock(&f.stock) {
            if !s.notes.is_empty() {
                ui.weak(s.notes_in(french()));
            }
        }
        crate::guide_ui::checkbox(ui, &mut f.curve, "Film curve (tones and colours)")
            .on_hover_text(t("Off: the image stays as the viewer shows it; the film only adds its grain, halation, softness (and black and white)"));
        knob(ui, &mut f.intensity, 0.0..=200.0, t("Intensity %"), d.film.intensity);
        knob(ui, &mut f.push, -2.0..=2.0, t("Push / Pull (stops)"), d.film.push);
    });
    let b = &mut dp.bloom;
    module(ui, "Bloom", Some(&mut b.enabled), |ui| {
        knob(ui, &mut b.amount, 0.0..=100.0, t("Amount"), d.bloom.amount);
        knob(ui, &mut b.threshold, 0.0..=100.0, t("Highlights"), d.bloom.threshold);
        knob(ui, &mut b.radius, 0.0..=100.0, t("Diffusion"), d.bloom.radius);
        knob(ui, &mut b.saturation, 0.0..=100.0, t("Saturation"), d.bloom.saturation);
    });
    let h = &mut dp.halation;
    module(ui, "Halation", Some(&mut h.enabled), |ui| {
        knob(ui, &mut h.amount, 0.0..=100.0, t("Amount"), d.halation.amount);
        knob(ui, &mut h.threshold, 0.0..=100.0, t("Source limiter"), d.halation.threshold);
        knob(ui, &mut h.radius, 0.0..=100.0, t("Local diffusion"), d.halation.radius);
        knob(ui, &mut h.spread, 0.0..=100.0, t("Wide veil"), d.halation.spread);
        knob(ui, &mut h.hue, 0.0..=100.0, t("Hue (red to orange)"), d.halation.hue);
        crate::guide_ui::checkbox(ui, &mut h.no_remjet, "No anti-halation layer (rem-jet)");
    });
    let bf = &mut dp.bw_filter;
    module(ui, "B&W color filter", Some(&mut bf.enabled), |ui| {
        let items: Vec<(&'static str, &'static str)> = BW_FILTERS.iter().map(|(k, l)| (*k, *l)).collect();
        combo(ui, "dfilm_bwf", "Filter", &mut bf.filter, &items);
        knob(ui, &mut bf.intensity, 0.0..=200.0, t("Intensity %"), d.bw_filter.intensity);
    });
    let mx = &mut dp.bw_mixer;
    module(ui, "B&W mixer", Some(&mut mx.enabled), |ui| {
        knob(ui, &mut mx.red, -100.0..=100.0, t("Red"), 0.0);
        knob(ui, &mut mx.yellow, -100.0..=100.0, t("Yellow"), 0.0);
        knob(ui, &mut mx.green, -100.0..=100.0, t("Green"), 0.0);
        knob(ui, &mut mx.cyan, -100.0..=100.0, t("Cyan"), 0.0);
        knob(ui, &mut mx.blue, -100.0..=100.0, t("Blue"), 0.0);
        knob(ui, &mut mx.magenta, -100.0..=100.0, t("Magenta"), 0.0);
    });
    grain_module(ui, dp, d, true);
}

/// Grain module (Digital Film and Grain node); `from_film`: "the film stock's one" choice.
fn grain_module(ui: &mut egui::Ui, dp: &mut DigitalFilmParams, d: &DigitalFilmParams, from_film: bool) {
    let anim = &mut dp.animate_grain;
    let g = &mut dp.grain;
    module(ui, "Grain", Some(&mut g.enabled), |ui| {
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "Type");
            if let Some(id) = stock_menu(ui, &g.source, from_film.then_some(("film", "From the film stock"))) {
                g.source = id;
            }
        });
        knob(ui, &mut g.intensity, 0.0..=200.0, t("Intensity %"), d.grain.intensity);
        knob(ui, &mut g.size, 0.5..=4.0, t("Size ×"), d.grain.size);
        let mut fmts: Vec<(&str, &str)> = grain::FORMATS.iter().map(|(n, _)| (*n, *n)).collect();
        fmts.push(("custom", "Custom"));
        combo(ui, "dfilm_fmt", "Film format", &mut g.format, &fmts);
        if g.format == "custom" {
            knob(ui, &mut g.custom_mm, 2.0..=300.0, t("Long side (mm)"), d.grain.custom_mm);
        }
        crate::guide_ui::checkbox(ui, &mut g.mono, "Monochrome");
        ui.horizontal(|ui| {
            crate::guide_ui::label(ui, "Seed");
            crate::numfield::add(ui, egui::DragValue::new(&mut g.seed).range(0..=9999));
            ui.checkbox(anim, t("Animated (one seed per frame)"));
        });
    });
}

fn print_tab(ui: &mut egui::Ui, dp: &mut DigitalFilmParams, d: &DigitalFilmParams) {
    let c = &mut dp.compression;
    module(ui, "Highlight compression", Some(&mut c.enabled), |ui| {
        knob(ui, &mut c.impact, 0.0..=100.0, t("Impact"), d.compression.impact);
        knob(ui, &mut c.white_point, 50.0..=120.0, t("White point"), d.compression.white_point);
        knob(ui, &mut c.range, 0.0..=100.0, t("Range"), d.compression.range);
        knob(ui, &mut c.color_density, 0.0..=100.0, t("Color density"), d.compression.color_density);
    });
    let e = &mut dp.expand;
    module(ui, "Black and white points", Some(&mut e.enabled), |ui| {
        knob(ui, &mut e.blacks, -20.0..=30.0, t("Black"), d.expand.blacks);
        knob(ui, &mut e.whites, 30.0..=120.0, t("White"), d.expand.whites);
        combo(ui, "dfilm_exp", "Mode", &mut e.mode, &[("color", "Color"), ("luma", "Luminance (saturation kept)")]);
    });
    let p = &mut dp.print;
    module(ui, "Print", Some(&mut p.enabled), |ui| {
        combo(ui, "dfilm_media", "Medium", &mut p.media, &MEDIA);
        knob(ui, &mut p.exposure, -2.0..=2.0, t("Exposure (stops)"), d.print.exposure);
        knob(ui, &mut p.contrast, -50.0..=50.0, t("Contrast"), d.print.contrast);
        knob(ui, &mut p.density, -100.0..=100.0, t("Color density"), d.print.density);
        knob(ui, &mut p.saturation, 0.0..=100.0, t("Saturation %"), d.print.saturation);
        knob(ui, &mut p.silver, 0.0..=100.0, t("Silver retention (bleach bypass) %"), d.print.silver);
    });
    let h = &mut dp.color_head;
    module(ui, "Color head and print toning", Some(&mut h.enabled), |ui| {
        knob(ui, &mut h.yellow, -50.0..=50.0, t("Yellow (+) / Blue (-)"), 0.0);
        knob(ui, &mut h.magenta, -50.0..=50.0, t("Magenta (+) / Green (-)"), 0.0);
        knob(ui, &mut h.cyan, -50.0..=50.0, t("Cyan (+) / Red (-)"), 0.0);
        crate::guide_ui::checkbox(ui, &mut h.preserve, "Compensate exposure");
        knob(ui, &mut h.tone_shadows, -100.0..=100.0, t("Shadows toning (cool to warm)"), 0.0);
        knob(ui, &mut h.tone_midtones, -100.0..=100.0, t("Midtones toning"), 0.0);
        knob(ui, &mut h.tone_highlights, -100.0..=100.0, t("Highlights toning"), 0.0);
    });
}

fn retouch_tab(ui: &mut egui::Ui, dp: &mut DigitalFilmParams, d: &DigitalFilmParams) {
    let c = &mut dp.contrast;
    module(ui, "Contrast", Some(&mut c.enabled), |ui| {
        knob(ui, &mut c.global, -100.0..=100.0, t("Global"), 0.0);
        knob(ui, &mut c.highlights, -100.0..=100.0, t("Highlights"), 0.0);
        knob(ui, &mut c.midtones, -100.0..=100.0, t("Midtones"), 0.0);
        knob(ui, &mut c.shadows, -100.0..=100.0, t("Shadows"), 0.0);
        knob(ui, &mut c.micro, -100.0..=100.0, t("Micro-contrast"), 0.0);
    });
    let s = &mut dp.color;
    module(ui, "Color", Some(&mut s.enabled), |ui| {
        knob(ui, &mut s.saturation, -100.0..=100.0, t("Saturation"), 0.0);
        knob(ui, &mut s.vibrance, -100.0..=100.0, t("Vibrance"), 0.0);
    });
    let hsl = &mut dp.hsl;
    module(ui, "Hue / Saturation / Lightness", Some(&mut hsl.enabled), |ui| {
        let id = ui.make_persistent_id("dfilm_hsl");
        let mut sel = ui.data(|m| m.get_temp::<usize>(id)).unwrap_or(0);
        ui.horizontal_wrapped(|ui| {
            for (i, lab) in HSL_LABELS.iter().enumerate() {
                ui.selectable_value(&mut sel, i, t(lab));
            }
        });
        ui.data_mut(|m| m.insert_temp(id, sel));
        let e = hsl.colors.entry(HSL_COLORS[sel].to_string()).or_default();
        knob(ui, &mut e.h, -30.0..=30.0, t("Hue"), 0.0);
        knob(ui, &mut e.s, -100.0..=100.0, t("Saturation"), 0.0);
        knob(ui, &mut e.l, -100.0..=100.0, t("Lightness"), 0.0);
    });
    let tc = &mut dp.tone_curve;
    module(ui, "Curve (gamma)", Some(&mut tc.enabled), |ui| {
        knob(ui, &mut tc.master, 0.5..=2.0, t("Global"), 1.0);
        knob(ui, &mut tc.red, 0.5..=2.0, t("Red"), 1.0);
        knob(ui, &mut tc.green, 0.5..=2.0, t("Green"), 1.0);
        knob(ui, &mut tc.blue, 0.5..=2.0, t("Blue"), 1.0);
        knob(ui, &mut tc.fade, 0.0..=100.0, t("Faded blacks"), 0.0);
    });
    let to = &mut dp.toning;
    module(ui, "Toning", Some(&mut to.enabled), |ui| {
        combo(ui, "dfilm_tmode", "Mode", &mut to.mode, &[("single", "Single toning"), ("split", "Split toning")]);
        if to.mode == "split" {
            knob(ui, &mut to.hl_hue, 0.0..=360.0, t("Highlights hue °"), d.toning.hl_hue);
            knob(ui, &mut to.hl_sat, 0.0..=100.0, t("Highlights saturation"), d.toning.hl_sat);
            knob(ui, &mut to.sh_hue, 0.0..=360.0, t("Shadows hue °"), d.toning.sh_hue);
            knob(ui, &mut to.sh_sat, 0.0..=100.0, t("Shadows saturation"), d.toning.sh_sat);
            knob(ui, &mut to.balance, -100.0..=100.0, t("Balance"), 0.0);
        } else {
            let styles: Vec<(&str, &str)> = TONING_STYLES.iter().map(|s| (*s, *s)).collect();
            combo(ui, "dfilm_tstyle", "Style", &mut to.style, &styles);
        }
        knob(ui, &mut to.intensity, 0.0..=100.0, t("Intensity %"), d.toning.intensity);
    });
}

fn effects_tab(ui: &mut egui::Ui, dp: &mut DigitalFilmParams, d: &DigitalFilmParams) {
    let b = &mut dp.blur;
    module(ui, "Lens blur", Some(&mut b.enabled), |ui| {
        combo(ui, "dfilm_blur", "Mode", &mut b.mode, &[("vignette", "Vignetted blur"), ("softfocus", "Soft focus")]);
        knob(ui, &mut b.radius, 0.0..=100.0, t("Radius"), d.blur.radius);
        if b.mode != "softfocus" {
            knob(ui, &mut b.size, 20.0..=200.0, t("Size"), d.blur.size);
            knob(ui, &mut b.roundness, 0.0..=100.0, t("Roundness"), d.blur.roundness);
            knob(ui, &mut b.transition, 0.0..=100.0, t("Transition"), d.blur.transition);
        }
        knob(ui, &mut b.blend, 0.0..=100.0, t("Blend %"), d.blur.blend);
    });
    let v = &mut dp.vignette;
    module(ui, "Vignette", Some(&mut v.enabled), |ui| {
        knob(ui, &mut v.amount, -100.0..=100.0, t("Amount"), d.vignette.amount);
        knob(ui, &mut v.midfield, 0.0..=100.0, t("Midfield"), d.vignette.midfield);
        knob(ui, &mut v.roundness, 0.0..=100.0, t("Roundness"), d.vignette.roundness);
        knob(ui, &mut v.transition, 0.0..=100.0, t("Transition"), d.vignette.transition);
    });
    let lk = &mut dp.light_leak;
    module(ui, "Light leak", Some(&mut lk.enabled), |ui| {
        combo(ui, "dfilm_lkpos", "Position", &mut lk.position, &[("left", "Left"), ("right", "Right"), ("top", "Top"), ("bottom", "Bottom"), ("random", "Random")]);
        combo(ui, "dfilm_lkstyle", "Style", &mut lk.style, &[("warm", "Warm"), ("red", "Red"), ("golden", "Golden"), ("magenta", "Magenta"), ("cool", "Cool")]);
        knob(ui, &mut lk.opacity, 0.0..=100.0, t("Opacity %"), d.light_leak.opacity);
        seed(ui, &mut lk.seed);
    });
    let tx = &mut dp.texture;
    module(ui, "Texture", Some(&mut tx.enabled), |ui| {
        combo(ui, "dfilm_tex", "Kind", &mut tx.kind, &[("dust", "Dust"), ("scratches", "Scratches"), ("paper", "Paper"), ("stains", "Stains"), ("plate", "Glass plate")]);
        knob(ui, &mut tx.opacity, 0.0..=100.0, t("Opacity %"), d.texture.opacity);
        seed(ui, &mut tx.seed);
    });
    let fr = &mut dp.frame;
    module(ui, "Frame", Some(&mut fr.enabled), |ui| {
        combo(ui, "dfilm_frame", "Kind", &mut fr.kind, &[("35mm", "35 mm film"), ("instant", "Instant"), ("darkroom", "Filed carrier"), ("white", "White border"), ("rounded", "Rounded corners")]);
        if fr.kind != "rounded" {
            crate::guide_ui::checkbox(ui, &mut fr.outside, "Outside the image (enlarges the format)");
        }
        knob(ui, &mut fr.scale, 0.3..=2.5, t("Scale"), d.frame.scale);
        if fr.kind == "35mm" {
            ui.horizontal(|ui| {
                crate::guide_ui::label(ui, "Edge marking");
                ui.text_edit_singleline(&mut fr.label);
            });
        }
        if fr.kind == "darkroom" {
            seed(ui, &mut fr.seed);
        }
    });
}

fn seed(ui: &mut egui::Ui, v: &mut u32) {
    ui.horizontal(|ui| {
        crate::guide_ui::label(ui, "Seed");
        crate::numfield::add(ui, egui::DragValue::new(v).range(0..=9999));
    });
}
