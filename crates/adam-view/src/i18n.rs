//! Interface language. Gear Comp is written in English; French, Spanish, Simplified and Traditional
//! Chinese and Japanese are options in Settings.
//!
//! Every user-visible string goes through `t("English text")`, which returns its translation in
//! the selected language: the French dictionaries in `i18n/fr_*.rs`, one per group of source
//! files, and for the other languages the same groups in `i18n/<language>/` (the same English
//! keys). Strings with values use `{}` placeholders filled by `fill`:
//! `fill(t("Baked in {} s"), &[&secs])`. A string missing from the dictionaries stays English.

mod fr_graph;
mod fr_bgrender;
mod fr_main;
mod fr_menus;
mod fr_misc;
mod fr_dfilm;
mod fr_engine;
mod fr_expr;
mod fr_nodes;
mod fr_ocio;
mod fr_pipeline;
mod fr_platform;
mod fr_render;
mod fr_script;
mod fr_viewer;
mod fr_view3d;
mod fr_viewer2d;
mod fr_warp;
mod fr_text;
mod fr_kernel;
mod fr_keymap;
mod fr_lightmix;
mod fr_groups;
mod fr_links;
mod fr_compare;
mod fr_robust;
mod fr_beta;
mod fr_reports;
mod fr_update;
mod fr_workflow;
mod fr_paint;
mod fr_autosave;
mod fr_badges;
mod fr_matte;
mod fr_aicrypto;
mod fr_track;
mod fr_viewers;
mod fr_camtrack;
mod fr_ofx;
mod fr_addons;
mod fr_addons_ai;
mod fr_diskcache;
mod fr_layout;
mod fr_bookmarks;
mod fr_dopesheet;
mod fr_tabs;
mod fr_files;
mod fr_stereo;
mod fr_models;
mod es;
mod ja;
mod zh_hans;
mod zh_hant;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::LazyLock;

/// An interface language.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lang {
    En,
    Fr,
    Es,
    ZhHans,
    ZhHant,
    Ja,
}

/// The languages offered: (language, its code in the preferences, its name in itself).
pub const LANGS: [(Lang, &str, &str); 6] = [
    (Lang::En, "en", "English"),
    (Lang::Fr, "fr", "Français"),
    (Lang::Es, "es", "Español"),
    (Lang::ZhHans, "zh-Hans", "简体中文"),
    (Lang::ZhHant, "zh-Hant", "繁體中文"),
    (Lang::Ja, "ja", "日本語"),
];

/// The interface language: its place in `LANGS`.
#[cfg(not(test))]
static LANG: AtomicU8 = AtomicU8::new(0);
// each test runs in a thread of its own: one that changes the language leaves the others in English
#[cfg(test)]
thread_local! {
    static LANG: AtomicU8 = const { AtomicU8::new(0) };
}

#[cfg(not(test))]
fn with_lang<T>(f: impl FnOnce(&AtomicU8) -> T) -> T {
    f(&LANG)
}
#[cfg(test)]
fn with_lang<T>(f: impl FnOnce(&AtomicU8) -> T) -> T {
    LANG.with(f)
}

/// Every dictionary, in lookup order.
const DICTIONARIES: &[&[(&str, &str)]] = &[
    fr_main::PAIRS,
    fr_graph::PAIRS,
    fr_menus::PAIRS,
    fr_misc::PAIRS,
    fr_dfilm::PAIRS,
    fr_engine::PAIRS,
    fr_expr::PAIRS,
    fr_nodes::PAIRS,
    fr_ocio::PAIRS,
    fr_pipeline::PAIRS,
    fr_platform::PAIRS,
    fr_render::PAIRS,
    fr_script::PAIRS,
    fr_viewer::PAIRS,
    fr_view3d::PAIRS,
    fr_viewer2d::PAIRS,
    fr_warp::PAIRS,
    fr_text::PAIRS,
    fr_kernel::PAIRS,
    fr_keymap::PAIRS,
    fr_lightmix::PAIRS,
    fr_links::PAIRS,
    fr_groups::PAIRS,
    fr_compare::PAIRS,
    fr_robust::PAIRS,
    fr_beta::PAIRS,
    fr_reports::PAIRS,
    fr_update::PAIRS,
    fr_workflow::PAIRS,
    fr_paint::PAIRS,
    fr_autosave::PAIRS,
    fr_badges::PAIRS,
    fr_bgrender::PAIRS,
    fr_matte::PAIRS,
    fr_aicrypto::PAIRS,
    fr_track::PAIRS,
    fr_viewers::PAIRS,
    fr_camtrack::PAIRS,
    fr_ofx::PAIRS,
    fr_addons::PAIRS,
    fr_addons_ai::PAIRS,
    fr_diskcache::PAIRS,
    fr_layout::PAIRS,
    fr_bookmarks::PAIRS,
    fr_dopesheet::PAIRS,
    fr_tabs::PAIRS,
    fr_files::PAIRS,
    fr_stereo::PAIRS,
    fr_models::PAIRS,
];


/// One language's translations: English text → its translation, and the entries with values
/// (`{}`), longest literal text first: the templates `t_dyn` recognizes in a finished message.
struct Dictionary {
    map: HashMap<&'static str, &'static str>,
    templates: Vec<(Vec<&'static str>, &'static str)>,
}

impl Dictionary {
    fn new(groups: &[&[(&'static str, &'static str)]]) -> Self {
        let map: HashMap<&str, &str> = groups.iter().flat_map(|p| p.iter().copied()).collect();
        let mut templates: Vec<(Vec<&str>, &str)> = map.iter().filter(|(en, _)| en.contains("{}")).map(|(en, tr)| (en.split("{}").collect(), *tr)).collect();
        templates.retain(|(parts, _)| parts.iter().map(|p| p.len()).sum::<usize>() >= 3);
        templates.sort_by_key(|(parts, _)| std::cmp::Reverse(parts.iter().map(|p| p.len()).sum::<usize>()));
        Dictionary { map, templates }
    }
}

static FR_DICT: LazyLock<Dictionary> = LazyLock::new(|| Dictionary::new(DICTIONARIES));
static ES_DICT: LazyLock<Dictionary> = LazyLock::new(|| Dictionary::new(es::DICTIONARIES));
static ZH_HANS_DICT: LazyLock<Dictionary> = LazyLock::new(|| Dictionary::new(zh_hans::DICTIONARIES));
static ZH_HANT_DICT: LazyLock<Dictionary> = LazyLock::new(|| Dictionary::new(zh_hant::DICTIONARIES));
static JA_DICT: LazyLock<Dictionary> = LazyLock::new(|| Dictionary::new(ja::DICTIONARIES));

/// The French dictionary: every English text of the interface is one of its keys.
static FR: LazyLock<&'static HashMap<&'static str, &'static str>> = LazyLock::new(|| &FR_DICT.map);

/// The selected language's dictionary (none for English).
fn dictionary() -> Option<&'static Dictionary> {
    Some(match lang() {
        Lang::En => return None,
        Lang::Fr => &FR_DICT,
        Lang::Es => &ES_DICT,
        Lang::ZhHans => &ZH_HANS_DICT,
        Lang::ZhHant => &ZH_HANT_DICT,
        Lang::Ja => &JA_DICT,
    })
}

/// Interface language, by its code in the preferences ("en", the default, "fr", "es",
/// "zh-Hans", "zh-Hant", "ja"); an unknown code is English.
pub fn set_language(code: &str) {
    let i = LANGS.iter().position(|(_, c, _)| *c == code).unwrap_or(0);
    with_lang(|l| l.store(i as u8, Ordering::Relaxed));
}

/// The interface language's code ("en", "fr"…).
pub fn code() -> &'static str {
    LANGS.get(with_lang(|l| l.load(Ordering::Relaxed)) as usize).map_or("en", |l| l.1)
}

/// The interface language.
pub fn lang() -> Lang {
    LANGS.get(with_lang(|l| l.load(Ordering::Relaxed)) as usize).map_or(Lang::En, |l| l.0)
}

pub fn french() -> bool {
    lang() == Lang::Fr
}

/// Whether numbers are written with a decimal comma in the interface language.
pub fn decimal_comma() -> bool {
    matches!(lang(), Lang::Fr | Lang::Es)
}

/// The English text `en` in the interface language.
pub fn t(en: &'static str) -> &'static str {
    match dictionary() {
        Some(d) => d.map.get(en).copied().unwrap_or(en),
        None => en,
    }
}

/// A message written outside the interface (engine, render, studio server), in English: its
/// translation, the values of its `{}` taken from the message itself
/// ("{}: sequence not found" → "{} : séquence introuvable").
pub fn t_dyn(msg: &str) -> String {
    let Some(d) = dictionary() else {
        return msg.to_string();
    };
    if let Some(tr) = d.map.get(msg) {
        return tr.to_string();
    }
    for (parts, tr) in d.templates.iter() {
        if let Some(values) = match_template(parts, msg) {
            return fill(tr, &values.iter().map(|v| v as &dyn std::fmt::Display).collect::<Vec<_>>());
        }
    }
    msg.to_string()
}

/// The values of `msg` in the places of the template's `{}` (template split at its `{}`).
fn match_template<'a>(parts: &[&str], msg: &'a str) -> Option<Vec<&'a str>> {
    let (first, last) = (parts.first()?, parts.last()?);
    if parts.len() < 2 || !msg.starts_with(first) || !msg.ends_with(last) || msg.len() < first.len() + last.len() {
        return None;
    }
    let body = &msg[first.len()..msg.len() - last.len()];
    let mut values = Vec::new();
    let mut rest = body;
    for p in &parts[1..parts.len() - 1] {
        let i = rest.find(p)?;
        values.push(&rest[..i]);
        rest = &rest[i + p.len()..];
    }
    values.push(rest);
    Some(values)
}

/// The French of `en` whatever the interface language (`en` when the dictionary has none):
/// the opening screen follows Windows' language, as its image.
pub fn french_of(en: &'static str) -> &'static str {
    FR.get(en).copied().unwrap_or(en)
}

/// Like `t`, for a short word whose translation depends on where it is shown (`ctx`): the
/// dictionary key is `"ctx|English"` (e.g. the "Render" menu is "Rendu", the button "Rendre").
pub fn tc(ctx: &str, en: &'static str) -> &'static str {
    let Some(d) = dictionary() else {
        return en;
    };
    d.map.get(format!("{ctx}|{en}").as_str()).copied().unwrap_or_else(|| t(en))
}

/// Fills the `{}` placeholders of `template` in order (after translation, so the French text
/// can place them differently: `{}` stay in the same order).
pub fn fill(template: &str, args: &[&dyn std::fmt::Display]) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    for a in args {
        match rest.find("{}") {
            Some(i) => {
                out.push_str(&rest[..i]);
                out.push_str(&a.to_string());
                rest = &rest[i + 2..];
            }
            None => break,
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_with_values() {
        set_language("fr");
        assert_eq!(t_dyn("X:/a.####.exr: sequence not found"), "X:/a.####.exr : séquence introuvable");
        assert_eq!(t_dyn("channel “Z” not found in “depth”"), "canal introuvable « Z » dans « depth »");
        assert_eq!(t_dyn("frame rate"), "cadence");
        assert_eq!(t_dyn("unknown text"), "unknown text");
        set_language("en");
        assert_eq!(t_dyn("X:/a.exr: sequence not found"), "X:/a.exr: sequence not found");
    }

    #[test]
    fn fill_in_order() {
        assert_eq!(fill("Baked in {} s — {}", &[&12, &"a.exr"]), "Baked in 12 s — a.exr");
    }

    /// The same English text never gets two different French translations (the dictionaries
    /// share one map), and the caustics bake is never called "cuisson".
    #[test]
    fn dictionaries_consistent() {
        let mut seen: HashMap<&str, &str> = HashMap::new();
        let mut bad = Vec::new();
        for (en, fr) in DICTIONARIES.iter().flat_map(|p| p.iter()) {
            if let Some(prev) = seen.insert(en, fr) {
                if prev != *fr {
                    bad.push(format!("“{en}”: “{prev}” / “{fr}”"));
                }
            }
            let low = fr.to_lowercase();
            if low.contains("cuisson") || low.contains("cuire") {
                bad.push(format!("cuisson: {fr}"));
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// Every other language has exactly the French dictionaries' English texts, one translation
    /// for each (the same text in two groups is translated once), with the same placeholders,
    /// none left empty.
    #[test]
    fn every_language_has_every_text() {
        let fr: std::collections::BTreeSet<&str> = DICTIONARIES.iter().flat_map(|p| p.iter().map(|(en, _)| *en)).collect();
        for (name, groups) in [("es", es::DICTIONARIES), ("zh-Hans", zh_hans::DICTIONARIES), ("zh-Hant", zh_hant::DICTIONARIES), ("ja", ja::DICTIONARIES)] {
            let mut bad = Vec::new();
            let mut seen: HashMap<&str, &str> = HashMap::new();
            for (en, tr) in groups.iter().flat_map(|p| p.iter()) {
                if seen.insert(en, tr).is_some_and(|prev| prev != *tr) {
                    bad.push(format!("two translations: {en:?}"));
                }
                if tr.trim().is_empty() {
                    bad.push(format!("empty: {en:?}"));
                }
                if en.matches("{}").count() != tr.matches("{}").count() {
                    bad.push(format!("placeholders: {en:?} / {tr:?}"));
                }
            }
            let keys: std::collections::BTreeSet<&str> = seen.keys().copied().collect();
            bad.extend(fr.difference(&keys).map(|en| format!("missing: {en:?}")));
            bad.extend(keys.difference(&fr).map(|en| format!("not in the French dictionaries: {en:?}")));
            assert!(bad.is_empty(), "{name}:\n{}", bad.join("\n"));
        }
    }

    /// The language codes of the preferences pick their language; an unknown one is English.
    #[test]
    fn language_codes() {
        set_language("zh-Hant");
        assert_eq!(lang(), Lang::ZhHant);
        set_language("ja");
        assert_eq!(lang(), Lang::Ja);
        set_language("xx");
        assert_eq!(lang(), Lang::En);
        assert_eq!(t("File"), "File");
    }

    /// Every French dictionary entry keeps the placeholders of its English text.
    #[test]
    fn placeholders_match() {
        for (en, fr) in DICTIONARIES.iter().flat_map(|p| p.iter()) {
            assert_eq!(en.matches("{}").count(), fr.matches("{}").count(), "{en} / {fr}");
        }
    }

    /// Every text written in a `t("…")`, `tc("…", "…")` or `guide_ui::<helper>(ui, …, "…")` call
    /// of this crate has its French entry (a text without a letter, "/" or "✕", needs none).
    #[test]
    fn every_text_has_its_french() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut missing = Vec::new();
        for file in rust_files(&src) {
            if file.starts_with(src.join("i18n")) {
                continue;
            }
            let text = std::fs::read_to_string(&file).unwrap();
            let text = before_test_modules(&text);
            for (line, key) in text_keys(text) {
                if key.chars().any(|c| c.is_ascii_alphabetic()) && !FR.contains_key(key.as_str()) {
                    missing.push(format!("{}:{line}: {key:?}", file.strip_prefix(&src).unwrap().display()));
                }
            }
        }
        assert!(missing.is_empty(), "texts without a French entry:\n{}", missing.join("\n"));
    }

    /// The part of a source file before its test modules, which end the files: their texts are
    /// not shown to anyone. A `#[cfg(test)]` on anything else (a helper function, a field) does
    /// not end it: cut there, the rest of the file went unchecked.
    fn before_test_modules(text: &str) -> &str {
        let mut from = 0;
        while let Some(at) = text[from..].find("#[cfg(test)]").map(|k| from + k) {
            let next = text[at + "#[cfg(test)]".len()..].trim_start();
            let item = next.strip_prefix("pub(crate) ").or_else(|| next.strip_prefix("pub ")).unwrap_or(next);
            if item.starts_with("mod ") {
                return &text[..at];
            }
            from = at + 1;
        }
        text
    }

    #[test]
    fn test_modules_end_the_checked_text() {
        let src = "t(\"a\");\n#[cfg(test)]\npub(crate) fn helper() {}\nt(\"b\");\n#[cfg(test)]\nmod tests {\n    t(\"c\");\n}\n";
        let kept = before_test_modules(src);
        assert!(kept.contains("t(\"b\")") && !kept.contains("t(\"c\")"), "{kept}");
        assert_eq!(before_test_modules("t(\"a\");"), "t(\"a\");");
    }

    fn rust_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(rust_files(&p));
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
        out.sort();
        out
    }

    /// The texts of the translation calls of `text`, with their line: `t("…")` and the
    /// guide_ui helpers (their first literal argument), `tc("ctx", "…")` as "ctx|…" when that
    /// entry exists and as "…" otherwise (its fallback). Comment lines are skipped.
    fn text_keys(text: &str) -> Vec<(usize, String)> {
        const HELPERS: &[&str] = &["button", "small_button", "label", "checkbox", "button_enabled", "menu_button", "dialog_button"];
        let code: String = text.lines().map(|l| if l.trim_start().starts_with("//") { "" } else { l }).collect::<Vec<_>>().join("\n");
        let b = code.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < b.len() {
            if !code.is_char_boundary(i) {
                i += 1;
                continue;
            }
            let word_before = i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_' || b[i - 1] == b'.');
            let rest = &code[i..];
            let call = if !word_before && rest.starts_with("t(") {
                Some(("t", i + 2))
            } else if !word_before && rest.starts_with("tc(") {
                Some(("tc", i + 3))
            } else if let Some(h) = rest.strip_prefix("guide_ui::").and_then(|r| HELPERS.iter().find(|h| r.starts_with(&format!("{h}(")))) {
                Some((*h, i + "guide_ui::".len() + h.len() + 1))
            } else if let Some(h) = rest.strip_prefix("sections::").and_then(|r| ["band", "setting", "section_with", "section"].into_iter().find(|h| r.starts_with(&format!("{h}(")))) {
                // the bands and sections of the panels: their name is the first literal (after the key for a section)
                Some((if h.starts_with("section") { "section" } else { "band" }, i + "sections::".len() + h.len() + 1))
            } else {
                None
            };
            let Some((kind, start)) = call else {
                i += 1;
                continue;
            };
            let line = code[..i].matches('\n').count() + 1;
            let lits = call_literals(&code, start);
            let key = match kind {
                "t" => lits.first().filter(|(at, _)| code[start..*at].trim().is_empty()).map(|(_, s)| s.clone()),
                "tc" => match lits.as_slice() {
                    [(_, ctx), (_, en), ..] => Some(if FR.contains_key(format!("{ctx}|{en}").as_str()) { format!("{ctx}|{en}") } else { en.clone() }),
                    _ => None,
                },
                "section" => lits.get(1).map(|(_, s)| s.clone()),
                _ => lits.first().map(|(_, s)| s.clone()),
            };
            if let Some(k) = key {
                out.push((line, k));
            }
            i = start;
        }
        out
    }

    /// The string literals among the direct arguments of the call whose `(` ends at `start`
    /// (position of the literal, its text unescaped as the compiler reads it).
    fn call_literals(code: &str, start: usize) -> Vec<(usize, String)> {
        let b = code.as_bytes();
        let (mut depth, mut i, mut out) = (0i32, start, Vec::new());
        while i < b.len() {
            match b[i] {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                }
                b'\'' => {
                    // a char literal ('"', '\n'), not a lifetime
                    if i + 2 < b.len() && b[i + 1] == b'\\' {
                        i += code[i + 3..].find('\'').map_or(3, |n| n + 4);
                        continue;
                    } else if i + 2 < b.len() && b[i + 2] == b'\'' {
                        i += 3;
                        continue;
                    }
                }
                b'"' => {
                    let (s, end) = string_literal(code, i + 1);
                    if depth == 0 {
                        out.push((i, s));
                    }
                    i = end;
                    continue;
                }
                _ => {}
            }
            i += 1;
        }
        out
    }

    /// The literal opened at `from` (just after its `"`): its text and the index after its `"`.
    fn string_literal(code: &str, from: usize) -> (String, usize) {
        let mut s = String::new();
        let mut chars = code[from..].char_indices();
        while let Some((i, c)) = chars.next() {
            match c {
                '"' => return (s, from + i + 1),
                '\\' => match chars.next().map(|(_, e)| e) {
                    Some('n') => s.push('\n'),
                    Some('t') => s.push('\t'),
                    Some('r') => s.push('\r'),
                    Some('0') => s.push('\0'),
                    Some('u') => {
                        let hex: String = chars.by_ref().skip(1).take_while(|(_, h)| *h != '}').map(|(_, h)| h).collect();
                        s.push(u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32).unwrap_or('?'));
                    }
                    // a line continuation: the line break and the indentation are not in the text
                    Some('\n') => {
                        while chars.clone().next().is_some_and(|(_, w)| w.is_whitespace()) {
                            chars.next();
                        }
                    }
                    Some(e) => s.push(e),
                    None => break,
                },
                c => s.push(c),
            }
        }
        (s, code.len())
    }

    #[test]
    fn text_keys_read_the_calls() {
        let code = "ui.label(t(\"Hello \\\"you\\\"\"));\n// t(\"in a comment\")\nguide_ui::checkbox(ui, &mut on, \"Tick\");\nlet s = t(name);\nx(t(\"two \\\n    lines\"));\nui.small_button(\"✕\");";
        let keys: Vec<(usize, String)> = text_keys(code);
        assert_eq!(keys, vec![(1, "Hello \"you\"".to_string()), (3, "Tick".to_string()), (5, "two lines".to_string())]);
    }
}
