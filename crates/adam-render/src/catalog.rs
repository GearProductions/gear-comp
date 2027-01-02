//! The built-in node types, each with the settings a new node starts with: what the Node menu
//! offers, and what the agent tools create (`adam_engine::agent::Catalog`), with or without a
//! window. The window adds the entries it lists itself (the add-ons' tasks and the OpenFX
//! plug-ins', by name).

use adam_engine::agent::Catalog;
use adam_engine::{ColorOp, ColorOpParams, Engine, NodeKind};

/// The Node menu's name of a Read (it opens a file dialog there).
const READ_ENTRY: &str = "Read (open file)";

/// The catalog of the agent and of a scene changed without a window: `types` with the Read under its plain name
/// (created without a file: its `path` is set next).
pub fn with_reads(types: Catalog) -> Catalog {
    types.into_iter().map(|(n, k)| (if n == READ_ENTRY { "Read" } else { n }, k)).collect()
}

/// An OCIODisplay node on the config's default display / view. The config is read once: the
/// catalogue is built on every frame (menu bar), and parsing a full config took ~10 ms.
fn ocio_display_default() -> adam_engine::OcioParams {
    static DEFAULT: std::sync::OnceLock<(String, String)> = std::sync::OnceLock::new();
    let (display, view) =
        DEFAULT.get_or_init(|| adam_engine::ocio_node::config_path().and_then(|c| adam_ocio::default_display_view(&c)).unwrap_or_default()).clone();
    adam_engine::OcioParams { display, view, ..adam_engine::OcioParams::with_mode(adam_engine::OcioMode::Display) }
}

/// The built-in types, by family.
pub fn builtin(engine: &Engine) -> Catalog {
    vec![
        ("ColorCorrect", NodeKind::ColorGrade(Box::default())),
        ("Grade", NodeKind::GradeClassic(Box::default())),
        ("Invert", NodeKind::Invert(Box::default())),
        ("Saturation", NodeKind::Saturation(Box::default())),
        ("Clamp", NodeKind::Clamp(Box::default())),
        // OpenColorIO: one node, four modes (named after OpenColorIO's transforms)
        ("OCIOColorSpace", NodeKind::Ocio(Box::default())),
        ("OCIOFileTransform", NodeKind::Ocio(Box::new(adam_engine::OcioParams::with_mode(adam_engine::OcioMode::File)))),
        ("OCIOCDLTransform", NodeKind::Ocio(Box::new(adam_engine::OcioParams::with_mode(adam_engine::OcioMode::Cdl)))),
        ("OCIODisplay", NodeKind::Ocio(Box::new(ocio_display_default()))),
        ("Physical Flare", NodeKind::PhysicalFlare(Box::default())),
        ("HueShift", NodeKind::HueShift(Box::default())),
        ("Noise", NodeKind::Noise(Box::default())),
        ("GridWarp", NodeKind::GridWarp(Box::default())),
        ("ChromaKeyer", NodeKind::ChromaKeyer(Box::default())),
        ("Grid", NodeKind::Grid(Box::default())),
        // a single ColorCorrect section
        ("Exposure", NodeKind::ColorOp(Box::new(ColorOpParams { op: ColorOp::Exposure, ..Default::default() }))),
        ("Tone", NodeKind::ColorOp(Box::new(ColorOpParams { op: ColorOp::Tone, ..Default::default() }))),
        ("Contrast", NodeKind::ColorOp(Box::new(ColorOpParams { op: ColorOp::Contrast, ..Default::default() }))),
        ("White Balance", NodeKind::ColorOp(Box::new(ColorOpParams { op: ColorOp::WhiteBalance, ..Default::default() }))),
        ("Color Mixer", NodeKind::ColorOp(Box::new(ColorOpParams { op: ColorOp::ColorMixer, ..Default::default() }))),
        ("Vibrance", NodeKind::ColorOp(Box::new(ColorOpParams { op: ColorOp::Vibrance, ..Default::default() }))),
        ("Color Grading", NodeKind::ColorOp(Box::new(ColorOpParams { op: ColorOp::ColorGrading, ..Default::default() }))),
        ("Color Balance", NodeKind::ColorOp(Box::new(ColorOpParams { op: ColorOp::ColorBalance, ..Default::default() }))),
        ("HDR Balance", NodeKind::ColorOp(Box::new(ColorOpParams { op: ColorOp::HdrBalance, ..Default::default() }))),
        (
            "Vignette",
            NodeKind::ColorOp(Box::new(ColorOpParams {
                op: ColorOp::Vignette,
                grade: adam_engine::GradeParams { vig_amount: 0.3, ..Default::default() },
            })),
        ),
        ("Roto", NodeKind::Roto { shapes: vec![], invert: false }),
        ("RotoPaint", NodeKind::RotoPaint { strokes: vec![] }),
        ("Ramp", NodeKind::Ramp(Box::default())),
        ("DataMask", NodeKind::DataMask(Box::default())),
        ("Glow", NodeKind::Glow(Box::default())),
        ("Flare", NodeKind::Flare(Box::default())),
        ("Caustics", NodeKind::Caustics(Box::default())),
        ("Digital Film", NodeKind::DigitalFilm(Box::default())),
        ("Grain", NodeKind::DigitalFilm(Box::new(adam_engine::DigitalFilmParams::grain_node()))),
        ("Decal", NodeKind::Decal(Box::default())),
        ("Texture", NodeKind::Texture(Box::default())),
        ("Transform", NodeKind::Transform(Box::default())),
        ("Reformat", NodeKind::Reformat(Box::default())),
        ("Crop", NodeKind::Crop(Box::default())),
        ("Crop Factor", NodeKind::CropFactor(Box::default())),
        ("Constant", NodeKind::Constant(Box::default())),
        ("Blur", NodeKind::Blur),
        ("Erode", NodeKind::Erode(Box::default())),
        ("MaskEdge", NodeKind::MaskEdge(Box::default())),
        ("Bokeh", NodeKind::Bokeh(Box::default())),
        ("VectorBlur", NodeKind::VectorBlur(Box::default())),
        ("Expression", NodeKind::Expression(Box::default())),
        ("Kernel", NodeKind::Kernel(Box::default())),
        ("Add-on Task", NodeKind::Workflow(Box::default())),
        ("LensDistortion", NodeKind::LensDistortion(Box::default())),
        ("STMap", NodeKind::STMap(Box::default())),
        ("Tracker", NodeKind::Tracker(Box::default())),
        ("CornerPin", NodeKind::CornerPin(Box::default())),
        ("PlanarTracker", NodeKind::PlanarTracker(Box::default())),
        ("CameraTracker", NodeKind::CameraTracker(Box::default())),
        ("Measure", NodeKind::Measure(Box::default())),
        ("Camera", NodeKind::Camera(Box::default())),
        ("Card", NodeKind::Card(Box::default())),
        ("Scene", NodeKind::Scene),
        ("Render3D", NodeKind::Render3D(Box::default())),
        ("Relight", NodeKind::Relight(Box::default())),
        ("Light Mixer", NodeKind::LightMix(Box::default())),
        ("Light", NodeKind::Light(Box::default())),
        ("VectorGenerator", NodeKind::VectorGenerator(Box::default())),
        ("Retime", NodeKind::Retime(Box::default())),
        ("TemporalSmooth", NodeKind::TemporalSmooth(Box::default())),
        ("TimeOffset", NodeKind::TimeOffset { offset: 0 }),
        ("Axis", NodeKind::Axis(Box::default())),
        ("Project", NodeKind::Project(Box::default())),
        ("ReadGeo", NodeKind::ReadGeo(Box::default())),
        ("Position to Points", NodeKind::PositionToPoints(Box::default())),
        ("Scatter Points", NodeKind::ScatterPoints(Box::default())),
        ("Raw", NodeKind::Raw(Box::default())),
        ("Mask", NodeKind::Mask(Box::default())),
        ("Merge", NodeKind::Merge),
        ("AddMix", NodeKind::AddMix(Box::default())),
        ("Z Merge", NodeKind::ZMerge(Box::default())),
        (
            "Cryptomatte",
            NodeKind::Cryptomatte {
                layer: engine.sources.first().and_then(|s| s.crypto.first()).map(|m| m.layer.clone()).unwrap_or_default(),
                selection: vec![],
                matte_only: false,
                preview: true,
                strokes: vec![],
                edge_colours: true,
            },
        ),
        ("Shuffle", NodeKind::Shuffle { layer: "rgba".into() }),
        ("HardShuffle", NodeKind::HardShuffle(Box::default())),
        ("Remove", NodeKind::Remove(Box::default())),
        ("Chromatic", NodeKind::Chromatic(Box::default())),
        ("Dot", NodeKind::Dot),
        ("Light (lobe)", NodeKind::LobeLight),
        ("Lobe ×", NodeKind::LobeRebuild),
        ("Read (open file)", NodeKind::read(0, String::new())),
        (
            "Write",
            NodeKind::Write {
                path: crate::new_write_path(),
                format: "png8".into(),
                display: "Rec.1886 Rec.709 - Display".into(),
                view: "ACES 2.0 - SDR 100 nits (Rec.709)".into(),
                extra: String::new(),
                proj_id: 0,
                cam_id: 2,
                follow_viewer: true,
                range: 0,
                exr_compression: String::new(),
                out_space: String::new(),
                custom_first: 0,
                custom_last: 0,
                skip_existing: false,
                keep_source: false,
            },
        ),
        ("Premult", NodeKind::Premult(Box::default())),
        ("Unpremult", NodeKind::Unpremult(Box::default())),
        ("Switch", NodeKind::Switch(Box::default())),
        ("Dissolve", NodeKind::Dissolve(Box::default())),
        ("FrameHold", NodeKind::FrameHold(Box::default())),
        ("FrameRange", NodeKind::FrameRange(Box::default())),
        ("Keyer", NodeKind::Keyer(Box::default())),
        ("Matte", NodeKind::Matte(Box::default())),
        ("Auto Cryptomatte", NodeKind::AiCryptomatte(Box::default())),
        ("Sharpen", NodeKind::Sharpen(Box::default())),
        ("Median", NodeKind::Median(Box::default())),
        // Copy: a HardShuffle that takes rgb from B and the alpha from A (the usual Copy)
        (
            "Copy",
            NodeKind::HardShuffle(Box::new(adam_engine::HardShuffleParams {
                in2: "rgba".into(),
                in2_src: 1,
                map1: [0, 1, 2, 7],
                ..Default::default()
            })),
        ),
        ("Text", NodeKind::Text(Box::default())),
        ("DiskCache", NodeKind::DiskCache(Box::default())),
        // the scene's views (stereo): one input per view, one view on all, views swapped
        ("JoinViews", NodeKind::JoinViews(Box::new(adam_engine::views::JoinViewsParams::new(&engine.graph.views)))),
        (
            "OneView",
            NodeKind::OneView(Box::new(adam_engine::views::OneViewParams {
                view: engine.graph.views.first().cloned().unwrap_or_else(|| adam_engine::views::STEREO[0].to_string()),
            })),
        ),
        ("ShuffleViews", NodeKind::ShuffleViews(Box::new(adam_engine::views::ShuffleViewsParams::swap(&engine.graph.views)))),
    ]
}
