//! A format plugin with clips whose every value is known, for the tests of the engine's plugin
//! host (`crates/adam-engine/tests/format_plugins.rs`, which repeats the numbers below).
//!
//! | File | Clip |
//! |---|---|
//! | `*.tchart` | camera mosaic, 64 x 48 samples (red top left), 60 x 44 shown, linear Rec.709 |
//! | `*.tchartrgb` | RGB half float, 32 x 18, ACES2065-1 |
//! | `*.tchartbad` | its own file, but damaged: an error |
//! | `*.tchartno` | not its file |
//! | `*.mov` | the mosaic clip when the file starts with [`MAGIC`], else not its file |
//!
//! Every clip has 5 frames at 25 frames a second and allows two reads at once; a third one
//! running at the same time is an error (the host must hold it back).

use iris_plugin::{Clip, ClipInfo, Develop, Frame, Output, Pixels, Plugin, Rect, Samples};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// First bytes of a `.mov` file that is this plugin's.
pub const MAGIC: &[u8] = b"ADAM-TEST-CHART";

const FRAMES: usize = 5;
/// Mosaic: samples stored, and the part shown.
const MW: u32 = 64;
const MH: u32 = 48;
const CROP: Rect = Rect { x: 2, y: 2, w: 60, h: 44 };
/// Mosaic: black level, and the sample values of the red (frame 0; + 100 per frame), green and
/// blue sites. Developed: (value - 64) / 4000.
const BLACK: u16 = 64;
const RED: u16 = 1064;
const GREEN: u16 = 2064;
const BLUE: u16 = 564;
/// RGB: the picture's size. Pixel (x, y) of frame f (from 0) is (x / 32, y / 18, f / 10).
const RW: u32 = 32;
const RH: u32 = 18;
const MAX_READS: usize = 2;

struct Chart;

impl Plugin for Chart {
    const NAME: &'static str = "Test chart";
    const VERSION: &'static str = "1.2";
    const EXTENSIONS: &'static str = "tchart,tchartrgb,tchartbad,tchartno,mov";

    fn open(path: &Path) -> anyhow::Result<Option<(ClipInfo, Box<dyn Clip>)>> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
        let mosaic = match ext.as_str() {
            "tchart" => true,
            "tchartrgb" => false,
            "tchartbad" => anyhow::bail!("the chart is torn"),
            "mov" if std::fs::read(path).is_ok_and(|b| b.starts_with(MAGIC)) => true,
            _ => return Ok(None),
        };
        let output = if mosaic {
            Output::Mosaic { samples: Samples::U16, width: MW, height: MH, cfa: [0, 1, 1, 2], active: Rect { x: 0, y: 0, w: MW, h: MH }, crop: CROP }
        } else {
            Output::RgbF16 { width: RW, height: RH }
        };
        let mut info = ClipInfo::new(FRAMES, 25.0, output);
        info.format = if mosaic { "Test chart, mosaic".into() } else { "Test chart, RGB".into() };
        info.colorspace = if mosaic { "lin_rec709_scene".into() } else { "lin_ap0_scene".into() };
        info.timecode = Some("10:00:00:00".into());
        info.max_parallel_reads = MAX_READS;
        if mosaic {
            // two reduced sizes read by the plugin, as cells of the four sites
            info.levels = Some(iris_plugin::Levels { count: 2, output: iris_plugin::Reduced::Sites });
        } else {
            // shot through an anamorphic lens
            info.pixel_aspect = 1.5;
        }
        info.meta.push(("lens".into(), "50 mm".into()));
        Ok(Some((info, Box::new(ChartClip { reading: AtomicUsize::new(0) }))))
    }
}

struct ChartClip {
    /// Reads running now.
    reading: AtomicUsize,
}

impl Clip for ChartClip {
    fn read(&self, index: usize, frame: &mut Frame<'_>) -> anyhow::Result<()> {
        let now = self.reading.fetch_add(1, Ordering::SeqCst) + 1;
        // long enough for reads asked together to overlap
        std::thread::sleep(std::time::Duration::from_millis(5));
        let r = if now > MAX_READS { Err(anyhow::anyhow!("{now} reads at once, {MAX_READS} allowed")) } else { fill(index, frame) };
        self.reading.fetch_sub(1, Ordering::SeqCst);
        r
    }
}

fn fill(index: usize, frame: &mut Frame<'_>) -> anyhow::Result<()> {
    match &mut frame.pixels {
        // a reduced size: cells of four sites (red, green, green, blue)
        Pixels::U16(m) if frame.level > 0 => {
            for cell in m.as_chunks_mut::<4>().0 {
                *cell = [RED + 100 * index as u16, GREEN, GREEN, BLUE];
            }
            frame.develop = Develop { black: [BLACK as f32; 4], scale: [1.0 / 4000.0; 4], ..Develop::default() };
        }
        Pixels::U16(m) => {
            let w = MW as usize;
            for (i, s) in m.iter_mut().enumerate() {
                let (x, y) = (i % w, i / w);
                *s = match (y % 2, x % 2) {
                    (0, 0) => RED + 100 * index as u16,
                    (1, 1) => BLUE,
                    _ => GREEN,
                };
            }
            frame.develop = Develop { black: [BLACK as f32; 4], scale: [1.0 / 4000.0; 4], ..Develop::default() };
        }
        Pixels::RgbF16 { data, stride } => {
            for y in 0..RH as usize {
                for x in 0..RW as usize {
                    let v = [x as f32 / RW as f32, y as f32 / RH as f32, index as f32 / 10.0];
                    for (c, v) in v.into_iter().enumerate() {
                        let o = y * *stride + (x * 3 + c) * 2;
                        data[o..o + 2].copy_from_slice(&half::f16::from_f32(v).to_ne_bytes());
                    }
                }
            }
        }
        Pixels::F32(_) => anyhow::bail!("unexpected float mosaic buffer"),
    }
    Ok(())
}

#[cfg(not(feature = "other-interface"))]
iris_plugin::export_plugin!(Chart);

/// The same plugin announcing an interface version no host speaks: it must be skipped.
#[cfg(feature = "other-interface")]
#[unsafe(no_mangle)]
pub extern "C" fn gear_view_plugin_v2() -> *const iris_plugin::abi::v2::Plugin {
    // SAFETY: the table is leaked by `table_v2`, so it lives for the rest of the process.
    let t = unsafe { &*iris_plugin::glue::table_v2::<Chart>() };
    Box::leak(Box::new(iris_plugin::abi::v2::Plugin {
        abi: 1,
        name: t.name,
        version: t.version,
        extensions: t.extensions,
        open: t.open,
        read: t.read,
        close: t.close,
    }))
}
