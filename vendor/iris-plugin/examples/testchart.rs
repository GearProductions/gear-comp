//! A complete format plugin in one file: opens `.gvchart` files (their contents are ignored) as
//! a 48-frame clip of colour bars behind an RGGB colour filter, with a bar moving across, and
//! lets Gear View develop the mosaic. It also gives three reduced sizes (half, a quarter, an
//! eighth) as cells of the four filter sites, as a decoder that gets them cheaply would. A
//! starting point for a plugin of your own, and a check of the plugin path without any camera
//! footage.
//!
//! ```text
//! cargo build --release -p iris-plugin --example testchart
//! set GEAR_VIEW_PLUGINS=target\release\examples\testchart.dll
//! echo. > bars.gvchart
//! target\release\gear-view.exe bars.gvchart
//! ```

use iris_plugin::{Clip, ClipInfo, Develop, Frame, Levels, Output, Pixels, Plugin, Rect, Reduced, Samples};
use std::path::Path;

const W: u32 = 1920;
const H: u32 = 1080;
/// Linear sensor value of white above black, and the black level.
const WHITE: f32 = 4000.0;
const BLACK: f32 = 256.0;

struct Chart;

impl Plugin for Chart {
    const NAME: &'static str = "Test chart";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");
    const EXTENSIONS: &'static str = "gvchart";

    fn open(path: &Path) -> anyhow::Result<Option<(ClipInfo, Box<dyn Clip>)>> {
        if !path.is_file() {
            anyhow::bail!("no such file");
        }
        let full = Rect { x: 0, y: 0, w: W, h: H };
        let output = Output::Mosaic {
            samples: Samples::U16,
            width: W,
            height: H,
            cfa: [0, 1, 1, 2],
            active: full,
            crop: full,
        };
        let mut info = ClipInfo::new(48, 24.0, output);
        info.format = format!("Test chart {W}x{H}, RGGB 16-bit");
        info.colorspace = "lin_rec709_scene".into();
        info.timecode = Some("01:00:00:00".into());
        info.levels = Some(Levels {
            count: 3,
            output: Reduced::Sites,
        });
        info.meta.push(("source".into(), "synthetic".into()));
        Ok(Some((info, Box::new(Bars))))
    }
}

struct Bars;

/// Linear Rec.709 of the bar at column `x` (0.18 grey to the left, then seven colours).
fn bar(x: u32) -> [f32; 3] {
    const BARS: [[f32; 3]; 8] = [
        [0.18, 0.18, 0.18],
        [0.8, 0.8, 0.8],
        [0.8, 0.8, 0.0],
        [0.0, 0.8, 0.8],
        [0.0, 0.8, 0.0],
        [0.8, 0.0, 0.8],
        [0.8, 0.0, 0.0],
        [0.0, 0.0, 0.8],
    ];
    BARS[(x * 8 / W) as usize]
}

impl Clip for Bars {
    fn read(&self, index: usize, frame: &mut Frame<'_>) -> anyhow::Result<()> {
        let Pixels::U16(m) = &mut frame.pixels else {
            anyhow::bail!("expected a 16-bit mosaic")
        };
        let mover = (index as u32 * W / 48) & !1;
        // RGGB: red top-left, blue bottom-right
        const PLANE: [usize; 4] = [0, 1, 1, 2];
        let colour = |x: u32| if (mover..mover + 16).contains(&x) { [1.0; 3] } else { bar(x.min(W - 1)) };
        if frame.level == 0 {
            for (y, row) in m.as_chunks_mut::<{ W as usize }>().0.iter_mut().enumerate() {
                for (x, s) in row.iter_mut().enumerate() {
                    let c = colour(x as u32);
                    *s = (BLACK + c[PLANE[(y & 1) * 2 + (x & 1)]] * WHITE) as u16;
                }
            }
        } else {
            // a reduced size: `frame.width` x `frame.height` cells, each the four sites of the
            // mosaic at its place (a real decoder stops its inverse transform early instead)
            let step = 1u32 << frame.level;
            for row in m.chunks_exact_mut(frame.width as usize * 4) {
                for (x, cell) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let c = colour(x as u32 * step);
                    *cell = PLANE.map(|p| (BLACK + c[p] * WHITE) as u16);
                }
            }
        }
        // value = (sample - black) / white: linear Rec.709 already, so the matrix is identity
        frame.develop = Develop {
            black: [BLACK; 4],
            scale: [1.0 / WHITE; 4],
            sat: [(65535.0 - BLACK) / WHITE; 3],
            ..Develop::default()
        };
        frame.meta.push(("bar at".into(), format!("x = {mover}")));
        Ok(())
    }
}

iris_plugin::export_plugin!(Chart);
