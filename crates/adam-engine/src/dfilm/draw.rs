//! OpenCV drawing on a float image (`cv2.circle`, `cv2.polylines`): on a non-8-bit
//! image, OpenCV replaces LINE_AA with LINE_8 — pixels are solid, no antialiasing.
//! Port of the routines of `imgproc/drawing.cpp` (Bresenham circle, 8-connected line,
//! 16-bit fixed-point line and convex polygon), drawn on a sparse canvas
//! (only the touched tiles exist).

use std::collections::HashMap;

const XY_SHIFT: i64 = 16;
const XY_ONE: i64 = 1 << XY_SHIFT;

/// Sparse float canvas, in `t` × `t` tiles.
pub struct Canvas {
    pub w: i64,
    pub h: i64,
    pub t: i64,
    pub tiles: HashMap<(u32, u32), Vec<f32>>,
}

impl Canvas {
    pub fn new(w: usize, h: usize, t: usize) -> Self {
        Canvas { w: w as i64, h: h as i64, t: t as i64, tiles: HashMap::new() }
    }

    pub fn get(&self, x: i64, y: i64) -> f32 {
        let t = self.t;
        self.tiles.get(&((x / t) as u32, (y / t) as u32)).map_or(0.0, |v| v[((y % t) * t + x % t) as usize])
    }

    fn put(&mut self, x: i64, y: i64, v: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h {
            return;
        }
        let t = self.t;
        let tile = self.tiles.entry(((x / t) as u32, (y / t) as u32)).or_insert_with(|| vec![0.0; (t * t) as usize]);
        tile[((y % t) * t + x % t) as usize] = v;
    }

    fn hline(&mut self, y: i64, x1: i64, x2: i64, v: f32) {
        for x in x1..=x2 {
            self.put(x, y, v);
        }
    }

    /// `Circle(img, center, radius, color, fill)` (filled).
    pub fn circle_fill(&mut self, cx: i64, cy: i64, radius: i64, v: f32) {
        let (w, h) = (self.w, self.h);
        let (mut err, mut dx, mut dy, mut plus, mut minus) = (0i64, radius, 0i64, 1i64, (radius << 1) - 1);
        let inside = cx >= radius && cx < w - radius && cy >= radius && cy < h - radius;
        while dx >= dy {
            let (y11, y12, y21, y22) = (cy - dy, cy + dy, cy - dx, cy + dx);
            let (mut x11, mut x12, mut x21, mut x22) = (cx - dx, cx + dx, cx - dy, cx + dy);
            if inside {
                self.hline(y11, x11, x12, v);
                self.hline(y12, x11, x12, v);
                self.hline(y21, x21, x22, v);
                self.hline(y22, x21, x22, v);
            } else if x11 < w && x12 >= 0 && y21 < h && y22 >= 0 {
                x11 = x11.max(0);
                x12 = x12.min(w - 1);
                if (y11 as u64) < h as u64 {
                    self.hline(y11, x11, x12, v);
                }
                if (y12 as u64) < h as u64 {
                    self.hline(y12, x11, x12, v);
                }
                if x21 < w && x22 >= 0 {
                    x21 = x21.max(0);
                    x22 = x22.min(w - 1);
                    if (y21 as u64) < h as u64 {
                        self.hline(y21, x21, x22, v);
                    }
                    if (y22 as u64) < h as u64 {
                        self.hline(y22, x21, x22, v);
                    }
                }
            }
            dy += 1;
            err += plus;
            plus += 2;
            let mask = if err <= 0 { 0 } else { -1 };
            err -= minus & mask;
            dx += mask;
            minus -= mask & 2;
        }
    }

    /// `Line(img, pt1, pt2, color, 8)`: 8-connected `LineIterator`, left to right.
    pub fn line8(&mut self, p1: (i64, i64), p2: (i64, i64), v: f32) {
        let (mut p1, mut p2) = (p1, p2);
        if (p1.0 as u64) >= self.w as u64 || (p2.0 as u64) >= self.w as u64 || (p1.1 as u64) >= self.h as u64 || (p2.1 as u64) >= self.h as u64 {
            if !clip_line(self.w, self.h, &mut p1, &mut p2) {
                return;
            }
        }
        let (mut dx, mut dy) = (p2.0 - p1.0, p2.1 - p1.1);
        let (mut delta_x, mut delta_y) = (1i64, 1i64);
        if dx < 0 {
            dx = -dx;
            dy = -dy;
            std::mem::swap(&mut p1, &mut p2);
        }
        if dy < 0 {
            dy = -dy;
            delta_y = -1;
        }
        let vert = dy > dx;
        if vert {
            std::mem::swap(&mut dx, &mut dy);
            std::mem::swap(&mut delta_x, &mut delta_y);
        }
        let mut err = dx - (dy + dy);
        let plus_delta = dx + dx;
        let minus_delta = -(dy + dy);
        // step along the major axis (minus) and transverse step (plus)
        let (mut minus_shift, mut plus_shift, mut minus_step, mut plus_step) = (delta_x, 0i64, 0i64, delta_y);
        if vert {
            std::mem::swap(&mut plus_step, &mut plus_shift);
            std::mem::swap(&mut minus_step, &mut minus_shift);
        }
        let mut p = p1;
        for _ in 0..dx + 1 {
            self.put(p.0, p.1, v);
            let mask = if err < 0 { -1 } else { 0 };
            err += minus_delta + (plus_delta & mask);
            p.0 += minus_shift + (plus_shift & mask);
            p.1 += minus_step + (plus_step & mask);
        }
    }

    /// `Line2`: fixed-point line (polygon edges).
    fn line2(&mut self, p1: (i64, i64), p2: (i64, i64), v: f32) {
        let (mut pt1, mut pt2) = (p1, p2);
        if !clip_line(self.w << XY_SHIFT, self.h << XY_SHIFT, &mut pt1, &mut pt2) {
            return;
        }
        let mut dx = pt2.0 - pt1.0;
        let mut dy = pt2.1 - pt1.1;
        let j = if dx < 0 { -1i64 } else { 0 };
        let ax = (dx ^ j) - j;
        let i = if dy < 0 { -1i64 } else { 0 };
        let ay = (dy ^ i) - i;
        let (x_step, y_step, ecount);
        if ax > ay {
            dy = (dy ^ j) - j;
            pt1.0 ^= pt2.0 & j;
            pt2.0 ^= pt1.0 & j;
            pt1.0 ^= pt2.0 & j;
            pt1.1 ^= pt2.1 & j;
            pt2.1 ^= pt1.1 & j;
            pt1.1 ^= pt2.1 & j;
            x_step = XY_ONE;
            y_step = (dy << XY_SHIFT) / (ax | 1);
            ecount = (pt2.0 - pt1.0) >> XY_SHIFT;
        } else {
            dx = (dx ^ i) - i;
            pt1.0 ^= pt2.0 & i;
            pt2.0 ^= pt1.0 & i;
            pt1.0 ^= pt2.0 & i;
            pt1.1 ^= pt2.1 & i;
            pt2.1 ^= pt1.1 & i;
            pt1.1 ^= pt2.1 & i;
            x_step = (dx << XY_SHIFT) / (ay | 1);
            y_step = XY_ONE;
            ecount = (pt2.1 - pt1.1) >> XY_SHIFT;
        }
        pt1.0 += XY_ONE >> 1;
        pt1.1 += XY_ONE >> 1;
        self.put((pt2.0 + (XY_ONE >> 1)) >> XY_SHIFT, (pt2.1 + (XY_ONE >> 1)) >> XY_SHIFT, v);
        let mut ec = ecount;
        if ax > ay {
            pt1.0 >>= XY_SHIFT;
            while ec >= 0 {
                self.put(pt1.0, pt1.1 >> XY_SHIFT, v);
                pt1.0 += 1;
                pt1.1 += y_step;
                ec -= 1;
            }
        } else {
            pt1.1 >>= XY_SHIFT;
            while ec >= 0 {
                self.put(pt1.0 >> XY_SHIFT, pt1.1, v);
                pt1.0 += x_step;
                pt1.1 += 1;
                ec -= 1;
            }
        }
    }

    /// `FillConvexPoly(img, v, npts, color, 8, shift)`.
    pub fn fill_convex_poly(&mut self, v: &[(i64, i64)], shift: i64, val: f32) {
        let npts = v.len();
        let delta = (1i64 << shift) >> 1;
        let (delta1, delta2) = (XY_ONE >> 1, XY_ONE >> 1);
        let mut edges = npts as i64;
        let mut p0 = v[npts - 1];
        p0.0 <<= XY_SHIFT - shift;
        p0.1 <<= XY_SHIFT - shift;
        let (mut xmin, mut xmax, mut ymin, mut ymax) = (v[0].0, v[0].0, v[0].1, v[0].1);
        let mut imin = 0usize;
        for (i, q) in v.iter().enumerate() {
            let mut p = *q;
            if p.1 < ymin {
                ymin = p.1;
                imin = i;
            }
            ymax = ymax.max(p.1);
            xmax = xmax.max(p.0);
            xmin = xmin.min(p.0);
            p.0 <<= XY_SHIFT - shift;
            p.1 <<= XY_SHIFT - shift;
            if shift == 0 {
                self.line8((p0.0 >> XY_SHIFT, p0.1 >> XY_SHIFT), (p.0 >> XY_SHIFT, p.1 >> XY_SHIFT), val);
            } else {
                self.line2(p0, p, val);
            }
            p0 = p;
        }
        xmin = (xmin + delta) >> shift;
        xmax = (xmax + delta) >> shift;
        ymin = (ymin + delta) >> shift;
        ymax = (ymax + delta) >> shift;
        if npts < 3 || xmax < 0 || ymax < 0 || xmin >= self.w || ymin >= self.h {
            return;
        }
        ymax = ymax.min(self.h - 1);
        #[derive(Clone, Copy)]
        struct Edge {
            idx: usize,
            di: usize,
            x: i64,
            dx: i64,
            ye: i64,
        }
        let mut edge = [Edge { idx: imin, di: 1, x: -XY_ONE, dx: 0, ye: ymin }, Edge { idx: imin, di: npts - 1, x: -XY_ONE, dx: 0, ye: ymin }];
        let mut y = ymin;
        loop {
            for e in edge.iter_mut() {
                if y >= e.ye {
                    let mut idx0 = e.idx;
                    let mut idx = idx0 + e.di;
                    if idx >= npts {
                        idx -= npts;
                    }
                    loop {
                        let go = edges > 0;
                        edges -= 1;
                        if !go {
                            break;
                        }
                        let ty = (v[idx].1 + delta) >> shift;
                        if ty > y {
                            let mut xs = v[idx0].0;
                            let mut xe = v[idx].0;
                            if shift != XY_SHIFT {
                                xs <<= XY_SHIFT - shift;
                                xe <<= XY_SHIFT - shift;
                            }
                            e.ye = ty;
                            e.dx = ((xe - xs) * 2 + (ty - y)) / (2 * (ty - y));
                            e.x = xs;
                            e.idx = idx;
                            break;
                        }
                        idx0 = idx;
                        idx += e.di;
                        if idx >= npts {
                            idx -= npts;
                        }
                    }
                }
            }
            if edges < 0 {
                break;
            }
            if y >= 0 {
                let (l, r) = if edge[0].x > edge[1].x { (1, 0) } else { (0, 1) };
                let mut xx1 = (edge[l].x + delta1) >> XY_SHIFT;
                let mut xx2 = (edge[r].x + delta2) >> XY_SHIFT;
                if xx2 >= 0 && xx1 < self.w {
                    xx1 = xx1.max(0);
                    xx2 = xx2.min(self.w - 1);
                    self.hline(y, xx1, xx2, val);
                }
            }
            edge[0].x += edge[0].dx;
            edge[1].x += edge[1].dx;
            y += 1;
            if y > ymax {
                break;
            }
        }
    }

    /// `ThickLine(img, p0, p1, color, thickness, 8, flags, 0)`.
    fn thick_line(&mut self, p0: (i64, i64), p1: (i64, i64), thickness: i64, flags: u32, v: f32) {
        let (mut p0, mut p1) = ((p0.0 << XY_SHIFT, p0.1 << XY_SHIFT), (p1.0 << XY_SHIFT, p1.1 << XY_SHIFT));
        if thickness <= 1 {
            let a = ((p0.0 + (XY_ONE >> 1)) >> XY_SHIFT, (p0.1 + (XY_ONE >> 1)) >> XY_SHIFT);
            let b = ((p1.0 + (XY_ONE >> 1)) >> XY_SHIFT, (p1.1 + (XY_ONE >> 1)) >> XY_SHIFT);
            self.line8(a, b, v);
            return;
        }
        // OpenCV 5: the segment is first clipped, in whole pixels, to the image grown by
        // the thickness (hence a stroke leaving the frame slightly differs from the same whole stroke)
        let m = thickness;
        let (mut a, mut b) = (((p0.0 >> XY_SHIFT) + m, (p0.1 >> XY_SHIFT) + m), ((p1.0 >> XY_SHIFT) + m, (p1.1 >> XY_SHIFT) + m));
        if !clip_line(self.w + 2 * m, self.h + 2 * m, &mut a, &mut b) {
            return;
        }
        p0 = ((a.0 - m) << XY_SHIFT, (a.1 - m) << XY_SHIFT);
        p1 = ((b.0 - m) << XY_SHIFT, (b.1 - m) << XY_SHIFT);
        let inv = 1.0 / XY_ONE as f64;
        let dx = (p0.0 - p1.0) as f64 * inv;
        let dy = (p1.1 - p0.1) as f64 * inv;
        let r = dx * dx + dy * dy;
        let odd = thickness & 1;
        let th = thickness << (XY_SHIFT - 1);
        if r.abs() > f64::EPSILON {
            let r = (th as f64 + odd as f64 * XY_ONE as f64 * 0.5) / r.sqrt();
            let dp = ((dy * r).round_ties_even() as i64, (dx * r).round_ties_even() as i64);
            let pt = [(p0.0 + dp.0, p0.1 + dp.1), (p0.0 - dp.0, p0.1 - dp.1), (p1.0 - dp.0, p1.1 - dp.1), (p1.0 + dp.0, p1.1 + dp.1)];
            self.fill_convex_poly(&pt, XY_SHIFT, v);
        }
        for i in 0..2 {
            if flags & (i + 1) != 0 {
                let c = ((p0.0 + (XY_ONE >> 1)) >> XY_SHIFT, (p0.1 + (XY_ONE >> 1)) >> XY_SHIFT);
                self.circle_fill(c.0, c.1, (th + (XY_ONE >> 1)) >> XY_SHIFT, v);
            }
            p0 = p1;
        }
    }

    /// `cv2.polylines(img, [pts], False, color, thickness, …)` (open).
    pub fn polyline(&mut self, pts: &[(i64, i64)], thickness: i64, v: f32) {
        if pts.is_empty() {
            return;
        }
        let mut flags = 3u32;
        let mut p0 = pts[0];
        for &p in &pts[1..] {
            self.thick_line(p0, p, thickness, flags, v);
            p0 = p;
            flags = 2;
        }
    }
}

/// `clipLine(Size2l, pt1, pt2)`: clips the segment to the rectangle [0, w−1] × [0, h−1].
fn clip_line(w: i64, h: i64, pt1: &mut (i64, i64), pt2: &mut (i64, i64)) -> bool {
    if w <= 0 || h <= 0 {
        return false;
    }
    let (right, bottom) = (w - 1, h - 1);
    let code = |p: &(i64, i64)| (p.0 < 0) as i32 + (p.0 > right) as i32 * 2 + (p.1 < 0) as i32 * 4 + (p.1 > bottom) as i32 * 8;
    let (mut c1, mut c2) = (code(pt1), code(pt2));
    if (c1 & c2) == 0 && (c1 | c2) != 0 {
        if c1 & 12 != 0 {
            let a = if c1 < 8 { 0 } else { bottom };
            pt1.0 += ((a - pt1.1) as f64 * (pt2.0 - pt1.0) as f64 / (pt2.1 - pt1.1) as f64) as i64;
            pt1.1 = a;
            c1 = (pt1.0 < 0) as i32 + (pt1.0 > right) as i32 * 2;
        }
        if c2 & 12 != 0 {
            let a = if c2 < 8 { 0 } else { bottom };
            pt2.0 += ((a - pt2.1) as f64 * (pt2.0 - pt1.0) as f64 / (pt2.1 - pt1.1) as f64) as i64;
            pt2.1 = a;
            c2 = (pt2.0 < 0) as i32 + (pt2.0 > right) as i32 * 2;
        }
        if (c1 & c2) == 0 && (c1 | c2) != 0 {
            if c1 != 0 {
                let a = if c1 == 1 { 0 } else { right };
                pt1.1 += ((a - pt1.0) as f64 * (pt2.1 - pt1.1) as f64 / (pt2.0 - pt1.0) as f64) as i64;
                pt1.0 = a;
                c1 = 0;
            }
            if c2 != 0 {
                let a = if c2 == 1 { 0 } else { right };
                pt2.1 += ((a - pt2.0) as f64 * (pt2.1 - pt1.1) as f64 / (pt2.0 - pt1.0) as f64) as i64;
                pt2.0 = a;
                c2 = 0;
            }
        }
    }
    (c1 | c2) == 0
}
