// =====================================================================
// Adam's shared color operations: one implementation per operation, called by
// every node that needs it (Grade, Digital Film…). Changing a formula here changes it
// everywhere. Reference formulas are the Grade's (GearGrading).
// Rust counterpart (CPU math, tests): color_ops.rs, same formulas.
// Non-regression: examples/color_ops_check.rs (renders compared bit-exact).
// =====================================================================

// Exposure: × 2^ev (ev in stops).
fn op_exposure(c: vec3<f32>, ev: f32) -> vec3<f32> {
    return c * exp2(ev);
}

// Luminance: weighted sum of the channels (node's weights: ACEScg for Grade, Rec.709 for
// Chromatic…).
fn op_luma(c: vec3<f32>, w: vec3<f32>) -> f32 {
    return dot(w, c);
}

// Saturation: distance from luminance × factor (1 = unchanged, 0 = gray), node's luminance
// weights.
fn op_saturation(c: vec3<f32>, f: f32, w: vec3<f32>) -> vec3<f32> {
    let y = op_luma(c, w);
    return vec3<f32>(y) + (c - vec3<f32>(y)) * f;
}

// Global then per-channel exposure (stops), like the Grade's Exposure section.
fn op_exposure_rgb(c: vec3<f32>, ev: f32, ev_rgb: vec3<f32>) -> vec3<f32> {
    return c * exp2(ev) * exp2(ev_rgb);
}

// Black-body rgb color (0..1) at `kelvin` (Tanner Helland approximation).
fn op_kelvin_rgb(kelvin: f32) -> vec3<f32> {
    let t = clamp(kelvin, 1000.0, 40000.0) / 100.0;
    var r = 1.0;
    var g = 0.0;
    var b = 1.0;
    if (t > 66.0) {
        r = clamp(329.698727446 * pow(t - 60.0, -0.1332047592) / 255.0, 0.0, 1.0);
    }
    if (t <= 66.0) {
        g = clamp((99.4708025861 * log(t) - 161.1195681661) / 255.0, 0.0, 1.0);
    } else {
        g = clamp(288.1221695283 * pow(t - 60.0, -0.0755148492) / 255.0, 0.0, 1.0);
    }
    if (t >= 66.0) {
        b = 1.0;
    } else if (t <= 19.0) {
        b = 0.0;
    } else {
        b = clamp((138.5177312231 * log(t - 10.0) - 305.0447927307) / 255.0, 0.0, 1.0);
    }
    return vec3<f32>(r, g, b);
}

// Contrast: (v − pivot) × (1 + 2c) + pivot (Grade's Contrast section).
fn op_contrast(v: f32, c: f32, pivot: f32) -> f32 {
    return (v - pivot) * (1.0 + c * 2.0) + pivot;
}

// Hue / lightness / saturation (HLS) conversions, like Python's colorsys: (h, l, s).
fn op_rgb_to_hls(c: vec3<f32>) -> vec3<f32> {
    let mx = max(max(c.x, c.y), c.z);
    let mn = min(min(c.x, c.y), c.z);
    let l = (mx + mn) * 0.5;
    var h = 0.0;
    var s = 0.0;
    let d = mx - mn;
    if (d > 1e-6) {
        s = select(d / (2.0 - mx - mn), d / (mx + mn), l < 0.5);
        if (c.x == mx) {
            h = (c.y - c.z) / d + select(0.0, 6.0, c.y < c.z);
        } else if (c.y == mx) {
            h = (c.z - c.x) / d + 2.0;
        } else {
            h = (c.x - c.y) / d + 4.0;
        }
        h = h / 6.0;
    }
    return vec3<f32>(h, l, s);
}

fn op_hue_to_rgb(p: f32, q: f32, t_in: f32) -> f32 {
    var t = t_in;
    if (t < 0.0) {
        t = t + 1.0;
    }
    if (t > 1.0) {
        t = t - 1.0;
    }
    if (t < 1.0 / 6.0) {
        return p + (q - p) * 6.0 * t;
    }
    if (t < 0.5) {
        return q;
    }
    if (t < 2.0 / 3.0) {
        return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
    }
    return p;
}

fn op_hls_to_rgb(h: f32, l: f32, s: f32) -> vec3<f32> {
    if (s < 1e-6) {
        return vec3<f32>(l);
    }
    let q = select(l + s - l * s, l * (1.0 + s), l < 0.5);
    let p = 2.0 * l - q;
    return vec3<f32>(op_hue_to_rgb(p, q, h + 1.0 / 3.0), op_hue_to_rgb(p, q, h), op_hue_to_rgb(p, q, h - 1.0 / 3.0));
}

// White balance (Grade's Temperature / Tint section): ratio of the black-body color
// at `kelvin` to that at 6500 K, then tint added to green.
fn op_white_balance(c: vec3<f32>, kelvin: f32, tint: f32) -> vec3<f32> {
    let neutral = op_kelvin_rgb(6500.0);
    let tgt = op_kelvin_rgb(kelvin);
    let m = select(vec3<f32>(1.0), tgt / max(neutral, vec3<f32>(1e-6)), neutral > vec3<f32>(1e-6));
    var o = c * m;
    o.y = o.y + tint * 0.1;
    return o;
}

// Gamma (classic Grade, verified pixel by pixel): power 1/gamma between 0 and 1,
// linear extension with slope 1/gamma above 1, negative values unchanged.
fn op_gamma(rgb: vec3<f32>, gamma: f32) -> vec3<f32> {
    let inv = 1.0 / gamma;
    let pw = pow(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(inv));
    let above = vec3<f32>(1.0) + (rgb - vec3<f32>(1.0)) * inv;
    return select(select(rgb, pw, rgb > vec3<f32>(0.0)), above, rgb > vec3<f32>(1.0));
}


// --- zones (Tone, Tone Curve, balances, wheels) ---

fn bell(x: f32, center: f32, hw: f32) -> f32 {
    let d = (x - center) / hw;
    if (d < -1.0 || d > 1.0) {
        return 0.0;
    }
    return 0.5 * (1.0 + cos(d * 3.14159265));
}

fn hue_weight(h: f32, center: f32, width: f32) -> f32 {
    var d = h - center;
    if (d > 0.5) {
        d = d - 1.0;
    }
    if (d < -0.5) {
        d = d + 1.0;
    }
    d = abs(d);
    if (d >= width) {
        return 0.0;
    }
    let t = 1.0 - d / width;
    return t * t * (3.0 - 2.0 * t);
}

fn log_zone(luma: f32, midgrey: f32, stops: f32) -> f32 {
    let z = log2(max(luma, 1e-10) / max(midgrey, 1e-10)) / (2.0 * stops) + 0.5;
    return clamp(z, 0.0, 1.0);
}

// Color Balance: GearGrading's asymmetric attenuations (positive / negative per zone)
fn cb_att(v: f32, pos: f32) -> f32 {
    return select(v * (1.0 / 3.0), v * pos, v > 0.0);
}

// Tone (Grade section): gains in stops around middle gray, zones in log2 of luminance.
fn op_tone(c: vec3<f32>, w: vec3<f32>, midgrey: f32, whites: f32, midtone: f32, shadows: f32, blacks: f32) -> vec3<f32> {
    let luma_t = dot(w, c);
    if (luma_t > 1e-6) {
        let L = log2(luma_t / max(midgrey, 1e-6));
        let dl = blacks * sstep(0.0, 5.0, -L) * 2.0
            + shadows * bell(L, -2.5, 2.5)
            + midtone * bell(L, 0.0, 3.0)
            + whites * sstep(0.0, 5.0, L) * 3.0;
        return op_exposure(c, dl);
    }
    return c;
}

// Grade contrast: global (÷10) then per channel (÷3), around the pivot.
fn op_contrast_rgb(c: vec3<f32>, global: f32, rgb: vec3<f32>, pivot: f32) -> vec3<f32> {
    let cg = global / 10.0;
    let cc = rgb / 3.0;
    var o = c;
    for (var k = 0u; k < 3u; k = k + 1u) {
        o[k] = op_contrast(op_contrast(o[k], cg, pivot), cc[k], pivot);
    }
    return o;
}

// Grade's parametric Tone Curve (Shadows / Darks / Lights / Highlights), in stops.
fn op_tone_curve(c: vec3<f32>, w: vec3<f32>, pc: vec4<f32>) -> vec3<f32> {
    if (any(pc != vec4<f32>(0.0))) {
        let lc = clamp(dot(w, c), 0.0, 1.0);
        let dl = pc.x * bell(lc, 0.0, 0.3) + pc.y * bell(lc, 0.3, 0.3) + pc.z * bell(lc, 0.7, 0.3) + pc.w * bell(lc, 1.0, 0.3);
        return op_exposure(c, dl);
    }
    return c;
}

// Color Balance (GearGrading): rgb offsets per zone (zone weights `zone_w`: shadows,
// midtones, highlights), asymmetric positive / negative attenuations.
fn op_color_balance(rgb: vec3<f32>, zone_w: vec3<f32>, master: f32, amounts: vec3<f32>, sha: vec3<f32>, mid: vec3<f32>, hig: vec3<f32>) -> vec3<f32> {
    let ws = zone_w.x * amounts.x;
    let wm = zone_w.y * amounts.y;
    let wh = zone_w.z * amounts.z;
    var d = vec3<f32>(0.0);
    for (var c = 0u; c < 3u; c = c + 1u) {
        let s = cb_att(sha[c], 1.0 / 20.0);
        let m = cb_att(mid[c], 1.0 / 5.0);
        let h = cb_att(hig[c], 0.67);
        d[c] = master * (ws * s + wm * m + wh * h);
    }
    return rgb + d;
}

// Global HSL + Color Mixer (Grade sections 8 and 9): hue (degrees ÷ 5), saturation (÷ 5),
// lightness, then 8 hue ranges (red, orange, yellow, green, aqua, blue, purple, magenta)
// × (hue, saturation, lightness).
fn op_hsl_mixer(c_in: vec3<f32>, w: vec3<f32>, hue: f32, sat: f32, lum: f32, mixer: array<vec3<f32>, 8>) -> vec3<f32> {
    var c = c_in;
    var mix_any = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        mix_any = mix_any + abs(mixer[k].x);
        mix_any = mix_any + abs(mixer[k].y);
        mix_any = mix_any + abs(mixer[k].z);
    }
    if (hue != 0.0 || sat != 0.0 || lum != 0.0 || mix_any > 0.0) {
        let mx = max(max(c.x, c.y), c.z);
        if (mx > 1e-6) {
            let n = clamp(c / mx, vec3<f32>(0.0), vec3<f32>(1.0));
            let hls = op_rgb_to_hls(n);
            var h = hls.x + hue / 5.0 / 360.0;
            var sat_mult = 1.0 + sat / 5.0;
            var lum_mult = 1.0 + lum;
            if (mix_any > 0.0) {
                var centers = array<f32, 8>(0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0);
                var widths = array<f32, 8>(30.0, 30.0, 30.0, 60.0, 30.0, 30.0, 30.0, 30.0);
                var dh = 0.0;
                var ds = 0.0;
                var dl = 0.0;
                for (var k = 0u; k < 8u; k = k + 1u) {
                    let wk = hue_weight(hls.x, centers[k] / 360.0, widths[k] / 360.0);
                    dh = dh + mixer[k].x * wk;
                    ds = ds + mixer[k].y * wk;
                    dl = dl + mixer[k].z * wk;
                }
                h = h + dh * (30.0 / 360.0);
                sat_mult = sat_mult * (1.0 + ds);
                lum_mult = lum_mult * (1.0 + dl);
            }
            h = h - floor(h);
            c = op_hls_to_rgb(h, hls.y, hls.z) * (mx * lum_mult);
            if (sat_mult != 1.0) {
                c = op_saturation(c, sat_mult, w);
            }
        }
    }
    return c;
}

// ---- Color Mixer and global HSL, perceptual mode (GradeParams::mixer_mode = Perceptual) ----
// Computed in OKLCh (B. Ottosson, "A perceptual color space for image processing", 2020): the
// ACEScg colour goes to OKLab (ACEScg → Rec.709 with the ACES Bradford matrix, then Oklab's
// LMS), where lightness, chroma and hue are perceived ones. The 8 ranges are centred on the
// hue of the colour they name (sRGB red, orange #FF8000, yellow, green, cyan, blue, violet
// #8000FF, magenta); each fades out at its neighbours' centres (raised cosine), so their
// weights always add up to 1, and fade out on near-greys. Saturation ×2^s above 0, ×(1 + s) below; a colour pushed past
// three quarters of the way to the edge of the Rec.709 colours slows down (tanh) instead of
// going out of them, and a colour already outside them is never pushed further.
const OK_PI: f32 = 3.14159265358979;
fn ok_cbrt(x: f32) -> f32 {
    return sign(x) * exp2(log2(max(abs(x), 1e-30)) * (1.0 / 3.0));
}
fn ok_from_acescg(c: vec3<f32>) -> vec3<f32> {
    let l = ok_cbrt(0.63176084 * c.x + 0.34889798 * c.y + 0.019335819 * c.z);
    let m = ok_cbrt(0.27006061 * c.x + 0.63093158 * c.y + 0.099001004 * c.z);
    let s = ok_cbrt(0.098743928 * c.x + 0.18523091 * c.y + 0.71602235 * c.z);
    return vec3<f32>(
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    );
}
// Oklab's LMS (cube roots) of a colour
fn ok_lms_cbrt(lab: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z,
        lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z,
        lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z,
    );
}
fn ok_to_acescg(lab: vec3<f32>) -> vec3<f32> {
    let q = ok_lms_cbrt(lab);
    let p = q * q * q;
    return vec3<f32>(
        2.0685799 * p.x - 1.1752057 * p.y + 0.10662915 * p.z,
        -0.87622980 * p.x + 2.1498226 * p.y - 0.27358360 * p.z,
        -0.058594349 * p.x - 0.39407871 * p.y + 1.4526742 * p.z,
    );
}
// Chroma / lightness where hue (ca, sb) leaves the Rec.709 colours (a component below 0): the
// edge is a ray from black, the same ratio at every brightness.
fn ok_edge(ca: f32, sb: f32) -> f32 {
    var lo = 0.0;
    var hi = 1.0;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let x = 0.5 * (lo + hi);
        let q = ok_lms_cbrt(vec3<f32>(1.0, x * ca, x * sb));
        let p = q * q * q;
        let r = 4.0767416621 * p.x - 3.3077115913 * p.y + 0.2309699292 * p.z;
        let g = -1.2684380046 * p.x + 2.6097574011 * p.y - 0.3413193965 * p.z;
        let b = -0.0041960863 * p.x - 0.7034186147 * p.y + 1.7076147010 * p.z;
        let inside = min(min(r, g), b) >= 0.0;
        lo = select(lo, x, inside);
        hi = select(x, hi, inside);
    }
    return lo;
}
// Saturation knob → chroma factor
fn ok_sat_gain(s: f32) -> f32 {
    return select(max(1.0 + s, 0.0), exp2(s), s > 0.0);
}
// u ≤ 3/4 kept; above, towards 1 without reaching it
fn ok_soft(u: f32) -> f32 {
    let k = 0.75;
    let e = exp2((u - k) / (1.0 - k) * 2.8853900817779268);
    return select(u, k + (1.0 - k) * (1.0 - 2.0 / (e + 1.0)), u > k);
}
fn op_mixer_ok(c: vec3<f32>, hue: f32, sat: f32, lum: f32, mixer: array<vec3<f32>, 8>) -> vec3<f32> {
    let lab = ok_from_acescg(c);
    let chroma = sqrt(lab.y * lab.y + lab.z * lab.z);
    var h = atan2(lab.z, lab.y);
    h = select(h, h + 2.0 * OK_PI, h < 0.0);
    // range centres (radians), the first repeated one turn later
    var centers = array<f32, 9>(0.51022781, 0.92110973, 1.91583396, 2.48701215, 3.39935859, 4.60857680, 5.12732356, 5.73102247, 6.79341312);
    var dh = 0.0;
    var ds = 0.0;
    var dl = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let span = centers[k + 1u] - centers[k];
        var d = h - centers[k];
        d = d - floor(d / (2.0 * OK_PI)) * (2.0 * OK_PI);
        let t = d / span;
        let f = 0.5 + 0.5 * cos(OK_PI * min(t, 1.0));
        let n = (k + 1u) % 8u;
        let on = t < 1.0;
        dh = dh + select(0.0, mixer[k].x * f + mixer[n].x * (1.0 - f), on);
        ds = ds + select(0.0, mixer[k].y * f + mixer[n].y * (1.0 - f), on);
        dl = dl + select(0.0, mixer[k].z * f + mixer[n].z * (1.0 - f), on);
    }
    // the ranges fade out on near-greys (chroma under 3 % of the lightness), whose hue is barely
    // defined: a grey is not brightened by the red range
    let lp = max(lab.x, 1e-9);
    let n0 = clamp(chroma / (lp * 0.03), 0.0, 1.0);
    let nf = n0 * n0 * (3.0 - 2.0 * n0);
    let h2 = h + (hue / 5.0 + dh * nf * 30.0) * (OK_PI / 180.0);
    let gain = ok_sat_gain(sat / 5.0) * ok_sat_gain(ds * nf);
    let ca = cos(h2);
    let sb = sin(h2);
    let e = ok_edge(ca, sb);
    let u = chroma / (lp * e);
    let u2 = u * gain;
    let up = select(u2, max(u, ok_soft(u2)), gain > 1.0);
    let c2 = up * e * lp;
    let o = ok_to_acescg(vec3<f32>(lab.x, c2 * ca, c2 * sb)) * (exp2(dl * nf) * (1.0 + lum));
    let same = gain == 1.0 && h2 == h && dl * nf == 0.0 && lum == 0.0;
    return select(o, c, same || lab.x <= 1e-6);
}

// Color Grading (Grade wheels): Shadows / Midtones / Highlights / Global × (hue in
// degrees ÷ 5, saturation, lightness), log zones over 5 stops, shadows / highlights balance.
fn op_color_wheels(c_in: vec3<f32>, w: vec3<f32>, midgrey: f32, wheels: array<vec3<f32>, 4>, balance: f32) -> vec3<f32> {
    var c = c_in;
    var any_w = 0.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
        any_w = any_w + abs(wheels[k].x);
        any_w = any_w + abs(wheels[k].y);
        any_w = any_w + abs(wheels[k].z);
    }
    if (any_w > 0.0) {
        let z = log_zone(dot(w, c), midgrey, 5.0);
        let bal = clamp(balance, -1.0, 1.0);
        var ws = (1.0 - z) * (1.0 - z);
        var wh = z * z;
        if (bal > 0.0) {
            ws = ws * (1.0 - bal);
            wh = wh * (1.0 + bal * 0.5);
        } else {
            ws = ws * (1.0 - bal * 0.5);
            wh = wh * (1.0 + bal);
        }
        let wm = max(0.0, 1.0 - ws - wh);
        let h_shift = (wheels[0].x * ws + wheels[1].x * wm + wheels[2].x * wh + wheels[3].x) / 5.0 / 360.0;
        let sat_add = wheels[0].y * ws + wheels[1].y * wm + wheels[2].y * wh + wheels[3].y;
        let lum_add = wheels[0].z * ws + wheels[1].z * wm + wheels[2].z * wh + wheels[3].z;
        if (h_shift != 0.0) {
            let mx = max(max(c.x, c.y), c.z);
            if (mx > 1e-6) {
                let hls = op_rgb_to_hls(clamp(c / mx, vec3<f32>(0.0), vec3<f32>(1.0)));
                var h = hls.x + h_shift;
                h = h - floor(h);
                c = op_hls_to_rgb(h, hls.y, hls.z) * mx;
            }
        }
        if (sat_add != 0.0) {
            c = op_saturation(c, 1.0 + sat_add, w);
        }
        if (lum_add != 0.0) {
            c = c * (1.0 + lum_add);
        }
    }
    return c;
}

// Vibrance (Grade section 12): saturation boosted on weakly saturated colors.
fn op_vibrance(c: vec3<f32>, w: vec3<f32>, vib: f32) -> vec3<f32> {
    if (vib != 0.0) {
        let mx = max(max(c.x, c.y), c.z);
        let mn = min(min(c.x, c.y), c.z);
        let sat_cur = select(0.0, (mx - mn) / mx, mx > 1e-6);
        return op_saturation(c, 1.0 + vib * (1.0 - clamp(sat_cur, 0.0, 1.0)), w);
    }
    return c;
}

// Per-channel gamma (classic Grade): like op_gamma, one gamma per rgba channel.
fn op_gamma4(v: vec4<f32>, gamma: vec4<f32>) -> vec4<f32> {
    let inv = 1.0 / gamma;
    let pw = pow(clamp(v, vec4<f32>(0.0), vec4<f32>(1.0)), inv);
    let above = vec4<f32>(1.0) + (v - vec4<f32>(1.0)) * inv;
    return select(select(v, pw, v > vec4<f32>(0.0)), above, v > vec4<f32>(1.0));
}

// Exact inverse of op_gamma4 (classic Grade's reverse option).
fn op_gamma4_inv(v: vec4<f32>, gamma: vec4<f32>) -> vec4<f32> {
    let pw = pow(clamp(v, vec4<f32>(0.0), vec4<f32>(1.0)), gamma);
    let above = vec4<f32>(1.0) + (v - vec4<f32>(1.0)) * gamma;
    return select(select(v, pw, v > vec4<f32>(0.0)), above, v > vec4<f32>(1.0));
}

// Classic Grade (measured, parity/ngrade): A = multiply × (gain − lift) /
// (whitepoint − blackpoint), B = offset + lift − A × blackpoint, then gamma; reverse: the exact
// inverse. Per rgba channel. Clamps and channel selection stay in the node.
fn op_grade_classic(x: vec4<f32>, bp: vec4<f32>, wp: vec4<f32>, lift: vec4<f32>, gain: vec4<f32>, mult: vec4<f32>, off: vec4<f32>, gamma: vec4<f32>, reverse: bool) -> vec4<f32> {
    let d = wp - bp;
    let a = mult * (gain - lift) / select(d, vec4<f32>(1e-6), abs(d) < vec4<f32>(1e-6));
    let b = off + lift - a * bp;
    let g = max(gamma, vec4<f32>(1e-4));
    if (reverse) {
        return (op_gamma4_inv(x, g) - b) / a;
    }
    return op_gamma4(a * x + b, g);
}
