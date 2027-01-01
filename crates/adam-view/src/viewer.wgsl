// Adam's viewer: shows the tiles of one pyramid level from the engine's pool,
// through a table (tx0, ty0, nx, ny, slots...), then applies the display
// transform (OCIO 3D LUT or sRGB).

const TILE: u32 = 256u;
const NONE: u32 = 0xffffffffu;
const SLOT_WORDS: u32 = 131072u;
const SLOTS_PER: u32 = __SLOTS_PER__u;

struct Params {
    img_w: u32,
    img_h: u32,
    level: u32,
    channel: u32,
    view_x: f32,
    view_y: f32,
    scale: f32,
    exposure: f32,
    vp_x: f32,
    vp_y: f32,
    vp_w: f32,
    vp_h: f32,
    display_mode: u32,
    lut_size: u32,
    shaper_lo: f32,
    shaper_hi: f32,
    bg: vec4<f32>,
    // review tools (review.rs): display gamma, overlay (0 none, 1 zebras, 2 false colour),
    // A/B compare (0 off, 1 wipe, 2 side by side, 3 difference, 4 blend), stereo displays
    // (stereo_ui.rs: 5 anaglyph, 6 the other view beside the current one; 7 the clone's onion skin)
    gamma: f32,
    overlay: u32,
    compare: u32,
    diff_gain: f32,
    // wipe line: a point (viewport pixels) and its normal, B on the side the normal points to
    wipe: vec4<f32>,
    b_img_w: u32,
    b_img_h: u32,
    b_level: u32,
    blend: f32,
    // matte overlay (viewer2d.rs): its colour (rgb) and opacity (a), the channel shown plus one
    // (0: off); the pixel aspect the image is shown with (its pixels this many times as wide)
    matte_color: vec4<f32>,
    matte: u32,
    par: f32,
    _p0: u32,
    _p1: u32,
};

// B's tile table follows A's in the same buffer (one storage binding for both)
const TABLE_B: u32 = __TABLE_B__u;

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> table: array<u32>;
@group(0) @binding(2) var lut: texture_3d<f32>;
@group(0) @binding(3) var lut_sampler: sampler;
@group(0) @binding(4) var<storage, read> pool0: array<u32>;
@group(0) @binding(5) var<storage, read> pool1: array<u32>;
@group(0) @binding(6) var<storage, read> pool2: array<u32>;
@group(0) @binding(7) var<storage, read> pool3: array<u32>;
@group(0) @binding(8) var<storage, read> pool4: array<u32>;
@group(0) @binding(9) var<storage, read> pool5: array<u32>;
@group(0) @binding(10) var<storage, read> pool6: array<u32>;
@group(0) @binding(11) var<storage, read> pool7: array<u32>;

fn rd(slot: u32, i: u32) -> u32 {
    let b = slot / SLOTS_PER;
    let o = (slot - b * SLOTS_PER) * SLOT_WORDS + i;
    switch b {
        case 0u: { return pool0[o]; }
        case 1u: { return pool1[o]; }
        case 2u: { return pool2[o]; }
        case 3u: { return pool3[o]; }
        case 4u: { return pool4[o]; }
        case 5u: { return pool5[o]; }
        case 6u: { return pool6[o]; }
        default: { return pool7[o]; }
    }
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var xy = vec2<f32>(-1.0, -1.0);
    if (vi == 1u) { xy = vec2<f32>(3.0, -1.0); }
    if (vi == 2u) { xy = vec2<f32>(-1.0, 3.0); }
    var o: VsOut;
    o.pos = vec4<f32>(xy, 0.0, 1.0);
    return o;
}

// `base`: where the tile table starts in `table` (0: A, TABLE_B: B)
fn fetch(base: u32, ix: u32, iy: u32) -> vec4<f32> {
    let tx = ix / TILE;
    let ty = iy / TILE;
    let tx0 = table[base];
    let ty0 = table[base + 1u];
    let nx = table[base + 2u];
    let ny = table[base + 3u];
    if (tx < tx0 || ty < ty0 || tx >= tx0 + nx || ty >= ty0 + ny) {
        return vec4<f32>(0.25, 0.0, 0.25, 1.0);
    }
    let e = base + 4u + ((ty - ty0) * nx + (tx - tx0)) * 2u;
    let slot = table[e];
    let slot2 = table[e + 1u];
    if (slot == NONE) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let px = ix - tx * TILE;
    let py = iy - ty * TILE;
    let i = (py * TILE + px) * 2u;
    if (slot2 != NONE) {
        return vec4<f32>(bitcast<f32>(rd(slot, i)), bitcast<f32>(rd(slot, i + 1u)),
                         bitcast<f32>(rd(slot2, i)), bitcast<f32>(rd(slot2, i + 1u)));
    }
    let rg = unpack2x16float(rd(slot, i));
    let ba = unpack2x16float(rd(slot, i + 1u));
    return vec4<f32>(rg.x, rg.y, ba.x, ba.y);
}

fn srgb_encode(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn ocio_lut(c: vec3<f32>) -> vec3<f32> {
    let lo = vec3<f32>(p.shaper_lo);
    let hi = vec3<f32>(p.shaper_hi);
    let t = clamp((log2(max(c, vec3<f32>(exp2(p.shaper_lo)))) - lo) / (hi - lo), vec3<f32>(0.0), vec3<f32>(1.0));
    let n = f32(p.lut_size);
    let uvw = t * (n - 1.0) / n + 0.5 / n;
    return textureSampleLevel(lut, lut_sampler, uvw, 0.0).rgb;
}

// False colour: display colour of a luminance `stops` from 18 % grey (generated from
// review::FALSE_COLOUR, so the shader and the legend always agree).
__FALSE_COLOUR__

struct Smp {
    c: vec4<f32>,
    inside: bool,
};

// The image of a tile table (`base`) at level `level`, size (w, h) at that level, under the
// viewport pixel (sx, sy): averaged over the screen pixel when zoomed out.
fn sample_at(base: u32, level: u32, w: u32, h: u32, sx: f32, sy: f32) -> Smp {
    var o: Smp;
    o.c = vec4<f32>(0.0);
    o.inside = false;
    // pixels shown wider than tall (anamorphic): the view is in display pixels, the image's x
    // is the view's divided by the pixel aspect
    let par = select(p.par, 1.0, p.par <= 0.0);
    let lscale = p.scale / f32(1u << level);
    let fx = (p.view_x + sx * p.scale) / par / f32(1u << level);
    let fy = (p.view_y + sy * p.scale) / f32(1u << level);
    if (w == 0u || h == 0u || fx < 0.0 || fy < 0.0 || fx >= f32(w) || fy >= f32(h)) {
        return o;
    }
    var n = u32(clamp(ceil(lscale), 1.0, 2.0));
    var acc = vec4<f32>(0.0);
    let step = lscale / f32(n);
    for (var j = 0u; j < n; j = j + 1u) {
        for (var i = 0u; i < n; i = i + 1u) {
            let x = fx + ((f32(i) + 0.5) * step - 0.5 * lscale) / par;
            let y = fy + (f32(j) + 0.5) * step - 0.5 * lscale;
            let ix = u32(clamp(x, 0.0, f32(w - 1u)));
            let iy = u32(clamp(y, 0.0, f32(h - 1u)));
            acc = acc + fetch(base, ix, iy);
        }
    }
    o.c = acc / f32(n * n);
    o.inside = true;
    return o;
}

// One eye of the anaglyph: its display values (exposure, display transform, gamma), turned
// towards grey by the colour amount (`blend`).
fn anaglyph_eye(c: vec3<f32>) -> vec3<f32> {
    var rgb = scope_display(c);
    if (p.gamma > 0.0 && abs(p.gamma - 1.0) > 1e-4) {
        rgb = pow(max(rgb, vec3<f32>(0.0)), vec3<f32>(1.0 / p.gamma));
    }
    let y = dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
    return mix(vec3<f32>(y), rgb, p.blend);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var sx = in.pos.x - p.vp_x;
    let sy = in.pos.y - p.vp_y;

    // A/B compare: which image this pixel shows (wipe, side by side), or both mixed
    var use_b = false;
    if (p.compare == 1u) {
        use_b = dot(vec2<f32>(sx, sy) - p.wipe.xy, p.wipe.zw) > 0.0;
    } else if (p.compare == 2u) {
        // each half shows the middle of the view: A on the left, B on the right
        let half = p.vp_w * 0.5;
        if (abs(sx - half) < 1.0) {
            return vec4<f32>(0.85, 0.85, 0.85, 1.0);
        }
        use_b = sx >= half;
        sx = select(sx + half * 0.5, sx - half * 0.5, use_b);
    } else if (p.compare == 6u) {
        // stereo side by side: the other view starts wipe.x image pixels right of the current one
        use_b = p.view_x + sx * p.scale >= p.wipe.x;
        if (use_b) {
            sx = sx - p.wipe.x / p.scale;
        }
    }
    var s: Smp;
    if (p.compare == 5u) {
        // anaglyph: the left eye's view in red, the right eye's in green and blue, each after the
        // display transform, its colour kept by `blend` (0: grey); wipe.x 1: the current view is
        // the right eye
        let a = sample_at(0u, p.level, p.img_w, p.img_h, sx, sy);
        let b = sample_at(TABLE_B, p.b_level, p.b_img_w, p.b_img_h, sx, sy);
        if (a.inside || b.inside) {
            let right = p.wipe.x > 0.5;
            let l = anaglyph_eye(select(a.c.rgb, b.c.rgb, right));
            let r = anaglyph_eye(select(b.c.rgb, a.c.rgb, right));
            return vec4<f32>(l.r, r.g, r.b, 1.0);
        }
    }
    if (p.compare == 7u) {
        // clone onion skin: the image over itself, shifted by wipe.xy (viewport pixels)
        s = sample_at(0u, p.level, p.img_w, p.img_h, sx, sy);
        let o = sample_at(0u, p.level, p.img_w, p.img_h, sx + p.wipe.x, sy + p.wipe.y);
        if (o.inside) {
            s.c = select(o.c, mix(s.c, o.c, p.blend), s.inside);
            s.inside = true;
        }
    } else if (p.compare == 3u || p.compare == 4u) {
        let a = sample_at(0u, p.level, p.img_w, p.img_h, sx, sy);
        let b = sample_at(TABLE_B, p.b_level, p.b_img_w, p.b_img_h, sx, sy);
        s.inside = a.inside || b.inside;
        if (p.compare == 3u) {
            s.c = abs(a.c - b.c) * p.diff_gain;
        } else {
            s.c = mix(a.c, b.c, p.blend);
        }
    } else if (use_b) {
        s = sample_at(TABLE_B, p.b_level, p.b_img_w, p.b_img_h, sx, sy);
    } else {
        s = sample_at(0u, p.level, p.img_w, p.img_h, sx, sy);
    }

    if (!s.inside) {
        if (p.bg.a > 0.5) {
            return vec4<f32>(p.bg.rgb, 1.0);
        }
        let c = (u32(floor(sx / 16.0)) + u32(floor(sy / 16.0))) & 1u;
        let g = select(0.11, 0.14, c == 1u);
        return vec4<f32>(g, g, g, 1.0);
    }
    let px = s.c;

    let gain = exp2(p.exposure);
    var rgb = px.rgb * gain;
    var is_data = false;
    if (p.channel == 1u) { rgb = vec3<f32>(px.r * gain); }
    if (p.channel == 2u) { rgb = vec3<f32>(px.g * gain); }
    if (p.channel == 3u) { rgb = vec3<f32>(px.b * gain); }
    if (p.channel == 4u) { rgb = vec3<f32>(px.a); is_data = true; }
    if (p.channel == 5u) {
        let y = dot(px.rgb * gain, vec3<f32>(0.272229, 0.674082, 0.053690));
        rgb = vec3<f32>(y);
    }
    // false colour: the luminance (ACEScg) in stops from 18 % grey, instead of the image
    if (p.overlay == 2u) {
        let y = dot(px.rgb * gain, vec3<f32>(0.272229, 0.674082, 0.053690));
        return vec4<f32>(false_colour(log2(max(y, 1e-10) / 0.18)), 1.0);
    }
    // zebras: scene values (exposure applied, before the display transform) above 1 or below 0
    let over = any(rgb > vec3<f32>(1.0));
    let under = any(rgb < vec3<f32>(0.0));
    if (p.display_mode == 2u && !is_data) {
        rgb = ocio_lut(rgb);
    } else if (p.display_mode >= 1u) {
        rgb = srgb_encode(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
    }
    // display gamma, after the display transform
    if (p.gamma > 0.0 && abs(p.gamma - 1.0) > 1e-4) {
        rgb = pow(max(rgb, vec3<f32>(0.0)), vec3<f32>(1.0 / p.gamma));
    }
    if (p.overlay == 1u) {
        if (over && fract((sx + sy) / 12.0) < 0.5) {
            rgb = vec3<f32>(1.0, 0.12, 0.12);
        } else if (under && fract((sx - sy) / 12.0) < 0.5) {
            rgb = vec3<f32>(0.15, 0.45, 1.0);
        }
    }
    // matte overlay: the chosen channel (0-1) tints the picture with the matte's colour
    if (p.matte > 0u) {
        var m = px.a;
        if (p.matte == 1u) { m = px.r; }
        if (p.matte == 2u) { m = px.g; }
        if (p.matte == 3u) { m = px.b; }
        rgb = mix(rgb, p.matte_color.rgb, clamp(m, 0.0, 1.0) * clamp(p.matte_color.a, 0.0, 1.0));
    }
    return vec4<f32>(rgb, 1.0);
}

// ---- Scopes on the card (scopes.rs): counted from the displayed tiles, during playback too ----
// Waveform (luma), RGB parade (3 planes side by side), vectorscope: counts per cell, then each
// plane's peak after the `n` cells (the drawing normalises with it, scope_draw.wgsl).

struct ScopeP {
    mode: u32,
    cols: u32,
    rows: u32,
    vs: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    step: u32,
    n: u32,
    _p0: u32,
    _p1: u32,
};

@group(1) @binding(0) var<uniform> sp: ScopeP;
@group(1) @binding(1) var<storage, read_write> counts: array<atomic<u32>>;

// A's pixel (ix, iy) of the viewer level, if its tile was computed
fn scope_sample(ix: u32, iy: u32) -> Smp {
    var o: Smp;
    o.c = vec4<f32>(0.0);
    o.inside = false;
    let tx = ix / TILE;
    let ty = iy / TILE;
    let tx0 = table[0];
    let ty0 = table[1];
    let nx = table[2];
    let ny = table[3];
    if (tx < tx0 || ty < ty0 || tx >= tx0 + nx || ty >= ty0 + ny) {
        return o;
    }
    if (table[4u + ((ty - ty0) * nx + (tx - tx0)) * 2u] == NONE) {
        return o;
    }
    o.c = fetch(0u, ix, iy);
    o.inside = true;
    return o;
}

// Display values, as the histogram's readback: exposure, then the display transform
fn scope_display(c: vec3<f32>) -> vec3<f32> {
    var rgb = c * exp2(p.exposure);
    if (p.display_mode == 2u) {
        rgb = ocio_lut(rgb);
    } else if (p.display_mode == 1u) {
        rgb = srgb_encode(max(rgb, vec3<f32>(0.0)));
    }
    return rgb;
}

fn scope_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// row 0 is the top (1.0)
fn scope_row(v: f32) -> u32 {
    return u32((1.0 - clamp(v, 0.0, 1.0)) * f32(sp.rows - 1u) + 0.5);
}

fn scope_vs(v: f32) -> u32 {
    return u32(clamp(v + 0.5, 0.0, 1.0) * f32(sp.vs - 1u) + 0.5);
}

@compute @workgroup_size(16, 16)
fn scope_accum(@builtin(global_invocation_id) g: vec3<u32>) {
    let ix = sp.x0 + g.x * sp.step;
    let iy = sp.y0 + g.y * sp.step;
    if (ix >= sp.x1 || iy >= sp.y1) {
        return;
    }
    let s = scope_sample(ix, iy);
    if (!s.inside) {
        return;
    }
    let c = scope_display(s.c.rgb);
    if (sp.mode == 2u) {
        let k = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
        let y = scope_luma(k);
        let cx = scope_vs((k.b - y) / 1.8556);
        let cy = sp.vs - 1u - scope_vs((k.r - y) / 1.5748);
        atomicAdd(&counts[cy * sp.vs + cx], 1u);
        return;
    }
    let col = min((ix - sp.x0) * sp.cols / (sp.x1 - sp.x0), sp.cols - 1u);
    if (sp.mode == 1u || sp.mode == 3u) {
        let plane = sp.cols * sp.rows;
        atomicAdd(&counts[scope_row(c.r) * sp.cols + col], 1u);
        atomicAdd(&counts[plane + scope_row(c.g) * sp.cols + col], 1u);
        atomicAdd(&counts[2u * plane + scope_row(c.b) * sp.cols + col], 1u);
    } else {
        atomicAdd(&counts[scope_row(scope_luma(c)) * sp.cols + col], 1u);
    }
}

@compute @workgroup_size(256)
fn scope_peak(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= sp.n) {
        return;
    }
    let v = atomicLoad(&counts[i]);
    if (v == 0u) {
        return;
    }
    var k = 0u;
    if (sp.mode == 1u || sp.mode == 3u) {
        k = i / (sp.cols * sp.rows);
    }
    atomicMax(&counts[sp.n + k], v);
}
