// Adam engine kernels, phase 0.
// The tile pool is spread over 8 storage buffers (≤ 2 GB each).
// Global slot s → buffer s / SLOTS_PER, local slot s % SLOTS_PER.
// One slot = TILE*TILE pixels × 2 u32:
//   - half tile: [R|G] [B|A] as packed halves;
//   - float tile: two slots, the first [R bits, G bits], the second [B bits, A bits].

const TILE: u32 = 256u;
const NONE: u32 = 0xffffffffu;
const SLOT_WORDS: u32 = 131072u; // TILE*TILE*2
const SLOTS_PER: u32 = __SLOTS_PER__u;

struct Job {
    out: u32,
    level: u32,
    tx: u32,
    ty: u32,
    w: u32,
    h: u32,
    pad0: u32,
    pad1: u32,
    a: array<u32, 9>,
    b: array<u32, 9>,
    pad2: u32,
    pad3: u32,
    p: array<f32, 16>,
};

@group(0) @binding(0) var<storage, read_write> pool0: array<u32>;
@group(0) @binding(1) var<storage, read_write> pool1: array<u32>;
@group(0) @binding(2) var<storage, read_write> pool2: array<u32>;
@group(0) @binding(3) var<storage, read_write> pool3: array<u32>;
@group(0) @binding(4) var<storage, read_write> pool4: array<u32>;
@group(0) @binding(5) var<storage, read_write> pool5: array<u32>;
@group(0) @binding(6) var<storage, read_write> pool6: array<u32>;
@group(0) @binding(7) var<storage, read_write> pool7: array<u32>;
@group(0) @binding(8) var<storage, read> jobs: array<Job>;
@group(0) @binding(9) var<storage, read> aux: array<u32>;
// meshes of the 3D render (geo3d.rs), kept from one frame to the next
@group(0) @binding(10) var<storage, read> geo: array<u32>;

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

fn wr(slot: u32, i: u32, v: u32) {
    let b = slot / SLOTS_PER;
    let o = (slot - b * SLOTS_PER) * SLOT_WORDS + i;
    switch b {
        case 0u: { pool0[o] = v; }
        case 1u: { pool1[o] = v; }
        case 2u: { pool2[o] = v; }
        case 3u: { pool3[o] = v; }
        case 4u: { pool4[o] = v; }
        case 5u: { pool5[o] = v; }
        case 6u: { pool6[o] = v; }
        default: { pool7[o] = v; }
    }
}

fn load(slot: u32, x: u32, y: u32) -> vec4<f32> {
    let i = (y * TILE + x) * 2u;
    let rg = unpack2x16float(rd(slot, i));
    let ba = unpack2x16float(rd(slot, i + 1u));
    return vec4<f32>(rg.x, rg.y, ba.x, ba.y);
}

// The largest half: a value past it is stored as it, not as an infinity (a NaN stays one).
const HALF_MAX: f32 = 65504.0;

fn half_sat(v: vec4<f32>) -> vec4<f32> {
    return select(v, clamp(v, vec4<f32>(-HALF_MAX), vec4<f32>(HALF_MAX)), abs(v) > vec4<f32>(HALF_MAX));
}

fn store(slot: u32, x: u32, y: u32, v: vec4<f32>) {
    let i = (y * TILE + x) * 2u;
    let s = half_sat(v);
    wr(slot, i, pack2x16float(s.rg));
    wr(slot, i + 1u, pack2x16float(s.ba));
}

fn sample_nb(nb: array<u32, 9>, tx: u32, ty: u32, w: u32, h: u32, gx: i32, gy: i32) -> vec4<f32> {
    let cx = u32(clamp(gx, 0, i32(w) - 1));
    let cy = u32(clamp(gy, 0, i32(h) - 1));
    let ttx = cx / TILE;
    let tty = cy / TILE;
    let dx = i32(ttx) - i32(tx) + 1;
    let dy = i32(tty) - i32(ty) + 1;
    if (dx < 0 || dx > 2 || dy < 0 || dy > 2) {
        return vec4<f32>(0.0);
    }
    var nbv = nb;
    let slot = nbv[u32(dy * 3 + dx)];
    if (slot == NONE) {
        return vec4<f32>(0.0);
    }
    return load(slot, cx - ttx * TILE, cy - tty * TILE);
}

// ---------------------------------------------------------------- mip --
fn child_slot(j: Job, sx: i32, sy: i32) -> vec3<u32> {
    let cx = u32(clamp(sx, 0, i32(j.w) - 1));
    let cy = u32(clamp(sy, 0, i32(j.h) - 1));
    let ttx = cx / TILE;
    let tty = cy / TILE;
    let dx = ttx - j.tx * 2u;
    let dy = tty - j.ty * 2u;
    if (dx > 1u || dy > 1u) {
        return vec3<u32>(NONE, 0u, 0u);
    }
    var a = j.a;
    return vec3<u32>(a[dy * 2u + dx], cx - ttx * TILE, cy - tty * TILE);
}

fn sample_child(j: Job, sx: i32, sy: i32) -> vec4<f32> {
    let c = child_slot(j, sx, sy);
    if (c.x == NONE) {
        return vec4<f32>(0.0);
    }
    return load(c.x, c.y, c.z);
}

// 2×2 reduction by averaging (images).
@compute @workgroup_size(16, 16, 1)
fn k_mip(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let sx = i32((j.tx * TILE + g.x) * 2u);
    let sy = i32((j.ty * TILE + g.y) * 2u);
    let v = sample_child(j, sx, sy) + sample_child(j, sx + 1, sy)
          + sample_child(j, sx, sy + 1) + sample_child(j, sx + 1, sy + 1);
    store(j.out, g.x, g.y, v * 0.25);
}

// 2×2 point reduction (data: Cryptomatte IDs, P, depth):
// bit-exact copy of the top-left pixel, whatever the slot format.
@compute @workgroup_size(16, 16, 1)
fn k_mip_point(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let c = child_slot(j, i32((j.tx * TILE + g.x) * 2u), i32((j.ty * TILE + g.y) * 2u));
    let o = (g.y * TILE + g.x) * 2u;
    if (c.x == NONE) {
        wr(j.out, o, 0u);
        wr(j.out, o + 1u, 0u);
        return;
    }
    let i = (c.z * TILE + c.y) * 2u;
    wr(j.out, o, rd(c.x, i));
    wr(j.out, o + 1u, rd(c.x, i + 1u));
}

// Float (slot pair a[0], a[1]) → half.
@compute @workgroup_size(16, 16, 1)
fn k_tohalf(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let i = (g.y * TILE + g.x) * 2u;
    var v = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (j.a[0] != NONE) {
        v = vec4<f32>(bitcast<f32>(rd(j.a[0], i)), bitcast<f32>(rd(j.a[0], i + 1u)),
                      bitcast<f32>(rd(j.a[1], i)), bitcast<f32>(rd(j.a[1], i + 1u)));
    }
    store(j.out, g.x, g.y, v);
}

fn mask_at(slot: u32, x: u32, y: u32, invert: f32) -> f32 {
    if (slot == NONE) {
        return 1.0;
    }
    var m = clamp(load(slot, x, y).a, 0.0, 1.0);
    if (invert > 0.5) {
        m = 1.0 - m;
    }
    return m;
}

// -------------------------------------------------------------- grade --
// p[7] mix, p[8] invert mask; b[4] = mask (alpha)
@compute @workgroup_size(16, 16, 1)
fn k_grade(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let c = load(j.a[4], g.x, g.y);
    let bp = j.p[0];
    let wp = j.p[1];
    let lift = j.p[2];
    let gain = j.p[3];
    let mult = j.p[4];
    let off = j.p[5];
    let gamma = max(j.p[6], 1e-4);
    let A = mult * (gain - lift) / max(wp - bp, 1e-6);
    let B = off + lift - A * bp;
    var rgb = A * c.rgb + vec3<f32>(B);
    // Classic gamma (verified pixel by pixel): power
    // between 0 and 1, linear extension with slope 1/gamma above 1,
    // negative values unchanged.
    rgb = op_gamma(rgb, gamma);
    let k = clamp(j.p[7], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[8]);
    store(j.out, g.x, g.y, vec4<f32>(mix(c.rgb, rgb, vec3<f32>(k)), c.a));
}

// ----------------------------------------------------- classic grade --
// Per-channel settings in aux (pad2): blackpoint, whitepoint, lift, gain, multiply, offset,
// gamma (7 × rgba). p[0] mix, p[1] invert mask, p[2] flags: 1 reverse, 2 black clamp,
// 4 white clamp, 8 unpremult (by alpha), 16 alpha processed (rgba channels). b[4] = mask.
fn ng4(j: Job, k: u32) -> vec4<f32> {
    let o = j.pad2 + 4u * k;
    return vec4<f32>(bitcast<f32>(aux[o]), bitcast<f32>(aux[o + 1u]), bitcast<f32>(aux[o + 2u]), bitcast<f32>(aux[o + 3u]));
}

@compute @workgroup_size(16, 16, 1)
fn k_ngrade(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load(j.a[4], g.x, g.y);
    let flags = u32(j.p[2] + 0.5);
    let unpremult = (flags & 8u) != 0u;
    let a0 = src.a;
    var x = src;
    if (unpremult && a0 > 0.0) {
        x = vec4<f32>(src.rgb / a0, src.a);
    }
    var v = op_grade_classic(x, ng4(j, 0u), ng4(j, 1u), ng4(j, 2u), ng4(j, 3u), ng4(j, 4u), ng4(j, 5u), ng4(j, 6u), (flags & 1u) != 0u);
    if ((flags & 2u) != 0u) {
        v = max(v, vec4<f32>(0.0));
    }
    if ((flags & 4u) != 0u) {
        v = min(v, vec4<f32>(1.0));
    }
    if (unpremult) {
        v = vec4<f32>(v.rgb * a0, v.a);
    }
    // processed channels: rgb, plus alpha if requested
    let out = vec4<f32>(v.rgb, select(src.a, v.a, (flags & 16u) != 0u));
    let m = clamp(j.p[0], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[1]);
    store(j.out, g.x, g.y, mix(src, out, vec4<f32>(m)));
}

// ------------------------------------------------------------ invert --
// Invert: 1 − value on the selected channels (p[3..6]: r, g, b, a). p[0] mix,
// p[1] invert mask, p[2] unpremult (by the input alpha). b[4] = mask.
@compute @workgroup_size(16, 16, 1)
fn k_invert(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load(j.a[4], g.x, g.y);
    let unpremult = j.p[2] > 0.5 && src.a > 0.0;
    var x = src;
    if (unpremult) {
        x = vec4<f32>(src.rgb / src.a, src.a);
    }
    let on = vec4<f32>(j.p[3], j.p[4], j.p[5], j.p[6]) > vec4<f32>(0.5);
    var v = select(x, vec4<f32>(1.0) - x, on);
    if (unpremult) {
        v = vec4<f32>(v.rgb * src.a, v.a);
    }
    let m = clamp(j.p[0], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[1]);
    store(j.out, g.x, g.y, mix(src, v, vec4<f32>(m)));
}

// --------------------------------------------------------- saturation --
// Saturation (SaturationParams): rgb = luma + (rgb − luma) × p[2], luma weights p[3..6]; alpha
// kept. p[0] mix, p[1] invert mask; b[4] = mask.
@compute @workgroup_size(16, 16, 1)
fn k_saturation(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load(j.a[4], g.x, g.y);
    let v = vec4<f32>(op_saturation(src.rgb, j.p[2], vec3<f32>(j.p[3], j.p[4], j.p[5])), src.a);
    let m = clamp(j.p[0], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[1]);
    store(j.out, g.x, g.y, mix(src, v, vec4<f32>(m)));
}

// ---------------------------------------------------- custom grade --
// Port of GearGrading (ACES 2.0), same order,
// same formulas. Settings in `aux` from pad2 (order: GradeParams::pack).
// p[0] mix, p[1] invert mask; b[4] = mask (alpha).
fn gp(j: Job, i: u32) -> f32 {
    return bitcast<f32>(aux[j.pad2 + i]);
}

fn sstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Grade's Color Balance: settings read from `base` (master, amounts ×3, sha / mid / hig rgb).
fn cg_balance(j: Job, base: u32, zone_w: vec3<f32>, rgb: vec3<f32>) -> vec3<f32> {
    return op_color_balance(
        rgb,
        zone_w,
        gp(j, base),
        vec3<f32>(gp(j, base + 1u), gp(j, base + 2u), gp(j, base + 3u)),
        vec3<f32>(gp(j, base + 4u), gp(j, base + 5u), gp(j, base + 6u)),
        vec3<f32>(gp(j, base + 7u), gp(j, base + 8u), gp(j, base + 9u)),
        vec3<f32>(gp(j, base + 10u), gp(j, base + 11u), gp(j, base + 12u)),
    );
}

// One Grade section (numbers: ColorOp::section on the Rust side): 0 Exposure, 1 Tone, 2 Contrast,
// 3 White Balance, 4 Tone Curve, 5 HSL + Color Mixer (classic or perceptual, setting 104), 6 Color Balance, 7 HDR Balance,
// 8 Color Grading (wheels), 9 Vibrance. Settings read from aux (GradeParams::pack).
fn cg_section(j: Job, s: u32, c_in: vec3<f32>, lw: vec3<f32>, midgrey: f32) -> vec3<f32> {
    var c = c_in;
    switch s {
        case 0u: {
            c = op_exposure_rgb(c, gp(j, 0u), vec3<f32>(gp(j, 1u), gp(j, 2u), gp(j, 3u)));
        }
        case 1u: {
            // gain in stops around middle gray
            c = op_tone(c, lw, midgrey, gp(j, 4u), gp(j, 5u), gp(j, 6u), gp(j, 7u));
        }
        case 2u: {
            // global ÷10, R/G/B ÷3, around the pivot
            c = op_contrast_rgb(c, gp(j, 8u), vec3<f32>(gp(j, 9u), gp(j, 10u), gp(j, 11u)), gp(j, 12u));
        }
        case 3u: {
            c = op_white_balance(c, gp(j, 13u), gp(j, 14u));
        }
        case 4u: {
            c = op_tone_curve(c, lw, vec4<f32>(gp(j, 15u), gp(j, 16u), gp(j, 17u), gp(j, 18u)));
        }
        case 5u: {
            var mixer = array<vec3<f32>, 8>();
            for (var m = 0u; m < 8u; m = m + 1u) {
                mixer[m] = vec3<f32>(gp(j, 22u + 3u * m), gp(j, 23u + 3u * m), gp(j, 24u + 3u * m));
            }
            if (gp(j, 104u) > 0.5) {
                c = op_mixer_ok(c, gp(j, 19u), gp(j, 20u), gp(j, 21u), mixer);
            } else {
                c = op_hsl_mixer(c, lw, gp(j, 19u), gp(j, 20u), gp(j, 21u), mixer);
            }
        }
        case 6u: {
            // simple zones on luma 0..1
            let l2 = clamp(dot(lw, c), 0.0, 1.0);
            let ws = (1.0 - l2) * (1.0 - l2);
            let wh = l2 * l2;
            c = cg_balance(j, 46u, vec3<f32>(ws, max(0.0, 1.0 - ws - wh), wh), c);
        }
        case 7u: {
            // log zones over 5 stops
            let z = log_zone(dot(lw, c), midgrey, 5.0);
            let ws = (1.0 - z) * (1.0 - z);
            let wh = z * z;
            c = cg_balance(j, 59u, vec3<f32>(ws, max(0.0, 1.0 - ws - wh), wh), c);
        }
        case 8u: {
            var wheels = array<vec3<f32>, 4>();
            for (var m = 0u; m < 4u; m = m + 1u) {
                wheels[m] = vec3<f32>(gp(j, 72u + 3u * m), gp(j, 73u + 3u * m), gp(j, 74u + 3u * m));
            }
            c = op_color_wheels(c, lw, midgrey, wheels, gp(j, 84u));
        }
        case 9u: {
            c = op_vibrance(c, lw, gp(j, 85u));
        }
        default: {}
    }
    return c;
}

// Detail (GearGrading Texture / Clarity / Dehaze): unsharp mask in log2 against the blurs of
// the node's input (a[0] small, a[1] medium, a[2] large; settings 101..103).
fn cg_detail(j: Job, c: vec3<f32>, x: u32, y: u32) -> vec3<f32> {
    let tx = gp(j, 101u);
    let cl = gp(j, 102u);
    let dh = gp(j, 103u);
    if (tx == 0.0 && cl == 0.0 && dh == 0.0) {
        return c;
    }
    let bs = load_or(j.a[0], x, y, vec4<f32>(c, 1.0)).rgb;
    let bm = load_or(j.a[1], x, y, vec4<f32>(c, 1.0)).rgb;
    let bl = load_or(j.a[2], x, y, vec4<f32>(c, 1.0)).rgb;
    let e = vec3<f32>(1e-6);
    let lc = log2(max(c, e));
    let d = (tx * (lc - log2(max(bs, e))) + cl * (lc - log2(max(bm, e))) + dh * 1.5 * (lc - log2(max(bl, e)))) * (1.8 / 3.0);
    return select(c, exp2(lc + d), c > e);
}

// Volumes: the relief of the light at two scales, the colour kept. The luminance (log) against the
// node's input blurred small (a[5]), and that blur against a large one (a[6]); settings 105 small
// shapes, 106 large ones, 107 the bright areas spared. What it adds fades as it grows, so nothing
// burns; the darkest tones, mostly noise, are left out by the 0.004 added to every luminance.
fn cg_volumes(j: Job, c: vec3<f32>, lw: vec3<f32>, x: u32, y: u32) -> vec3<f32> {
    let small = gp(j, 105u);
    let large = gp(j, 106u);
    if (small == 0.0 && large == 0.0) {
        return c;
    }
    let bs = load_or(j.a[5], x, y, vec4<f32>(c, 1.0)).rgb;
    let bl = load_or(j.a[6], x, y, vec4<f32>(bs, 1.0)).rgb;
    let a = max(c, vec3<f32>(0.0));
    let la = log2(dot(lw, a) + 0.0041) * 0.69314718;
    let ls = log2(max(dot(lw, bs), 0.0) + 0.0041) * 0.69314718;
    let ll = log2(max(dot(lw, bl), 0.0) + 0.0041) * 0.69314718;
    var d = small * clamp(la - ls, -1.2, 1.2) + large * clamp(ls - ll, -1.6, 1.6);
    if (d > 0.0) {
        d = d * (1.0 - gp(j, 107u) * smoothstep(0.35, 1.1, max(a.r, max(a.g, a.b))));
        d = d / (1.0 + 0.45 * d);
    } else {
        d = d / (1.0 - 0.35 * d);
    }
    return c * exp2(d * 1.44269504);
}

// Highlight rolloff (108 amount, 109 start, 110 firmness, 111 whiten, 112 hue kept), in Rec.709
// primaries: each colour rounded on its own, a saturated light goes through its own hue to white as
// on film. The curve leaves `start` with the slope of the input and tends towards 1.
fn cg_roll(j: Job, x: f32) -> f32 {
    let s = gp(j, 109u);
    if (x <= s) {
        return x;
    }
    let u = (x - s) / (1.0001 - s);
    let f = gp(j, 110u);
    // u / (1 + u^f)^(1/f), by 1 / u past 1: a very strong light to the power f is more than a float holds
    return s + (1.0 - s) * min(u, 1.0) / pow(1.0 + pow(min(u, 1.0 / u), f), 1.0 / f);
}

fn cg_rolloff(j: Job, c: vec3<f32>) -> vec3<f32> {
    let amount = gp(j, 108u);
    if (amount == 0.0) {
        return c;
    }
    let t = vec3<f32>(dot(vec3<f32>(1.705051, -0.621792, -0.083259), c), dot(vec3<f32>(-0.130256, 1.140805, -0.010548), c), dot(vec3<f32>(-0.024003, -0.128969, 1.152972), c));
    let x = max(t.r, max(t.g, t.b));
    if (x <= gp(j, 109u)) {
        return c;
    }
    let top = cg_roll(j, x);
    // a colour outside Rec.709 (below 0 there) comes into it as its light grows: at once, its
    // threshold would show as an edge
    let l = select(t, t * (top / x) * (top / x), t < vec3<f32>(0.0));
    let each = vec3<f32>(cg_roll(j, l.r), cg_roll(j, l.g), cg_roll(j, l.b));
    let o = mix(each, l / x * top, vec3<f32>(gp(j, 112u)));
    let w = mix(o, vec3<f32>(max(o.r, max(o.g, o.b))), vec3<f32>(gp(j, 111u) * smoothstep(1.5, 16.0, x)));
    let r = vec3<f32>(dot(vec3<f32>(0.613097, 0.339523, 0.047379), w), dot(vec3<f32>(0.070194, 0.916354, 0.013452), w), dot(vec3<f32>(0.020616, 0.109570, 0.869815), w));
    return mix(c, r, vec3<f32>(amount));
}

// Black & White (90..93) then post-crop vignette (94..100), GearGrading's last two steps.
fn cg_finish(j: Job, c_in: vec3<f32>, lw: vec3<f32>, x: u32, y: u32) -> vec3<f32> {
    var c = c_in;
    if (gp(j, 90u) > 0.5) {
        c = vec3<f32>(dot(vec3<f32>(gp(j, 91u), gp(j, 92u), gp(j, 93u)), c));
    }
    return cg_vignette(j, c, lw, x, y);
}

// Post-crop vignette (94..100), the Grade's and the Vignette node's: the pixel's place in the
// image (level coordinates, origin bottom left).
fn cg_vignette(j: Job, c_in: vec3<f32>, lw: vec3<f32>, x: u32, y: u32) -> vec3<f32> {
    var c = c_in;
    let amount = gp(j, 94u);
    if (amount != 0.0) {
        let wi = f32(j.w);
        let hi = f32(j.h);
        let px = f32(j.tx * TILE + x);
        let py = hi - 1.0 - f32(j.ty * TILE + y);
        let cx = px / wi - gp(j, 99u);
        let cy = py / hi - gp(j, 100u);
        let round = gp(j, 96u);
        let pn = max(1.0, 2.0 + 4.0 * round);
        let aspect = wi / hi;
        var dx = abs(cx * 2.0);
        var dy = abs(cy * 2.0);
        if (round > 0.0) {
            dx = dx * ((1.0 - round) + round * select(1.0 / aspect, 1.0, aspect > 1.0));
            dy = dy * ((1.0 - round) + round * select(1.0, aspect, aspect > 1.0));
        }
        let dist = pow(pow(dx, pn) + pow(dy, pn), 1.0 / pn);
        let t = clamp((dist - gp(j, 95u)) / max(0.001, gp(j, 97u)), 0.0, 1.0);
        var f = 1.0 - amount * t * t * (3.0 - 2.0 * t);
        let prot = gp(j, 98u);
        if (prot > 0.0) {
            let l = clamp(dot(lw, c), 0.0, 1.0);
            f = f + (1.0 - f) * l * l * prot;
        }
        c = c * f;
    }
    return c;
}

// Grade: all sections, in GearGrading order.
@compute @workgroup_size(16, 16, 1)
fn k_cgrade(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load(j.a[4], g.x, g.y);
    let lw = vec3<f32>(gp(j, 87u), gp(j, 88u), gp(j, 89u));
    let midgrey = gp(j, 86u);
    var c = cg_volumes(j, src.rgb, lw, g.x, g.y);
    c = cg_section(j, 0u, c, lw, midgrey);
    c = cg_section(j, 1u, c, lw, midgrey);
    c = cg_section(j, 2u, c, lw, midgrey);
    c = cg_detail(j, c, g.x, g.y);
    c = cg_section(j, 3u, c, lw, midgrey);
    c = cg_section(j, 4u, c, lw, midgrey);
    c = cg_section(j, 5u, c, lw, midgrey);
    c = cg_section(j, 6u, c, lw, midgrey);
    c = cg_section(j, 7u, c, lw, midgrey);
    c = cg_section(j, 8u, c, lw, midgrey);
    c = cg_section(j, 9u, c, lw, midgrey);
    c = cg_finish(j, c, lw, g.x, g.y);
    c = cg_rolloff(j, c);
    let k = clamp(j.p[0], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[1]);
    store(j.out, g.x, g.y, vec4<f32>(mix(src.rgb, c, vec3<f32>(k)), src.a));
}

// Single-section Grade node (Exposure, Tone…): p[2] = section number.
@compute @workgroup_size(16, 16, 1)
fn k_cop(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load(j.a[4], g.x, g.y);
    let lw = vec3<f32>(gp(j, 87u), gp(j, 88u), gp(j, 89u));
    let midgrey = gp(j, 86u);
    let s = u32(j.p[2] + 0.5);
    var c: vec3<f32>;
    if (s == 10u) {
        c = cg_vignette(j, src.rgb, lw, g.x, g.y);
    } else {
        c = cg_section(j, s, src.rgb, lw, midgrey);
    }
    let k = clamp(j.p[0], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[1]);
    store(j.out, g.x, g.y, vec4<f32>(mix(src.rgb, c, vec3<f32>(k)), src.a));
}

// ----------------------------------------------------------------- roto --
// a[4] input; pad2 / pad3: the tile's shapes in aux:
// [nvertices, shrink, opacity, uniform feather, nfeather vertices] then the outline vertices,
// then those of the feather curve (level-0 pixels, closed outlines). p[0] > 0.5: the shapes'
// mask inverted (Roto's invert), then added to the input's alpha.
// Without a feather curve: even-odd inside + distance to the outline (antialiasing, uniform
// outward feather). With one: alpha 1 on the inner curve, 0 on the
// outer curve, smoothed ramp in between (in either direction).
fn poly_inside_dist(o: u32, nv: u32, px: vec2<f32>) -> vec2<f32> {
    var inside = false;
    var dmin = 1e30;
    for (var i = 0u; i < nv; i = i + 1u) {
        let k = (i + 1u) % nv;
        let p0 = vec2<f32>(bitcast<f32>(aux[o + 2u * i]), bitcast<f32>(aux[o + 2u * i + 1u]));
        let p1 = vec2<f32>(bitcast<f32>(aux[o + 2u * k]), bitcast<f32>(aux[o + 2u * k + 1u]));
        if ((p0.y > px.y) != (p1.y > px.y)) {
            let xi = p0.x + (px.y - p0.y) * (p1.x - p0.x) / (p1.y - p0.y);
            if (px.x < xi) {
                inside = !inside;
            }
        }
        let e = p1 - p0;
        let h = clamp(dot(px - p0, e) / max(dot(e, e), 1e-9), 0.0, 1.0);
        dmin = min(dmin, length(px - p0 - e * h));
    }
    return vec2<f32>(select(0.0, 1.0, inside), dmin);
}

@compute @workgroup_size(16, 16, 1)
fn k_roto(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let pix = f32(1u << j.level);
    let px = (vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5) * pix;
    let inv = j.p[0] > 0.5;
    var a = select(src.a, 0.0, inv);
    var o = j.pad2;
    for (var s = 0u; s < j.pad3; s = s + 1u) {
        let nv = aux[o];
        let sub = aux[o + 1u];
        let op = bitcast<f32>(aux[o + 2u]);
        let fe = bitcast<f32>(aux[o + 3u]);
        let nf = aux[o + 4u];
        o = o + 5u;
        let sh = poly_inside_dist(o, nv, px);
        o = o + 2u * nv;
        var cov = 0.0;
        if (nf > 0u) {
            let fh = poly_inside_dist(o, nf, px);
            o = o + 2u * nf;
            let in_s = sh.x > 0.5;
            let in_f = fh.x > 0.5;
            if (in_s && in_f) {
                cov = clamp(0.5 + max(sh.y, fh.y) / pix, 0.0, 1.0);
            } else if (in_s || in_f) {
                // inside the band: 1 on the inner curve, 0 on the outer curve
                let d_out = select(fh.y, sh.y, in_s);
                let d_in = select(sh.y, fh.y, in_s);
                let t = clamp(d_out / max(d_out + d_in, 1e-6), 0.0, 1.0);
                cov = t * t * (3.0 - 2.0 * t);
            } else {
                // outside both curves: the band already reached 0 on the outer one (no half-covered
                // ring of pixels just beyond it)
                cov = 0.0;
            }
        } else {
            let sd = select(-sh.y, sh.y, sh.x > 0.5);
            if (fe > pix) {
                cov = sstep(-fe, 0.0, sd);
            } else {
                cov = clamp(sd / pix + 0.5, 0.0, 1.0);
            }
        }
        cov = cov * op;
        a = select(a + (1.0 - a) * cov, a * (1.0 - cov), sub == 1u);
    }
    if (inv) {
        a = src.a + (1.0 - src.a) * (1.0 - a);
    }
    // no input: the mask also shows in rgb (white inside the shapes)
    let rgb = select(src.rgb, vec3<f32>(a), j.a[4] == NONE);
    store(j.out, g.x, g.y, vec4<f32>(rgb, a));
}

// ------------------------------------------------------- mask combine --
// a[4] own result of a mask node, b[4] connected mask; p[0] mode:
// 0 add (clamped sum), 1 subtract (connected mask − this node, clamped at 0), 2 intersection.
// An rgb that showed the mask (rgb = alpha) follows the new alpha.
@compute @workgroup_size(16, 16, 1)
fn k_mask_combine(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let own = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let m = clamp(load_or(j.b[4], g.x, g.y, vec4<f32>(0.0)).a, 0.0, 1.0);
    let o = clamp(own.a, 0.0, 1.0);
    let mode = u32(j.p[0] + 0.5);
    var a = clamp(o + m, 0.0, 1.0);
    if (mode == 1u) {
        a = clamp(m - o, 0.0, 1.0);
    } else if (mode == 2u) {
        a = o * m;
    }
    let shows_mask = all(abs(own.rgb - vec3<f32>(own.a)) < vec3<f32>(1e-4));
    let rgb = select(own.rgb, vec3<f32>(a), shows_mask);
    store(j.out, g.x, g.y, vec4<f32>(rgb, a));
}

// ----------------------------------------------------------------- glow --
// GearGlow extraction: brightness = max(R, G, B), soft relative threshold
// preserving energy, glow saturation in Y-chromaticity (Rec.709). Alpha = 0.
@compute @workgroup_size(16, 16, 1)
fn k_glow_extract(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let c = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    // identity (GearFlare veil): the image as is, alpha included
    if (j.p[3] > 0.5) {
        store(j.out, g.x, g.y, c);
        return;
    }
    var rgb = max(c.rgb, vec3<f32>(0.0));
    let br = max(rgb.r, max(rgb.g, rgb.b));
    let thr = max(j.p[0], 0.0);
    let knee = max(thr * clamp(j.p[1], 0.0, 1.0), 1e-4);
    var soft = clamp(br - thr + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee);
    let contrib = clamp(max(soft, br - thr) / max(br, 1e-4), 0.0, 1.0);
    rgb = rgb * contrib;
    let y = dot(vec3<f32>(0.2126, 0.7152, 0.0722), rgb);
    rgb = max(vec3<f32>(y) + (rgb - vec3<f32>(y)) * j.p[2], vec3<f32>(0.0));
    store(j.out, g.x, g.y, vec4<f32>(rgb, 0.0));
}

// GearGlow composite. a[4] source, b[4] mask. pad2: aux block
// [n octaves, glow only, blend (0 plus, 1 screen, 2 hypot), mix, invert mask,
//  then per octave: table of blurred tiles, weights r, g, b (× intensity), level, width, height].
fn std_screen(a: f32, b: f32) -> f32 {
    if (a <= 1.0 && b <= 1.0) {
        return a + b - a * b;
    }
    return max(a, b);
}

@compute @workgroup_size(16, 16, 1)
fn k_glow(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let pix = f32(1u << j.level);
    let px0 = (vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5) * pix;
    let o = j.pad2;
    let n = aux[o];
    var glow = vec3<f32>(0.0);
    for (var k = 0u; k < n; k = k + 1u) {
        let b = o + 5u + 7u * k;
        let tab = aux[b];
        let wgt = vec3<f32>(bitcast<f32>(aux[b + 1u]), bitcast<f32>(aux[b + 2u]), bitcast<f32>(aux[b + 3u]));
        let lk = aux[b + 4u];
        let s = src_bilinear(tab, aux[b + 5u], aux[b + 6u], px0 / f32(1u << lk));
        glow = glow + s.rgb * wgt;
    }
    let A = vec4<f32>(glow, 0.0);
    var res = A;
    if (aux[o + 1u] == 0u) {
        let op = aux[o + 2u];
        if (op == 0u) {
            res = src + A;
        } else if (op == 1u) {
            res = vec4<f32>(std_screen(A.r, src.r), std_screen(A.g, src.g), std_screen(A.b, src.b), std_screen(A.a, src.a));
        } else {
            res = sqrt(A * A + src * src);
        }
    }
    var m = 1.0;
    if (j.b[4] != NONE) {
        m = clamp(load(j.b[4], g.x, g.y).a, 0.0, 1.0);
        if (aux[o + 4u] == 1u) {
            m = 1.0 - m;
        }
    }
    let k = clamp(bitcast<f32>(aux[o + 3u]), 0.0, 1.0) * m;
    store(j.out, g.x, g.y, mix(src, res, k));
}

// ------------------------------------------------------------- datamask --
// Port of the Gear DataMask gizmo. a[k] / b[k]: neighbor tiles (3×3) of the data pass
// (b = second half of a float tile, NONE for half). pad0: settings in aux
// [shape, rmin, rmax, threshold, invert, alpha→rgb, filter, pos×3, size×3, rotation 3×3].
// pad3 = 1: mask connected, its 9 neighbor tiles in aux from pad2.
fn dm_p(j: Job, i: u32) -> f32 {
    return bitcast<f32>(aux[j.pad0 + i]);
}

fn nb_index(j: Job, gx: i32, gy: i32) -> vec3<i32> {
    let cx = clamp(gx, 0, i32(j.w) - 1);
    let cy = clamp(gy, 0, i32(j.h) - 1);
    let dx = cx / i32(TILE) - i32(j.tx) + 1;
    let dy = cy / i32(TILE) - i32(j.ty) + 1;
    return vec3<i32>(dy * 3 + dx, cx - (cx / i32(TILE)) * i32(TILE), cy - (cy / i32(TILE)) * i32(TILE));
}

fn dm_data(j: Job, gx: i32, gy: i32) -> vec4<f32> {
    let n = nb_index(j, gx, gy);
    if (n.x < 0 || n.x > 8) {
        return vec4<f32>(0.0);
    }
    var aa = j.a;
    var bb = j.b;
    let s0 = aa[n.x];
    let s1 = bb[n.x];
    if (s0 == NONE) {
        return vec4<f32>(0.0);
    }
    if (s1 == NONE) {
        return load(s0, u32(n.y), u32(n.z));
    }
    let i = (u32(n.z) * TILE + u32(n.y)) * 2u;
    return vec4<f32>(bitcast<f32>(rd(s0, i)), bitcast<f32>(rd(s0, i + 1u)), bitcast<f32>(rd(s1, i)), bitcast<f32>(rd(s1, i + 1u)));
}

// gizmo mask: Invert (option), Clamp 0..threshold (above = 1); no mask: 1
fn dm_mask(j: Job, gx: i32, gy: i32) -> f32 {
    if (j.pad3 == 0u) {
        return 1.0;
    }
    let n = nb_index(j, gx, gy);
    if (n.x < 0 || n.x > 8) {
        return 0.0;
    }
    let slot = aux[j.pad2 + u32(n.x)];
    if (slot == NONE) {
        return 0.0;
    }
    var m = load(slot, u32(n.y), u32(n.z)).a;
    if (dm_p(j, 4u) > 0.5) {
        m = 1.0 - m;
    }
    if (m < 0.0) {
        return 0.0;
    }
    if (m > dm_p(j, 3u)) {
        return 1.0;
    }
    return m;
}

// smoothstep; equal bounds = step
fn std_smooth(e0: f32, e1: f32, x: f32) -> f32 {
    if (e1 <= e0) {
        return select(0.0, 1.0, x >= e1);
    }
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// shape at the pixel: rgb = alpha (or local coordinates), alpha = sphere / cube
fn dm_shape(j: Job, gx: i32, gy: i32) -> vec4<f32> {
    let d = dm_data(j, gx, gy).rgb - vec3<f32>(dm_p(j, 7u), dm_p(j, 8u), dm_p(j, 9u));
    if (dm_p(j, 0u) > 1.5) {
        // gradient from pos (0) to end (1), Ramp profile and midpoint
        let ax = vec3<f32>(dm_p(j, 22u), dm_p(j, 23u), dm_p(j, 24u)) - vec3<f32>(dm_p(j, 7u), dm_p(j, 8u), dm_p(j, 9u));
        let t = dot(d, ax) / max(dot(ax, ax), 1e-12);
        let ga = ramp_profile(t, dm_p(j, 26u), u32(dm_p(j, 25u) + 0.5));
        return vec4<f32>(select(d, vec3<f32>(ga), dm_p(j, 5u) > 0.5), ga);
    }
    let r0 = vec3<f32>(dm_p(j, 13u), dm_p(j, 14u), dm_p(j, 15u));
    let r1 = vec3<f32>(dm_p(j, 16u), dm_p(j, 17u), dm_p(j, 18u));
    let r2 = vec3<f32>(dm_p(j, 19u), dm_p(j, 20u), dm_p(j, 21u));
    let l = vec3<f32>(dot(r0, d), dot(r1, d), dot(r2, d));
    let sz = vec3<f32>(dm_p(j, 10u), dm_p(j, 11u), dm_p(j, 12u));
    let rmin = dm_p(j, 1u);
    let rmax = dm_p(j, 2u);
    var a = 0.0;
    if (dm_p(j, 0u) > 0.5) {
        let x = std_smooth(0.0, rmax - rmin, clamp(rmax * sz.x - abs(l.x), 0.0, rmax * sz.x));
        let y = std_smooth(0.0, rmax - rmin, clamp(rmax * sz.y - abs(l.y), 0.0, rmax * sz.y));
        let z = std_smooth(0.0, rmax - rmin, clamp(rmax * sz.z - abs(l.z), 0.0, rmax * sz.z));
        a = x * y * z;
    } else {
        let dist = length(l * sz);
        a = std_smooth(0.0, rmax - rmin, rmax - dist);
    }
    let rgb = select(l, vec3<f32>(a), dm_p(j, 5u) > 0.5);
    return vec4<f32>(rgb, a);
}

@compute @workgroup_size(16, 16, 1)
fn k_datamask(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let gx = i32(j.tx * TILE + g.x);
    let gy = i32(j.ty * TILE + g.y);
    let mc = dm_mask(j, gx, gy);
    let rc = dm_shape(j, gx, gy) * mc;
    var o = rc;
    // gizmo filter: out = mask × mix(dilate(R), R, mask) with R = shape × mask
    if (j.pad3 == 1u && dm_p(j, 6u) > 0.5) {
        var mx = vec4<f32>(-1e30);
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                mx = max(mx, dm_shape(j, gx + dx, gy + dy) * dm_mask(j, gx + dx, gy + dy));
            }
        }
        o = mix(mx, rc, mc) * mc;
    }
    store(j.out, g.x, g.y, o);
}

// ----------------------------------------------------------------- ramp --
// p[0..4] p0, p1 (level-0 pixels); p[4] 0 linear, 1 radial; p[5] profile (0 linear,
// 1 smooth, 2 smooth0, 3 smooth1); p[6] midpoint; p[7..11] color 0; p[11..15] color 1.
// No input: the gradient alone; with input: the gradient over the input (over).
// Exact copy of RampParams::profile.
fn ramp_profile(t_in: f32, mid: f32, interp: u32) -> f32 {
    var t = clamp(t_in, 0.0, 1.0);
    let m = clamp(mid, 0.01, 0.99);
    if (abs(m - 0.5) > 1e-4 && t > 0.0) {
        t = pow(t, log(0.5) / log(m));
    }
    switch interp {
        case 1u: { t = t * t * (3.0 - 2.0 * t); }
        case 2u: { t = t * t; }
        case 3u: { t = 1.0 - (1.0 - t) * (1.0 - t); }
        default: {}
    }
    return t;
}

// Reference size of free-form points (RAMP_SPREAD_REF on the Rust side).
const RAMP_SPREAD_REF: f32 = 200.0;

@compute @workgroup_size(16, 16, 1)
fn k_ramp(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let pix = f32(1u << j.level);
    let px = (vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5) * pix;
    let p0 = vec2<f32>(j.p[0], j.p[1]);
    let p1 = vec2<f32>(j.p[2], j.p[3]);
    let d = p1 - p0;
    var c = vec4<f32>(0.0);
    if (j.p[4] > 1.5) {
        // free form: vertices (x, y, r, g, b, a, size). Distances relative to each vertex's
        // size (× RAMP_SPREAD_REF / size: at the reference size, nothing changes).
        // Line: color of the nearest spot on the line; with soft transition, average
        // over the whole line weighted by length / distance⁴. Lone points: nearest point,
        // or average weighted by 1 / distance⁴. Fade: the color fades out at the point's size.
        let flags = u32(j.p[15] + 0.5);
        let soft = (flags & 1u) != 0u;
        let pts = (flags & 2u) != 0u;
        let fade = (flags & 4u) != 0u;
        var acc = vec4<f32>(0.0);
        var wsum = 0.0;
        var best = 1e30;
        // smallest distance relative to size (1 = on the circle's edge)
        var near = 1e30;
        let o = j.pad2;
        let n = j.pad3;
        for (var k = 0u; k < n; k = k + 1u) {
            let b = o + 7u * k;
            let a = vec2<f32>(bitcast<f32>(aux[b]), bitcast<f32>(aux[b + 1u]));
            let ca = vec4<f32>(bitcast<f32>(aux[b + 2u]), bitcast<f32>(aux[b + 3u]), bitcast<f32>(aux[b + 4u]), bitcast<f32>(aux[b + 5u]));
            let ra = bitcast<f32>(aux[b + 6u]);
            if (pts || k + 1u == n) {
                let dd = dot(px - a, px - a);
                let sa = RAMP_SPREAD_REF / ra;
                let de = dd * sa * sa;
                near = min(near, dd / (ra * ra));
                if (pts && soft) {
                    let w = 1.0 / (de * de + 1e-3);
                    acc = acc + w * ca;
                    wsum = wsum + w;
                }
                if (de < best) {
                    best = de;
                    c = ca;
                }
                if (pts) {
                    continue;
                }
                break;
            }
            let e = o + 7u * (k + 1u);
            let q = vec2<f32>(bitcast<f32>(aux[e]), bitcast<f32>(aux[e + 1u]));
            let cb = vec4<f32>(bitcast<f32>(aux[e + 2u]), bitcast<f32>(aux[e + 3u]), bitcast<f32>(aux[e + 4u]), bitcast<f32>(aux[e + 5u]));
            let rb = bitcast<f32>(aux[e + 6u]);
            let ab = q - a;
            let u = clamp(dot(px - a, ab) / max(dot(ab, ab), 1e-9), 0.0, 1.0);
            let h = px - (a + ab * u);
            let dd = dot(h, h);
            let r = mix(ra, rb, u);
            let sr = RAMP_SPREAD_REF / r;
            let de = dd * sr * sr;
            near = min(near, dd / (r * r));
            if (soft) {
                let w = length(ab) / (de * de + 1e-3);
                acc = acc + w * mix(ca, cb, u);
                wsum = wsum + w;
            }
            if (de < best) {
                best = de;
                c = mix(ca, cb, u);
            }
        }
        if (soft && wsum > 0.0) {
            c = acc / wsum;
        }
        if (fade) {
            // full at the center, zero at the circle's edge (soft fade)
            let f = 1.0 - smoothstep(0.0, 1.0, sqrt(near));
            c = vec4<f32>(c.rgb, c.a * f);
            if (j.a[4] == NONE) {
                c = vec4<f32>(c.rgb * f, c.a);
            }
        }
    } else {
        var t = 0.0;
        if (j.p[4] > 0.5) {
            t = length(px - p0) / max(length(d), 1e-6);
        } else {
            t = dot(px - p0, d) / max(dot(d, d), 1e-9);
        }
        let v = ramp_profile(t, j.p[6], u32(j.p[5] + 0.5));
        let c0 = vec4<f32>(j.p[7], j.p[8], j.p[9], j.p[10]);
        let c1 = vec4<f32>(j.p[11], j.p[12], j.p[13], j.p[14]);
        c = mix(c0, c1, v);
    }
    var o = c;
    if (j.a[4] != NONE) {
        o = vec4<f32>(c.rgb * c.a + src.rgb * (1.0 - c.a), c.a + src.a * (1.0 - c.a));
    }
    store(j.out, g.x, g.y, o);
}

// ------------------------------------------------------------ rotopaint --
// a[4] input; pad0 = tile table of the image below the pass [tx0, ty0, nx, ny, slots…];
// pad2 / pad3: strokes [ndabs, tool, opacity, hardness, flow, radius, 1/k, r, g, b, a, dx, dy, e]
// then ndabs × [x, y] (smear: [x, y, ox, oy], where the dab picks the image up from).
// Tools: 0 brush, 1 clone (source = point + offset), 2 eraser, 3 dodge and 4 burn (e: gain),
// 5 blur and 6 sharpen (e: blur radius, level-0 pixels), 7 smear.
fn src_texel(tab: u32, w: u32, h: u32, x: i32, y: i32) -> vec4<f32> {
    if (tab == NONE) {
        return vec4<f32>(0.0);
    }
    let cx = u32(clamp(x, 0, i32(w) - 1));
    let cy = u32(clamp(y, 0, i32(h) - 1));
    let tx = cx / TILE;
    let ty = cy / TILE;
    let dx = i32(tx) - i32(aux[tab]);
    let dy = i32(ty) - i32(aux[tab + 1u]);
    let nx = i32(aux[tab + 2u]);
    let ny = i32(aux[tab + 3u]);
    if (dx < 0 || dy < 0 || dx >= nx || dy >= ny) {
        return vec4<f32>(0.0);
    }
    let slot = aux[tab + 4u + u32(dy * nx + dx)];
    if (slot == NONE) {
        return vec4<f32>(0.0);
    }
    return load(slot, cx - tx * TILE, cy - ty * TILE);
}

// q: position at the current level (pixel centers at +0.5), bilinear interpolation
fn src_bilinear(tab: u32, w: u32, h: u32, q: vec2<f32>) -> vec4<f32> {
    let f = q - 0.5;
    let i0 = floor(f);
    let t = f - i0;
    let x = i32(i0.x);
    let y = i32(i0.y);
    let a = mix(src_texel(tab, w, h, x, y), src_texel(tab, w, h, x + 1, y), t.x);
    let b = mix(src_texel(tab, w, h, x, y + 1), src_texel(tab, w, h, x + 1, y + 1), t.x);
    return mix(a, b, t.y);
}

// brush blur: the centre and three rings of eight samples (at 1/3, 2/3 and 1 of the radius,
// every other ring turned by 22.5°), Gaussian weights exp(-2 r²)
const RP_DIR = array<vec2<f32>, 16>(
    vec2<f32>(1.0, 0.0), vec2<f32>(0.70710677, 0.70710677), vec2<f32>(0.0, 1.0), vec2<f32>(-0.70710677, 0.70710677),
    vec2<f32>(-1.0, 0.0), vec2<f32>(-0.70710677, -0.70710677), vec2<f32>(0.0, -1.0), vec2<f32>(0.70710677, -0.70710677),
    vec2<f32>(0.9238795, 0.38268343), vec2<f32>(0.38268343, 0.9238795), vec2<f32>(-0.38268343, 0.9238795), vec2<f32>(-0.9238795, 0.38268343),
    vec2<f32>(-0.9238795, -0.38268343), vec2<f32>(-0.38268343, -0.9238795), vec2<f32>(0.38268343, -0.9238795), vec2<f32>(0.9238795, -0.38268343),
);
const RP_RING_W = array<f32, 3>(0.8007374, 0.41111228, 0.13533528);

// q: pixel centre at the current level; rad: radius in pixels of the level
fn src_blur(tab: u32, w: u32, h: u32, q: vec2<f32>, rad: f32) -> vec4<f32> {
    var acc = src_bilinear(tab, w, h, q);
    var wsum = 1.0;
    if (rad < 0.5) {
        return acc;
    }
    for (var ring = 0u; ring < 3u; ring = ring + 1u) {
        let r = rad * f32(ring + 1u) / 3.0;
        let wt = RP_RING_W[ring];
        let turn = (ring % 2u) * 8u;
        for (var k = 0u; k < 8u; k = k + 1u) {
            acc = acc + src_bilinear(tab, w, h, q + RP_DIR[turn + k] * r) * wt;
            wsum = wsum + wt;
        }
    }
    return acc / wsum;
}

@compute @workgroup_size(16, 16, 1)
fn k_rpaint(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let orig = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let pix = f32(1u << j.level);
    let px = (vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5) * pix;
    var c = orig;
    // coverage of all strokes ("paint only" mode, p[0])
    var cov = 0.0;
    var o = j.pad2;
    for (var s = 0u; s < j.pad3; s = s + 1u) {
        let nd = aux[o];
        let tool = aux[o + 1u];
        let op = bitcast<f32>(aux[o + 2u]);
        let hard = bitcast<f32>(aux[o + 3u]);
        let flow = bitcast<f32>(aux[o + 4u]);
        let r = bitcast<f32>(aux[o + 5u]);
        let ik = bitcast<f32>(aux[o + 6u]);
        let col = vec4<f32>(bitcast<f32>(aux[o + 7u]), bitcast<f32>(aux[o + 8u]), bitcast<f32>(aux[o + 9u]), bitcast<f32>(aux[o + 10u]));
        let off = vec2<f32>(bitcast<f32>(aux[o + 11u]), bitcast<f32>(aux[o + 12u]));
        let e = bitcast<f32>(aux[o + 13u]);
        o = o + 14u;
        let stride = select(2u, 4u, tool == 7u);
        let rr = max(r, pix);
        let gain = (r * r) / (rr * rr) * flow;
        var a = 0.0;
        // smear: what the dabs picked up, weighted by their dose
        var pick = vec4<f32>(0.0);
        var pw = 0.0;
        for (var q = 0u; q < nd; q = q + 1u) {
            let ctr = vec2<f32>(bitcast<f32>(aux[o]), bitcast<f32>(aux[o + 1u]));
            let dab_o = o;
            o = o + stride;
            let d = length(px - ctr);
            if (d >= rr + pix) {
                continue;
            }
            let edge = clamp((rr - d) / pix + 0.5, 0.0, 1.0);
            let f = dab_profile(d / rr, hard) * edge * gain;
            let rest = 1.0 - f;
            let dose = select(1.0 - pow(rest, ik), 1.0, rest <= 0.0);
            a = a + (1.0 - a) * dose;
            if (tool == 7u && dose > 0.0) {
                let so = vec2<f32>(bitcast<f32>(aux[dab_o + 2u]), bitcast<f32>(aux[dab_o + 3u]));
                pick = pick + src_bilinear(j.pad0, j.w, j.h, (px + so) / pix) * dose;
                pw = pw + dose;
            }
        }
        a = a * op;
        if (a <= 0.0) {
            continue;
        }
        cov = cov + (1.0 - cov) * a;
        if (tool == 0u) {
            c = mix(c, col, a);
        } else if (tool == 1u) {
            let sv = src_bilinear(j.pad1, j.w, j.h, (px + off) / pix);
            c = mix(c, sv, a);
        } else if (tool == 3u || tool == 4u) {
            c = vec4<f32>(mix(c.rgb, c.rgb * e, a), c.a);
        } else if (tool == 5u) {
            c = mix(c, src_blur(j.pad0, j.w, j.h, px / pix, e / pix), a);
        } else if (tool == 6u) {
            let sv = src_bilinear(j.pad0, j.w, j.h, px / pix);
            let bl = src_blur(j.pad0, j.w, j.h, px / pix, e / pix);
            c = mix(c, sv + (sv - bl), a);
        } else if (tool == 7u) {
            if (pw > 0.0) {
                c = mix(c, pick / pw, a);
            }
        } else {
            c = mix(c, orig, a);
        }
    }
    if (j.p[0] > 0.5) {
        c = vec4<f32>(c.rgb * cov, cov);
    }
    store(j.out, g.x, g.y, c);
}

// -------------------------------------------------------------- merge --
// Merge modes, measured (parity/merge): same formula for r, g, b and
// alpha, with the reference edge cases (negative values, above 1, zero alpha).
// Numbers: 0 over, 1 plus, 2 multiply, 3 screen, 4 divide, 5 minus, 6 alpha from A (Adam),
// 7 atop, 8 average, 9 color-burn, 10 color-dodge, 11 conjoint-over, 12 copy, 13 difference,
// 14 disjoint-over, 15 exclusion, 16 from, 17 geometric, 18 hard-light, 19 hypot, 20 in, 21 mask,
// 22 matte, 23 max, 24 min, 25 out, 26 overlay, 27 soft-light, 28 stencil, 29 under, 30 xor.
fn std_screen_m(a: f32, b: f32) -> f32 {
    if (a >= 0.0 && a <= 1.0 && b >= 0.0 && b <= 1.0) {
        return a + b - a * b;
    }
    return max(a, b);
}

fn std_merge(op: u32, A: f32, B: f32, a: f32, b: f32) -> f32 {
    switch op {
        case 0u: { return A + B * (1.0 - a); }
        case 1u: { return A + B; }
        case 2u: { return select(A * B, A, A < 0.0 && B < 0.0); }
        case 3u: { return std_screen_m(A, B); }
        case 4u: { return select(A, A / B, B > 0.0); }
        case 5u: { return A - B; }
        case 7u: { return A * b + B * (1.0 - a); }
        case 8u: { return (A + B) * 0.5; }
        case 9u: {
            if (A <= 0.0) { return 0.0; }
            return max(1.0 - (1.0 - max(B, 0.0)) / A, 0.0);
        }
        case 10u: {
            let x = clamp(A, 0.0, 1.0);
            if (x >= 1.0) { return 1.0; }
            return min(clamp(B, 0.0, 1.0) / (1.0 - x), 1.0);
        }
        case 11u: {
            if (a > b) { return A; }
            if (b > 0.0) { return A + B * (1.0 - a / b); }
            return A + B;
        }
        case 12u: { return A; }
        case 13u: { return abs(A - B); }
        case 14u: {
            if (a + b < 1.0) { return A + B; }
            if (b > 0.0) { return A + B * (1.0 - a) / b; }
            return A;
        }
        case 15u: { return select(A + B - 2.0 * A * B, A + B, A < 0.0 || B < 0.0); }
        case 16u: { return B - A; }
        case 17u: { return select(0.0, 2.0 * A * B / (A + B), A > 0.0 && B > 0.0); }
        case 18u: {
            let x = max(A, 0.0);
            let y = max(B, 0.0);
            if (x < 0.5) { return 2.0 * x * y; }
            return std_screen_m(clamp(2.0 * x - 1.0, 0.0, 1.0), min(y, 1.0));
        }
        case 19u: { return sqrt(A * A + B * B); }
        case 20u: { return A * b; }
        case 21u: { return B * a; }
        case 22u: { return A * a + B * (1.0 - a); }
        case 23u: { return max(A, B); }
        case 24u: { return min(A, B); }
        case 25u: { return A * (1.0 - b); }
        case 26u: {
            let x = max(A, 0.0);
            let y = max(B, 0.0);
            if (y < 0.5) { return 2.0 * x * y; }
            return std_screen_m(min(x, 1.0), clamp(2.0 * y - 1.0, 0.0, 1.0));
        }
        case 27u: {
            let x = max(A, 0.0);
            let y = max(B, 0.0);
            if (x * y < 1.0) { return y * (2.0 * x + y * (1.0 - x * y)); }
            return 2.0 * x * y;
        }
        case 28u: { return B * (1.0 - a); }
        case 29u: { return A * (1.0 - b) + B; }
        case 30u: { return A * (1.0 - b) + B * (1.0 - a); }
        default: { return A + B * (1.0 - a); }
    }
}

@compute @workgroup_size(16, 16, 1)
fn k_merge(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let a = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    // B absent (NONE): transparent black
    let b = load_or(j.b[4], g.x, g.y, vec4<f32>(0.0));
    let op = u32(j.p[0]);
    var r = vec4<f32>(0.0);
    if (op == 6u) {
        // alpha: rgb from B, alpha from A
        r = vec4<f32>(b.rgb, a.a);
    } else {
        r = vec4<f32>(std_merge(op, a.r, b.r, a.a, b.a), std_merge(op, a.g, b.g, a.a, b.a), std_merge(op, a.b, b.b, a.a, b.a), std_merge(op, a.a, b.a, a.a, b.a));
        if (op == 22u) {
            // matte: alpha as in over
            r.a = a.a + b.a * (1.0 - a.a);
        }
    }
    // p[2] invert mask; a[0] = mask (alpha)
    let mix_ = clamp(j.p[1], 0.0, 1.0) * mask_at(j.a[0], g.x, g.y, j.p[2]);
    store(j.out, g.x, g.y, b + (r - b) * mix_);
}

// Merge "also merge" (params[3]): a layer other than rgba, merged with the same mode as rgba.
// a[0..1] layer of A (float slot pair if p[4]), b[0..1] layer of B (float if p[5]); a missing
// layer reads as 0. a[2] / b[2]: rgba of A / B (their alphas drive the modes that use them).
// a[3] mask. p[0] mode, p[1] mix, p[2] invert mask, p[6] float output (out + pad2).
@compute @workgroup_size(16, 16, 1)
fn k_merge_layer(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let la = hs_in(j.a[0], j.a[1], j.p[4], g.x, g.y);
    let lb = hs_in(j.b[0], j.b[1], j.p[5], g.x, g.y);
    let aa = load_or(j.a[2], g.x, g.y, vec4<f32>(0.0)).a;
    let ab = load_or(j.b[2], g.x, g.y, vec4<f32>(0.0)).a;
    let op = u32(j.p[0]);
    var r = lb;
    if (op != 6u) {
        r = vec4<f32>(std_merge(op, la.x, lb.x, aa, ab), std_merge(op, la.y, lb.y, aa, ab), std_merge(op, la.z, lb.z, aa, ab), std_merge(op, la.w, lb.w, aa, ab));
    }
    let mix_ = clamp(j.p[1], 0.0, 1.0) * mask_at(j.a[3], g.x, g.y, j.p[2]);
    let o = lb + (r - lb) * mix_;
    if (j.p[6] > 0.5) {
        rw_store_f(j, g.x, g.y, o);
    } else {
        store(j.out, g.x, g.y, o);
    }
}

// ---------------------------------------------------- recomposition --
// Threshold below which albedo is treated as zero: the division would be
// unstable (and overflow half), so the light passes through as is.
const ALBEDO_EPS: f32 = 1e-4;

fn load_or(slot: u32, x: u32, y: u32, d: vec4<f32>) -> vec4<f32> {
    if (slot == NONE) {
        return d;
    }
    return load(slot, x, y);
}

// a[0] direct, a[1] indirect, a[2] original albedo
@compute @workgroup_size(16, 16, 1)
fn k_lobe_light(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let d = load_or(j.a[0], g.x, g.y, vec4<f32>(0.0));
    let i = load_or(j.a[1], g.x, g.y, vec4<f32>(0.0));
    let al = load_or(j.a[2], g.x, g.y, vec4<f32>(1.0));
    let s = d.rgb + i.rgb;
    let l = select(s, s / al.rgb, al.rgb > vec3<f32>(ALBEDO_EPS));
    store(j.out, g.x, g.y, vec4<f32>(l, d.a));
}

// a[0] light, a[1] retouched albedo. Plain multiplication: measured on
// studio renders, where albedo is zero the light is too
// (< 0.002 % of the lobe's energy).
@compute @workgroup_size(16, 16, 1)
fn k_lobe_rebuild(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let l = load_or(j.a[0], g.x, g.y, vec4<f32>(0.0));
    let ar = load_or(j.a[1], g.x, g.y, vec4<f32>(1.0));
    store(j.out, g.x, g.y, vec4<f32>(l.rgb * ar.rgb, l.a));
}

// --------------------------------------------------------------- blur --
@compute @workgroup_size(16, 16, 1)
fn k_blur(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let gx = i32(j.tx * TILE + g.x);
    let gy = i32(j.ty * TILE + g.y);
    let sigma = j.p[0];
    let style = u32(j.p[3] + 0.5);
    if (style == 2u) {
        // a round dilation of the alpha by radius p[0] (a layer style's spread): an exact distance to
        // the nearest pixel at alpha >= 0.5, the row's first (kept in .a, the alpha in .r), then the
        // column's; out: the alpha grown, in every channel
        let r = min(i32(ceil(sigma)), 255);
        let far = 1.0e4;
        if (j.p[1] < 0.5) {
            var dh = far;
            for (var d = -r; d <= r; d = d + 1) {
                let sx = gx + d;
                if (sx < 0 || sx >= i32(j.w) || gy < 0 || gy >= i32(j.h)) { continue; }
                if (sample_nb(j.a, j.tx, j.ty, j.w, j.h, sx, gy).a >= 0.5) { dh = min(dh, abs(f32(d))); }
            }
            let own = sample_nb(j.a, j.tx, j.ty, j.w, j.h, gx, gy).a;
            store(j.out, g.x, g.y, vec4<f32>(own, 0.0, 0.0, dh));
            return;
        }
        var best = far * far;
        for (var d = -r; d <= r; d = d + 1) {
            let sy = gy + d;
            if (sy < 0 || sy >= i32(j.h)) { continue; }
            let dh = sample_nb(j.a, j.tx, j.ty, j.w, j.h, gx, sy).a;
            best = min(best, dh * dh + f32(d * d));
        }
        let own = sample_nb(j.a, j.tx, j.ty, j.w, j.h, gx, gy).r;
        let a = max(own, select(0.0, 1.0, best <= sigma * sigma));
        store(j.out, g.x, g.y, vec4<f32>(a));
        return;
    }
    let tri = style == 1u;
    if (tri && sigma <= 1.0) {
        store(j.out, g.x, g.y, sample_nb(j.a, j.tx, j.ty, j.w, j.h, gx, gy));
        return;
    }
    if (sigma < 0.05) {
        store(j.out, g.x, g.y, sample_nb(j.a, j.tx, j.ty, j.w, j.h, gx, gy));
        return;
    }
    // support ±3.6 σ like the reference Blur (measured); p[2] = 1: black outside the image
    var r = min(i32(ceil(3.6 * sigma)), 255);
    if (tri) { r = min(i32(ceil(sigma)) - 1, 255); }
    let k = -0.5 / (sigma * sigma);
    let vertical = j.p[1] > 0.5;
    let zero_pad = j.p[2] > 0.5;
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var d = -r; d <= r; d = d + 1) {
        var wgt = exp(f32(d * d) * k);
        if (tri) { wgt = max(sigma - abs(f32(d)), 0.0); }
        var sx = gx;
        var sy = gy;
        if (vertical) {
            sy = gy + d;
        } else {
            sx = gx + d;
        }
        var s = vec4<f32>(0.0);
        if (!zero_pad || (sx >= 0 && sy >= 0 && sx < i32(j.w) && sy < i32(j.h))) {
            s = sample_nb(j.a, j.tx, j.ty, j.w, j.h, sx, sy);
        }
        acc = acc + s * wgt;
        wsum = wsum + wgt;
    }
    store(j.out, g.x, g.y, acc / wsum);
}

// --------------------------------------------------------- cryptomatte --
// a[4] = input rgba (half); b[2r], b[2r+1] = float pair of rank r
// (rank r = layer `<name>0r`, RGBA = id0, cov0, id1, cov1).
// p[0] = number of IDs (≤ 13), p[1] = matte only, p[2..15] = IDs (bits).
// IDs compared bit-exact, as in the Cryptomatte spec.
// Preview color of an ID (IDs are hashes: well-distributed bits).
fn id_color(id: u32) -> vec3<f32> {
    let h = id * 2654435761u;
    return vec3<f32>(f32((h >> 8u) & 255u), f32((h >> 16u) & 255u), f32((h >> 24u) & 255u)) / 255.0 * 0.85 + 0.08;
}

// Selected IDs: sorted list in `aux` (start: bits of p[2]), binary search.
fn id_selected(z: u32, id: u32, n: u32) -> bool {
    if (n == 0u) {
        return false;
    }
    let o = bitcast<u32>(jobs[z].p[2]);
    var lo = 0u;
    var hi = n;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = (lo + hi) / 2u;
        let v = aux[o + mid];
        if (v == id) {
            return true;
        }
        if (v < id) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return false;
}

// Paint strokes of a job: pad2 = start in `aux`, pad3 = number of strokes.
// Stroke: [ndabs, add, opacity, hardness, flow, radius, 1/k] then ndabs × [x, y] (level-0 pixels).
// Dabs are tightly spaced (k per Photoshop step): each deposits 1 - (1 - dose)^(1/k).
// Photoshop model: within a stroke, each dab deposits `profile × flow` over the
// previous ones (a += (1 - a) × dose); opacity caps the whole stroke; strokes
// apply in order: add toward 1, remove toward 0.
fn dab_profile(t: f32, h: f32) -> f32 {
    if (t >= 1.0) {
        return 0.0;
    }
    let u = clamp((t - h) / max(1.0 - h, 1e-4), 0.0, 1.0);
    return pow(1.0 - u * u, 1.5);
}

fn apply_strokes(j: Job, px: vec2<f32>, m_in: f32) -> f32 {
    return apply_stroke_list(j, j.pad2, j.pad3, px, m_in);
}

// the `count` strokes serialized at aux[base]
fn apply_stroke_list(j: Job, base: u32, count: u32, px: vec2<f32>, m_in: f32) -> f32 {
    var m = m_in;
    var o = base;
    // pixel size at this pyramid level: a smaller dab is widened to 1 pixel
    // keeping its total dose (no holes when zoomed out), and the edge is antialiased
    let pix = f32(1u << j.level);
    for (var s = 0u; s < count; s = s + 1u) {
        let nd = aux[o];
        let add = aux[o + 1u];
        let op = bitcast<f32>(aux[o + 2u]);
        let hard = bitcast<f32>(aux[o + 3u]);
        let flow = bitcast<f32>(aux[o + 4u]);
        let r = bitcast<f32>(aux[o + 5u]);
        let ik = bitcast<f32>(aux[o + 6u]);
        o = o + 7u;
        let rr = max(r, pix);
        let gain = (r * r) / (rr * rr) * flow;
        var a = 0.0;
        for (var q = 0u; q < nd; q = q + 1u) {
            let c = vec2<f32>(bitcast<f32>(aux[o]), bitcast<f32>(aux[o + 1u]));
            o = o + 2u;
            let d = length(px - c);
            if (d >= rr + pix) {
                continue;
            }
            let edge = clamp((rr - d) / pix + 0.5, 0.0, 1.0);
            let f = dab_profile(d / rr, hard) * edge * gain;
            let rest = 1.0 - f;
            let dose = select(1.0 - pow(rest, ik), 1.0, rest <= 0.0);
            a = a + (1.0 - a) * dose;
        }
        a = a * op;
        m = select(m * (1.0 - a), m + (1.0 - m) * a, add == 1u);
    }
    return m;
}

// p[15] = preview: objects colored by ID, selection and paint in bright yellow, alpha = matte.
// a[5], a[6]: the edge colours of ranks 0 and 1 (how far each object's own colour is from the
// plate's in its soft edges): image + alpha gives the selection its own colour there.
@compute @workgroup_size(16, 16, 1)
fn k_crypto(@builtin(global_invocation_id) g: vec3<u32>) {
    let z = g.z;
    let j = jobs[z];
    let n = u32(j.p[0]);
    let i = (g.y * TILE + g.x) * 2u;
    var matte = 0.0;
    var prev = vec3<f32>(0.0);
    var edge = vec3<f32>(0.0);
    var a = j.a;
    for (var r = 0u; r < 3u; r = r + 1u) {
        var b = j.b;
        let s0 = b[2u * r];
        let s1 = b[2u * r + 1u];
        if (s0 == NONE) {
            continue;
        }
        let ids = vec2<u32>(rd(s0, i), rd(s1, i));
        let covs = vec2<f32>(bitcast<f32>(rd(s0, i + 1u)), bitcast<f32>(rd(s1, i + 1u)));
        for (var q = 0u; q < 2u; q = q + 1u) {
            let sel = id_selected(z, ids[q], n);
            if (sel) {
                matte = matte + covs[q];
                // ranks 0 and 1: their own colour in their edges, weighted by their coverage
                let es = a[5u + q];
                if (r == 0u && es != NONE) {
                    edge = edge + load(es, g.x, g.y).rgb * covs[q];
                }
            }
            prev = prev + id_color(ids[q]) * 0.45 * covs[q];
        }
    }
    let own = edge / max(matte, 1e-4);
    matte = clamp(matte, 0.0, 1.0);
    if (j.pad3 > 0u) {
        let px = (vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5) * f32(1u << j.level);
        matte = apply_strokes(j, px, matte);
    }
    prev = mix(prev, vec3<f32>(1.0, 0.85, 0.15), matte);
    var c = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (j.a[4] != NONE) {
        c = load(j.a[4], g.x, g.y);
    }
    if (j.p[15] > 0.5) {
        store(j.out, g.x, g.y, vec4<f32>(prev, matte));
    } else if (j.p[1] > 0.5) {
        store(j.out, g.x, g.y, vec4<f32>(matte, matte, matte, matte));
    } else {
        store(j.out, g.x, g.y, vec4<f32>(c.rgb + own, matte));
    }
}

// ---------------------------------------------------------------- flare --
// Port of the GearFlare v2 kernel. Settings block in aux from pad2
// (order: FlareParams, see the engine). Pseudo-random draws arrive as tables
// (computed on CPU as in the original tool). The flare is evaluated in a frame
// (y up), at each pixel center in level-0 coordinates.
fn fp(o: u32, i: u32) -> f32 {
    return bitcast<f32>(aux[o + i]);
}
fn fu(o: u32, i: u32) -> u32 {
    return aux[o + i];
}
// modulo from the original GearFlare; GPU division is not exact (150 / 150 = 0.99999994): we
// bring the result back into [0, b) so a table is never read out of bounds
fn md(a: f32, b: f32) -> f32 {
    var r = a - b * floor(a / b);
    if (r >= b) {
        r = r - b;
    }
    if (r < 0.0) {
        r = r + b;
    }
    return r;
}
fn fsstep(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / max(b - a, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
fn sq(x: f32) -> f32 {
    return x * x;
}

fn poly_r(phi: f32, n: f32, roundv: f32) -> f32 {
    let seg = 6.2831853 / n;
    let a = md(phi, seg) - seg * 0.5;
    let rp = cos(3.14159265 / n) / max(cos(a), 1e-4);
    return mix(min(rp, 1.0), 1.0, roundv);
}

fn ghost_shape(o: u32, exs: f32, eys: f32, cx: f32, cy: f32, R: f32, defoc: f32, rim_c: f32, pscale: f32) -> f32 {
    let dx = exs - cx;
    let dy = eys - cy;
    let d = sqrt(dx * dx + dy * dy);
    if (d > R * 1.6) {
        return 0.0;
    }
    let phi = atan2(dy, dx) - fp(o, 14u) * 0.01745329;
    let rp = R * poly_r(phi, fp(o, 12u), fp(o, 13u));
    let w = R * mix(0.03, 0.45, defoc);
    let body = 1.0 - fsstep(rp - w, rp + w * 0.35, d);
    let rim = exp(-sq((d - rp * 0.90) / max(rp * 0.09, 1.0)));
    var hole = 0.0;
    if (rim_c > 0.6) {
        hole = (rim_c - 0.6) * 1.5 * exp(-sq(d / max(rp * 0.5, 1.0)));
    }
    let interior = body * (0.62 + 0.38 * rim * clamp(rim_c * 1.6, 0.0, 1.0)) - body * hole * 0.5;
    let ring_amp = fp(o, 27u) * 0.22 * clamp(fp(o, 11u) / 8.0, 0.3, 2.0) * (1.0 - defoc);
    let p = max(w * 1.6, 2.0) * pscale;
    let inside = rp - d;
    var ring = 0.0;
    if (inside > 0.0 && ring_amp > 0.001) {
        ring = ring_amp * cos(6.2831853 * inside / p) * exp(-inside / (2.5 * p)) * body;
    }
    return max(interior + ring, 0.0);
}

fn noise1(o: u32, x: f32) -> f32 {
    let n = f32(fu(o, 48u));
    let i0 = clamp(floor(x), 0.0, n - 2.0);
    let f = clamp(x - i0, 0.0, 1.0);
    let base = fu(o, 47u);
    let a = bitcast<f32>(aux[base + u32(i0)]);
    let b = bitcast<f32>(aux[base + u32(i0) + 1u]);
    return mix(a, b, f * f * (3.0 - 2.0 * f));
}

// angular noise: table of `freq` draws at `tab`
fn ang_noise(tab: u32, theta: f32, freq: f32) -> f32 {
    let x = md(theta, 6.2831853) / 6.2831853 * freq;
    let i0 = floor(x);
    let f = x - i0;
    let a = bitcast<f32>(aux[tab + u32(md(i0, freq))]);
    let b = bitcast<f32>(aux[tab + u32(md(i0 + 1.0, freq))]);
    return mix(a, b, f * f * (3.0 - 2.0 * f));
}

// Library PSF (half, Np × Np, row 0 = top of the file), read as:
// psf(ix, iy) in a y-up frame, edges repeated
fn psf_at(o: u32, ix: i32, iy: i32) -> f32 {
    let n = i32(fu(o, 54u));
    let x = clamp(ix, 0, n - 1);
    let y = clamp(iy, 0, n - 1);
    let idx = u32((n - 1 - y) * n + x);
    let w = unpack2x16float(aux[fu(o, 53u) + idx / 2u]);
    return select(w.x, w.y, (idx & 1u) == 1u);
}

fn flare_at(o: u32, px: f32, py: f32, occ: f32) -> vec3<f32> {
    let deg2rad = 0.01745329252;
    let W = fp(o, 40u);
    let unit = fp(o, 42u);
    let seed_f = fp(o, 9u);
    let hotx = fp(o, 1u);
    let hoty = fp(o, 2u);
    let aimx = fp(o, 3u);
    let aimy = fp(o, 4u);
    let fstop = fp(o, 11u);
    let blades = fp(o, 12u);
    let iris_rot = fp(o, 14u);
    let ana = max(fp(o, 15u), 1.0);
    let exs = aimx + (px - aimx) / ana;
    let eys = py;
    let ax0 = aimx;
    let hx = aimx + (hotx - aimx) / ana;
    let hy = hoty;
    let dx = exs - hx;
    let dy = eys - hy;
    let r = sqrt(dx * dx + dy * dy);
    let theta = atan2(dy, dx);
    let occ_star = pow(max(occ, 0.0), 1.6);
    let occ_ghost = occ;
    let occ_halo = pow(max(occ, 0.0), 1.2);
    var acc = vec3<f32>(0.0);
    let lam_r = 650.0;
    let lam_g = 510.0;
    let lam_b = 475.0;

    // ---- core (Airy) ----
    let core_int = fp(o, 19u);
    if (core_int > 0.0) {
        let s = max(unit * fp(o, 20u), 0.5);
        let gaus = exp(-(r * r) / (s * s));
        let tail = (s * s) / (s * s + r * r);
        let core_halo = fp(o, 21u);
        let base = gaus + 0.15 * core_halo * tail;
        let ra_g = s * 2.2;
        var airy = vec3<f32>(0.0);
        airy.x = exp(-sq((r - ra_g * (lam_r / lam_g)) / (0.30 * s)));
        airy.y = exp(-sq((r - ra_g) / (0.30 * s)));
        airy.z = exp(-sq((r - ra_g * (lam_b / lam_g)) / (0.30 * s)));
        acc = acc + (vec3<f32>(base) + airy * (0.055 * core_halo)) * (core_int * occ);
    }

    let star_int = fp(o, 22u);
    let star_model = fu(o, 0u);
    let lg = max(unit * fp(o, 23u), 1.0) * clamp(fstop / 8.0, 0.4, 2.2);
    let dirt_int = fp(o, 24u);
    // ---- starburst: diffraction (PSF) ----
    if (star_int > 0.0 && star_model == 0u && fu(o, 54u) > 0u) {
        let np = f32(fu(o, 54u));
        let half_ = np * 0.5;
        let sc = half_ / max(lg, 1.0);
        let ca = cos(iris_rot * deg2rad);
        let sa = sin(iris_rot * deg2rad);
        let rx = dx * ca + dy * sa;
        let ry = -dx * sa + dy * ca;
        var chs = array<f32, 3>(1.07, 1.0, 0.93);
        var sp = vec3<f32>(0.0);
        for (var c = 0; c < 3; c = c + 1) {
            let k = chs[c];
            let sxq = half_ + rx * sc / k;
            let syq = half_ + ry * sc / k;
            let ix = i32(floor(sxq));
            let iy = i32(floor(syq));
            let tx = sxq - f32(ix);
            let ty = syq - f32(iy);
            let v = psf_at(o, ix, iy) * (1.0 - tx) * (1.0 - ty) + psf_at(o, ix + 1, iy) * tx * (1.0 - ty)
                + psf_at(o, ix, iy + 1) * (1.0 - tx) * ty + psf_at(o, ix + 1, iy + 1) * tx * ty;
            sp[c] = v;
        }
        let fgain_d = sq(clamp(fstop / 8.0, 0.4, 2.2));
        acc = acc + sp * (star_int * occ_star * fgain_d);
        if (dirt_int > 0.0) {
            let da = fp(o, 44u);
            let dd = md(theta - da + 1.5707963, 3.14159265) - 1.5707963;
            let wd = 0.028 * (1.0 + 1.5 * exp(-r / (0.1 * lg)));
            var fd = 1.0 / pow(1.0 + sq(r / (0.7 * lg)), 1.4);
            fd = fd * exp(-r / (1.6 * lg)) * (0.7 + 0.55 * (noise1(o, r / max(0.03 * lg, 1.0) + seed_f * 5.9) - 0.5));
            let vd = dirt_int * 0.5 * exp(-(dd * dd) / (wd * wd)) * fd;
            acc = acc + vec3<f32>(vd * 1.05, vd, vd * 0.92) * (star_int * occ_star * fgain_d);
        }
    }
    // ---- starburst: procedural rays ----
    if (star_int > 0.0 && (star_model == 1u || fu(o, 54u) == 0u)) {
        let bl = i32(blades);
        var m_i = bl * 2;
        if (bl % 2 == 0) {
            m_i = bl;
        }
        let M = f32(m_i);
        let seg = 6.2831853 / M;
        let rot = iris_rot * deg2rad + 1.5707963 + seg * 0.5;
        let uu = (theta - rot) / seg;
        let base = floor(uu);
        var sacc = vec3<f32>(0.0);
        for (var k = 0; k < 2; k = k + 1) {
            let ki = base + f32(k);
            let idx = md(ki, M);
            let st = fu(o, 51u) + 2u * u32(idx);
            var gj = 1.0 + 0.36 * (bitcast<f32>(aux[st]) - 0.5);
            let wj = seg * 0.032 * (1.0 + 0.5 * (bitcast<f32>(aux[st + 1u]) - 0.5)) / sqrt(clamp(fstop / 8.0, 0.5, 2.2));
            let d_ang = (uu - ki) * seg;
            let w_eff = wj * (1.0 + 1.8 * exp(-r / (0.07 * lg))) * (0.55 + 0.45 * exp(-r / (0.8 * lg)));
            let angf = exp(-(d_ang * d_ang) / (w_eff * w_eff));
            if (angf > 1e-4) {
                let ray_tex = 0.70 + 0.55 * (noise1(o, r / max(0.025 * lg, 1.0) + idx * 7.7 + seed_f * 13.1) - 0.5);
                gj = gj * ray_tex * exp(-r / (2.0 * lg));
                let pband = lg / 9.0;
                let damp = exp(-r / lg);
                let lr = lg * pow(lam_r / lam_g, 0.25);
                let fr = 1.0 / pow(1.0 + sq(r / lr), 1.7);
                let band_r = 1.0 + 0.10 * cos(6.2831853 * r / (pband * (lam_r / lam_g))) * damp;
                let fg = 1.0 / pow(1.0 + sq(r / lg), 1.7);
                let band_g = 1.0 + 0.10 * cos(6.2831853 * r / pband) * damp;
                let lb = lg * pow(lam_b / lam_g, 0.25);
                let fb = 1.0 / pow(1.0 + sq(r / lb), 1.7);
                let band_b = 1.0 + 0.10 * cos(6.2831853 * r / (pband * (lam_b / lam_g))) * damp;
                sacc = sacc + vec3<f32>(gj * angf * fr * band_r, gj * angf * fg * band_g, gj * angf * fb * band_b);
            }
        }
        sacc = sacc * sq(clamp(fstop / 8.0, 0.4, 2.2));
        if (dirt_int > 0.0) {
            let da = fp(o, 44u);
            let dd = md(theta - da + 1.5707963, 3.14159265) - 1.5707963;
            let wd = 0.028 * (1.0 + 1.5 * exp(-r / (0.1 * lg)));
            var fd = 1.0 / pow(1.0 + sq(r / (0.7 * lg)), 1.4);
            fd = fd * exp(-r / (1.6 * lg)) * (0.7 + 0.55 * (noise1(o, r / max(0.03 * lg, 1.0) + seed_f * 5.9) - 0.5));
            let vd = dirt_int * 0.5 * exp(-(dd * dd) / (wd * wd)) * fd;
            sacc = sacc + vec3<f32>(vd * 1.05, vd, vd * 0.92);
        }
        acc = acc + sacc * (star_int * occ_star);
    }

    // ---- ciliary corona ----
    let corona_int = fp(o, 31u);
    if (corona_int > 0.0) {
        let K = fp(o, 33u);
        let spacing = 6.2831853 / K;
        let cs = max(unit * fp(o, 20u), 0.5);
        let rise = fsstep(cs * 0.6, cs * 2.2, r);
        if (rise > 0.0) {
            var cacc = vec3<f32>(0.0);
            let ch_shift = spacing * 0.18;
            var shifts = array<f32, 3>(1.0, 0.0, -1.0);
            for (var c = 0; c < 3; c = c + 1) {
                let th = theta + ch_shift * shifts[c];
                let xn = md(th, 6.2831853) / spacing;
                let b0 = floor(xn - 0.5);
                var v = 0.0;
                for (var k = 0; k < 2; k = k + 1) {
                    let ki = b0 + f32(k);
                    let idx = md(ki, K);
                    let ct = fu(o, 52u) + 3u * u32(idx);
                    let u1 = bitcast<f32>(aux[ct]);
                    let u2 = bitcast<f32>(aux[ct + 1u]);
                    let u3 = bitcast<f32>(aux[ct + 2u]);
                    let lk = max(unit * fp(o, 32u), 2.0) * (0.30 + 0.70 * u1 * u1);
                    let gk = 0.25 + 0.75 * u2;
                    let wk = spacing * (0.05 + 0.11 * u3);
                    let d_ang = (xn - (ki + 0.5)) * spacing;
                    let angf = exp(-(d_ang * d_ang) / (wk * wk));
                    let radf = exp(-pow(r / lk, 1.2));
                    v = v + gk * angf * radf;
                }
                cacc[c] = v;
            }
            acc = acc + cacc * (corona_int * 0.55 * rise * occ_star);
        }
    }

    // ---- ghosts ----
    let gcount = fu(o, 25u);
    let ghost_int = fp(o, 26u);
    if (gcount > 0u && ghost_int > 0.0) {
        let axx = ax0 - hx;
        let axy = aimy - hy;
        let axl = max(sqrt(axx * axx + axy * axy), 1e-3);
        let pxu = -axy / axl;
        let pyu = axx / axl;
        let dsp = fp(o, 45u) * 0.010;
        var gacc = vec3<f32>(0.0);
        for (var i = 0u; i < gcount; i = i + 1u) {
            let gb = fu(o, 46u) + 10u * i;
            let e = bitcast<f32>(aux[gb + 2u]);
            if (e <= 0.0) {
                continue;
            }
            let t = bitcast<f32>(aux[gb]);
            let R = bitcast<f32>(aux[gb + 1u]);
            let defoc = bitcast<f32>(aux[gb + 3u]);
            let rim_c = bitcast<f32>(aux[gb + 4u]);
            let jit = bitcast<f32>(aux[gb + 5u]);
            let tint = vec3<f32>(bitcast<f32>(aux[gb + 6u]), bitcast<f32>(aux[gb + 7u]), bitcast<f32>(aux[gb + 8u]));
            // quick reject: out of the ghost's reach at all three positions
            let t_r = t * (1.0 + dsp * (lam_r / lam_g - 1.0));
            let t_b = t * (1.0 + dsp * (lam_b / lam_g - 1.0));
            let cxg = hx + axx * t + pxu * jit;
            let cyg = hy + axy * t + pyu * jit;
            let cxr = hx + axx * t_r + pxu * jit;
            let cyr = hy + axy * t_r + pyu * jit;
            let cxb = hx + axx * t_b + pxu * jit;
            let cyb = hy + axy * t_b + pyu * jit;
            let vr = ghost_shape(o, exs, eys, cxr, cyr, R, defoc, rim_c, lam_r / lam_g);
            let vg = ghost_shape(o, exs, eys, cxg, cyg, R, defoc, rim_c, 1.0);
            let vb = ghost_shape(o, exs, eys, cxb, cyb, R, defoc, rim_c, lam_b / lam_g);
            gacc = gacc + vec3<f32>(vr * tint.x, vg * tint.y, vb * tint.z) * e;
        }
        acc = acc + gacc * (ghost_int * 2.2 * occ_ghost);
    }

    // ---- spectral halo ----
    let halo_int = fp(o, 28u);
    if (halo_int > 0.0) {
        let rh = unit * fp(o, 29u);
        let th = max(unit * fp(o, 30u), 1.0);
        let ax_ang = fp(o, 43u);
        let ecc = clamp(sqrt(sq(ax0 - hx) + sq(aimy - hy)) / (W * 0.5), 0.0, 1.0);
        let ca = cos(ax_ang);
        let sa = sin(ax_ang);
        let par = dx * ca + dy * sa;
        let perp = -dx * sa + dy * ca;
        let squash = 1.0 + 0.35 * ecc;
        let re = sqrt(sq(par * squash) + perp * perp);
        let x = (re - rh) / th;
        if (abs(x) < 3.0) {
            let env = exp(-x * x);
            let lam_loc = mix(475.0, 650.0, clamp(x * 0.5 + 0.5, 0.0, 1.0));
            var spec = vec3<f32>(exp(-sq((lam_loc - lam_r) / 80.0)), exp(-sq((lam_loc - lam_g) / 80.0)), exp(-sq((lam_loc - lam_b) / 80.0)));
            spec = mix(vec3<f32>(1.0), spec, fp(o, 68u)) * vec3<f32>(fp(o, 65u), fp(o, 66u), fp(o, 67u));
            let tex = 0.85 + 0.30 * ang_noise(fu(o, 49u), theta, 48.0);
            let side = 1.0 + 0.15 * cos(theta - ax_ang);
            acc = acc + spec * (halo_int * 0.6 * env * tex * side * occ_halo);
        }
    }

    // ---- stylized streak ----
    let streak_int = fp(o, 34u);
    if (streak_int > 0.0) {
        let axr = dx / max(unit * fp(o, 35u), 1.0);
        let ayr = dy / max(unit * fp(o, 36u) * 0.5, 0.5);
        let band = 1.0 + 0.15 * (ang_noise(fu(o, 50u), axr * 2.0, 24.0) - 0.5);
        let v = streak_int * exp(-abs(axr) * 2.2) * exp(-ayr * ayr) * band;
        acc = acc + vec3<f32>(fp(o, 37u), fp(o, 38u), fp(o, 39u)) * (v * occ_star);
    }

    return acc * vec3<f32>(fp(o, 6u), fp(o, 7u), fp(o, 8u)) * fp(o, 5u);
}

// auto intensity: 16 samples (golden angle) around A, on the input at level 0 (export)
// or at the displayed level (header word 69)
fn flare_occ(o: u32) -> f32 {
    let amount = fp(o, 16u);
    if (amount <= 0.001) {
        return 1.0;
    }
    let W = fp(o, 40u);
    let H = fp(o, 41u);
    let rad = max(fp(o, 17u), 1.0);
    var acc = 0.0;
    var n_in = 0.0;
    for (var j = 0; j < 16; j = j + 1) {
        let fj = f32(j) + 0.5;
        let rr = rad * sqrt(fj / 16.0);
        let aa = fj * 2.39996323;
        let sx = fp(o, 1u) + rr * cos(aa);
        let sy = fp(o, 2u) + rr * sin(aa);
        if (sx >= 0.0 && sx < W && sy >= 0.0 && sy < H) {
            let al = fu(o, 69u);
            let lw = (u32(W) + (1u << al) - 1u) >> al;
            let lh = (u32(H) + (1u << al) - 1u) >> al;
            let s = src_texel(fu(o, 55u), lw, lh, i32(sx) >> al, (i32(H) - 1 - i32(sy)) >> al);
            acc = acc + 0.2126 * s.x + 0.7152 * s.y + 0.0722 * s.z;
            n_in = n_in + 1.0;
        }
    }
    if (n_in > 0.5) {
        let luma = acc / n_in;
        let ref_eff = pow(2.52, fp(o, 18u) - 1.0);
        let resp = min(luma / max(ref_eff, 1e-3), 4.0);
        let occ_meas = mix(1.0, resp, amount);
        return mix(1.0, occ_meas, n_in / 16.0);
    }
    return 1.0;
}

// a[4] source, b[4] mask. Result = source + flare (+ veil); isolated views; mask & mix.
@compute @workgroup_size(16, 16, 1)
fn k_flare(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let pix = f32(1u << j.level);
    let p0 = (vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5) * pix;
    let H = fp(o, 41u);
    let occ = flare_occ(o);
    let flare = vec4<f32>(flare_at(o, p0.x, H - p0.y, occ), 0.0);
    // veil: blurred octaves (bilinear read), weighted rgb, alpha summed (like Merge plus)
    var veil = vec4<f32>(0.0);
    let vo = fu(o, 56u);
    for (var k = 0u; k < fu(o, 57u); k = k + 1u) {
        let b = vo + 7u * k;
        let s = src_bilinear(aux[b], aux[b + 5u], aux[b + 6u], p0 / f32(1u << aux[b + 4u]));
        veil = veil + vec4<f32>(s.rgb * vec3<f32>(bitcast<f32>(aux[b + 1u]), bitcast<f32>(aux[b + 2u]), bitcast<f32>(aux[b + 3u])), s.a);
    }
    var mf = src;
    if (fu(o, 58u) == 1u) {
        mf = src + flare;
    }
    var res = mf;
    if (fu(o, 59u) == 1u) {
        res = mf + veil;
    }
    let view = fu(o, 60u);
    if (view == 1u) {
        res = flare;
    } else if (view == 2u) {
        res = veil;
    } else if (view == 3u) {
        res = flare + veil;
    }
    var m = 1.0;
    if (j.b[4] != NONE) {
        m = clamp(load(j.b[4], g.x, g.y).a, 0.0, 1.0);
        if (fu(o, 62u) == 1u) {
            m = 1.0 - m;
        }
    }
    let k = clamp(fp(o, 61u), 0.0, 1.0) * m;
    store(j.out, g.x, g.y, mix(src, res, k));
}


// ------------------------------------------------------------- caustics --
// Port of GearCaustics' live look. Texture-space stages read tile maps
// with random access (aux tables [tx0, ty0, nx, ny, slots…], like the RotoPaint clone source).

// Cubic ("Cubic" of Transform / Reformat / STMap: Hermite, B = 0, C = 0, measured).
fn std_cubic(d: f32) -> f32 {
    let a = abs(d);
    if (a >= 1.0) {
        return 0.0;
    }
    return (2.0 * a - 3.0) * a * a + 1.0;
}

// GearCaustics contrast / threshold, relative to the bake's reference level.
// c = [threshold, contrast, reference level, active]
fn caus_contrast(v: vec4<f32>, c: vec4<f32>) -> vec4<f32> {
    if (c.w < 0.5) {
        return v;
    }
    let r = c.z;
    let t = max(v.rgb / r - c.x, vec3<f32>(0.0)) / max(1.0 - c.x, 1e-3);
    return vec4<f32>(r * pow(t, vec3<f32>(c.y)), v.a);
}

// Filtered (cubic) sample of a random-access map; q in pixels (centers at +0.5),
// fs ≥ 1 widens the filter when downscaling; black: black outside the image, else edge repeated;
// c: contrast applied to each sample before filtering (like a Transform after the contrast).
fn tab_cubic(tab: u32, w: u32, h: u32, q: vec2<f32>, fs: f32, black: bool, c: vec4<f32>) -> vec4<f32> {
    if (tab == NONE) {
        return vec4<f32>(0.0);
    }
    let f = q - 0.5;
    let x0 = i32(floor(f.x - fs)) + 1;
    let x1 = i32(ceil(f.x + fs)) - 1;
    let y0 = i32(floor(f.y - fs)) + 1;
    let y1 = i32(ceil(f.y + fs)) - 1;
    var acc = vec4<f32>(0.0);
    var ws = 0.0;
    for (var yi = y0; yi <= y1; yi = yi + 1) {
        let wy = std_cubic((f32(yi) - f.y) / fs);
        if (wy == 0.0) {
            continue;
        }
        for (var xi = x0; xi <= x1; xi = xi + 1) {
            let wgt = std_cubic((f32(xi) - f.x) / fs) * wy;
            if (wgt == 0.0) {
                continue;
            }
            if (!black || (xi >= 0 && yi >= 0 && xi < i32(w) && yi < i32(h))) {
                acc = acc + caus_contrast(src_texel(tab, w, h, xi, yi), c) * wgt;
            }
            ws = ws + wgt;
        }
    }
    if (ws <= 0.0) {
        return vec4<f32>(0.0);
    }
    return acc / ws;
}

fn caus_band(j: Job, k: u32, x: u32, y: u32) -> vec3<f32> {
    var s = NONE;
    if (k < 9u) {
        var a = j.a;
        s = a[k];
    } else {
        var b = j.b;
        s = b[k - 9u];
    }
    if (s == NONE) {
        return vec3<f32>(0.0);
    }
    return load(s, x, y).rgb;
}

// Band mix: a[0..9], b[0..3] = group × band layers (g × 3 + band);
// p[0..12] gain × tint per group, p[12] fine weight, p[13] wide weight, p[14] 2^exposure.
@compute @workgroup_size(16, 16, 1)
fn k_caus_mix(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    var p = j.p;
    var acc = vec3<f32>(0.0);
    for (var gi = 0u; gi < 4u; gi = gi + 1u) {
        let bands = p[12] * caus_band(j, gi * 3u, g.x, g.y) + caus_band(j, gi * 3u + 1u, g.x, g.y) + p[13] * caus_band(j, gi * 3u + 2u, g.x, g.y);
        acc = acc + vec3<f32>(p[gi * 3u], p[gi * 3u + 1u], p[gi * 3u + 2u]) * bands;
    }
    store(j.out, g.x, g.y, vec4<f32>(acc * p[14], 1.0));
}

// Threshold / contrast then dispersion. pad2 = table of the softened texture, pad0 / pad1 = its size;
// p[0..4] contrast (threshold, contrast, reference, active), p[4] dispersion, p[5], p[6] center of
// the car (pixels, y down). Red: Transform scale 1 + d; blue: 1 − d (cubic,
// edge repeated); green: the contrasted texture.
@compute @workgroup_size(16, 16, 1)
fn k_caus_disp(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let gx = j.tx * TILE + g.x;
    let gy = j.ty * TILE + g.y;
    let c = vec4<f32>(j.p[0], j.p[1], j.p[2], j.p[3]);
    var v = caus_contrast(src_texel(j.pad2, j.pad0, j.pad1, i32(gx), i32(gy)), c);
    let d = j.p[4];
    if (d != 0.0) {
        let ctr = vec2<f32>(j.p[5], j.p[6]);
        let q = vec2<f32>(f32(gx), f32(gy)) + 0.5;
        let sr = 1.0 + d;
        let sb = 1.0 - d;
        let wh = vec2<f32>(f32(j.pad0), f32(j.pad1));
        v.r = 0.0;
        v.b = 0.0;
        // like the Transform: black outside the (integer) box of the transformed image
        if (in_scaled_box(q, ctr, sr, wh)) {
            v.r = tab_cubic(j.pad2, j.pad0, j.pad1, ctr + (q - ctr) / sr, max(1.0, 1.0 / sr), false, c).r;
        }
        if (in_scaled_box(q, ctr, sb, wh)) {
            v.b = tab_cubic(j.pad2, j.pad0, j.pad1, ctr + (q - ctr) / sb, max(1.0, 1.0 / sb), false, c).b;
        }
    }
    store(j.out, g.x, g.y, vec4<f32>(v.rgb, 1.0));
}

// Is pixel q inside the box (rounded to whole pixels) of image [0, wh] scaled by s around c?
fn in_scaled_box(q: vec2<f32>, c: vec2<f32>, s: f32, wh: vec2<f32>) -> bool {
    let lo = floor(c + (vec2<f32>(0.0) - c) * s);
    let hi = ceil(c + (wh - c) * s);
    return q.x > lo.x && q.y > lo.y && q.x < hi.x && q.y < hi.y;
}

// 3D gradient noise (ripple): integer hash, quintic interpolation.
fn caus_hash(i: vec3<i32>) -> vec3<f32> {
    var h = (u32(i.x) * 73856093u) ^ (u32(i.y) * 19349663u) ^ (u32(i.z) * 83492791u);
    h = (h ^ (h >> 16u)) * 0x45d9f3bu;
    h = (h ^ (h >> 16u)) * 0x45d9f3bu;
    h = h ^ (h >> 16u);
    let a = f32(h & 1023u) / 1023.0 * 6.2831853;
    let z = f32((h >> 10u) & 1023u) / 1023.0 * 2.0 - 1.0;
    let r = sqrt(max(1.0 - z * z, 0.0));
    return vec3<f32>(r * cos(a), r * sin(a), z);
}

fn caus_noise(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = p - floor(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var n = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let o = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u));
        let w = mix(1.0 - u, u, vec3<f32>(o));
        n = n + w.x * w.y * w.z * dot(caus_hash(i + o), f - vec3<f32>(o));
    }
    return n;
}

fn caus_fbm(p: vec3<f32>) -> f32 {
    var s = 0.0;
    var a = 0.5;
    var q = p;
    for (var o = 0; o < 3; o = o + 1) {
        s = s + a * caus_noise(q);
        q = q * 2.0;
        a = a * 0.5;
    }
    return s;
}

// Ripple (noise displacement, like GearCaustics' Noise + IDistort): pad2 = table,
// pad0 / pad1 = size; p[0] amplitude (pixels), p[1] noise size (pixels), p[2] seed,
// p[3] level scale (pixels of this level → level-0 pixels).
@compute @workgroup_size(16, 16, 1)
fn k_caus_ripple(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let q = vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5;
    let pn = q * j.p[3] / max(j.p[1], 1e-3);
    let du = caus_fbm(vec3<f32>(pn, j.p[2])) * 2.0;
    let dv = caus_fbm(vec3<f32>(pn, j.p[2] + 17.3)) * 2.0;
    let off = vec2<f32>(du, dv) * j.p[0];
    let v = tab_cubic(j.pad2, j.pad0, j.pad1, q + off, 1.0, false, vec4<f32>(0.0));
    store(j.out, g.x, g.y, vec4<f32>(v.rgb, 1.0));
}

// Ground transform (cubic, edge repeated) of the texture + glow:
// pad2 = texture table, pad3 = glow table (or NONE), pad0 / pad1 = size;
// p[0] glow intensity, p[1..5] inverse matrix (output → source), p[5], p[6] translation,
// p[7] filter widening, p[8..12] box of the transformed image (black beyond).
@compute @workgroup_size(16, 16, 1)
fn k_caus_xform(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let q = vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5;
    if (q.x < j.p[8] || q.y < j.p[9] || q.x > j.p[10] || q.y > j.p[11]) {
        store(j.out, g.x, g.y, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let s = vec2<f32>(j.p[1] * q.x + j.p[2] * q.y + j.p[5], j.p[3] * q.x + j.p[4] * q.y + j.p[6]);
    // source point outside the image: black (the edge is only repeated for filter samples)
    if (s.x < 0.0 || s.y < 0.0 || s.x > f32(j.pad0) || s.y > f32(j.pad1)) {
        store(j.out, g.x, g.y, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let none = vec4<f32>(0.0);
    var v = tab_cubic(j.pad2, j.pad0, j.pad1, s, j.p[7], false, none);
    if (j.pad3 != NONE) {
        v = v + j.p[0] * tab_cubic(j.pad3, j.pad0, j.pad1, s, j.p[7], false, none);
    }
    store(j.out, g.x, g.y, vec4<f32>(v.rgb, 1.0));
}

// On the render: a[4] = source, a[0] / a[1] = P (float: two slots; half: a[0]), a[2] / a[3] =
// diffuse / specular albedos; b[4] = mask. pad2 = aux block [table A, table B, width, height,
// P float, intensity of B (bits)]; the texture is A + intensity × B.
// p[0] camera mode, p[1] texture pixels per output pixel, p[2] ground response,
// p[3..6] constant color, p[6] tolerance, p[7] ground height, p[8..12] x0, x1, z0, z1,
// p[12] view, p[13] mix, p[14] mask inverted.
@compute @workgroup_size(16, 16, 1)
fn k_caus_final(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let ta = aux[o];
    let tb = aux[o + 1u];
    let tw = aux[o + 2u];
    let th = aux[o + 3u];
    let pfloat = aux[o + 4u] == 1u;
    let kb = bitcast<f32>(aux[o + 5u]);
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    // position (P pass)
    var pos = vec3<f32>(0.0);
    let has_p = j.a[0] != NONE;
    if (has_p) {
        if (pfloat) {
            let i = (g.y * TILE + g.x) * 2u;
            pos = vec3<f32>(bitcast<f32>(rd(j.a[0], i)), bitcast<f32>(rd(j.a[0], i + 1u)), bitcast<f32>(rd(j.a[1], i)));
        } else {
            pos = load(j.a[0], g.x, g.y).xyz;
        }
    }
    // position in the texture
    let q = vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5;
    var qt = vec2<f32>(0.0);
    var fs = 1.0;
    if (j.p[0] > 0.5) {
        qt = q * j.p[1];
        fs = max(1.0, j.p[1]);
    } else {
        qt = vec2<f32>((pos.x - j.p[8]) / (j.p[9] - j.p[8]) * f32(tw), (pos.z - j.p[10]) / (j.p[11] - j.p[10]) * f32(th));
    }
    let none = vec4<f32>(0.0);
    var t = tab_cubic(ta, tw, th, qt, fs, true, none);
    if (tb != NONE) {
        t = t + kb * tab_cubic(tb, tw, th, qt, fs, true, none);
    }
    // ground response
    let inv_pi = 0.31830988618;
    var alb = vec3<f32>(j.p[3], j.p[4], j.p[5]) * inv_pi;
    if (j.p[2] < 0.5) {
        alb = (load_or(j.a[2], g.x, g.y, none).rgb + load_or(j.a[3], g.x, g.y, none).rgb) * inv_pi;
    } else if (j.p[2] < 1.5) {
        alb = load_or(j.a[2], g.x, g.y, none).rgb * inv_pi;
    }
    // ground mask
    var fm = 0.0;
    if (has_p && abs(pos.y - j.p[7]) < j.p[6] && pos.x > j.p[8] && pos.x < j.p[9] && pos.z > j.p[10] && pos.z < j.p[11]) {
        fm = 1.0;
    }
    let caus = t.rgb * alb * fm;
    var res = vec4<f32>(src.rgb + caus, src.a);
    if (j.p[12] > 1.5) {
        // "Texture" view: the baked map itself (with the look), without albedo or ground mask
        res = vec4<f32>(t.rgb, 1.0);
    } else if (j.p[12] > 0.5) {
        res = vec4<f32>(caus, fm);
    }
    let m = j.p[13] * mask_at(j.b[4], g.x, g.y, j.p[14]);
    store(j.out, g.x, g.y, src + (res - src) * m);
}

// ---------------------------------------------------------- digital film --
// Port of GearFilm. "Random-access" maps are aux tables [tx0, ty0, nx, ny, slots…].

// OpenCV border: REFLECT (fedcba|abcdefgh) or REFLECT_101 (gfedcb|abcdefgh).
fn df_border(i: i32, n: i32, r101: bool) -> i32 {
    if (n <= 1) {
        return 0;
    }
    var k = i;
    loop {
        if (k < 0) {
            if (r101) {
                k = -k;
            } else {
                k = -k - 1;
            }
        } else if (k >= n) {
            if (r101) {
                k = 2 * n - k - 2;
            } else {
                k = 2 * n - k - 1;
            }
        } else {
            return k;
        }
    }
    return 0;
}

// OpenCV Gaussian blur, one pass: pad2 = map table, pad0 / pad1 = its size,
// pad3 = kernel in aux [size, weights…]; p[0] = 1 vertical (else horizontal), p[1] = 1 REFLECT_101.
@compute @workgroup_size(16, 16, 1)
fn k_df_gauss(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let gx = i32(j.tx * TILE + g.x);
    let gy = i32(j.ty * TILE + g.y);
    let w = i32(j.pad0);
    let h = i32(j.pad1);
    let ks = i32(aux[j.pad3]);
    let r = ks / 2;
    let vert = j.p[0] > 0.5;
    let r101 = j.p[1] > 0.5;
    var acc = vec4<f32>(0.0);
    for (var k = 0; k < ks; k = k + 1) {
        let wk = bitcast<f32>(aux[j.pad3 + 1u + u32(k)]);
        var sx = gx;
        var sy = gy;
        if (vert) {
            sy = df_border(gy + k - r, h, r101);
        } else {
            sx = df_border(gx + k - r, w, r101);
        }
        acc = acc + wk * src_texel(j.pad2, j.pad0, j.pad1, sx, sy);
    }
    store(j.out, g.x, g.y, acc);
}

// One row of OpenCV's area table (INTER_AREA, computeResizeAreaTab): weighted
// sum of the map over [d·scale, (d+1)·scale) along one axis.
fn df_area_w(d: i32, scale: f32, ssize: i32, s: i32) -> f32 {
    let fs1 = f32(d) * scale;
    let fs2 = fs1 + scale;
    let cell = min(scale, f32(ssize) - fs1);
    var s2 = i32(floor(fs2));
    s2 = min(s2, ssize - 1);
    var s1 = i32(ceil(fs1));
    s1 = min(s1, s2);
    var wgt = 0.0;
    if (f32(s1) - fs1 > 1e-3 && s == s1 - 1) {
        wgt = wgt + (f32(s1) - fs1) / cell;
    }
    if (s >= s1 && s < s2) {
        wgt = wgt + 1.0 / cell;
    }
    if (fs2 - f32(s2) > 1e-3 && s == s2) {
        wgt = wgt + min(min(fs2 - f32(s2), 1.0), cell) / cell;
    }
    return wgt;
}

// Area downscale (cv2.INTER_AREA): pad2 = source table, pad0 / pad1 = source size;
// the output has the job's size (w, h).
@compute @workgroup_size(16, 16, 1)
fn k_df_area(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let dx = i32(j.tx * TILE + g.x);
    let dy = i32(j.ty * TILE + g.y);
    let sw = i32(j.pad0);
    let sh = i32(j.pad1);
    let scx = f32(sw) / f32(j.w);
    let scy = f32(sh) / f32(j.h);
    let x0 = max(i32(floor(f32(dx) * scx)) - 1, 0);
    let x1 = min(i32(ceil(f32(dx + 1) * scx)) + 1, sw - 1);
    let y0 = max(i32(floor(f32(dy) * scy)) - 1, 0);
    let y1 = min(i32(ceil(f32(dy + 1) * scy)) + 1, sh - 1);
    var acc = vec4<f32>(0.0);
    for (var y = y0; y <= y1; y = y + 1) {
        let wy = df_area_w(dy, scy, sh, y);
        if (wy == 0.0) {
            continue;
        }
        var row = vec4<f32>(0.0);
        for (var x = x0; x <= x1; x = x + 1) {
            let wx = df_area_w(dx, scx, sw, x);
            if (wx != 0.0) {
                row = row + wx * src_texel(j.pad2, j.pad0, j.pad1, x, y);
            }
        }
        acc = acc + wy * row;
    }
    store(j.out, g.x, g.y, acc);
}

// Bilinear upscale (cv2.INTER_LINEAR): pad2 = source table, pad0 / pad1 = source
// size; the output has the job's size.
fn df_lin_axis(d: i32, scale: f32, ssize: i32) -> vec2<f32> {
    var f = (f32(d) + 0.5) * scale - 0.5;
    var s = i32(floor(f));
    f = f - f32(s);
    if (s < 0) {
        f = 0.0;
        s = 0;
    }
    if (s >= ssize - 1) {
        f = 0.0;
        s = ssize - 1;
    }
    return vec2<f32>(f32(s), f);
}

@compute @workgroup_size(16, 16, 1)
fn k_df_linup(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let dx = i32(j.tx * TILE + g.x);
    let dy = i32(j.ty * TILE + g.y);
    let sw = i32(j.pad0);
    let sh = i32(j.pad1);
    let ax = df_lin_axis(dx, f32(sw) / f32(j.w), sw);
    let ay = df_lin_axis(dy, f32(sh) / f32(j.h), sh);
    let x0 = i32(ax.x);
    let y0 = i32(ay.x);
    let x1 = min(x0 + 1, sw - 1);
    let y1 = min(y0 + 1, sh - 1);
    let a = src_texel(j.pad2, j.pad0, j.pad1, x0, y0) * (1.0 - ax.y) + src_texel(j.pad2, j.pad0, j.pad1, x1, y0) * ax.y;
    let b = src_texel(j.pad2, j.pad0, j.pad1, x0, y1) * (1.0 - ax.y) + src_texel(j.pad2, j.pad0, j.pad1, x1, y1) * ax.y;
    store(j.out, g.x, g.y, a * (1.0 - ay.y) + b * ay.y);
}

fn df_mat(j: Job, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(j.p[0] * v.x + j.p[1] * v.y + j.p[2] * v.z, j.p[3] * v.x + j.p[4] * v.y + j.p[5] * v.z, j.p[6] * v.x + j.p[7] * v.y + j.p[8] * v.z);
}

// Display chain (dfilm::display): forward table ACEScg → working (log2), inverse table
// working → ACEScg (square root over [0, 2]), neutral-render exposure (4096, root).
fn df_disp_fwd(o: u32, c: vec3<f32>) -> vec3<f32> {
    let lo = -14.473931;
    let hi = 9.526069;
    let m = exp2(lo);
    let u = clamp((log2(max(c, vec3<f32>(m))) - lo) / (hi - lo), vec3<f32>(0.0), vec3<f32>(1.0));
    return df_lut3d(o, 97u, u);
}

fn df_disp_inv(o: u32, w: vec3<f32>) -> vec3<f32> {
    return df_lut3d(o, 97u, sqrt(sqrt(clamp(w, vec3<f32>(0.0), vec3<f32>(2.0)) / 2.0)));
}

fn df_elut(o: u32, v: f32) -> f32 {
    let n = 4096.0;
    let u = clamp(sqrt(clamp(v, 0.0, 1.0)) * (n - 1.0), 0.0, n - 1.000001);
    let i = u32(u);
    let f = u - f32(i);
    return bitcast<f32>(aux[o + i]) * (1.0 - f) + bitcast<f32>(aux[o + i + 1u]) * f;
}

// Input: ACEScg → GearFilm working space (matrix p[0..9]), exposure E = max(·, 0) × gain p[9]
// (p[10] = 0: no film stock, no clipping at 0, like GearFilm). p[11] = 1: the film
// is exposed by the image rendered for the screen (table pad3), its exposure read from the neutral
// render's table (pad2).
@compute @workgroup_size(16, 16, 1)
fn k_df_in(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let c = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    if (j.p[11] > 0.5) {
        let wd = df_disp_fwd(j.pad3, c.rgb);
        var e = wd;
        if (j.p[10] > 0.5) {
            e = vec3<f32>(df_elut(j.pad2, wd.r), df_elut(j.pad2, wd.g), df_elut(j.pad2, wd.b));
        }
        store(j.out, g.x, g.y, vec4<f32>(e * j.p[9], c.a));
        return;
    }
    let wk = df_mat(j, c.rgb);
    var e = wk;
    if (j.p[10] > 0.5) {
        e = max(wk, vec3<f32>(0.0));
    }
    store(j.out, g.x, g.y, vec4<f32>(e * j.p[9], c.a));
}

// fastlut LOG shaping and 1D table (the neutral render v = NEUTRAL(E)).
fn df_lut1d(o: u32, n: u32, x: f32, lo: f32, hi: f32) -> f32 {
    let m = pow(10.0, lo);
    var u = (log(max(x, m)) / log(10.0) - lo) / (hi - lo) * f32(n - 1u);
    u = clamp(u, 0.0, f32(n) - 1.000001);
    let i0 = u32(u);
    let f = u - f32(i0);
    return bitcast<f32>(aux[o + i0]) * (1.0 - f) + bitcast<f32>(aux[o + i0 + 1u]) * f;
}

const DF_LUM = vec3<f32>(0.30, 0.55, 0.15);

// Light sources: a[0] = E. p[0] mode: 0 film halo (channel average, threshold p[1]),
// 1 bloom / halation (luminance LUM, threshold p[1], knee 8×), 2 colored bloom (+ neutral render:
// table pad3, bounds p[2], p[3], saturation p[4]).
@compute @workgroup_size(16, 16, 1)
fn k_df_src(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let e = load_or(j.a[0], g.x, g.y, vec4<f32>(0.0)).rgb;
    let thr = j.p[1];
    if (j.p[0] < 0.5) {
        let lum = (e.r + e.g + e.b) / 3.0;
        var b = max(lum - thr, 0.0);
        b = b / (1.0 + b / (4.0 * thr));
        store(j.out, g.x, g.y, vec4<f32>(b, b, b, 1.0));
        return;
    }
    let lum = dot(e, DF_LUM);
    let over = max(lum - thr, 0.0);
    let s = over / (1.0 + over / (8.0 * thr));
    if (j.p[0] < 1.5) {
        store(j.out, g.x, g.y, vec4<f32>(s, s, s, 1.0));
        return;
    }
    let v = vec3<f32>(df_lut1d(j.pad3, 8192u, e.r, j.p[2], j.p[3]), df_lut1d(j.pad3, 8192u, e.g, j.p[2], j.p[3]), df_lut1d(j.pad3, 8192u, e.b, j.p[2], j.p[3]));
    let colored = vec3<f32>(s) * v / max(dot(v, DF_LUM), 1e-6);
    let light = vec3<f32>(s) + (colored - vec3<f32>(s)) * j.p[4];
    store(j.out, g.x, g.y, vec4<f32>(light, 1.0));
}

// Light addition: E (a[0]) + (p[0]·A (a[1]) + p[1]·B (a[2])) × color p[2..5];
// p[5] = 1: A and B are single-channel maps.
@compute @workgroup_size(16, 16, 1)
fn k_df_add(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let e = load_or(j.a[0], g.x, g.y, vec4<f32>(0.0));
    var a = load_or(j.a[1], g.x, g.y, vec4<f32>(0.0)).rgb;
    var b = load_or(j.a[2], g.x, g.y, vec4<f32>(0.0)).rgb;
    if (j.p[5] > 0.5) {
        a = vec3<f32>(a.r);
        b = vec3<f32>(b.r);
    }
    let glow = (j.p[0] * a + j.p[1] * b) * vec3<f32>(j.p[2], j.p[3], j.p[4]);
    store(j.out, g.x, g.y, vec4<f32>(e.rgb + glow, e.a));
}

// fastlut ENDS shaping (arcsine over [0, hi]).
fn df_ends(x: f32, hi: f32) -> f32 {
    let c = clamp(x, 0.0, hi);
    return (asin(2.0 * c / hi - 1.0) + 1.5707963267948966) / 3.141592653589793;
}

// 3D table (65³ × 3, [r][g][b][c]) with trilinear interpolation, like fastlut.apply_3d;
// u: already-shaped input, in [0, 1].
fn df_lut3d(o: u32, n: u32, u: vec3<f32>) -> vec3<f32> {
    // cell index at most n - 2, the fraction reaching 1 on the last sample (as dfilm::display::lut3d)
    let top = f32(n - 1u);
    let r = clamp(u.x * top, 0.0, top);
    let gg = clamp(u.y * top, 0.0, top);
    let b = clamp(u.z * top, 0.0, top);
    let r0 = min(u32(r), n - 2u);
    let g0 = min(u32(gg), n - 2u);
    let b0 = min(u32(b), n - 2u);
    let fr = r - f32(r0);
    let fg = gg - f32(g0);
    let fb = b - f32(b0);
    var out = vec3<f32>(0.0);
    for (var k = 0u; k < 3u; k = k + 1u) {
        let i000 = o + ((r0 * n + g0) * n + b0) * 3u + k;
        let i100 = i000 + n * n * 3u;
        let i010 = i000 + n * 3u;
        let i110 = i100 + n * 3u;
        let c00 = bitcast<f32>(aux[i000]) * (1.0 - fr) + bitcast<f32>(aux[i100]) * fr;
        let c10 = bitcast<f32>(aux[i010]) * (1.0 - fr) + bitcast<f32>(aux[i110]) * fr;
        let c01 = bitcast<f32>(aux[i000 + 3u]) * (1.0 - fr) + bitcast<f32>(aux[i100 + 3u]) * fr;
        let c11 = bitcast<f32>(aux[i010 + 3u]) * (1.0 - fr) + bitcast<f32>(aux[i110 + 3u]) * fr;
        let c0 = c00 * (1.0 - fg) + c10 * fg;
        let c1 = c01 * (1.0 - fg) + c11 * fg;
        out[k] = c0 * (1.0 - fb) + c1 * fb;
    }
    return out;
}

fn df_f(i: u32) -> f32 {
    return bitcast<f32>(aux[i]);
}

fn df_m3(o: u32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(df_f(o) * v.x + df_f(o + 1u) * v.y + df_f(o + 2u) * v.z,
                     df_f(o + 3u) * v.x + df_f(o + 4u) * v.y + df_f(o + 5u) * v.z,
                     df_f(o + 6u) * v.x + df_f(o + 7u) * v.y + df_f(o + 8u) * v.z);
}

fn df_cbrt(x: f32) -> f32 {
    return sign(x) * pow(abs(x), 1.0 / 3.0);
}

fn df_hue_weight(h: f32, c: f32, width: f32) -> f32 {
    let d = abs(((h - c + 180.0) - 360.0 * floor((h - c + 180.0) / 360.0)) - 180.0);
    let t = clamp(1.0 - d / width, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// B&W conversion of a rendered color image (adjust.bw_convert): aux block [w r, w g, w b,
// n, working → LMS (9), M2 (9), n × (center, value)]; NONE: no conversion.
fn df_bw(o: u32, c: vec3<f32>) -> vec3<f32> {
    if (o == NONE) {
        return c;
    }
    var e = c;
    let n = aux[o + 3u];
    if (n > 0u) {
        let lms = df_m3(o + 4u, max(e, vec3<f32>(0.0)));
        let lab = df_m3(o + 13u, vec3<f32>(df_cbrt(lms.x), df_cbrt(lms.y), df_cbrt(lms.z)));
        let cc = length(lab.yz);
        var h = degrees(atan2(lab.z, lab.y));
        h = h - 360.0 * floor(h / 360.0);
        var ev = 0.0;
        for (var i = 0u; i < n; i = i + 1u) {
            ev = ev + df_hue_weight(h, df_f(o + 22u + 2u * i), 50.0) * df_f(o + 23u + 2u * i) / 100.0 * 1.5;
        }
        ev = ev * clamp(cc / 0.12, 0.0, 1.0);
        e = op_exposure(e, ev);
    }
    let y = dot(max(e, vec3<f32>(0.0)), vec3<f32>(df_f(o), df_f(o + 1u), df_f(o + 2u)));
    return vec3<f32>(y);
}

// Point samples of the image (estimate_norm): pixel (x, y) = source (x·step, y·step);
// pad2 = source table, pad0 / pad1 = its size, p[0] = step.
@compute @workgroup_size(16, 16, 1)
fn k_df_gather(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let x = i32(j.tx * TILE + g.x);
    let y = i32(j.ty * TILE + g.y);
    let st = i32(j.p[0]);
    store(j.out, g.x, g.y, src_texel(j.pad2, j.pad0, j.pad1, x * st, y * st));
}

// log2 of luminance (micro-contrast): a[0] = image, p[0..3] = working luminance.
@compute @workgroup_size(16, 16, 1)
fn k_df_logy(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let c = load_or(j.a[0], g.x, g.y, vec4<f32>(0.0));
    let y = max(dot(c.rgb, vec3<f32>(j.p[0], j.p[1], j.p[2])), 1e-5);
    store(j.out, g.x, g.y, vec4<f32>(log2(y), 0.0, 0.0, 1.0));
}

// Radial mask from optics._mask, whole-image coordinates (job size).
fn df_radial_mask(j: Job, x: f32, y: f32, roundness: f32, transition: f32, midfield: f32, size: f32) -> f32 {
    let W = f32(j.w);
    let H = f32(j.h);
    let r = roundness / 100.0;
    let diag = sqrt(W * W + H * H) / 2.0;
    let ax = (W / 2.0 * sqrt(2.0)) * (1.0 - r) + diag * r;
    let ay = (H / 2.0 * sqrt(2.0)) * (1.0 - r) + diag * r;
    let dx = (x - (W - 1.0) / 2.0) / ax;
    let dy = (y - (H - 1.0) / 2.0) / ay;
    let d = sqrt(dx * dx + dy * dy) / (size / 100.0);
    let start = 1.0 - (0.25 + 0.7 * transition / 100.0);
    var t = max((d - start) / max(1.0 - start, 1e-3), 0.0);
    t = min(t, 1.6);
    t = t * t * (3.0 - 2.0 * min(t, 1.0));
    let gam = exp2((50.0 - midfield) / 25.0);
    return pow(t, gam);
}

// Low-resolution field in aux [w, h, ch, kx, ky, data…] resampled like
// OpenCV 5's cv2.remap (INTER_CUBIC, BORDER_REFLECT, exact position) at pixel (x, y).
fn df_cubic(x: f32) -> vec4<f32> {
    let A = -0.75;
    let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
    let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    return vec4<f32>(c0, c1, c2, 1.0 - c0 - c1 - c2);
}

fn df_field(o: u32, x: f32, y: f32, c: u32) -> f32 {
    let fw = i32(aux[o]);
    let fh = i32(aux[o + 1u]);
    let ch = aux[o + 2u];
    let sx = (x + 0.5) * df_f(o + 3u) - 0.5;
    let sy = (y + 0.5) * df_f(o + 4u) - 0.5;
    let fx = floor(sx);
    let fy = floor(sy);
    let ix = i32(fx) - 1;
    let iy = i32(fy) - 1;
    let cx = df_cubic(sx - fx);
    let cy = df_cubic(sy - fy);
    let d = o + 5u;
    var sum = 0.0;
    if (u32(ix) < u32(max(fw - 3, 0)) && u32(iy) < u32(max(fh - 3, 0))) {
        for (var r = 0; r < 4; r = r + 1) {
            let row = u32((iy + r) * fw + ix);
            let w0 = cy[r] * cx[0];
            let w1 = cy[r] * cx[1];
            let w2 = cy[r] * cx[2];
            let w3 = cy[r] * cx[3];
            let s = df_f(d + row * ch + c) * w0 + df_f(d + (row + 1u) * ch + c) * w1 + df_f(d + (row + 2u) * ch + c) * w2 + df_f(d + (row + 3u) * ch + c) * w3;
            if (r == 0) {
                sum = s;
            } else {
                sum = sum + s;
            }
        }
    } else {
        for (var r = 0; r < 4; r = r + 1) {
            let yy = df_border(iy + r, fh, false);
            for (var k = 0; k < 4; k = k + 1) {
                let xx = df_border(ix + k, fw, false);
                sum = sum + df_f(d + u32(yy * fw + xx) * ch + c) * (cy[r] * cx[k]);
            }
        }
    }
    return sum;
}

fn df_c3(o: u32) -> vec3<f32> {
    return vec3<f32>(df_f(o), df_f(o + 1u), df_f(o + 2u));
}

fn df_outside(x: f32, y: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
    return x < x0 || x >= x1 || y < y0 || y >= y1;
}

// Frames (effects.draw_frame) on the support (job size): pad2 = image table
// (ACEScg, size pad0 × pad1), pad3 = frame aux block (see dfilm_eval.rs).
@compute @workgroup_size(16, 16, 1)
fn k_df_frame(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let b = j.pad3;
    let xi = i32(j.tx * TILE + g.x);
    let yi = i32(j.ty * TILE + g.y);
    let x = f32(xi);
    let y = f32(yi);
    let W = f32(j.w);
    let H = f32(j.h);
    let kind = aux[b];
    let outside = aux[b + 1u] == 1u;
    let x0 = df_f(b + 2u);
    let y0 = df_f(b + 3u);
    let x1 = df_f(b + 4u);
    let y1 = df_f(b + 5u);
    let ix = i32(aux[b + 6u]);
    let iy = i32(aux[b + 7u]);
    let iw = i32(j.pad0);
    let ih = i32(j.pad1);
    let L = df_f(b + 11u);
    // the support: black, the image in its place
    var c = vec4<f32>(0.0);
    let in_img = xi >= ix && yi >= iy && xi < ix + iw && yi < iy + ih;
    if (in_img) {
        c = src_texel(j.pad2, j.pad0, j.pad1, xi - ix, yi - iy);
    }
    var o = c.rgb;
    let outr = df_outside(x, y, x0, y0, x1, y1);
    if (kind == 1u) {
        if (outr) {
            o = df_c3(b + 17u);
        }
        var u = x;
        var v = y;
        if (aux[b + 12u] == 0u) {
            u = y;
            v = x;
        }
        let pitch = df_f(b + 43u);
        let rad = df_f(b + 44u);
        let a0 = u - df_f(b + 41u);
        let ucell = a0 - pitch * floor(a0 / pitch);
        var holes = 0.0;
        for (var k = 0u; k < 2u; k = k + 1u) {
            let vc = df_f(b + 45u + k);
            let du = abs(ucell - df_f(b + 47u)) - df_f(b + 48u);
            let dv = abs(v + 0.5 - vc) - df_f(b + 49u);
            let d = length(vec2<f32>(max(du, 0.0), max(dv, 0.0))) + min(max(du, dv), 0.0) - rad;
            holes = max(holes, clamp(0.5 - d, 0.0, 1.0));
        }
        o = o * (1.0 - holes) + df_c3(b + 20u) * holes;
        // edge markings: [x, y, w, h, data] per text
        let ns = aux[b + 13u];
        var so = aux[b + 14u];
        for (var s = 0u; s < ns; s = s + 1u) {
            let sx = bitcast<i32>(aux[so]);
            let sy = bitcast<i32>(aux[so + 1u]);
            let sw = i32(aux[so + 2u]);
            let sh = i32(aux[so + 3u]);
            if (xi >= sx && yi >= sy && xi < sx + sw && yi < sy + sh) {
                let a = df_f(so + 4u + u32((yi - sy) * sw + (xi - sx)));
                o = o * (1.0 - a) + df_c3(b + 23u) * a;
            }
            so = so + 4u + u32(sw * sh);
        }
    } else if (kind == 2u) {
        if (outr) {
            o = df_c3(b + 26u);
        }
        let dx = max(max(x0 - (x + 0.5), (x + 0.5) - x1), 0.0);
        let dy = max(max(y0 - (y + 0.5), (y + 0.5) - y1), 0.0);
        let d_out = length(vec2<f32>(dx, dy));
        let d_in = min(min(x + 0.5 - x0, x1 - x - 0.5), min(y + 0.5 - y0, y1 - y - 0.5));
        let sig = df_f(b + 41u);
        var edge = 0.0;
        if (d_out <= 0.0) {
            let z = max(d_in, 0.0) / sig;
            edge = 0.25 * exp(-0.5 * z * z);
        } else {
            let z = d_out / sig;
            edge = 0.5 * exp(-0.5 * z * z);
        }
        o = o * (1.0 - 0.25 * edge);
    } else if (kind == 3u) {
        let t = df_f(b + 41u);
        let edge = min(min(x, W - 1.0 - x), min(y, H - 1.0 - y));
        let wob = df_field(aux[b + 15u], x, y, 0u) * 0.6 + df_field(aux[b + 16u], x, y, 0u) * 0.4;
        var inner = t * (0.5 + 0.6 * wob);
        if (outside) {
            inner = t * (0.75 + 0.5 * wob);
        }
        let m = clamp((edge - inner) / max(1.0, L * 0.0015), 0.0, 1.0);
        let bleed = clamp(1.0 - abs(edge - inner) / (L * 0.004), 0.0, 1.0) * 0.15 * 0.18;
        o = o * m + df_c3(b + 29u) * (1.0 - m) + df_c3(b + 50u) * bleed;
    } else if (kind == 4u) {
        if (outr) {
            o = df_c3(b + 32u);
        }
        let k = df_f(b + 41u);
        if (outr && !df_outside(x, y, x0 - k, y0 - k, x1 + k, y1 + k)) {
            o = df_c3(b + 35u);
        }
    } else if (kind == 5u) {
        let rr = df_f(b + 41u);
        let hx = W / 2.0 - rr;
        let hy = H / 2.0 - rr;
        let qx = abs(x + 0.5 - W / 2.0) - hx;
        let qy = abs(y + 0.5 - H / 2.0) - hy;
        let d = length(vec2<f32>(max(qx, 0.0), max(qy, 0.0))) + min(max(qx, qy), 0.0) - rr;
        let a = clamp(0.5 - d, 0.0, 1.0);
        o = o * a + df_c3(b + 38u) * (1.0 - a);
    }
    var alpha = 1.0;
    if (in_img) {
        alpha = c.a;
    }
    store(j.out, g.x, g.y, vec4<f32>(o, alpha));
}

// Stain map: clip((n·0.7 + n2·0.3 − 0.62) × 6, 0, 1); pad2 = n, pad3 = n2.
@compute @workgroup_size(16, 16, 1)
fn k_df_stain(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let x = f32(j.tx * TILE + g.x);
    let y = f32(j.ty * TILE + g.y);
    let m = clamp((df_field(j.pad2, x, y, 0u) * 0.7 + df_field(j.pad3, x, y, 0u) * 0.3 - 0.62) * 6.0, 0.0, 1.0);
    store(j.out, g.x, g.y, vec4<f32>(m, 0.0, 0.0, 1.0));
}

// End of optical chain (pipeline.finish) then working → ACEScg (p[0..9]):
// a[0] = image, a[1] = blurred image (NONE: no blur); pad2 = aux block [blur mode
// (1 vignetted, 2 soft focus), blend, roundness, transition, size, vignetting (amount,
// mean field, roundness, transition), light leak (field, 1.6 × opacity), texture (kind,
// opacity, dust opacity, field 1, field 2, stain color ×3)]; a[2] = blurred strokes
// or stains, a[3] = paper fibers.
@compute @workgroup_size(16, 16, 1)
fn k_df_fin(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let c = load_or(j.a[0], g.x, g.y, vec4<f32>(0.0));
    var o = c.rgb;
    let x = f32(j.tx * TILE + g.x);
    let y = f32(j.ty * TILE + g.y);
    let b = j.pad2;
    if (j.a[1] != NONE) {
        let bl = load(j.a[1], g.x, g.y).rgb;
        let k = df_f(b + 1u);
        if (df_f(b) > 1.5) {
            o = o + (bl - o) * k * 0.6;
        } else {
            let m = df_radial_mask(j, x, y, df_f(b + 2u), df_f(b + 3u), 50.0, df_f(b + 4u));
            o = o + (bl - o) * clamp(m, 0.0, 1.0) * k;
        }
    }
    let amount = df_f(b + 5u);
    if (amount != 0.0) {
        let m = df_radial_mask(j, x, y, df_f(b + 7u), df_f(b + 8u), df_f(b + 6u), 100.0);
        o = op_exposure(o, amount / 100.0 * 2.0 * m);
    }
    // light leak: the light is added, with a soft clip
    let lo = aux[b + 9u];
    if (lo != NONE) {
        let lk = max(vec3<f32>(df_field(lo, x, y, 0u), df_field(lo, x, y, 1u), df_field(lo, x, y, 2u)), vec3<f32>(0.0)) * df_f(b + 10u);
        o = o + lk * (1.0 - 0.5 * clamp(o, vec3<f32>(0.0), vec3<f32>(1.0)));
    }
    let kind = aux[b + 11u];
    let k = df_f(b + 12u);
    if (kind == 2u) {
        let m = load_or(j.a[2], g.x, g.y, vec4<f32>(0.0)).r;
        o = o + (vec3<f32>(0.85) - o) * m * k * 0.7;
    } else if (kind == 3u) {
        let low = df_field(aux[b + 14u], x, y, 0u) - 0.5;
        let fib = load_or(j.a[3], g.x, g.y, vec4<f32>(0.0)).r;
        o = o * (1.0 + (0.035 * fib + 0.08 * low) * k);
    } else if (kind == 4u) {
        let m = load_or(j.a[2], g.x, g.y, vec4<f32>(0.0)).r;
        let st = vec3<f32>(df_f(b + 16u), df_f(b + 17u), df_f(b + 18u));
        o = o * (vec3<f32>(1.0) - m * k * (vec3<f32>(1.0) - st * 0.85));
    } else if (kind == 5u) {
        let W = f32(j.w);
        let H = f32(j.h);
        let L = max(W, H);
        let edge = min(min(x, W - 1.0 - x), min(y, H - 1.0 - y)) / L;
        let wob = df_field(aux[b + 14u], x, y, 0u);
        let border = clamp((edge - 0.01 - 0.035 * wob) / 0.025, 0.0, 1.0);
        let fog = df_field(aux[b + 15u], x, y, 0u);
        o = o * pow(0.25 + 0.75 * border, 1.0 * k);
        o = o + 0.12 * clamp(fog - 0.55, 0.0, 1.0) * k;
    }
    if (kind == 1u || kind == 5u) {
        let d = load_or(j.a[2], g.x, g.y, vec4<f32>(0.0));
        let dk = df_f(b + 13u);
        o = o + (vec3<f32>(0.95) - o) * d.r * dk;
        o = o * (1.0 - 0.85 * d.g * dk);
    }
    var res = df_mat(j, o);
    if (j.b[0] != NONE) {
        res = df_disp_inv(j.b[0], o);
    }
    store(j.out, g.x, g.y, vec4<f32>(res, c.a));
}
// Film stock: a[0] = E (light included), a[4] = input; pad2 = neutral-render 1D table,
// pad3 = 3D table; p[0..9] ACEScg → working, p[9] intensity, p[10] = 1 film stock active,
// p[11], p[12] LOG bounds of the 1D table.
@compute @workgroup_size(16, 16, 1)
fn k_df_film(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let e = load_or(j.a[0], g.x, g.y, vec4<f32>(0.0));
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    if (j.p[10] < 0.5) {
        store(j.out, g.x, g.y, vec4<f32>(df_bw(j.b[0], e.rgb), src.a));
        return;
    }
    let v = vec3<f32>(df_lut1d(j.pad2, 8192u, e.r, j.p[11], j.p[12]), df_lut1d(j.pad2, 8192u, e.g, j.p[11], j.p[12]), df_lut1d(j.pad2, 8192u, e.b, j.p[11], j.p[12]));
    var film = df_lut3d(j.pad3, 65u, vec3<f32>(df_ends(v.x, 1.0), df_ends(v.y, 1.0), df_ends(v.z, 1.0)));
    let k = j.p[9];
    if (abs(k - 1.0) >= 1e-6) {
        var wk = df_mat(j, src.rgb);
        if (j.b[1] != NONE) {
            wk = df_disp_fwd(j.b[1], src.rgb);
        }
        film = max(wk + (film - wk) * k, vec3<f32>(0.0));
    }
    store(j.out, g.x, g.y, vec4<f32>(df_bw(j.b[0], film), src.a));
}

// Output: density grain (fastlut.grain), end-of-chain table (pad3, square root
// over [0, 1.25]; NONE: none), then working space → ACEScg (p[0..9]).
// a[0] = image, a[1] = noise (NONE: no grain); p[9] σ, p[10] peak, p[11] width,
// p[12] = 1 B&W noise (one channel); micro-contrast: a[2] = blurred log2 Y, a[3] = log2 Y,
// p[13] = amount / 100 × 0.7.
// a[4] = the node's input (Grain node; NONE: Digital Film): the output is this input plus what
// the grain changed, so the display tables' own error (large on dark saturated colours) stays out.
@compute @workgroup_size(16, 16, 1)
fn k_df_out(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let c = load_or(j.a[0], g.x, g.y, vec4<f32>(0.0));
    var o = c.rgb;
    var plain = o;
    if (j.a[1] != NONE) {
        var n = load(j.a[1], g.x, g.y).rgb;
        if (j.p[12] > 0.5) {
            n = vec3<f32>(n.r);
        }
        for (var k = 0u; k < 3u; k = k + 1u) {
            let v = max(c[k], 1e-5);
            let d = -log(v) / log(10.0);
            let z = (d - j.p[10]) / j.p[11];
            // (none above white: no density there, and the term would grow without end)
            let resp = exp(-0.5 * z * z) * (1.0 - exp(-max(d, 0.0) / 0.12));
            o[k] = exp(-(d + j.p[9] * resp * n[k]) * log(10.0));
            plain[k] = exp(-d * log(10.0));
        }
    }
    if (j.a[2] != NONE) {
        let ly = load(j.a[3], g.x, g.y).r;
        let base = load(j.a[2], g.x, g.y).r;
        o = op_exposure(o, j.p[13] * clamp(ly - base, -3.0, 3.0));
    }
    if (j.pad3 != NONE) {
        let hi = 1.25;
        o = df_lut3d(j.pad3, 65u, sqrt(clamp(o, vec3<f32>(0.0), vec3<f32>(hi)) / hi));
    }
    var res = df_mat(j, o);
    if (j.b[0] != NONE) {
        res = df_disp_inv(j.b[0], o);
    }
    if (j.a[4] != NONE) {
        let src = load(j.a[4], g.x, g.y).rgb;
        if (all(o == plain)) {
            res = src;
        } else {
            var base = df_mat(j, plain);
            if (j.b[0] != NONE) {
                base = df_disp_inv(j.b[0], plain);
            }
            // no value brought below zero by the grain
            res = max(src + (res - base), min(src, vec3<f32>(0.0)));
        }
    }
    store(j.out, g.x, g.y, vec4<f32>(res, c.a));
}

// -------------------------------------------------------------------- decal --
// a[4] image; a[0], a[1] P (float: two slots); a[2], a[3] N; b[0] diffuse_direct,
// b[1] diffuse_indirect, b[2] diffuse_albedo, b[3] part mask (Cryptomatte),
// b[4] mask, b[5] emission. pad2 = aux block: [P float, N float, map table, width,
// height, center ×3, u ×3, v ×3, size ×2, offset ×2, cos, sin, scale, flags (1
// repeat, 2 mirror u, 4 mirror v, bits 3-4 mode: 0 lit, 1 emissive, 2 over, 32 UV of a tile,
// bits 6-10 blend: a Merge mode other than over, map (lit or not, per mode) as A over the image),
// opacity, mix, inverted mask, view, emission gain].
// Catmull-Rom (sharp bicubic): q in map pixels, centers at +0.5.
fn dc_cr(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}

fn dc_bicubic(tab: u32, w: u32, h: u32, q: vec2<f32>) -> vec4<f32> {
    let f = q - 0.5;
    let i0 = floor(f);
    let t = f - i0;
    let wx = dc_cr(t.x);
    let wy = dc_cr(t.y);
    let x = i32(i0.x);
    let y = i32(i0.y);
    var acc = vec4<f32>(0.0);
    for (var r = 0; r < 4; r = r + 1) {
        var row = vec4<f32>(0.0);
        for (var k = 0; k < 4; k = k + 1) {
            row = row + wx[k] * src_texel(tab, w, h, x + k - 1, y + r - 1);
        }
        acc = acc + wy[r] * row;
    }
    // no negative values (filter overshoot), alpha clamped
    return vec4<f32>(max(acc.rgb, vec3<f32>(0.0)), clamp(acc.a, 0.0, 1.0));
}

fn dc_vec3(slot0: u32, slot1: u32, is_float: bool, x: u32, y: u32) -> vec3<f32> {
    if (slot0 == NONE) {
        return vec3<f32>(0.0);
    }
    if (is_float) {
        let i = (y * TILE + x) * 2u;
        return vec3<f32>(bitcast<f32>(rd(slot0, i)), bitcast<f32>(rd(slot0, i + 1u)), bitcast<f32>(rd(slot1, i)));
    }
    return load(slot0, x, y).xyz;
}

@compute @workgroup_size(16, 16, 1)
fn k_decal(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let pos = dc_vec3(j.a[0], j.a[1], aux[o] == 1u, g.x, g.y);
    let nrm = dc_vec3(j.a[2], j.a[3], aux[o + 1u] == 1u, g.x, g.y);
    let mtab = aux[o + 2u];
    let mw = aux[o + 3u];
    let mh = aux[o + 4u];
    let center = vec3<f32>(df_f(o + 5u), df_f(o + 6u), df_f(o + 7u));
    let U = vec3<f32>(df_f(o + 8u), df_f(o + 9u), df_f(o + 10u));
    let V = vec3<f32>(df_f(o + 11u), df_f(o + 12u), df_f(o + 13u));
    let size = vec2<f32>(df_f(o + 14u), df_f(o + 15u));
    let off = vec2<f32>(df_f(o + 16u), df_f(o + 17u));
    let cs = df_f(o + 18u);
    let sn = df_f(o + 19u);
    let scale = max(df_f(o + 20u), 1e-4);
    let flags = aux[o + 21u];
    let opacity = df_f(o + 22u);
    let mixv = df_f(o + 23u);
    let minv = df_f(o + 24u);
    let view = aux[o + 25u];
    // position in the map
    let uv_mode = (flags & 32u) != 0u;
    var st = vec2<f32>(0.0);
    var uv_ok = true;
    var uv = vec2<f32>(0.0);
    if (uv_mode) {
        // Texture: the part's UVs (float tile b[6], b[7]: u, v | valid)
        if (j.b[6] != NONE) {
            let i = (g.y * TILE + g.x) * 2u;
            uv = vec2<f32>(bitcast<f32>(rd(j.b[6], i)), bitcast<f32>(rd(j.b[6], i + 1u)));
            uv_ok = bitcast<f32>(rd(j.b[7], i)) > 0.5;
        } else {
            uv_ok = false;
        }
        let q = vec2<f32>(uv.x, 1.0 - uv.y) - 0.5;
        let qr = vec2<f32>(q.x * cs + q.y * sn, -q.x * sn + q.y * cs);
        st = qr * size + 0.5 + vec2<f32>(off.x, -off.y);
    } else {
        var pw = pos;
        // camera: the pixel's ray hits the decal plane (exact position)
        if (aux[o + 27u] == 1u) {
            let c = o + 28u;
            let fx = (f32(j.tx * TILE + g.x) + 0.5) * f32(1u << j.level);
            let fy = (f32(j.ty * TILE + g.y) + 0.5) * f32(1u << j.level);
            let nx = 2.0 * fx / df_f(c + 19u) - 1.0;
            let ny = 1.0 - 2.0 * fy / df_f(c + 20u);
            let v = vec4<f32>(nx, ny, 0.5, 1.0);
            var p = vec4<f32>(0.0);
            for (var col = 0u; col < 4u; col = col + 1u) {
                p[col] = v.x * df_f(c + col) + v.y * df_f(c + 4u + col) + v.z * df_f(c + 8u + col) + v.w * df_f(c + 12u + col);
            }
            let eye = vec3<f32>(df_f(c + 16u), df_f(c + 17u), df_f(c + 18u));
            let dir = normalize(p.xyz / p.w - eye);
            let Wn = cross(U, V);
            let den = dot(dir, Wn);
            if (abs(den) > 1e-8) {
                pw = eye + dir * (dot(center - eye, Wn) / den);
            }
        }
        let d = pw - center;
        let x = (dot(d, U) / size.x - off.x) / scale;
        let y = (dot(d, V) / size.y - off.y) / scale;
        let xr = x * cs + y * sn;
        let yr = -x * sn + y * cs;
        st = vec2<f32>(xr + 0.5, 0.5 - yr);
    }
    if ((flags & 2u) != 0u) {
        st.x = 1.0 - st.x;
    }
    if ((flags & 4u) != 0u) {
        st.y = 1.0 - st.y;
    }
    var inside = 1.0;
    if (!uv_ok) {
        inside = 0.0;
    }
    if ((flags & 1u) != 0u) {
        st = st - floor(st);
    } else if (st.x < 0.0 || st.y < 0.0 || st.x > 1.0 || st.y > 1.0) {
        inside = 0.0;
    }
    var c = vec4<f32>(0.0);
    if (mtab != NONE && inside > 0.0) {
        c = dc_bicubic(mtab, mw, mh, st * vec2<f32>(f32(mw), f32(mh)));
    }
    // face of the part turned toward the decal plane (not on the sides)
    var facing = 1.0;
    if (!uv_mode && j.a[2] != NONE && length(nrm) > 1e-6) {
        let W = normalize(cross(U, V));
        facing = smoothstep(0.02, 0.15, abs(dot(normalize(nrm), W)));
    }
    let matte = load_or(j.b[3], g.x, g.y, vec4<f32>(0.0)).a;
    let k = matte * opacity * facing * inside;
    let dd = load_or(j.b[0], g.x, g.y, vec4<f32>(0.0)).rgb;
    let di = load_or(j.b[1], g.x, g.y, vec4<f32>(0.0)).rgb;
    let alb = load_or(j.b[2], g.x, g.y, vec4<f32>(1.0)).rgb;
    let em = load_or(j.b[5], g.x, g.y, vec4<f32>(0.0)).rgb;
    let mode = (flags >> 3u) & 3u;
    let lit = mode == 0u && j.b[0] != NONE;
    var light = vec3<f32>(1.0);
    if (lit) {
        light = (dd + di) / max(alb, vec3<f32>(0.02));
    }
    var res = src.rgb;
    if (lit) {
        // the map replaces the diffuse color and covers the part's emission
        res = src.rgb + k * (c.rgb * light - c.a * (dd + di + em));
    } else if (mode == 1u) {
        // emissive: the map replaces the emission (screen, sign)
        let gain = df_f(o + 26u);
        light = vec3<f32>(gain);
        res = src.rgb + k * (c.rgb * gain - c.a * em);
    } else {
        res = src.rgb * (1.0 - k * c.a) + k * c.rgb;
    }
    // another Merge mode: the map (as the mode shows it) is A, the image B, std_merge's formulas;
    // the part's matte, the opacity and the facing say where and how much
    let op = (flags >> 6u) & 31u;
    if (op != 0u) {
        let A = c.rgb * light;
        var bl = src.rgb;
        if (op != 6u) {
            bl = vec3<f32>(std_merge(op, A.r, src.r, c.a, src.a), std_merge(op, A.g, src.g, c.a, src.a), std_merge(op, A.b, src.b, c.a, src.a));
        }
        res = src.rgb + (bl - src.rgb) * k;
    }
    if (view == 1u) {
        store(j.out, g.x, g.y, vec4<f32>(k * c.rgb * light, k * c.a));
        return;
    }
    if (view == 2u) {
        if (uv_mode) {
            store(j.out, g.x, g.y, vec4<f32>(fract(uv.x), fract(uv.y), 0.0, 1.0) * matte);
        } else {
            store(j.out, g.x, g.y, vec4<f32>(vec3<f32>(matte), matte));
        }
        return;
    }
    let m = mixv * mask_at(j.b[4], g.x, g.y, minv);
    store(j.out, g.x, g.y, vec4<f32>(src.rgb + (res - src.rgb) * m, src.a));
}

// ---------------------------------------------------------------- geometry --
// Transform resampling (see warp.rs): two passes, position at 1/64,
// filter widened when downscaling. Aux block (j.pad2): [_, filter, extended edges, w, h,
// area x0 y0 x1 y1, 3×3 output → input matrix, tile table].

fn wp_sinc(x: f32) -> f32 {
    if (abs(x) < 1e-6) {
        return 1.0;
    }
    let a = 3.14159265358979 * x;
    return sin(a) / a;
}

fn wp_kernel(f: u32, x0: f32) -> f32 {
    let x = abs(x0);
    if (f >= 8u) {
        if (f == 8u) {
            return select(0.0, wp_sinc(x) * wp_sinc(x * 0.5), x < 2.0);
        }
        if (f == 9u) {
            return select(0.0, wp_sinc(x) * wp_sinc(x / 3.0), x < 3.0);
        }
        return select(0.0, wp_sinc(x), x < 2.0);
    }
    var B = 0.0;
    var C = 0.0;
    switch f {
        case 2u: { C = 0.5; }
        case 3u: { C = 0.75; }
        case 4u: { C = 1.0; }
        case 5u: { B = 1.0 / 3.0; C = 1.0 / 3.0; }
        case 6u: { B = 1.0; }
        case 7u: { B = 1.5; C = -0.25; }
        default: {}
    }
    if (x < 1.0) {
        return ((12.0 - 9.0 * B - 6.0 * C) * x * x * x + (-18.0 + 12.0 * B + 6.0 * C) * x * x + (6.0 - 2.0 * B)) / 6.0;
    }
    if (x < 2.0) {
        return ((-B - 6.0 * C) * x * x * x + (6.0 * B + 30.0 * C) * x * x + (-12.0 * B - 48.0 * C) * x + (8.0 * B + 24.0 * C)) / 6.0;
    }
    return 0.0;
}

fn wp_radius(f: u32) -> f32 {
    if (f == 9u) {
        return 3.0;
    }
    return 2.0;
}

fn wp_texel(tab: u32, w: u32, h: u32, x0: i32, y0: i32, clampe: bool) -> vec4<f32> {
    var x = x0;
    var y = y0;
    if (clampe) {
        x = clamp(x, 0, i32(w) - 1);
        y = clamp(y, 0, i32(h) - 1);
    } else if (x < 0 || y < 0 || x >= i32(w) || y >= i32(h)) {
        return vec4<f32>(0.0);
    }
    let tx = u32(x) / TILE;
    let ty = u32(y) / TILE;
    let dx = i32(tx) - i32(aux[tab]);
    let dy = i32(ty) - i32(aux[tab + 1u]);
    let nx = i32(aux[tab + 2u]);
    let ny = i32(aux[tab + 3u]);
    if (dx < 0 || dy < 0 || dx >= nx || dy >= ny) {
        return vec4<f32>(0.0);
    }
    let slot = aux[tab + 4u + u32(dy * nx + dx)];
    if (slot == NONE) {
        return vec4<f32>(0.0);
    }
    return load(slot, u32(x) - tx * TILE, u32(y) - ty * TILE);
}

// Position quantized to 1/64 pixel (centers at i + 0.5).
fn wp_quant(u: f32) -> f32 {
    let b = floor(u - 0.5);
    return b + 0.5 + floor((u - 0.5 - b) * 64.0 + 0.5) / 64.0;
}

// One pass along the source columns (column i, position v, width s).
fn wp_column(tab: u32, w: u32, h: u32, clampe: bool, f: u32, i: i32, v: f32, s: f32) -> vec4<f32> {
    if (f == 0u) {
        return wp_texel(tab, w, h, i, i32(floor(v)), clampe);
    }
    let vq = wp_quant(v);
    let r = wp_radius(f) * s;
    let j0 = i32(floor(v - 0.5 - r)) + 1;
    let j1 = i32(floor(v - 0.5 + r));
    var tot = 0.0;
    var near = j0;
    var nd = 1e9;
    for (var j = j0; j <= j1; j = j + 1) {
        let d = f32(j) + 0.5 - vq;
        tot = tot + wp_kernel(f, d / s);
        if (abs(d) < nd) {
            nd = abs(d);
            near = j;
        }
    }
    let sinc_like = f >= 8u && s <= 1.0;
    var acc = vec4<f32>(0.0);
    for (var j = j0; j <= j1; j = j + 1) {
        var wv = wp_kernel(f, (f32(j) + 0.5 - vq) / s);
        if (sinc_like) {
            if (j == near) {
                wv = wv + 1.0 - tot;
            }
        } else if (tot != 0.0) {
            wv = wv / tot;
        }
        if (wv != 0.0) {
            acc = acc + wv * wp_texel(tab, w, h, i, j, clampe);
        }
    }
    return acc;
}

// After the tile table: [instants n, clips c, n output → source matrices, then for each
// instant its c clips (matrix output → upstream node output, area x0 y0 x1 y1)]. One instant
// without clips: the matrix of the header (o + 9), exactly the single warp. Otherwise the
// instants are averaged (motion blur), each black outside the areas of its clips (a
// concatenated Reformat).
@compute @workgroup_size(16, 16, 1)
fn k_warp(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let x = f32(j.tx * TILE + g.x) + 0.5;
    let y = f32(j.ty * TILE + g.y) + 0.5;
    if (x < df_f(o + 5u) || y < df_f(o + 6u) || x > df_f(o + 7u) || y > df_f(o + 8u)) {
        store(j.out, g.x, g.y, vec4<f32>(0.0));
        return;
    }
    let tab = o + 18u;
    let ext = tab + 4u + aux[tab + 2u] * aux[tab + 3u];
    let ns = max(aux[ext], 1u);
    let nc = aux[ext + 1u];
    if (ns == 1u && nc == 0u) {
        store(j.out, g.x, g.y, wp_instant(o, o + 9u, x, y));
        return;
    }
    let cb = ext + 2u + ns * 9u;
    var acc = vec4<f32>(0.0);
    for (var s = 0u; s < ns; s = s + 1u) {
        var inside = true;
        for (var c = 0u; c < nc; c = c + 1u) {
            if (!wp_inside(cb + (s * nc + c) * 13u, x, y)) {
                inside = false;
            }
        }
        if (inside) {
            acc = acc + wp_instant(o, ext + 2u + s * 9u, x, y);
        }
    }
    store(j.out, g.x, g.y, acc / f32(ns));
}

// Is output point (x, y) inside a clip: its matrix (at c) then its area (at c + 9)?
fn wp_inside(c: u32, x: f32, y: f32) -> bool {
    let wh = df_f(c + 6u) * x + df_f(c + 7u) * y + df_f(c + 8u);
    if (wh <= 0.0) {
        return false;
    }
    let u = (df_f(c) * x + df_f(c + 1u) * y + df_f(c + 2u)) / wh;
    let v = (df_f(c + 3u) * x + df_f(c + 4u) * y + df_f(c + 5u)) / wh;
    return !(u < df_f(c + 9u) || v < df_f(c + 10u) || u > df_f(c + 11u) || v > df_f(c + 12u));
}

// One instant of the warp of block o: output pixel centre (x, y) through the output → source
// matrix at aux[m].
fn wp_instant(o: u32, m: u32, x: f32, y: f32) -> vec4<f32> {
    let f = aux[o + 1u];
    let clampe = aux[o + 2u] == 1u;
    let iw = aux[o + 3u];
    let ih = aux[o + 4u];
    let wh = df_f(m + 6u) * x + df_f(m + 7u) * y + df_f(m + 8u);
    if (wh <= 0.0) {
        return vec4<f32>(0.0);
    }
    let u = (df_f(m) * x + df_f(m + 1u) * y + df_f(m + 2u)) / wh;
    let v = (df_f(m + 3u) * x + df_f(m + 4u) * y + df_f(m + 5u)) / wh;
    // Jacobian (homography): a = du/dx, b = du/dy, d = dv/dx, e = dv/dy
    let a = (df_f(m) - u * df_f(m + 6u)) / wh;
    let b = (df_f(m + 1u) - u * df_f(m + 7u)) / wh;
    let d = (df_f(m + 3u) - v * df_f(m + 6u)) / wh;
    let e = (df_f(m + 4u) - v * df_f(m + 7u)) / wh;
    let tab = o + 18u;
    // "black outside" (measured): black outside the image, except when the horizontal pass
    // is only an offset: it then extends the edge columns and cuts sharply at one pixel
    let elim_x = abs(a) >= abs(b);
    // horizontal pass as a pure offset (du/dx = 1): sharp edge, edge columns extended
    let cut = aux[o] == 1u && elim_x && abs(abs(a) - 1.0) < 1e-6;
    if (cut && (u < -1.0 || u > f32(iw) + 1.0)) {
        return vec4<f32>(0.0);
    }
    return wp_resample(tab, iw, ih, f, clampe, cut, u, v, a, b, d, e);
}

// Resampling through a local linear map (Jacobian a = du/dx, b = du/dy, d = dv/dx, e = dv/dy)
// at source position (u, v): the warp kernel's filtering, shared with the 3D render.
// `cut`: sharp edge with extended edge columns (see k_warp).
fn wp_resample(tab: u32, iw: u32, ih: u32, f: u32, clampe: bool, cut: bool, u: f32, v: f32, a: f32, b: f32, d: f32, e: f32) -> vec4<f32> {
    let elim_x = abs(a) >= abs(b);
    var ratio = 0.0;
    var sx = 1.0;
    var sy = 1.0;
    if (elim_x) {
        ratio = select(0.0, d / a, abs(a) > 1e-12);
        sx = abs(a);
        sy = abs(e);
    } else {
        ratio = select(0.0, e / b, abs(b) > 1e-12);
        sx = abs(b);
        sy = abs(d);
    }
    sx = clamp(sx, 1.0, 32.0);
    sy = clamp(sy, 1.0, 32.0);
    if (f == 0u) {
        // Impulse: the pixel's column, then position v along that column (two passes)
        let i = floor(u);
        let vi = v + ratio * (i + 0.5 - u);
        return wp_texel(tab, iw, ih, i32(i), i32(floor(vi)), clampe);
    }
    let uq = wp_quant(u);
    let r = wp_radius(f) * sx;
    let i0 = i32(floor(u - 0.5 - r)) + 1;
    let i1 = i32(floor(u - 0.5 + r));
    var tot = 0.0;
    var near = i0;
    var nd = 1e9;
    for (var i = i0; i <= i1; i = i + 1) {
        let dd = f32(i) + 0.5 - uq;
        tot = tot + wp_kernel(f, dd / sx);
        if (abs(dd) < nd) {
            nd = abs(dd);
            near = i;
        }
    }
    let sinc_like = f >= 8u && sx <= 1.0;
    var acc = vec4<f32>(0.0);
    for (var i = i0; i <= i1; i = i + 1) {
        var wu = wp_kernel(f, (f32(i) + 0.5 - uq) / sx);
        if (sinc_like) {
            if (i == near) {
                wu = wu + 1.0 - tot;
            }
        } else if (tot != 0.0) {
            wu = wu / tot;
        }
        if (wu == 0.0) {
            continue;
        }
        if (!clampe && !cut && (i < 0 || i >= i32(iw))) {
            continue;
        }
        let vi = v + ratio * (f32(i) + 0.5 - u);
        var ic = i;
        if (cut) {
            ic = clamp(i, 0, i32(iw) - 1);
        }
        acc = acc + wu * wp_column(tab, iw, ih, clampe && !cut, f, ic, vi, sy);
    }
    return acc;
}

// Crop: p[0..1] integer offset output → input, p[2..5] box (x0, y0, x1, y1,
// y down), p[6] softness, p[7..8] input size; tile table in pad2.
fn crop_ramp(dist_far: f32, soft: f32) -> f32 {
    // distance from the pixel's far edge to the box edge, smoothstep ramp (measured)
    let t = clamp(dist_far / (soft + 1.0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

@compute @workgroup_size(16, 16, 1)
fn k_crop(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let x = i32(j.tx * TILE + g.x) + i32(j.p[0]);
    let y = i32(j.ty * TILE + g.y) + i32(j.p[1]);
    let fx = f32(x);
    let fy = f32(y);
    let soft = j.p[6];
    var cov = 1.0;
    if (soft <= 0.0) {
        let cx = fx + 0.5;
        let cy = fy + 0.5;
        if (cx <= j.p[2] || cx >= j.p[4] || cy <= j.p[3] || cy >= j.p[5]) {
            cov = 0.0;
        }
    } else {
        cov = crop_ramp(fx + 1.0 - j.p[2], soft) * crop_ramp(j.p[4] - fx, soft) * crop_ramp(fy + 1.0 - j.p[3], soft) * crop_ramp(j.p[5] - fy, soft);
    }
    if (cov <= 0.0 || x < 0 || y < 0 || x >= i32(j.p[7]) || y >= i32(j.p[8])) {
        store(j.out, g.x, g.y, vec4<f32>(0.0));
        return;
    }
    store(j.out, g.x, g.y, cov * wp_texel(j.pad2, u32(j.p[7]), u32(j.p[8]), x, y, false));
}

// Constant: a solid color (p[0..3]).
@compute @workgroup_size(16, 16, 1)
fn k_fill(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    store(j.out, g.x, g.y, vec4<f32>(j.p[0], j.p[1], j.p[2], j.p[3]));
}

// ---------------------------------------------------------------- erode --
// Erode (see morph.rs). p[0] size (≥ 0), p[1] pass (0 horizontal, 1 vertical),
// p[2] filter (0 box, 1 triangle, 2 quadratic, 3 gaussian, 4 fast), p[3] channels (bits r g b a),
// p[4] 1 = erosion, 0 = dilation.
fn er_weight(f: u32, d0: f32, s: f32) -> f32 {
    let d = abs(d0);
    let h = s + 0.5;
    if (f == 4u) {
        return select(0.0, 1.0, d <= round(s));
    }
    if (f == 0u) {
        return clamp(h + 0.5 - d, 0.0, 1.0);
    }
    let t = d / (2.0 * h);
    if (f == 1u) {
        return max(0.0, 1.0 - t);
    }
    if (f == 2u) {
        if (t < 0.5) {
            return (0.75 - t * t) / 0.75;
        }
        if (t < 1.5) {
            return 0.5 * (1.5 - t) * (1.5 - t) / 0.75;
        }
        return 0.0;
    }
    return exp2(-(d / h) * (d / h));
}

@compute @workgroup_size(16, 16, 1)
fn k_erode(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let gx = i32(j.tx * TILE + g.x);
    let gy = i32(j.ty * TILE + g.y);
    let s = j.p[0];
    let vertical = j.p[1] > 0.5;
    let f = u32(j.p[2]);
    let bits = u32(j.p[3]);
    let erode = j.p[4] > 0.5;
    var r = 0;
    if (f == 4u) {
        r = i32(round(s));
    } else if (f == 0u) {
        r = i32(ceil(s + 1.0));
    } else {
        r = i32(ceil(3.0 * (s + 0.5))) + 1;
    }
    r = min(r, 255);
    let center = sample_nb(j.a, j.tx, j.ty, j.w, j.h, gx, gy);
    var m = vec4<f32>(0.0);
    for (var d = -r; d <= r; d = d + 1) {
        let wgt = er_weight(f, f32(d), s);
        if (wgt <= 0.0) {
            continue;
        }
        var sx = gx;
        var sy = gy;
        if (vertical) {
            sy = gy + d;
        } else {
            sx = gx + d;
        }
        let inside = sx >= 0 && sy >= 0 && sx < i32(j.w) && sy < i32(j.h);
        var c = vec4<f32>(0.0);
        if (!vertical) {
            // first pass: (1 − a)·w (erosion) or a·w (dilation), black outside the image
            var v = vec4<f32>(0.0);
            if (inside) {
                v = sample_nb(j.a, j.tx, j.ty, j.w, j.h, sx, sy);
            }
            c = select(v, vec4<f32>(1.0) - v, erode) * wgt;
        } else {
            // second pass: outside the image, the first pass would have given 1 (erosion) or 0
            var v = select(vec4<f32>(0.0), vec4<f32>(1.0), erode);
            if (inside) {
                v = sample_nb(j.a, j.tx, j.ty, j.w, j.h, sx, sy);
            }
            c = v * wgt;
        }
        m = max(m, c);
    }
    var o = center;
    for (var k = 0u; k < 4u; k = k + 1u) {
        if ((bits & (1u << k)) != 0u) {
            if (vertical && erode) {
                o[k] = 1.0 - m[k];
            } else {
                o[k] = m[k];
            }
        }
    }
    store(j.out, g.x, g.y, o);
}

// ------------------------------------------------------------ mask edge --
// MaskEdge (see mask_edge.rs). p[0] pass (0 across, 1 down, 2 the mix), p[1] sigma, p[2] side
// (0 the object, 1 what is behind), p[3] mix, p[4] reach of a sharp edge, in pixels of the level.
// Passes 0 and 1: a = the image (then pass 0's result), b = the mask, 3 x 3 tiles around; the
// result: the side's average colour, and the fourth root of its weight in alpha.
// Pass 2: a[4] the image, a[0] and a[1] the sides' colours, b = the mask, 3 x 3 tiles around.
fn me_mask(j: Job, x: i32, y: i32) -> f32 {
    return clamp(sample_nb(j.b, j.tx, j.ty, j.w, j.h, x, y).a, 0.0, 1.0);
}

fn me_smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

@compute @workgroup_size(16, 16, 1)
fn k_mask_edge(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let gx = i32(j.tx * TILE + g.x);
    let gy = i32(j.ty * TILE + g.y);
    if (j.p[0] > 1.5) {
        let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
        let m = me_mask(j, gx, gy);
        let band = me_smooth(0.0, 0.02, min(m, 1.0 - m));
        if (band <= 0.0) {
            store(j.out, g.x, g.y, src);
            return;
        }
        // how much of its range the mask crosses within the reach: all of it on a sharp edge
        let r = i32(j.p[4]);
        let d = i32(round(j.p[4] * 0.7071));
        var lo = m;
        var hi = m;
        var ring = array<vec2<i32>, 8>(vec2<i32>(r, 0), vec2<i32>(d, d), vec2<i32>(0, r), vec2<i32>(-d, d), vec2<i32>(-r, 0), vec2<i32>(-d, -d), vec2<i32>(0, -r), vec2<i32>(d, -d));
        for (var k = 0; k < 8; k = k + 1) {
            let q = me_mask(j, gx + ring[k].x, gy + ring[k].y);
            lo = min(lo, q);
            hi = max(hi, q);
        }
        let soft = 1.0 - me_smooth(0.45, 0.85, hi - lo);
        let object = load_or(j.a[0], g.x, g.y, vec4<f32>(0.0));
        let behind = load_or(j.a[1], g.x, g.y, vec4<f32>(0.0));
        // too far from any pure pixel of one side: its colour is not known, the image stays
        let known = me_smooth(0.03, 0.1, min(object.a, behind.a));
        let t = j.p[3] * band * soft * known;
        if (t <= 0.0) {
            store(j.out, g.x, g.y, src);
            return;
        }
        let edge = object.rgb * m + behind.rgb * (1.0 - m);
        store(j.out, g.x, g.y, vec4<f32>(src.rgb + (edge - src.rgb) * t, src.a));
        return;
    }
    let down = j.p[0] > 0.5;
    let sigma = j.p[1];
    let r = min(i32(ceil(3.0 * sigma)), 255);
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    var total = 0.0;
    for (var d = -r; d <= r; d = d + 1) {
        let sx = select(gx + d, gx, down);
        let sy = select(gy, gy + d, down);
        if (sx < 0 || sy < 0 || sx >= i32(j.w) || sy >= i32(j.h)) {
            continue;
        }
        let u = f32(d) / sigma;
        let wg = exp(-0.5 * u * u);
        let c = sample_nb(j.a, j.tx, j.ty, j.w, j.h, sx, sy);
        var s = c.a * c.a;
        if (!down) {
            let m = me_mask(j, sx, sy);
            s = select(m, 1.0 - m, j.p[2] > 0.5);
            s = s * s * s;
            s = s * s;
        }
        let w = wg * s * s;
        sum = sum + c.rgb * w;
        weight = weight + w;
        total = total + wg;
    }
    if (weight <= 1e-12) {
        store(j.out, g.x, g.y, vec4<f32>(0.0));
        return;
    }
    store(j.out, g.x, g.y, vec4<f32>(sum / weight, sqrt(sqrt(weight / total))));
}

// ---------------------------------------------------------------- bokeh --
// Bokeh (see bokeh.rs). Aux block (j.pad2): 40-word header, normalizations,
// tile tables (image, depth).
fn bk_f(o: u32, k: u32) -> f32 {
    return bitcast<f32>(aux[o + k]);
}

// Signed blur radius (level pixels) for a read depth d.
fn bk_coc(o: u32, d: f32) -> f32 {
    var z = d;
    if (aux[o + 8u] == 1u) {
        z = select(1e30, 1.0 / d, abs(d) > 1e-12);
    }
    if (!(z > 0.0)) {
        z = 1e30;
    }
    let fp = bk_f(o, 9u);
    var r = 0.0;
    if (aux[o + 7u] == 1u) {
        let u = bk_f(o, 10u);
        let zf = z * u;
        let ff = fp * u;
        let f = bk_f(o, 11u);
        let n = bk_f(o, 12u);
        var k = 1.0;
        if (z < 1e29) {
            k = abs(zf - ff) / zf;
        }
        let c = f * f / (n * max(ff - f, 1e-6)) * k;
        r = c * 0.5 * sqrt(f32(aux[o + 3u]) * f32(aux[o + 4u])) / 18.672;
    } else {
        // sharp within the focus region; beyond, the blur grows with the distance past it,
        // relative to the depth (same as BokehParams::coc)
        let half_r = max(bk_f(o, 16u) * 0.5, 0.0);
        var t = 1.0;
        if (z < 1e29) {
            t = max(abs(z - fp) - half_r, 0.0) / z;
        }
        if (aux[o + 17u] == 1u) {
            t = t * t;
        }
        r = bk_f(o, 13u) * 0.5 * t;
    }
    let front = z < fp;
    r = r * select(bk_f(o, 15u), bk_f(o, 14u), front);
    r = min(r, bk_f(o, 18u)) / bk_f(o, 6u);
    return select(r, -r, front);
}

// Kernel shape in normalized coordinates (1 = radius): 0..1.
// Bladed aperture (see blade_rb in bokeh.rs): 1 + signed distance to the edge.
fn bk_blade_rb(o: u32, u: f32, v: f32) -> f32 {
    let n = bk_f(o, 20u);
    let seg = 6.28318530718 / n;
    let ph = seg * 0.5;
    let curv = bk_f(o, 21u);
    let s = bk_f(o, 23u);
    var wd = 1.0;
    if (s < 1.0) {
        wd = 1.0 - sqrt(max(1.0 - s, 0.0));
    }
    let k = max(0.5 * wd, 0.003);
    let i = floor(atan2(v, u) / seg);
    var d: array<f32, 3>;
    for (var j = 0; j < 3; j = j + 1) {
        let th = (i + f32(j) - 0.5) * seg;
        let nx = cos(th);
        let ny = sin(th);
        if (curv < 1e-3) {
            d[j] = u * nx + v * ny - cos(ph);
        } else {
            let rb = 1.0 / curv;
            let m = cos(ph) + rb - sqrt(rb * rb - sin(ph) * sin(ph));
            let cx = -nx * (rb - m);
            let cy = -ny * (rb - m);
            d[j] = length(vec2<f32>(u - cx, v - cy)) - rb;
        }
    }
    let mx = max(d[0], max(d[1], d[2]));
    return 1.0 + mx + k * log(exp((d[0] - mx) / k) + exp((d[1] - mx) / k) + exp((d[2] - mx) / k));
}

fn bk_shape(o: u32, x: f32, y: f32) -> f32 {
    let ang = bk_f(o, 22u);
    let s = sin(ang);
    let c = cos(ang);
    let u = x * c - y * s;
    let v = (x * s + y * c) / bk_f(o, 24u);
    let r = sqrt(u * u + v * v);
    var rb = r;
    if (aux[o + 19u] == 1u) {
        rb = bk_blade_rb(o, u, v);
    }
    let soft = bk_f(o, 23u);
    var val = select(0.0, 1.0, rb <= 1.0);
    if (soft > 0.0) {
        val = clamp((1.0 - rb * rb) / soft, 0.0, 1.0);
    }
    return val;
}

// Antialiased shape for a kernel of radius `r` pixels (edge: pixel coverage).
fn bk_shape_aa(o: u32, x: f32, y: f32, r: f32) -> f32 {
    let v = bk_shape(o, x, y);
    let s0 = bk_f(o, 23u);
    // distance to the edge (pixels), via the normalized radius of the shape without softness
    let ang = bk_f(o, 22u);
    let u = x * cos(ang) - y * sin(ang);
    let w = (x * sin(ang) + y * cos(ang)) / bk_f(o, 24u);
    var rb = sqrt(u * u + w * w);
    if (aux[o + 19u] == 1u) {
        rb = bk_blade_rb(o, u, w);
    }
    if (s0 > 0.0) {
        // soft edge narrower than a pixel: sharp antialiased edge at the middle of the ramp
        if (r * s0 * 0.5 < 1.0) {
            let re = sqrt(max(1.0 - s0 * 0.5, 0.0));
            return clamp(r * (re - rb) + 0.5, 0.0, 1.0);
        }
        return v;
    }
    return clamp(r * (1.0 - rb) + 0.5, 0.0, 1.0);
}

fn bk_norm(o: u32, r: f32) -> f32 {
    let base = o + aux[o + 32u];
    if (r <= 16.0) {
        let i = u32(round(max(r, 0.25) * 16.0));
        return bitcast<f32>(aux[base + i]);
    }
    return 1.0 / (bitcast<f32>(aux[base + 257u]) * r * r);
}

fn bk_depth(o: u32, w: u32, h: u32, x: i32, y: i32) -> f32 {
    return bk_depth_t(o, o + aux[o + 1u], x, y);
}

fn bk_depth_t(o: u32, tab: u32, x: i32, y: i32) -> f32 {
    let tx = u32(x) / TILE;
    let ty = u32(y) / TILE;
    let dx = i32(tx) - i32(aux[tab]);
    let dy = i32(ty) - i32(aux[tab + 1u]);
    let nx = i32(aux[tab + 2u]);
    let ny = i32(aux[tab + 3u]);
    if (dx < 0 || dy < 0 || dx >= nx || dy >= ny) {
        return 0.0;
    }
    let slot = aux[tab + 4u + u32(dy * nx + dx)];
    if (slot == NONE) {
        return 0.0;
    }
    let lx = u32(x) - tx * TILE;
    let ly = u32(y) - ty * TILE;
    if (aux[o + 2u] == 1u) {
        return bitcast<f32>(rd(slot, (ly * TILE + lx) * 2u));
    }
    return load(slot, lx, ly).r;
}

// Depth as a distance (no geometry or 1/z = 0: infinity), to compare depths.
fn bk_far(d: f32, inv: bool) -> f32 {
    var z = d;
    if (inv) {
        z = select(1e30, 1.0 / d, abs(d) > 1e-12);
    }
    if (!(z > 0.0)) {
        z = 1e30;
    }
    return z;
}

// Is pixel (x, y) in a tile the depth table holds (not outside the loaded area)?
fn bk_depth_here(o: u32, x: i32, y: i32) -> bool {
    let tab = o + aux[o + 1u];
    let dx = i32(u32(x) / TILE) - i32(aux[tab]);
    let dy = i32(u32(y) / TILE) - i32(aux[tab + 1u]);
    let nx = i32(aux[tab + 2u]);
    if (dx < 0 || dy < 0 || dx >= nx || dy >= i32(aux[tab + 3u])) {
        return false;
    }
    return aux[tab + 4u + u32(dy * nx + dx)] != NONE;
}

// Bokeh depth edges: each pixel takes the farthest depth within p[0] pixels (a render's depth
// pass is not antialiased: its objects overlap the background a few pixels in the image).
@compute @workgroup_size(16, 16, 1)
fn k_bokeh_depth(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let px = i32(j.tx * TILE + g.x);
    let py = i32(j.ty * TILE + g.y);
    if (px >= i32(j.w) || py >= i32(j.h)) {
        return;
    }
    let r = i32(j.p[0]);
    let inv = aux[o + 8u] == 1u;
    var best = bk_depth(o, j.w, j.h, px, py);
    var far = bk_far(best, inv);
    for (var dy = -r; dy <= r; dy = dy + 1) {
        for (var dx = -r; dx <= r; dx = dx + 1) {
            if (dx * dx + dy * dy > r * r) {
                continue;
            }
            let qx = clamp(px + dx, 0, i32(j.w) - 1);
            let qy = clamp(py + dy, 0, i32(j.h) - 1);
            // beyond the loaded tiles: no depth known (not « no geometry »)
            if (!bk_depth_here(o, qx, qy)) {
                continue;
            }
            let d = bk_depth(o, j.w, j.h, qx, qy);
            let f = bk_far(d, inv);
            if (f > far) {
                far = f;
                best = d;
            }
        }
    }
    store(j.out, g.x, g.y, vec4<f32>(best, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(16, 16, 1)
fn k_bokeh(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let px = i32(j.tx * TILE + g.x);
    let py = i32(j.ty * TILE + g.y);
    let w = j.w;
    let h = j.h;
    let mode = aux[o + 28u];
    if (mode == 2u) {
        // filter shape, full frame (y up)
        let u = (f32(px) + 0.5) / f32(w) * 2.0 - 1.0;
        let v = 1.0 - (f32(py) + 0.5) / f32(h) * 2.0;
        let s = bk_shape(o, u, v);
        store(j.out, g.x, g.y, vec4<f32>(s));
        return;
    }
    let has_depth = aux[o + 31u] == 1u;
    let itab = o + aux[o];
    if (!has_depth) {
        store(j.out, g.x, g.y, wp_texel(itab, w, h, px, py, false));
        return;
    }
    let c0 = bk_coc(o, bk_depth(o, w, h, px, py));
    if (mode == 1u) {
        let rm = max(max(abs(bk_f(o, 26u)), abs(bk_f(o, 27u))), 1e-6);
        let a = abs(c0) / rm;
        store(j.out, g.x, g.y, vec4<f32>(select(0.0, a, c0 < 0.0), max(0.0, 1.0 - abs(c0)), select(0.0, a, c0 > 0.0), 1.0));
        return;
    }
    if (mode == 3u) {
        let m = clamp(1.0 - abs(c0) * bk_f(o, 6u) * 0.5, 0.0, 1.0);
        store(j.out, g.x, g.y, vec4<f32>(m));
        return;
    }
    let n = aux[o + 25u];
    let cmin = bk_f(o, 26u);
    let cmax = bk_f(o, 27u);
    let span = max(cmax - cmin, 1e-6);
    let fo = aux[o + 29u];
    let cm = aux[o + 35u];
    var rm = min(i32(aux[o + 30u]), 64);
    if (cm > 0u) {
        rm = i32(aux[o + 36u]);
    }
    var acc: array<vec4<f32>, 16>;
    var cov: array<f32, 16>;
    for (var k = 0u; k < 16u; k = k + 1u) {
        acc[k] = vec4<f32>(0.0);
        cov[k] = 0.0;
    }
    // outside the image: edge pixels extended
    for (var dy = -rm; dy <= rm; dy = dy + 1) {
        let qy = clamp(py + dy, 0, i32(h) - 1);
        for (var dx = -rm; dx <= rm; dx = dx + 1) {
            let qx = clamp(px + dx, 0, i32(w) - 1);
            let cq = bk_coc(o, bk_depth(o, w, h, qx, qy));
            if ((fo == 1u && cq > 0.0) || (fo == 2u && cq < 0.0)) {
                continue;
            }
            let r = max(abs(cq), 0.5);
            // q spreads its energy over the disk of radius r around it
            let fx = f32(-dx);
            let fy = f32(-dy);
            if (fx * fx + fy * fy > (r + 1.5) * (r + 1.5)) {
                continue;
            }
            let wgt = bk_shape_aa(o, fx / r, -fy / r, r) * bk_norm(o, r);
            if (wgt <= 0.0) {
                continue;
            }
            let sk = min(u32(clamp((cq - cmin) / span * f32(n), 0.0, f32(n) - 0.001)), 15u);
            acc[sk] = acc[sk] + wgt * wp_texel(itab, w, h, qx, qy, false);
            cov[sk] = cov[sk] + wgt;
        }
    }
    // large blurs: sources beyond the fine area, read from the reduced version (cells of
    // s × s pixels, weight × s²)
    if (cm > 0u) {
        let s = i32(1u << cm);
        let fs = f32(s);
        let rmax = i32(aux[o + 30u]);
        let cw = i32(aux[o + 37u]);
        let ch = i32(aux[o + 38u]);
        let itab2 = o + aux[o + 33u];
        let dtab2 = o + aux[o + 34u];
        let pcx = px / s;
        let pcy = py / s;
        let rc = rmax / s + 1;
        let lim = f32(rm) + 0.5;
        for (var cy = pcy - rc; cy <= pcy + rc; cy = cy + 1) {
            let qy = clamp(cy, 0, ch - 1);
            for (var cx = pcx - rc; cx <= pcx + rc; cx = cx + 1) {
                let qx = clamp(cx, 0, cw - 1);
                let ddx = (f32(cx) + 0.5) * fs - (f32(px) + 0.5);
                let ddy = (f32(cy) + 0.5) * fs - (f32(py) + 0.5);
                if (abs(ddx) <= lim && abs(ddy) <= lim) {
                    continue;
                }
                let cq = bk_coc(o, bk_depth_t(o, dtab2, qx, qy));
                if ((fo == 1u && cq > 0.0) || (fo == 2u && cq < 0.0)) {
                    continue;
                }
                let r = max(abs(cq), 0.5);
                if (ddx * ddx + ddy * ddy > (r + 1.5) * (r + 1.5)) {
                    continue;
                }
                // a cell stands for s × s pixels: its disk edge is softened over a cell, not a
                // pixel, or the cells show as stepped copies of the edges at large blurs
                let wgt = bk_shape_aa(o, -ddx / r, ddy / r, r / fs) * bk_norm(o, r) * fs * fs;
                if (wgt <= 0.0) {
                    continue;
                }
                let sk = min(u32(clamp((cq - cmin) / span * f32(n), 0.0, f32(n) - 0.001)), 15u);
                acc[sk] = acc[sk] + wgt * wp_texel(itab2, u32(cw), u32(ch), qx, qy, false);
                cov[sk] = cov[sk] + wgt;
            }
        }
    }
    // from back (positive blur) to front; each slice normalized by its coverage
    // (fills holes in the background hidden by a foreground, and image edges), the most
    // distant one laid down full
    var res = vec4<f32>(0.0);
    var first = true;
    for (var k = 0u; k < n; k = k + 1u) {
        let i = n - 1u - k;
        if (cov[i] <= 1e-6) {
            continue;
        }
        let col = acc[i] / cov[i];
        var a = min(cov[i], 1.0);
        if (first) {
            a = 1.0;
            first = false;
        }
        res = col * a + res * (1.0 - a);
    }
    store(j.out, g.x, g.y, res);
}

// ------------------------------------------------------------------- raw --
// The development of a RAW (see raw.rs). p: [wbR, wbG, wbB, clip, -, mode, 3×3 matrix
// (× gain)]. Mode 0: one quad of a[0], b[0] is this pixel (the quads of level − 1, or a picture
// already demosaiced); 5: full resolution from the quads, each one enlarged to its 2 × 2 pixels.

fn rw_store_f(j: Job, x: u32, y: u32, v: vec4<f32>) {
    let i = (y * TILE + x) * 2u;
    wr(j.out, i, bitcast<u32>(v.x));
    wr(j.out, i + 1u, bitcast<u32>(v.y));
    wr(j.pad2, i, bitcast<u32>(v.z));
    wr(j.pad2, i + 1u, bitcast<u32>(v.w));
}

fn rw_load_f(a: u32, b: u32, x: u32, y: u32) -> vec4<f32> {
    let i = (y * TILE + x) * 2u;
    return vec4<f32>(bitcast<f32>(rd(a, i)), bitcast<f32>(rd(a, i + 1u)), bitcast<f32>(rd(b, i)), bitcast<f32>(rd(b, i + 1u)));
}

fn rw_final(j: Job, rgb: vec3<f32>) -> vec4<f32> {
    let c = max(rgb, vec3<f32>(0.0));
    let r = j.p[6] * c.x + j.p[7] * c.y + j.p[8] * c.z;
    let g = j.p[9] * c.x + j.p[10] * c.y + j.p[11] * c.z;
    let b = j.p[12] * c.x + j.p[13] * c.y + j.p[14] * c.z;
    return vec4<f32>(r, g, b, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn k_raw(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let px = i32(j.tx * TILE + g.x);
    let py = i32(j.ty * TILE + g.y);
    if (px >= i32(j.w) || py >= i32(j.h)) {
        return;
    }
    // the quad (R, G1, G2, B) that is this pixel; enlarged: the one this pixel is in
    var lx = g.x;
    var ly = g.y;
    if (u32(j.p[5] + 0.5) == 5u) {
        lx = u32(px / 2) - (j.tx / 2u) * TILE;
        ly = u32(py / 2) - (j.ty / 2u) * TILE;
    }
    // the quads as float, or a full-resolution picture held as half (b[0] none)
    var q = vec4<f32>(0.0);
    if (j.b[0] == NONE) {
        q = load(j.a[0], lx, ly);
    } else {
        q = rw_load_f(j.a[0], j.b[0], lx, ly);
    }
    var cam = vec3<f32>(q.x * j.p[0], 0.5 * (q.y + q.z) * j.p[1], q.w * j.p[2]);
    if (j.p[3] > 0.5) {
        cam = min(cam, vec3<f32>(1.0));
    }
    store(j.out, g.x, g.y, rw_final(j, cam));
}

// ------------------------------------------------------------------ mask --
// Mask node. a[0]: input, a[1]: mask (half). p[0]: 0 alpha = mask, 1 mask only,
// 2 red overlay on the selection (for viewing).
@compute @workgroup_size(16, 16, 1)
fn k_mask(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    if (j.tx * TILE + g.x >= j.w || j.ty * TILE + g.y >= j.h) {
        return;
    }
    var c = vec4<f32>(0.0);
    if (j.a[0] != NONE) {
        c = load(j.a[0], g.x, g.y);
    }
    // received mask (wand, then shapes) in alpha; then brush strokes; inversion
    var m = 0.0;
    if (j.a[1] != NONE) {
        m = load(j.a[1], g.x, g.y).a;
    }
    if (j.pad3 > 0u) {
        let px = (vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5) * f32(1u << j.level);
        m = apply_strokes(j, px, m);
    }
    if (j.p[2] > 0.5) {
        m = 1.0 - m;
    }
    let mode = u32(j.p[0] + 0.5);
    if (mode == 1u) {
        store(j.out, g.x, g.y, vec4<f32>(m));
        return;
    }
    if (mode == 2u) {
        let red = vec3<f32>(max(dot(c.rgb, vec3<f32>(0.3, 0.6, 0.1)), 0.05) * 0.6 + 0.25, 0.02, 0.02);
        // alpha always carries the selection (the node stays a mask for a Grade, a Merge…),
        // except the viewer preview (p[3]) which shows the whole photo
        store(j.out, g.x, g.y, vec4<f32>(mix(c.rgb, red, 0.55 * m), select(m, c.a, j.p[3] > 0.5)));
        return;
    }
    store(j.out, g.x, g.y, vec4<f32>(c.rgb, m));
}

// ----------------------------------------------------------------- rampp --
// Ramp_P. a[0] image; a[1] / b[1] position pass; p: start (0-2), axis (3-5), shape (6),
// profile (7), midpoint (8), position as float (9), mask only (10); colors 0 and 1 in aux[pad2].
@compute @workgroup_size(16, 16, 1)
fn k_rampp(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    if (j.tx * TILE + g.x >= j.w || j.ty * TILE + g.y >= j.h) {
        return;
    }
    let src = load_or(j.a[0], g.x, g.y, vec4<f32>(0.0));
    if (j.a[1] == NONE) {
        store(j.out, g.x, g.y, src);
        return;
    }
    var pos = vec3<f32>(0.0);
    if (j.p[9] > 0.5) {
        pos = rw_load_f(j.a[1], j.b[1], g.x, g.y).xyz;
    } else {
        pos = load(j.a[1], g.x, g.y).xyz;
    }
    let p0 = vec3<f32>(j.p[0], j.p[1], j.p[2]);
    let d = vec3<f32>(j.p[3], j.p[4], j.p[5]);
    var t = 0.0;
    if (j.p[6] > 0.5) {
        t = length(pos - p0) / max(length(d), 1e-9);
    } else {
        t = dot(pos - p0, d) / max(dot(d, d), 1e-12);
    }
    let v = ramp_profile(t, j.p[8], u32(j.p[7] + 0.5));
    if (j.p[10] > 0.5) {
        store(j.out, g.x, g.y, vec4<f32>(v));
        return;
    }
    let o = j.pad2;
    let c0 = vec4<f32>(bitcast<f32>(aux[o]), bitcast<f32>(aux[o + 1u]), bitcast<f32>(aux[o + 2u]), bitcast<f32>(aux[o + 3u]));
    let c1 = vec4<f32>(bitcast<f32>(aux[o + 4u]), bitcast<f32>(aux[o + 5u]), bitcast<f32>(aux[o + 6u]), bitcast<f32>(aux[o + 7u]));
    let c = mix(c0, c1, v);
    store(j.out, g.x, g.y, vec4<f32>(c.rgb * c.a + src.rgb * (1.0 - c.a), c.a + src.a * (1.0 - c.a)));
}

// Selected channel of a mask (half or float layer, p[1]) → (v, v, v, v); p[0]: 0-3 layer
// channel, 4 luminance (Rec.709).
@compute @workgroup_size(16, 16, 1)
fn k_chan_mask(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    var c = vec4<f32>(0.0);
    if (j.a[0] != NONE) {
        if (j.p[1] > 0.5) {
            let i = (g.y * TILE + g.x) * 2u;
            c = vec4<f32>(bitcast<f32>(rd(j.a[0], i)), bitcast<f32>(rd(j.a[0], i + 1u)),
                          bitcast<f32>(rd(j.a[1], i)), bitcast<f32>(rd(j.a[1], i + 1u)));
        } else {
            c = load(j.a[0], g.x, g.y);
        }
    }
    let k = u32(j.p[0] + 0.5);
    var v = c.a;
    if (k == 0u) {
        v = c.r;
    } else if (k == 1u) {
        v = c.g;
    } else if (k == 2u) {
        v = c.b;
    } else if (k == 4u) {
        v = dot(c.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    }
    store(j.out, g.x, g.y, vec4<f32>(v, v, v, v));
}

// HardShuffle (classic Shuffle): each output channel takes a channel from in1 (a[0..1]) or
// from in2 (b[0..1]), or 0 / 1. p[0] / p[1]: in1 / in2 as float (slot pair); p[2]: float
// output (out + pad2); p[4..8]: codes 0-3 in1, 4-7 in2, -1 black, -2 white. Exact copy.
fn hs_in(s0: u32, s1: u32, f: f32, x: u32, y: u32) -> vec4<f32> {
    if (s0 == NONE) {
        return vec4<f32>(0.0);
    }
    if (f > 0.5) {
        return rw_load_f(s0, s1, x, y);
    }
    return load(s0, x, y);
}

fn hs_pick(code: i32, i1: vec4<f32>, i2: vec4<f32>) -> f32 {
    switch code {
        case 0: { return i1.x; }
        case 1: { return i1.y; }
        case 2: { return i1.z; }
        case 3: { return i1.w; }
        case 4: { return i2.x; }
        case 5: { return i2.y; }
        case 6: { return i2.z; }
        case 7: { return i2.w; }
        case -2: { return 1.0; }
        default: { return 0.0; }
    }
}

@compute @workgroup_size(16, 16, 1)
fn k_hshuffle(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let i1 = hs_in(j.a[0], j.a[1], j.p[0], g.x, g.y);
    let i2 = hs_in(j.b[0], j.b[1], j.p[1], g.x, g.y);
    let o = vec4<f32>(
        hs_pick(i32(round(j.p[4])), i1, i2),
        hs_pick(i32(round(j.p[5])), i1, i2),
        hs_pick(i32(round(j.p[6])), i1, i2),
        hs_pick(i32(round(j.p[7])), i1, i2),
    );
    if (j.p[2] > 0.5) {
        rw_store_f(j, g.x, g.y, o);
    } else {
        store(j.out, g.x, g.y, o);
    }
}

// Chromatic (GearChromatic): a[0] input, a[1..3] shifted R, G, B branches; rgb taken per
// channel, alpha from the R branch; Rec.709 Saturation (p[1]); p[0] Enable; blended with
// the input by mix (p[2]) × mask (b[0], inverted if p[3]).
@compute @workgroup_size(16, 16, 1)
fn k_chromatic(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = load_or(j.a[0], g.x, g.y, vec4<f32>(0.0));
    var s = o;
    if (j.p[0] > 0.5) {
        let r = load_or(j.a[1], g.x, g.y, vec4<f32>(0.0));
        let gg = load_or(j.a[2], g.x, g.y, vec4<f32>(0.0));
        let b = load_or(j.a[3], g.x, g.y, vec4<f32>(0.0));
        s = vec4<f32>(r.r, gg.g, b.b, r.a);
        s = vec4<f32>(op_saturation(s.rgb, j.p[1], vec3<f32>(0.2126, 0.7152, 0.0722)), s.a);
    }
    let m = clamp(j.p[2], 0.0, 1.0) * mask_at(j.b[0], g.x, g.y, j.p[3]);
    store(j.out, g.x, g.y, mix(o, s, m));
}


// -------------------------------------------------------- procedural grain --
// Digital Film grain computed tile by tile (dfilm::grain::gpu_grain): sum of
// "white noise × Gaussian" terms. White noise comes from a hash (seed, flow, level, x, y):
// same value wherever it is computed. aux from pad2: pad0 terms × 6 words (flow, σ, radius |
// lattice step << 16, weight r, g, b); pad1 seed. A step q > 1: the noise drawn every q pixels
// (on the lattice's nodes), σ in steps, the pixel between nodes. Output: noise r, g, b (a = 1),
// like the CPU noise tiles.
fn gr_hash(x: u32) -> u32 {
    var v = x;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}

fn gr_white(key: u32, x: i32, y: i32) -> f32 {
    let h1 = gr_hash(key ^ gr_hash(bitcast<u32>(x) ^ gr_hash(bitcast<u32>(y) ^ 0x85ebca6bu)));
    let h2 = gr_hash(h1 ^ 0x68e31da4u);
    let u1 = (f32(h1 >> 8u) + 0.5) / 16777216.0;
    let u2 = f32(h2 >> 8u) / 16777216.0;
    return sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
}

@compute @workgroup_size(16, 16, 1)
fn k_grain(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let x = i32(j.tx * TILE + g.x);
    let y = i32(j.ty * TILE + g.y);
    var acc = vec3<f32>(0.0);
    for (var t = 0u; t < j.pad0; t = t + 1u) {
        let base = j.pad2 + t * 6u;
        let key = gr_hash(j.pad1 ^ gr_hash(aux[base] + 64u * j.level + 0x9e3779b9u));
        let s = bitcast<f32>(aux[base + 1u]);
        let r = i32(aux[base + 2u] & 0xffffu);
        let q = aux[base + 2u] >> 16u;
        let wgt = vec3<f32>(bitcast<f32>(aux[base + 3u]), bitcast<f32>(aux[base + 4u]), bitcast<f32>(aux[base + 5u]));
        var v = 0.0;
        if (q > 1u) {
            // on the lattice: the pixel's centre in steps, its nodes from r before to r + 1 after
            let k2 = -0.5 / (s * s);
            let ux = (f32(x) + 0.5) / f32(q) - 0.5;
            let uy = (f32(y) + 0.5) / f32(q) - 0.5;
            let cx = i32(floor(ux));
            let cy = i32(floor(uy));
            let fx = ux - f32(cx);
            let fy = uy - f32(cy);
            var nx = 0.0;
            var ny = 0.0;
            for (var d = -r; d <= r + 1; d = d + 1) {
                nx = nx + exp(k2 * (f32(d) - fx) * (f32(d) - fx));
                ny = ny + exp(k2 * (f32(d) - fy) * (f32(d) - fy));
            }
            for (var dy = -r; dy <= r + 1; dy = dy + 1) {
                let gy = exp(k2 * (f32(dy) - fy) * (f32(dy) - fy));
                var row = 0.0;
                for (var dx = -r; dx <= r + 1; dx = dx + 1) {
                    row = row + exp(k2 * (f32(dx) - fx) * (f32(dx) - fx)) * gr_white(key, cx + dx, cy + dy);
                }
                v = v + gy * row;
            }
            v = v / (nx * ny);
        } else if (r == 0) {
            v = gr_white(key, x, y);
        } else {
            // normalized sampled Gaussian (like getGaussianKernel), separable window
            let k2 = -0.5 / (s * s);
            var norm = 0.0;
            for (var d = -r; d <= r; d = d + 1) {
                norm = norm + exp(k2 * f32(d * d));
            }
            for (var dy = -r; dy <= r; dy = dy + 1) {
                let gy = exp(k2 * f32(dy * dy));
                var row = 0.0;
                for (var dx = -r; dx <= r; dx = dx + 1) {
                    row = row + exp(k2 * f32(dx * dx)) * gr_white(key, x + dx, y + dy);
                }
                v = v + gy * row;
            }
            v = v / (norm * norm);
        }
        acc = acc + wgt * v;
    }
    store(j.out, g.x, g.y, vec4<f32>(acc, 1.0));
}

// ---------------------------------------------------------- hueshift --
// HueShift: 3 × 3 matrix (row-major, p[0..8], computed on the CPU), p[9] mix, p[10]
// invert mask, p[11] unpremult, p[12..14] r, g, b channels modified. b[4] = mask. Alpha untouched.
@compute @workgroup_size(16, 16, 1)
fn k_hueshift(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load(j.a[4], g.x, g.y);
    let unpremult = j.p[11] > 0.5 && src.a > 0.0;
    var x = src.rgb;
    if (unpremult) {
        x = x / src.a;
    }
    var v = vec3<f32>(
        j.p[0] * x.r + j.p[1] * x.g + j.p[2] * x.b,
        j.p[3] * x.r + j.p[4] * x.g + j.p[5] * x.b,
        j.p[6] * x.r + j.p[7] * x.g + j.p[8] * x.b,
    );
    v = select(x, v, vec3<f32>(j.p[12], j.p[13], j.p[14]) > vec3<f32>(0.5));
    if (unpremult) {
        v = v * src.a;
    }
    let m = clamp(j.p[9], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[10]);
    store(j.out, g.x, g.y, vec4<f32>(mix(src.rgb, v, vec3<f32>(m)), src.a));
}


// ------------------------------------------------------------- noise --
// Noise node. aux from pad2: [0] (unused), [1] seed, then as f32: [2] octaves,
// [3] lacunarity, [4] gain, [5] absolute, [6] scale (px), [7..9] relative scale x y z,
// [10..11] offset, [12..13] cos / sin of the rotation, [14] z, [15] low clip, [16] high clip,
// [17] brightness, [18] contrast, [19] detail falloff, [20..23] color 1,
// [24..27] color 2, [28] mix, [29] invert mask, [30..31] image center.
// Type recipe (NoiseParams::words) from [32]: [32] family (u32), [33] frequency,
// [34] forced octaves (< 0: the setting's), [35] forced gain (< 0: setting),
// [36] forced lacunarity (< 0: setting), [37] raw output (measurements), [38..70] raw values
// at quantiles 0, 1/32 … 1 (never decreasing), [71..103] the type's greys at the same quantiles
// (noise_recipes.rs, `Curve`).
// Coordinates in full-resolution image pixels: the pattern is the same at every zoom.
// pcg3d of Jarzynski and Olano, "Hash Functions for GPU Rendering" (JCGT 2020)
fn nz_pcg3(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x = v.x + v.y * v.z;
    v.y = v.y + v.z * v.x;
    v.z = v.z + v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x = v.x + v.y * v.z;
    v.y = v.y + v.z * v.x;
    v.z = v.z + v.x * v.y;
    return v;
}

// three numbers in [0, 1) for an integer cell
fn nz_rand3(c: vec3<i32>, seed: u32) -> vec3<f32> {
    let h = nz_pcg3(bitcast<vec3<u32>>(c) ^ vec3<u32>(seed, seed * 0x9E3779B9u + 0x7F4A7C15u, seed * 0x85EBCA6Bu + 0xC2B2AE35u));
    return vec3<f32>(h >> vec3<u32>(8u)) / 16777216.0;
}

// gradient noise (improved Perlin, quintic smoothing), roughly [−1, 1]
fn nz_grad(p: vec3<f32>, seed: u32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = p - floor(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var c: array<f32, 8>;
    for (var k = 0; k < 8; k = k + 1) {
        let o = vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        let g = normalize(nz_rand3(i + o, seed) * 2.0 - 1.0 + vec3<f32>(1e-6));
        c[k] = dot(g, f - vec3<f32>(o));
    }
    let x0 = mix(c[0], c[1], u.x);
    let x1 = mix(c[2], c[3], u.x);
    let x2 = mix(c[4], c[5], u.x);
    let x3 = mix(c[6], c[7], u.x);
    return mix(mix(x0, x1, u.y), mix(x2, x3, u.y), u.z) * 1.6;
}

// cellular (one point per cell): F1, F2, random value of the nearest cell
fn nz_cell(p: vec3<f32>, seed: u32) -> vec3<f32> {
    let i = vec3<i32>(floor(p));
    var f1 = 1e9;
    var f2 = 1e9;
    var id = 0.0;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let c = i + vec3<i32>(dx, dy, dz);
                let r = nz_rand3(c, seed);
                let d = length(vec3<f32>(c) + r - p);
                if (d < f1) {
                    f2 = f1;
                    f1 = d;
                    id = nz_rand3(c, seed ^ 0x51ED27u).x;
                } else if (d < f2) {
                    f2 = d;
                }
            }
        }
    }
    return vec3<f32>(f1, f2, id);
}

// sparse convolution: two impulses per cell, kernel (1 − r²)³
fn nz_sparse(p: vec3<f32>, seed: u32) -> f32 {
    let i = vec3<i32>(floor(p));
    var acc = 0.0;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let c = i + vec3<i32>(dx, dy, dz);
                for (var k = 0u; k < 2u; k = k + 1u) {
                    let r = nz_rand3(c, seed + k * 0x632BE5ABu);
                    let wgt = nz_rand3(c, seed + k * 0x632BE5ABu + 0x1234567u).x * 2.0 - 1.0;
                    let d2 = dot(vec3<f32>(c) + r - p, vec3<f32>(c) + r - p);
                    if (d2 < 1.0) {
                        let q = 1.0 - d2;
                        acc = acc + wgt * q * q * q;
                    }
                }
            }
        }
    }
    return acc * 0.9;
}

fn nz_warp(p: vec3<f32>, seed: u32, k: f32) -> vec3<f32> {
    return p + k * vec3<f32>(nz_grad(p + vec3<f32>(5.2, 1.3, 7.1), seed), nz_grad(p + vec3<f32>(1.7, 9.2, 3.4), seed), 0.0);
}

// base family of one octave
fn nz_base(fam: u32, p: vec3<f32>, seed: u32) -> f32 {
    switch fam {
        case 0u: {
            return 0.5 + 0.5 * nz_grad(p, seed);
        }
        case 1u: {
            return abs(nz_grad(p, seed));
        }
        case 2u: {
            return abs(nz_grad(nz_warp(p, seed, 1.2), seed));
        }
        case 3u: {
            let g = nz_grad(p, seed);
            return g * g;
        }
        case 4u: {
            let q = p + vec3<f32>(nz_grad(p + vec3<f32>(3.1, 7.7, 1.9), seed), nz_grad(p + vec3<f32>(8.3, 2.8, 5.5), seed), nz_grad(p + vec3<f32>(4.4, 6.1, 9.6), seed));
            return 0.5 + 0.5 * nz_grad(q, seed);
        }
        case 5u: {
            let r = 1.0 - abs(nz_grad(p, seed));
            return r * r;
        }
        case 6u: {
            return nz_cell(p, seed).x;
        }
        case 7u: {
            return nz_cell(p, seed).y;
        }
        case 8u: {
            let c = nz_cell(p, seed);
            return c.y - c.x;
        }
        case 9u: {
            return nz_cell(p, seed).z;
        }
        case 10u: {
            let c = nz_cell(p, seed);
            return c.z * smoothstep(0.0, 0.08, c.y - c.x);
        }
        case 11u: {
            return nz_cell(nz_warp(p, seed, 0.8), seed).x;
        }
        case 12u: {
            return nz_rand3(vec3<i32>(floor(p)), seed).x;
        }
        case 13u: {
            return 0.5 + 0.5 * nz_sparse(p, seed);
        }
        case 14u: {
            // marble: sine along x, distorted by the noise
            return 0.5 + 0.5 * sin(6.2831853 * p.x + 4.0 * nz_grad(p, seed));
        }
        case 15u: {
            // product of two independent noises
            return 0.5 + 0.5 * nz_grad(p, seed) * nz_grad(p + vec3<f32>(11.3, 4.7, 2.9), seed ^ 0xA5A5u);
        }
        case 16u: {
            // folds: crossed ridges of two noises
            return abs(nz_grad(p, seed)) + abs(nz_grad(p * 1.7 + vec3<f32>(3.3, 8.1, 1.4), seed ^ 0x3C3Cu));
        }
        case 17u: {
            // craters: round dips around the cell points
            let f1 = nz_cell(p, seed).x;
            return f1 * f1;
        }
        case 18u: {
            // rings around the cell points
            return 0.5 + 0.5 * sin(12.566 * nz_cell(p, seed).x);
        }
        case 19u: {
            // bumps: product F1 · F2
            let c = nz_cell(p, seed);
            return c.x * c.y;
        }
        case 20u: {
            // flames: turbulence stretched upward
            return abs(nz_grad(vec3<f32>(p.x, p.y * 0.35, p.z), seed));
        }
        default: {
            return 0.5;
        }
    }
}

// mean of nz_base per family (measured), so that octaves dropped when zoomed out don't
// change the brightness
const NZ_MEAN: array<f32, 21> = array<f32, 21>(0.4985, 0.2857, 0.3034, 0.1167, 0.5043, 0.5453, 0.5044, 0.7140, 0.2096, 0.5017, 0.4319, 0.5002, 0.5034, 0.4453, 0.4995, 0.4959, 0.5169, 0.2831, 0.5104, 0.3714, 0.2711);
// deviation of nz_base per family (measured): variation of the octaves dropped when zoomed out
const NZ_STD: array<f32, 21> = array<f32, 21>(0.1708, 0.1873, 0.1966, 0.1280, 0.1574, 0.2555, 0.1694, 0.1431, 0.1633, 0.2720, 0.2845, 0.1739, 0.3135, 0.1881, 0.3546, 0.0512, 0.2489, 0.1757, 0.3541, 0.1736, 0.1707);

// 5 Gauss-Hermite points for a standard normal distribution
const NZ_GH_X: array<f32, 5> = array<f32, 5>(-2.856970, -1.355626, 0.0, 1.355626, 2.856970);
const NZ_GH_W: array<f32, 5> = array<f32, 5>(0.011257, 0.222076, 0.533333, 0.222076, 0.011257);

// the type's distribution curve (recipe in aux from r): quantile of the raw value
// (r + 6: 33 values, never decreasing) → the type's grey at the same quantile (r + 39)
fn nz_curve(r: u32, v: f32) -> f32 {
    let qa = r + 6u;
    let qb = r + 39u;
    var u = 0.0;
    if (v <= bitcast<f32>(aux[qa])) {
        u = 0.0;
    } else if (v >= bitcast<f32>(aux[qa + 32u])) {
        u = 32.0;
    } else {
        var a0 = 0u;
        var a1 = 32u;
        for (var it = 0; it < 6; it = it + 1) {
            let mid = (a0 + a1) / 2u;
            if (bitcast<f32>(aux[qa + mid]) <= v) {
                a0 = mid;
            } else {
                a1 = mid;
            }
        }
        let x0 = bitcast<f32>(aux[qa + a0]);
        let x1 = bitcast<f32>(aux[qa + a1]);
        u = f32(a0) + clamp((v - x0) / max(x1 - x0, 1e-9), 0.0, 1.0);
    }
    let k0 = min(u32(floor(u)), 32u);
    let k1 = min(k0 + 1u, 32u);
    return mix(bitcast<f32>(aux[qb + k0]), bitcast<f32>(aux[qb + k1]), u - f32(k0));
}

@compute @workgroup_size(16, 16, 1)
fn k_noise(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let seed = nz_pcg3(vec3<u32>(aux[o + 1u], 0x2545F491u, 0x9E3779B9u)).x;
    let fa = o + 2u;
    let octaves_u = bitcast<f32>(aux[fa]);
    let lac_u = bitcast<f32>(aux[fa + 1u]);
    let gain_u = bitcast<f32>(aux[fa + 2u]);
    let absolute = bitcast<f32>(aux[fa + 3u]) > 0.5;
    let scale = bitcast<f32>(aux[fa + 4u]);
    let rel = vec3<f32>(bitcast<f32>(aux[fa + 5u]), bitcast<f32>(aux[fa + 6u]), bitcast<f32>(aux[fa + 7u]));
    let off = vec2<f32>(bitcast<f32>(aux[fa + 8u]), bitcast<f32>(aux[fa + 9u]));
    let cs = vec2<f32>(bitcast<f32>(aux[fa + 10u]), bitcast<f32>(aux[fa + 11u]));
    let z = bitcast<f32>(aux[fa + 12u]);
    let lo = bitcast<f32>(aux[fa + 13u]);
    let hi = bitcast<f32>(aux[fa + 14u]);
    let bright = bitcast<f32>(aux[fa + 15u]);
    let contrast = bitcast<f32>(aux[fa + 16u]);
    let detail = bitcast<f32>(aux[fa + 17u]);
    let c1 = vec4<f32>(bitcast<f32>(aux[fa + 18u]), bitcast<f32>(aux[fa + 19u]), bitcast<f32>(aux[fa + 20u]), bitcast<f32>(aux[fa + 21u]));
    let c2 = vec4<f32>(bitcast<f32>(aux[fa + 22u]), bitcast<f32>(aux[fa + 23u]), bitcast<f32>(aux[fa + 24u]), bitcast<f32>(aux[fa + 25u]));
    let mixv = bitcast<f32>(aux[fa + 26u]);
    let minv = bitcast<f32>(aux[fa + 27u]);
    let ctr = vec2<f32>(bitcast<f32>(aux[fa + 28u]), bitcast<f32>(aux[fa + 29u]));
    // recipe
    let r = o + 32u;
    let fam = aux[r];
    let rfreq = bitcast<f32>(aux[r + 1u]);
    let o_fix = bitcast<f32>(aux[r + 2u]);
    let g_fix = bitcast<f32>(aux[r + 3u]);
    let l_fix = bitcast<f32>(aux[r + 4u]);
    let raw_out = bitcast<f32>(aux[r + 5u]) > 0.5;
    let octaves = select(octaves_u, o_fix, o_fix >= 0.0);
    let gain = select(gain_u, g_fix, g_fix >= 0.0);
    let lac = select(lac_u, l_fix, l_fix >= 0.0);

    let pix = f32(1u << j.level);
    let px = (vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5) * pix;
    let d = px - ctr - off;
    let q = vec2<f32>(cs.x * d.x + cs.y * d.y, -cs.y * d.x + cs.x * d.y) + ctr;
    let p0 = vec3<f32>(q.x / (scale * rel.x), q.y / (scale * rel.y), z / rel.z) * rfreq;
    // size of a displayed pixel, in noise units: finer octaves fade out
    let fp = pix / (scale * min(rel.x, rel.y)) * rfreq * detail;

    var v = 0.5;
    if (fam == 99u) {
        // random per full-resolution image pixel; when zoomed out, the mean of 4^level
        // pixels (same mean, deviation reduced accordingly)
        let fpx = vec3<i32>(vec2<i32>(floor(px / pix)), i32(floor(z * 1000.0)));
        v = 0.5 + (nz_rand3(fpx, seed).x - 0.5) / pix;
    } else {
        let m = NZ_MEAN[min(fam, 20u)];
        let sd = NZ_STD[min(fam, 20u)];
        let n_oct = max(octaves, 1.0);
        var acc = 0.0;
        var norm = 0.0;
        var var_d = 0.0;
        var amp = 1.0;
        var freq = 1.0;
        for (var i = 0u; f32(i) < n_oct && i < 20u; i = i + 1u) {
            let a = amp * min(n_oct - f32(i), 1.0);
            norm = norm + a;
            let att = clamp(2.0 - 4.0 * freq * fp, 0.0, 1.0);
            var_d = var_d + (a * (1.0 - att)) * (a * (1.0 - att));
            if (att > 0.0) {
                let b = nz_base(fam, p0 * freq + vec3<f32>(f32(i) * 17.31, f32(i) * 9.73, f32(i) * 5.17), seed + i * 0x3C6EF372u);
                acc = acc + a * att * (b - m);
            }
            amp = amp * gain;
            freq = freq * lac;
        }
        v = m + acc / max(norm, 1e-6);
        // variation of the dropped octaves (zoomed out): the curve is averaged over it (5
        // Gauss-Hermite points) so brightness stays that of full resolution
        // (0.72: kept octaves also vary within a displayed pixel; measured, noise_check)
        let sig = 0.72 * sqrt(var_d) / max(norm, 1e-6) * sd;
        if (!raw_out) {
            var accv = 0.0;
            for (var h = 0; h < 5; h = h + 1) {
                accv = accv + NZ_GH_W[h] * nz_curve(r, v + sig * NZ_GH_X[h]);
            }
            v = accv;
        }
    }
    if (raw_out) {
        store(j.out, g.x, g.y, vec4<f32>(v, v, v, 1.0));
        return;
    }
    if (absolute) {
        v = abs(2.0 * v - 1.0);
    }
    v = clamp((v - lo) / max(hi - lo, 1e-5), 0.0, 1.0);
    v = (v + bright - 0.5) * (1.0 + contrast) + 0.5;
    v = clamp(v, 0.0, 1.0);
    let col = mix(c1, c2, v);
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let mk = clamp(mixv, 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, minv);
    store(j.out, g.x, g.y, mix(src, col, vec4<f32>(mk)));
}


// ---------------------------------------------------------- gridwarp --
// GridWarp (gridwarp.rs). aux from pad2: 16-word header ([0] filter, [1] layers,
// [2] background present, [3] background mix, [4] morph mix, [5] mix, [6] invert mask, then per layer:
// triangles start, tile table start, w, h — positions relative to the block);
// triangles: 12 f32 (3 destination vertices then 3 source ones, level pixels); per tile and per
// layer, a[2l] = start of its triangle list (relative), a[2l + 1] = their count.
// a[4] = undistorted input, a[5] = background, b[4] = mask.
struct GwHit {
    hit: bool,
    c: vec4<f32>,
}

fn gw_f(i: u32) -> f32 {
    return bitcast<f32>(aux[i]);
}

// filtered read (Transform filters), black outside the image
fn gw_sample(tab: u32, w: u32, h: u32, f: u32, p: vec2<f32>) -> vec4<f32> {
    if (f == 0u) {
        return wp_texel(tab, w, h, i32(floor(p.x)), i32(floor(p.y)), false);
    }
    let r = wp_radius(f);
    let x0 = i32(floor(p.x - 0.5 - r)) + 1;
    let x1 = i32(floor(p.x - 0.5 + r));
    let y0 = i32(floor(p.y - 0.5 - r)) + 1;
    let y1 = i32(floor(p.y - 0.5 + r));
    var acc = vec4<f32>(0.0);
    var ws = 0.0;
    for (var yy = y0; yy <= y1; yy = yy + 1) {
        let wy = wp_kernel(f, f32(yy) + 0.5 - p.y);
        if (wy == 0.0) {
            continue;
        }
        for (var xx = x0; xx <= x1; xx = xx + 1) {
            let wx = wp_kernel(f, f32(xx) + 0.5 - p.x);
            if (wx == 0.0) {
                continue;
            }
            ws = ws + wx * wy;
            if (xx >= 0 && yy >= 0 && xx < i32(w) && yy < i32(h)) {
                acc = acc + wx * wy * wp_texel(tab, w, h, xx, yy, false);
            }
        }
    }
    return select(acc, acc / ws, ws != 0.0);
}

// one layer: the last triangle containing the pixel gives the source point
fn gw_layer(o: u32, l: u32, bin: u32, count: u32, p: vec2<f32>, f: u32) -> GwHit {
    var r = GwHit(false, vec4<f32>(0.0));
    let tris = o + aux[o + 7u + 4u * l];
    let tab = o + aux[o + 8u + 4u * l];
    let w = aux[o + 9u + 4u * l];
    let h = aux[o + 10u + 4u * l];
    var src = vec2<f32>(0.0);
    for (var k = 0u; k < count; k = k + 1u) {
        let t = tris + aux[o + bin + k] * 12u;
        let a = vec2<f32>(gw_f(t), gw_f(t + 1u));
        let v0 = vec2<f32>(gw_f(t + 2u), gw_f(t + 3u)) - a;
        let v1 = vec2<f32>(gw_f(t + 4u), gw_f(t + 5u)) - a;
        let den = v0.x * v1.y - v0.y * v1.x;
        if (abs(den) < 1e-12) {
            continue;
        }
        let q = p - a;
        let l1 = (q.x * v1.y - q.y * v1.x) / den;
        let l2 = (v0.x * q.y - v0.y * q.x) / den;
        if (l1 >= -1e-6 && l2 >= -1e-6 && l1 + l2 <= 1.0 + 1e-6) {
            let o0 = vec2<f32>(gw_f(t + 6u), gw_f(t + 7u));
            let o1 = vec2<f32>(gw_f(t + 8u), gw_f(t + 9u));
            let o2 = vec2<f32>(gw_f(t + 10u), gw_f(t + 11u));
            src = o0 + l1 * (o1 - o0) + l2 * (o2 - o0);
            r.hit = true;
        }
    }
    if (r.hit) {
        r.c = gw_sample(tab, w, h, f, src);
    }
    return r;
}

@compute @workgroup_size(16, 16, 1)
fn k_gridwarp(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let f = aux[o];
    let nl = aux[o + 1u];
    let bgmix = clamp(gw_f(o + 3u), 0.0, 1.0);
    let mm = clamp(gw_f(o + 4u), 0.0, 1.0);
    let mixv = clamp(gw_f(o + 5u), 0.0, 1.0);
    let minv = f32(aux[o + 6u]);
    let p = vec2<f32>(f32(j.tx * TILE + g.x) + 0.5, f32(j.ty * TILE + g.y) + 0.5);
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    var bg = vec4<f32>(0.0);
    if (aux[o + 2u] == 1u) {
        bg = load_or(j.a[5], g.x, g.y, vec4<f32>(0.0));
    }
    var res = bg;
    if (nl == 1u) {
        let a = gw_layer(o, 0u, j.a[0], j.a[1], p, f);
        if (a.hit) {
            res = mix(a.c, bg, bgmix);
        }
    } else if (nl == 2u) {
        // morph: both images brought onto the intermediate grid, blended
        let a = gw_layer(o, 0u, j.a[0], j.a[1], p, f);
        let b = gw_layer(o, 1u, j.a[2], j.a[3], p, f);
        if (a.hit || b.hit) {
            var c = a.c;
            if (a.hit && b.hit) {
                c = mix(a.c, b.c, mm);
            } else if (b.hit) {
                c = b.c;
            }
            res = mix(c, bg, bgmix);
        }
    }
    let m = mixv * mask_at(j.b[4], g.x, g.y, minv);
    store(j.out, g.x, g.y, mix(src, res, vec4<f32>(m)));
}


// -------------------------------------------------------- chromakey --
// ChromaKeyer (chromakey.rs, reference ChromaKeyParams::pixel). aux from pad2: f32
// [0..2] screen, [3] gain, [4..6] key weights (divided by the alpha bias), [7] chroma gain,
// [8..10] despill weights, [11] white point, [12..14] replacement color, [15] amount,
// [16] black point; u32 [17] inside mask (source alpha), [18] replacement, [19] add-in,
// [20] premultiply, [21] view, [22] plate connected, [23] inside mask connected,
// [24] exclusion connected, [25] invert inside, [26] invert exclusion.
// a[4] source, a[5] plate, a[6] inside mask, a[7] exclusion.
fn ck_f(i: u32) -> f32 {
    return bitcast<f32>(aux[i]);
}

// S-curve of the white / black points (chromakey.rs, `curve`).
fn ck_curve(x: f32) -> f32 {
    return 0.5 + 0.51 * tanh(4.75 * (clamp(x, 0.0, 1.0) - 0.5));
}

fn ck_max3(v: vec3<f32>) -> f32 {
    return max(v.x, max(v.y, v.z));
}

@compute @workgroup_size(16, 16, 1)
fn k_chromakey(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let src = load(j.a[4], g.x, g.y);
    let c = src.rgb;
    var s = vec3<f32>(ck_f(o), ck_f(o + 1u), ck_f(o + 2u));
    if (aux[o + 22u] == 1u) {
        s = load_or(j.a[5], g.x, g.y, vec4<f32>(s, 1.0)).rgb;
    }
    let gain = ck_f(o + 3u);
    let m = 0.333 * (s.x + s.y + s.z);
    let sg = vec3<f32>(m) + (s - vec3<f32>(m)) / gain;
    let wa = vec3<f32>(ck_f(o + 4u), ck_f(o + 5u), ck_f(o + 6u));
    let wd = vec3<f32>(ck_f(o + 8u), ck_f(o + 9u), ck_f(o + 10u));
    let da = dot(wa, sg);
    let dd = dot(wd, sg);
    let ka = select(max(gain * dot(wa, c) / da, 0.0), 0.0, abs(da) < 1e-12);
    let kd = select(max(gain * dot(wd, c) / dd, 0.0), 0.0, abs(dd) < 1e-12);
    let f = max(c - kd * s, vec3<f32>(0.0));
    let sc = c.x + c.y + c.z;
    let ss = s.x + s.y + s.z;
    var e = 0.0;
    if (sc > 1e-12 && ss > 1e-12) {
        e = 0.666 * ck_max3(abs(c / sc - s / ss));
    }
    let k2 = max(ka - ck_f(o + 7u) * e, 0.0);
    var a0 = clamp(max(1.0 - k2, ck_max3(max(c - k2 * s, vec3<f32>(0.0)))), 0.0, 1.0);
    if (aux[o + 17u] == 1u) {
        a0 = 1.0 - (1.0 - a0) * (1.0 - clamp(src.a, 0.0, 1.0));
    }
    var ins = 0.0;
    if (aux[o + 23u] == 1u) {
        ins = clamp(load_or(j.a[6], g.x, g.y, vec4<f32>(0.0)).a, 0.0, 1.0);
        if (aux[o + 25u] == 1u) {
            ins = 1.0 - ins;
        }
        a0 = 1.0 - (1.0 - a0) * (1.0 - ins);
    }
    let wp = ck_f(o + 11u);
    let bp = ck_f(o + 16u);
    var a = a0;
    if (wp < 1.0 || bp > 0.0) {
        let x = (a0 - bp) / max(wp - bp, 1e-6);
        if (x <= 0.0) {
            a = 0.0;
        } else if (x >= 1.0) {
            a = 1.0;
        } else {
            a = clamp(a0 - bp + (1.0 - wp + bp) * ck_curve(x), 0.0, 1.0);
        }
    }
    var gb = 0.0;
    if (aux[o + 24u] == 1u) {
        gb = clamp(load_or(j.a[7], g.x, g.y, vec4<f32>(0.0)).a, 0.0, 1.0);
        if (aux[o + 26u] == 1u) {
            gb = 1.0 - gb;
        }
    }
    a = a * (1.0 - gb);
    let view = aux[o + 21u];
    if (view == 1u) {
        store(j.out, g.x, g.y, vec4<f32>(c, a));
        return;
    }
    if (view == 2u) {
        store(j.out, g.x, g.y, vec4<f32>(a));
        return;
    }
    if (view == 3u) {
        // status: black transparent, white opaque, gray partial; blue = inside mask,
        // red = exclusion
        var st = vec3<f32>(0.5);
        if (a <= 0.002) {
            st = vec3<f32>(0.0);
        } else if (a >= 0.998) {
            st = vec3<f32>(1.0);
        }
        if (ins > 0.002) {
            st = mix(st, vec3<f32>(0.15, 0.35, 1.0), 0.6 * ins);
        }
        if (gb > 0.002) {
            st = mix(st, vec3<f32>(0.6, 0.05, 0.05), gb);
        }
        store(j.out, g.x, g.y, vec4<f32>(st, 1.0));
        return;
    }
    var outc = f;
    let rep = aux[o + 18u];
    if (rep > 0u) {
        let t = 1.0 - abs(1.0 - 2.0 * a);
        var u = 1.0 - sqrt(max(1.0 - t, 0.0));
        if (rep == 1u) {
            u = 1.0 - (1.0 - t) * (1.0 - t);
        } else if (rep == 2u) {
            u = t;
        }
        if (aux[o + 19u] == 1u) {
            u = u + (1.0 - u) * max(a - a0, 0.0);
        }
        outc = outc + ck_f(o + 15u) * u * vec3<f32>(ck_f(o + 12u), ck_f(o + 13u), ck_f(o + 14u));
    }
    if (aux[o + 20u] == 1u) {
        outc = outc * a;
    }
    store(j.out, g.x, g.y, vec4<f32>(outc, a));
}

// ------------------------------------------------------------- grid --
// Grid (grid.rs, reference GridParams). aux from pad2: f32 [0..1] number, [2..3] size,
// [4..5] translate, [6] opacity, [7] mix, [8..11] color, [12..15] color 0, [16..19] p0 p1,
// [20..22] step, [23..25] origin, [26..27] cos / sin of the rotation, [28] line width,
// [29] major line factor, [30..31] full-resolution image; u32 [32] output,
// [33] premult, [34] replace, [35] invert, [36] gradient, [37] invert mask, [38] source (1 = P),
// [39] plane, [40] line width in pixels, [41] major line every N, [42] P as float,
// [43] P present. a[4] input, b[4] mask, a[5] / b[5] P pass.
fn gr_f(i: u32) -> f32 {
    return bitcast<f32>(aux[i]);
}

fn gr_axis(x0: f32, x1: f32, n: f32, size_in: f32, t: f32, len: f32) -> f32 {
    let size = max(size_in, 0.0);
    let s = max((len - size) / max(n, 1e-4), 1e-4);
    let k0 = floor((x0 - size - t) / s);
    let k1 = floor((x1 - t) / s);
    let w = max(x1 - x0, 1e-6);
    if (k1 - k0 > 64.0) {
        return min(size / s, 1.0);
    }
    var c = 0.0;
    var k = k0;
    // at most 65 lines (k1 - k0 <= 64). The count is what ends the loop: far from the origin
    // k + 1.0 is k again (a float past 2^24 has no room for 1), and a NaN is never > k1
    for (var i = 0; i < 66; i++) {
        if (!(k <= k1)) {
            break;
        }
        let st = t + k * s;
        c = c + max(min(x1, st + size) - max(x0, st), 0.0);
        k = k + 1.0;
    }
    return min(c / w, 1.0);
}

fn gr_p(j: Job, x: u32, y: u32) -> vec3<f32> {
    if (aux[j.pad2 + 42u] == 1u) {
        return rw_load_f(j.a[5], j.b[5], x, y).xyz;
    }
    return load(j.a[5], x, y).xyz;
}

// plotted scene coordinates (relative to the origin, rotated)
fn gr_coords(o: u32, p: vec3<f32>) -> vec3<f32> {
    let d = p - vec3<f32>(gr_f(o + 23u), gr_f(o + 24u), gr_f(o + 25u));
    let c = gr_f(o + 26u);
    let s = gr_f(o + 27u);
    let plane = aux[o + 39u];
    if (plane == 1u) {
        return vec3<f32>(c * d.x - s * d.y, s * d.x + c * d.y, 0.0);
    }
    if (plane == 2u) {
        return vec3<f32>(c * d.y - s * d.z, s * d.y + c * d.z, 0.0);
    }
    if (plane == 3u) {
        return vec3<f32>(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
    }
    return vec3<f32>(c * d.x - s * d.z, s * d.x + c * d.z, 0.0);
}

fn gr_spacing(o: u32, i: u32) -> f32 {
    let plane = aux[o + 39u];
    let sp = vec3<f32>(gr_f(o + 20u), gr_f(o + 21u), gr_f(o + 22u));
    if (plane == 1u) {
        return select(sp.y, sp.x, i == 0u);
    }
    if (plane == 2u) {
        return select(sp.z, sp.y, i == 0u);
    }
    if (plane == 3u) {
        return sp[i];
    }
    return select(sp.z, sp.x, i == 0u);
}

fn gr_line(q: f32, fw: f32, s_in: f32, hw_in: f32, major: u32, mscale: f32) -> f32 {
    let s = max(s_in, 1e-6);
    let k = round(q / s);
    var hw = max(hw_in, 0.0);
    if (major > 0u) {
        let m = f32(major);
        if (k - m * floor(k / m) == 0.0) {
            hw = hw * max(mscale, 0.0);
        }
    }
    if (fw >= s) {
        return min(2.0 * hw / s, 1.0);
    }
    let d = abs(q - k * s);
    if (fw < 1e-9) {
        return select(0.0, 1.0, d <= hw);
    }
    return max(min(d + 0.5 * fw, hw) - max(d - 0.5 * fw, -hw), 0.0) / fw;
}

fn gr_valid(p: vec3<f32>) -> bool {
    return !(p.x == 0.0 && p.y == 0.0 && p.z == 0.0);
}

// smallest difference of coordinate i with the neighbors (same tile, with a position)
fn gr_diff(j: Job, o: u32, x: u32, y: u32, dx: i32, dy: i32, q: f32, i: u32) -> f32 {
    var best = -1.0;
    for (var sgn = -1; sgn <= 1; sgn = sgn + 2) {
        let nx = i32(x) + sgn * dx;
        let ny = i32(y) + sgn * dy;
        if (nx < 0 || ny < 0 || nx >= i32(TILE) || ny >= i32(TILE)) {
            continue;
        }
        if (j.tx * TILE + u32(nx) >= j.w || j.ty * TILE + u32(ny) >= j.h) {
            continue;
        }
        let pn = gr_p(j, u32(nx), u32(ny));
        if (!gr_valid(pn)) {
            continue;
        }
        let dq = abs(gr_coords(o, pn)[i] - q);
        if (best < 0.0 || dq < best) {
            best = dq;
        }
    }
    return max(best, 0.0);
}

@compute @workgroup_size(16, 16, 1)
fn k_grid(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    if (j.tx * TILE + g.x >= j.w || j.ty * TILE + g.y >= j.h) {
        return;
    }
    let o = j.pad2;
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let px = j.tx * TILE + g.x;
    let py = j.ty * TILE + g.y;
    let sc = f32(1u << j.level);
    var shape = 0.0;
    if (aux[o + 38u] == 1u) {
        if (aux[o + 43u] == 1u) {
            let p = gr_p(j, g.x, g.y);
            if (gr_valid(p) && all(p == p)) {
                let q = gr_coords(o, p);
                let n = select(2u, 3u, aux[o + 39u] == 3u);
                var keep = 1.0;
                for (var i = 0u; i < n; i = i + 1u) {
                    let fw = gr_diff(j, o, g.x, g.y, 1, 0, q[i], i) + gr_diff(j, o, g.x, g.y, 0, 1, q[i], i);
                    var hw = 0.5 * gr_f(o + 28u);
                    if (aux[o + 40u] == 1u) {
                        hw = hw * fw / max(sc, 1.0);
                    }
                    keep = keep * (1.0 - gr_line(q[i], fw, gr_spacing(o, i), hw, aux[o + 41u], gr_f(o + 29u)));
                }
                shape = 1.0 - keep;
            }
        }
    } else {
        let x0 = f32(px) * sc;
        let y0 = f32(py) * sc;
        let ax = gr_axis(x0, x0 + sc, gr_f(o), gr_f(o + 2u), gr_f(o + 4u), gr_f(o + 30u));
        let ay = gr_axis(y0, y0 + sc, gr_f(o + 1u), gr_f(o + 3u), gr_f(o + 5u), gr_f(o + 31u));
        shape = ax + ay - ax * ay;
    }
    // color (gradient read at the pixel's bottom-left corner at level 0)
    var c = vec4<f32>(gr_f(o + 8u), gr_f(o + 9u), gr_f(o + 10u), gr_f(o + 11u));
    let ramp = aux[o + 36u];
    if (ramp > 0u) {
        let rx = (f32(px) + 0.5) * sc - 0.5;
        let ry = (f32(py) + 0.5) * sc + 0.5;
        let p0 = vec2<f32>(gr_f(o + 16u), gr_f(o + 17u));
        let d = vec2<f32>(gr_f(o + 18u), gr_f(o + 19u)) - p0;
        let dd = dot(d, d);
        var t = 0.0;
        if (dd > 0.0) {
            t = clamp(dot(vec2<f32>(rx, ry) - p0, d) / dd, 0.0, 1.0);
        }
        var f = t;
        if (ramp == 2u) {
            f = t * t;
        } else if (ramp == 3u) {
            f = 1.0 - (1.0 - t) * (1.0 - t);
        } else if (ramp == 4u) {
            f = t * t * (3.0 - 2.0 * t);
        }
        let c0 = vec4<f32>(gr_f(o + 12u), gr_f(o + 13u), gr_f(o + 14u), gr_f(o + 15u));
        c = c0 + (c - c0) * f;
    }
    if (aux[o + 35u] == 1u) {
        shape = 1.0 - shape;
    }
    let a = shape * gr_f(o + 6u);
    let outsel = aux[o + 32u];
    let pm = aux[o + 33u];
    let rep = aux[o + 34u] == 1u;
    var res = src;
    for (var ch = 0u; ch < 4u; ch = ch + 1u) {
        let is_out = outsel == 0u || (outsel == 1u && ch < 3u) || (outsel == 2u && ch == 3u);
        if (!is_out) {
            continue;
        }
        let is_pm = pm == 1u || (pm == 2u && ch < 3u) || (pm == 3u && ch == 3u);
        if (rep || is_pm) {
            res[ch] = c[ch] * a;
        } else {
            res[ch] = c[ch] * a + src[ch] * (1.0 - a);
        }
    }
    let mk = clamp(gr_f(o + 7u), 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, f32(aux[o + 37u]));
    store(j.out, g.x, g.y, mix(src, res, vec4<f32>(mk)));
}

// -------------------------------------------------------------- clamp --
// Clamp (ClampParams::apply). aux from pad2: min[4], max[4], min_clamp_to[4],
// max_clamp_to[4], mix, flags (bits 0-3 channels r g b a; 4 min, 5 max, 6 min_clamp_to,
// 7 max_clamp_to, 8 unpremult, 9 invert unpremult, 10 invert mask, 11 fringe).
// a[4] source, b[4] mask. NaN is detected on the bits (no comparison that depends on it).
fn cl_f(i: u32) -> f32 {
    return bitcast<f32>(aux[i]);
}

fn cl_nan(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

fn cl_one(o: u32, f: u32, c: u32, v: f32) -> f32 {
    let mn = cl_f(o + c);
    let mx = cl_f(o + 4u + c);
    let min_on = (f & 16u) != 0u;
    let max_on = (f & 32u) != 0u;
    let nan = cl_nan(v);
    var lo = false;
    if (min_on && !nan) {
        lo = select(v <= mn, v < mn, max_on);
    }
    if (lo) {
        return select(mn, cl_f(o + 8u + c), (f & 64u) != 0u);
    }
    if (max_on && (nan || v > mx)) {
        return select(mx, cl_f(o + 12u + c), (f & 128u) != 0u);
    }
    return v;
}

@compute @workgroup_size(16, 16, 1)
fn k_clamp(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let f = aux[o + 17u];
    let src = load(j.a[4], g.x, g.y);
    let unp = (f & 256u) != 0u;
    var u = 1.0;
    var x = src;
    if (unp) {
        u = clamp(select(src.a, 1.0 - src.a, (f & 512u) != 0u), 0.0, 1.0);
        if (u > 0.0) {
            x = vec4<f32>(src.rgb / u, src.a);
        }
    }
    var out = src;
    for (var c = 0u; c < 4u; c++) {
        if ((f & (1u << c)) == 0u || (unp && c == 3u)) {
            continue;
        }
        let v = cl_one(o, f, c, x[c]);
        out[c] = select(v, v * u, unp);
    }
    var m = mask_at(j.b[4], g.x, g.y, select(0.0, 1.0, (f & 1024u) != 0u));
    if ((f & 2048u) != 0u) {
        m = 4.0 * m * (1.0 - m);
    }
    m *= clamp(cl_f(o + 16u), 0.0, 1.0);
    var r = out;
    if (m <= 0.0) {
        r = src;
    } else if (m < 1.0) {
        r = src * (1.0 - m) + out * m;
    }
    store(j.out, g.x, g.y, r);
}

// --------------------------------------------------------------- ocio --
// OCIO node (ocio_node.rs; CPU reference adam_ocio::plan::Plan::apply and
// ocio_node::apply_pixel). Header in aux from pad2: [0] flags (1 curves before, 2 matrix,
// 4 3D LUT, 8 curves after, 16 unpremult, 32 invert mask, 64 tetrahedral, 128 slog shaper
// (else uniform), 256 LUT values stored as slog), [1] mix, [2..11] matrix by rows,
// [11..14] offset, [14, 15] curves before (aux offset, size), [16, 17] curves after,
// [18, 19] 3D LUT (offset, size), [20, 21] its shaper bounds, [22] curve domain (slog).
// a[4] source, b[4] mask. Curves: 3 values per node; LUT: [r][g][b][c], blue fastest.
const OC_K: f32 = 4096.0;

fn oc_f(i: u32) -> f32 {
    return bitcast<f32>(aux[i]);
}

fn oc_slog(x: f32) -> f32 {
    return sign(x) * log2(1.0 + abs(x) * OC_K);
}

fn oc_sexp(s: f32) -> f32 {
    return sign(s) * (exp2(abs(s)) - 1.0) / OC_K;
}

fn oc_curve(o: u32, n: u32, dom: f32, x: f32, c: u32) -> f32 {
    let u = clamp((oc_slog(x) + dom) / (2.0 * dom), 0.0, 1.0) * f32(n - 1u);
    let i = min(u32(u), n - 2u);
    let f = u - f32(i);
    let a = oc_f(o + i * 3u + c);
    let b = oc_f(o + i * 3u + 3u + c);
    return a + (b - a) * f;
}

fn oc_curves(o: u32, n: u32, dom: f32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(oc_curve(o, n, dom, v.x, 0u), oc_curve(o, n, dom, v.y, 1u), oc_curve(o, n, dom, v.z, 2u));
}

fn oc_at(o: u32, n: u32, r: u32, g: u32, b: u32) -> vec3<f32> {
    let i = o + ((r * n + g) * n + b) * 3u;
    return vec3<f32>(oc_f(i), oc_f(i + 1u), oc_f(i + 2u));
}

fn oc_lut(h: u32, v: vec3<f32>, flags: u32) -> vec3<f32> {
    let o = aux[h + 18u];
    let n = aux[h + 19u];
    let lo = oc_f(h + 20u);
    let hi = oc_f(h + 21u);
    var x = v;
    if ((flags & 128u) != 0u) {
        x = vec3<f32>(oc_slog(v.x), oc_slog(v.y), oc_slog(v.z));
    }
    let s = clamp((x - vec3<f32>(lo)) / (hi - lo), vec3<f32>(0.0), vec3<f32>(1.0)) * f32(n - 1u);
    let i = min(vec3<u32>(s), vec3<u32>(n - 2u));
    let f = s - vec3<f32>(i);
    let c000 = oc_at(o, n, i.x, i.y, i.z);
    let c111 = oc_at(o, n, i.x + 1u, i.y + 1u, i.z + 1u);
    var r: vec3<f32>;
    if ((flags & 64u) != 0u) {
        // tetrahedral (same six cases as Lut3::eval)
        if (f.x > f.y) {
            if (f.y > f.z) {
                r = (1.0 - f.x) * c000 + (f.x - f.y) * oc_at(o, n, i.x + 1u, i.y, i.z) + (f.y - f.z) * oc_at(o, n, i.x + 1u, i.y + 1u, i.z) + f.z * c111;
            } else if (f.x > f.z) {
                r = (1.0 - f.x) * c000 + (f.x - f.z) * oc_at(o, n, i.x + 1u, i.y, i.z) + (f.z - f.y) * oc_at(o, n, i.x + 1u, i.y, i.z + 1u) + f.y * c111;
            } else {
                r = (1.0 - f.z) * c000 + (f.z - f.x) * oc_at(o, n, i.x, i.y, i.z + 1u) + (f.x - f.y) * oc_at(o, n, i.x + 1u, i.y, i.z + 1u) + f.y * c111;
            }
        } else if (f.z > f.y) {
            r = (1.0 - f.z) * c000 + (f.z - f.y) * oc_at(o, n, i.x, i.y, i.z + 1u) + (f.y - f.x) * oc_at(o, n, i.x, i.y + 1u, i.z + 1u) + f.x * c111;
        } else if (f.z > f.x) {
            r = (1.0 - f.y) * c000 + (f.y - f.z) * oc_at(o, n, i.x, i.y + 1u, i.z) + (f.z - f.x) * oc_at(o, n, i.x, i.y + 1u, i.z + 1u) + f.x * c111;
        } else {
            r = (1.0 - f.y) * c000 + (f.y - f.x) * oc_at(o, n, i.x, i.y + 1u, i.z) + (f.x - f.z) * oc_at(o, n, i.x + 1u, i.y + 1u, i.z) + f.z * c111;
        }
    } else {
        let c00 = c000 * (1.0 - f.x) + oc_at(o, n, i.x + 1u, i.y, i.z) * f.x;
        let c10 = oc_at(o, n, i.x, i.y + 1u, i.z) * (1.0 - f.x) + oc_at(o, n, i.x + 1u, i.y + 1u, i.z) * f.x;
        let c01 = oc_at(o, n, i.x, i.y, i.z + 1u) * (1.0 - f.x) + oc_at(o, n, i.x + 1u, i.y, i.z + 1u) * f.x;
        let c11 = oc_at(o, n, i.x, i.y + 1u, i.z + 1u) * (1.0 - f.x) + c111 * f.x;
        let c0 = c00 * (1.0 - f.y) + c10 * f.y;
        let c1 = c01 * (1.0 - f.y) + c11 * f.y;
        r = c0 * (1.0 - f.z) + c1 * f.z;
    }
    if ((flags & 256u) != 0u) {
        r = vec3<f32>(oc_sexp(r.x), oc_sexp(r.y), oc_sexp(r.z));
    }
    return r;
}

@compute @workgroup_size(16, 16, 1)
fn k_ocio(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let h = j.pad2;
    let flags = aux[h];
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let a = src.a;
    let unp = (flags & 16u) != 0u && a > 0.0;
    var v = src.rgb;
    if (unp) {
        v = v / a;
    }
    let dom = oc_f(h + 22u);
    if ((flags & 1u) != 0u) {
        v = oc_curves(aux[h + 14u], aux[h + 15u], dom, v);
    }
    if ((flags & 2u) != 0u) {
        v = vec3<f32>(oc_f(h + 2u) * v.x + oc_f(h + 3u) * v.y + oc_f(h + 4u) * v.z + oc_f(h + 11u),
                      oc_f(h + 5u) * v.x + oc_f(h + 6u) * v.y + oc_f(h + 7u) * v.z + oc_f(h + 12u),
                      oc_f(h + 8u) * v.x + oc_f(h + 9u) * v.y + oc_f(h + 10u) * v.z + oc_f(h + 13u));
    }
    if ((flags & 4u) != 0u) {
        v = oc_lut(h, v, flags);
    }
    if ((flags & 8u) != 0u) {
        v = oc_curves(aux[h + 16u], aux[h + 17u], dom, v);
    }
    if (unp) {
        v = v * a;
    }
    let m = mask_at(j.b[4], g.x, g.y, select(0.0, 1.0, (flags & 32u) != 0u)) * clamp(oc_f(h + 1u), 0.0, 1.0);
    var r = vec4<f32>(v, a);
    if (m <= 0.0) {
        r = src;
    } else if (m < 1.0) {
        r = vec4<f32>(src.rgb + (v - src.rgb) * m, a);
    }
    store(j.out, g.x, g.y, r);
}

// --------------------------------------------------------- vectorblur --
// VectorBlur (vectorblur.rs: vb_reference, same math). aux from pad2: see VB_HDR.
// b[4] mask. One 16 × 16 group = one block: shared search for the dominant motion.
fn vb_f(o: u32, k: u32) -> f32 {
    return bitcast<f32>(aux[o + k]);
}

// slot of a table (tiles around the area) for pixel (x, y) of the level, NONE outside the table
fn vb_slot(tab: u32, x: i32, y: i32) -> u32 {
    let tx = u32(x) / TILE;
    let ty = u32(y) / TILE;
    let dx = i32(tx) - i32(aux[tab]);
    let dy = i32(ty) - i32(aux[tab + 1u]);
    if (dx < 0 || dy < 0 || dx >= i32(aux[tab + 2u]) || dy >= i32(aux[tab + 3u])) {
        return NONE;
    }
    return aux[tab + 4u + u32(dy * i32(aux[tab + 2u]) + dx)];
}

fn vb_img(o: u32, w: u32, h: u32, x: i32, y: i32) -> vec4<f32> {
    let cx = clamp(x, 0, i32(w) - 1);
    let cy = clamp(y, 0, i32(h) - 1);
    let s = vb_slot(o + aux[o], cx, cy);
    if (s == NONE) {
        return vec4<f32>(0.0);
    }
    return load(s, u32(cx) % TILE, u32(cy) % TILE);
}

// decoded vector (level pixels, Y down, toward the next frame), clamped to the radius
fn vb_vec(o: u32, w: u32, h: u32, x: i32, y: i32) -> vec2<f32> {
    if (aux[o + 21u] == 0u) {
        return vec2<f32>(0.0);
    }
    let cx = clamp(x, 0, i32(w) - 1);
    let cy = clamp(y, 0, i32(h) - 1);
    let lx = u32(cx) % TILE;
    let ly = u32(cy) % TILE;
    let i = (ly * TILE + lx) * 2u;
    var raw = vec4<f32>(0.0);
    if (aux[o + 3u] == 1u) {
        let s0 = vb_slot(o + aux[o + 1u], cx, cy);
        let s1 = vb_slot(o + aux[o + 2u], cx, cy);
        if (s0 != NONE) {
            raw.x = bitcast<f32>(rd(s0, i));
            raw.y = bitcast<f32>(rd(s0, i + 1u));
        }
        if (s1 != NONE) {
            raw.z = bitcast<f32>(rd(s1, i));
            raw.w = bitcast<f32>(rd(s1, i + 1u));
        }
    } else {
        let s0 = vb_slot(o + aux[o + 1u], cx, cy);
        if (s0 != NONE) {
            raw = load(s0, lx, ly);
        }
    }
    let u = (raw[aux[o + 4u]] + vb_f(o, 6u)) * vb_f(o, 8u);
    var v = (raw[aux[o + 5u]] + vb_f(o, 7u)) * vb_f(o, 8u);
    if (aux[o + 9u] == 1u) {
        v = -v;
    }
    var r = vec2<f32>(u, v) * vb_f(o, 17u);
    if (aux[o + 10u] == 1u) {
        r = -r;
    }
    let lim = max(vb_f(o, 16u), 0.0);
    let l = length(r) * abs(vb_f(o, 11u));
    if (l > lim && l > 0.0) {
        r = r * (lim / l);
    }
    return r;
}

fn vb_slower(a: vec2<f32>, b: vec2<f32>) -> bool {
    return 4.0 * dot(a, a) < dot(b, b);
}

var<workgroup> vb_best: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn k_vectorblur(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let j = jobs[g.z];
    let o = j.pad2;
    let w = j.w;
    let h = j.h;
    let px = i32(j.tx * TILE + g.x);
    let py = i32(j.ty * TILE + g.y);
    // 16 × 16 block: dominant motion of the neighborhood (4 px grid), longest, ties go to the
    // first in scan order (like the reference)
    let radius = vb_f(o, 16u);
    let k = clamp(i32(ceil(radius / 4.0)) + 1, 1, 64);
    let side = 2 * k + 4;
    let ox = px - px % 16;
    let oy = py - py % 16;
    var best = vec4<f32>(0.0, 0.0, -1.0, 1e9);
    for (var idx = i32(li); idx < side * side; idx += 256) {
        let gx = ox + 2 + (idx % side - k) * 4;
        let gy = oy + 2 + (idx / side - k) * 4;
        if (gx < 0 || gy < 0 || gx >= i32(w) || gy >= i32(h)) {
            continue;
        }
        let v = vb_vec(o, w, h, gx, gy);
        let l = dot(v, v);
        if (l > best.z) {
            best = vec4<f32>(v, l, f32(idx));
        }
    }
    vb_best[li] = best;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (li < s) {
            let a = vb_best[li];
            let b = vb_best[li + s];
            if (b.z > a.z || (b.z == a.z && b.w < a.w)) {
                vb_best[li] = b;
            }
        }
        workgroupBarrier();
    }
    let vmax = vb_best[0].xy;
    if (u32(px) >= w || u32(py) >= h) {
        return;
    }
    let src = vb_img(o, w, h, px, py);
    var res = src;
    if (aux[o + 18u] == 1u) {
        let v = vb_vec(o, w, h, px, py);
        res = vec4<f32>(v.x, v.y, 0.0, 1.0);
    } else if (any(vmax != vec2<f32>(0.0))) {
        let n = aux[o + 13u];
        let vp = vb_vec(o, w, h, px, py);
        let same = abs(vp.x - vmax.x) < 1e-6 && abs(vp.y - vmax.y) < 1e-6;
        var acc = vec4<f32>(0.0);
        var wsum = 0.0;
        let wt = o + aux[o + 22u];
        for (var s = 0u; s < n; s++) {
            let t = vb_f(o, 12u) + vb_f(o, 11u) * (f32(s) + 0.5) / f32(n);
            let wk = bitcast<f32>(aux[wt + s]);
            let q1x = i32(floor(f32(px) - vmax.x * t + 0.5));
            let q1y = i32(floor(f32(py) - vmax.y * t + 0.5));
            let v1 = vb_vec(o, w, h, q1x, q1y);
            let w1 = clamp(1.0 - length((v1 - vmax) * t), 0.0, 1.0);
            let c1 = vb_img(o, w, h, q1x, q1y);
            let f1 = select(src, c1, vb_slower(v1, vmax));
            var c = vec4<f32>(0.0);
            if (same) {
                c = w1 * c1 + (1.0 - w1) * f1;
            } else {
                let q2x = i32(floor(f32(px) - vp.x * t + 0.5));
                let q2y = i32(floor(f32(py) - vp.y * t + 0.5));
                let v2 = vb_vec(o, w, h, q2x, q2y);
                let w2 = clamp(1.0 - length((v2 - vp) * t), 0.0, 1.0);
                let c2 = vb_img(o, w, h, q2x, q2y);
                let f2 = select(src, c2, vb_slower(v2, vp));
                c = w1 * c1 + (1.0 - w1) * (w2 * c2 + (1.0 - w2) * f2);
            }
            acc += c * wk;
            wsum += wk;
        }
        res = acc / max(wsum, 1e-12);
    }
    let m = mask_at(j.b[4], g.x, g.y, select(0.0, 1.0, aux[o + 20u] == 1u)) * vb_f(o, 19u);
    var r = res;
    if (m <= 0.0) {
        r = src;
    } else if (m < 1.0) {
        r = src * (1.0 - m) + res * m;
    }
    store(j.out, g.x, g.y, r);
}

// ------------------------------------------------------------ expression --
// Adam's expression language (expr.rs): stack machine running the compiled code, like
// expr::run. Aux block from pad2 (expr::EXPR_HDR); a[8] image, a[2k], a[2k + 1] layer k
// (two slots if float), b[4] = mask.
fn ex_f(o: u32, i: u32) -> f32 {
    return bitcast<f32>(aux[o + i]);
}

fn ex_b(v: bool) -> f32 {
    return select(0.0, 1.0, v);
}

fn ex_f1(i: u32, x: f32) -> f32 {
    switch i {
        case 0u: { return abs(x); }
        case 1u: { return select(select(x * 0.0, -1.0, x < 0.0), 1.0, x > 0.0); }
        case 2u: { return floor(x); }
        case 3u: { return ceil(x); }
        case 4u: { return x - floor(x); }
        case 5u: { return sign(x) * floor(abs(x) + 0.5); }
        case 6u: { return trunc(x); }
        case 7u: { return sqrt(x); }
        case 8u: { return exp(x); }
        case 9u: { return exp2(x); }
        case 10u: { return log(x); }
        case 11u: { return log2(x); }
        case 12u: { return sin(x); }
        case 13u: { return cos(x); }
        case 14u: { return tan(x); }
        case 15u: { return asin(x); }
        case 16u: { return acos(x); }
        case 17u: { return atan(x); }
        case 18u: { return sinh(x); }
        case 19u: { return cosh(x); }
        case 20u: { return tanh(x); }
        case 21u: { return x * 0.017453292; }
        case 22u: { return x * 57.29578; }
        case 23u: { return 1.0 / sqrt(x); }
        case 24u: { return log2(x) * 0.30103; }
        default: { return 0.0; }
    }
}

fn ex_f2(i: u32, x: f32, y: f32) -> f32 {
    switch i {
        case 0u: { return x - y * floor(x / y); }
        case 1u: { return pow(x, y); }
        case 2u: { return atan2(x, y); }
        case 3u: { return ex_b(y >= x); }
        case 4u: { return sqrt(x * x + y * y); }
        default: { return 0.0; }
    }
}

fn ex_f3(i: u32, x: f32, y: f32, z: f32) -> f32 {
    switch i {
        case 0u: { return min(max(x, y), z); }
        case 1u: { return x + (y - x) * z; }
        case 2u: {
            let t = clamp((z - x) / (y - x), 0.0, 1.0);
            return t * t * (3.0 - 2.0 * t);
        }
        case 3u: { return 0.272229 * x + 0.674082 * y + 0.0536895 * z; }
        default: { return 0.0; }
    }
}

fn ex_layer(s0: u32, s1: u32, fl: bool, x: u32, y: u32) -> vec4<f32> {
    if (s0 == NONE) {
        return vec4<f32>(0.0);
    }
    if (!fl) {
        return load(s0, x, y);
    }
    let i = (y * TILE + x) * 2u;
    var v = vec4<f32>(bitcast<f32>(rd(s0, i)), bitcast<f32>(rd(s0, i + 1u)), 0.0, 0.0);
    if (s1 != NONE) {
        v.z = bitcast<f32>(rd(s1, i));
        v.w = bitcast<f32>(rd(s1, i + 1u));
    }
    return v;
}

@compute @workgroup_size(16, 16, 1)
fn k_expr(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    // no input: written onto transparent black
    let src = load_or(j.a[8], g.x, g.y, vec4<f32>(0.0));
    var lay: array<vec4<f32>, 4>;
    for (var k = 0u; k < aux[o + 4u]; k++) {
        lay[k] = ex_layer(j.a[k * 2u], j.a[k * 2u + 1u], aux[o + k] == 1u, g.x, g.y);
    }
    let un = aux[o + 5u] == 1u && src.a > 0.0;
    var reg: array<f32, 36>;
    reg[0] = src.r;
    reg[1] = src.g;
    reg[2] = src.b;
    reg[3] = src.a;
    if (un) {
        reg[0] = src.r / src.a;
        reg[1] = src.g / src.a;
        reg[2] = src.b / src.a;
    }
    // x y: pixel center at full resolution, origin at bottom left
    let sc = ex_f(o, 11u);
    let width = ex_f(o, 9u);
    let height = ex_f(o, 10u);
    let fx = (f32(j.tx * TILE + g.x) + 0.5) * sc;
    let fy = height - (f32(j.ty * TILE + g.y) + 0.5) * sc;
    var st: array<f32, 34>;
    var sp = 0u;
    let c0 = o + 16u;
    let n = aux[o + 12u];
    var i = 0u;
    loop {
        if (i >= n) {
            break;
        }
        let w = aux[c0 + i];
        let op = w & 255u;
        let a = w >> 8u;
        i += 1u;
        switch op {
            case 0u: {
                st[sp] = bitcast<f32>(aux[c0 + i]);
                i += 1u;
                sp += 1u;
            }
            case 1u: {
                st[sp] = reg[a];
                sp += 1u;
            }
            case 2u: {
                sp -= 1u;
                reg[a] = st[sp];
            }
            case 3u: {
                st[sp] = lay[a / 4u][a % 4u];
                sp += 1u;
            }
            case 4u: {
                var v = ex_f(o, 8u);
                switch a {
                    case 0u: { v = fx; }
                    case 1u: { v = fy; }
                    case 2u: { v = fx / width; }
                    case 3u: { v = fy / height; }
                    case 4u: { v = width; }
                    case 5u: { v = height; }
                    default: {}
                }
                st[sp] = v;
                sp += 1u;
            }
            case 5u: { st[sp - 1u] = -st[sp - 1u]; }
            case 6u: { st[sp - 1u] = ex_b(st[sp - 1u] == 0.0); }
            case 20u: {
                let c = st[sp - 3u];
                let x = st[sp - 2u];
                let y = st[sp - 1u];
                sp -= 2u;
                st[sp - 1u] = select(y, x, c != 0.0);
            }
            case 21u: { st[sp - 1u] = ex_f1(a, st[sp - 1u]); }
            case 23u: {
                let x = st[sp - 3u];
                let y = st[sp - 2u];
                let z = st[sp - 1u];
                sp -= 2u;
                st[sp - 1u] = ex_f3(a, x, y, z);
            }
            case 24u, 25u: {
                var v = st[sp - a];
                for (var k = 1u; k < a; k++) {
                    let q = st[sp - a + k];
                    if (op == 24u) {
                        v = select(v, q, q < v);
                    } else {
                        v = select(v, q, q > v);
                    }
                }
                sp -= a - 1u;
                st[sp - 1u] = v;
            }
            default: {
                // binary operations
                let y = st[sp - 1u];
                let x = st[sp - 2u];
                sp -= 1u;
                var r = 0.0;
                switch op {
                    case 7u: { r = x + y; }
                    case 8u: { r = x - y; }
                    case 9u: { r = x * y; }
                    case 10u: { r = x / y; }
                    case 11u: { r = x - y * trunc(x / y); }
                    case 12u: { r = ex_b(x < y); }
                    case 13u: { r = ex_b(x <= y); }
                    case 14u: { r = ex_b(x > y); }
                    case 15u: { r = ex_b(x >= y); }
                    case 16u: { r = ex_b(x == y); }
                    case 17u: { r = ex_b(x != y); }
                    case 18u: { r = ex_b(x != 0.0 && y != 0.0); }
                    case 19u: { r = ex_b(x != 0.0 || y != 0.0); }
                    case 22u: { r = ex_f2(a, x, y); }
                    default: {}
                }
                st[sp - 1u] = r;
            }
        }
    }
    var v = vec4<f32>(reg[0], reg[1], reg[2], reg[3]);
    if (un) {
        v = vec4<f32>(v.rgb * v.a, v.a);
    }
    let m = clamp(ex_f(o, 6u), 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, select(0.0, 1.0, aux[o + 7u] == 1u));
    store(j.out, g.x, g.y, src + (v - src) * m);
}

// ------------------------------------------------------- lensdistortion --
// LensDistortion (lens.rs, LensDistortionParams::map). aux from pad2: lens::LENS_HDR;
// a[4] = input at the same location (mix), b[4] = mask.
fn ln_f(o: u32, i: u32) -> f32 {
    return bitcast<f32>(aux[o + i]);
}

fn ln_forward(o: u32, v: vec2<f32>) -> vec2<f32> {
    let k1 = ln_f(o, 4u);
    let k2 = ln_f(o, 5u);
    let k3 = ln_f(o, 6u);
    let k4 = ln_f(o, 7u);
    let x = v.x;
    let y = v.y;
    let r2 = x * x + y * y;
    let m = aux[o];
    if (m == 1u) {
        let r = sqrt(r2);
        if (r < 1e-8) {
            return v;
        }
        let t = atan(r);
        let t2 = t * t;
        let td = t * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
        return v * (td / r);
    }
    if (m == 2u) {
        return v * (1.0 / (1.0 + r2 * (k1 + r2 * k2)));
    }
    let p1 = ln_f(o, 8u);
    let p2 = ln_f(o, 9u);
    let rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    return vec2<f32>(x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x), y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y);
}

fn ln_finite(v: vec2<f32>) -> bool {
    return abs(v.x) < 1e30 && abs(v.y) < 1e30;
}

@compute @workgroup_size(16, 16, 1)
fn k_lens(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let s = ln_f(o, 16u);
    let n = vec2<f32>(ln_f(o, 10u), ln_f(o, 11u));
    let c = vec2<f32>(ln_f(o, 12u), ln_f(o, 13u));
    let p = (vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5) * s;
    let q = (p - c) / n / ln_f(o, 15u);
    var sn = q;
    var ok = true;
    if (aux[o + 1u] == 0u) {
        sn = ln_forward(o, q);
    } else {
        let e = 1e-3;
        for (var it = 0; it < 12; it++) {
            let f = ln_forward(o, sn);
            let rr = f - q;
            let fx1 = ln_forward(o, sn + vec2<f32>(e, 0.0));
            let fx0 = ln_forward(o, sn - vec2<f32>(e, 0.0));
            let fy1 = ln_forward(o, sn + vec2<f32>(0.0, e));
            let fy0 = ln_forward(o, sn - vec2<f32>(0.0, e));
            let a = (fx1.x - fx0.x) / (2.0 * e);
            let cc = (fx1.y - fx0.y) / (2.0 * e);
            let b = (fy1.x - fy0.x) / (2.0 * e);
            let d = (fy1.y - fy0.y) / (2.0 * e);
            let det = a * d - b * cc;
            if (abs(det) < 1e-12 || !(abs(det) < 1e30)) {
                ok = false;
                break;
            }
            sn = sn - vec2<f32>(d * rr.x - b * rr.y, -cc * rr.x + a * rr.y) / det;
        }
        if (ok) {
            ok = length(ln_forward(o, sn) - q) < 1e-3;
        }
    }
    ok = ok && ln_finite(sn);
    var res = vec4<f32>(0.0);
    if (ok) {
        let src = (c + sn * n) / s;
        res = gw_sample(o + aux[o + 18u], aux[o + 19u], aux[o + 20u], aux[o + 2u], src);
    }
    let base = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let m = ln_f(o, 17u) * mask_at(j.b[4], g.x, g.y, select(0.0, 1.0, aux[o + 3u] == 1u));
    store(j.out, g.x, g.y, base + (res - base) * m);
}

// -------------------------------------------------------------- stmap --
// STMap (stmap.rs, STMapParams::source_pos). aux from pad2: stmap::STMAP_HDR;
// a[0], a[1] = STMap (two slots as float), a[4] = input at the same location (mix), b[4] = mask.
@compute @workgroup_size(16, 16, 1)
fn k_stmap(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    // input at the same location, black outside its format (the STMap can be larger)
    var base = vec4<f32>(0.0);
    if (j.tx * TILE + g.x < aux[o + 12u] && j.ty * TILE + g.y < aux[o + 13u]) {
        base = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    }
    var res = vec4<f32>(0.0);
    if (aux[o] == 1u) {
        let raw = ex_layer(j.a[0], j.a[1], aux[o + 1u] == 1u, g.x, g.y);
        let u = raw[min(aux[o + 2u], 3u)];
        var v = raw[min(aux[o + 3u], 3u)];
        if (aux[o + 4u] == 1u) {
            v = 1.0 - v;
        }
        if (abs(u) < 1e30 && abs(v) < 1e30 && j.a[0] != NONE) {
            let s = ln_f(o, 10u);
            let p = vec2<f32>(u * ln_f(o, 8u), v * ln_f(o, 9u)) / s;
            res = gw_sample(o + aux[o + 11u], aux[o + 12u], aux[o + 13u], aux[o + 5u], p);
        }
    } else {
        res = base;
    }
    let m = ln_f(o, 7u) * mask_at(j.b[4], g.x, g.y, select(0.0, 1.0, aux[o + 6u] == 1u));
    store(j.out, g.x, g.y, base + (res - base) * m);
}

// --------------------------------------------------------------- render 3D --
// Render3D (geo3d.rs): aux from pad2: [instants, offset of each instant's block]; a block:
// [cards, antialiasing, filter, near, far, meshes, mesh records offset, mesh antialiasing,
// camera position (3 f32), pass (0 rgba, 1 depth, 2 P, 3 N, 4 motion; a pass writes float
// tiles, second slot in pad3), depth inverse (1), 0 × 3], then 72 words per card: output → texture pixel
// homography (9 f32), output → card unit square homography (9 f32), depth row on the unit
// square (3 f32), texture size (2), texture table offset, flags (1 plain card, 2 crop to the
// projected frame, 4 occlusion, 8 projection), occluder list offset, occluder count; from 27
// the unit square's origin, s and t axes in the world (9 f32); from 36 unit square →
// full-resolution pixels at the next frame, the previous one, now (3 × 9); from 63 the
// projector's position in the world. Occluder: projector pixel → unit square of a card (9 f32)
// and its depth row from the projector (3 f32); the card itself first. Mesh records: 112 words
// (see r3_mesh and geo3d.rs). a[4] = bg. Points (points3d.rs): the nearest point of each pixel,
// splatted on the processor, its value in a[5] / b[5] (float: colour, or the pass value) and its
// depth in a[6] (first word of each pixel; 0: no point); NONE without points.
fn r3_f(i: u32) -> f32 {
    return bitcast<f32>(aux[i]);
}

// homography at aux[m] applied to p: (x, y, w)
fn r3_h(m: u32, p: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(r3_f(m) * p.x + r3_f(m + 1u) * p.y + r3_f(m + 2u), r3_f(m + 3u) * p.x + r3_f(m + 4u) * p.y + r3_f(m + 5u), r3_f(m + 6u) * p.x + r3_f(m + 7u) * p.y + r3_f(m + 8u));
}

// the projection does not reach this projector pixel: another card is nearer the projector
fn r3_occluded(o: u32, b: u32, uv: vec2<f32>) -> bool {
    let lst = o + aux[b + 25u];
    let n = aux[b + 26u];
    let q0 = r3_h(lst, uv);
    if (q0.z <= 0.0) {
        return false;
    }
    let st0 = q0.xy / q0.z;
    let d0 = r3_f(lst + 9u) * st0.x + r3_f(lst + 10u) * st0.y + r3_f(lst + 11u);
    for (var k = 1u; k < n; k++) {
        let e = lst + k * 12u;
        let q = r3_h(e, uv);
        if (q.z <= 0.0) {
            continue;
        }
        let st = q.xy / q.z;
        if (st.x < 0.0 || st.y < 0.0 || st.x > 1.0 || st.y > 1.0) {
            continue;
        }
        let d = r3_f(e + 9u) * st.x + r3_f(e + 10u) * st.y + r3_f(e + 11u);
        if (d > 0.0 && d < d0 * (1.0 - 1e-4)) {
            return true;
        }
    }
    return false;
}

// --- meshes (ray traced): mesh data at an absolute aux offset (texture.rs MeshBvh::gpu_words);
// per mesh 40 words: camera → object (3 × 4 f32), K00, K02, K11, K12 (output pixels at this
// level), mesh data offset (absolute), texture table offset (from the block), texture size (2),
// flags (as for cards), object → projector pixel (3 × 4 f32), projector origin in object space.
struct R3Frag {
    ok: bool,
    col: vec4<f32>,
    d: f32,
    // pass value (depth, world position or normal)
    pv: vec4<f32>,
}

// motion pass: full-resolution pixel positions (homogeneous) now, next and previous frames →
// (forward x, forward y, backward x, backward y), Y up
fn r3_mv(c: vec3<f32>, n: vec3<f32>, p: vec3<f32>) -> vec4<f32> {
    if (c.z <= 0.0) {
        return vec4<f32>(0.0);
    }
    let cc = c.xy / c.z;
    let f = select(vec2<f32>(0.0), n.xy / n.z - cc, n.z > 0.0);
    let b = select(vec2<f32>(0.0), p.xy / p.z - cc, p.z > 0.0);
    return vec4<f32>(f.x, -f.y, b.x, -b.y);
}

// 3 × 4 matrix at aux[m] applied to (q, 1)
fn r3_m34(m: u32, q: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(r3_v3(m), q) + r3_f(m + 3u), dot(r3_v3(m + 4u), q) + r3_f(m + 7u), dot(r3_v3(m + 8u), q) + r3_f(m + 11u));
}

// something between world points a and b (ends excluded): a mesh of the block
fn r3_meshes_block(o: u32, a: vec3<f32>, b: vec3<f32>) -> bool {
    let nm = min(aux[o + 5u], 8u);
    for (var k = 0u; k < nm; k++) {
        let r = o + aux[o + 6u] + k * 112u;
        let ao = r3_m34(r + 96u, a);
        let bo = r3_m34(r + 96u, b);
        if (r3_trace(aux[r + 16u], ao, bo - ao, 1e-4, 0.9999, true).ok) {
            return true;
        }
    }
    return false;
}

// something between world points a and b (ends excluded): a card of the block
fn r3_cards_block(o: u32, a: vec3<f32>, b: vec3<f32>) -> bool {
    let n = min(aux[o], 16u);
    let d = b - a;
    for (var c = 0u; c < n; c++) {
        let cb = o + 16u + c * 72u;
        let co = r3_v3(cb + 27u);
        let u = r3_v3(cb + 30u);
        let v = r3_v3(cb + 33u);
        let nr = cross(u, v);
        let den = dot(d, nr);
        if (abs(den) < 1e-20) {
            continue;
        }
        let t = dot(co - a, nr) / den;
        if (t <= 1e-4 || t >= 0.9999) {
            continue;
        }
        let h = a + t * d - co;
        let s = dot(h, u) / dot(u, u);
        let w = dot(h, v) / dot(v, v);
        if (s >= 0.0 && s <= 1.0 && w >= 0.0 && w <= 1.0) {
            return true;
        }
    }
    return false;
}

// light received at world point p of normal n (turned towards the camera): the ambient light
// plus each light of the block (header 13: offset, 14: count, 15: ambient), Lambert, shadowed
// by the block's cards and meshes; 1 when the scene is not lit
fn r3_lit(o: u32, p: vec3<f32>, n0: vec3<f32>) -> vec3<f32> {
    let nl = min(aux[o + 14u], 8u);
    if (nl == 0u) {
        return vec3<f32>(1.0);
    }
    let len = length(n0);
    if (len <= 0.0) {
        return vec3<f32>(r3_f(o + 15u));
    }
    var n = n0 / len;
    if (dot(n, r3_v3(o + 8u) - p) < 0.0) {
        n = -n;
    }
    var acc = vec3<f32>(r3_f(o + 15u));
    for (var k = 0u; k < nl; k++) {
        let b = o + aux[o + 13u] + k * 16u;
        let kind = aux[b];
        let lp = r3_v3(b + 4u);
        let ld = r3_v3(b + 7u);
        var l = ld;
        var atten = 1.0;
        // far enough for the scene (the intersection tests are relative to the segment: a
        // huge one would let near occluders through)
        var far_end = p + ld * (50.0 * max(length(p - r3_v3(o + 8u)), 1e-3));
        if (kind != 0u) {
            let v = lp - p;
            let dist = length(v);
            l = v / max(dist, 1e-9);
            far_end = lp;
            let fref = r3_f(b + 12u);
            if (fref > 0.0) {
                let dd = max(dist, fref * 0.05);
                atten = (fref * fref) / (dd * dd);
            }
            if (kind == 2u) {
                atten = atten * smoothstep(r3_f(b + 10u), r3_f(b + 11u), dot(-l, ld));
            }
        }
        let ndl = dot(n, l);
        if (ndl <= 0.0 || atten <= 0.0) {
            continue;
        }
        // shadow: something between the point (lifted off its surface) and the light
        if (aux[b + 13u] > 0u) {
            let a = p + n * (1e-4 * max(length(p - r3_v3(o + 8u)), 1e-3));
            if (r3_cards_block(o, a, far_end) || r3_meshes_block(o, a, far_end)) {
                continue;
            }
        }
        acc = acc + r3_v3(b + 1u) * (ndl * atten);
    }
    return acc;
}

// value of a data pass for a surface at depth d, world point p, world normal n (turned towards
// the camera)
fn r3_pass_value(o: u32, pid: u32, d: f32, p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    if (pid == 1u) {
        // depth: distance, or its inverse (header word 12)
        return vec4<f32>(select(d, 1.0 / max(d, 1e-20), aux[o + 12u] == 1u), 0.0, 0.0, 1.0);
    }
    if (pid == 2u) {
        return vec4<f32>(p, 1.0);
    }
    let l = length(n);
    if (l <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    var nn = n / l;
    if (dot(nn, r3_v3(o + 8u) - p) < 0.0) {
        nn = -nn;
    }
    return vec4<f32>(nn, 1.0);
}

struct R3Hit {
    ok: bool,
    t: f32,
    b1: f32,
    b2: f32,
    tri: u32,
}

fn r3_v3(i: u32) -> vec3<f32> {
    return vec3<f32>(r3_f(i), r3_f(i + 1u), r3_f(i + 2u));
}

// mesh data (geo buffer): header [nodes, triangles, node offset, triangle offset], nodes of
// 8 words (min, max, first child or first triangle, count), triangles of 15 words
fn g_f(i: u32) -> f32 {
    return bitcast<f32>(geo[i]);
}

fn g_v3(i: u32) -> vec3<f32> {
    return vec3<f32>(g_f(i), g_f(i + 1u), g_f(i + 2u));
}

// nearest triangle hit by o + t d, tmin < t < tmax (any hit when `any`)
fn r3_trace(mb: u32, o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32, any: bool) -> R3Hit {
    var h = R3Hit(false, tmax, 0.0, 0.0, 0u);
    let nodes = mb + geo[mb + 2u];
    let tris = mb + geo[mb + 3u];
    let inv = 1.0 / select(d, vec3<f32>(1e-30), abs(d) < vec3<f32>(1e-30));
    var stack: array<u32, 48>;
    var sp = 1u;
    stack[0] = 0u;
    while (sp > 0u) {
        sp--;
        let n = nodes + stack[sp] * 8u;
        let t0 = (g_v3(n) - o) * inv;
        let t1 = (g_v3(n + 3u) - o) * inv;
        let lo = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), tmin));
        let hi = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), h.t));
        if (lo > hi) {
            continue;
        }
        let cnt = geo[n + 7u];
        if (cnt == 0u) {
            if (sp + 2u <= 48u) {
                stack[sp] = geo[n + 6u];
                stack[sp + 1u] = geo[n + 6u] + 1u;
                sp += 2u;
            }
            continue;
        }
        let first = geo[n + 6u];
        for (var k = 0u; k < cnt; k++) {
            let tb = tris + (first + k) * 15u;
            let p0 = g_v3(tb);
            let e1 = g_v3(tb + 3u) - p0;
            let e2 = g_v3(tb + 6u) - p0;
            let pv = cross(d, e2);
            let det = dot(e1, pv);
            if (abs(det) < 1e-20) {
                continue;
            }
            let id = 1.0 / det;
            let tv = o - p0;
            let u = dot(tv, pv) * id;
            if (u < 0.0 || u > 1.0) {
                continue;
            }
            let qv = cross(tv, e1);
            let v = dot(d, qv) * id;
            if (v < 0.0 || u + v > 1.0) {
                continue;
            }
            let t = dot(e2, qv) * id;
            if (t > tmin && t < h.t) {
                h = R3Hit(true, t, u, v, first + k);
                if (any) {
                    return h;
                }
            }
        }
    }
    return h;
}

// barycentrics (b1, b2) where the ray o + t d meets the plane of triangle `tri`
fn r3_plane_bary(mb: u32, tri: u32, o: vec3<f32>, d: vec3<f32>) -> vec2<f32> {
    let tb = mb + geo[mb + 3u] + tri * 15u;
    let p0 = g_v3(tb);
    let e1 = g_v3(tb + 3u) - p0;
    let e2 = g_v3(tb + 6u) - p0;
    let pv = cross(d, e2);
    let det = dot(e1, pv);
    let id = select(0.0, 1.0 / det, abs(det) > 1e-20);
    let tv = o - p0;
    let qv = cross(tv, e1);
    return vec2<f32>(dot(tv, pv) * id, dot(d, qv) * id);
}

fn r3_tri_uv(mb: u32, tri: u32, b: vec2<f32>) -> vec2<f32> {
    let tb = mb + geo[mb + 3u] + tri * 15u + 9u;
    let a = vec2<f32>(g_f(tb), g_f(tb + 1u));
    let bb = vec2<f32>(g_f(tb + 2u), g_f(tb + 3u));
    let c = vec2<f32>(g_f(tb + 4u), g_f(tb + 5u));
    return a * (1.0 - b.x - b.y) + bb * b.x + c * b.y;
}

fn r3_tri_point(mb: u32, tri: u32, b: vec2<f32>) -> vec3<f32> {
    let tb = mb + geo[mb + 3u] + tri * 15u;
    return g_v3(tb) * (1.0 - b.x - b.y) + g_v3(tb + 3u) * b.x + g_v3(tb + 6u) * b.y;
}

// ray of output pixel p in object space: (origin, direction with camera depth 1 per unit t)
fn r3_ray(r: u32, p: vec2<f32>) -> array<vec3<f32>, 2> {
    let a = (p.x - r3_f(r + 13u)) / r3_f(r + 12u);
    let b = (p.y - r3_f(r + 15u)) / r3_f(r + 14u);
    let o = vec3<f32>(r3_f(r + 3u), r3_f(r + 7u), r3_f(r + 11u));
    let d = vec3<f32>(r3_f(r) * a + r3_f(r + 1u) * b - r3_f(r + 2u), r3_f(r + 4u) * a + r3_f(r + 5u) * b - r3_f(r + 6u), r3_f(r + 8u) * a + r3_f(r + 9u) * b - r3_f(r + 10u));
    return array<vec3<f32>, 2>(o, d);
}

// object point → projector pixel (x, y, w)
fn r3_proj(r: u32, q: vec3<f32>) -> vec3<f32> {
    let m = r + 21u;
    return vec3<f32>(
        r3_f(m) * q.x + r3_f(m + 1u) * q.y + r3_f(m + 2u) * q.z + r3_f(m + 3u),
        r3_f(m + 4u) * q.x + r3_f(m + 5u) * q.y + r3_f(m + 6u) * q.z + r3_f(m + 7u),
        r3_f(m + 8u) * q.x + r3_f(m + 9u) * q.y + r3_f(m + 10u) * q.z + r3_f(m + 11u));
}

// one mesh at output pixel (x, y): coverage, depth and colour (premultiplied by coverage)
fn r3_mesh(o: u32, r: u32, x: f32, y: f32, aa: u32, near: f32, far: f32, flt: u32, pid: u32) -> R3Frag {
    let mb = aux[r + 16u];
    let flags = aux[r + 20u];
    let iw = aux[r + 18u];
    let ih = aux[r + 19u];
    var cov = 0u;
    var dsum = 0.0;
    var hit = R3Hit(false, 0.0, 0.0, 0.0, 0u);
    var hp = vec2<f32>(x, y);
    // centre ray first: it gives the colour when it hits
    let rc = r3_ray(r, vec2<f32>(x, y));
    let hc = r3_trace(mb, rc[0], rc[1], near, far, false);
    if (hc.ok) {
        hit = hc;
    }
    for (var sy = 0u; sy < aa; sy++) {
        for (var sx = 0u; sx < aa; sx++) {
            let p = vec2<f32>(x - 0.5 + (f32(sx) + 0.5) / f32(aa), y - 0.5 + (f32(sy) + 0.5) / f32(aa));
            let rr = r3_ray(r, p);
            let h = r3_trace(mb, rr[0], rr[1], near, far, false);
            if (h.ok) {
                cov++;
                dsum += h.t;
                if (!hit.ok) {
                    hit = h;
                    hp = p;
                }
            }
        }
    }
    if (cov == 0u || !hit.ok) {
        return R3Frag(false, vec4<f32>(0.0), 0.0, vec4<f32>(0.0));
    }
    let ray = r3_ray(r, hp);
    let pt = r3_tri_point(mb, hit.tri, vec2<f32>(hit.b1, hit.b2));
    if (pid > 0u) {
        // object → world (record words 36..47), normal by the inverse transpose (48..56)
        let tn = mb + geo[mb + 3u] + hit.tri * 15u;
        let no = cross(g_v3(tn + 3u) - g_v3(tn), g_v3(tn + 6u) - g_v3(tn));
        let pw = vec3<f32>(dot(r3_v3(r + 36u), pt) + r3_f(r + 39u), dot(r3_v3(r + 40u), pt) + r3_f(r + 43u), dot(r3_v3(r + 44u), pt) + r3_f(r + 47u));
        let nw = vec3<f32>(dot(r3_v3(r + 48u), no), dot(r3_v3(r + 51u), no), dot(r3_v3(r + 54u), no));
        var pv = r3_pass_value(o, pid, hit.t, pw, nw);
        if (pid == 4u) {
            // object → full-resolution pixels now (57), next (69), previous (81)
            pv = r3_mv(r3_m34(r + 57u, pt), r3_m34(r + 69u, pt), r3_m34(r + 81u, pt));
        }
        return R3Frag(true, vec4<f32>(0.0), hit.t, pv);
    }
    var col = vec4<f32>(1.0);
    let lit = aux[o + 14u] > 0u;
    if ((flags & 1u) != 0u && lit) {
        // plain mesh in a lit scene: white, shaded by the lights below
    } else if ((flags & 1u) != 0u) {
        // plain mesh: lit from the camera, to read its shape
        let tb = mb + geo[mb + 3u] + hit.tri * 15u;
        let nrm = normalize(cross(g_v3(tb + 3u) - g_v3(tb), g_v3(tb + 6u) - g_v3(tb)));
        let l = 0.25 + 0.75 * abs(dot(nrm, normalize(ray[1])));
        col = vec4<f32>(l, l, l, 1.0);
    } else {
        // neighbour rays on the same triangle plane: texture coordinates and their derivatives
        let rx = r3_ray(r, hp + vec2<f32>(1.0, 0.0));
        let ry = r3_ray(r, hp + vec2<f32>(0.0, 1.0));
        let bx = r3_plane_bary(mb, hit.tri, rx[0], rx[1]);
        let by = r3_plane_bary(mb, hit.tri, ry[0], ry[1]);
        let fw = f32(iw);
        let fh = f32(ih);
        var c0 = vec2<f32>(0.0);
        var cx = vec2<f32>(0.0);
        var cy = vec2<f32>(0.0);
        var ok = true;
        if ((flags & 8u) != 0u) {
            // projection: the hit point seen by the projector
            let q0 = r3_proj(r, pt);
            let qx = r3_proj(r, r3_tri_point(mb, hit.tri, bx));
            let qy = r3_proj(r, r3_tri_point(mb, hit.tri, by));
            ok = q0.z > 0.0 && qx.z > 0.0 && qy.z > 0.0;
            c0 = q0.xy / q0.z;
            cx = qx.xy / qx.z;
            cy = qy.xy / qy.z;
            if ((flags & 2u) != 0u && (c0.x < 0.0 || c0.y < 0.0 || c0.x > fw || c0.y > fh)) {
                ok = false;
            }
            if (ok && (flags & 4u) != 0u) {
                // shadow ray towards the projector, through every mesh and card of the scene
                let pw = r3_m34(r + 36u, pt);
                let pow = r3_m34(r + 36u, r3_v3(r + 33u));
                ok = !r3_meshes_block(o, pw, pow) && !r3_cards_block(o, pw, pow);
            }
        } else {
            let uv0 = r3_tri_uv(mb, hit.tri, vec2<f32>(hit.b1, hit.b2));
            let w0 = fract(uv0);
            let off = uv0 - w0;
            c0 = vec2<f32>(w0.x * fw, (1.0 - w0.y) * fh);
            let ux = r3_tri_uv(mb, hit.tri, bx) - off;
            let uy = r3_tri_uv(mb, hit.tri, by) - off;
            cx = vec2<f32>(ux.x * fw, (1.0 - ux.y) * fh);
            cy = vec2<f32>(uy.x * fw, (1.0 - uy.y) * fh);
        }
        if (ok) {
            let ja = cx.x - c0.x;
            let jb = cy.x - c0.x;
            let jd = cx.y - c0.y;
            let je = cy.y - c0.y;
            col = wp_resample(o + aux[r + 17u], iw, ih, flt, true, false, clamp(c0.x, 0.5, fw - 0.5), clamp(c0.y, 0.5, fh - 0.5), ja, jb, jd, je);
        } else {
            col = vec4<f32>(0.0);
        }
    }
    if (lit) {
        let tn = mb + geo[mb + 3u] + hit.tri * 15u;
        let no = cross(g_v3(tn + 3u) - g_v3(tn), g_v3(tn + 6u) - g_v3(tn));
        let pw = r3_m34(r + 36u, pt);
        let nw = vec3<f32>(dot(r3_v3(r + 48u), no), dot(r3_v3(r + 51u), no), dot(r3_v3(r + 54u), no));
        col = vec4<f32>(col.rgb * r3_lit(o, pw, nw), col.a);
    }
    let cv = f32(cov) / f32(aa * aa);
    return R3Frag(true, col * cv, dsum / f32(cov), vec4<f32>(0.0));
}

// one instant's block at o, output pixel (x, y): the composited cards, meshes and the point
// (value pv at depth pd, 0: none) (premultiplied, without the background), or the pass value
fn r3_shade(o: u32, x: f32, y: f32, pv: vec4<f32>, pd: f32) -> vec4<f32> {
    let n = min(aux[o], 16u);
    let aa = max(aux[o + 1u], 1u);
    let flt = aux[o + 2u];
    let pid = aux[o + 11u];
    // passes: the nearest surface
    var bd = 3.4e38;
    var bv = vec4<f32>(0.0);
    let near = r3_f(o + 3u);
    let far = r3_f(o + 4u);
    var cols: array<vec4<f32>, 24>;
    var deps: array<f32, 24>;
    var m = 0u;
    for (var c = 0u; c < n; c++) {
        let b = o + 16u + c * 72u;
        let iw = aux[b + 21u];
        let ih = aux[b + 22u];
        let fw = f32(iw);
        let fh = f32(ih);
        let flags = aux[b + 24u];
        // coverage: sub-pixel samples on the card, between the clipping planes (and inside the
        // projected frame when cropped)
        var cov = 0u;
        var dsum = 0.0;
        for (var sy = 0u; sy < aa; sy++) {
            for (var sx = 0u; sx < aa; sx++) {
                let p = vec2<f32>(x - 0.5 + (f32(sx) + 0.5) / f32(aa), y - 0.5 + (f32(sy) + 0.5) / f32(aa));
                let q = r3_h(b + 9u, p);
                if (q.z <= 0.0) {
                    continue;
                }
                let st = q.xy / q.z;
                if (st.x < 0.0 || st.y < 0.0 || st.x > 1.0 || st.y > 1.0) {
                    continue;
                }
                let d = r3_f(b + 18u) * st.x + r3_f(b + 19u) * st.y + r3_f(b + 20u);
                if (d < near || d > far) {
                    continue;
                }
                if ((flags & 10u) != 0u) {
                    let tq = r3_h(b, p);
                    if (tq.z <= 0.0) {
                        continue;
                    }
                    let uv = tq.xy / tq.z;
                    if ((flags & 2u) != 0u && (uv.x < 0.0 || uv.y < 0.0 || uv.x > fw || uv.y > fh)) {
                        continue;
                    }
                }
                cov++;
                dsum += d;
            }
        }
        if (cov == 0u) {
            continue;
        }
        if (pid > 0u) {
            let q = r3_h(b + 9u, vec2<f32>(x, y));
            let st = clamp(q.xy / select(q.z, 1e-20, abs(q.z) < 1e-20), vec2<f32>(0.0), vec2<f32>(1.0));
            let dc = r3_f(b + 18u) * st.x + r3_f(b + 19u) * st.y + r3_f(b + 20u);
            if (dc < bd) {
                bd = dc;
                let pw = r3_v3(b + 27u) + st.x * r3_v3(b + 30u) + st.y * r3_v3(b + 33u);
                bv = r3_pass_value(o, pid, dc, pw, cross(r3_v3(b + 33u), r3_v3(b + 30u)));
                if (pid == 4u) {
                    bv = r3_mv(r3_h(b + 54u, st), r3_h(b + 36u, st), r3_h(b + 45u, st));
                }
            }
            continue;
        }
        // colour at the pixel centre (kept inside the texture), filtered like a warp
        var col = vec4<f32>(1.0);
        if ((flags & 1u) == 0u) {
            let tq = r3_h(b, vec2<f32>(x, y));
            if (tq.z <= 0.0) {
                col = vec4<f32>(0.0);
            } else {
                let wh = tq.z;
                let u = tq.x / wh;
                let v = tq.y / wh;
                let ja = (r3_f(b) - u * r3_f(b + 6u)) / wh;
                let jb = (r3_f(b + 1u) - u * r3_f(b + 7u)) / wh;
                let jd = (r3_f(b + 3u) - v * r3_f(b + 6u)) / wh;
                let je = (r3_f(b + 4u) - v * r3_f(b + 7u)) / wh;
                // occluded from the projector: by a card (in projector space), or a mesh
                var hidden = false;
                if ((flags & 4u) != 0u) {
                    hidden = r3_occluded(o, b, vec2<f32>(u, v));
                    if (!hidden && aux[o + 5u] > 0u) {
                        let q = r3_h(b + 9u, vec2<f32>(x, y));
                        let st = clamp(q.xy / select(q.z, 1e-20, abs(q.z) < 1e-20), vec2<f32>(0.0), vec2<f32>(1.0));
                        let pw = r3_v3(b + 27u) + st.x * r3_v3(b + 30u) + st.y * r3_v3(b + 33u);
                        hidden = r3_meshes_block(o, pw, r3_v3(b + 63u));
                    }
                }
                if (hidden) {
                    col = vec4<f32>(0.0);
                } else {
                    col = wp_resample(o + aux[b + 23u], iw, ih, flt, true, false, clamp(u, 0.5, fw - 0.5), clamp(v, 0.5, fh - 0.5), ja, jb, jd, je);
                }
            }
        }
        if (aux[o + 14u] > 0u) {
            let q = r3_h(b + 9u, vec2<f32>(x, y));
            let st = clamp(q.xy / select(q.z, 1e-20, abs(q.z) < 1e-20), vec2<f32>(0.0), vec2<f32>(1.0));
            let pw = r3_v3(b + 27u) + st.x * r3_v3(b + 30u) + st.y * r3_v3(b + 33u);
            col = vec4<f32>(col.rgb * r3_lit(o, pw, cross(r3_v3(b + 33u), r3_v3(b + 30u))), col.a);
        }
        // sorted by depth (nearest first)
        let dd = dsum / f32(cov);
        var k = m;
        while (k > 0u && deps[k - 1u] > dd) {
            deps[k] = deps[k - 1u];
            cols[k] = cols[k - 1u];
            k--;
        }
        deps[k] = dd;
        cols[k] = col * (f32(cov) / f32(aa * aa));
        m++;
    }
    // meshes, sorted with the cards
    let nm = min(aux[o + 5u], 8u);
    for (var c = 0u; c < nm; c++) {
        let fr = r3_mesh(o, o + aux[o + 6u] + c * 112u, x, y, clamp(aux[o + 7u], 1u, aa), near, far, flt, pid);
        if (pid > 0u) {
            if (fr.ok && fr.d < bd) {
                bd = fr.d;
                bv = fr.pv;
            }
            continue;
        }
        if (!fr.ok || m >= 24u) {
            continue;
        }
        var k = m;
        while (k > 0u && deps[k - 1u] > fr.d) {
            deps[k] = deps[k - 1u];
            cols[k] = cols[k - 1u];
            k--;
        }
        deps[k] = fr.d;
        cols[k] = fr.col;
        m++;
    }
    // the point, sorted with the cards and meshes (opaque, between the clipping planes)
    let pt = pd > 0.0 && pd >= near && pd <= far;
    if (pid > 0u) {
        if (pt && pd < bd) {
            bv = pv;
        }
        return bv;
    }
    if (pt && m < 24u) {
        var k = m;
        while (k > 0u && deps[k - 1u] > pd) {
            deps[k] = deps[k - 1u];
            cols[k] = cols[k - 1u];
            k--;
        }
        deps[k] = pd;
        cols[k] = pv;
        m++;
    }
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < m; k++) {
        acc = acc + (1.0 - acc.a) * cols[k];
    }
    return acc;
}

@compute @workgroup_size(16, 16, 1)
fn k_render3d(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let tab = j.pad2;
    let ns = clamp(aux[tab], 1u, 64u);
    let x = f32(j.tx * TILE + g.x) + 0.5;
    let y = f32(j.ty * TILE + g.y) + 0.5;
    let o0 = tab + aux[tab + 1u];
    // the points' fragment at this pixel
    var pv = vec4<f32>(0.0);
    var pd = 0.0;
    if (j.a[6] != NONE) {
        pd = bitcast<f32>(rd(j.a[6], (g.y * TILE + g.x) * 2u));
        if (pd > 0.0) {
            pv = rw_load_f(j.a[5], j.b[5], g.x, g.y);
        }
    }
    if (aux[o0 + 11u] > 0u) {
        // data pass (one instant), float
        let bv = r3_shade(o0, x, y, pv, pd);
        let i = (g.y * TILE + g.x) * 2u;
        wr(j.out, i, bitcast<u32>(bv.x));
        wr(j.out, i + 1u, bitcast<u32>(bv.y));
        wr(j.pad3, i, bitcast<u32>(bv.z));
        wr(j.pad3, i + 1u, bitcast<u32>(bv.w));
        return;
    }
    // motion blur: the instants averaged
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < ns; k++) {
        acc = acc + r3_shade(tab + aux[tab + 1u + k], x, y, pv, pd);
    }
    acc = acc / f32(ns);
    let bgc = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    store(j.out, g.x, g.y, acc + (1.0 - acc.a) * bgc);
}

// ------------------------------------------------------------------- retime --
// Retime (retime.rs): aux from pad2: [motion, t (f32), filter, width, height, full-resolution
// pixels per pixel (f32), table A offset, table B offset (from the block), flow offset in geo,
// 0 × 7], then the input's tile tables at frames a and a + 1. Flow in geo: [w, h, full-resolution
// pixels per flow pixel (f32), a → a+1 (2 × w × h f32), a+1 → a].

fn rt_flow(fo: u32, field: u32, q: vec2<f32>) -> vec2<f32> {
    let w = geo[fo];
    let h = geo[fo + 1u];
    let base = fo + 3u + field * w * h * 2u;
    let x0 = floor(q.x);
    let y0 = floor(q.y);
    let fx = q.x - x0;
    let fy = q.y - y0;
    var r = vec2<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let xi = clamp(i32(x0) + i32(k & 1u), 0, i32(w) - 1);
        let yi = clamp(i32(y0) + i32(k >> 1u), 0, i32(h) - 1);
        let i = base + (u32(yi) * w + u32(xi)) * 2u;
        let wx = select(1.0 - fx, fx, (k & 1u) == 1u);
        let wy = select(1.0 - fy, fy, (k >> 1u) == 1u);
        r = r + vec2<f32>(g_f(i), g_f(i + 1u)) * wx * wy;
    }
    return r;
}

@compute @workgroup_size(16, 16, 1)
fn k_retime(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let o = j.pad2;
    let t = bitcast<f32>(aux[o + 1u]);
    let flt = aux[o + 2u];
    let iw = aux[o + 3u];
    let ih = aux[o + 4u];
    let s = bitcast<f32>(aux[o + 5u]);
    let p = vec2<f32>(f32(j.tx * TILE + g.x) + 0.5, f32(j.ty * TILE + g.y) + 0.5);
    var pa = p;
    var pb = p;
    var wa = 1.0 - t;
    var wb = t;
    if (aux[o] == 1u) {
        let fo = aux[o + 8u];
        let k = bitcast<f32>(geo[fo + 2u]) / s;
        // flow pixel of a position at this level
        let fq = p / k - 0.5;
        pa = p - t * rt_flow(fo, 0u, fq) * k;
        pb = p - (1.0 - t) * rt_flow(fo, 1u, fq) * k;
        // the points found really move to p (forward and backward flows agree): otherwise an
        // occlusion, the other frame counts more
        let ea = length(pa + t * rt_flow(fo, 0u, pa / k - 0.5) * k - p);
        let eb = length(pb + (1.0 - t) * rt_flow(fo, 1u, pb / k - 0.5) * k - p);
        wa = (1.0 - t) * exp(-0.5 * ea * ea);
        wb = t * exp(-0.5 * eb * eb);
        if (wa + wb < 1e-4) {
            wa = 1.0 - t;
            wb = t;
        }
    }
    let fw = f32(iw);
    let fh = f32(ih);
    let ca = wp_resample(o + aux[o + 6u], iw, ih, flt, true, false, clamp(pa.x, 0.5, fw - 0.5), clamp(pa.y, 0.5, fh - 0.5), 1.0, 0.0, 0.0, 1.0);
    let cb = wp_resample(o + aux[o + 7u], iw, ih, flt, true, false, clamp(pb.x, 0.5, fw - 0.5), clamp(pb.y, 0.5, fh - 0.5), 1.0, 0.0, 0.0, 1.0);
    store(j.out, g.x, g.y, (ca * wa + cb * wb) / (wa + wb));
}

// Relight (relight.rs): one light added from the N / P passes. a[0] the image, a[1]/b[1] N,
// a[2]/b[2] P, a[3]/b[3] the albedo (none: the image), each half or float (p[1], p[2], p[3]);
// p[0] 0 directional, 1 point, 2 spot; p[4] camera known (specular); p[5] the light alone.
// aux at pad2: colour × gain, position, direction (towards the light; a spot's aim), camera,
// cone cosines (outer, inner), falloff distance, wrap, specular, shininess.
fn rl_pass(s0: u32, s1: u32, f: f32, x: u32, y: u32) -> vec4<f32> {
    if (s0 == NONE) {
        return vec4<f32>(0.0);
    }
    if (f > 0.5 && s1 != NONE) {
        return rw_load_f(s0, s1, x, y);
    }
    return load(s0, x, y);
}

fn rl_aux(o: u32) -> f32 {
    return bitcast<f32>(aux[o]);
}

fn rl_aux3(o: u32) -> vec3<f32> {
    return vec3<f32>(rl_aux(o), rl_aux(o + 1u), rl_aux(o + 2u));
}

// The hollows around pixel (x, y), its position q and unit normal n: the share of the points
// around that stand in front of it, within `reach`. aux at t: 16 turns of 48 offsets, then the
// tiles of N and P (relight.rs, hollow_block).
const RL_SAMPLES: u32 = 48u;
fn rl_hollow(j: Job, t: u32, x: i32, y: i32, q: vec3<f32>, n: vec3<f32>, reach: f32) -> f32 {
    let turn = t + ((u32(y) & 3u) * 4u + (u32(x) & 3u)) * RL_SAMPLES * 2u;
    let tab = t + 16u * RL_SAMPLES * 2u;
    let ox = i32(aux[tab]);
    let oy = i32(aux[tab + 1u]);
    let nx = i32(aux[tab + 2u]);
    let ny = i32(aux[tab + 3u]);
    var o = 0.0;
    for (var i = 0u; i < RL_SAMPLES; i = i + 1u) {
        let sx = x + bitcast<i32>(aux[turn + i * 2u]);
        let sy = y + bitcast<i32>(aux[turn + i * 2u + 1u]);
        if (sx < 0 || sy < 0 || sx >= i32(j.w) || sy >= i32(j.h)) {
            continue;
        }
        let dx = i32(u32(sx) / TILE) - ox;
        let dy = i32(u32(sy) / TILE) - oy;
        if (dx < 0 || dy < 0 || dx >= nx || dy >= ny) {
            continue;
        }
        let e = tab + 4u + u32(dy * nx + dx) * 4u;
        let lx = u32(sx) % TILE;
        let ly = u32(sy) % TILE;
        if (length(rl_pass(aux[e], aux[e + 1u], j.p[1], lx, ly).xyz) <= 0.05) {
            continue;
        }
        let v = rl_pass(aux[e + 2u], aux[e + 3u], j.p[2], lx, ly).xyz - q;
        let m = length(v) + 1e-9;
        o = o + max(dot(v / m, n) - 0.12, 0.0) * (1.0 - smoothstep(reach * 0.5, reach * 2.0, m));
    }
    return clamp(o / f32(RL_SAMPLES) * 2.4, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn k_relight(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    if (j.tx * TILE + g.x >= j.w || j.ty * TILE + g.y >= j.h) {
        return;
    }
    // (an infinite pixel as the largest half, as it is stored: × 0 it would not be a number)
    let src = half_sat(load_or(j.a[0], g.x, g.y, vec4<f32>(0.0)));
    let nraw = rl_pass(j.a[1], j.b[1], j.p[1], g.x, g.y).xyz;
    let o = j.pad2;
    var lit = vec3<f32>(0.0);
    var base = src.rgb;
    let nl = length(nraw);
    if (nl > 1e-6) {
        let n = nraw / nl;
        let pos = rl_pass(j.a[2], j.b[2], j.p[2], g.x, g.y).xyz;
        let col = rl_aux3(o);
        let ld = rl_aux3(o + 6u);
        let fref = rl_aux(o + 14u);
        let wrap = rl_aux(o + 15u);
        let spec = rl_aux(o + 16u);
        let shin = rl_aux(o + 17u);
        var l = ld;
        var atten = 1.0;
        var cone = 1.0;
        let kind = u32(j.p[0] + 0.5);
        if (kind != 0u) {
            let v = rl_aux3(o + 3u) - pos;
            let dist = length(v);
            l = v / max(dist, 1e-9);
            if (fref > 0.0) {
                let dd = max(dist, fref * 0.05);
                atten = (fref * fref) / (dd * dd);
            }
            if (kind == 2u) {
                cone = smoothstep(rl_aux(o + 12u), rl_aux(o + 13u), dot(-l, ld));
                atten = atten * cone;
            }
        }
        let ndl = dot(n, l);
        let diff = max((ndl + wrap) / (1.0 + wrap), 0.0);
        var alb = src.rgb;
        if (j.a[3] != NONE) {
            alb = rl_pass(j.a[3], j.b[3], j.p[3], g.x, g.y).rgb;
        }
        lit = alb * diff * col * atten;
        // specular (normalized Blinn-Phong), seen from the camera
        if (j.p[4] > 0.5 && spec > 0.0 && ndl > 0.0) {
            let vd = normalize(rl_aux3(o + 9u) - pos);
            let hv = normalize(l + vd);
            lit = lit + col * atten * spec * pow(max(dot(n, hv), 0.0), shin) * (shin + 8.0) / 25.1327;
        }
        if (j.p[6] < 0.5) {
            lit = vec3<f32>(0.0);
        }
        // relief: the image itself multiplied (relight.rs)
        if (j.p[7] > 0.5 && nl > 0.05) {
            let there = smoothstep(0.05, 0.6, nl);
            // highlights are not pushed further
            let room = 1.0 - smoothstep(0.45, 1.2, max(src.r, max(src.g, src.b)));
            var stops = rl_aux(o + 18u) * (ndl * 0.9 - 0.25) * cone;
            if (stops > 0.0) {
                stops = stops * room;
            }
            let away = rl_aux3(o + 9u) - pos;
            let dist = length(away);
            let hollows = rl_aux(o + 25u);
            if (hollows != 0.0) {
                let reach = max(rl_aux(o + 26u) + rl_aux(o + 27u) * dist, 1e-9);
                stops = stops - hollows * 1.6 * rl_hollow(j, o + 28u, i32(j.tx * TILE + g.x), i32(j.ty * TILE + g.y), pos, n, reach);
            }
            var rim = 0.0;
            if (rl_aux(o + 19u) != 0.0) {
                let turned = clamp(1.0 - abs(dot(n, away / max(dist, 1e-9))), 0.0, 1.0);
                rim = rl_aux(o + 19u) * pow(turned, rl_aux(o + 20u)) * there * room;
            }
            let glass = rl_aux(o + 21u);
            base = src.rgb * exp2(stops * there) * (1.0 + rim * (1.0 - glass)) + rl_aux3(o + 22u) * rim * glass * (0.02 + 0.6 * src.rgb);
        }
    }
    if (j.p[5] > 0.5) {
        store(j.out, g.x, g.y, vec4<f32>(lit, src.a));
        return;
    }
    store(j.out, g.x, g.y, vec4<f32>(base + lit, src.a));
}

// -------------------------------------------------- premult / unpremult --
// Premult / Unpremult (utility.rs, PremultParams::apply). a[4], a[5]: the layer (slot pair if
// float, p[1]); b[4]: the input's rgba, whose alpha is used. p[0] 1 = divide (left as it is where
// the alpha is 0), p[2] channels processed (3: rgb of rgba, 4: every channel of another layer),
// p[3] 1 − alpha. Float output in out + pad2.
@compute @workgroup_size(16, 16, 1)
fn k_premult(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let fl = j.p[1] > 0.5;
    var v = vec4<f32>(0.0);
    if (j.a[4] != NONE) {
        if (fl) {
            v = rw_load_f(j.a[4], j.a[5], g.x, g.y);
        } else {
            v = load(j.a[4], g.x, g.y);
        }
    }
    var a = load_or(j.b[4], g.x, g.y, vec4<f32>(0.0)).a;
    if (j.p[3] > 0.5) {
        a = 1.0 - a;
    }
    var r = v * a;
    if (j.p[0] > 0.5) {
        r = select(v, v / a, a != 0.0);
    }
    let on = vec4<f32>(0.0, 1.0, 2.0, 3.0) < vec4<f32>(j.p[2] - 0.5);
    let o = select(v, r, on);
    if (fl) {
        rw_store_f(j, g.x, g.y, o);
    } else {
        store(j.out, g.x, g.y, o);
    }
}

// ------------------------------------------------------------ dissolve --
// Dissolve (DissolveParams::apply): a[4] input 0, a[5] input 1 (missing: black), b[4] mask.
// p[0] amount 0..1, p[1] invert mask. Exact at 0 and 1.
@compute @workgroup_size(16, 16, 1)
fn k_dissolve(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let a = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let b = load_or(j.a[5], g.x, g.y, vec4<f32>(0.0));
    let t = clamp(j.p[0], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[1]);
    var o = a + (b - a) * t;
    if (t <= 0.0) {
        o = a;
    } else if (t >= 1.0) {
        o = b;
    }
    store(j.out, g.x, g.y, o);
}

// --------------------------------------------------------------- keyer --
// Keyer (KeyerParams::apply): p[0] operation (KEYER_OPS), p[1..4] range A ≤ B ≤ C ≤ D, p[5]
// invert, p[6] output (0 alpha, 1 premultiplied, 2 matte), p[7] mix, p[8] invert mask; a[4]
// input, b[4] mask.
fn ky_value(op: u32, c: vec4<f32>) -> f32 {
    switch op {
        case 1u: { return c.r; }
        case 2u: { return c.g; }
        case 3u: { return c.b; }
        case 4u: { return c.a; }
        case 5u: {
            let mx = max(max(c.r, c.g), c.b);
            let mn = min(min(c.r, c.g), c.b);
            if (mx > 0.0) {
                return (mx - mn) / mx;
            }
            return 0.0;
        }
        case 6u: { return max(max(c.r, c.g), c.b); }
        case 7u: { return min(min(c.r, c.g), c.b); }
        case 8u: { return c.g - max(c.r, c.b); }
        case 9u: { return c.b - max(c.r, c.g); }
        default: { return 0.2722287 * c.r + 0.6740818 * c.g + 0.0536895 * c.b; }
    }
}

@compute @workgroup_size(16, 16, 1)
fn k_keyer(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let v = ky_value(u32(j.p[0] + 0.5), src);
    let ra = j.p[1];
    let rb = j.p[2];
    let rc = j.p[3];
    let rd_ = j.p[4];
    var k = 0.0;
    // (a NaN fails every comparison: no key)
    if (!(v >= ra)) {
        k = 0.0;
    } else if (v < rb) {
        k = (v - ra) / (rb - ra);
    } else if (v <= rc || rd_ <= rc) {
        k = 1.0;
    } else if (v < rd_) {
        k = (rd_ - v) / (rd_ - rc);
    }
    if (j.p[5] > 0.5) {
        k = 1.0 - k;
    }
    let omode = u32(j.p[6] + 0.5);
    var o = vec4<f32>(src.rgb, k);
    if (omode == 1u) {
        o = vec4<f32>(src.rgb * k, k);
    } else if (omode == 2u) {
        o = vec4<f32>(k);
    }
    let m = clamp(j.p[7], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[8]);
    var r = src + (o - src) * m;
    if (m >= 1.0) {
        r = o;
    } else if (m <= 0.0) {
        r = src;
    }
    store(j.out, g.x, g.y, r);
}

// ------------------------------------------------------------- sharpen --
// Sharpen (SharpenParams::apply): a[4] input, a[5] its blur, b[4] mask. p[0] amount, p[1..4]
// channels r, g, b, a, p[5] mix, p[6] invert mask.
@compute @workgroup_size(16, 16, 1)
fn k_sharpen(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let bl = load_or(j.a[5], g.x, g.y, src);
    let on = vec4<f32>(j.p[1], j.p[2], j.p[3], j.p[4]) > vec4<f32>(0.5);
    let o = select(src, src + j.p[0] * (src - bl), on);
    let m = clamp(j.p[5], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[6]);
    var r = src + (o - src) * m;
    if (m >= 1.0) {
        r = o;
    } else if (m <= 0.0) {
        r = src;
    }
    store(j.out, g.x, g.y, r);
}

// -------------------------------------------------------------- median --
// Median (MedianParams): a = the input's 3 × 3 tile neighbourhood, b[4] mask. p[0] radius (≤ 3),
// p[1..4] channels r, g, b, a, p[5] mix, p[6] invert mask. Per channel, selection of the smallest
// values up to the middle one (MedianParams::median: same comparisons). p[7] specks only: the
// pixel takes the medians only when it shines alone (MedianParams::is_speck): brighter than
// p[8] × the median brightness + p[9], with at most p[10] neighbours half as bright.
// Largest colour channel (MedianParams::brightness).
fn speck_brightness(c: vec4<f32>) -> f32 {
    let m = select(c.r, c.g, c.g > c.r);
    return select(m, c.b, c.b > m);
}

@compute @workgroup_size(16, 16, 1)
fn k_median(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let gx = i32(j.tx * TILE + g.x);
    let gy = i32(j.ty * TILE + g.y);
    let src = sample_nb(j.a, j.tx, j.ty, j.w, j.h, gx, gy);
    let r = clamp(i32(j.p[0] + 0.5), 0, 3);
    var o = src;
    if (r > 0) {
        var win: array<vec4<f32>, 49>;
        var n = 0;
        for (var dy = -r; dy <= r; dy = dy + 1) {
            for (var dx = -r; dx <= r; dx = dx + 1) {
                win[n] = sample_nb(j.a, j.tx, j.ty, j.w, j.h, gx + dx, gy + dy);
                n = n + 1;
            }
        }
        let mid = n / 2;
        var med = src;
        // (an array is indexed by a variable only through a var)
        var pv = j.p;
        for (var c = 0; c < 4; c = c + 1) {
            if (pv[1 + c] <= 0.5) {
                continue;
            }
            var s: array<f32, 49>;
            for (var i = 0; i < n; i = i + 1) {
                s[i] = win[i][c];
            }
            for (var k = 0; k <= mid; k = k + 1) {
                var mi = k;
                for (var i = k + 1; i < n; i = i + 1) {
                    if (s[i] < s[mi]) {
                        mi = i;
                    }
                }
                let tmp = s[k];
                s[k] = s[mi];
                s[mi] = tmp;
            }
            med[c] = s[mid];
        }
        var take = true;
        if (j.p[7] > 0.5) {
            let own = speck_brightness(src);
            var b: array<f32, 49>;
            var near = 0;
            for (var i = 0; i < n; i = i + 1) {
                b[i] = speck_brightness(win[i]);
                if (i != mid && b[i] > 0.5 * own) {
                    near = near + 1;
                }
            }
            for (var k = 0; k <= mid; k = k + 1) {
                var mi = k;
                for (var i = k + 1; i < n; i = i + 1) {
                    if (b[i] < b[mi]) {
                        mi = i;
                    }
                }
                let tmp = b[k];
                b[k] = b[mi];
                b[mi] = tmp;
            }
            take = own > j.p[8] * b[mid] + j.p[9] && f32(near) <= j.p[10];
        }
        if (take) {
            o = med;
        }
    }
    let m = clamp(j.p[5], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[6]);
    var res = src + (o - src) * m;
    if (m >= 1.0) {
        res = o;
    } else if (m <= 0.0) {
        res = src;
    }
    store(j.out, g.x, g.y, res);
}

// --------------------------------------------------------------- matte --
// Matte (MatteParams): a[4] input rgba. p[0] output (0 alpha, 1 premultiplied, 2 matte only,
// 3 overlay: the image darkened outside, tinted red inside), p[1] invert, p[2] decontamination
// (alpha, premultiplied: the edges' colours lose the rest's part). Its objects: a table
// of pad3 lines of 8 words at aux[pad2] (matte::OBJECT_WORDS): data offset, matte width,
// height, colour grid width, height (0: no colour maps), alpha range low, high (f32 bits),
// refinement amount (f32 bits). At the data offset, half floats two per word (y down): the
// matte, the zone where the colours decide (same size), then the colour maps (cells of 24
// halves: the object's four rgb, the rest's four). In the zone, the share of the object's
// colour rather than the rest's in the pixel's colour (averaged over 3 × 3 pixels) replaces
// the model's matte (as adam_matte::image::colour_share); elsewhere the model's matte is firmed
// up. The node's matte is the union of its objects'. Brush
// strokes (apply_strokes' layout): b[1] strokes at aux[b[0]] where the colours decide too, then
// b[3] at aux[b[2]] added to / removed from the matte.
fn aux_half(base: u32, i: u32) -> f32 {
    let w = unpack2x16float(aux[base + i / 2u]);
    return select(w.x, w.y, (i & 1u) == 1u);
}

// a plane of w × h halves at aux[base], bilinear at the normalised position n (pixel centres)
fn matte_bilinear(base: u32, w: i32, h: i32, n: vec2<f32>) -> f32 {
    let u = n.x * f32(w) - 0.5;
    let t = n.y * f32(h) - 0.5;
    let x0 = i32(floor(u));
    let y0 = i32(floor(t));
    let fx = u - f32(x0);
    let fy = t - f32(y0);
    let xa = clamp(x0, 0, w - 1);
    let xb = clamp(x0 + 1, 0, w - 1);
    let ya = clamp(y0, 0, h - 1);
    let yb = clamp(y0 + 1, 0, h - 1);
    let top = mix(aux_half(base, u32(ya * w + xa)), aux_half(base, u32(ya * w + xb)), fx);
    let bot = mix(aux_half(base, u32(yb * w + xa)), aux_half(base, u32(yb * w + xb)), fx);
    return mix(top, bot, fy);
}

// colour k (0..3 the object's, 4..7 the rest's) of a cw × ch grid of colour maps at cell (x, y)
fn matte_cell(base: u32, cw: i32, ch: i32, x: i32, y: i32, k: u32) -> vec3<f32> {
    let c = u32(clamp(y, 0, ch - 1) * cw + clamp(x, 0, cw - 1)) * 24u + k * 3u;
    return vec3<f32>(aux_half(base, c), aux_half(base, c + 1u), aux_half(base, c + 2u));
}

fn matte_colour(base: u32, cw: i32, ch: i32, n: vec2<f32>, k: u32) -> vec3<f32> {
    let u = n.x * f32(cw) - 0.5;
    let t = n.y * f32(ch) - 0.5;
    let x0 = i32(floor(u));
    let y0 = i32(floor(t));
    let fx = u - f32(x0);
    let fy = t - f32(y0);
    let top = mix(matte_cell(base, cw, ch, x0, y0, k), matte_cell(base, cw, ch, x0 + 1, y0, k), fx);
    let bot = mix(matte_cell(base, cw, ch, x0, y0 + 1, k), matte_cell(base, cw, ch, x0 + 1, y0 + 1, k), fx);
    return mix(top, bot, fy);
}

// share of b rather than a in c (projection, 0..1)
fn matte_share(c: vec3<f32>, b: vec3<f32>, a: vec3<f32>) -> f32 {
    let d = b - a;
    return clamp(dot(c - a, d) / max(dot(d, d), 1e-8), 0.0, 1.0);
}

fn matte_to_segment(c: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
    return length(c - mix(a, b, matte_share(c, b, a)));
}

// distance from c to the line through a and b, taken up to one segment past each end (a colour
// more of one side than its colour is still that side; adam_matte::image::to_line, BEYOND)
fn matte_to_line(c: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
    let d = b - a;
    let t = clamp(dot(c - a, d) / max(dot(d, d), 1e-8), -1.0, 2.0);
    return length(c - a - t * d);
}

// the object's colour and the rest's whose mix (or its line past either end) is nearest c
fn matte_pair(c: vec3<f32>, col: array<vec3<f32>, 8>) -> array<vec3<f32>, 2> {
    var best = array<vec3<f32>, 2>(col[0], col[4]);
    var best_res = 3.0e38;
    for (var i = 0u; i < 4u; i++) {
        for (var k = 4u; k < 8u; k++) {
            let res = matte_to_line(c, col[k], col[i]);
            if (res < best_res) {
                best = array<vec3<f32>, 2>(col[i], col[k]);
                best_res = res;
            }
        }
    }
    return best;
}

// shares within 4 % of 0 or 1 are 0 or 1 (adam_matte::image::clip)
fn matte_clip(a: f32) -> f32 {
    return clamp((a - 0.04) / 0.92, 0.0, 1.0);
}

// the object's share in c and how far it can be trusted: the mix of one of the object's
// colours and one of the rest's that explains c best (contrast and fit); a mix of two of one
// side's own colours is all that side unless a mix of both explains c 1.2 times better
// (adam_matte::image::colour_share, CONTRAST, PURE)
fn matte_colour_share(c: vec3<f32>, col: array<vec3<f32>, 8>) -> vec2<f32> {
    var best = vec2<f32>(0.0);
    var best_res = 3.0e38;
    var span = 0.0;
    for (var i = 0u; i < 4u; i++) {
        for (var k = 4u; k < 8u; k++) {
            let s = col[i];
            let o = col[k];
            let dd = dot(s - o, s - o);
            span = max(span, sqrt(dd));
            let res = matte_to_line(c, o, s);
            if (res < best_res) {
                let contrast = smoothstep(0.005, 0.03, dd / (dot(s, s) + dot(o, o) + 1e-4));
                let fit = 1.0 - smoothstep(0.15, 0.4, res / max(sqrt(dd), 1e-4));
                best = vec2<f32>(matte_clip(matte_share(c, s, o)), contrast * fit);
                best_res = res;
            }
        }
    }
    for (var side = 0u; side < 8u; side += 4u) {
        for (var a = 0u; a < 4u; a++) {
            for (var b = a + 1u; b < 4u; b++) {
                let res = matte_to_segment(c, col[side + a], col[side + b]);
                if (res < best_res * 1.2) {
                    best = vec2<f32>(select(0.0, 1.0, side == 0u), 1.0 - smoothstep(0.15, 0.4, res / max(span, 1e-4)));
                    best_res = res;
                }
            }
        }
    }
    return best;
}

@compute @workgroup_size(16, 16, 1)
fn k_matte(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let v = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let n = vec2<f32>((f32(j.tx * TILE + g.x) + 0.5) / f32(j.w), (f32(j.ty * TILE + g.y) + 0.5) / f32(j.h));
    let px = (vec2<f32>(f32(j.tx * TILE + g.x), f32(j.ty * TILE + g.y)) + 0.5) * f32(1u << j.level);
    // the refining brush: where the colours decide, for every object
    var painted = 0.0;
    if (j.b[1] > 0u && j.b[1] != NONE) {
        painted = apply_stroke_list(j, j.b[0], j.b[1], px, 0.0);
    }
    // the colour averaged over 3 × 3 pixels (the image's grain), within the tile
    var avg = v.rgb;
    if (j.a[4] != NONE) {
        let wx = min(TILE, j.w - j.tx * TILE) - 1u;
        let wy = min(TILE, j.h - j.ty * TILE) - 1u;
        avg = vec3<f32>(0.0);
        for (var q = 0u; q < 9u; q++) {
            let x = u32(clamp(i32(g.x) + i32(q % 3u) - 1, 0, i32(wx)));
            let y = u32(clamp(i32(g.y) + i32(q / 3u) - 1, 0, i32(wy)));
            avg += load(j.a[4], x, y).rgb / 9.0;
        }
    }
    var m = 0.0;
    // decontamination, from the object the matte comes from: its colour minus the rest's, and
    // the object's share in the pixel (its colours' where they can be trusted, else the matte)
    var kept = vec3<f32>(0.0);
    var spill = vec3<f32>(0.0);
    var share = 0.0;
    let decontaminate = j.p[0] < 1.5 && j.p[2] > 0.0;
    for (var k = 0u; k < j.pad3; k = k + 1u) {
        let o = j.pad2 + k * 8u;
        let base = aux[o];
        let mw = i32(aux[o + 1u]);
        let mh = i32(aux[o + 2u]);
        let cw = i32(aux[o + 3u]);
        let ch = i32(aux[o + 4u]);
        let lo = bitcast<f32>(aux[o + 5u]);
        let hi = bitcast<f32>(aux[o + 6u]);
        var mk = clamp((matte_bilinear(base, mw, mh, n) - lo) / max(hi - lo, 1e-6), 0.0, 1.0);
        if (cw > 0) {
            let amount = bitcast<f32>(aux[o + 7u]);
            // outside the zone the model's matte firmed up (its soft fuzz far from the edges)
            mk = mix(mk, smoothstep(0.3, 0.7, mk), amount);
            let plane = (u32(mw) * u32(mh) + 1u) / 2u;
            let edge = max(matte_bilinear(base + plane, mw, mh, n) * amount, painted);
            if (edge > 0.0 || decontaminate) {
                let cb = base + 2u * plane;
                var col: array<vec3<f32>, 8>;
                for (var q = 0u; q < 8u; q++) {
                    col[q] = matte_colour(cb, cw, ch, n, q);
                }
                let a = matte_colour_share(avg, col);
                if (edge > 0.0) {
                    mk = mix(mk, a.x, edge * a.y);
                }
                if (decontaminate && mk > m) {
                    let pair = matte_pair(avg, col);
                    kept = pair[0];
                    spill = pair[0] - pair[1];
                    share = mix(mk, a.x, a.y);
                }
            }
        }
        m = max(m, mk);
    }
    if (j.b[3] > 0u && j.b[3] != NONE) {
        m = apply_stroke_list(j, j.b[2], j.b[3], px, m);
    }
    if (j.p[1] > 0.5) {
        m = 1.0 - m;
        kept -= spill;
        spill = -spill;
        share = 1.0 - share;
    }
    // the edges' colours without the rest's part: c = a × kept + (1 - a) × other, so the kept
    // colour is c + (1 - a) × (kept - other), no farther than the kept side's colour; only
    // where the matte has some of it (the rest's own pixels stay)
    var rgb = v.rgb;
    if (decontaminate) {
        let amount = j.p[2] * clamp(m * 20.0, 0.0, 1.0);
        rgb = clamp(v.rgb + (1.0 - share) * spill * amount, min(v.rgb, kept), max(v.rgb, kept));
    }
    var o = vec4<f32>(rgb, m);
    if (j.p[0] > 2.5) {
        // outside darkened, inside tinted red
        o = vec4<f32>(mix(v.rgb * 0.3, mix(v.rgb, vec3<f32>(1.0, 0.2, 0.15), 0.35), m), v.a);
    } else if (j.p[0] > 1.5) {
        o = vec4<f32>(m);
    } else if (j.p[0] > 0.5) {
        o = vec4<f32>(rgb * m, m);
    }
    store(j.out, g.x, g.y, o);
}

// ---------------------------------------------------- layer blend --
// A layer (A) onto what is below it (B), the way a layer stack does it. p[0] mode
// (LAYER_BLEND_MODES), p[1] opacity, p[2] invert mask, p[3] perceptual (0 linear, 1 sRGB
// curve, 2 gamma p[4]), p[5] seed (Dissolve), p[6] mask density. a[4] = A, b[4] = B, a[0] = mask.
// pad2: aux base of the primaries matrices (working → document, then document → working, rows
// first), NONE to blend in the working space.
// Straight colours on both sides, nothing clamped, luma 0.30 / 0.59 / 0.11 for the
// non-separable modes, no ClipColor (as measured on the reference in 32 bits).

fn lb_lum(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.3, 0.59, 0.11));
}

fn lb_setlum(c: vec3<f32>, l: f32) -> vec3<f32> {
    return c + vec3<f32>(l - lb_lum(c));
}

fn lb_sat(c: vec3<f32>) -> f32 {
    return max(max(c.r, c.g), c.b) - min(min(c.r, c.g), c.b);
}

fn lb_setsat(c: vec3<f32>, s: f32) -> vec3<f32> {
    let mx = max(max(c.r, c.g), c.b);
    let mn = min(min(c.r, c.g), c.b);
    if (mx > mn) {
        return (c - vec3<f32>(mn)) * s / (mx - mn);
    }
    return vec3<f32>(0.0);
}

// sign-preserving power
fn lb_spow(v: f32, e: f32) -> f32 {
    return sign(v) * pow(abs(v), e);
}

fn lb_encode(v: f32, kind: u32, g: f32) -> f32 {
    if (kind == 1u) {
        let a = abs(v);
        let e = select(1.055 * pow(a, 1.0 / 2.4) - 0.055, a * 12.92, a <= 0.0031308);
        return sign(v) * e;
    }
    if (kind == 2u) {
        return lb_spow(v, 1.0 / g);
    }
    return v;
}

fn lb_decode(v: f32, kind: u32, g: f32) -> f32 {
    if (kind == 1u) {
        let a = abs(v);
        let d = select(pow((a + 0.055) / 1.055, 2.4), a / 12.92, a <= 0.04045);
        return sign(v) * d;
    }
    if (kind == 2u) {
        return lb_spow(v, g);
    }
    return v;
}

// a 3 × 3 matrix stored rows first in aux at `base`, applied to `c`
fn lb_mat(base: u32, c: vec3<f32>) -> vec3<f32> {
    let r0 = vec3<f32>(bitcast<f32>(aux[base]), bitcast<f32>(aux[base + 1u]), bitcast<f32>(aux[base + 2u]));
    let r1 = vec3<f32>(bitcast<f32>(aux[base + 3u]), bitcast<f32>(aux[base + 4u]), bitcast<f32>(aux[base + 5u]));
    let r2 = vec3<f32>(bitcast<f32>(aux[base + 6u]), bitcast<f32>(aux[base + 7u]), bitcast<f32>(aux[base + 8u]));
    return vec3<f32>(dot(r0, c), dot(r1, c), dot(r2, c));
}

fn lb_encode3(c: vec3<f32>, kind: u32, g: f32) -> vec3<f32> {
    return vec3<f32>(lb_encode(c.r, kind, g), lb_encode(c.g, kind, g), lb_encode(c.b, kind, g));
}

fn lb_decode3(c: vec3<f32>, kind: u32, g: f32) -> vec3<f32> {
    return vec3<f32>(lb_decode(c.r, kind, g), lb_decode(c.g, kind, g), lb_decode(c.b, kind, g));
}

// Hard Light: multiply below 0.5, screen above (b = below, s = source)
fn lb_hardlight(b: f32, s: f32) -> f32 {
    if (s <= 0.5) {
        return b * 2.0 * s;
    }
    let t = 2.0 * s - 1.0;
    return b + t - b * t;
}

// separable modes, one channel: b = below, s = the layer
fn lb_sep(mode: u32, b: f32, s: f32) -> f32 {
    switch mode {
        case 2u: { return min(b, s); }
        case 3u: { return b * s; }
        case 4u: {
            // Color Burn: 1 - (1 - b) / s
            if (s <= 0.0) { return select(1.0, 0.0, b < 1.0); }
            return 1.0 - (1.0 - b) / s;
        }
        case 5u: { return b + s - 1.0; }
        case 7u: { return max(b, s); }
        case 8u: { return b + s - b * s; }
        case 9u: {
            // Color Dodge: b / (1 - s)
            if (s >= 1.0) { return select(0.0, 1.0, b > 0.0); }
            return b / (1.0 - s);
        }
        case 10u: { return b + s; }
        case 12u: { return lb_hardlight(s, b); }
        case 13u: {
            // Soft Light (W3C), inputs not clamped
            if (s <= 0.5) { return b - (1.0 - 2.0 * s) * b * (1.0 - b); }
            let d = select(sqrt(max(b, 0.0)), ((16.0 * b - 12.0) * b + 4.0) * b, b <= 0.25);
            return b + (2.0 * s - 1.0) * (d - b);
        }
        case 14u: { return lb_hardlight(b, s); }
        case 15u: {
            // Vivid Light: burn below 0.5, dodge above
            if (s <= 0.5) {
                let t = 2.0 * s;
                if (t <= 0.0) { return select(1.0, 0.0, b < 1.0); }
                return 1.0 - (1.0 - b) / t;
            }
            let t2 = 2.0 * (s - 0.5);
            if (t2 >= 1.0) { return select(0.0, 1.0, b > 0.0); }
            return b / (1.0 - t2);
        }
        case 16u: { return b + 2.0 * s - 1.0; }
        case 17u: {
            if (s <= 0.5) { return min(b, 2.0 * s); }
            return max(b, 2.0 * s - 1.0);
        }
        case 18u: { return select(0.0, 1.0, b + s >= 1.0); }
        case 19u: { return abs(b - s); }
        case 20u: { return b + s - 2.0 * b * s; }
        case 21u: { return b - s; }
        case 22u: {
            // Divide: the reference caps a division by zero near 5.5e11
            if (s == 0.0) { return select(0.0, 5.0e11 * sign(b), b != 0.0); }
            return b / s;
        }
        default: { return s; }
    }
}

fn lb_blend(mode: u32, b: vec3<f32>, s: vec3<f32>) -> vec3<f32> {
    switch mode {
        case 0u, 1u: { return s; }
        case 6u: { return select(b, s, lb_lum(s) < lb_lum(b)); }
        case 11u: { return select(b, s, lb_lum(s) > lb_lum(b)); }
        case 23u: { return lb_setlum(lb_setsat(s, lb_sat(b)), lb_lum(b)); }
        case 24u: { return lb_setlum(lb_setsat(b, lb_sat(s)), lb_lum(b)); }
        case 25u: { return lb_setlum(s, lb_lum(b)); }
        case 26u: { return lb_setlum(b, lb_lum(s)); }
        default: { return vec3<f32>(lb_sep(mode, b.r, s.r), lb_sep(mode, b.g, s.g), lb_sep(mode, b.b, s.b)); }
    }
}

fn lb_hash(x: u32, y: u32, seed: u32) -> f32 {
    var h = (x * 0x8da6b343u) ^ (y * 0xd8163841u) ^ (seed * 0xcb1ab31fu);
    h = h ^ (h >> 15u);
    h = h * 0x2c1b3c6du;
    h = h ^ (h >> 12u);
    h = h * 0x297a2d39u;
    h = h ^ (h >> 15u);
    return f32(h & 0xffffffu) / 16777216.0;
}

@compute @workgroup_size(16, 16, 1)
fn k_layer_blend(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load(j.a[4], g.x, g.y);
    let below = load(j.b[4], g.x, g.y);
    let mode = u32(j.p[0]);
    let perceptual = u32(j.p[3]);
    let gamma = j.p[4];
    // coverage of the layer: its alpha, the opacity, the mask
    // the mask, lifted towards white by its density (p[6]: 1 = as it is, 0 = no mask)
    let m = 1.0 - (1.0 - mask_at(j.a[0], g.x, g.y, j.p[2])) * clamp(j.p[6], 0.0, 1.0);
    var a = clamp(src.a, 0.0, 1.0) * clamp(j.p[1], 0.0, 1.0) * m;
    // the cut (a[1]): the alpha the colour already carries, cutting the layer out
    var cut = 1.0;
    if (j.a[1] != NONE) {
        cut = clamp(load(j.a[1], g.x, g.y).a, 0.0, 1.0);
        a = a * cut;
    }
    if (mode == 1u) {
        // Dissolve: the coverage becomes a per-pixel draw
        let x = (j.tx * 256u + g.x) << j.level;
        let y = (j.ty * 256u + g.y) << j.level;
        a = select(0.0, 1.0, lb_hash(x, y, u32(j.p[5])) < a);
    }
    let b = clamp(below.a, 0.0, 1.0);
    // straight colours
    var cs = src.rgb;
    if (src.a > 0.0) { cs = src.rgb / src.a; }
    // p[7]: the colour already carries the mask (render passes): back to its straight value
    if (j.a[1] != NONE) {
        if (cut > 1e-6) { cs = cs / cut; }
    } else if (j.p[7] > 0.5 && m > 1e-6) { cs = cs / m; }
    var cb = below.rgb;
    if (below.a > 0.0) { cb = below.rgb / below.a; }
    // the document's primaries, when they are not the working space's
    let prim = j.pad2;
    if (prim != NONE) {
        cs = lb_mat(prim, cs);
        cb = lb_mat(prim, cb);
    }
    var f = cs;
    if (mode > 1u) {
        let eb = lb_encode3(cb, perceptual, gamma);
        let es = lb_encode3(cs, perceptual, gamma);
        f = lb_decode3(lb_blend(mode, eb, es), perceptual, gamma);
    }
    // the layer's colour seen through the backdrop: where the backdrop is transparent the
    // layer shows as is, where it is opaque the mode's result
    let mixed = (1.0 - b) * cs + b * f;
    let alpha = a + b * (1.0 - a);
    var c = vec3<f32>(0.0);
    // the backdrop weighs by its own coverage: over a transparent backdrop the layer keeps its colour
    // (straight colour = the weighted sum over the resulting alpha)
    let wb = (1.0 - a) * b;
    let inv = select(0.0, 1.0 / alpha, alpha > 0.0);
    if (perceptual != 0u) {
        // perceptual: the opacity ramp is in encoded values too (the look of the reference)
        let ecb = lb_encode3(cb, perceptual, gamma);
        let em = lb_encode3(mixed, perceptual, gamma);
        c = lb_decode3((wb * ecb + a * em) * inv, perceptual, gamma);
    } else {
        c = (wb * cb + a * mixed) * inv;
    }
    if (prim != NONE) {
        c = lb_mat(prim + 9u, c);
    }
    store(j.out, g.x, g.y, vec4<f32>(c * alpha, alpha));
}

// ---------------------------------------------------- photo adjust --
// A retoucher's adjustment on linear values, nothing clamped. p[0] kind (0 Exposure, 1 Levels,
// 2 Curves, 3 Hue / Saturation, 4 Brightness / Contrast), p[1] mix, p[2] invert mask, p[3..]
// the settings of the kind; pad2 = aux base of the four curve tables (master, r, g, b: 1024
// samples over 0..1 then the slopes below 0 and above 1). a[4] = input, b[4] = mask.

const PA_SAMPLES: u32 = 1024u;

fn pa_spow(v: f32, e: f32) -> f32 {
    return sign(v) * pow(abs(v), e);
}

fn pa_curve(base: u32, which: u32, x: f32) -> f32 {
    let o = base + which * (PA_SAMPLES + 2u);
    if (x <= 0.0) {
        let s = bitcast<f32>(aux[o + PA_SAMPLES]);
        return bitcast<f32>(aux[o]) + s * x;
    }
    if (x >= 1.0) {
        let s = bitcast<f32>(aux[o + PA_SAMPLES + 1u]);
        return bitcast<f32>(aux[o + PA_SAMPLES - 1u]) + s * (x - 1.0);
    }
    let t = x * f32(PA_SAMPLES - 1u);
    let i = u32(floor(t));
    let f = t - f32(i);
    let i2 = min(i + 1u, PA_SAMPLES - 1u);
    return mix(bitcast<f32>(aux[o + i]), bitcast<f32>(aux[o + i2]), f);
}

// the hexagonal hue in degrees (0..360)
fn pa_hue_deg(c: vec3<f32>) -> f32 {
    let mx = max(max(c.r, c.g), c.b);
    let mn = min(min(c.r, c.g), c.b);
    let d = mx - mn;
    if (d <= 0.0) { return 0.0; }
    var h = 0.0;
    if (mx == c.r) {
        h = (c.g - c.b) / d;
        if (h < 0.0) { h = h + 6.0; }
    } else if (mx == c.g) {
        h = (c.b - c.r) / d + 2.0;
    } else {
        h = (c.r - c.g) / d + 4.0;
    }
    return h * 60.0;
}

// a Hue / Saturation range's weight at hue h (its four limits at aux[base..], degrees, wrapping)
fn pa_range_w(h: f32, base: u32) -> f32 {
    let a = bitcast<f32>(aux[base]);
    let b = bitcast<f32>(aux[base + 1u]);
    let c = bitcast<f32>(aux[base + 2u]);
    let d = bitcast<f32>(aux[base + 3u]);
    let t = pa_wrap360(h - a);
    let span = pa_wrap360(d - a);
    if (t > span) { return 0.0; }
    let up = pa_wrap360(b - a);
    let full = pa_wrap360(c - a);
    if (t < up) { return t / max(up, 1e-6); }
    if (t <= full) { return 1.0; }
    return (span - t) / max(span - full, 1e-6);
}

fn pa_wrap360(x: f32) -> f32 {
    return x - 360.0 * floor(x / 360.0);
}

// Hue / Saturation's saturation (measured): around L = (max + min) / 2, by 1 + k below 0, else by
// 1 / (1 - k) kept so the HSL saturation stays within 1; a range's weight w mixes the factor with 1
fn pa_hs_sat(v: vec3<f32>, k: f32, w: f32) -> vec3<f32> {
    if (k == 0.0 || w <= 0.0) { return v; }
    let mx = max(max(v.r, v.g), v.b);
    let mn = min(min(v.r, v.g), v.b);
    let l = (mx + mn) * 0.5;
    var full = 1.0 + k;
    if (k > 0.0) { full = 1.0 / max(1.0 - k, 1.0 / 128.0); }
    var f = 1.0 + w * (full - 1.0);
    if (k > 0.0) {
        let s = (mx - mn) / max(1.0 - abs(2.0 * l - 1.0), 1e-6);
        if (s > 0.0) { f = min(f, 1.0 / s); }
    }
    return vec3<f32>(l) + (v - vec3<f32>(l)) * f;
}

// hue rotation on the hexagonal hue: max, min keep their values, the middle channel moves
fn pa_hue_rotate(c: vec3<f32>, degrees: f32) -> vec3<f32> {
    let mx = max(max(c.r, c.g), c.b);
    let mn = min(min(c.r, c.g), c.b);
    let d = mx - mn;
    if (d <= 0.0) {
        return c;
    }
    // hue in sixths (0..6)
    var h = 0.0;
    if (mx == c.r) {
        h = (c.g - c.b) / d;
        if (h < 0.0) { h = h + 6.0; }
    } else if (mx == c.g) {
        h = (c.b - c.r) / d + 2.0;
    } else {
        h = (c.r - c.g) / d + 4.0;
    }
    h = h + degrees / 60.0;
    h = h - 6.0 * floor(h / 6.0);
    // back: the sector gives which channel is max, which is min, the fraction gives the middle one
    let sector = u32(floor(h));
    let f = h - f32(sector);
    let up = mn + d * f;
    let down = mn + d * (1.0 - f);
    switch sector {
        case 0u: { return vec3<f32>(mx, up, mn); }
        case 1u: { return vec3<f32>(down, mx, mn); }
        case 2u: { return vec3<f32>(mn, mx, up); }
        case 3u: { return vec3<f32>(mn, down, mx); }
        case 4u: { return vec3<f32>(up, mn, mx); }
        default: { return vec3<f32>(mx, mn, down); }
    }
}

// a 256-sample table in aux at `base` (one sample per 1/255 of 0..1), read between its samples, 0 outside
/// One channel's levels, read from aux at `base`: in_lo, in_hi, gamma, out_lo, out_hi; `clip` > 0.5:
/// the input range clipped first (an 8 / 16-bit document).
// the reference's levels gamma: t^(1/g), and below `u` (its toe's join, 0: none) the cubic leaving black
// with the slope 2^g that meets the pure curve at u with its value and slope (measured)
fn pa_gamma(t: f32, g: f32, u: f32) -> f32 {
    let p = 1.0 / g;
    if (u <= 0.0 || t >= u || t <= 0.0) { return pa_spow(t, p); }
    let a = exp2(g);
    let f0 = pow(u, p);
    let d0 = p * pow(u, p - 1.0);
    let b = (3.0 * (f0 - a * u) - u * (d0 - a)) / (u * u);
    let c = (u * (d0 - a) - 2.0 * (f0 - a * u)) / (u * u * u);
    return a * t + b * t * t + c * t * t * t;
}

// a 33^3 colour table (red slowest, rgb floats) at `base`, tetrahedral interpolation
fn pa_cube(base: u32, c0: vec3<f32>) -> vec3<f32> {
    let n = 33u;
    let x = clamp(c0, vec3<f32>(0.0), vec3<f32>(1.0)) * f32(n - 1u);
    let i = min(vec3<u32>(floor(x)), vec3<u32>(n - 2u));
    let f = x - vec3<f32>(i);
    let o = base + ((i.x * n + i.y) * n + i.z) * 3u;
    let sr = n * n * 3u;
    let sg = n * 3u;
    let sb = 3u;
    let c000 = vec3<f32>(bitcast<f32>(aux[o]), bitcast<f32>(aux[o + 1u]), bitcast<f32>(aux[o + 2u]));
    let o111 = o + sr + sg + sb;
    let c111 = vec3<f32>(bitcast<f32>(aux[o111]), bitcast<f32>(aux[o111 + 1u]), bitcast<f32>(aux[o111 + 2u]));
    var o1 = 0u;
    var o2 = 0u;
    var w0 = 0.0;
    var w1 = 0.0;
    var w2 = 0.0;
    var w3 = 0.0;
    let r = f.x;
    let g = f.y;
    let b = f.z;
    if (r >= g && g >= b) { o1 = sr; o2 = sr + sg; w0 = 1.0 - r; w1 = r - g; w2 = g - b; w3 = b; }
    else if (r >= b && b > g) { o1 = sr; o2 = sr + sb; w0 = 1.0 - r; w1 = r - b; w2 = b - g; w3 = g; }
    else if (b > r && r >= g) { o1 = sb; o2 = sr + sb; w0 = 1.0 - b; w1 = b - r; w2 = r - g; w3 = g; }
    else if (g > r && r >= b) { o1 = sg; o2 = sr + sg; w0 = 1.0 - g; w1 = g - r; w2 = r - b; w3 = b; }
    else if (g >= b && b > r) { o1 = sg; o2 = sg + sb; w0 = 1.0 - g; w1 = g - b; w2 = b - r; w3 = r; }
    else { o1 = sb; o2 = sg + sb; w0 = 1.0 - b; w1 = b - g; w2 = g - r; w3 = r; }
    let c1 = vec3<f32>(bitcast<f32>(aux[o + o1]), bitcast<f32>(aux[o + o1 + 1u]), bitcast<f32>(aux[o + o1 + 2u]));
    let c2 = vec3<f32>(bitcast<f32>(aux[o + o2]), bitcast<f32>(aux[o + o2 + 1u]), bitcast<f32>(aux[o + o2 + 2u]));
    return c000 * w0 + c1 * w1 + c2 * w2 + c111 * w3;
}

fn pa_levels(x: f32, base: u32, clip: f32) -> f32 {
    let lo = bitcast<f32>(aux[base]);
    let hi = bitcast<f32>(aux[base + 1u]);
    let g = bitcast<f32>(aux[base + 2u]);
    let olo = bitcast<f32>(aux[base + 3u]);
    let ohi = bitcast<f32>(aux[base + 4u]);
    let u = bitcast<f32>(aux[base + 5u]);
    var t = (x - lo) / max(hi - lo, 1e-6);
    if (clip > 0.5) { t = clamp(t, 0.0, 1.0); }
    return pa_gamma(t, g, u) * (ohi - olo) + olo;
}

fn pa_hue_channel(p: f32, q: f32, t0: f32) -> f32 {
    let t = t0 - floor(t0);
    if (t < 1.0 / 6.0) { return p + (q - p) * 6.0 * t; }
    if (t < 0.5) { return q; }
    if (t < 2.0 / 3.0) { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
    return p;
}

/// HSL (hue 0..1) to RGB.
fn pa_hsl(h: f32, s: f32, l: f32) -> vec3<f32> {
    if (s <= 0.0) { return vec3<f32>(l); }
    let q = select(l + s - l * s, l * (1.0 + s), l < 0.5);
    let p = 2.0 * l - q;
    return vec3<f32>(pa_hue_channel(p, q, h + 1.0 / 3.0), pa_hue_channel(p, q, h), pa_hue_channel(p, q, h - 1.0 / 3.0));
}

fn pa_table256(base: u32, x: f32) -> f32 {
    if (x <= 0.0 || x >= 1.0) { return 0.0; }
    let f = x * 255.0;
    let i = u32(floor(f));
    let t = f - f32(i);
    let a = bitcast<f32>(aux[base + i]);
    let b = bitcast<f32>(aux[base + min(i + 1u, 255u)]);
    return mix(a, b, t);
}

fn pa_apply(kind: u32, c: vec3<f32>, j: Job) -> vec3<f32> {
    switch kind {
        case 0u: {
            let g = exp2(j.p[3]);
            let e = 1.0 / j.p[5];
            return vec3<f32>(pa_spow(c.r * g + j.p[4], e), pa_spow(c.g * g + j.p[4], e), pa_spow(c.b * g + j.p[4], e));
        }
        case 1u: {
            // each channel's levels first (aux: five values per channel), then the master's
            var v = c;
            if (j.pad2 != NONE) {
                v = vec3<f32>(pa_levels(v.r, j.pad2, j.p[10]), pa_levels(v.g, j.pad2 + 6u, j.p[10]), pa_levels(v.b, j.pad2 + 12u, j.p[10]));
            }
            let lo = j.p[3];
            let span = max(j.p[4] - lo, 1e-6);
            let e = 1.0 / j.p[5];
            let olo = j.p[6];
            let orange = j.p[7] - olo;
            var t = (v - vec3<f32>(lo)) / span;
            // a document of 8 / 16 bits: the input levels clip before the output ones apply
            if (j.p[10] > 0.5) { t = clamp(t, vec3<f32>(0.0), vec3<f32>(1.0)); }
            let g = j.p[5];
            let u = j.p[11];
            return vec3<f32>(pa_gamma(t.r, g, u), pa_gamma(t.g, g, u), pa_gamma(t.b, g, u)) * orange + vec3<f32>(olo);
        }
        case 2u: {
            let base = j.pad2;
            if (base == NONE) { return c; }
            // each channel's curve first, then the master curve (the reference's order, measured)
            let m = vec3<f32>(pa_curve(base, 1u, c.r), pa_curve(base, 2u, c.g), pa_curve(base, 3u, c.b));
            return vec3<f32>(pa_curve(base, 0u, m.r), pa_curve(base, 0u, m.g), pa_curve(base, 0u, m.b));
        }
        case 3u: {
            if (j.p[6] > 0.5) {
                // Colorize (measured): the pixel's HSL lightness, the lightness setting, then the hue and
                // saturation chosen
                var l = (max(max(c.r, c.g), c.b) + min(min(c.r, c.g), c.b)) * 0.5;
                let li = j.p[13];
                if (li > 0.0) { l = l + li * max(1.0 - l, 0.0); } else if (li < 0.0) { l = l * (1.0 + li); }
                return pa_hsl(j.p[11] / 360.0, j.p[12], l);
            }
            // measured: the master's hue and lightness, each range's lightness, the master's saturation,
            // then each range's hue and saturation, the ranges weighed by the colour's own hue (aux: six
            // ranges of four limits and three settings)
            let rb = j.pad2;
            let h0 = pa_hue_deg(c);
            let grey = max(max(c.r, c.g), c.b) - min(min(c.r, c.g), c.b) <= 0.0;
            var v = pa_hue_rotate(c, j.p[3]);
            let li = j.p[5];
            if (li > 0.0) {
                v = v + li * max(vec3<f32>(1.0) - v, vec3<f32>(0.0));
            } else if (li < 0.0) {
                v = v * (1.0 + li);
            }
            if (rb != NONE && !grey) {
                for (var r = 0u; r < 6u; r = r + 1u) {
                    let w = pa_range_w(h0, rb + r * 7u);
                    let l = bitcast<f32>(aux[rb + r * 7u + 6u]) * w;
                    if (l > 0.0) {
                        v = v + l * (vec3<f32>(max(max(v.r, v.g), v.b)) - v);
                    } else if (l < 0.0) {
                        v = v + l * (v - vec3<f32>(min(min(v.r, v.g), v.b)));
                    }
                }
            }
            v = pa_hs_sat(v, j.p[4], 1.0);
            if (rb != NONE && !grey) {
                for (var r = 0u; r < 6u; r = r + 1u) {
                    let w = pa_range_w(h0, rb + r * 7u);
                    if (w <= 0.0) { continue; }
                    v = pa_hue_rotate(v, bitcast<f32>(aux[rb + r * 7u + 4u]) * w);
                    v = pa_hs_sat(v, bitcast<f32>(aux[rb + r * 7u + 5u]), w);
                }
            }
            return v;
        }
        case 4u: {
            let mode = u32(j.p[6]);
            if (mode == 1u) {
                // the reference's legacy algorithm: brightness added, contrast scaled around mid grey
                return (c + vec3<f32>(j.p[3] / 255.0) - vec3<f32>(0.5)) * j.p[4] + vec3<f32>(0.5);
            }
            if (mode == 2u || mode == 3u) {
                // the reference's modern algorithm (measured): its tone curve (aux: 256 changes) applied
                // hue-stable on ProPhoto primaries with the sRGB curve (aux + 512: to ProPhoto, + 521: back)
                let base = j.pad2;
                if (base == NONE) { return c; }
                let enc = u32(j.p[8]);
                // the brightness on each channel (aux + 256)
                let bt = base + 256u;
                let cb = vec3<f32>(c.r + pa_table256(bt, c.r), c.g + pa_table256(bt, c.g), c.b + pa_table256(bt, c.b));
                if (mode == 3u) {
                    // the earlier form: the contrast on each channel too
                    return vec3<f32>(cb.r + pa_table256(base, cb.r), cb.g + pa_table256(base, cb.g), cb.b + pa_table256(base, cb.b));
                }
                let pro = lb_mat(base + 512u, lb_decode3(cb, enc, j.p[9]));
                // what lies outside ProPhoto (below 0) is kept as it is
                let up = max(pro, vec3<f32>(0.0));
                let e = lb_encode3(up, 1u, 0.0);
                let mx = max(e.r, max(e.g, e.b));
                let mn = min(e.r, min(e.g, e.b));
                let fx = mx + pa_table256(base, mx);
                let fn_ = mn + pa_table256(base, mn);
                var o = vec3<f32>(fx);
                if (mx - mn > 1e-7) {
                    o = vec3<f32>(fn_) + (e - vec3<f32>(mn)) * ((fx - fn_) / (mx - mn));
                }
                let back = lb_mat(base + 521u, lb_decode3(max(o, vec3<f32>(0.0)), 1u, 0.0) + (pro - up));
                return lb_encode3(back, enc, j.p[9]);
            }
            let g = exp2(j.p[3]);
            let k = 1.0 + j.p[4];
            let pv = j.p[5];
            return (c * g - vec3<f32>(pv)) * k + vec3<f32>(pv);
        }
        case 5u: {
            // Invert
            return vec3<f32>(1.0) - c;
        }
        case 6u: {
            // Posterize (measured): n levels, the floor of x · n
            let n = j.p[3];
            return min(floor(c * n), vec3<f32>(n - 1.0)) / (n - 1.0);
        }
        case 7u: {
            // Threshold (measured): the luminance against the level
            let l = dot(c, vec3<f32>(0.299, 0.587, 0.114));
            return vec3<f32>(select(0.0, 1.0, l >= j.p[3] - 1e-6));
        }
        case 8u: {
            // Channel Mixer: each output a mix of the three inputs plus a constant (aux: 3 rows of 4)
            let b = j.pad2;
            if (b == NONE) { return c; }
            var o = vec3<f32>(0.0);
            for (var k = 0u; k < 3u; k = k + 1u) {
                let r = b + k * 4u;
                o[k] = c.r * bitcast<f32>(aux[r]) + c.g * bitcast<f32>(aux[r + 1u]) + c.b * bitcast<f32>(aux[r + 2u]) + bitcast<f32>(aux[r + 3u]);
            }
            return o;
        }
        case 9u: {
            // Black & White (measured): the colour split into grey (min), a secondary (mid - min) and a
            // primary (max - mid), each weighted; aux: red, yellow, green, cyan, blue, magenta, tint offset
            let b = j.pad2;
            if (b == NONE) { return c; }
            let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
            let mx = max(x.r, max(x.g, x.b));
            let mn = min(x.r, min(x.g, x.b));
            let md = x.r + x.g + x.b - mx - mn;
            // the largest channel (ties: red, then green), and the smallest
            var hi = 0u;
            if (x.g > x.r && x.g >= x.b) { hi = 1u; } else if (x.b > x.r && x.b > x.g) { hi = 2u; }
            var lo = 2u;
            if (x.r < x.g && x.r <= x.b) { lo = 0u; } else if (x.g < x.b && x.g < x.r) { lo = 1u; }
            if (lo == hi) { lo = (hi + 2u) % 3u; }
            // primaries at 0, 2, 4 (red, green, blue); the secondary of the two largest: yellow (r+g) 1,
            // cyan (g+b) 3, magenta (r+b) 5
            let prim = bitcast<f32>(aux[b + hi * 2u]);
            var si = 1u;
            if (lo == 0u) { si = 3u; } else if (lo == 1u) { si = 5u; }
            let sec = bitcast<f32>(aux[b + si]);
            let g = mn + (md - mn) * sec + (mx - md) * prim;
            let off = vec3<f32>(bitcast<f32>(aux[b + 6u]), bitcast<f32>(aux[b + 7u]), bitcast<f32>(aux[b + 8u]));
            // the tint scaled down just enough to keep every channel within 0..1
            var k = 1.0;
            for (var i = 0u; i < 3u; i = i + 1u) {
                if (off[i] > 1e-6) { k = min(k, (1.0 - g) / off[i]); }
                if (off[i] < -1e-6) { k = min(k, g / -off[i]); }
            }
            return vec3<f32>(g) + off * max(k, 0.0);
        }
        case 14u: {
            // Gradient Map: the colour of the gradient at the luma 0.30 / 0.59 / 0.11 (three tables)
            let b = j.pad2;
            if (b == NONE) { return c; }
            let t = clamp(dot(c, vec3<f32>(0.3, 0.59, 0.11)), 0.0, 1.0);
            return vec3<f32>(pa_curve(b, 0u, t), pa_curve(b, 1u, t), pa_curve(b, 2u, t));
        }
        case 13u: {
            // Selective Color (measured): each range's weight on the original colour, its moves added
            let b = j.pad2;
            if (b == NONE) { return c; }
            let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
            let mx = max(x.r, max(x.g, x.b));
            let mn = min(x.r, min(x.g, x.b));
            let md = x.r + x.g + x.b - mx - mn;
            // ties: the first channel (red, then green)
            var hi = 2u;
            if (x.r >= x.g && x.r >= x.b) { hi = 0u; } else if (x.g >= x.b) { hi = 1u; }
            var lo = 2u;
            if (x.r <= x.g && x.r <= x.b) { lo = 0u; } else if (x.g <= x.b) { lo = 1u; }
            let rel = bitcast<f32>(aux[b + 36u]) < 0.5;
            var o = x;
            for (var z = 0u; z < 9u; z = z + 1u) {
                var w = 0.0;
                if (z == 0u && hi == 0u) { w = mx - md; }
                if (z == 2u && hi == 1u) { w = mx - md; }
                if (z == 4u && hi == 2u) { w = mx - md; }
                if (z == 1u && lo == 2u) { w = md - mn; }
                if (z == 3u && lo == 0u) { w = md - mn; }
                if (z == 5u && lo == 1u) { w = md - mn; }
                if (z == 6u) { w = clamp(2.0 * mn - 1.0, 0.0, 1.0); }
                if (z == 7u) { w = clamp(1.0 - (abs(mx - 0.5) + abs(mn - 0.5)), 0.0, 1.0); }
                if (z == 8u) { w = clamp(1.0 - 2.0 * mx, 0.0, 1.0); }
                if (w <= 0.0) { continue; }
                let k = bitcast<f32>(aux[b + z * 4u + 3u]);
                for (var ch = 0u; ch < 3u; ch = ch + 1u) {
                    let a = bitcast<f32>(aux[b + z * 4u + ch]);
                    let v = x[ch];
                    var d = (-1.0 - a) * k - a;
                    if (rel) { d = d * (1.0 - v); }
                    o[ch] = o[ch] + w * clamp(d, -v, 1.0 - v);
                }
            }
            return clamp(o, vec3<f32>(0.0), vec3<f32>(1.0));
        }
        case 12u: {
            // Vibrance: its cube (vibrance_table), then Saturation on linear values about 0.288 R + 0.712 G
            let b = j.pad2;
            if (b == NONE) { return c; }
            let v = pa_cube(b, c);
            let k = bitcast<f32>(aux[b + 33u * 33u * 33u * 3u]);
            if (abs(k - 1.0) < 1e-6) { return v; }
            let enc = u32(j.p[8]);
            let l = lb_decode3(v, enc, j.p[9]);
            let y = 0.288 * l.r + 0.712 * l.g;
            return lb_encode3(max(vec3<f32>(y) + (l - vec3<f32>(y)) * k, vec3<f32>(0.0)), enc, j.p[9]);
        }
        case 11u: {
            // Photo Filter (measured): a matrix on the document's linear values (the filter in XYZ D50),
            // then, to preserve luminosity, the original luma put back with the luminosity blend's ClipColor
            let b = j.pad2;
            if (b == NONE) { return c; }
            let enc = u32(j.p[8]);
            let l = lb_decode3(c, enc, j.p[9]);
            let m = vec3<f32>(
                dot(vec3<f32>(bitcast<f32>(aux[b]), bitcast<f32>(aux[b + 1u]), bitcast<f32>(aux[b + 2u])), l),
                dot(vec3<f32>(bitcast<f32>(aux[b + 3u]), bitcast<f32>(aux[b + 4u]), bitcast<f32>(aux[b + 5u])), l),
                dot(vec3<f32>(bitcast<f32>(aux[b + 6u]), bitcast<f32>(aux[b + 7u]), bitcast<f32>(aux[b + 8u])), l));
            var o = lb_encode3(max(m, vec3<f32>(0.0)), enc, j.p[9]);
            if (bitcast<f32>(aux[b + 9u]) > 0.5) {
                o = clamp(o, vec3<f32>(0.0), vec3<f32>(1.0));
                let lum = lb_lum(c);
                var x = lb_setlum(o, lum);
                // ClipColor
                let ll = lb_lum(x);
                let n = min(x.r, min(x.g, x.b));
                let mx = max(x.r, max(x.g, x.b));
                if (n < 0.0) { x = vec3<f32>(ll) + (x - vec3<f32>(ll)) * ll / max(ll - n, 1e-6); }
                if (mx > 1.0) { x = vec3<f32>(ll) + (x - vec3<f32>(ll)) * (1.0 - ll) / max(mx - ll, 1e-6); }
                o = x;
            }
            return o;
        }
        default: { return c; }
    }
}

// Black & White, Photo Filter, Vibrance and Selective Color are defined for values in 0..1. A float picture goes beyond: a highlight is brought to 1 by its largest channel (linear
// values), adjusted, then given its level back, and what lies below 0 (outside the gamut) is kept,
// except in a black and white picture. Colours in 0..1 take the plain path.
fn pa_float(kind: u32, c: vec3<f32>, j: Job) -> vec3<f32> {
    let bounded = kind == 9u || kind == 11u || kind == 12u || kind == 13u;
    if (!bounded || j.p[10] > 0.5 || (min(c.r, min(c.g, c.b)) >= 0.0 && max(c.r, max(c.g, c.b)) <= 1.0)) { return pa_apply(kind, c, j); }
    let enc = u32(j.p[8]);
    let l = lb_decode3(c, enc, j.p[9]);
    let up = max(l, vec3<f32>(0.0));
    let top = max(1.0, max(up.r, max(up.g, up.b)));
    var v = lb_decode3(pa_apply(kind, lb_encode3(up / top, enc, j.p[9]), j), enc, j.p[9]) * top;
    if (kind != 9u) { v = v + (l - up); }
    return lb_encode3(v, enc, j.p[9]);
}

@compute @workgroup_size(16, 16, 1)
fn k_photo_adjust(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let src = load(j.a[4], g.x, g.y);
    // straight colour in, premultiplied back out; the settings apply in the document's primaries and
    // encoding (p[8]: 0 linear, 1 sRGB, 2 gamma p[9]; pad3: the matrices working -> document -> working)
    var c = src.rgb;
    if (src.a > 0.0) { c = src.rgb / src.a; }
    let kind = u32(j.p[0]);
    let enc = u32(j.p[8]);
    let has_mat = j.pad3 != NONE;
    if (kind == 17u) {
        // opaque: the straight colour at alpha 1 (a layer's colour where it covers, for its knockout)
        store(j.out, g.x, g.y, vec4<f32>(c, 1.0));
        return;
    }
    if (kind == 16u) {
        // a colour at the input's alpha (document values p[3..5])
        var col = lb_decode3(vec3<f32>(j.p[3], j.p[4], j.p[5]), enc, j.p[9]);
        if (has_mat) { col = lb_mat(j.pad3 + 9u, col); }
        store(j.out, g.x, g.y, vec4<f32>(col * src.a, src.a));
        return;
    }
    if (kind == 15u) {
        // Gradient Fill (a fill layer): the gradient's colour and opacity at the pixel (aux: red, green,
        // blue, opacity tables over the gradient's position, document values)
        let b = j.pad2;
        if (b == NONE) { store(j.out, g.x, g.y, vec4<f32>(0.0)); return; }
        let w = f32(j.w);
        let h = f32(j.h);
        let px = f32(j.tx * TILE + g.x) + 0.5 - w * (0.5 + j.p[6]);
        let py = f32(j.ty * TILE + g.y) + 0.5 - h * (0.5 + j.p[7]);
        let a = radians(j.p[4]);
        let d = vec2<f32>(cos(a), -sin(a));
        let ca = abs(d.x);
        let sa = abs(d.y);
        var len = 1e9;
        if (ca > 1e-6) { len = w / ca; }
        if (sa > 1e-6) { len = min(len, h / sa); }
        len = max(len * j.p[5], 1e-3);
        let u = px * d.x + py * d.y;
        let v = -px * d.y + py * d.x;
        let style = u32(j.p[3]);
        var t = 0.5 + u / len;
        if (style == 1u) { t = length(vec2<f32>(px, py)) / (len * 0.5); }
        if (style == 2u) {
            let deg = j.p[4] - degrees(atan2(-py, px));
            t = deg / 360.0 - floor(deg / 360.0);
        }
        if (style == 3u) { t = abs(u) / (len * 0.5); }
        if (style == 4u) { t = (abs(u) + abs(v)) / (len * 0.5); }
        t = clamp(t, 0.0, 1.0);
        var col = vec3<f32>(pa_curve(b, 0u, t), pa_curve(b, 1u, t), pa_curve(b, 2u, t));
        let op = clamp(pa_curve(b, 3u, t), 0.0, 1.0);
        col = lb_decode3(col, enc, j.p[9]);
        if (has_mat) { col = lb_mat(j.pad3 + 9u, col); }
        store(j.out, g.x, g.y, vec4<f32>(col * op, op));
        return;
    }
    if (has_mat) { c = lb_mat(j.pad3, c); }
    c = lb_encode3(c, enc, j.p[9]);
    // Exposure on sRGB values: the reference linearises them with a plain gamma 2.2 (measured)
    let expo_srgb = kind == 0u && enc == 1u;
    if (expo_srgb) { c = lb_decode3(c, 2u, 2.2); }
    var v = pa_float(kind, c, j);
    // a document of 8 / 16 bits keeps its values in 0..1 (p[10])
    if (j.p[10] > 0.5) { v = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)); }
    if (expo_srgb) { v = lb_encode3(v, 2u, 2.2); }
    v = lb_decode3(v, enc, j.p[9]);
    if (has_mat) { v = lb_mat(j.pad3 + 9u, v); }
    if (src.a > 0.0) { v = v * src.a; }
    let m = clamp(j.p[1], 0.0, 1.0) * mask_at(j.b[4], g.x, g.y, j.p[2]);
    store(j.out, g.x, g.y, vec4<f32>(mix(src.rgb, v, vec3<f32>(m)), src.a));
}

// ------------------------------------------------------------ addmix --
// AddMix: out = A × curve_a(αA) + B × curve_b(αA) on the four channels (αA: A's alpha), then mixed
// onto B by p[0] × mask. Curves in aux from pad2, two tables as pa_curve reads them (curve_a, then
// curve_b). a[4] = A, b[4] = B (absent: transparent black), a[0] = mask. p[1] invert mask, p[2]
// output alpha clamped to 0..1, p[3] A's colour multiplied by its alpha first (not premultiplied).
@compute @workgroup_size(16, 16, 1)
fn k_addmix(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    var a = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let b = load_or(j.b[4], g.x, g.y, vec4<f32>(0.0));
    if (j.p[3] > 0.5) {
        a = vec4<f32>(a.rgb * a.a, a.a);
    }
    let wa = pa_curve(j.pad2, 0u, a.a);
    let wb = pa_curve(j.pad2, 1u, a.a);
    var r = a * wa + b * wb;
    if (j.p[2] > 0.5) {
        r.a = clamp(r.a, 0.0, 1.0);
    }
    let m = clamp(j.p[0], 0.0, 1.0) * mask_at(j.a[0], g.x, g.y, j.p[1]);
    store(j.out, g.x, g.y, b + (r - b) * m);
}

// ------------------------------------------------------------ zmerge --
// Z Merge (zmerge.rs): the nearer of A and B over the other, premultiplied, pixel by pixel.
// a[4] = A, b[4] = B (absent: transparent black), a[0..1] / b[0..1] = A's / B's depth layer (a
// float slot pair if p[5] / p[6]; NONE: no layer, every pixel far), a[3] = mask. p[0] mix, p[1]
// invert mask, p[2] softness, p[3] 1/z depths, p[4] zero or below is far, p[7] output: the depth
// layer instead of rgba (the nearer depth, float if p[8]: out + pad2).

// The distance a far pixel is given: finite, so that no infinity enters the arithmetic.
const ZM_FAR: f32 = 3.0e38;

// Depth z as a distance to compare (smaller: nearer), as ZMergeParams::distance. Not a number
// and infinities are found on the bits (a comparison may be compiled away).
fn zm_dist(z: f32, present: bool, inverse: bool, zero_far: bool) -> f32 {
    if (!present || (bitcast<u32>(z) & 0x7f800000u) == 0x7f800000u || (zero_far && z <= 0.0)) {
        return ZM_FAR;
    }
    if (inverse) {
        return select(ZM_FAR, 1.0 / z, abs(z) > 1e-12);
    }
    return z;
}

// Weight of "A over B" against "B over A" (ZMergeParams::weight).
fn zm_weight(da: f32, db: f32, soft: f32) -> f32 {
    let fa = da >= ZM_FAR;
    let fb = db >= ZM_FAR;
    if (fa && fb) {
        return 1.0;
    }
    if (fa || fb || soft <= 0.0) {
        return select(0.0, 1.0, da <= db);
    }
    return clamp(0.5 + (db - da) / soft, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn k_zmerge(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let za = hs_in(j.a[0], j.a[1], j.p[5], g.x, g.y);
    let zb = hs_in(j.b[0], j.b[1], j.p[6], g.x, g.y);
    let inverse = j.p[3] > 0.5;
    let zero_far = j.p[4] > 0.5;
    let da = zm_dist(za.x, j.a[0] != NONE, inverse, zero_far);
    let db = zm_dist(zb.x, j.b[0] != NONE, inverse, zero_far);
    let m = clamp(j.p[0], 0.0, 1.0) * mask_at(j.a[3], g.x, g.y, j.p[1]);
    if (j.p[7] > 0.5) {
        // the depth layer: the nearer one's where the merge shows, B's elsewhere
        let o = select(zb, za, m > 0.0 && da < db);
        if (j.p[8] > 0.5) {
            rw_store_f(j, g.x, g.y, o);
        } else {
            store(j.out, g.x, g.y, o);
        }
        return;
    }
    let a = load_or(j.a[4], g.x, g.y, vec4<f32>(0.0));
    let b = load_or(j.b[4], g.x, g.y, vec4<f32>(0.0));
    let t = zm_weight(da, db, j.p[2]);
    let a_over_b = a + b * (1.0 - a.a);
    let b_over_a = b + a * (1.0 - b.a);
    let r = a_over_b * t + b_over_a * (1.0 - t);
    store(j.out, g.x, g.y, b + (r - b) * m);
}
