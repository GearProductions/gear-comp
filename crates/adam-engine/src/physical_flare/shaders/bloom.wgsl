// Bloom and the final image (post_mul.comp, post_composite.comp).
//  mul:       the spectrum of the light that blooms times the lens's transfer function
//             (grid_a holds FFT(R + iG): split by Hermitian symmetry, each channel times its
//             own transfer function, packed back; every bin with its mirror (-kx, -ky))
//  composite: the input plus the ghosts, minus the light the lens spreads out of each pixel,
//             plus the spread light (the convolved low-res grids, bilinear), into Adam's
//             tiles, as the node shows it (result, ghosts or bloom alone, mixed):
//               out = img - k * spread * src + k * bloom
//             with src the light that blooms and spread the share of a low-res pixel's light
//             its PSF moves away: energy is conserved at k = 1.

struct U {
    w: u32,
    h: u32,
    low_w: u32,
    low_h: u32,
    grid_w: u32,
    grid_h: u32,
    gx: u32,
    view: u32,
    norm: f32,
    bloom_k: f32,
    threshold: f32,
    knee: f32,
    spread: vec3<f32>,
    mix_: f32,
    flags: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const HAS_BLOOM: u32 = 1u;
const HAS_GHOSTS: u32 = 2u;
const HAS_MASK: u32 = 4u;
const MASK_INVERT: u32 = 8u;

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> grid_a: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> grid_b: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> kernel: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> tiles: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_tiles: array<u32>;
@group(0) @binding(6) var ghost_img: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> mask_tiles: array<u32>;

@compute @workgroup_size(8, 8)
fn mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.xy;
    if (p.x >= u.grid_w || p.y >= u.grid_h) { return; }
    let q = vec2<u32>((u.grid_w - p.x) % u.grid_w, (u.grid_h - p.y) % u.grid_h);
    let i = p.y * u.grid_w + p.x;
    let j = q.y * u.grid_w + q.x;
    // Each pair once: the bin with the smaller index does both.
    if (j < i) { return; }
    let ki = kernel[i];
    let kj = kernel[j];
    let ai = grid_a[i];
    let aj = grid_a[j];
    // R(k) = (A(k) + conj A(-k)) / 2, G(k) = (A(k) - conj A(-k)) / 2i.
    let ri = 0.5 * (ai + conj2(aj));
    var gi = 0.5 * (ai - conj2(aj));
    gi = vec2<f32>(gi.y, -gi.x);
    // At the mirror bin: R(-k) = conj R(k), G(-k) = conj G(k).
    let rj = conj2(ri);
    let gj = conj2(gi);
    // Y = R K_r + i G K_g
    let yi = ri * ki.r + vec2<f32>(-gi.y, gi.x) * ki.g;
    let yj = rj * kj.r + vec2<f32>(-gj.y, gj.x) * kj.g;
    let bi = grid_b[i] * ki.b * u.norm;
    grid_a[i] = yi * u.norm;
    if (j != i) {
        grid_a[j] = yj * u.norm;
        grid_b[j] = grid_b[j] * kj.b * u.norm;
    }
    grid_b[i] = bi;
}

fn bloom_at(q0: vec2<i32>) -> vec3<f32> {
    let q = clamp(q0, vec2<i32>(0), vec2<i32>(i32(u.low_w) - 1, i32(u.low_h) - 1));
    let g = u32(q.y) * u.grid_w + u32(q.x);
    return vec3<f32>(grid_a[g], grid_b[g].x);
}

@compute @workgroup_size(16, 16)
fn composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.xy;
    if (p.x >= u.gx * TILE || p.y >= (u.h + TILE - 1u) / TILE * TILE) { return; }
    let o = tiled_index(p.x, p.y, u.gx);
    if (p.x >= u.w || p.y >= u.h) {
        out_tiles[o] = 0u;
        out_tiles[o + 1u] = 0u;
        return;
    }
    let src = vec4<f32>(unpack2x16float(tiles[o]), unpack2x16float(tiles[o + 1u]));
    var ghost = vec3<f32>(0.0);
    if ((u.flags & HAS_GHOSTS) != 0u) {
        ghost = textureLoad(ghost_img, vec2<i32>(p), 0).rgb;
    }
    let before = src.rgb + ghost;
    var rgb = before;
    if ((u.flags & HAS_BLOOM) != 0u) {
        let t = (vec2<f32>(p) + 0.5) * vec2<f32>(f32(u.low_w), f32(u.low_h)) / vec2<f32>(f32(u.w), f32(u.h)) - 0.5;
        let q = vec2<i32>(floor(t));
        let f = t - vec2<f32>(q);
        // the spread light is positive: the FFT's ringing around the lights (below zero)
        // punched black holes in their cores
        let b = max(mix(mix(bloom_at(q), bloom_at(q + vec2<i32>(1, 0)), f.x), mix(bloom_at(q + vec2<i32>(0, 1)), bloom_at(q + vec2<i32>(1, 1)), f.x), f.y), vec3<f32>(0.0));
        // never more taken from a pixel than the light that blooms there: a strong intensity
        // (k x spread above 1) emptied the burnt areas to black
        let taken = min(u.bloom_k * u.spread, vec3<f32>(1.0));
        rgb = rgb - taken * bloom_bright(before, u.threshold, u.knee) + u.bloom_k * b;
    }
    rgb = max(rgb, vec3<f32>(0.0));
    // the mix, limited to the mask (its alpha: eval_mask passes the chosen channel there)
    var m = u.mix_;
    if ((u.flags & HAS_MASK) != 0u) {
        var v = clamp(unpack2x16float(mask_tiles[o + 1u]).y, 0.0, 1.0);
        if ((u.flags & MASK_INVERT) != 0u) { v = 1.0 - v; }
        m *= v;
    }
    var c: vec3<f32>;
    switch u.view {
        case 1u: { c = ghost * m; }
        case 2u: { c = (rgb - before) * m; }
        default: { c = src.rgb + (rgb - src.rgb) * m; }
    }
    out_tiles[o] = pack2x16float(c.rg);
    out_tiles[o + 1u] = pack2x16float(vec2<f32>(c.b, src.a));
}
