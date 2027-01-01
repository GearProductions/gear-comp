// The network's layers on the graphics card, one dispatch per layer, channel-major planes in
// storage buffers (as the CPU pass in cpu.rs, which is the reference).

struct P {
    cin: u32, cout: u32, h: u32, w: u32,
    ih: u32, iw: u32, k: u32, stride: u32,
    pad: u32, flags: u32, w_off: u32, b_off: u32,
    s_off: u32, side: u32, pack: u32, _p1: u32,
    a: f32, b: f32, strength: f32, grain: f32,
    wb: vec4<f32>,
    pat: array<vec4<u32>, 9>,
}

@group(0) @binding(0) var<storage, read> W: array<f32>;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@group(0) @binding(4) var<uniform> p: P;

// flags of `conv`
const UP: u32 = 1u;        // the input read at half resolution (nearest upsampling by 2)
const GATED: u32 = 2u;     // the input is the first half of A's channels times the second
const RELU: u32 = 4u;
const RESIDUAL: u32 = 8u;  // out = B + scale[co] * (conv + bias)
const SKIP: u32 = 16u;     // out = conv + bias + B

// A convolution k x k (stride, zero padding), four output channels per invocation.
@compute @workgroup_size(64, 1, 1)
fn conv(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p.h * p.w;
    if (g.x >= n) { return; }
    let y = g.x / p.w;
    let x = g.x % p.w;
    let co0 = g.y * 4u;
    let up = (p.flags & UP) != 0u;
    let gated = (p.flags & GATED) != 0u;
    var lh = p.ih;
    var lw = p.iw;
    if (up) { lh = p.ih * 2u; lw = p.iw * 2u; }
    let kk = p.k * p.k;
    let per_co = p.cin * kk;
    let iplane = p.ih * p.iw;
    let last = p.cout - 1u;
    let w0 = p.w_off + min(co0, last) * per_co;
    let w1 = p.w_off + min(co0 + 1u, last) * per_co;
    let w2 = p.w_off + min(co0 + 2u, last) * per_co;
    let w3 = p.w_off + min(co0 + 3u, last) * per_co;
    var acc = vec4<f32>(0.0);
    for (var ky = 0u; ky < p.k; ky++) {
        let iy = i32(y * p.stride + ky) - i32(p.pad);
        if (iy < 0 || iy >= i32(lh)) { continue; }
        for (var kx = 0u; kx < p.k; kx++) {
            let ix = i32(x * p.stride + kx) - i32(p.pad);
            if (ix < 0 || ix >= i32(lw)) { continue; }
            var sy = u32(iy);
            var sx = u32(ix);
            if (up) { sy = sy / 2u; sx = sx / 2u; }
            let pix = sy * p.iw + sx;
            let kidx = ky * p.k + kx;
            for (var ci = 0u; ci < p.cin; ci++) {
                var v = A[ci * iplane + pix];
                if (gated) { v = v * A[(ci + p.cin) * iplane + pix]; }
                let o = ci * kk + kidx;
                acc += v * vec4<f32>(W[w0 + o], W[w1 + o], W[w2 + o], W[w3 + o]);
            }
        }
    }
    for (var j = 0u; j < 4u; j++) {
        let co = co0 + j;
        if (co >= p.cout) { break; }
        var v = acc[j] + W[p.b_off + co];
        if ((p.flags & RELU) != 0u) { v = max(v, 0.0); }
        if ((p.flags & RESIDUAL) != 0u) { v = B[co * n + g.x] + W[p.s_off + co] * v; }
        if ((p.flags & SKIP) != 0u) { v = v + B[co * n + g.x]; }
        O[co * n + g.x] = v;
    }
}

// A depthwise 3 x 3 convolution, zero padding 1: one channel of one pixel per invocation.
@compute @workgroup_size(64, 1, 1)
fn dw(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p.h * p.w;
    if (g.x >= n) { return; }
    let c = g.y;
    let y = i32(g.x / p.w);
    let x = i32(g.x % p.w);
    var s = W[p.b_off + c];
    for (var ky = 0; ky < 3; ky++) {
        let iy = y + ky - 1;
        if (iy < 0 || iy >= i32(p.h)) { continue; }
        for (var kx = 0; kx < 3; kx++) {
            let ix = x + kx - 1;
            if (ix < 0 || ix >= i32(p.w)) { continue; }
            s += W[p.w_off + c * 9u + u32(ky * 3 + kx)] * A[c * n + u32(iy) * p.w + u32(ix)];
        }
    }
    O[c * n + g.x] = s;
}

// Layer norm over the channels of one pixel (eps 1e-6, biased variance).
@compute @workgroup_size(64, 1, 1)
fn ln(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p.h * p.w;
    if (g.x >= n) { return; }
    var mu = 0.0;
    for (var c = 0u; c < p.cin; c++) { mu += A[c * n + g.x]; }
    mu = mu / f32(p.cin);
    var var_ = 0.0;
    for (var c = 0u; c < p.cin; c++) {
        let d = A[c * n + g.x] - mu;
        var_ += d * d;
    }
    let r = 1.0 / sqrt(var_ / f32(p.cin) + 1e-6);
    for (var c = 0u; c < p.cin; c++) {
        O[c * n + g.x] = (A[c * n + g.x] - mu) * r * W[p.w_off + c] + W[p.b_off + c];
    }
}

fn colour(x: u32, y: u32) -> u32 {
    let k = (y % 6u) * 6u + x % 6u;
    return p.pat[k / 4u][k % 4u];
}

// The signed square root of the balanced photosite and its noise in that domain.
fn sample(x: u32, y: u32) -> vec2<f32> {
    let m = A[y * p.side + x];
    let gg = p.wb[colour(x, y)];
    let v = m * gg;
    let var_ = (p.a * max(m, 0.0) + p.b) * gg * gg;
    let s = sign(v) * sqrt(abs(v) + 1e-8);
    let sd = sqrt(var_);
    // a photosite at 0 with no noise floor: 0, not 0 / 0 (a NaN would spread over the tile)
    let sig = sd / (2.0 * sqrt(max(max(abs(v), sd), 1e-12))) * p.strength;
    return vec2<f32>(s, sig);
}

// The noise map at full resolution (A: the mosaic tile).
@compute @workgroup_size(64, 1, 1)
fn noise(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p.side * p.side;
    if (g.x >= n) { return; }
    O[g.x] = sample(g.x % p.side, g.x / p.side).y;
}

// The packed input of the U-Net (A: the mosaic tile): for each place of the pack x pack block,
// the photosite, then its noise, then its one-hot colour, then the grain.
@compute @workgroup_size(64, 1, 1)
fn pack(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p.side * p.side;
    if (g.x >= n) { return; }
    let x = g.x % p.side;
    let y = g.x / p.side;
    let k = p.pack;
    let lw = p.side / k;
    let plane = lw * lw;
    let o = (y / k) * lw + x / k;
    let q = (y % k) * k + x % k;
    let kk = k * k;
    let sv = sample(x, y);
    O[q * plane + o] = sv.x;
    O[(kk + q) * plane + o] = sv.y;
    let col = colour(x, y);
    for (var c = 0u; c < 3u; c++) {
        O[(2u * kk + c * kk + q) * plane + o] = select(0.0, 1.0, c == col);
    }
    if (q == 0u) { O[5u * kk * plane + o] = p.grain; }
}

// The U-Net's tail (A: 3 pack^2 channels) to full resolution, with the noise (B) and the grain:
// the refinement's input.
@compute @workgroup_size(64, 1, 1)
fn shuffle(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p.side * p.side;
    if (g.x >= n) { return; }
    let x = g.x % p.side;
    let y = g.x / p.side;
    let k = p.pack;
    let lw = p.side / k;
    let plane = lw * lw;
    let o = (y / k) * lw + x / k;
    let q = (y % k) * k + x % k;
    for (var c = 0u; c < 3u; c++) {
        O[c * n + g.x] = A[(c * k * k + q) * plane + o];
    }
    O[3u * n + g.x] = B[g.x];
    O[4u * n + g.x] = p.grain;
}
