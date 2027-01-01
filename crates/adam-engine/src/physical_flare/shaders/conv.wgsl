// A batch of ghosts of one source convolved with the source's light (flare_pack.comp,
// flare_mul.comp): `pack` fills each ghost's grids, A = kernel (r + i g), B = the light
// (r + i g), C = kernel b + i light b; after the forward FFTs `mul` multiplies the spectra
// channel by channel (split by Hermitian symmetry, packed back: A <- (k * light) r + i g,
// C <- (k * light) b, with the inverse FFT's 1 / N^2).

struct U {
    instances: u32,
    first: u32,
    source: u32,
    image_sources: u32,
    ghost_base: u32,
    probe: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P: FlareParams;
@group(0) @binding(2) var<storage, read> sources: array<FlareSource>;
@group(0) @binding(5) var<storage, read> patches: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> layouts: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> grids: array<vec2<f32>>;
@group(0) @binding(8) var atlas: texture_2d<f32>;

fn patch_texel(t: vec2<i32>) -> vec3<f32> {
    if (any(t < vec2<i32>(0)) || any(t >= vec2<i32>(i32(PATCH_P)))) { return vec3<f32>(0.0); }
    return patches[u.source * PATCH_STRIDE + PATCH_FINE + u32(t.y) * PATCH_P + u32(t.x)].rgb;
}

fn patch_bilinear(y: vec2<f32>, H: vec4<f32>) -> vec3<f32> {
    let t = (y - H.xy) / H.z - 0.5;
    let i0 = vec2<i32>(floor(t));
    let f = t - vec2<f32>(i0);
    return mix(mix(patch_texel(i0), patch_texel(i0 + vec2<i32>(1, 0)), f.x), mix(patch_texel(i0 + vec2<i32>(0, 1)), patch_texel(i0 + vec2<i32>(1, 1)), f.x), f.y);
}

// The kernel sits where it is on the image (texel u covers layout origin + sigma u); the
// light is a field of shifts: texel u (signed, wrapped) holds the share of the source's
// light whose ghost lands sigma u away, i.e. that comes from sigma u / m away from the
// source's centre.
@compute @workgroup_size(8, 8)
fn pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let uu = gid.xy;
    let local = gid.z;
    let g = u.ghost_base + local;
    if (uu.x >= FLARE_N || uu.y >= FLARE_N || g >= P.ghost_count) { return; }
    let n2 = FLARE_N * FLARE_N;
    let section = FLARE_GRIDS * n2;
    let idx = local * n2 + uu.y * FLARE_N + uu.x;
    let L = layouts[g];
    var k = vec3<f32>(0.0);
    var w = vec3<f32>(0.0);
    if (L.w > 0.0) {
        k = textureLoad(atlas, vec2<i32>(atlas_tile(local) + uu), 0).rgb;
        let src = sources[u.source];
        let m0 = bitcast<f32>(P.ghosts[g].w);
        let am = max(abs(m0), 1e-4);
        let m = select(am, -am, m0 < 0.0);
        let su = vec2<i32>(uu) - vec2<i32>(select(vec2<u32>(0u), vec2<u32>(1u), uu >= vec2<u32>(FLARE_N / 2u))) * i32(FLARE_N);
        var has_patch = false;
        var H = vec4<f32>(0.0);
        if (u.source < u.image_sources) {
            H = patches[u.source * PATCH_STRIDE];
            has_patch = H.w > 0.0;
        }
        if (has_patch) {
            let sigma = L.z;
            // The source area behind this texel (pixels), and its light: box-filtered when it
            // spans several patch texels.
            let foot = sigma / am;
            let y = src.pos.xy + sigma * vec2<f32>(su) / m;
            let taps = i32(clamp(ceil(foot / H.z), 1.0, 6.0));
            var v = vec3<f32>(0.0);
            for (var j = 0; j < taps; j++) {
                for (var i = 0; i < taps; i++) {
                    v += patch_bilinear(y + foot * ((vec2<f32>(f32(i), f32(j)) + 0.5) / f32(taps) - 0.5), H);
                }
            }
            v /= f32(taps * taps);
            w = v * foot * foot / max(src.energy.rgb, vec3<f32>(1e-30));
        } else if (all(su == vec2<i32>(0))) {
            w = vec3<f32>(1.0); // a point source
        }
    }
    grids[idx] = k.rg;
    grids[section + idx] = w.rg;
    grids[2u * section + idx] = vec2<f32>(k.b, w.b);
}

// The spectra of x and y from Z = FFT(x + i y), at k (zk) and -k (zj).
fn split_x(zk: vec2<f32>, zj: vec2<f32>) -> vec2<f32> { return 0.5 * (zk + conj2(zj)); }
fn split_y(zk: vec2<f32>, zj: vec2<f32>) -> vec2<f32> { return over_i(0.5 * (zk - conj2(zj))); }

@compute @workgroup_size(8, 8)
fn mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.xy;
    let local = gid.z;
    let g = u.ghost_base + local;
    if (p.x >= FLARE_N || p.y >= FLARE_N || g >= P.ghost_count) { return; }
    if (layouts[g].w == 0.0) { return; }
    let q = (vec2<u32>(FLARE_N) - p) % FLARE_N;
    let n2 = FLARE_N * FLARE_N;
    let i = p.y * FLARE_N + p.x;
    let j = q.y * FLARE_N + q.x;
    if (j < i) { return; }
    let section = FLARE_GRIDS * n2;
    let base = local * n2;
    let a_i = grids[base + i];
    let a_j = grids[base + j];
    let l_i = grids[section + base + i];
    let l_j = grids[section + base + j];
    let c_i = grids[2u * section + base + i];
    let c_j = grids[2u * section + base + j];
    let kr = split_x(a_i, a_j);
    let kg = split_y(a_i, a_j);
    let lr = split_x(l_i, l_j);
    let lg = split_y(l_i, l_j);
    let kb = split_x(c_i, c_j);
    let lb = split_y(c_i, c_j);
    let norm = 1.0 / f32(n2);
    let r = cmul(kr, lr);
    let gg = cmul(kg, lg);
    let b = cmul(kb, lb);
    // At -k the spectra are conjugate (real signals).
    grids[base + i] = (r + times_i(gg)) * norm;
    grids[2u * section + base + i] = b * norm;
    if (j != i) {
        grids[base + j] = (conj2(r) + times_i(conj2(gg))) * norm;
        grids[2u * section + base + j] = conj2(b) * norm;
    }
}
