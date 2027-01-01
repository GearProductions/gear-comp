// Flare sources (flare_sources.comp): on a coarse pyramid level, the local maxima of
// luminance; the K brightest, each with the light of its 3 x 3 neighbourhood and its
// energy-weighted centre. Energies are the light entering the lens, in image units (pixel
// value x pixels at the image centre): the spots lose the cos^4 the image leaves out (unless
// natural vignetting put it in). One workgroup.

struct U {
    off: u32,
    w: u32,
    h: u32,
    count: u32,
    texel_px: f32,
    natural_vignetting: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P: FlareParams;
@group(0) @binding(2) var<storage, read> pyr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> sources: array<FlareSource>;

var<workgroup> best_lum: atomic<u32>;
var<workgroup> best_idx: atomic<u32>;
var<workgroup> taken: array<u32, 8>;

fn level(i: u32) -> vec3<f32> { return pyr[u.off + i].rgb; }

// Taken, or near a taken peak (an eighth of the image width): one light (an LED bar) is one
// source, its patch growing to hold it, not several sources each with its own kernel.
fn is_taken(i: u32, n: u32) -> bool {
    let x = i32(i % u.w);
    let y = i32(i / u.w);
    let r = f32(u.w) / 8.0;
    for (var k = 0u; k < n; k++) {
        if (taken[k] == 0xFFFFFFFFu) { continue; }
        let tx = i32(taken[k] % u.w);
        let ty = i32(taken[k] / u.w);
        if (taken[k] == i || distance(vec2<f32>(f32(x), f32(y)), vec2<f32>(f32(tx), f32(ty))) < r) { return true; }
    }
    return false;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let total = u.w * u.h;
    for (var r = 0u; r < u.count; r++) {
        if (tid == 0u) {
            atomicStore(&best_lum, 0u);
            atomicStore(&best_idx, 0xFFFFFFFFu);
        }
        workgroupBarrier();
        // This thread's brightest local maximum not taken yet.
        var mine = 0u;
        var mine_idx = 0xFFFFFFFFu;
        for (var i = tid; i < total; i += 256u) {
            if (is_taken(i, r)) { continue; }
            let x = i32(i % u.w);
            let y = i32(i / u.w);
            let l = lum(level(i));
            if (!(l > 0.0)) { continue; }
            var peak = true;
            for (var dy = -1; dy <= 1 && peak; dy++) {
                for (var dx = -1; dx <= 1; dx++) {
                    let qx = x + dx;
                    let qy = y + dy;
                    if ((dx == 0 && dy == 0) || qx < 0 || qy < 0 || qx >= i32(u.w) || qy >= i32(u.h)) { continue; }
                    let q = u32(qy) * u.w + u32(qx);
                    let lq = lum(level(q));
                    // Ties: the lower index wins.
                    if (lq > l || (lq == l && q < i)) {
                        peak = false;
                        break;
                    }
                }
            }
            let bits = bitcast<u32>(l);
            if (peak && bits > mine) {
                mine = bits;
                mine_idx = i;
            }
        }
        atomicMax(&best_lum, mine);
        workgroupBarrier();
        if (mine == atomicLoad(&best_lum) && mine != 0u) { atomicMin(&best_idx, mine_idx); }
        workgroupBarrier();
        if (tid == 0u) {
            let bi = atomicLoad(&best_idx);
            taken[r] = bi;
            var s = FlareSource(vec4<f32>(0.0), vec4<f32>(0.0));
            if (bi != 0xFFFFFFFFu) {
                let x = i32(bi % u.w);
                let y = i32(bi / u.w);
                var e = vec3<f32>(0.0);
                var c = vec2<f32>(0.0);
                var wsum = 0.0;
                for (var dy = -1; dy <= 1; dy++) {
                    for (var dx = -1; dx <= 1; dx++) {
                        let qx = x + dx;
                        let qy = y + dy;
                        if (qx < 0 || qy < 0 || qx >= i32(u.w) || qy >= i32(u.h)) { continue; }
                        let v = level(u32(qy) * u.w + u32(qx));
                        e += v;
                        let wl = lum(v);
                        c += wl * (vec2<f32>(f32(qx), f32(qy)) + 0.5);
                        wsum += wl;
                    }
                }
                let px = c / max(wsum, 1e-30) * u.texel_px;
                // Light in pixel-value x pixels (texel mean x its area).
                e *= u.texel_px * u.texel_px;
                // Direction: picture position (mm, y up) over the focal length.
                let mm = vec2<f32>(px.x / f32(P.width) - 0.5, 0.5 - px.y / f32(P.height)) * vec2<f32>(P.sensor_w, P.sensor_h);
                let t = mm / P.focal;
                if (u.natural_vignetting == 0u) {
                    let d = 1.0 + dot(t, t);
                    e /= d * d;
                }
                s = FlareSource(vec4<f32>(e, 1.0), vec4<f32>(px, t));
            }
            sources[r] = s;
        }
        workgroupBarrier();
    }
}
