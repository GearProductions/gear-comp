// The light of each image source (flare_patch.comp). One workgroup per source: a window of
// PATCH_P x PATCH_P texels of a pyramid level around it, keeping its share of each pixel
// (shares falling off smoothly with the distance to the sources and summing to 1). The
// window starts at the finest level allowed and, while the light touches its border inside
// the image, is centred on the light and doubled (the next level), so a long LED bar fits
// whole while a small lamp keeps fine detail. Only light brighter than 1 % of the source's
// peak counts (a soft ramp from 0.5 %). Then the bounds of that light, its total and
// centroid: the source's energy and position (written to a staging area, copied over the
// sources once every workgroup has read them).

struct U {
    first_level: u32,
    last_level: u32,
    base_scale: f32,
    count: u32,
    natural_vignetting: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P: FlareParams;
@group(0) @binding(2) var<storage, read> pyr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> levels: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sources: array<FlareSource>;
@group(0) @binding(5) var<storage, read_write> patches: array<vec4<f32>>;

const PER: u32 = 8u; // PATCH_P / 32: texels per thread and axis

// Each thread's sums: light-weighted position (x, y), weight, red; then green, blue. (Two arrays
// of vec4 took 32,792 bytes with the atomics, past the 32 KiB DirectX 12 and Metal give.)
var<workgroup> sums: array<vec4<f32>, 1024>;
var<workgroup> sum_gb: array<vec2<f32>, 1024>;
var<workgroup> max_lum: atomic<u32>;
var<workgroup> bmin_x: atomic<u32>;
var<workgroup> bmin_y: atomic<u32>;
var<workgroup> bmax_x: atomic<u32>;
var<workgroup> bmax_y: atomic<u32>;
var<workgroup> done: u32;

// How far the shares blend: half the mean distance from each image source to its nearest.
fn share_sigma() -> f32 {
    var sum = 0.0;
    var n = 0u;
    for (var a = 0u; a < u.count; a++) {
        if (sources[a].energy.w == 0.0) { continue; }
        var near = 1e30;
        for (var b = 0u; b < u.count; b++) {
            if (b == a || sources[b].energy.w == 0.0) { continue; }
            near = min(near, distance(sources[a].pos.xy, sources[b].pos.xy));
        }
        if (near < 1e30) {
            sum += near;
            n += 1u;
        }
    }
    if (n < 2u) { return 1.0; }
    return max(0.5 * sum / f32(n), 1.0);
}

// Source s's share of the light at px: normalised Gaussians of the distance.
fn share(px: vec2<f32>, s: u32, sigma: f32) -> f32 {
    var near = 1e30;
    for (var k = 0u; k < u.count; k++) {
        if (sources[k].energy.w == 0.0) { continue; }
        let d = px - sources[k].pos.xy;
        near = min(near, dot(d, d));
    }
    let g = -0.5 / (sigma * sigma);
    var sum = 0.0;
    for (var k = 0u; k < u.count; k++) {
        if (sources[k].energy.w == 0.0) { continue; }
        let d = px - sources[k].pos.xy;
        sum += exp((dot(d, d) - near) * g);
    }
    let d = px - sources[s].pos.xy;
    return exp((dot(d, d) - near) * g) / sum;
}

@compute @workgroup_size(32, 32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid3: vec3<u32>) {
    let s = wid.x;
    let lid = lid3.xy;
    let tid = lid.y * 32u + lid.x;
    let base = s * PATCH_STRIDE;
    let me = sources[s];
    let valid = me.energy.w > 0.0;
    let sigma = share_sigma();
    var centre = me.pos.xy;
    var origin = vec2<i32>(0);
    var scale = u.base_scale;
    var b0 = vec2<u32>(0u);
    var sz = vec2<u32>(1u);
    var lit = false;
    for (var lv = u.first_level; lv <= u.last_level; lv++) {
        let L = levels[lv];
        scale = u.base_scale * f32(1u << lv);
        origin = vec2<i32>(floor(centre / scale)) - i32(PATCH_P / 2u);
        if (tid == 0u) {
            atomicStore(&max_lum, 0u);
            atomicStore(&bmin_x, 0xFFFFFFFFu);
            atomicStore(&bmin_y, 0xFFFFFFFFu);
            atomicStore(&bmax_x, 0u);
            atomicStore(&bmax_y, 0u);
        }
        workgroupBarrier();
        // Pass 1 (peak) and 2 (the light above the threshold).
        for (var ps = 0u; ps < 2u; ps++) {
            let peak = bitcast<f32>(atomicLoad(&max_lum));
            var my_max = 0.0;
            var acc = vec4<f32>(0.0);
            var acc_rgb = vec3<f32>(0.0);
            for (var j = 0u; j < PER; j++) {
                for (var i = 0u; i < PER; i++) {
                    let t = vec2<i32>(lid * PER + vec2<u32>(i, j));
                    let q = origin + t;
                    var v = vec3<f32>(0.0);
                    let px = (vec2<f32>(q) + 0.5) * scale;
                    if (valid && q.x >= 0 && q.y >= 0 && q.x < i32(L.y) && q.y < i32(L.z)) {
                        v = pyr[L.x + u32(q.y) * L.y + u32(q.x)].rgb * share(px, s, sigma);
                        // The light entering the lens: the image leaves out the cos^4 falloff
                        // unless natural vignetting put it in.
                        if (u.natural_vignetting == 0u) {
                            let mm = vec2<f32>(px.x / f32(P.width) - 0.5, 0.5 - px.y / f32(P.height)) * vec2<f32>(P.sensor_w, P.sensor_h);
                            let tn = mm / P.focal;
                            let c2 = 1.0 + dot(tn, tn);
                            v /= c2 * c2;
                        }
                    }
                    if (ps == 0u) {
                        my_max = max(my_max, lum(v));
                    } else {
                        v *= smoothstep(0.005, 0.01, lum(v) / max(peak, 1e-30));
                        let w = lum(v);
                        acc += vec4<f32>(px * w, w, 0.0);
                        acc_rgb += v;
                        patches[base + PATCH_FINE + u32(t.y) * PATCH_P + u32(t.x)] = vec4<f32>(v, 0.0);
                        if (w > 0.0) {
                            atomicMin(&bmin_x, u32(t.x));
                            atomicMin(&bmin_y, u32(t.y));
                            atomicMax(&bmax_x, u32(t.x));
                            atomicMax(&bmax_y, u32(t.y));
                        }
                    }
                }
            }
            if (ps == 0u) {
                atomicMax(&max_lum, bitcast<u32>(my_max));
            } else {
                sums[tid] = vec4<f32>(acc.xyz, acc_rgb.r);
                sum_gb[tid] = acc_rgb.gb;
            }
            workgroupBarrier();
        }
        for (var stride = 512u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                sums[tid] += sums[tid + stride];
                sum_gb[tid] += sum_gb[tid + stride];
            }
            workgroupBarrier();
        }
        let mnx = atomicLoad(&bmin_x);
        let mny = atomicLoad(&bmin_y);
        let mxx = atomicLoad(&bmax_x);
        let mxy = atomicLoad(&bmax_y);
        lit = mnx != 0xFFFFFFFFu && mxx >= mnx;
        b0 = select(vec2<u32>(0u), vec2<u32>(mnx, mny), lit);
        sz = select(vec2<u32>(1u), vec2<u32>(mxx, mxy) - b0 + 1u, lit);
        // Does the light run past the window, inside the image?
        let last = PATCH_P - 1u;
        let grow = lit && ((mnx == 0u && origin.x > 0) || (mny == 0u && origin.y > 0) || (mxx == last && origin.x + i32(PATCH_P) < i32(L.y)) || (mxy == last && origin.y + i32(PATCH_P) < i32(L.z)));
        let stop = !grow || lv == u.last_level;
        if (!stop && sums[0].z > 0.0) { centre = sums[0].xy / sums[0].z; }
        if (tid == 0u) { done = select(0u, 1u, stop); }
        // (the barrier: every thread has read the sums before the next level overwrites them)
        if (workgroupUniformLoad(&done) == 1u) { break; }
    }
    if (tid == 0u) {
        let total = vec3<f32>(sums[0].w, sum_gb[0]) * scale * scale;
        let any_light = valid && lit && sums[0].z > 0.0;
        // Header: window origin (pixels), texel size (pixels), valid; the light's bounds
        // (origin, extent; pixels).
        patches[base] = vec4<f32>(vec2<f32>(origin) * scale, scale, select(0.0, 1.0, any_light));
        patches[base + 1u] = vec4<f32>((vec2<f32>(origin) + vec2<f32>(b0)) * scale, vec2<f32>(sz) * scale);
        var upd = me;
        if (any_light) {
            let px = sums[0].xy / sums[0].z;
            let mm = vec2<f32>(px.x / f32(P.width) - 0.5, 0.5 - px.y / f32(P.height)) * vec2<f32>(P.sensor_w, P.sensor_h);
            upd = FlareSource(vec4<f32>(total, 1.0), vec4<f32>(px, mm / P.focal));
        }
        let o = u.count * PATCH_STRIDE + 2u * s;
        patches[o] = upd.energy;
        patches[o + 1u] = upd.pos;
    }
}
