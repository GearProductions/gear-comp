// The per-source ghost passes before drawing (flare_trace.comp, flare_bbox.comp,
// flare_layout.comp): trace the ray grids of a source's (ghost, band) instances through the
// lens; the bounds of each ghost's kernel on the image; each ghost's convolution grid.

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
@group(0) @binding(3) var<storage, read_write> vertices: array<FlareVertex>;
@group(0) @binding(4) var<storage, read_write> bbox: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> patches: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> layouts: array<vec4<f32>>;

fn cdiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / dot(b, b);
}

// Reflectance of an interface from n_in into n_out at incidence cosine cos_in, through the
// thin films (in order from the incident side; reversed: crossed from the substrate side),
// both polarisations averaged (characteristic matrices, Macleod).
fn film_reflectance(n_in: f32, n_out: f32, cos_in: f32, lambda: f32, coated: bool, reversed: bool, scale: f32) -> f32 {
    let sin2 = n_in * n_in * (1.0 - cos_in * cos_in);
    let c_out2 = 1.0 - sin2 / (n_out * n_out);
    if (c_out2 <= 0.0) { return 1.0; }
    let c_out = sqrt(c_out2);
    var r_sum = 0.0;
    for (var pol = 0; pol < 2; pol++) {
        // Tilted admittances: s: n cos, p: n / cos.
        let e_in = select(n_in / cos_in, n_in * cos_in, pol == 0);
        let e_out = select(n_out / c_out, n_out * c_out, pol == 0);
        var m00 = vec2<f32>(1.0, 0.0);
        var m01 = vec2<f32>(0.0);
        var m10 = vec2<f32>(0.0);
        var m11 = vec2<f32>(1.0, 0.0);
        let count = select(0u, P.layer_count, coated);
        for (var l = 0u; l < count; l++) {
            let L = P.layers[select(l, count - 1u - l, reversed)];
            let c2 = 1.0 - sin2 / (L.x * L.x);
            let c = sqrt(max(c2, 1e-6));
            let e = select(L.x / c, L.x * c, pol == 0);
            let delta = 6.2831853 * L.x * L.y * scale * c / lambda;
            let cd = cos(delta);
            let sd = sin(delta);
            let a00 = vec2<f32>(cd, 0.0);
            let a01 = vec2<f32>(0.0, sd / e);
            let a10 = vec2<f32>(0.0, e * sd);
            let a11 = vec2<f32>(cd, 0.0);
            let n00 = cmul(m00, a00) + cmul(m01, a10);
            let n01 = cmul(m00, a01) + cmul(m01, a11);
            let n10 = cmul(m10, a00) + cmul(m11, a10);
            let n11 = cmul(m10, a01) + cmul(m11, a11);
            m00 = n00;
            m01 = n01;
            m10 = n10;
            m11 = n11;
        }
        let B = m00 + m01 * e_out;
        let C = m10 + m11 * e_out;
        let r = cdiv(B * e_in - C, B * e_in + C);
        r_sum += dot(r, r);
    }
    return 0.5 * r_sum;
}

// Medium index before surface k (k = 0: air) at band b.
fn n_before(k: i32, b: u32) -> f32 {
    if (k <= 0) { return 1.0; }
    return P.s[k - 1].n[b];
}

// One ray of ghost (gi, gj) in band `band` through the lens: the vertex it makes on the
// picture (its weight times `weight_scale`).
fn trace_ray(gi: i32, gj: i32, band: u32, lambda: f32, o_in: vec3<f32>, d_in: vec3<f32>, weight_scale: f32) -> FlareVertex {
    var o = o_in;
    var d = d_in;
    var weight = 1.0;
    var rim = 0.0;
    var uv = vec2<f32>(0.0);
    var stop_seen = false;
    var ok = true;
    let n = i32(P.surface_count);
    // Path: forward 0..gj (reflect at gj), back to gi (reflect), forward to the end.
    var k = 0;
    var dir = 1;
    var phase = 0;
    for (var st = 0; st < 3 * i32(FLARE_MAX_SURFACES) && ok; st++) {
        let S = P.s[k];
        var p: vec3<f32>;
        var nrm: vec3<f32>;
        if (S.radius == 0.0) {
            if (abs(d.z) < 1e-9) {
                ok = false;
                break;
            }
            let t = (S.z - o.z) / d.z;
            if (t < 0.0) {
                ok = false;
                break;
            }
            p = o + t * d;
            nrm = vec3<f32>(0.0, 0.0, -1.0);
        } else {
            let c = vec3<f32>(0.0, 0.0, S.z + S.radius);
            let oc = o - c;
            let b = dot(oc, d);
            let cc = dot(oc, oc) - S.radius * S.radius;
            let disc = b * b - cc;
            // A ray that misses the sphere is far outside the element: it goes on through the
            // vertex plane, clipped (so the mesh keeps its cells and the clip stays smooth).
            var t = -1.0;
            if (disc >= 0.0) {
                let sq = sqrt(disc);
                let t0 = -b - sq;
                let t1 = -b + sq;
                // pbrt: the nearer root when travelling with the curvature.
                let closer = (d.z > 0.0) != (S.radius < 0.0);
                t = select(max(t0, t1), min(t0, t1), closer);
            }
            if (t < 0.0) {
                if (abs(d.z) < 1e-9) {
                    ok = false;
                    break;
                }
                t = (S.z - o.z) / d.z;
                if (t < 0.0) {
                    ok = false;
                    break;
                }
                p = o + t * d;
                nrm = vec3<f32>(0.0, 0.0, -1.0);
                rim = max(rim, 1.0 + 1e-3);
            } else {
                p = o + t * d;
                nrm = normalize(p - c);
            }
        }
        if (dot(nrm, d) > 0.0) { nrm = -nrm; }
        let r = length(p.xy);
        if ((S.flags & SURF_STOP) != 0u) {
            let q = p.xy / P.stop_radius;
            if (!stop_seen) {
                uv = q;
                stop_seen = true;
            } else {
                rim = max(rim, length(q));
            }
            o = p;
        } else {
            rim = max(rim, r / S.semi);
            let n1 = select(P.s[k].n[band], n_before(k, band), dir > 0);
            let n2 = select(n_before(k, band), P.s[k].n[band], dir > 0);
            let cos_i = clamp(-dot(nrm, d), 0.0, 1.0);
            let coated = (S.flags & SURF_COATED) != 0u;
            // The film sits on the glass: crossed from the glass side when the ray comes
            // from inside.
            let reversed = n1 > n2;
            let R = film_reflectance(n1, n2, cos_i, lambda, coated, reversed, S.coat_scale);
            let reflect_here = (phase == 0 && k == gj) || (phase == 1 && k == gi);
            if (reflect_here) {
                weight *= R;
                d = reflect(d, nrm);
                dir = -dir;
                phase += 1;
            } else {
                weight *= 1.0 - R;
                let eta = n1 / n2;
                let ci = -dot(nrm, d);
                let kk = 1.0 - eta * eta * (1.0 - ci * ci);
                // Total internal reflection: the light stops here; the ray goes on unbent,
                // clipped by how far past the critical angle.
                if (kk <= 0.0) {
                    rim = max(rim, 1.0 + 8.0 * sqrt(-kk));
                } else {
                    d = normalize(eta * d + (eta * ci - sqrt(kk)) * nrm);
                }
            }
            o = p;
        }
        if (phase == 2 && dir > 0 && k == n - 1) { break; }
        k += dir;
        if (k < 0 || k >= n) {
            ok = false;
            break;
        }
    }
    if (ok && d.z > 1e-6) {
        let t = (P.z_sensor - o.z) / d.z;
        let s = o + t * d;
        // Sensor -> picture: turned over, mm -> pixels (rows downwards).
        let pic = -s.xy;
        let px = vec2<f32>((pic.x / P.sensor_w + 0.5) * f32(P.width), (0.5 - pic.y / P.sensor_h) * f32(P.height));
        return flare_pack(px, uv, rim, weight * weight_scale, stop_seen && t > 0.0);
    }
    return flare_pack(vec2<f32>(0.0), vec2<f32>(0.0), 0.0, 0.0, false);
}

// The probe's grid: cells per side (a coarse grid over the whole front element, to find
// where the ghost's light really enters).
const PROBE_GRID: u32 = 48u;

fn bbox_min(g: u32, x: f32, y: f32) {
    atomicMin(&bbox[g * 4u], flare_order(x));
    atomicMin(&bbox[g * 4u + 1u], flare_order(y));
    atomicMin(&bbox[g * 4u + 2u], ~flare_order(x));
    atomicMin(&bbox[g * 4u + 3u], ~flare_order(y));
}

@compute @workgroup_size(64)
fn trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vtx = gid.x;
    let inst = gid.y;
    // Probe: y the ghost, the middle band. Where on the entry plane the rays that get
    // through every rim and the stop start (offsets from the chief ray), into the bounds.
    let probe = u.probe != 0u;
    let g = select(P.grid, PROBE_GRID, probe);
    let per = (g + 1u) * (g + 1u);
    if (vtx >= per || inst >= u.instances) { return; }
    var id: vec3<u32>;
    if (probe) {
        id = vec3<u32>(flare_instance(u.first, P.ghost_count).x, inst, FLARE_BANDS / 2u);
    } else {
        id = flare_instance(u.first + inst, P.ghost_count);
    }
    let src = sources[id.x];
    let out_index = inst * per + vtx;
    if (src.energy.w == 0.0) {
        if (!probe) { vertices[out_index] = flare_pack(vec2<f32>(0.0), vec2<f32>(0.0), 0.0, 0.0, false); }
        return;
    }
    let gh = P.ghosts[id.y];
    let gi = i32(gh.x);
    let gj = i32(gh.y);
    let half_size = bitcast<f32>(gh.z);
    let band = id.z;
    let lambda = P.bands[band].w;
    // Parallel rays from the source (camera looks down -z; the lens axis runs +z to the
    // sensor, the image is turned over).
    let d = normalize(vec3<f32>(-src.pos.z, -src.pos.w, 1.0));
    // Grid around the chief ray, on a plane in front of the lens.
    let z0 = -1.0;
    let centre = d.xy / d.z * (z0 - P.z_pupil);
    let cell = vec2<f32>(f32(vtx % (g + 1u)), f32(vtx / (g + 1u))) / f32(g);
    let reach = P.s[0].semi * 1.1 + length(d.xy / d.z * (P.s[0].z - P.z_pupil));
    if (probe) {
        // The whole front element seen from the source, around the chief ray.
        let off = (cell * 2.0 - 1.0) * reach;
        let v = trace_ray(gi, gj, band, lambda, vec3<f32>(centre + off, z0), d, 1.0);
        let uv = flare_uv(v);
        if (!flare_valid(v) || flare_rim(v) > 1.05 || dot(uv, uv) > 1.1) { return; }
        bbox_min(id.y, off.x, off.y);
        return;
    }
    // The grid: where the probe found the light (a probe cell around it), else the paraxial
    // estimate (half_size around the chief ray).
    var lo = vec2<f32>(-half_size);
    var hi = vec2<f32>(half_size);
    let pb = vec4<u32>(atomicLoad(&bbox[id.y * 4u]), atomicLoad(&bbox[id.y * 4u + 1u]), atomicLoad(&bbox[id.y * 4u + 2u]), atomicLoad(&bbox[id.y * 4u + 3u]));
    let r = vec4<f32>(flare_unorder(pb.x), flare_unorder(pb.y), flare_unorder(~pb.z), flare_unorder(~pb.w));
    if (pb.x != 0xFFFFFFFFu && r.z >= r.x && r.w >= r.y) {
        let pc = 2.0 * reach / f32(PROBE_GRID);
        lo = r.xy - pc;
        hi = r.zw + pc;
    }
    let o = vec3<f32>(centre + mix(lo, hi, cell), z0);
    // Each cell's share of the light: its entrance area over the one the kernel pass assumes
    // (half_size's square cells).
    let side = (hi - lo) / f32(g);
    let side0 = 2.0 * half_size / f32(g);
    let weight_scale = side.x * side.y / (side0 * side0);
    vertices[out_index] = trace_ray(gi, gj, band, lambda, o, d, weight_scale);
}

// The bounds of each ghost's kernel on the image (over its bands), from the traced vertices
// that get through the rims.
@compute @workgroup_size(64)
fn bounds(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vtx = gid.x;
    let inst = gid.y;
    let g = P.grid;
    let per = (g + 1u) * (g + 1u);
    if (vtx >= per || inst >= u.instances) { return; }
    let v = vertices[inst * per + vtx];
    if (!flare_valid(v) || flare_rim(v) > 1.05) { return; }
    let uv = flare_uv(v);
    if (dot(uv, uv) > 1.1) { return; }
    let id = flare_instance(u.first + inst, P.ghost_count);
    bbox_min(id.y, v.px.x, v.px.y);
}

// Ghost kernel bounds, expanded a little for the antialiased edges.
fn ghost_bbox(g: u32) -> vec4<f32> {
    let b = vec4<u32>(atomicLoad(&bbox[g * 4u]), atomicLoad(&bbox[g * 4u + 1u]), atomicLoad(&bbox[g * 4u + 2u]), atomicLoad(&bbox[g * 4u + 3u]));
    let r = vec4<f32>(flare_unorder(b.x), flare_unorder(b.y), flare_unorder(~b.z), flare_unorder(~b.w));
    if (!(r.z >= r.x && r.w >= r.y)) { return vec4<f32>(0.0); }
    let pad = 0.02 * (r.zw - r.xy) + 2.0;
    return vec4<f32>(r.xy - pad, r.zw + pad);
}

// Each ghost's convolution grid for the current source: it must hold the kernel and the
// light scaled by m around it, with a margin; the scale (image pixels per texel) follows,
// never below one pixel.
@compute @workgroup_size(64)
fn ghost_layouts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if (g >= P.ghost_count) { return; }
    let bb = ghost_bbox(g);
    let src = sources[u.source];
    if (!(bb.z > bb.x && bb.w > bb.y) || src.energy.w == 0.0) {
        layouts[g] = vec4<f32>(0.0);
        return;
    }
    let m = bitcast<f32>(P.ghosts[g].w);
    var lo = vec2<f32>(0.0);
    var hi = vec2<f32>(0.0);
    if (u.source < u.image_sources) {
        let H = patches[u.source * PATCH_STRIDE];
        let B = patches[u.source * PATCH_STRIDE + 1u];
        if (H.w > 0.0) {
            let a = m * (B.xy - src.pos.xy);
            let b = m * (B.xy + B.zw - src.pos.xy);
            lo = min(a, b);
            hi = max(a, b);
        }
    }
    let omin = bb.xy + lo;
    let omax = bb.zw + hi;
    let ext = max(omax.x - omin.x, omax.y - omin.y);
    let sigma = max(1.0, (ext + 8.0) / f32(FLARE_N - 4u));
    let centre = 0.5 * (omin + omax);
    layouts[g] = vec4<f32>(centre - 0.5 * f32(FLARE_N) * sigma, sigma, 1.0);
}

// The bounds emptied (min and complemented max at their largest) before a reduction.
@compute @workgroup_size(64)
fn clear_bbox(@builtin(global_invocation_id) gid: vec3<u32>) {
    for (var i = gid.x; i < FLARE_MAX_GHOSTS * 4u; i += 64u) {
        atomicStore(&bbox[i], 0xFFFFFFFFu);
    }
}
