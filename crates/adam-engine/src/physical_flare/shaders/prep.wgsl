// Image preparation (post_prep.comp):
//  pyramid0: box-downsample the input tiles by `scale` -> pyramid level 0 (the flare sources)
//  halve:    a pyramid level -> the next one
//  grids:    the light that blooms (the input plus the ghosts, above the threshold),
//            box-downsampled by `scale` into the FFT grids (R + iG, B + i0), zero padded

struct U {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    grid_w: u32,
    grid_h: u32,
    scale: u32,
    gx: u32,
    src_off: u32,
    dst_off: u32,
    threshold: f32,
    knee: f32,
    ghosts: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> tiles: array<u32>;
@group(0) @binding(2) var<storage, read_write> pyr: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> grid_a: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> grid_b: array<vec2<f32>>;
@group(0) @binding(5) var ghost_img: texture_2d<f32>;

fn input_at(x: u32, y: u32) -> vec4<f32> {
    let i = tiled_index(x, y, u.gx);
    return vec4<f32>(unpack2x16float(tiles[i]), unpack2x16float(tiles[i + 1u]));
}

@compute @workgroup_size(8, 8)
fn pyramid0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.xy;
    if (p.x >= u.dst_w || p.y >= u.dst_h) { return; }
    let k = u.scale;
    var c = vec4<f32>(0.0);
    var n = 0.0;
    for (var y = 0u; y < k; y++) {
        for (var x = 0u; x < k; x++) {
            let q = p * k + vec2<u32>(x, y);
            if (q.x < u.src_w && q.y < u.src_h) {
                c += input_at(q.x, q.y);
                n += 1.0;
            }
        }
    }
    pyr[u.dst_off + p.y * u.dst_w + p.x] = c / max(n, 1.0);
}

@compute @workgroup_size(8, 8)
fn halve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.xy;
    if (p.x >= u.dst_w || p.y >= u.dst_h) { return; }
    var c = vec4<f32>(0.0);
    var n = 0.0;
    for (var y = 0u; y < 2u; y++) {
        for (var x = 0u; x < 2u; x++) {
            let q = p * 2u + vec2<u32>(x, y);
            if (q.x < u.src_w && q.y < u.src_h) {
                c += pyr[u.src_off + q.y * u.src_w + q.x];
                n += 1.0;
            }
        }
    }
    pyr[u.dst_off + p.y * u.dst_w + p.x] = c / max(n, 1.0);
}

@compute @workgroup_size(8, 8)
fn grids(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.xy;
    if (p.x >= u.grid_w || p.y >= u.grid_h) { return; }
    var c = vec3<f32>(0.0);
    if (p.x < u.dst_w && p.y < u.dst_h) {
        let k = u.scale;
        var n = 0.0;
        for (var y = 0u; y < k; y++) {
            for (var x = 0u; x < k; x++) {
                let q = p * k + vec2<u32>(x, y);
                if (q.x < u.src_w && q.y < u.src_h) {
                    var v = input_at(q.x, q.y).rgb;
                    if (u.ghosts != 0u) {
                        v += textureLoad(ghost_img, vec2<i32>(q), 0).rgb;
                    }
                    c += bloom_bright(v, u.threshold, u.knee);
                    n += 1.0;
                }
            }
        }
        c /= max(n, 1.0);
    }
    let g = p.y * u.grid_w + p.x;
    grid_a[g] = c.rg;
    grid_b[g] = vec2<f32>(c.b, 0.0);
}
