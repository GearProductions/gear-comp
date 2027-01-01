// A batch's convolved ghost grids drawn onto the ghost image (flare_ghost.vert / .frag):
// one quad per ghost, its grid read bilinearly, added.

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
@group(0) @binding(6) var<storage, read> layouts: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> grids: array<vec2<f32>>;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) layout_: vec4<f32>,
    @location(1) @interpolate(flat) ghost: u32,
}

fn corner(i: u32) -> vec2<f32> {
    switch i {
        case 0u, 3u: { return vec2<f32>(0.0, 0.0); }
        case 1u: { return vec2<f32>(1.0, 0.0); }
        case 2u, 4u: { return vec2<f32>(1.0, 1.0); }
        default: { return vec2<f32>(0.0, 1.0); }
    }
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> Out {
    let g = u.ghost_base + inst;
    var o: Out;
    o.ghost = inst; // its grid in the batch
    o.pos = vec4<f32>(-2.0, -2.0, 0.0, 1.0);
    o.layout_ = vec4<f32>(0.0);
    if (g >= P.ghost_count) { return o; }
    let L = layouts[g];
    o.layout_ = L;
    if (L.w == 0.0) { return o; }
    let pos = L.xy + corner(vi % 6u) * f32(FLARE_N) * L.z;
    // (rows downwards: the clip space's y is up)
    o.pos = vec4<f32>(pos.x / f32(P.width) * 2.0 - 1.0, 1.0 - pos.y / f32(P.height) * 2.0, 0.0, 1.0);
    return o;
}

fn grid(t: vec2<i32>, ghost: u32) -> vec3<f32> {
    if (any(t < vec2<i32>(0)) || any(t >= vec2<i32>(i32(FLARE_N)))) { return vec3<f32>(0.0); }
    let n2 = FLARE_N * FLARE_N;
    let i = ghost * n2 + u32(t.y) * FLARE_N + u32(t.x);
    return vec3<f32>(grids[i], grids[2u * FLARE_GRIDS * n2 + i].x);
}

@fragment
fn fs(i: Out) -> @location(0) vec4<f32> {
    let t = (i.pos.xy - i.layout_.xy) / i.layout_.z - 0.5;
    let i0 = vec2<i32>(floor(t));
    let f = t - vec2<f32>(i0);
    let v = mix(mix(grid(i0, i.ghost), grid(i0 + vec2<i32>(1, 0), i.ghost), f.x), mix(grid(i0 + vec2<i32>(0, 1), i.ghost), grid(i0 + vec2<i32>(1, 1), i.ghost), f.x), f.y);
    return vec4<f32>(max(v, vec3<f32>(0.0)), 0.0);
}
