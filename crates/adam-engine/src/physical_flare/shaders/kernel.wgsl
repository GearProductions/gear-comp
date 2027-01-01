// A traced ghost drawn into its atlas tile (flare.vert / flare.frag): one grid cell (two
// triangles) per 6 vertices, one instance per (ghost, band) of the source. The cell carries
// the light that entered it; spread over its area on the sensor, that is its brightness,
// clipped per pixel by the aperture (its polygon at the stop) and the elements' rims.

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
@group(0) @binding(3) var<storage, read> vertices: array<FlareVertex>;
@group(0) @binding(6) var<storage, read> layouts: array<vec4<f32>>;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) rim: f32,
    @location(2) rgb: vec3<f32>,
    @location(3) @interpolate(flat) tile: vec2<f32>,
}

fn corner(i: u32) -> vec2<u32> {
    switch i {
        case 0u, 3u: { return vec2<u32>(0u, 0u); }
        case 1u: { return vec2<u32>(1u, 0u); }
        case 2u, 4u: { return vec2<u32>(1u, 1u); }
        default: { return vec2<u32>(0u, 1u); }
    }
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> Out {
    let g = P.grid;
    let per = (g + 1u) * (g + 1u);
    let c = vi / 6u;
    let cell = vec2<u32>(c % g, c / g);
    let base = inst * per;
    let q0 = vertices[base + cell.y * (g + 1u) + cell.x];
    let q1 = vertices[base + cell.y * (g + 1u) + cell.x + 1u];
    let q2 = vertices[base + (cell.y + 1u) * (g + 1u) + cell.x + 1u];
    let q3 = vertices[base + (cell.y + 1u) * (g + 1u) + cell.x];
    let k = corner(vi % 6u);
    let me = vertices[base + (cell.y + k.y) * (g + 1u) + cell.x + k.x];
    let ok = flare_valid(q0) && flare_valid(q1) && flare_valid(q2) && flare_valid(q3);
    // Light entering the cell: the source's, in this band, times the cell's share of the
    // entrance pupil and the path's transmission.
    let id = flare_instance(u.first + inst, P.ghost_count);
    let src = sources[id.x];
    let half_size = bitcast<f32>(P.ghosts[id.y].z);
    let side = 2.0 * half_size / f32(g);
    // Brightness at this vertex: the entrance area of the (up to four) cells around it over
    // the area they cover on the image, each cell's area taken unsigned (the mesh folds at
    // caustics). Interpolated across the cell, so caustics and clipped edges stay smooth.
    let vv = vec2<i32>(cell + k);
    let gi = i32(g);
    var entrance = 0.0;
    var image_area = 0.0;
    for (var cy = vv.y - 1; cy <= vv.y; cy++) {
        for (var cx = vv.x - 1; cx <= vv.x; cx++) {
            if (cx < 0 || cy < 0 || cx >= gi || cy >= gi) { continue; }
            let b0 = base + u32(cy) * (g + 1u) + u32(cx);
            let a = vertices[b0];
            let b = vertices[b0 + 1u];
            let cc = vertices[b0 + g + 2u];
            let d = vertices[b0 + g + 1u];
            if (!(flare_valid(a) && flare_valid(b) && flare_valid(cc) && flare_valid(d))) { continue; }
            let d1 = cc.px - a.px;
            let d2 = d.px - b.px;
            image_area += 0.5 * abs(d1.x * d2.y - d1.y * d2.x);
            entrance += side * side;
        }
    }
    // At least a quarter pixel per cell.
    image_area = max(image_area, 0.25 * entrance / (side * side));
    let light = src.energy.rgb * P.bands[id.z].rgb * flare_weight(me) * P.intensity / P.pupil_area;
    var o: Out;
    o.rgb = select(vec3<f32>(0.0), light * entrance / image_area, ok && entrance > 0.0);
    o.uv = flare_uv(me);
    o.rim = flare_rim(me);
    // Into the ghost's atlas tile, at its convolution grid's scale; only this batch's ghosts.
    let L = layouts[id.y];
    let local = id.y - u.ghost_base;
    let in_tile = L.w > 0.0 && id.y >= u.ghost_base && local < FLARE_GRIDS;
    let tile = vec2<f32>(atlas_tile(min(local, FLARE_GRIDS - 1u)));
    o.tile = tile;
    let t = tile + (me.px - L.xy) / L.z;
    // (rows downwards: the clip space's y is up)
    let size = vec2<f32>(f32(ATLAS_TILE * ATLAS_COLS), f32(ATLAS_TILE * ATLAS_ROWS));
    let ndc = vec2<f32>(t.x / size.x * 2.0 - 1.0, 1.0 - t.y / size.y * 2.0);
    o.pos = select(vec4<f32>(-2.0, -2.0, 0.0, 1.0), vec4<f32>(ndc, 0.0, 1.0), ok && in_tile && src.energy.w > 0.0);
    return o;
}

@fragment
fn fs(i: Out) -> @location(0) vec4<f32> {
    // Only inside the ghost's own tile.
    let t = i.pos.xy - i.tile;
    // Edges a pixel wide, and softened by GHOST_SOFT of the ghost's own size (lens
    // aberrations: geometric optics alone draws a large ghost's edge as sharp as a small
    // one's, which a real lens does not).
    let w = max(length(fwidth(i.uv)), 1e-4) + GHOST_SOFT;
    let a = aperture_mask(i.uv, P.blades, P.rotation, w);
    let rim = clamp(0.5 - (i.rim - 1.0) / (max(fwidth(i.rim), 1e-4) + GHOST_SOFT), 0.0, 1.0);
    if (any(t < vec2<f32>(0.0)) || any(t >= vec2<f32>(f32(ATLAS_TILE)))) { discard; }
    return vec4<f32>(i.rgb * a * rim, 0.0);
}
