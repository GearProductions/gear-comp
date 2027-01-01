// Scopes drawn from the counts the viewer shader made (viewer.wgsl, scope_accum): each cell a
// glowing trace (logarithmic, so sparse values still show), tinted, filtered like a texture.

struct DrawP {
    mode: u32,
    cols: u32,
    rows: u32,
    vs: u32,
    n: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    // the plot in framebuffer pixels: x, y, width, height
    rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> d: DrawP;
@group(0) @binding(1) var<storage, read> counts: array<u32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var xy = vec2<f32>(-1.0, -1.0);
    if (vi == 1u) { xy = vec2<f32>(3.0, -1.0); }
    if (vi == 2u) { xy = vec2<f32>(-1.0, 3.0); }
    var o: VsOut;
    o.pos = vec4<f32>(xy, 0.0, 1.0);
    return o;
}

// RGB overlay (mode 3): the three planes at the same place, their traces added, not multiplied
// (pure red, green, blue: white where all three meet)
fn overlay_texel(x: i32, y: i32, w: i32, h: i32) -> vec3<f32> {
    let cx = u32(clamp(x, 0, w - 1));
    let cy = u32(clamp(y, 0, h - 1));
    let plane = d.cols * u32(h);
    var rgb = vec3<f32>(0.0);
    for (var k = 0u; k < 3u; k = k + 1u) {
        let c = counts[k * plane + cy * d.cols + cx];
        if (c > 0u) {
            let peak = f32(max(counts[d.n + k], 1u));
            rgb[k] = clamp(log(1.0 + f32(c)) / log(1.0 + peak), 0.0, 1.0) * 0.85 + 0.15;
        }
    }
    return rgb;
}

// The picture's texel (x, y): black where empty, else the plane's tint times the trace
fn texel(x: i32, y: i32, w: i32, h: i32) -> vec3<f32> {
    if (d.mode == 3u) {
        return overlay_texel(x, y, w, h);
    }
    let cx = clamp(x, 0, w - 1);
    let cy = clamp(y, 0, h - 1);
    var plane = 0u;
    var lx = u32(cx);
    if (d.mode == 1u) {
        plane = u32(cx) / d.cols;
        lx = u32(cx) - plane * d.cols;
    }
    var pw = d.cols;
    if (d.mode == 2u) {
        pw = d.vs;
    }
    let c = counts[plane * pw * u32(h) + u32(cy) * pw + lx];
    if (c == 0u) {
        return vec3<f32>(0.0);
    }
    let peak = f32(max(counts[d.n + plane], 1u));
    let a = clamp(log(1.0 + f32(c)) / log(1.0 + peak), 0.0, 1.0) * 0.85 + 0.15;
    var tint = vec3<f32>(0.75, 0.95, 0.8);
    if (d.mode == 1u) {
        if (plane == 0u) { tint = vec3<f32>(1.0, 0.25, 0.25); }
        if (plane == 1u) { tint = vec3<f32>(0.3, 1.0, 0.3); }
        if (plane == 2u) { tint = vec3<f32>(0.35, 0.5, 1.0); }
    }
    return min(tint * a, vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var w = i32(d.cols);
    var h = i32(d.rows);
    if (d.mode == 1u) { w = 3 * i32(d.cols); }
    if (d.mode == 2u) { w = i32(d.vs); h = i32(d.vs); }
    let uv = (in.pos.xy - d.rect.xy) / max(d.rect.zw, vec2<f32>(1.0));
    let f = uv * vec2<f32>(f32(w), f32(h)) - 0.5;
    let b = floor(f);
    let t = f - b;
    let x = i32(b.x);
    let y = i32(b.y);
    let top = mix(texel(x, y, w, h), texel(x + 1, y, w, h), t.x);
    let bot = mix(texel(x, y + 1, w, h), texel(x + 1, y + 1, w, h), t.x);
    return vec4<f32>(mix(top, bot, t.y), 1.0);
}
