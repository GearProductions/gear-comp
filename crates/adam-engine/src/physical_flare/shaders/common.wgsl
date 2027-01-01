// Physical Flare on the GPU: what every pass shares (prepended to each pass's source by
// gpu.rs). A port of Gear Render's GLSL passes (flare.glsl and the post_*.comp, flare_*.comp,
// flare.vert / .frag and flare_ghost.vert / .frag), with bound buffers instead of device
// addresses and a uniform block per pass instead of push constants.
//
// Flare (Hullin et al. 2011, "Physically-Based Real-Time Physical Flare Rendering"): for
// each source, ghost (pair of reflecting surfaces) and wavelength band a grid of parallel
// rays crosses the entrance pupil; the trace pass follows them exactly (spheres, Snell,
// Fresnel with thin-film coatings) to the sensor, the kernel pass draws the grid as a mesh
// whose cells carry the light that entered them.

const FLARE_BANDS: u32 = 6u;
const FLARE_MAX_SURFACES: u32 = 48u;
const FLARE_MAX_GHOSTS: u32 = 64u;
const SURF_STOP: u32 = 1u;
const SURF_COATED: u32 = 2u;

// Extended sources: each ghost of a source gets an N x N grid at its own scale holding the
// kernel and the light; one FFT convolution per ghost.
const FLARE_N: u32 = 512u;
const FLARE_GRIDS: u32 = 8u;
const PATCH_P: u32 = 256u;
// Per source: header (window origin px, texel px, valid), light bounds (origin px, extent
// px), texels.
const PATCH_STRIDE: u32 = 65538u; // 2 + PATCH_P * PATCH_P
const PATCH_FINE: u32 = 2u;
const ATLAS_TILE: u32 = 512u;
const ATLAS_COLS: u32 = 4u;
const ATLAS_ROWS: u32 = 2u;
const GHOST_SOFT: f32 = 0.04;
// Adam's tiles (adam_core::TILE): 256 x 256 pixels, rgba as two words of half floats.
const TILE: u32 = 256u;
const TILE_WORDS: u32 = 131072u;

struct FlareSurface {
    z: f32,
    radius: f32,
    semi: f32,
    flags: u32,
    n: array<f32, 6>,
    coat_scale: f32,
    pad1: f32,
}

struct FlareParams {
    s: array<FlareSurface, 48>,
    ghosts: array<vec4<u32>, 64>,
    bands: array<vec4<f32>, 6>,
    layers: array<vec4<f32>, 3>,
    surface_count: u32,
    ghost_count: u32,
    layer_count: u32,
    source_count: u32,
    stop_index: u32,
    z_sensor: f32,
    z_pupil: f32,
    stop_radius: f32,
    pupil_area: f32,
    focal: f32,
    sensor_w: f32,
    sensor_h: f32,
    width: u32,
    height: u32,
    blades: u32,
    rotation: f32,
    intensity: f32,
    grid: u32,
    pad0: f32,
    pad1: f32,
}

struct FlareSource {
    energy: vec4<f32>,
    pos: vec4<f32>,
}

// Packed: image position (pixels); the position in the stop at its first crossing (stop
// radii), halves; the largest share of an element's clear aperture used (> 1: clipped;
// negative: the ray failed) and log2 of the transmission x the two reflections, halves.
struct FlareVertex {
    px: vec2<f32>,
    uv: u32,
    rim_logw: u32,
}

fn flare_pack(px: vec2<f32>, uv: vec2<f32>, rim: f32, weight: f32, valid: bool) -> FlareVertex {
    let lw = log2(max(weight, 1e-30));
    let r = select(-1.0, min(rim, 60000.0), valid);
    return FlareVertex(px, pack2x16float(clamp(uv, vec2<f32>(-60000.0), vec2<f32>(60000.0))), pack2x16float(vec2<f32>(r, lw)));
}
fn flare_uv(v: FlareVertex) -> vec2<f32> { return unpack2x16float(v.uv); }
fn flare_rim(v: FlareVertex) -> f32 { return unpack2x16float(v.rim_logw).x; }
fn flare_weight(v: FlareVertex) -> f32 { return exp2(unpack2x16float(v.rim_logw).y); }
fn flare_valid(v: FlareVertex) -> bool { return unpack2x16float(v.rim_logw).x >= 0.0; }

// Instance index -> (source, ghost, band).
fn flare_instance(inst: u32, ghosts: u32) -> vec3<u32> {
    let band = inst % FLARE_BANDS;
    let rest = inst / FLARE_BANDS;
    return vec3<u32>(rest / ghosts, rest % ghosts, band);
}

// Inside the aperture (stop radii): 1 inside, 0 outside, a pixel-wide ramp (`w`: the uv
// change across a pixel).
fn aperture_mask(uv: vec2<f32>, blades: u32, rotation: f32, w: f32) -> f32 {
    var d: f32;
    if (blades < 3u) {
        d = length(uv) - 1.0;
    } else {
        // Regular polygon inscribed in the unit circle: distance to the nearest side.
        let seg = 6.2831853 / f32(blades);
        let a = atan2(uv.y, uv.x) - rotation;
        let k = floor(a / seg);
        let mid = (k + 0.5) * seg;
        d = length(uv) * cos(a - mid) - cos(0.5 * seg);
    }
    return clamp(0.5 - d / max(w, 1e-6), 0.0, 1.0);
}

// Ghost kernel bounds (image pixels): min stored as order-preserving bits, max as their
// complement (both reduced by atomicMin).
fn flare_order(x: f32) -> u32 { return bitcast<u32>(x + 1e6); }
fn flare_unorder(b: u32) -> f32 { return bitcast<f32>(b) - 1e6; }

// The atlas tile of a ghost of the current batch (its index in the batch): its origin.
fn atlas_tile(ghost: u32) -> vec2<u32> { return vec2<u32>(ghost % ATLAS_COLS, ghost / ATLAS_COLS) * ATLAS_TILE; }

fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn conj2(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x, -a.y); }
fn times_i(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(-a.y, a.x); }
fn over_i(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.y, -a.x); }

// The share of colour c that blooms: its luminance above `t`, faded in quadratically over
// t -/+ k (k = knee x t).
fn bloom_bright(c: vec3<f32>, t: f32, knee: f32) -> vec3<f32> {
    if (t <= 0.0) { return c; }
    let l = lum(c);
    if (l <= 0.0) { return vec3<f32>(0.0); }
    let k = max(knee * t, 1e-6);
    let soft = clamp(l - t + k, 0.0, 2.0 * k);
    let over = max(soft * soft / (4.0 * k), l - t);
    return c * (max(over, 0.0) / l);
}

// A pixel of an image held as Adam's tiles (tile-major, `gx` tiles a row).
fn tiled_index(x: u32, y: u32, gx: u32) -> u32 {
    return ((y / TILE) * gx + x / TILE) * TILE_WORDS + ((y % TILE) * TILE + x % TILE) * 2u;
}
