// Radix-2 Stockham FFTs over the lines of complex grids (fft.comp). Rows: stride 1; columns:
// stride = grid width. Forward: dir = -1; inverse: dir = +1, unnormalised (the multiplying
// passes scale).
//  lines: one line per workgroup in workgroup memory (n <= 2048), workgroup y: the grid of
//         a batch
//  stage: one stage over every line in device memory, src -> dst (larger grids: the final
//         quality's bloom)

struct U {
    n: u32,
    log2n: u32,
    stride: u32,
    line_stride: u32,
    dir: f32,
    batch_stride: u32,
    offset: u32,
    stage: u32,
    lines: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> data: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f32>>;

const MAX_N: u32 = 2048u;
const THREADS: u32 = 256u;
const PI: f32 = 3.14159265358979;

var<workgroup> buf: array<vec2<f32>, 4096>;

@compute @workgroup_size(256)
fn lines(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let line = wid.x;
    let tid = lid.x;
    let n = u.n;
    let half_n = n >> 1u;
    let base = u.offset + wid.y * u.batch_stride + line * u.line_stride;
    for (var k = tid; k < n; k += THREADS) {
        buf[k] = data[base + k * u.stride];
    }
    workgroupBarrier();
    var src = 0u;
    for (var s = 0u; s < u.log2n; s++) {
        let m = 1u << s;
        for (var j = tid; j < half_n; j += THREADS) {
            let k = j & (m - 1u);
            let a = buf[src * MAX_N + j];
            let b = buf[src * MAX_N + j + half_n];
            let ang = u.dir * PI * f32(k) / f32(m);
            let bw = cmul(b, vec2<f32>(cos(ang), sin(ang)));
            let o = (j << 1u) - k;
            buf[(1u - src) * MAX_N + o] = a + bw;
            buf[(1u - src) * MAX_N + o + m] = a - bw;
        }
        src = 1u - src;
        workgroupBarrier();
    }
    for (var k = tid; k < n; k += THREADS) {
        data[base + k * u.stride] = buf[src * MAX_N + k];
    }
}

// x: the butterfly within its line, y + z * 65535: the line.
@compute @workgroup_size(256)
fn stage(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let line = gid.y + gid.z * 65535u;
    let half_n = u.n >> 1u;
    if (j >= half_n || line >= u.lines) { return; }
    let base = u.offset + line * u.line_stride;
    let m = 1u << u.stage;
    let k = j & (m - 1u);
    let a = data[base + j * u.stride];
    let b = data[base + (j + half_n) * u.stride];
    let ang = u.dir * PI * f32(k) / f32(m);
    let bw = cmul(b, vec2<f32>(cos(ang), sin(ang)));
    let o = (j << 1u) - k;
    dst[base + o * u.stride] = a + bw;
    dst[base + (o + m) * u.stride] = a - bw;
}
