// ------------------------------------------------------------ light mix --
// Sum of the light passes, each × its gain (colour × 2^exposure), in 32-bit float.
// aux[a[6]]: n, then per light gain r, g, b (f32 bits) and float flag;
// aux[a[7] + 2k], aux[a[7] + 2k + 1]: slot pair of light k for this tile.
// a[4], a[5]: the layer made (rgba, or a pass with « all passes »), whose alpha is kept;
// p[1]: it is float. p[0]: float output (out + pad2).
@compute @workgroup_size(16, 16, 1)
fn k_light_mix(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = jobs[g.z];
    let n = aux[j.a[6]];
    var s = vec3<f32>(0.0);
    for (var k = 0u; k < n; k++) {
        let h = j.a[6] + 1u + k * 4u;
        let gain = vec3<f32>(bitcast<f32>(aux[h]), bitcast<f32>(aux[h + 1u]), bitcast<f32>(aux[h + 2u]));
        let v = hs_in(aux[j.a[7] + 2u * k], aux[j.a[7] + 2u * k + 1u], f32(aux[h + 3u]), g.x, g.y);
        s += v.rgb * gain;
    }
    let a = hs_in(j.a[4], j.a[5], j.p[1], g.x, g.y).a;
    if (j.p[0] > 0.5) {
        rw_store_f(j, g.x, g.y, vec4<f32>(s, a));
    } else {
        store(j.out, g.x, g.y, vec4<f32>(s, a));
    }
}
