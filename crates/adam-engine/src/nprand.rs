//! numpy's random generator, bit for bit: `np.random.default_rng(seed)` (SeedSequence
//! + PCG64) and its float32 normal distribution (`standard_normal(dtype=np.float32)`, ziggurat).
//! Used for Digital Film grain, which must produce exactly the same grains as GearFilm
//! (Python / numpy): same seed, same draws, in the same order.
//!
//! Sources: numpy/random/bit_generator.pyx (SeedSequence), src/pcg64/pcg64.h (PCG64
//! XSL-RR 128/64, buffered 32-bit output), src/distributions/distributions.c
//! (random_standard_normal_f) and ziggurat_constants.h (tables), numpy, BSD licence.

use crate::ziggurat_tables::{FI_DOUBLE, FI_FLOAT, KI_DOUBLE, KI_FLOAT, WI_DOUBLE, WI_FLOAT};

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut v = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hash_const);
    v ^ (v >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> XSHIFT)
}

/// `SeedSequence(entropy).generate_state(4, np.uint64)` for a positive integer seed.
pub fn seed_sequence_state(entropy: u64) -> [u64; 4] {
    // the integer as 32-bit words, least significant first (at least one word)
    let mut ent: Vec<u32> = Vec::new();
    let mut e = entropy;
    loop {
        ent.push(e as u32);
        e >>= 32;
        if e == 0 {
            break;
        }
    }
    let mut pool = [0u32; 4];
    let mut hc = INIT_A;
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(*ent.get(i).unwrap_or(&0), &mut hc);
    }
    for i_src in 0..4 {
        for i_dst in 0..4 {
            if i_src != i_dst {
                pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], &mut hc));
            }
        }
    }
    for &w in ent.iter().skip(4) {
        for p in pool.iter_mut() {
            *p = mix(*p, hashmix(w, &mut hc));
        }
    }
    // generate_state: 8 32-bit words, grouped into 4 64-bit words (little-endian)
    let mut hc = INIT_B;
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate() {
        let mut d = pool[i % 4] ^ hc;
        hc = hc.wrapping_mul(MULT_B);
        d = d.wrapping_mul(hc);
        *w = d ^ (d >> XSHIFT);
    }
    let mut out = [0u64; 4];
    for (i, o) in out.iter_mut().enumerate() {
        *o = words[2 * i] as u64 | ((words[2 * i + 1] as u64) << 32);
    }
    out
}

const PCG_MULT: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;

/// numpy's PCG64 (XSL-RR 128/64), with the 32-bit buffer of `next_uint32`.
#[derive(Clone)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
    has_u32: bool,
    u32_kept: u32,
}

impl Pcg64 {
    /// `np.random.default_rng(seed)`.
    pub fn default_rng(seed: u64) -> Self {
        let s = seed_sequence_state(seed);
        let initstate = ((s[0] as u128) << 64) | s[1] as u128;
        let initseq = ((s[2] as u128) << 64) | s[3] as u128;
        let mut g = Pcg64 { state: 0, inc: (initseq << 1) | 1, has_u32: false, u32_kept: 0 };
        g.step();
        g.state = g.state.wrapping_add(initstate);
        g.step();
        g
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    /// Advances by `delta` 64-bit draws at once (LCG jump, in O(log delta)).
    fn advance(&mut self, mut delta: u128) {
        let (mut acc_mult, mut acc_plus) = (1u128, 0u128);
        let (mut cur_mult, mut cur_plus) = (PCG_MULT, self.inc);
        while delta > 0 {
            if delta & 1 == 1 {
                acc_mult = acc_mult.wrapping_mul(cur_mult);
                acc_plus = acc_plus.wrapping_mul(cur_mult).wrapping_add(cur_plus);
            }
            cur_plus = cur_mult.wrapping_add(1).wrapping_mul(cur_plus);
            cur_mult = cur_mult.wrapping_mul(cur_mult);
            delta >>= 1;
        }
        self.state = acc_mult.wrapping_mul(self.state).wrapping_add(acc_plus);
    }

    /// The generator `k` 32-bit words further in the `next_u32` stream.
    fn at_u32(&self, mut k: u64) -> Pcg64 {
        let mut g = self.clone();
        if g.has_u32 {
            if k == 0 {
                return g;
            }
            g.has_u32 = false;
            k -= 1;
        }
        g.advance((k / 2) as u128);
        if k % 2 == 1 {
            g.next_u32();
        }
        g
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((hi >> 58) as u32)
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.has_u32 {
            self.has_u32 = false;
            return self.u32_kept;
        }
        let n = self.next_u64();
        self.has_u32 = true;
        self.u32_kept = (n >> 32) as u32;
        n as u32
    }

    /// One value of `standard_normal(dtype=np.float32)` (numpy's float ziggurat).
    pub fn standard_normal_f32(&mut self) -> f32 {
        normal_f32_from(&mut || self.next_u32())
    }

    /// `random()`: double in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// `uniform(low, high)`.
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    /// `integers(low, high)` (int64, `high` excluded): numpy's Lemire method.
    pub fn integers(&mut self, low: i64, high: i64) -> i64 {
        let rng = (high - 1 - low) as u64;
        if rng == 0 {
            return low;
        }
        if rng == 0xFFFF_FFFF {
            return low + self.next_u32() as i64;
        }
        if rng < 0xFFFF_FFFF {
            let rng = rng as u32;
            let excl = rng + 1;
            let mut m = self.next_u32() as u64 * excl as u64;
            let mut left = m as u32;
            if left < excl {
                let threshold = (u32::MAX - rng) % excl;
                while left < threshold {
                    m = self.next_u32() as u64 * excl as u64;
                    left = m as u32;
                }
            }
            return low + (m >> 32) as i64;
        }
        // 64-bit Lemire
        let excl = rng.wrapping_add(1);
        let mut m = self.next_u64() as u128 * excl as u128;
        let mut left = m as u64;
        if left < excl {
            let threshold = (u64::MAX - rng) % excl;
            while left < threshold {
                m = self.next_u64() as u128 * excl as u128;
                left = m as u64;
            }
        }
        low + (m >> 64) as i64
    }

    /// `standard_normal()` in double (numpy's double ziggurat).
    pub fn standard_normal(&mut self) -> f64 {
        const R: f64 = 3.654_152_885_361_008_796_351_947_251_8;
        const INV_R: f64 = 0.273_661_237_329_758_272_033_382_475_96;
        loop {
            let r0 = self.next_u64();
            let idx = (r0 & 0xff) as usize;
            let r = r0 >> 8;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let sign = if r & 1 == 1 { -1.0 } else { 1.0 };
            let x = rabs as f64 * WI_DOUBLE[idx] * sign;
            if rabs < KI_DOUBLE[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -INV_R * (-self.next_f64()).ln_1p();
                    let yy = -(-self.next_f64()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 == 1 { -(R + xx) } else { R + xx };
                    }
                }
            } else if (FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]) * self.next_f64() + FI_DOUBLE[idx] < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }

    /// `normal(loc, scale)`.
    pub fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        loc + scale * self.standard_normal()
    }

    /// `standard_normal(n, dtype=np.float32)`: n draws in order, bit for bit, decoded
    /// in parallel. The stream of 32-bit words is cut into chunks; each chunk is decoded
    /// from its position (LCG jump), then stitched back: a draw almost always consumes
    /// a single word, so decoding a chunk immediately falls back onto the true
    /// draw boundaries (otherwise, the pass restarts from the exact position).
    pub fn fill_standard_normal_f32(&mut self, out: &mut [f32]) {
        use rayon::prelude::*;
        const CHUNK: u64 = 1 << 18;
        const HEAD: usize = 64;
        let n = out.len();
        if n < (1 << 22) {
            for v in out {
                *v = self.standard_normal_f32();
            }
            return;
        }
        struct Part {
            start: u64,
            head: Vec<u64>,
            vals: Vec<f32>,
            end: u64,
        }
        let base = self.clone();
        // one draw from position `pos` in the stream (advanced by the words consumed)
        let one = |g: &mut Pcg64, pos: &mut u64| -> f32 {
            let mut c = 0u64;
            let v = normal_f32_from(&mut || {
                c += 1;
                g.next_u32()
            });
            *pos += c;
            v
        };
        let parts_per_round = (rayon::current_num_threads() * 4).max(8) as u64;
        let (mut filled, mut pos) = (0usize, 0u64);
        'rounds: while filled < n {
            let round = pos;
            let parts: Vec<Part> = (0..parts_per_round)
                .into_par_iter()
                .map(|c| {
                    let (start, stop) = (round + c * CHUNK, round + (c + 1) * CHUNK);
                    let mut g = base.at_u32(start);
                    let mut p = start;
                    let mut head = Vec::with_capacity(HEAD);
                    let mut vals = Vec::with_capacity(CHUNK as usize);
                    while p < stop {
                        if head.len() < HEAD {
                            head.push(p);
                        }
                        vals.push(one(&mut g, &mut p));
                    }
                    Part { start, head, vals, end: p }
                })
                .collect();
            for part in parts {
                // join: `pos` is the true start of the next draw (>= part.start)
                let mut skip = 0;
                if pos != part.start {
                    let mut g = base.at_u32(pos);
                    loop {
                        if let Some(i) = part.head.iter().position(|&h| h == pos) {
                            skip = i;
                            break;
                        }
                        if part.head.last().is_none_or(|&l| pos > l) {
                            continue 'rounds; // no join: new pass from `pos`
                        }
                        out[filled] = one(&mut g, &mut pos);
                        filled += 1;
                        if filled == n {
                            break 'rounds;
                        }
                    }
                }
                let avail = part.vals.len() - skip;
                if avail <= n - filled {
                    out[filled..filled + avail].copy_from_slice(&part.vals[skip..]);
                    filled += avail;
                    pos = part.end;
                } else {
                    // last partial chunk: the end sequentially, to know the position
                    let mut g = base.at_u32(pos);
                    while filled < n {
                        out[filled] = one(&mut g, &mut pos);
                        filled += 1;
                    }
                    break 'rounds;
                }
                if filled == n {
                    break 'rounds;
                }
            }
        }
        *self = base.at_u32(pos);
    }
}

/// numpy's `random_standard_normal_f` over a stream of 32-bit words (`next_uint32`).
fn normal_f32_from(next: &mut impl FnMut() -> u32) -> f32 {
    const R: f32 = 3.654_152_885_361_008_796_351_947_251_8_f32;
    const INV_R: f32 = 0.273_661_237_329_758_272_033_382_475_96_f32;
    let f32_of = |u: u32| (u >> 8) as f32 * (1.0f32 / 16777216.0f32);
    loop {
        let r = next();
        let idx = (r & 0xff) as usize;
        let rabs = (r >> 9) & 0x007f_ffff;
        let sign = if (r >> 8) & 1 == 1 { -1.0f32 } else { 1.0f32 };
        let x = rabs as f32 * WI_FLOAT[idx] * sign;
        if rabs < KI_FLOAT[idx] {
            return x;
        }
        if idx == 0 {
            loop {
                let xx = -INV_R * (-f32_of(next())).ln_1p();
                let yy = -(-f32_of(next())).ln_1p();
                if yy + yy > xx * xx {
                    return if (rabs >> 8) & 1 == 1 { -(R + xx) } else { R + xx };
                }
            }
        } else if (((FI_FLOAT[idx - 1] - FI_FLOAT[idx]) * f32_of(next()) + FI_FLOAT[idx]) as f64) < (-0.5 * x as f64 * x as f64).exp() {
            // as in C: exp(-0.5 * x * x) is computed and compared in double
            return x;
        }
    }
}

