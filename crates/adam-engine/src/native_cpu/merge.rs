//! `k_merge`: the Merge node's modes.
use super::px::*;
use super::Cx;
use crate::Job;

fn std_screen_m(a: f32, b: f32) -> f32 {
    if (0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b) {
        a + b - a * b
    } else {
        a.max(b)
    }
}

/// `std_merge`: mode `op` for one channel (A, B) with the alphas (a, b).
#[allow(non_snake_case)]
pub(super) fn std_merge(op: u32, A: f32, B: f32, a: f32, b: f32) -> f32 {
    match op {
        0 => A + B * (1.0 - a),
        1 => A + B,
        2 => {
            if A < 0.0 && B < 0.0 {
                A
            } else {
                A * B
            }
        }
        3 => std_screen_m(A, B),
        4 => {
            if B > 0.0 {
                A / B
            } else {
                A
            }
        }
        5 => A - B,
        7 => A * b + B * (1.0 - a),
        8 => (A + B) * 0.5,
        9 => {
            if A <= 0.0 {
                0.0
            } else {
                (1.0 - (1.0 - B.max(0.0)) / A).max(0.0)
            }
        }
        10 => {
            let x = clampf(A, 0.0, 1.0);
            if x >= 1.0 {
                1.0
            } else {
                (clampf(B, 0.0, 1.0) / (1.0 - x)).min(1.0)
            }
        }
        11 => {
            if a > b {
                A
            } else if b > 0.0 {
                A + B * (1.0 - a / b)
            } else {
                A + B
            }
        }
        12 => A,
        13 => (A - B).abs(),
        14 => {
            if a + b < 1.0 {
                A + B
            } else if b > 0.0 {
                A + B * (1.0 - a) / b
            } else {
                A
            }
        }
        15 => {
            if A < 0.0 || B < 0.0 {
                A + B
            } else {
                A + B - 2.0 * A * B
            }
        }
        16 => B - A,
        17 => {
            if A > 0.0 && B > 0.0 {
                2.0 * A * B / (A + B)
            } else {
                0.0
            }
        }
        18 => {
            let (x, y) = (A.max(0.0), B.max(0.0));
            if x < 0.5 {
                2.0 * x * y
            } else {
                std_screen_m(clampf(2.0 * x - 1.0, 0.0, 1.0), y.min(1.0))
            }
        }
        19 => (A * A + B * B).sqrt(),
        20 => A * b,
        21 => B * a,
        22 => A * a + B * (1.0 - a),
        23 => A.max(B),
        24 => A.min(B),
        25 => A * (1.0 - b),
        26 => {
            let (x, y) = (A.max(0.0), B.max(0.0));
            if y < 0.5 {
                2.0 * x * y
            } else {
                std_screen_m(x.min(1.0), clampf(2.0 * y - 1.0, 0.0, 1.0))
            }
        }
        27 => {
            let (x, y) = (A.max(0.0), B.max(0.0));
            if x * y < 1.0 {
                y * (2.0 * x + y * (1.0 - x * y))
            } else {
                2.0 * x * y
            }
        }
        28 => B * (1.0 - a),
        29 => A * (1.0 - b) + B,
        30 => A * (1.0 - b) + B * (1.0 - a),
        _ => A + B * (1.0 - a),
    }
}

/// `k_merge`: A (a[4]) onto B (b[4]) by mode p[0], mix p[1], mask a[0] (inverted by p[2]).
pub(super) fn merge_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let (at, bt, mt) = (cx.tile(j.a[4]), cx.tile(j.b[4]), cx.tile(j.a[0]));
    let op = j.p[0] as u32;
    let mix_ = clampf(j.p[1], 0.0, 1.0);
    per_pixel(out, |x, y| {
        let a = load_or(at, x, y, [0.0; 4]);
        let b = load_or(bt, x, y, [0.0; 4]);
        let mut r: V4 = if op == 6 { [b[0], b[1], b[2], a[3]] } else { std::array::from_fn(|c| std_merge(op, a[c], b[c], a[3], b[3])) };
        if op == 22 {
            r[3] = a[3] + b[3] * (1.0 - a[3]);
        }
        let m = mix_ * mask_at(mt, x, y, j.p[2]);
        std::array::from_fn(|c| b[c] + (r[c] - b[c]) * m)
    });
}
