use fearless_simd::{Bytes, Select, Simd, SimdBase, SimdFloat, SimdInt, f32x8, i32x8, u32x8};
use std::f32::consts::{LOG2_10, LOG2_E};

#[inline(always)]
pub(crate) fn f32_log10_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    f32_log2_s(x) * (1.0 / LOG2_10)
}

#[inline(always)]
pub(crate) fn f32_logn_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    f32_log2_s(x) * (1.0 / LOG2_E)
}

#[inline(always)]
pub(crate) fn f32_log2_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    let x_bits: u32x8<S> = x.bitcast();

    let exp_u = (x_bits >> 23) & 0xFF;
    let exp_i: i32x8<S> = exp_u.bitcast();

    let n = exp_i - 127;
    let n_f: f32x8<S> = n.to_float();

    const MANT_MASK: u32 = 0x007F_FFFF;
    let y: f32x8<S> = ((x_bits & MANT_MASK) | 1f32.to_bits()).bitcast();

    let t = y - 1.0;

    const C_1: f32 = 1.44268286228179931640625;
    const C_2: f32 = -0.720425069332122802734375;
    const C_3: f32 = 0.4691680967807769775390625;
    const C_4: f32 = -0.303022801876068115234375;
    const C_5: f32 = 0.14601965248584747314453125;
    const C_6: f32 = -3.4431137144565582275390625e-2;

    let p_12 = t.mul_add(C_2, C_1);
    let p_34 = t.mul_add(C_4, C_3);
    let p_56 = t.mul_add(C_6, C_5);

    let t2 = t * t;
    let t4 = t2 * t2;

    let p_14 = t2.mul_add(p_34, p_12);
    let p = t4.mul_add(p_56, p_14);

    let r = p.mul_add(t, n_f);

    let bad_n = n.simd_eq(-127) | n.simd_eq(128);
    bad_n.select(f32x8::splat(x.simd, f32::NAN), r)
}
