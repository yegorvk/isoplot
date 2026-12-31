use fearless_simd::{
    Bytes, Select, Simd, SimdBase, SimdFloat, SimdInt, SimdMask, f32x8, i32x8, u32x8,
};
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
    let exp_i: i32x8<S> = ((x_bits >> 23) & 0xFF).bitcast();

    let is_subnormal = exp_i.simd_eq(0);

    let is_subnormal_m = is_subnormal.to_vector();
    let exp_i = exp_i + is_subnormal_m * 23;
    let x = x * (1f32.to_bits() as i32 | (is_subnormal_m & 0x4b000000)).bitcast::<f32x8<S>>();
    let x_bits: u32x8<S> = x.bitcast();

    let n = exp_i - 127;
    let n_f: f32x8<S> = n.to_float();

    const MANT_MASK: u32 = 0x007F_FFFF;
    let y: f32x8<S> = ((x_bits & MANT_MASK) | 1f32.to_bits()).bitcast();

    let t = y - 1.0;

    const C_1: f32 = 1.442693233489990234375;
    const C_2: f32 = -0.721160113811492919921875;
    const C_3: f32 = 0.477673470973968505859375;
    const C_4: f32 = -0.339106380939483642578125;
    const C_5: f32 = 0.21531330049037933349609375;
    const C_6: f32 = -9.582044184207916259765625e-2;
    const C_7: f32 = 2.04082019627094268798828125e-2;

    let p_23 = t.mul_add(C_3, C_2);
    let p_45 = t.mul_add(C_5, C_4);
    let p_67 = t.mul_add(C_7, C_6);

    let t2 = t * t;
    let t4 = t2 * t2;

    let p_25 = t2.mul_add(p_45, p_23);
    let p_27 = t4.mul_add(p_67, p_25);
    let p = t.mul_add(p_27, C_1);

    let r = p.mul_add(t, n_f);

    let bad_n = n.simd_eq(-127) | n.simd_eq(128);
    bad_n.select(f32x8::splat(x.simd, f32::NAN), r)
}
