mod exp;
mod log;
mod trig;

use fearless_simd::{Bytes, Simd, SimdBase, SimdFloat, SimdMask, f32x8, mask32x8, u32x8};

pub(crate) use exp::{f32_exp_s, f32_powf_s, f32_powi_slow_s};
pub(crate) use log::{f32_log10_s, f32_logn_s};
pub(crate) use trig::{f32_cos_s, f32_cot_s, f32_sin_s, f32_tan_s};

#[inline(always)]
pub(crate) fn f32_pos_rem_fast_s<S: Simd>(x: f32x8<S>, y: f32x8<S>) -> f32x8<S> {
    let abs_y = y.abs();
    let k = (x / y).floor();
    let r = y.mul_add(-k, x);
    f32_masked_add_s(r.simd_lt(0.0), r, abs_y)
}

#[inline(always)]
fn f32_masked_add_s<S: Simd>(m: mask32x8<S>, x: f32x8<S>, a: f32x8<S>) -> f32x8<S> {
    let a_bits: u32x8<S> = a.bitcast();
    let m_bits: u32x8<S> = m.to_vector().bitcast();
    let a_m: f32x8<S> = (a_bits & m_bits).bitcast();
    x + a_m
}
