use fearless_simd::{
    Bytes, Select, Simd, SimdBase, SimdFloat, SimdMask, f32x8, i32x8, mask32x8, mask32x16,
};
use std::f32::consts::E;

use super::log::f32_log2_s;

#[inline(always)]
pub(crate) fn f32_powi_slow_s<S: Simd>(mut a: f32x8<S>, n: i32) -> f32x8<S> {
    let mut m = n.abs();
    let mut res = f32x8::splat(a.simd, 1.0);

    while m != 0 {
        let mask = mask32x8::from_vector(i32x8::splat(a.simd, -((m & 1) as i32)));
        res = mask.select(res * a, res);
        a *= a;
        m >>= 1;
    }

    if n < 0 { 1.0 / res } else { res }
}

#[inline(always)]
pub(crate) fn f32_powf_s<S: Simd>(a: f32x8<S>, b: f32x8<S>) -> f32x8<S> {
    f32_exp_2_s(f32_log2_s(a) * b)
}

#[inline(always)]
pub(crate) fn f32_exp_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    f32_exp_2_s(x * E.log2())
}

#[inline(always)]
pub(crate) fn f32_exp_2_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    let mut n = x.round();
    n = n.max(-126.0).min(127.0);

    let y = x - n;

    let n_i: i32x8<S> = n.to_int();
    let p_2_n: f32x8<S> = ((n_i + 127) << 23).bitcast();

    const C_1: f32 = 0.69312417507171630859375;
    const C_2: f32 = 0.2402409613132476806640625;
    const C_3: f32 = 5.5906511843204498291015625e-2;
    const C_4: f32 = 9.5829702913761138916015625e-3;

    let t_12 = y.mul_add(C_2, C_1);
    let t_34 = y.mul_add(C_4, C_3);

    let y2 = y * y;
    let t = y2.mul_add(t_34, t_12);

    let p_y = y.mul_add(t, 1.0);
    p_2_n * p_y
}
