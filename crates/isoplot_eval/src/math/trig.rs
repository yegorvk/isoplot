use fearless_simd::{Bytes, Select, Simd, SimdBase, SimdFloat, f32x8, i32x8, u32x8};
use std::f32::consts::{FRAC_1_PI, FRAC_2_PI, FRAC_PI_2, PI};

#[inline(always)]
pub(crate) fn f32_sin_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    let k = (x * FRAC_1_PI).round();

    let y = k.mul_add(-PI, x);
    let r = f32_k_sin_s(y);

    let k_i: i32x8<S> = k.to_int();
    let k_u: u32x8<S> = k_i.bitcast();

    let flip_sign = (k_u & 1) << 31;

    let r_bits: u32x8<S> = r.bitcast();
    (r_bits ^ flip_sign).bitcast()
}

#[inline(always)]
pub(crate) fn f32_cos_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    let k = (x * FRAC_1_PI).round();

    let y = k.mul_add(-PI, x);
    let r = f32_k_cos_s(y);

    let k_i: i32x8<S> = k.to_int();
    let k_u: u32x8<S> = k_i.bitcast();

    let flip_sign = (k_u & 1) << 31;

    let r_bits: u32x8<S> = r.bitcast();
    (r_bits ^ flip_sign).bitcast()
}

#[inline(always)]
pub(crate) fn f32_tan_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    let k = (x * FRAC_2_PI).round();

    let y = k.mul_add(-FRAC_PI_2, x);
    let tan_y = f32_k_tan_s(y);

    let k_i: i32x8<S> = k.to_int();
    let k_even = (k_i & 1).simd_eq(0);

    k_even.select(tan_y, -1.0 / tan_y)
}

#[inline(always)]
pub(crate) fn f32_cot_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    let k = (x * FRAC_2_PI).round();

    let y = k.mul_add(-FRAC_PI_2, x);
    let tan_y = f32_k_tan_s(y);

    let k_i: i32x8<S> = k.to_int();
    let k_even = (k_i & 1).simd_eq(0);

    k_even.select(1.0 / tan_y, -tan_y)
}

#[inline(always)]
fn f32_k_sin_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    const C_3: f32 = -0.1666665971279144287109375;
    const C_5: f32 = 8.333069272339344024658203125e-3;
    const C_7: f32 = -1.98097797692753374576568603515625e-4;
    const C_9: f32 = 2.6061097742058336734771728515625e-6;

    let x2 = x * x;
    let x4 = x2 * x2;
    let x3 = x2 * x;

    let p_35 = x2.mul_add(C_5, C_3);
    let p_79 = x2.mul_add(C_9, C_7);
    let p = x4.mul_add(p_79, p_35);

    x3.mul_add(p, x)
}

#[inline(always)]
fn f32_k_cos_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    const C_2: f32 = -0.4999993145465850830078125;
    const C_4: f32 = 4.16639707982540130615234375e-2;
    const C_6: f32 = -1.38558051548898220062255859375e-3;
    const C_8: f32 = 2.3191931177279911935329437255859375e-5;

    let x2 = x * x;
    let x4 = x2 * x2;

    let p24 = x2.mul_add(C_4, C_2);
    let p68 = x2.mul_add(C_8, C_6);
    let p = x4.mul_add(p68, p24);

    x2.mul_add(p, 1.0)
}

#[inline(always)]
fn f32_k_tan_s<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    const C_3: f32 = 0.3333315551280975341796875;
    const C_5: f32 = 0.1333882510662078857421875;
    const C_7: f32 = 5.3409568965435028076171875e-2;
    const C_9: f32 = 2.443529665470123291015625e-2;
    const C_11: f32 = 3.1127030961215496063232421875e-3;
    const C_13: f32 = 9.3892104923725128173828125e-3;

    let x2 = x * x;
    let x4 = x2 * x2;
    let x8 = x4 * x4;
    let x3 = x2 * x;

    let p_3_5 = x2.mul_add(C_5, C_3);
    let p_7_9 = x2.mul_add(C_9, C_7);
    let p_11_13 = x2.mul_add(C_13, C_11);

    let p_3_9 = x4.mul_add(p_7_9, p_3_5);
    let p = p_11_13.mul_add(x8, p_3_9);

    x3.mul_add(p, x)
}
