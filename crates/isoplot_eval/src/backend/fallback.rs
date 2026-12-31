use std::{cell::RefCell, iter, marker::PhantomData, mem::MaybeUninit, ops::DerefMut, sync::Arc};

use fearless_simd::{
    Bytes, Level, Select, Simd, SimdBase, SimdFloat, SimdFrom, SimdInt, SimdMask, dispatch, f32x8,
    i32x8, mask32x8, u32x8,
};
use fearless_simd_macros::simd;
use isoplot_tape::{Instr, Schema, Tape, ValueId, ValueType};

use crate::{
    kernel::{Evaluate, Kernel},
    layout::{Layout, LayoutCompatible, WriteLayout},
    math::{
        f32_cos_s, f32_cot_s, f32_exp_s, f32_log10_s, f32_logn_s, f32_pos_rem_fast_s, f32_powf_s,
        f32_powi_slow_s, f32_sin_s, f32_tan_s,
    },
};

#[derive(Copy, Clone)]
#[repr(transparent)]
struct RawValue<const TILE_LEN: usize = 1>([u32; TILE_LEN]);

impl<const TILE_LEN: usize> RawValue<TILE_LEN> {
    const ZERO: Self = Self([0; TILE_LEN]);
}

impl RawValue {
    fn to_i32(self) -> i32 {
        self.0[0] as i32
    }

    fn to_bool(self) -> bool {
        self.0[0] != 0
    }

    fn to_f32(self) -> f32 {
        f32::from_bits(self.0[0])
    }
}

impl RawValue<8> {
    #[inline(always)]
    fn to_u32_s<S: Simd>(self, simd: S) -> u32x8<S> {
        u32x8::simd_from(simd, self.0)
    }

    #[inline(always)]
    fn to_i32_s<S: Simd>(self, simd: S) -> i32x8<S> {
        self.to_u32_s(simd).bitcast()
    }

    #[inline(always)]
    fn to_bool_s<S: Simd>(self, simd: S) -> mask32x8<S> {
        mask32x8::from_vector(self.to_i32_s(simd))
    }

    #[inline(always)]
    fn to_f32_s<S: Simd>(self, simd: S) -> f32x8<S> {
        self.to_u32_s(simd).bitcast()
    }
}

impl<const TILE_LEN: usize> From<u32> for RawValue<TILE_LEN> {
    fn from(value: u32) -> Self {
        Self([value; TILE_LEN])
    }
}

impl<const TILE_LEN: usize> From<i32> for RawValue<TILE_LEN> {
    fn from(value: i32) -> Self {
        Self([value as u32; TILE_LEN])
    }
}

impl<const TILE_LEN: usize> From<[i32; TILE_LEN]> for RawValue<TILE_LEN> {
    fn from(value: [i32; TILE_LEN]) -> Self {
        Self(value.map(|v| v as u32))
    }
}

impl<const TILE_LEN: usize> From<[f32; TILE_LEN]> for RawValue<TILE_LEN> {
    fn from(value: [f32; TILE_LEN]) -> Self {
        Self(value.map(|v| v.to_bits()))
    }
}

impl From<bool> for RawValue {
    fn from(value: bool) -> Self {
        Self([value as u32; 1])
    }
}

impl<const TILE_LEN: usize> From<f32> for RawValue<TILE_LEN> {
    fn from(value: f32) -> Self {
        Self([value.to_bits(); TILE_LEN])
    }
}

impl<S: Simd> From<i32x8<S>> for RawValue<8> {
    #[inline(always)]
    fn from(value: i32x8<S>) -> Self {
        Self(value.bitcast::<u32x8<S>>().to_array())
    }
}

impl<S: Simd> From<mask32x8<S>> for RawValue<8> {
    #[inline(always)]
    fn from(value: mask32x8<S>) -> Self {
        Self(value.to_vector().bitcast::<u32x8<S>>().to_array())
    }
}

impl<S: Simd> From<f32x8<S>> for RawValue<8> {
    #[inline(always)]
    fn from(value: f32x8<S>) -> Self {
        Self(value.bitcast::<u32x8<S>>().to_array())
    }
}

pub struct Fallback<I: Layout<TILE_LEN>, R: Layout<TILE_LEN>, const TILE_LEN: usize = 1> {
    tape: Arc<Tape<I::Schema, R::Schema>>,
    _marker: PhantomData<fn(I) -> R>,
}

impl<const TILE_LEN: usize, I: Layout<TILE_LEN>, R: Layout<TILE_LEN>> Clone
    for Fallback<I, R, TILE_LEN>
{
    fn clone(&self) -> Self {
        Self {
            tape: Arc::clone(&self.tape),
            _marker: PhantomData,
        }
    }
}

impl<const TILE_LEN: usize, I: Layout<TILE_LEN>, R: Layout<TILE_LEN>> Fallback<I, R, TILE_LEN> {
    pub fn new(tape: &Tape<I::Schema, R::Schema>) -> Self {
        Self {
            tape: Arc::new(tape.clone()),
            _marker: PhantomData,
        }
    }
}

impl<const TILE_LEN: usize, I, R> Kernel<I, R, TILE_LEN> for Fallback<I, R, TILE_LEN>
where
    I: Layout<TILE_LEN>,
    R: Layout<TILE_LEN>,
    Evaluator<I, R, TILE_LEN>: Evaluate<I, R, TILE_LEN>,
{
    type Evaluator<'a>
        = Evaluator<I, R, TILE_LEN>
    where
        Self: 'a;

    fn evaluator(&self) -> Self::Evaluator<'_> {
        Evaluator {
            buf: vec![RawValue::ZERO; self.tape.instrs().len()].into(),
            tape: Arc::clone(&self.tape),
            _marker: PhantomData,
        }
    }
}

pub struct Evaluator<I: Layout<TILE_LEN>, R: Layout<TILE_LEN>, const TILE_LEN: usize = 1> {
    tape: Arc<Tape<I::Schema, R::Schema>>,
    buf: RefCell<Vec<RawValue<TILE_LEN>>>,
    _marker: PhantomData<fn(I) -> R>,
}

unsafe impl<I: Layout, R: Layout> Evaluate<I, R> for Evaluator<I, R> {
    #[inline]
    fn evaluate<T, B>(&self, params: T) -> B
    where
        T: LayoutCompatible<I>,
        B: LayoutCompatible<R>,
    {
        let params = params.cast();
        let mut buf = self.buf.borrow_mut();

        for (i, instr) in self.tape.instrs().iter().enumerate() {
            let v_i32 = |id: ValueId<i32>| buf[id.index()].to_i32();
            let v_bool = |id: ValueId<bool>| buf[id.index()].to_bool();
            let v_f32 = |id: ValueId<f32>| buf[id.index()].to_f32();

            buf[i] = match *instr {
                Instr::I32Const(value) => value.unwrap_inline().into(),
                Instr::BoolConst(value) => value.unwrap_inline().into(),
                Instr::F32Const(value) => value.unwrap_inline().into(),

                Instr::I32Copy(src) => buf[src.index()],
                Instr::BoolCopy(src) => buf[src.index()],
                Instr::F32Copy(src) => buf[src.index()],

                Instr::I32Param(index) => params.get_i32(index.0 as usize)[0].into(),
                Instr::BoolParam(_) => unreachable!(),
                Instr::F32Param(index) => params.get_f32(index.0 as usize)[0].into(),

                Instr::I32Add(lhs, rhs) => (v_i32(lhs).wrapping_add(v_i32(rhs))).into(),
                Instr::I32Sub(lhs, rhs) => (v_i32(lhs).wrapping_sub(v_i32(rhs))).into(),
                Instr::I32Mul(lhs, rhs) => (v_i32(lhs).wrapping_mul(v_i32(rhs))).into(),

                Instr::I32Eq(lhs, rhs) => (v_i32(lhs) == v_i32(rhs)).into(),
                Instr::I32Ne(lhs, rhs) => (v_i32(lhs) != v_i32(rhs)).into(),
                Instr::I32Lt(lhs, rhs) => (v_i32(lhs) < v_i32(rhs)).into(),
                Instr::I32Le(lhs, rhs) => (v_i32(lhs) <= v_i32(rhs)).into(),
                Instr::I32Gt(lhs, rhs) => (v_i32(lhs) > v_i32(rhs)).into(),
                Instr::I32Ge(lhs, rhs) => (v_i32(lhs) >= v_i32(rhs)).into(),

                Instr::Not(src) => (!v_bool(src)).into(),
                Instr::And(lhs, rhs) => (v_bool(lhs) & v_bool(rhs)).into(),
                Instr::Or(lhs, rhs) => (v_bool(lhs) | v_bool(rhs)).into(),
                Instr::Xor(lhs, rhs) => (v_bool(lhs) ^ v_bool(rhs)).into(),

                Instr::I32FromBool(src) => (v_bool(src) as i32).into(),
                Instr::F32FromI32(src) => (v_i32(src) as f32).into(),
                Instr::F32FromBool(src) => (v_bool(src) as i32 as f32).into(),

                Instr::F32Neg(src) => (-v_f32(src)).into(),
                Instr::F32Abs(src) => (v_f32(src).abs()).into(),
                Instr::F32Sign(src) => (1.0f32.copysign(v_f32(src))).into(),
                Instr::F32Floor(src) => (v_f32(src).floor()).into(),
                Instr::F32Add(lhs, rhs) => (v_f32(lhs).algebraic_add(v_f32(rhs))).into(),
                Instr::F32Sub(lhs, rhs) => (v_f32(lhs).algebraic_sub(v_f32(rhs))).into(),
                Instr::F32Mul(lhs, rhs) => (v_f32(lhs).algebraic_mul(v_f32(rhs))).into(),
                Instr::F32Div(lhs, rhs) => (v_f32(lhs).algebraic_div(v_f32(rhs))).into(),
                Instr::F32PosMod(lhs, rhs) => (v_f32(lhs).rem_euclid(v_f32(rhs))).into(),
                Instr::F32Min(lhs, rhs) => (v_f32(lhs).min(v_f32(rhs))).into(),
                Instr::F32Max(lhs, rhs) => (v_f32(lhs).max(v_f32(rhs))).into(),
                Instr::F32Powf(lhs, rhs) => (v_f32(lhs).powf(v_f32(rhs))).into(),
                Instr::F32Powi(lhs, rhs) => (v_f32(lhs).powi(v_i32(rhs))).into(),

                Instr::F32Exp(src) => (v_f32(src).exp()).into(),
                Instr::F32Ln(src) => (v_f32(src).ln()).into(),
                Instr::F32Lg(src) => (v_f32(src).log10()).into(),
                Instr::F32Sin(src) => (v_f32(src).sin()).into(),
                Instr::F32Cos(src) => (v_f32(src).cos()).into(),
                Instr::F32Tan(src) => (v_f32(src).tan()).into(),
                Instr::F32Cot(src) => (v_f32(src).tan().recip()).into(),

                Instr::F32Eq(lhs, rhs) => (v_f32(lhs) == v_f32(rhs)).into(),
                Instr::F32Ne(lhs, rhs) => (v_f32(lhs) != v_f32(rhs)).into(),
                Instr::F32Lt(lhs, rhs) => (v_f32(lhs) < v_f32(rhs)).into(),
                Instr::F32Le(lhs, rhs) => (v_f32(lhs) <= v_f32(rhs)).into(),
                Instr::F32Gt(lhs, rhs) => (v_f32(lhs) > v_f32(rhs)).into(),
                Instr::F32Ge(lhs, rhs) => (v_f32(lhs) >= v_f32(rhs)).into(),

                Instr::I32Sel(cond, v_true, v_false) => {
                    buf[if v_bool(cond) { v_true } else { v_false }.index()]
                }
                Instr::F32Sel(cond, v_true, v_false) => {
                    buf[if v_bool(cond) { v_true } else { v_false }.index()]
                }

                Instr::F32IsPoison(value) => (!buf[value.index()].to_f32().is_finite()).into(),
            };
        }

        let raw_results = &buf[buf.len() - R::NUM_FIELDS..];
        let mut result: MaybeUninit<R> = MaybeUninit::uninit();

        for (i, (value, ty)) in iter::zip(raw_results.iter(), <R::Schema>::field_tys()).enumerate()
        {
            match ty {
                ValueType::I32 => result.write_i32(i, [value.to_i32()]),
                ValueType::Bool => panic!("boolean results are not supported"),
                ValueType::F32 => result.write_f32(i, [value.to_f32()]),
            }
        }

        B::cast_from(unsafe { result.assume_init() })
    }
}

unsafe impl<I: Layout<8>, R: Layout<8>> Evaluate<I, R, 8> for Evaluator<I, R, 8> {
    #[inline]
    fn evaluate<T, B>(&self, params: T) -> B
    where
        T: LayoutCompatible<I, 8>,
        B: LayoutCompatible<R, 8>,
    {
        let params = params.cast();
        let mut buf = self.buf.borrow_mut();

        #[simd]
        fn process<S: Simd, I: Layout<8>>(
            simd: S,
            instrs: &[Instr],
            params: I,
            buf: &mut [RawValue<8>],
        ) {
            for (i, instr) in instrs.iter().enumerate() {
                let v_i32 = |id: ValueId<i32>| buf[id.index()].to_i32_s(simd);
                let v_bool = |id: ValueId<bool>| buf[id.index()].to_bool_s(simd);
                let v_f32 = |id: ValueId<f32>| buf[id.index()].to_f32_s(simd);

                buf[i] = match *instr {
                    Instr::I32Const(value) => value.unwrap_inline().into(),
                    Instr::BoolConst(value) => {
                        0u32.wrapping_sub(value.unwrap_inline() as u32).into()
                    }
                    Instr::F32Const(value) => value.unwrap_inline().into(),

                    Instr::I32Copy(src) => buf[src.index()],
                    Instr::BoolCopy(src) => buf[src.index()],
                    Instr::F32Copy(src) => buf[src.index()],

                    Instr::I32Param(index) => params.get_i32(index.0 as usize).into(),
                    Instr::BoolParam(_) => unreachable!(),
                    Instr::F32Param(index) => params.get_f32(index.0 as usize).into(),

                    Instr::I32Add(lhs, rhs) => (v_i32(lhs) + v_i32(rhs)).into(),
                    Instr::I32Sub(lhs, rhs) => (v_i32(lhs) - v_i32(rhs)).into(),
                    Instr::I32Mul(lhs, rhs) => (v_i32(lhs) * v_i32(rhs)).into(),

                    Instr::I32Eq(lhs, rhs) => v_i32(lhs).simd_eq(v_i32(rhs)).into(),
                    Instr::I32Ne(lhs, rhs) => v_i32(lhs).simd_ne(v_i32(rhs)).into(),
                    Instr::I32Lt(lhs, rhs) => v_i32(lhs).simd_lt(v_i32(rhs)).into(),
                    Instr::I32Le(lhs, rhs) => v_i32(lhs).simd_le(v_i32(rhs)).into(),
                    Instr::I32Gt(lhs, rhs) => v_i32(lhs).simd_gt(v_i32(rhs)).into(),
                    Instr::I32Ge(lhs, rhs) => v_i32(lhs).simd_ge(v_i32(rhs)).into(),

                    Instr::Not(src) => (!v_bool(src)).into(),
                    Instr::And(lhs, rhs) => (v_bool(lhs) & v_bool(rhs)).into(),
                    Instr::Or(lhs, rhs) => (v_bool(lhs) | v_bool(rhs)).into(),
                    Instr::Xor(lhs, rhs) => (v_bool(lhs) ^ v_bool(rhs)).into(),

                    Instr::I32FromBool(src) => (v_bool(src).to_vector() & 1).into(),
                    Instr::F32FromI32(src) => v_i32(src).to_float::<f32x8<S>>().into(),
                    Instr::F32FromBool(src) => {
                        v_bool(src).to_vector().to_float::<f32x8<S>>().into()
                    }

                    Instr::F32Neg(src) => (-v_f32(src)).into(),
                    Instr::F32Abs(src) => (v_f32(src).abs()).into(),
                    Instr::F32Sign(src) => f32x8::splat(simd, 1.0).copysign(v_f32(src)).into(),
                    Instr::F32Floor(src) => (v_f32(src).floor()).into(),
                    Instr::F32Add(lhs, rhs) => (v_f32(lhs) + v_f32(rhs)).into(),
                    Instr::F32Sub(lhs, rhs) => (v_f32(lhs) - v_f32(rhs)).into(),
                    Instr::F32Mul(lhs, rhs) => (v_f32(lhs) * v_f32(rhs)).into(),
                    Instr::F32Div(lhs, rhs) => (v_f32(lhs) / v_f32(rhs)).into(),
                    Instr::F32PosMod(lhs, rhs) => f32_pos_rem_fast_s(v_f32(lhs), v_f32(rhs)).into(),
                    Instr::F32Min(lhs, rhs) => (v_f32(lhs).min(v_f32(rhs))).into(),
                    Instr::F32Max(lhs, rhs) => (v_f32(lhs).max(v_f32(rhs))).into(),
                    Instr::F32Powf(lhs, rhs) => f32_powf_s(v_f32(lhs), v_f32(rhs)).into(),
                    Instr::F32Powi(lhs, rhs) => {
                        f32_powi_slow_s(v_f32(lhs), buf[rhs.index()].0[0] as i32).into()
                    }
                    Instr::F32Exp(src) => f32_exp_s(v_f32(src)).into(),
                    Instr::F32Ln(src) => f32_logn_s(v_f32(src)).into(),
                    Instr::F32Lg(src) => f32_log10_s(v_f32(src)).into(),
                    Instr::F32Sin(src) => f32_sin_s(v_f32(src)).into(),
                    Instr::F32Cos(src) => f32_cos_s(v_f32(src)).into(),
                    Instr::F32Tan(src) => f32_tan_s(v_f32(src)).into(),
                    Instr::F32Cot(src) => f32_cot_s(v_f32(src)).into(),

                    Instr::F32Eq(lhs, rhs) => v_f32(lhs).simd_eq(v_f32(rhs)).into(),
                    Instr::F32Ne(lhs, rhs) => v_f32(lhs).simd_ne(v_f32(rhs)).into(),
                    Instr::F32Lt(lhs, rhs) => v_f32(lhs).simd_lt(v_f32(rhs)).into(),
                    Instr::F32Le(lhs, rhs) => v_f32(lhs).simd_le(v_f32(rhs)).into(),
                    Instr::F32Gt(lhs, rhs) => v_f32(lhs).simd_gt(v_f32(rhs)).into(),
                    Instr::F32Ge(lhs, rhs) => v_f32(lhs).simd_ge(v_f32(rhs)).into(),

                    Instr::I32Sel(c, v_t, v_f) => v_bool(c).select(v_i32(v_t), v_i32(v_f)).into(),
                    Instr::F32Sel(c, v_t, v_f) => v_bool(c).select(v_f32(v_t), v_f32(v_f)).into(),

                    Instr::F32IsPoison(value) => {
                        const MASK: u32 = 0xFFu32 << 23;
                        let bits = buf[value.index()].to_u32_s(simd);
                        (bits & MASK).simd_eq(MASK).into()
                    }
                };
            }
        }

        dispatch!(Level::new(), simd => process(simd, self.tape.instrs(), params, buf.deref_mut()));

        let raw_results = &buf[buf.len() - R::NUM_FIELDS..];
        let mut result: MaybeUninit<R> = MaybeUninit::uninit();

        for (i, (value, ty)) in iter::zip(raw_results.iter(), <R::Schema>::field_tys()).enumerate()
        {
            match ty {
                ValueType::I32 => result.write_i32(i, value.0.map(|v| v as i32)),
                ValueType::Bool => panic!("boolean results are not supported"),
                ValueType::F32 => result.write_f32(i, value.0.map(|v| f32::from_bits(v))),
            }
        }

        B::cast_from(unsafe { result.assume_init() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use isoplot_tape::{DynTape, Slot, ValueType};

    #[test]
    fn f32_ops() {
        let mut b = DynTape::builder(vec![ValueType::F32, ValueType::F32]);
        let x = b.f32_param(0);
        let y = b.f32_param(1);
        let sum = b.f32_add(x, y);
        let prod = b.f32_mul(sum, x);
        let diff = b.f32_sub(prod, y);
        let quot = b.f32_div(diff, y);
        let neg = b.f32_neg(quot);
        let abs = b.f32_abs(neg);
        let abs = b.f32_copy(abs);
        let min = b.f32_min(abs, x);
        let max = b.f32_max(min, y);
        let c = b.f32_const(0.5);
        b.f32_add(max, c);
        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let (x, y) = (1.75f32, -0.5f32);
        let expected = (-((x + y) * x - y) / y).abs().min(x).max(y) + 0.5;
        assert_eq!(
            Fallback::<[f32; 2], f32>::new(&tape)
                .evaluator()
                .evaluate::<_, f32>([x, y]),
            expected
        );
    }

    #[test]
    fn f32_fn_calls() {
        let mut b = DynTape::builder(vec![ValueType::F32, ValueType::F32]);
        let x = b.f32_param(0);
        let y = b.f32_param(1);
        let sin = b.f32_sin(x);
        let cos = b.f32_cos(y);
        let tan = b.f32_tan(x);
        let cot = b.f32_cot(y);
        let exp = b.f32_exp(x);
        let ln = b.f32_ln(y);
        let lg = b.f32_lg(x);
        let pow = b.f32_powf(x, y);

        let mut acc = sin;
        for v in [cos, tan, cot, exp, ln, lg, pow] {
            acc = b.f32_add(acc, v);
        }

        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let (x, y) = (0.7f32, 1.3f32);
        let expected = x.sin()
            + y.cos()
            + x.tan()
            + y.tan().recip()
            + x.exp()
            + y.ln()
            + x.log10()
            + x.powf(y);

        assert_eq!(
            Fallback::<[f32; 2], f32>::new(&tape)
                .evaluator()
                .evaluate::<_, f32>([x, y]),
            expected
        );
    }

    #[test]
    fn i32_ops() {
        let mut b = DynTape::builder(vec![ValueType::F32]);
        let x = b.f32_param(0);
        let three = b.i32_const(3);
        let two = b.i32_const(2);
        let five = b.i32_add(three, two);
        let diff = b.i32_sub(five, two);
        let six = b.i32_mul(diff, two);
        let sixf = b.f32_from_i32(six);
        let cube = b.f32_powi(x, diff);
        b.f32_add(sixf, cube);

        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let x = 1.5f32;
        assert_eq!(
            Fallback::<f32, f32>::new(&tape)
                .evaluator()
                .evaluate::<_, f32>(x),
            6.0 + x.powi(3)
        );
    }

    #[test]
    fn f32_div() {
        let mut b = DynTape::builder(vec![ValueType::F32, ValueType::F32]);
        let x = b.f32_param(0);
        let y = b.f32_param(1);
        b.f32_div(x, y);

        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let kernel = Fallback::<[f32; 2], f32>::new(&tape);
        let evaluator = kernel.evaluator();

        assert_eq!(evaluator.evaluate::<_, f32>([3.0, -2.0]), -1.5);
        assert_eq!(evaluator.evaluate::<_, f32>([1.0, 0.0]), f32::INFINITY);
        assert_eq!(evaluator.evaluate::<_, f32>([1.0, -0.0]), -f32::INFINITY);
    }

    #[test]
    fn f32_sign() {
        let mut b = DynTape::builder(vec![ValueType::F32]);
        let x = b.f32_param(0);
        b.f32_sign(x);

        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let kernel = Fallback::<f32, f32>::new(&tape);
        let evaluator = kernel.evaluator();

        assert_eq!(evaluator.evaluate::<_, f32>(-3.5), -1.0);
        assert_eq!(evaluator.evaluate::<_, f32>(2.0), 1.0);
        assert_eq!(evaluator.evaluate::<_, f32>(0.0), 1.0);
        assert_eq!(evaluator.evaluate::<_, f32>(-0.0), -1.0);
    }

    #[test]
    fn f32_select() {
        // f = if 0 < x && x < y { x } else { y }
        let mut b = DynTape::builder(vec![ValueType::F32, ValueType::F32]);
        let x = b.f32_param(0);
        let y = b.f32_param(1);
        let zero = b.f32_const(0.0);
        let lt = b.f32_lt(x, y);
        let pos = b.f32_gt(x, zero);
        let both = b.and(lt, pos);
        b.f32_sel(both, x, y);

        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let kernel = Fallback::<[f32; 2], f32>::new(&tape);
        let evaluator = kernel.evaluator();

        assert_eq!(evaluator.evaluate::<_, f32>([1.0, 2.0]), 1.0);
        assert_eq!(evaluator.evaluate::<_, f32>([-1.0, 2.0]), 2.0);
        assert_eq!(evaluator.evaluate::<_, f32>([3.0, 2.0]), 2.0);
    }

    #[test]
    fn bool_i32_ops() {
        let mut b = DynTape::builder(vec![ValueType::F32]);
        let x = b.f32_param(0);
        let two = b.i32_const(2);
        let three = b.i32_const(3);
        let lt = b.i32_lt(two, three); // true
        let ge = b.i32_ge(two, three); // false
        let yes = b.bool_const(true);
        let xor = b.xor(lt, yes); // false
        let any = b.or(xor, ge); // false
        let not = b.not(any); // true
        let sel = b.i32_sel(not, two, three); // 2
        let bump = b.i32_from_bool(lt); // 1
        let sum = b.i32_add(sel, bump); // 3
        let sum = b.f32_from_i32(sum);
        let one = b.f32_from_bool(not); // 1.0
        let sum = b.f32_add(sum, one); // 4.0
        b.f32_add(sum, x);

        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();
        assert_eq!(
            Fallback::<f32, f32>::new(&tape)
                .evaluator()
                .evaluate::<_, f32>(0.5),
            4.5
        );
    }

    #[test]
    fn multi_results() {
        let mut b = DynTape::builder(vec![ValueType::F32, ValueType::F32]);
        let x = b.f32_param(0);
        let y = b.f32_param(1);
        b.f32_add(x, y);
        b.f32_mul(x, y);
        b.f32_sub(x, y);

        let tape: Tape<_, [Slot<f32>; 3]> = Tape::new(b.build().unwrap()).unwrap();

        let (x, y) = (1.5f32, 2.25f32);
        assert_eq!(
            Fallback::<[f32; 2], [f32; 3]>::new(&tape)
                .evaluator()
                .evaluate::<_, [f32; 3]>([x, y]),
            [x + y, x * y, x - y]
        );
    }
}
