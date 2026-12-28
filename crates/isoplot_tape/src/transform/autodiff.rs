use std::{array, fmt::Debug};

use crate::{
    Instr, NewValueId, Schema, Slot, Tape, TapeBuilder, ValueId, ValueType, schema::MetaSchema,
    tape::DynTape,
};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Dual<S, const N: usize> {
    /// The real (0th order) component
    pub value: S,
    /// The 1st-order derivative component
    pub der: [S; N],
}

impl<const N: usize, S: Schema> crate::schema::Sealed for Dual<S, N> {}

unsafe impl<S: Schema, const N: usize> Schema for Dual<S, N> {
    const NUM_FIELDS: usize = (N + 1) * S::NUM_FIELDS;

    fn field_ty(index: usize) -> ValueType {
        if index < S::NUM_FIELDS {
            S::field_ty(index)
        } else {
            <[S; N]>::field_ty(index - S::NUM_FIELDS)
        }
    }
}

impl<const N: usize, S: MetaSchema> MetaSchema for Dual<S, N> {
    type With<I32, Bool, F32> = Dual<S::With<I32, Bool, F32>, N>;
}

impl<const N: usize> Tape<[Slot<f32>; N], Slot<f32>> {
    pub fn lower_autodiff(&self) -> Tape<[Slot<f32>; N], Dual<Slot<f32>, N>> {
        Tape::new(Translator::<N>::new(self.as_raw()).translate()).unwrap()
    }
}

#[derive(Copy, Clone, Debug)]
struct NewDualId<const N: usize> {
    value: NewValueId<f32>,
    der: [NewValueId<f32>; N],
}

impl<const N: usize> NewDualId<N> {
    fn new(value: NewValueId<f32>, der: [NewValueId<f32>; N]) -> Self {
        Self { value, der }
    }

    fn from_fn<F>(value: NewValueId<f32>, mut f: F) -> Self
    where
        F: FnMut(usize) -> NewValueId<f32>,
    {
        Self {
            value,
            der: array::from_fn(|i| f(i)),
        }
    }

    fn parts(self) -> (NewValueId<f32>, [NewValueId<f32>; N]) {
        (self.value, self.der)
    }
}

#[derive(Copy, Clone, Debug)]
enum ValueSlot<const N: usize> {
    I32(NewValueId<i32>),
    Bool(NewValueId<bool>),
    F32(NewDualId<N>),
}

impl<const N: usize> ValueSlot<N> {
    fn unwrap_i32(self) -> NewValueId<i32> {
        match self {
            Self::I32(value) => value,
            _ => panic!("not an i32 value"),
        }
    }

    fn unwrap_bool(self) -> NewValueId<bool> {
        match self {
            Self::Bool(value) => value,
            _ => panic!("not a bool value"),
        }
    }

    fn unwrap_f32(self) -> NewDualId<N> {
        match self {
            Self::F32(value) => value,
            _ => panic!("not an f32 value"),
        }
    }
}

impl<const N: usize> From<NewValueId<i32>> for ValueSlot<N> {
    fn from(value: NewValueId<i32>) -> Self {
        Self::I32(value)
    }
}

impl<const N: usize> From<NewValueId<bool>> for ValueSlot<N> {
    fn from(value: NewValueId<bool>) -> Self {
        Self::Bool(value)
    }
}

impl<const N: usize> From<NewDualId<N>> for ValueSlot<N> {
    fn from(value: NewDualId<N>) -> Self {
        Self::F32(value)
    }
}

struct Translator<'a, const N: usize> {
    source: &'a DynTape,
    b: TapeBuilder,
    slots: Vec<ValueSlot<N>>,
}

impl<'a, const N: usize> Translator<'a, N> {
    fn new(source: &'a DynTape) -> Self {
        Self {
            source,
            b: DynTape::builder(source.params().to_owned()),
            slots: vec![],
        }
    }

    fn translate(mut self) -> DynTape {
        for instr in self.source.instrs() {
            let slot = self.translate_instr(*instr);
            self.slots.push(slot);
        }

        let ValueSlot::F32(result) = self.slots.last().unwrap() else {
            unreachable!()
        };

        self.b.f32_copy(result.value);
        for c in result.der {
            self.b.f32_copy(c);
        }

        self.b.build().unwrap()
    }

    fn translate_instr(&mut self, instr: Instr) -> ValueSlot<N> {
        match instr {
            // Constants
            Instr::I32Const(value) => self.b.i32_const(value).into(),
            Instr::BoolConst(value) => self.b.bool_const(value).into(),
            Instr::F32Const(value) => {
                NewDualId::new(self.b.f32_const(value), [self.b.f32_const(0.0); N]).into()
            }

            // Params
            Instr::I32Param(index) => self.b.i32_param(index).into(),
            Instr::BoolParam(index) => self.b.bool_param(index).into(),
            Instr::F32Param(index) => {
                let c_0 = self.b.f32_const(0.0);
                let c_1 = self.b.f32_const(1.0);
                NewDualId::from_fn(self.b.f32_param(index), |i| {
                    if i == index.as_usize() { c_1 } else { c_0 }
                })
                .into()
            }

            // Copies
            Instr::I32Copy(value) => self.v_i32(value).into(),
            Instr::BoolCopy(value) => self.v_bool(value).into(),
            Instr::F32Copy(value) => self.v_f32(value).into(),

            // `i32` binary math operations
            Instr::I32Add(lhs, rhs) => self.b.i32_add(self.v_i32(lhs), self.v_i32(rhs)).into(),
            Instr::I32Sub(lhs, rhs) => self.b.i32_sub(self.v_i32(lhs), self.v_i32(rhs)).into(),
            Instr::I32Mul(lhs, rhs) => self.b.i32_mul(self.v_i32(lhs), self.v_i32(rhs)).into(),

            // `i32` comparison operations
            Instr::I32Eq(lhs, rhs) => self.b.i32_eq(self.v_i32(lhs), self.v_i32(rhs)).into(),
            Instr::I32Ne(lhs, rhs) => self.b.i32_ne(self.v_i32(lhs), self.v_i32(rhs)).into(),
            Instr::I32Lt(lhs, rhs) => self.b.i32_lt(self.v_i32(lhs), self.v_i32(rhs)).into(),
            Instr::I32Gt(lhs, rhs) => self.b.i32_gt(self.v_i32(lhs), self.v_i32(rhs)).into(),
            Instr::I32Le(lhs, rhs) => self.b.i32_le(self.v_i32(lhs), self.v_i32(rhs)).into(),
            Instr::I32Ge(lhs, rhs) => self.b.i32_ge(self.v_i32(lhs), self.v_i32(rhs)).into(),

            // `i32` select
            Instr::I32Sel(cond, v_t, v_f) => self
                .b
                .i32_sel(self.v_bool(cond), self.v_i32(v_t), self.v_i32(v_f))
                .into(),

            // Casts
            Instr::I32FromBool(value) => self.b.i32_from_bool(self.v_bool(value)).into(),
            Instr::F32FromI32(value) => NewDualId::new(
                self.b.f32_from_i32(self.v_i32(value)),
                [self.b.f32_const(0.0); N],
            )
            .into(),
            Instr::F32FromBool(value) => NewDualId::new(
                self.b.f32_from_bool(self.v_bool(value)),
                [self.b.f32_const(0.0); N],
            )
            .into(),

            // Logical operations
            Instr::Not(value) => self.b.not(self.v_bool(value)).into(),
            Instr::And(lhs, rhs) => self.b.and(self.v_bool(lhs), self.v_bool(rhs)).into(),
            Instr::Or(lhs, rhs) => self.b.or(self.v_bool(lhs), self.v_bool(rhs)).into(),
            Instr::Xor(lhs, rhs) => self.b.xor(self.v_bool(lhs), self.v_bool(rhs)).into(),

            // `f32` unary operations
            Instr::F32Neg(value) => {
                let (a, b) = self.v_f32(value).parts();
                NewDualId::from_fn(self.b.f32_neg(a), |i| self.b.f32_neg(b[i])).into()
            }
            Instr::F32Abs(value) => {
                let (a, b) = self.v_f32(value).parts();

                let c_0 = self.b.f32_const(0.0);
                let c_1 = self.b.f32_const(1.0);
                let c_neg_1 = self.b.f32_const(-1.0);

                let a_ge_0 = self.b.f32_ge(a, c_0);
                let coef = self.b.f32_sel(a_ge_0, c_1, c_neg_1);

                NewDualId::from_fn(self.b.f32_abs(a), |i| self.b.f32_mul(b[i], coef)).into()
            }
            Instr::F32Sign(value) => NewDualId::new(
                self.b.f32_sign(self.v_f32(value).value),
                [self.b.f32_const(0.0); N],
            )
            .into(),
            Instr::F32Floor(value) => NewDualId::new(
                self.b.f32_floor(self.v_f32(value).value),
                [self.b.f32_const(0.0); N],
            )
            .into(),
            Instr::F32Exp(value) => {
                let (a, b) = self.v_f32(value).parts();
                let exp_a = self.b.f32_exp(a);
                NewDualId::from_fn(exp_a, |i| self.b.f32_mul(exp_a, b[i])).into()
            }
            Instr::F32Ln(value) => {
                let (a, b) = self.v_f32(value).parts();

                let c_1 = self.b.f32_const(1.0);
                let der = self.b.f32_div(c_1, a);

                NewDualId::from_fn(self.b.f32_ln(a), |i| self.b.f32_mul(der, b[i])).into()
            }
            Instr::F32Lg(value) => {
                let (a, b) = self.v_f32(value).parts();

                let c_1 = self.b.f32_const(1.0);
                let c_ln_10 = self.b.f32_const(10f32.ln());

                let a_mul_ln_10 = self.b.f32_mul(a, c_ln_10);
                let der = self.b.f32_div(c_1, a_mul_ln_10);

                NewDualId::from_fn(self.b.f32_lg(a), |i| self.b.f32_mul(der, b[i])).into()
            }
            Instr::F32Sin(value) => {
                let (a, b) = self.v_f32(value).parts();
                let der = self.b.f32_cos(a);
                NewDualId::from_fn(self.b.f32_sin(a), |i| self.b.f32_mul(der, b[i])).into()
            }
            Instr::F32Cos(value) => {
                let (a, b) = self.v_f32(value).parts();

                let sin_a = self.b.f32_sin(a);
                let der = self.b.f32_neg(sin_a);

                NewDualId::from_fn(self.b.f32_cos(a), |i| self.b.f32_mul(der, b[i])).into()
            }
            Instr::F32Tan(value) => {
                let (a, b) = self.v_f32(value).parts();

                let c_1 = self.b.f32_const(1.0);
                let tan_a = self.b.f32_tan(a);
                let tan_a_pow_2 = self.b.f32_mul(tan_a, tan_a);
                let der = self.b.f32_add(tan_a_pow_2, c_1);

                NewDualId::from_fn(tan_a, |i| self.b.f32_mul(der, b[i])).into()
            }
            Instr::F32Cot(value) => {
                let (a, b) = self.v_f32(value).parts();

                let c_1 = self.b.f32_const(1.0);
                let cot_a = self.b.f32_cot(a);
                let cot_a_pow_2 = self.b.f32_mul(cot_a, cot_a);
                let sum = self.b.f32_add(cot_a_pow_2, c_1);
                let der = self.b.f32_neg(sum);

                NewDualId::from_fn(cot_a, |i| self.b.f32_mul(der, b[i])).into()
            }

            // `f32` binary math operations
            Instr::F32Add(lhs, rhs) => {
                let (a, b) = self.v_f32(lhs).parts();
                let (c, d) = self.v_f32(rhs).parts();
                NewDualId::from_fn(self.b.f32_add(a, c), |i| self.b.f32_add(b[i], d[i])).into()
            }
            Instr::F32Sub(lhs, rhs) => {
                let (a, b) = self.v_f32(lhs).parts();
                let (c, d) = self.v_f32(rhs).parts();
                NewDualId::from_fn(self.b.f32_sub(a, c), |i| self.b.f32_sub(b[i], d[i])).into()
            }
            Instr::F32Mul(lhs, rhs) => {
                let (a, b) = self.v_f32(lhs).parts();
                let (c, d) = self.v_f32(rhs).parts();
                NewDualId::from_fn(self.b.f32_mul(a, c), |i| {
                    let a_d = self.b.f32_mul(a, d[i]);
                    let c_b = self.b.f32_mul(c, b[i]);
                    self.b.f32_add(a_d, c_b)
                })
                .into()
            }
            Instr::F32Div(lhs, rhs) => {
                let (a, b) = self.v_f32(lhs).parts();
                let (c, d) = self.v_f32(rhs).parts();

                let c_1 = self.b.f32_const(1.0);
                let recip_c = self.b.f32_div(c_1, c);

                let a_div_c = self.b.f32_div(a, c);
                let a_div_c_2 = self.b.f32_mul(a_div_c, recip_c);

                NewDualId::from_fn(a_div_c, |i| {
                    let b_div_c = self.b.f32_mul(b[i], recip_c);
                    let a_d_div_c_2 = self.b.f32_mul(d[i], a_div_c_2);
                    self.b.f32_sub(b_div_c, a_d_div_c_2)
                })
                .into()
            }
            Instr::F32PosMod(lhs, rhs) => NewDualId::new(
                self.b.f32_rem(self.v_f32(lhs).value, self.v_f32(rhs).value),
                [self.b.f32_const(1.0); N],
            )
            .into(),
            Instr::F32Powi(lhs, rhs) => {
                let (a, b) = self.v_f32(lhs).parts();
                let n = self.v_i32(rhs);

                let c_1 = self.b.i32_const(1);
                let n_sub_1 = self.b.i32_sub(n, c_1);
                let a_pow_n_sub_1 = self.b.f32_powi(a, n_sub_1);

                let n_f = self.b.f32_from_i32(n);
                let der = self.b.f32_mul(a_pow_n_sub_1, n_f);

                NewDualId::from_fn(self.b.f32_powi(a, n), |i| self.b.f32_mul(der, b[i])).into()
            }
            Instr::F32Powf(lhs, rhs) => {
                let (a, b) = self.v_f32(lhs).parts();
                let (c, d) = self.v_f32(rhs).parts();

                let a_pow_c = self.b.f32_powf(a, c);
                let ln_a = self.b.f32_ln(a);
                let c_div_a = self.b.f32_div(c, a);

                NewDualId::from_fn(a_pow_c, |i| {
                    let d_ln_a = self.b.f32_mul(d[i], ln_a);
                    let c_b_div_a = self.b.f32_mul(b[i], c_div_a);
                    let sum = self.b.f32_add(d_ln_a, c_b_div_a);
                    self.b.f32_mul(a_pow_c, sum)
                })
                .into()
            }
            Instr::F32Min(lhs, rhs) => {
                let (a, b) = self.v_f32(lhs).parts();
                let (c, d) = self.v_f32(rhs).parts();
                let a_lt_c = self.b.f32_lt(a, c);
                NewDualId::from_fn(self.b.f32_min(a, c), |i| self.b.f32_sel(a_lt_c, b[i], d[i]))
                    .into()
            }
            Instr::F32Max(lhs, rhs) => {
                let (a, b) = self.v_f32(lhs).parts();
                let (c, d) = self.v_f32(rhs).parts();
                let a_gt_c = self.b.f32_gt(a, c);
                NewDualId::from_fn(self.b.f32_max(a, c), |i| self.b.f32_sel(a_gt_c, b[i], d[i]))
                    .into()
            }

            // `f32` comparison operations
            Instr::F32Eq(lhs, rhs) => self
                .b
                .f32_eq(self.v_f32(lhs).value, self.v_f32(rhs).value)
                .into(),
            Instr::F32Ne(lhs, rhs) => self
                .b
                .f32_ne(self.v_f32(lhs).value, self.v_f32(rhs).value)
                .into(),
            Instr::F32Lt(lhs, rhs) => self
                .b
                .f32_lt(self.v_f32(lhs).value, self.v_f32(rhs).value)
                .into(),
            Instr::F32Gt(lhs, rhs) => self
                .b
                .f32_gt(self.v_f32(lhs).value, self.v_f32(rhs).value)
                .into(),
            Instr::F32Le(lhs, rhs) => self
                .b
                .f32_le(self.v_f32(lhs).value, self.v_f32(rhs).value)
                .into(),
            Instr::F32Ge(lhs, rhs) => self
                .b
                .f32_ge(self.v_f32(lhs).value, self.v_f32(rhs).value)
                .into(),

            // `f32` select
            Instr::F32Sel(cond, v_t, v_f) => {
                let cond = self.v_bool(cond);

                let (a, b) = self.v_f32(v_t).parts();
                let (c, d) = self.v_f32(v_f).parts();

                NewDualId::from_fn(self.b.f32_sel(cond, a, c), |i| {
                    self.b.f32_sel(cond, b[i], d[i])
                })
                .into()
            }

            Instr::F32IsPoison(_) => {
                unimplemented!();
            }
        }
    }

    fn v_i32(&self, id: ValueId<i32>) -> NewValueId<i32> {
        self.slots[id.index()].unwrap_i32()
    }

    fn v_bool(&self, id: ValueId<bool>) -> NewValueId<bool> {
        self.slots[id.index()].unwrap_bool()
    }

    fn v_f32(&self, id: ValueId<f32>) -> NewDualId<N> {
        self.slots[id.index()].unwrap_f32()
    }
}
