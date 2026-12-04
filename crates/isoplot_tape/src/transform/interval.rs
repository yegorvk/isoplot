use std::{
    fmt::{self, Debug},
    iter,
};

use crate::{
    Instr, NewValueId, Schema, Slot, Tape, TapeBuilder, ValueId, ValueRepr, ValueType,
    schema::MetaSchema, tape::AnyTape,
};

/// A closed and bounded interval
#[derive(Copy, Clone, Eq, PartialEq)]
pub struct Interval<S> {
    pub min: S,
    pub max: S,
}

impl Interval<f32> {
    pub const fn new(min: f32, max: f32) -> Self {
        assert!(min <= max);
        Self { min, max }
    }

    pub const fn is_finite(self) -> bool {
        self.min.is_finite() && self.max.is_finite()
    }

    pub const fn contains_zero(self) -> bool {
        self.min <= 0.0 && self.max >= 0.0
    }

    pub const fn center(self) -> f32 {
        (self.min + self.max) * 0.5
    }
}

impl<const N: usize> Interval<[f32; N]> {
    pub fn new(min: [f32; N], max: [f32; N]) -> Self {
        assert!(iter::zip(min, max).all(|(min, max)| min <= max));
        Self { min, max }
    }
}

impl<S: Schema> crate::schema::Sealed for Interval<S> {}

unsafe impl<S: Schema> Schema for Interval<S> {
    const NUM_FIELDS: usize = S::NUM_FIELDS.strict_mul(2);

    fn field_ty(index: usize) -> ValueType {
        if index < S::NUM_FIELDS {
            S::field_ty(index)
        } else {
            S::field_ty(index - S::NUM_FIELDS)
        }
    }
}

impl<S: MetaSchema> MetaSchema for Interval<S> {
    type With<I32, Bool, F32> = Interval<S::With<I32, Bool, F32>>;
}

impl<S: Copy + Debug> fmt::Debug for Interval<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Interval({:?}, {:?})", self.min, self.max)
    }
}

impl<I, R> Tape<I, R> {
    pub fn lower_interval(
        &self,
    ) -> Tape<I::With<!, !, Interval<Slot<f32>>>, R::With<!, !, Interval<Slot<f32>>>>
    where
        I: MetaSchema<With<!, !, Slot<f32>> = I, With<!, !, Interval<Slot<f32>>>: Schema>,
        R: MetaSchema<With<!, !, Slot<f32>> = R, With<!, !, Interval<Slot<f32>>>: Schema>,
    {
        Tape::new(Translator::new(self.as_raw()).translate(R::NUM_FIELDS)).unwrap()
    }
}

#[derive(Copy, Clone)]
struct NewIntervalId<T> {
    min: NewValueId<T>,
    max: NewValueId<T>,
}

impl<T: Copy> NewIntervalId<T> {
    fn new(min: NewValueId<T>, max: NewValueId<T>) -> Self {
        Self { min, max }
    }

    fn parts(&self) -> [NewValueId<T>; 2] {
        [self.min, self.max]
    }
}

#[derive(Copy, Clone)]
enum ValueSlot {
    I32(NewValueId<i32>),
    Bool(NewIntervalId<bool>),
    F32(NewIntervalId<f32>),
}

impl ValueSlot {
    fn unwrap_i32(self) -> NewValueId<i32> {
        match self {
            Self::I32(value) => value,
            _ => panic!("not an i32 value"),
        }
    }

    fn unwrap_bool(self) -> NewIntervalId<bool> {
        match self {
            Self::Bool(value) => value,
            _ => panic!("not a boolean value"),
        }
    }

    fn unwrap_f32(self) -> NewIntervalId<f32> {
        match self {
            Self::F32(value) => value,
            _ => panic!("not a f32 value"),
        }
    }
}

impl From<NewValueId<i32>> for ValueSlot {
    fn from(value: NewValueId<i32>) -> Self {
        Self::I32(value)
    }
}

impl From<NewIntervalId<bool>> for ValueSlot {
    fn from(value: NewIntervalId<bool>) -> Self {
        Self::Bool(value)
    }
}

impl From<NewIntervalId<f32>> for ValueSlot {
    fn from(value: NewIntervalId<f32>) -> Self {
        Self::F32(value)
    }
}

struct Translator<'a> {
    source: &'a AnyTape,
    b: TapeBuilder,
    slots: Vec<ValueSlot>,
    poison: Vec<NewValueId<bool>>,
}

impl<'a> Translator<'a> {
    fn new(source: &'a AnyTape) -> Self {
        assert!(source.params().iter().all(|ty| *ty == ValueType::F32));

        Self {
            source,
            b: AnyTape::builder(vec![ValueType::F32; 2 * source.params().len()]),
            slots: vec![],
            poison: vec![],
        }
    }

    fn translate(mut self, num_results: usize) -> AnyTape {
        for instr in self.source.instrs() {
            let (slot, poison) = self.translate_instr(*instr);
            self.slots.push(slot.into());
            self.poison.push(poison);
        }

        let c_nan = self.b.f32_const(f32::NAN);

        iter::zip(self.slots.iter().copied(), self.poison.iter().copied())
            .rev()
            .take(num_results)
            .rev()
            .for_each(|(slot, is_poison)| {
                let ValueSlot::F32(value) = slot else {
                    unreachable!("only `f32` results are supported");
                };
                self.b.f32_sel(is_poison, c_nan, value.min);
                self.b.f32_copy(value.max);
            });

        self.b.build().unwrap()
    }

    fn translate_instr(&mut self, instr: Instr) -> (ValueSlot, NewValueId<bool>) {
        match instr {
            // Constants
            Instr::I32Const(value) => (self.b.i32_const(value).into(), self.b.bool_const(false)),
            Instr::BoolConst(value) => {
                let c = self.b.bool_const(value);
                (NewIntervalId::new(c, c).into(), self.b.bool_const(false))
            }
            Instr::F32Const(value) => {
                let c = self.b.f32_const(value);
                (NewIntervalId::new(c, c).into(), self.b.bool_const(false))
            }

            // Params
            Instr::I32Param(_) | Instr::BoolParam(_) => unreachable!(),
            Instr::F32Param(index) => (
                {
                    NewIntervalId::new(
                        self.b.f32_param(index.0.strict_mul(2)),
                        self.b.f32_param(index.0.strict_mul(2).strict_add(1)),
                    )
                    .into()
                },
                self.b.bool_const(false),
            ),

            // Copies
            Instr::I32Copy(value) => (
                self.b.i32_copy(self.v_i32(value)).into(),
                self.b.bool_const(false),
            ),
            Instr::BoolCopy(value) => {
                let [a, b] = self.v_bool(value).parts();
                (
                    NewIntervalId::new(self.b.bool_copy(a), self.b.bool_copy(b)).into(),
                    self.is_poison(value),
                )
            }
            Instr::F32Copy(value) => {
                let [a, b] = self.v_f32(value).parts();
                (
                    NewIntervalId::new(self.b.f32_copy(a), self.b.f32_copy(b)).into(),
                    self.is_poison(value),
                )
            }

            // `i32` math operations
            Instr::I32Add(lhs, rhs) => (
                self.b.i32_add(self.v_i32(lhs), self.v_i32(rhs)).into(),
                self.b.bool_const(false),
            ),
            Instr::I32Sub(lhs, rhs) => (
                self.b.i32_sub(self.v_i32(lhs), self.v_i32(rhs)).into(),
                self.b.bool_const(false),
            ),
            Instr::I32Mul(lhs, rhs) => (
                self.b.i32_mul(self.v_i32(lhs), self.v_i32(rhs)).into(),
                self.b.bool_const(false),
            ),

            // `i32` comparison operations
            Instr::I32Eq(lhs, rhs) => {
                let v = self.b.i32_eq(self.v_i32(lhs), self.v_i32(rhs));
                (NewIntervalId::new(v, v).into(), self.b.bool_const(false))
            }
            Instr::I32Ne(lhs, rhs) => {
                let v = self.b.i32_ne(self.v_i32(lhs), self.v_i32(rhs));
                (NewIntervalId::new(v, v).into(), self.b.bool_const(false))
            }
            Instr::I32Lt(lhs, rhs) => {
                let v = self.b.i32_lt(self.v_i32(lhs), self.v_i32(rhs));
                (NewIntervalId::new(v, v).into(), self.b.bool_const(false))
            }
            Instr::I32Gt(lhs, rhs) => {
                let v = self.b.i32_gt(self.v_i32(lhs), self.v_i32(rhs));
                (NewIntervalId::new(v, v).into(), self.b.bool_const(false))
            }
            Instr::I32Le(lhs, rhs) => {
                let v = self.b.i32_le(self.v_i32(lhs), self.v_i32(rhs));
                (NewIntervalId::new(v, v).into(), self.b.bool_const(false))
            }
            Instr::I32Ge(lhs, rhs) => {
                let v = self.b.i32_ge(self.v_i32(lhs), self.v_i32(rhs));
                (NewIntervalId::new(v, v).into(), self.b.bool_const(false))
            }

            // `i32` select
            Instr::I32Sel(cond, v_t, v_f) => {
                let [all, any] = self.v_bool(cond).parts();
                (
                    self.b.i32_sel(all, self.v_i32(v_t), self.v_i32(v_f)).into(),
                    self.b.xor(all, any),
                )
            }

            // Casts
            Instr::I32FromBool(value) => {
                let [all, any] = self.v_bool(value).parts();
                (self.b.i32_from_bool(all).into(), self.b.xor(all, any))
            }
            Instr::F32FromI32(value) => {
                let n = self.v_i32(value);
                (
                    NewIntervalId::new(self.b.f32_from_i32(n), self.b.f32_from_i32(n)).into(),
                    self.b.bool_const(false),
                )
            }
            Instr::F32FromBool(value) => {
                let [a, b] = self.v_bool(value).parts();
                (
                    NewIntervalId::new(self.b.f32_from_bool(a), self.b.f32_from_bool(b)).into(),
                    self.is_poison(value),
                )
            }

            // Logical operations
            Instr::Not(value) => {
                let [all, any] = self.v_bool(value).parts();
                (
                    NewIntervalId::new(self.b.not(any), self.b.not(all)).into(),
                    self.is_poison(value),
                )
            }
            Instr::And(lhs, rhs) => {
                let [a, b] = self.v_bool(lhs).parts();
                let [c, d] = self.v_bool(rhs).parts();
                (
                    NewIntervalId::new(self.b.and(a, c), self.b.and(b, d)).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }
            Instr::Or(lhs, rhs) => {
                let [a, b] = self.v_bool(lhs).parts();
                let [c, d] = self.v_bool(rhs).parts();
                (
                    NewIntervalId::new(self.b.or(a, c), self.b.or(b, d)).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }
            Instr::Xor(lhs, rhs) => {
                let [a, b] = self.v_bool(lhs).parts();
                let [c, d] = self.v_bool(rhs).parts();

                let all_ne = {
                    let t_1 = self.b.not(b);
                    let t_2 = self.b.not(d);
                    let t_3 = self.b.and(a, t_2);
                    let t_4 = self.b.and(c, t_1);
                    self.b.or(t_3, t_4)
                };

                let any_ne = {
                    let t_1 = self.b.xor(a, b);
                    let t_2 = self.b.xor(c, d);
                    let t_3 = self.b.xor(a, c);
                    let t_4 = self.b.or(t_1, t_2);
                    self.b.or(t_4, t_3)
                };

                (
                    NewIntervalId::new(all_ne, any_ne).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }

            // `f32` unary math operations
            Instr::F32Neg(value) => {
                let [a, b] = self.v_f32(value).parts();
                (
                    NewIntervalId::new(self.b.f32_neg(b), self.b.f32_neg(a)).into(),
                    self.is_poison(value),
                )
            }
            Instr::F32Sign(value) => {
                let [a, b] = self.v_f32(value).parts();
                (
                    NewIntervalId::new(self.b.f32_sign(a), self.b.f32_sign(b)).into(),
                    self.is_poison(value),
                )
            }
            Instr::F32Floor(value) => {
                let [a, b] = self.v_f32(value).parts();
                (
                    NewIntervalId::new(self.b.f32_floor(a), self.b.f32_floor(b)).into(),
                    self.is_poison(value),
                )
            }
            Instr::F32Ln(value) => {
                let [a, b] = self.v_f32(value).parts();

                let ln_a = self.b.f32_ln(a);
                let has_discont = {
                    let c_0 = self.b.f32_const(0.0);
                    let t_1 = self.b.f32_le(a, c_0);
                    let t_2 = self.b.f32_is_poison(ln_a);
                    self.b.or(t_1, t_2)
                };

                (
                    NewIntervalId::new(ln_a, self.b.f32_ln(b)).into(),
                    self.b.or(has_discont, self.is_poison(value)),
                )
            }
            Instr::F32Lg(value) => {
                let [a, b] = self.v_f32(value).parts();

                let lg_a = self.b.f32_lg(a);
                let has_discont = {
                    let c_0 = self.b.f32_const(0.0);
                    let t_1 = self.b.f32_le(a, c_0);
                    let t_2 = self.b.f32_is_poison(lg_a);
                    self.b.or(t_1, t_2)
                };

                (
                    NewIntervalId::new(lg_a, self.b.f32_lg(b)).into(),
                    self.b.or(has_discont, self.is_poison(value)),
                )
            }
            Instr::F32Exp(p) => {
                let [a, b] = self.v_f32(p).parts();
                (
                    NewIntervalId::new(self.b.f32_exp(a), self.b.f32_exp(b)).into(),
                    self.is_poison(p),
                )
            }
            Instr::F32Abs(value) => {
                let [a, b] = self.v_f32(value).parts();

                let c_0 = self.b.f32_const(0.0);

                let changes_sign = {
                    let t_1 = self.b.f32_lt(a, c_0);
                    let t_2 = self.b.f32_gt(b, c_0);
                    self.b.and(t_1, t_2)
                };

                let [min, max] = {
                    let abs_a = self.b.f32_abs(a);
                    let abs_b = self.b.f32_abs(b);

                    let abs_min = self.b.f32_min(abs_a, abs_b);
                    let abs_max = self.b.f32_max(abs_a, abs_b);

                    [self.b.f32_sel(changes_sign, c_0, abs_min), abs_max]
                };

                (NewIntervalId::new(min, max).into(), self.is_poison(value))
            }
            Instr::F32Sin(value) => {
                let [a, b] = self.v_f32(value).parts();

                let [a_s, b_s] = {
                    let c_frac_pi_2 = self.b.f32_const(core::f32::consts::FRAC_PI_2);
                    [
                        self.b.f32_sub(a, c_frac_pi_2),
                        self.b.f32_sub(b, c_frac_pi_2),
                    ]
                };

                (
                    self.cos_interval(NewIntervalId::new(a_s, b_s)).into(),
                    self.is_poison(value),
                )
            }
            Instr::F32Cos(value) => (
                self.cos_interval(self.v_f32(value)).into(),
                self.is_poison(value),
            ),
            Instr::F32Tan(value) => {
                let [a, b] = self.v_f32(value).parts();

                let tan_a = self.b.f32_tan(a);
                let tan_b = self.b.f32_tan(b);

                let has_discont = {
                    let c_frac_pi_2 = self.b.f32_const(core::f32::consts::FRAC_PI_2);
                    let a_s = self.b.f32_add(a, c_frac_pi_2);
                    let b_s = self.b.f32_add(b, c_frac_pi_2);

                    let c_pi = self.b.f32_const(core::f32::consts::PI);
                    let a_r = self.b.f32_rem(a_s, c_pi);
                    let b_r = self.b.f32_rem(b_s, c_pi);

                    let poison_a = self.b.f32_is_poison(tan_a);
                    let poison_b = self.b.f32_is_poison(tan_b);

                    let t_3 = self.b.f32_gt(a_r, b_r);
                    let t_4 = self.b.f32_sub(b, a);
                    let t_5 = self.b.f32_ge(t_4, c_pi);
                    let t_6 = self.b.or(poison_a, poison_b);
                    let t_7 = self.b.or(t_3, t_5);
                    self.b.or(t_6, t_7)
                };

                (
                    NewIntervalId::new(tan_a, tan_b).into(),
                    self.b.or(has_discont, self.is_poison(value)),
                )
            }
            Instr::F32Cot(value) => {
                let [a, b] = self.v_f32(value).parts();

                let cot_a = self.b.f32_cot(a);
                let cot_b = self.b.f32_cot(b);

                let has_discont = {
                    let c_pi = self.b.f32_const(core::f32::consts::PI);

                    let a_r = self.b.f32_rem(a, c_pi);
                    let b_r = self.b.f32_rem(b, c_pi);

                    let poison_a = self.b.f32_is_poison(cot_a);
                    let poison_b = self.b.f32_is_poison(cot_b);

                    let t_3 = self.b.f32_gt(a_r, b_r);
                    let t_4 = self.b.f32_sub(b, a);
                    let t_5 = self.b.f32_ge(t_4, c_pi);
                    let t_6 = self.b.or(poison_a, poison_b);
                    let t_7 = self.b.or(t_3, t_5);
                    self.b.or(t_6, t_7)
                };

                (
                    NewIntervalId::new(cot_b, cot_a).into(),
                    self.b.or(has_discont, self.is_poison(value)),
                )
            }

            // `f32` binary math operations
            Instr::F32Add(lhs, rhs) => {
                let [a, b] = self.v_f32(lhs).parts();
                let [c, d] = self.v_f32(rhs).parts();
                (
                    NewIntervalId::new(self.b.f32_add(a, c), self.b.f32_add(b, d)).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }
            Instr::F32Sub(lhs, rhs) => {
                let [a, b] = self.v_f32(lhs).parts();
                let [c, d] = self.v_f32(rhs).parts();
                (
                    NewIntervalId::new(self.b.f32_sub(a, d), self.b.f32_sub(b, c)).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }
            Instr::F32Mul(lhs, rhs) => (
                self.mul_interval(self.v_f32(lhs), self.v_f32(rhs)).into(),
                self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
            ),
            Instr::F32Div(lhs, rhs) => {
                let [c, d] = self.v_f32(rhs).parts();

                let [min_recip, max_recip] = {
                    let c_1 = self.b.f32_const(1.0);
                    let t_1 = self.b.f32_div(c_1, c);
                    let t_2 = self.b.f32_div(c_1, d);
                    [self.b.f32_min(t_1, t_2), self.b.f32_max(t_1, t_2)]
                };

                let result =
                    self.mul_interval(self.v_f32(lhs), NewIntervalId::new(min_recip, max_recip));

                let has_discont = {
                    let c_0 = self.b.f32_const(0.0);
                    let t_1 = self.b.f32_le(c, c_0);
                    let t_2 = self.b.f32_ge(d, c_0);
                    let t_3 = self.b.and(t_1, t_2);
                    let t_4 = self.b.f32_is_poison(result.min);
                    let t_5 = self.b.f32_is_poison(result.max);
                    let t_6 = self.b.or(t_4, t_5);
                    self.b.or(t_3, t_6)
                };

                let inherits_poison = self.b.or(self.is_poison(lhs), self.is_poison(rhs));
                (result.into(), self.b.or(has_discont, inherits_poison))
            }
            // Implement properly?
            Instr::F32Rem(lhs, rhs) => (
                NewIntervalId::new(self.b.f32_const(0.0), self.v_f32(rhs).max).into(),
                self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
            ),
            Instr::F32Powi(base, p) => {
                let [a, b] = self.v_f32(base).parts();
                let n = self.v_i32(p);

                let c_0_f = self.b.f32_const(0.0);

                let base_0 = {
                    let t_1 = self.b.f32_le(a, c_0_f);
                    let t_2 = self.b.f32_ge(b, c_0_f);
                    self.b.and(t_1, t_2)
                };

                let has_discont = {
                    let c_0 = self.b.i32_const(0);
                    let t_1 = self.b.i32_lt(n, c_0);
                    self.b.and(t_1, base_0)
                };

                let [min, max] = {
                    let a_pow_n = self.b.f32_powi(a, n);
                    let b_pow_n = self.b.f32_powi(b, n);

                    let min_pow = self.b.f32_min(a_pow_n, b_pow_n);
                    let max_pow = self.b.f32_max(a_pow_n, b_pow_n);

                    let t_5 = self.b.f32_min(min_pow, c_0_f);
                    let t_6 = self.b.f32_max(max_pow, c_0_f);
                    [
                        self.b.f32_sel(base_0, t_5, min_pow),
                        self.b.f32_sel(base_0, t_6, max_pow),
                    ]
                };

                (
                    NewIntervalId::new(min, max).into(),
                    self.b.or(has_discont, self.is_poison(base)),
                )
            }
            Instr::F32Powf(base, p) => {
                let [a, b] = self.v_f32(base).parts();
                let [c, d] = self.v_f32(p).parts();

                let a_pow_c = self.b.f32_powf(a, c);
                let a_pow_d = self.b.f32_powf(a, d);
                let b_pow_c = self.b.f32_powf(b, c);
                let b_pow_d = self.b.f32_powf(b, d);

                let has_discont = {
                    let t_1 = self.b.f32_is_poison(a_pow_c);
                    let t_2 = self.b.f32_is_poison(a_pow_d);
                    let t_3 = self.b.f32_is_poison(b_pow_c);
                    let t_4 = self.b.f32_is_poison(b_pow_d);
                    let t_5 = self.b.or(t_1, t_2);
                    let t_6 = self.b.or(t_3, t_4);
                    self.b.or(t_5, t_6)
                };

                let min = {
                    let t_1 = self.b.f32_min(a_pow_c, a_pow_d);
                    let t_2 = self.b.f32_min(b_pow_c, b_pow_d);
                    self.b.f32_min(t_1, t_2)
                };

                let max = {
                    let t_1 = self.b.f32_max(a_pow_c, a_pow_d);
                    let t_2 = self.b.f32_max(b_pow_c, b_pow_d);
                    self.b.f32_max(t_1, t_2)
                };

                let inherits_poison = self.b.or(self.is_poison(base), self.is_poison(p));

                (
                    NewIntervalId::new(min, max).into(),
                    self.b.or(inherits_poison, has_discont),
                )
            }
            Instr::F32Max(lhs, rhs) => {
                let [a, b] = self.v_f32(lhs).parts();
                let [c, d] = self.v_f32(rhs).parts();
                (
                    NewIntervalId::new(self.b.f32_max(a, c), self.b.f32_max(b, d)).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }
            Instr::F32Min(lhs, rhs) => {
                let [a, b] = self.v_f32(lhs).parts();
                let [c, d] = self.v_f32(rhs).parts();
                (
                    NewIntervalId::new(self.b.f32_min(a, c), self.b.f32_min(b, d)).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }

            // `f32` comparison operations
            Instr::F32Eq(lhs, rhs) => {
                let [a, b] = self.v_f32(lhs).parts();
                let [c, d] = self.v_f32(rhs).parts();

                let all_eq = {
                    let t_1 = self.b.f32_eq(a, b);
                    let t_2 = self.b.f32_eq(c, d);
                    let t_3 = self.b.f32_eq(a, c);
                    let t_4 = self.b.and(t_1, t_2);
                    self.b.and(t_4, t_3)
                };

                let any_eq = {
                    let t_1 = self.b.f32_le(c, b);
                    let t_2 = self.b.f32_le(a, d);
                    self.b.or(t_1, t_2)
                };

                (
                    NewIntervalId::new(all_eq, any_eq).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }
            Instr::F32Ne(lhs, rhs) => {
                let [a, b] = self.v_f32(lhs).parts();
                let [c, d] = self.v_f32(rhs).parts();

                let none_eq = {
                    let t_1 = self.b.f32_lt(b, c);
                    let t_2 = self.b.f32_lt(d, a);
                    self.b.and(t_1, t_2)
                };

                let any_ne = {
                    let t_1 = self.b.f32_ne(a, b);
                    let t_2 = self.b.f32_ne(c, d);
                    let t_3 = self.b.f32_ne(a, c);
                    let t_4 = self.b.or(t_1, t_2);
                    self.b.or(t_4, t_3)
                };

                (
                    NewIntervalId::new(none_eq, any_ne).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }
            Instr::F32Lt(lhs, rhs) => {
                let [a, b] = self.v_f32(lhs).parts();
                let [c, d] = self.v_f32(rhs).parts();
                (
                    NewIntervalId::new(self.b.f32_lt(b, c), self.b.f32_lt(a, d)).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }
            Instr::F32Gt(lhs, rhs) => {
                let [a, b] = self.v_f32(lhs).parts();
                let [c, d] = self.v_f32(rhs).parts();
                (
                    NewIntervalId::new(self.b.f32_gt(a, d), self.b.f32_gt(b, c)).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }
            Instr::F32Le(lhs, rhs) => {
                let [a, b] = self.v_f32(lhs).parts();
                let [c, d] = self.v_f32(rhs).parts();
                (
                    NewIntervalId::new(self.b.f32_le(b, c), self.b.f32_le(a, d)).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }
            Instr::F32Ge(lhs, rhs) => {
                let [a, b] = self.v_f32(lhs).parts();
                let [c, d] = self.v_f32(rhs).parts();
                (
                    NewIntervalId::new(self.b.f32_ge(a, d), self.b.f32_ge(b, c)).into(),
                    self.b.or(self.is_poison(lhs), self.is_poison(rhs)),
                )
            }

            // `f32` select
            Instr::F32Sel(cond, v_t, v_f) => {
                let [all, any] = self.v_bool(cond).parts();

                let [a, b] = self.v_f32(v_t).parts();
                let [c, d] = self.v_f32(v_f).parts();

                let def_true = self.b.and(any, all);
                let is_n_def = self.b.xor(any, all);

                let poison_from_v = {
                    let t_1 = self.is_poison(v_t);
                    let t_2 = self.is_poison(v_f);
                    let t_3 = self.bool_sel(def_true, t_1, t_2);
                    let t_4 = self.b.or(t_1, t_2);
                    self.bool_sel(is_n_def, t_4, t_3)
                };

                let [min, max] = {
                    let def_min = self.b.f32_sel(def_true, a, c);
                    let def_max = self.b.f32_sel(def_true, b, d);

                    let n_def_min = self.b.f32_min(a, c);
                    let n_def_max = self.b.f32_max(b, d);

                    [
                        self.b.f32_sel(is_n_def, n_def_min, def_min),
                        self.b.f32_sel(is_n_def, n_def_max, def_max),
                    ]
                };

                (
                    NewIntervalId::new(min, max).into(),
                    self.b.or(poison_from_v, self.is_poison(cond)),
                )
            }

            Instr::F32IsPoison(_) => {
                unimplemented!();
            }
        }
    }

    fn cos_interval(&mut self, value: NewIntervalId<f32>) -> NewIntervalId<f32> {
        let [a, b] = value.parts();

        let c_tau = self.b.f32_const(core::f32::consts::TAU);
        let [a_r, b_r] = { [a, b].map(|v| self.b.f32_rem(v, c_tau)) };

        let wraps = self.b.f32_gt(a_r, b_r);

        let full_period = {
            let t_1 = self.b.f32_sub(b, a);
            self.b.f32_ge(t_1, c_tau)
        };

        let has_min_pole = {
            let c_pi = self.b.f32_const(core::f32::consts::PI);
            let t_1 = self.b.f32_le(a_r, c_pi);
            let t_2 = self.b.f32_ge(b_r, c_pi);
            let t_3 = self.b.or(t_1, t_2);
            let t_4 = self.b.and(t_1, t_2);
            let t_5 = self.b.and(wraps, t_3);
            let t_6 = self.b.or(t_4, t_5);
            self.b.or(t_6, full_period)
        };

        let has_max_pole = self.b.or(full_period, wraps);

        let [min_cos, max_cos] = {
            let cos_a = self.b.f32_cos(a);
            let cos_b = self.b.f32_cos(b);
            [self.b.f32_min(cos_a, cos_b), self.b.f32_max(cos_a, cos_b)]
        };

        let c_neg_1 = self.b.f32_const(-1.0);
        let c_1 = self.b.f32_const(1.0);

        NewIntervalId::new(
            self.b.f32_sel(has_min_pole, c_neg_1, min_cos),
            self.b.f32_sel(has_max_pole, c_1, max_cos),
        )
    }

    fn mul_interval(
        &mut self,
        lhs: NewIntervalId<f32>,
        rhs: NewIntervalId<f32>,
    ) -> NewIntervalId<f32> {
        let [a, b] = lhs.parts();
        let [c, d] = rhs.parts();

        let ac = self.b.f32_mul(a, c);
        let ad = self.b.f32_mul(a, d);
        let bc = self.b.f32_mul(b, c);
        let bd = self.b.f32_mul(b, d);

        let min_ac_ad = self.b.f32_min(ac, ad);
        let max_ac_ad = self.b.f32_max(ac, ad);

        let min_bc_bd = self.b.f32_min(bc, bd);
        let max_bc_bd = self.b.f32_max(bc, bd);

        NewIntervalId::new(
            self.b.f32_min(min_ac_ad, min_bc_bd),
            self.b.f32_max(max_ac_ad, max_bc_bd),
        )
    }

    fn bool_sel(
        &mut self,
        c: NewValueId<bool>,
        v_t: NewValueId<bool>,
        v_f: NewValueId<bool>,
    ) -> NewValueId<bool> {
        let d = self.b.xor(v_t, v_f);
        let d_m = self.b.and(d, c);
        self.b.xor(d_m, v_f)
    }

    fn v_f32(&self, id: ValueId<f32>) -> NewIntervalId<f32> {
        self.slots[id.index()].unwrap_f32()
    }

    fn v_bool(&self, id: ValueId<bool>) -> NewIntervalId<bool> {
        self.slots[id.index()].unwrap_bool()
    }

    fn v_i32(&self, id: ValueId<i32>) -> NewValueId<i32> {
        self.slots[id.index()].unwrap_i32()
    }

    fn is_poison<T: ValueRepr>(&self, id: ValueId<T>) -> NewValueId<bool> {
        self.poison[id.index()]
    }
}
