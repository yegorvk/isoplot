use std::fmt;

use crate::{
    DynValueId, ValidateError, ValueId,
    schema::ValueType,
    tape::{
        DynTape,
        instr::{ConstSlot, ParamIndex, RawValueId},
    },
};

use super::instr::{Instr, ValueRepr};

#[derive(Copy, Clone, Eq, PartialEq)]
pub struct NewValueId<T> {
    id: ValueId<T>,
}

impl<T: ValueRepr> NewValueId<T> {
    fn from_raw_id(id: impl Into<RawValueId>) -> Self {
        Self {
            id: ValueId::from_raw_id(id.into()),
        }
    }

    fn from_index(index: usize) -> Self {
        Self::from_raw_id(RawValueId::new(index))
    }

    pub(super) fn commit(self) -> ValueId<T> {
        self.id
    }

    /// Returns the instruction index in the tape.
    pub fn index(self) -> usize {
        self.id.index()
    }
}

impl<T: ValueRepr> fmt::Debug for NewValueId<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "NewValueId<{}>(index = {})",
            T::DEBUG_NAME,
            self.id.index()
        )
    }
}

#[derive(Copy, Clone)]
pub struct DynNewValueId {
    id: DynValueId,
}

impl DynNewValueId {
    pub fn ty(self) -> ValueType {
        self.id.ty
    }

    pub fn as_typed<T: ValueRepr>(self) -> Option<NewValueId<T>> {
        self.id.as_typed().map(|id| NewValueId { id })
    }

    pub fn unwrap_typed<T: ValueRepr>(self) -> NewValueId<T> {
        self.as_typed().unwrap()
    }
}

impl<T: ValueRepr> From<NewValueId<T>> for DynNewValueId {
    fn from(value: NewValueId<T>) -> Self {
        Self {
            id: value.id.as_erased(),
        }
    }
}

#[derive(Debug)]
pub struct TapeBuilder {
    params: Vec<ValueType>,
    instrs: Vec<Instr>,
}

impl TapeBuilder {
    pub(super) fn new(params: Vec<ValueType>) -> Self {
        Self {
            params,
            instrs: vec![],
        }
    }

    fn emit<T: ValueRepr>(&mut self, instr: Instr) -> NewValueId<T> {
        let ty = instr.result_ty();
        debug_assert_eq!(ty, T::TYPE);
        let index = self.instrs.len();
        self.instrs.push(instr);
        NewValueId::from_index(index)
    }

    pub fn build(self) -> Result<DynTape, ValidateError> {
        DynTape::new(self.params, self.instrs)
    }
}

impl TapeBuilder {
    pub fn i32_const(&mut self, value: impl Into<ConstSlot<i32>>) -> NewValueId<i32> {
        self.emit(Instr::I32Const(value.into()))
    }

    pub fn bool_const(&mut self, value: impl Into<ConstSlot<bool>>) -> NewValueId<bool> {
        self.emit(Instr::BoolConst(value.into()))
    }

    pub fn f32_const(&mut self, value: impl Into<ConstSlot<f32>>) -> NewValueId<f32> {
        self.emit(Instr::F32Const(value.into()))
    }

    pub fn i32_param(&mut self, index: impl Into<ParamIndex>) -> NewValueId<i32> {
        let index = index.into();
        assert!(
            (index.0 as usize) < self.params.len()
                && self.params[index.0 as usize] == ValueType::I32
        );
        self.emit(Instr::I32Param(index))
    }

    pub fn bool_param(&mut self, index: impl Into<ParamIndex>) -> NewValueId<bool> {
        let index = index.into();
        assert!(
            (index.0 as usize) < self.params.len()
                && self.params[index.0 as usize] == ValueType::Bool
        );
        self.emit(Instr::BoolParam(index))
    }

    pub fn f32_param(&mut self, index: impl Into<ParamIndex>) -> NewValueId<f32> {
        let index = index.into();
        assert!(
            (index.0 as usize) < self.params.len()
                && self.params[index.0 as usize] == ValueType::F32
        );
        self.emit(Instr::F32Param(index))
    }

    pub fn i32_copy(&mut self, value: NewValueId<i32>) -> NewValueId<i32> {
        self.emit(Instr::I32Copy(value.commit()))
    }

    pub fn bool_copy(&mut self, value: NewValueId<bool>) -> NewValueId<bool> {
        self.emit(Instr::BoolCopy(value.commit()))
    }

    pub fn f32_copy(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Copy(value.commit()))
    }

    pub fn i32_add(&mut self, lhs: NewValueId<i32>, rhs: NewValueId<i32>) -> NewValueId<i32> {
        self.emit(Instr::I32Add(lhs.commit(), rhs.commit()))
    }

    pub fn i32_sub(&mut self, lhs: NewValueId<i32>, rhs: NewValueId<i32>) -> NewValueId<i32> {
        self.emit(Instr::I32Sub(lhs.commit(), rhs.commit()))
    }

    pub fn i32_mul(&mut self, lhs: NewValueId<i32>, rhs: NewValueId<i32>) -> NewValueId<i32> {
        self.emit(Instr::I32Mul(lhs.commit(), rhs.commit()))
    }

    pub fn i32_eq(&mut self, lhs: NewValueId<i32>, rhs: NewValueId<i32>) -> NewValueId<bool> {
        self.emit(Instr::I32Eq(lhs.commit(), rhs.commit()))
    }

    pub fn i32_ne(&mut self, lhs: NewValueId<i32>, rhs: NewValueId<i32>) -> NewValueId<bool> {
        self.emit(Instr::I32Ne(lhs.commit(), rhs.commit()))
    }

    pub fn i32_lt(&mut self, lhs: NewValueId<i32>, rhs: NewValueId<i32>) -> NewValueId<bool> {
        self.emit(Instr::I32Lt(lhs.commit(), rhs.commit()))
    }

    pub fn i32_le(&mut self, lhs: NewValueId<i32>, rhs: NewValueId<i32>) -> NewValueId<bool> {
        self.emit(Instr::I32Le(lhs.commit(), rhs.commit()))
    }

    pub fn i32_gt(&mut self, lhs: NewValueId<i32>, rhs: NewValueId<i32>) -> NewValueId<bool> {
        self.emit(Instr::I32Gt(lhs.commit(), rhs.commit()))
    }

    pub fn i32_ge(&mut self, lhs: NewValueId<i32>, rhs: NewValueId<i32>) -> NewValueId<bool> {
        self.emit(Instr::I32Ge(lhs.commit(), rhs.commit()))
    }

    pub fn not(&mut self, value: NewValueId<bool>) -> NewValueId<bool> {
        self.emit(Instr::Not(value.commit()))
    }

    pub fn and(&mut self, lhs: NewValueId<bool>, rhs: NewValueId<bool>) -> NewValueId<bool> {
        self.emit(Instr::And(lhs.commit(), rhs.commit()))
    }

    pub fn or(&mut self, lhs: NewValueId<bool>, rhs: NewValueId<bool>) -> NewValueId<bool> {
        self.emit(Instr::Or(lhs.commit(), rhs.commit()))
    }

    pub fn xor(&mut self, lhs: NewValueId<bool>, rhs: NewValueId<bool>) -> NewValueId<bool> {
        self.emit(Instr::Xor(lhs.commit(), rhs.commit()))
    }

    pub fn i32_from_bool(&mut self, value: NewValueId<bool>) -> NewValueId<i32> {
        self.emit(Instr::I32FromBool(value.commit()))
    }

    pub fn f32_from_i32(&mut self, value: NewValueId<i32>) -> NewValueId<f32> {
        self.emit(Instr::F32FromI32(value.commit()))
    }

    pub fn f32_from_bool(&mut self, value: NewValueId<bool>) -> NewValueId<f32> {
        self.emit(Instr::F32FromBool(value.commit()))
    }

    pub fn f32_neg(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Neg(value.commit()))
    }

    pub fn f32_abs(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Abs(value.commit()))
    }

    pub fn f32_sign(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Sign(value.commit()))
    }

    pub fn f32_floor(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Floor(value.commit()))
    }

    pub fn f32_add(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Add(lhs.commit(), rhs.commit()))
    }

    pub fn f32_sub(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Sub(lhs.commit(), rhs.commit()))
    }

    pub fn f32_mul(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Mul(lhs.commit(), rhs.commit()))
    }

    pub fn f32_div(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Div(lhs.commit(), rhs.commit()))
    }

    pub fn f32_rem(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32PosMod(lhs.commit(), rhs.commit()))
    }

    pub fn f32_min(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Min(lhs.commit(), rhs.commit()))
    }

    pub fn f32_max(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Max(lhs.commit(), rhs.commit()))
    }

    pub fn f32_powf(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Powf(lhs.commit(), rhs.commit()))
    }

    pub fn f32_powi(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<i32>) -> NewValueId<f32> {
        self.emit(Instr::F32Powi(lhs.commit(), rhs.commit()))
    }

    pub fn f32_exp(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Exp(value.commit()))
    }

    pub fn f32_ln(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Ln(value.commit()))
    }

    pub fn f32_lg(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Lg(value.commit()))
    }

    pub fn f32_sin(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Sin(value.commit()))
    }

    pub fn f32_cos(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Cos(value.commit()))
    }

    pub fn f32_tan(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Tan(value.commit()))
    }

    pub fn f32_cot(&mut self, value: NewValueId<f32>) -> NewValueId<f32> {
        self.emit(Instr::F32Cot(value.commit()))
    }

    pub fn f32_eq(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<bool> {
        self.emit(Instr::F32Eq(lhs.commit(), rhs.commit()))
    }

    pub fn f32_ne(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<bool> {
        self.emit(Instr::F32Ne(lhs.commit(), rhs.commit()))
    }

    pub fn f32_lt(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<bool> {
        self.emit(Instr::F32Lt(lhs.commit(), rhs.commit()))
    }

    pub fn f32_le(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<bool> {
        self.emit(Instr::F32Le(lhs.commit(), rhs.commit()))
    }

    pub fn f32_gt(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<bool> {
        self.emit(Instr::F32Gt(lhs.commit(), rhs.commit()))
    }

    pub fn f32_ge(&mut self, lhs: NewValueId<f32>, rhs: NewValueId<f32>) -> NewValueId<bool> {
        self.emit(Instr::F32Ge(lhs.commit(), rhs.commit()))
    }

    pub fn i32_sel(
        &mut self,
        cond: NewValueId<bool>,
        v_t: NewValueId<i32>,
        v_f: NewValueId<i32>,
    ) -> NewValueId<i32> {
        self.emit(Instr::I32Sel(cond.commit(), v_t.commit(), v_f.commit()))
    }

    pub fn f32_sel(
        &mut self,
        cond: NewValueId<bool>,
        v_t: NewValueId<f32>,
        v_f: NewValueId<f32>,
    ) -> NewValueId<f32> {
        self.emit(Instr::F32Sel(cond.commit(), v_t.commit(), v_f.commit()))
    }

    pub fn f32_is_poison(&mut self, value: NewValueId<f32>) -> NewValueId<bool> {
        self.emit(Instr::F32IsPoison(value.commit()))
    }
}
