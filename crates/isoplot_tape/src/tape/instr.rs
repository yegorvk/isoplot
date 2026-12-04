use crate::schema::ValueType;
use std::{
    fmt::{self, Debug, Display},
    marker::PhantomData,
};

mod seal {
    pub trait Sealed {}
}
use seal::Sealed;

impl Sealed for i32 {}
impl Sealed for bool {}
impl Sealed for f32 {}

pub trait ValueRepr: Copy + Display + Sealed {
    /// The corresponding native Rust type
    const TYPE: ValueType;

    /// A debug print name (e.g., `f32`)
    const DEBUG_NAME: &str;
}

impl ValueRepr for i32 {
    const TYPE: ValueType = ValueType::I32;
    const DEBUG_NAME: &str = "i32";
}

impl ValueRepr for bool {
    const TYPE: ValueType = ValueType::Bool;
    const DEBUG_NAME: &str = "bool";
}

impl ValueRepr for f32 {
    const TYPE: ValueType = ValueType::F32;
    const DEBUG_NAME: &str = "f32";
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(super) struct RawValueId(u16);

impl RawValueId {
    pub(super) fn new(index: usize) -> Self {
        Self(index.try_into().unwrap())
    }

    pub(super) fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// A value id (e.g., a temporary, or a "variable")
#[derive(Copy, Clone, Eq, PartialEq)]
pub struct ValueId<T> {
    pub(super) id: RawValueId,
    _marker: PhantomData<fn() -> T>,
}

impl<T: ValueRepr> ValueId<T> {
    fn from_raw_id(id: RawValueId) -> Self {
        Self {
            id: id.into(),
            _marker: PhantomData,
        }
    }

    /// Returns the instruction index in the tape.
    pub fn index(self) -> usize {
        self.id.as_usize()
    }

    pub fn as_erased(self) -> AnyValueId {
        AnyValueId {
            id: self.id,
            ty: T::TYPE,
        }
    }
}

impl<T> From<ValueId<T>> for RawValueId {
    fn from(value: ValueId<T>) -> Self {
        value.id
    }
}

impl fmt::Debug for ValueId<i32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ValueId<i32>({})", self.id.0)
    }
}

impl fmt::Debug for ValueId<bool> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ValueId<bool>({})", self.id.0)
    }
}

impl fmt::Debug for ValueId<f32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ValueId<f32>({})", self.id.0)
    }
}

#[derive(Copy, Clone)]
pub struct ExtConstId<T> {
    pub id: u32,
    _marker: PhantomData<fn() -> T>,
}

#[derive(Copy, Clone)]
pub enum ConstSlot<T> {
    Inline(T),
    Ext(ExtConstId<T>),
}

impl<T> ConstSlot<T> {
    pub fn unwrap_inline(self) -> T {
        match self {
            ConstSlot::Inline(value) => value,
            ConstSlot::Ext(_) => panic!("not an inline constant"),
        }
    }
}

impl From<i32> for ConstSlot<i32> {
    fn from(value: i32) -> Self {
        Self::Inline(value)
    }
}

impl From<bool> for ConstSlot<bool> {
    fn from(value: bool) -> Self {
        Self::Inline(value)
    }
}

impl From<f32> for ConstSlot<f32> {
    fn from(value: f32) -> Self {
        Self::Inline(value)
    }
}

impl<T: ValueRepr> Debug for ConstSlot<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Inline(v) => write!(f, "ConstSlot<{}>({v})", T::DEBUG_NAME),
            Self::Ext(id) => write!(f, "ConstSlot<{}>(id = {})", T::DEBUG_NAME, id.id),
        }
    }
}

/// A value id whose type is only known at runtime
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct AnyValueId {
    pub(super) id: RawValueId,
    pub ty: ValueType,
}

impl AnyValueId {
    pub fn index(self) -> usize {
        self.id.as_usize()
    }

    pub fn as_typed<T: ValueRepr>(self) -> Option<ValueId<T>> {
        (self.ty == T::TYPE).then(|| ValueId::from_raw_id(self.id))
    }
}

impl<T: ValueRepr> From<ValueId<T>> for AnyValueId {
    fn from(value: ValueId<T>) -> Self {
        Self {
            id: value.id,
            ty: T::TYPE,
        }
    }
}

impl From<AnyValueId> for RawValueId {
    fn from(value: AnyValueId) -> Self {
        value.id
    }
}

/// A value id in a tape under construction
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct NewValueId<T> {
    pub(super) id: RawValueId,
    _marker: PhantomData<fn() -> T>,
}

impl<T: ValueRepr> NewValueId<T> {
    pub(super) fn from_raw_id(id: impl Into<RawValueId>) -> Self {
        Self {
            id: id.into(),
            _marker: PhantomData,
        }
    }

    pub(super) fn from_index(index: usize) -> Self {
        Self::from_raw_id(RawValueId::new(index))
    }

    pub(super) fn commit(self) -> ValueId<T> {
        ValueId::from_raw_id(self.id)
    }

    /// Returns the instruction index in the tape.
    pub fn index(self) -> usize {
        self.id.as_usize()
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct ParamIndex(pub u8);

impl ParamIndex {
    pub(crate) fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl From<u8> for ParamIndex {
    fn from(value: u8) -> Self {
        Self(value)
    }
}

#[derive(Copy, Clone, Debug)]
pub enum Instr {
    // Constants
    I32Const(ConstSlot<i32>),
    BoolConst(ConstSlot<bool>),
    F32Const(ConstSlot<f32>),

    // Params
    I32Param(ParamIndex),
    BoolParam(ParamIndex),
    F32Param(ParamIndex),

    // Copies
    I32Copy(ValueId<i32>),
    BoolCopy(ValueId<bool>),
    F32Copy(ValueId<f32>),

    // `i32` math operations
    I32Add(ValueId<i32>, ValueId<i32>),
    I32Sub(ValueId<i32>, ValueId<i32>),
    I32Mul(ValueId<i32>, ValueId<i32>),

    // `i32` comparison operations
    I32Eq(ValueId<i32>, ValueId<i32>),
    I32Ne(ValueId<i32>, ValueId<i32>),
    I32Lt(ValueId<i32>, ValueId<i32>),
    I32Le(ValueId<i32>, ValueId<i32>),
    I32Gt(ValueId<i32>, ValueId<i32>),
    I32Ge(ValueId<i32>, ValueId<i32>),

    // Logical operations
    Not(ValueId<bool>),
    And(ValueId<bool>, ValueId<bool>),
    Or(ValueId<bool>, ValueId<bool>),
    Xor(ValueId<bool>, ValueId<bool>),

    // Casts
    I32FromBool(ValueId<bool>),
    F32FromI32(ValueId<i32>),
    F32FromBool(ValueId<bool>),

    // `f32` unary math operations
    F32Neg(ValueId<f32>),
    F32Abs(ValueId<f32>),
    F32Sign(ValueId<f32>),
    F32Floor(ValueId<f32>),
    F32Exp(ValueId<f32>),
    F32Ln(ValueId<f32>),
    F32Lg(ValueId<f32>),
    F32Sin(ValueId<f32>),
    F32Cos(ValueId<f32>),
    F32Tan(ValueId<f32>),
    F32Cot(ValueId<f32>),

    // `f32` binary math operations
    F32Add(ValueId<f32>, ValueId<f32>),
    F32Sub(ValueId<f32>, ValueId<f32>),
    F32Mul(ValueId<f32>, ValueId<f32>),
    F32Div(ValueId<f32>, ValueId<f32>),
    F32Rem(ValueId<f32>, ValueId<f32>),
    F32Min(ValueId<f32>, ValueId<f32>),
    F32Max(ValueId<f32>, ValueId<f32>),
    F32Powf(ValueId<f32>, ValueId<f32>),
    F32Powi(ValueId<f32>, ValueId<i32>),

    // `f32` comparison operations
    F32Eq(ValueId<f32>, ValueId<f32>),
    F32Ne(ValueId<f32>, ValueId<f32>),
    F32Lt(ValueId<f32>, ValueId<f32>),
    F32Le(ValueId<f32>, ValueId<f32>),
    F32Gt(ValueId<f32>, ValueId<f32>),
    F32Ge(ValueId<f32>, ValueId<f32>),

    // Degenerate value handling
    F32IsPoison(ValueId<f32>),

    // Branchless select (cond, v_true, v_false)
    I32Sel(ValueId<bool>, ValueId<i32>, ValueId<i32>),
    F32Sel(ValueId<bool>, ValueId<f32>, ValueId<f32>),
}

impl Instr {
    pub fn result_ty(&self) -> ValueType {
        match self {
            Instr::I32Const(_)
            | Instr::I32Param(_)
            | Instr::I32Copy(_)
            | Instr::I32Add(..)
            | Instr::I32Sub(..)
            | Instr::I32Mul(..)
            | Instr::I32FromBool(_)
            | Instr::I32Sel(..) => ValueType::I32,

            Instr::BoolConst(_)
            | Instr::BoolParam(_)
            | Instr::BoolCopy(_)
            | Instr::I32Eq(..)
            | Instr::I32Ne(..)
            | Instr::I32Lt(..)
            | Instr::I32Le(..)
            | Instr::I32Gt(..)
            | Instr::I32Ge(..)
            | Instr::Not(_)
            | Instr::And(..)
            | Instr::Or(..)
            | Instr::Xor(..)
            | Instr::F32Eq(..)
            | Instr::F32Ne(..)
            | Instr::F32Lt(..)
            | Instr::F32Le(..)
            | Instr::F32Gt(..)
            | Instr::F32Ge(..)
            | Instr::F32IsPoison(_) => ValueType::Bool,

            Instr::F32Const(_)
            | Instr::F32Param(_)
            | Instr::F32Copy(_)
            | Instr::F32FromI32(_)
            | Instr::F32FromBool(_)
            | Instr::F32Sel(..)
            | Instr::F32Neg(_)
            | Instr::F32Abs(_)
            | Instr::F32Sign(_)
            | Instr::F32Floor(_)
            | Instr::F32Add(..)
            | Instr::F32Sub(..)
            | Instr::F32Mul(..)
            | Instr::F32Div(..)
            | Instr::F32Rem(..)
            | Instr::F32Min(..)
            | Instr::F32Max(..)
            | Instr::F32Powf(..)
            | Instr::F32Powi(..)
            | Instr::F32Exp(_)
            | Instr::F32Ln(_)
            | Instr::F32Lg(_)
            | Instr::F32Sin(_)
            | Instr::F32Cos(_)
            | Instr::F32Tan(_)
            | Instr::F32Cot(_) => ValueType::F32,
        }
    }

    pub fn sources(self) -> impl Iterator<Item = AnyValueId> {
        let ids: [Option<AnyValueId>; 3] = match self {
            Instr::I32Const(_)
            | Instr::BoolConst(_)
            | Instr::F32Const(_)
            | Instr::I32Param(_)
            | Instr::BoolParam(_)
            | Instr::F32Param(_) => [None; 3],

            Instr::I32Copy(v) | Instr::F32FromI32(v) => [Some(v.as_erased()), None, None],

            Instr::BoolCopy(v) | Instr::Not(v) | Instr::I32FromBool(v) | Instr::F32FromBool(v) => {
                [Some(v.as_erased()), None, None]
            }

            Instr::F32Copy(v)
            | Instr::F32Neg(v)
            | Instr::F32Abs(v)
            | Instr::F32Sign(v)
            | Instr::F32Floor(v)
            | Instr::F32Exp(v)
            | Instr::F32Ln(v)
            | Instr::F32Lg(v)
            | Instr::F32Sin(v)
            | Instr::F32Cos(v)
            | Instr::F32Tan(v)
            | Instr::F32Cot(v)
            | Instr::F32IsPoison(v) => [Some(v.as_erased()), None, None],

            Instr::I32Add(lhs, rhs)
            | Instr::I32Sub(lhs, rhs)
            | Instr::I32Mul(lhs, rhs)
            | Instr::I32Eq(lhs, rhs)
            | Instr::I32Ne(lhs, rhs)
            | Instr::I32Lt(lhs, rhs)
            | Instr::I32Le(lhs, rhs)
            | Instr::I32Gt(lhs, rhs)
            | Instr::I32Ge(lhs, rhs) => [Some(lhs.as_erased()), Some(rhs.as_erased()), None],

            Instr::And(lhs, rhs) | Instr::Or(lhs, rhs) | Instr::Xor(lhs, rhs) => {
                [Some(lhs.as_erased()), Some(rhs.as_erased()), None]
            }

            Instr::F32Add(lhs, rhs)
            | Instr::F32Sub(lhs, rhs)
            | Instr::F32Mul(lhs, rhs)
            | Instr::F32Div(lhs, rhs)
            | Instr::F32Rem(lhs, rhs)
            | Instr::F32Min(lhs, rhs)
            | Instr::F32Max(lhs, rhs)
            | Instr::F32Powf(lhs, rhs)
            | Instr::F32Eq(lhs, rhs)
            | Instr::F32Ne(lhs, rhs)
            | Instr::F32Lt(lhs, rhs)
            | Instr::F32Le(lhs, rhs)
            | Instr::F32Gt(lhs, rhs)
            | Instr::F32Ge(lhs, rhs) => [Some(lhs.as_erased()), Some(rhs.as_erased()), None],

            Instr::F32Powi(lhs, rhs) => [Some(lhs.as_erased()), Some(rhs.as_erased()), None],

            Instr::I32Sel(cond, v_true, v_false) => [
                Some(cond.as_erased()),
                Some(v_true.as_erased()),
                Some(v_false.as_erased()),
            ],
            Instr::F32Sel(cond, v_true, v_false) => [
                Some(cond.as_erased()),
                Some(v_true.as_erased()),
                Some(v_false.as_erased()),
            ],
        };

        ids.into_iter().flatten()
    }
}
