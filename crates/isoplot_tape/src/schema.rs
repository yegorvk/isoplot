use std::{fmt, marker::PhantomData};

mod seal {
    pub trait Sealed {}
}
pub(crate) use seal::Sealed;

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum ValueType {
    I32,
    Bool,
    F32,
}

impl fmt::Display for ValueType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValueType::I32 => f.write_str("i32"),
            ValueType::Bool => f.write_str("bool"),
            ValueType::F32 => f.write_str("f32"),
        }
    }
}

pub unsafe trait Schema: Sealed {
    /// Returns the number of fields defiened for this schema.
    const NUM_FIELDS: usize;

    /// Returns the type of the field with the specified index.
    fn field_ty(index: usize) -> ValueType;

    fn field_tys() -> impl ExactSizeIterator<Item = ValueType> {
        (0..Self::NUM_FIELDS).map(|i| Self::field_ty(i))
    }
}

pub struct Slot<T> {
    _marker: (!, PhantomData<fn() -> T>),
}

impl Sealed for Slot<i32> {}

unsafe impl Schema for Slot<i32> {
    const NUM_FIELDS: usize = 1;

    fn field_ty(index: usize) -> ValueType {
        assert!(index == 0, "invalid field index");
        ValueType::I32
    }
}

impl Sealed for Slot<bool> {}

unsafe impl Schema for Slot<bool> {
    const NUM_FIELDS: usize = 1;

    fn field_ty(index: usize) -> ValueType {
        assert!(index == 0, "invalid field index");
        ValueType::Bool
    }
}

impl Sealed for Slot<f32> {}

unsafe impl Schema for Slot<f32> {
    const NUM_FIELDS: usize = 1;

    fn field_ty(index: usize) -> ValueType {
        assert!(index == 0, "invalid field index");
        ValueType::F32
    }
}

impl<const N: usize, S: Schema> Sealed for [S; N] {}

unsafe impl<const N: usize, S: Schema> Schema for [S; N] {
    const NUM_FIELDS: usize = S::NUM_FIELDS.strict_mul(N);

    fn field_ty(index: usize) -> ValueType {
        assert!(index < Self::NUM_FIELDS, "invalid field index");
        S::field_ty(index % S::NUM_FIELDS)
    }
}

pub trait MetaSchema: Schema {
    type With<I32, Bool, F32>;
}

impl MetaSchema for Slot<i32> {
    type With<I32, Bool, F32> = I32;
}

impl MetaSchema for Slot<bool> {
    type With<I32, Bool, F32> = Bool;
}

impl MetaSchema for Slot<f32> {
    type With<I32, Bool, F32> = F32;
}

impl<const N: usize, S: MetaSchema> MetaSchema for [S; N] {
    type With<I32, Bool, F32> = [S::With<I32, Bool, F32>; N];
}
