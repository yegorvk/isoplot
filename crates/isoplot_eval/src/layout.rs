use core::slice;
use std::mem::{self, MaybeUninit};

use isoplot_tape::{Dual, Interval, Schema, Slot, ValueType};

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct Tile<T, const N: usize> {
    pub values: [T; N],
}

impl<const N: usize, T> Tile<T, N> {
    #[inline]
    pub fn new(values: impl Into<[T; N]>) -> Self {
        Self {
            values: values.into(),
        }
    }

    #[inline]
    pub fn to_array(self) -> [T; N] {
        self.values
    }
}

impl<T> From<T> for Tile<T, 1> {
    #[inline]
    fn from(value: T) -> Self {
        Self { values: [value] }
    }
}

pub unsafe trait Layout<const TILE_LEN: usize = 1>: Copy {
    /// The corresponding schema type
    type Schema: Schema;

    const NUM_FIELDS: usize = Self::Schema::NUM_FIELDS;

    /// Returns the memory offset of the field with the specified index.
    fn field_offset(index: usize) -> usize;

    fn field_offsets() -> impl ExactSizeIterator<Item = usize> {
        (0..Self::Schema::NUM_FIELDS).map(|i| Self::field_offset(i))
    }

    fn get_i32(&self, index: usize) -> [i32; TILE_LEN] {
        assert_eq!(Self::Schema::field_ty(index), ValueType::I32);
        unsafe { field_ptr(self as *const Self, index).read() }
    }

    fn get_f32(&self, index: usize) -> [f32; TILE_LEN] {
        assert_eq!(Self::Schema::field_ty(index), ValueType::F32);
        unsafe { field_ptr(self as *const Self, index).read() }
    }
}

pub unsafe trait LayoutCompatible<L: Layout<TILE_LEN>, const TILE_LEN: usize = 1>:
    Copy
{
    #[inline]
    fn cast(self) -> L {
        unsafe { (&self as *const Self).cast::<L>().read() }
    }

    #[inline]
    fn cast_from(layout: L) -> Self {
        unsafe { (&layout as *const L).cast::<Self>().read() }
    }
}

unsafe impl LayoutCompatible<i32> for i32 {}
unsafe impl LayoutCompatible<f32> for f32 {}

unsafe impl<const TILE_LEN: usize> LayoutCompatible<Tile<i32, TILE_LEN>, TILE_LEN>
    for Tile<i32, TILE_LEN>
{
}
unsafe impl<const TILE_LEN: usize> LayoutCompatible<Tile<f32, TILE_LEN>, TILE_LEN>
    for Tile<f32, TILE_LEN>
{
}

unsafe impl<const TILE_LEN: usize> LayoutCompatible<Tile<i32, TILE_LEN>, TILE_LEN>
    for [i32; TILE_LEN]
{
}
unsafe impl<const TILE_LEN: usize> LayoutCompatible<Tile<f32, TILE_LEN>, TILE_LEN>
    for [f32; TILE_LEN]
{
}

unsafe impl LayoutCompatible<f32> for Tile<f32, 1> {}
unsafe impl LayoutCompatible<Tile<f32, 1>> for f32 {}

unsafe impl<const TILE_LEN: usize, const N: usize, T, L: Layout<TILE_LEN>>
    LayoutCompatible<[L; N], TILE_LEN> for [T; N]
where
    T: LayoutCompatible<L, TILE_LEN>,
{
}

unsafe impl<const TILE_LEN: usize, const N: usize, T, L: Layout<TILE_LEN>>
    LayoutCompatible<Dual<L, N>, TILE_LEN> for Dual<T, N>
where
    T: LayoutCompatible<L, TILE_LEN>,
{
}

unsafe impl<const TILE_LEN: usize, T, L: Layout<TILE_LEN>> LayoutCompatible<Interval<L>, TILE_LEN>
    for Interval<T>
where
    T: LayoutCompatible<L, TILE_LEN>,
{
}

pub(crate) unsafe trait WriteLayout<const TILE_LEN: usize> {
    fn write_i32(&mut self, index: usize, value: [i32; TILE_LEN]);
    fn write_f32(&mut self, index: usize, value: [f32; TILE_LEN]);
}

unsafe impl<L: Layout<TILE_LEN>, const TILE_LEN: usize> WriteLayout<TILE_LEN> for MaybeUninit<L> {
    fn write_i32(&mut self, index: usize, value: [i32; TILE_LEN]) {
        assert_eq!(L::Schema::field_ty(index), ValueType::I32);
        unsafe { field_mut_ptr(self as *mut MaybeUninit<L> as *mut L, index).write(value) }
    }

    fn write_f32(&mut self, index: usize, value: [f32; TILE_LEN]) {
        assert_eq!(L::Schema::field_ty(index), ValueType::F32);
        unsafe { field_mut_ptr(self as *mut MaybeUninit<L> as *mut L, index).write(value) }
    }
}

unsafe fn field_ptr<L, T, const TILE_LEN: usize>(
    ptr: *const L,
    index: usize,
) -> *const [T; TILE_LEN]
where
    L: Layout<TILE_LEN>,
{
    unsafe { ptr.byte_add(L::field_offset(index)).cast::<[T; TILE_LEN]>() }
}

unsafe fn field_mut_ptr<L, T, const TILE_LEN: usize>(
    ptr: *mut L,
    index: usize,
) -> *mut [T; TILE_LEN]
where
    L: Layout<TILE_LEN>,
{
    unsafe { ptr.byte_add(L::field_offset(index)).cast::<[T; TILE_LEN]>() }
}

unsafe impl Layout for i32 {
    type Schema = Slot<i32>;

    fn field_offset(index: usize) -> usize {
        assert_eq!(index, 0);
        0
    }
}

unsafe impl Layout for f32 {
    type Schema = Slot<f32>;

    fn field_offset(index: usize) -> usize {
        assert_eq!(index, 0);
        0
    }
}

unsafe impl<const TILE_LEN: usize> Layout<TILE_LEN> for Tile<i32, TILE_LEN> {
    type Schema = Slot<i32>;

    fn field_offset(index: usize) -> usize {
        assert_eq!(index, 0);
        0
    }
}

unsafe impl<const TILE_LEN: usize> Layout<TILE_LEN> for Tile<f32, TILE_LEN> {
    type Schema = Slot<f32>;

    fn field_offset(index: usize) -> usize {
        assert_eq!(index, 0);
        0
    }
}

unsafe impl<const TILE_LEN: usize, const N: usize, L> Layout<TILE_LEN> for [L; N]
where
    L: Layout<TILE_LEN>,
{
    type Schema = [L::Schema; N];

    fn field_offset(index: usize) -> usize {
        assert!(index < Self::Schema::NUM_FIELDS);
        let base_offset = size_of::<L>().strict_mul(index / L::NUM_FIELDS);
        base_offset.strict_add(L::field_offset(index % L::NUM_FIELDS))
    }
}

unsafe impl<const TILE_LEN: usize, const N: usize, L> Layout<TILE_LEN> for Dual<L, N>
where
    L: Layout<TILE_LEN>,
{
    type Schema = Dual<L::Schema, N>;

    fn field_offset(index: usize) -> usize {
        assert!(index < Self::Schema::NUM_FIELDS);
        if index < L::NUM_FIELDS {
            mem::offset_of!(Dual::<L, N>, value).strict_add(L::field_offset(index))
        } else {
            mem::offset_of!(Dual::<L, N>, der)
                .strict_add(<[L; N]>::field_offset(index - L::NUM_FIELDS))
        }
    }
}

unsafe impl<const TILE_LEN: usize, L> Layout<TILE_LEN> for Interval<L>
where
    L: Layout<TILE_LEN>,
{
    type Schema = Interval<L::Schema>;

    fn field_offset(index: usize) -> usize {
        assert!(index < Self::Schema::NUM_FIELDS);
        if index < L::NUM_FIELDS {
            mem::offset_of!(Interval::<L>, min).strict_add(L::field_offset(index))
        } else {
            mem::offset_of!(Interval::<L>, max).strict_add(L::field_offset(index - L::NUM_FIELDS))
        }
    }
}
