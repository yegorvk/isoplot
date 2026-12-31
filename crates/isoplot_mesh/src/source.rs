use isoplot_math::Vec3;
use std::array;

use crate::simd::{BMask8, WriteBuf, WriteBufExt};

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum RegionType {
    Empty,
    Cont,
    Discont,
}

#[derive(Copy, Clone, Debug)]
pub struct RegionTypeB {
    pub empty_mask: BMask8,
    pub cont_mask: BMask8,
}

/// Describes an arbitrary scalar field.
pub trait ScalarField {
    /// Samples the scalar field at the specified point.
    fn sample(&self, point: Vec3<f32>) -> f32;

    /// Samples the scalar field normal at the specified point.
    fn sample_normal(&self, point: Vec3<f32>) -> Vec3<f32>;

    /// Returns whether the interval `[start, end]` might contain discontinuities.
    #[inline]
    fn contains_discont(&self, start: Vec3<f32>, end: Vec3<f32>) -> bool {
        _ = (start, end);
        false
    }

    /// Returns `true` *only if* the given region is flat.
    ///
    /// A region is considered flat when it does not need to be further
    /// subdivided. That is, it is always allowed to return `false`.
    #[inline]
    fn is_flat(&self, min: Vec3<f32>, size: f32) -> bool {
        _ = (min, size);
        false
    }

    #[inline]
    fn classify_region(&self, min: Vec3<f32>, size: f32) -> RegionType {
        _ = (min, size);
        RegionType::Discont
    }

    #[inline]
    fn sample_batch<'out, B>(&self, offset: Vec3<f32>, points: &[Vec3<[f32; 8]>], out: B)
    where
        B: WriteBuf<'out, Item = [f32; 8]>,
    {
        out.write_all_with(|out| {
            out.write_from_iter(points.iter().map(|p| {
                array::from_fn(|i| {
                    let p = Vec3::new(p.x[i], p.y[i], p.z[i]);
                    self.sample(p + offset)
                })
            }));
        });
    }

    #[inline]
    fn classify_region_batch<'out, B>(
        &self,
        offset: Vec3<f32>,
        min_size: &[(Vec3<[f32; 8]>, [f32; 8])],
        out: B,
    ) where
        B: WriteBuf<'out, Item = RegionTypeB>,
    {
        out.write_all_with(|out| {
            out.write_from_iter(min_size.iter().map(|(p, s)| {
                let ty: [_; 8] = array::from_fn(|i| {
                    let p = offset + Vec3::new(p.x[i], p.y[i], p.z[i]);
                    self.classify_region(p, s[i])
                });

                RegionTypeB {
                    empty_mask: BMask8::from_fn(|i| ty[i] == RegionType::Empty),
                    cont_mask: BMask8::from_fn(|i| ty[i] == RegionType::Cont),
                }
            }));
        });
    }

    #[inline]
    fn is_flat_batch<'out, B>(
        &self,
        offset: Vec3<f32>,
        min_size: &[(Vec3<[f32; 8]>, [f32; 8])],
        out: B,
    ) where
        B: WriteBuf<'out, Item = BMask8>,
    {
        out.write_all_with(|out| {
            out.write_from_iter(min_size.iter().map(|(p, s)| {
                BMask8::from_fn(|i| {
                    let i = i as usize;
                    let p = offset + Vec3::new(p.x[i], p.y[i], p.z[i]);
                    self.is_flat(p, s[i])
                })
            }));
        });
    }

    #[inline]
    fn contains_discont_batch<'out, B>(
        &self,
        offset: Vec3<f32>,
        endpoints: &[[Vec3<[f32; 8]>; 2]],
        out: B,
    ) where
        B: WriteBuf<'out, Item = BMask8>,
    {
        out.write_all_with(|out| {
            out.write_from_iter(endpoints.iter().map(|endpoints| {
                BMask8::from_fn(|i| {
                    let i = i as usize;

                    let [a, b] = array::from_fn(|j| {
                        offset + Vec3::new(endpoints[j].x[i], endpoints[j].y[i], endpoints[j].z[i])
                    });

                    self.contains_discont(a, b)
                })
            }));
        });
    }

    #[inline]
    fn translated(self, offset: Vec3<f32>) -> Translate<Self>
    where
        Self: Sized,
    {
        Translate {
            field: self,
            offset,
        }
    }
}

impl<S: ?Sized + ScalarField> ScalarField for &S {
    #[inline]
    fn sample(&self, point: Vec3<f32>) -> f32 {
        <S as ScalarField>::sample(self, point)
    }

    #[inline]
    fn sample_normal(&self, point: Vec3<f32>) -> Vec3<f32> {
        <S as ScalarField>::sample_normal(self, point)
    }

    #[inline]
    fn classify_region(&self, min: Vec3<f32>, size: f32) -> RegionType {
        <S as ScalarField>::classify_region(*self, min, size)
    }

    #[inline]
    fn is_flat(&self, min: Vec3<f32>, size: f32) -> bool {
        <S as ScalarField>::is_flat(self, min, size)
    }

    #[inline]
    fn contains_discont(&self, start: Vec3<f32>, end: Vec3<f32>) -> bool {
        <S as ScalarField>::contains_discont(self, start, end)
    }

    #[inline(always)]
    fn sample_batch<'out, B>(&self, offset: Vec3<f32>, points: &[Vec3<[f32; 8]>], out: B)
    where
        B: WriteBuf<'out, Item = [f32; 8]>,
    {
        <S as ScalarField>::sample_batch(self, offset, points, out)
    }

    #[inline(always)]
    fn classify_region_batch<'out, B>(
        &self,
        offset: Vec3<f32>,
        min_size: &[(Vec3<[f32; 8]>, [f32; 8])],
        out: B,
    ) where
        B: WriteBuf<'out, Item = RegionTypeB>,
    {
        <S as ScalarField>::classify_region_batch(*self, offset, min_size, out);
    }

    #[inline(always)]
    fn is_flat_batch<'out, B>(
        &self,
        offset: Vec3<f32>,
        min_size: &[(Vec3<[f32; 8]>, [f32; 8])],
        out: B,
    ) where
        B: WriteBuf<'out, Item = BMask8>,
    {
        <S as ScalarField>::is_flat_batch(self, offset, min_size, out);
    }

    #[inline(always)]
    fn contains_discont_batch<'out, B>(
        &self,
        offset: Vec3<f32>,
        endpoints: &[[Vec3<[f32; 8]>; 2]],
        out: B,
    ) where
        B: WriteBuf<'out, Item = BMask8>,
    {
        <S as ScalarField>::contains_discont_batch(self, offset, endpoints, out);
    }
}

pub struct Translate<S> {
    field: S,
    offset: Vec3<f32>,
}

impl<S> Translate<S> {
    pub fn new(field: S, offset: Vec3<f32>) -> Self {
        Self { field, offset }
    }
}

impl<S: ScalarField> ScalarField for Translate<S> {
    #[inline]
    fn sample(&self, point: Vec3<f32>) -> f32 {
        self.field.sample(point + self.offset)
    }

    #[inline]
    fn sample_normal(&self, point: Vec3<f32>) -> Vec3<f32> {
        self.field.sample_normal(point + self.offset)
    }

    #[inline]
    fn classify_region(&self, min: Vec3<f32>, size: f32) -> RegionType {
        self.field.classify_region(min + self.offset, size)
    }

    #[inline]
    fn is_flat(&self, min: Vec3<f32>, size: f32) -> bool {
        self.field.is_flat(min + self.offset, size)
    }

    #[inline]
    fn contains_discont(&self, start: Vec3<f32>, end: Vec3<f32>) -> bool {
        self.field
            .contains_discont(start + self.offset, end + self.offset)
    }

    #[inline(always)]
    fn sample_batch<'out, B>(&self, offset: Vec3<f32>, points: &[Vec3<[f32; 8]>], out: B)
    where
        B: WriteBuf<'out, Item = [f32; 8]>,
    {
        self.field.sample_batch(offset + self.offset, points, out);
    }

    #[inline(always)]
    fn classify_region_batch<'out, B>(
        &self,
        offset: Vec3<f32>,
        min_size: &[(Vec3<[f32; 8]>, [f32; 8])],
        out: B,
    ) where
        B: WriteBuf<'out, Item = RegionTypeB>,
    {
        self.field
            .classify_region_batch(offset + self.offset, min_size, out);
    }

    #[inline(always)]
    fn is_flat_batch<'out, B>(
        &self,
        offset: Vec3<f32>,
        min_size: &[(Vec3<[f32; 8]>, [f32; 8])],
        out: B,
    ) where
        B: WriteBuf<'out, Item = BMask8>,
    {
        self.field
            .is_flat_batch(offset + self.offset, min_size, out)
    }

    #[inline(always)]
    fn contains_discont_batch<'out, B>(
        &self,
        offset: Vec3<f32>,
        endpoints: &[[Vec3<[f32; 8]>; 2]],
        out: B,
    ) where
        B: WriteBuf<'out, Item = BMask8>,
    {
        self.field
            .contains_discont_batch(offset + self.offset, endpoints, out)
    }
}
