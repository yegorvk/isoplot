use fearless_simd::Simd;

use crate::layout::{Layout, LayoutCompatible};
use std::{iter, mem::MaybeUninit};

pub trait Kernel<I: Layout<TILE_LEN>, R: Layout<TILE_LEN>, const TILE_LEN: usize = 1> {
    type Evaluator<'a>: Evaluate<I, R, TILE_LEN>
    where
        Self: 'a;

    /// Creates an evaluator instance for this kernel.
    fn evaluator(&self) -> Self::Evaluator<'_>;
}

impl<const TILE_LEN: usize, I: Layout<TILE_LEN>, R: Layout<TILE_LEN>, K: Kernel<I, R, TILE_LEN>>
    Kernel<I, R, TILE_LEN> for &K
{
    type Evaluator<'a>
        = <K as Kernel<I, R, TILE_LEN>>::Evaluator<'a>
    where
        Self: 'a;

    fn evaluator(&self) -> Self::Evaluator<'_> {
        <K>::evaluator(self)
    }
}

pub unsafe trait Evaluate<I: Layout<TILE_LEN>, R: Layout<TILE_LEN>, const TILE_LEN: usize = 1> {
    /// Evaluates the kernel with the given input.
    fn evaluate<T, B>(&self, params: T) -> B
    where
        T: LayoutCompatible<I, TILE_LEN>,
        B: LayoutCompatible<R, TILE_LEN>;

    #[inline]
    fn evaluate_batch_with<T, B, F>(&self, params: &[T], out: &mut [MaybeUninit<B>], mut f: F)
    where
        T: LayoutCompatible<I, TILE_LEN>,
        B: LayoutCompatible<R, TILE_LEN>,
        F: FnMut(T) -> T,
    {
        assert_eq!(
            params.len(),
            out.len(),
            "input and output buffer length mismatch"
        );

        for (elem, out) in iter::zip(params, out) {
            out.write(self.evaluate::<T, B>(f(*elem)));
        }
    }

    #[inline(always)]
    fn evaluate_batch_with_s<S: Simd, T, B, F>(
        &self,
        simd: S,
        params: &[T],
        out: &mut [MaybeUninit<B>],
        mut f: F,
    ) where
        T: LayoutCompatible<I, TILE_LEN>,
        B: LayoutCompatible<R, TILE_LEN>,
        F: FnMut(S, T) -> T,
    {
        self.evaluate_batch_with(params, out, |v| f(simd, v));
    }
}

unsafe impl<
    const TILE_LEN: usize,
    I: Layout<TILE_LEN>,
    R: Layout<TILE_LEN>,
    E: Evaluate<I, R, TILE_LEN>,
> Evaluate<I, R, TILE_LEN> for &E
{
    #[inline]
    fn evaluate<T, B>(&self, params: T) -> B
    where
        T: LayoutCompatible<I, TILE_LEN>,
        B: LayoutCompatible<R, TILE_LEN>,
    {
        <E>::evaluate(self, params)
    }

    #[inline]
    fn evaluate_batch_with<T, B, F>(&self, params: &[T], out: &mut [MaybeUninit<B>], f: F)
    where
        T: LayoutCompatible<I, TILE_LEN>,
        B: LayoutCompatible<R, TILE_LEN>,
        F: FnMut(T) -> T,
    {
        <E>::evaluate_batch_with(&self, params, out, f);
    }

    #[inline(always)]
    fn evaluate_batch_with_s<S: Simd, T, B, F>(
        &self,
        simd: S,
        params: &[T],
        out: &mut [MaybeUninit<B>],
        f: F,
    ) where
        T: LayoutCompatible<I, TILE_LEN>,
        B: LayoutCompatible<R, TILE_LEN>,
        F: FnMut(S, T) -> T,
    {
        <E>::evaluate_batch_with_s(self, simd, params, out, f);
    }
}
