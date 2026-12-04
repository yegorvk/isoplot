use crate::layout::Layout;
use std::{iter, mem::MaybeUninit};

pub trait Kernel<I: Layout, R: Layout> {
    type Evaluator<'a>: Evaluate<I, R>
    where
        Self: 'a;

    /// Creates an evaluator instance for this kernel.
    fn evaluator(&self) -> Self::Evaluator<'_>;
}

impl<I: Layout, R: Layout, K: Kernel<I, R>> Kernel<I, R> for &K {
    type Evaluator<'a>
        = <K as Kernel<I, R>>::Evaluator<'a>
    where
        Self: 'a;

    fn evaluator(&self) -> Self::Evaluator<'_> {
        <K>::evaluator(self)
    }
}

pub unsafe trait Evaluate<I: Layout, R: Layout> {
    /// Evaluates the kernel with the given input.
    fn evaluate(&self, params: I) -> R;

    #[inline]
    fn evaluate_batch(&self, params: &[I], out: &mut [MaybeUninit<R>]) {
        assert_eq!(
            params.len(),
            out.len(),
            "input and output buffer length mismatch"
        );

        for (elem, out) in iter::zip(params, out) {
            out.write(self.evaluate(*elem));
        }
    }
}

unsafe impl<I: Layout, R: Layout, E: Evaluate<I, R>> Evaluate<I, R> for &E {
    #[inline]
    fn evaluate(&self, params: I) -> R {
        <E>::evaluate(self, params)
    }
}
