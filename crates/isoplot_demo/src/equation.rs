use std::array;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use std::iter;

use fearless_simd::{Level, Simd, SimdBase, SimdFloat, SimdMask, dispatch, f32x8, mask32x8};
use isoplot_eval::{Cranelift, Evaluate, Fallback, Kernel, Layout, Tile};
use isoplot_expr::{CompileError, Diagnostic, compile_to_tape};
use isoplot_math::{Vec3, Vec3S};
use isoplot_mesh::{BMask8, NormalField, ScalarField, WriteBuf};
use isoplot_tape::{Dual, Interval, Slot, Tape, ValueType};

use crate::plot::PlotSource;

const MIN_NORMAL_ALIGNMENT: f32 = 0.98;
const TOLERANCE: f32 = 1e-6;

pub struct Equation {
    f: Tape<[Slot<f32>; 3], Slot<f32>>,
    n: Tape<[Slot<f32>; 3], Dual<Slot<f32>, 3>>,
    i_f: Tape<[Interval<Slot<f32>>; 3], Interval<Slot<f32>>>,
    i_n: Tape<[Interval<Slot<f32>>; 3], Dual<Interval<Slot<f32>>, 3>>,
}

impl Equation {
    pub fn compile(expr: &str) -> Result<Self, CompileError> {
        let raw_tape = compile_to_tape(
            expr,
            &[
                ("x", ValueType::F32),
                ("y", ValueType::F32),
                ("z", ValueType::F32),
            ],
        )?;

        let f = Tape::new(raw_tape).unwrap();
        let n = f.lower_autodiff();

        let i_f = f.lower_interval();
        let i_n = n.lower_interval();

        Ok(Self { f, n, i_f, i_n })
    }

    #[allow(private_bounds)]
    pub fn source<B: Backend>(self) -> impl PlotSource {
        Source::<B> {
            f: B::new_kernel(&self.f),
            n: B::new_kernel(&self.n),
            i_f: B::new_kernel(&self.i_f),
            i_n: B::new_kernel(&self.i_n),
        }
    }

    #[allow(private_bounds)]
    pub fn simd_source<V: Backend<8>, S: Backend>(self) -> impl PlotSource {
        SimdSource::<V, S, 8> {
            f: S::new_kernel(&self.f),
            f_s: V::new_kernel(&self.f),
            n: S::new_kernel(&self.n),
            n_s: V::new_kernel(&self.n),
            i_f: S::new_kernel(&self.i_f),
            i_f_s: V::new_kernel(&self.i_f),
            i_n: S::new_kernel(&self.i_n),
            i_n_s: V::new_kernel(&self.i_n),
        }
    }
}

struct Source<B: Backend<TILE_LEN>, const TILE_LEN: usize = 1> {
    f: B::Kernel<[Tile<f32, TILE_LEN>; 3], Tile<f32, TILE_LEN>>,
    n: B::Kernel<[Tile<f32, TILE_LEN>; 3], Dual<Tile<f32, TILE_LEN>, 3>>,
    i_f: B::Kernel<[Interval<Tile<f32, TILE_LEN>>; 3], Interval<Tile<f32, TILE_LEN>>>,
    i_n: B::Kernel<[Interval<Tile<f32, TILE_LEN>>; 3], Dual<Interval<Tile<f32, TILE_LEN>>, 3>>,
}

impl<const TILE_LEN: usize, B: Backend<TILE_LEN>> PlotSource for Source<B, TILE_LEN>
where
    for<'a> Evaluator<'a, B, TILE_LEN>: NormalField,
{
    fn field<'a>(&'a self) -> impl NormalField + 'a {
        Evaluator::<'a, B, TILE_LEN> {
            f: self.f.evaluator(),
            n: self.n.evaluator(),
            i_f: self.i_f.evaluator(),
            i_n: self.i_n.evaluator(),
        }
    }
}

struct SimdSource<V: Backend<TILE_LEN>, S: Backend, const TILE_LEN: usize> {
    f: S::Kernel<[f32; 3], f32>,
    f_s: V::Kernel<[Tile<f32, TILE_LEN>; 3], Tile<f32, TILE_LEN>>,
    n: S::Kernel<[f32; 3], Dual<f32, 3>>,
    n_s: V::Kernel<[Tile<f32, TILE_LEN>; 3], Dual<Tile<f32, TILE_LEN>, 3>>,
    i_f: S::Kernel<[Interval<f32>; 3], Interval<f32>>,
    i_f_s: V::Kernel<[Interval<Tile<f32, TILE_LEN>>; 3], Interval<Tile<f32, TILE_LEN>>>,
    i_n: S::Kernel<[Interval<f32>; 3], Dual<Interval<f32>, 3>>,
    i_n_s: V::Kernel<[Interval<Tile<f32, TILE_LEN>>; 3], Dual<Interval<Tile<f32, TILE_LEN>>, 3>>,
}

impl<const TILE_LEN: usize, V: Backend<TILE_LEN>, S: Backend> PlotSource
    for SimdSource<V, S, TILE_LEN>
where
    for<'a> SimdEvaluator<'a, V, S, TILE_LEN>: NormalField,
{
    fn field<'a>(&'a self) -> impl NormalField + 'a {
        SimdEvaluator::<'a, V, S, TILE_LEN> {
            f: self.f.evaluator(),
            f_s: self.f_s.evaluator(),
            n: self.n.evaluator(),
            n_s: self.n_s.evaluator(),
            i_f: self.i_f.evaluator(),
            i_f_s: self.i_f_s.evaluator(),
            i_n: self.i_n.evaluator(),
            i_n_s: self.i_n_s.evaluator(),
        }
    }
}

type BackendEvaluator<'a, B, I, R, const TILE_LEN: usize = 1> =
    <<B as Backend<TILE_LEN>>::Kernel<I, R> as Kernel<I, R, TILE_LEN>>::Evaluator<'a>;

struct Evaluator<'a, B: Backend<TILE_LEN> + 'a, const TILE_LEN: usize = 1> {
    f: BackendEvaluator<'a, B, [Tile<f32, TILE_LEN>; 3], Tile<f32, TILE_LEN>, TILE_LEN>,
    n: BackendEvaluator<'a, B, [Tile<f32, TILE_LEN>; 3], Dual<Tile<f32, TILE_LEN>, 3>, TILE_LEN>,
    i_f: BackendEvaluator<
        'a,
        B,
        [Interval<Tile<f32, TILE_LEN>>; 3],
        Interval<Tile<f32, TILE_LEN>>,
        TILE_LEN,
    >,
    i_n: BackendEvaluator<
        'a,
        B,
        [Interval<Tile<f32, TILE_LEN>>; 3],
        Dual<Interval<Tile<f32, TILE_LEN>>, 3>,
        TILE_LEN,
    >,
}

impl<B: Backend> Evaluator<'_, B> {
    fn is_bounded(&self, a: Vec3<f32>, b: Vec3<f32>) -> bool {
        let range: Interval<f32> = self.i_f.evaluate(array::from_fn(|i| {
            Interval::<f32>::new(a[i].min(b[i]), a[i].max(b[i]))
        }));
        range.min.is_finite()
    }
}

impl<B: Backend> ScalarField for Evaluator<'_, B> {
    #[inline]
    fn sample(&self, point: Vec3<f32>) -> f32 {
        self.f.evaluate(point.to_array())
    }

    #[inline]
    fn may_contain_intersection(&self, start: Vec3<f32>, end: Vec3<f32>) -> bool {
        if self.is_bounded(start, end) {
            return true;
        }

        const MAX_ITERS: usize = 2;

        let (mut a, mut b) = (start, end);
        let mut v_a = self.sample(a);

        for _ in 0..MAX_ITERS {
            let m = (a + b) * 0.5;
            let v_m = self.sample(m);

            if v_m.is_sign_positive() == v_a.is_sign_positive() {
                (a, v_a) = (m, v_m);
            } else {
                b = m;
            }

            if self.is_bounded(a, b) {
                return true;
            }
        }

        false
    }

    #[inline]
    fn is_empty(&self, min: Vec3<f32>, size: f32) -> bool {
        let max = min + Vec3::splat(size);
        let bounds: Interval<f32> = self.i_f.evaluate([
            Interval::<f32>::new(min.x, max.x),
            Interval::<f32>::new(min.y, max.y),
            Interval::<f32>::new(min.z, max.z),
        ]);
        bounds.min.is_finite() && (bounds.min > TOLERANCE || bounds.max < -TOLERANCE)
    }

    #[inline]
    fn is_flat(&self, min: Vec3<f32>, size: f32) -> bool {
        let max = min + Vec3::splat(size);

        let [x, y, z] = self
            .i_n
            .evaluate::<_, Dual<Interval<f32>, 3>>([
                Interval::<f32>::new(min.x, max.x),
                Interval::<f32>::new(min.y, max.y),
                Interval::<f32>::new(min.z, max.z),
            ])
            .der;

        if !x.min.is_finite() || !y.min.is_finite() || !z.min.is_finite() {
            return false;
        }

        let g = [x, y, z];

        if g.iter()
            .all(|x| x.min.is_sign_positive() < x.max.is_sign_positive())
        {
            return false;
        }

        let c_n = Vec3::from(g.map(|x| (x.min + x.max) * 0.5)).normalize_or_zero();

        (0..8u8).all(|i| {
            let pick = |x: Interval<f32>, bit: u8| {
                if i & bit != 0 { x.max } else { x.min }
            };

            let vertex = Vec3::from(array::from_fn(|i| pick(g[i], 1 << i)));

            if !vertex.all(f32::is_finite) {
                return false;
            }

            vertex.normalize_or_zero().dot(c_n) > MIN_NORMAL_ALIGNMENT
        })
    }
}

impl<B: Backend> NormalField for Evaluator<'_, B> {
    #[inline]
    fn sample_normal(&self, point: Vec3<f32>) -> Vec3<f32> {
        let n: Vec3<f32> = self
            .n
            .evaluate::<_, Dual<f32, 3>>(point.to_array())
            .der
            .into();
        n.normalize_or_zero()
    }
}

struct SimdEvaluator<'a, V: Backend<TILE_LEN> + 'a, S: Backend + 'a, const TILE_LEN: usize> {
    f: BackendEvaluator<'a, S, [f32; 3], f32>,
    f_s: BackendEvaluator<'a, V, [Tile<f32, TILE_LEN>; 3], Tile<f32, TILE_LEN>, TILE_LEN>,
    n: BackendEvaluator<'a, S, [f32; 3], Dual<f32, 3>>,
    n_s: BackendEvaluator<'a, V, [Tile<f32, TILE_LEN>; 3], Dual<Tile<f32, TILE_LEN>, 3>, TILE_LEN>,
    i_f: BackendEvaluator<'a, S, [Interval<f32>; 3], Interval<f32>>,
    i_f_s: BackendEvaluator<
        'a,
        V,
        [Interval<Tile<f32, TILE_LEN>>; 3],
        Interval<Tile<f32, TILE_LEN>>,
        TILE_LEN,
    >,
    i_n: BackendEvaluator<'a, S, [Interval<f32>; 3], Dual<Interval<f32>, 3>>,
    i_n_s: BackendEvaluator<
        'a,
        V,
        [Interval<Tile<f32, TILE_LEN>>; 3],
        Dual<Interval<Tile<f32, TILE_LEN>>, 3>,
        TILE_LEN,
    >,
}

impl<V: Backend<8>, S: Backend> SimdEvaluator<'_, V, S, 8> {
    fn is_bounded(&self, a: Vec3<f32>, b: Vec3<f32>) -> bool {
        let range: Interval<f32> = self.i_f.evaluate(array::from_fn(|i| {
            Interval::<f32>::new(a[i].min(b[i]), a[i].max(b[i]))
        }));
        range.min.is_finite()
    }
}

impl<V: Backend<8>, S: Backend> ScalarField for SimdEvaluator<'_, V, S, 8> {
    #[inline]
    fn sample(&self, point: Vec3<f32>) -> f32 {
        self.f.evaluate(point.to_array())
    }

    fn sample_s<'out, B>(&self, offset: Vec3<f32>, points: &[Vec3<[f32; 8]>], out: B)
    where
        B: WriteBuf<'out, Item = [f32; 8]>,
    {
        dispatch!(Level::new(), simd => {
            let points: &[[[f32; 8]; 3]] = bytemuck::must_cast_slice(points);

            unsafe {
                out.write_all_with_raw(|out| {
                    self.f_s.evaluate_batch_with_s(simd, points, out, |_, [x, y, z]| {
                        simd.vectorize(#[inline(always)] || {
                            let x = f32x8::load_array(simd, x);
                            let y = f32x8::load_array(simd, y);
                            let z = f32x8::load_array(simd, z);
                            [(x + offset.x).to_array(), (y + offset.y).to_array(), (z + offset.z).to_array()]
                        })
                    });
                });
            };
        });
    }

    #[inline]
    fn may_contain_intersection(&self, start: Vec3<f32>, end: Vec3<f32>) -> bool {
        if self.is_bounded(start, end) {
            return true;
        }

        const MAX_ITERS: usize = 2;

        let (mut a, mut b) = (start, end);
        let mut v_a = self.sample(a);

        for _ in 0..MAX_ITERS {
            let m = (a + b) * 0.5;
            let v_m = self.sample(m);

            if v_m.is_sign_positive() == v_a.is_sign_positive() {
                (a, v_a) = (m, v_m);
            } else {
                b = m;
            }

            if self.is_bounded(a, b) {
                return true;
            }
        }

        false
    }

    #[inline]
    fn is_empty(&self, min: Vec3<f32>, size: f32) -> bool {
        let max = min + Vec3::splat(size);
        let bounds: Interval<f32> = self.i_f.evaluate([
            Interval::<f32>::new(min.x, max.x),
            Interval::<f32>::new(min.y, max.y),
            Interval::<f32>::new(min.z, max.z),
        ]);
        bounds.min.is_finite() && (bounds.min > TOLERANCE || bounds.max < -TOLERANCE)
    }

    fn is_empty_s<'out, B>(
        &self,
        offset: Vec3<f32>,
        min_size: &[(Vec3<[f32; 8]>, [f32; 8])],
        out: B,
    ) where
        B: WriteBuf<'out, Item = BMask8>,
    {
        dispatch!(Level::new(), simd => {
            let params: Vec<[Interval<[f32; 8]>; 3]> = min_size.iter().map(|(min, size)| {
                simd.vectorize(#[inline(always)] || {
                    let min: Vec3S<f32x8<_>> = Vec3S::simd_load(simd, *min);
                    let size = f32x8::load_array(simd, *size);

                    let min = min + Vec3S::simd_spread(simd, offset);
                    let max = min + size;

                    [
                        Interval::<[f32; 8]>::new(min.x.to_array(), max.x.to_array()),
                        Interval::<[f32; 8]>::new(min.y.to_array(), max.y.to_array()),
                        Interval::<[f32; 8]>::new(min.z.to_array(), max.z.to_array()),
                    ]
                })
            }).collect();

            let mut bounds: Vec<Interval<[f32; 8]>> = Vec::with_capacity(params.len());
            self.i_f_s.evaluate_batch_with_s(simd, &params, bounds.spare_capacity_mut(), |_, v| v);
            unsafe { bounds.set_len(params.len()); }

            unsafe {
                out.write_all_with_raw(|out| {
                    simd.vectorize(#[inline(always)] || {
                        for (bounds, out) in iter::zip(bounds, out) {
                            let min = f32x8::load_array(simd, bounds.min);
                            let max = f32x8::load_array(simd, bounds.max);
                            out.write((min.is_finite() & (min.simd_gt(TOLERANCE) | max.simd_lt(-TOLERANCE))).into());
                        }
                    });
                });
            }
        });
    }

    #[inline]
    fn is_flat(&self, min: Vec3<f32>, size: f32) -> bool {
        let max = min + Vec3::splat(size);

        let [x, y, z] = self
            .i_n
            .evaluate::<_, Dual<Interval<f32>, 3>>([
                Interval::<f32>::new(min.x, max.x),
                Interval::<f32>::new(min.y, max.y),
                Interval::<f32>::new(min.z, max.z),
            ])
            .der;

        if !x.min.is_finite() || !y.min.is_finite() || !z.min.is_finite() {
            return false;
        }

        let g = [x, y, z];

        if g.iter()
            .all(|x| x.min.is_sign_positive() < x.max.is_sign_positive())
        {
            return false;
        }

        let c_n = Vec3::from(g.map(|x| (x.min + x.max) * 0.5)).normalize_or_zero();

        (0..8u8).all(|i| {
            let pick = |x: Interval<f32>, bit: u8| {
                if i & bit != 0 { x.max } else { x.min }
            };

            let vertex = Vec3::from(array::from_fn(|i| pick(g[i], 1 << i)));

            if !vertex.all(f32::is_finite) {
                return false;
            }

            vertex.normalize_or_zero().dot(c_n) > MIN_NORMAL_ALIGNMENT
        })
    }

    fn is_flat_s<'out, B>(&self, offset: Vec3<f32>, min_size: &[(Vec3<[f32; 8]>, [f32; 8])], out: B)
    where
        B: WriteBuf<'out, Item = BMask8>,
    {
        dispatch!(Level::new(), simd => {
            let params: Vec<[Interval<[f32; 8]>; 3]> = min_size.iter().map(|(min, size)| {
                simd.vectorize(#[inline(always)] || {
                    let min: Vec3S<f32x8<_>> = Vec3S::simd_load(simd, *min);
                    let size = f32x8::load_array(simd, *size);

                    let min = min + Vec3S::simd_spread(simd, offset);
                    let max = min + size;

                    [
                        Interval::<[f32; 8]>::new(min.x.to_array(), max.x.to_array()),
                        Interval::<[f32; 8]>::new(min.y.to_array(), max.y.to_array()),
                        Interval::<[f32; 8]>::new(min.z.to_array(), max.z.to_array()),
                    ]
                })
            }).collect();

            let mut bounds: Vec<Dual<Interval<[f32; 8]>, 3>> = Vec::with_capacity(params.len());
            self.i_n_s.evaluate_batch_with_s(simd, &params, bounds.spare_capacity_mut(), |_, v| v);
            unsafe { bounds.set_len(params.len()); }

            unsafe {
                out.write_all_with_raw(|out| {
                    simd.vectorize(#[inline(always)] || {
                        for (bounds, out) in iter::zip(bounds, out) {
                            let [d_x, d_y, d_z] = bounds.der;

                            let [dx1, dx2] = [f32x8::load_array(simd, d_x.min), f32x8::load_array(simd, d_x.max)];
                            let [dy1, dy2] = [f32x8::load_array(simd, d_y.min), f32x8::load_array(simd, d_y.max)];
                            let [dz1, dz2] = [f32x8::load_array(simd, d_z.min), f32x8::load_array(simd, d_z.max)];

                            let is_finite = dx1.is_finite() & dy1.is_finite() & dz1.is_finite();

                            let likely_extrema = {
                                let i_x = dx1.is_sign_negative() & dx2.is_sign_positive();
                                let i_y = dy1.is_sign_negative() & dy2.is_sign_positive();
                                let i_z = dz1.is_sign_negative() & dz2.is_sign_positive();
                                i_x & i_y & i_z
                            };

                            let c_n = {
                                let c_x = (dx1 + dx2) * 0.5;
                                let c_y = (dy1 + dy2) * 0.5;
                                let c_z = (dz1 + dz2) * 0.5;
                                Vec3S::new(c_x, c_y, c_z).normalize_or_zero()
                            };

                            let g = [[dx1, dx2], [dy1, dy2], [dz1, dz2]];

                            let mask = (0..8usize).fold(mask32x8::splat(simd, true), |acc, i| {
                                let vertex = Vec3S::from_array(array::from_fn(|j| {
                                    g[j][((i & (1usize << j)) != 0) as usize]
                                }));
                                let n = vertex.normalize_or_zero();
                                acc & n.dot(c_n).simd_gt(MIN_NORMAL_ALIGNMENT)
                            });

                            out.write((is_finite & !likely_extrema & mask).into());
                        }
                    });
                });
            }
        });
    }
}

impl<V: Backend<8>, S: Backend> NormalField for SimdEvaluator<'_, V, S, 8> {
    #[inline]
    fn sample_normal(&self, point: Vec3<f32>) -> Vec3<f32> {
        let n: Vec3<f32> = self
            .n
            .evaluate::<_, Dual<f32, 3>>(point.to_array())
            .der
            .into();
        n.normalize_or_zero()
    }
}

trait Backend<const TILE_LEN: usize = 1> {
    type Kernel<I: Layout<TILE_LEN>, R: Layout<TILE_LEN>>: Kernel<I, R, TILE_LEN>;
    fn new_kernel<I: Layout<TILE_LEN>, R: Layout<TILE_LEN>>(
        tape: &Tape<I::Schema, R::Schema>,
    ) -> Self::Kernel<I, R>;
}

pub struct FallbackBackend<const TILE_LEN: usize = 1>;

impl Backend for FallbackBackend {
    type Kernel<I: Layout, R: Layout> = Fallback<I, R>;

    fn new_kernel<I: Layout, R: Layout>(tape: &Tape<I::Schema, R::Schema>) -> Self::Kernel<I, R> {
        Fallback::new(tape.clone())
    }
}

impl Backend<8> for FallbackBackend<8> {
    type Kernel<I: Layout<8>, R: Layout<8>> = Fallback<I, R, 8>;

    fn new_kernel<I: Layout<8>, R: Layout<8>>(
        tape: &Tape<I::Schema, R::Schema>,
    ) -> Self::Kernel<I, R> {
        Fallback::new(tape.clone())
    }
}

pub struct CraneliftBackend;

impl Backend for CraneliftBackend {
    type Kernel<I: Layout, R: Layout> = Cranelift<I, R>;

    fn new_kernel<I: Layout, R: Layout>(tape: &Tape<I::Schema, R::Schema>) -> Self::Kernel<I, R> {
        Cranelift::new(tape)
    }
}

pub fn render_diagnostics(source: &str, diagnostics: &[Diagnostic]) -> String {
    let mut out = String::new();

    for (i, diagnostic) in diagnostics.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }

        let span = diagnostic.location();
        let (start, end) = (span.start.index(), span.end.index());
        let offset = source[..start].chars().count();
        let width = source[start..end].chars().count().max(1);

        out.push_str(&format!(
            "error: {}\n  {source}\n  {}{}",
            diagnostic.message(),
            " ".repeat(offset),
            "^".repeat(width),
        ));
    }

    out
}
