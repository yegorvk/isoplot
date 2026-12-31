use std::array;
use std::iter;

use fearless_simd::{Level, Simd, SimdBase, SimdFloat, SimdMask, dispatch, f32x8, mask32x8};

use isoplot_eval::{Cranelift, Evaluate, Fallback, Kernel, Layout, Tile};
use isoplot_expr::{CompileError, Diagnostic, compile_to_tape};
use isoplot_math::{Vec3, Vec3S};
use isoplot_mesh::{BMask8, RegionType, ScalarField, WriteBuf};
use isoplot_tape::{Dual, Interval, Slot, Tape, ValueType};

use crate::plot::PlotSource;

const MIN_NORMAL_ALIGNMENT: f32 = 0.98;
const BOLZANO_TOLERANCE: f32 = 1e-5;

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

    pub fn source<B: Backend>(&self) -> impl PlotSource + 'static {
        B::create_source(self)
    }
}

pub trait Backend {
    /// Creates a new source instance using this backend.
    fn create_source(equation: &Equation) -> impl PlotSource + 'static;
}

pub struct FallbackBackend<const USE_SIMD: bool = true>;

impl Backend for FallbackBackend<false> {
    fn create_source(equation: &Equation) -> impl PlotSource + 'static {
        create_scalar_source::<EvalFallback>(equation)
    }
}

impl Backend for FallbackBackend<true> {
    fn create_source(equation: &Equation) -> impl PlotSource + 'static {
        create_simd_source::<EvalFallback<8>, 8>(equation)
    }
}

pub struct CraneliftBackend;

impl Backend for CraneliftBackend {
    fn create_source(equation: &Equation) -> impl PlotSource + 'static {
        create_scalar_source::<EvalCranelift>(equation)
    }
}

fn create_scalar_source<B: EvalBackend>(equation: &Equation) -> ScalarSource<B> {
    ScalarSource {
        f: B::new_kernel(&equation.f),
        n: B::new_kernel(&equation.n),
        i_f: B::new_kernel(&equation.i_f),
        i_n: B::new_kernel(&equation.i_n),
    }
}

fn create_simd_source<B: SimdEvalBackend<TILE_LEN>, const TILE_LEN: usize>(
    equation: &Equation,
) -> SimdSource<B, TILE_LEN> {
    SimdSource {
        s: create_scalar_source(equation),
        f: B::V::new_kernel(&equation.f),
        n: B::V::new_kernel(&equation.n),
        i_f: B::V::new_kernel(&equation.i_f),
        i_n: B::V::new_kernel(&equation.i_n),
    }
}

struct ScalarSource<B: EvalBackend> {
    f: B::Kernel<[f32; 3], f32>,
    n: B::Kernel<[f32; 3], Dual<f32, 3>>,
    i_f: B::Kernel<[Interval<f32>; 3], Interval<f32>>,
    i_n: B::Kernel<[Interval<f32>; 3], Dual<Interval<f32>, 3>>,
}

impl<B: EvalBackend> ScalarSource<B> {
    fn evaluator(&self) -> ScalarEvaluator<'_, B> {
        ScalarEvaluator {
            f: self.f.evaluator(),
            n: self.n.evaluator(),
            i_f: self.i_f.evaluator(),
            i_n: self.i_n.evaluator(),
        }
    }
}

impl<B: EvalBackend> PlotSource for ScalarSource<B> {
    fn field<'a>(&'a self) -> impl ScalarField + 'a {
        self.evaluator()
    }
}

struct ScalarEvaluator<'a, B: EvalBackend + 'a> {
    f: Eval<'a, B, [f32; 3], f32>,
    n: Eval<'a, B, [f32; 3], Dual<f32, 3>>,
    i_f: Eval<'a, B, [Interval<f32>; 3], Interval<f32>>,
    i_n: Eval<'a, B, [Interval<f32>; 3], Dual<Interval<f32>, 3>>,
}

impl<'a, B: EvalBackend + 'a> ScalarField for ScalarEvaluator<'a, B> {
    #[inline]
    fn sample(&self, point: Vec3<f32>) -> f32 {
        self.f.evaluate(point.to_array())
    }

    #[inline]
    fn sample_normal(&self, point: Vec3<f32>) -> Vec3<f32> {
        let d: Dual<f32, 3> = self.n.evaluate(point.to_array());
        Vec3::from_array(d.der).normalize_or_zero()
    }

    #[inline]
    fn classify_region(&self, min: Vec3<f32>, size: f32) -> RegionType {
        let max = min + Vec3::splat(size);

        let bounds: Interval<f32> = self.i_f.evaluate([
            Interval::<f32>::new(min.x, max.x),
            Interval::<f32>::new(min.y, max.y),
            Interval::<f32>::new(min.z, max.z),
        ]);

        if !bounds.min.is_finite() {
            return RegionType::Discont;
        }

        if bounds.min > BOLZANO_TOLERANCE || bounds.max < -BOLZANO_TOLERANCE {
            RegionType::Empty
        } else {
            RegionType::Cont
        }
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
            .all(|x| !x.min.is_sign_positive() & x.max.is_sign_positive())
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

    #[inline]
    fn contains_discont(&self, start: Vec3<f32>, end: Vec3<f32>) -> bool {
        let bounds: Interval<f32> = self.i_f.evaluate(array::from_fn(|i| {
            Interval::<f32>::new(start[i].min(end[i]), start[i].max(end[i]))
        }));
        !bounds.min.is_finite() || !bounds.max.is_finite()
    }
}

struct SimdSource<B: SimdEvalBackend<TILE_LEN>, const TILE_LEN: usize> {
    s: ScalarSource<B::S>,
    f: Kern<B::V, [Tile<f32, TILE_LEN>; 3], Tile<f32, TILE_LEN>, TILE_LEN>,
    n: Kern<B::V, [Tile<f32, TILE_LEN>; 3], Dual<Tile<f32, TILE_LEN>, 3>, TILE_LEN>,
    i_f: Kern<B::V, [Interval<Tile<f32, TILE_LEN>>; 3], Interval<Tile<f32, TILE_LEN>>, TILE_LEN>,
    i_n: Kern<
        B::V,
        [Interval<Tile<f32, TILE_LEN>>; 3],
        Dual<Interval<Tile<f32, TILE_LEN>>, 3>,
        TILE_LEN,
    >,
}

impl<const TILE_LEN: usize, B: SimdEvalBackend<TILE_LEN>> SimdSource<B, TILE_LEN> {
    fn evaluator(&self) -> SimdEvaluator<'_, B, TILE_LEN> {
        SimdEvaluator {
            s: self.s.evaluator(),
            f: self.f.evaluator(),
            n: self.n.evaluator(),
            i_f: self.i_f.evaluator(),
            i_n: self.i_n.evaluator(),
        }
    }
}

impl<const TILE_LEN: usize, B: SimdEvalBackend<TILE_LEN>> PlotSource for SimdSource<B, TILE_LEN>
where
    for<'a> SimdEvaluator<'a, B, TILE_LEN>: ScalarField,
{
    fn field<'a>(&'a self) -> impl ScalarField + 'a {
        self.evaluator()
    }
}

struct SimdEvaluator<'a, B: SimdEvalBackend<TILE_LEN> + 'a, const TILE_LEN: usize> {
    s: ScalarEvaluator<'a, B::S>,
    f: Eval<'a, B::V, [Tile<f32, TILE_LEN>; 3], Tile<f32, TILE_LEN>, TILE_LEN>,
    n: Eval<'a, B::V, [Tile<f32, TILE_LEN>; 3], Dual<Tile<f32, TILE_LEN>, 3>, TILE_LEN>,
    i_f:
        Eval<'a, B::V, [Interval<Tile<f32, TILE_LEN>>; 3], Interval<Tile<f32, TILE_LEN>>, TILE_LEN>,
    i_n: Eval<
        'a,
        B::V,
        [Interval<Tile<f32, TILE_LEN>>; 3],
        Dual<Interval<Tile<f32, TILE_LEN>>, 3>,
        TILE_LEN,
    >,
}

impl<'a, B: SimdEvalBackend<8> + 'a> ScalarField for SimdEvaluator<'a, B, 8> {
    #[inline]
    fn sample(&self, point: Vec3<f32>) -> f32 {
        self.s.sample(point)
    }

    #[inline]
    fn sample_normal(&self, point: Vec3<f32>) -> Vec3<f32> {
        self.s.sample_normal(point)
    }

    #[inline]
    fn classify_region(&self, min: Vec3<f32>, size: f32) -> RegionType {
        self.s.classify_region(min, size)
    }

    #[inline]
    fn is_flat(&self, min: Vec3<f32>, size: f32) -> bool {
        self.s.is_flat(min, size)
    }

    #[inline]
    fn contains_discont(&self, start: Vec3<f32>, end: Vec3<f32>) -> bool {
        self.s.contains_discont(start, end)
    }

    #[inline]
    fn sample_batch<'out, W>(&self, offset: Vec3<f32>, points: &[Vec3<[f32; 8]>], out: W)
    where
        W: WriteBuf<'out, Item = [f32; 8]>,
    {
        dispatch!(Level::new(), simd => {
            let points: &[[[f32; 8]; 3]] = bytemuck::must_cast_slice(points);

            unsafe {
                out.write_all_with_raw(|out| {
                    self.f.evaluate_batch_with_s(simd, points, out, |_, [x, y, z]| {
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
    fn is_flat_batch<'out, W>(
        &self,
        offset: Vec3<f32>,
        min_size: &[(Vec3<[f32; 8]>, [f32; 8])],
        out: W,
    ) where
        W: WriteBuf<'out, Item = BMask8>,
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
            self.i_n.evaluate_batch_with_s(simd, &params, bounds.spare_capacity_mut(), |_, v| v);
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

trait EvalBackend<const TILE_LEN: usize = 1> {
    /// The corresponding `Kernel` type.
    type Kernel<I: Layout<TILE_LEN>, R: Layout<TILE_LEN>>: Kernel<I, R, TILE_LEN>;

    /// Creates a new kernel instance.
    fn new_kernel<I, R>(tape: &Tape<I::Schema, R::Schema>) -> Self::Kernel<I, R>
    where
        I: Layout<TILE_LEN>,
        R: Layout<TILE_LEN>;
}

type Kern<B, I, R, const TILE_LEN: usize = 1> = <B as EvalBackend<TILE_LEN>>::Kernel<I, R>;
type Eval<'a, B, I, R, const TILE_LEN: usize = 1> =
    <<B as EvalBackend<TILE_LEN>>::Kernel<I, R> as Kernel<I, R, TILE_LEN>>::Evaluator<'a>;

struct EvalFallback<const TILE_LEN: usize = 1>;

impl EvalBackend for EvalFallback {
    type Kernel<I: Layout, R: Layout> = Fallback<I, R>;

    fn new_kernel<I, R>(tape: &Tape<I::Schema, R::Schema>) -> Self::Kernel<I, R>
    where
        I: Layout,
        R: Layout,
    {
        Fallback::new(tape)
    }
}

impl EvalBackend<8> for EvalFallback<8> {
    type Kernel<I: Layout<8>, R: Layout<8>> = Fallback<I, R, 8>;

    fn new_kernel<I, R>(tape: &Tape<I::Schema, R::Schema>) -> Self::Kernel<I, R>
    where
        I: Layout<8>,
        R: Layout<8>,
    {
        Fallback::new(tape)
    }
}

struct EvalCranelift;

impl EvalBackend for EvalCranelift {
    type Kernel<I: Layout, R: Layout> = Cranelift<I, R>;

    fn new_kernel<I, R>(tape: &Tape<I::Schema, R::Schema>) -> Self::Kernel<I, R>
    where
        I: Layout,
        R: Layout,
    {
        Cranelift::new(tape)
    }
}

trait SimdEvalBackend<const TILE_LEN: usize> {
    type V: EvalBackend<TILE_LEN>;
    type S: EvalBackend;
}

impl<const TILE_LEN: usize> SimdEvalBackend<TILE_LEN> for EvalFallback<TILE_LEN>
where
    EvalFallback<TILE_LEN>: EvalBackend<TILE_LEN>,
{
    type V = EvalFallback<TILE_LEN>;
    type S = EvalFallback;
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
