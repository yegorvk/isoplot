use std::array;

use isoplot_eval::{Cranelift, Evaluate, Fallback, Kernel, Layout};
use isoplot_expr::{CompileError, Diagnostic, compile_to_tape};
use isoplot_math::Vec3;
use isoplot_mesh::{NormalField, ScalarField};
use isoplot_tape::{Dual, Interval, Slot, Tape, ValueType};

use crate::plot::PlotSource;

const MIN_NORMAL_ALIGNMENT: f32 = 0.98;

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
    pub fn into_source<B: Backend>(self) -> Source<B> {
        Source {
            f: B::new_kernel(self.f),
            n: B::new_kernel(self.n),
            i_f: B::new_kernel(self.i_f),
            i_n: B::new_kernel(self.i_n),
        }
    }
}

#[allow(private_bounds)]
pub struct Source<B: Backend> {
    f: B::Kernel<[f32; 3], f32>,
    n: B::Kernel<[f32; 3], Dual<f32, 3>>,
    i_f: B::Kernel<[Interval<f32>; 3], Interval<f32>>,
    i_n: B::Kernel<[Interval<f32>; 3], Dual<Interval<f32>, 3>>,
}

impl<B: Backend> PlotSource for Source<B> {
    fn field<'a>(&'a self) -> impl NormalField + 'a {
        Evaluator::<B> {
            f: self.f.evaluator(),
            n: self.n.evaluator(),
            i_f: self.i_f.evaluator(),
            i_n: self.i_n.evaluator(),
        }
    }
}

type BackendEvaluator<'a, B, I, R> = <<B as Backend>::Kernel<I, R> as Kernel<I, R>>::Evaluator<'a>;

#[allow(private_bounds)]
pub struct Evaluator<'a, B: Backend + 'a> {
    f: BackendEvaluator<'a, B, [f32; 3], f32>,
    n: BackendEvaluator<'a, B, [f32; 3], Dual<f32, 3>>,
    i_f: BackendEvaluator<'a, B, [Interval<f32>; 3], Interval<f32>>,
    i_n: BackendEvaluator<'a, B, [Interval<f32>; 3], Dual<Interval<f32>, 3>>,
}

#[allow(private_bounds)]
impl<B: Backend> Evaluator<'_, B> {
    fn is_bounded(&self, a: Vec3<f32>, b: Vec3<f32>) -> bool {
        let range = self.i_f.evaluate(array::from_fn(|i| {
            Interval::<f32>::new(a[i].min(b[i]), a[i].max(b[i]))
        }));
        range.is_finite()
    }
}

impl<B: Backend> ScalarField for Evaluator<'_, B> {
    #[inline]
    fn sample(&self, point: Vec3<f32>) -> f32 {
        self.f.evaluate(point.into())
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
        let bounds = self.i_f.evaluate([
            Interval::<f32>::new(min.x, max.x),
            Interval::<f32>::new(min.y, max.y),
            Interval::<f32>::new(min.z, max.z),
        ]);
        bounds.is_finite() && !bounds.contains_zero()
    }

    #[inline]
    fn is_flat(&self, min: Vec3<f32>, size: f32) -> bool {
        let max = min + Vec3::splat(size);

        let [x, y, z] = self
            .i_n
            .evaluate([
                Interval::<f32>::new(min.x, max.x),
                Interval::<f32>::new(min.y, max.y),
                Interval::<f32>::new(min.z, max.z),
            ])
            .der;

        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return false;
        }

        let g = [x, y, z];

        if g.iter().all(|x| x.contains_zero()) {
            return false;
        }

        let c_n = Vec3::from(g.map(|x| x.center())).normalize_or_zero();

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
        let n: Vec3<f32> = self.n.evaluate(point.into()).der.into();
        n.normalize_or_zero()
    }
}

trait Backend {
    type Kernel<I: Layout, R: Layout>: Kernel<I, R>;
    fn new_kernel<I: Layout, R: Layout>(tape: Tape<I::Schema, R::Schema>) -> Self::Kernel<I, R>;
}

pub struct FallbackBackend;

impl Backend for FallbackBackend {
    type Kernel<I: Layout, R: Layout> = Fallback<I, R>;

    fn new_kernel<I: Layout, R: Layout>(tape: Tape<I::Schema, R::Schema>) -> Self::Kernel<I, R> {
        Fallback::new(tape)
    }
}

pub struct CraneliftBackend;

impl Backend for CraneliftBackend {
    type Kernel<I: Layout, R: Layout> = Cranelift<I, R>;

    fn new_kernel<I: Layout, R: Layout>(tape: Tape<I::Schema, R::Schema>) -> Self::Kernel<I, R> {
        Cranelift::new(&tape)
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
