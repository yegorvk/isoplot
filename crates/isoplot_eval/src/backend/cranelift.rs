use std::{
    collections::HashMap,
    iter,
    marker::PhantomData,
    mem::{self, MaybeUninit},
    sync::Arc,
};

use cranelift::{
    codegen::ir::FuncRef,
    jit::{JITBuilder, JITModule},
    module::{FuncId, Linkage, Module, default_libcall_names},
    native,
    prelude::*,
};

use crate::{
    kernel::{Evaluate, Kernel},
    layout::{Layout, LayoutCompatible, WriteLayout},
};
use isoplot_tape::{Instr, Schema, Tape, ValueType};

type SingleEvalFunc = extern "C" fn(*const ()) -> f32;
type MultiEvalFunc = extern "C" fn(*const (), *mut ());

pub struct Cranelift<I, R> {
    module: Arc<ModuleGuard>,
    code: *const u8,
    _marker: PhantomData<fn(I) -> R>,
}

// Safety: `code` points into the finalized module, which is kept alive by `module`.
unsafe impl<I, R> Send for Cranelift<I, R> {}
unsafe impl<I, R> Sync for Cranelift<I, R> {}

impl<I, R> Clone for Cranelift<I, R> {
    fn clone(&self) -> Self {
        Self {
            module: Arc::clone(&self.module),
            code: self.code,
            _marker: PhantomData,
        }
    }
}

impl<I: Layout, R: Layout> Cranelift<I, R> {
    pub fn new(tape: &Tape<I::Schema, R::Schema>) -> Self {
        let (module, code) = compile::<I, R>(&tape, R::NUM_FIELDS != 1);
        Self {
            module: Arc::new(ModuleGuard(Some(module))),
            code,
            _marker: PhantomData,
        }
    }
}

impl<I: Layout, R: Layout> Kernel<I, R> for Cranelift<I, R> {
    type Evaluator<'a>
        = &'a Self
    where
        Self: 'a;

    fn evaluator(&self) -> Self::Evaluator<'_> {
        self
    }
}

unsafe impl<I: Layout, R: Layout> Evaluate<I, R> for Cranelift<I, R> {
    #[inline]
    fn evaluate<T, B>(&self, params: T) -> B
    where
        T: LayoutCompatible<I>,
        B: LayoutCompatible<R>,
    {
        let mut result: MaybeUninit<R> = MaybeUninit::uninit();

        if R::NUM_FIELDS == 1 {
            let func = unsafe { mem::transmute::<*const u8, SingleEvalFunc>(self.code) };
            let raw_result = func(&params as *const _ as *const ());
            match <R::Schema>::field_ty(0) {
                ValueType::I32 => result.write_i32(0, [raw_result.to_bits() as i32]),
                ValueType::Bool => unreachable!(),
                ValueType::F32 => result.write_f32(0, [raw_result]),
            };
        } else {
            let func = unsafe { mem::transmute::<*const u8, MultiEvalFunc>(self.code) };
            func(&params as *const _ as *const (), result.as_mut_ptr().cast());
        }

        B::cast_from(unsafe { result.assume_init() })
    }
}

fn compile<I: Layout, R: Layout>(
    tape: &Tape<I::Schema, R::Schema>,
    multi: bool,
) -> (JITModule, *const u8) {
    let mut module = create_module();
    let lib_funcs = declare_lib_funcs(&mut module);

    let mut ctx = module.make_context();
    let func_id = declare_eval(&mut module, &mut ctx.func.signature, multi);

    Translator::<I, R> {
        b: FunctionBuilder::new(&mut ctx.func, &mut FunctionBuilderContext::new()),
        module: &mut module,
        lib_funcs,
        _marker: PhantomData,
    }
    .translate(tape, multi);

    module.define_function(func_id, &mut ctx).unwrap();
    module.clear_context(&mut ctx);
    module.finalize_definitions().unwrap();
    let code = module.get_finalized_function(func_id);
    (module, code)
}

struct ModuleGuard(Option<JITModule>);

// Safety: the module is finalized and never accessed again except to free it on drop.
unsafe impl Send for ModuleGuard {}
unsafe impl Sync for ModuleGuard {}

impl Drop for ModuleGuard {
    fn drop(&mut self) {
        unsafe {
            self.0.take().unwrap().free_memory();
        }
    }
}

struct LibFuncDesc {
    name: &'static str,
    ptr: *const u8,
    ty: &'static [Type],
}

impl LibFuncDesc {
    unsafe fn new(name: &'static str, ptr: *const u8, ty: &'static [Type]) -> Self {
        Self { name, ptr, ty }
    }

    fn declare(&self, module: &mut JITModule) -> FuncId {
        let mut sig = module.make_signature();
        sig.params
            .extend(self.ty.iter().map(|&ty| AbiParam::new(ty)));
        sig.returns.push(AbiParam::new(types::F32));
        module
            .declare_function(self.name, Linkage::Import, &sig)
            .unwrap()
    }
}

fn default_lib_funcs() -> impl Iterator<Item = LibFuncDesc> {
    let funcs = unsafe {
        [
            LibFuncDesc::new(
                "fmod_euclid",
                fmod_euclid as *const u8,
                &[types::F32, types::F32],
            ),
            LibFuncDesc::new("powf", powf as *const u8, &[types::F32, types::F32]),
            LibFuncDesc::new("powi", powi as *const u8, &[types::F32, types::I32]),
            LibFuncDesc::new("exp", exp as *const u8, &[types::F32]),
            LibFuncDesc::new("ln", ln as *const u8, &[types::F32]),
            LibFuncDesc::new("lg", lg as *const u8, &[types::F32]),
            LibFuncDesc::new("sin", sin as *const u8, &[types::F32]),
            LibFuncDesc::new("cos", cos as *const u8, &[types::F32]),
            LibFuncDesc::new("tan", tan as *const u8, &[types::F32]),
            LibFuncDesc::new("cot", cot as *const u8, &[types::F32]),
        ]
    };
    funcs.into_iter()
}

fn create_module() -> JITModule {
    let mut flags = settings::builder();
    flags.set("use_colocated_libcalls", "false").unwrap();
    flags.set("is_pic", "false").unwrap();
    flags.set("opt_level", "speed").unwrap();

    let isa = native::builder()
        .unwrap()
        .finish(settings::Flags::new(flags))
        .unwrap();

    let mut jit_builder = JITBuilder::with_isa(isa, default_libcall_names());
    for func in default_lib_funcs() {
        jit_builder.symbol(func.name, func.ptr);
    }

    JITModule::new(jit_builder)
}

type LibFuncMap = HashMap<&'static str, (FuncId, Option<FuncRef>)>;

fn declare_lib_funcs(module: &mut JITModule) -> LibFuncMap {
    default_lib_funcs()
        .map(|func| (func.name, (func.declare(module), None)))
        .collect()
}

fn declare_eval(module: &mut JITModule, sig: &mut Signature, multi: bool) -> FuncId {
    let ptr_type = module.target_config().pointer_type();
    sig.params.push(AbiParam::new(ptr_type));
    if multi {
        sig.params.push(AbiParam::new(ptr_type));
    } else {
        sig.returns.push(AbiParam::new(types::F32));
    }
    module
        .declare_function("eval", Linkage::Export, sig)
        .unwrap()
}

struct Translator<'a, I, R> {
    b: FunctionBuilder<'a>,
    module: &'a mut JITModule,
    lib_funcs: LibFuncMap,
    _marker: PhantomData<fn(I) -> R>,
}

impl<I: Layout, R: Layout> Translator<'_, I, R> {
    fn translate(mut self, tape: &Tape<I::Schema, R::Schema>, multi: bool) {
        let block = self.b.create_block();
        self.b.append_block_params_for_function_params(block);
        self.b.switch_to_block(block);
        self.b.seal_block(block);

        let mut values = Vec::with_capacity(tape.instrs().len());

        let base = self.b.block_params(block)[0];
        for instr in tape.instrs() {
            let result = self.translate_instr(base, *instr, &values);
            values.push(result);
        }

        if multi {
            let out = self.b.block_params(block)[1];
            let results = &values[values.len() - R::NUM_FIELDS..];
            for (&result, offset) in iter::zip(results.iter(), R::field_offsets()) {
                let offset = i32::try_from(offset).unwrap();
                self.b
                    .ins()
                    .store(MemFlagsData::trusted(), result, out, offset);
            }
            self.b.ins().return_(&[]);
        } else {
            let result = *values.last().unwrap();
            self.b.ins().return_(&[result]);
        }

        let config = self.module.target_config();
        self.b.finalize(config);
    }

    fn translate_instr(&mut self, params_offset: Value, instr: Instr, values: &[Value]) -> Value {
        match instr {
            Instr::I32Const(slot) => self.b.ins().iconst(types::I32, slot.unwrap_inline() as i64),
            Instr::BoolConst(slot) => self.b.ins().iconst(types::I8, slot.unwrap_inline() as i64),
            Instr::F32Const(slot) => self.b.ins().f32const(slot.unwrap_inline()),

            Instr::I32Param(_) | Instr::BoolParam(_) => {
                unimplemented!()
            }
            Instr::F32Param(index) => {
                let offset: i32 = I::field_offset(index.0 as usize).try_into().unwrap();
                self.b
                    .ins()
                    .load(types::F32, MemFlagsData::trusted(), params_offset, offset)
            }

            Instr::I32Copy(v) => values[v.index()],
            Instr::BoolCopy(v) => values[v.index()],
            Instr::F32Copy(v) => values[v.index()],

            Instr::I32Add(lhs, rhs) => self.b.ins().iadd(values[lhs.index()], values[rhs.index()]),
            Instr::I32Sub(lhs, rhs) => self.b.ins().isub(values[lhs.index()], values[rhs.index()]),
            Instr::I32Mul(lhs, rhs) => self.b.ins().imul(values[lhs.index()], values[rhs.index()]),

            Instr::I32Eq(lhs, rhs) => {
                self.b
                    .ins()
                    .icmp(IntCC::Equal, values[lhs.index()], values[rhs.index()])
            }
            Instr::I32Ne(lhs, rhs) => {
                self.b
                    .ins()
                    .icmp(IntCC::NotEqual, values[lhs.index()], values[rhs.index()])
            }
            Instr::I32Lt(lhs, rhs) => self.b.ins().icmp(
                IntCC::SignedLessThan,
                values[lhs.index()],
                values[rhs.index()],
            ),
            Instr::I32Le(lhs, rhs) => self.b.ins().icmp(
                IntCC::SignedLessThanOrEqual,
                values[lhs.index()],
                values[rhs.index()],
            ),
            Instr::I32Gt(lhs, rhs) => self.b.ins().icmp(
                IntCC::SignedGreaterThan,
                values[lhs.index()],
                values[rhs.index()],
            ),
            Instr::I32Ge(lhs, rhs) => self.b.ins().icmp(
                IntCC::SignedGreaterThanOrEqual,
                values[lhs.index()],
                values[rhs.index()],
            ),

            Instr::Not(v) => self.b.ins().icmp_imm_u(IntCC::Equal, values[v.index()], 0),
            Instr::And(lhs, rhs) => self.b.ins().band(values[lhs.index()], values[rhs.index()]),
            Instr::Or(lhs, rhs) => self.b.ins().bor(values[lhs.index()], values[rhs.index()]),
            Instr::Xor(lhs, rhs) => self.b.ins().bxor(values[lhs.index()], values[rhs.index()]),

            Instr::I32FromBool(v) => self.b.ins().uextend(types::I32, values[v.index()]),
            Instr::F32FromI32(v) => self.b.ins().fcvt_from_sint(types::F32, values[v.index()]),
            Instr::F32FromBool(v) => {
                let int = self.b.ins().uextend(types::I32, values[v.index()]);
                self.b.ins().fcvt_from_uint(types::F32, int)
            }

            Instr::F32Neg(v) => self.b.ins().fneg(values[v.index()]),
            Instr::F32Abs(v) => self.b.ins().fabs(values[v.index()]),
            Instr::F32Sign(v) => {
                let one = self.b.ins().f32const(1.0);
                self.b.ins().fcopysign(one, values[v.index()])
            }
            Instr::F32Floor(v) => self.b.ins().floor(values[v.index()]),
            Instr::F32Add(lhs, rhs) => self.b.ins().fadd(values[lhs.index()], values[rhs.index()]),
            Instr::F32Sub(lhs, rhs) => self.b.ins().fsub(values[lhs.index()], values[rhs.index()]),
            Instr::F32Mul(lhs, rhs) => self.b.ins().fmul(values[lhs.index()], values[rhs.index()]),
            Instr::F32Div(lhs, rhs) => self.b.ins().fdiv(values[lhs.index()], values[rhs.index()]),
            Instr::F32PosMod(lhs, rhs) => {
                self.call("fmod_euclid", &[values[lhs.index()], values[rhs.index()]])
            }

            Instr::F32Min(lhs, rhs) => self.b.ins().fmin(values[lhs.index()], values[rhs.index()]),
            Instr::F32Max(lhs, rhs) => self.b.ins().fmax(values[lhs.index()], values[rhs.index()]),

            Instr::F32Powf(lhs, rhs) => {
                self.call("powf", &[values[lhs.index()], values[rhs.index()]])
            }
            Instr::F32Powi(lhs, rhs) => {
                self.call("powi", &[values[lhs.index()], values[rhs.index()]])
            }

            Instr::F32Exp(v) => self.call("exp", &[values[v.index()]]),
            Instr::F32Ln(v) => self.call("ln", &[values[v.index()]]),
            Instr::F32Lg(v) => self.call("lg", &[values[v.index()]]),
            Instr::F32Sin(v) => self.call("sin", &[values[v.index()]]),
            Instr::F32Cos(v) => self.call("cos", &[values[v.index()]]),
            Instr::F32Tan(v) => self.call("tan", &[values[v.index()]]),
            Instr::F32Cot(v) => self.call("cot", &[values[v.index()]]),

            Instr::F32Eq(lhs, rhs) => {
                self.b
                    .ins()
                    .fcmp(FloatCC::Equal, values[lhs.index()], values[rhs.index()])
            }
            Instr::F32Ne(lhs, rhs) => {
                self.b
                    .ins()
                    .fcmp(FloatCC::NotEqual, values[lhs.index()], values[rhs.index()])
            }
            Instr::F32Lt(lhs, rhs) => {
                self.b
                    .ins()
                    .fcmp(FloatCC::LessThan, values[lhs.index()], values[rhs.index()])
            }
            Instr::F32Le(lhs, rhs) => self.b.ins().fcmp(
                FloatCC::LessThanOrEqual,
                values[lhs.index()],
                values[rhs.index()],
            ),
            Instr::F32Gt(lhs, rhs) => self.b.ins().fcmp(
                FloatCC::GreaterThan,
                values[lhs.index()],
                values[rhs.index()],
            ),
            Instr::F32Ge(lhs, rhs) => self.b.ins().fcmp(
                FloatCC::GreaterThanOrEqual,
                values[lhs.index()],
                values[rhs.index()],
            ),

            Instr::I32Sel(cond, v_true, v_false) => self.b.ins().select(
                values[cond.index()],
                values[v_true.index()],
                values[v_false.index()],
            ),
            Instr::F32Sel(cond, v_true, v_false) => self.b.ins().select(
                values[cond.index()],
                values[v_true.index()],
                values[v_false.index()],
            ),

            Instr::F32IsPoison(v) => {
                let mask_imm = (0xFFu32 << 23) as i64;
                let v_bits =
                    self.b
                        .ins()
                        .bitcast(types::I32, MemFlagsData::new(), values[v.index()]);
                let exp_bits = self.b.ins().band_imm_u(v_bits, (0xFFu32 << 23) as i64);
                self.b.ins().icmp_imm_u(IntCC::Equal, exp_bits, mask_imm)
            }
        }
    }

    fn call(&mut self, name: &'static str, args: &[Value]) -> Value {
        let (id, func_ref) = self.lib_funcs.get_mut(name).unwrap();
        let func_ref =
            *func_ref.get_or_insert_with(|| self.module.declare_func_in_func(*id, self.b.func));

        let inst = self.b.ins().call(func_ref, args);
        self.b.inst_results(inst)[0]
    }
}

extern "C" fn fmod_euclid(x: f32, m: f32) -> f32 {
    x.rem_euclid(m)
}

extern "C" fn powf(x: f32, y: f32) -> f32 {
    x.powf(y)
}

extern "C" fn powi(x: f32, n: i32) -> f32 {
    x.powi(n)
}

extern "C" fn exp(x: f32) -> f32 {
    x.exp()
}

extern "C" fn ln(x: f32) -> f32 {
    x.ln()
}

extern "C" fn lg(x: f32) -> f32 {
    x.log10()
}

extern "C" fn sin(x: f32) -> f32 {
    x.sin()
}

extern "C" fn cos(x: f32) -> f32 {
    x.cos()
}

extern "C" fn tan(x: f32) -> f32 {
    x.tan()
}

extern "C" fn cot(x: f32) -> f32 {
    x.tan().recip()
}

#[cfg(test)]
mod tests {
    use super::*;
    use isoplot_tape::{DynTape, Slot, ValueType};

    #[test]
    fn f32_ops() {
        let mut b = DynTape::builder(vec![ValueType::F32, ValueType::F32]);
        let x = b.f32_param(0);
        let y = b.f32_param(1);
        let sum = b.f32_add(x, y);
        let prod = b.f32_mul(sum, x);
        let diff = b.f32_sub(prod, y);
        let quot = b.f32_div(diff, y);
        let neg = b.f32_neg(quot);
        let abs = b.f32_abs(neg);
        let abs = b.f32_copy(abs);
        let min = b.f32_min(abs, x);
        let max = b.f32_max(min, y);
        let c = b.f32_const(0.5);
        b.f32_add(max, c);
        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let (x, y) = (1.75f32, -0.5f32);
        let expected = (-((x + y) * x - y) / y).abs().min(x).max(y) + 0.5;
        assert_eq!(
            Cranelift::<[f32; 2], f32>::new(&tape)
                .evaluator()
                .evaluate::<_, f32>([x, y]),
            expected
        );
    }

    #[test]
    fn f32_fn_calls() {
        let mut b = DynTape::builder(vec![ValueType::F32, ValueType::F32]);
        let x = b.f32_param(0);
        let y = b.f32_param(1);
        let sin = b.f32_sin(x);
        let cos = b.f32_cos(y);
        let tan = b.f32_tan(x);
        let cot = b.f32_cot(y);
        let exp = b.f32_exp(x);
        let ln = b.f32_ln(y);
        let lg = b.f32_lg(x);
        let pow = b.f32_powf(x, y);

        let mut acc = sin;
        for v in [cos, tan, cot, exp, ln, lg, pow] {
            acc = b.f32_add(acc, v);
        }

        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let (x, y) = (0.7f32, 1.3f32);
        let expected = x.sin()
            + y.cos()
            + x.tan()
            + y.tan().recip()
            + x.exp()
            + y.ln()
            + x.log10()
            + x.powf(y);

        assert_eq!(
            Cranelift::<[f32; 2], f32>::new(&tape)
                .evaluator()
                .evaluate::<_, f32>([x, y]),
            expected
        );
    }

    #[test]
    fn i32_ops() {
        let mut b = DynTape::builder(vec![ValueType::F32]);
        let x = b.f32_param(0);
        let three = b.i32_const(3);
        let two = b.i32_const(2);
        let five = b.i32_add(three, two);
        let diff = b.i32_sub(five, two);
        let six = b.i32_mul(diff, two);
        let sixf = b.f32_from_i32(six);
        let cube = b.f32_powi(x, diff);
        b.f32_add(sixf, cube);

        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let x = 1.5f32;
        assert_eq!(
            Cranelift::<f32, f32>::new(&tape)
                .evaluator()
                .evaluate::<_, f32>(x),
            6.0 + x.powi(3)
        );
    }

    #[test]
    fn f32_div() {
        let mut b = DynTape::builder(vec![ValueType::F32, ValueType::F32]);
        let x = b.f32_param(0);
        let y = b.f32_param(1);
        b.f32_div(x, y);

        let tape: Tape<[Slot<f32>; 2], Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let kernel = Cranelift::<[f32; 2], f32>::new(&tape);
        let evaluator = kernel.evaluator();

        assert_eq!(evaluator.evaluate::<_, f32>([3.0, -2.0]), -1.5);
        assert_eq!(evaluator.evaluate::<_, f32>([1.0, 0.0]), f32::INFINITY);
        assert_eq!(evaluator.evaluate::<_, f32>([1.0, -0.0]), -f32::INFINITY);
    }

    #[test]
    fn f32_sign() {
        let mut b = DynTape::builder(vec![ValueType::F32]);
        let x = b.f32_param(0);
        b.f32_sign(x);

        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let kernel = Cranelift::<f32, f32>::new(&tape);
        let evaluator = kernel.evaluator();

        assert_eq!(evaluator.evaluate::<_, f32>(-3.5), -1.0);
        assert_eq!(evaluator.evaluate::<_, f32>(2.0), 1.0);
        assert_eq!(evaluator.evaluate::<_, f32>(0.0), 1.0);
        assert_eq!(evaluator.evaluate::<_, f32>(-0.0), -1.0);
    }

    #[test]
    fn f32_select() {
        // f = if 0 < x && x < y { x } else { y }
        let mut b = DynTape::builder(vec![ValueType::F32, ValueType::F32]);
        let x = b.f32_param(0);
        let y = b.f32_param(1);
        let zero = b.f32_const(0.0);
        let lt = b.f32_lt(x, y);
        let pos = b.f32_gt(x, zero);
        let both = b.and(lt, pos);
        b.f32_sel(both, x, y);

        let tape: Tape<[Slot<f32>; 2], Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();

        let kernel = Cranelift::<[f32; 2], f32>::new(&tape);
        let evaluator = kernel.evaluator();

        assert_eq!(evaluator.evaluate::<_, f32>([1.0, 2.0]), 1.0);
        assert_eq!(evaluator.evaluate::<_, f32>([-1.0, 2.0]), 2.0);
        assert_eq!(evaluator.evaluate::<_, f32>([3.0, 2.0]), 2.0);
    }

    #[test]
    fn bool_i32_ops() {
        let mut b = DynTape::builder(vec![ValueType::F32]);
        let x = b.f32_param(0);
        let two = b.i32_const(2);
        let three = b.i32_const(3);
        let lt = b.i32_lt(two, three); // true
        let ge = b.i32_ge(two, three); // false
        let yes = b.bool_const(true);
        let xor = b.xor(lt, yes); // false
        let any = b.or(xor, ge); // false
        let not = b.not(any); // true
        let sel = b.i32_sel(not, two, three); // 2
        let bump = b.i32_from_bool(lt); // 1
        let sum = b.i32_add(sel, bump); // 3
        let sum = b.f32_from_i32(sum);
        let one = b.f32_from_bool(not); // 1.0
        let sum = b.f32_add(sum, one); // 4.0
        b.f32_add(sum, x);

        let tape: Tape<_, Slot<f32>> = Tape::new(b.build().unwrap()).unwrap();
        assert_eq!(
            Cranelift::<f32, f32>::new(&tape)
                .evaluator()
                .evaluate::<_, f32>(0.5),
            4.5
        );
    }

    #[test]
    fn multi_results() {
        let mut b = DynTape::builder(vec![ValueType::F32, ValueType::F32]);
        let x = b.f32_param(0);
        let y = b.f32_param(1);
        b.f32_add(x, y);
        b.f32_mul(x, y);
        b.f32_sub(x, y);

        let tape: Tape<_, [Slot<f32>; 3]> = Tape::new(b.build().unwrap()).unwrap();

        let (x, y) = (1.5f32, 2.25f32);
        assert_eq!(
            Cranelift::<[f32; 2], [f32; 3]>::new(&tape)
                .evaluator()
                .evaluate::<_, [f32; 3]>([x, y]),
            [x + y, x * y, x - y]
        );
    }
}
