use isoplot_tape::{DynNewValueId, DynTape, TapeBuilder, ValueType};

use crate::{
    ast::{Ast, BinOp, ExprId, Intrinsic, LitKind, UnOp, Visitor},
    resolver::{Context, VarKind},
    symbol::Symbol,
};

pub(crate) fn lower_to_tape(ast: &Ast, ctx: &Context, params: Vec<ValueType>) -> DynTape {
    let mut generator = Generator {
        b: DynTape::builder(params),
        ctx,
    };
    ast.fold(&mut generator);
    generator.b.build().unwrap()
}

struct Generator<'a> {
    b: TapeBuilder,
    ctx: &'a Context,
}

impl Visitor for Generator<'_> {
    type In<'a> = DynNewValueId;
    type Out = DynNewValueId;

    fn un_op(&mut self, _id: ExprId, op: UnOp, operand: DynNewValueId) -> DynNewValueId {
        match (op, operand.ty()) {
            (UnOp::Plus, ValueType::I32) => self.b.i32_copy(operand.unwrap_typed()).into(),
            (UnOp::Minus, ValueType::I32) => {
                let c_0 = self.b.i32_const(0);
                self.b.i32_sub(c_0, operand.unwrap_typed()).into()
            }
            (UnOp::Plus, ValueType::F32) => self.b.f32_copy(operand.unwrap_typed()).into(),
            (UnOp::Minus, ValueType::F32) => self.b.f32_neg(operand.unwrap_typed()).into(),
            _ => unreachable!(),
        }
    }

    fn bin_op(
        &mut self,
        _id: ExprId,
        op: BinOp,
        lhs: DynNewValueId,
        rhs: DynNewValueId,
    ) -> DynNewValueId {
        match (op, lhs.ty(), rhs.ty()) {
            (BinOp::Add, ValueType::I32, ValueType::I32) => self
                .b
                .i32_add(lhs.unwrap_typed(), rhs.unwrap_typed())
                .into(),
            (BinOp::Sub, ValueType::I32, ValueType::I32) => self
                .b
                .i32_sub(lhs.unwrap_typed(), rhs.unwrap_typed())
                .into(),
            (BinOp::Mul, ValueType::I32, ValueType::I32) => self
                .b
                .i32_mul(lhs.unwrap_typed(), rhs.unwrap_typed())
                .into(),

            (BinOp::Add, ValueType::F32, ValueType::F32) => self
                .b
                .f32_add(lhs.unwrap_typed(), rhs.unwrap_typed())
                .into(),
            (BinOp::Add, ValueType::F32, ValueType::I32) => {
                let rhs = self.b.f32_from_i32(rhs.unwrap_typed());
                self.b.f32_add(lhs.unwrap_typed(), rhs).into()
            }
            (BinOp::Add, ValueType::I32, ValueType::F32) => {
                let lhs = self.b.f32_from_i32(lhs.unwrap_typed());
                self.b.f32_sub(lhs, rhs.unwrap_typed()).into()
            }

            (BinOp::Sub, ValueType::F32, ValueType::F32) => self
                .b
                .f32_sub(lhs.unwrap_typed(), rhs.unwrap_typed())
                .into(),
            (BinOp::Sub, ValueType::F32, ValueType::I32) => {
                let rhs = self.b.f32_from_i32(rhs.unwrap_typed());
                self.b.f32_sub(lhs.unwrap_typed(), rhs).into()
            }
            (BinOp::Sub, ValueType::I32, ValueType::F32) => {
                let lhs = self.b.f32_from_i32(lhs.unwrap_typed());
                self.b.f32_sub(lhs, rhs.unwrap_typed()).into()
            }

            (BinOp::Mul, ValueType::F32, ValueType::F32) => self
                .b
                .f32_mul(lhs.unwrap_typed(), rhs.unwrap_typed())
                .into(),
            (BinOp::Mul, ValueType::F32, ValueType::I32) => {
                let rhs = self.b.f32_from_i32(rhs.unwrap_typed());
                self.b.f32_mul(lhs.unwrap_typed(), rhs).into()
            }
            (BinOp::Mul, ValueType::I32, ValueType::F32) => {
                let lhs = self.b.f32_from_i32(lhs.unwrap_typed());
                self.b.f32_mul(lhs, rhs.unwrap_typed()).into()
            }

            (BinOp::Div, ValueType::F32, ValueType::F32) => self
                .b
                .f32_div(lhs.unwrap_typed(), rhs.unwrap_typed())
                .into(),
            (BinOp::Div, ValueType::F32, ValueType::I32) => {
                let rhs = self.b.f32_from_i32(rhs.unwrap_typed());
                self.b.f32_div(lhs.unwrap_typed(), rhs).into()
            }
            (BinOp::Div, ValueType::I32, ValueType::F32) => {
                let lhs = self.b.f32_from_i32(lhs.unwrap_typed());
                self.b.f32_div(lhs, rhs.unwrap_typed()).into()
            }

            (BinOp::Pow, ValueType::F32, ValueType::F32) => self
                .b
                .f32_powf(lhs.unwrap_typed(), rhs.unwrap_typed())
                .into(),
            (BinOp::Pow, ValueType::F32, ValueType::I32) => self
                .b
                .f32_powi(lhs.unwrap_typed(), rhs.unwrap_typed())
                .into(),
            (BinOp::Pow, ValueType::I32, ValueType::F32) => {
                let lhs = self.b.f32_from_i32(lhs.unwrap_typed());
                self.b.f32_powf(lhs, rhs.unwrap_typed()).into()
            }

            _ => unreachable!(),
        }
    }

    fn intrinsic<'a, P>(&mut self, _id: ExprId, kind: Intrinsic, mut params: P) -> DynNewValueId
    where
        P: ExactSizeIterator<Item = Self::In<'a>>,
    {
        match kind {
            Intrinsic::Exp => self.b.f32_exp(params.next().unwrap().unwrap_typed()).into(),
            Intrinsic::Log => self.b.f32_lg(params.next().unwrap().unwrap_typed()).into(),
            Intrinsic::Ln => self.b.f32_ln(params.next().unwrap().unwrap_typed()).into(),
            Intrinsic::Sin => self.b.f32_sin(params.next().unwrap().unwrap_typed()).into(),
            Intrinsic::Cos => self.b.f32_cos(params.next().unwrap().unwrap_typed()).into(),
            Intrinsic::Tan => self.b.f32_tan(params.next().unwrap().unwrap_typed()).into(),
            Intrinsic::Cot => self.b.f32_cot(params.next().unwrap().unwrap_typed()).into(),
            Intrinsic::Abs => self.b.f32_abs(params.next().unwrap().unwrap_typed()).into(),
            Intrinsic::Min => {
                let [lhs, rhs] = [params.next().unwrap(), params.next().unwrap()];
                self.b
                    .f32_min(lhs.unwrap_typed(), rhs.unwrap_typed())
                    .into()
            }
            Intrinsic::Max => {
                let [lhs, rhs] = [params.next().unwrap(), params.next().unwrap()];
                self.b
                    .f32_max(lhs.unwrap_typed(), rhs.unwrap_typed())
                    .into()
            }
        }
    }

    fn var(&mut self, id: ExprId, _name: Symbol) -> DynNewValueId {
        match (self.ctx.expr_ty(id), self.ctx.var_from_expr(id)) {
            (ValueType::I32, VarKind::Param(param)) => self.b.i32_param(param).into(),
            (ValueType::F32, VarKind::Param(param)) => self.b.f32_param(param).into(),
            _ => unreachable!(),
        }
    }

    fn lit(&mut self, _id: ExprId, kind: LitKind) -> DynNewValueId {
        match kind {
            LitKind::I32(value) => self.b.i32_const(value).into(),
            LitKind::F32(value) => self.b.f32_const(value).into(),
        }
    }

    fn err(&mut self, _id: ExprId, _inner: Option<DynNewValueId>) -> DynNewValueId {
        todo!()
    }
}
