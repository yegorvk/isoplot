use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use crate::Diagnostic;
use crate::ast::{Ast, LitKind};
use crate::symbol::Interner;
use crate::{
    ast::{BinOp, ExprId, Intrinsic, UnOp, Visitor},
    symbol::Symbol,
};
use isoplot_tape::{ParamIndex, ValueType};

pub(crate) struct ParamBindings<'a> {
    params: &'a [(&'a str, ValueType)],
}

impl<'a> ParamBindings<'a> {
    pub(crate) fn new(params: &'a [(&'a str, ValueType)]) -> Self {
        if let Some(name) = find_duplicate(params.iter().map(|(name, _)| *name)) {
            panic!("duplicate parameter `{name}`");
        }

        Self { params }
    }

    fn get(&self, name: &str) -> Option<(ParamIndex, ValueType)> {
        for (i, (p, ty)) in self.params.iter().enumerate() {
            if name == *p {
                return Some((ParamIndex(i.try_into().unwrap()), *ty));
            }
        }

        None
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) enum VarKind {
    Param(ParamIndex),
}

#[derive(Debug)]
pub(crate) struct Context {
    ty: HashMap<ExprId, ValueType>,
    var: HashMap<ExprId, VarKind>,
}

impl Context {
    pub(crate) fn expr_ty(&self, id: ExprId) -> ValueType {
        self.ty[&id]
    }

    pub(crate) fn var_from_expr(&self, id: ExprId) -> VarKind {
        self.var[&id]
    }
}

pub(crate) fn resolve(
    ast: &Ast,
    interner: &Interner,
    bindings: &ParamBindings<'_>,
    _diags: &mut Vec<Diagnostic>,
) -> Context {
    let mut resolver = Resolver {
        interner,
        bindings,
        var: HashMap::new(),
    };

    let mut ty_map = HashMap::new();

    let result_ty = ast.fold_map(&mut resolver, |id, ty| {
        ty_map.insert(id, ty);
        ty
    });

    if result_ty != ValueType::F32 {
        todo!()
    }

    Context {
        ty: ty_map,
        var: resolver.var,
    }
}

struct Resolver<'a> {
    interner: &'a Interner,
    bindings: &'a ParamBindings<'a>,
    var: HashMap<ExprId, VarKind>,
}

impl Visitor for Resolver<'_> {
    type In<'a> = ValueType;
    type Out = ValueType;

    fn un_op(&mut self, _id: ExprId, op: UnOp, operand: ValueType) -> Self::Out {
        match (op, operand) {
            (UnOp::Plus | UnOp::Minus, ValueType::F32 | ValueType::I32) => operand,
            _ => todo!(),
        }
    }

    fn bin_op(&mut self, _id: ExprId, op: BinOp, lhs: ValueType, rhs: ValueType) -> Self::Out {
        match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul => match (lhs, rhs) {
                (ValueType::I32, ValueType::I32) => ValueType::I32,
                (ValueType::I32, ValueType::F32)
                | (ValueType::F32, ValueType::I32)
                | (ValueType::F32, ValueType::F32) => ValueType::F32,
                _ => todo!(),
            },
            BinOp::Div | BinOp::Pow => match (lhs, rhs) {
                (ValueType::F32, ValueType::F32)
                | (ValueType::F32, ValueType::I32)
                | (ValueType::I32, ValueType::F32) => ValueType::F32,
                _ => todo!(),
            },
        }
    }

    fn intrinsic<'a, P>(&mut self, _id: ExprId, kind: Intrinsic, params: P) -> Self::Out
    where
        P: ExactSizeIterator<Item = Self::In<'a>>,
    {
        match kind {
            Intrinsic::Exp
            | Intrinsic::Log
            | Intrinsic::Ln
            | Intrinsic::Sin
            | Intrinsic::Cos
            | Intrinsic::Tan
            | Intrinsic::Cot
            | Intrinsic::Abs => {
                if !params.eq([ValueType::F32]) {
                    todo!()
                }
                ValueType::F32
            }
            Intrinsic::Min | Intrinsic::Max => {
                if !params.eq([ValueType::F32, ValueType::F32]) {
                    todo!()
                }
                ValueType::F32
            }
        }
    }

    fn var(&mut self, id: ExprId, name: Symbol) -> Self::Out {
        let name = self.interner.resolve(name).unwrap();
        let Some((param, ty)) = self.bindings.get(name) else {
            todo!();
        };
        self.var.insert(id, VarKind::Param(param));
        ty
    }

    fn lit(&mut self, _id: ExprId, value: LitKind) -> Self::Out {
        match value {
            LitKind::I32(_) => ValueType::I32,
            LitKind::F32(_) => ValueType::F32,
        }
    }

    fn err(&mut self, _id: ExprId, _inner: Option<ValueType>) -> Self::Out {
        todo!()
    }
}

fn find_duplicate<T, I>(elems: I) -> Option<T>
where
    T: Copy + Eq + Hash,
    I: IntoIterator<Item = T>,
{
    let mut seen = HashSet::new();

    for elem in elems.into_iter() {
        if !seen.insert(elem) {
            return Some(elem);
        }
    }

    None
}
