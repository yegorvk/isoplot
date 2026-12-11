use std::{
    fmt,
    marker::PhantomData,
    ops::{Index, Range},
};

use crate::{diag::Span, symbol::Symbol};

#[derive(Copy, Clone, PartialEq, Debug)]
pub(crate) enum LitKind {
    I32(i32),
    F32(f32),
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub(crate) struct ExprId(u32);

#[derive(Copy, Clone, Debug)]
struct MultiExprId {
    start: u32,
    end: u32,
}

impl MultiExprId {
    fn usize_range(self) -> Range<usize> {
        (self.start as usize)..(self.end as usize)
    }
}

type Brand<'b> = PhantomData<fn(&'b ()) -> &'b ()>;

pub(crate) struct AstBuilder<'b> {
    nodes: Vec<Expr>,
    orphans: u32,
    _brand: Brand<'b>,
}

impl<'b> AstBuilder<'b> {
    pub(crate) fn un_op(
        &mut self,
        op_span: Span,
        op: UnOp,
        operand: NewAstNode<'b>,
    ) -> NewAstNode<'b> {
        let span = op_span.chain(operand.node.span);
        let operand = self.consume(operand);
        self.emit(span, ExprKind::UnOp(op, operand))
    }

    pub(crate) fn bin_op(
        &mut self,
        op: BinOp,
        lhs: NewAstNode<'b>,
        rhs: NewAstNode<'b>,
    ) -> NewAstNode<'b> {
        let span = lhs.node.span.chain(rhs.node.span);
        let (lhs, rhs) = (self.consume(lhs), self.consume(rhs));
        self.emit(span, ExprKind::BinOp(op, lhs, rhs))
    }

    pub(crate) fn intrinsic(
        &mut self,
        mut span: Span,
        intrinsic: Intrinsic,
        args: impl IntoIterator<Item = NewAstNode<'b>>,
    ) -> NewAstNode<'b> {
        let start = self.nodes.len() as u32;

        for arg in args {
            span = span.chain(arg.node.span);
            self.consume(arg);
        }

        let end = self.nodes.len() as u32;

        self.emit(
            span,
            ExprKind::Intrinsic(intrinsic, MultiExprId { start, end }),
        )
    }

    pub(crate) fn lit(&mut self, span: Span, value: LitKind) -> NewAstNode<'b> {
        self.emit(span, ExprKind::Lit(value))
    }

    pub(crate) fn var(&mut self, span: Span, name: Symbol) -> NewAstNode<'b> {
        self.emit(span, ExprKind::Var(name))
    }

    pub(crate) fn error(&mut self, span: Span, inner: Option<NewAstNode<'b>>) -> NewAstNode<'b> {
        match inner {
            Some(inner) => {
                let span = inner.node.span.chain(span);
                let inner = self.consume(inner);
                self.emit(span, ExprKind::Error(Some(inner)))
            }
            None => self.emit(span, ExprKind::Error(None)),
        }
    }

    fn consume(&mut self, id: NewAstNode<'b>) -> ExprId {
        assert_ne!(self.orphans, 0);
        self.orphans -= 1;
        let new_id: u32 = self.nodes.len().try_into().unwrap();
        self.nodes.push(id.node);
        ExprId(new_id)
    }

    fn emit(&mut self, span: Span, kind: ExprKind) -> NewAstNode<'b> {
        self.orphans += 1;
        NewAstNode {
            node: Expr { kind, span },
            _brand: PhantomData,
        }
    }
}

#[must_use]
pub(crate) struct NewAstNode<'b> {
    node: Expr,
    _brand: Brand<'b>,
}

pub(crate) struct Ast {
    nodes: Vec<Expr>,
}

impl Ast {
    pub(crate) fn build<F>(f: F) -> Self
    where
        F: for<'b> FnOnce(&mut AstBuilder<'b>) -> NewAstNode<'b>,
    {
        let mut builder = AstBuilder {
            nodes: vec![],
            orphans: 0,
            _brand: PhantomData,
        };

        let root = f(&mut builder);

        if builder.orphans > 1 {
            panic!("AST must not contain orphaned nodes");
        }

        if builder.orphans == 0 {
            unreachable!("AST cannot be empty");
        }

        builder.consume(root);

        Ast {
            nodes: builder.nodes,
        }
    }

    pub(crate) fn fold_map<V, F, T, B>(&self, mut folder: V, mut f: F) -> T
    where
        V: for<'a> Visitor<In<'a> = T, Out = B>,
        F: FnMut(ExprId, B) -> T,
    {
        let mut accs: Vec<Option<T>> = Vec::with_capacity(self.nodes.len());

        for (index, node) in self.nodes.iter().enumerate() {
            let id = ExprId(index as u32);

            let acc = match node.kind {
                ExprKind::UnOp(op, operand) => {
                    let operand = accs[operand.0 as usize].take().unwrap();
                    folder.un_op(id, op, operand)
                }
                ExprKind::BinOp(op, lhs, rhs) => {
                    let lhs = accs[lhs.0 as usize].take().unwrap();
                    let rhs = accs[rhs.0 as usize].take().unwrap();
                    folder.bin_op(id, op, lhs, rhs)
                }
                ExprKind::Intrinsic(intrinsic, args) => {
                    let args = accs[args.usize_range()]
                        .iter_mut()
                        .map(|arg| arg.take().unwrap());

                    folder.intrinsic(id, intrinsic, args)
                }
                ExprKind::Var(name) => folder.var(id, name),
                ExprKind::Lit(value) => folder.lit(id, value),
                ExprKind::Error(inner) => {
                    let inner = inner.map(|inner| accs[inner.0 as usize].take().unwrap());
                    folder.err(id, inner)
                }
            };

            accs.push(Some(f(id, acc)));
        }

        accs.pop().unwrap().unwrap()
    }

    pub(crate) fn fold<V, Acc>(&self, folder: V) -> Acc
    where
        V: for<'a> Visitor<In<'a> = Acc, Out = Acc>,
    {
        self.fold_map(folder, |_, acc| acc)
    }
}

impl Index<ExprId> for Ast {
    type Output = Expr;

    fn index(&self, index: ExprId) -> &Self::Output {
        &self.nodes[index.0 as usize]
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct Expr {
    kind: ExprKind,
    pub(crate) span: Span,
}

#[derive(Copy, Clone, Debug)]
enum ExprKind {
    UnOp(UnOp, ExprId),
    BinOp(BinOp, ExprId, ExprId),
    Intrinsic(Intrinsic, MultiExprId),
    Var(Symbol),
    Lit(LitKind),
    Error(Option<ExprId>),
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(crate) enum Intrinsic {
    Exp,
    Log,
    Ln,
    Sin,
    Cos,
    Tan,
    Cot,
    Abs,
    Min,
    Max,
}

impl Intrinsic {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Intrinsic::Exp => "exp",
            Intrinsic::Log => "log",
            Intrinsic::Ln => "ln",
            Intrinsic::Sin => "sin",
            Intrinsic::Cos => "cos",
            Intrinsic::Tan => "tan",
            Intrinsic::Cot => "cot",
            Intrinsic::Abs => "abs",
            Intrinsic::Min => "min",
            Intrinsic::Max => "max",
        }
    }
}

impl fmt::Display for Intrinsic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(crate) enum UnOp {
    Plus,
    Minus,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

pub(crate) trait Visitor {
    /// The input type
    type In<'a>;

    /// The output type
    type Out;

    /// Transforms a unary operator expression (e.g., `-A`).
    fn un_op(&mut self, id: ExprId, op: UnOp, operand: Self::In<'_>) -> Self::Out;

    /// Transforms a binary operator expression (e.g., `A + B`).
    fn bin_op(&mut self, id: ExprId, op: BinOp, lhs: Self::In<'_>, rhs: Self::In<'_>) -> Self::Out;

    fn intrinsic<'a, P>(&mut self, id: ExprId, kind: Intrinsic, params: P) -> Self::Out
    where
        P: ExactSizeIterator<Item = Self::In<'a>>;

    /// Transforms a variable expression (e.g., `x`).
    fn var(&mut self, id: ExprId, name: Symbol) -> Self::Out;

    /// Transforms a literal expression (e.g., `123.56`).
    fn lit(&mut self, id: ExprId, value: LitKind) -> Self::Out;

    /// Transforms an error node.
    fn err(&mut self, id: ExprId, inner: Option<Self::In<'_>>) -> Self::Out;
}

impl<V: Visitor> Visitor for &mut V {
    type In<'a> = <V as Visitor>::In<'a>;
    type Out = <V as Visitor>::Out;

    fn un_op(&mut self, id: ExprId, op: UnOp, operand: Self::In<'_>) -> Self::Out {
        <V as Visitor>::un_op(self, id, op, operand)
    }

    fn bin_op(&mut self, id: ExprId, op: BinOp, lhs: Self::In<'_>, rhs: Self::In<'_>) -> Self::Out {
        <V as Visitor>::bin_op(self, id, op, lhs, rhs)
    }

    fn intrinsic<'a, P>(&mut self, id: ExprId, kind: Intrinsic, params: P) -> Self::Out
    where
        P: ExactSizeIterator<Item = Self::In<'a>>,
    {
        <V as Visitor>::intrinsic(self, id, kind, params)
    }

    fn var(&mut self, id: ExprId, name: Symbol) -> Self::Out {
        <V as Visitor>::var(self, id, name)
    }

    fn lit(&mut self, id: ExprId, value: LitKind) -> Self::Out {
        <V as Visitor>::lit(self, id, value)
    }

    fn err(&mut self, id: ExprId, inner: Option<Self::In<'_>>) -> Self::Out {
        <V as Visitor>::err(self, id, inner)
    }
}
