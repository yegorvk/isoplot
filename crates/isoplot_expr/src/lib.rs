mod ast;
mod codegen;
mod diag;
mod parser;
mod resolver;
mod symbol;
mod token;

use isoplot_tape::{DynTape, ValueType};
use thiserror::Error;

use crate::{resolver::ParamBindings, symbol::Interner};
pub use diag::{BytePos, Diagnostic, Span};

#[derive(Error, Debug)]
#[error("could not compile expression")]
pub struct CompileError {
    diags: Vec<Diagnostic>,
}

impl CompileError {
    fn new(diags: Vec<Diagnostic>) -> Self {
        Self { diags }
    }

    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diags
    }
}

pub fn compile_to_tape(
    source: &str,
    params: &[(&str, ValueType)],
) -> Result<DynTape, CompileError> {
    let mut interner = Interner::default();
    let mut diags = vec![];

    let ast = parser::parse(token::tokenize(source), &mut interner, &mut diags);
    let ctx = resolver::resolve(&ast, &interner, &ParamBindings::new(params), &mut diags);

    if !diags.is_empty() {
        return Err(CompileError::new(diags));
    }

    Ok(codegen::lower_to_tape(
        &ast,
        &ctx,
        params.iter().map(|(_, ty)| *ty).collect(),
    ))
}
