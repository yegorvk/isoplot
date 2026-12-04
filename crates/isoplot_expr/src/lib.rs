mod backend;
mod diag;
mod frontend;
mod kernel;
mod layout;

pub use backend::Fallback;
pub use diag::{BytePos, Diagnostic, Span};
pub use kernel::{Evaluate, Kernel};
pub use layout::{Layout, Tile};

#[cfg(feature = "cranelift")]
pub use backend::Cranelift;

use isoplot_tape::{Schema, Slot, Tape};
use thiserror::Error;

use self::frontend::{ParamBindings, ParseError, Parsed, ValidateError, parse};

#[derive(Error, Debug)]
#[error(transparent)]
pub struct CompileError {
    #[from]
    kind: ErrorKind,
}

impl CompileError {
    pub fn diagnostics(&self) -> &[Diagnostic] {
        match &self.kind {
            ErrorKind::Parse(e) => e.diagnostics(),
            ErrorKind::Validate(e) => e.diagnostics(),
        }
    }
}

#[derive(Error, Debug)]
enum ErrorKind {
    #[error(transparent)]
    Parse(#[from] ParseError),

    #[error(transparent)]
    Validate(#[from] ValidateError),
}

pub fn compile<I: Schema>(
    params: &[&str],
    source: &str,
) -> Result<Tape<I, Slot<f32>>, CompileError> {
    let bindings = ParamBindings::<I>::new(params);
    let (parsed, mut diagnostics) = parse(source);
    let validated = parsed.validate(&bindings);

    if !diagnostics.is_empty() {
        if let Err(error) = &validated {
            diagnostics.extend_from_slice(error.diagnostics());
        }
        return Err(ErrorKind::Parse(ParseError::new(diagnostics)).into());
    }

    Ok(validated.map_err(ErrorKind::from)?.lower_to_tape())
}

pub fn dump_ast<I: Schema>(params: &[&str], source: &str) -> (Parsed, Vec<Diagnostic>) {
    let (parsed, mut diagnostics) = parse(source);
    if let Err(error) = parsed.validate(&ParamBindings::<I>::new(params)) {
        diagnostics.extend_from_slice(error.diagnostics());
    }
    (parsed, diagnostics)
}
