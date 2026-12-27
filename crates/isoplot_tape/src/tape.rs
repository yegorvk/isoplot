mod builder;
mod instr;

use derive_where::derive_where;
use std::marker::PhantomData;

use crate::{ValueType, schema::Schema};
pub use builder::{DynNewValueId, NewValueId, TapeBuilder};
pub use instr::{DynValueId, Instr, ParamIndex, ValueId, ValueRepr};

#[derive(Debug)]
pub struct ValidateError(());

#[derive_where(Clone, Debug)]
pub struct Tape<I, R> {
    inner: DynTape,
    _marker: PhantomData<fn(I) -> R>,
}

impl<I: Schema, R: Schema> Tape<I, R> {
    pub fn new(tape: DynTape) -> Result<Self, ValidateError> {
        if !tape.params.iter().copied().eq(I::field_tys()) {
            return Err(ValidateError(()));
        }

        let result_tys = tape
            .instrs
            .iter()
            .rev()
            .take(R::NUM_FIELDS)
            .rev()
            .map(Instr::result_ty);

        if !result_tys.eq(R::field_tys()) {
            return Err(ValidateError(()));
        }

        Ok(Self {
            inner: tape,
            _marker: PhantomData,
        })
    }

    pub fn as_raw(&self) -> &DynTape {
        &self.inner
    }

    pub fn instrs(&self) -> &[Instr] {
        self.inner.instrs()
    }
}

#[derive(Clone, Debug)]
pub struct DynTape {
    params: Vec<ValueType>,
    instrs: Vec<Instr>,
}

impl DynTape {
    pub fn new(params: Vec<ValueType>, instrs: Vec<Instr>) -> Result<Self, ValidateError> {
        if !Self::validate(&params, &instrs) {
            return Err(ValidateError(()));
        }
        Ok(Self { params, instrs })
    }

    pub fn builder(params: Vec<ValueType>) -> TapeBuilder {
        TapeBuilder::new(params)
    }

    pub fn params(&self) -> &[ValueType] {
        &self.params
    }

    pub fn instrs(&self) -> &[Instr] {
        &self.instrs
    }

    fn validate(params: &[ValueType], instrs: &[Instr]) -> bool {
        for (i, instr) in instrs.iter().enumerate() {
            for src_id in instr.sources() {
                if src_id.index() >= i || src_id.ty != instrs[src_id.index()].result_ty() {
                    return false;
                }
            }

            if let Instr::I32Param(index) | Instr::BoolParam(index) | Instr::F32Param(index) = instr
            {
                if index.0 as usize >= params.len() || instr.result_ty() != params[index.0 as usize]
                {
                    return false;
                }
            }
        }

        true
    }
}
