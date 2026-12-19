//! Typed kernel IR, PTX and AIR lowering, and a deterministic CPU execution model.

pub mod air;
pub mod builder;
pub mod interp;
pub mod ir;
mod opt;
pub mod printf;
pub mod ptx;
pub mod requirements;
mod softfloat;
mod text;
pub mod texture;
mod verify;

use std::fmt;

/// Compiler effort, independent of arithmetic permissions and launch mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OptimizationTier {
    O1,
    #[default]
    O2,
    O3,
}

/// An IR, lowering, or execution error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub(crate) fn error(message: impl Into<String>) -> Error {
    Error(message.into())
}
