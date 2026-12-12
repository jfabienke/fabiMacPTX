//! Typed kernel IR, PTX lowering, and a deterministic CPU execution model.

pub mod builder;
pub mod interp;
pub mod ir;
mod opt;
pub mod ptx;
mod softfloat;
mod text;
mod verify;

use std::fmt;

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
