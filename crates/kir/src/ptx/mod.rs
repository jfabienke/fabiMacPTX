//! Lowering from normalized PTX entries and a small source adapter.

mod lower;
mod source;

use std::fmt;
use std::sync::Arc;

pub use lower::{lower, lower_entry};
pub use source::{TextEntry, text_entries};

use crate::Error;
use crate::ir::{Space, Type};

/// A PTX register declaration after register groups have been expanded.
#[derive(Clone, Debug)]
pub struct Register {
    pub name: String,
    pub ty: Type,
}

/// A named PTX memory object.
#[derive(Clone, Debug)]
pub struct Object {
    pub name: String,
    pub space: Space,
    pub ty: Type,
    pub size: usize,
    pub align: usize,
    pub external: bool,
    pub initializer: Option<Arc<str>>,
}

/// The predicate guarding a PTX instruction.
#[derive(Clone, Debug)]
pub struct Guard {
    pub register: String,
    pub inverted: bool,
}

/// A normalized PTX instruction with its full opcode and separate operands.
#[derive(Clone, Debug)]
pub struct Instruction {
    pub opcode: String,
    pub operands: Vec<String>,
    pub guard: Option<Guard>,
}

/// An instruction or a branch label in source order.
#[derive(Clone, Debug)]
pub enum Item {
    Label(String),
    Inst(Instruction),
    Rejected { opcode: String, reason: Error },
}

/// The normalized input needed to lower a PTX entry.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub address_bits: u32,
    pub params: Vec<Object>,
    pub objects: Vec<Object>,
    pub registers: Vec<Register>,
    pub body: Vec<Item>,
}

/// Adapts a parser's kernel-entry representation to KIR's normalized PTX input.
pub trait PtxInput {
    /// Returns the entries in source order.
    ///
    /// # Errors
    ///
    /// Returns an error if the source cannot be represented by the adapter.
    fn normalize(&self) -> Result<Vec<Entry>, Error>;
}

impl PtxInput for [Entry] {
    fn normalize(&self) -> Result<Vec<Entry>, Error> {
        Ok(self.to_vec())
    }
}

impl PtxInput for str {
    fn normalize(&self) -> Result<Vec<Entry>, Error> {
        text_entries(self)?
            .into_iter()
            .map(|entry| entry.parse())
            .collect()
    }
}

/// A lowering failure, optionally attributed to a full PTX opcode.
#[derive(Debug)]
pub struct LowerError {
    pub entry: String,
    pub opcode: Option<String>,
    pub reason: Error,
}

impl fmt::Display for LowerError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "{}", self.entry)?;
        if let Some(opcode) = &self.opcode {
            write!(out, " {opcode}")?;
        }
        write!(out, ": {}", self.reason)
    }
}

impl std::error::Error for LowerError {}
