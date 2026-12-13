// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded device printf records. Format strings are static module data.
//! Each slot holds the format offset and up to three signed 32-bit values.
use crate::ir::{Kernel, Space, StaticData};
use crate::{Error, error};

pub(crate) const NAME: &str = "__kir_printf_records";
pub(crate) const CAPACITY: usize = 1024;
pub(crate) const BYTES: usize = 4 + 16 * CAPACITY;

pub(crate) fn format_string(data: &StaticData) -> Result<&str, Error> {
    let end = data
        .initial
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(data.initial.len());
    if end == data.size {
        return Err(error("unterminated printf format"));
    }
    let s = std::str::from_utf8(&data.initial[..end])
        .map_err(|_| error("invalid printf format encoding"))?;
    if s.replace("%d", "").contains('%') || s.matches("%d").count() > 3 {
        return Err(error(
            "device printf supports literal text and up to three %d fields",
        ));
    }
    Ok(s)
}

/// Decode complete records in allocation order after the kernel finishes.
/// Overflow is an explicit execution failure.
pub fn messages(kernel: &Kernel, global: &[u8]) -> Result<Vec<String>, Error> {
    let Some(log) = kernel.data.iter().find(|d| d.name == NAME) else {
        return Ok(Vec::new());
    };
    if log.space != Space::Global || log.size != BYTES {
        return Err(error("invalid printf storage"));
    }
    let start = log.offset as usize;
    let bytes = global
        .get(start..)
        .and_then(|b| b.get(..BYTES))
        .ok_or_else(|| error("missing printf storage"))?;
    let word = |i: usize| u32::from_le_bytes(std::array::from_fn(|b| bytes[4 * i + b]));
    let count = word(0) as usize;
    if count > CAPACITY {
        return Err(error("device printf exceeded 1024 records"));
    }
    let mut messages = Vec::with_capacity(count);
    for i in 0..count {
        let index = 1 + i * 4;
        let offset = u64::from(word(index));
        let fmt = kernel
            .data
            .iter()
            .find(|d| d.space == Space::Global && d.offset == offset && d.name != NAME)
            .ok_or_else(|| error("invalid device printf format pointer"))?;
        let mut line = String::new();
        for (n, part) in format_string(fmt)?.split("%d").enumerate() {
            if n > 0 {
                line.push_str(&(word(index + n) as i32).to_string());
            }
            line.push_str(part);
        }
        messages.push(line);
    }
    Ok(messages)
}
