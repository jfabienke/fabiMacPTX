// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pair execution-mask regions and loop markers before encoding or simulation.
use crate::{AgxInst as I, CodecError};

pub(crate) fn links(insts: &[I]) -> Result<Vec<usize>, CodecError> {
    if !insts.iter().any(|i| i.is_region()) {
        return Ok(Vec::new());
    }
    let mut links = vec![0; insts.len()];
    let mut stack = Vec::new();
    for (idx, inst) in insts.iter().enumerate() {
        let invalid = || CodecError::InvalidField {
            offset: idx,
            detail: "invalid structured execution mask or loop",
        };
        match inst {
            I::Mask { .. } | I::LoopHead => {
                // Repeat restores its own test mask before branching. An
                // enclosing mask remains in force across every iteration.
                stack.push(idx);
            }
            I::EndMask | I::Repeat { .. } => {
                let open = stack.pop().ok_or_else(invalid)?;
                if matches!(inst, I::EndMask) != matches!(insts[open], I::Mask { .. }) {
                    return Err(invalid());
                }
                links[open] = idx;
                links[idx] = open;
            }
            I::Stop if !stack.is_empty() => return Err(invalid()),
            I::ICmpGeBranch { .. } | I::JmpExecAny { .. } | I::JmpExecNone { .. } => {
                return Err(invalid());
            }
            _ => {}
        }
    }
    if let Some(offset) = stack.pop() {
        return Err(CodecError::InvalidField {
            offset,
            detail: "unterminated control region",
        });
    }
    Ok(links)
}
