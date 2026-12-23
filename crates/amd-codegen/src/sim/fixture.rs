// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in trace of a single verified evaluation for differential HIP replay.
//! Keep raw allocation bytes and relocate only ABI-declared device pointers.
use super::{SimError, SimMemory};
use crate::AmdArtifact;
use std::{cell::RefCell, fs, io::Write, path::Path};

struct Allocation {
    name: &'static str,
    va: u64,
    input: Vec<u8>,
    expected: Vec<u8>,
}
#[derive(Default)]
pub struct Trace {
    buffers: Vec<Allocation>,
    submissions: Vec<(u32, u32, Vec<u8>)>,
}
thread_local! {static ACTIVE:RefCell<Option<Trace>>=const{RefCell::new(None)};}
pub fn begin() {
    ACTIVE.set(Some(Trace::default()));
}
pub fn finish() -> Result<Trace, String> {
    ACTIVE
        .take()
        .filter(|t| !t.submissions.is_empty())
        .ok_or("missing decoded dispatch".into())
}
pub(super) fn before(mem: &SimMemory, ka: u64, grid: u32, block: u32) -> Result<(), SimError> {
    ACTIVE.with_borrow_mut(|opt| {
        let Some(t) = opt else { return Ok(()) };
        let args = mem
            .payload_at(ka)
            .ok_or_else(|| SimError::InvalidLaunch("missing kernarg allocation".into()))?;
        if t.submissions.is_empty() {
            for b in mem.buffers.iter().filter(|b| b.base_va != ka) {
                t.buffers.push(Allocation {
                    name: b.name,
                    va: b.base_va,
                    input: b.payload().to_vec(),
                    expected: vec![],
                });
            }
        }
        t.submissions.push((grid, block, args.to_vec()));
        Ok(())
    })
}
pub(super) fn after(mem: &SimMemory) {
    ACTIVE.with_borrow_mut(|opt| {
        if let Some(t) = opt {
            for b in &mut t.buffers {
                if let Some(payload) = mem.payload_at(b.va) {
                    b.expected.clear();
                    b.expected.extend_from_slice(payload);
                }
            }
        }
    })
}
impl Trace {
    pub fn save(self, dir: &Path, artifact: &AmdArtifact) -> Result<(), String> {
        let contract = artifact.contract();
        let err = |e: std::io::Error| e.to_string();
        fs::create_dir(dir).map_err(err)?;
        fs::write(dir.join("program.hsaco"), artifact.hsaco_bytes()).map_err(err)?;
        let mut f = fs::File::create(dir.join("launch.txt")).map_err(err)?;
        writeln!(f, "entry {}", contract.entry_name).map_err(err)?;
        for (i, b) in self.buffers.iter().enumerate() {
            if b.input.len() != b.expected.len() {
                return Err("allocation changed size".into());
            }
            fs::write(dir.join(format!("{i}.in")), &b.input).map_err(err)?;
            if b.input != b.expected {
                fs::write(dir.join(format!("{i}.out")), &b.expected).map_err(err)?;
            }
            writeln!(f, "buffer {i} {} {}", b.name, b.input.len()).map_err(err)?;
        }
        for (grid, block, args) in self.submissions {
            write!(f, "dispatch {grid} {block}").map_err(err)?;
            for a in &contract.abi.args {
                let mut value = [0; 8];
                let size = a.size as usize;
                if size > 8 {
                    return Err("unsupported HIP argument".into());
                }
                let off = a.offset as usize;
                value[..size].copy_from_slice(args.get(off..off + size).ok_or("short kernarg")?);
                let n = u64::from_le_bytes(value);
                if a.is_global_buffer {
                    let (i, b) = self
                        .buffers
                        .iter()
                        .enumerate()
                        .find(|(_, b)| n >= b.va && n - b.va < (b.input.len() as u64).max(1))
                        .ok_or("unmapped ABI pointer")?;
                    write!(f, " p{i}+{}", n - b.va).map_err(err)?;
                } else {
                    write!(f, " {n}").map_err(err)?;
                }
            }
            writeln!(f).map_err(err)?;
        }
        Ok(())
    }
}
