// SPDX-License-Identifier: MIT OR Apache-2.0
//! Count static memory scheduling patterns in verified gfx950 HSACOs.
//! Read one file path per line and report aggregate counters as JSON.
use amd_codegen::verify_hsaco;
use amd_isa::{AmdInst as I, AmdTarget, SgprPair, decode_program};
use std::io::{self, BufRead};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = AmdTarget::mi350x();
    let mut profiles = 0usize;
    let (mut loads, mut immediate, mut alu_gap, mut pending) = (0usize, 0usize, 0usize, false);
    let (mut spill_reads, mut spill_writes, mut params, mut args) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut wide_spills, mut spill_waits, mut split_stores) = (0usize, 0usize, 0usize);
    for line in io::stdin().lock().lines() {
        let bytes = std::fs::read(line?)?;
        let info = verify_hsaco(&bytes, target)?;
        let off = info.code_file_offset;
        let code = decode_program(target.arch(), &bytes[off..off + info.code_bytes])?;
        profiles += 1;
        for (i, &inst) in code.iter().enumerate() {
            match inst {
                I::GlobalLoadU8 { saddr, .. }
                | I::GlobalLoadU16 { saddr, .. }
                | I::GlobalLoadU32 { saddr, .. }
                | I::GlobalLoadU32x2 { saddr, .. }
                | I::GlobalLoadU32x4 { saddr, .. } => {
                    loads += 1;
                    if matches!(code.get(i+1),Some(I::SWaitCnt(w)) if w.vmcnt==Some(0)) {
                        immediate += 1;
                    }
                    if saddr.0 == 20 && info.descriptor.kernarg_size == 72 {
                        spill_reads += 1;
                    }
                    pending = true;
                }
                I::GlobalStoreU32 {
                    saddr: SgprPair(20),
                    ..
                }
                | I::GlobalStoreU32x2 {
                    saddr: SgprPair(20),
                    ..
                } if info.descriptor.kernarg_size == 72 => {
                    // Preserve the word count when stores are combined.
                    spill_writes += usize::from(inst.global_dwords());
                    wide_spills += usize::from(inst.global_dwords() == 2);
                    if matches!(code.get(i+1),Some(I::SWaitCnt(w)) if w.vmcnt==Some(0)) {
                        spill_waits += 1;
                    }
                }
                I::GlobalStoreU32 {
                    saddr: SgprPair(4),
                    vaddr,
                    offset: 0,
                    ..
                } if info.descriptor.kernarg_size == 72
                    && matches!(code.get(i+1..i+4),
                        Some([I::GlobalStoreU32{saddr:SgprPair(4),vaddr:next,offset:4,..},I::SWaitCnt(w),I::ExecMove{restore:true,..}])
                        if vaddr==*next && w.vmcnt==Some(0)) =>
                {
                    split_stores += 1
                }
                I::SLoad64 {
                    base: SgprPair(0), ..
                }
                | I::SLoad128 {
                    base: SgprPair(0), ..
                } => args += 1,
                I::SLoad128 {
                    base: SgprPair(6), ..
                } if info.descriptor.kernarg_size == 72 => params += 1,
                I::SWaitCnt(w) if w.vmcnt == Some(0) => pending = false,
                I::VMovB32 { .. }
                | I::VAndB32 { .. }
                | I::VOrB32 { .. }
                | I::VXorB32 { .. }
                | I::VAddU32 { .. }
                | I::VSubU32 { .. }
                | I::VAddF32 { .. }
                | I::VMulF32 { .. }
                | I::VLshlrevB32 { .. }
                | I::VLshrrevB32 { .. }
                | I::VCndMaskB32 { .. }
                | I::VTernary { .. }
                | I::VMulLoU32 { .. }
                | I::VFmaF32 { .. }
                | I::VCmpLt { .. }
                | I::VCmpEqU32 { .. }
                | I::VCmpNeU32 { .. }
                    if pending =>
                {
                    alu_gap += 1
                }
                _ => {}
            }
        }
        if pending {
            return Err("missing final vmcnt drain".into());
        }
    }
    let spill_store_instructions = spill_writes - wide_spills;
    println!(
        r#"{{"profiles":{profiles},"global_loads":{loads},"immediate_vm_waits":{immediate},"valu_while_pending":{alu_gap},"spill_loads":{spill_reads},"spill_stores":{spill_writes},"spill_store_instructions":{spill_store_instructions},"spill_store_pairs":{wide_spills},"spill_store_waits":{spill_waits},"masked_store_pairs":{split_stores},"parameter_quads":{params},"kernarg_loads":{args}}}"#
    );
    Ok(())
}
