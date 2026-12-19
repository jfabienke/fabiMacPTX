// SPDX-License-Identifier: MIT OR Apache-2.0
//! Emits all six AMD05/AMD06 native `gfx942` HSACO V5 objects into a target directory so external
//! tools (`llvm-readelf`, `llvm-objdump`) can independently inspect ELF headers, notes, and ISA.

use std::path::PathBuf;

use amd_codegen::{SumSchedule, compile_copy_u32, compile_minimal_exit, compile_sum};
use amd_isa::AmdTarget;
use kir::builder::{SubgroupSum, SubgroupWidth};

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map_or_else(|| PathBuf::from("/tmp/amd-native-hsaco"), PathBuf::from);
    if let Err(e) = std::fs::create_dir_all(&out_dir) {
        eprintln!("mkdir failed: {e}");
        std::process::exit(1);
    }

    let target = AmdTarget::mi300x();
    let plan32 = match SubgroupSum::plan(SubgroupWidth::Logical32, 64, 128) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("plan32 failed: {e}");
            std::process::exit(1);
        }
    };
    let plan64 = match SubgroupSum::plan(SubgroupWidth::Native, 64, 128) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("plan64 failed: {e}");
            std::process::exit(1);
        }
    };

    let cases = [
        ("exit_gfx942.hsaco", compile_minimal_exit(target, 128)),
        ("copy_gfx942.hsaco", compile_copy_u32(target, 128)),
        (
            "sum_l32_readlane_gfx942.hsaco",
            compile_sum(plan32, SumSchedule::ReadLane, target),
        ),
        (
            "sum_l32_butterfly_gfx942.hsaco",
            compile_sum(plan32, SumSchedule::Butterfly, target),
        ),
        (
            "sum_n64_readlane_gfx942.hsaco",
            compile_sum(plan64, SumSchedule::ReadLane, target),
        ),
        (
            "sum_n64_butterfly_gfx942.hsaco",
            compile_sum(plan64, SumSchedule::Butterfly, target),
        ),
    ];

    for (fname, res) in cases {
        let art = match res {
            Ok(a) => a,
            Err(e) => {
                eprintln!("{fname} failed: {e}");
                std::process::exit(1);
            }
        };
        let path = out_dir.join(fname);
        if let Err(e) = std::fs::write(&path, art.hsaco_bytes()) {
            eprintln!("write {} failed: {e}", path.display());
            std::process::exit(1);
        }
        let r = art.report();
        let info = art.hsaco_info();
        let kd = info.descriptor;
        println!(
            "{fname}: elf={} B, code={} B, insts={}, arch_sgprs={}, meta_sgprs={}, arch_vgprs={}, rsrc1={:#010x} (alloc_bits={:#05x}), rsrc2={:#010x}, rsrc3={:#010x}, waits={}, spills={}",
            art.hsaco_bytes().len(),
            r.code_bytes,
            r.inst_count,
            r.sgpr_count,
            info.metadata_sgpr_count,
            r.vgpr_count,
            kd.compute_pgm_rsrc1,
            kd.compute_pgm_rsrc1 & 0x3ff,
            kd.compute_pgm_rsrc2,
            kd.compute_pgm_rsrc3,
            r.wait_count,
            r.spill_count
        );
    }
}
