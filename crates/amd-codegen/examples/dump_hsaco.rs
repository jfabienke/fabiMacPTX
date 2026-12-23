// SPDX-License-Identifier: MIT OR Apache-2.0
//! Emits native `gfx942` or `gfx950` HSACO V5 objects into a target directory so external tools
//! (`llvm-readelf`, `llvm-objdump`) and the AMD08 qualification suite can inspect and run
//! them without requiring a Rust toolchain on the target GPU host.
//!
//! Usage:
//!   dump_hsaco [OUT_DIR] [--target gfx942|gfx950] [--block-x 128] [--manifest]

use std::path::PathBuf;

use amd_codegen::{SumSchedule, compile_copy_u32, compile_minimal_exit, compile_sum};
use amd_isa::AmdTarget;
use kir::builder::{KernelBuilder, SubgroupSum, SubgroupWidth};

fn parse_args() -> (PathBuf, u32, bool, AmdTarget, bool, bool) {
    let mut target = AmdTarget::mi300x();
    let mut args = std::env::args().skip(1);
    let mut out_dir = PathBuf::from("/tmp/amd-native-hsaco");
    let mut block_x: u32 = 128;
    let mut write_manifest = false;
    let mut pointwise = false;
    let mut vectorized = false;
    let mut saw_positional = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--target" => {
                target = match args.next().as_deref() {
                    Some("gfx942") => AmdTarget::mi300x(),
                    Some("gfx950") => AmdTarget::mi350x(),
                    _ => {
                        eprintln!("--target requires gfx942 or gfx950");
                        std::process::exit(2);
                    }
                };
            }
            "--block-x" => {
                let Some(val) = args.next() else {
                    eprintln!("--block-x requires an integer argument");
                    std::process::exit(2);
                };
                block_x = match val.parse::<u32>() {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("invalid --block-x `{val}`: {e}");
                        std::process::exit(2);
                    }
                };
            }
            "--vectorized" => vectorized = true,
            "--pointwise" => pointwise = true,
            "--manifest" => {
                write_manifest = true;
            }
            _ if !saw_positional && !arg.starts_with("--") => {
                out_dir = PathBuf::from(arg);
                saw_positional = true;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    (
        out_dir,
        block_x,
        write_manifest,
        target,
        pointwise,
        vectorized,
    )
}

fn main() {
    let (out_dir, block_x, write_manifest, target, pointwise, vectorized) = parse_args();
    if let Err(e) = std::fs::create_dir_all(&out_dir) {
        eprintln!("mkdir failed: {e}");
        std::process::exit(1);
    }

    let plan32 = match SubgroupSum::plan(SubgroupWidth::Logical32, 64, block_x) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("plan32 failed: {e}");
            std::process::exit(1);
        }
    };
    let plan64 = match SubgroupSum::plan(SubgroupWidth::Native, 64, block_x) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("plan64 failed: {e}");
            std::process::exit(1);
        }
    };

    let cpu = target.arch().processor();
    let suffix = if block_x == 128 {
        format!("{cpu}.hsaco")
    } else {
        format!("b{block_x}_{cpu}.hsaco")
    };

    let mut cases = vec![
        (
            format!("exit_{suffix}"),
            "exit",
            0u32,
            compile_minimal_exit(target, block_x),
        ),
        (
            format!("copy_{suffix}"),
            "copy",
            0u32,
            compile_copy_u32(target, block_x),
        ),
        (
            format!("sum_l32_readlane_{suffix}"),
            "sum_l32_readlane",
            32u32,
            compile_sum(plan32, SumSchedule::ReadLane, target),
        ),
        (
            format!("sum_l32_butterfly_{suffix}"),
            "sum_l32_butterfly",
            32u32,
            compile_sum(plan32, SumSchedule::Butterfly, target),
        ),
        (
            format!("sum_n64_readlane_{suffix}"),
            "sum_n64_readlane",
            64u32,
            compile_sum(plan64, SumSchedule::ReadLane, target),
        ),
        (
            format!("sum_n64_butterfly_{suffix}"),
            "sum_n64_butterfly",
            64u32,
            compile_sum(plan64, SumSchedule::Butterfly, target),
        ),
    ];

    if pointwise || vectorized {
        for (name, wide_name) in [
            ("copy", "copy_x4"),
            ("accumulate", "accumulate_x4"),
            ("select", "select_x4"),
        ] {
            let mut b = KernelBuilder::new(name);
            let x = b.input::<u32>("x");
            let y = b.inout::<u32>("y");
            let i = b.global_id_x_i32();
            let a = b.load(x, i);
            let out = if name == "copy" {
                a
            } else if name == "accumulate" {
                let v = b.load(y, i);
                b.add(a, v)
            } else {
                let one = b.constant(1u32);
                let zero = b.constant(0u32);
                let odd = b.and_u32(a, one);
                let three = b.constant(3u32);
                let product = b.mul(a, three);
                let seven = b.constant(7u32);
                let even = b.add(product, seven);
                let mask = b.constant(0x9e37_79b9u32);
                let other = b.xor_u32(a, mask);
                b.select_eq_u32(odd, zero, even, other)
            };
            b.store(y, i, out);
            let kernel = b.finish().unwrap_or_else(|e| {
                eprintln!("{name}: {e}");
                std::process::exit(1)
            });
            if vectorized {
                let art = amd_codegen::compile_for_u32_launch(
                    &kernel,
                    target,
                    block_x,
                    block_x as usize * 4,
                    16,
                )
                .and_then(|(a, _)| {
                    if a.contract().elements_per_work_item == 4 {
                        Ok(a)
                    } else {
                        Err(amd_codegen::CodegenError::new(
                            "lower",
                            "expected wide artifact",
                        ))
                    }
                });
                cases.push((format!("{wide_name}_{suffix}"), wide_name, 0, art));
            }
            if pointwise && name != "copy" {
                cases.push((
                    format!("{name}_{suffix}"),
                    name,
                    0,
                    amd_codegen::compile_verified_kernel(&kernel, target, block_x),
                ));
            }
        }
    }
    let mut manifest_entries = Vec::new();
    for (fname, kind, logical_w, res) in cases {
        let art = match res {
            Ok(a) => a,
            Err(e) => {
                eprintln!("{fname} failed: {e}");
                std::process::exit(1);
            }
        };
        let path = out_dir.join(&fname);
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
        manifest_entries.push(format!(
            concat!(
                "    {{\n",
                "      \"file\": \"{fname}\",\n",
                "      \"kind\": \"{kind}\",\n",
                "      \"entry\": \"{entry}\",\n",
                "      \"target_id\": \"{target_id}\",\n",
                "      \"block_x\": {block_x},\n",
                "      \"elements_per_work_item\": {elements},\n",
                "      \"logical_width\": {logical_w},\n",
                "      \"physical_width\": {phys_w},\n",
                "      \"elf_bytes\": {elf_b},\n",
                "      \"code_bytes\": {code_b},\n",
                "      \"inst_count\": {insts},\n",
                "      \"arch_sgprs\": {arch_s},\n",
                "      \"meta_sgprs\": {meta_s},\n",
                "      \"arch_vgprs\": {arch_v},\n",
                "      \"lds_bytes\": {lds},\n",
                "      \"scratch_bytes\": {scratch},\n",
                "      \"wait_count\": {waits},\n",
                "      \"spill_count\": {spills},\n",
                "      \"rsrc1\": \"{rsrc1:#010x}\",\n",
                "      \"rsrc2\": \"{rsrc2:#010x}\",\n",
                "      \"rsrc3\": \"{rsrc3:#010x}\"\n",
                "    }}"
            ),
            fname = fname,
            kind = kind,
            entry = info.entry_name,
            target_id = target.target_id(),
            block_x = block_x,
            elements = art.contract().elements_per_work_item,
            logical_w = logical_w,
            phys_w = target.wave_size(),
            elf_b = art.hsaco_bytes().len(),
            code_b = r.code_bytes,
            insts = r.inst_count,
            arch_s = r.sgpr_count,
            meta_s = info.metadata_sgpr_count,
            arch_v = r.vgpr_count,
            lds = r.lds_bytes,
            scratch = r.scratch_bytes,
            waits = r.wait_count,
            spills = r.spill_count,
            rsrc1 = kd.compute_pgm_rsrc1,
            rsrc2 = kd.compute_pgm_rsrc2,
            rsrc3 = kd.compute_pgm_rsrc3,
        ));
    }

    if write_manifest {
        let mpath = out_dir.join(if block_x == 128 {
            "native_manifest.json".to_owned()
        } else {
            format!("native_manifest_b{block_x}.json")
        });
        let json = format!(
            "{{\n  \"target_id\": \"{}\",\n  \"block_x\": {},\n  \"kernels\": [\n{}\n  ]\n}}\n",
            target.target_id(),
            block_x,
            manifest_entries.join(",\n")
        );
        if let Err(e) = std::fs::write(&mpath, json) {
            eprintln!("write manifest {} failed: {e}", mpath.display());
            std::process::exit(1);
        }
    }
}
