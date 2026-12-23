// SPDX-License-Identifier: MIT OR Apache-2.0
//! Export only objects that agree with KIR and an independent scalar reference.
#[path = "tensor/fixture.rs"]
mod fixture;
use kir_runtime::amd::AmdCompiler;
use std::{fs, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("expected output directory")?,
    );
    fs::create_dir_all(&dir)?;
    println!("name,seed,code_bytes,inst_count,sgprs,vgprs");
    for dense in [true, false] {
        for bf in [false, true] {
            let p = fixture::compile(dense, bf, AmdCompiler::mi350x(64))?;
            let art = p.artifact();
            let report = art.report();
            let name = format!(
                "{}_{}",
                if dense { "wmma" } else { "mma" },
                if bf { "bf16" } else { "f16" }
            );
            fs::write(dir.join(format!("{name}.hsaco")), art.hsaco_bytes())?;
            fs::write(dir.join(format!("{name}.ptx")), fixture::source(dense, bf))?;
            for seed in [42, 777, 0x1234abcd] {
                let data = fixture::check(&p, dense, bf, seed)?;
                p.grid(data.each_ref().map(Vec::len), 32)?;
                fs::write(dir.join(format!("{name}_{seed}.bin")), data.concat())?;
                println!(
                    "{name},{seed},{},{},{},{}",
                    report.code_bytes, report.inst_count, report.sgpr_count, report.vgpr_count
                );
            }
        }
    }
    Ok(())
}
