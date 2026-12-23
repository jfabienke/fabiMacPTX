// SPDX-License-Identifier: MIT OR Apache-2.0
//! Emit AMD objects and KIR reference expansions without opening a device.
use kir_runtime::cross::{CrossCompiler, ObjectTarget, SumStrategy};
use kir_runtime::{SubgroupSum, SubgroupWidth};
use std::{env, fs, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dest = PathBuf::from(env::args_os().nth(1).ok_or("expected output directory")?);
    fs::create_dir_all(&dest)?;
    let clang = env::var_os("KIR_CLANG").ok_or("select an AMD-enabled Clang with KIR_CLANG")?;
    for (name, target, physical, policy) in [
        (
            "gfx1100-32",
            ObjectTarget::AmdGfx1100,
            32,
            SubgroupWidth::Native,
        ),
        (
            "gfx90a-32",
            ObjectTarget::AmdGfx90a,
            64,
            SubgroupWidth::Logical32,
        ),
        (
            "gfx90a-64",
            ObjectTarget::AmdGfx90a,
            64,
            SubgroupWidth::Native,
        ),
    ] {
        let plan = SubgroupSum::plan(policy, physical, 128)?;
        let compiler = CrossCompiler {
            clang: clang.clone().into(),
            target,
            block_x: plan.block_x(),
        };
        let reference = plan.expand()?;
        fs::write(
            dest.join(format!("{name}.kir")),
            reference.module().to_string(),
        )?;
        for (strategy, label) in [
            (SumStrategy::ReadLane, "readlane"),
            (SumStrategy::Butterfly, "butterfly"),
        ] {
            let obj = compiler.compile_sum(plan, strategy, Default::default())?;
            fs::write(dest.join(format!("{name}-{label}.o")), obj.bytes)?;
        }
    }
    Ok(())
}
