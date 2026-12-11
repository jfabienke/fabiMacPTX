use std::fs;
use std::path::PathBuf;

use kir::ir::Module;
use kir::ptx::{Item, lower_entry, text_entries};

#[test]
#[ignore = "requires local PTX corpus pointed to by KIR_PTX_CORPUS_DIR"]
fn extracted_tier_one_kernels() {
    let Some(dir) = std::env::var_os("KIR_PTX_CORPUS_DIR").map(PathBuf::from) else {
        return;
    };
    let sources: &[(&str, &[&str])] = &[
        (
            "cuda-samples_cpp_0_Introduction_matrixMulDrv_matrixMul_kernel.ptx",
            &[
                "matrixMul_bs8_64bit",
                "matrixMul_bs16_64bit",
                "matrixMul_bs32_64bit",
            ],
        ),
        (
            "cuda-samples_cpp_2_Concepts_and_Techniques_threadMigration_threadMigration_kernel.ptx",
            &["kernelFunction"],
        ),
        (
            "cuda-samples_cpp_6_Performance_LargeKernelParameter_LargeKernelParameter.ptx",
            &[
                "_Z13kernelDefault7param_tPi",
                "_Z16kernelLargeParam13param_large_tPi",
            ],
        ),
        (
            "cuda-samples_cpp_6_Performance_UnifiedMemoryPerf_commonKernels.ptx",
            &["_Z20spinWhileLessThanOnePVj"],
        ),
    ];
    let mut verified = 0;
    for &(path, names) in sources {
        let ptx =
            fs::read_to_string(dir.join(path)).expect("read source from the local FS5 corpus");
        let entries = text_entries(&ptx).expect("find original entries");
        for name in names {
            let input = entries
                .iter()
                .find(|entry| &entry.name == name)
                .expect("specified corpus entry")
                .parse()
                .expect("normalize original entry");
            let bases: Vec<_> = input
                .body
                .iter()
                .filter_map(|item| match item {
                    Item::Label(_) => None,
                    Item::Inst(inst) => inst.opcode.split('.').next(),
                    Item::Rejected { opcode, .. } => panic!("unexpected rejected opcode {opcode}"),
                })
                .collect();
            assert!(
                bases.iter().all(|opcode| matches!(
                    *opcode,
                    "mov"
                        | "add"
                        | "wmma"
                        | "ld"
                        | "setp"
                        | "bra"
                        | "st"
                        | "mul"
                        | "cvt"
                        | "selp"
                        | "shl"
                        | "and"
                        | "fma"
                        | "sub"
                        | "shr"
                        | "shfl"
                        | "bar"
                        | "cvta"
                        | "cp"
                        | "or"
                        | "not"
                        | "ret"
                )),
                "{name}: {bases:?}"
            );
            let kernel = lower_entry(&input).unwrap_or_else(|e| panic!("{path}: {e}"));
            let module = Module {
                kernels: vec![kernel],
            };
            assert_eq!(
                module
                    .to_string()
                    .parse::<Module>()
                    .expect("round-trip verified KIR"),
                module
            );
            verified += 1;
        }
    }
    assert_eq!(verified, 7);
}
