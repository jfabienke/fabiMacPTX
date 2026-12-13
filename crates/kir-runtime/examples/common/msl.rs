//! Benchmark-only ABI adapter for the pointwise OpenCL emitter. No external
//! compiler is invoked. The arithmetic, addresses and control flow come from KIR.
use super::{Result, TAIL};
use kir_runtime::cross::{CrossCompiler, ObjectTarget};
use kir_runtime::{Binding, CompileOptions, Dtype, VerifiedKernel};

pub fn source(program: &VerifiedKernel) -> Result<String> {
    let compiler = CrossCompiler {
        clang: Default::default(),
        target: ObjectTarget::SpirvOpenCl64,
        block_x: 256,
    };
    // The executable already contains the tier's prepared portable program.
    let cl = compiler.source(
        program,
        CompileOptions {
            optimize: false,
            contract: false,
        },
    )?;
    let (_, body) = cl
        .split_once(") {\n")
        .ok_or("unexpected OpenCL signature")?;
    let mut msl = String::from(
        "#include <metal_stdlib>\nusing namespace metal;\n\
        kernel void work(device float *a [[buffer(0)]],constant float *s [[buffer(1)]],\
        constant uint &n [[buffer(2)]],uint tid [[thread_position_in_threadgroup]],\
        uint group_id [[threadgroup_position_in_grid]]) {\n",
    );
    let (mut plane, mut scalar) = (0, 0);
    for (i, binding) in program.bindings().iter().enumerate() {
        let param = match binding {
            Binding::Scalar(Dtype::I32) if Some(i) == program.limit_parameter() => {
                format!("uint p{i} = n - {TAIL}u")
            }
            Binding::Scalar(Dtype::F32) if scalar < 3 => {
                scalar += 1;
                format!("float p{i} = s[{}]", scalar - 1)
            }
            Binding::Input(Dtype::F32) | Binding::InOut(Dtype::F32) => {
                let ptr = format!("device float *p{i} = a + {plane}u * n");
                plane += 1;
                ptr
            }
            _ => return Err("unsupported Metal benchmark binding".into()),
        };
        msl.push_str(&format!("  {param};\n"));
    }
    // Only the fixed builtins in cross::source differ for these fixtures.
    msl.push_str(
        &body
            .replace("get_local_id(0)", "tid")
            .replace("get_group_id(0)", "group_id")
            .replace("as_int(", "as_type<int>(")
            .replace("as_float(", "as_type<float>("),
    );
    Ok(msl)
}
