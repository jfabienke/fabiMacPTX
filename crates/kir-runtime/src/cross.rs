//! Optional offline object emission through an explicitly selected Clang toolchain.
//! Accepts the native builder's pointwise subset and explicit subgroup sum plans.
use crate::{
    Backend, Binding, Capabilities, CompileOptions, Dtype, Error, SubgroupSum, VerifiedKernel,
};
use Error::{Compilation, Unsupported};
use kir::ir::{Alu, Cmp, Op, Scalar, Space, Special, Terminator, Type, ValueId};
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ObjectTarget {
    AmdGfx1100,
    AmdGfx90a,
    SpirvOpenCl64,
}

/// Two explicit schedules for the same wrapping integer sum.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum SumStrategy {
    ReadLane,
    Butterfly,
}

pub struct CrossCompiler {
    pub clang: PathBuf,
    pub target: ObjectTarget,
    pub block_x: u32,
}

pub struct Object {
    pub target: ObjectTarget,
    pub block_x: u32,
    pub bytes: Vec<u8>,
}

impl Backend for CrossCompiler {
    type Artifact = Object;
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            max_block_x: crate::capability::MAX_WORKGROUP_THREADS,
            max_parameter_bytes: None,
            logical_warp_size: kir::requirements::LOGICAL_WARP_SIZE,
            accepts_raw_imports: false,
            hardware: false,
        }
    }
    fn compile(&self, kernel: &VerifiedKernel, options: CompileOptions) -> Result<Object, Error> {
        let source = self.source(kernel, options)?;
        self.emit(&source, options)
    }
}

impl CrossCompiler {
    /// Specialize a structured sum for the target wave size. The arguments of
    /// kir_main are two device pointers, one input and one output u32 per lane.
    pub fn compile_sum(
        &self,
        plan: SubgroupSum,
        strategy: SumStrategy,
        options: CompileOptions,
    ) -> Result<Object, Error> {
        let physical = match self.target {
            ObjectTarget::AmdGfx1100 => 32,
            ObjectTarget::AmdGfx90a => 64,
            ObjectTarget::SpirvOpenCl64 => {
                return Err(Unsupported("sum needs AMD wave operations".into()));
            }
        };
        if plan.physical_width() != physical || plan.block_x() != self.block_x {
            return Err(Unsupported(
                "subgroup plan and target geometry disagree".into(),
            ));
        }
        let mut source = format!(
            "__attribute__((reqd_work_group_size({0},1,1)))
             __kernel void kir_main(__global const uint *x, __global uint *y) {{
               uint tid = __builtin_amdgcn_workitem_id_x();
               uint i = __builtin_amdgcn_workgroup_id_x() * {0}u + tid;
               uint v = x[i];
               uint sum = 0u;\n",
            self.block_x
        );
        if strategy == SumStrategy::Butterfly {
            // ds_bpermute addresses bytes. Preserve the high lane bit for
            // every permutation so no exchange crosses a logical warp.
            source.push_str(&format!("uint lane = tid & {}u;\n", physical - 1));
            for step in [1, 2, 4, 8, 16] {
                source.push_str(&format!(
                    "v += as_uint(__builtin_amdgcn_ds_bpermute((lane ^ {step}u) * 4u, as_int(v)));\n"
                ));
            }
            if plan.width() == 64 {
                source.push_str("sum = as_uint(__builtin_amdgcn_readlane(as_int(v), 0)) + as_uint(__builtin_amdgcn_readlane(as_int(v), 32));\n");
            } else {
                source.push_str("sum = v;\n");
            }
        } else {
            // readlane needs a wave-uniform index. Accumulate both halves
            // independently and select only after all wave operations finish.
            if plan.width() != physical {
                source.push_str("uint upper = 0u;\n");
            }
            for lane in 0..physical {
                let dst = if lane < plan.width() { "sum" } else { "upper" };
                source.push_str(&format!(
                    "{dst} += as_uint(__builtin_amdgcn_readlane(as_int(v), {lane}));\n"
                ));
            }
            if plan.width() != physical {
                source.push_str("sum = (tid & 32u) ? upper : sum;\n");
            }
        }
        source.push_str("y[i] = sum;\n}\n");
        self.emit(&source, options)
    }

    fn emit(&self, source: &str, options: CompileOptions) -> Result<Object, Error> {
        let mut cmd = Command::new(&self.clang);
        match self.target {
            ObjectTarget::SpirvOpenCl64 => cmd.args(["-target", "spirv64"]),
            target => cmd.args([
                "-target",
                "amdgcn-amd-amdhsa",
                "-nogpulib",
                if target == ObjectTarget::AmdGfx1100 {
                    "-mcpu=gfx1100"
                } else {
                    "-mcpu=gfx90a"
                },
            ]),
        };
        let mut child = cmd
            .args([
                "-cl-std=CL2.0",
                "-ffp-contract=off",
                if options.optimize { "-O2" } else { "-O0" },
                "-x",
                "cl",
                "-",
                "-c",
                "-o",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| Compilation(e.to_string()))?;
        let mut input = child
            .stdin
            .take()
            .ok_or_else(|| Compilation("missing compiler stdin".into()))?;
        let (output, sent) = std::thread::scope(|s| {
            let writer = s.spawn(move || input.write_all(source.as_bytes()));
            (child.wait_with_output(), writer.join())
        });
        let result = output.map_err(|e| Compilation(e.to_string()))?;
        if !result.status.success() {
            return Err(Compilation(
                String::from_utf8_lossy(&result.stderr).into_owned(),
            ));
        }
        sent.map_err(|_| Compilation("compiler input thread failed".into()))?
            .map_err(|e| Compilation(e.to_string()))?;
        let magic = if self.target == ObjectTarget::SpirvOpenCl64 {
            b"\x03\x02\x23\x07"
        } else {
            b"\x7fELF"
        };
        if !result.stdout.starts_with(magic) {
            return Err(Compilation("unexpected compiler output".into()));
        }
        Ok(Object {
            target: self.target,
            block_x: self.block_x,
            bytes: result.stdout,
        })
    }
}

fn scalar(t: Dtype) -> &'static str {
    if t == Dtype::F32 { "float" } else { "uint" }
}

fn ty(t: Type) -> Result<&'static str, Error> {
    match t {
        Type::I32 => Ok("uint"),
        Type::I64 => Ok("ulong"),
        Type::Scalar(Scalar::F32) => Ok("float"),
        Type::PRED => Ok("int"),
        _ => Err(Unsupported(format!("cross-compiler type {t:?}"))),
    }
}

impl CrossCompiler {
    /// Emit inspectable source. No user-supplied names are interpolated as code.
    /// The entry point is always kir_main, with arguments in binding order.
    pub fn source(&self, k: &VerifiedKernel, options: CompileOptions) -> Result<String, Error> {
        if !k.is_pointwise() || !(1..=self.capabilities().max_block_x).contains(&self.block_x) {
            return Err(Unsupported(
                "expected a pointwise kernel and block size 1..=1024".into(),
            ));
        }
        let program = options.prepare(k)?;
        let kernel = program.kernel();
        let amd = self.target != ObjectTarget::SpirvOpenCl64;
        let params = program
            .bindings()
            .iter()
            .enumerate()
            .map(|(i, b)| match b {
                Binding::Scalar(t) => format!("{} p{i}", scalar(*t)),
                Binding::Input(t) => format!("__global const {} *p{i}", scalar(*t)),
                Binding::InOut(t) => format!("__global {} *p{i}", scalar(*t)),
            })
            .collect::<Vec<_>>()
            .join(", ");
        let mut code = format!(
            "__attribute__((reqd_work_group_size({},1,1)))\n__kernel void kir_main({params}) {{\n",
            self.block_x
        );
        let mut values = HashMap::<ValueId, String>::new();
        let mut param_offsets = HashMap::new();
        let mut pointers = HashMap::<ValueId, String>::new();
        for block in &kernel.blocks {
            for inst in &block.insts {
                let args = &inst.args;
                let v = |n: usize| values[&args[n]].as_str();
                if let Op::Store(_) = inst.op {
                    let ptr = &pointers[&args[0]];
                    code.push_str(&format!("  *({ptr}) = {};\n", v(1)));
                    continue;
                }
                let d = inst.results[0];
                let id = d.id;
                let name = format!("v{}", id.0);
                let expr = match inst.op {
                    Op::Const(x) if d.ty == Type::I64 => {
                        param_offsets.insert(id, x);
                        format!("{x}UL")
                    }
                    Op::Const(x) if d.ty == Type::I32 => format!("{x}u"),
                    Op::Const(x) => format!("as_float({x}u)"),
                    Op::Address if d.ty == Type::Ptr(Space::Param) => {
                        param_offsets.insert(id, param_offsets[&args[0]]);
                        continue;
                    }
                    Op::Address => {
                        pointers.insert(id, pointers[&args[0]].clone());
                        continue;
                    }
                    Op::Load(_) if param_offsets.contains_key(&args[0]) => {
                        let off = param_offsets[&args[0]];
                        let slot = kernel
                            .params
                            .iter()
                            .position(|p| p.offset == off)
                            .ok_or_else(|| Unsupported("unknown parameter offset".into()))?;
                        if d.ty == Type::I64 {
                            pointers.insert(id, format!("p{slot}"));
                            continue;
                        }
                        format!("p{slot}")
                    }
                    Op::Load(_) => format!("*({})", pointers[&args[0]]),
                    Op::Special(Special::TidX) => if amd {
                        "__builtin_amdgcn_workitem_id_x()"
                    } else {
                        "get_local_id(0)"
                    }
                    .into(),
                    Op::Special(Special::CtaidX) => if amd {
                        "__builtin_amdgcn_workgroup_id_x()"
                    } else {
                        "get_group_id(0)"
                    }
                    .into(),
                    Op::Special(Special::NtidX) => format!("{}u", self.block_x),
                    Op::Convert { .. } => format!("(ulong){}", v(0)),
                    Op::Cmp { kind: Cmp::Ge, .. } => {
                        format!("as_int({}) >= as_int({})", v(0), v(1))
                    }
                    Op::Alu { kind: Alu::Add, .. } if pointers.contains_key(&args[0]) => {
                        // Builder addresses are base + byte offsets into 32-bit elements.
                        pointers.insert(id, format!("{} + ({} >> 2)", pointers[&args[0]], v(1)));
                        continue;
                    }
                    Op::Alu { kind: Alu::Add, .. } => format!("{} + {}", v(0), v(1)),
                    Op::Alu { kind: Alu::Mul, .. } => format!("{} * {}", v(0), v(1)),
                    Op::Alu { kind: Alu::Mad, .. } => format!("{} * {} + {}", v(0), v(1), v(2)),
                    Op::Alu { kind: Alu::Fma, .. } => format!(
                        "{}({}, {}, {})",
                        if amd { "__builtin_fmaf" } else { "fma" },
                        v(0),
                        v(1),
                        v(2)
                    ),
                    _ => return Err(Unsupported(format!("cross-compiler op {:?}", inst.op))),
                };
                code.push_str(&format!("  {} {name} = {expr};\n", ty(d.ty)?));
                values.insert(id, name);
            }
            if let Terminator::Cond { pred, .. } = block.term {
                code.push_str(&format!("  if ({}) return;\n", values[&pred]));
            }
        }
        code.push_str("}\n");
        Ok(code)
    }
}
