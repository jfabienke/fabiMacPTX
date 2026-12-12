//! In-process, synchronous KIR compilation and execution. All default targets are offline.
pub mod cross;
mod dispatch;
pub mod g13;
pub use dispatch::{Argument, Buffer, Report};
pub use kir::builder::{Binding, Dtype, Element, KernelBuilder, VerifiedKernel};
pub use kir::interp::{FloatMode, Launch};

use agx_codegen::{FpPolicy, LoweredSiliconKernel, OptLevel, OptTune};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Cpu(FloatMode),
    G13Simulator,
    #[cfg(feature = "live-iogpu")]
    G13Live,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Capabilities {
    pub max_block_x: u32,
    pub max_parameter_bytes: Option<usize>,
    pub logical_warp_size: u32,
    pub accepts_raw_imports: bool,
    pub hardware: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    InvalidBinding(String),
    Unsupported(String),
    Compilation(String),
    Execution(String),
    Mismatch { target: Target, byte: usize },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidBinding(s) => write!(f, "invalid binding: {s}"),
            Self::Unsupported(s) => write!(f, "unsupported: {s}"),
            Self::Compilation(s) => write!(f, "compilation: {s}"),
            Self::Execution(s) => write!(f, "execution: {s}"),
            Self::Mismatch { target, byte } => write!(f, "{target:?} mismatch at byte {byte}"),
        }
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompileOptions {
    pub optimize: bool,
    /// Explicitly allow a single-use multiply and add to become one rounded FMA.
    pub contract: bool,
}
impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            optimize: true,
            contract: false,
        }
    }
}

impl CompileOptions {
    fn prepare(self, kernel: &VerifiedKernel) -> Result<VerifiedKernel, Error> {
        if !self.optimize && self.contract {
            return Err(Error::Unsupported(
                "contraction requires optimization".into(),
            ));
        }
        Ok(if self.optimize {
            kernel
                .optimized(self.contract)
                .map_err(|e| Error::Compilation(e.to_string()))?
        } else {
            kernel.clone()
        })
    }
}

/// A backend can also produce a non-executable artifact, such as a portable module.
pub trait Backend {
    type Artifact;
    fn capabilities(&self) -> Capabilities;
    fn compile(
        &self,
        kernel: &VerifiedKernel,
        options: CompileOptions,
    ) -> Result<Self::Artifact, Error>;
}

struct Compiled {
    source: VerifiedKernel,
    options: CompileOptions,
    program: VerifiedKernel,
    g13: Option<LoweredSiliconKernel>,
}

/// Synchronous device context. Its cache is local to this target and compiler process.
pub struct Device {
    target: Target,
    owner: Rc<()>,
    cache: RefCell<VecDeque<Rc<Compiled>>>,
}

pub struct Executable {
    target: Target,
    owner: Rc<()>,
    compiled: Rc<Compiled>,
    #[cfg(feature = "live-iogpu")]
    session: RefCell<agx_iogpu::session::LiveSession>,
}

impl Device {
    pub fn new(target: Target) -> Self {
        Self {
            target,
            owner: Rc::new(()),
            cache: RefCell::new(VecDeque::new()),
        }
    }
    pub fn target(&self) -> Target {
        self.target
    }
    pub fn clear_cache(&self) {
        self.cache.borrow_mut().clear();
    }
    pub fn cached_kernels(&self) -> usize {
        self.cache.borrow().len()
    }
    pub fn buffer_from<T: Element>(&self, values: &[T]) -> Buffer<T> {
        Buffer::new(self.owner.clone(), values)
    }
    pub fn compile(
        &self,
        kernel: &VerifiedKernel,
        options: CompileOptions,
    ) -> Result<Executable, Error> {
        <Self as Backend>::compile(self, kernel, options)
    }
    pub fn capabilities(&self) -> Capabilities {
        <Self as Backend>::capabilities(self)
    }
}

impl Backend for Device {
    type Artifact = Executable;
    fn capabilities(&self) -> Capabilities {
        let cpu = matches!(self.target, Target::Cpu(_));
        let hardware = !cpu && self.target != Target::G13Simulator;
        Capabilities {
            max_block_x: 1024,
            max_parameter_bytes: (!cpu).then_some(112),
            logical_warp_size: 32,
            accepts_raw_imports: !hardware,
            hardware,
        }
    }

    fn compile(
        &self,
        kernel: &VerifiedKernel,
        options: CompileOptions,
    ) -> Result<Executable, Error> {
        let executable = |compiled| Executable {
            target: self.target,
            owner: self.owner.clone(),
            compiled,
            #[cfg(feature = "live-iogpu")]
            session: RefCell::default(),
        };
        let mut cache = self.cache.borrow_mut();
        if let Some(i) = cache
            .iter()
            .position(|v| v.options == options && v.source == *kernel)
            && let Some(hit) = cache.remove(i)
        {
            cache.push_front(hit.clone());
            return Ok(executable(hit));
        }
        let caps = self.capabilities();
        if !caps.accepts_raw_imports && !kernel.is_pointwise() {
            return Err(Error::Unsupported(
                "live dispatch requires a bounded builder kernel".into(),
            ));
        }
        if caps
            .max_parameter_bytes
            .is_some_and(|max| kernel.kernel().layout.param > max)
        {
            return Err(Error::Unsupported("G13 parameters exceed 112 bytes".into()));
        }
        let program = options.prepare(kernel)?;
        let g13 = if matches!(self.target, Target::Cpu(_)) {
            None
        } else {
            if program.module().kernels.iter().any(|k| !k.data.is_empty()) {
                return Err(Error::Unsupported("G13 static module data".into()));
            }
            // Only the portable pass may contract. The simulator and the CPU
            // reference must execute the same arithmetic policy.
            let opt = if options.optimize {
                OptLevel::Custom(OptTune {
                    fp_policy: FpPolicy::Strict,
                    ..Default::default()
                })
            } else {
                OptLevel::O0
            };
            Some(
                agx_codegen::lower_verified_to_silicon_bundle(
                    &program,
                    agx_codegen::LowerConfig {
                        opt_level: opt,
                        ..Default::default()
                    },
                )
                .map_err(|e| Error::Compilation(e.to_string()))?,
            )
        };
        let compiled = Rc::new(Compiled {
            source: kernel.clone(),
            program,
            options,
            g13,
        });
        if cache.len() >= 64 {
            cache.pop_back();
        }
        cache.push_front(compiled.clone());
        Ok(executable(compiled))
    }
}

impl Executable {
    pub fn program(&self) -> &VerifiedKernel {
        &self.compiled.program
    }
    pub fn binary(&self) -> Option<&LoweredSiliconKernel> {
        self.compiled.g13.as_ref()
    }
    pub fn shares_code_with(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.compiled, &other.compiled)
    }
}

pub fn launch_1d(groups: u32, lanes: u32) -> Launch {
    Launch {
        grid: [groups, 1, 1],
        block: [lanes, 1, 1],
        ..Default::default()
    }
}
