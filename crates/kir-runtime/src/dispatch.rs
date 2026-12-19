use super::{Binding, Element, Error, Executable, FloatMode, Launch, Target, g13};
use Error::{Execution, InvalidBinding};
use std::marker::PhantomData;
use std::rc::Rc;

/// A reusable, device-scoped allocation with a typed host mirror.
pub struct Buffer<T> {
    owner: Rc<()>,
    data: Vec<u8>,
    marker: PhantomData<T>,
}

impl<T: Element> Buffer<T> {
    pub(super) fn new(owner: Rc<()>, values: &[T]) -> Self {
        Self {
            owner,
            data: values.iter().flat_map(|x| x.bits().to_le_bytes()).collect(),
            marker: PhantomData,
        }
    }
    pub fn read(&self) -> Vec<T> {
        self.data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| T::from_bits(u32::from_le_bytes(*b)))
            .collect()
    }
    pub fn write(&mut self, values: &[T]) -> Result<(), Error> {
        if values.len() != self.data.len() / 4 {
            return Err(InvalidBinding("buffer length changed".into()));
        }
        for (slot, v) in self.data.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            slot.copy_from_slice(&v.bits().to_le_bytes());
        }
        Ok(())
    }
    pub fn input(&self) -> Argument<'_> {
        Argument {
            binding: Binding::Input(T::DTYPE),
            value: Value::Input(&self.owner, &self.data),
        }
    }
    pub fn inout(&mut self) -> Argument<'_> {
        Argument {
            binding: Binding::InOut(T::DTYPE),
            value: Value::InOut(&self.owner, &mut self.data),
        }
    }
}

enum Value<'a> {
    Scalar(u32),
    Input(&'a Rc<()>, &'a [u8]),
    InOut(&'a Rc<()>, &'a mut [u8]),
}
pub struct Argument<'a> {
    binding: Binding,
    value: Value<'a>,
}
impl Argument<'_> {
    pub fn scalar<T: Element>(v: T) -> Self {
        Self {
            binding: Binding::Scalar(T::DTYPE),
            value: Value::Scalar(v.bits()),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Report {
    pub target: Target,
    pub reference: FloatMode,
    pub simulator_checked: bool,
    pub hardware_checked: bool,
}

fn lanes(launch: Launch) -> Result<usize, Error> {
    let [gx, gy, gz] = launch.grid;
    let [bx, by, bz] = launch.block;
    if [gy, gz, by, bz] != [1; 4] || launch.dynamic_shared != 0 {
        return Err(Error::Unsupported(
            "native launch requires 1D and no dynamic shared memory".into(),
        ));
    }
    gx.checked_mul(bx)
        .filter(|n| {
            *n > 0 && *n <= i32::MAX as u32 && bx <= crate::capability::MAX_WORKGROUP_THREADS
        })
        .map(|n| n as usize)
        .ok_or_else(|| InvalidBinding("invalid block or signed index range".into()))
}

fn compare(target: Target, expected: &[u8], got: &[u8]) -> Result<(), Error> {
    if expected.len() != got.len() {
        return Err(Execution("incomplete readback".into()));
    }
    if expected != got {
        let byte = expected
            .iter()
            .zip(got)
            .position(|(a, b)| a != b)
            .unwrap_or_default();
        return Err(Error::Mismatch { target, byte });
    }
    Ok(())
}

impl Executable {
    /// Synchronous, transactional launch. A failed check never commits partial host output.
    pub fn launch(&self, launch: Launch, args: &mut [Argument<'_>]) -> Result<Report, Error> {
        let kernel = self.program();
        let mut extent = lanes(launch)?;
        if args.len() != kernel.bindings().len() {
            return Err(InvalidBinding("argument count mismatch".into()));
        }
        if let Some(slot) = kernel.limit_parameter() {
            let Value::Scalar(n) = args[slot].value else {
                return Err(InvalidBinding("expected length".into()));
            };
            if n > i32::MAX as u32 {
                return Err(InvalidBinding("negative length".into()));
            }
            extent = extent.min(n as usize);
        }
        let mut mem = kernel
            .static_memory()
            .map_err(|e| Execution(e.to_string()))?;
        let mut relocs = vec![];
        let mut words = vec![];
        for ((arg, expected), param) in args
            .iter()
            .zip(kernel.bindings())
            .zip(&kernel.kernel().params)
        {
            let err = |why: &str| InvalidBinding(format!("{}: {why}", param.name));
            if arg.binding != *expected {
                return Err(err("type or access mismatch"));
            }
            let (owner, data) = match &arg.value {
                Value::Scalar(bits) => {
                    words.push(u64::from(*bits));
                    continue;
                }
                Value::Input(owner, data) => (*owner, *data),
                Value::InOut(owner, data) => (*owner, &data[..]),
            };
            if !Rc::ptr_eq(owner, &self.owner) {
                return Err(err("different device"));
            }
            if data.len() / 4 < extent {
                return Err(err("buffer shorter than active lane count"));
            }
            let offset = mem.global.len().next_multiple_of(256);
            mem.global.resize(offset, 0);
            words.push(offset as u64);
            relocs.push(param.offset as usize);
            mem.global.extend_from_slice(data);
        }
        let params = kernel
            .pack_params(&words)
            .map_err(|e| InvalidBinding(e.to_string()))?;
        let reference = match self.target {
            Target::Cpu(mode) => mode,
            _ => FloatMode::G13,
        };
        let original = self.binary().map(|_| mem.global.clone());
        kernel
            .run(launch, &params, &mut mem.global, &mem.constant, reference)
            .map_err(|e| Execution(e.to_string()))?;
        for (arg, &offset) in args.iter().zip(&words) {
            if let Value::Input(_, data) = &arg.value {
                let i = offset as usize;
                if mem.global[i..i + data.len()] != **data {
                    return Err(InvalidBinding("kernel modified read-only memory".into()));
                }
            }
        }
        let mut report = Report {
            target: self.target,
            reference,
            simulator_checked: false,
            hardware_checked: false,
        };
        if let (Some(bundle), Some(initial)) = (self.binary(), original) {
            let tier = &bundle.tier1;
            let template = g13::uniforms_for_launch(
                &params,
                tier.uniform_regs,
                tier.ntid_uniform_base,
                launch,
            )
            .map_err(InvalidBinding)?;
            #[cfg(feature = "live-iogpu")]
            let live = (self.target == Target::G13Live).then(|| initial.clone());
            let sim = g13::simulate(
                &tier.binary,
                launch,
                kernel
                    .kernel()
                    .shared_allocation(launch.dynamic_shared)
                    .ok_or_else(|| InvalidBinding("shared allocation overflow".into()))?,
                &template,
                &relocs,
                initial,
            )
            .map_err(Execution)?;
            compare(Target::G13Simulator, &mem.global, &sim)?;
            report.simulator_checked = true;
            #[cfg(feature = "live-iogpu")]
            if let Some(data) = live {
                use agx_iogpu::transport::LiveKernelInput;
                let input = LiveKernelInput {
                    id: kernel.kernel().name.clone(),
                    binary: bundle.silicon.clone(),
                    grid: launch.grid,
                    block: launch.block,
                    module_arena: None,
                    uniform_template: template,
                    rebase_offsets: relocs,
                };
                let mut session = self.session.borrow_mut();
                let output = session
                    .dispatch(input, data)
                    .map_err(|e| Execution(e.to_string()))?;
                if let Err(e) = compare(self.target, &mem.global, &output) {
                    let _ = session.close();
                    return Err(e);
                }
                report.hardware_checked = true;
            }
        }
        for (arg, offset) in args.iter_mut().zip(words) {
            if let Value::InOut(_, data) = &mut arg.value {
                let i = offset as usize;
                data.copy_from_slice(&mem.global[i..i + data.len()]);
            }
        }
        Ok(report)
    }
}
