//! Typed one-dimensional kernels and reusable structural verification.
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ir::{
    Alu, Block, BlockId, Cmp, Def, Edge, Float, Inst, Kernel, Layout, Memory, Module, Op, Param,
    Scalar, Space, Special, Terminator, Type, ValueId,
};
use crate::{Error, error};

mod tensor;
pub use tensor::{TensorLayout, TensorPlan};
mod matrix;
pub use matrix::{MatrixInput, MatrixPlan};
mod fp64;
pub use fp64::Fp64Plan;
mod subgroup;
pub use subgroup::{SubgroupSum, SubgroupWidth};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Dtype {
    F32,
    I32,
    U32,
}

impl Dtype {
    pub fn ty(self) -> Type {
        if self == Self::F32 {
            Scalar::F32.into()
        } else {
            Type::I32
        }
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for i32 {}
    impl Sealed for u32 {}
}

/// Native kernel parameters and buffer elements have an explicit little-endian layout.
pub trait Element: sealed::Sealed + Copy {
    const DTYPE: Dtype;
    fn bits(self) -> u32;
    fn from_bits(bits: u32) -> Self;
}

macro_rules! element {
    ($t:ty, $dtype:ident) => {
        impl Element for $t {
            const DTYPE: Dtype = Dtype::$dtype;
            fn bits(self) -> u32 {
                u32::from_le_bytes(self.to_le_bytes())
            }
            fn from_bits(bits: u32) -> Self {
                Self::from_le_bytes(bits.to_le_bytes())
            }
        }
    };
}
element!(f32, F32);
element!(i32, I32);
element!(u32, U32);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Binding {
    Scalar(Dtype),
    Input(Dtype),
    InOut(Dtype),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Program {
    module: Module,
    entry: usize,
    bindings: Vec<Binding>,
    // Only the builder can establish the one-element-per-active-lane invariant.
    pointwise: bool,
    limit: Option<usize>,
}

/// An immutable module, entry point and argument signature. Clone shares the verified IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedKernel(Arc<Program>);

impl VerifiedKernel {
    /// Import an existing module with explicit argument roles. Raw imports do not
    /// establish bounds on memory accesses and cannot be submitted by the native live path.
    pub fn import(module: Module, name: &str, bindings: Vec<Binding>) -> Result<Self, Error> {
        module.verify()?;
        let entry = module
            .kernels
            .iter()
            .position(|k| k.name == name)
            .ok_or_else(|| error(format!("unknown kernel {name}")))?;
        let params = &module.kernels[entry].params;
        if params.len() != bindings.len() {
            return Err(error("binding count mismatch"));
        }
        for (p, b) in params.iter().zip(&bindings) {
            let valid = match b {
                Binding::Scalar(t) => p.ty == t.ty() && p.size == 4,
                _ => matches!(p.ty, Type::I64 | Type::Ptr(Space::Global)) && p.size == 8,
            };
            if !valid {
                return Err(error(format!("incompatible binding for {}", p.name)));
            }
        }
        Ok(Self(Arc::new(Program {
            module,
            entry,
            bindings,
            pointwise: false,
            limit: None,
        })))
    }

    pub fn module(&self) -> &Module {
        &self.0.module
    }
    pub fn kernel(&self) -> &Kernel {
        &self.0.module.kernels[self.0.entry]
    }
    pub fn bindings(&self) -> &[Binding] {
        &self.0.bindings
    }
    pub fn is_pointwise(&self) -> bool {
        self.0.pointwise
    }
    pub fn limit_parameter(&self) -> Option<usize> {
        self.0.limit
    }

    /// Fuse two pointwise programs in order. Both use the same positional
    /// bindings, launch and optional length guard. Mutable buffers must be distinct.
    pub fn then(&self, next: &Self) -> Result<Self, Error> {
        self.then_many(&[next])
    }

    /// Compose a chain of pointwise kernels in launch order, with a single
    /// value-numbering pass and one final verification. The caller must pass
    /// the same positional arguments to all stages and only observe final writes.
    pub fn then_many(&self, next: &[&Self]) -> Result<Self, Error> {
        if next.is_empty() {
            return Ok(self.clone());
        }
        if !self.is_pointwise()
            || next.iter().any(|other| {
                !other.is_pointwise()
                    || self.bindings() != other.bindings()
                    || self.limit_parameter() != other.limit_parameter()
            })
        {
            return Err(error(
                "fusion requires matching builder signatures and guards",
            ));
        }
        let mut p = self.0.as_ref().clone();
        super::opt::fuse(&mut p.module.kernels[p.entry], next)?;
        p.module.verify()?;
        Ok(Self(Arc::new(p)))
    }

    /// Remove redundant expressions and optionally contract single-use f32 products.
    /// Contraction changes rounding and requires explicit permission.
    pub fn optimized(&self, contract: bool) -> Result<Self, Error> {
        let mut p = self.0.as_ref().clone();
        super::opt::optimize(&mut p.module.kernels[p.entry], contract);
        p.module.verify()?;
        Ok(Self(Arc::new(p)))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Value<T> {
    owner: u64,
    id: ValueId,
    marker: PhantomData<T>,
}

/// A global index constructed by this builder. Arbitrary arithmetic cannot forge one.
#[derive(Clone, Copy, Debug)]
pub struct Index(Value<i32>);

#[derive(Clone, Copy, Debug)]
pub struct ReadOnly;
#[derive(Clone, Copy, Debug)]
pub struct ReadWrite;
#[derive(Clone, Copy, Debug)]
pub struct View<T, A> {
    base: Value<u64>,
    marker: PhantomData<(T, A)>,
}

pub struct KernelBuilder {
    owner: u64,
    kernel: Kernel,
    bindings: Vec<Binding>,
    parameters: Vec<ValueId>,
    next: u32,
    block: Block,
    limit: Option<usize>,
    accessed: bool,
    invalid: Option<Error>,
}

fn block() -> Block {
    Block {
        args: vec![],
        insts: vec![],
        term: Terminator::Return,
    }
}

fn edge(n: usize) -> Edge {
    Edge {
        target: BlockId(n),
        args: vec![],
    }
}

impl KernelBuilder {
    pub fn new(name: impl Into<String>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self {
            owner: NEXT.fetch_add(1, Ordering::Relaxed),
            kernel: Kernel {
                name: name.into(),
                params: vec![],
                layout: Layout::default(),
                data: vec![],
                blocks: vec![],
            },
            bindings: vec![],
            parameters: vec![],
            next: 0,
            block: block(),
            limit: None,
            accessed: false,
            invalid: None,
        }
    }

    fn emit(&mut self, ty: Type, op: Op, args: Vec<ValueId>) -> ValueId {
        let def = Def::new(self.next, ty);
        self.next += 1;
        self.block.insts.push(Inst {
            results: vec![def],
            op,
            args,
        });
        def.id
    }

    fn value<T>(&self, id: ValueId) -> Value<T> {
        Value {
            owner: self.owner,
            id,
            marker: PhantomData,
        }
    }

    fn check(&mut self, owner: u64) {
        if owner != self.owner {
            self.invalid = Some(error("value belongs to another kernel"));
        }
    }

    fn param(&mut self, name: &str, binding: Binding) -> ValueId {
        let (ty, size) = match binding {
            Binding::Scalar(t) => (t.ty(), 4),
            _ => (Type::I64, 8),
        };
        let offset = self.kernel.layout.param.next_multiple_of(size);
        self.kernel.layout.param = offset + size;
        self.kernel.params.push(Param {
            name: name.into(),
            offset: offset as u64,
            ty,
            size,
        });
        self.bindings.push(binding);
        let off = self.emit(Type::I64, Op::Const(offset as u64), vec![]);
        let addr = self.emit(Type::Ptr(Space::Param), Op::Address, vec![off]);
        let id = self.emit(ty, Op::Load(Memory::default()), vec![addr]);
        self.parameters.push(id);
        id
    }

    pub fn scalar<T: Element>(&mut self, name: &str) -> Value<T> {
        let id = self.param(name, Binding::Scalar(T::DTYPE));
        self.value(id)
    }
    pub fn input<T: Element>(&mut self, name: &str) -> View<T, ReadOnly> {
        let id = self.param(name, Binding::Input(T::DTYPE));
        View {
            base: self.value(id),
            marker: PhantomData,
        }
    }
    pub fn inout<T: Element>(&mut self, name: &str) -> View<T, ReadWrite> {
        let id = self.param(name, Binding::InOut(T::DTYPE));
        View {
            base: self.value(id),
            marker: PhantomData,
        }
    }
    /// Bake a specialization constant into the IR and thus into the executable cache key.
    pub fn constant<T: Element>(&mut self, v: T) -> Value<T> {
        let id = self.emit(T::DTYPE.ty(), Op::Const(u64::from(v.bits())), vec![]);
        self.value(id)
    }
    fn alu(&mut self, kind: Alu, ty: Type, signed: bool, args: Vec<ValueId>) -> ValueId {
        self.emit(
            ty,
            Op::Alu {
                kind,
                signed,
                signed_rhs: signed,
                float: Float::default(),
            },
            args,
        )
    }
    pub fn global_id_x_i32(&mut self) -> Index {
        let args = [Special::CtaidX, Special::NtidX, Special::TidX]
            .map(|s| self.emit(Type::I32, Op::Special(s), vec![]));
        let id = self.alu(Alu::Mad, Type::I32, true, args.to_vec());
        Index(self.value(id))
    }
    /// Guard all subsequent accesses with a signed scalar parameter.
    pub fn return_if_ge(&mut self, i: Index, n: Value<i32>) {
        self.check(i.0.owner);
        self.check(n.owner);
        let Some(slot) = self.parameters.iter().position(|&id| id == n.id) else {
            self.invalid = Some(error("limit must be an i32 parameter"));
            return;
        };
        if self.limit.is_some() || self.accessed {
            self.invalid = Some(error(
                "use a single bounds guard before all buffer accesses",
            ));
            return;
        }
        self.limit = Some(slot);
        let pred = self.emit(
            Type::PRED,
            Op::Cmp {
                kind: Cmp::Ge,
                signed: true,
                ftz: false,
            },
            vec![i.0.id, n.id],
        );
        self.block.term = Terminator::Cond {
            pred,
            yes: edge(2),
            no: edge(1),
        };
        self.kernel
            .blocks
            .push(std::mem::replace(&mut self.block, block()));
    }
    fn address(&mut self, base: Value<u64>, i: Index) -> ValueId {
        self.check(base.owner);
        self.check(i.0.owner);
        self.accessed = true;
        let wide = self.emit(
            Type::I64,
            Op::Convert {
                from_signed: true,
                to_signed: true,
                integral: false,
                float: Float::default(),
            },
            vec![i.0.id],
        );
        let stride = self.emit(Type::I64, Op::Const(4), vec![]);
        let off = self.alu(Alu::Mul, Type::I64, true, vec![wide, stride]);
        let addr = self.alu(Alu::Add, Type::I64, true, vec![base.id, off]);
        self.emit(Type::Ptr(Space::Global), Op::Address, vec![addr])
    }
    pub fn load<T: Element, A>(&mut self, buf: View<T, A>, i: Index) -> Value<T> {
        let ptr = self.address(buf.base, i);
        let id = self.emit(T::DTYPE.ty(), Op::Load(Memory::default()), vec![ptr]);
        self.value(id)
    }
    pub fn store<T: Element>(&mut self, buf: View<T, ReadWrite>, i: Index, v: Value<T>) {
        self.check(v.owner);
        let ptr = self.address(buf.base, i);
        self.block.insts.push(Inst {
            results: vec![],
            op: Op::Store(Memory::default()),
            args: vec![ptr, v.id],
        });
    }
    fn binary<T: Element>(&mut self, op: Alu, a: Value<T>, b: Value<T>) -> Value<T> {
        self.check(a.owner);
        self.check(b.owner);
        let id = self.alu(op, T::DTYPE.ty(), T::DTYPE == Dtype::I32, vec![a.id, b.id]);
        self.value(id)
    }
    pub fn add<T: Element>(&mut self, a: Value<T>, b: Value<T>) -> Value<T> {
        self.binary(Alu::Add, a, b)
    }
    pub fn mul<T: Element>(&mut self, a: Value<T>, b: Value<T>) -> Value<T> {
        self.binary(Alu::Mul, a, b)
    }
    /// Bitwise XOR of two unsigned words.
    pub fn xor_u32(&mut self, a: Value<u32>, b: Value<u32>) -> Value<u32> {
        self.binary(Alu::Xor, a, b)
    }
    /// Bitwise AND of two unsigned words.
    pub fn and_u32(&mut self, a: Value<u32>, b: Value<u32>) -> Value<u32> {
        self.binary(Alu::And, a, b)
    }
    /// Bitwise OR of two unsigned words.
    pub fn or_u32(&mut self, a: Value<u32>, b: Value<u32>) -> Value<u32> {
        self.binary(Alu::Or, a, b)
    }
    /// Select a value per lane. Both alternatives are evaluated unconditionally.
    pub fn select_eq_u32(
        &mut self,
        a: Value<u32>,
        b: Value<u32>,
        yes: Value<u32>,
        no: Value<u32>,
    ) -> Value<u32> {
        for v in [a, b, yes, no] {
            self.check(v.owner);
        }
        let pred = self.emit(
            Type::PRED,
            Op::Cmp {
                kind: Cmp::Eq,
                signed: false,
                ftz: false,
            },
            vec![a.id, b.id],
        );
        let id = self.emit(Type::I32, Op::Select, vec![pred, yes.id, no.id]);
        self.value(id)
    }
    pub fn fma(&mut self, a: Value<f32>, b: Value<f32>, c: Value<f32>) -> Value<f32> {
        for v in [a, b, c] {
            self.check(v.owner);
        }
        let id = self.alu(Alu::Fma, Scalar::F32.into(), false, vec![a.id, b.id, c.id]);
        self.value(id)
    }

    pub fn finish(self) -> Result<VerifiedKernel, Error> {
        self.finish_verified(true)
    }

    fn finish_verified(mut self, pointwise: bool) -> Result<VerifiedKernel, Error> {
        if let Some(e) = self.invalid {
            return Err(e);
        }
        if self.limit.is_some() {
            self.block.term = Terminator::Branch(edge(2));
            self.kernel.blocks.push(self.block);
            self.kernel.blocks.push(block());
        } else {
            self.kernel.blocks.push(self.block);
        }
        let module = Module {
            kernels: vec![self.kernel],
        };
        module.verify()?;
        Ok(VerifiedKernel(Arc::new(Program {
            module,
            entry: 0,
            bindings: self.bindings,
            pointwise,
            limit: self.limit,
        })))
    }
}
