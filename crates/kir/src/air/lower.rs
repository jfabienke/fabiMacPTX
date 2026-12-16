//! Scalar SSA, address calculations and the supported AIR intrinsics.

use std::collections::HashMap;

use crate::error;
use crate::ir::{
    Alu, Barrier, Cmp, Def, Float, Inst, Kernel, Layout, Memory, Op, Param, Scope, Shuffle, Space,
    Special, Type, ValueId,
};

use super::{Arg, Binding, F32, I16, Result, element_name, identifier, pointer};

pub(super) fn scalar_type(s: &str) -> Result<Type> {
    match s {
        "i32" => Ok(Type::I32),
        "i16" => Ok(I16),
        "float" => Ok(F32),
        _ => Err(error(format!("unsupported AIR scalar {s}"))),
    }
}

#[derive(Clone, Copy)]
enum Value {
    Unused,
    Scalar(Def),
    // A reference to a constant scalar is passed by value in the KIR ABI.
    Uniform(Def),
    Pointer {
        address: Def,
        tag: usize,
        element: Type,
        space: Space,
        read: bool,
        write: bool,
    },
}

#[derive(Default)]
pub(super) struct Builder<'a> {
    next: u32,
    pub(super) insts: Vec<Inst>,
    values: HashMap<&'a str, Value>,
    shared: HashMap<&'a str, (usize, Type)>,
}

impl<'a> Builder<'a> {
    fn define(&mut self, ty: Type) -> Def {
        let d = Def::new(self.next, ty);
        self.next += 1;
        d
    }

    fn bind(&mut self, key: &'a str, v: Value) -> Result<()> {
        identifier(
            key.strip_prefix('%')
                .ok_or_else(|| error("expected SSA result"))?,
        )?;
        if self.values.insert(key, v).is_some() {
            return Err(error(format!("duplicate SSA name {key}")));
        }
        Ok(())
    }

    pub(super) fn block_argument(&mut self, key: &'a str, ty: Type) -> Result<Def> {
        let d = self.define(ty);
        self.bind(key, Value::Scalar(d))?;
        Ok(d)
    }

    fn emit(&mut self, ty: Type, op: Op, args: &[ValueId]) -> Def {
        let d = self.define(ty);
        self.insts.push(Inst {
            results: vec![d],
            op,
            args: args.to_vec(),
        });
        d
    }

    fn effect(&mut self, op: Op, args: &[ValueId]) {
        self.insts.push(Inst {
            results: vec![],
            op,
            args: args.to_vec(),
        });
    }

    fn alu(&mut self, ty: Type, kind: Alu, args: &[ValueId]) -> Def {
        self.emit(
            ty,
            Op::Alu {
                kind,
                signed: false,
                signed_rhs: false,
                float: Float::default(),
            },
            args,
        )
    }

    fn widen(&mut self, v: Def, ty: Type) -> Def {
        self.emit(
            ty,
            Op::Convert {
                from_signed: false,
                to_signed: false,
                integral: false,
                float: Float::default(),
            },
            &[v.id],
        )
    }

    pub(super) fn parameter(&mut self, a: &Arg<'a>, k: &mut Kernel) -> Result<()> {
        let v = match a.binding {
            Binding::GridIndex | Binding::Special(_) if a.unused => Value::Unused,
            Binding::GridIndex => {
                let g = self.emit(Type::I32, Op::Special(Special::CtaidX), &[]);
                let n = self.emit(Type::I32, Op::Special(Special::NtidX), &[]);
                let t = self.emit(Type::I32, Op::Special(Special::TidX), &[]);
                Value::Scalar(self.alu(Type::I32, Alu::Mad, &[g.id, n.id, t.id]))
            }
            Binding::Special(s) => Value::Scalar(self.emit(Type::I32, Op::Special(s), &[])),
            binding => {
                let device = matches!(binding, Binding::Device { .. });
                let (ty, size) = if device { (Type::I64, 8) } else { (a.ty, 4) };
                let offset = k.layout.param.next_multiple_of(size);
                k.layout.param = offset + size;
                let offset = offset as u64;
                k.params.push(Param {
                    name: a.name.into(),
                    offset,
                    ty,
                    size,
                });
                // Keep unused slots in the ABI without reading them.
                if a.unused {
                    return self.bind(a.ssa, Value::Unused);
                }
                let off = self.emit(Type::I64, Op::Const(offset), &[]);
                let ptr = self.emit(Type::Ptr(Space::Param), Op::Address, &[off.id]);
                let d = self.emit(ty, Op::Load(Memory::default()), &[ptr.id]);
                if let Binding::Device { tag, read, write } = binding {
                    Value::Pointer {
                        address: d,
                        tag,
                        element: a.ty,
                        space: Space::Global,
                        read,
                        write,
                    }
                } else {
                    Value::Uniform(d)
                }
            }
        };
        self.bind(a.ssa, v)
    }

    pub(super) fn scalar(&mut self, token: &str, ty: Type) -> Result<Def> {
        if token.starts_with('%') {
            return match self.values.get(token) {
                Some(Value::Scalar(d)) if d.ty == ty => Ok(*d),
                _ => Err(error(format!("expected {ty} value {token}"))),
            };
        }
        let bits = match (ty, token) {
            (Type::PRED, "true") => Some(1),
            (Type::PRED, "false") => Some(0),
            (F32, x) => x
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .map(|v| u64::from(v.to_bits())),
            (I16 | Type::I32 | Type::I64, x) => x
                .parse::<i128>()
                .ok()
                .filter(|&n| n >= -(1i128 << (ty.bits() - 1)) && n < 1i128 << ty.bits())
                .map(|n| (n & ((1i128 << ty.bits()) - 1)) as u64),
            _ => None,
        }
        .ok_or_else(|| error(format!("unsupported {ty} literal {token}")))?;
        Ok(self.emit(ty, Op::Const(bits), &[]))
    }

    fn device_gep(&mut self, ty: &str, base: &str, idx: &str, space_tag: usize) -> Result<Value> {
        let Some(Value::Pointer {
            address,
            tag,
            element,
            space: Space::Global,
            read,
            write,
        }) = self.values.get(base).copied()
        else {
            return Err(error("expected device pointer"));
        };
        if tag != space_tag || element != scalar_type(ty)? {
            return Err(error("GEP element type mismatch"));
        }
        let i = self.scalar(idx, Type::I64)?;
        let stride = self.emit(Type::I64, Op::Const(4), &[]);
        let bytes = self.alu(Type::I64, Alu::Mul, &[i.id, stride.id]);
        let address = self.alu(Type::I64, Alu::Add, &[address.id, bytes.id]);
        Ok(Value::Pointer {
            address,
            tag,
            element,
            space: Space::Global,
            read,
            write,
        })
    }

    fn shared_gep(
        &mut self,
        array: &str,
        base: &'a str,
        idx: &str,
        globals: &HashMap<&str, &str>,
        layout: &mut Layout,
    ) -> Result<Value> {
        let decl = globals
            .get(base)
            .ok_or_else(|| error("unknown threadgroup allocation"))?;
        if **decl != format!("internal unnamed_addr addrspace(3) global {array} undef, align 4") {
            return Err(error("unsupported threadgroup allocation"));
        }
        let (offset, element) = if let Some(&v) = self.shared.get(base) {
            v
        } else {
            let (n, ty) = array
                .strip_prefix('[')
                .and_then(|v| v.strip_suffix(']'))
                .and_then(|v| v.split_once(" x "))
                .ok_or_else(|| error("invalid shared array"))?;
            let element = scalar_type(ty)?;
            let bytes = n
                .parse::<usize>()
                .ok()
                .and_then(|v| v.checked_mul(4))
                .filter(|b| *b > 0 && element.bits() == 32)
                .ok_or_else(|| error("invalid shared size"))?;
            let offset = layout.shared;
            layout.shared = offset
                .checked_add(bytes)
                .filter(|v| *v <= 32768)
                .ok_or_else(|| error("too much threadgroup storage"))?;
            let v = (offset, element);
            self.shared.insert(base, v);
            v
        };
        let idx = self.scalar(idx, Type::I64)?;
        let stride = self.emit(Type::I64, Op::Const(4), &[]);
        let bytes = self.alu(Type::I64, Alu::Mul, &[idx.id, stride.id]);
        let address = if offset == 0 {
            bytes
        } else {
            let off = self.emit(Type::I64, Op::Const(offset as u64), &[]);
            self.alu(Type::I64, Alu::Add, &[bytes.id, off.id])
        };
        Ok(Value::Pointer {
            address,
            tag: 3,
            element,
            space: Space::Shared,
            read: true,
            write: true,
        })
    }

    fn memory(&mut self, ty: Type, ptr: &str, store: Option<Def>) -> Result<Option<Value>> {
        let (tag, id) = pointer(ptr, element_name(ty)?)?;
        match self.values.get(id).copied() {
            Some(Value::Uniform(d)) if tag == 2 && d.ty == ty && store.is_none() => {
                Ok(Some(Value::Scalar(d)))
            }
            Some(Value::Pointer {
                address,
                tag: expected,
                space,
                element,
                read,
                write,
            }) if element == ty => {
                let scope = if space == Space::Global {
                    Scope::Gpu
                } else {
                    Scope::Cta
                };
                if tag != expected {
                    return Err(error("address space mismatch"));
                }
                let mem = Memory {
                    scope,
                    ..Memory::default()
                };
                let p = self.emit(Type::Ptr(space), Op::Address, &[address.id]);
                match store {
                    Some(d) if write => {
                        self.effect(Op::Store(mem), &[p.id, d.id]);
                        Ok(None)
                    }
                    None if read => Ok(Some(Value::Scalar(self.emit(ty, Op::Load(mem), &[p.id])))),
                    _ => Err(error("AIR buffer access violates permissions")),
                }
            }
            _ => Err(error(format!("incompatible pointer {ptr} for {ty}"))),
        }
    }

    fn intrinsic(&mut self, call: &str) -> Result<Option<Value>> {
        let call = call.strip_prefix("fast ").unwrap_or(call);
        let (function, rest) = call
            .split_once('(')
            .ok_or_else(|| error("expected AIR intrinsic"))?;
        let (args, attrs) = rest.split_once(')').ok_or_else(|| error("missing )"))?;
        if !attrs.is_empty()
            && !attrs
                .strip_prefix(" #")
                .is_some_and(|s| s.parse::<u32>().is_ok())
        {
            return Err(error("unsupported call attributes"));
        }
        let args = super::list(args);
        let result = match (function, args.as_slice()) {
            ("float @air.fma.f32" | "float @llvm.fma.f32", [a, b, c]) => {
                let mut operands = [ValueId(0); 3];
                for (id, arg) in operands.iter_mut().zip([a, b, c]) {
                    let v = arg
                        .strip_prefix("float ")
                        .ok_or_else(|| error("expected float operand"))?;
                    *id = self.scalar(v, F32)?.id;
                }
                self.alu(F32, Alu::Fma, &operands)
            }
            ("void @air.wg.barrier", ["i32 2", "i32 1"]) => {
                let zero = self.emit(Type::I32, Op::Const(0), &[]);
                self.effect(
                    Op::Barrier {
                        kind: Barrier::Sync,
                        counted: false,
                        aligned: true,
                    },
                    &[zero.id],
                );
                return Ok(None);
            }
            ("float @air.simd_shuffle_xor.f32", [value, delta]) => {
                let v = self.scalar(
                    value
                        .strip_prefix("float ")
                        .ok_or_else(|| error("expected float"))?,
                    F32,
                )?;
                let d = self.scalar(
                    delta
                        .strip_prefix("i16 ")
                        .ok_or_else(|| error("expected i16 delta"))?,
                    I16,
                )?;
                let delta = self.widen(d, Type::I32);
                let bits = self.emit(Type::I32, Op::Bitcast, &[v.id]);
                let clamp = self.emit(Type::I32, Op::Const(31), &[]);
                let mask = self.emit(Type::I32, Op::Const(u32::MAX.into()), &[]);
                let dst = self.define(Type::I32);
                let valid = self.define(Type::PRED);
                self.insts.push(Inst {
                    results: vec![dst, valid],
                    op: Op::Shuffle(Shuffle::Bfly),
                    args: vec![bits.id, delta.id, clamp.id, mask.id],
                });
                self.emit(F32, Op::Bitcast, &[dst.id])
            }
            _ => return Err(error(format!("unsupported AIR call {call}"))),
        };
        Ok(Some(Value::Scalar(result)))
    }

    fn arithmetic(&mut self, op: &str, rest: &str) -> Result<Def> {
        let operands: Vec<_> = rest
            .split_whitespace()
            .map(|s| s.trim_end_matches(','))
            .collect();
        match (op, operands.as_slice()) {
            ("zext", ["i32", v, "to", "i64"]) => {
                let src = self.scalar(v, Type::I32)?;
                Ok(self.widen(src, Type::I64))
            }
            ("icmp", [cond, t @ ("i16" | "i32"), a, b]) => {
                let ty = scalar_type(t)?;
                let kind = match *cond {
                    "eq" => Cmp::Eq,
                    "ne" => Cmp::Ne,
                    "ult" | "slt" => Cmp::Lt,
                    "ule" | "sle" => Cmp::Le,
                    "ugt" | "sgt" => Cmp::Gt,
                    "uge" | "sge" => Cmp::Ge,
                    _ => return Err(error("unsupported comparison")),
                };
                let a = self.scalar(a, ty)?;
                let b = self.scalar(b, ty)?;
                Ok(self.emit(
                    Type::PRED,
                    Op::Cmp {
                        kind,
                        signed: cond.starts_with('s'),
                        ftz: false,
                    },
                    &[a.id, b.id],
                ))
            }
            ("freeze", [ty, v]) => self.scalar(v, scalar_type(ty)?),
            ("fneg", ["float", v] | ["fast", "float", v]) => {
                let src = self.scalar(v, F32)?;
                Ok(self.alu(F32, Alu::Neg, &[src.id]))
            }
            (_, [flags @ .., ty, a, b]) => {
                let ty = scalar_type(ty)?;
                let kind = match (op, ty) {
                    ("fadd", F32) => Alu::Add,
                    ("fsub", F32) => Alu::Sub,
                    ("fmul", F32) => Alu::Mul,
                    ("add", Type::I32) => Alu::Add,
                    ("sub", Type::I32) => Alu::Sub,
                    ("mul", Type::I32) => Alu::Mul,
                    ("and", Type::I32) => Alu::And,
                    ("or", Type::I32) => Alu::Or,
                    ("xor", Type::I32) => Alu::Xor,
                    ("shl", Type::I32) => Alu::Shl,
                    ("lshr", Type::I32 | I16) => Alu::Shr,
                    _ => return Err(error("unsupported arithmetic")),
                };
                // These flags only grant extra optimization permissions. Do
                // not enable KIR contraction or assume those permissions.
                if !flags.iter().all(|f| {
                    if ty == F32 {
                        *f == "fast"
                    } else {
                        matches!(*f, "nuw" | "nsw")
                    }
                }) {
                    return Err(error("unsupported arithmetic flags"));
                }
                let a = self.scalar(a, ty)?;
                let mut b = self.scalar(b, ty)?;
                if ty == I16 {
                    b = self.widen(b, Type::I32);
                }
                Ok(self.alu(ty, kind, &[a.id, b.id]))
            }
            _ => Err(error(format!("unsupported AIR instruction {op}"))),
        }
    }

    pub(super) fn instruction(
        &mut self,
        line: &'a str,
        globals: &HashMap<&str, &str>,
        layout: &mut Layout,
    ) -> Result<()> {
        let (dest, rhs) = line
            .split_once(" = ")
            .map_or((None, line), |(d, s)| (Some(d), s));
        let (op, rest) = rhs
            .split_once(' ')
            .ok_or_else(|| error("expected operands"))?;
        let result = match op {
            "load" | "store" => {
                let fields = super::list(rest);
                let [value, ptr, "align 4"] = fields.as_slice() else {
                    return Err(error("expected aligned scalar access"));
                };
                if op == "load" {
                    self.memory(scalar_type(value)?, ptr, None)?
                } else {
                    let (t, v) = value
                        .split_once(' ')
                        .ok_or_else(|| error("missing store operand"))?;
                    let ty = scalar_type(t)?;
                    let d = self.scalar(v, ty)?;
                    self.memory(ty, ptr, Some(d))?
                }
            }
            "getelementptr" => {
                let fields = super::list(rest.strip_prefix("inbounds ").unwrap_or(rest));
                let (ty, ptr, idx, space) = match fields.as_slice() {
                    [ty, ptr, idx] => (*ty, *ptr, *idx, 1),
                    [ty, ptr, "i64 0", idx] if ty.starts_with('[') => (*ty, *ptr, *idx, 3),
                    _ => return Err(error("unsupported GEP shape")),
                };
                let idx = idx
                    .strip_prefix("i64 ")
                    .ok_or_else(|| error("expected i64 index"))?;
                let (tag, base) = pointer(ptr, ty)?;
                if space == 1 && matches!(tag, 1 | 2) {
                    Some(self.device_gep(ty, base, idx, tag)?)
                } else if space == 3 && tag == 3 {
                    Some(self.shared_gep(ty, base, idx, globals, layout)?)
                } else {
                    return Err(error("unsupported GEP address space"));
                }
            }
            "tail" => self.intrinsic(
                rest.strip_prefix("call ")
                    .ok_or_else(|| error("expected tail call"))?,
            )?,
            "call" => self.intrinsic(rest)?,
            _ => Some(Value::Scalar(self.arithmetic(op, rest)?)),
        };
        match (dest, result) {
            (Some(d), Some(v)) => self.bind(d, v),
            (None, None) => Ok(()),
            _ => Err(error("invalid SSA result")),
        }
    }
}
