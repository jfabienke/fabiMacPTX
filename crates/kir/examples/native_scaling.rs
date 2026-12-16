//! Native KIR equivalents of benchmarks/cuda/workloads/scaling.metal.
//! Emit a verified module for the common guarded benchmark runner. All launches
//! use 256 threads per group, with positive, whole rows and power-of-two matrices.
use kir::Error;
use kir::builder::KernelBuilder;
use kir::ir::{
    Alu, Barrier, Block, BlockId, Cmp, Def, Edge, Float, Inst, Kernel, Layout, Memory, Module, Op,
    Param, Scalar, Scope, Shuffle, Space, Special, Terminator, Type, ValueId as Id,
};

fn pointwise(name: &str) -> Result<Kernel, Error> {
    let mut k = KernelBuilder::new(name);
    let x = k.input::<f32>("x");
    let y = k.input::<f32>("y");
    let z = k.inout::<f32>("z");
    let n = k.scalar::<i32>("n");
    let i = k.global_id_x_i32();
    if name == "VecAdd_kernel" {
        k.return_if_ge(i, n);
    }
    let a = k.load(x, i);
    let b = k.load(y, i);
    let value = match name {
        "VecAdd_kernel" => k.add(a, b),
        "fma_serial" => (0..128).fold(a, |s, _| k.fma(a, b, s)),
        "fma_four" => {
            let minus = k.constant(-1.0_f32);
            let na = k.mul(minus, a);
            let nb = k.mul(minus, b);
            let (mut p, mut q, mut r, mut s) = (a, b, na, nb);
            for _ in 0..32 {
                p = k.fma(a, b, p);
                q = k.fma(a, a, q);
                r = k.fma(b, b, r);
                s = k.fma(na, b, s);
            }
            let left = k.add(p, q);
            let right = k.add(r, s);
            k.add(left, right)
        }
        _ => return Err(Error(format!("unknown kernel {name}"))),
    };
    k.store(z, i, value);
    Ok(k.finish()?.kernel().clone())
}

// The pointwise builder has no loops or cross-lane operations. Use KIR blocks
// directly for these kernels, allocating SSA values locally to this example.
const F32: Type = Type::Scalar(Scalar::F32);
const I32: Type = Type::I32;
const I64: Type = Type::I64;
#[derive(Default)]
struct Body {
    next: u32,
    blocks: Vec<Block>,
    args: Vec<Def>,
    insts: Vec<Inst>,
}

fn edge(target: usize, args: &[Id]) -> Edge {
    Edge {
        target: BlockId(target),
        args: args.to_vec(),
    }
}

impl Body {
    fn def(&mut self, ty: Type) -> Def {
        let d = Def::new(self.next, ty);
        self.next += 1;
        d
    }
    fn arg(&mut self, ty: Type) -> Id {
        let d = self.def(ty);
        self.args.push(d);
        d.id
    }
    fn end(&mut self, term: Terminator) {
        self.blocks.push(Block {
            args: std::mem::take(&mut self.args),
            insts: std::mem::take(&mut self.insts),
            term,
        });
    }
    fn emit(&mut self, ty: Type, op: Op, args: &[Id]) -> Id {
        let d = self.def(ty);
        self.insts.push(Inst {
            results: vec![d],
            op,
            args: args.to_vec(),
        });
        d.id
    }
    fn effect(&mut self, op: Op, args: &[Id]) {
        self.insts.push(Inst {
            results: vec![],
            op,
            args: args.to_vec(),
        });
    }
    fn alu(&mut self, ty: Type, kind: Alu, args: &[Id]) -> Id {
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
    fn int(&mut self, n: u32) -> Id {
        self.emit(I32, Op::Const(n.into()), &[])
    }
    fn cmp(&mut self, kind: Cmp, a: Id, b: Id) -> Id {
        self.emit(
            Type::PRED,
            Op::Cmp {
                kind,
                signed: true,
                ftz: false,
            },
            &[a, b],
        )
    }
    fn param(&mut self, offset: u64, ty: Type) -> Id {
        let off = self.emit(I64, Op::Const(offset), &[]);
        let ptr = self.emit(Type::Ptr(Space::Param), Op::Address, &[off]);
        self.emit(ty, Op::Load(Memory::default()), &[ptr])
    }
    fn widen(&mut self, index: Id) -> Id {
        self.emit(
            I64,
            Op::Convert {
                from_signed: false,
                to_signed: false,
                integral: false,
                float: Float::default(),
            },
            &[index],
        )
    }
    fn global(&mut self, base: Id, index: Id) -> Id {
        // Widen both unsigned factors before multiplying to enable indexed loads.
        let idx = self.widen(index);
        let stride = self.int(4);
        let four = self.widen(stride);
        let bytes = self.alu(I64, Alu::Mul, &[idx, four]);
        let addr = self.alu(I64, Alu::Add, &[base, bytes]);
        self.emit(Type::Ptr(Space::Global), Op::Address, &[addr])
    }
    fn load(&mut self, base: Id, index: Id) -> Id {
        let ptr = self.global(base, index);
        self.emit(F32, Op::Load(Memory::default()), &[ptr])
    }
    fn store(&mut self, base: Id, index: Id, value: Id) {
        let ptr = self.global(base, index);
        self.effect(Op::Store(Memory::default()), &[ptr, value]);
    }
    fn butterfly(&mut self, mut sum: Id, distances: &[u32]) -> Id {
        let clamp = self.int(31);
        let mask = self.int(u32::MAX);
        for &d in distances {
            let bits = self.emit(I32, Op::Bitcast, &[sum]);
            let delta = self.int(d);
            let value = self.def(I32);
            let valid = self.def(Type::PRED);
            self.insts.push(Inst {
                results: vec![value, valid],
                op: Op::Shuffle(Shuffle::Bfly),
                args: vec![bits, delta, clamp, mask],
            });
            let other = self.emit(F32, Op::Bitcast, &[value.id]);
            sum = self.alu(F32, Alu::Add, &[sum, other]);
        }
        sum
    }
    fn finish(mut self, name: &str, shared: usize) -> Kernel {
        self.end(Terminator::Return);
        let params = ["x", "y", "z", "n"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| Param {
                name: name.into(),
                offset: 8 * i as u64,
                ty: if i == 3 { I32 } else { I64 },
                size: if i == 3 { 4 } else { 8 },
            })
            .collect();
        Kernel {
            name: name.into(),
            params,
            layout: Layout {
                param: 28,
                shared,
                local: 0,
            },
            data: vec![],
            blocks: self.blocks,
        }
    }
}

fn row_sum() -> Kernel {
    reduction(false)
}

fn reduction(pairs: bool) -> Kernel {
    let mut k = Body::default();
    let x = k.param(0, I64);
    let z = k.param(16, I64);
    let width = k.param(24, I32);
    let g = k.emit(I32, Op::Special(Special::CtaidX), &[]);
    let t = k.emit(I32, Op::Special(Special::TidX), &[]);
    let mut start = k.alu(I32, Alu::Mad, &[g, width, t]);
    let zero = k.int(0);
    let init = k.emit(F32, Op::Const(0), &[]);
    let odd = pairs.then(|| {
        let one = k.int(1);
        let parity = k.alu(I32, Alu::And, &[t, one]);
        let bias = k.int(255);
        start = k.alu(I32, Alu::Mad, &[parity, bias, start]);
        k.cmp(Cmp::Ne, parity, zero)
    });
    k.end(Terminator::Branch(edge(1, &[zero, width, start, init])));

    // One lane accumulates every 256th word of this row.
    let counter = k.arg(I32);
    let bound = k.arg(I32);
    let index = k.arg(I32);
    let acc = k.arg(F32);
    let sum = if let Some(odd) = odd {
        // Even lanes fetch [a,b] and odd lanes fetch [c,d] 256 words
        // later. Exchange only b and c to recover [a,c] and [b,d].
        let ptr = k.global(x, index);
        let pair = k.emit(
            Type::Vector(2, Scalar::F32),
            Op::Load(Memory::default()),
            &[ptr],
        );
        let lo = k.emit(F32, Op::Extract(0), &[pair]);
        let hi = k.emit(F32, Op::Extract(1), &[pair]);
        let send = k.emit(F32, Op::Select, &[odd, lo, hi]);
        let bits = k.emit(I32, Op::Bitcast, &[send]);
        let delta = k.int(1);
        let clamp = k.int(31);
        let mask = k.int(u32::MAX);
        let value = k.def(I32);
        let valid = k.def(Type::PRED);
        k.insts.push(Inst {
            results: vec![value, valid],
            op: Op::Shuffle(Shuffle::Bfly),
            args: vec![bits, delta, clamp, mask],
        });
        let recv = k.emit(F32, Op::Bitcast, &[value.id]);
        let first = k.emit(F32, Op::Select, &[odd, recv, lo]);
        let second = k.emit(F32, Op::Select, &[odd, hi, recv]);
        let partial = k.alu(F32, Alu::Add, &[acc, first]);
        k.alu(F32, Alu::Add, &[partial, second])
    } else {
        let a = k.load(x, index);
        k.alu(F32, Alu::Add, &[acc, a])
    };
    let stride = k.int(if pairs { 512 } else { 256 });
    let next_index = k.alu(I32, Alu::Add, &[index, stride]);
    let next = k.alu(I32, Alu::Add, &[counter, stride]);
    let pred = k.cmp(Cmp::Lt, next, bound);
    k.end(Terminator::Cond {
        pred,
        yes: edge(1, &[next, bound, next_index, sum]),
        no: edge(2, &[sum]),
    });

    let sum = k.arg(F32);
    let partial = k.butterfly(sum, &[16, 8, 4, 2, 1]);
    let mask = k.int(31);
    let lane = k.alu(I32, Alu::And, &[t, mask]);
    let pred = k.cmp(Cmp::Ne, lane, zero);
    k.end(Terminator::Cond {
        pred,
        yes: edge(4, &[]),
        no: edge(3, &[]),
    });

    // One partial per warp. Only lane zero writes, so t / 8 is the byte offset.
    let cta = Memory {
        scope: Scope::Cta,
        ..Memory::default()
    };
    let three = k.int(3);
    let offset = k.alu(I32, Alu::Shr, &[t, three]);
    let slot = k.emit(Type::Ptr(Space::Shared), Op::Address, &[offset]);
    k.effect(Op::Store(cta), &[slot, partial]);
    k.end(Terminator::Branch(edge(4, &[])));
    k.effect(
        Op::Barrier {
            kind: Barrier::Sync,
            counted: false,
            aligned: true,
        },
        &[zero],
    );
    let pred = k.cmp(Cmp::Gt, t, mask);
    k.end(Terminator::Cond {
        pred,
        yes: edge(7, &[]),
        no: edge(5, &[]),
    });

    // The first warp shuffles eight partial sums, and only thread zero commits.
    let seven = k.int(7);
    let slot = k.alu(I32, Alu::And, &[t, seven]);
    let four = k.int(4);
    let offset = k.alu(I32, Alu::Mul, &[slot, four]);
    let ptr = k.emit(Type::Ptr(Space::Shared), Op::Address, &[offset]);
    let value = k.emit(F32, Op::Load(cta), &[ptr]);
    let result = k.butterfly(value, &[4, 2, 1]);
    let pred = k.cmp(Cmp::Ne, t, zero);
    k.end(Terminator::Cond {
        pred,
        yes: edge(7, &[]),
        no: edge(6, &[]),
    });
    k.store(z, g, result);
    k.end(Terminator::Branch(edge(7, &[])));
    k.finish("row_sum", 32)
}

// A 256-thread group handles eight independent rows of 256 inputs.
// The original reduction pairs indices by XOR distances
// 16, 8, 4, 2, 1, 128, 64, 32 in that order. Move the first three
// levels into registers, then perform the other five within one warp.
fn warp_rows() -> Kernel {
    let mut k = Body::default();
    let x = k.param(0, I64);
    let z = k.param(16, I64);
    let g = k.emit(I32, Op::Special(Special::CtaidX), &[]);
    let t = k.emit(I32, Op::Special(Special::TidX), &[]);
    let block = k.int(256);
    let i = k.alu(I32, Alu::Mad, &[g, block, t]);
    let three = k.int(3);
    let two = k.int(2);
    let five = k.int(5);
    let lo = k.alu(I32, Alu::And, &[t, three]);
    let quad = k.alu(I32, Alu::Shr, &[i, two]);
    let high = k.alu(I32, Alu::Shl, &[quad, five]);
    let base = k.alu(I32, Alu::Add, &[high, lo]);
    let mut sums = [0, 4, 8, 12, 16, 20, 24, 28].map(|offset| {
        let delta = k.int(offset);
        let j = k.alu(I32, Alu::Add, &[base, delta]);
        k.load(x, j)
    });
    let init = k.emit(F32, Op::Const(0), &[]);
    for v in &mut sums {
        *v = k.alu(F32, Alu::Add, &[init, *v]);
    }
    for half in [4, 2, 1] {
        for j in 0..half {
            sums[j] = k.alu(F32, Alu::Add, &[sums[j], sums[j + half]]);
        }
    }
    let sum = k.butterfly(sums[0], &[2, 1, 16, 8, 4]);
    let mask = k.int(31);
    let lane = k.alu(I32, Alu::And, &[t, mask]);
    let zero = k.int(0);
    let pred = k.cmp(Cmp::Ne, lane, zero);
    k.end(Terminator::Cond {
        pred,
        yes: edge(2, &[]),
        no: edge(1, &[]),
    });
    let row = k.alu(I32, Alu::Shr, &[i, five]);
    k.store(z, row, sum);
    k.end(Terminator::Branch(edge(2, &[])));
    k.finish("warp_rows", 0)
}

fn gemm<const ROWS: usize>(tiled: bool) -> Kernel {
    let mut k = Body::default();
    let x = k.param(0, I64);
    let y = k.param(8, I64);
    let z = k.param(16, I64);
    let n = k.param(24, I32);
    let g = k.emit(I32, Op::Special(Special::CtaidX), &[]);
    let t = k.emit(I32, Op::Special(Special::TidX), &[]);
    let block = k.int(256);
    let i = k.alu(I32, Alu::Mad, &[g, block, t]);
    let one = k.int(1);
    let mask = k.alu(I32, Alu::Sub, &[n, one]);
    let col = k.alu(I32, Alu::And, &[i, mask]);
    let row = k.alu(I32, Alu::Sub, &[i, col]);
    let rows = k.int(ROWS as u32);
    let mut base = k.alu(I32, Alu::Mul, &[row, rows]);
    let bases: [Id; ROWS] = std::array::from_fn(|r| {
        if r > 0 {
            base = k.alu(I32, Alu::Add, &[base, n]);
        }
        base
    });
    let zero = k.int(0);
    let init = k.emit(F32, Op::Const(0), &[]);
    let mut entry = vec![zero, n, col];
    entry.extend([init; ROWS]);
    k.end(Terminator::Branch(edge(1, &entry)));

    // Each lane walks one column of Y, reusing its value across ROWS dot products.
    let counter = k.arg(I32);
    let bound = k.arg(I32);
    let j = k.arg(I32);
    let acc = bases.map(|_| k.arg(F32));
    let (sums, next_j) = if tiled {
        // N is a power of two >= 32. The 32 adjacent columns of one
        // physical warp share each left row, including in the last tile.
        let clamp = k.int(31);
        let members = k.int(u32::MAX);
        let lane = k.alu(I32, Alu::And, &[t, clamp]);
        let offset = k.alu(I32, Alu::Add, &[counter, lane]);
        let left = bases.map(|row| {
            let index = k.alu(I32, Alu::Add, &[row, offset]);
            let x = k.load(x, index);
            k.emit(I32, Op::Bitcast, &[x])
        });
        let mut sums = acc;
        let mut col = j;
        let mut right = [j; 32];
        for start in (0..32).step_by(8) {
            for b in &mut right[start..start + 8] {
                *b = k.load(y, col);
                col = k.alu(I32, Alu::Add, &[col, bound]);
            }
            // Prefetch the next eight operands before using the current group.
            if start == 0 {
                continue;
            }
            let end = if start == 24 { 32 } else { start };
            for (p, &b) in right.iter().enumerate().take(end).skip(start - 8) {
                let src = k.int(p as u32);
                for (sum, &row) in sums.iter_mut().zip(&left) {
                    let value = k.def(I32);
                    let valid = k.def(Type::PRED);
                    k.insts.push(Inst {
                        results: vec![value, valid],
                        op: Op::Shuffle(Shuffle::Idx),
                        args: vec![row, src, clamp, members],
                    });
                    let a = k.emit(F32, Op::Bitcast, &[value.id]);
                    *sum = k.alu(F32, Alu::Fma, &[a, b, *sum]);
                }
            }
        }
        (sums, col)
    } else {
        let b = k.load(y, j);
        let sums = std::array::from_fn::<_, ROWS, _>(|r| {
            let index = k.alu(I32, Alu::Add, &[bases[r], counter]);
            let a = k.load(x, index);
            k.alu(F32, Alu::Fma, &[a, b, acc[r]])
        });
        (sums, j)
    };
    let step = k.int(if tiled { 32 } else { 1 });
    let next = k.alu(I32, Alu::Add, &[counter, step]);
    let next_j = if tiled {
        next_j
    } else {
        k.alu(I32, Alu::Add, &[j, bound])
    };
    let pred = k.cmp(Cmp::Lt, next, bound);
    let mut again = vec![next, bound, next_j];
    again.extend(sums);
    k.end(Terminator::Cond {
        pred,
        yes: edge(1, &again),
        no: edge(2, &sums),
    });

    for base in bases {
        let result = k.arg(F32);
        let index = k.alu(I32, Alu::Add, &[base, col]);
        k.store(z, index, result);
    }
    k.finish(if ROWS == 1 { "gemm" } else { "gemm4" }, 0)
}

fn suite() -> Result<Module, Error> {
    let module = Module {
        kernels: vec![
            pointwise("VecAdd_kernel")?,
            pointwise("fma_serial")?,
            pointwise("fma_four")?,
            row_sum(),
            gemm::<1>(false),
            gemm::<4>(false),
        ],
    };
    module.verify()?;
    Ok(module)
}

fn main() -> Result<(), Error> {
    let module = match std::env::args().nth(1).as_deref() {
        None => suite()?,
        Some("--warp-rows") => Module {
            kernels: vec![warp_rows()],
        },
        Some("--tile") => Module {
            kernels: vec![gemm::<1>(true), gemm::<4>(true)],
        },
        Some("--pairs") => Module {
            kernels: vec![reduction(true)],
        },
        _ => {
            return Err(Error(
                "usage: native_scaling [--warp-rows|--tile|--pairs]".into(),
            ));
        }
    };
    module.verify()?;
    print!("{module}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{gemm, reduction, row_sum, suite, warp_rows};
    use kir::Error;
    use kir::interp::{FloatMode, Launch, pack_params, run_with_float_mode};
    use kir::ir::Module;

    #[test]
    fn published_kir_matches_the_native_programs() -> Result<(), Error> {
        let text = include_str!("../../../benchmarks/cuda/workloads/scaling.kir");
        let module = suite()?;
        assert_eq!(module.to_string(), text);
        assert_eq!(text.parse::<Module>()?, module);
        for (kernels, text) in [
            (
                vec![gemm::<1>(true), gemm::<4>(true)],
                include_str!("../../../benchmarks/cuda/workloads/tile.kir"),
            ),
            (
                vec![reduction(true)],
                include_str!("../../../benchmarks/cuda/workloads/pairs.kir"),
            ),
        ] {
            let module = Module { kernels };
            module.verify()?;
            assert_eq!(module.to_string(), text);
            assert_eq!(text.parse::<Module>()?, module);
        }
        Ok(())
    }

    #[test]
    fn cooperative_kernels_preserve_accumulation_order_and_guards() -> Result<(), Error> {
        // Include cancellation and products that round differently under reassociation.
        for (name, n, rows) in [
            ("row_sum", 1024usize, 0),
            ("row_sum", 16384, 0),
            ("gemm", 32, 1),
            ("gemm", 64, 1),
            ("gemm4", 32, 4),
            ("gemm4", 64, 4),
        ] {
            let words = if rows == 0 { n } else { n * n };
            let groups = if rows == 0 { 1 } else { words / (256 * rows) };
            let mut initial = vec![0xa5; 12 * words + 128];
            let mut state = 0x7f4a7c15u32;
            for word in initial[..8 * words].chunks_exact_mut(4) {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let value = [1.0_f32, 1.0e12, -1.0e12, -0.0, -0.7, 0.125, -1.0, 3.1]
                    [(state >> 29) as usize];
                word.copy_from_slice(&value.to_le_bytes());
            }
            let run = |optimized| -> Result<Vec<u8>, Error> {
                let kernel = match rows {
                    0 => reduction(optimized),
                    1 => gemm::<1>(optimized),
                    _ => gemm::<4>(optimized),
                };
                let len = (words * 4) as u64;
                let params = pack_params(&kernel, &[0, len, 2 * len, n as u64])?;
                let launch = Launch {
                    block: [256, 1, 1],
                    grid: [groups as u32, 1, 1],
                    ..Launch::default()
                };
                let mut arena = initial.clone();
                run_with_float_mode(&kernel, launch, &params, &mut arena, &[], FloatMode::G13)?;
                Ok(arena)
            };
            let expected = run(false)?;
            assert!(run(true)? == expected, "{name} width {n}");
        }
        Ok(())
    }

    #[test]
    fn warp_rows_preserves_tree_order_on_non_associative_inputs() -> Result<(), Error> {
        let rows = warp_rows();
        let module = Module {
            kernels: vec![rows.clone()],
        };
        assert_eq!(
            module.to_string(),
            include_str!("../../../benchmarks/cuda/workloads/warp_rows.kir")
        );
        let mut initial = vec![0xa5; 16 * 1024 + 128];
        let mut state = 0x7f4a7c15u32;
        for word in initial[..16 * 1024].chunks_exact_mut(4) {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let bits =
                [1.0_f32, 1.0e20, -1.0e20, -0.0, -0.5, 0.125, -1.0, 3.0][(state >> 29) as usize];
            word.copy_from_slice(&bits.to_le_bytes());
        }
        let mut expected = initial.clone();
        for (kernel, groups, arena) in [(row_sum(), 16, &mut expected), (rows, 2, &mut initial)] {
            let params = pack_params(&kernel, &[0, 0, 16 * 1024, 256])?;
            let launch = Launch {
                block: [256, 1, 1],
                grid: [groups, 1, 1],
                ..Launch::default()
            };
            run_with_float_mode(&kernel, launch, &params, arena, &[], FloatMode::G13)?;
        }
        assert!(initial == expected);
        Ok(())
    }

    #[test]
    fn native_programs_preserve_inputs_and_inactive_outputs() -> Result<(), Error> {
        // Fresh inputs differ from the hardware fixtures. Check every byte,
        // including the inactive tail and the second reduction row.
        let module = suite()?;
        for (name, width, groups, outputs, value) in [
            ("VecAdd_kernel", 245, 1, 245, 3.0_f32),
            ("fma_serial", 256, 1, 256, 257.0),
            ("fma_four", 256, 1, 256, 160.0),
            ("row_sum", 512, 2, 2, 512.0),
            ("gemm", 32, 4, 1024, 64.0),
            ("gemm4", 32, 1, 1024, 64.0),
        ] {
            let kernel = module.kernel(name).ok_or_else(|| Error(name.into()))?;
            let launch = Launch {
                block: [256, 1, 1],
                grid: [groups, 1, 1],
                ..Launch::default()
            };
            let params = pack_params(kernel, &[0, 4096, 8192, width])?;
            let mut arena = vec![0xa5; 3 * 4096];
            for (i, word) in arena[..8192].chunks_exact_mut(4).enumerate() {
                let v = if i < 1024 { 1.0_f32 } else { 2.0_f32 };
                word.copy_from_slice(&v.to_le_bytes());
            }
            let mut expected = arena.clone();
            for word in expected[8192..].chunks_exact_mut(4).take(outputs) {
                word.copy_from_slice(&value.to_le_bytes());
            }
            run_with_float_mode(kernel, launch, &params, &mut arena, &[], FloatMode::G13)?;
            assert!(arena == expected, "{name} modified the wrong bytes");
        }
        Ok(())
    }
}
