// SPDX-License-Identifier: MIT OR Apache-2.0
//! Portable per-warp fragments. A lane owns one row of A or column of B,
//! partitioned by K. C and D partition the columns of the same row.
use super::{Cta, Error, FloatMode, Inst, Value, WARP, error, softfloat};
use crate::ir::{Alu, Float, Matrix as M, MatrixOp as T, Scalar, Type};

impl Cta<'_> {
    pub(super) fn matrix(
        &mut self,
        inst: &Inst,
        lanes: &[usize],
        op: T,
        m: M,
    ) -> Result<Vec<Vec<Value>>, Error> {
        if lanes.len() != WARP {
            return Err(error("matrix operation requires a complete warp"));
        }
        if op == T::Mma {
            return self.multiply(inst, lanes, m);
        }
        let ptr = self.types[&inst.args[0]];
        let address = |lane| {
            let base = self.registers.get(lane, inst.args[0]).bits()?;
            let stride = self
                .registers
                .get(lane, inst.args[inst.args.len() - 1])
                .bits()?;
            Ok::<_, Error>((base, stride))
        };
        let (base, stride) = address(lanes[0])?;
        for &lane in lanes {
            if address(lane)? != (base, stride) {
                return Err(error("nonuniform matrix reference"));
            }
        }
        let acc = matches!(op, T::LoadC | T::StoreD);
        let element = if acc { m.accumulator() } else { m.element() };
        let size = u64::from(element.bits() / 8);
        let count = if acc {
            m.columns()
        } else {
            m.depth() / m.groups()
        };
        let pack = if acc { 1 } else { (4 / size).max(1) as usize };
        let ty = Type::Scalar(element);
        let mut output = Vec::new();
        for (i, &lane) in lanes.iter().enumerate() {
            let row = i % m.side();
            let start = i / m.side() * count;
            let mut frag = vec![0u64; count / pack];
            for j in 0..count {
                let delta = (row as u64 * stride + (start + j) as u64) * size;
                let addr = base
                    .checked_add(delta)
                    .ok_or_else(|| error("matrix address overflow"))?;
                if op == T::StoreD {
                    let val = self.registers.get(lane, inst.args[1]).elements()?[j];
                    self.store(lane, ptr, addr, ty, &Value::Bits(val))?;
                } else {
                    frag[j / pack] |=
                        self.load(lane, ptr, addr, ty)?.bits()? << ((j % pack) * size as usize * 8);
                }
            }
            if m == M::F16 && !acc {
                frag.extend_from_within(..);
            }
            output.push(if op == T::StoreD {
                vec![]
            } else {
                vec![Value::Aggregate(frag)]
            });
        }
        Ok(output)
    }

    fn multiply(&self, inst: &Inst, lanes: &[usize], m: M) -> Result<Vec<Vec<Value>>, Error> {
        let bits = m.element().bits() as usize;
        let pack = (32 / bits).max(1);
        let chunk = m.depth() / m.groups();
        let input = |arg: usize, row: usize, k: usize| -> Result<u64, Error> {
            let lane = lanes[row + (k / chunk) * m.side()];
            let frag = self.registers.get(lane, inst.args[arg]).elements()?;
            let value =
                (frag[(k % chunk) / pack] >> ((k % pack) * bits)) & softfloat::mask(bits as u32);
            Ok(match m {
                M::F16 | M::Bf16 => softfloat::convert(
                    value,
                    m.element(),
                    Scalar::F32,
                    false,
                    false,
                    false,
                    Float::default(),
                ),
                _ => value,
            })
        };
        let mut output = Vec::new();
        for (i, &lane) in lanes.iter().enumerate() {
            let mut c = self.registers.get(lane, inst.args[2]).elements()?.to_vec();
            for (j, acc) in c.iter_mut().enumerate() {
                for k in 0..m.depth() {
                    let a = input(0, i % m.side(), k)?;
                    let b = input(1, i / m.side() * m.columns() + j, k)?;
                    let args = [a, b, *acc];
                    *acc = match (m, self.float_mode) {
                        (M::U8, _) => (*acc + a * b) & 0xffff_ffff,
                        (_, FloatMode::G13) => softfloat::g13_arithmetic(
                            m.accumulator(),
                            Alu::Fma,
                            &args,
                            Float::default(),
                        ),
                        _ => softfloat::arithmetic(
                            m.accumulator(),
                            Alu::Fma,
                            &args,
                            Float::default(),
                        ),
                    }
                }
            }
            output.push(vec![Value::Aggregate(c)]);
        }
        Ok(output)
    }
}
