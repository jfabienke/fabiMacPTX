// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cooperative square matrix product. The reduction can be grouped by the
//! implementation. A strict sequential recurrence remains a separate Fp64Plan.
use crate::{Error, error};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatrixInput {
    F64,
    F32,
    F16,
    Bf16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MatrixPlan {
    pub n: u32,
    pub input: MatrixInput,
}
impl MatrixPlan {
    /// Pack two ordinary row-major matrices, preserving each input bit pattern.
    /// Use f64, f32 or raw u16 values (binary16 or bfloat16). The returned
    /// elements must be transferred in little-endian order.
    pub fn pack_inputs<T: Copy>(self, a: &[T], b: &[T]) -> Result<Vec<T>, Error> {
        let group = if matches!(self.input, MatrixInput::F16 | MatrixInput::Bf16) {
            4
        } else {
            1
        };
        self.pack_grouped(a, b, group)
    }

    /// Alternate layout for backends that consume eight consecutive K values per lane.
    pub fn pack_inputs_k8<T: Copy>(self, a: &[T], b: &[T]) -> Result<Vec<T>, Error> {
        if !matches!(self.input, MatrixInput::F16 | MatrixInput::Bf16) {
            return Err(error("K8 packing requires 16-bit matrix inputs"));
        }
        self.pack_grouped(a, b, 8)
    }

    fn pack_grouped<T: Copy>(self, a: &[T], b: &[T], group: usize) -> Result<Vec<T>, Error> {
        let (bytes, _) = self.byte_lengths()?;
        let n = self.n as usize;
        if a.len() != n * n || b.len() != a.len() || std::mem::size_of::<T>() != bytes / (2 * n * n)
        {
            return Err(error("incorrect matrix input shape or element width"));
        }
        let mut packed = Vec::with_capacity(2 * n * n);
        for k in (0..n).step_by(group) {
            for row in a.chunks_exact(n) {
                packed.extend_from_slice(&row[k..k + group]);
            }
        }
        if group == 1 {
            packed.extend_from_slice(b);
        } else {
            for k in (0..n).step_by(group) {
                for col in 0..n {
                    for j in 0..group {
                        packed.push(b[(k + j) * n + col]);
                    }
                }
            }
        }
        Ok(packed)
    }

    /// Evaluate C = A B. Packed input holds A then B. For each K group,
    /// store its values per row of A or column of B in increasing K order.
    /// By default, groups contain four values for 16-bit inputs and one otherwise.
    /// C is row-major, accumulated in FP32 for all inputs except FP64.
    pub fn byte_lengths(self) -> Result<(usize, usize), Error> {
        if !self.n.is_power_of_two() || !(16..=4096).contains(&self.n) {
            return Err(error(
                "matrix dimension must be a power of two in 16..=4096",
            ));
        }
        let count = (self.n as usize).pow(2);
        let width = match self.input {
            MatrixInput::F64 => 8,
            MatrixInput::F32 => 4,
            _ => 2,
        };
        Ok((2 * count * width, count * width.max(4)))
    }
}
