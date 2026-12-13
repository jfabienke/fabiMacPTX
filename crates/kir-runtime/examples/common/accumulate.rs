use kir_runtime::{KernelBuilder, VerifiedKernel};

pub const STAGES: usize = 4;
pub const TAIL: usize = 11;

pub fn stage(repeat: bool, forward: bool) -> Result<VerifiedKernel, kir::Error> {
    let mut k = KernelBuilder::new("accumulate");
    let n = k.scalar::<i32>("n");
    let x = k.input::<f32>("x");
    let y = k.inout::<f32>("y");
    let i = k.global_id_x_i32();
    k.return_if_ge(i, n);
    let a = k.load(x, i);
    let b = k.load(y, i);
    let mut sum = k.add(a, b);
    if forward {
        k.store(y, i, sum);
        sum = k.load(y, i);
    }
    if repeat || forward {
        let again = k.load(x, i);
        sum = k.add(again, sum);
    }
    k.store(y, i, sum);
    k.finish()
}
