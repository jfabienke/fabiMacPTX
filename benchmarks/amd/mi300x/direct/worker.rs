// SPDX-License-Identifier: MIT OR Apache-2.0
//! Resident worker for kir-runtime. Neither raw addresses nor arbitrary GPU code cross the pipe.
use crate::{guarded, inputs, kfd::Kfd, verify, Backend, Result, BLOCK, GUARD, KERNELS};
use std::io::{self, Read, Write};

mod client {
    include!(concat!(env!("KIR_NATIVE"), "/client.rs"));
}

fn kernels() -> impl Iterator<Item = (&'static crate::Kernel, u32)> {
    KERNELS
        .iter()
        .filter(|k| k.width > 0)
        .map(|k| (k, 1))
        .chain(crate::WIDE_KERNELS.iter().map(|k| (k, 4)))
}

fn word(reader: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

pub fn serve(mut b: Kfd) -> Result<()> {
    let mut reader = io::stdin().lock();
    let mut writer = io::stdout().lock();
    writer.write_all(client::READY)?;
    writer.flush()?;
    let mut resident = None;
    let mut allocations = None;
    let mut prepared = None;
    loop {
        let mut size = [0; 4];
        if reader.read(&mut size[..1])? == 0 {
            break;
        }
        reader.read_exact(&mut size[1..])?;
        let size = u32::from_le_bytes(size) as usize;
        let n = word(&mut reader)?;
        let count = word(&mut reader)? as usize;
        if !(1..=client::MAX_IMAGE).contains(&size)
            || !(1..=client::MAX_WORDS).contains(&(n as usize))
            || !n.is_multiple_of(BLOCK)
            || !(1..=100).contains(&count)
        {
            return Err("invalid worker request".into());
        }
        let mut image = vec![0; size];
        reader.read_exact(&mut image)?;
        let end = GUARD + n as usize * 4;
        let mut input = vec![0xa5; end + GUARD];
        let mut output = input.clone();
        reader.read_exact(&mut input[GUARD..end])?;
        reader.read_exact(&mut output[GUARD..end])?;
        let Some((k, words)) =
            kernels().find(|(k, words)| k.image == image && n.is_multiple_of(BLOCK * *words))
        else {
            writer.write_all(&[1])?;
            writer.flush()?;
            continue;
        };
        if resident != Some(k.name) {
            if resident.is_some() {
                b.unload()?;
            }
            b.load(k)?;
            resident = Some(k.name);
            prepared = None;
        }
        if let Some((len, x, y)) = allocations {
            if len != input.len() {
                b.free(y)?;
                b.free(x)?;
                allocations = None;
                prepared = None;
            }
        }
        let (_, x, y) = match allocations {
            Some(pair) => pair,
            None => {
                let len = input.len();
                let pair = (len, b.alloc(len)?, b.alloc(len)?);
                allocations = Some(pair);
                pair
            }
        };
        b.write(x, &input)?;
        b.write(y, &output)?;
        if prepared != Some(count) {
            let args = [x + GUARD as u64, y + GUARD as u64];
            if args
                .iter()
                .any(|va| !va.is_multiple_of(u64::from(words) * 4))
            {
                return Err("misaligned KFD buffer".into());
            }
            b.prepare(n / words, Some(args), count)?;
            prepared = Some(count);
        }
        b.submit()?;
        b.wait()?;
        let mut scratch = vec![0; input.len()];
        b.read(x, &mut scratch)?;
        verify(&input, &scratch, "worker input")?;
        b.read(y, &mut scratch)?;
        verify(&output[..GUARD], &scratch[..GUARD], "worker prefix")?;
        verify(&output[end..], &scratch[end..], "worker suffix")?;
        writer.write_all(&[0])?;
        writer.write_all(&scratch[GUARD..end])?;
        writer.flush()?;
    }
    if resident.is_some() {
        b.unload()?;
    }
    if let Some((_, x, y)) = allocations {
        b.free(y)?;
        b.free(x)?;
    }
    b.close()
}

// Exercise the exact client source shipped with kir-runtime, including a rejected object,
// repeated allocation reuse, switching kernels and resizing the buffers.
pub fn smoke() -> Result<()> {
    let mut c = client::Client::start(
        &std::env::current_exe()?,
        std::env::var("CUDA_VISIBLE_DEVICES")?.parse()?,
        std::env::var("KIR_RENDER_MINOR")?.parse()?,
    )?;
    let mut y = vec![7u32; 256];
    let x = inputs(256, 6);
    let error = c
        .execute(b"unknown", &x, &mut y, 1)
        .expect_err("unlisted object was accepted");
    if error.kind() != io::ErrorKind::Unsupported || y.iter().any(|&v| v != 7) {
        return Err("rejection failed".into());
    }
    for (k, words) in kernels() {
        if words == 4
            && !matches!(c.execute(k.image,&x,&mut y,1), Err(e) if e.kind()==io::ErrorKind::Unsupported)
        {
            return Err("partial vector block accepted".into());
        }
        for n in [256, 256, 512].map(|n| n * words as usize) {
            let x = inputs(n, 6);
            let mut y = vec![7u32; n];
            c.execute(k.image, &x, &mut y, 10)?;
            let sums = guarded(&x, k.width);
            for (i, &v) in x.iter().enumerate() {
                let expected = match k.name {
                    "accumulate" | "accumulate_x4" => 7u32.wrapping_add(v.wrapping_mul(10)),
                    "select" | "select_x4" => {
                        if v & 1 == 0 {
                            v.wrapping_mul(3).wrapping_add(7)
                        } else {
                            v ^ 0x9e37_79b9
                        }
                    }
                    _ => u32::from_le_bytes(sums.as_chunks::<4>().0[GUARD / 4 + i]),
                };
                if y[i] != expected {
                    return Err(format!("worker {} lane {i} mismatch", k.name).into());
                }
            }
        }
    }
    c.finish()?;
    println!("SESSION_PASS");
    Ok(())
}
