// SPDX-License-Identifier: MIT OR Apache-2.0
//! Isolated MI350X benchmark. Only locally generated, fixed-geometry code is embedded.
mod hip;
mod kfd;
mod worker;

use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const BLOCK: u32 = 128;
const GUARD: usize = 256;
const SAMPLES: usize = 21;

struct Kernel {
    name: &'static str,
    width: usize,
    image: &'static [u8],
}

macro_rules! kernel {
    ($name:literal,$width:literal) => {
        Kernel {
            name: $name,
            width: $width,
            image: include_bytes!(concat!(env!("KIR_NATIVE"), "/", $name, "_gfx950.hsaco")),
        }
    };
}

const KERNELS: [Kernel; 8] = [
    kernel!("exit", 0),
    kernel!("copy", 1),
    kernel!("sum_l32_readlane", 32),
    kernel!("sum_l32_butterfly", 32),
    kernel!("sum_n64_readlane", 64),
    kernel!("sum_n64_butterfly", 64),
    kernel!("accumulate", 1),
    kernel!("select", 1),
];

// These require four adjacent logical words per physical work item.
// Keep the original P1 sweep and its results schema unchanged.
const WIDE_KERNELS: [Kernel; 3] = [
    kernel!("copy_x4", 1),
    kernel!("accumulate_x4", 1),
    kernel!("select_x4", 1),
];

trait Backend {
    fn load(&mut self, k: &Kernel) -> Result<()>;
    fn unload(&mut self) -> Result<()>;
    fn alloc(&self, bytes: usize) -> Result<u64>;
    fn free(&self, ptr: u64) -> Result<()>;
    fn write(&self, ptr: u64, buf: &[u8]) -> Result<()>;
    fn read(&self, ptr: u64, buf: &mut [u8]) -> Result<()>;
    fn prepare(&mut self, n: u32, args: Option<[u64; 2]>, count: usize) -> Result<()>;
    fn submit(&mut self) -> Result<()>;
    fn wait(&self) -> Result<()>;
    // Separate device profiling pass to keep timer events out of the host loop.
    fn profile_ns(&mut self) -> Result<Option<u64>>;
    fn close(self) -> Result<()>;
}

fn inputs(n: usize, pattern: u32) -> Vec<u32> {
    let mut state = 0x5eed_cafe_u32;
    (0..n as u32)
        .map(|i| match pattern {
            0 => i % 64,
            1..=4 => {
                if i % 64 == [0, 31, 32, 63][pattern as usize - 1] {
                    0x1234_5678 + (i & !63)
                } else {
                    0
                }
            }
            5 => {
                if i % 32 == 0 {
                    u32::MAX
                } else {
                    i + 1
                }
            }
            _ => {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state
            }
        })
        .collect()
}

fn guarded(words: &[u32], width: usize) -> Vec<u8> {
    let mut buf = vec![0xa5; 2 * GUARD + words.len() * 4];
    if width > 0 {
        for (src, dst) in words
            .chunks_exact(width)
            .zip(buf[GUARD..].chunks_exact_mut(4 * width))
        {
            let bytes = src
                .iter()
                .copied()
                .fold(0u32, u32::wrapping_add)
                .to_le_bytes();
            dst.as_chunks_mut::<4>().0.fill(bytes);
        }
    }
    buf
}

fn verify(expected: &[u8], actual: &[u8], name: &str) -> Result<()> {
    if actual.len() != expected.len() {
        return Err("buffer length mismatch".into());
    }
    if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
        return Err(format!(
            "{name} mismatch at allocation byte {i}, expected {} got {}",
            expected[i], actual[i]
        )
        .into());
    }
    Ok(())
}

fn median(x: &mut [u64]) -> u64 {
    x.sort_unstable();
    x[x.len() / 2]
}

fn run_case<B: Backend>(b: &mut B, k: &Kernel, n: u32, pattern: u32, bench: bool) -> Result<()> {
    let words = inputs(n as usize, pattern);
    let input = guarded(&words, 1);
    let mut expected = guarded(&words, k.width);
    if k.name == "select" {
        for (src, dst) in words.iter().zip(expected[GUARD..].as_chunks_mut::<4>().0) {
            let v = if src & 1 == 0 {
                src.wrapping_mul(3).wrapping_add(7)
            } else {
                *src ^ 0x9e37_79b9
            };
            *dst = v.to_le_bytes();
        }
    }
    let mut poison = vec![0xa5; input.len()];
    if k.width > 0 {
        poison[GUARD..GUARD + words.len() * 4].fill(0x5a);
    }
    let mut actual = vec![0; input.len()];
    let x = b.alloc(input.len())?;
    let y = b.alloc(input.len())?;
    let args = (k.width > 0).then_some([x + GUARD as u64, y + GUARD as u64]);
    b.write(x, &input)?;
    b.write(y, &poison)?;
    let mut check = |b: &B, scratch: &mut [u8], launches: usize| -> Result<()> {
        if k.name == "accumulate" {
            // Every packet contributes x once. This detects missed replays and RAW races.
            for (src, dst) in words.iter().zip(expected[GUARD..].as_chunks_mut::<4>().0) {
                *dst = 0x5a5a_5a5a_u32
                    .wrapping_add(src.wrapping_mul(launches as u32))
                    .to_le_bytes();
            }
        }
        b.read(x, scratch)?;
        verify(&input, scratch, "input/guard")?;
        b.read(y, scratch)?;
        verify(&expected, scratch, "output/guard")
    };
    b.prepare(n, args, 1)?;
    let t = Instant::now();
    b.submit()?;
    b.wait()?;
    let first = t.elapsed().as_nanos();
    check(b, &mut actual, 1)?;
    if bench {
        println!("FIRST {} {n} {first}", k.name);
        for count in [1, 10, 100] {
            let prep = Instant::now();
            b.prepare(n, args, count)?;
            println!("PREP {} {n} {count} {}", k.name, prep.elapsed().as_nanos());
            for _ in 0..3 {
                b.submit()?;
                b.wait()?;
            }
            b.write(y, &poison)?;
            let mut enqueue = [0; SAMPLES];
            let mut wall = [0; SAMPLES];
            for i in 0..SAMPLES {
                let t = Instant::now();
                b.submit()?;
                enqueue[i] = t.elapsed().as_nanos() as u64;
                b.wait()?;
                wall[i] = t.elapsed().as_nanos() as u64;
            }
            check(b, &mut actual, count * SAMPLES)?;
            b.write(y, &poison)?;
            let mut device = Vec::new();
            for _ in 0..SAMPLES {
                if let Some(ns) = b.profile_ns()? {
                    device.push(ns);
                }
            }
            check(b, &mut actual, count * SAMPLES)?;
            let dev = if device.len() == SAMPLES {
                median(&mut device)
            } else {
                0
            };
            let p50 = median(&mut wall);
            println!(
                "ROW {} {n} {count} {} {p50} {} {dev}",
                k.name,
                median(&mut enqueue),
                wall[19]
            );
        }
    }
    b.free(y)?;
    b.free(x)?;
    Ok(())
}

fn run(mut b: impl Backend, bench: bool) -> Result<()> {
    for k in &KERNELS {
        eprintln!("loading {}", k.name);
        let t = Instant::now();
        b.load(k)?;
        println!("LOAD {} {}", k.name, t.elapsed().as_nanos());
        if bench {
            for n in [256, 16384, 1048576, 16777216] {
                run_case(&mut b, k, n, 6, true)?;
                if k.width == 0 {
                    break;
                }
            }
        } else if k.width == 0 {
            for n in [128, 256, 512] {
                run_case(&mut b, k, n, 0, false)?;
            }
        } else {
            for pattern in 0..7 {
                run_case(&mut b, k, 256, pattern, false)?;
            }
        }
        b.unload()?;
        println!("PASS {}", k.name);
    }
    b.close()?;
    println!("DONE");
    Ok(())
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 2
        || !matches!(args[1].as_str(), "check" | "bench" | "serve" | "smoke")
        || std::env::var("KIR_LIVE_GFX950").as_deref() != Ok("1")
    {
        return Err("use the gated MI350X runner".into());
    }
    if args[1] == "serve" {
        return worker::serve(kfd::Kfd::open(true)?);
    }
    if args[1] == "smoke" {
        return worker::smoke();
    }
    let bench = args[1] == "bench";
    match args[0].as_str() {
        "hip" | "graph" => run(hip::Hip::open(args[0] == "graph")?, bench),
        "kfd" | "agent" => run(kfd::Kfd::open(args[0] == "agent")?, bench),
        _ => Err("unknown backend".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn waves_guards_and_wraparound() {
        let w = inputs(256, 0);
        let a = guarded(&w, 32);
        assert_eq!(&a[256..260], &496u32.to_le_bytes());
        assert_eq!(&a[384..388], &1520u32.to_le_bytes());
        assert_eq!(&guarded(&w, 64)[256..260], &2016u32.to_le_bytes());
        for i in [0, 256, a.len() - 1] {
            let mut bad = a.clone();
            bad[i] ^= 1;
            assert!(verify(&a, &bad, "fixture").is_err());
        }
        assert_eq!(&guarded(&[u32::MAX, 1], 2)[256..260], &0u32.to_le_bytes());
    }
}
