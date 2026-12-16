// Independent execution of silicon.py's checked G13 instruction stream.
// Standalone rustc binary: no link to the interpreter, encoder or simulator.
use std::io::{self, Read};

const BASE: u64 = 0x1500000000;
const SHARED: usize = 98304 / 4;
const FULL: u32 = u32::MAX;

struct Inst {
    op: u8,
    word: u32,
    dst: usize,
    src: [i16; 4],
}

#[derive(Default)]
struct Memory {
    words: Vec<u32>,
    // Exactly one access for each input/output word. Zero denotes a red
    // zone, untouched row padding, or an already consumed word.
    permissions: Vec<u8>,
    params: std::ops::Range<usize>,
    shared: usize,
    stride: usize,
    initialized: Vec<bool>,
    owners: Vec<i32>,
    written: Vec<bool>,
    counts: [u64; 8],
}

impl Memory {
    fn access(&mut self, thread: usize, inst: &Inst, v: [u32; 4]) -> u32 {
        let address = u64::from(v[0]) | u64::from(v[1]) << 32;
        assert!(address >= BASE && address.is_multiple_of(4) && v[2] < (1 << 31));
        let at = ((address - BASE) / 4) as usize + v[2] as usize;
        let store = inst.op == 0x45;
        if inst.src[0] == 10 {
            assert!(store && (self.shared..self.shared + SHARED).contains(&at));
        }
        if inst.src[0] == 8 {
            let frame = self.shared + SHARED + thread * self.stride;
            assert!(
                (frame..frame + self.stride).contains(&at),
                "private spill escaped thread"
            );
            self.counts[store as usize] += 1;
        } else if (self.shared..self.shared + SHARED).contains(&at) {
            let i = at - self.shared;
            // A word with multiple readers cannot be written in this
            // barrier epoch. A writer must be the sole accessor.
            let lane = thread as i32;
            let owner = self.owners[i];
            if owner == -1 {
                self.owners[i] = lane;
            } else if owner != lane {
                assert!(
                    !store && !self.written[i],
                    "unfenced CTA access {i} by {thread} after {owner}"
                );
                self.owners[i] = -2;
            }
            self.written[i] |= store;
            self.counts[2 + store as usize] += 1;
        } else if self.params.contains(&at) {
            assert!(!store);
            self.counts[4] += 1;
            return self.words[at];
        } else {
            assert_eq!(
                self.permissions[at],
                if store { 2 } else { 1 },
                "unexpected transfer at {at}"
            );
            self.permissions[at] = 0;
            self.counts[5 + store as usize] += 1;
            if store {
                assert_eq!(v[3], self.words[at], "wrong tile value at {at}");
            }
            return self.words[at];
        }
        if store {
            self.words[at] = v[3];
            self.initialized[at - self.shared] = true;
        }
        assert!(
            self.initialized[at - self.shared],
            "uninitialized scratch word {at}"
        );
        self.words[at]
    }
}

struct Warp {
    pc: usize,
    active: u32,
    stack: Vec<u32>,
    regs: [[u32; 32]; 160],
    valid: [u32; 160],
    steps: usize,
    repeats: usize,
}

impl Warp {
    fn new(uniforms: &[u32]) -> Self {
        let mut warp = Self {
            pc: 0,
            active: FULL,
            stack: Vec::new(),
            regs: [[0; 32]; 160],
            valid: [0; 160],
            steps: 0,
            repeats: 0,
        };
        for (i, &word) in uniforms.iter().enumerate() {
            warp.regs[128 + i].fill(word);
            warp.valid[128 + i] = FULL;
        }
        warp
    }

    fn read(&self, reg: i16, lane: usize) -> u32 {
        if reg < 0 {
            return (-1 - reg) as u32;
        }
        assert!(
            self.valid[reg as usize] & (1 << lane) != 0,
            "uninitialized register {reg} at {}",
            self.pc - 1
        );
        self.regs[reg as usize][lane]
    }

    fn advance(&mut self, warp: usize, code: &[Inst], mem: &mut Memory) -> Option<usize> {
        loop {
            self.steps += 1;
            assert!(self.steps <= 32_000_000, "unbounded tensor shader");
            let inst = &code[self.pc];
            let w = inst.word;
            self.pc += 1;
            match inst.op {
                0x88 => {
                    assert!(self.stack.is_empty() && self.active == FULL);
                    return None;
                }
                0x38 => continue, // waits already validated by decoder
                0xf5 => {
                    if code[self.pc].op != 0x68 {
                        // An async wait orders this warp only. It cannot
                        // release a different warp's shared-tile accesses.
                        mem.counts[7] += u64::from(self.active.count_ones());
                        continue;
                    }
                    assert_eq!(self.active, FULL);
                    self.pc += 1;
                    return Some(self.pc);
                }
                0x52 => {
                    if w == 0xe52 {
                        self.active = self.stack.pop().expect("pop");
                    } else {
                        self.stack.push(self.active);
                        for lane in 0..32 {
                            if self.active & (1 << lane) == 0 {
                                continue;
                            }
                            let a = self.read(inst.src[0], lane);
                            let b = self.read(inst.src[1], lane);
                            let keep = match w {
                                0x852 => a == b,
                                0x952 => a != b,
                                0xa852 => (a as i32) < (b as i32),
                                _ => panic!("predicate"),
                            };
                            if !keep {
                                self.active &= !(1 << lane);
                            }
                        }
                    }
                    continue;
                }
                0 | 0x20 => {
                    if (self.active != 0) == (inst.op == 0) {
                        if inst.op == 0 {
                            self.repeats += 1;
                        }
                        self.pc = w as usize;
                    }
                    continue;
                }
                _ => {}
            }
            let mut out = [0; 32];
            for (lane, result) in out.iter_mut().enumerate() {
                if self.active & (1 << lane) == 0 {
                    continue;
                }
                let thread = warp * 32 + lane;
                let [a, b, c, d] = inst.src.map(|r| self.read(r, lane));
                *result = match inst.op {
                    0x62 => w,
                    0x72 => match w {
                        0..=2 | 49 | 50 => 0,
                        48 | 80 => thread as u32,
                        52 => lane as u32,
                        _ => panic!("special"),
                    },
                    0x6f => {
                        assert_eq!(self.active, FULL);
                        let source = if w < 32 {
                            w as usize
                        } else {
                            lane ^ (w as usize & 31)
                        };
                        self.read(inst.src[0], source)
                    }
                    5 | 0x45 => mem.access(thread, inst, [a, b, c, d]),
                    0x0e => a.wrapping_add(b << w),
                    0x1e => a.wrapping_mul(b).wrapping_add(c),
                    0x3e => {
                        if (w >> 26) & 3 == 2 {
                            a.count_ones()
                        } else {
                            a.reverse_bits()
                        }
                    }
                    0x7e => match w {
                        5 => !a,
                        6 => a ^ b,
                        8 => a & b,
                        14 => a | b,
                        _ => panic!("logic"),
                    },
                    0x2e => match w {
                        0 => a.checked_shl(b & 127).unwrap_or(0),
                        1 => a.checked_shr(b & 127).unwrap_or(0),
                        2 => ((a as i32) >> (b & 127).min(31)) as u32,
                        _ => panic!("shift"),
                    },
                    0x12 => {
                        if match w {
                            0 => a == b,
                            1 => a < b,
                            5 => (a as i32) < (b as i32),
                            _ => panic!("condition"),
                        } {
                            c
                        } else {
                            d
                        }
                    }
                    0x1a | 0x2a | 0x3a => {
                        let [x, y, z] = [a, b, c].map(f32::from_bits);
                        let f = match inst.op {
                            0x1a => x * y,
                            0x2a => x + y,
                            _ => x.mul_add(y, z),
                        };
                        assert!(f.is_finite() && !f.is_subnormal());
                        f.to_bits()
                    }
                    op => panic!("unreviewed opcode {op:x}"),
                };
            }
            if inst.op != 0x45 {
                let reg = inst.dst;
                assert!(reg < 128);
                for (i, val) in out.into_iter().enumerate() {
                    if self.active & (1 << i) != 0 {
                        self.regs[reg][i] = val;
                    }
                }
                self.valid[reg] |= self.active;
            }
        }
    }
}

fn main() {
    let mut bytes = Vec::new();
    io::stdin()
        .read_to_end(&mut bytes)
        .expect("decoded tensor trace");
    let mut data = bytes.as_slice();
    let mut word = || {
        let mut b = [0; 4];
        data.read_exact(&mut b).expect("word");
        u32::from_le_bytes(b)
    };
    let [stride, params, len, shared] = std::array::from_fn(|_| word() as usize);
    let uniforms: Vec<_> = (0..14).map(|_| word()).collect();
    let mut words: Vec<_> = (0..shared).map(|_| word()).collect();
    words.resize(shared + SHARED + 256 * stride, 0);
    let (permissions, ops) = data.split_at(shared);
    let mut memory = Memory {
        words,
        permissions: permissions.to_vec(),
        params: params..params + len,
        shared,
        stride,
        initialized: vec![false; SHARED + 256 * stride],
        owners: vec![-1; SHARED],
        written: vec![false; SHARED],
        counts: [0; 8],
    };
    assert!(ops.len().is_multiple_of(14));
    let code: Vec<_> = ops
        .chunks_exact(14)
        .map(|b| Inst {
            op: b[0],
            dst: b[1] as usize,
            word: u32::from_le_bytes(b[2..6].try_into().expect("payload")),
            src: std::array::from_fn(|i| i16::from_le_bytes([b[6 + i * 2], b[7 + i * 2]])),
        })
        .collect();
    let mut warps = std::array::from_fn::<_, 8, _>(|_| Warp::new(&uniforms));
    let mut barriers = 0;
    loop {
        let mut arrivals = warps
            .iter_mut()
            .enumerate()
            .map(|(i, w)| w.advance(i, &code, &mut memory));
        let first = arrivals.next().expect("warp zero");
        assert!(arrivals.all(|pc| pc == first), "divergent CTA barrier");
        if first.is_none() {
            break;
        }
        barriers += 1;
        memory.owners.fill(-1);
        memory.written.fill(false);
    }
    assert!(
        memory.permissions.iter().all(|&b| b == 0),
        "incomplete transfers"
    );
    let steps = warps.each_ref().map(|w| w.steps);
    let repeats = warps.each_ref().map(|w| w.repeats);
    let n = if memory.counts[7] == 0 { 7 } else { 8 };
    println!(
        "[{:?}, {barriers}, {steps:?}, {repeats:?}]",
        &memory.counts[..n]
    );
}

#[cfg(test)]
mod tests {
    use super::{BASE, Inst, Memory, SHARED};

    fn tile() -> Memory {
        Memory {
            words: vec![0; SHARED + 256],
            stride: 1,
            initialized: vec![false; SHARED + 256],
            owners: vec![-1; SHARED],
            written: vec![false; SHARED],
            ..Memory::default()
        }
    }

    fn transfer(memory: &mut Memory, thread: usize, base: i16, word: u32, store: bool) -> u32 {
        let inst = Inst {
            op: if store { 0x45 } else { 5 },
            word: 0,
            src: [base, base + 1, 0, 0],
            dst: 1,
        };
        memory.access(thread, &inst, [0, (BASE >> 32) as u32, word, 42])
    }

    #[test]
    #[should_panic(expected = "private spill escaped thread")]
    fn reject_access_to_another_lanes_frame() {
        transfer(&mut tile(), 1, 8, SHARED as u32, true);
    }

    #[test]
    #[should_panic(expected = "uninitialized scratch")]
    fn reject_uninitialized_shared_data() {
        transfer(&mut tile(), 0, 4, 0, false);
    }

    #[test]
    #[should_panic(expected = "unfenced CTA access")]
    fn reject_cross_warp_read_before_barrier() {
        let mut mem = tile();
        transfer(&mut mem, 0, 10, 0, true);
        assert_eq!(transfer(&mut mem, 0, 4, 0, false), 42);
        transfer(&mut mem, 32, 4, 0, false);
    }

    #[test]
    #[should_panic(expected = "unfenced CTA access")]
    fn reject_overwrite_after_multiple_readers() {
        let mut mem = tile();
        transfer(&mut mem, 2, 10, 0, true);
        mem.owners.fill(-1);
        mem.written.fill(false);
        for lane in [0, 32] {
            assert_eq!(transfer(&mut mem, lane, 4, 0, false), 42);
        }
        transfer(&mut mem, 32, 4, 0, true);
    }

    #[test]
    #[should_panic(expected = "unexpected transfer")]
    fn reject_duplicate_output_store() {
        let mut mem = tile();
        mem.shared = 1;
        mem.words[0] = 42;
        mem.permissions = vec![2];
        transfer(&mut mem, 0, 4, 0, true);
        transfer(&mut mem, 0, 4, 0, true);
    }
}
