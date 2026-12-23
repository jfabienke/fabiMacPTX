//! Reuse SHA-256 compression of the exact common prefix of two arenas.
//! This never changes the digests used by the launch pins.
use std::sync::Arc;

const STRIDE: usize = 64 * 1024;

// CommonCrypto/CommonDigest.h defines CC_SHA256_CTX as three arrays of
// CC_LONG (uint32_t). It holds no pointers. Copy only at block boundaries.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct State {
    count: [u32; 2],
    hash: [u32; 8],
    buffer: [u32; 16],
}

unsafe extern "C" {
    fn CC_SHA256_Init(state: *mut State) -> i32;
    fn CC_SHA256_Update(state: *mut State, bytes: *const u8, len: u32) -> i32;
    fn CC_SHA256_Final(digest: *mut u8, state: *mut State) -> i32;
}

impl State {
    fn new() -> Result<Self, String> {
        let mut state = Self::default();
        // SAFETY: The writable state has the SDK's complete size and alignment.
        if unsafe { CC_SHA256_Init(&mut state) } != 1 {
            return Err("SHA-256 initialization failed".into());
        }
        Ok(state)
    }

    fn extend(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        let len = bytes
            .len()
            .try_into()
            .map_err(|_| "oversized digest input")?;
        // SAFETY: The initialized state and the len readable bytes are disjoint.
        if unsafe { CC_SHA256_Update(self, bytes.as_ptr(), len) } != 1 {
            return Err("SHA-256 update failed".into());
        }
        Ok(())
    }

    fn finish(mut self) -> Result<[u8; 32], String> {
        let mut digest = [0; 32];
        // SAFETY: The initialized state is consumed and the output has 32 bytes.
        if unsafe { CC_SHA256_Final(digest.as_mut_ptr(), &mut self) } != 1 {
            return Err("SHA-256 finalization failed".into());
        }
        Ok(digest)
    }
}

pub(super) struct InputDigest {
    pub input: Arc<[u8]>,
    checkpoints: Vec<State>,
    pub hash: [u8; 32],
}

impl InputDigest {
    // Both readers see the same immutable slice for the entire scoped call.
    // Compilation stays on the client thread and keeps its own timer.
    #[cfg(feature = "live-iogpu")]
    pub fn capture<T>(
        input: &[u8],
        compile: impl FnOnce() -> Result<T, String>,
    ) -> Result<(Self, T), String> {
        if input.len() < 512 * 1024 {
            let result = compile()?;
            return Ok((Self::new(input)?, result));
        }
        std::thread::scope(|scope| {
            let hashing = std::thread::Builder::new()
                .name("kir-input".into())
                .spawn_scoped(scope, || Self::hash_input(input));
            let result = compile()?;
            let owned = Arc::from(input);
            let (hash, checkpoints) = match hashing {
                Ok(thread) => thread.join().map_err(|_| "input hash worker failed")??,
                Err(_) => Self::hash_input(input)?,
            };
            Ok((
                Self {
                    input: owned,
                    hash,
                    checkpoints,
                },
                result,
            ))
        })
    }

    fn new(input: &[u8]) -> Result<Self, String> {
        let (hash, checkpoints) = Self::hash_input(input)?;
        Ok(Self {
            input: input.into(),
            checkpoints,
            hash,
        })
    }

    fn hash_input(input: &[u8]) -> Result<([u8; 32], Vec<State>), String> {
        let mut checkpoints = Vec::with_capacity(input.len() / STRIDE);
        let hash = if input.len() < STRIDE {
            super::sha256(input)?
        } else {
            let mut state = State::new()?;
            let (chunks, tail) = input.as_chunks::<STRIDE>();
            for chunk in chunks {
                state.extend(chunk)?;
                checkpoints.push(state);
            }
            state.extend(tail)?;
            state.finish()?
        };
        Ok((hash, checkpoints))
    }

    // The resident worker compared the separately mapped prefix in full.
    // Resume at the last complete block and hash any gap plus the actual tail.
    pub fn verified_tail_hash(&self, prefix: usize, tail: &[u8]) -> Result<[u8; 32], String> {
        if prefix == 0 {
            return self.output_hash(tail);
        }
        if self.input.len().checked_sub(prefix) != Some(tail.len()) {
            return Err("readback partition length differs from input".into());
        }
        let blocks = prefix / STRIDE;
        let mut state = if blocks == 0 {
            State::new()?
        } else {
            self.checkpoints[blocks - 1]
        };
        state.extend(&self.input[blocks * STRIDE..prefix])?;
        state.extend(tail)?;
        state.finish()
    }

    pub fn output_hash(&self, output: &[u8]) -> Result<[u8; 32], String> {
        let input = &self.input;
        if output.len() != input.len() {
            return Err("readback length differs from input".into());
        }
        // Independently compare every byte covered by a reused state. No
        // assumption about kernel writes, binding order or changed runs.
        let matched = input
            .as_chunks::<STRIDE>()
            .0
            .iter()
            .zip(output.as_chunks::<STRIDE>().0)
            .take_while(|(a, b)| a == b)
            .count();
        if matched == 0 {
            return super::sha256(output);
        }
        let mut state = self.checkpoints[matched - 1];
        state.extend(&output[matched * STRIDE..])?;
        state.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::super::sha256;
    use super::{InputDigest, STRIDE};

    #[cfg(feature = "live-iogpu")]
    #[test]
    fn parallel_capture_keeps_the_qualified_input_and_propagates_compile_errors() {
        let mut bytes = vec![33; 512 * 1024 + 8];
        let (saved, value) = InputDigest::capture(&bytes, || Ok(7)).expect("capture");
        assert_eq!(value, 7);
        assert_eq!(Ok(saved.hash), sha256(&bytes));
        bytes[7 * STRIDE + 5] ^= 0x80;
        assert_eq!(saved.input[7 * STRIDE + 5], 33);
        assert_eq!(saved.output_hash(&bytes), sha256(&bytes));
        let failed = InputDigest::capture::<()>(&bytes, || Err("compile failed".into()));
        assert_eq!(failed.err().as_deref(), Some("compile failed"));
    }

    #[test]
    fn resumed_digests_match_one_shot_at_block_and_checkpoint_boundaries() {
        for len in [0, 1, STRIDE - 1, STRIDE, 2 * STRIDE, 3 * STRIDE + 57] {
            let mut bytes: Vec<_> = (0..len).map(|i| (i % 251) as u8).collect();
            let saved = InputDigest::new(&bytes).expect("hash input");
            assert_eq!(Ok(saved.hash), sha256(&bytes));
            assert_eq!(saved.output_hash(&bytes), Ok(saved.hash));
            for i in [
                0,
                63,
                64,
                STRIDE - 1,
                STRIDE,
                STRIDE + 1,
                2 * STRIDE - 1,
                2 * STRIDE,
                len.saturating_sub(1),
            ] {
                if i < len {
                    bytes[i] ^= 0x80;
                    assert_eq!(saved.output_hash(&bytes), sha256(&bytes));
                    assert_eq!(saved.verified_tail_hash(i, &bytes[i..]), sha256(&bytes));
                    assert!(saved.verified_tail_hash(i, &bytes[i + 1..]).is_err());
                    bytes[i] ^= 0x80;
                }
            }
            bytes.push(0);
            assert!(saved.output_hash(&bytes).is_err());
        }
    }
}
