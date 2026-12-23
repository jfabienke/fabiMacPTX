// SPDX-License-Identifier: MIT OR Apache-2.0
//! Local, versioned decisions. Object bytes are equality keys only.
//! The checksum detects accidental damage. Import only trusted benchmark data.
use super::{Profiles, Record, Workload};
use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;
use std::io::{self, Read, Write};
use std::path::Path;

const MAGIC: &[u8] = b"KIRAMD\0\x01";
const BUILD: &[u8] = env!("AMD_PROFILE_BUILD").as_bytes();
const MAX_BYTES: usize = 128 << 20;
const INVALID: &str = "invalid_profile";

fn checksum(bytes: &[u8]) -> [u8; 8] {
    let mut h = DefaultHasher::new();
    h.write(bytes);
    h.finish().to_le_bytes()
}

fn put(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn number(&mut self) -> Result<u64, &'static str> {
        let (bytes, rest) = self.0.split_first_chunk().ok_or(INVALID)?;
        self.0 = rest;
        Ok(u64::from_le_bytes(*bytes))
    }
    fn bytes(&mut self) -> Result<&'a [u8], &'static str> {
        let len = usize::try_from(self.number()?).map_err(|_| INVALID)?;
        self.0.split_off(..len).ok_or(INVALID)
    }
    fn text(&mut self) -> Result<String, &'static str> {
        let text = std::str::from_utf8(self.bytes()?).map_err(|_| INVALID)?;
        if text.is_empty() {
            return Err(INVALID);
        }
        Ok(text.to_owned())
    }
    fn workload(&mut self) -> Result<Workload, &'static str> {
        let device_stack = self.text()?;
        let objective = self.text()?;
        let domain = self.text()?;
        let n = self.number()?;
        if !(2..=3).contains(&n)
            || !matches!(objective.as_str(), "resident" | "dispatch" | "end_to_end")
        {
            return Err(INVALID);
        }
        let mut objects = Vec::new();
        for _ in 0..n {
            let stages = self.number()?;
            if !(1..=64).contains(&stages) {
                return Err(INVALID);
            }
            let mut chain = Vec::new();
            for _ in 0..stages {
                let bytes = self.bytes()?;
                if bytes.is_empty() {
                    return Err(INVALID);
                }
                chain.push(bytes.to_vec());
            }
            if objects.contains(&chain) {
                return Err(INVALID);
            }
            objects.push(chain);
        }
        Ok(Workload {
            device_stack,
            objective,
            domain,
            objects,
        })
    }
}

impl Profiles {
    fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = [MAGIC, BUILD].concat();
        for (key, record) in &self.0 {
            for s in [&key.device_stack, &key.objective, &key.domain] {
                put(&mut out, s.as_bytes());
            }
            out.extend_from_slice(&(key.objects.len() as u64).to_le_bytes());
            for chain in &key.objects {
                if chain.len() > 64 {
                    return Err(INVALID);
                }
                out.extend_from_slice(&(chain.len() as u64).to_le_bytes());
                for bytes in chain {
                    put(&mut out, bytes);
                }
            }
            let choice = if record.retired {
                u64::MAX
            } else {
                record.choice as u64
            };
            out.extend_from_slice(&choice.to_le_bytes());
            out.extend_from_slice(&record.saving_ns.to_le_bytes());
            if out.len() > MAX_BYTES - 8 {
                return Err("profile_too_large");
            }
        }
        out.extend_from_slice(&checksum(&out));
        Ok(out)
    }

    fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        let (body, check) = bytes.split_last_chunk::<8>().ok_or(INVALID)?;
        let versioned = body.strip_prefix(MAGIC).ok_or(INVALID)?;
        let mut data = Reader(versioned.strip_prefix(BUILD).ok_or("compiler_changed")?);
        if checksum(body) != *check {
            return Err(INVALID);
        }
        let mut profiles = Self::default();
        while !data.0.is_empty() {
            let key = data.workload()?;
            let index = data.number()?;
            let saving_ns = data.number()?;
            let retired = index == u64::MAX;
            let choice = if retired {
                0
            } else {
                usize::try_from(index).map_err(|_| INVALID)?
            };
            if choice >= key.objects.len() || (choice == 0) != (saving_ns == 0) {
                return Err(INVALID);
            }
            if profiles
                .0
                .insert(
                    key,
                    Record {
                        choice,
                        saving_ns,
                        retired,
                    },
                )
                .is_some()
            {
                return Err("duplicate_profile");
            }
        }
        Ok(profiles)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, &'static str> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .map_err(|_| "profile_unavailable")?
            .take(MAX_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| INVALID)?;
        if bytes.len() > MAX_BYTES {
            return Err("profile_too_large");
        }
        Self::decode(&bytes)
    }

    /// Publish a complete snapshot with a same-directory atomic rename.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let bytes = self.encode().map_err(io::Error::other)?;
        let path = path.as_ref();
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".{}.tmp", std::process::id()));
        let tmp = Path::new(&name);
        let mut file = std::fs::File::create_new(tmp)?;
        let result = (|| {
            file.write_all(&bytes)?;
            file.sync_all()?;
            std::fs::rename(tmp, path)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(tmp);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::{BUILD, MAGIC, Profiles, checksum};
    use crate::compose::{Budget, Sweep, Workload};

    fn sample() -> Sweep {
        Sweep {
            run_id: "train".into(),
            input_id: "a".into(),
            workload: Workload {
                device_stack: "gfx950/driver-a".into(),
                domain: "test".into(),
                objective: "resident".into(),
                objects: vec![vec![vec![1], vec![2]], vec![vec![3]]],
            },
            medians: vec![[120, 110], [90, 100]],
            outputs_ok: true,
            inputs_ok: true,
            guards_ok: true,
        }
    }

    #[test]
    fn exact_keys_cost_and_quarantine_survive_restart() -> Result<(), &'static str> {
        let train = sample();
        let confirm = Sweep {
            run_id: "confirm".into(),
            input_id: "b".into(),
            medians: vec![[111, 110], [105, 100]],
            ..train.clone()
        };
        let mut p = Profiles::default();
        p.record(train.clone(), confirm.clone())?;
        let mut loaded = Profiles::decode(&p.encode()?)?;
        let key = &train.workload;
        let budget = |n| {
            Some(Budget {
                extra_setup_ns: 13,
                expected_launches: n,
            })
        };
        let d = loaded.decide(key, budget(2));
        assert_eq!(
            (d.choice, d.saving_ns, d.break_even_launches),
            (0, 6, Some(3))
        );
        assert_eq!(loaded.decide(key, budget(3)).choice, 1);
        assert_eq!(
            loaded
                .decide(
                    key,
                    Some(Budget {
                        extra_setup_ns: u64::MAX,
                        expected_launches: u64::MAX
                    })
                )
                .choice,
            1
        );
        for i in 0..5 {
            let mut k = key.clone();
            match i {
                0 => k.objects[0].reverse(),
                1 => k.objects[1][0][0] = 42,
                2 => k.device_stack.push('b'),
                3 => k.domain.push('b'),
                _ => k.objective = "dispatch".into(),
            }
            assert_eq!(loaded.lookup(&k), 0);
        }
        let mut failed = confirm.clone();
        failed.guards_ok = false;
        loaded.recheck(train.clone(), failed)?;
        let mut retired = Profiles::decode(&loaded.encode()?)?;
        retired.recheck(train, confirm.clone())?;
        assert_eq!(retired.decide(&confirm.workload, None).reason, "retired");
        Ok(())
    }

    #[test]
    fn reject_corrupt_truncated_stale_and_duplicate_snapshots() -> Result<(), &'static str> {
        let a = sample();
        let b = Sweep {
            run_id: "t2".into(),
            input_id: "two".into(),
            ..a.clone()
        };
        let mut p = Profiles::default();
        p.record(a, b)?;
        let mut bytes = p.encode()?;
        for end in 0..bytes.len() {
            assert!(Profiles::decode(&bytes[..end]).is_err());
        }
        let offset = MAGIC.len() + BUILD.len();
        bytes[offset] ^= 1;
        assert!(Profiles::decode(&bytes).is_err());
        bytes[offset] ^= 1;
        bytes[MAGIC.len()] ^= 1;
        assert_eq!(Profiles::decode(&bytes).err(), Some("compiler_changed"));
        bytes[MAGIC.len()] ^= 1;
        bytes.truncate(bytes.len() - 8);
        bytes.extend_from_within(offset..);
        bytes.extend_from_slice(&checksum(&bytes));
        assert_eq!(Profiles::decode(&bytes).err(), Some("duplicate_profile"));
        Ok(())
    }
}
