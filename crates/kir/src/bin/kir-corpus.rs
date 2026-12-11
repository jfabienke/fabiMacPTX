//! Measures complete KIR lowering over entries in local PTX corpora.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kir::ir::Op;
use kir::ptx::{Entry, Instruction, Item, LowerError, lower_entry, text_entries};

const COMBINED_TIER_1: &[&str] = &[
    "mov", "cvt", "add", "fma", "ld", "mul", "and", "shr", "shl", "setp", "st", "shfl", "bra",
    "or", "mad", "selp", "sub", "mma", "max",
];
const SAMPLES_TIER_1: &[&str] = &[
    "mov", "add", "wmma", "ld", "setp", "bra", "st", "mul", "cvt", "selp", "shl", "and", "fma",
    "sub", "shr", "shfl", "bar", "cvta", "cp", "or", "not",
];

#[derive(Default)]
struct Coverage {
    total: usize,
    lowered: usize,
    first: BTreeMap<String, usize>,
    other: BTreeMap<String, usize>,
    opaque_entries: usize,
    texture_entries: usize,
    textures: BTreeMap<String, usize>,
}

impl Coverage {
    fn record(&mut self, result: &Result<BTreeSet<String>, (Option<String>, String)>) {
        self.total += 1;
        match result {
            Ok(opaque) => {
                self.lowered += 1;
                self.opaque_entries += usize::from(!opaque.is_empty());
                let mut textures = opaque
                    .iter()
                    .filter(|opcode| opcode.starts_with("tex."))
                    .peekable();
                self.texture_entries += usize::from(textures.peek().is_some());
                for opcode in textures {
                    *self.textures.entry(opcode.clone()).or_default() += 1;
                }
            }
            Err((Some(opcode), _)) => *self.first.entry(opcode.clone()).or_default() += 1,
            Err((None, reason)) => *self.other.entry(reason.clone()).or_default() += 1,
        }
    }

    fn print(&self, name: &str) {
        println!("{name}: {}/{} completely lowered", self.lowered, self.total);
        if self.opaque_entries != 0 {
            println!(
                "  {} lowered entries contain opaque instructions",
                self.opaque_entries
            );
        }
        let mut counts: Vec<_> = self.first.iter().collect();
        counts.sort_by(|(a, ac), (b, bc)| bc.cmp(ac).then(a.cmp(b)));
        for (opcode, count) in counts {
            println!("  {count:>4} {opcode}");
        }
        for (reason, count) in &self.other {
            println!("  {count:>4} [non-opcode] {reason}");
        }
        if self.texture_entries != 0 {
            println!(
                "  {} lowered entries contain opaque texture instructions",
                self.texture_entries
            );
        }
        for (opcode, count) in &self.textures {
            println!("  {count:>4} [opaque texture] {opcode}");
        }
    }
}

fn within(entry: &Entry, tier: &[&str]) -> bool {
    entry.body.iter().all(|item| match item {
        Item::Label(_) => true,
        Item::Inst(Instruction { opcode, .. }) | Item::Rejected { opcode, .. } => {
            let base = opcode.split('.').next().unwrap_or_default();
            base == "ret" || tier.contains(&base)
        }
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut dirs = Vec::new();
    let mut verbose = false;
    for arg in std::env::args_os().skip(1) {
        if arg == "--verbose" {
            verbose = true;
        } else if arg == "--text" {
            // Text adapter is always used.
        } else {
            dirs.push(PathBuf::from(arg));
        }
    }
    if dirs.is_empty() {
        return Err("usage: kir-corpus [--verbose] PTX_DIRECTORY...".into());
    }
    for dir in dirs {
        scan(&dir, verbose)?;
    }
    Ok(())
}

fn entries(source: &str) -> Result<Vec<Result<Entry, LowerError>>, String> {
    Ok(text_entries(source)
        .map_err(|why| why.to_string())?
        .iter()
        .map(|text| {
            text.parse().map_err(|reason| LowerError {
                entry: text.name.to_owned(),
                opcode: None,
                reason,
            })
        })
        .collect())
}

fn scan(dir: &Path, verbose: bool) -> Result<(), Box<dyn std::error::Error>> {
    println!("{} (text)", dir.display());
    let mut files = fs::read_dir(dir)?
        .map(|item| item.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    files.retain(|file| file.extension().is_some_and(|ext| ext == "ptx"));
    files.sort();
    let mut total = Coverage::default();
    let mut combined = Coverage::default();
    let mut samples = Coverage::default();
    let mut module_failures = 0;
    let mut uncensused_modules = 0;
    for file in &files {
        let source = fs::read_to_string(file)?;
        let entries = match entries(&source) {
            Ok(entries) => entries,
            Err(err) => {
                if verbose {
                    eprintln!("{}: {err}", file.display());
                }
                module_failures += 1;
                // The text adapter supplies the denominator only for a rejected AST module.
                // No entry from this module is counted as successfully lowered.
                match text_entries(&source) {
                    Ok(entries) => {
                        for _ in entries {
                            total.record(&Err((None, "module rejected by input adapter".into())));
                        }
                    }
                    Err(_) => uncensused_modules += 1,
                }
                continue;
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(why) => {
                    if verbose {
                        eprintln!("{} {why}", file.display());
                    }
                    total.record(&Err((why.opcode, "entry rejected by input adapter".into())));
                    continue;
                }
            };
            let result = lower_entry(&entry)
                .map(|kernel| {
                    kernel
                        .blocks
                        .into_iter()
                        .flat_map(|block| block.insts)
                        .filter_map(|inst| match inst.op {
                            Op::Opaque { opcode, .. } | Op::OpaqueTexture(opcode) => Some(opcode),
                            _ => None,
                        })
                        .collect()
                })
                .map_err(|why| (why.opcode, why.reason.0));
            let in_combined = within(&entry, COMBINED_TIER_1);
            let in_samples = within(&entry, SAMPLES_TIER_1);
            if verbose {
                match &result {
                    Ok(_) if in_combined || in_samples => {
                        println!("tier-1 {} {}", file.display(), entry.name)
                    }
                    Err((opcode, reason)) => eprintln!(
                        "{} {} {}: {reason}",
                        file.display(),
                        entry.name,
                        opcode.as_deref().unwrap_or("-")
                    ),
                    _ => {}
                }
            }
            total.record(&result);
            if in_combined {
                combined.record(&result);
            }
            if in_samples {
                samples.record(&result);
            }
        }
    }
    println!(
        "{} files, {module_failures} module scan failures, {uncensused_modules} uncensused",
        files.len()
    );
    total.print("all entries");
    combined.print("combined FS5 tier 1 (+ ret)");
    samples.print("CUDA samples FS5 tier 1 (+ ret)");
    Ok(())
}
