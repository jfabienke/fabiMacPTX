#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""AMD04: Independent LLVM MC assembly & disassembly cross-check for crates/amd-isa.

Verifies every admitted form and boundary fixture emitted by `amd-isa --example emit_vectors`
against external `llvm-mc` for `gfx942` (CDNA3), `gfx950` (CDNA4) and `gfx1201` (RDNA4):
  1. Assemble `asm` with `llvm-mc -show-encoding` -> exact byte-for-byte match with `amd-isa`.
  2. Disassemble `amd-isa` bytes with `llvm-mc -disassemble` -> zero errors, re-assembles identically.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ENC_RE = re.compile(r"encoding:\s*\[([^\]]+)\]")


def parse_encoding(output: str) -> bytes:
    m = ENC_RE.search(output)
    if not m:
        raise ValueError(f"no encoding found in llvm-mc output:\n{output}")
    parts = [p.strip() for p in m.group(1).split(",") if p.strip()]
    return bytes(int(p, 16) for p in parts)


def run_llvm_mc(cpu: str, args: List[str], stdin_text: str) -> str:
    cmd = ["llvm-mc", "-triple=amdgcn-amd-amdhsa", f"-mcpu={cpu}", *args]
    res = subprocess.run(cmd, input=stdin_text, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"llvm-mc failed ({cpu}, {args}):\nstdin={stdin_text!r}\nstderr={res.stderr}")
    return res.stdout


def main() -> int:
    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", "/tmp/fabimacptx-target")

    # Emit all fixtures from our Rust codec.
    emitted = subprocess.run(
        ["cargo", "run", "--offline", "-q", "-p", "amd-isa", "--example", "emit_vectors"],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
    )
    if emitted.returncode != 0:
        print(emitted.stderr, file=sys.stderr)
        return 1

    fixtures: List[Dict[str, str]] = [
        json.loads(line) for line in emitted.stdout.splitlines() if line.strip()
    ]
    pos_by_cpu: Dict[str, List[Dict[str, str]]] = {}
    neg_by_cpu: Dict[str, List[Dict[str, str]]] = {}
    for row in fixtures:
        if row.get("kind") == "negative":
            neg_by_cpu.setdefault(row["arch"], []).append(row)
        else:
            pos_by_cpu.setdefault(row["arch"], []).append(row)

    total_checked = 0
    total_neg_checked = 0
    mismatches: List[Tuple[str, str, str, str]] = []

    for cpu, rows in sorted(pos_by_cpu.items()):
        # 1. Batch assemble all positive fixtures in one llvm-mc call for speed, verify 1-to-1.
        asm_lines = [r["asm"] for r in rows]
        mc_out = run_llvm_mc(cpu, ["-show-encoding"], "\n".join(asm_lines) + "\n")
        enc_lines = [ln for ln in mc_out.splitlines() if "encoding:" in ln]
        if len(enc_lines) != len(rows):
            raise RuntimeError(f"{cpu}: expected {len(rows)} encoded lines, got {len(enc_lines)}")

        for row, enc_ln in zip(rows, enc_lines):
            llvm_bytes = parse_encoding(enc_ln)
            rust_bytes = bytes.fromhex(row["hex"])
            total_checked += 1
            if llvm_bytes != rust_bytes:
                mismatches.append((cpu, row["asm"], rust_bytes.hex(), llvm_bytes.hex()))
                continue

            # 2. Disassemble our Rust bytes with llvm-mc -disassemble and re-assemble to confirm round-trip.
            byte_tokens = " ".join(f"0x{b:02x}" for b in rust_bytes) + "\n"
            dis_out = run_llvm_mc(cpu, ["-disassemble"], byte_tokens)
            dis_insts = [
                ln.strip()
                for ln in dis_out.splitlines()
                if ln.strip() and not ln.strip().startswith(".") and not ln.strip().startswith("//")
            ]
            if len(dis_insts) != 1:
                mismatches.append((cpu, row["asm"], rust_bytes.hex(), f"disasm_lines={dis_insts}"))
                continue
            re_out = run_llvm_mc(cpu, ["-show-encoding"], dis_insts[0] + "\n")
            re_bytes = parse_encoding(re_out)
            if re_bytes != rust_bytes:
                mismatches.append((cpu, f"re-asm({dis_insts[0]})", rust_bytes.hex(), re_bytes.hex()))

        print(f"AMD04 {cpu}: verified {len(rows)} positive fixtures (assemble + disassemble + re-assemble)")

    for cpu, rows in sorted(neg_by_cpu.items()):
        for row in rows:
            cmd = ["llvm-mc", "-triple=amdgcn-amd-amdhsa", f"-mcpu={cpu}", "-show-encoding"]
            res = subprocess.run(cmd, input=row["asm"] + "\n", text=True, capture_output=True)
            total_neg_checked += 1
            if res.returncode == 0:
                mismatches.append((cpu, f"NEG({row['asm']})", "rust=REJECT", "llvm=ACCEPT"))
        print(f"AMD04 {cpu}: verified {len(rows)} negative constant-bus fixtures (both Rust and LLVM MC reject)")

    if mismatches:
        print(f"FAIL: {len(mismatches)} mismatches:", file=sys.stderr)
        for cpu, asm, got, exp in mismatches:
            print(f"  [{cpu}] {asm}: rust={got} vs llvm={exp}", file=sys.stderr)
        return 1

    ver = subprocess.run(["llvm-mc", "--version"], text=True, capture_output=True, check=True).stdout.splitlines()[0].strip()
    print(
        f"OK: AMD04 passed {total_checked}/{total_checked} positive + "
        f"{total_neg_checked}/{total_neg_checked} negative fixtures with 0 mismatches ({ver})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
