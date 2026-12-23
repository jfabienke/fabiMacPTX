#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Repeatable LLVM 23.1.5 HSACO V5 descriptor & disassembly cross-check for `crates/amd-codegen`.

Emits six objects each for `gfx942` and `gfx950` via `amd-codegen --example dump_hsaco`, assembles an
independent `llvm-mc` control kernel descriptor with matching architectural SGPRs, VGPRs,
`accum_offset`, ABI inputs, and FP mode for each kernel, and verifies exact equality of:
  - Complete `COMPUTE_PGM_RSRC1` (VGPR/SGPR granules AND IEEE/denorm/DX10_CLAMP mode bits)
  - Complete `COMPUTE_PGM_RSRC2` (USER_SGPR_COUNT, WORKGROUP_ID_X, zero unmodeled bits)
  - Complete `COMPUTE_PGM_RSRC3` (`ACCUM_OFFSET` and zero unmodeled bits)
  - Complete `kernel_code_properties`
  - ELF `e_flags` (`0xd4c` for gfx942, `0xd4f` for gfx950) and `amdhsa.target`
  - Target-specific disassembly including the CDNA Table 11 `s_nop 0` in native64 butterfly.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

LINE_RE = re.compile(
    r"(\S+\.hsaco):.*arch_sgprs=(\d+), meta_sgprs=(\d+), arch_vgprs=(\d+), "
    r"rsrc1=(0x[0-9a-f]+) \(alloc_bits=(0x[0-9a-f]+)\), rsrc2=(0x[0-9a-f]+), rsrc3=(0x[0-9a-f]+)"
)


def parse_rodata_bytes(readelf_out: str) -> bytes:
    raw = bytearray()
    in_rodata = False
    for line in readelf_out.splitlines():
        if "Hex dump of section '.rodata'" in line:
            in_rodata = True
            continue
        if in_rodata:
            s = line.strip()
            if not s:
                continue
            if not s.startswith("0x"):
                break
            for tok in s.split()[1:5]:
                if len(tok) == 8 and all(c in "0123456789abcdefABCDEF" for c in tok):
                    raw.extend(bytes.fromhex(tok))
    if len(raw) < 64:
        raise RuntimeError(f"expected >= 64 bytes in .rodata, got {len(raw)}")
    return bytes(raw[:64])


def check_target(cpu: str) -> int:
    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", "/tmp/fabimacptx-target")

    with tempfile.TemporaryDirectory(prefix="amd-hsaco-llvm-") as td:
        tdp = Path(td)
        dump = subprocess.run(
            ["cargo", "run", "--offline", "-q", "-p", "amd-codegen", "--example", "dump_hsaco", "--", str(tdp), "--target", cpu],
            cwd=repo,
            env=env,
            text=True,
            capture_output=True,
        )
        if dump.returncode != 0:
            print(dump.stderr, file=sys.stderr)
            return 1

        checked = 0
        for line in dump.stdout.splitlines():
            m = LINE_RE.search(line)
            if not m:
                continue
            fname, arch_s_str, meta_s_str, arch_v_str, r1_hex, _alloc_hex, r2_hex, r3_hex = m.groups()
            arch_s = int(arch_s_str)
            meta_s = int(meta_s_str)
            arch_v = int(arch_v_str)
            is_exit = fname.startswith("exit_")
            acc_regs = max(4, ((arch_v + 3) // 4) * 4)

            ctrl_asm = f""".amdgcn_target "amdgcn-amd-amdhsa-unknown-{cpu}:sramecc+"
.text
.globl kir_main
.p2align 8
.type kir_main,@function
kir_main:
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel kir_main
  .amdhsa_next_free_vgpr {arch_v}
  .amdhsa_next_free_sgpr {arch_s}
  .amdhsa_reserve_vcc 1
  .amdhsa_accum_offset {acc_regs}
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_dx10_clamp 1
  .amdhsa_ieee_mode 1
  .amdhsa_user_sgpr_kernarg_segment_ptr {0 if is_exit else 1}
  .amdhsa_system_sgpr_workgroup_id_x {0 if is_exit else 1}
.end_amdhsa_kernel
"""
            ctrl_s = tdp / f"{fname}.ctrl.s"
            ctrl_o = tdp / f"{fname}.ctrl.o"
            ctrl_s.write_text(ctrl_asm, encoding="utf-8")
            mc = subprocess.run(
                [
                    "llvm-mc",
                    "-triple=amdgcn-amd-amdhsa",
                    f"-mcpu={cpu}",
                    "-mattr=+sramecc",
                    "-filetype=obj",
                    "-o",
                    str(ctrl_o),
                    str(ctrl_s),
                ],
                text=True,
                capture_output=True,
            )
            if mc.returncode != 0:
                print(f"llvm-mc control failed for {fname}:\n{mc.stderr}", file=sys.stderr)
                return 1

            ctrl_rd = subprocess.run(
                ["llvm-readelf", "-h", "-x", ".rodata", str(ctrl_o)],
                text=True,
                capture_output=True,
                check=True,
            ).stdout
            ctrl_kd = parse_rodata_bytes(ctrl_rd)
            ctrl_r3 = int.from_bytes(ctrl_kd[44:48], "little")
            ctrl_r1 = int.from_bytes(ctrl_kd[48:52], "little")
            ctrl_r2 = int.from_bytes(ctrl_kd[52:56], "little")
            ctrl_props = int.from_bytes(ctrl_kd[56:58], "little")

            hsaco = tdp / fname
            our_rd = subprocess.run(
                ["llvm-readelf", "-h", "-n", "-x", ".rodata", str(hsaco)],
                text=True,
                capture_output=True,
                check=True,
            ).stdout
            our_kd = parse_rodata_bytes(our_rd)
            our_r3 = int.from_bytes(our_kd[44:48], "little")
            our_r1 = int.from_bytes(our_kd[48:52], "little")
            our_r2 = int.from_bytes(our_kd[52:56], "little")
            our_props = int.from_bytes(our_kd[56:58], "little")

            if (our_r1, our_r2, our_r3, our_props) != (ctrl_r1, ctrl_r2, ctrl_r3, ctrl_props):
                print(
                    f"FAIL {fname}: descriptor mismatch:\n"
                    f"  rust: rsrc1={our_r1:#010x} rsrc2={our_r2:#010x} rsrc3={our_r3:#010x} props={our_props:#06x}\n"
                    f"  llvm: rsrc1={ctrl_r1:#010x} rsrc2={ctrl_r2:#010x} rsrc3={ctrl_r3:#010x} props={ctrl_props:#06x}",
                    file=sys.stderr,
                )
                return 1

            if (our_r1, our_r2, our_r3) != (int(r1_hex, 16), int(r2_hex, 16), int(r3_hex, 16)):
                print(f"FAIL {fname}: dump_hsaco report disagreed with .rodata bytes", file=sys.stderr)
                return 1

            our_flags = next(ln.strip() for ln in our_rd.splitlines() if "Flags:" in ln)
            ctrl_flags = next(ln.strip() for ln in ctrl_rd.splitlines() if "Flags:" in ln)
            our_tgt = next(ln.strip() for ln in our_rd.splitlines() if "amdhsa.target:" in ln)
            if our_flags != ctrl_flags:
                print(f"FAIL {fname}: ELF flags mismatch: {our_flags!r} vs {ctrl_flags!r}", file=sys.stderr)
                return 1
            if f"amdgcn-amd-amdhsa-unknown-{cpu}:sramecc+" not in our_tgt:
                print(f"FAIL {fname}: unexpected amdhsa.target: {our_tgt!r}", file=sys.stderr)
                return 1

            dis = subprocess.run(
                ["llvm-objdump", "-d", f"--mcpu={cpu}", str(hsaco)],
                text=True,
                capture_output=True,
                check=True,
            ).stdout
            if fname == f"sum_n64_butterfly_{cpu}.hsaco":
                i_add = dis.rindex("v_add_u32_e32 v3, v6, v3")
                i_nop = dis.index("s_nop 0", i_add)
                i_rl = dis.index("v_readlane_b32 s10, v3, 0", i_nop)
                if not (i_add < i_nop < i_rl):
                    print(f"FAIL {fname}: missing s_nop 0 before v_readlane_b32", file=sys.stderr)
                    return 1

            checked += 1
            print(
                f"  [EXACT] {fname:32s} s={arch_s:2d}->{meta_s:2d} v={arch_v} "
                f"RSRC1={our_r1:#010x} RSRC2={our_r2:#010x} RSRC3={our_r3:#010x} props={our_props:#06x}"
            )

        if checked != 6:
            print(f"FAIL: expected 6 HSACOs, checked {checked}", file=sys.stderr)
            return 1

    ver = subprocess.run(["llvm-mc", "--version"], text=True, capture_output=True, check=True).stdout.splitlines()[0].strip()
    print(
        f"OK: {checked}/{checked} HSACO kernel descriptors (RSRC1/2/3, properties), ELF e_flags, "
        f"and amdhsa.target match independent LLVM controls ({ver})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(check_target("gfx942") or check_target("gfx950"))
