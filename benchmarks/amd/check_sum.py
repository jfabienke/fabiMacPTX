"""Build two AMD schedules, check their ABI and replay their KIR references."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

OUT = Path("target/amd-sum")
PLANS = [("gfx1100", 32, 32), ("gfx90a", 64, 32), ("gfx90a", 64, 64)]


def run(*cmd):
    return subprocess.check_output(cmd, text=True)


def reference(name, width):
    x = [0xffffffff if i % 32 == 0 else i for i in range(256)]
    y = [sum(x[i:i+width]) & 0xffffffff for i in range(0, len(x), width) for _ in range(width)]
    case = dict(grid=[2, 1, 1], block=[128, 1, 1], bufs=dict(x=dict(u32=x), y=dict(zeros=1024)),
                params=[dict(buf="x"), dict(buf="y")], check=dict(buf="y", u32=y))
    result = json.loads(run("target/release/fabimacptx", "wave64", OUT / f"{name}.kir",
                            "--case-json", json.dumps(case), "--g13", "--compare-g13", "--output-hex"))
    if not (result["ok"] and result["reference_exact"] and result["g13_checked"]
            and bytes.fromhex(result["wave64_output_hex"]) == struct.pack("<512I", *x, *y)):
        raise ValueError(f"{name} reference mismatch")
    return struct.pack("<256I", *x), struct.pack("<256I", *y)


def link(name, arch, physical, width, strategy):
    stem = f"{name}-{strategy}"
    image = OUT / f"{stem}.hsaco"
    run("ld.lld", "-shared", "--no-undefined", OUT / f"{stem}.o", "-o", image)
    info = run("llvm-readelf", "-hns", image)
    dis = run("llvm-objdump", "--disassemble-symbols=kir_main", image)
    (OUT / f"{stem}.asm").write_text(dis)

    def number(field):
        return int(re.search(rf"\.{field}:\s+(\d+)", info)[1])

    if not (re.search(r"Type:\s+DYN", info) and "EM_AMDGPU" in info
            and re.search(rf"amdhsa.target:.*-{arch}\b", info)
            and re.search(r"\.reqd_workgroup_size:\s+- 128\s+- 1\s+- 1\b", info)
            and number("wavefront_size") == physical and number("kernarg_segment_size") == 16
            and re.findall(r"\.offset:\s+(\d+)", info) == ["0", "8"]
            and len(re.findall(r"\.value_kind:\s+global_buffer", info)) == 2
            and "kir_main.kd" in info and "s_endpgm" in dis):
        raise ValueError(f"{stem} unexpected code object or argument contract")
    size = int(re.search(r"(\d+)\s+FUNC\s+GLOBAL\s+\w+\s+\d+\s+kir_main\b", info)[1])
    return image, dict(target=arch, physical=physical, logical=width, strategy=strategy,
                       kernel_bytes=size, sgprs=number("sgpr_count"), vgprs=number("vgpr_count"),
                       spills=number("sgpr_spill_count") + number("vgpr_spill_count"),
                       permutations=dis.count("ds_bpermute_b32"), lane_reads=dis.count("v_readlane_b32"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hip", choices=["gfx1100", "gfx90a"], help="execute on a matching ROCm GPU")
    args = parser.parse_args()
    clang = os.environ.get("KIR_CLANG") or shutil.which("clang")
    if not clang:
        raise SystemExit("set KIR_CLANG to a Clang with AMDGPU support")
    subprocess.run(["cargo", "run", "--offline", "--release", "-p", "kir-runtime",
                    "--example", "amd_sum", "--", OUT], env=dict(os.environ, KIR_CLANG=clang), check=True)
    records = []
    for arch, physical, width in PLANS:
        name = f"{arch}-{width}"
        x, y = reference(name, width)
        for strategy in ("readlane", "butterfly"):
            image, result = link(name, arch, physical, width, strategy)
            if args.hip == arch:
                from hip_sum import verify_and_time
                result["hip_p50_us"] = verify_and_time(image, x, y)
            records.append(result)
    print(json.dumps(dict(clang=run(clang, "--version").splitlines()[0],
                          block_x=128, groups=2, reference_plans=len(PLANS),
                          hardware_target=args.hip, objects=records), indent=2))


if __name__ == "__main__":
    main()
