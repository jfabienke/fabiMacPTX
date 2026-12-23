#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Change the staged GEMM arguments independently of the pinned coverage run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import subprocess

import corpus
import tensor_gemm


def variation(entry):
    kind = tensor_gemm.ENTRIES[entry]
    n, _, tile = tensor_gemm.shape(kind)
    case = tensor_gemm.case(entry)
    # Relocate the inputs and change both the grid stride and coefficients.
    case["logical_grid_x"] += 1
    case["bufs"]["AApadding"] = {"zeros": 512}
    case["bufs"]["a"] = {"zeros": 4 * len(case["bufs"]["a"]["u32"])}
    scalar = next(iter(case["params"][-1]))
    wide = scalar == "u64"
    case["params"][-2:] = [
        {scalar: int.from_bytes(struct.pack("<d", v), "little") if wide else v}
        for v in (4, 8)
    ]
    # A = 0 leaves exactly 8C on the output tile. Padding stays zero.
    expected = []
    for row in range(tile):
        if wide:
            expected.extend(tensor_gemm.words(kind, [8] * tile))
        else:
            expected.extend(8 * (1 + row * n + col) for col in range(tile))
        expected.extend([0] * ((n - tile) * (2 if wide else 1)))
    case["check"]["u32" if wide else scalar] = expected
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--target", choices=corpus.TARGETS, default="gfx942")
    parser.add_argument("--cli", type=Path, default=corpus.ROOT / "target/release/fabimacptx")
    parser.add_argument("--results", type=Path, default=corpus.ROOT / "target/amd-general.jsonl")
    args = parser.parse_args()
    with args.results.open() as stream:
        rows = [r for r in map(json.loads, stream) if r["target"] == args.target and r["passed"]]
    panels = {r["key"].split(":", 1)[1]: r for r in rows
              if r["key"].split(":", 1)[1] in tensor_gemm.ENTRIES}
    if panels.keys() != tensor_gemm.ENTRIES.keys():
        raise ValueError("run the full general coverage measurement first")

    def check(entry):
        row = panels[entry]
        path = args.directory / row["key"].split(":", 1)[0]
        cmd = [args.cli, "amd", "eval", path, "--entry", entry, "--target", args.target,
               "--case", "-", "--reusable"]
        result = subprocess.run(cmd, input=json.dumps(variation(entry)), text=True,
                                capture_output=True, timeout=600)
        if result.returncode:
            raise ValueError((entry, result.stderr))
        out = json.loads(result.stdout)
        if not out["ok"] or out["hsaco_fnv1a64"] != row["hsaco_fnv1a64"]:
            raise ValueError((entry, "changed HSACO or incorrect output"))
        return entry

    with ThreadPoolExecutor(max_workers=4) as pool:
        for name in pool.map(check, panels):
            print(args.target, name, "pass", flush=True)


if __name__ == "__main__":
    main()
