# SPDX-License-Identifier: MIT OR Apache-2.0
"""Geometry, work accounting and independent input sets for the C3–C5 programs."""
import struct

import fp64
import matrix


def expected():
    for n in (65536, 16777216):
        for count in (2, 4):
            for mode in ("separate", "wide", "packed"):
                separate = mode == "separate"
                yield dict(name=f"graph{count}_{n}_{mode}", group=f"graph{count}_{n}",
                           variant=mode, n=n, launches=count if separate else 1,
                           block=128, grid=n//(128 if separate else 512),
                           input=n, output=n, unit_bytes=4, flops=2*n*count, logical_bytes=12*n)
        for width in (32, 64):
            for mode in ("butterfly", "dpp", "register"):
                yield dict(name=f"sum{width}_{n}_{mode}", group=f"sum{width}_{n}",
                           variant=mode, n=n, launches=1, block=256, grid=n//256,
                           input=n, output=n, unit_bytes=4, metric="elements",
                           elements=n, logical_bytes=8*n)
    for n in (512, 1024, 2048):
        for kind in ("f16", "bf16"):
            for layout in ("k8", "row"):
                for mode in ("base", "pipe2", "pipe4"):
                    yield dict(name=f"gemm_{n}_{layout}_{mode}_{kind}",
                               group=f"gemm_{n}_{layout}_{kind}", variant=mode,
                               n=n, launches=1, block=256,
                               grid=(n//(128 if mode == "pipe4" else 64))**2,
                               input=4*n*n, output=4*n*n, unit_bytes=1,
                               flops=2*n**3, logical_bytes=8*n*n)


def validate(rows):
    by_name = {r["name"]: r for r in rows}
    cases = list(expected())
    if len(by_name) != len(rows) or len(rows) != len(cases):
        raise ValueError("incomplete structured suite")
    for case in cases:
        row = by_name[case["name"]]
        for field in ("grid", "block", "launches"):
            if case[field] != row[field]:
                raise ValueError((case["name"], field, row[field]))
    return cases


def buffers(case, holdout):
    name, n = case["name"], case["n"]
    if name.startswith("gemm"):
        layout = 8 if "_k8_" in name else 1
        data, ref = matrix.packed(n, name.split("_")[-1], holdout, layout)
        return data, b"\x5a"*len(ref), lambda _: ref, 2*n**3
    if name.startswith("sum"):
        width = int(name[3:].split("_")[0])
        x = [((j*j ^ (j*123456789)) + (71 if holdout else 0)) & 0xffffffff for j in range(4096)]
        totals = []
        for i in range(0, len(x), width):
            totals.extend([sum(x[i:i+width]) & 0xffffffff]*width)
        data = struct.pack("<4096I", *x)*(n//4096)
        ref = struct.pack("<4096I", *totals)*(n//4096)
        return data, b"\x5a"*(4*n), lambda _: ref, n
    # y <- x*y+x. For x=-1 the recurrence repeats after two stages.
    count = int(name[5:].split("_")[0])
    x = [-1 if (i + int(holdout)) % 3 == 0 else 1 for i in range(256)]
    y = [2*i - (77 if holdout else 255) for i in range(256)]

    def repeat(v):
        return struct.pack("<256f", *v)*(n//256)

    def reference(t):
        return repeat([v if a < 0 else v + count*t for a, v in zip(x, y)])
    return repeat(x), repeat(y), reference, 2*count*n


def measure(hip, case, holdout):
    # All stages of the separate control have identical object bytes.
    return fp64.measure(hip, None, case, lambda c: buffers(c, holdout), case["launches"])


def check_inputs():
    """Run the actual host oracles at every size and sample independent dot products."""
    import hashlib
    seen = {}
    for holdout in (False, True):
        for case in expected():
            group = case["group"]
            if case["variant"] not in ("separate", "butterfly", "base"):
                continue
            data, initial, ref, ops = buffers(case, holdout)
            result = ref(1)
            if (len(data) != case["input"]*case["unit_bytes"] or len(initial) != len(result)
                    or len(initial) != case["output"]*case["unit_bytes"]
                    or ops != case.get("flops", case["n"])):
                raise ValueError("bad host reference")
            fingerprint = hashlib.sha256(data).hexdigest()
            if seen.get(group) == fingerprint:
                raise ValueError("holdout input repeated")
            seen[group] = fingerprint
            if group.startswith("gemm"):
                n = case["n"]
                k8 = "_k8_" in group

                def read(i):
                    if group.endswith("bf16"):
                        return struct.unpack("<f", b"\x00\x00"+data[2*i:2*i+2])[0]
                    return struct.unpack_from("<e", data, 2*i)[0]

                for i, j in ((0, 0), (n-1, n-1), (31, 65)):
                    dot = 0
                    for k in range(n):
                        pos = (k//8*n)*8 + k%8
                        a = read(pos+8*i if k8 else i*n+k)
                        b = read(n*n + (pos+8*j if k8 else k*n+j))
                        dot += a*b
                    if struct.unpack_from("<f", result, 4*(i*n+j))[0] != dot:
                        raise ValueError(("bad matrix oracle", group, i, j))
            elif group.startswith("graph"):
                for t in (1, (fp64.SAMPLES+3)*10):
                    output = ref(t)
                    for i in range(8):
                        x = struct.unpack_from("<f", data, 4*i)[0]
                        y = struct.unpack_from("<f", initial, 4*i)[0]
                        for _ in range(t*int(group[5])):
                            y = x*y+x
                        if struct.unpack_from("<f", output, 4*i)[0] != y:
                            raise ValueError("bad graph oracle")
            else:
                width = int(group[3:5])
                for i in [0, 31, 32, 63]:
                    x = struct.unpack_from(f"<{width}I", data, 4*(i//width)*width)
                    if struct.unpack_from("<I", result, 4*i)[0] != sum(x) & 0xffffffff:
                        raise ValueError("bad reduction oracle")
    print("Validated two distinct host input sets for", len(seen), "structured groups", flush=True)
