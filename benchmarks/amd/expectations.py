# SPDX-License-Identifier: MIT OR Apache-2.0
"""Independent outputs for original CUDA replay cases that only compared backends."""
import math
import struct

import fourier
import monte_carlo
import newton
from image_math import WAVE, f32, wave_component


def newton_intervals(lo, hi):
    """Thread zero solves (x - 1)^2 using outward-rounded intervals."""
    from fractions import Fraction as Q

    def upward(r):
        value = float(r)
        return math.nextafter(value, math.inf) if value < r else value

    def lower(r):
        return -upward(-r)

    def square(a, b):
        left, right = lower(Q(a)-1), upward(Q(b)-1)
        low = 0 if left <= 0 <= right else lower(Q(min(abs(left), abs(right)))**2)
        return low, upward(Q(max(abs(left), abs(right)))**2)

    mid = (lo + hi) / 2
    width = upward(Q(hi)-Q(lo))
    a, b = square(lo, hi)
    if width <= f32(1e-6)*abs(mid) or upward(Q(b)-Q(a)) <= f32(1e-6):
        return [(lo, hi)]
    if mid == 1:
        return [(mid, mid)]
    # For a strictly positive numerator a derivative containing zero
    # produces two rays. Intersect each with the current interval.
    a, b = map(Q, square(mid, mid))
    d = Q(lower(2*Q(lo)-2))
    e = Q(upward(2*Q(hi)-2))
    parts = []
    x = Q(mid)
    if e > 0:
        left = lo if d <= 0 else max(lo, lower(x-Q(upward(b/d))))
        parts.append((left, min(hi, upward(x-Q(lower(a/e))))))
    if d < 0:
        right = hi if e >= 0 else min(hi, upward(x-Q(lower(b/e))))
        parts.append((max(lo, lower(x-Q(upward(a/d)))), right))
    if any(upward(Q(r)-Q(l)) > f32(.99)*width for l, r in parts):
        parts = [(mid, hi), (lo, mid)]
    return [pair for l, r in parts if l <= r for pair in newton_intervals(l, r)]


def additional_checks(name, case):
    if case.get("check") or case.get("check_globals"):
        return {}
    if name in ("_Z10clockBlockl", "_Z5delayx"):
        return dict(check=dict(buf="unused", u32=[0]))
    if name == "_Z15waitWithTimeoutxPbPxPVi":
        # The first completed poll takes 13 ticks, each later poll 11.
        timeout = case["params"][0]["u64"]
        elapsed = 13 + 11 * max(0, math.ceil((timeout - 13)/11))
        return dict(check=dict(buf="ticks", u32=[elapsed, 0]),
                    check_buffers=dict(flag=dict(u32=[1, 0])))
    if name in ("_Z17doWhileLoopKernelPcy", "_Z19capturedWhileKernelPcy"):
        counter = case["bufs"]["x"]["u32"][0] - 1
        return dict(check=dict(buf="condition", u32=[counter]),
                    check_buffers=dict(x=dict(u32=[counter])))
    if name == newton.ENTRY:
        if (case["block"] != [1, 1, 1] or case.get("grid", [1, 1, 1]) != [1, 1, 1]
                or case["params"][-1] != {"u32": 2}):
            raise ValueError("unexpected recursive interval launch")
        bounds = struct.unpack("<dd", bytes(case["params"][2]["bytes"]))
        pairs = newton_intervals(*bounds)
        words = [0] * (case["bufs"]["a"]["zeros"] // 4)
        for index, pair in enumerate(pairs):
            start = index * 65536 * 4
            words[start:start+4] = struct.unpack("<4I", struct.pack("<dd", *pair))
        return dict(check=dict(buf="b", u32=[len(pairs)]), check_buffers=dict(a=dict(u32=words)))
    if name == monte_carlo.PI:
        reference = monte_carlo.pi_case(case["block"][0])
        if any(case[key] != reference[key] for key in ("params", "bufs", "block")):
            raise ValueError("unexpected Monte Carlo inputs")
        return {key: reference[key] for key in ("check", "check_buffers")}
    if name == "_Z14d_preintegrateif10cudaExtentyyy":
        # The two diagonal pixels sample the original transfer function.
        # Off the diagonal, use the difference quotient of its two samples.
        if case["block"] != [2, 2, 1] or case["params"][1] != {"f32": 1}:
            raise ValueError("unexpected preintegration domain")
        samples = case["bufs"]["t"]["texture"]["rgba_f32"]
        first, last = samples[:4], samples[4:]
        slope = [2*(b-a) for a, b in zip(first, last)]
        pixels = []
        for rgba in (first, slope, slope, last):
            pixels.extend([min(1, max(0, v)) for v in rgba[:3]])
            pixels.append(1 - math.exp(-rgba[3]))
        words = struct.unpack("<16I", struct.pack("<16f", *pixels))
        return dict(check=dict(buf="z", u32=[32, 2, 1, 1263730689, *words]))
    if name == WAVE:
        width, height, time = case["params"][1:]
        values = [f32(0.5 * wave_component(8*x/width["u32"] - 4 + time["f32"])
                      * wave_component(8*y/height["u32"] - 4 + time["f32"], True))
                  for y in range(height["u32"]) for x in range(width["u32"])]
        return dict(check=dict(buf="z", f32=values))
    if name in fourier.NAMES:
        # The small smoke cases use a ramp with a constant imaginary part,
        # a nonstandard rotation step, and an oversized zero-filled output.
        channels = case["bufs"]["a"]["texture"]["rgba_f32"]
        a = [complex(x, y) for x, y in zip(channels[::4], channels[1::4])]
        out = [0j] * (case["bufs"]["z"]["zeros"] // 8)
        step = case["params"][6]["f32"]
        for lane in range(16):
            for (p, q), (u, v), col in fourier.pairs(name, lane):
                angle = f32(col*step)
                si, co = f32(math.sin(angle)), f32(math.cos(angle))
                if col == 4 and name != fourier.BOTH:
                    si, co = math.copysign(1, step), 0
                if name == fourier.POST:
                    pair = fourier.split(a[p], a[q], si, co, False)
                elif name == fourier.PRE:
                    pair = fourier.merge(a[p], a[q], si, co)
                else:
                    left = fourier.split(a[p], a[q], si, co, True)
                    right = fourier.split(a[p], a[q], si, co, False)
                    pair = fourier.merge(fourier.multiply(left[0], right[0]),
                                         fourier.multiply(left[1], right[1]), si, co)
                out[u], out[v] = pair
        return dict(check=dict(buf="z", f32=[v for z in out for v in (z.real, z.imag)]))
    return {}
