"""Reproduce the adapter allowlist solely from the previously reviewed AIR cases."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cuda"))
import air_metal
from fixture_runner import digest, encode
from silicon import arena, require


def fingerprints(canonical_pointwise=False):
    if canonical_pointwise:
        import frontends

        pins = frontends.reviewed(canonical=True)["air"]
        plan = frontends.cases("pointwise")
    else:
        pins = air_metal.reviewed(stage="immediates")
        plan = air_metal.PLAN
    for label, n in plan:
        key = f"{label}-{n}"
        pin = pins[key]
        evidence, bindings = pin["evidence"], pin["bindings"]
        case, _ = air_metal.scaling.fixture(label, n)
        initial, ranges, expected = arena(case)
        (x, xe), (y, ye), (z, ze) = (ranges[k] for k in "xyz")
        require(x == 256 and xe + 512 == y and ye + 512 == z and ze + 256 == len(initial)
                and initial[:z] == expected[:z] and initial[ze:] == expected[ze:]
                and all(int.from_bytes(bytes.fromhex(bindings["uniform_hex"])[i:i+8], "little") == base
                        for i, base in zip((0, 8, 16), (x, y, z))), f"bad split layout for {key}")
        require(digest(encode(dict(case, buffer_guards=True))) == evidence["guarded_case_sha256"]
                and digest(expected) == evidence["arena_sha256"]
                and case["grid"][1:] == [1, 1] and case["block"] == [256, 1, 1]
                and bindings["module_arena"] is False
                and bindings["relocations"] == [0, 8, 16], f"bad qualification for {key}")
        entry = "row_sum" if label == "batch_sum" else label
        fields = [entry, str(case["grid"][0]), digest(initial), digest(expected),
                  evidence["trace"]["si_sha256"], bindings["usc_hex"], bindings["uniform_hex"]]
        # Preserve the reviewed fingerprint. The third column lets the live
        # adapter check a fresh GPU readback against that same reference.
        yield f"{key} {digest(' '.join(fields).encode())} {evidence['arena_sha256']}"


def row_fingerprints():
    """Bind the logical AIR request and the independently replayed physical grid."""
    from resident_frontends import ROW_PLAN, row_pins
    physical = row_pins()
    for label, n in ROW_PLAN:
        case, _ = air_metal.scaling.fixture(label, n)
        packed, _ = air_metal.scaling.fixture("warp_rows", n)
        initial, _, expected = arena(case)
        pin = physical[f"warp_rows-{n}"]
        evidence, bindings = pin["evidence"], pin["bindings"]
        require(digest(encode(dict(packed, buffer_guards=True))) == evidence["guarded_case_sha256"]
                and digest(expected) == evidence["arena_sha256"]
                and dict(case, grid=packed["grid"]) == packed
                and case["grid"][0] == 8 * packed["grid"][0]
                and bindings["module_arena"] is False
                and bindings["relocations"] == [0, 8, 16], "changed row plan")
        fields = ["row_sum", str(case["grid"][0]), str(packed["grid"][0]), digest(initial),
                  digest(expected), evidence["trace"]["si_sha256"], bindings["usc_hex"],
                  bindings["uniform_hex"]]
        yield f"{label}-{n} {digest(' '.join(fields).encode())} {digest(expected)}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--canonical-pointwise", action="store_true")
    options.add_argument("--canonical-rows", action="store_true")
    args = parser.parse_args()
    print(*(row_fingerprints() if args.canonical_rows else fingerprints(args.canonical_pointwise)), sep="\n")
