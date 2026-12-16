"""Reproduce the adapter allowlist solely from the previously reviewed AIR cases."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cuda"))
import air_metal
from fixture_runner import digest, encode
from silicon import arena, require


def fingerprints():
    pins = air_metal.reviewed(stage="immediates")
    for label, n in air_metal.PLAN:
        key = f"{label}-{n}"
        pin = pins[key]
        evidence, bindings = pin["evidence"], pin["bindings"]
        case, _ = air_metal.scaling.fixture(label, n)
        initial, _, expected = arena(case)
        require(digest(encode(dict(case, buffer_guards=True))) == evidence["guarded_case_sha256"]
                and digest(expected) == evidence["arena_sha256"]
                and case["grid"][1:] == [1, 1] and case["block"] == [256, 1, 1]
                and bindings["module_arena"] is False
                and bindings["relocations"] == [0, 8, 16], f"bad qualification for {key}")
        entry = "row_sum" if label == "batch_sum" else label
        fields = [entry, str(case["grid"][0]), digest(initial), digest(expected),
                  evidence["trace"]["si_sha256"], bindings["usc_hex"], bindings["uniform_hex"]]
        yield f"{key} {digest(' '.join(fields).encode())}"


if __name__ == "__main__":
    print(*fingerprints(), sep="\n")
