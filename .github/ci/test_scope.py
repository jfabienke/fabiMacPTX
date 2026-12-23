import unittest

from scope import CHECKS, select


class ScopeTests(unittest.TestCase):
    def test_no_build_for_prose(self):
        self.assertEqual(select(["README.md", "docs/foo.md", "assets/photo.png"]), set())
        # These two directories have tests for their published documentation.
        self.assertEqual(select(["benchmarks/cuda/README.md"]), {"cuda"})
        self.assertEqual(select(["benchmarks/shared/catalogue.md"]), {"shared"})

    def test_narrow_changes(self):
        for path, checks in [
            ("crates/amd-codegen/src/general.rs", {"rust", "shared"}),
            ("crates/fabimacptx-cli/src/amd.rs", {"rust", "shared"}),
            ("crates/kir/tests/ptx.rs", {"rust"}),
            ("benchmarks/metal/build_adapter.sh", {"bindings", "mac"}),
            ("benchmarks/shared/fixtures/tickets.kir", {"rust", "shared"}),
            ("examples/ptx/tensor_wmma.ptx", {"rust", "shared"}),
            ("benchmarks/cuda/scaling_metal.m", {"cuda", "mac"}),
            ("benchmarks/cuda/results/compile-scaling.csv", {"cuda"}),
            ("benchmarks/cuda/results/coverage.json", {"cuda", "corpus"}),
            ("benchmarks/cuda/results/h01-preflight.jsonl", {"cuda", "corpus"}),
            ("benchmarks/cuda/run.py", {"rust", "cuda", "corpus"}),
            ("benchmarks/cuda/test_hardware.py", {"cuda"}),
            ("benchmarks/cuda/build_samples.sh", {"cuda", "corpus"}),
            ("crates/kir-eval/examples/ptx_coverage.rs", {"rust", "corpus"}),
        ]:
            with self.subTest(path=path):
                self.assertEqual(select([path]), checks)

    def test_common_inputs_and_missing_history(self):
        for paths in (["Cargo.lock"], [".github/workflows/ci.yml"], ["crates/kir/src/ir.rs"],
                      ["crates/agx-codegen/src/sim.rs"], None):
            self.assertEqual(select(paths), CHECKS)

    def test_mixed_diff_includes_both_sides_of_rename(self):
        self.assertEqual(select(["crates/amd-isa/src/lib.rs", "benchmarks/cuda/samples.txt"]),
                         {"rust", "shared", "cuda", "corpus"})
