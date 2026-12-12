# Repository Guidelines

## Project Structure

This Rust 2024 workspace has four crates under `crates/`. Each keeps its implementation in `src/` and integration tests in `tests/`.

- `kir` lowers PTX to KIR, verifies kernels, and interprets them on the CPU.
- `agx-codegen` optimizes kernels, encodes Apple G13 instructions, and simulates execution.
- `agx-iogpu` builds and verifies command streams and provides the optional macOS hardware probe.
- `fabimacptx-cli` implements the `fabimacptx` JSON command-line interface.

Consult `docs/kir-spec.md` for KIR semantics. Pair example kernels with matching inputs in `examples/kir/`, such as `saxpy.kir` and `saxpy.case.json`. Store artwork in `assets/`.

## Build and Development

Run these commands from the repository root with stable Rust.

- `cargo build --workspace` builds all crates with offline defaults.
- `cargo clippy --workspace --all-targets -- -D warnings` runs the CI lint check.
- `cargo test --workspace` runs the offline test suite.

To evaluate a kernel on the CPU with G13 arithmetic and inspect optimized code generation, run

```sh
cargo run --release -p fabimacptx-cli -- eval examples/kir/saxpy.kir \
  --case examples/kir/saxpy.case.json --g13 --O2
```

Keep routine development offline. Live probes can reset the GPU or panic the kernel. Use only a dedicated Apple Silicon test Mac and follow all four opt-ins in `README.md`.

## Coding Style

Use rustfmt with four-space indentation. Name modules and functions in `snake_case` and types in `UpperCamelCase`. Follow the workspace lints in `Cargo.toml`. Propagate errors with `?`, avoid wildcard imports and `unwrap()`, and document each unsafe block with a safety rationale.

## Testing

Use Rust’s built-in `#[test]` harness. Keep unit tests beside the implementation and add cross-module regression cases to the relevant integration suite. Name tests after the behavior they verify. Run `cargo test -p kir --test g13` for focused arithmetic checks. CI runs offline tests on Linux and macOS without a coverage threshold.

## Commits and Pull Requests

Use short imperative subjects such as `Add G13 occupancy telemetry`. Recent history also uses `docs:` for documentation changes. In pull requests, describe the behavior change, link relevant issues, and list checks run. For performance claims, include the kernel, input case, optimization flags, and before-and-after measurements.
