#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Run from a fresh directory with an unpacked FP64 bundle, direct/run.py
# (named direct_probe.py), and the unchanged fabiGPU C example.
set -euo pipefail
export AMDA_BACKEND=kfd AMDA_CACHE_DIR=off
echo "b56b598c6ec545ee882024130e1606779e7cb3a2bbb7488cf63bfdde9304b0dd  cuda_ptx_saxpy_c.c" | sha256sum -c -
if [[ ! -x ./probe ]]; then
    hipcc --offload-arch=gfx950 hip_probe.cpp -o probe
fi
index=$(python3 -B - <<'PY'
import json, subprocess
from direct_probe import select_device
print(select_device(json.loads(subprocess.check_output(["./probe","device","0"])))[0])
PY
)
export CUDA_VISIBLE_DEVICES="$index"
export REV=735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea
curl --max-time 60 --retry 2 -fsSL "https://codeload.github.com/cleett/amda/tar.gz/$REV" -o amda.tgz
python3 -B - <<'PY'
import hashlib, os, tarfile
from pathlib import Path
prefix = "amda-" + os.environ["REV"] + "/"
files = {}
with tarfile.open("amda.tgz") as tar:
    for m in tar:
        path = m.name.removeprefix(prefix)
        if path.startswith("crates/") and path.endswith((".rs",".amda-aot",".h","Cargo.toml")):
            if not m.isfile() or ".." in Path(path).parts:
                raise ValueError(path)
            files[path] = tar.extractfile(m).read()
h = hashlib.sha256()
for path, data in sorted(files.items()):
    h.update((path+":"+hashlib.sha256(data).hexdigest()+"\n").encode())
if h.hexdigest() != "a7022ded15ed42b7dcc8ca3c7343bdeb4bf24bbb0095686de4f836538b20c685":
    raise ValueError("unexpected AMDA source tree")
for path, data in files.items():
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
PY
cat > Cargo.toml <<'EOF'
[workspace]
members = ["crates/amda-elf", "crates/amda-compiler", "crates/amda-hal", "crates/amda-runtime", "crates/amda-cuda"]
resolver = "2"
[workspace.package]
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"
EOF
CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 cargo build --offline -p amda-cuda
ln -s target/debug/libamda_cuda.so libcuda.so.1
cc -O2 cuda_ptx_saxpy_c.c -o saxpy -L. -l:libcuda.so.1 -lm
echo "AMDA $REV / KFD ordinal $index"
LD_LIBRARY_PATH="$PWD:${LD_LIBRARY_PATH:-}" timeout 20 ./saxpy
