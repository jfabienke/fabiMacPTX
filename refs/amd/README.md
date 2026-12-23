# AMD backend references

The [backend design](../../docs/amd-backend.md) uses the CDNA3, CDNA4 and RDNA4
definitions in this snapshot. [manifest.json](manifest.json) records the
upstream URLs, revisions, archive members, byte counts and SHA-256 hashes.
Paths in the manifest are relative to this directory.

| Location | Contents |
|---|---|
| `isa/machine-readable-isa.zip` | Original [AMD XML archive](https://gpuopen.com/machine-readable-isa/) with ten architecture specifications |
| `isa/amdgpu_isa_{cdna3,cdna4,rdna4}.xml` | Optional local copies. The generator reads missing XML directly from the pinned ZIP |
| `manuals/` | Local [MI300](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf) and [RDNA4](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf) ISA manuals. Obtain each directly from AMD and keep it out of Git. See the agreement on page 2 of each PDF |
| [abi/AMDGPUUsage.html](abi/AMDGPUUsage.html) | LLVM reference for ELF, kernel descriptors and metadata. Page content is local. Linked pages and site assets remain external |
| `tools/` | [ISA Spec Manager](https://github.com/GPUOpen-Tools/isa_spec_manager/tree/5230a5a67163a59095940def9fbf20011d4b8f17) source archive pinned to a Git commit |
| `LICENSES/` | AMD XML, ISA Spec Manager and LLVM notices |

From the repository root, extract any missing target XML files without
overwriting existing copies.

```sh
unzip -n refs/amd/isa/machine-readable-isa.zip amdgpu_isa_cdna3.xml amdgpu_isa_cdna4.xml amdgpu_isa_rdna4.xml -d refs/amd/isa
```

Verify the complete local collection, including both manuals.

```sh
python3 - <<'PY'
import hashlib, json
from pathlib import Path

root = Path("refs/amd")
files = json.loads((root / "manifest.json").read_text())["files"]
for name, entry in files.items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != entry["sha256"]:
        raise SystemExit(f"Checksum mismatch for {name}")
print(f"Verified {len(files)} files")
PY
```

Upstream URLs can change in place. Review any changed inputs against the
design before updating the manifest. Cargo builds do not fetch these files.
