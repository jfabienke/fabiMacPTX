#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""NV00 clean-room hygiene, .gitignore guard, and provenance manifest audit.

Development and CI audit tool using Python's standard library only (zero external
dependencies). Implements the enforceable provenance controls described in
docs/nvidia-backend.md:

  1. Git tracked-file audit (`git ls-files`) rejecting dirty-room paths and
     forbidden vendor/binary extensions while permitting project-authored PTX
     files (e.g. examples/ptx/, benchmarks/cuda/workloads/).
  2. `.gitignore` defense-in-depth verification via `git check-ignore`.
  3. `refs/nvidia/manifest.json` integrity check, upstream/vendor leakage scan,
     and TOML ISA `[[form]]` spec linter (when `refs/nvidia/` exists or when
     `--require-manifest` is passed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

U64_MASK: int = (1 << 64) - 1
CONTROL_HI_LSB: int = 41
CONTROL_HI_WIDTH: int = 23
CONTROL_HI_MASK: int = ((1 << CONTROL_HI_WIDTH) - 1) << CONTROL_HI_LSB

VALID_FORM_STATUSES: frozenset[str] = frozenset({"observed", "inferred", "verified"})

FORBIDDEN_DIR_SEGMENTS: Tuple[str, ...] = ("dirty-room",)

FORBIDDEN_PATH_PREFIXES: Tuple[str, ...] = (
    "dirty-room/",
    "refs/nvidia/dirty/",
    "refs/nvidia/probes/",
    "refs/nvidia/vendor/",
    "tools/nv-isa-gen/dirty/",
    "benchmarks/nvidia/dirty/",
    "benchmarks/nvidia/probes/",
    "benchmarks/nvidia/vendor/",
)

FORBIDDEN_EXTENSIONS: Tuple[str, ...] = (
    ".cubin",
    ".fatbin",
    ".sass",
    ".nvdisasm",
    ".cuobjdump",
    ".vendor.ptx",
    ".nvcc.ptx",
)

# Representative dirty-room probe paths that `.gitignore` MUST ignore.
GITIGNORE_REQUIRED_PROBES: Tuple[str, ...] = (
    "dirty-room/probe.txt",
    "nested/dirty-room/probe.txt",
    "refs/nvidia/dirty/probe.txt",
    "refs/nvidia/probes/probe.txt",
    "refs/nvidia/vendor/probe.txt",
    "tools/nv-isa-gen/dirty/probe.txt",
    "benchmarks/nvidia/dirty/probe.txt",
    "benchmarks/nvidia/probes/probe.txt",
    "benchmarks/nvidia/vendor/probe.txt",
    "probe.cubin",
    "sub/probe.cubin",
    "sub/probe.fatbin",
    "sub/probe.sass",
    "sub/probe.nvdisasm",
    "sub/probe.cuobjdump",
    "sub/probe.vendor.ptx",
    "sub/probe.nvcc.ptx",
)

# Representative legitimate project paths that `.gitignore` MUST NOT ignore.
GITIGNORE_ALLOWED_PROBES: Tuple[str, ...] = (
    "examples/ptx/legit_probe.ptx",
    "benchmarks/cuda/workloads/legit_probe.ptx",
    "refs/nvidia/manifest.json",
    "refs/nvidia/sm89-minimal-isa.toml",
)

_HEX_STR_RE = re.compile(r"^0[xX][0-9a-fA-F](?:_?[0-9a-fA-F])*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"

LEAKAGE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "upstream_copyright_collabora",
        re.compile(r"\bCopyright\b[^\n]*\bCollabora\b", re.IGNORECASE),
    ),
    (
        "upstream_copyright_redhat",
        re.compile(r"\bCopyright\b[^\n]*\bRed\s+Hat\b", re.IGNORECASE),
    ),
    (
        "upstream_copyright_valve",
        re.compile(r"\bCopyright\b[^\n]*\bValve\b", re.IGNORECASE),
    ),
    (
        "upstream_copyright_nvidia",
        re.compile(r"\bCopyright\b[^\n]*\bNVIDIA\s+Corp(?:oration)?\b", re.IGNORECASE),
    ),
    (
        "source_spdx_header",
        re.compile(r"(?://|/\*)\s*SPDX-License-Identifier\s*:"),
    ),
    (
        "nvdisasm_fatbin_banner",
        re.compile(r"Fatbin\s+elf\s+code\s*:", re.IGNORECASE),
    ),
    (
        "nvdisasm_offset_marker",
        re.compile(r"/\*\s*[0-9a-fA-F]{4,8}\s*\*/"),
    ),
    (
        "ptxas_info_dump",
        re.compile(r"\bptxas\s+info\b", re.IGNORECASE),
    ),
    (
        "private_home_path",
        re.compile(
            r"(?:/Users/|/home/|[A-Za-z]:\\Users\\)[A-Za-z0-9._-]+(?=$|[/\\\s\"'`:;,)])"
        ),
    ),
    (
        "private_ipv4",
        re.compile(
            rf"(?<![\d.])(?:"
            rf"10\.{_OCTET}\.{_OCTET}\.{_OCTET}|"
            rf"172\.(?:1[6-9]|2\d|3[01])\.{_OCTET}\.{_OCTET}|"
            rf"192\.168\.{_OCTET}\.{_OCTET}|"
            rf"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.{_OCTET}\.{_OCTET}"
            rf")(?![\d.])"
        ),
    ),
    (
        "ssh_user_at_ip",
        re.compile(
            rf"\b[A-Za-z0-9._-]+@{_OCTET}\.{_OCTET}\.{_OCTET}\.{_OCTET}(?![\d.])"
        ),
    ),
    (
        "ssh_user_at_host",
        re.compile(r"\bssh\s+(?:-[A-Za-z0-9]+\s+)*[A-Za-z0-9._-]+@[A-Za-z0-9._-]+"),
    ),
)


@dataclass(frozen=True)
class AuditReport:
    repo: Path
    tracked_files_checked: int
    gitignore_probes_checked: int
    refs_nvidia_present: bool
    manifest_files_checked: int
    toml_forms_checked: int
    errors: Tuple[str, ...]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "ok": self.ok,
            "repo": str(self.repo),
            "tracked_files_checked": self.tracked_files_checked,
            "gitignore_probes_checked": self.gitignore_probes_checked,
            "refs_nvidia_present": self.refs_nvidia_present,
            "manifest_files_checked": self.manifest_files_checked,
            "toml_forms_checked": self.toml_forms_checked,
            "errors": list(self.errors),
        }


def _normalize_relpath(relpath: str) -> str:
    norm = relpath.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def is_forbidden_path(relpath: str) -> Optional[str]:
    """Return a violation reason if `relpath` matches a dirty-room path or extension."""
    norm = _normalize_relpath(relpath)
    parts = [p for p in norm.split("/") if p]

    for seg in FORBIDDEN_DIR_SEGMENTS:
        if seg in parts:
            return f"forbidden dirty-room directory segment `{seg}`"

    for prefix in FORBIDDEN_PATH_PREFIXES:
        bare = prefix.rstrip("/")
        if norm == bare or norm.startswith(prefix):
            return f"forbidden dirty-room path prefix `{prefix}`"

    lower = norm.lower()
    for ext in FORBIDDEN_EXTENSIONS:
        if lower.endswith(ext):
            return f"forbidden dirty-room extension `{ext}`"

    return None


def audit_tracked_paths(paths: Iterable[str]) -> List[str]:
    """Audit repo-relative tracked paths against dirty-room path/extension rules."""
    errors: List[str] = []
    for relpath in paths:
        reason = is_forbidden_path(relpath)
        if reason is not None:
            errors.append(f"tracked-files: `{relpath}` violates clean-room boundary ({reason})")
    return errors


def check_tracked_files(repo_root: Path) -> Tuple[int, List[str]]:
    """Check 1: Run `git ls-files` and verify zero forbidden dirty-room tracked files."""
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        return 0, [f"tracked-files: `git ls-files` failed (exit {proc.returncode}): {stderr}"]

    raw_items = [item for item in proc.stdout.split(b"\0") if item]
    paths = [item.decode("utf-8", errors="surrogateescape") for item in raw_items]
    return len(paths), audit_tracked_paths(paths)


def check_gitignore_guards(repo_root: Path) -> Tuple[int, List[str]]:
    """Check 2: Verify `.gitignore` denies required dirty-room probes and allows legit paths."""
    errors: List[str] = []
    gitignore_path = repo_root / ".gitignore"
    if not gitignore_path.is_file():
        return 0, [f"gitignore: missing `{gitignore_path}`"]

    all_probes = GITIGNORE_REQUIRED_PROBES + GITIGNORE_ALLOWED_PROBES
    stdin_bytes = b"\0".join(probe.encode("utf-8") for probe in all_probes) + b"\0"

    proc = subprocess.run(
        [
            "git",
            "-c",
            f"core.excludesFile={os.devnull}",
            "check-ignore",
            "--no-index",
            "-v",
            "--stdin",
            "-z",
        ],
        input=stdin_bytes,
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    # git check-ignore exits 0 when at least one path is ignored, 1 when none are ignored.
    if proc.returncode not in (0, 1):
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        return 0, [f"gitignore: `git check-ignore` failed (exit {proc.returncode}): {stderr}"]

    tokens = proc.stdout.split(b"\0")
    if tokens and tokens[-1] == b"":
        tokens.pop()
    if len(tokens) % 4 != 0:
        return 0, [
            f"gitignore: unexpected `git check-ignore -v -z` output token count ({len(tokens)})"
        ]

    # Map pathname -> (source, pattern) for matched entries.
    matches: Dict[str, Tuple[str, str]] = {}
    for i in range(0, len(tokens), 4):
        source = tokens[i].decode("utf-8", errors="replace")
        pattern = tokens[i + 2].decode("utf-8", errors="replace")
        pathname = tokens[i + 3].decode("utf-8", errors="replace")
        matches[pathname] = (source, pattern)

    for probe in GITIGNORE_REQUIRED_PROBES:
        hit = matches.get(probe)
        if hit is None:
            errors.append(f"gitignore: dirty-room probe `{probe}` is NOT ignored by `.gitignore`")
            continue
        source, pattern = hit
        source_norm = source.replace("\\", "/")
        if not (source_norm == ".gitignore" or source_norm.endswith("/.gitignore")):
            errors.append(
                f"gitignore: dirty-room probe `{probe}` matched `{source}` instead of repo `.gitignore`"
            )
        elif pattern.startswith("!"):
            errors.append(
                f"gitignore: dirty-room probe `{probe}` is negated by `{pattern}` in `{source}`"
            )

    for probe in GITIGNORE_ALLOWED_PROBES:
        hit = matches.get(probe)
        if hit is not None:
            source, pattern = hit
            if not pattern.startswith("!"):
                errors.append(
                    f"gitignore: legitimate path `{probe}` is erroneously ignored by "
                    f"`{pattern}` in `{source}`"
                )

    return len(all_probes), errors


def scan_text_for_leakage(text: str, relpath: str) -> List[str]:
    """Scan a text file under `refs/nvidia/` for forbidden upstream/vendor leakage markers."""
    errors: List[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule_name, regex in LEAKAGE_PATTERNS:
            match = regex.search(line)
            if match is not None:
                snippet = match.group(0)
                errors.append(
                    f"leakage: `{relpath}:{lineno}` matched forbidden marker "
                    f"`{rule_name}` ({snippet!r})"
                )
    return errors


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_u64(value: object) -> Optional[int]:
    if _is_strict_int(value):
        assert isinstance(value, int)
        return value if 0 <= value <= U64_MASK else None
    if isinstance(value, str) and _HEX_STR_RE.match(value):
        parsed = int(value, 16)
        return parsed if 0 <= parsed <= U64_MASK else None
    return None


def lint_isa_toml(data: Mapping[str, object], relpath: str) -> Tuple[int, List[str]]:
    """Lint `[[form]]` entries in a parsed TOML ISA specification document."""
    if "form" not in data:
        return 0, []

    forms = data["form"]
    if not isinstance(forms, list) or len(forms) == 0:
        return 0, [f"isa-toml: `{relpath}` `[[form]]` must be a non-empty list of tables"]

    errors: List[str] = []
    seen_names: Set[str] = set()

    for idx, form in enumerate(forms):
        if not isinstance(form, dict):
            errors.append(f"isa-toml: `{relpath}` form[{idx}] must be a TOML table")
            continue

        raw_name = form.get("name")
        if _is_nonempty_str(raw_name):
            assert isinstance(raw_name, str)
            form_label = raw_name.strip()
            if form_label in seen_names:
                errors.append(f"isa-toml: `{relpath}` duplicate form name `{form_label}`")
            seen_names.add(form_label)
        else:
            form_label = f"<unnamed#{idx}>"
            errors.append(f"isa-toml: `{relpath}` form[{idx}] missing non-empty string `name`")

        ctx = f"isa-toml: `{relpath}` form[{idx}] (`{form_label}`)"

        mnemonic = form.get("mnemonic")
        if not _is_nonempty_str(mnemonic):
            errors.append(f"{ctx} missing non-empty string `mnemonic`")

        targets = form.get("targets")
        if (
            not isinstance(targets, list)
            or len(targets) == 0
            or not all(_is_nonempty_str(t) for t in targets)
        ):
            errors.append(f"{ctx} `targets` must be a non-empty list of non-empty strings")
        else:
            stripped_targets = [t.strip() for t in targets]
            if len(set(stripped_targets)) != len(stripped_targets):
                errors.append(f"{ctx} `targets` contains duplicate entries")

        evidence_id = form.get("evidence_id")
        if not _is_nonempty_str(evidence_id):
            errors.append(f"{ctx} missing non-empty string `evidence_id`")

        status = form.get("status")
        if not isinstance(status, str) or status not in VALID_FORM_STATUSES:
            errors.append(
                f"{ctx} invalid `status` {status!r} (must be one of {sorted(VALID_FORM_STATUSES)})"
            )

        fixed_lo = _parse_u64(form.get("fixed_lo"))
        mask_lo = _parse_u64(form.get("mask_lo"))
        fixed_hi = _parse_u64(form.get("fixed_hi"))
        mask_hi = _parse_u64(form.get("mask_hi"))

        for key, parsed in (
            ("fixed_lo", fixed_lo),
            ("mask_lo", mask_lo),
            ("fixed_hi", fixed_hi),
            ("mask_hi", mask_hi),
        ):
            if parsed is None:
                errors.append(f"{ctx} `{key}` must be a u64 integer (0..2^64-1)")

        if fixed_lo is not None and mask_lo is not None:
            extra_lo = fixed_lo & (~mask_lo & U64_MASK)
            if extra_lo != 0:
                errors.append(
                    f"{ctx} `(fixed_lo & ~mask_lo) != 0` "
                    f"(fixed_lo={fixed_lo:#018x}, mask_lo={mask_lo:#018x}, extra={extra_lo:#018x})"
                )

        if fixed_hi is not None and mask_hi is not None:
            extra_hi = fixed_hi & (~mask_hi & U64_MASK)
            if extra_hi != 0:
                errors.append(
                    f"{ctx} `(fixed_hi & ~mask_hi) != 0` "
                    f"(fixed_hi={fixed_hi:#018x}, mask_hi={mask_hi:#018x}, extra={extra_hi:#018x})"
                )

        fields = form.get("fields")
        if not isinstance(fields, list):
            errors.append(f"{ctx} missing `fields` list")
            continue

        bit_owners: Dict[str, Dict[int, str]] = {"lo": {}, "hi": {}}
        fixed_masks: Dict[str, Optional[int]] = {"lo": mask_lo, "hi": mask_hi}

        for fidx, fld in enumerate(fields):
            if not isinstance(fld, dict):
                errors.append(f"{ctx} fields[{fidx}] must be a TOML table")
                continue

            if "name" in fld:
                raw_fname = fld["name"]
                if not _is_nonempty_str(raw_fname):
                    errors.append(f"{ctx} fields[{fidx}] `name` must be a non-empty string")
                    flabel = f"fields[{fidx}]"
                else:
                    assert isinstance(raw_fname, str)
                    flabel = raw_fname.strip()
            else:
                flabel = f"fields[{fidx}]"

            word = fld.get("word")
            word_ok = isinstance(word, str) and word in ("lo", "hi")
            if not word_ok:
                errors.append(f"{ctx} field `{flabel}` invalid `word` {word!r} (expected 'lo' or 'hi')")

            lsb = fld.get("lsb")
            lsb_ok = _is_strict_int(lsb) and 0 <= lsb <= 63
            if not lsb_ok:
                errors.append(f"{ctx} field `{flabel}` invalid `lsb` {lsb!r} (expected integer 0..63)")

            width = fld.get("width")
            width_ok = _is_strict_int(width) and 1 <= width <= 64
            if not width_ok:
                errors.append(
                    f"{ctx} field `{flabel}` invalid `width` {width!r} (expected integer 1..64)"
                )

            is_control = fld.get("is_control", False)
            if not isinstance(is_control, bool):
                errors.append(
                    f"{ctx} field `{flabel}` `is_control` must be a boolean, got {is_control!r}"
                )
                is_control = False

            if not (word_ok and lsb_ok and width_ok):
                continue

            assert isinstance(word, str)
            assert isinstance(lsb, int)
            assert isinstance(width, int)

            if lsb + width > 64:
                errors.append(
                    f"{ctx} field `{flabel}` bit slice {word}[{lsb + width - 1}:{lsb}] "
                    f"exceeds 64-bit word boundary (lsb + width = {lsb + width})"
                )
                continue

            field_mask = ((1 << width) - 1) << lsb

            # Check overlap with earlier fields in the same 64-bit word.
            conflicts: Dict[str, List[int]] = {}
            for bit in range(lsb, lsb + width):
                prev = bit_owners[word].get(bit)
                if prev is not None:
                    conflicts.setdefault(prev, []).append(bit)
                else:
                    bit_owners[word][bit] = flabel
            for prev_owner, overlap_bits in conflicts.items():
                errors.append(
                    f"{ctx} field `{flabel}` ({word}[{lsb + width - 1}:{lsb}]) overlaps "
                    f"field `{prev_owner}` at bits {overlap_bits[0]}..{overlap_bits[-1]}"
                )

            # Check overlap with fixed mask bits.
            fmask = fixed_masks[word]
            if fmask is not None and (field_mask & fmask) != 0:
                overlap = field_mask & fmask
                errors.append(
                    f"{ctx} field `{flabel}` ({word}[{lsb + width - 1}:{lsb}]) overlaps "
                    f"fixed `mask_{word}` bits (overlap={overlap:#018x})"
                )

            # Check overlap with reserved scheduling control bits hi[63:41].
            if word == "hi" and not is_control and (field_mask & CONTROL_HI_MASK) != 0:
                overlap = field_mask & CONTROL_HI_MASK
                errors.append(
                    f"{ctx} field `{flabel}` (hi[{lsb + width - 1}:{lsb}]) overlaps reserved "
                    f"scheduling control bits hi[63:41] (overlap={overlap:#018x}); "
                    f"set `is_control = true` if this field intentionally describes control bits"
                )

    return len(forms), errors


def lint_isa_toml_bytes(raw: bytes, relpath: str) -> Tuple[int, List[str]]:
    """Decode and parse a TOML file under `refs/nvidia/` and lint any `[[form]]` entries."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return 0, [f"isa-toml: `{relpath}` is not valid UTF-8: {exc}"]
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return 0, [f"isa-toml: `{relpath}` TOML parse error: {exc}"]
    return lint_isa_toml(parsed, relpath)


def _validate_manifest_relpath(key: object) -> Optional[str]:
    if not isinstance(key, str) or not key:
        return "manifest file key must be a non-empty string"
    if "\\" in key or "\x00" in key:
        return f"manifest file key `{key}` must use clean POSIX separators"
    if key.startswith("/") or key.endswith("/"):
        return f"manifest file key `{key}` must be a relative file path"
    parts = key.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return f"manifest file key `{key}` contains invalid path traversal/empty segment"
    if key == "manifest.json":
        return "manifest `files` must not list `manifest.json` itself"
    forbidden = is_forbidden_path(f"refs/nvidia/{key}")
    if forbidden is not None:
        return f"manifest file key `refs/nvidia/{key}` violates clean-room boundary ({forbidden})"
    return None


def check_refs_nvidia(
    repo_root: Path, require_manifest: bool = False
) -> Tuple[bool, int, int, List[str]]:
    """Check 3: Validate `refs/nvidia/manifest.json`, leakage markers, and ISA TOML specs."""
    refs_nvidia = repo_root / "refs" / "nvidia"

    if not refs_nvidia.exists() and not refs_nvidia.is_symlink():
        if require_manifest:
            return (
                False,
                0,
                0,
                [f"refs/nvidia: directory `{refs_nvidia}` does not exist (--require-manifest)"],
            )
        return False, 0, 0, []

    if refs_nvidia.is_symlink():
        return True, 0, 0, ["refs/nvidia: `refs/nvidia` must not be a symlink"]
    if not refs_nvidia.is_dir():
        return True, 0, 0, ["refs/nvidia: `refs/nvidia` exists but is not a directory"]

    errors: List[str] = []
    manifest_files_checked = 0
    toml_forms_checked = 0

    # Walk all files on disk under refs/nvidia/ without following symlinks.
    disk_files: Dict[str, Path] = {}
    for dirpath_str, dirnames, filenames in os.walk(refs_nvidia, followlinks=False):
        dirpath = Path(dirpath_str)
        # Detect symlinked subdirectories and prevent descending into them.
        kept_dirs: List[str] = []
        for dname in sorted(dirnames):
            dpath = dirpath / dname
            rel = dpath.relative_to(refs_nvidia).as_posix()
            if dpath.is_symlink():
                errors.append(f"refs/nvidia: symlink directory not allowed: `refs/nvidia/{rel}`")
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = dirpath / fname
            rel = fpath.relative_to(refs_nvidia).as_posix()
            if fpath.is_symlink():
                errors.append(f"refs/nvidia: symlink file not allowed: `refs/nvidia/{rel}`")
                continue
            forbidden = is_forbidden_path(f"refs/nvidia/{rel}")
            if forbidden is not None:
                errors.append(
                    f"refs/nvidia: `refs/nvidia/{rel}` violates clean-room boundary ({forbidden})"
                )
            if rel != "manifest.json":
                disk_files[rel] = fpath

    # Load and validate refs/nvidia/manifest.json.
    manifest_path = refs_nvidia / "manifest.json"
    manifest_entries: Dict[str, Dict[str, object]] = {}
    if manifest_path.is_symlink():
        errors.append("manifest: `refs/nvidia/manifest.json` must not be a symlink")
    elif not manifest_path.is_file():
        errors.append("manifest: missing required `refs/nvidia/manifest.json`")
    else:
        raw_manifest = manifest_path.read_bytes()
        try:
            manifest_text = raw_manifest.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"manifest: `refs/nvidia/manifest.json` is not valid UTF-8: {exc}")
            manifest_text = None

        if manifest_text is not None:
            errors.extend(scan_text_for_leakage(manifest_text, "refs/nvidia/manifest.json"))
            try:
                manifest_data = json.loads(manifest_text)
            except json.JSONDecodeError as exc:
                errors.append(f"manifest: `refs/nvidia/manifest.json` JSON parse error: {exc}")
                manifest_data = None

            if manifest_data is not None:
                if not isinstance(manifest_data, dict):
                    errors.append("manifest: top-level JSON value must be an object")
                else:
                    schema_ver = manifest_data.get("schema_version")
                    if not _is_strict_int(schema_ver) or schema_ver != 1:
                        errors.append(
                            f"manifest: `schema_version` must be integer `1`, got {schema_ver!r}"
                        )

                    spec_ver = manifest_data.get("spec_version")
                    if not _is_nonempty_str(spec_ver):
                        errors.append("manifest: `spec_version` must be a non-empty string")

                    crb = manifest_data.get("clean_room_boundary")
                    if crb is not True:
                        errors.append(
                            f"manifest: `clean_room_boundary` must be boolean `true`, got {crb!r}"
                        )

                    reviewed = manifest_data.get("reviewed")
                    if not isinstance(reviewed, bool):
                        errors.append(
                            f"manifest: `reviewed` must be a boolean, got {reviewed!r}"
                        )

                    files_obj = manifest_data.get("files")
                    if not isinstance(files_obj, dict):
                        errors.append("manifest: `files` must be a JSON object")
                    else:
                        for rel_key, entry in files_obj.items():
                            key_err = _validate_manifest_relpath(rel_key)
                            if key_err is not None:
                                errors.append(f"manifest: {key_err}")
                                continue
                            if not isinstance(entry, dict):
                                errors.append(
                                    f"manifest: entry `{rel_key}` must be a JSON object"
                                )
                                continue
                            sha = entry.get("sha256")
                            if not isinstance(sha, str) or not _SHA256_RE.match(sha):
                                errors.append(
                                    f"manifest: entry `{rel_key}` invalid `sha256` {sha!r} "
                                    f"(expected 64 lowercase hex characters)"
                                )
                            if not _is_nonempty_str(entry.get("kind")):
                                errors.append(
                                    f"manifest: entry `{rel_key}` missing non-empty string `kind`"
                                )
                            if not _is_nonempty_str(entry.get("description")):
                                errors.append(
                                    f"manifest: entry `{rel_key}` missing non-empty string `description`"
                                )
                            manifest_entries[rel_key] = entry

                        # Completeness check: zero unlisted files and zero missing listed files.
                        disk_set = set(disk_files.keys())
                        listed_set = set(manifest_entries.keys())

                        for unlisted in sorted(disk_set - listed_set):
                            errors.append(
                                f"manifest: unlisted stray file `refs/nvidia/{unlisted}` "
                                f"is not registered in `refs/nvidia/manifest.json`"
                            )
                        for missing in sorted(listed_set - disk_set):
                            errors.append(
                                f"manifest: listed file `refs/nvidia/{missing}` does not exist on disk"
                            )

    # Read every file on disk under refs/nvidia/: verify SHA-256, scan leakage, lint TOML.
    for rel in sorted(disk_files.keys()):
        fpath = disk_files[rel]
        full_rel = f"refs/nvidia/{rel}"
        raw = fpath.read_bytes()

        entry = manifest_entries.get(rel)
        if entry is not None:
            manifest_files_checked += 1
            actual_sha = hashlib.sha256(raw).hexdigest()
            expected_sha = entry.get("sha256")
            if isinstance(expected_sha, str) and _SHA256_RE.match(expected_sha):
                if actual_sha != expected_sha:
                    errors.append(
                        f"manifest: SHA-256 mismatch for `{full_rel}` "
                        f"(expected {expected_sha}, got {actual_sha})"
                    )
            if "bytes" in entry:
                expected_bytes = entry["bytes"]
                if not _is_strict_int(expected_bytes) or expected_bytes != len(raw):
                    errors.append(
                        f"manifest: byte size mismatch for `{full_rel}` "
                        f"(expected {expected_bytes!r}, got {len(raw)})"
                    )

        # Scan every UTF-8 text file for forbidden leakage markers.
        if b"\x00" not in raw:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = None
            if text is not None:
                errors.extend(scan_text_for_leakage(text, full_rel))

        # Parse and lint any *.toml ISA spec file.
        if rel.lower().endswith(".toml"):
            forms_count, toml_errors = lint_isa_toml_bytes(raw, full_rel)
            toml_forms_checked += forms_count
            errors.extend(toml_errors)

    return True, manifest_files_checked, toml_forms_checked, errors


def run_audit(repo_root: Path, require_manifest: bool = False) -> AuditReport:
    """Run all NV00 hygiene and provenance checks against `repo_root`."""
    resolved = repo_root.resolve()
    errors: List[str] = []

    tracked_count, tracked_errors = check_tracked_files(resolved)
    errors.extend(tracked_errors)

    probes_count, gitignore_errors = check_gitignore_guards(resolved)
    errors.extend(gitignore_errors)

    refs_present, manifest_count, forms_count, refs_errors = check_refs_nvidia(
        resolved, require_manifest=require_manifest
    )
    errors.extend(refs_errors)

    return AuditReport(
        repo=resolved,
        tracked_files_checked=tracked_count,
        gitignore_probes_checked=probes_count,
        refs_nvidia_present=refs_present,
        manifest_files_checked=manifest_count,
        toml_forms_checked=forms_count,
        errors=tuple(errors),
    )


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="NV00 clean-room hygiene, .gitignore guard, and provenance manifest audit."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=_default_repo_root(),
        help="Path to the repository root (default: parent of tools/).",
    )
    parser.add_argument(
        "--require-manifest",
        action="store_true",
        help="Fail if refs/nvidia/ or refs/nvidia/manifest.json does not exist.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report.",
    )
    args = parser.parse_args(argv)

    report = run_audit(args.repo, require_manifest=args.require_manifest)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    elif report.ok:
        refs_summary = (
            f"refs/nvidia={report.manifest_files_checked} files, {report.toml_forms_checked} ISA forms"
            if report.refs_nvidia_present
            else "refs/nvidia=absent (skipped)"
        )
        print(
            f"NV00 hygiene PASS: tracked_files={report.tracked_files_checked}, "
            f"gitignore_probes={report.gitignore_probes_checked}, {refs_summary}"
        )
    else:
        print(
            f"NV00 hygiene FAIL ({len(report.errors)} error(s)):",
            file=sys.stderr,
        )
        for err in report.errors:
            print(f"  - {err}", file=sys.stderr)

    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
