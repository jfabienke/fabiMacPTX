#!/usr/bin/env python3
"""Export the checked gfx950 corpus for physical differential validation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import corpus


def export(directory, out, cli, baseline, *, compare=False):
    reference = json.loads(corpus.REPORT.read_text())
    index = corpus.inventory(cli, directory, "gfx950", json.loads(corpus.PIN.read_text()))
    jobs = corpus.fixtures(directory, index)
    signature = corpus.sha("\n".join(sorted(j[1] for j in jobs)).encode())
    if signature != reference["fixture_sha256"] or len(jobs) != 744 or len(index) != 634:
        raise ValueError("unexpected corpus")
    prior = {r["id"]: r for r in map(json.loads, baseline.read_text().splitlines())
             if r["target"] == "gfx950" and r["passed"]}
    out.mkdir()

    def capture(pair):
        j, (key, identity, body, printf) = pair
        row = index[key]
        case = json.loads(body)
        extra = corpus.additional_checks(row["entry"], case)
        if extra:
            digest = corpus.sha(json.dumps(extra, sort_keys=True, allow_nan=False).encode())
            if digest != reference["supplemental_checks"][identity] or extra.keys() & case.keys():
                raise ValueError(key)
            case.update(extra)
        path = out / f"{j:03}"
        args = [cli, "amd", "eval", directory / row["file"], "--entry", row["entry"],
                "--target", "gfx950", "--case", "-", "--hardware-fixture", path]
        if not row["bytes"]:
            args.append("--reusable")
        if compare:
            args.extend(["--compose", "compare"])
        p = subprocess.run(args, text=True, capture_output=True, input=json.dumps(case), timeout=600)
        if p.returncode:
            print(j, key, p.stderr[:300], flush=True)
            return None
        r = json.loads(p.stdout)
        if (not r["ok"] or r["specialized"] or not r["simulated"] or r["required_grid"] is not None
                or r["hsaco_fnv1a64"] != prior[identity]["hsaco_fnv1a64"]
                or prior[identity]["key"] != key or (printf is not None and r["printf"] != printf)):
            raise ValueError((key, j))

        def files(folder):
            return {f.name: corpus.sha(f.read_bytes()) for f in sorted(folder.iterdir())}

        item = dict(index=j, key=key, id=identity)
        if compare:
            plan = r["composition"]
            if plan != prior[identity]["composition"]:
                raise ValueError((key, j, "composition changed"))
            item.update(variants=[], block=prior[identity]["block"], mode=prior[identity]["mode"])
            for i, variant in enumerate(plan["candidates"]):
                if plan.get("status") != "decoded_pass":
                    raise ValueError((key, j, "missing comparison"))
                folder = out / f"{744 + 2*j + i:03}"
                (path / f"candidate-{i}").rename(folder)
                item["variants"].append(dict(index=int(folder.name), variant=variant["id"],
                                             files=files(folder), fnv=variant["fnv1a64"]))
            item["fnv"] = r["hsaco_fnv1a64"]
        return dict(item, files=files(path))

    with ThreadPoolExecutor(10) as pool:
        cases = list(pool.map(capture, enumerate(jobs)))
    if None in cases:
        raise ValueError("incomplete export")
    (out / "manifest.json").write_text(json.dumps(dict(signature=signature, cases=cases)))


def package(out):
    for name in ("hip_runtime.py", "hip_probe.cpp", "corpus_launch.cpp", "run_corpus.py"):
        shutil.copyfile(HERE / name, out / name)
    archive = out.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz", compresslevel=2) as tar:
        tar.add(out, arcname="corpus")
    print(archive, corpus.sha(archive.read_bytes()))


if __name__ == "__main__":
    target = corpus.ROOT / "target"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=target / "hip-corpus")
    parser.add_argument("--baseline", type=Path, default=target / "amd-general.jsonl")
    args = parser.parse_args()
    export(target / "cuda-corpus", args.out, target / "release/fabimacptx", args.baseline)
    package(args.out)
