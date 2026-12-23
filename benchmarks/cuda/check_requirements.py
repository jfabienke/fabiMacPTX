"""Audit per-entry Core reports independently of code generation and execution."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess


def audit(directory, cli):
    samples = Path(__file__).with_name("samples.txt").read_text().splitlines()
    totals = Counter()
    reasons = Counter()
    variants = Counter()
    for sample in samples:
        path = directory / ("cuda-samples_" + sample[:-3].replace("/", "_") + ".ptx")
        checked = json.loads(subprocess.check_output([cli, "check", path]))
        for kernel in checked["kernels"]:
            name = kernel["name"]
            proc = subprocess.run(
                [cli, "requirements", path, "--kernel", name, "--g13"], stdout=subprocess.PIPE
            )
            report = json.loads(proc.stdout)
            if (report["stage"] != "requirements" or report["kernel"] != name
                    or proc.returncode != int(not report["ok"])):
                raise ValueError(f"{path}:{name} invalid requirements report")
            ops = report["operations"]
            sites = [tuple(site) for op in ops for site in op["sites"]]
            if len(sites) != kernel["insts"] or len(set(sites)) != len(sites):
                raise ValueError(f"{path}:{name} missing or duplicate instruction sites")
            rejected = [op for op in ops if op["support"] == "unsupported"]
            issues = set(report["issues"]) | {op["reason"] for op in rejected}
            if report["ok"] == bool(issues):
                raise ValueError(f"{path}:{name} inconsistent support verdict")
            totals["entries"] += 1
            totals["instructions"] += len(sites)
            totals["observes_warp"] += report["logical_width"] == 32
            totals["possible_split_barrier"] += report["possible_split_barrier"]
            totals["profile_pass"] += report["ok"]
            reasons.update(issues)
            variants.update({op["op"] for op in rejected})
    return dict(totals, profile_pct=round(100 * totals["profile_pass"] / totals["entries"], 2),
                issue_entries=dict(sorted(reasons.items())),
                top_rejected_ops=sorted(variants.items(), key=lambda pair: (-pair[1], pair[0]))[:10])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.cli), indent=2))
