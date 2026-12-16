"""Read installed driver manifests and count direct protocol calls in the Metal clients."""
import json
import plistlib
import re
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
CLIENTS = {
    HERE / "metal.m": ("main", "compile"),
    HERE.parent / "cuda" / "scaling_metal.m": ("main", "build"),
}


def manifests(root, suffix):
    """Include nested plug-ins, with both flat and Contents bundle layouts."""
    for path in sorted(root.rglob("Info.plist")):
        bundle = path.parent
        if bundle.name == "Contents":
            bundle = bundle.parent
        if bundle.suffix == suffix:
            yield bundle, plistlib.loads(path.read_bytes())


def inventory(root, suffix):
    # Count declarations, including architecture variants, independent of activation.
    total = personalities = companions = candidates = named = 0
    providers = []
    for bundle, info in manifests(root, suffix):
        total += 1
        if "GPUCompanionBundles" in info or "GPUOptionalCompanionBundles" in info:
            companions += 1
        entries = [p for key, group in info.items()
                   if key == "IOKitPersonalities" or key.startswith("IOKitPersonalities_")
                   for p in group.values()]
        personalities += len(entries)
        selected = [p for p in entries if p.get("IOMatchCategory") == "IOAccelerator"
                    or "MetalPluginName" in p or "MetalPluginClassName" in p]
        if selected:
            providers.append(str(bundle.relative_to(root)))
        candidates += len(selected)
        named += sum("MetalPluginName" in p for p in selected)
    if not total:
        raise ValueError(f"No {suffix} manifests in {root}")
    return dict(manifests=total, personalities=personalities, candidates=candidates,
                named=named, companions=companions, providers=providers)


def calls(node):
    """Clang lowers property reads to messages. Count only id<MTL...> receivers."""
    children = node.get("inner", [])
    if node.get("kind") == "ObjCMessageExpr" and node.get("receiverKind") == "instance":
        receiver = children[0]["type"]
        qual = receiver.get("desugaredQualType") or receiver["qualType"]
        match = re.fullmatch(r"id<(MTL\w+)>(?: _\w+)?", qual)
        if match:
            yield match[1], node["selector"]
    for child in children:
        yield from calls(child)


def client_calls(source, function):
    # Clang's substring filter may emit multiple adjacent JSON documents.
    output = subprocess.check_output([
        "xcrun", "clang", "-fobjc-arc", "-fsyntax-only", "-Xclang", "-ast-dump=json",
        "-Xclang", "-ast-dump-filter", "-Xclang", function, str(source),
    ], text=True)
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(output):
        if output[pos].isspace():
            pos += 1
            continue
        node, pos = decoder.raw_decode(output, pos)
        if (node.get("kind") == "FunctionDecl" and node.get("name") == function
                and node["loc"].get("file") == str(source)
                and any(n["kind"] == "CompoundStmt" for n in node["inner"])):
            return set(calls(node))
    raise ValueError(f"Missing definition of {function} in {source}")


def main():
    for folder, suffix in (("Extensions", ".kext"), ("DriverExtensions", ".dext")):
        print(folder, json.dumps(inventory(Path("/System/Library") / folder, suffix)))
    combined = set()
    for source, functions in CLIENTS.items():
        pairs = set().union(*(client_calls(source, fn) for fn in functions))
        if not pairs:
            raise ValueError(f"No Metal protocol calls in {source}")
        print(source.name, len(pairs))
        combined.update(pairs)
    print("Combined protocol/selector pairs", len(combined))
    for protocol in sorted({p for p, _ in combined}):
        names = sorted(name for p, name in combined if p == protocol)
        print(protocol, len(names), *names)


if __name__ == "__main__":
    main()
