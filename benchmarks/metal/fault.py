"""Correlate a local macOS GPU event with same-dispatch GPU VA ranges offline."""
import argparse
import json
from pathlib import Path


def read_fault(text):
    # An IPS file may start with a separate single-line metadata object.
    report, end = json.JSONDecoder().raw_decode(text.lstrip())
    rest = text.lstrip()[end:].strip()
    if rest:
        report = json.loads(rest)
    return report["analysis"]["bif0_fault"]


def describe(fault, mappings):
    address = fault["address"]
    unit = fault["requestor"]
    if type(address) is not int or not 0 <= address < 1 << 64:
        raise ValueError("invalid fault address")
    if type(unit) is not int or type(fault["is_read"]) is not bool:
        raise ValueError("invalid requestor or access direction")
    result = {
        "address": hex(address),
        "access": "read" if fault["is_read"] else "write",
        "page_16k": hex(address & ~0x3fff),
        "offset_in_page": hex(address & 0x3fff),
        "requestor": hex(unit),
        # See README for the G13 comparison and the unconfirmed macOS numbering.
        "asahi_g13_hint": "dCDM_KS(1)" if unit == 0xa3 else None,
        "ranges": {},
    }
    for name, base, size in mappings:
        if name in result["ranges"] or base < 0 or size <= 0 or base + size > 1 << 64:
            raise ValueError(f"duplicate or invalid mapping {name}")
        result["ranges"][name] = {
            "contains_address": base <= address < base + size,
            "offset_from_base": hex(address - base),
            "offset_from_end": hex(address - (base + size)),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--mapping", action="append", nargs=3, default=[],
                        metavar=("NAME", "GPU_VA", "BYTES"))
    args = parser.parse_args()
    try:
        fault = read_fault(args.report.read_text())
        mappings = [(name, int(base, 0), int(size, 0)) for name, base, size in args.mapping]
        print(json.dumps(describe(fault, mappings), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
