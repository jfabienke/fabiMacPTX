"""One bounded launch to exercise masked code and the standalone module ABI."""
import argparse
import json
from pathlib import Path
import tempfile

from run import digest, execute


def probe(cli, live):
    # A single lane reads a constant and the final word of a by-value
    # argument, and stores one word. No loops or data-dependent indexing.
    steps = 192
    source = (""".version 8.0
.target sm_80
.address_size 64
.const .align 4 .u32 factor = 3;
.visible .entry module_probe(.param .align 4 .b8 data[128], .param .u64 dst) {
.reg .b64 %ptr;
.reg .b32 %x,%y;
ld.param.u64 %ptr,[dst];
ld.param.u32 %x,[data+124];
ld.const.u32 %y,[factor];
""" + "add.u32 %x,%x,%y;\n"*steps + """st.global.u32 [%ptr],%x;
ret;
}
""").encode()
    case = json.dumps(dict(
        block=[1, 1, 1], grid=[1, 1, 1], bufs={"z": {"zeros": 4}},
        params=[{"bytes": [0]*124 + [7, 0, 0, 0]}, {"buf": "z"}],
        check={"buf": "z", "u32": [7 + steps*3], "max_ulp": 0})).encode()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"module.ptx"
        path.write_bytes(source)
        cmd = [cli, "eval", path, "--case-json", case.decode(), "--g13", "--O2", "--fp", "strict"]
        result = execute(cmd)
        if not (result["ok"] and result["sim_ok"] and result["si_b"] > 1024
                and result["sim_ulp"] == result["max_ulp"] == 0):
            raise ValueError(result)
        if live:
            measured = execute(cmd + ["--live", "--iters", "5"])
            t = measured["live"]
            if not (measured["hash"] == result["hash"] and measured["ok"] and t["ok"]
                    and t["guards"] and t["rc_delta"] == t["live_ulp"] == t["mismatches"] == 0
                    and t["iters"] == 5 and t["p50_ns"] > 0):
                raise ValueError(measured)
            result = measured
        print(json.dumps(dict(ptx_sha256=digest(source), case_sha256=digest(case), **result)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=Path("target/release/fabimacptx"))
    parser.add_argument("--live", action="store_true", help="approved test Macs only")
    args = parser.parse_args()
    probe(args.cli, args.live)
