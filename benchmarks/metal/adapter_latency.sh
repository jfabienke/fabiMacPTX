#!/bin/bash
# Paired live comparison on the qualified test Mac. Build the clients and
# .airpack offline before running this script. It never sets live opt-ins.
set -euo pipefail
if [[ ${FABIMACPTX_LIVE_GO:-} != 1 || ${FABIMACPTX_HOST_ALLOW:-} != Mac13,2 ]]; then
    echo "Dedicated Mac13,2 approvals required." >&2
    exit 2
fi
summary=()
case "${1:-}" in
    --large)
        [[ $# == 6 ]] || { echo "Usage: $0 --large apple-client baseline-client kir-client library.metallib new-results.jsonl" >&2; exit 2; }
        variants=(metal baseline mapped split)
        summary=(--large)
        set -- "$2" "$4" "$5" "$3" "$6"
        ;;
    --mapped)
        [[ $# == 5 ]] || { echo "Usage: $0 --mapped apple-client kir-client library.metallib new-results.jsonl" >&2; exit 2; }
        variants=(metal air capture mapped)
        summary=(--mapped)
        set -- "$2" "$3" "$4" - "$5"
        ;;
    --groups)
        [[ $# == 3 ]] || { echo "Usage: $0 --groups kir-client new-results.jsonl" >&2; exit 2; }
        variants=(separate grouped)
        summary=(--groups)
        set -- - "$2" - - "$3"
        ;;
    *)
        if [[ $# -lt 5 || $# -gt 7 || ( $# == 7 && ${7:-} != --capture ) ]]; then
            echo "Usage: $0 apple-client kir-client library.metallib companion.airpack new-results.jsonl [prior-resident-client [--capture]]" >&2
            exit 2
        fi
        variants=(metal air bin pack)
        ;;
esac
[[ ! -e $5 ]] || { echo "Output already exists" >&2; exit 1; }
health() {
    ioreg -r -c AGXAccelerator -d 1 -w 0 | sed -n 's/.*"recoveryCount"=\([0-9][0-9]*\).*/\1/p'
}
initial=$(health)
[[ $initial =~ ^[0-9]+$ ]] || { echo "Cannot confirm GPU health" >&2; exit 1; }
if [[ $# -ge 6 ]]; then
    [[ -x $6 ]] || { echo "Missing prior resident client" >&2; exit 1; }
    variants=(metal air prior pack)
    summary=(--paired-replay)
    if [[ $# == 7 ]]; then
        variants=(metal prior air capture)
        summary=(--warm-replay)
    fi
fi
for trial in 1 2 3 4; do
    for ((i=0; i<${#variants[@]}; i++)); do
        variant=${variants[$(((trial + i - 1) % ${#variants[@]}))]}
        case "$variant" in
            metal) args=("$1" --mode apple --metallib "$3") ;;
            air)   args=("$2" --mode replay --air benchmarks/cuda/workloads/scaling.ll) ;;
            prior) args=("$6" --mode replay --air benchmarks/cuda/workloads/scaling.ll) ;;
            capture) args=("$2" --mode replay --air benchmarks/cuda/workloads/scaling.ll --capture) ;;
            baseline) args=("$4" --mode replay --air benchmarks/cuda/workloads/scaling.ll --mapped) ;;
            split) args=("$2" --mode replay --air benchmarks/cuda/workloads/scaling.ll --mapped --split) ;;
            mapped) args=("$2" --mode replay --air benchmarks/cuda/workloads/scaling.ll --mapped) ;;
            separate|grouped)
                args=("$2" --mode replay --air benchmarks/cuda/workloads/scaling.ll --mapped --group 8)
                if [[ $variant == separate ]]; then args+=(--separate); fi
                ;;
            bin)   args=("$2" --mode replay --metallib "$3") ;;
            pack)  args=("$2" --mode replay --metallib "$3" --air-pack "$4") ;;
        esac
        echo "Round $trial, $variant" >&2
        python3 -B benchmarks/metal/adapter_cases.py "${args[@]}" --full --latency --reps 21 |
            python3 -B -c 'import json, sys
for line in sys.stdin:
    print(json.dumps(dict(json.loads(line), variant=sys.argv[1], round=int(sys.argv[2])),separators=(",",":")))' "$variant" "$trial" >> "$5"
        [[ $(health) == "$initial" ]] || { echo "GPU recovery changed" >&2; exit 1; }
    done
done
echo "Recovery count held at $initial" >&2
python3 -B benchmarks/metal/adapter_latency.py "$5" ${summary[@]+"${summary[@]}"}
