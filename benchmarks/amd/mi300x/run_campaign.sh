#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Execute only on an already provisioned, dedicated MI350X host.
set -euo pipefail
cd "$(dirname "$0")"
for program in python3 hipcc g++ timeout tar sha256sum; do
    command -v "$program" >/dev/null
done
if [[ -e results || -e results.tar.gz || -e campaign.log ]]; then
    echo "Use a fresh campaign directory to preserve previous results" >&2
    exit 1
fi
collect_results() {
    local rc=$?
    printf '%s\n' "$rc" > exit-code.txt
    local files=(exit-code.txt campaign.log campaign.json)
    if [[ -d results ]]; then files+=(results); fi
    tar -czf results.tar.gz "${files[@]}"
    sha256sum results.tar.gz > results.sha256
    exit "$rc"
}
trap collect_results EXIT
timeout --kill-after=30s 45m python3 -B -u campaign.py live 2>&1 | tee campaign.log
test -s results/complete.json
