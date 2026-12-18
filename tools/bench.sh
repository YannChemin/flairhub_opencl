#!/bin/sh
# Time flairhubcl end to end on one image, per device, and log the power
# state with every timing (benchmarks on battery are not comparable).
#
# Usage: tools/bench.sh IMAGE [MODEL] [extra flairhubcl options...]
# Environment: BUILD (default ./build), DEVICES (default "gpu cpu"),
#              PRECISIONS (default "fp32 fp16"), LOG (default bench.log).
#
# Progress of each run shows in MetaMonitor through the library's own
# slot (https://github.com/YannChemin/MetaMonitor).
#
# SPDX-License-Identifier: Unlicense
set -eu

[ $# -ge 1 ] || { echo "usage: $0 IMAGE [MODEL] [options...]" >&2; exit 2; }
img=$1
model=${2:-LC-A_RGB_swintiny-upernet}
[ $# -ge 2 ] && shift 2 || shift 1
here=$(cd "$(dirname "$0")/.." && pwd)
bin=${BUILD:-$here/build}/flairhubcl
log=${LOG:-bench.log}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

power() {
    if ! command -v upower >/dev/null; then
        echo "power unknown"
        return
    fi
    ac=$(upower -i "$(upower -e | grep -i -m1 'line_power\|AC')" 2>/dev/null |
        awk '/online/ {print $2}')
    bat=$(upower -i "$(upower -e | grep -m1 BAT)" 2>/dev/null |
        awk '/percentage/ {print $2}')
    prof=$(powerprofilesctl get 2>/dev/null || echo unknown)
    echo "mains=${ac:-unknown} battery=${bat:-none} profile=$prof"
}

state=$(power)
case "$state" in *mains=no*)
    echo "warning: on battery; timings are not comparable ($state)" >&2 ;;
esac
"$bin" fetch -q "$model" >/dev/null
for d in ${DEVICES:-gpu cpu}; do
    for p in ${PRECISIONS:-fp32 fp16}; do
        t0=$(date +%s.%N)
        if "$bin" -q -m "$model" -i "$img" -o "$out" -d "$d" -s "$p" \
            --no-download "$@" 2>"$out/err"; then
            t=$(echo "$(date +%s.%N) - $t0" | bc)
            res="$(printf '%.2f' "$t") s"
        else
            res="failed: $(tail -1 "$out/err")"
        fi
        line="$(date -Iseconds) $model $(basename "$img") device=$d $p $* : $res [$(power)]"
        echo "$line"
        echo "$line" >>"$log"
    done
done
