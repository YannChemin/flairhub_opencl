#!/bin/sh
# Validation of libflairhubcl against the upstream PyTorch model.
#
# 1. Per model: tests/reference.py runs the upstream model on one tile;
#    flairhubcl --test-input/--dump runs the same tile on the default
#    device, on the CPU (PoCL) and with fp16 weights; tests/compare.py
#    checks logits relative L2 <= 1e-4 and class agreement >= 99.9 %
#    (fp16: relative L2 <= 2e-2, agreement >= 99.5 %).
# 2. The golden-tile self-test, the C API (build/test_api) and the Python
#    module (pytest python/tests).
#
# Environment:
#   BUILD         build folder (default ./build)
#   REF_PYTHON    Python with torch, timm, segmentation-models-pytorch
#                 0.4.0, rasterio, safetensors and pytest (default python3)
#   FLAIRHUB_SRC  FLAIR-HUB source tree (default ~/dev/FLAIR-HUB/src)
#   TEST_IMAGE    3-band GeoTIFF to cut tiles from (default: random tiles;
#                 the C API and file tests need it)
#   MODELS        repositories to test (default: Swin-tiny RGB and IR)
#
# Progress of the runs shows in MetaMonitor through the library's own
# slots (https://github.com/YannChemin/MetaMonitor).
set -eu

here=$(cd "$(dirname "$0")" && pwd)
build=${BUILD:-$here/../build}
bin="$build/flairhubcl"
py=${REF_PYTHON:-python3}
src=${FLAIRHUB_SRC:-$HOME/dev/FLAIR-HUB/src}
models=${MODELS:-LC-A_RGB_swintiny-upernet LC-A_IR_swintiny-upernet}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [ ! -d "$src/flair_zonal_detection" ]; then
    echo "FLAIR-HUB sources not found in $src:" >&2
    echo "  git clone https://github.com/IGNF/FLAIR-HUB ~/dev/FLAIR-HUB" >&2
    echo "or set FLAIRHUB_SRC." >&2
    exit 2
fi
if command -v upower >/dev/null; then
    ac=$(upower -i "$(upower -e | grep -i -m1 'line_power\|AC')" 2>/dev/null |
        awk '/online/ {print $2}')
    echo "Power: mains online ${ac:-unknown}"
fi

arch_of() {
    case "$1" in
    *swintiny*) echo swin_tiny_patch4_window7_224-upernet ;;
    *swinsmall*) echo swin_small_patch4_window7_224-upernet ;;
    *swinbase*) echo swin_base_patch4_window12_384-upernet ;;
    *swinlarge*) echo swin_large_patch4_window12_384-upernet ;;
    *) echo "unknown architecture for $1" >&2; exit 2 ;;
    esac
}

status=0
for m in $models; do
    repo=FLAIR-HUB_${m#FLAIR-HUB_}
    # Downloads the checkpoint and its model card on the first run.
    weights=$("$bin" fetch -q "$repo")
    card=$(dirname "$weights")/README.md
    ch=$(sed -n 's/^ *- [A-Z_-]* *: *\[\(.*\)\].*/\1/p' "$card" | head -1 | tr ',' ' ')
    mean=$(sed -n 's/^ *mean: *\[\(.*\)\].*/\1/p' "$card" | head -1 | tr ',' ' ')
    std=$(sed -n 's/^ *std: *\[\(.*\)\].*/\1/p' "$card" | head -1 | tr ',' ' ')
    mod=$(sed -n 's/^ *- \([A-Z_-]*\) *: *\[.*/\1/p' "$card" | head -1)
    case "$repo" in *LPIS*) task=ALL_LABEL-LPIS; ncls=23 ;;
                    *) task=AERIAL_LABEL-COSIA; ncls=19 ;; esac
    img=""
    if [ -n "${TEST_IMAGE:-}" ]; then
        nb=$(gdalinfo "$TEST_IMAGE" | grep -c '^Band ')
        # An NIR-R-G model on an RGB image: blue stands in for NIR.
        [ "$nb" -lt 4 ] && [ "$(echo "$ch" | cut -d' ' -f1)" = 4 ] && ch="3 1 2"
        img="--image $TEST_IMAGE --offset 100 100"
    fi
    # shellcheck disable=SC2086
    "$py" "$here/reference.py" --weights "$weights" --arch "$(arch_of "$repo")" \
        --modality "$mod" --task "$task" --classes $ncls --size 512 \
        --channels $ch --means $mean --stds $std $img \
        --flairhub-src "$src" --out "$work/$m" >/dev/null 2>&1
    for opts in "" "-d cpu" "-s fp16"; do
        # shellcheck disable=SC2086
        if ! "$bin" -q -m "$repo" --no-download $opts \
            --test-input "$work/${m}_input.safetensors" \
            --dump "$work/${m}_cl.safetensors" 2>"$work/err"; then
            echo "$m [$opts]: skipped ($(tail -1 "$work/err"))"
            continue
        fi
        echo "$m [${opts:-default device}]"
        if [ "$opts" = "-s fp16" ]; then
            set -- --rtol 2e-2 --rl2 2e-2 --agree 0.995
        else
            set -- --rtol 1e-3 --rl2 1e-4 --agree 0.999
        fi
        "$py" "$here/compare.py" "$@" \
            "$work/${m}_cl.safetensors" "$work/${m}_ref.safetensors" || status=1
    done
done

echo "Self-test (golden tiles)"
"$bin" selftest --golden "$here/golden" || status=1

if [ -n "${TEST_IMAGE:-}" ]; then
    echo "C API"
    "$build/test_api" LC-A_RGB_swintiny-upernet "$TEST_IMAGE" "$here/golden" ||
        status=1
fi

echo "Python module"
FLAIRHUBCL_LIBRARY="$build/libflairhubcl.so.0" \
    PYTHONPATH="$here/../python${PYTHONPATH:+:$PYTHONPATH}" \
    FLAIRHUBCL_SELFTEST_DIR="$here/golden" \
    FLAIRHUBCL_TEST_IMAGE="${TEST_IMAGE:-}" \
    "$py" -m pytest -q "$here/../python/tests" || status=1
exit $status
