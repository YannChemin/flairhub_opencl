#!/usr/bin/env python3
"""Make the golden tiles of ``flairhubcl selftest``.

For each model, runs the upstream PyTorch model (``tests/reference.py``) on
one tile of an image and writes ``<out>/<repo>.safetensors`` with the
normalised tile ``x`` (C, S, S) and the 1/4-scale logits ``logits.<task>``
(NHWC). Needs a Python with torch, timm, segmentation-models-pytorch 0.4.0,
rasterio and safetensors, the FLAIR-HUB sources and the downloaded weights.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile

from safetensors.numpy import load_file, save_file

ARCH = {
    "swintiny": "swin_tiny_patch4_window7_224-upernet",
    "swinsmall": "swin_small_patch4_window7_224-upernet",
    "swinbase": "swin_base_patch4_window12_384-upernet",
    "swinlarge": "swin_large_patch4_window12_384-upernet",
}


def card_values(card):
    """Return modality, channels, means and stds from a model card."""
    with open(card, encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"- ([A-Z_-]+)\s*:\s*\[([^\]]*)\]", text)
    mean = re.search(r"mean:\s*\[([^\]]*)\]", text)
    std = re.search(r"std:\s*\[([^\]]*)\]", text)
    nums = lambda s: [float(v) for v in s.split(",")]
    return (
        m.group(1),
        [int(v) for v in nums(m.group(2))],
        nums(mean.group(1)),
        nums(std.group(1)),
    )


def main():
    """Write one golden file per model."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "models",
        nargs="+",
        help="repositories, e.g. FLAIR-HUB_LC-A_IR_swintiny-upernet",
    )
    p.add_argument("--image", required=True, help="image to cut the tile from")
    p.add_argument(
        "--bands",
        type=int,
        nargs="+",
        help="image bands to use instead of the card's (an RGB image for an IR model)",
    )
    p.add_argument("--offset", type=int, nargs=2, default=(300, 400))
    p.add_argument("--size", type=int, default=256)
    p.add_argument(
        "--models-dir",
        default=os.environ.get(
            "FLAIRHUBCL_MODELS", os.path.expanduser("~/models/flair-hub")
        ),
    )
    p.add_argument(
        "--flairhub-src",
        default=os.environ.get(
            "FLAIRHUB_SRC", os.path.expanduser("~/dev/FLAIR-HUB/src")
        ),
    )
    p.add_argument(
        "--out",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "tests", "golden"
        ),
    )
    a = p.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(a.out, exist_ok=True)
    for repo in a.models:
        repo = "FLAIR-HUB_" + repo.removeprefix("IGNF/").removeprefix("FLAIR-HUB_")
        weights = os.path.join(a.models_dir, repo, repo + ".safetensors")
        modality, channels, mean, std = card_values(
            os.path.join(a.models_dir, repo, "README.md")
        )
        arch = next(v for k, v in ARCH.items() if k in repo)
        task, ncls = (
            ("ALL_LABEL-LPIS", 23) if "LPIS" in repo else ("AERIAL_LABEL-COSIA", 19)
        )
        with tempfile.TemporaryDirectory() as tmp:
            prefix = os.path.join(tmp, "g")
            cmd = [
                sys.executable,
                os.path.join(here, "..", "tests", "reference.py"),
                "--weights",
                weights,
                "--arch",
                arch,
                "--modality",
                modality,
                "--task",
                task,
                "--classes",
                str(ncls),
                "--size",
                str(a.size),
                "--image",
                a.image,
                "--offset",
                *map(str, a.offset),
                "--channels",
                *map(str, a.bands or channels),
                "--means",
                *map(str, mean),
                "--stds",
                *map(str, std),
                "--flairhub-src",
                a.flairhub_src,
                "--out",
                prefix,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            x = load_file(prefix + "_input.safetensors")["x"]
            ref = load_file(prefix + "_ref.safetensors")
            out = {"x": x}
            out.update({k: v for k, v in ref.items() if k.startswith("logits.")})
            path = os.path.join(a.out, repo + ".safetensors")
            save_file(
                out,
                path,
                metadata={
                    "repo": repo,
                    "image": os.path.basename(a.image),
                    "offset": f"{a.offset[0]},{a.offset[1]}",
                },
            )
            print(path)


if __name__ == "__main__":
    main()
