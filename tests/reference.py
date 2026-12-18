#!/usr/bin/env python3
"""PyTorch reference for flairhub_opencl --test-input / --dump.

Builds the model with the upstream FLAIR-HUB code
(flair_zonal_detection.model_utils.build_inference_model, i.e. timm Swin
plus segmentation_models_pytorch UperNet, weights loaded by
flair_hub.models.checkpoint.load_checkpoint), runs one normalised tile,
and writes:

- ``<out>_input.safetensors``: tensor ``x`` (C, S, S), the input of
  ``flairhub_opencl --test-input``;
- ``<out>_ref.safetensors``: ``features.0..3`` (h, w, C) and
  ``logits.<task>`` (S/4, S/4, classes), the layout of ``--dump``.

The tile is cut from an image (``--image``, bands ``--channels``,
normalised with ``--means``/``--stds``) or drawn at random.

Needs torch, timm, segmentation-models-pytorch 0.4.0, rasterio and the
FLAIR-HUB source tree (``--flairhub-src``).
"""

import argparse
import os
import sys

import numpy as np


def main():
    """Build the reference model, run it on one tile and save the tensors."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", required=True, help="checkpoint .safetensors")
    p.add_argument(
        "--arch",
        required=True,
        help="encoder-decoder, e.g. swin_tiny_patch4_window7_224-upernet",
    )
    p.add_argument("--modality", default="AERIAL_RGBI")
    p.add_argument("--task", default="AERIAL_LABEL-COSIA")
    p.add_argument("--classes", type=int, default=19)
    p.add_argument("--size", type=int, default=512, help="tile side")
    p.add_argument("--image", help="image to cut the tile from")
    p.add_argument(
        "--offset", type=int, nargs=2, default=(0, 0), metavar=("ROW", "COL")
    )
    p.add_argument("--channels", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--means", type=float, nargs="+")
    p.add_argument("--stds", type=float, nargs="+")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--flairhub-src", default=os.path.expanduser("~/FLAIR-HUB/src"))
    p.add_argument("--out", required=True, help="output prefix")
    a = p.parse_args()

    sys.path.insert(0, a.flairhub_src)
    import torch
    from flair_zonal_detection.model_utils import build_inference_model
    from safetensors.numpy import save_file

    nch = len(a.channels)
    if a.image:
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(a.image) as src:
            x = src.read(
                a.channels,
                window=Window(a.offset[1], a.offset[0], a.size, a.size),
                boundless=True,
                fill_value=0,
            ).astype(np.float64)
        for i in range(nch):
            x[i] = (x[i] - a.means[i]) / a.stds[i]
        x = x.astype(np.float32)
    else:
        x = (
            np.random.default_rng(a.seed)
            .standard_normal((nch, a.size, a.size))
            .astype(np.float32)
        )

    mods = [
        "AERIAL_RGBI",
        "AERIAL-RLT_PAN",
        "DEM_ELEV",
        "SPOT_RGBI",
        "SENTINEL2_TS",
        "SENTINEL1-ASC_TS",
        "SENTINEL1-DESC_TS",
    ]
    config = {
        "model_weights": a.weights,
        "monotemp_arch": a.arch,
        "multitemp_model_ref_date": "05-15",
        "modalities": {
            "inputs": {m: m == a.modality for m in mods},
            a.modality: {"channels": a.channels},
        },
        "tasks": [
            {
                "name": a.task,
                "active": True,
                "class_names": {i: str(i) for i in range(a.classes)},
            }
        ],
    }
    model = build_inference_model(config, {a.modality: a.size})

    with torch.no_grad():
        t = torch.from_numpy(x)[None]
        feats = model.encoders[a.modality].seg_model(t)
        dec = model.main_decoders[a.task].seg_model
        logits = dec.segmentation_head[0](dec.decoder(*feats))
        full, _ = model(
            {a.modality: t, a.task: torch.zeros(1, a.classes, a.size, a.size)}
        )

    out = {}
    for i, f in enumerate(feats[2:]):
        out[f"features.{i}"] = np.ascontiguousarray(f[0].permute(1, 2, 0).numpy())
    out[f"logits.{a.task}"] = np.ascontiguousarray(logits[0].permute(1, 2, 0).numpy())
    out[f"full.{a.task}"] = np.ascontiguousarray(full[a.task][0].numpy())
    save_file({"x": x}, a.out + "_input.safetensors")
    save_file(out, a.out + "_ref.safetensors")
    print(f"Wrote {a.out}_input.safetensors and {a.out}_ref.safetensors")


if __name__ == "__main__":
    main()
