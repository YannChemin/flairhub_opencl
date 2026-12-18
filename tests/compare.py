#!/usr/bin/env python3
"""Compare a flairhubcl --dump file with the PyTorch reference.

For every tensor of the dump: maximum absolute difference, relative error
(maximum difference over the maximum magnitude of the reference), relative
L2 error and, for logits, the share of pixels whose class (argmax) agrees.
Exits non-zero when a feature map exceeds --rtol, logits exceed --rl2, or
the class agreement is below --agree.
"""

import argparse
import sys

import numpy as np
from safetensors.numpy import load_file


def main():
    """Print the per-tensor comparison and return the exit status."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dump")
    p.add_argument("ref")
    p.add_argument(
        "--rtol",
        type=float,
        default=1e-3,
        help="maximum relative error of the feature maps",
    )
    p.add_argument(
        "--rl2",
        type=float,
        default=1e-4,
        help="maximum relative L2 error of the logits",
    )
    p.add_argument("--agree", type=float, default=0.999, help="minimum class agreement")
    a = p.parse_args()

    got, ref = load_file(a.dump), load_file(a.ref)
    ok = True
    for name, g in got.items():
        r = ref[name]
        if g.shape != r.shape:
            print(f"{name}: shape {g.shape} vs reference {r.shape}")
            ok = False
            continue
        diff = np.abs(g.astype(np.float64) - r)
        rel = diff.max() / max(np.abs(r).max(), 1e-30)
        rl2 = np.linalg.norm(diff) / max(np.linalg.norm(r.astype(np.float64)), 1e-30)
        line = (
            f"{name:28s} {g.shape!s:18s} max|d| {diff.max():.3e} "
            f"rel {rel:.3e} relL2 {rl2:.3e}"
        )
        if name.startswith("logits."):
            agree = np.mean(g.argmax(-1) == r.argmax(-1))
            line += f"  class agreement {100 * agree:.4f} %"
            bad = rl2 > a.rl2 or agree < a.agree
        else:
            bad = rel > a.rtol
        print(line + ("  FAIL" if bad else ""))
        ok = ok and not bad
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
