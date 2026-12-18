"""Tests of the flairhubcl Python module.

They reuse the golden tiles of ``tests/golden`` (PyTorch logits of the
upstream model) and need the Swin-tiny weights downloaded
(``flairhubcl fetch LC-A_RGB_swintiny-upernet LC-A_IR_swintiny-upernet``).
``FLAIRHUBCL_TEST_IMAGE`` names a 3-band GeoTIFF for the file tests; they
are skipped without it. ``FLAIRHUBCL_TEST_DEVICE`` picks the device.

SPDX-License-Identifier: Unlicense
"""

import os
import pathlib

import flairhubcl
import numpy as np
import pytest

GOLDEN = pathlib.Path(
    os.environ.get(
        "FLAIRHUBCL_SELFTEST_DIR",
        pathlib.Path(__file__).resolve().parents[2] / "tests" / "golden",
    )
)
IMAGE = os.environ.get("FLAIRHUBCL_TEST_IMAGE")
DEVICE = os.environ.get("FLAIRHUBCL_TEST_DEVICE")
RGB = "FLAIR-HUB_LC-A_RGB_swintiny-upernet"


def _golden():
    return sorted(GOLDEN.glob("*.safetensors"))


def _downloaded(repo):
    try:
        return flairhubcl.weights_status(repo) == 1
    except flairhubcl.Error:
        return False


@pytest.fixture(scope="module", params=["fp32", "fp16"])
def ctx(request):
    with flairhubcl.Context(
        device=DEVICE, precision=request.param, metamonitor=False
    ) as c:
        yield c


@pytest.fixture(scope="module")
def ctx32():
    with flairhubcl.Context(device=DEVICE, metamonitor=False) as c:
        yield c


@pytest.fixture(scope="module")
def rgb(ctx32):
    if not _downloaded(RGB):
        pytest.skip(f"{RGB} not downloaded")
    return ctx32.load(RGB, download=False)


def test_version():
    assert flairhubcl.abi_version() == flairhubcl.ABI_VERSION
    assert flairhubcl.version().count(".") == 2


def test_models_list():
    models = flairhubcl.models()
    assert len(models) == 23
    assert sum(m["supported"] for m in models) == 12


def test_unsupported_model():
    with pytest.raises(flairhubcl.Error) as e:
        flairhubcl.weights_status("LC-G_utae")
    assert e.value.status == "FHCL_EUNSUPPORTED"


def test_offline(monkeypatch, tmp_path):
    monkeypatch.setenv("FLAIRHUBCL_OFFLINE", "1")
    assert flairhubcl.offline()
    with pytest.raises(flairhubcl.Error) as e:
        flairhubcl.fetch("LC-A_RGB_swinlarge-upernet", models_dir=str(tmp_path))
    assert e.value.status == "FHCL_EOFFLINE"


def test_list_devices():
    devices = flairhubcl.list_devices()
    assert devices and {"device", "profile"} <= set(devices[0])


@pytest.mark.parametrize("golden", _golden(), ids=lambda p: p.stem)
def test_golden(ctx, golden, tmp_path):
    """Logits match PyTorch: relative L2 <= 1e-4 (fp32) and the classes
    agree on 99.9 % of the pixels (99.5 % with fp16 weights)."""
    from safetensors.numpy import load_file

    repo = golden.stem
    if not _downloaded(repo):
        pytest.skip(f"{repo} not downloaded")
    ref = load_file(golden)
    with ctx.load(repo, download=False) as m:
        out = tmp_path / "dump.safetensors"
        m.dump_tile(ref["x"], str(out))
        got = load_file(out)
    fp16 = ctx.precision == "fp16"
    for key, r in ref.items():
        if not key.startswith("logits."):
            continue
        g = got[key].astype(np.float64)
        rl2 = np.linalg.norm(g - r) / np.linalg.norm(r)
        agree = np.mean(g.argmax(-1) == r.argmax(-1))
        assert rl2 <= (2e-2 if fp16 else 1e-4), f"{key}: relative L2 {rl2:.2e}"
        assert agree >= (0.995 if fp16 else 0.999), f"{key}: agreement {agree:.4%}"


def test_model_info(rgb):
    info = rgb.info
    assert info["window"] == 7 and info["in_channels"] == 3 and info["card"]
    assert rgb.input["channels"] == [1, 2, 3]
    names = rgb.classes["AERIAL_LABEL-COSIA"]
    assert names[0][0] == "building" and names[0][1] is not None


def test_bad_tile_keeps_model(rgb):
    x = np.zeros((3, 100, 100), np.uint8)
    with pytest.raises(flairhubcl.Error) as e:
        rgb.predict(x, size=100)
    assert e.value.status == "FHCL_EINVAL"
    assert rgb.predict(x)["AERIAL_LABEL-COSIA"].shape == (256, 256)


def test_views_and_copies(rgb):
    x = np.random.default_rng(0).integers(0, 255, (3, 256, 256), dtype=np.uint8)
    view = rgb.predict(x, output="class_prob")["AERIAL_LABEL-COSIA"]
    copy = rgb.predict(x, output="class_prob", copy=True)["AERIAL_LABEL-COSIA"]
    assert view.shape == (19, 256, 256)
    assert np.array_equal(view, copy)
    # The probabilities of a pixel sum to about 255.
    assert abs(int(view[:, 10, 10].sum()) - 255) <= 19


def test_two_contexts(rgb):
    x = np.random.default_rng(1).integers(0, 255, (3, 256, 256), dtype=np.uint8)
    with flairhubcl.Context(device=DEVICE, metamonitor=False) as c2:
        m2 = c2.load(RGB, download=False)
        assert np.array_equal(
            rgb.predict(x)["AERIAL_LABEL-COSIA"], m2.predict(x)["AERIAL_LABEL-COSIA"]
        )


def test_progress_callback(ctx32):
    if not _downloaded(RGB):
        pytest.skip(f"{RGB} not downloaded")
    seen = []
    with flairhubcl.Context(
        device=DEVICE, metamonitor=False, progress=lambda f, s: seen.append(f)
    ) as c:
        c.load(RGB, download=False).predict(np.zeros((3, 256, 256), np.uint8))
    assert seen and seen[-1] == 1.0
    assert all(0 <= f <= 1 for f in seen)


@pytest.mark.skipif(not IMAGE, reason="FLAIRHUBCL_TEST_IMAGE not set")
def test_array_and_file(rgb):
    import rasterio

    with rasterio.open(IMAGE) as src:
        a = src.read()
        gt = src.transform.to_gdal()
    from_file = rgb.predict(IMAGE, col=100, row=200, size=512)
    from_array = rgb.predict(a, col=100, row=200, size=512, geotransform=gt)
    for k in from_file:
        assert np.array_equal(from_file[k], from_array[k])


@pytest.mark.skipif(not IMAGE, reason="FLAIRHUBCL_TEST_IMAGE not set")
def test_zonal_file_and_array(rgb, tmp_path):
    import rasterio

    paths = rgb.zonal(IMAGE, str(tmp_path), tile=512, margin=128, cog=False, name="t")
    assert len(paths) == 1 and os.path.exists(paths[0])
    with rasterio.open(paths[0]) as f:
        on_disk = f.read(1)
        assert f.colormap(1)[0][:3] == (0xCE, 0x70, 0x79)
    with rasterio.open(IMAGE) as src:
        arrays, geo = rgb.zonal_array(
            src.read(), geotransform=src.transform.to_gdal(), tile=512, margin=128
        )
    assert geo is not None
    assert np.array_equal(arrays["AERIAL_LABEL-COSIA"], on_disk)
