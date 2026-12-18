# flairhubcl

Land-cover and crop-type mapping over large georeferenced images, with the
IGN FLAIR-HUB models, on any OpenCL device. This is a C + OpenCL port of
`flair_zonal_detection` (`flairhub_zonal`) from
[FLAIR-HUB](https://github.com/IGNF/FLAIR-HUB), and it needs no Python or
PyTorch at run time:

- the architecture comes from the checkpoint;
- the input bands and normalisation come from the model card;
- the upstream `config_zonal_detection.yaml` runs unchanged.

It is a library first:

| Part | Package | What |
|---|---|---|
| `libflairhubcl.so.0`, `include/flairhubcl.h` | `libflairhubcl0`, `libflairhubcl-dev` | C API: contexts, models, tile and zonal inference, downloads, self-test |
| `flairhubcl` | `flairhubcl` | command line, with a `flairhub_opencl` link for older scripts |
| `import flairhubcl` | `python3-flairhubcl` | ctypes binding returning numpy arrays |

What it does:

- reads the released `.safetensors` checkpoints directly. On first use it
  downloads them, with their model card, into
  `$HOME/models/flair-hub/<repository>/`. The download resumes, retries,
  and checks the size and sha256 that Hugging Face lists;
- runs the timm Swin Transformer encoder (shifted windows, padding,
  relative position bias) and the segmentation_models_pytorch 0.4.0
  UperNet decoder, with the batch norms folded into the convolutions;
- slices the image as upstream does: tiles with a margin, the inner part
  of each tile kept, the same tile order and the same clamping at the
  edges;
- writes one GeoTIFF per task: the class index (`argmax`, with category
  names and the FLAIR-HUB colour table) or 255 × softmax per class
  (`class_prob`). Resampling to another resolution is optional. The
  output is a Cloud Optimized GeoTIFF by default;
- adapts to the OpenCL device: a `cpu`, `igpu`, `dgpu` or `egpu` profile,
  and FP32 or FP16 weight storage (the arithmetic is always FP32).

## Supported models

The single-modality Swin-UperNet models: 12 of the 23 published
checkpoints (`flairhubcl info`).

| Repository (`IGNF/FLAIR-HUB_...`) | Input |
|---|---|
| `LC-A_RGB_swin{tiny,small,base,large}-upernet` | aerial R, G, B |
| `LC-A_IR_swin{tiny,small,base,large}-upernet` | aerial NIR, R, G |
| `LC-B_RGB_swinbase-upernet`, `LC-B_IR_swinbase-upernet` | aerial |
| `LC-I_swinbase-upernet` | SPOT NIR, R, G |
| `LPIS-A_swinbase-upernet` | aerial NIR, R, G (crop types, 23 classes) |

The land-cover models predict the 19 COSIA classes (building, greenhouse,
swimming pool, impervious surface, pervious surface, bare soil, water,
snow, herbaceous vegetation, agricultural land, plowed land, vineyard,
deciduous, coniferous, brushwood, clear cut, ligneous, mixed, other).

These are refused with `FHCL_EUNSUPPORTED`:
- the ConvNeXt-V2 encoders;
- the UNet decoder;
- the Sentinel time-series models (UTAE);
- the multimodal fusion models (LC-D/F/L, LPIS-F/I/J).

## Build and install

```sh
make                   # cmake -B build, then build
make install           # into ~/.local (PREFIX=... to change)
make test              # tests/run_tests.sh (see Validation)
dpkg-buildpackage -us -uc -b   # the four Debian packages
```

Build dependencies: CMake, an OpenCL 1.2 ICD loader and headers
(`ocl-icd-opencl-dev`, `opencl-c-headers`), GDAL (`libgdal-dev`), libcurl
(`libcurl4-openssl-dev`) and OpenMP. The kernels in `src/kernels.cl` are
embedded into the library at build time (`cmake/embed_kernels.cmake`).

The library exports only `fhcl_*` symbols (SONAME `libflairhubcl.so.0`),
never calls `exit()`, keeps no global state, and never writes to stdout.
Each context is independent and is used by one thread at a time.

## Command line

```sh
# Land cover from an RGB orthophoto, Swin-base, on the GPU:
flairhubcl -m LC-A_RGB_swinbase-upernet -i ortho.tif -o out/

# NIR-R-G model: bands 4, 1, 2 and their normalisation come from the
# model card; override them with --channels/--means/--stds.
flairhubcl -m LC-A_IR_swinbase-upernet -i ortho_rgbi.tif -o out/

# The upstream configuration file, as is (relative paths are relative to
# the working folder, as upstream), with a JSON summary on stdout:
flairhubcl -c configs/config_zonal_detection.yaml --json

# Per-class probabilities at 0.5 m, smaller tiles, CPU device:
flairhubcl -m LC-A_RGB_swintiny-upernet -i ortho.tif -o out/ \
    --output-type class_prob --resolution 0.5 --tile 1024 --margin 256 -d cpu

flairhubcl info --json                          # devices, profiles, models
flairhubcl fetch LC-A_IR_swintiny-upernet       # download only
FLAIRHUBCL_OFFLINE=1 flairhubcl selftest        # check against PyTorch
```

Outputs are written to `<output>/<name>_<task>_argmax_COG.tif`, or to
`_class-prob_COG.tif`. With `--no-cog` the name has no `_COG`. `<name>`
defaults to the input file name.

Settings apply in this order: the built-in defaults, then the model card,
then `--config`, then the command-line options.

The tile size defaults to 2048 px with a 512 px margin, as in the upstream
example. A smaller tile uses less memory: Swin-base needs about 3 GiB of
device buffers at 2048 px and 0.8 GiB at 1024 px. The tile must be a
multiple of 32 and at least `32 × (window + 1)`, which is 256 px for
window 7 and 416 px for window 12. See `flairhubcl(1)` for every option.

| Variable | Meaning |
|---|---|
| `FLAIRHUBCL_MODELS` | models folder (default `$HOME/models/flair-hub`) |
| `FLAIRHUBCL_OFFLINE=1` | never download: missing weights fail with `FHCL_EOFFLINE` (as `--no-download`) |
| `FLAIRHUBCL_DEVICE` | default device (`gpu`, `cpu`) |
| `FLAIRHUBCL_PROFILE_KERNELS=1` | per-kernel time, GFLOP/s, GB/s and FLOP/byte (as `--kernel-profile`) |
| `FLAIRHUBCL_SELFTEST_DIR` | golden tiles of `selftest` (default `/usr/share/flairhubcl/selftest`) |
| `FLAIRHUBCL_LIBRARY` | library loaded by the Python module |
| `FLAIRHUB_SRC` | FLAIR-HUB sources for the PyTorch tests (default `~/dev/FLAIR-HUB/src`) |

### Upstream configuration keys

These keys are read:
- `output_path`, `output_name`, `output_type`, `cog_conversion`;
- `model_weights`, `use_gpu`, `img_pixels_detection`, `margin`,
  `output_px_meters`;
- `modalities.inputs`, which must have exactly one active single-date
  modality;
- that modality's `input_img_path`, `channels` and `normalization`
  (`custom`, `scaling` or `without`);
- `tasks`, each with `name`, `active` and `class_names` (written as
  category names).

These keys are ignored:
- `batch_size`, `num_worker`;
- `monotemp_arch`, `multitemp_model_ref_date` and `models`, because the
  architecture is read from the checkpoint.

`write_dataframe` is not supported; it only triggers a warning. A
configuration with an active time-series modality, or with `DEM_ELEV` and
`calc_elevation`, is refused.

## C API

```c
#include <flairhubcl.h>

char err[512];
fhcl_ctx *ctx = fhcl_ctx_create(NULL, err, sizeof(err));   /* auto device */
fhcl_model *m = fhcl_model_load(ctx, "LC-A_IR_swintiny-upernet", NULL,
                                err, sizeof(err));         /* fetched once */
fhcl_zonal_options zo;
fhcl_zonal_options_default(&zo);
if (fhcl_zonal_run(m, "ortho.tif", "out", &zo, err, sizeof(err)) < 0)
    fprintf(stderr, "%s [%s]\n", err, fhcl_status_name(fhcl_last_error()));

/* One window of caller memory, without copy: */
fhcl_image *img = fhcl_image_from_array(data, FHCL_DT_UINT8, 3, rows, cols,
                                        NULL, NULL, err, sizeof(err));
fhcl_result *r;
fhcl_predict_tile(m, img, 0, 0, 512, FHCL_OUTPUT_ARGMAX, &r, err, sizeof(err));
/* r->task[0].data: rows x cols class indices */
fhcl_result_free(r);
fhcl_image_free(img);
fhcl_model_free(m);
fhcl_ctx_destroy(ctx);
```

Build with `pkg-config --cflags --libs flairhubcl`, or in CMake with
`find_package(flairhubcl)` and the target `flairhubcl::flairhubcl`.

Every call takes an `err`/`errlen` buffer. A failing call returns NULL or
a negative status (`FHCL_EINVAL`, `FHCL_EOFFLINE`, `FHCL_EUNSUPPORTED`,
...). The callbacks in `fhcl_ctx_options` receive progress
`(fraction, stage)` and log messages. `libflairhubcl(3)` describes the
whole API.

## Python

```python
import flairhubcl

with flairhubcl.Context(device="gpu", progress=lambda f, s: print(f, s)) as ctx:
    model = ctx.load("LC-A_IR_swintiny-upernet")
    print(ctx.profile, ctx.profile_reason, model.input, model.tasks)
    paths = model.zonal("ortho.tif", "out", tile=1024, margin=256)
    classes = model.predict(array)["AERIAL_LABEL-COSIA"]      # (rows, cols) uint8
    maps, geotransform = model.zonal_array(array, geotransform=gt)
```

The module loads `libflairhubcl.so.0` (or `$FLAIRHUBCL_LIBRARY`) and
checks its ABI. A C error raises `flairhubcl.Error`, which carries `.code`
and `.status`. Arrays are passed to the library without copying when they
are C-contiguous.

The module also provides `flairhubcl.models()`, `fetch()`,
`list_devices()`, `read_config()` and `Context.selftest()`. It does not
need PyTorch.

## Device profiles

The device is queried at start-up and a profile is chosen from what it
reports. The profile and the reason for it are logged at `-v` and are
available through `fhcl_ctx_profile_reason()`. Use `--profile` to force a
profile for comparison; a forced profile that cannot run is an error.

- `cpu` (PoCL): buffers in host memory, and transfers by mapping. The
  kernels use no local memory or barriers:
  - GEMMs are vectorised along the contiguous axis;
  - each work-item computes one layer norm;
  - window attention goes through the cache;
  - the 3 × 3 bottleneck goes through an im2col buffer.
- `igpu`: unified memory, so transfers are mapped instead of copied, and
  the driver places the buffers. The kernels:
  - GEMMs use local memory, with 128 × 128 tiles and 8 × 8 register
    blocks;
  - window attention keeps each window's keys and values in local memory;
  - the bottleneck is an implicit GEMM (128 × 64 tiles) that reads the
    five pyramid maps directly, with no im2col buffer.
- `dgpu`: the same kernels, with device buffers.
- `egpu`: the same kernels, with transfers through a pinned staging
  buffer.

`--precision fp16` stores the GEMM weights as half. They are read with
`vload_half`, which is core OpenCL, so it also runs on devices without
`cl_khr_fp16` (PoCL); the arithmetic stays FP32.

## Validation

The reference is the upstream PyTorch model. `tests/reference.py` builds
it with the upstream code
(`flair_zonal_detection.model_utils.build_inference_model`: timm, smp
0.4.0, and the upstream checkpoint loader). It runs one tile and saves the
input, the four encoder feature maps and the 1/4-scale logits. The
thresholds are:
- FP32: relative L2 error of the logits ≤ 10⁻⁴, and the classes agree on
  ≥ 99.9 % of the pixels;
- FP16 weights: relative L2 error ≤ 2 × 10⁻², and the classes agree on
  ≥ 99.5 % of the pixels.

`make test` (`tests/run_tests.sh`) runs the following checks:
1. Per model: the PyTorch tile, the same tile through
   `flairhubcl --test-input ... --dump ...`, compared by
   `tests/compare.py`, on the default device, on the CPU and with FP16
   weights.
2. `flairhubcl selftest` on the golden tiles in `tests/golden/`.
3. The C API test (`build/test_api`): error codes, offline behaviour, file
   input against array input, two contexts, zonal output to file against
   zonal output to memory.
4. The Python tests (`pytest python/tests`).

It needs:
- `REF_PYTHON`: a Python with torch, timm, segmentation-models-pytorch
  0.4.0, rasterio, safetensors and pytest;
- `FLAIRHUB_SRC`: the FLAIR-HUB sources
  (`git clone https://github.com/IGNF/FLAIR-HUB ~/dev/FLAIR-HUB`);
- `TEST_IMAGE`: a 3-band GeoTIFF, for the C API and the file tests.

`tools/make_golden.py` writes the golden tiles. They are 256 × 256 tiles
with the normalised input `x` and the PyTorch `logits.<task>`. Each is
1 MB, and the library package installs them into
`/usr/share/flairhubcl/selftest`.

Results of 18 December 2026, from a 0.2 m RGB orthophoto, on the Intel
Iris Xe with Intel's compute-runtime and on PoCL. For the IR model, blue
stands in for NIR.

| Model | Path | Relative L2, logits | Class agreement |
|---|---|---|---|
| LC-A_RGB_swintiny, 512 px | GPU, FP32 | 5 × 10⁻⁷ | 100 % |
| LC-A_RGB_swintiny, 512 px | GPU, FP16 weights | 2 × 10⁻⁴ | 100 % |
| LC-A_RGB_swintiny, 512 px | PoCL CPU, FP32 | 3 × 10⁻⁷ | 100 % |
| LC-A_IR_swintiny, 512 px | GPU, FP32 | 6 × 10⁻⁷ | 100 % |
| LC-A_IR_swintiny, 512 px | GPU, FP16 weights | 2 × 10⁻⁴ | 99.97 % |
| LC-A_IR_swintiny, 512 px | PoCL CPU, FP32 | 4 × 10⁻⁷ | 100 % |
| golden tiles, 256 px | GPU, FP16 weights | 3 × 10⁻⁴ | 99.90 to 100 % |

`flairhub_zonal` (PyTorch, CPU) and `flairhubcl` were run end to end with
the same upstream configuration:
- input: a 1600 × 1600 orthophoto at 0.2 m;
- model: Swin-tiny, 1024 px tiles with a 256 px margin, 16 tiles.

Results:
- argmax: the two GeoTIFFs are identical on the GPU, with 0 of 2 560 000
  pixels different. On PoCL one pixel differs. Both runs have the same
  transform, CRS, overviews and block size;
- `class_prob` at 0.5 m: 73 of 7 782 400 values differ by 1/255.

## Performance

The same end-to-end run on an i7-1165G7 with an Iris Xe, on mains power
(fully charged, "balanced" power profile). Each run had the machine to
itself:

| Run | Time |
|---|---|
| `flairhub_zonal`, PyTorch 2.6 on the CPU | 152 s |
| `flairhubcl`, PoCL CPU profile | 124 s |
| `flairhubcl`, Iris Xe (Intel compute-runtime) | 9.4 s |

On the Iris Xe:
- the Swin GEMMs run at 640 GFLOP/s;
- the implicit-GEMM bottleneck runs at 600 GFLOP/s;
- window attention runs at 260 GFLOP/s.

Swin-base at the default 2048 px tile covers the same image (4 tiles) in
23 s.

`tools/bench.sh IMAGE [MODEL]` times each device and precision, and logs
the power state with every timing. On 18 December 2026, with the same
image and tiles (mains power, battery 97 %, "balanced"):

| Device | FP32 weights | FP16 weights |
|---|---|---|
| Iris Xe (Intel compute-runtime) | 10.1 s | 9.7 s |
| PoCL CPU profile | 121 s | 115 s |
 Never compare timings taken on
different power states.

## Implementation notes

- Activations are token-major (NHWC), so every Linear and 1 × 1
  convolution is one GEMM against the PyTorch `[out, in]` weights.
- Shifted windows follow timm 1.0:
  - the grid is rolled by -shift, padded with zero tokens to a multiple
    of the window, and partitioned;
  - the padded tokens take part in the attention, with the -100 region
    mask of the padded grid;
  - the result is reversed and added back as the residual.
- The UperNet of smp 0.4.0 has a placeholder stage at 1/2 scale. It
  resizes the 1/4 map to 1/2, and the result is resized back to 1/4. Both
  bilinear resizes run in one kernel, without the 1/2 map. `fpn_stages.4`
  is never called by the forward pass and is not loaded.
- With one modality, upstream's `FusionHandler` returns the encoder maps
  unchanged, so its 1 × 1 convolutions are not loaded.
- Tile windows are rounded to whole pixels. Upstream passes the same
  window to rasterio as floats, which differ from integers only by
  rounding error.
- Errors inside the library unwind to the API entry point (setjmp per
  call, per context). The context stays usable after a failed call.

## Files

| Path | Content |
|---|---|
| `include/flairhubcl.h` | public C API |
| `src/api.c`, `src/config.c`, `src/selftest.c` | API entry points, upstream configuration, self-test |
| `src/model.c`, `src/kernels.cl` | checkpoint loading, Swin encoder, UperNet decoder; OpenCL kernels |
| `src/zonal.c` | tiling, GDAL reads and writes, resampling, COG |
| `src/models.c`, `src/download.c`, `src/sha256.c` | model list, checked resumable downloads, model card |
| `src/ocl_backend.c`, `src/safetensors.c`, `src/yamlcfg.c`, `src/json.c` | OpenCL device and profiles, checkpoints, YAML and JSON readers |
| `src/progress.c`, `src/util.c` | progress planner, errors, logging, MetaMonitor slots |
| `cli/flairhubcl.c` | command line |
| `python/flairhubcl/` | Python module; tests in `python/tests/` |
| `tests/` | PyTorch reference, comparison, C API test, golden tiles, test driver |
| `tools/` | golden-tile maker, benchmark |
| `doc/`, `debian/` | manual pages, Debian packaging |

Progress goes to the terminal and to a
[MetaMonitor](https://github.com/YannChemin/MetaMonitor) slot:
- `flairhubcl-<name>` for a run;
- `flairhubcl-download-<repository>` for a download.

Library callers can turn this off with the `metamonitor` option.

## See also

- [FLAIR-HUB](https://github.com/IGNF/FLAIR-HUB) (Apache-2.0)
- [FLAIR-HUB models](https://huggingface.co/collections/IGNF/flair-models-684035e78bd5bff99199ff87)
  (Etalab Open Licence 2.0)
- [FLAIR-HUB dataset paper](https://arxiv.org/abs/2506.07080)

## Authors

Yann Chemin. The model architecture, the weights and the reference
pipeline are by IGN (FLAIR-HUB team).

## Licence

The code is released into the public domain under the Unlicense
(`LICENSE`). The model weights are not part of this repository or its
packages. They are downloaded from Hugging Face on first use and keep
their own licence: the Etalab Open Licence 2.0
(<https://www.etalab.gouv.fr/licence-ouverte-open-licence/>), which
requires attribution to IGN.
