# flairhub_opencl: TODO

Requirements for the C + OpenCL port of the IGN FLAIR-HUB land-cover models,
the same as for the other OpenCL ports (`~/dev/hypersigma_opencl/TODO.md`,
`~/dev/earthdial_opencl/TODO.md`, and the existing `yolocl` and `sam3cl`).
This file was written on 18 December 2026 from the state of the tree at
that time. The port is built by its own session; this file only sets the
target, and leaves the order of the work to that session. Do not commit or
push: the user commits.

## 0. State on 18 December 2026

Working program `flairhub_opencl` (about 4 600 lines of C, flat layout,
plain `Makefile`):

| File | Role |
|---|---|
| `main.c` | command line (`-c` upstream `config_zonal_detection.yaml`, `-i`, `-m`, `--models-dir`, `--list-models`, `--fetch`, `--channels/--means/--stds/--norm`, `--output-type argmax|class_prob`, `--resolution`, COG output, `--tile/--margin`, `-d/--platform/-f/-s`, `--test-input/--dump`) |
| `model.c/h` | Swin / UperNet forward (`fh_model_*`) |
| `models.c/h` | published IGNF model list, folder `$HOME/models/flair-hub`, model cards |
| `zonal.c/h` | tiled inference over large GeoTIFFs, margins, GDAL COG writing |
| `ocl_backend.c/h`, `flairhub_kernels.cl` | OpenCL device, profiles, kernels (embedded by `sed`) |
| `safetensors.c/h`, `yamlcfg.c/h`, `download.c/h`, `progress.c/h`, `util.c/h` | readers, libcurl fetch, MetaMonitor, messages |
| `tests/run_tests.sh`, `tests/reference.py`, `tests/compare.py` | numerical comparison with upstream PyTorch |
| `cmake/embed_kernels.cmake`, `src/json.c/h` | copied from yolo_opencl, not yet used |

Empty folders: `cli include python src debian doc tools`.

## 1. Requirements

1. **Standalone tool.** Installed independently of geovision, and before
   geovision can use it; installing it (packages, OpenCL driver,
   first-run weights) is the responsibility of the user who installs it.
   No path into or import of geovision. geovision only detects it
   (`flairhubcl info --json`, or `import flairhubcl`) and calls it.
2. **Library first**, as yolocl and sam3cl: everything in a shared library
   `libflairhubcl.so.0`, with a public header `include/flairhubcl.h`; the
   command and the Python module are thin layers over it (Section 2).
3. **Offline at run time.** The only network access is the first-run
   weight fetch (`--fetch`, or the first run of a model) into
   `$HOME/models/flair-hub/<repo>/` (already the default folder;
   `FLAIRHUBCL_MODELS` overrides the root). `FLAIRHUBCL_OFFLINE=1` (and
   `--no-download`) fail loudly when a file is missing. Input data comes
   from `$HOME/RSDATA` (imagery) and `$HOME/GISDATA` (vectors); the tool
   never reads from or writes to the network otherwise. The IR and RGB
   Swin-tiny repositories are already in `$HOME/models/flair-hub/`.
4. **Downloads**: `.part` file, HTTP Range resume, retries on dropped
   connections, size and sha256 checked against the LFS oid, then rename;
   MetaMonitor slot `flairhubcl-download-<repo>`.
5. **Device adaptation** (already started in `ocl_backend.c`): profiles
   `auto|cpu|igpu|dgpu|egpu`, `fp32|fp16`, reason logged, a forced profile
   that cannot run fails loudly; the bandwidth rules of `~/.claude/CLAUDE.md`
   (mapped transfers on iGPU with driver-placed buffers, fused epilogues,
   resident weights, double-buffered tiles on slow links, CPU profile
   with its own kernels or BLAS); `FLAIRHUBCL_PROFILE_KERNELS=1` with
   bytes and FLOPs; benchmarks on mains power with `upower` logged.
6. **Progress**: MetaMonitor through `progress.c` as now, as a default
   progress sink of the library that callers can turn off; cite
   https://github.com/YannChemin/MetaMonitor in every file that writes
   slots.
7. **Licence and style**: Unlicense, SPDX header with no `COPYRIGHT:`
   line; `clang-format` LLVM base, 4 spaces, Stroustrup braces,
   snake_case; `ruff format` for Python. Record the Etalab 2.0 licence of
   the weights in the README and `debian/copyright` (weights are not
   shipped).
8. **Upstream source**: the reference tests use the FLAIR-HUB tree at
   `~/FLAIR-HUB/src`. The user's convention is `~/dev`: ask the user to
   clone `https://github.com/IGNF/FLAIR-HUB` into `~/dev/FLAIR-HUB` and
   make that the default of `FLAIRHUB_SRC`.

## 2. Library, C API, Python, command

### 2.1 Build and layout

- CMake (keep the `Makefile` only as long as the other session needs it),
  `project(flairhubcl VERSION x.y.z)`, `SOVERSION 0`,
  `-fvisibility=hidden` with an export macro, kernels embedded with
  `cmake/embed_kernels.cmake`.
- Move sources to `src/` (library), `cli/flairhubcl.c` (command, from
  `main.c`), `include/flairhubcl.h` (public), `python/flairhubcl/`,
  `doc/`, `debian/`, `tools/`.
- `flairhubcl.pc` (pkg-config) and a CMake config (`find_package(flairhubcl)`).

### 2.2 C API (`include/flairhubcl.h`)

Follow `~/dev/sam3_opencl/include/sam3cl.h`: opaque handles,
`*_options_default()` initialisers, `char *err, size_t errlen` on every
call that can fail, progress and log callbacks, `extern "C"` guard.

- versions: `fhcl_version()`, `fhcl_abi_version()` (bumped with the
  SONAME on incompatible changes);
- context: `fhcl_ctx_options_default`, `fhcl_ctx_create`,
  `fhcl_ctx_destroy`, device / profile / reason getters,
  `fhcl_list_devices`, `fhcl_profile_parse`, `fhcl_precision_parse`;
- models: `fhcl_models_list` (the published IGNF repositories, as
  `models.c`), `fhcl_default_models_dir`, `fhcl_weights_status(repo)`,
  `fhcl_fetch(repo, progress, user, err, errlen)`,
  `fhcl_model_load(ctx, repo_or_path, opts)` (reads the model card:
  channels, means, stds, classes, class names and colours),
  `fhcl_model_info`, `fhcl_model_free`;
- images: `fhcl_image_read(path, opts)` (GDAL), and
  `fhcl_image_from_array(data, bands, rows, cols, dtype, geotransform,
  crs)` with no copy when the caller's buffer is suitable (numpy);
- run on one tile: `fhcl_predict_tile(model, image, x0, y0, size,
  &result)` -> class probabilities or argmax as typed arrays owned by the
  library (`fhcl_result_free`);
- run on a whole image: `fhcl_zonal_options_default` (tile, margin,
  output type, resolution, COG), `fhcl_zonal_run(model, input_path,
  output_path, opts, err, errlen)`, and an in-memory variant
  `fhcl_zonal_array(model, image, opts, &result)`;
- upstream config: `fhcl_config_read(yaml_path, &opts)` (`yamlcfg.c`);
- callbacks: `fhcl_progress_fn(void *user, double fraction, const char
  *stage)`, `fhcl_log_fn(void *user, int level, const char *msg)`;
- rules: **no `exit()` in the library** (today `util.c` exits on fatal
  errors: turn these into negative `FHCL_E*` codes plus the message
  buffer; only the command exits); no global state (two contexts in one
  process work); no printing to stdout; only `fhcl_`-prefixed symbols
  exported.

### 2.3 Python module `flairhubcl` (package `python3-flairhubcl`)

- ctypes over `libflairhubcl.so.0` (`ctypes.util.find_library`, or
  `FLAIRHUBCL_LIBRARY`); checks `fhcl_abi_version()` and fails loudly on
  a mismatch; no PyTorch.
- `flairhubcl.Context(profile=..., precision=...)`,
  `ctx.load("FLAIR-HUB_LC-A_IR_swintiny-upernet")`,
  `model.predict(ndarray, ...) -> numpy` (probabilities or classes),
  `model.zonal(input_path, output_path, **opts)`, `model.classes` (names,
  colours); numpy arrays passed by pointer; results as numpy views kept
  alive by their owner, or copies on request; C errors become
  `flairhubcl.Error`; the progress callback can be a Python callable;
  context managers free the handles.
- pytest suite in `python/tests/`, reusing the golden tiles of
  `tests/reference.py`.

### 2.4 Command

`flairhubcl` keeps today's options (Section 0) and adds `info [--json]`
(version, ABI, device, profile, weights present), `fetch <repo>`,
`selftest` (golden tiles shipped in `/usr/share/flairhubcl/selftest`) and
`--json` output. Install a compatibility link `flairhub_opencl` ->
`flairhubcl` for existing scripts.

### 2.5 Docs

`doc/flairhubcl.1`, `doc/libflairhubcl.3` (API overview with a C
example), README sections for C and Python with a minimal example each,
the list of supported models and their classes.

## 3. Packaging

As `~/dev/yolo_opencl/debian` and `~/dev/sam3_opencl/debian`:

| Package | Section | Contents |
|---|---|---|
| `libflairhubcl0` | libs | `libflairhubcl.so.0*`, symbols file |
| `libflairhubcl-dev` | libdevel | `flairhubcl.h`, `libflairhubcl.so`, `flairhubcl.pc`, CMake config, `libflairhubcl.3` |
| `flairhubcl` | science | the command, `flairhub_opencl` link, `flairhubcl.1`, selftest data |
| `python3-flairhubcl` | python | the module; Depends `libflairhubcl0 (= ${binary:Version})`, `python3-numpy` |

Build-Depends: libgdal-dev, ocl-icd-opencl-dev, opencl-c-headers,
libcurl4-openssl-dev. No weights in any package. Install test in a clean
schroot: `info`, `fetch` of the Swin-tiny IR model, a second run with no
network, `selftest`.

**Full Debian package construct** (same checklist as
`~/dev/delineate_opencl/TODO.md` Section 6): `control` with Homepage/Vcs,
`Rules-Requires-Root: no`, Multi-Arch; `rules` with `--with python3` and
tests under `nocheck`; a `.symbols` file for the library (after
`-fvisibility=hidden`); `.manpages` files; autopkgtest
(`debian/tests/control`: `--version`, `info --json`, `selftest`, Python
import); `lintian -I --pedantic` clean; install and removal test in a
clean trixie schroot or container.

## 4. Validation

Keep `tests/run_tests.sh` (PyTorch reference, test-only): per model,
logits relative L2 <= 1e-4 in fp32, argmax agreement >= 99.9 % per tile;
fp16 argmax agreement >= 99.5 %; the same tests through the C API and the
Python module, not only the command.

## 5. Geovision side (geovision TODO item 8, not in this repository)

geovision detects `flairhubcl`, runs the IR model (NIR-R-G, 0.2 m) or the
RGB model on true colour and compares the result with `cls_final`. If the
tool or its weights are missing, geovision names the package to install
and never fetches or builds anything itself.
