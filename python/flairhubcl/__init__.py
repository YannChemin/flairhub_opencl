"""FLAIR-HUB land-cover and crop-type inference on OpenCL devices.

Python binding (ctypes) of libflairhubcl: the IGN FLAIR-HUB single-modality
Swin-UperNet models, read from their released ``.safetensors`` checkpoints
and run on any OpenCL device, without PyTorch.

Example::

    import flairhubcl

    with flairhubcl.Context() as ctx:
        model = ctx.load("LC-A_IR_swintiny-upernet")
        model.zonal("ortho.tif", "out")              # GeoTIFF per task
        classes = model.predict(array)["AERIAL_LABEL-COSIA"]

The library is found through ``$FLAIRHUBCL_LIBRARY``, else the system
library path. Progress also goes to MetaMonitor
(https://github.com/YannChemin/MetaMonitor) unless ``metamonitor=False``.

SPDX-License-Identifier: Unlicense
"""

import contextlib
import ctypes
import ctypes.util
import os

import numpy as np

__all__ = [
    "ABI_VERSION",
    "Context",
    "Error",
    "Model",
    "abi_version",
    "default_models_dir",
    "fetch",
    "list_devices",
    "models",
    "offline",
    "read_config",
    "version",
    "weights_status",
]

#: ABI of libflairhubcl this module is written for.
ABI_VERSION = 0

MAX_CHANNELS = 16
MAX_TASKS = 8
MAX_CLASSES = 64

_STATUS = {
    0: "FHCL_OK",
    -1: "FHCL_ERROR",
    -2: "FHCL_EINVAL",
    -3: "FHCL_ENOMEM",
    -4: "FHCL_EIO",
    -5: "FHCL_EOPENCL",
    -6: "FHCL_EMODEL",
    -7: "FHCL_EUNSUPPORTED",
    -8: "FHCL_ENETWORK",
    -9: "FHCL_EOFFLINE",
    -10: "FHCL_ECHECKSUM",
}
_PROFILES = ["auto", "cpu", "igpu", "dgpu", "egpu"]
_PRECISIONS = ["fp32", "fp16"]
_NORMS = ["custom", "scaling", "without"]
_OUTPUTS = ["argmax", "class_prob"]
_DTYPES = {
    np.dtype(np.uint8): 0,
    np.dtype(np.uint16): 1,
    np.dtype(np.int16): 2,
    np.dtype(np.uint32): 3,
    np.dtype(np.int32): 4,
    np.dtype(np.float32): 5,
    np.dtype(np.float64): 6,
}


class Error(Exception):
    """A libflairhubcl call failed.

    :ivar code: negative status code (``FHCL_E*``)
    :ivar status: name of the code, e.g. ``"FHCL_EOFFLINE"``
    """

    def __init__(self, code, message):
        self.code = code
        self.status = _STATUS.get(code, "FHCL_ERROR")
        super().__init__(f"{message} [{self.status}]")


# ---------------------------------------------------------------------------
# Library and structures.

_PROGRESS = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_double, ctypes.c_char_p)
_LOG = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p)


class _CtxOptions(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_char_p),
        ("platform", ctypes.c_char_p),
        ("profile", ctypes.c_int),
        ("precision", ctypes.c_int),
        ("verbose", ctypes.c_int),
        ("kernel_profile", ctypes.c_int),
        ("metamonitor", ctypes.c_int),
        ("slot_id", ctypes.c_char_p),
        ("slot_name", ctypes.c_char_p),
        ("progress", _PROGRESS),
        ("log", _LOG),
        ("user", ctypes.c_void_p),
    ]


class _ModelEntry(ctypes.Structure):
    _fields_ = [
        ("repo", ctypes.c_char_p),
        ("inputs", ctypes.c_char_p),
        ("supported", ctypes.c_int),
    ]


class _ModelOptions(ctypes.Structure):
    _fields_ = [("models_dir", ctypes.c_char_p), ("download", ctypes.c_int)]


class _Input(ctypes.Structure):
    _fields_ = [
        ("nch", ctypes.c_int),
        ("channels", ctypes.c_int * MAX_CHANNELS),
        ("norm", ctypes.c_int),
        ("mean", ctypes.c_double * MAX_CHANNELS),
        ("std", ctypes.c_double * MAX_CHANNELS),
    ]


class _InfoTask(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 128), ("nclasses", ctypes.c_int)]


class _ModelInfo(ctypes.Structure):
    _fields_ = [
        ("path", ctypes.c_char * 1024),
        ("repo", ctypes.c_char * 128),
        ("modality", ctypes.c_char * 64),
        ("encoder", ctypes.c_char * 32),
        ("embed_dim", ctypes.c_int),
        ("depths", ctypes.c_int * 4),
        ("heads", ctypes.c_int * 4),
        ("window", ctypes.c_int),
        ("in_channels", ctypes.c_int),
        ("min_tile", ctypes.c_int),
        ("card", ctypes.c_int),
        ("input", _Input),
        ("ntasks", ctypes.c_int),
        ("task", _InfoTask * MAX_TASKS),
    ]


class _ResultTask(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 128),
        ("bands", ctypes.c_int),
        ("data", ctypes.POINTER(ctypes.c_ubyte)),
    ]


class _Result(ctypes.Structure):
    _fields_ = [
        ("ntasks", ctypes.c_int),
        ("rows", ctypes.c_int),
        ("cols", ctypes.c_int),
        ("output_type", ctypes.c_int),
        ("has_geotransform", ctypes.c_int),
        ("geotransform", ctypes.c_double * 6),
        ("task", _ResultTask * MAX_TASKS),
    ]


class _ZonalOptions(ctypes.Structure):
    _fields_ = [
        ("tile", ctypes.c_int),
        ("margin", ctypes.c_int),
        ("output_type", ctypes.c_int),
        ("resolution", ctypes.c_double),
        ("cog", ctypes.c_int),
        ("output_name", ctypes.c_char_p),
        ("tasks", ctypes.c_char_p),
    ]


class _ConfigTask(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 128),
        ("active", ctypes.c_int),
        ("nnames", ctypes.c_int),
        ("names", ctypes.c_char_p * MAX_CLASSES),
    ]


class _Config(ctypes.Structure):
    _fields_ = [
        ("model", ctypes.c_char * 1024),
        ("input", ctypes.c_char * 1024),
        ("output_dir", ctypes.c_char * 1024),
        ("output_name", ctypes.c_char * 256),
        ("modality", ctypes.c_char * 64),
        ("use_gpu", ctypes.c_int),
        ("tile", ctypes.c_int),
        ("margin", ctypes.c_int),
        ("resolution", ctypes.c_double),
        ("output_type", ctypes.c_int),
        ("cog", ctypes.c_int),
        ("has_norm", ctypes.c_int),
        ("input_conv", _Input),
        ("nmean", ctypes.c_int),
        ("nstd", ctypes.c_int),
        ("ntasks", ctypes.c_int),
        ("task", _ConfigTask * MAX_TASKS),
        ("tasks_active", ctypes.c_char * 1024),
    ]


def _load_library():
    path = os.environ.get("FLAIRHUBCL_LIBRARY") or ctypes.util.find_library(
        "flairhubcl"
    )
    try:
        lib = ctypes.CDLL(path or "libflairhubcl.so.0")
    except OSError as exc:
        raise ImportError(
            "libflairhubcl not found: install libflairhubcl0, or set FLAIRHUBCL_LIBRARY"
        ) from exc
    lib.fhcl_abi_version.restype = ctypes.c_int
    abi = lib.fhcl_abi_version()
    if abi != ABI_VERSION:
        raise ImportError(
            f"libflairhubcl has ABI {abi}, this module needs {ABI_VERSION}: "
            "install matching libflairhubcl0 and python3-flairhubcl"
        )
    P, I, C, S = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t
    E = ctypes.c_char_p  # error buffer (a ctypes string buffer)
    sigs = {
        "fhcl_version": (C, []),
        "fhcl_last_error": (I, []),
        "fhcl_status_name": (C, [I]),
        "fhcl_ctx_options_default": (None, [ctypes.POINTER(_CtxOptions)]),
        "fhcl_ctx_create": (P, [ctypes.POINTER(_CtxOptions), E, S]),
        "fhcl_ctx_destroy": (None, [P]),
        "fhcl_ctx_device_name": (C, [P]),
        "fhcl_ctx_platform_name": (C, [P]),
        "fhcl_ctx_profile": (I, [P]),
        "fhcl_ctx_profile_reason": (C, [P]),
        "fhcl_ctx_precision": (I, [P]),
        "fhcl_ctx_global_mem": (ctypes.c_double, [P]),
        "fhcl_ctx_max_alloc": (ctypes.c_double, [P]),
        "fhcl_list_devices": (I, [P, I]),
        "fhcl_print_kernel_profile": (None, [P, P]),
        "fhcl_models_list": (I, [ctypes.POINTER(ctypes.POINTER(_ModelEntry))]),
        "fhcl_default_models_dir": (I, [E, S]),
        "fhcl_weights_status": (I, [C, C, E, S]),
        "fhcl_offline": (I, []),
        "fhcl_fetch": (I, [C, C, I, _PROGRESS, P, E, S, E, S]),
        "fhcl_model_options_default": (None, [ctypes.POINTER(_ModelOptions)]),
        "fhcl_model_load": (P, [P, C, ctypes.POINTER(_ModelOptions), E, S]),
        "fhcl_model_free": (None, [P]),
        "fhcl_model_info_get": (I, [P, ctypes.POINTER(_ModelInfo)]),
        "fhcl_model_class_name": (C, [P, I, I]),
        "fhcl_model_class_color": (I, [P, I, I, ctypes.POINTER(ctypes.c_ubyte * 3)]),
        "fhcl_model_set_input": (I, [P, ctypes.POINTER(_Input), E, S]),
        "fhcl_model_set_class_names": (I, [P, I, I, ctypes.POINTER(C), E, S]),
        "fhcl_image_read": (P, [C, E, S]),
        "fhcl_image_from_array": (
            P,
            [P, I, I, I, I, ctypes.POINTER(ctypes.c_double), C, E, S],
        ),
        "fhcl_image_size": (
            I,
            [P, ctypes.POINTER(I), ctypes.POINTER(I), ctypes.POINTER(I)],
        ),
        "fhcl_image_free": (None, [P]),
        "fhcl_result_free": (None, [ctypes.POINTER(_Result)]),
        "fhcl_predict_tile": (
            I,
            [P, P, I, I, I, I, ctypes.POINTER(ctypes.POINTER(_Result)), E, S],
        ),
        "fhcl_zonal_options_default": (None, [ctypes.POINTER(_ZonalOptions)]),
        "fhcl_zonal_output_path": (
            I,
            [P, C, C, ctypes.POINTER(_ZonalOptions), I, E, S],
        ),
        "fhcl_zonal_run": (I, [P, C, C, ctypes.POINTER(_ZonalOptions), E, S]),
        "fhcl_zonal_array": (
            I,
            [
                P,
                P,
                ctypes.POINTER(_ZonalOptions),
                ctypes.POINTER(ctypes.POINTER(_Result)),
                E,
                S,
            ],
        ),
        "fhcl_dump_tile": (I, [P, P, I, C, E, S]),
        "fhcl_selftest": (I, [P, C, C, P, E, S]),
        "fhcl_config_read": (I, [C, ctypes.POINTER(_Config), E, S]),
        "fhcl_config_free": (None, [ctypes.POINTER(_Config)]),
    }
    for name, (res, args) in sigs.items():
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
    return lib


_lib = _load_library()
_libc = ctypes.CDLL(None)
_libc.fdopen.restype = ctypes.c_void_p
_libc.fdopen.argtypes = [ctypes.c_int, ctypes.c_char_p]
_libc.fflush.argtypes = [ctypes.c_void_p]


def _b(s):
    return None if s is None else os.fsencode(s)


def _s(b):
    return b.decode("utf-8", "replace") if b is not None else None


def _err():
    return ctypes.create_string_buffer(2048)


def _raise(code, buf):
    if code is None or code >= 0:
        code = _lib.fhcl_last_error() or -1
    raise Error(code, buf.value.decode("utf-8", "replace"))


def _stdio(fd):
    """A FILE * of a file descriptor (stdout 1, stderr 2), for printing."""
    import sys

    (sys.stdout if fd == 1 else sys.stderr).flush()
    return _libc.fdopen(os.dup(fd), b"w")


# ---------------------------------------------------------------------------
# Module functions.


def version():
    """Version of libflairhubcl, e.g. ``"0.1.0"``."""
    return _s(_lib.fhcl_version())


def abi_version():
    """ABI version of the loaded libflairhubcl."""
    return _lib.fhcl_abi_version()


def models():
    """Published FLAIR-HUB models: list of dicts with ``repo``, ``inputs``,
    ``supported`` and ``downloaded``."""
    p = ctypes.POINTER(_ModelEntry)()
    n = _lib.fhcl_models_list(ctypes.byref(p))
    out = []
    for i in range(n):
        e = p[i]
        out.append(
            {
                "repo": _s(e.repo),
                "inputs": _s(e.inputs),
                "supported": bool(e.supported),
                "downloaded": bool(e.supported) and weights_status(_s(e.repo)) == 1,
            }
        )
    return out


def default_models_dir():
    """Models folder: ``$FLAIRHUBCL_MODELS``, else ``~/models/flair-hub``."""
    buf = ctypes.create_string_buffer(4096)
    rc = _lib.fhcl_default_models_dir(buf, len(buf))
    if rc != 0:
        _raise(rc, buf)
    return _s(buf.value)


def offline():
    """True when downloads are disabled (``$FLAIRHUBCL_OFFLINE=1``)."""
    return bool(_lib.fhcl_offline())


def weights_status(name, models_dir=None):
    """1 when the weights of ``name`` are present, 0 when they must be
    fetched; raises :class:`Error` for an unknown or unsupported model."""
    buf = ctypes.create_string_buffer(4096)
    rc = _lib.fhcl_weights_status(_b(name), _b(models_dir), buf, len(buf))
    if rc < 0:
        raise Error(rc, f"Model {name}")
    return rc


def _progress_cb(fn):
    if fn is None:
        return _PROGRESS()
    return _PROGRESS(lambda user, frac, stage: fn(frac, _s(stage)))


def fetch(name, models_dir=None, progress=None, verbose=0):
    """Download a model and its card when missing; returns the checkpoint
    path. ``progress(fraction, stage)`` is called during the download."""
    path, err = ctypes.create_string_buffer(4096), _err()
    cb = _progress_cb(progress)
    rc = _lib.fhcl_fetch(
        _b(name), _b(models_dir), verbose, cb, None, path, len(path), err, len(err)
    )
    if rc != 0:
        _raise(rc, err)
    return _s(path.value)


def list_devices():
    """OpenCL devices with their detected profile, as a list of dicts."""
    import json
    import tempfile

    with tempfile.TemporaryFile("w+") as f:
        fp = _libc.fdopen(os.dup(f.fileno()), b"w")
        _lib.fhcl_list_devices(fp, 1)
        _libc.fclose(ctypes.c_void_p(fp))
        f.seek(0)
        return json.loads(f.read() or "[]")


def read_config(path):
    """Read an upstream ``config_zonal_detection.yaml``; returns a dict of the
    keys found (absent ones are omitted)."""
    cfg, err = _Config(), _err()
    rc = _lib.fhcl_config_read(_b(path), ctypes.byref(cfg), err, len(err))
    if rc != 0:
        _raise(rc, err)
    try:
        out = {"modality": _s(cfg.modality.value)}
        for key in ("model", "input", "output_dir", "output_name"):
            if getattr(cfg, key):
                out[key] = _s(getattr(cfg, key))
        if cfg.use_gpu >= 0:
            out["use_gpu"] = bool(cfg.use_gpu)
        if cfg.tile > 0:
            out["tile"] = cfg.tile
        if cfg.margin >= 0:
            out["margin"] = cfg.margin
        if cfg.resolution > 0:
            out["resolution"] = cfg.resolution
        if cfg.output_type >= 0:
            out["output_type"] = _OUTPUTS[cfg.output_type]
        if cfg.cog >= 0:
            out["cog"] = bool(cfg.cog)
        conv = cfg.input_conv
        if conv.nch:
            out["channels"] = list(conv.channels[: conv.nch])
        if cfg.has_norm:
            out["norm"] = _NORMS[conv.norm]
        if cfg.nmean:
            out["mean"] = list(conv.mean[: cfg.nmean])
        if cfg.nstd:
            out["std"] = list(conv.std[: cfg.nstd])
        out["tasks"] = [
            {
                "name": _s(t.name),
                "active": bool(t.active),
                "class_names": [_s(t.names[k]) for k in range(t.nnames)],
            }
            for t in cfg.task[: cfg.ntasks]
        ]
        return out
    finally:
        _lib.fhcl_config_free(ctypes.byref(cfg))


# ---------------------------------------------------------------------------
# Results.


class _ResultOwner:
    """Frees a library result when the last array viewing it is gone."""

    def __init__(self, ptr):
        self.ptr = ptr

    def __del__(self):
        if self.ptr:
            _lib.fhcl_result_free(self.ptr)
            self.ptr = None


def _result_dict(ptr, copy):
    r = ptr.contents
    owner = _ResultOwner(ptr)
    out = {}
    for t in range(r.ntasks):
        task = r.task[t]
        n = task.bands * r.rows * r.cols
        buf = (ctypes.c_ubyte * n).from_address(ctypes.addressof(task.data.contents))
        buf._owner = owner  # The view keeps the result alive.
        a = np.frombuffer(buf, dtype=np.uint8).reshape(task.bands, r.rows, r.cols)
        if r.output_type == 0:
            a = a[0]
        out[_s(task.name)] = a.copy() if copy else a
    geo = tuple(r.geotransform) if r.has_geotransform else None
    if copy:
        del owner  # Freed now: no view refers to it.
    return out, geo


# ---------------------------------------------------------------------------
# Contexts and models.


class Context:
    """An OpenCL device with the kernels built.

    :param device: ``"auto"``, ``"gpu"`` or ``"cpu"``
    :param platform: substring of the platform name, e.g. ``"Intel"``
    :param profile: ``"auto"``, ``"cpu"``, ``"igpu"``, ``"dgpu"``, ``"egpu"``
    :param precision: ``"fp32"`` or ``"fp16"`` (weights stored as half)
    :param verbose: 0 silent, 1 messages, 2 details
    :param kernel_profile: time every kernel (see :meth:`print_kernel_profile`)
    :param metamonitor: report progress to MetaMonitor
    :param progress: callable ``(fraction, stage)``
    :param log: callable ``(level, message)``; level 0 warning, 1 message, 2 detail
    """

    def __init__(
        self,
        device=None,
        platform=None,
        profile="auto",
        precision="fp32",
        verbose=0,
        kernel_profile=False,
        metamonitor=True,
        slot_id=None,
        slot_name=None,
        progress=None,
        log=None,
    ):
        if profile not in _PROFILES:
            raise ValueError(f"profile must be one of {_PROFILES}")
        if precision not in _PRECISIONS:
            raise ValueError(f"precision must be one of {_PRECISIONS}")
        o = _CtxOptions()
        _lib.fhcl_ctx_options_default(ctypes.byref(o))
        o.device = _b(device)
        o.platform = _b(platform)
        o.profile = _PROFILES.index(profile)
        o.precision = _PRECISIONS.index(precision)
        o.verbose = verbose
        o.kernel_profile = int(bool(kernel_profile))
        o.metamonitor = int(bool(metamonitor))
        o.slot_id = _b(slot_id)
        o.slot_name = _b(slot_name)
        # The callbacks must outlive the context.
        self._progress = _progress_cb(progress)
        self._log = (
            _LOG() if log is None else _LOG(lambda u, lvl, msg: log(lvl, _s(msg)))
        )
        o.progress = self._progress
        o.log = self._log
        err = _err()
        self._ptr = _lib.fhcl_ctx_create(ctypes.byref(o), err, len(err))
        if not self._ptr:
            _raise(None, err)
        self._models = []

    def _check(self):
        if not self._ptr:
            raise ValueError("context is closed")
        return self._ptr

    @property
    def device_name(self):
        """OpenCL device name."""
        return _s(_lib.fhcl_ctx_device_name(self._check()))

    @property
    def platform_name(self):
        """OpenCL platform name."""
        return _s(_lib.fhcl_ctx_platform_name(self._check()))

    @property
    def profile(self):
        """Device profile in use: ``"cpu"``, ``"igpu"``, ``"dgpu"`` or ``"egpu"``."""
        return _PROFILES[_lib.fhcl_ctx_profile(self._check())]

    @property
    def profile_reason(self):
        """Why the profile was chosen."""
        return _s(_lib.fhcl_ctx_profile_reason(self._check()))

    @property
    def precision(self):
        """``"fp32"`` or ``"fp16"``."""
        return _PRECISIONS[_lib.fhcl_ctx_precision(self._check())]

    @property
    def global_mem(self):
        """Device memory in bytes."""
        return _lib.fhcl_ctx_global_mem(self._check())

    def load(self, name, models_dir=None, download=True):
        """Load a model (fetched first when missing and ``download``).

        :param name: repository (``"LC-A_IR_swintiny-upernet"``) or a
            ``.safetensors`` file
        :rtype: Model
        """
        o = _ModelOptions()
        _lib.fhcl_model_options_default(ctypes.byref(o))
        o.models_dir = _b(models_dir)
        o.download = int(bool(download))
        err = _err()
        ptr = _lib.fhcl_model_load(
            self._check(), _b(name), ctypes.byref(o), err, len(err)
        )
        if not ptr:
            _raise(None, err)
        m = Model(self, ptr)
        self._models.append(m)
        return m

    def print_kernel_profile(self):
        """Print the per-kernel timing table on stderr."""
        fp = _stdio(2)
        _lib.fhcl_print_kernel_profile(self._check(), fp)
        _libc.fclose(ctypes.c_void_p(fp))

    def selftest(self, golden_dir=None, models_dir=None):
        """Check the installed models against the golden PyTorch tiles; prints a
        line per model and returns the number of failures."""
        err = _err()
        fp = _stdio(1)
        rc = _lib.fhcl_selftest(
            self._check(), _b(golden_dir), _b(models_dir), fp, err, len(err)
        )
        _libc.fclose(ctypes.c_void_p(fp))
        if rc < 0:
            _raise(rc, err)
        return rc

    def close(self):
        """Free the models and the device context."""
        for m in self._models:
            m.close()
        self._models = []
        if self._ptr:
            _lib.fhcl_ctx_destroy(self._ptr)
            self._ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        # At interpreter shutdown the library may already be unloaded.
        with contextlib.suppress(Exception):
            self.close()


class _Image:
    """A libflairhubcl image wrapping a numpy array or a raster file."""

    def __init__(self, source, geotransform=None, crs=None):
        err = _err()
        self._keep = None
        if isinstance(source, (str, os.PathLike)):
            self.ptr = _lib.fhcl_image_read(_b(source), err, len(err))
        else:
            a = np.asarray(source)
            if a.ndim == 2:
                a = a[np.newaxis]
            if a.ndim != 3:
                raise ValueError("array must be (bands, rows, cols) or (rows, cols)")
            if a.dtype not in _DTYPES:
                a = a.astype(np.float32)
            a = np.ascontiguousarray(a)  # No copy when already contiguous.
            self._keep = a
            gt = (
                (ctypes.c_double * 6)(*geotransform)
                if geotransform is not None
                else None
            )
            self.ptr = _lib.fhcl_image_from_array(
                a.ctypes.data_as(ctypes.c_void_p),
                _DTYPES[a.dtype],
                a.shape[0],
                a.shape[1],
                a.shape[2],
                gt,
                _b(crs),
                err,
                len(err),
            )
        if not self.ptr:
            _raise(None, err)

    def size(self):
        b, r, c = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        _lib.fhcl_image_size(
            self.ptr, ctypes.byref(b), ctypes.byref(r), ctypes.byref(c)
        )
        return b.value, r.value, c.value

    def free(self):
        if self.ptr:
            _lib.fhcl_image_free(self.ptr)
            self.ptr = None
        self._keep = None

    def __del__(self):
        self.free()


def _zonal_options(tile, margin, output, resolution, cog, name, tasks):
    o = _ZonalOptions()
    _lib.fhcl_zonal_options_default(ctypes.byref(o))
    if tile is not None:
        o.tile = tile
    if margin is not None:
        o.margin = margin
    if output not in _OUTPUTS:
        raise ValueError(f"output must be one of {_OUTPUTS}")
    o.output_type = _OUTPUTS.index(output)
    o.resolution = resolution or 0.0
    o.cog = int(bool(cog))
    o.output_name = _b(name)
    if tasks is not None and not isinstance(tasks, str):
        tasks = ",".join(tasks)
    o.tasks = _b(tasks)
    return o


class Model:
    """A loaded FLAIR-HUB model; made by :meth:`Context.load`."""

    def __init__(self, ctx, ptr):
        self._ctx = ctx
        self._ptr = ptr

    def _check(self):
        if not self._ptr:
            raise ValueError("model is closed")
        return self._ptr

    def _info(self):
        i = _ModelInfo()
        _lib.fhcl_model_info_get(self._check(), ctypes.byref(i))
        return i

    @property
    def info(self):
        """Architecture, input conventions and tasks, as a dict."""
        i = self._info()
        return {
            "path": _s(i.path),
            "repo": _s(i.repo),
            "modality": _s(i.modality),
            "encoder": _s(i.encoder),
            "embed_dim": i.embed_dim,
            "depths": list(i.depths),
            "heads": list(i.heads),
            "window": i.window,
            "in_channels": i.in_channels,
            "min_tile": i.min_tile,
            "card": bool(i.card),
            "tasks": {_s(t.name): t.nclasses for t in i.task[: i.ntasks]},
        }

    @property
    def tasks(self):
        """Task names, in decoder order."""
        i = self._info()
        return [_s(t.name) for t in i.task[: i.ntasks]]

    @property
    def classes(self):
        """Per task, the list of (name, (r, g, b) or None) per class."""
        i = self._info()
        out = {}
        for t in range(i.ntasks):
            lst = []
            for c in range(i.task[t].nclasses):
                rgb = (ctypes.c_ubyte * 3)()
                known = _lib.fhcl_model_class_color(self._ptr, t, c, ctypes.byref(rgb))
                name = _s(_lib.fhcl_model_class_name(self._ptr, t, c))
                lst.append((name, tuple(rgb) if known else None))
            out[_s(i.task[t].name)] = lst
        return out

    @property
    def input(self):
        """Input conventions: dict with ``channels`` (1-based bands),
        ``norm`` (``"custom"``, ``"scaling"``, ``"without"``), ``mean``, ``std``."""
        inp = self._info().input
        n = inp.nch
        return {
            "channels": list(inp.channels[:n]),
            "norm": _NORMS[inp.norm],
            "mean": list(inp.mean[:n]),
            "std": list(inp.std[:n]),
        }

    @input.setter
    def input(self, value):
        cur = self.input
        cur.update(value)
        inp = _Input()
        n = len(cur["channels"])
        inp.nch = n
        for k in range(n):
            inp.channels[k] = int(cur["channels"][k])
            if cur["norm"] == "custom":
                inp.mean[k] = float(cur["mean"][k])
                inp.std[k] = float(cur["std"][k])
        inp.norm = _NORMS.index(cur["norm"])
        err = _err()
        rc = _lib.fhcl_model_set_input(self._check(), ctypes.byref(inp), err, len(err))
        if rc != 0:
            _raise(rc, err)

    def set_class_names(self, task, names):
        """Name the classes of a task (name or index)."""
        t = self.tasks.index(task) if isinstance(task, str) else task
        arr = (ctypes.c_char_p * len(names))(*[_b(n) for n in names])
        err = _err()
        rc = _lib.fhcl_model_set_class_names(
            self._check(), t, len(names), arr, err, len(err)
        )
        if rc != 0:
            _raise(rc, err)

    def predict(
        self,
        image,
        col=0,
        row=0,
        size=None,
        output="argmax",
        geotransform=None,
        crs=None,
        copy=False,
    ):
        """Run the model on one square window of an image.

        :param image: ``(bands, rows, cols)`` numpy array (passed without
            copy when C-contiguous) or a raster path
        :param col, row: top-left pixel of the window (may lie outside)
        :param size: window side, a multiple of 32 and at least the model's
            ``min_tile``; default: the image, rounded up
        :param output: ``"argmax"`` (uint8 class per pixel) or
            ``"class_prob"`` (uint8 255 x softmax per class)
        :param copy: return copies instead of views of library memory
        :returns: dict task -> array ((rows, cols) or (classes, rows, cols))
        """
        img = _Image(image, geotransform, crs)
        try:
            if size is None:
                _, r, c = img.size()
                size = max(-(-max(r - row, c - col) // 32) * 32, self._info().min_tile)
            res, err = ctypes.POINTER(_Result)(), _err()
            if output not in _OUTPUTS:
                raise ValueError(f"output must be one of {_OUTPUTS}")
            rc = _lib.fhcl_predict_tile(
                self._check(),
                img.ptr,
                col,
                row,
                size,
                _OUTPUTS.index(output),
                ctypes.byref(res),
                err,
                len(err),
            )
            if rc != 0:
                _raise(rc, err)
            return _result_dict(res, copy)[0]
        finally:
            img.free()

    def zonal(
        self,
        input_path,
        output_dir=".",
        tile=None,
        margin=None,
        output="argmax",
        resolution=None,
        cog=True,
        name=None,
        tasks=None,
    ):
        """Tile a georeferenced image as flair_zonal_detection does and write
        one GeoTIFF per task; returns the list of output paths."""
        o = _zonal_options(tile, margin, output, resolution, cog, name, tasks)
        err = _err()
        rc = _lib.fhcl_zonal_run(
            self._check(),
            _b(input_path),
            _b(output_dir),
            ctypes.byref(o),
            err,
            len(err),
        )
        if rc != 0:
            _raise(rc, err)
        paths = []
        for t, task in enumerate(self.tasks):
            if tasks is not None and task not in (
                tasks.split(",") if isinstance(tasks, str) else tasks
            ):
                continue
            buf = ctypes.create_string_buffer(4096)
            _lib.fhcl_zonal_output_path(
                self._ptr,
                _b(input_path),
                _b(output_dir),
                ctypes.byref(o),
                t,
                buf,
                len(buf),
            )
            paths.append(_s(buf.value))
        return paths

    def zonal_array(
        self,
        image,
        geotransform=None,
        crs=None,
        tile=None,
        margin=None,
        output="argmax",
        resolution=None,
        tasks=None,
        copy=False,
    ):
        """The tiling of :meth:`zonal` on an array (or raster path), returned
        in memory: ``(dict task -> array, geotransform or None)``."""
        img = _Image(image, geotransform, crs)
        try:
            o = _zonal_options(tile, margin, output, resolution, False, None, tasks)
            res, err = ctypes.POINTER(_Result)(), _err()
            rc = _lib.fhcl_zonal_array(
                self._check(),
                img.ptr,
                ctypes.byref(o),
                ctypes.byref(res),
                err,
                len(err),
            )
            if rc != 0:
                _raise(rc, err)
            return _result_dict(res, copy)
        finally:
            img.free()

    def dump_tile(self, x, path):
        """Validation: write the features and 1/4-scale logits of a normalised
        float32 tile ``x`` (in_channels, S, S) to a safetensors file."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 3 or x.shape[1] != x.shape[2]:
            raise ValueError("x must be (in_channels, S, S)")
        err = _err()
        rc = _lib.fhcl_dump_tile(
            self._check(),
            x.ctypes.data_as(ctypes.c_void_p),
            x.shape[1],
            _b(path),
            err,
            len(err),
        )
        if rc != 0:
            _raise(rc, err)

    def close(self):
        """Free the model's device memory."""
        if self._ptr:
            _lib.fhcl_model_free(self._ptr)
            self._ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
