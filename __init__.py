"""ComfyUI-NemotronGlue: make NVRTC loadable so ComfyUI-Nemotron-Image can compile its fast decode kernels.

The pack compiles its CUDA kernels at first use through torch.cuda._compile_kernel, which dlopens libnvrtc by bare name
(libnvrtc.so.<cuda major>). The pip package nvidia-cuda-nvrtc keeps it under site-packages/nvidia/*/lib, which is not on
the loader path, so the pack silently falls back to plain PyTorch decode ("plain decode (no CUDA device with NVRTC)"),
minutes slower. Loading the library globally at startup lets the later bare-name dlopen resolve to the same SONAME.
"""
import ctypes
import glob
import logging
import os
import site
import sys

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
log = logging.getLogger("NemotronGlue")


def _candidates():
    roots = []
    try:
        roots += site.getsitepackages()
    except Exception:
        pass
    roots += [p for p in sys.path if p.endswith("site-packages")]
    seen = []
    for r in roots:
        if r not in seen:
            seen.append(r)
    for r in seen:
        for pat in ("nvidia/*/lib/libnvrtc-builtins.so*", "nvidia/*/lib/libnvrtc.so*", "nvidia/*/lib64/libnvrtc.so*"):
            for p in sorted(glob.glob(os.path.join(r, pat))):
                yield p


def _preload():
    if sys.platform == "win32":
        return
    try:
        import torch
        major = int(torch.version.cuda.split(".")[0]) if torch.version.cuda else None
    except Exception as e:
        log.warning("NemotronGlue: torch not importable (%s)", e)
        return
    loaded = []
    # builtins first: libnvrtc dlopens it by name at compile time
    for p in sorted(_candidates(), key=lambda s: "builtins" not in s):
        name = os.path.basename(p)
        if major is not None and f".so.{major}" not in name and not name.endswith(".so"):
            continue
        try:
            ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
            loaded.append(p)
        except OSError as e:
            log.warning("NemotronGlue: could not load %s: %s", p, e)
    log.info("NemotronGlue: preloaded %s", loaded or "NOTHING (no nvidia-cuda-nvrtc found in site-packages)")
    try:
        from torch.cuda._utils import _get_nvrtc_library
        _get_nvrtc_library()
        log.info("NemotronGlue: torch can now find NVRTC (cuda %s)", torch.version.cuda)
    except Exception as e:
        log.warning("NemotronGlue: torch still cannot find NVRTC: %r", e)


try:
    _preload()
except Exception as e:  # never break ComfyUI startup
    log.warning("NemotronGlue: preload failed: %r", e)
