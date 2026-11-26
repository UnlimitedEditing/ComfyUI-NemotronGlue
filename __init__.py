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


def _set_cuda_home():
    """torch's NVRTC helper calls cpp_extension.include_paths("cuda"), which raises OSError when CUDA_HOME is unset (no CUDA
    toolkit on the runner, only pip packages). Point it at the pip layout that carries the headers (cuda_fp16.h etc.)."""
    import torch.utils.cpp_extension as ce
    if ce.CUDA_HOME and os.path.isdir(os.path.join(ce.CUDA_HOME, "include")):
        log.info("NemotronGlue: CUDA_HOME already %s", ce.CUDA_HOME)
        return
    roots = []
    try:
        roots += site.getsitepackages()
    except Exception:
        pass
    roots += [p for p in sys.path if p.endswith("site-packages")]
    for r in roots:
        for hdr in sorted(glob.glob(os.path.join(r, "nvidia", "*", "include", "cuda_fp16.h"))):
            home = os.path.dirname(os.path.dirname(hdr))
            ce.CUDA_HOME = home
            os.environ["CUDA_HOME"] = home
            log.info("NemotronGlue: CUDA_HOME set to %s", home)
            return
    log.warning("NemotronGlue: no nvidia/*/include/cuda_fp16.h found; CUDA_HOME stays unset (pip nvidia-cuda-runtime missing?)")


def _probe():
    """Run the pack's own availability test but WITHOUT its blanket except, so the real reason is in the log."""
    import importlib.util
    import traceback
    import torch
    if not torch.cuda.is_available():
        log.warning("NemotronGlue probe: no CUDA device")
        return
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(os.path.dirname(here), "ComfyUI-Nemotron-Image", "nemotron_image", "kernels.py")
    log.info("NemotronGlue probe: torch %s cuda %s, kernels at %s (exists=%s)", torch.__version__, torch.version.cuda, path,
             os.path.isfile(path))
    try:
        # trivial kernel first: separates 'NVRTC cannot compile at all' from 'the pack's source fails'
        torch.cuda._compile_kernel('extern "C" __global__ void k(float* x){ x[0] = 1.0f; }', "k", nvcc_options=["-std=c++17"])
        log.info("NemotronGlue probe: trivial NVRTC kernel compiled OK")
    except Exception:
        log.warning("NemotronGlue probe: trivial kernel FAILED: %s", traceback.format_exc())
    if os.path.isfile(path):
        try:
            spec = importlib.util.spec_from_file_location("_nemotron_kernels_probe", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod._kernel("dense", torch.cuda.current_device(), mod._defines())
            log.info("NemotronGlue probe: pack kernel 'dense' compiled OK")
        except Exception:
            log.warning("NemotronGlue probe: pack kernel 'dense' FAILED: %s", traceback.format_exc())


try:
    _preload()
except Exception as e:  # never break ComfyUI startup
    log.warning("NemotronGlue: preload failed: %r", e)
try:
    _set_cuda_home()
except Exception as e:
    log.warning("NemotronGlue: CUDA_HOME fix failed: %r", e)
try:
    _probe()
except Exception as e:
    log.warning("NemotronGlue probe crashed: %r", e)
