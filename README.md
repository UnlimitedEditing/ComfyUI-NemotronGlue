# ComfyUI-NemotronGlue

Tiny glue for [ComfyUI-Nemotron-Image](https://github.com/PedroMarinhoDev/ComfyUI-Nemotron-Image): preloads `libnvrtc`
from the pip `nvidia-cuda-nvrtc` package so the pack's NVRTC-compiled decode kernels are used instead of the (very slow)
plain PyTorch path. Adds no nodes. Logs `NemotronGlue: ...` lines at startup.
