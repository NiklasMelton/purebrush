"""
Python / PyTorch autograd bridge for the tile-parallel C++17 CPU differentiable
brushstroke rasterizer (`purebrush/_diff_raster_cpu.cpp`).

Compiles the shared library lazily into `purebrush/__pycache__/` (gitignored)
on first use and falls back cleanly if no C++ compiler is available.
"""
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Optional

import torch

_LIB: Optional[ctypes.CDLL] = None
_LOAD_ATTEMPTED: bool = False


def _find_compiler() -> Optional[str]:
    for cand in ("clang++", "g++", "c++"):
        path = shutil.which(cand)
        if path:
            return path
    return None


def _load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _LIB
    _LOAD_ATTEMPTED = True

    src = Path(__file__).resolve().parent / "_diff_raster_cpu.cpp"
    if not src.exists():
        return None

    cache_dir = Path(__file__).resolve().parent / "__pycache__"
    cache_dir.mkdir(parents=True, exist_ok=True)
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    so_path = cache_dir / f"_diff_raster_cpu_{src_hash}{ext}"

    if not so_path.exists():
        compiler = _find_compiler()
        if compiler is None:
            return None
        tmp_path = cache_dir / f"_diff_raster_cpu_{src_hash}_{os.getpid()}{ext}"
        cmd = [
            compiler,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-pthread",
            "-ffast-math",
            "-march=native",
            str(src),
            "-o",
            str(tmp_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            os.replace(tmp_path, so_path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            return None

    try:
        lib = ctypes.CDLL(str(so_path))
        f_ptr = ctypes.POINTER(ctypes.c_float)
        lib.render_strokes_forward_cpu.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr,
        ]
        lib.render_strokes_forward_cpu.restype = None

        lib.render_strokes_backward_cpu.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr,
            f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr,
        ]
        lib.render_strokes_backward_cpu.restype = None
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def is_available() -> bool:
    return _load_lib() is not None


def _ptr(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_float))


class _DiffRasterCPUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, r_seg, colors, alphas, softness, bg):
        lib = _load_lib()
        assert lib is not None, "C++ CPU rasterizer library is not loaded."

        a_c = a.detach().contiguous().to(dtype=torch.float32)
        b_c = b.detach().contiguous().to(dtype=torch.float32)
        r_c = r_seg.detach().contiguous().to(dtype=torch.float32)
        col_c = colors.detach().contiguous().to(dtype=torch.float32)
        alp_c = alphas.detach().contiguous().to(dtype=torch.float32)
        soft_c = softness.detach().contiguous().to(dtype=torch.float32)
        bg_c = bg.detach().contiguous().to(dtype=torch.float32)

        N, M, _ = a_c.shape
        H, W, _ = bg_c.shape
        n_threads = max(1, int(torch.get_num_threads()))
        out = torch.empty((H, W, 3), dtype=torch.float32)

        lib.render_strokes_forward_cpu(
            N, M, H, W, n_threads,
            _ptr(a_c), _ptr(b_c), _ptr(r_c), _ptr(col_c), _ptr(alp_c), _ptr(soft_c), _ptr(bg_c),
            _ptr(out),
        )
        ctx.save_for_backward(a_c, b_c, r_c, col_c, alp_c, soft_c, bg_c)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        lib = _load_lib()
        assert lib is not None
        a_c, b_c, r_c, col_c, alp_c, soft_c, bg_c = ctx.saved_tensors
        g_out_c = grad_out.detach().contiguous().to(dtype=torch.float32)

        N, M, _ = a_c.shape
        H, W, _ = bg_c.shape
        n_threads = max(1, int(torch.get_num_threads()))

        grad_a = torch.empty_like(a_c)
        grad_b = torch.empty_like(b_c)
        grad_r = torch.empty_like(r_c)
        grad_col = torch.empty_like(col_c)
        grad_alp = torch.empty_like(alp_c)
        grad_soft = torch.empty_like(soft_c)
        need_bg = ctx.needs_input_grad[6]
        grad_bg = torch.empty_like(bg_c) if need_bg else None

        lib.render_strokes_backward_cpu(
            N, M, H, W, n_threads,
            _ptr(a_c), _ptr(b_c), _ptr(r_c), _ptr(col_c), _ptr(alp_c), _ptr(soft_c), _ptr(bg_c),
            _ptr(g_out_c),
            _ptr(grad_a), _ptr(grad_b), _ptr(grad_r), _ptr(grad_col), _ptr(grad_alp), _ptr(grad_soft),
            _ptr(grad_bg) if grad_bg is not None else ctypes.POINTER(ctypes.c_float)(),
        )
        return grad_a, grad_b, grad_r, grad_col, grad_alp, grad_soft, grad_bg


def render_strokes_diff_cpu(
    a: torch.Tensor,
    b: torch.Tensor,
    r_seg: torch.Tensor,
    colors: torch.Tensor,
    alphas: torch.Tensor,
    softness: torch.Tensor,
    bg: torch.Tensor,
) -> torch.Tensor:
    return _DiffRasterCPUFn.apply(a, b, r_seg, colors, alphas, softness, bg)
