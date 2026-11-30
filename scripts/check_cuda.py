"""Checks that PyTorch sees the GPU and can run a kernel on it.

RTX 50-series cards fail with "no kernel image is available" on PyTorch builds older
than 2.7 / CUDA 12.8; this catches that before a training run does.
"""

import sys


def main() -> int:
    try:
        import torch
    except ImportError:
        print("PyTorch is not installed. See README: install it from the cu128 index.")
        return 1

    print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("CUDA is not available: training will fall back to CPU.")
        return 1

    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU: {name} (compute {cap[0]}.{cap[1]}, {mem:.1f} GB)")

    try:
        x = torch.randn(1024, 1024, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            y = x @ x
        torch.cuda.synchronize()
        print(f"Kernel test passed ({y.dtype}).")
    except RuntimeError as e:
        print(f"Kernel test failed: {e}")
        print("Reinstall PyTorch from https://download.pytorch.org/whl/cu128")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
