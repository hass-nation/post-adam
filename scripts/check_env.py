"""
Step 1: Environment & hardware sanity check for the post-adam testbed.

Verifies PyTorch version, CUDA availability, BF16 support, torch.compile
availability, and that the HF `datasets` cache is reachable. Run this first
on the target machine (RTX 4070) before any training.
"""
import sys
import time

import torch


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def check_torch_version() -> None:
    section("PyTorch / Python")
    print(f"Python version   : {sys.version.split()[0]}")
    print(f"PyTorch version   : {torch.__version__}")


def check_cuda() -> bool:
    section("CUDA")
    available = torch.cuda.is_available()
    print(f"CUDA available    : {available}")
    if not available:
        print("No CUDA device visible. Skipping GPU-specific checks "
              "(expected if not running on the RTX 4070 host).")
        return False

    device_count = torch.cuda.device_count()
    print(f"Device count      : {device_count}")
    for i in range(device_count):
        props = torch.cuda.get_device_properties(i)
        print(f"  [{i}] {props.name} | "
              f"{props.total_memory / (1024 ** 3):.1f} GB | "
              f"SM {props.major}.{props.minor}")
    return True


def check_bf16(cuda_available: bool) -> None:
    section("BF16 support")
    if not cuda_available:
        print("Skipped (no CUDA device).")
        return

    supported = torch.cuda.is_bf16_supported()
    print(f"torch.cuda.is_bf16_supported(): {supported}")
    if not supported:
        print("WARNING: BF16 not supported on this GPU. "
              "Ada Lovelace (RTX 4070) should report True.")
        return

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    a = torch.randn(4096, 4096, device=device)
    b = torch.randn(4096, 4096, device=device)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(20):
            c = a @ b
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print(f"BF16 matmul smoke test OK (20x 4096^2 matmuls in {elapsed:.3f}s)")
    print(f"Result dtype       : {c.dtype}")
    del a, b, c
    torch.cuda.empty_cache()


def check_compile() -> None:
    section("torch.compile")
    try:
        @torch.compile
        def f(x):
            return x * 2 + 1

        x = torch.randn(8, 8)
        y = f(x)
        print(f"torch.compile availability: OK (output shape {tuple(y.shape)})")
    except Exception as e:
        print(f"torch.compile unavailable or failed: {e}")


def check_dataset_cache() -> None:
    section("Dataset caching")
    try:
        import datasets
        from datasets import config as ds_config
        print(f"datasets version   : {datasets.__version__}")
        print(f"HF cache dir       : {ds_config.HF_DATASETS_CACHE}")
    except ImportError:
        print("`datasets` package not installed. "
              "Install with `pip install datasets` before Step 3 if you "
              "plan to stream a real corpus; a synthetic token stream also "
              "works for the testbed.")


def main() -> None:
    check_torch_version()
    cuda_available = check_cuda()
    check_bf16(cuda_available)
    check_compile()
    check_dataset_cache()
    section("Summary")
    if cuda_available and torch.cuda.is_bf16_supported():
        print("Ready for BF16 training on GPU.")
    else:
        print("Running without confirmed GPU/BF16 support — "
              "run this script on the RTX 4070 host before training.")


if __name__ == "__main__":
    main()
