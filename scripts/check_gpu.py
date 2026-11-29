"""Verify CUDA and run a small benchmark; never hides CUDA initialization failures."""

import argparse
import sys
import time

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true", help="Allow an explicit CPU-only check.")
    args = parser.parse_args()
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        if args.cpu:
            print("Device: cpu (explicitly requested)")
            return 0
        print("CUDA is unavailable. Training is blocked; use --cpu only for an explicit smoke check.", file=sys.stderr)
        return 1
    try:
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(device)
        print(f"Device: {props.name}")
        print(f"VRAM: {props.total_memory / 1024**3:.2f} GiB")
        print(f"Allocated: {torch.cuda.memory_allocated(device) / 1024**2:.1f} MiB")
        left = torch.randn((1024, 1024), device=device)
        right = torch.randn((1024, 1024), device=device)
        torch.cuda.synchronize()
        started = time.perf_counter()
        _ = left @ right
        torch.cuda.synchronize()
        print(f"Benchmark: {(time.perf_counter() - started) * 1000:.2f} ms")
    except RuntimeError as error:
        print(f"CUDA initialization failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
