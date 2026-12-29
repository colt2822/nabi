#!/usr/bin/env python3
"""Zero-telemetry local receipt for NaBi v3 VRAM, speed, and GPU-downgrade savings."""

import argparse
import os
import sys

MODELS = {
    "14b": {
        "name": "Qwen3-14B-NABI-3.25bit",
        "fp16_gb": 28.0,
        "nabi_gb": 6.63,
        "vram_device_gb": 6.01,
        "baseline_gpu": "A100 80GB (~$1.64/hr)",
        "baseline_hr": 1.64,
        "gpus": {
            "4090": ("RTX 4090 (24 GB)", 125.0, 0.59),
            "l4": ("NVIDIA L4 (24 GB, 72W)", 35.7, 0.44),
            "3060ti": ("RTX 3060 Ti (8 GB)", 61.7, 0.00),
        },
    },
    "32b": {
        "name": "Qwen3-32B-NABI-3.25bit",
        "fp16_gb": 64.0,
        "nabi_gb": 13.94,
        "vram_device_gb": 12.83,
        "baseline_gpu": "A100 80GB (~$1.64/hr)",
        "baseline_hr": 1.64,
        "gpus": {
            "4090": ("RTX 4090 (24 GB)", 60.0, 0.59),
            "l4": ("NVIDIA L4 (24 GB, 72W)", 16.7, 0.44),
            "p40": ("Tesla P40 (24 GB, sm_61)", 15.9, 0.00),
        },
    },
}


def detect_model_from_path(path: str) -> str:
    low = os.path.basename(path).lower()
    if "32b" in low:
        return "32b"
    return "14b"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Print local NaBi v3 VRAM and RunPod GPU-downgrade savings (zero telemetry)."
    )
    parser.add_argument("--model", choices=["14b", "32b"], help="Model preset (14b or 32b)")
    parser.add_argument("--nabi", help="Path to a .nabi model file (auto-detects 14b/32b)")
    parser.add_argument(
        "--gpu",
        choices=["4090", "l4", "3060ti", "p40"],
        help="Target GPU for speed and RunPod downgrade comparison",
    )
    args = parser.parse_args()

    key = args.model
    if not key and args.nabi:
        key = detect_model_from_path(args.nabi)
    if not key:
        key = "14b"

    m = MODELS[key]
    gpu_key = args.gpu or ("4090" if "4090" in m["gpus"] else next(iter(m["gpus"])))
    if gpu_key not in m["gpus"]:
        gpu_key = next(iter(m["gpus"]))
    gpu_label, tok_s, target_hr = m["gpus"][gpu_key]

    vram_saved = m["fp16_gb"] - m["vram_device_gb"]
    pct_saved = (vram_saved / m["fp16_gb"]) * 100.0
    hr_saved = max(0.0, m["baseline_hr"] - target_hr)
    yr_saved = hr_saved * 24 * 365

    print(f"NaBi v3 Local Receipt (zero telemetry)")
    print(f"  Model:         {m['name']}")
    print(f"  FP16 size:     {m['fp16_gb']:.2f} GB")
    print(f"  NaBi 3.25-bit: {m['vram_device_gb']:.2f} GB device ({m['nabi_gb']:.2f} GB file)")
    print(f"  VRAM saved:    {vram_saved:.2f} GB ({pct_saved:.1f}% reduction)")
    print(f"  Target GPU:    {gpu_label}")
    print(f"  Greedy speed:  {tok_s:.1f} tok/s")
    print(f"  Downgrade:     {m['baseline_gpu']} -> ${target_hr:.2f}/hr")
    print(f"  Est. savings:  ${hr_saved:.2f}/hr (${yr_saved:,.0f}/yr at 24/7)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
