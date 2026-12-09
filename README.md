# post-adam
working on a optimiser, trying shit out, try to making smth better than sophia, shampoo, adam

Empirical optimizer research & micro-benchmarking testbed on a single **NVIDIA RTX 4070 (12GB)**—exploring matrix-aware, curvature-informed, and memory-efficient alternatives to `AdamW` and `Muon`.

## Goals
1. **Fair Baselines:** Learning-rate sweeps comparing `AdamW` and `Muon` on a ~20M-parameter modern GPT testbed (`RMSNorm`, `RoPE`, `SwiGLU`, `BF16`).
2. **Systems-First Metrics:** Judge optimizers on **validation loss vs. wall-clock time**, **tokens-to-target-loss**, and **peak VRAM**—not just per-step loss curves.
3. **Novel Prototypes:** Iterate on unified 1D/2D matrix updates, low-VRAM momentum states, and schedule-free curvature scaling.

## Quickstart
```bash
python scripts/check_env.py
python scripts/run_sweep.py --optimizer adamw
python scripts/run_sweep.py --optimizer muon