# post-adam

Empirical optimizer research and a micro-benchmarking testbed on a single **NVIDIA RTX 4070 (12 GB)**. The goal is to compare matrix-aware, curvature-informed and memory-efficient alternatives to `AdamW` and `Muon`, and to decide with numbers rather than per-step loss curves.

## Goals

1. **Fair baselines:** learning-rate sweeps comparing `AdamW` and `Muon` on a ~20M-parameter GPT testbed (`RMSNorm`, `RoPE`, `SwiGLU`, `BF16`).
2. **Systems-first metrics:** judge optimizers on validation loss against wall-clock time, tokens to a target loss, and peak VRAM, not only loss per step.
3. **Novel prototypes:** iterate on unified 1D/2D matrix updates, low-VRAM momentum states and schedule-free curvature scaling.

## Quickstart

```bash
python scripts/check_env.py
python scripts/run_sweep.py --optimizer adamw
python scripts/run_sweep.py --optimizer muon
```

Results are written to `results/`; configuration lives in `configs/`.
