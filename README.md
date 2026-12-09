# post-adam

Empirical optimizer research & micro-benchmarking testbed on a single **NVIDIA RTX 4070 (12GB)** — exploring matrix-aware, curvature-informed alternatives to `AdamW` and `Muon`, on a ~20M-parameter modern GPT testbed (`RMSNorm`, `RoPE`, `SwiGLU`, `BF16`).

## Goals
1. **Fair Baselines:** learning-rate sweeps comparing `AdamW` and `Muon`, never compared at one fixed LR.
2. **Systems-First Metrics:** validation loss vs. wall-clock time and vs. tokens, peak VRAM, and update stability (grad norm, update RMS norm, NaN detection) — not just a single loss curve.
3. **Novel Prototype (H3 / RowAdaptiveMuon):** Muon's orthogonalized momentum direction (Newton-Schulz) combined with a per-output-row Adam-style adaptive magnitude, replacing Muon's static shape-based update scale.

## Repo layout
```
configs/gpt_20m.py           model + training + LR-sweep hyperparameters
post_adam/model.py           ~20M-param GPT (RMSNorm, RoPE, SwiGLU, tied embeddings)
post_adam/data.py            fetches/caches a public-domain text corpus + trains a BPE tokenizer
post_adam/train.py           BF16 training loop, telemetry, JSON/CSV export
post_adam/optimizers/muon.py        Muon baseline (BF16 Newton-Schulz)
post_adam/optimizers/custom.py      H3 (RowAdaptiveMuon) + its Step 10 ablation variants
scripts/check_env.py         CUDA/BF16/torch.compile sanity check
scripts/sanity_2d.py         toy-landscape (Rosenbrock/quadratic) sanity test
scripts/run_sweep.py         4-point LR sweep runner for any optimizer
scripts/compare_sweeps.py    side-by-side comparison table across optimizers
tests/                       pytest suite (model, optimizers, LR schedule, data)
results/                     JSON/CSV run outputs (gitignored) + written findings (e.g. step10_ablation.md)
```

## Setup
```bash
pip install -r requirements.txt
python scripts/check_env.py
```
`check_env.py` verifies PyTorch, CUDA, BF16 support, `torch.compile`, and dataset caching. Confirm `torch.cuda.is_available()` and `torch.cuda.is_bf16_supported()` both report `True` on the RTX 4070 before trusting any wall-clock/VRAM numbers from a sweep.

## Running sweeps
```bash
python scripts/run_sweep.py --optimizer adamw
python scripts/run_sweep.py --optimizer muon
python scripts/run_sweep.py --optimizer custom                       # H3, full (variant v1)
python scripts/run_sweep.py --optimizer custom --custom-variant ortho_only  # ablation variants
python scripts/compare_sweeps.py --custom-variant v1
```
Each run writes `results/<name>_lr<LR>.json` (+`.csv`) per sweep point, a `results/<name>_sweep_summary.json`, and a log file under `results/logs/`. `compare_sweeps.py` reads the summaries and prints/writes a unified comparison table.

Useful overrides for quick dry-runs (CPU or otherwise): `--max-steps`, `--batch-size`, `--eval-iters`, `--eval-interval`. For a statistically defensible comparison (not a single noisy run), add `--n-seeds 3` to average across seeds.

### Custom optimizer variants (`--custom-variant`)
- `v1` — full H3 (orthogonalized direction + row-adaptive magnitude)
- `raw_momentum` — plain momentum SGD, no normalization (ablation baseline)
- `row_norm_only` — row-adaptive magnitude only, no orthogonalization
- `ortho_only` — orthogonalized direction + Muon's static scalar (≈ Muon, reimplemented inside `custom.py` for a controlled ablation)
- `v1_momentum_var` — full H3, but the row-variance estimator uses the momentum-smoothed update instead of the raw gradient

## Sanity-checking the optimizer math
```bash
python scripts/sanity_2d.py
```
Runs AdamW/Muon/H3 on toy ill-conditioned Rosenbrock and quadratic landscapes (each gets its own LR mini-sweep), checking for NaN/Inf and sane update scaling before trusting the optimizer on the real model.

## Tests
```bash
pip install pytest  # included in requirements.txt
pytest
```

## Hardware notes
- BF16 autocast for forward/backward; FP32 optimizer state.
- `torch.set_float32_matmul_precision("high")` is set in `train.py`.
- Between sweep points, `scripts/run_sweep.py` explicitly deletes the model/optimizer and calls `torch.cuda.empty_cache()` / `reset_peak_memory_stats()` so a 12GB card never carries state across points.
