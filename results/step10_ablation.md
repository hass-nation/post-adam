# Step 10 — Ablation: decomposing H3 (RowAdaptiveMuon)

**Setup**: CPU-scale diagnostic (15 steps, batch=4, full 20M-param GPT testbed),
each variant swept on its appropriate LR grid (AdamW's `[1e-4, 3e-4, 1e-3, 3e-3]`
for non-orthogonalizing variants, Muon's `[3e-4, 1e-3, 3e-3, 1e-2]` for
orthogonalizing ones, per the project's fair-LR-sweep rule). Initial val_loss: 9.1014.

| Variant | Orthogonalization | Row-adaptive scale | Best LR | Best val_loss |
|---|---|---|---|---|
| `raw_momentum` | no | no | 3e-3 | 9.0607 |
| `row_norm_only` | no | yes | 3e-3 | 8.1536 |
| `ortho_only` (~Muon) | yes | no | 1e-2 | 8.8046 |
| `v1` (full H3) | yes | yes | 3e-4 | **7.8591** |

**Ranking (best to worst)**: full H3 < row_norm_only < ortho_only (~Muon) < raw_momentum.

**Conclusion**: the row-adaptive magnitude component is the dominant single
driver of H3's gains — `row_norm_only` alone already beats the
orthogonalization-only (Muon-equivalent) variant at this scale.
Orthogonalization alone contributes only a modest improvement over no
normalization at all (`raw_momentum`). Combining both (full H3) outperforms
either component in isolation, meaning they're complementary rather than
redundant — consistent with the Step 6 hypothesis that Muon's main gap
relative to AdamW-style optimizers is its lack of gradient-adaptive
step-size calibration, not its orthogonalized direction.

**Caveats** (this is a diagnostic, not the final decision):
- 15 steps is deep in the early-transient regime, far short of the real
  2000-step cosine-schedule run in `configs/gpt_20m.py`.
- CPU-only; no real BF16 numerics or VRAM signal.
- `ortho_only`'s best LR (1e-2) sits at its grid's edge, same as full Muon's
  own Step 9 best LR — it may still want to go higher.
- The real verdict on whether H3 improves on Muon requires running
  `scripts/run_sweep.py` for all variants at the full config on the RTX 4070.
