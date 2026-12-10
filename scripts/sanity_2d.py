"""
Step 7: toy-landscape dimensional sanity test for H3 (RowAdaptiveMuon),
benchmarked against AdamW and vanilla Muon.

H3's hypothesis (Step 6) is specifically about *heterogeneous per-row
curvature* within a matrix -- Muon's single static shape-scalar should
underserve rows with very different conditioning, while H3's per-row
adaptive magnitude should handle them more evenly. A plain scalar 2D
Rosenbrock can't exercise that (there's no "row" structure), so this
script runs three landscapes:

  A. Classic scalar 2D Rosenbrock (x, y) as a degenerate (1, 2) matrix --
     a basic "does this degrade gracefully / zero NaNs" check for Muon
     and H3 when there's no row structure to exploit.
  B. Batched Rosenbrock: R independent (x_i, y_i) problems stacked as a
     (R, 2) matrix, with the Rosenbrock curvature coefficient b_i
     log-spaced across rows -- heterogeneous per-row ill-conditioning,
     directly probing H3's hypothesis.
  C. Batched anisotropic quadratic: R independent 2D quadratic bowls
     stacked as (R, 2), condition number per row log-spaced up to 1e4.

Each optimizer gets its own LR mini-sweep per landscape (never compared
at one fixed LR, per the project's fair-sweep rule). Reports best final
loss, update RMS, grad norm, and a NaN/Inf flag.
"""
import copy
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from post_adam.optimizers.muon import Muon, muon_set_lr
from post_adam.optimizers.custom import (
    RowAdaptiveMuon, row_adaptive_muon_set_lr,
    SpectralBlendMuon, spectral_blend_muon_set_lr,
)


def rosenbrock_loss(W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # W: (R, 2) -> columns (x, y); b: (R,) per-row curvature coefficient.
    x, y = W[:, 0], W[:, 1]
    return ((1 - x) ** 2 + b * (y - x ** 2) ** 2).sum()


def quadratic_loss(W: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    # W: (R, 2); cond: (R,) per-row condition number -> eigenvalues (1, cond_i).
    x, y = W[:, 0], W[:, 1]
    return (0.5 * (x ** 2 + cond * y ** 2)).sum()


def run_adamw(W0: torch.Tensor, loss_fn, lr: float, steps: int):
    W = W0.clone().requires_grad_(True)
    opt = torch.optim.AdamW([W], lr=lr, weight_decay=0.0)
    return _run_loop(W, opt, loss_fn, lr_setter=None, steps=steps)


def run_muon(W0: torch.Tensor, loss_fn, lr: float, steps: int):
    W = W0.clone().requires_grad_(True)
    opt = Muon(muon_params=[W], adamw_params=[], lr=lr)
    return _run_loop(W, opt, loss_fn, lr_setter=lambda o, l: muon_set_lr(o, l), steps=steps, fixed_lr=lr)


def run_row_adaptive_muon(W0: torch.Tensor, loss_fn, lr: float, steps: int):
    W = W0.clone().requires_grad_(True)
    opt = RowAdaptiveMuon(muon_params=[W], adamw_params=[], lr=lr)
    return _run_loop(W, opt, loss_fn, lr_setter=lambda o, l: row_adaptive_muon_set_lr(o, l), steps=steps, fixed_lr=lr)


def run_spectral_blend_muon(W0: torch.Tensor, loss_fn, lr: float, steps: int):
    W = W0.clone().requires_grad_(True)
    opt = SpectralBlendMuon(muon_params=[W], adamw_params=[], lr=lr, alpha=0.5)
    return _run_loop(W, opt, loss_fn, lr_setter=lambda o, l: spectral_blend_muon_set_lr(o, l), steps=steps, fixed_lr=lr)


def _run_loop(W, opt, loss_fn, lr_setter, steps: int, fixed_lr: float = None):
    losses = []
    update_rms_history = []
    grad_norm_history = []
    nan_detected = False

    for step in range(steps):
        if lr_setter is not None:
            lr_setter(opt, fixed_lr)

        opt.zero_grad(set_to_none=True)
        loss = loss_fn(W)
        loss.backward()

        grad_norm = W.grad.norm().item()
        grad_norm_history.append(grad_norm)

        W_before = W.detach().clone()
        opt.step()
        update_rms = (W.detach() - W_before).pow(2).mean().sqrt().item()
        update_rms_history.append(update_rms)

        loss_val = loss.item()
        losses.append(loss_val)

        if not (math.isfinite(loss_val) and math.isfinite(grad_norm) and math.isfinite(update_rms)):
            nan_detected = True
            break

    return {
        "final_loss": losses[-1] if losses else float("nan"),
        "best_loss": min(losses) if losses else float("nan"),
        "mean_update_rms": sum(update_rms_history) / len(update_rms_history) if update_rms_history else float("nan"),
        "mean_grad_norm": sum(grad_norm_history) / len(grad_norm_history) if grad_norm_history else float("nan"),
        "nan_detected": nan_detected,
        "n_steps_completed": len(losses),
    }


def sweep_lr(runner, W0, loss_fn, lr_grid, steps: int):
    results = []
    for lr in lr_grid:
        r = run_fn_safe(runner, W0, loss_fn, lr, steps)
        r["lr"] = lr
        results.append(r)
    valid = [r for r in results if not r["nan_detected"]]
    best = min(valid, key=lambda r: r["best_loss"]) if valid else min(results, key=lambda r: r["n_steps_completed"])
    return results, best


def run_fn_safe(runner, W0, loss_fn, lr, steps):
    try:
        return runner(W0, loss_fn, lr, steps)
    except Exception as e:
        return {"final_loss": float("nan"), "best_loss": float("nan"), "mean_update_rms": float("nan"),
                "mean_grad_norm": float("nan"), "nan_detected": True, "n_steps_completed": 0, "error": str(e)}


def print_landscape_report(name: str, W0: torch.Tensor, loss_fn, lr_grid: dict, steps: int):
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
    runners = {"AdamW": run_adamw, "Muon": run_muon, "RowAdaptiveMuon (H3)": run_row_adaptive_muon,
               "SpectralBlendMuon (H1)": run_spectral_blend_muon}

    for opt_name, runner in runners.items():
        results, best = sweep_lr(runner, W0, loss_fn, lr_grid[opt_name], steps)
        print(f"\n  {opt_name}:")
        for r in results:
            flag = " [NaN/Inf]" if r["nan_detected"] else ""
            print(f"    lr={r['lr']:.1e}  best_loss={r['best_loss']:.6f}  "
                  f"final_loss={r['final_loss']:.6f}  update_rms={r['mean_update_rms']:.4e}  "
                  f"grad_norm={r['mean_grad_norm']:.4e}  steps={r['n_steps_completed']}{flag}")
        print(f"  -> best: lr={best['lr']:.1e}, best_loss={best['best_loss']:.6f}")


def main():
    torch.manual_seed(0)
    steps = 500

    adamw_grid = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    muon_grid = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    lr_grid = {"AdamW": adamw_grid, "Muon": muon_grid, "RowAdaptiveMuon (H3)": muon_grid,
               "SpectralBlendMuon (H1)": muon_grid}

    # --- A: classic scalar 2D Rosenbrock, as a degenerate (1,2) matrix ---
    W0_a = torch.tensor([[-1.5, 2.0]])
    b_a = torch.tensor([100.0])
    print_landscape_report(
        "A. Classic scalar 2D Rosenbrock (degenerate 1x2 matrix, b=100)",
        W0_a, lambda W: rosenbrock_loss(W, b_a), lr_grid, steps,
    )

    # --- B: batched Rosenbrock, heterogeneous per-row curvature ---
    R = 12
    b_b = torch.logspace(0, 3, R)  # curvature coefficient from 1 to 1000 across rows
    torch.manual_seed(1)
    W0_b = torch.empty(R, 2).uniform_(-2.0, 2.0)
    print_landscape_report(
        f"B. Batched Rosenbrock, R={R} rows, b in [1, 1000] (heterogeneous curvature)",
        W0_b, lambda W: rosenbrock_loss(W, b_b), lr_grid, steps,
    )

    # --- C: batched anisotropic quadratic, condition number spread ---
    cond_c = torch.logspace(0, 4, R)  # condition number from 1 to 1e4 across rows
    torch.manual_seed(2)
    W0_c = torch.empty(R, 2).uniform_(-2.0, 2.0)
    print_landscape_report(
        f"C. Batched anisotropic quadratic, R={R} rows, condition number in [1, 1e4]",
        W0_c, lambda W: quadratic_loss(W, cond_c), lr_grid, steps,
    )


if __name__ == "__main__":
    main()
