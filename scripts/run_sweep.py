"""
Step 4/5/9: LR sweep runner.

Runs a 4-point learning-rate sweep for a given optimizer against the
~20M-param GPT testbed, writing one results/<optimizer>_lr<LR>.json (+csv)
per sweep point, plus a results/<optimizer>_sweep_summary.json/.csv with
the best-LR comparison row.

Usage:
    python scripts/run_sweep.py --optimizer adamw
    python scripts/run_sweep.py --optimizer muon
    python scripts/run_sweep.py --optimizer custom --custom-variant v1
    python scripts/run_sweep.py --optimizer h1 --h1-variant blend_0.5

VRAM hygiene: each sweep point builds a fresh model/optimizer, trains,
then explicitly deletes them and empties the CUDA cache before the next
point, so a 12GB card never carries state across sweep points.
"""
import argparse
import copy
import csv
import gc
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from configs.gpt_20m import MODEL_CONFIG, TrainConfig, ADAMW_LR_SWEEP, MUON_LR_SWEEP, MUON_ADAMW_LR
from post_adam.model import GPT
from post_adam.train import train, RESULTS_DIR
from post_adam.logging_utils import get_logger

logger = get_logger("post_adam.run_sweep")

if torch.cuda.is_available():
    # Set once at import time, not inside train(): the compile probe below
    # runs torch.compile's first real forward pass before train() is ever
    # called, so setting this only inside train() left Inductor's first
    # compilation using the slower default float32 matmul precision.
    torch.set_float32_matmul_precision("high")


def build_adamw(model: GPT, lr: float, train_cfg: TrainConfig) -> torch.optim.Optimizer:
    # Exclude RMSNorm weights (ndim==1, scale params initialized at 1) from
    # weight decay -- decaying them toward 0 actively fights the norm's job.
    # Standard GPT-2/nanoGPT convention; matters for a fair AdamW baseline.
    decay_params = [p for p in model.parameters() if p.ndim > 1]
    no_decay_params = [p for p in model.parameters() if p.ndim == 1]
    fused_available = torch.cuda.is_available()
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": train_cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=train_cfg.betas,
        fused=fused_available,
    )


def build_muon(model: GPT, lr: float, train_cfg: TrainConfig):
    from post_adam.optimizers.muon import Muon

    matrix_params, other_params = model.named_parameters_2d_1d()
    return Muon(
        muon_params=[p for _, p in matrix_params],
        adamw_params=[p for _, p in other_params],
        lr=lr,
        adamw_lr=MUON_ADAMW_LR,
        weight_decay=train_cfg.weight_decay,
        adamw_betas=train_cfg.betas,
    )


def build_custom(model: GPT, lr: float, train_cfg: TrainConfig, variant: str):
    from post_adam.optimizers.custom import build_optimizer

    return build_optimizer(model, lr, train_cfg, variant=variant)


def build_h1(model: GPT, lr: float, train_cfg: TrainConfig, variant: str):
    from post_adam.optimizers.custom import build_h1_optimizer

    return build_h1_optimizer(model, lr, train_cfg, variant=variant)


def _maybe_compile(model: GPT, train_cfg: TrainConfig):
    """Compile the model if requested, but verify it actually works first.

    torch.compile() itself never fails -- it just wraps the module lazily,
    so a missing/broken backend (e.g. Triton on Windows) only surfaces as a
    TritonMissing/BackendCompilerFailed exception on the *first real forward
    pass*, mid-sweep. Probe with a throwaway forward+backward on a dummy
    batch here, so a broken compile backend falls back to eager once, with
    a warning, instead of crashing an entire LR sweep partway through.
    """
    if not (train_cfg.compile_model and torch.cuda.is_available()):
        return model

    compiled = torch.compile(model)
    try:
        x = torch.randint(0, model.cfg.vocab_size, (2, 8), device="cuda")
        y = torch.randint(0, model.cfg.vocab_size, (2, 8), device="cuda")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, probe_loss = compiled(x, y)
        probe_loss.backward()
        model.zero_grad(set_to_none=True)
        return compiled
    except Exception as e:
        logger.warning(
            f"torch.compile probe failed ({type(e).__name__}: {e}); "
            f"falling back to eager mode for this run."
        )
        model.zero_grad(set_to_none=True)
        return model


def run_point(optimizer_name: str, lr: float, train_cfg: TrainConfig, custom_variant: str = None,
              h1_variant: str = None, seed: int = None):
    train_cfg = copy.deepcopy(train_cfg)
    train_cfg.learning_rate = lr  # drives the cosine schedule train() builds internally
    if seed is not None:
        train_cfg.seed = seed
    seed_suffix = f"_seed{train_cfg.seed}" if seed is not None else ""

    torch.manual_seed(train_cfg.seed)
    model = GPT(copy.deepcopy(MODEL_CONFIG))
    model = model.to("cuda") if torch.cuda.is_available() else model
    model = _maybe_compile(model, train_cfg)

    set_lr_fn = None
    if optimizer_name == "adamw":
        optimizer = build_adamw(model, lr, train_cfg)
        run_name = f"adamw_lr{lr:.0e}{seed_suffix}"
    elif optimizer_name == "muon":
        optimizer = build_muon(model, lr, train_cfg)
        from post_adam.optimizers.muon import muon_set_lr
        set_lr_fn = muon_set_lr
        run_name = f"muon_lr{lr:.0e}{seed_suffix}"
    elif optimizer_name == "custom":
        optimizer = build_custom(model, lr, train_cfg, custom_variant)
        from post_adam.optimizers.custom import row_adaptive_muon_set_lr
        set_lr_fn = row_adaptive_muon_set_lr
        run_name = f"custom_{custom_variant}_lr{lr:.0e}{seed_suffix}"
    elif optimizer_name == "h1":
        optimizer = build_h1(model, lr, train_cfg, h1_variant)
        from post_adam.optimizers.custom import spectral_blend_muon_set_lr
        set_lr_fn = spectral_blend_muon_set_lr
        run_name = f"h1_{h1_variant}_lr{lr:.0e}{seed_suffix}"
    else:
        raise ValueError(f"unknown optimizer {optimizer_name}")

    result = train(model, optimizer, train_cfg, run_name=run_name,
                    vocab_size=MODEL_CONFIG.vocab_size, set_lr_fn=set_lr_fn,
                    extra_log={"optimizer": optimizer_name, "lr": lr})

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer", choices=["adamw", "muon", "custom", "h1"], required=True)
    parser.add_argument("--custom-variant", default="v1")
    parser.add_argument("--h1-variant", default="blend_0.5",
                         help="Spectral-blend interpolation point: blend_0.0 (plain normalized-"
                              "momentum SGD) through blend_1.0 (~= Muon).")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-iters", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--n-seeds", type=int, default=1,
                         help="Run each LR point across this many seeds and report mean+/-std, "
                              "for a defensible comparison instead of a single noisy run.")
    args = parser.parse_args()

    train_cfg = TrainConfig()
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.eval_iters is not None:
        train_cfg.eval_iters = args.eval_iters
    if args.eval_interval is not None:
        train_cfg.eval_interval = args.eval_interval

    # Ablation variants that orthogonalize (v1, ortho_only) live on Muon's LR
    # scale, not AdamW's -- using the wrong grid would under-tune them and
    # violate the project's fair-LR-sweep rule. H1 is always Muon-family
    # (every blend point includes at least some orthogonalization machinery
    # and reuses Muon's static_scale convention), so it always uses Muon's
    # grid regardless of which alpha point is selected.
    orthogonalizing_variants = {"v1", "ortho_only"}
    if args.optimizer == "custom" and args.custom_variant in orthogonalizing_variants:
        lr_grid = MUON_LR_SWEEP
    elif args.optimizer == "h1":
        lr_grid = MUON_LR_SWEEP
    else:
        lr_grid = {"adamw": ADAMW_LR_SWEEP, "muon": MUON_LR_SWEEP, "custom": ADAMW_LR_SWEEP}[args.optimizer]

    sweep_results = []
    for lr in lr_grid:
        seed_metrics = {"best_val_loss": [], "final_val_loss": [], "total_wall_clock_s": [], "peak_vram_mb": []}
        any_nan = False
        for seed_idx in range(args.n_seeds):
            seed = train_cfg.seed + seed_idx
            logger.info(f"\n{'=' * 60}\nSweep point: optimizer={args.optimizer} lr={lr:.0e} "
                        f"seed={seed} ({seed_idx + 1}/{args.n_seeds})\n{'=' * 60}")
            result = run_point(args.optimizer, lr, train_cfg, custom_variant=args.custom_variant,
                                h1_variant=args.h1_variant, seed=seed if args.n_seeds > 1 else None)
            any_nan = any_nan or result["nan_detected"]
            for key in seed_metrics:
                seed_metrics[key].append(result[key])

        def mean_std(values):
            if not values:
                return float("nan"), float("nan")
            m = sum(values) / len(values)
            if len(values) < 2:
                return m, 0.0
            var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
            return m, var ** 0.5

        best_mean, best_std = mean_std(seed_metrics["best_val_loss"])
        final_mean, final_std = mean_std(seed_metrics["final_val_loss"])
        wall_mean, wall_std = mean_std(seed_metrics["total_wall_clock_s"])
        vram_mean, vram_std = mean_std(seed_metrics["peak_vram_mb"])

        sweep_results.append({
            "lr": lr,
            "n_seeds": args.n_seeds,
            "best_val_loss": best_mean,
            "best_val_loss_std": best_std,
            "final_val_loss": final_mean,
            "final_val_loss_std": final_std,
            "total_wall_clock_s": wall_mean,
            "total_wall_clock_s_std": wall_std,
            "peak_vram_mb": vram_mean,
            "peak_vram_mb_std": vram_std,
            "nan_detected": any_nan,
        })

    best = min((r for r in sweep_results if not r["nan_detected"]),
               key=lambda r: r["best_val_loss"], default=None)

    summary = {
        "optimizer": args.optimizer,
        "lr_grid": lr_grid,
        "sweep_results": sweep_results,
        "best_lr": best["lr"] if best else None,
        "best_val_loss": best["best_val_loss"] if best else None,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    if args.optimizer == "custom":
        name = f"custom_{args.custom_variant}_sweep_summary"
    elif args.optimizer == "h1":
        name = f"h1_{args.h1_variant}_sweep_summary"
    else:
        name = f"{args.optimizer}_sweep_summary"
    with open(os.path.join(RESULTS_DIR, f"{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(RESULTS_DIR, f"{name}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_results[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_results)

    logger.info(f"\n{'=' * 60}\nSweep complete: {args.optimizer}")
    for r in sweep_results:
        flag = " [NaN]" if r["nan_detected"] else ""
        std_suffix = f" (+/-{r['best_val_loss_std']:.4f}, n={r['n_seeds']})" if r["n_seeds"] > 1 else ""
        logger.info(f"  lr={r['lr']:.0e}  best_val_loss={r['best_val_loss']:.4f}{std_suffix}  "
                    f"wall_clock={r['total_wall_clock_s']:.1f}s  peak_vram={r['peak_vram_mb']:.0f}MB{flag}")
    if best:
        logger.info(f"Best LR: {best['lr']:.0e} (val_loss={best['best_val_loss']:.4f})")
    logger.info(f"Summary written to results/{name}.json / .csv")


if __name__ == "__main__":
    main()
