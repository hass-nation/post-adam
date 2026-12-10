"""
Step 3: training loop + telemetry for the post-adam GPT testbed.

BF16 autocast forward/backward, fp32 optimizer state, cosine warmup/decay
LR schedule, wall-clock timing via torch.cuda.synchronize(), peak VRAM
tracking, and JSON/CSV metric export to results/.

Usage (as a library): call `train(model, optimizer, train_cfg, run_name)`
from scripts/run_sweep.py, which builds the model/optimizer per sweep point.
"""
import csv
import json
import math
import os
import time

import numpy as np
import torch

from post_adam.data import get_train_val_data
from post_adam.logging_utils import get_logger


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def get_batch(data: np.ndarray, batch_size: int, block_size: int, device: str):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if device == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


def cosine_lr(step: int, base_lr: float, warmup_steps: int, max_steps: int, min_lr_ratio: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return base_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * min_lr_ratio + (base_lr - base_lr * min_lr_ratio) * coeff


@torch.no_grad()
def evaluate(model, val_data, train_cfg, device, amp_dtype):
    model.eval()
    losses = []
    for _ in range(train_cfg.eval_iters):
        x, y = get_batch(val_data, train_cfg.batch_size, train_cfg.block_size, device)
        if device == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def set_lr(optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)


@torch.no_grad()
def _evaluate_with_ema(model, ema_params, val_data, train_cfg, device, amp_dtype):
    """Evaluates val_loss using a weight EMA (Polyak average) instead of
    the live weights, without disturbing live training state: swaps the
    EMA values in, runs the normal eval, then swaps the live values back.

    Rationale: every real GPU sweep run so far (AdamW, Muon, H1) showed
    val_loss improving then degrading late in training even as LR decays
    -- classic small-corpus overfitting. EMA evaluation is a well-
    established, near-free (one extra eval_iters-sized forward pass,
    no extra backward/optimizer step) way to test whether that late-
    training degradation is recoverable, for any optimizer, without
    inventing or sweeping a new one.
    """
    live_params = [p.detach().clone() for p in model.parameters()]
    for p, ema_p in zip(model.parameters(), ema_params):
        p.copy_(ema_p)
    ema_val_loss = evaluate(model, val_data, train_cfg, device, amp_dtype)
    for p, live_p in zip(model.parameters(), live_params):
        p.copy_(live_p)
    return ema_val_loss


def train(model, optimizer, train_cfg, run_name: str, vocab_size: int,
          set_lr_fn=None, extra_log: dict = None):
    """Runs one full training run and writes results/<run_name>.json + .csv.

    set_lr_fn(optimizer, lr): custom LR setter for optimizers with multiple
    param groups at different scales (e.g. Muon's matrix vs. 1D groups).
    Defaults to set_lr(), which scales every group by its own `lr_scale`.
    """
    device = train_cfg.device if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if train_cfg.dtype == "bfloat16" else torch.float16
    set_lr_fn = set_lr_fn or set_lr
    logger = get_logger("post_adam.train", run_name=run_name)

    torch.manual_seed(train_cfg.seed)
    if device == "cuda":
        torch.cuda.manual_seed(train_cfg.seed)
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats()

    model.to(device)

    # Initialized to the model's starting weights (not zero), so the EMA
    # needs no separate bias correction -- it's exact at step 0 and
    # smoothly tracks the live weights from there.
    ema_params = [p.detach().clone() for p in model.parameters()] if train_cfg.track_ema else None

    train_data, val_data = get_train_val_data(vocab_size=vocab_size)

    history = []
    t_start = time.perf_counter()
    if device == "cuda":
        torch.cuda.synchronize()

    # GPU-resident accumulators for update-stability metrics (grad norm,
    # update RMS norm) and a non-finite flag -- accumulated every step as
    # pure tensor ops, synced to host (.item()) only at eval/log cadence,
    # per the project's "no CPU-GPU sync in the inner loop" rule.
    grad_norm_accum = torch.zeros((), device=device)
    update_rms_accum = torch.zeros((), device=device)
    nonfinite_accum = torch.zeros((), device=device, dtype=torch.int64)
    accum_count = 0
    n_tokens_per_step = train_cfg.batch_size * train_cfg.block_size * train_cfg.grad_accum_steps

    nan_detected = False
    for step in range(train_cfg.max_steps + 1):
        lr = cosine_lr(step, train_cfg.learning_rate, train_cfg.warmup_steps,
                        train_cfg.max_steps, train_cfg.min_lr_ratio)
        set_lr_fn(optimizer, lr)

        if step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps:
            if device == "cuda":
                torch.cuda.synchronize()
            wall_clock = time.perf_counter() - t_start
            val_loss = evaluate(model, val_data, train_cfg, device, amp_dtype)
            ema_val_loss = (
                _evaluate_with_ema(model, ema_params, val_data, train_cfg, device, amp_dtype)
                if ema_params is not None else float("nan")
            )
            peak_vram_mb = (
                torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
            )
            # Single sync point for all accumulated per-step stability metrics.
            had_nonfinite = bool(nonfinite_accum.item())
            avg_grad_norm = (grad_norm_accum / accum_count).item() if accum_count else float("nan")
            avg_update_rms = (update_rms_accum / accum_count).item() if accum_count else float("nan")
            grad_norm_accum.zero_()
            update_rms_accum.zero_()
            nonfinite_accum.zero_()
            accum_count = 0

            record = {
                "step": step,
                "n_tokens": step * n_tokens_per_step,
                "lr": lr,
                "val_loss": val_loss,
                "ema_val_loss": ema_val_loss,
                "wall_clock_s": wall_clock,
                "peak_vram_mb": peak_vram_mb,
                "grad_norm": avg_grad_norm,
                "update_rms": avg_update_rms,
            }
            history.append(record)
            if step % train_cfg.log_interval == 0 or step % train_cfg.eval_interval == 0:
                ema_suffix = f" | ema_val_loss {ema_val_loss:.4f}" if ema_params is not None else ""
                logger.info(f"[{run_name}] step {step:5d} | lr {lr:.2e} | val_loss {val_loss:.4f}"
                            f"{ema_suffix} | wall_clock {wall_clock:.1f}s | peak_vram {peak_vram_mb:.0f}MB "
                            f"| grad_norm {avg_grad_norm:.3e} | update_rms {avg_update_rms:.3e}")
            if not math.isfinite(val_loss) or had_nonfinite:
                nan_detected = True
                logger.warning(f"[{run_name}] NaN/Inf detected at step {step}, stopping run.")
                break

        if step == train_cfg.max_steps:
            break

        for micro_step in range(train_cfg.grad_accum_steps):
            x, y = get_batch(train_data, train_cfg.batch_size, train_cfg.block_size, device)
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
            (loss / train_cfg.grad_accum_steps).backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)

        params_before = [p.detach().clone() for p in model.parameters()]
        optimizer.step()
        update_sq_sum = torch.zeros((), device=device)
        update_numel = 0
        for p, p_before in zip(model.parameters(), params_before):
            update_sq_sum += (p.detach() - p_before).float().pow(2).sum()
            update_numel += p.numel()
        update_rms = (update_sq_sum / update_numel).sqrt()

        if ema_params is not None:
            for p, ema_p in zip(model.parameters(), ema_params):
                ema_p.mul_(train_cfg.ema_decay).add_(p.detach(), alpha=1 - train_cfg.ema_decay)

        optimizer.zero_grad(set_to_none=True)

        grad_norm_accum += grad_norm.detach()
        update_rms_accum += update_rms.detach()
        nonfinite_accum += (~torch.isfinite(grad_norm)).to(torch.int64)
        accum_count += 1

    if device == "cuda":
        torch.cuda.synchronize()
    total_wall_clock = time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
    )

    best_val_loss = min((r["val_loss"] for r in history), default=float("nan"))
    ema_losses = [r["ema_val_loss"] for r in history if math.isfinite(r["ema_val_loss"])]
    best_ema_val_loss = min(ema_losses) if ema_losses else float("nan")
    result = {
        "run_name": run_name,
        "nan_detected": nan_detected,
        "best_val_loss": best_val_loss,
        "final_val_loss": history[-1]["val_loss"] if history else float("nan"),
        "best_ema_val_loss": best_ema_val_loss,
        "final_ema_val_loss": history[-1]["ema_val_loss"] if history else float("nan"),
        "total_wall_clock_s": total_wall_clock,
        "peak_vram_mb": peak_vram_mb,
        "train_cfg": {k: v for k, v in vars(train_cfg).items()},
        "history": history,
    }
    if extra_log:
        result.update(extra_log)

    _write_results(run_name, result, history)
    return result


def _write_results(run_name: str, result: dict, history: list) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, f"{run_name}.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)

    csv_path = os.path.join(RESULTS_DIR, f"{run_name}.csv")
    if history:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
