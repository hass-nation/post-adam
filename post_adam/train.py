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

    torch.manual_seed(train_cfg.seed)
    if device == "cuda":
        torch.cuda.manual_seed(train_cfg.seed)
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats()

    model.to(device)

    train_data, val_data = get_train_val_data(vocab_size=vocab_size)

    history = []
    t_start = time.perf_counter()
    if device == "cuda":
        torch.cuda.synchronize()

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
            peak_vram_mb = (
                torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
            )
            record = {
                "step": step,
                "lr": lr,
                "val_loss": val_loss,
                "wall_clock_s": wall_clock,
                "peak_vram_mb": peak_vram_mb,
            }
            history.append(record)
            if step % train_cfg.log_interval == 0 or step % train_cfg.eval_interval == 0:
                print(f"[{run_name}] step {step:5d} | lr {lr:.2e} | val_loss {val_loss:.4f} "
                      f"| wall_clock {wall_clock:.1f}s | peak_vram {peak_vram_mb:.0f}MB")
            if not math.isfinite(val_loss):
                nan_detected = True
                print(f"[{run_name}] NaN/Inf detected at step {step}, stopping run.")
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
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if not torch.isfinite(grad_norm):
            nan_detected = True
            print(f"[{run_name}] Non-finite grad norm at step {step}, stopping run.")
            break

    if device == "cuda":
        torch.cuda.synchronize()
    total_wall_clock = time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
    )

    best_val_loss = min((r["val_loss"] for r in history), default=float("nan"))
    result = {
        "run_name": run_name,
        "nan_detected": nan_detected,
        "best_val_loss": best_val_loss,
        "final_val_loss": history[-1]["val_loss"] if history else float("nan"),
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
