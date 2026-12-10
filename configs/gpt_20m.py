"""
Step 2: hyperparameters for the ~20M-param GPT testbed, plus Step 4-9
sweep hyperparameters shared by AdamW / Muon / custom optimizer runs.

Model sized to land near 20M total params and fit comfortably under 4GB
VRAM on a 12GB RTX 4070 so a full 4-point LR sweep runs in minutes.
"""
from dataclasses import dataclass, field

from post_adam.model import GPTConfig


MODEL_CONFIG = GPTConfig(
    vocab_size=8192,
    block_size=256,
    n_layer=8,
    n_head=8,
    n_embd=416,
    mlp_hidden_mult=8 / 3,
    mlp_hidden_round=8,
    rope_theta=10000.0,
    tie_embeddings=True,
    dropout=0.0,
)
# -> ~20.05M total params / ~16.65M non-embedding params


@dataclass
class TrainConfig:
    # Data
    batch_size: int = 64
    grad_accum_steps: int = 1
    block_size: int = MODEL_CONFIG.block_size

    # Schedule
    max_steps: int = 2000
    warmup_steps: int = 100
    min_lr_ratio: float = 0.1  # cosine decays to lr * min_lr_ratio

    # Optimization (defaults; overridden per-sweep-point by run_sweep.py)
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0

    # Eval / logging
    eval_interval: int = 100
    eval_iters: int = 20
    log_interval: int = 10

    # System
    seed: int = 1337
    device: str = "cuda"
    dtype: str = "bfloat16"
    compile_model: bool = True

    # Weight EMA (Polyak averaging): tracked as a free diagnostic metric
    # ("ema_val_loss" alongside "val_loss" in history), not used to pick
    # the sweep's reported best_val_loss. Costs one extra eval_iters-sized
    # eval pass at each eval_interval -- negligible next to eval_interval
    # training steps. See post_adam/train.py's _evaluate_with_ema.
    track_ema: bool = True
    ema_decay: float = 0.999


# LR sweep points (Step 4 / Step 9): shared default, each script can override.
ADAMW_LR_SWEEP = [1e-4, 3e-4, 1e-3, 3e-3]
# Muon LR sweep (Step 5) applies to the 2D matrix param group; the 1D
# AdamW sub-group inside Muon uses ADAMW_LR_SWEEP[1] (3e-4) fixed.
MUON_LR_SWEEP = [3e-4, 1e-3, 3e-3, 1e-2]
MUON_ADAMW_LR = 3e-4
