import math

from post_adam.train import cosine_lr


def test_cosine_lr_warmup_is_linear():
    base_lr = 1e-3
    warmup = 10
    max_steps = 100
    min_ratio = 0.1
    lr0 = cosine_lr(0, base_lr, warmup, max_steps, min_ratio)
    lr5 = cosine_lr(5, base_lr, warmup, max_steps, min_ratio)
    lr9 = cosine_lr(9, base_lr, warmup, max_steps, min_ratio)
    assert lr0 < lr5 < lr9
    assert math.isclose(lr0, base_lr * 1 / warmup, rel_tol=1e-9)


def test_cosine_lr_decays_to_min_ratio_at_max_steps():
    base_lr = 1e-3
    min_ratio = 0.1
    lr_at_max = cosine_lr(100, base_lr, warmup_steps=10, max_steps=100, min_lr_ratio=min_ratio)
    assert math.isclose(lr_at_max, base_lr * min_ratio, rel_tol=1e-9)


def test_cosine_lr_peaks_right_after_warmup():
    base_lr = 1e-3
    warmup = 10
    max_steps = 100
    lr_at_warmup_end = cosine_lr(warmup, base_lr, warmup, max_steps, min_lr_ratio=0.1)
    # just after warmup, should be close to base_lr (cosine coeff ~= 1)
    assert lr_at_warmup_end > base_lr * 0.95


def test_cosine_lr_monotonic_after_warmup():
    base_lr = 1e-3
    warmup = 10
    max_steps = 100
    lrs = [cosine_lr(s, base_lr, warmup, max_steps, min_lr_ratio=0.1) for s in range(warmup, max_steps + 1)]
    assert all(lrs[i] >= lrs[i + 1] for i in range(len(lrs) - 1))


def test_sweep_point_sets_train_cfg_learning_rate():
    """Regression test for the Step 5 bug: run_point() must set
    train_cfg.learning_rate = lr, or the cosine schedule silently ignores
    the sweep's LR entirely."""
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from scripts.run_sweep import run_point
    from configs.gpt_20m import TrainConfig

    cfg = TrainConfig()
    cfg.max_steps = 2
    cfg.batch_size = 2
    cfg.eval_iters = 1
    cfg.eval_interval = 1
    cfg.block_size = 16
    original_lr = cfg.learning_rate

    result = run_point("adamw", lr=original_lr * 1000, train_cfg=cfg)
    assert result["train_cfg"]["learning_rate"] == original_lr * 1000


def test_ema_val_loss_is_tracked_as_free_diagnostic():
    """EMA eval is additive telemetry, not a change to best_val_loss
    selection: it should appear in history/result without altering
    best_val_loss's own meaning."""
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from scripts.run_sweep import run_point
    from configs.gpt_20m import TrainConfig

    cfg = TrainConfig()
    cfg.max_steps = 2
    cfg.batch_size = 2
    cfg.eval_iters = 1
    cfg.eval_interval = 1
    cfg.block_size = 16
    assert cfg.track_ema is True

    result = run_point("adamw", lr=cfg.learning_rate, train_cfg=cfg)
    assert "ema_val_loss" in result["history"][0]
    assert math.isfinite(result["history"][0]["ema_val_loss"])
    assert math.isfinite(result["best_ema_val_loss"])


def test_ema_disabled_reports_nan_not_error():
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from scripts.run_sweep import run_point
    from configs.gpt_20m import TrainConfig

    cfg = TrainConfig()
    cfg.max_steps = 2
    cfg.batch_size = 2
    cfg.eval_iters = 1
    cfg.eval_interval = 1
    cfg.block_size = 16
    cfg.track_ema = False

    result = run_point("adamw", lr=cfg.learning_rate, train_cfg=cfg)
    assert not math.isfinite(result["history"][0]["ema_val_loss"])
    assert not math.isfinite(result["best_ema_val_loss"])
