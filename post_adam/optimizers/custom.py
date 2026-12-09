"""
Step 6-8: novel optimizer prototypes.

H3 ("row-adaptive Muon"): keeps Muon's orthogonalized momentum *direction*
(consistent conditioning across directions, from Newton-Schulz
whitening) but replaces its static shape-based update scale with a
per-output-row adaptive magnitude borrowed from Adam's second-moment
normalization. This targets the specific gap identified in Step 6:
Muon has no gradient-adaptive step-size calibration, only a fixed
sqrt(fan_out/fan_in) scalar.

Update rule, per 2D matrix param W (d_out x d_in):
    M_t = beta1 * M_{t-1} + (1 - beta1) * G_t              # momentum, fp32
    O_t = NS(M_t)                                           # Muon's quintic
                                                              # Newton-Schulz
                                                              # orthogonalization
    v_i,t = beta2 * v_i,t-1 + (1 - beta2) * mean(G_t[i,:]**2)   # per-row EMA,
                                                                   # i = output row
    W[i,:] -= lr * O_t[i,:] / (sqrt(v_i,t / bias_c2) + eps)

Dimensional check: v_i has units of ||G||^2, so 1/sqrt(v_i) has units
1/||G||. O_t is already unit-scale (orthogonalized, singular values in
Muon's fixed ~[0.68, 1.13] interval, i.e. units ||G||^0). The product is
therefore self-normalizing against this row's own gradient scale, exactly
analogous to how Adam normalizes a raw gradient -- but applied to an
already-whitened direction instead.

1D params (norms, embeddings) use the same internal plain-AdamW path as
Muon.
"""
import torch
from torch.optim import Optimizer

from post_adam.optimizers.muon import zeropower_via_newton_schulz5


class RowAdaptiveMuon(Optimizer):
    def __init__(self, muon_params, adamw_params, lr=2e-2, momentum=0.95,
                 nesterov=True, ns_steps=5, row_beta2=0.95, row_eps=1e-6,
                 adamw_lr=3e-4, adamw_betas=(0.9, 0.95), adamw_eps=1e-8,
                 weight_decay=0.1):
        muon_params = list(muon_params)
        adamw_params = list(adamw_params)
        for p in muon_params:
            assert p.ndim == 2, f"RowAdaptiveMuon only supports 2D params, got shape {tuple(p.shape)}"

        defaults = dict(
            lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
            row_beta2=row_beta2, row_eps=row_eps,
            adamw_lr=adamw_lr, adamw_betas=adamw_betas, adamw_eps=adamw_eps,
            weight_decay=weight_decay,
        )
        params = [
            {"params": muon_params, "use_muon": True, "lr_scale": 1.0},
            {"params": adamw_params, "use_muon": False, "lr_scale": adamw_lr / lr},
        ]
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                self._step_row_adaptive_muon(group)
            else:
                self._step_adamw(group)
        return loss

    def _step_row_adaptive_muon(self, group) -> None:
        momentum = group["momentum"]
        lr = group["lr"]
        wd = group["weight_decay"]
        beta2 = group["row_beta2"]
        row_eps = group["row_eps"]

        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            d_out, d_in = p.shape
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g, dtype=torch.float32)
                state["row_var"] = torch.zeros(d_out, dtype=torch.float32, device=p.device)
                state["step"] = 0

            state["step"] += 1
            t = state["step"]

            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(g, alpha=1 - momentum)
            momentum_update = g.add(buf, alpha=momentum) if group["nesterov"] else buf

            direction = zeropower_via_newton_schulz5(momentum_update, steps=group["ns_steps"])

            row_sq = g.float().pow(2).mean(dim=1)  # (d_out,)
            row_var = state["row_var"]
            row_var.mul_(beta2).add_(row_sq, alpha=1 - beta2)
            bias_c2 = 1 - beta2 ** t
            denom = (row_var / bias_c2).sqrt().add_(row_eps)  # (d_out,)

            if wd != 0.0:
                p.mul_(1 - lr * wd)
            p.addcdiv_(direction, denom.unsqueeze(1).expand_as(direction), value=-lr)

    def _step_adamw(self, group) -> None:
        lr = group["adamw_lr"]
        beta1, beta2 = group["adamw_betas"]
        eps = group["adamw_eps"]
        wd = group["weight_decay"]
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

            state["step"] += 1
            t = state["step"]
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

            exp_avg.mul_(beta1).add_(g, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)

            bias_c1 = 1 - beta1 ** t
            bias_c2 = 1 - beta2 ** t
            denom = (exp_avg_sq / bias_c2).sqrt().add_(eps)
            step_size = lr / bias_c1

            if wd != 0.0:
                p.mul_(1 - lr * wd)
            p.addcdiv_(exp_avg, denom, value=-step_size)


def row_adaptive_muon_set_lr(optimizer: RowAdaptiveMuon, lr: float) -> None:
    for group in optimizer.param_groups:
        if group["use_muon"]:
            group["lr"] = lr
        else:
            group["adamw_lr"] = lr * group["lr_scale"]


def build_optimizer(model, lr: float, train_cfg, variant: str = "v1"):
    """Factory used by scripts/run_sweep.py for --optimizer custom."""
    if variant != "v1":
        raise ValueError(f"unknown custom optimizer variant {variant}")

    matrix_params, other_params = model.named_parameters_2d_1d()
    from configs.gpt_20m import MUON_ADAMW_LR
    return RowAdaptiveMuon(
        muon_params=[p for _, p in matrix_params],
        adamw_params=[p for _, p in other_params],
        lr=lr,
        adamw_lr=MUON_ADAMW_LR,
        weight_decay=train_cfg.weight_decay,
        adamw_betas=train_cfg.betas,
    )
