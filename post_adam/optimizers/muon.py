"""
Step 5: Muon optimizer baseline.

Muon (Jordan et al.) applies momentum-SGD with Newton-Schulz
orthogonalization to 2D hidden-layer weight matrices, and plain AdamW to
everything else (1D norms/biases, embeddings, the untied head). The
orthogonalization step approximates `U @ V^T` from the SVD `M = U S V^T`
of the momentum buffer, which keeps every singular value of the update
near 1 regardless of M's conditioning -- this is the mechanism Muon
credits for its larger stable LR relative to AdamW.

The Newton-Schulz iteration runs in BF16 (cheap on Ada Lovelace tensor
cores); the momentum buffer itself is kept in FP32.
"""
import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz iteration approximating G -> U V^T (its
    orthogonalized form), operating in bf16 for throughput. Coefficients
    from Keller Jordan's Muon reference implementation, tuned so the
    iteration converges in ~5 steps for matrices with singular values in
    [0, 1] (we normalize by the Frobenius norm first to land there)."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if X.size(0) > X.size(1):
        X = X.T

    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)


def muon_static_scale(d_out: int, d_in: int) -> float:
    """Muon's static shape-based update scale: sqrt(fan_out/fan_in),
    clamped to >=1. Calibrates the orthogonalized update's RMS against
    AdamW-style per-parameter update scale. Shared between Muon and H3's
    ortho_only ablation variant, which reuses this exact baseline scale."""
    return max(1.0, d_out / d_in) ** 0.5


class Muon(Optimizer):
    """Muon for 2D matrix params + an internal AdamW for everything else.

    Two disjoint param groups are created: `muon_params` (2D matrices,
    updated via momentum + Newton-Schulz orthogonalization) and
    `adamw_params` (embeddings, norms, biases, head -- updated via
    standard AdamW). Call `muon_set_lr` (not the base `lr` kwarg alone) to
    scale the two groups independently during a cosine schedule.
    """

    def __init__(self, muon_params, adamw_params, lr=2e-2, momentum=0.95,
                 nesterov=True, ns_steps=5, adamw_lr=3e-4, adamw_betas=(0.9, 0.95),
                 adamw_eps=1e-8, weight_decay=0.1):
        muon_params = list(muon_params)
        adamw_params = list(adamw_params)
        for p in muon_params:
            assert p.ndim == 2, f"Muon only supports 2D params, got shape {tuple(p.shape)}"

        defaults = dict(
            lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
            adamw_lr=adamw_lr, adamw_betas=adamw_betas, adamw_eps=adamw_eps,
            weight_decay=weight_decay,
        )
        # Exclude RMSNorm weights (ndim==1, scale params initialized at 1)
        # from weight decay within the internal AdamW sub-group -- same
        # reasoning as the AdamW baseline in scripts/run_sweep.py.
        adamw_decay = [p for p in adamw_params if p.ndim > 1]
        adamw_no_decay = [p for p in adamw_params if p.ndim == 1]
        params = [
            {"params": muon_params, "use_muon": True, "lr_scale": 1.0},
            {"params": adamw_decay, "use_muon": False, "lr_scale": adamw_lr / lr},
            {"params": adamw_no_decay, "use_muon": False, "lr_scale": adamw_lr / lr, "weight_decay": 0.0},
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
                self._step_muon(group)
            else:
                self._step_adamw(group)
        return loss

    def _step_muon(self, group) -> None:
        momentum = group["momentum"]
        lr = group["lr"]
        wd = group["weight_decay"]
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g, dtype=torch.float32)

            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(g, alpha=1 - momentum)
            update = g.add(buf, alpha=momentum) if group["nesterov"] else buf

            ortho_update = zeropower_via_newton_schulz5(update, steps=group["ns_steps"])
            scale = muon_static_scale(p.size(0), p.size(1))
            if wd != 0.0:
                p.mul_(1 - lr * wd)
            p.add_(ortho_update, alpha=-lr * scale)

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


def muon_set_lr(optimizer: Muon, lr: float) -> None:
    """Scales Muon's matrix-group LR to `lr` and the internal AdamW
    group proportionally, preserving the ratio fixed at construction
    time (adamw_lr / lr) so the two stay calibrated across the cosine
    schedule."""
    for group in optimizer.param_groups:
        if group["use_muon"]:
            group["lr"] = lr
        else:
            group["adamw_lr"] = lr * group["lr_scale"]
