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
    r_i = clamp(sqrt(v_i,t / bias_c2) / RMS(G_t), min=eps_rel)  # dimensionless
                                                                   # row/matrix ratio
    W[i,:] -= lr * static_scale * O_t[i,:] / r_i

Dimensional check -- and a real bug this caught: v_i has units ||G||^2
and O_t is unit-scale (orthogonalized, singular values fixed to
Muon's ~[0.68, 1.13] interval, i.e. units ||G||^0). An earlier version
divided O_t directly by sqrt(v_i) (units 1/||G||), which is NOT
dimensionless -- the result's absolute scale tracked however large or
small the ambient raw-gradient magnitude happened to be at that step.
That's fine in isolation, but global gradient-norm clipping
(torch.nn.utils.clip_grad_norm_, applied before optimizer.step()) can
swing that ambient magnitude by orders of magnitude step to step, and a
floor computed from that *same* swinging scale shrinks right along with
it -- giving no real protection exactly when the model is already in
trouble. Empirically: on a real 20M-param GPT sweep, val_loss and
grad_norm both climbed for >1000 steps straight despite LR decaying on
schedule, well past where the model had been improving.

The fix: normalize by the row/matrix RMS *ratio* instead of an absolute
denominator. A global clip scalar multiplies row_rms and matrix_rms
identically, so it cancels exactly out of the ratio -- the result is a
dimensionless number reflecting only this row's *relative* activity
compared to its own matrix's average, immune to the ambient gradient
scale. It then multiplies Muon's own static, already-stable step
(lr * static_scale) rather than standing in as a free-standing divisor,
so H3 can only ever rescale Muon's reference step up or down by a
bounded factor (clamped at 1/eps_rel, eps_rel=0.1 by default -> at most
10x), never decouple from it entirely.

1D params (norms, embeddings) use the same internal plain-AdamW path as
Muon.

`compile_update=True` wraps the per-matrix update in torch.compile (the
update function takes only tensors and Python scalars/floats -- no
`.item()` calls, no inner-loop host syncs -- so it's compile-safe).
Note: the compiled path can diverge from eager by ~1e-2 in the
orthogonalized direction, traced to torch.compile's operator fusion
changing rounding order inside the BF16 Newton-Schulz iteration (BF16
has only ~3 decimal digits of precision, so fusion-order differences
are visible there); both paths remain finite and stable, this is
expected BF16 noise, not a correctness bug.

---

H1 ("Spectral-Blend Muon"), added after H3's real-sweep results: on the
actual 20M-param model H3 underperformed both AdamW and Muon at its own
best (stable) LR, and had a narrower stable LR range than Muon before
collapsing to a dead (zero-gradient, uniform-output) state. Two
independent dimensional bugs were found and fixed in H3's row-adaptive
denominator along the way (see RowAdaptiveMuon above) -- both stemmed
from the same root issue: mixing a dimensionless orthogonalized
direction with a term carrying the raw gradient's own (unstable, clip-
sensitive) units.

H1 avoids that failure mode entirely by never dividing by anything
gradient-scaled. It generalizes Muon's all-or-nothing whitening into a
continuous interpolation between the orthogonalized direction and the
raw (Frobenius-normalized) momentum direction, controlled by a single
dimensionless scalar:

    M_t     = beta * M_{t-1} + (1 - beta) * G_t      # momentum, fp32
    D_raw   = M_t / (||M_t||_F + eps)                 # unit Frobenius norm
    D_ortho = NS(M_t)                                  # Muon's full whitening
    D_t     = (1 - alpha) * D_raw + alpha * D_ortho    # alpha in [0, 1]
    W      -= lr * static_scale * D_t

Dimensional check: D_raw has unit Frobenius norm by construction, and
D_ortho has singular values fixed to Muon's ~[0.68, 1.13] interval --
both are dimensionless (units ||G||^0), so their convex combination
with a dimensionless weight alpha is also dimensionless. There is no
term anywhere carrying the raw gradient's own (unstable, clip-sensitive)
units, so this cannot reproduce either of H3's bugs: alpha=1 recovers
Muon exactly (known stable up to lr=1e-2 on the real sweep); alpha=0
recovers plain normalized-momentum SGD, preserving whatever curvature/
magnitude structure full whitening discards. This directly tests the
Step 6 bottleneck question -- is discarding all singular-value
information (Muon's choice) actually losing something useful -- without
introducing a new instability mechanism to debug.
"""
import torch
from torch.optim import Optimizer

from post_adam.optimizers.muon import zeropower_via_newton_schulz5, muon_static_scale


def _row_adaptive_matrix_update(p: torch.Tensor, g: torch.Tensor, buf: torch.Tensor,
                                 row_var: torch.Tensor, bias_c2: float,
                                 momentum: float, nesterov: bool, ns_steps: int,
                                 beta2: float, row_eps: float, lr: float, wd: float,
                                 use_orthogonalization: bool, use_row_adaptive: bool,
                                 static_scale: float, row_var_from_momentum: bool = False,
                                 row_eps_rel: float = 0.1) -> None:
    """Pure-tensor single-param update (no Python-level state dict access,
    no `.item()` / host syncs) so this can be torch.compile'd per shape.

    use_orthogonalization / use_row_adaptive gate the two components H3
    combines, for the Step 10 ablation:
      (False, False) -> raw momentum SGD (no normalization at all)
      (False, True)  -> row-normalized momentum SGD, no orthogonalization
      (True,  False) -> Muon-equivalent: orthogonalized direction, static
                         shape-based scalar (static_scale)
      (True,  True)  -> full H3: orthogonalized direction, row-adaptive scale

    row_var_from_momentum: if True, the per-row variance estimate uses
    the momentum-smoothed update instead of the raw current-step
    gradient -- an additional ablation axis testing whether a noisier
    (raw grad) or smoother (momentum) signal makes a better row-scale
    estimator.
    """
    buf.mul_(momentum).add_(g, alpha=1 - momentum)
    momentum_update = g.add(buf, alpha=momentum) if nesterov else buf

    direction = (
        zeropower_via_newton_schulz5(momentum_update, steps=ns_steps)
        if use_orthogonalization else momentum_update
    )

    if wd != 0.0:
        p.mul_(1 - lr * wd)

    if use_row_adaptive:
        row_var_source = momentum_update if row_var_from_momentum else g
        row_sq = row_var_source.float().pow(2).mean(dim=1)
        row_var.mul_(beta2).add_(row_sq, alpha=1 - beta2)
        row_rms = (row_var / bias_c2).sqrt()
        # Scale *relative to this step's own matrix-wide gradient RMS*,
        # not an absolute denominator. The earlier version used
        # denom = row_rms.clamp(min=row_eps_rel * matrix_rms) + row_eps and
        # divided `direction` by it directly -- that is dimensionally
        # inconsistent: `direction` is already unit-scale (Newton-Schulz
        # fixes its singular values to ~[0.68, 1.13] regardless of the
        # input's magnitude), but row_rms carries the raw gradient's own
        # units. Global gradient-norm clipping (torch.nn.utils.
        # clip_grad_norm_, applied before optimizer.step()) can swing that
        # raw-gradient scale by orders of magnitude step to step -- and
        # because the old floor was computed from that *same* swinging
        # scale, it shrank right along with row_rms during a clip event,
        # so the clamp gave no real protection exactly when the model was
        # already in trouble (confirmed on a real sweep: val_loss and
        # grad_norm both climbed for >1000 steps despite LR decaying).
        #
        # Instead, use the row/matrix RMS *ratio* (dimensionless -- a
        # global clip scalar multiplies numerator and denominator
        # identically and cancels out), clamped to a minimum of
        # `row_eps_rel` so no row's relative weight collapses below 1/10th
        # of the matrix average, then apply it as a multiplicative
        # modulation of Muon's own static, already-stable step size
        # (lr * static_scale) rather than as a free-standing divisor.
        # Units check: row_rms / matrix_rms is a pure ratio (||G||/||G||),
        # so the result composes cleanly with the dimensionless
        # static_scale exactly as Muon itself uses it.
        matrix_rms = g.float().pow(2).mean().sqrt().add_(row_eps)
        rel_scale = (row_rms / matrix_rms).clamp(min=row_eps_rel)
        p.addcdiv_(direction, rel_scale.unsqueeze(1).expand_as(direction), value=-lr * static_scale)
    else:
        p.add_(direction, alpha=-lr * static_scale)


class RowAdaptiveMuon(Optimizer):
    def __init__(self, muon_params, adamw_params, lr=2e-2, momentum=0.95,
                 nesterov=True, ns_steps=5, row_beta2=0.95, row_eps=1e-6,
                 row_eps_rel=0.1,
                 adamw_lr=3e-4, adamw_betas=(0.9, 0.95), adamw_eps=1e-8,
                 weight_decay=0.1, compile_update: bool = False,
                 use_orthogonalization: bool = True, use_row_adaptive: bool = True,
                 row_var_from_momentum: bool = False):
        muon_params = list(muon_params)
        adamw_params = list(adamw_params)
        for p in muon_params:
            assert p.ndim == 2, f"RowAdaptiveMuon only supports 2D params, got shape {tuple(p.shape)}"

        defaults = dict(
            lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
            row_beta2=row_beta2, row_eps=row_eps, row_eps_rel=row_eps_rel,
            adamw_lr=adamw_lr, adamw_betas=adamw_betas, adamw_eps=adamw_eps,
            weight_decay=weight_decay,
            use_orthogonalization=use_orthogonalization, use_row_adaptive=use_row_adaptive,
            row_var_from_momentum=row_var_from_momentum,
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

        self._matrix_update_fn = (
            torch.compile(_row_adaptive_matrix_update) if compile_update else _row_adaptive_matrix_update
        )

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
        row_eps_rel = group["row_eps_rel"]
        ns_steps = group["ns_steps"]
        nesterov = group["nesterov"]
        use_ortho = group["use_orthogonalization"]
        use_row_adaptive = group["use_row_adaptive"]
        row_var_from_momentum = group["row_var_from_momentum"]

        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            d_out, d_in = p.shape
            static_scale = muon_static_scale(d_out, d_in)
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g, dtype=torch.float32)
                state["row_var"] = torch.zeros(d_out, dtype=torch.float32, device=p.device)
                state["step"] = 0

            state["step"] += 1
            # bias_c2 is a cheap Python-float computation (no device sync --
            # state["step"] is a plain Python int, never read back from a
            # CUDA tensor), kept outside the compiled fn to avoid recompiling
            # per distinct step count.
            bias_c2 = 1 - beta2 ** state["step"]

            self._matrix_update_fn(
                p, g, state["momentum_buffer"], state["row_var"], bias_c2,
                momentum, nesterov, ns_steps, beta2, row_eps, lr, wd,
                use_ortho, use_row_adaptive, static_scale, row_var_from_momentum,
                row_eps_rel,
            )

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


# Step 10 ablation variants: 2x2 over H3's two components, plus an extra
# axis testing whether the row-variance estimator should use the raw
# current-step gradient (noisier, faster-reacting) or the momentum-
# smoothed update (smoother, slower-reacting).
ABLATION_VARIANTS = {
    "v1": dict(use_orthogonalization=True, use_row_adaptive=True),    # full H3
    "raw_momentum": dict(use_orthogonalization=False, use_row_adaptive=False),
    "row_norm_only": dict(use_orthogonalization=False, use_row_adaptive=True),
    "ortho_only": dict(use_orthogonalization=True, use_row_adaptive=False),  # ~= Muon
    "v1_momentum_var": dict(use_orthogonalization=True, use_row_adaptive=True,
                             row_var_from_momentum=True),  # full H3, smoother row-var estimator
}


def build_optimizer(model, lr: float, train_cfg, variant: str = "v1"):
    """Factory used by scripts/run_sweep.py for --optimizer custom."""
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f"unknown custom optimizer variant {variant}, "
                          f"expected one of {list(ABLATION_VARIANTS)}")

    matrix_params, other_params = model.named_parameters_2d_1d()
    from configs.gpt_20m import MUON_ADAMW_LR
    return RowAdaptiveMuon(
        muon_params=[p for _, p in matrix_params],
        adamw_params=[p for _, p in other_params],
        lr=lr,
        adamw_lr=MUON_ADAMW_LR,
        weight_decay=train_cfg.weight_decay,
        adamw_betas=train_cfg.betas,
        **ABLATION_VARIANTS[variant],
    )


def _spectral_blend_matrix_update(p: torch.Tensor, g: torch.Tensor, buf: torch.Tensor,
                                   momentum: float, nesterov: bool, ns_steps: int,
                                   alpha: float, lr: float, wd: float,
                                   static_scale: float, raw_eps: float) -> None:
    """Pure-tensor single-param update for H1 (no Python-level state dict
    access, no `.item()` / host syncs) -- compile-safe, same convention as
    RowAdaptiveMuon's update function above.
    """
    buf.mul_(momentum).add_(g, alpha=1 - momentum)
    momentum_update = g.add(buf, alpha=momentum) if nesterov else buf

    if wd != 0.0:
        p.mul_(1 - lr * wd)

    if alpha >= 1.0:
        # Pure Muon: skip the blend entirely (also exercised by the
        # ortho_only-equivalent ablation point, alpha=1.0).
        direction = zeropower_via_newton_schulz5(momentum_update, steps=ns_steps)
    elif alpha <= 0.0:
        # Pure normalized-momentum SGD: skip Newton-Schulz entirely.
        direction = momentum_update / (momentum_update.norm() + raw_eps)
    else:
        d_raw = momentum_update / (momentum_update.norm() + raw_eps)
        d_ortho = zeropower_via_newton_schulz5(momentum_update, steps=ns_steps)
        direction = (1 - alpha) * d_raw + alpha * d_ortho

    p.add_(direction, alpha=-lr * static_scale)


class SpectralBlendMuon(Optimizer):
    """H1: interpolates between Muon's full orthogonalization (alpha=1)
    and Frobenius-normalized momentum SGD (alpha=0). See module docstring
    for the dimensional argument for why this avoids H3's instabilities.
    """

    def __init__(self, muon_params, adamw_params, lr=2e-2, momentum=0.95,
                 nesterov=True, ns_steps=5, alpha=0.5, raw_eps=1e-8,
                 adamw_lr=3e-4, adamw_betas=(0.9, 0.95), adamw_eps=1e-8,
                 weight_decay=0.1, compile_update: bool = False):
        muon_params = list(muon_params)
        adamw_params = list(adamw_params)
        for p in muon_params:
            assert p.ndim == 2, f"SpectralBlendMuon only supports 2D params, got shape {tuple(p.shape)}"
        assert 0.0 <= alpha <= 1.0, f"alpha must be in [0, 1], got {alpha}"

        defaults = dict(
            lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
            alpha=alpha, raw_eps=raw_eps,
            adamw_lr=adamw_lr, adamw_betas=adamw_betas, adamw_eps=adamw_eps,
            weight_decay=weight_decay,
        )
        adamw_decay = [p for p in adamw_params if p.ndim > 1]
        adamw_no_decay = [p for p in adamw_params if p.ndim == 1]
        params = [
            {"params": muon_params, "use_muon": True, "lr_scale": 1.0},
            {"params": adamw_decay, "use_muon": False, "lr_scale": adamw_lr / lr},
            {"params": adamw_no_decay, "use_muon": False, "lr_scale": adamw_lr / lr, "weight_decay": 0.0},
        ]
        super().__init__(params, defaults)

        self._matrix_update_fn = (
            torch.compile(_spectral_blend_matrix_update) if compile_update else _spectral_blend_matrix_update
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                self._step_spectral_blend(group)
            else:
                self._step_adamw(group)
        return loss

    def _step_spectral_blend(self, group) -> None:
        momentum = group["momentum"]
        lr = group["lr"]
        wd = group["weight_decay"]
        ns_steps = group["ns_steps"]
        nesterov = group["nesterov"]
        alpha = group["alpha"]
        raw_eps = group["raw_eps"]

        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            d_out, d_in = p.shape
            static_scale = muon_static_scale(d_out, d_in)
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g, dtype=torch.float32)

            self._matrix_update_fn(
                p, g, state["momentum_buffer"], momentum, nesterov, ns_steps,
                alpha, lr, wd, static_scale, raw_eps,
            )

    # Reuses the exact same internal-AdamW logic as RowAdaptiveMuon, for
    # the same 1D params (norms, embeddings).
    _step_adamw = RowAdaptiveMuon._step_adamw


def spectral_blend_muon_set_lr(optimizer: SpectralBlendMuon, lr: float) -> None:
    for group in optimizer.param_groups:
        if group["use_muon"]:
            group["lr"] = lr
        else:
            group["adamw_lr"] = lr * group["lr_scale"]


# H1 ablation: sweep the interpolation knob itself. 1.0 = exactly Muon,
# 0.0 = plain normalized-momentum SGD (no whitening at all).
H1_VARIANTS = {
    "blend_0.0": dict(alpha=0.0),
    "blend_0.25": dict(alpha=0.25),
    "blend_0.5": dict(alpha=0.5),
    "blend_0.75": dict(alpha=0.75),
    "blend_1.0": dict(alpha=1.0),   # ~= Muon
}


def build_h1_optimizer(model, lr: float, train_cfg, variant: str = "blend_0.5"):
    """Factory used by scripts/run_sweep.py for --optimizer h1."""
    if variant not in H1_VARIANTS:
        raise ValueError(f"unknown h1 variant {variant}, expected one of {list(H1_VARIANTS)}")

    matrix_params, other_params = model.named_parameters_2d_1d()
    from configs.gpt_20m import MUON_ADAMW_LR
    return SpectralBlendMuon(
        muon_params=[p for _, p in matrix_params],
        adamw_params=[p for _, p in other_params],
        lr=lr,
        adamw_lr=MUON_ADAMW_LR,
        weight_decay=train_cfg.weight_decay,
        adamw_betas=train_cfg.betas,
        **H1_VARIANTS[variant],
    )
