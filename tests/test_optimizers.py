import torch

from post_adam.optimizers.muon import Muon, muon_set_lr, zeropower_via_newton_schulz5
from post_adam.optimizers.custom import RowAdaptiveMuon, row_adaptive_muon_set_lr, build_optimizer, ABLATION_VARIANTS
from post_adam.model import GPT, GPTConfig


def tiny_config():
    return GPTConfig(vocab_size=256, block_size=32, n_layer=2, n_head=2, n_embd=32)


def test_newton_schulz_output_is_finite_and_roughly_unit_scale():
    torch.manual_seed(0)
    for shape in [(16, 16), (32, 8), (8, 32)]:
        G = torch.randn(*shape) * 5.0
        X = zeropower_via_newton_schulz5(G, steps=5)
        assert torch.isfinite(X).all()
        s = torch.linalg.svdvals(X.float())
        # Jordan's quintic coefficients converge to ~[0.68, 1.13], not
        # exactly 1 -- this is documented, expected behavior.
        assert s.max() < 2.0  # sanity bound, not a tight check


def test_muon_requires_2d_params():
    W1d = torch.nn.Parameter(torch.randn(8))
    try:
        Muon(muon_params=[W1d], adamw_params=[], lr=1e-2)
        assert False, "expected AssertionError for 1D muon param"
    except AssertionError:
        pass


def test_muon_step_finite_and_updates_params():
    torch.manual_seed(0)
    W = torch.nn.Parameter(torch.randn(8, 6))
    opt = Muon(muon_params=[W], adamw_params=[], lr=1e-2)
    W_before = W.detach().clone()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = (W ** 2).sum()
        loss.backward()
        opt.step()
    assert torch.isfinite(W).all()
    assert not torch.allclose(W, W_before)


def test_muon_no_decay_group_has_zero_weight_decay():
    norm_param = torch.nn.Parameter(torch.ones(8))
    opt = Muon(muon_params=[], adamw_params=[norm_param], lr=1e-2, weight_decay=0.1)
    no_decay_groups = [g for g in opt.param_groups if not g["use_muon"] and g["weight_decay"] == 0.0]
    assert len(no_decay_groups) == 1
    assert no_decay_groups[0]["params"][0] is norm_param


def test_row_adaptive_muon_ablation_variants_all_finite():
    torch.manual_seed(0)
    for variant in ABLATION_VARIANTS:
        model = GPT(tiny_config())

        class Cfg:
            weight_decay = 0.1
            betas = (0.9, 0.95)

        opt = build_optimizer(model, lr=1e-3, train_cfg=Cfg(), variant=variant)
        x = torch.randint(0, 256, (2, 8))
        y = torch.randint(0, 256, (2, 8))
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            loss.backward()
            opt.step()
        assert torch.isfinite(loss), f"variant {variant} produced non-finite loss"


def test_set_lr_scales_both_groups_proportionally():
    W = torch.nn.Parameter(torch.randn(4, 4))
    b = torch.nn.Parameter(torch.randn(4))
    opt = Muon(muon_params=[W], adamw_params=[b], lr=1e-2, adamw_lr=3e-4)
    muon_set_lr(opt, 2e-2)
    for group in opt.param_groups:
        if group["use_muon"]:
            assert group["lr"] == 2e-2
        else:
            assert group["adamw_lr"] == 2e-2 * (3e-4 / 1e-2)
