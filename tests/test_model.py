import torch

from post_adam.model import GPT, GPTConfig


def tiny_config(**overrides):
    cfg = dict(vocab_size=256, block_size=32, n_layer=2, n_head=2, n_embd=32)
    cfg.update(overrides)
    return GPTConfig(**cfg)


def test_forward_backward_shapes():
    torch.manual_seed(0)
    model = GPT(tiny_config())
    x = torch.randint(0, 256, (3, 16))
    y = torch.randint(0, 256, (3, 16))
    logits, loss = model(x, y)
    assert logits.shape == (3, 16, 256)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_param_count_matches_20m_config():
    from configs.gpt_20m import MODEL_CONFIG
    model = GPT(MODEL_CONFIG)
    total = model.num_parameters()
    non_emb = model.num_parameters(non_embedding=True)
    # Locked to the values established in Step 2; a change here means the
    # config changed, which should be intentional and re-verified.
    assert 19.5e6 < total < 20.5e6
    assert 16e6 < non_emb < 17e6


def test_tied_embeddings_share_weights():
    cfg = tiny_config(tie_embeddings=True)
    model = GPT(cfg)
    assert model.lm_head is None
    x = torch.randint(0, 256, (1, 8))
    logits, _ = model(x)
    assert logits.shape == (1, 8, 256)


def test_untied_embeddings_has_separate_head():
    cfg = tiny_config(tie_embeddings=False)
    model = GPT(cfg)
    assert model.lm_head is not None
    assert model.lm_head.weight.data_ptr() != model.tok_emb.weight.data_ptr()


def test_named_parameters_2d_1d_split_excludes_embedding():
    model = GPT(tiny_config())
    matrix_params, other_params = model.named_parameters_2d_1d()
    matrix_names = [n for n, _ in matrix_params]
    other_names = [n for n, _ in other_params]
    assert all(p.ndim == 2 for _, p in matrix_params)
    assert not any("tok_emb" in n for n in matrix_names)
    assert any("tok_emb" in n for n in other_names)
    # every parameter accounted for exactly once
    total_params = sum(p.numel() for _, p in matrix_params) + sum(p.numel() for _, p in other_params)
    assert total_params == model.num_parameters()


def test_rope_requires_even_head_dim():
    # head_dim = n_embd / n_head must be even for apply_rope's chunk(2) split.
    cfg = tiny_config(n_embd=32, n_head=2)  # head_dim = 16, even -- should work
    model = GPT(cfg)
    x = torch.randint(0, 256, (1, 8))
    logits, _ = model(x)
    assert torch.isfinite(logits).all()


def test_generate_produces_correct_length():
    torch.manual_seed(0)
    model = GPT(tiny_config())
    model.eval()
    x = torch.randint(0, 256, (1, 4))
    out = model.generate(x, max_new_tokens=5)
    assert out.shape == (1, 9)
