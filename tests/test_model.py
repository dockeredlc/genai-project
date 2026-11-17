import math

import pytest
import torch
import torch.nn.functional as F

from tawsp.config import ModelConfig, OptimConfig
from tawsp.model import GPT, build_model, count_parameters, editable_matrices, editable_names
from tawsp.trainer import build_optimizer


def test_parameter_count_matches_nino_wiki_3_64():
    # HF GPT2LMHeadModel(GPT2Config(n_embd=64, n_layer=3, n_head=4)) has 3,432,064 parameters
    assert count_parameters(GPT(ModelConfig())) == 3_432_064


def test_output_head_is_tied(cfg):
    m = build_model(cfg.model, 0).eval()
    x = torch.randint(0, cfg.model.vocab_size, (2, 7))
    assert torch.allclose(m(x), m.hidden(x) @ m.wte.weight.t())
    assert "lm_head" not in dict(m.named_parameters())


def test_causal(cfg):
    m = build_model(cfg.model, 0).eval()
    x = torch.randint(0, cfg.model.vocab_size, (1, 12))
    y = x.clone()
    y[0, 8:] = (y[0, 8:] + 5) % cfg.model.vocab_size
    with torch.no_grad():
        assert torch.allclose(m(x)[0, :8], m(y)[0, :8], atol=1e-6)
        assert not torch.allclose(m(x)[0, 8:], m(y)[0, 8:])


def test_loss_sum_is_shifted_cross_entropy(cfg):
    m = build_model(cfg.model, 1).eval()
    x = torch.randint(0, cfg.model.vocab_size, (3, 10))
    s, n = m.loss_sum(x)
    ref = F.cross_entropy(m(x)[:, :-1].reshape(-1, cfg.model.vocab_size), x[:, 1:].reshape(-1), reduction="sum")
    assert n == 3 * 9
    assert torch.allclose(s, ref, atol=1e-5)


def test_init_deterministic_and_seed_dependent(cfg):
    a, b, c = build_model(cfg.model, 3), build_model(cfg.model, 3), build_model(cfg.model, 4)
    for (k, p), q, r in zip(a.state_dict().items(), b.state_dict().values(), c.state_dict().values()):
        assert torch.equal(p, q), k
    assert any(not torch.equal(p, r) for p, r in zip(a.parameters(), c.parameters()))


def test_scaled_projection_init():
    cfg = ModelConfig()
    m = build_model(cfg, 0)
    std = m.blocks[0].mlp.proj.weight.std().item()
    assert abs(std - 0.02 / math.sqrt(2 * cfg.n_layer)) < 2e-3
    assert abs(m.blocks[0].mlp.fc.weight.std().item() - 0.02) < 2e-3


def test_editable_registry(cfg):
    m = build_model(cfg.model, 0)
    mats = editable_matrices(m)
    assert list(mats) == editable_names(cfg.model)
    assert len(mats) == 6 * cfg.model.n_layer
    assert mats["L0.mlp.fc"].shape == (cfg.model.d_mlp, cfg.model.d_model)
    assert mats["L1.mlp.proj"].shape == (cfg.model.d_model, cfg.model.d_mlp)


def test_nino_weight_decay_groups():
    """NiNo's substring rule: biases are not decayed, LayerNorm gains *are* (name mismatch quirk)."""
    m = GPT(ModelConfig(n_layer=1))
    opt = build_optimizer(m, OptimConfig())
    names = {id(p): n for n, p in m.named_parameters()}
    decay = {names[id(p)] for p in opt.param_groups[0]["params"]}
    no_decay = {names[id(p)] for p in opt.param_groups[1]["params"]}
    assert "blocks.0.ln_1.weight" in decay and "ln_f.weight" in decay and "wte.weight" in decay
    assert all(n.endswith("bias") for n in no_decay) and "blocks.0.attn.q.bias" in no_decay


def test_matches_hf_gpt2(cfg):
    """Numerical equivalence with NiNo's student class (HF GPT2LMHeadModel)."""
    transformers = pytest.importorskip("transformers")
    mc = cfg.model
    hf_cfg = transformers.GPT2Config(
        vocab_size=mc.vocab_size, n_positions=mc.n_positions, n_embd=mc.d_model, n_layer=mc.n_layer,
        n_head=mc.n_head, n_inner=mc.d_mlp, activation_function="gelu_new",
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, layer_norm_epsilon=mc.layer_norm_eps,
    )
    torch.manual_seed(0)
    hf = transformers.GPT2LMHeadModel(hf_cfg).eval()
    ours = GPT(mc).eval()
    sd = hf.state_dict()
    d = mc.d_model
    with torch.no_grad():
        ours.wte.weight.copy_(sd["transformer.wte.weight"])
        ours.wpe.weight.copy_(sd["transformer.wpe.weight"])
        ours.ln_f.weight.copy_(sd["transformer.ln_f.weight"])
        ours.ln_f.bias.copy_(sd["transformer.ln_f.bias"])
        for i, blk in enumerate(ours.blocks):
            p = f"transformer.h.{i}."
            W, b = sd[p + "attn.c_attn.weight"], sd[p + "attn.c_attn.bias"]  # Conv1D: (in, 3d)
            for j, lin in enumerate((blk.attn.q, blk.attn.k, blk.attn.v)):
                lin.weight.copy_(W[:, j * d : (j + 1) * d].t())
                lin.bias.copy_(b[j * d : (j + 1) * d])
            blk.attn.o.weight.copy_(sd[p + "attn.c_proj.weight"].t())
            blk.attn.o.bias.copy_(sd[p + "attn.c_proj.bias"])
            blk.mlp.fc.weight.copy_(sd[p + "mlp.c_fc.weight"].t())
            blk.mlp.fc.bias.copy_(sd[p + "mlp.c_fc.bias"])
            blk.mlp.proj.weight.copy_(sd[p + "mlp.c_proj.weight"].t())
            blk.mlp.proj.bias.copy_(sd[p + "mlp.c_proj.bias"])
            for ln in ("ln_1", "ln_2"):
                getattr(blk, ln).weight.copy_(sd[p + f"{ln}.weight"])
                getattr(blk, ln).bias.copy_(sd[p + f"{ln}.bias"])
    x = torch.randint(0, mc.vocab_size, (3, 20))
    with torch.no_grad():
        out = hf(input_ids=x, labels=x)
        assert torch.allclose(ours(x), out.logits, atol=1e-5)
        s, n = ours.loss_sum(x)
        assert abs((s / n).item() - out.loss.item()) < 1e-5
