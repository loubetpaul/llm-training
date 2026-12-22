import pytest
import torch
from torch import nn

from llm_training.peft.lora import LoRALinear, count_params, inject_lora

D_IN, D_OUT, R, ALPHA = 16, 12, 4, 8


class ToyAttention(nn.Module):
    """Just the projection names of an attention block, enough to test injection."""

    def __init__(self, d: int = D_IN) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)


def toy_model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(ToyAttention(), ToyAttention())


@pytest.fixture
def lora() -> LoRALinear:
    torch.manual_seed(0)
    return LoRALinear(nn.Linear(D_IN, D_OUT), r=R, alpha=ALPHA)


@pytest.fixture
def x() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(3, D_IN)


def trained(layer: LoRALinear) -> LoRALinear:
    """Fake a training step: B != 0, otherwise merge/unmerge tests are trivial."""
    with torch.no_grad():
        layer.lora_B.weight.normal_()
    return layer


def test_lora_at_init_is_identical_to_base(lora: LoRALinear, x: torch.Tensor) -> None:
    """B = 0 at init: the adapted model starts exactly at the pretrained one."""
    assert torch.equal(lora(x), lora.base(x))


def test_lora_only_a_and_b_are_trainable(lora: LoRALinear) -> None:
    trainable = {n for n, p in lora.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A.weight", "lora_B.weight"}, "W0 and its bias must be frozen"


def test_lora_forward_matches_explicit_formula(lora: LoRALinear, x: torch.Tensor) -> None:
    lora = trained(lora)
    delta_w = lora.lora_B.weight @ lora.lora_A.weight  # (d_out, d_in), rank <= r
    expected = lora.base(x) + (ALPHA / R) * x @ delta_w.T
    assert torch.allclose(lora(x), expected, atol=1e-5)


def test_lora_at_init_only_b_receives_gradient(lora: LoRALinear, x: torch.Tensor) -> None:
    """dL/dA is proportional to B = 0: A starts learning only once B has moved."""
    lora(x).sum().backward()
    grad_a, grad_b = lora.lora_A.weight.grad, lora.lora_B.weight.grad
    assert grad_a is not None and grad_b is not None
    assert grad_a.abs().sum() == 0
    assert grad_b.abs().sum() > 0


def test_lora_merge_keeps_the_same_output(lora: LoRALinear, x: torch.Tensor) -> None:
    lora = trained(lora)
    before = lora(x)
    lora.merge()
    assert torch.allclose(lora(x), before, atol=1e-5), "merged W0 + sBA must not add the delta twice"


def test_lora_merge_twice_is_a_no_op(lora: LoRALinear, x: torch.Tensor) -> None:
    lora = trained(lora)
    lora.merge()
    once = lora.base.weight.clone()
    lora.merge()
    assert torch.equal(lora.base.weight, once)


def test_lora_unmerge_restores_pretrained_weights(lora: LoRALinear) -> None:
    lora = trained(lora)
    w0 = lora.base.weight.clone()
    lora.merge()
    lora.unmerge()
    assert torch.allclose(lora.base.weight, w0, atol=1e-6)


def test_inject_lora_wraps_only_target_layers() -> None:
    model = inject_lora(toy_model(), target=("q_proj", "v_proj"), r=R, alpha=ALPHA)
    wrapped = {n for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    assert wrapped == {"0.q_proj", "0.v_proj", "1.q_proj", "1.v_proj"}


def test_inject_lora_freezes_everything_but_adapters() -> None:
    model = inject_lora(toy_model(), r=R, alpha=ALPHA)
    trainable = {n.split(".")[-2] for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A", "lora_B"}


def test_count_params_trainable_is_r_times_din_plus_dout() -> None:
    """Per adapted layer: A (r x d_in) + B (d_out x r) = r * (d_in + d_out)."""
    model = inject_lora(toy_model(), r=R, alpha=ALPHA)
    trainable, total = count_params(model)
    assert trainable == 4 * R * (D_IN + D_IN)
    assert total == 8 * (D_IN * D_IN + D_IN) + trainable


def test_inject_lora_keeps_model_output_at_init() -> None:
    torch.manual_seed(1)
    x = torch.randn(3, D_IN)
    base = ToyAttention()
    before = base.q_proj(x)
    inject_lora(base, r=R, alpha=ALPHA)
    assert torch.equal(base.q_proj(x), before)
