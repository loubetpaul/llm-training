import torch
import torch.nn.functional as F

from llm_training.peft.sft import (
    IGNORE_INDEX,
    accumulate,
    accumulate_naive,
    build_chat,
    build_example,
    collate,
    sft_loss,
    sft_loss_explicit_mask,
)

V, PAD, EOS = 50, 0, 1


def random_logits(B: int, T: int, seed: int = 0) -> torch.Tensor:
    """No model needed: random logits are enough to test loss and gradients."""
    torch.manual_seed(seed)
    return torch.randn(B, T, V, requires_grad=True)


def toy_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ex1 = build_example([5, 6, 7, 8], [20, 21, 22], EOS)
    ex2 = build_chat(
        [("system", [3, 4]), ("user", [9, 10]), ("assistant", [30, 31]), ("user", [11]), ("assistant", [32])],
        EOS,
    )
    return collate([ex1, ex2], PAD)


def grad_of(logits: torch.Tensor) -> torch.Tensor:
    assert logits.grad is not None
    return logits.grad


def test_build_example_masks_prompt_and_supervises_eos() -> None:
    ids, lab = build_example([5, 6, 7, 8], [20, 21, 22], EOS)
    assert ids == [5, 6, 7, 8, 20, 21, 22, 1]
    assert lab == [-100, -100, -100, -100, 20, 21, 22, 1]
    assert lab[-1] == EOS, "EOS must be supervised, otherwise the model never stops"


def test_build_chat_supervises_every_assistant_turn_only() -> None:
    ids, lab = build_chat(
        [("system", [3, 4]), ("user", [9, 10]), ("assistant", [30, 31]), ("user", [11]), ("assistant", [32])],
        EOS,
    )
    assert ids == [3, 4, 9, 10, 30, 31, 1, 11, 32, 1]
    assert lab == [-100, -100, -100, -100, 30, 31, 1, -100, 32, 1]
    assert len(ids) == len(lab), "input_ids and labels must stay aligned"


def test_collate_pads_inputs_and_masks_padding() -> None:
    ids, lab, attn = toy_batch()
    assert ids.shape == lab.shape == attn.shape == (2, 10)
    # ex1 has 8 tokens: positions 8 and 9 are padding
    assert ids[0, 8:].tolist() == [PAD, PAD]
    assert lab[0, 8:].tolist() == [-100, -100]
    assert attn[0].tolist() == [1] * 8 + [0, 0]


def test_sft_loss_counts_only_supervised_targets() -> None:
    ids, lab, _ = toy_batch()
    _, n = sft_loss(random_logits(*ids.shape), lab)
    # ex1: 20, 21, 22, EOS = 4 ; ex2: 30, 31, EOS, 32, EOS = 5
    assert int(n) == 9


def test_sft_loss_matches_manual_computation() -> None:
    ids, lab, _ = toy_batch()
    logits = random_logits(*ids.shape).detach()
    loss, _ = sft_loss(logits, lab)
    logp = F.log_softmax(logits, -1)
    manual = [
        -logp[b, t - 1, lab[b, t]]
        for b in range(ids.size(0))
        for t in range(1, ids.size(1))
        if lab[b, t] != IGNORE_INDEX
    ]
    assert torch.allclose(loss, torch.stack(manual).mean(), atol=1e-6)


def test_explicit_mask_equals_ignore_index() -> None:
    ids, lab, _ = toy_batch()
    logits = random_logits(*ids.shape)
    loss_a, _ = sft_loss(logits, lab)
    loss_b = sft_loss_explicit_mask(logits, lab)
    assert torch.allclose(loss_a, loss_b, atol=1e-6), "-100 is just an encoding of the mask m_t"


def test_no_gradient_on_positions_predicting_masked_tokens() -> None:
    ids, lab, _ = toy_batch()
    logits = random_logits(*ids.shape)
    loss, _ = sft_loss(logits, lab)
    loss.backward()
    g = grad_of(logits).abs().sum(-1)  # (B, T)
    predicts_masked = torch.ones_like(g, dtype=torch.bool)
    predicts_masked[:, :-1] = lab[:, 1:] == IGNORE_INDEX  # output t targets label t+1
    assert g[predicts_masked].sum().item() == 0.0
    # but the output of the LAST prompt token predicts the 1st answer token: it counts
    assert g[0, 3] > 0, "position 3 (end of prompt) predicts token 20: must receive gradient"


def test_shift_is_required() -> None:
    """Without shift, output t is compared to token t itself: different loss."""
    ids, lab, _ = toy_batch()
    logits = random_logits(*ids.shape)
    shifted, _ = sft_loss(logits, lab)
    unshifted = F.cross_entropy(logits.reshape(-1, V), lab.reshape(-1), ignore_index=IGNORE_INDEX)
    assert not torch.allclose(shifted, unshifted)


def test_hf_style_padding_variant_is_equivalent() -> None:
    """Length-T variant: labels shifted left + -100 at the end (what HF does)."""
    ids, lab, _ = toy_batch()
    logits = random_logits(*ids.shape)
    ref, _ = sft_loss(logits, lab)
    shift_labels = torch.cat([lab[:, 1:], torch.full_like(lab[:, :1], IGNORE_INDEX)], dim=1)
    hf = F.cross_entropy(logits.reshape(-1, V), shift_labels.reshape(-1), ignore_index=IGNORE_INDEX)
    assert torch.allclose(ref, hf, atol=1e-6)


def test_masking_changes_the_loss_course_example() -> None:
    """Course numeric example: 1.457 without mask vs 0.400 with mask."""
    per_tok = torch.tensor([2.0, 1.5, 3.0, 2.5, 0.4, 0.2, 0.6])
    mask = torch.tensor([0, 0, 0, 0, 1, 1, 1.0])
    assert abs(per_tok.mean().item() - 1.4571) < 1e-3
    assert abs((per_tok * mask).sum().item() / mask.sum().item() - 0.4) < 1e-6


def _full_batch_grad(ids: torch.Tensor, lab: torch.Tensor) -> torch.Tensor:
    logits = random_logits(*ids.shape)
    loss, _ = sft_loss(logits, lab)
    loss.backward()
    return grad_of(logits).clone()


def test_correct_accumulation_matches_full_batch() -> None:
    ids, lab, _ = toy_batch()
    g_full = _full_batch_grad(ids, lab)
    logits = random_logits(*ids.shape)  # same logits (same seed)
    accumulate([(logits[:1], lab[:1]), (logits[1:], lab[1:])])
    assert torch.allclose(g_full, grad_of(logits), atol=1e-6)


def test_naive_accumulation_is_wrong_when_token_counts_differ() -> None:
    ids, lab, _ = toy_batch()  # 4 supervised tokens vs 5
    g_full = _full_batch_grad(ids, lab)
    logits = random_logits(*ids.shape)
    accumulate_naive([(logits[:1], lab[:1]), (logits[1:], lab[1:])])
    assert not torch.allclose(g_full, grad_of(logits), atol=1e-6)


def test_token_mean_vs_sequence_mean_course_example() -> None:
    """Course example: per-token mean 0.36 vs per-sequence mean 0.60."""
    a, b = torch.full((2,), 1.0), torch.full((8,), 0.2)
    token_mean = torch.cat([a, b]).mean().item()
    seq_mean = ((a.mean() + b.mean()) / 2).item()
    assert abs(token_mean - 0.36) < 1e-6 and abs(seq_mean - 0.60) < 1e-6
