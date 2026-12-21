import torch
import torch.nn.functional as F

IGNORE_INDEX = -100  # default ignore_index of F.cross_entropy

Example = tuple[list[int], list[int]]


def build_example(prompt_ids: list[int], answer_ids: list[int], eos_id: int) -> Example:
    """Single-turn: prompt masked, answer + EOS supervised."""
    input_ids = prompt_ids + answer_ids + [eos_id]
    labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids + [eos_id]
    return input_ids, labels


def build_chat(turns: list[tuple[str, list[int]]], eos_id: int) -> Example:
    """Multi-turn: every assistant turn (+ its closing EOS) is supervised, nothing else."""
    input_ids: list[int] = []
    labels: list[int] = []
    for role, ids in turns:
        if role == "assistant":
            ids = ids + [eos_id]
            input_ids += ids
            labels += ids
        else:
            input_ids += ids
            labels += [IGNORE_INDEX] * len(ids)
    return input_ids, labels


def collate(batch: list[Example], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right padding. Padding is never supervised (label -100, attention 0)."""
    T = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), T), IGNORE_INDEX, dtype=torch.long)
    attn = torch.zeros((len(batch), T), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        lab[i, : len(y)] = torch.tensor(y)
        attn[i, : len(x)] = 1
    return ids, lab, attn


def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift (logits[:, t] predicts t+1), labels aligned with input_ids (Hugging Face convention)."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    loss_sum = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )
    n_tokens = (shift_labels != IGNORE_INDEX).sum()
    return loss_sum / n_tokens, n_tokens


def sft_loss_explicit_mask(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Same loss without ignore_index: explicit mask m_t ('JAX-style')."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = (shift_labels != IGNORE_INDEX).float()
    safe_targets = shift_labels.clamp(min=0)  # any valid id, masked out afterwards
    per_tok = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        safe_targets.reshape(-1),
        reduction="none",
    )
    return (per_tok * mask.reshape(-1)).sum() / mask.sum()


def accumulate(micro_batches: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Correct gradient accumulation: sum of losses / GLOBAL token count."""
    total = sum((lab[:, 1:] != IGNORE_INDEX).sum() for _, lab in micro_batches)
    for logits, lab in micro_batches:
        loss_sum = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)),
            lab[:, 1:].reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        )
        (loss_sum / total).backward()


def accumulate_naive(micro_batches: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """BUGGY on purpose (the trap): per-micro-batch mean, then / number of micro-batches."""
    for logits, lab in micro_batches:
        loss, _ = sft_loss(logits, lab)
        (loss / len(micro_batches)).backward()
