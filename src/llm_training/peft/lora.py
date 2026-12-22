import torch
from torch import nn


class LoRALinear(nn.Module):
    """y = W0 x + (alpha/r) * B A x ; W0 frozen, only A and B are trained."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)  # W0 (and bias) frozen
        self.r, self.alpha, self.scaling = r, alpha, alpha / r
        self.lora_A = nn.Linear(base.in_features, r, bias=False)  # weight (r, d_in), default kaiming_uniform(a=√5)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)  # weight (d_out, r)
        nn.init.zeros_(self.lora_B.weight)  # B=0 so the update BA starts at 0 while A still gets gradient later
        self.dropout = nn.Dropout(dropout)
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y: torch.Tensor = self.base(x)
        if self.merged:
            return y
        # Never build B@A (d_out x d_in): go through the rank-r bottleneck
        update: torch.Tensor = self.lora_B(self.lora_A(self.dropout(x)))
        return y + update * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        """For inference: zero added latency."""
        if not self.merged:
            self.base.weight += (self.lora_B.weight @ self.lora_A.weight) * self.scaling
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight -= (self.lora_B.weight @ self.lora_A.weight) * self.scaling
            self.merged = False


def inject_lora(
    model: nn.Module,
    target: tuple[str, ...] = ("q_proj", "v_proj"),
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
) -> nn.Module:
    for p in model.parameters():
        p.requires_grad_(False)  # whole model frozen
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and name in target:
                setattr(parent, name, LoRALinear(child, r, alpha, dropout))
    return model


def count_params(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
