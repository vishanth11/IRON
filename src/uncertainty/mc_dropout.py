"""Monte Carlo Dropout interface for compatible PyTorch neural models."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.uncertainty.entropy import predictive_entropy


class MCDropoutMLP(nn.Module):
    """Lightweight tabular neural classifier with explicit Dropout layers for MC sampling."""

    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout_rate: float = 0.25, num_classes: int = 2) -> None:
        super().__init__()
        if input_dim < 1 or hidden_dim < 1 or not 0.0 < dropout_rate < 1.0:
            raise ValueError("Invalid MCDropoutMLP dimensions or dropout rate")
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def enable_mc_dropout(model: nn.Module) -> int:
    """Set model to eval mode while enabling Dropout modules for stochastic passes."""
    model.eval()
    active_dropouts = 0
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            module.train()
            active_dropouts += 1
    if active_dropouts == 0:
        raise ValueError("Model contains no Dropout modules for MC Dropout")
    return active_dropouts


def mc_dropout_predict(
    model: nn.Module,
    x: np.ndarray | torch.Tensor,
    *,
    n_passes: int = 25,
    seed: int = 42,
) -> dict[str, np.ndarray | int]:
    """Run stochastic forward passes with verified active dropout."""
    if n_passes < 2:
        raise ValueError("n_passes must be at least 2")
    n_drop = enable_mc_dropout(model)
    tensor_x = x if isinstance(x, torch.Tensor) else torch.tensor(np.asarray(x, dtype=np.float32))
    if tensor_x.ndim != 2 or tensor_x.shape[0] == 0 or not torch.isfinite(tensor_x).all():
        raise ValueError("MC Dropout requires nonempty finite 2D input tensor")

    torch.manual_seed(seed)
    pass_probs: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(n_passes):
            logits = model(tensor_x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            pass_probs.append(probs)

    stacked = np.stack(pass_probs, axis=0)
    mean_probs = np.mean(stacked, axis=0)
    var_probs = np.var(stacked, axis=0)
    total_ent = predictive_entropy(mean_probs)
    exp_ent = np.mean(np.stack([predictive_entropy(stacked[i]) for i in range(n_passes)], axis=0), axis=0)
    mutual_info = np.maximum(0.0, total_ent - exp_ent)

    preds = np.argmax(stacked, axis=2)
    majority = np.argmax(mean_probs, axis=1)
    disagreement = np.mean(preds != majority[None, :], axis=0)
    max_pass_diff = float(np.max(np.abs(stacked[0] - stacked[1])))

    return {
        "active_dropout_layers": n_drop,
        "mean_probabilities": mean_probs,
        "predictive_variance": var_probs,
        "predictive_entropy": total_ent,
        "epistemic_mutual_information": mutual_info,
        "disagreement_rate": disagreement,
        "max_stochastic_pass_diff": max_pass_diff,
    }
