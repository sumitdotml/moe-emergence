import pytest
import torch

from moe_emergence.moe import compute_load_balance_loss


def test_load_balance_loss_is_one_at_uniform_balance():
    probs = torch.full((8, 4), 0.25)
    indices = torch.arange(8).remainder(4).unsqueeze(1)
    loss = compute_load_balance_loss(probs, indices, n_experts=4)
    assert loss.item() == pytest.approx(1.0)


def test_load_balance_loss_goes_below_one():
    # 2 tokens pick expert 0 by a hair and 1 token puts all its probability on
    # expert 1, so f = [2/3, 1/3] and P = [0.34, 0.66]
    probs = torch.tensor([[0.51, 0.49], [0.51, 0.49], [0.0, 1.0]])
    indices = probs.argmax(dim=-1, keepdim=True)
    loss = compute_load_balance_loss(probs, indices, n_experts=2)
    assert loss.item() == pytest.approx(2 * (2 / 3 * 0.34 + 1 / 3 * 0.66))
    assert loss.item() < 1.0
