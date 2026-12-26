"""
Expert Weight Check

Measures how far the trained experts moved from the pretrained GPT-2 MLP they
started as, and from each other. Every distance is the L2 norm of the weight
difference over all of an expert's parameters, divided by the norm of the
pretrained MLP in the same layer. The 10,000-step dense model's MLP is shown
for comparison.

Usage:
    uv run python -m scripts.expert_weight_check --checkpoints checkpoints
"""

import argparse
from itertools import combinations
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel

from moe_emergence.analysis import HF_CACHE, load_moe_model


def flat_weights(module: torch.nn.Module) -> torch.Tensor:
    """
    Concatenates every parameter of a module into one vector.

    Args:
        module (torch.nn.Module): Module to read.

    Returns:
        torch.Tensor: Float32 vector on the CPU.
    """
    return torch.cat([p.detach().float().cpu().flatten() for p in module.parameters()])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=Path, default=Path("checkpoints"), help="folder of runs"
    )
    args = parser.parse_args()

    pretrained = GPT2LMHeadModel.from_pretrained("gpt2", cache_dir=str(HF_CACHE))
    _, moe_modules, _ = load_moe_model(
        str(args.checkpoints / "moe-main" / "final-model")
    )
    dense, _, _ = load_moe_model(str(args.checkpoints / "dense-10k" / "final-model"))

    columns = [
        "expert to pretrained",
        "expert to expert",
        "expert to mean",
        "mean to pretrained",
        "dense to pretrained",
    ]
    print("\nMean distance relative to the norm of the pretrained MLP")
    print(f"{'layer':<7}" + "".join(f"{c:<22}" for c in columns))
    for layer, moe in moe_modules.items():
        start = flat_weights(pretrained.get_submodule(f"transformer.h.{layer}.mlp"))
        experts = [flat_weights(e) for e in moe.experts]
        mean = torch.stack(experts).mean(dim=0)
        dense_mlp = flat_weights(dense.get_submodule(f"transformer.h.{layer}.mlp"))
        cells = [
            torch.stack([(e - start).norm() for e in experts]).mean(),
            torch.stack([(a - b).norm() for a, b in combinations(experts, 2)]).mean(),
            torch.stack([(e - mean).norm() for e in experts]).mean(),
            (mean - start).norm(),
            (dense_mlp - start).norm(),
        ]
        scale = start.norm()
        print(f"{layer:<7}" + "".join(f"{(c / scale).item():<22.4f}" for c in cells))


if __name__ == "__main__":
    main()
