"""
Random Routing Check

Scores the trained MoE on the eval set with its own router, then again with
every token sent to a random expert in all 4 MoE layers. Nothing is trained.

If the loss barely moves, the 8 experts learned nearly the same thing. If it
rises, the experts differ and the router's choices matter.

Usage:
    uv run python -m scripts.random_routing_check --checkpoints checkpoints
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, GPT2LMHeadModel

from moe_emergence.analysis import (
    HF_CACHE,
    PackedBlock,
    PackedBlocksDataset,
    build_domain_eval_blocks,
    load_moe_model,
)
from moe_emergence.data import collate_packed
from moe_emergence.moe import Router, RouterOutput
from moe_emergence.train import compute_sequence_lm_losses

DOMAINS = ["code", "math", "prose"]
RANDOM_SEEDS = [0, 1, 2]


@torch.no_grad()
def eval_losses(
    model: GPT2LMHeadModel, blocks: dict[str, list[PackedBlock]], device: str
) -> dict[str, float]:
    """
    Computes the mean LM loss per domain and over all eval blocks.

    Args:
        model (GPT2LMHeadModel): Model in eval mode.
        blocks (dict[str, list[PackedBlock]]): Eval blocks per domain.
        device (str): Device the model is on.

    Returns:
        dict[str, float]: Mean loss for each domain, plus ``"all"`` for every block together.
    """
    per_domain = {}
    for domain in DOMAINS:
        loader = DataLoader(
            PackedBlocksDataset(blocks[domain]),
            batch_size=4,
            collate_fn=collate_packed,
        )
        losses = []
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            losses.append(
                compute_sequence_lm_losses(model(input_ids).logits, input_ids)
            )
        per_domain[domain] = torch.cat(losses)

    means = {d: per_domain[d].mean().item() for d in DOMAINS}
    means["all"] = torch.cat(list(per_domain.values())).mean().item()
    return means


def use_random_routing(moe_modules: dict, seed: int) -> list:
    """
    Makes every router pick a uniformly random expert for each token.

    Top-1 routing gives the chosen expert a weight of 1 in eval mode, so
    replacing the indices is enough.

    Args:
        moe_modules (dict): MoE wrappers keyed by layer index.
        seed (int): Seed for the random expert choices.

    Returns:
        list: Hook handles. Calling ``remove()`` on each restores learned routing.
    """
    generator = torch.Generator().manual_seed(seed)

    def pick_random_experts(
        router: Router, args: tuple, output: RouterOutput
    ) -> RouterOutput:
        chosen = output.topk_indices
        n_experts = output.router_probs.shape[-1]
        random = torch.randint(n_experts, chosen.shape, generator=generator)
        return output._replace(topk_indices=random.to(chosen.device))

    return [
        m.router.register_forward_hook(pick_random_experts)
        for m in moe_modules.values()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=Path, default=Path("checkpoints"), help="folder of runs"
    )
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("gpt2", cache_dir=str(HF_CACHE))
    blocks = {d: build_domain_eval_blocks(d, tokenizer) for d in DOMAINS}
    stem = args.checkpoints / "moe-main" / "final-model"
    model, moe_modules, _ = load_moe_model(str(stem), device)

    results = {"learned routing": eval_losses(model, blocks, device)}
    for seed in RANDOM_SEEDS:
        hooks = use_random_routing(moe_modules, seed)
        results[f"random routing, seed {seed}"] = eval_losses(model, blocks, device)
        for hook in hooks:
            hook.remove()

    columns = ["all", *DOMAINS]
    learned = results["learned routing"]
    print("\nEval LM loss of the trained MoE (moe-main)")
    print(f"{'routing':<26}" + "".join(f"{c:<18}" for c in columns))
    for name, losses in results.items():
        cells = [
            f"{losses[c]:.4f} ({losses[c] / learned[c] - 1:+.1%})" for c in columns
        ]
        print(f"{name:<26}" + "".join(f"{cell:<18}" for cell in cells))


if __name__ == "__main__":
    main()
