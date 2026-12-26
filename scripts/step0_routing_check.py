"""
Step-0 Routing Check

Compares how the trained MoE routes each domain's eval tokens with how an
untrained router does it. The untrained model is GPT-2 with the MoE layers
installed and no training, so its routers are still at their starting weights.

For each MoE layer it prints the domain information in bits. That is how much
knowing the chosen expert says about the domain, from 0 (every domain is routed
the same way) to 1.585 (each domain has its own experts).

Usage:
    uv run python -m scripts.step0_routing_check
"""

import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

from moe_emergence.analysis import (
    HF_CACHE,
    build_domain_eval_blocks,
    compute_domain_expert_fractions,
    load_moe_model,
)
from moe_emergence.gpt2_moe import install_moe_layers

DOMAINS = ["code", "math", "prose"]
UNTRAINED_SEEDS = [42, 0, 1]
TRAINED_CHECKPOINT = "checkpoints/moe-main/final-model"


def domain_information(fractions: dict[str, torch.Tensor]) -> float:
    """
    Computes the mutual information between domain and chosen expert.

    Each domain gets the same weight, so this is the entropy of the average
    routing distribution minus the average entropy of the per-domain ones.

    Args:
        fractions (dict[str, torch.Tensor]): Expert fractions per domain, each of shape ``[n_experts]``.

    Returns:
        float: Mutual information in bits.
    """

    def entropy(p: torch.Tensor) -> torch.Tensor:
        p = p[p > 0]
        return -(p * p.log2()).sum()

    per_domain = torch.stack([fractions[d] for d in DOMAINS])
    mean_entropy = torch.stack([entropy(p) for p in per_domain]).mean()
    return (entropy(per_domain.mean(dim=0)) - mean_entropy).item()


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("gpt2", cache_dir=str(HF_CACHE))
    blocks = {d: build_domain_eval_blocks(d, tokenizer) for d in DOMAINS}

    results = {}
    for seed in UNTRAINED_SEEDS:
        # seeding before the model load, the same order as train.py
        torch.manual_seed(seed)
        model = GPT2LMHeadModel.from_pretrained("gpt2", cache_dir=str(HF_CACHE))
        model, moe_modules = install_moe_layers(model)
        model = model.to(device).eval()
        results[f"untrained, seed {seed}"] = compute_domain_expert_fractions(
            model, moe_modules, blocks, device
        )

    model, moe_modules, _ = load_moe_model(TRAINED_CHECKPOINT, device)
    results["trained (moe-main)"] = compute_domain_expert_fractions(
        model, moe_modules, blocks, device
    )

    layers = sorted(next(iter(results.values())))
    print("\nDomain information in bits, per MoE layer")
    print(f"{'model':<22}" + "".join(f"layer {li:<5}" for li in layers))
    for name, fractions in results.items():
        row = "".join(f"{domain_information(fractions[li]):<11.3f}" for li in layers)
        print(f"{name:<22}{row}")

    print("\nLargest expert share per domain")
    for name, fractions in results.items():
        for li in layers:
            shares = ", ".join(
                f"{d} {fractions[li][d].max().item():.0%}" for d in DOMAINS
            )
            print(f"{name:<22}layer {li:<3}{shares}")


if __name__ == "__main__":
    main()
