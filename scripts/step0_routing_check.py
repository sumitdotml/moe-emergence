"""
Step-0 Routing Check

Compares how the trained MoE routes each domain's eval tokens with how an
untrained router does it. The untrained model is GPT-2 with the MoE layers
installed and no training, so its routers are still at their starting weights.

For each MoE layer it prints the domain information in bits. That is how much
knowing the chosen expert says about the domain, from 0 (every domain is routed
the same way) to 1.585 (each domain has its own experts).

Usage:
    uv run python -m scripts.step0_routing_check --checkpoints checkpoints \\
        --save step0-fractions.json
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from moe_emergence.analysis import (
    HF_CACHE,
    build_domain_eval_blocks,
    compute_domain_expert_fractions,
    load_moe_model,
    load_untrained_moe_model,
    routing_information,
    save_fractions,
)

DOMAINS = ["code", "math", "prose"]
UNTRAINED_SEEDS = [42, 0, 1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=Path, default=Path("checkpoints"), help="folder of runs"
    )
    parser.add_argument("--save", type=Path, help="JSON file for the expert fractions")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("gpt2", cache_dir=str(HF_CACHE))
    blocks = {d: build_domain_eval_blocks(d, tokenizer) for d in DOMAINS}

    results = {}
    for seed in UNTRAINED_SEEDS:
        model, moe_modules = load_untrained_moe_model(seed, device)
        results[f"untrained, seed {seed}"] = compute_domain_expert_fractions(
            model, moe_modules, blocks, device
        )

    stem = args.checkpoints / "moe-main" / "final-model"
    model, moe_modules, _ = load_moe_model(str(stem), device)
    results["trained (moe-main)"] = compute_domain_expert_fractions(
        model, moe_modules, blocks, device
    )

    if args.save:
        save_fractions(args.save, results)

    layers = sorted(next(iter(results.values())))
    print("\nDomain information in bits, per MoE layer")
    print(f"{'model':<22}" + "".join(f"layer {li:<5}" for li in layers))
    for name, fractions in results.items():
        row = "".join(
            f"{routing_information([fractions[li][d] for d in DOMAINS]):<11.3f}"
            for li in layers
        )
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
