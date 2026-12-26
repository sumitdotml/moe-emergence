"""
Random Gate Check

Measures how much domain and token-type signal a router could pick up from its
inputs, by reading them with fresh random gates. A gate is an untrained 768 by
8 linear layer, and each token goes to the expert with the largest gate output.
The gates only record which expert they would pick, so the model itself still
routes with its own router.

The same 3 gates are applied to 2 backbones, the trained MoE (moe-main) and
GPT-2 with untrained MoE layers on seed 42. Their own routers, and untrained
routers on seeds 0 and 1, are printed for comparison.

It prints 2 measures in bits, per MoE layer.

1. Domain information on the eval blocks of code, math and prose.
2. Token-type information on the Python token types of the code eval texts,
   with the 6 types weighted equally. The entropy of expert use is in brackets,
   at most 3 bits for 8 experts.

Usage:
    uv run python -m scripts.random_gate_check --checkpoints checkpoints \\
        --save-token-types token-type-fractions.json
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from moe_emergence.analysis import (
    HF_CACHE,
    build_domain_eval_blocks,
    compute_domain_expert_fractions,
    compute_token_type_routing,
    load_domain_split,
    load_moe_model,
    load_untrained_moe_model,
    routing_entropy,
    routing_information,
    save_fractions,
)
from moe_emergence.gpt2_moe import MoEWrapper

DOMAINS = ["code", "math", "prose"]
TOKEN_TYPES = ["KEYWORD", "NAME", "NUMBER", "STRING", "OP", "COMMENT"]
LAYERS = [8, 9, 10, 11]
GATE_SEEDS = [42, 0, 1]
UNTRAINED_SEEDS = [0, 1]


def make_gates(seed: int, device: str) -> dict[int, torch.Tensor]:
    """
    Draws one random gate per MoE layer.

    Args:
        seed (int): Seed set before the first gate is drawn.
        device (str): Device for the gate weights.

    Returns:
        dict[int, torch.Tensor]: Gate weights of shape ``[8, 768]`` keyed by layer.
    """
    torch.manual_seed(seed)
    return {
        li: torch.nn.Linear(768, 8, bias=False).weight.detach().to(device)
        for li in LAYERS
    }


def record_gate_choices(
    moe_modules: dict[int, MoEWrapper], gates: dict[int, torch.Tensor]
) -> list:
    """
    Replaces the recorded expert choice in each MoE layer with a gate's choice.

    The forward pass is unchanged. Only ``last_aux``, which the analysis
    functions read, holds the gate's choice.

    Args:
        moe_modules (dict[int, MoEWrapper]): MoE wrappers keyed by layer index.
        gates (dict[int, torch.Tensor]): Gate weights keyed by layer index.

    Returns:
        list: Hook handles. Calling ``remove()`` on each restores the router.
    """

    def make_hook(gate: torch.Tensor):
        def hook(module: MoEWrapper, args: tuple, output: torch.Tensor) -> None:
            assert module.last_aux is not None
            hidden = args[0].reshape(-1, gate.shape[1])
            chosen = (hidden @ gate.T).argmax(dim=-1, keepdim=True)
            aux = module.last_aux._replace(topk_indices=chosen)
            object.__setattr__(module, "last_aux", aux)

        return hook

    return [
        moe_modules[li].register_forward_hook(make_hook(gates[li])) for li in LAYERS
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=Path, default=Path("checkpoints"), help="folder of runs"
    )
    parser.add_argument(
        "--save-token-types", type=Path, help="JSON file for the token-type fractions"
    )
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("gpt2", cache_dir=str(HF_CACHE))
    blocks = {d: build_domain_eval_blocks(d, tokenizer) for d in DOMAINS}
    _, code_eval = load_domain_split("code")
    gates = {seed: make_gates(seed, device) for seed in GATE_SEEDS}

    stem = args.checkpoints / "moe-main" / "final-model"
    trained, trained_moe, _ = load_moe_model(str(stem), device)
    untrained, untrained_moe = load_untrained_moe_model(42, device)
    runs = []
    for backbone, model, moe in [
        ("trained (moe-main)", trained, trained_moe),
        ("untrained, seed 42", untrained, untrained_moe),
    ]:
        runs.append((f"{backbone}, own router", model, moe, None))
        for seed in GATE_SEEDS:
            runs.append((f"{backbone}, gate seed {seed}", model, moe, gates[seed]))

    domain_rows, token_rows = {}, {}
    for name, model, moe, gate in runs:
        hooks = record_gate_choices(moe, gate) if gate is not None else []
        domain_rows[name] = compute_domain_expert_fractions(model, moe, blocks, device)
        token_rows[name] = compute_token_type_routing(
            model, moe, code_eval, tokenizer, device
        )
        for hook in hooks:
            hook.remove()
    del trained, untrained
    for seed in UNTRAINED_SEEDS:
        model, moe = load_untrained_moe_model(seed, device)
        name = f"untrained, seed {seed}, own router"
        domain_rows[name] = compute_domain_expert_fractions(model, moe, blocks, device)
        token_rows[name] = compute_token_type_routing(
            model, moe, code_eval, tokenizer, device
        )

    if args.save_token_types:
        save_fractions(args.save_token_types, token_rows)

    header = f"{'backbone and router':<40}" + "".join(
        f"layer {li:<14}" for li in LAYERS
    )
    print("\nDomain information in bits, per MoE layer")
    print(header)
    for name, fractions in domain_rows.items():
        cells = [
            routing_information([fractions[li][d] for d in DOMAINS]) for li in LAYERS
        ]
        print(f"{name:<40}" + "".join(f"{c:<20.3f}" for c in cells))

    print("\nToken-type information in bits (entropy of expert use), per MoE layer")
    print(header)
    for name, fractions in token_rows.items():
        cells = []
        for li in LAYERS:
            rows = [fractions[li][t] for t in TOKEN_TYPES]
            mean = torch.stack(rows).mean(dim=0)
            info = routing_information(rows)
            cells.append(f"{info:.3f} ({routing_entropy(mean):.2f})")
        print(f"{name:<40}" + "".join(f"{c:<20}" for c in cells))

    print("\nLargest expert share per token type, layer 9")
    for name, fractions in token_rows.items():
        if "own router" in name:
            shares = ", ".join(
                f"{t} {fractions[9][t].max().item():.0%}" for t in TOKEN_TYPES
            )
            print(f"{name:<40}{shares}")


if __name__ == "__main__":
    main()
