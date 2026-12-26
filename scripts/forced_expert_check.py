"""
Forced Expert Check

Scores the trained MoE on the eval set with every token sent to 1 expert,
in 2 ways, with nothing trained.

1. The same expert number in all 4 MoE layers, once for each of the 8 numbers.
2. One layer at a time, with the other 3 layers keeping learned routing.

Expert numbers in different layers have nothing to do with each other, so the
first way tests fixed paths through the 4 layers and the second tests each
expert inside its own layer. Learned routing and the 10,000-step dense model
are printed for comparison, and every percentage is against learned routing.

Usage:
    uv run python -m scripts.forced_expert_check --checkpoints checkpoints
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from moe_emergence.analysis import HF_CACHE, build_domain_eval_blocks, load_moe_model
from moe_emergence.moe import Router, RouterOutput
from scripts.random_routing_check import DOMAINS, eval_losses

COLUMNS = ["all", *DOMAINS]


def force_expert(routers: list[Router], expert: int) -> list:
    """
    Makes the given routers send every token to one expert.

    Top-1 routing gives the chosen expert a weight of 1 in eval mode, so
    replacing the indices is enough.

    Args:
        routers (list[Router]): Routers to override.
        expert (int): Expert index every token goes to.

    Returns:
        list: Hook handles. Calling ``remove()`` on each restores learned routing.
    """

    def pick_one_expert(
        router: Router, args: tuple, output: RouterOutput
    ) -> RouterOutput:
        chosen = torch.full_like(output.topk_indices, expert)
        return output._replace(topk_indices=chosen)

    return [router.register_forward_hook(pick_one_expert) for router in routers]


def print_row(name: str, losses: dict[str, float], learned: dict[str, float]) -> None:
    cells = [f"{losses[c]:.4f} ({losses[c] / learned[c] - 1:+.1%})" for c in COLUMNS]
    print(f"{name:<22}" + "".join(f"{cell:<18}" for cell in cells), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=Path, default=Path("checkpoints"), help="folder of runs"
    )
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("gpt2", cache_dir=str(HF_CACHE))
    blocks = {d: build_domain_eval_blocks(d, tokenizer) for d in DOMAINS}

    dense, _, _ = load_moe_model(
        str(args.checkpoints / "dense-10k" / "final-model"), device
    )
    dense_losses = eval_losses(dense, blocks, device)
    del dense

    stem = args.checkpoints / "moe-main" / "final-model"
    model, moe_modules, _ = load_moe_model(str(stem), device)
    learned = eval_losses(model, blocks, device)
    header = f"{'routing':<22}" + "".join(f"{c:<18}" for c in COLUMNS)

    print("\nEval LM loss of the trained MoE (moe-main), one expert in all 4 layers")
    print(header)
    print_row("learned routing", learned, learned)
    print_row("dense-10k", dense_losses, learned)
    routers = [m.router for m in moe_modules.values()]
    for expert in range(8):
        hooks = force_expert(routers, expert)
        print_row(f"expert {expert}", eval_losses(model, blocks, device), learned)
        for hook in hooks:
            hook.remove()

    print("\nEval LM loss of the trained MoE (moe-main), one layer at a time")
    print(header)
    for layer, moe in moe_modules.items():
        for expert in range(8):
            hooks = force_expert([moe.router], expert)
            losses = eval_losses(model, blocks, device)
            print_row(f"layer {layer}, expert {expert}", losses, learned)
            for hook in hooks:
                hook.remove()


if __name__ == "__main__":
    main()
