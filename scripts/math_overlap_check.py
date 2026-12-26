"""
Math Overlap Check

Splits the math eval problems by how much of their text also appears in the
math training text, and compares the given runs on each part.

Overlap is the share of a problem's 10-word sequences that also appear in some
training problem. The problems are cut into 4 equal groups by overlap, and the
loss of each run is the token-weighted mean over the problems in a group. Only
problems with at least 20 scored tokens are kept.

Each later run is compared with each earlier one in the order given, as a
percentage change in loss and as the correlation between overlap and the
per-problem loss difference.

Usage:
    uv run python -m scripts.math_overlap_check --checkpoints checkpoints
    uv run python -m scripts.math_overlap_check --checkpoints checkpoints \\
        --runs dense-s42 moe-main-s42 moe-token-split-s42
"""

import argparse
from itertools import combinations
from pathlib import Path
import re

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel

from moe_emergence.analysis import (
    HF_CACHE,
    build_domain_eval_blocks,
    load_domain_split,
    load_moe_model,
)
from moe_emergence.data import collate_packed

MIN_TOKENS = 20


def word_sequences(text: str, n: int = 10) -> set[int]:
    """
    Collects the hashes of every n-word sequence in a text, lowercased.

    Args:
        text (str): Text to read.
        n (int): Number of words per sequence.

    Returns:
        set[int]: Hashes of the sequences.
    """
    words = re.findall(r"\S+", text.lower())
    return {hash(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}


@torch.no_grad()
def token_losses(
    model: GPT2LMHeadModel, ids: torch.Tensor, device: str
) -> torch.Tensor:
    """
    Computes the loss of every predicted token in the eval blocks.

    Args:
        model (GPT2LMHeadModel): Model in eval mode.
        ids (torch.Tensor): Token IDs of shape ``[n_blocks, block_size]``.
        device (str): Device the model is on.

    Returns:
        torch.Tensor: Losses of shape ``[n_blocks * (block_size - 1)]``.
    """
    out = []
    for batch in ids.split(4):
        x = batch.to(device)
        logits = model(x).logits[:, :-1]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none"
        )
        out.append(loss.cpu())
    return torch.cat(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=Path, default=Path("checkpoints"), help="folder of runs"
    )
    parser.add_argument(
        "--runs", nargs="+", default=["dense-10k", "moe-main"], help="runs to compare"
    )
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("gpt2", cache_dir=str(HF_CACHE))
    train_texts, eval_texts = load_domain_split("math")

    train_sequences = set()
    for text in train_texts:
        train_sequences |= word_sequences(text)
    overlap = []
    for text in eval_texts:
        sequences = word_sequences(text)
        shared = len(sequences & train_sequences)
        overlap.append(shared / len(sequences) if sequences else 0.0)
    train_problems = {t.split("\n\n")[0].strip() for t in train_texts}
    same = sum(t.split("\n\n")[0].strip() in train_problems for t in eval_texts)
    print(f"\neval problems {len(eval_texts)}, train problems {len(train_texts)}")
    print(f"eval problems found word for word in train: {same}")

    blocks = build_domain_eval_blocks("math", tokenizer)
    ids = collate_packed(blocks)["input_ids"]
    eos = (ids.reshape(-1) == tokenizer.eos_token_id).long()
    # giving each end-of-text token to the problem it ends
    problem = (torch.cumsum(eos, 0) - eos).view(ids.shape)[:, 1:].reshape(-1)
    print(
        f"blocks {len(ids)}, end-of-text tokens in blocks {int(eos.sum())}, "
        f"highest problem index {int(problem.max())}"
    )

    n = len(eval_texts) + 1
    count = torch.zeros(n).index_add_(0, problem, torch.ones(problem.numel()))
    keep = [i for i in range(len(eval_texts)) if count[i] >= MIN_TOKENS]
    weight = count[keep]
    ov = torch.tensor([overlap[i] for i in keep])

    per_problem = {}
    for run in args.runs:
        model, _, _ = load_moe_model(
            str(args.checkpoints / run / "final-model"), device
        )
        losses = token_losses(model, ids, device)
        print(f"{run}: mean token loss on math eval blocks {losses.mean():.4f}")
        per_problem[run] = torch.zeros(n).index_add_(0, problem, losses)[keep] / weight
        del model

    pairs = list(combinations(args.runs, 2))
    print(f"problems with {MIN_TOKENS} or more scored tokens: {len(keep)}")
    for first, second in pairs:
        lower = (per_problem[second] < per_problem[first]).float().mean()
        print(f"{second} lower than {first} on {lower:.1%} of them")
    print(f"overlap: median {ov.median():.3f}, mean {ov.mean():.3f}")

    edges = [0.0, *torch.quantile(ov, torch.tensor([0.25, 0.5, 0.75])).tolist(), 1.01]
    header = f"\n{'overlap quarter':<18}{'problems':<10}"
    names = [f"{b} vs {a}" for a, b in pairs]
    run_w = max(len(run) for run in args.runs) + 2
    pair_w = max(len(name) for name in names) + 2
    header += "".join(f"{run:<{run_w}}" for run in args.runs)
    header += "".join(f"{name:<{pair_w}}" for name in names)
    print(header)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (ov >= lo) & (ov < hi)
        mean = {
            run: ((loss[sel] * weight[sel]).sum() / weight[sel].sum()).item()
            for run, loss in per_problem.items()
        }
        row = f"{f'[{lo:.2f}, {min(hi, 1.0):.2f})':<18}{int(sel.sum()):<10}"
        row += "".join(f"{mean[run]:<{run_w}.4f}" for run in args.runs)
        row += "".join(f"{f'{mean[b] / mean[a] - 1:+.1%}':<{pair_w}}" for a, b in pairs)
        print(row)

    for first, second in pairs:
        diff = per_problem[second] - per_problem[first]
        corr = torch.corrcoef(torch.stack([ov, diff]))[0, 1]
        print(f"correlation of overlap with {second} minus {first}: {corr:+.3f}")


if __name__ == "__main__":
    main()
