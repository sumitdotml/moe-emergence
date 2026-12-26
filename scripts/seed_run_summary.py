"""Reads the seed runs and applies the rule from docs/decisions/014.

Usage:
    uv run python -m scripts.seed_run_summary

Expects each run in checkpoints/<preset>-s<seed>/metrics.jsonl, as downloaded
with `hf download sumitdotml/moe-emergence --include "*/metrics.jsonl"
--local-dir checkpoints`.
"""

import json
from pathlib import Path
from statistics import mean, stdev

PRESETS = ["dense", "moe-main", "moe-token-split"]
SEEDS = [42, 123, 456]
EVAL_STEP = 9800
METRICS = [
    "eval/lm_loss",
    "eval/loss",
    "eval/loss_code",
    "eval/loss_math",
    "eval/loss_prose",
]
PAIRS = [
    ("moe-main", "dense"),
    ("moe-main", "moe-token-split"),
    ("moe-token-split", "dense"),
]
# smallest mean gap, as a fraction of the second model's loss, that counts as ahead
MIN_GAP = {"eval/lm_loss": 0.005, "eval/loss_math": 0.02}


def eval_row(preset: str, seed: int) -> dict[str, float] | None:
    r"""Returns the eval metrics of one run at :data:`EVAL_STEP`.

    Args:
        preset (str): preset name of the run
        seed (int): training seed of the run

    Returns:
        dict[str, float] | None: the logged eval row, or ``None`` if the run
        is not downloaded or has not reached that step
    """
    path = Path("checkpoints") / f"{preset}-s{seed}" / "metrics.jsonl"
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["step"] == EVAL_STEP and "eval/lm_loss" in row:
            return row
    return None


def verdict(
    first: str, second: str, diffs: list[float], second_mean: float, min_gap: float
) -> str:
    r"""Applies the 3 conditions of the rule to one comparison.

    Args:
        first (str): model whose loss comes first in each difference
        second (str): model whose loss is subtracted
        diffs (list[float]): ``first`` minus ``second``, one value per seed
        second_mean (float): mean loss of ``second`` over the seeds
        min_gap (float): smallest mean gap that counts, as a fraction

    Returns:
        str: which model is ahead, or the conditions that failed
    """
    if len(diffs) < len(SEEDS):
        return f"needs all {len(SEEDS)} seeds"
    failed = []
    if not (all(d < 0 for d in diffs) or all(d > 0 for d in diffs)):
        failed.append("sign differs between seeds")
    if abs(mean(diffs)) / second_mean < min_gap:
        failed.append(f"mean gap under {min_gap:.1%}")
    if abs(mean(diffs)) < 2 * stdev(diffs):
        failed.append("mean gap under 2 standard deviations")
    if failed:
        return "no winner (" + ", ".join(failed) + ")"
    return f"{first if mean(diffs) < 0 else second} is ahead"


def main() -> None:
    runs = [(p, s) for p in PRESETS for s in SEEDS]
    rows = {(p, s): row for p, s in runs if (row := eval_row(p, s))}

    print(f"Eval at step {EVAL_STEP}")
    print(f"{'run':<24}" + "".join(f"{m.removeprefix('eval/'):<12}" for m in METRICS))
    for preset, seed in runs:
        row = rows.get((preset, seed))
        cells = "".join(f"{row[m]:<12.4f}" for m in METRICS) if row else "missing"
        print(f"{f'{preset}-s{seed}':<24}{cells}")

    for metric, min_gap in MIN_GAP.items():
        print(f"\nDifferences on {metric}")
        for first, second in PAIRS:
            seeds = [s for s in SEEDS if (first, s) in rows and (second, s) in rows]
            if not seeds:
                continue
            diffs = [rows[first, s][metric] - rows[second, s][metric] for s in seeds]
            second_mean = mean(rows[second, s][metric] for s in seeds)
            per_seed = ", ".join(f"s{s} {d:+.4f}" for s, d in zip(seeds, diffs))
            spread = f", sd {stdev(diffs):.4f}" if len(diffs) > 1 else ""
            print(f"{first} minus {second}: {per_seed}")
            print(
                f"  mean {mean(diffs):+.4f} ({mean(diffs) / second_mean:+.2%}){spread}"
            )
            print(f"  {verdict(first, second, diffs, second_mean, min_gap)}")


if __name__ == "__main__":
    main()
