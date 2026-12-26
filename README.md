# MoE Emergence

A small study of sparse MoE routing on GPT-2. I replaced the feed-forward blocks in layers 8 to 11 of pretrained GPT-2 small with top-1 MoE layers of 8 experts each and trained on code, math and prose (about 6.6M tokens).

- Report: [research.sumit.so/expert-emergence-in-moe](https://research.sumit.so/expert-emergence-in-moe)
- Models and metrics of every run: [HuggingFace](https://huggingface.co/sumitdotml/moe-emergence)
- Training curves for the original 4 runs: [W&B](https://wandb.ai/sumit-ml/moe-emergence)

## What I found

- I did not find signs of experts specializing by domain. Untrained routers already split the 3 domains about as much as the trained one.
- Across 3 training seeds of 10,000 steps each, the MoE's LM loss is 0.96% lower than dense (math 4.35% lower, prose 0.56% worse).
- A fixed split by token ID with no learned router beats both. It lands 1.62% below dense and 0.66% below the learned router.
- With load balancing and router noise both off, 1 expert took 73.6% of layer 9's tokens within 500 steps.

## Setup

```bash
uv sync
uv pip install -e .
```

## Usage

```bash
# generating with plain GPT-2, then with a trained run
uv run python moe_emergence/gpt2_inference.py --prompt "Once upon a time"
uv run python moe_emergence/gpt2_inference.py \
  --checkpoint checkpoints/moe-main/final-model \
  --prompt "def fibonacci(n):"

# training (presets are shakedown, dense, moe-main, moe-token-split, no-lb and top2)
uv run python -m moe_emergence.train --preset moe-main --run-name moe-main

# printing the 3-seed tables from the report
hf download sumitdotml/moe-emergence --include "*/metrics.jsonl" --include "*/config.json" --include "*/run_summary.json" --local-dir checkpoints
uv run python -m scripts.seed_run_summary
```

## Docs

- [Run notes](docs/experiments), one per experiment, with commands and numbers
- [Decisions](docs/decisions), including the rule for reading the seed runs
- [Checks on the trained model](docs/experiments/run-010-saved-model-controls.md), with the command for each table in the report
- [Known bottlenecks](docs/known-bottlenecks.md) of this implementation

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

For third-party software, datasets, and academic references, see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
