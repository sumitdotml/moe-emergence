# Experiment: Controls on the Saved Models

**Run ID:** run-010
**Date:** 2026-12-26
**Status:** Completed
**Type:** Evaluation (no training)
**Phase:** 6
**Commit:** `bdc1380` to `6d19db0` for the scripts
**Script:** the 6 scripts in the table below

---

## Objective

The report rewrite cites checks that ask what `moe-main` would look like if some
part of it had not been learned. They first ran as one-off scripts outside the
repo. These scripts reproduce them from the saved checkpoints, with nothing
trained.

---

## How to run

Every script takes the folder of runs as `--checkpoints`. The models are read in
place, and only `final-model.safetensors` and its `.json` sidecar are needed.

Every script builds its eval texts with `load_domain_split` in
`moe_emergence/analysis.py`, which stops if they differ from the manifests in
`.cache/eval_manifests/`. Code and prose are streamed from Hugging Face on every
run, so those scripts need a network connection.

| Control | Command | Runtime on a MacBook (MPS) | Where its numbers appear |
|---|---|---|---|
| Untrained routers on the same eval tokens | `uv run python -m scripts.step0_routing_check --checkpoints checkpoints` | 5 min 17 s | Report rewrite table 6.1 |
| Random expert for every token | `uv run python -m scripts.random_routing_check --checkpoints checkpoints` | 5 min 35 s | Table 6.2 |
| One expert for every token, in all 4 layers and one layer at a time | `uv run python -m scripts.forced_expert_check --checkpoints checkpoints` | 50 min 26 s | Table 6.3, and the one-layer check under "Where the agreed conclusion goes further than the numbers" |
| The same random gates on the trained model and on GPT-2 with untrained MoE layers | `uv run python -m scripts.random_gate_check --checkpoints checkpoints` | 13 min 54 s | Tables 6.4 and 6.5 |
| Math loss by overlap with the training text | `uv run python -m scripts.math_overlap_check --checkpoints checkpoints` | 55 s | Table 6.6 |
| The same for the 3 seed-42 runs | `uv run python -m scripts.math_overlap_check --checkpoints checkpoints --runs dense-s42 moe-main-s42 moe-token-split-s42` | 1 min 25 s | Not in the rewrite yet |
| Distance of each expert from the pretrained MLP | `uv run python -m scripts.expert_weight_check --checkpoints checkpoints` | 7 s | Optional table 6.7 |

The runtimes come from 1 run each, one after another, on 2026-12-26. They
include streaming the code and prose data.

`step0_routing_check` and `random_gate_check` can also save the expert fractions
they compute as JSON, with `--save` and `--save-token-types`.
`scripts/draw_figures.py` draws the domain and token-type figures from those
files, so the figures never need the models.

---

## Results

Every number printed matched the one-off outputs saved on 2026-12-26 to the
last printed digit. The outputs are not copied here, since each script prints
its own table.

---

## Notes

1. At layer 8 a random gate and the untrained router with the same seed are the
   same weights, since both are the first draw after seeding. So the random
   baseline at layer 8 has 3 distinct draws, not 6.
2. The forced and random routing checks replace the router's expert choice
   only. Top-1 routing gives the chosen expert a weight of 1 in eval mode, so
   that is enough.
3. Math overlap uses Python's `hash` of each 10-word sequence, which changes
   between processes. Only the overlap within 1 run is compared, so the result
   does not change.
