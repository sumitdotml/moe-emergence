# Decision: Seed Runs With a Fixed Token-Split Control, and the Rule for Reading Them

**Date:** 2026-12-26
**Status:** Accepted
**Context Commit:** `21b1702`

---

## Context

[run-008](../experiments/run-008-dense-10k.md) put the dense baseline on the same 10,000-step schedule as the MoE. The MoE's lead on eval loss dropped from 3.6% to 0.5% (1.0% on LM loss alone). That is 1 seed, and the MoE has 257M parameters against 124M.

Four checks on the saved models, with no training, narrowed down what the MoE did.

- `scripts/step0_routing_check.py`. An untrained router separates code, math and prose as much as the trained router, or more.
- `scripts/random_routing_check.py`. Sending every token to a random expert raises math loss by 14.4% and code loss by 2.3%, and leaves prose unchanged.
- Sending every token to one expert is as bad as random routing for each of the 8 experts.
- On the quarter of math eval problems that overlap least with training text, the MoE is 0.5% ahead of dense. On the other 3 quarters it is 4.8% to 6.5% ahead.

Two questions are left that only training runs can answer.

1. Is the MoE's lead over dense larger than the change from one seed to the next?
2. Does a learned router beat a split that learns nothing, with the same experts and nearly the same parameter count?

---

## Options Considered

| Run | Verdict | Reason |
| --- | --- | --- |
| Dense and learned-router MoE on 3 seeds | Run | Answers question 1 |
| MoE with a fixed split by token ID on 3 seeds | Run | Answers question 2. 256,667,904 parameters against 256,692,480, top-1, balanced, nothing learned in the router and no gradient through it |
| More seeds for top-2 | Skip | Top-2 was 0.14% (0.003 nats) ahead of top-1 on 1 seed. That needs far more than 3 seeds to separate from noise, and top-2 also runs 2 experts per token |
| A random expert on every training step | Skip | Every expert sees the same mix of tokens, so they drift toward the same weights. It is close to the dense model and cannot tell routing from parameters |
| A router frozen at its starting weights | Skip | An untrained router is unbalanced, and with the straight-through estimator gradients still pass through it into the earlier layers |
| MoE in all 12 layers | Skip | 521M parameters against 124M. It widens the parameter gap |
| A dense model with 257M parameters | Skip | The extra weights have no pretrained start, so it is no longer a fine-tuned GPT-2 |
| More seeds without load balancing | Skip | The collapse by step 500 is far larger than any seed effect seen so far. It stays a 1-seed result |

---

## Decision

Nine runs of 10,000 steps on an L40S. Three presets (`dense`, `moe-main`, `moe-token-split`) on seeds 42, 123 and 456, all with `--data-seed 42`.

```bash
uv run modal run --detach scripts/modal_train.py --preset <preset> --seed <seed>
```

Seed 42 runs first for all 3 presets. Seeds 123 and 456 follow unless a run crashes, gives NaN, fails `scripts/check_eval_set.py`, or `dense` or `moe-main` on seed 42 lands more than 0.02 nats away from run-008 (2.0906) or run-005 (2.0687 LM loss). The size of the gaps on seed 42 does not decide whether the other seeds run.

**The fixed split.** `balanced_token_split` assigns each token ID to 1 of 8 experts for good. It counts tokens in the training set only, places them from most to least common, and gives every expert 12.5% of the training tokens. Each of the 4 MoE layers gets its own split, drawn from a generator seeded with `--seed`. The single-space token is 10.42% of training tokens, so in each layer one expert holds mostly that token.

The fixed split is not neutral about domains. The space token is 30.4% of code eval tokens and 0.0% of math and prose eval tokens, so its expert takes 31% to 34% of code tokens in every layer. Measured the same way as in `scripts/step0_routing_check.py`, the fixed split carries 0.13 to 0.19 bits of domain information across the 4 layers and the 3 seeds. The trained `moe-main` router carries 0.03 to 0.07.

**What changed since the February runs.** `--data-seed` now fixes the train and eval split apart from `--seed`, and the train loader has its own generator seeded with `--seed`. In February one seed did both jobs, and the dense and MoE runs on seed 42 saw different batch orders. Seed 42 is rerun for that reason, and the new numbers will not match run-004, run-005 and run-008 to the last digit.

### The rule, fixed before launch

- **Primary metric.** `eval/lm_loss` at step 9,800. `eval/loss` is not used to pick a winner, since it includes the balancing terms for `moe-main` only.
- **Also reported.** `eval/loss` and the code, math and prose losses at step 9,800, for every run.
- **Paired differences.** For each seed, `moe-main` minus `dense`, `moe-main` minus `moe-token-split`, and `moe-token-split` minus `dense`.
- **What a seed pairs.** Two presets on one seed see the same batches in the same order. Their expert starting noise and dropout differ, since building a learned router draws random numbers that the other presets do not. So the pairing is on batch order only.

One model is ahead of another on LM loss only if all 3 of these hold.

1. It is lower on all 3 seeds.
2. The mean difference is at least 0.5% (about 0.010 nats).
3. The mean difference is at least twice the standard deviation of the 3 differences (sample standard deviation).

For math alone the bar in point 2 is 2.0% (about 0.036 nats).

If any of the 3 fails, there is no winner for that comparison. The report then gives every seed's score, the 3 differences, their mean and their spread, and says that 3 seeds cannot separate the 2 models.

---

## Consequences

- **Positive:**
  - The 0.5% lead gets a noise estimate.
  - Learned routing is tested against a split that learns nothing, at the same size.
  - The rule was written before the numbers existed.

- **Negative:**
  - About $15 to $18 of GPU time.
  - 3 seeds is a small sample. A real difference under 0.5% will be reported as no winner.

- **Risks:**
  - The fixed split puts the space token almost alone on one expert per layer. If `moe-token-split` trails `moe-main` by a small margin, that is one possible cause and the report has to say so.
  - Gradient clipping uses the norm over all parameters. In `moe-main` that includes the router's gradients, so when clipping fires the expert updates are scaled slightly differently from `moe-token-split`.
  - For `moe-token-split` the logs show a z-loss of 4.32 (ln 8 squared) and a balance loss near 1.0. Both have a weight of 0 and do not affect training.
  - A fixed split by token ID ignores context, and the learned router does not. A win for `moe-main` would show that its routing beats this one fixed split, not every fixed split.

---

## References

- [run-005](../experiments/run-005-moe-main.md), [run-008](../experiments/run-008-dense-10k.md)
- Roller et al., 2021, "Hash Layers For Large Sparse Models" (the idea of a fixed split by token ID)
