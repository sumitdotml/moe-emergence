# Experiment: 3 Seeds of Dense, Learned Router and Fixed Token Split

**Run ID:** run-009
**Date:** 2026-12-26
**Status:** Completed
**Type:** Training (9 runs)
**Phase:** 4
**Commit:** `c70c507` for seed 42, `5614142` for seeds 123 and 456
**Command:**
```bash
uv run modal run --detach scripts/modal_train.py --preset <preset> --seed <seed>
```
**Script:** `scripts/modal_train.py`, read with `scripts/seed_run_summary.py`

The only change between the 2 commits is the added `scripts/seed_run_summary.py`.
Nothing under `moe_emergence/` differs.

---

## Objective

Two questions from decision 014.

1. Is the MoE's lead over dense larger than the change from one seed to the next?
2. Does a learned router beat a split that learns nothing, with the same experts
   and nearly the same parameter count?

---

## Configuration

3 presets on seeds 42, 123 and 456, all for 10,000 steps.

```yaml
presets:
  dense:            124,439,808 parameters
  moe-main:         256,692,480 parameters, learned router, top-1, lb_coef 0.01, z_coef 0.001, noise_std 0.1
  moe-token-split:  256,667,904 parameters, fixed balanced split by token ID, no router parameters
max_steps: 10000
batch_size: 2
grad_accum_steps: 4
block_size: 512
learning_rate: 5e-5
eval_every: 200
data_seed: 42      # same train and eval split in all 9 runs
```

Everything else is as in [run-008](run-008-dense-10k.md).

### What a seed changes here

`--seed` sets the batch order, dropout, the router's starting weights and noise
(`moe-main`), which tokens go to which expert (`moe-token-split`, a new split per
seed and per layer), and the small perturbation added to each expert's copy of the
GPT-2 MLP (1e-3 of the parameter's standard deviation). It does not change the data
split, which `--data-seed` fixes at 42, or the pretrained GPT-2 weights that the
backbone and the experts start from.

This is a change from run-004 to run-008. In those runs `--seed` also re-split the
data, and dense and MoE drew different batch orders on the same seed. Now the 3
presets see the same batches on the same seed.

The 9 full runs did not check the eval split themselves. The launcher runs
`scripts/check_eval_set.py` only in its smoke mode. What supports the split being
the same as in run-008:

- 2 smoke launches on the same image and data seed, just before the runs, matched
  the saved manifests for all 3 domains.
- `dense` and `moe-main` on seed 42 land within 0.0008 nats of run-008 (2.0906)
  and run-005 (2.0687), which used the checked split.
- All 9 configs record `data_seed: 42`.
- For seed 42, the 3 final models evaluated on the laptop's math eval blocks,
  built from the manifest-checked split, give 1.8209, 1.7417 and 1.6766. Those
  are the logged math losses to 4 decimals.

---

## Environment

- **Hardware:** 1x L40S 48GB per run (Modal)
- **Install:** `uv sync --frozen --no-dev` from the repo's `uv.lock`, as in run-008

---

## Results

### Eval at step 9,800

| Run | eval/lm_loss | eval/loss | loss_code | loss_math | loss_prose |
|---|---|---|---|---|---|
| dense, seed 42 | 2.0898 | 2.0898 | 1.5223 | 1.8209 | 3.5236 |
| dense, seed 123 | 2.0901 | 2.0901 | 1.5227 | 1.8215 | 3.5234 |
| dense, seed 456 | 2.0902 | 2.0902 | 1.5224 | 1.8212 | 3.5247 |
| moe-main, seed 42 | 2.0695 | 2.0806 | 1.5204 | 1.7417 | 3.5434 |
| moe-main, seed 123 | 2.0701 | 2.0812 | 1.5211 | 1.7420 | 3.5440 |
| moe-main, seed 456 | 2.0700 | 2.0810 | 1.5212 | 1.7421 | 3.5433 |
| moe-token-split, seed 42 | 2.0565 | 2.0565 | 1.5207 | 1.6766 | 3.5720 |
| moe-token-split, seed 123 | 2.0561 | 2.0561 | 1.5199 | 1.6763 | 3.5718 |
| moe-token-split, seed 456 | 2.0560 | 2.0560 | 1.5199 | 1.6765 | 3.5714 |

`eval/loss` for `moe-main` includes its load-balancing and z-loss terms, so the
comparison uses `eval/lm_loss`.

### Differences on eval/lm_loss, per seed

| Pair | Seed 42 | Seed 123 | Seed 456 | Mean | SD |
|---|---|---|---|---|---|
| moe-main minus dense | -0.0202 | -0.0200 | -0.0202 | -0.0202 (-0.96%) | 0.0001 |
| moe-main minus moe-token-split | +0.0130 | +0.0140 | +0.0139 | +0.0136 (+0.66%) | 0.0006 |
| moe-token-split minus dense | -0.0332 | -0.0340 | -0.0341 | -0.0338 (-1.62%) | 0.0005 |

### Differences on eval/loss_math, per seed

| Pair | Seed 42 | Seed 123 | Seed 456 | Mean | SD |
|---|---|---|---|---|---|
| moe-main minus dense | -0.0792 | -0.0795 | -0.0791 | -0.0792 (-4.35%) | 0.0002 |
| moe-main minus moe-token-split | +0.0651 | +0.0657 | +0.0656 | +0.0655 (+3.91%) | 0.0003 |
| moe-token-split minus dense | -0.1443 | -0.1452 | -0.1446 | -0.1447 (-7.95%) | 0.0004 |

A negative number means the first model of the pair has the lower loss. Each
percentage is the mean gap divided by the second model's mean loss.

### Reading them with the rule from decision 014

A model is ahead only if it is lower on all 3 seeds, the mean gap is at least 0.5%
(2.0% for math), and the mean gap is at least 2 times the SD of the per-seed gaps.
All 3 conditions hold for all 3 pairs, on both metrics.

1. The learned-router MoE is ahead of dense, by 0.96% on LM loss and 4.35% on math.
2. The fixed token split is ahead of the learned router. The learned router's
   loss is 0.66% higher on LM loss and 3.91% higher on math. Put the other way,
   the split's math loss is 3.76% lower than the learned router's.
3. The fixed token split is ahead of dense, by 1.62% on LM loss and 7.95% on math.

### Key Observations

1. The lead over dense is real and small. At 0.0202 nats it is about 50 times the
   largest gap between 2 dense seeds (0.0004), and almost all of it is math.
2. A split that learns nothing beats the learned router on all 3 seeds. So
   learned routing is not needed for this lead over dense, and it does not beat
   a fixed split here.
3. Code is the same for all 3 presets, within 0.003 nats.
4. Prose is worse for both MoE presets than for dense, by 0.020 nats (0.56%) for
   the learned router and 0.048 nats (1.36%) for the fixed split. The model with
   the best math has the worst prose.
5. The 3 seeds of each preset agree to 0.0006 nats on eval at step 9,800. Their
   training losses on single batches differ by up to 1.4 nats (step 5,000), so
   the seeds did train on different batch orders.

---

## What these runs do not show

- Why the fixed split is ahead. The runs compare outcomes and do not test a cause.
  The 2 MoE presets also differ in more than whether routing is learned. The
  fixed split has no load-balancing loss, no z-loss and no router noise, and its
  routes never change during training.
- Whether the MoE presets are ahead of dense because of routing or because they
  have 2.06 times the parameters. There is no dense model of the same size here.
- How much the numbers move on a different eval sample. All 9 runs share one eval
  set, so the SD covers training noise only.
- The 3 seeds do not vary the pretrained GPT-2 weights. The experts differ
  between seeds only by the 1e-3 perturbation.

---

## Anomalies / Issues

- The eval split was checked in the smoke launches and not in the 9 full runs,
  as described under Configuration. Checking in every run is a small change to
  `scripts/modal_train.py`.
- Training output is block-buffered on Modal, so the live log moves in jumps of
  about 750 steps. No run stalled.
- W&B ran offline, as in run-008. `metrics.jsonl` holds every logged value, and
  the offline W&B folder is saved on the volume.

---

## Cost

- **Duration:** under 40 minutes for a dense run and about 53 minutes for an MoE run
- **Estimated $:** $14.31 for the 9 runs, $14.37 with 2 smoke launches (Modal billing)

---

## Conclusion

On 3 seeds, the learned-router MoE is 0.96% ahead of dense on LM loss and 4.35%
ahead on math. A fixed split by token ID with no router is ahead of both, by
1.62% over dense and 0.66% over the learned router. The gain is in math, code is
unchanged, and prose is slightly worse for both MoE presets.

---

## Artifacts

- **Metrics:** `checkpoints/<preset>-s<seed>/metrics.jsonl`, `config.json` and `run_summary.json` (gitignored, on [HuggingFace](https://huggingface.co/sumitdotml/moe-emergence) under `<preset>-s<seed>/`)
- **Final models:** on HuggingFace under `<preset>-s<seed>/final-model.safetensors`, and on the Modal volume `moe-emergence-runs`
- **Summary:** `uv run python -m scripts.seed_run_summary`
