# Experiment: Dense Baseline on the 10,000-Step Schedule

**Run ID:** run-008
**Date:** 2026-12-26
**Status:** Completed
**Type:** Training (control)
**Phase:** 4
**Commit:** `b9972ac`
**Command:**
```bash
uv run modal run --detach scripts/modal_dense_10k.py
```
**Script:** `scripts/modal_dense_10k.py` at `27126c3`, later generalised into `scripts/modal_train.py`

The launcher runs this inside the container:

```bash
python -m moe_emergence.train --preset dense --device cuda --wandb-offline \
  --output-dir /tmp/ckpt --max-steps 10000 --run-name dense-10k
```

---

## Objective

I wanted to check whether the MoE's lead over the dense baseline holds when both
get the same schedule. The MoE main run (run-005) trained for 10,000 steps. The
dense baseline (run-004) trained for 5,000, and its cosine learning rate reached
0 at step 5,000. So this run trains the dense baseline again with
`--max-steps 10000` and changes nothing else.

---

## Configuration

### Model
```yaml
base_model: gpt2
mode: dense
```

### Training
```yaml
preset: dense
max_steps: 10000   # preset default is 5000
seed: 42
batch_size: 2
grad_accum_steps: 4
effective_batch: 8
block_size: 512
learning_rate: 5e-5
weight_decay: 0.01
warmup_fraction: 0.1
eval_every: 200
save_every: 500
balance_tokens: true
```

`--max-steps 10000` also stretches the warm-up to 1,000 steps, which is the same
as the MoE main run.

### Data
```yaml
code_size_mb: 10
math_size_mb: 10
prose_size_mb: 10
block_size: 512
```

Before training, `scripts/check_eval_set.py` rebuilt the eval split and compared
it with the saved manifests in `.cache/eval_manifests/`. All 3 domains matched
(code 134 texts, math 1,377, prose 291).

---

## Environment

- **Hardware:** 1x L40S 48GB (Modal)
- **Python:** 3.12
- **PyTorch:** 2.10.0
- **Transformers:** 5.0.0
- **CUDA:** not recorded
- **Install:** `uv sync --frozen --no-dev` from the repo's `uv.lock`

The image copies `moe_emergence/` from the working tree. `train.py` and the rest
of that package were unmodified at `b9972ac`. The working tree had 2 untracked
scripts (the launcher and the eval check) and `modal` added to the dev
dependencies, which the image does not install.

---

## Results

### Loss Progression

| Eval Step | eval/loss | perplexity | loss_code | loss_math | loss_prose |
|---|---|---|---|---|---|
| 200 | 2.6142 | 13.6569 | 1.8730 | 3.0125 | 3.5281 |
| 1000 | 2.3365 | 10.3454 | 1.6766 | 2.4222 | 3.4941 |
| 3000 | 2.1762 | 8.8131 | 1.5708 | 2.0570 | 3.4913 |
| 5000 | 2.1243 | 8.3671 | 1.5420 | 1.9125 | 3.5135 |
| 7000 | 2.0984 | 8.1531 | 1.5287 | 1.8433 | 3.5188 |
| 9000 | 2.0909 | 8.0921 | 1.5246 | 1.8215 | 3.5231 |
| 9800 (final eval) | 2.0906 | 8.0895 | 1.5242 | 1.8209 | 3.5232 |

### Final Metrics

| Metric | Value |
|---|---|
| eval/loss | **2.0906** |
| eval/perplexity | **8.0895** |
| eval/loss_code | 1.5242 |
| eval/ppl_code | 4.5916 |
| eval/loss_math | 1.8209 |
| eval/ppl_math | 6.1772 |
| eval/loss_prose | 3.5232 |
| eval/ppl_prose | 33.8934 |
| Best eval/loss | 2.0905 at step 9,600 |
| Throughput | ~24,000 tok/s |

### Against the MoE main run (run-005), both at step 9,800

| Loss | MoE | Dense, 5,000 steps (run-004) | Dense, 10,000 steps (this run) | MoE lead before | MoE lead now |
|---|---|---|---|---|---|
| eval/loss | 2.0798 | 2.1567 | 2.0906 | 3.56% | 0.51% |
| eval/lm_loss | 2.0687 | 2.1567 | 2.0906 | 4.08% | 1.05% |
| loss_math | 1.7403 | 2.0234 | 1.8209 | 14.0% | 4.42% |
| loss_code | 1.5207 | 1.5538 | 1.5242 | 2.1% | 0.23% |
| loss_prose | 3.5413 | 3.4848 | 3.5232 | -1.6% | -0.51% |

The run-004 column is its last eval, at step 4,800. A negative lead means the
MoE is worse.

### Key Observations

1. The dense baseline kept improving well past step 5,000. Eval loss went from
   2.1243 at step 5,000 to 2.0906 at step 9,800.
2. So the plateau I saw in run-004 was mostly the schedule. Its learning rate
   was heading to 0, and that is why the loss went flat.
3. With the same schedule, the MoE's lead on total eval loss drops from 3.56% to
   0.51%. Most of what is left is math (4.42%).
4. Prose got slightly worse with longer training (3.4848 to 3.5232), the same
   direction as in the MoE runs.
5. The curve is flat from step 8,000 onward (2.0912 to 2.0906), which is where
   this schedule's learning rate winds down.

---

## Anomalies / Issues

- The first launch sat for about 15 minutes with no container. The launcher
  printed the commit with `git log`, which opened a pager in my terminal and
  blocked the remote call. Pressing `q` let it continue. The launcher now uses
  `git rev-parse --short HEAD`.
- W&B ran offline because the image has no API key, so there is no W&B link.
  `metrics.jsonl` holds every logged value.
- An agent ran the same thing earlier the same day on another L40S. The 2 runs
  agree at all 49 evals, with the largest gap in eval/loss at 0.00004.

---

## Cost

- **Duration:** ~35 minutes of training
- **GPU-hours:** ~0.6
- **Estimated $:** $1.23 (Modal billing for the app)

---

## Conclusion

The 3.6% headline compared an MoE at 10,000 steps with a dense baseline at
5,000. On the same schedule the lead is 0.51% on total eval loss and 1.05% on
language loss alone. The MoE is still ahead, mostly on math.

2 things this run does not settle. It is 1 seed per model, so a lead of 0.5% to
1% could be noise. And the MoE still has more parameters in total, since it
carries 8 expert MLPs in each of 4 layers where the dense model has 1.

Next: update the report and README numbers to use this run as the baseline.

---

## Artifacts

- Run folder: `checkpoints/dense-10k/` (downloaded from the Modal volume
  `moe-emergence-dense-10k`). The final model, config and metrics are also on
  [HuggingFace](https://huggingface.co/sumitdotml/moe-emergence) under `dense-10k/`
- Final model: `checkpoints/dense-10k/final-model.safetensors`
- Metrics: `checkpoints/dense-10k/metrics.jsonl`
- Resume checkpoints (`ckpt-step-*.pt`) were not saved to the volume
- W&B: none (offline)
