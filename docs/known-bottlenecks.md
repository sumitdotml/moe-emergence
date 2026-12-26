# Known Bottlenecks

**Sequential Expert Dispatch**

The current implementation processes experts one at a time in a Python loop:

```python
for i, expert in enumerate(self.experts):
    token_idx, topk_idx = torch.where(topk_indices == i)
    results[token_idx] += weights[...] * expert(x_flat[token_idx])
```

This is fine for learning and small-scale experiments like mine (8 experts, ~4.7M params each), but doesn't parallelize expert computation. Production MoE systems use fused kernels (e.g., Triton, Megablocks) or grouped matrix multiplications to dispatch all experts in parallel.

**Memory: All Experts Loaded**

All expert weights live in GPU memory even though only top-k are active per token. For 8 experts with top-2 routing, 75% of expert parameters are "idle" at any given moment. Techniques like expert parallelism (spreading experts across GPUs) or expert offloading can help at scale, but add complexity.

At my scale (8 experts, ~4.7M params each), this isn't a real bottleneck & everything fits comfortably in GPU memory. Just adding this note to self that this becomes a genuine problem at 64+ experts or multi-billion parameter experts, where we'd need distributed solutions like DeepSpeed-MoE or Megablocks.

**Load Imbalance**

Even with auxiliary load balancing loss, real-world data distributions can still cause some experts to be busier than others. The aux loss encourages balance but doesn't guarantee it. Capacity factors and token dropping are used in some implementations to hard-cap expert load. For this project, I'll yolo it with just the aux loss & not overengineer it.
