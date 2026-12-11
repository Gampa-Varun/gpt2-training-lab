# GPT-2 small optimization log

This project reproduces a GPT-2 small training run on FineWeb-Edu and uses a six-layer model to test schedule and architecture changes. At the original proxy learning rate, the best architecture run lowered validation loss from **5.583 to 4.875**. A later run with a higher input-embedding learning rate reached **4.490** in the same 238-step budget.

## Code and training

- [train_gpt.py](train_gpt.py) runs the current six-layer proxy and resets the loss and text logs in its configured run directory at startup.
- [model.py](model.py) defines the reference model with learned absolute position embeddings, LayerNorm, and GELU. [model_rope.py](model_rope.py) defines the modified model and its checkpoint loader.
- [prepare_data.py](prepare_data.py) prepares the FineWeb-Edu shards and HellaSwag data. [plot_losses.py](plot_losses.py) plots the logged losses by token count, step, or epoch.
- [hellaswag.py](hellaswag.py) loads reference checkpoints through `model.py`. Modified checkpoints need the loader in `model_rope.py`. The HellaSwag results below are from the reference run.

## 1. Full-data reference run

| Setting | Value |
| --- | --- |
| Model | GPT-2 124M, 12 layers, 12 heads, width 768, context 1,024, vocabulary padded to 50,304 |
| Data | FineWeb-Edu, approximately 10B training tokens in one epoch (18,790 steps × 524,288 tokens) |
| Optimizer | AdamW with betas 0.9 and 0.95, weight decay 0.1, peak LR `1.8e-3` (3× Karpathy's), 715 warmup steps, cosine decay to 0.1× peak LR |
| Data order | Shards and windows shuffled each epoch |
| HellaSwag | **0.2940 accuracy**, **0.3139 length-normalized accuracy**, completion scoring on 10,042 examples |

The normalized score was above the GPT-2 124M comparison point of approximately 0.2945, using the same nominal 10B-token budget as Karpathy's reproduction. The experiment notes list GPT-3 124M at 0.337. These reference figures are comparison points from the notes. The local run scores are recorded in `log/hellaswag.csv`.

## 2. Systems baseline on RTX 5090

| Metric | Estimate |
| --- | --- |
| Steady 12-layer throughput | ~190k tokens/s, with no observed throttling |
| FLOPs per token | ~857M using `6N + 12 × L × T × d` |
| Achieved compute | ~162 TFLOPS |
| Measured BF16 matmul ceiling | ~205 TFLOPS in an 8192³ benchmark |
| Model FLOPs utilization (MFU) | ~76% of reported spec peak and ~79% of the measured matmul ceiling |

The numbers suggested limited BF16 compute headroom for this setup, so the next experiments focused on loss per training token. FP8 remains a possible way to raise the compute ceiling.

For the next matmul benchmark, run warmup iterations, time a block of iterations with synchronization at the boundaries, and report total FLOPs divided by total time. The original used no warmup, synchronized each iteration, and averaged per-iteration rates, which can bias the rate upward.

## 3. Six-layer experiment setup

| Setting | Value |
| --- | --- |
| Model | Six layers, otherwise the same model dimensions as the reference |
| Budget | 125M-token cap, 238 optimizer steps at 524,288 tokens per step |
| Schedule | Linear warmup followed by cosine decay to 0.1× peak LR |
| Validation | Same 100 batches each time (~3.3M tokens) |
| Seed | 42 for model initialization and data order |
| Noise floor | Unmeasured. Informal working estimate of ~0.01–0.02 validation loss based on how closely the LayerNorm and RMSNorm curves tracked. Seed repeats are needed to estimate run-to-run variation. |

## 4. Schedule experiments

### Warmup at peak LR `1.8e-3`

| Warmup steps | Final validation loss | Observation |
| --- | ---: | --- |
| 25 | ~6.025 | Spike at step 15, with gradient norm ~7.6 and LR ~`1.15e-3` |
| 40 | 5.849 | Loss spiked from 7.09 to 7.47 at step 33, with LR ~`1.53e-3` |
| 50 | **5.750** | Small bumps only |

Spikes appeared as LR passed roughly `1.1e-3` to `1.5e-3` early in training. Longer warmup delayed the spikes and reduced their size. The runs were close around step 50 and diverged later. Changing warmup also moved the start of cosine decay, so the experiment changed both the ramp and the mid-run LR. The 40-step figure comes from the experiment notes.

The `2 / (1 − β₂)` heuristic gives 40 steps here, while 50 worked better in this sweep. A 1–5% warmup would have been shorter than any of the runs tested, so the percentage alone would have been a poor guide for this proxy.

### Peak LR with 50 warmup steps

| Peak LR | Final validation loss | Log directory |
| --- | ---: | --- |
| `2.4e-3` | 5.818 | `log_test_run_4` |
| `1.8e-3` | 5.750 | `log_test_run_2` |
| `1.2e-3` | 5.615 | `log_test_run_5` |
| **`9e-4`** | **5.583** | `log_test_run_6` |
| `6e-4` | 5.730 | `log_test_run_7` |

I expected a higher LR to work better. The `9e-4` run was the smoothest and had the best validation loss at step 50 (6.830) as well as at the end. The `2.4e-3` run was ahead early in training loss and fell behind around step 100. The sweep brackets the best tested peak LR for this budget.

## 5. Cumulative architecture changes

Each row adds one change to the previous row in ablation order. Run 11 was recorded before run 12. All runs use six layers, a peak LR of `9e-4`, and 50 warmup steps.

| Change | Final validation loss | Δ vs. previous | Estimated step to match previous final loss | Median logged tokens/s | Log directory |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline with learned `wpe`, LayerNorm, GELU | 5.583 | — | — | ~302k | `log_test_run_6` |
| **RoPE** in place of learned `wpe` | **5.143** | −0.439 | ~140 (~1.7× fewer tokens) | ~291k | `log_test_run_8` |
| **RMSNorm** in place of LayerNorm | 5.158 | +0.014 | — | ~291k | `log_test_run_9` |
| **ReLU²** in place of GELU | **5.028** | −0.129 | ~192 (~1.24× fewer tokens) | ~294k | `log_test_run_10` |
| **QK normalization** | 5.024 | −0.004 | ~236 | ~294k | `log_test_run_12` |
| **Zero-initialized residual output projections**, with QK normalization | **4.875** | −0.149 | ~187 | ~289k | `log_test_run_11` |

Loss differences use the unrounded CSV values. Throughput is the median of logged training steps after excluding step 0 for startup and compilation overhead. The best-loss run was about 4.1% below the baseline in throughput. Steps to match a loss target are estimates between validation measurements.

- **RoPE.** The implementation builds sine and cosine tables in FP32, registers them as a buffer, and casts the slice used in attention to the query dtype. It rotates adjacent channel pairs in Q and K and interleaves the results with `stack` and `flatten`. The first version had a shape mismatch and mixed adjacent-pair and split-half layouts. The short budget may amplify the gain because the baseline has limited time to learn its absolute position embeddings.
- **RMSNorm.** The model uses `nn.RMSNorm` with `eps=1e-6` and a learned scale in both block norms and the final norm. The +0.014 change is inconclusive with one seed. I kept RMSNorm for simplicity and as a step toward trying QK normalization.
- **ReLU².** The MLP applies `nn.ReLU()` followed by `.square()` between its expansion and output projections. I expected a neutral result. The validation curve improved and the run showed no observed instability at `9e-4`.
- **QK normalization.** Separate `nn.RMSNorm` layers with `eps=1e-6` normalize queries and keys over each head's channels before RoPE. Each norm has a learned scale shared across heads, and values pass directly to attention. Run 12 added QK normalization to run 10 and finished within 0.004 validation loss of it at essentially the same throughput.
- **Zero initialization.** The nanoGPT-style experiment zeroed the weights and biases of both residual output projections (`attn.c_proj` and `mlp.c_proj`). Each block starts as an identity mapping because both residual branches initially contribute zero. Run 11 combined this with QK normalization and finished 0.149 below run 12. It started at a higher step-0 validation loss (15.318 vs. 10.990) and was ahead by the first scheduled evaluation at step 50.

The original RoPE, RMSNorm, and ReLU² stack matched the baseline's final loss around step 129. With QK normalization and zero initialization, run 11 matched it around **step 113 instead of 238**, using about **53% fewer training tokens** to reach that target. Its final validation loss was **0.707 lower** than the baseline's.

## 6. GPU memory with chunked linear cross-entropy

The six-layer model ran at **about 9.5 GB of reported GPU memory** with a microbatch of **32 sequences × 1,024 tokens** after switching to PyTorch 2.13's `F.linear_cross_entropy` with `nn.LinearCrossEntropyOptions()`. The options enable chunking across token rows.

The previous loss path materialized a `(32_768, 50_304)` logits tensor, about **3.07 GiB in BF16** by itself. The chunked path takes the final hidden states, `lm_head.weight`, and the targets directly and supports both tied and untied weights. Training and validation receive `(None, loss)`, and calls without targets still return logits for generation.

The 9.5 GB figure is an observed run measurement. Switching to chunked cross-entropy reduced median logged throughput from about **286k tokens/s in run 16** to **188k tokens/s in run 17**, excluding step 0. A warmed-up comparison of peak allocated VRAM and tokens/s with only the loss implementation changed is still open.

## 7. Tied vs. untied embedding and output weights

Run 16 shared one weight matrix between the input embedding and the output projection. Run 17 gave each its own trainable matrix. Both logs record 238 optimizer steps, a peak LR of `1.2e-3`, and 50 warmup steps.

| Run | Weights | Parameters | Val at step 50 | Val at step 100 | Val at step 150 | Final val |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Tied | 81.15M | 6.487 | 5.656 | 5.142 | 4.807 |
| 17 | Untied | 119.79M | 6.323 | 5.577 | 5.121 | 4.799 |

The untied run led at every logged evaluation. Its validation-loss lead shrank from **0.165 at step 50** to **0.009 at step 238**, despite adding **38.63M parameters**. The runs also started at different validation losses (15.318 tied and 10.979 untied), so the early curves reflect a different starting point.

## 8. Input embedding learning rate

Runs 18–20 used the untied model, a base peak LR of `1.5e-3`, 50 warmup steps, and 238 optimizer steps. Run 19 applied a **30× multiplier** to the input embedding (`transformer.wte.weight`), bringing its peak LR to `4.5e-2`. Run 20 used **60×**, for a peak embedding LR of `9e-2`. The output head and all other parameters kept the base schedule. The LR column in the logs reports the base LR.

| Run | Embedding LR multiplier | Val at step 50 | Val at step 100 | Val at step 150 | Val at step 200 | Final val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 1× | 6.299 | 5.568 | 5.066 | 4.824 | 4.740 |
| 19 | 30× | 6.258 | 5.290 | 4.964 | 4.738 | 4.656 |
| 20 | 60× | 5.850 | 5.138 | 4.791 | 4.571 | **4.490** |

Run 19 improved on run 18 by **0.085** at the end and had already reached run 18's final loss by step 200. Run 20 improved on run 19 by **0.166** at the end and had already reached run 19's final loss by step 200, using about **16% fewer training tokens** to reach that target. This is one run per setting. With the same AdamW weight-decay coefficient, the higher LR also increases the embedding's per-step weight-decay shrinkage.

## 9. Lessons

1. Cross-check estimated utilization against a hardware benchmark, and keep the benchmark methodology with the numbers.
2. Read the training curves and gradient norms alongside final validation loss. The early spikes made the warmup behavior visible.
3. Change one variable at a time where possible. Use a grid when schedule parameters interact, as warmup and cosine decay did here.
4. Extend the sweep when the best setting sits at the edge. Tune the most sensitive parameter, peak LR in this sweep, early.
5. Recheck proxy winners at a larger budget. Warmup and positional encoding can have an outsized effect early in training.
6. Measure architecture choices directly. SwiGLU's popularity leaves open how it compares with ReLU² in this setup.
7. Log small or inconclusive results alongside the wins.

## 10. Open items

- [ ] Record RoPE unit tests for relative-position shift invariance of QK dot products, preservation of vector norm and shape, and unchanged vectors at position zero.
- [ ] Repeat proxy runs across seeds to estimate validation-loss variation.
- [ ] Confirm architecture gains at a larger training budget.
- [ ] Repeat the matmul benchmark with warmup and aggregate timing before revisiting FP8.
