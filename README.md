# GPT-2 Training Lab

I reproduced GPT-2 small from scratch on one RTX 5090, then tested which changes held up over **9.85B training tokens**. The best modified run, using RoPE and Muon, reached **2.9332 validation loss vs. 2.9954** for my GPT-2 baseline. The experiment log includes the runs that started ahead and fell behind.

## Quick start

### 1. Set up the environment

From the repository root, use a Python environment with a CUDA build of PyTorch. The full runs used PyTorch `2.12.0+cu132`. The RoPE trainer uses `torch.optim.Muon`. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python -m pip install numpy datasets tiktoken tqdm
```

### 2. Prepare the training data

```bash
python prepare_data.py
```

The training corpus is FineWeb-Edu's `sample-10BT`, a sample of English web text filtered for educational quality. The script streams it from Hugging Face, tokenizes it with the GPT-2 tokenizer, inserts an end-of-text token before each document, and writes roughly **20 GB** of `uint16` NumPy shards under `edu_fineweb10B/`. The first shard is held out for validation. The full runs used 99 training shards. [FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

The same command downloads HellaSwag into `hellaswag/` for evaluation. If your training shards are already prepared, download only HellaSwag with `python prepare_data.py --skip_fineweb`.

### 3. Train a model

Run one of these commands. Both presets train for one epoch and save loss logs and checkpoints.

```bash
python train_gpt.py --model gpt2   # GPT-2 baseline, writes to log/
python train_gpt.py --model rope   # RoPE + Muon, writes to log_mod/
```

If the default directory already contains files, choose a fresh path with `--log-dir`, for example `python train_gpt.py --model rope --log-dir runs/rope-01`. In an interactive terminal, press Enter to pause after the current optimizer step, and Enter again to resume.

### 4. Generate text and evaluate

These commands use the latest checkpoint in each preset's default directory:

```bash
python generator.py --model gpt2
python generator.py --model rope
```

Pass a checkpoint path directly for a custom run directory. The generator uses the prompt defined in `generator.py`.

```bash
python generator.py runs/rope-01/model_018790.pt
python hellaswag.py log/model_018790.pt log_mod/model_018790.pt
```

Replace the checkpoint paths with those printed by your trainer. HellaSwag reports accuracy and length-normalized accuracy on the validation split and appends the results to `hellaswag.csv` beside each checkpoint.

## Experiment log

The six-layer proxy reached **4.1234** validation loss in 238 steps with AdamW and Muon. Experiment IDs are local to this README. When the same experiment appears in more than one comparison, it keeps its ID.

## 1. Full-data reference run (Exp 1)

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

| Experiment | Warmup steps | Final validation loss | Observation |
| --- | ---: | ---: | --- |
| Exp 2 | 25 | ~6.025 | Spike at step 15, with gradient norm ~7.6 and LR ~`1.15e-3` |
| Exp 3 | 40 | 5.849 | Loss spiked from 7.09 to 7.47 at step 33, with LR ~`1.53e-3` |
| Exp 4 | 50 | **5.750** | Small bumps only |

Spikes appeared as LR passed roughly `1.1e-3` to `1.5e-3` early in training. Longer warmup delayed the spikes and reduced their size. The runs were close around step 50 and diverged later. Changing warmup also moved the start of cosine decay, so the experiment changed both the ramp and the mid-run LR. The 40-step figure comes from the experiment notes.

The `2 / (1 − β₂)` heuristic gives 40 steps here, while 50 worked better in this sweep. A 1–5% warmup would have been shorter than any of the runs tested, so the percentage alone would have been a poor guide for this proxy.

### Peak LR with 50 warmup steps

| Peak LR | Final validation loss | Experiment |
| --- | ---: | --- |
| `2.4e-3` | 5.818 | Exp 5 |
| `1.8e-3` | 5.750 | Exp 4 |
| `1.2e-3` | 5.615 | Exp 6 |
| **`9e-4`** | **5.583** | Exp 7 |
| `6e-4` | 5.730 | Exp 8 |

I expected a higher LR to work better. The `9e-4` run was the smoothest and had the best validation loss at step 50 (6.830) as well as at the end. The `2.4e-3` run was ahead early in training loss and fell behind around step 100. The sweep brackets the best tested peak LR for this budget.

## 5. Cumulative architecture changes

Each row adds one change to the previous row in ablation order. All runs use six layers, a peak LR of `9e-4`, and 50 warmup steps.

| Change | Final validation loss | Δ vs. previous | Estimated step to match previous final loss | Median logged tokens/s | Experiment |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline with learned `wpe`, LayerNorm, GELU | 5.583 | — | — | ~302k | Exp 7 |
| **RoPE** in place of learned `wpe` | **5.143** | −0.439 | ~140 (~1.7× fewer tokens) | ~291k | Exp 9 |
| **RMSNorm** in place of LayerNorm | 5.158 | +0.014 | — | ~291k | Exp 10 |
| **ReLU²** in place of GELU | **5.028** | −0.129 | ~192 (~1.24× fewer tokens) | ~294k | Exp 11 |
| **QK normalization** | 5.024 | −0.004 | ~236 | ~294k | Exp 12 |
| **Zero-initialized residual output projections**, with QK normalization | **4.875** | −0.149 | ~187 | ~289k | Exp 13 |

Loss differences use the unrounded CSV values. Throughput is the median of logged training steps after excluding step 0 for startup and compilation overhead. The best-loss run was about 4.1% below the baseline in throughput. Steps to match a loss target are estimates between validation measurements.

- **RoPE.** The implementation builds sine and cosine tables in FP32, registers them as a buffer, and casts the slice used in attention to the query dtype. It rotates adjacent channel pairs in Q and K and interleaves the results with `stack` and `flatten`. The first version had a shape mismatch and mixed adjacent-pair and split-half layouts. The short budget may amplify the gain because the baseline has limited time to learn its absolute position embeddings.
- **RMSNorm.** The model uses `nn.RMSNorm` with `eps=1e-6` and a learned scale in both block norms and the final norm. The +0.014 change is inconclusive with one seed. I kept RMSNorm for simplicity and as a step toward trying QK normalization.
- **ReLU².** The MLP applies `nn.ReLU()` followed by `.square()` between its expansion and output projections. I expected a neutral result. The validation curve improved and the run showed no observed instability at `9e-4`.
- **QK normalization.** Separate `nn.RMSNorm` layers with `eps=1e-6` normalize queries and keys over each head's channels before RoPE. Each norm has a learned scale shared across heads, and values pass directly to attention. Exp 12 added QK normalization to Exp 11 and finished within 0.004 validation loss of it at essentially the same throughput.
- **Zero initialization.** The nanoGPT-style experiment zeroed the weights and biases of both residual output projections (`attn.c_proj` and `mlp.c_proj`). Each block starts as an identity mapping because both residual branches initially contribute zero. Exp 13 combined this with QK normalization and finished 0.149 below Exp 12. It started at a higher step-0 validation loss (15.318 vs. 10.990) and was ahead by the first scheduled evaluation at step 50.

The original RoPE, RMSNorm, and ReLU² stack matched the baseline's final loss around step 129. With QK normalization and zero initialization, Exp 13 matched it around **step 113 instead of 238**, using about **53% fewer training tokens** to reach that target. Its final validation loss was **0.707 lower** than the baseline's.

## 6. GPU memory with chunked linear cross-entropy

Reported GPU memory at a microbatch of **32 sequences × 1,024 tokens** was about **14 GB for six layers** and **21 GB for 12 layers** with standard, unchunked cross-entropy. The six-layer run with PyTorch 2.13's `F.linear_cross_entropy` and `nn.LinearCrossEntropyOptions()` used **about 9.5 GB**. The options enable chunking across token rows.

The previous loss path materialized a `(32_768, 50_304)` logits tensor, about **3.07 GiB in BF16** by itself. The chunked path takes the final hidden states, `lm_head.weight`, and the targets directly and supports both tied and untied weights. Training and validation receive `(None, loss)`, and calls without targets still return logits for generation.

The 9.5 GB figure is an observed run measurement. Switching to chunked cross-entropy reduced median logged throughput from about **286k tokens/s in Exp 14** to **188k tokens/s in Exp 15**, excluding step 0. A warmed-up comparison of peak allocated VRAM and tokens/s with only the loss implementation changed is still open.

## 7. Tied vs. untied embedding and output weights

Exp 14 shared one weight matrix between the input embedding and the output projection. Exp 15 gave each its own trainable matrix. Both logs record 238 optimizer steps, a peak LR of `1.2e-3`, and 50 warmup steps.

| Experiment | Weights | Parameters | Val at step 50 | Val at step 100 | Val at step 150 | Final val |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Exp 14 | Tied | 81.15M | 6.487 | 5.656 | 5.142 | 4.807 |
| Exp 15 | Untied | 119.79M | 6.323 | 5.577 | 5.121 | 4.799 |

The untied run led at every logged evaluation. Its validation-loss lead shrank from **0.165 at step 50** to **0.009 at step 238**, despite adding **38.63M parameters**. The runs also started at different validation losses (15.318 tied and 10.979 untied), so the early curves reflect a different starting point.

## 8. Input embedding learning rate

Experiments 16–18 used the untied model, a base peak LR of `1.5e-3`, 50 warmup steps, and 238 optimizer steps. Exp 17 applied a **30× multiplier** to the input embedding (`transformer.wte.weight`), bringing its peak LR to `4.5e-2`. Exp 18 used **60×**, for a peak embedding LR of `9e-2`. The output head and all other parameters kept the base schedule. The LR column in the logs reports the base LR.

| Experiment | Embedding LR multiplier | Val at step 50 | Val at step 100 | Val at step 150 | Val at step 200 | Final val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp 16 | 1× | 6.299 | 5.568 | 5.066 | 4.824 | 4.740 |
| Exp 17 | 30× | 6.258 | 5.290 | 4.964 | 4.738 | 4.656 |
| Exp 18 | 60× | 5.850 | 5.138 | 4.791 | 4.571 | **4.490** |

Exp 17 improved on Exp 16 by **0.085** at the end and had already reached Exp 16's final loss by step 200. Exp 18 improved on Exp 17 by **0.166** at the end and had already reached Exp 17's final loss by step 200, using about **16% fewer training tokens** to reach that target. This is one run per setting. With the same AdamW weight-decay coefficient, the higher LR also increases the embedding's per-step weight-decay shrinkage.

## 9. Muon on hidden matrices

Muon updates the attention and MLP weight matrices, including the packed QKV projection. AdamW updates the input embedding, output head, biases, and norm scales. Both optimizers follow the same 50-step warmup and cosine decay to 10% of their own peak LR. The AdamW base peak is `1.5e-3`.

| Experiment | Optimizer for hidden matrices | Muon peak LR | Val at step 150 | Final val | Median logged tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Exp 18 | AdamW | — | 4.791 | 4.490 | ~295k |
| Exp 19 | AdamW | — | 4.804 | 4.535 | ~300k |
| Exp 20 | Muon | `1e-3` | 5.505 | 5.308 | ~297k |
| Exp 21 | Muon | `2e-2` | **4.456** | **4.182** | ~294k |
| Exp 22 | Muon | `4e-2` | 4.488 | 4.202 | ~293k |

The first Muon run underperformed the AdamW runs. At a peak LR of `2e-2`, Exp 21 finished **0.308 below** the best AdamW run and had already beaten its final loss by step 150. Exp 22's higher peak LR finished slightly worse than Exp 21. Throughput is the median after excluding step 0.

These are single runs. Exp 18 used embedding weight decay of 0.1, while experiments 19, 20, 21, and 22 used zero embedding weight decay. Experiments 21 and 22 also used 0.1 AdamW weight decay on biases and norm scales, compared with zero in experiments 19 and 20. The saved Muon states use the default shape-dependent LR adjustment.

## 10. Final six-layer hyperparameters

Experiments 23–26 held the Muon peak LR at `2e-2` and used 50 warmup steps, followed by cosine decay to 10% of each optimizer's peak over the 238-step run.

| Experiment | AdamW base peak LR | Embedding LR multiplier | Val at step 50 | Val at step 150 | Final val |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exp 23 | `2e-3` | 30× | 5.5969 | 4.4357 | 4.1517 |
| Exp 24 | `2e-3` | 60× | 5.5563 | 4.4207 | 4.1421 |
| **Exp 25** | **`3e-3`** | **60×** | **5.5395** | **4.4060** | **4.1234** |
| Exp 26 | `4e-3` | 60× | 5.5594 | 4.4132 | 4.1266 |

Exp 25 beat Exp 26 at every evaluation after step 0, with a **0.0032** final validation-loss lead. This is a small single-run difference. The six-layer tuning phase ends with **Exp 25** as the selected configuration. Use an AdamW base peak of **`3e-3`**, a **60×** embedding multiplier (peak **`0.18`**), and a Muon peak of **`2e-2`** with its default shape-dependent adjustment. The checkpoint records zero embedding weight decay and 0.1 weight decay for the other AdamW groups and the Muon matrices.

## 11. Full-model training configuration

Exp 27 tested the 12-layer model on the 125M-token proxy and finished at **4.0312** validation loss with a Muon peak LR of `4e-2`. The selected full-data configuration uses a lower Muon peak of **`3e-2`** and applies the final RMSNorm once.

| Setting | Full-data configuration |
| --- | --- |
| Model | 12 layers, 12 heads, width 768, context 1,024, vocabulary 50,304, untied input and output weights |
| Data and batch | One epoch across 99 FineWeb-Edu training shards, about 18,790 optimizer steps at 524,288 tokens per step. Microbatch of 32 sequences with 16 accumulation steps. |
| AdamW | Base peak LR `3e-3`, betas `(0.9, 0.95)`, 10× input embedding LR multiplier (peak `0.03`), weight decay 0 on the embedding, biases, and norm scales, and 0.1 on the output head |
| Muon | Peak LR `3e-2` on hidden matrices, default shape-dependent LR adjustment, weight decay 0.01 |
| Embedding normalization | Parameter-free RMSNorm applied to the token embeddings before the first block |
| Schedule | 715 warmup steps, then cosine decay to 10% of each optimizer's peak LR |
| Validation and checkpoints | Validation every 250 steps on 100 batches, checkpoints roughly every quarter epoch and at the end |
| Output directory | `log_mod/` by default |

Exp 28 checked the single final RMSNorm on the same 125M-token proxy with 100 warmup steps. Validation loss was **4.9627 at step 100** and **4.4494 at step 150**, versus 4.9742 and 4.4720 for Exp 27. At step 200 it was 4.1175 versus 4.1422. Exp 28 also used the lower Muon peak LR, so this comparison reflects both changes.

Select the full-data preset with `python train_gpt.py --model rope` or `python train_gpt.py --model gpt2`. The GPT-2 preset defaults to `log/`. If the output directory already contains files, use `--log-dir` to write a new run without overwriting them.

Use `python generator.py --model rope` or `python generator.py --model gpt2` to load the latest checkpoint from the corresponding default directory. Both the generator and HellaSwag also accept explicit checkpoint paths. The loader supports the original GPT-2 checkpoints and the new RoPE checkpoints with model metadata.

### Transfer from the short proxy to full-data training

The hyperparameters selected on the 238-step proxy gave the modified model a strong early lead, but that lead reversed on the full-data schedule. Both runs processed 524,288 tokens per step.

| Step | Original GPT-2 (Exp 1) | Earlier RoPE (Exp 29) |
| ---: | ---: | ---: |
| 250 | 5.686 | **4.352** |
| 2,000 | 3.478 | **3.459** |
| 2,250 | **3.447** | 3.448 |
| 5,000 | **3.264** | 3.362 |
| 10,000 | **3.134** | 3.250 |

By step 10,000, the earlier RoPE run was **0.116 validation loss behind** at the same token budget. This run used a 60× embedding LR multiplier without embedding RMSNorm and was stopped early. The comparison shows that the short-horizon configuration lost its early advantage, while the architecture and optimizer differences leave the cause unresolved.

### Final validation loss and checkpoint norms

The completed RoPE run (Exp 30) in `log_mod/` reached **2.9332 validation loss** at step 18,790, compared with **2.9954** for the original GPT-2 in `log/` at the same token budget. The completed run used embedding RMSNorm and a 10× embedding LR multiplier, with Muon decay reduced to 0.01 and AdamW decay set to zero for biases and norm scales.

| Weight matrix | RoPE at 4,697 | RoPE at 18,790 | GPT-2 at 18,790 |
| --- | ---: | ---: | ---: |
| Input embedding | 9,289.78 | 12,509.72 | 351.65 |
| Output head | 604.60 | 365.03 | 351.65 |
| Last block attention, packed QKV | 291.42 | 199.67 | 80.33 |
| Last block query slice | 132.75 | 87.34 | 44.88 |
| Last block key slice | 125.65 | 83.44 | 42.75 |
| Last block value slice | 226.97 | 158.99 | 51.10 |
| Last block attention output | 162.31 | 111.95 | 53.13 |
| Last block MLP expansion | 279.49 | 198.50 | 91.08 |
| Last block MLP output | 155.04 | 108.94 | 110.22 |

These are Frobenius norms of the stored weights. GPT-2 ties its input embedding and output head, so the two entries refer to the same matrix. Between the RoPE checkpoints, the input embedding grew **34.7%** and the output head shrank **39.6%**. Across all 12 blocks, **47 of 48 Muon-updated matrices shrank**. The median decreases were 33.0% for packed QKV, 36.2% for attention output, 28.9% for MLP expansion, and 29.7% for MLP output. Embedding RMSNorm controls the scale seen by the first block even as the stored embedding weights grow.

## 12. Lessons

1. Cross-check estimated utilization against a hardware benchmark, and keep the benchmark methodology with the numbers.
2. Read the training curves and gradient norms alongside final validation loss. The early spikes made the warmup behavior visible.
3. Change one variable at a time where possible. Use a grid when schedule parameters interact, as warmup and cosine decay did here.
4. Extend the sweep when the best setting sits at the edge. Tune the most sensitive parameter, peak LR in this sweep, early.
5. **Retune for the intended training horizon.** Hyperparameters tuned on a short proxy can favor fast early learning, then perform worse at a larger token budget. Check the ranking at matched token counts well beyond warmup before choosing a full-run configuration.
6. Measure architecture choices directly. SwiGLU's popularity leaves open how it compares with ReLU² in this setup.
7. Log small or inconclusive results alongside the wins.

## 13. Open items

- [ ] Record RoPE unit tests for relative-position shift invariance of QK dot products, preservation of vector norm and shape, and unchanged vectors at position zero.
- [ ] Repeat proxy runs across seeds to estimate validation-loss variation.
- [ ] Confirm architecture gains at a larger training budget.
- [ ] Repeat the matmul benchmark with warmup and aggregate timing before revisiting FP8.
