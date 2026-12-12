"""
@file train_gpt.py
@brief Train a GPT-2 (124M) style language model from scratch.

Follows Andrej Karpathy's "Let's reproduce GPT-2 (124M)". Trains on FineWeb-Edu
(tokenized into shards by prepare_data.py), with GPT-3 style optimization
settings (AdamW, gradient clipping, cosine LR schedule with warmup, ~0.5M-token
batches via gradient accumulation).
"""

import argparse
import math
import os
import select
import sys
import time

import numpy as np
import torch

from model import GPT, GPTConfig, save_checkpoint as save_model_checkpoint
from model_rope import GPT_rope, GPTConfig as RoPEConfig


# -----------------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------------

torch.manual_seed(42)
torch.cuda.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

# directory with the FineWeb-Edu shards written by prepare_data.py
DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "edu_fineweb10B")


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

def load_tokens(filename):
    """
    @brief Load one token shard from disk.

    Tokens are kept as uint16 (2 bytes each, ~200 MB per 100M-token shard);
    only the current batch is converted to int64 in next_batch().

    @param filename  Path to a .npy shard written by prepare_data.py.
    @return          1D numpy uint16 array of token ids.
    """
    return np.load(filename).astype(np.uint16, copy=False)


class DataLoaderLite:
    """
    @brief Streams (B, T) batches from the FineWeb-Edu token shards.

    Only one shard is held in memory at a time. Each shard is cut into
    windows of T+1 tokens (T inputs + 1 extra for the shifted targets), and
    each batch stacks B of these windows. When a shard runs out, the next one
    is loaded; after the last shard a new epoch starts.

    With shuffle=False, shards and windows are read in order, which gives
    exactly the same batches as reading each shard straight through.

    With shuffle=True, every epoch (seeded by seed + epoch, so runs are
    reproducible):
      - the shard order is randomly permuted,
      - each shard's windows start at a random offset in [0, T), so the
        cut points differ between epochs,
      - the windows within each shard are randomly permuted.
    Sampling is without replacement: within an epoch every shard and every
    window is used exactly once (except < 1 window at each end of a shard and
    the last < B windows that don't fill a batch).
    """

    def __init__(self, B, T, split, shuffle=False, seed=42, max_tokens=None):
        """
        @brief Find the shards for a split and load the first one.
        @param B           Batch size (sequences per batch).
        @param T           Sequence length (tokens per sequence).
        @param split       "train" or "val".
        @param shuffle     Shuffle shard order and windows every epoch (use False for val).
        @param seed        Base random seed; epoch e uses seed + e.
        @param max_tokens  Use only the first max_tokens tokens of the split (shards in
                           sorted order, the last one cut short); None = all of them.
        """
        assert split in {"train", "val"}
        self.B = B
        self.T = T
        self.shuffle = shuffle
        self.seed = seed

        shards = sorted(s for s in os.listdir(DATA_ROOT) if split in s and s.endswith(".npy"))
        self.shards = [os.path.join(DATA_ROOT, s) for s in shards]
        assert len(self.shards) > 0, f"no shards found for split {split} in {DATA_ROOT}"
        print(f"found {len(self.shards)} shards for split {split}")

        # number of tokens used from each shard (reads only the headers, not the data)
        self.shard_lengths = [np.load(path, mmap_mode="r").shape[0] for path in self.shards]

        # optionally keep only the first max_tokens tokens
        if max_tokens is not None:
            shards, lengths, remaining = [], [], max_tokens
            for path, n in zip(self.shards, self.shard_lengths):
                if remaining <= 0:
                    break
                shards.append(path)
                lengths.append(min(n, remaining))
                remaining -= lengths[-1]
            self.shards, self.shard_lengths = shards, lengths
            print(f"using the first {sum(lengths):,} tokens ({len(shards)} shard(s), "
                  f"last one cut to {lengths[-1]:,} tokens)")

        self.reset()

    def tokens_per_epoch(self):
        """
        @brief Number of tokens served in one epoch (full batches only).

        With shuffling, the random offset can drop one more window per shard,
        so the real number can be slightly lower.

        @return  Tokens per epoch.
        """
        B, T = self.B, self.T
        total = 0
        for n in self.shard_lengths:
            n_seq = (n - 1) // T
            total += (n_seq // B) * B * T
        return total

    def reset(self):
        """
        @brief Go back to the start of epoch 0 (e.g. before each validation pass).
        """
        self.epoch = 0
        self._start_epoch()

    def _start_epoch(self):
        """
        @brief Load the first shard of the current epoch.
        """
        self._new_shard_order()
        self._load_shard()

    def _new_shard_order(self):
        """
        @brief Seed the RNG for the current epoch and set its shard order.
        """
        self.rng = np.random.default_rng(self.seed + self.epoch)
        if self.shuffle:
            self.shard_order = self.rng.permutation(len(self.shards))
        else:
            self.shard_order = np.arange(len(self.shards))
        self.order_pos = 0  # index into shard_order

    def _load_shard(self):
        """
        @brief Load the current shard and compute the start position of each window.

        Skips shards too small to fill a single batch.
        """
        B, T = self.B, self.T
        for _ in range(len(self.shards)):
            shard_idx = self.shard_order[self.order_pos]
            self.tokens = load_tokens(self.shards[shard_idx])[:self.shard_lengths[shard_idx]]

            if self.shuffle:
                offset = int(self.rng.integers(0, T))
                n_seq = (len(self.tokens) - offset - 1) // T
                self.starts = offset + self.rng.permutation(n_seq) * T
            else:
                n_seq = (len(self.tokens) - 1) // T
                self.starts = np.arange(n_seq) * T

            self.batch_idx = 0  # index of the next batch within this shard
            if len(self.starts) >= B:
                return
            self._next_shard_index()

        raise ValueError(f"no shard has enough tokens for one batch of B={B}, T={T}")

    def _next_shard_index(self):
        """
        @brief Move order_pos to the next shard, starting a new shard order at the end of an epoch.
        """
        self.order_pos += 1
        if self.order_pos == len(self.shards):
            self.epoch += 1
            self._new_shard_order()

    def next_batch(self):
        """
        @brief Return the next batch, moving to the next shard when this one runs out.
        @return  (x, y): int64 inputs and targets, each of shape (B, T). y is x shifted by one token.
                 On CUDA they are in pinned memory, so .to(device, non_blocking=True) is asynchronous.
        """
        B, T = self.B, self.T

        # gather B windows of T+1 tokens and convert just these to int64
        starts = self.starts[self.batch_idx * B:(self.batch_idx + 1) * B]
        buf = np.stack([self.tokens[s:s + T + 1] for s in starts]).astype(np.int64)  # (B, T+1)
        buf = torch.from_numpy(buf)
        x = buf[:, :-1].contiguous()  # (B, T)
        y = buf[:, 1:].contiguous()   # (B, T)

        # pinned (page-locked) memory lets the copy to the GPU run asynchronously
        if device == "cuda":
            x, y = x.pin_memory(), y.pin_memory()

        self.batch_idx += 1
        # if there aren't enough windows left for another full batch, load the next shard
        if (self.batch_idx + 1) * B > len(self.starts):
            self._next_shard_index()
            self._load_shard()

        return x, y


# -----------------------------------------------------------------------------
# Learning rate schedule
# -----------------------------------------------------------------------------

def get_lr(it, max_lr, min_lr, warmup_steps, max_steps):
    """
    @brief Learning rate for a given step: linear warmup, then cosine decay to min_lr.
    @param it            Current step.
    @param max_lr        Peak learning rate (reached at the end of warmup).
    @param min_lr        Final learning rate.
    @param warmup_steps  Number of linear warmup steps.
    @param max_steps     Step at which the cosine decay reaches min_lr.
    @return              Learning rate for this step.
    """
    # 1) linear warmup
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps

    # 2) after max_steps, stay at min_lr
    if it > max_steps:
        return min_lr

    # 3) in between, cosine decay from max_lr to min_lr
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1 + math.cos(math.pi * decay_ratio))  # goes from 1 to 0
    return min_lr + coeff * (max_lr - min_lr)


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------

class Logger:
    """
    @brief Writes messages to the terminal and log.txt, and losses to losses.csv.

    losses.csv has one row per measurement with columns
    step, tokens, epoch, split, loss, lr; split is "train" or "val".
    The plotting script reads this file.
    """

    def __init__(self, log_dir):
        """
        @brief Create the log directory and start fresh log files.
        @param log_dir  Directory for log.txt, losses.csv and checkpoints.
        """
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, "log.txt")
        self.csv_path = os.path.join(log_dir, "losses.csv")
        # start fresh files for this run
        open(self.log_path, "w").close()
        with open(self.csv_path, "w") as f:
            f.write("step,tokens,epoch,split,loss,lr\n")

    def log(self, msg):
        """
        @brief Print a message and append it to log.txt.
        @param msg  The message.
        """
        print(msg)
        with open(self.log_path, "a") as f:
            f.write(msg + "\n")

    def loss(self, step, tokens, epoch, split, loss, lr):
        """
        @brief Append one loss measurement to losses.csv.
        @param step    Optimizer step.
        @param tokens  Training tokens seen so far.
        @param epoch   Fractional epoch (tokens / tokens per epoch).
        @param split   "train" or "val".
        @param loss    Loss value.
        @param lr      Learning rate at this step.
        """
        with open(self.csv_path, "a") as f:
            f.write(f"{step},{tokens},{epoch:.6f},{split},{loss:.6f},{lr:.6e}\n")


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def pause_if_requested(completed_steps):
    """Wait for a second Enter when an interactive terminal requests a pause."""
    if not select.select([sys.stdin], [], [], 0)[0]:
        return
    if sys.stdin.readline() != "\n":
        return

    print(f"Paused after step {completed_steps:,}. Press Enter to resume.", flush=True)
    sys.stdin.readline()
    print("Training resumed.", flush=True)


def main():
    """
    Train the selected full-data preset on FineWeb-Edu.
    """
    parser = argparse.ArgumentParser(description="Train a GPT model on FineWeb-Edu")
    parser.add_argument("--model", choices=("gpt2", "rope"), required=True)
    parser.add_argument("--log-dir", help="Output directory for a new run")
    args = parser.parse_args()
    use_rope = args.model == "rope"

    # ---------------------------- hyperparameters ----------------------------
    B = 32                      # micro-batch size (sequences); lower to 16 if out of memory
    T = 1024                    # sequence length
    total_batch_size = 524288   # 2**19, ~0.5M tokens per optimizer step (as in GPT-3)
    num_epochs = 1

    max_lr = 3e-3 if use_rope else 1.8e-3
    min_lr = 0.1 * max_lr
    muon_max_lr = 3e-2
    muon_min_lr = 0.1 * muon_max_lr
    warmup_steps = 715          # as in Karpathy's run (375M tokens, as in GPT-3)
    weight_decay = 0.1
    muon_weight_decay = 0.01

    eval_interval = 250         # compute validation loss every this many steps
    val_loss_steps = 100         # validation batches per evaluation
    checkpoints_per_epoch = 4   # save a checkpoint every 1/4 epoch
    early_checkpoint_step = 3_000 if use_rope else None
    default_log_dir = "log_mod" if use_rope else "log"
    log_dir = args.log_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), default_log_dir
    )
    if os.path.isdir(log_dir) and os.listdir(log_dir):
        parser.error(f"{log_dir} is not empty. Use --log-dir for a new run.")

    logger = Logger(log_dir)
    logger.log(f"model preset: {args.model}")
    logger.log(f"using device: {device}")
    interactive = sys.stdin.isatty()
    if interactive:
        logger.log("Press Enter to pause after the current optimizer step.")

    # data
    assert total_batch_size % (B * T) == 0
    grad_accum_steps = total_batch_size // (B * T)
    train_loader = DataLoaderLite(B=B, T=T, split="train", shuffle=True, seed=42)
    val_loader = DataLoaderLite(B=B, T=T, split="val")

    tokens_per_epoch = train_loader.tokens_per_epoch()
    steps_per_epoch = tokens_per_epoch // total_batch_size
    max_steps = num_epochs * steps_per_epoch
    checkpoint_interval = max(1, steps_per_epoch // checkpoints_per_epoch)

    logger.log(f"total batch size: {total_batch_size:,} tokens, grad accumulation steps: {grad_accum_steps}")
    logger.log(f"train shards: {len(train_loader.shards)}, tokens per epoch: {tokens_per_epoch:,}")
    logger.log(f"steps per epoch: {steps_per_epoch:,}, epochs: {num_epochs}, max steps: {max_steps:,}")
    logger.log(f"validation every {eval_interval} steps, checkpoint every {checkpoint_interval} steps")
    if early_checkpoint_step is not None:
        logger.log(f"extra checkpoint at step {early_checkpoint_step:,}")

    # model
    torch.set_float32_matmul_precision('high')  # TF32 for float32 matmuls
    if use_rope:
        raw_model = GPT_rope(RoPEConfig(vocab_size=50304, normalize_embeddings=True))
    else:
        raw_model = GPT(GPTConfig(vocab_size=50304))
    raw_model.to(device)
    logger.log(f"parameters: {sum(p.numel() for p in raw_model.parameters()):,}")
    # compiled model for training; raw_model for the optimizer and checkpoints
    # (the compiled model's state_dict keys get an "_orig_mod." prefix)
    model = torch.compile(raw_model)

    optimizer_options = dict(
        weight_decay=weight_decay,
        learning_rate=max_lr,
        betas=(0.9, 0.95),
        device_type=device,
    )
    if use_rope:
        optimizer, muon_optimizer = raw_model.configure_optimizers(
            **optimizer_options, muon_lr=muon_max_lr, muon_weight_decay=muon_weight_decay
        )
    else:
        optimizer = raw_model.configure_optimizers(**optimizer_options)
        muon_optimizer = None

    def evaluate():
        """
        @brief Average validation loss over val_loss_steps batches (the same batches every time).
        @return  Validation loss as a float.
        """
        model.eval()
        val_loader.reset()
        with torch.no_grad():
            val_loss_accum = 0.0
            for _ in range(val_loss_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    _, loss = model(x, y)
                val_loss_accum += loss.detach() / val_loss_steps
        model.train()
        return val_loss_accum.item()

    def save_checkpoint(step, val_loss):
        """
        @brief Save the model, optimizer and training state after `step` optimizer steps.
        @param step      Number of optimizer steps completed.
        @param val_loss  Validation loss at this step.
        """
        path = os.path.join(log_dir, f"model_{step:06d}.pt")
        optimizer_states = {}
        if muon_optimizer is not None:
            optimizer_states["muon_optimizer"] = muon_optimizer.state_dict()
        save_model_checkpoint(
            path, raw_model, optimizer,
            model_type=args.model,
            step=step,
            epoch=step / steps_per_epoch,
            val_loss=val_loss,
            data_epoch=train_loader.epoch,
            **optimizer_states,
        )
        logger.log(f"saved checkpoint {path}")

    def run_eval(step):
        """
        @brief Compute, log and record the validation loss before training step `step`.
        @param step  Number of optimizer steps completed.
        @return      Validation loss.
        """
        val_loss = evaluate()
        tokens = step * total_batch_size
        lr = get_lr(step, max_lr, min_lr, warmup_steps, max_steps)
        logger.log(f"step {step:6d} | validation loss: {val_loss:.4f}")
        logger.loss(step, tokens, tokens / tokens_per_epoch, "val", val_loss, lr)
        return val_loss

    # ------------------------------ training loop ----------------------------
    model.train()
    for step in range(max_steps):
        # evaluate (and checkpoint) the model after `step` completed steps
        is_checkpoint = step > 0 and (
            step == early_checkpoint_step or step % checkpoint_interval == 0
        )
        if step % eval_interval == 0 or is_checkpoint:
            val_loss = run_eval(step)
            if is_checkpoint:
                save_checkpoint(step, val_loss)

        # one optimizer step (timed without the evaluation above)
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        if muon_optimizer is not None:
            muon_optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0

        # accumulate gradients over several micro-batches
        for micro_step in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                _, loss = model(x, y)

            # scale so the accumulated gradient is the mean over all micro-batches
            loss = loss / grad_accum_steps
            loss_accum += loss.detach()
            loss.backward()

        # clip the global gradient norm to 1.0
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        # set the learning rate for this step
        lr = get_lr(step, max_lr, min_lr, warmup_steps, max_steps)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr*param_group.get("lr_scale",1.0)

        optimizer.step()
        if muon_optimizer is not None:
            muon_lr = get_lr(step, muon_max_lr, muon_min_lr, warmup_steps, max_steps)
            for param_group in muon_optimizer.param_groups:
                param_group["lr"] = muon_lr
            muon_optimizer.step()

        if device == "cuda":
            torch.cuda.synchronize()  # wait for the GPU so the timing is accurate
        dt = time.time() - t0

        # log the training loss
        tokens = (step + 1) * total_batch_size
        epoch = tokens / tokens_per_epoch
        train_loss = loss_accum.item()
        logger.log(
            f"step {step:6d} | epoch {epoch:.3f} | loss {train_loss:.4f} | lr {lr:.4e} | "
            f"norm {norm.item():.4f} | dt {dt * 1000:.0f}ms | tok/sec {total_batch_size / dt:,.0f}"
        )
        logger.loss(step, tokens, epoch, "train", train_loss, lr)
        if interactive:
            pause_if_requested(step + 1)

    # final evaluation and checkpoint
    val_loss = run_eval(max_steps)
    save_checkpoint(max_steps, val_loss)


if __name__ == "__main__":
    main()
