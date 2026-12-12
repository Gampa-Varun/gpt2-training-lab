"""
@file hellaswag.py
@brief Evaluate a GPT model on HellaSwag (sentence completion, 4 choices).

Each example has a context and 4 possible endings, one of them correct. The
model scores each ending by its average per-token loss given the context, and
picks the ending with the lowest loss. This is the "completion" style used for
small models like GPT-2, which can't answer multiple-choice prompts directly.

Two accuracies are reported:
  - acc:       lowest SUM of losses over the ending tokens
  - acc_norm:  lowest AVERAGE loss per ending token (fairer to long endings);
               this is the number usually quoted (GPT-2 124M: ~0.295, random: 0.25)

Usage:
    python hellaswag.py log/model_018790.pt                # one checkpoint
    python hellaswag.py log/model_*.pt                     # several checkpoints
    python hellaswag.py --pretrained gpt2                  # OpenAI's GPT-2, for reference
    python hellaswag.py log/model_018790.pt --max_examples 500   # quick check

Results are printed and appended to hellaswag.csv next to each checkpoint
(columns: checkpoint, step, epoch, acc, acc_norm, num_examples).

Data: hellaswag/hellaswag_{train,val,test}.jsonl, written by prepare_data.py.
"""

import argparse
import json
import os
import time

import tiktoken
import torch
from torch.nn import functional as F

from checkpoints import load_checkpoint
from model import GPT

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HELLASWAG_DIR = os.path.join(SCRIPT_DIR, "hellaswag")

enc = tiktoken.get_encoding("gpt2")


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

def iterate_examples(split):
    """
    @brief Yield HellaSwag examples one at a time.
    @param split  "train", "val" or "test" (test has no labels, so it can't be scored).
    @return       Generator of dicts with keys "ctx", "endings", "label", ...
    """
    path = os.path.join(HELLASWAG_DIR, f"hellaswag_{split}.jsonl")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def render_example(example):
    """
    @brief Turn one example into 4 token rows (context + each ending) and a mask.

    The mask is 1 on the ending tokens, which are the only tokens scored.

    @param example  A HellaSwag example dict.
    @return         (tokens, mask, label): tokens and mask are lists of 4 token lists,
                    label is the index of the correct ending.
    """
    ctx_tokens = enc.encode(example["ctx"])
    tok_rows, mask_rows = [], []
    for ending in example["endings"]:
        # the leading space matters: GPT-2 tokens include the space before a word
        end_tokens = enc.encode(" " + ending)
        tok_rows.append(ctx_tokens + end_tokens)
        mask_rows.append([0] * len(ctx_tokens) + [1] * len(end_tokens))
    return tok_rows, mask_rows, example["label"]


def collate(rendered):
    """
    @brief Pad the rows of several examples into one batch.

    Padding goes at the end of each row. With causal attention, tokens never
    see the padding after them, and the mask is 0 there, so it doesn't affect
    the scores.

    @param rendered  List of (tokens, mask, label) from render_example().
    @return          (tokens, mask, labels): tokens and mask are int64 tensors of shape
                     (4 * num_examples, max_len); labels is a list of ints.
    """
    rows = [row for tok_rows, _, _ in rendered for row in tok_rows]
    masks = [m for _, mask_rows, _ in rendered for m in mask_rows]
    max_len = max(len(r) for r in rows)
    tokens = torch.zeros((len(rows), max_len), dtype=torch.long)
    mask = torch.zeros((len(rows), max_len), dtype=torch.long)
    for i, (row, m) in enumerate(zip(rows, masks)):
        tokens[i, :len(row)] = torch.tensor(row)
        mask[i, :len(m)] = torch.tensor(m)
    labels = [label for _, _, label in rendered]
    return tokens, mask, labels


# -----------------------------------------------------------------------------
# Scoring
# -----------------------------------------------------------------------------

@torch.no_grad()
def score_batch(model, tokens, mask, device):
    """
    @brief Predict the ending of each example in a batch.
    @param model   GPT model (returns (logits, loss)).
    @param tokens  (4 * N, L) token ids.
    @param mask    (4 * N, L) 1 on ending tokens, 0 elsewhere.
    @param device  "cuda" or "cpu".
    @return        (pred, pred_norm): lists of N predicted ending indices, by sum and by
                   average loss.
    """
    tokens, mask = tokens.to(device), mask.to(device)
    # bf16 autocast, as in Karpathy's evaluation during training
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        logits, _ = model(tokens)

    # loss of predicting token t+1 from position t
    shift_logits = logits[:, :-1, :].float()
    shift_tokens = tokens[:, 1:]
    losses = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_tokens.reshape(-1),
        reduction="none",
    ).view(tokens.size(0), -1)

    # keep only the losses on the ending tokens
    shift_mask = mask[:, 1:]
    masked = losses * shift_mask
    sum_loss = masked.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)

    # group the rows back into examples of 4 endings and pick the lowest loss
    pred = sum_loss.view(-1, 4).argmin(dim=1).tolist()
    pred_norm = avg_loss.view(-1, 4).argmin(dim=1).tolist()
    return pred, pred_norm


def evaluate(model, device, split="val", batch_size=1, max_examples=None):
    """
    @brief HellaSwag accuracy of a model.
    @param model         GPT model in eval mode, on `device`.
    @param device        "cuda" or "cpu".
    @param split         "val" (default) or "train".
    @param batch_size    Examples per forward pass (each is 4 rows). 1 = one example at a
                         time, as in Karpathy's code; larger is faster, but in bf16 the
                         padding can flip a few near-tie predictions.
    @param max_examples  Only use the first this many examples (None = all).
    @return              (acc, acc_norm, num_examples).
    """
    num_correct = num_correct_norm = num_total = 0
    batch = []

    def flush():
        nonlocal num_correct, num_correct_norm, num_total
        tokens, mask, labels = collate(batch)
        pred, pred_norm = score_batch(model, tokens, mask, device)
        num_correct += sum(p == l for p, l in zip(pred, labels))
        num_correct_norm += sum(p == l for p, l in zip(pred_norm, labels))
        num_total += len(labels)
        batch.clear()

    for i, example in enumerate(iterate_examples(split)):
        if max_examples is not None and i >= max_examples:
            break
        batch.append(render_example(example))
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()

    return num_correct / num_total, num_correct_norm / num_total, num_total


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    """
    @brief Evaluate one or more checkpoints (or a pretrained GPT-2) on HellaSwag.
    """
    parser = argparse.ArgumentParser(description="HellaSwag evaluation")
    parser.add_argument("checkpoints", nargs="*", help="GPT-2 or RoPE checkpoints from train_gpt.py")
    parser.add_argument("--pretrained", choices=["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"],
                        help="evaluate OpenAI's GPT-2 from Hugging Face instead")
    parser.add_argument("--split", default="val", choices=["val", "train"])
    parser.add_argument("--batch_size", type=int, default=1,
                        help="examples per forward pass (default 1, as in Karpathy's code)")
    parser.add_argument("--max_examples", type=int, default=None, help="only the first N examples")
    args = parser.parse_args()
    assert args.checkpoints or args.pretrained, "give checkpoint files or --pretrained"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision('high')  # TF32, as in training

    if args.pretrained:
        model = GPT.from_pretrained(args.pretrained).to(device).eval()
        t0 = time.time()
        acc, acc_norm, n = evaluate(model, device, args.split, args.batch_size, args.max_examples)
        print(f"{args.pretrained}: acc {acc:.4f} | acc_norm {acc_norm:.4f} | "
              f"{n} examples | {time.time() - t0:.0f}s")

    for path in sorted(args.checkpoints):
        model, ckpt = load_checkpoint(path, device)
        t0 = time.time()
        acc, acc_norm, n = evaluate(model, device, args.split, args.batch_size, args.max_examples)
        step, epoch = ckpt.get("step", -1), ckpt.get("epoch", float("nan"))
        print(f"{path}: step {step} | epoch {epoch:.2f} | acc {acc:.4f} | "
              f"acc_norm {acc_norm:.4f} | {n} examples | {time.time() - t0:.0f}s")

        # append the result next to the checkpoint, for plotting later
        csv_path = os.path.join(os.path.dirname(os.path.abspath(path)), "hellaswag.csv")
        new_file = not os.path.exists(csv_path)
        with open(csv_path, "a") as f:
            if new_file:
                f.write("checkpoint,step,epoch,acc,acc_norm,num_examples\n")
            f.write(f"{os.path.basename(path)},{step},{epoch:.6f},{acc:.6f},{acc_norm:.6f},{n}\n")

        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
