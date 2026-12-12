"""
@file generator.py
@brief Generate text from a trained GPT checkpoint.

Starts every sample with PROMPT and samples up to MAX_NEW_TOKENS tokens with
top-k sampling (as in Karpathy's code), stopping early at <|endoftext|>.

Usage:
    python generator.py                         # latest checkpoint in log/
    python generator.py --log_test              # latest checkpoint in log_test/
    python generator.py log/model_018790.pt     # a specific checkpoint
    python generator.py --seed 7                # different samples
"""

import argparse
import glob
import os

import tiktoken
import torch
from torch.nn import functional as F

from checkpoints import load_checkpoint

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROMPT = "Hi I am a natural language learning model,"
MAX_NEW_TOKENS = 50
NUM_SAMPLES = 10
TOP_K = 50


def latest_checkpoint(log_dir):
    """
    @brief Find the checkpoint with the highest step in a log directory.
    @param log_dir  Directory with model_XXXXXX.pt files.
    @return         Path to the latest checkpoint.
    """
    paths = glob.glob(os.path.join(log_dir, "model_*.pt"))
    assert paths, f"no checkpoints (model_*.pt) found in {log_dir}"
    # file names are model_<step, zero-padded>.pt, so the largest name is the latest step
    return max(paths)


@torch.no_grad()
def generate(model, enc, prompt, max_new_tokens, top_k, device, generator):
    """
    @brief Sample one continuation of a prompt.
    @param model           GPT model in eval mode.
    @param enc             tiktoken GPT-2 encoding.
    @param prompt          Text to start from.
    @param max_new_tokens  Maximum number of tokens to add.
    @param top_k           Sample only from the k most likely tokens.
    @param device          "cuda" or "cpu".
    @param generator       torch.Generator for reproducible sampling.
    @return                The prompt plus the generated text.
    """
    eot = enc.eot_token
    tokens = enc.encode(prompt)
    x = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)  # (1, T)

    for _ in range(max_new_tokens):
        # keep at most block_size tokens of context
        x_cond = x[:, -model.config.block_size:]
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            logits, _ = model(x_cond)
        logits = logits[:, -1, :].float()       # logits for the next token, (1, vocab)
        logits[:, enc.n_vocab:] = float("-inf")  # never pick the padding tokens (50257..50303)

        # top-k sampling: keep the k most likely tokens, renormalize, sample
        probs = F.softmax(logits, dim=-1)
        topk_probs, topk_indices = torch.topk(probs, top_k, dim=-1)
        ix = torch.multinomial(topk_probs, 1, generator=generator)
        next_token = torch.gather(topk_indices, -1, ix)  # (1, 1)

        if next_token.item() == eot:
            break
        x = torch.cat((x, next_token), dim=1)

    return enc.decode(x[0].tolist())


def main():
    """
    @brief Load a checkpoint and print NUM_SAMPLES generated samples.
    """
    parser = argparse.ArgumentParser(description="Generate text from a GPT checkpoint")
    parser.add_argument("checkpoint", nargs="?", default=None,
                        help="checkpoint .pt file (default: latest for the selected preset)")
    parser.add_argument("--model", choices=("gpt2", "rope"), default="gpt2",
                        help="select log/ or log_mod/ when no checkpoint path is given")
    parser.add_argument("--seed", type=int, default=42, help="random seed for sampling")
    args = parser.parse_args()

    if args.checkpoint is not None:
        path = args.checkpoint
    else:
        log_dir = os.path.join(SCRIPT_DIR, "log_mod" if args.model == "rope" else "log")
        path = latest_checkpoint(log_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint(path, device)
    print(f"checkpoint: {path}")
    print(f"step {ckpt.get('step')} | epoch {ckpt.get('epoch', float('nan')):.2f} | "
          f"val loss {ckpt.get('val_loss', float('nan')):.4f}\n")

    enc = tiktoken.get_encoding("gpt2")
    generator = torch.Generator(device=device).manual_seed(args.seed)

    for i in range(NUM_SAMPLES):
        text = generate(model, enc, PROMPT, MAX_NEW_TOKENS, TOP_K, device, generator)
        print(f"sample {i + 1}: {text}\n")


if __name__ == "__main__":
    main()
