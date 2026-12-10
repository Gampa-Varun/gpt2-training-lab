"""
Download and prepare the data for GPT-2 (124M) training:

1. FineWeb-Edu (sample-10BT): streamed from Hugging Face, tokenized with the
   GPT-2 tokenizer, and saved as .npy shards of uint16 tokens.
   Shard 0 is the validation split; the rest are training splits.
2. HellaSwag: the train/val/test .jsonl files, used for the eval.

Usage:
    python prepare_data.py                     # everything (~10B tokens, ~100 shards, ~20 GB)
    python prepare_data.py --max_shards 10     # only the first 10 shards (~1B tokens)
    python prepare_data.py --skip_fineweb      # only HellaSwag
    python prepare_data.py --skip_hellaswag    # only FineWeb-Edu

Requires: pip install datasets tiktoken numpy tqdm
"""

import os
import json
import argparse
import multiprocessing as mp

import numpy as np
import tiktoken
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# FineWeb-Edu
# ---------------------------------------------------------------------------

FINEWEB_DIR = os.path.join(SCRIPT_DIR, "edu_fineweb10B")
REMOTE_NAME = "sample-10BT"
SHARD_SIZE = int(1e8)  # 100M tokens per shard

# module-level so that worker processes have it
enc = tiktoken.get_encoding("gpt2")
eot = enc._special_tokens["<|endoftext|>"]


def tokenize(doc):
    """Tokenize one document into a uint16 numpy array, prefixed with <|endoftext|>."""
    tokens = [eot]
    tokens.extend(enc.encode_ordinary(doc["text"]))
    tokens_np = np.array(tokens)
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all(), "token ids too large for uint16"
    return tokens_np.astype(np.uint16)


def write_shard(shard_index, tokens_np):
    split = "val" if shard_index == 0 else "train"
    filename = os.path.join(FINEWEB_DIR, f"edufineweb_{split}_{shard_index:06d}.npy")
    np.save(filename, tokens_np)


def download_fineweb(max_shards=None):
    from datasets import load_dataset

    os.makedirs(FINEWEB_DIR, exist_ok=True)

    # streaming=True so we only download as much as we actually tokenize
    fw = load_dataset("HuggingFaceFW/fineweb-edu", name=REMOTE_NAME, split="train", streaming=True)

    nprocs = max(1, os.cpu_count() // 2)
    with mp.Pool(nprocs) as pool:
        shard_index = 0
        all_tokens_np = np.empty((SHARD_SIZE,), dtype=np.uint16)
        token_count = 0
        progress_bar = None

        for tokens in pool.imap(tokenize, fw, chunksize=16):
            if token_count + len(tokens) < SHARD_SIZE:
                # the document fits in the current shard
                all_tokens_np[token_count:token_count + len(tokens)] = tokens
                token_count += len(tokens)
                if progress_bar is None:
                    progress_bar = tqdm(total=SHARD_SIZE, unit="tokens", desc=f"Shard {shard_index}")
                progress_bar.update(len(tokens))
            else:
                # fill the rest of this shard, write it, and carry the leftovers over
                remainder = SHARD_SIZE - token_count
                progress_bar.update(remainder)
                progress_bar.close()
                progress_bar = None
                all_tokens_np[token_count:token_count + remainder] = tokens[:remainder]
                write_shard(shard_index, all_tokens_np)
                shard_index += 1

                if max_shards is not None and shard_index >= max_shards:
                    token_count = 0
                    break

                leftover = tokens[remainder:]
                all_tokens_np[0:len(leftover)] = leftover
                token_count = len(leftover)

        # write whatever is left as the last (partial) shard
        if token_count != 0:
            if progress_bar is not None:
                progress_bar.close()
            write_shard(shard_index, all_tokens_np[:token_count])

    print(f"FineWeb-Edu shards written to {FINEWEB_DIR}")


# ---------------------------------------------------------------------------
# HellaSwag
# ---------------------------------------------------------------------------

HELLASWAG_DIR = os.path.join(SCRIPT_DIR, "hellaswag")
# The original GitHub repo (rowanz/hellaswag) is no longer available,
# so we use the Hugging Face copy and write it out in the same .jsonl format.
# Hugging Face split name -> our file name
HELLASWAG_SPLITS = {"train": "train", "validation": "val", "test": "test"}


def download_hellaswag():
    from datasets import load_dataset

    os.makedirs(HELLASWAG_DIR, exist_ok=True)
    for hf_split, split in HELLASWAG_SPLITS.items():
        filename = os.path.join(HELLASWAG_DIR, f"hellaswag_{split}.jsonl")
        if os.path.exists(filename):
            print(f"{filename} already exists, skipping")
            continue
        print(f"Downloading HellaSwag {split} split...")
        ds = load_dataset("Rowan/hellaswag", split=hf_split)
        with open(filename, "w", encoding="utf-8") as f:
            for ex in tqdm(ds, desc=os.path.basename(filename)):
                ex = dict(ex)
                # HF stores the label as a string ("3"); the test split has no label ("")
                ex["label"] = int(ex["label"]) if ex["label"] != "" else -1
                f.write(json.dumps(ex) + "\n")
    print(f"HellaSwag written to {HELLASWAG_DIR}")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download FineWeb-Edu and HellaSwag")
    parser.add_argument("--max_shards", type=int, default=None,
                        help="stop after this many 100M-token shards (default: all ~100)")
    parser.add_argument("--skip_fineweb", action="store_true", help="don't download FineWeb-Edu")
    parser.add_argument("--skip_hellaswag", action="store_true", help="don't download HellaSwag")
    args = parser.parse_args()

    if not args.skip_hellaswag:
        download_hellaswag()
    if not args.skip_fineweb:
        download_fineweb(max_shards=args.max_shards)
