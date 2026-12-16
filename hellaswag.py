"""
Downloads and evaluates HellaSwag in Python.
https://github.com/rowanz/hellaswag

HellaSwag: a sentence-completion benchmark. Each example is a context + 4 candidate
endings; exactly one is the natural continuation. We score each ending by the model's
average per-token loss on the ending region and pick the lowest -> "did the model
find the right continuation most likely?". 10,042 examples in the val split.

Example item (val):
{
  "ind": 24,
  "activity_label": "Roof shingle removal",
  "ctx": "A man is sitting on a roof. he",
  "split": "val",
  "label": 3,
  "endings": [
    "is using wrap to wrap a pair of skis.",
    "is ripping level tiles off.",
    "is holding a rubik's cube.",
    "starts pulling up roofing on a roof."
  ]
}

Needs: pip install requests tqdm
"""

import os
import json
import requests
import tiktoken
from tqdm import tqdm
import torch
from torch.nn import functional as F

# -----------------------------------------------------------------------------
DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), "hellaswag")

def download_file(url: str, fname: str, chunk_size=1024):
    """Download a file from a url to a local path, with a progress bar."""
    resp = requests.get(url, stream=True)
    resp.raise_for_status()   # stop on 404 etc. instead of saving the error page as data
    total = int(resp.headers.get("content-length", 0))
    with open(fname, "wb") as file, tqdm(
        desc=fname, total=total, unit="iB", unit_scale=True, unit_divisor=1024,
    ) as bar:
        for data in resp.iter_content(chunk_size=chunk_size):
            size = file.write(data)
            bar.update(size)

# NOTE (2026-12): GitHub now blocks rowanz/hellaswag ("Repository access blocked", HTTP 451),
# so these URLs 404. The val split on our filesystem (hellaswag/hellaswag_val.jsonl) was
# converted once from the author's Hugging Face copy: Rowan/hellaswag,
# data/validation-00000-of-00001.parquet (10,042 rows, label cast to int). download()
# skips files that already exist, so this only matters on a machine without that file.
hellaswags = {
    "train": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_train.jsonl",
    "val":   "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl",
    "test":  "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_test.jsonl",
}

enc = tiktoken.get_encoding("gpt2")

def download(split):
    """Download the given HellaSwag split to DATA_CACHE_DIR (once)."""
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    data_url = hellaswags[split]
    data_filename = os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl")
    if not os.path.exists(data_filename):
        print(f"Downloading {data_url} to {data_filename}...")
        download_file(data_url, data_filename)

def render_example(example):
    """
    Render one example as three tensors:
    - tokens: (4, N) context + each of the 4 candidate completions (padded to N)
    - mask:   (4, N) 1 in the completion region (where we score likelihood), else 0
    - label:  int, index of the correct completion
    Also returns `data` (raw token lists) for debugging.
    """
    ctx = example["ctx"]
    label = example["label"]
    endings = example["endings"]

    data = {"label": label, "ctx_tokens": None, "ending_tokens": []}

    # gather the tokens for context, and context+ending for each candidate
    ctx_tokens = enc.encode(ctx)
    data["ctx_tokens"] = ctx_tokens
    tok_rows = []
    mask_rows = []
    for end in endings:
        end_tokens = enc.encode(" " + end)   # leading space: GPT-2 BPE expects it mid-sentence
        tok_rows.append(ctx_tokens + end_tokens)
        mask_rows.append([0] * len(ctx_tokens) + [1] * len(end_tokens))
        data["ending_tokens"].append(end_tokens)

    # rows differ in length -> pad to the longest with zeros
    max_len = max(len(row) for row in tok_rows)
    tokens = torch.zeros((4, max_len), dtype=torch.long)
    mask = torch.zeros((4, max_len), dtype=torch.long)
    for i, (tok_row, mask_row) in enumerate(zip(tok_rows, mask_rows)):
        tokens[i, :len(tok_row)] = torch.tensor(tok_row)
        mask[i, :len(mask_row)] = torch.tensor(mask_row)

    return data, tokens, mask, label

def iterate_examples(split):
    """Yield the examples of a split one dict at a time (downloading first if needed)."""
    download(split)
    with open(os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl"), "r") as f:
        for line in f:
            yield json.loads(line)

# -----------------------------------------------------------------------------
# Standalone evaluation of a HuggingFace GPT-2 (sanity check: `python hellaswag.py`)
def get_most_likely_row(tokens, mask, logits):
    # average per-token loss over the completion region; lowest-loss row is the pick
    shift_logits = (logits[..., :-1, :]).contiguous()
    shift_tokens = (tokens[..., 1:]).contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction='none')
    shift_losses = shift_losses.view(tokens.size(0), -1)
    shift_mask = (mask[..., 1:]).contiguous()
    masked_shift_losses = shift_losses * shift_mask
    sum_loss = masked_shift_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    return avg_loss.argmin().item()

@torch.no_grad()
def evaluate(model_type, device):
    from transformers import GPT2LMHeadModel
    torch.set_float32_matmul_precision('high')
    model = GPT2LMHeadModel.from_pretrained(model_type).to(device)

    num_correct_norm = 0
    num_total = 0
    for example in iterate_examples("val"):
        _, tokens, mask, label = render_example(example)
        tokens = tokens.to(device)
        mask = mask.to(device)
        logits = model(tokens).logits
        pred_norm = get_most_likely_row(tokens, mask, logits)
        num_total += 1
        num_correct_norm += int(pred_norm == label)
        print(f"{num_total} acc_norm: {num_correct_norm}/{num_total}={num_correct_norm/num_total:.4f}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_type", type=str, default="gpt2", help="the HF model type to use")
    parser.add_argument("-d", "--device", type=str, default="cpu", help="the device to use")
    args = parser.parse_args()
    evaluate(args.model_type, args.device)
