"""
FineWeb-Edu dataset (for pretraining)
https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
Downloads and tokenizes the data and saves data shards to disk.
Run simply as:
$ python fineweb.py
Will save shards to the local directory "edu_fineweb10B".

NOTE: this is a RUN-ONCE preprocessing step, separate from training. It pulls
~10B tokens (tens of GB) from HuggingFace and tokenizes them -> do this on the
cloud box, not the Mac. Needs: pip install datasets tqdm
"""

import os
import multiprocessing as mp
import numpy as np
import tiktoken
from datasets import load_dataset  # pip install datasets
from tqdm import tqdm              # pip install tqdm

# ------------------------------------------
local_dir = "/home/ubuntu/xiaohuan-gpt2/edu_fineweb10B"
remote_name = "sample-10BT"        # the 10B-token subset of FineWeb-Edu
shard_size = int(1e8)              # 100M tokens per shard -> 100 shards total

# create the local cache directory if it doesn't exist yet
DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), local_dir)
os.makedirs(DATA_CACHE_DIR, exist_ok=True)

# download the dataset (streamed/cached by HF under the hood)
fw = load_dataset("HuggingFaceFW/fineweb-edu", name=remote_name, split="train")

# init the tokenizer
enc = tiktoken.get_encoding("gpt2")
eot = enc._special_tokens['<|endoftext|>']   # the <|endoftext|> token id

def tokenize(doc):
    # tokenize a single document -> uint16 numpy array of tokens
    tokens = [eot]                                   # delimit every doc with <|endoftext|>
    tokens.extend(enc.encode_ordinary(doc["text"]))  # ordinary = ignore special tokens in text
    tokens_np = np.array(tokens)
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all(), "token too large for uint16"
    tokens_np_uint16 = tokens_np.astype(np.uint16)   # vocab 50257 fits in 16 bits -> half the disk
    return tokens_np_uint16

def write_datafile(filename, tokens_np):
    np.save(filename, tokens_np)   # np.save appends ".npy"

# tokenize all docs in parallel, packing tokens into fixed-size shards
nprocs = max(1, os.cpu_count() // 2)
with mp.Pool(nprocs) as pool:
    shard_index = 0
    # preallocate the buffer for the current shard
    all_tokens_np = np.empty((shard_size,), dtype=np.uint16)
    token_count = 0
    progress_bar = None
    for tokens in pool.imap(tokenize, fw, chunksize=16):

        # does the current doc still fit in this shard?
        if token_count + len(tokens) < shard_size:
            # yes -> append it to the current shard
            all_tokens_np[token_count:token_count + len(tokens)] = tokens
            token_count += len(tokens)
            if progress_bar is None:
                progress_bar = tqdm(total=shard_size, unit="tokens", desc=f"Shard {shard_index}")
            progress_bar.update(len(tokens))
        else:
            # no -> fill the shard, write it, carry the remainder into the next shard
            split = "val" if shard_index == 0 else "train"   # shard 0 = val, rest = train
            filename = os.path.join(DATA_CACHE_DIR, f"edufineweb_{split}_{shard_index:06d}")
            remainder = shard_size - token_count
            progress_bar.update(remainder)
            all_tokens_np[token_count:token_count + remainder] = tokens[:remainder]
            write_datafile(filename, all_tokens_np)
            shard_index += 1
            progress_bar = None
            # start the next shard with the leftover tail of this doc
            all_tokens_np[0:len(tokens) - remainder] = tokens[remainder:]
            token_count = len(tokens) - remainder

    # write whatever is left as the final (short) shard
    if token_count != 0:
        split = "val" if shard_index == 0 else "train"
        filename = os.path.join(DATA_CACHE_DIR, f"edufineweb_{split}_{shard_index:06d}")
        write_datafile(filename, all_tokens_np[:token_count])
