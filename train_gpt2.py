import os
import math
import inspect
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
# S5: DDP
import torch.distributed as dist
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

# -----------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1   # flag: this writes into the residual stream
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        # not really a 'bias', more of a mask, but following the OpenAI/HF naming though
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                     .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        # nh is "number of heads", hs is "head size", and C (number of channels) = nh * hs
        # e.g. in GPT-2 (124M), n_head=12, hs=64, so nh*hs=C=768 channels in the Transformer
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        # attention (materializes the large (T,T) matrix for all the queries and keys)
        # att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        # att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        # att = F.softmax(att, dim=-1)
        # y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # flash attention
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side
        # output projection
        y = self.c_proj(y)
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu    = nn.GELU(approximate='tanh')
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1   # flag: this writes into the residual stream

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x)) # reduce/aggregate
        x = x + self.mlp(self.ln_2(x)) # map/transform (aka feedforward)
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024 # max sequence length
    vocab_size: int = 50257 # number of tokens: 50,000 BPE merges + 256 bytes tokens + 1 <|endoftext|>
    n_layer: int = 12 # number of layers
    n_head: int = 12 # number of heads
    n_embd: int = 768 # embedding dimension

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight sharing scheme (tie token embedding and output projection)
        self.transformer.wte.weight = self.lm_head.weight

        # init params
        self.apply(self._init_weights)

    def _init_weights(self, module):
        # 1/sqrt(d_model): right scale PER layer (too big -> explode/saturate, too small -> vanish)
        #   (GPT-2 hardcodes ~0.02; here we use the exact formula instead)
        # 1/sqrt(N): extra shrink for residual writers only, counteracts ACROSS-depth accumulation
        #   applies to the attn/mlp OUTPUT projections (c_proj) -- NOT the identity path x, NOT LayerNorm
        #   (2*n_layer such contributions summed into the residual stream grow like sqrt(N))
        if isinstance(module, nn.Linear):
            std = self.config.n_embd ** -0.5                  # = 1/sqrt(d_model)
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.n_embd ** -0.5)  # = 1/sqrt(d_model)

    def forward(self, idx, targets=None):
        # idx is of shape (B, T)
        B, T = idx.size()
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        # forward the token and position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device) # shape (T)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (T, n_embd)
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (B, T, n_embd)
        x = tok_emb + pos_emb
        # forward the blocks of the transformer
        for block in self.transformer.h:
            x = block(x)
        # forward the final layernorm and the classifier
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x) # (B, T, vocab_size)
        loss = None
        if targets is not None:
            # flatten (B, T, vocab) -> (B*T, vocab) and (B, T) -> (B*T) for cross_entropy
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, device):
        # S3: weight decay on 2D+ tensors only (matmul weights, embeddings);
        # biases and LayerNorm params (1D) get no decay
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # S3: fused AdamW does the whole update in one CUDA kernel (CUDA only)
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and 'cuda' in device
        print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
        return optimizer

    @classmethod
    def from_pretrained(cls, model_type):
        """Loads pretrained GPT-2 model weights from huggingface"""
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        from transformers import GPT2LMHeadModel
        # print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024  # always 1024 for GPT model checkpoints
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

# -----------------------------------------------------------------------------
# S5: set up DDP (distributed data parallel).
# torchrun sets the env vars RANK, LOCAL_RANK and WORLD_SIZE for each process it starts
ddp = int(os.environ.get('RANK', -1)) != -1   # is this a torchrun/DDP run?
if ddp:
    assert torch.cuda.is_available(), "DDP needs CUDA"
    init_process_group(backend='nccl')        # open NCCL connections between all processes
    ddp_rank = int(os.environ['RANK'])              # global id of this process (0..world_size-1)
    ddp_local_rank = int(os.environ['LOCAL_RANK'])  # id on this machine: picks the physical GPU
    ddp_world_size = int(os.environ['WORLD_SIZE'])  # total number of processes (GPUs)
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0            # only rank 0 prints and saves (avoids 8x output)
else:
    # vanilla, non-DDP run: plain `python train_gpt2.py`
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    # attempt to autodetect the device
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
print(f"using device: {device}")
# autocast and synchronize need the device *type* ("cuda", not "cuda:3")
device_type = "cuda" if device.startswith("cuda") else device

# same seed on every rank -> every GPU builds identical initial weights
torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)

# model = GPT.from_pretrained('gpt2')
model = GPT(GPTConfig(vocab_size=50304))
model.eval()
model.to(device)
sample_model = model   # S7: uncompiled handle (same weights) for sampling; compile + growing-length generation don't mix
model = torch.compile(model)
if ddp:
    # S5: DDP hooks into backward(): it all-reduces (averages) grads across GPUs
    model = DDP(model, device_ids=[ddp_local_rank])
raw_model = model.module if ddp else model   # always the "raw" model (for configure_optimizers)

# -----------------------------------------------------------------------------
import tiktoken
enc = tiktoken.get_encoding('gpt2')

def encode_prompt(text, num_return_sequences, device):
    # turn the prompt string into a (B, T) batch of token ids
    tokens = enc.encode(text)
    tokens = torch.tensor(tokens, dtype=torch.long)              # (T,)
    tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1) # (B, T)
    return tokens.to(device)

def generate(model, x, max_length, top_k=50):
    # autoregressively extend x (B, T) until it reaches max_length
    # works with our GPT (returns a tensor) and HF's model (returns obj with .logits)
    while x.size(1) < max_length:
        with torch.no_grad():
            out = model(x)                               # (B, T, vocab_size)
            if isinstance(out, tuple):                   # our GPT now returns (logits, loss)
                out = out[0]
            logits = out.logits if hasattr(out, "logits") else out
            logits = logits[:, -1, :]                    # take last position -> (B, vocab_size)
            probs = F.softmax(logits, dim=-1)
            # top-k sampling of 50 (huggingface pipeline default)
            topk_probs, topk_indices = torch.topk(probs, top_k, dim=-1)  # (B, 50) each
            ix = torch.multinomial(topk_probs, 1)        # pick one -> (B, 1)
            xcol = torch.gather(topk_indices, -1, ix)    # map back to vocab id -> (B, 1)
            x = torch.cat((x, xcol), dim=1)              # append -> (B, T+1)
            print(f"\r  generating... {x.size(1)}/{max_length}", end="", flush=True)
    print()  # newline after the progress line
    return x

def print_samples(x, num_return_sequences, max_length):
    for i in range(num_return_sequences):
        tokens = x[i, :max_length].tolist()
        print(">", enc.decode(tokens))

# -----------------------------------------------------------------------------
# Three ways to generate from the SAME gpt2 weights. The output is decided by
# the *generator* (sampling code) + seed + device, NOT by the model class:
#   A: our GPT class        + our loop   -> baseline
#   B: HF pipeline          (HF's loop)  -> DIFFERENT from A (different sampler)
#   C: HF GPT2LMHeadModel   + our loop   -> IDENTICAL to A (same loop/seed/device)
import time
from transformers import pipeline, set_seed, GPT2LMHeadModel

prompt = "Hello, I'm a language model,"
num_return_sequences = 5
max_length = 30

def seed_all():
    torch.manual_seed(42)
    if device_type == "cuda":
        torch.cuda.manual_seed(42)

# # ===== A: our GPT class + our generator =====
# print("=" * 20, "A: our GPT + our loop", "=" * 20, flush=True)
# t0 = time.time()
# seed_all()
# x = encode_prompt(prompt, num_return_sequences, device)
# x = generate(model, x, max_length)
# print_samples(x, num_return_sequences, max_length)
# print(f"  [A took {time.time() - t0:.2f}s]", flush=True)

# # ===== B: HF's own generator (pipeline) =====
# print("=" * 20, "B: HF pipeline generator", "=" * 20, flush=True)
# t0 = time.time()
# print("  loading HF pipeline...", flush=True)
# set_seed(42)
# gen = pipeline('text-generation', model='gpt2', device=device)
# print("  generating...", flush=True)
# for o in gen(prompt, max_length=max_length, num_return_sequences=num_return_sequences,
#              do_sample=True, top_k=50):
#     print(">", o['generated_text'])
# print(f"  [B took {time.time() - t0:.2f}s]", flush=True)

# # ===== C: HF model object + our generator =====
# print("=" * 20, "C: HF model + our loop", "=" * 20, flush=True)
# t0 = time.time()
# print("  loading HF model...", flush=True)
# model_hf = GPT2LMHeadModel.from_pretrained('gpt2').eval().to(device)
# seed_all()
# x = encode_prompt(prompt, num_return_sequences, device)
# x = generate(model_hf, x, max_length)
# print_samples(x, num_return_sequences, max_length)
# print(f"  [C took {time.time() - t0:.2f}s]", flush=True)

# with open("input.txt", "r") as f:
#     text = f.read()

# data = text[:1000]

# # tokens = enc.encode(data)
# tokens = enc.encode(text)
# print("text:", len(text))
# # words = text.split()
# # lines = text.splitlines()
# # print("lines:", len(lines))
# # print("words:", len(words))
# print("tokens:", len(tokens))
# print("compression ratio:", f"{len(text)/len(tokens):.2f}")
# print(tokens[:24])

# -----------------------------------------------------------------------------
import numpy as np

# S6: FineWeb-Edu shards written by fineweb.py (shard 0 = val, 1..99 = train)
data_root = "/home/ubuntu/xiaohuan-gpt2/edu_fineweb10B"   # on the persistent NFS disk

def load_tokens(filename):
    # read one pre-tokenized shard (uint16 .npy written by fineweb.py) back as a long tensor
    npt = np.load(filename)
    npt = npt.astype(np.int32)   # uint16 -> int32 first (torch has no uint16 -> long path)
    ptt = torch.tensor(npt, dtype=torch.long)
    return ptt

class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes, split):
        self.B = B
        self.T = T
        self.process_rank = process_rank      # which process am I (0..num_processes-1)
        self.num_processes = num_processes    # total processes (GPUs)
        assert split in {'train', 'val'}

        # S6: get the shard filenames for this split
        shards = os.listdir(data_root)
        shards = [s for s in shards if split in s]   # keep only this split's shards
        shards = sorted(shards)
        shards = [os.path.join(data_root, s) for s in shards]
        self.shards = shards
        assert len(shards) > 0, f"no shards found for split {split}"
        if master_process:
            print(f"found {len(shards)} shards for split {split}")
        self.reset()

    def reset(self):
        # S6: start at shard 0; S5: each rank starts at its own chunk
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = buf[:-1].view(B, T)   # inputs
        y = buf[1:].view(B, T)    # targets (x shifted by one)
        # S5: stride over ALL ranks' chunks, so the GPUs interleave and never overlap
        self.current_position += B * T * self.num_processes
        # S6: if the next batch would overrun THIS shard, move to the next shard (wraps at the end)
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = self.B * self.T * self.process_rank
        return x, y

# -----------------------------------------------------------------------------
# S4: gradient accumulation -- GPT-3 small's batch of ~0.5M tokens, built from micro-batches
total_batch_size = 524288   # 2**19, ~0.5M tokens per optimizer step
B = 64                      # micro batch size (S9: 16 -> 64; with 8 GPUs that's 1 micro-step per step)
T = 1024                    # sequence length
# S5: the 0.5M batch is shared by all GPUs: each does B*T tokens per micro-step,
# times world_size GPUs, times grad_accum_steps -> total_batch_size
assert total_batch_size % (B * T * ddp_world_size) == 0, "make sure total_batch_size is divisible by B * T * ddp_world_size"
grad_accum_steps = total_batch_size // (B * T * ddp_world_size)   # 1 GPU: 32, 8 GPUs: 4
if master_process:
    print(f"total desired batch size: {total_batch_size}")
    print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")

train_loader = DataLoaderLite(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split='train')
val_loader = DataLoaderLite(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split='val')   # S7: shard 0, never trained on

torch.set_float32_matmul_precision('high')   # baseline: full fp32. Step 1: change to 'high' for TF32

# S2: learning rate schedule -- linear warmup, then cosine decay to 10% of max
max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 715     # S9: GPT-3 warms up over 375M tokens; 375e6 / 524288 = 715 steps
max_steps = 19073      # S9: 10e9 tokens / 524288 per step = 19073 steps = one epoch of FineWeb-Edu 10B
def get_lr(it):
    # 1) linear warmup for warmup_steps steps
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    # 2) after max_steps, hold at min_lr
    if it > max_steps:
        return min_lr
    # 3) in between, cosine decay from max_lr down to min_lr
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # starts at 1, goes to 0
    return min_lr + coeff * (max_lr - min_lr)

# plot the LR schedule to a file (the box has no screen; open lr_schedule.png in Cursor)
import matplotlib
matplotlib.use("Agg")   # draw to a file, not a window
import matplotlib.pyplot as plt
if master_process:   # S5: one file, written once
    plt.figure(figsize=(6, 3))
    plt.plot([get_lr(it) for it in range(max_steps)])
    plt.axvline(warmup_steps, color="gray", linestyle="--", linewidth=0.8)
    plt.xlabel("step"); plt.ylabel("lr"); plt.title("warmup + cosine decay")
    plt.tight_layout(); plt.savefig("lr_schedule.png"); plt.close()

# optimize!
# S1: GPT-3 AdamW settings: betas (0.9, 0.95), eps 1e-8
# optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8)
# S3: weight decay 0.1 + fused AdamW (betas/eps from S1 now live in configure_optimizers)
optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=6e-4, device=device)

# S7: log file for train / val loss (plot it after the run)
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "log.txt")
if master_process:
    open(log_file, "w").close()   # start each run with an empty log
eval_interval = 250   # S7: how often to run val loss + sampling (plus the last step)

# S8: HellaSwag eval helpers (from hellaswag.py). Download the val split once, on rank 0
# only, while the other GPUs wait -- so 8 processes don't write the same file at once.
from hellaswag import render_example, iterate_examples, get_most_likely_row
from hellaswag import download as hellaswag_download
if master_process:
    hellaswag_download("val")
if ddp:
    dist.barrier()

for i in range(max_steps):
    t0 = time.time()
    last_step = (i == max_steps - 1)

    # S7: validation loss -- held-out shard 0, no gradients, no weight updates
    if i % eval_interval == 0 or last_step:
        model.eval()
        val_loader.reset()   # read the same val data every time, so the numbers are comparable
        with torch.no_grad():
            val_loss_accum = 0.0
            val_loss_steps = 20
            for _ in range(val_loss_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss = model(x, y)
                loss = loss / val_loss_steps
                val_loss_accum += loss.detach()
        if ddp:
            dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)   # average across GPUs
        if master_process:
            print(f"validation loss: {val_loss_accum.item():.4f}")
            with open(log_file, "a") as f:
                f.write(f"{i} val {val_loss_accum.item():.4f}\n")
            # S9: save a checkpoint every 5000 steps and at the end (on the filesystem, ~0.5 GB each).
            # Saves the uncompiled model's weights so the keys load into a plain GPT(...).
            if i > 0 and (i % 5000 == 0 or last_step):
                checkpoint_path = os.path.join(log_dir, f"model_{i:05d}.pt")
                checkpoint = {
                    'model': sample_model.state_dict(),
                    'config': sample_model.config,
                    'step': i,
                    'val_loss': val_loss_accum.item(),
                }
                # to resume training exactly you'd also save optimizer.state_dict() and the RNG/data positions
                torch.save(checkpoint, checkpoint_path)
                print(f"saved checkpoint {checkpoint_path}")

    # S8: HellaSwag accuracy -- 10,042 four-choice questions, each GPU takes every 8th one.
    # Score each ending by its average loss (completion tokens only); lowest loss = the pick.
    if i % eval_interval == 0 or last_step:
        sample_model.eval()
        num_correct_norm = 0
        num_total = 0
        for ex_i, example in enumerate(iterate_examples("val")):
            if ex_i % ddp_world_size != ddp_rank:
                continue
            _, tokens, mask, label = render_example(example)
            tokens, mask = tokens.to(device), mask.to(device)
            with torch.no_grad():
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, _ = sample_model(tokens)   # uncompiled: every question has a different length
                pred_norm = get_most_likely_row(tokens, mask, logits)
            num_total += 1
            num_correct_norm += int(pred_norm == label)
        if ddp:   # add up the counts from all GPUs
            num_total = torch.tensor(num_total, dtype=torch.long, device=device)
            num_correct_norm = torch.tensor(num_correct_norm, dtype=torch.long, device=device)
            dist.all_reduce(num_total, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_correct_norm, op=dist.ReduceOp.SUM)
            num_total = num_total.item()
            num_correct_norm = num_correct_norm.item()
        acc_norm = num_correct_norm / num_total
        if master_process:
            print(f"HellaSwag accuracy: {num_correct_norm}/{num_total}={acc_norm:.4f}")
            with open(log_file, "a") as f:
                f.write(f"{i} hella {acc_norm:.4f}\n")

    # S7: sample some text to read progress (skip step 0: an untrained model writes noise)
    if (i > 0 and i % eval_interval == 0) or last_step:
        sample_model.eval()
        num_return_sequences = 4
        max_length = 32
        tokens = enc.encode("Hello, I'm a language model,")
        tokens = torch.tensor(tokens, dtype=torch.long)
        xgen = tokens.unsqueeze(0).repeat(num_return_sequences, 1).to(device)
        sample_rng = torch.Generator(device=device)
        sample_rng.manual_seed(42 + ddp_rank)   # each GPU writes different samples
        while xgen.size(1) < max_length:
            with torch.no_grad():
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, _ = sample_model(xgen)
                logits = logits[:, -1, :]                                   # last position only
                probs = F.softmax(logits, dim=-1)
                topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)    # keep the 50 likeliest tokens
                ix = torch.multinomial(topk_probs, 1, generator=sample_rng) # pick one at random
                xcol = torch.gather(topk_indices, -1, ix)
                xgen = torch.cat((xgen, xcol), dim=1)
        for j in range(num_return_sequences):
            print(f"rank {ddp_rank} sample {j}: {enc.decode(xgen[j, :max_length].tolist())}")

    # training step
    model.train()
    optimizer.zero_grad()
    loss_accum = 0.0   # S4: only for printing the full-batch loss
    for micro_step in range(grad_accum_steps):   # S4: accumulate grads over micro-batches
        x, y = train_loader.next_batch()
        # convert to mps per batch, initialized as tensor on cpu
        x, y = x.to(device), y.to(device)
        # mixed precision. SW side: autocast casts per-op via a hardcoded allowlist --
        #   matmuls -> bf16, sensitive ops (LayerNorm/softmax/loss) kept fp32.
        # HW side: the (op, dtype) pair picks the kernel -> a bf16 matmul targets tensor
        #   cores (CUDA). On MPS there are no tensor cores, so this is ~a no-op.
        # Only wrap the forward; backward matches dtypes automatically.
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits, loss = model(x, y)
        # S4: within one GPU, each micro-step contributes 1/grad_accum_steps, so the
        #     summed grads become the MEAN over the full batch (not a sum-of-means).
        #     backward() ADDS grads across micro-steps; this division makes it a mean.
        loss = loss / grad_accum_steps
        loss_accum += loss.detach()   # just for logging the full-batch loss
        # S5: across GPUs, backward() is where DDP averages grads -- but only on the LAST
        #     micro-step. Earlier micro-steps just add to the local grads (no sync).
        if ddp:
            model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)
        loss.backward()
    if ddp:
        # S5: loss_accum is per-process; average it across GPUs so the logged loss is the true one
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
    # S1: clip the global L2 norm of all gradients to 1.0 (caps freak oversized steps;
    # scales all grads uniformly so direction is preserved). returns the pre-clip norm.
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    # S2: set this step's learning rate
    lr = get_lr(i)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    # wait for the GPU to finish the queued kernels before stopping the clock,
    # otherwise we'd only time the async CPU-side enqueue, not the real compute
    if device_type == "cuda":
        torch.cuda.synchronize()
    elif device_type == "mps":
        torch.mps.synchronize()
    t1 = time.time()
    dt = (t1 - t0) * 1000   # time difference in milliseconds
    tokens_per_sec = (train_loader.B * train_loader.T * grad_accum_steps * ddp_world_size) / (t1 - t0)   # S5: all GPUs
    if master_process:
        print(f"step {i:4d} | loss: {loss_accum.item():.6f} | lr {lr:.4e} | norm: {norm:.4f} | dt: {dt:.2f}ms | tok/sec: {tokens_per_sec:.2f}")
        with open(log_file, "a") as f:   # S7
            f.write(f"{i} train {loss_accum.item():.6f}\n")

if ddp:
    destroy_process_group()   # S5: clean up the NCCL connections ("nice to NCCL")
import sys; sys.exit(0)