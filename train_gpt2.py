import math
import inspect
import os
import numpy as np
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F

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
        # flash attention: same math, but tiled to stay in SRAM -- never writes the (T,T) matrix to HBM
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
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
        # all params that require grad
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        # weight-decay only the 2D tensors (matmul weights + embeddings);
        # leave 1D tensors (biases, LayerNorm scales/shifts) undecayed.
        decay_params   = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() <  2]
        optim_groups = [
            {'params': decay_params,   'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ]
        num_decay   = sum(p.numel() for p in decay_params)
        num_nodecay = sum(p.numel() for p in nodecay_params)
        print(f"num decayed param tensors: {len(decay_params)}, with {num_decay:,} params")
        print(f"num non-decayed param tensors: {len(nodecay_params)}, with {num_nodecay:,} params")
        # use fused AdamW if the kernel exists AND we're on cuda (it's a CUDA-only fused kernel)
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
# set up DDP (Distributed Data Parallel): one process PER GPU, each running this
# whole script. `torchrun --nproc_per_node=8` launches the 8 processes and sets
# the env vars RANK / LOCAL_RANK / WORLD_SIZE per process.
#   RANK       = global process id across ALL nodes      (0..world_size-1)
#   LOCAL_RANK = process id WITHIN this node -> which GPU (0..gpus_per_node-1)
#   WORLD_SIZE = total number of processes
# Plain `python train_gpt2.py` sets none of these, so ddp=False and we fall
# through to the vanilla single-device path below -- this is what runs on MPS.
import os
import torch.distributed as dist
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

ddp = int(os.environ.get('RANK', -1)) != -1   # are we in a torchrun/DDP run?
if ddp:
    assert torch.cuda.is_available(), "DDP here needs CUDA (NCCL backend)"
    init_process_group(backend='nccl')         # the GPU-to-GPU comm backend
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'          # local rank picks the physical GPU
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0             # only rank 0 logs/checkpoints (avoids 8x prints)
else:
    # vanilla, non-DDP single-device run (your Mac path)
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

# autocast needs the device *type* ("cuda", not "cuda:0"); strip the index
device_type = "cuda" if device.startswith("cuda") else device

# model = GPT.from_pretrained('gpt2')
model = GPT(GPTConfig(vocab_size=50304))   # pad 50257 -> 50304 (next multiple of 64): nicer for kernels
model.to(device)
# JIT-compile the model: fuses ops into fewer kernels -> fewer launches + less
# memory round-tripping (helps on MPS too, since we're bandwidth-bound).
# First step is slow (compilation); speedup shows on later steps.
# NOTE: compile interferes with the HellaSwag eval + generation paths, so it's
# off by default here. Flip to True for a pure training-speed run (no eval/sampling).
use_compile = False
if use_compile:
    model = torch.compile(model)
if ddp:
    # wrap so backward() all-reduces (averages) gradients across all GPUs
    model = DDP(model, device_ids=[ddp_local_rank])
raw_model = model.module if ddp else model   # the unwrapped GPT (for .configure_optimizers etc.)

# -----------------------------------------------------------------------------
import tiktoken
from hellaswag import render_example, iterate_examples
enc = tiktoken.get_encoding('gpt2')

def get_most_likely_row(tokens, mask, logits):
    # HellaSwag: given 4 completions stacked as rows, pick the one with the lowest
    # average cross-entropy on the completion region (where mask==1).
    # evaluate the autoregressive loss at all positions
    shift_logits = (logits[..., :-1, :]).contiguous()
    shift_tokens = (tokens[..., 1:]).contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction='none')
    shift_losses = shift_losses.view(tokens.size(0), -1)
    # now get the average loss just for the completion region (mask == 1, in each row)
    shift_mask = (mask[..., 1:]).contiguous()  # we must shift mask, so start at the last prompt token
    masked_shift_losses = shift_losses * shift_mask
    # sum and divide by the number of 1s in the mask
    sum_loss = masked_shift_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    # now we have a loss for each of the 4 completions; the one with the lowest loss is the pick
    pred_norm = avg_loss.argmin().item()
    return pred_norm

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
    if device == "cuda":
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
def load_tokens(filename):
    # read one pre-tokenized shard (uint16 .npy written by fineweb.py) back as a long tensor
    npt = np.load(filename)
    ptt = torch.tensor(npt, dtype=torch.long)
    return ptt

class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes, split):
        self.B = B
        self.T = T
        self.process_rank = process_rank      # which process am I (0..world_size-1)
        self.num_processes = num_processes    # total processes (GPUs)
        assert split in {'train', 'val'}

        # get the shard filenames for this split (shard 0 = val, 1..99 = train)
        data_root = "/home/ubuntu/xiaohuan-gpt2/edu_fineweb10B"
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
        # go back to shard 0, start of this process's slice (used before each val eval)
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = buf[:-1].view(B, T)   # inputs
        y = buf[1:].view(B, T)    # targets (x shifted by one)
        # stride by ALL processes' batches so each process marches over its own tokens
        self.current_position += B * T * self.num_processes
        # if the next batch would overrun THIS shard, roll to the next shard (wrap around)
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = self.B * self.T * self.process_rank
        return x, y

# -----------------------------------------------------------------------------
# gradient accumulation: simulate a big batch that won't fit in memory by summing
# grads over several small (micro) batches before stepping the optimizer.
total_batch_size = 524288   # 2**19, ~0.5M tokens (GPT-3 small). LOWER THIS on MPS (e.g. 65536)
B = 64                      # micro batch size (what fits on ONE A100; lower if your GPU OOMs,
                            # grad_accum_steps auto-recomputes to keep the 0.5M total batch)
T = 1024                    # sequence length
# the full batch is now shared across all GPUs: each does B*T tokens per micro-step,
# times world_size GPUs, times grad_accum_steps -> total_batch_size.
assert total_batch_size % (B * T * ddp_world_size) == 0, "total_batch_size must be divisible by B*T*ddp_world_size"
grad_accum_steps = total_batch_size // (B * T * ddp_world_size)   # micro-steps per optimizer step
if master_process:
    print(f"total desired batch size: {total_batch_size}")
    print(f"=> gradient accumulation steps: {grad_accum_steps}")

train_loader = DataLoaderLite(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split='train')
val_loader   = DataLoaderLite(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split='val')

torch.set_float32_matmul_precision('high')   # use TF32 for fp32 matmuls (CUDA tensor cores; no-op on MPS)

# create a log dir for the loss/accuracy log file and checkpoints
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "log.txt")
with open(log_file, "w") as f:   # open for writing to clear (truncate) it
    pass

# learning rate schedule: linear warmup, then cosine decay to 10% of max.
# step counts are derived from total_batch_size (~0.5M tokens/step), so they're
# independent of how many GPUs you use.
max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 715      # GPT-3 warms up over 375M tokens: 375e6 / 2**19 ~= 715 steps
max_steps = 19073       # one epoch over FineWeb-10B: 10e9 / 2**19 ~= 19073 steps

def get_lr(it):
    # 1) linear warmup for the first warmup_steps
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    # 2) after max_steps, hold at min_lr
    if it > max_steps:
        return min_lr
    # 3) in between, cosine decay from max_lr down to min_lr
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0
    return min_lr + coeff * (max_lr - min_lr)

# optimize!
# configure_optimizers lives on the raw GPT, not the DDP wrapper -> use raw_model
optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=6e-4, device=device)
for step in range(max_steps):
    t0 = time.time()
    last_step = (step == max_steps - 1)

    # --- every 250 steps: estimate validation loss (overfitting check) ---
    if step % 250 == 0 or last_step:
        model.eval()
        val_loader.reset()                 # always start val from the beginning
        with torch.no_grad():
            val_loss_accum = 0.0
            val_loss_steps = 20            # average over 20 micro-batches
            for _ in range(val_loss_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss = model(x, y)
                loss = loss / val_loss_steps
                val_loss_accum += loss.detach()
        if ddp:
            dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
        if master_process:
            print(f"validation loss: {val_loss_accum.item():.4f}")
            with open(log_file, "a") as f:
                f.write(f"{step} val {val_loss_accum.item():.4f}\n")
            # every 5000 steps (and at the end), checkpoint the raw model
            if step > 0 and (step % 5000 == 0 or last_step):
                checkpoint_path = os.path.join(log_dir, f"model_{step:05d}.pt")
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'config': raw_model.config,
                    'step': step,
                    'val_loss': val_loss_accum.item(),
                }
                torch.save(checkpoint, checkpoint_path)

    # --- every 250 steps: HellaSwag accuracy (a real benchmark) ---
    if (step % 250 == 0 or last_step) and (not use_compile):
        num_correct_norm = 0
        num_total = 0
        for i, example in enumerate(iterate_examples("val")):
            # shard the examples across processes: each does i % world_size == rank
            if i % ddp_world_size != ddp_rank:
                continue
            _, tokens, mask, label = render_example(example)
            tokens = tokens.to(device)
            mask = mask.to(device)
            with torch.no_grad():
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss = model(tokens)
                pred_norm = get_most_likely_row(tokens, mask, logits)
            num_total += 1
            num_correct_norm += int(pred_norm == label)
        # sum the per-process tallies back together
        if ddp:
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
                f.write(f"{step} hella {acc_norm:.4f}\n")

    # --- every 250 steps (skip step 0 = noise): generate sample text ---
    if ((step > 0 and step % 250 == 0) or last_step) and (not use_compile):
        model.eval()
        num_return_sequences = 4
        max_length = 32
        tokens = enc.encode("Hello, I'm a language model,")
        tokens = torch.tensor(tokens, dtype=torch.long)
        tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)
        xgen = tokens.to(device)
        # give each rank its own RNG so the 8 processes print DIFFERENT samples
        sample_rng = torch.Generator(device=device)
        sample_rng.manual_seed(42 + ddp_rank)
        while xgen.size(1) < max_length:
            with torch.no_grad():
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss = model(xgen)       # (B, T, vocab_size)
                logits = logits[:, -1, :]            # last position -> (B, vocab_size)
                probs = F.softmax(logits, dim=-1)
                topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)   # top-50
                ix = torch.multinomial(topk_probs, 1, generator=sample_rng)
                xcol = torch.gather(topk_indices, -1, ix)
                xgen = torch.cat((xgen, xcol), dim=1)
        for i in range(num_return_sequences):
            decoded = enc.decode(xgen[i, :max_length].tolist())
            print(f"rank {ddp_rank} sample {i}: {decoded}")

    # --- the actual training step ---
    model.train()
    optimizer.zero_grad()
    loss_accum = 0.0
    # accumulate grads over grad_accum_steps micro-batches before one optimizer step
    for micro_step in range(grad_accum_steps):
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
        # TWO LEVELS OF AVERAGING:
        # (1) within one GPU: each micro-step contributes 1/grad_accum_steps, so the
        #     summed grads become the MEAN over the full batch (not a sum-of-means).
        loss = loss / grad_accum_steps
        loss_accum += loss.detach()   # just for logging the full-batch loss
        # (2) across GPUs: backward() is where DDP averages grads -- but only on the LAST
        #     micro-step. Earlier micro-steps just add to the local grads (no sync).
        if ddp:
            model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)
        loss.backward()
    if ddp:
        # loss_accum is per-process; average it across GPUs so the logged loss is the true one
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
    # clip the global L2 norm of all gradients to 1.0 (caps freak oversized steps;
    # scales all grads uniformly so direction is preserved). returns the pre-clip norm.
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    # determine and set this step's learning rate (warmup + cosine decay)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    # wait for the GPU to finish the queued kernels before stopping the clock,
    # otherwise we'd only time the async CPU-side enqueue, not the real compute
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    t1 = time.time()
    dt = (t1 - t0) * 1000   # time difference in milliseconds
    # tokens this step = full batch across ALL GPUs = micro-batch * seq-len * accum * world_size
    tokens_processed = train_loader.B * train_loader.T * grad_accum_steps * ddp_world_size
    tokens_per_sec = tokens_processed / (t1 - t0)
    if master_process:
        print(f"step {step:5d}, loss: {loss_accum.item():.6f}, lr: {lr:.4e}, norm: {norm:.4f}, dt: {dt:.2f}ms, tok/sec: {tokens_per_sec:.2f}")
        with open(log_file, "a") as f:
            f.write(f"{step} train {loss_accum.item():.6f}\n")

if ddp:
    destroy_process_group()   # clean shutdown of the comm backend