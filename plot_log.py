"""
Plot a training run from log/log.txt, like Karpathy's play.ipynb:
  left:  train loss + val loss, with OpenAI GPT-2 124M's val loss as a red line
  right: HellaSwag accuracy, with GPT-2 124M and GPT-3 124M as reference lines
Saves log/training_curves.png (the box has no screen). Safe to run during training.

Usage:  python plot_log.py            (reads log/log.txt)
        python plot_log.py other/log.txt
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")   # draw to a file, not a window
import matplotlib.pyplot as plt

log_path = sys.argv[1] if len(sys.argv) > 1 else "log/log.txt"
out_path = os.path.join(os.path.dirname(log_path), "training_curves.png")

# reference numbers for the 124M size (same ones Karpathy uses)
loss_baseline = 3.2924     # OpenAI GPT-2 124M val loss on our FineWeb-Edu val shard
hella2_baseline = 0.294463 # OpenAI GPT-2 124M HellaSwag acc_norm
hella3_baseline = 0.337    # GPT-3 124M HellaSwag (paper, zero-shot)

# each line is "<step> <stream> <value>", stream in {train, val, hella}
streams = {}
with open(log_path) as f:
    for line in f:
        parts = line.split()
        if len(parts) != 3:
            continue
        step, stream, value = parts
        streams.setdefault(stream, {})[int(step)] = float(value)

def xy(stream):
    pts = sorted(streams.get(stream, {}).items())
    return [p[0] for p in pts], [p[1] for p in pts]

plt.figure(figsize=(16, 6))

# --- left: loss ---
plt.subplot(121)
xs, ys = xy("train")
if xs:
    plt.plot(xs, ys, label="nanogpt (124M) train loss")
    print(f"Min Train Loss: {min(ys):.4f}  (latest step {xs[-1]})")
xs, ys = xy("val")
if xs:
    plt.plot(xs, ys, label="nanogpt (124M) val loss")
    print(f"Min Validation Loss: {min(ys):.4f}")
plt.axhline(y=loss_baseline, color="r", linestyle="--", label="OpenAI GPT-2 (124M) checkpoint val loss")
plt.xlabel("steps")
plt.ylabel("loss")
plt.yscale("log")
all_losses = xy("train")[1] + xy("val")[1]
if all_losses and min(all_losses) < 4.0:
    plt.ylim(top=4.0)   # zoom in once the loss gets near the interesting range (like Karpathy)
plt.legend()
plt.title("Loss")

# --- right: HellaSwag ---
plt.subplot(122)
xs, ys = xy("hella")
if xs:
    plt.plot(xs, ys, label="nanogpt (124M)")
    print(f"Max Hellaswag eval: {max(ys):.4f}")
plt.axhline(y=hella2_baseline, color="r", linestyle="--", label="OpenAI GPT-2 (124M) checkpoint")
plt.axhline(y=hella3_baseline, color="g", linestyle="--", label="OpenAI GPT-3 (124M) checkpoint")
plt.xlabel("steps")
plt.ylabel("accuracy")
plt.legend()
plt.title("HellaSwag eval")

plt.tight_layout()
plt.savefig(out_path)
print(f"saved {out_path}")
