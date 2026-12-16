#!/bin/bash
# One-time setup for a fresh Lambda instance.
# Everything that must survive termination lives on the Lambda filesystem
# (/lambda/nfs/xiaohuan-gpt2): the FineWeb shards, this repo, and the GitHub
# deploy key. This script redoes the few things a new instance loses.
#
# Usage (on a new instance launched in us-midwest-1 with xiaohuan-gpt2 attached):
#   bash ~/xiaohuan-gpt2/gpt/setup.sh
set -e

FS=/lambda/nfs/xiaohuan-gpt2

if [ ! -d "$FS" ]; then
    echo "ERROR: $FS not found. Launch the instance with the xiaohuan-gpt2 filesystem attached (region us-midwest-1)."
    exit 1
fi

# 1. Shortcut ~/xiaohuan-gpt2 -> filesystem (Lambda usually creates it; the training code uses this path)
[ -e ~/xiaohuan-gpt2 ] || ln -s "$FS" ~/xiaohuan-gpt2

# 2. Python packages that the box's PyTorch install doesn't include
pip install -q tiktoken transformers

# 3. GitHub deploy key, so this box can push to github.com/xiaohuan1234/gpt
mkdir -p ~/.ssh && chmod 700 ~/.ssh
cp "$FS/.secrets/github_gpt" ~/.ssh/github_gpt
chmod 600 ~/.ssh/github_gpt
if ! grep -q "IdentityFile ~/.ssh/github_gpt" ~/.ssh/config 2>/dev/null; then
    printf "Host github.com\n  IdentityFile ~/.ssh/github_gpt\n  IdentitiesOnly yes\n" >> ~/.ssh/config
fi
chmod 600 ~/.ssh/config
ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null

# 4. Checks
echo "--- checks ---"
echo "shards: $(ls "$FS/edu_fineweb10B" | wc -l) (expect 100)"
python -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
ssh -T git@github.com 2>&1 | head -1 || true
echo "Done. Open folder: /home/ubuntu/xiaohuan-gpt2/gpt"
