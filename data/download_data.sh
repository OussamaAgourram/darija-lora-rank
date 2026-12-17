#!/usr/bin/env bash
# Download the three datasets into data/raw/ (not stored in this repository).
#   bash data/download_data.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p raw

# 1. MYC: Moroccan YouTube Corpus (Jbel et al., 2024), sentiment, Arabic and Latin script
if [ ! -d raw/MYC ]; then git clone --depth 1 https://github.com/MouadJb/MYC.git raw/MYC; fi

# 2. Atlasia Moroccan Darija domain classifier (synthetic, 26 topics) and
# 3. Darija-SFT-Mixture (MBZUAI-Paris), first of its two training files
python - <<'PY'
import shutil
from huggingface_hub import hf_hub_download
for repo, fname, target in [
    ("atlasia/moroccan_darija_domain_classifier_dataset", "data/train-00000-of-00001.parquet", "raw/atlasia_train.parquet"),
    ("MBZUAI-Paris/Darija-SFT-Mixture", "data/train-00000-of-00002.parquet", "raw/darija_sft_train_0.parquet"),
]:
    shutil.copy(hf_hub_download(repo, fname, repo_type="dataset"), target)
    print("saved", target)
PY
