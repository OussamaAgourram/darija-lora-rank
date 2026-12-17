"""Settings shared by every experiment.

Values are those of the two A100 runs (run 1 notebook, setup cell; run 2 notebook, setup and RUN cells).
Only two things differ from the notebooks: the output folder is a normal folder (no Google Drive mount),
and the Hugging Face model ids can be redirected with the environment variable DARIJA_MODEL_DIR
(used by the CPU smoke test with tiny local models).
"""
import os, random
import numpy as np
import torch

# ---------------- where results are kept ----------------
OUT = os.environ.get("DARIJA_OUT", "outputs")
FIG = f"{OUT}/figures"
MYC_DIR = os.environ.get("DARIJA_MYC_DIR", "data/raw/MYC")          # git clone https://github.com/MouadJb/MYC.git

# ---------------- experiment size (run 1, PROFILE = "full") ----------------
SEED = 42
SEEDS = [42, 1, 2, 3, 4]
SEEDS3 = SEEDS[:3]
RANKS = (4, 8, 16, 32)
BATCH_SIZES = (4, 8, 16, 32, 64)
EPOCHS, LR, BATCH = 2, 2e-4, 16
N_TRAIN_PER_CLASS, N_TEST_PER_CLASS = 1000, 300        # MYC: 2000 train and 600 test comments per script
ATL_SIZES = (500, 1000, 2000, 4000)                    # Atlasia learning curve (training examples)
ATL_TEST_PER_CLASS = 60
GEN_RANKS = (4, 8, 16, 32, 64)                         # run 1 generation ranks; rank 0 = base model without adapter
GEN_N_TRAIN, GEN_MAX_LEN, GEN_NEW_TOKENS = 4000, 256, 64
MARGIN = 0.03                  # differences below 3 macro-F1 points are treated as "no meaningful difference"
RETRY_FAILED = False           # failed runs are always retried; True also retries out-of-memory and nan runs

# ---------------- run 2 (emoji-removed) grid, from its RUN cell ----------------
RUN2 = dict(
    QLORA_SEEDS=SEEDS3,         # QLoRA seeds in the rank sweep (run 1: 5)
    GEN_RANKS=(4, 16, 64),      # generation ranks (replaces run 1's provisional 4, 8, 16, 32, 64)
    GPT2_RANKS=(4, 8, 32),      # GPT-2 XL LoRA ranks (run 1: 4, 8, 16, 32 with LoRA and QLoRA)
    CONV_RANKS=(4, 32),         # convergence check, LoRA
    BATCH_FREE=(4, 16, 64),     # batch sizes without emoji, LoRA (run 1: 4, 8, 16, 32, 64 with LoRA and QLoRA)
    CONV_EPOCHS=4,              # convergence check: epochs instead of 2
)

# ---------------- models ----------------
MODELS = {                     # micro = largest micro-batch; larger batches use gradient accumulation
    "Qwen2.5-1.5B": dict(hf="Qwen/Qwen2.5-1.5B", micro=16),
    "GPT-2 S":  dict(hf="openai-community/gpt2", micro=16),
    "GPT-2 M":  dict(hf="openai-community/gpt2-medium", micro=16),
    "GPT-2 L":  dict(hf="openai-community/gpt2-large", micro=8),
    "GPT-2 XL": dict(hf="openai-community/gpt2-xl", micro=8),
}
MAIN, SECOND = "Qwen2.5-1.5B", "GPT-2 XL"
if os.environ.get("DARIJA_MODEL_DIR"):                 # smoke test: tiny local models instead of the Hub ids
    for _m, _v in MODELS.items():
        _v["hf"] = os.path.join(os.environ["DARIJA_MODEL_DIR"], "qwen-tiny" if _m == MAIN else "gpt2-tiny")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16 = DEVICE == "cuda"                    # fp16 mixed precision on GPU
LOAD_DTYPE = torch.float16 if USE_FP16 else torch.float32


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if DEVICE == "cuda": torch.cuda.manual_seed_all(s)


def set_out(path):
    """Change the output folder (stores, figures) before the stores are opened."""
    global OUT, FIG
    OUT, FIG = path, f"{path}/figures"
    os.makedirs(FIG, exist_ok=True)
