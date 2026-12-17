"""The experiment grids, in the order of the paper. Each function runs the loops of the executed notebooks
(run 1 = emoji kept, run 2 = emoji removed); finished runs are skipped because every run has a key in the result store.

    exp01_data_audit            datasets.prepare_myc / myc_checks / audit_emoji_free / prepare_atlasia (no training)
    exp02_rnn_baselines         MYC-LSTM and char-BiLSTM, both training scripts, emoji kept and removed, 5 seeds
    exp03_emoji_and_transfer    Qwen rank 8: emoji-removed control and training on Latin script
    exp04_rank_and_seed         Qwen rank sweep 4-32, LoRA and QLoRA, 5 seeds (QLoRA 3 without emoji)
    exp05_quant_checkpointing   LoRA/QLoRA x gradient checkpointing on/off, rank 8, 3 seeds
    exp06_batch_size            mini-batch 4-64, rank 8, 3 seeds
    exp07_epochs                4 epochs instead of 2, ranks 4 and 32, no emoji, 3 seeds
    exp08_gpt2                  GPT-2 XL rank sweep and GPT-2 S/M/L/XL size scan, 3 seeds
    exp09_atlasia               Atlasia learning curve: Qwen ranks 4 and 32, and both RNN baselines, 3 seeds
    exp10_generation            instruction tuning on Darija-SFT-Mixture: base model and LoRA ranks, 3 seeds
"""
from .config import *
from .rnn import run_rnn
from .lora_cls import run_cls
from .generation import run_gen

QLORA_SEEDS, GPT2_RANKS, CONV_RANKS = RUN2["QLORA_SEEDS"], RUN2["GPT2_RANKS"], RUN2["CONV_RANKS"]
BATCH_FREE, CONV_EPOCHS = RUN2["BATCH_FREE"], RUN2["CONV_EPOCHS"]


def exp02_rnn_baselines():
    """Run 1 'Baselines' cell (MYC part); run 2 Part 1 repeats the same loop."""
    for seed in SEEDS:                                          # MYC: both directions, emoji kept and removed
        for arch in ("MYC-LSTM", "char-BiLSTM"):
            for emoji in ("kept", "removed"):
                for tr_s in ("arabic", "latin"):
                    run_rnn(arch, "myc", tr_s, emoji, seed)


def exp03_emoji_and_transfer(emoji_run="both"):
    """Run 1: 1.4 emoji-removed control and 1.5 training on Latin script. Run 2: Part 3 (Latin script without emoji,
    plus the three emoji-kept runs whose printed output was lost)."""
    if emoji_run in ("both", "kept"):
        for seed in SEEDS:
            for q in (False, True):
                run_cls(8, q, seed, emoji="removed")
        for seed in SEEDS:
            for q in (False, True):
                run_cls(8, q, seed, train_script="latin")
    if emoji_run in ("both", "removed"):
        for seed in SEEDS:
            run_cls(8, False, seed, train_script="latin", emoji="removed")
        run_cls(8, False, 42, train_script="latin"); run_cls(8, True, 42, train_script="latin"); run_cls(8, False, 1, train_script="latin")


def exp04_rank_and_seed(emoji="kept"):
    """Run 1 Stage 1 main grid (emoji kept); run 2 Part 2 (emoji removed, QLoRA with 3 seeds)."""
    if emoji == "kept":
        for seed in SEEDS:
            for r_ in RANKS:
                for q in (False, True):
                    run_cls(r_, q, seed)
    else:
        for seed in SEEDS:
            for r_ in RANKS:
                run_cls(r_, False, seed, emoji="removed")
                if seed in QLORA_SEEDS: run_cls(r_, True, seed, emoji="removed")


def exp05_quant_checkpointing(emoji="kept"):
    """Run 1 Stage 1.2 (emoji kept). Run 2 Part 8 holds the same loop without emoji but was switched off."""
    for seed in SEEDS3:
        for q in (False, True):
            for g_ in (False, True):
                run_cls(8, q, seed, grad_ckpt=g_, emoji=emoji)


def exp06_batch_size(emoji="kept"):
    """Run 1 Stage 1.3 (emoji kept, LoRA and QLoRA, 5 sizes); run 2 Part 7 (emoji removed, LoRA, 3 sizes)."""
    if emoji == "kept":
        for seed in SEEDS3:
            for b_ in BATCH_SIZES:
                for q in (False, True):
                    run_cls(8, q, seed, batch=b_)
    else:
        for seed in SEEDS3:
            for b_ in BATCH_FREE:
                run_cls(8, False, seed, batch=b_, emoji="removed")


def exp07_epochs():
    """Run 2 Part 6: convergence check, LoRA ranks 4 and 32 trained for 4 epochs without emoji."""
    for seed in SEEDS3:
        for r_ in CONV_RANKS:
            run_cls(r_, False, seed, emoji="removed", epochs=CONV_EPOCHS)


def exp08_gpt2(emoji="kept"):
    """Run 1 Stage 4 (emoji kept); run 2 Part 5 (emoji removed)."""
    if emoji == "kept":
        for seed in SEEDS3:
            for r_ in RANKS:
                for q in (False, True):
                    run_cls(r_, q, seed, m=SECOND)
            for q in (False, True):
                run_cls(8, q, seed, m=SECOND, emoji="removed")
        for seed in SEEDS3:
            for m in ("GPT-2 S", "GPT-2 M", "GPT-2 L", "GPT-2 XL"):
                run_cls(8, False, seed, m=m)
    else:
        for seed in SEEDS3:
            for r_ in GPT2_RANKS:
                run_cls(r_, False, seed, m=SECOND, emoji="removed")
        for seed in SEEDS3:
            for m in ("GPT-2 S", "GPT-2 M", "GPT-2 L", "GPT-2 XL"):
                run_cls(8, False, seed, m=m, emoji="removed")


def exp09_atlasia():
    """Run 1 Stage 2 (Qwen learning curve) and the Atlasia part of the 'Baselines' cell (RNNs)."""
    for seed in SEEDS3:
        for n in ATL_SIZES:
            for r_ in (4, 32):
                run_cls(r_, False, seed, task="atlasia", train_script="all", n_train=n)
                if n in (ATL_SIZES[0], ATL_SIZES[-1]):
                    run_cls(r_, True, seed, task="atlasia", train_script="all", n_train=n)
    for seed in SEEDS3:                                         # Atlasia learning curve
        for arch in ("MYC-LSTM", "char-BiLSTM"):
            for n in ATL_SIZES:
                run_rnn(arch, "atlasia", "arabic", "kept", seed, n_train=n)


def exp10_generation(ranks=RUN2["GEN_RANKS"]):
    """Run 2 Part 4: base model, then LoRA ranks 4, 16, 64 with 3 seeds (run 1 used ranks 4-64 on Arabic only)."""
    run_gen(0)                                     # base model, no adapter
    for seed in SEEDS3:
        for r_ in ranks:
            run_gen(r_, seed)
