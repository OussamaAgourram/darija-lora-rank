"""Command line entry point: prepare the data an experiment needs, open the result stores, run its grid.

Examples (from the repository root, with src/ on PYTHONPATH):
    python -m darija.run exp02_rnn_baselines
    python -m darija.run exp04_rank_and_seed --emoji removed --out outputs/run2
    python -m darija.run exp09_atlasia --atlasia data/raw/atlasia_train.parquet
    python -m darija.run exp10_generation --sft data/raw/darija_sft_train_0.parquet

Results are appended to <out>/cls_results.csv, rnn_results.csv and gen_results.csv; finished runs are skipped, so an
interrupted run can be restarted with the same command. The LLM experiments need a CUDA GPU (QLoRA runs are skipped on CPU).
"""
import argparse
from . import config, experiments as E
from .store import open_stores
from .datasets import prepare_myc, myc_checks, audit_emoji_free, prepare_atlasia
from .generation import prepare_sft

EXPERIMENTS = {
    "exp02_rnn_baselines": lambda a: E.exp02_rnn_baselines(),
    "exp03_emoji_and_transfer": lambda a: E.exp03_emoji_and_transfer(a.emoji),
    "exp04_rank_and_seed": lambda a: E.exp04_rank_and_seed(a.emoji),
    "exp05_quant_checkpointing": lambda a: E.exp05_quant_checkpointing(a.emoji),
    "exp06_batch_size": lambda a: E.exp06_batch_size(a.emoji),
    "exp07_epochs": lambda a: E.exp07_epochs(),
    "exp08_gpt2": lambda a: E.exp08_gpt2(a.emoji),
    "exp09_atlasia": lambda a: E.exp09_atlasia(),
    "exp10_generation": lambda a: E.exp10_generation(),
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=["exp01_data_audit", *EXPERIMENTS])
    p.add_argument("--emoji", default="kept", choices=["kept", "removed", "both"], help="emoji condition (run 1 = kept, run 2 = removed)")
    p.add_argument("--out", default=config.OUT, help="folder for the result CSVs")
    p.add_argument("--myc", default=config.MYC_DIR, help="folder of the cloned MYC repository")
    p.add_argument("--atlasia", default=None, help="local Atlasia parquet (downloaded from the Hub if omitted)")
    p.add_argument("--sft", default=None, help="local Darija-SFT-Mixture parquet (downloaded from the Hub if omitted)")
    a = p.parse_args(argv)
    print(open_stores(a.out))
    config.seed_all(config.SEED)
    if a.experiment == "exp09_atlasia":
        prepare_myc(a.myc, verbose=False)          # stop words and script detection come from MYC
        prepare_atlasia(a.atlasia)
    elif a.experiment == "exp10_generation":
        prepare_sft(a.sft)
    else:
        prepare_myc(a.myc, verbose=a.experiment == "exp01_data_audit")
    if a.experiment == "exp01_data_audit":
        myc_checks(); audit_emoji_free()
        return
    EXPERIMENTS[a.experiment](a)


if __name__ == "__main__":
    main()
