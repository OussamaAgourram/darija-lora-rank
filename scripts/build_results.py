"""Split the run-level result files into one folder per experiment, and recompute the statistics from them.

Input : results/all_runs/  (run1_*.csv rebuilt from run 1's printed log, run2_*.csv rebuilt from run 2's dump,
                            and the analysis tables run 2 printed)
Output: results/expNN_<name>/*.csv, results/all_runs/cls_merged.csv, results/exp11_verdicts/check_*.csv

The recomputed hypothesis and H4 tables are compared with the tables printed by run 2; the script stops if they differ.

    python scripts/build_results.py
"""
import os, sys, shutil
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from darija import stats
from darija.config import MAIN, SEEDS3

R = os.path.join(ROOT, "results"); A = os.path.join(R, "all_runs")
def out(exp, name, df, index=False):
    os.makedirs(os.path.join(R, exp), exist_ok=True); df.to_csv(os.path.join(R, exp, name), index=index)
def copy(exp, src_name, dst_name=None):
    os.makedirs(os.path.join(R, exp), exist_ok=True)
    shutil.copy(os.path.join(A, src_name), os.path.join(R, exp, dst_name or src_name))

run1, run2 = pd.read_csv(f"{A}/run1_cls_results.csv"), pd.read_csv(f"{A}/run2_cls_results.csv")
rnn1, rnn2 = pd.read_csv(f"{A}/run1_rnn_results.csv"), pd.read_csv(f"{A}/run2_rnn_results.csv")
gen1, gen2 = pd.read_csv(f"{A}/run1_gen_results_arabic_only_provisional.csv"), pd.read_csv(f"{A}/run2_gen_results.csv")
c = stats.merge_runs(run1, run2); c.to_csv(f"{A}/cls_merged.csv", index=False)
qwen = c[(c.task == "myc") & (c.model == MAIN)]
default_gc = lambda x: x.grad_ckpt == (x.method == "QLoRA")
std = qwen[(qwen.batch == 16) & (qwen.epochs == 2) & default_gc(qwen)]
summ = lambda g, by, col="macro_f1": g.groupby(by)[col].agg(mean="mean", sd="std", runs="count").round(4).reset_index()

# exp01: data audit (no training). Tokenizer cost: values printed by run 1 ("Tokenizer cost per model" cell).
copy("exp01_data_audit", "table_audit_emoji_free.csv")
out("exp01_data_audit", "table_tokenizer_cost.csv", pd.DataFrame(
    {"model": ["GPT-2 XL", "Qwen2.5-1.5B"], "arabic_tokens_per_word": [5.82, 2.61], "latin_tokens_per_word": [3.76, 3.05]}))

# exp02: RNN baselines on MYC (run 1 and run 2 ran the same grid; run 2's rows are the ones used in the analysis)
r = pd.concat([rnn1[rnn1.task == "myc"].assign(run="run 1"), rnn2.assign(run="run 2")], ignore_index=True)
out("exp02_rnn_baselines", "rnn_myc_runs.csv", r)
out("exp02_rnn_baselines", "summary_rnn_myc.csv", summ(rnn2, ["arch", "emoji", "train_script", "test_set"]))
copy("exp02_rnn_baselines", "run1_table_B_rnn.csv")

# exp03: emoji control and both training directions (Qwen rank 8, LoRA and QLoRA)
q8 = std[std["rank"] == 8]
out("exp03_emoji_and_transfer", "qwen_r8_runs.csv", q8)
out("exp03_emoji_and_transfer", "summary_qwen_r8.csv", summ(q8, ["method", "emoji", "train_script", "test_set"]))
for f in ("table_directions_with_and_without_emoji.csv", "table_kept_vs_removed.csv", "run1_table_directions.csv", "run1_table_emoji_control.csv"):
    copy("exp03_emoji_and_transfer", f)

# exp04: rank sweep and seed variance (Arabic-trained, batch 16, 2 epochs)
rs = std[std.train_script == "arabic"]
out("exp04_rank_and_seed", "rank_sweep_runs.csv", rs)
out("exp04_rank_and_seed", "summary_rank_sweep.csv", summ(rs, ["method", "emoji", "test_set", "rank"]))
rows = []
for emoji in ("kept", "removed"):
    for te in ("arabic", "latin"):
        s = rs[(rs.method == "LoRA") & (rs.emoji == emoji) & (rs.test_set == te)]
        v = stats.variance_shares(s); sd = s.groupby("rank").macro_f1.std().mean()
        rows.append(dict(emoji=emoji, test_set=te, runs=len(s), seeds=s.seed.nunique(), ranks=s["rank"].nunique(),
                         share_seed=round(v["seed"], 4), share_rank=round(v["rank"], 4), share_rest=round(v["rest"], 4),
                         mean_seed_sd_within_rank=round(sd, 4)))
seedvar = pd.DataFrame(rows); out("exp04_rank_and_seed", "table_seed_vs_rank_variance.csv", seedvar)
copy("exp04_rank_and_seed", "run1_table_A_myc_main.csv")

# exp05: quantization vs gradient checkpointing (rank 8, emoji kept, 3 seeds)
qc = qwen[(qwen["rank"] == 8) & (qwen.batch == 16) & (qwen.epochs == 2) & (qwen.train_script == "arabic") & qwen.seed.isin(SEEDS3)]
out("exp05_quant_checkpointing", "quant_checkpointing_runs.csv", qc[qc.emoji == "kept"])
copy("exp05_quant_checkpointing", "table_quantization_vs_checkpointing_with_and_without_emoji.csv")
copy("exp05_quant_checkpointing", "run1_table_quantization_vs_checkpointing.csv")

# exp06: mini-batch size (rank 8, Arabic-trained)
bb = qwen[(qwen["rank"] == 8) & (qwen.epochs == 2) & (qwen.train_script == "arabic") & default_gc(qwen) & qwen.seed.isin(SEEDS3)]
out("exp06_batch_size", "batch_size_runs.csv", bb)
out("exp06_batch_size", "summary_batch_size.csv", summ(bb, ["method", "emoji", "test_set", "batch"]))
copy("exp06_batch_size", "table_batch_size_with_and_without_emoji.csv"); copy("exp06_batch_size", "run1_table_batch_size.csv")

# exp07: 4 epochs instead of 2 (LoRA, ranks 4 and 32, no emoji, 3 seeds)
ep = qwen[(qwen.method == "LoRA") & (qwen.emoji == "removed") & (qwen.train_script == "arabic") & (qwen.batch == 16) & ~qwen.grad_ckpt
          & qwen["rank"].isin([4, 32]) & qwen.seed.isin(SEEDS3)]
out("exp07_epochs", "epochs_runs.csv", ep); copy("exp07_epochs", "table_convergence.csv")

# exp08: GPT-2 (rank sweep of GPT-2 XL, size scan S/M/L/XL)
g2 = c[(c.task == "myc") & c.model.str.startswith("GPT-2")]
out("exp08_gpt2", "gpt2_runs.csv", g2)
out("exp08_gpt2", "summary_gpt2.csv", summ(g2[default_gc(g2)], ["model", "method", "emoji", "test_set", "rank"]))
copy("exp08_gpt2", "run1_table_gpt2_size_scan.csv")

# exp09: Atlasia learning curve (Qwen ranks 4 and 32, RNN baselines)
at = c[c.task == "atlasia"]; ar = rnn1[rnn1.task == "atlasia"]
out("exp09_atlasia", "atlasia_llm_runs.csv", at); out("exp09_atlasia", "atlasia_rnn_runs.csv", ar)
out("exp09_atlasia", "summary_atlasia.csv", pd.concat([
    summ(at, ["method", "rank", "n_train"]).assign(model="Qwen2.5-1.5B"),
    summ(ar, ["arch", "n_train"]).rename(columns={"arch": "model"})], ignore_index=True))
for f in ("run1_table_atlasia_llm.csv", "run1_table_atlasia_rnn.csv"): copy("exp09_atlasia", f)

# exp10: generation
g = gen2.copy()
for s in ("arabic", "latin"): g[f"perplexity_{s}"] = np.exp(g[f"nll_{s}"]).round(3)
out("exp10_generation", "generation_runs.csv", g)
out("exp10_generation", "generation_run1_arabic_only_provisional.csv", gen1)
cols = [x for x in g.columns if x.startswith(("perplexity_", "chrf_", "script_match_", "nll_"))]
out("exp10_generation", "summary_generation.csv", g.groupby("rank")[cols].agg(["mean", "std"]).round(4), index=True)
copy("exp10_generation", "table_h4_rank_effect.csv")

# exp11: hypothesis verdicts, recomputed from the run files and checked against run 2's printed tables
HT = stats.hypothesis_table(c, rnn2); H4 = stats.h4_table(c, gen2)
out("exp11_verdicts", "table_hypotheses_recomputed.csv", HT.round(4)); out("exp11_verdicts", "table_h4_recomputed.csv", H4.round(4))
for f in ("table_hypotheses_with_and_without_emoji.csv", "run1_table_hypotheses.csv"): copy("exp11_verdicts", f)
ref = pd.read_csv(f"{A}/table_hypotheses_with_and_without_emoji.csv")
k = ["hyp", "emoji", "setting", "comparison"]
m = HT.round(4).merge(ref, on=k, suffixes=("", "_printed"))
dmax = max((m[x] - m[f"{x}_printed"]).abs().max() for x in ("estimate", "ci_low", "ci_high"))
assert len(m) == len(ref) == len(HT) and dmax < 1e-3 and (m.verdict == m.verdict_printed).all(), (len(m), len(ref), len(HT), dmax)
ref4 = pd.read_csv(f"{A}/table_h4_rank_effect.csv"); m4 = H4.round(4).merge(ref4, on=["task", "metric"], suffixes=("", "_printed"))
d4 = max((m4[x] - m4[f"{x}_printed"]).abs().max() for x in ("value_smallest", "value_largest", "eta2"))
assert len(m4) == len(ref4) and d4 < 1e-3, (len(m4), len(ref4), d4)
print(f"hypothesis table: {len(HT)} rows recomputed, max difference from run 2's printed table {dmax:.1e}; verdicts identical")
print(f"H4 table: {len(H4)} rows recomputed, max difference {d4:.1e}")
print(seedvar.to_string(index=False))
print("experiment folders:", sorted(x for x in os.listdir(R) if x.startswith("exp")))
