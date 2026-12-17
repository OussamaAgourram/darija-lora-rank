"""Rebuild run 1's result CSVs from the lines its notebook printed.

Run 1 (A100 40GB, emoji kept) wrote its CSVs to the Colab runtime, which was lost (Google Drive could not be mounted).
Every run printed one line with its settings and scores, so the rows are rebuilt from those lines.
Not recoverable this way: accuracy (only macro-F1 was printed), max_len, per-comment predictions, and the exact trainable
parameter count (rebuilt from the per-rank counts printed in the notebook's Table A, which scale linearly with rank).

    python scripts/recover_run1_from_notebook_log.py notebooks/full_runs/run1_a100_emoji_kept.ipynb results/all_runs
"""
import re, os, sys, json, nbformat, pandas as pd, numpy as np

NB, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
nb = nbformat.read(NB, as_version=4)
lines = []
for c in nb.cells:
    if c.cell_type != "code": continue
    for o in c.get("outputs", []):
        if o.output_type == "stream": lines += o.text.splitlines()

# ---------------- LLM classification ----------------
CLS_RE = re.compile(r"^(myc|atlasia)\s+(Qwen2\.5-1\.5B|GPT-2 (?:S|M|L|XL))\s+(LoRA|QLoRA)\s+r=(\d+)\s+s=(\d+)\s+b=(\d+)\s+gc=(\d)\s+(kept|removed)\s+(\w+)\s+n=\s*(\d+) \| loss ([\d.]+) -> ([\d.]+) \| (.*?) \|\s+(\d+)s \|\s+([\d.]+) GB")
rows = []
ATL_N = {494: 500, 988: 1000, 1976: 2000, 3978: 4000}
for ln in lines:
    m = CLS_RE.match(ln)
    if not m: continue
    task, model, method, rank, seed, batch, gc_, emoji, tr_s, n, l1, l2, scores, tt, gb = m.groups()
    rank, seed, batch, n = int(rank), int(seed), int(batch), int(n)
    n_key = ATL_N.get(n) if task == "atlasia" else None
    key = f"{task}|{model}|{method}|r{rank}|s{seed}|{tr_s}|b{batch}|gc{gc_}|{emoji}|n{n_key}"
    for te, f1 in re.findall(r"(\w+) F1 ([\d.]+)", scores):
        rows.append(dict(key=key, status="ok", error="", task=task, model=model, method=method, rank=rank, seed=seed, train_script=tr_s,
                         test_set=te, batch=batch, grad_ckpt=bool(int(gc_)), emoji=emoji, n_train=n, max_len=np.nan, acc=np.nan,
                         macro_f1=float(f1), loss_ep1=float(l1), loss_last=float(l2), train_time_s=float(tt), peak_gpu_gb=float(gb),
                         trainable_params=np.nan))
cls = pd.DataFrame(rows).drop_duplicates(["key", "test_set"], keep="last")
# trainable parameters: LoRA on all linear layers scales linearly with rank (values printed in Table A)
TP = {"Qwen2.5-1.5B": 4.619264e6 / 4, "GPT-2 XL": 4.918e6 / 4, "GPT-2 L": 5.901e6 / 8, "GPT-2 M": 3.148e6 / 8, "GPT-2 S": 1.181e6 / 8}
cls["trainable_params"] = [TP[m] * r for m, r in zip(cls.model, cls["rank"])]
cls.to_csv(f"{OUT}/run1_cls_results.csv", index=False)

# ---------------- RNN ----------------
RNN_RE = re.compile(r"^(MYC-LSTM|char-BiLSTM)\s+(myc|atlasia)\s+train=(\w+)\s+(kept|removed)\s+n=\s*(\d+) seed=(\d+)\s*\| epoch\s+(\d+) \| (.*?) \|\s+(\d+)s")
rows = []
for ln in lines:
    m = RNN_RE.match(ln)
    if not m: continue
    arch, task, tr_s, emoji, n, seed, ep, scores, tt = m.groups()
    n, seed = int(n), int(seed); n_key = ATL_N.get(n) if task == "atlasia" else None
    key = f"{arch}|{task}|{tr_s}|{emoji}|n{n_key}|s{seed}"
    for te, f1 in re.findall(r"(\w+) F1 ([\d.]+)", scores):
        rows.append(dict(key=key, status="ok", arch=arch, task=task, train_script=tr_s, test_set=te, emoji=emoji, seed=seed, n_train=n,
                         acc=np.nan, macro_f1=float(f1), best_epoch=int(ep), train_time_s=float(tt), params=np.nan, unknown_share=np.nan, pretrained_vectors=np.nan))
rnn = pd.DataFrame(rows).drop_duplicates(["key", "test_set"], keep="last"); rnn.to_csv(f"{OUT}/run1_rnn_results.csv", index=False)

# ---------------- generation (first run, Arabic only) ----------------
GEN_RE = re.compile(r"^gen (Qwen2\.5-1\.5B) r=(\d+)\s+s=(\d+)\s+\| (.*?) \|\s+(\d+)s")
rows = []
for ln in lines:
    m = GEN_RE.match(ln)
    if not m: continue
    mod, rank, seed, mets, tt = m.groups()
    r = dict(key=f"gen|{mod}|r{rank}|s{seed}|n4000", status="ok", model=mod, rank=int(rank), seed=int(seed), n_train=4000, train_time_s=float(tt))
    for k, v in re.findall(r"(\w+) ([\d.]+)", mets): r[k] = float(v)
    rows.append(r)
gen = pd.DataFrame(rows); gen.to_csv(f"{OUT}/run1_gen_results_arabic_only_provisional.csv", index=False)

print("classification rows", len(cls), "runs", cls.key.nunique())
print(cls.groupby(["task", "model", "method"]).key.nunique().to_string())
print("rnn rows", len(rnn), "runs", rnn.key.nunique(), "| gen runs", len(gen))
rev = cls[(cls.train_script == "latin")].drop_duplicates("key")
print("reverse-direction runs found:", sorted(zip(rev.method, rev.seed)))
