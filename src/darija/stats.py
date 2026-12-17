"""Statistics and hypothesis verdicts (run 2 cells "Hypothesis verdicts, with and without emoji" and "H4").

Every comparison uses 5 (or 3) seeds per setting: Welch 95% confidence intervals for differences, t intervals for means,
a least-squares slope of macro-F1 on log2(rank) ("per doubling"), one-way ANOVA and eta squared across ranks.
A difference whose whole interval lies inside +-MARGIN (0.03) is "no meaningful difference".
The functions take the result tables as arguments, so they can be run on the CSVs in results/.
"""
import math
import numpy as np, pandas as pd
from scipy import stats
from .config import *

CONV_EPOCHS = RUN2["CONV_EPOCHS"]


def merge_runs(run1, run2):
    """All LLM classification rows: run 1 rows whose key was not re-run in run 2, then every run-2 row
    (the rule of run 2's all_cls(): a re-run replaces the first run's row)."""
    run1 = run1.copy(); run2 = run2.copy()
    for c_ in (run1, run2):
        c_["grad_ckpt"] = c_.grad_ckpt.astype(bool)
        if "epochs" not in c_: c_["epochs"] = EPOCHS
        c_["epochs"] = c_.epochs.fillna(EPOCHS).astype(int)
    f = run1[~run1.key.isin(set(run2.key))]
    return pd.concat([f.assign(source="run 1"), run2.assign(source="run 2")], ignore_index=True)


def grid(emoji, m=None, epochs=None, train_script="arabic", batch=None, c=None):
    """one condition of the main design: MYC, batch 16, 2 epochs, each method's default checkpointing"""
    m, epochs, batch = m or MAIN, epochs or EPOCHS, batch or BATCH
    s = c[(c.task == "myc") & (c.model == m) & (c.emoji == emoji) & (c.train_script == train_script) & (c.batch == batch) & (c.epochs == epochs)]
    return s[s.grad_ckpt == (s.method == "QLoRA")]

def diff_ci(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2: return np.nan, np.nan, np.nan
    d_ = a.mean() - b.mean(); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = math.sqrt(va + vb)
    if se == 0: return d_, d_, d_
    dfree = (va + vb) ** 2 / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1)); h = stats.t.ppf(0.975, dfree) * se
    return d_, d_ - h, d_ + h
def mean_ci(a):
    a = np.asarray(a, float)
    if len(a) < 2: return np.nan, np.nan, np.nan
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a)); return a.mean(), a.mean() - h, a.mean() + h
def verdict(lo, hi, m=MARGIN):
    if np.isnan(lo): return "not enough runs"
    if -m <= lo and hi <= m: return "no meaningful difference"
    if lo > m or hi < -m: return "meaningful difference"
    return "inconclusive"
def slope_per_doubling(s):
    if s["rank"].nunique() < 3 or len(s) < 4: return np.nan, np.nan, np.nan, np.nan
    lr = stats.linregress(np.log2(s["rank"]), s.macro_f1); h = stats.t.ppf(0.975, len(s) - 2) * lr.stderr
    return lr.slope, lr.slope - h, lr.slope + h, lr.pvalue


def hypothesis_table(c, rnn):
    """H1 (rank), H2 (QLoRA - LoRA) and H3 (transfer and emoji) estimates with 95% intervals, for both emoji conditions.
    c: merged LLM classification rows (merge_runs); rnn: RNN baseline rows."""
    H = []
    for emoji in ("kept", "removed"):
        for m_ in (MAIN, SECOND):
            for ep in (EPOCHS, CONV_EPOCHS):
                if m_ == SECOND and ep != EPOCHS: continue
                g = grid(emoji, m_, ep, c=c)
                for method in ("LoRA", "QLoRA"):
                    for te in ("arabic", "latin"):
                        s = g[(g.method == method) & (g.test_set == te)]
                        if s["rank"].nunique() < 2: continue
                        d_, l_, h_ = diff_ci(s[s["rank"] == s["rank"].max()].macro_f1, s[s["rank"] == s["rank"].min()].macro_f1)
                        sl, sl_lo, sl_hi, sl_p = slope_per_doubling(s)
                        groups = [s[s["rank"] == r_].macro_f1.values for r_ in sorted(s["rank"].unique())]
                        p_an = stats.f_oneway(*groups).pvalue if all(len(x) > 1 for x in groups) else np.nan
                        H.append(dict(hyp="H1", emoji=emoji, setting=f"{m_} {method} {ep} ep, test {te}", comparison=f"rank {s['rank'].max()} − rank {s['rank'].min()}",
                                      estimate=d_, ci_low=l_, ci_high=h_, verdict=verdict(l_, h_), slope_per_doubling=sl, slope_ci=f"[{sl_lo:.3f}, {sl_hi:.3f}]", anova_p=p_an,
                                      runs=len(s)))
            g = grid(emoji, m_, c=c)
            for r_ in RANKS:
                for te in ("arabic", "latin"):
                    s = g[(g["rank"] == r_) & (g.test_set == te)]
                    d_, l_, h_ = diff_ci(s[s.method == "QLoRA"].macro_f1, s[s.method == "LoRA"].macro_f1)
                    if not np.isnan(d_): H.append(dict(hyp="H2", emoji=emoji, setting=f"{m_} r={r_}, test {te}", comparison="QLoRA − LoRA", estimate=d_, ci_low=l_, ci_high=h_, verdict=verdict(l_, h_), runs=len(s)))
        # H3
        for m_ in (MAIN, SECOND):
            for method in ("LoRA", "QLoRA"):
                for tr_s, te in (("arabic", "latin"), ("latin", "arabic")):
                    s = grid(emoji, m_, train_script=tr_s, c=c); v = s[(s.method == method) & (s["rank"] == 8) & (s.test_set == te)].macro_f1
                    mu, lo, hi = mean_ci(v)
                    if not np.isnan(mu):
                        H.append(dict(hyp="H3", emoji=emoji, setting=f"{m_} {method} r=8, {tr_s}→{te}", comparison="other-script F1 − 0.5", estimate=mu - 0.5, ci_low=lo - 0.5, ci_high=hi - 0.5,
                                      verdict="transfers" if lo - 0.5 > MARGIN else ("no transfer" if hi - 0.5 < MARGIN else "unclear"), runs=len(v)))
                    if len(rnn):
                        for arch in ("MYC-LSTM", "char-BiLSTM"):
                            b_ = rnn[(rnn.arch == arch) & (rnn.emoji == emoji) & (rnn.train_script == tr_s) & (rnn.test_set == te)].macro_f1
                            d_, l_, h_ = diff_ci(v, b_)
                            if not np.isnan(d_): H.append(dict(hyp="H3", emoji=emoji, setting=f"{m_} {method} r=8, {tr_s}→{te}", comparison=f"LLM − {arch}", estimate=d_, ci_low=l_, ci_high=h_, verdict=verdict(l_, h_), runs=len(v)))
    for m_ in (MAIN, SECOND):
        for method in ("LoRA", "QLoRA"):
            for te in ("arabic", "latin"):
                k_ = grid("kept", m_, c=c); r_ = grid("removed", m_, c=c)
                a = r_[(r_.method == method) & (r_["rank"] == 8) & (r_.test_set == te)].macro_f1; b = k_[(k_.method == method) & (k_["rank"] == 8) & (k_.test_set == te)].macro_f1
                d_, l_, h_ = diff_ci(a, b)
                if not np.isnan(d_): H.append(dict(hyp="H3", emoji="both", setting=f"{m_} {method} r=8, arabic→{te}", comparison="removed − kept", estimate=d_, ci_low=l_, ci_high=h_, verdict=verdict(l_, h_), runs=len(a)))
    HT = pd.DataFrame(H)
    return HT

def eta2(groups):
    groups = [np.asarray(g, float) for g in groups if len(g) > 0]
    if len(groups) < 2: return np.nan, np.nan
    allv = np.concatenate(groups); ss_t = ((allv - allv.mean()) ** 2).sum()
    ss_b = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
    p = stats.f_oneway(*groups).pvalue if all(len(g) > 1 for g in groups) else np.nan
    return (ss_b / ss_t if ss_t > 0 else 0.0), p

def h4_table(c, gdf):
    """Rank effect in classification vs generation: change from the smallest to the largest rank, share of the gain
    already reached at the smallest rank, eta squared and ANOVA p. gdf: generation rows (rank 0 = base model)."""
    rows = []
    for emoji in ("kept", "removed"):
        g = grid(emoji, c=c)
        for method in ("LoRA", "QLoRA"):
            for te in ("arabic", "latin"):
                s = g[(g.method == method) & (g.test_set == te)]
                if s["rank"].nunique() < 2: continue
                means = s.groupby("rank").macro_f1.mean().sort_index(); e, p = eta2([s[s["rank"] == r_].macro_f1 for r_ in means.index])
                start, best = 0.5, means.max()
                rows.append(dict(task=f"classification, emoji {emoji}", metric=f"{method} macro-F1, {te} test", smallest_rank=means.index.min(), largest_rank=means.index.max(),
                                 value_smallest=means.iloc[0], value_largest=means.iloc[-1], change=means.iloc[-1] - means.iloc[0],
                                 share_of_gain_at_smallest_rank=(means.iloc[0] - start) / (best - start) if best > start else np.nan, eta2=e, anova_p=p))
    if len(gdf):
        g_ = gdf[gdf["rank"] > 0]; base_row = gdf[gdf["rank"] == 0]
        for col in [x for x in gdf.columns if x.startswith(("nll_", "chrf_", "script_match_"))]:
            means = g_.groupby("rank")[col].mean().sort_index(); e, p = eta2([g_[g_["rank"] == r_][col].dropna() for r_ in means.index])
            start = float(base_row[col].iloc[0]) if len(base_row) else np.nan; lower_better = col.startswith("nll_")
            best = means.min() if lower_better else means.max()
            share = (start - means.iloc[0]) / (start - best) if lower_better else (means.iloc[0] - start) / (best - start)
            rows.append(dict(task="generation", metric=col, smallest_rank=means.index.min(), largest_rank=means.index.max(), value_smallest=means.iloc[0],
                             value_largest=means.iloc[-1], change=means.iloc[-1] - means.iloc[0], share_of_gain_at_smallest_rank=share, eta2=e, anova_p=p))
        for s in [x[4:] for x in gdf.columns if x.startswith("nll_")]:
            nl = g_.groupby("rank")[f"nll_{s}"].mean()
            print(f"{s} script: perplexity base {math.exp(base_row[f'nll_{s}'].iloc[0]):.1f} -> rank {nl.index.min()} {math.exp(nl.iloc[0]):.1f} -> rank {nl.index.max()} {math.exp(nl.iloc[-1]):.1f}")
    return pd.DataFrame(rows)


def variance_shares(s):
    """Two-way decomposition of macro-F1 over seed x rank (one run per cell): shares of the total sum of squares
    explained by the seed, by the rank, and the rest. Used for the seed-vs-rank figure."""
    y = s.macro_f1.to_numpy(float); mu = y.mean(); ss_t = ((y - mu) ** 2).sum()
    ss_seed = s.groupby("seed").macro_f1.apply(lambda v: len(v) * (v.mean() - mu) ** 2).sum()
    ss_rank = s.groupby("rank").macro_f1.apply(lambda v: len(v) * (v.mean() - mu) ** 2).sum()
    return dict(seed=ss_seed / ss_t, rank=ss_rank / ss_t, rest=1 - (ss_seed + ss_rank) / ss_t)
