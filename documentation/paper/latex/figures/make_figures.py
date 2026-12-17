"""Column-width figures for the IEEE paper, drawn from the repository's result CSVs (no number is typed by hand).
Run from anywhere: python documentation/paper/latex/figures/make_figures.py"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib import font_manager as fm

from pathlib import Path
R = str(Path(__file__).resolve().parents[4] / "results")  # the repository results folder
OUT = str(Path(__file__).resolve().parent)
for f in fm.findSystemFonts():
    if "texgyretermes" in f.lower(): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "TeX Gyre Termes", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.1, "lines.markersize": 3.5, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
W = 3.5
TEAL, ORANGE, BLUE, RED, GREY = "#1b7a6e", "#d98a00", "#1f5fa8", "#b5462a", "#888888"

# ---------- Fig. 1: four train/test directions, emoji kept vs removed ----------
rnn = pd.read_csv(f"{R}/exp02_rnn_baselines/summary_rnn_myc.csv")
q = pd.read_csv(f"{R}/exp03_emoji_and_transfer/table_kept_vs_removed.csv")
dirs = [("arabic", "arabic", "Ar$\\to$Ar"), ("arabic", "latin", "Ar$\\to$La"), ("latin", "latin", "La$\\to$La"), ("latin", "arabic", "La$\\to$Ar")]
models = ["MYC-LSTM", "char-BiLSTM", "Qwen LoRA r=8"]
def val(model, emoji, tr, te):
    if model == "Qwen LoRA r=8":
        r = q[(q.model == "Qwen2.5-1.5B") & (q.method == "LoRA") & (q["rank"] == 8) & (q.train_script == tr)].iloc[0]
        return r[f"mean_{te} ({emoji})"], r[f"std_{te} ({emoji})"]
    r = rnn[(rnn.arch == model) & (rnn.emoji == emoji) & (rnn.train_script == tr) & (rnn.test_set == te)].iloc[0]
    return r["mean"], r["sd"]
fig, axes = plt.subplots(1, 2, figsize=(W, 1.85), sharey=True)
cols = [TEAL, "#9fd0c8", ORANGE, "#f3cf86"]; hatch = ["", "////", "", "////"]
for ax, emoji, title in zip(axes, ["kept", "removed"], ["(a) emoji kept", "(b) emoji removed"]):
    x = np.arange(len(models)); w = 0.2
    for k, (tr, te, lab) in enumerate(dirs):
        m, s = zip(*[val(mo, emoji, tr, te) for mo in models])
        ax.bar(x + (k - 1.5) * w, m, w, yerr=s, color=cols[k], hatch=hatch[k], edgecolor="#333333", linewidth=0.3,
               error_kw=dict(lw=0.5, capsize=1), label=lab)
    ax.axhline(0.5, color=GREY, lw=0.6, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(["MYC-\nLSTM", "char-\nBiLSTM", "Qwen\nLoRA r8"]); ax.set_title(title)
    ax.set_ylim(0.2, 1.02)
axes[0].set_ylabel("macro-F1")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.04), handlelength=1.2, columnspacing=0.8)
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.4)
fig.savefig(f"{OUT}/fig_directions.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig. 2: rank sweep (Qwen, trained on Arabic script) ----------
rs = pd.read_csv(f"{R}/exp04_rank_and_seed/summary_rank_sweep.csv")
lstm_removed = rnn[(rnn.arch == "MYC-LSTM") & (rnn.emoji == "removed") & (rnn.train_script == "arabic")].set_index("test_set")["mean"]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.05), sharey=False)
for ax, te, title in zip(axes, ["arabic", "latin"], ["(a) Arabic-script test", "(b) Latin-script test"]):
    for meth, col, off in [("LoRA", BLUE, -0.04), ("QLoRA", RED, 0.04)]:
        for emoji, ls, mk, fill in [("kept", "--", "o", "none"), ("removed", "-", "o", None)]:
            d = rs[(rs.method == meth) & (rs.emoji == emoji) & (rs.test_set == te)].sort_values("rank")
            xx = np.log2(d["rank"]) + off
            ax.errorbar(xx, d["mean"], yerr=d["sd"], color=col, ls=ls, marker=mk, mfc=fill if fill else col, capsize=1.2, elinewidth=0.6,
                        label=f"{meth}, emoji {emoji}", alpha=0.65 if emoji == "kept" else 1)
    ax.axhline(lstm_removed[te], color="#222222", ls=":", lw=0.9, label="MYC-LSTM, emoji removed")
    ax.axhline(0.5, color=GREY, lw=0.5)
    ax.set_xticks(np.log2([4, 8, 16, 32])); ax.set_xticklabels([4, 8, 16, 32]); ax.set_xlabel("LoRA rank $r$"); ax.set_title(title)
    ax.set_ylim(0.25, 1.02)
axes[0].set_ylabel("macro-F1")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.52, 1.0), handlelength=1.6, columnspacing=0.7, fontsize=6.5)
fig.tight_layout(rect=(0, 0, 1, 0.76), w_pad=0.6)
fig.savefig(f"{OUT}/fig_rank.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig. 3: seed vs rank (no emoji) ----------
runs = pd.read_csv(f"{R}/exp04_rank_and_seed/rank_sweep_runs.csv")
var = pd.read_csv(f"{R}/exp04_rank_and_seed/table_seed_vs_rank_variance.csv")
fig, axes = plt.subplots(1, 2, figsize=(W, 1.9), gridspec_kw=dict(width_ratios=[1, 1.15]))
ax = axes[0]
d = runs[(runs.method == "LoRA") & (runs.emoji == "removed") & (runs.test_set == "latin")]
seedcols = ["#222222", BLUE, RED, TEAL, ORANGE]
for s, c in zip([42, 1, 2, 3, 4], seedcols):
    e = d[d.seed == s].sort_values("rank")
    ax.plot(np.log2(e["rank"]), e["macro_f1"], marker="o", color=c, label=f"seed {s}", lw=0.9, ms=2.8)
ax.axhline(0.5, color=GREY, lw=0.5, ls="--")
ax.set_xticks(np.log2([4, 8, 16, 32])); ax.set_xticklabels([4, 8, 16, 32]); ax.set_xlabel("LoRA rank $r$"); ax.set_ylabel("macro-F1, Latin test")
ax.set_title("(a) per seed, emoji removed")
ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.47), handlelength=0.9, columnspacing=0.5, labelspacing=0.1)
ax = axes[1]
lab = {("kept", "arabic"): "kept, Ar test", ("kept", "latin"): "kept, La test", ("removed", "arabic"): "removed, Ar test", ("removed", "latin"): "removed, La test"}
var = var.iloc[::-1]
y = np.arange(len(var))
ax.barh(y, var.share_seed, color=RED, label="seed", height=0.6)
ax.barh(y, var.share_rank, left=var.share_seed, color=BLUE, label="rank", height=0.6)
ax.barh(y, var.share_rest, left=var.share_seed + var.share_rank, color="#d5d9e0", label="residual", height=0.6)
for yi, (ss, sr) in enumerate(zip(var.share_seed, var.share_rank)):
    ax.text(ss / 2, yi, f"{ss:.0%}", ha="center", va="center", color="white", fontsize=6.5)
ax.set_yticks(y); ax.set_yticklabels([lab[(e, t)] for e, t in zip(var.emoji, var.test_set)], fontsize=6.5)
ax.set_xlim(0, 1); ax.set_xticks([0, .5, 1]); ax.set_xticklabels(["0", "50%", "100%"]); ax.set_title("(b) share of variance, 20 runs")
ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.3, -0.27), handlelength=0.8, columnspacing=0.6)
fig.tight_layout(w_pad=0.5)
fig.savefig(f"{OUT}/fig_seeds.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig. 4: generation ----------
g = pd.read_csv(f"{R}/exp10_generation/generation_runs.csv")
g = g[g["rank"].isin([0, 4, 16, 64])]
agg = g.groupby("rank")[["nll_arabic", "nll_latin", "chrf_arabic", "chrf_latin"]].agg(["mean", "std"])
xs = [0, 1, 2, 3]; xl = ["base", "4", "16", "64"]
fig, axes = plt.subplots(1, 2, figsize=(W, 1.5))
for script, col in [("arabic", TEAL), ("latin", ORANGE)]:
    ppl = np.exp(agg[(f"nll_{script}", "mean")])
    axes[0].plot(xs, ppl.values, marker="o", color=col, label=f"{'Arabic' if script=='arabic' else 'Latin'}-script answers")
    axes[1].errorbar(xs, agg[(f"chrf_{script}", "mean")].values, yerr=agg[(f"chrf_{script}", "std")].fillna(0).values, marker="o", color=col, capsize=1.2, elinewidth=0.6)
axes[0].set_yscale("log"); axes[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); axes[0].set_yticks([2, 5, 10, 20, 50]); axes[0].set_yticklabels(["2", "5", "10", "20", "50"])
axes[0].set_title("(a) perplexity of reference answers"); axes[1].set_title("(b) chrF of greedy answers")
for ax in axes: ax.set_xticks(xs); ax.set_xticklabels(xl); ax.set_xlabel("LoRA rank")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.06))
fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.8)
fig.savefig(f"{OUT}/fig_generation.pdf", bbox_inches="tight"); plt.close(fig)
print("figures written")
