"""Redraw the final figures (presentation and paper) from the result files in results/.

Each figure is written to the experiment folder it belongs to, as results/expNN_<name>/figures/final_<figure>.png.

    python scripts/make_figures.py
"""
import os, re, sys
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib import font_manager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from darija import stats
R = os.path.join(ROOT, "results")
INK, GREY, LORA, QLORA, AR, LAT, ACC = "#14213D", "#8A96A6", "#0072B2", "#D55E00", "#2E8B7E", "#E69F00", "#B5451B"
FONT = "Inter" if any("Inter" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 17, "axes.edgecolor": "#9AA8B8", "axes.labelcolor": INK,
                     "xtick.color": "#44505F", "ytick.color": "#44505F", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 19, "axes.titleweight": "semibold", "axes.titlecolor": INK, "legend.frameon": False,
                     "axes.grid": True, "grid.color": "#E3E7EC", "grid.linewidth": 1, "figure.facecolor": "white"})

c = pd.read_csv(f"{R}/all_runs/cls_merged.csv")
rnn = pd.read_csv(f"{R}/all_runs/run2_rnn_results.csv")
gen = pd.read_csv(f"{R}/all_runs/run2_gen_results.csv")
H = pd.read_csv(f"{R}/all_runs/table_hypotheses_with_and_without_emoji.csv")
WHERE = {"rank_both": "exp04_rank_and_seed", "slopes": "exp04_rank_and_seed", "seeds": "exp04_rank_and_seed",
         "directions": "exp03_emoji_and_transfer", "convergence": "exp07_epochs", "batch_both": "exp06_batch_size",
         "cost": "exp05_quant_checkpointing", "gpt2_both": "exp08_gpt2", "generation": "exp10_generation"}

def std_runs(model="Qwen2.5-1.5B", method="LoRA", train="arabic", batch=16, epochs=2):
    g = c[(c.task == "myc") & (c.model == model) & (c.method == method) & (c.train_script == train) & (c.batch == batch) & (c.epochs == epochs)]
    return g[g.grad_ckpt == (method == "QLoRA")]

def rnn_mean(arch, emoji, train, test):
    return rnn[(rnn.arch == arch) & (rnn.emoji == emoji) & (rnn.train_script == train) & (rnn.test_set == test)].macro_f1.mean()

def save(fig, name):
    d = os.path.join(R, WHERE[name], "figures"); os.makedirs(d, exist_ok=True)
    fig.savefig(f"{d}/final_{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.08); plt.close(fig)

RX = {4: 0, 8: 1, 16: 2, 32: 3, 64: 4}

# ---------- F1: Qwen rank sweep, kept vs removed ----------
fig, axes = plt.subplots(1, 2, figsize=(16.6, 5.3), sharey=True)
for ax, te, ttl in zip(axes, ["arabic", "latin"], ["Arabic-script test (same script)", "Latin-script test (other script)"]):
    for method, col, dx in [("LoRA", LORA, -0.06), ("QLoRA", QLORA, 0.06)]:
        g = std_runs(method=method)
        g = g[g.test_set == te]
        for emoji, ls, mfc, alpha in [("kept", "--", "white", 0.45), ("removed", "-", None, 1)]:
            s = g[g.emoji == emoji].groupby("rank").macro_f1.agg(["mean", "std"])
            x = np.array([RX[r] for r in s.index]) + dx
            ax.errorbar(x, s["mean"], yerr=s["std"], color=col, ls=ls, marker="o", ms=9, lw=2.6, capsize=4,
                        mfc=mfc or col, mew=2, alpha=alpha)
    for v, lab in [(rnn_mean("MYC-LSTM", "removed", "arabic", te), "MYC-LSTM, no emoji")]:
        ax.axhline(v, color=INK, ls=":", lw=2.2); ax.text(3.32, v + 0.012, lab, ha="right", va="bottom", fontsize=15, color=INK)
    ax.axhline(0.5, color=GREY, lw=1.5); ax.text(-0.25, 0.512, "chance", fontsize=15, color=GREY)
    ax.set_xticks(range(4)); ax.set_xticklabels(["4", "8", "16", "32"]); ax.set_xlabel("LoRA rank r"); ax.set_title(ttl, loc="left")
    ax.set_xlim(-0.35, 3.4); ax.set_ylim(0.28, 1.03)
axes[0].set_ylabel("macro-F1")
h = [Line2D([], [], color=LORA, ls="--", marker="o", mfc="white", lw=2.4, alpha=.5, label="LoRA, emoji kept"),
     Line2D([], [], color=QLORA, ls="--", marker="o", mfc="white", lw=2.4, alpha=.5, label="QLoRA, emoji kept"),
     Line2D([], [], color=LORA, marker="o", lw=2.6, label="LoRA, emoji removed"),
     Line2D([], [], color=QLORA, marker="o", lw=2.6, label="QLoRA, emoji removed")]
fig.legend(handles=h, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=16)
fig.tight_layout(); save(fig, "rank_both")

# ---------- F2: slope per doubling (forest) ----------
P = H[(H.hyp == "H1") & H.slope_per_doubling.notna() & H.setting.str.contains("2 ep")].copy()
def parse(s): a, b = re.findall(r"-?\d+\.\d+", s); return float(a), float(b)
P[["lo", "hi"]] = P.slope_ci.apply(lambda s: pd.Series(parse(s)))
order = [("Qwen2.5-1.5B LoRA", "arabic"), ("Qwen2.5-1.5B LoRA", "latin"), ("Qwen2.5-1.5B QLoRA", "arabic"),
         ("Qwen2.5-1.5B QLoRA", "latin"), ("GPT-2 XL LoRA", "arabic"), ("GPT-2 XL LoRA", "latin")]
names = {"Qwen2.5-1.5B LoRA": "Qwen LoRA", "Qwen2.5-1.5B QLoRA": "Qwen QLoRA", "GPT-2 XL LoRA": "GPT-2 XL LoRA"}
fig, ax = plt.subplots(figsize=(10.4, 6.6))
ax.axvspan(-0.01, 0.01, color="#E3E7EC", zorder=0); ax.axvline(0, color=INK, lw=1.4)
for i, (m, te) in enumerate(order):
    y = len(order) - 1 - i
    for emoji, col, dy, mfc in [("kept", "#7D8A9C", 0.17, "white"), ("removed", ACC, -0.17, ACC)]:
        r = P[(P.emoji == emoji) & (P.setting == f"{m} 2 ep, test {te}")]
        if not len(r): continue
        r = r.iloc[0]
        ax.plot([r.lo, r.hi], [y + dy] * 2, color=col, lw=3.2, solid_capstyle="round")
        ax.plot(r.slope_per_doubling, y + dy, "o", ms=11, color=col, mfc=mfc, mew=2.4)
ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{names[m]} · {'Arabic' if te=='arabic' else 'Latin'} test" for m, te in order][::-1])
ax.set_xlabel("change in macro-F1 per doubling of rank (95% CI)"); ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], color="#7D8A9C", marker="o", mfc="white", lw=3, label="emoji kept"),
                   Line2D([], [], color=ACC, marker="o", lw=3, label="emoji removed"),
                   Patch(color="#E3E7EC", label="±0.01 per doubling (±0.03 from r=4 to 32)")],
          loc="upper center", bbox_to_anchor=(0.45, 1.16), ncol=2, fontsize=15)
fig.tight_layout(); save(fig, "slopes")

# ---------- F3: both training directions ----------
fig, axes = plt.subplots(1, 2, figsize=(16.6, 5.2), sharey=True)
def runs_for(model, emoji, train, test):
    if model in ("MYC-LSTM", "char-BiLSTM"):
        return rnn[(rnn.arch == model) & (rnn.emoji == emoji) & (rnn.train_script == train) & (rnn.test_set == test)].macro_f1.values
    g = std_runs(method="LoRA", train=train); g = g[(g["rank"] == 8) & (g.emoji == emoji) & (g.test_set == test)]
    return g.macro_f1.values
models = ["MYC-LSTM", "char-BiLSTM", "Qwen LoRA r=8"]
combos = [("arabic", "arabic", AR, 1.0, None), ("arabic", "latin", AR, 0.35, "//"), ("latin", "latin", LAT, 1.0, None), ("latin", "arabic", LAT, 0.35, "//")]
rng = np.random.default_rng(0)
for ax, emoji, ttl in zip(axes, ["kept", "removed"], ["Emoji kept", "Emoji removed"]):
    for i, m in enumerate(models):
        for j, (tr, te, col, a, hatch) in enumerate(combos):
            v = runs_for("Qwen" if m.startswith("Qwen") else m, emoji, tr, te); x = i * 5 + j
            ax.bar(x, v.mean(), width=0.86, color=col, alpha=a, hatch=hatch, edgecolor=col, lw=1.5)
            ax.plot(x + rng.uniform(-.18, .18, len(v)), v, "o", ms=5, color=INK, alpha=.7)
            ax.text(x, max(v.mean(), v.max()) + 0.02, f"{v.mean():.2f}", ha="center", fontsize=14, color=INK)
    ax.axhline(0.5, color=GREY, lw=1.5, ls="--")
    ax.set_xticks([1.5, 6.5, 11.5]); ax.set_xticklabels(models); ax.set_title(ttl, loc="left"); ax.grid(axis="x", visible=False)
    ax.set_ylim(0.2, 1.08)
axes[0].set_ylabel("macro-F1")
h = [Patch(color=AR, label="train Arabic → test Arabic"), Patch(facecolor=AR, alpha=.35, hatch="//", edgecolor=AR, label="train Arabic → test Latin"),
     Patch(color=LAT, label="train Latin → test Latin"), Patch(facecolor=LAT, alpha=.35, hatch="//", edgecolor=LAT, label="train Latin → test Arabic")]
fig.legend(handles=h, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=15)
fig.tight_layout(); save(fig, "directions")

# ---------- F4: convergence ----------
fig, axes = plt.subplots(1, 3, figsize=(16.6, 4.6))
seeds = [42, 1, 2]
base = c[(c.task == "myc") & (c.model == "Qwen2.5-1.5B") & (c.method == "LoRA") & (c.emoji == "removed") & (c.train_script == "arabic")
         & (c.batch == 16) & (c.grad_ckpt == False) & c.seed.isin(seeds) & c["rank"].isin([4, 32])]
for ax, te, ttl in [(axes[0], "arabic", "Arabic test"), (axes[1], "latin", "Latin test")]:
    for k, r in enumerate([4, 32]):
        for e, col, dx in [(2, "#9AA8B8", -0.2), (4, LORA, 0.2)]:
            v = base[(base["rank"] == r) & (base.epochs == e) & (base.test_set == te)].macro_f1.values
            ax.bar(k + dx, v.mean(), width=0.38, color=col); ax.plot(k + dx + rng.uniform(-.06, .06, len(v)), v, "o", ms=5, color=INK)
            ax.text(k + dx, v.max() + (0.006 if te == "arabic" else 0.03), f"{v.mean():.3f}" if te == "arabic" else f"{v.mean():.2f}", ha="center", fontsize=14)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["rank 4", "rank 32"]); ax.set_title(ttl, loc="left"); ax.grid(axis="x", visible=False)
axes[0].set_ylim(0.76, 0.85); axes[1].set_ylim(0.2, 0.85); axes[1].axhline(0.5, color=GREY, ls="--", lw=1.5)
axes[0].set_ylabel("macro-F1")
ax = axes[2]
for k, r in enumerate([4, 32]):
    for e, col, dx in [(2, "#9AA8B8", -0.2), (4, LORA, 0.2)]:
        v = base[(base["rank"] == r) & (base.epochs == e) & (base.test_set == "arabic")].loss_last.values
        ax.bar(k + dx, v.mean(), width=0.38, color=col); ax.text(k + dx, v.mean() + 0.008, f"{v.mean():.2f}", ha="center", fontsize=14)
ax.set_xticks([0, 1]); ax.set_xticklabels(["rank 4", "rank 32"]); ax.set_title("Training loss, last epoch", loc="left"); ax.grid(axis="x", visible=False)
fig.legend(handles=[Patch(color="#9AA8B8", label="2 epochs"), Patch(color=LORA, label="4 epochs")], ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(); save(fig, "convergence")

# ---------- F5: batch size ----------
fig, axes = plt.subplots(1, 3, figsize=(16.6, 4.7))
B = {4: 0, 8: 1, 16: 2, 32: 3, 64: 4}
bb = c[(c.task == "myc") & (c.model == "Qwen2.5-1.5B") & (c.train_script == "arabic") & (c["rank"] == 8) & (c.epochs == 2) & c.seed.isin(seeds)]
bb = bb[((bb.method == "LoRA") & (bb.grad_ckpt == False)) | ((bb.method == "QLoRA") & (bb.grad_ckpt == True))]
for ax, te, ttl in [(axes[0], "arabic", "Arabic test"), (axes[1], "latin", "Latin test"), (axes[2], None, "Training time")]:
    for method, col in [("LoRA", LORA), ("QLoRA", QLORA)]:
        for emoji, ls, mfc, a in [("kept", "--", "white", .45), ("removed", "-", None, 1)]:
            g = bb[(bb.method == method) & (bb.emoji == emoji)]
            if te: g = g[g.test_set == te]; s = g.groupby("batch").macro_f1.agg(["mean", "std"])
            else: g = g[g.test_set == "arabic"]; s = g.groupby("batch").train_time_s.agg(["mean", "std"])
            if len(s) == 0: continue
            ax.errorbar([B[b] for b in s.index], s["mean"], yerr=s["std"], color=col, ls=ls, marker="o", ms=8, lw=2.4, capsize=4, mfc=mfc or col, mew=2, alpha=a)
    ax.set_xticks(range(5)); ax.set_xticklabels(["4", "8", "16", "32", "64"]); ax.set_xlabel("mini-batch size"); ax.set_title(ttl, loc="left")
axes[0].set_ylabel("macro-F1"); axes[2].set_ylabel("seconds"); axes[1].axhline(0.5, color=GREY, ls="--", lw=1.5)
fig.legend(handles=h[:0] + [Line2D([], [], color=LORA, ls="--", marker="o", mfc="white", alpha=.5, lw=2.4, label="LoRA, emoji kept"),
                            Line2D([], [], color=QLORA, ls="--", marker="o", mfc="white", alpha=.5, lw=2.4, label="QLoRA, emoji kept"),
                            Line2D([], [], color=LORA, marker="o", lw=2.4, label="LoRA, emoji removed"),
                            Line2D([], [], color=QLORA, marker="o", lw=2.4, label="QLoRA, emoji removed")],
           ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=16)
fig.tight_layout(); save(fig, "batch_both")

# ---------- F6: cost of LoRA / QLoRA / checkpointing ----------
q = pd.read_csv(f"{R}/all_runs/table_quantization_vs_checkpointing_with_and_without_emoji.csv")
q = q[q.emoji == "kept"]
labels = ["LoRA", "LoRA +\ncheckpointing", "QLoRA\n(4-bit)", "QLoRA +\ncheckpointing"]
rows = [("LoRA", False), ("LoRA", True), ("QLoRA", False), ("QLoRA", True)]
fig, axes = plt.subplots(1, 2, figsize=(16.6, 4.6))
for ax, col_, ttl, fmt in [(axes[0], "peak_gb", "Peak GPU memory (GB)", "{:.1f} GB"), (axes[1], "time_s", "Training time (s)", "{:.0f} s")]:
    for i, (m, gc) in enumerate(rows):
        v = q[(q.method == m) & (q.grad_ckpt == gc)][col_].iloc[0]
        ax.bar(i, v, width=0.66, color=LORA if m == "LoRA" else QLORA, hatch="//" if gc else None, edgecolor="white" if gc else None, alpha=1 if gc else .85)
        ax.text(i, v + (0.3 if col_ == "peak_gb" else 3), fmt.format(v), ha="center", fontsize=16, color=INK, fontweight="semibold")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=15); ax.set_title(ttl, loc="left"); ax.grid(axis="x", visible=False)
axes[0].set_ylim(0, 20.5); axes[1].set_ylim(0, 180)
fig.tight_layout(); save(fig, "cost")

# ---------- F7: GPT-2 ----------
fig, axes = plt.subplots(1, 2, figsize=(16.6, 5.0), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axes[0]
g = std_runs(model="GPT-2 XL", method="LoRA")
for te, col in [("arabic", AR), ("latin", LAT)]:
    for emoji, ls, mfc, a in [("kept", "--", "white", .5), ("removed", "-", None, 1)]:
        s = g[(g.test_set == te) & (g.emoji == emoji)].groupby("rank").macro_f1.agg(["mean", "std"])
        ax.errorbar([RX[r] for r in s.index], s["mean"], yerr=s["std"], color=col, ls=ls, marker="o", ms=8, lw=2.4, capsize=4, mfc=mfc or col, mew=2, alpha=a)
ax.axhline(0.5, color=GREY, ls="--", lw=1.5); ax.set_xticks(range(4)); ax.set_xticklabels(["4", "8", "16", "32"]); ax.set_xlabel("LoRA rank r")
ax.set_title("GPT-2 XL: rank sweep", loc="left"); ax.set_ylabel("macro-F1"); ax.set_ylim(0.3, 1.02)
ax = axes[1]
sizes = [("GPT-2 S", 124), ("GPT-2 M", 355), ("GPT-2 L", 774), ("GPT-2 XL", 1558)]
for te, col in [("arabic", AR), ("latin", LAT)]:
    for emoji, ls, mfc, a in [("kept", "--", "white", .5), ("removed", "-", None, 1)]:
        xs, ms_, ss = [], [], []
        for m, n in sizes:
            v = std_runs(model=m, method="LoRA"); v = v[(v["rank"] == 8) & (v.test_set == te) & (v.emoji == emoji)].macro_f1
            xs.append(n); ms_.append(v.mean()); ss.append(v.std())
        ax.errorbar(xs, ms_, yerr=ss, color=col, ls=ls, marker="o", ms=8, lw=2.4, capsize=4, mfc=mfc or col, mew=2, alpha=a)
    for emoji, mfc in [("kept", "white"), ("removed", col)]:
        v = std_runs(); v = v[(v["rank"] == 8) & (v.test_set == te) & (v.emoji == emoji)].macro_f1.mean()
        ax.plot(1540, v, "*", ms=19, color=col, mfc=mfc, mew=2)
ax.set_xscale("log"); ax.set_xticks([124, 355, 774, 1558]); ax.set_xticklabels(["S 124M", "M 355M", "L 774M", "XL 1.6B"]); ax.minorticks_off()
ax.axhline(0.5, color=GREY, ls="--", lw=1.5); ax.set_title("GPT-2 size, rank 8 (★ = Qwen2.5-1.5B)", loc="left"); ax.set_ylim(0.3, 1.02)
fig.legend(handles=[Line2D([], [], color=AR, marker="o", lw=2.4, label="Arabic test"), Line2D([], [], color=LAT, marker="o", lw=2.4, label="Latin test"),
                    Line2D([], [], color=INK, ls="--", marker="o", mfc="white", alpha=.5, lw=2.4, label="emoji kept"), Line2D([], [], color=INK, marker="o", lw=2.4, label="emoji removed")],
           ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=16)
fig.tight_layout(); save(fig, "gpt2_both")

# ---------- F8: generation ----------
GX = {0: 0, 4: 1, 16: 2, 64: 3}
fig, axes = plt.subplots(1, 3, figsize=(16.6, 4.7))
for ax, (col_a, col_l, ttl, tf) in zip(axes, [("nll_arabic", "nll_latin", "Perplexity of the reference answer", np.exp),
                                             ("chrf_arabic", "chrf_latin", "chrF against the reference", None),
                                             ("script_match_arabic", "script_match_latin", "Answers in the expected script", None)]):
    for cc, col, lab in [(col_a, AR, "Arabic-script answers"), (col_l, LAT, "Latin-script answers")]:
        v = gen[["rank", cc]].copy(); v[cc] = tf(v[cc]) if tf else v[cc]
        s = v.groupby("rank")[cc].agg(["mean", "std"]).fillna(0)
        ax.errorbar([GX[r] for r in s.index], s["mean"], yerr=s["std"], color=col, marker="o", ms=8, lw=2.6, capsize=4, label=lab)
        ax.plot([GX[r] for r in v["rank"]], v[cc], "o", ms=4, color=col, alpha=.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["base", "4", "16", "64"]); ax.set_xlabel("LoRA rank"); ax.set_title(ttl, loc="left", fontsize=17)
axes[0].set_yscale("log"); axes[0].set_yticks([2, 5, 10, 20, 50]); axes[0].set_yticklabels(["2", "5", "10", "20", "50"]); axes[0].minorticks_off()
axes[2].set_ylim(0.2, 1.05)
fig.legend(handles=[Line2D([], [], color=AR, marker="o", lw=2.6, label="Arabic-script answers"), Line2D([], [], color=LAT, marker="o", lw=2.6, label="Latin-script answers")],
           ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
fig.tight_layout(); save(fig, "generation")

# ---------- F9: seed vs rank (Qwen LoRA, Arabic-trained, 5 seeds x 4 ranks) ----------
g = std_runs(method="LoRA")
fig, axes = plt.subplots(1, 3, figsize=(16.6, 4.9), gridspec_kw={"width_ratios": [1, 1, 1.25]})
SEED_COL = {42: INK, 1: LORA, 2: "#C0392B", 3: "#2E8B7E", 4: LAT}
for ax, te, ttl in [(axes[0], "arabic", "No emoji: Arabic test (same script)"), (axes[1], "latin", "No emoji: Latin test (other script)")]:
    s = g[(g.emoji == "removed") & (g.test_set == te)]
    for sd_, col in SEED_COL.items():
        v = s[s.seed == sd_].sort_values("rank")
        ax.plot([RX[r] for r in v["rank"]], v.macro_f1, "-o", color=col, lw=2.4, ms=7, label=f"seed {sd_}")
    ax.set_xticks(range(4)); ax.set_xticklabels(["4", "8", "16", "32"]); ax.set_xlabel("LoRA rank r"); ax.set_title(ttl, loc="left", fontsize=16)
    if te == "latin": ax.axhline(0.5, color=GREY, ls="--", lw=1.5)
axes[0].set_ylabel("macro-F1")
ax = axes[2]; rows = []
for emoji, te, lab in [("kept", "arabic", "with emoji · Ar test"), ("kept", "latin", "with emoji · La test"),
                       ("removed", "arabic", "no emoji · Ar test"), ("removed", "latin", "no emoji · La test")]:
    rows.append((lab, stats.variance_shares(g[(g.emoji == emoji) & (g.test_set == te)])))
for i, (lab, v) in enumerate(rows[::-1]):
    left = 0
    for k, col in [("seed", "#B5451B"), ("rank", LORA), ("rest", "#C9D1DC")]:
        ax.barh(i, v[k], left=left, color=col, height=0.62)
        if v[k] >= 0.1: ax.text(left + v[k] / 2, i, f"{v[k]:.0%}", ha="center", va="center", fontsize=14, color="white" if k != "rest" else INK)
        left += v[k]
ax.set_yticks(range(4)); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=14); ax.set_xlim(0, 1)
ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"]); ax.grid(axis="y", visible=False)
ax.set_title("Share of variance across 20 runs", loc="left", fontsize=16)
fig.legend(handles=[Line2D([], [], color=col, marker="o", lw=2.4, label=f"seed {k}") for k, col in SEED_COL.items()]
           + [Patch(color="#B5451B", label="seed"), Patch(color=LORA, label="rank"), Patch(color="#C9D1DC", label="rest")],
           ncol=8, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=14)
fig.tight_layout(); save(fig, "seeds")
print("figures written:", sorted(f"{w}/figures/final_{n}.png" for n, w in WHERE.items()))

