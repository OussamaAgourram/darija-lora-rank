"""Build notebooks/expNN_<name>.ipynb and results/expNN_<name>/figures/notebook_*.png from the two executed A100 notebooks.

Each experiment notebook holds the cells of that experiment copied from the full runs, with the code and the outputs exactly as produced on the A100,
in the order of the paper. A note before each group says which run and which cells it comes from. The notebooks are
records of what ran; to run an experiment again use `python -m darija.run <experiment>` or the full notebooks.

    python scripts/build_experiment_notebooks.py
"""
import os, re, base64, copy
import nbformat
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL = os.path.join(ROOT, "notebooks", "full_runs")
RUNS = {
    "run 1": ("run1_a100_emoji_kept.ipynb", "Run 1 (A100 40 GB, Nov 2026): every experiment with emoji kept, the emoji control at rank 8, Atlasia, a first Arabic-only generation run, GPT-2"),
    "run 2": ("run2_a100_emoji_removed_and_generation.ipynb", "Run 2 (A100 80 GB, Nov 30, 2026): the classification experiments repeated without emoji, generation in both scripts, the convergence check"),
}
NB = {k: nbformat.read(os.path.join(FULL, v[0]), as_version=4) for k, v in RUNS.items()}

EXPS = [
    ("exp01_data_audit", "Data audit and splits", "MYC: script detection, duplicates and conflicting labels, balanced splits (2,000 train / 600 test per script), "
     "near-duplicate leakage, emoji share by label, the emoji-removed copy and how much of the label its text can still decide; tokenizer cost per model; "
     "Atlasia audit and cleaning.", None, [("run 1", list(range(7, 23))), ("run 2", [14, 15])]),
    ("exp02_rnn_baselines", "Recurrent baselines trained on Darija", "MYC-LSTM (re-implementation of the MYC paper's LSTM with word2vec) and a character-level BiLSTM; "
     "both training scripts, emoji kept and removed, 5 seeds. Run 1's baseline cell also trains the Atlasia RNN runs used in exp09.",
     "python -m darija.run exp02_rnn_baselines", [("run 1", [23, 24, 25, 26, 27]), ("run 2", [16, 17, 18])]),
    ("exp03_emoji_and_transfer", "Emoji shortcut and cross-script transfer (H3)", "Qwen2.5-1.5B rank 8: the emoji-removed control and training on Latin script, "
     "compared with the RNN baselines in all four train/test directions.",
     "python -m darija.run exp03_emoji_and_transfer --emoji both", [("run 1", [44, 45, 46, 47, 48, 49]), ("run 2", [23, 24, 42, 43, 48, 49])]),
    ("exp04_rank_and_seed", "LoRA rank and seed variance (H1, H2)", "Qwen2.5-1.5B, ranks 4/8/16/32, LoRA and QLoRA, 5 seeds (QLoRA 3 without emoji); "
     "seed-to-seed spread at rank 8; rank effect per doubling.",
     "python -m darija.run exp04_rank_and_seed --emoji kept   # and --emoji removed", [("run 1", [28, 29, 30, 31, 32, 33, 34, 35]), ("run 2", [19, 20, 21, 22, 44, 45, 58, 59])]),
    ("exp05_quant_checkpointing", "Quantization vs gradient checkpointing (H2)", "Rank 8, LoRA and QLoRA, each with gradient checkpointing on and off, 3 seeds: "
     "peak GPU memory, training time and macro-F1. Run 2 kept this part switched off (memory does not depend on emoji).",
     "python -m darija.run exp05_quant_checkpointing", [("run 1", [36, 37, 38, 39]), ("run 2", [38, 39, 54, 55])]),
    ("exp06_batch_size", "Mini-batch size", "Rank 8, batch 4 to 64 (LoRA and QLoRA with emoji; LoRA 4/16/64 without), 3 seeds, 2 epochs.",
     "python -m darija.run exp06_batch_size --emoji kept   # and --emoji removed", [("run 1", [40, 41, 42, 43]), ("run 2", [36, 37, 52, 53])]),
    ("exp07_epochs", "Convergence check: 4 epochs instead of 2", "LoRA ranks 4 and 32 without emoji, 3 seeds: does more training change the rank comparison?",
     "python -m darija.run exp07_epochs", [("run 2", [34, 35, 50, 51])]),
    ("exp08_gpt2", "Second model family: GPT-2", "GPT-2 XL rank sweep (LoRA and QLoRA with emoji, LoRA without) and the GPT-2 S/M/L/XL size scan at rank 8, 3 seeds.",
     "python -m darija.run exp08_gpt2 --emoji kept   # and --emoji removed", [("run 1", [61, 62, 63, 64]), ("run 2", [32, 33, 46, 47])]),
    ("exp09_atlasia", "Atlasia learning curve (H1 with scarce data)", "Qwen2.5-1.5B ranks 4 and 32 (LoRA; QLoRA at the smallest and largest size) on 494 to 3,978 "
     "Atlasia sentences, 26 topics, 3 seeds; the RNN runs on the same sets are in exp02's run-1 cell.",
     "python -m darija.run exp09_atlasia", [("run 1", [52, 53, 54, 55])]),
    ("exp10_generation", "Generation: instruction tuning on Darija-SFT-Mixture (H4)", "Base model and LoRA ranks 4/16/64, 3 seeds: perplexity of held-out answers, "
     "chrF and script match of generated answers, in both scripts. Run 1's Arabic-only run is kept as a provisional first attempt.",
     "python -m darija.run exp10_generation", [("run 1", [56, 57, 58, 59, 60]), ("run 2", [27, 28, 29, 30, 31, 60, 61])]),
    ("exp11_verdicts", "Hypothesis verdicts and manual-review sheets", "H1-H4 tested with every run (Welch intervals, ±0.03 practical margin, rank slopes, eta squared), "
     "with and without emoji; review sheets of misclassified comments and generated answers; paper tables and limitations from run 1.",
     None, [("run 1", [50, 51, 65, 66, 67, 68, 69, 70, 71]), ("run 2", [25, 26, 40, 41, 56, 57])]),
]


def fig_name(nb, i):
    """name a figure after the markdown cell just above it"""
    for j in range(i - 1, max(i - 3, -1), -1):
        if nb.cells[j].cell_type == "markdown":
            t = nb.cells[j].source.strip().lstrip("#").strip()
            t = re.sub(r"\(.*?\)", "", t).split(". ")[0:2]
            return re.sub(r"[^a-z0-9]+", "_", "_".join(t).lower()).strip("_")[:60]
    return f"cell{i}"


used = {k: set() for k in RUNS}
for exp, title, what, cmd, groups in EXPS:
    nb = nbformat.v4.new_notebook(); nb.metadata = copy.deepcopy(NB["run 1"].metadata)
    head = [f"# {exp}: {title}", "", what, "",
            "**What this notebook is.** The cells of this experiment, copied from the executed A100 notebooks (code and outputs as executed) in `notebooks/full_runs/`, "
            "with the outputs they produced. It is a readable record in the order of the paper, not a standalone script: the cells rely on the setup, "
            "data and model code of their run (now in `src/darija/`).", "",
            f"**Results:** `results/{exp}/` (CSV files and figures).", ""]
    if cmd: head += [f"**Reproduce (GPU):** `{cmd}`  (from the repository root, with `PYTHONPATH=src`)", ""]
    head += ["**Sources:**"] + [f"- {RUNS[r][1]}: cells {', '.join(map(str, cells))} of `notebooks/full_runs/{RUNS[r][0]}`" for r, cells in groups]
    nb.cells.append(nbformat.v4.new_markdown_cell("\n".join(head)))
    figdir = os.path.join(ROOT, "results", exp, "figures"); os.makedirs(figdir, exist_ok=True)
    for r, cells in groups:
        nb.cells.append(nbformat.v4.new_markdown_cell(f"---\n## From {RUNS[r][1].split(':')[0]}\n*Cells {cells[0]}–{cells[-1]} of `{RUNS[r][0]}`, outputs as produced on the A100.*"))
        for i in cells:
            cell = copy.deepcopy(NB[r].cells[i]); used[r].add(i)
            nb.cells.append(cell)
            for o in cell.get("outputs", []):
                if "image/png" in o.get("data", {}):
                    name = f"notebook_{r.replace(' ', '')}_{fig_name(NB[r], i)}.png"
                    open(os.path.join(figdir, name), "wb").write(base64.b64decode(o["data"]["image/png"]))
    nbformat.validate(nb)
    nbformat.write(nb, os.path.join(ROOT, "notebooks", f"{exp}.ipynb"))
    print(f"{exp:28s} {len(nb.cells):3d} cells  figures: {sorted(f for f in os.listdir(figdir) if f.startswith('notebook_'))}")
for r in RUNS:
    rest = [i for i, c in enumerate(NB[r].cells) if i not in used[r] and c.cell_type == "code"]
    print(f"{r}: code cells not in any experiment notebook (setup, data loading, result dump): {rest}")
