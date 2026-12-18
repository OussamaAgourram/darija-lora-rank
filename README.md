# How Much Rank Is Enough? LoRA and QLoRA for Moroccan Darija

Code, data pointers, executed notebooks and results for the CSC 5351 (Computational Neural Networks) final project
by Oussama Agourram, Al Akhawayn University in Ifrane, Fall 2026.

We adapt Qwen2.5-1.5B (and GPT-2, from Small to XL) to Moroccan Darija with LoRA and QLoRA, vary the adapter rank from
4 to 32, and compare with two recurrent networks trained only on Darija. Darija is written in Arabic and in Latin script
(Arabizi), so every classifier is trained on one script and tested on both. Because almost all positive comments in MYC
carry an emoji (99.9% in Arabic script, 99.7% in Latin script), every classification setting was run twice: with emoji and with every emoji removed.

**Main findings**
- **Emoji were doing the work.** With emoji, every model scores 0.97–0.99 macro-F1 within a script, and all but the char-BiLSTM keep
  0.92–0.98 on the script they were not trained on.
  Without emoji, Arabic-to-Latin transfer collapses (MYC-LSTM 0.97 → 0.34); only Qwen transfers, Latin to Arabic (0.68 vs 0.49).
- **The recurrent baseline holds.** Within a script and without emoji, the 0.7M-parameter MYC-LSTM (0.801) ties the
  1.5B-parameter Qwen (0.812); the difference is inside the ±0.03 margin.
- **Rank barely moves classification (H1).** Qwen, Arabic test, rank 4 → 32: 0.990 → 0.993 with emoji, 0.812 → 0.810 without
  (ANOVA p = 0.96). Rank helps only for the weaker GPT-2 XL (+0.025) and on Atlasia with about 1,000 training sentences (+0.20).
- **The seed matters more than the rank.** Without emoji, the random seed explains 77–90% of the variance between runs, rank 2–5%.
- **QLoRA keeps the accuracy (H2)**, within 0.01 of LoRA on the training script; the memory saving (10.4 → 3.1 GB) needs gradient checkpointing.
- **Rank matters for generation (H4).** Perplexity of Arabic-script answers: base 22.0 → rank 4 10.3 → rank 64 7.7; rank 4 already reaches 72–91% of the rank-64 gain.

## Repository layout

```
data/            download script, dataset notes, exact MYC splits (processed/myc_splits.csv, no comment text)
prompts/         the instruction template of the generation experiment
notebooks/       exp01 … exp11: one notebook per experiment, in the order of the paper, with the A100 outputs
notebooks/full_runs/   the executed notebooks themselves (run 0 pilot, run 1, run 2)
src/darija/      the experiment code as a Python package (data, baselines, LoRA/QLoRA, generation, statistics, CLI)
scripts/         rebuild the result files, the per-experiment folders, the figures and the experiment notebooks
results/         all_runs/ (every run) and one folder per experiment (CSV files and figures)
tests/           CPU smoke test of the whole pipeline with tiny random models
documentation/   paper (LaTeX source and PDF), presentation (final slides, PDF), progress report
```

## Note on the notebooks

All experiments were run in **two full notebooks on an A100 GPU** (Google Colab), kept in `notebooks/full_runs/`:
`run1_a100_emoji_kept.ipynb` and `run2_a100_emoji_removed_and_generation.ipynb`. Every reported result comes from these
two runs. (`run0_progress_pilot_t4.ipynb` is the earlier pilot of the progress report; its numbers are not used.)
The code and the outputs are as executed. For the repository, the markdown text cells were edited to remove working notes
such as run-time estimates and Colab instructions, and in the code three operator notes were reworded: the message that the
install cell prints when it restarts the runtime (never triggered in these runs) and two setting comments in run 2.
No instruction that runs was changed.

The experiment notebooks `notebooks/exp01_…` to `exp11_…` were **not run separately**. They were created afterwards, to
follow the course's file organisation (one notebook per experiment, in the order of the paper), by copying each
experiment's cells from the two full notebooks together with the outputs those cells produced on the A100
(`scripts/build_experiment_notebooks.py`). Their execution numbers are those of the full runs, and each one starts with the
list of the cells it was copied from. To run an experiment again, use the full notebooks or `python -m darija.run`
(see Reproducing).

## Experiments

The prefixes follow the order of the experiments in the paper. "Runs" counts trained models (each tested on every test set).

| ID | Experiment | Hyp. | Data | Prompt | Notebook | Results | Runs | Paper |
|---|---|---|---|---|---|---|---|---|
| exp01 | Data audit and splits: scripts, duplicates, emoji share, emoji-removed copy, tokenizer cost, Atlasia audit | – | MYC, Atlasia | – | [exp01_data_audit](notebooks/exp01_data_audit.ipynb) | [results/exp01_data_audit](results/exp01_data_audit) | – | III-A |
| exp02 | Recurrent baselines: MYC-LSTM (word2vec + LSTM) and char-BiLSTM, both scripts, emoji kept/removed, 5 seeds | H3 | MYC | – | [exp02_rnn_baselines](notebooks/exp02_rnn_baselines.ipynb) | [results/exp02_rnn_baselines](results/exp02_rnn_baselines) | 40 per run (run 1 and run 2) | III-B, IV-A |
| exp03 | Emoji shortcut and cross-script transfer: Qwen rank 8, emoji control, training on Latin script | H3 | MYC | – | [exp03_emoji_and_transfer](notebooks/exp03_emoji_and_transfer.ipynb) | [results/exp03_emoji_and_transfer](results/exp03_emoji_and_transfer) | 35 | IV-A |
| exp04 | LoRA rank 4–32 and seed variance, LoRA and QLoRA, 5 seeds, emoji kept/removed | H1, H2 | MYC | – | [exp04_rank_and_seed](notebooks/exp04_rank_and_seed.ipynb) | [results/exp04_rank_and_seed](results/exp04_rank_and_seed) | 74 | IV-B |
| exp05 | Quantization vs gradient checkpointing: memory, time, macro-F1 | H2 | MYC | – | [exp05_quant_checkpointing](notebooks/exp05_quant_checkpointing.ipynb) | [results/exp05_quant_checkpointing](results/exp05_quant_checkpointing) | 12 | IV-C |
| exp06 | Mini-batch size 4–64 | – | MYC | – | [exp06_batch_size](notebooks/exp06_batch_size.ipynb) | [results/exp06_batch_size](results/exp06_batch_size) | 42 | IV-C |
| exp07 | Convergence check: 4 epochs instead of 2 | H1 | MYC | – | [exp07_epochs](notebooks/exp07_epochs.ipynb) | [results/exp07_epochs](results/exp07_epochs) | 12 | IV-C |
| exp08 | GPT-2: XL rank sweep and S/M/L/XL size scan | H1–H3 | MYC | – | [exp08_gpt2](notebooks/exp08_gpt2.ipynb) | [results/exp08_gpt2](results/exp08_gpt2) | 54 | IV-D |
| exp09 | Atlasia learning curve: ranks 4 and 32 with 494–3,978 sentences, RNN baselines | H1, H2 | Atlasia | – | [exp09_atlasia](notebooks/exp09_atlasia.ipynb) | [results/exp09_atlasia](results/exp09_atlasia) | 36 LLM + 24 RNN | IV-E |
| exp10 | Generation: instruction tuning, base + ranks 4/16/64, perplexity, chrF, script match | H4 | Darija-SFT-Mixture | [template](prompts/exp10_instruction_template.txt) | [exp10_generation](notebooks/exp10_generation.ipynb) | [results/exp10_generation](results/exp10_generation) | 10 (+16 provisional) | IV-F |
| exp11 | Hypothesis verdicts with 95% intervals, manual-review sheets | H1–H4 | all | – | [exp11_verdicts](notebooks/exp11_verdicts.ipynb) | [results/exp11_verdicts](results/exp11_verdicts) | – | IV, V |

## How the results were produced

All reported numbers come from two Google Colab runs on NVIDIA A100 GPUs:

- **Run 1** (`notebooks/full_runs/run1_a100_emoji_kept.ipynb`, A100 40 GB): every experiment with emoji kept, the emoji control
  at rank 8, the Atlasia learning curve, GPT-2 and a first, Arabic-only generation run. 162 LLM classification runs,
  64 RNN runs, 16 generation runs; about 6.5 GPU-hours of training.
- **Run 2** (`notebooks/full_runs/run2_a100_emoji_removed_and_generation.ipynb`, A100 80 GB): the classification experiments
  repeated without emoji, training on Latin script, the convergence check, the batch-size study without emoji, and the
  generation experiment in both scripts. 75 LLM classification runs, 40 RNN runs, 10 generation runs.
- **Run 0** (`run0_progress_pilot_t4.ipynb`, T4) is the pilot of the progress report; its numbers are not used here.

Default settings of the LLM classification runs: LoRA on all linear layers, alpha = 2 × rank, LoRA dropout 0.05, AdamW with
learning rate 2 × 10⁻⁴ and 6% warm-up, 2 epochs, batch 16, fp16; QLoRA stores the frozen weights in 4-bit NF4 with double
quantisation. The batch-size (exp06) and epoch (exp07) studies change one of these values, and generation (exp10) trains for 1 epoch.
These values were fixed before the runs (the pilot's settings) and not tuned; the batch-size and epoch studies check how
sensitive the results are to them. Macro-F1 is the metric; a difference whose 95% confidence interval lies within ±0.03
counts as no practical difference.

**Where the result files come from.** Run 1's result files were lost. The connection to Google Drive failed during the run
(the notebook printed "Drive not mounted, results stay in the runtime"), so its CSV files were written only inside the Colab
runtime and disappeared when the session ended. We decided not to spend more GPU quota re-running the whole notebook.
Instead, we reconstructed the results from the notebook's output cells: every run had printed one line with its settings
and scores, and `scripts/recover_run1_from_notebook_log.py` rebuilds the rows from those lines. Because only those lines
were printed, accuracy, `max_len` and per-comment predictions are missing for run 1, and its trainable-parameter counts
are rebuilt from the per-rank counts it printed; every macro-F1, loss, training time and peak-memory value is complete.
To avoid the same loss, run 2 printed all its result CSVs in full at the end of the notebook, and
`scripts/recover_run2_from_notebook_dump.py` rebuilds them from that output. Per-comment predictions of both runs were not
kept. When run 2 re-ran a setting of run 1, run 2's rows are used (the rule of run 2's own analysis;
`src/darija/stats.merge_runs`).

## Reproducing

```bash
pip install -r requirements.txt
bash data/download_data.sh                       # MYC (git) and the two Hugging Face datasets into data/raw/
export PYTHONPATH=src

# one experiment (GPU for the LLM experiments; finished runs are skipped, so the command can be restarted)
python -m darija.run exp01_data_audit
python -m darija.run exp04_rank_and_seed --emoji removed --out outputs/run2
python -m darija.run exp10_generation --sft data/raw/darija_sft_train_0.parquet

# rebuild the result files, the per-experiment folders, the figures and the notebooks from the executed notebooks
python scripts/recover_run1_from_notebook_log.py notebooks/full_runs/run1_a100_emoji_kept.ipynb results/all_runs
python scripts/recover_run2_from_notebook_dump.py notebooks/full_runs/run2_a100_emoji_removed_and_generation.ipynb results/all_runs
python scripts/build_results.py
python scripts/make_figures.py
python scripts/build_experiment_notebooks.py

# CPU smoke test of the whole pipeline with tiny random models (no GPU, no Hugging Face access)
python tests/smoke_test.py --myc data/raw/MYC
```

## What was checked

- **The code in `src/` is the code that ran.** Each function was copied from the executed notebook cells; only the shared
  state was moved onto one object. On the real MYC data, `prepare_myc` reproduces the notebook's printed corpus audit,
  split sizes, emoji shares, near-duplicate rates and emoji-free audit exactly, and `data/processed/myc_splits.csv`
  reproduces the splits text for text. The RNN baselines retrained on CPU land within 0.01 macro-F1 of the A100 scores for
  the same seed (MYC-LSTM, Arabic, no emoji: 0.802 on CPU vs 0.800 on the A100).
- **The LLM and generation code runs end to end** (`tests/smoke_test.py`, tiny random Qwen2 and GPT-2 models on CPU). Its scores
  are meaningless; the reported results come only from the A100 runs.
- **The result files match the notebooks.** The recovery scripts reproduce every row of the result archive saved after run 1, and
  `build_results.py` recomputes the hypothesis table (83 rows) and the H4 table from the CSV files with `src/darija/stats.py`
  and finds no difference from the tables run 2 printed; it stops if they ever differ.

## Data and citation

MYC: M. Jbel, M. Jabrane, I. Hafidi and A. Metrane, "Sentiment analysis dataset in Moroccan dialect: Bridging the gap
between Arabic and Latin scripted dialect," *Language Resources and Evaluation*, 2024 (arXiv:2303.15987).
Atlasia: Moroccan Darija domain classifier dataset, Hugging Face. Darija-SFT-Mixture: G. Shang et al., "Atlas-Chat: Adapting
large language models for low-resource Moroccan Arabic dialect," LoResLM workshop, 2025. See `data/README.md`.

Generative AI (Claude, Anthropic) was used to help write and debug the experiment code, analyse the results, prepare the
text of the paper and organise this repository; the author designed the study and ran all experiments on Google Colab.
