# Results

`all_runs/` holds every run; each `expNN_<name>/` folder holds the rows and tables of one experiment and its figures.
Run 1's result files were lost when the connection to Google Drive failed (they stayed in the Colab runtime, which ended).
Rather than spend GPU quota re-running the notebook, we reconstructed them from its output cells, which printed every run's
settings and scores; run 2 printed its result files in full. See the main README.

Everything here is rebuilt by the scripts in `scripts/` from the executed notebooks in `notebooks/full_runs/`, except the
`run1_table_*.csv` files: they were computed after run 1 by running that notebook's own table cells on the recovered run-1 rows.

## all_runs/

| File | Contents |
|---|---|
| `run1_cls_results.csv` | Run 1, LLM classification: one row per run and test set (macro-F1, losses, training time, peak GPU memory). Reconstructed from the notebook's output cells (the original file was lost with the Colab runtime), so `acc` and `max_len` are empty. |
| `run1_rnn_results.csv` | Run 1, RNN baselines (MYC and Atlasia). |
| `run1_gen_results_arabic_only_provisional.csv` | Run 1's first generation run (Arabic-script answers only, ranks 4–64), superseded by run 2. |
| `run1_table_*.csv` | Run 1's tables (emoji kept), computed by run 1's own table cells on the recovered run-1 rows. |
| `run2_cls_results.csv`, `run2_rnn_results.csv`, `run2_gen_results.csv` | Run 2 (emoji removed, generation in both scripts), as printed in full by the notebook. |
| `table_*.csv` | The tables run 2's notebook computed, comparing emoji kept and removed. |
| `cls_merged.csv` | All LLM classification rows: run 1, plus run 2, where run 2 replaces any setting it re-ran. Column `source` says which run. |

Main columns: `key` (all settings of a run), `task`, `model`, `method` (LoRA/QLoRA), `rank`, `seed`, `train_script`,
`test_set`, `batch`, `grad_ckpt`, `emoji` (kept/removed), `epochs`, `n_train`, `macro_f1`, `loss_ep1`, `loss_last`,
`train_time_s`, `peak_gpu_gb`, `trainable_params`. Generation: `nll_<script>` (per-token negative log-likelihood of the
reference answers; perplexity = exp(nll)), `chrf_<script>`, `script_match_<script>`.

## Experiment folders

- `*_runs.csv`: the rows of that experiment, taken from `all_runs/`.
- `summary_*.csv`: mean, standard deviation and number of runs per setting.
- `table_*.csv`, `run1_table_*.csv`: the tables the notebooks computed for that experiment.
- `figures/notebook_run1_*.png`, `figures/notebook_run2_*.png`: the figures exactly as the notebooks drew them on the A100.
- `figures/final_*.png`: the final figures of the presentation and paper, redrawn from the CSV files by `scripts/make_figures.py`.
- `exp04_rank_and_seed/table_seed_vs_rank_variance.csv`: share of variance explained by seed and by rank (two-way, 5 seeds × 4 ranks).
- `exp11_verdicts/table_hypotheses_recomputed.csv`, `table_h4_recomputed.csv`: recomputed from the CSV files; identical to run 2's tables.
