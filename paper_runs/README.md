# Per-run results

One CSV per experiment family of `slurm/`, one row per run the paper reads. The per-run result
files themselves are not in this repository; these tables hold what the paper's tables and
figures are built from, so reruns can be compared with the paper's runs row by row.

**Rows.** Exactly the runs the family's sweep script runs: `results_dir` is the
directory under `$RESULTS` that the script writes the run to, and `file` the name the runner
gives it. The columns between `file` and the metrics are the run's stored configuration (they
differ between families, since the runners record different settings); `data` is the corpus
under `$DATA`.

**Metrics of the training families.**

| Column | Meaning |
|---|---|
| `final_loss` | training loss at the last step (one batch) |
| `last100_mean_loss` | mean training loss over the last 100 steps; empty if the run diverged |
| `final_eval_loss` | validation loss at the end, where the runner evaluates; empty otherwise |
| `diverged` | the runner's divergence flag; a diverged run has no finite final loss |
| `steps_completed` | steps the run finished |

Which loss a table prints is stated in its caption. For comparisons with a rerun, prefer
`last100_mean_loss` or `final_eval_loss` to `final_loss`, which is a single batch; see the
top-level README's section on run-to-run variation.

**Downstream.** `sec4_downstream.csv` holds the retrained rows of `tab:downstream` (the two MHMH
models and the GPT-NeoX baselines) and `appC_chinchilla_1p24b.csv` the 24.9B-token run of App. C:
each task's accuracy (`acc`) and length-normalized accuracy (`acc_norm`, where the task has one),
LAMBADA perplexity, and the average as the paper computes it for that row
(`average_convention`). The 24.9B-token run's training log stopped being written at step
114,000; its final validation loss comes from the training job's own log, as `notes` says.

**Not tabulated.** The measurement families (`sec5_condition2`, `appE_gradient`,
`appE_coord_check`, `appE_gradient_rms`, `appE_gradient_norm_init`, `appE_stable_scatter`)
record per-step and per-module arrays rather than a few numbers per run.

Generated from the paper's result files by the authors' release tooling.
