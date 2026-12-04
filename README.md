# hybrid-mup

Code for *Learning Rate Transfer for Hybrid Transformer-SSM Architectures* (NeurIPS 2026). [Paper](https://arxiv.org/abs/2610.01172) · [Project page](https://argyroneta-aquatica.github.io/hybrid-mup/)

Hybrid Transformer-SSM language models transfer their optimal learning rate across width (up to 8x, to billion-parameter scale) and depth under the original μP prescription with AdamW ("naïve μP"). This repository holds the model, the parameterization schemes and the scripts for running the paper's experiments.

## Contents

| Path | What it is |
|---|---|
| `model/` | `HybridLM`, built from a `layer_pattern` string, one character per block: `T` Transformer, `M` Mamba, `N` Mamba-2, `G` GLA, `H` Transformer+SSM, `S` S4D, `A` attention-only, `F` FFN-only |
| `parameterization/` | the schemes below: re-initialization and per-component learning-rate groups |
| `training/`, `data/`, `evaluation/`, `utils/` | training loop, token datasets, evaluation, helpers |
| `scripts/`, `slurm/` | data preparation, experiment runners and measurement; one SLURM script per experiment family |
| `container/` | image recipes ([`container/README.md`](container/README.md)) |
| `paper_runs/` | every run the paper reads, one table per experiment family ([README](paper_runs/README.md)) |
| `third_party/`, `tests/` | Sophia and Muon optimizers (optimizer ablation); unit tests |

The per-run result files and the analysis and plotting scripts are not included; the `paper_runs/` tables give each run's configuration, final losses, divergence and downstream scores.

## Setup

The results were computed in a pinned container: PyTorch 2.9.1, CUDA 12.8, `mamba-ssm` 2.3.0 and `causal-conv1d` 1.6.0 with their fused kernels, and `flash-linear-attention` 0.5.1; a second image adds `lm-evaluation-harness` for downstream evaluation. Apptainer and Docker recipes are in [`container/README.md`](container/README.md).

Locally, with Python 3.10 or newer:

```bash
pip install -r requirements.txt && pip install -e ".[dev]"
python -m pytest tests/ -q
python scripts/check_model.py   # forward, backward, a few steps and generation for every block type
```

Without `mamba-ssm`, Mamba blocks fall back to a much slower pure-PyTorch scan; the paper's runs used the fused kernels.

## Data

```bash
python scripts/prepare_wikitext2.py      # data/wikitext2   (GPT-2 BPE, uint16)
python scripts/prepare_wikitext103.py    # data/wikitext103 (tiktoken cl100k_base, uint32)
python scripts/prepare_data.py --dataset fineweb-edu --n-tokens 500000000 \
    --output-dir data/fineweb-edu-500M   # FineWeb-Edu, cl100k_base
python scripts/prepare_data.py --dataset fineweb-edu --n-tokens 20000000000 \
    --output-dir data/fineweb-edu-20B    # for the downstream model and the 1.24B run
python scripts/fineweb/prepare_data_neox.py --n-tokens 5000000000 \
    --output-dir data/fineweb-edu-neox-5B   # GPT-NeoX tokenizer: the 312M model and the baselines
```

Scripts detect the token dtype and vocabulary size from the data. As in the paper's data, the `val.bin` that `prepare_data_neox.py` writes repeats the first 10M tokens of `train.bin`; only the eval loss logged for the 312M model reads it, and the paper reports that model's downstream accuracy only.

## Parameterization schemes

| `--scheme` | In the paper |
|---|---|
| `mup_naive` | Naïve μP: the original μP prescription on every block, SSM included |
| `mup_blockwise_faithful` | Block-wise μP: naïve μP plus the SSM prescription of Vankadara et al. (2024), Table 1 |
| `mup_blockwise` | Block-wise μP (approximated): keeps that initialization and the η_C rule, scales η_A and η_B as naïve μP |
| `sp` | Standard parameterization (LeCun initialization) |

The optimizer-ablation runners (`scripts/comments/{optimizers,adam_eps,grad_clip}/run.py`, `scripts/phase3/run_adam_nowd.py`) fix the scheme to `mup_naive`. `mup_sgd` and `mup_flat` are additional ablation schemes that no table uses.

## Running the experiments

Each table and figure has a SLURM script in `slurm/`; each array task runs one configuration, and the header lists the index range. From the repository root:

```bash
sbatch slurm/appD_grad_clip.sbatch
# without SLURM: for i in $(seq 0 23); do SLURM_ARRAY_TASK_ID=$i bash slurm/appD_grad_clip.sbatch; done
```

`CONTAINER` is the training image (default `hybrid-mup.sif`) and `CONTAINER_EVAL` the image for `*_eval.sbatch` (default `hybrid-mup-eval.sif`); `DATA` (default `data`) holds the corpora and `RESULTS` (default `results`) receives one directory per experiment. Runners skip a configuration whose result file exists, so runs shared between tables are computed once. The scripts were generated from the cluster jobs behind the paper's runs and checked to issue the same commands (or their documented equivalents), one per run the paper reads.

| Script | Paper | Runs | Notes |
|---|---|---|---|
| `sec4_width_transfer` | §4, tab:width_transfer | 648 |  |
| `sec4_downstream_train, _eval` | §4, tab:downstream, MHMH-415M | 2 | 2 GPUs for training, then the eval image |
| `sec4_downstream_neox_train, _eval` | §4, tab:downstream, MHMH-312M | 2 | as above, on `fineweb-edu-neox-5B` |
| `sec4_nemotron` | §4, tab:nemotron; GQA rows of tab:nemotron_mha_vs_gqa | 36 |  |
| `sec5_condition2` | §5, tab:condition2_gap | 36 |  |
| `appA_faithful_prescription` | App. A, tab:vankadara_faithful_sanity, tab:vankadara_faithful_hybrid_adamw; the N_u = 16 N_x sweep in the text | 90 |  |
| `appB_max_stable_lr` | App. B, tab:max_stable_lr | 1365 | see below |
| `appB_depth` | App. B, fig:phase2_depth_scaling | 1248 |  |
| `appC_depth_width` | App. C, fig:depth_width, tab:full_depthwidth | 54 |  |
| `appC_fineweb` | App. C, tab:fineweb, fig:fineweb | 132 |  |
| `appC_width_2048` | App. C, tab:full_w2048_naive, tab:full_w2048_sp | 20 | 80 GB GPU |
| `appC_w2048_multiseed` | App. C, tab:w2048_multiseed | 24 | 80 GB GPU |
| `appC_depth_1p88b` | App. C, tab:depth_1p88b | 28 |  |
| `appC_chinchilla_1p24b_train, _eval` | App. C, the 24.9B-token 1.24B run | 2 | 4 GPUs of 80 GB or more, then the eval image |
| `appC_finegrained_lr` | App. C, tab:full_finegrained | 42 |  |
| `appC_gla` | App. C, tab:gla | 9 |  |
| `appC_mamba2` | App. C, tab:full_mamba2_naive, tab:full_mamba2_sp | 24 |  |
| `appC_nemotron_mha` | App. C, MHA rows of tab:nemotron_mha_vs_gqa | 60 |  |
| `appC_nemotron_production` | App. C, tab:nemotron_production | 15 |  |
| `appC_nemotron_long` | App. C, the two Nemotron-H runs at about 20 tokens per parameter | 2 | up to 3 days per job; resubmit to continue |
| `appC_sp_fair` | App. C, tab:full_sp_fair | 20 |  |
| `appD_convergence` | App. D, tab:convergence | 156 |  |
| `appD_multiseed` | App. D, fig:multiseed | 36 |  |
| `appD_batchsize` | App. D, tab:batchsize | 112 |  |
| `appD_seqlen` | App. D, tab:seqlen; the seq-2048 sweep in the text | 90 |  |
| `appD_tm_ratio` | App. D, fig:tm_ratio | 252 |  |
| `appD_serial_ratio` | App. D, tab:serial_ratio, tab:serial_ratio_loss | 504 |  |
| `appD_grad_clip` | App. D, gradient clipping | 24 |  |
| `appE_coord_check` | App. E, coordinate-check figures, tab:coord_check_spread | 12 | width 2048 needs an 80 GB GPU |
| `appE_gradient` | App. E and §5, tab:vankadara_step1_split | 216 |  |
| `appE_gradient_norm_init` | App. E, tab:gradient_norm_init | 15 |  |
| `appE_gradient_rms` | App. E, fig:appendix_gradient_rms | 1 |  |
| `appE_optimizer` | §5 tab:optimizer_ablation; App. E optimizer tables, tab:sgd_extended included | 415 |  |
| `appE_stable_scatter` | App. E, fig:stable_scatter_appendix | 108 |  |

The serial approximated rows of `tab:max_stable_lr` labelled η_A = η_base · N_u run through `scripts/phase1/run.py 1c --a-lr-mult N_u`, since the runner's default for that scheme is now η_A = η_base / N_u. The §4 downstream numbers were computed with lm-eval 0.4.11; the eval image has 0.4.12, with the same six task definitions, and those evaluations were not rerun under it.

**Earlier learning-rate decay.** Some results were computed with an earlier `training/scheduler.py`, in which every parameter group decayed to the same absolute `min_lr` (1e-6) rather than by one shared factor: `fig:multiseed`; batch sizes 8, 16 and 32 of `tab:batchsize`; `tab:seqlen` (128 to 1024); `fig:tm_ratio`; `tab:full_w2048_naive` and `tab:full_w2048_sp`; the SP, naïve and η_A = η_base · N_u rows of `tab:max_stable_lr`; the SP, naïve and approximated curves of `fig:phase2_depth_scaling`; and `fig:lr_trajectory`. The two versions differ only during the decay, by at most 1e-6 in a group's learning rate, and not at all under SP. Where runs exist under both (FineWeb-Edu, 92 configurations), the optimal learning rate was the same in every sweep and final losses differed by a median of 0.007 nats (validation) and 0.012 (training), run-to-run variation included.

## Baselines

The Pythia-410M and Mamba-370M rows of `tab:downstream` were trained with [GPT-NeoX](https://github.com/EleutherAI/gpt-neox) (EleutherAI, Apache-2.0), which this repository does not contain. It has the model configs (`configs/baselines/`), scripts for data conversion, training, Hugging Face conversion and evaluation (`scripts/baselines/`, `scripts/convert_neox_to_hf.py`), and an image recipe (`container/baselines/hybrid-mup-baselines.def`: GPT-NeoX `d12c771`, DeeperSpeed `91d1c55`, the paper's baseline image's package versions as constraints). That image matches the paper's in the packages GPT-NeoX uses and in 20-iteration training losses; five packages differ on purpose (`container/baselines/constraints-lm-eval.txt`) so that GPT-NeoX's lm-eval integration imports. These scripts were not rerun at full length and use fixed paths under `data/` and `results/`.

```bash
sbatch scripts/baselines/slurm_convert_data.sh  # the GPT-NeoX-tokenized corpus (see Data) to Megatron format
mkdir -p data/tokenizers/pythia                 # the tokenizer GPT-NeoX reads (byte-identical to the paper's)
curl -L -o data/tokenizers/pythia/tokenizer.json \
    https://huggingface.co/EleutherAI/pythia-410m-deduped/resolve/main/tokenizer.json
export CONTAINER_DIR=/path/to/images            # holding hybrid-mup-baselines.sif and hybrid-mup.sif
sbatch scripts/baselines/slurm_pythia.sh        # 2 GPUs, 38k steps, to results/fineweb_stage2/
sbatch scripts/baselines/slurm_mamba.sh         # 2 GPUs, 38k steps, to results/fineweb_stage2_mamba/
sbatch scripts/baselines/slurm_convert_eval.sh  # Hugging Face conversion, then lm-eval 0.4.11 in the training image (transformers 4.57.6)
```

## Run-to-run variation

Runs are not bitwise reproducible on GPU. A fixed `--seed` fixes the initialization and data order, but GPU kernels do not fix the order of floating-point reductions, so two runs of one configuration part after a few steps. Repeated full-length runs differed by about 1e-3 nats on the mean of the last 100 training steps (largest 8.6e-3); compare such means rather than a single step's loss. Short measurement runs (`scripts/measure.py`, 200 steps at LR 1.0) vary more. The paper reads `tab:condition2_gap` against this: as its caption states, same-seed reruns of the AdamW rows leave a run-to-run floor of about 20% in Δβ. In the stable-window scatter (App. E), the pooled excess kurtosis was 4.8 in the figure's runs and 5.0 to 6.9 in reruns.

## Hardware

The results were computed on NVIDIA A6000 (48 GB), A5000 (24 GB) and A100 (80 GB) GPUs, one GPU per run except where the sbatch header asks for more. Static memory estimates undercount Mamba's selective-scan intermediates by roughly 4x. In total, about 5,500 GPU-hours over 4,500+ configurations (App. A).

## License

MIT; see [`LICENSE`](LICENSE). `third_party/muon.py` and `third_party/sophia.py` are copied unchanged from their authors' repositories under MIT ([`third_party/`](third_party/README.md) has the sources and licenses). `configs/baselines/pythia_410m.yml` is adapted from [EleutherAI/pythia](https://github.com/EleutherAI/pythia) (Apache-2.0). GPT-NeoX (Apache-2.0) is not included; the baselines' recipe clones it.

## Citation

```bibtex
@article{seo2026learning,
  title={Learning Rate Transfer for Hybrid Transformer-SSM Architectures},
  author={Seo, Jimin and Lee, Gyubok and Jo, Yeonsik and Yoo, Kiwoong and Kim, Yeongoon and Oh, Minhae and Koo, Jin Woo and Kim, Suhwan and Lee, Nakyung and Seol, Minsik and others},
  journal={arXiv preprint arXiv:2610.01172},
  year={2026}
}
```
