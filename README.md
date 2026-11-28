# anytime-valid
Stopping Criteria for Neural Network Training — Reproduction Code

Code and logged runs accompanying our manuscript on stopping criteria for neural
network training. The repository implements a calibrated stopping rule built from
betting e-values on paired per-example validation differences, several baseline
criteria, and a replay-based evaluation harness that lets every criterion be
compared on identical training trajectories.

This document describes only how to reproduce the manuscript's tables and figures.
Findings and interpretation are in the manuscript itself.

---

## Repository layout

```
requirements.txt                  pinned environment
src/stopping_criterion/
  criteria.py                     stopping rules: betting e-values, windowed grids,
                                  early stopping, CDSC, uncorrected z-test
  synthetic.py                    synthetic risk trajectories and per-example loss generator
experiments/
  phase0/                         synthetic experiments (known population risk)
    run_phase0.py                 null / change / gradual calibration
    calibrate_slack.py            multiplicity slack and detection-delay scaling
    run_stress.py                 double descent, grokking, validation-size sweep
    robustness.py                 worst-case regret across regimes at fixed configs
    results/                      generated summary CSVs
  phase1/                         real-data experiments
    train_and_log.py              MLP / CNN training with per-example logging
    train_transformer.py          bert-tiny fine-tuning with step-level logging
    replay_and_compare.py         default-config comparison and reference baselines
    drift_diagnostic.py           detectability margin and trajectory descriptors
    paired_stats.py               paired bootstrap contrasts
    frontier.py                   oracle compute–regret frontier
    nested_tuning.py              validation-tuned (nested) comparison
    sweep_alpha.py                significance-level sensitivity
    sweep_eps.py                  improvement-exhaustion sensitivity
    plot_all_from_csv.py          generates all manuscript figures from CSVs
    runs/                         per-run logs (logs.npz) and summary CSVs
    figures/                      generated PDF / PNG figures
data/                             raw datasets (not tracked; downloaded on demand)
notes/                            chronological research logs; not the source of
                                  truth for manuscript numbers
```

---

## Setup

Python 3.12 was used throughout.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Two version constraints matter and are already reflected in `requirements.txt`:

- `transformers` must be from the 4.46 line. Newer releases require `torch >= 2.6`
  and **silently disable PyTorch** when it is absent, which surfaces later as an
  unrelated tokenizer error.
- `datasets` must be compatible with `huggingface-hub` 0.x. Newer `datasets`
  releases require `huggingface-hub >= 1.31`.

Verify the environment before running anything:

```bash
python3 -c "import torch, transformers, datasets, huggingface_hub as h; from transformers.utils import is_torch_available; print('torch', torch.__version__, '| transformers', transformers.__version__, '| datasets', datasets.__version__, '| hub', h.__version__, '| torch available:', is_torch_available())"
```

`torch available` must be `True`.

---

## Reproducing the manuscript

All commands are run from the repository root.

### Path A — from the committed logs (recommended, a few minutes)

The per-run logs in `experiments/phase1/runs/` are tracked, so every table and
figure can be regenerated without retraining.

**1. Check log integrity.** Each run family must report a single log shape:

```bash
python3 -c "import numpy as np,glob,collections; [print(p, dict(collections.Counter(np.load(d+'/logs.npz')['val01'].shape for d in glob.glob('experiments/phase1/runs/'+p+'_seed*')))) for p in ['digits','digits_n10','digits_n20','digits_n40','mnist','cifar10','cifar10_n10','cifar10_n20','cifar10_n40','cifar10_noisy','mrpc_bert-tiny','rte_bert-tiny']]"
```

Two different shapes for one family means mixed evaluation budgets or validation
sizes; do not proceed until this is resolved.

**2. Regenerate the detectability summaries.** The `--all` flag discovers every run
family and merges into the existing CSV rather than overwriting it.

```bash
python3 experiments/phase1/drift_diagnostic.py --eps 0.0   --all
python3 experiments/phase1/drift_diagnostic.py --eps 0.001 --all
```

**3. Regenerate the per-dataset comparisons.** The loop below is bash/zsh syntax;
each script can equally be invoked on one dataset at a time.

```bash
ALL="digits digits_n10 digits_n20 digits_n40 mnist cifar10 cifar10_n10 cifar10_n20 cifar10_n40 cifar10_noisy mrpc_bert-tiny rte_bert-tiny"
BASE="digits mnist cifar10 cifar10_noisy mrpc_bert-tiny rte_bert-tiny"

for ds in $ALL; do
  python3 experiments/phase1/replay_and_compare.py --dataset "$ds"
  python3 experiments/phase1/paired_stats.py       --dataset "$ds"
done

for ds in $BASE; do
  python3 experiments/phase1/frontier.py      --dataset "$ds"
  python3 experiments/phase1/nested_tuning.py --dataset "$ds"
done

python3 experiments/phase1/sweep_alpha.py --dataset digits
python3 experiments/phase1/sweep_alpha.py --dataset mnist
```

**4. Regenerate the synthetic experiments.**

```bash
python3 experiments/phase0/run_phase0.py
python3 experiments/phase0/calibrate_slack.py
python3 experiments/phase0/run_stress.py
python3 experiments/phase0/robustness.py
```

**5. Generate all figures.**

```bash
python3 experiments/phase1/plot_all_from_csv.py
```

Figures are written to `experiments/phase1/figures/` as PDF (for the manuscript)
and PNG (for inspection). Every plotted value is read from a CSV produced by the
steps above; no measurements are hardcoded in the plotting script.

### Path B — regenerating the training logs from scratch

Only needed if you want to verify the training pipeline itself. Expect roughly six
CPU-hours for the real-data runs; a GPU reduces this substantially. The
`--skip-existing` flag skips runs whose logs are already present, so this can be
resumed safely.

```bash
# MLP / CNN runs
python3 experiments/phase1/train_and_log.py --dataset digits        --n-runs 20 --skip-existing
python3 experiments/phase1/train_and_log.py --dataset mnist         --n-runs 20 --skip-existing
python3 experiments/phase1/train_and_log.py --dataset cifar10       --n-runs 20 --skip-existing
python3 experiments/phase1/train_and_log.py --dataset cifar10_noisy --n-runs 20 --skip-existing

# controlled label-noise interventions
python3 experiments/phase1/train_and_log.py --dataset digits  --n-runs 20 --label-noise 0.1 --run-tag n10 --skip-existing
python3 experiments/phase1/train_and_log.py --dataset digits  --n-runs 20 --label-noise 0.2 --run-tag n20 --skip-existing
python3 experiments/phase1/train_and_log.py --dataset digits  --n-runs 20 --label-noise 0.4 --run-tag n40 --skip-existing
python3 experiments/phase1/train_and_log.py --dataset cifar10 --n-runs 20 --label-noise 0.1 --run-tag n10 --skip-existing
python3 experiments/phase1/train_and_log.py --dataset cifar10 --n-runs 20 --label-noise 0.2 --run-tag n20 --skip-existing
python3 experiments/phase1/train_and_log.py --dataset cifar10 --n-runs 20 --label-noise 0.4 --run-tag n40 --skip-existing

# transformer fine-tuning
python3 experiments/phase1/train_transformer.py --dataset mrpc --n-runs 20 --n-epochs 20 --skip-existing
python3 experiments/phase1/train_transformer.py --dataset rte  --n-runs 20 --n-epochs 20 --skip-existing
```

Then run steps 1–5 of Path A.

**`--n-epochs 20` is required for the transformer runs.** The script default is 10,
which produces a different number of evaluation points and makes the new logs
incompatible with the existing ones. The analysis scripts read the evaluation
count from the first run only, so a mismatch is silent rather than an error.

Raw datasets are downloaded automatically into `data/` on first use. GLUE tasks are
fetched via `datasets`, with a fallback to the parquet mirror if script-based
loading is unavailable.

---

## Reproduction map

| Manuscript artifact | Producing script |
|---|---|
| Detectability summary (`tab:drift`) | `drift_diagnostic.py --eps 0.0 --all` |
| Margin vs. firing (`fig:margin`) | `drift_diagnostic.py` + `replay_and_compare.py` |
| Selection-value forest plot (`fig:selection_forest`) | `drift_diagnostic.py` + `paired_stats.py` |
| Severity vs. selection value (`fig:selection`) | `drift_diagnostic.py` + `paired_stats.py` |
| Label-noise intervention panels (`fig:sweep_panels`) | `drift_diagnostic.py` + `paired_stats.py` |
| Default-config comparison (`tab:default`) | `replay_and_compare.py` |
| Oracle frontier (`fig:frontier`) | `frontier.py` |
| Validation-tuned comparison (`tab:nested`) | `nested_tuning.py` |
| Synthetic stress regimes (`tab:stress`, `fig:stress`) | `phase0/run_stress.py` |
| Validation-size sweep (`tab:smallm`) | `phase0/run_stress.py` |
| Worst-case robustness (`tab:robust`) | `phase0/robustness.py` |
| Multiplicity slack and delay scaling | `phase0/calibrate_slack.py` |
| Null calibration | `phase0/run_phase0.py` |
| Significance-level sensitivity | `sweep_alpha.py` |
| Retargeted margins | `drift_diagnostic.py --eps 0.001 --all` |

---

## Implementation notes

**Granularity.** For the MLP and CNN runs an evaluation point is one epoch. For the
transformer runs it is every ten optimizer steps, because fine-tuning spans too few
epochs for epoch-level monitoring. Window sizes and patience values are therefore
expressed in evaluation points throughout.

**Splits.** MLP/CNN datasets use stratified 70/15/15 train/validation/test splits.
GLUE test labels are not public, so the GLUE training split is divided into
train/validation and the GLUE validation split serves as the held-out test set.

**Optimization.** Constant learning rate with no schedule, and no weight decay, so
that stopping behaviour is not confounded by schedule-induced transients.

**Numerics.** Betting evidence is accumulated and compared in log space
(`return_log=True`) to avoid overflow. This is decision-identical to comparing the
exponentiated capital, since the exponential is monotone.

**Known artifacts.** Transformer logs contain a duplicated final evaluation point
when the total step count is divisible by the evaluation interval. This is
consistent across runs and was deliberately left unchanged mid-study; correcting it
would make new logs incompatible with existing ones.

**Reproducibility limits.** Training is seeded, but bitwise reproduction of
trajectories is not guaranteed across hardware or BLAS threading configurations.
Two nominally identical configurations in this study differ slightly for this
reason; both are retained rather than merged.
