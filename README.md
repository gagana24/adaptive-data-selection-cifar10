# Improving Image Classification Learning Efficiency Through Adaptive Data Selection

Code for the CS 5100 final project by Karthikeya Rahul Malladi and Gagana Chakrabhavi Venkatappa
(Northeastern University).

The project studies pool-based active learning on CIFAR-10, starting from a deliberately
imbalanced labeled set (160 images for each of five majority classes, 40 for each of five
minority classes). Two acquisition algorithms are implemented from scratch and compared with
MC entropy and BADGE under a fully paired protocol: 5 rounds of 500 labels (1,000 to 3,500
labels), 5,000 candidates per round, 3 seeds, CPU only.

- **BALD with MC dropout**: selects images on which dropout samples of the network disagree.
- **Class-Balanced BADGE**: splits each BADGE batch across predicted classes in proportion to
  how far each class is below an even share of the labeled set.

## Project structure

```
.
├── al/                          core library
│   ├── data.py                  CIFAR-10 download and loading, imbalanced initial split, candidate sampling
│   ├── model.py                 small CNN (3 conv blocks, 128-d feature layer, dropout)
│   ├── train.py                 training loop, augmentation, MC-dropout and embedding inference, metrics
│   └── strategies.py            acquisition functions (see table below)
├── run_experiments.py           main active-learning loop; writes one JSON file per run
├── analysis/
│   ├── analyze.py               learning curves, per-class plots and summary tables of the main study
│   ├── analyze_improvements.py  tables and plots for the follow-up variants
│   ├── analyze_bald.py          BALD vs. entropy on the round-0 model, sensitivity to the number of MC passes
│   ├── check_bn_artifact.py     retraining check for the accuracy dip at 2,500 labels
│   └── make_report_figures.py   every figure in the report, plus the plotted numbers as JSON
├── results/
│   ├── raw/                     one JSON per (method, seed): per-round metrics, class counts, selected image IDs
│   ├── cache/                   round-0 model of each seed (shared by all methods)
│   ├── summary.md, summary.json main-study tables, including per-seed paired differences
│   ├── improvements.md          follow-up variant tables
│   ├── bald_analysis.json       output of analyze_bald.py
│   └── bn_artifact_check.json   output of check_bn_artifact.py
└── requirements.txt
```

### Acquisition strategies (`al/strategies.py`)

| Key | Method |
|---|---|
| `random` | uniform sampling (used only to build the labeled sets of the 2,500-label check) |
| `entropy` | predictive entropy of the MC-dropout mean (T = 10) |
| `bald` | BALD with MC dropout (T = 10) |
| `badge` | BADGE: gradient embeddings + k-means++ seeding |
| `cb_badge` | Class-Balanced BADGE: deficit-proportional per-class quotas |
| `bald_t20` | follow-up: BALD with T = 20 |
| `cb_badge_v2` | follow-up: quotas measured against the post-batch target |
| `cb_badge_v3` | follow-up: v2 with difficulty-weighted class targets |

### Paired protocol

Within a seed, every method shares the initial labeled set, the round-0 model, the network
initialisation of every round and the candidate draw of every round. Candidates are drawn from
the initial unlabeled pool with a generator seeded by (seed, round), so all methods receive the
same candidate IDs; each method then drops the candidates it has already labeled.

## Setup

Python 3.9 or later.

```
pip install -r requirements.txt
```

CIFAR-10 is downloaded automatically to `data/` on first use.

## Reproducing the results

All commands are run from the repository root.

```
python run_experiments.py
python -m analysis.analyze
python -m analysis.analyze_improvements
python -m analysis.analyze_bald --seed 0
python -m analysis.check_bn_artifact
python -m analysis.make_report_figures
```

- `run_experiments.py` runs every strategy for seeds 0, 1 and 2 (several hours on a CPU).
  Finished runs in `results/raw/` are skipped, and interrupted runs resume from the last
  completed round. Use `--methods` and `--seeds` to run a subset, for example
  `python run_experiments.py --methods bald entropy --seeds 0`.
- A quick smoke test without downloading CIFAR-10:
  `python run_experiments.py --data synthetic --epochs 2 --rounds 2 --seeds 0 --out smoke`.
- The result files from the report are included, so the analysis and figure scripts can be run
  directly without repeating the experiments. Figures are written to `results/figures/` and
  `report_figures/`.
