# QAMIC-Bench: Auditable Weak Supervision for Gender-Directed Abuse Detection

GitHub-ready **research code and evidence archive** for the completed **English/Tamil, text-only Uli Question 2** experiments. Manuscript title and journal venue are still being refined.

> Status: historical code from Steps 6–31 plus the earlier research notebook and completed aggregate evidence. This archive packages the implementation; it does **not** claim a newly rerun end-to-end replication. The one-time original test was already consumed in Step 27.

## Quick overview

| Evaluation | English Uli Q2 | Tamil Uli Q2 |
|---|---:|---:|
| Original-test eligible records | 1,103 | 1,134 |
| Frozen macro-F1 | 0.6506 | 0.8311 |
| Frozen accuracy | 0.6954 | 0.8351 |
| Positive recall | 0.4781 | 0.8671 |

Four development weighting regimes (uniform, fixed weak-label discount, pooled annotator-adaptive, question-specific annotator-adaptive) × five seeds × two languages = **40 development fits**. All twelve exploratory paired tests were nonsignificant after Holm correction. Fixed weak-label discount, seed 42, was frozen before the one-time original-test evaluation. Majority-vote references were **not expert-adjudicated gold**.

## Repository layout

```text
QAMIC_Bench_GitHub_Reproducibility/
├── README.md
├── LICENSE_TO_CHOOSE.md       # Owner must choose code license before publication
├── requirements.txt
├── environment.yml
├── .gitignore
├── configs/
│   ├── frozen_study.json
│   ├── environment_reference.txt
│   └── code_source_manifest.json
├── qamic/                     # Original preprocessing / visualization helpers
├── qamic_repo/                # NEW read-only packaging audit + safe CLI
├── stages/                    # Historical, exact Step 06–31 Python scripts
├── notebooks/
│   ├── legacy/                # Earlier exploratory full research notebook
│   └── stages/                # Historical Step 06–31 Jupyter notebooks
├── evidence/
│   ├── reports/               # Selected aggregate JSON reports only
│   ├── tables/                # Aggregate CSVs only
│   └── figures/               # Previously generated summary figures
├── docs/                      # Planning and methodological limitations
├── tests/                     # Archive audit and test-reuse safety checks
├── data/raw/                  # EMPTY; acquire from official sources
├── data/processed/            # EMPTY; never commit original posts/annotations
└── outputs/                   # EMPTY; generated locally
```

## Install

On Windows 11 / Anaconda, from a terminal in this repository:

```bat
conda create -n qamic_full python=3.10 -y
conda activate qamic_full
python -m pip install -r requirements.txt
python -m pip install pytest
```

Install a CUDA-appropriate PyTorch build from the **official PyTorch selector** for your own GPU and driver. The historical user environment used PyTorch 2.4.1+cu121, Transformers 4.44.2, and Quadro P5200 16GB, but `requirements.txt` has ranges and is **not an exact lockfile**.

## First command: no GPU, no test access

```bat
python -m qamic_repo.audit
python -m pytest -q
```

`qamic_repo.audit` verifies that the archived Python/notebook files match their original file hashes, and that selected completed aggregate reports remain consistent. It does not access any data or train models.

## Stage map

- **Steps 1–5**: earlier dataset acquisition and exploration notebook at `notebooks/legacy/Step01_05_Research_Exploration.ipynb`. This is broad exploratory scaffolding, not a record of completed multimodal training.
- **Steps 6–14**: recorded dataset/annotation audits, preprocessing, split integrity, and pretraining readiness.
- **Steps 15–19, 23**: XLM-R Q2 development and controlled loss-weighting runs. Step 19 runs up to three NEW fits per execution by default. An archived intermediate Step 23 report may say PARTIALLY_COMPLETED; the later consolidated Step 24 report, together with Steps 29–31, is authoritative for the completed 40-run results. Historical scripts are not designed as one-click fresh replication without their input manifests.
- **Steps 20–22, 24**: seed-paired statistics, annotator weight diagnostics, and ablation consolidation.
- **Steps 25–26**: freeze final choice and one-time test protocol.
- **Step 27**: **ALREADY COMPLETED — DO NOT RE-RUN**. Code is archived for inspection only.
- **Steps 28–31**: read-only, post-evaluation error characterization, results consolidation, evidence and manuscript audits.

## Safeguarded command line

For the existing local project, run only stages whose inputs exist and whose execution is methodologically appropriate:

```bat
python -m qamic_repo.cli 29 --project-root "E:\QAMIC_Bench_Full_Research"
```

For historical development stages, the runner requires explicit `--confirm-development-work` and should generally be used only on a clean, separately controlled replication workspace. **The runner always refuses Step 27**.

All historical Python scripts resolve their input/output root from the `QAMIC_ROOT` environment variable. Because these scripts are snapshots of successive local runs, **do not execute them all blindly or assume that rerunning Step 27 provides another independent test**.

## Reproducing the results independently

1. Inspect `docs/PROVENANCE_AND_LIMITATIONS.md`, upstream licenses, and `configs/frozen_study.json`.
2. Acquire the official Uli data from https://github.com/tattle-made/uli_dataset; verify licensing and hashes against the original local manifest. Acquire EDOS independently if reproducing the earlier separate benchmark.
3. Follow the historical stage dependencies (6→14→development→freeze) in a **new clean workspace** while avoiding any access to the existing original-test outcomes for model development.
4. Preserve the original manifests, source hashes, five seeds, training configuration, tokenizer, and checkpoint SHA-256. Training on a new machine may not reproduce floating-point results byte-for-byte.
5. For confirmatory evidence, use a **new genuinely independent held-out evaluation corpus and a preregistered analysis plan**. The existing original-test outcomes are reported for transparency only.

## Citation, ethics, and scope

Cite the original Uli/Tattle release and XLM-R reference. Verify authoritative bibliographic details before completing `CITATION.cff`. Do not reproduce abusive text or sensitive annotator data in public issue tickets or release assets. This is English/Tamil **text-only** gender-directed abuse detection, not multimodal or cross-language transfer.

## Current manuscript status

The manuscript will be refined later. This repository is intended as a transparent code-and-evidence archive; **journal acceptance, SCI Q1 indexing, novel superiority, multimodal completion and complete exact-model replay are not claimed**.
