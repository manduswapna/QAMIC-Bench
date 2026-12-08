# Source provenance and honest research boundaries

## What this repository contains

- The historical Step 6–31 Python scripts and corresponding Jupyter notebooks, copied byte-for-byte from the available implementation artifacts.
- An earlier broad research notebook for Steps 1–5. It contains exploratory HASOC/MAMI/cross-modal scaffolding, **not validated multimodal results**.
- The two original `qamic` helper modules and the selected completed aggregate reports, six source publication figures, and publication tables.
- A new packaging-only read-only auditing CLI and a runner which blocks Step 27. The helper CLIs are not claimed to have been used in the published experiment.

## Historical versions

Step 10 uses `Corrected_Final`, Step 15 uses `Provenance_Verified`, and Step 16 uses `Tamil_Q2_No_Approval_Gate`. The obsolete Step 15 approval-gated implementation is intentionally not the authoritative script. One available intermediate Step 23 JSON report has status PARTIALLY_COMPLETED; the later Step 24 consolidation and Step 29/30 audits document all 40 completed runs. Historical scripts may contain outdated instructions; the final evidence hierarchy is Steps 24–31.

## Test-set integrity

The original held-out Uli Q2 evaluation was completed one time in Step 27. The existing test is **consumed** for any new model tuning or model selection. No repeated testing, threshold selection, checkpoint re-selection, or new exclusions based on it are permitted. Source code is shared for transparency; publishing it is not permission to rerun the already-consumed test under an independence claim. A fresh independent replication requires its own clean data and protocol.

## Evidence boundaries

- Uli Q2 is not EDOS sexism. English and Tamil were trained and assessed separately.
- The Uli Q2 strict majority reference is an unadjudicated proxy, not expert gold labels.
- The four-method, five-seed development ablation covers 40 fits. None of the twelve paired comparisons was significant after Holm adjustment.
- English frozen test macro-F1 0.650562 and positive recall 0.478149; Tamil macro-F1 0.831074 and positive recall 0.867079.
- Hindi, cross-language transfer, multimodal fusion, independent expert adjudication, and real-world deployment were not evaluated in this completed experiment.
- Local source datasets, saved weights, and full optimizer checkpoints are **not bundled**. This package preserves scripts and summary evidence but by itself is **not** a byte-identical end-to-end replay.

## Upstream data and licensing

Uli/Tattle dataset: https://github.com/tattle-made/uli_dataset (CC BY 4.0 per original research audit; confirm current LICENSE file in upstream repository). Code license does not license third-party data. EDOS data has its own original distribution and applicable conditions. Do not redistribute sensitive user-generated posts, annotator identifiers, original test rows, or model checkpoints unless licensed and reviewed.

## Reproducing and releasing

Restore official datasets according to upstream instructions, place raw files in `data/raw`, create the existing expected step output manifests in order, and compare SHA-256 fingerprints before invoking any research stage. On Windows, use `QAMIC_ROOT` to point to the existing `E:\QAMIC_Bench_Full_Research` directory.

For a third-party, independent fully trained replication, publish the exact training split manifests (subject to license/privacy), complete package lock, model-weight fingerprints, and dataset snapshots or content-addressed acquisition instructions. Those original bytes were not in the uploaded code artifacts and have not been fabricated here.
