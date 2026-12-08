# Step 38–40: Controlled development replay and limitations

## Scope and provenance

The QAMIC-Bench research task is **Uli Question 2**, gender-directed abuse against people of marginalized gender or sexuality. English and Tamil text models are trained separately. This experiment is **not multimodal or cross-language transfer**.

The isolated Step 38 replay trained **English Q2, XLM-R base, fixed weak-label discount (0.5), seed 42** for three epochs using existing training-derived records and internal-development data. The original Uli test was **not** accessed or evaluated again.

- Historical internal-development macro-F1: **0.783972125436**.
- Replay internal-development macro-F1: **0.783972125436**.
- Both best epochs: **1**.
- Checkpoint SHA-256 (both historical and replay): `9a8c58bf57bba2d0cc9378c52466aaefc5d76085d67b8ae67d78a197a82cfb53`.
- Three replay epoch macro-F1 values: **0.783972125436**, **0.763150161622**, **0.753409090909**.
- Replay checkpoint size: **1,112,205,008 bytes**.

## Reporting exception and optional repair

Training and the best checkpoint were saved before `publish_progress()` raised `KeyError: 'uniform'`.
The historical `stages/step19.py` reports `paired[name] - paired['uniform']`, but the isolated replay intentionally contains **only one regime**. The absent baseline is **not** evidence of failed training. The historical script is **not modified**.

The new `tools/summarize_existing_development_runs.py` creates a CSV of *already saved* per-run development metrics. It writes an empty comparison where no matched uniform baseline exists, rather than inventing one. It never trains or runs inference.

Example from a repository root (replace the project path if required):

```powershell
python tools/summarize_existing_development_runs.py --run-root "<LOCAL_PROJECT_ROOT>\outputs\step38_en_fixed_seed42_replay" --out "<LOCAL_PROJECT_ROOT>\outputs\step39_replay_validation\step40_safe_summary.csv"
```

## Evidence status

Historical source and report reconciliation, a **single-run metric match**, and **byte-identical saved checkpoint** have been verified using SHA-256. The replay process did **not** exit normally because of a post-training summary bug; its isolated protocol hash differs from the historical one. These findings **do not establish** independent cross-hardware determinism, a completely clean-environment training reproduction, replication of all 40 runs, or independent held-out-test replication.

No original-test retuning, checkpoint selection, extra exclusions, or new test inference is justified. The original one-time held-out evaluation (English n=1,103; Tamil n=1,134) must remain frozen.

## Release tasks still pending

- Choose a software license after checking ownership and included-source obligations.
- Complete verified author information in `CITATION.cff`.
- Package a resolved environment lock, and document platform/CUDA requirements.
- Conduct any future clean-environment replication on **development-only data**, and report numerical differences without overwriting historical artifacts.
