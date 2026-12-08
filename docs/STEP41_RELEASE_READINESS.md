# QAMIC-Bench — Step 41 release evidence and outstanding decisions

Scope: English and Tamil Uli Question 2 text-only classifiers; no cross-language or multimodal result is claimed.

## Verified evidence

- Historical 40 development runs were reconciled in Step 34.
- The source manifest includes 52 source/notebook entries, checked in this audit.
- Step 25 and Step 26 immutable protocol locks are checked by hash.
- Original Uli held-out evaluation was consumed once in Step 27; do not repeat or tune on it.
- Test majority labels are unadjudicated proxy references, not expert gold.
- A single English Q2 fixed-discount, seed-42 development replay matched the historical result and checkpoint.

## Captured environment (historical P72, not a portable lock)

- Python: 3.10.22
- PyTorch CUDA build: 12.1
- GPU: Quadro P5200 with Max-Q Design
- Package versions are included in `STEP41_ENVIRONMENT_SUMMARY.json`.

## Replay qualification

- Saved development macro-F1 difference: 0.0
- Saved checkpoint byte-identical by SHA-256: True
- Original replay controller exited at postprocessing (missing uniform baseline). This is documented; no complete clean exit is claimed.
- Reproducibility is confirmed for one local English run, not for all 40 runs or across machines.

## Required before public release

1. Confirm repository owners and author ordering; complete `CITATION.cff`.
2. Check authorship and third-party code ownership; choose a software license; upstream dataset licensing remains separate.
3. Perform a human security and privacy review of files to be published; automated filename/token scanning is incomplete.
4. Preserve the environment package inventory; build and test a portable lock if required.
5. Run tests, verify `git status`, review staged files and publish manually only after these checks.

No GitHub push, release creation, test inference, or retraining is performed by this script.
