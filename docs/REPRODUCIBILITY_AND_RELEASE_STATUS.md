# Reproducibility and release evidence

The 40 training runs are historical development experiments. A **single** English Q2, fixed-weak-discount, seed-42 development replay finished all 3 epochs and matched the historical best internal-development macro-F1 (`0.7839721254355401`) and best epoch (`1`). The saved replay checkpoint SHA-256 matched the historical checkpoint:

`9a8c58bf57bba2d0cc9378c52466aaefc5d76085d67b8ae67d78a197a82cfb53`

The replay process failed only during a post-training summary that expected an omitted `uniform` baseline. The historical and replay protocol hashes differ because the replay was isolated. Do **not** claim all 40 runs were independently reproduced or that the pipeline completed without errors.

## Environment record

Step 37 captured Python 3.10.22, PyTorch 2.4.1+cu121, Transformers 4.44.2, tokenizers 0.19.1, and NVIDIA Quadro P5200 Max-Q 16 GB. This is a recorded working environment, **not** a verified fully portable lock. See `docs/STEP41_ENVIRONMENT_SUMMARY.json` if present.

## Git release status

Before release: verify authors in `CITATION.cff`; approve software ownership and a `LICENSE`; manually inspect the complete staged diff for privacy, third-party licensing, and data rights; confirm desired visibility. No automatic Git commit, tag, remote, or push is performed by the finalization utility. Uli/Tattle dataset license must be handled separately from a software license.
