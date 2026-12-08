# Controlled replay provenance and limitations

One English Uli Q2 fixed-weak-label-discount seed-42 replay completed three epochs. The development macro-F1 matched the archived result (0.7839721254355401), with best epoch 1, and the checkpoint SHA-256 matched the historical checkpoint (`9a8c58bf57bba2d0cc9378c52466aaefc5d76085d67b8ae67d78a197a82cfb53`).

The isolated one-method run failed **after training and saving** in the historical multi-method summary (`KeyError: uniform`). The process did not exit cleanly; protocol hashes differed between contexts. These facts do not establish independent full-pipeline reproduction or cross-machine determinism. The original held-out test was not accessed.

See the existing Step 39 and Step 40 reports for machine-verifiable provenance.
