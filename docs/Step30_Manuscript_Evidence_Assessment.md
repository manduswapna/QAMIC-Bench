# Step 30 — Manuscript evidence audit and contribution assessment

**Research scope:** QAMIC-Bench, verified experiments through Step 29.
**Evidence status:** AUDIT COMPLETED; manuscript completeness remains CONDITIONAL.

## Supported contributions

1. Reproducible comparison of uniform, fixed-discount, pooled-annotator and question-specific-annotator weighting for separate English and Tamil Uli Q2 tasks (40 development runs).
2. Training-only annotation-reliability diagnostics identified clipping-induced collapse and quantified weight distinguishability.
3. Frozen, single-evaluation original Uli Q2 test assessment with verified checkpoints, prespecified seed 42, and 2,237 eligible multiannotator-majority proxy-reference examples.
4. Honest negative ablation findings and descriptive error characterization without test-time model/threshold tuning.

## Verified numeric results

| Metric | English Q2 | Tamil Q2 |
|---|---:|---:|
| Best five-seed mean internal-dev macro-F1 (fixed discount) | 0.7960 | 0.9226 |
| One-time held-out test n | 1,103 | 1,134 |
| Held-out macro-F1 | 0.6506 | 0.8311 |
| Held-out accuracy | 0.6954 | 0.8351 |
| Held-out positive recall | 0.4781 | 0.8671 |
| Held-out false negatives | 203 | 86 |

All twelve matched-seed pairwise tests were nonsignificant after Holm correction. These tests cannot establish superiority or equivalence.

## Claims that must NOT appear as completed outcomes

- Adaptive-weighting predictive superiority; multimodal inference; validated Hindi Q2; cross-language transfer; independent gold-standard expert labels; real-world deployment robustness.
- EDOS sexism and Uli Q2 are distinct constructs and should not be described as interchangeable labels.
- Held-out results must not be used to change thresholds, seeds, methods, model selection, or exclusions.

## Recommended manuscript framing

**Defensible title option:** *Assessing Annotator-Reliability Weighting for Gender-Directed Abuse Detection in English and Tamil: A Reproducible Weak-Supervision Study*.
This is a proposed, narrower title, not a verified official title or a claim that cross-language/multimodal goals are complete.

## Outstanding work, separated from completed results

1. Obtain independent expert adjudication with documented sampling, annotator instructions, and reliability statistics; avoid retroactive changes to the frozen test metrics.
2. Plan a genuinely new, preregistered cross-language experiment and an independent domain evaluation, with a separate untouched evaluation set.
3. Evaluate Hindi Q2 only with a defensible training, model-selection, and held-out protocol.
4. Add multimodal data and experiments only if they are central to the intended final paper; do not imply that text-only tests prove multimodal performance.
5. Prepare a results-grounded manuscript, limitations, reproducibility statement, and license acknowledgment.

## Evidence provenance

The core numeric summaries were independently reconciled across Steps 24, 27, 28, and 29, and the Step 29 ZIP tables/figures were inspected.
No datasets, original test predictions, training, model inference, or external services were accessed by this stage.
