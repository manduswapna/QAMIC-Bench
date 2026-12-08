# QAMIC-Bench: Consolidated Research Results (through Step 28)

**Status:** Evidence consolidation completed; no additional experiments.

## Task definitions

Uli Question 2 evaluates gendered abuse **directed at a person of marginalized gender or sexuality**. It is not the same construct as the EDOS sexism benchmark. English and Tamil models were trained and evaluated separately.

## Development evidence: 40 XLM-RoBERTa runs

The four training-weighting schemes were compared using five fixed seeds in each language on the same original-training-derived records; checkpoints were selected on small strict internal-development sets.

| Language | Weighting scheme | Mean internal-dev macro-F1 ± seed SD |
|---|---|---:|
| EN Q2 | Fixed weak-label discount | 0.7960 ± 0.0114 |
| EN Q2 | Pooled annotator-adaptive | 0.7818 ± 0.0262 |
| EN Q2 | Question-specific adaptive | 0.7248 ± 0.0659 |
| EN Q2 | Uniform | 0.7921 ± 0.0333 |
| TA Q2 | Fixed weak-label discount | 0.9226 ± 0.0252 |
| TA Q2 | Pooled annotator-adaptive | 0.9211 ± 0.0169 |
| TA Q2 | Question-specific adaptive | 0.9210 ± 0.0089 |
| TA Q2 | Uniform | 0.9188 ± 0.0306 |

All 12 exact matched-seed sign-flip pairwise comparisons were nonsignificant after Holm correction. The best mean development result (fixed discount) is **not** proven superior. Question-specific adaptive weighting was worse than all baselines across all five English seeds.

## One-time frozen original-test results

| Language | Eligible n | Accuracy | Macro-F1 (95% sample bootstrap CI) | Positive recall |
|---|---:|---:|---:|---:|
| EN Q2 | 1,103 | 0.6954 | 0.6506 [0.6210, 0.6792] | 0.4781 |
| TA Q2 | 1,134 | 0.8351 | 0.8311 [0.8077, 0.8521] | 0.8671 |

The fixed method and seed 42 were selected before original-test inference; the prediction rule was argmax logits. Eligible records were frozen in Step 26 (English 1,103; Tamil 1,134). The reference is an **unadjudicated multiannotator majority**, not independently verified gold.

## Frozen error analysis

| Language | True negative | False positive | False negative | True positive | False-negative rate |
|---|---:|---:|---:|---:|---:|
| EN Q2 | 581 | 133 | 203 | 186 | 0.5219 |
| TA Q2 | 386 | 101 | 86 | 561 | 0.1329 |

## Interpretation and mandatory limitations

- English positive recall of 0.4781 is a substantial limitation: 203 of 389 positive proxy-reference examples were missed.
- The two language results are not controlled cross-lingual transfer, and do not represent a multimodal evaluation.
- The single-annotator weak labels used in training and the majority labels used for testing are not adjudicated gold.
- Seed-level development comparisons are exploratory, because the same small development sets were repeatedly examined.
- Sample bootstrap confidence intervals condition on the selected fixed model and cannot quantify seed variability.
- No test-driven threshold changes, additional model selection, retraining, or sample exclusion are justified after Step 27.
- Hindi Q2, cross-language transfer, multimodal evaluation, and actual Step 8 independent human review remain uncompleted.
- The older Step 15 approval-gated report is obsolete; the later verified Step 17 replays supply the development comparison evidence. It is not an authorization requirement.

## Future work (not completed results)

A distinct preregistered evaluation should address multilingual transfer and independent annotation when feasible. Do not present these proposed analyses as completed findings.
