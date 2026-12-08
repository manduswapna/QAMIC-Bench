# Experimental protocol (verified historical record)

**Study scope:** text-only Uli Question 2, independent English and Tamil XLM-RoBERTa classifiers. Do not describe this study as multimodal or as English-to-Tamil transfer.

## Development experiments

| Parameter | Historical setting |
|---|---|
| Backbone | `xlm-roberta-base` |
| Languages | English (`en`), Tamil (`ta`) |
| Candidate weighting regimes | Uniform; fixed weak-label discount; pooled annotator-adaptive; question-specific annotator-adaptive |
| Seeds | 42, 123, 456, 789, 2026 |
| Total runs | 40 development fits |
| Epochs | 3 |
| Batch size / gradient accumulation | 2 / 8 |
| Maximum token length | 128 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Fixed weak weight | 0.5 |
| Reliability prior / prior strength | 0.65 / 20 |
| Frozen selection | Fixed weak discount, seed 42; selected before original test |

**Source-of-truth:** `configs/frozen_study.json`, historical stage scripts, evidence reports and locally preserved frozen decision lock. Some preprocessing specifics must be checked in stage source prior to claiming them in the manuscript.

## Frozen held-out test (consumed once)

| Language | Eligible n | Accuracy | Macro-F1 | Positive recall |
|---|---:|---:|---:|---:|
| English Q2 | 1103 | 0.695376 | 0.650562 | 0.478149 |
| Tamil Q2 | 1134 | 0.835097 | 0.831074 | 0.867079 |

The reference is an unadjudicated majority-vote annotator proxy, **not expert gold**. No new test inference should be run. All 12 exploratory paired development comparisons remained nonsignificant after Holm adjustment.
