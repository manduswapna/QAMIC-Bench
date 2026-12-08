# QAMIC-Bench — Step 31 Manuscript Contribution Finalization

**Evidence status:** Audited planning package, not completed manuscript; no new experiments.  
**Article scope:** English and Tamil Uli Question 2 (gendered abuse directed at marginalized gender or sexuality). This is not EDOS sexism, cross-language transfer, or multimodal detection.

## Proposed title

Assessing Annotator-Reliability Weighting for Gender-Directed Abuse Detection in English and Tamil: A Reproducible Weak-Supervision Study

## Contribution statements (appropriately qualified)

1. A controlled, reproducible comparison of four loss-weighting schemes in separately trained English and Tamil Q2 models (40 development fits across five fixed seeds per language).
2. Training-only annotator-agreement analysis demonstrates saturation of pooled English quality weights and shows that question-specific estimation improves **weight distinguishability**, not observed predictive superiority.
3. A frozen, single-use held-out evaluation of prespecified fixed-discount seed-42 checkpoints on 2,237 strict multiannotator-majority proxy-reference records, with auditable sample and checkpoint locks.
4. An honest negative ablation and reference-conditional error analysis: no Holm-adjusted comparison shows significance, while English test recall is limited.

## Key evidence

| Metric | English Q2 | Tamil Q2 |
|---|---:|---:|
| Best five-seed mean development macro-F1 (fixed discount) | 0.7960 | 0.9226 |
| Frozen original-test eligible n | 1,103 | 1,134 |
| Frozen test macro-F1 | 0.6506 | 0.8311 |
| Frozen test accuracy | 0.6954 | 0.8351 |
| Frozen test positive recall | 0.4781 | 0.8671 |
| False negatives | 203 | 86 |

**Interpretive boundary:** All 12 matched-seed pairwise tests remained nonsignificant after Holm correction. The held-out majority-vote reference is unadjudicated, not gold. The frozen original test was used once; no test-driven model, seed, threshold, or exclusion changes are justified.

## Section-by-section manuscript plan

### Abstract
Concise scoped problem, methods, 40 development runs, frozen 2,237-record test outcomes, negative results, limitations. Evidence: C02; C03; C04; C05; C09; C10.

### 1. Introduction
Gender-directed abuse detection and weak-supervision reliability; avoid broad multimodal framework claims. Evidence: C02; C03; C09.

### 2. Related Work
Prior evidence on Uli Q2, weak supervision, agreement modelling, multilingual abuse detection; citations require independent verification. Evidence: Literature not established in these empirical reports.

### 3. Data and Task Definition
Uli Q2 definition, source license/provenance, English/Tamil partitions, single-vote vs multivote labels, strict split/quarantine rules. Evidence: C02; C09.

### 4. Methods
XLM-R Base and four weighting conditions; fixed seeds, frozen dev selection, annotator-agreement shrinkage, question-specific diagnostic. Evidence: C03; C06; C07; C08.

### 5. Experimental Protocol
Train/internal dev and one-time original-test; sample counts, selected method and seed 42, argmax, intervals/statistical tests. Evidence: C03; C04; C05; C09.

### 6. Results
Five-seed ablations; 12 paired tests; frozen held-out metrics and confusion matrices; generalization gaps. Evidence: C03; C04; C05; C08; C09; C10; C11.

### 7. Discussion
Weight clipping and identifiability; negative ablation; high English false-negative rate; comparison boundaries. Evidence: C05; C06; C07; C08; C10; C11.

### 8. Limitations and Ethics
Proxy labels not gold; tiny repeatedly used development sets; no Hindi/transfer/multimodal/expert review; privacy/harmful content reporting. Evidence: C12; C13; C14; C15; C16; C17; C18.

### 9. Reproducibility and Data Availability
Official source acknowledgement and CC BY 4.0 verification, hashes, frozen checkpoints, code versions, output audit. Evidence: C02; C03; C09.

### 10. Conclusion
Supported results and documented limitations; avoid predictive superiority claim. Evidence: C04; C05; C09; C10.

## Publication assets

- **Table 1**, 6. Results: Five-seed mean ± SD internal development macro-F1. *Exploratory development evidence*. Source: `Table1_Four_Method_Development_Ablation.csv` in Step 29 ZIP.
- **Table 2**, 6. Results: All 12 paired comparisons; exact sign-flip and Holm correction. *No statistically significant superiority*. Source: `Table2_Twelve_Exploratory_Paired_Tests.csv` in Step 29 ZIP.
- **Table 3**, 6. Results: Preselected seed-42 test accuracy, macro-F1, 95% bootstrap CI. *Proxy-majority labels; one-time held-out evaluation*. Source: `Table3_Frozen_Held_Out_Test_Performance.csv` in Step 29 ZIP.
- **Table 4**, 6. Results: Confusion matrix counts and false negatives. *Avoid test-driven tuning*. Source: `Table4_Frozen_Test_Error_Analysis.csv` in Step 29 ZIP.
- **Table 5**, 6. Results: Class-specific precision, recall and F1. *Reference-conditional, not adjudicated gold*. Source: `Table5_Classwise_Reference_Conditional_Metrics.csv` in Step 29 ZIP.
- **Table 6**, 7. Discussion: Descriptive development-to-test gap. *Different samples; not significance claim*. Source: `Table6_Development_Test_Comparison.csv` in Step 29 ZIP.
- **Figure 1**, 6. Results: English four-method development overview. *Descriptive, seed-level*. Source: `figures/Picture_en_Four_Method_Development.png` in Step 29 ZIP.
- **Figure 2**, 6. Results: Tamil four-method development overview. *Descriptive, seed-level*. Source: `figures/Picture_ta_Four_Method_Development.png` in Step 29 ZIP.
- **Figure 3**, 6. Results: Two frozen held-out results. *Not cross-language transfer*. Source: `figures/Picture_Frozen_Test_Performance.png` in Step 29 ZIP.
- **Figure 4**, 6. Results: English held-out confusion matrix. *Proxy majority*. Source: `figures/Picture_en_Confusion_Matrix.png` in Step 29 ZIP.
- **Figure 5**, 6. Results: Tamil held-out confusion matrix. *Proxy majority*. Source: `figures/Picture_ta_Confusion_Matrix.png` in Step 29 ZIP.
- **Figure 6**, 7. Discussion: Reference-conditional error fractions. *Descriptive not causal*. Source: `figures/Picture_Frozen_Error_Rates.png` in Step 29 ZIP.

## Outstanding research / ethical boundaries

- **Independent adjudication (Not completed):** Recruit independent reviewers with an ethics/privacy-safe procedure; report agreement; do not relabel frozen test post hoc.
- **Hindi Q2 (Not evaluated):** Design independent patient-free text split and model-selection strategy suited to sparse strict labels; freeze before any held-out use.
- **Cross-language transfer (Not evaluated):** Design actual train-language/test-language transfer with a new untouched evaluation corpus and preregistered protocol.
- **Multimodal fusion (Not evaluated):** Only pursue with legitimate public/licensed aligned modalities and independent protocol.
- **Domain robustness (Not established):** Use new external domain, not repeated original Uli test, with prespecified outcome.
- **Step 8 review queue (Partially completed):** Do not describe 144 queued cases as independently annotated; report queue creation only.
- **Literature and journal fit (Requires editorial work):** Verify each reference DOI/venue and match article scope to target journal.

## Editorial and reproducibility checks

Use the original Uli/Tattle data citation and published license, explain data and code availability, institutional ethical review where applicable, and any restrictions on displaying abusive text. Verify citations and DOIs rather than inferring references from this quantitative evidence. Do not claim cross-language or multimodal efficacy, gold labels, a novel state-of-the-art result, or production readiness.
