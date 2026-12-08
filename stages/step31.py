"""QAMIC-Bench Step 31: evidence-constrained manuscript and research-gap plan.

CPU only; uses Step29/Step30 published summary artifacts only. It never opens
raw test texts/predictions, retrains models, or changes the frozen decision.
Run in the existing qamic_full environment from E:\\QAMIC_Bench_Full_Research.
"""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import hashlib, json, os, zipfile
import pandas as pd

ROOT=Path(os.environ.get('QAMIC_ROOT',r'E:\QAMIC_Bench_Full_Research'))
P29=ROOT/'outputs'/'step29_publication_results'
P30=ROOT/'outputs'/'step30_manuscript_evidence_audit'
OUT=ROOT/'outputs'/'step31_manuscript_contributions_plan'
OUT.mkdir(parents=True,exist_ok=True)
REQ={
 'step29_report':P29/'step29_report.json',
 'step29_package':P29/'Step29_Publication_Results_Package.zip',
 'step30_report':P30/'step30_report.json',
 'step30_claims':P30/'step30_claim_evidence_matrix.csv',
 'step30_assessment':P30/'Step30_Manuscript_Evidence_Assessment.md',
}
def need(ok,message):
 if not bool(ok):raise RuntimeError('STEP31 EVIDENCE CHECK FAILED: '+message)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
for key,p in REQ.items():need(p.is_file(),f'Missing {key}: {p}')
r29=load(REQ['step29_report']);r30=load(REQ['step30_report'])
claims=pd.read_csv(REQ['step30_claims'],dtype=str,keep_default_na=False)
need(r29.get('status')=='COMPLETED','Step 29 not complete')
need(r30.get('status')=='COMPLETED_EVIDENCE_AUDIT','Step 30 not complete')
need(r29.get('verified_development_runs')==40 and r30.get('verified_development_runs')==40,'40 run audit mismatch')
need(r30.get('verified_pairwise_tests')==12,'12 paired tests missing')
need(r29.get('frozen_original_test_records')==2237 and r30.get('heldout_evaluated_total')==2237,'frozen test count mismatch')
need(r29.get('selected_method')=='fixed_weak_discount' and r30.get('selected_method')=='fixed_weak_discount','model selection changed')
need(r29.get('seed')==42 and r30.get('selected_seed')==42,'selected seed changed')
need(r29.get('all_holm_significant') is False and r30.get('all_holm_significant') is False,'statistics inconsistent')
need(r29.get('raw_test_records_opened') is False and r30.get('original_test_text_opened') is False,'prior reports claim test content opened')
need(set(['claim_id','evidence_status','safe_manuscript_claim','supporting_step','qualification_or_gap']).issubset(claims.columns),'claim matrix schema mismatch')
need(len(claims)==18 and claims.claim_id.is_unique,'expect 18 unique audited claims')
need(sha(REQ['step29_package'])==r30['source_inputs_sha256']['package'],'Step29 package changed after Step30')
need(sha(REQ['step29_report'])==r30['source_inputs_sha256']['step29'],'Step29 report changed after Step30')
with zipfile.ZipFile(REQ['step29_package']) as z:
 need(z.testzip() is None,'Step29 ZIP CRC failed')
 members=set(z.namelist())
 required_tables=[f'Table{i}_{suffix}.csv' for i,suffix in enumerate([
 'Four_Method_Development_Ablation','Twelve_Exploratory_Paired_Tests',
 'Frozen_Held_Out_Test_Performance','Frozen_Test_Error_Analysis',
 'Classwise_Reference_Conditional_Metrics','Development_Test_Comparison'],1)]
 need(set(required_tables).issubset(members),'A required evidence table is missing from ZIP')
 figure_pngs=sorted(n for n in members if n.startswith('figures/') and n.endswith('.png'))
 figure_pdfs=sorted(n for n in members if n.startswith('figures/') and n.endswith('.pdf'))
 need(len(figure_pngs)==6 and len(figure_pdfs)==6,'Expected six PNG and six PDF evidence figures')
 # Read frozen performance directly from the already audited publication table, not raw predictions.
 test=pd.read_csv(z.open('Table3_Frozen_Held_Out_Test_Performance.csv'))
 print('Publication table 3 columns:',test.columns.tolist())

sections=[
 ('Abstract','Concise scoped problem, methods, 40 development runs, frozen 2,237-record test outcomes, negative results, limitations','C02; C03; C04; C05; C09; C10'),
 ('1. Introduction','Gender-directed abuse detection and weak-supervision reliability; avoid broad multimodal framework claims','C02; C03; C09'),
 ('2. Related Work','Prior evidence on Uli Q2, weak supervision, agreement modelling, multilingual abuse detection; citations require independent verification','Literature not established in these empirical reports'),
 ('3. Data and Task Definition','Uli Q2 definition, source license/provenance, English/Tamil partitions, single-vote vs multivote labels, strict split/quarantine rules','C02; C09'),
 ('4. Methods','XLM-R Base and four weighting conditions; fixed seeds, frozen dev selection, annotator-agreement shrinkage, question-specific diagnostic','C03; C06; C07; C08'),
 ('5. Experimental Protocol','Train/internal dev and one-time original-test; sample counts, selected method and seed 42, argmax, intervals/statistical tests','C03; C04; C05; C09'),
 ('6. Results','Five-seed ablations; 12 paired tests; frozen held-out metrics and confusion matrices; generalization gaps','C03; C04; C05; C08; C09; C10; C11'),
 ('7. Discussion','Weight clipping and identifiability; negative ablation; high English false-negative rate; comparison boundaries','C05; C06; C07; C08; C10; C11'),
 ('8. Limitations and Ethics','Proxy labels not gold; tiny repeatedly used development sets; no Hindi/transfer/multimodal/expert review; privacy/harmful content reporting','C12; C13; C14; C15; C16; C17; C18'),
 ('9. Reproducibility and Data Availability','Official source acknowledgement and CC BY 4.0 verification, hashes, frozen checkpoints, code versions, output audit','C02; C03; C09'),
 ('10. Conclusion','Supported results and documented limitations; avoid predictive superiority claim','C04; C05; C09; C10'),
]
outline=pd.DataFrame(sections,columns=['manuscript_section','content_to_write','evidence_claim_ids'])
outline.to_csv(OUT/'step31_manuscript_outline.csv',index=False)

placements=[
 ('Table1_Four_Method_Development_Ablation.csv','Table 1','6. Results','Five-seed mean ± SD internal development macro-F1','Exploratory development evidence'),
 ('Table2_Twelve_Exploratory_Paired_Tests.csv','Table 2','6. Results','All 12 paired comparisons; exact sign-flip and Holm correction','No statistically significant superiority'),
 ('Table3_Frozen_Held_Out_Test_Performance.csv','Table 3','6. Results','Preselected seed-42 test accuracy, macro-F1, 95% bootstrap CI','Proxy-majority labels; one-time held-out evaluation'),
 ('Table4_Frozen_Test_Error_Analysis.csv','Table 4','6. Results','Confusion matrix counts and false negatives','Avoid test-driven tuning'),
 ('Table5_Classwise_Reference_Conditional_Metrics.csv','Table 5','6. Results','Class-specific precision, recall and F1','Reference-conditional, not adjudicated gold'),
 ('Table6_Development_Test_Comparison.csv','Table 6','7. Discussion','Descriptive development-to-test gap','Different samples; not significance claim'),
 ('figures/Picture_en_Four_Method_Development.png','Figure 1','6. Results','English four-method development overview','Descriptive, seed-level'),
 ('figures/Picture_ta_Four_Method_Development.png','Figure 2','6. Results','Tamil four-method development overview','Descriptive, seed-level'),
 ('figures/Picture_Frozen_Test_Performance.png','Figure 3','6. Results','Two frozen held-out results','Not cross-language transfer'),
 ('figures/Picture_en_Confusion_Matrix.png','Figure 4','6. Results','English held-out confusion matrix','Proxy majority'),
 ('figures/Picture_ta_Confusion_Matrix.png','Figure 5','6. Results','Tamil held-out confusion matrix','Proxy majority'),
 ('figures/Picture_Frozen_Error_Rates.png','Figure 6','7. Discussion','Reference-conditional error fractions','Descriptive not causal'),
]
pd.DataFrame(placements,columns=['archive_path','paper_label','section','suggested_caption_topic','claim_boundary']).to_csv(OUT/'step31_table_figure_placement.csv',index=False)

contributions=[
 ('1','Controlled weak-supervision ablations','Four weighting schemes, two separately trained language tasks, five matched seeds; 40 training runs','Steps 19,23,24,29','Supported; no method superiority claim'),
 ('2','Training-only reliability diagnostics','Annotator leave-one-out agreement; English weight clipping at 0.95; question-specific estimator improves weight diversity','Steps 21,22','Supported for weight behavior; not model accuracy improvement'),
 ('3','Frozen original-test evaluation','Preselected fixed-discount seed-42 checkpoints, 1,103 English and 1,134 Tamil eligible Uli Q2 records','Steps 25,26,27','Supported for strict proxy-majority subset only'),
 ('4','Transparent negative findings and error analysis','12 nonsignificant Holm-adjusted tests and English positive recall 0.4781','Steps 24,27,28','Supported; not a causal analysis'),
]
pd.DataFrame(contributions,columns=['number','contribution','evidence','supporting_steps','qualification']).to_csv(OUT/'step31_final_contributions.csv',index=False)

gaps=[
 ('Independent adjudication','Not completed','Recruit independent reviewers with an ethics/privacy-safe procedure; report agreement; do not relabel frozen test post hoc','Future separate study'),
 ('Hindi Q2','Not evaluated','Design independent patient-free text split and model-selection strategy suited to sparse strict labels; freeze before any held-out use','Separate future experiment'),
 ('Cross-language transfer','Not evaluated','Design actual train-language/test-language transfer with a new untouched evaluation corpus and preregistered protocol','Separate future experiment'),
 ('Multimodal fusion','Not evaluated','Only pursue with legitimate public/licensed aligned modalities and independent protocol','Separate future experiment'),
 ('Domain robustness','Not established','Use new external domain, not repeated original Uli test, with prespecified outcome','Separate future experiment'),
 ('Step 8 review queue','Partially completed','Do not describe 144 queued cases as independently annotated; report queue creation only','Future human review'),
 ('Literature and journal fit','Requires editorial work','Verify each reference DOI/venue and match article scope to target journal','Manuscript preparation'),
]
pd.DataFrame(gaps,columns=['research_gap','status','action_without_test_reuse','reporting_plan']).to_csv(OUT/'step31_research_gap_roadmap.csv',index=False)

safe=claims[claims.evidence_status.str.startswith('Supported')]
unsupported=claims[~claims.evidence_status.str.startswith('Supported')]
need(len(safe)==11 and len(unsupported)==7,'Claim-status counts differ from audited 11 supported and 7 other')
readme=f'''# QAMIC-Bench — Step 31 Manuscript Contribution Finalization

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

'''
for sec,content,support in sections:readme+=f'### {sec}\n{content}. Evidence: {support}.\n\n'
readme+='## Publication assets\n\n'
for path,label,section,caption,qualification in placements:readme+=f'- **{label}**, {section}: {caption}. *{qualification}*. Source: `{path}` in Step 29 ZIP.\n'
readme+='''\n## Outstanding research / ethical boundaries\n\n'''
for gap,status,action,report in gaps:readme+=f'- **{gap} ({status}):** {action}.\n'
readme+='''\n## Editorial and reproducibility checks\n\nUse the original Uli/Tattle data citation and published license, explain data and code availability, institutional ethical review where applicable, and any restrictions on displaying abusive text. Verify citations and DOIs rather than inferring references from this quantitative evidence. Do not claim cross-language or multimodal efficacy, gold labels, a novel state-of-the-art result, or production readiness.\n'''
(OUT/'Step31_Manuscript_Plan.md').write_text(readme,encoding='utf-8')
report={
 'project':'QAMIC-Bench','stage':'Step31 manuscript contribution finalization and gap roadmap',
 'status':'COMPLETED_PLANNING_ONLY','created_utc':datetime.now(timezone.utc).isoformat(),
 'verified_training_runs':40,'verified_pairwise_tests':12,'frozen_test_eligible_n':2237,
 'supported_claims':int(len(safe)),'other_claims':int(len(unsupported)),
 'source_files_sha256':{k:sha(v) for k,v in REQ.items()},
 'manuscript_scope':'English and Tamil Uli Q2 separately trained text classifiers',
 'primary_method':'fixed_weak_discount','primary_seed':42,
 'title_proposal':'Assessing Annotator-Reliability Weighting for Gender-Directed Abuse Detection in English and Tamil: A Reproducible Weak-Supervision Study',
 'contribution_count':len(contributions),'section_count':len(sections),
 'mapped_table_count':6,'mapped_figure_count':6,'gap_count':len(gaps),
 'new_model_training':False,'original_test_reopened':False,'test_predictions_read':False,
 'test_driven_tuning':False,'claims_of_adaptive_superiority':False,
 'submission_readiness':'MANUSCRIPT_PLANNING_COMPLETED_NOT_SUBMISSION_READY',
 'outputs':['step31_final_contributions.csv','step31_manuscript_outline.csv',
            'step31_table_figure_placement.csv','step31_research_gap_roadmap.csv',
            'Step31_Manuscript_Plan.md','step31_report.json']
}
(OUT/'step31_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('STEP 31 COMPLETE:',OUT)
print('Upload step31_report.json and Step31_Manuscript_Plan.md')
