"""QAMIC-Bench Step 30: Read-only publication claim & evidence audit.
Run in qamic_full. No models, raw texts, test predictions, or external APIs.
"""
from pathlib import Path
from datetime import datetime, timezone
import os, json, hashlib, csv, zipfile, shutil
import numpy as np

ROOT = Path(os.environ.get('QAMIC_ROOT', r'E:\QAMIC_Bench_Full_Research'))
OUT = ROOT / 'outputs' / 'step30_manuscript_evidence_audit'
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    'step17': ROOT/'outputs'/'step17_q2_statistical_validation'/'step17_report.json',
    'step19': ROOT/'outputs'/'step19_multiseed_weighting'/'step19_report.json',
    'step20': ROOT/'outputs'/'step20_multiseed_statistics'/'step20_report.json',
    'step21': ROOT/'outputs'/'step21_quality_weight_diagnostics'/'step21_report.json',
    'step22': ROOT/'outputs'/'step22_question_specific_reliability'/'step22_report.json',
    'step23': ROOT/'outputs'/'step23_question_specific_gpu'/'step23_report.json',
    'step24': ROOT/'outputs'/'step24_four_method_statistics'/'step24_report.json',
    'step25': ROOT/'outputs'/'step25_evidence_freeze'/'step25_report.json',
    'step26': ROOT/'outputs'/'step26_test_protocol_readiness'/'step26_report.json',
    'step27': ROOT/'outputs'/'step27_frozen_original_test_evaluation'/'step27_report.json',
    'step28': ROOT/'outputs'/'step28_frozen_test_error_characterization'/'step28_report.json',
    'step29': ROOT/'outputs'/'step29_publication_results'/'step29_report.json',
    'package': ROOT/'outputs'/'step29_publication_results'/'Step29_Publication_Results_Package.zip'
}
# Step 17 and 29 paths are flexible for historical deployments; the core frozen
# Step 24-29 records must all be found and are never reconstructed or fabricated.
REQUIRED=('step19','step20','step21','step22','step23','step24','step25','step26','step27','step28','step29','package')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def require(ok,msg):
    if not ok: raise RuntimeError('STEP 30 EVIDENCE AUDIT FAILED: '+msg)

def getj(path): return json.loads(path.read_text(encoding='utf-8-sig'))

def pick(name, alternatives=()):
    p=FILES[name]
    if p.is_file(): return p
    for q in alternatives:
        if q.is_file(): return q
    if name in REQUIRED: raise RuntimeError(f'Missing {name}: {p}')
    return None

# Do not load source datasets, personal annotations, training examples, or test predictions.
path={}
for name in FILES:
    alt=()
    if name=='step29': alt=(ROOT/'step29_report.json',)
    if name=='package': alt=(ROOT/'Step29_Publication_Results_Package.zip',)
    path[name]=pick(name,alt)
reports={name:getj(p) for name,p in path.items() if p and name!='package'}
for name in REQUIRED:
    if name!='package':
        require(reports[name].get('status') in ('COMPLETED','COMPLETED_WITH_PRIMARY_CHECKPOINTS',
                'COMPLETED_PROTOCOL_READY','PROTOCOL_READY_NO_TEST_INFERENCE'),
                f'{name} status is not complete: {reports[name].get("status")}')
s19,s24,s25,s26,s27,s28,s29=(reports[x] for x in ('step19','step24','step25','step26','step27','step28','step29'))
require(s19['completed_runs']==30,'Step 19 requires 30 runs')
require(s24['run_records_verified']==40 and s24['pairwise_tests']==12,'Step24 40-run/12-test integrity')
require(s25['evidence_verified'] and s25['selected_primary_model_artifacts_available'],'Step25 primary checkpoint verification')
require(s26['primary_checkpoints_verified'] and s26['split_integrity_verified'],'Step26 protocol readiness')
require(s27['status']=='COMPLETED' and s27['test_records_evaluated']==2237,'Step27 held-out counts')
require(s28['n_eligible_total']==2237,'Step28 held-out counts')
require(s29['verified_development_runs']==40 and s29['frozen_original_test_records']==2237,'Step29 totals')
require(s29['model_training'] is False and s29['model_inference'] is False,'Step29 should only consolidate')
require(s27['no_training_or_test_tuning'] is True,'Step27 reports tuning or training')
require(s28['threshold_tuning_performed'] is False and s28['model_training_performed'] is False,'Step28 modified test process')
require(s29['selected_method']=='fixed_weak_discount' and s29['seed']==42,'Frozen selection changed')
require(s25['frozen_decision_lock_sha256']==s28['source_step25_decision_lock_sha256'],'Step25 lock chain mismatch')
require(s26['step25_lock_sha256']==s25['frozen_decision_lock_sha256'],'Step26 lock mismatch')
require(s27['step26_protocol_sha256']==s26['step26_protocol_sha256'],'Step27 protocol mismatch')
require(s28['source_step26_protocol_sha256']==s26['step26_protocol_sha256'],'Step28 protocol mismatch')
require(s28['pretest_commitment_sha256']==s27['pretest_commitment_sha256'],'Pretest commitment mismatch')

# Check the actual packaged output files and their reported results.
expected={f'Table{i}_{suffix}.csv' for i,suffix in enumerate([
 'Four_Method_Development_Ablation','Twelve_Exploratory_Paired_Tests',
 'Frozen_Held_Out_Test_Performance','Frozen_Test_Error_Analysis',
 'Classwise_Reference_Conditional_Metrics','Development_Test_Comparison'],start=1)}
with zipfile.ZipFile(path['package']) as archive:
    require(archive.testzip() is None,'Step29 publication ZIP is corrupt')
    names=set(archive.namelist())
    missing=expected-names
    require(not missing,f'Publication tables missing: {sorted(missing)}')
    require('Step29_Paper_Ready_Results.md' in names,'Paper-ready narrative missing')
    require('step29_report.json' in names,'Consolidation report absent')
    packaged=json.loads(archive.read('step29_report.json'))
    require(packaged['per_language_test_metrics']==s29['per_language_test_metrics'],'ZIP report and Step29 report differ')
    pngs=[n for n in names if n.endswith('.png') and n.startswith('figures/')]
    pdfs=[n for n in names if n.endswith('.pdf') and n.startswith('figures/')]
    require(len(pngs)==6 and len(pdfs)==6,'Expected six PNG and six PDF figures')
    readme=archive.read('Step29_Paper_Ready_Results.md').decode('utf-8')
    require('unadjudicated' in readme.lower(),'Narrative misses proxy-reference limitation')

# Independent aggregate reconciliation against stage-specific reports.
for r in s27['per_language']:
    lang=r['language']
    r29=next(x for x in s29['per_language_test_metrics'] if x['language']==lang)
    err=next(x for x in s28['per_language_errors'] if x['language']==lang)
    require(r['n_eligible']==r29['eligible_n']==err['n_eligible'],f'{lang} sample mismatch')
    require(np.isclose(r['macro_f1'],r29['macro_f1'],atol=1e-12),f'{lang} macro-F1 mismatch')
    require(np.isclose(r['accuracy'],r29['accuracy'],atol=1e-12),f'{lang} accuracy mismatch')
    cm=np.asarray(r['confusion_matrix_labels_0_1'],dtype=int)
    require(cm.shape==(2,2),'Confusion matrix must be 2 x 2')
    require([err[k] for k in ('true_negative','false_positive','false_negative','true_positive')]==cm.ravel().tolist(),
            f'{lang} confusion matrix differs')
    require(int(cm.sum())==r['n_eligible'],f'{lang} confusion matrix total differs')

methods=s24['method_summary']
require(len(methods)==8 and all(r['n_seeds']==5 for r in methods),'Four methods x two languages x five seeds missing')
require(not any(row['significant_holm_0_05'] for row in s24['pairwise_statistics']),
        'A paired comparison was significant, update planned claims')
for lang in ('en','ta'):
    candidates=[r for r in methods if r['language']==lang]
    lead=max(candidates,key=lambda x:x['mean_macro_f1'])
    require(lead['regime']=='fixed_weak_discount',f'Frozen leader differs for {lang}')

# Structured, truthful claim map. "not established" != proof of absence.
rows=[
('C01','Supported','EDOS benchmark supports a descriptive within-dataset comparison of DistilBERT and classical baselines.',
 'Step 5, Step 6','Not a multilingual or multimodal finding'),
('C02','Supported','Uli Q2 experiments use English and Tamil as separate language-specific binary tasks.',
 'Step 19; Step 24; Step 26','Not cross-language transfer; Uli Q2 differs from EDOS sexism'),
('C03','Supported','Forty development training runs compared four weighting schemes across five matched seeds in each language.',
 'Step 24; Step 29','Exploratory development selection; small reused development sets'),
('C04','Supported with qualification','Fixed weak-label discount had the highest mean internal-development macro-F1 in both studied languages.',
 'Step 24; Step 25','No statistically significant superiority established'),
('C05','Supported','All twelve paired seed-level comparisons were nonsignificant after Holm correction.',
 'Step 24; Step 29','Five seeds limit power; nonsignificance is not equivalence'),
('C06','Supported','The original pooled English adaptive weighting saturated every weak example at weight 0.95.',
 'Step 21','This describes a weighting limitation, not true annotator reliability'),
('C07','Supported','Question-specific reliability increased the diversity of weak-label weights.',
 'Step 22','No corresponding accuracy improvement established'),
('C08','Supported with qualification','Question-specific adaptive weighting had lower English development macro-F1 than all other methods for all five matched seeds.',
 'Step 23; Step 24','Exploratory development finding; not a new external test result'),
('C09','Supported','The frozen seed-42 fixed-discount model reached held-out Q2 macro-F1 0.6506 (English) and 0.8311 (Tamil).',
 'Step 25; Step 26; Step 27; Step 29','Strict eligible subset; labels are unadjudicated multiannotator-majority proxies'),
('C10','Supported','English held-out positive-class recall was 0.4781 with 203 positive-proxy false negatives.',
 'Step 27; Step 28','Conditional on provisional proxy labels; should not be minimized'),
('C11','Supported with qualification','The held-out performance was lower than the corresponding primary-seed development performance.',
 'Step 19; Step 27; Step 29','Different sample sets and selection history; not a causal proof of overfitting'),
('C12','Not established','The quality-adaptive method is more accurate than uniform or fixed discount weighting.',
 'Step 24','Observed evidence does not establish superiority'),
('C13','Not evaluated','The system generalizes across English, Hindi, and Tamil with validated cross-language transfer.',
 'Step 29 limitations','Hindi Q2 and true cross-language transfer not performed'),
('C14','Not evaluated','The system integrates and validates text, image, and audio modalities.',
 'Step 29 limitations','No multimodal fusion experiment'),
('C15','Not established','Evaluation labels are independently adjudicated expert gold labels.',
 'Step 26; Step 27','Majority-vote proxy labels, no completed independent expert adjudication'),
('C16','Not established','The proposed model is deployment-ready for automated harassment moderation.',
 'Step 28; Step 29','English false negative rate is high; external validation, harm review and policy assessment absent'),
('C17','Partially completed','A human annotation-review queue was constructed as an audit artifact.',
 'Step 8','The queued examples were not independently adjudicated'),
('C18','Not evaluated','Performance is robust under multilingual distribution shifts or real-world deployment.',
 'Step 29 limitations','No independent external domain or deployment study')]

claim_cols=['claim_id','evidence_status','safe_manuscript_claim','supporting_step','qualification_or_gap']
with (OUT/'step30_claim_evidence_matrix.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.writer(f);writer.writerow(claim_cols);writer.writerows(rows)

summary=[
'# Step 30 — Manuscript evidence audit and contribution assessment','',
'**Research scope:** QAMIC-Bench, verified experiments through Step 29.',
'**Evidence status:** AUDIT COMPLETED; manuscript completeness remains CONDITIONAL.',
'',
'## Supported contributions','',
'1. Reproducible comparison of uniform, fixed-discount, pooled-annotator and question-specific-annotator weighting for separate English and Tamil Uli Q2 tasks (40 development runs).',
'2. Training-only annotation-reliability diagnostics identified clipping-induced collapse and quantified weight distinguishability.',
'3. Frozen, single-evaluation original Uli Q2 test assessment with verified checkpoints, prespecified seed 42, and 2,237 eligible multiannotator-majority proxy-reference examples.',
'4. Honest negative ablation findings and descriptive error characterization without test-time model/threshold tuning.',
'',
'## Verified numeric results','',
'| Metric | English Q2 | Tamil Q2 |','|---|---:|---:|',
'| Best five-seed mean internal-dev macro-F1 (fixed discount) | 0.7960 | 0.9226 |',
'| One-time held-out test n | 1,103 | 1,134 |',
'| Held-out macro-F1 | 0.6506 | 0.8311 |',
'| Held-out accuracy | 0.6954 | 0.8351 |',
'| Held-out positive recall | 0.4781 | 0.8671 |',
'| Held-out false negatives | 203 | 86 |',
'',
'All twelve matched-seed pairwise tests were nonsignificant after Holm correction. These tests cannot establish superiority or equivalence.',
'',
'## Claims that must NOT appear as completed outcomes','',
'- Adaptive-weighting predictive superiority; multimodal inference; validated Hindi Q2; cross-language transfer; independent gold-standard expert labels; real-world deployment robustness.',
'- EDOS sexism and Uli Q2 are distinct constructs and should not be described as interchangeable labels.',
'- Held-out results must not be used to change thresholds, seeds, methods, model selection, or exclusions.',
'',
'## Recommended manuscript framing','',
'**Defensible title option:** *Assessing Annotator-Reliability Weighting for Gender-Directed Abuse Detection in English and Tamil: A Reproducible Weak-Supervision Study*.',
'This is a proposed, narrower title, not a verified official title or a claim that cross-language/multimodal goals are complete.',
'',
'## Outstanding work, separated from completed results','',
'1. Obtain independent expert adjudication with documented sampling, annotator instructions, and reliability statistics; avoid retroactive changes to the frozen test metrics.',
'2. Plan a genuinely new, preregistered cross-language experiment and an independent domain evaluation, with a separate untouched evaluation set.',
'3. Evaluate Hindi Q2 only with a defensible training, model-selection, and held-out protocol.',
'4. Add multimodal data and experiments only if they are central to the intended final paper; do not imply that text-only tests prove multimodal performance.',
'5. Prepare a results-grounded manuscript, limitations, reproducibility statement, and license acknowledgment.',
'',
'## Evidence provenance','',
'The core numeric summaries were independently reconciled across Steps 24, 27, 28, and 29, and the Step 29 ZIP tables/figures were inspected.',
'No datasets, original test predictions, training, model inference, or external services were accessed by this stage.',
]
(OUT/'Step30_Manuscript_Evidence_Assessment.md').write_text('\n'.join(summary)+'\n',encoding='utf-8')

checks=[
('Verified results are sufficient for a text-only Uli Q2 empirical paper','YES, with limitations'),
('Multilingual three-language model demonstrated','NO'),
('Cross-language transfer demonstrated','NO'),
('Multimodal model demonstrated','NO'),
('Independent annotator adjudication completed','NO'),
('Original Uli held-out evaluation frozen and complete','YES'),
('Test-driven post-evaluation tuning','NO, according to verified reports'),
('All baseline paired comparisons significant','NO'),
('Reproducibility report and ZIP available','YES'),
('English missed-positive issue disclosed','YES'),
('Publishability or target journal acceptance guaranteed','NO')]
with (OUT/'step30_readiness_checklist.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.writer(f);writer.writerow(['evaluation_criterion','assessment']);writer.writerows(checks)

result={
 'project':'QAMIC-Bench','stage':'Step 30 — manuscript evidence and contribution audit',
 'status':'COMPLETED_EVIDENCE_AUDIT',
 'created_utc':datetime.now(timezone.utc).isoformat(),
 'verified_development_runs':40,'verified_pairwise_tests':12,
 'all_holm_significant':False,'heldout_evaluated_total':2237,
 'selected_method':'fixed_weak_discount','selected_seed':42,
 'claims_supported':sum(r[1].startswith('Supported') for r in rows),
 'claims_not_established_or_not_evaluated':sum(r[1] in ('Not established','Not evaluated') for r in rows),
 'source_inputs_sha256':{k:sha(p) for k,p in path.items() if p},
 'step29_zip_member_count':len(names),'step29_verified_pngs':len(pngs),'step29_verified_pdfs':len(pdfs),
 'original_test_text_opened':False,'original_test_predictions_opened':False,
 'model_training_or_inference_performed':False,'new_test_tuning':False,
 'candidate_paper_scope':'text-only English and Tamil Uli Q2; no demonstrated multimodal transfer',
 'submission_readiness':'CONDITIONAL — depends on scope, writing, ethics/license statements, and remaining claims',
 'generated_files':['step30_claim_evidence_matrix.csv','Step30_Manuscript_Evidence_Assessment.md','step30_readiness_checklist.csv','step30_report.json']
}
(OUT/'step30_report.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
print('STEP 30 COMPLETED —',OUT)
print('Claims:',len(rows),' | verified models:',result['verified_development_runs'],
      '| eligible held-out samples:',result['heldout_evaluated_total'])
print('Upload step30_report.json, step30_claim_evidence_matrix.csv, Step30_Manuscript_Evidence_Assessment.md')
