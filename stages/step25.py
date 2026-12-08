"""QAMIC-Bench Step 25 — CPU-only evidence freeze and final-evaluation readiness.

Reads original TRAIN/DEV manifest bytes only for hash verification. Does not load,
list, read, or hash original Uli test examples. Does not train or score models.
No investigator approval gate. Missing checkpoints are recorded as blockers.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, sys
import pandas as pd
import numpy as np

ROOT = Path(os.environ.get('QAMIC_ROOT', r'E:\QAMIC_Bench_Full_Research'))
OUT = ROOT/'outputs'/'step25_evidence_freeze'
OUT.mkdir(parents=True, exist_ok=True)
S13 = ROOT/'outputs'/'step13_weak_label_feasibility'
S19 = ROOT/'outputs'/'step19_multiseed_weighting'
S20 = ROOT/'outputs'/'step20_multiseed_statistics'
S21 = ROOT/'outputs'/'step21_quality_weight_diagnostics'
S22 = ROOT/'outputs'/'step22_question_specific_reliability'
S23 = ROOT/'outputs'/'step23_question_specific_gpu'
S24 = ROOT/'outputs'/'step24_four_method_statistics'
LANGS=('en','ta')
SEEDS=(42,123,456,789,2026)
METHODS=('uniform','fixed_weak_discount','train_annotator_adaptive','question_specific_adaptive')
BASELINE_METHODS=METHODS[:3]
SPLITS={'strict_train':S13/'CANDIDATE_strict_internal_train.csv',
        'weak_train':S13/'CANDIDATE_weak_train_only.csv',
        'strict_dev':S13/'CANDIDATE_strict_internal_dev.csv',
        'annotations':ROOT/'data'/'processed'/'qamic_individual_annotations.csv'}
SOURCES={'step19_report':S19/'step19_report.json',
         'step20_report':S20/'step20_report.json',
         'step21_report':S21/'step21_report.json',
         'step22_report':S22/'step22_report.json',
         'step23_report':S23/'step23_report.json',
         'step24_report':S24/'step24_report.json',
         'step24_summary':S24/'step24_four_method_seed_summary.csv',
         'step24_tests':S24/'step24_twelve_paired_tests.csv'}

def must(cond,msg):
    if not bool(cond):
        raise RuntimeError('STEP25 INPUT VALIDATION FAILED: '+msg)

def sha256(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def loadj(p): return json.loads(p.read_text(encoding='utf-8-sig'))

def writej(p,obj):
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    tmp.replace(p)

for key,path in {**SOURCES,**SPLITS}.items():
    must(path.is_file(),f'{key} missing: {path}')
r={k:loadj(v) for k,v in SOURCES.items() if k.endswith('_report')}
r19,r20,r21,r22,r23,r24=(r[f'step{i}_report'] for i in (19,20,21,22,23,24))
must(r19.get('status')=='COMPLETED' and r19.get('completed_runs')==30,'Step 19 is not 30/30 completed')
must(r23.get('status')=='COMPLETED' and r23.get('completed_runs')==10,'Step 23 is not 10/10 completed')
must(r24.get('status')=='COMPLETED' and r24.get('run_records_verified')==40,'Step 24 did not audit 40 records')
must(r24.get('pairwise_tests')==12,'Step 24 lacks 12 paired comparisons')
must(r20.get('status')=='COMPLETED' and r20.get('runs_audited')==30,'Step 20 missing 30-run analysis')
must(r21.get('status')=='COMPLETED' and r22.get('status')=='COMPLETED','Step 21/22 incomplete')
must(r19.get('source_test_accessed') is False and r23.get('source_test_accessed') is False
     and r24.get('original_uli_test_accessed') is False,'Original test set protection not affirmed')
must(tuple(r19['languages'])==LANGS and tuple(r23['languages'])==LANGS,'Language mismatch')
must(tuple(r19['seeds'])==SEEDS and tuple(r23['seeds'])==SEEDS,'Seed mismatch')
must(tuple(r19['regimes'])==METHODS[:3] and tuple(r23['regimes'])==METHODS[3:], 'Method mismatch')
must(r24['source_protocol_sha256']['step19']==r19['protocol_sha256'],'Step 19 protocol mismatch')
must(r24['source_protocol_sha256']['step23']==r23['protocol_sha256'],'Step 23 protocol mismatch')
must(r23['prior_step19_sha256']==sha256(SOURCES['step19_report']),'Step 23 Step 19 hash mismatch')
for key in SPLITS:
    actual=sha256(SPLITS[key])
    must(actual==r19['input_hashes'][key]==r23['input_hashes'][key],f'{key} checksum mismatch')
for key,filename in [('step19_report','step19'),('step20_report','step20'),('step23_report','step23')]:
    # Step24 records source hashes with native Windows path separators; compare path tail.
    matches=[v for k,v in r24['input_report_sha256'].items() if k.endswith(f'{filename}_report.json')]
    if matches:
        must(len(matches)==1 and matches[0]==sha256(SOURCES[key]),f'{filename} SHA mismatch vs Step 24')
for suffix,key in [('step23_vs_step19_seed_matched_comparison.csv','step23_comparison')]:
    source=S23/suffix
    must(source.is_file(),f'Missing: {source}')
    recorded=[v for k,v in r24['input_report_sha256'].items() if k.endswith(suffix)]
    must(len(recorded)==1 and recorded[0]==sha256(source),'Step23 comparison hash mismatch')

old=pd.DataFrame(r19['results']); newer=pd.DataFrame(r23['results'])
allruns=pd.concat([old,newer],ignore_index=True)
must(len(allruns)==40 and not allruns.duplicated(['language','seed','regime']).any(),'Invalid 40-run identity set')
expected={(lang,seed,method) for lang in LANGS for seed in SEEDS for method in METHODS}
must(set(zip(allruns.language,allruns.seed,allruns.regime))==expected,'Incomplete 40-run grid')
must(allruns.question.eq('q2').all(),'Non-Q2 tasks detected')
must(allruns.dev_macro_f1.between(0,1).all(),'Invalid metrics')
summary=pd.read_csv(SOURCES['step24_summary']); tests=pd.read_csv(SOURCES['step24_tests'])
must(len(summary)==8 and len(tests)==12,'Incomplete summary/comparison tables')
for record in r24['method_summary']:
    z=allruns[(allruns.language==record['language']) & (allruns.regime==record['regime'])]
    must(len(z)==5 and np.isclose(z.dev_macro_f1.mean(),record['mean_macro_f1'],atol=1e-12),
         'Step24 method-summary value mismatch')
must(not any(x.get('significant_holm_0_05') for x in r24['pairwise_statistics']),
     'Report conclusions need review; found statistically significant comparisons')

# Development-driven method selection rule is frozen HERE, before any Uli test evaluation.
# Predefined approach: choose method with highest MEAN dev macro-F1 over all five
# fixed seeds, independently per language, lexicographic tie-break (not needed here).
selection=[]
for lang in LANGS:
    available=sorted([(float(allruns[(allruns.language==lang)&(allruns.regime==m)]
                               .dev_macro_f1.mean()),m) for m in METHODS],
                     key=lambda t:(-t[0],t[1]))
    choice=available[0][1]
    must(choice=='fixed_weak_discount',f'Unexpected selected method for {lang}: {choice}')
    selection.append({'language':lang,'question':'q2','selected_method':choice,
                      'mean_development_macro_f1':available[0][0],
                      'runner_up_method':available[1][1],
                      'selection_reason':'highest five-seed mean strict-internal-development macro-F1',
                      'operational_primary_seed':42,
                      'seed_policy':'fixed seed 42 for a single deployment artifact; no best-seed cherry-picking',
                      'threshold_policy':'argmax logits, no test-tuned threshold',
                      'checkpoint_policy':'saved best internal-dev epoch for the fixed method and seed 42'})

checkpoint_rows=[]
for lang in LANGS:
  for seed in SEEDS:
    for method in METHODS:
      folder=(S19 if method in BASELINE_METHODS else S23)/lang/f'seed_{seed}'/method
      marker=folder/'run_result.json'
      best=folder/'best_model'
      model_file_candidates=[best/'model.safetensors',best/'pytorch_model.bin']
      present=[f for f in model_file_candidates if f.is_file()]
      run=allruns[(allruns.language==lang)&(allruns.seed==seed)&(allruns.regime==method)].iloc[0]
      saved=None; marker_status='MISSING'
      if marker.is_file():
        saved=loadj(marker)
        must(saved['language']==lang and saved['seed']==seed and saved['regime']==method,
             f'Run record identity mismatch: {marker}')
        must(np.isclose(float(saved['dev_macro_f1']),float(run.dev_macro_f1),atol=1e-12),
             f'Development metric mismatch: {marker}')
        must(saved.get('run_protocol_hash')==run.run_protocol_hash,
             f'Protocol mismatch: {marker}')
        marker_status='VERIFIED'
      checkpoint_rows.append({
        'language':lang,'seed':seed,'regime':method,
        'run_result_status':marker_status,
        'best_model_present':bool(present),
        'model_weight_sha256':sha256(present[0]) if present else '',
        'model_weight_filename':present[0].name if present else '',
        'model_config_present':(best/'config.json').is_file(),
        'tokenizer_config_present':(best/'tokenizer_config.json').is_file(),
        'best_model_path':str(best),
        'selected_primary_artifact':(seed==42 and method=='fixed_weak_discount')
      })
checkpoints=pd.DataFrame(checkpoint_rows)
checkpoints.to_csv(OUT/'step25_checkpoint_inventory.csv',index=False)
primary=checkpoints[checkpoints.selected_primary_artifact]
ready=primary.best_model_present.all() and primary.model_config_present.all() 
missing_primary=primary.loc[~(primary.best_model_present & primary.model_config_present),
                           ['language','best_model_path']].to_dict('records')
# Each language may have one selected artifact, but primary artifact existence is not
# evidence that original test labels are trustworthy or that generalization is established.
manifest_hashes={key:sha256(path) for key,path in SPLITS.items()}
anchor_hashes={key:sha256(path) for key,path in SOURCES.items()}
anchor_hashes['step23_comparison']=sha256(S23/'step23_vs_step19_seed_matched_comparison.csv')

# Save immutable deterministic freeze document. No timestamps inside lock, ensuring
# reruns verify exact identity. Never replace an existing mismatched lock.
lock={
 'project':'QAMIC-Bench','stage':'Step 25 evidence freeze','version':1,
 'languages':list(LANGS),'question':'q2','seeds':list(SEEDS),
 'selection_rule':'highest mean internal-development macro-F1 over all five fixed seeds per language',
 'selected_primary_seed':42,'decision_threshold':'argmax logits',
 'selections':selection,'source_sha256':anchor_hashes,'train_dev_manifest_sha256':manifest_hashes,
 'step19_protocol_sha256':r19['protocol_sha256'],
 'step23_protocol_sha256':r23['protocol_sha256'],
 'original_uli_test_accessed':False,
 'test_policy':'No original test opened by Step25. A separate subsequent evaluation must verify the frozen artifacts and labels.',
 'limitations':['Single-annotator and majority votes are not independently adjudicated gold',
   'Small repeatedly used internal development partitions; comparisons exploratory',
   'No cross-language transfer, Hindi Q2, multimodal task, or unseen external validation',
   'No adaptive method demonstrated superiority; all 12 Holm-adjusted results nonsignificant']
}
lock_path=OUT/'step25_frozen_decision_lock.json'
if lock_path.is_file():
    must(loadj(lock_path)==lock,'Existing frozen decision lock differs; do not overwrite it')
else:
    writej(lock_path,lock)

selection_df=pd.DataFrame(selection)
selection_df.to_csv(OUT/'step25_selected_methods.csv',index=False)
summary.to_csv(OUT/'step25_frozen_four_method_summary.csv',index=False)
tests.to_csv(OUT/'step25_frozen_twelve_paired_tests.csv',index=False)
report={
 'project':'QAMIC-Bench','stage':'Step 25 — Research evidence freeze and test-readiness audit',
 'created_utc':datetime.now(timezone.utc).isoformat(),
 'status':'COMPLETED_WITH_PRIMARY_CHECKPOINTS' if ready else 'COMPLETED_WITH_CHECKPOINT_GAPS',
 'evidence_verified':True,'run_records_verified':40,'paired_comparisons_verified':12,
 'selected_primary_model_artifacts_available':bool(ready),
 'missing_primary_model_artifacts':missing_primary,
 'primary_seed':42,'selection':selection,
 'checkpoint_inventory_counts':{
   'verified_run_result_records':int(checkpoints.run_result_status.eq('VERIFIED').sum()),
   'present_best_model_weights':int(checkpoints.best_model_present.sum()),
   'total_expected_runs':40},
 'frozen_decision_lock_sha256':sha256(lock_path),
 'original_uli_test_accessed':False,'model_training_performed':False,
 'manual_approval_gate_required':False,
 'next_action':('Proceed to separate fully specified frozen evaluation preparation; do not access test before checking label semantics and split protocol.'
                if ready else 'Restore or regenerate the selected English/Tamil seed-42 fixed-discount checkpoints under the original frozen settings; no test access.'),
 'limitations':lock['limitations']
}
writej(OUT/'step25_report.json',report)
readme=(
 '# QAMIC-Bench Step 25 — Frozen Findings and Evaluation Plan\n\n'
 'This document is generated from the completed Step 19/20/21/22/23/24 reports. '
 'It does **not** contain original Uli test scores.\n\n'
 '## Findings\n\n'
 'Forty model-training runs were validated across two languages, four weighting strategies, '
 'and five fixed seeds. Fixed weak-label discount has the highest five-seed development '
 'macro-F1 in English Q2 (0.7960) and Tamil Q2 (0.9226). No one of the 12 paired '
 'contrasts was significant after Holm adjustment. The question-specific adaptive '
 'method improved weight differentiation but performed substantially worse on English Q2. '
 'Do not claim adaptive superiority.\n\n'
 '## Frozen selection rule\n\n'
 'Per language, select the highest five-seed mean development macro-F1 among '
 'the four pre-evaluated approaches. The selected method is fixed_weak_discount '
 'for both English and Tamil Q2. If one operational checkpoint is required, use '
 'the predefined seed 42 (and its saved best internal-development epoch), not '
 'the best seed chosen after seeing test performance. Use argmax predictions.\n\n'
 '## Pre-test prerequisites\n\n'
 '1. Preserve the original Uli training/test split and question-specific label meaning.\n'
 '2. Verify the selected seed-42 English/Tamil checkpoint weights and configuration '
 'are present and their hashes match the Step25 inventory.\n'
 '3. Confirm the held-out test protocol accounts for provisional labels, duplicated '
 'texts and annotation overlap; report these limitations transparently.\n'
 '4. Make no changes to learned parameters, thresholds, model choice or training examples '
 'after seeing original test results. Do not retune on the original test.\n'
 '5. Any later test evaluation is a separate step, not part of this audit.\n\n'
 '## Readiness\n\n'
 f'Primary seed-42 checkpoints present: {bool(ready)}. '
 f'Missing primary artifacts: {len(missing_primary)}.\n'
 )
(OUT/'step25_research_consolidation.md').write_text(readme,encoding='utf-8')
print('\nSTEP 25 EVIDENCE FREEZE COMPLETED')
print('Selected methods:')
print(selection_df[['language','selected_method','mean_development_macro_f1','operational_primary_seed']].to_string(index=False))
print('Primary model files ready:',bool(ready))
print('Report:',OUT/'step25_report.json')
print('Frozen decision lock:',lock_path)
