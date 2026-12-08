# -*- coding: utf-8 -*-
"""QAMIC-Bench Step 26: frozen test PROTOCOL and artifact readiness audit.

Read-only to all preceding artifacts. Does not load original Uli test texts,
individual test votes, labels, or model predictions. Does not train/infer.
Uses Step 13's label-free, text-free sample-assignment ledger to inspect
split integrity, and separately verifies original processed-source file hash.
No manually signed or investigator approval file required.
"""
from pathlib import Path
from datetime import datetime, timezone
import os, json, hashlib
import pandas as pd

ROOT=Path(os.environ.get('QAMIC_ROOT',r'E:\QAMIC_Bench_Full_Research'))
S13=ROOT/'outputs'/'step13_weak_label_feasibility'
S19=ROOT/'outputs'/'step19_multiseed_weighting'
S23=ROOT/'outputs'/'step23_question_specific_gpu'
S24=ROOT/'outputs'/'step24_four_method_statistics'
S25=ROOT/'outputs'/'step25_evidence_freeze'
S12=ROOT/'outputs'/'step12_uli_protocol'
DATA=ROOT/'data'/'processed'
OUT=ROOT/'outputs'/'step26_test_protocol_readiness'
OUT.mkdir(parents=True,exist_ok=True)
REPORT=OUT/'step26_report.json'
LANGS=('en','ta')
QUESTION='q2'

def require(ok,msg):
    if not bool(ok):
        raise RuntimeError('STEP26 VALIDATION FAILED: '+msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def getj(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def dump(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    tmp.replace(p)

paths={
 'step25_report':S25/'step25_report.json',
 'step25_lock':S25/'step25_frozen_decision_lock.json',
 'step25_inventory':S25/'step25_checkpoint_inventory.csv',
 'step24_report':S24/'step24_report.json',
 'step19_report':S19/'step19_report.json',
 'step23_report':S23/'step23_report.json',
 'step12_report':S12/'step12_report.json',
 'step13_report':S13/'step13_report.json',
 'assignments':S13/'step13_all_sample_assignments_NO_TEXT_OR_LABEL.csv',
 'samples':DATA/'qamic_text_samples.csv',
 'annotations':DATA/'qamic_individual_annotations.csv',
 'strict_train':S13/'CANDIDATE_strict_internal_train.csv',
 'weak_train':S13/'CANDIDATE_weak_train_only.csv',
 'strict_dev':S13/'CANDIDATE_strict_internal_dev.csv'
}
for k,p in paths.items(): require(p.is_file(),f'Missing {k}: {p}')
r25=getj(paths['step25_report']); lock=getj(paths['step25_lock'])
r24=getj(paths['step24_report']);r19=getj(paths['step19_report']);r23=getj(paths['step23_report'])
r12=getj(paths['step12_report']);r13=getj(paths['step13_report'])
require(r25.get('status')=='COMPLETED_WITH_PRIMARY_CHECKPOINTS' and r25.get('selected_primary_model_artifacts_available') is True,
        'Step 25 has not verified both primary checkpoints')
require(r24.get('status')=='COMPLETED' and r24.get('run_records_verified')==40,
        'Forty-run statistical freeze is incomplete')
require(r19.get('status')=='COMPLETED' and r23.get('status')=='COMPLETED',
        'Baseline or revised experiments incomplete')
require(sha(paths['step25_lock'])==r25['frozen_decision_lock_sha256'],
        'Frozen Step25 decision lock SHA-256 mismatch')
require(tuple(lock.get('languages',[]))==LANGS and lock.get('question')==QUESTION,
        'Unexpected frozen languages/task')
require(lock.get('selected_primary_seed')==42 and lock.get('decision_threshold')=='argmax logits',
        'Selection seed or decision rule changed')
require(len(lock.get('selections',[]))==2,'Expected two frozen model decisions')
require(all(s.get('selected_method')=='fixed_weak_discount' and s.get('operational_primary_seed')==42 for s in lock['selections']),
        'A frozen selection differs from Step 25')
require(sha(paths['step24_report'])==lock['source_sha256']['step24_report'],
        'Step24 source changed after freeze')
require(sha(paths['step19_report'])==lock['source_sha256']['step19_report'],
        'Step19 source changed after freeze')
require(sha(paths['step23_report'])==lock['source_sha256']['step23_report'],
        'Step23 source changed after freeze')
require(r12.get('published_definitions_verified') is True,'Official semantics were not verified in Step12')
require(r12['official_question_definitions']['q2'].lower().find('marginalized')>=0,
        'Official Q2 meaning is missing')
require(r12.get('task_separation','').lower().find('do not mix')>=0,
        'Question-level task separation not established')

# Model data and raw source inputs: hash-only access; NO parsing test text/labels.
for k in ('strict_train','weak_train','strict_dev','annotations'):
    require(sha(paths[k])==lock['train_dev_manifest_sha256'][k],
            f'Training/development/annotation hash mismatch: {k}')
require(sha(paths['samples'])==r13['input_sha256']['samples'],
        'Source processed sample CSV hash changed')
require(sha(paths['annotations'])==r13['input_sha256']['annotations'],
        'Source processed annotations CSV hash changed')
require(r13.get('test_predictions_accessed') is False and lock.get('original_uli_test_accessed') is False,
        'Earlier stages report test prediction access')

# Step13 assignments contain NO model predictions, texts or target labels.
ledger=pd.read_csv(paths['assignments'],dtype=str,keep_default_na=False,low_memory=False)
fields={'sample_id','language','question','source_split','normalized_text_sha256',
        'binary_votes','quarantined','cohort'}
require(fields.issubset(ledger.columns),'Step13 ledger is missing required columns')
for forbidden in ('text','diagnostic_target','label','prediction','logits','probability'):
    require(forbidden not in ledger.columns,f'Unexpected sensitive field in label-free ledger: {forbidden}')
require(ledger.sample_id.is_unique,'Repeated sample_id in split ledger')
require(set(ledger.source_split)=={'train','test'},'Unexpected source splits')
require(len(ledger)==r13['source_Uli_question_rows'], 'Ledger row count mismatch')
require(int(ledger.source_split.eq('train').sum())==r13['source_train_rows'],'Source TRAIN count mismatch')
require(int(ledger.source_split.eq('test').sum())==r13['source_test_rows'],'Source TEST count mismatch')
require(ledger.normalized_text_sha256.str.fullmatch(r'[0-9a-f]{64}').all(),'Malformed normalized text hashes')

qflag=ledger.quarantined.str.strip().str.lower().isin(('true','1','yes'))
train_hashes=set(ledger.loc[ledger.source_split.eq('train'),'normalized_text_sha256'])
test_hashes=set(ledger.loc[ledger.source_split.eq('test'),'normalized_text_sha256'])
overlap=train_hashes & test_hashes
require(int(qflag.sum())==48, 'Cross-split quarantine count does not match original source audit')
require(all(qflag.loc[ledger.normalized_text_sha256.isin(overlap)]),
        'Train/test exact-text overlap not fully quarantined')
require(len(overlap)==7,'Expected seven globally cross-split normalized hashes')
require(not ledger.loc[ledger.cohort.eq('STRICT_ORIGINAL_TEST_HELD_OUT'),'source_split'].ne('test').any(),
        'Strict original test cohort contains source training rows')
require(not ledger.loc[ledger.source_split.eq('train'),'cohort'].eq('STRICT_ORIGINAL_TEST_HELD_OUT').any(),
        'Training contamination in strict original test cohort')
require(not ledger.loc[ledger.source_split.eq('test'),'cohort'].str.contains('INTERNAL_TRAIN|INTERNAL_DEV').any(),
        'Test rows assigned to internal training or development')

# Only aggregate structural test metadata. Do not inspect original-test labels.
meta=[]
for lang in LANGS:
    t=ledger[(ledger.language==lang)&(ledger.question==QUESTION)&(ledger.source_split.eq('test'))]
    strict=t[t.cohort.eq('STRICT_ORIGINAL_TEST_HELD_OUT')]
    require(len(t)>0,f'No original source test metadata for {lang}/q2')
    require(len(strict)>0,f'No strict held-out Q2 test metadata for {lang}')
    require(pd.to_numeric(strict.binary_votes,errors='coerce').ge(2).all(),
            f'Strict held-out {lang} test has fewer than two votes')
    require((~strict.quarantined.str.lower().isin(['true','1','yes'])).all(),
            f'Strict held-out {lang} test contains quarantined examples')
    meta.append({'language':lang,'question':QUESTION,
        'source_test_rows':len(t),
        'strict_multiannotator_eligible_rows':len(strict),
        'noneligible_or_quarantined_rows':int(len(t)-len(strict)),
        'distinct_eligible_hashes':strict.normalized_text_sha256.nunique(),
        'quarantined_source_test_rows':int(t.quarantined.str.lower().isin(['true','1','yes']).sum()),
        'eligible_mean_binary_vote_count':float(pd.to_numeric(strict.binary_votes).mean())})
metadata=pd.DataFrame(meta)
metadata.to_csv(OUT/'step26_test_eligibility_metadata.csv',index=False)

# Independently verify the physically stored primary checkpoint SHA-256 values
# against the Step25 inventory. No model loading or inference.
inv=pd.read_csv(paths['step25_inventory'],dtype={'seed':int})
require(len(inv)==40 and inv.best_model_present.fillna(False).astype(bool).all(),
        'Step25 inventory incomplete')
primary=inv[(inv.selected_primary_artifact.astype(str).str.lower()=='true')]
require(len(primary)==2 and set(primary.language)==set(LANGS),
        'Expected exactly two primary model artifact inventory entries')
ck=[]
for _,r in primary.iterrows():
    folder=Path(r.best_model_path)
    weights=folder/str(r.model_weight_filename)
    config=folder/'config.json';tokenizer=folder/'tokenizer_config.json'
    require(weights.is_file() and config.is_file() and tokenizer.is_file(),
            f'Missing primary model asset: {folder}')
    require(sha(weights)==r.model_weight_sha256,
            f'Primary model weights have changed: {weights}')
    cfg=getj(config)
    require(cfg.get('model_type')=='xlm-roberta',f'Expected XLM-R in {config}')
    # Hugging Face does not always serialize default num_labels / id2label
    # into config.json. An absent field is NOT evidence of a wrong head.
    # Inspect the actually saved classifier projection shape, without
    # instantiating a model or invoking inference (and without GPU use).
    def classification_head_output_count(weight_file):
        name=weight_file.name.lower()
        candidates=('classifier.out_proj.weight','classifier.out_proj.bias')
        if name.endswith('.safetensors'):
            try:
                from safetensors import safe_open
            except ImportError as exc:
                raise RuntimeError('Install safetensors in qamic_full to inspect classifier safely') from exc
            with safe_open(str(weight_file),framework='pt',device='cpu') as f:
                keys=set(f.keys())
                projection=next((k for k in candidates if k in keys),None)
                require(projection is not None,
                        f'No XLM-R sequence-classification output projection in {weight_file}')
                dims=list(f.get_slice(projection).get_shape())
        elif name.endswith(('.bin','.pt','.pth')):
            import torch
            try:
                state=torch.load(weight_file,map_location='cpu',weights_only=True)
            except TypeError as exc:
                raise RuntimeError('Please use a PyTorch version supporting weights_only=True') from exc
            require(isinstance(state,dict),f'Expected state dictionary: {weight_file}')
            projection=next((k for k in candidates if k in state),None)
            require(projection is not None,
                    f'No XLM-R sequence-classification output projection in {weight_file}')
            dims=list(state[projection].shape)
            del state
        else:
            raise RuntimeError(f'Unsupported model checkpoint extension: {weight_file}')
        require(len(dims) in (1,2),
                f'Unexpected classifier projection tensor shape {dims}: {weight_file}')
        return int(dims[0])
    nlabels=classification_head_output_count(weights)
    require(nlabels==2,f'Expected binary head but found {nlabels} outputs in {weights}')
    # Explicit config metadata, when provided, must agree with tensor shape.
    if cfg.get('num_labels') is not None:
        require(int(cfg['num_labels'])==nlabels,
                f'config num_labels disagrees with actual classifier head: {config}')
    id2label=cfg.get('id2label')
    if id2label is not None:
        require(isinstance(id2label,dict) and len(id2label)==nlabels,
                f'config id2label disagrees with classifier head: {config}')
        require(set(map(str,id2label))=={'0','1'},
                f'Unexpected class ID mapping: {config}')
    ck.append({'language':r.language,'seed':42,'regime':r.regime,
        'best_model_path':str(folder),'model_weight_file':str(weights),
        'model_weight_sha256':sha(weights),'config_sha256':sha(config),
        'tokenizer_config_sha256':sha(tokenizer),'num_labels':nlabels,
        'num_labels_evidence':'saved classifier.out_proj tensor shape',
        'model_type':cfg['model_type'],
        'tokenizer_present':True})
models=pd.DataFrame(ck)
models.to_csv(OUT/'step26_verified_primary_checkpoint_inventory.csv',index=False)

# A plan, not a first look at the test labels or predictions.
protocol={
 'project':'QAMIC-Bench','stage':'Step26 frozen test protocol',
 'status':'PROTOCOL_READY_NO_TEST_INFERENCE',
 'source_lock_sha256':sha(paths['step25_lock']),
 'task':'Uli Q2 — gendered abuse directed at a person of marginalized gender or sexuality',
 'languages':list(LANGS),
 'selected_method':'fixed_weak_discount',
 'selected_seed':42,
 'decision_rule':'argmax logits, class IDs from saved model config',
 'eligible_test_policy':'Source TEST, Q2, at least two valid binary votes, strict majority, exclude ties and all cross-source split normalized-text overlap groups',
 'test_label_policy':'Unadjudicated multiannotator majority is a proxy reference, not independent clinical or human gold',
 'frozen_metric_plan':['per-language n eligible','accuracy','macro-F1','positive-class precision/recall/F1','confusion matrix','95% paired bootstrap interval for macro-F1 using sample-level resampling'],
 'no_test_tuning':True,
 'test_outcome_use':'One-time descriptive final evaluation of preselected seed-42 checkpoint; test outcomes never used to select model, seed, epoch, threshold, weight, or sample exclusion',
 'not_equivalent_to_edos':True,
 'not_cross_language_transfer':True,
 'no_manual_approval_gate':True,
 'checkpoint_sha256_by_language':{x['language']:x['model_weight_sha256'] for x in ck},
 'test_predictions_performed':False,
 'test_labels_loaded':False,
 'limitations':['Test reference is a nonadjudicated majority and must not be called gold','Excluded ambiguous/tied/single-vote test examples limit population coverage','Earlier repeated use of tiny internal development sets makes model selection exploratory']
}
lockout=OUT/'step26_frozen_evaluation_protocol.json'
if lockout.is_file():
    require(getj(lockout)==protocol,'Existing Step26 protocol changed; refusing overwrite')
else:
    dump(lockout,protocol)
report={
 'project':'QAMIC-Bench','stage':'Step 26 — Frozen original-test metadata and checkpoint integrity audit',
 'status':'COMPLETED_PROTOCOL_READY',
 'created_utc':datetime.now(timezone.utc).isoformat(),
 'step25_lock_sha256':sha(paths['step25_lock']),
 'step26_protocol_sha256':sha(lockout),
 'split_integrity_verified':True,'question_semantics_verified':True,
 'primary_checkpoints_verified':len(ck)==2,
 'test_eligibility_metadata':meta,
 'cross_source_text_hash_overlap_groups':len(overlap),
 'cross_source_overlap_records_quarantined':int(qflag.sum()),
 'source_test_labels_loaded':False,'source_test_texts_parsed':False,
 'model_training_performed':False,'test_inference_performed':False,
 'manual_approval_required':False,
 'official_q2_definition':r12['official_question_definitions']['q2'],
 'eligible_test_reference':'Strict unadjudicated multiannotator majority (not gold)',
 'inputs_sha256':{k:sha(paths[k]) for k in ('step25_lock','step25_inventory','assignments','samples')},
 'next_action':'Step27 frozen one-time inference, only after confirming no changes to this locked protocol.'
}
dump(REPORT,report)
print('STEP 26 COMPLETED — FROZEN TEST PROTOCOL READY')
print('No original test text, labels, or model predictions were loaded.')
print(metadata.to_string(index=False))
print('Primary checkpoints verified:',len(ck))
print('Upload:',REPORT)
print('Upload:',lockout)
print('Upload:',OUT/'step26_test_eligibility_metadata.csv')
